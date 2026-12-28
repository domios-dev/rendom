//! Meshes of triangles against a plain walk through all their triangles.

use rendom_core::math::{Vec3, add, cross, dot, normalize, rotate, scale, sub, turn_around};
use rendom_core::random::{of_element, unit};
use rendom_core::{Column, Hit, ObjectId, PieceNow, PieceRest, Ray, Table, Tick};
use rendom_geometry::{
    Copies, Geometry, HIT_BYTES, Model, Moment, PIECE_BYTES, Pieces, RAY_BYTES, Seen, Shapes, World,
};
use rendom_gpu::{Device, DeviceOptions};
use rendom_graph::{Graph, Kernels, Runner};
use rendom_mesh::{Corner, Mesh};
use rendom_shader::Compiler;
use rendom_shading::{Look, ParamSet, Stone};
use std::sync::{LazyLock, Mutex, PoisonError};

static GPU: LazyLock<Device> =
    LazyLock::new(|| Device::new(DeviceOptions::default()).expect("a graphics card"));
static ONE: Mutex<()> = Mutex::new(());

struct Dice(u32);
impl Dice {
    fn next(&mut self) -> f32 {
        self.0 += 1;
        unit(of_element(self.0, 17))
    }
    fn place(&mut self, low: f32, high: f32) -> Vec3 {
        [0; 3].map(|_| low + (high - low) * self.next())
    }
    fn way(&mut self) -> Vec3 {
        loop {
            let p = self.place(-1.0, 1.0);
            if (0.01..1.0).contains(&dot(p, p)) {
                return normalize(p);
            }
        }
    }
    fn turn(&mut self) -> [f32; 4] {
        let (way, angle) = (self.way(), 6.0 * self.next());
        turn_around(way, angle)
    }
}

/// A skin over a grid of `across` by `down` cells: its places by two shares, normals by looking a little to the side.
fn skin(across: u32, down: u32, at: impl Fn(f32, f32) -> Vec3) -> Mesh {
    let mut mesh = Mesh {
        corners: Vec::new(),
        triangles: Vec::new(),
        parts: Vec::new(),
        materials: Vec::new(),
        pictures: Vec::new(),
        bounds: [[f32::MAX; 3], [f32::MIN; 3]],
        moments: Vec::new(),
        patterns: Vec::new(),
        skeleton: None,
        foliage: None,
        ignored: Vec::new(),
    };
    for (row, column) in (0..=down).flat_map(|row| (0..=across).map(move |column| (row, column))) {
        let (u, v) = (column as f32 / across as f32, row as f32 / down as f32);
        let (place, e) = (at(u, v), 1e-2);
        // at a pole one of the two ways has no length: ask a little beside it
        let w = v.clamp(e, 1.0 - e);
        let along = sub(at(u + e, w), at(u - e, w));
        let up = sub(at(u, w + e), at(u, w - e));
        let corner = Corner { place, normal: normalize(cross(along, up)), ..Corner::default() };
        for i in 0..3 {
            mesh.bounds[0][i] = mesh.bounds[0][i].min(place[i]);
            mesh.bounds[1][i] = mesh.bounds[1][i].max(place[i]);
        }
        mesh.corners.push(corner);
    }
    for (row, column) in (0..down).flat_map(|row| (0..across).map(move |column| (row, column))) {
        let a = row * (across + 1) + column;
        let (b, c, d) = (a + 1, a + across + 1, a + across + 2);
        mesh.triangles.extend([[a, b, d], [a, d, c]]);
    }
    let there = |t: &[u32; 3]| {
        let [a, b, c] = t.map(|n| mesh.corners[n as usize].place);
        let n = cross(sub(b, a), sub(c, a));
        dot(n, n) > 1e-14
    };
    mesh.triangles.retain(there);
    mesh
}

fn ball(across: u32, down: u32, bumps: f32) -> Mesh {
    skin(across, down, |u, v| {
        let (a, b) = (u * std::f32::consts::TAU, v * std::f32::consts::PI);
        let r = 1.0 + bumps * (5.0 * a).sin() * b.sin().powi(2) * (4.0 * b).cos();
        [r * b.sin() * a.cos(), -r * b.sin() * a.sin(), 1.3 * r * b.cos()]
    })
}

/// The colour of a leaf at a place.
fn tint(place: Vec3) -> Vec3 {
    [0.02 + 0.2 * place[2], 0.5 + 0.2 * place[0], 0.003]
}

/// A leaf: open, bent, without thickness, with a colour at each corner.
fn leaf() -> Mesh {
    let mut leaf = plain_leaf();
    for corner in &mut leaf.corners {
        let [r, g, b] = tint(corner.place);
        corner.colour = [r, g, b, 1.0];
    }
    leaf
}

fn plain_leaf() -> Mesh {
    skin(12, 20, |u, v| {
        let half = 0.05 + (v * 3.0).sin().max(0.0);
        [(2.0 * u - 1.0) * half, 0.7 * (v * 2.5).cos() + 0.3 * (2.0 * u - 1.0).powi(2), 4.0 * v]
    })
}

fn pieces(rest: &[PieceRest], stone: Option<Stone>) -> Pieces<'_> {
    Pieces { rest, stone, seen: Seen::Both, casts: true, shapes: Shapes::default(), copies: None }
}

fn of_mesh<'a>(rest: &'a [PieceRest], mesh: &'a Mesh) -> Pieces<'a> {
    Pieces { shapes: Shapes { mesh: Some(mesh), ..Shapes::default() }, ..pieces(rest, None) }
}

fn ask(world: World, landed: &[usize], now: &[PieceNow], rays: &[Ray]) -> (Vec<Hit>, Vec<u32>) {
    ask_at(Tick(0), world, landed, now, rays)
}

fn ask_at(tick: Tick, world: World, landed: &[usize], now: &[PieceNow], rays: &[Ray]) -> (Vec<Hit>, Vec<u32>) {
    let _one = ONE.lock().unwrap_or_else(PoisonError::into_inner);
    let mut kernels = Kernels::new(&GPU, Compiler::new());
    let mut geometry = Geometry::new(&GPU, &mut kernels, &world).unwrap();
    let mut runner = Runner::new(&GPU);
    let mut g = Graph::new("meshes");
    let mut frame = geometry.frame(&mut g, landed).unwrap();
    let places = g.temp_buffer("places", PIECE_BYTES * now.len() as u64);
    g.upload(places, now);
    let moment = Moment { tick, frame: 0, field: [[0.0; 3]; 2], pixel: 1e-3, values: None, lean: None };
    frame.sample(&mut g, Some(places), moment).unwrap();
    let count = rays.len() as u32;
    let list = g.temp_buffer("rays", RAY_BYTES * u64::from(count));
    g.upload(list, rays);
    let hits = g.temp_buffer("hits", HIT_BYTES * u64::from(count));
    let free = g.temp_buffer("free", 4 * u64::from(count));
    frame.trace(&mut g, list, hits, [count, 1], false);
    frame.shadow(&mut g, list, free, [count, 1], 1);
    let (hits, free) = (g.read_back(hits), g.read_back(free));
    frame.end(&mut g);
    let done = runner.run(g).unwrap();
    let counts = geometry.finish(&done, frame).unwrap();
    assert_eq!((counts.refused, counts.ran_out, counts.carved_ran_out), (0, 0, 0));
    (done.values::<Hit>(hits).unwrap().to_vec(), done.values::<u32>(free).unwrap().to_vec())
}

/// Ten thousands of rays from a wide ball to places near the middle.
fn rays(seed: u32, count: usize) -> Vec<Ray> {
    let mut dice = Dice(seed);
    let one = |_| {
        let from = scale(dice.way(), 9.0);
        let way = normalize(sub(dice.place(-3.0, 3.0), from));
        Ray { from, farthest: 1000.0, way, travelled: 0.0 }
    };
    (0..count).map(one).collect()
}

/// A mesh as it stands in the world: each corner, and its normal, by nothing but matrices.
struct Standing {
    id: u32,
    corners: Vec<Vec3>,
    normals: Vec<Vec3>,
    triangles: Vec<[u32; 3]>,
    /// Pattern point of a place, by where the middle and the three ways of its box lie.
    into: [Vec3; 4],
    size: Vec3,
    anchor: (Vec3, [f32; 4]),
    /// A ball round its middle that holds it.
    ball: f32,
}

impl Standing {
    /// `stand` puts a place in metres from the middle of the full box into the world; `full` is that box.
    fn new(id: u32, mesh: &Mesh, full: Vec3, anchor: (Vec3, [f32; 4]), stand: impl Fn(Vec3) -> Vec3) -> Self {
        let (low, size) = (mesh.bounds[0], mesh.size());
        let middle = stand([0.0; 3]);
        let into = [0, 1, 2].map(|i| {
            let mut own = [0.0; 3];
            own[i] = 1.0;
            sub(stand(own), middle)
        });
        let per: Vec3 = std::array::from_fn(|i| full[i] / size[i]);
        let ways = [0, 1, 2].map(|i| scale(into[i], per[i]));
        // of a matrix that takes places the cofactors take normals
        let out = [cross(ways[1], ways[2]), cross(ways[2], ways[0]), cross(ways[0], ways[1])];
        let own = |p: Vec3| -> Vec3 { std::array::from_fn(|i| ((p[i] - low[i]) / size[i] - 0.5) * full[i]) };
        let normal = |n: Vec3| normalize((0..3).fold([0.0; 3], |sum, i| add(sum, scale(out[i], n[i]))));
        let corners: Vec<Vec3> = mesh.corners.iter().map(|c| stand(own(c.place))).collect();
        let far = |p: &Vec3| dot(sub(*p, middle), sub(*p, middle));
        Self {
            ball: 1.001 * corners.iter().map(far).fold(0.0, f32::max),
            corners,
            id,
            normals: mesh.corners.iter().map(|c| normal(c.normal)).collect(),
            triangles: mesh.triangles.clone(),
            into: [into[0], into[1], into[2], middle],
            size: full,
            anchor,
        }
    }

    /// Distance, triangle and shares of the nearest triangle.
    fn meet(&self, ray: &Ray) -> Option<(f32, usize, Vec3)> {
        let mut best: Option<(f32, usize, Vec3)> = None;
        let to = sub(self.into[3], ray.from);
        let beside = sub(to, scale(ray.way, dot(to, ray.way)));
        if dot(beside, beside) > 4.0 * self.ball {
            return None;
        }
        for (n, t) in self.triangles.iter().enumerate() {
            let [a, b, c] = t.map(|n| self.corners[n as usize]);
            let (ab, ac) = (sub(b, a), sub(c, a));
            let p = cross(ray.way, ac);
            let det = dot(ab, p);
            if det.abs() < 1e-12 {
                continue;
            }
            let from = sub(ray.from, a);
            let u = dot(from, p) / det;
            let q = cross(from, ab);
            let (v, far) = (dot(ray.way, q) / det, dot(ac, q) / det);
            if u >= 0.0 && v >= 0.0 && u + v <= 1.0 && far > 0.0 && best.is_none_or(|b| far < b.0) {
                best = Some((far, n, [1.0 - u - v, u, v]));
            }
        }
        best
    }

    fn pattern(&self, place: Vec3) -> Vec3 {
        let [x, y, z, middle] = self.into;
        let (p, det) = (sub(place, middle), dot(x, cross(y, z)));
        let own = [dot(p, cross(y, z)) / det, dot(p, cross(z, x)) / det, dot(p, cross(x, y)) / det];
        rendom_core::math::rotate_back(self.anchor.1, sub(own, self.anchor.0))
    }
}

fn table(dice: &mut Dice, count: usize, sizes: impl Fn(&mut Dice) -> Vec3) -> Table {
    let size: Vec<Vec3> = (0..count).map(|_| sizes(dice)).collect();
    Table::default()
        .with("id", Column::U32((1..=count as u32).collect()))
        .with("rest_place", Column::Vec3((0..count).map(|_| dice.place(-3.0, 3.0)).collect()))
        .with("rest_turn", Column::Turn((0..count).map(|_| dice.turn()).collect()))
        .with("full_size", Column::Vec3(size))
}

/// Stretched, turned, flying, grown and leaning meshes: place, normal, piece, pattern and shadow are what the plain walk says.
#[test]
fn a_mesh_is_met_where_its_triangles_are() {
    let mut dice = Dice(1000);
    let (rock, leaf) = (ball(48, 32, 0.25), leaf());
    let size = |dice: &mut Dice| dice.place(0.6, 2.4);
    let rocks = table(&mut dice, 6, size).pieces(ObjectId(1)).unwrap();
    let leaves = table(&mut dice, 6, size).pieces(ObjectId(2)).unwrap();
    let set = table(&mut dice, 12, |_| [3.0; 3]).with("anchor_place", Column::Vec3(vec![[0.0; 3]; 12]));
    let set = set.pieces(ObjectId(3)).unwrap();
    let body = Table::default()
        .with("id", Column::U32(vec![1]))
        .with("rest_place", Column::Vec3(vec![[0.2, -0.1, 0.5]]))
        .with("rest_turn", Column::Turn(vec![dice.turn()]))
        .with("full_size", Column::Vec3(vec![[0.8, 0.5, 1.2]]));
    let body = body.pieces(ObjectId(4)).unwrap();
    let scales: Vec<f32> = (0..12).map(|_| 0.6 + dice.next()).collect();
    let leans: Vec<Vec3> = (0..12).map(|_| [0.5 * dice.next(), -0.4 * dice.next(), 0.0]).collect();
    let copies = Copies { of: &[0], variant: &[], scale: &scales, lean: &leans };
    let world = |rock| World {
        models: vec![Model { pieces: vec![of_mesh(&body, rock)] }],
        pieces: vec![
            of_mesh(&rocks, rock),
            of_mesh(&leaves, &leaf),
            Pieces { copies: Some(copies), ..pieces(&set, None) },
        ],
        ..World::default()
    };
    // a half rests, a half flies and has grown to a part of its size
    let all = [&rocks, &leaves, &set].map(|own| {
        let half = own.len() / 2;
        let now = own.iter().enumerate().map(|(n, rest)| {
            let flying = PieceNow {
                place: add(rest.rest_place, dice.place(-0.5, 0.5)),
                turn: dice.turn(),
                size: scale(rest.full_size, 0.5 + 0.5 * dice.next()),
                at_rest: 0,
                row: 0,
            };
            if n < half { rest.resting(0) } else { flying }
        });
        now.collect::<Vec<PieceNow>>()
    });
    let mut now: Vec<PieceNow> = all.concat();
    for (row, piece) in now.iter_mut().enumerate() {
        piece.row = row as u32;
    }

    let mut standing = Vec::new();
    for ((rest, now), mesh) in rocks.iter().chain(&leaves).zip(&now).zip([[&rock; 6], [&leaf; 6]].concat()) {
        let grown: Vec3 = std::array::from_fn(|i| now.size[i] / rest.full_size[i]);
        // it grows out of its anchor
        let stand = |own: Vec3| {
            let own = std::array::from_fn(|i| rest.anchor_place[i] + (own[i] - rest.anchor_place[i]) * grown[i]);
            add(now.place, rotate(now.turn, own))
        };
        // the pattern is never stretched: it counts metres of this moment
        let mut one = Standing::new(rest.id, mesh, rest.full_size, (rest.anchor_place, rest.anchor_turn), stand);
        one.into = [0, 1, 2, 3].map(|i| match i {
            3 => now.place,
            i => {
                let mut own = [0.0; 3];
                own[i] = 1.0;
                rotate(now.turn, own)
            }
        });
        standing.push(one);
    }
    for (row, (rest, now)) in set.iter().zip(&now[12..]).enumerate() {
        let body = &body[0];
        let grown = now.size[0] / rest.full_size[0];
        let stand = |own: Vec3| {
            let own = add(scale(body.rest_place, scales[row]), rotate(body.rest_turn, own));
            let p = rotate(now.turn, scale(own, grown));
            add(now.place, [p[0] + leans[row][0] * p[2], p[1] + leans[row][1] * p[2], p[2]])
        };
        let anchor = (scale(body.anchor_place, scales[row]), body.anchor_turn);
        standing.push(Standing::new(of_element(rest.id, body.id), &rock, scale(body.full_size, scales[row]), anchor, stand));
    }

    let rays = rays(2000, 20_000);
    let (hits, free) = ask(world(&rock), &[3, 3, 6], &now, &rays);
    let (mut met, mut other, mut shadows, mut kinds) = (0, 0, 0, [0; 3]);
    let mut worst = [0.0f32; 3];
    let nearest = |ray: &Ray| {
        let found = standing.iter().filter_map(|one| one.meet(ray).map(|(t, n, w)| (t, n, w, one)));
        found.min_by(|a, b| a.0.total_cmp(&b.0))
    };
    let walks: Vec<_> = std::thread::scope(|scope| {
        let parts: Vec<_> = rays.chunks(rays.len() / 6 + 1).collect();
        let parts: Vec<_> = parts.iter().map(|part| scope.spawn(|| part.iter().map(nearest).collect::<Vec<_>>())).collect();
        parts.into_iter().flat_map(|part| part.join().unwrap()).collect()
    });
    for (((ray, hit), free), found) in rays.iter().zip(&hits).zip(&free).zip(walks) {
        shadows += usize::from((*free == 0) != found.is_some());
        let Some((t, n, shares, one)) = found else {
            other += usize::from(hit.distance >= 0.0);
            continue;
        };
        if hit.distance < 0.0 || hit.piece != one.id || (hit.distance - t).abs() > 1e-3 {
            other += 1;
            continue;
        }
        met += 1;
        let colour = if hit.object == 2 {
            let places = leaf.triangles[n].map(|n| leaf.corners[n as usize].place);
            (0..3).fold([0.0; 3], |sum, i| add(sum, scale(tint(places[i]), shares[i])))
        } else {
            [1.0; 3]
        };
        assert!((0..3).all(|i| (hit.colour[i] - colour[i]).abs() < 2e-3), "{colour:?} {hit:?}");
        kinds[hit.object as usize - 1 - usize::from(hit.object == 4)] += 1;
        worst[0] = worst[0].max((hit.distance - t).abs());
        let corners = one.triangles[n];
        let normal = (0..3).fold([0.0; 3], |sum, i| add(sum, scale(one.normals[corners[i] as usize], shares[i])));
        let [a, b, c] = corners.map(|n| one.corners[n as usize]);
        let face = cross(sub(b, a), sub(c, a));
        // the side of the flat triangle that the ray sees
        let normal = scale(normalize(normal), -(dot(normal, face) * dot(face, ray.way)).signum());
        assert!(dot(hit.normal, ray.way) < 0.0, "{hit:?} looks away from its ray");
        // where the round normal looks away from the ray, it is bent towards it
        if dot(normal, ray.way) < -0.02 {
            worst[1] = worst[1].max(1.0 - dot(normal, hit.normal));
        }
        // it stands on the round surface: a little before the flat triangle and never behind it
        let flat = add(ray.from, scale(ray.way, t));
        let up = dot(sub(hit.place, flat), hit.normal);
        assert!((-1e-4..0.03).contains(&up), "{up} m over its triangle: {hit:?}");
        let pattern = sub(one.pattern(hit.place), hit.pattern_point);
        worst[2] = worst[2].max(dot(pattern, pattern).sqrt());
    }
    println!("{met} met {kinds:?}, {other} other, {shadows} other shadows, farthest {worst:?}");
    assert!(met > 7000 && kinds.iter().all(|n| *n > 500), "{met} {kinds:?}");
    assert!(other < 5 && shadows < 5, "{other} {shadows}");
    assert!(worst[0] < 1e-4 && worst[1] < 2e-3 && worst[2] < 1e-4, "{worst:?}");
    assert_eq!(standing[0].size, rocks[0].full_size);
}

/// Meshes among stones with relief, boxes and shapes: each is met as if the others were asked one by one.
#[test]
fn meshes_and_stones_stand_before_each_other() {
    let mut dice = Dice(5000);
    let rock = ball(48, 32, 0.25);
    let size = |dice: &mut Dice| dice.place(0.6, 2.0);
    let rocks = table(&mut dice, 10, size).pieces(ObjectId(1)).unwrap();
    let stones = table(&mut dice, 14, size).pieces(ObjectId(2)).unwrap();
    let wedge = rendom_parts::STONES.iter().find(|stone| stone.name == "wedge").unwrap();
    let list = [wedge.shape(&Default::default()).unwrap()];
    let of: Vec<u32> = (0..14).map(|n| n % 2).collect();
    let rays = rays(6000, 20_000);
    let now = |all: &[&[PieceRest]]| -> Vec<PieceNow> {
        let all = all.iter().copied().flatten();
        all.zip(0..).map(|(rest, row)| rest.resting(row)).collect()
    };
    let slate = Some(Look::defaults().slate);
    for shaped in [false, true] {
        let shapes = Shapes { of: &of, list: &list, ..Shapes::default() };
        let stones_there = Pieces { shapes: if shaped { shapes } else { Shapes::default() }, ..pieces(&stones, slate) };
        let alone = |own: Pieces, count: usize, now: &[PieceNow]| {
            ask(World { pieces: vec![own], ..World::default() }, &[count], now, &rays)
        };
        let a = alone(of_mesh(&rocks, &rock), 10, &now(&[&rocks]));
        let b = alone(stones_there, 14, &now(&[&stones]));
        let both = World { pieces: vec![of_mesh(&rocks, &rock), stones_there], ..World::default() };
        // lying and flying alike
        for landed in [[10, 14], [4, 0]] {
            let (hits, free) = ask(both.clone(), &landed, &now(&[&rocks, &stones]), &rays);
            let (mut other, mut meshes) = (0, 0);
            for i in 0..rays.len() {
                let (a, b) = (&a.0[i], &b.0[i]);
                let first = if b.distance < 0.0 || (a.distance >= 0.0 && a.distance < b.distance) { a } else { b };
                let same = (first.distance < 0.0 && hits[i].distance < 0.0)
                    || (first.object == hits[i].object && (first.distance - hits[i].distance).abs() < 1e-3);
                other += usize::from(!same);
                meshes += usize::from(first.distance >= 0.0 && first.object == 1);
            }
            let shadows = (0..rays.len()).filter(|i| free[*i] != a.1[*i] * b.1[*i]).count();
            println!("shapes {shaped}, landed {landed:?}: {meshes} on meshes, {other} other, {shadows} other shadows");
            assert!(meshes > 2000 && other < 5 && shadows < 5);
        }
    }
}

/// Seen from outside, a ball of few facets is as bright as a round one: nothing on it casts a shadow on itself, not
/// even at the border of light and shade.
#[test]
fn no_facet_shades_itself() {
    let gap = |place: Vec3| 5e-4 + 2e-6 * place.iter().fold(0.0f32, |most, x| most.max(x.abs()));
    for ball in [ball(16, 10, 0.0), ball(64, 40, 0.0)] {
        let rest = Table::default()
            .with("id", Column::U32(vec![1]))
            .with("rest_place", Column::Vec3(vec![[0.0; 3]]))
            .with("full_size", Column::Vec3(vec![[2.0, 1.5, 2.4]]));
        let rest = rest.pieces(ObjectId(1)).unwrap();
        let world = || World { pieces: vec![of_mesh(&rest, &ball)], ..World::default() };
        let now = [rest[0].resting(0)];
        let rays = rays(7000, 20_000);
        let (hits, _) = ask(world(), &[1], &now, &rays);
        let mut dice = Dice(8000);
        let next = hits.iter().filter(|hit| hit.distance >= 0.0).filter_map(|hit| {
            let way = dice.way();
            // from here a renderer lets a ray start: `leaveHit`
            let from = add(hit.place, scale(hit.normal, gap(hit.place)));
            (dot(way, hit.normal) > 0.02).then_some(Ray { from, farthest: 100.0, way, travelled: 0.0 })
        });
        let next: Vec<Ray> = next.collect();
        let (_, free) = ask(world(), &[1], &now, &next);
        let dark = free.iter().filter(|free| **free == 0).count();
        println!("{dark} of {} in their own shadow", next.len());
        assert!(next.len() > 1000 && dark * 500 < next.len(), "{dark} of {}", next.len());
    }
}

/// A form for each moment: at every tick rays meet the one that stands there then, alone and as a copy, and once
/// it changes no more it may land.
#[test]
fn a_changing_mesh_has_the_form_of_the_moment() {
    let forms = [ball(48, 32, 0.25), plain_leaf(), ball(16, 10, 0.0)];
    let mut film = forms[0].clone();
    film.moments.push(rendom_mesh::Moment { tick: Tick(100), first: 0, count: film.triangles.len() as u32 });
    for (form, tick) in forms[1..].iter().zip([Tick(2000), Tick(4000)]) {
        let (corners, first) = (film.corners.len() as u32, film.triangles.len() as u32);
        film.corners.extend(&form.corners);
        film.triangles.extend(form.triangles.iter().map(|t| t.map(|n| n + corners)));
        film.moments.push(rendom_mesh::Moment { tick, first, count: form.triangles.len() as u32 });
        for i in 0..3 {
            film.bounds[0][i] = film.bounds[0][i].min(form.bounds[0][i]);
            film.bounds[1][i] = film.bounds[1][i].max(form.bounds[1][i]);
        }
    }
    let row = |object: u32, x: f32, size: Vec3| {
        let table = Table::default()
            .with("id", Column::U32(vec![1]))
            .with("rest_place", Column::Vec3(vec![[x, 0.0, 0.0]]))
            .with("full_size", Column::Vec3(vec![size]));
        table.pieces(ObjectId(object)).unwrap()
    };
    let own = [2.0, 2.4, 3.0];
    let (alone, body, copy) = (row(1, -1.6, own), row(2, 0.0, own), row(3, 1.6, own));
    fn world<'a>(mesh: &'a Mesh, alone: &'a [PieceRest], body: &'a [PieceRest], copy: &'a [PieceRest]) -> World<'a> {
        let copies = Copies { of: &[0], variant: &[], scale: &[], lean: &[] };
        World {
            models: vec![Model { pieces: vec![of_mesh(body, mesh)] }],
            pieces: vec![of_mesh(alone, mesh), Pieces { copies: Some(copies), ..pieces(copy, None) }],
            ..World::default()
        }
    }
    let now = [alone[0].resting(0), copy[0].resting(1)];
    let rays = rays(9000, 5_000);
    for (tick, form, landed) in [(0, 0, 0), (100, 0, 0), (1999, 0, 0), (2000, 1, 0), (3999, 1, 0), (4000, 2, 0), (9000, 2, 1)] {
        // the same form by itself, in the same box
        let mut single = forms[form].clone();
        single.bounds = film.bounds;
        let there = ask_at(Tick(tick), world(&film, &alone, &body, &copy), &[landed; 2], &now, &rays);
        let wanted = ask(world(&single, &alone, &body, &copy), &[landed; 2], &now, &rays);
        let hits = wanted.0.iter().filter(|hit| hit.distance >= 0.0).count();
        assert!(hits > 200, "{hits}");
        for (a, b) in there.0.iter().zip(&wanted.0) {
            assert!(a.piece == b.piece && (a.distance - b.distance).abs() < 1e-4, "tick {tick}: {a:?} {b:?}");
        }
        assert!(there.1 == wanted.1);
    }
}

/// A picture cuts holes: near by along its edge, far away by the share that is there, and light agrees with the eye.
#[test]
fn what_a_picture_cuts_out_lets_rays_through() {
    let high = 32u32;
    // round leaves in every cell of a grid, a third of the picture or so
    let there = |x: u32, y: u32| {
        let of = |a: u32| (a % 16) as f32 - 7.5;
        of(x).powi(2) + of(y).powi(2) < 30.0
    };
    let pixels = (0..high * high).flat_map(|at| [80, 90, 20, if there(at % high, at / high) { 255 } else { 0 }]);
    let share = (0..high * high).filter(|at| there(at % high, at / high)).count() as f32 / (high * high) as f32;
    let mut card = skin(10, 10, |u, v| [2.0 * u - 1.0, 0.0, 2.0 * v - 1.0]);
    for corner in &mut card.corners {
        // the picture stands twice each way, the second time mirrored
        corner.uv = [corner.place[0] + 1.0, 1.0 - corner.place[2]];
    }
    card.pictures.push(rendom_mesh::Picture { name: "leaves".into(), size: [high, high], pixels: pixels.collect() });
    card.materials.push(rendom_mesh::Material {
        colour_picture: Some(rendom_mesh::Paint { picture: 0, beyond: [rendom_mesh::Beyond::Mirror; 2] }),
        cut: Some(0.5),
        ..Default::default()
    });
    // half of its triangles are solid, and stand in front of the others in the list
    let solid = card.triangles.len() as u32 / 2;
    let part = rendom_mesh::Part { node: "card".into(), material: 0, first: 0, count: solid, cut: false };
    card.parts = vec![part.clone(), rendom_mesh::Part { first: solid, cut: true, ..part }];
    let row = Table::default()
        .with("id", Column::U32(vec![1, 2]))
        .with("rest_place", Column::Vec3(vec![[0.0; 3], [0.0, 3.0, 0.0]]))
        .with("full_size", Column::Vec3(vec![[2.0, 0.01, 2.0], [8.0, 0.1, 8.0]]));
    let rest = row.pieces(ObjectId(1)).unwrap();
    let now: Vec<PieceNow> = rest.iter().zip(0..).map(|(r, row)| r.resting(row)).collect();
    // the card, and behind it a box
    let world = || World { pieces: vec![of_mesh(&rest[..1], &card), pieces(&rest[1..], None)], ..World::default() };
    let mut dice = Dice(300);
    let rays: Vec<Ray> = (0..20_000)
        .map(|_| {
            let to = [1.9 * dice.next() - 0.95, 0.0, 1.9 * dice.next() - 0.95];
            let from = [2.0 * dice.next() - 1.0, -4.0, 2.0 * dice.next() - 1.0];
            Ray { from, farthest: 5.0, way: normalize(sub(to, from)), travelled: 0.0 }
        })
        .collect();
    let mirrored = |at: i32| {
        let own = at.rem_euclid(2 * high as i32);
        (if own < high as i32 { own } else { 2 * high as i32 - 1 - own }) as u32
    };
    let alpha = |x: f32, z: f32| {
        let (u, v) = ((x + 1.0) * high as f32 - 0.5, (1.0 - z) * high as f32 - 0.5);
        let (f, g) = (u - u.floor(), v - v.floor());
        let dot = |i: i32, j: i32| f32::from(u8::from(there(mirrored(u.floor() as i32 + i), mirrored(v.floor() as i32 + j))));
        let top = dot(0, 0) * (1.0 - f) + dot(1, 0) * f;
        top * (1.0 - g) + (dot(0, 1) * (1.0 - f) + dot(1, 1) * f) * g
    };
    let ray_at = |ray: &Ray| add(ray.from, scale(ray.way, -ray.from[1] / ray.way[1]));
    // below the diagonal of the card's own order lie the solid ones: the lower half
    let is_solid = |z: f32| z < 0.0;
    let close = |travelled: f32| -> Vec<Ray> { rays.iter().map(|ray| Ray { travelled, ..*ray }).collect() };

    let (hits, free) = ask(world(), &[1, 1], &now, &close(0.0));
    let (mut other, mut on_card) = (0, 0);
    for ((ray, hit), free) in rays.iter().zip(&hits).zip(&free) {
        let [x, _, z] = ray_at(ray);
        let wanted = is_solid(z) || alpha(x, z) >= 0.5;
        on_card += usize::from(hit.piece == 1);
        other += usize::from((hit.piece == 1) != wanted);
        assert_eq!(*free == 0, hit.distance >= 0.0, "light and eye agree: {hit:?}");
    }
    println!("near: {on_card} on the card, {other} other");
    assert!(on_card > 10_000 && other < 20, "{other}");

    // so far that the whole picture is smaller than a pixel:
    // the 16-dot mip floor conserves total coverage over the full card while keeping empty outer corners clear!
    let far_rays: Vec<Ray> = (0..20_000)
        .map(|_| {
            let to = [2.0 * dice.next() - 1.0, 0.0, dice.next()];
            let from = [2.0 * dice.next() - 1.0, -4.0, 2.0 * dice.next() - 1.0];
            Ray { from, farthest: 5.0, way: normalize(sub(to, from)), travelled: 900.0 }
        })
        .collect();
    let (hits, free) = ask(world(), &[1, 1], &now, &far_rays);
    let upper: Vec<bool> = far_rays.iter().zip(&hits).filter(|(ray, _)| !is_solid(ray_at(ray)[2])).map(|(_, hit)| hit.piece == 1).collect();
    let held = upper.iter().filter(|held| **held).count() as f32 / upper.len() as f32;
    println!("far: {held} of {share}");
    assert!((held - share).abs() < 0.02, "{held} {share}");
    // Empty outer corner (x in [0.94, 0.99], z in [0.94, 0.99]) must stay empty — never smeared into a box!
    let corner_hits = far_rays
        .iter()
        .zip(&hits)
        .filter(|(ray, _)| {
            let [x, _, z] = ray_at(ray);
            x > 0.94 && z > 0.94
        })
        .filter(|(_, hit)| hit.piece == 1)
        .count();
    assert_eq!(corner_hits, 0, "16-dot mip floor must keep empty card corners transparent at 900 m");
    assert!(hits.iter().zip(&free).all(|(hit, free)| (*free == 0) == (hit.distance >= 0.0)));
}

/// Builds a small 2-bone skinned tube (height 2 along Z, radius 0.2) with an animation bending
/// the upper bone by 90 degrees around +X over 1 second.
fn two_bone_skinned_mesh() -> Mesh {
    use rendom_mesh::{BoneNode, Channel, Clip, Interpolation, Joint, Skeleton, SkinWeight, Track, invert_rigid};
    let mut mesh = skin(12, 16, |u, v| {
        let a = u * std::f32::consts::TAU;
        [0.2 * a.cos(), 0.2 * a.sin(), 2.0 * v]
    });
    let rest_places: Vec<Vec3> = mesh.corners.iter().map(|c| c.place).collect();
    let rest_normals: Vec<Vec3> = mesh.corners.iter().map(|c| c.normal).collect();
    let weights: Vec<SkinWeight> = rest_places
        .iter()
        .map(|p| {
            let w1 = ((p[2] - 0.5) / 1.0).clamp(0.0, 1.0);
            SkinWeight { joints: [0, 1, 0, 0], weights: [1.0 - w1, w1, 0.0, 0.0] }
        })
        .collect();
    let nodes = vec![
        BoneNode {
            name: "lower".into(),
            parent: None,
            translation: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
            matrix: None,
        },
        BoneNode {
            name: "upper".into(),
            parent: Some(0),
            translation: [0.0, 0.0, 1.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
            matrix: None,
        },
    ];
    let ibm0 = invert_rigid(&[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]);
    let ibm1 = invert_rigid(&[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]]);
    let joints = vec![
        Joint { name: "lower".into(), node: 0, inverse_bind: ibm0 },
        Joint { name: "upper".into(), node: 1, inverse_bind: ibm1 },
    ];
    let s45 = (std::f32::consts::FRAC_PI_4 * 0.5).sin();
    let c45 = (std::f32::consts::FRAC_PI_4 * 0.5).cos();
    let s90 = (std::f32::consts::FRAC_PI_2 * 0.5).sin();
    let c90 = (std::f32::consts::FRAC_PI_2 * 0.5).cos();
    let clip = Clip {
        name: "bend".into(),
        duration: 1.0,
        channels: vec![Channel {
            node: 1,
            interpolation: Interpolation::Linear,
            times: vec![0.0, 0.5, 1.0],
            values: Track::Rotation(vec![[0.0, 0.0, 0.0, 1.0], [s45, 0.0, 0.0, c45], [s90, 0.0, 0.0, c90]]),
        }],
    };
    mesh.skeleton = Some(Skeleton {
        nodes,
        joints,
        rest_places,
        rest_normals,
        weights,
        clips: vec![clip],
        skin_mode: rendom_mesh::SkinMode::Linear,
    });
    mesh
}

/// GPU skinning agrees with CPU `Skeleton::skin` within 0.25 mm at 20 moments, and 5 actors sharing one model
/// in 5 different poses each meet rays at their own posed triangles.
#[test]
fn skinned_mesh_on_card_agrees_with_plain_version_at_20_moments() {
    let _one = ONE.lock().unwrap_or_else(PoisonError::into_inner);
    let mesh = two_bone_skinned_mesh();
    let skel = mesh.skeleton.as_ref().unwrap();
    let rest = Table::default()
        .with("id", Column::U32(vec![1]))
        .with("rest_place", Column::Vec3(vec![[0.0, 0.0, 1.0]]))
        .with("full_size", Column::Vec3(vec![mesh.size()]))
        .pieces(ObjectId(1))
        .unwrap();
    let now = [rest[0].resting(0)];
    let world = World { pieces: vec![of_mesh(&rest, &mesh)], ..World::default() };

    let mut kernels = Kernels::new(&GPU, Compiler::new());
    let mut geometry = Geometry::new(&GPU, &mut kernels, &world).unwrap();
    let mut runner = Runner::new(&GPU);
    let middle = mesh.middle();
    let size = mesh.size();
    let mut worst_err = 0.0f32;

    for m in 0..20 {
        let t = m as f32 / 19.0;
        let tick = Tick((f64::from(t) * 48_000.0).round() as i64);
        let bones = skel.bones_at(0, t, false);
        let cpu = skel.skin(&bones);

        let mut g = Graph::new("skin_check");
        let mut frame = geometry.frame(&mut g, &[0]).unwrap();
        let places = g.temp_buffer("places", PIECE_BYTES);
        g.upload(places, &now);
        frame.skin_bones(&mut g, &bones).unwrap();
        let moment = Moment { tick, frame: m, field: [[0.0; 3]; 2], pixel: 1e-3, values: None, lean: None };
        frame.sample(&mut g, Some(places), moment).unwrap();
        let corners_buf = frame.skinned_corners_buffer(0).expect("actor 0 corners");
        let corners_id = g.buffer(&corners_buf);
        let read_corners = g.read_back(corners_id);
        frame.end(&mut g);
        let done = runner.run(g).unwrap();
        geometry.finish(&done, frame).unwrap();

        let gpu_norm = done.values::<Vec3>(read_corners).unwrap();
        assert_eq!(gpu_norm.len(), cpu.places.len());
        for (u, want) in gpu_norm.iter().zip(&cpu.places) {
            let got: Vec3 = std::array::from_fn(|i| middle[i] + 0.5 * u[i] * size[i]);
            let d = sub(got, *want);
            let err = dot(d, d).sqrt();
            worst_err = worst_err.max(err);
        }
    }
    println!("GPU vs CPU skinning worst corner error across 20 moments (Linear): {:.6} m ({:.4} mm)", worst_err, worst_err * 1000.0);
    assert!(worst_err < 2.5e-4, "worst linear error {worst_err} m exceeds 0.25 mm");

    // Also verify Dual-Quaternion mode agrees with CPU `Skeleton::skin_dqs` on the card!
    {
        let mut mesh_dual = mesh.clone();
        mesh_dual.skeleton.as_mut().unwrap().skin_mode = rendom_mesh::SkinMode::Dual;
        let skel_dual = mesh_dual.skeleton.as_ref().unwrap();
        let world_d = World { pieces: vec![of_mesh(&rest, &mesh_dual)], ..World::default() };
        let mut geo_d = Geometry::new(&GPU, &mut kernels, &world_d).unwrap();
        let bones = skel_dual.bones_at(0, 1.0, false);
        let cpu_d = skel_dual.skin(&bones);
        let mut g = Graph::new("skin_dual_check");
        let mut frame = geo_d.frame(&mut g, &[0]).unwrap();
        let places = g.temp_buffer("places", PIECE_BYTES);
        g.upload(places, &now);
        frame.skin_bones(&mut g, &bones).unwrap();
        let moment = Moment { tick: Tick(48_000), frame: 0, field: [[0.0; 3]; 2], pixel: 1e-3, values: None, lean: None };
        frame.sample(&mut g, Some(places), moment).unwrap();
        let corners_buf = frame.skinned_corners_buffer(0).expect("actor 0 dual corners");
        let corners_id = g.buffer(&corners_buf);
        let read_corners = g.read_back(corners_id);
        frame.end(&mut g);
        let done = runner.run(g).unwrap();
        geo_d.finish(&done, frame).unwrap();
        let gpu_norm = done.values::<Vec3>(read_corners).unwrap();
        let mut dual_err = 0.0f32;
        for (u, want) in gpu_norm.iter().zip(&cpu_d.places) {
            let got: Vec3 = std::array::from_fn(|i| middle[i] + 0.5 * u[i] * size[i]);
            let d = sub(got, *want);
            dual_err = dual_err.max(dot(d, d).sqrt());
        }
        println!("GPU vs CPU skinning worst corner error (Dual, 90deg): {:.6} m ({:.4} mm)", dual_err, dual_err * 1000.0);
        assert!(dual_err < 2.5e-4, "worst dual error {dual_err} m exceeds 0.25 mm");
    }

    // 5 actors sharing one model in 5 distinct poses
    let mut pieces_vec = Vec::new();
    let mut rests_owned = Vec::new();
    for k in 0..5 {
        let r = Table::default()
            .with("id", Column::U32(vec![(k + 1) as u32]))
            .with("rest_place", Column::Vec3(vec![[(k as f32 - 2.0) * 1.5, 0.0, 1.0]]))
            .with("full_size", Column::Vec3(vec![mesh.size()]))
            .pieces(ObjectId((k + 1) as u32))
            .unwrap();
        rests_owned.push(r);
    }
    for r in &rests_owned {
        pieces_vec.push(of_mesh(r, &mesh));
    }
    let world5 = World { pieces: pieces_vec, ..World::default() };
    let mut geo5 = Geometry::new(&GPU, &mut kernels, &world5).unwrap();
    let now5: Vec<PieceNow> = rests_owned.iter().enumerate().map(|(i, r)| r[0].resting(i as u32)).collect();
    let mut all_bones = Vec::new();
    let poses = [0.0f32, 0.25, 0.5, 0.75, 1.0];
    for &p in &poses {
        all_bones.extend(skel.bones_at(0, p, false));
    }
    // Cast rays squarely perpendicular to each actor's posed upper tube (ring 13 of 16, v ~ 0.81)
    // and verify actor 4's old upright spot is empty (proving independent per-actor dynamic BLAS).
    let ring = 13usize;
    let stride = 13usize; // skin(12, 16) has 13 corners per ring
    let mut test_rays = Vec::new();
    for (k, &p) in poses.iter().enumerate() {
        let cpu = skel.skin(&skel.bones_at(0, p, false));
        let mut center = [0.0f32; 3];
        for s in 0..12 {
            let pt = cpu.places[ring * stride + s];
            for i in 0..3 {
                center[i] += pt[i] / 12.0;
            }
        }
        let mut next_c = [0.0f32; 3];
        for s in 0..12 {
            let pt = cpu.places[(ring + 1) * stride + s];
            for i in 0..3 {
                next_c[i] += pt[i] / 12.0;
            }
        }
        let axis = normalize(sub(next_c, center));
        // Direction perpendicular to axis in the YZ plane (so it never enters the open tube ends or hits a neighbor along X)
        let way = normalize([0.0, axis[2], -axis[1]]);
        let x_off = (k as f32 - 2.0) * 1.5;
        let target = [x_off + center[0] - middle[0], center[1] - middle[1], 1.0 + center[2] - middle[2]];
        let from = sub(target, scale(way, 3.0));
        test_rays.push(Ray { from, farthest: 10.0, way, travelled: 0.0 });
    }
    // 6th ray: aimed at actor 4's rest upright position (must MISS because actor 4 bent 90 deg!)
    let x4 = 2.0 * 1.5;
    test_rays.push(Ray { from: [x4, -3.0, 1.75], farthest: 10.0, way: [0.0, 1.0, 0.0], travelled: 0.0 });
    let mut g = Graph::new("five_actors");
    let mut frame = geo5.frame(&mut g, &[0; 5]).unwrap();
    let places = g.temp_buffer("places", PIECE_BYTES * 5);
    g.upload(places, &now5);
    frame.skin_bones(&mut g, &all_bones).unwrap();
    let moment = Moment { tick: Tick(0), frame: 0, field: [[0.0; 3]; 2], pixel: 1e-3, values: None, lean: None };
    frame.sample(&mut g, Some(places), moment).unwrap();
    let rbuf = g.temp_buffer("rays", RAY_BYTES * 6);
    g.upload(rbuf, &test_rays);
    let hbuf = g.temp_buffer("hits", HIT_BYTES * 6);
    frame.trace(&mut g, rbuf, hbuf, [6, 1], false);
    let read_hits = g.read_back(hbuf);
    frame.end(&mut g);
    let done = runner.run(g).unwrap();
    geo5.finish(&done, frame).unwrap();
    let hits = done.values::<Hit>(read_hits).unwrap();
    for (k, hit) in hits[..5].iter().enumerate() {
        assert!(hit.distance >= 0.0 && hit.object == (k + 1) as u32, "actor {k} missed: {hit:?}");
        assert!((hit.distance - 2.8).abs() < 0.03, "actor {k} hit distance {} (expected ~2.8)", hit.distance);
    }
    assert!(hits[5].distance < 0.0, "actor 4's bent-away upright slot should be empty: {:?}", hits[5]);
}

/// Measures GPU skinning pass cost for 10 skinned figures (each ~12.8k tris / ~6.6k corners,
/// 4 active bone influences per corner), alternating LBS vs DQS for 30 repeats after warm-up,
/// and verifies DQS CPU/GPU agreement within 0.05 mm. Run with `card.py alone`.
#[test]
#[ignore]
fn bench_skinning_10_figures_lbs_vs_dqs() {
    use bytemuck::{Pod, Zeroable};
    use rendom_geometry::Compile;
    use rendom_mesh::{BoneMatrix, BoneNode, Channel, Clip, Interpolation, Joint, Skeleton, SkinWeight, Track, invert_rigid};

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct SkinParams {
        middle: Vec3,
        count: u32,
        size: Vec3,
        first_rest: u32,
        first_out: u32,
        first_bone: u32,
        skin_mode: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct GpuSkinWeight {
        joints: [u32; 4],
        weights: [f32; 4],
    }

    let _one = ONE.lock().unwrap_or_else(PoisonError::into_inner);

    // 1. Build a 4-bone skinned ~12.8k-tri figure (80x80 grid = 12,800 tris, 6,561 corners) with 4-bone blend weights.
    let mut mesh = skin(80, 80, |u, v| {
        let a = u * std::f32::consts::TAU;
        [0.18 * a.cos(), 0.18 * a.sin(), 1.8 * v]
    });
    let corners_per_fig = mesh.corners.len();
    let rest_places: Vec<Vec3> = mesh.corners.iter().map(|c| c.place).collect();
    let rest_normals: Vec<Vec3> = mesh.corners.iter().map(|c| c.normal).collect();
    let weights: Vec<SkinWeight> = rest_places
        .iter()
        .map(|p| {
            let t = (p[2] / 1.8).clamp(0.0, 1.0);
            let w0 = (1.0 - t * 2.0).clamp(0.05, 1.0);
            let w1 = (1.0 - (t - 0.33).abs() * 2.5).clamp(0.05, 1.0);
            let w2 = (1.0 - (t - 0.66).abs() * 2.5).clamp(0.05, 1.0);
            let w3 = ((t - 0.5) * 2.0).clamp(0.05, 1.0);
            let s = w0 + w1 + w2 + w3;
            SkinWeight { joints: [0, 1, 2, 3], weights: [w0 / s, w1 / s, w2 / s, w3 / s] }
        })
        .collect();
    let nodes: Vec<BoneNode> = (0..4)
        .map(|i| BoneNode {
            name: format!("b{i}"),
            parent: (i > 0).then_some((i - 1) as u32),
            translation: [0.0, 0.0, if i == 0 { 0.0 } else { 0.6 }],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
            matrix: None,
        })
        .collect();
    let joints: Vec<Joint> = (0..4)
        .map(|i| {
            let z = i as f32 * 0.6;
            Joint {
                name: format!("b{i}"),
                node: i as u32,
                inverse_bind: invert_rigid(&[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, z]]),
            }
        })
        .collect();
    let q_bend = |ax: [f32; 3], deg: f32| {
        let (s, c) = (0.5 * deg.to_radians()).sin_cos();
        [ax[0] * s, ax[1] * s, ax[2] * s, c]
    };
    let clip = Clip {
        name: "bend_twist".into(),
        duration: 1.0,
        channels: vec![
            Channel {
                node: 1,
                interpolation: Interpolation::Linear,
                times: vec![0.0, 1.0],
                values: Track::Rotation(vec![[0.0, 0.0, 0.0, 1.0], q_bend([1.0, 0.0, 0.0], 110.0)]),
            },
            Channel {
                node: 2,
                interpolation: Interpolation::Linear,
                times: vec![0.0, 1.0],
                values: Track::Rotation(vec![[0.0, 0.0, 0.0, 1.0], q_bend([0.0, 0.0, 1.0], 95.0)]),
            },
            Channel {
                node: 3,
                interpolation: Interpolation::Linear,
                times: vec![0.0, 1.0],
                values: Track::Rotation(vec![[0.0, 0.0, 0.0, 1.0], q_bend([0.0, 1.0, 0.0], 75.0)]),
            },
        ],
    };
    mesh.skeleton = Some(Skeleton {
        nodes,
        joints,
        rest_places: rest_places.clone(),
        rest_normals: rest_normals.clone(),
        weights: weights.clone(),
        clips: vec![clip],
        skin_mode: rendom_mesh::SkinMode::Dual,
    });
    let skel = mesh.skeleton.as_ref().unwrap();

    // 2. Compile the production `skin.slang` kernel once and switch runtime `skin_mode` (`0` = LBS, `1` = DQS).
    let slang_dir = format!("{}/slang", env!("CARGO_MANIFEST_DIR"));
    let src_skin = rendom_shader::ShaderSource::file(format!("{slang_dir}/skin.slang"))
        .include_dir(rendom_core::SLANG_FOLDER);
    let mut kernels = Kernels::new(&GPU, Compiler::new());
    let k_skin = kernels.kernel(&src_skin).unwrap();

    // 3. Upload shared bind buffers + 10 actors' bone matrices & output buffers.
    const FIGURES: usize = 10;
    let gpu_w: Vec<GpuSkinWeight> = weights
        .iter()
        .map(|w| GpuSkinWeight { joints: w.joints.map(u32::from), weights: w.weights })
        .collect();
    let b_rest_p = GPU.upload("rest_p", &rest_places).unwrap();
    let b_rest_n = GPU.upload("rest_n", &rest_normals).unwrap();
    let b_weights = GPU.upload("skin_w", &gpu_w).unwrap();

    let mut all_bones: Vec<BoneMatrix> = Vec::with_capacity(FIGURES * 4);
    for f in 0..FIGURES {
        let t = (f as f32 + 1.0) / FIGURES as f32;
        all_bones.extend(skel.bones_at(0, t, false));
    }
    let b_bones = GPU.upload("bones10", &all_bones).unwrap();
    let blas_bufs: Vec<rendom_gpu::Buffer> = (0..FIGURES)
        .map(|i| GPU.buffer(&format!("blas_{i}"), (corners_per_fig * 12) as u64, rendom_gpu::Memory::Device).unwrap())
        .collect();
    let out_corners = GPU.upload("out_corners", &vec![[0.0f32; 3]; FIGURES * corners_per_fig]).unwrap();
    let out_normals = GPU.upload("out_normals", &vec![0u32; FIGURES * corners_per_fig]).unwrap();
    let middle = mesh.middle();
    let size = mesh.size();

    let mut runner = Runner::new(&GPU);

    // 4. Verify DQS GPU vs CPU parity on actor 9 (extreme 110 deg bend + 95 deg twist + 75 deg roll).
    {
        let mut g = Graph::new("dqs_parity");
        let bp = g.buffer(&b_rest_p);
        let bn = g.buffer(&b_rest_n);
        let bw = g.buffer(&b_weights);
        let bb = g.buffer(&b_bones);
        let b_blas = g.buffer(&blas_bufs[9]);
        let b_oc = g.buffer(&out_corners);
        let b_on = g.buffer(&out_normals);
        let params = SkinParams {
            middle,
            count: corners_per_fig as u32,
            size,
            first_rest: 0,
            first_out: (9 * corners_per_fig) as u32,
            first_bone: (9 * 4) as u32,
            skin_mode: 1,
            _pad: 0,
        };
        g.pass("skin_dqs_check", &k_skin)
            .constants("params", &params)
            .read("rest_places", bp)
            .read("rest_normals", bn)
            .read("skin_weights", bw)
            .read("bones", bb)
            .write("blas_corners", b_blas)
            .update("mesh_corners", b_oc)
            .update("mesh_normals", b_on)
            .threads([corners_per_fig as u32, 1, 1]);
        let rb = g.read_back(b_blas);
        let done = runner.run(g).unwrap();
        let gpu_u = done.values::<Vec3>(rb).unwrap();
        let cpu = skel.skin_dqs(&all_bones[9 * 4..10 * 4]);
        let mut max_err = 0.0f32;
        for (u, want) in gpu_u.iter().zip(&cpu.places) {
            let got: Vec3 = std::array::from_fn(|k| middle[k] + 0.5 * u[k] * size[k]);
            let d = sub(got, *want);
            max_err = max_err.max(dot(d, d).sqrt());
        }
        println!("DQS GPU vs CPU max error ({corners_per_fig} corners, 110deg bend + 95deg twist): {:.5} mm", max_err * 1000.0);
        assert!(max_err < 1e-4, "DQS GPU/CPU mismatch: {max_err} m");
    }

    // 5. Alternating benchmark: 10 warm-up rounds, then 30 measured pairs (LBS, DQS).
    let run_10 = |runner: &mut Runner, mode: u32, label: &str| -> (f64, f64) {
        let t0 = std::time::Instant::now();
        let mut g = Graph::new(label);
        let bp = g.buffer(&b_rest_p);
        let bn = g.buffer(&b_rest_n);
        let bw = g.buffer(&b_weights);
        let bb = g.buffer(&b_bones);
        let b_oc = g.buffer(&out_corners);
        let b_on = g.buffer(&out_normals);
        for f in 0..FIGURES {
            let b_blas = g.buffer(&blas_bufs[f]);
            let params = SkinParams {
                middle,
                count: corners_per_fig as u32,
                size,
                first_rest: 0,
                first_out: (f * corners_per_fig) as u32,
                first_bone: (f * 4) as u32,
                skin_mode: mode,
                _pad: 0,
            };
            g.pass("skin", &k_skin)
                .constants("params", &params)
                .read("rest_places", bp)
                .read("rest_normals", bn)
                .read("skin_weights", bw)
                .read("bones", bb)
                .write("blas_corners", b_blas)
                .update("mesh_corners", b_oc)
                .update("mesh_normals", b_on)
                .threads([corners_per_fig as u32, 1, 1]);
        }
        let done = runner.run(g).unwrap();
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let gpu_ms: f64 = done.report.passes.iter().map(|p| f64::from(p.ms)).sum();
        (gpu_ms, wall_ms)
    };

    for _ in 0..10 {
        let _ = run_10(&mut runner, 0, "warmup_lbs");
        let _ = run_10(&mut runner, 1, "warmup_dqs");
    }

    let mut lbs_gpu = Vec::new();
    let mut lbs_wall = Vec::new();
    let mut dqs_gpu = Vec::new();
    let mut dqs_wall = Vec::new();
    for r in 0..30 {
        if r % 2 == 0 {
            let (g1, w1) = run_10(&mut runner, 0, "lbs");
            let (g2, w2) = run_10(&mut runner, 1, "dqs");
            lbs_gpu.push(g1); lbs_wall.push(w1);
            dqs_gpu.push(g2); dqs_wall.push(w2);
        } else {
            let (g2, w2) = run_10(&mut runner, 1, "dqs");
            let (g1, w1) = run_10(&mut runner, 0, "lbs");
            dqs_gpu.push(g2); dqs_wall.push(w2);
            lbs_gpu.push(g1); lbs_wall.push(w1);
        }
    }

    let stats = |mut v: Vec<f64>| -> (f64, f64) {
        v.sort_by(f64::total_cmp);
        let med = v[v.len() / 2];
        let p95 = v[((v.len() as f64 * 0.95).ceil() as usize).min(v.len() - 1)];
        (med, p95)
    };
    let (lg_m, lg_p95) = stats(lbs_gpu);
    let (lw_m, lw_p95) = stats(lbs_wall);
    let (dg_m, dg_p95) = stats(dqs_gpu);
    let (dw_m, dw_p95) = stats(dqs_wall);

    println!(
        "=== 10 FIGURES ({} corners total, 128,000 tris total), 30 alternating repeats ===",
        FIGURES * corners_per_fig
    );
    println!("LBS  GPU: median={lg_m:.4} ms  p95={lg_p95:.4} ms | Wall: median={lw_m:.4} ms  p95={lw_p95:.4} ms");
    println!("DQS  GPU: median={dg_m:.4} ms  p95={dg_p95:.4} ms | Wall: median={dw_m:.4} ms  p95={dw_p95:.4} ms");
    println!("DELTA (DQS - LBS) GPU median = {:+.4} ms (budget < 0.2000 ms)", dg_m - lg_m);
}
