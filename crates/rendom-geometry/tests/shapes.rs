//! Pieces that are other convex bodies than boxes, against a slow and obvious calculation.
mod plain;

use plain::{Met, Plain, Solid, add, cross, dot, length, scale, sub, wide};
use rendom_core::math::{Vec3, normalize, turn_around};
use rendom_core::random::{of_element, unit};
use rendom_core::{Column, Hit, ObjectId, PieceNow, PieceRest, Ray, Shape, Table, Tick, Whole};
use rendom_geometry::*;
use rendom_gpu::{Device, DeviceOptions, Kernel};
use rendom_graph::{Graph, Kernels, Runner};
use rendom_shader::{Compiler, ShaderSource};
use rendom_shading::params::ParamSet;
use rendom_shading::{Look, Stone};
use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};

static GPU: LazyLock<Device> = LazyLock::new(|| {
    let options = DeviceOptions {
        validation: true,
        ..Default::default()
    };
    Device::new(options).unwrap()
});
static ONE: Mutex<()> = Mutex::new(());

/// Numbers from 0 to 1 in a fixed order.
struct Dice(u32);
impl Dice {
    fn between(&mut self, low: f32, high: f32) -> f32 {
        self.0 += 1;
        low + (high - low) * unit(of_element(4711, self.0))
    }
    fn place(&mut self, low: Vec3, high: Vec3) -> Vec3 {
        std::array::from_fn(|i| self.between(low[i], high[i]))
    }
    fn way(&mut self) -> Vec3 {
        loop {
            let v = self.place([-1.0; 3], [1.0; 3]);
            if (0.01..1.0).contains(&v.iter().map(|x| x * x).sum::<f32>()) {
                return normalize(v);
            }
        }
    }
    fn turn(&mut self) -> [f32; 4] {
        let axis = self.way();
        turn_around(axis, self.between(-3.1, 3.1))
    }
    /// A body with 5 to 14 faces, none of them along an axis but by chance.
    fn body(&mut self) -> Shape {
        loop {
            let count = 5 + (self.between(0.0, 10.0) as usize).min(9);
            let faces: Vec<[f32; 4]> = (0..count)
                .map(|_| {
                    let n = self.way();
                    [n[0], n[1], n[2], self.between(0.2, 0.5)]
                })
                .collect();
            let shape = Shape::from_faces(faces);
            if shape.body().is_ok() && shape.size().iter().all(|x| *x < 3.0) {
                return shape;
            }
        }
    }
}

/// Pieces of one object with a shape for each, at rest.
struct Set {
    rest: Vec<PieceRest>,
    of: Vec<u32>,
    list: Vec<Shape>,
}

impl Set {
    fn new(
        object: u32,
        places: Vec<Vec3>,
        turns: Vec<[f32; 4]>,
        sizes: Vec<Vec3>,
        list: Vec<Shape>,
    ) -> Self {
        let count = places.len() as u32;
        let table = Table::default()
            .with("id", Column::U32((1..=count).collect()))
            .with("rest_place", Column::Vec3(places))
            .with("rest_turn", Column::Turn(turns))
            .with("full_size", Column::Vec3(sizes));
        Self {
            rest: table.pieces(ObjectId(object)).unwrap(),
            of: (1..=count).collect(),
            list,
        }
    }

    fn pieces(&self, stone: Option<Stone>) -> Pieces<'_> {
        Pieces {
            copies: None,
            rest: &self.rest,
            stone,
            seen: Seen::Both,
            casts: true,
            shapes: Shapes {
                of: &self.of,
                list: &self.list,
                letters: None,
                form: None,
                mesh: None,
                mesh_key: None,
                mesh_colour_key: 0,
            },
        }
    }

    fn resting(&self) -> Vec<PieceNow> {
        (0..)
            .zip(&self.rest)
            .map(|(row, r)| r.resting(row))
            .collect()
    }

    fn solid(&self, row: usize, now: PieceNow) -> Solid {
        match self.of[row] {
            0 => Solid::new(self.rest[row], now),
            n => Solid::shaped(
                self.rest[row],
                now,
                &self.list[n as usize - 1].body().unwrap(),
            ),
        }
    }
}

struct Card {
    geometry: Geometry,
    runner: Runner,
    follow: Kernel,
    _one: MutexGuard<'static, ()>,
}

fn card(pieces: Vec<Pieces>) -> Card {
    let one = ONE.lock().unwrap_or_else(PoisonError::into_inner);
    let mut kernels = Kernels::new(&GPU, Compiler::new());
    let world = World {
        pieces,
        ..World::default()
    };
    let geometry = Geometry::new(&GPU, &mut kernels, &world).unwrap();
    let file = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/follow.slang");
    let source = ShaderSource::file(file)
        .include_dir(rendom_core::SLANG_FOLDER)
        .include_dir(SLANG_FOLDER);
    let follow = kernels.add(source).unwrap();
    Card {
        geometry,
        runner: Runner::new(&GPU),
        follow: kernels.get(follow).clone(),
        _one: one,
    }
}

impl Card {
    /// The hits of some rays, and those of the rays that go on behind each, `legs` in all. And the shadow answers.
    fn ask(
        &mut self,
        landed: usize,
        now: &[PieceNow],
        pixel: f32,
        rays: &[Ray],
        legs: usize,
    ) -> (Vec<Vec<Hit>>, Vec<u32>) {
        let mut g = Graph::new("shapes");
        let mut frame = self.geometry.frame(&mut g, &[landed]).unwrap();
        let places = g.temp_buffer("places", PIECE_BYTES * now.len() as u64);
        g.upload(places, now);
        let moment = Moment {
            tick: Tick(0),
            frame: 0,
            field: [[0.0; 3]; 2],
            pixel,
            values: None,
            lean: None,
        };
        frame.sample(&mut g, Some(places), moment).unwrap();
        let count = rays.len() as u32;
        let list = g.temp_buffer("rays", RAY_BYTES * rays.len() as u64);
        g.upload(list, rays);
        let free = g.temp_buffer("free", 4 * rays.len() as u64);
        frame.shadow(&mut g, list, free, [count, 1], 1);
        let free = g.read_back(free);
        let mut before = None;
        let hits: Vec<_> = (0..legs)
            .map(|_| {
                let hits = g.temp_buffer("hits", HIT_BYTES * rays.len() as u64);
                match before {
                    None => frame.trace(&mut g, list, hits, [count, 1], false),
                    Some(before) => frame.trace_on(&mut g, before, list, hits, [count, 1], false),
                };
                before = Some(hits);
                g.pass("follow", &self.follow)
                    .read("hits", hits)
                    .update("rays", list)
                    .threads([count, 1, 1]);
                g.read_back(hits)
            })
            .collect();
        frame.end(&mut g);
        let done = self.runner.run(g).unwrap();
        let counts = self.geometry.finish(&done, frame).unwrap();
        assert_eq!((counts.refused, counts.ran_out), (0, 0));
        let hits = hits
            .into_iter()
            .map(|h| done.values::<Hit>(h).unwrap()[..rays.len()].to_vec());
        (
            hits.collect(),
            done.values::<u32>(free).unwrap()[..rays.len()].to_vec(),
        )
    }
}

fn toward(from: Vec3, to: Vec3) -> Ray {
    let way = normalize(rendom_core::math::sub(to, from));
    Ray {
        from,
        farthest: 1000.0,
        way,
        travelled: 0.0,
    }
}

/// Answers of rays a quarter of a millimetre beside this one: a ray along an edge may go either way.
fn beside<T>(ray: &Ray, ask: impl Fn(plain::V, plain::V, f64) -> T) -> Vec<T> {
    let (from, way) = (wide(ray.from), wide(ray.way));
    let aside = cross(way, [0.3, 0.5, 0.8]);
    let aside = scale(aside, 1.0 / length(aside));
    let up = cross(way, aside);
    let e = 2.5e-4;
    [(e, 0.0), (-e, 0.0), (0.0, e), (0.0, -e)]
        .into_iter()
        .map(|(a, b)| {
            ask(
                add(from, add(scale(aside, a), scale(up, b))),
                way,
                f64::from(ray.farthest),
            )
        })
        .collect()
}

/// 200 different bodies, some landed, some in flight, turned, stretched and half grown, lying in each other. 12,000 rays
/// begin between them and 12,000 inside of one.
fn bodies_agree(shift: f32) {
    let mut dice = Dice(0);
    let (low, high) = ([shift - 5.0, -5.0, -3.0], [shift + 5.0, 5.0, 3.0]);
    let list: Vec<Shape> = (0..200).map(|_| dice.body()).collect();
    let places = (0..200).map(|_| dice.place(low, high)).collect();
    let turns = (0..200).map(|_| dice.turn()).collect();
    let sizes = (0..200).map(|_| dice.place([0.2; 3], [1.5; 3])).collect();
    let set = Set::new(9, places, turns, sizes, list);
    let landed = 80;
    let mut now = set.resting();
    for now in &mut now[landed..] {
        now.place = dice.place(low, high);
        now.turn = dice.turn();
        now.at_rest = 0;
        let full = now.size;
        if dice.between(0.0, 1.0) < 0.4 {
            now.size = std::array::from_fn(|i| full[i] * dice.between(0.3, 1.0));
        }
    }
    let world = Plain {
        pieces: (0..200).map(|i| set.solid(i, now[i])).collect(),
        balls: vec![],
        plane: None,
    };
    let mut rays = Vec::new();
    while rays.len() < 12_000 {
        let from = dice.place(low, high);
        if world.pieces.iter().all(|s| s.stands_out(wide(from)) > 1e-3) {
            let ray = toward(from, dice.place(low, high));
            rays.push(Ray {
                farthest: [1000.0, 2.0][usize::from(rays.len() % 4 == 0)],
                ..ray
            });
        }
    }
    while rays.len() < 24_000 {
        let n = rays.len() % 200;
        let around = set.rest[n].spot(&now[n], dice.place([-1.0; 3], [1.0; 3]));
        if world.pieces[n].stands_out(wide(around)) < -1e-3 {
            rays.push(toward(around, dice.place(low, high)));
        }
    }
    let mut card = card(vec![set.pieces(None)]);
    let (hits, free) = card.ask(landed, &now, 1e-3, &rays, 1);
    drop(card);

    let same = |m: &Option<Met>, ray: &Ray, hit: &Hit| match m {
        None => hit.distance < 0.0,
        Some(m) => {
            let out = dot(m.normal, wide(ray.way));
            hit.distance >= 0.0
                && m.piece == hit.piece
                && (m.t - f64::from(hit.distance)).abs() * out.abs().max(0.02) < 2.5e-4
                && length(sub(m.normal, wide(hit.normal))) < 0.002
                && hit.leaves(ray.way) == (out > 0.0)
        }
    };
    let (mut edge, mut met, mut leaves) = (0, 0, 0);
    for (i, ray) in rays.iter().enumerate() {
        let (hit, plain) = (&hits[0][i], world.meet(ray));
        if !same(&plain, ray, hit) {
            edge += 1;
            let others = beside(ray, |from, way, far| world.meet_from(from, way, far));
            assert!(
                others.iter().any(|m| same(m, ray, hit)),
                "ray {i} {ray:?}: plain {plain:?}, card {hit:?}"
            );
        } else if let Some(m) = &plain {
            met += 1;
            leaves += usize::from(hit.leaves(ray.way));
            let solid = &world.pieces[m.piece as usize - 1];
            assert!(solid.stands_out(wide(hit.place)).abs() < 2.5e-4, "ray {i}");
            let point = solid.rest.pattern_point(&solid.now, hit.place);
            assert!(
                length(sub(wide(point), wide(hit.pattern_point))) < 2.5e-4,
                "ray {i}"
            );
        }
        let blocked = |m: &Option<Met>| free[i] == u32::from(m.is_none());
        assert!(
            blocked(&plain)
                || beside(ray, |from, way, far| world.meet_from(from, way, far))
                    .iter()
                    .any(blocked),
            "shadow of ray {i} {ray:?}: {plain:?}, {}",
            free[i]
        );
    }
    println!("shift {shift}: {met} met, {leaves} on the way out, {edge} along edges");
    assert!(
        edge < 100 && leaves > 8_000 && met - leaves > 6_000,
        "{edge} {leaves} {met}"
    );
}

#[test]
fn bodies_agree_with_the_plain_calculation() {
    bodies_agree(0.0);
}

#[test]
fn bodies_agree_far_from_zero() {
    bodies_agree(230.0);
}

/// 100 bodies, each cut in two that touch, stand in a cloud. Rays go through everything: each border is told once, in
/// the right order, and where two halves touch the way out of one comes before the way into the other.
fn borders(shift: f32) {
    let mut dice = Dice(5000);
    let (mut places, mut turns, mut sizes, mut list) = (vec![], vec![], vec![], vec![]);
    for i in 0..100 {
        let whole = dice.body();
        let middle = whole.middle();
        let n = dice.way();
        let d = (0..3).map(|k| n[k] * middle[k]).sum::<f32>();
        let at = [
            shift + 2.5 * (i % 5) as f32,
            2.5 * (i / 5 % 5) as f32,
            2.5 * (i / 25) as f32,
        ];
        let turn = dice.turn();
        for face in [[n[0], n[1], n[2], d], [-n[0], -n[1], -n[2], -d]] {
            let mut half = whole.clone();
            half.faces.push(face);
            // the zero of the whole stands at `at` for both, so the halves touch
            places.push(rendom_core::math::add(
                at,
                rendom_core::math::rotate(turn, half.middle()),
            ));
            turns.push(turn);
            sizes.push(half.size());
            list.push(half);
        }
    }
    let set = Set::new(3, places, turns, sizes, list);
    let now = set.resting();
    let solids: Vec<Solid> = (0..200).map(|i| set.solid(i, now[i])).collect();
    let all = |from: plain::V, way: plain::V| {
        let borders = solids.iter().flat_map(|s| {
            s.borders(from, way)
                .into_iter()
                .map(|(t, out)| (t, out, s.rest.id))
        });
        let mut borders: Vec<(f64, bool, u32)> = borders.collect();
        borders.sort_by(|a, b| a.0.total_cmp(&b.0));
        // the two halves have one face; rounding may tell them in any order
        for i in 1..borders.len() {
            if borders[i].0 - borders[i - 1].0 < 1e-3
                && borders[i].1
                && !borders[i - 1].1
                && borders[i].2 != borders[i - 1].2
            {
                borders.swap(i - 1, i);
            }
        }
        borders
    };
    let rays: Vec<Ray> = (0..10_000)
        .map(|_| {
            let from = dice.place([shift - 6.0, -6.0, -6.0], [shift + 16.0, -3.0, 14.0]);
            toward(
                from,
                dice.place([shift, 0.0, 0.0], [shift + 10.0, 10.0, 8.0]),
            )
        })
        .collect();
    let mut card = card(vec![set.pieces(None)]);
    let (legs, _) = card.ask(200, &now, 1e-3, &rays, 24);
    drop(card);
    let (mut told, mut edge, mut touching) = (0, 0, 0);
    for (i, ray) in rays.iter().enumerate() {
        let mut met = Vec::new();
        let mut way = 0.0;
        for hit in legs
            .iter()
            .map(|leg| &leg[i])
            .take_while(|hit| hit.distance >= 0.0)
        {
            way =
                f64::from(dot(sub(wide(hit.place), wide(ray.from)), wide(ray.way)) as f32).max(way);
            met.push((way, hit.leaves(ray.way), hit.piece));
        }
        let same = |plain: &Vec<(f64, bool, u32)>| {
            plain.len() == met.len()
                && plain
                    .iter()
                    .zip(&met)
                    .all(|(a, b)| (a.1, a.2) == (b.1, b.2) && (a.0 - b.0).abs() < 0.02)
        };
        let plain = all(wide(ray.from), wide(ray.way));
        told += met.len();
        touching += plain
            .windows(2)
            .filter(|w| w[0].1 && !w[1].1 && w[1].0 - w[0].0 < 1e-3)
            .count();
        if !same(&plain) {
            edge += 1;
            let others = beside(ray, |from, way, _| all(from, way));
            assert!(
                others.iter().any(same),
                "ray {i} {ray:?}:\nplain {plain:?}\ncard  {met:?}"
            );
        }
        assert!(
            met.len() % 2 == 0,
            "ray {i}: a border is missing in {met:?}"
        );
    }
    println!(
        "shift {shift}: {told} borders, {touching} times two bodies touch, {edge} rays along edges"
    );
    assert!(edge < 100 && touching > 1_000, "{edge} {touching}");
}

#[test]
fn no_border_is_lost_or_told_twice() {
    borders(0.0);
}

#[test]
fn no_border_is_lost_far_from_zero() {
    borders(200.0);
}

fn cube() -> Shape {
    let faces = (0..6).map(|i| {
        let mut face = [0.0, 0.0, 0.0, 0.5];
        face[i / 2] = if i % 2 == 1 { 1.0 } else { -1.0 };
        face
    });
    Shape::from_faces(faces.collect::<Vec<_>>())
}

/// Rays that start exactly on a face, and two panes that touch.
#[test]
fn a_ray_may_start_on_a_face() {
    let upright = [0.0, 0.0, 0.0, 1.0];
    let places = vec![[0.0, 0.0, 0.0], [0.0, 0.01, 0.0]];
    let set = Set::new(
        3,
        places,
        vec![upright; 2],
        vec![[1.0, 0.01, 1.0]; 2],
        vec![cube(), cube()],
    );
    let ray = |y: f32, way: f32| Ray {
        from: [0.1, y, 0.2],
        farthest: 50.0,
        way: [0.0, way, 0.0],
        travelled: 0.0,
    };
    let rays = [
        ray(-1.0, 1.0),
        ray(-0.005, 1.0),
        ray(0.005, 1.0),
        ray(0.015, 1.0),
        ray(0.0, -1.0),
        ray(-0.005, -1.0),
    ];
    let mut card = card(vec![set.pieces(None)]);
    let (legs, _) = card.ask(2, &set.resting(), 1e-3, &rays, 6);
    let told = |i: usize| -> Vec<(u32, bool)> {
        let hits = legs
            .iter()
            .map(|leg| &leg[i])
            .take_while(|hit| hit.distance >= 0.0);
        hits.map(|hit| (hit.piece, hit.leaves(rays[i].way)))
            .collect()
    };
    let four = vec![(1, false), (1, true), (2, false), (2, true)];
    assert_eq!(told(0), four, "through both panes");
    assert_eq!(told(1), four, "on the first face, going in");
    assert_eq!(told(2), four[2..], "on the face where they touch");
    assert_eq!(told(3), [], "on the last face, going out");
    assert_eq!(told(4), [(1, true)], "from inside");
    assert_eq!(told(5), [], "on the first face, going out");
}

/// A box given as a shape beside the built-in box, plain and as a stone near the camera.
#[test]
fn a_box_as_a_shape_is_the_box() {
    let mut dice = Dice(9000);
    let places: Vec<Vec3> = (0..60).map(|_| dice.place([-3.0; 3], [3.0; 3])).collect();
    let turns = (0..60).map(|_| dice.turn()).collect();
    let sizes = (0..60).map(|_| dice.place([0.3; 3], [1.2; 3])).collect();
    let shaped = Set::new(7, places, turns, sizes, vec![cube(); 60]);
    let rays: Vec<Ray> = (0..8_000)
        .map(|_| {
            toward(
                dice.place([-4.0; 3], [4.0; 3]),
                dice.place([-3.0; 3], [3.0; 3]),
            )
        })
        .collect();
    let boxes = Pieces {
        copies: None,
        shapes: Shapes::default(),
        ..shaped.pieces(None)
    };
    let a = card(vec![boxes]).ask(30, &shaped.resting(), 1e-3, &rays, 1);
    let b = card(vec![shaped.pieces(None)]).ask(30, &shaped.resting(), 1e-3, &rays, 1);
    let mut other = 0;
    for (i, (a, b)) in a.0[0].iter().zip(&b.0[0]).enumerate() {
        let near = |a: Vec3, b: Vec3| length(sub(wide(a), wide(b)));
        let same = a.distance < 0.0 && b.distance < 0.0
            || a.piece == b.piece
                && near(a.place, b.place) < 2.5e-4
                && near(a.normal, b.normal) < 1e-4
                && near(a.pattern_point, b.pattern_point) < 2.5e-4;
        other += usize::from(!same);
        assert!(same || other < 5, "ray {i} {:?}: {a:?} {b:?}", rays[i]);
    }
    assert!(a.1.iter().zip(&b.1).filter(|(a, b)| a != b).count() < 5);
}

/// The same spot of a stone has the same pattern point at rest, in flight and turned, in metres of the stone. A body that
/// is stretched or half grown cuts another part out of the same solid stone, and shows no point of it larger.
#[test]
fn the_pattern_stays_with_the_stone() {
    let mut dice = Dice(20_000);
    let list: Vec<Shape> = (0..50).map(|_| dice.body()).collect();
    let places: Vec<Vec3> = (0..50)
        .map(|i| [2.0 * (i % 10) as f32, 2.0 * (i / 10) as f32, 0.0])
        .collect();
    let turns = (0..50).map(|_| dice.turn()).collect();
    // twice as wide as its natural form in one direction
    let sizes = list
        .iter()
        .map(|s| {
            let [x, y, z] = s.size();
            [2.0 * x, y, z]
        })
        .collect();
    let set = Set::new(3, places, turns, sizes, list);
    let rest = set.resting();
    let mut flown = rest.clone();
    let mut small = rest.clone();
    for (flown, small) in flown.iter_mut().zip(&mut small) {
        flown.place = rendom_core::math::add(flown.place, [0.3, 0.2, 9.0]);
        flown.turn = dice.turn();
        flown.at_rest = 0;
        small.size = small.size.map(|x| 0.6 * x);
        small.at_rest = 0;
    }
    // one ray for a spot of the stone, given in the stone's own space, wherever it is
    let aims: Vec<(usize, Vec3, Vec3)> = (0..6_000)
        .map(|i| (i % 50, dice.way(), dice.place([-0.2; 3], [0.2; 3])))
        .collect();
    let rays = |now: &[PieceNow]| -> Vec<Ray> {
        let ray = |(row, way, to): &(usize, Vec3, Vec3)| {
            let now = &now[*row];
            let out = |v: Vec3| rendom_core::math::rotate(now.turn, v);
            let from = rendom_core::math::sub(*to, rendom_core::math::scale(*way, 2.5));
            Ray {
                from: rendom_core::math::add(now.place, out(from)),
                farthest: 5.0,
                way: normalize(out(*way)),
                travelled: 0.0,
            }
        };
        aims.iter().map(ray).collect()
    };
    let mut card = card(vec![set.pieces(None)]);
    let mut ask = |now: &[PieceNow]| card.ask(0, now, 1e-3, &rays(now), 1).0.remove(0);
    let (a, b, c) = (ask(&rest), ask(&flown), ask(&small));
    let (mut same, mut metres) = (0, 0);
    for (i, (row, way, to)) in aims.iter().enumerate() {
        let hits = |h: &Hit| h.distance >= 0.0 && h.piece == *row as u32 + 1;
        if hits(&a[i]) && hits(&b[i]) {
            same += 1;
            let apart = length(sub(wide(a[i].pattern_point), wide(b[i].pattern_point)));
            assert!(apart < 2.5e-4, "ray {i}: {apart} m apart in flight");
        }
        for hit in [&a[i], &c[i]].into_iter().filter(|h| hits(h)) {
            // the point is where the ray is, from the anchor in the stone's own metres, whatever the size
            let own = add(
                sub(wide(*to), scale(wide(*way), 2.5)),
                scale(wide(*way), f64::from(hit.distance)),
            );
            let point = sub(own, wide(set.rest[*row].anchor_place));
            assert!(
                length(sub(point, wide(hit.pattern_point))) < 2.5e-4,
                "ray {i}: {point:?} {hit:?}"
            );
            metres += 1;
        }
    }
    println!("{same} spots found again, {metres} measured");
    assert!(same > 3_000 && metres > 6_000);
}

/// The stone of the look on slanted bodies: every hit lies inside the faces and no deeper than relief, bevels and chips
/// reach; a ray that goes in comes out; and the bevels are there.
#[test]
fn bevels_and_chips_stay_inside() {
    let mut dice = Dice(12_000);
    let list: Vec<Shape> = (0..64).map(|_| dice.body()).collect();
    let places = (0..64)
        .map(|i| [1.6 * (i % 8) as f32, 1.6 * (i / 8) as f32, 0.0])
        .collect();
    let turns = (0..64).map(|_| dice.turn()).collect();
    let sizes = (0..64).map(|_| dice.place([0.5; 3], [0.9; 3])).collect();
    let set = Set::new(3, places, turns, sizes, list);
    let now = set.resting();
    let solids: Vec<Solid> = (0..64).map(|i| set.solid(i, now[i])).collect();
    let rays: Vec<Ray> = (0..10_000)
        .map(|_| {
            toward(
                dice.place([-2.0, -2.0, 3.0], [13.0, 13.0, 5.0]),
                dice.place([-0.5, -0.5, 0.0], [12.0, 12.0, 0.0]),
            )
        })
        .collect();
    let only_edges = Stone {
        bevel: 0.02,
        chip_share: 0.0,
        ..bytemuck::Zeroable::zeroed()
    };
    for (what, stone) in [("edges", only_edges), ("slate", Look::defaults().slate)] {
        let (legs, _) = card(vec![set.pieces(Some(stone))]).ask(64, &now, 1e-4, &rays, 2);
        let (mut cut, mut met) = (0, 0);
        for (i, hit) in legs[0]
            .iter()
            .enumerate()
            .filter(|(_, h)| h.distance >= 0.0)
        {
            met += 1;
            let deep = -solids[hit.piece as usize - 1].stands_out(wide(hit.place));
            assert!(
                (-2.5e-4..0.12).contains(&deep),
                "{what}, ray {i}: {deep} m deep"
            );
            assert!(!hit.leaves(rays[i].way), "{what}, ray {i}: goes in");
            cut += usize::from(deep > 1e-3);
            let out = &legs[1][i];
            if what == "edges" {
                assert!(
                    out.distance >= 0.0 && out.piece == hit.piece && out.leaves(rays[i].way),
                    "ray {i}: {hit:?} {out:?}"
                );
            }
        }
        println!("{what}: {cut} of {met} hits lie on what was taken off");
        assert!(cut * 50 > met, "{what}: {cut} of {met}");
    }
}

/// Rough stones that lie in each other, more of them behind a pixel than a search keeps in mind: the nearest hit is that
/// of asking every stone alone, and a shadow falls where a ray meets one.
#[test]
fn a_heap_of_rough_stones_is_searched_whole() {
    heap(1e-3);
}

/// The same from so far that facets are finer than a pixel and only broken edges are walked along.
#[test]
fn a_far_heap_of_rough_stones_is_searched_whole() {
    heap(5e-3);
}

fn heap(pixel: f32) {
    let mut dice = Dice(30_000);
    let list: Vec<Shape> = (0..24).map(|_| dice.body()).collect();
    let places = (0..24).map(|_| dice.place([-0.7; 3], [0.7; 3])).collect();
    let turns = (0..24).map(|_| dice.turn()).collect();
    let sizes = (0..24).map(|_| dice.place([0.4; 3], [0.9; 3])).collect();
    let set = Set::new(3, places, turns, sizes, list);
    let rays: Vec<Ray> = (0..6_000)
        .map(|i| {
            // some begin inside
            let far = if i % 4 == 0 { 0.6 } else { 3.0 };
            let from = rendom_core::math::scale(dice.way(), far);
            toward(from, dice.place([-0.7; 3], [0.7; 3]))
        })
        .collect();
    let slate = Some(Look::defaults().slate);
    let (all, free) = card(vec![set.pieces(slate)]).ask(24, &set.resting(), pixel, &rays, 1);
    let mut alone: Vec<(f32, u32, Vec3)> = vec![(f32::INFINITY, 0, [0.0; 3]); rays.len()];
    for row in 0..24 {
        let one = Set {
            rest: vec![set.rest[row]],
            of: vec![1],
            list: vec![set.list[row].clone()],
        };
        let (hits, _) = card(vec![one.pieces(slate)]).ask(1, &one.resting(), pixel, &rays, 1);
        for (best, hit) in alone.iter_mut().zip(&hits[0]) {
            if hit.distance >= 0.0 && hit.distance < best.0 {
                *best = (hit.distance, hit.piece, hit.normal);
            }
        }
    }
    let (mut met, mut other) = (0, 0);
    for (i, (hit, (t, piece, _))) in all[0].iter().zip(&alone).enumerate() {
        let same = match hit.distance >= 0.0 {
            false => t.is_infinite(),
            // the step of a march is as fine as a tenth of a pixel
            true => {
                (hit.distance - t).abs() < pixel
                    && (hit.piece == *piece || (hit.distance - t).abs() < 1e-4)
            }
        };
        met += usize::from(hit.distance >= 0.0);
        other += usize::from(!same);
        assert!(
            same || other < 6,
            "ray {i} {:?}: together {hit:?}, alone {t} {piece}",
            rays[i]
        );
    }
    let shadows = all[0]
        .iter()
        .zip(&free)
        .filter(|(hit, free)| (hit.distance >= 0.0) == (**free == 1))
        .count();
    println!("{met} met, {other} other than alone, {shadows} shadows other than the hits");
    // a shadow ray takes longer steps along a relief and may see a finest ledge differently
    assert!(met > 5_000 && shadows < 60, "{met} {shadows}");
}

/// While the camera goes away, the relief becomes shade. From one step to the next no hit may jump: each moves by much
/// less than a pixel, and hardly any ray meets another stone.
#[test]
fn a_relief_fades_without_a_jump() {
    let mut dice = Dice(40_000);
    let list: Vec<Shape> = (0..36).map(|_| dice.body()).collect();
    let places = (0..36)
        .map(|i| [0.8 * (i % 6) as f32, 0.0, 0.8 * (i / 6) as f32])
        .collect();
    let turns = (0..36).map(|_| dice.turn()).collect();
    let sizes = (0..36).map(|_| dice.place([0.6; 3], [0.9; 3])).collect();
    let set = Set::new(3, places, turns, sizes, list);
    let now = set.resting();
    // one way for all, as seen from far
    let rays: Vec<Ray> = (0..4_000)
        .map(|_| {
            let [x, _, z] = dice.place([-0.3; 3], [4.3; 3]);
            Ray {
                from: [x, -10.0, z],
                farthest: 50.0,
                way: [0.0, 1.0, 0.0],
                travelled: 0.0,
            }
        })
        .collect();
    let slate = Stone {
        bevel: 0.015,
        ..Look::defaults().slate
    };
    let mut card = card(vec![set.pieces(Some(slate))]);
    let mut before: Option<Vec<Hit>> = None;
    let (mut worst, mut worst_other) = (0.0f32, 0);
    for step in 0..80 {
        // from 3 mm to 50 mm on the stone
        let pixel = 0.003 * 1.036f32.powi(step);
        let hits = card.ask(36, &now, pixel / 10.0, &rays, 1).0.remove(0);
        if let Some(before) = &before {
            let mut moved = Vec::new();
            let mut other = 0;
            for (a, b) in before.iter().zip(&hits) {
                match (a.distance >= 0.0, b.distance >= 0.0) {
                    (true, true) if a.piece == b.piece => {
                        // across the surface: along a grazing ray the same way looks much longer
                        moved.push(
                            (a.distance - b.distance).abs()
                                * a.normal[1].abs().min(b.normal[1].abs())
                                / pixel,
                        )
                    }
                    (false, false) => {}
                    _ => other += 1,
                }
            }
            moved.sort_by(f32::total_cmp);
            // the last hundredth lies along edges, where a ray slips from one side to the other
            worst = worst.max(moved[moved.len() * 99 / 100]);
            worst_other = worst_other.max(other);
        }
        before = Some(hits);
    }
    println!(
        "in one step at most {worst:.3} pixels across the surface, {worst_other} of 4000 rays met something else"
    );
    assert!(worst < 0.15 && worst_other < 40, "{worst} {worst_other}");
}

/// A block of slate cut into parts that lie where they were: rays meet what they meet on the whole block. Near, where its
/// relief fades, and far away. Without the word `cut` each part would be set in there, too, and show a groove.
#[test]
fn cut_faces_show_no_seam() {
    let sharp = Shape::from_faces(BLOCK).with_edges(0.0, 0.0, 0.0);
    parts_are_the_whole(&sharp, true, |part, _| part.with_edges(0.0, 0.0, 0.0));
}

/// With bevels and chips of slate along the outer edges, a part has to know the whole. The whole is a plain box here.
#[test]
fn parts_of_a_box_keep_its_edges() {
    let block = Shape::from_faces(BLOCK);
    parts_are_the_whole(&block, false, |part, _| part);
}

/// The same with a stone of the mason, slanted on two sides.
#[test]
fn parts_of_a_stone_keep_its_edges() {
    let mut wedge = Shape::from_faces(BLOCK);
    wedge.faces[0] = [1.0, 0.35, 0.0, 0.6];
    wedge.faces[4] = [0.0, 0.3, 1.0, 0.3];
    parts_are_the_whole(&wedge, true, |part, _| part);
}

const BLOCK: [[f32; 4]; 6] = [
    [1.0, 0.0, 0.0, 0.6],
    [-1.0, 0.0, 0.0, 0.6],
    [0.0, 1.0, 0.0, 0.25],
    [0.0, -1.0, 0.0, 0.25],
    [0.0, 0.0, 1.0, 0.3],
    [0.0, 0.0, -1.0, 0.3],
];

/// `shaped`: the whole is drawn as a shape, not as the built-in box. `edges` changes the parts.
fn parts_are_the_whole(whole: &Shape, shaped: bool, edges: impl Fn(Shape, usize) -> Shape) {
    let planes = [
        [0.9, 0.3, 0.2, 0.05],
        [-0.5, 0.1, 0.8, 0.02],
        [0.2, -0.9, 0.3, 0.03],
    ];
    let sub = rendom_core::math::sub;
    let from = |part: &Shape| Whole {
        shape: u32::from(shaped),
        place: sub(part.middle(), whole.middle()),
        size: whole.size(),
    };
    let parts = |told: bool| -> Vec<Shape> {
        let part = |sides: usize| {
            let mut shape = edges(Shape::from_faces(whole.faces.clone()), sides);
            for (i, plane) in planes.iter().enumerate() {
                let side = if sides >> i & 1 == 1 { -1.0 } else { 1.0 };
                shape.faces.push(plane.map(|x| x * side));
            }
            if told {
                shape.cut = vec![6, 7, 8];
            }
            shape
        };
        let there = (0..8).map(part).filter(|shape| shape.body().is_ok());
        // sharp parts need nothing of their whole
        there
            .map(|part| Shape {
                of: (told && part.bevel.is_none()).then(|| from(&part)),
                ..part
            })
            .collect()
    };
    // all parts hold the pattern where the block holds it, and have its seed
    let set = |bodies: Vec<Shape>, of: Vec<u32>, list: Vec<Shape>| {
        let count = bodies.len();
        let middles: Vec<Vec3> = bodies.iter().map(Shape::middle).collect();
        let anchors = middles.iter().map(|m| [-m[0], -m[1], -0.3 - m[2]]);
        let table = Table::default()
            .with("id", Column::U32((1..=count as u32).collect()))
            .with("seed", Column::U32(vec![77; count]))
            .with("anchor_place", Column::Vec3(anchors.collect()))
            .with("rest_place", Column::Vec3(middles))
            .with("pattern_offset", Column::Vec3(vec![[3.0, 5.0, 7.0]; count]))
            .with(
                "full_size",
                Column::Vec3(bodies.iter().map(Shape::size).collect()),
            );
        Set {
            rest: table.pieces(ObjectId(2)).unwrap(),
            of,
            list,
        }
    };
    let mut dice = Dice(50_000);
    let rays: Vec<Ray> = (0..20_000)
        .map(|i| {
            let from = rendom_core::math::scale(dice.way(), 3.0);
            let mut to = dice.place([-0.6, -0.25, -0.3], [0.6, 0.25, 0.3]);
            if i % 2 == 0 {
                // half of them go where an edge may be
                let axis = i / 2 % 3;
                to[axis] = to[axis].signum() * [0.59, 0.24, 0.29][axis];
            }
            toward(from, to)
        })
        .collect();
    let slate = Some(Look::defaults().slate);
    for pixel in [3e-4, 3e-3, 6e-3, 1.2e-2, 3e-2] {
        let ask = |set: Set| {
            let now = set.resting();
            let (mut hits, free) =
                card(vec![set.pieces(slate)]).ask(now.len(), &now, pixel / 3.0, &rays, 1);
            (hits.remove(0), free)
        };
        let one = whole.clone();
        let whole = ask(set(
            vec![one.clone()],
            vec![u32::from(shaped)],
            vec![one.clone()],
        ));
        let compare = |told: bool| {
            let bodies = parts(told);
            let of = (2..2 + bodies.len() as u32).collect();
            let list = std::iter::once(one.clone()).chain(bodies.clone());
            let (hits, free) = ask(set(bodies, of, list.collect()));
            let (mut met, mut elsewhere, mut turned) = (0, 0, 0);
            for (a, b) in whole.0.iter().zip(&hits) {
                match (a.distance >= 0.0, b.distance >= 0.0) {
                    (true, true) => {
                        met += 1;
                        let off = rendom_core::math::dot(sub(a.place, b.place), a.normal).abs();
                        elsewhere += usize::from(off > 0.3 * pixel);
                        turned += usize::from(rendom_core::math::dot(a.normal, b.normal) < 0.98);
                    }
                    (false, false) => {}
                    _ => elsewhere += 1,
                }
            }
            let shadows = whole.1.iter().zip(&free).filter(|(a, b)| a != b).count();
            println!(
                "pixel {pixel}, told {told}: {met} met, {elsewhere} elsewhere, {turned} other normals, {shadows} other shadows"
            );
            (met, elsewhere, turned, shadows)
        };
        let (met, elsewhere, turned, shadows) = compare(true);
        let without = compare(false);
        assert!(met > 14_000, "{met}");
        assert!(
            elsewhere < 25 && turned < 60 && shadows < 25,
            "{elsewhere} {turned} {shadows}"
        );
        assert!(without.1 + without.2 > 3 * (elsewhere + turned));
    }
}

#[test]
fn a_bad_shape_is_refused_by_name() {
    let mut open = cube();
    open.name = "lid".into();
    open.faces.pop();
    let mut set = Set::new(
        3,
        vec![[0.0; 3]],
        vec![[0.0, 0.0, 0.0, 1.0]],
        vec![[1.0; 3]],
        vec![open],
    );
    let refuse = |set: &Set| {
        let world = World {
            pieces: vec![set.pieces(None)],
            ..World::default()
        };
        Geometry::new(&GPU, &mut Kernels::new(&GPU, Compiler::new()), &world)
            .err()
            .unwrap()
    };
    let error = refuse(&set);
    assert_eq!(error.code, "shape.open");
    assert!(error.message.contains("\"lid\""), "{}", error.message);
    set.of = vec![2];
    assert_eq!(refuse(&set).code, "shape.unknown");
    set.of = vec![1, 1];
    assert_eq!(refuse(&set).code, "shape.length");
    // a part of itself, and one of a stone that is not there
    set.of = vec![1];
    set.list = vec![cube()];
    for (shape, size) in [(1, 1.0), (2, 1.0), (0, 0.0)] {
        let (place, size) = ([0.0; 3], [size; 3]);
        set.list[0].of = Some(Whole { shape, place, size });
        assert_eq!(refuse(&set).code, "shape.whole", "{shape}");
    }
}
