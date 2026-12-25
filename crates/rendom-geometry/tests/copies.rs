//! Copies of models against the same bodies written out, and against a plain calculation.

use rendom_core::math::{
    Vec3, add, cross, dot, normalize, rotate, rotate_back, scale, sub, turn_after, turn_around,
};
use rendom_core::random::{of_element, unit};
use rendom_core::{Column, Hit, ObjectId, PieceNow, PieceRest, Ray, Shape, Table, Tick};
use rendom_geometry::{
    Copies, Geometry, HIT_BYTES, Model, Moment, PIECE_BYTES, Pieces, RAY_BYTES, Seen, Shapes, World,
};
use rendom_gpu::{Device, DeviceOptions};
use rendom_graph::{Graph, Kernels, Runner};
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
        unit(of_element(self.0, 7))
    }
    fn place(&mut self, low: Vec3, high: Vec3) -> Vec3 {
        [0, 1, 2].map(|i| low[i] + (high[i] - low[i]) * self.next())
    }
    fn way(&mut self) -> Vec3 {
        loop {
            let p = self.place([-1.0; 3], [1.0; 3]);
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

/// Bodies of one object of a model, anywhere round its zero.
fn bodies(dice: &mut Dice, object: u32, count: u32) -> Vec<PieceRest> {
    let mut each = |low: f32, high: f32| -> Vec<Vec3> {
        (0..count)
            .map(|_| dice.place([low; 3], [high; 3]))
            .collect()
    };
    let (places, sizes, colours) = (each(-0.6, 0.6), each(0.1, 0.5), each(0.2, 1.0));
    let turns = (0..count).map(|_| dice.turn()).collect();
    let table = Table::default()
        .with("id", Column::U32((1..=count).collect()))
        .with("rest_place", Column::Vec3(places))
        .with("full_size", Column::Vec3(sizes))
        .with("colour", Column::Vec3(colours))
        .with("rest_turn", Column::Turn(turns));
    table.pieces(ObjectId(object)).unwrap()
}

/// Two models, one of them of two objects, and 40 copies of them.
struct Set {
    models: [Vec<Vec<PieceRest>>; 2],
    rest: Vec<PieceRest>,
    variant: Vec<u32>,
    scale: Vec<f32>,
    lean: Vec<Vec3>,
    /// Stones of a mason for the bodies, one after the other and a box between them; empty: all are boxes.
    list: Vec<Shape>,
}

/// Numbers of the shapes of the bodies of any object.
const OF: [u32; 6] = [1, 2, 0, 1, 2, 0];

const COPIES: usize = 40;

impl Set {
    fn new(seed: u32, lean: f32) -> Self {
        let mut dice = Dice(seed);
        let models = [
            vec![bodies(&mut dice, 11, 5), bodies(&mut dice, 12, 4)],
            vec![bodies(&mut dice, 13, 3)],
        ];
        let sizes: Vec<f32> = (0..COPIES).map(|_| 0.5 + dice.next()).collect();
        let mut leans = || {
            (0..COPIES)
                .map(|_| [lean * (2.0 * dice.next() - 1.0), lean * dice.next(), 0.0])
                .collect()
        };
        let lean = leans();
        let table = Table::default()
            .with("id", Column::U32((1..=COPIES as u32).collect()))
            .with(
                "rest_place",
                Column::Vec3(
                    (0..COPIES)
                        .map(|_| dice.place([-3.0; 3], [3.0; 3]))
                        .collect(),
                ),
            )
            .with(
                "rest_turn",
                Column::Turn((0..COPIES).map(|_| dice.turn()).collect()),
            )
            .with(
                "full_size",
                Column::Vec3(sizes.iter().map(|s| [3.0 * s; 3]).collect()),
            )
            .with("anchor_place", Column::Vec3(vec![[0.0; 3]; COPIES]))
            .with(
                "colour",
                Column::Vec3(
                    (0..COPIES)
                        .map(|_| dice.place([0.5; 3], [1.0; 3]))
                        .collect(),
                ),
            );
        Self {
            models,
            rest: table.pieces(ObjectId(3)).unwrap(),
            variant: (0..COPIES as u32).map(|i| i % 3 % 2).collect(),
            scale: sizes,
            lean,
            list: Vec::new(),
        }
    }

    fn of_stones(self) -> Self {
        let stone = |name: &str| {
            let stone = rendom_parts::STONES.iter().find(|stone| stone.name == name).unwrap();
            stone.shape(&Default::default()).unwrap()
        };
        Self {
            list: vec![stone("wedge"), stone("corbel")],
            ..self
        }
    }

    /// The shapes of an object with so many bodies.
    fn shapes(&self, count: usize) -> Shapes<'_> {
        match self.list.is_empty() {
            true => Shapes::default(),
            false => Shapes {
                of: &OF[..count],
                list: &self.list,
                ..Shapes::default()
            },
        }
    }

    /// Half of them fly, turned and partly grown.
    fn now(&self, seed: u32) -> Vec<PieceNow> {
        let mut dice = Dice(seed);
        let all = self.rest.iter().zip(0..).map(|(rest, row)| match row {
            row if row < COPIES as u32 / 2 => rest.resting(row),
            row => PieceNow {
                place: add(rest.rest_place, dice.place([-1.0; 3], [1.0; 3])),
                turn: dice.turn(),
                size: scale(rest.full_size, 0.4 + 0.6 * dice.next()),
                at_rest: 0,
                row,
            },
        });
        all.collect()
    }

    /// Each body of each copy: the copy's row and the record of the body in its model.
    fn all(&self) -> impl Iterator<Item = (usize, PieceRest)> + '_ {
        (0..COPIES).flat_map(|row| {
            let model = &self.models[self.variant[row] as usize];
            model.iter().flatten().map(move |body| (row, *body))
        })
    }
}

fn pieces(rest: &[PieceRest], stone: Option<Stone>) -> Pieces<'_> {
    Pieces {
        rest,
        stone,
        seen: Seen::Both,
        casts: true,
        shapes: Shapes::default(),
        copies: None,
    }
}

fn ask(
    world: World,
    landed: usize,
    now: &[PieceNow],
    pixel: f32,
    rays: &[Ray],
    wind: Option<&[Vec3]>,
) -> (Vec<Hit>, Vec<u32>) {
    let _one = ONE.lock().unwrap_or_else(PoisonError::into_inner);
    let mut kernels = Kernels::new(&GPU, Compiler::new());
    let mut geometry = Geometry::new(&GPU, &mut kernels, &world).unwrap();
    let mut runner = Runner::new(&GPU);
    let mut g = Graph::new("copies");
    let mut frame = geometry.frame(&mut g, &[landed]).unwrap();
    let places = g.temp_buffer("places", PIECE_BYTES * now.len() as u64);
    g.upload(places, now);
    let lean = wind.map(|leans| {
        let lean = g.temp_buffer("lean", 12 * leans.len() as u64);
        g.upload(lean, leans);
        lean
    });
    let moment = Moment {
        tick: Tick(0),
        frame: 0,
        field: [[0.0; 3]; 2],
        pixel,
        values: None,
        lean,
    };
    frame.sample(&mut g, Some(places), moment).unwrap();
    let count = rays.len() as u32;
    let list = g.temp_buffer("rays", RAY_BYTES * rays.len() as u64);
    g.upload(list, rays);
    let (hits, free) = (
        g.temp_buffer("hits", HIT_BYTES * u64::from(count)),
        g.temp_buffer("free", 4 * u64::from(count)),
    );
    frame.trace(&mut g, list, hits, [count, 1], false);
    frame.shadow(&mut g, list, free, [count, 1], 1);
    let (hits, free) = (g.read_back(hits), g.read_back(free));
    frame.end(&mut g);
    let done = runner.run(g).unwrap();
    let counts = geometry.finish(&done, frame).unwrap();
    assert_eq!((counts.refused, counts.ran_out), (0, 0));
    (
        done.values::<Hit>(hits).unwrap().to_vec(),
        done.values::<u32>(free).unwrap().to_vec(),
    )
}

fn rays(seed: u32, count: usize) -> Vec<Ray> {
    let mut dice = Dice(seed);
    let one = |_| {
        let from = scale(dice.way(), 7.0);
        let to = dice.place([-3.0; 3], [3.0; 3]);
        Ray {
            from,
            farthest: 1000.0,
            way: normalize(sub(to, from)),
            travelled: 0.0,
        }
    };
    (0..count).map(one).collect()
}

/// With the stone of this look, or none.
fn world<'a>(set: &'a Set, stone: Option<Stone>) -> World<'a> {
    let model = |objects: &'a Vec<Vec<PieceRest>>| Model {
        pieces: objects
            .iter()
            .map(|rest| Pieces {
                shapes: set.shapes(rest.len()),
                ..pieces(rest, stone)
            })
            .collect(),
    };
    let copies = Copies {
        of: &[0, 1],
        variant: &set.variant,
        scale: &set.scale,
        lean: &set.lean,
    };
    World {
        models: set.models.iter().map(model).collect(),
        pieces: vec![Pieces {
            copies: Some(copies),
            ..pieces(&set.rest, None)
        }],
        ..World::default()
    }
}

/// A copy that is written out is the same to every ray: place, normal, pattern, and all that a look asks for.
#[test]
fn a_copy_is_what_its_bodies_would_be() {
    let set = Set::new(1000, 0.0);
    let rays = rays(5000, 25_000);
    let single: Vec<PieceRest> = set
        .all()
        .map(|(row, body)| body.in_copy(&set.rest[row], set.scale[row], [0.0; 3]))
        .collect();
    let resting = |rest: &[PieceRest]| -> Vec<PieceNow> {
        rest.iter()
            .zip(0..)
            .map(|(r, row)| r.resting(row))
            .collect()
    };
    // which shape each of the single ones has
    let model = |row: usize| set.models[set.variant[row] as usize].iter();
    let of: Vec<u32> = (0..COPIES)
        .flat_map(|row| model(row).flat_map(|object| &OF[..object.len()]))
        .copied()
        .collect();
    let shaped = Set::new(1000, 0.0).of_stones();
    for (set, stone, pixel) in [
        (&set, None, 1e-3),
        (&set, Some(Look::defaults().slate), 1e-3),
        (&set, Some(Look::defaults().slate), 2e-2),
        (&shaped, None, 1e-3),
        (&shaped, Some(Look::defaults().slate), 1e-3),
        (&shaped, Some(Look::defaults().slate), 2e-2),
    ] {
        let (a, free) = ask(
            world(set, stone),
            COPIES,
            &resting(&set.rest),
            pixel,
            &rays,
            None,
        );
        let plain = World {
            pieces: vec![Pieces {
                shapes: match set.list.is_empty() {
                    true => Shapes::default(),
                    false => Shapes {
                        of: &of,
                        list: &set.list,
                        ..Shapes::default()
                    },
                },
                ..pieces(&single, stone)
            }],
            ..World::default()
        };
        let (b, plain_free) = ask(plain, single.len(), &resting(&single), pixel, &rays, None);
        let (mut met, mut other, mut turned) = (0, 0, 0);
        let mut far = [0.0f32; 2];
        for (a, b) in a.iter().zip(&b) {
            if (a.distance >= 0.0) != (b.distance >= 0.0) || (a.object, a.piece) != (b.object, b.piece) {
                other += 1;
                continue;
            }
            if a.distance < 0.0 {
                continue;
            }
            met += 1;
            assert_eq!((a.object, a.seed), (b.object, b.seed));
            let near =
                |a: Vec3, b: Vec3, most: f32| a.iter().zip(b).all(|(a, b)| (a - b).abs() < most);
            assert!(
                near(a.colour, b.colour, 1e-5) && near(a.pattern_offset, b.pattern_offset, 1e-4),
                "{a:?} {b:?}"
            );
            let turn = a
                .turn
                .iter()
                .zip(b.turn)
                .map(|(a, b)| a * b)
                .sum::<f32>()
                .abs();
            assert!(turn > 0.99999, "{a:?} {b:?}");
            if dot(a.normal, b.normal) < 0.999 {
                turned += 1;
                continue;
            }
            far[0] = far[0].max((a.distance - b.distance).abs());
            far[1] = far[1].max(
                sub(a.pattern_point, b.pattern_point)
                    .into_iter()
                    .map(f32::abs)
                    .fold(0.0, f32::max),
            );
        }
        let shadows = free.iter().zip(&plain_free).filter(|(a, b)| a != b).count();
        println!(
            "{met} met, {other} other bodies, {turned} other normals, {shadows} other shadows, farthest {far:?} m, pixel {pixel}, stone {}",
            stone.is_some()
        );
        assert!(met > 10_000 && other < 10 && turned < 10 && shadows < 10);
        assert!(
            far.iter()
                .all(|x| *x < if stone.is_some() { pixel * 3.0 } else { 2e-4 }),
            "{far:?}"
        );
    }
}

/// Where a ray meets a body in a leaning copy that is flying and half grown, by formula: distance, normal, pattern.
fn by_hand(set: &Set, now: &[PieceNow], ray: &Ray) -> Option<(f32, Vec3, Vec3, u32)> {
    let mut best: Option<(f32, Vec3, Vec3, u32)> = None;
    for (row, body) in set.all() {
        let (copy, lean, size) = (&now[row], set.lean[row], set.scale[row]);
        let grown = copy.size[0] / set.rest[row].full_size[0];
        // the space of the body, as a table of three ways and a place
        let turn = turn_after(copy.turn, body.rest_turn);
        let leaned = |v: Vec3| [v[0] + lean[0] * v[2], v[1] + lean[1] * v[2], v[2]];
        let ways = [0, 1, 2].map(|i| {
            let mut unit = [0.0; 3];
            unit[i] = grown;
            leaned(rotate(turn, unit))
        });
        let middle = add(
            copy.place,
            leaned(scale(
                rotate(copy.turn, scale(body.rest_place, size)),
                grown,
            )),
        );
        let det = dot(ways[0], cross(ways[1], ways[2]));
        let own = |v: Vec3| {
            [
                dot(v, cross(ways[1], ways[2])) / det,
                dot(v, cross(ways[2], ways[0])) / det,
                dot(v, cross(ways[0], ways[1])) / det,
            ]
        };
        let (from, way) = (own(sub(ray.from, middle)), own(ray.way));
        let (mut enter, mut leave, mut side) = (f32::MIN, f32::MAX, 0);
        for i in 0..3 {
            let half = 0.5 * size * body.full_size[i];
            let (a, b) = ((-half - from[i]) / way[i], (half - from[i]) / way[i]);
            if a.min(b) > enter {
                (enter, side) = (a.min(b), i);
            }
            leave = leave.min(a.max(b));
        }
        if enter <= 0.0 || enter >= leave || best.is_some_and(|b| b.0 <= enter) {
            continue;
        }
        let normal = cross(ways[(side + 1) % 3], ways[(side + 2) % 3]);
        let normal = scale(
            normalize(normal),
            if dot(normal, ray.way) > 0.0 {
                -1.0
            } else {
                1.0
            },
        );
        let anchor = scale(body.anchor_place, size);
        let pattern = rotate_back(body.anchor_turn, sub(add(from, scale(way, enter)), anchor));
        best = Some((
            enter,
            normal,
            pattern,
            of_element(set.rest[row].id, body.id),
        ));
    }
    best
}

#[test]
fn a_copy_that_leans_flies_and_grows_is_met_where_it_is() {
    let set = Set::new(2000, 0.4);
    let now = set.now(3000);
    let rays = rays(6000, 30_000);
    let (hits, free) = ask(world(&set, None), COPIES / 2, &now, 1e-3, &rays, None);
    // The same lean from the wind of this moment, over tables that say something else. What has landed keeps its own.
    let mut calm = Set::new(2000, 0.4);
    calm.lean[COPIES / 2..].fill([0.3, -0.3, 0.0]);
    let blown = ask(world(&calm, None), COPIES / 2, &now, 1e-3, &rays, Some(&set.lean));
    assert!(bytemuck::cast_slice::<_, u8>(&hits) == bytemuck::cast_slice::<_, u8>(&blown.0) && free == blown.1);
    let still = ask(world(&calm, None), COPIES / 2, &now, 1e-3, &rays, None);
    assert!(hits.iter().zip(&still.0).filter(|(a, b)| a.piece != b.piece).count() > 1000);
    let (mut met, mut other, mut worst) = (0, 0, [0.0f32, 1.0, 0.0]);
    for ((ray, hit), free) in rays.iter().zip(&hits).zip(&free) {
        let plain = by_hand(&set, &now, ray);
        assert_eq!(hit.distance < 0.0, *free == 1);
        match plain {
            None if hit.distance < 0.0 => {}
            Some((t, normal, pattern, id)) if hit.piece == id => {
                met += 1;
                worst[0] = worst[0].max((t - hit.distance).abs());
                if dot(normal, hit.normal) < 0.999 {
                    other += 1;
                    continue;
                }
                worst[1] = worst[1].min(dot(normal, hit.normal));
                worst[2] = worst[2].max(
                    sub(pattern, hit.pattern_point)
                        .into_iter()
                        .map(f32::abs)
                        .fold(0.0, f32::max),
                );
            }
            _ => other += 1,
        }
    }
    println!(
        "{met} met, {other} other, farthest {} m, normal {}, pattern {} m",
        worst[0], worst[1], worst[2]
    );
    assert!(met > 10_000 && other < 10 && worst[0] < 2e-4 && worst[2] < 5e-4);
}
