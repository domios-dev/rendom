//! Named shapes on the card against their plain versions.
use rendom_core::math::{Turn, Vec3, add, normalize, rotate, rotate_back, sub, turn_around};
use rendom_core::random::{of_element, unit};
use rendom_core::{Column, Hit, ObjectId, PieceNow, Ray, Table, Tick};
use rendom_geometry::*;
use rendom_gpu::{Device, DeviceOptions};
use rendom_graph::{Graph, Kernels, Runner};
use rendom_kit::Shape;
use rendom_shader::Compiler;

struct Dice(u32);
impl Dice {
    fn between(&mut self, low: f32, high: f32) -> f32 {
        self.0 += 1;
        low + (high - low) * unit(of_element(4242, self.0))
    }
    fn place(&mut self, half: Vec3) -> Vec3 {
        half.map(|h| self.between(-h, h))
    }
}

/// One object with a named shape, as the scene would give it.
struct Thing {
    shape: Shape,
    kind: usize,
    size: Vec3,
    seed: u32,
    at: Vec3,
    turn: Turn,
    values: Vec<f32>,
}

impl Thing {
    fn distance(&self, place: Vec3) -> f32 {
        let own = rotate_back(self.turn, sub(place, self.at));
        self.shape.distance(own, self.size, self.seed, &self.values).unwrap()
    }
}

/// Where a ray comes out of the air into the first thing, in short steps and with no box.
fn walk(things: &[Thing], from: Vec3, way: Vec3) -> Option<(f32, usize)> {
    let mut t = 0.0;
    while t < 200.0 {
        let place = add(from, way.map(|x| x * t));
        let near = things.iter().map(|thing| thing.distance(place)).enumerate();
        let (n, d) = near.min_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
        if d < 1e-4 {
            return Some((t, n));
        }
        t += d.max(2e-5);
    }
    None
}

/// 60 things of five kinds, each with its own size, turn, seed and values. They are asked twice by the same kernels: the
/// second time all have moved, turned and changed their values. 6,000 rays each time meet what the plain versions say.
#[test]
fn sixty_named_shapes_are_met_where_their_plain_versions_are() {
    let mut dice = Dice(0);
    let kinds = rendom_kit::shapes();
    let mut things: Vec<Thing> = (0..60)
        .map(|n| {
            let shape = kinds[n % 5].clone();
            let wide = dice.between(1.0, 2.6);
            Thing {
                kind: n % 5,
                size: [wide, wide * dice.between(0.6, 1.0), wide * dice.between(0.7, 3.0)],
                seed: n as u32,
                at: [0.0; 3],
                turn: [0.0, 0.0, 0.0, 1.0],
                values: shape.values_of(&[].into()).unwrap(),
                shape,
            }
        })
        .collect();
    let tables: Vec<_> = (0..)
        .zip(&things)
        .map(|(n, thing)| {
            let table = Table::default()
                .with("id", Column::U32(vec![1]))
                .with("seed", Column::U32(vec![thing.seed]))
                .with("rest_place", Column::Vec3(vec![thing.at]))
                .with("anchor_place", Column::Vec3(vec![[0.0; 3]]))
                .with("full_size", Column::Vec3(vec![thing.size]));
            table.pieces(ObjectId(100 + n)).unwrap()
        })
        .collect();
    let first: Vec<Vec<f32>> = things.iter().map(|thing| thing.values.clone()).collect();
    let pieces = tables.iter().zip(&things).zip(&first);
    let pieces = pieces.map(|((rest, thing), values)| Pieces {
        rest,
        stone: None,
        seen: Seen::Both,
        casts: true,
        shapes: Shapes {
            form: Some(Form {
                kind: thing.kind,
                values,
            }),
            ..Shapes::default()
        },
        copies: None,
    });
    let engine = |shape| FormKind { shape, file: None };
    let world = World {
        pieces: pieces.collect(),
        forms: kinds.into_iter().map(engine).collect(),
        ..World::default()
    };
    let options = DeviceOptions {
        validation: true,
        ..Default::default()
    };
    let gpu = Device::new(options).unwrap();
    let mut kernels = Kernels::new(&gpu, Compiler::new());
    let mut geometry = Geometry::new(&gpu, &mut kernels, &world).unwrap();
    let mut runner = Runner::new(&gpu);
    for round in 0..2 {
        for (n, thing) in things.iter_mut().enumerate() {
            let column = [n % 10, n / 10].map(|x| x as f32);
            thing.at = add(
                [4.0 * column[0] - 18.0, 4.0 * column[1] - 10.0, 0.0],
                dice.place([0.6, 0.6, 1.0]),
            );
            let axis = normalize(dice.place([1.0; 3]));
            thing.turn = turn_around(axis, dice.between(-3.0, 3.0));
            if round == 1 {
                let knobs = thing.shape.values.iter();
                thing.values = knobs
                    .map(|knob| match knob.range {
                        rendom_core::Range::Numbers([low, high]) => dice.between(low, high),
                        _ => panic!("no number"),
                    })
                    .collect();
            }
        }
        let now: Vec<PieceNow> = (0..)
            .zip(tables.iter().zip(&things))
            .map(|(row, (rest, thing))| PieceNow {
                place: thing.at,
                turn: thing.turn,
                at_rest: 0,
                ..rest[0].resting(row)
            })
            .collect();
        let mut rays = Vec::new();
        while rays.len() < 6000 {
            let from = dice.place([24.0, 16.0, 9.0]);
            if things.iter().any(|thing| thing.distance(from) < 2e-3) {
                continue;
            }
            let aim = &things[(60.0 * dice.between(0.0, 0.999)) as usize];
            let to = add(aim.at, rotate(aim.turn, dice.place(aim.size.map(|x| 0.5 * x))));
            rays.push(Ray {
                from,
                farthest: 200.0,
                way: normalize(sub(to, from)),
                travelled: 0.0,
            });
        }
        let mut g = Graph::new("forms");
        let mut frame = geometry.frame(&mut g, &[0; 60]).unwrap();
        let places = g.temp_buffer("places", PIECE_BYTES * 60);
        g.upload(places, &now);
        let values: Vec<f32> = things.iter().flat_map(|thing| thing.values.clone()).collect();
        assert_eq!(values.len(), geometry.form_count());
        let own = g.temp_buffer("values", 4 * values.len() as u64);
        g.upload(own, &values);
        frame.form_values(own);
        let moment = Moment {
            tick: Tick(0),
            frame: 0,
            field: [[0.0; 3]; 2],
            pixel: 3e-4,
            values: None,
            lean: None,
        };
        frame.sample(&mut g, Some(places), moment).unwrap();
        let count = rays.len() as u32;
        let list = g.temp_buffer("rays", RAY_BYTES * u64::from(count));
        g.upload(list, &rays);
        let hits = g.temp_buffer("hits", HIT_BYTES * u64::from(count));
        frame.trace(&mut g, list, hits, [count, 1], false);
        let free = g.temp_buffer("free", 4 * u64::from(count));
        frame.shadow(&mut g, list, free, [count, 1], 1);
        let (hits, free) = (g.read_back(hits), g.read_back(free));
        frame.end(&mut g);
        let done = runner.run(g).unwrap();
        let counts = geometry.finish(&done, frame).unwrap();
        assert_eq!(counts.refused, 0);
        assert!(counts.carved_ran_out * 500 < counts.rays, "{counts:?}");
        let hits = done.values::<Hit>(hits).unwrap();
        let free = done.values::<u32>(free).unwrap();
        let (mut met, mut wrong) = (0, 0);
        for (i, ray) in rays.iter().enumerate() {
            let hit = &hits[i];
            assert_eq!(free[i] == 1, hit.distance < 0.0, "shadow of ray {i}");
            let same = match walk(&things, ray.from, ray.way) {
                None => hit.distance < 0.0,
                Some((t, n)) => {
                    let out: f32 = (0..3).map(|k| hit.normal[k] * ray.way[k]).sum();
                    hit.distance >= 0.0
                        && hit.object == 100 + n as u32
                        && (hit.distance - t).abs() * out.abs().max(0.05) < 1.5e-3
                }
            };
            met += usize::from(hit.distance >= 0.0);
            wrong += usize::from(!same);
        }
        println!("round {round}: {met} met, {wrong} differ");
        assert!(met > 3000, "{met}");
        // rays that graze an edge
        assert!(wrong * 200 < rays.len(), "{wrong} of {}", rays.len());
    }
}
