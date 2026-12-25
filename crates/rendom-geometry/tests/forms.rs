//! Named shapes on the card against their plain versions.
use rendom_core::math::{Turn, Vec3, add, normalize, rotate, rotate_back, sub, turn_around};
use rendom_core::random::{of_element, unit};
use rendom_core::{Column, Hit, ObjectId, PieceNow, Ray, Table, Tick};
use rendom_geometry::*;
use rendom_gpu::{Device, DeviceOptions};
use rendom_graph::{Graph, Kernels, Runner};
use rendom_kit::Shape;
use rendom_shader::Compiler;
use std::sync::{Mutex, PoisonError};

/// One device for a process, so one test at a time.
static ONE: Mutex<()> = Mutex::new(());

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
                layers: &[],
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
    let _one = ONE.lock().unwrap_or_else(PoisonError::into_inner);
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

/// Two things of one shape of a film, each with two grids of its own. Rays straight down meet the heights that the grids
/// give at their places, in the part of them that the shape sees.
#[test]
fn a_shape_reads_its_own_layers() {
    let folder = std::env::temp_dir().join(format!("rendom_relief_{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let file = folder.join("relief.slang");
    let text = "float relief(float3 p, ReliefIn my)\n{\n    float2 uv = p.xy / my.size.xy + 0.5;\n\
                    float high = my.hills.at(uv).x + my.steps.at(uv).w * my.steps.rest.wide;\n    return 0.5 * (p.z - high);\n}\n";
    std::fs::write(&file, text).unwrap();
    let shape = r#"{"name": "relief", "about": "hills", "file": "relief.slang", "layers": ["hills", "steps"]}"#;
    let shape: Shape = serde_json::from_str(shape).unwrap();
    let mut dice = Dice(900);
    // three grids: the first belongs to both things
    let counts = [[5u32, 4], [3, 7], [6, 2]];
    let grids = counts.map(|[across, down]| -> Vec<[f32; 4]> {
        (0..across * down)
            .map(|_| [0; 4].map(|_: u32| dice.between(-0.15, 0.15)))
            .collect()
    });
    let part = [0.2, 0.1, 0.7, 0.8];
    let numbers = |n: usize, part, wide| Numbers {
        count: counts[n],
        cells: &grids[n],
        part,
        wide,
    };
    let whole = [0.0, 0.0, 1.0, 1.0];
    let layers = [
        [numbers(0, whole, 1.0), numbers(1, part, 0.5)],
        [numbers(0, part, 1.0), numbers(2, whole, 2.0)],
    ];
    let at = |layer: &Numbers, u: f32, v: f32| -> [f32; 4] {
        let [left, low, right, top] = layer.part;
        let [across, down] = layer.count;
        let place = |share: f32, count: u32| (share * count as f32 - 0.5).clamp(0.0, count as f32 - 1.0);
        let x = place(left + u * (right - left), across);
        let y = place(1.0 - (low + v * (top - low)), down);
        let cell = |x: f32, y: f32| {
            let [x, y] = [x.min(across as f32 - 1.0), y.min(down as f32 - 1.0)];
            layer.cells[y as usize * across as usize + x as usize]
        };
        let (a, b) = (x.floor(), y.floor());
        std::array::from_fn(|k| {
            let row = |y| cell(a, y)[k] + (cell(a + 1.0, y)[k] - cell(a, y)[k]) * (x - a);
            row(b) + (row(b + 1.0) - row(b)) * (y - b)
        })
    };
    let size = [4.0, 3.0, 2.0];
    let middles = [[-3.0, 0.0, 0.0], [3.0, 1.0, 0.0]];
    let tables: Vec<_> = middles
        .iter()
        .zip(1..)
        .map(|(place, id)| {
            let table = Table::default()
                .with("id", Column::U32(vec![1]))
                .with("rest_place", Column::Vec3(vec![*place]))
                .with("full_size", Column::Vec3(vec![size]));
            table.pieces(ObjectId(id)).unwrap()
        })
        .collect();
    let pieces = tables.iter().zip(&layers).map(|(rest, layers)| Pieces {
        rest,
        stone: None,
        seen: Seen::Both,
        casts: true,
        shapes: Shapes {
            form: Some(Form {
                kind: 0,
                values: &[],
                layers,
            }),
            ..Shapes::default()
        },
        copies: None,
    });
    let world = World {
        pieces: pieces.collect(),
        forms: vec![FormKind {
            shape,
            file: Some(file),
        }],
        ..World::default()
    };
    let mut rays = Vec::new();
    let mut truth = Vec::new();
    for n in 0..2000 {
        let which = n % 2;
        let [u, v] = [dice.between(0.01, 0.99), dice.between(0.01, 0.99)];
        let foot = add(middles[which], [size[0] * (u - 0.5), size[1] * (v - 0.5), 3.0]);
        let [hills, steps] = &layers[which];
        truth.push(3.0 - at(hills, u, v)[0] - at(steps, u, v)[3] * steps.wide);
        rays.push(Ray {
            from: foot,
            farthest: 50.0,
            way: [0.0, 0.0, -1.0],
            travelled: 0.0,
        });
    }
    let options = DeviceOptions {
        validation: true,
        ..Default::default()
    };
    let _one = ONE.lock().unwrap_or_else(PoisonError::into_inner);
    let gpu = Device::new(options).unwrap();
    let mut kernels = Kernels::new(&gpu, Compiler::new());
    let mut geometry = Geometry::new(&gpu, &mut kernels, &world).unwrap();
    let mut g = Graph::new("layers");
    let mut frame = geometry.frame(&mut g, &[1; 2]).unwrap();
    let moment = Moment {
        tick: Tick(0),
        frame: 0,
        field: [[0.0; 3]; 2],
        pixel: 3e-4,
        values: None,
        lean: None,
    };
    frame.sample(&mut g, None, moment).unwrap();
    let count = rays.len() as u32;
    let list = g.temp_buffer("rays", RAY_BYTES * u64::from(count));
    g.upload(list, &rays);
    let hits = g.temp_buffer("hits", HIT_BYTES * u64::from(count));
    frame.trace(&mut g, list, hits, [count, 1], false);
    let hits = g.read_back(hits);
    frame.end(&mut g);
    let done = Runner::new(&gpu).run(g).unwrap();
    geometry.finish(&done, frame).unwrap();
    for (hit, truth) in done.values::<Hit>(hits).unwrap().iter().zip(&truth) {
        assert!((hit.distance - truth).abs() < 2e-3, "{} m, not {truth}", hit.distance);
    }
    std::fs::remove_dir_all(folder).unwrap();
}
