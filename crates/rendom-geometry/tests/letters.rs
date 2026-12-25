//! Words cut out by a layer of distances, against a slow walk through the same layer on the processor.
use rendom_core::math::{Turn, Vec3, add, normalize, rotate, rotate_back, sub, turn_around};
use rendom_core::random::{of_element, unit};
use rendom_core::{Column, Hit, ObjectId, PieceNow, PieceRest, Ray, Table, Tick};
use rendom_geometry::*;
use rendom_gpu::{Device, DeviceOptions};
use rendom_graph::{Graph, Kernels, Runner};
use rendom_letters::{BuiltinFont, DistanceLayer, LetteringSettings, LoadedFont, TextSpec};
use rendom_letters::{build_distance_layer, set_text};
use rendom_shader::{Compiler, ShaderSource};

const AT: Vec3 = [3.0, -2.0, 1.5];
const BEVEL: f32 = 0.012;

struct Dice(u32);
impl Dice {
    fn between(&mut self, low: f32, high: f32) -> f32 {
        self.0 += 1;
        low + (high - low) * unit(of_element(815, self.0))
    }
    fn place(&mut self, half: Vec3) -> Vec3 {
        std::array::from_fn(|i| self.between(-half[i], half[i]))
    }
}

/// The words in the world, as the processor sees them.
struct Plain<'a> {
    layer: &'a DistanceLayer,
    middle: Vec3,
    turn: Turn,
    size: Vec3,
    grown: f32,
}

impl Plain<'_> {
    fn distance(&self, place: Vec3) -> f32 {
        let own = rotate_back(self.turn, sub(place, self.middle));
        let own = own.map(|x| x / self.grown);
        let deep = self.size[1] / self.grown;
        self.layer.sample_solid_3d(own, deep, BEVEL / self.grown) * self.grown
    }

    /// Every place where the ray passes the skin, in small steps.
    fn walk(&self, from: Vec3, way: Vec3) -> Vec<f32> {
        let at = |t: f32| self.distance(std::array::from_fn(|i| from[i] + way[i] * t));
        let (mut t, mut d) = (0.0, at(0.0));
        let mut found = Vec::new();
        while t < 12.0 {
            let next = t + (0.5 * d.abs()).max(1e-4);
            let there = at(next);
            if (there < 0.0) != (d < 0.0) {
                found.push(t + (next - t) * d / (d - there));
            }
            (t, d) = (next, there);
        }
        found
    }
}

fn table(id: u32, turn: Turn, size: Vec3) -> Vec<PieceRest> {
    let table = Table::default()
        .with("id", Column::U32(vec![1]))
        .with("rest_place", Column::Vec3(vec![AT]))
        .with("rest_turn", Column::Turn(vec![turn]))
        .with("full_size", Column::Vec3(vec![size]));
    table.pieces(ObjectId(id)).unwrap()
}

/// The hits of these rays, twice followed through what they met, and the answers for shadows.
fn ask(world: &World, now: PieceNow, landed: usize, rays: &[Ray]) -> (Vec<Vec<Hit>>, Vec<u32>) {
    let options = DeviceOptions {
        validation: true,
        ..Default::default()
    };
    let gpu = Device::new(options).unwrap();
    let mut kernels = Kernels::new(&gpu, Compiler::new());
    let mut geometry = Geometry::new(&gpu, &mut kernels, world).unwrap();
    let file = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/follow.slang");
    let source = ShaderSource::file(file)
        .include_dir(rendom_core::SLANG_FOLDER)
        .include_dir(SLANG_FOLDER);
    let follow = kernels.add(source).unwrap();
    let mut g = Graph::new("letters");
    let mut frame = geometry.frame(&mut g, &[landed]).unwrap();
    let places = g.temp_buffer("places", PIECE_BYTES);
    g.upload(places, &[now]);
    let moment = Moment {
        tick: Tick(0),
        frame: 0,
        field: [[0.0; 3]; 2],
        pixel: 1e-3,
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
    let mut legs = Vec::new();
    for _ in 0..3 {
        let hits = g.temp_buffer("hits", HIT_BYTES * rays.len() as u64);
        match before {
            None => frame.trace(&mut g, list, hits, [count, 1], false),
            Some(before) => frame.trace_on(&mut g, before, list, hits, [count, 1], false),
        };
        before = Some(hits);
        g.pass("follow", kernels.get(follow))
            .read("hits", hits)
            .update("rays", list)
            .threads([count, 1, 1]);
        legs.push(g.read_back(hits));
    }
    frame.end(&mut g);
    let done = Runner::new(&gpu).run(g).unwrap();
    let counts = geometry.finish(&done, frame).unwrap();
    assert_eq!((counts.refused, counts.carved_ran_out), (0, 0));
    let legs = legs.into_iter();
    let legs = legs.map(|h| done.values::<Hit>(h).unwrap()[..rays.len()].to_vec());
    let free = done.values::<u32>(free).unwrap()[..rays.len()].to_vec();
    (legs.collect(), free)
}

/// Words at rest, and words that fly turned and half as large: 6,000 rays from outside and 2,000 from inside of a letter
/// meet what the processor meets, and those that go on meet the next skin. Shadows say the same.
#[test]
fn words_are_met_where_the_processor_meets_them() {
    let font = LoadedFont::builtin(BuiltinFont::Plain);
    let mut settings = LetteringSettings::default();
    settings.fine.resolution = 120.0;
    settings.weight = 0.5;
    let spec = TextSpec::new("AWK\n08&Д", 0.5).with_settings(settings);
    let layer = build_distance_layer(&set_text(&font, &spec).unwrap()).unwrap();
    let [left, low, right, top] = layer.ink_bounds;
    let full = [right - left, 0.14, top - low];
    let rest_turn = turn_around([0.0, 0.0, 1.0], 0.4);
    let rest = table(5, rest_turn, full);
    let letters = Letters {
        layer: Layer {
            size: [layer.width, layer.height],
            bounds: layer.bounds,
            ink: layer.ink_bounds,
            grid: &layer.texels,
        },
        bevel: BEVEL,
    };
    let world = World {
        pieces: vec![Pieces {
            rest: &rest,
            stone: None,
            seen: Seen::Both,
            casts: true,
            copies: None,
            shapes: Shapes {
                letters: Some(letters),
                ..Shapes::default()
            },
        }],
        ..World::default()
    };
    for landed in [1, 0] {
        let mut now = rest[0].resting(0);
        let mut plain = Plain {
            layer: &layer,
            middle: AT,
            turn: rest_turn,
            size: full,
            grown: 1.0,
        };
        if landed == 0 {
            plain.turn = turn_around(normalize([0.3, 0.8, -0.4]), 1.1);
            plain.grown = 0.5;
            plain.size = full.map(|x| 0.5 * x);
            now.turn = plain.turn;
            now.size = plain.size;
            now.at_rest = 0;
            // it grows from its foot
            plain.middle = rest[0].middle(&now);
        }
        let world_place = |own: Vec3| add(plain.middle, rotate(plain.turn, own));
        let half = plain.size.map(|x| 0.5 * x);
        let mut dice = Dice(landed as u32 * 100_000);
        let mut rays = Vec::new();
        while rays.len() < 8000 {
            let inside = rays.len() >= 6000;
            let from = if inside {
                world_place(dice.place(half))
            } else {
                add(AT, dice.place([4.0; 3]))
            };
            let d = plain.distance(from);
            if inside && d > -2e-3 || !inside && d < 2e-3 {
                continue;
            }
            let to = world_place(dice.place(half));
            rays.push(Ray {
                from,
                farthest: 100.0,
                way: normalize(sub(to, from)),
                travelled: 0.0,
            });
        }
        let (legs, free) = ask(&world, now, landed, &rays);
        let (mut met, mut wrong, mut later) = (0, 0, 0);
        for (i, ray) in rays.iter().enumerate() {
            let skins = plain.walk(ray.from, ray.way);
            let hit = &legs[0][i];
            assert_eq!(free[i] == 1, hit.distance < 0.0, "shadow of ray {i}");
            let same = |leg: usize, from: f32| {
                let (hit, skin) = (&legs[leg][i], skins.get(leg));
                let there = hit.distance >= 0.0;
                match skin {
                    None => !there,
                    Some(t) => {
                        let out: f32 = (0..3).map(|k| hit.normal[k] * ray.way[k]).sum();
                        there && (from + hit.distance - t).abs() * out.abs().max(0.05) < 4e-4
                    }
                }
            };
            if same(0, 0.0) {
                met += usize::from(hit.distance >= 0.0);
                if hit.distance >= 0.0 {
                    // the normal is that of the plain distance
                    let p = hit.place;
                    let h = 1e-3;
                    let slope: Vec3 = std::array::from_fn(|k| {
                        let mut a = p;
                        let mut b = p;
                        a[k] += h;
                        b[k] -= h;
                        plain.distance(a) - plain.distance(b)
                    });
                    let cos: f32 = (0..3).map(|k| normalize(slope)[k] * hit.normal[k]).sum();
                    later += usize::from(cos < 0.9);
                    let leaves = (0..3).map(|k| hit.normal[k] * ray.way[k]).sum::<f32>() > 0.0;
                    assert_eq!(leaves, i >= 6000, "ray {i} tells in from out");
                    let mut from = hit.distance;
                    for leg in 1..3 {
                        if !same(leg, from) {
                            wrong += 1;
                            break;
                        }
                        from += legs[leg][i].distance.max(0.0);
                    }
                }
            } else {
                wrong += 1;
            }
        }
        println!("landed {landed}: {met} met, {wrong} differ, {later} normals more than 25 degrees beside");
        assert!(met > 3500, "{met}");
        // rays that graze a skin, and corners, where a normal is a matter of taste
        assert!(wrong * 200 < rays.len(), "{wrong} of {}", rays.len());
        assert!(later * 40 < met, "{later} of {met}");
    }
}
