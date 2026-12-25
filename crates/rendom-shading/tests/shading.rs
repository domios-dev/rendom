//! What the shading library promises, checked on the graphics card. All tests share one device, so they run one by one.
#[path = "../examples/studio/mod.rs"]
mod studio;

use rendom_gpu::Speed;
use rendom_shading::params::{Kind, rows};
use rendom_shading::{Look, ParamSet, Value, slang_files};
use std::sync::{Mutex, MutexGuard, PoisonError};
use studio::*;

struct Card(Option<Studio>);
static CARD: Mutex<Card> = Mutex::new(Card(None));

fn card() -> MutexGuard<'static, Card> {
    let mut c = CARD.lock().unwrap_or_else(PoisonError::into_inner);
    if c.0.is_none() {
        c.0 = Some(Studio::open(Speed::Full, None).expect("the studio opens"));
    }
    c
}

impl std::ops::Deref for Card {
    type Target = Studio;
    fn deref(&self) -> &Studio {
        self.0.as_ref().unwrap()
    }
}
impl std::ops::DerefMut for Card {
    fn deref_mut(&mut self) -> &mut Studio {
        self.0.as_mut().unwrap()
    }
}

fn grey(p: &[f32; 4]) -> f64 {
    0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

/// How alike two pictures are: 1 the same, 0 nothing in common.
fn alike(a: &[f64], b: &[f64]) -> f64 {
    let (ma, mb) = (mean(a), mean(b));
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        ab += (x - ma) * (y - mb);
        aa += (x - ma).powi(2);
        bb += (y - mb).powi(2);
    }
    ab / (aa * bb).sqrt()
}

// ---- the table

#[test]
fn every_default_is_in_range_and_every_name_is_there_once() {
    let look = Look::default();
    let mut names: Vec<_> = rows::<Look>().map(|r| r.name()).collect();
    for r in rows::<Look>() {
        look.clone()
            .set(&r.name(), look.get(&r.name()).unwrap())
            .unwrap();
        assert!(
            !r.field.unit.is_empty() && !r.field.help.is_empty() && r.field.min < r.field.max,
            "{}",
            r.name()
        );
    }
    let n = names.len();
    names.sort();
    names.dedup();
    assert_eq!(names.len(), n);
}

#[test]
fn a_file_changes_values_and_mistakes_are_refused_together() {
    let mut look = Look::default();
    look.read_json(r##"{"slate": {"roughness": 0.5, "colour_light": "#FFFFFF"}, "honey": {"colour_dark": [0.1, 0.2, 0.3]}}"##).unwrap();
    assert_eq!(
        (
            look.slate.roughness,
            look.slate.colour_light,
            look.honey.colour_dark
        ),
        (0.5, [1.0; 3], [0.1, 0.2, 0.3])
    );

    let before = look;
    let e = look.read_json(r#"{"slate": {"roughness": 7, "bevel": 0.01}, "honey": {"ruffness": 0.5, "pit_size": "big"}}"#).unwrap_err();
    assert_eq!(look, before, "nothing may change when something is wrong");
    let all: Vec<_> = std::iter::once(&e).chain(&e.more).collect();
    let codes: Vec<_> = all.iter().map(|e| e.code.as_str()).collect();
    assert!(
        [
            "param.outside_range",
            "param.unknown_name",
            "param.wrong_form"
        ]
        .iter()
        .all(|c| codes.contains(c)),
        "{codes:?}"
    );
    let range = all
        .iter()
        .find(|e| e.code == "param.outside_range")
        .unwrap();
    assert!(
        range
            .message
            .contains("slate.roughness is 7, allowed is 0.03 to 1"),
        "{range}"
    );
    let name = all.iter().find(|e| e.code == "param.unknown_name").unwrap();
    assert!(name.next.contains("honey.roughness"), "{name}");
    assert_eq!(
        look.set("post.white", f32::NAN).unwrap_err().code,
        "param.outside_range"
    );

    let mut again = Look::default();
    again.read_json(&look.to_json().to_string()).unwrap();
    assert_eq!(again, look, "written and read again");
}

#[test]
fn rust_and_slang_lay_the_parameters_out_the_same_way() {
    let mut c = card();
    let words = size_of::<Look>() / 4;
    let mut text = String::from(
        "#include \"rendom/shading/params.slang\"\nStructuredBuffer<Look> look; RWStructuredBuffer<float> result;\n[shader(\"compute\")] [numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID)\n{\n    if (id.x > 0) return;\n",
    );
    // two in a row, so that the size of the whole is compared as well
    for i in 0..2 {
        for r in rows::<Look>() {
            for (k, part) in [".x", ".y", ".z"][..r.field.kind.words()]
                .iter()
                .enumerate()
            {
                let part = if r.field.kind == Kind::Colour {
                    part
                } else {
                    ""
                };
                text += &format!(
                    "    result[{}] = look[{i}].{}{part};\n",
                    i * words + r.word + k,
                    r.name()
                );
            }
        }
    }
    let k = c.kernel("layout.slang", &(text + "}\n")).unwrap();
    let wanted: Vec<f32> = (0..2 * words).map(|i| i as f32 + 1.0).collect();
    // the bytes go through the Rust struct: a field at another place would show
    let looks: &[Look] = bytemuck::cast_slice(&wanted);
    let b = c.gpu.upload("looks", looks).unwrap();
    let got = c
        .compute::<f32>(&k, 2 * words as u32, &[("look", &b)])
        .unwrap();
    let wrong: Vec<_> = (0..2 * words)
        .filter(|i| got[*i] != wanted[*i])
        .map(|i| (i, got[i]))
        .collect();
    assert!(
        wrong.is_empty(),
        "of {words} words these are read from another place: {wrong:?}"
    );
    for r in rows::<Look>() {
        let got = match looks[0].get(&r.name()).unwrap() {
            Value::Number(v) => v,
            Value::Colour(v) => v[0],
        };
        assert_eq!(got, r.word as f32 + 1.0, "{}", r.name());
    }
    // and once by the names of the Rust fields
    let at = |v: &f32| (v as *const f32 as usize - looks.as_ptr() as usize) / 4;
    let word = |n: &str| rows::<Look>().find(|r| r.name() == n).unwrap().word;
    assert_eq!(at(&looks[0].slate.wet_flat), word("slate.wet_flat"));
    assert_eq!(
        at(&looks[0].rock.colour_light[0]),
        word("rock.colour_light")
    );
    assert_eq!(
        at(&looks[0].metal.scale_colour[0]),
        word("metal.scale_colour")
    );
    assert_eq!(at(&looks[0].post.grain_shadow), word("post.grain_shadow"));
}

#[test]
fn the_functions_use_no_file_of_another_crate() {
    for (name, text) in slang_files() {
        for line in text.lines().filter(|l| {
            l.trim_start().starts_with("#include") || l.trim_start().starts_with("import")
        }) {
            assert!(line.contains("\"rendom/shading/"), "{name}: {line}");
        }
        for word in [
            "RayQuery",
            "RaytracingAccelerationStructure",
            "ConstantBuffer",
            "StructuredBuffer",
        ] {
            assert!(!text.contains(word), "{name} uses {word}");
        }
    }
}

// ---- pictures

/// Lights without soft edges and without surroundings, so that two pictures can be compared pixel by pixel.
fn plain_light() -> StudioSet {
    let mut s = StudioSet::default();
    for l in [&mut s.key, &mut s.rim] {
        (l.size, l.pool) = (0.1, 1e5);
    }
    s.key.azimuth = -40.0;
    s.key.elevation = 35.0;
    s.rim.strength = 0.0;
    (s.sky.low, s.sky.high) = ([0.0; 3], [0.0; 3]);
    s
}

/// The key light after the world was turned.
fn turned_light(mut s: StudioSet, t: &Turn) -> StudioSet {
    let (a, e) = (s.key.azimuth.to_radians(), s.key.elevation.to_radians());
    let w = apply(t, [e.cos() * a.sin(), -e.cos() * a.cos(), e.sin()]);
    s.key.azimuth = w[0].atan2(-w[1]).to_degrees();
    s.key.elevation = w[2].clamp(-1.0, 1.0).asin().to_degrees();
    s
}

fn still_look() -> Look {
    let mut look = Look::default();
    look.post.grain = 0.0;
    look
}

const SIDE: u32 = 256;

fn picture(
    c: &mut Studio,
    objects: Vec<Object>,
    camera: Camera,
    light: &StudioSet,
    pattern: u32,
) -> Vec<f64> {
    let shot = Shot {
        size: (SIDE, SIDE),
        samples: 16,
        bounces: 0,
        pattern,
        ..Shot::new(objects, camera)
    };
    c.draw(&shot, &still_look(), light, true)
        .unwrap()
        .light
        .iter()
        .map(grey)
        .collect()
}

/// The middle of a picture, `share` of its width.
fn middle(p: &[f64], share: f64) -> Vec<f64> {
    let n = SIDE as usize;
    let m = (n as f64 * (1.0 - share) / 2.0) as usize;
    (m..n - m)
        .flat_map(|y| p[y * n + m..y * n + n - m].to_vec())
        .collect()
}

#[test]
fn the_pattern_stays_on_the_block_in_flight() {
    let mut c = card();
    let t = turned(63.0, 41.0, -28.0);
    let by = [3.1, -7.4, 5.2];
    let camera = Camera::look([0.5, -1.6, 0.7], [0.0, 0.0, 0.0], 26.0);
    let light = plain_light();
    for material in [SLATE, HONEY, ROCK] {
        let block = Object::block(material, 9, [0.5, 0.35, 0.3], [0.0; 3]);
        let flying = Object {
            centre: by,
            turn: t,
            ..block
        };
        let mut look = |pattern| {
            let rest = picture(&mut c, vec![block], camera, &light, pattern);
            let flight = picture(
                &mut c,
                vec![flying],
                camera.moved(&t, by),
                &turned_light(light, &t),
                pattern,
            );
            alike(&middle(&rest, 0.5), &middle(&flight, 0.5))
        };
        // a face that looks up is wet at rest and dry in flight: that is wanted, so only the stone without water is compared
        let (right, world) = if material == HONEY {
            (look(0), look(1))
        } else {
            (
                dry(&mut c, block, flying, camera, light, t, by, 0),
                dry(&mut c, block, flying, camera, light, t, by, 1),
            )
        };
        println!(
            "{}: rest and flight {right:.4}; from world space {world:.4}",
            NAMES[material as usize]
        );
        assert!(right > 0.99, "{}: {right}", NAMES[material as usize]);
        assert!(
            world < 0.8,
            "a pattern from world space must be found out: {world}"
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn dry(
    c: &mut Studio,
    rest: Object,
    flying: Object,
    camera: Camera,
    light: StudioSet,
    t: Turn,
    by: [f32; 3],
    pattern: u32,
) -> f64 {
    let mut look = still_look();
    (look.slate.wet, look.rock.wet) = (0.0, 0.0);
    let mut draw = |o, camera, light: &StudioSet| {
        let shot = Shot {
            size: (SIDE, SIDE),
            samples: 16,
            bounces: 0,
            pattern,
            ..Shot::new(vec![o], camera)
        };
        let p: Vec<f64> = c
            .draw(&shot, &look, light, true)
            .unwrap()
            .light
            .iter()
            .map(grey)
            .collect();
        middle(&p, 0.5)
    };
    let a = draw(rest, camera, &light);
    alike(
        &a,
        &draw(flying, camera.moved(&t, by), &turned_light(light, &t)),
    )
}

/// The usual size of what is seen, in pixels: brightness differences against steps from pixel to pixel, both ways.
fn grain_size(p: &[f64]) -> f64 {
    let n = (p.len() as f64).sqrt() as usize;
    let m = mean(p);
    let all = mean(&p.iter().map(|v| (v - m).powi(2)).collect::<Vec<_>>());
    let steps: Vec<f64> = (0..n * (n - 1))
        .map(|i| (p[i / (n - 1) * n + i % (n - 1) + 1] - p[i / (n - 1) * n + i % (n - 1)]).powi(2))
        .collect();
    (all / mean(&steps)).sqrt()
}

#[test]
fn a_long_and_a_short_block_have_the_same_grain() {
    let mut c = card();
    let light = plain_light();
    let camera = Camera::look([0.0, -1.5, 0.0], [0.0; 3], 9.0);
    let mut sizes = |material, pattern| {
        [0.36, 1.8].map(|long| {
            let s: Vec<f64> = (0..6)
                .map(|seed| {
                    let o = Object::block(material, 50 + seed, [long, 0.4, 0.4], [0.0; 3]);
                    grain_size(&middle(
                        &picture(&mut c, vec![o], camera, &light, pattern),
                        0.95,
                    ))
                })
                .collect();
            mean(&s)
        })
    };
    for material in [SLATE, HONEY] {
        let ([a, b], [x, y]) = (sizes(material, 0), sizes(material, 2));
        println!(
            "{}: grain short {a:.2}, long {b:.2} px; divided by the size {x:.2}, {y:.2}",
            NAMES[material as usize]
        );
        assert!((a / b - 1.0).abs() < 0.10, "{a} {b}");
        assert!(
            (x / y - 1.0).abs() > 0.25,
            "a pattern divided by the size must be found out: {x} {y}"
        );
    }
}

#[test]
fn a_growing_block_keeps_its_pattern() {
    let mut c = card();
    let light = plain_light();
    for material in [SLATE, HONEY] {
        // held at its left end, while it grows to the right and flies along x
        let mut look = |long: f32, fly: f32, pattern| {
            let o = Object {
                anchor: [-0.5 * long, 0.0, 0.0],
                ..Object::block(material, 4, [long, 0.4, 0.4], [fly + 0.5 * long, 0.0, 0.0])
            };
            let camera = Camera::look([fly + 0.17, -1.4, 0.0], [fly + 0.17, 0.0, 0.0], 9.0);
            middle(&picture(&mut c, vec![o], camera, &light, pattern), 0.95)
        };
        let rest = look(0.9, 0.0, 0);
        for (long, fly) in [(0.40, 1.7), (0.55, 0.8), (0.75, 0.3)] {
            let now = look(long, fly, 0);
            let (same, grain) = (alike(&rest, &now), grain_size(&now) / grain_size(&rest));
            println!(
                "{}: {long} m of 0.9 m: alike {same:.4}, grain {grain:.3}",
                NAMES[material as usize]
            );
            assert!(same > 0.99 && (grain - 1.0).abs() < 0.03, "{same} {grain}");
        }
        for (wrong, what) in [(1, "from world space"), (2, "divided by the size")] {
            let same = alike(&look(0.9, 0.0, wrong), &look(0.40, 1.7, wrong));
            println!("{}: {what}: alike {same:.4}", NAMES[material as usize]);
            assert!(same < 0.8, "a pattern {what} must be found out: {same}");
        }
    }
}

#[test]
fn far_relief_fades_out_without_shimmer() {
    let mut c = card();
    let mut light = plain_light();
    light.key.elevation = 25.0;
    let n = SIDE as usize;
    // the camera moves straight away from a wall; the same points of the wall are watched
    let mut unrest = |material, crack: f32, fade| {
        let mut look = still_look();
        for stone in ["slate", "honey"] {
            look.set(&format!("{stone}.crack"), crack).unwrap();
        }
        let frames = 40;
        let mut seen: Vec<Vec<f64>> = vec![];
        for f in 0..frames {
            let far = 1.5 * 1.045f32.powi(f);
            let camera = Camera::look([0.0, -far, 0.0], [0.0; 3], 40.0);
            let wall = Object::block(material, 6, [12.0, 0.4, 12.0], [0.0, 0.2, 0.0]);
            let shot = Shot {
                size: (SIDE, SIDE),
                samples: 4,
                bounces: 0,
                fade,
                ..Shot::new(vec![wall], camera)
            };
            let p: Vec<f64> = c
                .draw(&shot, &look, &light, true)
                .unwrap()
                .light
                .iter()
                .map(grey)
                .collect();
            let scale = SIDE as f32 / (camera.view * far);
            seen.push(
                (0..900)
                    .map(|i| {
                        let at = |k: i32| {
                            (0.5 * SIDE as f32 + (k as f32 / 29.0 - 0.5) * 0.9 * scale - 0.5) as f64
                        };
                        let (x, y) = (at(i % 30), at(i / 30));
                        let (ix, iy, fx, fy) = (x as usize, y as usize, x.fract(), y.fract());
                        let q = |x: usize, y: usize| p[y * n + x];
                        (q(ix, iy) * (1.0 - fx) + q(ix + 1, iy) * fx) * (1.0 - fy)
                            + (q(ix, iy + 1) * (1.0 - fx) + q(ix + 1, iy + 1) * fx) * fy
                    })
                    .collect(),
            );
        }
        // what jumps from frame to frame and back: the second difference in time, over the later half of the flight
        let jumps: Vec<f64> = (frames as usize / 2..frames as usize - 1)
            .flat_map(|f| {
                (0..900)
                    .map(|i| (seen[f - 1][i] - 2.0 * seen[f][i] + seen[f + 1][i]).powi(2))
                    .collect::<Vec<_>>()
            })
            .collect();
        let light: Vec<f64> = seen.iter().map(|s| mean(s)).collect();
        (
            mean(&jumps).sqrt() / mean(&light),
            light[frames as usize - 1] / light[0],
        )
    };
    for (material, crack) in [(SLATE, 0.0), (HONEY, 0.0), (SLATE, 1.0), (HONEY, 1.0)] {
        let ((on, kept), (off, _)) = (
            unrest(material, crack, true),
            unrest(material, crack, false),
        );
        println!(
            "{}, crack {crack}: unrest {on:.4} of the brightness, {off:.4} without fading; brightness at the end {kept:.3} of the start",
            NAMES[material as usize]
        );
        assert!(on < 0.05 && on < 0.5 * off, "{on} {off}");
        assert!(
            (kept - 1.0).abs() < 0.12,
            "the wall changes its brightness: {kept}"
        );
    }
}

#[test]
fn only_faces_that_look_up_are_wet() {
    let mut c = card();
    let k = c
        .kernel(
            "wet.slang",
            r#"#include "rendom/shading/stone.slang"
StructuredBuffer<Look> look; RWStructuredBuffer<float4> result;
[shader("compute")] [numthreads(64, 1, 1)] void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= 4096) return;
    // the same points on a face that looks up, to the side and down; and on the side of a block that lies on its side
    float3 p = float3(id.x % 64, id.x / 64, 0) * 0.017, up = float3(0, 0, 1);
    Stone s = look[0].slate;
    float a = stone(p, up, up, 1e9, 0.0005, 3, s).roughness, b = stone(p, float3(1, 0, 0), up, 1e9, 0.0005, 3, s).roughness;
    float d = stone(p, -up, up, 1e9, 0.0005, 3, s).roughness, t = stone(p, float3(1, 0, 0), float3(1, 0, 0), 1e9, 0.0005, 3, s).roughness;
    result[id.x] = float4(a, b, d, t);
}
"#,
        )
        .unwrap();
    let mut look = Look::default();
    let mut run = |look: &Look| {
        let b = c.gpu.upload("look", std::slice::from_ref(look)).unwrap();
        let r = c.compute::<[f32; 4]>(&k, 4096, &[("look", &b)]).unwrap();
        [0, 1, 2, 3].map(|i| mean(&r.iter().map(|v| v[i] as f64).collect::<Vec<_>>()))
    };
    let wet = run(&look);
    look.slate.wet = 0.0;
    let dry = run(&look);
    println!("wet {wet:?}, dry {dry:?}");
    assert_eq!(
        (wet[1], wet[2]),
        (dry[1], dry[2]),
        "sides and undersides stay dry"
    );
    assert!(
        wet[0] < dry[0] - 0.1 && wet[3] < dry[3] - 0.1,
        "faces that look up are wet, also on a turned block"
    );
}

// ---- energy

#[test]
fn a_white_ball_in_even_white_light_gives_back_what_it_gets() {
    let mut c = card();
    let camera = Camera::look([0.0, -4.0, 0.0], [0.0; 3], 16.0);
    let n = SIDE as usize;
    let mut worst: f64 = 0.0;
    for material in 0..6 {
        for rough in [
            None,
            Some(0.03),
            Some(0.12),
            Some(0.3),
            Some(0.6),
            Some(1.0),
        ] {
            let mut look = still_look();
            if let Some(r) = rough {
                for name in [
                    "slate.roughness",
                    "slate.wet_roughness",
                    "honey.roughness",
                    "rock.roughness",
                    "water.roughness",
                    "pane.roughness",
                    "metal.roughness",
                    "metal.scale_roughness",
                ] {
                    look.set(name, r).unwrap();
                }
            }
            let shot = Shot {
                size: (SIDE, SIDE),
                samples: 128,
                white: true,
                ..Shot::new(vec![Object::ball(material, 2, 0.5, [0.0; 3])], camera)
            };
            let p = c
                .draw(&shot, &look, &StudioSet::default(), true)
                .unwrap()
                .light;
            // rings from the middle to the rim, so that a loss at the rim cannot hide behind a gain in the middle
            let mut rings = vec![vec![]; 5];
            for (i, v) in p.iter().enumerate() {
                let (x, y) = (
                    (i % n) as f64 + 0.5 - n as f64 / 2.0,
                    (i / n) as f64 + 0.5 - n as f64 / 2.0,
                );
                let r = (x * x + y * y).sqrt()
                    / (n as f64 / camera.view as f64 * 0.5 / (16.0f64 - 0.25).sqrt());
                if r < 0.95 {
                    rings[(r / 0.95 * 5.0) as usize].push(grey(v));
                }
            }
            for (k, r) in rings.iter().enumerate() {
                let off = mean(r) - 1.0;
                worst = worst.max(off.abs());
                assert!(
                    off.abs() < 0.01,
                    "{} at roughness {rough:?}, ring {k}: {:+.2} %",
                    NAMES[material as usize],
                    off * 100.0
                );
            }
        }
    }
    println!("largest gain or loss: {:.2} %", worst * 100.0);
}

// ---- values without a compile, and the same picture again

#[test]
fn every_value_changes_the_picture_and_none_needs_a_compile() {
    let mut c = card();
    let compiled = c.compiled;
    let light = StudioSet::default();
    let near = |o: Object| Shot {
        size: (300, 300),
        samples: 4,
        bounces: 1,
        ..Shot::new(vec![o], Camera::look([0.25, -0.75, 0.55], [0.0; 3], 20.0))
    };
    let block = |m| near(Object::block(m, 5, [0.36, 0.30, 0.26], [0.0; 3]));
    let ball = |m| near(Object::ball(m, 5, 0.17, [0.0; 3]));
    let mut dead = vec![];
    for g in Look::GROUPS {
        let mut shot = match g.name {
            "slate" => block(SLATE),
            "honey" => block(HONEY),
            "rock" => block(ROCK),
            "water" => near(Object::lake(5)),
            "metal" => ball(METAL),
            _ => ball(PANE),
        };
        shot.time = 1.0;
        // what is switched off by default is switched on, or its details could not be seen
        let mut base = Look::default();
        for (name, v) in [
            ("wet", 0.8),
            ("chip_share", 1.0),
            ("pit_share", 0.5),
            ("wear", 0.5),
            ("layer_depth", 0.003),
            ("layer_colour", 0.3),
            ("split_share", 0.05),
            ("far", 0.003),
            ("crack", 0.5),
        ] {
            for g in ["slate", "honey", "rock"] {
                base.set(&format!("{g}.{name}"), v).unwrap();
            }
        }
        // a window flares while it lights up, so the panes are caught half way
        base.set("pane.lit", 0.5).unwrap();
        // the rock is made for a cliff; its sizes are brought down to the small block
        for name in ["wear_size", "chip_size", "chip_depth", "bevel"] {
            let v = base.get(&format!("slate.{name}")).unwrap();
            base.set(&format!("rock.{name}"), v).unwrap();
        }
        let first = c.draw(&shot, &base, &light, false).unwrap().pixels;
        for f in g.fields {
            let name = format!("{}.{}", g.name, f.name);
            let moves = [0.02, 0.6].iter().any(|k| {
                [f.min, f.max].iter().any(|end| {
                    let to = |v: f32| v + (end - v) * k;
                    let v = match base.get(&name).unwrap() {
                        Value::Number(v) => Value::Number(to(v)),
                        Value::Colour(v) => Value::Colour(v.map(to)),
                    };
                    let mut look = base;
                    look.set(&name, v).unwrap();
                    c.draw(&shot, &look, &light, false).unwrap().pixels != first
                })
            });
            if !moves {
                dead.push(name);
            }
        }
    }
    assert!(dead.is_empty(), "these values change nothing: {dead:?}");
    assert_eq!(c.compiled, compiled, "a value must not need a compile");
}

fn sum_of(p: &[[u8; 4]]) -> u64 {
    p.iter().flatten().fold(0xCBF2_9CE4_8422_2325, |h, b| {
        (h ^ *b as u64).wrapping_mul(0x100_0000_01B3)
    })
}

fn small_stills(c: &mut Studio) -> Vec<u64> {
    ["stack", "balls"]
        .iter()
        .map(|s| {
            let shot = Shot {
                size: (270, 480),
                samples: 8,
                ..scene(s).unwrap()
            };
            sum_of(
                &c.draw(&shot, &Look::default(), &StudioSet::default(), false)
                    .unwrap()
                    .pixels,
            )
        })
        .collect()
}

const CHILD: &str = "RENDOM_SHADING_CHILD";

#[test]
fn a_still_is_the_same_again_and_in_another_process() {
    let mine = {
        let mut c = card();
        let first = small_stills(&mut c);
        assert_eq!(first, small_stills(&mut c), "drawn twice");
        first
    };
    if std::env::var_os(CHILD).is_some() {
        println!("STILLS {mine:?}");
        return;
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "a_still_is_the_same_again_and_in_another_process",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        text.contains(&format!("STILLS {mine:?}")),
        "{text}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

// ---- the finish

/// A picture described in shares of its height: a night sky, a bright window, a small lamp, a black corner.
fn test_light(size: (u32, u32)) -> Vec<[f32; 4]> {
    let (w, h) = size;
    // four points in each pixel, so that the edges are the same in both sizes
    let at = |x: f32, y: f32| -> f32 {
        if y > 0.9 {
            0.0
        } else if (x - 0.2).abs() < 0.05 && (y - 0.4).abs() < 0.08 {
            6.0
        } else if (x - 0.4).powi(2) + (y - 0.65).powi(2) < 0.0004 {
            60.0
        } else {
            0.05 + 0.25 * y
        }
    };
    (0..w * h)
        .map(|i| {
            let v = (0..16)
                .map(|k| {
                    at(
                        ((i % w) as f32 + (k % 4) as f32 * 0.25 + 0.125) / h as f32,
                        ((i / w) as f32 + (k / 4) as f32 * 0.25 + 0.125) / h as f32,
                    )
                })
                .sum::<f32>()
                / 16.0;
            [v, 0.8 * v, 0.6 * v, 1.0]
        })
        .collect()
}

/// Green of the finished picture, 0 to 255, brought to 540x960.
fn finished(c: &mut Studio, size: (u32, u32), light: &[[f32; 4]], look: &Look) -> Vec<f64> {
    let p = c.finish_only(light, size, look, 7).unwrap().pixels;
    let (w, k) = (size.0 as usize, size.0 as usize / 540);
    (0..540 * 960)
        .map(|i| {
            let (x, y) = (i % 540 * k, i / 540 * k);
            (0..k * k)
                .map(|j| p[(y + j / k) * w + x + j % k][1] as f64)
                .sum::<f64>()
                / (k * k) as f64
        })
        .collect()
}

#[test]
fn preview_and_final_have_the_same_bloom_and_grain() {
    let mut c = card();
    let (small, large) = ((540, 960), (1080, 1920));
    let mut both = |look: &Look, light: &dyn Fn((u32, u32)) -> Vec<[f32; 4]>| {
        (
            finished(&mut c, small, &light(small), look),
            finished(&mut c, large, &light(large), look),
        )
    };
    let most = |a: &[f64], b: &[f64]| {
        a.iter()
            .zip(b)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
    };
    let far = |a: &[f64], b: &[f64]| {
        mean(
            &a.iter()
                .zip(b)
                .map(|(a, b)| (a - b).abs())
                .collect::<Vec<_>>(),
        )
    };

    let mut look = still_look();
    look.post.bloom = 0.2;
    let (a, b) = both(&look, &test_light);
    look.post.bloom = 0.0;
    let (none, _) = both(&look, &test_light);
    println!(
        "bloom: mean difference {:.3} of 255, bloom itself changes {:.3}",
        far(&a, &b),
        far(&a, &none)
    );
    assert!(far(&a, &b) < 0.25 && far(&a, &none) > 10.0 * far(&a, &b));

    // the grain, on even grey
    let grey = |s: (u32, u32)| vec![[0.18, 0.18, 0.18, 1.0]; (s.0 * s.1) as usize];
    look.post.grain = 0.05;
    let (a, b) = both(&look, &grey);
    let rms = |p: &[f64]| {
        let m = mean(p);
        mean(&p.iter().map(|v| (v - m).powi(2)).collect::<Vec<_>>()).sqrt()
    };
    println!(
        "grain: strength {:.2} and {:.2} of 255, alike {:.3}, most {:.1}",
        rms(&a),
        rms(&b),
        alike(&a, &b),
        most(&a, &b)
    );
    assert!((rms(&a) / rms(&b) - 1.0).abs() < 0.10 && alike(&a, &b) > 0.95);
}

#[test]
fn black_stays_black_and_nothing_burns_out() {
    let mut c = card();
    let look = Look::default();
    // from black over 40 doublings of brightness, grain and bloom included
    let size = (512, 64);
    let ramp: Vec<[f32; 4]> = (0..size.0 * size.1)
        .map(|i| {
            if i % size.0 < 8 {
                [0.0, 0.0, 0.0, 1.0]
            } else {
                let v = 2f32.powf((i % size.0) as f32 / 12.8 - 20.0);
                [v, v, v, 1.0]
            }
        })
        .collect();
    let mut plain = look;
    (plain.post.bloom, plain.post.grain) = (0.0, 0.0);
    let p = c.finish_only(&ramp, size, &plain, 0).unwrap().pixels;
    assert_eq!(p[0][..3], [0, 0, 0]);
    assert!(
        p[..512].windows(2).all(|w| w[0][1] <= w[1][1]),
        "brighter light may not become darker"
    );
    assert!(p[511][1] < 255, "{:?}", p[511]);
    let black = vec![[0.0, 0.0, 0.0, 1.0]; (size.0 * size.1) as usize];
    assert!(
        c.finish_only(&black, size, &look, 3)
            .unwrap()
            .pixels
            .iter()
            .all(|p| p[..3] == [0, 0, 0]),
        "grain on pure black"
    );
    for s in ["slate", "honey", "stack", "balls"] {
        let p = c
            .draw(
                &Shot {
                    size: (270, 480),
                    ..scene(s).unwrap()
                },
                &look,
                &StudioSet::default(),
                false,
            )
            .unwrap()
            .pixels;
        let most = p.iter().map(|p| p[0].max(p[1]).max(p[2])).max().unwrap();
        println!("{s}: brightest {most}");
        assert!(most < 255, "{s} is burnt out");
    }
}
