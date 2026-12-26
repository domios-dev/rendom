//! What the passes draw. One card for all tests of this file.
#[path = "../examples/stage/mod.rs"]
mod stage;

use rendom_check::{PreviewFinalConfig, Verdict, check_preview_vs_final};
use rendom_image::Image;
use serde_json::{Value, json};
use stage::{Play, Player, card, load, play};
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex, MutexGuard};

static CARD: LazyLock<Mutex<rendom_gpu::Device>> = LazyLock::new(|| Mutex::new(card().unwrap()));

fn gpu() -> MutexGuard<'static, rendom_gpu::Device> {
    CARD.lock().unwrap_or_else(|e| e.into_inner())
}

/// A white matte floor seen from above, with these looks.
fn floor(looks: Value, more: &[Value]) -> Play {
    let mut all = json!({
        "white": {"kind": "material.plain", "values": {"colour": [1, 1, 1], "roughness": [1], "mirror": [0], "chalk": [0]}},
        "none": {"kind": "light.sky", "values": {"low": [0, 0, 0], "high": [0, 0, 0]}},
        "plain": {"kind": "picture.finish", "values": {"bounces": [0]}}});
    all.as_object_mut()
        .unwrap()
        .extend(looks.as_object().unwrap().clone());
    let mut objects = vec![
        json!({"name": "floor", "class": "stage", "size": [40, 40, 0.2], "at": [0, 0, -0.1], "look": "white", "build": {"kind": "plane"}}),
    ];
    objects.extend_from_slice(more);
    let scene = json!({"schema": "rendom.scene/1", "name": "t", "frame": [1, 1], "seed": 1, "objects": objects, "looks": all,
        "shots": [{"name": "s", "from": 0, "to": 5, "camera": [{"at": 0, "pos": [0, -0.5, 9], "target": [0, 0, 0], "vfov": 2}]}]});
    let time = json!({"rate": [24, 1], "end": 240000, "strikes": {}});
    play(scene, time, stage::scenes(), Path::new("t.json")).unwrap()
}

/// Mean light in the picture.
fn light(play: &Play, samples: u32) -> [f32; 3] {
    let gpu = gpu();
    let picture = Player::new(&gpu, play)
        .unwrap()
        .draw(0, [32, 32], samples)
        .unwrap();
    let n = picture.linear.len() as f32;
    [0, 1, 2].map(|i| picture.linear.iter().map(|p| p[i]).sum::<f32>() / n)
}

fn near(is: [f32; 3], wanted: [f32; 3], off: f32) {
    let good = is
        .iter()
        .zip(wanted)
        .all(|(a, b)| (a - b).abs() <= off * b.max(1e-3));
    assert!(good, "{is:?} instead of {wanted:?}");
}

/// The unit of light of the contract: a white matte face turned to a light of colour 1 shows 1.
#[test]
fn a_light_of_one_shows_one() {
    let up = |kind: &str| json!({"it": {"kind": kind, "values": {"direction": [0, 0, 1], "colour": [1, 0.5, 0.25], "strength": [1], "size": [0.1]}}});
    near(
        light(&floor(up("light.key"), &[]), 8),
        [1.0, 0.5, 0.25],
        0.01,
    );
    near(
        light(&floor(up("light.rim"), &[]), 8),
        [1.0, 0.5, 0.25],
        0.01,
    );
    let small = json!({"it": {"kind": "light.small", "values": {"place": [0, 0, 2], "colour": [1, 1, 1], "strength": [4], "size": [0.01]}}});
    near(light(&floor(small, &[]), 8), [1.0; 3], 0.01);
    let spot = json!({"it": {"kind": "light.spot", "values": {"place": [0, 0, 3], "target": [0, 0, 0], "colour": [1, 1, 1], "strength": [1], "size": [0]}}});
    near(light(&floor(spot, &[]), 8), [1.0; 3], 0.01);
}

/// A pane as a lamp gives as much light as the glowing thing that is seen, however the light is counted.
#[test]
fn a_pane_gives_the_light_it_shows() {
    let pane = json!({"name": "pane", "class": "window", "size": [3, 3, 0.02], "at": [0, 0, 2], "look": "flame"});
    let looks = |cast: f32| {
        json!({"flame": {"kind": "material.pane", "values": {"dark_share": [0], "glow_spread": [0], "cloud": [0], "flame_size": [20], "cast": [cast]}},
               "plain": {"kind": "picture.finish", "values": {"bounces": [1], "dots": [1000]}}})
    };
    // the camera stands under the pane, or it would see only that
    let mut lamp = floor(looks(1.0), std::slice::from_ref(&pane));
    let mut seen = floor(looks(0.0), &[pane]);
    for p in [&mut lamp, &mut seen] {
        p.scene.shots[0].camera[0].camera.pos = [0.0, -0.4, 1.5];
        p.scene.shots[0].camera[0].camera.vfov = 4.0;
    }
    let (a, b) = (light(&lamp, 64), light(&seen, 1024));
    assert!(b[0] > 0.2, "{b:?}");
    near(a, b, 0.03);
}

#[test]
fn shadows_come_from_every_kind_of_light() {
    let block = json!({"name": "block", "class": "block", "size": [2, 2, 0.3], "at": [0, 0, 5.5], "look": "white"});
    let dark = |looks: Value| {
        let mut p = floor(looks, std::slice::from_ref(&block));
        // under the block, looking down
        p.scene.shots[0].camera[0].camera.pos = [0.0, -0.4, 4.0];
        let sum: f32 = light(&p, 8).iter().sum();
        assert_eq!(sum, 0.0);
    };
    dark(json!({"it": {"kind": "light.key", "values": {"direction": [0, 0, 1]}}}));
    dark(json!({"it": {"kind": "light.rim", "values": {"direction": [0, 0, 1]}}}));
    dark(json!({"it": {"kind": "light.small", "values": {"place": [0, 0, 8]}}}));
    dark(
        json!({"it": {"kind": "light.spot", "values": {"place": [0, 0, 8], "target": [0, 0, 0]}}}),
    );
}

/// Bit for bit, in any order: the rule of docs/ARCHITECTURE.md, section 2.
#[test]
fn the_same_frame_is_the_same() {
    let gpu = gpu();
    // all pixels alike, and samples that follow the noise of the frame
    for (focus, size, samples) in [(0, [270, 480], 4), (1, [360, 640], 20)] {
        let tower = load("tower", &[format!("finish.focus={focus}")]).unwrap();
        let mut one = Player::new(&gpu, &tower).unwrap();
        let a = one.draw(69, size, samples).unwrap().linear;
        let other = one.draw(112, size, samples).unwrap().linear;
        let same = |what: &str, a: &[[f32; 3]], b: &[[f32; 3]]| {
            let differ: Vec<usize> = (0..a.len()).filter(|i| a[*i] != b[*i]).collect();
            let first = differ.first().map(|i| (i, a[*i], b[*i]));
            let count = differ.len();
            assert!(
                count == 0,
                "focus {focus}, {what}: {count} pixels, first {first:?}"
            );
        };
        same(
            "drawn again",
            &one.draw(69, size, samples).unwrap().linear,
            &a,
        );
        assert!(a != other);
        // a new process begins with the later frame
        let mut two = Player::new(&gpu, &tower).unwrap();
        let later = two.draw(112, size, samples).unwrap().linear;
        same("the later one first", &later, &other);
        let earlier = two.draw(69, size, samples).unwrap().linear;
        same("the earlier one after it", &earlier, &a);
    }
}

/// Sending the samples to the noise changes the noise and not the picture, for tiles of both sizes.
#[test]
fn samples_that_follow_the_noise_show_the_same_picture() {
    let gpu = gpu();
    for size in [[360, 640], [540, 960]] {
        let [alike, focused] = [0, 1].map(|focus| {
            let there = load("window", &[format!("finish.focus={focus}")]).unwrap();
            let mut player = Player::new(&gpu, &there).unwrap();
            player.draw(0, size, 64).unwrap()
        });
        assert!(alike.picture != focused.picture, "the plan did not run");
        let (a, b) = (alike.image().unwrap(), focused.image().unwrap());
        let result = check_preview_vs_final(&a, &b, PreviewFinalConfig::default());
        println!(
            "{size:?}: mean {:.2}, worst block {:.2} of 255",
            result.metrics.mean_diff_255, result.metrics.max_block_diff_255
        );
        assert_eq!(result.verdict, Verdict::Pass, "{}", result.to_json());
    }
}

/// Smoothing the light from all around takes noise away and moves no light: nearer to a picture of many samples, and
/// the same in its blocks.
#[test]
fn smoothed_light_is_nearer_to_many_samples() {
    let gpu = gpu();
    let size = [360, 640];
    let draw = |soften: f32, samples| {
        let set = [format!("finish.soften={soften}"), "finish.grain=0".into()];
        let there = load("tower", &set).unwrap();
        let mut player = Player::new(&gpu, &there).unwrap();
        player.draw(112, size, samples).unwrap()
    };
    let many = draw(0.0, 512);
    let far = |a: &stage::Picture| {
        let all = a
            .picture
            .iter()
            .flatten()
            .zip(many.picture.iter().flatten());
        all.map(|(a, b)| f64::from(a - b).powi(2)).sum::<f64>()
    };
    let (plain, smooth) = (draw(0.0, 16), draw(1.0, 16));
    println!("error smoothed / plain: {:.2}", far(&smooth) / far(&plain));
    assert!(far(&smooth) < 0.9 * far(&plain));
    let (a, b) = (many.image().unwrap(), smooth.image().unwrap());
    let result = check_preview_vs_final(&a, &b, PreviewFinalConfig::default());
    assert_eq!(result.verdict, Verdict::Pass, "{}", result.to_json());
}

/// Single bright dots in water go, their light stays, and what the camera sees itself is not touched to the bit.
#[test]
fn calm_water_spreads_dots_and_keeps_their_light() {
    let gpu = gpu();
    let size = [540, 960];
    let draw = |calm: f32| {
        // glass and wet ledges are mirrors too: here only the water is one
        let dull = ["finish.grain=0", "flame.roughness=1", "slate.wet=0"].map(String::from);
        let mut set = vec![format!("finish.calm_water={calm}")];
        set.extend(dull);
        let there = load("water", &set).unwrap();
        let mut player = Player::new(&gpu, &there).unwrap();
        player.draw(0, size, 8).unwrap()
    };
    let plain = draw(0.0);
    let mut before: Option<stage::Picture> = None;
    // the dots alone, and with the streaks
    for calm in [draw(1.0), draw(2.0)] {
        let wall = (size[0] * 500) as usize;
        assert!(
            plain.linear[..wall] == calm.linear[..wall],
            "the wall changed"
        );
        let sum = |p: &stage::Picture| {
            let all = p.linear.iter().flatten();
            all.map(|v| f64::from(*v)).sum::<f64>()
        };
        let (a, b) = (sum(&plain), sum(&calm));
        assert!((a - b).abs() < 1e-5 * a, "light {a} became {b}");
        let bright = |p: &stage::Picture, i: usize| p.picture[i].iter().copied().fold(0.0, f32::max);
        let dots = |p: &stage::Picture| {
            let wide = size[0] as usize;
            let inner = (wall..p.picture.len() - wide).filter(|i| (1..wide - 1).contains(&(i % wide)));
            let alone = |i: &usize| {
                let around = [i - wide - 1, i - wide, i - wide + 1, i - 1];
                let around = around
                    .into_iter()
                    .chain([i + 1, i + wide - 1, i + wide, i + wide + 1]);
                bright(p, *i) - around.map(|j| bright(p, j)).fold(0.0, f32::max) > 40.0 / 255.0
            };
            inner.filter(alone).count()
        };
        let (many, few) = (dots(&plain), dots(&calm));
        println!("single dots: {many}, spread {few}");
        assert!(many > 100 && few * 4 < many);
        assert!(before.is_none_or(|before| before.linear != calm.linear), "above 1 there is more");
        before = Some(calm);
    }
}

/// A thing before the light throws a dark shaft through the fog towards the eye. Without the thing the shaft is gone,
/// and a shaft takes only light that shone.
#[test]
fn a_thing_throws_a_shaft_through_the_fog() {
    // the camera looks towards the light; the plate stands above its sight and shades the fog before it
    let fog = |shafts: f32| {
        json!({"it": {"kind": "light.key", "values": {"direction": [0, 1, 0.5], "strength": [1], "size": [0.5]}},
            "air": {"kind": "air.fog", "values": {"haze": [0], "dense": [0.02], "height": [500], "patches": [0], "key": [1], "far": [40], "colour": [0, 0, 0], "shafts": [shafts]}}})
    };
    let plate = json!({"name": "plate", "class": "block", "size": [60, 0.2, 16], "at": [0, 20, 18.5], "look": "white"});
    let draw = |shafts: f32, more: &[Value]| {
        let mut p = floor(fog(shafts), more);
        p.scene.shots[0].camera[0].camera.pos = [0.0, 0.0, 5.0];
        p.scene.shots[0].camera[0].camera.target = [0.0, 10.0, 5.0];
        light(&p, 256)[1]
    };
    let there = std::slice::from_ref(&plate);
    let (lit, open, dark, none) = (
        draw(0.0, &[]),
        draw(1.0, &[]),
        draw(1.0, there),
        draw(0.0, there),
    );
    println!(
        "fog {lit:.4}, with shafts {open:.4}, behind the plate {dark:.4}, without shafts {none:.4}"
    );
    assert!(
        (open - lit).abs() < 0.01 * lit,
        "nothing stands there, but light is missing"
    );
    assert!((none - lit).abs() < 0.01 * lit, "a shaft without `shafts`");
    // the shadow ends where the light passes below the plate at 10.5: (10.5 - 5) / 0.5 = 11 m before it, 9 m from the eye
    let share = |from: f32, to: f32| (-0.02 * from).exp() - (-0.02 * to).exp();
    let left = 1.0 - share(9.0, 20.0) / share(0.0, 40.0);
    println!("left {:.3}, calculated {left:.3}", dark / lit);
    assert!((dark / lit - left).abs() < 0.03);
}

/// The light of a pane falls on the sides of its opening, and none of it comes through the wall.
#[test]
fn a_deep_window_lights_its_sides_and_nothing_through_the_wall() {
    // a wall one metre thick around an opening; the pane lies deep in it. The floor before the wall is lit through the
    // opening only, and the other side of the wall not at all, but for what goes round it: there is no light all around
    let block = |name: &str, size: [f32; 3], at: [f32; 3]| json!({"name": name, "class": "wall", "size": size, "at": at, "look": "white"});
    let wall = [
        block("left", [20.0, 1.0, 20.0], [-10.5, 0.0, 10.0]),
        block("right", [20.0, 1.0, 20.0], [10.5, 0.0, 10.0]),
        block("top", [1.0, 1.0, 17.0], [0.0, 0.0, 11.5]),
        json!({"name": "pane", "class": "window", "size": [1, 0.04, 3], "at": [0, 0.3, 1.5], "look": "flame"}),
        block("back", [41.0, 0.2, 20.0], [0.0, 0.42, 10.0]),
    ];
    let looks = json!({"flame": {"kind": "material.pane", "values": {"dark_share": [0], "glow_spread": [0], "warmth_spread": [0]}}});
    let seen = |eye: [f32; 3], at: [f32; 3]| {
        let mut p = floor(looks.clone(), &wall);
        p.scene.shots[0].camera[0].camera.pos = eye;
        p.scene.shots[0].camera[0].camera.target = at;
        light(&p, 32)[0]
    };
    let side = seen([-0.3, -6.0, 1.5], [0.5, -0.1, 1.5]);
    let front = seen([3.0, -6.0, 1.5], [3.0, -0.5, 1.5]);
    let ground = seen([0.0, -3.0, 5.0], [0.0, -1.5, 0.0]);
    let behind = seen([0.0, 6.0, 1.5], [0.0, 0.5, 1.5]);
    println!("side {side:.3}, front {front:.4}, ground {ground:.3}, behind {behind}");
    assert!(side > 0.1 && ground > 0.01, "the light does not come out");
    assert!(
        front == 0.0 && behind == 0.0,
        "light comes through the wall"
    );
}

/// Second largest difference between the blocks of 1/60 of the width of two pictures, of 255.
fn second_worst_block(a: &Image, b: &Image) -> f32 {
    let blocks = |image: &Image| {
        let side = image.width() / 60;
        let (wide, high) = (60, image.height() / side);
        let mut sums = vec![[0.0_f32; 3]; (wide * high) as usize];
        let pixels = image.to_srgb_rgb_f32().unwrap();
        for (i, colour) in (0..).zip(&pixels) {
            let (x, y) = (i % image.width() / side, i / image.width() / side);
            if x < wide && y < high {
                for (sum, value) in sums[(y * wide + x) as usize].iter_mut().zip(colour) {
                    *sum += value * 255.0 / (side * side) as f32;
                }
            }
        }
        sums
    };
    let (a, b) = (blocks(a), blocks(b));
    let mut all: Vec<f32> = a
        .iter()
        .zip(&b)
        .map(|(a, b)| (0..3).map(|c| (a[c] - b[c]).abs()).fold(0.0, f32::max))
        .collect();
    all.sort_by(f32::total_cmp);
    all[all.len() - 2]
}

/// The preview tells the truth: `draft` against `final` of rendom-render. The same check notices missing fog.
#[test]
fn preview_and_final_agree() {
    let gpu = gpu();
    let draft = rendom_render::Quality::named("draft").unwrap();
    let last = rendom_render::Quality::named("final").unwrap();
    for (name, frame) in [("tower", 112), ("water", 0), ("window", 0), ("beam", 0)] {
        let there = load(name, &[]).unwrap();
        let mut player = Player::new(&gpu, &there).unwrap();
        let small = player
            .draw(frame, draft.size, draft.samples)
            .unwrap()
            .image()
            .unwrap();
        let large = player
            .draw(frame, last.size, last.samples)
            .unwrap()
            .image()
            .unwrap();
        // One block may differ by 9: a pixel of the preview is twice as high and the tone curve comes after the mean, so
        // the edge of a very bright window is a little brighter there, however many samples it has.
        let one = PreviewFinalConfig {
            max_block_diff: 9.0 / 255.0,
            ..Default::default()
        };
        let result = check_preview_vs_final(&small, &large, one);
        let second = second_worst_block(&small, &large);
        println!(
            "{name}: mean {:.2}, worst block {:.2}, second {second:.2} of 255",
            result.metrics.mean_diff_255, result.metrics.max_block_diff_255
        );
        assert!(second <= 8.0, "{name}: more than one block over 8");
        assert_eq!(
            result.verdict,
            Verdict::Pass,
            "{name}: {}",
            result.to_json()
        );
        if name == "water" {
            continue;
        }
        let off: Vec<String> = ["dense", "haze", "bands", "halo"]
            .iter()
            .map(|v| format!("fog.{v}=0"))
            .collect();
        let without = load(name, &off).unwrap();
        let mut player = Player::new(&gpu, &without).unwrap();
        let small = player
            .draw(frame, draft.size, draft.samples)
            .unwrap()
            .image()
            .unwrap();
        let result = check_preview_vs_final(&small, &large, PreviewFinalConfig::default());
        assert_eq!(
            result.verdict,
            Verdict::Fail,
            "{name}: nobody noticed that the fog is missing"
        );
    }
}

/// Still things under a slow camera: the brightness follows its trend and never jumps.
#[test]
fn a_slow_camera_is_calm() {
    let gpu = gpu();
    for name in ["lights", "window"] {
        let there = load(name, &[]).unwrap();
        let mut player = Player::new(&gpu, &there).unwrap();
        let mean: Vec<f64> = (0..24)
            .map(|frame| {
                let p = player.draw(frame, [540, 960], 8).unwrap().picture;
                let sum: f64 = p
                    .iter()
                    .map(|c| f64::from(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]))
                    .sum();
                255.0 * sum / p.len() as f64
            })
            .collect();
        let trend = (mean[23] - mean[0]) / 23.0;
        let most = mean
            .windows(2)
            .map(|w| (w[1] - w[0] - trend).abs())
            .fold(0.0, f64::max);
        println!("{name}: trend {trend:.4}, largest step beside it {most:.4} of 255");
        assert!(most <= 0.5, "{name}: {mean:?}");
    }
}

/// A film brings its own surface, light and air; without them the engine's are used.
#[test]
fn shaders_of_the_film_take_part() {
    let folder = std::env::temp_dir().join("rendom-look-film-test");
    std::fs::create_dir_all(&folder).unwrap();
    let write = |name: &str, text: &str| std::fs::write(folder.join(name), text).unwrap();
    write(
        "red.slang",
        "import film; import hit; import names;\nSurface film_surface(Hit hit, float pixel, FilmMoment moment)\n{ return plainSurface(filmValue3(LOOK_COLOUR), 1.0, hit.normal); }\n",
    );
    write(
        "flat.slang",
        "import film; import hit; import names;\nfloat3 film_light(Hit hit, Surface surface, float3 view, float lit, Light light, FilmMoment moment)\n{ return surface.colour * light.colour * lit * filmValue(VALUE_HALF); }\n",
    );
    write(
        "glow.slang",
        "import film;\nAir film_air(float3 place, FilmMoment moment)\n{ Air a = { 0.0, float3(0, 0, place.z > 1.0 && place.z < 2.0 ? 0.5 : 0.0) }; return a; }\n",
    );
    let own = |light: Option<&str>, air: Option<&str>| {
        let mut p = floor(
            json!({"white": {"kind": "material.film", "surface": "red.slang", "values": {"colour": [0.8, 0.2, 0.1]}},
                                 "it": {"kind": "light.key", "values": {"direction": [0, 0, 1], "colour": [1, 1, 1], "size": [0.1]}}}),
            &[],
        );
        p.folder = PathBuf::from(&folder);
        p.scene.film.light = light.map(Into::into);
        p.scene.film.air = air.map(Into::into);
        let track = json!({"half": [{"at": 0, "value": 0.5}]});
        p.scene.tracks = serde_json::from_value(track).unwrap();
        p
    };
    let plain = light(&own(None, None), 8);
    assert!(plain[0] > 0.7 && plain[1] < 0.25, "{plain:?}");
    near(
        light(&own(Some("flat.slang"), None), 8),
        [0.4, 0.1, 0.05],
        0.01,
    );
    // one metre of blue air
    let blue = light(&own(None, Some("glow.slang")), 64);
    near([blue[2] - plain[2]; 3], [0.5; 3], 0.05);
}

/// The author of a film gets file and line of the film, not of the engine.
#[test]
fn a_film_shader_with_a_mistake_names_its_own_line() {
    let folder = std::env::temp_dir().join("rendom-look-film-mistake");
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(folder.join("bad.slang"), "import film; import hit;\nSurface film_surface(Hit hit, float pixel, FilmMoment moment)\n{ return plainSurface(hit.colour, rough, hit.normal); }\n").unwrap();
    let mut p = floor(
        json!({"white": {"kind": "material.film", "surface": "bad.slang"}}),
        &[],
    );
    p.folder = folder;
    let error = Player::new(&gpu(), &p).err().expect("the shader is wrong");
    let error = error
        .downcast::<rendom_core::Error>()
        .expect("an error of the engine");
    let place = error.place.as_ref().expect("a place");
    assert!(
        place.file.ends_with("bad.slang") && place.line == 3,
        "{place:?} {error}"
    );
}

/// Thin moving pole and scarf crossing calm tiles: never lost, error and neighbour-frame change not larger than
/// uniform 16 samples, calm tiles stop early (fewer rays), and frames stay bit-identical alone/in-a-row/reordered.
#[test]
fn thin_moving_pole_and_scarf_are_not_lost_and_calm_tiles_stop_early() {
    let gpu = gpu();
    let size = [360, 640];
    // Flat calm sky + matte backdrop wall + thin vertical pole (~1.3 px wide) + thin tilted scarf strips (~1.8 px)
    // moving smoothly across calm tiles from frame 0 to frame 23.
    let make = |focus: f32| {
        let scene = json!({
            "schema": "rendom.scene/1", "name": "thin_motion", "frame": [9, 16], "seed": 7,
            "objects": [
                {"name": "back", "class": "wall", "size": [30, 0.2, 30], "at": [0, 6, 1.5], "look": "backdrop"},
                {"name": "pole", "class": "block", "size": [1, 1, 1], "at": [0, 0, 0], "look": "pole_look",
                 "build": {"kind": "pieces",
                     "table": {
                         "id": {"u32": [1]}, "seed": {"u32": [11]},
                         "rest_place": {"vec3": [[1.4, 0.0, 1.5]]},
                         "full_size": {"vec3": [[0.016, 0.016, 4.2]]},
                         "start_place": {"vec3": [[-1.4, 0.0, 1.5]]},
                         "spin": {"vec3": [[0, 0, 0]]},
                         "lift": {"f32": [0.0]},
                         "arrive": {"i32": [48000]}
                     },
                     "operators": [{"name": "fly", "operator": "arrival", "set": {"land": "end", "flight": 1.0, "power": 1.0}}]
                 }},
                {"name": "scarf", "class": "block", "size": [1, 1, 1], "at": [0, 0, 0], "look": "scarf_look",
                 "build": {"kind": "pieces",
                     "table": {
                         "id": {"u32": [1, 2, 3]}, "seed": {"u32": [21, 22, 23]},
                         "rest_place": {"vec3": [[1.2, -0.2, 1.8], [1.45, -0.2, 1.72], [1.7, -0.2, 1.62]]},
                         "full_size": {"vec3": [[0.32, 0.015, 0.022], [0.30, 0.015, 0.020], [0.28, 0.015, 0.018]]},
                         "start_place": {"vec3": [[-1.2, -0.2, 1.5], [-0.95, -0.2, 1.58], [-0.7, -0.2, 1.66]]},
                         "spin": {"vec3": [[0, 0, 0], [0, 0, 0], [0, 0, 0]]},
                         "lift": {"f32": [0.0, 0.0, 0.0]},
                         "arrive": {"i32": [48000, 48000, 48000]}
                     },
                     "operators": [{"name": "fly", "operator": "arrival", "set": {"land": "end", "flight": 1.0, "power": 1.0}}]
                 }}
            ],
            "looks": {
                "backdrop": {"kind": "material.plain", "values": {"colour": [0.16, 0.22, 0.30], "roughness": [1.0], "mirror": [0.0], "chalk": [0.0]}},
                "pole_look": {"kind": "material.plain", "values": {"colour": [0.95, 0.85, 0.25], "roughness": [0.8], "mirror": [0.0], "chalk": [0.0]}},
                "scarf_look": {"kind": "material.plain", "values": {"colour": [0.90, 0.15, 0.12], "roughness": [0.8], "mirror": [0.0], "chalk": [0.0]}},
                "key": {"kind": "light.key", "values": {"direction": [-0.3, -0.8, 0.5], "colour": [1, 1, 1], "strength": [1.2], "size": [1.5]}},
                "sky": {"kind": "light.sky", "values": {"low": [0.05, 0.08, 0.12], "high": [0.02, 0.04, 0.07]}},
                "end": {"kind": "picture.finish", "values": {"bounces": [0], "grain": [0.0], "bloom": [0.0], "focus": [focus]}}
            },
            "shots": [{"name": "s", "from": 0, "to": 2, "shutter": 0, "camera": [
                {"at": 0, "pos": [0, -7.0, 1.5], "target": [0, 0, 1.5], "vfov": 42}
            ]}]
        });
        let time = json!({"rate": [24, 1], "end": 96000, "strikes": {"end": 48000}});
        play(scene, time, stage::scenes(), Path::new("thin_motion.json")).unwrap()
    };
    let (plain_play, focus_play) = (make(0.0), make(1.0));
    let mut ref_player = Player::new(&gpu, &plain_play).unwrap();
    let mut uni_player = Player::new(&gpu, &plain_play).unwrap();
    let mut foc_player = Player::new(&gpu, &focus_play).unwrap();

    let rms_255 = |a: &[[f32; 3]], b: &[[f32; 3]]| -> f64 {
        let s: f64 = a.iter().flatten().zip(b.iter().flatten()).map(|(x, y)| f64::from(x - y).powi(2)).sum();
        255.0 * (s / (3 * a.len()) as f64).sqrt()
    };
    let worst_tile_255 = |a: &[[f32; 3]], b: &[[f32; 3]]| -> f64 {
        let (w, h) = (size[0] as usize, size[1] as usize);
        let mut worst = 0.0f64;
        for ty in 0..h / 8 {
            for tx in 0..w / 8 {
                let mut s = 0.0f64;
                for dy in 0..8 {
                    for dx in 0..8 {
                        let i = (ty * 8 + dy) * w + (tx * 8 + dx);
                        for c in 0..3 {
                            s += f64::from(a[i][c] - b[i][c]).powi(2);
                        }
                    }
                }
                worst = worst.max(255.0 * (s / (3 * 64) as f64).sqrt());
            }
        }
        worst
    };
    let fg_pixels = |p: &[[f32; 3]]| -> usize {
        // Pole (yellow) or scarf (red) has R significantly higher than blue-grey backdrop
        p.iter().filter(|c| c[0] - c[2] > 0.08).count()
    };

    let frames = [6u32, 7, 8, 9, 10, 11];
    let mut uni_pics = Vec::new();
    let mut foc_pics = Vec::new();
    let mut ref_pics = Vec::new();
    let mut uni_rays = 0u64;
    let mut foc_rays = 0u64;
    for &f in &frames {
        let r = ref_player.draw(f, size, 256).unwrap();
        let u = uni_player.draw(f, size, 16).unwrap();
        let a = foc_player.draw(f, size, 16).unwrap();
        uni_rays += u.rays.rays;
        foc_rays += a.rays.rays;
        let (fg_r, fg_u, fg_a) = (fg_pixels(&r.picture), fg_pixels(&u.picture), fg_pixels(&a.picture));
        let (e_u, e_a) = (rms_255(&u.picture, &r.picture), rms_255(&a.picture, &r.picture));
        let (wt_u, wt_a) = (worst_tile_255(&u.picture, &r.picture), worst_tile_255(&a.picture, &r.picture));
        println!("frame {f}: fg ref={fg_r} uni={fg_u} foc={fg_a} | rms uni={e_u:.3} foc={e_a:.3} | worst8x8 uni={wt_u:.3} foc={wt_a:.3} | rays foc/uni={:.1}%", 100.0 * a.rays.rays as f64 / u.rays.rays as f64);
        assert!(fg_r > 200, "pole/scarf must be visible in frame {f}: {fg_r}");
        assert!(fg_a + 10 >= fg_u && (fg_a as isize - fg_r as isize).abs() <= (fg_u as isize - fg_r as isize).abs() + 10, "frame {f}: thin moving object lost? fg_a={fg_a} vs fg_u={fg_u} vs fg_r={fg_r}");
        assert!(e_a <= e_u + 0.05, "frame {f}: focus rms {e_a:.4} > uniform {e_u:.4}");
        assert!(wt_a <= wt_u + 0.5, "frame {f}: focus worst tile {wt_a:.4} > uniform {wt_u:.4}");
        ref_pics.push(r.picture);
        uni_pics.push(u.picture);
        foc_pics.push(a.picture);
    }
    // Calm tiles must actually stop early and save rays!
    let ray_ratio = foc_rays as f64 / uni_rays as f64;
    println!("total rays ratio (focus/uniform): {:.1}%", 100.0 * ray_ratio);
    assert!(ray_ratio < 0.45, "calm tiles did not stop early: ratio {ray_ratio:.3}");

    // Neighbour-frame change must not be larger than uniform 16s
    for i in 0..frames.len() - 1 {
        let du = rms_255(&uni_pics[i], &uni_pics[i + 1]);
        let da = rms_255(&foc_pics[i], &foc_pics[i + 1]);
        let dr = rms_255(&ref_pics[i], &ref_pics[i + 1]);
        assert!((da - dr).abs() <= (du - dr).abs() + 0.05, "pair {}: focus step {da:.4} vs uni {du:.4} vs ref {dr:.4}", frames[i]);
    }

    // Determinism: frame 8 alone in a fresh player and in reverse order must be bit-identical
    let mut alone_player = Player::new(&gpu, &focus_play).unwrap();
    let alone_8 = alone_player.draw(8, size, 16).unwrap().linear;
    let mut rev_player = Player::new(&gpu, &focus_play).unwrap();
    let _ = rev_player.draw(11, size, 16).unwrap();
    let _ = rev_player.draw(10, size, 16).unwrap();
    let rev_8 = rev_player.draw(8, size, 16).unwrap().linear;
    let row_8 = foc_player.draw(8, size, 16).unwrap().linear;
    assert!(alone_8 == rev_8 && alone_8 == row_8, "focus early-stop frame differed alone vs row vs reverse order");
}
