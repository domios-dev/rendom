//! The memory of resting light: with it and without it every frame is the same to the bit.

use rendom_core::FilmTime;
use rendom_gpu::{Device, DeviceOptions};
use rendom_render::{Drawn, Film, Quality, Renderer};
use rendom_scene::Scene;
use serde_json::{Value, json};
use std::path::Path;
use std::sync::{LazyLock, Mutex, MutexGuard};

static GPU: LazyLock<Mutex<Device>> = LazyLock::new(|| {
    let options = DeviceOptions {
        validation: true,
        ..Default::default()
    };
    Mutex::new(Device::new(options).unwrap())
});

fn gpu() -> MutexGuard<'static, Device> {
    GPU.lock().unwrap_or_else(|broken| broken.into_inner())
}

/// Everything at once: a lake with ripples, stones that land at second 1, a window that flares from 1.5 to 1.75, a
/// spot with a beam, and fog that drifts. Two seconds of 24 frames.
fn film() -> (Value, FilmTime) {
    let stones = |x: f32| {
        json!({"id": {"u32": [1, 2, 3]}, "seed": {"u32": [5, 6, 7]},
            "rest_place": {"vec3": [[x, 0, -0.9], [x, 0, 0.1], [x, 0, 1.1]]},
            "full_size": {"vec3": [[1.4, 1, 0.95], [1.4, 1, 0.95], [1.4, 1, 0.95]]},
            "start_place": {"vec3": [[-5, 0, 4], [5, 0, 4], [0, -2, 6]]}, "spin": {"vec3": [[0, 0, 1], [0, 1, 0], [1, 0, 0]]},
            "lift": {"f32": [1, 1, 1]}, "arrive": {"i32": [-9600, -4800, 0]}})
    };
    let fly = json!([{"name": "fly", "operator": "arrival", "set": {"land": "hit", "flight": 0.4, "power": 2}}]);
    let scene = json!({"schema": "rendom.scene/1", "name": "t", "frame": [9, 16], "seed": 3,
        "objects": [
            {"name": "lake", "class": "lake", "size": [600, 600, 0.2], "at": [0, 0, -0.1], "look": "lake", "build": {"kind": "plane"}},
            {"name": "old", "class": "wall", "size": [2, 1, 3], "at": [1, 0.5, 1.5], "look": "stone", "build": {"kind": "pieces", "table": stones(0.1)}},
            {"name": "new", "class": "wall", "size": [2, 1, 3], "at": [-1, 0, 1.5], "look": "stone", "build": {"kind": "pieces", "table": stones(-0.2), "operators": fly}},
            {"name": "window", "class": "window", "size": [0.5, 0.05, 0.8], "at": [0.1, -0.4, 1.4], "look": "pane"}],
        "looks": {
            "lake": {"kind": "material.water", "values": {"ripple_height": 0.002, "roughness": 0.03}},
            "stone": {"kind": "material.slate", "values": {}},
            "pane": {"kind": "material.pane", "values": {}},
            "moon": {"kind": "light.key", "values": {"direction": [-0.6, -0.8, 0.7], "strength": 1}},
            "lamp": {"kind": "light.spot", "values": {"place": [-3, -2, 5], "target": [0, 0, 1], "strength": 2, "angle": 40, "size": 0.05, "beam": 1}},
            "night": {"kind": "light.sky", "values": {"fill": [0.02, 0.03, 0.05]}},
            "fog": {"kind": "air.fog", "values": {"dense": 0.05, "height": 1, "patches": 1, "patch_size": 2, "haze": 0.002}},
            "finish": {"kind": "picture.finish", "values": {"still": 1}}},
        "tracks": {"pane.glow": [{"at": 0, "value": 1}, {"at": 1.5, "value": 1}, {"at": 1.6, "value": 5}, {"at": 1.75, "value": 2}]},
        "shots": [{"name": "s", "from": 0, "to": 2, "shutter": 0.5,
            "camera": [{"at": 0, "pos": [0, -9, 1.6], "target": [0, 0, 1.4], "vfov": 38, "focus": 9, "aperture": 0.02}]}]});
    let time = json!({"rate": [24, 1], "end": 96000, "strikes": {"hit": 48000}});
    let time = FilmTime::read("time.json", &time.to_string()).unwrap();
    (scene, time)
}

fn quality() -> Quality {
    Quality {
        size: [180, 320],
        samples: 5,
        ..Quality::named("draft").unwrap()
    }
}

fn bits(drawn: &Drawn) -> (Vec<u32>, Vec<u32>) {
    let bits = |all: &[f32]| all.iter().map(|value| value.to_bits()).collect();
    let linear = drawn.frame.color().unwrap().image().pixels();
    (
        bits(linear.as_f32().unwrap()),
        bits(drawn.picture.pixels().as_f32().unwrap()),
    )
}

type Bits = (Vec<u32>, Vec<u32>);

/// The frames in this order, two under way at once as in a film. Gives each with the number of samples it has read.
fn draw(scene: &Value, time: &FilmTime, most: u32, frames: &[u32]) -> Vec<(u32, Bits, u32)> {
    draw_with(quality().samples, scene, time, most, frames)
}

fn draw_with(
    samples: u32,
    scene: &Value,
    time: &FilmTime,
    most: u32,
    frames: &[u32],
) -> Vec<(u32, Bits, u32)> {
    let scene = Scene::read("scene.json", &scene.to_string()).unwrap();
    let film = Film {
        scene: &scene,
        time,
        folder: Path::new("."),
        rows: None,
    };
    let quality = Quality {
        samples,
        ..quality()
    };
    let mut renderer = Renderer::new(&gpu(), film, &quality).unwrap();
    renderer.remember(most);
    let mut done = Vec::new();
    let mut before = None;
    for frame in frames {
        let started = (*frame, renderer.start(*frame).unwrap());
        if let Some((frame, started)) = before.replace(started) {
            let drawn = renderer.finish(started).unwrap();
            done.push((frame, bits(&drawn), drawn.remembered.read));
        }
    }
    let (frame, started) = before.unwrap();
    let drawn = renderer.finish(started).unwrap();
    done.push((frame, bits(&drawn), drawn.remembered.read));
    done
}

#[test]
fn a_frame_is_the_same_with_and_without_memory_in_any_order() {
    let (scene, time) = film();
    let frames: Vec<u32> = (0..48).collect();
    let back: Vec<u32> = frames.iter().rev().copied().collect();
    let without = draw(&scene, &time, 0, &frames);
    assert!(without.iter().all(|frame| frame.2 == 0));
    let with = draw(&scene, &time, u32::MAX, &frames);
    for (a, b) in without.iter().zip(&with) {
        assert!(a.1 == b.1, "frame {}, {} samples read", a.0, b.2);
    }
    // it does remember: from the landing to the flare, and after it
    let read = |frame: usize| with[frame].2;
    assert_eq!((read(26), read(35), read(46)), (4, 4, 4));
    // and never while stones fly or the window flares
    let moves = (11..24).chain(37..42);
    assert_eq!(moves.map(read).sum::<u32>(), 0);
    for frame in draw(&scene, &time, u32::MAX, &back) {
        assert!(
            frame.1 == without[frame.0 as usize].1,
            "backwards, {}",
            frame.0
        );
    }
    // with too little room some samples are kept and the rest calculated
    let little = draw(&scene, &time, 2, &[28, 29, 30]);
    assert_eq!(little[2].2, 2);
    for frame in little {
        assert!(
            frame.1 == without[frame.0 as usize].1,
            "little room, {}",
            frame.0
        );
    }
    // alone
    for frame in [29, 38, 47] {
        assert!(draw(&scene, &time, u32::MAX, &[frame])[0].1 == without[frame as usize].1);
    }
}

/// The picture of a memory must not be a picture without what moves: neighbours differ where water and fog run.
#[test]
fn water_and_fog_go_on() {
    let (scene, time) = film();
    let two = draw(&scene, &time, u32::MAX, &[28, 29, 30]);
    assert_eq!(two[2].2, 4);
    assert!(two[1].1.0 != two[2].1.0);
}

#[test]
fn a_moving_camera_and_a_last_pass_keep_nothing() {
    let (mut scene, time) = film();
    scene["film"] = json!({"picture": "wash"});
    let with = draw(&scene, &time, u32::MAX, &[28, 29, 30]);
    assert_eq!(with[2].2, 0);
    assert!(draw(&scene, &time, 0, &[30])[0].1 == with[2].1);
    scene["film"] = json!({});
    let mut late = scene["shots"][0]["camera"][0].clone();
    (late["at"], late["pos"]) = (json!(1.9), json!([0.5, -9, 1.6]));
    scene["shots"][0]["camera"]
        .as_array_mut()
        .unwrap()
        .push(late);
    // the camera moves up to 1.9 s, which is frame 45.6
    let with = draw(&scene, &time, u32::MAX, &[44, 45, 44, 45]);
    assert!(with.iter().all(|frame| frame.2 == 0));
}

/// The camera rests, goes on and rests again: each rest has a memory, also the second one, the way between has none,
/// and no frame differs from the same one drawn without a memory, in order or backwards.
#[test]
fn each_rest_of_a_camera_is_remembered() {
    let (mut scene, time) = film();
    let camera = scene["shots"][0]["camera"].as_array_mut().unwrap();
    let first = camera[0].clone();
    for (at, x) in [(1.2, 0.0), (1.4, 0.5)] {
        let mut key = first.clone();
        (key["at"], key["pos"]) = (json!(at), json!([x, -9, 1.6]));
        camera.push(key);
    }
    let frames: Vec<u32> = (26..36).collect();
    let back: Vec<u32> = frames.iter().rev().copied().collect();
    let plain = draw(&scene, &time, 0, &frames);
    let with = draw(&scene, &time, u32::MAX, &frames);
    let read: Vec<bool> = with.iter().map(|frame| frame.2 > 0).collect();
    // the camera goes from frame 28.8 to 33.6; the shutter is open for half a frame; the first of a rest calculates
    let rests: Vec<bool> = frames.iter().map(|f| [27, 28, 35].contains(f)).collect();
    assert_eq!(read, rests);
    let turned = draw(&scene, &time, u32::MAX, &back);
    for (i, plain) in plain.iter().enumerate() {
        assert!(plain.1 == with[i].1, "frame {}", plain.0);
        assert!(
            plain.1 == turned[frames.len() - 1 - i].1,
            "frame {} backwards",
            plain.0
        );
    }
}

/// With `focus` a frame of a moving camera sends its samples to where its own noise is, and a frame of a resting one
/// keeps all pixels alike for the memory; smoothing goes with the first. Both in one film, in any order, with and without memory: the same bits.
#[test]
fn samples_that_follow_the_noise_go_beside_the_memory() {
    let (mut scene, time) = film();
    scene["looks"]["finish"]["values"]["focus"] = json!(1);
    scene["looks"]["finish"]["values"]["soften"] = json!(1);
    scene["looks"]["finish"]["values"]["calm_water"] = json!(1);
    let camera = scene["shots"][0]["camera"].as_array_mut().unwrap();
    let first = camera[0].clone();
    for (at, x) in [(1.2, 0.0), (1.4, 0.5)] {
        let mut key = first.clone();
        (key["at"], key["pos"]) = (json!(at), json!([x, -9, 1.6]));
        camera.push(key);
    }
    let frames: Vec<u32> = (26..36).collect();
    let back: Vec<u32> = frames.iter().rev().copied().collect();
    let plain = draw_with(20, &scene, &time, 0, &frames);
    let with = draw_with(20, &scene, &time, u32::MAX, &frames);
    let turned = draw_with(20, &scene, &time, u32::MAX, &back);
    assert!(with.iter().any(|frame| frame.2 > 0));
    for (i, plain) in plain.iter().enumerate() {
        let other = &turned[frames.len() - 1 - i];
        assert!(plain.1 == with[i].1, "frame {}", plain.0);
        assert!(plain.1 == other.1, "frame {} backwards", plain.0);
    }
    // the plan did run where the camera moves, and only there
    scene["looks"]["finish"]["values"]["focus"] = json!(0);
    scene["looks"]["finish"]["values"]["soften"] = json!(0);
    let alike = draw_with(20, &scene, &time, 0, &[27, 31]);
    assert!(alike[0].1 == plain[1].1 && alike[1].1 != plain[5].1);
}

/// Whether the fog sees its light is kept beside the light, also for water, and nobody notices it in a picture.
#[test]
fn shafts_in_the_fog_are_remembered() {
    let (mut scene, time) = film();
    let looks = &mut scene["looks"];
    looks["disc"] =
        json!({"kind": "light.moon", "values": {"bright": 1, "way": [0.1, 1, 0.3], "halo": 0.5}});
    looks["moon"]["values"]["direction"] = json!([0.1, 1, 0.3]);
    looks["fog"]["values"]["bands"] = json!(0.05);
    looks["fog"]["values"]["band_low"] = json!(1);
    looks["fog"]["values"]["band_high"] = json!(3);
    let plain = draw(&scene, &time, 0, &[30]);
    scene["looks"]["fog"]["values"]["shafts"] = json!(1);
    let frames: Vec<u32> = (26..36).collect();
    let back: Vec<u32> = frames.iter().rev().copied().collect();
    let without = draw(&scene, &time, 0, &frames);
    let with = draw(&scene, &time, u32::MAX, &frames);
    let turned = draw(&scene, &time, u32::MAX, &back);
    assert!(with.iter().skip(1).all(|frame| frame.2 > 0));
    for (i, frame) in without.iter().enumerate() {
        assert!(frame.1 == with[i].1, "frame {}", frame.0);
        assert!(
            frame.1 == turned[frames.len() - 1 - i].1,
            "frame {} backwards",
            frame.0
        );
    }
    assert!(without[4].1 != plain[0].1, "there is no shaft to remember");
}

/// Snow that light does not notice falls before stones, window, water and sky. What rests behind it is remembered, and no
/// frame differs from the same one drawn without a memory. With `casts` true the same snow leaves nothing to remember.
#[test]
fn snow_falls_before_what_is_remembered() {
    let (mut scene, time) = film();
    let count = 60;
    let spread = |i: usize, by: usize| ((i * by) % count) as f32 / count as f32 - 0.5;
    let places: Vec<_> = (0..count)
        .map(|i| [4.0 * spread(i, 23), 2.0 * spread(i, 37), 3.0 * spread(i, 1)])
        .collect();
    let table = json!({"id": {"u32": (1..=count).collect::<Vec<_>>()}, "seed": {"u32": (1..=count).collect::<Vec<_>>()},
        "rest_place": {"vec3": places}, "full_size": {"vec3": vec![[0.09, 0.09, 0.09]; count]},
        "fall_speed": {"vec3": vec![[0.3, 0.0, -1.0]; count]}, "tumble": {"vec3": vec![[2.0, 1.0, 0.0]; count]},
        "fall_after": {"i32": vec![0; count]}});
    let fall = json!([{"name": "snow", "operator": "fall", "set": {"at": 0.9, "drag": 0.0, "floor": 0.0, "gravity": 0.1}}]);
    let mut frames = |casts: bool| {
        let objects = scene["objects"].as_array_mut().unwrap();
        objects.truncate(4);
        objects.push(json!({"name": "flakes", "class": "free", "size": [4.2, 2.2, 3.2], "at": [0, -2.5, 2], "look": "stone",
            "casts": casts, "build": {"kind": "pieces", "table": table, "operators": fall}}));
        let list = [28, 29, 30, 31];
        let with = draw(&scene, &time, u32::MAX, &list);
        let plain = draw(&scene, &time, 0, &list);
        for (with, plain) in with.iter().zip(&plain) {
            let differ = (with.1.0.iter().zip(&plain.1.0))
                .filter(|(a, b)| a != b)
                .count();
            assert!(
                with.1 == plain.1,
                "frame {} casts {casts}: {differ}",
                with.0
            );
        }
        with
    };
    let (unlit, lit) = (frames(false), frames(true));
    assert_eq!(unlit.iter().map(|f| f.2).collect::<Vec<_>>(), [0, 4, 4, 4]);
    assert!(lit.iter().all(|f| f.2 == 0));
    // and it is there
    scene["objects"].as_array_mut().unwrap().truncate(4);
    let bare = draw(&scene, &time, 0, &[30]);
    assert!(bare[0].1.0 != unlit[2].1.0);
}

/// Copies of a model at rest, copies that still grow, and copies in the wind: the memory changes no bit, alone and
/// together with the bake. The bake holds no light of copies, so they must not take that of somebody else.
#[test]
fn copies_are_remembered_and_leave_the_bake_alone() {
    let (scene, time) = film();
    let places: Vec<_> = (0..24)
        .map(|n| {
            [
                0.32 * (n % 8) as f32 - 1.1,
                0.5 * (n / 8) as f32 - 0.5,
                -0.5,
            ]
        })
        .collect();
    let blades = json!({"id": {"u32": [1, 2, 3]}, "rest_place": {"vec3": [[0, 0, 0.3], [0.1, 0.05, 0.2], [-0.1, 0, 0.25]]},
        "full_size": {"vec3": [[0.08, 0.05, 0.6], [0.08, 0.06, 0.4], [0.06, 0.06, 0.5]]}});
    let table = json!({"id": {"u32": (1..=24).collect::<Vec<_>>()}, "rest_place": {"vec3": places},
        "lean": {"vec3": vec![[0.2, 0.1, 0.0]; 24]}, "arrive": {"i32": vec![0; 24]}});
    let ways = [
        ("at rest", json!([]), Some(4)),
        (
            "grown",
            json!([{"name": "up", "operator": "grow", "set": {"land": 1.25, "flight": 0.2}}]),
            Some(4),
        ),
        (
            "in the wind",
            json!([{"name": "wind", "operator": "sway"}]),
            None,
        ),
    ];
    for (way, operators, read) in ways {
        let mut scene = scene.clone();
        scene["models"] = json!({"tuft": [{"name": "blades", "class": "wall", "size": [0.3, 0.2, 0.6], "at": [0, 0, 0],
            "look": "stone", "build": {"kind": "pieces", "table": blades}}]});
        let weeds = json!({"name": "weeds", "class": "wall", "size": [3, 2, 1], "at": [0, -2, 0.5], "look": "stone",
            "build": {"kind": "copies", "of": ["tuft"], "table": table, "operators": operators}});
        scene["objects"].as_array_mut().unwrap().push(weeds);
        let list = [26, 31, 32, 33];
        let mut light = Vec::new();
        for bake in [0, 1] {
            scene["looks"]["finish"]["values"] = json!({"still": 1, "bake": bake});
            let plain = draw(&scene, &time, 0, &list);
            let with = draw(&scene, &time, u32::MAX, &list);
            for (with, plain) in with.iter().zip(&plain) {
                assert!(with.1 == plain.1, "frame {}, {way}, bake {bake}", with.0);
            }
            if bake == 0 {
                assert_eq!(with[3].2, read.unwrap_or(0), "{way}");
            }
            light.push(plain[3].1.0.clone());
        }
        // the bake is another way to the same light
        let sum = |all: &[f32]| all.iter().sum::<f32>();
        let light: Vec<Vec<f32>> = light
            .iter()
            .map(|all| all.iter().map(|x| f32::from_bits(*x)).collect())
            .collect();
        let apart: Vec<f32> = light[0]
            .iter()
            .zip(&light[1])
            .map(|(a, b)| (a - b).abs())
            .collect();
        let share = sum(&apart) / sum(&light[0]);
        println!("{way}: bake and rays are {share} apart");
        assert!(share < 0.05, "{way}: {share}");
        let bare = {
            scene["objects"].as_array_mut().unwrap().pop();
            draw(&scene, &time, 0, &[33])
        };
        let bare: Vec<f32> = bare[0].1.0.iter().map(|x| f32::from_bits(*x)).collect();
        let there = bare.iter().zip(&light[1]).filter(|(a, b)| a != b).count();
        assert!(there > 1000, "{way}: the copies are not in the picture");
    }
}

/// `still` 0: nothing is kept, and the noise on resting stones changes with the frame. Without water, fog and film
/// grain nothing else can change, so with `still` 1 the light of two frames is the same.
#[test]
fn the_noise_stands_still_only_when_the_film_wants_it() {
    let (mut scene, time) = film();
    scene["looks"]["fog"]["values"] = json!({"dense": 0, "haze": 0, "bands": 0});
    scene["looks"]["lake"]["values"]["ripple_height"] = json!(0);
    let mut frames = |still: u32| {
        scene["looks"]["finish"] =
            json!({"kind": "picture.finish", "values": {"still": still, "grain": 0}});
        draw(&scene, &time, u32::MAX, &[28, 29, 30])
    };
    let (moving, standing) = (frames(0), frames(1));
    assert_eq!((moving[2].2, standing[2].2), (0, 4));
    assert!(moving[1].1.0 != moving[2].1.0);
    assert!(standing[1].1.0 == standing[2].1.0);
}

/// The word is nothing but the values it stands for: written out they give the same bits. `exact` is the picture without
/// any of them, whatever the finish says, and a film without the word is not touched.
#[test]
fn the_word_for_the_speed_is_the_values_it_stands_for() {
    let (mut scene, time) = film();
    let mut frame = |word: Option<&str>, values: Value| {
        scene["speed"] = json!(word);
        scene["looks"]["finish"]["values"] = values;
        draw_with(32, &scene, &time, 0, &[30]).remove(0).1
    };
    let plain = frame(None, json!({}));
    let quick = frame(None, json!({"focus": 1, "soften": 1, "calm_water": 2, "half_air": 1}));
    assert!(plain != quick);
    assert!(frame(Some("auto"), json!({})) == quick);
    assert!(
        frame(
            Some("auto"),
            json!({"focus": 0, "soften": 0, "calm_water": 0, "half_air": 0})
        ) == plain
    );
    let all = json!({"focus": 1, "soften": 1, "calm_water": 1, "half_air": 1, "still": 1, "bake": 1});
    assert!(frame(Some("exact"), all) == plain);
}
