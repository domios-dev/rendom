//! Frames of a pile read from its bake: the same in any order and from two renderers, and never without it.

use rendom_core::time::sample_tick;
use rendom_core::{Digest, Error, FilmTime};
use rendom_gpu::{Device, DeviceOptions};
use rendom_render::{ENGINE, Film, FrameInputs, Quality, Renderer, field::Field};
use rendom_scene::{Build, Scene, state_at};
use rendom_sim::{Bake, Distances, bake, open};
use serde_json::json;
use std::path::Path;
use std::sync::{LazyLock, Mutex};

/// A process has one device.
static GPU: LazyLock<Mutex<Device>> =
    LazyLock::new(|| Mutex::new(Device::new(DeviceOptions::default()).unwrap()));

/// Stones over a hill, or over flat ground: only without a distance field does a film keep the light of what rests.
fn film(hill: bool) -> (Scene, FilmTime) {
    let place = |i: usize| {
        [
            (i % 5) as f32 * 0.6 - 1.2,
            (i / 5 % 5) as f32 * 0.6 - 1.2,
            0.5 * (i / 25) as f32,
        ]
    };
    let ground = if hill {
        json!({"name": "hill", "class": "rock", "size": [30, 30, 8], "at": [0, 0, -3], "look": "stone", "build": {"kind": "field"}})
    } else {
        json!({"name": "ground", "class": "ground", "size": [40, 40, 0.2], "at": [0, 0, -0.1], "look": "stone", "build": {"kind": "plane"}})
    };
    let field = if hill {
        json!({"distance": "hill.slang"})
    } else {
        json!({})
    };
    let scene = json!({"schema": "rendom.scene/1", "name": "t", "frame": [9, 16], "seed": 3, "film": field,
        "objects": [
            ground,
            {"name": "block", "class": "block", "size": [1, 1, 1], "at": [3, 0, 1.5], "look": "stone"},
            {"name": "stones", "class": "wall", "size": [3, 3, 3], "at": [0, 0, 1.5], "look": "stone", "build": {"kind": "pieces",
                "table": {"id": {"u32": (1..=125).collect::<Vec<_>>()},
                    "rest_place": {"vec3": (0..125).map(place).collect::<Vec<_>>()},
                    "full_size": {"vec3": vec![[0.5, 0.45, 0.4]; 125]}},
                "operators": [{"name": "crash", "operator": "simulate", "set": {"at": 0.5, "burst": 2}}]}}],
        "looks": {"stone": {"kind": "material.slate"}, "sun": {"kind": "light.key", "values": {"strength": 2}},
            "finish": {"kind": "picture.finish", "values": {"still": 1}}},
        "shots": [{"name": "s", "from": 0, "to": 12, "shutter": 0.5,
            "camera": [{"at": 0, "pos": [0, -12, 5], "target": [0, 0, 0.5], "vfov": 45}]}]});
    let time = json!({"rate": [24, 1], "end": 576_000, "strikes": {}});
    (
        Scene::read("scene.json", &scene.to_string()).unwrap(),
        FilmTime::read("time.json", &time.to_string()).unwrap(),
    )
}

/// 1 m high in the middle; the ball looks out of the slope.
const HILL: &str = "import names;
FieldPoint film_distance(float3 place, FilmMoment moment)
{
    float ground = 0.9 * (place.z - exp(-0.1 * dot(place.xy, place.xy)));
    return { min(ground, length(place - float3(-3, -2, 0)) - 1.2), OBJECT_HILL, place };
}
";

fn draw(gpu: &Device, film: Film, frames: &[u32], keep: u32) -> (Vec<(u32, Digest)>, u32) {
    let quality = Quality {
        size: [180, 320],
        samples: 4,
        ..Quality::named("draft").unwrap()
    };
    let mut renderer = Renderer::new(gpu, film, &quality).unwrap();
    renderer.remember(keep);
    assert_eq!(renderer.caches().len(), 1);
    let mut remembered = 0;
    let mut done: Vec<(u32, Digest)> = frames
        .iter()
        .map(|frame| {
            let started = renderer.start(*frame).unwrap();
            let drawn = renderer.finish(started).unwrap();
            remembered += drawn.remembered.read;
            (
                *frame,
                Digest::of(bytemuck::cast_slice(
                    drawn.picture.pixels().as_f32().unwrap(),
                )),
            )
        })
        .collect();
    done.sort();
    (done, remembered)
}

#[test]
fn frames_of_a_pile_are_the_same_in_any_order() {
    let (scene, time) = film(true);
    let folder = tempfile::tempdir().unwrap();
    std::fs::write(folder.path().join("hill.slang"), HILL).unwrap();
    let film = Film {
        scene: &scene,
        time: &time,
        folder: folder.path(),
    };
    let gpu = GPU.lock().unwrap_or_else(|broken| broken.into_inner());
    let quality = Quality::named("draft").unwrap();
    let error = Renderer::new(&gpu, film, &quality).err().unwrap();
    assert_eq!(error.code, "cache.missing");

    let mut ask =
        |tick| -> Result<Box<dyn Distances>, Error> { Ok(Box::new(Field::new(&gpu, film, tick)?)) };
    let done = bake(&scene, &time, folder.path(), None, &mut ask, &mut |_| {})
        .unwrap()
        .remove(0);
    assert!(done.rests && done.lost == 0, "{done:?}");
    // the ground the card was asked for is the ground of the picture
    let mut field = Field::new(&gpu, film, rendom_core::Tick(24_000)).unwrap();
    let found = field
        .at(&[[0.0, 0.0, 2.0], [-3.0, -2.0, 1.2], [9.0, 9.0, 1.0]])
        .unwrap();
    for (found, right) in found.iter().zip([0.9, 0.0, 0.9]) {
        assert!((found - right).abs() < 1e-3, "{found} for {right}");
    }

    let end = (12 + (done.seconds * 24.0) as u32).min(284);
    // from the script over the change into the fall, and at the end
    let frames: Vec<u32> = (10..16).chain([20, 30]).chain(end..end + 4).collect();
    let mixed: Vec<u32> = [5, 9, 0, 11, 3, 7, 1, 10, 2, 8, 4, 6]
        .map(|n| frames[n])
        .to_vec();
    let forward = draw(&gpu, film, &frames, u32::MAX).0;
    assert_eq!(forward, draw(&gpu, film, &mixed, u32::MAX).0);
    let other = |a: u32, b: u32| {
        forward.iter().find(|f| f.0 == a).unwrap().1 != forward.iter().find(|f| f.0 == b).unwrap().1
    };
    assert!(other(13, 14) && other(20, 30), "the stones move");
    assert!(
        Path::new(folder.path())
            .join("baked/crash/bake.json")
            .is_file()
    );
}

#[test]
fn the_light_of_a_pile_that_lies_still_is_kept_and_changes_no_bit() {
    let (scene, time) = film(false);
    let folder = tempfile::tempdir().unwrap();
    let film = Film {
        scene: &scene,
        time: &time,
        folder: folder.path(),
    };
    let gpu = GPU.lock().unwrap_or_else(|broken| broken.into_inner());
    let mut ask = |_| -> Result<Box<dyn Distances>, Error> { panic!("flat ground needs no card") };
    let done = bake(&scene, &time, folder.path(), None, &mut ask, &mut |_| {})
        .unwrap()
        .remove(0);
    assert!(done.rests, "{done:?}");
    let end = 12 + (done.seconds * 24.0) as u32;
    // while they fall nothing is kept
    assert_eq!(draw(&gpu, film, &[16, 17, 18], u32::MAX).1, 0);
    let frames: Vec<u32> = (end..end + 4).collect();
    let (with, read) = draw(&gpu, film, &frames, u32::MAX);
    let (without, none) = draw(&gpu, film, &frames, 0);
    assert!(read > 0 && none == 0, "{read} and {none}");
    assert_eq!(with, without);
}

/// What the queue keeps of these frames, and what they show.
fn seen(gpu: &Device, film: Film, frames: &[u32]) -> Vec<(u32, Digest, Digest)> {
    let quality = Quality {
        size: [180, 320],
        samples: 4,
        ..Quality::named("draft").unwrap()
    };
    let renderer = Renderer::new(gpu, film, &quality).unwrap();
    let inputs = FrameInputs {
        frame: 0,
        scene: film.scene,
        time: film.time,
        shaders: renderer.shaders(),
        quality: &quality,
        caches: renderer.caches(),
        engine: ENGINE,
        tracing: "",
    };
    let identities = inputs.identities(0..288).unwrap();
    let pictures = draw(gpu, film, frames, u32::MAX).0;
    pictures
        .into_iter()
        .map(|(frame, picture)| (frame, identities[frame as usize], picture))
        .collect()
}

/// Up to the moment `at` nobody reads the store, and behind the later of two ends the pile lies as it lay.
#[test]
fn a_moved_fall_leaves_the_frames_before_it_and_the_pile_after_it_current() {
    let (scene, time) = film(false);
    let mut later = scene.clone();
    let Build::Pieces { operators, .. } = &mut later.objects[2].build else {
        unreachable!()
    };
    let at = operators.nodes[0]
        .set
        .values_mut()
        .find(|value| **value == rendom_motion::Value::Number(0.5))
        .unwrap();
    // 3 frames
    *at = rendom_motion::Value::Number(0.625);
    let mut ask = |_| -> Result<Box<dyn Distances>, Error> { panic!("flat ground needs no card") };
    let mut frames = Vec::new();
    let mut films = Vec::new();
    for scene in [&scene, &later] {
        let folder = tempfile::tempdir().unwrap();
        let done = bake(scene, &time, folder.path(), None, &mut ask, &mut |_| {})
            .unwrap()
            .remove(0);
        let end = 15 + (done.seconds * 24.0).ceil() as u32;
        // the last frames of the script, the first of the fall, and the pile
        frames = (9..18).chain([30]).chain(end..end + 3).collect();
        films.push((scene, folder));
    }
    let bakes: Vec<Bake> = films
        .iter()
        .map(|(scene, folder)| open(scene, &time, folder.path()).unwrap().bakes()[0].clone())
        .collect();
    assert_eq!(
        bakes[0].digest, bakes[1].digest,
        "a moved moment keeps the bake"
    );
    let gpu = GPU.lock().unwrap_or_else(|broken| broken.into_inner());
    let [before, after] = [0, 1].map(|i| {
        let (scene, folder) = &films[i];
        seen(
            &gpu,
            Film {
                scene,
                time: &time,
                folder: folder.path(),
            },
            &frames,
        )
    });
    let mut outdated = Vec::new();
    for ((frame, a, shown), (_, b, now)) in before.iter().zip(&after) {
        assert!(a != b || shown == now, "frame {frame} is wrongly current");
        if a != b {
            outdated.push(*frame);
        }
    }
    // frame 12 opens at 0.5 s, and its later samples fall already; at 0.625 s frame 15 does the same
    assert_eq!(outdated, [12, 13, 14, 15, 16, 17, 30]);
}

#[test]
fn another_bake_is_no_matter_of_the_frames_before_it_and_the_order_of_the_text_of_none() {
    let (mut scene, time) = film(false);
    let quality = Quality::named("draft").unwrap();
    let ask = |scene: &Scene, bakes: &[Bake]| {
        let inputs = FrameInputs {
            frame: 0,
            scene,
            time: &time,
            shaders: &[],
            quality: &quality,
            caches: bakes,
            engine: ENGINE,
            tracing: "",
        };
        inputs.identities(0..288).unwrap()
    };
    let bake = |text: &[u8]| Bake {
        digest: Digest::of(text),
        at: rendom_core::Tick(24_000),
        end: rendom_core::Tick(96_000),
        objects: vec![rendom_core::Name::new("stones").unwrap()],
    };
    let first = ask(&scene, &[bake(b"a")]);
    let other = ask(&scene, &[bake(b"b")]);
    let outdated: Vec<usize> = (0..288).filter(|i| first[*i] != other[*i]).collect();
    assert_eq!(outdated, (12..288).collect::<Vec<_>>());

    let folder = tempfile::tempdir().unwrap();
    let mut dry = |_| -> Result<Box<dyn Distances>, Error> { panic!("flat ground needs no card") };
    rendom_sim::bake(&scene, &time, folder.path(), None, &mut dry, &mut |_| {}).unwrap();
    let bakes = open(&scene, &time, folder.path()).unwrap().bakes().to_vec();
    let first = ask(&scene, &bakes);
    scene.objects.reverse();
    let turned = open(&scene, &time, folder.path()).expect("the bake still belongs to the scene");
    assert_eq!(turned.bakes(), bakes);
    assert_eq!(ask(&scene, turned.bakes()), first);
}

/// Halves every half second.
const COOL: &str =
    "CoolOut cool(CoolIn my) { return { exp2(-float(max(my.tick - my.at, 0)) / 24000.0) }; }
";
const GLOW: &str = "import film;
import hit;
import names;
Surface film_surface(Hit hit, float pixel, FilmMoment moment)
{
    Surface s = plainSurface(float3(0.0), 1.0, hit.normal);
    s.glow = float3(piece_heat(hit));
    return s;
}
";

/// The places come from the store, the heat from an operator of the film: it goes on after the stones have come loose.
#[test]
fn stones_that_glow_go_on_cooling_while_they_fall() {
    let (mut scene, time) = film(false);
    let folder = tempfile::tempdir().unwrap();
    std::fs::write(folder.path().join("cool.slang"), COOL).unwrap();
    std::fs::write(folder.path().join("glow.slang"), GLOW).unwrap();
    let mut text = serde_json::to_value(&scene).unwrap();
    text["film"]["operators"] = json!([{"name": "cool", "about": "cools", "file": "cool.slang", "reads": [],
        "writes": [{"name": "heat", "kind": "f32"}], "parameters": {"at": "time"}}]);
    let stones = text["objects"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|o| o["name"] == "stones")
        .unwrap();
    stones["look"] = json!("hot");
    stones["build"]["operators"] = json!([{"name": "cooling", "operator": "cool", "set": {"at": 0}},
        {"name": "crash", "operator": "simulate", "inputs": ["cooling"], "set": {"at": 0.5, "burst": 2}}]);
    text["looks"] = json!({"hot": {"kind": "material.film", "surface": "glow.slang"}, "stone": {"kind": "material.slate"},
        "night": {"kind": "light.sky", "values": {"low": [0, 0, 0], "high": [0, 0, 0]}},
        "finish": {"kind": "picture.finish", "values": {"bounces": 0}}});
    scene = Scene::read("scene.json", &text.to_string()).unwrap();
    let film = Film {
        scene: &scene,
        time: &time,
        folder: folder.path(),
    };
    let gpu = GPU.lock().unwrap_or_else(|broken| broken.into_inner());
    let mut ask = |_| -> Result<Box<dyn Distances>, Error> { panic!("flat ground needs no card") };
    bake(&scene, &time, folder.path(), None, &mut ask, &mut |_| {}).unwrap();
    let quality = Quality {
        size: [180, 320],
        samples: 4,
        ..Quality::named("draft").unwrap()
    };
    let mut renderer = Renderer::new(&gpu, film, &quality).unwrap();
    // it comes loose at frame 12
    for frame in [5_i64, 13, 20, 36] {
        let started = renderer.start(frame as u32).unwrap();
        let drawn = renderer.finish(started).unwrap();
        let open = time.rate.frame_to_tick(frame);
        let state = state_at(&scene, &time.strikes, open).unwrap();
        let length = time.rate.shutter(frame, state.shutter);
        let heat = (0..4)
            .map(|s| (-sample_tick(open, length, s).0 as f64 / 24_000.0).exp2())
            .sum::<f64>()
            / 4.0;
        let picture = drawn.frame.color().unwrap().image();
        let most = picture
            .pixels()
            .as_f32()
            .unwrap()
            .iter()
            .copied()
            .fold(0.0, f32::max);
        assert!(
            (f64::from(most) - heat).abs() < 1e-5,
            "frame {frame}: {most} for {heat}"
        );
    }
}
