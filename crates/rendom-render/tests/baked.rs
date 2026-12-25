//! Frames of a pile read from its bake: the same in any order and from two renderers, and never without it.

use rendom_core::{Digest, Error, FilmTime};
use rendom_gpu::{Device, DeviceOptions};
use rendom_render::{Film, Quality, Renderer, field::Field};
use rendom_scene::Scene;
use rendom_sim::{Distances, bake};
use serde_json::json;
use std::path::Path;

fn film() -> (Scene, FilmTime) {
    let place = |i: usize| [(i % 5) as f32 * 0.6 - 1.2, (i / 5 % 5) as f32 * 0.6 - 1.2, 0.5 * (i / 25) as f32];
    let scene = json!({"schema": "rendom.scene/1", "name": "t", "frame": [9, 16], "seed": 3, "film": {"distance": "hill.slang"},
        "objects": [
            {"name": "hill", "class": "rock", "size": [30, 30, 8], "at": [0, 0, -3], "look": "stone", "build": {"kind": "field"}},
            {"name": "block", "class": "block", "size": [1, 1, 1], "at": [3, 0, 1.5], "look": "stone"},
            {"name": "stones", "class": "wall", "size": [3, 3, 3], "at": [0, 0, 1.5], "look": "stone", "build": {"kind": "pieces",
                "table": {"id": {"u32": (1..=125).collect::<Vec<_>>()},
                    "rest_place": {"vec3": (0..125).map(place).collect::<Vec<_>>()},
                    "full_size": {"vec3": vec![[0.5, 0.45, 0.4]; 125]}},
                "operators": [{"name": "crash", "operator": "simulate", "set": {"at": 0.5, "burst": 2}}]}}],
        "looks": {"stone": {"kind": "material.slate"}, "sun": {"kind": "light.key", "values": {"strength": 2}}},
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

fn draw(gpu: &Device, film: Film, frames: &[u32]) -> (Vec<(u32, Digest)>, u32) {
    let quality = Quality { size: [180, 320], samples: 4, ..Quality::named("draft").unwrap() };
    let mut renderer = Renderer::new(gpu, film, &quality).unwrap();
    assert_eq!(renderer.caches().len(), 1);
    let mut remembered = 0;
    let mut done: Vec<(u32, Digest)> = frames
        .iter()
        .map(|frame| {
            let started = renderer.start(*frame).unwrap();
            let drawn = renderer.finish(started).unwrap();
            remembered += drawn.remembered.read;
            (*frame, Digest::of(bytemuck::cast_slice(drawn.picture.pixels().as_f32().unwrap())))
        })
        .collect();
    done.sort();
    (done, remembered)
}

#[test]
fn frames_of_a_pile_are_the_same_in_any_order_and_a_still_pile_is_remembered() {
    let (scene, time) = film();
    let folder = tempfile::tempdir().unwrap();
    std::fs::write(folder.path().join("hill.slang"), HILL).unwrap();
    let film = Film { scene: &scene, time: &time, folder: folder.path() };
    let gpu = Device::new(DeviceOptions::default()).unwrap();
    let quality = Quality::named("draft").unwrap();
    let error = Renderer::new(&gpu, film, &quality).err().unwrap();
    assert_eq!(error.code, "cache.missing");

    let mut ask = |tick| -> Result<Box<dyn Distances>, Error> { Ok(Box::new(Field::new(&gpu, film, tick)?)) };
    let done = bake(&scene, &time, folder.path(), None, &mut ask, &mut |_| {}).unwrap().remove(0);
    assert!(done.rests && done.lost == 0, "{done:?}");
    // the ground the card was asked for is the ground of the picture
    let mut field = Field::new(&gpu, film, rendom_core::Tick(24_000)).unwrap();
    let found = field.at(&[[0.0, 0.0, 2.0], [-3.0, -2.0, 1.2], [9.0, 9.0, 1.0]]).unwrap();
    for (found, right) in found.iter().zip([0.9, 0.0, 0.9]) {
        assert!((found - right).abs() < 1e-3, "{found} for {right}");
    }

    let end = (12 + (done.seconds * 24.0) as u32).min(284);
    // from the script over the change into the fall, and at the end
    let frames: Vec<u32> = (10..16).chain([20, 30]).chain(end..end + 4).collect();
    let mixed: Vec<u32> = [5, 9, 0, 11, 3, 7, 1, 10, 2, 8, 4, 6].map(|n| frames[n]).to_vec();
    let (forward, remembered) = draw(&gpu, film, &frames);
    assert_eq!(forward, draw(&gpu, film, &mixed).0);
    assert!(remembered > 0, "a pile that lies still is not drawn anew");
    let other = |a: u32, b: u32| forward.iter().find(|f| f.0 == a).unwrap().1 != forward.iter().find(|f| f.0 == b).unwrap().1;
    assert!(other(13, 14) && other(20, 30), "the stones move");
    assert!(Path::new(folder.path()).join("baked/crash/bake.json").is_file());
}
