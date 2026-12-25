//! A light that names a thing takes its place from it. So a frame that shows the light is outdated when the thing moves,
//! also where the thing itself is not in the picture.
use rendom_core::FilmTime;
use rendom_render::{FrameInputs, Quality};
use rendom_scene::Scene;
use serde_json::json;

#[test]
fn a_moved_thing_makes_every_frame_that_sees_its_light_outdated() {
    let identities = |x: f32, named: bool| {
        let mut key = json!({"kind": "light.key", "values": {"direction": [0, -1, 1]}});
        if named {
            key["behind"] = json!("tower");
        }
        let scene = json!({"schema": "rendom.scene/1", "name": "t", "frame": [9, 16], "seed": 1,
            "objects": [
                {"name": "floor", "class": "stage", "size": [40, 40, 0.2], "at": [0, 0, -0.1], "look": "stone", "build": {"kind": "plane"}},
                {"name": "tower", "class": "tower", "size": [1, 1, 4], "at": [x, 90, 2], "look": "stone"}],
            "looks": {"stone": {"kind": "material.plain"}, "key": key},
            "shots": [{"name": "s", "from": 0, "to": 1, "camera": [
                {"at": 0, "pos": [0, -9, 9], "target": [0, 0, 0], "vfov": 20}, {"at": 1, "pos": [2, -9, 9], "target": [0, 0, 0], "vfov": 20}]}]});
        let scene = Scene::read("scene.json", &scene.to_string()).unwrap();
        let time = json!({"rate": [24, 1], "end": 48000, "strikes": {}});
        let time = FilmTime::read("time.json", &time.to_string()).unwrap();
        let inputs = FrameInputs {
            frame: 0,
            scene: &scene,
            time: &time,
            shaders: &[],
            quality: &Quality::named("draft").unwrap(),
            caches: &[],
            pictures: rendom_render::Pictures::none(),
            engine: "test",
            tracing: "",
        };
        inputs.identities(0..24).unwrap()
    };
    let (here, there) = (identities(0.0, true), identities(3.0, true));
    assert_eq!(here, identities(0.0, true));
    assert!(here.iter().zip(&there).all(|(a, b)| a != b));
}
