//! Objects that name a shape, in a scene text.

use rendom_core::{Column, Error, Strikes, Tick};
use rendom_scene::{Scene, state_at};
use serde_json::{Value, json};

fn scene(build: Value) -> Value {
    json!({"schema": "rendom.scene/1", "name": "rocks", "frame": [9, 16], "seed": 1,
        "film": {"shapes": [{"name": "bell", "about": "a bell", "file": "bell.slang",
            "values": [{"name": "lip", "range": [0, 1], "default": 0.3, "see": "how far its rim stands out"}]}]},
        "looks": {"stone": {"kind": "material.slate"}},
        "objects": [{"name": "crag", "class": "rock", "size": [4, 4, 20], "at": [1, 2, 10], "yaw": 30, "look": "stone", "build": build}],
        "tracks": {"crag.sharp": [{"at": 0, "value": 0.2}, {"at": 1, "value": 0.6}]},
        "shots": [{"name": "one", "from": 0, "to": 1, "camera": [{"at": 0, "pos": [0, -60, 12], "target": [0, 0, 10], "vfov": 30}]}]})
}

fn read(scene: &Value) -> Result<Scene, Error> {
    Scene::read("rocks.json", &scene.to_string())
}

#[test]
fn a_named_shape_is_one_piece_with_values_of_its_own() {
    let text = scene(json!({"kind": "field", "shape": "rock", "set": {"faces": 7.0}, "seed": 9}));
    let scene = read(&text).unwrap();
    let object = &scene.objects[0];
    let (table, _) = object.pieces().unwrap();
    assert_eq!((table.rows(), table.u32s("seed")), (1, Some(&[9][..])));
    assert_eq!(table.column("full_size"), Some(&Column::Vec3(vec![[4.0, 4.0, 20.0]])));
    assert!(!object.is_film_field());
    // default, set, and in the middle of its track
    let (shape, values) = scene.shape_of(object, &[].into()).unwrap().unwrap();
    assert_eq!((shape.name.as_str(), &values[..2]), ("rock", &[0.45, 7.0][..]));
    let state = state_at(&scene, &Strikes::default(), Tick::from_seconds(0.5)).unwrap();
    let (_, values) = scene.shape_of(object, &state.values).unwrap().unwrap();
    assert!((values[0] - 0.4).abs() < 1e-5, "{values:?}");
    // the text comes back as it was
    let again = serde_json::to_value(&scene.objects[0].build).unwrap();
    assert_eq!(again, text["objects"][0]["build"]);
    // a shape of the film, and a part of its one field
    let bell = read(&self::scene(json!({"kind": "field", "shape": "bell"}))).unwrap();
    let (shape, values) = bell.shape_of(&bell.objects[0], &[].into()).unwrap().unwrap();
    assert_eq!((shape.file.as_deref(), values), (Some("bell.slang"), vec![0.3]));
    let mut old = self::scene(json!({"kind": "field"}));
    old["film"] = json!({"distance": "field.slang"});
    let old = read(&old).unwrap();
    assert!(old.objects[0].is_film_field() && old.objects[0].pieces().is_none());
    assert_eq!(serde_json::to_value(&old.objects[0].build).unwrap(), json!({"kind": "field"}));
}

#[test]
fn what_no_shape_can_do_is_refused_with_its_place() {
    let refused = |build: Value| {
        let error = read(&scene(build)).unwrap_err();
        (error.code.clone(), error.message)
    };
    let (code, message) = refused(json!({"kind": "field", "shape": "rok"}));
    assert_eq!(code, "scene.unknown_name");
    assert!(message.contains("rok"), "{message}");
    assert_eq!(refused(json!({"kind": "field", "shape": "rock", "set": {"sharp": 3}})).0, "knob.outside");
    let (code, message) = refused(json!({"kind": "field", "shape": "rock", "set": {"shrap": 0.3}}));
    assert_eq!(code, "knob.unknown");
    assert!(message.contains("crag"), "{message}");
    // a part of the film's own field takes neither seed nor values
    let mut text = scene(json!({"kind": "field", "seed": 3}));
    text["film"]["distance"] = json!("field.slang");
    assert_eq!(read(&text).unwrap_err().code, "shape.none");
    assert_eq!(refused(json!({"kind": "field"})).0, "scene.no_field");
    // a track may not lead a value out of its range
    let mut text = scene(json!({"kind": "field", "shape": "rock"}));
    text["tracks"]["crag.sharp"][1]["value"] = json!(1.4);
    let error = read(&text).unwrap_err();
    assert_eq!(error.code, "knob.outside");
    assert!(error.message.contains("crag.sharp"), "{error:?}");
    // a shape of the film without a file, and one that takes a name of the engine
    let mut text = scene(json!({"kind": "field", "shape": "rock"}));
    text["film"]["shapes"][0].as_object_mut().unwrap().remove("file");
    assert_eq!(read(&text).unwrap_err().code, "shape.file");
    let mut text = scene(json!({"kind": "field", "shape": "rock"}));
    text["film"]["shapes"][0]["name"] = json!("rock");
    assert_eq!(read(&text).unwrap_err().code, "shape.name");
}

#[test]
fn a_shape_gets_the_layers_it_reads() {
    let digest = "0".repeat(64);
    let text = |layers: Value| {
        let mut text = scene(json!({"kind": "field", "shape": "bell", "layers": layers}));
        text["film"]["shapes"][0]["layers"] = json!(["sheet"]);
        text
    };
    let good = json!({"sheet": {"file": "layers/sheet.exr", "digest": digest}});
    let done = read(&text(good.clone())).unwrap();
    assert_eq!(serde_json::to_value(&done.objects[0].build).unwrap()["layers"], good);
    for (layers, says) in [
        (json!({}), "no file for the layer"),
        (json!({"sheet": {"file": "sheet.png", "digest": digest}}), "neither .exr nor .rdl"),
        (json!({"sheet": {"file": "../sheet.exr", "digest": digest}}), "sheet.exr"),
        (json!({"sheet": good["sheet"], "other": good["sheet"]}), "does not read"),
    ] {
        let error = read(&text(layers)).unwrap_err();
        assert_eq!(error.code, "shape.layer");
        assert!(error.message.contains(says), "{}", error.message);
    }
    // the name of a value is taken
    let mut twice = text(good);
    twice["film"]["shapes"][0]["layers"] = json!(["lip"]);
    let error = read(&twice).unwrap_err();
    assert!(error.code == "shape.layer" && error.message.contains("lip"), "{error:?}");
}
