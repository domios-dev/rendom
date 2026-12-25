//! Models and their copies in a scene text.

use rendom_core::Error;
use rendom_scene::Scene;
use serde_json::{Value, json};

fn object(name: &str, build: Value) -> Value {
    json!({"name": name, "class": "leaf", "size": [1, 1, 1], "at": [0, 0, 0], "look": "grass", "build": build})
}

/// A blade from the ground up to 0.4 m and a stone beside it, copied twice.
fn meadow() -> Value {
    let blades = json!({"kind": "pieces", "table": {
        "id": {"u32": [1, 2]}, "rest_place": {"vec3": [[0, 0, 0.2], [0.3, 0, 0.05]]},
        "full_size": {"vec3": [[0.02, 0.01, 0.4], [0.1, 0.1, 0.1]]}}});
    let copies = json!({"kind": "copies", "of": ["tuft"], "table": {
        "id": {"u32": [1, 2]}, "rest_place": {"vec3": [[0, 0, 0], [5, 0, 0]]},
        "scale": {"f32": [1, 2]}, "lean": {"vec3": [[0, 0, 0], [0.1, 0, 0]]}}});
    json!({"schema": "rendom.scene/1", "name": "meadow", "frame": [9, 16], "seed": 1,
        "looks": {"grass": {"kind": "material.plain"}, "glass": {"kind": "material.pane"}},
        "models": {"tuft": [object("blades", blades)]},
        "objects": [object("grass_front", copies)],
        "shots": [{"name": "one", "from": 0, "to": 1, "camera": [
            {"at": 0, "pos": [0, -9, 1], "target": [0, 0, 1], "vfov": 30}]}]})
}

fn read(scene: &Value) -> Result<Scene, Error> {
    Scene::read(
        "meadow.scene.json",
        &serde_json::to_string_pretty(scene).unwrap(),
    )
}

/// The one mistake after this change.
fn refused(change: impl FnOnce(&mut Value)) -> Error {
    let mut scene = meadow();
    change(&mut scene);
    let error = read(&scene).unwrap_err();
    assert!(error.more.is_empty(), "{error:?}");
    assert!(!error.next.is_empty() && error.place.is_some(), "{error:?}");
    error
}

#[test]
fn copies_are_boxes_round_the_zero_of_their_model() {
    let scene = read(&meadow()).unwrap();
    let (table, _) = scene.objects[0].pieces().unwrap();
    let close = |a: [f32; 3], b: [f32; 3]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-6);
    let sizes = table.vec3s("full_size").unwrap();
    assert!(close(sizes[0], [0.7, 0.1, 0.8]), "{sizes:?}");
    assert!(close(sizes[1], [1.4, 0.2, 1.6]), "{sizes:?}");
    let pieces = table.pieces(scene.objects[0].id()).unwrap();
    assert_eq!(pieces[1].rest_place, [5.0, 0.0, 0.0]);
    assert_eq!(pieces[1].anchor_place, [0.0; 3]);
    // written and read again it is the same
    let text = serde_json::to_string(&scene).unwrap();
    assert_eq!(Scene::read("again", &text).unwrap(), scene);
}

#[test]
fn yaw_turns_the_lean_of_copies_too() {
    let mut scene = meadow();
    scene["objects"][0]["yaw"] = json!(90);
    let scene = read(&scene).unwrap();
    let (table, _) = scene.objects[0].pieces().unwrap();
    let lean = table.vec3s("lean").unwrap()[1];
    assert!(
        (lean[1] - 0.1).abs() < 1e-6 && lean[0].abs() < 1e-6,
        "{lean:?}"
    );
}

#[test]
fn a_model_reads_its_table_from_a_file() {
    let mut scene = meadow();
    let columns = scene["models"]["tuft"][0]["build"]["table"].take();
    scene["models"]["tuft"][0]["build"]["table"] = json!({"file": "tables/blades.json"});
    let file = json!({"schema": "rendom.table/1", "columns": columns,
        "maker": {"script": "x.py", "digest": "0".repeat(64)}});
    let scene = Scene::load("m", &scene.to_string(), |path| {
        assert_eq!(path, "tables/blades.json");
        Ok(file.to_string())
    });
    assert_eq!(scene.unwrap(), read(&meadow()).unwrap());
}

#[test]
fn mistakes_with_copies_have_names_and_places() {
    let cases: Vec<(&str, &str, Value)> = vec![
        (
            "scene.unknown_name",
            "/objects/0/build/of/0",
            json!("tufts"),
        ),
        (
            "copies.variant",
            "/objects/0/build/table/variant",
            json!({"u32": [0, 1]}),
        ),
        (
            "copies.scale",
            "/objects/0/build/table/scale/f32/1",
            json!(0),
        ),
        (
            "copies.lean",
            "/objects/0/build/table/lean/vec3/1",
            json!([0, 0, 0.2]),
        ),
        (
            "copies.of_the_model",
            "/objects/0/build/table/full_size",
            json!({"vec3": [[1, 1, 1], [1, 1, 1]]}),
        ),
        ("model.empty", "/models/spare", json!([])),
        ("model.pane", "/models/tuft/0/look", json!("glass")),
        ("model.seen", "/models/tuft/0/casts", json!(false)),
        (
            "model.build",
            "/models/tuft/0/build",
            json!({"kind": "plane"}),
        ),
        (
            "scene.duplicate_name",
            "/models/tuft/0/name",
            json!("grass_front"),
        ),
        (
            "scene.unknown_key",
            "/models/tuft/0/colour",
            json!([1, 1, 1]),
        ),
    ];
    for (code, path, value) in cases {
        let (place, key) = path.rsplit_once('/').unwrap();
        let error = refused(|scene| {
            let at = scene.pointer_mut(place).unwrap();
            match at {
                Value::Array(list) => list[key.parse::<usize>().unwrap()] = value,
                at => at[key] = value,
            }
        });
        assert_eq!(error.code, code, "{path}: {error:?}");
    }
}
