//! Objects made of a mesh, as plain text: what stands there, and what is refused.

use rendom_core::Tick;
use rendom_scene::{Build, Scene, state_at};
use serde_json::{Value, json};

fn mesh() -> Value {
    json!({"kind": "mesh", "file": "meshes/oak.glb", "digest": "0".repeat(64)})
}

fn thing(name: &str) -> Value {
    json!({"name": name, "class": "tree", "size": [4, 4, 9], "at": [1, 2, 4.5], "look": "bark", "build": mesh()})
}

fn wood() -> Value {
    let table = json!({"id": {"u32": [1, 2]}, "rest_place": {"vec3": [[0, 0, 0], [9, 0, 0]]}, "scale": {"f32": [1, 1.2]}});
    json!({"schema": "rendom.scene/1", "name": "wood", "frame": [9, 16], "seed": 1,
        "models": {"oak": [thing("oak_body")]},
        "objects": [thing("oak"), {"name": "oaks", "class": "tree", "size": [20, 9, 9], "at": [0, 9, 4], "look": "bark",
            "build": {"kind": "copies", "of": ["oak"], "table": table}}],
        "looks": {"bark": {"kind": "material.plain"}, "glass": {"kind": "material.pane"}},
        "shots": [{"name": "s", "from": 0, "to": 1, "camera": [{"at": 0, "pos": [0, -9, 2], "target": [0, 0, 2], "vfov": 40}]}]})
}

fn read(scene: &Value) -> Result<Scene, rendom_core::Error> {
    Scene::read("wood.json", &scene.to_string())
}

/// For everybody but rays it is one piece as large as its box, and it moves like one.
#[test]
fn a_mesh_is_one_piece_as_large_as_its_box() {
    let mut text = wood();
    text["objects"][0]["build"]["extra"] = json!({"start_place": {"vec3": [[0, 0, 5]]}, "arrive": {"i32": [0]}, "spin": {"vec3": [[0, 0, 0]]}, "lift": {"f32": [0]}});
    text["objects"][0]["build"]["operators"] = json!([{"name": "in", "operator": "arrival", "set": {"land": 0.5, "flight": 0.4}}]);
    let scene = read(&text).unwrap();
    assert!(matches!(scene.objects[0].build, Build::Mesh { .. }));
    let (table, graph) = scene.objects[0].pieces().unwrap();
    assert_eq!((table.rows(), graph.nodes.len()), (1, 1));
    assert_eq!(table.vec3s("full_size").unwrap(), [[4.0, 4.0, 9.0]]);
    let state = state_at(&scene, &Default::default(), Tick(30_000)).unwrap();
    assert_eq!(state.objects[0].space().unwrap().middle, [1.0, 2.0, 4.5]);
    // written and read again it says the same
    let again = serde_json::to_value(&scene).unwrap();
    assert_eq!(again["models"]["oak"][0]["build"], mesh());
    // the copies know how much room it needs
    let (table, _) = scene.objects[1].pieces().unwrap();
    assert_eq!(table.vec3s("full_size").unwrap()[0], [6.0, 8.0, 18.0]);
}

/// Without a look it has the colours of its file, and parts of it may have looks of their own.
#[test]
fn a_mesh_without_a_look_has_its_own_colours() {
    let mut text = wood();
    text["objects"][0].as_object_mut().unwrap().remove("look");
    text["models"]["oak"][0].as_object_mut().unwrap().remove("look");
    text["models"]["oak"][0]["build"]["parts"] = json!({"leaves": "bark"});
    let scene = read(&text).unwrap();
    assert_eq!(scene.looks[&scene.objects[0].look].kind.as_str(), "material.mesh");
    let inner = scene.model_objects().next().unwrap();
    let looks: Vec<&str> = inner.looks().map(|look| look.as_str()).collect();
    assert_eq!(looks, ["mesh_colours", "bark"]);
    // nothing else may go without one
    text["objects"][1].as_object_mut().unwrap().remove("look");
    let error = read(&text).unwrap_err();
    assert!(error.code == "look.no_mesh", "{error:?}");
    text["objects"][0]["look"] = json!("bark");
    text["models"]["oak"][0]["look"] = json!("bark");
    let error = read(&text).unwrap_err();
    assert!(error.message.contains("names no look"), "{error:?}");
}

#[test]
fn mistakes_with_meshes_have_names_and_next_steps() {
    let cases: Vec<(&str, &str, Value)> = vec![
        ("mesh.file", "/objects/0/build/file", json!("../oak.glb")),
        ("mesh.file", "/objects/0/build/file", json!("meshes/oak.obj")),
        ("mesh.ticks", "/objects/0/build/ticks", json!([0])),
        ("mesh.ticks", "/models/oak/0/build/ticks", json!([0, 2000, 2000])),
        ("mesh.glass", "/objects/0/look", json!("glass")),
        ("mesh.glass", "/objects/0/build/parts", json!({"window": "glass"})),
        ("scene.unknown_name", "/objects/0/build/parts", json!({"leaves": "leaf"})),
        ("model.pane", "/models/oak/0/look", json!("glass")),
        ("model.mesh", "/models/oak", json!([thing("oak_body"), {"name": "stump", "class": "tree", "size": [1, 1, 1], "at": [0, 0, 0], "look": "bark"}])),
        ("model.moves", "/models/oak/0/build/operators", json!([{"name": "in", "operator": "arrival"}])),
        ("scene.unknown_key", "/objects/0/build/shape", json!("rock")),
    ];
    for (code, path, value) in cases {
        let mut scene = wood();
        let (place, key) = path.rsplit_once('/').unwrap();
        scene.pointer_mut(place).unwrap()[key] = value;
        let error = read(&scene).unwrap_err();
        assert_eq!(error.code, code, "{path}: {error:?}");
        assert!(!error.next.is_empty(), "{error:?}");
    }
}

#[test]
fn mesh_ik_constraints_round_trip_and_validate() {
    let mut text = wood();
    text["objects"][0]["build"]["ik"] = json!([
        {
            "name": "foot_l",
            "kind": "two_bone",
            "bone": "foot_l",
            "target": [0.1, -0.2, 0.0],
            "pole": [0.1, -1.0, 0.5]
        },
        {
            "name": "arm_r",
            "kind": "fabrik",
            "bone": "hand_r",
            "root": "shoulder_r",
            "target": [0.5, -0.4, 1.3],
            "space": "local",
            "weight": 0.75
        },
        {
            "name": "look",
            "kind": "look_at",
            "bone": "head",
            "target": [0.0, -3.0, 1.7],
            "max_angle": 60.0,
            "aim_axis": [0.0, -1.0, 0.0]
        }
    ]);
    text["tracks"] = json!({
        "oak.ik.foot_l.x": [{"at": 0, "value": 0.1, "ease": "spline"}, {"at": 1, "value": 0.4, "ease": "spline"}],
        "oak.ik.foot_l.weight": [{"at": 0, "value": 0.0, "ease": "smooth"}, {"at": 1, "value": 1.0}]
    });
    let scene = read(&text).unwrap();
    let Build::Mesh { ik, .. } = &scene.objects[0].build else {
        panic!("expected mesh build");
    };
    assert_eq!(ik.len(), 3);
    assert_eq!(ik[0].space, rendom_scene::IkSpace::World);
    assert_eq!(ik[0].weight, 1.0);
    assert_eq!(ik[1].space, rendom_scene::IkSpace::Local);
    assert_eq!(ik[1].root.as_deref(), Some("shoulder_r"));
    assert_eq!(ik[2].max_angle, Some(60.0));

    // Round-trip through JSON preserves all IK fields and omits default space/weight.
    let serialized = serde_json::to_string(&scene).unwrap();
    let again = Scene::read("wood.json", &serialized).unwrap();
    assert_eq!(scene, again);

    // Invalid IK definitions are refused cleanly.
    for (code, bad_ik) in [
        (
            "ik.duplicate_name",
            json!([
                {"name": "foot", "kind": "two_bone", "bone": "foot_l", "target": [0, 0, 0]},
                {"name": "foot", "kind": "look_at", "bone": "head", "target": [0, -1, 1]}
            ]),
        ),
        (
            "ik.invalid_value",
            json!([{"name": "foot", "kind": "two_bone", "bone": "", "target": [0, 0, 0]}]),
        ),
        (
            "ik.invalid_value",
            json!([{"name": "foot", "kind": "two_bone", "bone": "foot_l", "target": [0, 0, 0], "weight": 1.5}]),
        ),
        (
            "ik.invalid_value",
            json!([{"name": "look", "kind": "look_at", "bone": "head", "target": [0, -1, 1], "max_angle": 200.0}]),
        ),
        (
            "ik.invalid_value",
            json!([{"name": "look", "kind": "look_at", "bone": "head", "target": [0, -1, 1], "aim_axis": [0, 0, 0]}]),
        ),
        (
            "ik.invalid_value",
            json!([{"name": "bad.dot", "kind": "look_at", "bone": "head", "target": [0, -1, 1]}]),
        ),
    ] {
        let mut s = wood();
        s["objects"][0]["build"]["ik"] = bad_ik;
        let err = read(&s).unwrap_err();
        assert_eq!(err.code, code, "{err:?}");
    }
}
