//! Written scenes, with relations, parts, repeats and made tables, in the commands that read
//! scenes. No card: `render --dry-run` goes through the same loader as a real run.

use rendom_store::{MutateOptions, NoopHook, SceneStore};
use serde_json::{Value, json};
use std::path::Path;
use std::process::Command;
use tempfile::TempDir;

fn rendom(folder: &Path, words: &[&str]) -> (i32, Value) {
    let out = Command::new(env!("CARGO_BIN_EXE_rendom")).args(words).current_dir(folder).output().unwrap();
    let text = String::from_utf8(out.stdout).unwrap();
    let answer = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{e}: {text}"));
    (out.status.code().unwrap(), answer)
}

const DRY: [&str; 6] = ["render", "draft", "--scene", "scene.json", "--dry-run", "--json"];

#[test]
fn script_uses_the_mesh_surface_under_a_new_support() {
    let folder = TempDir::new().unwrap();
    let path = folder.path();
    let mut ramp = rendom_form::Mesh::default();
    ramp.places = vec![[-4., -2., -2.], [4., -2., 2.], [4., 2., 2.], [-4., 2., -2.]];
    ramp.normals = vec![[-0.4472136, 0., 0.8944272]; 4];
    ramp.corners = vec![[0, 1, 2], [0, 2, 3]];
    let bytes = rendom_form::write_glb("ramp", &[ramp], &Default::default());
    let digest = rendom_core::Digest::of(&bytes);
    std::fs::write(path.join("ramp.glb"), bytes).unwrap();
    let scene = json!({
        "schema": "rendom.scene/1", "name": "ramp", "frame": [1080, 1920], "seed": 17,
        "objects": [
            {"name": "ground", "class": "stage", "size": [40,40,1], "at": [0,0,-0.5]},
            {"name": "ramp", "class": "free", "size_reason": "ramp", "size": [8,4,4],
             "at": [0,0,2], "build": {"kind": "mesh", "file": "ramp.glb", "digest": digest}}
        ],
        "shots": [{"name": "s1", "from": 0, "to": 2,
                   "camera": [{"at": 0, "pos": [0,-15,4], "target": [0,0,1], "vfov": 38}]}]
    });
    SceneStore::create(path.join("scene.json"), scene, &NoopHook).unwrap();
    let script = r#"
        local ramp = scene.find("ramp")[1]
        assert(math.abs(ramp.top[3] - 2) < .001)
        scene.add("box", {name="crate", on="ramp", at={-3,0,0}, size={.2,.2,.4}})
        local crate = scene.find("crate")[1]
        assert(math.abs(crate.top[3] - .9) < .001)
        scene.add("box", {name="cap", space=on_top_of(crate), size={.1,.1,.1}})
        scene.add("light.small", {name="lamp", on=crate.name})
    "#;
    std::fs::write(path.join("edit.luau"), script).unwrap();
    let (exit, answer) = rendom(path, &["script", "run", "edit.luau", "--by", "anna", "--json"]);
    assert_eq!(exit, 0, "{answer}");
    let saved: Value = serde_json::from_slice(&std::fs::read(path.join("scene.json")).unwrap()).unwrap();
    let lamp = &saved["looks"]["lamp"]["values"]["place"];
    assert_eq!((lamp[0].as_f64(), lamp[1].as_f64()), (Some(-3.0), Some(0.0)));
    assert!((lamp[2].as_f64().unwrap() - 0.9).abs() < 0.001, "{lamp}");
}

#[test]
fn script_tops_follow_repeats_and_parts() {
    let (folder, text) = film();
    let path = folder.path();
    let mut scene: Value = serde_json::from_str(&text).unwrap();
    scene["objects"].as_array_mut().unwrap().push(json!({
        "name": "posts", "class": "free", "size_reason": "post",
        "size": [0.5,0.5,2], "at": [0,30,1],
        "repeat": {"count": 3, "along": "x", "gap": 1}
    }));
    std::fs::write(path.join("scene.json"), serde_json::to_vec(&scene).unwrap()).unwrap();
    let script = r#"
        for _, name in {"main", "posts"} do
          scene.add("light.small", {name=name.."_lamp", space=on_top_of(scene.find(name)[1])})
        end
    "#;
    std::fs::write(path.join("edit.luau"), script).unwrap();
    let (exit, answer) = rendom(path, &["script", "run", "edit.luau", "--by", "anna", "--json"]);
    assert_eq!(exit, 0, "{answer}");
    let saved: Value = serde_json::from_slice(&std::fs::read(path.join("scene.json")).unwrap()).unwrap();
    for (name, y, z) in [("main_lamp", 0.0, 40.0), ("posts_lamp", 30.0, 2.0)] {
        let place = &saved["looks"][name]["values"]["place"];
        assert_eq!((place[1].as_f64(), place[2].as_f64()), (Some(y), Some(z)), "{place}");
    }
}

#[test]
fn script_thing_keys_have_the_same_order_in_sixty_processes() {
    for count in [2, 8] {
        let folder = TempDir::new().unwrap();
        let path = folder.path();
        let boxes: Vec<_> = (0..count)
            .map(|i| json!({"name": format!("post_{i}"), "class": "free", "size_reason": "post",
                            "at": [i,0,0.5], "size": [0.2,0.2,1]}))
            .collect();
        let scene = json!({
            "schema": "rendom.scene/1", "name": "posts", "frame": [1080, 1920], "seed": 17,
            "objects": boxes,
            "shots": [{"name": "s1", "from": 0, "to": 2,
                       "camera": [{"at": 0, "pos": [0,-15,4], "target": [0,0,1], "vfov": 38}]}]
        });
        SceneStore::create(path.join("scene.json"), scene, &NoopHook).unwrap();
        let script = r#"
            local chosen = {}
            for _, thing in scene.find("post_*") do chosen[thing] = true end
            local yaw = 0
            for thing in chosen do
              yaw += 10
              scene.set(thing.name .. ".yaw", yaw)
            end
        "#;
        std::fs::write(path.join("edit.luau"), script).unwrap();
        let mut first = None;
        for _ in 0..60 {
            let (exit, answer) = rendom(
                path, &["script", "run", "edit.luau", "--by", "anna", "--dry-run", "--json"],
            );
            assert_eq!(exit, 0, "{count} keys: {answer}");
            assert_eq!(answer["data"]["operations"], count);
            let edits = &answer["data"]["changed"];
            assert_eq!(&*first.get_or_insert_with(|| edits.clone()), edits);
        }
    }
}

/// Three towers and three parts in a folder of their own.
fn film() -> (TempDir, String) {
    let folder = TempDir::new().unwrap();
    let scene = include_str!("data/parts.scene.json");
    std::fs::write(folder.path().join("time.json"), r#"{"rate": [24, 1], "end": 96000, "strikes": {}}"#).unwrap();
    std::fs::write(folder.path().join("scene.json"), scene).unwrap();
    (folder, scene.to_owned())
}

#[test]
fn the_answer_names_what_was_solved_and_mistakes_have_their_line() {
    let (folder, scene) = film();
    let (code, answer) = rendom(folder.path(), &DRY);
    assert_eq!(code, 0, "{answer}");
    assert_eq!(answer["data"]["solved"], json!({"objects": 7, "parts": 3, "repeats": 0, "tables": 0}));

    let line = |what: &str| scene.lines().position(|line| line.contains(what)).unwrap() + 1;
    for (old, new, code, at) in [
        (r#""left_of": "main""#, r#""left_of": "main", "right_of": "east""#, "place.twice", line("\"west\"")),
        (r#""left_of": "main""#, r#""left_of": "mian""#, "scene.unknown_name", line("\"west\"")),
        (r#""left_of": "main", "gap": 3"#, r#""left_of": "main", "gap": -4"#, "place.overlap", line("\"main\"")),
        ("[8, 8, 25], \"on\": \"ground\", \"left_of\"", "[8, 8, 250], \"on\": \"ground\", \"left_of\"", "size.outside_class", line("\"west\"")),
        ("\"with\": {\"roof\": 12}", "\"with\": {\"roof\": 13}", "knob.outside", line("\"main\"")),
        ("\"height\": 40", "\"height\": 4000", "camera.no_answer", 1),
    ] {
        let changed = scene.replace(old, new);
        assert_ne!(changed, scene, "{old}");
        std::fs::write(folder.path().join("scene.json"), changed).unwrap();
        let (exit, answer) = rendom(folder.path(), &DRY);
        let error = &answer["error"];
        assert_eq!((exit != 0, &error["code"]), (true, &json!(code)), "{answer}");
        assert_eq!(error["file"], "scene.json", "{answer}");
        if at > 1 {
            assert_eq!(error["line"], at, "{answer}");
        }
    }
}

#[test]
fn made_tables_are_read_and_old_ones_refused_by_every_command() {
    let folder = TempDir::new().unwrap();
    let path = folder.path();
    std::fs::write(path.join("time.json"), r#"{"rate": [24, 1], "end": 96000, "strikes": {}}"#).unwrap();
    let script = "def table(size, seed):\n    return {'id': ('u32', [1]), 'rest_place': ('vec3', [(0, 0, 0)]), 'full_size': ('vec3', [size])}\n";
    std::fs::write(path.join("stones.py"), script).unwrap();
    let scene = json!({
        "schema": "rendom.scene/1", "name": "a", "frame": [9, 16], "seed": 1,
        "objects": [
            {"name": "ground", "class": "stage", "size": [90, 90, 1], "at": [0, 0, -0.5]},
            {"name": "wall", "class": "wall", "size": [4, 1, 2], "on": "ground",
             "repeat": {"count": 3, "along": "x", "gap": 1},
             "build": {"kind": "pieces", "table": {"made_by": {"script": "stones.py"}}}}],
        "shots": [{"name": "s", "from": 0, "to": 1, "camera": {"pos": [0, -30, 5], "target": [0, 0, 1], "vfov": 30}}]
    });
    let store = SceneStore::create(path.join("scene.json"), scene, &NoopHook).unwrap();
    let show = ["table", "show", "--scene", "scene.json", "--object", "wall/2"];
    let refused = |words: &[&str], code: &str| {
        let (exit, answer) = rendom(path, words);
        assert_eq!((exit, &answer["error"]["code"]), (6, &json!(code)), "{answer}");
        answer["error"].clone()
    };
    let error = refused(&DRY, "table.stale");
    assert_eq!((&error["file"], error["line"].is_u64()), (&json!("scene.json"), true));
    refused(&show, "table.stale");
    // The command it names works as it stands.
    let next: Vec<&str> = error["next"].as_str().unwrap().split(' ').skip(1).collect();
    assert_eq!(rendom(path, &next).0, 0);

    let (code, answer) = rendom(path, &DRY);
    assert_eq!(code, 0, "{answer}");
    assert_eq!(answer["data"]["solved"], json!({"objects": 4, "parts": 0, "repeats": 1, "tables": 3}));
    let (code, answer) = rendom(path, &show);
    assert_eq!((code, &answer["data"]["maker"]["script"]), (0, &json!("stones.py")), "{answer}");

    // Rows of one copy, or of a table that a script makes, are not changed by hand.
    let set = |object| ["table", "set", "--scene", "scene.json", "--object", object, "--all", "--set", "rest_place.z+=1"];
    refused(&set("wall/2"), "part.member");
    let options = MutateOptions::default();
    store.rm("wall", &options, &NoopHook).unwrap();
    let single = json!({"name": "one", "class": "wall", "size": [4, 1, 2], "on": "ground",
        "build": {"kind": "pieces", "table": {"made_by": {"script": "stones.py", "with": {"seed": 1}}}}});
    store.add(single, &options, &NoopHook).unwrap();
    assert_eq!(rendom(path, &["table", "make", "--scene", "scene.json"]).0, 0);
    refused(&set("one"), "table.made");
}

/// `clock.json` is the time of a scene; `time.json` only where there is none.
#[test]
fn the_clock_beside_the_scene_is_taken_and_the_answer_says_so() {
    let (folder, scene) = film();
    let write = |name: &str, text: &str| std::fs::write(folder.path().join(name), text).unwrap();
    // The end of the shot hangs on a strike that only the clock has.
    write("scene.json", &scene.replace("\"to\": 2", "\"to\": \"tower.done\""));
    let (code, answer) = rendom(folder.path(), &DRY);
    assert_eq!((code, &answer["error"]["code"]), (3, &json!("clock.unknown_strike")), "{answer}");

    write("clock.json", r#"{"schema": "rendom.clock/1", "fps": [24, 1], "end": 72000, "lines": [], "strikes": {"tower.done": {"at": 72000}}}"#);
    let (code, answer) = rendom(folder.path(), &DRY);
    assert_eq!((code, &answer["data"]["range"]), (0, &json!([0, 36])), "{answer}");
    let note = answer["data"]["time_note"].as_str().unwrap();
    assert!(note.contains("clock.json was taken") && note.contains("time.json was not read"), "{note}");

    std::fs::remove_file(folder.path().join("time.json")).unwrap();
    let (code, answer) = rendom(folder.path(), &DRY);
    assert_eq!((code, &answer["data"]["time"]), (0, &json!("clock.json")), "{answer}");
    assert!(!answer["data"]["time_note"].as_str().unwrap().contains("time.json"), "{answer}");

    // One that is named goes before both.
    write("other.json", r#"{"rate": [24, 1], "end": 48000, "strikes": {"tower.done": 48000}}"#);
    let named: Vec<&str> = DRY.iter().copied().chain(["--time", "other.json"]).collect();
    let (code, answer) = rendom(folder.path(), &named);
    assert_eq!((code, &answer["data"]["range"]), (0, &json!([0, 24])), "{answer}");
}
