//! Written scenes, with relations, parts, repeats and made tables, in the commands that read
//! scenes. No card: `render --dry-run` goes through the same loader as a real run.

use rendom_store::{MutateOptions, NoopHook, SceneStore};
use serde_json::{Value, json};
use std::path::Path;
use std::process::Command;
use tempfile::TempDir;

fn rendom(folder: &Path, words: &[&str]) -> (i32, Value) {
    let out = Command::new(env!("CARGO_BIN_EXE_rendom"))
        .args(words)
        .current_dir(folder)
        .output()
        .unwrap();
    let text = String::from_utf8(out.stdout).unwrap();
    let answer = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{e}: {text}"));
    (out.status.code().unwrap(), answer)
}

const DRY: [&str; 6] = [
    "render",
    "draft",
    "--scene",
    "scene.json",
    "--dry-run",
    "--json",
];

/// Three towers and three parts in a folder of their own.
fn film() -> (TempDir, String) {
    let folder = TempDir::new().unwrap();
    let scene = include_str!("data/parts.scene.json");
    std::fs::write(
        folder.path().join("time.json"),
        r#"{"rate": [24, 1], "end": 96000, "strikes": {}}"#,
    )
    .unwrap();
    std::fs::write(folder.path().join("scene.json"), scene).unwrap();
    (folder, scene.to_owned())
}

#[test]
fn the_answer_names_what_was_solved_and_mistakes_have_their_line() {
    let (folder, scene) = film();
    let (code, answer) = rendom(folder.path(), &DRY);
    assert_eq!(code, 0, "{answer}");
    assert_eq!(
        answer["data"]["solved"],
        json!({"objects": 7, "parts": 3, "repeats": 0, "tables": 0})
    );

    let line = |what: &str| scene.lines().position(|line| line.contains(what)).unwrap() + 1;
    for (old, new, code, at) in [
        (
            r#""left_of": "main""#,
            r#""left_of": "main", "right_of": "east""#,
            "place.twice",
            line("\"west\""),
        ),
        (
            r#""left_of": "main""#,
            r#""left_of": "mian""#,
            "scene.unknown_name",
            line("\"west\""),
        ),
        (
            r#""left_of": "main", "gap": 3"#,
            r#""left_of": "main", "gap": -4"#,
            "place.overlap",
            line("\"main\""),
        ),
        (
            "[8, 8, 25], \"on\": \"ground\", \"left_of\"",
            "[8, 8, 250], \"on\": \"ground\", \"left_of\"",
            "size.outside_class",
            line("\"west\""),
        ),
        (
            "\"with\": {\"roof\": 12}",
            "\"with\": {\"roof\": 13}",
            "knob.outside",
            line("\"main\""),
        ),
        ("\"height\": 40", "\"height\": 4000", "camera.no_answer", 1),
    ] {
        let changed = scene.replace(old, new);
        assert_ne!(changed, scene, "{old}");
        std::fs::write(folder.path().join("scene.json"), changed).unwrap();
        let (exit, answer) = rendom(folder.path(), &DRY);
        let error = &answer["error"];
        assert_eq!(
            (exit != 0, &error["code"]),
            (true, &json!(code)),
            "{answer}"
        );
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
    std::fs::write(
        path.join("time.json"),
        r#"{"rate": [24, 1], "end": 96000, "strikes": {}}"#,
    )
    .unwrap();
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
    let show = [
        "table",
        "show",
        "--scene",
        "scene.json",
        "--object",
        "wall/2",
    ];
    let refused = |words: &[&str], code: &str| {
        let (exit, answer) = rendom(path, words);
        assert_eq!(
            (exit, &answer["error"]["code"]),
            (6, &json!(code)),
            "{answer}"
        );
        answer["error"].clone()
    };
    let error = refused(&DRY, "table.stale");
    assert_eq!(
        (&error["file"], error["line"].is_u64()),
        (&json!("scene.json"), true)
    );
    refused(&show, "table.stale");
    // The command it names works as it stands.
    let next: Vec<&str> = error["next"].as_str().unwrap().split(' ').skip(1).collect();
    assert_eq!(rendom(path, &next).0, 0);

    let (code, answer) = rendom(path, &DRY);
    assert_eq!(code, 0, "{answer}");
    assert_eq!(
        answer["data"]["solved"],
        json!({"objects": 4, "parts": 0, "repeats": 1, "tables": 3})
    );
    let (code, answer) = rendom(path, &show);
    assert_eq!(
        (code, &answer["data"]["maker"]["script"]),
        (0, &json!("stones.py")),
        "{answer}"
    );

    // Rows of one copy, or of a table that a script makes, are not changed by hand.
    let set = |object| {
        [
            "table",
            "set",
            "--scene",
            "scene.json",
            "--object",
            object,
            "--all",
            "--set",
            "rest_place.z+=1",
        ]
    };
    refused(&set("wall/2"), "part.member");
    let options = MutateOptions::default();
    store.rm("wall", &options, &NoopHook).unwrap();
    let single = json!({"name": "one", "class": "wall", "size": [4, 1, 2], "on": "ground",
        "build": {"kind": "pieces", "table": {"made_by": {"script": "stones.py", "with": {"seed": 1}}}}});
    store.add(single, &options, &NoopHook).unwrap();
    assert_eq!(
        rendom(path, &["table", "make", "--scene", "scene.json"]).0,
        0
    );
    refused(&set("one"), "table.made");
}

/// `clock.json` is the time of a scene; `time.json` only where there is none.
#[test]
fn the_clock_beside_the_scene_is_taken_and_the_answer_says_so() {
    let (folder, scene) = film();
    let write = |name: &str, text: &str| std::fs::write(folder.path().join(name), text).unwrap();
    // The end of the shot hangs on a strike that only the clock has.
    write(
        "scene.json",
        &scene.replace("\"to\": 2", "\"to\": \"tower.done\""),
    );
    let (code, answer) = rendom(folder.path(), &DRY);
    assert_eq!(
        (code, &answer["error"]["code"]),
        (3, &json!("clock.unknown_strike")),
        "{answer}"
    );

    write(
        "clock.json",
        r#"{"schema": "rendom.clock/1", "fps": [24, 1], "end": 72000, "lines": [], "strikes": {"tower.done": {"at": 72000}}}"#,
    );
    let (code, answer) = rendom(folder.path(), &DRY);
    assert_eq!(
        (code, &answer["data"]["range"]),
        (0, &json!([0, 36])),
        "{answer}"
    );
    let note = answer["data"]["time_note"].as_str().unwrap();
    assert!(
        note.contains("clock.json was taken") && note.contains("time.json was not read"),
        "{note}"
    );

    std::fs::remove_file(folder.path().join("time.json")).unwrap();
    let (code, answer) = rendom(folder.path(), &DRY);
    assert_eq!(
        (code, &answer["data"]["time"]),
        (0, &json!("clock.json")),
        "{answer}"
    );
    assert!(
        !answer["data"]["time_note"]
            .as_str()
            .unwrap()
            .contains("time.json"),
        "{answer}"
    );

    // One that is named goes before both.
    write(
        "other.json",
        r#"{"rate": [24, 1], "end": 48000, "strikes": {"tower.done": 48000}}"#,
    );
    let named: Vec<&str> = DRY
        .iter()
        .copied()
        .chain(["--time", "other.json"])
        .collect();
    let (code, answer) = rendom(folder.path(), &named);
    assert_eq!(
        (code, &answer["data"]["range"]),
        (0, &json!([0, 24])),
        "{answer}"
    );
}
