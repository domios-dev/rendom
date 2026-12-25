//! `rendom bake`: once and never twice, killed and gone on with, refused when it does not belong to the scene.

use crate::run_rendom;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Stones over a flat ground without a distance field, so no card is needed to bake them.
fn film(folder: &Path, count: usize) -> String {
    let place = |i: usize| [(i % 6) as f32 * 0.5, (i / 6 % 6) as f32 * 0.5, 0.5 * (i / 36) as f32];
    let scene = json!({"schema": "rendom.scene/1", "name": "t", "frame": [9, 16], "seed": 3,
        "objects": [
            {"name": "ground", "class": "ground", "size": [40, 40, 0.2], "at": [0, 0, -0.1], "look": "stone", "build": {"kind": "plane"}},
            {"name": "stones", "class": "wall", "size": [3, 3, 3], "at": [0, 0, 1], "look": "stone", "build": {"kind": "pieces",
                "table": {"id": {"u32": (1..=count).collect::<Vec<_>>()},
                    "rest_place": {"vec3": (0..count).map(place).collect::<Vec<_>>()},
                    "full_size": {"vec3": vec![[0.44, 0.4, 0.3]; count]}},
                "operators": [{"name": "crash", "operator": "simulate", "set": {"at": "break", "burst": 2, "seconds": 3}}]}}],
        "looks": {"stone": {"kind": "material.slate"}, "sun": {"kind": "light.key", "values": {"strength": 1}}},
        "shots": [{"name": "s", "from": 0, "to": 5, "camera": [{"at": 0, "pos": [0, -9, 2], "target": [0, 0, 1], "vfov": 40}]}]});
    std::fs::write(folder.join("time.json"), r#"{"rate": [24, 1], "end": 240000, "strikes": {"break": 24000}}"#).unwrap();
    let path = folder.join("scene.json");
    std::fs::write(&path, scene.to_string()).unwrap();
    path.to_string_lossy().into_owned()
}

fn change(scene: &str, place: &str, value: Value) {
    let mut now: Value = serde_json::from_str(&std::fs::read_to_string(scene).unwrap()).unwrap();
    *now.pointer_mut(place).unwrap() = value;
    std::fs::write(scene, now.to_string()).unwrap();
}

fn files(home: &Path) -> BTreeMap<String, Vec<u8>> {
    let all = std::fs::read_dir(home).unwrap().map(|file| file.unwrap());
    all.map(|file| (file.file_name().into_string().unwrap(), std::fs::read(file.path()).unwrap())).collect()
}

fn bake(scene: &str, more: &[&str]) -> Value {
    let done = run_rendom(&[&["bake", "--scene", scene], more].concat());
    assert_eq!(done.code, 0, "{}", done.envelope);
    done.envelope["data"].clone()
}

#[test]
fn a_bake_says_what_it_costs_is_done_once_and_outlives_camera_light_and_look() {
    let folder = tempfile::tempdir().unwrap();
    let scene = film(folder.path(), 200);
    let said = bake(&scene, &["--dry-run"]);
    let one = &said["simulations"][0];
    assert_eq!((&one["pieces"], &one["seconds"], &one["up_to_date"]), (&json!(200), &json!(3.0), &json!(false)));
    assert!(one["work_seconds"].as_f64().unwrap() > 0.0 && one["bytes"].as_u64().unwrap() > 500_000);
    assert!(!folder.path().join("baked").exists(), "a dry run writes nothing");

    let first = bake(&scene, &[]);
    assert_eq!((&first["nothing_to_do"], &first["simulations"][0]["lost"]), (&json!(false), &json!(0)));
    let made = files(&folder.path().join("baked/crash"));
    change(&scene, "/shots/0/camera/0/pos/0", json!(4));
    change(&scene, "/looks/sun/values/strength", json!(2));
    change(&scene, "/looks/stone/kind", json!("material.honey"));
    let again = bake(&scene, &[]);
    assert_eq!(again["nothing_to_do"], true);
    assert_eq!(again["simulations"][0]["calculated"], 0);
    assert!(again["note"].as_str().unwrap().contains("nothing was calculated"));
    assert!(files(&folder.path().join("baked/crash")) == made);

    // cut short it says how many still move, and how to give it longer
    change(&scene, "/objects/1/build/operators/0/set/seconds", json!(0.5));
    let short = run_rendom(&["bake", "--scene", &scene]);
    let one = &short.envelope["data"]["simulations"][0];
    assert!(one["rests"] == false && one["moving"].as_u64().unwrap() > 100, "{one}");
    assert!(one["note"].as_str().unwrap().contains("still move after 0.5 s"), "{one}");
    assert!(short.envelope["next"].to_string().contains("stones.crash.seconds 1"), "{}", short.envelope["next"]);
    change(&scene, "/objects/1/build/operators/0/set/seconds", json!(3));

    change(&scene, "/objects/1/build/operators/0/set/burst", json!(3));
    assert_eq!(bake(&scene, &["--dry-run"])["nothing_to_do"], false);
}

#[test]
fn a_bake_killed_by_its_number_counts_for_nothing_and_goes_on_to_the_same_files() {
    let (whole, broken) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let whole_scene = film(whole.path(), 1500);
    bake(&whole_scene, &[]);
    let scene = film(broken.path(), 1500);
    let home = broken.path().join("baked/crash");
    let mut child = Command::new(env!("CARGO_BIN_EXE_rendom"))
        .args(["bake", "--scene", &scene])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    // once the first second is there it is in the middle of the second one
    let start = Instant::now();
    // only the names: the bake renames its files under our hands, so one that was listed may be gone when it is opened
    let begun = || {
        let names = std::fs::read_dir(&home).into_iter().flatten().flatten();
        names.into_iter().any(|file| file.file_name().to_string_lossy().ends_with(".state"))
    };
    while !begun() {
        assert!(start.elapsed() < Duration::from_secs(60), "the bake never began");
        std::thread::sleep(Duration::from_millis(2));
    }
    child.kill().unwrap();
    child.wait().unwrap();
    assert!(!home.join("bake.json").exists(), "it was over before it could be killed");
    let refused = run_rendom(&["render", "draft", "--dry-run", "--scene", &scene, "--out", "out/none"]);
    assert_eq!(refused.envelope["data"]["frames"]["up_to_date"]["count"].as_u64().unwrap_or(0), 0);

    let done = bake(&scene, &[]);
    assert!(done["simulations"][0]["kept"].as_u64().unwrap() >= 1, "{done}");
    let (a, mut b) = (files(&whole.path().join("baked/crash")), files(&home));
    b.retain(|name, _| !name.ends_with(".half"));
    assert!(a == b, "{:?} and {:?}", a.keys(), b.keys());
}

#[test]
fn motion_add_names_the_bake_and_what_stays_in_the_air() {
    let folder = tempfile::tempdir().unwrap();
    let scene = film(folder.path(), 100);
    let mut now: Value = serde_json::from_str(&std::fs::read_to_string(&scene).unwrap()).unwrap();
    now["objects"][1]["build"]["operators"] = json!([]);
    now["looks"]["lamp"] = json!({"kind": "light.small", "values": {"place": [0, 0, 2]}});
    let window = json!({"name": "window", "class": "block", "size": [0.5, 0.1, 0.5], "at": [0, -1.5, 2], "look": "stone"});
    now["objects"].as_array_mut().unwrap().push(window);
    std::fs::write(&scene, now.to_string()).unwrap();
    let done = run_rendom(&["scene", "motion", "add", "stones", "simulate", "at=break", "burst=2", "--scene", &scene, "--by", "anna"]);
    assert_eq!(done.code, 0, "{}", done.envelope);
    assert!(done.envelope["next"][0].as_str().unwrap().starts_with("rendom bake"), "{}", done.envelope["next"]);
    let notes = done.envelope["data"]["motion"]["notes"].to_string();
    assert!(notes.contains("window") && notes.contains("lamp"), "{notes}");
    // a window that falls with its wall is left behind no more
    let more = run_rendom(&["scene", "motion", "add", "window", "simulate", "at=break", "burst=2", "--scene", &scene, "--by", "anna"]);
    assert_eq!(more.code, 0, "{}", more.envelope);
    let one = bake(&scene, &["--dry-run"])["simulations"][0].clone();
    assert_eq!(one["objects"], json!(["stones", "window"]));
    assert_eq!(one["left_standing"]["objects"], json!([]));
}

/// Needs the card.
#[test]
fn a_frame_after_the_break_is_refused_without_its_bake_and_outdated_with_another() {
    let folder = tempfile::tempdir().unwrap();
    let scene = film(folder.path(), 100);
    let out = folder.path().join("out").to_string_lossy().into_owned();
    let render = |more: &[&str]| {
        run_rendom(&[&["render", "draft", "--scene", &scene, "--range", "20f..23f", "--out", &out], more].concat())
    };
    let missing = render(&[]);
    assert_eq!((missing.code, &missing.envelope["error"]["code"]), (6, &json!("cache.missing")), "{}", missing.envelope);
    assert!(missing.envelope["error"]["next"].as_str().unwrap().contains("rendom bake"));
    bake(&scene, &[]);
    let drawn = render(&[]);
    assert_eq!((drawn.code, &drawn.envelope["data"]["drawn_by_this_worker"]), (0, &json!(3)), "{}", drawn.envelope);
    assert_eq!(render(&[]).envelope["data"]["nothing_to_draw"], true);
    // another bake: its frames are out of date, and until it is made they are refused
    change(&scene, "/objects/1/build/operators/0/set/burst", json!(4));
    let old = render(&[]);
    assert_eq!(old.envelope["error"]["code"], "cache.outdated", "{}", old.envelope);
    let home = folder.path().join("baked/crash");
    bake(&scene, &[]);
    assert_eq!(render(&[]).envelope["data"]["drawn_by_this_worker"], 3);
    // a damaged one says so
    let name = files(&home).into_keys().find(|name| name.starts_with("stones.000")).unwrap();
    let mut bytes = std::fs::read(home.join(&name)).unwrap();
    bytes[70] ^= 1;
    std::fs::write(home.join(&name), bytes).unwrap();
    let damaged = render(&[]);
    assert_eq!(damaged.envelope["error"]["code"], "cache.damaged", "{}", damaged.envelope);
}

/// One line makes dust out of the hits. It belongs to its bake: the bake stays good, another one makes the dust old.
#[test]
fn dust_rises_from_the_hits_of_a_bake_and_grows_old_with_it() {
    let folder = tempfile::tempdir().unwrap();
    let scene = film(folder.path(), 200);
    let puffs = |more: &[&str]| run_rendom(&[&["table", "make", "smoke", "--builtin", "puffs", "--scene", &scene, "--by", "anna"], more].concat());
    let none = puffs(&[]);
    assert_eq!(none.envelope["error"]["code"], "cache.missing", "{}", none.envelope);

    // places are checked as soon as a table is made by the engine
    change(&scene, "/objects/1/at/2", json!(1.51));
    change(&scene, "/objects/0/class", json!("stage"));
    bake(&scene, &[]);
    let made = puffs(&[]);
    assert_eq!(made.code, 0, "{}", made.envelope);
    let hits = &made.envelope["data"]["hits"];
    let (all, some) = (hits["all"].as_u64().unwrap(), hits["raise_dust"].as_u64().unwrap());
    assert!(hits["simulation"] == "crash" && some > 20 && some < all && hits["from_strength"].as_f64().unwrap() > 0.0, "{hits}");
    let now = || -> Value { serde_json::from_str(&std::fs::read_to_string(&scene).unwrap()).unwrap() };
    let smoke = now()["objects"][2].clone();
    assert_eq!(smoke["build"]["operators"][0]["set"]["at"], "break");
    assert_eq!(bake(&scene, &[])["nothing_to_do"], true, "dust stands in nobody's way");

    // without the bake its table is still good, so that the bake can be made again
    let (home, away) = (folder.path().join("baked"), folder.path().join("away"));
    std::fs::rename(&home, &away).unwrap();
    assert_eq!(bake(&scene, &["--dry-run"])["nothing_to_do"], false);
    std::fs::rename(&away, &home).unwrap();

    // a fall at another moment, and dust that stays where it was
    change(&scene, "/objects/1/build/operators/0/set/at", json!("break+0.5"));
    let late = run_rendom(&["bake", "--scene", &scene, "--dry-run"]);
    assert_eq!(late.envelope["error"]["code"], "table.other_moment", "{}", late.envelope);
    change(&scene, "/objects/1/build/operators/0/set/at", json!("break"));

    change(&scene, "/objects/1/build/operators/0/set/burst", json!(6));
    bake(&scene, &[]);
    let old = run_rendom(&["bake", "--scene", &scene, "--dry-run"]);
    assert_eq!(old.envelope["error"]["code"], "table.stale", "{}", old.envelope);
    let again = puffs(&["with.count=5000"]);
    assert_eq!(again.code, 0, "{}", again.envelope);
    assert_eq!(bake(&scene, &["--dry-run"])["nothing_to_do"], true);
}
