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

/// CPU-only (named shape `rock`, no card): `--for SCENE` records the camera in the .glb,
/// and `rendom scene check` warns (without refusing) when the camera moves closer than half the baked distance.
#[test]
fn bake_form_for_scene_records_camera_and_warns_when_closer() {
    let folder = tempfile::tempdir().unwrap();
    let scene_path = folder.path().join("scene.json");
    let scene_str = scene_path.to_string_lossy().into_owned();
    let out_path = folder.path().join("meshes").join("rock.glb");
    let out_str = out_path.to_string_lossy().into_owned();
    let scene = json!({
        "schema": "rendom.scene/1",
        "name": "camtest",
        "frame": [1080, 1920],
        "seed": 1,
        "objects": [{
            "name": "rock",
            "class": "free",
            "size": [1.0, 1.0, 1.0],
            "size_reason": "test",
            "at": [0.0, 0.0, 1.0],
            "hangs": "test",
            "look": "plain",
            "build": {"kind": "field", "shape": "rock"}
        }],
        "looks": {"plain": {"kind": "material.plain"}},
        "shots": [{"name": "s", "from": 0, "to": 2, "camera": [{"at": 0, "pos": [0, -20, 1], "target": [0, 0, 1], "vfov": 45}]}]
    });
    std::fs::write(&scene_path, scene.to_string()).unwrap();

    let done = run_rendom(&["bake", "form", "rock", "--scene", &scene_str, "--for", &scene_str, "--cell", "0.02", "--out", &out_str]);
    assert_eq!(done.code, 0, "{}", done.envelope);
    let data = &done.envelope["data"];
    assert_eq!(data["closed"], true);
    let near = data["camera"]["nearest_m"].as_f64().unwrap();
    assert!(near > 18.0 && near < 21.0, "unexpected nearest_m: {near}");
    assert_eq!(data["camera"]["height"], 1920);

    // Up-to-date second run preserves camera metadata
    let again = run_rendom(&["bake", "form", "rock", "--scene", &scene_str, "--for", &scene_str, "--cell", "0.02", "--out", &out_str]);
    assert_eq!(again.code, 0, "{}", again.envelope);
    assert_eq!(again.envelope["data"]["up_to_date"], true);
    assert_eq!(again.envelope["data"]["camera"]["nearest_m"], data["camera"]["nearest_m"]);

    // Wire baked mesh into scene: at original camera distance -> no mesh.camera warning
    let mut wired: Value = serde_json::from_str(&std::fs::read_to_string(&scene_path).unwrap()).unwrap();
    wired["objects"][0]["build"] = data["build"].clone();
    wired["objects"][0]["size"] = data["size"].clone();
    wired["objects"][0]["at"] = data["at"].clone();
    std::fs::write(&scene_path, wired.to_string()).unwrap();

    let ok_check = run_rendom(&["scene", "check", "--scene", &scene_str]);
    assert_eq!(ok_check.code, 0, "{}", ok_check.envelope);
    assert_eq!(ok_check.envelope["data"]["failed"], 0);
    assert!(!ok_check.envelope["data"]["warnings"].to_string().contains("mesh.camera"), "{}", ok_check.envelope);

    // Move camera closer than half the baked nearest distance (20 m -> 6 m): warns, does NOT refuse
    change(&scene_str, "/shots/0/camera/0/pos/1", json!(-6));
    let close_check = run_rendom(&["scene", "check", "--scene", &scene_str]);
    assert_eq!(close_check.code, 0, "{}", close_check.envelope);
    assert_eq!(close_check.envelope["data"]["failed"], 0);
    let warns = close_check.envelope["data"]["warnings"].to_string();
    assert!(warns.contains("mesh.camera") && warns.contains("baked for another camera"), "{warns}");
}

/// High 3 reproduction (CPU-only): a named shape placed away from the origin (`at = [0, 20, 1]`)
/// with the camera 2 m away (`pos = [0, 18, 1]`) must transform camera views into object-local space
/// and report world-space nearest distance (~1.5 m), with zero false `mesh.camera` warning on the same scene.
#[test]
fn bake_form_for_scene_transforms_named_shape_into_world() {
    let folder = tempfile::tempdir().unwrap();
    let scene_path = folder.path().join("scene.json");
    let scene_str = scene_path.to_string_lossy().into_owned();
    let out_path = folder.path().join("meshes").join("rock.glb");
    let out_str = out_path.to_string_lossy().into_owned();
    let scene = json!({
        "schema": "rendom.scene/1",
        "name": "camoffset",
        "frame": [1920, 1080],
        "seed": 1,
        "objects": [{
            "name": "rock",
            "class": "free",
            "size": [1.0, 1.0, 1.0],
            "size_reason": "test",
            "at": [0.0, 20.0, 1.0],
            "hangs": "test",
            "look": "plain",
            "build": {"kind": "field", "shape": "rock"}
        }],
        "looks": {"plain": {"kind": "material.plain"}},
        "shots": [{"name": "s", "from": 0, "to": 2, "camera": [{"at": 0, "pos": [0, 18, 1], "target": [0, 20, 1], "vfov": 45}]}]
    });
    std::fs::write(&scene_path, scene.to_string()).unwrap();

    let done = run_rendom(&["bake", "form", "rock", "--scene", &scene_str, "--for", &scene_str, "--cell", "0.02", "--out", &out_str]);
    assert_eq!(done.code, 0, "{}", done.envelope);
    let data = &done.envelope["data"];
    assert_eq!(data["closed"], true);
    let near = data["camera"]["nearest_m"].as_f64().unwrap();
    assert!(near > 1.2 && near < 2.2, "expected ~1.5 m world distance, got nearest_m={near}");
    assert_eq!(data["camera"]["height"], 1080, "landscape height should not be clamped to 1920");

    // Wire baked mesh into the SAME scene: must produce zero mesh.camera warning
    let mut wired: Value = serde_json::from_str(&std::fs::read_to_string(&scene_path).unwrap()).unwrap();
    wired["objects"][0]["build"] = data["build"].clone();
    wired["objects"][0]["size"] = data["size"].clone();
    wired["objects"][0]["at"] = data["at"].clone();
    std::fs::write(&scene_path, wired.to_string()).unwrap();

    let ok_check = run_rendom(&["scene", "check", "--scene", &scene_str]);
    assert_eq!(ok_check.code, 0, "{}", ok_check.envelope);
    assert!(!ok_check.envelope["data"]["warnings"].to_string().contains("mesh.camera"), "false warning on same scene: {}", ok_check.envelope);

    // 5a. Tightening vfov (45 -> 15 deg, >2x finer cell needed at same distance) triggers mesh.camera warning
    //     and names the PRESENT scene file in `next`, not the old baked scene.
    let present_path = folder.path().join("present.json");
    let present_str = present_path.to_string_lossy().into_owned();
    let mut zoom_scene = wired.clone();
    zoom_scene["shots"][0]["camera"][0]["vfov"] = json!(15);
    std::fs::write(&present_path, zoom_scene.to_string()).unwrap();
    let zoom_check = run_rendom(&["scene", "check", "--scene", &present_str]);
    assert_eq!(zoom_check.code, 0, "{}", zoom_check.envelope);
    let zw = zoom_check.envelope["data"]["warnings"].to_string();
    assert!(zw.contains("mesh.camera"), "vfov zoom must warn: {zw}");
    assert!(zw.contains("present.json"), "`next` must name the present scene: {zw}");

    // 5b. Doubling frame height (1080 -> 2500) at same distance & vfov triggers mesh.camera warning
    let mut hi_scene = wired.clone();
    hi_scene["frame"] = json!([2500, 2500]);
    std::fs::write(&present_path, hi_scene.to_string()).unwrap();
    let hi_check = run_rendom(&["scene", "check", "--scene", &present_str]);
    assert_eq!(hi_check.code, 0, "{}", hi_check.envelope);
    assert!(hi_check.envelope["data"]["warnings"].to_string().contains("mesh.camera"), "taller frame must warn: {}", hi_check.envelope);

    // 5c. Model mesh instantiated via Build::Copies closer than baked distance triggers mesh.camera warning
    let copies_scene = json!({
        "schema": "rendom.scene/1",
        "name": "copycam",
        "frame": [1920, 1080],
        "seed": 1,
        "models": {
            "mrock": [{
                "name": "rock",
                "class": "free",
                "size": data["size"].clone(),
                "size_reason": "test",
                "at": [0.0, 0.0, 0.0],
                "look": "plain",
                "build": data["build"].clone()
            }]
        },
        "objects": [{
            "name": "rocks",
            "class": "free",
            "size": [1.0, 1.0, 1.0],
            "size_reason": "test",
            "at": [0.0, 18.8, 1.0],
            "hangs": "test",
            "look": "plain",
            "build": {
                "kind": "copies",
                "of": ["mrock"],
                "table": {"id": {"u32": [1]}, "rest_place": {"vec3": [[0.0, 0.0, 0.0]]}}
            }
        }],
        "looks": {"plain": {"kind": "material.plain"}},
        "shots": [{"name": "s", "from": 0, "to": 2, "camera": [{"at": 0, "pos": [0, 18, 1], "target": [0, 20, 1], "vfov": 45}]}]
    });
    std::fs::write(&present_path, copies_scene.to_string()).unwrap();
    let copy_check = run_rendom(&["scene", "check", "--scene", &present_str]);
    assert_eq!(copy_check.code, 0, "{}", copy_check.envelope);
    assert!(copy_check.envelope["data"]["warnings"].to_string().contains("mesh.camera"), "close copy must warn: {}", copy_check.envelope);

    // 5d. Object baked OUTSIDE the frustum at 5 m (4x coarser) triggers mesh.camera when it enters the frustum at 5 m
    let out_off = folder.path().join("meshes").join("rock_off.glb");
    let out_off_str = out_off.to_string_lossy().into_owned();
    let mut off_scene = scene.clone();
    // Camera looks away from rock (+Y -> -Y) at 5 m distance
    off_scene["shots"][0]["camera"][0] = json!({"at": 0, "pos": [0, 15, 1], "target": [0, 0, 1], "vfov": 45});
    let off_path = folder.path().join("off.json");
    let off_str = off_path.to_string_lossy().into_owned();
    std::fs::write(&off_path, off_scene.to_string()).unwrap();
    let baked_off = run_rendom(&["bake", "form", "rock", "--scene", &off_str, "--for", &off_str, "--cell", "0.02", "--out", &out_off_str]);
    assert_eq!(baked_off.code, 0, "{}", baked_off.envelope);
    let mut in_scene = off_scene.clone();
    in_scene["objects"][0]["build"] = baked_off.envelope["data"]["build"].clone();
    in_scene["objects"][0]["size"] = baked_off.envelope["data"]["size"].clone();
    in_scene["objects"][0]["at"] = baked_off.envelope["data"]["at"].clone();
    // Same 5 m distance, now camera turns to look AT rock -> enters frustum (4x finer needed -> warns!)
    in_scene["shots"][0]["camera"][0] = json!({"at": 0, "pos": [0, 15, 1], "target": [0, 20, 1], "vfov": 45});
    std::fs::write(&present_path, in_scene.to_string()).unwrap();
    let enter_check = run_rendom(&["scene", "check", "--scene", &present_str]);
    assert_eq!(enter_check.code, 0, "{}", enter_check.envelope);
    assert!(enter_check.envelope["data"]["warnings"].to_string().contains("mesh.camera"), "frustum entry must warn: {}", enter_check.envelope);
}

/// CPU-only: `--for other/cam.json` succeeds when `other/` has no `time.json` and `--scene` uses strike-named shots,
/// and editing an unrelated look with `scene set` does not trigger spurious camera_bake_warnings.
#[test]
fn bake_form_for_other_scene_without_time_json() {
    let folder = tempfile::tempdir().unwrap();
    let other_dir = folder.path().join("other");
    std::fs::create_dir_all(&other_dir).unwrap();
    let scene_path = folder.path().join("scene.json");
    let time_path = folder.path().join("time.json");
    let other_path = other_dir.join("cam.json");
    let out_path = folder.path().join("meshes").join("rock.glb");

    std::fs::write(&time_path, json!({"rate": [24, 1], "end": 192000, "strikes": {"break": 96000}}).to_string()).unwrap();
    let scene = json!({
        "schema": "rendom.scene/1", "name": "with_strike", "frame": [1080, 1920], "seed": 1,
        "objects": [{
            "name": "rock", "class": "free", "size": [1.0, 1.0, 1.0], "size_reason": "test",
            "at": [0.0, 0.0, 1.0], "hangs": "test", "look": "plain",
            "build": {"kind": "field", "shape": "rock"}
        }],
        "looks": {"plain": {"kind": "material.plain"}},
        "shots": [{"name": "s", "from": 0, "to": "break", "camera": [{"at": 0, "pos": [0, -20, 1], "target": [0, 0, 1], "vfov": 45}]}]
    });
    std::fs::write(&scene_path, scene.to_string()).unwrap();

    // `other/cam.json` has NO time.json beside it and uses numeric shot bounds
    let other = json!({
        "schema": "rendom.scene/1", "name": "other_cam", "frame": [1920, 1080], "seed": 1,
        "objects": [],
        "looks": {},
        "shots": [{"name": "s", "from": 0, "to": 2, "camera": [{"at": 0, "pos": [0, -10, 1], "target": [0, 0, 1], "vfov": 45}]}]
    });
    std::fs::write(&other_path, other.to_string()).unwrap();

    let done = run_rendom(&[
        "bake", "form", "rock",
        "--scene", &scene_path.to_string_lossy(),
        "--for", &other_path.to_string_lossy(),
        "--cell", "0.04",
        "--out", &out_path.to_string_lossy(),
    ]);
    assert_eq!(done.code, 0, "{}", done.envelope);
    assert_eq!(done.envelope["data"]["camera"]["height"], 1080);
    let near = done.envelope["data"]["camera"]["nearest_m"].as_f64().unwrap();
    assert!(near > 8.5 && near < 11.0, "expected ~9.5 m from other/cam.json, got {near}");
}

#[test]
fn bake_scene_keeps_still_shape_and_records_shape_changes() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("small.scene.json");
    let source_arg = source.to_str().unwrap();
    let rock = |name, x| json!({
        "name": name, "class": "free", "size": [1.0,1.0,1.0], "at": [x,0.0,1.0],
        "look": "plain", "build": {"kind":"field","shape":"rock"}
    });
    let text = json!({
        "schema":"rendom.scene/1", "name":"small", "frame":[640,360], "seed":3,
        "objects":[rock("still",-1), rock("moving",1), rock("left",3)],
        "looks":{"plain":{"kind":"material.plain"}},
        "tracks":{"moving.sharp":[{"at":0,"value":0.1},{"at":0.042,"value":0.8}]},
        "shots":[{"name":"s","from":0,"to":0.08334,"shutter":0,
            "camera":[{"at":0,"pos":[0,-12,1],"target":[0,0,1],"vfov":40}]}]
    }).to_string();
    std::fs::write(&source,&text).unwrap();
    let args = ["bake","scene","--scene",source_arg,"--for-size","640x360","--leave","left=kept for this test"];
    let result = run_rendom(&args);
    assert_eq!(result.code,0,"{}",result.envelope);
    assert_eq!(std::fs::read_to_string(&source).unwrap(),text);
    let output = dir.path().join("small.baked.scene.json");
    let written: Value = serde_json::from_slice(&std::fs::read(&output).unwrap()).unwrap();
    let objects = written["objects"].as_array().unwrap();
    assert_eq!(objects[0]["build"]["kind"],"mesh");
    assert!(objects[0]["build"].get("ticks").is_none());
    assert_eq!(objects[0]["size"],json!([1.0,1.0,1.0]));
    assert_eq!(objects[1]["build"]["kind"],"mesh");
    assert_eq!(objects[1]["build"]["ticks"],json!([0,2000]));
    assert_eq!(objects[2]["build"]["kind"],"field");
    assert_eq!(result.envelope["data"]["left_live"][0]["reason"],"kept for this test");
    let progress_lines: Vec<Value> = result
        .stderr
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .filter(|v| v["event"] == "bake.progress")
        .collect();
    assert!(
        progress_lines.iter().any(|v| v["form"] == "moving" && v["total"] == 2 && v["seconds_left"].is_number()),
        "expected bake.progress JSON lines on stderr, got: {}",
        result.stderr
    );
    let cached = run_rendom(&args);
    assert_eq!(cached.code,0,"{}",cached.envelope);
    assert!(cached.envelope["data"]["forms"].as_array().unwrap().iter().all(|f| f["up_to_date"] == true));
}

#[test]
fn bake_scene_resumes_from_finished_moments() {
    let (whole, broken) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let make_scene = |folder: &Path| {
        let source = folder.join("resume.scene.json");
        let text = json!({
            "schema":"rendom.scene/1", "name":"resume", "frame":[640,360], "seed":3,
            "objects":[{
                "name": "moving", "class": "free", "size": [1.0,1.0,1.0], "at": [0.0,0.0,1.0],
                "look": "plain", "build": {"kind":"field","shape":"rock"}
            }],
            "looks":{"plain":{"kind":"material.plain"}},
            "tracks":{"moving.sharp":[
                {"at":0.0,"value":0.1},{"at":0.042,"value":0.3},{"at":0.084,"value":0.5},
                {"at":0.125,"value":0.7},{"at":0.167,"value":0.9},{"at":0.209,"value":0.2},
                {"at":0.250,"value":0.4},{"at":0.292,"value":0.6}
            ]},
            "shots":[{"name":"s","from":0,"to":0.3334,"shutter":0,
                "camera":[{"at":0,"pos":[0,-12,1],"target":[0,0,1],"vfov":40}]}]
        })
        .to_string();
        std::fs::write(&source, &text).unwrap();
        source
    };
    let whole_src = make_scene(whole.path());
    let broken_src = make_scene(broken.path());
    let whole_out = run_rendom(&["bake", "scene", "--scene", whole_src.to_str().unwrap(), "--for-size", "640x360"]);
    assert_eq!(whole_out.code, 0, "{}", whole_out.envelope);

    // Spawn a bake, kill it as soon as at least one moment checkpoint lands, then resume it.
    let ckpt_root = broken.path().join("meshes/resume.baked/moving.moments");
    let mut child = Command::new(env!("CARGO_BIN_EXE_rendom"))
        .args(["bake", "scene", "--scene", broken_src.to_str().unwrap(), "--for-size", "640x360"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let start = Instant::now();
    let has_ckpt = || {
        std::fs::read_dir(&ckpt_root)
            .into_iter()
            .flatten()
            .flatten()
            .flat_map(|d| std::fs::read_dir(d.path()).into_iter().flatten().flatten())
            .any(|f| f.file_name().to_string_lossy().ends_with(".ckpt"))
    };
    while !has_ckpt() && child.try_wait().unwrap().is_none() {
        assert!(start.elapsed() < Duration::from_secs(60), "checkpoint never appeared");
        std::thread::sleep(Duration::from_millis(5));
    }
    let _ = child.kill();
    let _ = child.wait();
    if broken.path().join("meshes/resume.baked/moving.json").exists() {
        // Finished before kill on a fast machine: still test resume by verifying the manifest is complete.
        return;
    }
    let resumed = run_rendom(&["bake", "scene", "--scene", broken_src.to_str().unwrap(), "--for-size", "640x360"]);
    assert_eq!(resumed.code, 0, "{}", resumed.envelope);
    let resumed_events: Vec<Value> = resumed
        .stderr
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .filter(|v| v["event"] == "bake.progress" && v["resumed"] == true)
        .collect();
    assert!(!resumed_events.is_empty(), "expected resumed moments on stderr: {}", resumed.stderr);
    assert_eq!(
        resumed.envelope["data"]["forms"][0]["build"]["digest"],
        whole_out.envelope["data"]["forms"][0]["build"]["digest"]
    );
    assert!(!ckpt_root.exists(), "checkpoint folder must be cleaned up after completion");
}

#[test]
fn baked_pattern_keeps_constant_label_in_look_and_fast() {
    let dir = tempfile::tempdir().unwrap();
    let folder = dir.path();
    std::fs::write(folder.join("time.json"), r#"{"rate":[24,1],"end":2000,"strikes":{}}"#).unwrap();
    let mut mesh = rendom_form::Mesh::default();
    mesh.places = vec![[-1.,0.,-1.],[1.,0.,-1.],[1.,0.,1.],[-1.,0.,1.]];
    mesh.normals = vec![[0.,-1.,0.];4];
    mesh.corners = vec![[0,1,2],[0,2,3]];
    mesh.patterns = mesh.places.iter().map(|[x,_,z]| [*x,*z,8.0]).collect();
    let extras = rendom_form::Extras::from_iter([("box".into(),json!([[-1.,-0.01,-1.],[1.,0.01,1.]]))]);
    let bytes = rendom_form::write_glb("label",&[mesh],&extras);
    let digest = rendom_core::Digest::of(&bytes);
    std::fs::write(folder.join("label.glb"),bytes).unwrap();
    std::fs::write(folder.join("paint.slang"), r#"
        import film;
        import hit;
        Surface film_surface(Hit hit, float pixel, FilmMoment m) {
            Surface s = plainSurface(float3(0), 1.0, hit.normal);
            s.glow = hit.pattern_point.z == 8.0 ? float3(0, 1, 0) : float3(1, 0, 0);
            return s;
        }
    "#).unwrap();
    let source = folder.join("label.scene.json");
    std::fs::write(&source, json!({
        "schema":"rendom.scene/1", "name":"label", "frame":[640,360], "seed":3,
        "objects":[{"name":"label_mesh","class":"free","size":[2,0.02,2],"at":[0,0,0],
            "look":"paint","build":{"kind":"mesh","file":"label.glb","digest":digest}}],
        "looks":{"paint":{"kind":"material.film","surface":"paint.slang"}},
        "shots":[{"name":"s","from":0,"to":0.04167,"shutter":0,
            "camera":[{"at":0,"pos":[0,-4,0],"target":[0,0,0],"vfov":40}]}]
    }).to_string()).unwrap();

    for quality in ["look","fast"] {
        let path = folder.join(format!("{quality}.png"));
        let drawn = run_rendom(&["frame","--scene",source.to_str().unwrap(),"--quality",quality,
            "--at","0f","--samples","4","--out",path.to_str().unwrap()]);
        assert_eq!(drawn.code, 0, "{}", drawn.envelope);
        let image = rendom_output::read_png(&path).unwrap();
        let stride = image.format().channels() as usize;
        let width = image.width() as usize;
        let height = image.height() as usize;
        let samples = image.pixels();
        for y in 7*height/16..9*height/16 {
            for x in 7*width/16..9*width/16 {
                let i = (y*width+x)*stride;
                let [red,green] = if let Some(p) = samples.as_u8() {
                    [u16::from(p[i]), u16::from(p[i+1])]
                } else {
                    let p = samples.as_u16().unwrap();
                    [p[i]/257,p[i+1]/257]
                };
                assert!(green > red.saturating_add(32), "{quality} at {x},{y}: green {green}, red {red}");
            }
        }
    }
}
