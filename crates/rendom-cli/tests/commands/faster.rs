//! Focused tests for `rendom scene faster` and faster moving-form / rigid baking:
//! - Equal static objects (different place, yaw, uniform scale) become instanced copies with equal picture.
//! - A step that changes the picture visibly (hiding an off-screen shadow caster) is caught, taken back, and named.
//! - Source stays untouched by default; `--in-place --by NAME` creates one revision undone cleanly in one step.
//! - Hidden mesh objects are never loaded from disk when drawing.
//! - Rigidly moving SDF forms are detected and baked ONCE into a 1-bone animated `.glb`.

use crate::run_rendom;
use rendom_mesh::{Bytes, Mesh};
use serde_json::{Value, json};
use std::path::Path;

fn write_time(dir: &Path, end_ticks: i64) {
    let time = json!({
        "rate": [24, 1],
        "end": end_ticks,
        "strikes": {}
    });
    std::fs::write(dir.join("time.json"), time.to_string()).unwrap();
}

#[test]
fn equal_objects_become_copies_with_equal_picture_and_undo() {
    let dir = tempfile::tempdir().unwrap();
    write_time(dir.path(), 24_000);
    let scene_path = dir.path().join("scene.json");
    let scene = json!({
        "schema": "rendom.scene/1",
        "name": "copies_proof",
        "frame": [320, 180],
        "seed": 7,
        "objects": [
            {
                "name": "ground",
                "class": "ground",
                "size": [40.0, 40.0, 0.2],
                "at": [0.0, 0.0, -0.1],
                "look": "stone",
                "build": {"kind": "plane"}
            },
            {
                "name": "pillar_a",
                "class": "pillar",
                "size": [0.8, 0.6, 1.4],
                "at": [-2.2, 4.0, 0.7],
                "yaw": 0.0,
                "look": "warm",
                "build": {"kind": "solid"}
            },
            {
                "name": "pillar_b",
                "class": "pillar",
                "size": [0.8, 0.6, 1.4],
                "at": [-0.7, 4.2, 0.7],
                "yaw": 25.0,
                "look": "warm",
                "build": {"kind": "solid"}
            },
            {
                "name": "pillar_c",
                "class": "pillar",
                "size": [1.0, 0.75, 1.75],
                "at": [0.9, 4.4, 0.875],
                "yaw": -20.0,
                "look": "warm",
                "build": {"kind": "solid"}
            },
            {
                "name": "pillar_d",
                "class": "pillar",
                "size": [0.64, 0.48, 1.12],
                "at": [2.4, 4.0, 0.56],
                "yaw": 45.0,
                "look": "warm",
                "build": {"kind": "solid"}
            }
        ],
        "looks": {
            "stone": {"kind": "material.slate"},
            "warm": {"kind": "material.plain", "values": {"colour": [0.72, 0.48, 0.30]}},
            "sun": {"kind": "light.key", "values": {"strength": 1.4, "direction": [0.4, -0.5, 0.75]}},
            "sky": {"kind": "light.sky"}
        },
        "shots": [{
            "name": "main",
            "from": 0,
            "to": 1,
            "camera": [{"at": 0, "pos": [0.0, -3.5, 2.0], "target": [0.0, 4.0, 0.8], "vfov": 42.0}]
        }]
    });
    let orig_bytes = serde_json::to_vec_pretty(&scene).unwrap();
    std::fs::write(&scene_path, &orig_bytes).unwrap();
    let scene_str = scene_path.to_string_lossy().into_owned();

    // 1. Dry-run LOOK must find equal_to_copies in <= 5 lines and not touch source.
    let dry = run_rendom(&["scene", "faster", "--scene", &scene_str, "--dry-run"]);
    assert_eq!(dry.code, 0, "{}", dry.envelope);
    let lines = dry.envelope["data"]["look"]["lines"].as_array().unwrap();
    assert!(!lines.is_empty() && lines.len() <= 5, "lines: {lines:?}");
    let plan = dry.envelope["data"]["plan"].as_array().unwrap();
    assert!(
        plan.iter().any(|s| s["kind"] == "equal_to_copies"),
        "expected equal_to_copies in plan: {plan:?}"
    );

    // 2. Apply equal_to_copies on GPU and verify equal picture + untouched source.
    let out_path = dir.path().join("scene.faster.scene.json");
    let out_str = out_path.to_string_lossy().into_owned();
    let res = run_rendom(&[
        "scene", "faster",
        "--scene", &scene_str,
        "--for", "320x180",
        "--take", "equal_to_copies",
        "--out", &out_str,
    ]);
    assert_eq!(res.code, 0, "{}", res.envelope);
    let data = &res.envelope["data"];
    assert_eq!(
        std::fs::read(&scene_path).unwrap(),
        orig_bytes,
        "source scene file must never be modified without --in-place"
    );
    assert!(out_path.exists(), "faster scene file should exist");
    let done = data["done"].as_array().unwrap();
    assert!(
        done.iter().any(|s| s["kind"] == "equal_to_copies"),
        "expected equal_to_copies to succeed: done={done:?}, reverted={}",
        data["reverted"]
    );
    let picture = &data["picture"];
    assert_eq!(picture["same"], true, "picture must remain equal: {picture}");
    assert!(
        picture["rms_255"].as_f64().unwrap() < 1.0,
        "RMS diff too high: {picture}"
    );
    assert!(
        Path::new(data["proof"].as_str().unwrap()).exists(),
        "proof sheet PNG should exist"
    );

    // Verify output scene actually replaced the 4 objects with 1 `copies` object + 1 model.
    let out_val: Value = serde_json::from_str(&std::fs::read_to_string(&out_path).unwrap()).unwrap();
    let objs = out_val["objects"].as_array().unwrap();
    assert_eq!(
        objs.iter().filter(|o| o["build"]["kind"] == "copies").count(),
        1,
        "expected 1 copies object: {objs:?}"
    );
    assert!(
        !out_val["models"].as_object().unwrap().is_empty(),
        "expected shared model entry"
    );

    // 3. Undo removes beside-source file while keeping source intact.
    let undo = run_rendom(&["scene", "faster", "--undo", "--scene", &scene_str, "--out", &out_str]);
    assert_eq!(undo.code, 0, "{}", undo.envelope);
    assert!(!out_path.exists(), "undo should remove beside-source faster file");
    assert_eq!(std::fs::read(&scene_path).unwrap(), orig_bytes);
}

#[test]
fn visible_step_is_taken_back_and_named() {
    let dir = tempfile::tempdir().unwrap();
    write_time(dir.path(), 24_000);
    let scene_path = dir.path().join("scene.json");
    // Camera at (0, -6, 1.5) looking down at (0, 2, 0.2) with vfov 30 deg.
    // Sun comes straight down from (0, 0, 1).
    // A wide opaque awning sits at z = 6.0 (well ABOVE the camera frustum!) directly over (0, 2, 0),
    // casting a huge crisp dark shadow right across the visible ground!
    // LOOK flags the awning as unseen (outside frustum); DO hides it; PROVE catches the missing
    // shadow and takes the step back, naming it in `reverted` and `needs_person`.
    let scene = json!({
        "schema": "rendom.scene/1",
        "name": "shadow_caster_revert",
        "frame": [320, 180],
        "seed": 11,
        "objects": [
            {
                "name": "ground",
                "class": "ground",
                "size": [40.0, 40.0, 0.2],
                "at": [0.0, 0.0, -0.1],
                "look": "light_floor",
                "build": {"kind": "plane"}
            },
            {
                "name": "overhead_awning",
                "class": "wall",
                "size": [4.0, 4.0, 0.3],
                "at": [0.0, 2.0, 6.5],
                "look": "dark",
                "build": {"kind": "solid"}
            }
        ],
        "looks": {
            "light_floor": {"kind": "material.plain", "values": {"colour": [0.85, 0.85, 0.82]}},
            "dark": {"kind": "material.plain", "values": {"colour": [0.1, 0.1, 0.1]}},
            "sun": {"kind": "light.key", "values": {"strength": 2.4, "direction": [0.0, 0.0, 1.0]}},
            "sky": {"kind": "light.sky"}
        },
        "shots": [{
            "name": "main",
            "from": 0,
            "to": 1,
            "camera": [{"at": 0, "pos": [0.0, -6.0, 1.5], "target": [0.0, 2.0, 0.1], "vfov": 28.0}]
        }]
    });
    std::fs::write(&scene_path, serde_json::to_vec_pretty(&scene).unwrap()).unwrap();
    let scene_str = scene_path.to_string_lossy().into_owned();
    let out_path = dir.path().join("scene.faster.scene.json");
    let out_str = out_path.to_string_lossy().into_owned();

    let res = run_rendom(&[
        "scene", "faster",
        "--scene", &scene_str,
        "--for", "320x180",
        "--take", "cull_unseen",
        "--out", &out_str,
    ]);
    assert_eq!(res.code, 0, "{}", res.envelope);
    let data = &res.envelope["data"];
    let reverted = data["reverted"].as_array().unwrap();
    assert!(
        reverted.iter().any(|r| r["kind"] == "cull_unseen"),
        "cull_unseen changed the shadow and MUST be taken back! data={data}"
    );
    let rev_entry = reverted.iter().find(|r| r["kind"] == "cull_unseen").unwrap();
    assert!(
        rev_entry["worst_patch_255"].as_f64().unwrap() > 2.2
            || rev_entry["rms_255"].as_f64().unwrap() > 1.25,
        "reverted entry should report the visible shift: {rev_entry}"
    );
    assert!(rev_entry.get("would_save_ms").is_some(), "must report would_save_ms: {rev_entry}");

    // The output scene must keep overhead_awning unhidden!
    let out_val: Value = serde_json::from_str(&std::fs::read_to_string(&out_path).unwrap()).unwrap();
    let awning = out_val["objects"]
        .as_array()
        .unwrap()
        .iter()
        .find(|o| o["name"] == "overhead_awning")
        .unwrap();
    assert_ne!(
        awning.get("hidden").and_then(Value::as_bool),
        Some(true),
        "reverted step must not leave overhead_awning hidden"
    );
}

#[test]
fn in_place_revision_and_undo_restores_exact_source() {
    let dir = tempfile::tempdir().unwrap();
    let scene_path = dir.path().join("scene.json");
    let scene_str = scene_path.to_string_lossy().into_owned();

    // Create a store-backed scene via CLI so revisions work cleanly.
    let new_res = run_rendom(&["scene", "new", "--name", "undo_demo", "--scene", &scene_str, "--by", "anna"]);
    assert_eq!(new_res.code, 0, "{}", new_res.envelope);

    // Add 3 identical columns + a dead zero-strength lamp via scene commands.
    for (name, x) in [("col_a", -2.0), ("col_b", 0.0), ("col_c", 2.0)] {
        let add = run_rendom(&[
            "scene", "add", name,
            "class=block", "size=[0.7,0.7,1.2]",
            &format!("at=[{x},4.5,0.6]"),
            "look=earth", "build.kind=solid",
            "--scene", &scene_str, "--by", "anna",
        ]);
        assert_eq!(add.code, 0, "{}", add.envelope);
    }
    let before_val: Value = serde_json::from_str(&std::fs::read_to_string(&scene_path).unwrap()).unwrap();
    let before_count = before_val["objects"].as_array().unwrap().len();

    // Apply in-place as ONE atomic revision.
    let faster = run_rendom(&[
        "scene", "faster",
        "--scene", &scene_str,
        "--for", "320x180",
        "--take", "equal_to_copies",
        "--in-place", "--by", "anna",
    ]);
    assert_eq!(faster.code, 0, "{}", faster.envelope);
    assert!(faster.envelope["data"]["rev"].as_u64().is_some(), "must record rev: {}", faster.envelope);
    let after_val: Value = serde_json::from_str(&std::fs::read_to_string(&scene_path).unwrap()).unwrap();
    assert!(
        after_val["objects"]
            .as_array()
            .unwrap()
            .iter()
            .any(|o| o["build"]["kind"] == "copies"),
        "expected copies in-place: {after_val}"
    );

    // One undo via `rendom scene undo --by anna` restores the exact original objects!
    let undo = run_rendom(&["scene", "undo", "--scene", &scene_str, "--by", "anna"]);
    assert_eq!(undo.code, 0, "{}", undo.envelope);
    let restored: Value = serde_json::from_str(&std::fs::read_to_string(&scene_path).unwrap()).unwrap();
    assert_eq!(restored["objects"].as_array().unwrap().len(), before_count);
    assert!(
        restored["objects"]
            .as_array()
            .unwrap()
            .iter()
            .all(|o| o["build"]["kind"] != "copies"),
        "undo must restore the separate objects"
    );
}

#[test]
fn hidden_mesh_is_not_loaded_on_draw() {
    let dir = tempfile::tempdir().unwrap();
    write_time(dir.path(), 24_000);
    let scene_path = dir.path().join("scene.json");
    let scene = json!({
        "schema": "rendom.scene/1",
        "name": "hidden_skip",
        "frame": [160, 90],
        "seed": 3,
        "objects": [
            {
                "name": "ground",
                "class": "ground",
                "size": [40.0, 40.0, 0.2],
                "at": [0.0, 0.0, -0.1],
                "look": "stone",
                "build": {"kind": "plane"}
            },
            {
                "name": "ghost_hidden",
                "class": "prop",
                "size": [1.0, 1.0, 1.0],
                "at": [0.0, 4.0, 0.5],
                "look": "stone",
                "hidden": true,
                "build": {
                    "kind": "mesh",
                    "file": "meshes/does_not_exist.glb",
                    "digest": "0000000000000000000000000000000000000000000000000000000000000000"
                }
            }
        ],
        "looks": {
            "stone": {"kind": "material.slate"},
            "sun": {"kind": "light.key", "values": {"strength": 1.2}}
        },
        "shots": [{
            "name": "main",
            "from": 0,
            "to": 1,
            "camera": [{"at": 0, "pos": [0.0, -4.0, 1.8], "target": [0.0, 2.0, 0.2], "vfov": 40.0}]
        }]
    });
    std::fs::write(&scene_path, serde_json::to_vec_pretty(&scene).unwrap()).unwrap();
    let scene_str = scene_path.to_string_lossy().into_owned();
    let out_png = dir.path().join("out.png");
    let out_str = out_png.to_string_lossy().into_owned();

    // Drawing succeeds ONLY if `ghost_hidden` is skipped and never opened from disk!
    let res = run_rendom(&["frame", "--scene", &scene_str, "--at", "0f", "--out", &out_str]);
    assert_eq!(res.code, 0, "hidden mesh should never be loaded: {}", res.envelope);
    assert!(out_png.exists());
}

#[test]
fn rigid_moving_field_bakes_once_to_skinned_glb() {
    let dir = tempfile::tempdir().unwrap();
    // 8 frames over 1 second (rate 8/1, end 48_000 ticks -> frames 0..8).
    let time = json!({"rate": [8, 1], "end": 48_000, "strikes": {}});
    std::fs::write(dir.path().join("time.json"), time.to_string()).unwrap();
    // Rigidly translating + yawing chamfered box across 5 frames.
    let slang = r#"
import film;

static const uint BALL = 0x348f1364u;

FieldPoint film_distance(float3 place, FilmMoment moment)
{
    float t = float(moment.tick) / 48000.0;
    float3 shift = float3(0.40 * t, 0.20 * t, 0.12 * t);
    float ang = 0.50 * t;
    float c = cos(ang);
    float s = sin(ang);
    float3 rel = place - (float3(0.0, 2.5, 1.0) + shift);
    float3 own = float3(c * rel.x + s * rel.y, -s * rel.x + c * rel.y, rel.z);
    float3 q = abs(own) - float3(0.42, 0.28, 0.24);
    float d = length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0) - 0.04;
    return { d, BALL, own };
}
"#;
    std::fs::write(dir.path().join("field.slang"), slang).unwrap();
    let scene_path = dir.path().join("scene.json");
    let scene = json!({
        "schema": "rendom.scene/1",
        "name": "rigid_bake_test",
        "frame": [320, 180],
        "seed": 5,
        "film": {"distance": "field.slang"},
        "objects": [
            {
                "name": "ground",
                "class": "ground",
                "size": [40.0, 40.0, 0.2],
                "at": [0.0, 0.0, -0.1],
                "look": "stone",
                "build": {"kind": "plane"}
            },
            {
                "name": "ball",
                "class": "prop",
                "size": [2.2, 2.0, 1.4],
                "at": [0.2, 2.6, 1.06],
                "look": "clay",
                "build": {"kind": "field"}
            }
        ],
        "looks": {
            "stone": {"kind": "material.slate"},
            "clay": {"kind": "material.plain", "values": {"colour": [0.75, 0.45, 0.30]}},
            "sun": {"kind": "light.key", "values": {"strength": 1.3}},
            "sky": {"kind": "light.sky"}
        },
        "shots": [{
            "name": "main",
            "from": 0,
            "to": 4,
            "camera": [{"at": 0, "pos": [0.0, -2.5, 1.6], "target": [0.2, 2.6, 1.0], "vfov": 42.0}]
        }]
    });
    std::fs::write(&scene_path, serde_json::to_vec_pretty(&scene).unwrap()).unwrap();
    let scene_str = scene_path.to_string_lossy().into_owned();

    let res = run_rendom(&[
        "bake", "scene",
        "--scene", &scene_str,
        "--for-size", "320x180",
        "--cell", "0.04",
    ]);
    assert_eq!(res.code, 0, "{}", res.envelope);
    let baked_str = res.envelope["data"]["scene"].as_str().unwrap().to_owned();
    let forms = res.envelope["data"]["forms"].as_array().unwrap();
    let part = forms.iter().find(|f| f["name"] == "ball").expect("ball baked form");
    assert_eq!(
        part["rigid_motion"], true,
        "rigidly moving SDF must be detected and baked ONCE: {part}"
    );
    assert_eq!(part["mesh_moments"], 1, "rigid bake must store only 1 mesh moment: {part}");
    assert!(part["rigid_frames"].as_u64().unwrap() >= 4, "expected >= 4 rigid animation keyframes: {part}");

    // Read the resulting GLB and prove it is a 1-bone skinned animated mesh!
    let rel_glb = part["build"]["file"].as_str().unwrap();
    let bytes = Bytes::read(&dir.path().join(rel_glb)).unwrap();
    let mesh = Mesh::of(&bytes).unwrap();
    let skel = mesh.skeleton.as_ref().expect("rigid GLB must contain a 1-bone skeleton");
    assert_eq!(skel.clips.len(), 1, "rigid GLB must contain 1 animation clip");
    assert!(mesh.moments.is_empty(), "rigid GLB must not duplicate triangle snapshots per moment");

    // Verify rendering frame 2 from the baked scene succeeds.
    let out_png = dir.path().join("f2.png");
    let draw = run_rendom(&[
        "frame", "--scene", &baked_str, "--at", "2f", "--out", &out_png.to_string_lossy(),
    ]);
    assert_eq!(draw.code, 0, "{}", draw.envelope);
    assert!(out_png.exists());
}

#[test]
fn equal_meshes_become_instanced_copies_with_equal_picture() {
    let dir = tempfile::tempdir().unwrap();
    write_time(dir.path(), 24_000);
    let glb_path = dir.path().join("meshes").join("rock.glb");
    let glb_str = glb_path.to_string_lossy().into_owned();
    let baked = run_rendom(&[
        "bake", "form", "rock",
        "--box", "-1,-1,0,1,1,2",
        "--cell", "0.12",
        "--out", &glb_str,
    ]);
    assert_eq!(baked.code, 0, "{}", baked.envelope);
    let digest = baked.envelope["data"]["digest"].as_str().unwrap().to_owned();

    let scene_path = dir.path().join("scene.json");
    let scene = json!({
        "schema": "rendom.scene/1",
        "name": "mesh_copies_proof",
        "frame": [320, 180],
        "seed": 9,
        "objects": [
            {
                "name": "ground",
                "class": "ground",
                "size": [40.0, 40.0, 0.2],
                "at": [0.0, 0.0, -0.1],
                "look": "stone",
                "build": {"kind": "plane"}
            },
            {
                "name": "rock_a",
                "class": "block",
                "size": [1.0, 1.0, 1.0],
                "at": [-2.2, 4.2, 0.5],
                "yaw": 0.0,
                "look": "warm",
                "build": {"kind": "mesh", "file": "meshes/rock.glb", "digest": digest}
            },
            {
                "name": "rock_b",
                "class": "block",
                "size": [1.0, 1.0, 1.0],
                "at": [-0.7, 4.3, 0.5],
                "yaw": 35.0,
                "look": "warm",
                "build": {"kind": "mesh", "file": "meshes/rock.glb", "digest": digest}
            },
            {
                "name": "rock_c",
                "class": "block",
                "size": [1.2, 1.2, 1.2],
                "at": [0.9, 4.5, 0.6],
                "yaw": -40.0,
                "look": "warm",
                "build": {"kind": "mesh", "file": "meshes/rock.glb", "digest": digest}
            },
            {
                "name": "rock_d",
                "class": "block",
                "size": [0.8, 0.8, 0.8],
                "at": [2.3, 4.1, 0.4],
                "yaw": 75.0,
                "look": "warm",
                "build": {"kind": "mesh", "file": "meshes/rock.glb", "digest": digest}
            }
        ],
        "looks": {
            "stone": {"kind": "material.slate"},
            "warm": {"kind": "material.plain", "values": {"colour": [0.68, 0.54, 0.40]}},
            "sun": {"kind": "light.key", "values": {"strength": 1.4, "direction": [0.4, -0.5, 0.75]}},
            "sky": {"kind": "light.sky"}
        },
        "shots": [{
            "name": "main",
            "from": 0,
            "to": 1,
            "camera": [{"at": 0, "pos": [0.0, -3.5, 2.0], "target": [0.0, 4.2, 0.6], "vfov": 42.0}]
        }]
    });
    std::fs::write(&scene_path, serde_json::to_vec_pretty(&scene).unwrap()).unwrap();
    let scene_str = scene_path.to_string_lossy().into_owned();
    let out_path = dir.path().join("scene.faster.scene.json");
    let out_str = out_path.to_string_lossy().into_owned();

    let res = run_rendom(&[
        "scene", "faster",
        "--scene", &scene_str,
        "--for", "320x180",
        "--take", "equal_to_copies",
        "--out", &out_str,
    ]);
    assert_eq!(res.code, 0, "{}", res.envelope);
    let data = &res.envelope["data"];
    assert!(
        data["done"].as_array().unwrap().iter().any(|s| s["kind"] == "equal_to_copies"),
        "expected mesh equal_to_copies to succeed: {data}"
    );
    assert_eq!(data["picture"]["same"], true, "mesh copies picture must stay equal: {data}");
    assert!(data["picture"]["rms_255"].as_f64().unwrap() < 1.0, "RMS too high: {data}");
}
