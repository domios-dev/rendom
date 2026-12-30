//! Focused end-to-end test for `rendom shot paint put`:
//! - Paints only changed pixels onto the targeted mesh without modifying the source scene.
//! - Keeps painted brushwork locked to the 3D surface across a >20° camera orbit.
//! - Leaves neighbouring objects untouched (0/255 diff) and preserves painted colours under `ink`.
//! - Refuses overwriting the source scene (`shot_paint.same_scene`) and `copies` builds
//!   (`shot_paint.unsupported_build`).

use rendom_paint::{read_ids_buffer, read_rgba8_png, write_rgba8_png};
use serde_json::{Value, json};
use std::path::Path;
use std::process::{Command, Stdio};

struct RunOut {
    code: i32,
    stdout: String,
    stderr: String,
}

fn run_rendom(args: &[&str], cwd: &Path) -> RunOut {
    let out = Command::new(env!("CARGO_BIN_EXE_rendom"))
        .args(args)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .output()
        .expect("failed to execute rendom binary");
    RunOut {
        code: out.status.code().expect("process terminated by signal"),
        stdout: String::from_utf8(out.stdout).expect("stdout must be UTF-8"),
        stderr: String::from_utf8(out.stderr).expect("stderr must be UTF-8"),
    }
}

fn parse_envelope(out: &RunOut) -> Value {
    serde_json::from_str(out.stdout.trim()).unwrap_or_else(|e| {
        panic!(
            "invalid JSON envelope (exit {}): {e}\nstdout:\n{}\nstderr:\n{}",
            out.code, out.stdout, out.stderr
        )
    })
}

fn object_id_from_session(session_dir: &Path, name: &str) -> u32 {
    let raw = std::fs::read_to_string(session_dir.join("paint.json")).expect("read paint.json");
    let manifest: Value = serde_json::from_str(&raw).expect("parse paint.json");
    manifest["objects"]
        .as_array()
        .expect("manifest.objects array")
        .iter()
        .find(|o| o["name"].as_str() == Some(name))
        .and_then(|o| o["id"].as_u64())
        .unwrap_or_else(|| panic!("object `{name}` not found in paint.json")) as u32
}

/// Checks that:
/// 1. `target_id` has strong red-shifted paint in `after` relative to `before` (catches paint
///    vanishing after a camera move).
/// 2. `bystander_id` is pixel-identical between `before` and `after` (catches paint landing on
///    the wrong object).
fn verify_paint_on_target_only(
    before: &[u8],
    after: &[u8],
    ids: &[[u32; 2]],
    target_id: u32,
    bystander_id: u32,
) -> Result<(usize, usize), String> {
    assert_eq!(before.len(), after.len());
    assert_eq!(before.len(), ids.len() * 4);

    let mut target_total = 0usize;
    let mut target_painted = 0usize;
    let mut bystander_total = 0usize;
    let mut bystander_changed = 0usize;
    let mut bystander_max_diff = 0u8;

    for (idx, &[oid, _]) in ids.iter().enumerate() {
        let p = idx * 4;
        let br = before[p];
        let bg = before[p + 1];
        let bb = before[p + 2];
        let ar = after[p];
        let ag = after[p + 1];
        let ab = after[p + 2];

        if oid == target_id {
            target_total += 1;
            let dr = i32::from(ar) - i32::from(br);
            let dg = i32::from(ag) - i32::from(bg);
            let db = i32::from(ab) - i32::from(bb);
            if dr >= 25
                && (i32::from(ar) - i32::from(ag)) >= 45
                && (i32::from(ar) - i32::from(ab)) >= 45
                && dg <= -25
                && db <= -25
            {
                target_painted += 1;
            }
        } else if oid == bystander_id {
            bystander_total += 1;
            let diff = ar.abs_diff(br).max(ag.abs_diff(bg)).max(ab.abs_diff(bb));
            if diff > 0 {
                bystander_changed += 1;
                bystander_max_diff = bystander_max_diff.max(diff);
            }
        }
    }

    if target_total == 0 {
        return Err(format!("target object id {target_id} is not visible in frame"));
    }
    if bystander_total == 0 {
        return Err(format!("bystander object id {bystander_id} is not visible in frame"));
    }
    if bystander_changed > 0 {
        return Err(format!(
            "paint landed on wrong object (id {bystander_id}): {bystander_changed}/{bystander_total} pixels changed (max diff {bystander_max_diff}/255)"
        ));
    }
    if target_painted < 120 {
        return Err(format!(
            "paint vanished on target object (id {target_id}): only {target_painted}/{target_total} strongly painted pixels (need >= 120)"
        ));
    }
    Ok((target_painted, bystander_total))
}

#[test]
fn shot_paint_put_sticks_across_camera_orbit_and_misses_bystanders() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dir = tmp.path();
    std::fs::create_dir_all(dir.join("meshes")).expect("create meshes/");

    // 1. Build a bevelled stone GLB and create two copies:
    //    - left_no_uv.glb (UVs stripped, exercising auto-unwrap in `shot paint put`)
    //    - right.glb (keeps UVs)
    let make_out = run_rendom(
        &[
            "model", "part", "add", "block.json", "stone", "hewn",
            "--size", "0.5,0.4,0.4", "--bevel", "12mm", "--out", "meshes/right.glb",
        ],
        dir,
    );
    assert_eq!(make_out.code, 0, "model part add failed: {}", make_out.stdout);

    let mut stripped = rendom_mesh::Mesh::read(&dir.join("meshes/right.glb")).expect("read right.glb");
    for corner in &mut stripped.corners {
        corner.uv = [0.0, 0.0];
    }
    rendom_model::write(&dir.join("meshes/left_no_uv.glb"), &stripped)
        .expect("write left_no_uv.glb");

    let right_digest = rendom_core::Digest::of(
        &std::fs::read(dir.join("meshes/right.glb")).expect("read right.glb bytes"),
    )
    .to_string();
    let left_digest = rendom_core::Digest::of(
        &std::fs::read(dir.join("meshes/left_no_uv.glb")).expect("read left_no_uv.glb bytes"),
    )
    .to_string();

    // 2. Write a compact 360x640 scene with a 22° sideways camera orbit from 0f to 24f,
    //    two adjacent stone meshes, and one `copies` object to test refusal.
    let scene = json!({
        "schema": "rendom.scene/1",
        "name": "shot_paint_put_test",
        "frame": [360, 640],
        "seed": 7,
        "models": {
            "pebble": [{
                "name": "chip",
                "class": "block",
                "size": [0.3, 0.3, 0.3],
                "at": [0.0, 0.0, 0.15],
                "look": "stone"
            }]
        },
        "objects": [
            {
                "name": "floor",
                "class": "stage",
                "size": [30.0, 30.0, 0.2],
                "at": [0.0, 0.0, -0.1],
                "look": "ground",
                "build": {"kind": "plane"}
            },
            {
                "name": "left_stone",
                "class": "free",
                "size": [1.35, 1.08, 1.08],
                "at": [-1.05, 0.0, 0.54],
                "look": "stone",
                "build": {
                    "kind": "mesh",
                    "file": "meshes/left_no_uv.glb",
                    "digest": left_digest
                }
            },
            {
                "name": "right_stone",
                "class": "free",
                "size": [1.35, 1.08, 1.08],
                "at": [1.05, 0.0, 0.54],
                "look": "stone",
                "build": {
                    "kind": "mesh",
                    "file": "meshes/right.glb",
                    "digest": right_digest
                }
            },
            {
                "name": "rock_copies",
                "class": "block",
                "size": [1.0, 1.0, 0.3],
                "at": [0.0, 3.5, 0.15],
                "look": "stone",
                "build": {
                    "kind": "copies",
                    "of": ["pebble"],
                    "table": {
                        "id": {"u32": [1, 2]},
                        "rest_place": {"vec3": [[-0.4, 0.0, 0.0], [0.4, 0.0, 0.0]]}
                    }
                }
            }
        ],
        "looks": {
            "ground": {
                "kind": "material.plain",
                "values": {"colour": [0.16, 0.17, 0.19], "roughness": 0.85}
            },
            "stone": {
                "kind": "material.plain",
                "values": {"colour": [0.28, 0.28, 0.31], "roughness": 0.78}
            },
            "sun": {
                "kind": "light.key",
                "values": {"direction": [-0.35, -0.75, 0.56], "colour": [1.0, 0.96, 0.90], "strength": 2.4}
            },
            "finish": {
                "kind": "picture.finish",
                "values": {"bloom": 0.0, "grain": 0.0}
            }
        },
        "shots": [{
            "name": "orbit",
            "from": 0,
            "to": 2,
            "shutter": 0,
            "camera": [
                {"at": 0, "pos": [0.0, -6.5, 1.55], "target": [0.0, 0.0, 0.55], "vfov": 36},
                {"at": 1, "pos": [2.43, -6.03, 1.55], "target": [0.0, 0.0, 0.55], "vfov": 36}
            ]
        }]
    });
    let time = json!({"rate": [24, 1], "end": 96000, "strikes": {}});
    let scene_path = dir.join("scene.json");
    let source_bytes = serde_json::to_vec_pretty(&scene).expect("serialize scene");
    std::fs::write(&scene_path, &source_bytes).expect("write scene.json");
    std::fs::write(dir.join("time.json"), time.to_string()).expect("write time.json");

    // 3. Capture 0f session + 24f (22° orbited) reference session and unpainted frames.
    let start_0 = run_rendom(
        &[
            "shot", "paint", "start", "orbit", "--at", "0f",
            "--scene", "scene.json", "--quality", "fast", "--out", "paint_0f",
        ],
        dir,
    );
    assert_eq!(start_0.code, 0, "shot paint start 0f failed: {}", start_0.stdout);

    let start_24 = run_rendom(
        &[
            "shot", "paint", "start", "orbit", "--at", "24f",
            "--scene", "scene.json", "--quality", "fast", "--out", "ref_24f",
        ],
        dir,
    );
    assert_eq!(start_24.code, 0, "shot paint start 24f failed: {}", start_24.stdout);

    let before_0_out = run_rendom(
        &[
            "frame", "--scene", "scene.json", "--at", "0f",
            "--quality", "fast", "--out", "before_0f.png",
        ],
        dir,
    );
    assert_eq!(before_0_out.code, 0, "before 0f failed: {}", before_0_out.stdout);

    let before_24_out = run_rendom(
        &[
            "frame", "--scene", "scene.json", "--at", "24f",
            "--quality", "fast", "--out", "before_24f.png",
        ],
        dir,
    );
    assert_eq!(before_24_out.code, 0, "before 24f failed: {}", before_24_out.stdout);

    let left_id_0 = object_id_from_session(&dir.join("paint_0f"), "left_stone");
    let right_id_0 = object_id_from_session(&dir.join("paint_0f"), "right_stone");
    let left_id_24 = object_id_from_session(&dir.join("ref_24f"), "left_stone");
    let right_id_24 = object_id_from_session(&dir.join("ref_24f"), "right_stone");

    let (w, h, mut painted, _) =
        read_rgba8_png(&dir.join("paint_0f/clean.png")).expect("read clean.png");
    let expected_px = (w as usize) * (h as usize);
    let ids_0 = read_ids_buffer(&dir.join("paint_0f/ids.bin"), expected_px).expect("read ids_0");
    let ids_24 = read_ids_buffer(&dir.join("ref_24f/ids.bin"), expected_px).expect("read ids_24");

    // 4. Paint a bold vermilion swatch over the center of `left_stone` (plus deliberate sky
    //    overshoot above it), leaving `right_stone` completely untouched.
    let (mut min_x, mut max_x, mut min_y, mut max_y) = (w, 0u32, h, 0u32);
    for y in 0..h {
        for x in 0..w {
            if ids_0[(y * w + x) as usize][0] == left_id_0 {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
    }
    assert!(max_x > min_x + 20 && max_y > min_y + 20, "left_stone too small in 0f view");

    let pad_x = (max_x - min_x) / 6;
    let pad_y = (max_y - min_y) / 5;
    let sky_top = min_y.saturating_sub(24);
    for y in sky_top..=(max_y - pad_y) {
        for x in (min_x + pad_x)..=(max_x - pad_x) {
            let idx = (y * w + x) as usize;
            let oid = ids_0[idx][0];
            if oid == left_id_0 || oid == 0 {
                let p = idx * 4;
                painted[p] = 235;
                painted[p + 1] = 38;
                painted[p + 2] = 24;
                painted[p + 3] = 255;
            }
        }
    }
    write_rgba8_png(&dir.join("painted.png"), w, h, &painted).expect("write painted.png");

    // 5. Refusal checks: overwriting source scene and naming a `copies` object.
    let same_out = run_rendom(
        &[
            "shot", "paint", "put", "painted.png",
            "--from", "paint_0f", "--out-scene", "scene.json", "--atlas", "512",
        ],
        dir,
    );
    assert_ne!(same_out.code, 0, "overwriting source scene must be refused");
    assert_eq!(parse_envelope(&same_out)["error"]["code"], "shot_paint.same_scene");

    let copies_out = run_rendom(
        &[
            "shot", "paint", "put", "painted.png",
            "--from", "paint_0f", "--out-scene", "bad_copies.scene.json",
            "--thing", "rock_copies", "--atlas", "512",
        ],
        dir,
    );
    assert_ne!(copies_out.code, 0, "copies build must be refused");
    assert_eq!(parse_envelope(&copies_out)["error"]["code"], "shot_paint.unsupported_build");

    // 6. Run `shot paint put` and verify source scene is byte-identical.
    let put_out = run_rendom(
        &[
            "shot", "paint", "put", "painted.png",
            "--from", "paint_0f", "--out-scene", "painted.scene.json", "--atlas", "512",
        ],
        dir,
    );
    assert_eq!(put_out.code, 0, "shot paint put failed:\n{}\n{}", put_out.stdout, put_out.stderr);
    let put_env = parse_envelope(&put_out);
    assert_eq!(put_env["ok"], true);
    assert_eq!(put_env["data"]["source_untouched"], true);
    let painted_objs = put_env["data"]["painted_objects"].as_array().expect("painted_objects");
    assert_eq!(painted_objs.len(), 1, "only left_stone should be painted: {painted_objs:?}");
    assert_eq!(painted_objs[0]["object"], "left_stone");
    assert_eq!(painted_objs[0]["auto_unwrapped"], true);

    assert_eq!(
        std::fs::read(&scene_path).expect("re-read scene.json"),
        source_bytes,
        "source scene.json must remain byte-for-byte unchanged"
    );

    // 7. Render the new scene at 0f and after the 22° camera orbit at 24f.
    let after_0_out = run_rendom(
        &[
            "frame", "--scene", "painted.scene.json", "--at", "0f",
            "--quality", "fast", "--out", "after_0f.png",
        ],
        dir,
    );
    assert_eq!(after_0_out.code, 0, "after 0f failed: {}", after_0_out.stdout);

    let after_24_out = run_rendom(
        &[
            "frame", "--scene", "painted.scene.json", "--at", "24f",
            "--quality", "fast", "--out", "after_24f.png",
        ],
        dir,
    );
    assert_eq!(after_24_out.code, 0, "after 24f failed: {}", after_24_out.stdout);

    let (_, _, before_0, _) = read_rgba8_png(&dir.join("before_0f.png")).unwrap();
    let (_, _, after_0, _) = read_rgba8_png(&dir.join("after_0f.png")).unwrap();
    let (_, _, before_24, _) = read_rgba8_png(&dir.join("before_24f.png")).unwrap();
    let (_, _, after_24, _) = read_rgba8_png(&dir.join("after_24f.png")).unwrap();

    verify_paint_on_target_only(&before_0, &after_0, &ids_0, left_id_0, right_id_0)
        .expect("0f check must pass");
    verify_paint_on_target_only(&before_24, &after_24, &ids_24, left_id_24, right_id_24)
        .expect("24f (22° orbited) check must pass");

    // 8. Negative self-checks proving the assertion catches both failure modes:
    //    (a) paint vanished after camera move, (b) paint landed on the wrong object.
    let vanished_err =
        verify_paint_on_target_only(&before_24, &before_24, &ids_24, left_id_24, right_id_24)
            .expect_err("unpainted 24f frame must fail the camera-move check");
    assert!(vanished_err.contains("paint vanished"), "unexpected error: {vanished_err}");

    let wrong_obj_err =
        verify_paint_on_target_only(&before_24, &after_24, &ids_24, right_id_24, left_id_24)
            .expect_err("swapped target/bystander must fail the wrong-object check");
    assert!(wrong_obj_err.contains("wrong object"), "unexpected error: {wrong_obj_err}");

    // 9. Verify painted colours survive the built-in `ink` look shader after the 22° camera move.
    let mut ink_scene: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("painted.scene.json")).unwrap(),
    )
    .unwrap();
    ink_scene["film"] = json!({"picture": "ink"});
    std::fs::write(
        dir.join("painted_ink.scene.json"),
        serde_json::to_vec_pretty(&ink_scene).unwrap(),
    )
    .unwrap();

    let ink_24_out = run_rendom(
        &[
            "frame", "--scene", "painted_ink.scene.json", "--at", "24f",
            "--quality", "fast", "--out", "after_24f_ink.png",
        ],
        dir,
    );
    assert_eq!(ink_24_out.code, 0, "ink 24f failed: {}", ink_24_out.stdout);
    let (_, _, ink_24, _) = read_rgba8_png(&dir.join("after_24f_ink.png")).unwrap();
    let mut ink_red_on_left = 0usize;
    let mut ink_red_on_right = 0usize;
    for (idx, &[oid, _]) in ids_24.iter().enumerate() {
        let p = idx * 4;
        let r = i32::from(ink_24[p]);
        let g = i32::from(ink_24[p + 1]);
        let b = i32::from(ink_24[p + 2]);
        let is_red = (r - g) >= 40 && (r - b) >= 40;
        if oid == left_id_24 && is_red {
            ink_red_on_left += 1;
        } else if oid == right_id_24 && is_red {
            ink_red_on_right += 1;
        }
    }
    assert!(
        ink_red_on_left >= 120,
        "painted colour vanished under `ink` after camera orbit: only {ink_red_on_left} red pixels on left_stone"
    );
    assert_eq!(
        ink_red_on_right, 0,
        "paint bled onto right_stone under `ink`: {ink_red_on_right} red pixels"
    );
}
