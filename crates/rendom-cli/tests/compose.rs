//! Focused integration tests for `rendom compose check|choose|taste|from` (GPU-free).

use rendom_sheet::{Canvas, write_sheet_png};
use serde_json::{Value, json};
use std::path::Path;
use std::process::Command;

fn rendom(args: &[&str]) -> (i32, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_rendom"))
        .args(args)
        .output()
        .expect("run rendom");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn write_good_png(path: &Path) {
    let (w, h) = (240u32, 135u32);
    let mut canvas = Canvas::new(w, h, [20, 24, 30]).unwrap();
    for y in 0..h {
        for x in 0..w {
            let fx = x as f32 / w as f32;
            let fy = y as f32 / h as f32;
            let col = if (0.30..0.48).contains(&fx) && (0.24..0.78).contains(&fy) {
                let s = (165.0 + 75.0 * ((fx - 0.30) / 0.18)) as u8;
                [s, (s as f32 * 0.88) as u8, (s as f32 * 0.72) as u8]
            } else if fy < 0.66 {
                let sky = (62.0 + 50.0 * fy) as u8;
                [sky, (sky as f32 * 1.05).min(255.0) as u8, (sky as f32 * 1.25).min(255.0) as u8]
            } else {
                [24, 26, 30]
            };
            canvas.set_pixel(x as i32, y as i32, col);
        }
    }
    write_sheet_png(&canvas.into_image().unwrap(), path).unwrap();
}

fn write_flat_png(path: &Path) {
    let mut canvas = Canvas::new(160, 90, [118, 120, 122]).unwrap();
    canvas.fill_rect(50, 25, 60, 40, [126, 127, 128]);
    write_sheet_png(&canvas.into_image().unwrap(), path).unwrap();
}

#[test]
fn compose_check_distinguishes_good_from_broken_and_has_no_total_mark() {
    let dir = tempfile::tempdir().unwrap();
    let good = dir.path().join("good.png");
    let flat = dir.path().join("flat.png");
    let ov = dir.path().join("good_ov.png");
    write_good_png(&good);
    write_flat_png(&flat);

    // Known good frame -> 0 warnings, overlay written, no single "score" / "total" field
    let (code, stdout, stderr) = rendom(&[
        "compose", "check",
        "--image", good.to_str().unwrap(),
        "--subject-box", "30,24,48,78",
        "--horizon-y", "66",
        "--overlay", ov.to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let env: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(env["ok"], true);
    assert_eq!(env["data"]["warning_count"], 0, "good frame warnings: {}", env["data"]["warnings"]);
    assert!(env["data"].get("score").is_none());
    assert!(env["data"].get("total").is_none());
    assert!(ov.is_file(), "overlay PNG must exist");

    // Broken 1: collapsed flat values
    let (code, stdout, _) = rendom(&["compose", "check", "--image", flat.to_str().unwrap()]);
    assert_eq!(code, 0);
    let env: Value = serde_json::from_str(&stdout).unwrap();
    let rules: Vec<&str> = env["data"]["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|w| w["rule"].as_str())
        .collect();
    assert!(rules.contains(&"value_masses"), "expected value_masses warning, got {rules:?}");

    // Broken 2: horizon cutting right across neck (24 + 0.16 * 54 = 32.6) + cut top head (y0 = 0)
    let (code, stdout, _) = rendom(&[
        "compose", "check",
        "--image", good.to_str().unwrap(),
        "--subject-box", "30,0,48,70",
        "--horizon-y", "11.2",
    ]);
    assert_eq!(code, 0);
    let env: Value = serde_json::from_str(&stdout).unwrap();
    let rules: Vec<&str> = env["data"]["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|w| w["rule"].as_str())
        .collect();
    assert!(rules.contains(&"headroom_cut"), "expected headroom_cut, got {rules:?}");
    assert!(rules.contains(&"horizon_tangent"), "expected horizon_tangent, got {rules:?}");
}

#[test]
fn compose_choose_writes_editable_wishes_verified_by_camera_solve_and_records_taste() {
    let dir = tempfile::tempdir().unwrap();
    let scene_path = dir.path().join("scene.json");
    let time_path = dir.path().join("time.json");
    let session_path = dir.path().join("sheet.compose.json");
    let taste_path = dir.path().join("taste.jsonl");

    let scene = json!({
        "schema": "rendom.scene/1",
        "name": "wish_test",
        "frame": [16, 9],
        "seed": 1,
        "looks": {
            "stone": { "kind": "material.plain", "values": { "colour": [0.4, 0.38, 0.35], "roughness": 0.7 } },
            "sun": { "kind": "light.key", "values": { "direction": [0.5, -0.6, 0.6], "colour": [1.0, 0.9, 0.8], "strength": 2.5 } }
        },
        "objects": [
            { "name": "ground", "class": "stage", "size": [40, 40, 0.4], "at": [0, 0, -0.2], "look": "stone", "build": { "kind": "plane" } },
            { "name": "tower", "class": "tower", "size": [4.0, 4.0, 12.0], "on": "ground", "at": [0, 0], "look": "stone" }
        ],
        "shots": [
            { "name": "s1", "from": 0, "to": 2, "camera": { "pos": [0, -25, 4], "target": [0, 0, 6], "vfov": 35 } }
        ]
    });
    std::fs::write(&scene_path, serde_json::to_string_pretty(&scene).unwrap()).unwrap();
    std::fs::write(&time_path, r#"{"rate":[24,1],"end":96000,"strikes":{}}"#).unwrap();

    // Session with 2 candidates (candidate 1 = lower camera off-center, candidate 2 = high centered)
    let cand1 = json!({
        "number": 1,
        "mode": "camera",
        "camera": { "pos": [5.0, -20.0, 2.2], "target": [0.0, 0.0, 6.0], "vfov": 32.0, "focus": 20.0, "aperture": 0.0, "shift": [0.0, 0.0] },
        "wishes": { "subject": "tower", "eye_z": 2.2, "vfov": 32.0, "round": 24.0, "height": 54.0, "x": 38.0, "horizon_y": 62.0 },
        "light": {
            "name": "raking_left", "rel_azimuth_deg": -80.0, "elevation_deg": 14.0,
            "direction": [-0.85, -0.45, 0.24], "colour": [1.0, 0.78, 0.46],
            "strength_scale": 1.15, "rim_strength": null, "sky_tint": null,
            "side_score": 0.96, "warmth": 0.65
        },
        "is_outsider": false,
        "features": {
            "subject_x": 38.0, "subject_y": 48.0, "subject_height": 54.0, "subject_area": 0.12,
            "horizon_y": 62.0, "dark_share": 0.35, "mid_share": 0.40, "light_share": 0.25,
            "luma_range": 0.62, "focus_luma_delta": 0.18, "focus_contrast_ratio": 1.2,
            "rim_contrast": 0.15, "silhouette_contrast": 0.28, "colour_delta": 0.08,
            "balance_x": 46.0, "balance_y": 54.0, "rest_share": 0.72, "sky_share": 0.45,
            "near_to_far_luma_step": 0.20, "depth_layers": 3, "overlap_edges": 0.05,
            "leading_convergence": 0.4, "frame_in_frame_sides": 0, "warnings": 0, "hard_warnings": 0,
            "eye_z_rel": 0.25, "vfov": 32.0, "round_deg": 24.0,
            "light_preset": "raking_left", "light_side": 0.96, "light_elevation": 14.0, "light_warmth": 0.65
        },
        "warnings": [],
        "summary_line": "32deg eye 2.2m round +24 h 54% x 38"
    });
    let cand2 = json!({
        "number": 2,
        "mode": "camera",
        "camera": { "pos": [0.0, -32.0, 14.0], "target": [0.0, 0.0, 6.0], "vfov": 50.0, "focus": 32.0, "aperture": 0.0, "shift": [0.0, 0.0] },
        "wishes": { "subject": "tower", "eye_z": 14.0, "vfov": 50.0, "round": 0.0, "height": 28.0, "x": 50.0, "horizon_y": 35.0 },
        "light": {
            "name": "scene", "rel_azimuth_deg": 0.0, "elevation_deg": 35.0,
            "direction": [0.5, -0.6, 0.6], "colour": [1.0, 0.9, 0.8],
            "strength_scale": 1.0, "rim_strength": null, "sky_tint": null,
            "side_score": 0.2, "warmth": 0.1
        },
        "is_outsider": true,
        "features": {
            "subject_x": 50.0, "subject_y": 50.0, "subject_height": 28.0, "subject_area": 0.06,
            "horizon_y": 35.0, "dark_share": 0.20, "mid_share": 0.60, "light_share": 0.20,
            "luma_range": 0.35, "focus_luma_delta": 0.05, "focus_contrast_ratio": 1.0,
            "rim_contrast": 0.04, "silhouette_contrast": 0.12, "colour_delta": 0.04,
            "balance_x": 50.0, "balance_y": 50.0, "rest_share": 0.85, "sky_share": 0.30,
            "near_to_far_luma_step": 0.05, "depth_layers": 2, "overlap_edges": 0.02,
            "leading_convergence": 0.2, "frame_in_frame_sides": 0, "warnings": 0, "hard_warnings": 0,
            "eye_z_rel": 1.4, "vfov": 50.0, "round_deg": 0.0,
            "light_preset": "scene", "light_side": 0.2, "light_elevation": 35.0, "light_warmth": 0.1
        },
        "warnings": [],
        "summary_line": "50deg eye 14.0m round +0 h 28% x 50"
    });
    let session = json!({
        "schema": "rendom.compose_session/1",
        "scene": scene_path.to_string_lossy(),
        "shot": "s1",
        "subject": "tower",
        "mood": "heroic",
        "mode": "camera",
        "seed": 42,
        "frame": 0,
        "light_search": true,
        "sheet_png": dir.path().join("sheet.png").to_string_lossy(),
        "candidates": [cand1, cand2]
    });
    std::fs::write(&session_path, serde_json::to_string_pretty(&session).unwrap()).unwrap();

    // Apply candidate 1
    let (code, stdout, stderr) = rendom(&[
        "compose", "choose", "1",
        "--from", session_path.to_str().unwrap(),
        "--taste", taste_path.to_str().unwrap(),
        "--by", "anna",
        "--scene", scene_path.to_str().unwrap(),
        "--time", time_path.to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "choose failed: stdout={stdout} stderr={stderr}");
    let env: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(env["ok"], true);
    assert_eq!(env["data"]["chosen"], 1);
    assert_eq!(env["data"]["taste"]["choices"], 1);

    // Verify wishes actually landed in scene.json and `rendom camera solve` hits every wish within 0.1 pts!
    let (code, stdout, stderr) = rendom(&[
        "camera", "solve", "s1",
        "--scene", scene_path.to_str().unwrap(),
        "--time", time_path.to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "camera solve failed: stdout={stdout} stderr={stderr}");
    let solved: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(solved["ok"], true);
    let wishes = solved["data"]["wishes"].as_array().unwrap();
    assert_eq!(wishes.len(), 3);
    for w in wishes {
        let missing = w["missing"].as_f64().unwrap().abs();
        assert!(missing <= 0.1, "wish missed by {missing}: {w}");
    }

    // Verify `rendom compose taste` reads the recorded choice back
    let (code, stdout, _) = rendom(&[
        "compose", "taste",
        "--taste", taste_path.to_str().unwrap(),
        "--scene", scene_path.to_str().unwrap(),
    ]);
    assert_eq!(code, 0);
    let taste_env: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(taste_env["data"]["choices"], 1);
    let summary = taste_env["data"]["summary"].as_array().unwrap();
    assert!(
        summary.iter().any(|s| s.as_str().unwrap_or("").contains("lower camera")),
        "expected lower camera preference in summary: {summary:?}"
    );
}

#[test]
fn compose_help_covers_every_subcommand() {
    for sub in ["find", "choose", "check", "taste", "from"] {
        let (code, stdout, stderr) = rendom(&["help", "compose", sub]);
        assert_eq!(code, 0, "help compose {sub} failed: {stderr}");
        assert!(stdout.contains(&format!("rendom compose {sub}")), "stdout: {stdout}");
        assert!(stdout.contains("USAGE"));
        assert!(stdout.contains("EXAMPLE"));
    }
    for sub in ["init", "plane", "project", "check", "status"] {
        let (code, stdout, stderr) = rendom(&["help", "compose", "picture", sub]);
        assert_eq!(code, 0, "help compose picture {sub} failed: {stderr}");
        assert!(stdout.contains(&format!("rendom compose picture {sub}")), "stdout: {stdout}");
        assert!(stdout.contains("USAGE"));
    }
}

/// Runs a verbatim `next_cmd` printed by `rendom compose picture ...` and asserts exit code 0.
fn run_printed_next_cmd(cmd_str: &str) {
    let tokens: Vec<&str> = cmd_str.split_whitespace().collect();
    assert_eq!(tokens.first().copied(), Some("rendom"), "next_cmd must start with rendom: {cmd_str}");
    let (code, stdout, stderr) = rendom(&tokens[1..]);
    assert_eq!(
        code, 0,
        "printed next_cmd failed verbatim: `{cmd_str}`\nstdout: {stdout}\nstderr: {stderr}"
    );
}

#[test]
fn compose_picture_gates_failure_examples_and_runnable_next_cmds() {
    let dir = tempfile::tempdir().unwrap();
    let pic = dir.path().join("painting.png");
    let plan_dir = dir.path().join("plan");
    let scene_path = dir.path().join("scene.json");

    // Minimal valid scene for testing verbatim `rendom scene set ... --dry-run` repair commands
    let scene = json!({
        "schema": "rendom.scene/1",
        "name": "pic_test",
        "frame": [16, 9],
        "seed": 1,
        "looks": {
            "clay_solid": { "kind": "material.plain", "values": { "colour": [0.02, 0.02, 0.02], "roughness": 0.9 } },
            "sky": { "kind": "light.sky", "values": { "low": [0.4, 0.4, 0.4], "high": [0.3, 0.3, 0.3], "fill": [0.1, 0.1, 0.1] } }
        },
        "objects": [
            { "name": "ground", "class": "stage", "size": [40, 40, 0.4], "at": [0, 0, -0.2], "look": "clay_solid", "build": { "kind": "plane" } }
        ],
        "shots": [
            { "name": "s1", "from": 0, "to": 2, "camera": { "pos": [0, -10, 1.7], "target": [0, 0, 1.7], "vfov": 42 } }
        ]
    });
    std::fs::write(&scene_path, serde_json::to_string_pretty(&scene).unwrap()).unwrap();

    // Paint a clear reference picture: bright sky top half, dark solid lower half + central arch
    let (w, h) = (320u32, 180u32);
    let mut c = Canvas::new(w, h, [235, 238, 244]).unwrap();
    c.fill_rect(0, 110, w as i32, 70, [24, 26, 30]);      // near ground (y = 61..100 pts)
    c.fill_rect(96, 48, 128, 66, [34, 38, 44]);           // central main mass
    write_sheet_png(&c.into_image().unwrap(), &pic).unwrap();

    // 1. Init with horizon + known height camera inference
    let (code, stdout, stderr) = rendom(&[
        "compose", "picture", "init", pic.to_str().unwrap(),
        "--out", plan_dir.to_str().unwrap(),
        "--horizon-y", "61",
        "--ref-height", "2.0",
        "--ref-span", "35",
        "--scale", "40",
    ]);
    assert_eq!(code, 0, "init failed: {stdout} {stderr}");
    let env: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(env["data"]["gate"], "0:planes");
    assert_eq!(env["data"]["planes_confirmed"], false);
    assert!(plan_dir.join("planes.png").is_file());

    // Gate 0 lock: checking before confirming planes returns not_yet + runnable next_cmd
    let (code, stdout, _) = rendom(&[
        "compose", "picture", "check", plan_dir.to_str().unwrap(),
        "--image", pic.to_str().unwrap(),
    ]);
    assert_eq!(code, 0);
    let locked: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(locked["data"]["verdict"], "not_yet");
    assert_eq!(locked["data"]["gate"], "0:planes");
    let unlock_cmd = locked["data"]["next_cmd"].as_str().unwrap().to_owned();

    // Define clean planes with --add (broad main + thin post) and then execute printed unlock_cmd verbatim!
    let (code, stdout, stderr) = rendom(&[
        "compose", "picture", "plane", plan_dir.to_str().unwrap(),
        "--name", "main",
        "--add", "30,27;70,27;70,63;30,63",
        "--ref-height", "6.0",
    ]);
    assert_eq!(code, 0, "plane edit failed: {stdout} {stderr}");
    let (code, _, _) = rendom(&[
        "compose", "picture", "plane", plan_dir.to_str().unwrap(),
        "--name", "near",
        "--add", "0,61;100,61;100,100;0,100",
    ]);
    assert_eq!(code, 0);
    // Remove auto-proposed `far` if present so our synthetic test planes are exact
    let _ = rendom(&["compose", "picture", "plane", plan_dir.to_str().unwrap(), "--remove", "far"]);

    // Execute the exact printed next_cmd from locked gate 0!
    run_printed_next_cmd(&unlock_cmd);

    // 2. Failure Example #1: Mass/height drift -> returns not_yet + runnable `project` next_cmd
    let drifted = dir.path().join("clay_drifted.png");
    let mut cd = Canvas::new(w, h, [242, 244, 248]).unwrap();
    cd.fill_rect(64, 88, 256, 92, [10, 10, 12]); // too high & left flank missing!
    write_sheet_png(&cd.into_image().unwrap(), &drifted).unwrap();

    let (code, stdout, stderr) = rendom(&[
        "compose", "picture", "check", plan_dir.to_str().unwrap(),
        "--image", drifted.to_str().unwrap(),
        "--scene", scene_path.to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "check drift failed: {stdout} {stderr}");
    let drift_env: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(drift_env["data"]["verdict"], "not_yet");
    assert!(plan_dir.join("overlay.png").is_file());
    let f1_cmd = drift_env["data"]["next_cmd"].as_str().unwrap().to_owned();
    assert!(f1_cmd.contains("compose picture project"), "expected project repair cmd, got: {f1_cmd}");
    run_printed_next_cmd(&f1_cmd);

    // 3. Failure Example #2: Flat clay contrast (grey on grey) -> returns not_yet + runnable `scene set` next_cmd
    let flat_clay = dir.path().join("clay_flat.png");
    let mut cf = Canvas::new(w, h, [132, 134, 136]).unwrap();
    cf.fill_rect(0, 110, w as i32, 70, [112, 114, 116]);
    write_sheet_png(&cf.into_image().unwrap(), &flat_clay).unwrap();

    let (code, stdout, stderr) = rendom(&[
        "compose", "picture", "check", plan_dir.to_str().unwrap(),
        "--image", flat_clay.to_str().unwrap(),
        "--scene", scene_path.to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "check flat failed: {stdout} {stderr}");
    let flat_env: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(flat_env["data"]["verdict"], "not_yet");
    let faults = flat_env["data"]["faults"].as_array().unwrap();
    assert!(
        faults.iter().any(|f| f["code"] == "picture.flat_clay_contrast"),
        "expected flat_clay_contrast fault: {faults:?}"
    );
    let f2_cmd = flat_env["data"]["next_cmd"].as_str().unwrap().to_owned();
    assert!(f2_cmd.contains("rendom scene set"), "expected scene set repair cmd, got: {f2_cmd}");
    run_printed_next_cmd(&f2_cmd);

    // 4. Pass Gate 1:clay using matching backlit dark-on-bright clay -> unlocks Gate 2:four_views
    let good_clay = dir.path().join("clay_good.png");
    let mut cg = Canvas::new(w, h, [248, 250, 252]).unwrap();
    cg.fill_rect(0, 110, w as i32, 70, [8, 8, 10]);
    cg.fill_rect(96, 48, 128, 66, [8, 8, 10]);
    write_sheet_png(&cg.into_image().unwrap(), &good_clay).unwrap();

    let (code, stdout, _) = rendom(&[
        "compose", "picture", "check", plan_dir.to_str().unwrap(),
        "--image", good_clay.to_str().unwrap(),
    ]);
    assert_eq!(code, 0);
    let pass1: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(pass1["data"]["verdict"], "pass", "expected clay pass: {pass1}");
    assert_eq!(pass1["data"]["next_gate"], "2:four_views");

    // 5. Failure Example #3: Stage-set cutout caught on side view -> Gate 3:detail stays locked + runnable next_cmd!
    let empty_side = dir.path().join("side_thin.png");
    let mut cs = Canvas::new(w, h, [248, 250, 252]).unwrap();
    cs.fill_rect(159, 60, 2, 40, [8, 8, 10]); // razor-thin 0.1% paper cutout!
    write_sheet_png(&cs.into_image().unwrap(), &empty_side).unwrap();

    let (code, stdout, _) = rendom(&[
        "compose", "picture", "check", plan_dir.to_str().unwrap(),
        "--image", good_clay.to_str().unwrap(),
        "--side-image", empty_side.to_str().unwrap(),
    ]);
    assert_eq!(code, 0);
    let cut_env: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(cut_env["data"]["verdict"], "not_yet");
    assert_eq!(cut_env["data"]["next_gate"], "2:four_views");
    assert!(plan_dir.join("4views.png").is_file());
    let f3_cmd = cut_env["data"]["next_cmd"].as_str().unwrap().to_owned();
    run_printed_next_cmd(&f3_cmd);

    // 6. Expert `--anyway "reason"` override unlocks gate and writes reason into plan.json
    let (code, stdout, _) = rendom(&[
        "compose", "picture", "check", plan_dir.to_str().unwrap(),
        "--image", good_clay.to_str().unwrap(),
        "--side-image", empty_side.to_str().unwrap(),
        "--anyway", "intentional relief wall for diorama shot",
    ]);
    assert_eq!(code, 0);
    let ov_env: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(ov_env["data"]["verdict"], "pass");
    assert_eq!(ov_env["data"]["next_gate"], "3:detail");

    let (code, stdout, _) = rendom(&["compose", "picture", "status", plan_dir.to_str().unwrap()]);
    assert_eq!(code, 0);
    let st: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(st["data"]["gate"], "3:detail");
    let overrides = st["data"]["overrides"].as_array().unwrap();
    assert_eq!(overrides.len(), 1);
    assert_eq!(overrides[0]["reason"], "intentional relief wall for diorama shot");
}
