//! Focused integration tests for model rounds: try, mix, edit, recall, tune, turn, and serve --model.

use rendom_mesh::{Corner, Material, Mesh, Part};
use serde_json::Value;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use tempfile::TempDir;

/// Closed subdivided unit box (6 faces, each divided into `sub x sub x 2` triangles).
fn subdivided_box(sub: usize) -> Mesh {
    let mut corners = Vec::new();
    let mut triangles = Vec::new();
    let faces: [([f32; 3], [f32; 3], [f32; 3], [f32; 3]); 6] = [
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.5]),
        ([0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -0.5]),
        ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.5, 0.0, 0.0]),
        ([-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-0.5, 0.0, 0.0]),
        ([0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.5, 0.0]),
        ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -0.5, 0.0]),
    ];
    for (normal, u, v, center) in faces {
        let base = corners.len() as u32;
        for j in 0..=sub {
            let fy = j as f32 / sub as f32 - 0.5;
            for i in 0..=sub {
                let fx = i as f32 / sub as f32 - 0.5;
                let place = std::array::from_fn(|k| center[k] + fx * u[k] + fy * v[k]);
                corners.push(Corner {
                    place,
                    normal,
                    uv: [i as f32 / sub as f32, j as f32 / sub as f32],
                    colour: [1.0; 4],
                    ..Corner::default()
                });
            }
        }
        let stride = (sub + 1) as u32;
        for j in 0..sub as u32 {
            for i in 0..sub as u32 {
                let a = base + j * stride + i;
                let b = a + 1;
                let c = a + stride;
                let d = c + 1;
                triangles.push([a, b, d]);
                triangles.push([a, d, c]);
            }
        }
    }
    Mesh {
        bounds: [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        corners,
        triangles: triangles.clone(),
        parts: vec![Part {
            first: 0,
            count: triangles.len() as u32,
            material: 0,
            node: "box".into(),
            cut: false,
        }],
        materials: vec![Material::default()],
        pictures: Vec::new(),
        moments: Vec::new(),
        patterns: Vec::new(),
        skeleton: None,
        foliage: None,
        ignored: Vec::new(),
    }
}

/// Closed UV sphere with smooth normals (no hard razor edges, no flat stars).
fn subdivided_sphere(seg_u: usize, seg_v: usize, radius: f32) -> Mesh {
    let mut corners = Vec::new();
    let mut triangles = Vec::new();
    corners.push(Corner {
        place: [0.0, 0.0, radius],
        normal: [0.0, 0.0, 1.0],
        colour: [1.0; 4],
        ..Corner::default()
    });
    for iv in 1..seg_v {
        let theta = std::f32::consts::PI * iv as f32 / seg_v as f32;
        let (st, ct) = theta.sin_cos();
        for iu in 0..seg_u {
            let phi = 2.0 * std::f32::consts::PI * iu as f32 / seg_u as f32;
            let (sp, cp) = phi.sin_cos();
            let n = [st * cp, st * sp, ct];
            corners.push(Corner {
                place: n.map(|v| v * radius),
                normal: n,
                colour: [1.0; 4],
                ..Corner::default()
            });
        }
    }
    let south = corners.len() as u32;
    corners.push(Corner {
        place: [0.0, 0.0, -radius],
        normal: [0.0, 0.0, -1.0],
        colour: [1.0; 4],
        ..Corner::default()
    });
    let ring = |iv: usize, iu: usize| -> u32 { 1 + ((iv - 1) * seg_u + (iu % seg_u)) as u32 };
    for iu in 0..seg_u {
        triangles.push([0, ring(1, iu), ring(1, iu + 1)]);
        triangles.push([south, ring(seg_v - 1, iu + 1), ring(seg_v - 1, iu)]);
    }
    for iv in 1..seg_v - 1 {
        for iu in 0..seg_u {
            let a = ring(iv, iu);
            let b = ring(iv, iu + 1);
            let c = ring(iv + 1, iu);
            let d = ring(iv + 1, iu + 1);
            triangles.push([a, c, d]);
            triangles.push([a, d, b]);
        }
    }
    Mesh {
        bounds: [[-radius; 3], [radius; 3]],
        corners,
        triangles: triangles.clone(),
        parts: vec![Part {
            first: 0,
            count: triangles.len() as u32,
            material: 0,
            node: "sphere".into(),
            cut: false,
        }],
        materials: vec![Material::default()],
        pictures: Vec::new(),
        moments: Vec::new(),
        patterns: Vec::new(),
        skeleton: None,
        foliage: None,
        ignored: Vec::new(),
    }
}

fn run_json(args: &[&str]) -> (i32, Value, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_rendom"))
        .args(args)
        .stdin(Stdio::null())
        .output()
        .expect("run rendom");
    let code = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8(out.stdout).expect("utf8 stdout");
    let stderr = String::from_utf8(out.stderr).expect("utf8 stderr");
    let val: Value = serde_json::from_str(stdout.trim()).unwrap_or_else(|e| {
        panic!("invalid JSON (exit {code}): {e}\nstdout:\n{stdout}\nstderr:\n{stderr}")
    });
    (code, val, stderr)
}

fn write_heavy(dir: &Path) -> std::path::PathBuf {
    let path = dir.join("box_heavy.glb");
    let mesh = subdivided_box(4); // 6 * 4 * 4 * 2 = 192 triangles, 6 clean flat regions
    rendom_model::write(&path, &mesh).expect("write heavy glb");
    path
}

#[test]
fn try_is_deterministic_and_reports_regions() {
    let tmp = TempDir::new().unwrap();
    let heavy = write_heavy(tmp.path());
    let out1 = tmp.path().join("try1");
    let out2 = tmp.path().join("try2");

    let (c1, v1, _) = run_json(&[
        "model",
        "try",
        heavy.to_str().unwrap(),
        "--ways",
        "source,light:60,mixed:3",
        "--cpu",
        "--out",
        out1.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(c1, 0, "try1 failed: {v1}");
    assert_eq!(v1["ok"], true);
    assert!(v1["data"]["regions"].as_u64().unwrap_or(0) >= 6);

    let (c2, v2, _) = run_json(&[
        "model",
        "try",
        heavy.to_str().unwrap(),
        "--ways",
        "source,light:60,mixed:3",
        "--cpu",
        "--out",
        out2.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(c2, 0, "try2 failed: {v2}");
    assert_eq!(
        std::fs::read(out1.join("sheet.png")).unwrap(),
        std::fs::read(out2.join("sheet.png")).unwrap(),
        "same inputs must produce the exact same sheet PNG"
    );
    assert_eq!(
        std::fs::read(out1.join("B.glb")).unwrap(),
        std::fs::read(out2.join("B.glb")).unwrap(),
        "same inputs must produce the exact same candidate mesh"
    );
}

#[test]
fn mix_stays_closed_and_edit_recall_restores_byte_for_byte() {
    let tmp = TempDir::new().unwrap();
    let heavy = write_heavy(tmp.path());
    let try_dir = tmp.path().join("try1");
    let (c, v, _) = run_json(&[
        "model",
        "try",
        heavy.to_str().unwrap(),
        "--ways",
        "source,light:60,mixed:3",
        "--cpu",
        "--out",
        try_dir.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(c, 0, "try failed: {v}");

    // Mix using region ID, custom --name persistence, AND picture box selector
    let mix_dir = tmp.path().join("mix1");
    let (c, v, _) = run_json(&[
        "model",
        "mix",
        try_dir.to_str().unwrap(),
        "--take",
        "A",
        "--name",
        "r1=top_face",
        "--region",
        "top_face=flat",
        "--region",
        "B:25,25,75,75=relax:2",
        "--cpu",
        "--out",
        mix_dir.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(c, 0, "mix failed: {v}");
    let mixed = rendom_model::read(&mix_dir.join("current.glb")).unwrap();
    let report = rendom_model::check(&mixed, 2048);
    assert!(
        report.closed && report.boundary_edges == 0 && report.non_manifold_edges == 0,
        "mixed mesh must stay closed with shared borders: {report:?}"
    );
    let round1_bytes = std::fs::read(mix_dir.join("history/0001.glb")).unwrap();

    // Edit in-place using the persisted custom region name (`top_face`) to create round 2
    let (c, v, _) = run_json(&[
        "model",
        "edit",
        mix_dir.to_str().unwrap(),
        "--do",
        "flat top_face; relax r2 2",
        "--cpu",
        "--json",
    ]);
    assert_eq!(c, 0, "edit round 2 failed: {v}");
    assert_eq!(v["data"]["round"], 2);
    let edited = rendom_model::read(&mix_dir.join("current.glb")).unwrap();
    assert!(rendom_model::check(&edited, 2048).closed);

    // Branch from round 1 into a new folder
    let branch_dir = tmp.path().join("branch1");
    let (c, v, _) = run_json(&[
        "model",
        "edit",
        mix_dir.to_str().unwrap(),
        "--from",
        "1",
        "--do",
        "keep r1; flat r2",
        "--cpu",
        "--out",
        branch_dir.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(c, 0, "branch failed: {v}");
    assert_eq!(v["data"]["parent"], 1);

    // Recall round 1 byte-for-byte from both main folder and branch
    let recalled = tmp.path().join("recalled_r1.glb");
    let (c, v, _) = run_json(&[
        "model",
        "recall",
        mix_dir.to_str().unwrap(),
        "--round",
        "1",
        "--out",
        recalled.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(c, 0, "recall failed: {v}");
    assert_eq!(std::fs::read(&recalled).unwrap(), round1_bytes);

    let recalled_branch = tmp.path().join("recalled_branch_r1.glb");
    let (c, _, _) = run_json(&[
        "model",
        "recall",
        branch_dir.to_str().unwrap(),
        "--round",
        "1",
        "--out",
        recalled_branch.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(c, 0);
    assert_eq!(std::fs::read(&recalled_branch).unwrap(), round1_bytes);

    // Unsupported `loops` is honestly refused
    let (c, v, _) = run_json(&[
        "model",
        "edit",
        mix_dir.to_str().unwrap(),
        "--do",
        "loops r1 12",
        "--cpu",
        "--json",
    ]);
    assert_ne!(c, 0);
    assert_eq!(v["ok"], false);
}

#[test]
fn tune_stops_at_goal_and_at_time() {
    let tmp = TempDir::new().unwrap();
    let heavy = write_heavy(tmp.path());

    let goal_dir = tmp.path().join("tune_goal");
    let (c, v, _) = run_json(&[
        "model",
        "tune",
        heavy.to_str().unwrap(),
        "--goal",
        "triangles<100, error<10mm",
        "--seconds",
        "30",
        "--cpu",
        "--out",
        goal_dir.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(c, 0, "tune goal failed: {v}");
    // A razor-edged box with no bevel must never be accepted as "goal" by the built-in quality rules.
    assert_eq!(v["data"]["stop"], "not good enough");
    assert!(goal_dir.join("sheet.png").is_file());
    assert!(goal_dir.join("A.glb").is_file());
    assert_eq!(v["data"]["ways"][0]["verdict"]["accepted"], false);
    assert!(
        v["next"][0]
            .as_str()
            .unwrap_or_default()
            .contains("parts"),
        "rejected faceted tune must suggest building from parts: {v}"
    );

    // A smooth closed sphere with bevel-free curvature meets quality rules and stops at "goal".
    let sphere_path = tmp.path().join("sphere_heavy.glb");
    let sphere = subdivided_sphere(18, 12, 0.5);
    rendom_model::write(&sphere_path, &sphere).unwrap();
    let sphere_goal_dir = tmp.path().join("tune_sphere_goal");
    let (c, v, _) = run_json(&[
        "model",
        "tune",
        sphere_path.to_str().unwrap(),
        "--goal",
        "triangles<600, error<25mm",
        "--seconds",
        "30",
        "--cpu",
        "--out",
        sphere_goal_dir.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(c, 0, "tune sphere goal failed: {v}");
    assert_eq!(v["data"]["stop"], "goal");
    assert_eq!(v["data"]["ways"][0]["verdict"]["accepted"], true, "way 0 verdict: {}", v["data"]["ways"][0]);

    let time_dir = tmp.path().join("tune_time");
    let (c, v, _) = run_json(&[
        "model",
        "tune",
        heavy.to_str().unwrap(),
        "--goal",
        "triangles<10, error<0.01mm, no stars",
        "--seconds",
        "0",
        "--cpu",
        "--out",
        time_dir.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(c, 0, "tune time failed: {v}");
    assert_eq!(v["data"]["stop"], "time");
    assert!(time_dir.join("sheet.png").is_file());
}

#[test]
fn turn_and_warm_serve_work_end_to_end() {
    let tmp = TempDir::new().unwrap();
    let heavy = write_heavy(tmp.path());
    let serve_try = tmp.path().join("serve_try");
    let serve_mix = tmp.path().join("serve_mix");
    let serve_turn = tmp.path().join("serve_turn");

    let mut child = Command::new(env!("CARGO_BIN_EXE_rendom"))
        .args(["serve", "--model", heavy.to_str().unwrap(), "--cpu"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn rendom serve --model");

    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(
            stdin,
            "{}",
            serde_json::json!({
                "model": ["try", "--ways", "source,light:60", "--out", serve_try.to_str().unwrap()]
            })
        )
        .unwrap();
        writeln!(
            stdin,
            "{}",
            serde_json::json!({
                "model": ["mix", serve_try.to_str().unwrap(), "--take", "A", "--region", "r1=flat", "--out", serve_mix.to_str().unwrap()]
            })
        )
        .unwrap();
        writeln!(
            stdin,
            "{}",
            serde_json::json!({
                "model": ["turn", serve_mix.join("current.glb").to_str().unwrap(), "--out", serve_turn.to_str().unwrap()]
            })
        )
        .unwrap();
        writeln!(stdin, r#"{{"quit":true}}"#).unwrap();
    }

    let out = child.wait_with_output().expect("wait serve");
    let stdout = String::from_utf8(out.stdout).unwrap();
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(out.status.success(), "serve failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");

    let lines: Vec<Value> = stdout
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("valid json line"))
        .collect();
    assert_eq!(lines.len(), 5, "expected ready + 3 requests + quit: {lines:#?}");
    assert_eq!(lines[0]["data"]["ready"], true);
    assert_eq!(lines[1]["ok"], true);
    assert_eq!(lines[1]["data"]["warm"], true);
    assert_eq!(lines[2]["ok"], true);
    assert_eq!(lines[3]["ok"], true);
    assert!(serve_turn.join("sheet.png").is_file());
    assert!(serve_turn.join("turn.mp4").is_file());
    assert_eq!(lines[4]["data"]["quit"], true);
}

#[test]
fn parts_try_edit_and_recall_work_with_zero_stars() {
    let tmp = TempDir::new().unwrap();
    let spec_path = tmp.path().join("chair.parts.json");
    std::fs::write(
        &spec_path,
        r#"{
          "name": "chair",
          "uv_size": 512,
          "parts": [
            {"name": "seat", "primitive": {"kind": "board", "size_m": [0.5, 0.5, 0.06]}, "at_m": [0, 0, 0.45], "bevel_mm": 4.0, "bevel_segments": 2},
            {"name": "leg_fl", "primitive": {"kind": "board", "size_m": [0.05, 0.05, 0.45]}, "at_m": [-0.2, -0.2, 0.225], "bevel_mm": 3.0, "bevel_segments": 2, "mirror": ["x", "y"]},
            {"name": "back_slat", "primitive": {"kind": "board", "size_m": [0.46, 0.04, 0.42]}, "at_m": [0, 0.22, 0.70], "bevel_mm": 4.0, "bevel_segments": 2}
          ]
        }"#,
    )
    .unwrap();

    let try_dir = tmp.path().join("parts_try");
    let (c, v, _) = run_json(&[
        "model",
        "try",
        spec_path.to_str().unwrap(),
        "--ways",
        "base,bevel:6mm,seg:1,wear:2mm",
        "--cpu",
        "--out",
        try_dir.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(c, 0, "parts try failed: {v}");
    assert_eq!(v["ok"], true);
    assert!(try_dir.join("sheet.png").is_file());
    assert!(try_dir.join("A.parts.json").is_file());
    assert_eq!(v["data"]["ways"][0]["verdict"]["accepted"], true, "way 0 verdict: {}", v["data"]["ways"][0]);
    assert_eq!(v["data"]["ways"][0]["metrics"]["stars"], 0);

    let edit_dir = tmp.path().join("parts_edit");
    let (c, v, _) = run_json(&[
        "model",
        "edit",
        spec_path.to_str().unwrap(),
        "--do",
        "seat bevel 6mm; legs taper 0.9; back lean 6deg",
        "--cpu",
        "--out",
        edit_dir.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(c, 0, "parts edit failed: {v}");
    assert_eq!(v["data"]["verdict"]["accepted"], true);
    assert_eq!(v["data"]["after"]["stars"], 0);
    let edited = rendom_model::read(&edit_dir.join("current.glb")).unwrap();
    let chk = rendom_model::check(&edited, 512);
    assert!(chk.closed, "edited parts mesh must be closed: {chk:?}");
    let r1_bytes = std::fs::read(edit_dir.join("history/0001.glb")).unwrap();

    // Round 2 in-place edit, then recall round 1 byte-for-byte.
    let (c, v, _) = run_json(&[
        "model",
        "edit",
        edit_dir.to_str().unwrap(),
        "--do",
        "seat bevel 8mm",
        "--cpu",
        "--json",
    ]);
    assert_eq!(c, 0, "parts edit r2 failed: {v}");
    assert_eq!(v["data"]["round"], 2);

    let recalled = tmp.path().join("parts_r1.glb");
    let (c, _, _) = run_json(&[
        "model",
        "recall",
        edit_dir.to_str().unwrap(),
        "--round",
        "1",
        "--out",
        recalled.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(c, 0);
    assert_eq!(std::fs::read(&recalled).unwrap(), r1_bytes);
}

#[test]
fn face_fights_and_shallow_pokes_are_rejected_and_cured() {
    let tmp = TempDir::new().unwrap();

    // 1. Two parts sharing the exact same +X plane (coplanar z-fighting).
    let fight_spec = tmp.path().join("fight.parts.json");
    std::fs::write(
        &fight_spec,
        r#"{
          "name": "fight_demo",
          "uv_size": 512,
          "parts": [
            {"name": "block_a", "primitive": {"kind": "board", "size_m": [0.40, 0.40, 0.20]}, "at_m": [0.0, 0.0, 0.10], "bevel_mm": 10.0, "bevel_segments": 2},
            {"name": "block_b", "primitive": {"kind": "board", "size_m": [0.20, 0.20, 0.40]}, "at_m": [0.10, 0.0, 0.30], "bevel_mm": 10.0, "bevel_segments": 2}
          ]
        }"#,
    )
    .unwrap();

    // Verify `try` rejects the coplanar fight and reports part names, spot, area and cure.
    let try_dir = tmp.path().join("fight_try");
    let (c, v, _) = run_json(&[
        "model",
        "try",
        fight_spec.to_str().unwrap(),
        "--ways",
        "base",
        "--cpu",
        "--out",
        try_dir.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(c, 0, "fight try failed: {v}");
    let way = &v["data"]["ways"][0];
    assert_eq!(way["verdict"]["accepted"], false, "coplanar faces must be rejected: {way}");
    let summary = way["verdict"]["summary"].as_str().unwrap_or("");
    assert!(
        summary.contains("faces of block_a and block_b fight at"),
        "expected coplanar fight summary, got: {summary}"
    );
    assert!(
        way["face_fights"][0]["area_cm2"].as_f64().unwrap_or(0.0) > 10.0,
        "expected positive overlap area: {}",
        way["face_fights"]
    );

    // Verify `check` also rejects the GLB with the same rule and cure.
    let (c, chk, _) = run_json(&[
        "model",
        "check",
        try_dir.join("A.glb").to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(c, 0, "check failed: {chk}");
    assert_eq!(chk["data"]["verdict"]["accepted"], false);
    assert!(!chk["data"]["face_fights"].as_array().unwrap().is_empty());

    // 2. Move block_b by 4 mm inward -> triggers shallow poke (block_a overhangs block_b by 4 mm < 10 mm bevel).
    let poke_dir = tmp.path().join("poke_edit");
    let (c, v, _) = run_json(&[
        "model",
        "edit",
        fight_spec.to_str().unwrap(),
        "--do",
        "block_b move -0.004,0,0",
        "--cpu",
        "--out",
        poke_dir.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(c, 0, "poke edit failed: {v}");
    assert_eq!(
        v["data"]["verdict"]["accepted"], false,
        "shallow bevel protrusion must be rejected: {v}"
    );
    let poke_summary = v["data"]["verdict"]["summary"].as_str().unwrap_or("");
    assert!(
        poke_summary.contains("sticks out through"),
        "expected shallow poke reason, got: {poke_summary}"
    );
    assert!(
        !v["data"]["verdict"]["cures"].as_array().unwrap().is_empty(),
        "edit must return a concrete cure: {v}"
    );

    // 3. Center block_b cleanly inside block_a (100 mm shelf >> 10 mm bevel) -> accepted & zero red slivers!
    let clean_dir = tmp.path().join("clean_edit");
    let (c, v, _) = run_json(&[
        "model",
        "edit",
        fight_spec.to_str().unwrap(),
        "--do",
        "block_b at 0,0,0.30",
        "--cpu",
        "--out",
        clean_dir.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(c, 0, "clean edit failed: {v}");
    assert_eq!(
        v["data"]["verdict"]["accepted"], true,
        "cleanly seated parts must be accepted: {v}"
    );
    assert!(v["data"]["face_fights"].as_array().unwrap().is_empty());

    // Verify clean flat + bevelled parts have ZERO red bad-sliver pixels in the quality panel.
    let clean_mesh = rendom_model::read(&clean_dir.join("current.glb")).unwrap();
    let reference = rendom_model::RoundReference::new(&clean_mesh).unwrap();
    let preview = reference.inspect(&clean_mesh, &clean_mesh).unwrap();
    let red_slivers = preview
        .quality
        .iter()
        .filter(|&&p| p == [216, 79, 74])
        .count();
    assert_eq!(
        red_slivers, 0,
        "clean bevelled boards must have zero red sliver pixels on the quality panel"
    );
}
