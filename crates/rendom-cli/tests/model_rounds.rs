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
    assert_eq!(v["data"]["stop"], "goal");
    assert!(goal_dir.join("sheet.png").is_file());
    assert!(goal_dir.join("A.glb").is_file());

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
