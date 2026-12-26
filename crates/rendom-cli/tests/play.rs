//! CLI tests for `rendom play`: argument/error envelopes (CPU-only) and live playback, frame
//! dropping, and save-reload (GPU, run when card is free).

use serde_json::Value;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Duration;

const BIN: &str = env!("CARGO_BIN_EXE_rendom");

fn run_play(args: &[&str], dir: &Path) -> (i32, Value, String) {
    let out = Command::new(BIN)
        .args(args)
        .current_dir(dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("run rendom");
    let code = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    let env: Value = serde_json::from_str(stdout.trim())
        .unwrap_or_else(|e| panic!("invalid JSON stdout ({e}):\nstdout: {stdout}\nstderr: {stderr}"));
    (code, env, stderr)
}

fn write_light_scene(dir: &Path, duration_secs: u32) {
    let end_ticks = u64::from(duration_secs) * 48_000;
    let scene = format!(
        r#"{{
  "schema": "rendom.scene/1",
  "name": "play_light",
  "frame": [9, 16],
  "seed": 1,
  "objects": [
    {{"name": "floor", "class": "stage", "size": [30, 30, 0.2], "at": [0, 0, -0.1], "look": "ground", "build": {{"kind": "plane"}}}},
    {{"name": "box", "class": "block", "size": [1.2, 1.2, 1.6], "at": [0, 0.5, 0.8], "look": "paint"}}
  ],
  "looks": {{
    "ground": {{"kind": "material.plain", "values": {{"colour": [0.15, 0.17, 0.2], "roughness": 0.8}}}},
    "paint": {{"kind": "material.plain", "values": {{"colour": [0.7, 0.35, 0.2], "roughness": 0.6}}}},
    "sun": {{"kind": "light.key", "values": {{"direction": [-0.5, -0.6, 0.62], "strength": 2.2}}}},
    "finish": {{"kind": "picture.finish", "values": {{"bounces": 0}}}}
  }},
  "shots": [
    {{"name": "main", "from": 0, "to": {duration_secs}, "shutter": 0, "camera": [
      {{"at": 0, "pos": [0, -7, 2.0], "target": [0, 0.5, 0.8], "vfov": 36}},
      {{"at": {duration_secs}, "pos": [1.5, -6.5, 2.2], "target": [0, 0.5, 0.8], "vfov": 36}}
    ]}}
  ]
}}"#
    );
    let time = format!(
        r#"{{"rate": [24, 1], "end": {end_ticks}, "strikes": {{"beat": 24000}}}}"#
    );
    std::fs::write(dir.join("scene.json"), scene).unwrap();
    std::fs::write(dir.join("time.json"), time).unwrap();
}

#[test]
fn play_usage_and_errors_return_envelopes_without_gpu() {
    let dir = tempfile::tempdir().unwrap();
    write_light_scene(dir.path(), 2);

    let (code, env, _) = run_play(&["play", "--bogus"], dir.path());
    assert_eq!(code, 2, "{env}");
    assert_eq!(env["error"]["code"], "cli.usage");

    let (code, env, _) = run_play(&["play", "--samples", "0"], dir.path());
    assert_eq!(code, 2, "{env}");
    assert_eq!(env["error"]["code"], "cli.usage");

    let (code, env, _) = run_play(&["play", "--seconds", "-1"], dir.path());
    assert_eq!(code, 2, "{env}");
    assert_eq!(env["error"]["code"], "cli.usage");

    let (code, env, _) = run_play(&["play", "--shot", "nonexistent"], dir.path());
    assert_eq!(code, 3, "{env}");
    assert_eq!(env["error"]["code"], "scene.unknown_shot");
    assert!(
        env["error"]["message"].as_str().unwrap().contains("main"),
        "{env}"
    );

    let (code, env, _) = run_play(&["play", "--scene", "missing.json"], dir.path());
    assert_eq!(code, 3, "{env}");
    assert_eq!(env["error"]["code"], "scene.missing");

    // Help and guide looking both mention play.
    let help = Command::new(BIN).args(["help", "play"]).output().unwrap();
    assert!(help.status.success());
    let help_text = String::from_utf8_lossy(&help.stdout);
    assert!(help_text.contains("rendom play"), "{help_text}");

    let guide = Command::new(BIN).args(["guide", "looking"]).output().unwrap();
    assert!(guide.status.success());
    let guide_text = String::from_utf8_lossy(&guide.stdout);
    assert!(guide_text.contains("rendom play"), "{guide_text}");
}

#[test]
#[ignore = "needs GPU and desktop window"]
fn play_light_scene_at_24_fps_over_10_seconds_writes_no_files() {
    let dir = tempfile::tempdir().unwrap();
    write_light_scene(dir.path(), 10);

    let (code, env, stderr) = run_play(
        &[
            "play",
            "--shot",
            "main",
            "--quality",
            "clay",
            "--samples",
            "2",
            "--seconds",
            "10",
            "--json",
        ],
        dir.path(),
    );
    assert_eq!(code, 0, "stderr: {stderr}\nenv: {env}");
    assert_eq!(env["ok"], true, "{env}");
    let shown = env["data"]["shown"].as_u64().unwrap();
    let dropped = env["data"]["dropped"].as_u64().unwrap();
    let shown_fps = env["data"]["shown_fps"].as_f64().unwrap();
    let wall_ms = env["data"]["wall_ms"].as_f64().unwrap();
    println!("play 10s light: shown={shown} dropped={dropped} shown_fps={shown_fps:.2} wall_ms={wall_ms:.1}");
    assert!(shown >= 225, "expected ~240 shown frames, got {shown} (dropped {dropped})");
    assert!(shown_fps >= 22.5 && shown_fps <= 25.0, "shown_fps={shown_fps:.2}");
    assert!((9_500.0..=11_000.0).contains(&wall_ms), "wall_ms={wall_ms:.1}");
    // Verify zero output files created.
    let entries: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(entries.len(), 2, "play must write no files, found {entries:?}");
}

#[test]
#[ignore = "needs GPU and desktop window"]
fn play_slow_scene_drops_frames_and_ends_at_film_time() {
    let dir = tempfile::tempdir().unwrap();
    write_light_scene(dir.path(), 2);

    // 1080x1920 at 64 samples takes longer than 41.7 ms/frame, forcing drops.
    let (code, env, stderr) = run_play(
        &[
            "play",
            "--shot",
            "main",
            "--quality",
            "final",
            "--samples",
            "64",
            "--once",
            "--json",
        ],
        dir.path(),
    );
    assert_eq!(code, 0, "stderr: {stderr}\nenv: {env}");
    assert_eq!(env["ok"], true, "{env}");
    let shown = env["data"]["shown"].as_u64().unwrap();
    let dropped = env["data"]["dropped"].as_u64().unwrap();
    let wall_ms = env["data"]["wall_ms"].as_f64().unwrap();
    println!("play 2s slow: shown={shown} dropped={dropped} wall_ms={wall_ms:.1}");
    assert!(dropped > 0, "expected dropped frames on heavy scene, got 0 (shown={shown}, wall_ms={wall_ms:.1})");
    assert!(shown + dropped >= 46, "expected ~48 film slots, got {}", shown + dropped);
    assert!(
        wall_ms < 3_500.0,
        "slow shot ran slower than film time: wall_ms={wall_ms:.1}"
    );
}

#[test]
#[ignore = "needs GPU and desktop window"]
fn play_follows_save_without_new_start() {
    let dir = tempfile::tempdir().unwrap();
    write_light_scene(dir.path(), 4);

    let child = Command::new(BIN)
        .args([
            "play",
            "--shot",
            "main",
            "--quality",
            "clay",
            "--samples",
            "2",
            "--seconds",
            "3",
            "--json",
        ])
        .current_dir(dir.path())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn play");

    std::thread::sleep(Duration::from_millis(900));
    let scene_path = dir.path().join("scene.json");
    let text = std::fs::read_to_string(&scene_path).unwrap();
    std::fs::write(&scene_path, text.replacen("\"seed\": 1", "\"seed\": 2", 1)).unwrap();

    let out = child.wait_with_output().expect("wait play");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "stderr: {stderr}\nstdout: {stdout}");
    let env: Value = serde_json::from_str(stdout.trim()).unwrap();
    assert_eq!(env["ok"], true, "{env}");
    let reloads = env["data"]["reloads"].as_u64().unwrap();
    assert!(reloads >= 1, "expected >= 1 reload after save, got {reloads}\nstderr: {stderr}");
}
