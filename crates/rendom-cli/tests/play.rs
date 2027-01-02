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

    // render --video usage and dry-run envelopes (CPU-only).
    let (code, env, _) = run_play(
        &["render", "draft", "--video", "bad.txt", "--range", "0f..4f"],
        dir.path(),
    );
    assert_eq!(code, 2, "{env}");
    assert_eq!(env["error"]["code"], "cli.usage");

    let (code, env, _) = run_play(
        &[
            "render",
            "draft",
            "--video",
            "out.mp4",
            "--range",
            "0f..4f",
            "--dry-run",
        ],
        dir.path(),
    );
    assert_eq!(code, 0, "{env}");
    assert_eq!(env["ok"], true, "{env}");
    assert_eq!(env["data"]["video"], "out.mp4");
    assert_eq!(env["data"]["frame_count"], 4);
    assert!(!dir.path().join("out.mp4").exists());
}

#[test]
#[ignore = "needs a Vulkan card"]
fn play_software_presenter_runs_a_film_without_a_desktop() {
    let dir = tempfile::tempdir().unwrap();
    write_light_scene(dir.path(), 2);
    let out = Command::new(BIN)
        .args(["play", "--quality", "fast_half", "--samples", "1", "--once", "--json"])
        .env("RENDOM_PLAY_SOFTWARE_HZ", "60")
        .env("RENDOM_FRAME_CACHE_DISK_BYTES", "0")
        .current_dir(dir.path())
        .output()
        .expect("run software-paced playback");
    let stderr = String::from_utf8_lossy(&out.stderr);
    let env: Value = serde_json::from_slice(&out.stdout)
        .unwrap_or_else(|error| panic!("{error}: {stderr}"));
    assert!(out.status.success(), "{env}\n{stderr}");
    let data = &env["data"];
    assert_eq!(data["swapchain"], false, "{env}");
    assert_eq!(data["present_mode"], "software", "{env}");
    assert_eq!(data["software_present_hz"], 60, "{env}");
    let shown = data["shown"].as_u64().unwrap();
    let dropped = data["dropped"].as_u64().unwrap();
    assert_eq!(shown + dropped, 48, "{env}");
    assert!(shown >= 47, "{env}");
    assert!(data["max_present_gap_ms"].as_f64().unwrap() < 125.0, "{env}");
}

#[test]
#[ignore = "needs GPU and desktop window"]
fn play_swapchain_validation_zero_errors_and_fast_present() {
    let dir = tempfile::tempdir().unwrap();
    write_light_scene(dir.path(), 2);

    let out = Command::new(BIN)
        .args([
            "play",
            "--shot",
            "main",
            "--quality",
            "clay",
            "--samples",
            "1",
            "--once",
            "--uncapped",
            "--json",
        ])
        .env("RENDOM_VALIDATION", "1")
        .current_dir(dir.path())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("run rendom play with validation");
    let code = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let env: Value = serde_json::from_str(stdout.trim())
        .unwrap_or_else(|e| panic!("invalid JSON ({e}):\nstdout: {stdout}\nstderr: {stderr}"));
    assert_eq!(code, 0, "stderr: {stderr}\nenv: {env}");
    assert_eq!(env["ok"], true, "{env}");
    assert_eq!(env["data"]["swapchain"], true, "{env}");
    assert_eq!(env["data"]["uncapped"], true, "{env}");
    assert_eq!(env["data"]["shown"].as_u64(), Some(48), "{env}");
    assert_eq!(env["data"]["dropped"].as_u64(), Some(0), "{env}");
    let avg_present = env["data"]["avg_present_ms"].as_f64().unwrap();
    println!("play swapchain validation: avg_present_ms={avg_present:.3}");
    assert!(
        avg_present < 1.0,
        "expected avg_present_ms < 1.0 ms, got {avg_present:.3} ms"
    );
    let entries: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(entries.len(), 2, "play must write no files, found {entries:?}");
}

#[test]
#[ignore = "needs GPU and ffmpeg"]
fn render_video_nvenc_48f_verified_by_ffprobe_zero_pngs() {
    let dir = tempfile::tempdir().unwrap();
    write_light_scene(dir.path(), 2);
    let out_mp4 = dir.path().join("out.mp4");

    let (code, env, stderr) = run_play(
        &[
            "render",
            "draft",
            "--scene",
            "scene.json",
            "--range",
            "0f..48f",
            "--samples",
            "2",
            "--video",
            "out.mp4",
            "--json",
        ],
        dir.path(),
    );
    assert_eq!(code, 0, "stderr: {stderr}\nenv: {env}");
    assert_eq!(env["ok"], true, "{env}");
    assert_eq!(env["data"]["frames_written"].as_u64(), Some(48), "{env}");
    assert!(out_mp4.is_file(), "out.mp4 must exist");

    // Verify 0 temp PNGs and 0 .jobs directories written.
    let entries: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(
        entries.iter().all(|f| !f.ends_with(".png") && f != "out" && f != ".jobs"),
        "expected 0 PNGs/out/.jobs, found {entries:?}"
    );
    assert_eq!(entries.len(), 3, "expected scene.json, time.json, out.mp4; got {entries:?}");

    // Verify with ffprobe: 48 frames, H.264, yuv420p, 0 audio streams.
    let probed = rendom_output::probe_video(&out_mp4, None).expect("ffprobe out.mp4");
    assert_eq!(probed.frame_count, 48);
    assert_eq!(probed.codec_name, "h264");
    assert_eq!(probed.pix_fmt, "yuv420p");

    let audio_probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
        ])
        .arg(&out_mp4)
        .output()
        .expect("ffprobe audio check");
    assert!(audio_probe.status.success());
    let audio_streams = String::from_utf8_lossy(&audio_probe.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .count();
    assert_eq!(audio_streams, 0, "expected 0 audio streams");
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
