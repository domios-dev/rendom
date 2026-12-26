use crate::{FIXTURE, copy_fixture, patch_file, run_rendom};
use rendom_output::read_png;
use serde_json::Value;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Command, Stdio};

fn scene_str(dir: &Path) -> String {
    dir.join("scene.json").to_string_lossy().into_owned()
}

fn dir_str(dir: &Path) -> String {
    dir.to_string_lossy().into_owned()
}

#[test]
fn frame_loop_has_no_fixed_sleep() {
    let src = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/commands/render.rs"
    ))
    .expect("read render.rs");
    assert!(
        !src.contains("thread::sleep") && !src.contains("sleep("),
        "fixed sleep found in render.rs frame loop"
    );
}

#[test]
fn render_dry_run_changes_no_files_and_errors_return_envelopes() {
    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path().join("never_created");
    let scene = scene_str(Path::new(FIXTURE));
    let out_s = dir_str(&out);

    let ans = run_rendom(&[
        "render",
        "draft",
        "--scene",
        &scene,
        "--range",
        "0f..8f",
        "--out",
        &out_s,
        "--dry-run",
        "--json",
    ]);
    assert_eq!(ans.code, 0, "{}", ans.envelope);
    assert_eq!(ans.envelope["ok"], true);
    assert_eq!(ans.envelope["command"], "render draft");
    assert_eq!(ans.envelope["data"]["dry_run"], true);
    assert_eq!(ans.envelope["data"]["frame_count"], 8);
    assert_eq!(ans.envelope["data"]["time_from_default"], true);
    assert!(
        ans.envelope["data"]["time_note"]
            .as_str()
            .unwrap()
            .contains("time.json")
    );
    assert!(!out.exists(), "--dry-run must not create output directory");

    // Usage and not-found error envelopes + exit codes.
    // Without --scene in a folder with no scene.json, defaults to scene.json -> scene.missing (exit 3).
    let no_default_scene = run_rendom(&["render", "draft", "--json"]);
    assert_eq!(no_default_scene.code, 3, "{}", no_default_scene.envelope);
    assert_eq!(no_default_scene.envelope["error"]["code"], "scene.missing");

    let bad = run_rendom(&["render", "draft", "--bogus", "--json"]);
    assert_eq!(bad.code, 2, "{}", bad.envelope);
    assert_eq!(bad.envelope["error"]["code"], "cli.usage");

    let bad_mode = run_rendom(&["render", "draft", "--scene", &scene, "--mode", "turbo"]);
    assert_eq!(bad_mode.code, 2, "{}", bad_mode.envelope);
    assert_eq!(bad_mode.envelope["error"]["code"], "cli.usage");

    let bad_range = run_rendom(&["render", "draft", "--scene", &scene, "--range", "10f..5f"]);
    assert_eq!(bad_range.code, 2, "{}", bad_range.envelope);
    assert_eq!(bad_range.envelope["error"]["code"], "cli.usage");

    let outside = run_rendom(&["render", "draft", "--scene", &scene, "--range", "0f..999f"]);
    assert_eq!(outside.code, 3, "{}", outside.envelope);
    assert_eq!(outside.envelope["error"]["code"], "clock.outside");

    let missing_scene = run_rendom(&["render", "draft", "--scene", "does_not_exist.json"]);
    assert_eq!(missing_scene.code, 3, "{}", missing_scene.envelope);
    assert_eq!(missing_scene.envelope["error"]["code"], "scene.missing");
}

#[test]
fn kill_by_exact_pid_halfway_resumes_exact_missing_frames_with_identical_pixels() {
    let tmp = tempfile::tempdir().unwrap();
    let ref_out = tmp.path().join("undisturbed");
    let kill_out = tmp.path().join("killed");
    let scene = scene_str(Path::new(FIXTURE));
    let ref_s = dir_str(&ref_out);
    let kill_s = dir_str(&kill_out);
    let frame_count: u32 = 32;
    let range = format!("0f..{frame_count}f");

    // 1. Undisturbed baseline run.
    let baseline = run_rendom(&[
        "render", "draft", "--scene", &scene, "--range", &range, "--out", &ref_s, "--json",
    ]);
    assert_eq!(baseline.code, 0, "{}", baseline.envelope);
    assert_eq!(baseline.envelope["data"]["drawn_by_this_worker"], frame_count);
    let idle_share = baseline.envelope["data"]["gpu_idle_share"]
        .as_f64()
        .expect("gpu_idle_share");
    assert!(
        (0.0..=1.0).contains(&idle_share),
        "gpu_idle_share out of range: {idle_share}"
    );
    assert!(
        baseline.envelope["data"]["gpu_ms"].as_f64().unwrap() > 0.0,
        "gpu_ms must be positive"
    );

    // 2. Spawn render child, wait until 4 frames commit on stderr, then kill by exact PID.
    let bin = env!("CARGO_BIN_EXE_rendom");
    let mut child = Command::new(bin)
        .args([
            "render", "draft", "--scene", &scene, "--range", &range, "--out", &kill_s, "--json",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn child render");

    let stderr = child.stderr.take().expect("child stderr");
    let reader = BufReader::new(stderr);
    let mut seen_done = 0u32;
    let mut killed = false;
    for line in reader.lines() {
        let Ok(line) = line else { break };
        if line.contains("frame ") && line.contains(" done (") {
            seen_done += 1;
            if seen_done >= 4 {
                // by its handle: a program started for it (taskkill) takes longer than the frames that are left
                child.kill().expect("kill the render");
                killed = true;
                break;
            }
        }
    }
    let _status = child.wait().expect("wait killed child");
    assert!(killed, "child finished too quickly before reaching 4 frames");

    // 3. Check job status after hard kill: done > 0, open > 0, no half-written PNGs.
    let status = run_rendom(&["job", "status", "--out", &kill_s, "--json"]);
    assert_eq!(status.code, 0, "{}", status.envelope);
    let done_before = status.envelope["data"]["progress"]["done"].as_u64().unwrap();
    let total_before = status.envelope["data"]["progress"]["total"].as_u64().unwrap();
    assert_eq!(total_before, u64::from(frame_count));
    assert!(
        done_before >= 1 && done_before < u64::from(frame_count),
        "expected partial completion after kill, got done={done_before}/{total_before}"
    );

    // Every existing final-named PNG on disk must decode cleanly (never half-written).
    for f in 0..frame_count {
        let p = kill_out.join(format!("f_{f:05}.png"));
        if p.exists() {
            read_png(&p).unwrap_or_else(|e| panic!("corrupt final PNG {}: {e}", p.display()));
        }
    }

    // 4. Resume with the exact same command: must draw ONLY the missing frames.
    let expected_missing = u64::from(frame_count) - done_before;
    let resumed = run_rendom(&[
        "render", "draft", "--scene", &scene, "--range", &range, "--out", &kill_s, "--json",
    ]);
    assert_eq!(resumed.code, 0, "{}", resumed.envelope);
    assert_eq!(
        resumed.envelope["data"]["plan"]["up_to_date"].as_u64().unwrap(),
        done_before,
        "{}",
        resumed.envelope
    );
    assert_eq!(
        resumed.envelope["data"]["plan"]["missing_count"].as_u64().unwrap(),
        expected_missing,
        "{}",
        resumed.envelope
    );
    assert_eq!(
        resumed.envelope["data"]["drawn_by_this_worker"].as_u64().unwrap(),
        expected_missing,
        "{}",
        resumed.envelope
    );

    // 5. Decoded pixels of every frame must match the undisturbed run bit for bit.
    for f in 0..frame_count {
        let a = read_png(&ref_out.join(format!("f_{f:05}.png"))).expect("read ref png");
        let b = read_png(&kill_out.join(format!("f_{f:05}.png"))).expect("read resumed png");
        assert!(a == b, "frame {f} pixels differ between undisturbed and kill+resume runs");
    }
}

#[test]
fn scene_strike_and_shader_changes_invalidate_all_frames_and_repeat_draws_nothing() {
    let fixture = copy_fixture();
    let out = fixture.path().join("out");
    let scene = scene_str(fixture.path());
    let out_s = dir_str(&out);
    let range = "0f..4f";

    // Initial render draws all 4 frames.
    let first = run_rendom(&[
        "render", "draft", "--scene", &scene, "--range", range, "--out", &out_s, "--json",
    ]);
    assert_eq!(first.code, 0, "{}", first.envelope);
    assert_eq!(first.envelope["data"]["drawn_by_this_worker"], 4);
    assert_eq!(first.envelope["data"]["nothing_to_draw"], false);

    // Unchanged repeat draws nothing and says so.
    let repeat = run_rendom(&[
        "render", "draft", "--scene", &scene, "--range", range, "--out", &out_s, "--json",
    ]);
    assert_eq!(repeat.code, 0, "{}", repeat.envelope);
    assert_eq!(repeat.envelope["data"]["nothing_to_draw"], true);
    assert_eq!(repeat.envelope["data"]["drawn_by_this_worker"], 0);
    assert!(
        repeat.envelope["data"]["status_message"]
            .as_str()
            .unwrap()
            .to_ascii_lowercase()
            .contains("nothing to draw"),
        "{}",
        repeat.envelope
    );

    // 1. Change one scene value -> all 4 frames out of date.
    patch_file(fixture.path(), "scene.json", "\"roughness\": [0.4]", "\"roughness\": [0.45]");
    let after_scene = run_rendom(&[
        "render", "draft", "--scene", &scene, "--range", range, "--out", &out_s, "--json",
    ]);
    assert_eq!(after_scene.code, 0, "{}", after_scene.envelope);
    assert_eq!(after_scene.envelope["data"]["plan"]["out_of_date_count"], 4);
    assert_eq!(after_scene.envelope["data"]["drawn_by_this_worker"], 4);

    // 2. Change one strike -> all 4 frames out of date.
    patch_file(fixture.path(), "time.json", "\"box.hit\": 48000", "\"box.hit\": 50000");
    let after_strike = run_rendom(&[
        "render", "draft", "--scene", &scene, "--range", range, "--out", &out_s, "--json",
    ]);
    assert_eq!(after_strike.code, 0, "{}", after_strike.envelope);
    assert_eq!(after_strike.envelope["data"]["plan"]["out_of_date_count"], 4);
    assert_eq!(after_strike.envelope["data"]["drawn_by_this_worker"], 4);

    // 3. Change one film shader -> all 4 frames out of date.
    patch_file(fixture.path(), "field.slang", "- 1.0,", "- 0.95,");
    let after_shader = run_rendom(&[
        "render", "draft", "--scene", &scene, "--range", range, "--out", &out_s, "--json",
    ]);
    assert_eq!(after_shader.code, 0, "{}", after_shader.envelope);
    assert_eq!(after_shader.envelope["data"]["plan"]["out_of_date_count"], 4);
    assert_eq!(after_shader.envelope["data"]["drawn_by_this_worker"], 4);

    // Repeat again draws nothing.
    let repeat2 = run_rendom(&[
        "render", "draft", "--scene", &scene, "--range", range, "--out", &out_s, "--json",
    ]);
    assert_eq!(repeat2.code, 0, "{}", repeat2.envelope);
    assert_eq!(repeat2.envelope["data"]["nothing_to_draw"], true);
    assert_eq!(repeat2.envelope["data"]["drawn_by_this_worker"], 0);
}

/// The proof that no frame counts as current whose picture would change: behind the later of two times of a strike the
/// stones rest, and the frames that are kept are those of a new run, pixel by pixel.
#[test]
fn a_moved_strike_draws_only_the_frames_that_show_it_and_the_others_are_those_of_a_new_run() {
    let fixture = copy_fixture();
    let scene = scene_str(fixture.path());
    let [kept, fresh] = ["kept", "fresh"].map(|name| dir_str(&fixture.path().join(name)));
    let draw = |out: &str, more: &[&str]| {
        let mut words = vec!["render", "draft", "--scene", &scene, "--range", "22f..34f", "--out", out];
        words.extend(more);
        let drawn = run_rendom(&words);
        assert_eq!(drawn.code, 0, "{}", drawn.envelope);
        drawn.envelope["data"].clone()
    };
    draw(&kept, &[]);
    // Frame 24 becomes frame 28. The track jumps with it. No light is baked here, so no frame looks at the one before it.
    patch_file(fixture.path(), "time.json", "\"box.hit\": 48000", "\"box.hit\": 56000");
    let told = draw(&kept, &["--dry-run"]);
    assert_eq!(told["frames"]["out_of_date"]["ranges"], serde_json::json!(["22f..28f"]), "{told}");
    let drawn = draw(&kept, &[]);
    assert_eq!((&drawn["drawn_by_this_worker"], &drawn["plan"]["up_to_date"]), (&6.into(), &6.into()));
    draw(&fresh, &[]);
    for frame in 22..34 {
        let read = |out: &str| read_png(&Path::new(out).join(format!("f_{frame:05}.png"))).unwrap();
        assert!(read(&kept) == read(&fresh), "frame {frame}");
    }
}

#[test]
fn two_processes_on_one_job_draw_every_frame_once_and_match_single_process() {
    let tmp = tempfile::tempdir().unwrap();
    let single_out = tmp.path().join("single");
    let dual_out = tmp.path().join("dual");
    let scene = scene_str(Path::new(FIXTURE));
    let single_s = dir_str(&single_out);
    let dual_s = dir_str(&dual_out);
    let frame_count: u32 = 16;
    let range = format!("0f..{frame_count}f");

    let one = run_rendom(&[
        "render", "draft", "--scene", &scene, "--range", &range, "--out", &single_s, "--json",
    ]);
    assert_eq!(one.code, 0, "{}", one.envelope);
    assert_eq!(one.envelope["data"]["drawn_by_this_worker"], frame_count);

    let bin = env!("CARGO_BIN_EXE_rendom");
    let spawn = || {
        Command::new(bin)
            .args([
                "render", "draft", "--scene", &scene, "--range", &range, "--out", &dual_s, "--json",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn peer render")
    };
    let p1 = spawn();
    let p2 = spawn();
    let out1 = p1.wait_with_output().expect("wait p1");
    let out2 = p2.wait_with_output().expect("wait p2");

    assert_eq!(out1.status.code(), Some(0), "p1 stderr: {}", String::from_utf8_lossy(&out1.stderr));
    assert_eq!(out2.status.code(), Some(0), "p2 stderr: {}", String::from_utf8_lossy(&out2.stderr));

    let env1: Value = serde_json::from_str(std::str::from_utf8(&out1.stdout).unwrap().trim()).unwrap();
    let env2: Value = serde_json::from_str(std::str::from_utf8(&out2.stdout).unwrap().trim()).unwrap();
    assert_eq!(env1["ok"], true, "{env1}");
    assert_eq!(env2["ok"], true, "{env2}");

    let d1 = env1["data"]["drawn_by_this_worker"].as_u64().unwrap();
    let d2 = env2["data"]["drawn_by_this_worker"].as_u64().unwrap();
    assert_eq!(
        d1 + d2,
        u64::from(frame_count),
        "every frame must be drawn exactly once across both processes (p1={d1}, p2={d2})"
    );

    for f in 0..frame_count {
        let a = read_png(&single_out.join(format!("f_{f:05}.png"))).expect("read single png");
        let b = read_png(&dual_out.join(format!("f_{f:05}.png"))).expect("read dual png");
        assert!(a == b, "frame {f} pixels differ between 1-process and 2-process runs");
    }
}

#[test]
fn write_failure_keeps_frame_unfinished_reports_next_step_and_draws_on_resume() {
    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path().join("fail_write");
    // Blocking directory at frame 2's destination path forces FrameWriter's atomic replace to fail.
    let blocker = out.join("f_00002.png");
    std::fs::create_dir_all(&blocker).expect("create blocking dir");

    let scene = scene_str(Path::new(FIXTURE));
    let out_s = dir_str(&out);

    let failed = run_rendom(&[
        "render",
        "draft",
        "--scene",
        &scene,
        "--range",
        "0f..5f",
        "--out",
        &out_s,
        "--max-attempts",
        "2",
        "--json",
    ]);
    assert_eq!(failed.code, 5, "{}", failed.envelope);
    assert_eq!(failed.envelope["ok"], false);
    assert!(
        failed.envelope["error"]["message"]
            .as_str()
            .unwrap()
            .contains("frame 2"),
        "{}",
        failed.envelope
    );
    assert!(
        failed.envelope["error"]["next"]
            .as_str()
            .unwrap()
            .contains("rendom render draft"),
        "{}",
        failed.envelope
    );

    // Job status confirms 4 done, 1 failed (frame 2) with actionable next step.
    let status = run_rendom(&["job", "status", "--out", &out_s, "--json"]);
    assert_eq!(status.code, 0, "{}", status.envelope);
    assert_eq!(status.envelope["data"]["state"], "failed");
    assert_eq!(status.envelope["data"]["progress"]["done"], 4);
    assert_eq!(status.envelope["data"]["progress"]["failed"], 1);
    let failed_list = status.envelope["data"]["failed_frames"].as_array().unwrap();
    assert_eq!(failed_list.len(), 1);
    assert_eq!(failed_list[0]["frame"], 2);
    assert!(!failed_list[0]["next"].as_str().unwrap().is_empty());

    // Clear the blocker and resume: only frame 2 is drawn.
    std::fs::remove_dir(&blocker).expect("remove blocking dir");
    let resumed = run_rendom(&[
        "render",
        "draft",
        "--scene",
        &scene,
        "--range",
        "0f..5f",
        "--out",
        &out_s,
        "--max-attempts",
        "2",
        "--json",
    ]);
    assert_eq!(resumed.code, 0, "{}", resumed.envelope);
    assert_eq!(resumed.envelope["data"]["plan"]["up_to_date"], 4);
    assert_eq!(resumed.envelope["data"]["plan"]["missing_count"], 1);
    assert_eq!(resumed.envelope["data"]["drawn_by_this_worker"], 1);
    read_png(&blocker).expect("frame 2 must now be a valid PNG");
}

#[test]
fn gentle_mode_renders_cleanly_and_reports_mode() {
    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path().join("gentle");
    let scene = scene_str(Path::new(FIXTURE));
    let out_s = dir_str(&out);

    let ans = run_rendom(&[
        "render", "draft", "--scene", &scene, "--range", "0f..3f", "--out", &out_s, "--mode",
        "gentle", "--json",
    ]);
    assert_eq!(ans.code, 0, "{}", ans.envelope);
    assert_eq!(ans.envelope["data"]["mode"], "gentle");
    assert_eq!(ans.envelope["data"]["drawn_by_this_worker"], 3);
}

#[test]
fn multiple_beat_scenes_share_one_time_file_and_output_folder_without_disturbing_each_other() {
    let fixture = copy_fixture();
    let beat1_path = fixture.path().join("beat1.scene.json");
    let beat2_path = fixture.path().join("beat2.scene.json");
    let base_scene = std::fs::read_to_string(fixture.path().join("scene.json")).unwrap();
    std::fs::write(&beat1_path, &base_scene).unwrap();
    // Give beat2 a distinct scene file (same looks/objects so brightness stays smooth across the seam).
    std::fs::write(&beat2_path, &base_scene).unwrap();

    let time_s = fixture.path().join("time.json").to_string_lossy().into_owned();
    let beat1_s = beat1_path.to_string_lossy().into_owned();
    let beat2_s = beat2_path.to_string_lossy().into_owned();
    let shared_out = fixture.path().join("shared_frames");
    let out_s = dir_str(&shared_out);

    // Run both beat scenes concurrently into the SAME output folder on disjoint film frame ranges.
    let bin = env!("CARGO_BIN_EXE_rendom");
    let p1 = Command::new(bin)
        .args([
            "render", "draft", "--scene", &beat1_s, "--time", &time_s, "--range", "0f..6f",
            "--out", &out_s, "--json",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn beat1");
    let p2 = Command::new(bin)
        .args([
            "render", "draft", "--scene", &beat2_s, "--time", &time_s, "--range", "6f..12f",
            "--out", &out_s, "--json",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn beat2");

    let o1 = p1.wait_with_output().unwrap();
    let o2 = p2.wait_with_output().unwrap();
    assert_eq!(o1.status.code(), Some(0), "beat1 stderr: {}", String::from_utf8_lossy(&o1.stderr));
    assert_eq!(o2.status.code(), Some(0), "beat2 stderr: {}", String::from_utf8_lossy(&o2.stderr));

    let e1: Value = serde_json::from_str(std::str::from_utf8(&o1.stdout).unwrap().trim()).unwrap();
    let e2: Value = serde_json::from_str(std::str::from_utf8(&o2.stdout).unwrap().trim()).unwrap();
    assert_eq!(e1["data"]["drawn_by_this_worker"], 6);
    assert_eq!(e2["data"]["drawn_by_this_worker"], 6);
    assert_ne!(e1["data"]["job_dir"], e2["data"]["job_dir"], "each scene must have its own job dir");

    // Mutate beat1 only: re-running beat1 redraws 0..6, while beat2 stays up to date (draws 0).
    patch_file(fixture.path(), "beat1.scene.json", "\"roughness\": [0.4]", "\"roughness\": [0.42]");
    let b1_again = run_rendom(&[
        "render", "draft", "--scene", &beat1_s, "--time", &time_s, "--range", "0f..6f",
        "--out", &out_s, "--json",
    ]);
    assert_eq!(b1_again.code, 0, "{}", b1_again.envelope);
    assert_eq!(b1_again.envelope["data"]["plan"]["out_of_date_count"], 6);
    assert_eq!(b1_again.envelope["data"]["drawn_by_this_worker"], 6);

    let b2_again = run_rendom(&[
        "render", "draft", "--scene", &beat2_s, "--time", &time_s, "--range", "6f..12f",
        "--out", &out_s, "--json",
    ]);
    assert_eq!(b2_again.code, 0, "{}", b2_again.envelope);
    assert_eq!(b2_again.envelope["data"]["nothing_to_draw"], true);
    assert_eq!(b2_again.envelope["data"]["drawn_by_this_worker"], 0);

    // job status --out aggregates both scene jobs.
    let status = run_rendom(&["job", "status", "--out", &out_s, "--json"]);
    assert_eq!(status.code, 0, "{}", status.envelope);
    assert_eq!(status.envelope["data"]["state"], "done");
    assert_eq!(status.envelope["data"]["job_count"], 2);
    assert_eq!(status.envelope["data"]["progress"]["done"], 12);

    // film check and export clip work across the whole shared folder using --time alone (no --scene).
    let check = run_rendom(&["film", "check", "--time", &time_s, "--dir", &out_s, "--json"]);
    assert_eq!(check.code, 0, "{}", check.envelope);
    assert_eq!(check.envelope["data"]["frames_passed"], 12);

    let clip_path = fixture.path().join("film.mp4");
    let clip_s = clip_path.to_string_lossy().into_owned();
    let exported = run_rendom(&[
        "export", "clip", "--time", &time_s, "--dir", &out_s, "--out", &clip_s, "--json",
    ]);
    assert_eq!(exported.code, 0, "{}", exported.envelope);
    assert_eq!(exported.envelope["data"]["probe"]["frame_count"], 12);
}

/// The grain of a clip may not change inside it, whoever goes on with it.
#[test]
fn a_clip_keeps_the_samples_it_was_begun_with() {
    let tmp = tempfile::tempdir().unwrap();
    let (scene, out) = (scene_str(Path::new(FIXTURE)), dir_str(&tmp.path().join("clip")));
    let render = |range: &str, more: &[&str]| {
        run_rendom(&[&["render", "draft", "--scene", &scene, "--range", range, "--out", &out], more].concat())
    };
    let begun = render("0f..2f", &["--samples", "2"]);
    assert_eq!((begun.code, &begun.envelope["data"]["samples"]), (0, &2.into()), "{}", begun.envelope);
    let first = std::fs::read(tmp.path().join("clip/f_00000.png")).unwrap();

    for (more, asked) in [(vec![], "32"), (vec!["--samples", "3"], "3"), (vec!["--samples", "3", "--dry-run"], "3")] {
        let other = render("1f..3f", &more);
        let error = &other.envelope["error"];
        assert_eq!(error["code"], "render.other_samples", "{}", other.envelope);
        let (says, next) = (error["message"].as_str().unwrap(), error["next"].as_str().unwrap());
        assert!(says.contains("2 frames") && says.contains("with 2 samples") && says.contains(asked), "{says}");
        assert!(next.contains("--samples 2") && next.contains("--out"), "{next}");
    }
    assert!(!tmp.path().join("clip/f_00002.png").exists());
    assert!(std::fs::read(tmp.path().join("clip/f_00000.png")).unwrap() == first);

    // the job knows its number: its frames are not taken for old ones, and the way on names it
    let status = run_rendom(&["job", "status", "--out", &out]);
    assert_eq!(status.envelope["data"]["frames"]["up_to_date"]["count"], 2, "{}", status.envelope);
    let on = render("0f..3f", &["--samples", "2"]);
    assert_eq!(on.envelope["data"]["drawn_by_this_worker"], 1, "{}", on.envelope);

    // frames that are gone bind nobody
    std::fs::remove_dir_all(tmp.path().join("clip")).unwrap();
    assert_eq!(render("0f..1f", &["--samples", "3"]).code, 0);
}
