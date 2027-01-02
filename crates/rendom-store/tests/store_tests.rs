use rendom_store::{
    AtomicWriteObserver, CheckFailure, CheckSummary, CreateOptions, ExitCode, FnHook, HookOutcome,
    MovedEntry, MutateOptions, NoopHook, SceneOp, SceneStore,
};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use tempfile::TempDir;

/// The castle opening shot from `docs/AGENT_WORKFLOW.md`, section 3.
fn castle_scene() -> Value {
    json!({
        "schema": "rendom.scene/1",
        "name": "castle",
        "clock": "clock.json",
        "frame": [1080, 1920],
        "seed": 11,
        "objects": [
            {"name": "table", "class": "stage", "size": [60, 60, 0.2], "at": [0, 0, -0.1], "look": "charcoal"},
            {"name": "base", "class": "rock", "size": [15, 10, 2], "on": "table", "look": "wet_rock"},
            {"name": "west_tower", "class": "fantasy_tower", "size": [1.2, 1.2, 7], "on": "base", "inside": {"back": 1}, "look": "slate"},
            {"name": "hall", "class": "hall", "size": [5, 2, 2.2], "on": "base", "right_of": "west_tower", "inside": {"back": 1}, "look": "slate"},
            {"name": "main_tower", "class": "fantasy_tower", "size": [1.6, 1.6, 10], "on": "base", "right_of": "hall", "inside": {"back": 1}, "look": "slate"},
            {"name": "gate", "class": "gatehouse", "size": [2.2, 1.5, 1.8], "on": "base", "right_of": "main_tower", "inside": {"back": 1}, "look": "slate"},
            {"name": "lawn", "class": "lawn", "size": [4, 3, 0.05], "on": "base", "front_of": "hall", "gap": 1, "look": "turf"},
            {"name": "wall_front", "class": "wall", "size": ["lawn+0.3", 0.15, 0.3], "on": "base", "front_of": "lawn", "look": "honey"},
            {"name": "person", "class": "person", "size": [0.5, 0.35, 1.75], "on": "table", "front_of": "base", "gap": 1.5, "screen": {"x": 108, "at": "light.on"}, "look": "dark_coat"}
        ],
        "groups": [
            {"name": "castle", "members": ["west_tower", "hall", "main_tower", "gate"], "centre_x": "base"},
            {"name": "model", "members": ["base", "castle", "lawn", "wall_front"], "scale": 24}
        ],
        "shots": [
            {"name": "model_shot", "from": "light.on", "to": "light.off",
             "camera": {"eye_z": 7, "vfov": 30, "want": {"castle": {"height": 32, "x": 40}, "horizon_y": 45}}}
        ]
    })
}

fn snapshot_tree(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut map = BTreeMap::new();
    fn walk(base: &Path, dir: &Path, out: &mut BTreeMap<PathBuf, Vec<u8>>) {
        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    walk(base, &p, out);
                } else if p.is_file() {
                    let rel = p.strip_prefix(base).unwrap().to_path_buf();
                    out.insert(rel, fs::read(&p).unwrap());
                }
            }
        }
    }
    walk(root, root, &mut map);
    map
}

#[test]
fn dry_run_expect_rev_undo_and_idempotency() {
    let dir = TempDir::new().unwrap();
    let scene_path = dir.path().join("castle.json");
    let store = SceneStore::create(&scene_path, castle_scene(), &NoopHook).unwrap();
    assert_eq!(store.rev().unwrap(), 1);
    let rev1_bytes = fs::read(&scene_path).unwrap();

    // 1. Dry run changes not a single byte on disk.
    let tree_before = snapshot_tree(dir.path());
    let dry = store
        .set(
            &[("person.screen.x", json!(82))],
            &MutateOptions {
                dry_run: true,
                expect_rev: Some(1),
            },
            &NoopHook,
        )
        .unwrap();
    assert!(dry.dry_run);
    assert!(!dry.noop);
    assert_eq!(dry.rev, 1);
    assert_eq!(dry.changed.len(), 1);
    assert_eq!(dry.changed[0].what, "person.screen.x");
    assert_eq!(dry.changed[0].from, Some(json!(108)));
    assert_eq!(dry.changed[0].to, Some(json!(82)));
    assert_eq!(snapshot_tree(dir.path()), tree_before);

    // 2. Wrong expected revision is refused with the present one and changes nothing.
    let err = store
        .set(
            &[("person.screen.x", json!(82))],
            &MutateOptions {
                dry_run: false,
                expect_rev: Some(99),
            },
            &NoopHook,
        )
        .unwrap_err();
    assert_eq!(err.code, "scene.rev_conflict");
    assert_eq!(err.exit_code, ExitCode::Conflict);
    assert!(err.message.contains("1"), "message must report present rev: {}", err.message);
    assert_eq!(err.details.as_ref().unwrap()["present_rev"], json!(1));
    assert!(!err.next.is_empty());
    assert_eq!(snapshot_tree(dir.path()), tree_before);

    // 3. Multiple changes in one call produce exactly ONE revision.
    let res2 = store
        .set(
            &[
                ("person.screen.x", json!(82)),
                ("hall.size", json!([6, 2, 2.2])),
            ],
            &MutateOptions {
                dry_run: false,
                expect_rev: Some(1),
            },
            &NoopHook,
        )
        .unwrap();
    assert!(!res2.dry_run);
    assert!(!res2.noop);
    assert_eq!(res2.rev, 2);
    assert_eq!(res2.previous_rev, 1);
    assert_eq!(res2.changed.len(), 2);

    // 4. Same change twice produces NO new revision and says noop = true.
    let tree_after_rev2 = snapshot_tree(dir.path());
    let res_dup = store
        .set(
            &[
                ("person.screen.x", json!(82)),
                ("hall.size", json!([6, 2, 2.2])),
            ],
            &MutateOptions::default(),
            &NoopHook,
        )
        .unwrap();
    assert!(res_dup.noop);
    assert_eq!(res_dup.rev, 2);
    assert!(res_dup.changed.is_empty());
    assert_eq!(snapshot_tree(dir.path()), tree_after_rev2);

    // 5. Add + idempotent add + rm in batch.
    let lamp = json!({"name": "lamp", "class": "prop", "size": [0.3, 0.3, 0.5], "on": "table"});
    let res3 = store
        .add(lamp.clone(), &MutateOptions::default(), &NoopHook)
        .unwrap();
    assert_eq!(res3.rev, 3);
    assert!(!res3.noop);

    let res3_dup = store
        .add(lamp, &MutateOptions::default(), &NoopHook)
        .unwrap();
    assert!(res3_dup.noop);
    assert_eq!(res3_dup.rev, 3);

    let res4 = store
        .rm("lamp", &MutateOptions::default(), &NoopHook)
        .unwrap();
    assert_eq!(res4.rev, 4);

    // 6. Undo restores rev 1 content EXACTLY as a NEW revision (rev 5).
    let undo_res = store
        .undo(Some(1), &MutateOptions::default(), &NoopHook)
        .unwrap();
    assert!(!undo_res.noop);
    assert_eq!(undo_res.rev, 5);
    assert_eq!(undo_res.previous_rev, 4);
    assert_eq!(fs::read(&scene_path).unwrap(), rev1_bytes);
    assert_eq!(store.load().unwrap().1, store.at(1).unwrap());

    // Undo again to rev 1 is a noop (already identical).
    let undo_noop = store
        .undo(Some(1), &MutateOptions::default(), &NoopHook)
        .unwrap();
    assert!(undo_noop.noop);
    assert_eq!(undo_noop.rev, 5);

    // 7. Log and diff in words.
    let log = store.log().unwrap();
    assert_eq!(log.len(), 5);
    assert_eq!(log[4].undone_to, Some(1));

    let diff = store.diff(1, 2).unwrap();
    assert_eq!(diff.changed.len(), 2);
    assert!(diff.words.iter().any(|w| w.contains("person.screen.x") && w.contains("108") && w.contains("82")));
    assert!(diff.words.iter().any(|w| w.contains("hall.size")));

    let diff_same = store.diff(1, 5).unwrap();
    assert!(diff_same.changed.is_empty());
    assert!(diff_same.words[0].contains("no changes"));
}

#[test]
fn variants_hold_only_diffs_keep_is_one_rev_and_conflict_reports_both_values() {
    let dir = TempDir::new().unwrap();
    let scene_path = dir.path().join("castle.json");
    let store = SceneStore::create(&scene_path, castle_scene(), &NoopHook).unwrap();

    // Move person to 82 first (rev 2).
    store
        .set(
            &[("person.screen.x", json!(82))],
            &MutateOptions::default(),
            &NoopHook,
        )
        .unwrap();

    // Create a variant passing one changed key and one unchanged key ("dark_coat").
    let v = store
        .variant_new(
            "person_left",
            &[
                ("person.screen.x", json!(72)),
                ("person.look", json!("dark_coat")), // same as scene: must NOT be stored!
                ("model_shot.camera.vfov", json!(34)),
            ],
        )
        .unwrap();
    assert_eq!(v.base_rev, 2);
    assert_eq!(v.differs.len(), 2);
    assert_eq!(v.differs[0].what, "person.screen.x");
    assert_eq!(v.differs[0].from, json!(82));
    assert_eq!(v.differs[0].to, json!(72));

    // Inspect the raw variant JSON file on disk: must hold ONLY its differences, not full scene!
    let raw_variant = fs::read_to_string(
        store
            .history_dir()
            .join("variants")
            .join("person_left.json"),
    )
    .unwrap();
    assert!(!raw_variant.contains("west_tower"), "variant must not copy full scene");
    assert!(!raw_variant.contains("dark_coat"), "variant must not store unchanged keys");

    // Preview does not change the scene on disk.
    let preview = store.variant_preview("person_left").unwrap();
    assert_eq!(preview["objects"][8]["screen"]["x"], json!(72));
    assert_eq!(store.rev().unwrap(), 2);

    // Parallel non-conflicting change on another key (hall.look) -> rev 3.
    store
        .set(
            &[("hall.look", json!("limestone"))],
            &MutateOptions::default(),
            &NoopHook,
        )
        .unwrap();
    assert_eq!(store.rev().unwrap(), 3);

    // Keeping person_left makes ONE revision (rev 4) and preserves hall.look = limestone.
    let keep = store
        .variant_keep("person_left", &MutateOptions::default(), &NoopHook)
        .unwrap();
    assert_eq!(keep.rev, 4);
    assert_eq!(keep.previous_rev, 3);
    assert_eq!(keep.changed.len(), 2);
    let (_, after_keep) = store.load().unwrap();
    assert_eq!(after_keep["objects"][8]["screen"]["x"], json!(72));
    assert_eq!(after_keep["objects"][3]["look"], json!("limestone"));
    assert_eq!(after_keep["shots"][0]["camera"]["vfov"], json!(34));

    // Conflict scenario: variant created at rev 4 changing person.screen.x (72 -> 60).
    store
        .variant_new("tighter", &[("person.screen.x", json!(60))])
        .unwrap();
    // Scene changes the SAME key to 90 (rev 5).
    store
        .set(
            &[("person.screen.x", json!(90))],
            &MutateOptions::default(),
            &NoopHook,
        )
        .unwrap();

    // Keeping or previewing `tighter` MUST fail with `variant.conflict` carrying BOTH values (90 and 60).
    let err = store
        .variant_keep("tighter", &MutateOptions::default(), &NoopHook)
        .unwrap_err();
    assert_eq!(err.code, "variant.conflict");
    assert_eq!(err.exit_code, ExitCode::Conflict);
    assert!(err.message.contains("90") && err.message.contains("60"));
    assert!(!err.next.is_empty());
    let conflict = &err.details.as_ref().unwrap()["conflicts"][0];
    assert_eq!(conflict["what"], json!("person.screen.x"));
    assert_eq!(conflict["base_value"], json!(72));
    assert_eq!(conflict["scene_value"], json!(90));
    assert_eq!(conflict["variant_value"], json!(60));

    // Dropping the conflicting variant leaves scene untouched.
    store.variant_rm("tighter").unwrap();
    assert!(store.variant_list().unwrap().is_empty());
    assert_eq!(store.rev().unwrap(), 5);
}

#[test]
fn hooks_report_moved_and_can_refuse_before_write() {
    let dir = TempDir::new().unwrap();
    let scene_path = dir.path().join("castle.json");
    let store = SceneStore::create(&scene_path, castle_scene(), &NoopHook).unwrap();

    // Layout hook reports what moved.
    let layout_hook = FnHook::new(|_before, _after, changed| {
        let mut moved = Vec::new();
        for c in changed {
            if c.what == "person.screen.x" {
                let mut map = Map::new();
                map.insert("screen_x".to_string(), json!([108.0, 82.0]));
                moved.push(MovedEntry {
                    name: "person".to_string(),
                    changes: map,
                    because: "person.screen".to_string(),
                });
            }
        }
        HookOutcome {
            check: CheckSummary::ok(),
            moved,
        }
    });

    let res = store
        .set(
            &[("person.screen.x", json!(82))],
            &MutateOptions {
                dry_run: true,
                expect_rev: None,
            },
            &layout_hook,
        )
        .unwrap();
    let serialized = serde_json::to_value(&res).unwrap();
    assert_eq!(serialized["moved"][0]["name"], json!("person"));
    assert_eq!(serialized["moved"][0]["screen_x"], json!([108.0, 82.0]));
    assert_eq!(serialized["moved"][0]["because"], json!("person.screen"));
    assert_eq!(serialized["check"]["failed"], json!(0));

    // Validator hook refuses an edit BEFORE writing (e.g. place.twice).
    let tree_before = snapshot_tree(dir.path());
    let refusing_hook = FnHook::new(|_before, _after, _changed| HookOutcome {
        check: CheckSummary::from_failures(vec![CheckFailure {
            code: "place.twice".to_string(),
            message: "x is fixed by right_of and at; remove one".to_string(),
            next: "rendom scene set hall.at null".to_string(),
        }]),
        moved: Vec::new(),
    });
    let err = store
        .set(
            &[("hall.at", json!([1, 2, 3]))],
            &MutateOptions::default(),
            &refusing_hook,
        )
        .unwrap_err();
    assert_eq!(err.code, "place.twice");
    assert_eq!(err.exit_code, ExitCode::RefusedByCheck);
    assert!(err.message.contains("right_of"));
    assert!(!err.next.is_empty());
    assert_eq!(snapshot_tree(dir.path()), tree_before);
}

#[test]
fn all_section_7_store_errors_carry_code_and_next() {
    let dir = TempDir::new().unwrap();
    let missing_path = dir.path().join("missing.json");

    // scene.not_found
    let e = SceneStore::open(&missing_path).load().unwrap_err();
    assert_eq!(e.code, "scene.not_found");
    assert_eq!(e.exit_code, ExitCode::NotFound);
    assert!(!e.next.is_empty());

    // scene.unknown_key on create with allowed keys
    let scene_path = dir.path().join("castle.json");
    let mut bad_scene = castle_scene();
    bad_scene.as_object_mut().unwrap().insert("bogus_key".to_string(), json!(1));
    let e = SceneStore::create_with_options(
        &scene_path,
        bad_scene,
        &CreateOptions {
            allowed_top_keys: Some(vec![
                "schema".into(),
                "name".into(),
                "clock".into(),
                "frame".into(),
                "seed".into(),
                "objects".into(),
                "groups".into(),
                "shots".into(),
            ]),
        },
        &NoopHook,
    )
    .unwrap_err();
    assert_eq!(e.code, "scene.unknown_key");
    assert_eq!(e.exit_code, ExitCode::Usage);
    assert!(e.next.contains("objects"), "next must list allowed keys: {}", e.next);

    let store = SceneStore::create(&scene_path, castle_scene(), &NoopHook).unwrap();

    // scene.unknown_name with nearest known names
    let e = store
        .set(&[("persn.screen.x", json!(50))], &MutateOptions::default(), &NoopHook)
        .unwrap_err();
    assert_eq!(e.code, "scene.unknown_name");
    assert_eq!(e.exit_code, ExitCode::NotFound);
    assert!(e.next.contains("person"), "expected nearest match 'person' in: {}", e.next);

    // scene.in_use when removing base (hall, west_tower, lawn, model all depend on it)
    let e = store.rm("base", &MutateOptions::default(), &NoopHook).unwrap_err();
    assert_eq!(e.code, "scene.in_use");
    assert_eq!(e.exit_code, ExitCode::RefusedByCheck);
    assert!(e.message.contains("hall") && e.message.contains("model"));
    assert!(!e.next.is_empty());

    // scene.in_use via size reference (wall_front references "lawn+0.3")
    let e = store.rm("lawn", &MutateOptions::default(), &NoopHook).unwrap_err();
    assert_eq!(e.code, "scene.in_use");
    assert!(e.message.contains("wall_front"));

    // scene.duplicate_name when adding a different object with an existing name
    let e = store
        .add(
            json!({"name": "hall", "class": "hall", "size": [1, 1, 1]}),
            &MutateOptions::default(),
            &NoopHook,
        )
        .unwrap_err();
    assert_eq!(e.code, "scene.duplicate_name");
    assert_eq!(e.exit_code, ExitCode::Conflict);
    assert!(!e.next.is_empty());

    // Build 12 revisions so we can verify scene.no_revision lists only the last ten!
    for s in 12..=22 {
        store
            .set(&[("seed", json!(s))], &MutateOptions::default(), &NoopHook)
            .unwrap();
    }
    assert_eq!(store.rev().unwrap(), 12);

    // scene.no_revision on undo/diff/at
    let e = store
        .undo(Some(999), &MutateOptions::default(), &NoopHook)
        .unwrap_err();
    assert_eq!(e.code, "scene.no_revision");
    assert_eq!(e.exit_code, ExitCode::NotFound);
    let last_ten = e.details.as_ref().unwrap()["last_revisions"].as_array().unwrap();
    assert_eq!(last_ten.len(), 10);
    assert_eq!(last_ten[0], json!(3));
    assert_eq!(last_ten[9], json!(12));
    assert!(e.next.contains("12"));

    let e_diff = store.diff(1, 999).unwrap_err();
    assert_eq!(e_diff.code, "scene.no_revision");

    // variant.not_found & variant.exists
    let e = store.variant_get("nope").unwrap_err();
    assert_eq!(e.code, "variant.not_found");
    assert_eq!(e.exit_code, ExitCode::NotFound);
    assert!(!e.next.is_empty());

    store.variant_new("v1", &[("seed", json!(100))]).unwrap();
    let e = store.variant_new("v1", &[("seed", json!(200))]).unwrap_err();
    assert_eq!(e.code, "variant.exists");
    assert_eq!(e.exit_code, ExitCode::Conflict);
    assert!(!e.next.is_empty());

    // scene.invalid_json when canonical file is corrupted externally
    let bad_dir = TempDir::new().unwrap();
    let bad_file = bad_dir.path().join("broken.json");
    fs::write(&bad_file, "{not valid json").unwrap();
    let e = SceneStore::open(&bad_file).load().unwrap_err();
    assert_eq!(e.code, "scene.invalid_json");
    assert_eq!(e.exit_code, ExitCode::Engine);
    // Undo is a way out only where there is something to go back to.
    assert!(!e.next.contains("undo"));
    fs::write(store.path(), "{not valid json").unwrap();
    assert!(store.load().unwrap_err().next.contains("undo"));
}

// ---------------------------------------------------------------------------
// Crash-safety: kill writer process by exact PID mid-write (>= 10 repeats)
// ---------------------------------------------------------------------------

struct SignalAndPauseObserver {
    stop_after_chunk: usize,
}

impl AtomicWriteObserver for SignalAndPauseObserver {
    fn on_chunk_written(&self, temp_path: &Path, chunks_written: usize, bytes_written: usize) {
        if chunks_written == self.stop_after_chunk {
            use std::io::Write;
            println!(
                "MID_WRITE|{}|{}|{}",
                temp_path.display(),
                chunks_written,
                bytes_written
            );
            let _ = std::io::stdout().flush();
            // Hold inside the write before atomic rename so parent kills us by exact PID.
            std::thread::sleep(std::time::Duration::from_secs(30));
        }
    }
}

/// Helper invoked as a child process by `killed_writer_by_exact_pid_leaves_old_revision_readable`.
/// Does nothing when run directly under normal `cargo test` unless `RENDOM_KILL_WORKER=1`.
#[test]
fn kill_worker_entry() {
    if std::env::var("RENDOM_KILL_WORKER").ok().as_deref() != Some("1") {
        return;
    }
    let scene_path = PathBuf::from(std::env::var("RENDOM_KILL_SCENE").unwrap());
    let stop_chunk: usize = std::env::var("RENDOM_KILL_CHUNK").unwrap().parse().unwrap();
    let store = SceneStore::open(&scene_path);

    // Construct a ~1.5 MB payload so chunked writes span 20+ 64 KB chunks.
    let big_blob = "X".repeat(1_500_000);
    let ops = [SceneOp::Set {
        path: "person.note".to_string(),
        value: json!(big_blob),
    }];
    let obs = SignalAndPauseObserver {
        stop_after_chunk: stop_chunk,
    };
    let _ = store.apply_observed(&ops, "set", &MutateOptions::default(), &NoopHook, Some(&obs));
}

fn kill_exact_pid(pid: u32) {
    #[cfg(windows)]
    {
        let status = Command::new("taskkill")
            .args(["/F", "/PID", &pid.to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .expect("failed to invoke taskkill");
        assert!(status.success(), "taskkill failed for PID {pid}");
    }
    #[cfg(not(windows))]
    {
        let status = Command::new("kill")
            .args(["-9", &pid.to_string()])
            .status()
            .expect("failed to invoke kill");
        assert!(status.success(), "kill -9 failed for PID {pid}");
    }
}

#[test]
fn killed_writer_by_exact_pid_leaves_old_revision_readable() {
    let dir = TempDir::new().unwrap();
    let scene_path = dir.path().join("castle.json");
    let store = SceneStore::create(&scene_path, castle_scene(), &NoopHook).unwrap();
    let original_bytes = fs::read(&scene_path).unwrap();
    let original_value = store.load().unwrap().1;
    let exe = std::env::current_exe().unwrap();

    // Repeat 12 times (>= 10 required), killing the child process by its exact PID
    // at 12 different chunk offsets while the temporary file is actively being written.
    const REPEATS: usize = 12;
    for attempt in 1..=REPEATS {
        let mut child = Command::new(&exe)
            .args(["--exact", "kill_worker_entry", "--nocapture"])
            .env("RENDOM_KILL_WORKER", "1")
            .env("RENDOM_KILL_SCENE", &scene_path)
            .env("RENDOM_KILL_CHUNK", attempt.to_string())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn child writer");

        let pid = child.id();
        let stdout = child.stdout.take().unwrap();
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        let mut saw_mid_write = None;
        while reader.read_line(&mut line).unwrap() > 0 {
            if let Some(rest) = line.trim().strip_prefix("MID_WRITE|") {
                saw_mid_write = Some(rest.to_string());
                break;
            }
            line.clear();
        }
        let info = saw_mid_write.expect("child did not report MID_WRITE");
        let parts: Vec<&str> = info.split('|').collect();
        let tmp_path = PathBuf::from(parts[0]);
        assert!(
            tmp_path.exists(),
            "attempt {attempt}: temp file {} should exist during write",
            tmp_path.display()
        );

        // Terminate the writer by its exact PID before atomic rename.
        kill_exact_pid(pid);
        let status = child.wait().expect("wait for killed child");
        assert!(
            !status.success(),
            "attempt {attempt}: killed child (PID {pid}) must not exit successfully"
        );

        // Verify the old revision is 100% readable and byte-identical.
        assert_eq!(
            fs::read(&scene_path).unwrap(),
            original_bytes,
            "attempt {attempt}: canonical scene bytes changed after mid-write kill"
        );
        let (rev, loaded) = store.load().unwrap();
        assert_eq!(rev, 1, "attempt {attempt}: revision must still be 1");
        assert_eq!(loaded, original_value);
        assert_eq!(store.log().unwrap().len(), 1);

        // Clean up the killed process's temp file to keep temp dir tidy.
        let _ = fs::remove_file(&tmp_path);
    }

    // After 12 killed writes, a normal subsequent write still succeeds cleanly!
    let res = store
        .set(&[("seed", json!(99))], &MutateOptions::default(), &NoopHook)
        .unwrap();
    assert_eq!(res.rev, 2);
    assert_eq!(store.load().unwrap().1["seed"], json!(99));
}

#[test]
fn batched_apply_pending_recovery_and_variant_dry_run_and_expect_rev() {
    let dir = TempDir::new().unwrap();
    let scene_path = dir.path().join("castle.json");
    let store = SceneStore::create(&scene_path, castle_scene(), &NoopHook).unwrap();

    // Mixed Add + Set + Rm in one apply() call creates exactly ONE revision.
    let res = store
        .apply(
            &[
                SceneOp::Add {
                    collection: "objects".to_string(),
                    item: json!({"name": "bench", "class": "prop", "size": [1.5, 0.5, 0.5], "on": "table"}),
                },
                SceneOp::Set {
                    path: "person.screen.x".to_string(),
                    value: json!(82),
                },
                SceneOp::Add {
                    collection: "objects".to_string(),
                    item: json!({"name": "temp_marker", "class": "prop", "size": [0.1, 0.1, 0.1], "on": "table"}),
                },
                SceneOp::Rm {
                    name: "temp_marker".to_string(),
                },
            ],
            &MutateOptions::default(),
            &NoopHook,
        )
        .unwrap();
    assert_eq!(res.rev, 2);
    assert_eq!(res.previous_rev, 1);

    // Variant keep with dry_run = true leaves scene AND variant file untouched.
    store
        .variant_new("warm", &[("hall.look", json!("sandstone"))])
        .unwrap();
    let tree_before = snapshot_tree(dir.path());
    let dry_keep = store
        .variant_keep(
            "warm",
            &MutateOptions {
                dry_run: true,
                expect_rev: Some(2),
            },
            &NoopHook,
        )
        .unwrap();
    assert!(dry_keep.dry_run);
    assert_eq!(dry_keep.rev, 2);
    assert_eq!(snapshot_tree(dir.path()), tree_before);

    // Variant keep with wrong expect_rev refuses with scene.rev_conflict and keeps variant.
    let err = store
        .variant_keep(
            "warm",
            &MutateOptions {
                dry_run: false,
                expect_rev: Some(99),
            },
            &NoopHook,
        )
        .unwrap_err();
    assert_eq!(err.code, "scene.rev_conflict");
    assert_eq!(snapshot_tree(dir.path()), tree_before);

    // Simulate crash AFTER atomic rename of scene file, BEFORE log.jsonl was updated:
    // commit rev 3 normally, then roll log.jsonl back to 2 entries while planting pending.json for rev 3.
    let kept = store
        .variant_keep("warm", &MutateOptions::default(), &NoopHook)
        .unwrap();
    assert_eq!(kept.rev, 3);
    let full_log = store.log().unwrap();
    assert_eq!(full_log.len(), 3);
    let pending_entry = full_log[2].clone();
    let truncated_log = format!(
        "{}\n{}\n",
        serde_json::to_string(&full_log[0]).unwrap(),
        serde_json::to_string(&full_log[1]).unwrap()
    );
    fs::write(store.history_dir().join("log.jsonl"), truncated_log).unwrap();
    fs::write(
        store.history_dir().join("pending.json"),
        serde_json::to_vec(&pending_entry).unwrap(),
    )
    .unwrap();

    // Opening and loading reconciles pending.json -> rev 3 is recovered cleanly!
    let (rev, scene) = store.load().unwrap();
    assert_eq!(rev, 3);
    assert_eq!(scene["objects"][3]["look"], json!("sandstone"));
    assert_eq!(store.log().unwrap().len(), 3);
    assert!(!store.history_dir().join("pending.json").exists());

    // Negative check for non-atomic truncation: a half-written scene file fails load() with scene.invalid_json.
    let trunc_dir = TempDir::new().unwrap();
    let trunc_scene = trunc_dir.path().join("trunc.json");
    let full_bytes = fs::read(&scene_path).unwrap();
    fs::write(&trunc_scene, &full_bytes[..full_bytes.len() / 2]).unwrap();
    let err = SceneStore::open(&trunc_scene).load().unwrap_err();
    assert_eq!(err.code, "scene.invalid_json");
}

// ---------------------------------------------------------------------------
// Cross-process concurrency & OS file-lock tests
// ---------------------------------------------------------------------------

/// Child worker for concurrent 30+30 `set` test.
#[test]
fn concurrent_set_worker_entry() {
    if std::env::var("RENDOM_CONC_SET_WORKER").ok().as_deref() != Some("1") {
        return;
    }
    use std::io::Write;
    let scene_path = PathBuf::from(std::env::var("RENDOM_CONC_SCENE").unwrap());
    let key = std::env::var("RENDOM_CONC_KEY").unwrap();
    let count: usize = std::env::var("RENDOM_CONC_COUNT").unwrap().parse().unwrap();

    // Wait for synchronized GO signal from parent.
    println!("READY");
    let _ = std::io::stdout().flush();
    let mut go = String::new();
    std::io::stdin().read_line(&mut go).unwrap();

    let store = SceneStore::open(&scene_path);
    for i in 1..=count {
        let res = store
            .set(&[(key.as_str(), json!(i))], &MutateOptions::default(), &NoopHook)
            .unwrap_or_else(|e| panic!("worker {key} step {i} failed: {e}"));
        assert!(!res.noop, "worker {key} step {i} unexpectedly noop");
    }
    println!("DONE|{count}");
    let _ = std::io::stdout().flush();
}

#[test]
fn two_processes_30_changes_each_give_61_revisions_and_both_last_values() {
    use std::io::Write;
    let dir = TempDir::new().unwrap();
    let scene_path = dir.path().join("castle.json");
    let store = SceneStore::create(&scene_path, castle_scene(), &NoopHook).unwrap();
    assert_eq!(store.rev().unwrap(), 1);
    let exe = std::env::current_exe().unwrap();

    let spawn_worker = |key: &str| {
        Command::new(&exe)
            .args(["--exact", "concurrent_set_worker_entry", "--nocapture"])
            .env("RENDOM_CONC_SET_WORKER", "1")
            .env("RENDOM_CONC_SCENE", &scene_path)
            .env("RENDOM_CONC_KEY", key)
            .env("RENDOM_CONC_COUNT", "30")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("spawn concurrent set worker")
    };

    let mut c1 = spawn_worker("person.step");
    let mut c2 = spawn_worker("hall.step");

    let mut r1 = BufReader::new(c1.stdout.take().unwrap());
    let mut r2 = BufReader::new(c2.stdout.take().unwrap());
    wait_for_line(&mut r1, "READY");
    wait_for_line(&mut r2, "READY");

    // Release both processes at the same instant.
    writeln!(c1.stdin.as_mut().unwrap(), "GO").unwrap();
    writeln!(c2.stdin.as_mut().unwrap(), "GO").unwrap();
    drop(c1.stdin.take());
    drop(c2.stdin.take());

    wait_for_line(&mut r1, "DONE|30");
    wait_for_line(&mut r2, "DONE|30");
    assert!(c1.wait().unwrap().success(), "worker 1 failed");
    assert!(c2.wait().unwrap().success(), "worker 2 failed");

    let (rev, scene) = store.load().unwrap();
    assert_eq!(rev, 61, "1 initial + 30 + 30 must equal 61 revisions");
    assert_eq!(store.log().unwrap().len(), 61);
    assert_eq!(scene["objects"][8]["step"], json!(30), "person last value must be 30");
    assert_eq!(scene["objects"][3]["step"], json!(30), "hall last value must be 30");

    // Every single revision snapshot 1..=61 must be intact and readable.
    for r in 1..=61 {
        assert!(store.at(r).is_ok(), "revision {r} missing or unreadable");
    }
}

/// Child worker for concurrent `--expect-rev` race test.
#[test]
fn expect_rev_race_worker_entry() {
    if std::env::var("RENDOM_RACE_WORKER").ok().as_deref() != Some("1") {
        return;
    }
    use std::io::Write;
    let scene_path = PathBuf::from(std::env::var("RENDOM_RACE_SCENE").unwrap());
    let key = std::env::var("RENDOM_RACE_KEY").unwrap();
    let val: i64 = std::env::var("RENDOM_RACE_VAL").unwrap().parse().unwrap();
    let expect_rev: u64 = std::env::var("RENDOM_RACE_EXPECT").unwrap().parse().unwrap();

    println!("READY");
    let _ = std::io::stdout().flush();
    let mut go = String::new();
    std::io::stdin().read_line(&mut go).unwrap();

    let store = SceneStore::open(&scene_path);
    match store.set(
        &[(key.as_str(), json!(val))],
        &MutateOptions {
            dry_run: false,
            expect_rev: Some(expect_rev),
        },
        &NoopHook,
    ) {
        Ok(res) => println!("RESULT|OK|{}", res.rev),
        Err(err) => {
            let present = err
                .details
                .as_ref()
                .and_then(|d| d.get("present_rev"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            println!("RESULT|ERR|{}|{}", err.code, present);
        }
    }
    let _ = std::io::stdout().flush();
}

#[test]
fn two_processes_same_moment_with_expect_rev_one_wins_and_other_gets_rev_conflict() {
    use std::io::Write;
    let dir = TempDir::new().unwrap();
    let scene_path = dir.path().join("castle.json");
    let store = SceneStore::create(&scene_path, castle_scene(), &NoopHook).unwrap();
    let exe = std::env::current_exe().unwrap();

    // Repeat 5 synchronized rounds to prove deterministic single-winner serialization.
    for round in 1..=5u64 {
        let cur_rev = store.rev().unwrap();
        assert_eq!(cur_rev, round);

        let spawn_racer = |key: &str, val: u64| {
            Command::new(&exe)
                .args(["--exact", "expect_rev_race_worker_entry", "--nocapture"])
                .env("RENDOM_RACE_WORKER", "1")
                .env("RENDOM_RACE_SCENE", &scene_path)
                .env("RENDOM_RACE_KEY", key)
                .env("RENDOM_RACE_VAL", val.to_string())
                .env("RENDOM_RACE_EXPECT", cur_rev.to_string())
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit())
                .spawn()
                .expect("spawn race worker")
        };

        let mut c1 = spawn_racer("person.race", round * 10 + 1);
        let mut c2 = spawn_racer("hall.race", round * 10 + 2);

        let mut r1 = BufReader::new(c1.stdout.take().unwrap());
        let mut r2 = BufReader::new(c2.stdout.take().unwrap());
        wait_for_line(&mut r1, "READY");
        wait_for_line(&mut r2, "READY");

        writeln!(c1.stdin.as_mut().unwrap(), "GO").unwrap();
        writeln!(c2.stdin.as_mut().unwrap(), "GO").unwrap();
        drop(c1.stdin.take());
        drop(c2.stdin.take());

        let res1 = read_prefixed_line(&mut r1, "RESULT|");
        let res2 = read_prefixed_line(&mut r2, "RESULT|");
        assert!(c1.wait().unwrap().success());
        assert!(c2.wait().unwrap().success());

        let expected_ok = format!("OK|{}", cur_rev + 1);
        let expected_err = format!("ERR|scene.rev_conflict|{}", cur_rev + 1);
        let outcomes = [res1, res2];
        let wins = outcomes.iter().filter(|o| **o == expected_ok).count();
        let conflicts = outcomes.iter().filter(|o| **o == expected_err).count();
        assert_eq!(
            (wins, conflicts),
            (1, 1),
            "round {round}: expected 1 win and 1 rev_conflict, got {outcomes:?}"
        );
        assert_eq!(store.rev().unwrap(), cur_rev + 1);
    }
}

#[test]
fn killed_lock_holder_causes_scene_busy_while_alive_and_releases_on_death() {
    let dir = TempDir::new().unwrap();
    let scene_path = dir.path().join("castle.json");
    let store = SceneStore::create(&scene_path, castle_scene(), &NoopHook).unwrap();
    let exe = std::env::current_exe().unwrap();

    // Start a real child writer that acquires the exclusive OS lock and pauses mid-write.
    let mut child = Command::new(&exe)
        .args(["--exact", "kill_worker_entry", "--nocapture"])
        .env("RENDOM_KILL_WORKER", "1")
        .env("RENDOM_KILL_SCENE", &scene_path)
        .env("RENDOM_KILL_CHUNK", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn lock holder");

    let pid = child.id();
    let mut reader = BufReader::new(child.stdout.take().unwrap());
    let info = read_prefixed_line(&mut reader, "MID_WRITE|");
    let tmp_path = PathBuf::from(info.split('|').next().unwrap());

    // While child holds the OS lock, another writer with a short timeout gets `scene.busy`.
    let busy_store = SceneStore::open(&scene_path)
        .with_lock_timeout(std::time::Duration::from_millis(120));
    let busy_err = busy_store
        .set(&[("seed", json!(777))], &MutateOptions::default(), &NoopHook)
        .unwrap_err();
    assert_eq!(busy_err.code, "scene.busy");
    assert_eq!(busy_err.exit_code, ExitCode::Conflict);
    assert!(!busy_err.next.is_empty());

    // Kill the holder by exact PID; the OS releases its lock automatically.
    kill_exact_pid(pid);
    let status = child.wait().expect("wait for killed lock holder");
    assert!(!status.success());
    let _ = fs::remove_file(&tmp_path);

    // Next writer is NOT blocked: reconciles the killed write and commits rev 2 cleanly.
    let res = SceneStore::open(&scene_path)
        .with_lock_timeout(std::time::Duration::from_millis(500))
        .set(&[("seed", json!(777))], &MutateOptions::default(), &NoopHook)
        .unwrap();
    assert_eq!(res.rev, 2);
    assert_eq!(store.load().unwrap().1["seed"], json!(777));
}

fn wait_for_line(reader: &mut BufReader<impl std::io::Read>, expected: &str) {
    let mut line = String::new();
    while reader.read_line(&mut line).unwrap() > 0 {
        if line.trim() == expected {
            return;
        }
        line.clear();
    }
    panic!("child exited before printing '{expected}'");
}

fn read_prefixed_line(reader: &mut BufReader<impl std::io::Read>, prefix: &str) -> String {
    let mut line = String::new();
    while reader.read_line(&mut line).unwrap() > 0 {
        if let Some(rest) = line.trim().strip_prefix(prefix) {
            return rest.to_string();
        }
        line.clear();
    }
    panic!("child exited before printing prefix '{prefix}'");
}

#[test]
fn translated_lines_share_a_staged_scene_and_commit_one_revision() {
    use rendom_store::parse_batch_line;

    let dir = TempDir::new().unwrap();
    let path = dir.path().join("castle.json");
    let store = SceneStore::create(&path, castle_scene(), &NoopHook).unwrap().by("anna");
    let before = fs::read(&path).unwrap();
    let result = store.apply_translated(
        "apply staged lines",
        &MutateOptions::default(),
        &NoopHook,
        |batch| -> Result<(), rendom_store::StoreError> {
            batch.push(1, parse_batch_line("add objects {\"name\":\"new_box\",\"yaw\":10}", 1));
            assert_eq!(batch.scene()?["objects"].as_array().unwrap().last().unwrap()["yaw"], 10);
            batch.push(2, parse_batch_line("set new_box.yaw 30", 2));
            assert_eq!(batch.scene()?["objects"].as_array().unwrap().last().unwrap()["yaw"], 30);
            assert_eq!(fs::read(&path).unwrap(), before);
            Ok(())
        },
    ).unwrap().unwrap().0;
    assert_eq!(result.rev, result.previous_rev + 1);
    store.undo(None, &MutateOptions::default(), &NoopHook).unwrap();
    assert_eq!(fs::read(path).unwrap(), before);
}

#[test]
fn translated_lines_keep_parse_error_precedence_without_writing() {
    use rendom_store::parse_batch_line;

    let dir = TempDir::new().unwrap();
    let path = dir.path().join("castle.json");
    let store = SceneStore::create(&path, castle_scene(), &NoopHook).unwrap();
    let before = snapshot_tree(dir.path());
    let result = store.apply_translated(
        "apply staged lines",
        &MutateOptions::default(),
        &NoopHook,
        |batch| -> Result<(), rendom_store::StoreError> {
            batch.push(1, parse_batch_line("set missing.yaw 40", 1));
            let bad_target = batch.scene().unwrap_err();
            assert_eq!(bad_target.code, "scene.unknown_name");
            assert_eq!(bad_target.details.unwrap()["line"], 1);
            batch.push(2, parse_batch_line("fly away", 2));
            Ok(())
        },
    ).unwrap_err();
    assert_eq!(result.code, "scene.apply_syntax");
    assert_eq!(result.details.unwrap()["line"], 2);
    assert_eq!(snapshot_tree(dir.path()), before);
}
