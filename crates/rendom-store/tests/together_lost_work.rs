//! Lost-work and multi-author tests for Part B ("Together").
//!
//! Covers every ugly case:
//! - Two authors at once (different keys merge, same key later wins + told + 1 undo away)
//! - `--expect-rev`, `lock`, and `hold` keep hard refusals under `later_wins`
//! - Per-author selective undo (`undo_own`) never clobbers another author's work
//! - Whole-file rewrite compared value-by-value against base (`merge_document` / `merge_from_base`)
//! - Delete against move in both orders: delete wins, move kept with it, undo restores at new place
//! - Window dirty while `scene.json` changes externally (different keys, same key later + "mine again",
//!   whole-file hand rewrite, non-compounding absolute values, owner-only undo)
//! - Saved edits on an older revision (`rendom.edits/1` legacy warning without blind replay,
//!   and `rendom.edits/2` per-value merge)
//! - Gizmo short hold blocks other authors until released
//! - Unmodified old scenes stay byte-for-byte identical until saved

use rendom_store::{
    ChangeOp, EDITS_SCHEMA_V1, EDITS_SCHEMA_V2, FieldChange, LiveEdits, MutateOptions, NoopHook,
    OWNER_AUTHOR, SceneOp, SceneStore, current_time_ms, edits_sidecar_path,
};
use serde_json::{Value, json};
use std::fs;
use tempfile::TempDir;

const OPTS: MutateOptions = MutateOptions {
    dry_run: false,
    expect_rev: None,
};

fn base_scene() -> Value {
    json!({
        "schema": "rendom.scene/1",
        "name": "shared_room",
        "frame": [16, 9],
        "seed": 1,
        "objects": [
            {"name": "floor", "size": [10, 10, 0.2], "at": [0, 0, -0.1], "look": "stone"},
            {"name": "hall", "size": [5, 2, 2], "at": [0, 0, 1], "look": "slate", "yaw": 0},
            {"name": "lamp", "size": [1, 1, 1], "at": [3, 3, 0.5], "look": "brass"},
            {"name": "gate", "size": [2, 1, 2], "at": [-3, 0, 1], "look": "oak", "gap": 1}
        ],
        "looks": {
            "stone": {"kind": "material.plain"},
            "slate": {"kind": "material.plain"},
            "brass": {"kind": "material.plain"},
            "oak": {"kind": "material.plain"}
        },
        "shots": [{"name": "main", "from": 0, "to": 1, "camera": [{"at": 0, "pos": [0, -8, 2], "target": [0, 0, 1], "vfov": 40}]}]
    })
}

fn setup() -> (TempDir, SceneStore) {
    let dir = TempDir::new().unwrap();
    let store = SceneStore::create(dir.path().join("scene.json"), base_scene(), &NoopHook).unwrap();
    (dir, store)
}

fn obj_field(scene: &Value, name: &str, key: &str) -> Option<Value> {
    scene["objects"]
        .as_array()?
        .iter()
        .find(|o| o["name"] == name)
        .and_then(|o| o.get(key))
        .cloned()
}

fn has_obj(scene: &Value, name: &str) -> bool {
    scene["objects"]
        .as_array()
        .is_some_and(|arr| arr.iter().any(|o| o["name"] == name))
}

fn assert_vec3(actual: Option<Value>, expected: [f64; 3]) {
    let arr = actual
        .and_then(|v| v.as_array().cloned())
        .expect("expected 3-element array");
    assert_eq!(arr.len(), 3);
    for i in 0..3 {
        let v = arr[i].as_f64().expect("expected number");
        assert!(
            (v - expected[i]).abs() < 1e-6,
            "axis {i}: got {v}, expected {}",
            expected[i]
        );
    }
}

#[test]
fn two_authors_different_values_stay_and_same_value_later_wins_with_undo_and_notice() {
    let (_dir, store) = setup();
    let anna = store.by("anna").based_on(1).later_wins();
    let bert = store.by("bert").based_on(1).later_wins();

    // Different values on same object and different objects: both stay, always.
    anna.set(&[("hall.look", json!("gold"))], &OPTS, &NoopHook)
        .unwrap();
    bert.set(
        &[("hall.yaw", json!(25)), ("lamp.look", json!("copper"))],
        &OPTS,
        &NoopHook,
    )
    .unwrap();

    let (rev, scene) = store.load().unwrap();
    assert_eq!(rev, 3);
    assert_eq!(obj_field(&scene, "hall", "look"), Some(json!("gold")));
    assert_eq!(obj_field(&scene, "hall", "yaw"), Some(json!(25)));
    assert_eq!(obj_field(&scene, "lamp", "look"), Some(json!("copper")));

    // Same value: bert writes hall.look after anna -> later wins, anna is told, 1 undo away.
    let res = bert
        .set(&[("hall.look", json!("tin"))], &OPTS, &NoopHook)
        .unwrap();
    assert_eq!(res.rev, 4);
    assert_eq!(res.superseded.len(), 1);
    assert_eq!(res.superseded[0].field, "hall.look");
    assert_eq!(res.superseded[0].previous_by, "anna");
    assert_eq!(res.superseded[0].previous_rev, 2);
    assert_eq!(res.superseded[0].previous_value, json!("gold"));
    assert_eq!(res.superseded[0].new_value, json!("tin"));

    // Anna queries notices since her rev 2 and sees bert overwrote her hall.look.
    let notices = store.superseded_for("anna", 2).unwrap();
    assert_eq!(notices.len(), 1);
    assert_eq!(notices[0].by, "bert");
    assert_eq!(notices[0].rev, 4);
    assert_eq!(notices[0].superseded.previous_value, json!("gold"));

    // One undo of rev 4 restores anna's "gold" while keeping bert's other keys intact!
    store.by("bert").undo_rev(4, &OPTS, &NoopHook).unwrap();
    let (_, after_undo) = store.load().unwrap();
    assert_eq!(obj_field(&after_undo, "hall", "look"), Some(json!("gold")));
    assert_eq!(obj_field(&after_undo, "hall", "yaw"), Some(json!(25)));
    assert_eq!(
        obj_field(&after_undo, "lamp", "look"),
        Some(json!("copper"))
    );
}

#[test]
fn expect_rev_lock_and_hold_stay_hard_refusals_even_with_later_wins() {
    let (_dir, store) = setup();
    let anna = store.by("anna");
    let bert = store.by("bert");

    anna.set(&[("hall.look", json!("gold"))], &OPTS, &NoopHook)
        .unwrap();

    // --expect-rev keeps its hard refusal even with later_wins.
    let strict = MutateOptions {
        expect_rev: Some(1),
        ..OPTS
    };
    let err = bert
        .based_on(1)
        .later_wins()
        .set(&[("lamp.look", json!("tin"))], &strict, &NoopHook)
        .unwrap_err();
    assert_eq!(err.code, "scene.rev_conflict");

    // Lock stays a lock even with later_wins.
    anna.lock("hall", "approved", &OPTS).unwrap();
    let err = bert
        .based_on(1)
        .later_wins()
        .set(&[("hall.look", json!("tin"))], &OPTS, &NoopHook)
        .unwrap_err();
    assert_eq!(err.code, "scene.locked");
    anna.unlock("hall", &OPTS).unwrap();

    // Gizmo short hold blocks other authors until released.
    store
        .by(OWNER_AUTHOR)
        .hold("lamp", "gizmo drag", &OPTS)
        .unwrap();
    let err = bert
        .based_on(1)
        .later_wins()
        .move_by("lamp", [1.0, 0.0, 0.0], &OPTS, &NoopHook)
        .unwrap_err();
    assert_eq!(err.code, "scene.held");

    // Whole-file merge also respects active hold!
    let mut rewritten = base_scene();
    rewritten["objects"][2]["at"] = json!([9, 3, 0.5]);
    let err = bert
        .based_on(1)
        .later_wins()
        .merge_document(&rewritten, &OPTS, &NoopHook)
        .unwrap_err();
    assert_eq!(err.code, "scene.held");

    // Release hold -> bert can move lamp now.
    store.by(OWNER_AUTHOR).release("lamp", &OPTS).unwrap();
    bert.based_on(1)
        .later_wins()
        .move_by("lamp", [1.0, 0.0, 0.0], &OPTS, &NoopHook)
        .unwrap();
    assert_vec3(obj_field(&store.load().unwrap().1, "lamp", "at"), [4.0, 3.0, 0.5]);
}

#[test]
fn per_author_undo_touches_only_own_steps_and_never_clobbers_other_authors() {
    let (_dir, store) = setup();
    let owner = store.by(OWNER_AUTHOR);
    let anna = store.by("anna");

    // Rev 2 (owner): hall.look = "gold"
    owner
        .set(&[("hall.look", json!("gold"))], &OPTS, &NoopHook)
        .unwrap();
    // Rev 3 (anna): lamp.look = "copper"
    anna.set(&[("lamp.look", json!("copper"))], &OPTS, &NoopHook)
        .unwrap();
    // Rev 4 (owner): gate.gap = 5
    owner
        .set(&[("gate.gap", json!(5))], &OPTS, &NoopHook)
        .unwrap();
    // Rev 5 (anna): hall.yaw = 30
    anna.set(&[("hall.yaw", json!(30))], &OPTS, &NoopHook)
        .unwrap();

    // Owner undoes once -> ONLY gate.gap reverts (5 -> 1); anna's lamp.look & hall.yaw stay!
    let u1 = owner.undo_own(&OPTS, &NoopHook).unwrap();
    assert!(!u1.noop);
    let scene1 = store.load().unwrap().1;
    assert_eq!(obj_field(&scene1, "gate", "gap"), Some(json!(1)));
    assert_eq!(obj_field(&scene1, "hall", "look"), Some(json!("gold")));
    assert_eq!(obj_field(&scene1, "lamp", "look"), Some(json!("copper")));
    assert_eq!(obj_field(&scene1, "hall", "yaw"), Some(json!(30)));

    // Now anna overwrites hall.look = "marble" (rev 7) BEFORE owner's second undo.
    anna.set(&[("hall.look", json!("marble"))], &OPTS, &NoopHook)
        .unwrap();

    // Owner undoes again (targeting rev 2 where owner set hall.look = "gold"):
    // because anna has since set hall.look = "marble", owner's undo MUST NOT clobber anna!
    let _u2 = owner.undo_own(&OPTS, &NoopHook).unwrap();
    let scene2 = store.load().unwrap().1;
    assert_eq!(obj_field(&scene2, "hall", "look"), Some(json!("marble")));
    assert_eq!(obj_field(&scene2, "lamp", "look"), Some(json!("copper")));
    assert_eq!(obj_field(&scene2, "hall", "yaw"), Some(json!(30)));

    // Owner has no more steps left -> noop.
    let u3 = owner.undo_own(&OPTS, &NoopHook).unwrap();
    assert!(u3.noop);

    // Anna undoes her own rev 7 ("marble" -> "gold") -> restores owner's "gold" cleanly!
    anna.undo_own(&OPTS, &NoopHook).unwrap();
    let scene3 = store.load().unwrap().1;
    assert_eq!(obj_field(&scene3, "hall", "look"), Some(json!("gold")));
    assert_eq!(obj_field(&scene3, "hall", "yaw"), Some(json!(30)));
}

#[test]
fn agent_whole_file_rewrite_compared_against_base_changes_only_real_edits() {
    let (_dir, store) = setup();
    let (base_rev, mut agent_copy) = store.load().unwrap();
    assert_eq!(base_rev, 1);

    // Meanwhile owner moves lamp and changes gate.gap (rev 2).
    store
        .by(OWNER_AUTHOR)
        .set(
            &[("lamp.at", json!([9, 3, 0.5])), ("gate.gap", json!(4))],
            &OPTS,
            &NoopHook,
        )
        .unwrap();

    // Agent rewrites its stale copy of the whole scene, changing ONLY hall.look -> "obsidian".
    agent_copy["objects"][1]["look"] = json!("obsidian");
    let res = store
        .by("agent")
        .based_on(base_rev)
        .later_wins()
        .merge_document(&agent_copy, &OPTS, &NoopHook)
        .unwrap();
    assert_eq!(res.changed.len(), 1);
    assert_eq!(res.changed[0].what, "hall.look");

    let (_, final_scene) = store.load().unwrap();
    assert_eq!(
        obj_field(&final_scene, "hall", "look"),
        Some(json!("obsidian"))
    );
    // Owner's untouched changes survived 100%!
    assert_eq!(
        obj_field(&final_scene, "lamp", "at"),
        Some(json!([9, 3, 0.5]))
    );
    assert_eq!(obj_field(&final_scene, "gate", "gap"), Some(json!(4)));
}

#[test]
fn delete_against_move_both_orders_delete_wins_and_undo_restores_at_new_place() {
    // Order A: Anna moves lamp first (rev 2), Bert (based on rev 1) deletes lamp (rev 3).
    {
        let (_dir, store) = setup();
        store
            .by("anna")
            .based_on(1)
            .later_wins()
            .set(&[("lamp.at", json!([7, 3, 0.5]))], &OPTS, &NoopHook)
            .unwrap();
        let rm_res = store
            .by("bert")
            .based_on(1)
            .later_wins()
            .rm("lamp", &OPTS, &NoopHook)
            .unwrap();
        assert!(!has_obj(&store.load().unwrap().1, "lamp"));
        assert!(!rm_res.superseded.is_empty());

        // Undoing the delete brings lamp back at its NEW moved place [7, 3, 0.5]!
        store
            .by("bert")
            .undo_rev(rm_res.rev, &OPTS, &NoopHook)
            .unwrap();
        let scene = store.load().unwrap().1;
        assert!(has_obj(&scene, "lamp"));
        assert_eq!(obj_field(&scene, "lamp", "at"), Some(json!([7, 3, 0.5])));
    }

    // Order B: Bert deletes lamp first (rev 2), Anna (based on rev 1) moves lamp (rev 3).
    {
        let (_dir, store) = setup();
        let _rm_res = store
            .by("bert")
            .based_on(1)
            .later_wins()
            .rm("lamp", &OPTS, &NoopHook)
            .unwrap();
        assert!(!has_obj(&store.load().unwrap().1, "lamp"));

        let move_res = store
            .by("anna")
            .based_on(1)
            .later_wins()
            .move_by("lamp", [4.0, 0.0, 0.0], &OPTS, &NoopHook)
            .unwrap();
        // Delete STILL wins in the live scene!
        assert!(!has_obj(&store.load().unwrap().1, "lamp"));
        // And the move was kept with the deleted entity!
        assert_eq!(move_res.kept_removed.len(), 1);
        assert_eq!(move_res.kept_removed[0].name, "lamp");
        assert_vec3(
            Some(move_res.kept_removed[0].snapshot["at"].clone()),
            [7.0, 3.0, 0.5],
        );

        // Undoing Bert's delete brings lamp back at Anna's NEW place [7.0, 3.0, 0.5]!
        store.by("bert").undo_own(&OPTS, &NoopHook).unwrap();
        let scene = store.load().unwrap().1;
        assert!(has_obj(&scene, "lamp"));
        assert_vec3(obj_field(&scene, "lamp", "at"), [7.0, 3.0, 0.5]);
    }
}

#[test]
fn dirty_window_survives_external_edits_and_whole_file_rewrite_without_compounding() {
    let (_dir, store) = setup();
    let (rev1, scene1) = store.load().unwrap();
    let mut live = LiveEdits::new(rev1);

    // Owner moves lamp by +2 in X -> recorded as ABSOLUTE [5, 3, 0.5], NOT relative --by!
    let t_owner = current_time_ms();
    live.record_ops_as_absolute(
        &store,
        &scene1,
        &[SceneOp::Move {
            name: "lamp".into(),
            by: [2.0, 0.0, 0.0],
        }],
        "move lamp",
        rev1,
        t_owner,
    )
    .unwrap();
    assert!(live.dirty());
    assert_eq!(live.steps[0].changes[0].what, "lamp.at");
    assert_vec3(live.steps[0].changes[0].to.clone(), [5.0, 3.0, 0.5]);

    // External agent edits hall.look via store (rev 2) AND rewrites scene.json on disk (rev 3)
    // modifying gate.gap while leaving lamp at [3, 3, 0.5].
    store
        .by("anna")
        .set(&[("hall.look", json!("marble"))], &OPTS, &NoopHook)
        .unwrap();
    let mut disk_doc = store.load().unwrap().1;
    disk_doc["objects"][3]["gap"] = json!(9);
    fs::write(store.path(), serde_json::to_string_pretty(&disk_doc).unwrap()).unwrap();

    let (latest_rev, latest_scene) = store.load().unwrap();
    let since = store.changes_since(rev1).unwrap().revisions;

    // Overlaying multiple times NEVER compounds lamp.at!
    let out1 = live.overlay_onto(&latest_scene, latest_rev, &since).unwrap();
    let out2 = live.overlay_onto(&latest_scene, latest_rev, &since).unwrap();
    assert_eq!(out1.scene, out2.scene);
    assert_vec3(obj_field(&out1.scene, "lamp", "at"), [5.0, 3.0, 0.5]);
    assert_eq!(
        obj_field(&out1.scene, "hall", "look"),
        Some(json!("marble"))
    );
    assert_eq!(obj_field(&out1.scene, "gate", "gap"), Some(json!(9)));

    // Owner Ctrl+Z undoes ONLY owner's step, preserving anna's hall.look and outside gate.gap!
    assert!(live.undo());
    let after_undo = live.overlay_onto(&latest_scene, latest_rev, &since).unwrap();
    assert_vec3(obj_field(&after_undo.scene, "lamp", "at"), [3.0, 3.0, 0.5]);
    assert_eq!(
        obj_field(&after_undo.scene, "hall", "look"),
        Some(json!("marble"))
    );
    assert_eq!(obj_field(&after_undo.scene, "gate", "gap"), Some(json!(9)));

    // Redo and commit to store as author "owner": both owner & external changes live in scene.json!
    assert!(live.redo());
    let commit = live.commit_to_store(&store, &OPTS, &NoopHook).unwrap();
    assert!(!live.dirty());
    assert_eq!(commit.changed.len(), 1);
    assert_eq!(commit.changed[0].what, "lamp.at");
    let committed = store.load().unwrap().1;
    assert_vec3(obj_field(&committed, "lamp", "at"), [5.0, 3.0, 0.5]);
    assert_eq!(
        obj_field(&committed, "hall", "look"),
        Some(json!("marble"))
    );
    assert_eq!(obj_field(&committed, "gate", "gap"), Some(json!(9)));
}

#[test]
fn window_unsaved_same_key_agent_later_wins_with_one_click_mine_again() {
    let (_dir, store) = setup();
    let (rev1, _scene1) = store.load().unwrap();
    let mut live = LiveEdits::new(rev1);

    // Owner edits lamp.at earlier (timestamp 1_000 ms).
    live.record_step(
        "move lamp",
        rev1,
        1_000,
        vec![FieldChange {
            op: ChangeOp::Changed,
            what: "lamp.at".into(),
            from: Some(json!([3, 3, 0.5])),
            to: Some(json!([5.0, 3.0, 0.5])),
        }],
    );

    // Agent writes lamp.at LATER (current wall clock >> 1_000 ms).
    store
        .by("anna")
        .set(&[("lamp.at", json!([8.0, 3.0, 0.5]))], &OPTS, &NoopHook)
        .unwrap();

    let (latest_rev, latest_scene) = store.load().unwrap();
    let since = store.changes_since(rev1).unwrap().revisions;

    // Agent's LATER write wins on screen, and owner gets a superseded notice for "Mine again"!
    let outcome = live.overlay_onto(&latest_scene, latest_rev, &since).unwrap();
    assert_eq!(
        obj_field(&outcome.scene, "lamp", "at"),
        Some(json!([8.0, 3.0, 0.5]))
    );
    assert_eq!(outcome.superseded.len(), 1);
    assert_eq!(outcome.superseded[0].field, "lamp.at");
    assert_eq!(outcome.superseded[0].their_by, "anna");
    assert_eq!(
        outcome.superseded[0].mine_value,
        Some(json!([5.0, 3.0, 0.5]))
    );

    // One-click "Mine again" restores owner's value at a newer timestamp!
    let now_later = current_time_ms() + 10_000;
    assert!(live.reclaim("lamp.at", now_later, latest_rev));
    let reclaimed = live.overlay_onto(&latest_scene, latest_rev, &since).unwrap();
    assert_eq!(
        obj_field(&reclaimed.scene, "lamp", "at"),
        Some(json!([5.0, 3.0, 0.5]))
    );
    assert!(reclaimed.superseded.is_empty());
}

#[test]
fn window_unsaved_move_and_external_delete_keeps_move_until_delete_undone() {
    let (_dir, store) = setup();
    let (rev1, scene1) = store.load().unwrap();
    let mut live = LiveEdits::new(rev1);

    live.record_ops_as_absolute(
        &store,
        &scene1,
        &[SceneOp::Move {
            name: "lamp".into(),
            by: [4.0, 0.0, 0.0],
        }],
        "move lamp",
        rev1,
        current_time_ms(),
    )
    .unwrap();

    // Agent deletes lamp on disk (rev 2).
    store.by("bert").rm("lamp", &OPTS, &NoopHook).unwrap();
    let (rev2, scene2) = store.load().unwrap();
    let since2 = store.changes_since(rev1).unwrap().revisions;

    // Delete wins in the window, and owner's move is kept with it!
    let out2 = live.overlay_onto(&scene2, rev2, &since2).unwrap();
    assert!(!has_obj(&out2.scene, "lamp"));
    assert_eq!(out2.kept_removed.len(), 1);
    assert_vec3(
        Some(out2.kept_removed[0].snapshot["at"].clone()),
        [7.0, 3.0, 0.5],
    );

    // Agent undoes the delete (rev 3) -> lamp returns in the window AT ITS NEW MOVED PLACE!
    store.by("bert").undo_own(&OPTS, &NoopHook).unwrap();
    let (rev3, scene3) = store.load().unwrap();
    let since3 = store.changes_since(rev1).unwrap().revisions;
    let out3 = live.overlay_onto(&scene3, rev3, &since3).unwrap();
    assert!(has_obj(&out3.scene, "lamp"));
    assert_vec3(obj_field(&out3.scene, "lamp", "at"), [7.0, 3.0, 0.5]);
}

#[test]
fn saved_edits_on_older_revision_legacy_v1_warns_without_blind_replay_and_v2_merges() {
    // 1. Old rendom.edits/1 (relative command, no base_rev) opened on a newer revision.
    {
        let (_dir, store) = setup();
        let sidecar = edits_sidecar_path(store.path());
        let old_v1 = json!({
            "schema": EDITS_SCHEMA_V1,
            "commands": ["move \"lamp\" --by 2 0 0"]
        });
        fs::write(&sidecar, serde_json::to_vec_pretty(&old_v1).unwrap()).unwrap();

        // Scene advances to rev 2 (another author moved lamp).
        store
            .by("anna")
            .move_by("lamp", [5.0, 0.0, 0.0], &OPTS, &NoopHook)
            .unwrap();
        let (rev2, scene2) = store.load().unwrap();
        assert_eq!(rev2, 2);

        // Opening old sidecar on rev 2 succeeds, warns explicitly, and does NOT blindly replay!
        let mut loaded = LiveEdits::load_sidecar(store.path(), rev2).unwrap();
        assert!(loaded.legacy_notice.is_some());
        let notice = loaded.legacy_notice.as_ref().unwrap();
        assert_eq!(notice.relative_commands, 1);
        assert_eq!(notice.current_rev, 2);
        assert!(notice.message.contains("no base revision"));

        let out = loaded.edits.overlay_onto(&scene2, rev2, &[]).unwrap();
        // lamp stays at anna's [8, 3, 0.5] — NOT blindly compounded to [10, 3, 0.5]!
        assert_vec3(obj_field(&out.scene, "lamp", "at"), [8.0, 3.0, 0.5]);
    }

    // 2. New rendom.edits/2 (absolute per-value with base_rev) saved on rev 1, opened on rev 2.
    {
        let (_dir, store) = setup();
        let (rev1, scene1) = store.load().unwrap();
        let mut live = LiveEdits::new(rev1);
        live.record_ops_as_absolute(
            &store,
            &scene1,
            &[SceneOp::Move {
                name: "lamp".into(),
                by: [2.0, 0.0, 0.0],
            }],
            "move lamp",
            rev1,
            current_time_ms(),
        )
        .unwrap();
        let saved_path = live.save_sidecar(store.path()).unwrap();
        let saved_json: Value =
            serde_json::from_str(&fs::read_to_string(&saved_path).unwrap()).unwrap();
        assert_eq!(saved_json["schema"], EDITS_SCHEMA_V2);
        assert_eq!(saved_json["base_rev"], 1);

        // Meanwhile anna edits hall.look on rev 2.
        store
            .by("anna")
            .set(&[("hall.look", json!("gold"))], &OPTS, &NoopHook)
            .unwrap();
        let (rev2, scene2) = store.load().unwrap();
        let since = store.changes_since(rev1).unwrap().revisions;

        // Reopen sidecar onto rev 2: merges cleanly per key!
        let mut reopened = LiveEdits::load_sidecar(store.path(), rev2).unwrap();
        assert!(reopened.legacy_notice.is_none());
        let out = reopened.edits.overlay_onto(&scene2, rev2, &since).unwrap();
        assert_vec3(obj_field(&out.scene, "lamp", "at"), [5.0, 3.0, 0.5]);
        assert_eq!(
            obj_field(&out.scene, "hall", "look"),
            Some(json!("gold"))
        );
    }
}

#[test]
fn old_scene_stays_byte_for_byte_identical_during_read_and_unsaved_overlay() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("legacy.scene.json");
    let raw_bytes = b"{\n  \"schema\": \"rendom.scene/1\",\n  \"name\": \"old\",\n  \"objects\": [{\"name\": \"box\", \"at\": [0, 0, 0], \"size\": [1, 1, 1]}]\n}\n";
    fs::write(&path, raw_bytes).unwrap();

    let store = SceneStore::open(&path);
    let (rev, scene) = store.load().unwrap();
    assert_eq!(rev, 0);
    let mut live = LiveEdits::new(rev);
    live.record_ops_as_absolute(
        &store,
        &scene,
        &[SceneOp::Move {
            name: "box".into(),
            by: [1.0, 0.0, 0.0],
        }],
        "move box",
        rev,
        current_time_ms(),
    )
    .unwrap();
    let out = live.overlay_onto(&scene, rev, &[]).unwrap();
    assert_vec3(obj_field(&out.scene, "box", "at"), [1.0, 0.0, 0.0]);

    // File on disk is still byte-for-byte identical, and no .history directory was created!
    assert_eq!(fs::read(&path).unwrap(), raw_bytes);
    assert!(!store.history_dir().exists());
}

#[test]
fn legacy_v1_open_then_save_keeps_file_byte_equal_and_apply_legacy_works() {
    let (_dir, store) = setup();
    let sidecar = edits_sidecar_path(store.path());
    let raw_v1 = b"{\n  \"schema\": \"rendom.edits/1\",\n  \"commands\": [\n    \"move \\\"lamp\\\" --by 2 0 0\"\n  ]\n}\n";
    fs::write(&sidecar, raw_v1).unwrap();

    // Advance scene to rev 2 so legacy v1 is read onto another revision.
    store
        .by("anna")
        .set(&[("hall.look", json!("marble"))], &OPTS, &NoopHook)
        .unwrap();
    let (rev2, scene2) = store.load().unwrap();
    assert_eq!(rev2, 2);

    // Open legacy v1 -> notice present, steps empty.
    let mut loaded = LiveEdits::load_sidecar(store.path(), rev2).unwrap();
    assert!(loaded.legacy_notice.is_some());
    assert!(!loaded.edits.dirty());

    // Calling Save (and draft auto-save) MUST NOT delete or alter the legacy file!
    let save_res = loaded.edits.commit_to_store(&store, &OPTS, &NoopHook).unwrap();
    assert!(save_res.noop);
    assert!(loaded.edits.save_draft_sidecar(store.path()).unwrap().is_none());
    assert!(sidecar.exists(), "legacy rendom.edits/1 file was deleted on Save!");
    assert_eq!(
        fs::read(&sidecar).unwrap(),
        raw_v1,
        "legacy rendom.edits/1 bytes changed!"
    );

    // Explicit apply_legacy imports the legacy edits as absolute values, and saving NOW commits
    // them into scene.json AND removes the old file!
    let applied = loaded
        .edits
        .apply_legacy(&store, &scene2, rev2, current_time_ms())
        .unwrap();
    assert!(applied);
    assert!(loaded.edits.dirty());
    let commit = loaded.edits.commit_to_store(&store, &OPTS, &NoopHook).unwrap();
    assert!(!commit.noop);
    let (_, after) = store.load().unwrap();
    assert_vec3(obj_field(&after, "lamp", "at"), [5.0, 3.0, 0.5]);
    assert_eq!(obj_field(&after, "hall", "look"), Some(json!("marble")));
    assert!(!sidecar.exists(), "applied legacy file should be removed after real commit");
}

#[test]
fn five_steps_then_save_then_undo_and_redo_step_by_step_without_touching_others() {
    let (_dir, store) = setup();
    let (rev1, mut cur) = store.load().unwrap();
    let mut live = LiveEdits::new(rev1);

    // 5 distinct owner steps before Save!
    let moves: [(&str, [f64; 3]); 5] = [
        ("lamp", [1.0, 0.0, 0.0]), // lamp.x: 3 -> 4
        ("lamp", [1.0, 0.0, 0.0]), // lamp.x: 4 -> 5
        ("hall", [0.0, 1.0, 0.0]), // hall.y: 0 -> 1
        ("hall", [0.0, 1.0, 0.0]), // hall.y: 1 -> 2
        ("gate", [0.0, 0.0, 1.0]), // gate.z: 1 -> 2
    ];
    for (i, (name, by)) in moves.iter().enumerate() {
        live.record_ops_as_absolute(
            &store,
            &cur,
            &[SceneOp::Move {
                name: (*name).into(),
                by: *by,
            }],
            format!("step {}", i + 1),
            rev1,
            current_time_ms() + i as u64,
        )
        .unwrap();
        let out = live.overlay_onto(&cur, rev1, &[]).unwrap();
        cur = out.scene;
    }
    assert_eq!(live.steps.len(), 5);

    // Ctrl+S saves all 5 into rev 2 — WITHOUT clearing undo/redo!
    let saved = live.commit_to_store(&store, &OPTS, &NoopHook).unwrap();
    assert_eq!(saved.rev, 2);
    assert!(!live.dirty());
    assert!(live.can_undo());
    assert_eq!(live.steps.len(), 5);

    // Meanwhile Anna edits hall.look = "gold" (rev 3) and lamp.look = "copper" (rev 4).
    store
        .by("anna")
        .set(&[("hall.look", json!("gold"))], &OPTS, &NoopHook)
        .unwrap();
    store
        .by("anna")
        .set(&[("lamp.look", json!("copper"))], &OPTS, &NoopHook)
        .unwrap();

    let (rev4, scene4) = store.load().unwrap();
    let since = store.changes_since(rev1).unwrap().revisions;

    // 1st Ctrl+Z across Save: undoes ONLY step 5 (gate.z 2 -> 1); steps 1..4 & Anna stay!
    assert!(live.undo());
    assert!(live.dirty());
    let u1 = live.overlay_onto(&scene4, rev4, &since).unwrap().scene;
    assert_vec3(obj_field(&u1, "gate", "at"), [-3.0, 0.0, 1.0]);
    assert_vec3(obj_field(&u1, "hall", "at"), [0.0, 2.0, 1.0]);
    assert_vec3(obj_field(&u1, "lamp", "at"), [5.0, 3.0, 0.5]);
    assert_eq!(obj_field(&u1, "hall", "look"), Some(json!("gold")));
    assert_eq!(obj_field(&u1, "lamp", "look"), Some(json!("copper")));

    // 2nd Ctrl+Z across Save: undoes ONLY step 4 (hall.y 2 -> 1); steps 1..3 & Anna stay!
    assert!(live.undo());
    let u2 = live.overlay_onto(&scene4, rev4, &since).unwrap().scene;
    assert_vec3(obj_field(&u2, "hall", "at"), [0.0, 1.0, 1.0]);
    assert_vec3(obj_field(&u2, "lamp", "at"), [5.0, 3.0, 0.5]);

    // Ctrl+Shift+Z (Redo) brings step 4 forward again (hall.y 1 -> 2), step 5 still undone!
    assert!(live.redo());
    let r1 = live.overlay_onto(&scene4, rev4, &since).unwrap().scene;
    assert_vec3(obj_field(&r1, "hall", "at"), [0.0, 2.0, 1.0]);
    assert_vec3(obj_field(&r1, "gate", "at"), [-3.0, 0.0, 1.0]);
    assert_eq!(obj_field(&r1, "hall", "look"), Some(json!("gold")));

    // Save again commits ONLY the reverted gate.z while preserving Anna's edits!
    let saved2 = live.commit_to_store(&store, &OPTS, &NoopHook).unwrap();
    assert!(!saved2.noop);
    let (_, final_scene) = store.load().unwrap();
    assert_vec3(obj_field(&final_scene, "gate", "at"), [-3.0, 0.0, 1.0]);
    assert_vec3(obj_field(&final_scene, "hall", "at"), [0.0, 2.0, 1.0]);
    assert_eq!(
        obj_field(&final_scene, "hall", "look"),
        Some(json!("gold"))
    );
    assert_eq!(
        obj_field(&final_scene, "lamp", "look"),
        Some(json!("copper"))
    );
}

#[test]
fn fresh_session_cannot_undo_prior_sessions_committed_revisions() {
    let (_dir, store) = setup();
    // Prior session saved an edit by "owner" into rev 2.
    store
        .by(OWNER_AUTHOR)
        .set(&[("hall.look", json!("gold"))], &OPTS, &NoopHook)
        .unwrap();
    let (rev2, _) = store.load().unwrap();
    assert_eq!(rev2, 2);

    // Fresh window opens on rev 2: cannot undo prior session!
    let mut fresh = LiveEdits::load_sidecar(store.path(), rev2).unwrap().edits;
    assert!(!fresh.can_undo());
    assert!(!fresh.undo());
    assert_eq!(
        obj_field(&store.load().unwrap().1, "hall", "look"),
        Some(json!("gold"))
    );
}

#[test]
fn crash_recovery_draft_sidecar_reopens_as_unsaved_and_clears_after_real_save() {
    let (_dir, store) = setup();
    let (rev1, scene1) = store.load().unwrap();
    let mut live = LiveEdits::new(rev1);

    live.record_ops_as_absolute(
        &store,
        &scene1,
        &[SceneOp::Move {
            name: "lamp".into(),
            by: [2.0, 0.0, 0.0],
        }],
        "move lamp",
        rev1,
        current_time_ms(),
    )
    .unwrap();
    // Auto-save draft after step completes.
    let draft_path = live.save_draft_sidecar(store.path()).unwrap().unwrap();
    assert!(draft_path.exists());

    // Simulate crash & reopen window -> edits are recovered as UNSAVED (`dirty() == true`)!
    let mut recovered = LiveEdits::load_sidecar(store.path(), rev1).unwrap().edits;
    assert!(recovered.dirty(), "recovered draft must reopen as unsaved");
    assert!(recovered.can_undo());
    let out = recovered.overlay_onto(&scene1, rev1, &[]).unwrap();
    assert_vec3(obj_field(&out.scene, "lamp", "at"), [5.0, 3.0, 0.5]);

    // Real Save commits to scene.json AND removes the draft file!
    let res = recovered.commit_to_store(&store, &OPTS, &NoopHook).unwrap();
    assert!(!res.noop);
    assert!(!recovered.dirty());
    assert!(!draft_path.exists(), "draft sidecar must be removed after real save");
    assert_vec3(
        obj_field(&store.load().unwrap().1, "lamp", "at"),
        [5.0, 3.0, 0.5],
    );
}

#[test]
fn superseded_survives_save_and_mine_again_reclaims_it() {
    let (_dir, store) = setup();
    let (rev1, _) = store.load().unwrap();
    let mut live = LiveEdits::new(rev1);

    // Owner edits both lamp.at and gate.gap earlier (t = 1000).
    live.record_step(
        "move lamp",
        rev1,
        1_000,
        vec![FieldChange {
            op: ChangeOp::Changed,
            what: "lamp.at".into(),
            from: Some(json!([3, 3, 0.5])),
            to: Some(json!([5.0, 3.0, 0.5])),
        }],
    );
    live.record_step(
        "set gate gap",
        rev1,
        1_001,
        vec![FieldChange {
            op: ChangeOp::Changed,
            what: "gate.gap".into(),
            from: Some(json!(1)),
            to: Some(json!(4)),
        }],
    );

    // Anna writes lamp.at LATER (current time >> 1000).
    store
        .by("anna")
        .set(&[("lamp.at", json!([9.0, 3.0, 0.5]))], &OPTS, &NoopHook)
        .unwrap();

    // Save commits gate.gap (owner's uncontested edit), while Anna's lamp.at stands...
    let save_res = live.commit_to_store(&store, &OPTS, &NoopHook).unwrap();
    assert!(!save_res.noop);
    let (rev3, scene3) = store.load().unwrap();
    assert_eq!(obj_field(&scene3, "gate", "gap"), Some(json!(4)));
    assert_vec3(obj_field(&scene3, "lamp", "at"), [9.0, 3.0, 0.5]);

    // ...AND superseded MUST STILL BE REACHABLE AFTER SAVE!
    assert_eq!(
        live.superseded.len(),
        1,
        "Save must not clear superseded owner value!"
    );
    assert_eq!(live.superseded[0].field, "lamp.at");
    assert_eq!(live.superseded[0].their_by, "anna");

    // Clicking "Mine again" AFTER Save still reclaims lamp.at = [5.0, 3.0, 0.5]!
    assert!(live.reclaim("lamp.at", current_time_ms() + 10_000, rev3));
    let since = store.changes_since(rev1).unwrap().revisions;
    let out = live.overlay_onto(&scene3, rev3, &since).unwrap();
    assert_vec3(obj_field(&out.scene, "lamp", "at"), [5.0, 3.0, 0.5]);
    assert!(out.superseded.is_empty());
}

fn keyed_scene() -> Value {
    json!({
        "schema": "rendom.scene/1",
        "name": "keyed_test",
        "frame": [1080, 1920],
        "seed": 1,
        "objects": [
            {
                "name": "pillar",
                "class": "block",
                "size": [1.0, 1.0, 2.0],
                "at": [0.0, 0.0, 1.0],
                "keys": [
                    {"at": 0.0, "pos": [0.0, 0.0, 1.0], "ease": "line"},
                    {"at": 1.0, "pos": [1.0, 0.0, 1.0], "ease": "line"},
                    {"at": 2.0, "pos": [2.0, 0.0, 1.0], "ease": "line"}
                ]
            }
        ],
        "looks": {},
        "shots": [
            {"name": "main", "from": 0, "to": 3, "shutter": 0, "camera": {"pos": [0, -6, 2], "target": [0, 0, 1], "vfov": 34}}
        ]
    })
}

#[test]
fn two_authors_moving_different_keys_of_same_object_both_keep_their_change() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("keyed.scene.json");
    let store = SceneStore::open(&path);
    store
        .by("setup")
        .create_here(keyed_scene(), &rendom_store::CreateOptions::default(), &NoopHook)
        .unwrap();

    // Anna (CLI, base rev 1) moves the 0.0s key's position to [0, 5, 1].
    let anna_keys = json!([
        {"at": 0.0, "pos": [0.0, 5.0, 1.0], "ease": "line"},
        {"at": 1.0, "pos": [1.0, 0.0, 1.0], "ease": "line"},
        {"at": 2.0, "pos": [2.0, 0.0, 1.0], "ease": "line"}
    ]);
    store
        .by("anna")
        .based_on(1)
        .set(&[("pillar.keys", anna_keys)], &OPTS, &NoopHook)
        .unwrap();

    // Bob (CLI, ALSO base rev 1!) moves the 2.0s key to 2.5s and changes its ease to smooth.
    let bob_keys = json!([
        {"at": 0.0, "pos": [0.0, 0.0, 1.0], "ease": "line"},
        {"at": 1.0, "pos": [1.0, 0.0, 1.0], "ease": "line"},
        {"at": 2.5, "pos": [2.0, 0.0, 1.0], "ease": "smooth"}
    ]);
    let res = store
        .by("bob")
        .based_on(1)
        .set(&[("pillar.keys", bob_keys)], &OPTS, &NoopHook)
        .unwrap();
    assert!(res.superseded.is_empty());

    let (_, latest) = store.load().unwrap();
    let keys = latest["objects"][0]["keys"].as_array().unwrap();
    assert_eq!(keys.len(), 3);
    assert_eq!(keys[0]["pos"], json!([0.0, 5.0, 1.0]), "anna's 0s key kept");
    assert_eq!(keys[2]["at"], json!(2.5), "bob's 2.5s key time kept");
    assert_eq!(keys[2]["ease"], json!("smooth"), "bob's ease kept");
}

#[test]
fn key_moved_in_time_by_one_and_changed_by_another_keeps_both() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("keyed_move_and_edit.scene.json");
    let store = SceneStore::open(&path);
    store
        .by("setup")
        .create_here(keyed_scene(), &rendom_store::CreateOptions::default(), &NoopHook)
        .unwrap();

    // Anna (base rev 1) moves the 1.0s key in time to 1.5s.
    let anna_keys = json!([
        {"at": 0.0, "pos": [0.0, 0.0, 1.0], "ease": "line"},
        {"at": 1.5, "pos": [1.0, 0.0, 1.0], "ease": "line"},
        {"at": 2.0, "pos": [2.0, 0.0, 1.0], "ease": "line"}
    ]);
    store
        .by("anna")
        .based_on(1)
        .set(&[("pillar.keys", anna_keys)], &OPTS, &NoopHook)
        .unwrap();

    // Bob (ALSO base rev 1!) edits the 1.0s key's position and sets corner=true.
    let bob_keys = json!([
        {"at": 0.0, "pos": [0.0, 0.0, 1.0], "ease": "line"},
        {"at": 1.0, "pos": [4.0, 2.0, 1.0], "ease": "line", "corner": true},
        {"at": 2.0, "pos": [2.0, 0.0, 1.0], "ease": "line"}
    ]);
    let res = store
        .by("bob")
        .based_on(1)
        .set(&[("pillar.keys", bob_keys)], &OPTS, &NoopHook)
        .unwrap();
    assert!(res.superseded.is_empty());

    let (_, latest) = store.load().unwrap();
    let keys = latest["objects"][0]["keys"].as_array().unwrap();
    assert_eq!(keys.len(), 3);
    assert_eq!(keys[1]["at"], json!(1.5), "anna's moved time preserved");
    assert_eq!(keys[1]["pos"], json!([4.0, 2.0, 1.0]), "bob's pose preserved");
    assert_eq!(keys[1]["corner"], json!(true), "bob's corner preserved");
}

#[test]
fn window_key_edits_merge_with_agent_mine_again_and_undo_across_save() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("window_keys.scene.json");
    let store = SceneStore::open(&path);
    store
        .by("setup")
        .create_here(keyed_scene(), &rendom_store::CreateOptions::default(), &NoopHook)
        .unwrap();
    let (rev1, scene1) = store.load().unwrap();

    // Owner edits 1.0s key pos -> [3, 0, 1] and 2.0s key ease -> "smooth" at t=1000.
    let mut live = LiveEdits::new(rev1);
    let owner_keys = json!([
        {"at": 0.0, "pos": [0.0, 0.0, 1.0], "ease": "line"},
        {"at": 1.0, "pos": [3.0, 0.0, 1.0], "ease": "line"},
        {"at": 2.0, "pos": [2.0, 0.0, 1.0], "ease": "smooth"}
    ]);
    live.record_ops_as_absolute(
        &store,
        &scene1,
        &[SceneOp::Set {
            path: "pillar.keys".into(),
            value: owner_keys,
        }],
        "edit keys",
        rev1,
        1_000,
    )
    .unwrap();

    // Anna LATER edits 0.0s key (different key) AND 1.0s key pos -> [9, 0, 1] (same key sub-field!).
    let anna_keys = json!([
        {"at": 0.0, "pos": [0.0, 7.0, 1.0], "ease": "line"},
        {"at": 1.0, "pos": [9.0, 0.0, 1.0], "ease": "line"},
        {"at": 2.0, "pos": [2.0, 0.0, 1.0], "ease": "line"}
    ]);
    store
        .by("anna")
        .based_on(1)
        .set(&[("pillar.keys", anna_keys)], &OPTS, &NoopHook)
        .unwrap();

    let (rev2, scene2) = store.load().unwrap();
    let since = store.changes_since(rev1).unwrap().revisions;
    let out = live.overlay_onto(&scene2, rev2, &since).unwrap();
    let keys = out.scene["objects"][0]["keys"].as_array().unwrap();
    assert_eq!(keys[0]["pos"], json!([0.0, 7.0, 1.0]), "anna's 0s key kept");
    assert_eq!(keys[1]["pos"], json!([9.0, 0.0, 1.0]), "anna's later 1s pos wins");
    assert_eq!(keys[2]["ease"], json!("smooth"), "owner's 2s ease kept");
    assert_eq!(out.superseded.len(), 1);
    assert_eq!(out.superseded[0].field, "pillar.keys@1s.pos");

    // Click "Mine again" on pillar.keys@1s.pos -> reclaims JUST 1s.pos, keeping anna's 0s key!
    assert!(live.reclaim("pillar.keys@1s.pos", current_time_ms() + 10_000, rev2));
    let out2 = live.overlay_onto(&scene2, rev2, &since).unwrap();
    let keys2 = out2.scene["objects"][0]["keys"].as_array().unwrap();
    assert_eq!(keys2[0]["pos"], json!([0.0, 7.0, 1.0]), "anna's 0s key STILL kept");
    assert_eq!(keys2[1]["pos"], json!([3.0, 0.0, 1.0]), "owner reclaimed 1s pos");
    assert_eq!(keys2[2]["ease"], json!("smooth"), "owner 2s ease STILL kept");

    // Save -> then Ctrl+Z once undoes ONLY the reclaim (1s back to anna's [9,0,1]), keeping anna's 0s key!
    live.commit_to_store(&store, &OPTS, &NoopHook).unwrap();
    assert!(live.undo());
    let (rev3, scene3) = store.load().unwrap();
    let since3 = store.changes_since(rev1).unwrap().revisions;
    let out3 = live.overlay_onto(&scene3, rev3, &since3).unwrap();
    let keys3 = out3.scene["objects"][0]["keys"].as_array().unwrap();
    assert_eq!(keys3[0]["pos"], json!([0.0, 7.0, 1.0]), "anna's 0s key untouched by owner undo");
    assert_eq!(keys3[1]["pos"], json!([9.0, 0.0, 1.0]), "reclaim undone across save");
}
