//! Multi-author ("Together") integration for the play window.
//!
//! Bridges `rendom_store::LiveEdits` and `SceneStore` (as author `"owner"`) into `rendom play`:
//! - Interactive edits are stored as absolute per-value [`FieldChange`]s so nothing compounds.
//! - Unsaved edits overlay onto the newest `scene.json` with timestamp-based later-wins on the
//!   same key (and one-click "Mine again" when an external author writes later).
//! - Delete against move: delete wins and the move is kept so undoing the delete restores it at
//!   its new place.
//! - Ctrl+Z undoes only `"owner"`'s own unsaved steps, then `"owner"`'s own committed revisions.
//! - Gizmo drag acquires and releases a short `SceneStore::hold` off the window thread.

use super::edit::{self, Action};
use crate::commands::words::of_store;
use rendom_core::Error;
use rendom_store::{
    FieldChange, KeptRemoved, LegacySidecarNotice, LiveEdits, MutateOptions, NoopHook,
    OWNER_AUTHOR, OverlayOutcome, SceneOp, SceneStore, SupersededEdit, current_time_ms,
    parse_batch_text,
};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;

const OPTS: MutateOptions = MutateOptions {
    dry_run: false,
    expect_rev: None,
};

/// Result of applying an interactive edit action through [`OwnerSession`].
pub(super) enum StepOutcome {
    /// No state change (e.g. Undo at bottom of stack, or no-op edit).
    Noop,
    /// Unsaved overlay updated; reload the live scene with the new `LiveEdits`.
    OverlayChanged,
    /// Committed directly to `scene.json` via `SceneStore` as `"owner"`.
    Committed { #[allow(dead_code)] rev: u64, notice: String },
    /// Undid an already-committed `"owner"` revision in `SceneStore`.
    UndidCommitted { #[allow(dead_code)] rev: u64 },
}

/// Summary of an external author's change for arrival outlines and notices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ExternalChange {
    pub rev: u64,
    pub by: String,
    pub entity: String,
    pub summary: String,
}

/// Window-side multi-author session for `"owner"`.
#[derive(Clone)]
pub(super) struct OwnerSession {
    pub edits: LiveEdits,
    /// Snapshot of the last overlaid scene JSON (used to convert interactive deltas into
    /// absolute per-value changes without blocking the window thread on disk I/O).
    pub overlaid_scene: Value,
    pub last_seen_rev: u64,
    pub superseded: Vec<SupersededEdit>,
    pub kept_removed: Vec<KeptRemoved>,
    pub legacy_notice: Option<LegacySidecarNotice>,
    pub has_committed_own: bool,
}

impl OwnerSession {
    /// Open the scene (read-only; leaves old scenes byte-for-byte untouched) and load any
    /// `NAME.edits.json` sidecar beside it.
    pub fn open(scene_path: &Path) -> Result<Self, Error> {
        if !scene_path.exists() {
            // Defer missing-scene reporting to `load_live` so the canonical `scene.missing`
            // error envelope is returned unchanged.
            return Ok(Self {
                edits: LiveEdits::default(),
                overlaid_scene: Value::Null,
                last_seen_rev: 0,
                superseded: Vec::new(),
                kept_removed: Vec::new(),
                legacy_notice: None,
                has_committed_own: false,
            });
        }
        let store = SceneStore::open(scene_path);
        let (rev, scene) = store.load().map_err(of_store)?;
        let loaded = LiveEdits::load_sidecar(scene_path, rev).map_err(of_store)?;
        let mut edits = loaded.edits;
        let legacy_notice = loaded.legacy_notice;

        // Legacy rendom.edits/1 on an unversioned/rev-1 scene: convert once into absolute values.
        if !loaded.legacy_commands_to_convert.is_empty() {
            let ops = parse_edit_commands(&scene, &loaded.legacy_commands_to_convert)?;
            if !ops.is_empty() {
                let _ = edits
                    .record_ops_as_absolute(
                        &store,
                        &scene,
                        &ops,
                        "opened edits",
                        rev,
                        current_time_ms(),
                    )
                    .map_err(of_store)?;
            }
        }

        let has_committed_own = rev > 0
            && store
                .log()
                .ok()
                .is_some_and(|entries| entries.iter().any(|e| e.by == OWNER_AUTHOR && e.rev > 1));

        let mut session = Self {
            edits,
            overlaid_scene: scene.clone(),
            last_seen_rev: rev,
            superseded: Vec::new(),
            kept_removed: Vec::new(),
            legacy_notice,
            has_committed_own,
        };
        if !session.edits.steps.is_empty() {
            let _ = session.sync_with_disk(scene_path)?;
        }
        Ok(session)
    }

    pub fn dirty(&self) -> bool {
        self.edits.dirty()
    }

    pub fn can_undo(&self) -> bool {
        self.edits.can_undo_local() || self.has_committed_own
    }

    /// Re-overlay unsaved edits onto the newest `scene.json` on disk and report any external
    /// revisions that arrived since `self.last_seen_rev`.
    pub fn sync_with_disk(&mut self, scene_path: &Path) -> Result<Vec<ExternalChange>, Error> {
        let store = SceneStore::open(scene_path);
        let (latest_rev, latest_scene) = store.load().map_err(of_store)?;
        let since_base = if latest_rev > self.edits.base_rev {
            store
                .changes_since(self.edits.base_rev)
                .map_err(of_store)?
                .revisions
        } else {
            Vec::new()
        };

        let mut arrived = Vec::new();
        for entry in since_base.iter().filter(|e| e.rev > self.last_seen_rev) {
            if entry.by == OWNER_AUTHOR {
                continue;
            }
            for ch in &entry.changed {
                let entity = ch.what.split('.').next().unwrap_or(&ch.what).to_string();
                if !arrived
                    .iter()
                    .any(|a: &ExternalChange| a.rev == entry.rev && a.entity == entity)
                {
                    arrived.push(ExternalChange {
                        rev: entry.rev,
                        by: entry.by.clone(),
                        entity,
                        summary: ch.in_words(),
                    });
                }
            }
        }

        let outcome = self
            .edits
            .overlay_onto(&latest_scene, latest_rev, &since_base)
            .map_err(of_store)?;
        self.overlaid_scene = outcome.scene;
        self.last_seen_rev = latest_rev;
        self.superseded = outcome.superseded;
        self.kept_removed = outcome.kept_removed;
        if outcome.legacy_notice.is_some() {
            self.legacy_notice = outcome.legacy_notice;
        }
        Ok(arrived)
    }

    /// Apply an interactive edit action as absolute per-value changes on top of the current
    /// overlaid scene.
    pub fn apply_action(
        &mut self,
        scene_path: &Path,
        name: Option<&str>,
        action: &Action,
    ) -> Result<StepOutcome, Error> {
        match action {
            Action::Undo => {
                if self.edits.undo() {
                    let _ = self.sync_with_disk(scene_path);
                    return Ok(StepOutcome::OverlayChanged);
                }
                if self.has_committed_own {
                    let store = SceneStore::open(scene_path);
                    let res = store
                        .by(OWNER_AUTHOR)
                        .undo_own(&OPTS, &NoopHook)
                        .map_err(of_store)?;
                    if !res.noop {
                        let _ = self.sync_with_disk(scene_path);
                        return Ok(StepOutcome::UndidCommitted { rev: res.rev });
                    }
                    self.has_committed_own = false;
                }
                Ok(StepOutcome::Noop)
            }
            Action::Redo => {
                if self.edits.redo() {
                    let _ = self.sync_with_disk(scene_path);
                    Ok(StepOutcome::OverlayChanged)
                } else {
                    Ok(StepOutcome::Noop)
                }
            }
            Action::Save => {
                let store = SceneStore::open(scene_path);
                let res = self
                    .edits
                    .commit_to_store(&store, &OPTS, &NoopHook)
                    .map_err(of_store)?;
                LiveEdits::clear_sidecar(scene_path);
                if res.noop {
                    return Ok(StepOutcome::Noop);
                }
                self.has_committed_own = true;
                self.superseded.clear();
                self.kept_removed.clear();
                self.legacy_notice = None;
                let _ = self.sync_with_disk(scene_path);
                let note = if !res.superseded.is_empty() {
                    format!(
                        "Saved rev {} (replaced {}'s {})",
                        res.rev, res.superseded[0].previous_by, res.superseded[0].field
                    )
                } else {
                    format!("Saved rev {}", res.rev)
                };
                Ok(StepOutcome::Committed {
                    rev: res.rev,
                    notice: note,
                })
            }
            other => {
                let commands = other
                    .commands(name)
                    .ok_or_else(|| edit::refused("Choose a thing first"))?;
                let ops = parse_edit_commands(&self.overlaid_scene, &commands)?;
                if ops.is_empty() {
                    return Ok(StepOutcome::Noop);
                }
                let store = SceneStore::open(scene_path);
                let label = action_label(other, name);
                let recorded = self
                    .edits
                    .record_ops_as_absolute(
                        &store,
                        &self.overlaid_scene,
                        &ops,
                        label,
                        self.last_seen_rev,
                        current_time_ms(),
                    )
                    .map_err(of_store)?;
                if recorded.is_none() {
                    return Ok(StepOutcome::Noop);
                }
                // Update our cached overlaid scene immediately in memory (no disk I/O!).
                let after = store
                    .by(OWNER_AUTHOR)
                    .preview_transforms(&self.overlaid_scene, &ops)
                    .map_err(of_store)?;
                self.overlaid_scene = after;
                Ok(StepOutcome::OverlayChanged)
            }
        }
    }

    /// Preview a drag frame without mutating `self.edits` (returns a cloned `LiveEdits` with
    /// the preview step applied as absolute values).
    pub fn preview_edits(
        &self,
        scene_path: &Path,
        name: Option<&str>,
        action: &Action,
    ) -> Result<LiveEdits, Error> {
        let mut next = self.edits.clone();
        let commands = action
            .commands(name)
            .ok_or_else(|| edit::refused("Choose a thing first"))?;
        let ops = parse_edit_commands(&self.overlaid_scene, &commands)?;
        if !ops.is_empty() {
            let store = SceneStore::open(scene_path);
            let _ = next
                .record_ops_as_absolute(
                    &store,
                    &self.overlaid_scene,
                    &ops,
                    "preview",
                    self.last_seen_rev,
                    current_time_ms(),
                )
                .map_err(of_store)?;
        }
        Ok(next)
    }

    /// One-click "Mine again": reclaims a superseded unsaved owner value (or all of them).
    pub fn reclaim(&mut self, scene_path: &Path, field: Option<&str>) -> bool {
        let now = current_time_ms();
        let changed = match field {
            Some(f) => self.edits.reclaim(f, now, self.last_seen_rev),
            None => self.edits.reclaim_all(now, self.last_seen_rev) > 0,
        };
        if changed {
            let _ = self.sync_with_disk(scene_path);
        }
        changed
    }

    /// Format a quiet notice if an external author wrote later on a key the owner had unsaved.
    pub fn superseded_note(&self) -> Option<String> {
        let first = self.superseded.first()?;
        if self.superseded.len() == 1 {
            Some(format!(
                "{} updated by {} · Mine again",
                first.field, first.their_by
            ))
        } else {
            Some(format!(
                "{} values updated by {} · Mine again",
                self.superseded.len(),
                first.their_by
            ))
        }
    }
}

/// Overlay `edits` onto `scene_path` off the window thread (used inside `load_live`).
pub(super) fn overlay_live_edits(
    scene_path: &Path,
    edits: &LiveEdits,
) -> Result<OverlayOutcome, Error> {
    let store = SceneStore::open(scene_path);
    let (latest_rev, latest_scene) = store.load().map_err(of_store)?;
    let since = if latest_rev > edits.base_rev {
        store
            .changes_since(edits.base_rev)
            .map_err(of_store)?
            .revisions
    } else {
        Vec::new()
    };
    let mut copy = edits.clone();
    copy.overlay_onto(&latest_scene, latest_rev, &since)
        .map_err(of_store)
}

/// Off-thread short gizmo hold manager so acquiring/releasing `SceneStore::hold` never blocks
/// the window thread.
pub(super) struct GizmoHold {
    tx: mpsc::Sender<HoldCmd>,
    active_target: Option<String>,
    _thread: thread::JoinHandle<()>,
}

enum HoldCmd {
    Acquire(String),
    Release(String),
    #[cfg(test)]
    Sync(mpsc::Sender<()>),
    Shutdown,
}

impl GizmoHold {
    pub fn new(scene_path: PathBuf) -> Self {
        let (tx, rx) = mpsc::channel::<HoldCmd>();
        let handle = thread::Builder::new()
            .name("play gizmo hold".into())
            .spawn(move || {
                let store = SceneStore::open(&scene_path).by(OWNER_AUTHOR);
                let mut held: Option<String> = None;
                while let Ok(cmd) = rx.recv() {
                    match cmd {
                        HoldCmd::Acquire(target) => {
                            if held.as_deref() == Some(target.as_str()) {
                                continue;
                            }
                            if let Some(prev) = held.take() {
                                let _ = store.release(&prev, &OPTS);
                            }
                            // Only acquire if the scene already has a history directory OR
                            // we want to guard concurrent writers; `hold` never rewrites scene.json.
                            if store.hold(&target, "gizmo drag", &OPTS).is_ok() {
                                held = Some(target);
                            }
                        }
                        HoldCmd::Release(target) => {
                            if held.as_deref() == Some(target.as_str()) {
                                held = None;
                                let _ = store.release(&target, &OPTS);
                            }
                        }
                        #[cfg(test)]
                        HoldCmd::Sync(done) => {
                            let _ = done.send(());
                        }
                        HoldCmd::Shutdown => {
                            if let Some(prev) = held.take() {
                                let _ = store.release(&prev, &OPTS);
                            }
                            break;
                        }
                    }
                }
                if let Some(prev) = held.take() {
                    let _ = store.release(&prev, &OPTS);
                }
            })
            .expect("spawn play gizmo hold thread");
        Self {
            tx,
            active_target: None,
            _thread: handle,
        }
    }

    /// Begin holding `target` for `"owner"` while the mouse drags a gizmo handle.
    pub fn begin(&mut self, target: &str) {
        if self.active_target.as_deref() == Some(target) {
            return;
        }
        self.end();
        self.active_target = Some(target.to_owned());
        let _ = self.tx.send(HoldCmd::Acquire(target.to_owned()));
    }

    /// Release the active hold when the mouse releases the gizmo handle.
    pub fn end(&mut self) {
        if let Some(target) = self.active_target.take() {
            let _ = self.tx.send(HoldCmd::Release(target));
        }
    }

    #[cfg(test)]
    fn sync(&self) {
        let (tx, rx) = mpsc::channel();
        if self.tx.send(HoldCmd::Sync(tx)).is_ok() {
            let _ = rx.recv();
        }
    }
}

impl Drop for GizmoHold {
    fn drop(&mut self) {
        self.end();
        let _ = self.tx.send(HoldCmd::Shutdown);
    }
}

fn parse_edit_commands(source: &Value, commands: &[String]) -> Result<Vec<SceneOp>, Error> {
    let mut ops = Vec::new();
    for cmd in parse_batch_text(&commands.join("\n")).map_err(of_store)? {
        if let Some(name) = guarded_entity(&cmd.op) {
            rendom_parts::guard(source, name)?;
        }
        ops.push(cmd.op);
    }
    Ok(ops)
}

fn guarded_entity(op: &SceneOp) -> Option<&str> {
    match op {
        SceneOp::Move { name, .. } | SceneOp::Scale { name, .. } | SceneOp::Rm { name } => {
            Some(name.as_str())
        }
        SceneOp::Copy { source, .. } => Some(source.as_str()),
        SceneOp::Set { path, .. } => {
            let segs: Vec<&str> = path.split('.').collect();
            // Shots/camera keys are not parts-guarded.
            if matches!(segs.as_slice(), [_, "camera", ..] | [_, "path"]) {
                None
            } else {
                segs.first().copied()
            }
        }
        _ => None,
    }
}

fn action_label(action: &Action, name: Option<&str>) -> String {
    let target = name.unwrap_or("scene");
    match action {
        Action::Move(_) => format!("move {target}"),
        Action::Turn { .. } => format!("turn {target}"),
        Action::Size { .. } => format!("size {target}"),
        Action::Hide { name, hidden } => {
            format!("{} {name}", if *hidden { "hide" } else { "show" })
        }
        Action::UnhideAll(_) => "show all hidden".into(),
        Action::Delete(n) => format!("delete {n}"),
        Action::Duplicate { new_name, .. } => format!("copy {new_name}"),
        Action::CameraKey { shot, .. } => format!("camera {shot}"),
        Action::ShotPath { shot, .. } => format!("path {shot}"),
        Action::Undo => "undo".into(),
        Action::Redo => "redo".into(),
        Action::Save => "save".into(),
    }
}

/// Extract clean per-field change summaries for tests or UI.
#[allow(dead_code)]
pub(super) fn summarize_changes(changes: &[FieldChange]) -> String {
    changes
        .iter()
        .take(3)
        .map(FieldChange::in_words)
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn make_scene(dir: &Path) -> PathBuf {
        let path = dir.join("stage.scene.json");
        let raw = json!({
            "schema": "rendom.scene/1",
            "name": "together_play_test",
            "frame": [16, 9],
            "seed": 1,
            "objects": [
                {"name": "floor", "class": "stage", "size": [10, 10, 0.2], "at": [0, 0, -0.1], "look": "g"},
                {"name": "pillar", "class": "block", "size": [1, 1, 2], "at": [0, 0, 1], "look": "g"},
                {"name": "lamp", "class": "prop", "size": [0.5, 0.5, 0.5], "at": [3, 0, 0.25], "look": "g"}
            ],
            "looks": {"g": {"kind": "material.plain", "values": {"colour": [0.5, 0.5, 0.5]}}},
            "shots": [{"name": "main", "from": 0, "to": 1, "camera": [{"at": 0, "pos": [0, -6, 2], "target": [0, 0, 1], "vfov": 40}]}]
        });
        let _ = SceneStore::create(&path, raw, &NoopHook).unwrap();
        path
    }

    #[test]
    fn owner_session_move_save_and_owner_only_undo_with_external_edits() {
        let dir = std::env::temp_dir().join(format!(
            "rendom-play-together-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = make_scene(&dir);

        let mut owner = OwnerSession::open(&path).unwrap();
        assert!(!owner.dirty());

        // Owner moves pillar unsaved.
        let out = owner
            .apply_action(&path, Some("pillar"), &Action::Move([2.0, 0.0, 0.0]))
            .unwrap();
        assert!(matches!(out, StepOutcome::OverlayChanged));
        assert!(owner.dirty());

        // Agent edits lamp.look externally.
        let store = SceneStore::open(&path);
        store
            .by("anna")
            .set(&[("lamp.look", json!("gold"))], &OPTS, &NoopHook)
            .unwrap();

        let arrived = owner.sync_with_disk(&path).unwrap();
        assert_eq!(arrived.len(), 1);
        assert_eq!(arrived[0].by, "anna");
        assert_eq!(arrived[0].entity, "lamp");

        // Owner saves -> commits to SceneStore as "owner" without losing anna's lamp.look.
        let saved = owner.apply_action(&path, None, &Action::Save).unwrap();
        assert!(matches!(saved, StepOutcome::Committed { rev: 3, .. }));
        assert!(!owner.dirty());

        // Agent makes another edit after owner saved.
        store
            .by("anna")
            .set(&[("lamp.yaw", json!(45))], &OPTS, &NoopHook)
            .unwrap();

        // Owner presses Ctrl+Z -> undoes ONLY owner's pillar move, leaving anna's edits intact!
        let undone = owner.apply_action(&path, None, &Action::Undo).unwrap();
        assert!(matches!(undone, StepOutcome::UndidCommitted { .. }));
        let (_, final_scene) = store.load().unwrap();
        assert_eq!(final_scene["objects"][1]["at"][0].as_f64().unwrap(), 0.0);
        assert_eq!(final_scene["objects"][2]["look"], json!("gold"));
        assert_eq!(final_scene["objects"][2]["yaw"], json!(45));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gizmo_hold_blocks_other_author_until_released() {
        let dir = std::env::temp_dir().join(format!(
            "rendom-play-gizmo-hold-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = make_scene(&dir);
        let store = SceneStore::open(&path);

        let mut hold = GizmoHold::new(path.clone());
        hold.begin("pillar");
        hold.sync();
        assert!(!store.locks().unwrap().is_empty());
        let err = store
            .by("anna")
            .later_wins()
            .move_by("pillar", [1.0, 0.0, 0.0], &OPTS, &NoopHook)
            .unwrap_err();
        assert_eq!(err.code, "scene.held");

        hold.end();
        hold.sync();
        assert!(store.locks().unwrap().is_empty());
        store
            .by("anna")
            .later_wins()
            .move_by("pillar", [1.0, 0.0, 0.0], &OPTS, &NoopHook)
            .unwrap();

        drop(hold);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
