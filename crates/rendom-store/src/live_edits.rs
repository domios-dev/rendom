//! Per-value live edits for the play window (`"owner"`) and `NAME.edits.json` sidecars.
//!
//! Every interactive edit is stored as absolute per-value [`FieldChange`]s (`thing + key`)
//! with a millisecond timestamp (`edited_at_ms`) and `base_rev`:
//! - Different values: owner's unsaved edits and external changes both stay, always.
//! - Same value: later timestamp wins; when an external edit is newer than an unsaved owner
//!   value, the external value wins on screen and the owner's value is kept one click away
//!   ("mine again").
//! - Delete against move: the delete wins, and the owner's move is kept with the deleted
//!   entity so undoing the delete restores it at its new place.
//! - Old `rendom.edits/1` sidecars (relative commands without `base_rev`) still open cleanly
//!   and warn when read onto another revision instead of replaying blindly.

use crate::atomic::atomic_write;
use crate::batch::{parse_batch_text, sidecar_commands};
use crate::error::StoreError;
use crate::log::LogEntry;
use crate::path::{
    ChangeOp, FieldChange, apply_field_change, diff_scenes, get_path, locate_root,
};
use crate::scene_lock::path_overlaps;
use crate::store::{
    CheckSummary, MutateOptions, MutationResult, SceneHook, SceneOp, SceneStore,
};
use crate::writers::KeptRemoved;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Default author name for interactive play-window edits.
pub const OWNER_AUTHOR: &str = "owner";

/// Current per-value sidecar schema version.
pub const EDITS_SCHEMA_V2: &str = "rendom.edits/2";

/// Legacy relative-command sidecar schema version.
pub const EDITS_SCHEMA_V1: &str = "rendom.edits/1";

/// One committed interactive step by the window owner.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EditStep {
    pub id: u64,
    pub label: String,
    pub base_rev: u64,
    pub edited_at_ms: u64,
    /// Absolute per-value changes (`thing + key`), never relative `--by` deltas.
    pub changes: Vec<FieldChange>,
    /// Absolute scene command equivalents for `rendom scene apply` interoperability.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub commands: Vec<String>,
}

/// An unsaved owner value that was superseded by a later external revision.
/// Kept so the window can show a quiet notice with one-click "Mine again".
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SupersededEdit {
    pub field: String,
    pub op: ChangeOp,
    pub mine_value: Option<Value>,
    pub their_value: Option<Value>,
    pub their_by: String,
    pub their_rev: u64,
    pub step_id: u64,
}

/// Notice emitted when opening an old `rendom.edits/1` file (relative commands, no `base_rev`)
/// onto a scene that has moved to another revision.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegacySidecarNotice {
    pub path: PathBuf,
    pub current_rev: u64,
    pub relative_commands: usize,
    pub total_commands: usize,
    pub message: String,
    pub commands: Vec<String>,
}

/// Result of overlaying [`LiveEdits`] onto the newest scene document.
#[derive(Debug, Clone, PartialEq)]
pub struct OverlayOutcome {
    pub scene: Value,
    pub applied_fields: Vec<String>,
    pub superseded: Vec<SupersededEdit>,
    pub kept_removed: Vec<KeptRemoved>,
    pub missing: Vec<String>,
    pub legacy_notice: Option<LegacySidecarNotice>,
}

/// Result of loading a sidecar file (`NAME.edits.json`).
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedSidecar {
    pub edits: LiveEdits,
    /// Present when an old `rendom.edits/1` file was opened.
    pub legacy_notice: Option<LegacySidecarNotice>,
    /// Raw commands from a `rendom.edits/1` file when `current_rev <= 1` (unversioned scene),
    /// so callers may still preview/convert them once on the initial scene.
    pub legacy_commands_to_convert: Vec<String>,
}

/// Per-value unsaved edit session for the play window (author `"owner"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveEdits {
    pub author: String,
    pub base_rev: u64,
    next_step_id: u64,
    /// Committed-to-window (not yet saved to `scene.json`) steps, oldest first.
    pub steps: Vec<EditStep>,
    /// Redo stack for owner's own steps.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    redo_stack: Vec<EditStep>,
    /// Snapshot of `steps` at the last sidecar save (used for `dirty()`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    persisted_steps: Vec<EditStep>,
    /// Unsaved owner values superseded by later external commits (available for "Mine again").
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub superseded: Vec<SupersededEdit>,
    /// Moves/edits kept against entities deleted externally so undoing the delete restores them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kept_removed: Vec<KeptRemoved>,
    /// Legacy `rendom.edits/1` warning if opened onto a newer revision without blind replay.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub legacy_notice: Option<LegacySidecarNotice>,
}

impl Default for LiveEdits {
    fn default() -> Self {
        Self::new(0)
    }
}

impl LiveEdits {
    pub fn new(base_rev: u64) -> Self {
        Self {
            author: OWNER_AUTHOR.to_string(),
            base_rev,
            next_step_id: 1,
            steps: Vec::new(),
            redo_stack: Vec::new(),
            persisted_steps: Vec::new(),
            superseded: Vec::new(),
            kept_removed: Vec::new(),
            legacy_notice: None,
        }
    }

    /// True if there are unsaved owner steps differing from the last saved/committed state.
    pub fn dirty(&self) -> bool {
        self.steps != self.persisted_steps
    }

    /// True if the owner has at least one unsaved step in the window stack.
    pub fn can_undo_local(&self) -> bool {
        !self.steps.is_empty()
    }

    /// True if the owner has at least one undone step available for redo.
    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    /// Record a new owner step made of absolute per-value [`FieldChange`]s.
    pub fn record_step(
        &mut self,
        label: impl Into<String>,
        base_rev: u64,
        edited_at_ms: u64,
        changes: Vec<FieldChange>,
    ) -> Option<u64> {
        if changes.is_empty() {
            return None;
        }
        let id = self.next_step_id;
        self.next_step_id += 1;
        let commands = changes_to_absolute_commands(&changes);
        // Any field touched again by the owner clears its old superseded notice.
        for ch in &changes {
            self.superseded
                .retain(|s| !path_overlaps(&s.field, &ch.what));
        }
        self.steps.push(EditStep {
            id,
            label: label.into(),
            base_rev,
            edited_at_ms,
            changes,
            commands,
        });
        self.redo_stack.clear();
        Some(id)
    }

    /// Apply interactive `ops` against `current_overlaid`, extract the exact resulting
    /// **absolute** per-value changes, and record them as one atomic owner step.
    ///
    /// Because only absolute resulting values (`pillar.at = [3, 0, 0]`, `pillar.size = [2, 1, 1]`)
    /// are recorded, nothing ever compounds when re-overlaid onto a newer scene revision.
    pub fn record_ops_as_absolute(
        &mut self,
        store: &SceneStore,
        current_overlaid: &Value,
        ops: &[SceneOp],
        label: impl Into<String>,
        base_rev: u64,
        edited_at_ms: u64,
    ) -> Result<Option<u64>, StoreError> {
        let after = store.by(&self.author).preview_transforms(current_overlaid, ops)?;
        let changes = diff_scenes(current_overlaid, &after);
        Ok(self.record_step(label, base_rev, edited_at_ms, changes))
    }

    /// Undo ONLY the owner's latest unsaved step. Never touches external authors' values.
    pub fn undo(&mut self) -> bool {
        let Some(step) = self.steps.pop() else {
            return false;
        };
        self.superseded.retain(|s| s.step_id != step.id);
        self.redo_stack.push(step);
        true
    }

    /// Redo the owner's latest undone unsaved step.
    pub fn redo(&mut self) -> bool {
        let Some(step) = self.redo_stack.pop() else {
            return false;
        };
        for ch in &step.changes {
            self.superseded
                .retain(|s| !path_overlaps(&s.field, &ch.what));
        }
        self.steps.push(step);
        true
    }

    /// One-click "Mine again": re-applies a superseded owner value at `now_ms` (later than
    /// the external revision) so the owner's value wins again.
    pub fn reclaim(&mut self, field: &str, now_ms: u64, current_rev: u64) -> bool {
        let Some(pos) = self.superseded.iter().position(|s| s.field == field) else {
            return false;
        };
        let entry = self.superseded.remove(pos);
        let change = FieldChange {
            op: entry.op,
            what: entry.field.clone(),
            from: entry.their_value,
            to: entry.mine_value,
        };
        self.record_step(
            format!("mine again {}", entry.field),
            current_rev,
            now_ms,
            vec![change],
        );
        true
    }

    /// One-click "Mine again" for all currently superseded unsaved owner fields.
    pub fn reclaim_all(&mut self, now_ms: u64, current_rev: u64) -> usize {
        let entries = std::mem::take(&mut self.superseded);
        if entries.is_empty() {
            return 0;
        }
        let count = entries.len();
        let changes: Vec<FieldChange> = entries
            .into_iter()
            .map(|entry| FieldChange {
                op: entry.op,
                what: entry.field,
                from: entry.their_value,
                to: entry.mine_value,
            })
            .collect();
        self.record_step("mine again", current_rev, now_ms, changes);
        count
    }

    /// Collect all absolute command lines for the active (non-superseded) owner steps.
    pub fn active_commands(&self) -> Vec<String> {
        let sup_fields: BTreeSet<&str> = self.superseded.iter().map(|s| s.field.as_str()).collect();
        let mut out = Vec::new();
        for step in &self.steps {
            let active_changes: Vec<FieldChange> = step
                .changes
                .iter()
                .filter(|c| !sup_fields.iter().any(|f| path_overlaps(f, &c.what)))
                .cloned()
                .collect();
            out.extend(changes_to_absolute_commands(&active_changes));
        }
        out
    }

    /// Overlay the owner's unsaved per-value edits onto `latest_scene` (at `latest_rev`),
    /// using `revisions_since_base` to resolve same-key timestamps, renames, and delete-vs-move.
    pub fn overlay_onto(
        &mut self,
        latest_scene: &Value,
        latest_rev: u64,
        revisions_since_base: &[LogEntry],
    ) -> Result<OverlayOutcome, StoreError> {
        let mut scene = latest_scene.clone();
        let mut applied_fields = Vec::new();
        let mut superseded = Vec::new();
        let mut kept_removed: Vec<KeptRemoved> = Vec::new();
        let mut missing = Vec::new();

        // Flatten owner steps in chronological order into per-key latest edits.
        #[derive(Clone)]
        struct ActiveEntry {
            change: FieldChange,
            step_id: u64,
            base_rev: u64,
            edited_at_ms: u64,
        }
        let mut active_order: Vec<String> = Vec::new();
        let mut active_map: BTreeMap<String, ActiveEntry> = BTreeMap::new();
        for step in &self.steps {
            for ch in &step.changes {
                if !active_map.contains_key(&ch.what) {
                    active_order.push(ch.what.clone());
                }
                active_map.insert(
                    ch.what.clone(),
                    ActiveEntry {
                        change: ch.clone(),
                        step_id: step.id,
                        base_rev: step.base_rev,
                        edited_at_ms: step.edited_at_ms,
                    },
                );
            }
        }

        // Index external revisions by entity rename / removal status.
        for key in active_order {
            let Some(entry) = active_map.get(&key) else {
                continue;
            };
            let relevant_revs: Vec<&LogEntry> = revisions_since_base
                .iter()
                .filter(|r| r.rev > entry.base_rev && r.by != self.author)
                .collect();

            let orig_entity = entry
                .change
                .what
                .split('.')
                .next()
                .unwrap_or(&entry.change.what);
            let status = trace_entity_in_revisions(orig_entity, &relevant_revs);

            // Decision #3: Delete against move -> delete wins, move is kept with it so undoing
            // the delete brings the thing back at its new place.
            if let EntityTrace::Removed {
                by,
                rev,
                snapshot,
                collection,
            } = status
            {
                if entry.change.op != ChangeOp::Removed {
                    let existing_snap = kept_removed
                        .iter()
                        .rev()
                        .find(|k| k.name == orig_entity)
                        .map(|k| k.snapshot.clone())
                        .unwrap_or(snapshot);
                    let mut scratch = json!({ &collection: [existing_snap] });
                    let scratch_before = scratch.clone();
                    if apply_field_change(&mut scratch, &entry.change, Some(&collection)).is_ok() {
                        let delta = diff_scenes(&scratch_before, &scratch);
                        if !delta.is_empty()
                            && let Some(updated_snap) = scratch
                                .get(&collection)
                                .and_then(Value::as_array)
                                .and_then(|arr| arr.first())
                                .cloned()
                        {
                            let fields: Vec<String> =
                                delta.iter().map(|c| c.what.clone()).collect();
                            if let Some(slot) =
                                kept_removed.iter_mut().find(|k| k.name == orig_entity)
                            {
                                slot.snapshot = updated_snap;
                                for f in fields {
                                    if !slot.fields.contains(&f) {
                                        slot.fields.push(f);
                                    }
                                }
                            } else {
                                kept_removed.push(KeptRemoved {
                                    name: orig_entity.to_string(),
                                    collection,
                                    removed_by: by,
                                    removed_rev: rev,
                                    snapshot: updated_snap,
                                    fields,
                                });
                            }
                        }
                    }
                }
                continue;
            }

            let effective_path = match status {
                EntityTrace::Renamed { to } => rewrite_root(&entry.change.what, orig_entity, &to),
                _ => entry.change.what.clone(),
            };
            let mut effective_change = entry.change.clone();
            effective_change.what = effective_path.clone();

            // Check whether an external author modified an overlapping field LATER than the owner.
            // Decision #2: owner's unsaved value counts with the time he set it; an agent's LATER
            // write wins, and the owner sees a quiet note with one-click "mine again".
            // Decision #3: undoing a delete (which re-adds the whole entity at its old pose) does
            // NOT supersede the owner's move on that entity — the move applies to the restored thing.
            let later_external = relevant_revs.iter().rev().find(|r| {
                let touched = r.changed.iter().any(|c| {
                    if !path_overlaps(&c.what, &effective_path) {
                        return false;
                    }
                    let is_whole_entity_delete_or_restore = !c.what.contains('.')
                        && effective_path.contains('.')
                        && (c.op == ChangeOp::Removed
                            || (c.op == ChangeOp::Added
                                && (r.undone_rev.is_some() || r.undone_to.is_some())));
                    !is_whole_entity_delete_or_restore
                });
                if !touched {
                    return false;
                }
                let ext_ms = entry_timestamp_ms(r);
                // Strictly later timestamp wins; if timestamps tie (e.g. coarse legacy log
                // without ms), a strictly newer committed revision wins.
                ext_ms > entry.edited_at_ms
                    || (r.timestamp_ms.is_none()
                        && ext_ms == entry.edited_at_ms
                        && r.rev > entry.base_rev)
            });

            if let Some(ext) = later_external {
                let their_val = get_path(&scene, &effective_path).ok().flatten();
                if their_val != effective_change.to {
                    superseded.push(SupersededEdit {
                        field: effective_path,
                        op: effective_change.op,
                        mine_value: effective_change.to.clone(),
                        their_value: their_val,
                        their_by: ext.by.clone(),
                        their_rev: ext.rev,
                        step_id: entry.step_id,
                    });
                    continue;
                }
            }

            // Ensure target entity exists when setting a nested field (unless this step adds it).
            let target_entity = effective_path
                .split('.')
                .next()
                .unwrap_or(&effective_path);
            let is_nested = effective_path.contains('.');
            if is_nested
                && locate_root(&scene, target_entity).is_none()
                && !matches!(
                    target_entity,
                    "parts" | "looks" | "tracks" | "tables" | "film"
                )
            {
                if !missing.iter().any(|m| m == target_entity) {
                    missing.push(target_entity.to_string());
                }
                continue;
            }

            match apply_field_change(&mut scene, &effective_change, None) {
                Ok(()) => applied_fields.push(effective_path),
                Err(_) => {
                    if !missing.iter().any(|m| m == target_entity) {
                        missing.push(target_entity.to_string());
                    }
                }
            }
        }

        // Preserve any previously recorded kept_removed whose entity is still absent, and drop
        // entries whose entity has come back (its edit was applied above!).
        for prev in &self.kept_removed {
            if locate_root(&scene, &prev.name).is_none()
                && !kept_removed.iter().any(|k| k.name == prev.name)
            {
                kept_removed.push(prev.clone());
            }
        }
        self.superseded = superseded.clone();
        self.kept_removed = kept_removed.clone();
        if self.steps.is_empty() {
            self.base_rev = latest_rev;
        }

        Ok(OverlayOutcome {
            scene,
            applied_fields,
            superseded,
            kept_removed,
            missing,
            legacy_notice: self.legacy_notice.clone(),
        })
    }

    /// Commit the owner's active unsaved per-value edits into `store` as author `"owner"`
    /// using `based_on(self.base_rev).later_wins()`.
    ///
    /// Only the values the owner actually changed are written; any other author's changes
    /// to different keys are preserved untouched.
    pub fn commit_to_store(
        &mut self,
        store: &SceneStore,
        options: &MutateOptions,
        hook: &dyn SceneHook,
    ) -> Result<MutationResult, StoreError> {
        let (latest_rev, latest_scene) = store.load()?;
        let since = if latest_rev > self.base_rev {
            store.changes_since(self.base_rev)?.revisions
        } else {
            Vec::new()
        };
        let overlaid = self.overlay_onto(&latest_scene, latest_rev, &since)?;

        let owner_store = if self.base_rev > 0 {
            store.by(&self.author).based_on(self.base_rev).later_wins()
        } else {
            store.by(&self.author).later_wins()
        };

        // If the only thing left is an edit on an entity deleted externally, preserve it via
        // `merge_from_base` against the base snapshot so `kept_removed` is written to history!
        if overlaid.scene == latest_scene && !overlaid.kept_removed.is_empty() && self.base_rev > 0
        {
            let mut proposed = store.at(self.base_rev)?;
            for step in &self.steps {
                for ch in &step.changes {
                    let _ = apply_field_change(&mut proposed, ch, None);
                }
            }
            let result = owner_store.merge_document(&proposed, options, hook)?;
            if !options.dry_run {
                self.base_rev = result.rev;
                self.steps.clear();
                self.redo_stack.clear();
                self.persisted_steps.clear();
                self.superseded.clear();
                self.kept_removed.clear();
            }
            return Ok(result);
        }

        if overlaid.scene == latest_scene {
            return Ok(MutationResult {
                dry_run: options.dry_run,
                noop: true,
                rev: latest_rev,
                previous_rev: latest_rev,
                changed: Vec::new(),
                moved: Vec::new(),
                check: CheckSummary::ok(),
                broken_kept: None,
                superseded: Vec::new(),
                kept_removed: Vec::new(),
            });
        }

        // Diff ONLY between `latest_scene` and `overlaid.scene` — guaranteed to touch only
        // active owner keys, never reverting any external author's untouched keys!
        let result = owner_store.merge_from_base(&latest_scene, &overlaid.scene, options, hook)?;
        if !options.dry_run {
            self.base_rev = result.rev;
            self.steps.clear();
            self.redo_stack.clear();
            self.persisted_steps.clear();
            self.superseded.clear();
            self.kept_removed.clear();
            self.legacy_notice = None;
        }
        Ok(result)
    }

    /// Save unsaved edits to the sidecar file `NAME.edits.json` beside `scene_path` using
    /// `"schema": "rendom.edits/2"` (absolute per-value steps + `base_rev` + compatible commands).
    pub fn save_sidecar(&mut self, scene_path: &Path) -> Result<PathBuf, StoreError> {
        let path = edits_sidecar_path(scene_path);
        let commands = self.active_commands();
        let payload = json!({
            "schema": EDITS_SCHEMA_V2,
            "author": self.author,
            "base_rev": self.base_rev,
            "steps": self.steps,
            "commands": commands,
        });
        let mut bytes = serde_json::to_vec_pretty(&payload)
            .map_err(|e| StoreError::invalid_json("serialize edits sidecar", e))?;
        bytes.push(b'\n');
        atomic_write(&path, &bytes)?;
        self.persisted_steps = self.steps.clone();
        Ok(path)
    }

    /// Remove the sidecar file `NAME.edits.json` if it exists (e.g. after committing to `scene.json`).
    pub fn clear_sidecar(scene_path: &Path) {
        let path = edits_sidecar_path(scene_path);
        let _ = std::fs::remove_file(path);
    }

    /// Open `NAME.edits.json` beside `scene_path`.
    ///
    /// - `rendom.edits/2`: loads absolute per-value steps with their `base_rev`.
    /// - `rendom.edits/1` (old format, relative commands, no `base_rev`): always opens cleanly!
    ///   When `current_rev > 1` (the scene has moved to another revision), refuses blind replay
    ///   and attaches a [`LegacySidecarNotice`] saying so (Decision #4).
    pub fn load_sidecar(scene_path: &Path, current_rev: u64) -> Result<LoadedSidecar, StoreError> {
        let path = edits_sidecar_path(scene_path);
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == ErrorKind::NotFound => {
                return Ok(LoadedSidecar {
                    edits: LiveEdits::new(current_rev),
                    legacy_notice: None,
                    legacy_commands_to_convert: Vec::new(),
                });
            }
            Err(e) => return Err(StoreError::io("read edits sidecar", e)),
        };
        let trimmed = text.trim_start_matches('\u{feff}');
        let value: Value = serde_json::from_str(trimmed)
            .map_err(|e| StoreError::invalid_json("edits sidecar", e))?;
        let schema = value.get("schema").and_then(Value::as_str);

        match schema {
            Some(EDITS_SCHEMA_V2) => {
                let base_rev = value
                    .get("base_rev")
                    .and_then(Value::as_u64)
                    .unwrap_or(current_rev);
                let author = value
                    .get("author")
                    .and_then(Value::as_str)
                    .unwrap_or(OWNER_AUTHOR)
                    .to_string();
                let steps: Vec<EditStep> = value
                    .get("steps")
                    .cloned()
                    .map(serde_json::from_value)
                    .transpose()
                    .map_err(|e| StoreError::invalid_json("edits steps", e))?
                    .unwrap_or_default();
                let next_step_id = steps.iter().map(|s| s.id).max().unwrap_or(0) + 1;
                let mut edits = LiveEdits {
                    author,
                    base_rev,
                    next_step_id,
                    persisted_steps: steps.clone(),
                    steps,
                    redo_stack: Vec::new(),
                    superseded: Vec::new(),
                    kept_removed: Vec::new(),
                    legacy_notice: None,
                };
                edits.legacy_notice = None;
                Ok(LoadedSidecar {
                    edits,
                    legacy_notice: None,
                    legacy_commands_to_convert: Vec::new(),
                })
            }
            Some(EDITS_SCHEMA_V1) => {
                let commands = sidecar_commands(trimmed)?.unwrap_or_default();
                let parsed = parse_batch_text(&commands.join("\n"))?;
                let relative_commands = parsed
                    .iter()
                    .filter(|c| matches!(c.op, SceneOp::Move { .. } | SceneOp::Scale { .. }))
                    .count();
                let mut edits = LiveEdits::new(current_rev);
                if current_rev > 1 && !commands.is_empty() {
                    let message = if relative_commands > 0 {
                        format!(
                            "Old edits file ({} with {} relative command{}, no base revision) opened on rev {current_rev}: not replayed blindly — inspect or re-save to apply.",
                            path.file_name().unwrap_or_default().to_string_lossy(),
                            relative_commands,
                            if relative_commands == 1 { "" } else { "s" }
                        )
                    } else {
                        format!(
                            "Old edits file ({}, no base revision) opened on rev {current_rev}: not replayed blindly — inspect or re-save to apply.",
                            path.file_name().unwrap_or_default().to_string_lossy(),
                        )
                    };
                    let notice = LegacySidecarNotice {
                        path,
                        current_rev,
                        relative_commands,
                        total_commands: commands.len(),
                        message,
                        commands,
                    };
                    edits.legacy_notice = Some(notice.clone());
                    Ok(LoadedSidecar {
                        edits,
                        legacy_notice: Some(notice),
                        legacy_commands_to_convert: Vec::new(),
                    })
                } else {
                    Ok(LoadedSidecar {
                        edits,
                        legacy_notice: None,
                        legacy_commands_to_convert: commands,
                    })
                }
            }
            _ => Err(StoreError::apply_syntax(
                1,
                "expected schema rendom.edits/1 or rendom.edits/2",
                "check the edits sidecar file beside the scene",
            )),
        }
    }
}

/// Sidecar path `NAME.edits.json` beside `scene_path`.
pub fn edits_sidecar_path(scene_path: &Path) -> PathBuf {
    let stem = scene_path
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy();
    let name = stem.strip_suffix(".scene").unwrap_or(&stem);
    scene_path.with_file_name(format!("{name}.edits.json"))
}

/// Current UNIX epoch time in milliseconds.
pub fn current_time_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

enum EntityTrace {
    Present,
    Renamed {
        to: String,
    },
    Removed {
        by: String,
        rev: u64,
        snapshot: Value,
        collection: String,
    },
}

fn trace_entity_in_revisions(name: &str, revs: &[&LogEntry]) -> EntityTrace {
    let mut current = name.to_string();
    let mut removed: Option<(String, u64, Value, String)> = None;
    for entry in revs {
        if removed.is_none() {
            for r in &entry.renamed {
                if r.from == current {
                    current.clone_from(&r.to);
                }
            }
            if let Some(rm) = entry
                .changed
                .iter()
                .find(|c| c.op == ChangeOp::Removed && c.what == current)
            {
                let snap = rm.from.clone().unwrap_or(Value::Null);
                let coll = if snap.get("members").is_some() {
                    "groups"
                } else if snap.get("from").is_some() || snap.get("camera").is_some() {
                    "shots"
                } else {
                    "objects"
                };
                removed = Some((entry.by.clone(), entry.rev, snap, coll.to_string()));
            }
        } else if entry
            .changed
            .iter()
            .any(|c| c.op == ChangeOp::Added && c.what == current)
        {
            // Restored by a subsequent undo!
            removed = None;
        }
    }
    if let Some((by, rev, snapshot, collection)) = removed {
        EntityTrace::Removed {
            by,
            rev,
            snapshot,
            collection,
        }
    } else if current != name {
        EntityTrace::Renamed { to: current }
    } else {
        EntityTrace::Present
    }
}

fn rewrite_root(path: &str, from: &str, to: &str) -> String {
    if path == from {
        to.to_string()
    } else if let Some(rest) = path.strip_prefix(from).and_then(|r| r.strip_prefix('.')) {
        format!("{to}.{rest}")
    } else {
        path.to_string()
    }
}

fn entry_timestamp_ms(entry: &LogEntry) -> u64 {
    if let Some(ms) = entry.timestamp_ms {
        return ms;
    }
    parse_iso8601_secs(&entry.timestamp_utc)
        .map(|s| s.saturating_mul(1000))
        .unwrap_or(0)
}

/// Parse `YYYY-MM-DDTHH:MM:SSZ` to UNIX seconds (for legacy logs lacking `timestamp_ms`).
fn parse_iso8601_secs(text: &str) -> Option<u64> {
    let bytes = text.as_bytes();
    if bytes.len() < 20 || bytes[4] != b'-' || bytes[7] != b'-' || bytes[10] != b'T' {
        return None;
    }
    let y: i64 = text.get(0..4)?.parse().ok()?;
    let m: i64 = text.get(5..7)?.parse().ok()?;
    let d: i64 = text.get(8..10)?.parse().ok()?;
    let hh: i64 = text.get(11..13)?.parse().ok()?;
    let mm: i64 = text.get(14..16)?.parse().ok()?;
    let ss: i64 = text.get(17..19)?.parse().ok()?;
    // Howard Hinnant's civil-to-days algorithm.
    let y = y - i64::from(m <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    let secs = days * 86_400 + hh * 3_600 + mm * 60 + ss;
    u64::try_from(secs).ok()
}

/// Convert absolute [`FieldChange`]s into `rendom scene apply` command lines.
pub fn changes_to_absolute_commands(changes: &[FieldChange]) -> Vec<String> {
    let mut out = Vec::new();
    for ch in changes {
        let is_root = !ch.what.contains('.');
        match ch.op {
            ChangeOp::Added => {
                if let Some(val) = &ch.to {
                    if is_root && val.is_object() && val.get("name").is_some() {
                        let coll = if val.get("members").is_some() {
                            "groups"
                        } else if val.get("from").is_some() || val.get("camera").is_some() {
                            "shots"
                        } else {
                            "objects"
                        };
                        out.push(format!("add {coll} '{val}'"));
                    } else {
                        out.push(format!("set {} {val}", Value::String(ch.what.clone())));
                    }
                }
            }
            ChangeOp::Changed => {
                if let Some(val) = &ch.to {
                    out.push(format!("set {} {val}", Value::String(ch.what.clone())));
                }
            }
            ChangeOp::Removed => {
                if is_root {
                    out.push(format!("rm {}", Value::String(ch.what.clone())));
                }
            }
        }
    }
    out
}
