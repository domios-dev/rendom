//! Per-value live edits for the play window (`"owner"`) and `NAME.edits.json` sidecars.
//!
//! Every interactive edit is stored as absolute per-value [`FieldChange`]s (`thing + key`)
//! with a millisecond timestamp (`edited_at_ms`) and `base_rev`:
//! - Different values: owner's unsaved edits and external changes both stay, always.
//! - Same value: later timestamp wins; when an external edit is newer than an owner value
//!   (unsaved or already saved), the external value wins on screen and the owner's value is
//!   kept persistently until explicitly reclaimed ("Mine again") or dismissed — never cleared
//!   by a timer or by saving unrelated keys.
//! - Delete against move: the delete wins, and the owner's move is kept with the deleted
//!   entity so undoing the delete restores it at its new place.
//! - Undo/redo across Save: saving commits the net delta to `SceneStore` as `"owner"` without
//!   clearing the session's undo/redo stacks, so Ctrl+Z and Ctrl+Shift+Z continue stepping
//!   one edit at a time across saves (touching only this session's own values).
//! - Crash-safe drafts: unsaved work is auto-saved as `rendom.edits/2` beside the scene and
//!   reopened as unsaved; the draft file is removed only after its edits are really saved
//!   into the scene. Old `rendom.edits/1` files are never deleted on save until applied.

use crate::atomic::atomic_write;
use crate::batch::{parse_batch_text, sidecar_commands};
use crate::error::StoreError;
use crate::keys_merge::{
    apply_key_reclaim, is_object_keys_path, merge_key_arrays, parse_key_subpath,
};
use crate::log::LogEntry;
use crate::path::{
    ChangeOp, FieldChange, apply_field_change, diff_scenes, get_path, infer_collection,
    locate_root, remove_item, set_path, unset_path,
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

/// One committed interactive step by the window owner in this session.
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

/// An owner value that was superseded by a later external revision.
/// Persists until the owner clicks "Mine again", dismisses it, or edits that field again.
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
    /// Present when an old `rendom.edits/1` file was opened on a scene with `rev > 1`.
    pub legacy_notice: Option<LegacySidecarNotice>,
    /// Raw commands from a `rendom.edits/1` file when `current_rev <= 1` (unversioned scene),
    /// so callers may still convert them once on the initial scene.
    pub legacy_commands_to_convert: Vec<String>,
}

/// Per-value session edit state for the play window (author `"owner"`).
///
/// Session undo/redo stacks survive [`LiveEdits::commit_to_store`]: `committed_steps` tracks
/// which prefix of steps is already in `scene.json`, so Ctrl+Z and Ctrl+Shift+Z step one
/// action at a time across saves without ever touching another author's values or prior sessions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveEdits {
    pub author: String,
    pub base_rev: u64,
    next_step_id: u64,
    /// All active steps in this session (oldest first); NOT cleared by Save.
    pub steps: Vec<EditStep>,
    /// Redo stack for this session's undone steps; NOT cleared by Save.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    redo_stack: Vec<EditStep>,
    /// Exact snapshot of `steps` that was last committed into `scene.json` in this session.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    committed_steps: Vec<EditStep>,
    /// Revision number written by the last commit from this session (0 if not yet saved).
    #[serde(default)]
    pub last_commit_rev: u64,
    /// Owner values superseded by later external commits (persistent until reclaimed/dismissed).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub superseded: Vec<SupersededEdit>,
    /// `(field, their_rev)` pairs explicitly dismissed by the owner.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    dismissed_superseded: BTreeSet<(String, u64)>,
    /// Moves/edits kept against entities deleted externally so undoing the delete restores them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kept_removed: Vec<KeptRemoved>,
    /// Legacy `rendom.edits/1` warning if opened onto a newer revision without blind replay.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub legacy_notice: Option<LegacySidecarNotice>,
    /// True once `apply_legacy` has imported the legacy `rendom.edits/1` file into `steps`
    /// so committing those steps may finally clean up the old sidecar.
    #[serde(default)]
    legacy_applied: bool,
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
            committed_steps: Vec::new(),
            last_commit_rev: 0,
            superseded: Vec::new(),
            dismissed_superseded: BTreeSet::new(),
            kept_removed: Vec::new(),
            legacy_notice: None,
            legacy_applied: false,
        }
    }

    /// True if this session has uncommitted changes (new edits OR undone saved steps).
    pub fn dirty(&self) -> bool {
        self.steps != self.committed_steps
    }

    /// True if the owner can press Ctrl+Z in this session (works both before and after Save,
    /// and never reaches into prior sessions' history).
    pub fn can_undo(&self) -> bool {
        !self.steps.is_empty()
    }

    /// Alias kept for callers checking local session undo availability.
    pub fn can_undo_local(&self) -> bool {
        self.can_undo()
    }

    /// True if the owner has at least one undone step available for Ctrl+Shift+Z.
    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    /// Snapshot of the redo stack (for merging concurrent background save results).
    pub fn redo_stack_snapshot(&self) -> Vec<EditStep> {
        self.redo_stack.clone()
    }

    /// Restore the redo stack (for merging concurrent background save results).
    pub fn restore_redo(&mut self, stack: Vec<EditStep>) {
        self.redo_stack = stack;
    }

    /// Merge commit metadata from a finished background save snapshot into this live session
    /// WITHOUT touching `self.steps`, `self.redo_stack`, or `self.superseded` — so any step
    /// finished (or undone) while the save was running stays unsaved and undoable.
    pub fn adopt_commit_snapshot(&mut self, committed_snapshot: &LiveEdits, rev: u64) {
        self.last_commit_rev = rev;
        self.committed_steps = committed_snapshot.committed_steps.clone();
        self.kept_removed = committed_snapshot.kept_removed.clone();
        self.legacy_applied |= committed_snapshot.legacy_applied;
        if committed_snapshot.legacy_notice.is_none() {
            self.legacy_notice = None;
        }
    }

    /// Number of steps currently in `committed_steps` shared as a prefix with `steps`.
    fn committed_prefix_len(&self) -> usize {
        self.committed_steps
            .iter()
            .zip(self.steps.iter())
            .take_while(|(a, b)| a == b)
            .count()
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
        // Any field touched again by the owner supersedes the old superseded banner for it.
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

    /// Fast path: compute exact absolute [`FieldChange`]s for interactive `ops` against
    /// `current_overlaid`. When every op targets a single object (`Move`, `Scale`, or scalar
    /// `Set`), operates ONLY on that one entity instead of cloning & diffing the whole scene
    /// document (critical for multi-megabyte scenes!).
    pub fn record_ops_as_absolute(
        &mut self,
        store: &SceneStore,
        current_overlaid: &Value,
        ops: &[SceneOp],
        label: impl Into<String>,
        base_rev: u64,
        edited_at_ms: u64,
    ) -> Result<Option<u64>, StoreError> {
        let changes = compute_ops_absolute_changes(store, &self.author, current_overlaid, ops)?;
        Ok(self.record_step(label, base_rev, edited_at_ms, changes))
    }

    /// Undo ONLY this session's latest owner step (even across a prior Save!).
    /// Never touches another author's values and never reaches into prior sessions.
    pub fn undo(&mut self) -> bool {
        let Some(step) = self.steps.pop() else {
            return false;
        };
        self.superseded.retain(|s| s.step_id != step.id);
        self.redo_stack.push(step);
        true
    }

    /// Redo this session's latest undone owner step (even across a prior Save!).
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
        self.dismissed_superseded
            .insert((entry.field.clone(), entry.their_rev));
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

    /// One-click "Mine again" for all currently superseded owner fields.
    pub fn reclaim_all(&mut self, now_ms: u64, current_rev: u64) -> usize {
        let entries = std::mem::take(&mut self.superseded);
        if entries.is_empty() {
            return 0;
        }
        let count = entries.len();
        let mut changes = Vec::with_capacity(count);
        for entry in entries {
            self.dismissed_superseded
                .insert((entry.field.clone(), entry.their_rev));
            changes.push(FieldChange {
                op: entry.op,
                what: entry.field,
                from: entry.their_value,
                to: entry.mine_value,
            });
        }
        self.record_step("mine again", current_rev, now_ms, changes);
        count
    }

    /// Dismiss a superseded notice (or all notices when `field` is `None`) without reclaiming.
    pub fn dismiss_superseded(&mut self, field: Option<&str>) -> bool {
        let before = self.superseded.len();
        match field {
            Some(f) => {
                for s in self.superseded.iter().filter(|s| s.field == f) {
                    self.dismissed_superseded
                        .insert((s.field.clone(), s.their_rev));
                }
                self.superseded.retain(|s| s.field != f);
            }
            None => {
                for s in self.superseded.drain(..) {
                    self.dismissed_superseded.insert((s.field, s.their_rev));
                }
            }
        }
        self.superseded.len() != before
    }

    /// Explicitly apply an unapplied legacy `rendom.edits/1` file onto `current_overlaid`
    /// as absolute per-value steps so the owner can review, undo, or save them into the scene.
    pub fn apply_legacy(
        &mut self,
        store: &SceneStore,
        current_overlaid: &Value,
        current_rev: u64,
        edited_at_ms: u64,
    ) -> Result<bool, StoreError> {
        let Some(notice) = self.legacy_notice.clone() else {
            return Ok(false);
        };
        let parsed = parse_batch_text(&notice.commands.join("\n"))?;
        let ops: Vec<SceneOp> = parsed.into_iter().map(|c| c.op).collect();
        if ops.is_empty() {
            self.legacy_notice = None;
            self.legacy_applied = true;
            return Ok(false);
        }
        let recorded = self.record_ops_as_absolute(
            store,
            current_overlaid,
            &ops,
            "apply legacy edits",
            current_rev,
            edited_at_ms,
        )?;
        self.legacy_notice = None;
        self.legacy_applied = true;
        Ok(recorded.is_some())
    }

    /// Collect all absolute command lines for the active uncommitted delta.
    pub fn active_commands(&self) -> Vec<String> {
        let sup_fields: BTreeSet<&str> = self.superseded.iter().map(|s| s.field.as_str()).collect();
        let common = self.committed_prefix_len();
        let mut out = Vec::new();
        for step in &self.steps[common..] {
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

    /// Overlay the owner's uncommitted session delta (reverted committed steps + new unsaved steps)
    /// onto `latest_scene` (at `latest_rev`), using `revisions_since_base` to resolve timestamps,
    /// renames, and delete-vs-move.
    pub fn overlay_onto(
        &mut self,
        latest_scene: &Value,
        latest_rev: u64,
        revisions_since_base: &[LogEntry],
    ) -> Result<OverlayOutcome, StoreError> {
        let mut scene = latest_scene.clone();
        let mut applied_fields = Vec::new();
        let mut superseded: Vec<SupersededEdit> = self.superseded.clone();
        let mut kept_removed: Vec<KeptRemoved> = Vec::new();
        let mut missing = Vec::new();

        let common = self.committed_prefix_len();
        let reverted_committed = &self.committed_steps[common..];
        let unsaved_steps = &self.steps[common..];

        // 1. Check whether any external revision AFTER our last save overwrote a value we
        //    committed in this session (so "Mine again" remains available even after Save!).
        if self.last_commit_rev > 0 {
            let after_commit: Vec<&LogEntry> = revisions_since_base
                .iter()
                .filter(|r| r.rev > self.last_commit_rev && r.by != self.author)
                .collect();
            // Map each field committed in `committed_steps[..common]` to its committed step
            // (preserving the earliest `from` for `.keys` arrays so per-key diffing works).
            let mut committed_fields: BTreeMap<String, (&FieldChange, Option<Value>, u64)> =
                BTreeMap::new();
            for step in &self.committed_steps[..common] {
                for ch in &step.changes {
                    let first_from = committed_fields
                        .get(&ch.what)
                        .map(|(_, ff, _)| ff.clone())
                        .unwrap_or_else(|| ch.from.clone());
                    committed_fields.insert(ch.what.clone(), (ch, first_from, step.id));
                }
            }
            for (field, (ch, first_from, step_id)) in committed_fields {
                let match_field = parse_key_subpath(&field)
                    .map(|(kp, _, _)| kp)
                    .unwrap_or(field.as_str());
                if let Some(ext) = after_commit.iter().rev().find(|r| {
                    r.changed.iter().any(|c| {
                        path_overlaps(&c.what, match_field)
                            && !is_whole_entity_delete_or_restore(c, match_field, r)
                    })
                }) {
                    if is_object_keys_path(&field) {
                        let base_keys = first_from
                            .as_ref()
                            .and_then(|v| v.as_array())
                            .cloned()
                            .unwrap_or_default();
                        let ours_keys = ch
                            .to
                            .as_ref()
                            .and_then(|v| v.as_array())
                            .cloned()
                            .unwrap_or_default();
                        let disk_keys = get_path(&scene, &field)
                            .ok()
                            .flatten()
                            .and_then(|v| v.as_array().cloned())
                            .unwrap_or_default();
                        let km = merge_key_arrays(&base_keys, &disk_keys, &ours_keys, false);
                        for kc in km.conflicts {
                            let sub_path = kc.field_path(&field);
                            if self
                                .dismissed_superseded
                                .contains(&(sub_path.clone(), ext.rev))
                                || unsaved_steps.iter().any(|s| {
                                    s.changes.iter().any(|c| {
                                        c.what == sub_path || path_overlaps(&c.what, &field)
                                    })
                                })
                            {
                                continue;
                            }
                            superseded.retain(|s| s.field != sub_path);
                            superseded.push(SupersededEdit {
                                field: sub_path,
                                op: ChangeOp::Changed,
                                mine_value: kc.our_value,
                                their_value: kc.their_value,
                                their_by: ext.by.clone(),
                                their_rev: ext.rev,
                                step_id,
                            });
                        }
                        continue;
                    }
                    if self
                        .dismissed_superseded
                        .contains(&(field.clone(), ext.rev))
                    {
                        continue;
                    }
                    let their_val = get_path(&scene, &field).ok().flatten();
                    if their_val != ch.to
                        && !unsaved_steps
                            .iter()
                            .any(|s| s.changes.iter().any(|c| path_overlaps(&c.what, &field)))
                    {
                        superseded.retain(|s| s.field != field);
                        superseded.push(SupersededEdit {
                            field,
                            op: ch.op,
                            mine_value: ch.to.clone(),
                            their_value: their_val,
                            their_by: ext.by.clone(),
                            their_rev: ext.rev,
                            step_id,
                        });
                    }
                }
            }
        }

        // 2. Revert committed steps that the owner undid via Ctrl+Z AFTER a Save,
        //    ONLY on keys that still hold what this owner committed (never clobbering others!).
        let revs_after_commit: Vec<&LogEntry> = revisions_since_base
            .iter()
            .filter(|r| r.rev > self.last_commit_rev)
            .collect();
        for step in reverted_committed.iter().rev() {
            for ch in step.changes.iter().rev() {
                let orig_entity = ch.what.split('.').next().unwrap_or(&ch.what);
                let resolved_path = match trace_entity_in_revisions(orig_entity, &revs_after_commit)
                {
                    EntityTrace::Renamed { to } => rewrite_root(&ch.what, orig_entity, &to),
                    EntityTrace::Removed { .. } => continue,
                    EntityTrace::Present => ch.what.clone(),
                };
                let is_root = !resolved_path.contains('.');
                if let Some((keys_path, key_label, sub_field)) = parse_key_subpath(&resolved_path) {
                    let disk_keys = get_path(&scene, keys_path)
                        .ok()
                        .flatten()
                        .and_then(|v| v.as_array().cloned())
                        .unwrap_or_default();
                    let reverted = apply_key_reclaim(
                        &disk_keys,
                        key_label,
                        sub_field,
                        ch.from.as_ref(),
                    );
                    if reverted != disk_keys {
                        let _ = set_path(&mut scene, keys_path, Value::Array(reverted));
                        applied_fields.push(resolved_path);
                    }
                    continue;
                }
                if is_object_keys_path(&resolved_path) {
                    let committed_keys = ch
                        .to
                        .as_ref()
                        .and_then(|v| v.as_array())
                        .cloned()
                        .unwrap_or_default();
                    let old_keys = ch
                        .from
                        .as_ref()
                        .and_then(|v| v.as_array())
                        .cloned()
                        .unwrap_or_default();
                    let disk_keys = get_path(&scene, &resolved_path)
                        .ok()
                        .flatten()
                        .and_then(|v| v.as_array().cloned())
                        .unwrap_or_default();
                    // Invert committed_keys -> old_keys via 3-way merge against disk_keys so
                    // another author's keys on the same object are NEVER clobbered by Ctrl+Z!
                    let km = merge_key_arrays(&committed_keys, &disk_keys, &old_keys, false);
                    if km.merged != disk_keys {
                        if km.merged.is_empty() && ch.from.is_none() {
                            let _ = unset_path(&mut scene, &resolved_path);
                        } else {
                            let _ = set_path(&mut scene, &resolved_path, Value::Array(km.merged));
                        }
                        applied_fields.push(resolved_path);
                    }
                    continue;
                }
                match ch.op {
                    ChangeOp::Changed => {
                        if let (Some(old_val), Some(new_val)) = (&ch.from, &ch.to)
                            && get_path(&scene, &resolved_path).ok().flatten().as_ref()
                                == Some(new_val)
                        {
                            let _ = set_path(&mut scene, &resolved_path, old_val.clone());
                            applied_fields.push(resolved_path);
                        }
                    }
                    ChangeOp::Added => {
                        if is_root {
                            if locate_root(&scene, &resolved_path).is_some() {
                                let _ = remove_item(&mut scene, &resolved_path);
                                applied_fields.push(resolved_path);
                            }
                        } else if let Some(new_val) = &ch.to
                            && get_path(&scene, &resolved_path).ok().flatten().as_ref()
                                == Some(new_val)
                        {
                            let _ = unset_path(&mut scene, &resolved_path);
                            applied_fields.push(resolved_path);
                        }
                    }
                    ChangeOp::Removed => {
                        if let Some(old_val) = &ch.from {
                            if is_root && old_val.is_object() {
                                if locate_root(&scene, &resolved_path).is_none() {
                                    let coll = infer_collection_from_val(old_val);
                                    let _ = crate::path::add_item(&mut scene, coll, old_val.clone());
                                    applied_fields.push(resolved_path);
                                }
                            } else if get_path(&scene, &resolved_path).ok().flatten().is_none() {
                                let _ = set_path(&mut scene, &resolved_path, old_val.clone());
                                applied_fields.push(resolved_path);
                            }
                        }
                    }
                }
            }
        }

        // 3. Flatten uncommitted forward steps (`steps[common..]`) into per-key latest edits.
        #[derive(Clone)]
        struct ActiveEntry {
            change: FieldChange,
            first_from: Option<Value>,
            step_id: u64,
            base_rev: u64,
            edited_at_ms: u64,
        }
        let mut active_order: Vec<String> = Vec::new();
        let mut active_map: BTreeMap<String, ActiveEntry> = BTreeMap::new();
        for step in unsaved_steps {
            for ch in &step.changes {
                let first_from = active_map
                    .get(&ch.what)
                    .map(|prev| prev.first_from.clone())
                    .unwrap_or_else(|| ch.from.clone());
                if !active_map.contains_key(&ch.what) {
                    active_order.push(ch.what.clone());
                }
                active_map.insert(
                    ch.what.clone(),
                    ActiveEntry {
                        change: ch.clone(),
                        first_from,
                        step_id: step.id,
                        base_rev: step.base_rev,
                        edited_at_ms: step.edited_at_ms,
                    },
                );
            }
        }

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

            let overlap_path = parse_key_subpath(&effective_path)
                .map(|(kp, _, _)| kp)
                .unwrap_or(effective_path.as_str());

            // Decision #2: owner's unsaved value counts with the time he set it; an agent's LATER
            // write wins, and the owner sees a persistent "Mine again" prompt.
            let later_external = relevant_revs.iter().rev().find(|r| {
                let touched = r.changed.iter().any(|c| {
                    path_overlaps(&c.what, overlap_path)
                        && !is_whole_entity_delete_or_restore(c, overlap_path, r)
                });
                if !touched {
                    return false;
                }
                let ext_ms = entry_timestamp_ms(r);
                ext_ms > entry.edited_at_ms
                    || (r.timestamp_ms.is_none()
                        && ext_ms == entry.edited_at_ms
                        && r.rev > entry.base_rev)
            });

            // Per-key reclaim step (`pillar.keys@1s.pos`): merge just that key onto disk!
            if let Some((keys_path, key_label, sub_field)) = parse_key_subpath(&effective_path) {
                let target_entity = keys_path.split('.').next().unwrap_or(keys_path);
                if locate_root(&scene, target_entity).is_none() {
                    if !missing.iter().any(|m| m == target_entity) {
                        missing.push(target_entity.to_string());
                    }
                    continue;
                }
                let disk_keys = get_path(&scene, keys_path)
                    .ok()
                    .flatten()
                    .and_then(|v| v.as_array().cloned())
                    .unwrap_or_default();
                let merged_keys = apply_key_reclaim(
                    &disk_keys,
                    key_label,
                    sub_field,
                    effective_change.to.as_ref(),
                );
                let _ = set_path(&mut scene, keys_path, Value::Array(merged_keys));
                applied_fields.push(effective_path);
                continue;
            }

            // Per-key 3-way merge for `<object>.keys`: different keys & time-move+value-change
            // both survive; only same-key sub-field conflicts supersede under later-wins!
            if is_object_keys_path(&effective_path) {
                let target_entity = effective_path
                    .split('.')
                    .next()
                    .unwrap_or(&effective_path);
                if locate_root(&scene, target_entity).is_none() {
                    if !missing.iter().any(|m| m == target_entity) {
                        missing.push(target_entity.to_string());
                    }
                    continue;
                }
                let base_keys = entry
                    .first_from
                    .as_ref()
                    .and_then(|v| v.as_array())
                    .cloned()
                    .unwrap_or_default();
                let disk_keys = get_path(&scene, &effective_path)
                    .ok()
                    .flatten()
                    .and_then(|v| v.as_array().cloned())
                    .unwrap_or_default();
                let ours_keys = effective_change
                    .to
                    .as_ref()
                    .and_then(|v| v.as_array())
                    .cloned()
                    .unwrap_or_default();
                let ours_wins = later_external.is_none();
                let km = merge_key_arrays(&base_keys, &disk_keys, &ours_keys, ours_wins);
                if km.merged.is_empty() && effective_change.to.is_none() {
                    let _ = unset_path(&mut scene, &effective_path);
                } else {
                    let _ = set_path(&mut scene, &effective_path, Value::Array(km.merged));
                }
                if let Some(ext) = later_external {
                    for kc in km.conflicts {
                        let sub_path = kc.field_path(&effective_path);
                        if !self
                            .dismissed_superseded
                            .contains(&(sub_path.clone(), ext.rev))
                        {
                            superseded.retain(|s| s.field != sub_path);
                            superseded.push(SupersededEdit {
                                field: sub_path,
                                op: ChangeOp::Changed,
                                mine_value: kc.our_value,
                                their_value: kc.their_value,
                                their_by: ext.by.clone(),
                                their_rev: ext.rev,
                                step_id: entry.step_id,
                            });
                        }
                    }
                }
                applied_fields.push(effective_path);
                continue;
            }

            if let Some(ext) = later_external {
                let their_val = get_path(&scene, &effective_path).ok().flatten();
                if their_val != effective_change.to {
                    if !self
                        .dismissed_superseded
                        .contains(&(effective_path.clone(), ext.rev))
                    {
                        superseded.retain(|s| s.field != effective_path);
                        superseded.push(SupersededEdit {
                            field: effective_path,
                            op: effective_change.op,
                            mine_value: effective_change.to.clone(),
                            their_value: their_val,
                            their_by: ext.by.clone(),
                            their_rev: ext.rev,
                            step_id: entry.step_id,
                        });
                    }
                    continue;
                }
            }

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

        // Keep any prior kept_removed whose entity is still absent.
        for prev in &self.kept_removed {
            if locate_root(&scene, &prev.name).is_none()
                && !kept_removed.iter().any(|k| k.name == prev.name)
            {
                kept_removed.push(prev.clone());
            }
        }
        self.superseded = superseded.clone();
        self.kept_removed = kept_removed.clone();
        if !self.dirty() && self.steps.is_empty() {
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

    /// Commit this session's uncommitted delta into `store` as author `"owner"` using
    /// `based_on(self.base_rev).later_wins()`.
    ///
    /// - Preserves `self.steps` and `self.redo_stack` so Ctrl+Z / Ctrl+Shift+Z continue working
    ///   one step at a time across the save!
    /// - Preserves `self.superseded` so the owner's lost value stays reachable via "Mine again"
    ///   even after saving other keys!
    /// - Removes the `NAME.edits.json` sidecar ONLY when edits were really committed AND no
    ///   unapplied legacy `rendom.edits/1` file is being protected.
    pub fn commit_to_store(
        &mut self,
        store: &SceneStore,
        options: &MutateOptions,
        hook: &dyn SceneHook,
    ) -> Result<MutationResult, StoreError> {
        self.commit_to_store_inner(store, options, hook, true)
    }

    /// Commit into `store` WITHOUT deleting `NAME.edits.json`. Used by off-thread background
    /// save workers so a slow save can never delete a crash-recovery draft written by a newer
    /// owner step finished while the save was in flight.
    pub fn commit_to_store_keeping_draft(
        &mut self,
        store: &SceneStore,
        options: &MutateOptions,
        hook: &dyn SceneHook,
    ) -> Result<MutationResult, StoreError> {
        self.commit_to_store_inner(store, options, hook, false)
    }

    fn commit_to_store_inner(
        &mut self,
        store: &SceneStore,
        options: &MutateOptions,
        hook: &dyn SceneHook,
        remove_draft: bool,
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

        // If the only thing left is a move on an entity deleted externally, commit it via
        // `merge_document` so `kept_removed` is recorded in history!
        if overlaid.scene == latest_scene
            && !overlaid.kept_removed.is_empty()
            && self.base_rev > 0
            && self.dirty()
        {
            let mut proposed = store.at(self.base_rev)?;
            let common = self.committed_prefix_len();
            for step in &self.steps[common..] {
                for ch in &step.changes {
                    let _ = apply_field_change(&mut proposed, ch, None);
                }
            }
            let result = owner_store.merge_document(&proposed, options, hook)?;
            if !options.dry_run && !result.noop {
                self.committed_steps = self.steps.clone();
                self.last_commit_rev = result.rev;
                self.kept_removed.clear();
                if remove_draft {
                    self.remove_draft_sidecar_if_safe(store.path());
                }
            }
            return Ok(result);
        }

        if overlaid.scene == latest_scene {
            if !options.dry_run && self.legacy_notice.is_none() && self.dirty() {
                self.committed_steps = self.steps.clone();
                if remove_draft {
                    self.remove_draft_sidecar_if_safe(store.path());
                }
            }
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

        let result = owner_store.merge_from_base(&latest_scene, &overlaid.scene, options, hook)?;
        if !options.dry_run && !result.noop {
            self.committed_steps = self.steps.clone();
            self.last_commit_rev = result.rev;
            self.kept_removed.clear();
            if remove_draft {
                self.remove_draft_sidecar_if_safe(store.path());
            }
        }
        Ok(result)
    }

    /// Save unsaved edits to the sidecar file `NAME.edits.json` beside `scene_path` using
    /// `"schema": "rendom.edits/2"`.
    ///
    /// If an unapplied legacy `rendom.edits/1` file is still on disk (`legacy_notice.is_some()`),
    /// refuses to overwrite it and returns `Ok(None)` so legacy data is never lost.
    pub fn save_draft_sidecar(&self, scene_path: &Path) -> Result<Option<PathBuf>, StoreError> {
        if self.legacy_notice.is_some() {
            return Ok(None);
        }
        if !self.dirty() {
            self.remove_draft_sidecar_if_safe(scene_path);
            return Ok(None);
        }
        let path = edits_sidecar_path(scene_path);
        let commands = self.active_commands();
        let payload = json!({
            "schema": EDITS_SCHEMA_V2,
            "author": self.author,
            "base_rev": self.base_rev,
            "last_commit_rev": self.last_commit_rev,
            "steps": self.steps,
            "committed_steps": self.committed_steps,
            "superseded": self.superseded,
            "commands": commands,
        });
        let mut bytes = serde_json::to_vec_pretty(&payload)
            .map_err(|e| StoreError::invalid_json("serialize edits sidecar", e))?;
        bytes.push(b'\n');
        atomic_write(&path, &bytes)?;
        Ok(Some(path))
    }

    /// Save unsaved edits explicitly to `NAME.edits.json` (`rendom.edits/2`).
    pub fn save_sidecar(&mut self, scene_path: &Path) -> Result<PathBuf, StoreError> {
        let path = edits_sidecar_path(scene_path);
        let commands = self.active_commands();
        let payload = json!({
            "schema": EDITS_SCHEMA_V2,
            "author": self.author,
            "base_rev": self.base_rev,
            "last_commit_rev": self.last_commit_rev,
            "steps": self.steps,
            "committed_steps": self.committed_steps,
            "superseded": self.superseded,
            "commands": commands,
        });
        let mut bytes = serde_json::to_vec_pretty(&payload)
            .map_err(|e| StoreError::invalid_json("serialize edits sidecar", e))?;
        bytes.push(b'\n');
        atomic_write(&path, &bytes)?;
        Ok(path)
    }

    /// Remove `NAME.edits.json` ONLY if it is safe to do so:
    /// - NEVER deletes an unapplied `rendom.edits/1` file (`legacy_notice.is_some()`).
    /// - Deletes `rendom.edits/1` ONLY if `self.legacy_applied` is true (its edits were really
    ///   committed into `scene.json` just now).
    /// - Always safe to remove a `rendom.edits/2` crash-recovery draft after a real commit.
    pub fn remove_draft_sidecar_if_safe(&self, scene_path: &Path) {
        if self.legacy_notice.is_some() {
            return;
        }
        let path = edits_sidecar_path(scene_path);
        let Ok(text) = std::fs::read_to_string(&path) else {
            return;
        };
        let Ok(value) = serde_json::from_str::<Value>(text.trim_start_matches('\u{feff}')) else {
            return;
        };
        let schema = value.get("schema").and_then(Value::as_str);
        if schema == Some(EDITS_SCHEMA_V2)
            || (schema == Some(EDITS_SCHEMA_V1) && self.legacy_applied)
        {
            let _ = std::fs::remove_file(path);
        }
    }

    /// Open `NAME.edits.json` beside `scene_path`.
    ///
    /// - `rendom.edits/2`: loads steps & `committed_steps` so recovered drafts reopen as unsaved
    ///   (`dirty() == true` whenever `steps != committed_steps`).
    /// - `rendom.edits/1` (old format, relative commands, no `base_rev`): always opens cleanly!
    ///   When `current_rev > 1` (the scene has moved to another revision), refuses blind replay,
    ///   preserves the file untouched, and attaches an actionable [`LegacySidecarNotice`].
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
                let last_commit_rev = value
                    .get("last_commit_rev")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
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
                let committed_steps: Vec<EditStep> = value
                    .get("committed_steps")
                    .cloned()
                    .map(serde_json::from_value)
                    .transpose()
                    .map_err(|e| StoreError::invalid_json("edits committed_steps", e))?
                    .unwrap_or_default();
                let superseded: Vec<SupersededEdit> = value
                    .get("superseded")
                    .cloned()
                    .map(serde_json::from_value)
                    .transpose()
                    .map_err(|e| StoreError::invalid_json("edits superseded", e))?
                    .unwrap_or_default();
                let next_step_id = steps
                    .iter()
                    .chain(committed_steps.iter())
                    .map(|s| s.id)
                    .max()
                    .unwrap_or(0)
                    + 1;
                let edits = LiveEdits {
                    author,
                    base_rev,
                    next_step_id,
                    steps,
                    redo_stack: Vec::new(),
                    committed_steps,
                    last_commit_rev,
                    superseded,
                    dismissed_superseded: BTreeSet::new(),
                    kept_removed: Vec::new(),
                    legacy_notice: None,
                    legacy_applied: false,
                };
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
                    let file_name = path
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .into_owned();
                    let message = if relative_commands > 0 {
                        format!(
                            "Old edits file ({file_name}, {relative_commands} relative command{}, no base revision) on rev {current_rev}: kept untouched — run `rendom play show --apply-legacy` or `rendom scene apply {file_name} --by owner` to apply.",
                            if relative_commands == 1 { "" } else { "s" }
                        )
                    } else {
                        format!(
                            "Old edits file ({file_name}, no base revision) on rev {current_rev}: kept untouched — run `rendom play show --apply-legacy` or `rendom scene apply {file_name} --by owner` to apply.",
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
                    edits.legacy_applied = !commands.is_empty();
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

/// Fast single-entity / full-scene op evaluation returning exact absolute [`FieldChange`]s.
///
/// For `Move`, `Scale`, and single-entity `Set` (the hot path during gizmo drags and edits),
/// extracts ONLY the targeted entity into a tiny scratch scene (~1 KB) instead of cloning
/// and diffing a multi-megabyte scene document.
fn compute_ops_absolute_changes(
    store: &SceneStore,
    author: &str,
    current_overlaid: &Value,
    ops: &[SceneOp],
) -> Result<Vec<FieldChange>, StoreError> {
    if let Some(fast) = try_fast_single_entity_ops(store, author, current_overlaid, ops)? {
        return Ok(fast);
    }
    let after = store.by(author).preview_transforms(current_overlaid, ops)?;
    Ok(diff_scenes(current_overlaid, &after))
}

fn try_fast_single_entity_ops(
    store: &SceneStore,
    author: &str,
    scene: &Value,
    ops: &[SceneOp],
) -> Result<Option<Vec<FieldChange>>, StoreError> {
    if ops.is_empty() {
        return Ok(Some(Vec::new()));
    }
    let mut target_name: Option<&str> = None;
    for op in ops {
        let name = match op {
            SceneOp::Move { name, .. } | SceneOp::Scale { name, .. } => name.as_str(),
            SceneOp::Set { path, .. } => path.split('.').next().unwrap_or_default(),
            _ => return Ok(None),
        };
        if name.is_empty() {
            return Ok(None);
        }
        match target_name {
            None => target_name = Some(name),
            Some(prev) if prev == name => {}
            Some(_) => return Ok(None),
        }
    }
    let name = target_name.expect("non-empty ops");
    let Some(coll) = infer_collection(scene, name) else {
        return Ok(None);
    };
    let Some(loc) = locate_root(scene, name) else {
        return Ok(None);
    };
    let Some(entity) = crate::path::get_entity(scene, &loc) else {
        return Ok(None);
    };
    // Groups can reference other members during move/scale; fall back to full scene for groups.
    if coll == "groups" {
        return Ok(None);
    }
    let scratch_before = json!({ coll: [entity.clone()] });
    let scratch_after = store.by(author).preview_transforms(&scratch_before, ops)?;
    Ok(Some(diff_scenes(&scratch_before, &scratch_after)))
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

fn is_whole_entity_delete_or_restore(c: &FieldChange, effective_path: &str, r: &LogEntry) -> bool {
    !c.what.contains('.')
        && effective_path.contains('.')
        && (c.op == ChangeOp::Removed
            || (c.op == ChangeOp::Added && (r.undone_rev.is_some() || r.undone_to.is_some())))
}

fn infer_collection_from_val(val: &Value) -> &'static str {
    if val.get("members").is_some() {
        "groups"
    } else if val.get("from").is_some() || val.get("camera").is_some() {
        "shots"
    } else {
        "objects"
    }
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
                let coll = infer_collection_from_val(&snap);
                removed = Some((entry.by.clone(), entry.rev, snap, coll.to_string()));
            }
        } else if entry
            .changed
            .iter()
            .any(|c| c.op == ChangeOp::Added && c.what == current)
        {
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
                        let coll = infer_collection_from_val(val);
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
