use crate::arrange::{
    KeptSeed, ShaderReference, copy_in_scene, move_in_scene, rename_in_scene, rename_in_variant,
    scan_shader_references, swap_in_scene,
};
use crate::atomic::{AtomicWriteObserver, atomic_write, atomic_write_if};
use crate::batch::parse_batch_text;
use crate::error::{ExitCode, StoreError, VariantConflict};
use crate::keys_merge::{KeyConflict, is_object_keys_path, merge_key_arrays};
use crate::lock::{DEFAULT_LOCK_TIMEOUT, lock_exclusive, lock_shared_if_exists};
use crate::log::{LogEntry, Renamed, append, tail};
use crate::path::{
    ChangeOp, FieldChange, add_item, apply_field_change, diff_scenes, get_path, infer_collection,
    remove_item, set_path, unset_path, validate_scene_names,
};
use crate::scene_lock::{
    LockFile, SceneLock, check_locks, path_overlaps, put_lock, rename_locks, take_lock,
};
use crate::writers::{
    Base, EntityStatus, FieldConflict, KeptRemoved, OUTSIDE, Origins, Superseded,
    SupersededNotice, UNNAMED,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// One failure reported by a pre-write check hook (e.g. layout or scale rules).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckFailure {
    pub code: String,
    pub message: String,
    pub next: String,
}

/// Summary of pre-write checks attached to every mutation result.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CheckSummary {
    pub failed: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<CheckFailure>,
}

impl CheckSummary {
    pub fn ok() -> Self {
        Self {
            failed: 0,
            failures: Vec::new(),
        }
    }

    pub fn from_failures(failures: Vec<CheckFailure>) -> Self {
        Self {
            failed: failures.len(),
            failures,
        }
    }
}

/// An object that moved as a downstream consequence of a scene change
/// (populated by the layout crate's [`SceneHook`] implementation).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MovedEntry {
    pub name: String,
    #[serde(flatten)]
    pub changes: Map<String, Value>,
    pub because: String,
}

/// Result returned by a [`SceneHook`] before a change is written.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HookOutcome {
    pub check: CheckSummary,
    #[serde(default)]
    pub moved: Vec<MovedEntry>,
}

/// Pluggable pre-write check and downstream-movement hook.
///
/// The layout/validation crate implements this trait so `rendom-store` stays free
/// of scene and solver types while still refusing invalid edits before writing
/// and reporting what moved because of an edit.
pub trait SceneHook {
    fn inspect(&self, before: &Value, after: &Value, changed: &[FieldChange]) -> HookOutcome;
}

/// Default hook that accepts every change and reports no downstream moves.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopHook;

impl SceneHook for NoopHook {
    fn inspect(&self, _before: &Value, _after: &Value, _changed: &[FieldChange]) -> HookOutcome {
        HookOutcome::default()
    }
}

/// Adapter turning a closure into a [`SceneHook`].
pub struct FnHook<F>(pub F);

impl<F> FnHook<F>
where
    F: Fn(&Value, &Value, &[FieldChange]) -> HookOutcome,
{
    pub fn new(f: F) -> Self {
        Self(f)
    }
}

impl<F> SceneHook for FnHook<F>
where
    F: Fn(&Value, &Value, &[FieldChange]) -> HookOutcome,
{
    fn inspect(&self, before: &Value, after: &Value, changed: &[FieldChange]) -> HookOutcome {
        (self.0)(before, after, changed)
    }
}

/// Options controlling a scene mutation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MutateOptions {
    /// When `true`, compute diff/checks/moves and write zero bytes to disk.
    pub dry_run: bool,
    /// When `Some(rev)`, refuse the mutation with `scene.rev_conflict` if the
    /// current revision differs from `rev`.
    pub expect_rev: Option<u64>,
}

/// Options for creating a new scene store (`SceneStore::create_with_options`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CreateOptions {
    /// Optional list of allowed top-level keys. Any other key fails with `scene.unknown_key`.
    pub allowed_top_keys: Option<Vec<String>>,
}

/// Options for [`SceneStore::rename`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RenameOptions {
    pub mutate: MutateOptions,
    /// When `false` (default), `rename` refuses if any film shader file references
    /// `OBJECT_<UPPER_NAME>` and lists those files. Set `true` to confirm and proceed.
    pub confirm_shaders: bool,
}

/// Structured result of [`SceneStore::rename`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RenameResult {
    #[serde(flatten)]
    pub mutation: MutationResult,
    /// If the seeds of the old name were written down in the object, so that its stones stay: the
    /// number of the old name, from which they come.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub written_seed: Option<u32>,
    /// Why the seeds of the old name could not be written down, so that the pattern may change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed_lost: Option<String>,
    /// Film shader files referencing `OBJECT_<UPPER_OLD_NAME>`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shader_files: Vec<ShaderReference>,
    /// Stored variant names updated to follow the rename.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub updated_variants: Vec<String>,
    /// Active lock targets updated to follow the rename.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub updated_locks: Vec<String>,
}

/// One operation inside a batched mutation (`SceneStore::apply`, `apply_file`, `apply_text`).
#[derive(Debug, Clone, PartialEq)]
pub enum SceneOp {
    Set {
        path: String,
        value: Value,
    },
    Unset {
        path: String,
    },
    Add {
        collection: String,
        item: Value,
    },
    Rm {
        name: String,
    },
    Copy {
        source: String,
        new_name: String,
        overrides: Vec<(String, Value)>,
    },
    Move {
        name: String,
        by: [f64; 3],
    },
    Swap {
        a: String,
        b: String,
    },
    Rename {
        old_name: String,
        new_name: String,
        confirm_shaders: bool,
    },
    Lock {
        target: String,
        why: String,
    },
    /// Takes a lock away, or releases a hold.
    Unlock {
        target: String,
    },
    /// Keeps everybody but the writer himself off the target.
    Hold {
        target: String,
        why: String,
    },
    Scale {
        name: String,
        factor: f64,
        /// 0, 1 or 2: only the metres along x, y or z.
        axis: Option<usize>,
    },
}

/// Structured result of any changing operation (`set`, `add`, `rm`, `apply`, `undo`, `variant_keep`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MutationResult {
    pub dry_run: bool,
    pub noop: bool,
    pub rev: u64,
    pub previous_rev: u64,
    pub changed: Vec<FieldChange>,
    pub moved: Vec<MovedEntry>,
    pub check: CheckSummary,
    /// The scene file was no JSON: what stood in it is kept in this file beside it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub broken_kept: Option<PathBuf>,
    /// Earlier authors' values overwritten by this change (each is one undo away).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub superseded: Vec<Superseded>,
    /// Edits kept against entities that were deleted since `base_rev`, so undoing the delete
    /// brings them back with these edits applied.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kept_removed: Vec<KeptRemoved>,
}

/// Result of `SceneStore::diff(rev_a, rev_b)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiffResult {
    pub from_rev: u64,
    pub to_rev: u64,
    pub changed: Vec<FieldChange>,
    pub words: Vec<String>,
}

/// Result of [`SceneStore::changes_since`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChangesSince {
    pub since: u64,
    /// The present revision. Ask with it next time.
    pub rev: u64,
    pub revisions: Vec<LogEntry>,
}

/// One key difference stored in a [`Variant`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VariantDiff {
    pub what: String,
    pub from: Value,
    pub to: Value,
}

/// A lightweight variant that holds only its differences from `base_rev`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Variant {
    pub name: String,
    pub base_rev: u64,
    pub differs: Vec<VariantDiff>,
}

impl SceneOp {
    /// The things in the scene that the operation speaks about.
    fn names(&self) -> Vec<&str> {
        match self {
            Self::Add { .. } => Vec::new(),
            Self::Swap { a, b } => vec![a, b],
            Self::Set { path: name, .. }
            | Self::Unset { path: name }
            | Self::Lock { target: name, .. }
            | Self::Hold { target: name, .. }
            | Self::Unlock { target: name }
            | Self::Rm { name }
            | Self::Copy { source: name, .. }
            | Self::Move { name, .. }
            | Self::Scale { name, .. }
            | Self::Rename { old_name: name, .. } => {
                vec![name.trim().split('.').next().unwrap_or_default()]
            }
        }
    }
}

impl Present {
    /// If a name is taken because somebody has added it since the base, the error says who.
    fn explain_duplicate(&self, error: StoreError, name: &str, yours: Option<&Value>) -> StoreError {
        if error.code != "scene.duplicate_name" {
            return error;
        }
        let taken = self.base.as_ref().and_then(|base| base.taken(name, yours));
        taken.unwrap_or(error)
    }
}

/// Revisioned, crash-safe JSON store for a film's scene file.
///
/// Only one writer touches the scene file at a time; every write goes through
/// a temporary file in the same directory, `sync_all`, and atomic rename.
#[derive(Debug, Clone)]
pub struct SceneStore {
    path: PathBuf,
    history_dir: PathBuf,
    lock_timeout: Duration,
    by: String,
    base_rev: Option<u64>,
    later_wins: bool,
}

/// The operation in the log for a scene that was there before its history.
const FOUND: &str = "found";

/// The scene a change starts from, and who makes it on which base.
struct Present {
    rev: u64,
    scene: Value,
    /// Digest of the scene file; `None` if there must not be one yet.
    digest: Option<String>,
    /// A dry run has seen a change from outside and could not record it.
    outside: Option<LogEntry>,
    base: Option<Base>,
}

/// A running batch in the scene store. The translator can see the staged scene,
/// and the store keeps the locks, variants and conflict history with it.
pub struct SceneBatch<'a> {
    store: &'a SceneStore,
    present: Present,
    after: Value,
    initial_locks: Vec<SceneLock>,
    staged_locks: Vec<SceneLock>,
    staged_variants: Vec<(Variant, bool)>,
    origins: Origins,
    renamed: Vec<Renamed>,
    conflicts: Vec<FieldConflict>,
    superseded: Vec<Superseded>,
    kept_removed: Vec<KeptRemoved>,
    key_merged_paths: std::collections::BTreeSet<String>,
    conflict_line: Option<usize>,
    syntax_error: Option<StoreError>,
    operation_error: Option<StoreError>,
}

impl<'a> SceneBatch<'a> {
    fn new(store: &'a SceneStore, present: Present) -> Result<Self, StoreError> {
        let initial_locks = store.read_locks_unlocked()?;
        let staged_locks = initial_locks.clone();
        let staged_variants = store.variant_list_unlocked()?.into_iter()
            .map(|name| store.variant_get_unlocked(&name).map(|variant| (variant, false)))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            store, after: present.scene.clone(), present, initial_locks, staged_locks,
            staged_variants, origins: Origins::default(), renamed: Vec::new(),
            conflicts: Vec::new(), superseded: Vec::new(), kept_removed: Vec::new(),
            key_merged_paths: Default::default(), conflict_line: None, syntax_error: None,
            operation_error: None,
        })
    }

    pub fn scene(&self) -> Result<&Value, StoreError> {
        if let Some(error) = self.syntax_error.as_ref().or(self.operation_error.as_ref()) {
            return Err(error.clone());
        }
        self.check_conflicts()?;
        Ok(&self.after)
    }

    pub fn before(&self) -> &Value {
        &self.present.scene
    }

    /// Accept one translated line, retaining syntax errors ahead of operation
    /// errors as in parsing a complete batch before applying it.
    pub fn push(&mut self, line: usize, parsed: Result<Vec<SceneOp>, StoreError>) {
        match parsed {
            Err(error) => { self.syntax_error.get_or_insert(error); }
            Ok(ops) if self.syntax_error.is_none() && self.operation_error.is_none() => {
                for op in &ops {
                    if let Err(error) = self.stage(Some(line), op) {
                        self.operation_error = Some(error);
                        break;
                    }
                }
            }
            Ok(_) => {}
        }
    }

    fn check_conflicts(&self) -> Result<(), StoreError> {
        if self.conflicts.is_empty() {
            return Ok(());
        }
        let error = StoreError::conflict(&self.conflicts);
        Err(match self.conflict_line {
            Some(line) => error.at_line(line),
            None => error,
        })
    }

    fn stage(&mut self, line_opt: Option<usize>, op: &SceneOp) -> Result<(), StoreError> {
        let Self {
            store, present, after, staged_locks, staged_variants, origins, renamed,
            conflicts, superseded, kept_removed, key_merged_paths, conflict_line, ..
        } = self;
        let tag = |e: StoreError| match line_opt {
            Some(l) => e.at_line(l),
            None => e,
        };
        let mut effective_op = op.clone();
        let mut routed_to_removed: Option<(String, String, String, u64, Value)> = None;
        if let Some(base) = &present.base {
            if store.later_wins {
                for name in op.names() {
                    match base.entity_status(origins.of(name)) {
                        EntityStatus::Present => {}
                        EntityStatus::Renamed { to, .. } => {
                            effective_op = retarget_op(&effective_op, name, &to);
                        }
                        EntityStatus::Removed {
                            by,
                            rev,
                            collection,
                            snapshot,
                        } => {
                            if matches!(effective_op, SceneOp::Rm { .. }) {
                                // Already deleted; nothing more to do.
                                routed_to_removed = Some((
                                    name.to_string(),
                                    collection,
                                    by,
                                    rev,
                                    snapshot,
                                ));
                            } else if matches!(
                                effective_op,
                                SceneOp::Set { .. }
                                    | SceneOp::Unset { .. }
                                    | SceneOp::Move { .. }
                                    | SceneOp::Scale { .. }
                            ) {
                                routed_to_removed = Some((
                                    name.to_string(),
                                    collection,
                                    by,
                                    rev,
                                    snapshot,
                                ));
                            } else {
                                return Err(tag(StoreError::gone(name, None, &by, rev)));
                            }
                            break;
                        }
                    }
                }
            } else {
                for name in op.names() {
                    base.still_there(origins.of(name)).map_err(tag)?;
                }
            }
        }
        if let Some((entity, collection, removed_by, removed_rev, initial_snap)) =
            routed_to_removed
        {
            if !matches!(effective_op, SceneOp::Rm { .. }) {
                // Delete wins in the live scene; keep the move/edit with the deleted
                // snapshot so undoing the delete restores it at its updated pose.
                let existing_snap = kept_removed
                    .iter()
                    .rev()
                    .find(|k| k.name == entity)
                    .map(|k| k.snapshot.clone())
                    .unwrap_or(initial_snap);
                let mut scratch = serde_json::json!({ &collection: [existing_snap] });
                let scratch_before = scratch.clone();
                transform_in_scene(&mut scratch, &effective_op).map_err(tag)?;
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
                    if let Some(slot) = kept_removed.iter_mut().find(|k| k.name == entity) {
                        slot.snapshot = updated_snap;
                        for f in fields {
                            if !slot.fields.contains(&f) {
                                slot.fields.push(f);
                            }
                        }
                    } else {
                        kept_removed.push(KeptRemoved {
                            name: entity,
                            collection,
                            removed_by,
                            removed_rev,
                            snapshot: updated_snap,
                            fields,
                        });
                    }
                }
            }
            return Ok(());
        }
        match &effective_op {
            SceneOp::Lock { target, why } => {
                put_lock(staged_locks, after, target, why, false, &store.by)
                    .map_err(tag)?;
            }
            SceneOp::Hold { target, why } => {
                put_lock(staged_locks, after, target, why, true, &store.by)
                    .map_err(tag)?;
            }
            SceneOp::Unlock { target } => {
                take_lock(staged_locks, target, &store.by).map_err(tag)?;
            }
            other => {
                // Only locks and base-revision conflicts need intermediate changes.
                // The final diff below still drives the hook, log and undo.
                let step_before = (!staged_locks.is_empty() || present.base.is_some())
                    .then(|| after.clone());
                let mut rename_pair: Option<(&str, &str)> = None;
                let mut key_merge_conflicts: Option<(String, Vec<KeyConflict>)> = None;
                match other {
                    SceneOp::Set { path, value }
                        if is_object_keys_path(path) && present.base.is_some() =>
                    {
                        let base = present.base.as_ref().expect("base");
                        let base_path = origins.path(path);
                        let base_keys = get_path(&base.scene, &base_path)
                            .ok()
                            .flatten()
                            .and_then(|v| v.as_array().cloned())
                            .unwrap_or_default();
                        let current_keys = get_path(after, path)
                            .ok()
                            .flatten()
                            .and_then(|v| v.as_array().cloned())
                            .unwrap_or_default();
                        let ours_keys = value.as_array().cloned().unwrap_or_default();
                        let km = merge_key_arrays(&base_keys, &current_keys, &ours_keys, true);
                        if km.merged.is_empty() && value.is_null() {
                            unset_path(after, path).map_err(tag)?;
                        } else {
                            set_path(after, path, Value::Array(km.merged))
                                .map_err(tag)?;
                        }
                        key_merge_conflicts = Some((path.clone(), km.conflicts));
                    }
                    SceneOp::Set { .. }
                    | SceneOp::Unset { .. }
                    | SceneOp::Move { .. }
                    | SceneOp::Scale { .. } => {
                        transform_in_scene(after, other).map_err(tag)?;
                    }
                    SceneOp::Add { collection, item } => {
                        let _ = add_item(after, collection, item.clone())
                            .map_err(|e| {
                                let name = item["name"].as_str().unwrap_or_default();
                                tag(present.explain_duplicate(e, name, Some(item)))
                            })?;
                    }
                    SceneOp::Rm { name } => {
                        remove_item(after, name).map_err(tag)?;
                    }
                    SceneOp::Copy {
                        source,
                        new_name,
                        overrides,
                    } => {
                        copy_in_scene(after, source, new_name, overrides).map_err(
                            |e| tag(present.explain_duplicate(e, new_name, None)),
                        )?;
                    }
                    SceneOp::Swap { a, b } => {
                        swap_in_scene(after, a, b).map_err(tag)?;
                    }
                    SceneOp::Rename {
                        old_name,
                        new_name,
                        confirm_shaders,
                    } => {
                        if old_name != new_name && !confirm_shaders {
                            let shader_files =
                                scan_shader_references(&store.path, after, old_name)
                                    .map_err(tag)?;
                            if !shader_files.is_empty() {
                                let files_json: Vec<Value> = shader_files
                                    .iter()
                                    .map(|r| {
                                        serde_json::to_value(r).unwrap_or(Value::Null)
                                    })
                                    .collect();
                                let ident = shader_files[0].identifier.clone();
                                return Err(tag(StoreError::shader_uses_name(
                                    old_name,
                                    new_name,
                                    &ident,
                                    &files_json,
                                )));
                            }
                        }
                        let _ = rename_in_scene(after, old_name, new_name).map_err(
                            |e| tag(present.explain_duplicate(e, new_name, None)),
                        )?;
                        rename_pair = Some((old_name.as_str(), new_name.as_str()));
                    }
                    SceneOp::Lock { .. } | SceneOp::Unlock { .. } | SceneOp::Hold { .. } => {
                        unreachable!()
                    }
                }

                let step_changed = step_before
                    .as_ref()
                    .map_or_else(Vec::new, |before| diff_scenes(before, after));
                if let Some(step_before) = &step_before
                    && !step_changed.is_empty()
                {
                    check_locks(
                        staged_locks,
                        step_before,
                        after,
                        &step_changed,
                        &[],
                        rename_pair,
                        false,
                        &store.by,
                    )
                    .map_err(tag)?;
                }
                // A rename takes the present state along, so it meets no field.
                if let Some(base) = &present.base
                    && rename_pair.is_none()
                {
                    if let Some((keys_path, km_conflicts)) = key_merge_conflicts {
                        key_merged_paths.insert(keys_path.clone());
                        let base_path = origins.path(&keys_path);
                        let (their_name, their_rev) = base.latest_writer_for(&base_path);
                        for kc in km_conflicts {
                            let field = kc.field_path(&keys_path);
                            if store.later_wins {
                                if their_name != store.by {
                                    superseded.retain(|s| s.field != field);
                                    superseded.push(Superseded {
                                        field,
                                        previous_by: their_name.clone(),
                                        previous_rev: their_rev,
                                        previous_value: kc.their_value.unwrap_or(Value::Null),
                                        new_value: kc.our_value.unwrap_or(Value::Null),
                                    });
                                }
                            } else {
                                *conflict_line = conflict_line.or(line_opt);
                                conflicts.retain(|c| c.field != field);
                                conflicts.push(FieldConflict {
                                    field,
                                    base_value: kc.base_value.unwrap_or(Value::Null),
                                    their_value: kc.their_value.unwrap_or(Value::Null),
                                    their_name: their_name.clone(),
                                    their_rev,
                                    your_value: kc.our_value.unwrap_or(Value::Null),
                                });
                            }
                        }
                    } else if store.later_wins {
                        for sup in base.superseded_against(&step_changed, origins, &store.by)
                        {
                            superseded.retain(|s| s.field != sup.field);
                            superseded.push(sup);
                        }
                    } else {
                        for new in base.conflicts(&step_changed, origins) {
                            *conflict_line = conflict_line.or(line_opt);
                            conflicts.retain(|c| c.field != new.field);
                            conflicts.push(new);
                        }
                    }
                }
                if let Some((old_n, new_n)) = rename_pair
                    && old_n != new_n
                {
                    origins.rename(old_n, new_n);
                    renamed.push(Renamed {
                        from: old_n.to_string(),
                        to: new_n.to_string(),
                    });
                    let _ = rename_locks(staged_locks, old_n, new_n);
                    for (variant, dirty) in staged_variants {
                        if rename_in_variant(variant, old_n, new_n) {
                            *dirty = true;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn finish(
        self,
        op_name: &str,
        options: &MutateOptions,
        hook: &dyn SceneHook,
        observer: Option<&dyn AtomicWriteObserver>,
    ) -> Result<MutationResult, StoreError> {
        self.check_conflicts()?;
        let Self {
            store, present, after, initial_locks, staged_locks, staged_variants, renamed,
            mut superseded, kept_removed, key_merged_paths, ..
        } = self;
        let (current_rev, before) = (present.rev, &present.scene);
        let scene_changed = diff_scenes(before, &after);
        let lock_changed = diff_locks(&initial_locks, &staged_locks);
        let any_variant_dirty = staged_variants.iter().any(|(_, d)| *d);

        if scene_changed.is_empty()
            && lock_changed.is_empty()
            && !any_variant_dirty
            && kept_removed.is_empty()
        {
            return Ok(MutationResult {
                dry_run: options.dry_run,
                noop: true,
                rev: current_rev,
                previous_rev: current_rev,
                changed: Vec::new(),
                moved: Vec::new(),
                check: CheckSummary::ok(),
                broken_kept: None,
                superseded: Vec::new(),
                kept_removed: Vec::new(),
            });
        }

        if !scene_changed.is_empty() {
            store.collect_history_superseded(
                &scene_changed,
                &key_merged_paths,
                &mut superseded,
            )?;
        }

        let outcome = if !scene_changed.is_empty() {
            let out = hook.inspect(before, &after, &scene_changed);
            if out.check.failed > 0 {
                return Err(check_failed_error(&out.check));
            }
            check_locks(
                &staged_locks,
                before,
                &after,
                &[],
                &out.moved,
                None,
                false,
                &store.by,
            )?;
            out
        } else {
            HookOutcome::default()
        };

        let mut all_changed = scene_changed.clone();
        all_changed.extend(lock_changed.clone());

        if options.dry_run {
            return Ok(MutationResult {
                dry_run: true,
                noop: false,
                rev: current_rev,
                previous_rev: current_rev,
                changed: all_changed,
                moved: outcome.moved,
                check: outcome.check,
                broken_kept: None,
                superseded,
                kept_removed,
            });
        }

        let new_locks = (staged_locks != initial_locks).then_some(staged_locks);
        let next_rev = if !scene_changed.is_empty() || !kept_removed.is_empty() {
            let summary = if scene_changed.is_empty() && !kept_removed.is_empty() {
                let names: Vec<&str> = kept_removed.iter().map(|k| k.name.as_str()).collect();
                format!("kept edits for removed {}", names.join(", "))
            } else {
                String::new()
            };
            store.commit(
                &present,
                &after,
                Draft {
                    op: op_name,
                    summary,
                    changed: &scene_changed,
                    renamed,
                    superseded: superseded.clone(),
                    kept_removed: kept_removed.clone(),
                    locks: new_locks,
                    variants: staged_variants
                        .into_iter()
                        .filter_map(|(variant, dirty)| dirty.then_some(variant))
                        .collect(),
                    ..Draft::default()
                },
                observer,
            )?
        } else {
            // Only locks: a variant follows a rename, and a rename changes the scene.
            if let Some(locks) = new_locks {
                store.write_locks_unlocked(&locks)?;
            }
            current_rev
        };

        Ok(MutationResult {
            dry_run: false,
            noop: false,
            rev: next_rev,
            previous_rev: current_rev,
            changed: all_changed,
            moved: outcome.moved,
            check: outcome.check,
            broken_kept: None,
            superseded,
            kept_removed,
        })
    }
}

/// What a commit writes besides the scene.
#[derive(Default)]
struct Draft<'a> {
    op: &'a str,
    /// Written from `changed` if it is empty.
    summary: String,
    changed: &'a [FieldChange],
    renamed: Vec<Renamed>,
    undone_to: Option<u64>,
    undone_rev: Option<u64>,
    superseded: Vec<Superseded>,
    kept_removed: Vec<KeptRemoved>,
    /// The locks after the change, if they are different.
    locks: Option<Vec<SceneLock>>,
    /// The variants that follow the change.
    variants: Vec<Variant>,
}

/// `pending.json`: everything that remains to be done once the scene has its new content.
#[derive(Serialize, Deserialize)]
struct Pending {
    #[serde(flatten)]
    entry: LogEntry,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    locks: Option<Vec<SceneLock>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    variants: Vec<Variant>,
}

fn transform_in_scene(scene: &mut Value, operation: &SceneOp) -> Result<(), StoreError> {
    match operation {
        SceneOp::Set { path, value } => set_path(scene, path, value.clone()),
        SceneOp::Unset { path } => unset_path(scene, path).map(|_| ()),
        SceneOp::Move { name, by } => move_in_scene(scene, name, *by),
        SceneOp::Scale { name, factor, axis } => crate::scale::scale_in_scene(scene, name, *factor, *axis),
        SceneOp::Copy {
            source,
            new_name,
            overrides,
        } => copy_in_scene(scene, source, new_name, overrides),
        SceneOp::Rm { name } => remove_item(scene, name),
        _ => Err(StoreError::invalid_value("edit", "This operation is not an interactive scene edit",
            "Use move, scale, copy, rm, or set.")),
    }
}

impl SceneStore {
    /// Bind a handle to `path` without touching disk.
    pub fn open(path: impl Into<PathBuf>) -> Self {
        let path = path.into();
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("scene");
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        let history_dir = parent.join(format!(".{stem}.history"));
        Self {
            path,
            history_dir,
            lock_timeout: DEFAULT_LOCK_TIMEOUT,
            by: UNNAMED.to_string(),
            base_rev: None,
            later_wins: false,
        }
    }

    /// The same store in the hands of this writer. The name stands in the log at every change
    /// and decides who may touch what is held. Without it the log says [`UNNAMED`].
    pub fn by(&self, name: &str) -> Self {
        Self {
            by: name.trim().to_string(),
            ..self.clone()
        }
    }

    /// The same store for changes that were thought out on revision `rev`: they go on top of what
    /// the others have done since, and are refused with `scene.conflict` where both touch the
    /// same field (unless [`SceneStore::later_wins`] is set). [`MutateOptions::expect_rev`] is
    /// always the strict form.
    pub fn based_on(&self, rev: u64) -> Self {
        Self {
            base_rev: Some(rev),
            ..self.clone()
        }
    }

    /// Enable later-wins merge semantics on top of `base_rev`:
    /// - Different values: both stay, always.
    /// - Same value: later wins, and the overwritten value is recorded in `superseded` (one undo
    ///   away and reported to its earlier author).
    /// - Delete against move: the delete wins, and the move is kept with it (`kept_removed`) so
    ///   undoing the delete restores the entity at its new place.
    /// - `expect_rev`, `lock`, and `hold` keep their hard refusals.
    pub fn later_wins(&self) -> Self {
        Self {
            later_wins: true,
            ..self.clone()
        }
    }

    /// Configure the upper bound for waiting on another writer's OS file lock
    /// before failing with `scene.busy`.
    pub fn with_lock_timeout(mut self, timeout: Duration) -> Self {
        self.lock_timeout = timeout;
        self
    }

    /// Configured lock wait timeout.
    pub fn lock_timeout(&self) -> Duration {
        self.lock_timeout
    }

    /// Path to the OS lock file guarding reads, recovery, and commits for this scene.
    pub fn lock_path(&self) -> PathBuf {
        self.history_dir.join("lock")
    }

    /// Path to the canonical scene JSON file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Path to the history directory (snapshots, `log.jsonl`, `variants/`).
    pub fn history_dir(&self) -> &Path {
        &self.history_dir
    }

    /// Create a new scene file at `path` (revision 1), running `hook` before writing.
    /// Refuses with `scene.exists` if there is a scene or a history already.
    pub fn create(
        path: impl Into<PathBuf>,
        initial_scene: Value,
        hook: &dyn SceneHook,
    ) -> Result<Self, StoreError> {
        Self::create_with_options(path, initial_scene, &CreateOptions::default(), hook)
    }

    /// Create a new scene file with optional top-level key checks and a pre-write hook.
    pub fn create_with_options(
        path: impl Into<PathBuf>,
        initial_scene: Value,
        options: &CreateOptions,
        hook: &dyn SceneHook,
    ) -> Result<Self, StoreError> {
        let store = Self::open(path);
        store.create_here(initial_scene, options, hook)?;
        Ok(store)
    }

    /// The same at the path of this store, in the name of its writer. Gives the first revision.
    pub fn create_here(
        &self,
        initial_scene: Value,
        options: &CreateOptions,
        hook: &dyn SceneHook,
    ) -> Result<u64, StoreError> {
        self.check_name()?;
        let Some(root) = initial_scene.as_object() else {
            return Err(StoreError::new(
                "scene.invalid_json",
                "scene root must be a JSON object",
                "provide a JSON object as the scene document",
                ExitCode::Usage,
            ));
        };

        if let Some(allowed) = &options.allowed_top_keys {
            for key in root.keys() {
                if !allowed.iter().any(|a| a == key) {
                    return Err(StoreError::unknown_key(key, allowed));
                }
            }
        }

        validate_scene_names(&initial_scene)?;

        let empty = Value::Object(Map::new());
        let changed = diff_scenes(&empty, &initial_scene);
        let outcome = hook.inspect(&empty, &initial_scene, &changed);
        if outcome.check.failed > 0 {
            return Err(check_failed_error(&outcome.check));
        }

        let free = || {
            if self.path.exists() || self.log_path().exists() {
                return Err(StoreError::exists(&self.path, &self.history_dir));
            }
            Ok(())
        };
        // Before the lock, so that nothing is put beside a film that is refused.
        free()?;
        let _guard = lock_exclusive(&self.lock_path(), &self.path, self.lock_timeout)?;
        self.reconcile_pending_unlocked()?;
        free()?;

        let nothing = Present {
            rev: 0,
            scene: empty,
            digest: None,
            outside: None,
            base: None,
        };
        let draft = Draft {
            op: "new",
            summary: "created scene".to_string(),
            changed: &changed,
            ..Draft::default()
        };
        self.commit(&nothing, &initial_scene, draft, None)
    }

    /// Current revision number and scene document.
    pub fn load(&self) -> Result<(u64, Value), StoreError> {
        self.with_read_lock(|| self.load_unlocked())
    }

    /// Current revision number.
    pub fn rev(&self) -> Result<u64, StoreError> {
        self.with_read_lock(|| self.rev_unlocked())
    }

    /// Load the exact scene snapshot at `rev`.
    pub fn at(&self, rev: u64) -> Result<Value, StoreError> {
        self.with_read_lock(|| self.at_unlocked(rev))
    }

    /// Return the full revision log in chronological order, as it stands in the file.
    pub fn log(&self) -> Result<Vec<LogEntry>, StoreError> {
        self.with_read_lock(|| {
            if !self.path.exists() {
                return Err(StoreError::not_found(&self.path));
            }
            tail(&self.log_path(), |_| false)
        })
    }

    /// Everything that has happened since revision `rev`, oldest first, each revision with its
    /// name, its fields and their old and new values. A reader that asks again with the `rev` of
    /// the answer misses nothing and gets nothing twice.
    pub fn changes_since(&self, rev: u64) -> Result<ChangesSince, StoreError> {
        self.with_read_lock(|| {
            let present = self.rev_unlocked()?;
            if rev > present {
                return Err(self.no_revision(rev)?);
            }
            Ok(ChangesSince {
                since: rev,
                rev: present,
                revisions: self.since_unlocked(rev)?,
            })
        })
    }

    /// Diff two revisions, returning both structured changes and human-readable words.
    pub fn diff(&self, rev_a: u64, rev_b: u64) -> Result<DiffResult, StoreError> {
        self.with_read_lock(|| {
            let a = self.at_unlocked(rev_a)?;
            let b = self.at_unlocked(rev_b)?;
            let changed = diff_scenes(&a, &b);
            let words = if changed.is_empty() {
                vec![format!("no changes between rev {rev_a} and rev {rev_b}")]
            } else {
                changed.iter().map(FieldChange::in_words).collect()
            };
            Ok(DiffResult {
                from_rev: rev_a,
                to_rev: rev_b,
                changed,
                words,
            })
        })
    }

    /// Set one or more `<name>.<key>` values in a single revision.
    pub fn set(
        &self,
        pairs: &[(&str, Value)],
        options: &MutateOptions,
        hook: &dyn SceneHook,
    ) -> Result<MutationResult, StoreError> {
        let ops: Vec<SceneOp> = pairs
            .iter()
            .map(|(p, v)| SceneOp::Set {
                path: (*p).to_string(),
                value: v.clone(),
            })
            .collect();
        self.apply_observed(&ops, "set", options, hook, None)
    }

    /// Add a named object to `"objects"` in one revision.
    pub fn add(
        &self,
        item: Value,
        options: &MutateOptions,
        hook: &dyn SceneHook,
    ) -> Result<MutationResult, StoreError> {
        self.add_to("objects", item, options, hook)
    }

    /// Add a named object to `collection` (`"objects"`, `"groups"`, or `"shots"`) in one revision.
    pub fn add_to(
        &self,
        collection: &str,
        item: Value,
        options: &MutateOptions,
        hook: &dyn SceneHook,
    ) -> Result<MutationResult, StoreError> {
        let ops = [SceneOp::Add {
            collection: collection.to_string(),
            item,
        }];
        self.apply_observed(&ops, "add", options, hook, None)
    }

    /// Remove a named object, group, or shot (refuses with `scene.in_use` if referenced).
    pub fn rm(
        &self,
        name: &str,
        options: &MutateOptions,
        hook: &dyn SceneHook,
    ) -> Result<MutationResult, StoreError> {
        let ops = [SceneOp::Rm {
            name: name.to_string(),
        }];
        self.apply_observed(&ops, "rm", options, hook, None)
    }

    /// Copy an object, group (with all members inside), or shot with optional placement overrides.
    pub fn copy(
        &self,
        source: &str,
        new_name: &str,
        place_overrides: &[(&str, Value)],
        options: &MutateOptions,
        hook: &dyn SceneHook,
    ) -> Result<MutationResult, StoreError> {
        let overrides = place_overrides
            .iter()
            .map(|(k, v)| ((*k).to_string(), v.clone()))
            .collect();
        let ops = [SceneOp::Copy {
            source: source.to_string(),
            new_name: new_name.to_string(),
            overrides,
        }];
        self.apply_observed(&ops, "copy", options, hook, None)
    }

    /// Move an object (or group) by `[dx, dy, dz]` metres, preserving every relation.
    ///
    /// Changes `at`, `gap`, or `lift` with the appropriate sign; refuses with `place.held`
    /// (naming the holding key and way out) if any moved axis has no number to change.
    pub fn move_by(
        &self,
        name: &str,
        by: [f64; 3],
        options: &MutateOptions,
        hook: &dyn SceneHook,
    ) -> Result<MutationResult, StoreError> {
        let ops = [SceneOp::Move {
            name: name.to_string(),
            by,
        }];
        self.apply_observed(&ops, "move", options, hook, None)
    }

    /// Swap two objects' places and exchange their names in all other placement relations.
    pub fn swap(
        &self,
        a: &str,
        b: &str,
        options: &MutateOptions,
        hook: &dyn SceneHook,
    ) -> Result<MutationResult, StoreError> {
        let ops = [SceneOp::Swap {
            a: a.to_string(),
            b: b.to_string(),
        }];
        self.apply_observed(&ops, "swap", options, hook, None)
    }

    /// Multiply written sizes of an object or group once by `factor`.
    pub fn scale(
        &self,
        name: &str,
        factor: f64,
        options: &MutateOptions,
        hook: &dyn SceneHook,
    ) -> Result<MutationResult, StoreError> {
        let ops = [SceneOp::Scale {
            name: name.to_string(),
            factor,
            axis: None,
        }];
        self.apply_observed(&ops, "scale", options, hook, None)
    }

    /// Rename an object, group, or shot along with every reference in the scene, variants, and locks.
    ///
    /// Writes down the old object seed when missing so randomness does not shift.
    /// Scans film shader files for `OBJECT_<UPPER_NAME>` and refuses without `options.confirm_shaders`.
    pub fn rename(
        &self,
        old_name: &str,
        new_name: &str,
        options: &RenameOptions,
        hook: &dyn SceneHook,
    ) -> Result<RenameResult, StoreError> {
        let work = || {
            let present = self.begin(&options.mutate)?;
            let (current_rev, before) = (present.rev, &present.scene);
            if let Some(base) = &present.base {
                base.still_there(old_name)?;
            }

            let mut after = before.clone();
            let shader_files = scan_shader_references(&self.path, before, old_name)?;
            if old_name != new_name && !shader_files.is_empty() && !options.confirm_shaders {
                let files_json: Vec<Value> = shader_files
                    .iter()
                    .map(|r| serde_json::to_value(r).unwrap_or(Value::Null))
                    .collect();
                let ident = shader_files[0].identifier.clone();
                return Err(StoreError::shader_uses_name(
                    old_name,
                    new_name,
                    &ident,
                    &files_json,
                ));
            }

            let kept = rename_in_scene(&mut after, old_name, new_name)
                .map_err(|e| present.explain_duplicate(e, new_name, None))?;
            let (written_seed, seed_lost) = match kept {
                KeptSeed::Nothing => (None, None),
                KeptSeed::Written(seed) => (Some(seed), None),
                KeptSeed::Lost(why) => (None, Some(why)),
            };
            let changed = diff_scenes(before, &after);
            if changed.is_empty() {
                return Ok(RenameResult {
                    mutation: MutationResult {
                        dry_run: options.mutate.dry_run,
                        noop: true,
                        rev: current_rev,
                        previous_rev: current_rev,
                        changed: Vec::new(),
                        moved: Vec::new(),
                        check: CheckSummary::ok(),
                        broken_kept: None,
                        superseded: Vec::new(),
                        kept_removed: Vec::new(),
                    },
                    written_seed: None,
                    seed_lost: None,
                    shader_files,
                    updated_variants: Vec::new(),
                    updated_locks: Vec::new(),
                });
            }

            let outcome = hook.inspect(before, &after, &changed);
            if outcome.check.failed > 0 {
                return Err(check_failed_error(&outcome.check));
            }

            let mut locks = self.read_locks_unlocked()?;
            check_locks(
                &locks,
                before,
                &after,
                &changed,
                &outcome.moved,
                Some((old_name, new_name)),
                false,
                &self.by,
            )?;

            let updated_locks = rename_locks(&mut locks, old_name, new_name);

            let variant_names = self.variant_list_unlocked()?;
            let mut modified_variants: Vec<Variant> = Vec::new();
            let mut updated_variants: Vec<String> = Vec::new();
            for vname in variant_names {
                let mut variant = self.variant_get_unlocked(&vname)?;
                if rename_in_variant(&mut variant, old_name, new_name) {
                    updated_variants.push(vname);
                    modified_variants.push(variant);
                }
            }

            if options.mutate.dry_run {
                return Ok(RenameResult {
                    mutation: MutationResult {
                        dry_run: true,
                        noop: false,
                        rev: current_rev,
                        previous_rev: current_rev,
                        changed,
                        moved: outcome.moved,
                        check: outcome.check,
                        broken_kept: None,
                        superseded: Vec::new(),
                        kept_removed: Vec::new(),
                    },
                    written_seed,
                    seed_lost,
                    shader_files,
                    updated_variants,
                    updated_locks,
                });
            }

            let next_rev = self.commit(
                &present,
                &after,
                Draft {
                    op: "rename",
                    summary: format!("renamed {old_name} to {new_name}"),
                    changed: &changed,
                    renamed: vec![Renamed {
                        from: old_name.to_string(),
                        to: new_name.to_string(),
                    }],
                    locks: (!updated_locks.is_empty()).then_some(locks),
                    variants: modified_variants,
                    ..Draft::default()
                },
                None,
            )?;

            Ok(RenameResult {
                mutation: MutationResult {
                    dry_run: false,
                    noop: false,
                    rev: next_rev,
                    previous_rev: current_rev,
                    changed,
                    moved: outcome.moved,
                    check: outcome.check,
                    broken_kept: None,
                    superseded: Vec::new(),
                    kept_removed: Vec::new(),
                },
                written_seed,
                seed_lost,
                shader_files,
                updated_variants,
                updated_locks,
            })
        };

        self.with_lock(options.mutate.dry_run, work)
    }

    /// Lock an object, group, shot, or single key (`<name>.<key>`) with a reason.
    ///
    /// A lock refuses direct changes, downstream moves reported by [`SceneHook`],
    /// and any `undo` that would modify the locked target, citing `why` in every refusal.
    pub fn lock(
        &self,
        target: &str,
        why: &str,
        options: &MutateOptions,
    ) -> Result<MutationResult, StoreError> {
        let ops = [SceneOp::Lock {
            target: target.to_string(),
            why: why.to_string(),
        }];
        self.apply_observed(&ops, "lock", options, &NoopHook, None)
    }

    /// Hold an object, group, shot, or single key (`<name>.<key>`) for the writer himself: others
    /// get `scene.held`, also through a relation, an `apply`, a variant or an undo, until it is
    /// released. To set a value and hold it at once, put both into one [`SceneStore::apply`].
    pub fn hold(
        &self,
        target: &str,
        why: &str,
        options: &MutateOptions,
    ) -> Result<MutationResult, StoreError> {
        let ops = [SceneOp::Hold {
            target: target.to_string(),
            why: why.to_string(),
        }];
        self.apply_observed(&ops, "hold", options, &NoopHook, None)
    }

    /// End a hold. Only the one it is held for can do that.
    pub fn release(
        &self,
        target: &str,
        options: &MutateOptions,
    ) -> Result<MutationResult, StoreError> {
        let ops = [SceneOp::Unlock {
            target: target.to_string(),
        }];
        self.apply_observed(&ops, "release", options, &NoopHook, None)
    }

    /// Remove a lock on an object, group, shot, or key. Idempotent if not locked.
    pub fn unlock(
        &self,
        target: &str,
        options: &MutateOptions,
    ) -> Result<MutationResult, StoreError> {
        let ops = [SceneOp::Unlock {
            target: target.to_string(),
        }];
        self.apply_observed(&ops, "unlock", options, &NoopHook, None)
    }

    /// Return all active locks in sorted target order.
    pub fn locks(&self) -> Result<Vec<SceneLock>, StoreError> {
        self.with_read_lock(|| {
            if !self.path.exists() {
                return Err(StoreError::not_found(&self.path));
            }
            self.read_locks_unlocked()
        })
    }

    /// Compute pose changes in memory using the same operations and held-place checks as apply.
    /// The caller checks the resulting scene against its film and keeps the desired revisions.
    pub fn preview_transforms(&self, before: &Value, ops: &[SceneOp]) -> Result<Value, StoreError> {
        let locks = self.read_locks_unlocked()?;
        let mut after = before.clone();
        for operation in ops {
            let previous = (!locks.is_empty()).then(|| after.clone());
            transform_in_scene(&mut after, operation)?;
            if let Some(previous) = previous {
                let changed = diff_scenes(&previous, &after);
                check_locks(&locks, &previous, &after, &changed, &[], None, false, &self.by)?;
            }
        }
        Ok(after)
    }

    /// Apply a command file (one command per line, in the words of the commands) as a single revision.
    ///
    /// All or nothing: a mistake on any line names that line and writes nothing.
    /// The pre-write check hook runs once at the end.
    pub fn apply_file(
        &self,
        file: &Path,
        options: &MutateOptions,
        hook: &dyn SceneHook,
    ) -> Result<MutationResult, StoreError> {
        let text = fs::read_to_string(file).map_err(|e| {
            StoreError::io(&format!("read apply file {}", file.display()), e)
        })?;
        self.apply_text(&text, options, hook)
    }

    /// Apply command text (one command per line) as a single revision.
    pub fn apply_text(
        &self,
        text: &str,
        options: &MutateOptions,
        hook: &dyn SceneHook,
    ) -> Result<MutationResult, StoreError> {
        let commands = parse_batch_text(text)?;
        let entries: Vec<(Option<usize>, &SceneOp)> =
            commands.iter().map(|c| (Some(c.line), &c.op)).collect();
        self.apply_entries_observed(&entries, "apply", options, hook, None)
    }

    /// Apply multiple operations atomically as a single revision.
    pub fn apply(
        &self,
        ops: &[SceneOp],
        options: &MutateOptions,
        hook: &dyn SceneHook,
    ) -> Result<MutationResult, StoreError> {
        self.apply_observed(ops, "apply", options, hook, None)
    }

    /// Apply operations as one revision, preserving the caller's source line on a refusal.
    pub fn apply_numbered(
        &self,
        entries: &[(usize, &SceneOp)],
        op_name: &str,
        options: &MutateOptions,
        hook: &dyn SceneHook,
    ) -> Result<MutationResult, StoreError> {
        let entries: Vec<_> = entries.iter().map(|&(line, op)| (Some(line), op)).collect();
        self.apply_entries_observed(&entries, op_name, options, hook, None)
    }

    /// Same as [`SceneStore::apply`], exposing an [`AtomicWriteObserver`] for crash tests.
    pub fn apply_observed(
        &self,
        ops: &[SceneOp],
        op_name: &str,
        options: &MutateOptions,
        hook: &dyn SceneHook,
        observer: Option<&dyn AtomicWriteObserver>,
    ) -> Result<MutationResult, StoreError> {
        let entries: Vec<(Option<usize>, &SceneOp)> = ops.iter().map(|op| (None, op)).collect();
        self.apply_entries_observed(&entries, op_name, options, hook, observer)
    }

    fn apply_entries_observed(
        &self,
        entries: &[(Option<usize>, &SceneOp)],
        op_name: &str,
        options: &MutateOptions,
        hook: &dyn SceneHook,
        observer: Option<&dyn AtomicWriteObserver>,
    ) -> Result<MutationResult, StoreError> {
        self.with_lock(options.dry_run, || {
            let present = self.begin(options)?;
            let mut batch = SceneBatch::new(self, present)?;
            for &(line, op) in entries {
                batch.stage(line, op)?;
            }
            batch.finish(op_name, options, hook, observer)
        })
    }

    /// Translate a batch against the scene formed by its previous lines and apply it once.
    /// The translator can defer checking a line until it needs the scene or until the batch ends.
    pub fn apply_translated<T, E>(
        &self,
        op_name: &str,
        options: &MutateOptions,
        hook: &dyn SceneHook,
        translate: impl FnOnce(&mut SceneBatch<'_>) -> Result<T, E>,
    ) -> Result<Result<(MutationResult, T), E>, StoreError> {
        self.with_lock(options.dry_run, || {
            let preview = MutateOptions { dry_run: true, expect_rev: None };
            let mut batch = SceneBatch::new(self, self.begin(&preview)?)?;
            let translated = match translate(&mut batch) {
                Ok(translated) => translated,
                Err(error) => return Ok(Err(error)),
            };
            // Apply and preview see the same outside revision. Only a real write records it.
            if let Some(error) = batch.syntax_error.take() {
                return Err(error);
            }
            let present = self.begin(options)?;
            if present.digest != batch.present.digest || present.rev != batch.present.rev {
                return Err(StoreError::rev_conflict(batch.present.rev, present.rev));
            }
            batch.present = present;
            if let Some(error) = batch.operation_error.take() {
                return Err(error);
            }
            batch.finish(op_name, options, hook, None).map(|result| Ok((result, translated)))
        })
    }

    /// Restore the exact content of `target_rev` (or `current_rev - 1` when `None`)
    /// as a **new** revision.
    ///
    /// Refuses with `scene.undo_others` if that would take back what somebody else has done since
    /// `target_rev`, also outside the store. It is refused and not only named in the answer,
    /// because after the answer the work is already off the scene, and nobody but the one who
    /// asked for the undo would read it. [`SceneStore::undo_including`] does it on purpose.
    ///
    /// If the scene file is no JSON, `None` brings back the last good revision, and what stood in
    /// the file is kept beside it: [`MutationResult::broken_kept`].
    pub fn undo(
        &self,
        target_rev: Option<u64>,
        options: &MutateOptions,
        hook: &dyn SceneHook,
    ) -> Result<MutationResult, StoreError> {
        self.undo_including(target_rev, &[], options, hook)
    }

    /// As [`SceneStore::undo`], and the changes of these other writers may go too.
    pub fn undo_including(
        &self,
        target_rev: Option<u64>,
        others: &[&str],
        options: &MutateOptions,
        hook: &dyn SceneHook,
    ) -> Result<MutationResult, StoreError> {
        let work = || {
            let broken = self.broken_scene()?;
            let mut kept = None;
            if let Some((bytes, last)) = &broken {
                self.check_name()?;
                if let Some(expected) = options.expect_rev.filter(|rev| *rev != last.rev) {
                    return Err(StoreError::rev_conflict(expected, last.rev));
                }
                if let Some(asked) = target_rev {
                    self.at_unlocked(asked)?;
                }
                let good = self.at_unlocked(last.rev)?;
                let file = self.broken_path(bytes);
                kept = Some(file.clone());
                if options.dry_run {
                    return Ok(MutationResult {
                        dry_run: true,
                        noop: false,
                        rev: last.rev,
                        previous_rev: last.rev,
                        changed: match target_rev {
                            Some(asked) => diff_scenes(&good, &self.at_unlocked(asked)?),
                            None => Vec::new(),
                        },
                        moved: Vec::new(),
                        check: CheckSummary::ok(),
                        broken_kept: kept,
                        superseded: Vec::new(),
                        kept_removed: Vec::new(),
                    });
                }
                atomic_write(&file, bytes)?;
                let snapshot = fs::read(self.snapshot_path(last.rev))
                    .map_err(|e| StoreError::io("read revision snapshot", e))?;
                let unchanged = || match fs::read(&self.path) {
                    Ok(now) if now == *bytes => Ok(()),
                    _ => Err(StoreError::changed_meanwhile(&self.path)),
                };
                atomic_write_if(&self.path, &snapshot, None, unchanged)?;
            }

            let present = self.begin(options)?;
            let target = match target_rev {
                Some(r) => r,
                None if broken.is_some() => present.rev,
                None if present.rev <= 1 => return Err(self.no_revision(0)?),
                None => present.rev - 1,
            };
            let restored = self.at_unlocked(target)?;

            let mut since = self.since_unlocked(target)?;
            since.extend(present.outside.clone());
            let net = diff_scenes(&present.scene, &restored);
            // Under a changed name fields cannot be told apart by their paths; then all count.
            let any_renamed = since.iter().any(|e| !e.renamed.is_empty());
            let mut lost = Vec::new();
            for entry in &since {
                if entry.by == self.by || others.contains(&entry.by.as_str()) {
                    continue;
                }
                for change in &entry.changed {
                    if any_renamed || net.iter().any(|n| path_overlaps(&n.what, &change.what)) {
                        lost.push((change.what.as_str(), entry.by.as_str(), entry.rev));
                    }
                }
            }
            if !net.is_empty() && !lost.is_empty() {
                return Err(StoreError::undo_others(target, &lost));
            }

            // The names go back as well.
            let renamed = since
                .iter()
                .flat_map(|e| &e.renamed)
                .rev()
                .map(|r| Renamed {
                    from: r.to.clone(),
                    to: r.from.clone(),
                })
                .collect();
            let draft = Draft {
                op: "undo",
                summary: format!("undo to rev {target}"),
                changed: &net,
                renamed,
                undone_to: Some(target),
                ..Draft::default()
            };
            let mut result = self.finalize_mutation(&present, &restored, draft, options, hook)?;
            result.noop &= kept.is_none();
            result.broken_kept = kept;
            Ok(result)
        };

        self.with_lock(options.dry_run, work)
    }

    /// Merge a whole scene document value-by-value against `self.base_rev` (or the current
    /// revision if `base_rev` was not set), applying ONLY keys that actually changed relative
    /// to that base. Untouched keys changed by other authors in the meantime are preserved.
    pub fn merge_document(
        &self,
        proposed: &Value,
        options: &MutateOptions,
        hook: &dyn SceneHook,
    ) -> Result<MutationResult, StoreError> {
        let work = || {
            let present = self.begin(options)?;
            let base_scene = match &present.base {
                Some(base) => base.scene.clone(),
                None => present.scene.clone(),
            };
            self.merge_against_unlocked(&present, &base_scene, proposed, options, hook)
        };
        self.with_lock(options.dry_run, work)
    }

    /// Merge a whole scene document value-by-value against an explicit `base_scene` snapshot,
    /// applying ONLY keys that actually changed relative to `base_scene` onto the newest scene.
    pub fn merge_from_base(
        &self,
        base_scene: &Value,
        proposed: &Value,
        options: &MutateOptions,
        hook: &dyn SceneHook,
    ) -> Result<MutationResult, StoreError> {
        let work = || {
            let present = self.begin(options)?;
            self.merge_against_unlocked(&present, base_scene, proposed, options, hook)
        };
        self.with_lock(options.dry_run, work)
    }

    fn merge_against_unlocked(
        &self,
        present: &Present,
        base_scene: &Value,
        proposed: &Value,
        options: &MutateOptions,
        hook: &dyn SceneHook,
    ) -> Result<MutationResult, StoreError> {
        if !proposed.is_object() {
            return Err(StoreError::new(
                "scene.invalid_json",
                "scene root must be a JSON object",
                "provide a JSON object as the scene document",
                ExitCode::Usage,
            ));
        }
        validate_scene_names(proposed)?;
        let raw_changes = diff_scenes(base_scene, proposed);
        if raw_changes.is_empty() {
            return Ok(MutationResult {
                dry_run: options.dry_run,
                noop: true,
                rev: present.rev,
                previous_rev: present.rev,
                changed: Vec::new(),
                moved: Vec::new(),
                check: CheckSummary::ok(),
                broken_kept: None,
                superseded: Vec::new(),
                kept_removed: Vec::new(),
            });
        }

        let before = &present.scene;
        let mut after = before.clone();
        let locks = self.read_locks_unlocked()?;
        let origins = Origins::default();
        let mut conflicts: Vec<FieldConflict> = Vec::new();
        let mut superseded: Vec<Superseded> = Vec::new();
        let mut kept_removed: Vec<KeptRemoved> = Vec::new();
        let mut key_merged_paths: std::collections::BTreeSet<String> =
            std::collections::BTreeSet::new();

        for mut change in raw_changes {
            let entity = change.what.split('.').next().unwrap_or(&change.what).to_string();
            let mut routed_to_removed: Option<(String, String, u64, Value)> = None;
            if let Some(base) = &present.base {
                match base.entity_status(&entity) {
                    EntityStatus::Present => {}
                    EntityStatus::Renamed { to, by, rev } => {
                        if self.later_wins {
                            change.what = rewrite_path_root(&change.what, &entity, &to);
                        } else {
                            return Err(StoreError::gone(&entity, Some(&to), &by, rev));
                        }
                    }
                    EntityStatus::Removed {
                        by,
                        rev,
                        collection,
                        snapshot,
                    } => {
                        if self.later_wins {
                            if change.op != ChangeOp::Removed {
                                routed_to_removed = Some((collection, by, rev, snapshot));
                            } else {
                                // Already deleted in present scene.
                                continue;
                            }
                        } else {
                            return Err(StoreError::gone(&entity, None, &by, rev));
                        }
                    }
                }
            }

            if let Some((collection, removed_by, removed_rev, initial_snap)) = routed_to_removed {
                let existing_snap = kept_removed
                    .iter()
                    .rev()
                    .find(|k| k.name == entity)
                    .map(|k| k.snapshot.clone())
                    .unwrap_or(initial_snap);
                let mut scratch = serde_json::json!({ &collection: [existing_snap] });
                let scratch_before = scratch.clone();
                apply_field_change(&mut scratch, &change, Some(&collection))?;
                let delta = diff_scenes(&scratch_before, &scratch);
                if !delta.is_empty()
                    && let Some(updated_snap) = scratch
                        .get(&collection)
                        .and_then(Value::as_array)
                        .and_then(|arr| arr.first())
                        .cloned()
                {
                    let fields: Vec<String> = delta.iter().map(|c| c.what.clone()).collect();
                    if let Some(slot) = kept_removed.iter_mut().find(|k| k.name == entity) {
                        slot.snapshot = updated_snap;
                        for f in fields {
                            if !slot.fields.contains(&f) {
                                slot.fields.push(f);
                            }
                        }
                    } else {
                        kept_removed.push(KeptRemoved {
                            name: entity,
                            collection,
                            removed_by,
                            removed_rev,
                            snapshot: updated_snap,
                            fields,
                        });
                    }
                }
                continue;
            }

            let step_before = after.clone();
            let mut key_merge_conflicts: Option<(String, Vec<KeyConflict>)> = None;
            if is_object_keys_path(&change.what) {
                let base_keys = change
                    .from
                    .as_ref()
                    .and_then(|v| v.as_array())
                    .cloned()
                    .unwrap_or_default();
                let current_keys = get_path(&after, &change.what)
                    .ok()
                    .flatten()
                    .and_then(|v| v.as_array().cloned())
                    .unwrap_or_default();
                let ours_keys = change
                    .to
                    .as_ref()
                    .and_then(|v| v.as_array())
                    .cloned()
                    .unwrap_or_default();
                let km = merge_key_arrays(&base_keys, &current_keys, &ours_keys, true);
                if km.merged.is_empty() && change.to.is_none() {
                    unset_path(&mut after, &change.what)?;
                } else {
                    set_path(&mut after, &change.what, Value::Array(km.merged))?;
                }
                key_merge_conflicts = Some((change.what.clone(), km.conflicts));
            } else {
                let hint = infer_collection(base_scene, &entity)
                    .or_else(|| infer_collection(proposed, &entity));
                apply_field_change(&mut after, &change, hint)?;
            }
            let step_changed = diff_scenes(&step_before, &after);
            if !step_changed.is_empty() {
                check_locks(
                    &locks,
                    &step_before,
                    &after,
                    &step_changed,
                    &[],
                    None,
                    false,
                    &self.by,
                )?;
                if let Some(base) = &present.base {
                    if let Some((keys_path, km_conflicts)) = key_merge_conflicts {
                        key_merged_paths.insert(keys_path.clone());
                        let base_path = origins.path(&keys_path);
                        let (their_name, their_rev) = base.latest_writer_for(&base_path);
                        for kc in km_conflicts {
                            let field = kc.field_path(&keys_path);
                            if self.later_wins {
                                if their_name != self.by {
                                    superseded.retain(|s| s.field != field);
                                    superseded.push(Superseded {
                                        field,
                                        previous_by: their_name.clone(),
                                        previous_rev: their_rev,
                                        previous_value: kc.their_value.unwrap_or(Value::Null),
                                        new_value: kc.our_value.unwrap_or(Value::Null),
                                    });
                                }
                            } else {
                                conflicts.retain(|c| c.field != field);
                                conflicts.push(FieldConflict {
                                    field,
                                    base_value: kc.base_value.unwrap_or(Value::Null),
                                    their_value: kc.their_value.unwrap_or(Value::Null),
                                    their_name: their_name.clone(),
                                    their_rev,
                                    your_value: kc.our_value.unwrap_or(Value::Null),
                                });
                            }
                        }
                    } else if self.later_wins {
                        for sup in base.superseded_against(&step_changed, &origins, &self.by) {
                            superseded.retain(|s| s.field != sup.field);
                            superseded.push(sup);
                        }
                    } else {
                        for new in base.conflicts(&step_changed, &origins) {
                            conflicts.retain(|c| c.field != new.field);
                            conflicts.push(new);
                        }
                    }
                }
            }
        }

        if !conflicts.is_empty() {
            return Err(StoreError::conflict(&conflicts));
        }

        let scene_changed = diff_scenes(before, &after);
        if scene_changed.is_empty() && kept_removed.is_empty() {
            return Ok(MutationResult {
                dry_run: options.dry_run,
                noop: true,
                rev: present.rev,
                previous_rev: present.rev,
                changed: Vec::new(),
                moved: Vec::new(),
                check: CheckSummary::ok(),
                broken_kept: None,
                superseded: Vec::new(),
                kept_removed: Vec::new(),
            });
        }

        if !scene_changed.is_empty() {
            self.collect_history_superseded(
                &scene_changed,
                &key_merged_paths,
                &mut superseded,
            )?;
        }

        let outcome = if !scene_changed.is_empty() {
            let out = hook.inspect(before, &after, &scene_changed);
            if out.check.failed > 0 {
                return Err(check_failed_error(&out.check));
            }
            check_locks(
                &locks,
                before,
                &after,
                &[],
                &out.moved,
                None,
                false,
                &self.by,
            )?;
            out
        } else {
            HookOutcome::default()
        };

        if options.dry_run {
            return Ok(MutationResult {
                dry_run: true,
                noop: false,
                rev: present.rev,
                previous_rev: present.rev,
                changed: scene_changed,
                moved: outcome.moved,
                check: outcome.check,
                broken_kept: None,
                superseded,
                kept_removed,
            });
        }

        let summary = if scene_changed.is_empty() && !kept_removed.is_empty() {
            let names: Vec<&str> = kept_removed.iter().map(|k| k.name.as_str()).collect();
            format!("kept edits for removed {}", names.join(", "))
        } else {
            String::new()
        };
        let next_rev = self.commit(
            present,
            &after,
            Draft {
                op: "merge",
                summary,
                changed: &scene_changed,
                superseded: superseded.clone(),
                kept_removed: kept_removed.clone(),
                ..Draft::default()
            },
            None,
        )?;

        Ok(MutationResult {
            dry_run: false,
            noop: false,
            rev: next_rev,
            previous_rev: present.rev,
            changed: scene_changed,
            moved: outcome.moved,
            check: outcome.check,
            broken_kept: None,
            superseded,
            kept_removed,
        })
    }

    /// Selectively undo ONLY this writer's latest non-undone revision, leaving every key
    /// edited by other authors completely untouched.
    ///
    /// If undoing a delete, any later moves/edits kept with that deleted entity (`kept_removed`)
    /// are folded back in so the entity returns at its updated place.
    pub fn undo_own(
        &self,
        options: &MutateOptions,
        hook: &dyn SceneHook,
    ) -> Result<MutationResult, StoreError> {
        let work = || {
            let present = self.begin(options)?;
            let all = self.since_unlocked(0)?;
            let mut already_undone: std::collections::BTreeSet<u64> =
                std::collections::BTreeSet::new();
            for entry in &all {
                if let Some(r) = entry.undone_rev {
                    already_undone.insert(r);
                }
            }
            let target = all
                .iter()
                .rev()
                .find(|entry| {
                    entry.by == self.by
                        && entry.undone_rev.is_none()
                        && entry.op != "new"
                        && entry.op != FOUND
                        && !already_undone.contains(&entry.rev)
                })
                .map(|entry| entry.rev);
            let Some(target_rev) = target else {
                return Ok(MutationResult {
                    dry_run: options.dry_run,
                    noop: true,
                    rev: present.rev,
                    previous_rev: present.rev,
                    changed: Vec::new(),
                    moved: Vec::new(),
                    check: CheckSummary::ok(),
                    broken_kept: None,
                    superseded: Vec::new(),
                    kept_removed: Vec::new(),
                });
            };
            self.undo_rev_unlocked(&present, target_rev, options, hook)
        };
        self.with_lock(options.dry_run, work)
    }

    /// Selectively undo a single revision `target_rev`, reverting ONLY the keys that still hold
    /// what `target_rev` wrote (so later changes by other authors on other keys â€” or even on a
    /// subset of keys â€” are never clobbered).
    ///
    /// When `target_rev` removed an entity, any later [`KeptRemoved`] moves/edits recorded
    /// against that deletion are restored along with the entity.
    pub fn undo_rev(
        &self,
        target_rev: u64,
        options: &MutateOptions,
        hook: &dyn SceneHook,
    ) -> Result<MutationResult, StoreError> {
        let work = || {
            let present = self.begin(options)?;
            if target_rev == 0 || target_rev > present.rev {
                return Err(self.no_revision(target_rev)?);
            }
            self.undo_rev_unlocked(&present, target_rev, options, hook)
        };
        self.with_lock(options.dry_run, work)
    }

    fn undo_rev_unlocked(
        &self,
        present: &Present,
        target_rev: u64,
        options: &MutateOptions,
        hook: &dyn SceneHook,
    ) -> Result<MutationResult, StoreError> {
        let all_from_target = self.since_unlocked(target_rev.saturating_sub(1))?;
        let Some(target_entry) = all_from_target.first().filter(|e| e.rev == target_rev) else {
            return Err(self.no_revision(target_rev)?);
        };
        let after_entries = &all_from_target[1..];
        let undone_after: std::collections::BTreeSet<u64> = after_entries
            .iter()
            .filter_map(|e| e.undone_rev)
            .collect();

        let before = &present.scene;
        let mut after = before.clone();
        let before_target_scene = if target_rev > 1 {
            self.at_unlocked(target_rev - 1).ok()
        } else {
            None
        };

        for change in target_entry.changed.iter().rev() {
            let resolved_what = resolve_renamed_path(&change.what, after_entries);
            let is_root = !resolved_what.contains('.');
            match change.op {
                ChangeOp::Changed => {
                    if let (Some(old_val), Some(new_val)) = (&change.from, &change.to)
                        && get_path(&after, &resolved_what).ok().flatten().as_ref() == Some(new_val)
                    {
                        set_path(&mut after, &resolved_what, old_val.clone())?;
                    }
                }
                ChangeOp::Added => {
                    if is_root {
                        if let Some(loc) = crate::path::locate_root(&after, &resolved_what)
                            && !matches!(loc, crate::path::TargetLocation::TopLevel { .. })
                        {
                            let _ = remove_item(&mut after, &resolved_what);
                        } else if let Some(root) = after.as_object_mut() {
                            root.remove(&resolved_what);
                        }
                    } else if let Some(new_val) = &change.to
                        && get_path(&after, &resolved_what).ok().flatten().as_ref() == Some(new_val)
                    {
                        let _ = unset_path(&mut after, &resolved_what)?;
                    }
                }
                ChangeOp::Removed => {
                    if let Some(old_val) = &change.from {
                        if is_root && old_val.is_object() {
                            // Check if any later move/edit was kept with this deleted entity!
                            let kept = after_entries
                                .iter()
                                .rev()
                                .filter(|e| !undone_after.contains(&e.rev))
                                .flat_map(|e| e.kept_removed.iter().rev())
                                .find(|k| k.name == change.what && k.removed_rev == target_rev);
                            let restored = kept.map_or_else(
                                || old_val.clone(),
                                |k| k.snapshot.clone(),
                            );
                            let coll = kept
                                .map(|k| k.collection.as_str())
                                .or_else(|| {
                                    before_target_scene
                                        .as_ref()
                                        .and_then(|s| infer_collection(s, &change.what))
                                })
                                .unwrap_or("objects");
                            if crate::path::locate_root(&after, &change.what).is_none() {
                                let _ = add_item(&mut after, coll, restored)?;
                            }
                        } else if get_path(&after, &resolved_what).ok().flatten().is_none() {
                            set_path(&mut after, &resolved_what, old_val.clone())?;
                        }
                    }
                }
            }
        }

        let scene_changed = diff_scenes(before, &after);
        let locks = self.read_locks_unlocked()?;
        if !scene_changed.is_empty() {
            check_locks(
                &locks,
                before,
                &after,
                &scene_changed,
                &[],
                None,
                true,
                &self.by,
            )?;
        }

        let outcome = if !scene_changed.is_empty() {
            let out = hook.inspect(before, &after, &scene_changed);
            if out.check.failed > 0 {
                return Err(check_failed_error(&out.check));
            }
            check_locks(
                &locks,
                before,
                &after,
                &[],
                &out.moved,
                None,
                true,
                &self.by,
            )?;
            out
        } else {
            HookOutcome::default()
        };

        // Even if all fields of target_rev had already been overwritten by others (so
        // scene_changed is empty), record undone_rev so a subsequent undo_own moves on to
        // this author's earlier step instead of getting stuck.
        let nothing_to_record = scene_changed.is_empty() && target_entry.kept_removed.is_empty() && target_entry.changed.is_empty();
        if nothing_to_record {
            return Ok(MutationResult {
                dry_run: options.dry_run,
                noop: true,
                rev: present.rev,
                previous_rev: present.rev,
                changed: Vec::new(),
                moved: Vec::new(),
                check: CheckSummary::ok(),
                broken_kept: None,
                superseded: Vec::new(),
                kept_removed: Vec::new(),
            });
        }

        if options.dry_run {
            return Ok(MutationResult {
                dry_run: true,
                noop: scene_changed.is_empty(),
                rev: present.rev,
                previous_rev: present.rev,
                changed: scene_changed,
                moved: outcome.moved,
                check: outcome.check,
                broken_kept: None,
                superseded: Vec::new(),
                kept_removed: Vec::new(),
            });
        }

        let next_rev = self.commit(
            present,
            &after,
            Draft {
                op: "undo_own",
                summary: format!("undo rev {target_rev}"),
                changed: &scene_changed,
                undone_rev: Some(target_rev),
                ..Draft::default()
            },
            None,
        )?;

        Ok(MutationResult {
            dry_run: false,
            noop: scene_changed.is_empty() && target_entry.kept_removed.is_empty(),
            rev: next_rev,
            previous_rev: present.rev,
            changed: scene_changed,
            moved: outcome.moved,
            check: outcome.check,
            broken_kept: None,
            superseded: Vec::new(),
            kept_removed: Vec::new(),
        })
    }

    /// Return every revision after `since_rev` where another author overwrote a value
    /// previously written by `author`.
    pub fn superseded_for(
        &self,
        author: &str,
        since_rev: u64,
    ) -> Result<Vec<SupersededNotice>, StoreError> {
        let changes = self.changes_since(since_rev)?;
        let mut out = Vec::new();
        for entry in changes.revisions {
            if entry.by == author {
                continue;
            }
            for sup in entry.superseded {
                if sup.previous_by == author {
                    out.push(SupersededNotice {
                        rev: entry.rev,
                        by: entry.by.clone(),
                        superseded: sup,
                    });
                }
            }
        }
        Ok(out)
    }

    /// Populate `superseded` for fields in `scene_changed` whose last writer in recent history
    /// (after rev 1) was a different author.
    fn collect_history_superseded(
        &self,
        scene_changed: &[FieldChange],
        already_key_merged: &std::collections::BTreeSet<String>,
        superseded: &mut Vec<Superseded>,
    ) -> Result<(), StoreError> {
        let recent = tail(&self.log_path(), |_| true)?;
        if !recent
            .iter()
            .any(|e| e.rev > 1 && e.op != "new" && e.op != FOUND && e.by != self.by)
        {
            return Ok(());
        }
        for ch in scene_changed {
            if already_key_merged.contains(&ch.what)
                || superseded.iter().any(|s| path_overlaps(&s.field, &ch.what))
            {
                continue;
            }
            let prev = recent.iter().rev().find(|e| {
                e.rev > 1
                    && e.op != "new"
                    && e.op != FOUND
                    && e.changed.iter().any(|c| path_overlaps(&c.what, &ch.what))
            });
            if let Some(prev) = prev
                && prev.by != self.by
            {
                if is_object_keys_path(&ch.what) {
                    if let Some(prev_ch) = prev.changed.iter().find(|c| c.what == ch.what) {
                        let prev_base = prev_ch
                            .from
                            .as_ref()
                            .and_then(|v| v.as_array())
                            .cloned()
                            .unwrap_or_default();
                        let prev_to = prev_ch
                            .to
                            .as_ref()
                            .and_then(|v| v.as_array())
                            .cloned()
                            .unwrap_or_default();
                        let our_to = ch
                            .to
                            .as_ref()
                            .and_then(|v| v.as_array())
                            .cloned()
                            .unwrap_or_default();
                        let km = merge_key_arrays(&prev_base, &prev_to, &our_to, true);
                        for kc in km.conflicts {
                            let field = kc.field_path(&ch.what);
                            if !superseded.iter().any(|s| s.field == field) {
                                superseded.push(Superseded {
                                    field,
                                    previous_by: prev.by.clone(),
                                    previous_rev: prev.rev,
                                    previous_value: kc.their_value.unwrap_or(Value::Null),
                                    new_value: kc.our_value.unwrap_or(Value::Null),
                                });
                            }
                        }
                    }
                    continue;
                }
                superseded.push(Superseded {
                    field: ch.what.clone(),
                    previous_by: prev.by.clone(),
                    previous_rev: prev.rev,
                    previous_value: ch.from.clone().unwrap_or(Value::Null),
                    new_value: ch.to.clone().unwrap_or(Value::Null),
                });
            }
        }
        Ok(())
    }

    /// What stands in the scene file if that is no JSON, with the last good revision.
    fn broken_scene(&self) -> Result<Option<(Vec<u8>, LogEntry)>, StoreError> {
        let bytes = self.read_scene_bytes()?;
        if read_json(&bytes).is_ok() {
            return Ok(None);
        }
        Ok(self.last_entry()?.map(|last| (bytes, last)))
    }

    /// Beside the scene file and named by its content, so that nothing is ever written over.
    fn broken_path(&self, bytes: &[u8]) -> PathBuf {
        let stem = self.path.file_stem().and_then(|s| s.to_str()).unwrap_or("scene");
        let digest = sha256_hex(bytes);
        self.path.with_file_name(format!("{stem}.broken-{}.txt", &digest[..8]))
    }

    /// The error for a scene file that is no JSON. Undo is a way out only if there is a history.
    fn not_json(&self, error: serde_json::Error) -> StoreError {
        let mut error = StoreError::invalid_json("scene file", error);
        if !matches!(self.last_entry(), Ok(Some(_))) {
            error.next = "correct this place in the file; it has no earlier revision".into();
        }
        error
    }

    // -----------------------------------------------------------------------
    // Variants
    // -----------------------------------------------------------------------

    /// Create a variant storing ONLY its differences from the current scene.
    pub fn variant_new(
        &self,
        name: &str,
        pairs: &[(&str, Value)],
    ) -> Result<Variant, StoreError> {
        validate_variant_name(name)?;
        self.with_write_lock(|| {
            let Present {
                rev: base_rev,
                scene,
                ..
            } = self.present(false)?;

            let mut candidate = scene.clone();
            let mut differs = Vec::new();
            for (path, to) in pairs {
                let from = get_path(&scene, path)?.unwrap_or(Value::Null);
                set_path(&mut candidate, path, to.clone())?;
                if from != *to {
                    // Keep latest value if same path appears twice in `pairs`.
                    if let Some(existing) =
                        differs.iter_mut().find(|d: &&mut VariantDiff| d.what == *path)
                    {
                        existing.to = to.clone();
                    } else {
                        differs.push(VariantDiff {
                            what: (*path).to_string(),
                            from,
                            to: to.clone(),
                        });
                    }
                }
            }

            let variant = Variant {
                name: name.to_string(),
                base_rev,
                differs,
            };

            let vpath = self.variant_path(name);
            if vpath.exists() {
                let existing = self.variant_get_unlocked(name)?;
                if existing.differs == variant.differs && existing.base_rev == variant.base_rev {
                    return Ok(existing);
                }
                return Err(StoreError::variant_exists(name));
            }

            let bytes = serde_json::to_vec_pretty(&variant)
                .map_err(|e| StoreError::invalid_json("serialize variant", e))?;
            atomic_write(&vpath, &bytes)?;
            Ok(variant)
        })
    }

    /// Read a variant definition (only its differences and `base_rev`).
    pub fn variant_get(&self, name: &str) -> Result<Variant, StoreError> {
        self.with_read_lock(|| self.variant_get_unlocked(name))
    }

    /// List all stored variant names in alphabetical order.
    pub fn variant_list(&self) -> Result<Vec<String>, StoreError> {
        self.with_read_lock(|| self.variant_list_unlocked())
    }

    /// Materialize a variant on top of the current scene in memory without writing.
    /// Fails with `variant.conflict` (with both values) if the scene changed in any key
    /// touched by the variant.
    pub fn variant_preview(&self, name: &str) -> Result<Value, StoreError> {
        self.with_read_lock(|| {
            let (_, scene) = self.load_unlocked()?;
            let variant = self.variant_get_unlocked(name)?;
            apply_variant_to_value(&scene, &variant)
        })
    }

    /// Commit a variant into the scene as a single revision.
    /// Fails with `variant.conflict` (including both values) if the scene changed in any
    /// key touched by the variant since `base_rev`.
    pub fn variant_keep(
        &self,
        name: &str,
        options: &MutateOptions,
        hook: &dyn SceneHook,
    ) -> Result<MutationResult, StoreError> {
        let work = || {
            let present = self.begin(options)?;
            let variant = self.variant_get_unlocked(name)?;
            let after = apply_variant_to_value(&present.scene, &variant)?;

            let changed = diff_scenes(&present.scene, &after);
            let draft = Draft {
                op: &format!("variant keep {name}"),
                changed: &changed,
                ..Draft::default()
            };
            let result = self.finalize_mutation(&present, &after, draft, options, hook)?;

            if !options.dry_run {
                let _ = fs::remove_file(self.variant_path(name));
            }

            Ok(result)
        };

        self.with_lock(options.dry_run, work)
    }

    /// Drop a variant without changing the scene.
    pub fn variant_rm(&self, name: &str) -> Result<(), StoreError> {
        self.with_write_lock(|| {
            let vpath = self.variant_path(name);
            if !vpath.exists() {
                return Err(StoreError::variant_not_found(
                    name,
                    &self.variant_list_unlocked()?,
                ));
            }
            fs::remove_file(&vpath).map_err(|e| StoreError::io("remove variant", e))
        })
    }

    // -----------------------------------------------------------------------
    // Internal lock coordination, unlocked reads, commit & crash recovery
    // -----------------------------------------------------------------------

    /// Execute a read-only operation under a shared OS lock. If a previous writer
    /// crashed leaving `pending.json`, or the scene file was changed outside the store,
    /// upgrades to an exclusive lock and records that before reading.
    ///
    /// A scene without history stays without one: reading puts nothing beside it.
    fn with_read_lock<T>(
        &self,
        f: impl FnOnce() -> Result<T, StoreError>,
    ) -> Result<T, StoreError> {
        let shared = lock_shared_if_exists(&self.lock_path(), &self.path, self.lock_timeout)?;
        if self.pending_path().exists() || self.new_from_outside()?.is_some() {
            drop(shared);
            return self.with_write_lock(|| {
                if let Some((bytes, entry)) = self.new_from_outside()? {
                    self.record_outside(&bytes, entry)?;
                }
                f()
            });
        }
        let result = f();
        drop(shared);
        result
    }

    /// Execute a mutating operation (recovery + read + check + commit) as one unit
    /// under an exclusive OS lock belonging to the scene file.
    fn with_write_lock<T>(
        &self,
        f: impl FnOnce() -> Result<T, StoreError>,
    ) -> Result<T, StoreError> {
        let _exclusive = lock_exclusive(&self.lock_path(), &self.path, self.lock_timeout)?;
        self.reconcile_pending_unlocked()?;
        f()
    }

    /// The lock for a change. A dry run only reads, and does not even record what it finds
    /// changed from outside; only an interrupted commit is finished first.
    fn with_lock<T>(
        &self,
        dry_run: bool,
        f: impl FnOnce() -> Result<T, StoreError>,
    ) -> Result<T, StoreError> {
        if dry_run {
            let shared = lock_shared_if_exists(&self.lock_path(), &self.path, self.lock_timeout)?;
            if !self.pending_path().exists() {
                return f();
            }
            drop(shared);
        }
        self.with_write_lock(f)
    }

    /// The present revision and scene. What was changed outside the store is recorded first,
    /// unless this is a dry run; then it is only counted.
    fn present(&self, dry_run: bool) -> Result<Present, StoreError> {
        let bytes = self.read_scene_bytes()?;
        let scene = read_json(&bytes)
            .map_err(|e| self.not_json(e))?;
        let digest = sha256_hex(&bytes);
        let last = self.last_entry()?;
        let mut present = Present {
            rev: last.as_ref().map_or(0, |e| e.rev),
            digest: None,
            outside: None,
            base: None,
            scene,
        };
        if let Some(entry) = self.outside_entry(last.as_ref(), &present.scene, &digest)? {
            present.rev = entry.rev;
            if dry_run {
                present.outside = Some(entry);
            } else {
                self.record_outside(&bytes, entry)?;
            }
        }
        present.digest = Some(digest);
        Ok(present)
    }

    fn check_name(&self) -> Result<(), StoreError> {
        if self.by.is_empty() || self.by == OUTSIDE || self.by.chars().any(char::is_control) {
            return Err(StoreError::invalid_value(
                "by",
                &format!("'{}' cannot be the name of a writer", self.by.escape_debug()),
                "give a short name, for example: --by anna",
            ));
        }
        Ok(())
    }

    /// The start of every change: who, on which revision, and what has happened since.
    fn begin(&self, options: &MutateOptions) -> Result<Present, StoreError> {
        self.check_name()?;
        let mut present = self.present(options.dry_run)?;

        // A scene without history is read as revision 0 and becomes revision 1 unchanged.
        let was_found = || -> Result<bool, StoreError> {
            let log = tail(&self.log_path(), |_| false)?;
            let first = log.first().or(present.outside.as_ref());
            Ok(first.is_some_and(|e| e.op == FOUND))
        };
        let seen = |rev: u64| -> Result<u64, StoreError> {
            Ok(if rev == 0 && was_found()? { 1 } else { rev })
        };

        if let Some(expected) = options.expect_rev
            && seen(expected)? != present.rev
        {
            return Err(StoreError::rev_conflict(expected, present.rev));
        }
        if let Some(asked) = self.base_rev {
            let rev = seen(asked)?;
            if rev > present.rev {
                return Err(self.no_revision(asked)?);
            }
            if rev < present.rev {
                let scene = self.at_unlocked(rev)?;
                let mut since = self.since_unlocked(rev)?;
                since.extend(present.outside.clone());
                present.base = Some(Base::new(scene, since, &present.scene));
            }
        }
        Ok(present)
    }

    /// The revision that a change outside the store has to become, if there is one. For a scene
    /// without history that is the scene itself.
    fn outside_entry(
        &self,
        last: Option<&LogEntry>,
        scene: &Value,
        digest: &str,
    ) -> Result<Option<LogEntry>, StoreError> {
        let (rev, op, before) = match last {
            Some(last) if last.sha256 == digest => return Ok(None),
            Some(last) => (last.rev + 1, OUTSIDE, self.at_unlocked(last.rev)?),
            None => (1, FOUND, Value::Object(Map::new())),
        };
        let changed = diff_scenes(&before, scene);
        if changed.is_empty() && last.is_some() {
            // Other line ends or spaces, the same scene.
            return Ok(None);
        }
        Ok(Some(LogEntry {
            rev,
            timestamp_utc: now_utc_iso8601(),
            timestamp_ms: Some(now_utc_ms()),
            by: OUTSIDE.to_string(),
            base_rev: None,
            op: op.to_string(),
            summary: match last {
                Some(_) => format!("changed outside the store: {}", in_short(&changed)),
                None => "the scene as it was found".to_string(),
            },
            sha256: digest.to_string(),
            changed,
            changed_in_snapshots: false,
            renamed: Vec::new(),
            undone_to: None,
            undone_rev: None,
            superseded: Vec::new(),
            kept_removed: Vec::new(),
        }))
    }

    /// For readers: a change outside the store, with the bytes of the file. A scene without
    /// history gives none, and neither does a file that is no JSON, half written for example.
    fn new_from_outside(&self) -> Result<Option<(Vec<u8>, LogEntry)>, StoreError> {
        let Some(last) = self.last_entry()? else {
            return Ok(None);
        };
        if !self.path.exists() {
            return Ok(None);
        }
        let bytes = self.read_scene_bytes()?;
        let digest = sha256_hex(&bytes);
        if digest == last.sha256 {
            return Ok(None);
        }
        let Ok(scene) = read_json(&bytes) else {
            return Ok(None);
        };
        let entry = self.outside_entry(Some(&last), &scene, &digest)?;
        Ok(entry.map(|entry| (bytes, entry)))
    }

    /// Writes a change made outside down, with the very bytes of the file.
    fn record_outside(&self, bytes: &[u8], mut entry: LogEntry) -> Result<(), StoreError> {
        entry.shorten()?;
        atomic_write(&self.snapshot_path(entry.rev), bytes)?;
        append(&self.log_path(), &entry)
    }

    fn load_unlocked(&self) -> Result<(u64, Value), StoreError> {
        let bytes = self.read_scene_bytes()?;
        let scene = read_json(&bytes)
            .map_err(|e| self.not_json(e))?;
        match self.last_entry()? {
            None => Ok((0, scene)),
            Some(last) if last.sha256 == sha256_hex(&bytes) => Ok((last.rev, scene)),
            // The file has changed this very moment: the number and the scene belong together.
            Some(last) => Ok((last.rev, self.at_unlocked(last.rev)?)),
        }
    }

    fn rev_unlocked(&self) -> Result<u64, StoreError> {
        if !self.path.exists() {
            return Err(StoreError::not_found(&self.path));
        }
        Ok(self.last_entry()?.map_or(0, |e| e.rev))
    }

    fn last_entry(&self) -> Result<Option<LogEntry>, StoreError> {
        Ok(tail(&self.log_path(), |entries| !entries.is_empty())?.pop())
    }

    /// The entries after revision `rev`, oldest first, all with their changes.
    fn since_unlocked(&self, rev: u64) -> Result<Vec<LogEntry>, StoreError> {
        let entries = tail(&self.log_path(), |entries| {
            entries.first().is_some_and(|e| e.rev <= rev + 1)
        })?;
        let mut out: Vec<LogEntry> = Vec::new();
        for mut entry in entries.into_iter().filter(|e| e.rev > rev) {
            let expected = out.last().map_or(rev, |e| e.rev) + 1;
            if entry.rev != expected {
                // Going on would hide somebody's change.
                return Err(StoreError::log_gap(&self.log_path(), expected));
            }
            if entry.changed_in_snapshots {
                let before = match entry.rev {
                    1 => Value::Object(Map::new()),
                    rev => self.at_unlocked(rev - 1)?,
                };
                entry.changed = diff_scenes(&before, &self.at_unlocked(entry.rev)?);
                entry.changed_in_snapshots = false;
            }
            out.push(entry);
        }
        Ok(out)
    }

    fn at_unlocked(&self, rev: u64) -> Result<Value, StoreError> {
        let snap = self.snapshot_path(rev);
        if rev > self.last_entry()?.map_or(0, |e| e.rev) || !snap.exists() {
            return Err(self.no_revision(rev)?);
        }
        let bytes = fs::read(&snap).map_err(|e| StoreError::io("read revision snapshot", e))?;
        read_json(&bytes)
            .map_err(|e| StoreError::invalid_json(&format!("revision {rev}"), e))
    }

    /// The error `scene.no_revision`, with the last ten there are.
    fn no_revision(&self, rev: u64) -> Result<StoreError, StoreError> {
        let log = tail(&self.log_path(), |entries| entries.len() >= 10)?;
        Ok(StoreError::no_revision(rev, &last_ten_revs(&log)))
    }

    fn variant_get_unlocked(&self, name: &str) -> Result<Variant, StoreError> {
        let vpath = self.variant_path(name);
        if !vpath.exists() {
            return Err(StoreError::variant_not_found(
                name,
                &self.variant_list_unlocked()?,
            ));
        }
        let bytes = fs::read(&vpath).map_err(|e| StoreError::io("read variant", e))?;
        serde_json::from_slice(&bytes)
            .map_err(|e| StoreError::invalid_json(&format!("variant '{name}'"), e))
    }

    fn variant_list_unlocked(&self) -> Result<Vec<String>, StoreError> {
        let dir = self.variants_dir();
        if !dir.exists() {
            return Ok(Vec::new());
        }
        let mut names = Vec::new();
        for entry in fs::read_dir(&dir).map_err(|e| StoreError::io("list variants", e))? {
            let entry = entry.map_err(|e| StoreError::io("read variant entry", e))?;
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) == Some("json")
                && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
                && !stem.starts_with('.')
            {
                names.push(stem.to_string());
            }
        }
        names.sort();
        Ok(names)
    }

    /// The end of `undo` and `variant_keep`: conflicts, check, locks, commit.
    fn finalize_mutation(
        &self,
        present: &Present,
        after: &Value,
        mut draft: Draft,
        options: &MutateOptions,
        hook: &dyn SceneHook,
    ) -> Result<MutationResult, StoreError> {
        let changed = draft.changed.to_vec();
        let mut result = MutationResult {
            dry_run: options.dry_run,
            noop: changed.is_empty(),
            rev: present.rev,
            previous_rev: present.rev,
            changed,
            moved: Vec::new(),
            check: CheckSummary::ok(),
            broken_kept: None,
            superseded: Vec::new(),
            kept_removed: Vec::new(),
        };
        if result.noop {
            return Ok(result);
        }

        if let Some(base) = &present.base {
            let conflicts = base.conflicts(draft.changed, &Origins::default());
            if !conflicts.is_empty() {
                return Err(StoreError::conflict(&conflicts));
            }
        }

        let outcome = hook.inspect(&present.scene, after, draft.changed);
        if outcome.check.failed > 0 {
            return Err(check_failed_error(&outcome.check));
        }

        let mut locks = self.read_locks_unlocked()?;
        check_locks(
            &locks,
            &present.scene,
            after,
            draft.changed,
            &outcome.moved,
            None,
            draft.undone_to.is_some(),
            &self.by,
        )?;
        result.moved = outcome.moved;
        result.check = outcome.check;
        if options.dry_run {
            return Ok(result);
        }

        // An undone rename: what is held stays held under the old name, and variants follow.
        if !draft.renamed.is_empty() {
            let mut follow = false;
            for step in &draft.renamed {
                follow |= !rename_locks(&mut locks, &step.from, &step.to).is_empty();
            }
            draft.locks = follow.then_some(locks);
            for name in self.variant_list_unlocked()? {
                let mut variant = self.variant_get_unlocked(&name)?;
                let mut follow = false;
                for step in &draft.renamed {
                    follow |= rename_in_variant(&mut variant, &step.from, &step.to);
                }
                if follow {
                    draft.variants.push(variant);
                }
            }
        }

        result.rev = self.commit(present, after, draft, None)?;
        Ok(result)
    }

    /// Two-phase crash-safe commit with canonical scene rename as the single commit point:
    /// 1. Write snapshot `0000N.json` atomically.
    /// 2. Write `pending.json` atomically: the `LogEntry` and the locks and variants that change.
    /// 3. Write canonical scene file atomically (COMMIT POINT).
    /// 4. Write locks and variants, append to `log.jsonl` and remove `pending.json`.
    fn commit(
        &self,
        present: &Present,
        after: &Value,
        draft: Draft,
        observer: Option<&dyn AtomicWriteObserver>,
    ) -> Result<u64, StoreError> {
        let bytes = serialize_scene(after)?;
        let mut entry = LogEntry {
            rev: present.rev + 1,
            timestamp_utc: now_utc_iso8601(),
            timestamp_ms: Some(now_utc_ms()),
            by: self.by.clone(),
            base_rev: self.base_rev,
            op: draft.op.to_string(),
            summary: if draft.summary.is_empty() {
                in_short(draft.changed)
            } else {
                draft.summary
            },
            sha256: sha256_hex(&bytes),
            changed: draft.changed.to_vec(),
            changed_in_snapshots: false,
            renamed: draft.renamed,
            undone_to: draft.undone_to,
            undone_rev: draft.undone_rev,
            superseded: draft.superseded,
            kept_removed: draft.kept_removed,
        };
        entry.shorten()?;
        let pending = Pending {
            entry,
            locks: draft.locks,
            variants: draft.variants,
        };
        let rev = pending.entry.rev;
        atomic_write(&self.snapshot_path(rev), &bytes)?;
        let pending_bytes = serde_json::to_vec(&pending)
            .map_err(|e| StoreError::invalid_json("serialize pending log", e))?;
        atomic_write(&self.pending_path(), &pending_bytes)?;

        // Commit point: if the process dies before rename completes, the old scene file is untouched.
        let unchanged = || {
            let now = match fs::read(&self.path) {
                Ok(bytes) => Some(sha256_hex(&bytes)),
                Err(e) if e.kind() == ErrorKind::NotFound => None,
                Err(e) => return Err(StoreError::io("read scene file", e)),
            };
            if now != present.digest {
                return Err(StoreError::changed_meanwhile(&self.path));
            }
            Ok(())
        };
        if let Err(error) = atomic_write_if(&self.path, &bytes, observer, unchanged) {
            let _ = fs::remove_file(self.snapshot_path(rev));
            let _ = fs::remove_file(self.pending_path());
            return Err(error);
        }
        self.finish(&pending)?;
        Ok(rev)
    }

    /// The rest of a commit, after the scene has its new content. Doing it twice does no harm.
    fn finish(&self, pending: &Pending) -> Result<(), StoreError> {
        if let Some(locks) = &pending.locks {
            self.write_locks_unlocked(locks)?;
        }
        for variant in &pending.variants {
            let bytes = serde_json::to_vec_pretty(variant)
                .map_err(|e| StoreError::invalid_json("serialize variant", e))?;
            atomic_write(&self.variant_path(&variant.name), &bytes)?;
        }
        append(&self.log_path(), &pending.entry)?;
        let _ = fs::remove_file(self.pending_path());
        Ok(())
    }

    /// Reconcile an interrupted commit if `pending.json` was left behind by a killed writer.
    /// Caller MUST hold the exclusive OS lock on `self.lock_path()`.
    fn reconcile_pending_unlocked(&self) -> Result<(), StoreError> {
        let pending_path = self.pending_path();
        let bytes = match fs::read(&pending_path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(StoreError::io("read pending log", e)),
        };
        let Ok(pending) = serde_json::from_slice::<Pending>(&bytes) else {
            let _ = fs::remove_file(&pending_path);
            return Ok(());
        };
        let rev = pending.entry.rev;
        if self.last_entry()?.is_none_or(|e| e.rev < rev) {
            if fs::read(&self.path).is_ok_and(|b| sha256_hex(&b) == pending.entry.sha256) {
                // Atomic rename succeeded before crash; do the rest.
                return self.finish(&pending);
            }
            // Process died before atomic rename; discard uncommitted staged files.
            let _ = fs::remove_file(self.snapshot_path(rev));
        }
        let _ = fs::remove_file(&pending_path);
        Ok(())
    }

    fn read_scene_bytes(&self) -> Result<Vec<u8>, StoreError> {
        if !self.path.exists() {
            return Err(StoreError::not_found(&self.path));
        }
        fs::read(&self.path).map_err(|e| StoreError::io("read scene file", e))
    }

    fn snapshot_path(&self, rev: u64) -> PathBuf {
        self.history_dir.join(format!("{rev:05}.json"))
    }

    fn log_path(&self) -> PathBuf {
        self.history_dir.join("log.jsonl")
    }

    fn pending_path(&self) -> PathBuf {
        self.history_dir.join("pending.json")
    }

    fn variants_dir(&self) -> PathBuf {
        self.history_dir.join("variants")
    }

    fn variant_path(&self, name: &str) -> PathBuf {
        self.variants_dir().join(format!("{name}.json"))
    }

    fn locks_file_path(&self) -> PathBuf {
        self.history_dir.join("locks.json")
    }

    fn read_locks_unlocked(&self) -> Result<Vec<SceneLock>, StoreError> {
        let path = self.locks_file_path();
        if !path.exists() {
            return Ok(Vec::new());
        }
        let bytes = fs::read(&path).map_err(|e| StoreError::io("read locks", e))?;
        let mut lf: LockFile =
            serde_json::from_slice(&bytes).map_err(|e| StoreError::invalid_json("locks.json", e))?;
        lf.locks.sort_by(|a, b| a.target.cmp(&b.target));
        Ok(lf.locks)
    }

    fn write_locks_unlocked(&self, locks: &[SceneLock]) -> Result<(), StoreError> {
        let mut sorted = locks.to_vec();
        sorted.sort_by(|a, b| a.target.cmp(&b.target));
        let lf = LockFile { locks: sorted };
        let mut bytes = serde_json::to_vec_pretty(&lf)
            .map_err(|e| StoreError::invalid_json("serialize locks", e))?;
        bytes.push(b'\n');
        atomic_write(&self.locks_file_path(), &bytes)
    }
}

fn diff_locks(before: &[SceneLock], after: &[SceneLock]) -> Vec<FieldChange> {
    let shown = |locks: &[SceneLock]| -> Value {
        let value = |l: &SceneLock| match &l.held_by {
            Some(name) => serde_json::json!([l.why, name]),
            None => Value::String(l.why.clone()),
        };
        locks.iter().map(|l| (format!("lock.{}", l.target), value(l))).collect()
    };
    diff_scenes(&shown(before), &shown(after))
}

/// The changes in words for the log, a few of them and none of them long.
fn in_short(changed: &[FieldChange]) -> String {
    const MOST: usize = 8;
    const LONGEST: usize = 160;
    let mut words: Vec<String> = changed
        .iter()
        .take(MOST)
        .map(|change| {
            let text = change.in_words();
            match text.char_indices().nth(LONGEST) {
                Some((end, _)) => format!("{}...", &text[..end]),
                None => text,
            }
        })
        .collect();
    if changed.len() > MOST {
        words.push(format!("and {} more", changed.len() - MOST));
    }
    words.join("; ")
}

fn apply_variant_to_value(scene: &Value, variant: &Variant) -> Result<Value, StoreError> {
    let mut conflicts = Vec::new();
    for diff in &variant.differs {
        let current = match get_path(scene, &diff.what) {
            Ok(Some(v)) => v,
            Ok(None) => Value::Null,
            Err(_) => Value::Null,
        };
        if current != diff.from {
            conflicts.push(VariantConflict {
                what: diff.what.clone(),
                base_value: diff.from.clone(),
                scene_value: current,
                variant_value: diff.to.clone(),
            });
        }
    }

    if !conflicts.is_empty() {
        return Err(StoreError::variant_conflict(&variant.name, conflicts));
    }

    let mut out = scene.clone();
    for diff in &variant.differs {
        set_path(&mut out, &diff.what, diff.to.clone())?;
    }
    Ok(out)
}

fn validate_variant_name(name: &str) -> Result<(), StoreError> {
    let valid = !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
    if !valid {
        return Err(StoreError::new(
            "variant.invalid_name",
            format!("invalid variant name '{name}'"),
            "use letters, digits, '_' or '-' (for example: person_left)",
            ExitCode::Usage,
        ));
    }
    Ok(())
}

fn check_failed_error(summary: &CheckSummary) -> StoreError {
    if let Some(first) = summary.failures.first() {
        let next = summary
            .failures
            .iter()
            .map(|f| f.next.as_str())
            .collect::<Vec<_>>()
            .join("; ");
        StoreError::new(
            first.code.clone(),
            first.message.clone(),
            next,
            ExitCode::RefusedByCheck,
        )
        .with_details(serde_json::json!({
            "failed": summary.failed,
            "failures": summary.failures,
        }))
    } else {
        StoreError::new(
            "scene.check_failed",
            "change refused by pre-write check",
            "run: rendom scene check",
            ExitCode::RefusedByCheck,
        )
    }
}

fn last_ten_revs(log: &[LogEntry]) -> Vec<u64> {
    let start = log.len().saturating_sub(10);
    log[start..].iter().map(|e| e.rev).collect()
}

fn serialize_scene(scene: &Value) -> Result<Vec<u8>, StoreError> {
    Ok(crate::write::scene_text(scene).into_bytes())
}

/// Reads a scene. Some Windows editors put a byte order mark in front of a text; it says nothing.
fn read_json(bytes: &[u8]) -> Result<Value, serde_json::Error> {
    serde_json::from_slice(bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn now_utc_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn rewrite_path_root(path: &str, from: &str, to: &str) -> String {
    if path == from {
        to.to_string()
    } else if let Some(rest) = path.strip_prefix(from).and_then(|r| r.strip_prefix('.')) {
        format!("{to}.{rest}")
    } else {
        path.to_string()
    }
}

fn retarget_op(op: &SceneOp, from: &str, to: &str) -> SceneOp {
    match op {
        SceneOp::Set { path, value } => SceneOp::Set {
            path: rewrite_path_root(path, from, to),
            value: value.clone(),
        },
        SceneOp::Unset { path } => SceneOp::Unset {
            path: rewrite_path_root(path, from, to),
        },
        SceneOp::Move { name, by } if name == from => SceneOp::Move {
            name: to.to_string(),
            by: *by,
        },
        SceneOp::Scale { name, factor, axis } if name == from => SceneOp::Scale {
            name: to.to_string(),
            factor: *factor,
            axis: *axis,
        },
        SceneOp::Rm { name } if name == from => SceneOp::Rm {
            name: to.to_string(),
        },
        SceneOp::Copy {
            source,
            new_name,
            overrides,
        } if source == from => SceneOp::Copy {
            source: to.to_string(),
            new_name: new_name.clone(),
            overrides: overrides.clone(),
        },
        SceneOp::Swap { a, b } => SceneOp::Swap {
            a: if a == from { to.to_string() } else { a.clone() },
            b: if b == from { to.to_string() } else { b.clone() },
        },
        SceneOp::Rename {
            old_name,
            new_name,
            confirm_shaders,
        } if old_name == from => SceneOp::Rename {
            old_name: to.to_string(),
            new_name: new_name.clone(),
            confirm_shaders: *confirm_shaders,
        },
        SceneOp::Lock { target, why } => SceneOp::Lock {
            target: rewrite_path_root(target, from, to),
            why: why.clone(),
        },
        SceneOp::Hold { target, why } => SceneOp::Hold {
            target: rewrite_path_root(target, from, to),
            why: why.clone(),
        },
        SceneOp::Unlock { target } => SceneOp::Unlock {
            target: rewrite_path_root(target, from, to),
        },
        other => other.clone(),
    }
}

fn resolve_renamed_path(path: &str, entries: &[LogEntry]) -> String {
    let (mut root, rest) = match path.split_once('.') {
        Some((r, rest)) => (r.to_string(), Some(rest)),
        None => (path.to_string(), None),
    };
    for entry in entries {
        for step in &entry.renamed {
            if step.from == root {
                root.clone_from(&step.to);
            }
        }
    }
    match rest {
        Some(rest) => format!("{root}.{rest}"),
        None => root,
    }
}

/// Format current UTC wall-clock time as ISO-8601 (`YYYY-MM-DDTHH:MM:SSZ`) without extra crates.
/// Date conversion uses Howard Hinnant's public-domain civil-from-days algorithm.
fn now_utc_iso8601() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let min = (rem % 3_600) / 60;
    let sec = rem % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);

    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}Z")
}
