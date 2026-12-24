use crate::arrange::{
    ShaderReference, copy_in_scene, move_in_scene, rename_in_scene, rename_in_variant,
    scale_in_scene, scan_shader_references, swap_in_scene,
};
use crate::atomic::{AtomicWriteObserver, atomic_write, atomic_write_observed};
use crate::batch::parse_batch_text;
use crate::error::{ExitCode, StoreError, VariantConflict};
use crate::lock::{DEFAULT_LOCK_TIMEOUT, lock_exclusive, lock_shared_if_exists};
use crate::path::{
    ChangeOp, FieldChange, add_item, diff_scenes, get_path, remove_item, set_path,
    validate_scene_names,
};
use crate::scene_lock::{LockFile, SceneLock, check_locks, parse_lock_target, rename_locks};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::fs;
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
    /// Seed written down onto the renamed object (when it previously had no explicit seed).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub written_seed: Option<u32>,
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
    Unlock {
        target: String,
    },
    Scale {
        name: String,
        factor: f64,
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
}

/// One entry in the revision history log (`log.jsonl`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LogEntry {
    pub rev: u64,
    pub timestamp_utc: String,
    pub op: String,
    pub summary: String,
    pub sha256: String,
    pub changed: Vec<FieldChange>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub undone_to: Option<u64>,
}

/// Result of `SceneStore::diff(rev_a, rev_b)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiffResult {
    pub from_rev: u64,
    pub to_rev: u64,
    pub changed: Vec<FieldChange>,
    pub words: Vec<String>,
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

/// Revisioned, crash-safe JSON store for a film's scene file.
///
/// Only one writer touches the scene file at a time; every write goes through
/// a temporary file in the same directory, `sync_all`, and atomic rename.
#[derive(Debug, Clone)]
pub struct SceneStore {
    path: PathBuf,
    history_dir: PathBuf,
    lock_timeout: Duration,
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

        let store = Self::open(path);
        fs::create_dir_all(&store.history_dir)
            .map_err(|e| StoreError::io("create history directory", e))?;
        let _guard = lock_exclusive(&store.lock_path(), &store.path, store.lock_timeout)?;

        let bytes = serialize_scene(&initial_scene)?;
        let hash = sha256_hex(&bytes);
        let entry = LogEntry {
            rev: 1,
            timestamp_utc: now_utc_iso8601(),
            op: "new".to_string(),
            summary: "created scene".to_string(),
            sha256: hash,
            changed,
            undone_to: None,
        };

        store.commit_revision_observed(&bytes, &entry, &[], None)?;
        Ok(store)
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

    /// Return the full revision log in chronological order.
    pub fn log(&self) -> Result<Vec<LogEntry>, StoreError> {
        self.with_read_lock(|| {
            if !self.path.exists() {
                return Err(StoreError::not_found(&self.path));
            }
            self.read_log_raw()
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
            let (current_rev, before) = self.load_unlocked()?;
            if let Some(expected) = options.mutate.expect_rev
                && expected != current_rev
            {
                return Err(StoreError::rev_conflict(expected, current_rev));
            }

            let mut after = before.clone();
            let shader_files = scan_shader_references(&self.path, &before, old_name)?;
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

            let written_seed = rename_in_scene(&mut after, old_name, new_name)?;
            let changed = diff_scenes(&before, &after);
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
                    },
                    written_seed: None,
                    shader_files,
                    updated_variants: Vec::new(),
                    updated_locks: Vec::new(),
                });
            }

            let outcome = hook.inspect(&before, &after, &changed);
            if outcome.check.failed > 0 {
                return Err(check_failed_error(&outcome.check));
            }

            let mut locks = self.read_locks_unlocked()?;
            check_locks(
                &locks,
                &before,
                &after,
                &changed,
                &outcome.moved,
                Some((old_name, new_name)),
                false,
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
                    },
                    written_seed,
                    shader_files,
                    updated_variants,
                    updated_locks,
                });
            }

            let next_rev = current_rev + 1;
            let bytes = serialize_scene(&after)?;
            let hash = sha256_hex(&bytes);
            let summary = format!("renamed {old_name} to {new_name}");
            let entry = LogEntry {
                rev: next_rev,
                timestamp_utc: now_utc_iso8601(),
                op: "rename".to_string(),
                summary,
                sha256: hash,
                changed: changed.clone(),
                undone_to: None,
            };

            let existing_log = self.read_log_raw()?;
            self.commit_revision_observed(&bytes, &entry, &existing_log, None)?;

            if !updated_locks.is_empty() {
                self.write_locks_unlocked(&locks)?;
            }
            for variant in &modified_variants {
                let vbytes = serde_json::to_vec_pretty(variant)
                    .map_err(|e| StoreError::invalid_json("serialize variant", e))?;
                atomic_write(&self.variant_path(&variant.name), &vbytes)?;
            }

            Ok(RenameResult {
                mutation: MutationResult {
                    dry_run: false,
                    noop: false,
                    rev: next_rev,
                    previous_rev: current_rev,
                    changed,
                    moved: outcome.moved,
                    check: outcome.check,
                },
                written_seed,
                shader_files,
                updated_variants,
                updated_locks,
            })
        };

        if options.mutate.dry_run {
            self.with_read_lock(work)
        } else {
            self.with_write_lock(work)
        }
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
        let work = || {
            let (current_rev, before) = self.load_unlocked()?;
            if let Some(expected) = options.expect_rev
                && expected != current_rev
            {
                return Err(StoreError::rev_conflict(expected, current_rev));
            }

            let initial_locks = self.read_locks_unlocked()?;
            let mut staged_locks = initial_locks.clone();

            let variant_names = self.variant_list_unlocked()?;
            let mut staged_variants: Vec<(Variant, bool)> = Vec::new();
            for vname in variant_names {
                staged_variants.push((self.variant_get_unlocked(&vname)?, false));
            }

            let mut after = before.clone();

            for &(line_opt, op) in entries {
                let tag = |e: StoreError| match line_opt {
                    Some(l) => e.at_line(l),
                    None => e,
                };
                match op {
                    SceneOp::Lock { target, why } => {
                        if why.trim().is_empty() {
                            return Err(tag(StoreError::invalid_value(
                                "why",
                                "lock reason must not be empty",
                                "provide a reason with --why \"<reason>\"",
                            )));
                        }
                        let (entity, key) = parse_lock_target(&after, target).map_err(tag)?;
                        let canonical = match &key {
                            Some(k) => format!("{entity}.{k}"),
                            None => entity.clone(),
                        };
                        if let Some(existing) =
                            staged_locks.iter_mut().find(|l| l.target == canonical)
                        {
                            existing.why = why.clone();
                        } else {
                            staged_locks.push(SceneLock {
                                target: canonical,
                                entity,
                                key,
                                why: why.clone(),
                            });
                            staged_locks.sort_by(|a, b| a.target.cmp(&b.target));
                        }
                    }
                    SceneOp::Unlock { target } => {
                        let trimmed = target.trim();
                        staged_locks.retain(|l| l.target != trimmed);
                    }
                    other => {
                        let step_before = after.clone();
                        let mut rename_pair: Option<(&str, &str)> = None;
                        match other {
                            SceneOp::Set { path, value } => {
                                set_path(&mut after, path, value.clone()).map_err(tag)?;
                            }
                            SceneOp::Add { collection, item } => {
                                let _ = add_item(&mut after, collection, item.clone())
                                    .map_err(tag)?;
                            }
                            SceneOp::Rm { name } => {
                                remove_item(&mut after, name).map_err(tag)?;
                            }
                            SceneOp::Copy {
                                source,
                                new_name,
                                overrides,
                            } => {
                                copy_in_scene(&mut after, source, new_name, overrides)
                                    .map_err(tag)?;
                            }
                            SceneOp::Move { name, by } => {
                                move_in_scene(&mut after, name, *by).map_err(tag)?;
                            }
                            SceneOp::Swap { a, b } => {
                                swap_in_scene(&mut after, a, b).map_err(tag)?;
                            }
                            SceneOp::Scale { name, factor } => {
                                scale_in_scene(&mut after, name, *factor).map_err(tag)?;
                            }
                            SceneOp::Rename {
                                old_name,
                                new_name,
                                confirm_shaders,
                            } => {
                                if old_name != new_name && !confirm_shaders {
                                    let shader_files =
                                        scan_shader_references(&self.path, &after, old_name)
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
                                let _ = rename_in_scene(&mut after, old_name, new_name)
                                    .map_err(tag)?;
                                rename_pair = Some((old_name.as_str(), new_name.as_str()));
                            }
                            SceneOp::Lock { .. } | SceneOp::Unlock { .. } => unreachable!(),
                        }

                        let step_changed = diff_scenes(&step_before, &after);
                        if !step_changed.is_empty() {
                            check_locks(
                                &staged_locks,
                                &step_before,
                                &after,
                                &step_changed,
                                &[],
                                rename_pair,
                                false,
                            )
                            .map_err(tag)?;
                        }
                        if let Some((old_n, new_n)) = rename_pair
                            && old_n != new_n
                        {
                            let _ = rename_locks(&mut staged_locks, old_n, new_n);
                            for (variant, dirty) in &mut staged_variants {
                                if rename_in_variant(variant, old_n, new_n) {
                                    *dirty = true;
                                }
                            }
                        }
                    }
                }
            }

            let scene_changed = diff_scenes(&before, &after);
            let lock_changed = diff_locks(&initial_locks, &staged_locks);
            let any_variant_dirty = staged_variants.iter().any(|(_, d)| *d);

            if scene_changed.is_empty() && lock_changed.is_empty() && !any_variant_dirty {
                return Ok(MutationResult {
                    dry_run: options.dry_run,
                    noop: true,
                    rev: current_rev,
                    previous_rev: current_rev,
                    changed: Vec::new(),
                    moved: Vec::new(),
                    check: CheckSummary::ok(),
                });
            }

            let outcome = if !scene_changed.is_empty() {
                let out = hook.inspect(&before, &after, &scene_changed);
                if out.check.failed > 0 {
                    return Err(check_failed_error(&out.check));
                }
                check_locks(&staged_locks, &before, &after, &[], &out.moved, None, false)?;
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
                });
            }

            let next_rev = if !scene_changed.is_empty() {
                let next = current_rev + 1;
                let bytes = serialize_scene(&after)?;
                let hash = sha256_hex(&bytes);
                let summary = scene_changed
                    .iter()
                    .map(FieldChange::in_words)
                    .collect::<Vec<_>>()
                    .join("; ");
                let entry = LogEntry {
                    rev: next,
                    timestamp_utc: now_utc_iso8601(),
                    op: op_name.to_string(),
                    summary,
                    sha256: hash,
                    changed: scene_changed.clone(),
                    undone_to: None,
                };
                let existing_log = self.read_log_raw()?;
                self.commit_revision_observed(&bytes, &entry, &existing_log, observer)?;
                next
            } else {
                current_rev
            };

            if staged_locks != initial_locks {
                self.write_locks_unlocked(&staged_locks)?;
            }
            for (variant, dirty) in &staged_variants {
                if *dirty {
                    let vbytes = serde_json::to_vec_pretty(variant)
                        .map_err(|e| StoreError::invalid_json("serialize variant", e))?;
                    atomic_write(&self.variant_path(&variant.name), &vbytes)?;
                }
            }

            Ok(MutationResult {
                dry_run: false,
                noop: false,
                rev: next_rev,
                previous_rev: current_rev,
                changed: all_changed,
                moved: outcome.moved,
                check: outcome.check,
            })
        };

        if options.dry_run {
            self.with_read_lock(work)
        } else {
            self.with_write_lock(work)
        }
    }

    /// Restore the exact content of `target_rev` (or `current_rev - 1` when `None`)
    /// as a **new** revision.
    pub fn undo(
        &self,
        target_rev: Option<u64>,
        options: &MutateOptions,
        hook: &dyn SceneHook,
    ) -> Result<MutationResult, StoreError> {
        let work = || {
            let (current_rev, before) = self.load_unlocked()?;
            if let Some(expected) = options.expect_rev
                && expected != current_rev
            {
                return Err(StoreError::rev_conflict(expected, current_rev));
            }

            let log = self.read_log_raw()?;
            let target = match target_rev {
                Some(r) => r,
                None => {
                    if current_rev <= 1 {
                        return Err(StoreError::no_revision(0, &last_ten_revs(&log)));
                    }
                    current_rev - 1
                }
            };

            let restored = self.at_unlocked(target)?;
            self.finalize_mutation(
                current_rev,
                &before,
                &restored,
                "undo",
                Some(target),
                options,
                hook,
                None,
            )
        };

        if options.dry_run {
            self.with_read_lock(work)
        } else {
            self.with_write_lock(work)
        }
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
            let (base_rev, scene) = self.load_unlocked()?;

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
            let (current_rev, before) = self.load_unlocked()?;
            if let Some(expected) = options.expect_rev
                && expected != current_rev
            {
                return Err(StoreError::rev_conflict(expected, current_rev));
            }
            let variant = self.variant_get_unlocked(name)?;
            let after = apply_variant_to_value(&before, &variant)?;

            let result = self.finalize_mutation(
                current_rev,
                &before,
                &after,
                &format!("variant keep {name}"),
                None,
                options,
                hook,
                None,
            )?;

            if !options.dry_run {
                let _ = fs::remove_file(self.variant_path(name));
            }

            Ok(result)
        };

        if options.dry_run {
            self.with_read_lock(work)
        } else {
            self.with_write_lock(work)
        }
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
    /// crashed leaving `pending.json`, upgrades to an exclusive lock to reconcile
    /// recovery safely before reading.
    fn with_read_lock<T>(
        &self,
        f: impl FnOnce() -> Result<T, StoreError>,
    ) -> Result<T, StoreError> {
        let shared = lock_shared_if_exists(&self.lock_path(), &self.path, self.lock_timeout)?;
        if self.pending_path().exists() {
            drop(shared);
            let _exclusive = lock_exclusive(&self.lock_path(), &self.path, self.lock_timeout)?;
            self.reconcile_pending_unlocked()?;
            return f();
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

    fn load_unlocked(&self) -> Result<(u64, Value), StoreError> {
        let bytes = self.read_scene_bytes()?;
        let scene: Value = serde_json::from_slice(&bytes)
            .map_err(|e| StoreError::invalid_json("scene file", e))?;
        let log = self.read_log_raw()?;
        let rev = log.last().map(|e| e.rev).unwrap_or(0);
        Ok((rev, scene))
    }

    fn rev_unlocked(&self) -> Result<u64, StoreError> {
        if !self.path.exists() {
            return Err(StoreError::not_found(&self.path));
        }
        let log = self.read_log_raw()?;
        Ok(log.last().map(|e| e.rev).unwrap_or(0))
    }

    fn at_unlocked(&self, rev: u64) -> Result<Value, StoreError> {
        let log = self.read_log_raw()?;
        if !log.iter().any(|e| e.rev == rev) {
            return Err(StoreError::no_revision(rev, &last_ten_revs(&log)));
        }
        let snap = self.snapshot_path(rev);
        if !snap.exists() {
            return Err(StoreError::no_revision(rev, &last_ten_revs(&log)));
        }
        let bytes = fs::read(&snap).map_err(|e| StoreError::io("read revision snapshot", e))?;
        serde_json::from_slice(&bytes)
            .map_err(|e| StoreError::invalid_json(&format!("revision {rev}"), e))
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

    #[allow(clippy::too_many_arguments)]
    fn finalize_mutation(
        &self,
        current_rev: u64,
        before: &Value,
        after: &Value,
        op_name: &str,
        undone_to: Option<u64>,
        options: &MutateOptions,
        hook: &dyn SceneHook,
        observer: Option<&dyn AtomicWriteObserver>,
    ) -> Result<MutationResult, StoreError> {
        let changed = diff_scenes(before, after);
        if changed.is_empty() {
            return Ok(MutationResult {
                dry_run: options.dry_run,
                noop: true,
                rev: current_rev,
                previous_rev: current_rev,
                changed: Vec::new(),
                moved: Vec::new(),
                check: CheckSummary::ok(),
            });
        }

        let outcome = hook.inspect(before, after, &changed);
        if outcome.check.failed > 0 {
            return Err(check_failed_error(&outcome.check));
        }

        let locks = self.read_locks_unlocked()?;
        check_locks(
            &locks,
            before,
            after,
            &changed,
            &outcome.moved,
            None,
            undone_to.is_some(),
        )?;

        if options.dry_run {
            return Ok(MutationResult {
                dry_run: true,
                noop: false,
                rev: current_rev,
                previous_rev: current_rev,
                changed,
                moved: outcome.moved,
                check: outcome.check,
            });
        }

        let next_rev = current_rev + 1;
        let bytes = serialize_scene(after)?;
        let hash = sha256_hex(&bytes);
        let summary = if let Some(target) = undone_to {
            format!("undo to rev {target}")
        } else {
            changed
                .iter()
                .map(FieldChange::in_words)
                .collect::<Vec<_>>()
                .join("; ")
        };

        let entry = LogEntry {
            rev: next_rev,
            timestamp_utc: now_utc_iso8601(),
            op: op_name.to_string(),
            summary,
            sha256: hash,
            changed: changed.clone(),
            undone_to,
        };

        let existing_log = self.read_log_raw()?;
        self.commit_revision_observed(&bytes, &entry, &existing_log, observer)?;

        Ok(MutationResult {
            dry_run: false,
            noop: false,
            rev: next_rev,
            previous_rev: current_rev,
            changed,
            moved: outcome.moved,
            check: outcome.check,
        })
    }

    /// Two-phase crash-safe commit with canonical scene rename as the single commit point:
    /// 1. Write snapshot `0000N.json` atomically.
    /// 2. Write `pending.json` atomically (staging the `LogEntry` + `sha256`).
    /// 3. Write canonical scene file atomically (COMMIT POINT).
    /// 4. Write `log.jsonl` atomically and remove `pending.json`.
    fn commit_revision_observed(
        &self,
        scene_bytes: &[u8],
        entry: &LogEntry,
        existing_log: &[LogEntry],
        observer: Option<&dyn AtomicWriteObserver>,
    ) -> Result<(), StoreError> {
        let snap_path = self.snapshot_path(entry.rev);
        atomic_write(&snap_path, scene_bytes)?;

        let pending_path = self.pending_path();
        let pending_bytes = serde_json::to_vec(entry)
            .map_err(|e| StoreError::invalid_json("serialize pending log", e))?;
        atomic_write(&pending_path, &pending_bytes)?;

        // Commit point: if the process dies before rename completes, the old scene file is untouched.
        atomic_write_observed(&self.path, scene_bytes, observer)?;

        let mut new_log = existing_log.to_vec();
        new_log.push(entry.clone());
        self.write_log(&new_log)?;
        let _ = fs::remove_file(&pending_path);
        Ok(())
    }

    /// Reconcile an interrupted commit if `pending.json` was left behind by a killed writer.
    /// Caller MUST hold the exclusive OS lock on `self.lock_path()`.
    fn reconcile_pending_unlocked(&self) -> Result<(), StoreError> {
        let pending_path = self.pending_path();
        if !pending_path.exists() {
            return Ok(());
        }
        let pending_bytes = match fs::read(&pending_path) {
            Ok(b) => b,
            Err(_) => return Ok(()),
        };
        let Ok(pending_entry) = serde_json::from_slice::<LogEntry>(&pending_bytes) else {
            let _ = fs::remove_file(&pending_path);
            return Ok(());
        };

        let mut log = self.read_log_raw()?;
        let already_logged = log.iter().any(|e| e.rev == pending_entry.rev);
        if already_logged {
            let _ = fs::remove_file(&pending_path);
            return Ok(());
        }

        if self.path.exists()
            && let Ok(scene_bytes) = fs::read(&self.path)
                && sha256_hex(&scene_bytes) == pending_entry.sha256 {
                    // Atomic rename succeeded before crash; finalize log entry.
                    log.push(pending_entry);
                    self.write_log(&log)?;
                    let _ = fs::remove_file(&pending_path);
                    return Ok(());
                }

        // Process died before atomic rename; discard uncommitted staged files.
        let _ = fs::remove_file(self.snapshot_path(pending_entry.rev));
        let _ = fs::remove_file(&pending_path);
        Ok(())
    }

    fn read_scene_bytes(&self) -> Result<Vec<u8>, StoreError> {
        if !self.path.exists() {
            return Err(StoreError::not_found(&self.path));
        }
        fs::read(&self.path).map_err(|e| StoreError::io("read scene file", e))
    }

    fn read_log_raw(&self) -> Result<Vec<LogEntry>, StoreError> {
        let log_path = self.log_path();
        if !log_path.exists() {
            return Ok(Vec::new());
        }
        let content = fs::read_to_string(&log_path).map_err(|e| StoreError::io("read log", e))?;
        let mut entries = Vec::new();
        for (idx, line) in content.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let entry: LogEntry = serde_json::from_str(trimmed)
                .map_err(|e| StoreError::invalid_json(&format!("log.jsonl line {}", idx + 1), e))?;
            entries.push(entry);
        }
        Ok(entries)
    }

    fn write_log(&self, entries: &[LogEntry]) -> Result<(), StoreError> {
        let mut buf = String::new();
        for entry in entries {
            let line = serde_json::to_string(entry)
                .map_err(|e| StoreError::invalid_json("serialize log entry", e))?;
            buf.push_str(&line);
            buf.push('\n');
        }
        atomic_write(&self.log_path(), buf.as_bytes())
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
    let mut out = Vec::new();
    let bmap: std::collections::BTreeMap<&str, &str> =
        before.iter().map(|l| (l.target.as_str(), l.why.as_str())).collect();
    let amap: std::collections::BTreeMap<&str, &str> =
        after.iter().map(|l| (l.target.as_str(), l.why.as_str())).collect();
    let mut keys: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
    keys.extend(bmap.keys().copied());
    keys.extend(amap.keys().copied());

    for k in keys {
        match (bmap.get(k), amap.get(k)) {
            (None, Some(why)) => out.push(FieldChange {
                op: ChangeOp::Added,
                what: format!("lock.{k}"),
                from: None,
                to: Some(Value::String((*why).to_string())),
            }),
            (Some(why), None) => out.push(FieldChange {
                op: ChangeOp::Removed,
                what: format!("lock.{k}"),
                from: Some(Value::String((*why).to_string())),
                to: None,
            }),
            (Some(bw), Some(aw)) if bw != aw => out.push(FieldChange {
                op: ChangeOp::Changed,
                what: format!("lock.{k}"),
                from: Some(Value::String((*bw).to_string())),
                to: Some(Value::String((*aw).to_string())),
            }),
            _ => {}
        }
    }
    out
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
    let mut bytes = serde_json::to_vec_pretty(scene)
        .map_err(|e| StoreError::invalid_json("serialize scene", e))?;
    bytes.push(b'\n');
    Ok(bytes)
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
