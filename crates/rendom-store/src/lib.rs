//! Scene text with revisions, dry run, undo, variants, locks and arranging commands.
//!
//! `rendom-store` operates purely on plain JSON scene documents (no scene types,
//! no solver, no CLI). Every committed revision is written via a temporary file
//! in the same directory, synced, and atomically renamed into place.

mod arrange;
mod atomic;
mod batch;
mod error;
mod lock;
mod path;
mod scene_lock;
mod store;

pub use arrange::{
    ShaderReference, default_element_seed, object_id_for_name, scan_shader_references,
};
pub use atomic::{AtomicWriteObserver, WRITE_CHUNK_BYTES, atomic_write, atomic_write_observed};
pub use batch::{BatchCommand, parse_batch_text};
pub use error::{ExitCode, StoreError, VariantConflict};
pub use lock::DEFAULT_LOCK_TIMEOUT;
pub use path::{
    COLLECTIONS, ChangeOp, DanglingReference, FieldChange, diff_scenes, find_dangling_references,
    find_dependents, known_names, validate_entity_name, validate_scene_names,
};
pub use scene_lock::SceneLock;
pub use store::{
    CheckFailure, CheckSummary, CreateOptions, DiffResult, FnHook, HookOutcome, LogEntry,
    MovedEntry, MutateOptions, MutationResult, NoopHook, RenameOptions, RenameResult, SceneHook,
    SceneOp, SceneStore, Variant, VariantDiff,
};
