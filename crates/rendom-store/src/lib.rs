//! Scene text with revisions, dry run, undo and variants.
//!
//! `rendom-store` operates purely on plain JSON scene documents (no scene types,
//! no solver, no CLI). Every committed revision is written via a temporary file
//! in the same directory, synced, and atomically renamed into place.

mod atomic;
mod error;
mod lock;
mod path;
mod store;

pub use atomic::{AtomicWriteObserver, WRITE_CHUNK_BYTES, atomic_write, atomic_write_observed};
pub use error::{ExitCode, StoreError, VariantConflict};
pub use lock::DEFAULT_LOCK_TIMEOUT;
pub use path::{COLLECTIONS, ChangeOp, FieldChange, diff_scenes, find_dependents, known_names};
pub use store::{
    CheckFailure, CheckSummary, CreateOptions, DiffResult, FnHook, HookOutcome, LogEntry,
    MovedEntry, MutateOptions, MutationResult, NoopHook, SceneHook, SceneOp, SceneStore, Variant,
    VariantDiff,
};
