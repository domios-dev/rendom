//! Scene text with revisions, dry run, undo, variants, locks and arranging commands.
//!
//! `rendom-store` operates purely on plain JSON scene documents (no scene types,
//! no solver, no CLI). Every committed revision is written via a temporary file
//! in the same directory, synced, and atomically renamed into place.
//!
//! # Several writers
//!
//! Any number of processes may work in one scene; none of them has to stay open. A writer says
//! who it is, and on which revision it has thought its change out:
//!
//! ```no_run
//! # use rendom_store::{MutateOptions, NoopHook, SceneStore};
//! # use serde_json::json;
//! # fn main() -> Result<(), rendom_store::StoreError> {
//! let store = SceneStore::open("scene.json").by("anna");
//! let (rev, _scene) = store.load()?;
//! // ... somebody else changes the scene meanwhile ...
//! store
//!     .based_on(rev)
//!     .set(&[("person.screen.x", json!(82))], &MutateOptions::default(), &NoopHook)?;
//! # Ok(())
//! # }
//! ```
//!
//! - Fields that nobody else has touched since are written on top of the present scene. The same
//!   field gives `scene.conflict`, with both values and the name; so does a thing that was removed
//!   or renamed since. This also holds for the writer's own later changes: two processes may use
//!   one name.
//! - The [`SceneHook`] sees the joined scene.
//! - [`SceneStore::hold`] keeps others off (`scene.held`), [`SceneStore::release`] ends that.
//! - [`SceneStore::changes_since`] gives everything that has happened since a revision.
//! - A scene file that was changed by hand or by another program becomes a revision of its own,
//!   by [`OUTSIDE`], as soon as the store sees it.
//!
//! The log holds one line for each revision and is only appended to. Long changes are left out
//! there and come from the snapshots.

mod arrange;
mod atomic;
mod batch;
mod error;
mod keys_merge;
mod live_edits;
mod lock;
mod log;
mod path;
mod scale;
mod scene_lock;
mod store;
mod write;
mod writers;

pub use arrange::{
    ShaderReference, default_element_seed, object_id_for_name, scan_shader_references,
};
pub use atomic::{AtomicWriteObserver, WRITE_CHUNK_BYTES, atomic_write, atomic_write_observed};
pub use batch::{BatchCommand, parse_batch_line, parse_batch_text, sidecar_commands};
pub use error::{ExitCode, StoreError, VariantConflict};
pub use keys_merge::{
    KeyConflict, KeyMergeResult, KeyTime, apply_key_reclaim, is_object_keys_path,
    merge_key_arrays, parse_key_subpath,
};
pub use live_edits::{
    EDITS_SCHEMA_V1, EDITS_SCHEMA_V2, EditStep, LegacySidecarNotice, LiveEdits, LoadedSidecar,
    OWNER_AUTHOR, OverlayOutcome, SupersededEdit, changes_to_absolute_commands, current_time_ms,
    edits_sidecar_path,
};
pub use lock::DEFAULT_LOCK_TIMEOUT;
pub use log::{LogEntry, Renamed};
pub use path::{
    COLLECTIONS, ChangeOp, DanglingReference, FieldChange, add_item, apply_field_change, diff_scenes, get_path, set_path,
    find_dangling_references, find_dependents, infer_collection, known_names, unset_path,
    validate_entity_name, validate_scene_names,
};
pub use scale::not_scaled;
pub use scene_lock::SceneLock;
pub use store::{
    ChangesSince, CheckFailure, CheckSummary, CreateOptions, DiffResult, FnHook, HookOutcome,
    MovedEntry, MutateOptions, MutationResult, NoopHook, RenameOptions, RenameResult, SceneHook,
    SceneBatch, SceneOp, SceneStore, Variant, VariantDiff,
};
pub use writers::{FieldConflict, KeptRemoved, OUTSIDE, Superseded, SupersededNotice, UNNAMED};
