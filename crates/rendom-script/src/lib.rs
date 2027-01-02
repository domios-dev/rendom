//! Runs scene scripts with a bounded Luau environment.
//!
//! Edit scripts run in two fresh VMs and their operations must agree before the
//! caller can write them. Agreement catches many mismatches across runs.
//! Each run also bounds the operations and value data accumulated outside its VM.
//!
//! The extra time limit for untrusted scripts is checked at VM checkpoints and
//! on return. An uninterrupted native call cannot be cut in the middle.
//! String patterns and table concatenation are unavailable, and string
//! repetition is limited to 1 MiB per call.
//!
//! ```
//! use rendom_script::{Source, edit_script};
//! use serde_json::json;
//!
//! let scene = json!({"objects": [], "looks": {}});
//! let source = Source {
//!     file: "lamps.luau", api: 1,
//!     text: "scene.add('light.small', { name = 'lamp', at = {0, 0, 2} })",
//! };
//! assert_eq!(edit_script(&source, &scene).unwrap().len(), 1);
//! ```

mod edit;
mod space;
mod vm;

pub use edit::{Edit, prepare_edit, prepare_edit_with_solver};
use rendom_core::{Error, Strikes};
use rendom_store::SceneOp;
use serde_json::Value;

/// The maximum size of a source file.
pub const MAX_FILE_BYTES: usize = vm::Work::FileBytes.limit();

/// Source text and the API version it asks to run.
pub struct Source<'a> {
    pub text: &'a str,
    pub file: &'a str,
    pub api: u32,
}

/// Evaluate an edit script and return its scene operations.
pub fn edit_script(source: &Source<'_>, scene: &Value) -> Result<Vec<SceneOp>, Error> {
    prepare_edit(source, scene, &Strikes::default(), false).map(|edit| edit.ops)
}
