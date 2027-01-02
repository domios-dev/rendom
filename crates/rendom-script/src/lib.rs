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
#![cfg_attr(
    feature = "edit",
    doc = r#"
```
use rendom_script::{Source, edit_script};
use serde_json::json;

let scene = json!({"objects": [], "looks": {}});
let source = Source {
    file: "lamps.luau", api: 1,
    text: "scene.add('light.small', { name = 'lamp', at = {0, 0, 2} })",
};
assert_eq!(edit_script(&source, &scene).unwrap().len(), 1);
```
"#
)]

#[cfg(feature = "edit")]
mod edit;
mod film;
#[cfg(feature = "edit")]
mod space;
mod thing;
mod vm;

#[cfg(feature = "edit")]
pub use edit::{Edit, prepare_edit, prepare_edit_with_solver};
pub use film::film_script;
#[cfg(feature = "edit")]
use rendom_core::{Error, Strikes};
#[cfg(feature = "edit")]
use rendom_store::SceneOp;
#[cfg(feature = "edit")]
use serde_json::Value;
pub use vm::Vm;

/// Identifies changes to the execution rules in a cached performance.
pub fn direction_version() -> rendom_core::Digest {
    static VERSION: std::sync::OnceLock<rendom_core::Digest> = std::sync::OnceLock::new();
    *VERSION.get_or_init(|| {
        rendom_core::Digest::of_parts([
            ("film", include_bytes!("film.rs").as_slice()),
            ("vm", include_bytes!("vm.rs").as_slice()),
            ("thing", include_bytes!("thing.rs").as_slice()),
        ])
    })
}

/// The maximum size of a source file.
pub const MAX_FILE_BYTES: usize = vm::Work::FileBytes.limit();

/// Source text and the API version it asks to run.
pub struct Source<'a> {
    pub text: &'a str,
    pub file: &'a str,
    pub api: u32,
}

/// Evaluate an edit script and return its scene operations.
#[cfg(feature = "edit")]
pub fn edit_script(source: &Source<'_>, scene: &Value) -> Result<Vec<SceneOp>, Error> {
    prepare_edit(source, scene, &Strikes::default(), false).map(|edit| edit.ops)
}
