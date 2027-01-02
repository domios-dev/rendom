//! Turns authored acts into immutable performance rows.

mod feet;
mod float;
mod order;
mod pelvis;
mod play;
mod rows;
mod shoe;
mod steps;
mod stored;
mod swing;
mod walk;

pub use feet::Walker as WalkProfile;
pub use play::{Play, Span};
pub use rendom_scene::{
    DEFAULT_BODY_LEAD_DEG, DEFAULT_REAIM_LIMIT, DEFAULT_TOE_CLEARANCE_M, DEFAULT_TURN_RATE_DEG,
    MIN_CADENCE, WalkKnobs,
};
pub use steps::{FootstepState, StepInput, StepPlan, StepPose, WalkCheckpoint, WalkStep};
pub use stored::{Stored, freeze, home, open_frozen, perform_cached, perform_cached_with, preview, preview_with};
pub use walk::{Walk as WalkPath, WalkState};

use rendom_core::Error;
use rendom_scene::{Draft, Snapshot};
use rendom_solid::Solid;

/// Performs the scene's authored acts and finishes its film.
///
/// ```
/// # fn main() -> Result<(), rendom_core::Error> {
/// use rendom_act::perform;
/// use rendom_core::FilmTime;
/// use rendom_scene::{Draft, Scene, SceneId};
/// use rendom_solid::Solid;
/// use std::path::Path;
///
/// let scene = Scene::read("scene.json", include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/first/scene.json")))?;
/// let time = FilmTime::read("time.json", include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/first/time.json")))?;
/// let draft = Draft::new(SceneId::of(0, &scene, &time), scene, time, Path::new("."))?;
/// let solid = Solid::prepare_draft(&draft)?;
/// assert_eq!(perform(draft, &solid)?.strike("box.hit")?.seconds(), 1.0);
/// # Ok(()) }
/// ```
pub fn perform(draft: Draft, solid: &Solid) -> Result<Snapshot, Error> {
    require_authored(&draft)?;
    Play::new(draft, solid)?.finish()
}

fn require_authored(draft: &Draft) -> Result<(), Error> {
    if draft.scene().scripts.is_empty() {
        return Ok(());
    }
    Err(order::refused(
        "perform.scripts_pending",
        "this scene declares film scripts",
        "supply frozen rows or perform the scene with its declared film scripts",
    ))
}

#[cfg(test)]
mod tests;
