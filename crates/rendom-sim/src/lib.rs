//! Simulation with a history: pieces fall, collide and pile up.
//!
//! It is calculated once, by `rendom bake`, and stored beside the scene in `baked/<name>/`. A frame
//! only reads it, so each frame can be drawn alone, in any order, on any machine that has the folder.
//!
//! - [`plan`]: what is simulated, read from the scene as plain values at the moment it begins. Camera,
//!   light and looks are not among them.
//! - [`grid`]: the film's distance field as numbers, sampled once.
//! - [`stored`]: the manifest, and [`open`], the one place that says whether a stored result belongs to
//!   a scene. It refuses a missing, damaged or outdated one.
//! - [`bake()`] and the solver, only with the feature `solver`.
//!
//! A simulation is stored in stretches of one second. Each has a digest of all before it, so a longer
//! simulation keeps its beginning, and one that was interrupted goes on where it was.

#[cfg(feature = "solver")]
mod bake;
pub mod grid;
pub mod plan;
#[cfg(feature = "solver")]
mod solver;
#[cfg(feature = "solver")]
mod mortar;
pub mod stored;

#[cfg(feature = "solver")]
pub use bake::{Outcome, Said, bake, estimate};
pub use grid::Distances;
pub use plan::{Simulation, simulations};
pub use stored::{Bake, Baked, Hits, open, open_as_it_is};

/// Raise it when the solver, or a value it is run with, gives other places for the same start. A
/// test holds the places of a small pile and fails when this was forgotten.
pub const SOLVER: &str = "rendom-sim 3, rapier 0.36.1";
/// Ticks from one stored frame to the next: 48 a second.
pub const STEP: i64 = 1_000;
/// Ticks of a stretch.
pub const STRETCH: i64 = 48 * STEP;
/// The longest simulation nobody gave a length.
pub const LONGEST: i64 = 20 * STRETCH;
