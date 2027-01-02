//! Light, fog, water, sampling and finish of a frame.
//!
//! This crate writes rays and reads what they have met. It never traces: the geometry comes in as [`Rays`].
//!
//! ```no_run
//! # use rendom_look::*;
//! # fn frame(compile: Compile, film: Film, state: &rendom_scene::FrameState,
//! #   geometry: &impl Rays, rest: &rendom_gpu::Buffer) -> Result<(), rendom_core::Error> {
//! let look = Look::new(film, compile)?;                          // once for a film
//! let mut g = rendom_graph::Graph::new("frame 40");
//! let sums = look.sums(&mut g, [1080, 1920], 64, state)?;
//! let rest = g.buffer(rest);
//! for sample in 0..sums.rounds() {
//!     let moment = Moment { state, hanging_lights: None, tick: 80_750, frame: 40, sample, size: [1080, 1920], pieces: &[], pictures: Default::default() };
//!     let seen = look.sample(&mut g, &moment, rest, sums, geometry)?;   // light of this sample
//!     look.add(&mut g, &seen, sums, &moment)?;
//! }
//! let done = look.finish(&mut g, sums, state, [1080, 1920], sums.rounds(), 40)?;  // done.picture: 0 to 1, as a PNG holds it
//! # Ok(()) }
//! ```
//!
//! - **Values.** Every material, light and fog is a block of numbers in the scene (`looks`). [`table`] lists them all.
//!   They lie in buffers, so a changed value needs no compile: [`Look::update`].
//! - **Moving values.** A track named `<look>.<value>` replaces that value at every moment.
//! - **Panes are lights.** Each piece with a `material.pane` is also a small light, as bright as it looks.
//! - **Styles** draw the finished picture anew, as ink and wash or as a print: [`styles`].
//! - **Shaders of the film** replace the surface of a look or the light, or add to the air.
mod aim;
mod bake;
mod clusters;
mod kinds;
mod ground;
mod look;
mod screen;
mod shapes;
mod world_strokes;
pub mod speed;
pub mod styles;

pub use aim::{Aimed, aimed, key_way};
pub use bake::first_cells;
pub use kinds::{authored_track_warnings, block as look_block};
pub use kinds::{
    DUST, Dust, KINDS, LookKind, SCREEN, Volume, check, dust_of, flat_colour, is_volume_kind,
    knobs, nearest, table, volume_of,
};
pub use screen::{PictureAt, Pictures};
pub use look::has_shafts;
pub use look::{
    BAKE_SAMPLES, Baked, BakedCells, Between, Compile, DETAIL_ROWS, FastStage, FastSurfaceSpec, Film, Finished,
    Lights, Look, LookFrame, MEMORY_BYTES, Memory, MeshSkins, Module, Moment, Names, Numbers, Rays, Seen, Sums,
    asks_for_skins, bake_size, dawn_track, inherits_fog_wind, uses_fog_grid, uses_volumetric_air,
    wants_bake, with_library,
};

/// The folder with this crate's shaders.
/// `rendom_shader` knows this name; the files lie in the program.
pub const SLANG_FOLDER: &str = "<rendom>/look";
