//! Joins the passes of a frame.
//!
//! [`Renderer`] draws, [`Quality`] says how well, [`FrameInputs`] recognises a finished frame.
//! Who moves, who answers rays and who lights is chosen in [`parts::Parts::simple`].

mod bake;
pub mod cache;
mod clay;
pub mod error;
mod fast;
pub mod field;
pub mod frame;
pub mod identity;
pub mod memory;
pub mod names;
pub mod pack_out;
pub mod parts;
pub mod picture;
pub mod pictures;
mod plan;
pub mod points;
pub mod quality;
pub mod renderer;
pub mod shaders;
pub mod simple;
mod uses;
pub mod values;
mod view;
mod views;
mod wake;

pub use cache::{Cache, CacheStats, MeshCacheCounts};
pub use fast::{FastLodStats, HiddenCounts};
pub use fast::light_grid::{
    ProposedZone, ZoneState, ZoneStatus, check_film_light_zones, check_light_zones, propose_light_zones,
};
pub use frame::Drawn;
pub use identity::{ENGINE, FilmIdentity, FrameInputs};
pub use pack_out::PictureOut;
pub use parts::{Film, Parts};
pub use picture::for_file;
pub use pictures::Pictures;
pub use plan::open_device;
pub use quality::{FileFormat, Quality, Way};
pub use renderer::{Experience, Renderer, Started};
pub use simple::geometry::{with_moment_ticks, with_simulation_reference};
pub use view::View;
