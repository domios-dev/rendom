//! What does this ray meet at this moment? One answer for a stone, a plane and a raymarched world.
//!
//! ```no_run
//! use rendom_core::Tick;
//! use rendom_geometry::*;
//! # fn frame(gpu: &rendom_gpu::Device, kernels: &mut rendom_graph::Kernels, runner: &mut rendom_graph::Runner,
//! #   world: World, landed: &[usize], places: &[rendom_core::PieceNow], camera_rays: &rendom_gpu::Buffer) -> rendom_gpu::Result<()> {
//! let mut geometry = Geometry::new(gpu, kernels, &world)?;           // once for a film
//!
//! let mut g = rendom_graph::Graph::new("frame 40");
//! let mut now = geometry.frame(&mut g, kernels, landed)?;            // landed rows of each object
//! let (rays, hits) = (g.buffer(camera_rays), g.temp_buffer("hits", 1080 * 1920 * HIT_BYTES));
//! let pieces = g.temp_buffer("pieces now", 48 * geometry.rows() as u64);
//! g.upload(pieces, places);                                          // or a pass of rendom-motion
//! now.sample(&mut g, Some(pieces), Moment { tick: Tick(80_750), frame: 40, field: EVERYWHERE })?;
//! now.trace(&mut g, rays, hits, [1080, 1920]);                       // Ray -> Hit
//! let hits = g.read_back(hits);
//! now.end(&mut g);
//! let frame = runner.start(g)?;
//! let done = runner.finish(frame)?;
//! let counts = geometry.finish(&done, now)?;                         // the marches that ran out of steps
//! # let _ = (hits, counts); Ok(()) }
//! ```
//!
//! - **Pieces** are instances of one box, built anew for each sample. Landed ones lie in a second structure, which is
//!   built only when the landed rows change. Their bevels and chips ([`Cut`]) are real shape, not only shading.
//! - **The field** is marched until its sign changes, so a hit is a place where the surface was passed.
//! - **New rays** from a hit start at `leaveHit` (`import start;` from [`SLANG_FOLDER`]).
//! - **Shadows** ([`Now::shadow`]) take any list of rays and know neither pixels nor lights.
//! - A ray that starts inside a stone or a field finds the way out. The normal always points out of the solid.
mod cut;
mod geometry;
mod layers;
mod world;

pub use cut::{Cut, RANDOM, Scoop, Side};
pub use geometry::{Counts, EVERYWHERE, Geometry, HIT_BYTES, Moment, Now, PIECE_BYTES, RAY_BYTES};
pub use layers::{Layers, Next, View, Wanted};
pub use world::{Field, MOST_PIECES, Pieces, Plane, World};

/// The folder with this crate's shaders; `start.slang` and `cut.slang` are for others, too.
pub const SLANG_FOLDER: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/slang");
