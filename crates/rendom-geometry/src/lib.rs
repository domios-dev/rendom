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
//! let mut now = geometry.frame(&mut g, landed)?;                     // landed rows of each object
//! let (rays, hits) = (g.buffer(camera_rays), g.temp_buffer("hits", 1080 * 1920 * HIT_BYTES));
//! let pieces = g.temp_buffer("pieces now", 48 * geometry.rows() as u64);
//! g.upload(pieces, places);                                          // or a pass of rendom-motion
//! now.sample(&mut g, Some(pieces), Moment { tick: Tick(80_750), frame: 40, field: EVERYWHERE, pixel: 3e-4, values: None, lean: None })?;
//! now.trace(&mut g, rays, hits, [1080, 1920], false);                   // Ray -> Hit
//! let hits = g.read_back(hits);
//! now.end(&mut g);
//! let frame = runner.start(g)?;
//! let done = runner.finish(frame)?;
//! let counts = geometry.finish(&done, now)?;                         // the marches that ran out of steps
//! # let _ = (hits, counts); Ok(()) }
//! ```
//!
//! - **Pieces** are instances of one box, built anew for each sample. Landed ones lie in a second structure, which is
//!   built only when the landed rows change.
//! - **Relief.** Near the camera a ray goes on inside the box, along the bevels, chips and relief of `rendom-shading`,
//!   so outlines and shadows show them. It fades in from one to two pixels of depth; farther away the box is all.
//!   `Hit::normal` holds bevels and chips but not the finer relief: a look of stone adds that itself.
//! - **Shapes.** A piece may be another convex body than a box ([`Shapes`]). The ray structures hold its box all the
//!   same; only a ray that enters it asks for the planes of the body, its bevels and broken corners. Relief finer than a
//!   pixel is not walked along but left to the look; it fades, so it does not jump when the camera comes near. A film
//!   without shapes is compiled without a line of that.
//! - **Letters.** A piece may be words, cut out of its box by a layer of distances ([`Letters`]). A ray that enters the
//!   box walks along the layer. Words are not convex: a ray that has left one letter may meet the next.
//! - **Named shapes.** A piece may have a distance function by name ([`Form`]), of `rendom-kit` or of the film. Each has
//!   its own box, values and seed; only another set of kinds ([`World::forms`]) compiles anew.
//! - **Meshes.** A piece may be a mesh of triangles ([`Shapes::mesh`]), scaled into its box. The hardware meets it alone, no
//!   shader is asked; equal ones are stored once. It is seen from both sides, so nothing ever comes out of a mesh.
//! - **In and out.** `Hit::leaves` tells whether the ray came out of a solid. [`Now::trace_on`] goes on through a surface,
//!   or back into the body from inside: a ray through a pane meets two borders, through two panes that touch four.
//! - **The field** is marched until its sign changes, so a hit is a place where the surface was passed.
//! - **New rays** from a hit start at `leaveHit` (`import start;` from [`SLANG_FOLDER`]).
//! - **Seen.** An object may be met by the camera's rays only or by a mirror's only ([`Seen`]); shadow rays never meet
//!   what only a mirror shows.
//! - **Shadows** ([`Now::shadow`]) take any list of rays and know no lights.
//! - A ray that starts inside a stone or a field finds the way out. The normal always points out of the solid.
mod bodies;
mod cache;
mod copies;
pub mod foliage;
mod forms;
mod geometry;
mod layers;
mod letters;
mod meshes;
mod stone;
pub mod water;
mod world;

pub use cache::{GeometryCache, GeometryCacheStats, load_prepared, save_prepared};
pub use foliage::{FoliageWindFrame, FoliageWindSource, FoliageWindState};
pub use geometry::WireCamera;
pub use geometry::{
    Compile, CopyRowInfo, Counts, EVERYWHERE, Geometry, HIT_BYTES, Moment, Now, PIECE_BYTES,
    RAY_BYTES, RasterData, RasterGatherCache, RasterInstancedMeshDraw, RasterMeshDraw, RasterMeshletData, with_field,
};
pub use forms::FormKind;
pub use layers::{Layers, Next, View, Wanted};
pub use stone::stone_of;
pub use world::{
    Copies, Field, Form, Layer, Letters, MOST_PIECES, Model, Numbers, Pieces, Plane, Seen, Shapes, World,
};

/// The folder with this crate's shaders; `start.slang` is for others, too.
/// `rendom_shader` knows this name; the files lie in the program.
pub const SLANG_FOLDER: &str = "<rendom>/geometry";
