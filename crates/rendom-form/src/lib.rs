//! Turns a distance function into triangles, once, so that nobody pays for the function again.
//!
//! ```
//! use rendom_form::{Options, Said, bake};
//! // a ball of 1 m
//! let mut ball = |places: &[[f32; 3]]| {
//!     let far = |p: &[f32; 3]| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - 1.0;
//!     Ok(places.iter().map(|p| Said { distance: far(p), ours: true }).collect())
//! };
//! let options = Options::new(0.1);
//! let baked = bake(&mut ball, [[-1.2; 3], [1.2; 3]], &options, &mut |_| {}).unwrap();
//! assert!(baked.mesh.open_edges() == 0 && baked.error.largest < 0.03);
//! ```
//!
//! - **The function** answers for many places at once ([`Form`]): metres to its surface, never more than the truth and below
//!   0 inside, and whether the nearest thing there is the one that is wanted. So one thing of a film's common function comes
//!   out alone, and closed, also where it touches another.
//! - **The surface** is found where the sign changes along the edges of a grid, and one corner is set for each piece of
//!   surface in a cell, where the planes of these places meet (dual contouring, Ju et al. 2002; one corner for each piece
//!   of surface: Nielson 2004, both from the papers). So an edge between two cut faces stays sharp.
//! - **Few triangles**: corners are taken away as long as the surface moves by less than [`Options::keep`] (meshoptimizer,
//!   MIT, used as a library).
//! - **The error is measured**, not guessed: from random places on the triangles to the function, and from random places on
//!   the function to the triangles, which finds what is thinner than a cell and was lost.

mod contour;
mod glb;
mod many;
mod measure;
mod mesh;
mod octree;
mod seams;

pub use contour::Surface;
pub use glb::{Extras, GlbWriter, write_glb, write_rigid_glb};
pub use many::{Forms, bake_all};
pub use measure::Measured;
pub use mesh::Mesh;
pub use octree::{View, nearest_of, want_of};

use rendom_core::Error;
use rendom_core::math::Vec3;

/// What a function says of a place.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Said {
    /// Metres to the nearest surface, never more than the truth, below 0 inside.
    pub distance: f32,
    /// The nearest thing is the one that is baked.
    pub ours: bool,
}

/// A distance function that is asked for many places at once.
pub trait Form {
    /// One answer for each place.
    fn ask(&mut self, places: &[Vec3]) -> Result<Vec<Said>, Error>;
}

impl<F: FnMut(&[Vec3]) -> Result<Vec<Said>, Error>> Form for F {
    fn ask(&mut self, places: &[Vec3]) -> Result<Vec<Said>, Error> {
        self(places)
    }
}

/// This process works on no more than so many cores where a step is shared between them. Only the first word counts.
pub fn hold_to_cores(count: usize) {
    // somebody was first: that is no harm
    let _ = rayon::ThreadPoolBuilder::new().num_threads(count).build_global();
}

/// Asks a function that is cheap enough for the processor, on all its cores.
pub fn in_parallel(places: &[Vec3], say: impl Fn(&Vec3) -> Said + Send + Sync) -> Vec<Said> {
    use rayon::prelude::*;
    places.par_iter().with_min_len(256).map(say).collect()
}

/// How fine a form is baked.
#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    /// Side of a cell in metres (or finest floor when `views` is non-empty). What is thinner than that may be lost; the measure tells.
    pub cell: f32,
    /// Side of a cell where a wall or a gap is thinner than one and a half cells: an eighth of `cell` at the least, taken as a
    /// half, a quarter or an eighth of it.
    pub fine: f32,
    /// Coarsest cell size in metres when `views` is non-empty.
    pub max_cell: f32,
    /// Camera views for adaptive sizing (`--for SCENE`). Empty: uniform `cell` / `fine` grid.
    pub views: Vec<View>,
    /// How far the surface may move to save triangles, in metres. 0 keeps all. Beside a rounded edge small cells are taken
    /// where it lies farther off.
    pub keep: f32,
    /// How far a normal may turn for that, in degrees.
    pub turn: f32,
    /// Random places in each direction for the measure of the error.
    pub probes: usize,
}

impl Options {
    /// A cell, and a tenth of it and four degrees to save triangles.
    pub fn new(cell: f32) -> Self {
        Self { cell, fine: 0.25 * cell, max_cell: 2.048, views: Vec::new(), keep: 0.1 * cell, turn: 4.0, probes: 40_000 }
    }
}

/// A form as triangles.
#[derive(Debug, Clone)]
pub struct Baked {
    /// Its triangles.
    pub mesh: Mesh,
    /// How far they lie from the function.
    pub error: Measured,
    /// Triangles before corners were taken away.
    pub before: usize,
    /// Places the function was asked for.
    pub asked: u64,
}

/// Gives colours to places on the surface, each with its normal.
pub type Painter<'a> = &'a mut dyn FnMut(&[(Vec3, Vec3)]) -> Result<Vec<Vec3>, Error>;

/// Gives `pattern_point` from the distance function at places on or just inside the surface.
pub type Patterner<'a> = &'a mut dyn FnMut(&[Vec3]) -> Result<Vec<Vec3>, Error>;

/// Counts, and holds the thing inside its box.
struct Boxed<'a> {
    form: &'a mut dyn Form,
    space: [Vec3; 2],
    asked: u64,
}

impl Form for Boxed<'_> {
    fn ask(&mut self, places: &[Vec3]) -> Result<Vec<Said>, Error> {
        if places.is_empty() {
            return Ok(Vec::new());
        }
        self.asked += places.len() as u64;
        let mut said = self.form.ask(places)?;
        let [low, high] = self.space;
        for (one, place) in said.iter_mut().zip(places) {
            one.ours &= (0..3).all(|i| place[i] >= low[i] && place[i] <= high[i]);
            // what is no number is no surface
            if !one.distance.is_finite() {
                *one = Said { distance: f32::MAX, ours: false };
            }
        }
        Ok(said)
    }
}

/// Bakes what lies in the box `space`, lowest and highest corner. `tell` hears of each step.
pub fn bake(form: &mut dyn Form, space: [Vec3; 2], options: &Options, tell: &mut dyn FnMut(&str)) -> Result<Baked, Error> {
    bake_painted(form, None, space, options, tell)
}

/// The same with a colour for each corner. Where colours meet, triangles stay as small as the border between them needs, but
/// no smaller than a cell.
pub fn bake_painted(
    form: &mut dyn Form,
    painter: Option<Painter>,
    space: [Vec3; 2],
    options: &Options,
    tell: &mut dyn FnMut(&str),
) -> Result<Baked, Error> {
    bake_with(form, painter, None, space, options, tell)
}

/// The same with optional vertex colours and optional `pattern_point` (`--pattern`).
/// Jumps in `pattern_point` split vertices like a crease and are never averaged.
pub fn bake_with(
    form: &mut dyn Form,
    painter: Option<Painter>,
    mut pattern: Option<Patterner>,
    space: [Vec3; 2],
    options: &Options,
    tell: &mut dyn FnMut(&str),
) -> Result<Baked, Error> {
    let mut form = Boxed { form, space, asked: 0 };
    let mut surface = if options.views.is_empty() {
        contour::contour(&mut form, space, options.cell, options.fine, options.keep, tell)?
    } else {
        octree::contour_adaptive(&mut form, space, &options.views, options.cell, options.fine, options.max_cell, tell)?
    };
    let before = surface.corners.len();
    if let Some(ask) = &mut pattern {
        seams::split(&mut surface, *ask)?;
    }
    let mut full = mesh::with_normals(&mut form, &surface, pattern, options.cell)?;
    if let Some(painter) = painter {
        let places: Vec<(Vec3, Vec3)> = full.places.iter().copied().zip(full.normals.iter().copied()).collect();
        full.colours = painter(&places)?;
    }
    let mesh = mesh::fewer(&full, options.keep, options.turn, surface.fine);
    tell(&format!("{before} triangles, {} after flat places were joined", mesh.corners.len()));
    let error = measure::measure(&mut form, &mesh, &surface, options)?;
    Ok(Baked { mesh, error, before, asked: form.asked })
}
