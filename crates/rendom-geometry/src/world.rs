//! What there is to be met, as plain data.

use bytemuck::{Pod, Zeroable};
use rendom_core::math::{Turn, Vec3};
use rendom_core::{ObjectId, PieceRest, Shape};
use rendom_gpu::{Buffer, Error, Result};
use rendom_shading::Stone;
use std::path::{Path, PathBuf};

/// Everything rays can meet during a film. Only the places of flying pieces and the field
/// change with time.
#[derive(Clone, Default)]
pub struct World<'a> {
    /// The pieces, object by object. The rows of all objects are counted on, in this order.
    pub pieces: Vec<Pieces<'a>>,
    /// Flat things: water, a floor.
    pub planes: Vec<Plane>,
    /// The distance field of the film.
    pub field: Option<Field>,
    /// The records of all pieces, joined in this order, if they lie on the card already.
    pub joined: Option<Buffer>,
}

/// Which rays meet a thing. Shadow rays meet what the camera sees directly, never what only a
/// mirror shows.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Seen {
    /// All.
    #[default]
    Both,
    /// The camera's and those towards lights, but no mirror's.
    Direct,
    /// Only those that a mirror sends.
    Mirror,
}

/// The camera's rays.
pub(crate) const CAMERA: u32 = 1;
/// Rays that a mirror sends.
pub(crate) const MIRROR: u32 = 2;
/// Rays towards lights.
pub(crate) const SHADOW: u32 = 4;
/// Rays that look for light and make no picture: from a dull surface.
pub(crate) const LIGHT: u32 = 8;

impl Seen {
    /// The mask of the hardware: a ray passes by what has not its bit.
    pub(crate) const fn bits(self, casts: bool) -> u32 {
        let eyes = match self {
            Self::Both => CAMERA | MIRROR,
            Self::Direct => CAMERA,
            Self::Mirror => MIRROR,
        };
        // what only a mirror shows casts no shadow; what no mirror shows gives nothing to the light of a dull face
        let light = match self {
            Self::Both => SHADOW | LIGHT,
            Self::Direct => SHADOW,
            Self::Mirror => LIGHT,
        };
        if casts { eyes | light } else { eyes }
    }
}

/// The pieces of one object in the order of its table.
#[derive(Debug, Clone, Copy)]
pub struct Pieces<'a> {
    /// From `Table::pieces`.
    pub rest: &'a [PieceRest],
    /// The stone whose bevels, chips and relief they carry, set into their boxes. `None`: plain
    /// boxes. Give the look of the object the same values.
    pub stone: Option<Stone>,
    /// Which rays meet them.
    pub seen: Seen,
    /// Does light notice them? `false`: neither shadow rays nor those from dull surfaces meet them.
    pub casts: bool,
    /// Those of them that are no boxes.
    pub shapes: Shapes<'a>,
}

/// Which body fills the box of each piece of an object. Without any, all are boxes.
#[derive(Debug, Clone, Copy, Default)]
pub struct Shapes<'a> {
    /// For each piece 0, a box, or the number of its shape in `list`, counted from 1: the column `shape` of its table.
    /// Empty: all are boxes.
    pub of: &'a [u32],
    /// The shapes. Many pieces may share one.
    pub list: &'a [Shape],
    /// Each piece of the object is these words, which fill its box. Then `of` and `list` are empty.
    pub letters: Option<Letters<'a>>,
}

/// Words as a solid body. In the box of the piece they are read along x, stand along z and are as deep as it is along y;
/// whoever reads them looks along +y.
#[derive(Debug, Clone, Copy)]
pub struct Letters<'a> {
    /// What cuts them out.
    pub layer: Layer<'a>,
    /// How far their edges are rounded, in metres. 0: sharp.
    pub bevel: f32,
}

/// Distances to the outline of a flat figure on a grid, in metres, below 0 inside.
#[derive(Debug, Clone, Copy)]
pub struct Layer<'a> {
    /// Columns and rows of the grid.
    pub size: [u32; 2],
    /// The borders of the grid: left, bottom, right, top.
    pub bounds: [f32; 4],
    /// The box of the figure in it, which fills that of the piece.
    pub ink: [f32; 4],
    /// Row by row from the top. The middle one of the first three keeps corners sharp, the last is the true distance.
    pub grid: &'a [[f32; 4]],
}

/// The flat top of an object's box. It is met from both sides, its normal points up.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct Plane {
    middle: Vec3,
    object: u32,
    turn: Turn,
    size: Vec3,
    seen: u32,
}

impl Plane {
    /// From the middle, turn and full size of the object's box.
    pub fn new(object: ObjectId, middle: Vec3, turn: Turn, size: Vec3) -> Self {
        Self {
            middle,
            object: object.0,
            turn,
            size,
            seen: Seen::Both.bits(true),
        }
    }

    /// The same plane for some rays only. `casts`: does light notice it, as in [`Pieces::casts`]?
    pub fn seen_by(self, seen: Seen, casts: bool) -> Self {
        Self {
            seen: seen.bits(casts),
            ..self
        }
    }
}

/// The film's distance field: a Slang file with `film_distance` (`film.slang` has the form).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Field {
    /// The file.
    pub file: PathBuf,
    /// Folders for what it imports, besides its own and that of `rendom-core`.
    pub folders: Vec<PathBuf>,
    /// Generated files it may import: name and text, such as `names.slang`.
    pub files: Vec<(String, String)>,
}

impl Field {
    /// A field that needs no other folder.
    pub fn new(file: impl AsRef<Path>) -> Self {
        Self {
            file: file.as_ref().into(),
            folders: Vec::new(),
            files: Vec::new(),
        }
    }
}

/// The most pieces of a world: a ray structure gives back 24 bits.
pub const MOST_PIECES: usize = 1 << 24;

pub(crate) fn refused<T>(code: &'static str, message: String, next: &str) -> Result<T> {
    Err(Error::new(code, message, next))
}

impl World<'_> {
    pub(crate) fn check(&self) -> Result<()> {
        let rows: usize = self.pieces.iter().map(|p| p.rest.len()).sum();
        if rows > MOST_PIECES {
            return refused(
                "geometry.too_many_pieces",
                format!("{rows} pieces; a world holds at most {MOST_PIECES}"),
                "Make fewer and larger pieces, or draw the smallest as points.",
            );
        }
        if let Some(joined) = &self.joined
            && joined.size() < (rows * size_of::<PieceRest>()) as u64
        {
            return refused(
                "geometry.joined",
                format!("'{}' is too small for {rows} pieces", joined.name()),
                "Join the tables of all objects in the order of World::pieces.",
            );
        }
        for (i, pieces) in self.pieces.iter().enumerate() {
            let shapes = pieces.shapes;
            if !shapes.of.is_empty() && shapes.of.len() != pieces.rest.len() {
                return refused(
                    "shape.length",
                    format!(
                        "object {i} has {} pieces, but {} numbers of shapes",
                        pieces.rest.len(),
                        shapes.of.len()
                    ),
                    "Give one number for each piece, 0 for a box, or none at all.",
                );
            }
            let missing = |n: &u32| *n as usize > shapes.list.len();
            if let Some(row) = shapes.of.iter().position(missing) {
                return refused(
                    "shape.unknown",
                    format!(
                        "piece {row} of object {i} names shape {}, the list has {}",
                        shapes.of[row],
                        shapes.list.len()
                    ),
                    "Shapes count from 1; 0 is a box.",
                );
            }
            let flat = |rest: &PieceRest| !rest.full_size.iter().all(|x| *x > 0.0);
            if let Some(row) = pieces.rest.iter().position(flat) {
                return refused(
                    "geometry.no_size",
                    format!("piece {row} of object {i} has no full size"),
                    "Make the records with Table::pieces, which checks them.",
                );
            }
        }
        for plane in &self.planes {
            let numbers = plane.middle.iter().chain(&plane.turn).chain(&plane.size);
            if !numbers.copied().all(f32::is_finite) || plane.size.iter().any(|x| *x < 0.0) {
                return refused(
                    "geometry.bad_plane",
                    format!("a plane with values no plane can have: {plane:?}"),
                    "Give middle, turn and size in finite numbers.",
                );
            }
        }
        Ok(())
    }
}
