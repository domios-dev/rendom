//! What there is to be met, as plain data.

use crate::Cut;
use bytemuck::{Pod, Zeroable};
use rendom_core::math::{Turn, Vec3};
use rendom_core::{ObjectId, PieceRest};
use rendom_gpu::{Error, Result};
use std::path::{Path, PathBuf};

/// Everything rays can meet during a film. Only the places of flying pieces and the field
/// change with time.
#[derive(Debug, Clone, Default)]
pub struct World<'a> {
    /// The pieces, object by object. The rows of all objects are counted on, in this order.
    pub pieces: Vec<Pieces<'a>>,
    /// Flat things: water, a floor.
    pub planes: Vec<Plane>,
    /// The distance field of the film.
    pub field: Option<Field>,
}

/// The pieces of one object in the order of its table.
#[derive(Debug, Clone, Copy)]
pub struct Pieces<'a> {
    /// From `Table::pieces`.
    pub rest: &'a [PieceRest],
    /// How their edges look.
    pub cut: Cut,
}

/// The flat top of an object's box. It is met from both sides, its normal points up.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct Plane {
    middle: Vec3,
    object: u32,
    turn: Turn,
    size: Vec3,
    unused: u32,
}

impl Plane {
    /// From the middle, turn and full size of the object's box.
    pub fn new(object: ObjectId, middle: Vec3, turn: Turn, size: Vec3) -> Self {
        Self {
            middle,
            object: object.0,
            turn,
            size,
            unused: 0,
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
}

impl Field {
    /// A field that needs no other folder.
    pub fn new(file: impl AsRef<Path>) -> Self {
        Self {
            file: file.as_ref().into(),
            folders: Vec::new(),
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
        for (i, pieces) in self.pieces.iter().enumerate() {
            let Cut {
                bevel, chip, chips, ..
            } = pieces.cut;
            if ![bevel, chip, chips]
                .iter()
                .all(|x| x.is_finite() && *x >= 0.0)
                || chips > 1.0
            {
                return refused(
                    "geometry.bad_cut",
                    format!("the cut of object {i} is {:?}", pieces.cut),
                    "Give bevel and chip in metres, 0 or more, and the share of chips from 0 to 1.",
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
