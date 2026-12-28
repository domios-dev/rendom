//! What there is to be met, as plain data.

use crate::forms::FormKind;
use bytemuck::{Pod, Zeroable};
use rendom_core::math::{Turn, Vec3};
use rendom_core::{Digest, ObjectId, PieceRest, Shape};
use rendom_gpu::{Buffer, Error, Result};
use rendom_shading::Stone;
use std::path::{Path, PathBuf};

/// Everything rays can meet during a film. Only the places of flying pieces and the field
/// change with time.
#[derive(Clone, Default)]
pub struct World<'a> {
    /// The pieces, object by object. The rows of all objects are counted on, in this order.
    pub pieces: Vec<Pieces<'a>>,
    /// What is copied, each stored once. [`Copies::of`] counts them.
    pub models: Vec<Model<'a>>,
    /// Flat things: water, a floor.
    pub planes: Vec<Plane>,
    /// The distance field of the film.
    pub field: Option<Field>,
    /// The kinds of named shapes that [`Form::kind`] counts. The passes are compiled for these.
    pub forms: Vec<FormKind>,
    /// Some look asks which triangle of a mesh a ray has met, for the colours and pictures of its file.
    pub skins: bool,
    /// Build and cache Cluster-LOD meshlet hierarchies for heavy static meshes (`>= 16,384` tris)
    /// used by `Way::Fast` hardware rasterization. Leave `false` for `Way::Full` / `Way::Clay`.
    pub meshlets: bool,
    /// Optional engine-versioned directory for prepared meshlet hierarchies.
    pub meshlet_cache: Option<&'a Path>,
    /// The records of all pieces, joined in this order, and behind them those of all bodies of the models in theirs, if
    /// they lie on the card already.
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
    /// These are no pieces but copies of models: `full_size` is a box around the zero of the model.
    pub copies: Option<Copies<'a>>,
}

/// Bodies that are stored once and stand wherever a copy of them stands.
#[derive(Debug, Clone, Default)]
pub struct Model<'a> {
    /// Its bodies, object by object, with places from the zero of the model. Only `rest`, `stone` and `shapes` count: they
    /// neither move nor choose who sees them.
    pub pieces: Vec<Pieces<'a>>,
}

/// What the rows of an object copy, and how.
#[derive(Debug, Clone, Copy)]
pub struct Copies<'a> {
    /// For each variant the number of its model in [`World::models`].
    pub of: &'a [usize],
    /// For each copy the number of its variant. Empty: all have the first.
    pub variant: &'a [u32],
    /// How large it is; 1 is the size of the model. Empty: 1.
    pub scale: &'a [f32],
    /// Metres sideways, x and y, for each metre of height. Empty: upright.
    pub lean: &'a [Vec3],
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
    /// Each piece of the object has this named shape. Then `of`, `list` and `letters` are empty.
    pub form: Option<Form<'a>>,
    /// Each piece of the object is this mesh, which fills its box. Then all others are empty. Pieces with the same
    /// mesh, by address or `mesh_key`, share it on the card. In a model it has to be the only body.
    pub mesh: Option<&'a rendom_mesh::Mesh>,
    /// Optional content digest for caching GPU mesh buffers and compacted static BLASes across redraws.
    pub mesh_key: Option<Digest>,
    /// Optional colour-variant tag (e.g. clay corner colouring vs full) combined with `mesh_key` for buffer caching.
    pub mesh_colour_key: u64,
}

/// A named shape with its values. It fills the box of the piece; what sticks out is cut off.
#[derive(Debug, Clone, Copy)]
pub struct Form<'a> {
    /// Its number in [`World::forms`].
    pub kind: usize,
    /// One for each value of the shape, from `rendom_kit::Shape::values_of`.
    pub values: &'a [f32],
    /// One for each layer the shape reads, in the order of `rendom_kit::Shape::layers`.
    pub layers: &'a [Numbers<'a>],
}

/// A grid of numbers that a named shape reads: `Numbers` of `rendom/kit/numbers.slang`. Equal ones are stored once.
#[derive(Debug, Clone, Copy)]
pub struct Numbers<'a> {
    /// Cells across and down.
    pub count: [u32; 2],
    /// Its cells, rows from the top.
    pub cells: &'a [[f32; 4]],
    /// What the shape sees as 0 to 1: left, bottom, right, top, as shares of the grid.
    pub part: [f32; 4],
    /// How many metres wide that is, for words; else 1.
    pub wide: f32,
}

impl Numbers<'_> {
    pub(crate) fn is_good(&self) -> bool {
        let [across, down] = self.count.map(|n| n as usize);
        across * down > 0 && across * down == self.cells.len()
    }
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
    /// Object IDs that a rendered field can hit. Sampling a standalone function uses no mask.
    pub live_objects: Option<Vec<u32>>,
}

impl Field {
    /// A field that needs no other folder.
    pub fn new(file: impl AsRef<Path>) -> Self {
        Self {
            file: file.as_ref().into(),
            folders: Vec::new(),
            files: Vec::new(),
            live_objects: None,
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
        let bodies: usize = self
            .models
            .iter()
            .flat_map(|model| &model.pieces)
            .map(|p| p.rest.len())
            .sum();
        if let Some(joined) = &self.joined
            && joined.size() < ((rows + bodies) * size_of::<PieceRest>()) as u64
        {
            return refused(
                "geometry.joined",
                format!("'{}' is too small for {rows} pieces", joined.name()),
                "Join the tables of all objects in the order of World::pieces.",
            );
        }
        for (i, model) in self.models.iter().enumerate() {
            let bodies = || model.pieces.iter().flat_map(|p| p.rest);
            let flat = |rest: &PieceRest| !rest.full_size.iter().all(|x| *x > 0.0);
            if bodies().next().is_none() || bodies().any(flat) {
                return refused(
                    "geometry.model",
                    format!("model {i} has no bodies, or one without size"),
                    "Give each model at least one body, and each body a full size.",
                );
            }
        }
        for (i, model) in self.models.iter().enumerate() {
            let bodies: usize = model.pieces.iter().map(|p| p.rest.len()).sum();
            if bodies != 1 && model.pieces.iter().any(|p| p.shapes.mesh.is_some()) {
                return refused(
                    "geometry.model",
                    format!("model {i} holds a mesh beside other bodies"),
                    "Give the mesh a model of its own.",
                );
            }
        }
        let of_models = self.models.iter().flat_map(|model| &model.pieces);
        for (i, pieces) in self.pieces.iter().chain(of_models).enumerate() {
            if let Some(copies) = &pieces.copies {
                let rows = pieces.rest.len();
                let fits = |len: usize| len == 0 || len == rows;
                let known = |n: &u32| {
                    let model = copies.of.get(*n as usize);
                    model.is_some_and(|model| *model < self.models.len())
                };
                if !fits(copies.variant.len())
                    || !fits(copies.scale.len())
                    || !fits(copies.lean.len())
                    || !known(&0)
                    || !copies.variant.iter().all(known)
                {
                    return refused(
                        "geometry.copies",
                        format!(
                            "the copies of object {i} name a model that is not there, or have too few values"
                        ),
                        "Give variant, scale and lean one value for each copy or none at all; variants count from 0.",
                    );
                }
            }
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
