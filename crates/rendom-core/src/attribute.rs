//! Named, typed values for each piece or point.
//!
//! On the processor each attribute is one column. For the card the built-in ones are packed
//! into the records of [`crate::piece`]; each one a film adds goes there as its own buffer.

use crate::error::{Error, Failure};
use crate::math::{Turn, UPRIGHT, Vec3, is_turn};
use crate::name::{Name, ObjectId};
use crate::piece::{PieceRest, PointRest, pattern_offset};
use crate::random;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// The type of one value. All are made of 4 byte words, on the card without gaps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// Whole number: ids, seeds, bits.
    U32,
    /// Whole number with sign: ticks.
    I32,
    /// Number.
    F32,
    /// Place, direction, size or colour.
    Vec3,
    /// Four numbers.
    Vec4,
    /// Unit quaternion; between two moments it is turned, not mixed.
    Turn,
}

impl Kind {
    /// Bytes of one value.
    pub const fn bytes(self) -> usize {
        match self {
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::Vec3 => 12,
            Self::Vec4 | Self::Turn => 16,
        }
    }
}

/// The values of one attribute, one for each element.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[allow(missing_docs)]
pub enum Column {
    U32(Vec<u32>),
    I32(Vec<i32>),
    F32(Vec<f32>),
    Vec3(Vec<Vec3>),
    Vec4(Vec<[f32; 4]>),
    Turn(Vec<Turn>),
}

impl Column {
    /// The type of the values.
    pub fn kind(&self) -> Kind {
        match self {
            Self::U32(_) => Kind::U32,
            Self::I32(_) => Kind::I32,
            Self::F32(_) => Kind::F32,
            Self::Vec3(_) => Kind::Vec3,
            Self::Vec4(_) => Kind::Vec4,
            Self::Turn(_) => Kind::Turn,
        }
    }

    /// Number of values.
    pub fn rows(&self) -> usize {
        self.bytes().len() / self.kind().bytes()
    }

    /// The values as they go into a file or a buffer.
    pub fn bytes(&self) -> &[u8] {
        match self {
            Self::U32(v) => bytemuck::cast_slice(v),
            Self::I32(v) => bytemuck::cast_slice(v),
            Self::F32(v) => bytemuck::cast_slice(v),
            Self::Vec3(v) => bytemuck::cast_slice(v),
            Self::Vec4(v) | Self::Turn(v) => bytemuck::cast_slice(v),
        }
    }

    /// The values back from [`Column::bytes`]. `None` if the length does not fit.
    pub fn from_bytes(kind: Kind, bytes: &[u8]) -> Option<Self> {
        fn read<T: bytemuck::AnyBitPattern>(bytes: &[u8]) -> Option<Vec<T>> {
            let values = bytes.chunks_exact(size_of::<T>());
            values
                .remainder()
                .is_empty()
                .then(|| values.map(bytemuck::pod_read_unaligned).collect())
        }
        Some(match kind {
            Kind::U32 => Self::U32(read(bytes)?),
            Kind::I32 => Self::I32(read(bytes)?),
            Kind::F32 => Self::F32(read(bytes)?),
            Kind::Vec3 => Self::Vec3(read(bytes)?),
            Kind::Vec4 => Self::Vec4(read(bytes)?),
            Kind::Turn => Self::Turn(read(bytes)?),
        })
    }
}

/// Attributes of a piece that the engine knows and that never change. An operator that wants
/// to write one of them is refused.
pub const PIECE_STATIC: &[(&str, Kind)] = &[
    ("id", Kind::U32),
    ("object", Kind::U32),
    ("seed", Kind::U32),
    ("birth", Kind::I32),
    ("group", Kind::U32),
    ("colour", Kind::Vec3),
    ("rest_place", Kind::Vec3),
    ("rest_turn", Kind::Turn),
    ("full_size", Kind::Vec3),
    ("anchor_place", Kind::Vec3),
    ("anchor_turn", Kind::Turn),
    ("pattern_offset", Kind::Vec3),
    ("arrive", Kind::I32),
    ("shape", Kind::U32),
];

/// Attributes of a copy of a model beside those of a piece. In a table of pieces these names are free for the film.
pub const COPY_STATIC: &[(&str, Kind)] = &[
    ("variant", Kind::U32),
    ("scale", Kind::F32),
    ("lean", Kind::Vec3),
];

/// What a table of copies must not hold, because the model says it.
const OF_THE_MODEL: [&str; 4] = ["full_size", "shape", "anchor_place", "anchor_turn"];

/// Attributes of a piece that operators write anew for each time sample.
pub const PIECE_MOVING: &[(&str, Kind)] = &[
    ("place", Kind::Vec3),
    ("turn", Kind::Turn),
    ("size", Kind::Vec3),
];

/// Attributes of a point that never change.
pub const POINT_STATIC: &[(&str, Kind)] = &[
    ("id", Kind::U32),
    ("object", Kind::U32),
    ("seed", Kind::U32),
    ("birth", Kind::I32),
    ("group", Kind::U32),
    ("colour", Kind::Vec3),
    ("rest_place", Kind::Vec3),
    ("rest_radius", Kind::F32),
];

/// Attributes of a point that operators write anew for each time sample.
pub const POINT_MOVING: &[(&str, Kind)] = &[("place", Kind::Vec3), ("radius", Kind::F32)];

/// The static attributes of the pieces or points of one object. One row is one element.
///
/// The rows of pieces are sorted by `arrive`, so the landed ones are always the first so many.
/// Therefore a row is not a name: only `id` is.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Table {
    /// The columns by name.
    pub columns: BTreeMap<Name, Column>,
}

fn refused(code: &str, message: String, next: &str) -> Error {
    Error::new(Failure::Refused, code, message, next)
}

macro_rules! getter {
    ($(#[$doc:meta])* $name:ident, $variant:ident, $type:ty) => {
        $(#[$doc])*
        pub fn $name(&self, name: &str) -> Option<&[$type]> {
            match self.column(name)? {
                Column::$variant(values) => Some(values),
                _ => None,
            }
        }
    };
}

impl Table {
    /// Number of elements.
    pub fn rows(&self) -> usize {
        self.columns.values().next().map_or(0, Column::rows)
    }

    /// A column by name.
    pub fn column(&self, name: &str) -> Option<&Column> {
        self.columns.get(&Name::new(name).ok()?)
    }

    /// Is this a table of points? Points have `rest_radius` and never `full_size`; a table of
    /// pieces has `full_size`, and `rest_radius` in it is an attribute of the film.
    pub fn is_points(&self) -> bool {
        self.column("full_size").is_none() && self.column("rest_radius").is_some()
    }

    /// Adds or replaces a column. Panics if `name` is not a valid name.
    pub fn with(mut self, name: &str, column: Column) -> Self {
        self.columns
            .insert(Name::new(name).expect("a valid attribute name"), column);
        self
    }

    getter!(/// A column of whole numbers.
        u32s, U32, u32);
    getter!(/// A column of whole numbers with sign.
        i32s, I32, i32);
    getter!(/// A column of numbers.
        f32s, F32, f32);
    getter!(/// A column of places, sizes or colours.
        vec3s, Vec3, Vec3);
    getter!(/// A column of turns.
        turns, Turn, Turn);

    /// Everything that is wrong with a table whose built-in attributes are `known`.
    fn check(
        &self,
        known: &[(&str, Kind)],
        moving: &[(&str, Kind)],
        needed: &[&str],
    ) -> Vec<Error> {
        let mut errors = Vec::new();
        for name in needed.iter().filter(|name| self.column(name).is_none()) {
            errors.push(refused(
                "attribute.missing",
                format!("no attribute \"{name}\""),
                "add the column to the table",
            ));
        }
        let rows = self.rows();
        for (name, column) in &self.columns {
            if column.rows() != rows {
                errors.push(refused(
                    "attribute.length",
                    format!("\"{name}\" has {} rows, others have {rows}", column.rows()),
                    "give every attribute one value for each element",
                ));
            }
            if name.is_member() {
                errors.push(refused(
                    "attribute.name",
                    format!("the attribute \"{name}\" has a stroke in its name"),
                    "strokes are for members of parts and repeats; write an underscore",
                ));
            }
            if name.as_str() == "object" || moving.iter().any(|(n, _)| *n == name.as_str()) {
                errors.push(refused(
                    "attribute.reserved",
                    format!("\"{name}\" is written by the engine"),
                    "remove the column or give it another name",
                ));
            }
            if let Some((_, kind)) = known.iter().find(|(n, _)| *n == name.as_str())
                && *kind != column.kind()
            {
                errors.push(refused(
                    "attribute.kind",
                    format!("\"{name}\" is {:?}, not {kind:?}", column.kind()),
                    "write the values in the type of the contract",
                ));
            }
            let words: &[f32] = match column {
                Column::U32(_) | Column::I32(_) => &[],
                floats => bytemuck::cast_slice(floats.bytes()),
            };
            if words.iter().any(|x| !x.is_finite()) {
                errors.push(refused(
                    "attribute.not_a_number",
                    format!("\"{name}\" holds a value that is no number"),
                    "correct the script that wrote the table",
                ));
            } else if let Column::Turn(turns) = column
                && let Some(row) = turns.iter().position(|turn| !is_turn(*turn))
            {
                errors.push(refused(
                    "attribute.no_turn",
                    format!(
                        "\"{name}\" has in row {row} the quaternion {:?}, whose length is not 1",
                        turns[row]
                    ),
                    "divide it by its length; no turn is [0, 0, 0, 1]",
                ));
            }
        }
        if let Some(ids) = self.u32s("id")
            && ids.iter().collect::<BTreeSet<_>>().len() != ids.len()
        {
            errors.push(refused(
                "attribute.id_twice",
                "two elements have the same id".into(),
                "give each element of the object its own id",
            ));
        }
        errors
    }

    /// Everything that is wrong with this as a table of pieces.
    pub fn check_pieces(&self) -> Vec<Error> {
        let needed = ["id", "rest_place", "full_size"];
        let mut errors = self.check(PIECE_STATIC, PIECE_MOVING, &needed);
        if self.i32s("arrive").is_some_and(|a| !a.is_sorted()) {
            errors.push(refused(
                "attribute.order",
                "the pieces are not sorted by \"arrive\"".into(),
                "sort the rows by arrive, then by id",
            ));
        }
        let sizes = self.vec3s("full_size").unwrap_or_default();
        if sizes.iter().flatten().any(|size| *size <= 0.0) {
            errors.push(refused(
                "attribute.no_size",
                "a piece has a full size of zero or less".into(),
                "give each piece its full width, depth and height in metres",
            ));
        }
        errors
    }

    /// Everything that is wrong with this as a table of copies of so many models.
    pub fn check_copies(&self, models: usize) -> Vec<Error> {
        let known: Vec<_> = PIECE_STATIC.iter().chain(COPY_STATIC).copied().collect();
        let mut errors = self.check(&known, PIECE_MOVING, &["id", "rest_place"]);
        for name in OF_THE_MODEL {
            if self.column(name).is_some() {
                errors.push(refused(
                    "copies.of_the_model",
                    format!("a copy has no \"{name}\" of its own: its model has it"),
                    "remove the column; \"scale\" makes a copy larger or smaller",
                ));
            }
        }
        if self.i32s("arrive").is_some_and(|a| !a.is_sorted()) {
            errors.push(refused(
                "attribute.order",
                "the copies are not sorted by \"arrive\"".into(),
                "sort the rows by arrive, then by id",
            ));
        }
        let of = self.u32s("variant").unwrap_or_default();
        if let Some(row) = of.iter().position(|n| *n as usize >= models) {
            errors.push(refused(
                "copies.variant",
                format!("row {row} takes variant {}, \"of\" names {models}", of[row]),
                "variants count from 0, in the order of \"of\"",
            ));
        }
        let scales = self.f32s("scale").unwrap_or_default();
        if let Some(row) = scales.iter().position(|x| *x <= 0.0) {
            errors.push(refused(
                "copies.scale",
                format!("row {row} has the scale {}", scales[row]),
                "give each copy a scale above 0; 1 is the size of the model",
            ));
        }
        let leans = self.vec3s("lean").unwrap_or_default();
        if let Some(row) = leans.iter().position(|x| x[2] != 0.0) {
            errors.push(refused(
                "copies.lean",
                format!("row {row} leans by {:?}", leans[row]),
                "lean is [x, y, 0]: metres sideways for each metre of height",
            ));
        }
        errors
    }

    /// Everything that is wrong with this as a table of points.
    pub fn check_points(&self) -> Vec<Error> {
        let needed = ["id", "rest_place", "rest_radius"];
        let mut errors = self.check(POINT_STATIC, POINT_MOVING, &needed);
        if self.column("full_size").is_some() {
            errors.push(refused(
                "attribute.reserved",
                "\"full_size\" belongs to pieces, points have \"rest_radius\"".into(),
                "remove the column or give it another name",
            ));
        }
        let radii = self.f32s("rest_radius").unwrap_or_default();
        if radii.iter().any(|radius| *radius <= 0.0) {
            errors.push(refused(
                "attribute.no_size",
                "a point has a radius of zero or less".into(),
                "give each point its radius in metres, or leave the point out",
            ));
        }
        errors
    }

    /// The records for the card. What the table leaves out gets its default: seed from the id,
    /// upright, no group, white, there from the start, anchor in the middle of the foot, and a
    /// pattern offset from the seed.
    pub fn pieces(&self, object: ObjectId) -> Result<Vec<PieceRest>, Error> {
        if let Some(error) = Error::all(self.check_pieces()) {
            return Err(error);
        }
        let ids = self.u32s("id").unwrap_or_default();
        let sizes = self.vec3s("full_size").unwrap_or_default();
        let places = self.vec3s("rest_place").unwrap_or_default();
        Ok((0..ids.len())
            .map(|i| {
                let seed = value(self.u32s("seed"), i)
                    .unwrap_or_else(|| random::of_element(object.0, ids[i]));
                PieceRest {
                    rest_place: places[i],
                    id: ids[i],
                    rest_turn: value(self.turns("rest_turn"), i).unwrap_or(UPRIGHT),
                    full_size: sizes[i],
                    object: object.0,
                    anchor_place: value(self.vec3s("anchor_place"), i).unwrap_or([
                        0.0,
                        0.0,
                        -0.5 * sizes[i][2],
                    ]),
                    seed,
                    anchor_turn: value(self.turns("anchor_turn"), i).unwrap_or(UPRIGHT),
                    pattern_offset: value(self.vec3s("pattern_offset"), i)
                        .unwrap_or_else(|| pattern_offset(seed)),
                    group: value(self.u32s("group"), i).unwrap_or(0),
                    colour: value(self.vec3s("colour"), i).unwrap_or([1.0; 3]),
                    birth: value(self.i32s("birth"), i).unwrap_or(i32::MIN),
                }
            })
            .collect())
    }

    /// The records of points for the card, with the same defaults as for pieces.
    pub fn points(&self, object: ObjectId) -> Result<Vec<PointRest>, Error> {
        if let Some(error) = Error::all(self.check_points()) {
            return Err(error);
        }
        let ids = self.u32s("id").unwrap_or_default();
        let places = self.vec3s("rest_place").unwrap_or_default();
        let radii = self.f32s("rest_radius").unwrap_or_default();
        Ok((0..ids.len())
            .map(|i| PointRest {
                rest_place: places[i],
                id: ids[i],
                colour: value(self.vec3s("colour"), i).unwrap_or([1.0; 3]),
                radius: radii[i],
                object: object.0,
                seed: value(self.u32s("seed"), i)
                    .unwrap_or_else(|| random::of_element(object.0, ids[i])),
                group: value(self.u32s("group"), i).unwrap_or(0),
                birth: value(self.i32s("birth"), i).unwrap_or(i32::MIN),
            })
            .collect())
    }
}

/// One value of a column that may be missing.
fn value<T: Copy>(column: Option<&[T]>, row: usize) -> Option<T> {
    column.map(|values| values[row])
}
