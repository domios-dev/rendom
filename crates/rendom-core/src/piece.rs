//! A piece and a point, as they lie in memory on the processor and on the card.
//!
//! Every record is made of 4 byte words in groups of 16 bytes, so Rust, Slang's scalar
//! layout and std430 agree. `slang/piece.slang` declares the same.

use crate::math::{Turn, Vec3, add, rotate, rotate_back, scale, sub, turn_after};
use crate::random;
use bytemuck::{Pod, Zeroable};

/// Everything about a piece that never changes during the film. Uploaded once.
///
/// The piece's own space has its zero in the middle of the piece at full size, its axes along
/// the edges.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct PieceRest {
    /// Middle of the full-size piece when it rests, in the world, in metres.
    pub rest_place: Vec3,
    /// Stable number within its object. Not the row in the table.
    pub id: u32,
    /// Turn when it rests.
    pub rest_turn: Turn,
    /// Full width, depth and height in metres, along the piece's own axes.
    pub full_size: Vec3,
    /// The object it belongs to.
    pub object: u32,
    /// The point of the block that holds the pattern, in the piece's own space, in metres.
    pub anchor_place: Vec3,
    /// Source of all random choices of this piece.
    pub seed: u32,
    /// Turn of the pattern's axes in the piece's own space.
    pub anchor_turn: Turn,
    /// Which part of the solid stone this block is cut from, in metres.
    pub pattern_offset: Vec3,
    /// One bit for each named group of pieces.
    pub group: u32,
    /// Linear colour (Rec.709 primaries) that multiplies the material's.
    pub colour: Vec3,
    /// Tick from which the piece exists.
    pub birth: i32,
}

/// Where a piece is at one time sample. Written by the operators.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct PieceNow {
    /// Place of the piece's own zero, in the world.
    pub place: Vec3,
    /// Row of its [`PieceRest`]. On the card the pieces of all objects lie in one buffer, objects
    /// in the order of their names, and the row counts through it; `pieces_at`, which is asked for
    /// one object, counts from 0.
    pub row: u32,
    /// Turn from the piece's own space to the world.
    pub turn: Turn,
    /// Size at this moment in metres. Zero in any direction: the piece is not there.
    pub size: Vec3,
    /// 1 if place, turn and size are exactly those of rest.
    pub at_rest: u32,
}

/// Everything about a point that never changes during the film.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct PointRest {
    /// Place the operators start from, in the world.
    pub rest_place: Vec3,
    /// Stable number within its object.
    pub id: u32,
    /// Linear colour.
    pub colour: Vec3,
    /// Radius in metres.
    pub radius: f32,
    /// The object it belongs to.
    pub object: u32,
    /// Source of all random choices of this point.
    pub seed: u32,
    /// One bit for each named group.
    pub group: u32,
    /// Tick from which the point exists.
    pub birth: i32,
}

/// Where a point is at one time sample. Radius 0: it is not there.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct PointNow {
    /// Place in the world.
    pub place: Vec3,
    /// Radius in metres.
    pub radius: f32,
}

/// The offset a piece gets when its maker gives none: up to 64 m in each direction.
pub fn pattern_offset(seed: u32) -> Vec3 {
    std::array::from_fn(|axis| 64.0 * random::unit(random::of_element(seed, axis as u32)))
}

impl PieceRest {
    /// This body of a model as a piece of the world, where this copy of the model rests. `scale` and `lean` are those of
    /// the copy ([`COPY_STATIC`](crate::attribute::COPY_STATIC)). `restOf` in `slang/rest.slang` does the same.
    ///
    /// Id and seed are mixed of both, so each body in each copy has its own and keeps it. A lean shifts the body and does
    /// not turn it: its box, which leans on the card, stands upright here.
    pub fn in_copy(&self, copy: &PieceRest, size: f32, lean: Vec3) -> PieceRest {
        let place = rotate(copy.rest_turn, scale(self.rest_place, size));
        let place = add(place, scale([lean[0], lean[1], 0.0], place[2]));
        PieceRest {
            rest_place: add(copy.rest_place, place),
            rest_turn: turn_after(copy.rest_turn, self.rest_turn),
            full_size: scale(self.full_size, size),
            anchor_place: scale(self.anchor_place, size),
            pattern_offset: add(self.pattern_offset, copy.pattern_offset),
            colour: std::array::from_fn(|i| self.colour[i] * copy.colour[i]),
            id: random::of_element(copy.id, self.id),
            seed: random::of_element(copy.seed, self.seed),
            group: self.group | copy.group,
            birth: copy.birth,
            ..*self
        }
    }

    /// The piece at rest.
    pub fn resting(&self, row: u32) -> PieceNow {
        PieceNow {
            place: self.rest_place,
            row,
            turn: self.rest_turn,
            size: self.full_size,
            at_rest: 1,
        }
    }

    /// The middle of the box at this moment, in the world. A piece grows out of its anchor:
    /// the faces that touch the anchor stand still, the others move through the stone.
    pub fn middle(&self, now: &PieceNow) -> Vec3 {
        let own =
            std::array::from_fn(|i| self.anchor_place[i] * (1.0 - now.size[i] / self.full_size[i]));
        add(now.place, rotate(now.turn, own))
    }

    /// The pattern point of a place on the piece: metres from the anchor along the pattern's
    /// axes. The size at this moment plays no part in it.
    pub fn pattern_point(&self, now: &PieceNow, world: Vec3) -> Vec3 {
        let own = rotate_back(now.turn, sub(world, now.place));
        rotate_back(self.anchor_turn, sub(own, self.anchor_place))
    }

    /// The place in the world of a corner or other spot of the box at this moment. `spot` runs
    /// from -1 to 1 along each own axis.
    pub fn spot(&self, now: &PieceNow, spot: Vec3) -> Vec3 {
        let own = std::array::from_fn(|i| spot[i] * now.size[i]);
        add(self.middle(now), scale(rotate(now.turn, own), 0.5))
    }
}
