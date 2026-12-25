//! A ray and what it has met: the same record for a piece, a plane and a distance field.

use crate::math::{Turn, Vec3, dot};
use bytemuck::{Pod, Zeroable};

/// A question to the geometry. One pass writes rays, the trace pass reads them.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct Ray {
    /// Where it starts, in the world.
    pub from: Vec3,
    /// How far it looks, in metres. 0: there is no ray.
    pub farthest: f32,
    /// Its direction, length 1.
    pub way: Vec3,
    /// Metres the light path has already gone from the camera to `from`; for the pixel size. Shadow
    /// rays carry it as well, or a shadow would see finer stones than the camera.
    pub travelled: f32,
}

/// The answer of the geometry to one ray. `slang/hit.slang` declares the same.
///
/// There is no UV here, and there will be none.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct Hit {
    /// Place in the world.
    pub place: Vec3,
    /// Metres along the ray. Below 0: nothing was met and the other fields mean nothing.
    pub distance: f32,
    /// Outward direction of the surface in the world, length 1.
    pub normal: Vec3,
    /// The object, as in the id layer.
    pub object: u32,
    /// Metres from the anchor in the block's own unturned space.
    pub pattern_point: Vec3,
    /// Id of the piece in its object, or [`Hit::NO_PIECE`].
    pub piece: u32,
    /// Added to the pattern point to choose the part of the solid stone.
    pub pattern_offset: Vec3,
    /// Seed of the piece; for fields and planes the object's id.
    pub seed: u32,
    /// Colour of the piece; white for fields and planes.
    pub colour: Vec3,
    /// Row in the joined buffer of all pieces, as in [`crate::PieceNow`], for attributes a film
    /// adds; [`Hit::NO_PIECE`] without a piece.
    pub row: u32,
    /// From the axes of the pattern to the world: the turn of the piece now, with the turn of its
    /// anchor. A material needs it to know which way is up in the stone, and to bring its relief
    /// back into the world. For a plane the turn of its object, for a field no turn.
    pub turn: Turn,
}

impl Hit {
    /// Stands in `piece` and `row` when a field or a plane was met.
    pub const NO_PIECE: u32 = u32::MAX;

    /// Did the ray that went this way leave the solid here? `false`: it came in. The normal always points out of the
    /// solid, so its side tells the two apart.
    pub fn leaves(&self, way: Vec3) -> bool {
        dot(self.normal, way) > 0.0
    }
}
