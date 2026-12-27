//! The parts of a frame. The mover is that of `rendom-motion`, the geometry that of
//! `rendom-geometry`; the look comes straight from `rendom-look`: see
//! [`crate::parts::Parts::simple`].

pub(crate) mod cloth;
pub mod geometry;
pub mod mover;
mod skins;
