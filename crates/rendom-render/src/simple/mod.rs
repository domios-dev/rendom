//! The parts of a frame. The mover is that of `rendom-motion`, the geometry that of
//! `rendom-geometry`; the look comes straight from `rendom-look`: see
//! [`crate::parts::Parts::simple`].

pub(crate) mod cloth;
mod cloth_support;
pub mod geometry;
pub mod mover;
pub(crate) mod rope;
mod skins;
