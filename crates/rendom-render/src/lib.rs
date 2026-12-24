//! Joins the passes of a frame. So far only how well a frame is drawn and how a finished one is
//! recognised; the first frame adds the drawing.

pub mod identity;
pub mod quality;

pub use identity::FrameInputs;
pub use quality::{FileFormat, Quality};
