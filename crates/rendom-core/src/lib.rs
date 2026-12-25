//! The words all RENDOM crates share. See `docs/ARCHITECTURE.md`.
//!
//! Plain data and small pure functions. No graphics card, no files, no scene.
//! This crate depends on no other rendom crate, and a change here touches everybody.
//! The same declarations for shaders lie in `slang/`; `tests/layout.rs` compares the two.

pub mod attribute;
pub mod camera;
pub mod digest;
pub mod error;
pub mod hit;
pub mod knob;
pub mod math;
pub mod name;
pub mod piece;
pub mod random;
pub mod shape;
pub mod time;

pub use attribute::{Column, Kind, Table};
pub use camera::Camera;
pub use digest::Digest;
pub use error::{Envelope, Error, Failure, Place};
pub use hit::{Hit, Ray};
pub use knob::{Knob, Range, Setting};
pub use name::{Name, ObjectId};
pub use piece::{PieceNow, PieceRest, PointNow, PointRest};
pub use shape::{Shape, Whole};
pub use time::{FilmTime, FrameRate, Strikes, TICKS_PER_SECOND, Tick, When};

/// The folder with the shared Slang declarations, for the search path of the shader compiler.
/// `rendom_shader` knows this name; the files lie in the program.
pub const SLANG_FOLDER: &str = "<rendom>/core";
