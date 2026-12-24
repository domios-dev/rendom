//! The words all RENDOM crates share. See `docs/ARCHITECTURE.md`.
//!
//! Plain data and small pure functions. No graphics card, no files, no scene.
//! This crate depends on no other rendom crate, and a change here touches everybody.

pub mod error;
pub mod name;
pub mod time;

pub use error::{Envelope, Error, Failure, Place};
pub use name::{Name, ObjectId};
pub use time::{FilmTime, FrameRate, Strikes, TICKS_PER_SECOND, Tick, When};
