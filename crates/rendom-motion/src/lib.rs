//! Where every piece is at any moment of the film.
//!
//! An operator is a named shader function with declared attributes; a graph of operators is
//! plain data. Each operator of the engine also has a plain version on the processor, which
//! the fast one is tested against. This crate needs no graphics card.

pub mod arrival;
pub mod evaluate;
pub mod operator;

pub use evaluate::{landed_rows, pieces_at};
pub use operator::{Graph, Node, Operator, Value};

/// The folder with the operators as Slang functions.
pub const SLANG_FOLDER: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/slang");
