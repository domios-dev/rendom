//! Where every piece is at any moment of the film.
//!
//! An operator is a named shader function with declared attributes; a graph of operators is
//! plain data. Each operator of the engine also has a plain version on the processor, which
//! the fast one is tested against. Only the feature `gpu` needs a graphics card: `card` puts a
//! whole graph into one shader.

pub mod arrival;
pub mod attract;
#[cfg(feature = "gpu")]
pub mod card;
#[cfg(feature = "gpu")]
pub mod card_air;
pub mod copy;
pub mod drift;
pub mod evaluate;
pub mod field;
pub mod follow;
pub mod fracture;
pub mod grow;
pub mod motions;
pub mod noise;
pub mod operator;
pub mod puff;
pub mod scatter;
pub mod shatter;
pub mod simulate;
pub mod sway;
pub mod uses;
pub mod wind;

pub use copy::copy_to_points;
pub use evaluate::{Motion, landed_rows, pieces_at, points_at, stored_pieces_at};
pub use fracture::{Fracture, fracture};
pub use operator::{Graph, Node, Operator, Value};
pub use simulate::{Fall, Places, Stored};

/// The folder with the operators as Slang functions.
/// `rendom_shader` knows this name; the files lie in the program.
pub const SLANG_FOLDER: &str = "<rendom>/motion";
