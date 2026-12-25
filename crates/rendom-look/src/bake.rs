//! Light baked onto resting stones: which cells there are. What they hold is made by [`crate::Look::bake`], see
//! slang/bake.slang.
use rendom_core::PieceRest;
use rendom_core::math::Vec3;

/// Metres along the edge of a cell, and the most cells along an edge of a stone. As in slang/bake.slang.
const CELL: f32 = 1.0;
const MOST_CELLS: u32 = 4;

/// Cells on all six faces of a stone of this size, as `cells_of` in slang/bake.slang counts them.
fn cells(size: Vec3) -> u32 {
    let n = size.map(|s| ((s / CELL - 1e-4).ceil().max(0.0) as u32).clamp(1, MOST_CELLS));
    2 * (n[0] * n[1] + n[1] * n[2] + n[2] * n[0])
}

/// The first cell of each row, and behind the last row the number of all cells. `takes` says whether a stone takes part;
/// the others have no cells.
pub fn first_cells<'a>(rows: impl IntoIterator<Item = (&'a PieceRest, bool)>) -> Vec<u32> {
    let mut sum = 0;
    let mut first = vec![0];
    for (rest, takes) in rows {
        if takes {
            sum += cells(rest.full_size);
        }
        first.push(sum);
    }
    first
}
