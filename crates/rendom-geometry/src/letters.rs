//! Words on the card: the layers of distances that cut them out.

use crate::world::{Letters, World, refused};
use bytemuck::{Pod, Zeroable};
use rendom_gpu::{Buffer, Device, Result};

/// The buffers of letters.slang, in the order of [`Words::buffers`].
pub(crate) const NAMES: [&str; 2] = ["letters", "letter_grid"];
/// In `shape_of`: the rest of the number counts the words.
pub(crate) const LETTERS: u32 = 1 << 31;

/// The same fields as in letters.slang.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Pod, Zeroable)]
struct Record {
    first: u32,
    size: [u32; 2],
    bevel: f32,
    bounds: [f32; 4],
    ink: [f32; 4],
}

pub(crate) struct Words {
    pub buffers: [Buffer; 2],
}

fn check(object: usize, of: &Letters) -> Result<()> {
    let layer = &of.layer;
    let [width, height] = layer.size;
    let whole = u64::from(width) * u64::from(height);
    let [left, low, right, top] = layer.ink;
    let numbers = layer.bounds.iter().chain(&layer.ink);
    let good = whole > 0
        && whole == layer.grid.len() as u64
        && numbers.copied().all(f32::is_finite)
        && layer.bounds[0] < layer.bounds[2]
        && layer.bounds[1] < layer.bounds[3]
        && left < right
        && low < top
        && of.bevel.is_finite()
        && of.bevel >= 0.0;
    if good {
        return Ok(());
    }
    refused(
        "geometry.letters",
        format!("the layer of the letters of object {object} has a side, a border or a bevel that cannot be"),
        "Read the layer with DistanceLayer::load; the bevel is 0 or more metres.",
    )
}

impl Words {
    /// For each object the number of its words, and all of them on the card. Equal layers are stored once.
    pub fn new(gpu: &Device, world: &World) -> Result<(Vec<Option<u32>>, Option<Self>)> {
        let (mut records, mut grid): (Vec<Record>, Vec<[f32; 4]>) = (Vec::new(), Vec::new());
        let mut known: Vec<(&[[f32; 4]], u32)> = Vec::new();
        let mut of = Vec::new();
        for (object, pieces) in world.pieces.iter().enumerate() {
            let Some(letters) = &pieces.shapes.letters else {
                of.push(None);
                continue;
            };
            check(object, letters)?;
            let layer = letters.layer;
            let old = known.iter().find(|(old, _)| std::ptr::eq(*old, layer.grid) || *old == layer.grid);
            let first = match old {
                Some((_, first)) => *first,
                None => {
                    let first = grid.len() as u32;
                    grid.extend_from_slice(layer.grid);
                    known.push((layer.grid, first));
                    first
                }
            };
            let record = Record {
                first,
                size: layer.size,
                bevel: letters.bevel,
                bounds: layer.bounds,
                ink: layer.ink,
            };
            of.push(Some(records.len() as u32));
            records.push(record);
        }
        if records.is_empty() {
            return Ok((of, None));
        }
        let buffers = [
            gpu.upload("letters", &records)?,
            gpu.upload("layers of letters", &grid)?,
        ];
        Ok((of, Some(Self { buffers })))
    }
}
