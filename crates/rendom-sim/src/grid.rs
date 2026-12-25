//! The film's distance field as numbers.
//!
//! The function `film_distance` runs on the card only, so the card is asked once, and the solver, which
//! needs a distance and a direction millions of times, reads this. Numbers are kept only near the
//! surface, in blocks of 8 by 8 by 8 cells; farther away one number for each block is enough.

use rendom_core::math::{Vec3, scale};
use rendom_core::{Digest, Error, Failure};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Cells of a block along one side.
const SIDE: usize = 8;
/// Numbers along one side of a block: both ends are stored, so a place needs one block only.
const ENDS: usize = SIDE + 1;
/// Numbers of a block.
const OF_BLOCK: usize = ENDS * ENDS * ENDS;
/// The most blocks near the surface; about 60 MB. A larger field gets larger cells.
const MOST_BLOCKS: usize = 20_000;
/// The most blocks at all.
const MOST_COARSE: usize = 4_000_000;
/// Says that a block has no numbers of its own.
const NONE: u32 = u32::MAX;
/// Places asked in one go.
const AT_ONCE: usize = 1 << 21;
const MAGIC: &[u8; 8] = b"RNDMGRID";

/// Whoever knows the distance field: `rendom-render` asks the card.
pub trait Distances {
    /// Metres from each place to the surface, below 0 inside.
    fn at(&mut self, places: &[Vec3]) -> Result<Vec<f32>, Error>;
    /// The shader files it was made of, with their content.
    fn files(&self) -> Vec<(String, Digest)>;
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Shape {
    low: Vec3,
    cell: f32,
    blocks: [usize; 3],
    near: usize,
}

/// A sampled distance field.
#[derive(Debug, Clone, PartialEq)]
pub struct Grid {
    shape: Shape,
    /// Distance in the middle of each block.
    middle: Vec<f32>,
    /// Which block of `near` it is, or [`NONE`].
    index: Vec<u32>,
    near: Vec<f32>,
}

fn block_at(blocks: [usize; 3], [x, y, z]: [usize; 3]) -> usize {
    x + blocks[0] * (y + blocks[1] * z)
}

fn ask(distances: &mut dyn Distances, places: &[Vec3]) -> Result<Vec<f32>, Error> {
    let mut all = Vec::with_capacity(places.len());
    for some in places.chunks(AT_ONCE) {
        all.extend(distances.at(some)?);
    }
    match all.iter().all(|distance| distance.is_finite()) {
        true => Ok(all),
        false => Err(Error::new(
            Failure::Refused,
            "bake.field_number",
            "the film's distance field gives something that is no number",
            "correct film_distance; it has to give a finite distance everywhere",
        )),
    }
}

impl Grid {
    /// Samples the box from `low` to `high` so finely that a piece with edges of `stone` metres finds its
    /// ground.
    pub fn sample(
        distances: &mut dyn Distances,
        [low, high]: [Vec3; 2],
        stone: f32,
    ) -> Result<Self, Error> {
        let mut cell = (0.5 * stone).clamp(0.01, 1.0);
        loop {
            let block = cell * SIDE as f32;
            let blocks: [usize; 3] =
                std::array::from_fn(|i| ((high[i] - low[i]) / block).ceil().max(1.0) as usize);
            if blocks.iter().product::<usize>() > MOST_COARSE {
                cell *= 1.25;
                continue;
            }
            let place = |i: usize, cells: f32| low[i] + cells * cell;
            let mut middles = Vec::with_capacity(blocks.iter().product());
            for z in 0..blocks[2] {
                for y in 0..blocks[1] {
                    for x in 0..blocks[0] {
                        let cells = [x, y, z].map(|n| (n * SIDE) as f32 + 0.5 * SIDE as f32);
                        middles.push(std::array::from_fn(|i| place(i, cells[i])));
                    }
                }
            }
            let middle = ask(distances, &middles)?;
            // a distance is never more than the truth, so no surface is missed
            let reach = block * 0.5 * 3.0_f32.sqrt() + 2.0 * cell;
            let mut index = vec![NONE; middle.len()];
            let mut near = Vec::new();
            for (n, distance) in middle.iter().enumerate() {
                if distance.abs() <= reach {
                    index[n] = near.len() as u32;
                    near.push(n);
                }
            }
            if near.len() > MOST_BLOCKS {
                cell *= 1.25;
                continue;
            }
            let mut places = Vec::with_capacity(near.len() * OF_BLOCK);
            for n in &near {
                let first = [
                    n % blocks[0],
                    n / blocks[0] % blocks[1],
                    n / blocks[0] / blocks[1],
                ];
                for z in 0..ENDS {
                    for y in 0..ENDS {
                        for x in 0..ENDS {
                            let at = [x, y, z];
                            places.push(std::array::from_fn(|i| {
                                place(i, (first[i] * SIDE + at[i]) as f32)
                            }));
                        }
                    }
                }
            }
            let shape = Shape {
                low,
                cell,
                blocks,
                near: near.len(),
            };
            let near = ask(distances, &places)?;
            return Ok(Self {
                shape,
                middle,
                index,
                near,
            });
        }
    }

    /// Metres between two numbers.
    pub fn cell(&self) -> f32 {
        self.shape.cell
    }

    /// Distance to the surface and the way out, of length 1. `None`: outside of the grid, or so far
    /// away that no direction is known.
    pub fn at(&self, place: Vec3) -> Option<(f32, Vec3)> {
        let Shape {
            low, cell, blocks, ..
        } = &self.shape;
        let cells: Vec3 = std::array::from_fn(|i| (place[i] - low[i]) / cell);
        let end = |i: usize| (blocks[i] * SIDE) as f32;
        if (0..3).any(|i| !(0.0..=end(i)).contains(&cells[i])) {
            return None;
        }
        let whole: [usize; 3] =
            std::array::from_fn(|i| (cells[i] as usize).min(blocks[i] * SIDE - 1));
        let block = whole.map(|n| n / SIDE);
        let near = self.index[block_at(*blocks, block)];
        let (value, slope) = if near == NONE {
            let distance = self.middle[block_at(*blocks, block)];
            if distance > 0.0 {
                return Some((distance, [0.0; 3]));
            }
            // deep inside: only the way out matters
            let side = |i: usize, up: bool| {
                let mut other = block;
                other[i] = if up {
                    (block[i] + 1).min(blocks[i] - 1)
                } else {
                    block[i].saturating_sub(1)
                };
                self.middle[block_at(*blocks, other)]
            };
            (
                distance,
                std::array::from_fn(|i| side(i, true) - side(i, false)),
            )
        } else {
            let first = near as usize * OF_BLOCK;
            let inside: [usize; 3] = std::array::from_fn(|i| whole[i] - block[i] * SIDE);
            let [u, v, w] = std::array::from_fn(|i| cells[i] - whole[i] as f32);
            let of = |x: usize, y: usize, z: usize| {
                self.near
                    [first + (inside[0] + x) + ENDS * ((inside[1] + y) + ENDS * (inside[2] + z))]
            };
            let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
            let along = |y, z| mix(of(0, y, z), of(1, y, z), u);
            let (a, b, c, d) = (along(0, 0), along(1, 0), along(0, 1), along(1, 1));
            let rise = |y, z| of(1, y, z) - of(0, y, z);
            let slope = [
                mix(
                    mix(rise(0, 0), rise(1, 0), v),
                    mix(rise(0, 1), rise(1, 1), v),
                    w,
                ),
                mix(b - a, d - c, w),
                mix(c, d, v) - mix(a, b, v),
            ];
            (mix(mix(a, b, v), mix(c, d, v), w), scale(slope, 1.0 / cell))
        };
        let long = slope.iter().map(|x| x * x).sum::<f32>().sqrt();
        if long < 1e-6 {
            return Some((value, [0.0, 0.0, if value < 0.0 { 1.0 } else { 0.0 }]));
        }
        // a film may give less than the true distance; divided by its slope it fits near the surface
        let true_distance = if near == NONE {
            value
        } else {
            value / long.clamp(0.2, 1.0)
        };
        Some((true_distance, scale(slope, 1.0 / long)))
    }

    /// The whole field as bytes, and their digest.
    pub fn bytes(&self) -> (Vec<u8>, Digest) {
        let head = serde_json::to_vec(&self.shape).expect("plain data");
        let mut bytes = MAGIC.to_vec();
        bytes.extend((head.len() as u64).to_le_bytes());
        bytes.extend(head);
        bytes.extend_from_slice(bytemuck::cast_slice(&self.middle));
        bytes.extend_from_slice(bytemuck::cast_slice(&self.index));
        bytes.extend_from_slice(bytemuck::cast_slice(&self.near));
        let digest = Digest::of(&bytes);
        (bytes, digest)
    }

    /// Reads a field back. `None` if the file is missing or is not the one with this digest.
    pub fn read(path: &Path, digest: Digest) -> Option<Self> {
        let bytes = std::fs::read(path).ok()?;
        if Digest::of(&bytes) != digest || bytes.get(..8)? != MAGIC {
            return None;
        }
        let length = u64::from_le_bytes(bytes.get(8..16)?.try_into().ok()?) as usize;
        let shape: Shape = serde_json::from_slice(bytes.get(16..16 + length)?).ok()?;
        let count = shape.blocks.iter().product::<usize>();
        let rest = bytes.get(16 + length..)?;
        if rest.len() != 4 * (2 * count + shape.near * OF_BLOCK) {
            return None;
        }
        let (middle, rest) = rest.split_at(4 * count);
        let (index, near) = rest.split_at(4 * count);
        let floats = |bytes: &[u8]| {
            bytes
                .chunks_exact(4)
                .map(bytemuck::pod_read_unaligned)
                .collect()
        };
        Some(Self {
            shape,
            middle: floats(middle),
            index: index
                .chunks_exact(4)
                .map(bytemuck::pod_read_unaligned)
                .collect(),
            near: floats(near),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A ball of 3 m; `share` below 1 is a film that gives less than the truth.
    struct Ball(f32);

    impl Distances for Ball {
        fn at(&mut self, places: &[Vec3]) -> Result<Vec<f32>, Error> {
            let long = |p: &Vec3| p.iter().map(|x| x * x).sum::<f32>().sqrt();
            Ok(places.iter().map(|p| self.0 * (long(p) - 3.0)).collect())
        }
        fn files(&self) -> Vec<(String, Digest)> {
            Vec::new()
        }
    }

    #[test]
    fn near_the_surface_distance_and_direction_are_those_of_the_field() {
        for share in [1.0, 0.5] {
            let grid = Grid::sample(&mut Ball(share), [[-5.0; 3], [5.0; 3]], 0.2).unwrap();
            for n in 0..200 {
                let turn = n as f32 * 0.7;
                let way =
                    rendom_core::math::normalize([turn.cos(), turn.sin(), (n as f32 * 0.13).sin()]);
                for off in [-0.08, 0.0, 0.08] {
                    let (distance, out) = grid.at(scale(way, 3.0 + off)).unwrap();
                    assert!((distance - off).abs() < 0.004, "{share} {off}: {distance}");
                    assert!(rendom_core::math::dot(out, way) > 0.999);
                }
            }
            // deep inside it still shows a way out, and far outside there is no ground
            let (deep, out) = grid.at([1.5, 0.0, 0.0]).unwrap();
            assert!(deep < 0.0 && out[0] > 0.9, "{deep} {out:?}");
            assert_eq!(grid.at([9.0, 0.0, 0.0]), None);
        }
    }

    #[test]
    fn a_grid_comes_back_whole_or_not_at_all() {
        let grid = Grid::sample(&mut Ball(1.0), [[-4.0; 3], [4.0; 3]], 0.5).unwrap();
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("field.grid");
        let (mut bytes, digest) = grid.bytes();
        std::fs::write(&path, &bytes).unwrap();
        assert_eq!(Grid::read(&path, digest), Some(grid));
        let last = bytes.len() - 1;
        bytes[last] ^= 1;
        std::fs::write(&path, &bytes).unwrap();
        assert_eq!(Grid::read(&path, digest), None);
    }
}
