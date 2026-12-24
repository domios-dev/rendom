//! The true shape of a piece inside its box: bevels and chips.
//!
//! `slang/cut.slang` is what the card uses. The list here is for people who need the shape on
//! the processor, and for the tests, which compare the two.

use bytemuck::{Pod, Zeroable};
use rendom_core::PieceRest;
use rendom_core::math::Vec3;
use rendom_core::random::{of_element, unit};
use std::f32::consts::FRAC_1_SQRT_2;

/// How the edges of the pieces of one object are cut. A perfectly sharp box looks like a
/// computer cube. Everything is taken away from the box, nothing stands out of it.
///
/// Another shape of piece would become another kind of cut, or another shape in the instances.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct Cut {
    /// Largest width of a bevel on each side of an edge, in metres. Each edge has 0.5 to 1 of it,
    /// and a thin piece never more than a quarter of its thickness.
    pub bevel: f32,
    /// Greatest depth of a chip, in metres, measured from the sharp edge.
    pub chip: f32,
    /// Share of the edges with a chip, 0 to 1.
    pub chips: f32,
    unused: u32,
}

/// The first random number of a piece used for its edges, four for each of the 12. Others
/// must stay outside 16 to 63.
pub const RANDOM: u32 = 16;

/// A half space the piece lies in: `dot(normal, place) <= reach`, from the middle of the box.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Side {
    /// Out of the piece, length 1.
    pub normal: Vec3,
    /// Distance from the middle in metres.
    pub reach: f32,
}

/// A ball that is taken away from an edge.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scoop {
    /// Its middle, from the middle of the box.
    pub middle: Vec3,
    /// In metres.
    pub radius: f32,
}

impl Cut {
    /// A perfect box.
    pub const SHARP: Self = Self::new(0.0, 0.0, 0.0);
    /// Building stone: thin bevels, and a chip on one edge in five.
    pub const STONE: Self = Self::new(0.008, 0.03, 0.2);

    /// Bevel and chip in metres, and the share of the edges with a chip.
    pub const fn new(bevel: f32, chip: f32, chips: f32) -> Self {
        Self {
            bevel,
            chip,
            chips,
            unused: 0,
        }
    }

    /// The sides and scoops of a piece whose size is `size` at this moment.
    pub fn shape(&self, rest: &PieceRest, size: Vec3) -> (Vec<Side>, Vec<Scoop>) {
        let least = |v: Vec3| v[0].min(v[1]).min(v[2]);
        let half = size.map(|x| 0.5 * x);
        let deepest = self.chip.min(0.2 * least(rest.full_size));
        let widest = self.bevel.min(0.25 * least(size));
        let mut sides = Vec::new();
        let mut scoops = Vec::new();
        for i in 0..6 {
            let mut normal = [0.0; 3];
            normal[i / 2] = if i % 2 == 1 { 1.0 } else { -1.0 };
            let reach = half[i / 2];
            sides.push(Side { normal, reach });
        }
        for i in 0..12 {
            let (along, one, two) = (i / 4, (i / 4 + 1) % 3, (i / 4 + 2) % 3);
            let number = |n: u32| of_element(rest.seed, RANDOM + 4 * i as u32 + n);
            let sign = |bit: usize| if i & bit != 0 { 1.0 } else { -1.0 };
            let mut normal = [0.0; 3];
            normal[one] = sign(1) * FRAC_1_SQRT_2;
            normal[two] = sign(2) * FRAC_1_SQRT_2;
            let leg = widest * (0.5 + 0.5 * unit(number(0)));
            if leg > 0.0 {
                let reach = (half[one] + half[two] - leg) * FRAC_1_SQRT_2;
                sides.push(Side { normal, reach });
            }
            if unit(number(1)) < self.chips {
                let shape = number(2);
                let depth = deepest * (0.4 + 0.6 * (shape & 0xffff) as f32 / 65536.0);
                let radius = depth * (2.0 + 3.0 * (shape >> 16) as f32 / 65536.0);
                let mut middle = [0.0; 3];
                middle[one] = sign(1) * half[one] + normal[one] * (radius - depth);
                middle[two] = sign(2) * half[two] + normal[two] * (radius - depth);
                let grown = 1.0 - size[along] / rest.full_size[along];
                middle[along] = (unit(number(3)) - 0.5) * rest.full_size[along]
                    - rest.anchor_place[along] * grown;
                if radius > 0.0 {
                    scoops.push(Scoop { middle, radius });
                }
            }
        }
        (sides, scoops)
    }
}
