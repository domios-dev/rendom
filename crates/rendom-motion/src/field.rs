//! Distance fields that operators ask: simple shapes with a plain version here and the same in `slang/field.slang`.
//! The film's own field is Slang alone, so an operator that asks it has no plain version.

use crate::evaluate::Needs;
use rendom_core::Knob;
use rendom_core::math::{Vec3, add, scale, sub};
use std::borrow::Cow;

/// The words for a shape, in the order of `slang/field.slang`.
pub(crate) const SHAPES: &[Cow<str>] = &[
    Cow::Borrowed("ball"),
    Cow::Borrowed("box"),
    Cow::Borrowed("floor"),
    Cow::Borrowed("film"),
];
/// The place of `film` in the list.
pub(crate) const FILM: u32 = 3;

pub(crate) fn middle() -> Knob {
    let see = "where the shape is, in the world; the top of a floor";
    Knob::three("middle", "m", [-100_000.0, 100_000.0], [0.0; 3], see)
}

pub(crate) fn size() -> Knob {
    let see = "width, depth and height of the shape; a ball is as wide as the first number, a line runs from corner to corner; for `film` about as large as what is met";
    Knob::three("size", "m", [-100_000.0, 100_000.0], [2.0; 3], see)
}

pub(crate) fn gap() -> Knob {
    let see = "room between a piece and the surface; below 0 it sinks in, and corners may touch";
    Knob::number("gap", "m", [-100.0, 100.0], 0.0, see)
}

/// A shape without turn. All of them give the true distance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Field {
    /// Middle and radius.
    Ball(Vec3, f32),
    /// Middle and full size.
    Box(Vec3, Vec3),
    /// Everything below this height is solid.
    Floor(f32),
}

impl Field {
    /// The shape that a node names, or `None` for the film's own.
    pub(crate) fn of(needs: &Needs, shape: u32) -> Option<Self> {
        let (middle, size) = (needs.vector("middle"), needs.vector("size"));
        match shape {
            0 => Some(Self::Ball(middle, 0.5 * size[0].abs())),
            1 => Some(Self::Box(middle, size.map(f32::abs))),
            2 => Some(Self::Floor(middle[2])),
            _ => None,
        }
    }

    /// The way out, of length 1, and the metres to the surface, below 0 inside.
    pub fn at(&self, place: Vec3) -> (Vec3, f32) {
        match *self {
            Self::Ball(middle, radius) => {
                let from = sub(place, middle);
                let far = length(from);
                let out = match far > 1e-6 {
                    true => scale(from, 1.0 / far),
                    false => [0.0, 0.0, 1.0],
                };
                (out, far - radius)
            }
            Self::Box(middle, size) => {
                let from = sub(place, middle);
                let side = |i: usize| if from[i] < 0.0 { -1.0 } else { 1.0 };
                let over: Vec3 = std::array::from_fn(|i| from[i].abs() - 0.5 * size[i]);
                let out = over.map(|x| x.max(0.0));
                let far = length(out);
                if far > 0.0 {
                    let way = std::array::from_fn(|i| side(i) * (out[i] * (1.0 / far)));
                    return (way, far);
                }
                let axis = if over[0] >= over[1] && over[0] >= over[2] {
                    0
                } else if over[1] >= over[2] {
                    1
                } else {
                    2
                };
                let mut way = [0.0; 3];
                way[axis] = side(axis);
                (way, over[axis])
            }
            Self::Floor(height) => ([0.0, 0.0, 1.0], place[2] - height),
        }
    }

    /// The nearest place that is `room` away from the surface.
    pub(crate) fn onto(&self, mut place: Vec3, room: f32) -> Vec3 {
        for _ in 0..NEARER {
            let (out, far) = self.at(place);
            if (far - room).abs() <= CLOSE {
                break;
            }
            place = add(place, scale(out, room - far));
        }
        place
    }

    /// [`Field::clear`] for a story of many steps: goes `way` from a place, and out of the surface if that is too near.
    /// Says whether it was.
    pub(crate) fn led(&self, from: Sum, way: Vec3, room: f32) -> (Sum, bool) {
        let mut sum = from.plus(way);
        let mut met = false;
        for _ in 0..NEARER {
            let (out, far) = self.at(sum.place);
            // the first push is always given in full: whether a place is good to `CLOSE` hangs on the last bit
            let good = if met { -CLOSE } else { 0.0 };
            if far - room >= good {
                break;
            }
            sum = sum.plus(scale(out, room - far));
            met = true;
        }
        (sum, met)
    }

    /// The same for a place that is nearer than `room`; every other stays, bit for bit.
    pub(crate) fn clear(&self, mut place: Vec3, room: f32) -> Vec3 {
        for _ in 0..NEARER {
            let (out, far) = self.at(place);
            if far - room >= -CLOSE {
                break;
            }
            place = add(place, scale(out, room - far));
        }
        place
    }
}

/// Steps towards a surface. The shapes here need one; a field that promises less than the truth needs more.
const NEARER: u32 = 12;
/// Nearer than this to where it should be, a place is good, in metres.
pub(crate) const CLOSE: f32 = 2e-5;

pub(crate) fn length(a: Vec3) -> f32 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

/// A place that many steps are added to. What the numbers of 32 bits lose at each one goes into the next, or the card and
/// the plain version would part by a millimetre in some thousand steps on something as large as a house.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Sum {
    pub place: Vec3,
    lost: Vec3,
}

impl Sum {
    pub(crate) fn new(place: Vec3) -> Self {
        Self { place, lost: [0.0; 3] }
    }

    pub(crate) fn plus(self, way: Vec3) -> Self {
        let way = add(way, self.lost);
        let place = add(self.place, way);
        Self { place, lost: sub(way, sub(place, self.place)) }
    }
}
