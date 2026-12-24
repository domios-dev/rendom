//! Noise: neighbours are pushed about alike, softly in space and time.

use crate::evaluate::{Needs, Step, Window};
use crate::operator::{Operator, ParameterKind as P};
use rendom_core::attribute::Kind;
use rendom_core::math::{Vec3, add, scale};
use rendom_core::{Error, random};

/// What the operator says about itself.
pub fn operator() -> Operator {
    Operator::engine(
        "noise",
        "Pushes pieces or points about by up to \"amount\" metres in each direction. swirl: metres \
         over which the push changes; period: seconds in which it changes; which: another number \
         is another noise. It never rests by itself: put a strike or a stop after it",
        &[("place", Kind::Vec3), ("rest_place", Kind::Vec3)],
        &[("place", Kind::Vec3)],
        &[
            ("amount", P::Number),
            ("swirl", P::Number),
            ("period", P::Span),
            ("which", P::Number),
        ],
    )
}

pub(crate) fn step<'a>(needs: &Needs<'a>) -> Result<Step<'a>, Error> {
    let (amount, swirl) = (needs.number("amount"), needs.number("swirl"));
    let (period, which) = (needs.tick("period"), needs.number("which").to_bits());
    Ok(Step::new(
        Window::default(),
        move |_, rest, mut now, tick| {
            let at = rest.rest_place.map(|x| x / swirl);
            let beat = tick.rem_euclid(period) as f32 / period as f32;
            let cell = [
                at[0].floor() as i32,
                at[1].floor() as i32,
                at[2].floor() as i32,
                tick.div_euclid(period),
            ];
            let part = [
                at[0] - at[0].floor(),
                at[1] - at[1].floor(),
                at[2] - at[2].floor(),
                beat,
            ];
            now.place = add(now.place, scale(vector(which, cell, part), amount));
            now
        },
    ))
}

/// Mixes the random vectors at the 16 corners of a cell of space and time. Each part of the
/// result lies between -1 and 1.
fn vector(which: u32, cell: [i32; 4], part: [f32; 4]) -> Vec3 {
    let soft = part.map(|t| t * t * t * (t * (t * 6.0 - 15.0) + 10.0));
    let mut sum = [0.0; 3];
    for corner in 0..16 {
        let mut near = 1.0;
        let mut at = [0; 4];
        for axis in 0..4 {
            let side = corner >> axis & 1;
            at[axis] = cell[axis].wrapping_add(side) as u32;
            near *= if side == 1 {
                soft[axis]
            } else {
                1.0 - soft[axis]
            };
        }
        let h = random::of_sample(which.into(), at[3], [at[0], at[1]], at[2], 0);
        for (axis, sum) in sum.iter_mut().enumerate() {
            *sum += ((h >> (10 * axis) & 1023) as f32 / 511.5 - 1.0) * near;
        }
    }
    sum
}
