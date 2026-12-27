//! Drift: wind carries points through a box of air without end. Who leaves it on one side comes in on the other, and is
//! smaller near the sides, so nobody sees it come or go.

use crate::evaluate::{Needs, Step, Window};
use crate::operator::{Operator, ParameterKind as P};
use rendom_core::attribute::Kind;
use rendom_core::math::{add, scale};
use rendom_core::time::TICKS_PER_SECOND;
use rendom_core::{Error, Knob};

/// What the operator says about itself.
pub fn operator() -> Operator {
    Operator::engine(
        "drift",
        "Wind carries points through a box of air without end: snow, ash, embers, dust. The column air_place is the middle of the box",
        &[
            ("place", Kind::Vec3),
            ("radius", Kind::F32),
            ("air_place", Kind::Vec3),
        ],
        &[("place", Kind::Vec3), ("radius", Kind::F32)],
        &[
            (
                P::Number,
                Knob::number("carry", "share", [0.0, 1.0], 1.0, "how freely a grain follows scene wind"),
            ),
            (
                P::Vector,
                Knob::three(
                    "wind",
                    "m/s",
                    [-100.0, 100.0],
                    [0.3, 0.0, -0.1],
                    "where it goes and how fast, [right, away from the camera, up]",
                ),
            ),
            (
                P::Vector,
                Knob::three(
                    "air",
                    "m",
                    [0.01, 100_000.0],
                    [20.0, 20.0, 20.0],
                    "size of the box the grains stay in; `scene motion add` takes that of the object",
                ),
            ),
            (
                P::Number,
                Knob::number(
                    "edge",
                    "m",
                    [0.001, 1_000.0],
                    1.0,
                    "how far from the sides grains begin to vanish; small shows a hard box",
                ),
            ),
        ],
    )
}

pub(crate) fn step<'a>(needs: &Needs<'a>) -> Result<Step<'a>, Error> {
    let (wind, air, edge) = (
        needs.vector("wind"),
        needs.vector("air"),
        needs.number("edge"),
    );
    let middles = needs.vec3s("air_place")?;
    Ok(Step::new(
        Window::default(),
        move |row, _, mut now, tick| {
            let far = scale(wind, tick as f32 / TICKS_PER_SECOND as f32);
            let carried = add(now.place, far);
            let mut near = f32::INFINITY;
            for axis in 0..3 {
                let low = middles[row][axis] - 0.5 * air[axis];
                let mut at = carried[axis] - low;
                at -= air[axis] * (at / air[axis]).floor();
                near = near.min(at.min(air[axis] - at));
                now.place[axis] = low + at;
            }
            now.size = now.size.map(|size| size * (near / edge).clamp(0.0, 1.0));
            now
        },
    ))
}
