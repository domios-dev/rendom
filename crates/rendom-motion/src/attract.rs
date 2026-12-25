//! Attract: draws pieces or points towards a place, a line, a surface, or each one to a place of its own.
//!
//! No force and no speed that would have to be added up: the share of the way that is gone follows from the moment alone.

use crate::evaluate::{Needs, Step, Ticks, Window};
use crate::field::{self, Field, length};
use crate::operator::{Operator, ParameterKind as P};
use rendom_core::attribute::Kind;
use rendom_core::math::{Vec3, add, dot, mix, scale, sub};
use rendom_core::{Error, Knob, random};
use std::borrow::Cow;

const TARGETS: &[Cow<str>] = &[
    Cow::Borrowed("point"),
    Cow::Borrowed("line"),
    Cow::Borrowed("own"),
    Cow::Borrowed("ball"),
    Cow::Borrowed("box"),
    Cow::Borrowed("floor"),
    Cow::Borrowed("film"),
];
/// The random number that shares out `spread`; `hang` has 8 to 10.
const DELAY: u32 = 11;

/// What the operator says about itself.
pub fn operator() -> Operator {
    Operator::engine(
        "attract",
        "Draws pieces or points from \"at\" on towards a point, a line, a surface, or each one to its own attract_place",
        &[
            ("place", Kind::Vec3),
            ("rest_place", Kind::Vec3),
            ("seed", Kind::U32),
            ("reach", Kind::F32),
            ("attract_place", Kind::Vec3),
        ],
        &[("place", Kind::Vec3)],
        &[
            (P::Time, Knob::moment("at", "the moment the first ones feel it")),
            (
                P::Number,
                Knob::word(
                    "to",
                    TARGETS,
                    "point",
                    "where they go; `own` is the column attract_place, or home without it",
                ),
            ),
            (P::Vector, field::middle()),
            (P::Vector, field::size()),
            (
                P::Span,
                Knob::number("takes", "s", [0.02, 600.0], 1.0, "how long one is on its way"),
            ),
            (
                P::Number,
                Knob::number(
                    "pull",
                    "share",
                    [0.0, 1.0],
                    1.0,
                    "how much of the way they go: 1 arrives, 0.5 gathers half way",
                ),
            ),
            (
                P::Span,
                Knob::number(
                    "spread",
                    "s",
                    [0.0, 600.0],
                    0.0,
                    "how long after the first ones the last ones set out",
                ),
            ),
            (
                P::Number,
                Knob::number(
                    "far",
                    "m",
                    [0.01, 100_000.0],
                    10_000.0,
                    "those farther away stay where they are; from half of it on they feel less",
                )
                .fine(),
            ),
            (P::Number, field::gap().fine()),
            (
                P::Number,
                crate::motions::power(2.0).fine(),
            ),
        ],
    )
}

/// `None`: the field is the film's own, and only the card knows it.
pub(crate) fn step<'a>(needs: &Needs<'a>) -> Result<Option<Step<'a>>, Error> {
    let to = needs.number("to") as u32;
    let field = match to {
        0..=2 => None,
        _ => match Field::of(needs, to - 3) {
            None => return Ok(None),
            field => field,
        },
    };
    let own = needs.table.vec3s("attract_place");
    let (at, takes, spread) = (needs.tick("at"), needs.tick("takes"), needs.tick("spread"));
    let (middle, size) = (needs.vector("middle"), needs.vector("size"));
    let (pull, power) = (needs.number("pull"), needs.number("power"));
    let (far, gap) = (needs.number("far"), needs.number("gap"));
    let reach = needs.reach();
    Ok(Some(Step::new(
        Window {
            from: Ticks::at(i64::from(at) + 1),
            ..Window::default()
        },
        move |row, rest, mut now, tick| {
            let late = random::unit(random::of_element(rest.seed, DELAY)) * spread as f32;
            let since = i64::from(tick) - i64::from(at) - i64::from(late as i32);
            if since <= 0 {
                return now;
            }
            let place = now.place;
            let target = match (to, &field) {
                (0, _) => middle,
                (1, _) => on_line(place, middle, size),
                (2, _) => own.map_or(rest.rest_place, |own| own[row]),
                (_, Some(field)) => field.onto(place, reach(row, &now) + gap),
                _ => unreachable!("the film's own field has no plain version"),
            };
            let feels = 1.0 - soft((length(sub(target, place)) / far - 0.5) * 2.0);
            let gone = (since.min(i64::from(takes)) as f32 / takes as f32).min(1.0);
            let share = pull * feels * gone.powf(power);
            now.place = match share >= 1.0 {
                true => target,
                false => mix(place, target, share),
            };
            now
        },
    )))
}

/// The nearest place on the line through `middle` that is as long as `size` says along each axis.
fn on_line(place: Vec3, middle: Vec3, size: Vec3) -> Vec3 {
    let square = dot(size, size);
    if square <= 0.0 {
        return middle;
    }
    let share = dot(sub(place, middle), size) / square;
    add(middle, scale(size, share.clamp(-0.5, 0.5)))
}

fn soft(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}
