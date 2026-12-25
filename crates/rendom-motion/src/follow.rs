//! Follow a distance field: slide along it, stop at it, keep a distance, or only stay out of it.
//!
//! `keep` and `clear` know the place now and nothing else. Whoever slides or stops has a story: a stone that went over
//! the top of a ball is not to be found under it. So the story is told anew for each moment, **from `at` on, in at most
//! [`STEPS`] steps**: at each one the nodes before are asked where the piece would be, it goes as far as they went, and is
//! led out of the surface. The steps lie at fixed moments, so every later moment tells the same story and goes on with it.
//! No other frame is asked, and a moment asked alone gives the same place.
//!
//! The price: the nodes before it are calculated up to [`STEPS`] times for each piece. So a graph may hold only one such
//! node. Near the surface a step is cut into up to [`PIECES`] pieces of a 480th of a second, straight on between the two
//! places known; that asks the surface more often, but not the nodes before. So up to a `lasts` of 8 s a longer one is no
//! coarser; beyond that a piece of a step is `lasts` / 3840, at 20 s 5 ms. **What goes through:** who flies farther in one
//! piece of a step than half the thickness of a thing, its own `reach` and `gap` together. After `lasts` the piece goes on
//! beside its old way in one step.

use crate::evaluate::{Needs, Step, Ticks, Window};
use crate::field::{self, Field};
use crate::operator::{Node, Operator, ParameterKind as P, Value};
use rendom_core::attribute::Kind;
use rendom_core::math::{add, scale, sub};
use rendom_core::{Error, Failure, Knob, Name};
use std::borrow::Cow;

/// The most steps of a story.
pub const STEPS: i32 = 240;
/// The most pieces of a step near the surface.
pub const PIECES: i32 = 16;
/// How long such a piece lasts if there are enough of them, in ticks.
const PIECE: i32 = 100;

const WAYS: &[Cow<str>] = &[
    Cow::Borrowed("slide"),
    Cow::Borrowed("stop"),
    Cow::Borrowed("keep"),
    Cow::Borrowed("clear"),
];

/// What the operator says about itself.
pub fn operator() -> Operator {
    Operator::engine(
        "follow",
        "From \"at\" on leads pieces or points along a surface that they would go through",
        &[("place", Kind::Vec3), ("reach", Kind::F32)],
        &[("place", Kind::Vec3)],
        &[
            (
                P::Time,
                Knob::moment("at", "the moment they set out; before it the surface is not there for them"),
            ),
            (
                P::Number,
                Knob::word(
                    "way",
                    WAYS,
                    "slide",
                    "slide: flows round it; stop: stays where it touches; keep: always on the surface; clear: only pushed out of it",
                ),
            ),
            (
                P::Number,
                Knob::word(
                    "shape",
                    field::SHAPES,
                    "ball",
                    "what they meet: a simple shape, or `film`, the distance field of the film",
                ),
            ),
            (P::Vector, field::middle()),
            (P::Vector, field::size()),
            (P::Number, field::gap()),
            (
                P::Span,
                Knob::number(
                    "lasts",
                    "s",
                    [0.01, 600.0],
                    2.0,
                    "how long they slide or stop; short is finer, long misses thin things",
                ),
            ),
        ],
    )
}

/// Does this node ask the nodes before it at other moments?
pub(crate) fn walks(node: &Node) -> bool {
    let way = Name::new("way").ok().and_then(|way| node.set.get(&way));
    let quiet = |value: &Value| matches!(value, Value::Time(when) if ["keep", "clear"].contains(&when.to_string().as_str()));
    node.operator.as_str() == "follow" && !way.is_some_and(quiet)
}

/// Two stories in each other would take [`STEPS`] times [`STEPS`] steps.
pub(crate) fn check(nodes: &[Node]) -> Option<Error> {
    let mut walking = nodes.iter().filter(|node| walks(node));
    let (first, second) = (walking.next()?, walking.next()?);
    Some(Error::new(
        Failure::Refused,
        "operator.follow_twice",
        format!("\"{}\" and \"{}\" both slide or stop", first.name, second.name),
        "give the second one \"way\": \"clear\" or \"keep\"",
    ))
}

/// `None`: the field is the film's own, and only the card knows it.
pub(crate) fn step<'a>(needs: &Needs<'a>) -> Option<Step<'a>> {
    let way = needs.number("way") as u32;
    let field = Field::of(needs, needs.number("shape") as u32)?;
    let (gap, at) = (needs.number("gap"), needs.tick("at"));
    let length = (needs.tick("lasts") / STEPS).max(1);
    // it hangs on the knob alone: a number that changed on the way would make the piece jump
    let pieces = ((length + PIECE - 1) / PIECE).min(PIECES);
    let reach = needs.reach();
    let window = Window {
        from: Ticks::at(i64::from(at) + 1),
        // slide and stop walk the way from `at` once more, so the steps before are asked at every tick of it
        looks_back: way <= 1,
        ..Window::default()
    };
    Some(Step::walking(window, move |row, _, mut now, tick, before| {
        let since = i64::from(tick) - i64::from(at);
        if since <= 0 {
            return now;
        }
        let room = reach(row, &now) + gap;
        if way >= 2 {
            now.place = match way {
                2 => field.onto(now.place, room),
                _ => field.clear(now.place, room),
            };
            return now;
        }
        let whole = (since - 1).min(i64::from(STEPS) * i64::from(length)) as i32 / length;
        let mut last = before(at).place;
        let mut place = last;
        'story: for i in 1..=whole + 1 {
            let next = match i <= whole {
                true => before(at + i * length).place,
                false => now.place,
            };
            // as long as nothing was met the piece is where the nodes before say, to the bit
            let there = match place == last {
                true => next,
                false => add(place, sub(next, last)),
            };
            last = next;
            let way_on = sub(there, place);
            // farther away than it goes: it can meet nothing
            if field.at(there).1 - room >= field::length(way_on) {
                place = there;
                continue;
            }
            let mut met = false;
            for piece in 1..=pieces {
                let goal = match piece == pieces && !met {
                    true => there,
                    false => add(place, scale(way_on, 1.0 / pieces as f32)),
                };
                place = field.clear(goal, room);
                met |= place != goal;
                if way == 1 && met {
                    break 'story;
                }
            }
        }
        now.place = place;
        now
    }))
}
