//! Puff: dust that rises where something strikes. It shoots out flat, swells, hangs in the wind, sinks and thins out.
//!
//! When and where each grain is born and how far it is thrown stands in the table; `rendom table make NAME --builtin puffs`
//! makes one from the hits of a simulation. A grain is not there before its time and not after it.

use crate::evaluate::{Needs, Step, Ticks, Window};
use crate::operator::{Operator, ParameterKind as P};
use rendom_core::attribute::Kind;
use rendom_core::math::{add, scale};
use rendom_core::time::TICKS_PER_SECOND;
use rendom_core::{Error, Knob};

/// What the operator says about itself.
pub fn operator() -> Operator {
    let number = |name, unit, range, default, see| (P::Number, Knob::number(name, unit, range, default, see));
    let fine = |(kind, knob): (P, Knob)| (kind, knob.fine());
    Operator::engine(
        "puff",
        "Dust that rises where something strikes: born (ticks after \"at\") says when, throw (m) how far, lasts how long each grain stays",
        &[
            ("rest_place", Kind::Vec3),
            ("radius", Kind::F32),
            ("born", Kind::I32),
            ("throw", Kind::Vec3),
            ("lasts", Kind::F32),
        ],
        &[("place", Kind::Vec3), ("radius", Kind::F32)],
        &[
            (P::Time, Knob::moment("at", "the moment the fall begins, the same as that of its simulation")),
            (
                P::Span,
                Knob::number("life", "s", [0.1, 60.0], 6.0, "how long the dust hangs: 1 gone at once, 6 stone dust, 20 a fog that stays"),
            ),
            number("force", "times", [0.0, 5.0], 1.0, "how far a strike drives the dust out"),
            number("carry", "share", [0.0, 1.0], 1.0, "how freely a grain follows scene wind"),
            (
                P::Vector,
                Knob::three("wind", "m/s", [-100.0, 100.0], [0.4, 0.0, 0.0], "where it drifts and how fast, [right, away from the camera, up]"),
            ),
            number("sink", "m/s", [-10.0, 10.0], 0.1, "how fast it settles; below 0 it rises like smoke"),
            number("curl", "m", [0.0, 100.0], 0.5, "how far it is swirled about: 0 a smooth cloud, 0.5 billows"),
            fine(number("swirl", "m", [0.01, 1000.0], 3.0, "how large the swirls are")),
            fine(number("brake", "s", [0.01, 60.0], 0.5, "how soon the air stops the burst")),
        ],
    )
}

pub(crate) fn step<'a>(needs: &Needs<'a>) -> Result<Step<'a>, Error> {
    let (at, life) = (needs.tick("at"), needs.tick("life"));
    let (force, wind, sink) = (needs.number("force"), needs.vector("wind"), needs.number("sink"));
    let (curl, swirl, brake) = (needs.number("curl"), needs.number("swirl"), needs.number("brake"));
    let (born, throw, lasts) = (needs.i32s("born")?, needs.vec3s("throw")?, needs.f32s("lasts")?);
    let whole = move |row: usize| (life as f32 * lasts[row]) as i64;
    let gone = (0..born.len()).map(|row| i64::from(at) + i64::from(born[row]) + whole(row).max(0));
    let window = Window {
        waits: Ticks::column(born, i64::from(at), false),
        hidden: Ticks::column(born, i64::from(at), false),
        done: Ticks::Own(gone.collect()),
        ..Window::default()
    };
    Ok(Step::new(window, move |row, rest, mut now, tick| {
        let since = i64::from(tick) - i64::from(at) - i64::from(born[row]);
        let whole = whole(row);
        let radius = now.size;
        now.place = rest.rest_place;
        now.size = [0.0; 3];
        if since <= 0 || since >= whole {
            return now;
        }
        let (age, part) = (since as f32 / TICKS_PER_SECOND as f32, since as f32 / whole as f32);
        let mut to = add(rest.rest_place, scale(throw[row], force * age / (age + brake)));
        let taken = age * age / (age + 1.0);
        to = add(to, scale(wind, taken));
        to[2] -= sink * taken;
        let [x, y, z] = to.map(|x| x / swirl);
        let slow = 0.6 * age;
        let way = [
            (2.1 * y + slow).sin() + 0.5 * (4.7 * z - slow).sin(),
            (2.3 * z - slow).sin() + 0.5 * (4.3 * x + slow).sin(),
            0.5 * (1.9 * x + 1.7 * y + slow).sin(),
        ];
        now.place = add(to, scale(way, curl * age / (age + 1.5)));
        let left = 1.0 - part;
        let swells = (age / 0.12).min(1.0).sqrt() * (0.45 + 0.55 * age / (age + brake)) * left.sqrt();
        now.size = radius.map(|radius| radius * swells);
        now
    }))
}
