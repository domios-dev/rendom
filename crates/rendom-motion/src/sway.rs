//! Sway: wind leans the copies of a model. Gusts run over the field, so neighbours bow one after the other, and each
//! copy trembles a little by itself.

use crate::evaluate::{Needs, Step, Window};
use crate::noise::vector;
use crate::operator::{Operator, ParameterKind as P};
use rendom_core::attribute::Kind;
use rendom_core::math::Vec3;
use rendom_core::time::TICKS_PER_SECOND;
use rendom_core::{Error, Knob, PieceRest};

/// Gusts change into others while they run, within this time.
const GUST: i32 = 3 * TICKS_PER_SECOND as i32;

/// Its name.
pub const NAME: &str = "sway";

/// What the operator says about itself.
pub fn operator() -> Operator {
    Operator::engine(
        NAME,
        "Wind leans copies of a model, grass or trees, in gusts that run over the field. The foot stands still. It never rests",
        &[("rest_place", Kind::Vec3), ("seed", Kind::U32), ("lean", Kind::Vec3)],
        &[("lean", Kind::Vec3)],
        &[
            (P::Vector, Knob::three("wind", "m/s", [-100.0, 100.0], [3.0, 1.0, 0.0], "where the gusts run and how fast, [right, away from the camera, up]")),
            (P::Number, Knob::number("strength", "", [0.0, 1.0], 0.12, "how far it leans on average: metres sideways for each metre of height")),
            (P::Number, Knob::number("gusts", "", [0.0, 3.0], 0.9, "0 an even wind, 1 from nearly still to twice as strong")),
            (P::Number, Knob::number("swirl", "m", [0.01, 10_000.0], 3.0, "how far it is from one gust to the next")),
            (P::Number, Knob::number("flutter", "", [0.0, 1.0], 0.025, "how much each copy trembles by itself")),
            (P::Span, Knob::number("quick", "s", [0.05, 60.0], 0.7, "how long one tremble takes; tall things are slow").fine()),
            (P::Number, Knob::number("which", "", [0.0, 1_000_000.0], 0.0, "another number is another wind").fine()),
        ],
    )
}

/// The parameters in the order of the shader.
#[derive(Debug, Clone, Copy)]
pub struct Wind {
    /// Metres in a second; what goes up counts for nothing.
    pub wind: Vec3,
    /// Lean on average.
    pub strength: f32,
    /// Share by which gusts change it.
    pub gusts: f32,
    /// Metres from one gust to the next.
    pub swirl: f32,
    /// Lean of a copy's own trembling.
    pub flutter: f32,
    /// Ticks of one tremble.
    pub quick: i32,
    /// Which of many winds.
    pub which: f32,
}

impl Wind {
    /// The lean of a copy at a tick; `lean` is that of its table.
    pub fn lean(&self, copy: &PieceRest, lean: Vec3, tick: i32) -> Vec3 {
        let which = self.which.to_bits();
        let seconds = tick as f32 / TICKS_PER_SECOND as f32;
        let speed = self.wind[0].hypot(self.wind[1]);
        let way = if speed > 0.0 { [self.wind[0] / speed, self.wind[1] / speed] } else { [1.0, 0.0] };
        let at = [0, 1].map(|i| (copy.rest_place[i] - self.wind[i] * seconds) / self.swirl);
        let beats = |tick: i32, period: i32| {
            (tick.div_euclid(period), tick.rem_euclid(period) as f32 / period as f32)
        };
        let (beat, part) = beats(tick, GUST);
        let cell = [at[0].floor() as i32, at[1].floor() as i32, 0, beat];
        let gust = vector(which, cell, [at[0] - at[0].floor(), at[1] - at[1].floor(), 0.0, part]);
        // each copy begins to tremble at another moment
        let (beat, part) = beats(tick + (copy.seed % self.quick as u32) as i32, self.quick);
        let own = [(copy.seed & 0xffff) as i32, (copy.seed >> 16) as i32, 1, beat];
        let own = vector(which, own, [0.0, 0.0, 0.0, part]);
        let along = self.strength * (1.0 + self.gusts * gust[0]);
        let across = 0.4 * self.strength * self.gusts * gust[1];
        [
            lean[0] + along * way[0] - across * way[1] + self.flutter * own[0],
            lean[1] + along * way[1] + across * way[0] + self.flutter * own[1],
            0.0,
        ]
    }
}

/// Places, turns and sizes stay as they come: a lean is no part of them.
pub(crate) fn step<'a>(_: &Needs<'a>) -> Result<Step<'a>, Error> {
    Ok(Step::new(Window::default(), |_, _, now, _| now))
}
