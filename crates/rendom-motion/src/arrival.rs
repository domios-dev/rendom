//! The arrival of a piece: it waits at its start, flies, speeds up and stops dead.
//!
//! `slang/arrival.slang` holds the same function for the card.

use crate::evaluate::{Needs, Step, Ticks, Window};
use crate::motions::{flight, power, turn_after, way_gone};
use crate::operator::{Finished, Node, Operator, ParameterKind as P};
use bytemuck::{Pod, Zeroable};
use rendom_core::attribute::Kind;
use rendom_core::math::{Vec3, mix, turn_around};
use rendom_core::{Error, Knob, Name, PieceNow, PieceRest, Strikes};
use std::f32::consts::PI;

/// The parameters of an arrival with all times as finished ticks.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct Arrival {
    /// The strike at which the pieces with `arrive` 0 stop.
    pub land: i32,
    /// Length of the flight in ticks, above 0.
    pub flight: i32,
    /// Progress is the elapsed share of the flight to this power; above 1 it speeds up.
    pub power: f32,
}

/// What an arrival needs to know of a piece besides its rest.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Start {
    /// Where the piece waits.
    pub start_place: Vec3,
    /// Turn it still has to lose, in radians around its own X, Y and Z; applied X first.
    pub spin: Vec3,
    /// Height of the arc over the straight way, in metres.
    pub lift: f32,
    /// Ticks from the strike to the arrival of this piece; mostly below 0.
    pub arrive: i32,
}

impl Arrival {
    /// The finished parameters of a node: strikes looked up, seconds as ticks. The one place that
    /// knows what is allowed for `land`, `flight` and `power`.
    pub fn of(node: &Node, strikes: &Strikes) -> Result<Self, Error> {
        let set = operator().finish(node, strikes)?;
        let get = |name: &str| set[&Name::new(name).expect("a valid name")];
        let (Finished::Tick(land), Finished::Tick(flight), Finished::Number(power)) =
            (get("land"), get("flight"), get("power"))
        else {
            unreachable!("the kinds are declared below")
        };
        Ok(Self {
            land,
            flight,
            power,
        })
    }
}

/// What the operator says about itself.
pub fn operator() -> Operator {
    Operator::engine(
        "arrival",
        "Flies from its start to its rest and stops dead. With an input it does what the input says until it takes off",
        &[
            ("place", Kind::Vec3),
            ("turn", Kind::Turn),
            ("size", Kind::Vec3),
            ("rest_place", Kind::Vec3),
            ("rest_turn", Kind::Turn),
            ("full_size", Kind::Vec3),
            ("birth", Kind::I32),
            ("arrive", Kind::I32),
            ("start_place", Kind::Vec3),
            ("spin", Kind::Vec3),
            ("lift", Kind::F32),
        ],
        &[
            ("place", Kind::Vec3),
            ("turn", Kind::Turn),
            ("size", Kind::Vec3),
        ],
        &[
            (
                P::Time,
                Knob::moment("land", "the moment the last pieces stop dead in place"),
            ),
            (P::Span, flight(0.62)),
            (P::Number, power(2.2)),
        ],
    )
}

pub(crate) fn step<'a>(needs: &Needs<'a>) -> Result<Step<'a>, Error> {
    let with = Arrival {
        land: needs.tick("land"),
        flight: needs.tick("flight"),
        power: needs.number("power"),
    };
    let (places, spins) = (needs.vec3s("start_place")?, needs.vec3s("spin")?);
    let (lifts, arrive) = (needs.f32s("lift")?, needs.arrive()?);
    let follows = needs.inputs > 0;
    let (land, flight) = (i64::from(with.land), i64::from(with.flight));
    Ok(Step::new(
        Window {
            from: if follows {
                Ticks::column(arrive, land - flight + 1, true)
            } else {
                Ticks::at(i64::MIN)
            },
            rest: Ticks::column(arrive, land, true),
            waits: Ticks::column(arrive, land - flight, true),
            ..Window::default()
        },
        move |row, rest, now, tick| {
            if follows && land + i64::from(arrive[row]) - i64::from(tick) >= flight {
                return now;
            }
            let start = Start {
                start_place: places[row],
                spin: spins[row],
                lift: lifts[row],
                arrive: arrive[row],
            };
            arrival(rest, row as u32, &start, &with, tick)
        },
    ))
}

/// The piece at a tick. From its arrival on it is exactly at rest, bit for bit.
pub fn arrival(rest: &PieceRest, row: u32, start: &Start, with: &Arrival, tick: i32) -> PieceNow {
    // Whole numbers up to here, so that a late moment of the film is as exact as an early one.
    let left = i64::from(with.land) + i64::from(start.arrive) - i64::from(tick);
    let mut now = rest.resting(row);
    if left > 0 {
        let way = way_gone(left, with.flight, with.power);
        let spin = |axis: Vec3, i: usize| turn_around(axis, start.spin[i] * (1.0 - way));
        let zy = turn_after(spin([0.0, 0.0, 1.0], 2), spin([0.0, 1.0, 0.0], 1));
        now.place = mix(start.start_place, rest.rest_place, way);
        now.place[2] += start.lift * (PI * way).sin();
        now.turn = turn_after(rest.rest_turn, turn_after(zy, spin([1.0, 0.0, 0.0], 0)));
        now.at_rest = 0;
    }
    if tick < rest.birth {
        now.size = [0.0; 3];
        now.at_rest = 0;
    }
    now
}
