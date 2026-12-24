//! The arrival of a piece: it waits at its start, flies, speeds up and stops dead.
//!
//! `slang/arrival.slang` holds the same function for the card.

use crate::evaluate::small;
use crate::operator::{Node, Operator, ParameterKind, Port, Value};
use bytemuck::{Pod, Zeroable};
use rendom_core::attribute::Kind;
use rendom_core::math::{Turn, Vec3, mix, turn_around};
use rendom_core::{Error, Failure, Name, PieceNow, PieceRest, Strikes, Tick};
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
        let wrong = |name: &str| {
            Error::new(
                Failure::Refused,
                "operator.parameter",
                format!("\"{}\" needs a good \"{name}\"", node.name),
                "land: a strike or seconds; flight: seconds above 0; power: above 0",
            )
        };
        let get = |name: &str| node.set.get(&Name::new(name).expect("a valid name"));
        let above_zero = |name: &str| match get(name) {
            Some(Value::Number(x)) if x.is_finite() && *x > 0.0 => Ok(*x),
            _ => Err(wrong(name)),
        };
        let land = match get("land") {
            Some(Value::Time(when)) => when.resolve(strikes)?,
            Some(Value::Number(seconds)) => Tick::from_seconds(*seconds),
            _ => return Err(wrong("land")),
        };
        let flight = small(Tick::from_seconds(above_zero("flight")?))?;
        if flight == 0 {
            return Err(wrong("flight"));
        }
        Ok(Self {
            land: small(land)?,
            flight,
            power: above_zero("power")? as f32,
        })
    }
}

/// What the operator says about itself.
pub fn operator() -> Operator {
    let name = |text: &str| Name::new(text).expect("a valid name");
    let port = |text: &str, kind| Port {
        name: name(text),
        kind,
    };
    Operator {
        name: name("arrival"),
        about: "Flies from its start to its rest and stops dead. land: strike; flight: seconds; \
                power: 2.2 speeds up"
            .into(),
        file: "arrival.slang".into(),
        reads: vec![
            port("rest_place", Kind::Vec3),
            port("rest_turn", Kind::Turn),
            port("full_size", Kind::Vec3),
            port("birth", Kind::I32),
            port("arrive", Kind::I32),
            port("start_place", Kind::Vec3),
            port("spin", Kind::Vec3),
            port("lift", Kind::F32),
        ],
        writes: vec![
            port("place", Kind::Vec3),
            port("turn", Kind::Turn),
            port("size", Kind::Vec3),
        ],
        parameters: [
            (name("land"), ParameterKind::Time),
            (name("flight"), ParameterKind::Number),
            (name("power"), ParameterKind::Number),
        ]
        .into(),
    }
}

/// `a` after `b`.
fn turn_after(a: Turn, b: Turn) -> Turn {
    let [ax, ay, az, aw] = a;
    let [bx, by, bz, bw] = b;
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}

/// The piece at a tick. From its arrival on it is exactly at rest, bit for bit.
pub fn arrival(rest: &PieceRest, row: u32, start: &Start, with: &Arrival, tick: i32) -> PieceNow {
    // Whole numbers up to here, so that a late moment of the film is as exact as an early one.
    let left = i64::from(with.land) + i64::from(start.arrive) - i64::from(tick);
    let mut now = rest.resting(row);
    if left > 0 {
        let gone = 1.0 - (left as f32 / with.flight as f32).min(1.0);
        let way = gone.powf(with.power);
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
