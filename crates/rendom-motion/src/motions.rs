//! The other motions, written plainly for the processor. `slang/operators/` holds the same.
//!
//! Each takes a piece as the node before it left it, and gives it on. Whatever ends at rest
//! hands back the values of rest themselves and calculates nothing.

use crate::evaluate::{Needs, Step, Ticks, Window};
use crate::operator::{Operator, ParameterKind as P};
use rendom_core::attribute::{Column, Kind, Table};
use rendom_core::math::{Turn, Vec3, add, mix, scale, slerp, turn_around};
use rendom_core::{Error, Failure, Knob, TICKS_PER_SECOND, random};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::f32::consts::{PI, TAU};

const REST: [(&str, Kind); 3] = [
    ("rest_place", Kind::Vec3),
    ("rest_turn", Kind::Turn),
    ("full_size", Kind::Vec3),
];
/// The own axes of a piece, in the order of its sizes.
const AXES: &[Cow<str>] = &[Cow::Borrowed("x"), Cow::Borrowed("y"), Cow::Borrowed("z")];

pub(crate) fn flight(default: f32) -> Knob {
    let see = "how long one piece is on its way";
    Knob::number("flight", "s", [0.02, 600.0], default, see)
}

pub(crate) fn power(default: f32) -> Knob {
    let see = "1 is even, above 1 it speeds up into the hit, below 1 it slows down";
    Knob::number("power", "", [0.2, 8.0], default, see)
}

const NOW: [(&str, Kind); 3] = [
    ("place", Kind::Vec3),
    ("turn", Kind::Turn),
    ("size", Kind::Vec3),
];

/// A straight move that can be added to other straight moves in a graph.
pub fn slide_operator() -> Operator {
    Operator::engine(
        "slide",
        "Slides from an offset in world metres to the incoming place. Starts and stops dead",
        &[("place", Kind::Vec3)],
        &[("place", Kind::Vec3)],
        &[
            (P::Time, Knob::moment("at", "when the slide starts")),
            (P::Span, Knob::number("duration", "s", [0.01, 600.0], 1.0, "time spent sliding")),
            (P::Vector, Knob::three("offset", "m", [-10_000.0, 10_000.0], [0.0, 0.0, -3.2],
                "offset before the slide, from its final place")),
        ],
    )
}

pub(crate) fn slide<'a>(needs: &Needs<'a>) -> Result<Step<'a>, Error> {
    let (at, duration, offset) = (needs.tick("at"), needs.tick("duration"), needs.vector("offset"));
    Ok(Step::new(Window::default(), move |_, _, mut now, tick| {
        let gone = ((i64::from(tick) - i64::from(at)) as f32 / duration as f32).clamp(0.0, 1.0);
        now.place = std::array::from_fn(|i| now.place[i] + offset[i] * (1.0 - gone));
        now.at_rest = u32::from(now.at_rest != 0 && gone == 1.0);
        now
    }))
}

/// Hang and wait: lifts the piece to its own place in the air and lets it sway there.
pub fn hang_operator() -> Operator {
    Operator::engine(
        "hang",
        "From \"at\" on moves by hang_offset and sways there, until a strike",
        &[NOW[0], ("hang_offset", Kind::Vec3), ("seed", Kind::U32)],
        &NOW[..1],
        &[
            (P::Time, Knob::moment("at", "the moment it leaves its rest")),
            (
                P::Span,
                Knob::number(
                    "rise",
                    "s",
                    [0.0, 60.0],
                    1.0,
                    "how long it takes to its place in the air",
                ),
            ),
            (
                P::Vector,
                Knob::three(
                    "sway",
                    "m",
                    [-20.0, 20.0],
                    [0.05, 0.05, 0.15],
                    "how far it sways to each side in x, y and z",
                ),
            ),
            (
                P::Span,
                Knob::number("period", "s", [0.1, 600.0], 4.0, "how long one sway lasts").fine(),
            ),
        ],
    )
}

pub(crate) fn hang<'a>(needs: &Needs<'a>) -> Result<Step<'a>, Error> {
    let offsets = needs.vec3s("hang_offset")?;
    let (at, rise) = (needs.tick("at"), needs.tick("rise"));
    let (sway, period) = (needs.vector("sway"), needs.tick("period"));
    Ok(Step::new(
        Window {
            from: Ticks::at(i64::from(at) + 1),
            ..Window::default()
        },
        move |row, rest, mut now, tick| {
            let since = i64::from(tick) - i64::from(at);
            if since > 0 {
                let up = if rise > 0 {
                    (since as f32 / rise as f32).min(1.0)
                } else {
                    1.0
                };
                let beat = (since % i64::from(period)) as f32 / period as f32;
                let to: Vec3 = std::array::from_fn(|i| {
                    let phase = random::unit(random::of_element(rest.seed, 8 + i as u32));
                    offsets[row][i] + sway[i] * (TAU * (beat + phase)).sin()
                });
                now.place = add(now.place, scale(to, up * up * (3.0 - 2.0 * up)));
            }
            now
        },
    ))
}

/// Strike: drives all pieces home at once, from wherever they are, and stops them dead.
pub fn strike_operator() -> Operator {
    Operator::engine(
        "strike",
        "Drives every piece from where it is to its rest; all stop dead at \"land\"",
        &[NOW, REST].concat(),
        &NOW,
        &[
            (
                P::Time,
                Knob::moment("land", "the moment all pieces stop dead at home"),
            ),
            (P::Span, flight(0.4)),
            (P::Number, power(3.0)),
        ],
    )
}

pub(crate) fn strike<'a>(needs: &Needs<'a>) -> Result<Step<'a>, Error> {
    let (land, flight) = (needs.tick("land"), needs.tick("flight"));
    let power = needs.number("power");
    Ok(Step::new(
        Window {
            from: Ticks::at(i64::from(land) - i64::from(flight) + 1),
            rest: Ticks::at(land.into()),
            ..Window::default()
        },
        move |row, rest, mut now, tick| {
            let left = i64::from(land) - i64::from(tick);
            if left <= 0 {
                return rest.resting(row as u32);
            }
            if left < i64::from(flight) {
                let way = way_gone(left, flight, power);
                now.place = mix(now.place, rest.rest_place, way);
                now.turn = slerp(now.turn, rest.rest_turn, way);
            }
            now
        },
    ))
}

/// Dead stop: ends any motion in one tick.
pub fn stop_operator() -> Operator {
    Operator::engine(
        "stop",
        "From \"at\" on every piece is exactly at rest, whatever moved it before",
        &[NOW, REST].concat(),
        &NOW,
        &[(
            P::Time,
            Knob::moment("at", "the moment everything stands still"),
        )],
    )
}

pub(crate) fn stop<'a>(needs: &Needs<'a>) -> Result<Step<'a>, Error> {
    let at = needs.tick("at");
    Ok(Step::new(
        Window {
            from: Ticks::at(at.into()),
            rest: Ticks::at(at.into()),
            ..Window::default()
        },
        move |row, rest, now, tick| {
            if tick < at {
                now
            } else {
                rest.resting(row as u32)
            }
        },
    ))
}

/// Fall: thrown off, slowed by the air to the side, pulled down, lying still on the floor.
pub fn fall_operator() -> Operator {
    Operator::engine(
        "fall",
        "Falls from \"at\" + fall_after with fall_speed (m/s), turning by tumble (radians/s), and \
         lies still on the floor",
        &[
            NOW[0],
            NOW[1],
            ("full_size", Kind::Vec3),
            ("fall_after", Kind::I32),
            ("fall_speed", Kind::Vec3),
            ("tumble", Kind::Vec3),
        ],
        &NOW[..2],
        &[
            (
                P::Time,
                Knob::moment("at", "the moment the first piece breaks off"),
            ),
            (
                P::Number,
                Knob::number(
                    "floor",
                    "m",
                    [-10_000.0, 10_000.0],
                    0.0,
                    "the height it lies still on",
                ),
            ),
            (
                P::Number,
                Knob::number(
                    "gravity",
                    "m/s2",
                    [0.1, 100.0],
                    9.81,
                    "low floats down, high drops hard",
                ),
            ),
            (
                P::Number,
                Knob::number(
                    "drag",
                    "1/s",
                    [0.0, 20.0],
                    0.5,
                    "how soon the air stops its way to the side",
                )
                .fine(),
            ),
        ],
    )
}

pub(crate) fn fall<'a>(needs: &Needs<'a>) -> Result<Step<'a>, Error> {
    let after = needs.i32s("fall_after")?;
    let speeds = needs.vec3s("fall_speed")?;
    let tumbles = needs.vec3s("tumble")?;
    let at = needs.tick("at");
    let (gravity, drag) = (needs.number("gravity"), needs.number("drag"));
    let floor = needs.number("floor");
    let (rests, sizes) = (needs.vec3s("rest_place")?, needs.vec3s("full_size")?);
    // When a piece that falls from its rest lies still. The card may take a bit more or less, so a little later.
    let lies = (0..after.len()).map(|row| {
        let up = speeds[row][2];
        let [wide, deep, tall] = sizes[row];
        let high = rests[row][2] - (floor + 0.5 * wide.min(deep).min(tall));
        let root = (up * up + 2.0 * gravity * high).max(0.0).sqrt();
        let touch = if up > 0.0 {
            (up + root) / gravity
        } else if high > 0.0 {
            2.0 * high / (root - up)
        } else {
            0.0
        };
        let ticks = (f64::from(touch) * 1.001 + 0.01) * TICKS_PER_SECOND as f64;
        i64::from(at) + i64::from(after[row]) + ticks.ceil() as i64
    });
    Ok(Step::new(
        Window {
            from: Ticks::column(after, i64::from(at) + 1, false),
            done: Ticks::Own(lies.collect()),
            ..Window::default()
        },
        move |row, rest, mut now, tick| {
            let since = i64::from(tick) - i64::from(at) - i64::from(after[row]);
            if since <= 0 {
                return now;
            }
            let [x, y, up] = speeds[row];
            let [wide, deep, tall] = rest.full_size;
            let ground = floor + 0.5 * wide.min(deep).min(tall);
            let high = now.place[2] - ground;
            // The later zero of high + up * q - gravity / 2 * q * q.
            let square = up * up + 2.0 * gravity * high;
            let touch = if square <= 0.0 || (high <= 0.0 && up <= 0.0) {
                0.0
            } else if up > 0.0 {
                (up + square.sqrt()) / gravity
            } else {
                2.0 * high / (square.sqrt() - up)
            };
            let seconds = since as f32 / TICKS_PER_SECOND as f32;
            let q = seconds.min(touch);
            let lost = drag * q;
            let side = if lost < 0.1 {
                q * (1.0
                    - lost / 2.0 * (1.0 - lost / 3.0 * (1.0 - lost / 4.0 * (1.0 - lost / 5.0))))
            } else {
                (1.0 - (-lost).exp()) / drag
            };
            now.place[0] += x * side;
            now.place[1] += y * side;
            if touch > 0.0 {
                now.place[2] = if seconds >= touch {
                    ground
                } else {
                    now.place[2] + (up - 0.5 * gravity * q) * q
                };
            }
            let tumble = tumbles[row];
            let rate = tumble.iter().map(|x| x * x).sum::<f32>().sqrt();
            if rate > 0.0 {
                let turned = turn_around(scale(tumble, 1.0 / rate), rate * q);
                now.turn = turn_after(now.turn, turned);
            }
            now
        },
    ))
}

/// Swap: two pieces change places and pass around each other.
pub fn swap_operator() -> Operator {
    Operator::engine(
        "swap",
        "Flies to swap_place and swap_turn and stops there dead at \"land\"; a piece whose \
         swap_place is its rest stays",
        &[
            NOW[0],
            NOW[1],
            REST[0],
            REST[1],
            ("swap_place", Kind::Vec3),
            ("swap_turn", Kind::Turn),
        ],
        &NOW[..2],
        &[
            (
                P::Time,
                Knob::moment("land", "the moment both stop dead in the other's place"),
            ),
            (P::Span, flight(1.0)),
            (P::Number, power(2.0)),
            (
                P::Number,
                Knob::number(
                    "side",
                    "m",
                    [-100.0, 100.0],
                    1.0,
                    "how wide the two pass around each other",
                ),
            ),
        ],
    )
}

pub(crate) fn swap<'a>(needs: &Needs<'a>) -> Result<Step<'a>, Error> {
    let places = needs.vec3s("swap_place")?;
    let turns = needs.turns("swap_turn")?;
    let rests = needs.vec3s("rest_place")?;
    let rest_turns = needs.table.turns("rest_turn");
    let (land, flight) = (needs.tick("land"), needs.tick("flight"));
    let (power, side) = (needs.number("power"), needs.number("side"));
    let stays = move |row: usize| {
        places[row] == rests[row]
            && turns[row] == rest_turns.map_or(rendom_core::math::UPRIGHT, |turns| turns[row])
    };
    let start = i64::from(land) - i64::from(flight) + 1;
    let starts = (0..rests.len()).map(|row| if stays(row) { i64::MAX } else { start });
    Ok(Step::new(
        Window {
            from: Ticks::Own(starts.collect()),
            done: Ticks::at(land.into()),
            ..Window::default()
        },
        move |row, rest, mut now, tick| {
            let left = i64::from(land) - i64::from(tick);
            if stays(row) || left >= i64::from(flight) {
                return now;
            }
            if left <= 0 {
                (now.place, now.turn) = (places[row], turns[row]);
                return now;
            }
            let way = way_gone(left, flight, power);
            let along: Vec3 = std::array::from_fn(|i| places[row][i] - rest.rest_place[i]);
            let wide = (along[1] * along[1] + along[0] * along[0]).sqrt();
            let right = if wide > 0.001 {
                [along[1] / wide, -along[0] / wide, 0.0]
            } else if along[2] < 0.0 {
                [-1.0, 0.0, 0.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            let aside = scale(right, side * (PI * way).sin());
            now.place = add(mix(now.place, places[row], way), aside);
            now.turn = slerp(now.turn, turns[row], way);
            now
        },
    ))
}

/// Fills `swap_place` and `swap_turn`: the two pieces of each pair, named by `id`, change places.
/// All others get their own rest and stay. Sizes are not compared: a piece keeps its own.
pub fn with_swaps(table: Table, pairs: &[[u32; 2]]) -> Result<Table, Error> {
    if let Some(error) = Error::all(table.check_pieces()) {
        return Err(error);
    }
    let ids = table.u32s("id").unwrap_or_default();
    let rows: BTreeMap<u32, usize> = ids.iter().enumerate().map(|(row, id)| (*id, row)).collect();
    let mut from: Vec<usize> = (0..ids.len()).collect();
    for [a, b] in pairs {
        let row = |id: &u32| {
            rows.get(id).copied().ok_or_else(|| {
                Error::new(
                    Failure::NotFound,
                    "operator.unknown_piece",
                    format!("no piece has the id {id}"),
                    "name two pieces by the attribute \"id\" of the table",
                )
            })
        };
        let (a, b) = (row(a)?, row(b)?);
        if a == b || from[a] != a || from[b] != b {
            return Err(Error::new(
                Failure::Refused,
                "operator.swap_twice",
                format!("the piece {} or {} is in two swaps", ids[a], ids[b]),
                "name each piece in one pair only",
            ));
        }
        from.swap(a, b);
    }
    let places = table.vec3s("rest_place").unwrap_or_default();
    let turns = table.turns("rest_turn");
    let turn = |row: usize| turns.map_or(rendom_core::math::UPRIGHT, |turns| turns[row]);
    let places = from.iter().map(|row| places[*row]).collect();
    let turns = from.iter().map(|row| turn(*row)).collect();
    Ok(table
        .with("swap_place", Column::Vec3(places))
        .with("swap_turn", Column::Turn(turns)))
}

/// Grow in: one size opens from zero to full, out of the anchor.
pub fn grow_operator() -> Operator {
    Operator::engine(
        "grow",
        "Opens along one own axis out of the anchor and is full at \"land\" + arrive; the other \
         two sizes stay",
        &[NOW[2], ("arrive", Kind::I32)],
        &NOW[2..],
        &[
            (
                P::Time,
                Knob::moment("land", "the moment the last piece is full"),
            ),
            (
                P::Number,
                Knob::word("axis", AXES, "z", "the own direction it grows in"),
            ),
            (P::Span, flight(1.0)),
            (P::Number, power(1.0)),
        ],
    )
}

pub(crate) fn grow<'a>(needs: &Needs<'a>) -> Result<Step<'a>, Error> {
    let arrive = needs.arrive()?;
    let (land, flight) = (needs.tick("land"), needs.tick("flight"));
    let (power, axis) = (needs.number("power"), needs.number("axis") as usize);
    Ok(Step::new(
        Window {
            until: Ticks::column(arrive, land.into(), true),
            waits: Ticks::column(arrive, i64::from(land) - i64::from(flight), true),
            ..Window::default()
        },
        move |row, _, mut now, tick| {
            let left = i64::from(land) + i64::from(arrive[row]) - i64::from(tick);
            if left > 0 {
                now.size[axis] *= way_gone(left, flight, power);
            }
            now
        },
    ))
}

/// Progress of a flight that ends in `left` ticks: 0 at its start, 1 at its end.
pub(crate) fn way_gone(left: i64, flight: i32, power: f32) -> f32 {
    (1.0 - (left as f32 / flight as f32).min(1.0)).powf(power)
}

/// `a` after `b`.
pub(crate) fn turn_after(a: Turn, b: Turn) -> Turn {
    let [ax, ay, az, aw] = a;
    let [bx, by, bz, bw] = b;
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}
