//! Tables that the engine makes itself, without a script: walls, round walls, and things scattered in the air.
//!
//! `"table": {"made_by": {"builtin": "wall", "with": {"course": 0.4}}}`. They go the way of the scripts: size from the
//! object, one file for equal values, `table.stale` when something has changed. The same values give the same bytes.

use crate::measure::number;
use crate::{refused, unknown};
use rendom_core::random::{of_element, unit};
use rendom_core::time::TICKS_PER_SECOND;
use rendom_core::{Column, Digest, Error, Knob, Setting, Table};
use serde_json::{Map, Value};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};

/// A table that the engine can make.
pub struct Builtin {
    pub name: &'static str,
    /// What one sees.
    pub about: &'static str,
    knobs: fn() -> Vec<Knob>,
    make: fn(&Given) -> Vec<Piece>,
}

/// All of them.
pub const BUILTINS: [Builtin; 3] = [
    Builtin {
        name: "wall",
        about: "Stones in rows that fill the size: one straight wall, or with `thick` a square tower of four walls",
        knobs: || wall_knobs(0.0),
        make: wall,
    },
    Builtin {
        name: "round_wall",
        about: "Stones in rows round a circle as wide as the size: a round tower, a well",
        knobs: || wall_knobs(0.5),
        make: round_wall,
    },
    Builtin {
        name: "scatter",
        about: "Small things spread by chance in the size: snow, ash, leaves",
        knobs: scatter_knobs,
        make: scatter,
    },
];

/// Raised when a table comes out differently, so that old ones count as old.
const EDITION: &str = "1";
/// What the maker of such a table is called where a script has its path.
const MARK: &str = "builtin:";
/// More pieces than this are a mistake in the knobs.
const MOST: usize = 200_000;

fn wall_knobs(thick: f32) -> Vec<Knob> {
    let thin = if thick == 0.0 {
        "how thick the wall is; 0 is one straight wall as deep as the size, above 0 it goes round all four sides"
    } else {
        "how thick the wall is"
    };
    let low = if thick == 0.0 { 0.0 } else { 0.02 };
    vec![
        Knob::number("stone", "m", [0.05, 20.0], 0.9, "how long a stone is"),
        Knob::number("course", "m", [0.03, 10.0], 0.45, "how high a row of stones is"),
        Knob::number("thick", "m", [low, 50.0], thick, thin),
        Knob::number("teeth", "m", [0.0, 20.0], 0.0, "how high the battlements on top are; 0 has none"),
        Knob::number("uneven", "", [0.0, 1.0], 0.3, "how much the stones differ in length"),
        Knob::number("over", "s", [0.0, 600.0], 2.0, "when they fly in: how long before the last stone the first one lands"),
        Knob::number("far", "m", [0.0, 1000.0], 30.0, "when they fly in: from how far away they come"),
        Knob::number("joint", "m", [0.0, 0.2], 0.008, "how wide the gap between two stones is").fine(),
        seed(),
    ]
}

fn scatter_knobs() -> Vec<Knob> {
    vec![
        Knob::number("count", "", [1.0, 50_000.0], 300.0, "how many are in the size at once"),
        Knob::number("grain", "m", [0.002, 5.0], 0.05, "how large one is"),
        Knob::number("uneven", "", [0.0, 1.0], 0.5, "how much they differ in size"),
        Knob::number("speed", "m/s", [0.0, 60.0], 1.4, "how fast they come down"),
        Knob::number("wind", "m/s", [-60.0, 60.0], 0.3, "how fast they go to the right"),
        Knob::number("over", "s", [0.0, 600.0], 6.0, "how long new ones come in from above"),
        Knob::number("birth", "s", [0.0, 40_000.0], 0.0, "nothing is there before this second of the film"),
        seed(),
    ]
}

fn seed() -> Knob {
    Knob::number("seed", "", [0.0, 16_777_216.0], 1.0, "another number is another chance").fine()
}

impl Builtin {
    pub fn named(name: &str) -> Result<&'static Self, Error> {
        BUILTINS.iter().find(|one| one.name == name).ok_or_else(|| {
            let known = BUILTINS.iter().map(|one| one.name);
            unknown("built-in table", name, known, "rendom guide list tables")
        })
    }

    pub fn knobs(&self) -> Vec<Knob> {
        (self.knobs)()
    }

    /// The value of every knob, checked. A value of the wrong kind is refused as one out of range.
    fn settings(&self, with: &Map<String, Value>) -> Result<BTreeMap<String, f64>, Error> {
        let knobs = self.knobs();
        let mut errors = Vec::new();
        for name in with.keys().filter(|name| !knobs.iter().any(|knob| knob.name == **name)) {
            let known = knobs.iter().map(|knob| knob.name.as_ref());
            errors.push(unknown("knob", name, known, format!("rendom guide list tables {}", self.name)));
        }
        let mut settings = BTreeMap::new();
        for knob in &knobs {
            let given = with.get(knob.name.as_ref()).map(|value| match value.as_f64() {
                Some(value) => Setting::Number(value as f32),
                None => Setting::Word(Cow::Owned(value.to_string())),
            });
            match knob.setting(given) {
                // The shortest number that means the same 32 bits, as it was written.
                Ok(Setting::Number(value)) => {
                    let plain = value.to_string().parse().expect("a number reads back");
                    settings.insert(knob.name.to_string(), plain);
                }
                Ok(_) => unreachable!("every knob here is a number"),
                Err(error) => errors.push(error),
            }
        }
        Error::all(errors).map_or(Ok(settings), Err)
    }
}

/// Name, digest of the way it is made, and all values of the built-in table that `made_by` asks for.
pub(crate) type Asked = (String, Digest, BTreeMap<String, Value>);

pub(crate) fn asked(name: &str, with: &Map<String, Value>) -> Result<Asked, Error> {
    let builtin = Builtin::named(name)?;
    let settings = builtin.settings(with)?;
    let settings = settings.into_iter().map(|(name, value)| (name, number(value))).collect();
    let code = Digest::of(format!("{name} {EDITION}").as_bytes());
    Ok((format!("{MARK}{name}"), code, settings))
}

/// Makes the table if its maker is one of the engine's.
pub(crate) fn make(maker: &str, parameters: &BTreeMap<String, Value>) -> Option<Result<Table, Error>> {
    let name = maker.strip_prefix(MARK)?;
    let work = || {
        let builtin = Builtin::named(name)?;
        let mut with: Map<String, Value> = parameters.clone().into_iter().collect();
        let size = with.remove("size").unwrap_or_default();
        let size = std::array::from_fn(|axis| size[axis].as_f64().unwrap_or(0.0));
        let given = Given { size, settings: builtin.settings(&with)? };
        let rough = given.count_at_most(name);
        if rough > MOST as f64 {
            return Err(refused(
                "table.too_many",
                format!("about {rough:.0} pieces in {size:?} m, more than {MOST}"),
                "take larger stones, or fewer",
            ));
        }
        Ok(table_of((builtin.make)(&given), name == "scatter"))
    };
    Some(work())
}

pub(crate) fn is_builtin(maker: &str) -> bool {
    maker.starts_with(MARK)
}

struct Given {
    size: [f64; 3],
    settings: BTreeMap<String, f64>,
}

impl Given {
    fn get(&self, knob: &str) -> f64 {
        self.settings[knob]
    }

    /// Chance number `which` of thing `id`, from 0 to 1.
    fn chance(&self, id: usize, which: u32) -> f64 {
        f64::from(unit(of_element(of_element(self.get("seed") as u32, id as u32), which)))
    }

    /// The same from -1 to 1.
    fn swing(&self, id: usize, which: u32) -> f64 {
        2.0 * self.chance(id, which) - 1.0
    }

    fn count_at_most(&self, name: &str) -> f64 {
        let [w, d, h] = self.size;
        if name == "scatter" {
            return self.get("count") * (1.0 + self.get("speed") * self.get("over") / h);
        }
        (h / self.get("course") + 1.0) * (2.0 * (w + d) / self.get("stone") + 8.0)
    }
}

/// One stone or flake, from the middle of the object.
struct Piece {
    place: [f64; 3],
    size: [f64; 3],
    /// Turn round the vertical axis.
    yaw: f64,
    /// Seconds from the strike to its arrival, never above 0; only stones have one.
    arrive: f64,
    start: [f64; 3],
    spin: [f64; 3],
    lift: f64,
    speed: [f64; 3],
}

impl Piece {
    fn at(place: [f64; 3], size: [f64; 3], yaw: f64) -> Self {
        Self { place, size, yaw, arrive: 0.0, start: place, spin: [0.0; 3], lift: 0.0, speed: [0.0; 3] }
    }
}

/// Heights of the rows from the foot: lower edge and height. The battlements are no row.
fn rows(given: &Given) -> (Vec<[f64; 2]>, f64) {
    let teeth = given.get("teeth").min(0.5 * given.size[2]);
    let body = given.size[2] - teeth;
    let count = (body / given.get("course")).round().max(1.0);
    let high = body / count;
    let rows = (0..count as usize).map(|row| [row as f64 * high - 0.5 * given.size[2], high]);
    (rows.collect(), teeth)
}

/// The joints of a row of this length, both ends included; every second row begins with a half stone.
fn joints(given: &Given, long: f64, row: usize, id: usize) -> Vec<f64> {
    let count = (long / given.get("stone")).round().max(1.0);
    let step = long / count;
    let shift = if row % 2 == 1 { 0.5 } else { 0.0 };
    let inner = (0..=count as usize).map(|i| (i as f64 + shift) * step).filter(|at| *at > 1e-6 && *at < long - 1e-6);
    let inner = inner.enumerate().map(|(i, at)| at + 0.22 * step * given.get("uneven") * given.swing(id + i, 7));
    std::iter::once(0.0).chain(inner).chain(std::iter::once(long)).collect()
}

/// Spans of battlements: an odd number of slots, every second one a stone.
fn teeth(given: &Given, long: f64, first: bool) -> Vec<[f64; 2]> {
    let slots = 2 * (long / (2.0 * given.get("stone"))).round().max(1.0) as usize + 1;
    let step = long / slots as f64;
    let stones = (0..slots).filter(|slot| (slot % 2 == 0) == first);
    stones.map(|slot| [slot as f64 * step, (slot + 1) as f64 * step]).collect()
}

fn wall(given: &Given) -> Vec<Piece> {
    let [w, d, _] = given.size;
    let (thick, gap) = (given.get("thick"), given.get("joint"));
    let hollow = thick > 0.0 && 2.0 * thick < w.min(d) - 1e-6;
    let (rows, top) = rows(given);
    let mut stones = Vec::new();
    // One straight run of stones: its middle, its length, along x or y, how deep.
    let mut run = |spans: Vec<[f64; 2]>, long: f64, deep: f64, [x, y]: [f64; 2], along_y: bool, [low, high]: [f64; 2]| {
        for [from, to] in spans {
            let along = 0.5 * (from + to) - 0.5 * long;
            let wide = (to - from - gap).max(0.2 * (to - from));
            let tall = (high - gap).max(0.2 * high);
            let (place, size) = match along_y {
                false => ([x + along, y], [wide, deep, tall]),
                true => ([x, y + along], [deep, wide, tall]),
            };
            stones.push(Piece::at([place[0], place[1], low + 0.5 * high], size, 0.0));
        }
    };
    let spans = |joints: Vec<f64>| joints.windows(2).map(|pair| [pair[0], pair[1]]).collect::<Vec<_>>();
    let crown = [0.5 * given.size[2] - top, top];
    if !hollow {
        let along_y = d > w;
        let (long, deep) = if along_y { (d, w) } else { (w, d) };
        for (row, band) in rows.iter().enumerate() {
            run(spans(joints(given, long, row, row * 1009)), long, deep, [0.0; 2], along_y, *band);
        }
        if top > 0.0 {
            run(teeth(given, long, true), long, deep, [0.0; 2], along_y, crown);
        }
    } else {
        // In turn the walls in front and behind and those at the sides go through to the corner.
        let (x, y) = (0.5 * (w - thick), 0.5 * (d - thick));
        let mut four = |through: bool, band: [f64; 2], cut: &dyn Fn(f64, usize) -> Vec<[f64; 2]>| {
            let front = if through { w } else { w - 2.0 * thick };
            let side = if through { d - 2.0 * thick } else { d };
            run(cut(front, 0), front, thick, [0.0, -y], false, band);
            run(cut(front, 1), front, thick, [0.0, y], false, band);
            run(cut(side, 2), side, thick, [-x, 0.0], true, band);
            run(cut(side, 3), side, thick, [x, 0.0], true, band);
        };
        for (row, band) in rows.iter().enumerate() {
            four(row % 2 == 0, *band, &|long, wall| spans(joints(given, long, row / 2, (4 * row + wall) * 1009)));
        }
        if top > 0.0 {
            four(true, crown, &|long, wall| teeth(given, long, wall < 2));
        }
    }
    flown(given, stones)
}

fn round_wall(given: &Given) -> Vec<Piece> {
    let radius = 0.5 * given.size[0].min(given.size[1]);
    let (thick, gap) = (given.get("thick").min(0.95 * radius), given.get("joint"));
    let count = (TAU * radius / given.get("stone")).round().max(6.0);
    let step = TAU / count;
    let (rows, top) = rows(given);
    let mut stones = Vec::new();
    let mut stone = |from: f64, to: f64, low: f64, high: f64| {
        // The outer corners lie on the circle, so neighbours meet at the face that is seen.
        let (half, middle) = (0.5 * (to - from), 0.5 * (to + from));
        let out = radius * half.cos() - 0.5 * thick;
        let wide = 2.0 * radius * half.sin();
        let size = [(wide - gap).max(0.2 * wide), thick, (high - gap).max(0.2 * high)];
        let place = [out * middle.cos(), out * middle.sin(), low + 0.5 * high];
        stones.push(Piece::at(place, size, middle + 0.5 * PI));
    };
    for (row, [low, high]) in rows.iter().enumerate() {
        let shift = if row % 2 == 1 { 0.5 } else { 0.0 };
        let joint = |i: usize| {
            let own = given.swing(row * 1009 + i % count as usize, 7);
            (i as f64 + shift + 0.22 * given.get("uneven") * own) * step
        };
        (0..count as usize).for_each(|i| stone(joint(i), joint(i + 1), *low, *high));
    }
    if top > 0.0 {
        let pairs = (0.5 * count).round().max(3.0);
        for pair in 0..pairs as usize {
            let from = pair as f64 * TAU / pairs;
            stone(from, from + 0.5 * TAU / pairs, 0.5 * given.size[2] - top, top);
        }
    }
    flown(given, stones)
}

/// Gives the stones an order from the foot to the top, and a way through the air for whoever lets them fly in.
fn flown(given: &Given, stones: Vec<Piece>) -> Vec<Piece> {
    let (far, over, high) = (given.get("far"), given.get("over"), given.size[2]);
    let mut turns: Vec<(f64, Piece)> = stones
        .into_iter()
        .enumerate()
        .map(|(id, stone)| {
            let foot = stone.place[2] - 0.5 * stone.size[2] + 0.5 * high;
            // A stone may come a little before those below it have all landed, but not much.
            (foot + 1.5 * stone.size[2] * given.chance(id, 0), stone)
        })
        .collect();
    turns.sort_by(|a, b| a.0.total_cmp(&b.0));
    let last = turns.len().saturating_sub(1).max(1) as f64;
    let mut stones: Vec<Piece> = turns.into_iter().map(|(_, stone)| stone).collect();
    for (i, stone) in stones.iter_mut().enumerate() {
        stone.arrive = over * (i as f64 / last - 1.0);
        let [x, y, z] = stone.place;
        // Away from the middle, each its own way.
        let way = (if x.hypot(y) > 1e-6 { y.atan2(x) } else { 0.0 }) + 0.9 * given.swing(i, 1);
        let out = far * (0.7 + 0.3 * given.chance(i, 2));
        stone.start = [x + out * way.cos(), y + out * way.sin(), z + far * (0.2 + 0.4 * given.chance(i, 3))];
        stone.spin = [4, 5, 6].map(|which| 1.3 * given.swing(i, which));
        stone.lift = 0.02 * far * (0.5 + given.chance(i, 8));
    }
    stones
}

fn scatter(given: &Given) -> Vec<Piece> {
    let [w, d, h] = given.size;
    let speed = given.get("speed");
    // Those that come later wait above the size and fall into it.
    let above = speed * given.get("over");
    let count = (given.get("count") * (1.0 + above / h)).round().max(1.0) as usize;
    let one = |id: usize| {
        let place = [given.swing(id, 0) * 0.5 * w, given.swing(id, 1) * 0.5 * d, given.chance(id, 2) * (h + above) - 0.5 * h];
        let grain = given.get("grain") * (1.0 + 0.7 * given.get("uneven") * given.swing(id, 3));
        let mut flake = Piece::at(place, [grain, grain, 0.35 * grain], TAU * given.chance(id, 4));
        let own = 1.0 + 0.15 * given.swing(id, 5);
        flake.speed = [given.get("wind") * own, 0.1 * speed * given.swing(id, 6), -speed * own];
        flake.spin = [7, 8, 9].map(|which| 1.5 * given.swing(id, which));
        // Before its time a flake is not there; it stands in `arrive` until the columns are written.
        flake.arrive = given.get("birth");
        flake
    };
    (0..count).map(one).collect()
}

fn table_of(pieces: Vec<Piece>, falls: bool) -> Table {
    let three = |of: fn(&Piece) -> [f64; 3]| Column::Vec3(pieces.iter().map(|one| of(one).map(|x| x as f32)).collect());
    let ticks = |seconds: f64| (seconds * TICKS_PER_SECOND as f64).round() as i32;
    let times = || Column::I32(pieces.iter().map(|one| ticks(one.arrive)).collect());
    let turn = |one: &Piece| [0.0, 0.0, (0.5 * one.yaw).sin() as f32, (0.5 * one.yaw).cos() as f32];
    let table = Table::default()
        .with("id", Column::U32((1..=pieces.len() as u32).collect()))
        .with("rest_place", three(|one| one.place))
        .with("full_size", three(|one| one.size))
        .with("rest_turn", Column::Turn(pieces.iter().map(turn).collect()));
    if falls {
        return table
            .with("birth", times())
            .with("fall_after", Column::I32(vec![0; pieces.len()]))
            .with("fall_speed", three(|one| one.speed))
            .with("tumble", three(|one| one.spin));
    }
    table
        .with("arrive", times())
        .with("start_place", three(|one| one.start))
        .with("spin", three(|one| one.spin))
        .with("lift", Column::F32(pieces.iter().map(|one| one.lift as f32).collect()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn table(name: &str, size: [f64; 3], with: Value) -> Table {
        let (maker, _, mut values) = asked(name, with.as_object().unwrap()).unwrap();
        values.insert("size".into(), size.map(number).to_vec().into());
        make(&maker, &values).unwrap().unwrap()
    }

    /// No stone stands out of the size, no two cut each other in a row, and together they fill the wall.
    #[test]
    fn stones_fill_the_wall_and_stay_inside() {
        for (size, with, thick) in [
            ([6.0, 0.6, 3.0], json!({}), 0.6),
            ([0.5, 7.0, 3.0], json!({"stone": 0.7}), 0.5),
            ([3.6, 3.6, 9.9], json!({"thick": 0.6, "course": 0.9, "teeth": 0.9, "joint": 0}), 0.6),
        ] {
            let table = table("wall", size, with);
            let (places, sizes) = (table.vec3s("rest_place").unwrap(), table.vec3s("full_size").unwrap());
            let mut filled = 0.0;
            for (i, (p, s)) in places.iter().zip(sizes).enumerate() {
                for axis in 0..3 {
                    assert!(f64::from(p[axis].abs() + 0.5 * s[axis]) <= 0.5 * size[axis] + 1e-5, "{p:?} {s:?}");
                }
                filled += f64::from(s[0] * s[1] * s[2]);
                for (q, t) in places.iter().zip(sizes).skip(i + 1) {
                    let cut = (0..3).all(|axis| (p[axis] - q[axis]).abs() < 0.5 * (s[axis] + t[axis]) - 1e-4);
                    assert!(!cut, "{p:?} {s:?} and {q:?} {t:?}");
                }
            }
            let [w, d, h] = size;
            let whole = if w.min(d) > thick { (w * d - (w - 2.0 * thick) * (d - 2.0 * thick)) * h } else { w * d * h };
            assert!(filled > 0.88 * whole && filled < 1.001 * whole, "{filled} of {whole}");
        }
    }

    #[test]
    fn a_round_wall_stays_in_its_circle_and_the_last_stone_lands_on_the_strike() {
        let table = table("round_wall", [8.0, 9.0, 6.0], json!({"teeth": 0.6}));
        let turns = table.turns("rest_turn").unwrap();
        for (i, (p, s)) in table.vec3s("rest_place").unwrap().iter().zip(table.vec3s("full_size").unwrap()).enumerate() {
            for corner in [[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]] {
                let own = [corner[0] * 0.5 * s[0], corner[1] * 0.5 * s[1], 0.0];
                let out = rendom_core::math::rotate(turns[i], own);
                assert!((p[0] + out[0]).hypot(p[1] + out[1]) < 4.0 + 1e-4);
            }
        }
        let arrive = table.i32s("arrive").unwrap();
        assert!(arrive.is_sorted() && arrive[0] == -96000 && *arrive.last().unwrap() == 0);
    }

    #[test]
    fn the_same_seed_gives_the_same_and_another_one_another() {
        for (name, size) in [("wall", [4.0, 0.5, 2.0]), ("round_wall", [4.0; 3]), ("scatter", [9.0, 4.0, 14.0])] {
            let of = |seed: u32| table(name, size, json!({"seed": seed}));
            assert_eq!(of(3), of(3));
            assert_ne!(of(3), of(4));
        }
    }

    #[test]
    fn wrong_knobs_are_refused_with_the_nearest_right_one() {
        let code = |name: &str, with: Value| {
            let error = asked(name, with.as_object().unwrap()).unwrap_err();
            (error.code, error.message)
        };
        assert!(code("wal", json!({})).1.contains("nearest: wall"));
        assert!(code("wall", json!({"cours": 1})).1.contains("nearest: course"));
        assert_eq!(code("wall", json!({"stone": 0})).0, "knob.outside");
        assert_eq!(code("scatter", json!({"count": "many"})).0, "knob.outside");
        for builtin in &BUILTINS {
            assert!(builtin.knobs().iter().all(|knob| knob.check().is_empty()));
            assert!(builtin.knobs().iter().filter(|knob| !knob.fine).count() <= 7);
        }
    }
}
