//! Tables that the engine makes itself, without a script: walls, round walls, and things scattered in the air.
//!
//! `"table": {"made_by": {"builtin": "wall", "with": {"course": 0.4}}}`. They go the way of the scripts: size from the
//! object, one file for equal values, `table.stale` when something has changed. The same values give the same bytes.

use crate::measure::number;
use crate::{refused, unknown};
use rendom_core::random::{of_element, unit};
use rendom_core::time::TICKS_PER_SECOND;
use rendom_core::{Column, Digest, Error, Knob, Setting, Shape, Table};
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
    make: fn(&Given) -> Table,
    /// The shapes its pieces name; `None`: all are boxes.
    shapes: Option<fn(&Given) -> Vec<Shape>>,
}

/// All of them.
pub const BUILTINS: [Builtin; 5] = [
    Builtin {
        name: "wall",
        about: "Stones in rows that fill the size: one straight wall, or with `thick` a square tower of four walls",
        knobs: || wall_knobs(0.0),
        make: |given| table_of(wall(given), false),
        shapes: None,
    },
    Builtin {
        name: "round_wall",
        about: "Stones in rows round a circle as wide as the size: a round tower, a well",
        knobs: || wall_knobs(0.5),
        make: |given| table_of(round_wall(given), false),
        shapes: None,
    },
    Builtin {
        name: "window_frame",
        about: "The stones round a window with a pointed arch: upright sides, arch stones, a sill; it can fall apart",
        knobs: frame_knobs,
        make: |given| table_of(frame(given).0, false),
        shapes: Some(|given| frame(given).1),
    },
    Builtin {
        name: "scatter",
        about: "Small things spread by chance in the size: snow, ash, leaves",
        knobs: scatter_knobs,
        make: |given| table_of(scatter(given), true),
        shapes: None,
    },
    Builtin {
        name: "dust",
        about: "Up to millions of points in the size, for a look of the kind material.dust: dusty air, snow, embers, spray",
        knobs: dust_knobs,
        make: dust,
        shapes: None,
    },
];

/// Raised when a table comes out differently, so that old ones count as old.
fn edition(name: &str) -> u32 {
    if name == "window_frame" { 2 } else { 1 }
}
/// What the maker of such a table is called where a script has its path.
const MARK: &str = "builtin:";
/// More pieces than this are a mistake in the knobs.
const MOST: usize = 200_000;
/// The same for points.
const MOST_POINTS: usize = 8_000_000;

fn wall_knobs(thick: f32) -> Vec<Knob> {
    let thin = if thick == 0.0 {
        "how thick the wall is; 0 is one straight wall as deep as the size, above 0 it goes round all four sides"
    } else {
        "how thick the wall is"
    };
    let low = if thick == 0.0 { 0.0 } else { 0.02 };
    vec![
        Knob::number("stone", "m", [0.05, 20.0], 0.9, "how long a stone is"),
        Knob::number(
            "course",
            "m",
            [0.03, 10.0],
            0.45,
            "how high a row of stones is",
        ),
        Knob::number("thick", "m", [low, 50.0], thick, thin),
        Knob::number(
            "teeth",
            "m",
            [0.0, 20.0],
            0.0,
            "how high the battlements on top are; 0 has none",
        ),
        Knob::number(
            "uneven",
            "",
            [0.0, 1.0],
            0.3,
            "how much the stones differ in length",
        ),
        Knob::number(
            "over",
            "s",
            [0.0, 600.0],
            2.0,
            "when they fly in: how long before the last stone the first one lands",
        ),
        Knob::number(
            "far",
            "m",
            [0.0, 1000.0],
            30.0,
            "when they fly in: from how far away they come",
        ),
        Knob::number(
            "joint",
            "m",
            [0.0, 0.2],
            0.008,
            "how wide the gap between two stones is",
        )
        .fine(),
        seed(),
    ]
}

fn frame_knobs() -> Vec<Knob> {
    vec![
        Knob::number(
            "jamb",
            "m",
            [0.03, 5.0],
            0.25,
            "how wide the stones round the opening are",
        ),
        Knob::number(
            "course",
            "m",
            [0.03, 10.0],
            0.4,
            "how high the stones of the sides are, and how long those of the arch",
        ),
        Knob::number(
            "point",
            "",
            [0.55, 3.0],
            1.0,
            "how steep the arch is: 0.55 nearly round, 1 as in most churches, 2 a lancet",
        ),
        Knob::number(
            "splay",
            "share",
            [0.0, 0.9],
            0.35,
            "how much the stones open outward, towards the front",
        ),
        Knob::number(
            "sill",
            "m",
            [0.0, 5.0],
            0.18,
            "how high the stone under the opening is; 0 has none",
        ),
        Knob::number(
            "over",
            "s",
            [0.0, 600.0],
            1.0,
            "when they fly in: how long before the last stone the first one lands",
        ),
        Knob::number(
            "far",
            "m",
            [0.0, 1000.0],
            15.0,
            "when they fly in: from how far away they come",
        ),
        Knob::number(
            "joint",
            "m",
            [0.0, 0.2],
            0.008,
            "how wide the gap between two stones is",
        )
        .fine(),
        seed(),
    ]
}

fn scatter_knobs() -> Vec<Knob> {
    vec![
        Knob::number(
            "count",
            "",
            [1.0, 50_000.0],
            300.0,
            "how many are in the size at once",
        ),
        Knob::number("grain", "m", [0.002, 5.0], 0.05, "how large one is"),
        Knob::number(
            "uneven",
            "",
            [0.0, 1.0],
            0.5,
            "how much they differ in size",
        ),
        Knob::number("speed", "m/s", [0.0, 60.0], 1.4, "how fast they come down"),
        Knob::number(
            "wind",
            "m/s",
            [-60.0, 60.0],
            0.3,
            "how fast they go to the right",
        ),
        Knob::number(
            "over",
            "s",
            [0.0, 600.0],
            6.0,
            "how long new ones come in from above",
        ),
        Knob::number(
            "birth",
            "s",
            [0.0, 40_000.0],
            0.0,
            "nothing is there before this second of the film",
        ),
        seed(),
    ]
}

fn dust_knobs() -> Vec<Knob> {
    vec![
        Knob::number(
            "count",
            "",
            [1.0, 8_000_000.0],
            200_000.0,
            "how many grains are in the size",
        ),
        Knob::number(
            "grain",
            "m",
            [0.0005, 2.0],
            0.04,
            "how wide the largest grains are",
        ),
        Knob::number(
            "uneven",
            "",
            [0.0, 1.0],
            0.7,
            "0 all are alike, 1 a few large ones among very many fine ones",
        ),
        Knob::number(
            "clumped",
            "",
            [0.0, 1.0],
            0.5,
            "0 spread evenly, 1 in drifts and thin streams with clear air between them",
        ),
        Knob::number(
            "drift",
            "m",
            [0.1, 1000.0],
            12.0,
            "how far it is from one drift to the next",
        ),
        seed(),
    ]
}

fn seed() -> Knob {
    Knob::number(
        "seed",
        "",
        [0.0, 16_777_216.0],
        1.0,
        "another number is another chance",
    )
    .fine()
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
        for name in with
            .keys()
            .filter(|name| !knobs.iter().any(|knob| knob.name == **name))
        {
            let known = knobs.iter().map(|knob| knob.name.as_ref());
            errors.push(unknown(
                "knob",
                name,
                known,
                format!("rendom guide list tables {}", self.name),
            ));
        }
        let mut settings = BTreeMap::new();
        for knob in &knobs {
            let given = with
                .get(knob.name.as_ref())
                .map(|value| match value.as_f64() {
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
    let settings = settings
        .into_iter()
        .map(|(name, value)| (name, number(value)))
        .collect();
    let code = Digest::of(format!("{name} {}", edition(name)).as_bytes());
    Ok((format!("{MARK}{name}"), code, settings))
}

/// Makes the table if its maker is one of the engine's.
pub(crate) fn make(
    maker: &str,
    parameters: &BTreeMap<String, Value>,
) -> Option<Result<Table, Error>> {
    let name = maker.strip_prefix(MARK)?;
    let work = || {
        let builtin = Builtin::named(name)?;
        let mut with: Map<String, Value> = parameters.clone().into_iter().collect();
        let size = with.remove("size").unwrap_or_default();
        let size = std::array::from_fn(|axis| size[axis].as_f64().unwrap_or(0.0));
        let given = Given {
            size,
            settings: builtin.settings(&with)?,
        };
        if name == "window_frame" {
            given.fits_frame()?;
        }
        let rough = given.count_at_most(name);
        let most = if name == "dust" { MOST_POINTS } else { MOST };
        if rough > most as f64 {
            return Err(refused(
                "table.too_many",
                format!("about {rough:.0} pieces in {size:?} m, more than {most}"),
                "take larger stones, or fewer",
            ));
        }
        Ok((builtin.make)(&given))
    };
    Some(work())
}

pub(crate) fn is_builtin(maker: &str) -> bool {
    maker.starts_with(MARK)
}

/// The shapes of the stones of a built-in table, if it has any. The same knobs and size as for its table.
pub(crate) fn shapes_of(made_by: &Value, size: [f64; 3]) -> Result<Option<Vec<Shape>>, Error> {
    let Some(name) = made_by.get("builtin").and_then(Value::as_str) else {
        return Ok(None);
    };
    // a wrong name is told by whoever makes the table
    let Some(shapes) = BUILTINS
        .iter()
        .find(|one| one.name == name)
        .and_then(|one| one.shapes)
    else {
        return Ok(None);
    };
    let with = made_by
        .get("with")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let given = Given {
        size,
        settings: Builtin::named(name)?.settings(&with)?,
    };
    given.fits_frame()?;
    Ok(Some(shapes(&given)))
}

/// A window with a pointed arch as single stones: the table of its pieces and the shapes they name. The front looks to
/// -Y, zero is the middle of all. `with`: knobs that differ from the default, see [`BUILTINS`].
pub fn pointed_frame(
    width: f64,
    height: f64,
    depth: f64,
    with: &[(&str, f64)],
) -> Result<(Table, Vec<Shape>), Error> {
    let with = with
        .iter()
        .map(|(name, value)| ((*name).to_owned(), number(*value)))
        .collect();
    let builtin = Builtin::named("window_frame")?;
    let given = Given {
        size: [width, depth, height],
        settings: builtin.settings(&with)?,
    };
    given.fits_frame()?;
    let (pieces, shapes) = frame(&given);
    Ok((table_of(pieces, false), shapes))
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
        f64::from(unit(of_element(
            of_element(self.get("seed") as u32, id as u32),
            which,
        )))
    }

    /// The same from -1 to 1.
    fn swing(&self, id: usize, which: u32) -> f64 {
        2.0 * self.chance(id, which) - 1.0
    }

    /// Where the arch begins above the foot of the whole, and its inner radius.
    fn arch(&self) -> (f64, f64) {
        let [w, _, h] = self.size;
        let (jamb, half) = (self.get("jamb"), 0.5 * w - self.get("jamb"));
        let radius = 2.0 * half * self.get("point");
        let top = ((radius + jamb).powi(2) - (radius - half).powi(2))
            .max(0.0)
            .sqrt();
        (h - top, radius)
    }

    /// Is there room for a window in this size?
    fn fits_frame(&self) -> Result<(), Error> {
        let [w, d, h] = self.size;
        let jamb = self.get("jamb");
        if w <= 2.2 * jamb || d <= 0.0 {
            let next = format!("make it wider, or set jamb below {:.2}", w / 2.2);
            return Err(refused(
                "table.window",
                format!("a frame {w} m wide has no opening between stones of {jamb} m"),
                next,
            ));
        }
        let (spring, _) = self.arch();
        if spring < self.get("sill") + 0.02 {
            let next = "make the size higher, or point or sill smaller";
            return Err(refused(
                "table.window",
                format!(
                    "the arch alone is {:.2} m high, the whole frame {h} m",
                    h - spring
                ),
                next,
            ));
        }
        Ok(())
    }

    fn count_at_most(&self, name: &str) -> f64 {
        let [w, d, h] = self.size;
        if name == "window_frame" {
            return 4.0 * h / self.get("course") + 8.0;
        }
        if name == "dust" {
            return self.get("count");
        }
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
    /// Turn round its own Y before that: a stone of an arch leans.
    lean: f64,
    /// 0: a box; else the number of its shape.
    shape: u32,
    /// Seconds from the strike to its arrival, never above 0; only stones have one.
    arrive: f64,
    start: [f64; 3],
    spin: [f64; 3],
    lift: f64,
    speed: [f64; 3],
}

impl Piece {
    fn at(place: [f64; 3], size: [f64; 3], yaw: f64) -> Self {
        Self {
            place,
            size,
            yaw,
            lean: 0.0,
            shape: 0,
            arrive: 0.0,
            start: place,
            spin: [0.0; 3],
            lift: 0.0,
            speed: [0.0; 3],
        }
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
    let inner = (0..=count as usize)
        .map(|i| (i as f64 + shift) * step)
        .filter(|at| *at > 1e-6 && *at < long - 1e-6);
    let inner = inner
        .enumerate()
        .map(|(i, at)| at + 0.22 * step * given.get("uneven") * given.swing(id + i, 7));
    std::iter::once(0.0)
        .chain(inner)
        .chain(std::iter::once(long))
        .collect()
}

/// Spans of battlements: an odd number of slots, every second one a stone.
fn teeth(given: &Given, long: f64, first: bool) -> Vec<[f64; 2]> {
    let slots = 2 * (long / (2.0 * given.get("stone"))).round().max(1.0) as usize + 1;
    let step = long / slots as f64;
    let stones = (0..slots).filter(|slot| (slot % 2 == 0) == first);
    stones
        .map(|slot| [slot as f64 * step, (slot + 1) as f64 * step])
        .collect()
}

fn wall(given: &Given) -> Vec<Piece> {
    let [w, d, _] = given.size;
    let (thick, gap) = (given.get("thick"), given.get("joint"));
    let hollow = thick > 0.0 && 2.0 * thick < w.min(d) - 1e-6;
    let (rows, top) = rows(given);
    let mut stones = Vec::new();
    // One straight run of stones: its middle, its length, along x or y, how deep.
    let mut run = |spans: Vec<[f64; 2]>,
                   long: f64,
                   deep: f64,
                   [x, y]: [f64; 2],
                   along_y: bool,
                   [low, high]: [f64; 2]| {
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
    let spans = |joints: Vec<f64>| {
        joints
            .windows(2)
            .map(|pair| [pair[0], pair[1]])
            .collect::<Vec<_>>()
    };
    let crown = [0.5 * given.size[2] - top, top];
    if !hollow {
        let along_y = d > w;
        let (long, deep) = if along_y { (d, w) } else { (w, d) };
        for (row, band) in rows.iter().enumerate() {
            run(
                spans(joints(given, long, row, row * 1009)),
                long,
                deep,
                [0.0; 2],
                along_y,
                *band,
            );
        }
        if top > 0.0 {
            run(
                teeth(given, long, true),
                long,
                deep,
                [0.0; 2],
                along_y,
                crown,
            );
        }
    } else {
        // In turn the walls in front and behind and those at the sides go through to the corner.
        let (x, y) = (0.5 * (w - thick), 0.5 * (d - thick));
        let mut four =
            |through: bool, band: [f64; 2], cut: &dyn Fn(f64, usize) -> Vec<[f64; 2]>| {
                let front = if through { w } else { w - 2.0 * thick };
                let side = if through { d - 2.0 * thick } else { d };
                run(cut(front, 0), front, thick, [0.0, -y], false, band);
                run(cut(front, 1), front, thick, [0.0, y], false, band);
                run(cut(side, 2), side, thick, [-x, 0.0], true, band);
                run(cut(side, 3), side, thick, [x, 0.0], true, band);
            };
        for (row, band) in rows.iter().enumerate() {
            four(row % 2 == 0, *band, &|long, wall| {
                spans(joints(given, long, row / 2, (4 * row + wall) * 1009))
            });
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
        let size = [
            (wide - gap).max(0.2 * wide),
            thick,
            (high - gap).max(0.2 * high),
        ];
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
            stone(
                from,
                from + 0.5 * TAU / pairs,
                0.5 * given.size[2] - top,
                top,
            );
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
        stone.start = [
            x + out * way.cos(),
            y + out * way.sin(),
            z + far * (0.2 + 0.4 * given.chance(i, 3)),
        ];
        stone.spin = [4, 5, 6].map(|which| 1.3 * given.swing(i, which));
        stone.lift = 0.02 * far * (0.5 + given.chance(i, 8));
    }
    stones
}

/// The stones of a pointed window and their shapes. The two halves are mirror images; each has the middle of its arch
/// on the other side of the opening, which makes the point.
fn frame(given: &Given) -> (Vec<Piece>, Vec<Shape>) {
    let [w, d, h] = given.size;
    let (jamb, gap, sill) = (given.get("jamb"), given.get("joint"), given.get("sill"));
    let (spring, radius) = given.arch();
    let (half, foot) = (0.5 * w - jamb, -0.5 * h);
    let splay = given.get("splay") * jamb;
    let mut shapes: Vec<Shape> = Vec::new();
    let mut stones = Vec::new();
    // Takes planes in the picture, x and z, turned by `lean` round Y, and closes them in front and behind.
    let mut stone = |name: &str, planes: Vec<[f64; 4]>, at: [f64; 2], lean: f64| {
        let (s, c) = lean.sin_cos();
        let own =
            |[x, y, z, e]: [f64; 4]| [c * x - s * z, y, s * x + c * z, e - x * at[0] - z * at[1]];
        let mut faces: Vec<[f64; 4]> = planes.into_iter().map(own).collect();
        faces.extend([[0.0, -1.0, 0.0, 0.5 * d], [0.0, 1.0, 0.0, 0.5 * d]]);
        let faces: Vec<[f32; 4]> = faces.into_iter().map(|f| f.map(|x| x as f32)).collect();
        let shape = Shape {
            name: format!("{name}_{}", shapes.len() + 1),
            ..Shape::from_faces(faces)
        };
        let ([mx, my, mz], size) = (shape.middle().map(f64::from), shape.size().map(f64::from));
        if size.contains(&0.0) {
            return; // thinner than nothing: only by a joint wider than the stone
        }
        shapes.push(shape);
        let place = [at[0] + c * mx + s * mz, my, at[1] - s * mx + c * mz];
        let mut piece = Piece::at(place, size, 0.0);
        (piece.lean, piece.shape) = (lean, shapes.len() as u32);
        stones.push(piece);
    };
    // the side towards the opening: it stands back by `splay` in front, by nothing behind
    let open = |nx: f64, nz: f64, e: f64| [nx, -splay / d, nz, e - 0.5 * splay];
    if sill > 0.0 {
        let top = foot + sill - 0.5 * gap;
        stone(
            "sill",
            vec![
                [-1.0, 0.0, 0.0, 0.5 * w],
                [1.0, 0.0, 0.0, 0.5 * w],
                [0.0, 0.0, -1.0, -foot],
                open(0.0, 1.0, top),
            ],
            [0.0, foot + 0.5 * sill],
            0.0,
        );
    }
    let rows = ((spring - sill) / given.get("course")).round().max(1.0);
    let high = (spring - sill) / rows;
    let arc = (((radius - half) / (radius + jamb)).clamp(-1.0, 1.0)).acos();
    let count = (arc * (radius + 0.5 * jamb) / given.get("course"))
        .round()
        .max(2.0);
    let step = arc / count;
    for side in [-1.0, 1.0] {
        for row in 0..rows as usize {
            let low = foot + sill + row as f64 * high;
            // the lowest one stands on the sill, which falls towards the front
            let falls = if row == 0 && sill > 0.0 { splay } else { 0.0 };
            let planes = vec![
                [side, 0.0, 0.0, 0.5 * w],
                open(-side, 0.0, -half),
                [0.0, falls / d, -1.0, 0.5 * falls - low - 0.5 * gap],
                [0.0, 0.0, 1.0, low + high - 0.5 * gap],
            ];
            stone(
                "jamb",
                planes,
                [side * (half + 0.5 * jamb), low + 0.5 * high],
                0.0,
            );
        }
        // the middle of this side of the arch
        let (cx, cz) = (side * (half - radius), foot + spring);
        let way = |angle: f64| [side * angle.cos(), angle.sin()];
        let through = |[x, z]: [f64; 2], back: f64| [x, 0.0, z, x * cx + z * cz + back];
        for i in 0..count as usize {
            let (from, to) = (i as f64 * step, (i + 1) as f64 * step);
            let middle = 0.5 * (from + to);
            // along the arch, across the joints
            let joint = |angle: f64, up: f64| [-side * angle.sin() * up, angle.cos() * up];
            let mut planes = vec![
                through(joint(from, -1.0), -0.5 * gap),
                through(joint(to, 1.0), -0.5 * gap),
            ];
            // the back of the stone in two faces, so that the arch looks round
            for part in [0.25, 0.75] {
                let angle = from + part * step;
                planes.push(through(way(angle), (radius + jamb) * (0.25 * step).cos()));
            }
            // the last stone ends where the two halves meet
            planes.push([-side, 0.0, 0.0, -0.5 * gap]);
            let tip = ((radius - half) / radius).clamp(-1.0, 1.0).acos();
            let inner = 0.5 * (from + to.min(tip.max(from)));
            let [x, z] = way(inner);
            let chord = radius * (0.5 * (to.min(tip.max(from)) - from)).cos();
            planes.push(open(-x, -z, -(x * cx + z * cz) - chord));
            let [x, z] = way(middle);
            let at = [
                cx + x * (radius + 0.5 * jamb),
                cz + z * (radius + 0.5 * jamb),
            ];
            stone("arch", planes, at, side * (0.5 * PI - middle));
        }
    }
    (flown(given, stones), shapes)
}

fn scatter(given: &Given) -> Vec<Piece> {
    let [w, d, h] = given.size;
    let speed = given.get("speed");
    // Those that come later wait above the size and fall into it.
    let above = speed * given.get("over");
    let count = (given.get("count") * (1.0 + above / h)).round().max(1.0) as usize;
    let one = |id: usize| {
        let place = [
            given.swing(id, 0) * 0.5 * w,
            given.swing(id, 1) * 0.5 * d,
            given.chance(id, 2) * (h + above) - 0.5 * h,
        ];
        let grain = given.get("grain") * (1.0 + 0.7 * given.get("uneven") * given.swing(id, 3));
        let mut flake = Piece::at(
            place,
            [grain, grain, 0.35 * grain],
            TAU * given.chance(id, 4),
        );
        let own = 1.0 + 0.15 * given.swing(id, 5);
        flake.speed = [
            given.get("wind") * own,
            0.1 * speed * given.swing(id, 6),
            -speed * own,
        ];
        flake.spin = [7, 8, 9].map(|which| 1.5 * given.swing(id, which));
        // Before its time a flake is not there; it stands in `arrive` until the columns are written.
        flake.arrive = given.get("birth");
        flake
    };
    (0..count).map(one).collect()
}

/// Points by chance, more of them where a sum of waves is high: large drifts, and in them two finer scales. Neighbours in
/// the table are neighbours in space, for the card draws those faster.
fn dust(given: &Given) -> Table {
    // For each scale: length of its waves against `drift`, and how much it counts.
    const SCALES: [[f64; 2]; 3] = [[1.0, 1.0], [0.36, 0.7], [0.13, 0.5]];
    const WAVES: u32 = 10;
    let size = given.size;
    let seed = given.get("seed") as u32;
    // The first scale bends the others, so that they run along it as streams.
    let waves = |scale: usize| -> Vec<[f64; 4]> {
        let wave = |wave| {
            let chance = |which| {
                f64::from(unit(of_element(
                    of_element(!seed, 100 * scale as u32 + wave),
                    which,
                )))
            };
            // a way on the ball, steeper ones more often: drifts lie flat
            let (up, round) = (2.0 * chance(0) - 1.0, TAU * chance(1));
            let flat = (1.0 - up * up).sqrt() * 0.6;
            let turn =
                TAU / (given.get("drift") * SCALES[scale][0] * 1.5_f64.powf(2.0 * chance(2) - 1.0));
            [
                turn * flat * round.cos(),
                turn * flat * round.sin(),
                turn * up,
                TAU * chance(3),
            ]
        };
        (0..WAVES).map(wave).collect()
    };
    let waves = [waves(0), waves(1), waves(2)];
    // about -1 to 1, seldom beyond
    let swing = |scale: usize, at: [f64; 3]| -> f64 {
        let sum: f64 = waves[scale]
            .iter()
            .map(|w| (w[0] * at[0] + w[1] * at[1] + w[2] * at[2] + w[3]).sin())
            .sum();
        sum / (0.5 * f64::from(WAVES)).sqrt()
    };
    let strong = 1.7 * given.get("clumped");
    let clear = (-2.6 * strong).exp();
    let count = given.get("count").round() as usize;
    // Each grain is thrown until it falls where the air is thick enough; a few throws are nearly always enough.
    let place = |id: usize| -> [f64; 3] {
        let own = of_element(seed, id as u32);
        let mut at = [0.0; 3];
        for throw in 0..64 {
            let chance = |which| f64::from(unit(of_element(own, 4 * throw + which)));
            at = [0, 1, 2].map(|axis| (chance(axis as u32) - 0.5) * size[axis]);
            if strong == 0.0 {
                break;
            }
            let large = swing(0, at);
            let bent = 0.25 * given.get("drift") * large;
            let near = [at[0] + bent, at[1] - bent, at[2] + 0.5 * bent];
            let sum = SCALES[0][1] * large
                + SCALES[1][1] * swing(1, near)
                + SCALES[2][1] * swing(2, near);
            if chance(3) < (strong * sum).exp() * clear {
                break;
            }
        }
        at
    };
    let key = |at: &[f64; 3]| {
        let cells = [0, 1, 2]
            .map(|axis| ((at[axis] / size[axis] + 0.5) * 1023.0).clamp(0.0, 1023.0) as u32);
        (0..30).fold(0_u32, |key, bit| {
            key | ((cells[bit % 3] >> (bit / 3)) & 1) << bit
        })
    };
    let mut grains: Vec<(u32, usize, [f64; 3])> = (0..count)
        .map(|id| {
            let at = place(id);
            (key(&at), id, at)
        })
        .collect();
    grains.sort_by_key(|grain| (grain.0, grain.1));
    let radius = |id: usize| {
        let (uneven, chance) = (given.get("uneven"), given.chance(id, 1000));
        (0.5 * given.get("grain") * (1.0 - uneven + uneven * (0.2 + 0.8 * chance.powi(6)))) as f32
    };
    Table::default()
        .with(
            "id",
            Column::U32(grains.iter().map(|grain| grain.1 as u32 + 1).collect()),
        )
        .with(
            "rest_place",
            Column::Vec3(
                grains
                    .iter()
                    .map(|grain| grain.2.map(|x| x as f32))
                    .collect(),
            ),
        )
        // the middle of the size, for the operator drift
        .with("air_place", Column::Vec3(vec![[0.0; 3]; count]))
        .with(
            "rest_radius",
            Column::F32(grains.iter().map(|grain| radius(grain.1)).collect()),
        )
}

fn table_of(pieces: Vec<Piece>, falls: bool) -> Table {
    let three = |of: fn(&Piece) -> [f64; 3]| {
        Column::Vec3(pieces.iter().map(|one| of(one).map(|x| x as f32)).collect())
    };
    let ticks = |seconds: f64| (seconds * TICKS_PER_SECOND as f64).round() as i32;
    let times = || Column::I32(pieces.iter().map(|one| ticks(one.arrive)).collect());
    let turn = |one: &Piece| {
        let ((s, c), (ls, lc)) = ((0.5 * one.yaw).sin_cos(), (0.5 * one.lean).sin_cos());
        if one.lean == 0.0 {
            [0.0, 0.0, s as f32, c as f32]
        } else {
            [-s * ls, c * ls, s * lc, c * lc].map(|x| x as f32)
        }
    };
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
    let table = match pieces.iter().any(|one| one.shape > 0) {
        true => table.with(
            "shape",
            Column::U32(pieces.iter().map(|one| one.shape).collect()),
        ),
        false => table,
    };
    table
        .with("arrive", times())
        .with("start_place", three(|one| one.start))
        .with("spin", three(|one| one.spin))
        .with(
            "lift",
            Column::F32(pieces.iter().map(|one| one.lift as f32).collect()),
        )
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

    /// Grains lie in the size, gather in clouds when asked to, and the same values give the same table.
    #[test]
    fn dust_fills_the_size_evenly_or_in_drifts() {
        let size = [40.0, 30.0, 20.0];
        let spread = |clumped: f64| {
            let with = json!({"count": 20_000, "clumped": clumped, "drift": 10, "grain": 0.02});
            let made = table("dust", size, with.clone());
            assert_eq!(made, table("dust", size, with));
            assert!(made.is_points() && made.check_points().is_empty());
            assert!(
                made.f32s("rest_radius")
                    .unwrap()
                    .iter()
                    .all(|r| *r > 0.0 && *r <= 0.01)
            );
            let mut cells = [0_f64; 6 * 5 * 4];
            for place in made.vec3s("rest_place").unwrap() {
                let cell =
                    [0, 1, 2].map(|i| (f64::from(place[i]) / size[i] + 0.5) * [6.0, 5.0, 4.0][i]);
                assert!(
                    cell.iter()
                        .zip([6.0, 5.0, 4.0])
                        .all(|(x, most)| (0.0..=most).contains(x))
                );
                let cell = cell.map(|x| x as usize);
                cells[cell[0].min(5) + 6 * cell[1].min(4) + 30 * cell[2].min(3)] += 1.0;
            }
            let mean = 20_000.0 / 120.0;
            (cells.iter().map(|n| (n - mean) * (n - mean)).sum::<f64>() / 120.0).sqrt() / mean
        };
        let (even, drifts) = (spread(0.0), spread(1.0));
        assert!(even < 0.12, "{even}");
        assert!(drifts > 0.4, "{drifts}");
    }

    /// No stone stands out of the size, no two cut each other in a row, and together they fill the wall.
    #[test]
    fn stones_fill_the_wall_and_stay_inside() {
        for (size, with, thick) in [
            ([6.0, 0.6, 3.0], json!({}), 0.6),
            ([0.5, 7.0, 3.0], json!({"stone": 0.7}), 0.5),
            (
                [3.6, 3.6, 9.9],
                json!({"thick": 0.6, "course": 0.9, "teeth": 0.9, "joint": 0}),
                0.6,
            ),
        ] {
            let table = table("wall", size, with);
            let (places, sizes) = (
                table.vec3s("rest_place").unwrap(),
                table.vec3s("full_size").unwrap(),
            );
            let mut filled = 0.0;
            for (i, (p, s)) in places.iter().zip(sizes).enumerate() {
                for axis in 0..3 {
                    assert!(
                        f64::from(p[axis].abs() + 0.5 * s[axis]) <= 0.5 * size[axis] + 1e-5,
                        "{p:?} {s:?}"
                    );
                }
                filled += f64::from(s[0] * s[1] * s[2]);
                for (q, t) in places.iter().zip(sizes).skip(i + 1) {
                    let cut = (0..3)
                        .all(|axis| (p[axis] - q[axis]).abs() < 0.5 * (s[axis] + t[axis]) - 1e-4);
                    assert!(!cut, "{p:?} {s:?} and {q:?} {t:?}");
                }
            }
            let [w, d, h] = size;
            let whole = if w.min(d) > thick {
                (w * d - (w - 2.0 * thick) * (d - 2.0 * thick)) * h
            } else {
                w * d * h
            };
            assert!(
                filled > 0.88 * whole && filled < 1.001 * whole,
                "{filled} of {whole}"
            );
        }
    }

    #[test]
    fn a_round_wall_stays_in_its_circle_and_the_last_stone_lands_on_the_strike() {
        let table = table("round_wall", [8.0, 9.0, 6.0], json!({"teeth": 0.6}));
        let turns = table.turns("rest_turn").unwrap();
        for (i, (p, s)) in table
            .vec3s("rest_place")
            .unwrap()
            .iter()
            .zip(table.vec3s("full_size").unwrap())
            .enumerate()
        {
            for corner in [[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]] {
                let own = [corner[0] * 0.5 * s[0], corner[1] * 0.5 * s[1], 0.0];
                let out = rendom_core::math::rotate(turns[i], own);
                assert!((p[0] + out[0]).hypot(p[1] + out[1]) < 4.0 + 1e-4);
            }
        }
        let arrive = table.i32s("arrive").unwrap();
        assert!(arrive.is_sorted() && arrive[0] == -96000 && *arrive.last().unwrap() == 0);
    }

    /// The stones fill the frame, stay in the size, leave the opening free and do not cut each other.
    #[test]
    fn a_window_frame_is_closed_and_open_in_the_middle() {
        for (size, with) in [
            ([1.4, 0.5, 2.6], vec![]),
            (
                [1.1, 0.4, 2.8],
                vec![
                    ("point", 2.0),
                    ("jamb", 0.15),
                    ("sill", 0.0),
                    ("splay", 0.0),
                ],
            ),
            (
                [2.4, 0.6, 2.4],
                vec![
                    ("point", 0.55),
                    ("jamb", 0.3),
                    ("course", 0.3),
                    ("joint", 0.0),
                ],
            ),
        ] {
            let [w, d, h] = size;
            let (table, shapes) = pointed_frame(w, h, d, &with).unwrap();
            assert!(table.check_pieces().is_empty());
            let pieces = table.pieces(rendom_core::ObjectId(1)).unwrap();
            let of = table.u32s("shape").unwrap();
            let bodies: Vec<_> = shapes.iter().map(|s| s.body().unwrap()).collect();
            // which stones hold a place of the frame
            let holds = |p: [f32; 3]| {
                let inside = |i: &usize| {
                    let (rest, shape) = (&pieces[*i], &shapes[of[*i] as usize - 1]);
                    let own = rendom_core::math::rotate_back(
                        rest.rest_turn,
                        rendom_core::math::sub(p, rest.rest_place),
                    );
                    let own = rendom_core::math::add(own, shape.middle());
                    bodies[of[*i] as usize - 1]
                        .faces
                        .iter()
                        .all(|f| f[0] * own[0] + f[1] * own[1] + f[2] * own[2] < f[3] - 1e-4)
                };
                (0..pieces.len()).filter(inside).count()
            };
            let (mut stone, mut all) = (0, 0);
            // in front, up to where the sill ends behind: there it falls, and the sides must come down to it
            let (mut foot, mut all_foot) = (0, 0);
            let sill = with
                .iter()
                .find(|(k, _)| *k == "sill")
                .map_or(0.18, |(_, v)| *v);
            let jamb = with
                .iter()
                .find(|(k, _)| *k == "jamb")
                .map_or(0.25, |(_, v)| *v);
            for i in 0..4000u32 {
                let p = [0, 1, 2]
                    .map(|axis| (f64::from(unit(of_element(i, axis))) - 0.5) * size[axis as usize]);
                let count = holds(p.map(|x| x as f32));
                assert!(count < 2, "{p:?} lies in {count} stones");
                let beside = p[0].abs() > 0.5 * w - jamb && p[2] < 0.0;
                if beside && p[1] > 0.45 * d {
                    all += 1;
                    stone += count;
                }
                if p[0].abs() > 0.5 * w - 0.6 * jamb && p[1] < -0.2 * d {
                    let low = p.map(|x| x as f32);
                    let low = [
                        low[0],
                        low[1],
                        (-0.5 * h + sill * f64::from(unit(of_element(i, 3)))) as f32,
                    ];
                    all_foot += 1;
                    foot += holds(low);
                }
                let opening =
                    p[0].abs() < 0.5 * w - jamb - 0.01 && p[2] > -0.5 * h + 0.2 && p[2] < 0.0;
                assert!(!opening || count == 0, "{p:?} stands in the window");
            }
            assert!(
                f64::from(stone as u32) > 0.9 * f64::from(all),
                "{stone} of {all}"
            );
            assert!(
                sill == 0.0 || foot as f64 > 0.9 * f64::from(all_foot),
                "{foot} of {all_foot} above the sill"
            );
            for (rest, n) in pieces.iter().zip(of) {
                let shape = &shapes[*n as usize - 1];
                for corner in &bodies[*n as usize - 1].corners {
                    let own = rendom_core::math::sub(*corner, shape.middle());
                    let p = rendom_core::math::add(
                        rest.rest_place,
                        rendom_core::math::rotate(rest.rest_turn, own),
                    );
                    let out = (0..3)
                        .map(|i| f64::from(p[i].abs()) - 0.5 * size[i])
                        .fold(f64::MIN, f64::max);
                    assert!(out < 0.03 * w, "{p:?} stands {out} out of {size:?}");
                }
            }
        }
        assert_eq!(
            pointed_frame(0.5, 2.0, 0.3, &[]).unwrap_err().code,
            "table.window"
        );
        assert_eq!(
            pointed_frame(2.0, 1.0, 0.3, &[]).unwrap_err().code,
            "table.window"
        );
    }

    #[test]
    fn the_same_seed_gives_the_same_and_another_one_another() {
        for (name, size) in [
            ("wall", [4.0, 0.5, 2.0]),
            ("round_wall", [4.0; 3]),
            ("scatter", [9.0, 4.0, 14.0]),
        ] {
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
        assert!(
            code("wall", json!({"cours": 1}))
                .1
                .contains("nearest: course")
        );
        assert_eq!(code("wall", json!({"stone": 0})).0, "knob.outside");
        assert_eq!(code("scatter", json!({"count": "many"})).0, "knob.outside");
        for builtin in &BUILTINS {
            assert!(builtin.knobs().iter().all(|knob| knob.check().is_empty()));
            assert!(builtin.knobs().iter().filter(|knob| !knob.fine).count() <= 7);
        }
    }
}
