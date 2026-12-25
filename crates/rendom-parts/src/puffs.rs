//! Dust that rises where the stones of a simulation strike: a table of grains out of the hits that `rendom bake` keeps.
//!
//! The recipe holds the digest of each table of hits, so another bake makes the dust `table.stale`. The grains lie where
//! the stones struck, wherever the object stands. A strike throws them flat and to all sides; some are large and faint,
//! and those of many strikes flow together into one cloud.

use crate::builtin::Given;
use crate::measure::number;
use crate::refused;
use rendom_core::time::TICKS_PER_SECOND;
use rendom_core::{Column, Digest, Error, Knob, Table};
use rendom_scene::TableFile;
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::f64::consts::TAU;
use std::path::Path;

/// The knob that names the simulation.
pub const ON_HITS: &str = "on_hits";
/// Tables of hits by file, with their digests, and the middle of the object: added to the recipe by the engine.
pub(crate) const HITS: &str = "hits";
pub(crate) const MIDDLE: &str = "middle";

/// Grains lie at most so far from a strike, as a share of how far it drives the dust.
const START: f64 = 0.12;
/// Of the grains of a strike so many are large and faint.
const HAZE: f64 = 0.5;
/// No large grain is thicker than this, or a strike of few grains would be a handful of balls.
const FAINT: f64 = 0.24;
/// A strike rolls up in so many billows.
const BILLOWS: usize = 5;

pub(crate) fn knobs() -> Vec<Knob> {
    vec![
        Knob::number("count", "", [1.0, 8_000_000.0], 400_000.0, "how many grains all strikes raise together"),
        Knob::number("spread", "m", [0.05, 100.0], 2.2, "how far a blow of 1000 N s drives the dust; eight times as hard twice as far"),
        Knob::number("weakest", "share", [0.0, 1.0], 0.05, "strikes weaker than this share of the hardest raise nothing, the others share the grains"),
        Knob::number("haze", "", [0.0, 1.0], 0.6, "0 only single grains, 0.2 a thin veil, 1 a thick white cloud"),
        Knob::number("grain", "m", [0.0005, 2.0], 0.03, "how wide the largest single grains are"),
        Knob::number("seed", "", [0.0, 16_777_216.0], 1.0, "another number is another chance").fine(),
    ]
}

/// One hit of a stone.
#[derive(Debug, Clone, Copy)]
struct Strike {
    tick: i32,
    place: [f32; 3],
    strength: f32,
}

fn no_bake(simulation: &str, what: String) -> Error {
    refused("cache.missing", format!("the hits of \"{simulation}\" {what}"), "rendom bake --scene scene.json")
}

fn home(simulation: &str) -> String {
    format!("baked/{}", simulation.replace('/', "~"))
}

/// The tables of hits of a simulation, by their files. `None`: it is not baked here.
pub(crate) fn hits_of(folder: &Path, simulation: &str) -> Result<Option<Value>, Error> {
    let path = folder.join(home(simulation)).join("bake.json");
    let text = match std::fs::read(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(no_bake(simulation, format!("cannot be read: {error}"))),
    };
    let bake: Value = serde_json::from_slice(&text).map_err(|error| no_bake(simulation, format!("cannot be read: {error}")))?;
    let lines = bake["hits"].as_array().into_iter().flatten();
    let hits: Map<String, Value> = lines.filter_map(|one| Some((one["file"].as_str()?.to_owned(), one["digest"].clone()))).collect();
    if hits.is_empty() {
        return Err(no_bake(simulation, "are not in its bake, which is older than they are".into()));
    }
    Ok(Some(hits.into()))
}

fn read(folder: &Path, simulation: &str, hits: &Value) -> Result<Vec<Strike>, Error> {
    let mut all = Vec::new();
    for (file, digest) in hits.as_object().into_iter().flatten() {
        let bytes = std::fs::read(folder.join(home(simulation)).join(file))
            .map_err(|error| no_bake(simulation, format!("are gone: {file}: {error}")))?;
        if json!(Digest::of(&bytes)) != *digest {
            return Err(no_bake(simulation, format!("are damaged: {file}")));
        }
        let table = TableFile::read_bytes(file, &bytes)?.columns;
        let (Some(ticks), Some(places), Some(strengths)) = (table.i32s("tick"), table.vec3s("place"), table.f32s("strength")) else {
            return Err(no_bake(simulation, format!("have no tick, place or strength: {file}")));
        };
        all.extend((0..ticks.len()).map(|row| Strike { tick: ticks[row], place: places[row], strength: strengths[row] }));
    }
    all.sort_by_key(|strike| strike.tick);
    if all.is_empty() {
        return Err(refused("table.empty", format!("in \"{simulation}\" nothing strikes anything"), "give it more time to fall, then bake again"));
    }
    Ok(all)
}

/// What counts as the hardest blow: one in a hundred is harder, so that a single wild one does not decide.
fn hardest(strikes: &[Strike]) -> f64 {
    let mut all: Vec<f32> = strikes.iter().map(|strike| strike.strength).collect();
    all.sort_by(f32::total_cmp);
    f64::from(all[(all.len() * 99 / 100).min(all.len() - 1)])
}

/// What the hits of a simulation are like, for the command that makes dust of them.
#[derive(Debug, Clone, PartialEq)]
pub struct Hits {
    /// The middle of a box around all strikes that count, with room for their dust, and its size.
    pub middle: [f64; 3],
    pub size: [f64; 3],
    /// How many there are, how many raise dust, and from which strength on (N s).
    pub all: usize,
    pub counted: usize,
    pub from: f64,
}

/// Looks at the hits of a simulation that lies in the folder of the scene.
pub fn look_at_hits(folder: &Path, simulation: &str, with: &Map<String, Value>) -> Result<Hits, Error> {
    let hits = hits_of(folder, simulation)?.ok_or_else(|| no_bake(simulation, "are not there: it is not baked".into()))?;
    let strikes = read(folder, simulation, &hits)?;
    let get = |name: &str| {
        let own = with.get(name).and_then(Value::as_f64);
        let knobs = knobs();
        let default = knobs.iter().find(|knob| knob.name == name).and_then(|knob| match knob.default {
            Some(rendom_core::Setting::Number(x)) => Some(f64::from(x)),
            _ => None,
        });
        own.or(default).unwrap_or_default()
    };
    let from = get("weakest") * hardest(&strikes);
    let counted: Vec<&Strike> = strikes.iter().filter(|strike| f64::from(strike.strength) >= from).collect();
    let room = 2.5 * reach(get("spread"), hardest(&strikes));
    let end = |axis: usize, side: f64| counted.iter().map(|one| side * f64::from(one.place[axis])).fold(f64::NEG_INFINITY, f64::max) * side;
    let ends = [0, 1, 2].map(|axis| [end(axis, -1.0) - if axis < 2 { room } else { 0.0 }, end(axis, 1.0) + room]);
    let round = |x: f64| (x * 100.0).round() / 100.0;
    Ok(Hits {
        middle: ends.map(|[low, high]| round(0.5 * (low + high))),
        size: ends.map(|[low, high]| round(high - low).max(0.01)),
        all: strikes.len(),
        counted: counted.len(),
        from,
    })
}

/// How far a blow drives the dust: a ball of air as heavy as the blow is hard.
fn reach(spread: f64, strength: f64) -> f64 {
    spread * (strength / 1000.0).cbrt()
}

/// The moment the simulation begins as it stands in the scene, for the motion of the dust.
pub fn begins<'a>(scene: &'a Value, simulation: &str) -> Option<&'a Value> {
    nodes(scene).find(|node| node["operator"] == "simulate" && node["name"] == simulation).map(|node| &node["set"]["at"])
}

/// The names of all simulations of a scene, each once.
pub fn simulations(scene: &Value) -> Vec<String> {
    let mut all: Vec<String> = Vec::new();
    for name in nodes(scene).filter(|node| node["operator"] == "simulate").filter_map(|node| node["name"].as_str()) {
        if !all.iter().any(|one| one == name) {
            all.push(name.to_owned());
        }
    }
    all
}

fn nodes(scene: &Value) -> impl Iterator<Item = &Value> {
    let objects = scene["objects"].as_array().into_iter().flatten();
    objects.flat_map(|object| object.pointer("/build/operators").and_then(Value::as_array).into_iter().flatten())
}

/// Dust hangs on the same moment as the fall it comes from, or it would rise too early or too late.
pub(crate) fn same_moment(scene: &Value, object: &Value, simulation: &str) -> Result<(), Error> {
    let own = object.pointer("/build/operators").and_then(Value::as_array).into_iter().flatten();
    let own = own.clone().position(|node| node["operator"] == "puff").map(|n| (n, &object["build"]["operators"][n]["set"]["at"]));
    match (own, begins(scene, simulation)) {
        (_, None) => {
            let known = simulations(scene).join(", ");
            Err(refused(
                "scene.unknown_name",
                format!("no motion `simulate` is called \"{simulation}\"; known: {known}"),
                "name one of them in with.on_hits",
            ))
        }
        (Some((n, own)), Some(falls)) if own != falls => {
            let name = object["name"].as_str().unwrap_or_default();
            Err(refused(
                "table.other_moment",
                format!("the dust of \"{name}\" begins at {own}, but \"{simulation}\" at {falls}"),
                format!("rendom scene set {name}.build.operators.{n}.set.at {falls}"),
            ))
        }
        _ => Ok(()),
    }
}

/// How much dust lies in one another around each strike: 1 for one alone, more for each that is near in place and time.
fn thickness(strikes: &[Strike], reach: impl Fn(&Strike) -> f64) -> Vec<f64> {
    const CELL: f64 = 1.5;
    const SECONDS: i32 = 3;
    let cell = |strike: &Strike| {
        let [x, y, z] = strike.place.map(|x| (f64::from(x) / CELL).floor() as i32);
        (x, y, z)
    };
    let seconds = |strike: &Strike| strike.tick / TICKS_PER_SECOND as i32;
    // The dust of a strike, in layers over a cell, by cell and second.
    let mut cells: BTreeMap<((i32, i32, i32), i32), f64> = BTreeMap::new();
    for strike in strikes {
        *cells.entry((cell(strike), seconds(strike))).or_default() += (reach(strike) / CELL).powi(2);
    }
    let of = |strike: &Strike| {
        let ((x, y, z), now) = (cell(strike), seconds(strike));
        let mut sum = 0.0;
        for near in 0..27 {
            let at = (x + near % 3 - 1, y + near / 3 % 3 - 1, z + near / 9 - 1);
            sum += (now - SECONDS..=now + 1).filter_map(|second| cells.get(&(at, second))).sum::<f64>();
        }
        (sum / 10.0).max(1.0)
    };
    strikes.iter().map(of).collect()
}

/// The height of the ground under each strike: that of the lowest strike near it.
fn ground(strikes: &[Strike]) -> Vec<f64> {
    const CELL: f64 = 3.0;
    let cell = |strike: &Strike| [0, 1].map(|axis| (f64::from(strike.place[axis]) / CELL).floor() as i32);
    let mut lowest: BTreeMap<[i32; 2], f64> = BTreeMap::new();
    for strike in strikes {
        let low = lowest.entry(cell(strike)).or_insert(f64::INFINITY);
        *low = low.min(f64::from(strike.place[2]));
    }
    let of = |strike: &Strike| {
        let [x, y] = cell(strike);
        let near = (0..9).filter_map(|n| lowest.get(&[x + n % 3 - 1, y + n / 3 - 1]));
        near.copied().fold(f64::INFINITY, f64::min)
    };
    strikes.iter().map(of).collect()
}

/// The grains, those of one strike side by side.
pub(crate) fn make(given: &Given, folder: &Path, with: &BTreeMap<String, Value>) -> Result<Table, Error> {
    let simulation = with[ON_HITS].as_str().unwrap_or_default();
    let strikes = read(folder, simulation, &with[HITS])?;
    let middle: [f64; 3] = std::array::from_fn(|axis| with[MIDDLE][axis].as_f64().unwrap_or_default());
    let hardest = hardest(&strikes);
    let least = given.get("weakest") * hardest;
    // a wild blow counts no more than two of the hardest
    let weight = |strike: &Strike| f64::from(strike.strength).min(2.0 * hardest);
    let strikes: Vec<Strike> = strikes.into_iter().filter(|strike| f64::from(strike.strength) >= least).collect();
    // the ground that its dust covers; so weak strikes of a first blow are seen as well as the last hard ones
    let covered = |strike: &Strike| weight(strike).powf(2.0 / 3.0);
    let all: f64 = strikes.iter().map(covered).sum();
    let ground = ground(&strikes);
    let (count, haze) = (given.get("count").round(), given.get("haze"));

    let thick = thickness(&strikes, |strike| reach(given.get("spread"), weight(strike)));
    let (mut places, mut radii, mut colours, mut born, mut throws, mut lasts) = (vec![], vec![], vec![], vec![], vec![], vec![]);
    let mut sum = 0.0;
    for (n, strike) in strikes.iter().enumerate() {
        let own = weight(strike);
        sum += covered(strike);
        let high = (f64::from(strike.place[2]) - ground[n]).max(0.0);
        let until = (count * sum / all).round() as usize;
        let grains = until.saturating_sub(places.len()).max(1) as f64;
        let reach = reach(given.get("spread"), own);
        let hazy = (grains * HAZE).max(1.0);
        // The large ones together cover the ground of the strike as densely as `haze` says, however many there are; and
        // where many strikes lie in one another each gives less, so that a thick cloud is as bright as stone, not brighter.
        let covers = hazy * (0.22_f64 / 0.8).powi(2);
        let faint = (3.4 * haze / covers).min(FAINT * haze) * (1.0 - (-thick[n]).exp()) / thick[n];
        // It goes in billows, another way at each strike.
        let billows: [([f64; 3], f64); BILLOWS] = std::array::from_fn(|k| {
            let chance = |which| given.chance(n, 2_000 + 8 * k as u32 + which);
            let (round, out, wide) = (TAU * (k as f64 + chance(0)) / BILLOWS as f64, 0.25 + 0.6 * chance(1), 0.2 + 0.2 * chance(2));
            ([out * round.cos(), out * round.sin(), wide * (0.3 + 0.7 * chance(3))], wide)
        });
        while places.len() < until {
            let id = places.len();
            let chance = |which| given.chance(id, which);
            let large = chance(0) < HAZE;
            let round = TAU * chance(1);
            let (to, light) = if chance(3) < 0.72 {
                let (middle, wide) = billows[(chance(10) * BILLOWS as f64) as usize % BILLOWS];
                let (up, from) = (2.0 * chance(11) - 1.0, wide * chance(2).powf(0.45));
                let flat = from * (1.0 - up * up).sqrt();
                let to = [middle[0] + flat * round.cos(), middle[1] + flat * round.sin(), (middle[2] + 0.8 * from * up).abs()];
                // no grain shades another, so the lower side of a billow is made darker
                (to, 0.3 + 0.7 * (0.5 + 0.5 * up * from / wide).powf(1.5))
            } else {
                // a thin skirt runs ahead of it along the ground
                let out = 0.2 + 1.0 * chance(2).sqrt();
                ([out * round.cos(), out * round.sin(), 0.1 * chance(4) * out], 0.55)
            };
            let from = [0, 1, 2].map(|axis| START * reach * (chance(4 + axis) - if axis < 2 { 0.5 } else { 0.0 }));
            places.push([0, 1, 2].map(|axis| (f64::from(strike.place[axis]) + from[axis] - middle[axis]) as f32));
            // stones that fall take the air along: dust of a strike high up reaches down to the ground
            let down = high * chance(12).sqrt();
            throws.push([reach * to[0], reach * to[1], reach * to[2] - down].map(|x| x as f32));
            let (radius, colour) = match large {
                true => (reach * (0.14 + 0.16 * chance(7)), (faint * light).min(1.0)),
                false => (0.5 * given.get("grain") * (0.35 + 0.65 * chance(7).powi(4)), (1.0 - 0.7 * haze) * light),
            };
            radii.push(radius.max(1e-5) as f32);
            colours.push([colour as f32; 3]);
            let late = 0.1 * chance(8);
            born.push(strike.tick + (late * TICKS_PER_SECOND as f64) as i32);
            // the hardest blows hang longest
            lasts.push(((0.45 + 0.9 * chance(9)) * (0.6 + 0.4 * (own / hardest).min(1.0))) as f32);
        }
    }
    Ok(Table::default()
        .with("id", Column::U32((1..=places.len() as u32).collect()))
        .with("rest_place", Column::Vec3(places))
        .with("rest_radius", Column::F32(radii))
        .with("colour", Column::Vec3(colours))
        .with("born", Column::I32(born))
        .with("throw", Column::Vec3(throws))
        .with("lasts", Column::F32(lasts)))
}

/// The middle of the object, three plain numbers.
pub(crate) fn middle(object: &Value) -> Result<Value, Error> {
    let at = object["at"].as_array().filter(|at| at.len() == 3);
    let at: Option<Vec<f64>> = at.and_then(|at| at.iter().map(Value::as_f64).collect());
    let turned = object["yaw"].as_f64().is_some_and(|yaw| yaw != 0.0) || ["on", "aside", "screen", "align"].iter().any(|key| object.get(*key).is_some());
    match at.filter(|_| !turned) {
        Some(at) => Ok(at.into_iter().map(number).collect()),
        None => Err(refused(
            "table.place",
            "dust from hits lies where the stones strike: its object has \"at\": [x, y, z], no \"on\" and no \"yaw\"",
            "leave them out, and make it with rendom table make NAME --builtin puffs",
        )),
    }
}
