//! From places inside a box to relations in the scene.
//!
//! The relations of an object place its whole box: "right of the hall" lets the left face of the
//! box touch the hall. A member or a copy gets the same relations, and `aside` says how far its
//! own box is from doing the same.

use crate::measure::number;
use crate::part::PLACE;
use crate::{Entry, refused};
use rendom_core::{Error, Strikes};
use rendom_layout::{LayoutScene, solve};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::rc::Rc;

/// Where a smaller box lies in a larger one, on x, y and z.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Within {
    /// From the lower face of the larger box (left, front, foot) up to that of the smaller.
    pub low: [f64; 3],
    /// From the middle of the larger to the middle of the smaller.
    pub mid: [f64; 3],
    /// From the upper face of the smaller (right, back, top) up to that of the larger.
    pub high: [f64; 3],
}

impl Within {
    /// A box with half sizes `own`, with its middle at `mid` in a box with half sizes `whole`.
    pub fn new(whole: [f64; 3], own: [f64; 3], mid: [f64; 3]) -> Self {
        let at = |axis: usize, side: f64| short(whole[axis] + side * mid[axis] - own[axis]);
        Self {
            low: std::array::from_fn(|axis| at(axis, 1.0)),
            mid: mid.map(short),
            high: std::array::from_fn(|axis| at(axis, -1.0)),
        }
    }

    /// The place of a box in `self`, seen from what `self` lies in.
    pub fn then(&self, inner: &Self) -> Self {
        let sum = |a: [f64; 3], b: [f64; 3]| std::array::from_fn(|axis| a[axis] + b[axis]);
        Self {
            low: sum(self.low, inner.low),
            mid: sum(self.mid, inner.mid),
            high: sum(self.high, inner.high),
        }
    }
}

/// To a hundredth of a millimetre: what a solver in 32 bits leaves over is no measure.
pub(crate) fn short(metres: f64) -> f64 {
    (metres * 1e5).round() / 1e5 + 0.0
}

/// Half of the box round a thing that is turned by `yaw` degrees, as the solver takes it.
pub(crate) fn half_box(size: [f64; 3], yaw: f64) -> [f64; 3] {
    let turn = f64::from(yaw as f32).to_radians();
    let (sin, cos) = (turn.sin().abs(), turn.cos().abs());
    [
        0.5 * (size[0] * cos + size[1] * sin),
        0.5 * (size[0] * sin + size[1] * cos),
        0.5 * size[2],
    ]
}

/// Cosine and sine of an angle in degrees, exact at quarter turns.
pub(crate) fn way(degrees: f64) -> [f64; 2] {
    let degrees = degrees.rem_euclid(360.0);
    match degrees {
        0.0 => [1.0, 0.0],
        90.0 => [0.0, 1.0],
        180.0 => [-1.0, 0.0],
        270.0 => [0.0, -1.0],
        _ => [degrees.to_radians().cos(), degrees.to_radians().sin()],
    }
}

/// The keys of an entry that place it.
pub(crate) fn place_of(entry: &Entry) -> Entry {
    let keys = PLACE.iter();
    keys.filter_map(|key| Some(((*key).to_owned(), entry.get(*key)?.clone())))
        .collect()
}

/// Which directions, x and y, the keys fix, and by what.
pub(crate) fn sources(place: &Entry) -> [Vec<String>; 2] {
    let mut found = [Vec::new(), Vec::new()];
    for (axis, keys) in [["at", "left_of", "right_of"], ["at", "front_of", "behind"]]
        .iter()
        .enumerate()
    {
        let there = keys.iter().filter(|key| place.contains_key(**key));
        found[axis].extend(there.map(|key| (*key).to_owned()));
        for whole in ["align", "inside"] {
            for (word, sides) in [
                ("x", 0),
                ("left", 0),
                ("right", 0),
                ("y", 1),
                ("front", 1),
                ("back", 1),
            ] {
                if sides == axis && place.get(whole).is_some_and(|v| v.get(word).is_some()) {
                    found[axis].push(format!("{whole}.{word}"));
                }
            }
        }
    }
    if place.contains_key("screen") {
        found[0].push("screen".into());
    }
    found
}

/// The two numbers of `aside`, 0 if there are none.
fn aside(place: &Entry) -> [f64; 2] {
    let own = |axis: usize| place.get("aside")?.get(axis)?.as_f64();
    std::array::from_fn(|axis| own(axis).unwrap_or(0.0))
}

fn put_aside(place: &mut Entry, aside: [f64; 2]) {
    if aside == [0.0; 2] {
        place.remove("aside");
    } else {
        place.insert("aside".into(), aside.map(number).to_vec().into());
    }
}

/// The relations of a whole, for a box within it. A direction that nothing fixes takes the middle
/// of a neighbour for both, so only the distance of the middles counts.
pub(crate) fn carry(place: &Entry, within: &Within) -> Entry {
    let mut own = place.clone();
    let mut aside = aside(place);
    for (axis, sources) in sources(place).iter().enumerate() {
        let source = sources.first().map_or("", String::as_str);
        match source {
            "at" => add_at(&mut own, axis, within.mid[axis]),
            "right_of" | "behind" | "inside.left" | "inside.front" | "align.left"
            | "align.front" => aside[axis] += within.low[axis],
            "left_of" | "front_of" | "inside.right" | "inside.back" | "align.right"
            | "align.back" => aside[axis] -= within.high[axis],
            _ => aside[axis] += within.mid[axis],
        }
    }
    put_aside(&mut own, aside);
    add_at(&mut own, 2, within.mid[2]);
    if within.low[2] != 0.0 && own.contains_key("on") {
        let lift = own.get("lift").and_then(Value::as_f64).unwrap_or(0.0);
        own.insert("lift".into(), number(lift + within.low[2]));
    }
    own
}

fn add_at(place: &mut Entry, axis: usize, metres: f64) {
    let at = place.get_mut("at").and_then(|at| at.get_mut(axis));
    if let Some(at) = at
        && metres != 0.0
        && let Some(old) = at.as_f64()
    {
        *at = number(old + metres);
    }
}

/// A member with measures in metres, for the solver of the box.
pub(crate) struct Inner {
    pub name: String,
    pub size: [f64; 3],
    pub yaw: f64,
    /// Its relations as they stand in the part.
    pub place: Entry,
}

/// The middle of each member from the middle of the box, before the box is turned.
pub(crate) type Middles = Rc<BTreeMap<String, [f64; 3]>>;

/// Boxes that were solved before: ten equal towers are one.
pub(crate) type Solved = BTreeMap<String, Middles>;

/// Solves the relations inside a part. The floor of the box is a thing called `self`.
pub(crate) fn solve_inside(
    part: &str,
    user: &str,
    size: [f64; 3],
    members: &[&Inner],
    solved: &mut Solved,
) -> Result<Middles, Error> {
    let mut objects = vec![json!({
        "name": "self", "size": [size[0], size[1], 1], "at": [0, 0, -0.5 * size[2] - 0.5]
    })];
    for member in members {
        let mut own = member.place.clone();
        own.insert("name".into(), member.name.as_str().into());
        own.insert("size".into(), member.size.to_vec().into());
        own.insert("yaw".into(), member.yaw.into());
        if stands_on_floor(&member.place) {
            own.insert("on".into(), "self".into());
        }
        objects.push(own.into());
    }
    let key = Value::Array(objects.clone()).to_string();
    if let Some(middles) = solved.get(&key) {
        return Ok(middles.clone());
    }
    let scene = json!({
        "schema": rendom_scene::SCHEMA, "name": "inside", "frame": [1, 1], "seed": 0, "objects": objects,
        "shots": [{"name": "none", "from": 0, "to": 1,
                   "camera": {"pos": [0, -1, 0], "target": [0, 0, 0], "vfov": 30}}]
    });
    let place = |mut error: Error| {
        error.message = format!("part \"{part}\", used by {user}: {}", error.message);
        if error.code == "scene.unknown_name" {
            error.next = "a part knows only its own members: name one of them, or \"self\"".into();
        }
        error
    };
    let scene = LayoutScene::read("scene.json", &scene.to_string()).map_err(|error| Error {
        place: None,
        ..place(error)
    })?;
    let scene = solve(&scene, &Strikes::default()).map_err(place)?.scene;
    // 32 bits hold about seven digits; the shortest number with them is the one that was meant.
    let middles: Middles = Rc::new(
        scene.objects[1..]
            .iter()
            .map(|o| {
                let at =
                    o.at.map(|x| short(x.to_string().parse().unwrap_or(f64::from(x))));
                (o.name.to_string(), at)
            })
            .collect(),
    );
    fills(part, user, size, members, &middles)?;
    solved.insert(key, middles.clone());
    Ok(middles)
}

/// Does a member say nothing about its height? Then it stands on the floor of the box.
pub(crate) fn stands_on_floor(place: &Entry) -> bool {
    let high = place.get("at").and_then(|at| at.get(2)).is_some();
    !place.contains_key("on") && !high
}

/// The members together must be as large as the size at the object says.
fn fills(
    part: &str,
    user: &str,
    size: [f64; 3],
    members: &[&Inner],
    middles: &BTreeMap<String, [f64; 3]>,
) -> Result<(), Error> {
    let faces = |axis: usize| {
        let mut low = f64::INFINITY;
        let mut high = f64::NEG_INFINITY;
        for member in members {
            let (mid, half) = (middles[&member.name], half_box(member.size, member.yaw));
            low = low.min(mid[axis] - half[axis]);
            high = high.max(mid[axis] + half[axis]);
        }
        [low, high]
    };
    let mut errors = Vec::new();
    for (axis, words) in [["left", "right"], ["front", "back"], ["foot", "top"]]
        .iter()
        .enumerate()
    {
        let [low, high] = faces(axis);
        let half = 0.5 * size[axis];
        for (word, over) in [(words[0], -half - low), (words[1], high - half)] {
            if over.abs() > rendom_layout::CONTACT_TOLERANCE_M {
                let how = if over > 0.0 { "beyond" } else { "short of" };
                errors.push(refused(
                    "part.box",
                    format!(
                        "part \"{part}\", used by {user}: its members end {:.3} m {how} the {word} of the box {size:?} that \"size\" gives",
                        over.abs()
                    ),
                    "let the members fill \"self\", or correct \"size\" at the object",
                ));
            }
        }
    }
    Error::all(errors).map_or(Ok(()), Err)
}
