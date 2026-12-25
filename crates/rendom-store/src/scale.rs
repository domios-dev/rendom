//! Makes a thing or a group larger: every metre that is written inside it is multiplied once, and no factor stays in
//! the text of the scene.
//!
//! Inside means: sizes, tables of pieces, and the distances between members of the group. Where the whole stands is
//! not inside: the distance to a thing that does not grow stays, what stands by `at` keeps its foot, and members that
//! lean on one thing outside spread around their common middle.

use crate::StoreError;
use crate::arrange::{clean_number, for_each_entity_mut};
use crate::path::{
    TargetLocation, known_names, locate_root, nearest_names, parse_size_expr, split_member_ref,
};
use crate::scene_lock::expand_group_members;
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};

type Entity = Map<String, Value>;

/// Multiplies all metres inside `name`; with `axis` only those along x (0), y (1) or z (2) of each thing.
pub(crate) fn scale_in_scene(
    scene: &mut Value,
    name: &str,
    factor: f64,
    axis: Option<usize>,
) -> Result<(), StoreError> {
    if !factor.is_finite() || factor <= 0.0 {
        return Err(StoreError::invalid_value(
            "factor",
            "scale factor must be a positive finite number",
            "pass a positive factor such as: rendom scene scale castle 1.25",
        ));
    }
    let inside = members(scene, name)?;
    let times: [f64; 3] = std::array::from_fn(|i| {
        if axis.is_none_or(|axis| axis == i) {
            factor
        } else {
            1.0
        }
    });
    let Some(objects) = scene.get_mut("objects") else {
        return Ok(());
    };

    // What leans on the same thing outside spreads around its common middle, upwards from its lowest foot.
    let mut spread: BTreeMap<(String, usize), [f64; 2]> = BTreeMap::new();
    for_each_entity_mut(objects, |thing| {
        if !is_inside(thing, &inside) {
            return;
        }
        for (key, i, metres) in outside(thing, &inside) {
            let range = spread.entry((key, i)).or_insert([metres; 2]);
            *range = [range[0].min(metres), range[1].max(metres)];
        }
    });
    let moved = |key: String, i: usize, metres: f64| {
        let [low, high] = spread.get(&(key, i)).copied().unwrap_or([metres; 2]);
        let still = if i == 2 { low } else { 0.5 * (low + high) };
        still + (metres - still) * times[i]
    };
    for_each_entity_mut(objects, |thing| {
        if is_inside(thing, &inside) {
            scale_place(thing, &inside, times, &moved);
            scale_size(thing, &inside, times);
            scale_build(thing, times);
        }
    });
    Ok(())
}

/// What a change of size does not reach, each with the way round it.
pub fn not_scaled(scene: &Value, name: &str, axis: Option<usize>) -> Vec<String> {
    let Ok(inside) = members(scene, name) else {
        return Vec::new();
    };
    let mut scene = scene.clone();
    let mut left = Vec::new();
    let Some(objects) = scene.get_mut("objects") else {
        return left;
    };
    for_each_entity_mut(objects, |thing| {
        if !is_inside(thing, &inside) {
            return;
        }
        let own = thing["name"].as_str().unwrap_or_default().to_owned();
        for (i, size) in thing
            .get("size")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .enumerate()
        {
            if let Some(from) = size
                .as_str()
                .and_then(size_of)
                .filter(|from| !inside.contains(*from))
                && axis.is_none_or(|axis| axis == i)
            {
                let word = ["width", "depth", "height"][i];
                left.push(format!("{own}: its {word} is taken from {from}, which does not grow; write metres there, or scale {from}"));
            }
        }
        let table = thing.get("build").and_then(|build| build.get("table"));
        if table.is_some_and(|table| table.get("file").is_some() && table.get("made_by").is_none())
        {
            left.push(format!("{own}: its pieces lie in a file and keep their size; make the table anew for the new size"));
        }
    });
    left
}

/// The names of all objects that are meant.
fn members(scene: &Value, name: &str) -> Result<BTreeSet<String>, StoreError> {
    let Some(loc) = locate_root(scene, name) else {
        let near = nearest_names(name, &known_names(scene), 3);
        return Err(StoreError::unknown_name(name, &near));
    };
    match loc {
        TargetLocation::ArrayItem {
            coll: "objects", ..
        }
        | TargetLocation::MapItem {
            coll: "objects", ..
        } => Ok(BTreeSet::from([name.to_owned()])),
        TargetLocation::ArrayItem { coll: "groups", .. }
        | TargetLocation::MapItem { coll: "groups", .. } => {
            Ok(expand_group_members(scene, name).into_iter().collect())
        }
        _ => Err(StoreError::invalid_value(
            name,
            &format!("'{name}' is not an object or group and cannot be scaled"),
            "pass an object or group name to scale",
        )),
    }
}

fn is_inside(thing: &Entity, inside: &BTreeSet<String>) -> bool {
    thing
        .get("name")
        .and_then(Value::as_str)
        .is_some_and(|name| inside.contains(name))
}

/// The thing that a size such as `lawn+0.3` takes its measure from.
fn size_of(text: &str) -> Option<&str> {
    parse_size_expr(text).map(|(base, _)| split_member_ref(base).0)
}

fn target<'a>(thing: &'a Entity, key: &str) -> Option<&'a str> {
    let name = match key.split_once('.') {
        None => thing.get(key)?,
        Some((key, side)) => thing.get(key)?.get(side)?,
    };
    name.as_str().map(|name| split_member_ref(name).0)
}

/// By which key a thing gets its place along x or y, and the thing that this key names.
fn leans_on(thing: &Entity, axis: usize) -> Option<(&'static str, &str)> {
    const OWN: [&[&str]; 2] = [
        &[
            "left_of",
            "right_of",
            "align.left",
            "align.right",
            "align.x",
        ],
        &["front_of", "behind", "align.front", "align.back", "align.y"],
    ];
    const SIDES: [[&str; 2]; 2] = [["left", "right"], ["front", "back"]];
    let named = |keys: &[&'static str]| {
        keys.iter()
            .find_map(|key| Some((*key, target(thing, key)?)))
    };
    let is_inset = SIDES[axis].iter().any(|side| {
        thing
            .get("inside")
            .is_some_and(|inside| inside.get(side).is_some())
    });
    // Without a key of its own the direction takes the middle of the neighbour, else of the support.
    let by_support = || Some(("on", target(thing, "on")?));
    match named(OWN[axis]) {
        Some(found) => Some(found),
        None if is_inset => by_support(),
        None => named(&["left_of", "right_of", "front_of", "behind"][..]).or_else(by_support),
    }
}

/// The distances from things that do not grow: what they are measured from, the direction, the metres.
fn outside(thing: &Entity, inside: &BTreeSet<String>) -> Vec<(String, usize, f64)> {
    let mut found = Vec::new();
    if let Some(at) = thing.get("at").and_then(Value::as_array) {
        for (i, metres) in at.iter().enumerate().take(3) {
            let Some(metres) = metres.as_f64() else {
                continue;
            };
            let foot = if i == 2 {
                metres - 0.5 * height(thing)
            } else {
                metres
            };
            found.push(("at".to_owned(), i, foot));
        }
        return found;
    }
    for i in 0..2 {
        if let Some((key, name)) = leans_on(thing, i).filter(|(_, name)| !inside.contains(*name)) {
            let metres = thing
                .get("aside")
                .and_then(|aside| aside.get(i)?.as_f64())
                .unwrap_or(0.0);
            found.push((format!("{key} {name}"), i, metres));
        }
    }
    if let Some(name) = target(thing, "on").filter(|name| !inside.contains(*name)) {
        let metres = thing.get("lift").and_then(Value::as_f64).unwrap_or(0.0);
        found.push((format!("on {name}"), 2, metres));
    }
    found
}

fn height(thing: &Entity) -> f64 {
    thing
        .get("size")
        .and_then(|size| size.get(2)?.as_f64())
        .unwrap_or(0.0)
}

fn times(value: &mut Value, by: f64) {
    if let Some(metres) = value.as_f64().filter(|_| by != 1.0) {
        *value = clean_number(metres * by);
    }
}

fn each(three: &mut Value, by: [f64; 3]) {
    let numbers = three.as_array_mut().into_iter().flatten();
    numbers.zip(by).for_each(|(value, by)| times(value, by));
}

fn set(value: &mut Value, metres: f64) {
    // A number that stays the same stays as it was written.
    if value
        .as_f64()
        .is_some_and(|old| (old - metres).abs() > 1e-9)
    {
        *value = clean_number(metres);
    }
}

fn scale_place(
    thing: &mut Entity,
    inside: &BTreeSet<String>,
    by: [f64; 3],
    moved: &impl Fn(String, usize, f64) -> f64,
) {
    let from_outside = outside(thing, inside);
    let half = 0.5 * height(thing) * by[2];
    for (key, i, metres) in from_outside.iter().cloned() {
        let by_at = key == "at";
        let now = moved(key, i, metres);
        if by_at {
            set(&mut thing["at"][i], if i == 2 { now + half } else { now });
        } else if i == 2 {
            if let Some(lift) = thing.get_mut("lift") {
                set(lift, now);
            }
        } else if (now - metres).abs() > 1e-9 {
            // The one that stood in the middle of the others may have had no `aside`.
            let aside = thing
                .entry("aside")
                .or_insert_with(|| serde_json::json!([0, 0]));
            set(&mut aside[i], now);
        }
    }
    let is_outside = |i: usize| from_outside.iter().any(|(_, axis, _)| *axis == i);
    for i in (0..2).filter(|i| !is_outside(*i)) {
        if let Some(aside) = thing.get_mut("aside").and_then(|aside| aside.get_mut(i)) {
            times(aside, by[i]);
        }
    }
    if target(thing, "on").is_some_and(|name| inside.contains(name)) {
        if let Some(lift) = thing.get_mut("lift") {
            times(lift, by[2]);
        }
        for (side, i) in [("left", 0), ("right", 0), ("front", 1), ("back", 1)] {
            if let Some(inset) = thing
                .get_mut("inside")
                .and_then(|inside| inside.get_mut(side))
            {
                times(inset, by[i]);
            }
        }
    }
    // One `gap` belongs to all neighbours; it grows only if all of them do, in the same way.
    let sides = [
        ("left_of", 0),
        ("right_of", 0),
        ("front_of", 1),
        ("behind", 1),
    ];
    let gaps: Vec<f64> = sides
        .iter()
        .filter_map(|(key, i)| {
            Some(if inside.contains(target(thing, key)?) {
                by[*i]
            } else {
                1.0
            })
        })
        .collect();
    if let (Some(first), Some(gap)) = (gaps.first().copied(), thing.get_mut("gap"))
        && gaps.iter().all(|one| *one == first)
    {
        times(gap, first);
    }
    if let Some(repeat) = thing.get_mut("repeat") {
        let along = ["x", "y", "z"]
            .iter()
            .position(|axis| repeat["along"] == *axis);
        if let (Some(i), Some(gap)) = (along, repeat.get_mut("gap")) {
            times(gap, by[i]);
        }
        let around = repeat["around"]
            .as_str()
            .is_some_and(|name| inside.contains(split_member_ref(name).0));
        if let Some(radius) = repeat
            .get_mut("radius")
            .filter(|_| around && by[0] == by[1])
        {
            times(radius, by[0]);
        }
    }
}

fn scale_size(thing: &mut Entity, inside: &BTreeSet<String>, by: [f64; 3]) {
    let sizes = thing.get_mut("size").and_then(Value::as_array_mut);
    for (size, by) in sizes.into_iter().flatten().zip(by) {
        times(size, by);
        // `lawn+0.3`: the lawn grows by itself, the rest here.
        let grown = size.as_str().filter(|_| by != 1.0).and_then(|text| {
            let (base, rest) = parse_size_expr(text)?;
            let metres = rest.trim().parse::<f64>().ok()?;
            inside.contains(split_member_ref(base).0).then(|| {
                let metres = clean_number(metres * by).as_f64().unwrap_or_default();
                format!("{base}{metres:+}")
            })
        });
        if let Some(grown) = grown {
            *size = Value::from(grown);
        }
    }
}

/// The pieces that the text itself holds. The floor of a `fall` stays: it is a height in the world. A table that is made grows with the size when it is made anew.
fn scale_build(thing: &mut Entity, by: [f64; 3]) {
    let Some(build) = thing.get_mut("build").and_then(Value::as_object_mut) else {
        return;
    };
    for table in ["table", "extra"] {
        let Some(table) = build.get_mut(table).and_then(Value::as_object_mut) else {
            continue;
        };
        let turns = table
            .get("rest_turn")
            .and_then(|turns| turns.get("turn"))
            .and_then(Value::as_array)
            .cloned();
        for (name, column) in table.iter_mut() {
            let Some((kind, rows)) = column
                .as_object_mut()
                .and_then(|column| column.iter_mut().next())
            else {
                continue;
            };
            let rows = rows.as_array_mut().into_iter().flatten().enumerate();
            match (name.as_str(), kind.as_str()) {
                ("full_size", "vec3") => rows.for_each(|(row, size)| {
                    let own = turns.as_ref().and_then(|turns| turns.get(row));
                    let own = own.map_or(by, |turn| along_own_axes(turn, by));
                    each(size, own);
                }),
                ("anchor_place", _) => {}
                (name, "vec3") if name.ends_with("_place") => rows.for_each(|(_, place)| {
                    each(place, by);
                }),
                // How high it flies on its way.
                ("lift", "f32") => rows.for_each(|(_, lift)| times(lift, by[2])),
                _ => {}
            }
        }
    }
}

/// How much longer the edges of a turned piece become. `turn` is a quaternion `[x, y, z, w]`.
fn along_own_axes(turn: &Value, by: [f64; 3]) -> [f64; 3] {
    let part = |i: usize| turn[i].as_f64().unwrap_or(if i == 3 { 1.0 } else { 0.0 });
    let [x, y, z, w] = std::array::from_fn(part);
    let edges = [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y + w * z),
            2.0 * (x * z - w * y),
        ],
        [
            2.0 * (x * y - w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z + w * x),
        ],
        [
            2.0 * (x * z + w * y),
            2.0 * (y * z - w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ];
    if by[0] == by[1] && by[1] == by[2] {
        return by;
    }
    edges.map(|edge| {
        (0..3)
            .map(|i| (edge[i] * by[i]).powi(2))
            .sum::<f64>()
            .sqrt()
    })
}
