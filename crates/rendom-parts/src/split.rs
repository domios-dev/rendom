//! The way out: the members of a part or a repeat become ordinary objects, for good.

use crate::measure::Measure;
use crate::unfold::{Unfolded, through, unfold_value};
use crate::{Entry, entries, name_of, refused, unknown};
use rendom_core::random::of_element;
use rendom_core::{Error, Name};
use rendom_scene::TableFile;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;

/// A scene in which one part or repeat was written out.
#[derive(Debug, Clone, PartialEq)]
pub struct Split {
    /// The whole new scene text. Written as one revision, one undo takes it back.
    pub scene: Value,
    /// Old name with a stroke and new ordinary name of every member and copy. A film shader that
    /// names one of them by its `OBJECT_` constant needs the new one.
    pub names: Vec<(String, String)>,
}

/// Writes the unfolded objects of `name` into the scene in its place. The picture stays the same:
/// the stones keep the seeds they had by their old names, and everything that referred to a member
/// refers to it by its new name. The part itself stays under `parts` for its other uses.
pub fn split(scene: &Value, name: &str) -> Result<Split, Error> {
    work(scene, name, None)
}

/// The same for a scene whose members have table files of other makers: it looks into them
/// whether the stones have seeds of their own.
pub fn split_in(folder: &Path, scene: &Value, name: &str) -> Result<Split, Error> {
    work(scene, name, Some(folder))
}

fn work(scene: &Value, name: &str, folder: Option<&Path>) -> Result<Split, Error> {
    let before = unfold_value(scene)?;
    let index = entries(scene, "objects").position(|entry| name_of(entry) == name);
    let Some(index) = index else {
        return Err(match before.made.get(name) {
            Some(origin) => refused(
                "part.member",
                format!(
                    "\"{name}\" is a member of \"{}\" and cannot be split alone",
                    origin.object
                ),
                format!("rendom scene split {}", origin.object),
            ),
            None => {
                let known = entries(scene, "objects").map(name_of);
                unknown("object", name, known, "rendom scene show")
            }
        });
    };
    if !before.made.values().any(|origin| origin.object == name) {
        return Err(refused(
            "split.nothing",
            format!("\"{name}\" uses no part and repeats nothing"),
            "it is an ordinary object already: change it with rendom scene set",
        ));
    }
    let names: BTreeMap<String, String> = before
        .made
        .iter()
        .filter(|(_, origin)| origin.object == name)
        .map(|(old, _)| (old.clone(), old.replace('/', "_")))
        .collect();
    let taken = |new: &String| {
        let mut all = entries(scene, "objects").chain(entries(scene, "groups"));
        all.any(|entry| name_of(entry) == new)
    };
    if let Some((old, new)) = names.iter().find(|(_, new)| taken(new)) {
        return Err(refused(
            "scene.duplicate_name",
            format!("\"{old}\" would become \"{new}\", and this name is used already"),
            format!("rendom scene rename {new} <another name>"),
        ));
    }

    let mut after = scene.clone();
    let ordinary = |entry: &Entry| ordinary(entry, &names, &before);
    let mut objects = Vec::new();
    for (i, entry) in entries(scene, "objects").enumerate() {
        if i != index {
            objects.push(Value::Object(ordinary(entry)));
            continue;
        }
        for made in entries(&before.scene, "objects")
            .skip(before.became[i].start)
            .take(before.became[i].len())
        {
            let mut entry = ordinary(made);
            write_seed(&mut entry, name_of(made), folder)?;
            objects.push(entry.into());
        }
    }
    after["objects"] = objects.into();
    let of_split = |group: &&Entry| name_of(group) == name || names.contains_key(name_of(group));
    let old = entries(scene, "groups");
    let groups: Vec<Value> = old
        .chain(entries(&before.scene, "groups").filter(of_split))
        .map(|group| rename_group(group, &names))
        .collect();
    if !groups.is_empty() {
        after["groups"] = groups.into();
    }
    if let Some(shots) = after.get_mut("shots").and_then(Value::as_array_mut) {
        shots.iter_mut().for_each(|shot| rename_shot(shot, &names));
    }
    // What was written must be read again, else nothing is given back.
    unfold_value(&after)?;
    Ok(Split {
        scene: after,
        names: names.into_iter().collect(),
    })
}

fn rename(value: &mut Value, names: &BTreeMap<String, String>) {
    if let Some(new) = value.as_str().and_then(|old| names.get(old)) {
        *value = new.as_str().into();
    }
}

/// An object with new names in everything that refers to others.
fn ordinary(entry: &Entry, names: &BTreeMap<String, String>, before: &Unfolded) -> Entry {
    let mut entry = entry.clone();
    for key in ["name", "on", "left_of", "right_of", "front_of", "behind"] {
        if let Some(value) = entry.get_mut(key) {
            rename(value, names);
        }
    }
    if let Some(align) = entry.get_mut("align").and_then(Value::as_object_mut) {
        align.values_mut().for_each(|value| rename(value, names));
    }
    if let Some(around) = entry.get_mut("repeat").and_then(|v| v.get_mut("around")) {
        rename(around, names);
    }
    if let Some(into) = entry.get_mut("into").and_then(Value::as_array_mut) {
        into.iter_mut().for_each(|value| rename(value, names));
    }
    let size = entry.get_mut("size").and_then(Value::as_array_mut);
    for (axis, value) in size.into_iter().flatten().enumerate() {
        let Ok(size) = Measure::read(value, |_| Ok(0.0)) else {
            continue;
        };
        // A size that names the split thing as a whole now names the member that is as large.
        let of_split = |of: &String| {
            before.like.contains_key(of)
                && (names.contains_key(of)
                    || names.keys().any(|n| n.starts_with(&format!("{of}/"))))
        };
        let mut new = match &size.of {
            Some(of) if of_split(of) => through(size.clone(), axis, &before.like),
            _ => size.clone(),
        };
        new.of = new.of.map(|of| names.get(&of).cloned().unwrap_or(of));
        if new != size {
            *value = new.write();
        }
    }
    entry
}

fn rename_group(group: &Entry, names: &BTreeMap<String, String>) -> Value {
    let mut group = group.clone();
    for key in ["name", "centre_x"] {
        if let Some(value) = group.get_mut(key) {
            rename(value, names);
        }
    }
    if let Some(members) = group.get_mut("members").and_then(Value::as_array_mut) {
        members.iter_mut().for_each(|value| rename(value, names));
    }
    group.into()
}

fn rename_shot(shot: &mut Value, names: &BTreeMap<String, String>) {
    let keys = |map: &mut Value| {
        if let Some(map) = map.as_object_mut() {
            *map = std::mem::take(map)
                .into_iter()
                .map(|(key, value)| (names.get(&key).cloned().unwrap_or(key), value))
                .collect();
        }
    };
    if let Some(show) = shot.get_mut("show") {
        keys(show);
    }
    match shot.get_mut("camera") {
        Some(Value::Array(cameras)) => {
            cameras
                .iter_mut()
                .filter_map(|c| c.get_mut("want"))
                .for_each(keys);
        }
        Some(camera) => camera.get_mut("want").into_iter().for_each(keys),
        None => {}
    }
}

/// Stones without a seed of their own take it from the name of their object. The name changes, so
/// the seed is written down.
fn write_seed(entry: &mut Entry, old: &str, folder: Option<&Path>) -> Result<(), Error> {
    let object = Name::new(old)?.object_id().0;
    let build = entry
        .entry("build")
        .or_insert_with(|| json!({"kind": "solid"}));
    let kind = build
        .get("kind")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if let Some(table) = build.get("table") {
        // A table that was made for the scene always has seeds.
        if table.get("made_by").is_some() {
            return Ok(());
        }
        if let Some(file) = table.get("file").and_then(Value::as_str) {
            let has_seeds = folder.is_some_and(|folder| {
                let table = TableFile::read_file(folder.join(file));
                table.is_ok_and(|table| table.columns.u32s("seed").is_some())
            });
            return match has_seeds {
                true => Ok(()),
                false => Err(refused(
                    "split.no_seed",
                    format!(
                        "no column \"seed\" was found in \"{file}\" of \"{old}\": its stones take their seeds from its name, so the picture would change"
                    ),
                    "add the column \"seed\", or let the scene make the table: \"made_by\"",
                )),
            };
        }
    }
    let (table, ids) = match kind {
        "solid" => ("extra", vec![1]),
        "pieces" | "points" => {
            let ids = build.pointer("/table/id/u32").and_then(Value::as_array);
            let ids = ids.into_iter().flatten().filter_map(Value::as_u64);
            ("table", ids.map(|id| id as u32).collect())
        }
        // Their pattern hangs on the number of the object, and there is nowhere to write it.
        _ => {
            return Err(refused(
                "split.no_seed",
                format!(
                    "\"{old}\" is a {kind}: its pattern comes from its name, so the picture would change"
                ),
                "keep the part or the repeat, or build this member of pieces or as a solid",
            ));
        }
    };
    let columns = build
        .as_object_mut()
        .map(|b| b.entry(table).or_insert_with(|| json!({})));
    if let Some(columns) = columns.and_then(Value::as_object_mut) {
        columns.entry("seed").or_insert_with(|| {
            let seeds: Vec<u32> = ids.iter().map(|id| of_element(object, *id)).collect();
            json!({ "u32": seeds })
        });
    }
    Ok(())
}
