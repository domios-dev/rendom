//! What a change has reached, and the refusal to change one member alone.

use crate::unfold::{Unfolded, unfold_value};
use crate::{Entry, entries, name_of, refused, unknown};
use rendom_core::Error;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

/// A part that was changed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartChange {
    /// Its name.
    pub part: String,
    /// The objects that look different because of it.
    pub changed: Vec<String>,
    /// The objects that use it and stay as they were, because they say the changed value
    /// themselves.
    pub same: Vec<String>,
}

/// An object with a part or a repeat that was changed itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnChange {
    /// Its name.
    pub object: String,
    /// The keys that are different: `with.roof`, `size`.
    pub keys: Vec<String>,
    /// The objects it stands for.
    pub members: Vec<String>,
}

/// Which uses of parts a change has reached, and by which way.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Changes {
    /// Changes of parts: each reaches all that use it.
    pub parts: Vec<PartChange>,
    /// Changes at one object: each reaches this one only.
    pub own: Vec<OwnChange>,
}

/// Compares two scenes, usually before and after a change. What has only moved because of others
/// is not listed; `rendom_layout::diff_layouts` tells that.
pub fn changes(before: &Value, after: &Value) -> Result<Changes, Error> {
    let (old, new) = (unfold_value(before)?, unfold_value(after)?);
    let mut found = Changes::default();

    let part = |scene: &Value, name: &str| scene.get("parts").and_then(|p| p.get(name)).cloned();
    let names = |scene: &Value| -> Vec<String> {
        let parts = scene.get("parts").and_then(Value::as_object);
        parts
            .into_iter()
            .flat_map(|parts| parts.keys().cloned())
            .collect()
    };
    for name in names(after) {
        if part(before, &name) == part(after, &name) {
            continue;
        }
        // The scene as it is now, but with this one part as it was. If that cannot be read any
        // more, the uses were changed along with the part, and all of them count.
        let mut mixed = after.clone();
        match part(before, &name) {
            Some(old) => mixed["parts"][&name] = old,
            None => mixed["parts"] = Value::Null,
        }
        let mixed = unfold_value(&mixed).ok();
        let uses = entries(after, "objects")
            .filter(|entry| entry.get("part").and_then(Value::as_str) == Some(name.as_str()));
        let (same, changed) = uses
            .map(|entry| name_of(entry).to_owned())
            .partition(|object| {
                let was = mixed.as_ref().map(|mixed| made_of(mixed, object));
                was == Some(made_of(&new, object))
            });
        found.parts.push(PartChange {
            part: name,
            changed,
            same,
        });
    }

    let earlier: BTreeMap<&str, &Entry> = entries(before, "objects")
        .map(|entry| (name_of(entry), entry))
        .collect();
    for entry in entries(after, "objects") {
        let name = name_of(entry);
        let Some(was) = earlier.get(name) else {
            continue;
        };
        let special = |entry: &Entry| entry.contains_key("part") || entry.contains_key("repeat");
        if *was == entry || !(special(was) || special(entry)) {
            continue;
        }
        let mut members = new.members(name);
        if members.is_empty() {
            members = old.members(name);
        }
        found.own.push(OwnChange {
            object: name.to_owned(),
            keys: different_keys(was, entry),
            members,
        });
    }
    Ok(found)
}

/// The unfolded objects of one use, in order.
fn made_of<'a>(scene: &'a Unfolded, object: &str) -> Vec<&'a Entry> {
    let made = |entry: &&Entry| {
        let origin = scene.made.get(name_of(entry));
        origin.is_some_and(|origin| origin.object == object)
    };
    entries(&scene.scene, "objects").filter(made).collect()
}

fn different_keys(old: &Entry, new: &Entry) -> Vec<String> {
    let keys: BTreeSet<&String> = old.keys().chain(new.keys()).collect();
    let mut found = Vec::new();
    for key in keys
        .into_iter()
        .filter(|key| old.get(*key) != new.get(*key))
    {
        let inner = |entry: &Entry| entry.get(key).and_then(Value::as_object).cloned();
        match (key.as_str(), inner(old), inner(new)) {
            ("with" | "repeat", None, None) => found.push(key.clone()),
            ("with" | "repeat", old, new) => {
                let (old, new) = (old.unwrap_or_default(), new.unwrap_or_default());
                let words = different_keys(&old, &new).into_iter();
                found.extend(words.map(|word| format!("{key}.{word}")));
            }
            _ => found.push(key.clone()),
        }
    }
    found
}

/// Refuses to change or remove one member of a part or a repeat. `path` is what a command wants
/// to change: `tower/3`, `tower/3_wall.look`. Every other path is good.
pub fn guard(scene: &Value, path: &str) -> Result<(), Error> {
    let name = path.split('.').next().unwrap_or_default();
    if !name.contains('/') {
        return Ok(());
    }
    let unfolded = unfold_value(scene)?;
    let Some(origin) = unfolded.made.get(name) else {
        let known = unfolded.made.keys().map(String::as_str);
        return Err(unknown("member", name, known, "rendom scene show"));
    };
    let object = &origin.object;
    let split = match crate::repeats_a_part(scene, object) {
        true => format!(
            "rendom scene split {object}, which makes an object of each copy, and each still uses the part"
        ),
        false => {
            format!("rendom scene split {object}, which makes ordinary objects of all its members")
        }
    };
    let Some(part) = &origin.part else {
        return Err(refused(
            "part.member",
            format!("\"{name}\" is a copy of \"{object}\" and cannot be changed alone"),
            format!(
                "(1) change \"{object}\", and all its copies change; (2) change its \"repeat\"; or (3) {split}"
            ),
        ));
    };
    let users: Vec<&str> = entries(scene, "objects")
        .filter(|entry| entry.get("part").and_then(Value::as_str) == Some(part.as_str()))
        .map(name_of)
        .collect();
    let knobs = &crate::read_parts(scene)?[part].knobs;
    let knobs: Vec<String> = knobs
        .iter()
        .map(|knob| format!("{} ({})", knob.name, knob.allowed()))
        .collect();
    let knobs = match knobs.is_empty() {
        true => format!("part \"{part}\" has none yet"),
        false => knobs.join(", "),
    };
    Err(refused(
        "part.member",
        format!("\"{name}\" is made from part \"{part}\" and cannot be changed alone"),
        format!(
            "(1) change the part \"{part}\", and all its uses change: {}; (2) change a parameter of \"{object}\" alone, rendom scene set {object}.with.<name> <value>: {knobs}; or (3) {split}",
            users.join(", ")
        ),
    ))
}
