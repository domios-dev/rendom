//! What stands between a change and the file: the check, and what else the change has moved.

use super::read::around;
use crate::load::Laid;
use rendom_core::{Error, Strikes};
use rendom_layout::{diff_layouts, object_world_box};
use rendom_scene::WorldBox;
use rendom_store::{CheckFailure, CheckSummary, FieldChange, HookOutcome, MovedEntry, SceneHook};
use serde_json::{Map, Value, json};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// What the look at a change has found, for the answer of the command.
#[derive(Default)]
pub struct Found {
    /// Why the change is refused, with its own kind of failure.
    pub refused: Option<Error>,
    /// Faults that were in the scene before, or that an undo brings back.
    pub known: Vec<Error>,
    /// Warnings that were not there before.
    pub warnings: Vec<Error>,
    /// Things that stand still in the world, but are elsewhere in the picture.
    pub on_screen: Vec<Value>,
    /// Which copies of parts and repeats the change has reached, and by which way.
    pub reached: Vec<Value>,
    /// Objects whose stones have to be made anew.
    pub old: Vec<Vec<String>>,
}

/// The check before each change is written.
pub struct Check<'a> {
    pub path: &'a Path,
    pub strikes: &'a Strikes,
    /// An undo goes back to what was there once. It is never refused, its faults are only told.
    pub lenient: bool,
    pub found: RefCell<Found>,
}

impl<'a> Check<'a> {
    pub fn new(path: &'a Path, strikes: &'a Strikes) -> Self {
        Self {
            path,
            strikes,
            lenient: false,
            found: RefCell::default(),
        }
    }
}

impl SceneHook for Check<'_> {
    fn inspect(&self, before: &Value, after: &Value, changed: &[FieldChange]) -> HookOutcome {
        let mut found = Found::default();
        let is_new = before.as_object().is_none_or(Map::is_empty);
        let old = (!is_new).then(|| Laid::of(before, self.path, self.strikes).ok()).flatten();
        let mut outcome = HookOutcome::default();
        match Laid::of(after, self.path, self.strikes) {
            Err(error) if self.lenient => found.known.push(error),
            Err(error) => found.refused = Some(error),
            Ok(new) => {
                let (was, report) = (old.as_ref().map(Laid::check), new.check());
                let said = |list: &[Error], error: &Error| {
                    list.iter().any(|old| (&old.code, &old.message) == (&error.code, &error.message))
                };
                let was_error = |e: &Error| was.as_ref().is_some_and(|was| said(&was.errors, e));
                let (known, fresh): (Vec<_>, Vec<_>) =
                    report.errors.into_iter().partition(|e| self.lenient || was_error(e));
                found.known = known;
                found.refused = Error::all(fresh);
                found.warnings = report.warnings;
                found.warnings.retain(|e| !was.as_ref().is_some_and(|was| said(&was.warnings, e)));
                found.old = new.old.iter().map(|job| job.objects.clone()).collect();
                if let Some(old) = &old {
                    (outcome.moved, found.on_screen) = moved(old, &new);
                    let names: Vec<String> = outcome.moved.iter().map(|one| one.name.clone()).collect();
                    for one in &mut outcome.moved {
                        if let Some(own) = own_reason(&one.name, after, changed) {
                            one.because = own;
                        } else if one.because.split(' ').any(|word| word == one.name) {
                            // What a part has made stands on its own floor; that says nothing.
                            one.because = neighbour(&one.name, after, &names).unwrap_or_default();
                        }
                    }
                    found.reached = reached(before, after, &new);
                }
            }
        }
        if let Some(error) = &found.refused {
            let all = std::iter::once(error).chain(&error.more);
            let all = all.map(|error| CheckFailure {
                code: error.code.clone(),
                message: error.message.clone(),
                next: error.next.clone(),
            });
            outcome.check = CheckSummary::from_failures(all.collect());
        }
        // The text is not written yet, so a line of it would lead nowhere.
        let lists = [&mut found.known, &mut found.warnings];
        let errors = lists.into_iter().flatten().chain(&mut found.refused);
        errors.for_each(without_place);
        self.found.replace(found);
        outcome
    }
}

fn without_place(error: &mut Error) {
    error.place = None;
    // "remove one of at, inside.back on west_tower"
    let keys = error.next.strip_prefix("remove one of ").and_then(|rest| rest.split_once(" on "));
    if let Some((keys, name)) = keys.filter(|_| error.code == "place.twice") {
        let ways: Vec<String> = keys.split(", ").map(|key| format!("{name}.{key} null")).collect();
        error.next = format!("take one away in the same command, by adding: {}", ways.join(", or: "));
    }
    error.more.iter_mut().for_each(without_place);
}

/// The names in a reason, `right_of main/wall`, as the text of the scene has them.
fn in_words_of_the_text(because: &str, laid: &Laid) -> String {
    let words = because.split(' ').map(|word| match word.split_once('.') {
        Some((name, key)) => format!("{}.{key}", laid.owner(name)),
        None => laid.owner(word).to_owned(),
    });
    words.collect::<Vec<_>>().join(" ")
}

/// What was changed at the thing itself or at its part. The layout sees only what the change has
/// become: another place, another size.
fn own_reason(name: &str, after: &Value, changed: &[FieldChange]) -> Option<String> {
    let below = |start: &str| {
        let own = changed.iter().filter(|change| {
            change.what.strip_prefix(start).is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
        });
        let own: Vec<&str> = own.map(|change| change.what.as_str()).collect();
        (!own.is_empty()).then(|| own.join(", "))
    };
    let part = after["objects"].as_array()?.iter().find(|o| o["name"] == name).and_then(|o| o["part"].as_str());
    below(name).or_else(|| part.and_then(|part| below(&format!("parts.{part}"))))
}

/// The moved thing that this one refers to: `left_of main`.
fn neighbour(name: &str, after: &Value, moved: &[String]) -> Option<String> {
    let object = after["objects"].as_array()?.iter().find(|object| object["name"] == name)?;
    let keys = object.as_object()?.iter().flat_map(|(key, value)| match value {
        Value::Object(inner) => inner.values().map(|value| (key, value)).collect(),
        value => vec![(key, value)],
    });
    let mut to_moved = keys.filter_map(|(key, value)| {
        let target = value.as_str()?;
        let target = target.split('/').next().unwrap_or(target);
        (key != "name" && target != name && moved.iter().any(|one| one == target)).then(|| format!("{key} {target}"))
    });
    to_moved.next()
}

/// Every object of the text that stands elsewhere, has another size or is turned, and in a list of
/// their own those that only the picture shows elsewhere. What a part or a repeat makes counts as
/// one thing, because it is held and changed as one.
fn moved(old: &Laid, new: &Laid) -> (Vec<MovedEntry>, Vec<Value>) {
    let mut world: BTreeMap<String, Map<String, Value>> = BTreeMap::new();
    let mut because: BTreeMap<String, String> = BTreeMap::new();
    let mut screen: Vec<Value> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let shots = &new.solved.scene.shots;
    let mut moments: Vec<_> = shots
        .iter()
        .filter_map(|shot| Some((shot.name.to_string(), Some(shot.from.resolve(&new.strikes).ok()?))))
        .collect();
    if moments.is_empty() {
        moments.push((String::new(), None));
    }
    for (i, (shot, tick)) in moments.iter().enumerate() {
        let Ok(diff) = diff_layouts(&old.solved, &new.solved, &new.strikes, *tick) else {
            continue;
        };
        for one in diff.moved {
            let owner = new.owner(one.name.as_str()).to_owned();
            if !one.world_moved() {
                if !world.contains_key(&owner) && seen.insert(format!("{shot} {owner}")) {
                    screen.push(json!({"name": owner, "shot": shot, "screen_x": one.screen_x, "screen": one.screen}));
                }
                continue;
            }
            // Places in the world do not hang on the shot.
            if i > 0 || world.contains_key(&owner) {
                continue;
            }
            let mut changes = Map::new();
            if owner == one.name.as_str() {
                for (key, value) in [
                    ("place", json!(one.place)),
                    ("size", json!(one.size)),
                    ("yaw", json!(one.yaw)),
                    ("screen_x", json!(one.screen_x)),
                ] {
                    if !value.is_null() {
                        changes.insert(key.into(), value);
                    }
                }
            } else {
                let whole = |laid: &Laid| {
                    let objects = laid.solved.scene.objects.iter();
                    let own = objects.filter(|o| laid.owner(o.name.as_str()) == owner);
                    around(&own.map(object_world_box).collect::<Vec<WorldBox>>()).unwrap_or_default()
                };
                let ((from, small), (to, large)) = (whole(old), whole(new));
                let differ = |a: [f64; 3], b: [f64; 3]| (0..3).any(|i| (a[i] - b[i]).abs() > 5e-4);
                if differ(from, to) {
                    changes.insert("place".into(), json!([from, to]));
                }
                if differ(small, large) {
                    changes.insert("size".into(), json!([small, large]));
                }
            }
            because.insert(owner.clone(), in_words_of_the_text(&one.because, new));
            world.insert(owner, changes);
        }
    }
    screen.retain(|one| !world.contains_key(one["name"].as_str().unwrap_or_default()));
    let entry = |(name, changes): (String, Map<String, Value>)| MovedEntry {
        because: because.remove(&name).unwrap_or_default(),
        name,
        changes,
    };
    (world.into_iter().map(entry).collect(), screen)
}

/// The copies of parts and repeats that a change has reached.
fn reached(before: &Value, after: &Value, new: &Laid) -> Vec<Value> {
    let Ok(changes) = rendom_parts::changes(before, after) else {
        return Vec::new();
    };
    // Every copy by its name: `west`, or `tower/1` to `tower/6`.
    let copies = |object: &String| -> Vec<String> {
        let made = new.unfolded.made.iter();
        let mut numbered: Vec<(u32, &String)> = made
            .filter(|(_, origin)| origin.object == *object && origin.member.is_none())
            .filter_map(|(name, origin)| Some((origin.copy?, name)))
            .collect();
        numbered.sort();
        match numbered.is_empty() {
            true => vec![object.clone()],
            false => numbered.into_iter().map(|(_, name)| name.clone()).collect(),
        }
    };
    let all = |objects: &[String]| objects.iter().flat_map(copies).collect::<Vec<_>>();
    let parts = changes.parts.iter().map(|part| {
        json!({"part": part.part, "copies": all(&part.changed), "stay_as_they_were": all(&part.same)})
    });
    let own = changes.own.iter().map(|own| {
        json!({"object": own.object, "keys": own.keys, "copies": copies(&own.object)})
    });
    parts.chain(own).collect()
}
