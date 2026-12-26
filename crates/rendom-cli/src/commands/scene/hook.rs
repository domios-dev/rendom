//! What stands between a change and the file: the check, and what else the change has moved.

use super::read::around;
use crate::load::{Laid, wishes};
use rendom_core::{Error, Failure, Strikes};
use rendom_layout::{diff_layouts, object_world_box};
use rendom_mesh::{Bytes, Mesh};
use rendom_scene::{Build, WorldBox};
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
    /// Cameras that stand or look elsewhere now, key by key.
    pub cameras: Vec<Value>,
    /// Things of another size that a wish of a shot keeps as high in the picture as before, each
    /// with the command that changes the wish, if the picture has room.
    pub wished: Vec<(String, Option<String>)>,
    /// Which copies of parts and repeats the change has reached, and by which way.
    pub reached: Vec<Value>,
    /// Objects whose stones have to be made anew.
    pub old: Vec<Vec<String>>,
    /// The scene JSON after the change, captured for `--sheet` before/after previews.
    pub after: Option<Value>,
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
                found.warnings.extend(preset_override_warnings(before, after, changed));
                found.warnings.extend(stretched(old.as_ref(), &new, self.path));
                let folder = self.path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
                // Only check camera-baked meshes when the edit touches shots/frame/clock/models/tracks or a mesh/copies object (and never twice).
                let affects_camera_or_mesh = changed.iter().any(|c| {
                    let head = c.what.split('.').next().unwrap_or("");
                    matches!(head, "" | "shots" | "frame" | "clock" | "time" | "models" | "tracks" | "objects" | "repeats" | "parts")
                        || new.solved.scene.objects.iter().any(|o| {
                            o.name.as_str() == head && matches!(o.build, Build::Mesh { .. } | Build::Copies { .. })
                        })
                });
                if affects_camera_or_mesh {
                    found.warnings.extend(crate::commands::form::camera_bake_warnings(
                        &new.solved.scene,
                        self.strikes,
                        folder,
                        self.path,
                    ));
                }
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
                    found.cameras = cameras(old, &new);
                    found.wished = wished(old, &new);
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
        found.after = Some(after.clone());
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
                    // Of a repeat and a group of members the box of the whole, not of the first copy.
                    let whole = |laid: &Laid| tick.and_then(|tick| laid.on_screen(&owner, tick));
                    screen.push(json!({"name": owner, "shot": shot, "screen": [whole(old), whole(new)]}));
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

/// The cameras that a change has moved, written or solved from a wish.
fn cameras(old: &Laid, new: &Laid) -> Vec<Value> {
    let mut moved = Vec::new();
    for shot in &new.solved.scene.shots {
        let Some(was) = old.solved.scene.shots.iter().find(|was| was.name == shot.name) else {
            continue;
        };
        if was.camera.len() != shot.camera.len() {
            moved.push(json!({"shot": shot.name, "keys": [was.camera.len(), shot.camera.len()]}));
            continue;
        }
        for (from, to) in was.camera.iter().zip(&shot.camera) {
            let differ = |a: &[f32], b: &[f32]| a.iter().zip(b).any(|(a, b)| (a - b).abs() > 5e-4);
            let mut one = json!({});
            for (key, a, b) in [
                ("pos", &from.camera.pos[..], &to.camera.pos[..]),
                ("target", &from.camera.target[..], &to.camera.target[..]),
                ("vfov", &[from.camera.vfov][..], &[to.camera.vfov][..]),
                ("shift", &from.camera.shift[..], &to.camera.shift[..]),
            ] {
                if differ(a, b) {
                    one[key] = if key == "vfov" { json!([a[0], b[0]]) } else { json!([a, b]) };
                }
            }
            if one != json!({}) {
                one["shot"] = json!(shot.name);
                one["at"] = json!(to.at);
                moved.push(one);
            }
        }
    }
    moved
}

/// A shot that wishes a thing so high in the picture takes back what a new size would show.
fn wished(old: &Laid, new: &Laid) -> Vec<(String, Option<String>)> {
    let before = wishes(&old.written);
    let height = |laid: &Laid, thing: &str| around(&laid.boxes(thing)).map(|(_, size)| size[2]);
    let mut told = Vec::new();
    for wish in wishes(&new.written) {
        let (thing, shot, asked) = (&wish.thing, &wish.shot, wish.height);
        let kept = before.iter().any(|was| was.path == wish.path && was.height == asked);
        let (Some(was), Some(now)) = (height(old, thing), height(new, thing)) else {
            continue;
        };
        let times = now / was;
        if !kept || (times - 1.0).abs() < 1e-3 {
            continue;
        }
        let kept = format!(
            "{thing} is {times:.3} times as high in metres, but still {asked} points high in the picture: shot {shot} wishes {thing}.height {asked}, and its camera has moved for it"
        );
        let whole = (asked * times * 10.0).round() / 10.0;
        // Only what was solved is proposed: near the edge the picture has no room for all of it.
        let (note, command) = match new.largest_height(&wish, whole) {
            Some(height) if height == whole => (format!("{kept}. To show the new size, change the wish"), Some(height)),
            Some(height) if (height - asked) * (whole - asked) > 0.0 => (
                format!("{kept}. The new size would be {whole} points; without cutting it the picture has room for {height}"),
                Some(height),
            ),
            _ => (
                format!("{kept}. The picture has no room to show the new size with these wishes: take another eye_z, horizon_y or vfov"),
                None,
            ),
        };
        told.push((note, command.map(|height| format!("rendom scene set {} {height}", wish.path))));
    }
    told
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

/// Meshes that this change stretches: they no longer have the proportions of their file. The file is opened only for a
/// mesh that is new or whose own proportions change here, so that no other command waits for it.
fn stretched(old: Option<&Laid>, new: &Laid, path: &Path) -> Vec<Error> {
    let same = |a: [f32; 3], b: [f32; 3]| {
        let by = [0, 1, 2].map(|i| a[i] / b[i]);
        let (low, high) = by.iter().fold((f32::MAX, 0.0), |(low, high), x| (x.min(low), x.max(high)));
        high < 1.01 * low
    };
    let mut warnings = Vec::new();
    for object in &new.solved.scene.objects {
        let Build::Mesh { file, digest, .. } = &object.build else { continue };
        let was = old.and_then(|old| old.solved.scene.objects.iter().find(|was| was.name == object.name));
        if was.is_some_and(|was| {
            matches!(&was.build, Build::Mesh { digest: own, .. } if own == digest) && same(was.size, object.size)
        }) {
            continue;
        }
        // a file that cannot be read is refused elsewhere, with its own reason
        let folder = path.parent().unwrap_or(Path::new("."));
        let Ok(mesh) = Bytes::read(&folder.join(file)).and_then(|bytes| Mesh::of(&bytes)) else { continue };
        let own = mesh.size();
        if own.iter().any(|side| *side <= 0.0) || same(object.size, own) {
            continue;
        }
        let by = [0, 1, 2].map(|i| object.size[i] / own[i]);
        // as high as it is now, for that is what most were given
        let right = own.map(|side| (side * by[2] * 1e4).round() / 1e4);
        warnings.push(Error::new(
            Failure::Refused,
            "mesh.stretched",
            format!(
                "\"{}\" is stretched: {:.2} times the width of its file, {:.2} times the depth, {:.2} times the height",
                object.name, by[0], by[1], by[2]
            ),
            format!("leave it if that is meant; else rendom scene set {}.size {right:?}", object.name),
        ));
    }
    warnings
}

/// When a command assigns a new `preset` on a look that already carries hand-written values, those
/// old values stay in place and silently win over the new preset. Report every kept hand-written
/// key and the exact command that clears them — never delete them silently.
fn preset_override_warnings(
    before: &Value,
    after: &Value,
    changed: &[FieldChange],
) -> Vec<Error> {
    let Some(after_looks) = after.get("looks").and_then(Value::as_object) else {
        return Vec::new();
    };
    let before_looks = before.get("looks").and_then(Value::as_object);
    let mut warnings = Vec::new();
    for (look_name, after_entry) in after_looks {
        let Some(after_map) = after_entry.as_object() else {
            continue;
        };
        let Some(new_preset) = after_map.get("preset").and_then(Value::as_str) else {
            continue;
        };
        let before_entry = before_looks.and_then(|looks| looks.get(look_name));
        let old_preset = before_entry
            .and_then(|entry| entry.get("preset"))
            .and_then(Value::as_str);
        if old_preset == Some(new_preset) {
            continue;
        }
        // If this command wrote the whole look object (or the look did not exist before), then
        // preset and any hand values were written together intentionally — no warning.
        let look_path = format!("looks.{look_name}");
        let values_path = format!("looks.{look_name}.values");
        let whole_look_written = before_entry.is_none()
            || changed
                .iter()
                .any(|c| c.what == look_path || c.what == "looks");
        if whole_look_written {
            continue;
        }
        let Some(preset) = rendom_shading::presets::find(new_preset) else {
            continue;
        };

        let whole_values_written = changed.iter().any(|c| c.what == values_path);
        let before_vals = before_entry
            .and_then(|entry| entry.get("values"))
            .and_then(Value::as_object);
        let before_map = before_entry.and_then(Value::as_object);

        // Which hand-written keys were written in this same edit vs left over from before?
        let val_prefix = format!("looks.{look_name}.values.");
        let direct_prefix = format!("looks.{look_name}.");
        let touched_now = |key: &str| {
            changed.iter().any(|c| {
                c.what == format!("{val_prefix}{key}") || c.what == format!("{direct_prefix}{key}")
            })
        };

        let mut in_values = Vec::new();
        let mut beside_preset = Vec::new();
        let mut all_overriding = Vec::new();
        let mut kept_old_in_values = 0usize;
        let mut total_in_values = 0usize;

        if let Some(vals) = after_map.get("values").and_then(Value::as_object) {
            total_in_values = vals.len();
            if !whole_values_written {
                for key in vals.keys() {
                    let existed_before = before_vals.is_some_and(|m| m.contains_key(key));
                    if existed_before && !touched_now(key) {
                        kept_old_in_values += 1;
                        in_values.push(key.clone());
                        all_overriding.push(key.clone());
                    }
                }
            }
        }
        for key in after_map.keys() {
            if matches!(key.as_str(), "preset" | "kind" | "surface" | "values" | "lights" | "behind") {
                continue;
            }
            let existed_before = before_map.is_some_and(|m| m.contains_key(key));
            if existed_before && !touched_now(key) {
                beside_preset.push(key.clone());
                if !all_overriding.contains(key) {
                    all_overriding.push(key.clone());
                }
            }
        }
        if all_overriding.is_empty() {
            continue;
        }

        // Highlight which of the kept keys directly shadow keys defined by the new preset.
        let preset_keys: BTreeSet<&str> = preset.values.iter().map(|(k, _)| *k).collect();
        let shadowed: Vec<&str> = all_overriding
            .iter()
            .map(String::as_str)
            .filter(|k| preset_keys.contains(k))
            .collect();
        let mut clear_parts = Vec::new();
        if !in_values.is_empty() {
            if kept_old_in_values == total_in_values {
                clear_parts.push(format!("looks.{look_name}.values null"));
            } else {
                for key in &in_values {
                    clear_parts.push(format!("looks.{look_name}.values.{key} null"));
                }
            }
        }
        for key in &beside_preset {
            clear_parts.push(format!("looks.{look_name}.{key} null"));
        }
        let clear_cmd = format!("rendom scene set {}", clear_parts.join(" "));
        let detail = if shadowed.is_empty() {
            format!(
                "looks.{look_name}: preset \"{new_preset}\" is still overridden by hand-written values ({}); they were kept as written",
                all_overriding.join(", ")
            )
        } else {
            format!(
                "looks.{look_name}: preset \"{new_preset}\" is overridden by existing hand-written values ({}; replaces preset's {}); they were kept as written",
                all_overriding.join(", "),
                shadowed.join(", ")
            )
        };
        warnings.push(Error::new(
            rendom_core::Failure::Refused,
            "look.preset_overridden",
            detail,
            format!("to clear them and use the preset alone: {clear_cmd}"),
        ));
    }
    warnings
}
