//! The commands that change a scene. Each one is one revision, made by somebody who has a name.
//!
//! The store does the work. Here a command becomes its operations, and its result an answer: what
//! has changed, what has moved because of it, which copies it has reached, and what to do next.

use super::hook::{Check, Found};
use super::read::short;
use crate::commands::words::{Words, file, of_store, quoted, tidy};
use crate::commands::{read_scene_revision, read_text, usage_error};
use rendom_core::{Digest, Error, Failure};
use rendom_store::{
    CreateOptions, FnHook, HookOutcome, MutateOptions, MutationResult, NoopHook, RenameOptions,
    SceneHook, SceneOp, SceneStore, StoreError, parse_batch_text, validate_scene_names,
};
use serde_json::{Map, Value, json};
use std::cell::RefCell;
use std::io::Read;
use std::path::{Path, PathBuf};

type Answer = Result<(Value, Vec<String>), Error>;

/// So often a change that was made from the present scene is made anew if somebody was quicker.
pub const TRIES: usize = 40;

/// Waits a moment, longer with each attempt and not the same for two programs, so that a slow writer gets its turn too.
pub fn let_others_pass(attempt: usize) {
    let most = 10 * attempt.min(10) as u32;
    let own = std::process::id().wrapping_mul(2_654_435_761).wrapping_add(attempt as u32 * 7_919) % most;
    std::thread::sleep(std::time::Duration::from_millis(u64::from(own) + 1));
}

/// Longer commands are cut in the log and told apart by their digest.
const LONGEST_COMMAND: usize = 160;

/// From here on an error shows only the beginning of long values.
const LONGEST_MESSAGE: usize = 700;
pub const LONGEST_VALUE: usize = 200;

/// A change of this length is still repeated whole beside its repair.
const LONGEST_LINE: usize = 2000;

/// The beginning of a long text.
pub fn cut(text: &str, longest: usize) -> String {
    match text.char_indices().nth(longest) {
        Some((i, _)) => format!("{}...", &text[..i]),
        None => text.to_owned(),
    }
}

/// Flags that say how a change is made, not what it is.
const HOW: [&str; 8] = [
    "--by", "--scene", "--time", "--base-rev", "--expect-rev", "--dry-run", "--again", "--json",
];

/// Flags that say how the sheet beside a change is drawn. Without a sheet `--at` is a time of the clock, and two times
/// are two changes.
const OF_SHEET: [&str; 5] = ["--sheet", "--at", "--quality", "--samples", "--out"];

/// The command as the log keeps it: `move tower 0 1.5 0`.
pub fn logged(verb: &str, words: &Words) -> String {
    shortened(line_of(verb, words))
}

/// The command as a line for `scene apply`.
fn line_of(verb: &str, words: &Words) -> String {
    let mut text = verb.to_owned();
    // A file of commands is no shell: JSON stands there as it is.
    let bare = |word: &str| match word.starts_with(['[', '{']) || !word.contains([' ', '#']) {
        true => word.to_owned(),
        false => quoted(word),
    };
    for word in &words.plain {
        text += &format!(" {}", bare(word));
    }
    for (flag, value) in words
        .given()
        .filter(|(flag, _)| !HOW.contains(flag) && !(words.has("--sheet") && OF_SHEET.contains(flag))) {
        text += &format!(" {flag}");
        if !value.is_empty() {
            text += &format!(" {}", bare(value));
        }
    }
    text
}

/// Verbs accepted directly by `rendom scene apply`.
const APPLY_VERBS: &[&str] = &[
    "set", "add", "rm", "copy", "move", "swap", "rename", "lock", "unlock", "hold", "release",
    "scale", "repeat", "split",
];

/// Rewrites a `mesh add` command directly with a `place.floating` repair (adjusting `at=[x,y,z]`
/// or `lift=0`) instead of wrapping it in `scene apply`, which does not accept `mesh add`.
fn repair_mesh_add(words: &Words, repair_line: &str) -> Option<String> {
    let mut plain = words.plain.clone();
    if let Some(rest) = repair_line.strip_prefix("move ") {
        let parts: Vec<&str> = rest.split_whitespace().collect();
        if parts.len() == 4
            && let Ok(dz) = parts[3].parse::<f64>()
        {
            let mut updated = false;
            for word in &mut plain {
                if let Some(val) = word.strip_prefix("at=")
                    && let Ok(mut coords) = serde_json::from_str::<Vec<f64>>(val)
                    && coords.len() == 3
                {
                    coords[2] = ((coords[2] + dz) * 1e4).round() / 1e4;
                    let fmt = |v: f64| {
                        let s = format!("{v}");
                        if s == "-0" { "0".to_owned() } else { s }
                    };
                    *word = format!("at=[{},{},{}]", fmt(coords[0]), fmt(coords[1]), fmt(coords[2]));
                    updated = true;
                    break;
                }
            }
            if !updated {
                return None;
            }
        } else {
            return None;
        }
    } else if repair_line.starts_with("set ") && repair_line.ends_with(".lift 0") {
        let mut updated = false;
        for word in &mut plain {
            if word.starts_with("lift=") {
                *word = "lift=0".to_owned();
                updated = true;
            }
        }
        if !updated {
            plain.push("lift=0".to_owned());
        }
    } else {
        return None;
    }
    let bare = |word: &str| match word.starts_with(['[', '{']) || !word.contains([' ', '#']) {
        true => word.to_owned(),
        false => quoted(word),
    };
    let args: Vec<String> = plain.iter().map(|w| bare(w)).collect();
    Some(format!(
        "rendom scene mesh add {} --dry-run (or add hangs=<reason>)",
        args.join(" ")
    ))
}

/// Marks a failed batch error as having written nothing.
fn note_nothing_applied(mut error: Error) -> Error {
    if !error.message.contains("nothing was applied") && !error.next.contains("nothing was applied") {
        error.message = format!("{}; nothing was applied", error.message);
    }
    error
}

/// The check has refused a change, and its error names a command that repairs it. That one alone
/// would meet the scene as it was: the two belong in one step.
fn with_repair(mut error: Error, verb: &str, words: &Words) -> Error {
    let line = line_of(verb, words);
    // Within a line of `apply` nothing needs quotes against the shell.
    let repair = |next: &str| {
        Some(next.strip_prefix("rendom scene ")?.split_once(" --dry-run")?.0.replace('\'', ""))
    };
    // The first error leads. Without a command of its own it says what to decide.
    let Some(first_repair) = repair(&error.next) else {
        return error;
    };
    if !APPLY_VERBS.contains(&verb) {
        if verb == "mesh add"
            && error.code == "place.floating"
            && let Some(direct) = repair_mesh_add(words, &first_repair)
        {
            error.next = direct;
        }
        return error;
    }
    let all = std::iter::once(&error).chain(&error.more);
    let mut lines: Vec<String> = all.filter_map(|error| repair(&error.next)).collect();
    let suffix = if error.code == "place.floating" {
        " (or add hangs=<reason>)"
    } else {
        ""
    };
    if line.len() > LONGEST_LINE || line.contains('\'') {
        error.next = format!(
            "make the change and its repair in one step, as lines of a file for rendom scene apply: your change, then: {}{suffix}",
            lines.join("; ")
        );
        return error;
    }
    lines.insert(0, line);
    let lines: Vec<String> = lines.iter().map(|line| quoted(line)).collect();
    error.next = format!(
        "rendom scene apply {} --dry-run makes the change and its repair in one step{suffix}",
        lines.join(" ")
    );
    error
}

fn shortened(text: String) -> String {
    if text.chars().count() <= LONGEST_COMMAND {
        return text;
    }
    let digest = Digest::of(text.as_bytes()).to_string();
    let start: String = text.chars().take(LONGEST_COMMAND).collect();
    format!("{start}... #{}", &digest[..12])
}

/// The revision that this very command has made, if it is the last one. Said twice, a command
/// does nothing more.
pub fn made_already(
    store: &SceneStore,
    by: &str,
    is_it: impl Fn(&rendom_store::LogEntry) -> bool,
) -> Result<Option<u64>, Error> {
    if !store.path().exists() || !store.history_dir().is_dir() {
        return Ok(None);
    }
    // What is wrong with the file is said when it is changed.
    let Ok(rev) = store.rev() else {
        return Ok(None);
    };
    if rev == 0 {
        return Ok(None);
    }
    let last = store.changes_since(rev - 1).map_err(of_store)?.revisions.pop();
    Ok(last.filter(|last| last.by == by && is_it(last)).map(|last| last.rev))
}

/// The answer to a command that was given twice.
pub fn told_already(command: &str, words: &Words, rev: u64, a_step: bool) -> Answer {
    let data = json!({
        "noop": true,
        "dry_run": words.has("--dry-run"),
        "rev": rev,
        "changed": [],
        "moved": [],
        "already_made_in": rev,
        "note": format!("nothing was changed now: you gave this very command before, and it made revision {rev}"),
    });
    let next = match a_step {
        true => format!("{} --again", words.again(command, "--again")),
        false => "rendom scene show".to_owned(),
    };
    Ok((data, vec![next]))
}

/// An error of the store, with the command that helps in this place.
pub fn refused(error: StoreError, store: &SceneStore, words: &Words, found: Option<Found>) -> Error {
    if let Some(own) = found.and_then(|found| found.refused).filter(|own| own.code == error.code) {
        return own;
    }
    let details = error.details.clone();
    let mut error = of_store(error);
    let list = |key: &str| details.as_ref().and_then(|d| d[key].as_array().cloned()).unwrap_or_default();
    if error.code == "scene.in_use" {
        // The users as the store writes them: `west (left_of)`.
        let users = list("used_by");
        let users = users.iter().filter_map(Value::as_str).filter_map(|user| user.split_once(" ("));
        let mut names: Vec<&str> = Vec::new();
        let mut keys = Vec::new();
        for (name, key) in users {
            keys.push(format!("{name}.{}", key.trim_end_matches(')')));
            if !names.contains(&name) {
                names.push(name);
            }
        }
        let gone = details.as_ref().and_then(|d| d["name"].as_str()).unwrap_or_default();
        error.next = format!("give {} another value first: rendom scene show {}", keys.join(", "), names.first().copied().unwrap_or(gone));
        // A group is more than its members; it is not thrown away with one of them.
        if !keys.iter().any(|key| key.ends_with(".members")) {
            error.next += &format!("; or remove all together: rendom scene rm {} {gone} --dry-run", names.join(" "));
        }
    }
    if error.code == "scene.conflict" {
        // Whole lists on both sides would hide what matters.
        if error.message.len() > LONGEST_MESSAGE {
            let cut = |value: &Value| cut(&value.to_string(), LONGEST_VALUE);
            let both = list("conflicts").iter().map(|c| {
                format!(
                    "{}: {} wrote {} in revision {}, you want {}",
                    c["field"].as_str().unwrap_or_default(),
                    c["their_name"].as_str().unwrap_or_default(),
                    cut(&c["their_value"]),
                    c["their_rev"],
                    cut(&c["your_value"]),
                )
            }).collect::<Vec<_>>();
            if !both.is_empty() {
                error.message = format!("changed by somebody else since your base: {}", both.join("; "));
            }
        }
        let now = store.rev().unwrap_or_default();
        let since = words.get("--base-rev").unwrap_or("0");
        error.next = format!(
            "rendom scene log --since {since} shows who changed what; decide between the two, then repeat with --base-rev {now}"
        );
    }
    error
}

/// What a change has done, for all commands in the same form.
pub fn told(
    command: &str,
    words: &Words,
    result: MutationResult,
    found: Found,
    more: Map<String, Value>,
) -> Answer {
    let changed: Vec<Value> = result
        .changed
        .iter()
        .map(|change| {
            let mut one = json!({"what": change.what, "op": change.op});
            for (key, value) in [("from", &change.from), ("to", &change.to)] {
                if let Some(value) = value {
                    one[key] = short(value);
                }
            }
            one
        })
        .collect();
    let mut data = json!({
        "dry_run": result.dry_run,
        "noop": result.noop,
        "by": words.get("--by"),
        "rev": result.rev,
        "previous_rev": result.previous_rev,
        "changed": changed,
        "moved": tidy(json!(result.moved)),
        "check": {"failed": 0},
    });
    if result.noop {
        data["note"] = json!("it is so already; nothing was written");
    }
    for (key, list) in [("on_screen", found.on_screen), ("cameras_moved", found.cameras), ("reached", found.reached)] {
        if !list.is_empty() {
            data[key] = tidy(list.into());
        }
    }
    if !found.wished.is_empty() {
        let notes = found.wished.iter().map(|(note, set)| match set {
            Some(set) => format!("{note}: {}", words.completed(set)),
            None => note.clone(),
        });
        data["wishes_kept"] = notes.collect();
    }
    if !found.warnings.is_empty() {
        data["check"]["warnings"] = json!(found.warnings);
    }
    if !found.known.is_empty() {
        data["check"]["known_before"] = json!(found.known);
    }
    if let Some(kept) = &result.broken_kept {
        data["broken_text_kept_in"] = file(kept);
    }
    data.as_object_mut().expect("an object").extend(more);

    let mut next = Vec::new();
    if result.dry_run && !result.noop {
        next.push(words.again(command, "--dry-run"));
    }
    if !found.old.is_empty() {
        let names = found.old.concat().join(", ");
        data["tables_old"] = json!(found.old);
        data["tables_old_note"] = json!(format!(
            "the stones of {names} are out of date: they were made for other values, and no picture can be drawn before they are made anew"
        ));
        next.push("rendom table make".to_owned());
    }
    if !result.dry_run {
        for warning in &found.warnings {
            if warning.code == "look.preset_overridden"
                && let Some(cmd) = warning.next.split(": ").nth(1)
            {
                next.push(cmd.to_owned());
            }
        }
        next.push("rendom probe".to_owned());
        next.extend(found.wished.iter().filter_map(|(_, set)| Some(format!("{} --dry-run", set.as_ref()?))));
        if !result.noop {
            next.push("rendom scene undo".to_owned());
        }
    }
    Ok((data, next))
}

/// Operations made from the present scene, and what the answer says besides.
#[derive(Default)]
pub struct Made {
    pub(super) ops: Vec<SceneOp>,
    /// They hold a piece of the present scene, so they are good for this revision only.
    pub(super) of_present: bool,
    pub(super) more: Map<String, Value>,
}

impl Made {
    fn plain(ops: Vec<SceneOp>) -> Self {
        Self { ops, ..Self::default() }
    }
}

/// Does one change: finds its operations, lets the store check and write them, and tells.
pub(super) fn perform(
    verb: &str,
    words: &Words,
    a_step: bool,
    build: impl Fn(&Value) -> Result<Made, Error>,
) -> Answer {
    let path = words.scene();
    let store = words.store(path.clone())?;
    let options = words.options()?;
    let strikes = words.strikes()?;
    let command = format!("scene {verb}");
    let op = logged(verb, words);
    if !words.has("--again")
        && let Some(rev) = made_already(&store, words.by()?, |last| last.op == op)?
    {
        return told_already(&command, words, rev, a_step);
    }
    for attempt in 1.. {
        let (rev, scene) = store.load().map_err(of_store)?;
        let made = build(&scene)?;
        let own = MutateOptions {
            expect_rev: options.expect_rev.or(made.of_present.then_some(rev)),
            ..options.clone()
        };
        let check = Check::new(&path, &strikes);
        match store.apply_observed(&made.ops, &op, &own, &check, None) {
            Ok(result) => {
                return told(&command, words, result, check.found.into_inner(), made.more);
            }
            Err(error) => {
                let quicker = error.code == "scene.rev_conflict" && options.expect_rev.is_none();
                if quicker && attempt < TRIES {
                    let_others_pass(attempt);
                    continue;
                }
                let found = check.found.into_inner();
                let by_check = found.refused.is_some();
                let error = refused(error, &store, words, Some(found));
                return Err(if by_check { with_repair(error, verb, words) } else { error });
            }
        }
    }
    unreachable!("the loop ends with an answer")
}

fn unknown_key(path: &str, known: Vec<String>) -> Error {
    Error::new(
        Failure::NotFound,
        "scene.unknown_key",
        format!("\"{path}\" leads to nothing"),
        format!("known here: {}", known.join(", ")),
    )
}

/// The keys of a path. The name of a track has dots of its own, `tracks.pane1.glow`: it ends with the path, or before
/// the number of a key.
fn keys_of(path: &str) -> Vec<String> {
    let keys: Vec<&str> = path.split('.').collect();
    match keys[..] {
        ["tracks", ref rest @ ..] if rest.len() > 1 => {
            let end = rest.iter().position(|key| key.parse::<usize>().is_ok()).unwrap_or(rest.len());
            let name = rest[..end].join(".");
            let more = rest[end..].iter().map(|key| (*key).to_owned());
            ["tracks".to_owned(), name].into_iter().chain(more).collect()
        }
        _ => keys.into_iter().map(str::to_owned).collect(),
    }
}

/// The place that a path speaks of: the keys before its last one are followed, through lists by
/// name or number. Says whether it went through a list.
fn walk<'a>(scene: &'a mut Value, path: &str) -> Result<(&'a mut Value, String, bool), Error> {
    let keys = keys_of(path);
    let mut keys: Vec<&str> = keys.iter().map(String::as_str).collect();
    let last = keys.pop().unwrap_or_default().to_owned();
    let mut lists = false;
    let first = keys.first().copied().unwrap_or(&last);
    let named = ["objects", "groups", "shots"].into_iter().find_map(|list| {
        let entries = scene.get(list)?.as_array()?;
        Some((list, entries.iter().position(|entry| entry["name"] == first)?))
    });
    let mut at = match named {
        Some((list, i)) if !keys.is_empty() => {
            keys.remove(0);
            &mut scene[list][i]
        }
        _ => scene,
    };
    for key in keys {
        at = match at {
            Value::Array(list) => {
                lists = true;
                let i = position(list, key, path)?;
                &mut list[i]
            }
            Value::Object(map) => map.entry(key).or_insert_with(|| json!({})),
            _ => return Err(unknown_key(path, vec![format!("nothing below {key}")])),
        };
    }
    lists |= at.is_array();
    Ok((at, last, lists))
}

fn position(list: &[Value], key: &str, path: &str) -> Result<usize, Error> {
    // `tower.size.z`, `s1.camera.0.pos.y`
    let axes: &[&str] = match list.len() == 3 && !list.iter().any(Value::is_object) {
        true => &["x", "y", "z"],
        false => &[],
    };
    if let Some(i) = axes.iter().position(|axis| *axis == key) {
        return Ok(i);
    }
    let number = key.parse::<usize>().ok().filter(|i| *i < list.len());
    let found = number.or_else(|| list.iter().position(|one| one["name"] == key));
    found.ok_or_else(|| {
        let names = list.iter().enumerate();
        let names = names.map(|(i, one)| one["name"].as_str().map_or(i.to_string(), str::to_owned));
        match axes {
            [] => unknown_key(path, names.collect()),
            axes => unknown_key(path, axes.iter().map(|&axis| axis.into()).collect()),
        }
    })
}

/// Sets the value at a path, or takes the key away if there is none.
fn put(scene: &mut Value, path: &str, value: Option<Value>) -> Result<(), Error> {
    let (at, key, _) = walk(scene, path)?;
    match (at, value) {
        (Value::Object(map), Some(value)) => drop(map.insert(key, value)),
        (Value::Object(map), None) => drop(map.remove(&key)),
        (Value::Array(list), value) => {
            let i = position(list, &key, path)?;
            match value {
                Some(value) => list[i] = value,
                None => drop(list.remove(i)),
            }
        }
        _ => return Err(unknown_key(path, Vec::new())),
    }
    Ok(())
}

/// The sections in which two scenes differ, each written as a whole. The store compares and joins
/// them field by field.
pub(super) fn sections(before: &Value, after: &Value) -> Vec<SceneOp> {
    // A section that was taken away is an empty one: the store writes, it does not remove.
    let gone = before.as_object().into_iter().flatten().filter(|(key, _)| after.get(key).is_none());
    let gone = gone.map(|(key, value)| SceneOp::Set {
        path: key.clone(),
        value: match value {
            Value::Array(_) => json!([]),
            Value::Object(_) => json!({}),
            _ => Value::Null,
        },
    });
    let sections = after.as_object().into_iter().flatten();
    let different = sections.filter(|(key, value)| before.get(key) != Some(value));
    let ops = different.map(|(key, value)| SceneOp::Set { path: key.clone(), value: value.clone() });
    ops.chain(gone).collect()
}

/// Refuses to take away what is no section of the scene, or what it cannot be without.
fn may_go(scene: &Value, name: &str) -> Result<(), Error> {
    let listed = ["objects", "groups", "shots"].into_iter().any(|list| {
        scene[list].as_array().into_iter().flatten().any(|entry| entry["name"] == name)
    });
    if listed {
        return Err(Error::new(
            Failure::Refused,
            "scene.invalid_value",
            format!("{name} is a thing, not a key; set does not remove it"),
            format!("rendom scene rm {name} --dry-run"),
        ));
    }
    match scene.get(name) {
        Some(Value::Array(_) | Value::Object(_)) => Ok(()),
        _ if name == "speed" => Ok(()),
        Some(_) => Err(Error::new(
            Failure::Refused,
            "scene.invalid_value",
            format!("a scene is not without \"{name}\""),
            format!("give it another value: rendom scene set {name} VALUE"),
        )),
        None if ["groups", "looks", "tracks", "parts", "tables", "film", "clock"].contains(&name) => Ok(()),
        None => {
            let known = rendom_store::known_names(scene);
            let near = rendom_layout::nearest_names(name, known.iter().map(String::as_str), 3).join(", ");
            Err(Error::new(Failure::NotFound, "scene.unknown_name", format!("no \"{name}\"; nearest: {near}"), "rendom scene show"))
        }
    }
}

/// The names an operation speaks of.
fn targets(op: &SceneOp) -> Vec<&str> {
    match op {
        SceneOp::Set { path: name, .. }
        | SceneOp::Rm { name }
        | SceneOp::Copy { source: name, .. }
        | SceneOp::Move { name, .. }
        | SceneOp::Scale { name, .. }
        | SceneOp::Rename { old_name: name, .. }
        | SceneOp::Lock { target: name, .. }
        | SceneOp::Hold { target: name, .. }
        | SceneOp::Unlock { target: name } => vec![name],
        SceneOp::Swap { a, b } => vec![a, b],
        SceneOp::Add { .. } => Vec::new(),
    }
}

/// Can the store do it by itself, without a look at the present scene?
fn is_simple(scene: &Value, op: &SceneOp) -> bool {
    let through_a_list = |path: &str| {
        let mut keys = path.split('.');
        let first = keys.next().unwrap_or_default();
        let mut at = ["objects", "groups", "shots"]
            .iter()
            .filter_map(|list| scene[*list].as_array())
            .flatten()
            .find(|entry| entry["name"] == first)
            .unwrap_or(&scene[first]);
        path.starts_with("parts.")
            || path.starts_with("tracks.")
            || keys.any(|key| {
                let list = at.is_array();
                at = &at[key];
                list
            })
    };
    targets(op).iter().all(|name| !name.contains('/'))
        && !matches!(op, SceneOp::Set { path, value } if value.is_null() || through_a_list(path))
}

/// Operations that the store has no word for become new sections of the scene. One member of a
/// part or a repeat is not changed alone.
fn refine(scene: &Value, ops: Vec<SceneOp>) -> Result<Made, Error> {
    let mut expanded_ops = Vec::with_capacity(ops.len());
    for op in ops {
        if let SceneOp::Set { path, value } = op {
            for target_path in crate::commands::knobs::expand_set_path(scene, &path)? {
                expanded_ops.push(SceneOp::Set {
                    path: target_path,
                    value: value.clone(),
                });
            }
        } else {
            expanded_ops.push(op);
        }
    }
    let ops = expanded_ops;
    for op in &ops {
        for name in targets(op) {
            rendom_parts::guard(scene, name)?;
        }
    }
    if ops.iter().all(|op| is_simple(scene, op)) {
        return Ok(Made::plain(ops));
    }
    let mut after = scene.clone();
    for op in &ops {
        // Only `set` leads here.
        if let SceneOp::Set { path, value } = op {
            if value.is_null() && !path.contains('.') {
                may_go(&after, path)?;
            }
            put(&mut after, path, (!value.is_null()).then(|| value.clone()))?;
        }
    }
    Ok(Made { ops: sections(scene, &after), of_present: true, more: Map::new() })
}

/// A value as a command line gives it: JSON, or else a word.
pub(super) fn value_of(path: &str, text: &str) -> Result<Value, Error> {
    match serde_json::from_str(text) {
        Ok(value) => Ok(value),
        Err(error) if text.trim_start().starts_with(['{', '[']) => Err(broken_json(path, text, &error)),
        Err(_) => Ok(Value::from(text)),
    }
}

/// Shells take quotes away or cut a value at its spaces, each in its own way. A file has no shell.
fn broken_json(path: &str, text: &str, error: &serde_json::Error) -> Error {
    Error::new(
        Failure::Usage,
        "cli.broken_json",
        format!("the value of {path} is no complete JSON, the shell may have changed or cut it ({error}): {}", cut(text, 80)),
        "write the command as a line into a file, where nothing is quoted: set NAME.KEY {\"a\": 1}; then: rendom scene apply FILE; or send the lines: rendom scene apply -",
    )
}

pub fn set(words: &Words) -> Answer {
    let mut ops = Vec::new();
    let mut plain = words.plain.iter();
    while let Some(path) = plain.next() {
        let (path, value) = match path.split_once('=') {
            Some((path, value)) => (path, value),
            None => {
                let value = plain.next();
                let value = value.ok_or_else(|| {
                    let error = words.wrong(format!("{path} has no value"));
                    // `set lamp.size_reason old lamp here`: the shell has cut the value at its spaces.
                    match &words.plain[..] {
                        [first, rest @ ..] if rest.len() > 1 && rest.iter().all(|word| !word.contains(['.', '='])) => {
                            let next = format!("rendom scene set {first} {}; a value with spaces stands in quotes", quoted(&rest.join(" ")));
                            Error { next, ..error }
                        }
                        _ => error,
                    }
                })?;
                (path.as_str(), value.as_str())
            }
        };
        ops.push(SceneOp::Set {
            path: path.to_owned(),
            value: value_of(path, value).map_err(|err| {
                if !ops.is_empty() || words.plain.len() > 2 {
                    note_nothing_applied(err)
                } else {
                    err
                }
            })?,
        });
    }
    if ops.is_empty() {
        return Err(words.wrong("give what to set, and its value"));
    }
    let is_batch = ops.len() > 1;
    let res = perform("set", words, false, |scene| refine(scene, ops.clone()));
    if is_batch { res.map_err(note_nothing_applied) } else { res }
}

/// In which list a new thing belongs.
fn list_of(item: &Value) -> &'static str {
    let has = |key: &str| item.get(key).is_some();
    if has("members") {
        "groups"
    } else if has("from") && has("to") {
        "shots"
    } else {
        "objects"
    }
}

fn to_add(text: &str) -> Result<Vec<SceneOp>, serde_json::Error> {
    let item: Value = serde_json::from_str(text)?;
    let items = match item {
        Value::Array(items) => items,
        item => vec![item],
    };
    let op = |item: Value| SceneOp::Add { collection: list_of(&item).to_owned(), item };
    Ok(items.into_iter().map(op).collect())
}

/// `keep class=tower size=[12,12,40] on=ground`, without the quotes of JSON.
fn to_add_in_words(words: &[String]) -> Result<Vec<SceneOp>, Error> {
    let form = "rendom scene add lamp class=free size=[1,1,2] on=ground";
    // `size_reason=falling snow volume`: the shell has cut the value at its spaces.
    let whole = || {
        let mut joined: Vec<String> = Vec::new();
        for word in words {
            match joined.last_mut() {
                Some(last) if !word.contains('=') && last.contains('=') => *last += &format!(" {word}"),
                _ => joined.push(word.clone()),
            }
        }
        let joined: Vec<String> = joined.iter().map(|word| quoted(word)).collect();
        format!("rendom scene add {}; a value with spaces stands in quotes, here and in the lines of apply", joined.join(" "))
    };
    let [name, pairs @ ..] = words else {
        return Err(usage_error("give a name and its keys", form));
    };
    if name.contains('=') || pairs.is_empty() {
        return Err(usage_error("give first the name, then its keys", form));
    }
    let mut item = json!({"name": name});
    for pair in pairs {
        let pair = pair.split_once('=').ok_or_else(|| usage_error(format!("\"{pair}\" is not KEY=VALUE"), &whole()))?;
        put(&mut item, pair.0, Some(value_of(pair.0, pair.1)?))?;
    }
    if item.get("class").and_then(Value::as_str) == Some("air") {
        return air_volume_add_ops(name, item);
    }
    Ok(vec![SceneOp::Add { collection: list_of(&item).to_owned(), item }])
}

/// Expands `rendom scene add NAME class=air [preset=...] [shape=...] [dense=...] ...` into an
/// air volume object plus its matching `air.volume` / `air.cloud` / `air.smoke` look.
fn air_volume_add_ops(name: &str, mut item: Value) -> Result<Vec<SceneOp>, Error> {
    let obj = item.as_object_mut().expect("object");
    let preset_name = obj.remove("preset").and_then(|v| v.as_str().map(str::to_owned));
    let look_kind = obj.remove("kind").and_then(|v| v.as_str().map(str::to_owned));

    let mut build = obj
        .remove("build")
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default();
    build.entry("kind".to_owned()).or_insert_with(|| json!("volume"));
    for key in ["shape", "path", "radius", "outline", "mould", "map", "grid", "seed"] {
        if let Some(val) = obj.remove(key) {
            build.insert(key.to_owned(), val);
        }
    }
    obj.insert("build".to_owned(), Value::Object(build));

    // Inline volume look knobs passed right on `scene add` (e.g. `dense=0.12 embers=5`).
    let vol_knobs: Vec<String> = rendom_look::knobs("air.volume")
        .into_iter()
        .map(|k| k.name.into_owned())
        .collect();
    let mut inline_values = Map::new();
    for knob in &vol_knobs {
        if let Some(val) = obj.remove(knob.as_str()) {
            let arr = match val {
                Value::Array(a) => Value::Array(a),
                other => Value::Array(vec![other]),
            };
            inline_values.insert(knob.clone(), arr);
        }
    }

    let mut ops = Vec::new();
    let explicit_look = obj.get("look").and_then(Value::as_str).map(str::to_owned);
    if preset_name.is_some() || look_kind.is_some() || !inline_values.is_empty() || explicit_look.is_none() {
        let look_name = explicit_look.unwrap_or_else(|| name.to_owned());
        let mut look_map = Map::new();
        if let Some(preset) = &preset_name {
            let found = rendom_shading::presets::find(preset).ok_or_else(|| {
                Error::new(
                    Failure::NotFound,
                    "preset.unknown",
                    format!("unknown air preset \"{preset}\""),
                    "try: hall_mist, thick_fog, valley_fog, cumulus, stratus, storm_front, sea_of_clouds, stylised_cloud, chimney_smoke, ember_smoke, steam, falling_dust",
                )
            })?;
            look_map.insert("kind".to_owned(), json!(found.kind));
            let mut vals = Map::new();
            for (k, v) in found.values {
                let arr = match v {
                    rendom_shading::presets::PresetValue::Number(n) => json!([n]),
                    rendom_shading::presets::PresetValue::Three(t) => json!(t),
                };
                vals.insert((*k).to_owned(), arr);
            }
            for (k, v) in inline_values {
                vals.insert(k, v);
            }
            if !vals.is_empty() {
                look_map.insert("values".to_owned(), Value::Object(vals));
            }
        } else {
            let kind = look_kind.unwrap_or_else(|| "air.volume".to_owned());
            look_map.insert("kind".to_owned(), json!(kind));
            if !inline_values.is_empty() {
                look_map.insert("values".to_owned(), Value::Object(inline_values));
            }
        }
        obj.insert("look".to_owned(), json!(look_name));
        ops.push(SceneOp::Set {
            path: format!("looks.{look_name}"),
            value: Value::Object(look_map),
        });
    }
    ops.push(SceneOp::Add {
        collection: "objects".to_owned(),
        item,
    });
    Ok(ops)
}

/// The keys of a new or changed thing out of `KEY=VALUE` words, its name among them.
pub fn keys_and_values(name: &str, pairs: &[String]) -> Result<Map<String, Value>, Error> {
    if pairs.is_empty() {
        return Ok(Map::from_iter([("name".to_owned(), json!(name))]));
    }
    let words: Vec<String> = std::iter::once(name.to_owned()).chain(pairs.iter().cloned()).collect();
    match to_add_in_words(&words)?.pop() {
        Some(SceneOp::Add { item: Value::Object(item), .. }) => Ok(item),
        _ => unreachable!("words give one thing"),
    }
}

/// Writes operations through the check of the scene. Gives the revision.
pub fn checked(
    store: &SceneStore,
    path: &Path,
    strikes: &rendom_core::Strikes,
    ops: &[SceneOp],
    op: &str,
    options: &MutateOptions,
) -> Result<u64, Error> {
    checked_or_idle(store, path, strikes, ops, op, options).map(|(rev, _)| rev)
}

/// As `checked`, and whether the scene was like that already, so nothing was written.
pub fn checked_or_idle(
    store: &SceneStore,
    path: &Path,
    strikes: &rendom_core::Strikes,
    ops: &[SceneOp],
    op: &str,
    options: &MutateOptions,
) -> Result<(u64, bool), Error> {
    let check = Check { lenient: false, ..Check::new(path, strikes) };
    let done = store.apply_observed(ops, &shortened(op.to_owned()), options, &check, None);
    let found = check.found.into_inner();
    done.map(|done| (done.rev, done.noop)).map_err(|error| match found.refused {
        Some(own) if own.code == error.code => own,
        _ => of_store(error),
    })
}

pub fn add(words: &Words) -> Answer {
    let is_json = |text: &String| text.trim_start().starts_with(['{', '[']);
    let mut ops = Vec::new();
    match words.plain.first() {
        Some(first) if !is_json(first) => {
            ops = to_add_in_words(&words.plain)?;
        }
        _ => {
            for text in &words.plain {
                ops.extend(to_add(text).map_err(|error| broken_json("the new thing", text, &error))?);
            }
        }
    }
    if ops.is_empty() {
        return Err(words.wrong("give the new thing: its name and its keys, or JSON"));
    }
    perform("add", words, false, |_| Ok(Made::plain(ops.clone())))
}

pub fn rm(words: &Words) -> Answer {
    if words.plain.is_empty() {
        return Err(words.wrong("name what to remove"));
    }
    let ops = words.plain.iter().map(|name| SceneOp::Rm { name: name.clone() });
    let ops: Vec<SceneOp> = ops.collect();
    perform("rm", words, false, |scene| refine(scene, ops.clone()))
}

pub fn copy(words: &Words) -> Answer {
    let [source, new_name, places @ ..] = &words.plain[..] else {
        return Err(words.wrong("give the name and the new name"));
    };
    let overrides = places.iter().map(|place| {
        let (key, value) = place
            .split_once('=')
            .ok_or_else(|| words.wrong(format!("\"{place}\" is not KEY=VALUE")))?;
        Ok((key.to_owned(), value_of(key, value)?))
    });
    let op = SceneOp::Copy {
        source: source.clone(),
        new_name: new_name.clone(),
        overrides: overrides.collect::<Result<_, Error>>()?,
    };
    perform("copy", words, false, |scene| refine(scene, vec![op.clone()]))
}

pub fn shift(words: &Words) -> Answer {
    let form = "the metres stand after the name: rendom scene move tower 0 1.5 0 --by anna";
    let [name, x, y, z] = words.exactly("NAME X Y Z").map_err(|error| Error { next: form.into(), ..error })?;
    let mut by = [0.0; 3];
    for (metres, text) in by.iter_mut().zip([x, y, z]) {
        *metres = text.parse().map_err(|_| usage_error(format!("{text} is no number of metres"), form))?;
    }
    let op = SceneOp::Move { name: name.to_owned(), by };
    perform("move", words, true, |scene| refine(scene, vec![op.clone()]))
}

pub fn swap(words: &Words) -> Answer {
    let [a, b] = words.exactly("two names")?;
    let op = SceneOp::Swap { a: a.to_owned(), b: b.to_owned() };
    perform("swap", words, true, |scene| refine(scene, vec![op.clone()]))
}

/// `1.25` or `4/3`.
fn factor(text: &str) -> Option<f64> {
    let factor = match text.split_once('/') {
        Some((a, b)) => a.trim().parse::<f64>().ok()? / b.trim().parse::<f64>().ok()?,
        None => text.parse().ok()?,
    };
    (factor.is_finite() && factor > 0.0).then_some(factor)
}

/// The operation of `scale NAME FACTOR [--axis z]`.
fn scale_of(words: &Words) -> Result<SceneOp, Error> {
    let [name, times] = words.exactly("NAME FACTOR")?;
    let factor = factor(times).ok_or_else(|| words.wrong(format!("{times} is no factor such as 1.25 or 4/3")))?;
    let axis = words.get("--axis").map(|axis| {
        let known = ["x", "y", "z"].iter().position(|one| *one == axis);
        known.ok_or_else(|| words.wrong(format!("--axis {axis} is not x, y or z")))
    });
    Ok(SceneOp::Scale { name: name.to_owned(), factor, axis: axis.transpose()? })
}

pub fn scale(words: &Words) -> Answer {
    let op = scale_of(words)?;
    perform("scale", words, true, |scene| {
        let mut made = refine(scene, vec![op.clone()])?;
        if let SceneOp::Scale { name, axis, .. } = &op {
            let left = rendom_store::not_scaled(scene, name, *axis);
            if !left.is_empty() {
                made.more.insert("not_scaled".into(), json!(left));
            }
        }
        Ok(made)
    })
}

/// The value of `repeat` out of the flags of the command.
fn repeat_of(words: &Words) -> Result<SceneOp, Error> {
    let [name] = words.exactly("one name")?;
    let count: u64 = words.number("--count")?.ok_or_else(|| words.wrong("--count is missing"))?;
    let has = ["--along", "--gap", "--around", "--radius"].map(|flag| words.has(flag));
    let value = match has {
        [true, true, false, false] => {
            let gap: Option<f64> = words.number("--gap")?;
            json!({"count": count, "along": words.get("--along"), "gap": gap})
        }
        [false, false, true, true] => {
            let radius: Option<f64> = words.number("--radius")?;
            json!({"count": count, "around": words.get("--around"), "radius": radius})
        }
        _ => {
            return Err(words.wrong("a row has --along x|y|z and --gap METRES, a ring has --around NAME and --radius METRES"));
        }
    };
    Ok(SceneOp::Set { path: format!("{name}.repeat"), value: plain_numbers(value) })
}

/// `4`, not `4.0`: the scene is read by people.
fn plain_numbers(value: Value) -> Value {
    match value {
        Value::Number(x) if x.as_f64().is_some_and(|x| x.fract() == 0.0 && x.abs() < 1e15) => {
            Value::from(x.as_f64().unwrap_or_default() as i64)
        }
        Value::Object(map) => map.into_iter().map(|(k, v)| (k, plain_numbers(v))).collect(),
        value => value,
    }
}

pub fn repeat(words: &Words) -> Answer {
    let op = repeat_of(words)?;
    perform("repeat", words, false, |scene| refine(scene, vec![op.clone()]))
}

/// A repeated part is opened in two steps: first the copies, and `all` or a second split the part.
fn split_of(path: &Path, scene: &Value, name: &str, all: bool) -> Result<Made, Error> {
    let folder = path.parent().filter(|folder| !folder.as_os_str().is_empty());
    let copies_only = !all && rendom_parts::repeats_a_part(scene, name);
    let done = match copies_only {
        true => rendom_parts::split_copies(scene, name)?,
        false => rendom_parts::split_in(folder.unwrap_or(Path::new(".")), scene, name)?,
    };
    let names = done.names.iter().map(|(old, new)| (old.clone(), json!(new))).collect();
    let mut more = Map::from_iter([("new_names".to_owned(), Value::Object(names))]);
    if copies_only {
        more.insert("note".into(), json!(format!(
            "each copy is an object now and still uses the part; {name} is a group of them. Places and sizes are the same; stones that have no seed of their own may take another pattern. Split one of them to open the part, or {name} with --all to open all at once"
        )));
    }
    Ok(Made { ops: sections(scene, &done.scene), of_present: true, more })
}

pub fn split(words: &Words) -> Answer {
    let [name] = words.exactly("one name")?;
    let all = words.has("--all");
    perform("split", words, false, |scene| split_of(&words.scene(), scene, name, all))
}

pub fn rename(words: &Words) -> Answer {
    let [old, new] = words.exactly("the old name and the new one")?;
    let path = words.scene();
    let store = words.store(path.clone())?;
    let by_me = |last: &rendom_store::LogEntry| {
        last.renamed.len() == 1 && last.renamed[0].from == old && last.renamed[0].to == new
    };
    if let Some(rev) = made_already(&store, words.by()?, by_me)? {
        return told_already("scene rename", words, rev, false);
    }
    let strikes = words.strikes()?;
    let check = Check::new(&path, &strikes);
    let options = RenameOptions { mutate: words.options()?, confirm_shaders: words.has("--confirm") };
    let scene = store.load().map_err(of_store)?.1;
    rendom_parts::guard(&scene, old)?;
    let result = store.rename(old, new, &options, &check);
    let found = check.found.into_inner();
    let result = result.map_err(|error| refused(error, &store, words, Some(found_of(&found))))?;
    let mut more = Map::new();
    let note = "objects are drawn in the order of their names, so the new name may change by a hair which of two touching \
                faces is seen, and the noise of lamps";
    more.insert("picture".into(), json!(note));
    for (key, value) in [
        ("seed_written", json!(result.written_seed)),
        ("seed_lost", json!(result.seed_lost)),
        ("shader_files", json!(result.shader_files)),
    ] {
        if !value.is_null() && value != json!([]) {
            more.insert(key.into(), value);
        }
    }
    told("scene rename", words, result.mutation, found, more)
}

/// Only what an error needs of it.
fn found_of(found: &Found) -> Found {
    Found { refused: found.refused.clone(), ..Found::default() }
}

/// The word a new film begins with, see `rendom guide speed`; none: it gets what its finish says.
const SPEED_OF_NEW_FILMS: Option<rendom_scene::Speed> = None;

/// A film to begin with: a ground, a light and one shot of two seconds.
fn first_scene(name: &str) -> Value {
    let mut scene = json!({
        "schema": rendom_scene::SCHEMA, "name": name, "frame": [1080, 1920], "seed": 1,
        "objects": [{"name": "ground", "class": "stage", "size": [300, 300, 1], "at": [0, 0, -0.5], "look": "earth"}],
        "looks": {
            "earth": {"kind": "material.plain", "values": {"colour": [0.05, 0.05, 0.06], "roughness": 0.7}},
            "sun": {"kind": "light.key", "values": {"direction": [-0.5, -0.6, 0.62], "colour": [1, 0.93, 0.84], "strength": 2.5}}
        },
        "shots": [{"name": "s1", "from": 0, "to": 2, "camera": [{"at": 0, "pos": [0, -60, 12], "target": [0, 0, 10], "vfov": 34}]}]
    });
    if let Some(word) = SPEED_OF_NEW_FILMS {
        scene["speed"] = json!(word);
    }
    scene
}

pub fn new(words: &Words) -> Answer {
    let path = words.scene();
    let store = words.store(path.clone())?;
    let options = words.options()?;
    let strikes = words.strikes()?;
    let scene = match (&words.plain[..], words.get("--name")) {
        ([], Some(name)) => first_scene(name),
        ([source], None) => {
            let text = match source.trim_start().starts_with('{') {
                true => source.clone(),
                false => read_text(Path::new(source), words.usage)?,
            };
            serde_json::from_str(&text).map_err(|error| {
                let error_line = error.line() as u32;
                Error::new(Failure::Refused, "scene.invalid_json", error.to_string(), "correct this line")
                    .at(if source.len() < 200 { source.as_str() } else { "the given text" }, error_line)
            })?
        }
        _ => return Err(words.wrong("give a file or a JSON text, or --name NAME for a first ground, light and shot")),
    };
    let check = Check::new(&path, &strikes);
    let there = path.exists() || store.history_dir().join("log.jsonl").exists();
    let same = there && store.load().is_ok_and(|(_, now)| now == scene);
    let mut rev = read_scene_revision(&path);
    let taken_over = same && rev == 0;
    if !there || taken_over {
        let empty = json!({});
        validate_scene_names(&scene).map_err(of_store)?;
        if check.inspect(&empty, &scene, &[]).check.failed > 0 {
            let error = check.found.into_inner().refused;
            return Err(error.expect("a failure is an error"));
        }
        if !options.dry_run {
            rev = match taken_over {
                // The file is there and stays as it is; now it has a history.
                true => store.apply(&[], &options, &NoopHook).map_err(of_store)?.rev,
                false => store
                    .create_here(scene.clone(), &CreateOptions::default(), &check)
                    .map_err(of_store)?,
            };
        }
    } else if !same {
        let mut error = of_store(StoreError::exists(&path, store.history_dir()));
        error.next = "change the scene that is there: rendom scene show; or begin another one with --scene FILE".into();
        return Err(error);
    }
    let found = check.found.into_inner();
    let mut clock_written: Option<PathBuf> = None;
    let mut end_secs_written: Option<f64> = None;
    if words.time()?.is_none() {
        let ends = scene["shots"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|shot| shot["to"].as_f64());
        let max_to = ends.fold(0.0_f64, f64::max);
        let end_secs = if max_to > 0.0 { max_to } else { 2.0 };
        let clock_path = path.with_file_name("clock.json");
        if !options.dry_run && !clock_path.exists() {
            let clock = rendom_clock::Clock::new(
                rendom_core::FrameRate::new(24, 1)?,
                rendom_core::Tick::from_seconds(end_secs),
            );
            let clock_store = SceneStore::open(&clock_path).by(words.by()?);
            let clock_val = serde_json::to_value(&clock).expect("a clock serializes");
            clock_store
                .create_here(clock_val, &CreateOptions::default(), &NoopHook)
                .map_err(of_store)?;
            clock_written = Some(clock_path);
            end_secs_written = Some(end_secs);
        } else if options.dry_run && !clock_path.exists() {
            clock_written = Some(clock_path);
            end_secs_written = Some(end_secs);
        }
    }
    let mut data = json!({
        "scene": file(&path),
        "dry_run": options.dry_run,
        "noop": same && !taken_over,
        "rev": rev,
        "by": words.by()?,
        "objects": scene["objects"].as_array().map_or(0, Vec::len),
        "check": {"failed": 0, "warnings": found.warnings},
    });
    if let Some(clock_path) = &clock_written {
        data["clock"] = file(clock_path);
    }
    if let Some(end_secs) = end_secs_written {
        data["end_seconds"] = json!(end_secs);
    }
    let mut next = Vec::new();
    if options.dry_run {
        next.push(words.again("scene new", "--dry-run"));
    }
    if !found.old.is_empty() {
        data["tables_old"] = json!(found.old);
        next.push("rendom table make".to_owned());
    }
    next.push("rendom scene show".to_owned());
    Ok((data, next))
}

/// A text as Windows writes it too: PowerShell's `>` gives 16 bits for each letter.
fn decoded(bytes: &[u8]) -> String {
    let wide = |of: fn([u8; 2]) -> u16| {
        let letters: Vec<u16> = bytes[2..].chunks_exact(2).map(|two| of([two[0], two[1]])).collect();
        String::from_utf16_lossy(&letters)
    };
    match bytes {
        [0xff, 0xfe, ..] => wide(u16::from_le_bytes),
        [0xfe, 0xff, ..] => wide(u16::from_be_bytes),
        bytes => String::from_utf8_lossy(bytes).trim_start_matches('\u{feff}').to_owned(),
    }
}

/// The lines of a file of commands, or the commands themselves, one in each word.
fn lines_of(words: &Words) -> Result<String, Error> {
    match &words.plain[..] {
        [one] if one == "-" => {
            let mut bytes = Vec::new();
            std::io::stdin().read_to_end(&mut bytes).map_err(|error| words.wrong(error.to_string()))?;
            Ok(decoded(&bytes))
        }
        [] => Err(words.wrong("give a file with one command in each line, or the commands themselves, each in quotes")),
        [one] if !one.contains(' ') || PathBuf::from(one).is_file() => match std::fs::read(one) {
            Ok(bytes) => Ok(decoded(&bytes)),
            Err(_) => read_text(Path::new(one), words.usage),
        },
        lines => Ok(lines.join("\n")),
    }
}

/// One change per line, all or none. The store knows most of the words; the others become words
/// that it knows, on the same line, so that its errors name the right one.
pub fn apply(words: &Words) -> Answer {
    let raw = lines_of(words)?;
    let expanded = rendom_store::sidecar_commands(&raw).map_err(of_store)?;
    let text = expanded.map_or(raw, |commands| commands.join("\n"));
    let path = words.scene();
    let store = words.store(path.clone())?;
    let options = words.options()?;
    let strikes = words.strikes()?;
    let op = shortened(format!("apply {}", text.trim().replace("\r\n", "\n").replace('\n', "; ")));
    if !words.has("--again")
        && let Some(rev) = made_already(&store, words.by()?, |last| last.op == op)?
    {
        return told_already("scene apply", words, rev, true);
    }
    for attempt in 1.. {
        let (rev, scene) = store.load().map_err(of_store)?;
        let direct = if words.has("--base-rev") || options.expect_rev.is_some_and(|expected| expected != rev) {
            None
        } else {
            direct_adds_and_looks(&text, &scene)
        };
        let used_direct = direct.is_some();
        let (lines, of_present, more) = match direct {
            Some(lines) => (lines, true, Map::new()),
            None => translate(&text, &path, &store, &scene).map_err(note_nothing_applied)?,
        };
        let ops: Vec<SceneOp> = parse_batch_text(&lines)
            .map_err(|e| note_nothing_applied(of_store(e)))?
            .into_iter()
            .map(|line| line.op)
            .collect();
        let own = MutateOptions {
            expect_rev: options.expect_rev.or(of_present.then_some(rev)),
            ..options.clone()
        };
        let check = Check::new(&path, &strikes);
        match store.apply_observed(&ops, &op, &own, &check, None) {
            Ok(result) => {
                let mut more = more;
                let found = check.found.into_inner();
                if words.has("--sheet") {
                    let after_val = found.after.clone().unwrap_or_else(|| scene.clone());
                    let sheet_info = render_apply_sheet(
                        words,
                        &path,
                        &scene,
                        &after_val,
                        result.previous_rev,
                        result.rev,
                        result.dry_run,
                    )?;
                    more.insert("file".into(), sheet_info["file"].clone());
                    more.insert("sheet".into(), sheet_info);
                }
                let mut answer = told("scene apply", words, result, found, more)?;
                if words.has("--sheet") && options.dry_run {
                    // Replace the dry-run next step with a clean commit command (without --sheet/--at/--out).
                    if let Some(first) = answer.1.first_mut() {
                        *first = commit_command_for_apply(words);
                    }
                }
                return Ok(answer);
            }
            Err(error) => {
                let quicker = error.code == "scene.rev_conflict" && options.expect_rev.is_none();
                if quicker && attempt < TRIES {
                    let_others_pass(attempt);
                    continue;
                }
                // Revisit prefixes on failure to retain the original error order and line.
                let lines = if used_direct {
                    translate(&text, &path, &store, &scene).map_err(note_nothing_applied)?.0
                } else {
                    lines
                };
                let dry = MutateOptions { dry_run: true, ..own };
                let error = store.apply_text(&lines, &dry, &NoopHook).err().unwrap_or(error);
                return Err(note_nothing_applied(refused(
                    error,
                    &store,
                    words,
                    Some(check.found.into_inner()),
                )));
            }
        }
    }
    unreachable!("the loop ends with an answer")
}

/// Renders a before-and-after comparison sheet for `scene apply --sheet [--dry-run] [--at T]`.
fn render_apply_sheet(
    words: &Words,
    scene_path: &Path,
    before: &Value,
    after: &Value,
    prev_rev: u64,
    new_rev: u64,
    dry_run: bool,
) -> Result<Value, Error> {
    use crate::commands::draw::{
        film_time, open_gpu, render_value_at, resolve_frame, resolve_quality,
    };
    use rendom_sheet::{CompareOptions, compare_frames, write_sheet_png};

    let samples: Option<u32> = words.number("--samples")?;
    if samples == Some(0) {
        return Err(words.wrong("--samples must be >= 1"));
    }
    let quality = resolve_quality(words.get("--quality"), samples)?;
    let out_path = match words.get("--out") {
        Some(raw) => {
            let p = PathBuf::from(raw);
            if !p
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("png"))
            {
                return Err(words.wrong(format!("--out \"{raw}\" must end with .png")));
            }
            p
        }
        None => PathBuf::from("out/apply_preview.png"),
    };

    let explicit_time = words.get("--time").map(PathBuf::from);
    let base_loaded = crate::load::scene_from_value(before, scene_path, || {
        Ok(
            crate::commands::load_time(Some(scene_path), explicit_time.as_deref(), words.usage)?
                .time
                .strikes,
        )
    })?;
    let time = film_time(
        scene_path,
        explicit_time.as_deref(),
        words.usage,
        &base_loaded.scene,
    )?;
    let at_raw = match words.get("--at") {
        Some(at) => at.to_owned(),
        None => base_loaded
            .scene
            .shots
            .first()
            .map(|s| s.from.to_string())
            .unwrap_or_else(|| "0f".to_owned()),
    };
    let frame_idx = resolve_frame(&at_raw, &time)?;

    let gpu = open_gpu()?;
    let (frame_before, mut ids) =
        render_value_at(&gpu, before, scene_path, &time, &quality, frame_idx)?;
    let (frame_after, ids_after) =
        render_value_at(&gpu, after, scene_path, &time, &quality, frame_idx)?;
    ids.extend(ids_after);

    let label_a = format!("before (rev {prev_rev})");
    let label_b = if dry_run {
        "after (dry-run)".to_owned()
    } else {
        format!("after (rev {new_rev})")
    };
    let opts = CompareOptions {
        label_a,
        label_b,
        at: Some(at_raw.clone()),
        fit_to_smaller: true,
        ..Default::default()
    };
    let res = compare_frames(&frame_before, &frame_after, (!ids.is_empty()).then_some(&ids), &opts)?;
    write_sheet_png(&res.image, &out_path)?;
    Ok(tidy(json!({
        "file": file(&out_path),
        "at": at_raw,
        "frame": frame_idx,
        "mean_difference": res.data.mean_difference,
        "changed_pixels": res.data.changed_pixels,
        "largest_difference": res.data.largest_difference,
        "image_size": res.data.image_size,
    })))
}

fn commit_command_for_apply(words: &Words) -> String {
    let mut parts = vec!["rendom scene apply".to_owned()];
    for p in &words.plain {
        parts.push(quoted(p));
    }
    for (flag, val) in words.given() {
        if matches!(flag, "--dry-run" | "--sheet" | "--at" | "--quality" | "--samples" | "--out") {
            continue;
        }
        parts.push(flag.to_owned());
        if !val.is_empty() {
            parts.push(quoted(val));
        }
    }
    parts.join(" ")
}

/// The scene as it is after these lines, without writing it.
fn after(lines: &str, store: &SceneStore, scene: &Value) -> Result<Value, Error> {
    let seen = RefCell::new(scene.clone());
    let look = FnHook::new(|_: &Value, after: &Value, _: &[rendom_store::FieldChange]| {
        seen.replace(after.clone());
        HookOutcome::default()
    });
    let dry = MutateOptions { dry_run: true, expect_rev: None };
    store.apply_text(lines, &dry, &look).map_err(of_store)?;
    Ok(seen.into_inner())
}

/// The words of a line as a shell would give them: a value with spaces stands in quotes, `size_reason="falling snow"`.
/// JSON in brackets keeps its own quotes and spaces. A word that begins with `#` ends the line.
fn words_of_line(line: &str) -> Vec<String> {
    let mut words = Vec::new();
    let (mut word, mut begun) = (String::new(), false);
    let (mut depth, mut quote): (i32, Option<char>) = (0, None);
    let mut letters = line.chars();
    while let Some(letter) = letters.next() {
        match quote {
            Some(open) => {
                if letter == open {
                    quote = None;
                } else if letter == '\\' && depth > 0 {
                    word.push(letter);
                    word.extend(letters.next());
                    continue;
                }
                if letter != open || depth > 0 {
                    word.push(letter);
                }
            }
            None => match letter {
                '#' if !begun => break,
                '"' | '\'' => {
                    quote = Some(letter);
                    begun = true;
                    if depth > 0 {
                        word.push(letter);
                    }
                }
                space if space.is_whitespace() && depth == 0 => {
                    if std::mem::take(&mut begun) {
                        words.push(std::mem::take(&mut word));
                    }
                }
                letter => {
                    depth += i32::from("[{".contains(letter)) - i32::from("]}".contains(letter));
                    word.push(letter);
                    begun = true;
                }
            },
        }
    }
    if begun {
        words.push(word);
    }
    words
}

type Translated = (String, bool, Map<String, Value>);

fn batch_line(raw: &str) -> &str {
    let line = raw.trim();
    let line = line.strip_prefix("rendom ").unwrap_or(line).trim_start();
    line.strip_prefix("scene ").unwrap_or(line).trim_start()
}

fn batch_add(rest: &str) -> Result<Option<Vec<SceneOp>>, Error> {
    let inner = rest.trim().trim_matches('\'');
    if inner.starts_with(['{', '['])
        || ["objects", "groups", "shots"].contains(&inner.split(' ').next().unwrap_or_default())
    {
        Ok(to_add(inner).ok().filter(|ops| ops.len() == 1))
    } else {
        to_add_in_words(&words_of_line(rest)).map(Some)
    }
}

/// These lines can go straight to the store. Adds cannot change how paths under
/// `looks` resolve, and these look writes touch leaves only, so no line can
/// introduce a list that would require rewriting a later path.
fn direct_adds_and_looks(text: &str, scene: &Value) -> Option<String> {
    let mut lines = String::new();
    let mut shadowed = false;
    for raw in text.lines() {
        let line = batch_line(raw);
        let (verb, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let made = if verb == "add" { batch_add(rest).ok()? } else { None };
        let translated = made.as_ref().map(|ops| as_line(ops));
        let line = translated.as_deref().unwrap_or(line);
        for parsed in parse_batch_text(line).ok()? {
            match &parsed.op {
                SceneOp::Add { item, .. } => shadowed |= item["name"] == "looks",
                SceneOp::Set { path, .. } if !shadowed => {
                    let parts: Vec<_> = path.split('.').collect();
                    match parts.as_slice() {
                        ["looks", _, "kind" | "preset"] | ["looks", _, "values", _]
                            if is_simple(scene, &parsed.op) => {}
                        _ => return None,
                    }
                }
                _ => return None,
            }
        }
        lines.push_str(line);
        lines.push('\n');
    }
    Some(lines)
}

fn translate(
    text: &str,
    path: &Path,
    store: &SceneStore,
    scene: &Value,
) -> Result<Translated, Error> {
    let mut lines = String::new();
    let mut of_present = false;
    let mut more = Map::new();
    for (i, raw) in text.lines().enumerate() {
        let on_line = |mut error: Error| {
            error.message = format!("line {}: {}", i + 1, error.message);
            error
        };
        let line = batch_line(raw);
        let (verb, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let split_words = || words_of_line(rest);
        let present = || after(&lines, store, scene);
        let made = match verb {
            "repeat" => {
                let words = Words::read(super::command("repeat"), &split_words());
                let op = words.and_then(|words| repeat_of(&words)).map_err(on_line)?;
                Some(refine(&present()?, vec![op]).map_err(on_line)?)
            }
            "split" => {
                let words = Words::read(super::command("split"), &split_words()).map_err(on_line)?;
                let [name] = words.exactly("one name").map_err(on_line)?;
                Some(split_of(path, &present()?, name, words.has("--all")).map_err(on_line)?)
            }
            "scale" => {
                let words = Words::read(super::command("scale"), &split_words());
                Some(Made::plain(vec![words.and_then(|words| scale_of(&words)).map_err(on_line)?]))
            }
            "add" => batch_add(rest).map_err(on_line)?.map(Made::plain),
            _ => match parse_batch_text(line) {
                Ok(parsed) => {
                    let ops: Vec<SceneOp> = parsed.into_iter().map(|one| one.op).collect();
                    let now = present()?;
                    match ops.iter().all(|op| is_simple(&now, op)) {
                        true => None,
                        false => Some(refine(&now, ops).map_err(on_line)?),
                    }
                }
                // The store says it again, with the line.
                Err(_) => None,
            },
        };
        match made {
            None => lines += line,
            Some(made) => {
                of_present |= made.of_present;
                more.extend(made.more);
                lines += &as_line(&made.ops);
            }
        }
        lines.push('\n');
    }
    Ok((lines, of_present, more))
}

/// Operations of one kind as one line for the store.
fn as_line(ops: &[SceneOp]) -> String {
    let mut line = String::new();
    for op in ops {
        match op {
            SceneOp::Set { path, value } => {
                line += if line.is_empty() { "set" } else { "" };
                line += &format!(" {path} {value}");
            }
            SceneOp::Scale { name, factor, axis } => {
                line = format!("scale {name} {factor}");
                if let Some(axis) = axis {
                    line += &format!(" --axis {}", ["x", "y", "z"][*axis]);
                }
            }
            SceneOp::Add { collection, item } => line = format!("add {collection} {item}"),
            _ => {}
        }
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bulk_adds_and_looks_go_directly_to_the_store() {
        let scene = json!({"objects": [], "looks": {}});
        let mut batch = String::new();
        for i in 0..1000 {
            batch += &format!("add post_{i} class=free at=[{i},0,1.5]\n");
            if i % 5 == 0 {
                batch += &format!(
                    "set looks.light_{i}.kind light.small looks.light_{i}.values.place [{i},0,3]\n"
                );
            }
        }
        let lines = direct_adds_and_looks(&batch, &scene).expect("no prefix previews");
        assert_eq!(parse_batch_text(&lines).unwrap().len(), 1400);
    }

    #[test]
    fn bulk_translation_defers_to_the_prefix_for_shapes_it_cannot_predict() {
        let scene = json!({"objects": [], "looks": {"lamp": {"values": [4]}}});
        for batch in [
            "set looks.lamp.values.0 5",
            "set looks.lamp.values.level null",
            "set looks.lamp.values {}\nset looks.lamp.values.strength 5",
            "add looks class=free\nset looks.lamp.kind light.small",
        ] {
            assert!(direct_adds_and_looks(batch, &scene).is_none(), "{batch}");
        }
    }
}
