//! Several writers in one scene: holds, locks, who did what, and the way back.

use super::change::{LONGEST_VALUE, cut, made_already, refused, told, told_already};
use super::hook::{Check, Found};
use super::read::short;
use crate::commands::words::{Words, file, of_store};
use rendom_core::Error;
use rendom_store::{MutateOptions, MutationResult, NoopHook, SceneHook, SceneStore, StoreError};
use serde_json::{Map, Value, json};

type Answer = Result<(Value, Vec<String>), Error>;

type Work<'a> = &'a dyn Fn(&SceneStore, &str, &MutateOptions) -> Result<MutationResult, StoreError>;

/// Holds and locks change who may touch a thing, not the scene; they make no revision.
fn guard_target(verb: &str, words: &Words, work: Work, after: &dyn Fn(&str) -> String) -> Answer {
    let [target] = words.exactly("one name, or NAME.KEY")?;
    let store = words.store(words.scene())?;
    let scene = store.load().map_err(of_store)?.1;
    rendom_parts::guard(&scene, target)?;
    let result = work(&store, target, &words.options()?)
        .map_err(|error| refused(error, &store, words, None))?;
    let dry = result.dry_run && !result.noop;
    let locks = store.locks().map_err(of_store)?;
    let held = locks
        .iter()
        .map(|lock| json!({"what": lock.target, "by": lock.held_by, "why": lock.why}));
    let more = Map::from_iter([("held".to_owned(), held.collect())]);
    let command = format!("scene {verb}");
    let (data, next) = told(&command, words, result, Found::default(), more)?;
    Ok((data, if dry { next } else { vec![after(target)] }))
}

pub fn hold(words: &Words) -> Answer {
    let why = words.get("--why").unwrap_or("being worked on").to_owned();
    let work = |store: &SceneStore, target: &str, options: &MutateOptions| {
        store.hold(target, &why, options)
    };
    guard_target("hold", words, &work, &|target| {
        format!("rendom scene release {target}")
    })
}

pub fn release(words: &Words) -> Answer {
    let work =
        |store: &SceneStore, target: &str, options: &MutateOptions| store.release(target, options);
    guard_target("release", words, &work, &|_| "rendom scene show".into())
}

pub fn lock(words: &Words) -> Answer {
    let why = words
        .get("--why")
        .ok_or_else(|| words.wrong("--why is missing: it stands in every refusal"))?;
    let work = |store: &SceneStore, target: &str, options: &MutateOptions| {
        store.lock(target, why, options)
    };
    guard_target("lock", words, &work, &|target| {
        format!("rendom scene unlock {target}")
    })
}

pub fn unlock(words: &Words) -> Answer {
    let work =
        |store: &SceneStore, target: &str, options: &MutateOptions| store.unlock(target, options);
    guard_target("unlock", words, &work, &|_| "rendom scene show".into())
}

/// The last revisions, or all since one.
const LAST: u64 = 10;

pub fn log(words: &Words) -> Answer {
    words.exactly::<0>("no words but flags")?;
    let path = words.scene();
    let store = SceneStore::open(&path);
    let rev = store.rev().map_err(of_store)?;
    let since = words.number("--since")?.unwrap_or(rev.saturating_sub(LAST));
    let found = store.changes_since(since).map_err(of_store)?;
    let revisions = found.revisions.iter().map(|one| {
        let words: Vec<String> = match one.rev {
            // The first one is the whole scene.
            1 => vec![one.summary.clone()],
            _ => one.changed.iter().map(shown_change).collect(),
        };
        let mut line = json!({
            "rev": one.rev, "by": one.by, "when": one.timestamp_utc, "command": one.op, "changed": words,
        });
        if let Some(base) = one.base_rev {
            line["base_rev"] = json!(base);
        }
        line
    });
    let data = json!({
        "scene": file(&path), "since": since, "rev": found.rev,
        "revisions": revisions.collect::<Vec<_>>(),
    });
    Ok((
        data,
        vec![format!("rendom scene log --since {}", found.rev)],
    ))
}

/// One change in words, with long tables counted only.
fn shown_change(change: &rendom_store::FieldChange) -> String {
    let mut change = change.clone();
    change.from = change.from.as_ref().map(short);
    change.to = change.to.as_ref().map(short);
    cut(&change.in_words(), LONGEST_VALUE)
}

pub fn diff(words: &Words) -> Answer {
    let rev = |text: &str| {
        text.parse::<u64>()
            .map_err(|_| words.wrong(format!("{text} is not a revision number")))
    };
    let store = SceneStore::open(words.scene());
    let now = || store.rev().map_err(of_store);
    let (a, b) = match &words.plain[..] {
        [] => (now()?.saturating_sub(1).max(1), now()?),
        [a] => (rev(a)?, now()?),
        [a, b] => (rev(a)?, rev(b)?),
        _ => return Err(words.wrong("give one revision or two")),
    };
    let found = store.diff(a, b).map_err(of_store)?;
    let changed: Vec<Value> = found
        .changed
        .iter()
        .map(|change| {
            json!({"what": change.what, "from": change.from.as_ref().map(short), "to": change.to.as_ref().map(short)})
        })
        .collect();
    let in_words: Vec<String> = found.changed.iter().map(shown_change).collect();
    let data = json!({"from_rev": found.from_rev, "to_rev": found.to_rev, "changed": changed, "words": in_words});
    Ok((
        data,
        vec![format!(
            "rendom scene log --since {}",
            found.from_rev.min(found.to_rev)
        )],
    ))
}

pub fn undo(words: &Words) -> Answer {
    words.exactly::<0>("no words but flags")?;
    let path = words.scene();
    let store = words.store(path.clone())?;
    let options = words.options()?;
    let to = words.number("--to")?;
    // A broken file is no revision, so it is not the undo that was made before.
    let is_undo = |last: &rendom_store::LogEntry| last.op == "undo";
    if to.is_none()
        && !words.has("--again")
        && store.load().is_ok()
        && let Some(rev) = made_already(&store, words.by()?, is_undo)?
    {
        let (mut data, next) = told_already("scene undo", words, rev, true)?;
        data["note"] = json!(format!(
            "nothing was changed now: your last change, revision {rev}, was an undo already; --again goes one more step back"
        ));
        return Ok((data, next));
    }
    let to = match (to, words.has("--again")) {
        // One more step back goes behind the revision that the last undo went to, not to it.
        (None, true) => {
            let rev = store.rev().map_err(of_store)?;
            let last = store
                .changes_since(rev.saturating_sub(1))
                .map_err(of_store)?
                .revisions
                .pop();
            last.and_then(|last| last.undone_to)
                .map(|undone_to| undone_to.saturating_sub(1))
        }
        (to, _) => to,
    };
    let others: Vec<&str> = words
        .get("--including")
        .unwrap_or_default()
        .split(',')
        .map(str::trim)
        .collect();
    // The clock has the same store; the check of a scene has nothing to say about it.
    let is_clock = store
        .load()
        .is_ok_and(|(_, text)| text["schema"] == rendom_clock::CLOCK_SCHEMA);
    let strikes = if is_clock {
        Default::default()
    } else {
        words.strikes()?
    };
    let check = Check {
        lenient: true,
        ..Check::new(&path, &strikes)
    };
    let hook: &dyn SceneHook = if is_clock { &NoopHook } else { &check };
    let result = store
        .undo_including(to, &others, &options, hook)
        .map_err(|error| refused(error, &store, words, None))?;
    let more = match result.changed.is_empty() && result.broken_kept.is_some() {
        true => Map::from_iter([(
            "note".to_owned(),
            json!(format!(
                "the scene file was no JSON; revision {} stands in it again",
                result.rev
            )),
        )]),
        false => Map::new(),
    };
    let dry = result.dry_run && !result.noop;
    let (data, next) = told("scene undo", words, result, check.found.into_inner(), more)?;
    // Undoing the undo is seldom what one wants next.
    let next = next
        .into_iter()
        .filter(|step| dry || *step != "rendom scene undo");
    let next = next.map(|step| match is_clock && step == "rendom probe" {
        true => "rendom clock show".to_owned(),
        false => step,
    });
    Ok((data, next.collect()))
}
