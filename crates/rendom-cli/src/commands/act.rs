//! Read resolved act times and pin a performance beside its authored scene.

use crate::commands::probe::{SCENE, TIME};
use crate::commands::words::Words;
use crate::table::{Action, Command, ErrorDoc, Example};
use rendom_core::{Envelope, Error, Failure, Tick};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

type Answer = Result<(Value, Vec<String>), Error>;

const ERRORS: &[ErrorDoc] = &[
    ErrorDoc { code: "act.unknown", failure: Failure::NotFound, when: "The film has no matching performed act." },
    ErrorDoc { code: "perform.kept_stale", failure: Failure::Refused, when: "The kept rows came from different scene or clock inputs." },
    ErrorDoc { code: "perform.too_large", failure: Failure::Refused, when: "The performance is larger than 256 MiB." },
];

pub const COMMANDS: &[Command] = &[
    Command {
        path: &["act", "show"],
        topic: "acts",
        summary: "Show the resolved start, arrival and position of each act.",
        usage: "rendom act show [THING|ACT] [--scene FILE] [--time FILE]",
        args: &[SCENE, TIME],
        needs_gpu: false,
        example: Example {
            command: "rendom act show box",
            needs_gpu: false,
            expect: "the performed spans of the box",
        },
        errors: ERRORS,
        next: "rendom guide acts",
        run: Action::Json(show),
    },
    Command {
        path: &["act", "keep"],
        topic: "acts",
        summary: "Pin the performance for the present scene and clock.",
        usage: "rendom act keep [--scene FILE] [--time FILE]",
        args: &[SCENE, TIME],
        needs_gpu: false,
        example: Example {
            command: "rendom act keep",
            needs_gpu: false,
            expect: "the kept manifest path",
        },
        errors: ERRORS,
        next: "rendom act show",
        run: Action::Json(keep),
    },
];

fn show(rest: &[String]) -> Envelope {
    run(&COMMANDS[0], rest, inspect)
}
fn keep(rest: &[String]) -> Envelope {
    run(&COMMANDS[1], rest, pin)
}

fn run(command: &Command, rest: &[String], handle: impl Fn(&Words) -> Answer) -> Envelope {
    Envelope {
        command: command.name(),
        result: Words::read(command, rest).and_then(|words| handle(&words)),
    }
}

fn inspect(words: &Words) -> Answer {
    let name = match words.plain.as_slice() {
        [] => None,
        [name] => Some(name.as_str()),
        _ => return Err(words.wrong("ask for one thing or one act")),
    };
    let path = words.scene();
    let explicit = words.get("--time").map(PathBuf::from);
    let (snapshot, report) = crate::load::performed_file(&path, explicit.as_deref(), words.usage)?;
    let film = snapshot.film();
    let notes = snapshot.performance_notes();
    let authored = film.scene.acts.iter().map(|act| (&act.name, &act.who, None));
    let directed = notes.directed_acts.iter().map(|act| (&act.name, &act.who, Some(&act.source)));
    let mut acts = Vec::new();
    for (act, who, source) in authored.chain(directed) {
        if name.is_some_and(|name| name != act.as_str() && name != who.as_str()) {
            continue;
        }
        let from = snapshot.strike(&format!("{act}.starts"))?;
        let to = snapshot.strike(&format!("{act}.ends"))?;
        let last = to.min(film.time.end - Tick(1));
        let state = film.state_at(last)?;
        let place = state.object(who.as_str()).map(|object| object.space()).transpose()?;
        let mut row = json!({ "act": act, "who": who, "from": from.seconds(), "to": to.seconds(),
            "place": place.map(|space| space.middle) });
        if let Some(source) = source {
            row["file"] = json!(source.file);
            row["line"] = json!(source.line);
        }
        let footfalls = snapshot.events(&format!("{act}.step"))?;
        if !footfalls.is_empty() {
            row["footfalls"] = json!(footfalls);
        }
        acts.push(row);
    }
    if acts.is_empty()
        && let Some(name) = name
    {
        return Err(Error::new(
            Failure::NotFound,
            "act.unknown",
            format!("no performed act for {name}"),
            "rendom scene act list",
        ));
    }
    Ok((
        json!({ "acts": acts, "shots_performed": report.performed, "shots_reused": report.reused,
        "solid_left_out": notes.omitted, "solid_held": notes.held, "route_warnings": notes.route_warnings }),
        vec!["rendom guide acts".into()],
    ))
}

fn pin(words: &Words) -> Answer {
    words.exactly::<0>("no positional words")?;
    let path = words.scene();
    let explicit = words.get("--time").map(Path::new);
    let time = crate::commands::load_time(Some(&path), explicit, words.usage)?.time;
    let loaded = crate::load::scene(&path, || Ok(time.strikes.clone()))?;
    let folder = path
        .parent()
        .filter(|folder| !folder.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let snapshot = crate::load::snapshot(&loaded.scene, &time, folder, None)?;
    if snapshot.film().rows.is_none() {
        return Err(Error::new(
            Failure::Refused,
            "perform.missing",
            "this scene has no performance to keep",
            "rendom scene act add NAME THING stand from=0 --by NAME",
        ));
    }
    let folder = rendom_act::home(&path).join("kept");
    rendom_act::freeze(&snapshot, &time, &folder)?;
    Ok((
        json!({ "manifest": folder.join("performance.json") }),
        vec!["rendom act show".into()],
    ))
}
