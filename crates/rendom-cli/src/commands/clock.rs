//! `rendom clock ...`: the times of a film. `clock.json` is written only here, through the same
//! store as the scene, so it has the same names, revisions, conflicts and way back.

use crate::commands::drawn::{identities, in_words};
use crate::commands::probe::{SCENE, TIME};
use crate::commands::scene::{
    BASE_REV, BY, DRY_RUN, EXPECT_REV, TRIES, let_others_pass, logged, made_already, refused,
    short, told_already,
};
use crate::commands::words::{Words, file, of_store, quoted};
use crate::commands::{load_time, moment, read_scene_revision, read_text};
use crate::load::Laid;
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_clock::{
    CLOCK_SCHEMA, Clock, RetakeOptions, StrikeBinding, StrikeEdge, resolve_take_files,
};
use rendom_core::{Envelope, Error, Failure, FilmTime, FrameRate, Name, Tick};
use rendom_render::Quality;
use rendom_store::{CreateOptions, MutateOptions, NoopHook, SceneOp};
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};

type Answer = Result<(Value, Vec<String>), Error>;

const NO_NAME: ErrorDoc = ErrorDoc {
    code: "cli.no_name",
    failure: Failure::Usage,
    when: "--by is missing: every change carries a name.",
};

const CONFLICT: ErrorDoc = ErrorDoc {
    code: "scene.conflict",
    failure: Failure::Conflict,
    when: "Somebody has changed the same time since your --base-rev; the answer has both values and the name.",
};

const REV_CONFLICT: ErrorDoc = ErrorDoc {
    code: "scene.rev_conflict",
    failure: Failure::Conflict,
    when: "The clock is not at the revision of --expect-rev any more.",
};

const NO_CLOCK: ErrorDoc = ErrorDoc {
    code: "clock.missing",
    failure: Failure::NotFound,
    when: "There is no clock.json yet; the answer names the command that makes one.",
};

const NO_WORDS: ErrorDoc = ErrorDoc {
    code: "clock.no_words",
    failure: Failure::Refused,
    when: "A take has no word times beside its sound.",
};

const OVERRUN: ErrorDoc = ErrorDoc {
    code: "clock.overrun",
    failure: Failure::Refused,
    when: "A line runs into the next one or over the end; the answer has the milliseconds.",
};

const UNKNOWN_LINE: ErrorDoc = ErrorDoc {
    code: "clock.unknown_line",
    failure: Failure::NotFound,
    when: "The clock has no line of this name.",
};

pub const COMMANDS: &[Command] = &[
    Command {
        path: &["clock", "import"],
        topic: "clock",
        summary: "Read the voice: lines, takes and their word times.",
        usage: "rendom clock import LINES TAKES [--end SECONDS] [--fps 24] --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "<lines>",
                value: "",
                required: true,
                unit: "path (.json)",
                default: "none (required)",
                about: "The spoken lines: [[start in seconds, id, text], ...].",
            },
            Arg {
                name: "<takes>",
                value: "",
                required: true,
                unit: "folder",
                default: "none (required)",
                about: "Holds ID_t1.wav (or .mp3) and ID_t1.json with the times of the letters.",
            },
            Arg {
                name: "--end",
                value: "SECONDS",
                required: false,
                unit: "seconds",
                default: "that of the clock, else one second after the last line",
                about: "Length of the film.",
            },
            Arg {
                name: "--shots",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "With `end SECONDS`, also update the single shot (or the last shot ending at the old end) in scene.json to the new end.",
            },
            FPS,
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom clock import lines.json takes --by anna",
            needs_gpu: false,
            expect: "data.lines with start and take, data.strikes, data.rev.",
        },
        errors: &[
            NO_NAME,
            NO_WORDS,
            OVERRUN,
            CONFLICT,
            ErrorDoc {
                code: "clock.io",
                failure: Failure::NotFound,
                when: "The file with the lines, or a take, is not there.",
            },
        ],
        next: "Hang the strikes on words: rendom clock set NAME --on LINE:WORDS.",
        needs_gpu: false,
        run: Action::Json(|rest| run(0, rest, import)),
    },
    Command {
        path: &["clock", "set"],
        topic: "clock",
        summary: "Set a strike, the start of a line, the length of the film, or the approved mix.",
        usage: "rendom clock set NAME --at T | NAME --on LINE:WORDS [--edge end] [--nth N] [--add SECONDS] | NAME --remove | LINE --start SECONDS | end SECONDS [--fps 24] [--shots] | mix FILE [--revision N] --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "<name>",
                value: "",
                required: true,
                unit: "strike, line, or one of the words end and mix",
                default: "none (required)",
                about: "What to set. end makes a clock where there is none.",
            },
            Arg {
                name: "[value]",
                value: "",
                required: false,
                unit: "seconds for end, a file for mix",
                default: "none",
                about: "Only for end and mix.",
            },
            Arg {
                name: "--at",
                value: "T",
                required: false,
                unit: "frame (20f), seconds (1.5), or strike",
                default: "none",
                about: "A fixed strike. It never moves by itself.",
            },
            Arg {
                name: "--on",
                value: "LINE:WORDS",
                required: false,
                unit: "a08:tall tower, in quotes",
                default: "none",
                about: "A strike on spoken words. It moves with every new take.",
            },
            Arg {
                name: "--edge",
                value: "EDGE",
                required: false,
                unit: "start or end",
                default: "start",
                about: "Of the words.",
            },
            Arg {
                name: "--nth",
                value: "N",
                required: false,
                unit: "count from 1",
                default: "none",
                about: "Which one, if the words are spoken more than once.",
            },
            Arg {
                name: "--add",
                value: "SECONDS",
                required: false,
                unit: "seconds, also below zero",
                default: "0",
                about: "So much later than the words.",
            },
            Arg {
                name: "--remove",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "Take the strike away.",
            },
            Arg {
                name: "--start",
                value: "SECONDS",
                required: false,
                unit: "seconds",
                default: "none",
                about: "Where the first word of a line begins.",
            },
            Arg {
                name: "--revision",
                value: "N",
                required: false,
                unit: "number",
                default: "none",
                about: "Revision of the mix in the studio.",
            },
            Arg {
                name: "--shots",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "With `end SECONDS`, also update the single shot (or the last shot ending at the old end) in scene.json to the new end.",
            },
            FPS,
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom clock set light.on --at 0.8 --by anna",
            needs_gpu: false,
            expect: "data.strike with tick, seconds and frame, data.moved for strikes that moved with it, data.rev.",
        },
        errors: &[
            NO_NAME,
            NO_CLOCK,
            UNKNOWN_LINE,
            OVERRUN,
            ErrorDoc {
                code: "clock.words",
                failure: Failure::Refused,
                when: "The words are not in the line, or more than once; the answer has the text of the line.",
            },
            ErrorDoc {
                code: "clock.outside",
                failure: Failure::Refused,
                when: "The time lies outside the film.",
            },
            CONFLICT,
            REV_CONFLICT,
        ],
        next: "See all of them: rendom clock show.",
        needs_gpu: false,
        run: Action::Json(|rest| run(1, rest, set)),
    },
    Command {
        path: &["clock", "retake"],
        topic: "clock",
        summary: "A new take of a line; every strike on its words moves with it.",
        usage: "rendom clock retake LINE TAKE [--ripple] --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "<line>",
                value: "",
                required: true,
                unit: "id of a line",
                default: "none (required)",
                about: "The line that was spoken anew.",
            },
            Arg {
                name: "<take>",
                value: "",
                required: true,
                unit: "takes/a08_t2, without ending; or a .json with word times",
                default: "none (required)",
                about: "The new take: its sound with the word times beside it.",
            },
            Arg {
                name: "--ripple",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "If the take is too long, all later lines go back by the same time.",
            },
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom clock retake a08 takes/a08_t2 --by anna --dry-run",
            needs_gpu: false,
            expect: "data.bound_strikes with old and new frame, data.moved_lines, data.fixed_strike_notices, data.frames_out_of_date.",
        },
        errors: &[
            NO_NAME,
            NO_CLOCK,
            UNKNOWN_LINE,
            OVERRUN,
            NO_WORDS,
            CONFLICT,
            REV_CONFLICT,
        ],
        next: "Draw again what is out of date: rendom render draft.",
        needs_gpu: false,
        run: Action::Json(|rest| run(2, rest, retake)),
    },
    Command {
        path: &["clock", "show"],
        topic: "clock",
        summary: "All strikes in ticks, seconds and frames, and all lines.",
        usage: "rendom clock show [--takes DIR] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "--takes",
                value: "DIR",
                required: false,
                unit: "folder",
                default: "none",
                about: "Also compare takes and mix with the files.",
            },
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom clock show",
            needs_gpu: false,
            expect: "data.strikes with name, tick, seconds, frame and bound; data.lines; data.end.",
        },
        errors: &[
            NO_CLOCK,
            ErrorDoc {
                code: "clock.changed_file",
                failure: Failure::Refused,
                when: "A take or the mix has other bytes under the same name.",
            },
        ],
        next: "Change one: rendom clock set NAME --at T.",
        needs_gpu: false,
        run: Action::Json(|rest| run(3, rest, show)),
    },
    Command {
        path: &["clock", "export", "srt"],
        topic: "clock",
        summary: "Subtitles out of the spoken words.",
        usage: "rendom clock export srt [--out FILE] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "--out",
                value: "FILE",
                required: false,
                unit: "path (.srt)",
                default: "film.srt beside the clock",
                about: "Where to write them.",
            },
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom clock export srt --out film.srt",
            needs_gpu: false,
            expect: "data.file and data.cues.",
        },
        errors: &[
            NO_CLOCK,
            ErrorDoc {
                code: "clock.no_words",
                failure: Failure::Refused,
                when: "The clock has no spoken lines.",
            },
        ],
        next: "Give the file to the video studio.",
        needs_gpu: false,
        run: Action::Json(|rest| run(4, rest, export)),
    },
];

const FPS: Arg = Arg {
    name: "--fps",
    value: "RATE",
    required: false,
    unit: "24, or 24000/1001",
    default: "that of the clock, else 24",
    about: "Frames per second.",
};

fn run(index: usize, rest: &[String], work: fn(&Words) -> Answer) -> Envelope {
    let command = &COMMANDS[index];
    match Words::read(command, rest) {
        Ok(words) => words.envelope(command.name(), work(&words)),
        Err(error) => Envelope {
            command: command.name(),
            result: Err(error),
        },
    }
}

fn clock_path(words: &Words) -> PathBuf {
    let named = words.get("--time").map(PathBuf::from);
    named.unwrap_or_else(|| words.scene().with_file_name("clock.json"))
}

fn missing(path: &Path) -> Error {
    Error::new(
        Failure::NotFound,
        "clock.missing",
        format!("there is no {}", crate::commands::shown(path)),
        "make one with the length of the film in seconds: rendom clock set end 65",
    )
}

fn seconds(words: &Words, text: &str) -> Result<Tick, Error> {
    let number = text.parse::<f64>().ok().filter(|x| x.is_finite());
    number
        .map(Tick::from_seconds)
        .ok_or_else(|| words.wrong(format!("{text} is no number of seconds")))
}

fn rate(words: &Words) -> Result<Option<FrameRate>, Error> {
    let Some(text) = words.get("--fps") else {
        return Ok(None);
    };
    let (frames, seconds) = text.split_once('/').unwrap_or((text, "1"));
    match (frames.parse(), seconds.parse()) {
        (Ok(frames), Ok(seconds)) => FrameRate::new(frames, seconds).map(Some),
        _ => Err(words.wrong(format!("--fps {text} is no rate such as 24 or 24000/1001"))),
    }
}

fn read_clock(path: &Path, text: &Value) -> Result<Clock, Error> {
    if text["schema"] != CLOCK_SCHEMA {
        return Err(Error::new(
            Failure::Refused,
            "clock.bad_schema",
            format!(
                "{} is not a clock of the form {CLOCK_SCHEMA}",
                crate::commands::shown(path)
            ),
            "a plain time file is not changed by commands: rendom clock set end 65 makes a clock.json with its strikes",
        ));
    }
    serde_json::from_value(text.clone()).map_err(|error| {
        Error::new(
            Failure::Refused,
            "clock.invalid_json",
            error.to_string(),
            "rendom scene undo --scene clock.json",
        )
    })
}

/// A new clock, with the times of a plain time file that it stands in front of from now on.
fn first_clock(path: &Path, end: Tick, rate: Option<FrameRate>) -> Result<(Clock, bool), Error> {
    let plain = path.with_file_name("time.json");
    let mut clock = Clock::new(rate.unwrap_or(FrameRate::new(24, 1)?), end);
    if !plain.exists() {
        return Ok((clock, false));
    }
    let old = FilmTime::read(
        &crate::commands::shown(&plain),
        &read_text(&plain, "correct time.json")?,
    )?;
    clock.fps = rate.unwrap_or(old.rate);
    clock.strikes = old
        .strikes
        .0
        .into_iter()
        .map(|(name, at)| (name, StrikeBinding::Fixed { at }))
        .collect();
    Ok((clock, true))
}

/// What the change did, for the answer.
type Told = Result<Map<String, Value>, Error>;

/// Reads the clock, changes it and writes it as one revision. `first` makes one where none is.
fn change(
    verb: &str,
    words: &Words,
    first: Option<&dyn Fn() -> Result<(Clock, bool), Error>>,
    work: &dyn Fn(&mut Clock) -> Told,
) -> Answer {
    let path = clock_path(words);
    let store = words.store(path.clone())?;
    let options = words.options()?;
    let op = logged(verb, words);
    let command = format!("clock {verb}");
    if let Some(rev) = made_already(&store, words.by()?, |last| last.op == op)? {
        return told_already(&command, words, rev, false)
            .map(|(data, _)| (data, vec!["rendom clock show".into()]));
    }
    let as_text = |clock: &Clock| serde_json::to_value(clock).expect("a clock serializes");

    if !path.exists() {
        let (mut clock, taken) = match first {
            Some(first) => first()?,
            None => return Err(missing(&path)),
        };
        let before = FilmTime {
            rate: clock.fps,
            end: clock.end,
            strikes: Default::default(),
        };
        let mut more = work(&mut clock)?;
        if taken {
            more.insert(
                "taken_over".into(),
                json!("rate and strikes of time.json; it is not read any more"),
            );
        }
        if !options.dry_run {
            store
                .create_here(as_text(&clock), &CreateOptions::default(), &NoopHook)
                .map_err(of_store)?;
        }
        let rev = u64::from(!options.dry_run);
        return tell(
            &command,
            words,
            &before,
            &clock,
            rev,
            false,
            Vec::new(),
            more,
        );
    }

    for attempt in 1.. {
        let (rev, text) = store.load().map_err(of_store)?;
        let mut clock = read_clock(&path, &text)?;
        let before = clock.film_time()?;
        let more = work(&mut clock)?;
        let after = kept(&text, &as_text(&read_clock(&path, &text)?), as_text(&clock));
        let ops = after.as_object().into_iter().flatten();
        let ops = ops.filter(|(key, value)| text.get(key) != Some(value));
        let ops: Vec<SceneOp> = ops
            .map(|(key, value)| SceneOp::Set {
                path: key.clone(),
                value: value.clone(),
            })
            .collect();
        let own = MutateOptions {
            expect_rev: options.expect_rev.or(Some(rev)),
            ..options.clone()
        };
        match store.apply_observed(&ops, &op, &own, &NoopHook, None) {
            Ok(done) => {
                let changed = done.changed.iter().flat_map(|change| {
                    let one = |what: &str, from: Option<Value>, to: Option<Value>| json!({"what": what, "from": from, "to": to});
                    match (&change.from, &change.to) {
                        (Some(from), Some(to)) if change.what == "lines" => {
                            let lines = line_changes(from, to).into_iter();
                            lines.map(|(id, from, to)| one(&format!("lines.{id}"), Some(from), Some(to))).collect()
                        }
                        (from, to) => vec![one(&change.what, from.as_ref().map(short), to.as_ref().map(short))],
                    }
                });
                return tell(
                    &command,
                    words,
                    &before,
                    &clock,
                    done.rev,
                    done.noop,
                    changed.collect(),
                    more,
                );
            }
            Err(mut error) => {
                let quicker = error.code == "scene.rev_conflict" && options.expect_rev.is_none();
                if quicker && attempt < TRIES {
                    let_others_pass(attempt);
                    continue;
                }
                if let Some(message) = conflict_of_lines(&error) {
                    error.message = message;
                }
                let clock_file = quoted(&crate::commands::shown(&path));
                let mut error = refused(error, &store, words, None);
                error.next = error
                    .next
                    .replace("rendom scene show", "rendom clock show")
                    .replace(
                        "rendom scene log ",
                        &format!("rendom scene log --scene {clock_file} "),
                    );
                return Err(error);
            }
        }
    }
    unreachable!("the loop ends with an answer")
}

/// Which lines differ, and only the keys in which they do; words are counted.
fn line_changes(from: &Value, to: &Value) -> Vec<(String, Value, Value)> {
    let lines = |value: &Value| value.as_array().cloned().unwrap_or_default();
    let (from, to) = (lines(from), lines(to));
    let mut ids: Vec<&Value> = from.iter().chain(&to).map(|line| &line["id"]).collect();
    let mut seen = std::collections::BTreeSet::new();
    ids.retain(|id| seen.insert(id.to_string()));
    let differ = ids.into_iter().filter_map(|id| {
        let of = |lines: &[Value]| lines.iter().find(|line| line["id"] == *id).cloned();
        let (from, to) = (of(&from), of(&to));
        let small = |own: &Option<Value>, other: &Option<Value>| match own
            .as_ref()
            .and_then(Value::as_object)
        {
            None => Value::Null,
            Some(own) => {
                let keys = own
                    .iter()
                    .filter(|(key, value)| other.as_ref().and_then(|o| o.get(key)) != Some(value));
                keys.map(
                    |(key, value)| match value.as_array().filter(|_| key == "words") {
                        Some(words) => (key.clone(), json!(format!("({} words)", words.len()))),
                        None => (key.clone(), value.clone()),
                    },
                )
                .collect()
            }
        };
        (from != to).then(|| {
            (
                id.as_str().unwrap_or_default().to_owned(),
                small(&from, &to),
                small(&to, &from),
            )
        })
    });
    differ.collect()
}

/// The lines are one list for the store. Who meets somebody else there reads only what differs.
fn conflict_of_lines(error: &rendom_store::StoreError) -> Option<String> {
    let conflicts = error.details.as_ref()?["conflicts"].as_array()?;
    let all = conflicts
        .iter()
        .filter(|c| c["field"] == "lines")
        .flat_map(|c| {
            let differ = line_changes(&c["their_value"], &c["your_value"]).into_iter();
            differ.map(move |(id, theirs, yours)| {
                format!(
                    "lines.{id}: {} wrote {theirs} in revision {}, you want {yours}",
                    c["their_name"].as_str().unwrap_or_default(),
                    c["their_rev"]
                )
            })
        });
    let all: Vec<String> = all.collect();
    (!all.is_empty()).then(|| {
        format!(
            "changed by somebody else since your base: {}",
            all.join("; ")
        )
    })
}

/// The new clock, with everything as the file has it that the change has not touched: keys that
/// this program does not know, and values written out that it would leave away.
fn kept(text: &Value, read: &Value, after: Value) -> Value {
    if after == *read {
        return text.clone();
    }
    match (text, read, after) {
        (Value::Object(text), Value::Object(read), Value::Object(mut after)) => {
            for (key, old) in text {
                match (read.get(key), after.remove(key)) {
                    (Some(read), Some(now)) => {
                        drop(after.insert(key.clone(), kept(old, read, now)))
                    }
                    (None, None) => drop(after.insert(key.clone(), old.clone())),
                    (None, Some(now)) => drop(after.insert(key.clone(), now)),
                    (Some(_), None) => {}
                }
            }
            Value::Object(after)
        }
        (Value::Array(text), Value::Array(read), Value::Array(after))
            if text.len() == after.len() && read.len() == after.len() =>
        {
            text.iter()
                .zip(read)
                .zip(after)
                .map(|((text, read), after)| kept(text, read, after))
                .collect()
        }
        (_, _, after) => after,
    }
}

/// Which frames another time makes anew, and why all if it is all. Where it cannot be known, all.
fn outdated(scene: &Path, before: &FilmTime, now: &FilmTime) -> String {
    let count =
        |time: &FilmTime| u32::try_from(time.rate.tick_to_frame(time.end)).unwrap_or_default();
    let total = count(now);
    let all =
        |why: &str| format!("all {total} frames of the film, if they are drawn already: {why}");
    if before.rate != now.rate {
        return all("the rate is another one");
    }
    let solved = |time: &FilmTime| Some(Laid::read(scene, &time.strikes).ok()?.solved.scene);
    let (Some(old), Some(new)) = (solved(before), solved(now)) else {
        return all("the scene cannot be solved with both times, so nobody knows better");
    };
    if old != new {
        return all(
            "a place or a camera of the scene hangs on this time, and a changed scene draws every frame anew",
        );
    }
    // The frames of both lengths; the most samples of all qualities, since each takes the first of them.
    let shared = 0..total.min(count(before));
    let quality = Quality::named("look").expect("it has a name");
    let of = |time: &FilmTime| identities(&new, time, &[], &[], &quality, shared.clone()).ok();
    let (Some(old), Some(new)) = (of(before), of(now)) else {
        return all("a frame has no shot with one of the two times");
    };
    let differ = shared.clone().zip(old.iter().zip(&new));
    let differ: Vec<u32> = differ
        .filter(|(_, (old, new))| old != new)
        .map(|(frame, _)| frame)
        .collect();
    let mut told = match differ.len() {
        0 => format!("none of the {total} frames shows it"),
        many if many as u32 == total => all("each of them shows something that hangs on it"),
        many => format!(
            "{many} of {total} frames, if they are drawn already: {}",
            in_words(&differ)
        ),
    };
    if total > shared.end {
        told += &format!("; {}f..{total}f are new", shared.end);
    }
    told
}

#[allow(clippy::too_many_arguments)]
fn tell(
    command: &str,
    words: &Words,
    before: &FilmTime,
    clock: &Clock,
    rev: u64,
    noop: bool,
    changed: Vec<Value>,
    more: Map<String, Value>,
) -> Answer {
    let now = clock.film_time()?;
    let moved = now.strikes.0.iter().filter_map(|(name, to)| {
        let from = before.strikes.0.get(name).filter(|from| *from != to)?;
        let frame = |tick: &Tick| now.rate.tick_to_frame(*tick);
        Some(json!({"name": name, "seconds": [from.seconds(), to.seconds()], "frame": [frame(from), frame(to)]}))
    });
    let mut data = json!({
        "clock": file(&clock_path(words)),
        "by": words.get("--by"),
        "dry_run": words.has("--dry-run"),
        "noop": noop,
        "rev": rev,
        "changed": changed,
        "moved": moved.collect::<Vec<_>>(),
    });
    if now != *before {
        data["frames_out_of_date"] = json!(outdated(&words.scene(), before, &now));
    }
    data.as_object_mut().expect("an object").extend(more);
    let scene = words.scene();
    if scene.exists() {
        match Laid::read(&scene, &now.strikes) {
            Err(error) => data["scene_faults"] = json!([error]),
            Ok(laid) => {
                let mut faults = laid.check().errors;
                faults.extend(laid.solved.scene.check_time(&now));
                if !faults.is_empty() {
                    data["scene_faults"] = json!(faults);
                }
            }
        }
    }
    let next = match words.has("--dry-run") && !noop {
        true => words.again(command, "--dry-run"),
        false => "rendom clock show".to_owned(),
    };
    Ok((data, vec![next]))
}

fn read_clock_end(path: &Path) -> Option<Tick> {
    let text = std::fs::read_to_string(path).ok()?;
    let val: Value = serde_json::from_str(&text).ok()?;
    let clock = read_clock(path, &val).ok()?;
    Some(clock.end)
}

/// Checks whether the scene has a single shot (or its last shot ended at the old film end) whose
/// `to` differs from `new_end`. With `--shots`, updates that shot's `to` right along with the
/// clock; without `--shots`, offers the exact command in `data.shot_note` and `next`.
fn apply_or_offer_shot_end(
    words: &Words,
    old_end: Option<Tick>,
    new_end: Tick,
    with_shots: bool,
    data: &mut Value,
    next: &mut Vec<String>,
) -> Result<(), Error> {
    let scene_path = words.scene();
    if !scene_path.exists() {
        return Ok(());
    }
    let store = rendom_store::SceneStore::open(&scene_path);
    let Ok((_rev, scene_val)) = store.load() else {
        return Ok(());
    };
    let Some(shots) = scene_val.get("shots").and_then(Value::as_array) else {
        return Ok(());
    };
    if shots.is_empty() {
        return Ok(());
    }
    let last_idx = shots.len() - 1;
    let last_shot = &shots[last_idx];
    let shot_name = last_shot
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("s1")
        .to_owned();
    let Some(shot_to) = last_shot.get("to").and_then(Value::as_f64) else {
        return Ok(());
    };
    let shot_from = last_shot.get("from").and_then(Value::as_f64).unwrap_or(0.0);
    let new_secs = new_end.seconds();
    if (shot_to - new_secs).abs() < 1e-4 || new_secs <= shot_from {
        return Ok(());
    }
    let ended_at_old = old_end.is_some_and(|old| (shot_to - old.seconds()).abs() < 1e-3);
    if shots.len() != 1 && !ended_at_old && !with_shots {
        return Ok(());
    }
    if shots.len() != 1 && !ended_at_old && with_shots && shot_to > new_secs {
        // Multi-shot film whose last shot runs past the new end: also safe to trim on `--shots`.
    } else if shots.len() != 1 && !ended_at_old && !with_shots {
        return Ok(());
    }

    let clean_secs = (new_secs * 1000.0).round() / 1000.0;
    let clean_val = if (clean_secs - clean_secs.round()).abs() < 1e-6 {
        json!(clean_secs.round() as i64)
    } else {
        json!(clean_secs)
    };
    let secs_str = if (clean_secs - clean_secs.round()).abs() < 1e-6 {
        format!("{}", clean_secs.round() as i64)
    } else {
        format!("{clean_secs}")
    };

    if with_shots {
        let dry_run = words.has("--dry-run");
        let by = words.by()?;
        if !dry_run {
            let store = rendom_store::SceneStore::open(&scene_path).by(by);
            let op_text = format!("clock set end {secs_str} --shots");
            let opts = MutateOptions {
                dry_run: false,
                expect_rev: None,
            };
            let ops = vec![SceneOp::Set {
                path: format!("{shot_name}.to"),
                value: clean_val.clone(),
            }];
            store
                .apply_observed(&ops, &op_text, &opts, &NoopHook, None)
                .map_err(of_store)?;
        }
        data["shot_updated"] = json!({
            "shot": shot_name,
            "from_to": shot_to,
            "to": clean_val,
            "dry_run": dry_run,
        });
        // Re-check scene faults against the updated shot when not dry-run.
        if !dry_run {
            data.as_object_mut().expect("object").remove("scene_faults");
        }
    } else {
        let offer = format!("rendom clock set end {secs_str} --shots");
        data["shot_note"] = json!(format!(
            "shot \"{shot_name}\" still ends at {shot_to} s while the film ends at {secs_str} s; take the shot along with `{offer}`"
        ));
        if !words.has("--dry-run") {
            next.insert(0, offer);
        }
    }
    Ok(())
}

fn import(words: &Words) -> Answer {
    let [lines, takes] = words.exactly("the file with the lines and the folder of the takes")?;
    let (lines, takes) = (Path::new(lines), Path::new(takes));
    let end = words
        .get("--end")
        .map(|text| seconds(words, text))
        .transpose()?;
    let fps = rate(words)?;
    let path = clock_path(words);
    let read = Clock::import_takes(lines, takes, FrameRate::new(24, 1)?, Tick(0), None)?;
    let last = read
        .lines
        .iter()
        .map(|line| line.start + line.span[1])
        .max()
        .unwrap_or_default();
    let own_end = end.unwrap_or(last + Tick::from_seconds(1.0));
    let first = || first_clock(&path, own_end, fps);
    change("import", words, Some(&first), &|clock| {
        let mut kept = Vec::new();
        let mut lines = read.lines.clone();
        for line in &mut lines {
            let Some(old) = clock.lines.iter().find(|old| old.id == line.id) else {
                continue;
            };
            // A later take and a start that was set are work somebody has done since.
            if old.take != line.take {
                kept.push(format!("{} keeps its take {}", old.id, old.take));
                *line = old.clone();
            } else if old.start != line.start {
                kept.push(format!(
                    "{} keeps its start {} s",
                    old.id,
                    old.start.seconds()
                ));
                line.start = old.start;
            }
        }
        clock.lines = lines;
        clock.end = end.unwrap_or(clock.end);
        clock.fps = fps.unwrap_or(clock.fps);
        clock.strikes_table()?;
        if let Some(clash) = clock.clashes().first() {
            return Err(Error::new(
                Failure::Refused,
                "clock.overrun",
                format!(
                    "{} runs {} ms into {}",
                    clash.line_id,
                    clash.overrun_ms(),
                    clash.into
                ),
                "write later starts into the file with the lines, or a later --end",
            ));
        }
        let mut more = Map::new();
        more.insert("lines".into(), lines_of(clock));
        if !kept.is_empty() {
            more.insert("kept".into(), json!(kept));
        }
        Ok(more)
    })
}

fn lines_of(clock: &Clock) -> Value {
    let line = |line: &rendom_clock::ClockLine| {
        json!({
            "id": line.id, "take": line.take, "start": line.start.seconds(),
            "end": (line.start + line.span[1]).seconds(), "frame": clock.fps.tick_to_frame(line.start), "text": line.text,
        })
    };
    clock.lines.iter().map(line).collect()
}

fn set(words: &Words) -> Answer {
    let given = ["--at", "--on", "--start", "--remove"]
        .into_iter()
        .filter(|flag| words.has(flag));
    let given: Vec<&str> = given.collect();
    let one = |key: &str, value: Value| Ok(Map::from_iter([(key.to_owned(), value)]));
    let strike = |name: &str| match name {
        "end" | "mix" => Err(words.wrong(format!(
            "\"{name}\" is a word of the clock and cannot be a strike"
        ))),
        name => Ok(name.to_owned()),
    };
    match (&words.plain[..], &given[..]) {
        ([what, value], []) if what == "end" => {
            let (end, fps) = (seconds(words, value)?, rate(words)?);
            if end.0 <= 0 {
                return Err(words.wrong("a film is longer than nothing"));
            }
            let path = clock_path(words);
            let old_end = read_clock_end(&path);
            let with_shots = words.has("--shots");
            let (mut data, mut next) = change(
                "set",
                words,
                Some(&|| first_clock(&path, end, fps)),
                &|clock| {
                    clock.end = end;
                    clock.fps = fps.unwrap_or(clock.fps);
                    if let Some(clash) = clock
                        .clashes()
                        .into_iter()
                        .find(|clash| clash.into == "end")
                    {
                        return Err(Error::new(
                            Failure::Refused,
                            "clock.overrun",
                            format!(
                                "{} runs {} ms over the end",
                                clash.line_id,
                                clash.overrun_ms()
                            ),
                            "take a later end, or set the start of the line earlier",
                        ));
                    }
                    one(
                        "end",
                        json!({"seconds": clock.end.seconds(), "frames": clock.fps.tick_to_frame(clock.end)}),
                    )
                },
            )?;
            apply_or_offer_shot_end(words, old_end, end, with_shots, &mut data, &mut next)?;
            Ok((data, next))
        }
        ([what, mix], []) if what == "mix" => {
            let revision = words.number("--revision")?;
            change("set", words, None, &|clock| {
                let pin = clock.set_mix(Path::new(mix), revision)?;
                one("mix", json!(pin))
            })
        }
        ([line], ["--start"]) => {
            let start = seconds(words, words.get("--start").unwrap_or_default())?;
            change("set", words, None, &|clock| {
                clock.set_line_start(line, start)?;
                one("line", json!({"id": line, "start": start.seconds()}))
            })
        }
        ([name], ["--at"]) => {
            let name = strike(name)?;
            let at_raw = words.get("--at").unwrap_or_default();
            change("set", words, None, &|clock| {
                let when = moment(at_raw, Some(&clock.film_time()?))?;
                let from_strike = when.strike.clone();
                let at = when.resolve(&clock.strikes_table()?)?;
                let row = clock.set_fixed_strike(&name, at)?;
                let mut more = Map::from_iter([("strike".to_owned(), json!(row))]);
                if let Some(ref_strike) = from_strike {
                    more.insert(
                        "note".into(),
                        json!(format!(
                            "fixed at {:.3} s (frame {}): it does NOT stay tied to \"{ref_strike}\" if \"{ref_strike}\" moves later",
                            at.seconds(),
                            clock.fps.tick_to_frame(at)
                        )),
                    );
                }
                Ok(more)
            })
        }
        ([name], ["--on"]) => {
            let name = strike(name)?;
            let on = words.get("--on").unwrap_or_default();
            let (line, spoken) = on.split_once(':').ok_or_else(|| {
                words.wrong(format!(
                    "--on {on} is not LINE:WORDS, such as a08:\"tall tower\""
                ))
            })?;
            let edge = match words.get("--edge") {
                None | Some("start") => StrikeEdge::Start,
                Some("end") => StrikeEdge::End,
                Some(other) => {
                    return Err(words.wrong(format!("--edge {other} is not start or end")));
                }
            };
            let nth = words.number("--nth")?;
            let add = words
                .get("--add")
                .map_or(Ok(Tick(0)), |text| seconds(words, text))?;
            change("set", words, None, &|clock| {
                one(
                    "strike",
                    json!(clock.set_bound_strike(&name, line, spoken, edge, nth, add)?),
                )
            })
        }
        ([name], ["--remove"]) => {
            let name = Name::new(&strike(name)?)?;
            change("set", words, None, &|clock| {
                clock.resolve_strike(&name)?;
                clock.strikes.remove(&name);
                one("removed", json!(name))
            })
        }
        _ => Err(words.wrong(
            "give one name with --at, --on, --start or --remove; or: end SECONDS; or: mix FILE",
        )),
    }
}

fn retake(words: &Words) -> Answer {
    let [line, take] = words.exactly("a line and its new take")?;
    let take = Path::new(take);
    let options = RetakeOptions {
        ripple: words.has("--ripple"),
    };
    change("retake", words, None, &|clock| {
        let done = if take.extension().is_some_and(|ending| ending == "json") {
            clock.retake_from_words_file(line, take, options)
        } else {
            let folder = take
                .parent()
                .filter(|folder| !folder.as_os_str().is_empty());
            let name = take
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or_default();
            let (audio, spoken) = resolve_take_files(folder.unwrap_or(Path::new(".")), name)?;
            clock.retake_from_take_files(line, name, &audio, &spoken, options)
        };
        match json!(done.map_err(|mut error| {
            if error.code == "clock.overrun" && !options.ripple {
                let path = quoted(&crate::commands::shown(take));
                error.next = format!("rendom clock retake {line} {path} --ripple --dry-run; or record a shorter take");
            }
            if error.code == "clock.no_words" {
                error.next = "write the times of the letters beside the sound, in the form of: rendom guide clock".into();
            }
            error
        })?) {
            Value::Object(more) => Ok(more),
            _ => Ok(Map::new()),
        }
    })
}

fn show(words: &Words) -> Answer {
    words.exactly::<0>("no words but flags")?;
    let named = words.get("--time").map(PathBuf::from);
    let path = clock_path(words);
    let plain = words.scene().with_file_name("time.json");
    if named.is_none() && !path.exists() && !plain.exists() {
        return Err(missing(&path));
    }
    let loaded = load_time(Some(&words.scene()), named.as_deref(), words.usage)?;
    let time = &loaded.time;
    let mut data = json!({
        "clock": file(&loaded.path),
        "note": loaded.source_note(),
        "rev": read_scene_revision(&loaded.path),
        "fps": time.rate,
        "end": {"tick": time.end, "seconds": time.end.seconds(), "frames": time.rate.tick_to_frame(time.end)},
    });
    let text: Value =
        serde_json::from_str(&read_text(&loaded.path, words.usage)?).unwrap_or_default();
    let first_strike = if text["schema"] == CLOCK_SCHEMA {
        let clock = Clock::load(&loaded.path)?;
        if let Some(takes) = words.get("--takes") {
            clock.verify_takes(Path::new(takes))?;
            clock.verify_mix(loaded.path.parent().unwrap_or(Path::new(".")))?;
        }
        let mut rows = clock.show()?;
        rows.sort_by(|a, b| a.tick.cmp(&b.tick).then_with(|| a.name.cmp(&b.name)));
        let first = rows.first().map(|r| r.name.to_string());
        data["strikes"] = json!(rows);
        data["lines"] = lines_of(&clock);
        data["mix"] = json!(clock.mix);
        let clashes = clock.clashes();
        if !clashes.is_empty() {
            data["clashes"] = json!(clashes);
        }
        first
    } else {
        let mut pairs: Vec<(&Name, &Tick)> = time.strikes.0.iter().collect();
        pairs.sort_by(|a, b| a.1.cmp(b.1).then_with(|| a.0.cmp(b.0)));
        let first = pairs.first().map(|(n, _)| n.to_string());
        let row = |(name, tick): (&Name, &Tick)| json!({"name": name, "tick": tick, "seconds": tick.seconds(), "frame": time.rate.tick_to_frame(*tick), "bound": false});
        data["strikes"] = pairs.into_iter().map(row).collect();
        data["lines"] = json!([]);
        first
    };
    let next = first_strike.as_deref().map_or_else(
        || "rendom scene show".to_owned(),
        |name| format!("rendom probe --at {name}"),
    );
    Ok((data, vec![next]))
}

fn export(words: &Words) -> Answer {
    words.exactly::<0>("no words but flags")?;
    let path = clock_path(words);
    if !path.exists() {
        return Err(missing(&path));
    }
    let clock = Clock::load(&path)?;
    let text = clock.export_srt();
    if text.trim().is_empty() {
        return Err(Error::new(
            Failure::Refused,
            "clock.no_words",
            "the clock has no spoken lines",
            "rendom clock import lines.json takes",
        ));
    }
    let out = words
        .get("--out")
        .map_or_else(|| path.with_file_name("film.srt"), PathBuf::from);
    let same = std::fs::read(&out).is_ok_and(|old| old == text.as_bytes());
    if !same {
        rendom_store::atomic_write(&out, text.as_bytes()).map_err(of_store)?;
    }
    let data = json!({"file": file(&out), "noop": same, "cues": text.matches(" --> ").count()});
    Ok((
        data,
        vec![format!(
            "vs captions import {}",
            quoted(&crate::commands::shown(&out))
        )],
    ))
}
