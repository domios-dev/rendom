//! Run an edit script through the scene store as one revision.

use crate::commands::probe::{SCENE, TIME};
use crate::commands::scene::{BY, Check, DRY_RUN, TRIES, let_others_pass};
use crate::commands::words::{Words, of_store, quoted};
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::{Envelope, Error, Failure};
use rendom_script::Source;
use rendom_store::{MutateOptions, SceneStore};
use serde_json::{Value, json};
use std::fs::File;
use std::io::Read;

const FILE: Arg = Arg {
    name: "<file>",
    value: "",
    required: true,
    unit: "path to UTF-8 Luau source",
    default: "none (required)",
    about: "The edit script to run against the scene.",
};

pub(crate) const API: Arg = Arg {
    name: "--api",
    value: "NUMBER",
    required: false,
    unit: "script API version",
    default: "1",
    about: "Which version of the script API the file uses.",
};

const UNTRUSTED: Arg = Arg {
    name: "--untrusted",
    value: "",
    required: false,
    unit: "switch",
    default: "off",
    about: "Use the extra ten-second time limit for a script from someone else.",
};

const FILM: Arg = Arg {
    name: "--film",
    value: "",
    required: false,
    unit: "switch",
    default: "off",
    about: "Perform the scene's film scripts. A supplied file can be tried before adding it.",
};

const ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "script.compile",
        failure: Failure::Refused,
        when: "The source has a syntax error.",
    },
    ErrorDoc {
        code: "script.run",
        failure: Failure::Refused,
        when: "An operation in the script failed.",
    },
    ErrorDoc {
        code: "script.unknown_name",
        failure: Failure::Refused,
        when: "The script used an unknown name, option or field.",
    },
    ErrorDoc {
        code: "script.not_finite",
        failure: Failure::Refused,
        when: "The script gave the scene a number that is not finite.",
    },
    ErrorDoc {
        code: "script.too_long",
        failure: Failure::Refused,
        when: "The script used its step budget.",
    },
    ErrorDoc {
        code: "script.too_large",
        failure: Failure::Refused,
        when: "The script used its VM memory budget.",
    },
    ErrorDoc {
        code: "script.too_much",
        failure: Failure::Refused,
        when: "One call exceeded its work limit.",
    },
    ErrorDoc {
        code: "script.not_same_twice",
        failure: Failure::Refused,
        when: "Two fresh runs produced different edits.",
    },
];

pub const COMMANDS: &[Command] = &[
    Command {
        path: &["script", "run"],
        topic: "script",
        summary: "Apply all edits from one Luau script in a single scene revision.",
        usage: "rendom script run FILE --by NAME [--dry-run] [--untrusted] [--api NUMBER] [--scene FILE] [--time FILE]",
        args: &[FILE, BY, DRY_RUN, UNTRUSTED, API, SCENE, TIME],
        example: Example {
            command: "rendom script run lamps.luau --by anna --dry-run",
            needs_gpu: false,
            expect: "The operation count and current revision.",
        },
        errors: ERRORS,
        next: "rendom guide script",
        needs_gpu: false,
        run: Action::Json(|rest| invoke(&COMMANDS[0], rest, false)),
    },
    Command {
        path: &["script", "check"],
        topic: "script",
        summary: "Check scene edits or film directions twice in fresh Luau machines.",
        usage: "rendom script check [FILE] [--film] [--untrusted] [--api NUMBER] [--scene FILE] [--time FILE]",
        args: &[FILM, UNTRUSTED, API, SCENE, TIME],
        example: Example {
            command: "rendom script check lamps.luau",
            needs_gpu: false,
            expect: "The operation count after two matching runs.",
        },
        errors: ERRORS,
        next: "rendom script run lamps.luau --by anna --dry-run",
        needs_gpu: false,
        run: Action::Json(|rest| invoke(&COMMANDS[1], rest, true)),
    },
];

fn invoke(command: &Command, rest: &[String], check: bool) -> Envelope {
    match Words::read(command, rest) {
        Ok(words) => words.envelope(command.name(), run(&words, check)),
        Err(error) => Envelope {
            command: command.name(),
            result: Err(error),
        },
    }
}

pub(crate) fn read_script(file: &str) -> Result<String, Error> {
    let bad_file = |error: std::io::Error| {
        let kind = if error.kind() == std::io::ErrorKind::NotFound {
            Failure::NotFound
        } else {
            Failure::Engine
        };
        Error::new(
            kind,
            "script.file",
            format!("cannot read {file:?}: {error}"),
            "give a readable UTF-8 script file",
        )
        .at(file, 1)
    };
    let mut bytes = Vec::new();
    File::open(file)
        .map_err(bad_file)?
        .take((rendom_script::MAX_FILE_BYTES + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(bad_file)?;
    if bytes.len() > rendom_script::MAX_FILE_BYTES {
        return Err(Error::new(
            Failure::Refused,
            "script.too_much",
            "the script is over 64 MiB",
            "split the edit into smaller script files",
        )
        .at(file, 1));
    }
    let source = String::from_utf8(bytes).map_err(|error| {
        let line = error.as_bytes()[..error.utf8_error().valid_up_to()]
            .iter()
            .filter(|&&byte| byte == b'\n')
            .count() as u32
            + 1;
        Error::new(
            Failure::Refused,
            "script.compile",
            error.to_string(),
            "save the script as UTF-8",
        )
        .at(file, line)
    })?;
    Ok(source)
}

fn run(words: &Words, checking: bool) -> Result<(Value, Vec<String>), Error> {
    if checking && (words.has("--film") || words.plain.is_empty()) {
        let script = match words.plain.as_slice() {
            [] => None,
            [file] => Some((std::path::Path::new(file), words.number("--api")?.unwrap_or(1))),
            _ => return Err(words.wrong("give at most one film script file")),
        };
        let data = crate::load::check_scripts(
            &words.scene(),
            words.get("--time").map(std::path::Path::new),
            script,
            words.has("--untrusted"),
        )?;
        return Ok((data, vec!["rendom guide film-scripts".into()]));
    }
    let [file] = words.exactly("one script file")?;
    let api = words.number("--api")?.unwrap_or(1);
    let text = read_script(file)?;
    let source = Source {
        file,
        text: text.trim_start_matches('\u{feff}'),
        api,
    };
    let path = words.scene();
    let store = if checking {
        SceneStore::open(&path)
    } else {
        words.store(path.clone())?
    };
    let strikes = words.strikes()?;
    let dry_run = checking || words.has("--dry-run");
    let invocation = format!(
        "script run {} #{}",
        quoted(file),
        rendom_core::Digest::of(text.as_bytes())
    );
    for attempt in 1..=TRIES {
        let (rev, scene) = store.load().map_err(|error| of_store(error).at(file, 1))?;
        let solve_path = path.clone();
        let solve_strikes = strikes.clone();
        let edit = rendom_script::prepare_edit_with_solver(
            &source,
            &scene,
            words.has("--untrusted"),
            move |scene| crate::load::script_placement(scene, &solve_path, &solve_strikes),
        )?;
        let options = MutateOptions {
            expect_rev: Some(rev),
            dry_run,
        };
        let hook = Check::new(&path, &strikes);
        let entries: Vec<_> = edit.lines().iter().copied().zip(&edit.ops).collect();
        let done = store.apply_numbered(&entries, &invocation, &options, &hook);
        match done {
            Ok(result) => {
                let next = match (checking, dry_run, result.noop) {
                    (true, _, _) => format!(
                        "{} --by anna --dry-run",
                        words.again("script run", "--json")
                    ),
                    (false, true, _) => words.again("script run", "--dry-run"),
                    (false, false, false) => "rendom scene undo".into(),
                    _ => "rendom scene show".into(),
                };
                return Ok((
                    json!({
                        "file": file, "api": api, "rev": result.rev, "previous_rev": result.previous_rev,
                        "dry_run": dry_run, "noop": result.noop, "operations": entries.len(),
                        "changed": result.changed
                    }),
                    vec![next],
                ));
            }
            Err(error) if error.code == "scene.rev_conflict" && attempt < TRIES => {
                let_others_pass(attempt)
            }
            Err(error) => {
                let line = error
                    .details
                    .as_ref()
                    .and_then(|details| details["line"].as_u64());
                let code = error.code.clone();
                let error = hook
                    .found
                    .into_inner()
                    .refused
                    .filter(|found| found.code == code)
                    .unwrap_or_else(|| of_store(error));
                return Err(match line {
                    Some(line) => error.at(file, line as u32),
                    None => edit.locate(error, file),
                });
            }
        }
    }
    unreachable!("the last store attempt returns a result")
}
