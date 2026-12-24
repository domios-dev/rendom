//! The single table of CLI commands.
//!
//! Dispatch (`main.rs`), `rendom help <command>`, `rendom <command> --help`, `rendom guide`,
//! and completeness tests all read from this table. Operational commands live in `commands/`,
//! one file per noun, and register their static command slices in `commands::GROUPS`.

use rendom_core::{Envelope, Error, Failure};
use rendom_render::Quality;

/// How a command writes its answer to standard output.
#[allow(dead_code)]
pub enum Output {
    /// One JSON envelope on stdout (all operational commands, and guide/help with `--json`).
    Json(Envelope),
    /// Plain readable text on stdout (guide and help without `--json`), with a process exit code.
    Text { text: String, exit: i32 },
}

/// Entry point of a command.
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub enum Action {
    /// Operational command: receives arguments after `Command::path` and returns one JSON envelope.
    Json(fn(&[String]) -> Envelope),
    /// Manual or help command: receives arguments after `Command::path` (with `--json` removed)
    /// and whether `--json` was asked for.
    TextOrJson(fn(&[String], bool) -> Output),
}

/// One positional argument or `--flag` of a command.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Arg {
    /// Flag name (`"--scene"`) or positional placeholder (`"<topic>"`).
    pub name: &'static str,
    /// Value placeholder after a flag (`"FILE"`), or `""` for a switch or positional argument.
    pub value: &'static str,
    /// Whether the command refuses to run without this argument.
    pub required: bool,
    /// Unit or expected form (e.g. `"metres"`, `"seconds"`, `"path"`, `"switch"`).
    pub unit: &'static str,
    /// Value used when omitted, or `"none (required)"`.
    pub default: &'static str,
    /// One short plain-English sentence explaining the argument.
    pub about: &'static str,
}

/// One runnable example for `rendom help <command>` and the guide test.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Example {
    /// Full command line starting with `rendom `.
    pub command: &'static str,
    /// Whether running this example needs the graphics card.
    pub needs_gpu: bool,
    /// Short description of the answer shape.
    pub expect: &'static str,
}

/// One error a command can return.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ErrorDoc {
    /// Dotted lowercase error code (e.g. `"scene.missing"`).
    pub code: &'static str,
    /// Failure kind, which determines the process exit code.
    pub failure: Failure,
    /// When this error happens, in one short sentence.
    pub when: &'static str,
}

/// One registered CLI command.
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub struct Command {
    /// Command words after `rendom`, e.g. `&["frame"]` or `&["scene", "show"]`.
    pub path: &'static [&'static str],
    /// Guide topic that covers this command (e.g. `"looking"`, `"scene"`, `"time"`).
    pub topic: &'static str,
    /// One short sentence: what this command does.
    pub summary: &'static str,
    /// Synopsis line starting with `rendom <path>`.
    pub usage: &'static str,
    /// Every positional argument and flag with unit and default.
    pub args: &'static [Arg],
    /// One concrete runnable example.
    pub example: Example,
    /// Errors this command can return.
    pub errors: &'static [ErrorDoc],
    /// Usual next step after this command succeeds.
    pub next: &'static str,
    /// Whether this command uses the graphics card.
    pub needs_gpu: bool,
    /// Handler invoked after matching `path`.
    pub run: Action,
}

impl Command {
    /// Command name as space-separated words (e.g. `"frame"` or `"scene show"`).
    pub fn name(&self) -> String {
        self.path.join(" ")
    }
}

fn run_frame(rest: &[String]) -> Envelope {
    let mut words = Vec::with_capacity(rest.len() + 1);
    words.push("frame".into());
    words.extend_from_slice(rest);
    crate::still::run(&words).expect("still::run handles \"frame\"")
}

const FRAME_ARGS: &[Arg] = &[
    Arg {
        name: "--scene",
        value: "FILE",
        required: true,
        unit: "path",
        default: "none (required)",
        about: "Scene JSON file (schema rendom.scene/1).",
    },
    Arg {
        name: "--at",
        value: "TIME",
        required: true,
        unit: "frame (20f), seconds (1.5), or strike (box.hit+0.2)",
        default: "none (required)",
        about: "Moment to draw. Times resolve to the first frame at or after them.",
    },
    Arg {
        name: "--time",
        value: "FILE",
        required: false,
        unit: "path",
        default: "time.json beside --scene",
        about: "Film time JSON file with frame rate, end tick, and named strikes.",
    },
    Arg {
        name: "--quality",
        value: "NAME",
        required: false,
        unit: "quality preset name",
        default: Quality::DEFAULT,
        about: "Render quality preset (resolution, samples, file format).",
    },
    Arg {
        name: "--out",
        value: "FILE",
        required: false,
        unit: "path (.png or .exr)",
        default: "out/f_NNNNN.<ext>",
        about: "Output image path; extension must match the quality format.",
    },
    Arg {
        name: "--json",
        value: "",
        required: false,
        unit: "switch",
        default: "always on",
        about: "Accepted for consistency; rendom frame always prints one JSON envelope.",
    },
];

const FRAME_ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "cli.usage",
        failure: Failure::Usage,
        when: "Missing --scene or --at, unknown or duplicate flag, or wrong --out extension.",
    },
    ErrorDoc {
        code: "cli.no_file",
        failure: Failure::NotFound,
        when: "The --time file does not exist (exit 3) or cannot be read (exit 5).",
    },
    ErrorDoc {
        code: "scene.missing",
        failure: Failure::NotFound,
        when: "The --scene file does not exist.",
    },
    ErrorDoc {
        code: "scene.unknown_key",
        failure: Failure::Refused,
        when: "The scene JSON contains an unknown key.",
    },
    ErrorDoc {
        code: "scene.unknown_name",
        failure: Failure::NotFound,
        when: "An object refers to a look or name that is not defined in the scene.",
    },
    ErrorDoc {
        code: "quality.unknown",
        failure: Failure::Usage,
        when: "The --quality name is not a known preset.",
    },
    ErrorDoc {
        code: "clock.outside",
        failure: Failure::NotFound,
        when: "The requested --at frame lies outside 0f..end.",
    },
    ErrorDoc {
        code: "clock.unknown_strike",
        failure: Failure::NotFound,
        when: "The strike name in --at is not in the time file.",
    },
    ErrorDoc {
        code: "clock.bad_time",
        failure: Failure::Refused,
        when: "The --at value is not a valid frame, number, or strike expression.",
    },
    ErrorDoc {
        code: "shader.compile",
        failure: Failure::Engine,
        when: "A film Slang shader failed to compile; error carries file and line.",
    },
    ErrorDoc {
        code: "check.frame_nan_or_inf",
        failure: Failure::Refused,
        when: "Rendered pixels contain NaN or infinity; no output file is written.",
    },
    ErrorDoc {
        code: "output.io_error",
        failure: Failure::Engine,
        when: "The output file path cannot be created or written.",
    },
];

/// Built-in commands outside `commands/` (`frame` now; `guide` and `help` are added next).
const CORE_COMMANDS: &[Command] = &[Command {
    path: &["frame"],
    topic: "looking",
    summary: "Render one checked frame from a scene and write a PNG or EXR file.",
    usage: "rendom frame --scene FILE --at 20f|1.5|box.hit+0.2 [--time FILE] [--quality NAME] [--out FILE]",
    args: FRAME_ARGS,
    example: Example {
        command: "rendom frame --scene tests/fixtures/first/scene.json --at 22f --out out/first.png",
        needs_gpu: true,
        expect: "JSON envelope with ok=true, data.file, data.frame=22, data.size, data.passes, and data.check.verdict=\"pass\".",
    },
    errors: FRAME_ERRORS,
    next: "Inspect the rendered image at data.file, or render another moment with --at.",
    needs_gpu: true,
    run: Action::Json(run_frame),
}];

/// Every registered command in the CLI, in display order.
pub fn all() -> Vec<&'static Command> {
    let mut commands = Vec::new();
    commands.extend(CORE_COMMANDS.iter());
    for group in crate::commands::GROUPS {
        commands.extend(group.iter());
    }
    commands
}

/// Finds the command whose `path` is the longest matching prefix of `words`.
/// Returns the command and the remaining arguments after its `path`.
pub fn find<'a>(words: &'a [String]) -> Option<(&'static Command, &'a [String])> {
    let mut best: Option<&'static Command> = None;
    for cmd in all() {
        let len = cmd.path.len();
        if len == 0 || words.len() < len {
            continue;
        }
        let matches = cmd
            .path
            .iter()
            .zip(words.iter())
            .all(|(expected, got)| *expected == got.as_str());
        if matches && best.is_none_or(|prev| len > prev.path.len()) {
            best = Some(cmd);
        }
    }
    best.map(|cmd| (cmd, &words[cmd.path.len()..]))
}

/// Finds a command by its exact word path (e.g. `&["scene", "show"]`).
#[allow(dead_code)]
pub fn by_name(path: &[&str]) -> Option<&'static Command> {
    all().into_iter().find(|cmd| cmd.path == path)
}

/// Lists all commands whose path starts with `prefix` (e.g. `&["scene"]`).
#[allow(dead_code)]
pub fn under(prefix: &[&str]) -> Vec<&'static Command> {
    all()
        .into_iter()
        .filter(|cmd| cmd.path.starts_with(prefix))
        .collect()
}

/// Returns up to `limit` registered command names nearest to `asked` by edit distance.
pub fn nearest(asked: &str, limit: usize) -> Vec<String> {
    let query = asked.trim().to_ascii_lowercase();
    let mut ranked: Vec<(usize, String)> = all()
        .into_iter()
        .map(|cmd| {
            let name = cmd.name();
            (edit_distance(&name, &query), name)
        })
        .collect();
    ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    ranked.into_iter().take(limit).map(|(_, name)| name).collect()
}

/// Levenshtein edit distance between two ASCII/UTF-8 strings (by characters).
pub fn edit_distance(a: &str, b: &str) -> usize {
    let b_chars: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b_chars.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut corner = row[0];
        row[0] = i + 1;
        for (j, &cb) in b_chars.iter().enumerate() {
            let prev = row[j + 1];
            let cost = usize::from(ca != cb);
            row[j + 1] = (corner + cost).min(prev + 1).min(row[j] + 1);
            corner = prev;
        }
    }
    row[b_chars.len()]
}

/// Builds the standard error envelope for an unrecognized command, suggesting the nearest names.
pub fn unknown(words: &[String]) -> Envelope {
    let clean: Vec<&str> = words
        .iter()
        .map(String::as_str)
        .filter(|w| *w != "--json")
        .collect();
    let command = clean.join(" ");
    let candidates = nearest(&command, 3);
    let message = if command.is_empty() {
        "no command given".to_owned()
    } else {
        format!("no command \"{command}\"")
    };
    let next = if candidates.is_empty() {
        "no commands registered".to_owned()
    } else {
        format!("nearest commands: {}", candidates.join(", "))
    };
    Envelope {
        command,
        result: Err(Error::new(
            Failure::Usage,
            "cli.unknown_command",
            message,
            next,
        )),
    }
}

/// Validates metadata completeness for every registered command.
/// Returns a list of human-readable problems; empty means every command is valid.
#[cfg(test)]
pub fn check_all() -> Vec<String> {
    use std::collections::BTreeSet;

    let mut problems = Vec::new();
    let mut seen_paths = BTreeSet::new();

    for cmd in all() {
        let name = cmd.name();
        if cmd.path.is_empty() {
            problems.push("command has empty path".into());
            continue;
        }
        for word in cmd.path {
            let ok = !word.is_empty()
                && word
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_');
            if !ok {
                problems.push(format!("command \"{name}\": invalid path word \"{word}\""));
            }
        }
        if !seen_paths.insert(name.clone()) {
            problems.push(format!("duplicate command \"{name}\""));
        }
        if cmd.topic.trim().is_empty() {
            problems.push(format!("command \"{name}\": empty topic"));
        }
        if cmd.summary.trim().is_empty() {
            problems.push(format!("command \"{name}\": empty summary"));
        }
        let prefix = format!("rendom {name}");
        if !cmd.usage.starts_with(&prefix) {
            problems.push(format!(
                "command \"{name}\": usage must start with \"{prefix}\""
            ));
        }
        let mut arg_names = BTreeSet::new();
        for arg in cmd.args {
            if arg.name.trim().is_empty() {
                problems.push(format!("command \"{name}\": arg with empty name"));
            }
            if !arg_names.insert(arg.name) {
                problems.push(format!("command \"{name}\": duplicate arg \"{}\"", arg.name));
            }
            if arg.unit.trim().is_empty() {
                problems.push(format!("command \"{name}\": arg \"{}\" has empty unit", arg.name));
            }
            if arg.default.trim().is_empty() {
                problems.push(format!(
                    "command \"{name}\": arg \"{}\" has empty default",
                    arg.name
                ));
            }
            if arg.about.trim().is_empty() {
                problems.push(format!(
                    "command \"{name}\": arg \"{}\" has empty about",
                    arg.name
                ));
            }
        }
        // Every --flag mentioned in usage must be documented in args.
        for token in cmd.usage.split_whitespace() {
            let flag = token.trim_matches(|c| c == '[' || c == ']' || c == ',');
            if flag.starts_with("--") && !arg_names.contains(flag) {
                problems.push(format!(
                    "command \"{name}\": flag \"{flag}\" in usage is missing from args"
                ));
            }
        }
        if !cmd.example.command.starts_with(&prefix) {
            problems.push(format!(
                "command \"{name}\": example must start with \"{prefix}\""
            ));
        }
        if cmd.example.expect.trim().is_empty() {
            problems.push(format!("command \"{name}\": example has empty expect"));
        }
        if cmd.errors.is_empty() {
            problems.push(format!("command \"{name}\": errors list is empty"));
        }
        for err in cmd.errors {
            let code_ok = err.code.contains('.')
                && err
                    .code
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'.');
            if !code_ok {
                problems.push(format!(
                    "command \"{name}\": invalid error code \"{}\"",
                    err.code
                ));
            }
            if err.when.trim().is_empty() {
                problems.push(format!(
                    "command \"{name}\": error \"{}\" has empty when",
                    err.code
                ));
            }
        }
        if cmd.next.trim().is_empty() {
            problems.push(format!("command \"{name}\": empty next step"));
        }
    }

    problems
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_registered_command_has_complete_metadata() {
        let problems = check_all();
        assert!(problems.is_empty(), "command table issues:\n{}", problems.join("\n"));
    }

    #[test]
    fn frame_is_registered_and_matches_longest_prefix() {
        let words = vec!["frame".into(), "--scene".into(), "s.json".into()];
        let (cmd, rest) = find(&words).expect("frame must match");
        assert_eq!(cmd.path, &["frame"]);
        assert_eq!(rest, &["--scene", "s.json"]);
        assert!(by_name(&["frame"]).is_some());
        assert_eq!(under(&["frame"]).len(), 1);
    }

    #[test]
    fn unknown_command_suggests_nearest_and_exits_2() {
        let words = vec!["fram".into(), "--json".into()];
        let env = unknown(&words);
        assert_eq!(env.exit_code(), 2);
        assert_eq!(env.command, "fram");
        let err = env.result.unwrap_err();
        assert_eq!(err.code, "cli.unknown_command");
        assert!(err.next.contains("frame"), "next: {}", err.next);
    }
}
