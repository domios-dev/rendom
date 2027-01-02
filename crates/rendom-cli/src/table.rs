//! The single table of CLI commands.
//!
//! Dispatch (`main.rs`), `rendom help <command>`, `rendom <command> --help`, `rendom guide`,
//! and completeness tests all read from this table. Operational commands live in `commands/`,
//! one file per noun, and register their static command slices in `commands::GROUPS`.

use rendom_core::{Envelope, Error, Failure};
use rendom_render::Quality;

/// How a command writes its answer to standard output.
pub enum Output {
    /// One JSON envelope on stdout (all operational commands, and guide/help with `--json`).
    Json(Envelope),
    /// Plain readable text on stdout (guide and help without `--json`), with a process exit code.
    Text { text: String, exit: i32 },
    /// Command already wrote its own JSON-lines stream to stdout; exit with this status code.
    Streamed(i32),
}

/// Entry point of a command.
#[derive(Clone, Copy)]
pub enum Action {
    /// Operational command: receives arguments after `Command::path` and returns one JSON envelope.
    Json(fn(&[String]) -> Envelope),
    /// Manual or help command: receives arguments after `Command::path` (with `--json` removed)
    /// and whether `--json` was asked for.
    TextOrJson(fn(&[String], bool) -> Output),
    /// Long-lived JSON-lines command that writes directly to stdout and returns its process exit code.
    Stream(fn(&[String]) -> i32),
}

/// One positional argument or `--flag` of a command.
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
        required: false,
        unit: "path",
        default: "scene.json in this folder",
        about: "Scene JSON (rendom.scene/1). Repeat to draw several scenes at every --at in one GPU start.",
    },
    Arg {
        name: "--at",
        value: "TIME",
        required: true,
        unit: "frame (20f), seconds (1.5), or strike (box.hit+0.2)",
        default: "none (required)",
        about: "Moment to draw (first frame at or after). Repeat or comma-separate: --at 1.2,4.8.",
    },
    Arg {
        name: "--time",
        value: "FILE",
        required: false,
        unit: "path",
        default: "clock.json beside --scene, else time.json there",
        about: "Film time file (clock.json or time.json): frame rate, end tick, named strikes.",
    },
    Arg {
        name: "--quality",
        value: "NAME",
        required: false,
        unit: "quality preset name",
        default: Quality::DEFAULT,
        about: "Quality preset (see `rendom guide list qualities`).",
    },
    Arg {
        name: "--view",
        value: "NAME",
        required: false,
        unit: "view name",
        default: "film",
        about: "Film, clay, wire, depth, normals, light, hidden or mirrors.",
    },
    Arg {
        name: "--samples",
        value: "N",
        required: false,
        unit: "count (>= 1)",
        default: "from --quality",
        about: "Override samples per pixel.",
    },
    Arg {
        name: "--out",
        value: "FILE",
        required: false,
        unit: "path (.png)",
        default: "out/f_NNNNN.png",
        about: "Output path (creates parents; extension must match quality). Supports {frame} (5 zero-padded digits, e.g. 00377) and {scene} (quote in shells); multiple scenes default to out/SCENE_NNNNN.png.",
    },
    Arg {
        name: "--linear",
        value: "FILE",
        required: false,
        unit: "path (.exr)",
        default: "none (off)",
        about: "Also write linear half-float OpenEXR before tone curve and grain (supports {frame}, {scene}).",
    },
    Arg {
        name: "--json",
        value: "",
        required: false,
        unit: "switch",
        default: "always on",
        about: "Always prints one JSON envelope.",
    },
];

pub(crate) const FRAME_ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "table.stale",
        failure: Failure::Refused,
        when: "Object script, parameters, or size changed since its table was built; answer names rebuild command.",
    },
    ErrorDoc {
        code: "place.twice",
        failure: Failure::Refused,
        when: "Two keys fix one axis of an object; error names file and line.",
    },
    ErrorDoc {
        code: "part.box",
        failure: Failure::Refused,
        when: "Part members do not fill the object's size.",
    },
    ErrorDoc {
        code: "cli.usage",
        failure: Failure::Usage,
        when: "Missing --at, unknown/duplicate flag, wrong --out extension, duplicate moment, or colliding output path.",
    },
    ErrorDoc {
        code: "cli.no_file",
        failure: Failure::NotFound,
        when: "The --time file is missing (exit 3) or unreadable (exit 5).",
    },
    ErrorDoc {
        code: "scene.missing",
        failure: Failure::NotFound,
        when: "The --scene file does not exist.",
    },
    ErrorDoc {
        code: "scene.unknown_key",
        failure: Failure::Refused,
        when: "Unknown key in scene JSON.",
    },
    ErrorDoc {
        code: "scene.unknown_name",
        failure: Failure::NotFound,
        when: "Object refers to an undefined look or name.",
    },
    ErrorDoc {
        code: "quality.unknown",
        failure: Failure::Usage,
        when: "Unknown --quality preset.",
    },
    ErrorDoc {
        code: "clock.outside",
        failure: Failure::NotFound,
        when: "Requested --at lies outside 0f..end.",
    },
    ErrorDoc {
        code: "clock.unknown_strike",
        failure: Failure::NotFound,
        when: "Strike name in --at is not in the time file.",
    },
    ErrorDoc {
        code: "clock.bad_time",
        failure: Failure::Refused,
        when: "Invalid --at frame, number, or strike expression.",
    },
    ErrorDoc {
        code: "look.unknown_kind",
        failure: Failure::NotFound,
        when: "Unknown look kind (see `rendom guide list materials`).",
    },
    ErrorDoc {
        code: "look.unknown_value",
        failure: Failure::NotFound,
        when: "Unknown look knob.",
    },
    ErrorDoc {
        code: "look.wrong_form",
        failure: Failure::Refused,
        when: "Look knob got wrong float count (1 vs 3).",
    },
    ErrorDoc {
        code: "look.outside_range",
        failure: Failure::Refused,
        when: "Look knob value out of range.",
    },
    ErrorDoc {
        code: "look.surface",
        failure: Failure::Refused,
        when: "material.film lacks `surface`, or another kind sets it.",
    },
    ErrorDoc {
        code: "look.twice",
        failure: Failure::Refused,
        when: "Duplicate singleton look (light.key, light.rim, light.sky, light.moon, air.fog, picture.finish).",
    },
    ErrorDoc {
        code: "speed.overruled",
        failure: Failure::Refused,
        when: "Warning: `speed: exact` disables finish values set in the scene.",
    },
    ErrorDoc {
        code: "look.no_material",
        failure: Failure::Refused,
        when: "Object look kind does not start with `material.`.",
    },
    ErrorDoc {
        code: "render.no_shader",
        failure: Failure::NotFound,
        when: "Named film shader missing beside scene.json.",
    },
    ErrorDoc {
        code: "shader.compile",
        failure: Failure::Engine,
        when: "Film Slang shader compile error (carries file and line).",
    },
    ErrorDoc {
        code: "check.frame_nan_or_inf",
        failure: Failure::Refused,
        when: "Pixels contain NaN or infinity; nothing written.",
    },
    ErrorDoc {
        code: "output.io_error",
        failure: Failure::Engine,
        when: "Cannot create or write output file.",
    },
];

const GUIDE_ARGS: &[Arg] = &[
    Arg {
        name: "[section|topic]",
        value: "",
        required: false,
        unit: "section or topic name",
        default: "section contents",
        about: "Section to list in reading order, or topic to read (run `rendom guide` for sections).",
    },
    Arg {
        name: "--picture",
        value: "[FILE]",
        required: false,
        unit: "path (.png)",
        default: "<topic>.png",
        about: "Write the topic's embedded example PNG to disk and print its file name.",
    },
    Arg {
        name: "--json",
        value: "",
        required: false,
        unit: "switch",
        default: "off (plain text)",
        about: "Return one JSON envelope on stdout instead of plain text.",
    },
];

const GUIDE_ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "cli.usage",
        failure: Failure::Usage,
        when: "Unknown flag, --picture on a section, or more than one section/topic argument.",
    },
    ErrorDoc {
        code: "cli.unknown_topic",
        failure: Failure::NotFound,
        when: "Section or topic name does not exist; answer suggests the nearest names.",
    },
];

const GUIDE_FIND_ARGS: &[Arg] = &[
    Arg {
        name: "<words...>",
        value: "",
        required: true,
        unit: "search words",
        default: "none (required)",
        about: "Words to search across guide pages, commands, keys, and error codes.",
    },
    Arg {
        name: "--limit",
        value: "N",
        required: false,
        unit: "count (1..20)",
        default: "8",
        about: "Maximum number of matches to return.",
    },
    Arg {
        name: "--json",
        value: "",
        required: false,
        unit: "switch",
        default: "off (plain text)",
        about: "Return one JSON envelope on stdout instead of plain text.",
    },
];

const GUIDE_FIND_ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "cli.usage",
        failure: Failure::Usage,
        when: "Missing search words, invalid --limit, or unknown flag.",
    },
];

const GUIDE_LIST_ARGS: &[Arg] = &[
    Arg {
        name: "[kind]",
        value: "",
        required: false,
        unit: "list kind name",
        default: "all list kinds",
        about: "List from code: commands, operators, materials, presets, pictures, tables, stones, shapes, classes, qualities, or errors.",
    },
    Arg {
        name: "[name]",
        value: "",
        required: false,
        unit: "item name",
        default: "all items (one line each)",
        about: "Optional item name for detailed knobs or fields (for example `material.plain` or `tower`).",
    },
    Arg {
        name: "--json",
        value: "",
        required: false,
        unit: "switch",
        default: "off (plain text)",
        about: "Return one JSON envelope on stdout instead of plain text.",
    },
];

const GUIDE_LIST_ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "cli.usage",
        failure: Failure::Usage,
        when: "Unknown flag or more than two positional arguments.",
    },
    ErrorDoc {
        code: "cli.unknown_list",
        failure: Failure::NotFound,
        when: "List kind does not exist; answer suggests the nearest list kinds.",
    },
    ErrorDoc {
        code: "cli.unknown_item",
        failure: Failure::NotFound,
        when: "Requested item name does not exist in that list; answer suggests the nearest names.",
    },
];

const HELP_ARGS: &[Arg] = &[
    Arg {
        name: "[section|command]",
        value: "",
        required: false,
        unit: "section or command name",
        default: "commands grouped by section",
        about: "Section to list (`watching`, `output`) or command to inspect (`frame`, `scene set`).",
    },
    Arg {
        name: "--json",
        value: "",
        required: false,
        unit: "switch",
        default: "off (plain text)",
        about: "Return one JSON envelope on stdout instead of plain text.",
    },
];

const HELP_ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "cli.usage",
        failure: Failure::Usage,
        when: "Unknown flag passed to rendom help.",
    },
    ErrorDoc {
        code: "cli.unknown_command",
        failure: Failure::NotFound,
        when: "Command name does not exist; answer suggests the nearest command names.",
    },
];

/// Built-in commands outside `commands/` (`frame`, `guide`, `guide list`, `help`).
const CORE_COMMANDS: &[Command] = &[
    Command {
        path: &["frame"],
        topic: "looking",
        summary: "Render checked PNGs, one or several.",
        usage: "rendom frame [--scene FILE]... --at 20f|1.5|box.hit+0.2[,...] [--time FILE] [--quality NAME] [--view NAME] [--samples N] [--out FILE] [--linear FILE]",
        args: FRAME_ARGS,
        example: Example {
            command: "rendom frame --scene scene.json --at 0f --out out/still.png",
            needs_gpu: true,
            expect: "JSON with data.file, data.frame, data.size, data.passes, and data.check.verdict=\"pass\".",
        },
        errors: FRAME_ERRORS,
        next: "Inspect data.file (or data.frames for multiple --at/--scene); render clips with rendom render.",
        needs_gpu: true,
        run: Action::Json(run_frame),
    },
    Command {
        path: &["guide"],
        topic: "start",
        summary: "Show section contents, list a section, read a topic, or write its picture.",
        usage: "rendom guide [section|topic] [--picture [FILE]] [--json]",
        args: GUIDE_ARGS,
        example: Example {
            command: "rendom guide start",
            needs_gpu: false,
            expect: "Plain text guide showing how to create a film folder, add a tower, and draw a still.",
        },
        errors: GUIDE_ERRORS,
        next: "Follow the topic instructions, search with `rendom guide find`, or inspect `rendom guide list`.",
        needs_gpu: false,
        run: Action::TextOrJson(crate::guide::run_guide),
    },
    Command {
        path: &["guide", "find"],
        topic: "start",
        summary: "Search guide pages, commands, engine keys, and error codes.",
        usage: "rendom guide find <words...> [--limit N] [--json]",
        args: GUIDE_FIND_ARGS,
        example: Example {
            command: "rendom guide find bevel",
            needs_gpu: false,
            expect: "Ranked matches with topic, one-line summary, and read-on command.",
        },
        errors: GUIDE_FIND_ERRORS,
        next: "Run the read-on command printed after `->`.",
        needs_gpu: false,
        run: Action::TextOrJson(crate::guide_find::run_find),
    },
    Command {
        path: &["guide", "list"],
        topic: "start",
        summary: "List live engine choices; a name gives its details.",
        usage: "rendom guide list [kind] [name] [--json]",
        args: GUIDE_LIST_ARGS,
        example: Example {
            command: "rendom guide list operators --json",
            needs_gpu: false,
            expect: "JSON envelope with ok=true, command=\"guide list\", data.kind=\"operators\", and data.items array.",
        },
        errors: GUIDE_LIST_ERRORS,
        next: "Use listed names directly in scene.json or CLI flags.",
        needs_gpu: false,
        run: Action::TextOrJson(crate::guide::run_list),
    },
    Command {
        path: &["help"],
        topic: "start",
        summary: "List commands by section, or show arguments, example, and errors for one command.",
        usage: "rendom help [section|command] [--json]",
        args: HELP_ARGS,
        example: Example {
            command: "rendom help frame",
            needs_gpu: false,
            expect: "Plain text reference for rendom frame with USAGE, ARGUMENTS, EXAMPLE, ERRORS, and NEXT.",
        },
        errors: HELP_ERRORS,
        next: "Run the command shown in USAGE or read its guide topic.",
        needs_gpu: false,
        run: Action::TextOrJson(crate::guide::run_help),
    },
];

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
pub fn by_name(path: &[&str]) -> Option<&'static Command> {
    all().into_iter().find(|cmd| cmd.path == path)
}

/// Lists all commands whose path starts with `prefix` (e.g. `&["scene"]`).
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

/// Levenshtein edit distance between two UTF-8 strings (by characters).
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
    // Of a noun that exists all its verbs are said: the nearest word is seldom the one meant.
    let noun = clean.first().copied().unwrap_or_default();
    let verbs: Vec<String> = all()
        .into_iter()
        .filter(|one| one.path.len() > 1 && one.path[0] == noun)
        .map(|one| one.path[1..].join(" "))
        .collect();
    let next = if verbs.len() > 1 {
        format!("rendom help {noun}; {noun} knows: {}", verbs.join(", "))
    } else if candidates.is_empty() {
        "run `rendom guide`".to_owned()
    } else {
        format!(
            "nearest commands: {}; run `rendom guide` for overview",
            candidates.join(", ")
        )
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

/// Validates metadata completeness for any slice of commands.
/// Returns human-readable problems; empty means every command passes.
#[cfg(test)]
pub fn check_commands(commands: &[&Command]) -> Vec<String> {
    use std::collections::BTreeSet;

    let mut problems = Vec::new();
    let mut seen_paths = BTreeSet::new();

    for &cmd in commands {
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
        if !crate::guide::TOPICS.iter().any(|t| t.name == cmd.topic) {
            problems.push(format!(
                "command \"{name}\": unknown topic \"{}\"",
                cmd.topic
            ));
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
                problems.push(format!(
                    "command \"{name}\": arg \"{}\" has empty unit",
                    arg.name
                ));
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
        let list = all();
        let problems = check_commands(&list);
        assert!(
            problems.is_empty(),
            "command table issues:\n{}",
            problems.join("\n")
        );
    }

    #[test]
    fn incomplete_command_is_caught_by_check_commands() {
        let incomplete = Command {
            path: &["broken"],
            topic: "nonexistent_topic",
            summary: "",
            usage: "rendom broken --mystery VAL",
            args: &[Arg {
                name: "--other",
                value: "X",
                required: false,
                unit: "",
                default: "",
                about: "",
            }],
            example: Example {
                command: "wrong",
                needs_gpu: false,
                expect: "",
            },
            errors: &[],
            next: "",
            needs_gpu: false,
            run: Action::Json(run_frame),
        };
        let problems = check_commands(&[&incomplete]);
        assert!(problems.iter().any(|p| p.contains("unknown topic")));
        assert!(problems.iter().any(|p| p.contains("empty summary")));
        assert!(problems.iter().any(|p| p.contains("empty unit")));
        assert!(problems.iter().any(|p| p.contains("empty default")));
        assert!(problems.iter().any(|p| p.contains("--mystery")));
        assert!(problems.iter().any(|p| p.contains("example must start")));
        assert!(problems.iter().any(|p| p.contains("errors list is empty")));
        assert!(problems.iter().any(|p| p.contains("empty next step")));
    }

    #[test]
    fn frame_and_guide_list_match_longest_prefix() {
        let words = vec!["frame".into(), "--scene".into(), "s.json".into()];
        let (cmd, rest) = find(&words).expect("frame must match");
        assert_eq!(cmd.path, &["frame"]);
        assert_eq!(rest, &["--scene", "s.json"]);

        let list_words = vec!["guide".into(), "list".into(), "operators".into()];
        let (cmd, rest) = find(&list_words).expect("guide list must match");
        assert_eq!(cmd.path, &["guide", "list"]);
        assert_eq!(rest, &["operators"]);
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
