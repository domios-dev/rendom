//! The built-in manual for AI agents: `rendom`, `rendom guide`, `rendom guide list`, and `rendom help`.
//!
//! Plain readable text on stdout by default (no ANSI colour codes), and the standard JSON
//! `Envelope` when `--json` is passed. Live lists are generated directly from the engine crates.

use crate::table::{self, Command, Output, edit_distance};
use rendom_core::{Envelope, Error, Failure};
use rendom_layout::CLASSES;
use rendom_motion::evaluate::engine_operators;
use rendom_motion::operator::ParameterKind;
use rendom_render::{FileFormat, Quality};
use rendom_shading::params::{Kind as ParamKind, Look, ParamSet};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

/// One manual topic compiled into the binary from `docs/guide/<name>.md`.
pub struct Topic {
    pub name: &'static str,
    pub summary: &'static str,
    pub markdown: &'static str,
}

/// All manual topics, in reading order.
pub const TOPICS: &[Topic] = &[
    Topic {
        name: "start",
        summary: "Minimal 3-object scene, time.json, and your first still",
        markdown: include_str!("../../../docs/guide/start.md"),
    },
    Topic {
        name: "scene",
        summary: "Scene JSON schema (rendom.scene/1), build kinds, external tables",
        markdown: include_str!("../../../docs/guide/scene.md"),
    },
    Topic {
        name: "sizes",
        summary: "Metres, full box sizes, size classes, model scale",
        markdown: include_str!("../../../docs/guide/sizes.md"),
    },
    Topic {
        name: "places",
        summary: "Axes (X right, +Y forward, Z up), box middle, stacking, yaw",
        markdown: include_str!("../../../docs/guide/places.md"),
    },
    Topic {
        name: "camera",
        summary: "Shots, camera keyframes, lens, shift, easing, framing",
        markdown: include_str!("../../../docs/guide/camera.md"),
    },
    Topic {
        name: "time",
        summary: "Ticks (48,000/s), time.json, strikes, --at forms, tracks",
        markdown: include_str!("../../../docs/guide/time.md"),
    },
    Topic {
        name: "motions",
        summary: "Pure-time operators, operator graphs, piece attributes",
        markdown: include_str!("../../../docs/guide/motions.md"),
    },
    Topic {
        name: "materials",
        summary: "Materials and light (looks, linear colour, light.key, patterns)",
        markdown: include_str!("../../../docs/guide/materials.md"),
    },
    Topic {
        name: "shaders",
        summary: "Film Slang shaders (distance, surface, light, air) and film operators",
        markdown: include_str!("../../../docs/guide/shaders.md"),
    },
    Topic {
        name: "looking",
        summary: "Rendering checked stills, reading pass timings and stderr logs",
        markdown: include_str!("../../../docs/guide/looking.md"),
    },
    Topic {
        name: "rendering",
        summary: "Qualities, five-field rule, output formats, atomic checks",
        markdown: include_str!("../../../docs/guide/rendering.md"),
    },
    Topic {
        name: "errors",
        summary: "JSON envelopes, exit codes (0, 2..6), error structure",
        markdown: include_str!("../../../docs/guide/errors.md"),
    },
];

/// One live list kind for `rendom guide list <kind>`.
pub struct ListKind {
    pub name: &'static str,
    pub summary: &'static str,
}

/// All live list kinds, each derived directly from engine code.
pub const LIST_KINDS: &[ListKind] = &[
    ListKind {
        name: "commands",
        summary: "Every CLI command registered in this binary",
    },
    ListKind {
        name: "operators",
        summary: "Built-in motion operators, parameters, and required columns (rendom-motion)",
    },
    ListKind {
        name: "materials",
        summary: "Look kinds in rendom frame and shader material parameters (rendom-shading)",
    },
    ListKind {
        name: "classes",
        summary: "Real-world size classes and allowed metre ranges (rendom-layout)",
    },
    ListKind {
        name: "qualities",
        summary: "Render quality presets: resolution, samples, file format (rendom-render)",
    },
    ListKind {
        name: "errors",
        summary: "Documented error codes, exit codes, and commands",
    },
];

/// Built-in CLI errors from dispatch and the guide itself (included in `guide list errors`).
const EXTRA_ERRORS: &[(&str, Failure, &str, &str)] = &[
    (
        "cli.unknown_command",
        Failure::Usage,
        "rendom / rendom help",
        "Unknown command name (exit 2 on dispatch, exit 3 in rendom help).",
    ),
    (
        "cli.unknown_topic",
        Failure::NotFound,
        "rendom guide",
        "Unknown guide topic name; answer lists the nearest topic names.",
    ),
    (
        "cli.unknown_list",
        Failure::NotFound,
        "rendom guide list",
        "Unknown list kind; answer lists the nearest list kinds.",
    ),
];

/// Renders the one-screen overview for `rendom`, `rendom --help`, and `rendom guide`.
pub fn overview(json_mode: bool) -> Output {
    let commands = table::all();
    let mut text = String::new();
    writeln!(
        text,
        "RENDOM - offline art film engine (metres, Z up, 48,000 ticks/s)"
    )
    .ok();
    writeln!(text).ok();
    writeln!(text, "AVAILABLE TODAY").ok();
    if commands.len() <= 10 {
        for cmd in &commands {
            let gpu = if cmd.needs_gpu { " [GPU]" } else { "" };
            writeln!(text, "  rendom {:<12} {}{}", cmd.name(), cmd.summary, gpu).ok();
        }
    } else {
        let mut grouped: BTreeMap<&str, Vec<String>> = BTreeMap::new();
        for cmd in &commands {
            let noun = cmd.path[0];
            let rest = if cmd.path.len() > 1 {
                cmd.path[1..].join(" ")
            } else {
                "(run)".to_owned()
            };
            grouped.entry(noun).or_default().push(rest);
        }
        for (noun, verbs) in grouped {
            writeln!(text, "  rendom {:<12} {}", noun, verbs.join(", ")).ok();
        }
    }
    writeln!(text).ok();
    writeln!(text, "STEPS OF WORK").ok();
    writeln!(
        text,
        "  1. Write scene.json + time.json (start with `rendom guide start`)."
    )
    .ok();
    writeln!(
        text,
        "  2. Set sizes and places in metres (`rendom guide sizes`, `rendom guide places`)."
    )
    .ok();
    writeln!(
        text,
        "  3. Frame the shot (`rendom guide camera`) and times (`rendom guide time`)."
    )
    .ok();
    writeln!(
        text,
        "  4. Render a checked still: `rendom frame --scene scene.json --at 0f --out out/a.png`."
    )
    .ok();
    writeln!(
        text,
        "  5. Edit scene.json, render again, and check errors (`rendom guide errors`)."
    )
    .ok();
    writeln!(text).ok();
    writeln!(text, "TOPICS (run `rendom guide <topic>`)").ok();
    for topic in TOPICS {
        writeln!(text, "  {:<12} {}", topic.name, topic.summary).ok();
    }
    writeln!(text).ok();
    let list_names: Vec<&str> = LIST_KINDS.iter().map(|k| k.name).collect();
    writeln!(
        text,
        "LIVE LISTS (run `rendom guide list <kind>`): {}",
        list_names.join(", ")
    )
    .ok();
    writeln!(
        text,
        "HELP: `rendom help <command>` or `rendom <command> --help` (add `--json` for JSON)."
    )
    .ok();

    if !json_mode {
        return Output::Text { text, exit: 0 };
    }

    let cmd_json: Vec<Value> = commands
        .iter()
        .map(|c| {
            json!({
                "name": c.name(),
                "topic": c.topic,
                "summary": c.summary,
                "usage": c.usage,
                "needs_gpu": c.needs_gpu,
            })
        })
        .collect();
    let topics_json: Vec<Value> = TOPICS
        .iter()
        .map(|t| json!({"name": t.name, "summary": t.summary}))
        .collect();
    let lists_json: Vec<Value> = LIST_KINDS
        .iter()
        .map(|k| json!({"name": k.name, "summary": k.summary}))
        .collect();
    let data = json!({
        "topic": "overview",
        "commands": cmd_json,
        "topics": topics_json,
        "lists": lists_json,
        "text": text,
    });
    let next = vec![
        "rendom guide start".into(),
        "rendom help frame".into(),
        "rendom guide list operators".into(),
    ];
    Output::Json(Envelope {
        command: "guide".into(),
        result: Ok((data, next)),
    })
}

/// Entry point for `rendom guide [topic]`.
pub fn run_guide(args: &[String], json_mode: bool) -> Output {
    if args.is_empty() {
        return overview(json_mode);
    }
    if let Some(flag) = args.iter().find(|a| a.starts_with('-')) {
        return error_output(
            "guide",
            Error::new(
                Failure::Usage,
                "cli.usage",
                format!("unknown flag \"{flag}\" for rendom guide"),
                "use `rendom guide [topic] [--json]`",
            ),
            json_mode,
        );
    }
    if args.len() > 1 {
        return error_output(
            "guide",
            Error::new(
                Failure::Usage,
                "cli.usage",
                format!("expected one topic name, got \"{}\"", args.join(" ")),
                "use `rendom guide <topic>` or `rendom guide list <kind>`",
            ),
            json_mode,
        );
    }
    let asked = &args[0];
    let Some(topic) = TOPICS.iter().find(|t| t.name == asked.as_str()) else {
        let near = nearest_from(
            asked,
            TOPICS.iter().map(|t| t.name),
            3,
        );
        return error_output(
            "guide",
            Error::new(
                Failure::NotFound,
                "cli.unknown_topic",
                format!("no guide topic \"{asked}\""),
                format!(
                    "nearest topics: {}; run `rendom guide` for all topics",
                    near.join(", ")
                ),
            ),
            json_mode,
        );
    };

    let mut rendered = render_markdown(topic.markdown);
    let related: Vec<&'static Command> = table::all()
        .into_iter()
        .filter(|c| c.topic == topic.name)
        .collect();
    if !related.is_empty() {
        writeln!(rendered).ok();
        writeln!(rendered, "## Commands in this topic").ok();
        writeln!(rendered).ok();
        for cmd in &related {
            writeln!(rendered, "- `rendom {}`: {}", cmd.name(), cmd.summary).ok();
        }
    }

    if !json_mode {
        return Output::Text {
            text: rendered,
            exit: 0,
        };
    }

    let commands_json: Vec<String> = related.iter().map(|c| c.name()).collect();
    let data = json!({
        "topic": topic.name,
        "summary": topic.summary,
        "commands": commands_json,
        "text": rendered,
    });
    Output::Json(Envelope {
        command: "guide".into(),
        result: Ok((data, vec!["rendom guide".into()])),
    })
}

/// Entry point for `rendom guide list [kind]`.
pub fn run_list(args: &[String], json_mode: bool) -> Output {
    if let Some(flag) = args.iter().find(|a| a.starts_with('-')) {
        return error_output(
            "guide list",
            Error::new(
                Failure::Usage,
                "cli.usage",
                format!("unknown flag \"{flag}\" for rendom guide list"),
                "use `rendom guide list <kind> [--json]`",
            ),
            json_mode,
        );
    }
    if args.is_empty() {
        let mut text = String::new();
        writeln!(text, "LIVE LISTS (run `rendom guide list <kind>`)").ok();
        writeln!(text).ok();
        for kind in LIST_KINDS {
            writeln!(text, "  {:<12} {}", kind.name, kind.summary).ok();
        }
        if !json_mode {
            return Output::Text { text, exit: 0 };
        }
        let items: Vec<Value> = LIST_KINDS
            .iter()
            .map(|k| json!({"name": k.name, "summary": k.summary}))
            .collect();
        return Output::Json(Envelope {
            command: "guide list".into(),
            result: Ok((
                json!({"kind": "lists", "items": items, "text": text}),
                vec!["rendom guide list operators".into()],
            )),
        });
    }
    if args.len() > 1 {
        return error_output(
            "guide list",
            Error::new(
                Failure::Usage,
                "cli.usage",
                format!("expected one list kind, got \"{}\"", args.join(" ")),
                "use `rendom guide list <kind>`",
            ),
            json_mode,
        );
    }

    let asked = args[0].as_str();
    let (text, items, next) = match asked {
        "commands" => list_commands(),
        "operators" => list_operators(),
        "materials" => list_materials(),
        "classes" => list_classes(),
        "qualities" => list_qualities(),
        "errors" => list_errors(),
        _ => {
            let near = nearest_from(asked, LIST_KINDS.iter().map(|k| k.name), 3);
            return error_output(
                "guide list",
                Error::new(
                    Failure::NotFound,
                    "cli.unknown_list",
                    format!("no list kind \"{asked}\""),
                    format!(
                        "nearest list kinds: {}; run `rendom guide list` to see all",
                        near.join(", ")
                    ),
                ),
                json_mode,
            );
        }
    };

    if !json_mode {
        return Output::Text { text, exit: 0 };
    }
    Output::Json(Envelope {
        command: "guide list".into(),
        result: Ok((json!({"kind": asked, "items": items, "text": text}), next)),
    })
}

/// Entry point for `rendom help [command...]`.
pub fn run_help(args: &[String], json_mode: bool) -> Output {
    if let Some(flag) = args.iter().find(|a| a.starts_with('-')) {
        return error_output(
            "help",
            Error::new(
                Failure::Usage,
                "cli.usage",
                format!("unknown flag \"{flag}\" for rendom help"),
                "use `rendom help [command] [--json]`",
            ),
            json_mode,
        );
    }
    if args.is_empty() {
        return list_all_help(json_mode);
    }
    help_by_words(args, json_mode)
}

/// Renders help for a word sequence (exact command, subcommand group, or unknown -> exit 3).
pub fn help_by_words(words: &[String], json_mode: bool) -> Output {
    let refs: Vec<&str> = words.iter().map(String::as_str).collect();
    if let Some(cmd) = table::by_name(&refs) {
        return command_help(cmd, json_mode);
    }
    let group = table::under(&refs);
    if !group.is_empty() {
        let prefix = refs.join(" ");
        let mut text = String::new();
        writeln!(text, "Commands under `rendom {prefix}`:").ok();
        writeln!(text).ok();
        for cmd in &group {
            writeln!(text, "  rendom {:<18} {}", cmd.name(), cmd.summary).ok();
        }
        writeln!(text).ok();
        writeln!(text, "Run `rendom help <command>` for arguments, example, and errors.").ok();
        if !json_mode {
            return Output::Text { text, exit: 0 };
        }
        let items: Vec<Value> = group
            .iter()
            .map(|c| json!({"name": c.name(), "summary": c.summary, "usage": c.usage}))
            .collect();
        return Output::Json(Envelope {
            command: "help".into(),
            result: Ok((
                json!({"group": prefix, "commands": items, "text": text}),
                group
                    .first()
                    .map(|c| format!("rendom help {}", c.name()))
                    .into_iter()
                    .collect(),
            )),
        });
    }

    let asked = refs.join(" ");
    let near = table::nearest(&asked, 3);
    error_output(
        "help",
        Error::new(
            Failure::NotFound,
            "cli.unknown_command",
            format!("no command \"{asked}\""),
            format!(
                "nearest commands: {}; run `rendom help` to list all commands",
                near.join(", ")
            ),
        ),
        json_mode,
    )
}

/// Renders full help for one registered command (arguments with unit & default, example, errors, next).
pub fn command_help(cmd: &Command, json_mode: bool) -> Output {
    let name = cmd.name();
    let mut text = String::new();
    writeln!(text, "rendom {name} - {}", cmd.summary).ok();
    writeln!(text).ok();
    writeln!(text, "USAGE").ok();
    writeln!(text, "  {}", cmd.usage).ok();
    writeln!(text).ok();
    writeln!(text, "ARGUMENTS").ok();
    if cmd.args.is_empty() {
        writeln!(text, "  (none)").ok();
    } else {
        for arg in cmd.args {
            let req = if arg.required { "required" } else { "optional" };
            let label = if arg.value.is_empty() {
                arg.name.to_owned()
            } else {
                format!("{} {}", arg.name, arg.value)
            };
            writeln!(text, "  {label} ({req})").ok();
            writeln!(
                text,
                "    unit: {} | default: {}",
                arg.unit, arg.default
            )
            .ok();
            writeln!(text, "    {}", arg.about).ok();
        }
    }
    writeln!(text).ok();
    let gpu_note = if cmd.example.needs_gpu {
        " (needs GPU card)"
    } else {
        ""
    };
    writeln!(text, "EXAMPLE{gpu_note}").ok();
    writeln!(text, "  {}", cmd.example.command).ok();
    writeln!(text, "  -> {}", cmd.example.expect).ok();
    writeln!(text).ok();
    writeln!(text, "ERRORS").ok();
    for err in cmd.errors {
        writeln!(
            text,
            "  {:<24} exit {}  {}",
            err.code,
            err.failure.exit_code(),
            err.when
        )
        .ok();
    }
    writeln!(text).ok();
    writeln!(text, "NEXT").ok();
    writeln!(text, "  {}", cmd.next).ok();

    if !json_mode {
        return Output::Text { text, exit: 0 };
    }

    let args_json: Vec<Value> = cmd
        .args
        .iter()
        .map(|a| {
            json!({
                "name": a.name,
                "value": a.value,
                "required": a.required,
                "unit": a.unit,
                "default": a.default,
                "about": a.about,
            })
        })
        .collect();
    let errors_json: Vec<Value> = cmd
        .errors
        .iter()
        .map(|e| {
            json!({
                "code": e.code,
                "exit": e.failure.exit_code(),
                "when": e.when,
            })
        })
        .collect();
    let data = json!({
        "name": name,
        "topic": cmd.topic,
        "summary": cmd.summary,
        "usage": cmd.usage,
        "needs_gpu": cmd.needs_gpu,
        "args": args_json,
        "example": {
            "command": cmd.example.command,
            "needs_gpu": cmd.example.needs_gpu,
            "expect": cmd.example.expect,
        },
        "errors": errors_json,
        "next": cmd.next,
        "text": text,
    });
    Output::Json(Envelope {
        command: "help".into(),
        result: Ok((data, vec![format!("rendom guide {}", cmd.topic)])),
    })
}

fn list_all_help(json_mode: bool) -> Output {
    let commands = table::all();
    let mut text = String::new();
    writeln!(text, "RENDOM COMMANDS").ok();
    writeln!(text).ok();
    for cmd in &commands {
        let gpu = if cmd.needs_gpu { " [GPU]" } else { "" };
        writeln!(text, "  rendom {:<14} {}{}", cmd.name(), cmd.summary, gpu).ok();
        writeln!(text, "    usage: {}", cmd.usage).ok();
    }
    writeln!(text).ok();
    writeln!(
        text,
        "Run `rendom help <command>` or `rendom <command> --help` for full details."
    )
    .ok();

    if !json_mode {
        return Output::Text { text, exit: 0 };
    }
    let items: Vec<Value> = commands
        .iter()
        .map(|c| {
            json!({
                "name": c.name(),
                "topic": c.topic,
                "summary": c.summary,
                "usage": c.usage,
                "needs_gpu": c.needs_gpu,
            })
        })
        .collect();
    Output::Json(Envelope {
        command: "help".into(),
        result: Ok((
            json!({"commands": items, "text": text}),
            vec!["rendom help frame".into(), "rendom guide".into()],
        )),
    })
}

fn list_commands() -> (String, Value, Vec<String>) {
    let commands = table::all();
    let mut text = String::new();
    writeln!(text, "COMMANDS ({})", commands.len()).ok();
    writeln!(text).ok();
    for cmd in &commands {
        let gpu = if cmd.needs_gpu { " [GPU]" } else { "" };
        writeln!(
            text,
            "  rendom {:<14} [{}] {}{}",
            cmd.name(),
            cmd.topic,
            cmd.summary,
            gpu
        )
        .ok();
    }
    let items: Vec<Value> = commands
        .iter()
        .map(|c| {
            json!({
                "name": c.name(),
                "topic": c.topic,
                "summary": c.summary,
                "usage": c.usage,
                "needs_gpu": c.needs_gpu,
                "example": {
                    "command": c.example.command,
                    "needs_gpu": c.example.needs_gpu,
                    "expect": c.example.expect,
                },
            })
        })
        .collect();
    (text, Value::Array(items), vec!["rendom help frame".into()])
}

fn list_operators() -> (String, Value, Vec<String>) {
    let ops = engine_operators();
    let mut text = String::new();
    writeln!(text, "BUILT-IN MOTION OPERATORS ({}) [from rendom-motion]", ops.len()).ok();
    writeln!(text).ok();
    let mut items = Vec::with_capacity(ops.len());
    for op in &ops {
        writeln!(text, "{} ({})", op.name, op.file).ok();
        writeln!(text, "  about:  {}", op.about).ok();
        writeln!(text, "  params (all required, no default):").ok();
        for (name, kind) in &op.parameters {
            let (unit, range) = operator_param_info(name.as_str(), *kind);
            writeln!(
                text,
                "    {:<10} unit: {:<16} range: {:<14} default: required",
                name, unit, range
            )
            .ok();
        }
        let reads: Vec<String> = op
            .reads
            .iter()
            .map(|p| format!("{}: {:?}", p.name, p.kind).to_lowercase())
            .collect();
        let writes: Vec<String> = op
            .writes
            .iter()
            .map(|p| format!("{}: {:?}", p.name, p.kind).to_lowercase())
            .collect();
        writeln!(text, "  reads:  {}", reads.join(", ")).ok();
        writeln!(text, "  writes: {}", writes.join(", ")).ok();
        writeln!(text).ok();

        let params_json: Vec<Value> = op
            .parameters
            .iter()
            .map(|(n, k)| {
                let (unit, range) = operator_param_info(n.as_str(), *k);
                json!({
                    "name": n.as_str(),
                    "kind": param_kind_name(*k),
                    "unit": unit,
                    "range": range,
                    "default": Value::Null,
                })
            })
            .collect();
        let reads_json: Vec<Value> = op
            .reads
            .iter()
            .map(|p| json!({"name": p.name.as_str(), "kind": format!("{:?}", p.kind).to_lowercase()}))
            .collect();
        let writes_json: Vec<Value> = op
            .writes
            .iter()
            .map(|p| json!({"name": p.name.as_str(), "kind": format!("{:?}", p.kind).to_lowercase()}))
            .collect();
        items.push(json!({
            "name": op.name.as_str(),
            "file": op.file,
            "about": op.about,
            "parameters": params_json,
            "reads": reads_json,
            "writes": writes_json,
        }));
    }
    (text, Value::Array(items), vec!["rendom guide motions".into()])
}

fn list_materials() -> (String, Value, Vec<String>) {
    let mut text = String::new();
    writeln!(text, "LOOK KINDS DRAWN BY `rendom frame` TODAY").ok();
    writeln!(text).ok();
    writeln!(
        text,
        "  material.plain   colour ([r,g,b], linear, default [0.5,0.5,0.5]), roughness ([x], default [0.8]), metal ([x], default [0.0])"
    )
    .ok();
    writeln!(
        text,
        "  material.film    custom Slang surface file (looks.<name>.surface -> film_surface); any values arrays"
    )
    .ok();
    writeln!(
        text,
        "  light.key        one directional light per scene: direction ([x,y,z] towards light), colour ([r,g,b], linear)"
    )
    .ok();
    writeln!(text).ok();
    writeln!(
        text,
        "SHADING PARAMETER GROUPS ({}) [from rendom-shading]",
        Look::GROUPS.len()
    )
    .ok();
    writeln!(text).ok();

    let mut items = Vec::with_capacity(Look::GROUPS.len());
    for group in Look::GROUPS {
        writeln!(
            text,
            "{} (Slang struct {}, {} parameters)",
            group.name,
            group.block,
            group.fields.len()
        )
        .ok();
        let mut fields_json = Vec::with_capacity(group.fields.len());
        for field in group.fields {
            let def = field.defaults[group.column];
            let (kind_str, def_str, def_val) = match field.kind {
                ParamKind::Number => (
                    "number",
                    format!("{}", def[0]),
                    json!(def[0]),
                ),
                ParamKind::Colour => (
                    "colour",
                    format!("[{}, {}, {}]", def[0], def[1], def[2]),
                    json!([def[0], def[1], def[2]]),
                ),
            };
            writeln!(
                text,
                "  {}.{:<18} {:<6} unit: {:<7} range: {}..{} | default: {} | {}",
                group.name, field.name, kind_str, field.unit, field.min, field.max, def_str, field.help
            )
            .ok();
            fields_json.push(json!({
                "name": field.name,
                "kind": kind_str,
                "unit": field.unit,
                "min": field.min,
                "max": field.max,
                "default": def_val,
                "help": field.help,
            }));
        }
        writeln!(text).ok();
        items.push(json!({
            "name": group.name,
            "block": group.block,
            "parameters": fields_json,
        }));
    }
    (
        text,
        Value::Array(items),
        vec!["rendom guide materials".into(), "rendom guide shaders".into()],
    )
}

fn list_classes() -> (String, Value, Vec<String>) {
    let mut text = String::new();
    writeln!(
        text,
        "SIZE CLASSES ({}) [from rendom-layout, real metres]",
        CLASSES.len()
    )
    .ok();
    writeln!(text).ok();
    writeln!(
        text,
        "  {:<16} {:<12} {:<16} {:<16} {}",
        "CLASS", "ALIAS", "HEIGHT (m)", "SIDE (m)", "NOTES"
    )
    .ok();

    let mut items = Vec::with_capacity(CLASSES.len());
    for cls in CLASSES {
        let alias = cls.alias.unwrap_or("-");
        let height = format_range(cls.height);
        let side = format_range(cls.side);
        let mut notes = Vec::new();
        if cls.is_reference {
            notes.push("reference");
        }
        if cls.needs_reason {
            notes.push("requires size_reason");
        }
        writeln!(
            text,
            "  {:<16} {:<12} {:<16} {:<16} {}",
            cls.name,
            alias,
            height,
            side,
            notes.join(", ")
        )
        .ok();
        items.push(json!({
            "name": cls.name,
            "alias": cls.alias,
            "height_m": cls.height.map(|(lo, hi)| [lo, hi]),
            "side_m": cls.side.map(|(lo, hi)| [lo, hi]),
            "needs_reason": cls.needs_reason,
            "is_reference": cls.is_reference,
        }));
    }
    (text, Value::Array(items), vec!["rendom guide sizes".into()])
}

fn list_qualities() -> (String, Value, Vec<String>) {
    let mut text = String::new();
    writeln!(
        text,
        "RENDER QUALITIES ({}) [from rendom-render, default: {}]",
        Quality::NAMES.len(),
        Quality::DEFAULT
    )
    .ok();
    writeln!(text).ok();
    writeln!(
        text,
        "  {:<10} {:<12} {:<10} {:<12} {:<9} {}",
        "NAME", "SIZE (px)", "SAMPLES", "FORMAT", "DENOISE", "DEFAULT"
    )
    .ok();

    let mut items = Vec::with_capacity(Quality::NAMES.len());
    for name in Quality::NAMES {
        let q = Quality::named(name).expect("Quality::NAMES entries are valid");
        let is_default = name == Quality::DEFAULT;
        let fmt = file_format_name(q.file);
        let size_str = format!("{}x{}", q.size[0], q.size[1]);
        writeln!(
            text,
            "  {:<10} {:<12} {:<10} {:<12} {:<9} {}",
            name,
            size_str,
            q.samples,
            fmt,
            q.denoise,
            if is_default { "yes" } else { "no" }
        )
        .ok();
        items.push(json!({
            "name": name,
            "default": is_default,
            "size": q.size,
            "samples": q.samples,
            "half_size": q.half_size,
            "denoise": q.denoise,
            "file": fmt,
        }));
    }
    (
        text,
        Value::Array(items),
        vec!["rendom guide rendering".into(), "rendom help frame".into()],
    )
}

fn list_errors() -> (String, Value, Vec<String>) {
    // Map code -> (set of exit codes, set of command names, description).
    let mut by_code: BTreeMap<&'static str, (BTreeSet<i32>, BTreeSet<String>, &'static str)> =
        BTreeMap::new();
    for cmd in table::all() {
        let cmd_name = format!("rendom {}", cmd.name());
        for err in cmd.errors {
            let entry = by_code
                .entry(err.code)
                .or_insert_with(|| (BTreeSet::new(), BTreeSet::new(), err.when));
            entry.0.insert(err.failure.exit_code());
            entry.1.insert(cmd_name.clone());
        }
    }
    for &(code, failure, who, when) in EXTRA_ERRORS {
        let entry = by_code
            .entry(code)
            .or_insert_with(|| (BTreeSet::new(), BTreeSet::new(), when));
        entry.0.insert(failure.exit_code());
        entry.1.insert(who.to_owned());
    }

    let mut text = String::new();
    writeln!(
        text,
        "ERROR CODES ({}) [from command table]",
        by_code.len()
    )
    .ok();
    writeln!(text).ok();
    writeln!(text, "  {:<26} {:<6} {}", "CODE", "EXIT", "WHEN").ok();

    let mut items = Vec::with_capacity(by_code.len());
    for (code, (exits, cmds, when)) in &by_code {
        let exit_str = exits
            .iter()
            .map(i32::to_string)
            .collect::<Vec<_>>()
            .join("/");
        let first_exit = *exits.iter().next().unwrap_or(&5);
        let cmds_vec: Vec<&str> = cmds.iter().map(String::as_str).collect();
        writeln!(text, "  {:<26} {:<6} {}", code, exit_str, when).ok();
        items.push(json!({
            "code": code,
            "exit": first_exit,
            "exits": exits.iter().copied().collect::<Vec<i32>>(),
            "commands": cmds_vec,
            "when": when,
        }));
    }
    (text, Value::Array(items), vec!["rendom guide errors".into()])
}

fn error_output(command: &str, error: Error, json_mode: bool) -> Output {
    let exit = error.failure.exit_code();
    if json_mode {
        return Output::Json(Envelope {
            command: command.into(),
            result: Err(error),
        });
    }
    let text = format!(
        "error [{}] (exit {exit}): {}\nnext: {}\n",
        error.code, error.message, error.next
    );
    Output::Text { text, exit }
}

fn nearest_from<'a>(asked: &str, candidates: impl Iterator<Item = &'a str>, limit: usize) -> Vec<String> {
    let query = asked.trim().to_ascii_lowercase();
    let mut ranked: Vec<(usize, &str)> = candidates
        .map(|name| (edit_distance(name, &query), name))
        .collect();
    ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    ranked
        .into_iter()
        .take(limit)
        .map(|(_, name)| name.to_owned())
        .collect()
}

fn param_kind_name(kind: ParameterKind) -> &'static str {
    match kind {
        ParameterKind::Number => "number",
        ParameterKind::Vector => "vector",
        ParameterKind::Time => "time",
        ParameterKind::Span => "span (s)",
    }
}

/// Unit and allowed range matching `rendom-motion`'s `Operator::fault` rules.
fn operator_param_info(name: &str, kind: ParameterKind) -> (&'static str, &'static str) {
    match (name, kind) {
        ("flight" | "period", ParameterKind::Span) => ("seconds", "> 0 (1+ tick)"),
        (_, ParameterKind::Span) => ("seconds", ">= 0"),
        (_, ParameterKind::Time) => ("strike or s", "any finite"),
        ("sway", ParameterKind::Vector) => ("metres [x,y,z]", "finite"),
        (_, ParameterKind::Vector) => ("vec3", "finite"),
        ("power", _) => ("exponent", "> 0"),
        ("gravity", _) => ("m/s^2", "> 0"),
        ("swirl", _) => ("metres", "> 0"),
        ("drag", _) => ("1/s", ">= 0"),
        ("floor" | "side" | "amount", _) => ("metres", "finite"),
        ("axis", _) => ("axis index", "0, 1 or 2"),
        ("which", _) => ("seed number", "finite"),
        _ => ("number", "finite"),
    }
}

fn file_format_name(format: FileFormat) -> &'static str {
    match format {
        FileFormat::Png8Fast => "png8_fast",
        FileFormat::Png16Small => "png16_small",
        FileFormat::Exr => "exr",
    }
}

fn format_range(range: Option<(f64, f64)>) -> String {
    match range {
        None => "any".into(),
        Some((lo, hi)) => format!("{lo}..{hi}"),
    }
}

/// Cleans test-only fence tags (`expect`, `scene`, `time`, `fail=N`) while keeping GPU markers visible.
fn render_markdown(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("```") {
            let trimmed = rest.trim();
            let cleaned = match trimmed {
                "sh gpu" => "sh (needs GPU card)",
                s if s.starts_with("sh ") => "sh",
                s if s.starts_with("json ") => "json",
                s if s.starts_with("text ") => "text",
                other => other,
            };
            writeln!(out, "```{cleaned}").ok();
        } else {
            writeln!(out, "{line}").ok();
        }
    }
    out
}
