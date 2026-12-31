//! `rendom skill` and `rendom skill install`: print or install the built-in agent skill (`SKILL.md`).

use crate::commands::{shown, usage_error};
use crate::guide::error_output;
use crate::table::{Action, Arg, Command, ErrorDoc, Example, Output};
use rendom_core::{Envelope, Error, Failure};
use serde_json::json;
use std::io::Write;
use std::path::{Path, PathBuf};

/// Built-in agent skill Markdown embedded from the single repository source file.
pub(crate) const SKILL_MD: &str = include_str!("../../../../docs/SKILL.md");

const SKILL_ARGS: &[Arg] = &[Arg {
    name: "--json",
    value: "",
    required: false,
    unit: "switch",
    default: "off (plain text)",
    about: "Return one JSON envelope on stdout instead of plain Markdown.",
}];

const SKILL_ERRORS: &[ErrorDoc] = &[ErrorDoc {
    code: "cli.usage",
    failure: Failure::Usage,
    when: "Unknown flag or unexpected argument passed to rendom skill.",
}];

const INSTALL_ARGS: &[Arg] = &[
    Arg {
        name: "--to",
        value: "DIR",
        required: true,
        unit: "directory path",
        default: "none (required)",
        about: "Parent skills folder; writes <DIR>/rendom/SKILL.md and creates missing folders.",
    },
    Arg {
        name: "--force",
        value: "",
        required: false,
        unit: "switch",
        default: "off",
        about: "Overwrite an existing differing SKILL.md.",
    },
    Arg {
        name: "--dry-run",
        value: "",
        required: false,
        unit: "switch",
        default: "off",
        about: "Report what would be written or refused without creating folders or files.",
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

const INSTALL_ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "cli.usage",
        failure: Failure::Usage,
        when: "Missing --to, unknown or duplicate flag, or unexpected positional argument.",
    },
    ErrorDoc {
        code: "cli.exists",
        failure: Failure::Conflict,
        when: "<DIR>/rendom/SKILL.md already exists with different content and --force was not passed.",
    },
    ErrorDoc {
        code: "output.io_error",
        failure: Failure::Engine,
        when: "Cannot read an existing file, create folders, or write SKILL.md.",
    },
];

pub const COMMANDS: &[Command] = &[
    Command {
        path: &["skill"],
        topic: "start",
        summary: "Print the built-in agent skill (SKILL.md).",
        usage: "rendom skill [--json]",
        args: SKILL_ARGS,
        example: Example {
            command: "rendom skill",
            needs_gpu: false,
            expect: "Plain Markdown SKILL.md with YAML front matter and agent instructions.",
        },
        errors: SKILL_ERRORS,
        next: "Install with rendom skill install --to <folder>, or start with rendom doctor.",
        needs_gpu: false,
        run: Action::TextOrJson(run_print),
    },
    Command {
        path: &["skill", "install"],
        topic: "start",
        summary: "Write <folder>/rendom/SKILL.md for an agent to load.",
        usage: "rendom skill install --to DIR [--force] [--dry-run] [--json]",
        args: INSTALL_ARGS,
        example: Example {
            command: "rendom skill install --to skills",
            needs_gpu: false,
            expect: "JSON with data.action, data.file=\"skills/rendom/SKILL.md\", data.bytes, data.changed, and data.dry_run.",
        },
        errors: INSTALL_ERRORS,
        next: "Read the installed SKILL.md or start with rendom doctor.",
        needs_gpu: false,
        run: Action::Json(run_install),
    },
];

fn run_print(args: &[String], json_mode: bool) -> Output {
    if !args.is_empty() {
        let joined = args.join(" ");
        return error_output(
            "skill",
            usage_error(
                format!("unexpected argument \"{joined}\" for rendom skill"),
                "use `rendom skill [--json]` or `rendom skill install --to DIR`",
            ),
            json_mode,
        );
    }
    if !json_mode {
        return Output::Text {
            text: SKILL_MD.to_owned(),
            exit: 0,
        };
    }
    let data = json!({
        "name": "rendom",
        "file": "rendom/SKILL.md",
        "bytes": SKILL_MD.len(),
        "lines": SKILL_MD.lines().count(),
        "text": SKILL_MD,
    });
    Output::Json(Envelope {
        command: "skill".into(),
        result: Ok((data, vec!["rendom skill install --to <folder>".into()])),
    })
}

fn run_install(rest: &[String]) -> Envelope {
    let cmd = &COMMANDS[1];
    Envelope {
        command: cmd.name(),
        result: InstallAsked::read(rest, cmd.usage).and_then(|asked| install(&asked)),
    }
}

struct InstallAsked {
    to: PathBuf,
    force: bool,
    dry_run: bool,
}

impl InstallAsked {
    fn read(words: &[String], usage: &str) -> Result<Self, Error> {
        let mut to: Option<String> = None;
        let mut force = false;
        let mut dry_run = false;

        let mut iter = words.iter();
        while let Some(word) = iter.next() {
            match word.as_str() {
                "--json" => continue,
                "--force" => {
                    if force {
                        return Err(usage_error("--force was given twice", usage));
                    }
                    force = true;
                }
                "--dry-run" => {
                    if dry_run {
                        return Err(usage_error("--dry-run was given twice", usage));
                    }
                    dry_run = true;
                }
                "--to" => {
                    let value = iter
                        .next()
                        .filter(|v| !v.is_empty() && !v.starts_with("--"))
                        .ok_or_else(|| usage_error("--to requires a folder path", usage))?;
                    if to.replace(value.clone()).is_some() {
                        return Err(usage_error("--to was given twice", usage));
                    }
                }
                other if other.starts_with('-') => {
                    return Err(usage_error(format!("unknown flag \"{other}\""), usage));
                }
                other => {
                    return Err(usage_error(
                        format!("unexpected argument \"{other}\""),
                        usage,
                    ));
                }
            }
        }

        let to = to
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .ok_or_else(|| usage_error("--to DIR is required", usage))?;

        Ok(Self { to, force, dry_run })
    }
}

fn io_error(message: impl Into<String>, next: impl Into<String>) -> Error {
    Error::new(Failure::Engine, "output.io_error", message, next)
}

fn quote_if_spaced(path: &str) -> String {
    if path.contains(' ') {
        format!("\"{path}\"")
    } else {
        path.to_owned()
    }
}

fn write_atomic(dir: &Path, target: &Path, bytes: &[u8]) -> Result<(), Error> {
    let mut temp = tempfile::NamedTempFile::new_in(dir).map_err(|err| {
        io_error(
            format!("cannot create temporary file in {}: {err}", shown(dir)),
            "check permissions on the target folder",
        )
    })?;
    temp.write_all(bytes)
        .and_then(|()| temp.flush())
        .map_err(|err| {
            io_error(
                format!("cannot write {}: {err}", shown(target)),
                "check disk space and permissions on the target folder",
            )
        })?;
    let temp_path = temp.into_temp_path();
    rendom_files::replace(temp_path.as_ref(), target).map_err(|err| {
        io_error(
            format!("cannot replace {}: {err}", shown(target)),
            "close any program holding the file and try again",
        )
    })?;
    // The file was moved to `target`, so disarm temp cleanup without warning.
    let _ = temp_path.keep();
    Ok(())
}

fn install(asked: &InstallAsked) -> Result<(serde_json::Value, Vec<String>), Error> {
    let skill_dir = asked.to.join("rendom");
    let target = skill_dir.join("SKILL.md");
    let bytes = SKILL_MD.as_bytes();
    let lines = SKILL_MD.lines().count();

    let (action, changed, created_dirs) = if target.exists() {
        if !target.is_file() {
            return Err(io_error(
                format!("{} exists and is not a regular file", shown(&target)),
                "choose another folder with --to DIR",
            ));
        }
        let existing = std::fs::read(&target).map_err(|err| {
            io_error(
                format!("cannot read existing {}: {err}", shown(&target)),
                "check permissions on the existing file",
            )
        })?;
        if existing == bytes {
            ("unchanged", false, false)
        } else if !asked.force {
            return Err(Error::new(
                Failure::Conflict,
                "cli.exists",
                format!(
                    "{} already exists and differs from the built-in skill",
                    shown(&target)
                ),
                format!(
                    "pass --force to overwrite: rendom skill install --to {} --force",
                    quote_if_spaced(&shown(&asked.to))
                ),
            ));
        } else if asked.dry_run {
            ("would_overwrite", true, false)
        } else {
            write_atomic(&skill_dir, &target, bytes)?;
            ("overwritten", true, false)
        }
    } else {
        let missing_dir = !skill_dir.is_dir();
        if asked.dry_run {
            ("would_create", true, missing_dir)
        } else {
            std::fs::create_dir_all(&skill_dir).map_err(|err| {
                io_error(
                    format!("cannot create folder {}: {err}", shown(&skill_dir)),
                    "choose a writable folder with --to DIR",
                )
            })?;
            write_atomic(&skill_dir, &target, bytes)?;
            ("created", true, missing_dir)
        }
    };

    let next = if asked.dry_run && changed {
        let flag = if asked.force { " --force" } else { "" };
        vec![format!(
            "rendom skill install --to {}{flag}",
            quote_if_spaced(&shown(&asked.to))
        )]
    } else {
        vec!["rendom doctor".into(), "rendom guide start".into()]
    };

    let data = json!({
        "action": action,
        "file": shown(&target),
        "folder": shown(&skill_dir),
        "bytes": bytes.len(),
        "lines": lines,
        "changed": changed,
        "created_dirs": created_dirs,
        "dry_run": asked.dry_run,
        "force": asked.force,
    });
    Ok((data, next))
}
