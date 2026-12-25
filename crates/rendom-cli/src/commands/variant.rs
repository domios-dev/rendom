//! `rendom variant new|sheet|keep|rm|list`: try changes without branching the scene file, see
//! them side by side, and commit the winner as one revision (`docs/AGENT_WORKFLOW.md`, section 7).

use crate::commands::draw::{film_time, open_gpu, render_value_at, resolve_frame, resolve_quality};
use crate::commands::probe::{SCENE, TIME};
use crate::commands::scene::{BASE_REV, BY, DRY_RUN, EXPECT_REV, refused, told_already};
use crate::commands::words::{Words, file, of_store, tidy};
use crate::commands::{read_text, usage_error};
use crate::load::{self, Laid};
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::{Envelope, Error, Failure};
use rendom_sheet::{
    VariantDiff as SheetDiff, VariantEntry, VariantSheetOptions, build_variant_sheet,
    write_sheet_png,
};
use rendom_store::{SceneHook, SceneStore};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

type Answer = Result<(Value, Vec<String>), Error>;

const CLI: ErrorDoc = ErrorDoc {
    code: "cli.usage",
    failure: Failure::Usage,
    when: "Missing name, missing --set pairs, or unknown flag.",
};
const NO_FILE: ErrorDoc = ErrorDoc {
    code: "scene.not_found",
    failure: Failure::NotFound,
    when: "There is no such scene file.",
};
const VARIANT_NOT_FOUND: ErrorDoc = ErrorDoc {
    code: "variant.not_found",
    failure: Failure::NotFound,
    when: "No variant with this name exists.",
};
const VARIANT_EXISTS: ErrorDoc = ErrorDoc {
    code: "variant.exists",
    failure: Failure::Conflict,
    when: "A variant with this name already exists with different changes.",
};
const VARIANT_CONFLICT: ErrorDoc = ErrorDoc {
    code: "variant.conflict",
    failure: Failure::Conflict,
    when: "The scene changed the same field since the variant was created; the answer shows both values.",
};
const NO_NAME: ErrorDoc = ErrorDoc {
    code: "cli.no_name",
    failure: Failure::Usage,
    when: "--by is missing: keeping a variant creates a revision and needs a writer name.",
};

pub const COMMANDS: &[Command] = &[
    Command {
        path: &["variant", "new"],
        topic: "sheets",
        summary: "Create a lightweight variant storing only its differences from the scene.",
        usage: "rendom variant new NAME --set KEY VALUE [KEY VALUE...] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "<name>",
                value: "",
                required: true,
                unit: "variant name (a-z, 0-9, _)",
                default: "none (required)",
                about: "Name of the new variant.",
            },
            Arg {
                name: "--set",
                value: "KEY VALUE",
                required: true,
                unit: "path and JSON/word value (may repeat)",
                default: "none (required)",
                about: "One or more key/value differences (e.g. --set slate_wall.soaked 0.6 or --set looks.slate_*.values.soaked 0.6).",
            },
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom variant new warm_box --set still_box.yaw 25",
            needs_gpu: false,
            expect: "JSON envelope with data.name, data.base_rev, data.differs, and next variant sheet command.",
        },
        errors: &[CLI, NO_FILE, VARIANT_EXISTS],
        next: "Compare it visually with `rendom variant sheet scene NAME --at T`.",
        needs_gpu: false,
        run: Action::Json(run_new),
    },
    Command {
        path: &["variant", "sheet"],
        topic: "sheets",
        summary: "Draw the scene and one or more variants side by side with their differences listed.",
        usage: "rendom variant sheet [NAME...] --at T [--quality NAME] [--samples N] [--out FILE] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "[name...]",
                value: "",
                required: false,
                unit: "'scene' and/or variant names",
                default: "'scene' plus every stored variant",
                about: "Which versions to draw side by side.",
            },
            Arg {
                name: "--at",
                value: "T",
                required: true,
                unit: "frame (20f), seconds (1.5), or strike",
                default: "none (required)",
                about: "Moment to render.",
            },
            Arg {
                name: "--quality",
                value: "NAME",
                required: false,
                unit: "quality preset name",
                default: rendom_render::Quality::DEFAULT,
                about: "Render quality.",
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
                default: "out/variants.png",
                about: "Output PNG path for the variant sheet.",
            },
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom variant sheet scene --at 0f --scene scene.json --out out/variants.png",
            needs_gpu: true,
            expect: "JSON envelope with data.file, data.at, data.frame, and data.variants.",
        },
        errors: &[CLI, NO_FILE, VARIANT_NOT_FOUND, VARIANT_CONFLICT],
        next: "Keep the winner with `rendom variant keep NAME --by YOU`, or drop losers with `rendom variant rm`.",
        needs_gpu: true,
        run: Action::Json(|rest| run_std(1, rest, sheet)),
    },
    Command {
        path: &["variant", "keep"],
        topic: "sheets",
        summary: "Commit a variant into the scene as one named revision and drop the variant file.",
        usage: "rendom variant keep NAME --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "<name>",
                value: "",
                required: true,
                unit: "variant name",
                default: "none (required)",
                about: "Variant to keep.",
            },
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom variant keep alt --by anna --dry-run",
            needs_gpu: false,
            expect: "JSON envelope with data.rev, data.kept, data.changed, data.moved, and data.check.",
        },
        errors: &[CLI, NO_NAME, NO_FILE, VARIANT_NOT_FOUND, VARIANT_CONFLICT],
        next: "Undo it anytime with `rendom scene undo`, or inspect with `rendom scene log`.",
        needs_gpu: false,
        run: Action::Json(|rest| run_std(2, rest, keep)),
    },
    Command {
        path: &["variant", "rm"],
        topic: "sheets",
        summary: "Drop a stored variant without changing the scene.",
        usage: "rendom variant rm NAME [--scene FILE]",
        args: &[
            Arg {
                name: "<name>",
                value: "",
                required: true,
                unit: "variant name",
                default: "none (required)",
                about: "Variant to remove.",
            },
            SCENE,
        ],
        example: Example {
            command: "rendom variant rm alt",
            needs_gpu: false,
            expect: "JSON envelope with data.removed and data.remaining.",
        },
        errors: &[CLI, NO_FILE, VARIANT_NOT_FOUND],
        next: "List remaining variants with `rendom variant list`.",
        needs_gpu: false,
        run: Action::Json(|rest| run_std(3, rest, rm)),
    },
    Command {
        path: &["variant", "list"],
        topic: "sheets",
        summary: "List all stored variants and their differences from the scene.",
        usage: "rendom variant list [--scene FILE]",
        args: &[SCENE],
        example: Example {
            command: "rendom variant list",
            needs_gpu: false,
            expect: "JSON envelope with data.variants array.",
        },
        errors: &[CLI, NO_FILE],
        next: "Draw them side by side with `rendom variant sheet --at T`.",
        needs_gpu: false,
        run: Action::Json(|rest| run_std(4, rest, list)),
    },
];

fn run_std(index: usize, rest: &[String], work: fn(&Words) -> Answer) -> Envelope {
    let command = &COMMANDS[index];
    match Words::read(command, rest) {
        Ok(words) => words.envelope(command.name(), work(&words)),
        Err(error) => Envelope {
            command: command.name(),
            result: Err(error),
        },
    }
}

/// Custom parser for `rendom variant new NAME --set K V [--set K2 V2 | K2 V2 ...] [--scene FILE] [--time FILE]`
/// so repeated `--set` flags and multiple `K V` pairs both work naturally.
fn run_new(rest: &[String]) -> Envelope {
    let command = &COMMANDS[0];
    let usage = command.usage;
    let mut name: Option<String> = None;
    let mut scene: Option<String> = None;
    let mut time: Option<String> = None;
    let mut pairs: Vec<(String, Value)> = Vec::new();
    let mut in_set = false;

    let mut i = 0;
    while i < rest.len() {
        let word = rest[i].as_str();
        match word {
            "--json" => {
                i += 1;
            }
            "--scene" => {
                in_set = false;
                let Some(v) = rest.get(i + 1) else {
                    return err_env(command, usage_error("--scene needs a path", usage));
                };
                scene = Some(v.clone());
                i += 2;
            }
            "--time" => {
                in_set = false;
                let Some(v) = rest.get(i + 1) else {
                    return err_env(command, usage_error("--time needs a path", usage));
                };
                time = Some(v.clone());
                i += 2;
            }
            "--set" => {
                in_set = true;
                i += 1;
                if i >= rest.len() || rest[i].starts_with("--") {
                    return err_env(command, usage_error("--set needs KEY VALUE", usage));
                }
            }
            other if other.starts_with("--") => {
                return err_env(
                    command,
                    usage_error(format!("unknown flag \"{other}\""), usage),
                );
            }
            other => {
                if !in_set && name.is_none() {
                    name = Some(other.to_owned());
                    i += 1;
                } else if in_set {
                    if let Some((k, v)) = other.split_once('=') {
                        match parse_value(k, v) {
                            Ok(val) => pairs.push((k.to_owned(), val)),
                            Err(e) => return err_env(command, e),
                        }
                        i += 1;
                    } else {
                        let Some(val_raw) = rest.get(i + 1) else {
                            return err_env(
                                command,
                                usage_error(format!("\"{other}\" has no value"), usage),
                            );
                        };
                        match parse_value(other, val_raw) {
                            Ok(val) => pairs.push((other.to_owned(), val)),
                            Err(e) => return err_env(command, e),
                        }
                        i += 2;
                    }
                } else {
                    return err_env(
                        command,
                        usage_error(
                            format!("unexpected word \"{other}\"; use --set KEY VALUE"),
                            usage,
                        ),
                    );
                }
            }
        }
    }

    let Some(vname) = name else {
        return err_env(command, usage_error("variant name is missing", usage));
    };
    if pairs.is_empty() {
        return err_env(
            command,
            usage_error("give at least one difference with --set KEY VALUE", usage),
        );
    }

    let scene_path = PathBuf::from(scene.as_deref().unwrap_or("scene.json"));
    let result = create_variant(&scene_path, time.as_deref(), &vname, &pairs, usage);
    let result = result.map(|(data, next)| {
        let completed = next
            .into_iter()
            .map(|n| {
                let mut line = n;
                if let Some(s) = &scene
                    && !line.contains("--scene ")
                {
                    line.push_str(&format!(" --scene {s}"));
                }
                if let Some(t) = &time
                    && !line.contains("--time ")
                {
                    line.push_str(&format!(" --time {t}"));
                }
                line
            })
            .collect();
        (data, completed)
    });
    Envelope {
        command: command.name(),
        result,
    }
}

fn create_variant(
    scene_path: &Path,
    explicit_time: Option<&str>,
    name: &str,
    pairs: &[(String, Value)],
    usage: &str,
) -> Answer {
    let store = SceneStore::open(scene_path);

    // Validate the candidate scene before saving the variant using a dry-run on the store.
    let strikes = match explicit_time {
        Some(t) => {
            crate::commands::load_time(Some(scene_path), Some(Path::new(t)), usage)?
                .time
                .strikes
        }
        None if scene_path.with_file_name("clock.json").exists()
            || scene_path.with_file_name("time.json").exists() =>
        {
            crate::commands::load_time(Some(scene_path), None, usage)?
                .time
                .strikes
        }
        None => Default::default(),
    };
    let (_, current_scene) = store.load().map_err(of_store)?;
    let mut expanded_pairs: Vec<(String, Value)> = Vec::with_capacity(pairs.len());
    for (k, v) in pairs {
        for target_path in crate::commands::knobs::expand_set_path(&current_scene, k)? {
            expanded_pairs.push((target_path, v.clone()));
        }
    }
    let pair_refs: Vec<(&str, Value)> = expanded_pairs
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    let dry = rendom_store::MutateOptions {
        dry_run: true,
        expect_rev: None,
    };
    let check = VariantCheck::new(scene_path, &strikes);
    store
        .by("variant")
        .set(&pair_refs, &dry, &check)
        .map_err(of_store)?;

    let variant = store.variant_new(name, &pair_refs).map_err(of_store)?;

    let first_strike = strikes
        .0
        .keys()
        .next()
        .map(|k| k.to_string())
        .unwrap_or_else(|| "0f".to_owned());
    let data = json!({
        "name": variant.name,
        "base_rev": variant.base_rev,
        "differs": variant.differs,
    });
    let next = vec![format!(
        "rendom variant sheet scene {} --at {first_strike}",
        variant.name
    )];
    Ok((tidy(data), next))
}

fn sheet(words: &Words) -> Answer {
    let at_raw = words
        .get("--at")
        .ok_or_else(|| words.wrong("--at T is missing"))?;
    let samples: Option<u32> = words.number("--samples")?;
    if samples == Some(0) {
        return Err(words.wrong("--samples must be >= 1"));
    }
    let quality = resolve_quality(words.get("--quality"), samples)?;
    let path = words.scene();
    let store = SceneStore::open(&path);

    let out_path = match words.get("--out") {
        Some(raw) => {
            let p = PathBuf::from(raw);
            if !p.extension().is_some_and(|e| e.eq_ignore_ascii_case("png")) {
                return Err(words.wrong(format!("--out \"{raw}\" must end with .png")));
            }
            p
        }
        None => PathBuf::from("out/variants.png"),
    };

    let names: Vec<String> = if words.plain.is_empty() {
        let mut all = vec!["scene".to_owned()];
        all.extend(store.variant_list().map_err(of_store)?);
        all
    } else {
        words.plain.clone()
    };

    let explicit_time = words.get("--time").map(PathBuf::from);
    let base_loaded = load::scene(&path, || {
        Ok(
            crate::commands::load_time(Some(&path), explicit_time.as_deref(), words.usage)?
                .time
                .strikes,
        )
    })?;
    let time = film_time(
        &path,
        explicit_time.as_deref(),
        words.usage,
        &base_loaded.scene,
    )?;
    let frame_idx = resolve_frame(at_raw, &time)?;

    // Resolve and validate every requested entry BEFORE touching GPU (catches variant.conflict early!).
    let base_text = read_text(&path, words.usage)?;
    let base_val: Value = serde_json::from_str(&base_text).map_err(|e| {
        Error::new(
            Failure::Refused,
            "scene.invalid_json",
            format!("cannot read scene JSON: {e}"),
            "repair the scene file",
        )
    })?;

    let mut plans: Vec<(String, Value, Vec<SheetDiff>)> = Vec::with_capacity(names.len());
    for name in &names {
        if matches!(name.as_str(), "scene" | "now" | "current") {
            plans.push(("scene".to_owned(), base_val.clone(), Vec::new()));
        } else {
            let var = store.variant_get(name).map_err(of_store)?;
            let preview = store.variant_preview(name).map_err(of_store)?;
            let diffs = var
                .differs
                .iter()
                .map(|d| SheetDiff::new(&d.what, d.from.to_string(), d.to.to_string()))
                .collect();
            plans.push((var.name, preview, diffs));
        }
    }

    let gpu = open_gpu()?;
    let mut entries = Vec::with_capacity(plans.len());
    for (name, val, diffs) in plans {
        let (frame, _) = render_value_at(&gpu, &val, &path, &time, &quality, frame_idx)?;
        let img = frame
            .color()
            .ok_or_else(|| {
                Error::new(
                    Failure::Engine,
                    "sheet.invalid_image",
                    format!("rendered frame for \"{name}\" has no colour layer"),
                    "this is an engine fault",
                )
            })?
            .image()
            .clone();
        entries.push(VariantEntry::new(name, img, diffs));
    }

    let opts = VariantSheetOptions {
        title: "VARIANTS".into(),
        at: Some(at_raw.to_owned()),
        ..Default::default()
    };
    let built = build_variant_sheet(&entries, &opts)?;
    write_sheet_png(&built.image, &out_path)?;

    let mut data = serde_json::to_value(&built.data).unwrap_or_else(|_| json!({}));
    if let Some(m) = data.as_object_mut() {
        m.insert("file".into(), file(&out_path));
        m.insert("frame".into(), json!(frame_idx));
    }
    let first_variant = names
        .iter()
        .find(|n| !matches!(n.as_str(), "scene" | "now" | "current"))
        .cloned();
    let next = match first_variant {
        Some(v) => vec![format!("rendom variant keep {v} --dry-run")],
        None => Vec::new(),
    };
    Ok((tidy(data), next))
}

fn keep(words: &Words) -> Answer {
    let [name] = words.exactly("one variant name")?;
    let path = words.scene();
    let store = words.store(path.clone())?;
    let options = words.options()?;
    let strikes = words.strikes()?;

    let op = format!("variant keep {name}");
    if let Some(rev) =
        crate::commands::scene::made_already(&store, words.by()?, |last| last.op == op)?
    {
        return told_already("variant keep", words, rev, false);
    }

    let check = VariantCheck::new(&path, &strikes);
    match store.variant_keep(name, &options, &check) {
        Ok(result) => {
            let mut data = json!({
                "dry_run": result.dry_run,
                "noop": result.noop,
                "kept": name,
                "by": words.by()?,
                "rev": result.rev,
                "previous_rev": result.previous_rev,
                "changed": result.changed,
                "moved": tidy(json!(result.moved)),
                "check": {"failed": 0},
            });
            if !result.dry_run {
                data["note"] = json!(format!("variant \"{name}\" is now revision {}", result.rev));
            }
            let next = if result.dry_run {
                vec![words.again("variant keep", "--dry-run")]
            } else {
                vec!["rendom scene log".into(), "rendom scene undo".into()]
            };
            Ok((tidy(data), next))
        }
        Err(error) => Err(refused(error, &store, words, None)),
    }
}

fn rm(words: &Words) -> Answer {
    let [name] = words.exactly("one variant name")?;
    let path = words.scene();
    let store = SceneStore::open(&path);
    store.variant_rm(name).map_err(of_store)?;
    let remaining = store.variant_list().map_err(of_store)?;
    Ok((
        json!({
            "removed": name,
            "remaining": remaining,
        }),
        Vec::new(),
    ))
}

fn list(words: &Words) -> Answer {
    words.exactly::<0>("no positional words")?;
    let path = words.scene();
    let store = SceneStore::open(&path);
    let names = store.variant_list().map_err(of_store)?;
    let mut items = Vec::with_capacity(names.len());
    for name in &names {
        let v = store.variant_get(name).map_err(of_store)?;
        items.push(json!({
            "name": v.name,
            "base_rev": v.base_rev,
            "differs": v.differs,
        }));
    }
    Ok((json!({"variants": items}), Vec::new()))
}

struct VariantCheck<'a> {
    path: &'a Path,
    strikes: &'a rendom_core::Strikes,
}

impl<'a> VariantCheck<'a> {
    fn new(path: &'a Path, strikes: &'a rendom_core::Strikes) -> Self {
        Self { path, strikes }
    }
}

impl SceneHook for VariantCheck<'_> {
    fn inspect(
        &self,
        before: &Value,
        after: &Value,
        _changed: &[rendom_store::FieldChange],
    ) -> rendom_store::HookOutcome {
        let old = Laid::of(before, self.path, self.strikes).ok();
        let mut outcome = rendom_store::HookOutcome::default();
        match Laid::of(after, self.path, self.strikes) {
            Err(error) => {
                outcome.check =
                    rendom_store::CheckSummary::from_failures(vec![rendom_store::CheckFailure {
                        code: error.code,
                        message: error.message,
                        next: error.next,
                    }]);
            }
            Ok(new) => {
                let was = old.as_ref().map(Laid::check);
                let report = new.check();
                let fresh: Vec<rendom_store::CheckFailure> = report
                    .errors
                    .into_iter()
                    .filter(|e| {
                        !was.as_ref().is_some_and(|w| {
                            w.errors
                                .iter()
                                .any(|o| (&o.code, &o.message) == (&e.code, &e.message))
                        })
                    })
                    .map(|e| rendom_store::CheckFailure {
                        code: e.code,
                        message: e.message,
                        next: e.next,
                    })
                    .collect();
                if !fresh.is_empty() {
                    outcome.check = rendom_store::CheckSummary::from_failures(fresh);
                }
            }
        }
        outcome
    }
}

fn parse_value(path: &str, text: &str) -> Result<Value, Error> {
    match serde_json::from_str(text) {
        Ok(val) => Ok(val),
        Err(err) if text.trim_start().starts_with(['{', '[']) => Err(Error::new(
            Failure::Usage,
            "cli.broken_json",
            format!("the value of {path} is no complete JSON ({err}): {text}"),
            "wrap JSON values in single quotes or pass a plain number/word",
        )),
        Err(_) => Ok(Value::String(text.to_owned())),
    }
}

fn err_env(cmd: &Command, error: Error) -> Envelope {
    Envelope {
        command: cmd.name(),
        result: Err(error),
    }
}
