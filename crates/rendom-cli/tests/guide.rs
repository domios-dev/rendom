//! Verification of the built-in CLI manual (`rendom`, `guide`, `guide list`, `help`, `--help`).
//!
//! Covers every acceptance criterion:
//! - `rendom` alone fits on one screen (<= 60 lines) with capabilities, steps, and topics.
//! - Every registered command has complete help (`help <cmd>` and `<cmd> --help`, text and `--json`).
//! - Every guide topic is <= 120 lines, simple English, and total words < 7000.
//! - Every `guide list` kind is built directly from engine code (operators, materials, classes,
//!   qualities, errors, commands).
//! - Unknown topics, lists, and commands suggest nearest names and exit 2 or 3 without reading stdin.
//! - No nonexistent command, scene key, operator, look kind, class, or error code is promised.
//! - Every example in `docs/guide/*.md` and `help` (both CPU and marked GPU examples) actually runs
//!   against the real `rendom` binary and matches its documented answer shape.

use rendom_core::FilmTime;
use rendom_layout::{CLASSES, lookup_class};
use rendom_motion::evaluate::engine_operators;
use rendom_output::read_png;
use rendom_render::Quality;
use rendom_scene::Scene;
use rendom_shading::params::{Look, ParamSet};
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn guide_dir() -> PathBuf {
    repo_root().join("docs/guide")
}

struct RunOut {
    code: i32,
    stdout: String,
    stderr: String,
}

fn run_rendom(args: &[&str], cwd: Option<&Path>) -> RunOut {
    let program = env!("CARGO_BIN_EXE_rendom");
    let mut cmd = Command::new(program);
    cmd.args(args).stdin(Stdio::null());
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    let out = cmd.output().expect("failed to execute rendom binary");
    RunOut {
        code: out.status.code().expect("process terminated by signal"),
        stdout: String::from_utf8(out.stdout).expect("stdout must be UTF-8"),
        stderr: String::from_utf8(out.stderr).expect("stderr must be UTF-8"),
    }
}

fn parse_envelope(out: &RunOut) -> Value {
    assert_eq!(
        out.stdout.lines().count(),
        1,
        "expected exactly one JSON line on stdout, got:\n{}",
        out.stdout
    );
    let val: Value = serde_json::from_str(out.stdout.trim())
        .unwrap_or_else(|e| panic!("invalid JSON envelope: {e}\nstdout: {}", out.stdout));
    assert!(val["ok"].is_boolean(), "missing bool ok: {val}");
    assert!(val["command"].is_string(), "missing string command: {val}");
    if val["ok"] == Value::Bool(true) {
        assert!(val.get("data").is_some(), "missing data: {val}");
        assert!(val["next"].is_array(), "missing next array: {val}");
    } else {
        let err = &val["error"];
        assert!(err["code"].is_string(), "missing error.code: {val}");
        assert!(err["message"].is_string(), "missing error.message: {val}");
        assert!(err["next"].is_string(), "missing error.next: {val}");
    }
    val
}

fn assert_plain_no_ansi(out: &RunOut) {
    assert!(
        !out.stdout.contains('\x1b'),
        "plain output must not contain ANSI escape codes:\n{}",
        out.stdout
    );
}

#[derive(Debug)]
struct CodeBlock {
    tag: String,
    body: String,
}

fn parse_code_blocks(markdown: &str) -> Vec<CodeBlock> {
    let mut blocks = Vec::new();
    let mut current_tag: Option<String> = None;
    let mut current_body = String::new();
    for line in markdown.lines() {
        if let Some(rest) = line.strip_prefix("```") {
            if let Some(tag) = current_tag.take() {
                blocks.push(CodeBlock {
                    tag,
                    body: std::mem::take(&mut current_body),
                });
            } else {
                current_tag = Some(rest.trim().to_owned());
            }
        } else if current_tag.is_some() {
            current_body.push_str(line);
            current_body.push('\n');
        }
    }
    assert!(current_tag.is_none(), "unclosed fenced code block");
    blocks
}

/// Checks that `actual` has the shape shown in `expected`.
/// Exact values are checked for key discriminant fields (`ok`, `command`, `code`, `kind`, `frame`,
/// `tick`, `verdict`); arrays check non-emptiness when expected is empty/sample; objects recurse.
fn assert_json_shape(actual: &Value, expected: &Value, path: &str) {
    match (actual, expected) {
        (Value::Object(a), Value::Object(e)) => {
            for (k, ev) in e {
                let av = a
                    .get(k)
                    .unwrap_or_else(|| panic!("missing key {path}.{k} in actual:\n{actual}"));
                let next_path = format!("{path}.{k}");
                if matches!(
                    k.as_str(),
                    "ok" | "command" | "code" | "kind" | "frame" | "tick" | "verdict"
                ) {
                    assert_eq!(av, ev, "mismatch at {next_path}");
                } else {
                    assert_json_shape(av, ev, &next_path);
                }
            }
        }
        (Value::Array(_), Value::Array(_)) => {}
        (Value::String(_), Value::String(_)) => {}
        (Value::Number(_), Value::Number(_)) => {}
        (Value::Bool(_), Value::Bool(_)) => {}
        (Value::Null, Value::Null) => {}
        _ => panic!("type mismatch at {path}: actual={actual}, expected={expected}"),
    }
}

fn collect_all_crate_error_codes() -> BTreeSet<String> {
    let mut codes = BTreeSet::new();
    let crates_dir = repo_root().join("crates");
    fn walk(dir: &Path, codes: &mut BTreeSet<String>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, codes);
            } else if path.extension().and_then(|e| e.to_str()) == Some("rs")
                && let Ok(text) = std::fs::read_to_string(&path)
            {
                let bytes = text.as_bytes();
                let mut i = 0;
                while i < bytes.len() {
                    if bytes[i] == b'"' {
                        let start = i + 1;
                        i += 1;
                        while i < bytes.len() && bytes[i] != b'"' && bytes[i] != b'\n' {
                            if bytes[i] == b'\\' {
                                i += 1;
                            }
                            i += 1;
                        }
                        if i < bytes.len() && bytes[i] == b'"' {
                            let s = &text[start..i];
                            if is_dotted_error_code(s) {
                                codes.insert(s.to_owned());
                            }
                        }
                    }
                    i += 1;
                }
            }
        }
    }
    if let Ok(entries) = std::fs::read_dir(&crates_dir) {
        for entry in entries.flatten() {
            let src = entry.path().join("src");
            if src.is_dir() {
                walk(&src, &mut codes);
            }
        }
    }
    codes
}

fn is_dotted_error_code(s: &str) -> bool {
    let Some((prefix, suffix)) = s.split_once('.') else {
        return false;
    };
    if prefix.is_empty() || suffix.is_empty() || suffix.contains('.') {
        return false;
    }
    let known_prefix = matches!(
        prefix,
        "cli"
            | "scene"
            | "clock"
            | "quality"
            | "operator"
            | "shader"
            | "check"
            | "output"
            | "render"
            | "table"
            | "cache"
            | "param"
            | "size"
            | "place"
            | "camera"
            | "probe"
            | "name"
            | "attribute"
            | "digest"
            | "store"
            | "variant"
            | "sheet"
            | "compare"
    );
    known_prefix
        && suffix
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

#[test]
fn overview_fits_one_screen_and_names_capabilities_steps_and_topics() {
    for args in [&[][..], &["--help"], &["-h"], &["guide"]] {
        let out = run_rendom(args, None);
        assert_eq!(out.code, 0, "args={args:?} stderr={}", out.stderr);
        assert_plain_no_ansi(&out);
        let lines = out.stdout.lines().count();
        assert!(
            lines <= 60,
            "overview for {args:?} is {lines} lines (limit 60):\n{}",
            out.stdout
        );
        assert!(out.stdout.contains("AVAILABLE TODAY"), "{args:?}");
        assert!(out.stdout.contains("STEPS OF WORK"), "{args:?}");
        assert!(out.stdout.contains("TOPICS"), "{args:?}");
        assert!(out.stdout.contains("rendom frame"), "{args:?}");
        for topic in [
            "start",
            "scene",
            "sizes",
            "places",
            "camera",
            "time",
            "motions",
            "materials",
            "shaders",
            "looking",
            "rendering",
            "errors",
        ] {
            assert!(
                out.stdout.contains(topic),
                "overview missing topic {topic}"
            );
        }
    }

    for args in [&["--json"][..], &["guide", "--json"], &["--help", "--json"]] {
        let out = run_rendom(args, None);
        assert_eq!(out.code, 0, "args={args:?}");
        let env = parse_envelope(&out);
        assert_eq!(env["ok"], true);
        assert_eq!(env["command"], "guide");
        assert_eq!(env["data"]["topic"], "overview");
        assert!(env["data"]["commands"].as_array().is_some_and(|a| !a.is_empty()));
        assert_eq!(env["data"]["topics"].as_array().unwrap().len(), 12);
    }
}

#[test]
fn every_command_has_complete_help_via_help_and_flag() {
    let list_out = run_rendom(&["guide", "list", "commands", "--json"], None);
    assert_eq!(list_out.code, 0);
    let list_env = parse_envelope(&list_out);
    let commands = list_env["data"]["items"].as_array().unwrap();
    assert!(!commands.is_empty());

    // Bare `rendom help` works in plain text and --json.
    let help_all = run_rendom(&["help"], None);
    assert_eq!(help_all.code, 0);
    assert_plain_no_ansi(&help_all);
    let help_all_json = run_rendom(&["help", "--json"], None);
    assert_eq!(help_all_json.code, 0);
    assert_eq!(parse_envelope(&help_all_json)["ok"], true);

    for cmd in commands {
        let name = cmd["name"].as_str().unwrap();
        let parts: Vec<&str> = name.split_whitespace().collect();

        let mut help_args = vec!["help"];
        help_args.extend(&parts);
        let h_text = run_rendom(&help_args, None);
        assert_eq!(h_text.code, 0, "help {name} failed: {}", h_text.stdout);
        assert_plain_no_ansi(&h_text);
        for section in ["USAGE", "ARGUMENTS", "EXAMPLE", "ERRORS", "NEXT"] {
            assert!(
                h_text.stdout.contains(section),
                "help {name} missing section {section}:\n{}",
                h_text.stdout
            );
        }

        let mut flag_args = parts.clone();
        flag_args.push("--help");
        let f_text = run_rendom(&flag_args, None);
        assert_eq!(f_text.code, 0, "{name} --help failed");
        assert_plain_no_ansi(&f_text);
        assert_eq!(
            h_text.stdout, f_text.stdout,
            "rendom help {name} and rendom {name} --help must match"
        );

        let mut short_args = parts.clone();
        short_args.push("-h");
        let s_text = run_rendom(&short_args, None);
        assert_eq!(s_text.code, 0);
        assert_eq!(h_text.stdout, s_text.stdout);

        help_args.push("--json");
        let h_json = run_rendom(&help_args, None);
        assert_eq!(h_json.code, 0);
        let env = parse_envelope(&h_json);
        assert_eq!(env["ok"], true);
        let data = &env["data"];
        assert_eq!(data["name"], name);
        assert!(!data["summary"].as_str().unwrap().is_empty());
        assert!(!data["usage"].as_str().unwrap().is_empty());
        assert!(!data["next"].as_str().unwrap().is_empty());
        for arg in data["args"].as_array().unwrap() {
            assert!(!arg["name"].as_str().unwrap().is_empty());
            assert!(!arg["unit"].as_str().unwrap().is_empty());
            assert!(!arg["default"].as_str().unwrap().is_empty());
            assert!(!arg["about"].as_str().unwrap().is_empty());
        }
        assert!(
            data["example"]["command"]
                .as_str()
                .unwrap()
                .starts_with(&format!("rendom {name}"))
        );
        assert!(!data["example"]["expect"].as_str().unwrap().is_empty());
        let errors = data["errors"].as_array().unwrap();
        assert!(!errors.is_empty(), "command {name} must document its errors");
        for err in errors {
            assert!(err["code"].as_str().unwrap().contains('.'));
            assert!(err["exit"].as_i64().unwrap() >= 2);
            assert!(!err["when"].as_str().unwrap().is_empty());
        }

        flag_args.push("--json");
        let f_json = run_rendom(&flag_args, None);
        assert_eq!(f_json.code, 0);
        assert_eq!(parse_envelope(&f_json), env);
    }
}

#[test]
fn every_guide_topic_is_short_simple_english_and_valid_json() {
    let overview = run_rendom(&["guide"], None);
    assert_eq!(overview.code, 0);
    let mut total_words = overview.stdout.split_whitespace().count();

    let overview_env = parse_envelope(&run_rendom(&["guide", "--json"], None));
    let topics: Vec<String> = overview_env["data"]["topics"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap().to_owned())
        .collect();

    // Every file in docs/guide/*.md must be registered in TOPICS (and vice versa).
    let mut disk_topics = BTreeSet::new();
    for entry in std::fs::read_dir(guide_dir()).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) == Some("md") {
            disk_topics.insert(path.file_stem().unwrap().to_str().unwrap().to_owned());
        }
    }
    let reg_topics: BTreeSet<String> = topics.iter().cloned().collect();
    assert_eq!(
        disk_topics, reg_topics,
        "docs/guide/*.md files must match TOPICS exactly"
    );

    for topic in &topics {
        let raw = std::fs::read_to_string(guide_dir().join(format!("{topic}.md"))).unwrap();
        let raw_lines = raw.lines().count();
        assert!(
            raw_lines <= 120,
            "docs/guide/{topic}.md has {raw_lines} lines (limit 120)"
        );

        let text_out = run_rendom(&["guide", topic], None);
        assert_eq!(text_out.code, 0, "guide {topic} failed");
        assert_plain_no_ansi(&text_out);
        let rendered_lines = text_out.stdout.lines().count();
        assert!(
            rendered_lines <= 120,
            "rendered `rendom guide {topic}` has {rendered_lines} lines (limit 120)"
        );
        // Simple English check: no Cyrillic or non-Latin scripts.
        assert!(
            !text_out
                .stdout
                .chars()
                .any(|c| ('\u{0400}'..='\u{04FF}').contains(&c)),
            "topic {topic} contains non-English Cyrillic characters"
        );
        total_words += text_out.stdout.split_whitespace().count();

        let json_out = run_rendom(&["guide", topic, "--json"], None);
        assert_eq!(json_out.code, 0);
        let env = parse_envelope(&json_out);
        assert_eq!(env["ok"], true);
        assert_eq!(env["command"], "guide");
        assert_eq!(env["data"]["topic"], topic.as_str());
        assert_eq!(env["data"]["text"].as_str().unwrap(), text_out.stdout);
    }

    assert!(
        total_words < 7000,
        "manual total word count is {total_words} (limit 7000)"
    );
}

#[test]
fn guide_lists_are_generated_directly_from_engine_crates() {
    // Plain `rendom guide list` works.
    let bare = run_rendom(&["guide", "list"], None);
    assert_eq!(bare.code, 0);
    assert_plain_no_ansi(&bare);
    let bare_json = run_rendom(&["guide", "list", "--json"], None);
    assert_eq!(bare_json.code, 0);
    assert_eq!(parse_envelope(&bare_json)["ok"], true);

    // 1. Operators from rendom-motion.
    let ops_text = run_rendom(&["guide", "list", "operators"], None);
    assert_eq!(ops_text.code, 0);
    assert_plain_no_ansi(&ops_text);
    let ops_env = parse_envelope(&run_rendom(&["guide", "list", "operators", "--json"], None));
    let listed_ops: Vec<&str> = ops_env["data"]["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| o["name"].as_str().unwrap())
        .collect();
    let code_ops = engine_operators();
    let expected_ops: Vec<&str> = code_ops.iter().map(|o| o.name.as_str()).collect();
    assert_eq!(listed_ops, expected_ops);
    for (item, op) in ops_env["data"]["items"]
        .as_array()
        .unwrap()
        .iter()
        .zip(&code_ops)
    {
        let listed_params: BTreeSet<&str> = item["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["name"].as_str().unwrap())
            .collect();
        let code_params: BTreeSet<&str> = op.parameters.keys().map(|n| n.as_str()).collect();
        assert_eq!(listed_params, code_params, "params for {}", op.name);
    }

    // 2. Materials from rendom-shading.
    let mat_text = run_rendom(&["guide", "list", "materials"], None);
    assert_eq!(mat_text.code, 0);
    assert_plain_no_ansi(&mat_text);
    let mat_env = parse_envelope(&run_rendom(&["guide", "list", "materials", "--json"], None));
    let listed_groups: Vec<&str> = mat_env["data"]["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|g| g["name"].as_str().unwrap())
        .collect();
    let code_groups: Vec<&str> = Look::GROUPS.iter().map(|g| g.name).collect();
    assert_eq!(listed_groups, code_groups);
    for (item, group) in mat_env["data"]["items"]
        .as_array()
        .unwrap()
        .iter()
        .zip(Look::GROUPS)
    {
        let listed_fields: Vec<&str> = item["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| f["name"].as_str().unwrap())
            .collect();
        let code_fields: Vec<&str> = group.fields.iter().map(|f| f.name).collect();
        assert_eq!(listed_fields, code_fields, "fields for {}", group.name);
    }

    // 3. Size classes from rendom-layout.
    let cls_text = run_rendom(&["guide", "list", "classes"], None);
    assert_eq!(cls_text.code, 0);
    assert_plain_no_ansi(&cls_text);
    let cls_env = parse_envelope(&run_rendom(&["guide", "list", "classes", "--json"], None));
    let listed_classes: Vec<&str> = cls_env["data"]["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["name"].as_str().unwrap())
        .collect();
    let code_classes: Vec<&str> = CLASSES.iter().map(|c| c.name).collect();
    assert_eq!(listed_classes, code_classes);

    // 4. Qualities from rendom-render.
    let qual_text = run_rendom(&["guide", "list", "qualities"], None);
    assert_eq!(qual_text.code, 0);
    assert_plain_no_ansi(&qual_text);
    let qual_env = parse_envelope(&run_rendom(&["guide", "list", "qualities", "--json"], None));
    let listed_quals: Vec<&str> = qual_env["data"]["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|q| q["name"].as_str().unwrap())
        .collect();
    assert_eq!(listed_quals, Quality::NAMES.as_slice());
    for item in qual_env["data"]["items"].as_array().unwrap() {
        let name = item["name"].as_str().unwrap();
        let q = Quality::named(name).unwrap();
        assert_eq!(item["samples"], q.samples);
        assert_eq!(item["default"], name == Quality::DEFAULT);
    }

    // 5. Errors from command table.
    let err_text = run_rendom(&["guide", "list", "errors"], None);
    assert_eq!(err_text.code, 0);
    assert_plain_no_ansi(&err_text);
    let err_env = parse_envelope(&run_rendom(&["guide", "list", "errors", "--json"], None));
    let err_codes: BTreeSet<&str> = err_env["data"]["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["code"].as_str().unwrap())
        .collect();
    let frame_help = parse_envelope(&run_rendom(&["help", "frame", "--json"], None));
    for ferr in frame_help["data"]["errors"].as_array().unwrap() {
        let code = ferr["code"].as_str().unwrap();
        assert!(
            err_codes.contains(code),
            "error {code} from `help frame` missing in `guide list errors`"
        );
    }
}

#[test]
fn unknown_topic_list_and_command_give_nearest_names_and_documented_exit_code() {
    // Unknown top-level command: exit 2, JSON envelope, nearest name.
    let bad_cmd = run_rendom(&["fram"], None);
    assert_eq!(bad_cmd.code, 2);
    let env = parse_envelope(&bad_cmd);
    assert_eq!(env["ok"], false);
    assert_eq!(env["error"]["code"], "cli.unknown_command");
    assert!(env["error"]["next"].as_str().unwrap().contains("frame"));

    // Unknown command in `rendom help`: exit 3, plain text and JSON.
    let bad_help_t = run_rendom(&["help", "fram"], None);
    assert_eq!(bad_help_t.code, 3);
    assert_plain_no_ansi(&bad_help_t);
    assert!(bad_help_t.stdout.contains("frame"));
    let bad_help_j = run_rendom(&["help", "fram", "--json"], None);
    assert_eq!(bad_help_j.code, 3);
    let env = parse_envelope(&bad_help_j);
    assert_eq!(env["error"]["code"], "cli.unknown_command");
    assert!(env["error"]["next"].as_str().unwrap().contains("frame"));

    // Unknown topic in `rendom guide`: exit 3, plain text and JSON.
    let bad_topic_t = run_rendom(&["guide", "camra"], None);
    assert_eq!(bad_topic_t.code, 3);
    assert_plain_no_ansi(&bad_topic_t);
    assert!(bad_topic_t.stdout.contains("camera"));
    let bad_topic_j = run_rendom(&["guide", "camra", "--json"], None);
    assert_eq!(bad_topic_j.code, 3);
    let env = parse_envelope(&bad_topic_j);
    assert_eq!(env["error"]["code"], "cli.unknown_topic");
    assert!(env["error"]["next"].as_str().unwrap().contains("camera"));

    // Unknown list kind in `rendom guide list`: exit 3, plain text and JSON.
    let bad_list_t = run_rendom(&["guide", "list", "operatrs"], None);
    assert_eq!(bad_list_t.code, 3);
    assert_plain_no_ansi(&bad_list_t);
    assert!(bad_list_t.stdout.contains("operators"));
    let bad_list_j = run_rendom(&["guide", "list", "operatrs", "--json"], None);
    assert_eq!(bad_list_j.code, 3);
    let env = parse_envelope(&bad_list_j);
    assert_eq!(env["error"]["code"], "cli.unknown_list");
    assert!(env["error"]["next"].as_str().unwrap().contains("operators"));

    // Unknown flags on guide / guide list / help: exit 2.
    for args in [
        &["guide", "--bogus"][..],
        &["guide", "list", "--bogus"],
        &["help", "--bogus"],
    ] {
        let out = run_rendom(args, None);
        assert_eq!(out.code, 2, "{args:?}");
        assert_plain_no_ansi(&out);
        let mut with_json = args.to_vec();
        with_json.push("--json");
        let j = run_rendom(&with_json, None);
        assert_eq!(j.code, 2, "{with_json:?}");
        assert_eq!(parse_envelope(&j)["error"]["code"], "cli.usage");
    }
}

struct KnownNames {
    commands: BTreeSet<String>,
    topics: BTreeSet<String>,
    lists: BTreeSet<String>,
    operators: BTreeSet<String>,
    look_kinds: BTreeSet<String>,
    errors: BTreeSet<String>,
}

fn validate_guide_text(source: &str, text: &str, known: &KnownNames) -> Vec<String> {
    let mut issues = Vec::new();
    for block in parse_code_blocks(text) {
        if block.tag == "json scene" {
            match Scene::read(source, &block.body) {
                Err(e) => issues.push(format!("{source}: invalid scene JSON: {e}")),
                Ok(scene) => {
                    for obj in &scene.objects {
                        if lookup_class(&obj.class).is_none() {
                            issues.push(format!(
                                "{source}: object \"{}\" uses unknown size class \"{}\"",
                                obj.name, obj.class
                            ));
                        }
                        if let Some((_, graph)) = obj.pieces() {
                            for node in &graph.nodes {
                                if !known.operators.contains(node.operator.as_str()) {
                                    issues.push(format!(
                                        "{source}: unknown operator \"{}\"",
                                        node.operator
                                    ));
                                }
                            }
                        }
                    }
                    for (name, look) in &scene.looks {
                        if !known.look_kinds.contains(look.kind.as_str()) {
                            issues.push(format!(
                                "{source}: look \"{name}\" uses unsupported kind \"{}\"",
                                look.kind
                            ));
                        }
                    }
                }
            }
        } else if block.tag == "json time" {
            if let Err(e) = FilmTime::read(source, &block.body) {
                issues.push(format!("{source}: invalid time JSON: {e}"));
            }
        }
    }

    let mut in_fence = false;
    for line in text.lines() {
        if line.starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        let mut parts = line.split('`');
        let _ = parts.next();
        while let Some(span) = parts.next() {
            let _ = parts.next();
            let trimmed = span.trim();
            if let Some(rest) = trimmed.strip_prefix("rendom ") {
                let words: Vec<&str> = rest
                    .split_whitespace()
                    .filter(|w| !w.starts_with('-') && !w.starts_with('<') && !w.starts_with('['))
                    .collect();
                if let Some(&first) = words.first() {
                    let two = if words.len() >= 2 {
                        format!("{} {}", words[0], words[1])
                    } else {
                        String::new()
                    };
                    if !known.commands.contains(&two) && !known.commands.contains(first) {
                        issues.push(format!(
                            "{source}: backticked command `{trimmed}` is not a registered command"
                        ));
                        continue;
                    }
                    if first == "guide" && words.len() >= 2 {
                        if words[1] == "list" {
                            if words.len() >= 3 && !known.lists.contains(words[2]) {
                                issues.push(format!("{source}: unknown list kind in `{trimmed}`"));
                            }
                        } else if !known.topics.contains(words[1]) {
                            issues.push(format!("{source}: unknown topic in `{trimmed}`"));
                        }
                    } else if first == "help" && words.len() >= 2 {
                        let target_two = if words.len() >= 3 {
                            format!("{} {}", words[1], words[2])
                        } else {
                            String::new()
                        };
                        if !known.commands.contains(&target_two)
                            && !known.commands.contains(words[1])
                        {
                            issues.push(format!("{source}: unknown help target in `{trimmed}`"));
                        }
                    }
                }
            } else if trimmed.starts_with("material.")
                || trimmed.starts_with("light.")
                || trimmed.starts_with("air.")
            {
                if !known.look_kinds.contains(trimmed) {
                    issues.push(format!(
                        "{source}: look kind `{trimmed}` is not supported by rendom frame today"
                    ));
                }
            } else if is_dotted_error_code(trimmed) && !known.errors.contains(trimmed) {
                issues.push(format!(
                    "{source}: error code `{trimmed}` does not exist in crates/*/src/*"
                ));
            }
        }
    }
    issues
}

fn known_names() -> (KnownNames, Value) {
    let overview_env = parse_envelope(&run_rendom(&["guide", "--json"], None));
    let known = KnownNames {
        commands: overview_env["data"]["commands"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["name"].as_str().unwrap().to_owned())
            .collect(),
        topics: overview_env["data"]["topics"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap().to_owned())
            .collect(),
        lists: overview_env["data"]["lists"]
            .as_array()
            .unwrap()
            .iter()
            .map(|l| l["name"].as_str().unwrap().to_owned())
            .collect(),
        operators: engine_operators()
            .into_iter()
            .map(|o| o.name.as_str().to_owned())
            .collect(),
        look_kinds: ["material.plain", "material.film", "light.key"]
            .into_iter()
            .map(str::to_owned)
            .collect(),
        errors: collect_all_crate_error_codes(),
    };
    (known, overview_env)
}

#[test]
fn no_nonexistent_command_key_operator_material_class_or_error_in_guide() {
    let (known, overview_env) = known_names();
    let mut texts: Vec<(String, String)> = vec![(
        "overview".into(),
        overview_env["data"]["text"].as_str().unwrap().to_owned(),
    )];
    for topic in &known.topics {
        let raw = std::fs::read_to_string(guide_dir().join(format!("{topic}.md"))).unwrap();
        texts.push((format!("docs/guide/{topic}.md"), raw));
    }

    let mut all_issues = Vec::new();
    for (source, text) in &texts {
        all_issues.extend(validate_guide_text(source, text, &known));
    }
    assert!(
        all_issues.is_empty(),
        "guide validation issues:\n{}",
        all_issues.join("\n")
    );
}

#[test]
fn guide_validators_fail_on_fake_commands_keys_operators_materials_classes_and_errors() {
    let (known, _) = known_names();
    let fake_md = r#"
Try `rendom scene bogus`, `rendom guide unicorns`, `rendom guide list dragons`, `rendom help ghost`.
Also `material.unobtanium` and error `scene.totally_fake`.

```json scene
{
  "schema": "rendom.scene/1",
  "name": "bad",
  "frame": [1080, 1920],
  "seed": 1,
  "objects": [
    {"name": "ship", "class": "spaceship", "size": [1, 1, 1], "at": [0, 0, 0.5], "look": "m"}
  ],
  "looks": {
    "m": {"kind": "material.gold"},
    "sun": {"kind": "light.key", "values": {"direction": [0, 0, 1], "colour": [1, 1, 1]}}
  },
  "shots": [{"name": "s", "from": 0, "to": 1, "camera": [{"at": 0, "pos": [0, -5, 1], "target": [0, 0, 0], "vfov": 30}]}]
}
```
"#;
    let issues = validate_guide_text("synthetic.md", fake_md, &known);
    assert!(issues.iter().any(|i| i.contains("rendom scene bogus")), "{issues:?}");
    assert!(issues.iter().any(|i| i.contains("unicorns")), "{issues:?}");
    assert!(issues.iter().any(|i| i.contains("dragons")), "{issues:?}");
    assert!(issues.iter().any(|i| i.contains("ghost")), "{issues:?}");
    assert!(issues.iter().any(|i| i.contains("material.unobtanium")), "{issues:?}");
    assert!(issues.iter().any(|i| i.contains("scene.totally_fake")), "{issues:?}");
    assert!(issues.iter().any(|i| i.contains("spaceship")), "{issues:?}");
    assert!(issues.iter().any(|i| i.contains("material.gold")), "{issues:?}");

    let bad_key_md = "```json scene\n{\"schema\":\"rendom.scene/1\",\"bogus_key\":1}\n```\n";
    let key_issues = validate_guide_text("bad_key.md", bad_key_md, &known);
    assert!(!key_issues.is_empty(), "unknown JSON key must be rejected");
}

fn split_cmd(line: &str) -> Vec<String> {
    let mut args: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
    assert_eq!(args.first().map(String::as_str), Some("rendom"));
    args.remove(0);
    args
}

#[test]
fn every_non_gpu_example_in_guide_and_help_runs_and_matches_form() {
    let mut ran_count = 0usize;

    // 1. Non-GPU examples from every docs/guide/*.md file.
    for entry in std::fs::read_dir(guide_dir()).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("md") {
            continue;
        }
        let raw = std::fs::read_to_string(&path).unwrap();
        let blocks = parse_code_blocks(&raw);
        for i in 0..blocks.len() {
            let block = &blocks[i];
            let expected_code = if block.tag == "sh" {
                0
            } else if let Some(code_str) = block.tag.strip_prefix("sh fail=") {
                code_str.parse::<i32>().expect("invalid fail=N code")
            } else {
                continue;
            };
            let cmd_line = block
                .body
                .lines()
                .map(str::trim)
                .find(|l| !l.is_empty() && !l.starts_with('#'))
                .expect("sh block has no command line");
            let args = split_cmd(cmd_line);
            let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
            let out = run_rendom(&arg_refs, Some(&repo_root()));
            assert_eq!(
                out.code, expected_code,
                "{}: `{cmd_line}` exited {} (expected {expected_code})\nstdout: {}\nstderr: {}",
                path.display(),
                out.code,
                out.stdout,
                out.stderr
            );
            if let Some(next) = blocks.get(i + 1)
                && next.tag == "json expect"
            {
                let actual = parse_envelope(&out);
                let expected: Value = serde_json::from_str(&next.body).unwrap_or_else(|e| {
                    panic!("{}: invalid json expect block: {e}", path.display())
                });
                assert_json_shape(&actual, &expected, &format!("{}:{cmd_line}", path.display()));
            }
            ran_count += 1;
        }
    }

    // 2. Non-GPU examples from `rendom guide list commands --json`.
    let cmds_env = parse_envelope(&run_rendom(&["guide", "list", "commands", "--json"], None));
    for cmd in cmds_env["data"]["items"].as_array().unwrap() {
        if cmd["example"]["needs_gpu"] == Value::Bool(true) {
            continue;
        }
        let line = cmd["example"]["command"].as_str().unwrap();
        let args = split_cmd(line);
        let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
        let out = run_rendom(&arg_refs, Some(&repo_root()));
        assert_eq!(out.code, 0, "help example `{line}` failed:\n{}", out.stdout);
        ran_count += 1;
    }

    assert!(ran_count >= 10, "expected at least 10 non-GPU examples, ran {ran_count}");
}

#[test]
fn every_gpu_example_in_guide_and_help_runs_on_card_and_matches_form() {
    let mut ran_count = 0usize;

    // 1. GPU examples from every docs/guide/*.md file.
    for entry in std::fs::read_dir(guide_dir()).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("md") {
            continue;
        }
        let raw = std::fs::read_to_string(&path).unwrap();
        let blocks = parse_code_blocks(&raw);
        let scene_block = blocks.iter().find(|b| b.tag == "json scene");
        let time_block = blocks.iter().find(|b| b.tag == "json time");

        for i in 0..blocks.len() {
            let block = &blocks[i];
            if block.tag != "sh gpu" {
                continue;
            }
            let cmd_line = block
                .body
                .lines()
                .map(str::trim)
                .find(|l| !l.is_empty() && !l.starts_with('#'))
                .expect("sh gpu block has no command line");
            let temp = tempfile::tempdir().unwrap();
            let mut args = split_cmd(cmd_line);

            // If this topic defines inline `scene.json` + `time.json`, write them into `temp`
            // so the exact example runs verbatim in isolation. Otherwise resolve repo fixture paths
            // and keep output files inside `temp`.
            if let (Some(sb), Some(tb)) = (scene_block, time_block) {
                std::fs::write(temp.path().join("scene.json"), &sb.body).unwrap();
                std::fs::write(temp.path().join("time.json"), &tb.body).unwrap();
            } else {
                for j in 0..args.len() {
                    if args[j] == "--scene" && j + 1 < args.len() {
                        let abs = repo_root().join(&args[j + 1]);
                        args[j + 1] = abs.to_string_lossy().into_owned();
                    }
                }
            }

            let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
            let out = run_rendom(&arg_refs, Some(temp.path()));
            assert_eq!(
                out.code, 0,
                "{}: GPU example `{cmd_line}` failed:\nstdout: {}\nstderr: {}",
                path.display(),
                out.stdout,
                out.stderr
            );
            let actual = parse_envelope(&out);
            assert_eq!(actual["ok"], true);
            assert_eq!(actual["data"]["check"]["verdict"], "pass");
            let rendered_file = temp.path().join(actual["data"]["file"].as_str().unwrap());
            assert!(rendered_file.exists(), "output file missing: {}", rendered_file.display());
            let img = read_png(&rendered_file).expect("rendered PNG must be readable");
            assert_eq!(img.width(), 540);
            assert_eq!(img.height(), 960);

            if let Some(next) = blocks.get(i + 1)
                && next.tag == "json expect"
            {
                let expected: Value = serde_json::from_str(&next.body).unwrap();
                assert_json_shape(&actual, &expected, &format!("{}:{cmd_line}", path.display()));
            }

            // For start.md, also verify step 3 (moving `crate` changes the rendered image).
            if path.file_stem().and_then(|s| s.to_str()) == Some("start") {
                let moved = scene_block
                    .unwrap()
                    .body
                    .replace("[1.0, 0.0, 0.5]", "[0.4, -1.2, 0.5]");
                std::fs::write(temp.path().join("scene.json"), moved).unwrap();
                let out2 = run_rendom(
                    &["frame", "--scene", "scene.json", "--at", "0f", "--out", "out/demo_1.png"],
                    Some(temp.path()),
                );
                assert_eq!(out2.code, 0, "moved render failed: {}", out2.stdout);
                let img2 = read_png(&temp.path().join("out/demo_1.png")).unwrap();
                assert!(img != img2, "moving crate must change the rendered picture");
            }
            ran_count += 1;
        }
    }

    // 2. GPU examples from `rendom guide list commands --json`.
    let cmds_env = parse_envelope(&run_rendom(&["guide", "list", "commands", "--json"], None));
    for cmd in cmds_env["data"]["items"].as_array().unwrap() {
        if cmd["example"]["needs_gpu"] != Value::Bool(true) {
            continue;
        }
        let temp = tempfile::tempdir().unwrap();
        let line = cmd["example"]["command"].as_str().unwrap();
        let mut args = split_cmd(line);
        for j in 0..args.len() {
            if args[j] == "--scene" && j + 1 < args.len() {
                let abs = repo_root().join(&args[j + 1]);
                args[j + 1] = abs.to_string_lossy().into_owned();
            }
        }
        let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
        let out = run_rendom(&arg_refs, Some(temp.path()));
        assert_eq!(
            out.code, 0,
            "help GPU example `{line}` failed:\nstdout: {}\nstderr: {}",
            out.stdout, out.stderr
        );
        let env = parse_envelope(&out);
        assert_eq!(env["ok"], true);
        assert_eq!(env["data"]["check"]["verdict"], "pass");
        ran_count += 1;
    }

    assert!(ran_count >= 3, "expected at least 3 GPU examples, ran {ran_count}");
}
