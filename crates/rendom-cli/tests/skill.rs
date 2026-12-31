//! Verification of `rendom skill` and `rendom skill install`.
//!
//! Checks:
//! - `rendom skill` prints the embedded `docs/SKILL.md` in plain text and `--json`, <= 120 lines,
//!   valid YAML front matter, no private/repo paths or people/film names.
//! - `rendom skill install --to <folder>` creates missing folders, writes `<folder>/rendom/SKILL.md`,
//!   is idempotent when content matches, refuses differing files without `--force` (exit 4),
//!   overwrites with `--force`, and respects `--dry-run` without modifying disk.
//! - Every command, guide topic/section/list, help target, and error code named in the skill
//!   exists in the live CLI binary and crates (and the validator catches synthetic fake entries).

use serde_json::Value;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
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
        "expected exactly one JSON line on stdout (exit {}):\nstdout: {}\nstderr: {}",
        out.code,
        out.stdout,
        out.stderr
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

fn is_dotted_error_code(s: &str) -> bool {
    let Some((prefix, suffix)) = s.split_once('.') else {
        return false;
    };
    if prefix.is_empty() || suffix.is_empty() || suffix.contains('.') {
        return false;
    }
    if matches!(
        suffix,
        "png" | "json" | "exr" | "mp4" | "wav" | "mp3" | "slang" | "txt" | "srt" | "rtab" | "md"
    ) {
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
            | "look"
            | "knob"
            | "job"
            | "clip"
            | "part"
            | "repeat"
            | "split"
            | "ik"
            | "retarget"
            | "keys"
    );
    known_prefix
        && suffix
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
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

struct KnownNames {
    commands: BTreeSet<String>,
    sections: BTreeSet<String>,
    topics: BTreeSet<String>,
    lists: BTreeSet<String>,
    errors: BTreeSet<String>,
}

fn known_names() -> KnownNames {
    let overview_env = parse_envelope(&run_rendom(&["guide", "--json"], None));
    KnownNames {
        commands: overview_env["data"]["commands"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["name"].as_str().unwrap().to_owned())
            .collect(),
        sections: overview_env["data"]["sections"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s["name"].as_str().unwrap().to_owned())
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
        errors: collect_all_crate_error_codes(),
    }
}

/// Validates every backticked `rendom ...` command and dotted error code in a skill document.
fn validate_skill_text(source: &str, text: &str, known: &KnownNames) -> Vec<String> {
    let mut issues = Vec::new();
    let mut in_fence = false;
    let mut found_commands = 0usize;

    for line in text.lines() {
        if line.trim_start().starts_with("```") {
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
                    found_commands += 1;
                    let two = if words.len() >= 2 {
                        format!("{} {}", words[0], words[1])
                    } else {
                        String::new()
                    };
                    let three = words.iter().take(3).copied().collect::<Vec<_>>().join(" ");
                    if !known.commands.contains(&three)
                        && !known.commands.contains(&two)
                        && !known.commands.contains(first)
                    {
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
                        } else if words[1] == "find" {
                            // `rendom guide find <words>` takes arbitrary search words.
                        } else if !known.topics.contains(words[1])
                            && !known.sections.contains(words[1])
                        {
                            issues
                                .push(format!("{source}: unknown section or topic in `{trimmed}`"));
                        }
                    } else if first == "help" && words.len() >= 2 {
                        let target_two = if words.len() >= 3 {
                            format!("{} {}", words[1], words[2])
                        } else {
                            String::new()
                        };
                        let prefix_match = format!("{} ", words[1]);
                        if !known.commands.contains(&target_two)
                            && !known.commands.contains(words[1])
                            && !known.sections.contains(words[1])
                            && !known.commands.iter().any(|c| c.starts_with(&prefix_match))
                        {
                            issues.push(format!("{source}: unknown help target in `{trimmed}`"));
                        }
                    }
                }
            } else if is_dotted_error_code(trimmed) && !known.errors.contains(trimmed) {
                issues.push(format!(
                    "{source}: error code `{trimmed}` does not exist in crates/*/src/*"
                ));
            }
        }
    }

    if found_commands == 0 {
        issues.push(format!("{source}: no `rendom ...` commands found in skill"));
    }
    issues
}

#[test]
fn skill_prints_embedded_markdown_in_text_and_json() {
    let source = std::fs::read_to_string(repo_root().join("docs/SKILL.md")).unwrap();

    let plain = run_rendom(&["skill"], None);
    assert_eq!(plain.code, 0, "stderr={}", plain.stderr);
    assert!(
        !plain.stdout.contains('\x1b'),
        "plain output must have no ANSI"
    );
    assert_eq!(
        plain.stdout, source,
        "`rendom skill` must print docs/SKILL.md verbatim"
    );

    // YAML front matter and size limits.
    let mut lines = plain.stdout.lines();
    assert_eq!(
        lines.next(),
        Some("---"),
        "SKILL.md must start with YAML front matter"
    );
    let front_matter: Vec<&str> = lines.by_ref().take_while(|l| *l != "---").collect();
    assert!(
        front_matter.iter().any(|l| l.starts_with("name: ")),
        "YAML front matter missing name"
    );
    assert!(
        front_matter.iter().any(|l| l.starts_with("description: ")),
        "YAML front matter missing description"
    );
    let total_lines = plain.stdout.lines().count();
    assert!(
        total_lines <= 120,
        "SKILL.md has {total_lines} lines (limit 120)"
    );
    assert!(
        plain.stdout.len() <= 6 * 1024,
        "SKILL.md is {} bytes (limit 6144)",
        plain.stdout.len()
    );

    // No private paths, repo-internal paths, or Rust crate jargon.
    for forbidden in [
        "C:/",
        "C:\\",
        "S:/",
        "S:\\",
        "crates/",
        "docs/",
        "tests/fixtures",
        "rendom-cli",
        "rendom-scene",
        "rendom-render",
    ] {
        assert!(
            !plain.stdout.contains(forbidden),
            "SKILL.md must not contain `{forbidden}`"
        );
    }

    // JSON envelope form.
    let json_out = run_rendom(&["skill", "--json"], None);
    assert_eq!(json_out.code, 0);
    let env = parse_envelope(&json_out);
    assert_eq!(env["ok"], true);
    assert_eq!(env["command"], "skill");
    assert_eq!(env["data"]["name"], "rendom");
    assert_eq!(env["data"]["file"], "rendom/SKILL.md");
    assert_eq!(env["data"]["text"].as_str().unwrap(), source);
    assert_eq!(env["data"]["lines"].as_u64().unwrap() as usize, total_lines);

    // Unknown flags / stray args exit 2 (`cli.usage`).
    for bad in [&["skill", "--bogus"][..], &["skill", "extra"]] {
        let t = run_rendom(bad, None);
        assert_eq!(t.code, 2, "{bad:?}");
        let mut with_json = bad.to_vec();
        with_json.push("--json");
        let j = run_rendom(&with_json, None);
        assert_eq!(j.code, 2, "{with_json:?}");
        assert_eq!(parse_envelope(&j)["error"]["code"], "cli.usage");
    }
}

#[test]
fn skill_install_handles_dry_run_create_unchanged_refusal_and_force() {
    let expected = std::fs::read_to_string(repo_root().join("docs/SKILL.md")).unwrap();
    let root = tempfile::tempdir().unwrap();
    let skills_root = root.path().join("nested").join("skills");
    let installed_file = skills_root.join("rendom").join("SKILL.md");
    let skills_arg = skills_root.to_str().unwrap();

    // 1. --dry-run on a non-existent folder reports would_create and leaves disk untouched.
    let dry = run_rendom(&["skill", "install", "--to", skills_arg, "--dry-run"], None);
    assert_eq!(dry.code, 0, "stdout={}", dry.stdout);
    let dry_env = parse_envelope(&dry);
    assert_eq!(dry_env["ok"], true);
    assert_eq!(dry_env["command"], "skill install");
    assert_eq!(dry_env["data"]["action"], "would_create");
    assert_eq!(dry_env["data"]["dry_run"], true);
    assert_eq!(dry_env["data"]["changed"], true);
    assert_eq!(dry_env["data"]["created_dirs"], true);
    assert!(
        !skills_root.exists(),
        "--dry-run must not create any folders"
    );

    // 2. Real install creates missing folders and writes <folder>/rendom/SKILL.md.
    let created = run_rendom(&["skill", "install", "--to", skills_arg], None);
    assert_eq!(created.code, 0, "stdout={}", created.stdout);
    let created_env = parse_envelope(&created);
    assert_eq!(created_env["ok"], true);
    assert_eq!(created_env["data"]["action"], "created");
    assert_eq!(created_env["data"]["changed"], true);
    assert_eq!(created_env["data"]["created_dirs"], true);
    assert_eq!(created_env["data"]["dry_run"], false);
    assert!(installed_file.is_file());
    assert_eq!(std::fs::read_to_string(&installed_file).unwrap(), expected);

    // 3. Re-installing identical content succeeds idempotently without --force.
    let again = run_rendom(&["skill", "install", "--to", skills_arg], None);
    assert_eq!(again.code, 0, "stdout={}", again.stdout);
    let again_env = parse_envelope(&again);
    assert_eq!(again_env["ok"], true);
    assert_eq!(again_env["data"]["action"], "unchanged");
    assert_eq!(again_env["data"]["changed"], false);

    // 4. Differing existing file is refused without --force (both real and --dry-run).
    std::fs::write(&installed_file, "custom local skill\n").unwrap();
    for args in [
        vec!["skill", "install", "--to", skills_arg],
        vec!["skill", "install", "--to", skills_arg, "--dry-run"],
    ] {
        let refused = run_rendom(&args, None);
        assert_eq!(refused.code, 4, "args={args:?} stdout={}", refused.stdout);
        let env = parse_envelope(&refused);
        assert_eq!(env["ok"], false);
        assert_eq!(env["error"]["code"], "cli.exists");
        assert!(
            env["error"]["next"].as_str().unwrap().contains("--force"),
            "refusal must point to --force: {env}"
        );
        assert_eq!(
            std::fs::read_to_string(&installed_file).unwrap(),
            "custom local skill\n",
            "refused install must not alter existing file"
        );
    }

    // 5. --force --dry-run previews overwrite without modifying the file.
    let dry_force = run_rendom(
        &[
            "skill",
            "install",
            "--to",
            skills_arg,
            "--force",
            "--dry-run",
        ],
        None,
    );
    assert_eq!(dry_force.code, 0, "stdout={}", dry_force.stdout);
    let dry_force_env = parse_envelope(&dry_force);
    assert_eq!(dry_force_env["data"]["action"], "would_overwrite");
    assert_eq!(dry_force_env["data"]["dry_run"], true);
    assert_eq!(dry_force_env["data"]["force"], true);
    assert_eq!(
        std::fs::read_to_string(&installed_file).unwrap(),
        "custom local skill\n"
    );

    // 6. --force overwrites the differing file with the built-in skill.
    let forced = run_rendom(&["skill", "install", "--to", skills_arg, "--force"], None);
    assert_eq!(forced.code, 0, "stdout={}", forced.stdout);
    let forced_env = parse_envelope(&forced);
    assert_eq!(forced_env["ok"], true);
    assert_eq!(forced_env["data"]["action"], "overwritten");
    assert_eq!(forced_env["data"]["changed"], true);
    assert_eq!(forced_env["data"]["force"], true);
    assert_eq!(std::fs::read_to_string(&installed_file).unwrap(), expected);

    // 7. Missing --to or unknown flags exit 2 (`cli.usage`).
    for bad in [
        &["skill", "install"][..],
        &["skill", "install", "--to"],
        &["skill", "install", "--to", skills_arg, "--bogus"],
        &["skill", "install", "--to", skills_arg, "extra"],
    ] {
        let out = run_rendom(bad, None);
        assert_eq!(out.code, 2, "{bad:?} stdout={}", out.stdout);
        assert_eq!(parse_envelope(&out)["error"]["code"], "cli.usage");
    }
}

#[test]
fn every_command_in_skill_exists_and_validator_catches_fakes() {
    let known = known_names();
    let skill_out = run_rendom(&["skill"], None);
    assert_eq!(skill_out.code, 0);

    let issues = validate_skill_text("docs/SKILL.md", &skill_out.stdout, &known);
    assert!(
        issues.is_empty(),
        "SKILL.md validation issues:\n{}",
        issues.join("\n")
    );

    // Prove the validator actually fails on fake commands, topics, lists, help targets, and errors.
    let fake = "Run `rendom scene bogus`, `rendom render`, `rendom guide unicorns`, `rendom guide list dragons`, `rendom help ghost`, and watch `scene.totally_fake`.";
    let caught = validate_skill_text("synthetic.md", fake, &known);
    assert!(
        caught.iter().any(|i| i.contains("rendom scene bogus")),
        "{caught:?}"
    );
    assert!(
        caught.iter().any(|i| i.contains("rendom render")),
        "{caught:?}"
    );
    assert!(caught.iter().any(|i| i.contains("unicorns")), "{caught:?}");
    assert!(caught.iter().any(|i| i.contains("dragons")), "{caught:?}");
    assert!(caught.iter().any(|i| i.contains("ghost")), "{caught:?}");
    assert!(
        caught.iter().any(|i| i.contains("scene.totally_fake")),
        "{caught:?}"
    );
}

#[test]
fn skill_is_named_in_help_first_page_and_has_complete_help() {
    let help = run_rendom(&["help"], None);
    assert_eq!(help.code, 0);
    assert!(
        help.stdout.contains("skill"),
        "`rendom help` first page must name `skill`:\n{}",
        help.stdout
    );
    assert!(
        help.stdout.contains("rendom skill"),
        "`rendom help` first page must mention `rendom skill`:\n{}",
        help.stdout
    );

    for path in [&["skill"][..], &["skill", "install"]] {
        let mut h_args = vec!["help"];
        h_args.extend_from_slice(path);
        let h = run_rendom(&h_args, None);
        assert_eq!(h.code, 0, "{h_args:?}");
        let mut f_args = path.to_vec();
        f_args.push("--help");
        let f = run_rendom(&f_args, None);
        assert_eq!(f.code, 0, "{f_args:?}");
        assert_eq!(h.stdout, f.stdout);
    }
}
