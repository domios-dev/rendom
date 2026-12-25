//! End-to-end tests of operational CLI commands (`rendom render`, `film check`,
//! `export clip`, `job status`, `doctor`), one module per noun.

#[path = "commands/bake.rs"]
mod bake;
#[path = "commands/doctor.rs"]
mod doctor;
#[path = "commands/export.rs"]
mod export;
#[path = "commands/film.rs"]
mod film;
#[path = "commands/job.rs"]
mod job;
#[path = "commands/render.rs"]
mod render;

use serde_json::Value;
use std::path::Path;
use std::process::{Command, Stdio};

pub const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/first");

pub struct CliAnswer {
    pub code: i32,
    pub envelope: Value,
    pub stdout: String,
    pub stderr: String,
}

/// Runs `rendom <args>` with stdin closed (proving no command waits for input) and asserts
/// stdout is strictly one valid JSON envelope line.
pub fn run_rendom(args: &[&str]) -> CliAnswer {
    let bin = env!("CARGO_BIN_EXE_rendom");
    let output = Command::new(bin)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("spawn rendom");
    let stdout = String::from_utf8(output.stdout).expect("utf-8 stdout");
    let stderr = String::from_utf8(output.stderr).expect("utf-8 stderr");
    assert_eq!(
        stdout.lines().count(),
        1,
        "expected exactly one JSON envelope line on stdout for {:?}, got:\nstdout: {stdout}\nstderr: {stderr}",
        args
    );
    let envelope: Value = serde_json::from_str(stdout.trim()).unwrap_or_else(|e| {
        panic!(
            "invalid JSON on stdout for {:?}: {e}\nstdout: {stdout}",
            args
        )
    });
    assert!(
        envelope.get("ok").and_then(Value::as_bool).is_some(),
        "envelope missing boolean ok: {envelope}"
    );
    assert!(
        envelope.get("command").and_then(Value::as_str).is_some(),
        "envelope missing string command: {envelope}"
    );
    if envelope["ok"] == true {
        assert!(
            envelope.get("data").is_some(),
            "ok envelope missing data: {envelope}"
        );
        assert!(
            envelope.get("next").is_some(),
            "ok envelope missing next: {envelope}"
        );
    } else {
        let err = &envelope["error"];
        assert!(
            err["code"].as_str().is_some_and(|s| s.contains('.')),
            "bad error code: {envelope}"
        );
        assert!(
            err["message"].as_str().is_some_and(|s| !s.is_empty()),
            "empty error message: {envelope}"
        );
        assert!(
            err["next"].as_str().is_some_and(|s| !s.is_empty()),
            "empty error next: {envelope}"
        );
    }
    CliAnswer {
        code: output.status.code().unwrap_or(-1),
        envelope,
        stdout,
        stderr,
    }
}

/// Copies the shared `tests/fixtures/first` fixture into a fresh temporary directory.
pub fn copy_fixture() -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir");
    for entry in std::fs::read_dir(FIXTURE).expect("read fixture") {
        let entry = entry.expect("fixture entry");
        std::fs::copy(entry.path(), dir.path().join(entry.file_name())).expect("copy fixture file");
    }
    dir
}

/// Replaces one substring in a file inside `dir`.
pub fn patch_file(dir: &Path, name: &str, from: &str, to: &str) {
    let path = dir.join(name);
    let text = std::fs::read_to_string(&path).expect("read file to patch");
    assert!(text.contains(from), "{name} did not contain {from:?}");
    std::fs::write(&path, text.replacen(from, to, 1)).expect("write patched file");
}
