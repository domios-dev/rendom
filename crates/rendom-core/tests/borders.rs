//! The borders written in `docs/ARCHITECTURE.md` against the workspace as it is.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn document() -> String {
    std::fs::read_to_string(root().join("docs/ARCHITECTURE.md")).unwrap()
}

/// The fenced block of the document that begins with this line.
fn block(first: &str) -> Vec<(String, Vec<String>)> {
    let text = document();
    let mut lines = text.lines().skip_while(|line| *line != first).skip(1);
    let lines: Vec<&str> = lines.by_ref().take_while(|line| *line != "```").collect();
    assert!(!lines.is_empty(), "no block {first}");
    let split = lines.iter().map(|line| {
        let (name, rest) = line.split_once(':').unwrap();
        (
            name.trim().to_owned(),
            rest.split_whitespace().map(str::to_owned).collect(),
        )
    });
    split.collect()
}

/// The rendom crates a manifest names under `[dependencies]` and `[build-dependencies]`.
/// Tests and examples may use more.
fn dependencies(manifest: &str) -> BTreeSet<String> {
    let mut counts = false;
    let mut found = BTreeSet::new();
    for line in manifest.lines() {
        if line.starts_with('[') {
            counts = line.contains("dependencies") && !line.contains("dev-dependencies");
        }
        if counts && let Some(at) = line.find("rendom-") {
            let name = line[at..]
                .split(|c: char| !c.is_ascii_lowercase() && c != '-')
                .next();
            found.insert(name.unwrap().to_owned());
        }
    }
    found
}

#[test]
fn crates_depend_only_downwards() {
    let allowed: BTreeMap<_, _> = block("```text dependencies").into_iter().collect();
    // Each crate stands below everything it uses, so no circle is possible.
    let mut above = BTreeSet::new();
    for (name, uses) in block("```text dependencies") {
        for used in &uses {
            assert!(
                above.contains(used),
                "{name} uses {used}, which does not stand above it"
            );
        }
        above.insert(name);
    }
    for entry in std::fs::read_dir(root().join("crates")).unwrap() {
        let path = entry.unwrap().path().join("Cargo.toml");
        let Ok(manifest) = std::fs::read_to_string(&path) else {
            continue;
        };
        let name = path
            .parent()
            .unwrap()
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        let allowed = allowed
            .get(&name)
            .unwrap_or_else(|| panic!("{name} is not in the document"));
        for used in dependencies(&manifest) {
            assert!(allowed.contains(&used), "{name} must not depend on {used}");
        }
    }
}

#[test]
fn no_file_belongs_to_two_workers() {
    let split = block("```text files");
    assert_eq!(split.len(), 10);
    let whole = |path: &str| path.strip_suffix("**").map(str::to_owned);
    let covers = |a: &str, b: &str| a == b || whole(a).is_some_and(|folder| b.starts_with(&folder));
    for (i, (worker, files)) in split.iter().enumerate() {
        for (other, others) in &split[i + 1..] {
            for a in files {
                for b in others {
                    assert!(
                        !covers(a, b) && !covers(b, a),
                        "{worker} {a} and {other} {b}"
                    );
                }
            }
        }
        // The contracts themselves belong to nobody on the list.
        for frozen in [
            "Cargo.toml",
            "Cargo.lock",
            "crates/rendom-core/src/lib.rs",
            "tests/fixtures/first/scene.json",
        ] {
            assert!(
                !files.iter().any(|file| covers(file, frozen)),
                "{worker} {frozen}"
            );
        }
    }
}
