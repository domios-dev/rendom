//! Names the source this engine is built from, for the identity of a frame.
//!
//! It is a digest of the source files of this crate and of every rendom crate below it, with the
//! versions of the libraries. So it is the same on every machine and in every kind of build, a
//! change that is not committed counts, and a new text in `docs/` does not.

use rendom_core::Digest;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

fn main() {
    let here = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("set by cargo"));
    let crates = here.parent().expect("crates/").to_path_buf();
    let mut files = BTreeMap::new();
    let lock = crates.join("../Cargo.lock");
    add(&lock, "Cargo.lock".into(), &mut files);
    let mut open = vec!["rendom-render".to_owned()];
    let mut seen = BTreeSet::new();
    while let Some(name) = open.pop() {
        if !seen.insert(name.clone()) {
            continue;
        }
        let manifest = crates.join(&name).join("Cargo.toml");
        add(&manifest, format!("{name}/Cargo.toml"), &mut files);
        walk(
            &crates.join(&name).join("src"),
            &format!("{name}/src"),
            &mut files,
        );
        open.extend(uses(&manifest));
    }
    let parts = files
        .iter()
        .map(|(name, bytes)| (name.as_str(), bytes.as_slice()));
    let digest = Digest::of_parts(parts).to_string();
    println!("cargo:rustc-env=RENDOM_SOURCE={}", &digest[..16]);
}

/// The rendom crates under `[dependencies]` of a manifest.
fn uses(manifest: &Path) -> Vec<String> {
    let text = std::fs::read_to_string(manifest).expect("a manifest");
    let mut counts = false;
    let mut found = Vec::new();
    for line in text.lines() {
        if line.starts_with('[') {
            counts = line.trim() == "[dependencies]";
        } else if let (true, Some((name, _))) = (counts, line.split_once('='))
            && name.starts_with("rendom-")
        {
            found.push(name.trim().to_owned());
        }
    }
    found
}

fn walk(folder: &Path, name: &str, files: &mut BTreeMap<String, Vec<u8>>) {
    // Watched as a folder, so that a new file is noticed, too.
    println!("cargo:rerun-if-changed={}", folder.display());
    for entry in std::fs::read_dir(folder).expect("a source folder") {
        let entry = entry.expect("a source file");
        let name = format!("{name}/{}", entry.file_name().to_string_lossy());
        if entry.path().is_dir() {
            walk(&entry.path(), &name, files);
        } else {
            add(&entry.path(), name, files);
        }
    }
}

fn add(path: &Path, name: String, files: &mut BTreeMap<String, Vec<u8>>) {
    println!("cargo:rerun-if-changed={}", path.display());
    let mut bytes = std::fs::read(path).expect("a source file");
    // Line ends are not part of the source.
    bytes.retain(|byte| *byte != b'\r');
    files.insert(name, bytes);
}
