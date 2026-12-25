//! What makes drawn frames out of date, and what does not.

#[path = "../build/drawing.rs"]
mod drawing;

use drawing::{DRAWING, NOT_DRAWING, digest};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

fn crates() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

#[test]
fn every_crate_is_said_to_decide_pixels_or_not() {
    let here = std::fs::read_dir(crates())
        .unwrap()
        .map(|entry| entry.unwrap());
    let here = here.filter(|entry| entry.path().join("Cargo.toml").is_file());
    let here: BTreeSet<String> = here
        .map(|entry| entry.file_name().into_string().unwrap())
        .collect();
    let listed: Vec<String> = DRAWING
        .into_iter()
        .chain(NOT_DRAWING.map(|(name, _)| name))
        .map(str::to_owned)
        .collect();
    let once: BTreeSet<String> = listed.iter().cloned().collect();
    assert_eq!(once.len(), listed.len(), "a crate is listed twice");
    assert_eq!(
        here, once,
        "put the new crate on one of the lists in build/drawing.rs"
    );

    // What a drawing crate uses draws too. This one only names and locks files.
    for name in DRAWING {
        let manifest = std::fs::read_to_string(crates().join(name).join("Cargo.toml")).unwrap();
        let needs = manifest.split("[dependencies]").nth(1).unwrap_or_default();
        let needs = needs.split("\n[").next().unwrap();
        for used in drawing::names(needs)
            .iter()
            .filter(|used| used.starts_with("rendom-"))
        {
            let known = DRAWING.contains(&used.as_str()) || used == "rendom-files";
            assert!(known, "{name} uses {used}, so it decides pixels too");
        }
    }
}

fn copy(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let to = to.join(entry.file_name());
        match entry.path().is_dir() {
            true => copy(&entry.path(), &to),
            false => std::fs::copy(entry.path(), to).map(drop).unwrap(),
        }
    }
}

#[test]
fn only_what_can_change_a_pixel_names_another_engine() {
    let tree = tempfile::tempdir().unwrap();
    let to = tree.path().join("crates");
    copy(&crates(), &to);
    std::fs::copy(
        crates().join("../Cargo.lock"),
        tree.path().join("Cargo.lock"),
    )
    .unwrap();
    let engine = || digest(&to).0.to_string();
    let first = engine();
    assert!(
        rendom_render::ENGINE.ends_with(&first[..16]),
        "the program is named by this digest"
    );

    // The name after a line more in this file; then the file is as before.
    let with = |file: &str, more: &str| {
        let file = to.join(file);
        let before = std::fs::read(&file).unwrap_or_else(|_| panic!("{} is gone", file.display()));
        std::fs::write(&file, [&before[..], more.as_bytes()].concat()).unwrap();
        let name = engine();
        std::fs::write(&file, before).unwrap();
        name
    };
    for file in [
        "rendom-shading/slang/rendom/shading/stone.slang",
        "rendom-shader/slang/rendom/accel.slang",
        "rendom-look/slang/look.slang",
        "rendom-core/slang/film.slang",
        "rendom-shader/src/shim.cpp",
        "rendom-shader/build.rs",
        "rendom-output/src/png_io.rs",
        "rendom-image/src/format.rs",
        "rendom-parts/src/unfold.rs",
        "rendom-layout/src/lib.rs",
        "rendom-motion/src/lib.rs",
    ] {
        assert_ne!(with(file, "\n// another\n"), first, "{file}");
    }
    for file in [
        "rendom-cli/src/guide.rs",
        "rendom-cli/src/commands/render.rs",
        "rendom-store/src/lib.rs",
        "rendom-sheet/src/lib.rs",
        "rendom-jobs/src/lib.rs",
        "rendom-output/src/video.rs",
        "rendom-render/tests/contract.rs",
    ] {
        assert_eq!(with(file, "\n// another\n"), first, "{file}");
    }
    assert_eq!(engine(), first);

    // A library that only another crate uses is no reason; one that writes the pixels is.
    let package = |name: &str| {
        format!("\n[[package]]\nname = \"{name}\"\nversion = \"9.9.9\"\nsource = \"registry\"\n")
    };
    assert_eq!(with("../Cargo.lock", &package("somebody-elses")), first);
    let lock = std::fs::read_to_string(tree.path().join("Cargo.lock")).unwrap();
    for library in ["half", "crc32fast"] {
        let at = lock
            .find(&format!("name = \"{library}\"\nversion = \""))
            .unwrap();
        let newer = format!(
            "{}{}",
            &lock[..at],
            lock[at..].replacen("checksum = \"", "checksum = \"0", 1)
        );
        std::fs::write(tree.path().join("Cargo.lock"), newer).unwrap();
        assert_ne!(engine(), first, "{library}");
    }
}
