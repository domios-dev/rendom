//! Which crates decide the pixels of a frame, and the digest of their source. This is the one place that says it;
//! `build.rs` names the engine by it, and `tests/drawing.rs` fails when a crate is on neither list.

use rendom_core::Digest;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// A change in one of these may change a pixel, so every frame drawn before counts as out of date.
pub const DRAWING: [&str; 21] = [
    "rendom-cache",
    "rendom-core",
    "rendom-dust",
    "rendom-geometry",
    "rendom-gpu",
    "rendom-graph",
    "rendom-image",
    "rendom-kit",
    "rendom-layout",
    "rendom-letters",
    "rendom-look",
    "rendom-mesh",
    "rendom-motion",
    "rendom-output",
    "rendom-parts",
    "rendom-render",
    "rendom-scene",
    "rendom-shader",
    "rendom-shading",
    "rendom-sim",
    "rendom-water",
];

/// A change in one of these costs nobody a film; with the reason.
#[cfg(test)]
pub const NOT_DRAWING: [(&str, &str); 16] = [
    ("rendom-act", "performs motion before drawing; poses and channels are in the frame identity"),
    ("rendom-brush", "paints strokes, stamps and washes into files; their digests are in the identity"),
    ("rendom-check", "looks at finished frames"),
    ("rendom-cli", "commands and guide; a frame is drawn by rendom-render"),
    ("rendom-clock", "makes the times, and these are in the identity themselves"),
    ("rendom-files", "locks and names of files"),
    ("rendom-form", "makes a file of triangles; the digest of that file is in the identity"),
    ("rendom-jobs", "who draws which frame, not how"),
    ("rendom-model", "makes files of triangles and maps; their digests are in the identity"),
    ("rendom-paint", "makes pictures and maps from a shot; their digests are in the identity"),
    ("rendom-script", "writes scene edits; frame identity reads the resulting scene"),
    ("rendom-sheet", "puts finished frames side by side"),
    ("rendom-solid", "answers rigid surface queries without drawing frames"),
    ("rendom-sound", "reads and mixes audio for the listener"),
    ("rendom-speaker", "plays audio and reports the device clock"),
    ("rendom-store", "keeps the scene file, whose content is in the identity itself"),
];

/// Files of the drawing crates that work on finished frames only, or, in `rendom-sim`, long before a frame: a frame
/// reads the stored places, and their digest is in its identity.
const NOT_DRAWING_FILES: [&str; 4] = [
    "rendom-output/src/video.rs",
    "rendom-sim/src/bake.rs",
    "rendom-sim/src/grid.rs",
    "rendom-sim/src/solver.rs",
];

/// The digest over source, shaders, build script and dependencies of the drawing crates, with the versions of the
/// libraries they use. The second part is every file and folder that was looked at.
pub fn digest(crates: &Path) -> (Digest, Vec<PathBuf>) {
    let mut seen = Vec::new();
    let mut files = BTreeMap::new();
    let mut uses = BTreeMap::new();
    for name in DRAWING {
        let home = crates.join(name);
        let manifest = needs(&text(&home.join("Cargo.toml"), &mut seen));
        uses.insert(name, names(&manifest));
        files.insert(format!("{name}/Cargo.toml"), manifest.into_bytes());
        for folder in ["src", "slang"] {
            if home.join(folder).is_dir() {
                walk(&home.join(folder), &format!("{name}/{folder}"), &mut files, &mut seen);
            }
        }
        if home.join("build.rs").is_file() {
            let script = text(&home.join("build.rs"), &mut seen);
            files.insert(format!("{name}/build.rs"), script.into_bytes());
        }
    }
    let lock = text(&crates.join("../Cargo.lock"), &mut seen);
    files.insert("libraries".into(), libraries(&lock, &uses).into_bytes());
    let parts = files.iter().map(|(name, bytes)| (name.as_str(), bytes.as_slice()));
    (Digest::of_parts(parts), seen)
}

fn walk(folder: &Path, name: &str, files: &mut BTreeMap<String, Vec<u8>>, seen: &mut Vec<PathBuf>) {
    // Watched as a folder, so that a new file is noticed, too.
    seen.push(folder.into());
    for entry in std::fs::read_dir(folder).expect("a source folder") {
        let entry = entry.expect("a source file");
        let name = format!("{name}/{}", entry.file_name().to_string_lossy());
        if entry.path().is_dir() {
            walk(&entry.path(), &name, files, seen);
        } else if !NOT_DRAWING_FILES.contains(&name.as_str()) {
            files.insert(name, bytes(&entry.path(), seen));
        }
    }
}

/// Line ends are not part of the source.
fn bytes(path: &Path, seen: &mut Vec<PathBuf>) -> Vec<u8> {
    seen.push(path.into());
    let mut bytes = std::fs::read(path).expect("a source file");
    bytes.retain(|byte| *byte != b'\r');
    bytes
}

fn text(path: &Path, seen: &mut Vec<PathBuf>) -> String {
    String::from_utf8(bytes(path, seen)).expect("a text file")
}

/// The sections of a manifest that say what goes into the crate; tests and examples may use more.
fn needs(manifest: &str) -> String {
    let mut counts = false;
    let mut kept = String::new();
    for line in manifest.lines().map(str::trim).filter(|line| !line.is_empty() && !line.starts_with('#')) {
        if line.starts_with('[') {
            counts = line.contains("dependencies") && !line.contains("dev-dependencies") || line == "[features]";
        }
        if counts {
            kept += line;
            kept.push('\n');
        }
    }
    kept
}

/// The libraries that such sections name.
pub fn names(needs: &str) -> BTreeSet<String> {
    let lines = needs.lines().filter(|line| !line.starts_with('['));
    lines.filter_map(|line| Some(line.split_once('=')?.0.trim().trim_matches('"').to_owned())).collect()
}

/// Name, version and checksum of every foreign library that the drawing crates use, directly or not, from Cargo.lock.
/// The other crates of the workspace may change theirs.
fn libraries(lock: &str, uses: &BTreeMap<&str, BTreeSet<String>>) -> String {
    let field = |package: &str, key: &str| {
        let line = package.lines().find_map(|line| line.strip_prefix(key)?.strip_prefix(" = "));
        line.unwrap_or_default().trim_matches('"').to_owned()
    };
    let needed = |package: &str| -> Vec<String> {
        let list = package.split_once("dependencies = [").map_or("", |(_, list)| list);
        let list = list.split(']').next().unwrap_or_default().lines();
        list.map(|line| line.trim_matches([' ', ',', '"']).to_owned()).filter(|line| !line.is_empty()).collect()
    };
    let packages: Vec<&str> = lock.split("[[package]]").skip(1).collect();
    let find = |wanted: &str| -> Vec<&str> {
        let mut words = wanted.split(' ');
        let (name, version) = (words.next().unwrap_or_default(), words.next());
        let fits = |package: &&&str| {
            field(package, "name") == name && version.is_none_or(|v| field(package, "version") == v)
        };
        packages.iter().filter(fits).copied().collect()
    };
    let mut open: Vec<String> = Vec::new();
    for (name, uses) in uses {
        let own = find(name).into_iter().flat_map(needed);
        open.extend(own.filter(|need| uses.contains(need.split(' ').next().unwrap_or_default())));
    }
    let mut found = BTreeSet::new();
    while let Some(wanted) = open.pop() {
        for package in find(&wanted) {
            // the crates of the workspace have no source and count by their files
            let line = ["name", "version", "checksum"].map(|key| field(package, key)).join(" ");
            if !field(package, "source").is_empty() && found.insert(line) {
                open.extend(needed(package));
            }
        }
    }
    found.into_iter().map(|line| line + "\n").collect()
}
