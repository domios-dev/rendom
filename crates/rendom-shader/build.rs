//! Builds the small C++ bridge to Slang. Only headers are needed here; the library itself is loaded when a shader is
//! really compiled.
use std::collections::BTreeMap;
use std::fmt::Write;
use std::path::{Path, PathBuf};

const DEFAULT_TOOLS: &str = "C:/Developer/art-engine-refs/tools";
const SLANG: &str = "slang-2026.24.2";

/// The crates with a folder `slang/`. A test in `src/engine.rs` fails when one is missing here.
const WITH_SHADERS: [&str; 9] = [
    "core", "dust", "geometry", "kit", "look", "motion", "render", "shader", "shading",
];

fn main() {
    engine_files();
    println!("cargo:rerun-if-changed=src/shim.cpp");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=RENDOM_TOOLS");
    let tools = std::env::var("RENDOM_TOOLS")
        .unwrap_or(DEFAULT_TOOLS.into())
        .replace('\\', "/");
    let header = format!("{tools}/{SLANG}/include/slang.h");
    println!("cargo:rerun-if-changed={header}");
    if !Path::new(&header).is_file() {
        println!("cargo::error=RENDOM needs Slang: {header} is missing.");
        println!(
            "cargo::error=Next step: unpack {SLANG}-windows-x86_64.zip from https://github.com/shader-slang/slang/releases into {tools}/{SLANG}, or set the environment variable RENDOM_TOOLS to the folder that holds {SLANG}, and build again."
        );
        std::process::exit(1);
    }
    println!("cargo:rustc-env=RENDOM_BUILD_TOOLS={tools}");
    println!("cargo:rustc-env=RENDOM_SLANG={SLANG}");
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .flag_if_supported("/EHsc") // without it MSVC does not clean up on the way of an exception
        .include(format!("{tools}/{SLANG}/include"))
        .file("src/shim.cpp")
        .compile("rendom_slang_shim");
}

/// Writes the list of the engine's shader files, name and text, for `src/engine.rs`.
fn engine_files() {
    let here = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("set by cargo"));
    let mut files = BTreeMap::new();
    for owner in WITH_SHADERS {
        let folder = here.join(format!("../rendom-{owner}/slang"));
        walk(&folder, &format!("{owner}/"), &mut files);
    }
    let mut list = String::from("&[\n");
    for (name, path) in &files {
        writeln!(list, "({name:?}, include_str!({path:?})),").unwrap();
    }
    list += "]";
    let out = std::env::var("OUT_DIR").expect("set by cargo");
    std::fs::write(Path::new(&out).join("engine_files.rs"), list).expect("the list of shaders");
}

fn walk(folder: &Path, prefix: &str, files: &mut BTreeMap<String, PathBuf>) {
    // watched as a folder, so that a new file is noticed, too
    println!("cargo:rerun-if-changed={}", folder.display());
    for entry in std::fs::read_dir(folder).expect("a folder of shaders") {
        let entry = entry.expect("a shader");
        let name = entry.file_name().to_string_lossy().into_owned();
        if !entry.path().is_dir() {
            files.insert(format!("{prefix}{name}"), entry.path());
        } else if name == "rendom" {
            // what every shader includes as `rendom/...` keeps that name
            walk(&entry.path(), "rendom/", files);
        } else {
            walk(&entry.path(), &format!("{prefix}{name}/"), files);
        }
    }
}
