//! Builds the small C++ bridge to Slang. Only headers are needed here; the library itself is loaded when a shader is
//! really compiled.
use std::path::Path;

const DEFAULT_TOOLS: &str = "C:/Developer/art-engine-refs/tools";
const SLANG: &str = "slang-2026.24.2";

fn main() {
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
