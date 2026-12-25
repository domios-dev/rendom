//! Names the source this engine is built from, for the identity of a frame.
//!
//! It is a digest of the crates that decide pixels, `build/drawing.rs` lists them. So it is the same on every machine
//! and in every kind of build, a change that is not committed counts, and a new text of the guide does not.

#[path = "build/drawing.rs"]
mod drawing;

fn main() {
    let here = std::env::var("CARGO_MANIFEST_DIR").expect("set by cargo");
    let crates = std::path::Path::new(&here).parent().expect("crates/");
    let (digest, seen) = drawing::digest(crates);
    for path in seen {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    println!(
        "cargo:rustc-env=RENDOM_SOURCE={}",
        &digest.to_string()[..16]
    );
}
