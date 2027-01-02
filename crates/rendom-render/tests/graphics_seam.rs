use std::fs;
use std::path::Path;

fn identifier(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn forbidden(line: &str) -> Option<&'static str> {
    let code = line.split("//").next().unwrap();
    for symbol in ["ash", "vk", "spirv", "metal"] {
        for (start, name) in code.match_indices(symbol) {
            let before = &code[..start];
            let after = &code[start + name.len()..];
            if before.ends_with(identifier) || after.starts_with(identifier) {
                continue;
            }
            if symbol == "spirv" || after.trim_start().starts_with("::") {
                return Some(symbol);
            }
            // These declarations name backend modules. Material variables such as
            // `surface.metal` and the engine's `metal.slang` are ordinary scene code.
            if matches!(symbol, "ash" | "metal")
                && matches!(
                    before.trim_end().rsplit(|c: char| !identifier(c)).next(),
                    Some("use" | "crate" | "mod" | "import" | "namespace")
                )
            {
                return Some(symbol);
            }
        }
    }
    code.contains("metal_stdlib").then_some("metal")
}

fn scan(path: &Path, violations: &mut Vec<String>) {
    if path.is_dir() {
        for entry in fs::read_dir(path).unwrap() {
            scan(&entry.unwrap().path(), violations);
        }
    } else if matches!(
        path.extension().and_then(|ext| ext.to_str()),
        Some("rs" | "slang")
    ) {
        if path == Path::new(file!()) || path.ends_with("rendom-render/tests/graphics_seam.rs") {
            return;
        }
        for (line, text) in fs::read_to_string(path).unwrap().lines().enumerate() {
            if let Some(api) = forbidden(text) {
                violations.push(format!("{}:{} uses {api}", path.display(), line + 1));
            }
        }
    }
}

#[test]
fn backend_names_stay_below_the_graphics_seam() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut violations = Vec::new();
    for entry in fs::read_dir(crates).unwrap() {
        let entry = entry.unwrap();
        if matches!(
            entry.file_name().to_str(),
            Some("rendom-gpu" | "rendom-shader")
        ) {
            continue;
        }
        for folder in ["src", "slang", "tests", "examples"] {
            let root = entry.path().join(folder);
            if root.is_dir() {
                scan(&root, &mut violations);
            }
        }
    }
    violations.sort();
    assert!(violations.is_empty(), "{}", violations.join("\n"));
}

#[test]
fn planted_backend_names_are_rejected() {
    for (line, api) in [
        ("use ash as driver;", "ash"),
        ("let _ = vk :: Buffer::null();", "vk"),
        ("let b = program.spirv;", "spirv"),
        ("use metal;", "metal"),
        ("[[vk::binding(1, 0)]] Texture2D image;", "vk"),
        ("import spirv;", "spirv"),
        ("using namespace metal;", "metal"),
        ("#include <metal_stdlib>", "metal"),
    ] {
        assert_eq!(forbidden(line), Some(api), "{line}");
    }
    assert_eq!(forbidden("surface.metal = 0.0;"), None);
    assert_eq!(forbidden("#include \"rendom/shading/metal.slang\""), None);
}
