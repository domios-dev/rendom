use std::borrow::Cow;
use std::fs;
use std::path::Path;

fn word(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_' || !byte.is_ascii()
}

fn tokens(source: &str) -> Vec<(&str, usize)> {
    let bytes = source.as_bytes();
    let mut tokens = Vec::new();
    let mut start = 0;
    let mut line = 1;
    while start < bytes.len() {
        let rest = &bytes[start..];
        let mut end = start + 1;
        let mut include = true;
        let mut token_start = start;
        match rest {
            [byte, ..] if byte.is_ascii_whitespace() => include = false,
            [b'/', b'/', ..] => {
                end = start
                    + rest
                        .iter()
                        .position(|&b| matches!(b, b'\r' | b'\n'))
                        .unwrap_or(rest.len());
                include = false;
            }
            [b'/', b'*', ..] => {
                let mut depth = 1;
                end += 1;
                while end < bytes.len() && depth > 0 {
                    match &bytes[end..] {
                        [b'/', b'*', ..] => {
                            depth += 1;
                            end += 2;
                        }
                        [b'*', b'/', ..] => {
                            depth -= 1;
                            end += 2;
                        }
                        _ => end += 1,
                    }
                }
                include = false;
            }
            [b'r' | b'b' | b'c', ..] if raw_string(rest).is_some() => {
                end = start + raw_string(rest).unwrap();
            }
            [b'r', b'#', first, ..] if word(*first) => {
                token_start += 2;
                let name = &rest[2..];
                end = token_start + name.iter().position(|&b| !word(b)).unwrap_or(name.len());
            }
            [b'"', ..] => {
                while end < bytes.len() {
                    let byte = bytes[end];
                    end += 1;
                    if byte == b'"' {
                        break;
                    }
                    if byte == b'\\' && end < bytes.len() {
                        end += 1;
                    }
                }
            }
            [b'\'', ..] => {
                // Lifetimes and labels start with the same punctuation as character literals.
                let character = source[end..].chars().next();
                if let Some(value) = character {
                    let close = if value == '\\' {
                        rest[2..]
                            .iter()
                            .position(|&b| matches!(b, b'\'' | b'\n'))
                            .map(|offset| start + offset + 2 + usize::from(rest[2] == b'\''))
                    } else {
                        Some(end + value.len_utf8())
                    };
                    if let Some(close) = close.filter(|&close| bytes.get(close) == Some(&b'\'')) {
                        end = close + 1;
                    }
                }
            }
            [b':', b':', ..] => end += 1,
            [byte, ..] if word(*byte) => {
                end = start + rest.iter().position(|&b| !word(b)).unwrap_or(rest.len());
            }
            _ => {}
        }
        if include {
            tokens.push((&source[token_start..end], line));
        }
        line += bytes[start..end].iter().filter(|&&b| b == b'\n').count();
        start = end;
    }
    tokens
}

fn raw_string(rest: &[u8]) -> Option<usize> {
    let text = rest
        .strip_prefix(b"b")
        .or_else(|| rest.strip_prefix(b"c"))
        .unwrap_or(rest);
    let tail = text.strip_prefix(b"r")?;
    let hashes = tail.iter().take_while(|&&b| b == b'#').count();
    let body = tail[hashes..].strip_prefix(b"\"")?;
    let close = body
        .windows(hashes + 1)
        .position(|window| window[0] == b'"' && window[1..].iter().all(|&b| b == b'#'));
    Some(close.map_or(rest.len(), |close| {
        rest.len() - body.len() + close + hashes + 1
    }))
}

fn shader_literal(literal: &str) -> Option<Cow<'_, str>> {
    let open = literal.find('"')?;
    let close = literal.rfind('"')?;
    if open == close {
        return None;
    }
    let body = &literal[open + 1..close];
    if ![
        "[[",
        "[shader",
        "numthreads",
        "SV_",
        "#include",
        "RENDOM_PUSH_CONSTANT",
    ]
    .iter()
    .any(|marker| body.contains(marker))
    {
        return None;
    }
    if literal.starts_with('"') {
        // An escaped line break ends Slang line comments without adding a Rust source line.
        Some(Cow::Owned(body.replace("\\n", "\r").replace("\\\"", "\"")))
    } else {
        Some(Cow::Borrowed(body))
    }
}

fn forbidden(source: &str, check_literals: bool) -> Option<(&'static str, usize)> {
    let tokens = tokens(source);
    let mut import = false;
    let mut macro_scope = Vec::new();
    let token = |index: usize| tokens.get(index).map_or("", |&(token, _)| token);
    for (index, &(name, line)) in tokens.iter().enumerate() {
        let previous = token(index.wrapping_sub(1));
        let next = token(index + 1);
        let in_macro = macro_scope.last().copied().unwrap_or(false);
        let qualified = previous == "::" || next == "::";
        match name {
            "use" | "import" | "extern" => import = true,
            ";" => import = false,
            "(" | "[" | "{" => macro_scope.push(in_macro || previous == "!"),
            ")" | "]" | "}" => {
                macro_scope.pop();
            }
            "spirv" => return Some(("spirv", line)),
            api @ ("ash" | "vk" | "metal")
                if qualified
                    || import
                    || matches!(previous, "mod" | "namespace")
                    || (in_macro && previous != "." && next != ":") =>
            {
                let api = match api {
                    "ash" => "ash",
                    "vk" => "vk",
                    _ => "metal",
                };
                return Some((api, line));
            }
            "metal_stdlib" => return Some(("metal", line)),
            "\"metal_stdlib\"" if previous == "include" => return Some(("metal", line)),
            literal if in_macro => {
                if let Some(library) = literal
                    .strip_prefix("\"cargo:rustc-link-lib=")
                    .or_else(|| literal.strip_prefix("\"cargo::rustc-link-lib="))
                    .and_then(|value| value.strip_suffix('"'))
                    .map(|value| value.rsplit('=').next().unwrap())
                {
                    if library.eq_ignore_ascii_case("metal") {
                        return Some(("metal", line));
                    }
                }
            }
            _ => {}
        }
        if check_literals {
            if let Some((api, inner_line)) =
                shader_literal(name).and_then(|shader| forbidden(&shader, false))
            {
                return Some((api, line + inner_line - 1));
            }
        }
    }
    None
}

fn scan(path: &Path, violations: &mut Vec<String>) {
    if path.is_dir() {
        for entry in fs::read_dir(path).unwrap() {
            let entry = entry.unwrap();
            if entry.file_name() != "target" && !entry.file_type().unwrap().is_symlink() {
                scan(&entry.path(), violations);
            }
        }
    } else if matches!(
        path.extension().and_then(|ext| ext.to_str()),
        Some("rs" | "slang" | "slangh")
    ) && !path.ends_with("rendom-render/tests/graphics_seam.rs")
    {
        let rust = path.extension().is_some_and(|ext| ext == "rs");
        if let Some((api, line)) = forbidden(&fs::read_to_string(path).unwrap(), rust) {
            violations.push(format!("{}:{} uses {api}", path.display(), line));
        }
    }
}

#[test]
fn backend_names_stay_below_the_graphics_seam() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut violations = Vec::new();
    for entry in fs::read_dir(crates).unwrap() {
        let entry = entry.unwrap();
        if !matches!(
            entry.file_name().to_str(),
            Some("rendom-gpu" | "rendom-shader")
        ) {
            scan(&entry.path(), &mut violations);
        }
    }
    violations.sort();
    assert!(violations.is_empty(), "{}", violations.join("\n"));
}

#[test]
fn planted_backend_names_are_rejected() {
    for (source, api, line) in [
        ("use ash as driver;", "ash", 1),
        ("let _ = vk\n :: Buffer::null();", "vk", 1),
        ("let b = program.spirv;", "spirv", 1),
        (
            "pub use driver::{Buffer, nested::{metal as device}};",
            "metal",
            1,
        ),
        ("bridge!(glue(vk));", "vk", 1),
        ("bridge!{metal}", "metal", 1),
        ("let _ = r#vk::Frame;", "vk", 1),
        ("let url = \"https://a\";\n let _ = vk::COLOR;", "vk", 2),
        ("[[vk::binding(1, 0)]] Texture2D image;", "vk", 1),
        ("import spirv;", "spirv", 1),
        ("using namespace metal;", "metal", 1),
        ("#include <metal_stdlib>", "metal", 1),
        ("#include \"metal_stdlib\"", "metal", 1),
    ] {
        assert_eq!(forbidden(source, true), Some((api, line)), "{source}");
    }
    for source in [
        "surface.metal = 0.0;",
        "let (uk, vk) = frames[k];",
        "#include \"rendom/shading/metal.slang\"",
        r##"let raw = br#"// vk::Buffer"#; /* outer /* vk::Buffer */ ash::X */"##,
        r##"let raw = br#"vk::Buffer"#; /* ash::X */"##,
    ] {
        assert_eq!(forbidden(source, true), None, "{source}");
    }
}

#[test]
fn planted_push_constant_in_embedded_slang_is_rejected() {
    let place = r##"const PLACE: &str = r#"
#include "rendom/accel.slang"
struct P { uint count; float time; ShapeRef shape; };
[[vk::push_constant]] ConstantBuffer<P> p;
RWStructuredBuffer<RayInstance> instances;
[shader("compute")] [numthreads(16, 1, 1)] void main() {}
"#;"##;
    assert_eq!(forbidden(place, true), Some(("vk", 4)));
    let cooked = r#"let source = "// declaration\n[[vk::push_constant]] ConstantBuffer<P> p;";"#;
    assert_eq!(forbidden(cooked, true), Some(("vk", 1)));
    let neutral = place.replace("[[vk::push_constant]]", "RENDOM_PUSH_CONSTANT");
    assert_eq!(forbidden(&neutral, true), None);
}

#[test]
fn scans_build_scripts_and_included_shader_headers() {
    let root = std::env::temp_dir().join(format!(
        "rendom-graphics-seam-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    fs::write(
        root.join("build.rs"),
        "fn main() { println!(\"cargo::rustc-link-lib=framework=Metal\"); }",
    )
    .unwrap();
    fs::write(root.join("entry.slang"), "#include \"api.slangh\"").unwrap();
    fs::write(
        root.join("api.slangh"),
        "\n[[vk::binding(0, 0)]] Texture2D t;",
    )
    .unwrap();
    let mut violations = Vec::new();
    scan(&root, &mut violations);
    fs::remove_dir_all(&root).unwrap();
    violations.sort();
    assert_eq!(
        violations,
        [
            format!("{}:2 uses vk", root.join("api.slangh").display()),
            format!("{}:1 uses metal", root.join("build.rs").display()),
        ]
    );
}
