use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

#[test]
fn fast_binding_names_are_declared() {
    let render = Path::new(env!("CARGO_MANIFEST_DIR"));
    let crates = render.parent().unwrap();
    let mut declared = BTreeSet::new();
    for krate in fs::read_dir(crates).unwrap() {
        let slang = krate.unwrap().path().join("slang");
        if slang.is_dir() {
            collect_shader_bindings(&slang, &mut declared);
        }
    }

    // The film value and copy-row declarations are generated at renderer open.
    for (source, name) in [
        (
            include_str!("../../../rendom-geometry/src/geometry.rs"),
            "VALUES",
        ),
        (include_str!("../values.rs"), "COPY_ROWS"),
    ] {
        declared.extend(
            constant_strings(&tokens(source), name)
                .into_iter()
                .map(str::to_owned),
        );
    }

    let mut requested = BTreeMap::new();
    for entry in fs::read_dir(render.join("src/fast")).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|ext| ext != "rs") || path.ends_with("binding_names.rs") {
            continue;
        }
        let source = fs::read_to_string(&path).unwrap();
        let label = path.file_name().unwrap().to_string_lossy();
        collect_requests(&tokens(&source), &label, &mut requested);
    }

    // These fixed binding tables reach Fast through RasterData and MeshSkins.
    let mesh_names = tokens(include_str!("../../../rendom-geometry/src/meshes.rs"));
    for name in constant_strings(&mesh_names, "NAMES") {
        requested.insert(name.to_owned(), "geometry mesh buffer table".into());
    }
    let skin_names = tokens(include_str!("../simple/skins.rs"));
    for item in skin_names.windows(5) {
        if let ["(", name, ",", "gpu", "."] = item
            && let Some(name) = quoted(name)
        {
            requested.insert(name.to_owned(), "mesh skin buffer table".into());
        }
    }
    let missing: Vec<_> = requested
        .iter()
        .filter(|(name, _)| !declared.contains(*name))
        .map(|(name, site)| format!("{site} requests {name:?}"))
        .collect();
    assert!(
        missing.is_empty(),
        "Unknown Fast shader bindings:\n{}",
        missing.join("\n")
    );
}

fn collect_requests(tokens: &[&str], site: &str, requested: &mut BTreeMap<String, String>) {
    let mut add = |name: &str| {
        requested
            .entry(name.to_owned())
            .or_insert_with(|| site.to_owned());
    };
    for (i, &token) in tokens.iter().enumerate() {
        if token == "."
            && matches!(
                tokens.get(i + 1),
                Some(
                    &("read"
                        | "read_optional"
                        | "write"
                        | "update"
                        | "sampler"
                        | "constants"
                        | "constants_optional"
                        | "param"
                        | "wants")
                )
            )
            && tokens.get(i + 2) == Some(&"(")
        {
            let argument = tokens[i + 3];
            if let Some(name) = quoted(argument) {
                add(name);
            } else if argument != "name" {
                for name in constant_strings(tokens, argument) {
                    add(name);
                }
            }
        }
        if token == "bind_if"
            && tokens.get(i + 1) == Some(&"(")
            && let Some(name) = tokens.get(i + 6).and_then(|token| quoted(token))
        {
            add(name);
        }
        // Fixed (name, buffer) lists in the air passes use the same lookup
        // as a literal request. The remaining name arguments come from the
        // mesh tables above or from names generated for the film.
        if tokens.get(i..i + 3) == Some(&["for", "(", "name"]) {
            let after_pattern = tokens[i..].iter().position(|&token| token == ")").unwrap() + i + 1;
            if tokens.get(after_pattern..after_pattern + 2) == Some(&["in", "["]) {
                for token in tokens[after_pattern + 2..]
                    .iter()
                    .take_while(|&&token| token != "]")
                {
                    if let Some(name) = quoted(token)
                        && name.bytes().all(identifier_byte)
                    {
                        add(name);
                    }
                }
            }
        }
    }
    if site == "surfaces.rs" {
        for table in ["MESH_BUFFER_NAMES", "MATERIAL_BINDINGS"] {
            for name in constant_strings(tokens, table) {
                add(name);
            }
        }
    }
}

fn collect_shader_bindings(folder: &Path, declared: &mut BTreeSet<String>) {
    for entry in fs::read_dir(folder).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            collect_shader_bindings(&path, declared);
        } else if path.extension().is_some_and(|ext| ext == "slang") {
            let source = fs::read_to_string(&path).unwrap();
            let tokens = tokens(&source);
            for (i, ty) in tokens.iter().enumerate() {
                if !(ty.ends_with("Buffer")
                    || ty.starts_with("Texture")
                    || ty.starts_with("RWTexture")
                    || ty.starts_with("Sampler")
                    || *ty == "RaytracingAccelerationStructure")
                {
                    continue;
                }
                let mut next = i + 1;
                if tokens.get(next) == Some(&"<") {
                    let mut depth = 1;
                    next += 1;
                    while let Some(&token) = tokens.get(next) {
                        next += 1;
                        depth += i32::from(token == "<") - i32::from(token == ">");
                        if depth == 0 {
                            break;
                        }
                    }
                }
                if let Some([name, ";" | "["]) = tokens.get(next..next + 2)
                    && name.bytes().all(identifier_byte)
                {
                    declared.insert((*name).to_owned());
                }
            }
        }
    }
}

fn constant_strings<'a>(tokens: &[&'a str], name: &str) -> Vec<&'a str> {
    let start = tokens
        .windows(2)
        .position(|pair| pair == ["const", name])
        .unwrap_or_else(|| panic!("Cannot resolve binding name constant {name}"));
    let start = tokens[start + 2..]
        .iter()
        .position(|&token| token == "=")
        .unwrap()
        + start
        + 3;
    let values: Vec<_> = tokens[start..]
        .iter()
        .take_while(|&&token| token != ";")
        .filter_map(|token| quoted(token))
        .collect();
    assert!(
        !values.is_empty(),
        "Binding name constant {name} has no strings"
    );
    values
}

fn quoted(token: &str) -> Option<&str> {
    token.strip_prefix('"')?.strip_suffix('"')
}

fn identifier_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

/// Keep string literals whole and discard comments so references inside either
/// cannot be mistaken for Rust calls or Slang declarations.
fn tokens(mut source: &str) -> Vec<&str> {
    let mut out = Vec::new();
    while !source.is_empty() {
        source = source.trim_start();
        if let Some(comment) = source.strip_prefix("//") {
            source = comment.split_once('\n').map_or("", |(_, tail)| tail);
        } else if let Some(comment) = source.strip_prefix("/*") {
            source = comment.split_once("*/").map_or("", |(_, tail)| tail);
        } else if let Some(first) = source.chars().next() {
            let len = if first == '"' {
                let mut escaped = false;
                source
                    .char_indices()
                    .skip(1)
                    .find_map(|(i, ch)| {
                        if ch == '"' && !escaped {
                            return Some(i + 1);
                        }
                        escaped = ch == '\\' && !escaped;
                        None
                    })
                    .unwrap_or(source.len())
            } else if identifier_byte(source.as_bytes()[0]) {
                source
                    .bytes()
                    .take_while(|&byte| identifier_byte(byte))
                    .count()
            } else {
                first.len_utf8()
            };
            let (token, tail) = source.split_at(len);
            out.push(token);
            source = tail;
        }
    }
    out
}
