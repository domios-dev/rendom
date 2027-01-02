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
    let copy_rows = constant_strings(&tokens(include_str!("../../src/values.rs")), "COPY_ROWS")[0];
    for (source, name) in [
        (
            include_str!("../../../rendom-geometry/src/geometry.rs"),
            "VALUES",
        ),
        (include_str!("../../src/values.rs"), "COPY_ROWS"),
    ] {
        declared.extend(
            constant_strings(&tokens(source), name)
                .into_iter()
                .map(str::to_owned),
        );
    }

    // Reflected film surfaces rewrite `film_values` and `piece_values_` with a per-surface prefix.
    collect_generated_renames(
        &tokens(include_str!("../../../rendom-look/src/look/fast.rs")),
        &mut declared,
    );

    let mut requested = BTreeMap::new();
    for entry in fs::read_dir(render.join("src/fast")).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|ext| ext != "rs") || path.ends_with("binding_names.rs") {
            continue;
        }
        let source = fs::read_to_string(&path).unwrap();
        let label = path.file_name().unwrap().to_string_lossy();
        collect_requests(&tokens(&source), &label, copy_rows, &mut requested);
    }

    // These fixed binding tables reach Fast through RasterData and MeshSkins.
    let mesh_names = tokens(include_str!("../../../rendom-geometry/src/meshes.rs"));
    for name in constant_strings(&mesh_names, "NAMES") {
        requested.insert(name.to_owned(), "geometry mesh buffer table".into());
    }
    let skin_names = tokens(include_str!("../../src/simple/skins.rs"));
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

fn collect_requests(
    tokens: &[&str],
    site: &str,
    piece_sample: &str,
    requested: &mut BTreeMap<String, String>,
) {
    let mut add = |name: String| {
        requested.entry(name).or_insert_with(|| site.to_owned());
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
                add(name.to_owned());
            } else if let Some(name) = format_binding_name(tokens, i + 3, piece_sample) {
                add(name);
            } else if tokens[i + 1] == "write" && argument.bytes().all(|b| b.is_ascii_digit()) {
                // `Buffer::write(offset, bytes)` writes upload memory, not a shader binding.
            } else if argument != "name" {
                for name in constant_strings(tokens, argument) {
                    add(name.to_owned());
                }
            }
        }
        if token == "bind_if"
            && tokens.get(i + 1) == Some(&"(")
            && let Some(name) = tokens.get(i + 6).and_then(|token| quoted(token))
        {
            add(name.to_owned());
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
                        add(name.to_owned());
                    }
                }
            }
        }
    }
    if site == "surfaces.rs" {
        for table in ["MESH_BUFFER_NAMES", "MATERIAL_BINDINGS"] {
            for name in constant_strings(tokens, table) {
                add(name.to_owned());
            }
        }
    }
}

fn collect_generated_renames(tokens: &[&str], declared: &mut BTreeSet<String>) {
    let mut additions = Vec::new();
    for i in 0..tokens.len() {
        if tokens.get(i..i + 3) != Some(&[".", "replace", "("]) {
            continue;
        }
        let Some(from) = tokens.get(i + 3).and_then(|token| quoted(token)) else {
            continue;
        };
        if tokens.get(i + 4) != Some(&",") {
            continue;
        }
        let Some(to) = format_binding_name(tokens, i + 5, "") else {
            continue;
        };
        for name in declared.iter() {
            if name.contains(from) {
                additions.push(name.replace(from, &to));
            }
        }
    }
    declared.extend(additions);
}

fn format_binding_name(tokens: &[&str], start: usize, piece_sample: &str) -> Option<String> {
    let at = if tokens.get(start) == Some(&"&") {
        start + 1
    } else {
        start
    };
    if tokens.get(at..at + 3) != Some(&["format", "!", "("]) {
        return None;
    }
    let fmt = quoted(*tokens.get(at + 3)?)?;
    let mut args = Vec::new();
    let mut cursor = at + 4;
    let mut depth = 1i32;
    while let Some(&token) = tokens.get(cursor) {
        if token == "(" {
            depth += 1;
        } else if token == ")" {
            depth -= 1;
            if depth == 0 {
                break;
            }
        } else if depth == 1 && token != "," {
            args.push(token);
        }
        cursor += 1;
    }
    Some(instantiate_format(fmt, &args, piece_sample))
}

fn instantiate_format(fmt: &str, positional: &[&str], piece_sample: &str) -> String {
    let mut out = String::with_capacity(fmt.len());
    let mut chars = fmt.chars().peekable();
    let mut next_arg = 0usize;
    while let Some(ch) = chars.next() {
        if ch == '{' {
            if chars.peek() == Some(&'{') {
                chars.next();
                out.push('{');
                continue;
            }
            let mut key = String::new();
            for inner in chars.by_ref() {
                if inner == '}' {
                    break;
                }
                key.push(inner);
            }
            let name = if key.is_empty() {
                let arg = positional.get(next_arg).copied().unwrap_or("");
                next_arg += 1;
                arg
            } else {
                key.as_str()
            };
            match name {
                "index" => out.push('0'),
                "name" if !piece_sample.is_empty() => out.push_str(piece_sample),
                other => {
                    out.push('{');
                    out.push_str(other);
                    out.push('}');
                }
            }
        } else if ch == '}' && chars.peek() == Some(&'}') {
            chars.next();
            out.push('}');
        } else {
            out.push(ch);
        }
    }
    out
}

#[test]
fn formatted_binding_names_are_checked_not_skipped() {
    let mut declared = BTreeSet::from([
        "film_values".to_owned(),
        "piece_values__copy_rows".to_owned(),
    ]);
    collect_generated_renames(
        &tokens(include_str!("../../../rendom-look/src/look/fast.rs")),
        &mut declared,
    );
    assert!(declared.contains("mirror_surface_0_film_values"));
    assert!(declared.contains("mirror_surface_0_piece_values__copy_rows"));

    let mut requested = BTreeMap::new();
    let sample = r#"
        bind = bind.read_optional(&format!("mirror_surface_{index}_film_values"), a);
        bind = bind.read_optional(&format!("mirror_surface_{index}_{name}"), b);
        bind = bind.read_optional(&format!("mirror_surface_{index}_typo"), c);
        bind = bind.read_optional(&format!("wrong_prefix_{index}_{name}"), d);
    "#;
    collect_requests(
        &tokens(sample),
        "sample.rs",
        "piece_values__copy_rows",
        &mut requested,
    );
    assert!(requested.contains_key("mirror_surface_0_film_values"));
    assert!(requested.contains_key("mirror_surface_0_piece_values__copy_rows"));
    assert!(
        !declared.contains("mirror_surface_0_typo")
            && requested.contains_key("mirror_surface_0_typo"),
        "typos inside &format!() must still be checked and reported"
    );
    assert!(
        !declared.contains("wrong_prefix_0_piece_values__copy_rows")
            && requested.contains_key("wrong_prefix_0_piece_values__copy_rows"),
        "wrong prefixes around {{name}} inside &format!() must still be checked and reported"
    );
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
                if *ty == "ONE"
                    && tokens.get(i + 1) == Some(&"(")
                    && let Some(close) = tokens[i + 2..].iter().position(|&t| t == ")")
                {
                    let inner = &tokens[i + 2..i + 2 + close];
                    if let Some(comma) = inner.iter().rposition(|&t| t == ",")
                        && let Some(&name) = inner.get(comma + 1)
                        && name.bytes().all(identifier_byte)
                    {
                        declared.insert(name.to_owned());
                    }
                    continue;
                }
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
