use crate::error::StoreError;
use crate::store::SceneOp;
use serde_json::Value;

/// One parsed command from an `apply` batch file, tagged with its 1-based line number.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchCommand {
    pub line: usize,
    pub op: SceneOp,
}

#[derive(Debug, Clone)]
struct Token {
    text: String,
    quoted: bool,
}

/// Decode the named scene commands in a play edits sidecar (`rendom.edits/1` or `rendom.edits/2`).
pub fn sidecar_commands(text: &str) -> Result<Option<Vec<String>>, StoreError> {
    let Ok(value) = serde_json::from_str::<Value>(text) else {
        return Ok(None);
    };
    let schema = value.get("schema").and_then(Value::as_str);
    if !matches!(schema, Some("rendom.edits/1" | "rendom.edits/2")) {
        return Ok(None);
    }
    let commands = value.get("commands").and_then(Value::as_array).ok_or_else(|| {
        StoreError::apply_syntax(1, "edits need a commands array", "Use one scene command per string.")
    })?;
    commands.iter().enumerate().map(|(index, command)| {
        command.as_str().filter(|line| !line.contains(['\n', '\r'])).map(str::to_owned)
            .ok_or_else(|| StoreError::apply_syntax(
                index + 1, "not a single command string", "Use one scene command per string."
            ))
    }).collect::<Result<Vec<_>, _>>().map(Some)
}

/// Parse an `apply` batch file (one command per line, in the words of the scene commands).
///
/// Blank lines and `#` comments are skipped. Every syntax error reports its exact 1-based line number.
pub fn parse_batch_text(text: &str) -> Result<Vec<BatchCommand>, StoreError> {
    let mut commands = Vec::new();
    for (idx, raw_line) in text.lines().enumerate() {
        let line = idx + 1;
        for op in parse_batch_line(raw_line, line)? {
            commands.push(BatchCommand { line, op });
        }
    }
    Ok(commands)
}

/// Parse one command, using its original file line in diagnostics.
pub fn parse_batch_line(raw_line: &str, line_no: usize) -> Result<Vec<SceneOp>, StoreError> {
    let trimmed = raw_line.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return Ok(Vec::new());
    }

    let tokens = tokenize_line(trimmed, line_no)?;
    if tokens.is_empty() {
        return Ok(Vec::new());
    }

    // Allow optional `rendom scene ...` or `scene ...` prefix.
    let mut slice = tokens.as_slice();
    if slice.len() >= 2 && !slice[0].quoted && slice[0].text == "rendom" && slice[1].text == "scene" {
        slice = &slice[2..];
    } else if !slice.is_empty() && !slice[0].quoted && slice[0].text == "scene" {
        slice = &slice[1..];
    }

    if slice.is_empty() {
        return Err(StoreError::apply_syntax(
            line_no,
            "missing command verb",
            "write a command such as: set, add, rm, copy, move, swap, rename, lock, unlock, hold, release, scale",
        ));
    }

    let verb = slice[0].text.as_str();
    let args = &slice[1..];
    parse_command(line_no, verb, args)
}

fn parse_command(line: usize, verb: &str, args: &[Token]) -> Result<Vec<SceneOp>, StoreError> {
    match verb {
        "set" => parse_set(line, args),
        "add" => parse_add(line, args),
        "rm" => parse_rm(line, args),
        "copy" => parse_copy(line, args),
        "move" => parse_move(line, args),
        "swap" => parse_swap(line, args),
        "rename" => parse_rename(line, args),
        "lock" => parse_lock(line, args),
        "unlock" => parse_unlock(line, args),
        "hold" => parse_hold(line, args),
        "release" => parse_unlock(line, args),
        "scale" => parse_scale(line, args),
        other => Err(StoreError::apply_syntax(
            line,
            &format!("unknown command '{other}'"),
            "allowed commands: set, add, rm, copy, move, swap, rename, lock, unlock, hold, release, scale",
        )),
    }
}

fn parse_set(line: usize, args: &[Token]) -> Result<Vec<SceneOp>, StoreError> {
    if args.is_empty() {
        return Err(StoreError::apply_syntax(
            line,
            "set requires at least one <path> <value> pair",
            "for example: set person.screen.x 82",
        ));
    }
    let mut ops = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        let tok = &args[i];
        if !tok.quoted
            && let Some((k, v)) = tok.text.split_once('=')
        {
            if k.is_empty() || v.is_empty() {
                return Err(StoreError::apply_syntax(
                    line,
                    &format!("invalid key=value pair '{}'", tok.text),
                    "use: set <path> <value> or set <path>=<value>",
                ));
            }
            ops.push(SceneOp::Set {
                path: k.to_string(),
                value: parse_value_str(v, false),
            });
            i += 1;
            continue;
        }
        if i + 1 >= args.len() {
            return Err(StoreError::apply_syntax(
                line,
                &format!("set path '{}' is missing its value", tok.text),
                "use: set <path> <value>",
            ));
        }
        let val_tok = &args[i + 1];
        ops.push(SceneOp::Set {
            path: tok.text.clone(),
            value: parse_value_str(&val_tok.text, val_tok.quoted),
        });
        i += 2;
    }
    Ok(ops)
}

fn parse_add(line: usize, args: &[Token]) -> Result<Vec<SceneOp>, StoreError> {
    let (collection, json_tok) = match args {
        [single] => ("objects", single),
        [coll, item] if !coll.quoted => {
            let mapped = match coll.text.as_str() {
                "object" | "objects" => "objects",
                "group" | "groups" => "groups",
                "shot" | "shots" => "shots",
                other => {
                    return Err(StoreError::apply_syntax(
                        line,
                        &format!("unknown add collection '{other}'"),
                        "use objects, groups, or shots (or omit for objects)",
                    ));
                }
            };
            (mapped, item)
        }
        _ => {
            return Err(StoreError::apply_syntax(
                line,
                "add requires a JSON object",
                "use: add [objects|groups|shots] '{\"name\": \"lamp\", ...}'",
            ));
        }
    };

    let item: Value = serde_json::from_str(&json_tok.text).map_err(|e| {
        StoreError::apply_syntax(
            line,
            &format!("invalid JSON in add: {e}"),
            "provide a valid JSON object with a \"name\" field",
        )
    })?;
    Ok(vec![SceneOp::Add {
        collection: collection.to_string(),
        item,
    }])
}

fn parse_rm(line: usize, args: &[Token]) -> Result<Vec<SceneOp>, StoreError> {
    if args.len() != 1 {
        return Err(StoreError::apply_syntax(
            line,
            "rm requires exactly one entity name",
            "use: rm <name>",
        ));
    }
    Ok(vec![SceneOp::Rm {
        name: args[0].text.clone(),
    }])
}

fn parse_copy(line: usize, args: &[Token]) -> Result<Vec<SceneOp>, StoreError> {
    if args.len() < 2 {
        return Err(StoreError::apply_syntax(
            line,
            "copy requires <source> and <new_name>",
            "use: copy <name> <new> [--set key=value ...]",
        ));
    }
    let source = args[0].text.clone();
    let new_name = args[1].text.clone();
    let mut overrides = Vec::new();
    let mut i = 2usize;
    while i < args.len() {
        let tok = &args[i];
        if !tok.quoted && tok.text == "--set" {
            i += 1;
            continue;
        }
        if !tok.quoted
            && let Some((k, v)) = tok.text.split_once('=')
        {
            if k.is_empty() || v.is_empty() {
                return Err(StoreError::apply_syntax(
                    line,
                    &format!("invalid override '{}'", tok.text),
                    "use key=value (for example: right_of=hall gap=3)",
                ));
            }
            overrides.push((k.to_string(), parse_value_str(v, false)));
            i += 1;
            continue;
        }
        return Err(StoreError::apply_syntax(
            line,
            &format!("unexpected copy argument '{}'", tok.text),
            "pass placement overrides as key=value (for example: --set right_of=hall gap=3)",
        ));
    }
    Ok(vec![SceneOp::Copy {
        source,
        new_name,
        overrides,
    }])
}

fn parse_move(line: usize, args: &[Token]) -> Result<Vec<SceneOp>, StoreError> {
    if args.is_empty() {
        return Err(StoreError::apply_syntax(
            line,
            "move requires <name> --by <dx> <dy> <dz>",
            "use: move <name> --by <dx> <dy> <dz>",
        ));
    }
    let name = args[0].text.clone();
    let mut rest = &args[1..];
    if !rest.is_empty() && !rest[0].quoted && rest[0].text == "--by" {
        rest = &rest[1..];
    }
    if rest.len() != 3 {
        return Err(StoreError::apply_syntax(
            line,
            "move requires exactly three numbers <dx> <dy> <dz>",
            "use: move <name> --by <dx> <dy> <dz>",
        ));
    }
    let mut nums = [0.0f64; 3];
    for (idx, tok) in rest.iter().enumerate() {
        nums[idx] = tok.text.parse::<f64>().map_err(|_| {
            StoreError::apply_syntax(
                line,
                &format!("invalid move offset '{}'", tok.text),
                "use numbers in metres: move <name> --by 0 1.5 0",
            )
        })?;
    }
    Ok(vec![SceneOp::Move { name, by: nums }])
}

fn parse_swap(line: usize, args: &[Token]) -> Result<Vec<SceneOp>, StoreError> {
    if args.len() != 2 {
        return Err(StoreError::apply_syntax(
            line,
            "swap requires exactly two names <a> <b>",
            "use: swap <a> <b>",
        ));
    }
    Ok(vec![SceneOp::Swap {
        a: args[0].text.clone(),
        b: args[1].text.clone(),
    }])
}

fn parse_rename(line: usize, args: &[Token]) -> Result<Vec<SceneOp>, StoreError> {
    if args.len() < 2 {
        return Err(StoreError::apply_syntax(
            line,
            "rename requires <old_name> <new_name>",
            "use: rename <old> <new> [--confirm]",
        ));
    }
    let old_name = args[0].text.clone();
    let new_name = args[1].text.clone();
    let mut confirm_shaders = false;
    for tok in &args[2..] {
        if !tok.quoted && (tok.text == "--confirm" || tok.text == "--confirm-shaders") {
            confirm_shaders = true;
        } else {
            return Err(StoreError::apply_syntax(
                line,
                &format!("unexpected rename option '{}'", tok.text),
                "use: rename <old> <new> [--confirm]",
            ));
        }
    }
    Ok(vec![SceneOp::Rename {
        old_name,
        new_name,
        confirm_shaders,
    }])
}

fn parse_lock(line: usize, args: &[Token]) -> Result<Vec<SceneOp>, StoreError> {
    if args.len() < 2 {
        return Err(StoreError::apply_syntax(
            line,
            "lock requires <target> --why \"<reason>\"",
            "use: lock <name>[.<key>] --why \"owner approved\"",
        ));
    }
    let target = args[0].text.clone();
    let rest = &args[1..];
    let why = if !rest[0].quoted && rest[0].text == "--why" {
        if rest.len() != 2 {
            return Err(StoreError::apply_syntax(
                line,
                "lock --why requires a reason string",
                "use: lock <name>[.<key>] --why \"owner approved\"",
            ));
        }
        rest[1].text.clone()
    } else if rest.len() == 1 {
        rest[0].text.clone()
    } else {
        return Err(StoreError::apply_syntax(
            line,
            "unexpected arguments to lock",
            "use: lock <name>[.<key>] --why \"owner approved\"",
        ));
    };
    Ok(vec![SceneOp::Lock { target, why }])
}

fn parse_hold(line: usize, args: &[Token]) -> Result<Vec<SceneOp>, StoreError> {
    let (target, why) = match args {
        [target] => (target, "set by hand"),
        [target, flag, why] if !flag.quoted && flag.text == "--why" => (target, why.text.as_str()),
        _ => {
            return Err(StoreError::apply_syntax(
                line,
                "hold requires one target and, if you like, a reason",
                "use: hold <name>[.<key>] [--why \"set by hand\"]",
            ));
        }
    };
    Ok(vec![SceneOp::Hold {
        target: target.text.clone(),
        why: why.to_string(),
    }])
}

fn parse_unlock(line: usize, args: &[Token]) -> Result<Vec<SceneOp>, StoreError> {
    if args.len() != 1 {
        return Err(StoreError::apply_syntax(
            line,
            "unlock and release require exactly one target",
            "use: unlock <name>[.<key>], or: release <name>[.<key>]",
        ));
    }
    Ok(vec![SceneOp::Unlock {
        target: args[0].text.clone(),
    }])
}

fn parse_scale(line: usize, args: &[Token]) -> Result<Vec<SceneOp>, StoreError> {
    let usage = "use: scale <name> <factor> [--axis x|y|z]";
    let texts: Vec<&str> = args.iter().map(|arg| arg.text.as_str()).collect();
    let (name, factor, axis) = match texts[..] {
        [name, factor] => (name, factor, None),
        [name, factor, "--axis", axis] => (name, factor, Some(axis)),
        _ => return Err(StoreError::apply_syntax(line, "scale requires <name> <factor>", usage)),
    };
    let axis = axis.map(|axis| {
        let known = ["x", "y", "z"].iter().position(|one| *one == axis);
        known.ok_or_else(|| StoreError::apply_syntax(line, &format!("no axis '{axis}'"), usage))
    });
    let factor = factor.parse::<f64>().map_err(|_| {
        StoreError::apply_syntax(
            line,
            &format!("invalid scale factor '{factor}'"),
            "use a positive number: scale castle 1.25",
        )
    })?;
    Ok(vec![SceneOp::Scale { name: name.to_owned(), factor, axis: axis.transpose()? }])
}

fn parse_value_str(raw: &str, was_quoted: bool) -> Value {
    if was_quoted {
        return Value::String(raw.to_string());
    }
    if let Ok(v) = serde_json::from_str::<Value>(raw) {
        return v;
    }
    Value::String(raw.to_string())
}

/// Tokenize one command line, preserving:
/// - double-quoted `"..."` and single-quoted `'...'` strings
/// - balanced JSON `{...}` and `[...]` literals (even with internal spaces)
/// - `key={...}` / `key=[...]` / `key="value"` inline pairs
/// - trailing `# comments` outside quotes/brackets
fn tokenize_line(line: &str, line_no: usize) -> Result<Vec<Token>, StoreError> {
    let chars: Vec<char> = line.chars().collect();
    let len = chars.len();
    let mut i = 0usize;
    let mut tokens = Vec::new();

    while i < len {
        while i < len && chars[i].is_whitespace() {
            i += 1;
        }
        if i >= len || chars[i] == '#' {
            break;
        }

        // Quoted token
        if chars[i] == '"' || chars[i] == '\'' {
            let quote = chars[i];
            i += 1;
            let mut buf = String::new();
            let mut closed = false;
            while i < len {
                let c = chars[i];
                if c == '\\' && quote == '"' && i + 1 < len {
                    i += 1;
                    match chars[i] {
                        'n' => buf.push('\n'),
                        't' => buf.push('\t'),
                        'r' => buf.push('\r'),
                        '"' => buf.push('"'),
                        '\\' => buf.push('\\'),
                        other => {
                            buf.push('\\');
                            buf.push(other);
                        }
                    }
                    i += 1;
                    continue;
                }
                if c == quote {
                    closed = true;
                    i += 1;
                    break;
                }
                buf.push(c);
                i += 1;
            }
            if !closed {
                return Err(StoreError::apply_syntax(
                    line_no,
                    "unterminated quoted string",
                    "close the quote on this line",
                ));
            }
            tokens.push(Token {
                text: buf,
                quoted: true,
            });
            continue;
        }

        // Unquoted token (may include balanced `{...}` / `[...]` JSON structures)
        let mut buf = String::new();
        let mut brace_depth = 0usize;
        let mut bracket_depth = 0usize;
        let mut in_json_string = false;

        while i < len {
            let c = chars[i];
            if in_json_string {
                buf.push(c);
                if c == '\\' && i + 1 < len {
                    i += 1;
                    buf.push(chars[i]);
                } else if c == '"' {
                    in_json_string = false;
                }
                i += 1;
                continue;
            }

            if brace_depth == 0 && bracket_depth == 0 {
                if c.is_whitespace() || c == '#' {
                    break;
                }
                if c == '"' {
                    in_json_string = true;
                    buf.push(c);
                    i += 1;
                    continue;
                }
            } else if c == '"' {
                in_json_string = true;
                buf.push(c);
                i += 1;
                continue;
            }

            match c {
                '{' => brace_depth += 1,
                '}' => {
                    if brace_depth == 0 {
                        return Err(StoreError::apply_syntax(
                            line_no,
                            "unmatched '}'",
                            "check JSON braces on this line",
                        ));
                    }
                    brace_depth -= 1;
                }
                '[' => bracket_depth += 1,
                ']' => {
                    if bracket_depth == 0 {
                        return Err(StoreError::apply_syntax(
                            line_no,
                            "unmatched ']'",
                            "check JSON brackets on this line",
                        ));
                    }
                    bracket_depth -= 1;
                }
                _ => {}
            }
            buf.push(c);
            i += 1;
        }

        if in_json_string || brace_depth != 0 || bracket_depth != 0 {
            return Err(StoreError::apply_syntax(
                line_no,
                "unterminated JSON literal",
                "close all quotes, braces and brackets on this line",
            ));
        }

        tokens.push(Token {
            text: buf,
            quoted: false,
        });
    }

    Ok(tokens)
}
