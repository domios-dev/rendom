//! Built-in search across guide pages, commands, engine keys, and error codes (`rendom guide find`).

use crate::guide::{EXTRA_ERRORS, TOPICS, error_output, makers, render_markdown};
use crate::table::{self, Output, edit_distance};
use rendom_core::{Envelope, Error, Failure};
use rendom_layout::CLASSES;
use rendom_look::styles::STYLES;
use rendom_look::{KINDS as LOOK_KINDS, knobs as look_knobs};
use rendom_motion::evaluate::engine_operators;
use rendom_render::Quality;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

const DEFAULT_LIMIT: usize = 8;
const MAX_LIMIT: usize = 20;

/// Stop-words dropped from multi-word queries so content words drive ranking.
const STOP_WORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "how",
    "i", "in", "into", "is", "it", "me", "my", "of", "on", "or", "should", "that", "the", "this",
    "to", "too", "want", "what", "where", "which", "with", "you",
];

/// Simple synonym groups (already normalized to stem-friendly lowercase forms).
const SYNONYM_GROUPS: &[&[&str]] = &[
    &["bevel", "chamfer", "fillet"],
    &["rig", "skeleton", "bone", "armature", "skin", "joint"],
    &["bake", "convert", "triangulate", "meshify"],
    &["rim", "outline", "silhouette", "contour"],
    &["fog", "mist", "haze", "atmosphere", "shaft", "cloud", "air", "valley"],
    &["wind", "breeze", "gust", "storm", "plume", "sand"],
    &["cloth", "fabric", "cape", "scarf", "coat", "ribbon"],
    &["tree", "forest", "spruce", "pine", "birch", "plant", "grow", "foliage", "shrub"],
    &["break", "fracture", "shatter", "collapse", "rubble", "debris"],
    &["video", "clip", "mp4", "movie", "encode", "ffmpeg", "export"],
    &["window", "preview", "live", "playback", "scrub", "timeline", "play", "viewer"],
    &["fast", "slow", "speed", "performance", "budget", "fps", "optimize", "realtime"],
    &["text", "letter", "font", "word", "title", "sign", "subtitle", "srt"],
    &["voice", "audio", "sound", "speech", "take", "retake", "clock", "dialogue"],
    &["paint", "style", "wash", "ink", "pencil", "print", "toon", "gouache", "palette"],
    &["star", "pole", "fan", "valence", "topology"],
    &["sdf", "distance", "field", "formula", "implicit"],
    &["error", "fail", "fault", "exit", "code", "refused"],
    &["team", "conflict", "lock", "hold", "undo", "history", "revision", "author"],
    &["camera", "lens", "fov", "vfov", "shot", "aperture", "dof", "shutter", "blur"],
    &["snow", "dust", "spark", "ember", "particle", "spray", "smoke", "puff"],
    &["material", "surface", "shader", "slang", "texture", "pbr", "wet", "roughness"],
    &["chair", "furniture", "prop", "part", "repeat", "row", "ring"],
    &["cache", "disk", "memory", "ram", "kept", "clear", "limit"],
    &["view", "wire", "wireframe", "depth", "normal"],
    &["compare", "diff", "sheet", "contact", "variant", "knob"],
    &["person", "character", "actor", "human", "walk"],
    &["light", "lamp", "sun", "key", "spot", "shadow", "moon", "sky"],
    &["mesh", "glb", "gltf", "model", "triangle"],
];

struct Candidate {
    kind: &'static str,
    topic: &'static str,
    title: String,
    summary: String,
    body: String,
    read: String,
    /// Lines used to extract a contextual one-line snippet for guide pages.
    lines: Vec<String>,
}

struct QueryTerm {
    raw: String,
    stem: String,
    synonyms: Vec<String>,
}

/// Entry point for `rendom guide find <words...> [--limit N] [--json]`.
pub fn run_find(args: &[String], json_mode: bool) -> Output {
    let mut limit = DEFAULT_LIMIT;
    let mut query_words: Vec<&str> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--limit" {
            let Some(val) = args.get(i + 1) else {
                return error_output(
                    "guide find",
                    Error::new(
                        Failure::Usage,
                        "cli.usage",
                        "--limit requires a number (1..20)",
                        "use `rendom guide find <words...> [--limit N]`",
                    ),
                    json_mode,
                );
            };
            let Ok(parsed) = val.parse::<usize>() else {
                return error_output(
                    "guide find",
                    Error::new(
                        Failure::Usage,
                        "cli.usage",
                        format!("invalid --limit \"{val}\"; expected integer 1..={MAX_LIMIT}"),
                        "use `rendom guide find <words...> [--limit N]`",
                    ),
                    json_mode,
                );
            };
            if parsed == 0 || parsed > MAX_LIMIT {
                return error_output(
                    "guide find",
                    Error::new(
                        Failure::Usage,
                        "cli.usage",
                        format!("--limit {parsed} out of range (1..={MAX_LIMIT})"),
                        "use `rendom guide find <words...> [--limit N]`",
                    ),
                    json_mode,
                );
            }
            limit = parsed;
            i += 2;
            continue;
        }
        if arg.starts_with('-') {
            return error_output(
                "guide find",
                Error::new(
                    Failure::Usage,
                    "cli.usage",
                    format!("unknown flag \"{arg}\" for rendom guide find"),
                    "use `rendom guide find <words...> [--limit N] [--json]`",
                ),
                json_mode,
            );
        }
        query_words.push(arg);
        i += 1;
    }

    let query_text = query_words.join(" ").trim().to_owned();
    if query_text.is_empty() {
        return error_output(
            "guide find",
            Error::new(
                Failure::Usage,
                "cli.usage",
                "rendom guide find requires at least one word",
                "use `rendom guide find <words...>` (for example `rendom guide find bevel`)",
            ),
            json_mode,
        );
    }

    let terms = build_query_terms(&query_text);
    let corpus = build_corpus();
    let mut scored: Vec<(u32, usize, String)> = Vec::new();

    for (idx, item) in corpus.iter().enumerate() {
        if let Some((score, snippet)) = score_candidate(item, &terms) {
            scored.push((score, idx, snippet));
        }
    }

    scored.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| kind_rank(corpus[a.1].kind).cmp(&kind_rank(corpus[b.1].kind)))
            .then_with(|| corpus[a.1].read.cmp(&corpus[b.1].read))
    });

    // Deduplicate by read command and cap per-topic repeats so diverse hits surface first.
    let mut chosen: Vec<(u32, &Candidate, String)> = Vec::new();
    let mut seen_reads = BTreeSet::new();
    let mut per_topic: BTreeMap<&str, usize> = BTreeMap::new();
    let mut overflow: Vec<(u32, &Candidate, String)> = Vec::new();

    for (score, idx, snippet) in scored {
        let item = &corpus[idx];
        if !seen_reads.insert(item.read.clone()) {
            continue;
        }
        let count = per_topic.entry(item.topic).or_insert(0);
        if *count < 2 {
            *count += 1;
            chosen.push((score, item, snippet));
            if chosen.len() >= limit {
                break;
            }
        } else {
            overflow.push((score, item, snippet));
        }
    }
    if chosen.len() < limit {
        for entry in overflow {
            chosen.push(entry);
            if chosen.len() >= limit {
                break;
            }
        }
    }

    let mut text = String::new();
    writeln!(text, "FIND: {query_text} ({} matches)", chosen.len()).ok();
    writeln!(text).ok();
    if chosen.is_empty() {
        writeln!(
            text,
            "  No direct matches. Browse sections with `rendom guide` or live lists with `rendom guide list`."
        )
        .ok();
    } else {
        for (i, (_, item, snippet)) in chosen.iter().enumerate() {
            writeln!(text, "  {}. [{}] {}", i + 1, item.topic, snippet).ok();
            writeln!(text, "     -> {}", item.read).ok();
        }
    }

    if !json_mode {
        return Output::Text { text, exit: 0 };
    }

    let matches_json: Vec<Value> = chosen
        .iter()
        .map(|(score, item, snippet)| {
            json!({
                "topic": item.topic,
                "kind": item.kind,
                "line": snippet,
                "read": item.read,
                "score": score,
            })
        })
        .collect();
    let mut next: Vec<String> = chosen
        .iter()
        .take(3)
        .map(|(_, item, _)| item.read.clone())
        .collect();
    if next.is_empty() {
        next.push("rendom guide".into());
    }
    Output::Json(Envelope {
        command: "guide find".into(),
        result: Ok((
            json!({
                "query": query_text,
                "matches": matches_json,
                "text": text,
            }),
            next,
        )),
    })
}

fn kind_rank(kind: &str) -> u8 {
    match kind {
        "page" => 0,
        "command" => 1,
        "error" => 2,
        "key" => 3,
        _ => 4,
    }
}

fn normalize_spelling(word: &str) -> String {
    match word {
        "color" => "colour".into(),
        "colors" => "colours".into(),
        "colored" => "coloured".into(),
        "gray" => "grey".into(),
        "meter" => "metre".into(),
        "meters" => "metres".into(),
        "center" => "centre".into(),
        "centers" => "centres".into(),
        "centered" => "centred".into(),
        "beveled" => "bevelled".into(),
        "beveling" => "bevelling".into(),
        "modeling" => "modelling".into(),
        "modeled" => "modelled".into(),
        other => other.to_owned(),
    }
}

fn stem(word: &str) -> String {
    let w = normalize_spelling(word);
    if w.len() <= 3 {
        return w;
    }
    if let Some(base) = w.strip_suffix("ies")
        && base.len() >= 2
    {
        return format!("{base}y");
    }
    if let Some(base) = w.strip_suffix("ied")
        && base.len() >= 2
    {
        return format!("{base}y");
    }
    if let Some(base) = w.strip_suffix("ing")
        && base.len() >= 3
    {
        // Doubled consonant: "running" -> "run", "trimming" -> "trim", "bevell" -> "bevel".
        let bytes = base.as_bytes();
        if bytes.len() >= 2 && bytes[bytes.len() - 1] == bytes[bytes.len() - 2] {
            return base[..base.len() - 1].to_owned();
        }
        return match base {
            "bak" => "bake".into(),
            "mak" => "make".into(),
            "mov" => "move".into(),
            "shad" => "shade".into(),
            "fram" => "frame".into(),
            "sav" => "save".into(),
            "tim" => "time".into(),
            "slid" => "slide".into(),
            "shin" => "shine".into(),
            "glid" => "glide".into(),
            "scal" => "scale".into(),
            "plac" => "place".into(),
            "chang" => "change".into(),
            "carv" => "carve".into(),
            "encod" => "encode".into(),
            "retarget" => "retarget".into(),
            _ => base.to_owned(),
        };
    }
    if let Some(base) = w.strip_suffix("ed")
        && base.len() >= 3
    {
        let bytes = base.as_bytes();
        if bytes.len() >= 2 && bytes[bytes.len() - 1] == bytes[bytes.len() - 2] {
            return base[..base.len() - 1].to_owned();
        }
        return match base {
            "bak" => "bake".into(),
            "mov" => "move".into(),
            "shad" => "shade".into(),
            "fram" => "frame".into(),
            "sav" => "save".into(),
            "tim" => "time".into(),
            "scal" => "scale".into(),
            "plac" => "place".into(),
            "chang" => "change".into(),
            "encod" => "encode".into(),
            "us" => "use".into(),
            "bas" => "base".into(),
            _ => base.to_owned(),
        };
    }
    if let Some(base) = w.strip_suffix("es")
        && base.len() >= 3
        && (base.ends_with("sh")
            || base.ends_with("ch")
            || base.ends_with('x')
            || base.ends_with('z')
            || base.ends_with('s'))
    {
        return base.to_owned();
    }
    if let Some(base) = w.strip_suffix('s')
        && base.len() >= 3
        && !w.ends_with("ss")
        && !w.ends_with("us")
        && !w.ends_with("is")
    {
        return base.to_owned();
    }
    if let Some(base) = w.strip_suffix("er")
        && base.len() >= 4
        && matches!(base, "fast" | "slow" | "soft" | "hard" | "dark" | "high" | "warm")
    {
        return base.to_owned();
    }
    if let Some(base) = w.strip_suffix("ly")
        && base.len() >= 4
    {
        return base.to_owned();
    }
    w
}

fn tokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let lower = text.to_ascii_lowercase();
    // Preserve dotted / underscored identifiers (e.g. `scene.conflict`, `screen_width`) as well as parts.
    for chunk in lower.split(|c: char| !(c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-')) {
        let trimmed = chunk.trim_matches(|c: char| c == '.' || c == '_' || c == '-');
        if trimmed.is_empty() {
            continue;
        }
        out.push(trimmed.to_owned());
        if trimmed.contains(['.', '_', '-']) {
            for part in trimmed.split(['.', '_', '-']) {
                if !part.is_empty() {
                    out.push(part.to_owned());
                }
            }
        }
    }
    out
}

fn synonyms_of(st: &str) -> Vec<String> {
    let mut out = Vec::new();
    for group in SYNONYM_GROUPS {
        if group.iter().any(|w| stem(w) == st) {
            for &w in *group {
                let s = stem(w);
                if s != st && !out.contains(&s) {
                    out.push(s);
                }
            }
        }
    }
    out
}

fn build_query_terms(query: &str) -> Vec<QueryTerm> {
    let raw_tokens = tokenize(query);
    let mut kept: Vec<String> = raw_tokens
        .iter()
        .filter(|t| !STOP_WORDS.contains(&t.as_str()))
        .cloned()
        .collect();
    if kept.is_empty() {
        kept = raw_tokens;
    }
    let mut seen = BTreeSet::new();
    let mut terms = Vec::new();
    for raw in kept {
        let st = stem(&raw);
        if !seen.insert(st.clone()) {
            continue;
        }
        let syns = synonyms_of(&st);
        terms.push(QueryTerm {
            raw,
            stem: st,
            synonyms: syns,
        });
    }
    terms
}

fn match_tokens_in_text(tokens: &[String], term: &QueryTerm) -> u32 {
    let mut best = 0u32;
    for tok in tokens {
        if tok == &term.raw {
            return 100;
        }
        let tok_stem = stem(tok);
        if tok_stem == term.stem {
            best = best.max(90);
            continue;
        }
        if term.stem.len() >= 4
            && (tok_stem.starts_with(&term.stem) || term.stem.starts_with(&tok_stem))
            && tok_stem.len() >= 4
        {
            best = best.max(65);
        }
        if term.synonyms.iter().any(|syn| syn == &tok_stem) {
            best = best.max(60);
        }
        if term.raw.len() >= 4 && tok.len() >= 4 && best < 45 {
            let max_dist = if term.raw.len() >= 7 { 2 } else { 1 };
            if edit_distance(tok, &term.raw) <= max_dist {
                best = best.max(45);
            }
        }
    }
    best
}

fn score_candidate(item: &Candidate, terms: &[QueryTerm]) -> Option<(u32, String)> {
    let title_toks = tokenize(&item.title);
    let summary_toks = tokenize(&item.summary);
    let body_toks = tokenize(&item.body);

    let mut total = 0u32;
    let mut matched_terms = 0usize;

    for term in terms {
        let t_score = match_tokens_in_text(&title_toks, term);
        let s_score = match_tokens_in_text(&summary_toks, term);
        let b_score = match_tokens_in_text(&body_toks, term);

        let term_best = (t_score * 3).max(s_score * 2).max(b_score);
        if term_best > 0 {
            matched_terms += 1;
            total += term_best;
            // Small additive boost when both title/summary and body reinforce the hit.
            if t_score > 0 && b_score > 0 {
                total += 25;
            }
        }
    }

    if matched_terms == 0 {
        return None;
    }

    // Strongly favour entries that cover more distinct query terms.
    let coverage_bonus = if terms.len() > 1 {
        ((matched_terms as u32) * 180) / (terms.len() as u32)
    } else {
        0
    };
    let all_terms_bonus = if terms.len() > 1 && matched_terms == terms.len() {
        160
    } else {
        0
    };
    let page_bonus = if item.kind == "page" && matched_terms == terms.len() {
        35
    } else {
        0
    };
    let score = total + coverage_bonus + all_terms_bonus + page_bonus;

    let snippet = if item.kind == "page" {
        pick_best_line(item, terms)
    } else {
        trim_line(&item.summary, 110)
    };
    Some((score, snippet))
}

fn pick_best_line(item: &Candidate, terms: &[QueryTerm]) -> String {
    let summary_toks = tokenize(&item.summary);
    let mut best_line = item.summary.as_str();
    let mut best_score: u32 = terms
        .iter()
        .map(|t| match_tokens_in_text(&summary_toks, t))
        .sum::<u32>()
        + 20;

    for line in &item.lines {
        let toks = tokenize(line);
        let mut s = 0u32;
        for t in terms {
            s += match_tokens_in_text(&toks, t);
        }
        if s > best_score {
            best_score = s;
            best_line = line.as_str();
        }
    }
    trim_line(best_line, 110)
}

fn trim_line(line: &str, max_chars: usize) -> String {
    let clean = line
        .trim()
        .trim_start_matches("- ")
        .trim_start_matches("# ")
        .replace("  ", " ");
    if clean.chars().count() <= max_chars {
        clean
    } else {
        let mut out: String = clean.chars().take(max_chars - 3).collect();
        out.push_str("...");
        out
    }
}

fn look_topic(kind_name: &str, knob_name: Option<&str>) -> &'static str {
    if kind_name == "light.rim"
        && knob_name.is_some_and(|k| k.starts_with("screen_"))
    {
        return "rim";
    }
    if kind_name == "material.plain" && knob_name == Some("rim_receiver") {
        return "rim";
    }
    match kind_name {
        "material.screen" => "screens",
        "material.dust" => "dust",
        "material.mesh" => "meshes",
        "material.film" => "shaders",
        k if k.starts_with("material.") => "materials",
        "light.sky" | "light.moon" => "sky",
        "light.rim" => "lights",
        k if k.starts_with("light.") => "lights",
        k if k.starts_with("air.") => "fog",
        "picture.finish" => "finish",
        _ => "materials",
    }
}

fn build_corpus() -> Vec<Candidate> {
    let mut out = Vec::new();

    // 1. All compiled guide pages.
    for topic in TOPICS {
        let rendered = render_markdown(topic.markdown);
        let mut lines = Vec::new();
        let mut in_fence = false;
        let mut heading_title = topic.name.to_owned();
        for line in rendered.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("```") {
                in_fence = !in_fence;
                continue;
            }
            if in_fence || trimmed.is_empty() {
                continue;
            }
            if let Some(h) = trimmed.strip_prefix("# ") {
                heading_title = format!("{} {} {}", topic.name, topic.section, h);
                continue;
            }
            if trimmed.starts_with("## ") || trimmed.starts_with("Run `rendom guide ") {
                continue;
            }
            lines.push(trimmed.to_owned());
        }
        out.push(Candidate {
            kind: "page",
            topic: topic.name,
            title: heading_title,
            summary: topic.summary.to_owned(),
            body: rendered,
            read: format!("rendom guide {}", topic.name),
            lines,
        });
    }

    // 2. All registered CLI commands.
    for cmd in table::all() {
        let name = cmd.name();
        let mut body = format!("{} {}", cmd.usage, cmd.next);
        for arg in cmd.args {
            write!(body, " {} {}", arg.name, arg.about).ok();
        }
        for err in cmd.errors {
            write!(body, " {} {}", err.code, err.when).ok();
        }
        out.push(Candidate {
            kind: "command",
            topic: cmd.topic,
            title: format!("rendom {name}"),
            summary: format!("rendom {name} — {}", cmd.summary),
            body,
            read: format!("rendom help {name}"),
            lines: Vec::new(),
        });
    }

    // 3. Live engine look kinds and knobs.
    for k in &LOOK_KINDS {
        let knobs = look_knobs(k.name);
        let mut kind_body = String::new();
        for knob in &knobs {
            write!(kind_body, " {} {}", knob.name, knob.see).ok();
            out.push(Candidate {
                kind: "key",
                topic: look_topic(k.name, Some(knob.name.as_ref())),
                title: format!("{} {}", k.name, knob.name),
                summary: format!("{}.{} — {}", k.name, knob.name, knob.see),
                body: format!("{} {} {}", k.about, knob.unit, knob.see),
                read: format!("rendom guide list materials {}", k.name),
                lines: Vec::new(),
            });
        }
        out.push(Candidate {
            kind: "key",
            topic: look_topic(k.name, None),
            title: k.name.to_owned(),
            summary: format!("{} — {}", k.name, k.about),
            body: kind_body,
            read: format!("rendom guide list materials {}", k.name),
            lines: Vec::new(),
        });
    }

    // 4. Presets, picture styles, operators, tables, stones, shapes, classes, qualities.
    for p in rendom_shading::presets::PRESETS {
        out.push(Candidate {
            kind: "key",
            topic: look_topic(p.kind, None),
            title: format!("preset {} {}", p.name, p.kind),
            summary: format!("preset {} ({}) — {}", p.name, p.kind, p.about),
            body: format!("{} {}", p.category, p.about),
            read: format!("rendom guide list presets {}", p.name),
            lines: Vec::new(),
        });
    }
    for style in &STYLES {
        let mut body = style.about.to_owned();
        for knob in style.knobs {
            write!(body, " {} {}", knob.name, knob.see).ok();
        }
        out.push(Candidate {
            kind: "key",
            topic: "pictures",
            title: format!("picture style {}", style.name),
            summary: format!("film.picture {} — {}", style.name, style.about),
            body,
            read: format!("rendom guide list pictures {}", style.name),
            lines: Vec::new(),
        });
    }
    for op in engine_operators() {
        let mut body = op.about.to_owned();
        for knob in &op.knobs {
            write!(body, " {} {}", knob.name, knob.see).ok();
        }
        out.push(Candidate {
            kind: "key",
            topic: "motions",
            title: format!("operator {}", op.name),
            summary: format!("operator {} — {}", op.name, op.about),
            body,
            read: format!("rendom guide list operators {}", op.name),
            lines: Vec::new(),
        });
    }
    for builtin in &rendom_parts::BUILTINS {
        let mut body = builtin.about.to_owned();
        for knob in builtin.knobs() {
            write!(body, " {} {}", knob.name, knob.see).ok();
        }
        out.push(Candidate {
            kind: "key",
            topic: "tables",
            title: format!("table builtin {}", builtin.name),
            summary: format!("table {} — {}", builtin.name, builtin.about),
            body,
            read: format!("rendom guide list tables {}", builtin.name),
            lines: Vec::new(),
        });
    }
    for (name, about, knobs) in makers() {
        let mut body = (*about).to_owned();
        for knob in knobs {
            write!(body, " {} {}", knob.name, knob.see).ok();
        }
        out.push(Candidate {
            kind: "key",
            topic: "breaking",
            title: format!("table maker {name}"),
            summary: format!("{name} — {about}"),
            body,
            read: format!("rendom guide list tables {name}"),
            lines: Vec::new(),
        });
    }
    for stone in &rendom_parts::STONES {
        out.push(Candidate {
            kind: "key",
            topic: "parts",
            title: format!("stone {}", stone.name),
            summary: format!("stone {} — {}", stone.name, stone.about),
            body: stone.about.to_owned(),
            read: format!("rendom guide list stones {}", stone.name),
            lines: Vec::new(),
        });
    }
    for shape in rendom_kit::shapes() {
        let mut body = shape.about.as_ref().to_owned();
        for knob in &shape.values {
            write!(body, " {} {}", knob.name, knob.see).ok();
        }
        out.push(Candidate {
            kind: "key",
            topic: "shapes",
            title: format!("shape {}", shape.name),
            summary: format!("shape {} — {}", shape.name, shape.about),
            body,
            read: format!("rendom guide list shapes {}", shape.name),
            lines: Vec::new(),
        });
    }
    for cls in CLASSES {
        let alias = cls.alias.unwrap_or("");
        out.push(Candidate {
            kind: "key",
            topic: "sizes",
            title: format!("size class {} {alias}", cls.name),
            summary: format!("size class {}{}", cls.name, cls.alias.map_or(String::new(), |a| format!(" (alias {a})"))),
            body: format!("size class metres {} {alias}", cls.name),
            read: format!("rendom guide list classes {}", cls.name),
            lines: Vec::new(),
        });
    }
    for qname in Quality::NAMES {
        let q = Quality::named(qname).expect("valid quality");
        out.push(Candidate {
            kind: "key",
            topic: "rendering",
            title: format!("quality {qname}"),
            summary: format!("quality {qname} — {}x{}, {} samples", q.size[0], q.size[1], q.samples),
            body: format!("render quality {qname} samples resolution"),
            read: format!("rendom guide list qualities {qname}"),
            lines: Vec::new(),
        });
    }

    // 5. All documented error codes.
    let mut errors: BTreeMap<&str, (&str, &str)> = BTreeMap::new();
    for cmd in table::all() {
        for err in cmd.errors {
            errors.entry(err.code).or_insert((cmd.topic, err.when));
        }
    }
    for &(code, _, _, when) in EXTRA_ERRORS {
        errors.entry(code).or_insert(("errors", when));
    }
    for (code, (topic, when)) in errors {
        out.push(Candidate {
            kind: "error",
            topic,
            title: format!("error {code}"),
            summary: format!("{code} — {when}"),
            body: format!("error {code} {when}"),
            read: format!("rendom guide list errors {code}"),
            lines: Vec::new(),
        });
    }

    out
}
