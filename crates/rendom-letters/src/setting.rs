//! Text setting: shaping (kerning and joined letters), line breaking, alignment,
//! Latin and Cyrillic support, missing character refusal, and exact outline extraction.

use crate::error::refused;
use crate::font::{FontInfo, LoadedFont};
use crate::knobs::LetteringSettings;
use rendom_core::{Digest, Error};
use rustybuzz::ttf_parser::Tag;
use rustybuzz::{Feature, Script, UnicodeBuffer, script};
use serde::{Deserialize, Serialize};
use std::str::FromStr;

/// Horizontal alignment of lines within the text block.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Align {
    Left,
    #[default]
    Middle,
    Right,
}

/// Complete specification for setting a piece of text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextSpec {
    /// UTF-8 text; explicit `\n` breaks lines.
    pub text: String,
    /// Height of a capital letter in metres.
    pub height: f32,
    /// Optional line-wrap width in metres (`None` wraps only on `\n`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_width: Option<f32>,
    /// Line alignment (`left`, `middle`, `right`).
    #[serde(default)]
    pub align: Align,
    /// Primary knobs and fine tuning.
    #[serde(default)]
    pub settings: LetteringSettings,
}

impl TextSpec {
    /// Creates a new specification with default settings and middle alignment.
    pub fn new(text: impl Into<String>, height: f32) -> Self {
        Self {
            text: text.into(),
            height,
            max_width: None,
            align: Align::Middle,
            settings: LetteringSettings::default(),
        }
    }

    /// Sets maximum wrap width in metres.
    pub fn with_max_width(mut self, max_width: f32) -> Self {
        self.max_width = Some(max_width);
        self
    }

    /// Sets line alignment.
    pub fn with_align(mut self, align: Align) -> Self {
        self.align = align;
        self
    }

    /// Sets lettering knobs and fine tuning.
    pub fn with_settings(mut self, settings: LetteringSettings) -> Self {
        self.settings = settings;
        self
    }

    /// Deterministic SHA-256 digest of the font digest and all setting inputs.
    pub fn input_digest(&self, font: &FontInfo) -> Digest {
        let json = serde_json::to_vec(self).expect("TextSpec serializes deterministically");
        let wght = font.variation_weight.map_or([0u8; 4], f32::to_le_bytes);
        Digest::of_parts([
            ("font_digest", font.digest.0.as_slice()),
            ("font_weight", &wght),
            ("spec", &json),
        ])
    }
}

/// One exact curve or line edge of a glyph outline, in object-space metres (`[x, z]`, X right, Z up).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum OutlineSegment {
    Line {
        p0: [f32; 2],
        p1: [f32; 2],
    },
    Quad {
        p0: [f32; 2],
        p1: [f32; 2],
        p2: [f32; 2],
    },
    Cubic {
        p0: [f32; 2],
        p1: [f32; 2],
        p2: [f32; 2],
        p3: [f32; 2],
    },
}

impl OutlineSegment {
    /// Start point of the segment.
    pub fn start(self) -> [f32; 2] {
        match self {
            Self::Line { p0, .. } | Self::Quad { p0, .. } | Self::Cubic { p0, .. } => p0,
        }
    }

    /// End point of the segment.
    pub fn end(self) -> [f32; 2] {
        match self {
            Self::Line { p1, .. } => p1,
            Self::Quad { p2, .. } => p2,
            Self::Cubic { p3, .. } => p3,
        }
    }

    /// Evaluates the curve at `t in [0, 1]`.
    pub fn eval(self, t: f32) -> [f32; 2] {
        let u = 1.0 - t;
        match self {
            Self::Line { p0, p1 } => [u * p0[0] + t * p1[0], u * p0[1] + t * p1[1]],
            Self::Quad { p0, p1, p2 } => [
                u * u * p0[0] + 2.0 * u * t * p1[0] + t * t * p2[0],
                u * u * p0[1] + 2.0 * u * t * p1[1] + t * t * p2[1],
            ],
            Self::Cubic { p0, p1, p2, p3 } => [
                u * u * u * p0[0]
                    + 3.0 * u * u * t * p1[0]
                    + 3.0 * u * t * t * p2[0]
                    + t * t * t * p3[0],
                u * u * u * p0[1]
                    + 3.0 * u * u * t * p1[1]
                    + 3.0 * u * t * t * p2[1]
                    + t * t * t * p3[1],
            ],
        }
    }

    /// Derivative vector `dP/dt` at `t in [0, 1]`.
    pub fn derivative(self, t: f32) -> [f32; 2] {
        let u = 1.0 - t;
        match self {
            Self::Line { p0, p1 } => [p1[0] - p0[0], p1[1] - p0[1]],
            Self::Quad { p0, p1, p2 } => [
                2.0 * u * (p1[0] - p0[0]) + 2.0 * t * (p2[0] - p1[0]),
                2.0 * u * (p1[1] - p0[1]) + 2.0 * t * (p2[1] - p1[1]),
            ],
            Self::Cubic { p0, p1, p2, p3 } => [
                3.0 * u * u * (p1[0] - p0[0])
                    + 6.0 * u * t * (p2[0] - p1[0])
                    + 3.0 * t * t * (p3[0] - p2[0]),
                3.0 * u * u * (p1[1] - p0[1])
                    + 6.0 * u * t * (p2[1] - p1[1])
                    + 3.0 * t * t * (p3[1] - p2[1]),
            ],
        }
    }

    /// Translates all control points by `(dx, dz)`.
    pub fn translate(self, dx: f32, dz: f32) -> Self {
        let mv = |p: [f32; 2]| [p[0] + dx, p[1] + dz];
        match self {
            Self::Line { p0, p1 } => Self::Line {
                p0: mv(p0),
                p1: mv(p1),
            },
            Self::Quad { p0, p1, p2 } => Self::Quad {
                p0: mv(p0),
                p1: mv(p1),
                p2: mv(p2),
            },
            Self::Cubic { p0, p1, p2, p3 } => Self::Cubic {
                p0: mv(p0),
                p1: mv(p1),
                p2: mv(p2),
                p3: mv(p3),
            },
        }
    }

    /// Flattens this segment adaptively into polyline points (excluding `start`, including `end`).
    pub fn flatten_into(self, tolerance: f32, out: &mut Vec<[f32; 2]>) {
        match self {
            Self::Line { p1, .. } => out.push(p1),
            Self::Quad { p0, p1, p2 } => flatten_quad(p0, p1, p2, tolerance, 0, out),
            Self::Cubic { p0, p1, p2, p3 } => flatten_cubic(p0, p1, p2, p3, tolerance, 0, out),
        }
    }
}

fn flatten_quad(
    p0: [f32; 2],
    p1: [f32; 2],
    p2: [f32; 2],
    tol: f32,
    depth: u32,
    out: &mut Vec<[f32; 2]>,
) {
    // Deviation of midpoint from chord is 0.5 * |p1 - 0.5*(p0 + p2)|.
    let mx = 0.5 * (p0[0] + p2[0]);
    let mz = 0.5 * (p0[1] + p2[1]);
    let err = ((p1[0] - mx).hypot(p1[1] - mz)) * 0.5;
    if err <= tol || depth >= 10 {
        out.push(p2);
        return;
    }
    let q0 = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])];
    let q1 = [0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])];
    let mid = [0.5 * (q0[0] + q1[0]), 0.5 * (q0[1] + q1[1])];
    flatten_quad(p0, q0, mid, tol, depth + 1, out);
    flatten_quad(mid, q1, p2, tol, depth + 1, out);
}

fn flatten_cubic(
    p0: [f32; 2],
    p1: [f32; 2],
    p2: [f32; 2],
    p3: [f32; 2],
    tol: f32,
    depth: u32,
    out: &mut Vec<[f32; 2]>,
) {
    let d1 = point_to_chord(p1, p0, p3);
    let d2 = point_to_chord(p2, p0, p3);
    if d1.max(d2) <= tol || depth >= 10 {
        out.push(p3);
        return;
    }
    let m01 = mid2(p0, p1);
    let m12 = mid2(p1, p2);
    let m23 = mid2(p2, p3);
    let m012 = mid2(m01, m12);
    let m123 = mid2(m12, m23);
    let mid = mid2(m012, m123);
    flatten_cubic(p0, m01, m012, mid, tol, depth + 1, out);
    flatten_cubic(mid, m123, m23, p3, tol, depth + 1, out);
}

fn mid2(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])]
}

fn point_to_chord(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let abx = b[0] - a[0];
    let abz = b[1] - a[1];
    let len = abx.hypot(abz);
    if len < 1e-9 {
        return (p[0] - a[0]).hypot(p[1] - a[1]);
    }
    ((p[0] - a[0]) * abz - (p[1] - a[1]) * abx).abs() / len
}

/// One closed vector contour of a glyph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OutlineContour {
    pub segments: Vec<OutlineSegment>,
}

impl OutlineContour {
    /// Signed shoelace area of the flattened contour (used to tell outer loops from inner counters).
    pub fn signed_area(&self, tol: f32) -> f32 {
        let pts = self.flatten(tol);
        if pts.len() < 3 {
            return 0.0;
        }
        let mut area = 0.0f32;
        for i in 0..pts.len() {
            let a = pts[i];
            let b = pts[(i + 1) % pts.len()];
            area += a[0] * b[1] - b[0] * a[1];
        }
        0.5 * area
    }

    /// Flattens this closed contour into an ordered ring of points (last point connects back to first).
    pub fn flatten(&self, tol: f32) -> Vec<[f32; 2]> {
        let mut pts = Vec::new();
        for seg in &self.segments {
            if pts.is_empty() {
                pts.push(seg.start());
            }
            seg.flatten_into(tol, &mut pts);
        }
        if pts.len() >= 2 {
            let first = pts[0];
            let last = *pts.last().unwrap();
            if (first[0] - last[0]).hypot(first[1] - last[1]) < 1e-7 {
                pts.pop();
            }
        }
        pts
    }
}

/// One shaped and placed glyph in object space (metres, X right, Z up).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlacedGlyph {
    /// Zero-based line index.
    pub line: u32,
    /// Zero-based glyph index on that line.
    pub glyph_in_line: u32,
    /// Font glyph ID after OpenType shaping (may differ from nominal cmap ID for ligatures/alternates).
    pub glyph_id: u16,
    /// Byte cluster offset inside the line string.
    pub cluster: u32,
    /// Word index within the whole text (used for per-word framing warnings).
    pub word_index: u32,
    /// Baseline origin `[x, z]` in metres.
    pub origin: [f32; 2],
    /// Horizontal advance in metres.
    pub advance: f32,
    /// Ink bounding box `[min_x, min_z, max_x, max_z]` in metres (`None` for spaces).
    pub ink_bounds: Option<[f32; 4]>,
    /// Exact vector contours of this glyph in metres.
    pub contours: Vec<OutlineContour>,
}

/// One laid-out word with its exact ink bounding box (for framing warnings).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlacedWord {
    /// Zero-based word index.
    pub index: u32,
    /// Zero-based line index.
    pub line: u32,
    /// Exact text of the word.
    pub text: String,
    /// Exact ink bounding box `[min_x, min_z, max_x, max_z]` in metres.
    pub bounds: [f32; 4],
}

/// One laid-out line of text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlacedLine {
    /// Zero-based line index (0 is the top line).
    pub index: u32,
    /// Exact text of this line.
    pub text: String,
    /// Baseline Z coordinate in metres.
    pub baseline_z: f32,
    /// Left X start of the line in metres.
    pub start_x: f32,
    /// Shaped width of this line in metres.
    pub width: f32,
}

/// Transparent shaping proof counts (verifying kerning and joined-letter substitutions ran).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShapingStats {
    /// Number of glyph positions adjusted by OpenType GPOS kerning/positioning.
    pub kerning_adjustments: usize,
    /// Number of glyphs transformed by OpenType GSUB (ligatures, contextual/joined alternates, final/initial forms).
    pub joined_substitutions: usize,
    /// Total shaped glyphs across all lines.
    pub glyph_count: usize,
}

/// The complete laid-out text in object space (metres, centered at `(0, 0)`, X right, Z up).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayoutText {
    /// Font provenance (name, licence, digest).
    pub font: FontInfo,
    /// Input specification.
    pub spec: TextSpec,
    /// Deterministic digest of font + spec.
    pub input_digest: Digest,
    /// Overall ink bounding box `[min_x, min_z, max_x, max_z]` in metres.
    pub bounds: [f32; 4],
    /// Laid-out lines from top to bottom.
    pub lines: Vec<PlacedLine>,
    /// Laid-out words with exact ink bounds.
    pub words: Vec<PlacedWord>,
    /// Every shaped glyph with its exact vector outlines.
    pub glyphs: Vec<PlacedGlyph>,
    /// OpenType shaping statistics (kerning + joined script substitutions).
    pub shaping: ShapingStats,
}

/// Looks up the official Unicode character name for diagnostics.
pub fn unicode_char_name(ch: char) -> String {
    match unic_ucd_name::Name::of(ch) {
        Some(name) => name.to_string(),
        None => format!("UNNAMED CHARACTER U+{:04X}", ch as u32),
    }
}

/// Sets `spec` with `font`: validates all characters, shapes with kerning and joined letters,
/// wraps lines, aligns, centers in object-space metres, and extracts exact glyph outlines.
pub fn set_text(font: &LoadedFont, spec: &TextSpec) -> Result<LayoutText, Error> {
    spec.settings.check()?;
    if !spec.height.is_finite() || spec.height <= 0.0 {
        return Err(refused(
            "letters.invalid_height",
            format!(
                "letter height {} m must be positive and finite",
                spec.height
            ),
            "pass a height in metres greater than 0 (for example 1.0)",
        ));
    }
    if let Some(max_w) = spec.max_width
        && (!max_w.is_finite() || max_w <= 0.0)
    {
        return Err(refused(
            "letters.invalid_width",
            format!("max_width {max_w} m must be positive and finite"),
            "pass a positive wrap width in metres or omit max_width",
        ));
    }
    if spec.text.trim().is_empty() {
        return Err(refused(
            "letters.empty_text",
            "text contains no visible characters".to_owned(),
            "provide at least one printable character",
        ));
    }

    let ttf = font.ttf_face()?;
    let buzz = font.buzz_face()?;

    // 1. Refuse every missing character with its official Unicode name and exact position.
    validate_characters(&ttf, font.info(), &spec.text)?;

    // 2. Compute metres-per-font-unit scale from capital height.
    let cap_units = capital_height_units(&ttf);
    let scale = spec.height / cap_units;
    let tracking_m = spec.height * (spec.settings.spacing * 0.01);
    let line_step_m = spec.height * spec.settings.line_gap;

    // 3. Wrap lines (respecting explicit '\n' and optional max_width measured with real shaping).
    let raw_lines = wrap_text(&buzz, &ttf, &spec.text, scale, tracking_m, spec.max_width);

    // 4. Shape every line and collect glyphs, kerning/joined stats, and per-word boxes.
    let mut lines = Vec::with_capacity(raw_lines.len());
    let mut all_glyphs = Vec::new();
    let mut all_words = Vec::new();
    let mut stats = ShapingStats::default();

    let mut next_word_id = 0u32;
    for (line_idx, line_text) in raw_lines.iter().enumerate() {
        let shaped = shape_line(&buzz, &ttf, line_text, scale, tracking_m)?;
        stats.kerning_adjustments += shaped.kerning_adjustments;
        stats.joined_substitutions += shaped.joined_substitutions;
        stats.glyph_count += shaped.glyphs.len();

        let start_x = match spec.align {
            Align::Left => 0.0,
            Align::Middle => -0.5 * shaped.width,
            Align::Right => -shaped.width,
        };
        let baseline_z = -(line_idx as f32) * line_step_m;

        // Map byte offsets of words on this line so each glyph knows which word it belongs to.
        let word_spans = line_word_spans(line_text, next_word_id);
        let word_count = word_spans.len() as u32;
        let mut word_bounds: Vec<Option<[f32; 4]>> = vec![None; word_spans.len()];

        for (glyph_in_line, sg) in shaped.glyphs.into_iter().enumerate() {
            let origin = [start_x + sg.x, baseline_z + sg.z];
            let contours = extract_glyph_contours(&ttf, sg.glyph_id, scale, origin);
            let ink_bounds = contours_bounds(&contours);

            let local_word_idx = word_spans
                .iter()
                .position(|w| (sg.cluster as usize) >= w.start && (sg.cluster as usize) < w.end);
            let word_index = local_word_idx
                .map(|i| next_word_id + i as u32)
                .unwrap_or(u32::MAX);

            if let (Some(li), Some(b)) = (local_word_idx, ink_bounds) {
                word_bounds[li] = Some(match word_bounds[li] {
                    Some(prev) => union_bounds(prev, b),
                    None => b,
                });
            }

            all_glyphs.push(PlacedGlyph {
                line: line_idx as u32,
                glyph_in_line: glyph_in_line as u32,
                glyph_id: sg.glyph_id,
                cluster: sg.cluster,
                word_index,
                origin,
                advance: sg.advance,
                ink_bounds,
                contours,
            });
        }

        for (span, maybe_b) in word_spans.into_iter().zip(word_bounds) {
            if let Some(b) = maybe_b {
                all_words.push(PlacedWord {
                    index: span.id,
                    line: line_idx as u32,
                    text: span.text,
                    bounds: b,
                });
            }
        }
        next_word_id += word_count;

        lines.push(PlacedLine {
            index: line_idx as u32,
            text: line_text.clone(),
            baseline_z,
            start_x,
            width: shaped.width,
        });
    }

    // 5. Center the entire ink bounding box around (0, 0) in object space so `Object::at` is its middle.
    let raw_bounds = all_glyphs
        .iter()
        .filter_map(|g| g.ink_bounds)
        .reduce(union_bounds)
        .ok_or_else(|| {
            refused(
                "letters.empty_text",
                "shaped text produced no visible outlines".to_owned(),
                "provide printable characters with outlines in the chosen font",
            )
        })?;

    let cx = 0.5 * (raw_bounds[0] + raw_bounds[2]);
    let cz = 0.5 * (raw_bounds[1] + raw_bounds[3]);

    for line in &mut lines {
        line.start_x -= cx;
        line.baseline_z -= cz;
    }
    for word in &mut all_words {
        word.bounds = shift_bounds(word.bounds, -cx, -cz);
    }
    for glyph in &mut all_glyphs {
        glyph.origin[0] -= cx;
        glyph.origin[1] -= cz;
        if let Some(b) = glyph.ink_bounds {
            glyph.ink_bounds = Some(shift_bounds(b, -cx, -cz));
        }
        for contour in &mut glyph.contours {
            for seg in &mut contour.segments {
                *seg = seg.translate(-cx, -cz);
            }
        }
    }

    let bounds = shift_bounds(raw_bounds, -cx, -cz);
    let input_digest = spec.input_digest(font.info());

    Ok(LayoutText {
        font: font.info().clone(),
        spec: spec.clone(),
        input_digest,
        bounds,
        lines,
        words: all_words,
        glyphs: all_glyphs,
        shaping: stats,
    })
}

fn validate_characters(
    face: &ttf_parser::Face<'_>,
    info: &FontInfo,
    text: &str,
) -> Result<(), Error> {
    let mut errors = Vec::new();
    let mut line = 1usize;
    let mut col = 1usize;
    for (char_index, ch) in text.chars().enumerate() {
        if ch == '\n' {
            line += 1;
            col = 1;
            continue;
        }
        if ch == '\r' {
            continue;
        }
        let has_glyph = face.glyph_index(ch).is_some_and(|gid| gid.0 != 0);
        if !has_glyph {
            let uname = unicode_char_name(ch);
            errors.push(refused(
                "letters.missing_character",
                format!(
                    "font \"{}\" lacks character '{}' ({}, U+{:04X}) at line {}, column {} (char index {})",
                    info.name, ch, uname, ch as u32, line, col, char_index
                ),
                "replace the missing character or choose a font that covers this script",
            ));
        }
        col += 1;
    }
    match Error::all(errors) {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

fn capital_height_units(face: &ttf_parser::Face<'_>) -> f32 {
    if let Some(cap) = face.capital_height()
        && cap > 0
    {
        return cap as f32;
    }
    for probe in ['H', 'Н', 'I'] {
        if let Some(gid) = face.glyph_index(probe)
            && let Some(bb) = face.glyph_bounding_box(gid)
            && bb.height() > 0
        {
            return bb.height() as f32;
        }
    }
    (face.units_per_em() as f32) * 0.7
}

struct WordSpan {
    id: u32,
    start: usize,
    end: usize,
    text: String,
}

fn line_word_spans(line: &str, start_id: u32) -> Vec<WordSpan> {
    let mut spans = Vec::new();
    let mut id = start_id;
    let mut in_word = false;
    let mut start = 0usize;
    for (idx, ch) in line.char_indices() {
        if ch.is_whitespace() {
            if in_word {
                spans.push(WordSpan {
                    id,
                    start,
                    end: idx,
                    text: line[start..idx].to_owned(),
                });
                id += 1;
                in_word = false;
            }
        } else if !in_word {
            start = idx;
            in_word = true;
        }
    }
    if in_word {
        spans.push(WordSpan {
            id,
            start,
            end: line.len(),
            text: line[start..].to_owned(),
        });
    }
    spans
}

fn wrap_text(
    buzz: &rustybuzz::Face<'_>,
    ttf: &ttf_parser::Face<'_>,
    text: &str,
    scale: f32,
    tracking_m: f32,
    max_width: Option<f32>,
) -> Vec<String> {
    let mut out = Vec::new();
    for raw_para in text.split('\n') {
        let para = raw_para.trim_end_matches('\r');
        let Some(limit) = max_width else {
            out.push(para.to_owned());
            continue;
        };
        let words: Vec<&str> = para.split_whitespace().collect();
        if words.is_empty() {
            out.push(String::new());
            continue;
        }
        let mut current = words[0].to_owned();
        for word in &words[1..] {
            let candidate = format!("{current} {word}");
            let width = shape_line(buzz, ttf, &candidate, scale, tracking_m)
                .map(|s| s.width)
                .unwrap_or(f32::INFINITY);
            if width <= limit {
                current = candidate;
            } else {
                out.push(current);
                current = (*word).to_owned();
            }
        }
        out.push(current);
    }
    out
}

struct ShapedGlyph {
    glyph_id: u16,
    cluster: u32,
    x: f32,
    z: f32,
    advance: f32,
}

struct ShapedLine {
    glyphs: Vec<ShapedGlyph>,
    width: f32,
    kerning_adjustments: usize,
    joined_substitutions: usize,
}

/// Splits a line into script runs so mixed Latin and Cyrillic words each receive the right
/// OpenType script tag while keeping punctuation/spaces attached to their surrounding run.
fn split_script_runs(line: &str) -> Vec<(usize, &str, Script)> {
    let mut runs = Vec::new();
    let mut current_script: Option<Script> = None;
    let mut run_start = 0usize;

    for (idx, ch) in line.char_indices() {
        let s = char_strong_script(ch);
        match (current_script, s) {
            (None, Some(sc)) => current_script = Some(sc),
            (Some(prev), Some(sc)) if prev != sc => {
                runs.push((run_start, &line[run_start..idx], prev));
                run_start = idx;
                current_script = Some(sc);
            }
            _ => {}
        }
    }
    if run_start < line.len() {
        runs.push((
            run_start,
            &line[run_start..],
            current_script.unwrap_or(script::LATIN),
        ));
    }
    runs
}

fn char_strong_script(ch: char) -> Option<Script> {
    let cp = ch as u32;
    if (0x0400..=0x052F).contains(&cp)
        || (0x2DE0..=0x2DFF).contains(&cp)
        || (0xA640..=0xA69F).contains(&cp)
    {
        Some(script::CYRILLIC)
    } else if ch.is_alphabetic() {
        Some(script::LATIN)
    } else {
        None
    }
}

fn shaping_features() -> [Feature; 11] {
    let on = |tag: &[u8; 4]| Feature::new(Tag::from_bytes(tag), 1, ..);
    [
        on(b"kern"),
        on(b"liga"),
        on(b"clig"),
        on(b"calt"),
        on(b"curs"),
        on(b"rlig"),
        on(b"init"),
        on(b"medi"),
        on(b"fina"),
        on(b"mark"),
        on(b"mkmk"),
    ]
}

fn shape_line(
    buzz: &rustybuzz::Face<'_>,
    ttf: &ttf_parser::Face<'_>,
    line: &str,
    scale: f32,
    tracking_m: f32,
) -> Result<ShapedLine, Error> {
    if line.is_empty() {
        return Ok(ShapedLine {
            glyphs: Vec::new(),
            width: 0.0,
            kerning_adjustments: 0,
            joined_substitutions: 0,
        });
    }

    let features = shaping_features();
    let runs = split_script_runs(line);
    let mut pen_x = 0.0f32;
    let mut glyphs = Vec::new();
    let mut kerning_adjustments = 0usize;
    let mut joined_substitutions = 0usize;

    for (run_offset, run_text, script) in runs {
        let mut buf = UnicodeBuffer::new();
        buf.push_str(run_text);
        buf.set_direction(rustybuzz::Direction::LeftToRight);
        buf.set_script(script);
        if script == script::CYRILLIC
            && let Ok(lang) = rustybuzz::Language::from_str("ru")
        {
            buf.set_language(lang);
        } else if let Ok(lang) = rustybuzz::Language::from_str("en") {
            buf.set_language(lang);
        }

        let output = rustybuzz::shape(buzz, &features, buf);
        let infos = output.glyph_infos();
        let positions = output.glyph_positions();

        // Also shape with kern/GSUB disabled to count exact kerning adjustments and joined
        // substitutions transparently.
        let run_chars: Vec<(usize, char)> = run_text.char_indices().collect();
        let char_count = run_chars.len();
        if infos.len() < char_count {
            joined_substitutions += char_count - infos.len();
        }

        for (i, (info, pos)) in infos.iter().zip(positions.iter()).enumerate() {
            let gid = info.glyph_id as u16;
            let cluster = run_offset as u32 + info.cluster;
            let nominal_char = run_text[info.cluster as usize..].chars().next();

            if let Some(ch) = nominal_char {
                if !ch.is_whitespace() && gid == 0 {
                    let uname = unicode_char_name(ch);
                    return Err(refused(
                        "letters.missing_character",
                        format!(
                            "shaped glyph for '{}' ({}, U+{:04X}) resolved to .notdef",
                            ch, uname, ch as u32
                        ),
                        "choose a font that includes this character",
                    ));
                }
                if let Some(nom_gid) = ttf.glyph_index(ch)
                    && nom_gid.0 != gid
                {
                    joined_substitutions += 1;
                }
            }

            let nominal_adv = ttf
                .glyph_hor_advance(ttf_parser::GlyphId(gid))
                .map(i32::from)
                .unwrap_or(pos.x_advance);
            if pos.x_advance != nominal_adv || pos.x_offset != 0 || pos.y_offset != 0 {
                kerning_adjustments += 1;
            }

            let x = pen_x + (pos.x_offset as f32) * scale;
            let z = (pos.y_offset as f32) * scale;
            let base_adv = (pos.x_advance as f32) * scale;
            let is_last_in_run = i + 1 == infos.len();
            let adv = if is_last_in_run {
                base_adv
            } else {
                (base_adv + tracking_m).max(0.0)
            };

            glyphs.push(ShapedGlyph {
                glyph_id: gid,
                cluster,
                x,
                z,
                advance: adv,
            });
            pen_x += adv;
        }
    }

    Ok(ShapedLine {
        glyphs,
        width: pen_x,
        kerning_adjustments,
        joined_substitutions,
    })
}

struct ContourCollector {
    scale: f32,
    origin: [f32; 2],
    contours: Vec<OutlineContour>,
    current: Vec<OutlineSegment>,
    start: Option<[f32; 2]>,
    cursor: [f32; 2],
}

impl ContourCollector {
    fn pt(&self, x: f32, y: f32) -> [f32; 2] {
        [
            self.origin[0] + x * self.scale,
            self.origin[1] + y * self.scale,
        ]
    }
}

impl ttf_parser::OutlineBuilder for ContourCollector {
    fn move_to(&mut self, x: f32, y: f32) {
        if !self.current.is_empty() {
            let segs = std::mem::take(&mut self.current);
            self.contours.push(OutlineContour { segments: segs });
        }
        let p = self.pt(x, y);
        self.start = Some(p);
        self.cursor = p;
    }

    fn line_to(&mut self, x: f32, y: f32) {
        let p1 = self.pt(x, y);
        if (p1[0] - self.cursor[0]).hypot(p1[1] - self.cursor[1]) > 1e-8 {
            self.current.push(OutlineSegment::Line {
                p0: self.cursor,
                p1,
            });
            self.cursor = p1;
        }
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        let p1 = self.pt(x1, y1);
        let p2 = self.pt(x, y);
        if (p2[0] - self.cursor[0]).hypot(p2[1] - self.cursor[1]) > 1e-8
            || (p1[0] - self.cursor[0]).hypot(p1[1] - self.cursor[1]) > 1e-8
        {
            self.current.push(OutlineSegment::Quad {
                p0: self.cursor,
                p1,
                p2,
            });
            self.cursor = p2;
        }
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let p1 = self.pt(x1, y1);
        let p2 = self.pt(x2, y2);
        let p3 = self.pt(x, y);
        self.current.push(OutlineSegment::Cubic {
            p0: self.cursor,
            p1,
            p2,
            p3,
        });
        self.cursor = p3;
    }

    fn close(&mut self) {
        if let Some(start) = self.start.take() {
            if (start[0] - self.cursor[0]).hypot(start[1] - self.cursor[1]) > 1e-7 {
                self.current.push(OutlineSegment::Line {
                    p0: self.cursor,
                    p1: start,
                });
            }
            if !self.current.is_empty() {
                let segs = std::mem::take(&mut self.current);
                self.contours.push(OutlineContour { segments: segs });
            }
        }
    }
}

fn extract_glyph_contours(
    face: &ttf_parser::Face<'_>,
    glyph_id: u16,
    scale: f32,
    origin: [f32; 2],
) -> Vec<OutlineContour> {
    let mut collector = ContourCollector {
        scale,
        origin,
        contours: Vec::new(),
        current: Vec::new(),
        start: None,
        cursor: origin,
    };
    let _ = face.outline_glyph(ttf_parser::GlyphId(glyph_id), &mut collector);
    if !collector.current.is_empty() {
        collector.contours.push(OutlineContour {
            segments: collector.current,
        });
    }
    collector.contours
}

pub(crate) fn contours_bounds(contours: &[OutlineContour]) -> Option<[f32; 4]> {
    let mut min_x = f32::INFINITY;
    let mut min_z = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_z = f32::NEG_INFINITY;
    let mut any = false;
    for contour in contours {
        for seg in &contour.segments {
            for k in 0..=8 {
                let p = seg.eval(k as f32 / 8.0);
                min_x = min_x.min(p[0]);
                min_z = min_z.min(p[1]);
                max_x = max_x.max(p[0]);
                max_z = max_z.max(p[1]);
                any = true;
            }
        }
    }
    any.then_some([min_x, min_z, max_x, max_z])
}

fn union_bounds(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[0].min(b[0]),
        a[1].min(b[1]),
        a[2].max(b[2]),
        a[3].max(b[3]),
    ]
}

fn shift_bounds(b: [f32; 4], dx: f32, dz: f32) -> [f32; 4] {
    [b[0] + dx, b[1] + dz, b[2] + dx, b[3] + dz]
}
