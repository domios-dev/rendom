//! Lettering: words as things in the scene.
//!
//! Turns a font and a text into deterministic, digest-named files so a film folder never carries
//! a font file and every frame draws standalone:
//! - Sharp-corner multi-channel + true signed distance layer in metres ([`DistanceLayer`])
//! - Hand-ordered outlines and centre lines ([`PathSet`], shared with the ink task)
//! - Even interior and outline point tables in `rendom.table/1` format ([`PointTableFile`])
//! - Legibility warnings for framing/safe edges ([`check_framing`]) and weak contrast
//!   ([`check_contrast`])

pub mod distance;
pub mod error;
pub mod font;
pub mod knobs;
pub mod paths;
pub mod points;
pub mod render;
pub mod setting;
pub mod warnings;

pub use distance::{
    DistanceLayer, ExactOutlineOracle, LayerMaker, SavedFile, build_distance_layer,
    exact_outline_signed_distance,
};
pub use font::{
    BuiltinFont, FontInfo, FontSource, LoadedFont, PLAIN_FONT_PATH, PLAIN_LICENCE_PATH,
    PLAIN_LICENCE_TEXT, WRITTEN_FONT_PATH, WRITTEN_LICENCE_PATH, WRITTEN_LICENCE_TEXT,
};
pub use knobs::{
    FINE_KNOBS, FineTuning, KnobHistory, KnobSpec, LetteringSettings, PRIMARY_KNOBS, Preset,
    all_knobs, knob_spec,
};
pub use paths::{
    PATHS_SCHEMA, PathKind, PathPoint, PathQuality, PathSet, StrokePath, extract_centre_lines,
    extract_outlines,
};
pub use points::{
    PointPlacement, PointTableFile, PointTableMaker, TABLE_SCHEMA, generate_points,
    scatter_and_return,
};
pub use render::{
    RenderedPicture, render_contrast_panel, render_glow_sign_scene, render_points_frame,
    render_solid_shadow_scene, render_writing_frame,
};
pub use setting::{
    Align, LayoutText, OutlineContour, OutlineSegment, PlacedGlyph, PlacedLine, PlacedWord,
    ShapingStats, TextSpec, set_text, unicode_char_name,
};
pub use warnings::{
    ContrastConfig, ContrastReport, FrameEdge, FramingReport, FramingSeverity, LetteringPlacement,
    WordFramingWarning, check_contrast, check_framing,
};

use rendom_core::Error;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Complete answer returned when baking all lettering artifacts into a film directory.
///
/// Names the font, its licence, and its SHA-256 digest without ever copying the font into `dir`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BakedLettering {
    /// Font provenance (name, licence, licence path if bundled, digest).
    pub font: FontInfo,
    /// Shaping proof counts (kerning adjustments and joined-letter substitutions).
    pub shaping: ShapingStats,
    /// Saved sharp-corner distance layer (`.rdl`).
    pub distance_layer: SavedFile,
    /// Saved hand-ordered outline paths (`.paths.json`).
    pub outline_paths: SavedFile,
    /// Saved hand-ordered centre-line paths (`.paths.json`).
    pub centre_paths: SavedFile,
    /// Honest quality summary of the inferred centre lines.
    pub centre_quality: PathQuality,
    /// Saved interior point table (`rendom.table/1`, `.json`).
    pub interior_points: SavedFile,
    /// Saved outline point table (`rendom.table/1`, `.json`).
    pub outline_points: SavedFile,
}

/// Bakes distance layer, outline paths, centre-line paths, interior points, and outline points
/// for `spec` into `dir` under `<stem>_*` names with each file's digest in its filename.
///
/// Never copies any font file into `dir`. Running twice on the same inputs writes byte-for-byte
/// identical files.
pub fn bake_all(
    source: &FontSource,
    spec: &TextSpec,
    dir: &Path,
    stem: &str,
) -> Result<BakedLettering, Error> {
    let font = LoadedFont::load(source)?;
    let layout = set_text(&font, spec)?;
    let layer = build_distance_layer(&layout)?;
    let outlines = extract_outlines(&layout);
    let centres = extract_centre_lines(&layout, Some(&layer));
    let interior_pts = generate_points(&layout, &layer, PointPlacement::Interior)?;
    let outline_pts = generate_points(&layout, &layer, PointPlacement::Outline)?;

    let distance_layer = layer.save_in(dir, &format!("{stem}_distance"))?;
    let outline_paths = outlines.save_in(dir, &format!("{stem}_outlines"))?;
    let centre_paths = centres.save_in(dir, &format!("{stem}_centres"))?;
    let interior_points = interior_pts.save_in(dir, &format!("{stem}_points_interior"))?;
    let outline_points = outline_pts.save_in(dir, &format!("{stem}_points_outline"))?;

    Ok(BakedLettering {
        font: layout.font,
        shaping: layout.shaping,
        distance_layer,
        outline_paths,
        centre_paths,
        centre_quality: centres.quality,
        interior_points,
        outline_points,
    })
}
