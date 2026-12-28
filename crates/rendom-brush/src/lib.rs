//! Physical CPU brushes, cutout stamps, simulated watercolour washes, layers, and semantic model painting.
//!
//! No GPU or renderer is required; the same seed produces the same stroke bit for bit.

pub mod brush;
pub mod canvas;
pub mod colour;
pub mod foliage;
pub mod follow;
pub mod hand;
pub mod history;
pub mod model_paint;
pub mod paper;
pub mod pigment;
pub mod rng;
pub mod sheet;
pub mod stamp;
pub mod tile;
pub mod watercolour;

pub use brush::{
    BrushDynamics, BrushKind, BrushStroke, StrokePoint, build_natural_path, paint_stroke,
    paint_stroke_with_dynamics,
};
pub use canvas::{BlendMode, Composite, PaintCanvas, PaintLayer, write_before_after_png};
pub use colour::{NamedColour, PALETTE, PigmentOptical, linear3_to_srgb, lookup_named, parse_colour, srgb3_to_linear};
pub use foliage::{
    FoliageKind, FoliageSheetManifest, PaintedTextureSet, SheetEntry, composite_over_bg,
    finalize_painted_textures, generate_painted_foliage_sheets, pack_sheet_grid, paint_bark_strip,
    paint_far_tree, paint_larch_bough, paint_pine_pad, paint_spruce_bough,
};
pub use history::{DOC_SCHEMA, LayerMeta, PaintDocument, StrokeOp, StrokeRecord, WashChargeSpec, resolve_doc_colour};
pub use model_paint::{
    MODEL_PAINT_SCHEMA, ModelPaintDoc, ModelStrokeRecord, ModelSurface, PLACE_WORDS, RECIPES,
    expand_recipe, render_model_preview_rgba, write_model_before_after_png, write_model_turntable_png,
};
pub use paper::{PaperField, PaperKind};
pub use pigment::{
    BANDS, SpectralPigment, builtin_spectral_pigment, generate_mixing_chart_rgba,
    km_glaze_spectrum, km_layer_rt, km_wet_mix_over, linear_rgb_to_spectrum, mix_wet_rgb,
    resolve_spectral, spectrum_to_linear_rgb,
};
pub use sheet::{SheetReport, generate_specimen_sheets};
pub use stamp::{
    BUILTIN_PACKS, CutSheetReport, CutStampEntry, Stamp, StampMode, StampPack, StampPlacement,
    cut_sheet, generate_builtin_pack, load_stamp_pack, load_stamp_png, save_pack_pngs,
    stamp_along_path, stamp_once, stamp_scatter,
};
pub use tile::{
    RoughnessMode, TILE_SCHEMA, TileBlend, TileChannels, TileManifest, TileSpace, read_rgba_png,
    write_gray8_png, write_gray16_png, write_rgba_png,
};
pub use watercolour::{WashCharge, lift_wash, simulate_wash};

use rendom_core::{Error, Failure};
use std::io::Write;
use std::path::Path;

/// Writes `bytes` atomically to `path` via a sibling temporary file and `rendom_files::replace`.
pub(crate) fn save_bytes(path: &Path, bytes: &[u8]) -> Result<(), Error> {
    let error = |e: std::io::Error| {
        Error::new(
            Failure::Engine,
            "brush.write",
            format!("{}: {e}", path.display()),
            "check the output path and disk space",
        )
    };
    let folder = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(folder).map_err(error)?;
    let mut temp = tempfile::NamedTempFile::new_in(folder).map_err(error)?;
    temp.write_all(bytes).map_err(error)?;
    temp.as_file().sync_all().map_err(error)?;
    rendom_files::replace(temp.path(), path).map_err(error)
}
