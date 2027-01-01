//! Shot-space paint-over: capture, edge alignment, de-lighting, surface skin projection,
//! depth-placed shot layers, and workshop shape jobs.

pub mod look;
pub mod project;
pub mod session;
pub mod tile;
pub mod tone;

pub use look::{LookOptions, LookReport, inspect_and_heal};
pub use project::{
    BareFill, ProjectedSkin, SkinProjectOptions, ZeroMetrics, compare_srgb_with_outline,
    pose_mesh_at, project_skin_uv,
};
pub use session::{
    PaintSession, SESSION_SCHEMA, SessionFiles, SessionObject, build_mask,
    colorize_ids, make_outline, read_f32_buffer, read_ids_buffer, write_f32_buffer,
    write_ids_buffer,
};
pub use tile::{
    BlendMode, PaintDiffStats, PaintTile, RoughnessMode, TILE_SCHEMA, TileChannels, TileManifest,
    TileSpace, encode_rgba8_png, load_paint_diff_input, load_paint_input, read_rgba8_png,
    write_gray8_png, write_gray16_png, write_rgba8_png,
};
pub use tone::{
    DelightResult, StrippedPost, clean_scene_for_paint, delight_pixel, invert_tone_curve,
    linear_to_srgb, post_from_scene, srgb_to_linear, tone_curve,
};

use rendom_core::{Error, Failure};

pub(crate) fn refused(code: &str, message: impl Into<String>, next: impl Into<String>) -> Error {
    Error::new(Failure::Refused, code, message, next)
}

pub(crate) fn not_found(code: &str, message: impl Into<String>, next: impl Into<String>) -> Error {
    Error::new(Failure::NotFound, code, message, next)
}

/// Atomically writes `bytes` to `path` via `rendom_output::write_atomically`.
pub fn write_bytes_atomic(path: &std::path::Path, bytes: &[u8]) -> Result<(), Error> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| {
            refused(
                "shot_paint.write_failed",
                format!("cannot create {}: {e}", parent.display()),
                "check directory permissions",
            )
        })?;
    }
    rendom_output::write_atomically(path, true, |file| {
        use std::io::Write;
        file.write_all(bytes)
            .map_err(|e| rendom_output::OutputError::from_io(e, path, "write bytes"))
    })
    .map_err(|e| {
        refused(
            "shot_paint.write_failed",
            format!("cannot write {}: {e}", path.display()),
            "check disk space and permissions",
        )
    })
}
