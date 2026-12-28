//! Shot paint session manifest (`paint.json`) and companion map I/O
//! (`frame.png`, `clean.png`, `linear.exr`, `light.exr`, `albedo.exr`, `depth.exr`,
//! `depth.png`, `normals.png`, `names.png`, `ids.bin`, `names.json`, `outline.png`, `mask.png`).

use crate::tone::{PostSnapshot, StrippedPost};
use crate::{not_found, refused};
use rendom_core::math::{Turn, Vec3};
use rendom_core::{Camera, Digest, Error};
use rendom_image::{ColorSpace, Extent2D, Image, LayerKind, PixelBuffer, PixelFormat};
use rendom_output::{ExrWriteOptions, read_exr, write_exr_image};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Schema identifier for `paint.json`.
pub const SESSION_SCHEMA: &str = "rendom.shot.paint/1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionObject {
    pub id: u32,
    pub name: String,
    pub build_kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh_digest: Option<String>,
    pub world_pos: Vec3,
    pub world_turn: Turn,
    pub world_size: Vec3,
    pub pixel_count: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bbox_px: Option<[u32; 4]>,
    pub piece_ids: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionFiles {
    pub frame: String,
    pub clean: String,
    pub linear: String,
    pub light_png: String,
    pub light_exr: String,
    pub albedo_png: String,
    pub albedo_exr: String,
    pub depth_png: String,
    pub depth_exr: String,
    pub normals: String,
    pub names_png: String,
    pub names_json: String,
    pub ids_bin: String,
    pub outline: String,
    pub mask: String,
}

impl Default for SessionFiles {
    fn default() -> Self {
        Self {
            frame: "frame.png".into(),
            clean: "clean.png".into(),
            linear: "linear.exr".into(),
            light_png: "light.png".into(),
            light_exr: "light.exr".into(),
            albedo_png: "albedo.png".into(),
            albedo_exr: "albedo.exr".into(),
            depth_png: "depth.png".into(),
            depth_exr: "depth.exr".into(),
            normals: "normals.png".into(),
            names_png: "names.png".into(),
            names_json: "names.json".into(),
            ids_bin: "ids.bin".into(),
            outline: "outline.png".into(),
            mask: "mask.png".into(),
        }
    }
}

/// Complete record written to `paint.json` by `rendom shot paint start`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PaintSession {
    pub schema: String,
    pub scene: String,
    pub time: String,
    pub scene_rev: u64,
    pub shot: String,
    pub frame: u32,
    pub tick: i64,
    pub quality: String,
    pub frame_size: [u32; 2],
    pub camera: Camera,
    #[serde(default, skip_serializing_if = "Option::is_none", rename = "box")]
    pub box_rect: Option<[u32; 4]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub things: Vec<String>,
    pub film_post: PostSnapshot,
    pub clean_post: PostSnapshot,
    pub stripped_for_clean: StrippedPost,
    pub depth_range_m: [f32; 2],
    pub objects: Vec<SessionObject>,
    pub files: SessionFiles,
}

impl PaintSession {
    pub fn write(&self, folder: &Path) -> Result<PathBuf, Error> {
        let path = folder.join("paint.json");
        let text = serde_json::to_string_pretty(self).map_err(|e| {
            refused(
                "shot_paint.encode_failed",
                format!("cannot serialize paint.json: {e}"),
                "report this engine bug",
            )
        })?;
        crate::write_bytes_atomic(&path, text.as_bytes())?;
        Ok(path)
    }

    pub fn load(dir_or_json: &Path) -> Result<(Self, PathBuf), Error> {
        let (json_path, dir) = if dir_or_json.is_dir() {
            (dir_or_json.join("paint.json"), dir_or_json.to_path_buf())
        } else {
            let dir = dir_or_json
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("."));
            (dir_or_json.to_path_buf(), dir)
        };
        let text = std::fs::read_to_string(&json_path).map_err(|e| {
            not_found(
                "shot_paint.no_session",
                format!("cannot read session {}: {e}", json_path.display()),
                "run `rendom shot paint start SHOT --at <frame>` first or pass --from DIR",
            )
        })?;
        let session: Self = serde_json::from_str(&text).map_err(|e| {
            refused(
                "shot_paint.bad_session",
                format!("cannot parse {}: {e}", json_path.display()),
                "re-run `rendom shot paint start`",
            )
        })?;
        if session.schema != SESSION_SCHEMA {
            return Err(refused(
                "shot_paint.bad_session",
                format!(
                    "unsupported session schema \"{}\" (expected {SESSION_SCHEMA})",
                    session.schema
                ),
                "re-run `rendom shot paint start` with this version of rendom",
            ));
        }
        Ok((session, dir))
    }

    pub fn object_by_id(&self, id: u32) -> Option<&SessionObject> {
        self.objects.iter().find(|o| o.id == id)
    }
}

/// Writes an RGB32F or R32F image to OpenEXR atomically.
pub fn write_f32_buffer(
    path: &Path,
    width: u32,
    height: u32,
    channels: usize,
    data: &[f32],
    is_depth: bool,
) -> Result<(), Error> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| {
            refused(
                "shot_paint.write_failed",
                format!("cannot create {}: {e}", parent.display()),
                "check directory permissions",
            )
        })?;
    }
    let extent = Extent2D::new(width, height).map_err(|e| {
        refused("shot_paint.bad_image", format!("bad extent: {e}"), "check dimensions")
    })?;
    let (format, space) = match (channels, is_depth) {
        (1, _) => (PixelFormat::R32F, ColorSpace::Data),
        (3, false) => (PixelFormat::Rgb32F, ColorSpace::LinearSrgb),
        (4, false) => (PixelFormat::Rgba32F, ColorSpace::LinearSrgb),
        _ => {
            return Err(refused(
                "shot_paint.bad_image",
                format!("unsupported EXR channel count {channels}"),
                "use 1, 3, or 4 f32 channels",
            ));
        }
    };
    let image = Image::from_f32(extent, format, space, data.to_vec()).map_err(|e| {
        refused("shot_paint.bad_image", format!("EXR image build failed: {e}"), "check length")
    })?;
    let (layer_name, layer_kind) = if is_depth {
        ("depth", LayerKind::Depth)
    } else {
        ("color", LayerKind::Color)
    };
    write_exr_image(path, layer_name, layer_kind, &image, ExrWriteOptions::default()).map_err(|e| {
        refused(
            "shot_paint.write_failed",
            format!("cannot write EXR {}: {e}", path.display()),
            "check disk space",
        )
    })?;
    Ok(())
}

/// Reads an RGB32F or R32F OpenEXR file written by [`write_f32_buffer`].
pub fn read_f32_buffer(path: &Path) -> Result<(u32, u32, usize, Vec<f32>), Error> {
    let frame = read_exr(path).map_err(|e| {
        not_found(
            "shot_paint.missing_exr",
            format!("cannot read EXR {}: {e}", path.display()),
            "re-run `rendom shot paint start`",
        )
    })?;
    let layer = frame.layers().first().ok_or_else(|| {
        refused("shot_paint.bad_exr", format!("EXR {} has no layers", path.display()), "re-run start")
    })?;
    let img = layer.image();
    let (w, h) = (img.width(), img.height());
    let channels = img.format().channels() as usize;
    let vals = match img.pixels() {
        PixelBuffer::F32(v) => v.clone(),
        PixelBuffer::F16(v) => v.iter().map(|h| h.to_f32()).collect(),
        _ => {
            return Err(refused(
                "shot_paint.bad_exr",
                format!("EXR {} is not float data", path.display()),
                "re-run `rendom shot paint start`",
            ));
        }
    };
    Ok((w, h, channels, vals))
}

/// Writes exact `(object_id, piece_id)` pairs as compact little-endian `u32` pairs (`ids.bin`).
pub fn write_ids_buffer(path: &Path, ids: &[[u32; 2]]) -> Result<Digest, Error> {
    let bytes: &[u8] = bytemuck::cast_slice(ids);
    crate::write_bytes_atomic(path, bytes)?;
    Ok(Digest::of(bytes))
}

/// Reads `(object_id, piece_id)` pairs from `ids.bin`.
pub fn read_ids_buffer(path: &Path, expected_pixels: usize) -> Result<Vec<[u32; 2]>, Error> {
    let bytes = std::fs::read(path).map_err(|e| {
        not_found(
            "shot_paint.missing_ids",
            format!("cannot read {}: {e}", path.display()),
            "re-run `rendom shot paint start`",
        )
    })?;
    if bytes.len() != expected_pixels * 8 {
        return Err(refused(
            "shot_paint.bad_ids",
            format!(
                "{} has {} bytes, expected {}",
                path.display(),
                bytes.len(),
                expected_pixels * 8
            ),
            "re-run `rendom shot paint start`",
        ));
    }
    let mut out = vec![[0u32; 2]; expected_pixels];
    for (i, chunk) in bytes.chunks_exact(8).enumerate() {
        out[i] = [
            u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
            u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
        ];
    }
    Ok(out)
}

/// Generates a deterministic colour-coded visualization of object IDs (`names.png`).
pub fn colorize_ids(ids: &[[u32; 2]]) -> Vec<u8> {
    let mut rgba = Vec::with_capacity(ids.len() * 4);
    for &[obj, _piece] in ids {
        if obj == 0 {
            rgba.extend_from_slice(&[0, 0, 0, 255]);
        } else {
            let h = obj.wrapping_mul(2_654_435_761);
            let r = 64 + ((h >> 16) & 0x7f) as u8 + 32;
            let g = 64 + ((h >> 8) & 0x7f) as u8 + 32;
            let b = 64 + (h & 0x7f) as u8 + 32;
            rgba.extend_from_slice(&[r, g, b, 255]);
        }
    }
    rgba
}

/// Builds a sharp 1-pixel silhouette + depth-discontinuity outline guide (`0` or `255` per pixel).
pub fn make_outline(
    ids: &[[u32; 2]],
    depth: &[f32],
    width: u32,
    height: u32,
    camera: &Camera,
) -> Vec<u8> {
    let (w, h) = (width as usize, height as usize);
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let [obj, _] = ids[i];
            let d = depth[i];
            let px_m = if d > 0.0 {
                camera.pixel_size(d, height)
            } else {
                0.0
            };
            let jump = (6.0 * px_m).max(0.05 * d);
            let mut edge = false;
            for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                    continue;
                }
                let j = (ny as usize) * w + (nx as usize);
                if ids[j][0] != obj {
                    edge = true;
                    break;
                }
                let dj = depth[j];
                if (d > 0.0) != (dj > 0.0) || (d > 0.0 && (d - dj).abs() > jump) {
                    edge = true;
                    break;
                }
            }
            if edge {
                out[i] = 255;
            }
        }
    }
    out
}

/// Builds the 8-bit editable mask from optional `--box [x,y,w,h]` and optional allowed object IDs.
pub fn build_mask(
    ids: &[[u32; 2]],
    width: u32,
    height: u32,
    box_rect: Option<[u32; 4]>,
    allowed_objects: Option<&[u32]>,
) -> Vec<u8> {
    let (w, h) = (width as usize, height as usize);
    let mut mask = vec![0u8; w * h];
    let (x0, y0, x1, y1) = match box_rect {
        Some([bx, by, bw, bh]) => (
            (bx as usize).min(w),
            (by as usize).min(h),
            ((bx + bw) as usize).min(w),
            ((by + bh) as usize).min(h),
        ),
        None => (0, 0, w, h),
    };
    for y in y0..y1 {
        for x in x0..x1 {
            let i = y * w + x;
            let ok = match allowed_objects {
                Some(allowed) => allowed.contains(&ids[i][0]),
                None => true,
            };
            if ok {
                mask[i] = 255;
            }
        }
    }
    mask
}

/// Builds `names.json` summary map from `SessionObject` list.
pub fn names_table_json(objects: &[SessionObject]) -> serde_json::Value {
    let mut by_name = BTreeMap::new();
    for obj in objects {
        by_name.insert(
            obj.name.clone(),
            serde_json::json!({
                "id": obj.id,
                "build_kind": obj.build_kind,
                "pixels": obj.pixel_count,
                "bbox_px": obj.bbox_px,
                "pieces": obj.piece_ids.len(),
            }),
        );
    }
    serde_json::json!({
        "schema": "rendom.shot.paint.names/1",
        "objects": by_name,
    })
}
