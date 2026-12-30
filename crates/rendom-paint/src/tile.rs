//! Shared paint-tile contract (`rendom.paint.tile/1`)
//! plus PNG read/write helpers so `rendom shot paint put` seamlessly consumes both plain
//! PNG paintings and multi-channel brush/wash tiles.

use crate::{not_found, refused};
use rendom_core::Error;
use serde::{Deserialize, Serialize};
use std::io::BufReader;
use std::path::{Path, PathBuf};

/// Versioned schema identifier for a structured paint tile.
pub const TILE_SCHEMA: &str = "rendom.paint.tile/1";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TileSpace {
    #[default]
    Screen,
    Uv,
    Object,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoughnessMode {
    #[default]
    Replace,
    Delta,
    None,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlendMode {
    #[default]
    Over,
    Multiply,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TileChannels {
    pub colour: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cover: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roughness: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<String>,
}

fn default_lit() -> f32 {
    0.0
}

fn default_height_scale_m() -> f32 {
    0.004
}

/// JSON manifest (`tile.json`) describing one tile of paint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TileManifest {
    pub schema: String,
    pub size: [u32; 2],
    #[serde(default)]
    pub space: TileSpace,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame_size: Option<[u32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none", rename = "box")]
    pub box_rect: Option<[u32; 4]>,
    #[serde(default = "default_lit")]
    pub lit: f32,
    #[serde(default)]
    pub blend: BlendMode,
    pub channels: TileChannels,
    #[serde(default)]
    pub roughness_mode: RoughnessMode,
    #[serde(default = "default_height_scale_m")]
    pub height_scale_m: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thing: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<serde_json::Value>,
}

/// Decoded paint tile normalized onto `[frame_size]` (or tile size for UV space).
#[derive(Debug, Clone)]
pub struct PaintTile {
    pub source_path: PathBuf,
    pub space: TileSpace,
    pub frame_size: [u32; 2],
    /// `[x, y, w, h]` sub-rectangle covered by this tile inside `frame_size`.
    pub box_rect: [u32; 4],
    /// `0.0` = unlit pigment/albedo (brushes/washes); `1.0` = finished lit picture needing de-lighting.
    pub lit: f32,
    pub blend: BlendMode,
    pub roughness_mode: RoughnessMode,
    pub height_scale_m: f32,
    pub thing: Option<String>,
    /// Full `frame_size` straight sRGB RGBA bytes (`w * h * 4`).
    pub colour_rgba: Vec<u8>,
    /// Strict footprint mask in `[0.0, 1.0]` (`w * h`). `0.0` => pixel is strictly untouched!
    pub cover: Vec<f32>,
    /// Pigment blend opacity in `[0.0, 1.0]` (`w * h`): `colour.a * cover` when RGBA + explicit cover,
    /// allowing clear wetness streaks or bare scratches with `pigment_alpha == 0, cover > 0`.
    pub pigment_alpha: Vec<f32>,
    /// Optional roughness values in `[0.0, 1.0]` (`w * h`).
    pub roughness: Option<Vec<f32>>,
    /// Optional signed height offset in metres `(sample - 0.5) * height_scale_m` (`w * h`).
    pub height_m: Option<Vec<f32>>,
    /// Whether this came from a structured `rendom.paint.tile/1` manifest (vs plain PNG).
    pub is_structured_tile: bool,
}

/// Reads an RGB or RGBA PNG into `(width, height, rgba8, had_alpha)`.
pub fn read_rgba8_png(path: &Path) -> Result<(u32, u32, Vec<u8>, bool), Error> {
    let file = std::fs::File::open(path).map_err(|e| {
        not_found(
            "shot_paint.missing_image",
            format!("cannot open {}: {e}", path.display()),
            "check the path to the PNG file",
        )
    })?;
    let mut decoder = png::Decoder::new_with_limits(
        BufReader::new(file),
        png::Limits {
            bytes: 256 * 1024 * 1024,
        },
    );
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().map_err(|e| {
        refused(
            "shot_paint.bad_image",
            format!("cannot decode PNG {}: {e}", path.display()),
            "supply a valid 8-bit or 16-bit PNG",
        )
    })?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).map_err(|e| {
        refused(
            "shot_paint.bad_image",
            format!("cannot read PNG pixels {}: {e}", path.display()),
            "supply a valid PNG image",
        )
    })?;
    let data = &buf[..info.buffer_size()];
    let (w, h) = (info.width, info.height);
    let (rgba, had_alpha) = match info.color_type {
        png::ColorType::Rgba => (data.to_vec(), true),
        png::ColorType::Rgb => (
            data.chunks_exact(3)
                .flat_map(|p| [p[0], p[1], p[2], 255])
                .collect(),
            false,
        ),
        png::ColorType::GrayscaleAlpha => (
            data.chunks_exact(2)
                .flat_map(|p| [p[0], p[0], p[0], p[1]])
                .collect(),
            true,
        ),
        png::ColorType::Grayscale => (
            data.iter().flat_map(|&g| [g, g, g, 255]).collect(),
            false,
        ),
        _ => {
            return Err(refused(
                "shot_paint.bad_image",
                format!("unsupported PNG colour type in {}", path.display()),
                "supply an RGB, RGBA, or grayscale PNG",
            ));
        }
    };
    Ok((w, h, rgba, had_alpha))
}

/// Reads an 8-bit or 16-bit grayscale (or RGB/RGBA -> R channel) PNG as normalized `[0.0, 1.0]` floats.
/// Preserves full 16-bit precision for height maps!
pub fn read_scalar_png(path: &Path) -> Result<(u32, u32, Vec<f32>), Error> {
    let file = std::fs::File::open(path).map_err(|e| {
        not_found(
            "shot_paint.missing_image",
            format!("cannot open {}: {e}", path.display()),
            "check the path to the channel PNG",
        )
    })?;
    let mut decoder = png::Decoder::new_with_limits(
        BufReader::new(file),
        png::Limits {
            bytes: 256 * 1024 * 1024,
        },
    );
    decoder.set_transformations(png::Transformations::EXPAND);
    let mut reader = decoder.read_info().map_err(|e| {
        refused(
            "shot_paint.bad_image",
            format!("cannot decode PNG {}: {e}", path.display()),
            "supply a valid 8-bit or 16-bit PNG",
        )
    })?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).map_err(|e| {
        refused(
            "shot_paint.bad_image",
            format!("cannot read PNG pixels {}: {e}", path.display()),
            "supply a valid PNG image",
        )
    })?;
    let data = &buf[..info.buffer_size()];
    let (w, h) = (info.width, info.height);
    let channels = info.color_type.samples();
    let count = (w as usize) * (h as usize);
    let mut out = Vec::with_capacity(count);
    match info.bit_depth {
        png::BitDepth::Eight => {
            for px in data.chunks_exact(channels) {
                out.push(f32::from(px[0]) / 255.0);
            }
        }
        png::BitDepth::Sixteen => {
            let stride = channels * 2;
            for px in data.chunks_exact(stride) {
                let v = u16::from_be_bytes([px[0], px[1]]);
                out.push(f32::from(v) / 65535.0);
            }
        }
        other => {
            return Err(refused(
                "shot_paint.bad_image",
                format!("unsupported bit depth {other:?} in {}", path.display()),
                "use 8-bit or 16-bit PNG",
            ));
        }
    }
    Ok((w, h, out))
}

/// Encodes an 8-bit RGBA image to PNG bytes in memory.
pub fn encode_rgba8_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, Error> {
    let mut bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut bytes, width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().map_err(|e| {
            refused("shot_paint.encode_failed", format!("PNG header: {e}"), "check dimensions")
        })?;
        writer.write_image_data(rgba).map_err(|e| {
            refused("shot_paint.encode_failed", format!("PNG data: {e}"), "check buffer size")
        })?;
    }
    Ok(bytes)
}

/// Writes an 8-bit RGBA PNG atomically.
pub fn write_rgba8_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), Error> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| {
            refused(
                "shot_paint.write_failed",
                format!("cannot create {}: {e}", parent.display()),
                "check directory permissions",
            )
        })?;
    }
    let bytes = encode_rgba8_png(width, height, rgba)?;
    crate::write_bytes_atomic(path, &bytes)
}

/// Writes an 8-bit grayscale PNG atomically.
pub fn write_gray8_png(path: &Path, width: u32, height: u32, gray: &[u8]) -> Result<(), Error> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| {
            refused(
                "shot_paint.write_failed",
                format!("cannot create {}: {e}", parent.display()),
                "check directory permissions",
            )
        })?;
    }
    let mut bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut bytes, width, height);
        encoder.set_color(png::ColorType::Grayscale);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().map_err(|e| {
            refused("shot_paint.encode_failed", format!("PNG header: {e}"), "check dimensions")
        })?;
        writer.write_image_data(gray).map_err(|e| {
            refused("shot_paint.encode_failed", format!("PNG data: {e}"), "check buffer size")
        })?;
    }
    crate::write_bytes_atomic(path, &bytes)
}

/// Writes a 16-bit big-endian grayscale PNG atomically.
pub fn write_gray16_png(path: &Path, width: u32, height: u32, gray16: &[u16]) -> Result<(), Error> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| {
            refused(
                "shot_paint.write_failed",
                format!("cannot create {}: {e}", parent.display()),
                "check directory permissions",
            )
        })?;
    }
    let mut raw = Vec::with_capacity(gray16.len() * 2);
    for &v in gray16 {
        raw.extend_from_slice(&v.to_be_bytes());
    }
    let mut bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut bytes, width, height);
        encoder.set_color(png::ColorType::Grayscale);
        encoder.set_depth(png::BitDepth::Sixteen);
        let mut writer = encoder.write_header().map_err(|e| {
            refused("shot_paint.encode_failed", format!("PNG header: {e}"), "check dimensions")
        })?;
        writer.write_image_data(&raw).map_err(|e| {
            refused("shot_paint.encode_failed", format!("PNG data: {e}"), "check buffer size")
        })?;
    }
    crate::write_bytes_atomic(path, &bytes)
}

/// Loads either a structured `rendom.paint.tile/1` (directory or `tile.json`) or a plain PNG.
///
/// When `session_mask` is supplied (length `expected_frame_size[0] * expected_frame_size[1]`, `0..255`),
/// `cover` and `pigment_alpha` are multiplied by `session_mask / 255.0` so pixels outside the session's
/// `--box` / `--thing` mask stay strictly `0.0` (untouched).
pub fn load_paint_input(
    path: &Path,
    expected_frame_size: [u32; 2],
    session_mask: Option<&[u8]>,
) -> Result<PaintTile, Error> {
    let manifest_path = if path.is_dir() {
        Some(path.join("tile.json"))
    } else if path.extension().and_then(|e| e.to_str()) == Some("json") {
        Some(path.to_path_buf())
    } else {
        None
    };

    if let Some(mpath) = manifest_path {
        let text = std::fs::read_to_string(&mpath).map_err(|e| {
            not_found(
                "shot_paint.missing_tile",
                format!("cannot read tile manifest {}: {e}", mpath.display()),
                "supply a valid tile directory with tile.json or a PNG file",
            )
        })?;
        let manifest: TileManifest = serde_json::from_str(&text).map_err(|e| {
            refused(
                "shot_paint.bad_tile",
                format!("invalid tile manifest {}: {e}", mpath.display()),
                "ensure tile.json follows schema rendom.paint.tile/1",
            )
        })?;
        if manifest.schema != TILE_SCHEMA {
            return Err(refused(
                "shot_paint.bad_tile",
                format!("unsupported tile schema \"{}\" (expected {TILE_SCHEMA})", manifest.schema),
                "export the tile with schema rendom.paint.tile/1",
            ));
        }
        let dir = mpath.parent().unwrap_or_else(|| Path::new("."));
        let (tw, th, col_rgba, had_alpha) = read_rgba8_png(&dir.join(&manifest.channels.colour))?;
        if [tw, th] != manifest.size {
            return Err(refused(
                "shot_paint.wrong_size",
                format!(
                    "tile colour image is {tw}x{th}, manifest says {}x{}",
                    manifest.size[0], manifest.size[1]
                ),
                "re-export the tile so all channels match manifest.size",
            ));
        }
        let frame_size = match manifest.space {
            TileSpace::Screen => {
                let fs = manifest.frame_size.unwrap_or(manifest.size);
                if fs != expected_frame_size {
                    return Err(refused(
                        "shot_paint.wrong_size",
                        format!(
                            "tile frame_size is {}x{}, expected {}x{}",
                            fs[0], fs[1], expected_frame_size[0], expected_frame_size[1]
                        ),
                        format!("supply a tile matching {}x{}", expected_frame_size[0], expected_frame_size[1]),
                    ));
                }
                fs
            }
            TileSpace::Uv | TileSpace::Object => manifest.size,
        };
        let box_rect = manifest.box_rect.unwrap_or([0, 0, tw, th]);
        if box_rect[2] != tw
            || box_rect[3] != th
            || box_rect[0] + box_rect[2] > frame_size[0]
            || box_rect[1] + box_rect[3] > frame_size[1]
        {
            return Err(refused(
                "shot_paint.bad_tile",
                format!(
                    "tile box {:?} does not fit {}x{} with size {}x{}",
                    box_rect, frame_size[0], frame_size[1], tw, th
                ),
                "ensure box [x,y,w,h] matches tile size and lies inside frame_size",
            ));
        }

        let explicit_cover = if let Some(cfile) = &manifest.channels.cover {
            let (cw, ch, data) = read_scalar_png(&dir.join(cfile))?;
            if [cw, ch] != manifest.size {
                return Err(refused(
                    "shot_paint.wrong_size",
                    format!("tile cover is {cw}x{ch}, expected {tw}x{th}"),
                    "re-export the tile with matching channel dimensions",
                ));
            }
            Some(data)
        } else {
            None
        };
        let tile_rough = if let Some(rfile) = &manifest.channels.roughness {
            let (rw, rh, data) = read_scalar_png(&dir.join(rfile))?;
            if [rw, rh] != manifest.size {
                return Err(refused(
                    "shot_paint.wrong_size",
                    format!("tile roughness is {rw}x{rh}, expected {tw}x{th}"),
                    "re-export the tile with matching channel dimensions",
                ));
            }
            Some(data)
        } else {
            None
        };
        let tile_height = if let Some(hfile) = &manifest.channels.height {
            let (hw, hh, data) = read_scalar_png(&dir.join(hfile))?;
            if [hw, hh] != manifest.size {
                return Err(refused(
                    "shot_paint.wrong_size",
                    format!("tile height is {hw}x{hh}, expected {tw}x{th}"),
                    "re-export the tile with matching channel dimensions",
                ));
            }
            Some(data)
        } else {
            None
        };

        let fw = frame_size[0] as usize;
        let fh = frame_size[1] as usize;
        let n = fw * fh;
        let mut colour_rgba = vec![0u8; n * 4];
        let mut cover = vec![0.0f32; n];
        let mut pigment_alpha = vec![0.0f32; n];
        let mut roughness = tile_rough.as_ref().map(|_| vec![0.5f32; n]);
        let mut height_m = tile_height.as_ref().map(|_| vec![0.0f32; n]);

        for ty in 0..th as usize {
            for tx in 0..tw as usize {
                let ti = ty * (tw as usize) + tx;
                let fx = box_rect[0] as usize + tx;
                let fy = box_rect[1] as usize + ty;
                let fi = fy * fw + fx;
                let mask_w = session_mask
                    .filter(|_| manifest.space == TileSpace::Screen)
                    .map_or(1.0, |m| f32::from(m[fi]) / 255.0);
                let ca = f32::from(col_rgba[4 * ti + 3]) / 255.0;
                let (c_val, p_val) = match &explicit_cover {
                    Some(cov) => {
                        let c = cov[ti].clamp(0.0, 1.0) * mask_w;
                        let p = if had_alpha { c * ca } else { c };
                        (c, p)
                    }
                    None => {
                        let c = ca * mask_w;
                        (c, c)
                    }
                };
                colour_rgba[4 * fi..4 * fi + 4].copy_from_slice(&col_rgba[4 * ti..4 * ti + 4]);
                cover[fi] = c_val;
                pigment_alpha[fi] = p_val;
                if let (Some(dst), Some(src)) = (&mut roughness, &tile_rough) {
                    dst[fi] = src[ti];
                }
                if let (Some(dst), Some(src)) = (&mut height_m, &tile_height) {
                    dst[fi] = (src[ti] - 0.5) * manifest.height_scale_m;
                }
            }
        }

        return Ok(PaintTile {
            source_path: mpath,
            space: manifest.space,
            frame_size,
            box_rect,
            lit: manifest.lit.clamp(0.0, 1.0),
            blend: manifest.blend,
            roughness_mode: if roughness.is_some() {
                manifest.roughness_mode
            } else {
                RoughnessMode::None
            },
            height_scale_m: manifest.height_scale_m,
            thing: manifest.thing,
            colour_rgba,
            cover,
            pigment_alpha,
            roughness,
            height_m,
            is_structured_tile: true,
        });
    }

    // Plain PNG path (full frame or matching expected_frame_size).
    let (w, h, rgba, _had_alpha) = read_rgba8_png(path)?;
    if [w, h] != expected_frame_size {
        return Err(refused(
            "shot_paint.wrong_size",
            format!(
                "painting {} is {w}x{h}, expected {}x{}",
                path.display(),
                expected_frame_size[0],
                expected_frame_size[1]
            ),
            format!(
                "resize or re-render the painting to {}x{}",
                expected_frame_size[0], expected_frame_size[1]
            ),
        ));
    }
    let n = (w as usize) * (h as usize);
    let mut cover = vec![0.0f32; n];
    for i in 0..n {
        let a = f32::from(rgba[4 * i + 3]) / 255.0;
        let m = session_mask.map_or(1.0, |mask| f32::from(mask[i]) / 255.0);
        cover[i] = a * m;
    }
    let pigment_alpha = cover.clone();
    Ok(PaintTile {
        source_path: path.to_path_buf(),
        space: TileSpace::Screen,
        frame_size: [w, h],
        box_rect: [0, 0, w, h],
        lit: 1.0,
        blend: BlendMode::Over,
        roughness_mode: RoughnessMode::None,
        height_scale_m: default_height_scale_m(),
        thing: None,
        colour_rgba: rgba,
        cover,
        pigment_alpha,
        roughness: None,
        height_m: None,
        is_structured_tile: false,
    })
}

/// Summary of how a painted PNG was separated from the captured shot frame.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PaintDiffStats {
    /// `"alpha"` for transparent overlays / tiles, `"clean.png"` or `"frame.png"` for opaque overpaints.
    pub reference: String,
    /// Pixels whose colour differed from the reference frame (or had alpha > 0).
    pub changed_pixels: usize,
    /// Changed pixels inside the session mask that will be projected.
    pub painted_pixels: usize,
}

#[inline]
fn diff_smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn mean_rgb_diff(a: &[u8], b: &[u8]) -> f64 {
    let n = (a.len() / 4).min(b.len() / 4);
    if n == 0 {
        return f64::INFINITY;
    }
    let mut sum = 0u64;
    for i in 0..n {
        sum += u64::from(a[4 * i].abs_diff(b[4 * i]))
            + u64::from(a[4 * i + 1].abs_diff(b[4 * i + 1]))
            + u64::from(a[4 * i + 2].abs_diff(b[4 * i + 2]));
    }
    sum as f64 / (n as f64 * 3.0)
}

/// Loads a painted PNG (or structured `rendom.paint.tile/1`) for `rendom shot paint put`,
/// isolating ONLY the pixels that differ from the captured frame with soft anti-aliased borders.
///
/// - Structured `rendom.paint.tile/1` tiles keep their explicit `cover` / `pigment_alpha`.
/// - Transparent RGBA overlay PNGs (with `alpha < 250` on background) use their alpha directly.
/// - Opaque PNGs painted over `clean.png` or `frame.png` diff against whichever captured frame
///   is closer globally, smoothly ramping `cover` from `0.0` at `<= 3/255` to `1.0` at `>= 14/255`
///   so untouched pixels stay strictly `0.0` and brush edges feather softly.
pub fn load_paint_diff_input(
    path: &Path,
    expected_frame_size: [u32; 2],
    clean_path: &Path,
    frame_path: Option<&Path>,
    session_mask: Option<&[u8]>,
    is_styled_scene: bool,
) -> Result<(PaintTile, PaintDiffStats), Error> {
    let is_tile = path.is_dir() || path.extension().and_then(|e| e.to_str()) == Some("json");
    if is_tile {
        let mut tile = load_paint_input(path, expected_frame_size, session_mask)?;
        if is_styled_scene {
            tile.lit = 0.0;
        }
        let painted = tile.cover.iter().filter(|&&c| c > 1e-4).count();
        return Ok((
            tile,
            PaintDiffStats {
                reference: "tile".into(),
                changed_pixels: painted,
                painted_pixels: painted,
            },
        ));
    }

    let (w, h, rgba, had_alpha) = read_rgba8_png(path)?;
    if [w, h] != expected_frame_size {
        return Err(refused(
            "shot_paint.wrong_size",
            format!(
                "painting {} is {w}x{h}, expected {}x{}",
                path.display(),
                expected_frame_size[0],
                expected_frame_size[1]
            ),
            format!(
                "resize or re-render the painting to {}x{}",
                expected_frame_size[0], expected_frame_size[1]
            ),
        ));
    }
    let n = (w as usize) * (h as usize);
    let has_transparency = had_alpha && rgba.chunks_exact(4).any(|p| p[3] < 250);
    if has_transparency {
        let mut cover = vec![0.0f32; n];
        let mut changed = 0usize;
        let mut painted = 0usize;
        for i in 0..n {
            let a = f32::from(rgba[4 * i + 3]) / 255.0;
            if a > 1e-4 {
                changed += 1;
            }
            let m = session_mask.map_or(1.0, |mask| f32::from(mask[i]) / 255.0);
            let c = a * m;
            if c > 1e-4 {
                painted += 1;
            }
            cover[i] = c;
        }
        let pigment_alpha = cover.clone();
        return Ok((
            PaintTile {
                source_path: path.to_path_buf(),
                space: TileSpace::Screen,
                frame_size: [w, h],
                box_rect: [0, 0, w, h],
                lit: 0.0,
                blend: BlendMode::Over,
                roughness_mode: RoughnessMode::None,
                height_scale_m: default_height_scale_m(),
                thing: None,
                colour_rgba: rgba,
                cover,
                pigment_alpha,
                roughness: None,
                height_m: None,
                is_structured_tile: false,
            },
            PaintDiffStats {
                reference: "alpha".into(),
                changed_pixels: changed,
                painted_pixels: painted,
            },
        ));
    }

    // Opaque overpainted PNG: compare against captured `clean.png` (or `frame.png` if closer).
    let (cw, ch, clean_rgba, _) = read_rgba8_png(clean_path)?;
    if [cw, ch] != expected_frame_size {
        return Err(refused(
            "shot_paint.wrong_size",
            format!("session clean.png is {cw}x{ch}, expected {}x{}", expected_frame_size[0], expected_frame_size[1]),
            "re-run `rendom shot paint start`",
        ));
    }
    let clean_diff = mean_rgb_diff(&rgba, &clean_rgba);
    let (ref_name, ref_rgba) = if let Some(fp) = frame_path
        && fp.is_file()
        && let Ok((fw, fh, f_rgba, _)) = read_rgba8_png(fp)
        && [fw, fh] == expected_frame_size
    {
        let frame_diff = mean_rgb_diff(&rgba, &f_rgba);
        if frame_diff + 0.05 < clean_diff {
            ("frame.png".to_owned(), f_rgba)
        } else {
            ("clean.png".to_owned(), clean_rgba)
        }
    } else {
        ("clean.png".to_owned(), clean_rgba)
    };

    const DIFF_LO: f32 = 3.0 / 255.0;
    const DIFF_HI: f32 = 14.0 / 255.0;
    let mut cover = vec![0.0f32; n];
    let mut changed = 0usize;
    let mut painted = 0usize;
    for i in 0..n {
        let dr = rgba[4 * i].abs_diff(ref_rgba[4 * i]);
        let dg = rgba[4 * i + 1].abs_diff(ref_rgba[4 * i + 1]);
        let db = rgba[4 * i + 2].abs_diff(ref_rgba[4 * i + 2]);
        let d = f32::from(dr.max(dg).max(db)) / 255.0;
        let diff_cov = diff_smoothstep(DIFF_LO, DIFF_HI, d);
        if diff_cov > 1e-4 {
            changed += 1;
        }
        let m = session_mask.map_or(1.0, |mask| f32::from(mask[i]) / 255.0);
        let c = diff_cov * m;
        if c > 1e-4 {
            painted += 1;
        }
        cover[i] = c;
    }
    let pigment_alpha = cover.clone();
    Ok((
        PaintTile {
            source_path: path.to_path_buf(),
            space: TileSpace::Screen,
            frame_size: [w, h],
            box_rect: [0, 0, w, h],
            lit: if is_styled_scene { 0.0 } else { 1.0 },
            blend: BlendMode::Over,
            roughness_mode: RoughnessMode::None,
            height_scale_m: default_height_scale_m(),
            thing: None,
            colour_rgba: rgba,
            cover,
            pigment_alpha,
            roughness: None,
            height_m: None,
            is_structured_tile: false,
        },
        PaintDiffStats {
            reference: ref_name,
            changed_pixels: changed,
            painted_pixels: painted,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_rgba_plus_cover_supports_clear_wetness_streak() {
        let dir = tempfile::tempdir().unwrap();
        // 4x4 colour RGBA with alpha=0 (clear water!), cover=255 at pixel (1,1), roughness=0.15, height=49151 (~0.75)
        let mut rgba = vec![0u8; 4 * 4 * 4];
        rgba[4 * (1 * 4 + 1) + 0] = 200;
        rgba[4 * (1 * 4 + 1) + 3] = 0; // clear pigment!
        write_rgba8_png(&dir.path().join("colour.png"), 4, 4, &rgba).unwrap();
        let mut cov = vec![0u8; 16];
        cov[1 * 4 + 1] = 255;
        write_gray8_png(&dir.path().join("cover.png"), 4, 4, &cov).unwrap();
        let mut rough = vec![128u8; 16];
        rough[1 * 4 + 1] = 38;
        write_gray8_png(&dir.path().join("roughness.png"), 4, 4, &rough).unwrap();
        let mut h16 = vec![32768u16; 16];
        h16[1 * 4 + 1] = 49151;
        write_gray16_png(&dir.path().join("height.png"), 4, 4, &h16).unwrap();

        let manifest = TileManifest {
            schema: TILE_SCHEMA.into(),
            size: [4, 4],
            space: TileSpace::Screen,
            frame_size: Some([8, 8]),
            box_rect: Some([2, 2, 4, 4]),
            lit: 0.0,
            blend: BlendMode::Multiply,
            channels: TileChannels {
                colour: "colour.png".into(),
                cover: Some("cover.png".into()),
                roughness: Some("roughness.png".into()),
                height: Some("height.png".into()),
            },
            roughness_mode: RoughnessMode::Replace,
            height_scale_m: 0.01,
            thing: None,
            session: None,
            meta: Some(serde_json::json!({"by": "anna"})),
        };
        std::fs::write(
            dir.path().join("tile.json"),
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .unwrap();

        let tile = load_paint_input(dir.path(), [8, 8], None).unwrap();
        assert_eq!(tile.blend, BlendMode::Multiply);
        // Pixel (2+1, 2+1) = (3, 3) -> index 3*8 + 3 = 27
        let idx = 3 * 8 + 3;
        assert!((tile.cover[idx] - 1.0).abs() < 1e-5);
        assert!(tile.pigment_alpha[idx].abs() < 1e-5, "clear streak has zero pigment alpha");
        assert!((tile.roughness.as_ref().unwrap()[idx] - 38.0 / 255.0).abs() < 1e-4);
        assert!((tile.height_m.as_ref().unwrap()[idx] - 0.0025).abs() < 1e-4);
        // Outside box must be strictly 0.0
        assert_eq!(tile.cover[0], 0.0);
    }
}
