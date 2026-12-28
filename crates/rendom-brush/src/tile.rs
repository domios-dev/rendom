//! `rendom.paint.tile/1` — the shared paint-tile contract between brushes/washes and shot-paint (`skin` / `layer`).
//!
//! Conventions:
//! - `cover` is the strict footprint mask (`cover == 0` or outside `box` -> untouched, bit-identical).
//! - When `colour` is RGBA and `cover` is also present, `pigment_alpha = colour.a * cover` drives colour
//!   blend while `cover` drives `roughness` and `height` (allowing clear wetness or bare height scratches).
//! - `blend`: `"over"` (default) or `"multiply"` (`lerp(base, base * paint, pigment_alpha)`).
//! - `height`: 16-bit grayscale PNG (`0.5` neutral, `height_m = (sample - 0.5) * height_scale_m`).
//! - `roughness`: 8-bit grayscale PNG (`0..255` -> `0.0..1.0`).
//! - `lit`: `0.0` for unlit pigment/albedo from brushes and washes.

use rendom_core::{Error, Failure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::Path;

pub const TILE_SCHEMA: &str = "rendom.paint.tile/1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum TileSpace {
    #[default]
    Screen,
    Uv,
    Object,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum TileBlend {
    #[default]
    Over,
    Multiply,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum RoughnessMode {
    #[default]
    Replace,
    Delta,
    None,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileChannels {
    pub colour: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cover: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub roughness: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TileManifest {
    pub schema: String,
    pub size: [u32; 2],
    pub space: TileSpace,
    pub frame_size: [u32; 2],
    #[serde(rename = "box")]
    pub region: [u32; 4],
    pub lit: f32,
    #[serde(default)]
    pub blend: TileBlend,
    pub channels: TileChannels,
    #[serde(default)]
    pub roughness_mode: RoughnessMode,
    pub height_scale_m: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thing: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub meta: Option<Value>,
}

/// Writes an 8-bit RGBA PNG atomically to `path`.
pub fn write_rgba_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), Error> {
    if rgba.len() != (width as usize) * (height as usize) * 4 {
        return Err(Error::new(
            Failure::Engine,
            "brush.image_size",
            "RGBA pixel buffer length does not match dimensions",
            "check canvas width and height",
        ));
    }
    let mut bytes = Vec::new();
    let mut enc = png::Encoder::new(&mut bytes, width, height);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let fail = |e: png::EncodingError| {
        Error::new(
            Failure::Engine,
            "brush.png_encode",
            format!("PNG encode failed: {e}"),
            "check image dimensions and disk space",
        )
    };
    let mut writer = enc.write_header().map_err(fail)?;
    writer.write_image_data(rgba).map_err(fail)?;
    writer.finish().map_err(fail)?;
    crate::save_bytes(path, &bytes)
}

/// Writes an 8-bit grayscale PNG atomically to `path`.
pub fn write_gray8_png(path: &Path, width: u32, height: u32, data: &[u8]) -> Result<(), Error> {
    if data.len() != (width as usize) * (height as usize) {
        return Err(Error::new(
            Failure::Engine,
            "brush.image_size",
            "grayscale pixel buffer length does not match dimensions",
            "check canvas width and height",
        ));
    }
    let mut bytes = Vec::new();
    let mut enc = png::Encoder::new(&mut bytes, width, height);
    enc.set_color(png::ColorType::Grayscale);
    enc.set_depth(png::BitDepth::Eight);
    let fail = |e: png::EncodingError| {
        Error::new(
            Failure::Engine,
            "brush.png_encode",
            format!("PNG encode failed: {e}"),
            "check image dimensions and disk space",
        )
    };
    let mut writer = enc.write_header().map_err(fail)?;
    writer.write_image_data(data).map_err(fail)?;
    writer.finish().map_err(fail)?;
    crate::save_bytes(path, &bytes)
}

/// Writes a 16-bit big-endian grayscale PNG atomically to `path`.
pub fn write_gray16_png(path: &Path, width: u32, height: u32, data: &[u16]) -> Result<(), Error> {
    if data.len() != (width as usize) * (height as usize) {
        return Err(Error::new(
            Failure::Engine,
            "brush.image_size",
            "16-bit grayscale buffer length does not match dimensions",
            "check canvas width and height",
        ));
    }
    let mut raw = Vec::with_capacity(data.len() * 2);
    for &v in data {
        raw.extend_from_slice(&v.to_be_bytes());
    }
    let mut bytes = Vec::new();
    let mut enc = png::Encoder::new(&mut bytes, width, height);
    enc.set_color(png::ColorType::Grayscale);
    enc.set_depth(png::BitDepth::Sixteen);
    let fail = |e: png::EncodingError| {
        Error::new(
            Failure::Engine,
            "brush.png_encode",
            format!("16-bit PNG encode failed: {e}"),
            "check image dimensions and disk space",
        )
    };
    let mut writer = enc.write_header().map_err(fail)?;
    writer.write_image_data(&raw).map_err(fail)?;
    writer.finish().map_err(fail)?;
    crate::save_bytes(path, &bytes)
}

/// Decodes any RGB/RGBA/Grayscale PNG into straight 8-bit RGBA `(width, height, pixels)`.
pub fn read_rgba_png(path: &Path) -> Result<(u32, u32, Vec<u8>), Error> {
    let fail = |why: String| {
        Error::new(
            Failure::Usage,
            "brush.png_read",
            format!("{}: {why}", path.display()),
            "supply a readable PNG image",
        )
    };
    let file = std::fs::File::open(path).map_err(|e| fail(e.to_string()))?;
    let mut dec = png::Decoder::new_with_limits(
        std::io::BufReader::new(file),
        png::Limits {
            bytes: 256 * 1024 * 1024,
        },
    );
    dec.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = dec.read_info().map_err(|e| fail(e.to_string()))?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).map_err(|e| fail(e.to_string()))?;
    let data = &buf[..info.buffer_size()];
    let rgba = match info.color_type {
        png::ColorType::Rgba => data.to_vec(),
        png::ColorType::Rgb => data
            .chunks_exact(3)
            .flat_map(|p| [p[0], p[1], p[2], 255])
            .collect(),
        png::ColorType::GrayscaleAlpha => data
            .chunks_exact(2)
            .flat_map(|p| [p[0], p[0], p[0], p[1]])
            .collect(),
        png::ColorType::Grayscale => data.iter().flat_map(|&v| [v, v, v, 255]).collect(),
        _ => return Err(fail("unsupported PNG colour type".into())),
    };
    Ok((info.width, info.height, rgba))
}
