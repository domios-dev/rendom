//! Layered linear-colour paint canvas with roughness, physical height relief, masks, and `rendom.paint.tile/1` export.

use crate::colour::{linear3_to_srgb, linear_to_srgb, srgb3_to_linear};
use crate::paper::{PaperField, PaperKind};
use crate::tile::{
    RoughnessMode, TILE_SCHEMA, TileBlend, TileChannels, TileManifest, TileSpace, write_gray8_png,
    write_gray16_png, write_rgba_png,
};
use rayon::prelude::*;
use rendom_core::{Error, Failure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::Path;

/// Layer compositing modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum BlendMode {
    #[default]
    Over,
    Multiply,
    Screen,
    Overlay,
    Darken,
    Lighten,
    /// Optical glaze: multiplies underlying light softly while retaining translucent scatter.
    Glaze,
}

impl BlendMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "over" | "normal" => Some(Self::Over),
            "multiply" | "mul" => Some(Self::Multiply),
            "screen" => Some(Self::Screen),
            "overlay" => Some(Self::Overlay),
            "darken" => Some(Self::Darken),
            "lighten" => Some(Self::Lighten),
            "glaze" | "wash" => Some(Self::Glaze),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Over => "over",
            Self::Multiply => "multiply",
            Self::Screen => "screen",
            Self::Overlay => "overlay",
            Self::Darken => "darken",
            Self::Lighten => "lighten",
            Self::Glaze => "glaze",
        }
    }
}

/// One paint layer storing straight linear RGB, pigment alpha, total footprint cover, dried roughness, and physical height (metres).
#[derive(Debug, Clone)]
pub struct PaintLayer {
    pub name: String,
    pub visible: bool,
    pub opacity: f32,
    pub blend: BlendMode,
    pub width: u32,
    pub height_px: u32,
    /// Straight (non-premultiplied) linear Rec.709 RGB.
    pub colour: Vec<[f32; 3]>,
    /// Pigment opacity in `[0, 1]`.
    pub alpha: Vec<f32>,
    /// Total paint/wetness/scratch footprint in `[0, 1]` (`cover >= alpha`).
    pub cover: Vec<f32>,
    /// Dried surface roughness in `[0, 1]`.
    pub roughness: Vec<f32>,
    /// Physical paint thickness / scratch depth in metres (`0.0` = neutral, `> 0` raised, `< 0` recessed).
    pub relief: Vec<f32>,
    /// Optional per-pixel layer mask in `[0, 1]`.
    pub mask: Option<Vec<f32>>,
}

impl PaintLayer {
    pub fn new(name: impl Into<String>, width: u32, height_px: u32, default_roughness: f32) -> Self {
        let len = (width as usize) * (height_px as usize);
        Self {
            name: name.into(),
            visible: true,
            opacity: 1.0,
            blend: BlendMode::Over,
            width,
            height_px,
            colour: vec![[0.0; 3]; len],
            alpha: vec![0.0; len],
            cover: vec![0.0; len],
            roughness: vec![default_roughness; len],
            relief: vec![0.0; len],
            mask: None,
        }
    }

    #[inline]
    pub fn idx(&self, x: u32, y: u32) -> usize {
        (y as usize) * (self.width as usize) + (x as usize)
    }

    /// Deposits pigment, footprint cover, dried roughness, and relief height at pixel `(x, y)`.
    ///
    /// Uses straight-alpha Porter-Duff `over` for colour, preserves `cover >= alpha`, and blends
    /// roughness and relief smoothly.
    #[inline]
    pub fn deposit(
        &mut self,
        x: u32,
        y: u32,
        src_rgb: [f32; 3],
        src_alpha: f32,
        src_cover: f32,
        src_roughness: f32,
        delta_relief_m: f32,
    ) {
        if x >= self.width || y >= self.height_px {
            return;
        }
        let i = self.idx(x, y);
        let mask = self.mask.as_ref().map_or(1.0, |m| m[i]);
        let sa = (src_alpha * mask).clamp(0.0, 1.0);
        let sc = (src_cover.max(src_alpha) * mask).clamp(0.0, 1.0);
        if sc <= 1e-6 && delta_relief_m.abs() <= 1e-9 {
            return;
        }

        // Straight-alpha over blend for colour.
        if sa > 1e-6 {
            let da = self.alpha[i];
            let out_a = sa + da * (1.0 - sa);
            if out_a > 1e-6 {
                let w_src = sa / out_a;
                let w_dst = (da * (1.0 - sa)) / out_a;
                let dst = self.colour[i];
                self.colour[i] = [
                    (src_rgb[0] * w_src + dst[0] * w_dst).clamp(0.0, 1.0),
                    (src_rgb[1] * w_src + dst[1] * w_dst).clamp(0.0, 1.0),
                    (src_rgb[2] * w_src + dst[2] * w_dst).clamp(0.0, 1.0),
                ];
                self.alpha[i] = out_a.clamp(0.0, 1.0);
            }
        }

        // Footprint cover & roughness blend.
        let dc = self.cover[i];
        let out_c = (sc + dc * (1.0 - sc)).clamp(0.0, 1.0);
        if out_c > 1e-6 {
            let rw = (sc / out_c).clamp(0.0, 1.0);
            self.roughness[i] = (self.roughness[i] * (1.0 - rw) + src_roughness * rw).clamp(0.04, 1.0);
        }
        self.cover[i] = out_c.max(self.alpha[i]);

        // Relief accumulation (bounded to realistic paint/scratch range +/- 8 mm).
        self.relief[i] = (self.relief[i] + delta_relief_m * mask).clamp(-0.008, 0.008);
    }

    /// Deposits directly in glaze/multiply mode onto existing pigment in this layer (for translucent layering).
    #[inline]
    pub fn deposit_glaze(
        &mut self,
        x: u32,
        y: u32,
        glaze_rgb: [f32; 3],
        strength: f32,
        src_roughness: f32,
    ) {
        if x >= self.width || y >= self.height_px {
            return;
        }
        let i = self.idx(x, y);
        let mask = self.mask.as_ref().map_or(1.0, |m| m[i]);
        let s = (strength * mask).clamp(0.0, 1.0);
        if s <= 1e-6 {
            return;
        }
        let da = self.alpha[i];
        if da <= 1e-4 {
            self.colour[i] = glaze_rgb;
            self.alpha[i] = s;
        } else {
            // Subtractive glaze mixing when wet/translucent pigment overlaps on the same layer.
            let mixed = [
                self.colour[i][0] * (1.0 - s) + (self.colour[i][0] * glaze_rgb[0]) * s,
                self.colour[i][1] * (1.0 - s) + (self.colour[i][1] * glaze_rgb[1]) * s,
                self.colour[i][2] * (1.0 - s) + (self.colour[i][2] * glaze_rgb[2]) * s,
            ];
            let out_a = (s + da * (1.0 - s)).clamp(0.0, 1.0);
            let t = (da / out_a).clamp(0.0, 1.0);
            self.colour[i] = [
                (mixed[0] * t + glaze_rgb[0] * (1.0 - t)).clamp(0.0, 1.0),
                (mixed[1] * t + glaze_rgb[1] * (1.0 - t)).clamp(0.0, 1.0),
                (mixed[2] * t + glaze_rgb[2] * (1.0 - t)).clamp(0.0, 1.0),
            ];
            self.alpha[i] = out_a;
        }
        let dc = self.cover[i];
        let out_c = (s + dc * (1.0 - s)).clamp(0.0, 1.0);
        if out_c > 1e-6 {
            let rw = (s / out_c).clamp(0.0, 1.0);
            self.roughness[i] = (self.roughness[i] * (1.0 - rw) + src_roughness * rw).clamp(0.04, 1.0);
        }
        self.cover[i] = out_c.max(self.alpha[i]);
    }

    /// Softly erases alpha, cover, and relief at `(x, y)`.
    #[inline]
    pub fn erase(&mut self, x: u32, y: u32, strength: f32) {
        if x >= self.width || y >= self.height_px {
            return;
        }
        let i = self.idx(x, y);
        let mask = self.mask.as_ref().map_or(1.0, |m| m[i]);
        let keep = (1.0 - (strength * mask).clamp(0.0, 1.0)).clamp(0.0, 1.0);
        self.alpha[i] *= keep;
        self.cover[i] *= keep;
        self.relief[i] *= keep;
        if self.cover[i] < 1e-5 {
            self.alpha[i] = 0.0;
            self.cover[i] = 0.0;
            self.relief[i] = 0.0;
        }
    }
}

/// Flattened result of compositing all visible layers.
#[derive(Debug, Clone)]
pub struct Composite {
    pub width: u32,
    pub height: u32,
    /// Linear RGB composited over the canvas background (for display/sheets).
    pub display_rgb: Vec<[f32; 3]>,
    /// Straight linear RGB of the painted layers alone (for `rendom.paint.tile/1` / atlas overlay).
    pub paint_rgb: Vec<[f32; 3]>,
    /// Combined pigment alpha in `[0, 1]`.
    pub paint_alpha: Vec<f32>,
    /// Combined strict footprint cover in `[0, 1]` (`0.0` where untouched).
    pub cover: Vec<f32>,
    /// Combined dried surface roughness in `[0, 1]`.
    pub roughness: Vec<f32>,
    /// Combined relief height in metres (`0.0` neutral).
    pub relief: Vec<f32>,
}

/// Multi-layer deterministic paint canvas with substrate paper/canvas tooth.
#[derive(Debug, Clone)]
pub struct PaintCanvas {
    pub width: u32,
    pub height: u32,
    pub paper: PaperField,
    /// Background linear RGB (e.g. warm white cotton paper or dark charcoal ground).
    pub background: [f32; 3],
    /// Optional per-pixel base colour (e.g. existing model atlas) when painting onto an object.
    pub base_image: Option<Vec<[f32; 3]>>,
    pub base_roughness: Option<Vec<f32>>,
    pub show_paper_tooth: bool,
    pub layers: Vec<PaintLayer>,
}

impl PaintCanvas {
    pub fn new(width: u32, height: u32, paper_kind: PaperKind, seed: u64, background_srgb: [u8; 3]) -> Self {
        let paper = PaperField::generate(width, height, paper_kind, seed);
        let default_rough = paper_kind.base_roughness();
        Self {
            width,
            height,
            paper,
            background: srgb3_to_linear(background_srgb),
            base_image: None,
            base_roughness: None,
            show_paper_tooth: true,
            layers: vec![PaintLayer::new("base", width, height, default_rough)],
        }
    }

    /// Creates a canvas backed by an existing linear RGB image (e.g. a model UV atlas).
    pub fn from_base(
        width: u32,
        height: u32,
        base_rgb: Vec<[f32; 3]>,
        base_roughness: Option<Vec<f32>>,
        paper_kind: PaperKind,
        seed: u64,
    ) -> Self {
        let paper = PaperField::generate(width, height, paper_kind, seed);
        let default_rough = paper_kind.base_roughness();
        Self {
            width,
            height,
            paper,
            background: [0.5, 0.5, 0.5],
            base_image: Some(base_rgb),
            base_roughness,
            show_paper_tooth: false,
            layers: vec![PaintLayer::new("paint", width, height, default_rough)],
        }
    }

    /// Ensures a named layer exists and returns its index.
    pub fn ensure_layer(&mut self, name: &str) -> usize {
        if let Some(i) = self.layers.iter().position(|l| l.name == name) {
            return i;
        }
        let default_rough = self.paper.kind.base_roughness();
        self.layers
            .push(PaintLayer::new(name, self.width, self.height, default_rough));
        self.layers.len() - 1
    }

    pub fn layer_mut(&mut self, name: &str) -> &mut PaintLayer {
        let idx = self.ensure_layer(name);
        &mut self.layers[idx]
    }

    /// Samples the flattened linear RGB at pixel `(x, y)` (used by `--colour pick:x,y` and wet colour pickup).
    pub fn sample_display_pixel(&self, x: u32, y: u32) -> [f32; 3] {
        let cx = x.min(self.width - 1);
        let cy = y.min(self.height - 1);
        let i = (cy as usize) * (self.width as usize) + (cx as usize);
        let mut rgb = self
            .base_image
            .as_ref()
            .map_or(self.background, |img| img[i]);
        if self.show_paper_tooth {
            let shade = self.paper.visual_shade(cx, cy);
            rgb = [
                (rgb[0] * shade).clamp(0.0, 1.0),
                (rgb[1] * shade).clamp(0.0, 1.0),
                (rgb[2] * shade).clamp(0.0, 1.0),
            ];
        }
        for layer in &self.layers {
            if !layer.visible || layer.opacity <= 0.0 {
                continue;
            }
            let a = (layer.alpha[i] * layer.opacity).clamp(0.0, 1.0);
            if a <= 1e-6 {
                continue;
            }
            rgb = blend_rgb(rgb, layer.colour[i], a, layer.blend);
        }
        rgb
    }

    /// Composites all visible layers into display RGB, straight paint RGB, alpha, cover, roughness, and relief height.
    pub fn composite(&self) -> Composite {
        let w = self.width as usize;
        let len = w * (self.height as usize);
        let mut display_rgb = vec![[0.0; 3]; len];
        let mut paint_rgb = vec![[0.0; 3]; len];
        let mut paint_alpha = vec![0.0; len];
        let mut cover = vec![0.0; len];
        let mut roughness = vec![self.paper.kind.base_roughness(); len];
        let mut relief = vec![0.0; len];

        display_rgb
            .par_chunks_mut(w)
            .zip(paint_rgb.par_chunks_mut(w))
            .zip(paint_alpha.par_chunks_mut(w))
            .zip(cover.par_chunks_mut(w))
            .zip(roughness.par_chunks_mut(w))
            .zip(relief.par_chunks_mut(w))
            .enumerate()
            .for_each(|(y, (((((d_row, p_row), a_row), c_row), r_row), h_row))| {
                for x in 0..w {
                    let i = y * w + x;
                    let mut bg = self
                        .base_image
                        .as_ref()
                        .map_or(self.background, |img| img[i]);
                    if self.show_paper_tooth {
                        let shade = self.paper.visual_shade(x as u32, y as u32);
                        bg = [
                            (bg[0] * shade).clamp(0.0, 1.0),
                            (bg[1] * shade).clamp(0.0, 1.0),
                            (bg[2] * shade).clamp(0.0, 1.0),
                        ];
                    }
                    let mut disp = bg;
                    let mut prgb = [0.0; 3];
                    let mut pa = 0.0f32;
                    let mut pc = 0.0f32;
                    let mut pr = self
                        .base_roughness
                        .as_ref()
                        .map_or(self.paper.kind.base_roughness(), |br| br[i]);
                    let mut ph = 0.0f32;

                    for layer in &self.layers {
                        if !layer.visible || layer.opacity <= 0.0 {
                            continue;
                        }
                        let la = (layer.alpha[i] * layer.opacity).clamp(0.0, 1.0);
                        let lc = (layer.cover[i] * layer.opacity).clamp(0.0, 1.0);
                        if lc <= 1e-6 && layer.relief[i].abs() <= 1e-9 {
                            continue;
                        }
                        if la > 1e-6 {
                            disp = blend_rgb(disp, layer.colour[i], la, layer.blend);
                            // Track straight paint over transparent for tile export.
                            let out_a = la + pa * (1.0 - la);
                            if out_a > 1e-6 {
                                let src = if pa > 1e-4 {
                                    blend_rgb(prgb, layer.colour[i], 1.0, layer.blend)
                                } else {
                                    layer.colour[i]
                                };
                                let ws = la / out_a;
                                let wd = (pa * (1.0 - la)) / out_a;
                                prgb = [
                                    (src[0] * ws + prgb[0] * wd).clamp(0.0, 1.0),
                                    (src[1] * ws + prgb[1] * wd).clamp(0.0, 1.0),
                                    (src[2] * ws + prgb[2] * wd).clamp(0.0, 1.0),
                                ];
                                pa = out_a.clamp(0.0, 1.0);
                            }
                        }
                        let out_c = (lc + pc * (1.0 - lc)).clamp(0.0, 1.0);
                        if out_c > 1e-6 {
                            let rw = (lc / out_c).clamp(0.0, 1.0);
                            pr = (pr * (1.0 - rw) + layer.roughness[i] * rw).clamp(0.04, 1.0);
                        }
                        pc = out_c.max(pa);
                        ph = (ph + layer.relief[i] * layer.opacity).clamp(-0.008, 0.008);
                    }

                    d_row[x] = disp;
                    p_row[x] = prgb;
                    a_row[x] = pa;
                    c_row[x] = pc;
                    r_row[x] = pr;
                    h_row[x] = ph;
                }
            });

        Composite {
            width: self.width,
            height: self.height,
            display_rgb,
            paint_rgb,
            paint_alpha,
            cover,
            roughness,
            relief,
        }
    }

    /// Renders the composited canvas to an 8-bit sRGB RGBA buffer.
    ///
    /// When `raking_light > 0`, applies subtle directional raking light from upper-left using the
    /// physical `relief` height map and `roughness` so thick oil impasto and gouache bristle ridges
    /// visibly catch the light on 2D specimen sheets.
    pub fn to_srgb_rgba(&self, raking_light: f32) -> Vec<u8> {
        let comp = self.composite();
        comp.to_srgb_rgba(raking_light)
    }

    /// Writes the composited display image as an 8-bit sRGB PNG.
    pub fn save_png(&self, path: &Path, raking_light: f32) -> Result<(), Error> {
        let rgba = self.to_srgb_rgba(raking_light);
        write_rgba_png(path, self.width, self.height, &rgba)
    }

    /// Exports a `rendom.paint.tile/1` folder (`tile.json` + `colour.png`, `cover.png`, `roughness.png`, `height.png`).
    pub fn export_tile(
        &self,
        out_dir: &Path,
        space: TileSpace,
        frame_size: [u32; 2],
        region: [u32; 4],
        blend: TileBlend,
        thing: Option<String>,
        session: Option<String>,
        meta: Option<Value>,
    ) -> Result<TileManifest, Error> {
        std::fs::create_dir_all(out_dir).map_err(|e| {
            Error::new(
                Failure::Engine,
                "brush.tile_dir",
                format!("could not create tile directory {}: {e}", out_dir.display()),
                "check write permissions for the output folder",
            )
        })?;
        let comp = self.composite();
        let max_h = comp
            .relief
            .iter()
            .fold(0.0f32, |m, &h| m.max(h.abs()))
            .max(0.002);
        let height_scale_m = max_h * 2.0;

        let len = (self.width as usize) * (self.height as usize);
        let mut colour_rgba = vec![0u8; len * 4];
        let mut cover_u8 = vec![0u8; len];
        let mut rough_u8 = vec![0u8; len];
        let mut height_u16 = vec![32768u16; len];

        for i in 0..len {
            let c = comp.cover[i].clamp(0.0, 1.0);
            let a = comp.paint_alpha[i].clamp(0.0, 1.0);
            let srgb = linear3_to_srgb(comp.paint_rgb[i]);
            // Store pigment alpha relative to cover so `colour.a * cover == paint_alpha`.
            let rel_a = if c > 1e-5 { (a / c).clamp(0.0, 1.0) } else { 0.0 };
            colour_rgba[i * 4] = srgb[0];
            colour_rgba[i * 4 + 1] = srgb[1];
            colour_rgba[i * 4 + 2] = srgb[2];
            colour_rgba[i * 4 + 3] = (rel_a * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            cover_u8[i] = (c * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            rough_u8[i] = (comp.roughness[i] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            let norm_h = (comp.relief[i] / height_scale_m + 0.5).clamp(0.0, 1.0);
            height_u16[i] = (norm_h * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
        }

        write_rgba_png(&out_dir.join("colour.png"), self.width, self.height, &colour_rgba)?;
        write_gray8_png(&out_dir.join("cover.png"), self.width, self.height, &cover_u8)?;
        write_gray8_png(&out_dir.join("roughness.png"), self.width, self.height, &rough_u8)?;
        write_gray16_png(&out_dir.join("height.png"), self.width, self.height, &height_u16)?;

        let manifest = TileManifest {
            schema: TILE_SCHEMA.into(),
            size: [self.width, self.height],
            space,
            frame_size,
            region,
            lit: 0.0,
            blend,
            channels: TileChannels {
                colour: "colour.png".into(),
                cover: Some("cover.png".into()),
                roughness: Some("roughness.png".into()),
                height: Some("height.png".into()),
            },
            roughness_mode: RoughnessMode::Replace,
            height_scale_m,
            thing,
            session,
            meta,
        };
        let json = serde_json::to_vec_pretty(&manifest).map_err(|e| {
            Error::new(
                Failure::Engine,
                "brush.tile_json",
                format!("failed to serialize tile.json: {e}"),
                "check tile metadata",
            )
        })?;
        crate::save_bytes(&out_dir.join("tile.json"), &json)?;
        Ok(manifest)
    }
}

impl Composite {
    /// Converts composited channels into 8-bit sRGB RGBA with optional raking-light relief shading.
    pub fn to_srgb_rgba(&self, raking_light: f32) -> Vec<u8> {
        let w = self.width as usize;
        let h = self.height as usize;
        let mut rgba = vec![255u8; w * h * 4];
        // Normalize height gradient to pixel spacing (assume ~0.25m sheet width so 1mm oil ridge catches raking light crisply).
        let px_m = (0.28 / w.max(64) as f32).max(1e-5);
        // Raking directional light from upper-left.
        let light = [-0.58f32, -0.58, 0.57];
        let half_v = [-0.34f32, -0.34, 0.87];

        rgba.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(h - 1);
            for x in 0..w {
                let i = y * w + x;
                let mut rgb = self.display_rgb[i];
                if raking_light > 0.0 && self.cover[i] > 0.02 {
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(w - 1);
                    let dzdx = (self.relief[y * w + xp] - self.relief[y * w + xm]) / (2.0 * px_m);
                    let dzdy = (self.relief[yp * w + x] - self.relief[ym * w + x]) / (2.0 * px_m);
                    if dzdx.abs() > 1e-4 || dzdy.abs() > 1e-4 {
                        let cov = self.cover[i].clamp(0.0, 1.0);
                        let nx = -dzdx * raking_light;
                        let ny = -dzdy * raking_light;
                        let nz = 1.0f32;
                        let inv = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();
                        let n = [nx * inv, ny * inv, nz * inv];
                        let ndl = (n[0] * light[0] + n[1] * light[1] + n[2] * light[2]).clamp(0.0, 1.0);
                        let flat_ndl = light[2];
                        // Strictly 1.0 when flat (zero white halo on paper edges!), catching light on slopes.
                        let diffuse_gain = (1.0 + 0.58 * cov * ((ndl - flat_ndl) / flat_ndl)).clamp(0.58, 1.36);
                        // Satin specular sheen on low-roughness paint (oil / wet ink / varnish).
                        let ndh = (n[0] * half_v[0] + n[1] * half_v[1] + n[2] * half_v[2]).clamp(0.0, 1.0);
                        let r = self.roughness[i].clamp(0.12, 1.0);
                        let shininess = (2.0 / (r * r) - 2.0).clamp(2.0, 96.0);
                        let spec = ndh.powf(shininess) * (1.0 - r).powi(2) * 0.24 * raking_light * cov;
                        rgb = [
                            (rgb[0] * diffuse_gain + spec).clamp(0.0, 1.0),
                            (rgb[1] * diffuse_gain + spec).clamp(0.0, 1.0),
                            (rgb[2] * diffuse_gain + spec).clamp(0.0, 1.0),
                        ];
                    }
                }
                row[x * 4] = linear_to_srgb(rgb[0]);
                row[x * 4 + 1] = linear_to_srgb(rgb[1]);
                row[x * 4 + 2] = linear_to_srgb(rgb[2]);
                row[x * 4 + 3] = 255;
            }
        });
        rgba
    }

    /// Computes a tangent-space normal map RGBA8 (`[128, 128, 255]` = flat) from physical `relief` height.
    pub fn relief_normal_map_rgba(&self, uv_span_m: f32) -> Vec<u8> {
        let w = self.width as usize;
        let h = self.height as usize;
        let px_m = (uv_span_m / w.max(64) as f32).max(1e-5);
        let mut out = vec![0u8; w * h * 4];
        for y in 0..h {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(h - 1);
            for x in 0..w {
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(w - 1);
                let dzdx = (self.relief[y * w + xp] - self.relief[y * w + xm]) / (2.0 * px_m);
                let dzdy = (self.relief[yp * w + x] - self.relief[ym * w + x]) / (2.0 * px_m);
                let nx = -dzdx;
                let ny = -dzdy;
                let nz = 1.0f32;
                let inv = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();
                let o = (y * w + x) * 4;
                out[o] = ((nx * inv * 0.5 + 0.5) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                out[o + 1] = ((ny * inv * 0.5 + 0.5) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                out[o + 2] = ((nz * inv * 0.5 + 0.5) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                out[o + 3] = 255;
            }
        }
        out
    }
}

/// Blends linear `src` over linear `dst` using `mode` and opacity `alpha`.
#[inline]
pub fn blend_rgb(dst: [f32; 3], src: [f32; 3], alpha: f32, mode: BlendMode) -> [f32; 3] {
    let a = alpha.clamp(0.0, 1.0);
    let mut out = [0.0; 3];
    for i in 0..3 {
        let d = dst[i];
        let s = src[i];
        let blended = match mode {
            BlendMode::Over => s,
            BlendMode::Multiply => d * s,
            BlendMode::Screen => 1.0 - (1.0 - d) * (1.0 - s),
            BlendMode::Overlay => {
                if d < 0.5 {
                    2.0 * d * s
                } else {
                    1.0 - 2.0 * (1.0 - d) * (1.0 - s)
                }
            }
            BlendMode::Darken => d.min(s),
            BlendMode::Lighten => d.max(s),
            BlendMode::Glaze => {
                // Optical glaze transmits light subtractively through translucent pigment while
                // keeping a whisper of surface body scatter over very dark grounds.
                let transmitted = d * s;
                let scatter = s * 0.035 * (1.0 - d);
                (transmitted + scatter).clamp(0.0, 1.0)
            }
        };
        out[i] = (d * (1.0 - a) + blended * a).clamp(0.0, 1.0);
    }
    out
}

/// Creates a compact side-by-side before/after comparison PNG (downscaled if larger than `max_side`).
pub fn write_before_after_png(
    path: &Path,
    width: u32,
    height: u32,
    before_rgba: &[u8],
    after_rgba: &[u8],
    max_side: u32,
) -> Result<[u32; 2], Error> {
    let scale = if width.max(height) > max_side {
        max_side as f32 / width.max(height) as f32
    } else {
        1.0
    };
    let sw = ((width as f32 * scale).round() as u32).max(16);
    let sh = ((height as f32 * scale).round() as u32).max(16);
    let gap = 4u32;
    let out_w = sw * 2 + gap;
    let out_h = sh;
    let mut out = vec![36u8; (out_w as usize) * (out_h as usize) * 4];
    for p in out.chunks_exact_mut(4) {
        p[3] = 255;
    }

    let copy_scaled = |src: &[u8], x_off: u32, dst: &mut [u8]| {
        for y in 0..sh {
            let sy = (((y as f32 + 0.5) / sh as f32) * height as f32).min(height as f32 - 1.0) as u32;
            for x in 0..sw {
                let sx = (((x as f32 + 0.5) / sw as f32) * width as f32).min(width as f32 - 1.0) as u32;
                let si = ((sy * width + sx) as usize) * 4;
                let di = ((y * out_w + x + x_off) as usize) * 4;
                dst[di..di + 4].copy_from_slice(&src[si..si + 4]);
            }
        }
    };
    copy_scaled(before_rgba, 0, &mut out);
    copy_scaled(after_rgba, sw + gap, &mut out);
    write_rgba_png(path, out_w, out_h, &out)?;
    Ok([out_w, out_h])
}
