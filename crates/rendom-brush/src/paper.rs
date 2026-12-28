//! Real-scan-synthesised paper and canvas substrates.
//!
//! `Rough`, `ColdPress`, and `HotPress` synthesise their height and porosity fields directly from
//! embedded CC0 1.0 (Public Domain) scanned cotton-rag paper displacement maps (`assets/rag_rough.png`
//! and `assets/rag_cold.png`) using dual-layer non-periodic stochastic blending (90-degree rotated
//! golden-ratio octave + seed offsets + subtle broad sheet buckle). This produces authentic physical
//! paper specks and felted cotton pores with zero cellular/Worley net and zero visible tiling at 4K,
//! while staying bit-identical for the same seed.

use crate::rng::{fbm_2d, mix64};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

const RAG_ROUGH_PNG: &[u8] = include_bytes!("../assets/rag_rough.png");
const RAG_COLD_PNG: &[u8] = include_bytes!("../assets/rag_cold.png");

struct ScanTile {
    w: usize,
    h: usize,
    /// Normalized signed height deviations around `0.0` (mean ~ 0, std ~ 0.19).
    vals: Vec<f32>,
}

impl ScanTile {
    fn decode(bytes: &[u8]) -> Self {
        let decoder = png::Decoder::new(std::io::Cursor::new(bytes));
        let mut reader = decoder.read_info().expect("embedded paper PNG header");
        let mut buf = vec![0u8; reader.output_buffer_size()];
        let info = reader.next_frame(&mut buf).expect("embedded paper PNG frame");
        let w = info.width as usize;
        let h = info.height as usize;
        let stride = match info.color_type {
            png::ColorType::Grayscale => 1,
            png::ColorType::GrayscaleAlpha => 2,
            png::ColorType::Rgb => 3,
            png::ColorType::Rgba => 4,
            _ => 1,
        };
        let mut vals = Vec::with_capacity(w * h);
        for i in 0..(w * h) {
            let v = f32::from(buf[i * stride]) / 255.0 - 0.5;
            vals.push(v);
        }
        Self { w, h, vals }
    }

    #[inline]
    fn sample_bilinear(&self, x: f32, y: f32) -> f32 {
        let wf = self.w as f32;
        let hf = self.h as f32;
        let wx = x.rem_euclid(wf);
        let wy = y.rem_euclid(hf);
        let x0 = (wx.floor() as usize) % self.w;
        let y0 = (wy.floor() as usize) % self.h;
        let x1 = (x0 + 1) % self.w;
        let y1 = (y0 + 1) % self.h;
        let tx = wx - wx.floor();
        let ty = wy - wy.floor();
        let v00 = self.vals[y0 * self.w + x0];
        let v10 = self.vals[y0 * self.w + x1];
        let v01 = self.vals[y1 * self.w + x0];
        let v11 = self.vals[y1 * self.w + x1];
        let top = v00 + (v10 - v00) * tx;
        let bot = v01 + (v11 - v01) * tx;
        top + (bot - top) * ty
    }
}

fn rough_tile() -> &'static ScanTile {
    static TILE: OnceLock<ScanTile> = OnceLock::new();
    TILE.get_or_init(|| ScanTile::decode(RAG_ROUGH_PNG))
}

fn cold_tile() -> &'static ScanTile {
    static TILE: OnceLock<ScanTile> = OnceLock::new();
    TILE.get_or_init(|| ScanTile::decode(RAG_COLD_PNG))
}

/// Supported paper / substrate tooth presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum PaperKind {
    /// Traditional cold-press cotton rag watercolour paper: fine felted cotton specks & micro-fibres.
    #[default]
    ColdPress,
    /// Smooth satin hot-press illustration paper: subtle fine cotton micro-grain.
    HotPress,
    /// Heavy rough cotton rag watercolour paper: crisp physical specks & pores from real CC0 rag scans.
    Rough,
    /// Woven primed linen canvas: warp & weft threads for oil impasto and gouache.
    Canvas,
    /// Near-smooth neutral substrate for technical airbrush or UV model decals.
    Smooth,
}

impl PaperKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "cold-press" | "coldpress" | "cold" | "paper" => Some(Self::ColdPress),
            "hot-press" | "hotpress" | "hot" => Some(Self::HotPress),
            "rough" | "torchon" => Some(Self::Rough),
            "canvas" | "linen" => Some(Self::Canvas),
            "smooth" | "flat" | "none" => Some(Self::Smooth),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::ColdPress => "cold-press",
            Self::HotPress => "hot-press",
            Self::Rough => "rough",
            Self::Canvas => "canvas",
            Self::Smooth => "smooth",
        }
    }

    /// Physical peak-to-valley tooth depth in metres (used for subtle paper relief when desired).
    pub fn tooth_depth_m(self) -> f32 {
        match self {
            Self::ColdPress => 0.000_22,
            Self::HotPress => 0.000_05,
            Self::Rough => 0.000_48,
            Self::Canvas => 0.000_35,
            Self::Smooth => 0.000_01,
        }
    }

    /// Base matte roughness of the bare substrate.
    pub fn base_roughness(self) -> f32 {
        match self {
            Self::ColdPress => 0.90,
            Self::HotPress => 0.80,
            Self::Rough => 0.94,
            Self::Canvas => 0.86,
            Self::Smooth => 0.72,
        }
    }
}

/// Precomputed per-pixel substrate field for a canvas.
#[derive(Debug, Clone)]
pub struct PaperField {
    pub width: u32,
    pub height: u32,
    pub kind: PaperKind,
    /// Paper surface elevation in `[0, 1]` (1 = peak, 0 = valley).
    pub elevation: Vec<f32>,
    /// Fluid-holding capacity in `[0, 1]` (valleys hold more water & pigment).
    pub capacity: Vec<f32>,
    /// Fine cellulose fibre orientation vector `(dx, dy)` for ink capillary bleed.
    pub fibre: Vec<[f32; 2]>,
}

impl PaperField {
    /// Generates a deterministic paper field synthesised from real CC0 scanned paper tiles
    /// (with non-periodic multi-octave golden-ratio rotation so it never tiles visibly at 4K).
    pub fn generate(width: u32, height: u32, kind: PaperKind, seed: u64) -> Self {
        let len = (width as usize) * (height as usize);
        let mut elevation = vec![0.5f32; len];
        let mut capacity = vec![0.5f32; len];
        let mut fibre = vec![[1.0f32, 0.0]; len];

        let t_rough = rough_tile();
        let t_cold = cold_tile();

        // Deterministic per-seed offsets so different seeds yield distinct sheets from the same scans.
        let ox1 = ((mix64(seed ^ 0x1111) & 0xFFFF) as f32 / 65535.0) * 384.0;
        let oy1 = ((mix64(seed ^ 0x2222) & 0xFFFF) as f32 / 65535.0) * 384.0;
        let ox2 = ((mix64(seed ^ 0x3333) & 0xFFFF) as f32 / 65535.0) * 384.0;
        let oy2 = ((mix64(seed ^ 0x4444) & 0xFFFF) as f32 / 65535.0) * 384.0;
        let ox3 = ((mix64(seed ^ 0x5555) & 0xFFFF) as f32 / 65535.0) * 384.0;
        let oy3 = ((mix64(seed ^ 0x6666) & 0xFFFF) as f32 / 65535.0) * 384.0;

        // Keep real CC0 scanned cotton dimples at true physical 3-5px speck scale at 1:1
        // (never 1px digital static, and never coarse cellular net!).
        let min_dim = width.min(height).max(64) as f32;
        let scale = match kind {
            PaperKind::Rough => (min_dim / 1800.0).clamp(0.95, 1.35),
            PaperKind::ColdPress => (min_dim / 1700.0).clamp(0.90, 1.40),
            _ => (min_dim / 1600.0).clamp(0.85, 1.45),
        };

        let w = width as usize;
        elevation
            .par_chunks_mut(w)
            .zip(capacity.par_chunks_mut(w))
            .zip(fibre.par_chunks_mut(w))
            .enumerate()
            .for_each(|(y, ((e_row, c_row), f_row))| {
                let yf = y as f32 / scale;
                for x in 0..w {
                    let xf = x as f32 / scale;
                    let (h, cap, dir) = sample_substrate(
                        xf, yf, kind, seed, t_rough, t_cold,
                        (ox1, oy1, ox2, oy2, ox3, oy3),
                    );
                    e_row[x] = h;
                    c_row[x] = cap;
                    f_row[x] = dir;
                }
            });

        Self {
            width,
            height,
            kind,
            elevation,
            capacity,
            fibre,
        }
    }

    #[inline]
    pub fn elevation_at(&self, x: u32, y: u32) -> f32 {
        let cx = x.min(self.width - 1) as usize;
        let cy = y.min(self.height - 1) as usize;
        self.elevation[cy * self.width as usize + cx]
    }

    #[inline]
    pub fn capacity_at(&self, x: u32, y: u32) -> f32 {
        let cx = x.min(self.width - 1) as usize;
        let cy = y.min(self.height - 1) as usize;
        self.capacity[cy * self.width as usize + cx]
    }

    /// Subtle raking-light paper shading around `1.0` when bare paper tooth is displayed.
    #[inline]
    pub fn visual_shade(&self, x: u32, y: u32) -> f32 {
        let h = self.elevation_at(x, y);
        let h_l = self.elevation_at(x.saturating_sub(1), y);
        let h_u = self.elevation_at(x, y.saturating_sub(1));
        let slope = (h - h_l) * 0.55 + (h - h_u) * 0.55;
        let strength = match self.kind {
            PaperKind::ColdPress => 0.045,
            PaperKind::HotPress => 0.015,
            PaperKind::Rough => 0.070,
            PaperKind::Canvas => 0.065,
            PaperKind::Smooth => 0.005,
        };
        (1.0 + slope * strength + (h - 0.5) * strength * 0.42).clamp(0.88, 1.04)
    }
}

/// Non-periodic dual-layer scan lookup: blends a primary scan with a 90°-rotated,
/// golden-ratio-scaled (`0.618034`) secondary copy using variance-preserving weighting
/// so the real scanned speck spectrum is preserved with zero repetition across 4K sheets!
#[inline]
fn sample_nonperiodic_scan(
    tile: &ScanTile,
    x: f32,
    y: f32,
    ox1: f32,
    oy1: f32,
    ox2: f32,
    oy2: f32,
) -> f32 {
    let a = tile.sample_bilinear(x + ox1, y + oy1);
    // Rotate 90° and scale by irrational golden ratio so phases never realign!
    let b = tile.sample_bilinear(-y * 0.618_034 + ox2, x * 0.618_034 + oy2);
    // Variance-preserving sum: sqrt(0.76^2 + 0.65^2) = 1.0
    a * 0.76 + b * 0.65
}

fn sample_substrate(
    x: f32,
    y: f32,
    kind: PaperKind,
    seed: u64,
    t_rough: &ScanTile,
    t_cold: &ScanTile,
    offs: (f32, f32, f32, f32, f32, f32),
) -> (f32, f32, [f32; 2]) {
    let (ox1, oy1, ox2, oy2, ox3, oy3) = offs;
    match kind {
        PaperKind::Smooth => {
            let micro = t_cold.sample_bilinear(x + ox1, y + oy1) * 0.08;
            let h = (0.50 + micro).clamp(0.0, 1.0);
            (h, 0.50, [1.0, 0.0])
        }
        PaperKind::HotPress => {
            let fine = sample_nonperiodic_scan(t_cold, x * 1.15, y * 1.15, ox1, oy1, ox2, oy2);
            let broad = (fbm_2d(x * 0.018, y * 0.018, 2, seed) - 0.5) * 0.14;
            let h = (0.50 + fine * 0.55 + broad).clamp(0.0, 1.0);
            let cap = (0.58 - 0.32 * h).clamp(0.18, 0.85);
            (h, cap, [0.94, 0.34])
        }
        PaperKind::ColdPress => {
            // Real CC0 scanned cotton specks at true 3-5px physical paper dimple scale — specks, not net!
            let s_cold = sample_nonperiodic_scan(t_cold, x * 0.95, y * 0.95, ox1, oy1, ox2, oy2);
            let s_rough = sample_nonperiodic_scan(t_rough, x * 1.15, y * 1.15, ox3, oy3, ox1, oy2);
            let broad = (fbm_2d(x * 0.020, y * 0.020, 3, seed ^ 0x3333) - 0.5) * 0.16;
            let h = (0.50 + s_cold * 0.72 + s_rough * 0.44 + broad).clamp(0.0, 1.0);
            let cap = (0.14 + 0.78 * (1.0 - h)).clamp(0.06, 0.98);
            let ang = (broad * 14.0 + s_cold * 3.5).sin_cos();
            (h, cap, [ang.1, ang.0])
        }
        PaperKind::Rough => {
            // Real CC0 scanned cotton rag: 62% crisp specks + 38% softer 2x-larger dimples
            // so cotton tooth has soft multi-pixel body (never 1px salt speckles, never Worley net!).
            let s_rough = sample_nonperiodic_scan(t_rough, x * 1.05, y * 1.05, ox1, oy1, ox2, oy2);
            let s_soft = sample_nonperiodic_scan(t_rough, x * 0.50, y * 0.50, ox2, oy3, ox3, oy1);
            let s_fine = sample_nonperiodic_scan(t_cold, x * 0.85, y * 0.85, ox3, oy3, ox2, oy1);
            let broad = (fbm_2d(x * 0.018, y * 0.018, 3, seed ^ 0x8888) - 0.5) * 0.14;
            let h = (0.50 + s_rough * 0.62 + s_soft * 0.44 + s_fine * 0.30 + broad).clamp(0.0, 1.0);
            let cap = (0.10 + 0.82 * (1.0 - h)).clamp(0.05, 0.98);
            let ang = (broad * 12.0 + s_fine * 4.2).sin_cos();
            (h, cap, [ang.1, ang.0])
        }
        PaperKind::Canvas => {
            // Primed woven linen: orthogonal warp and weft threads with subtle hand-loom warp wobble.
            let wobble_x = (fbm_2d(x * 0.04, y * 0.04, 2, seed) - 0.5) * 2.2;
            let wobble_y = (fbm_2d(x * 0.04, y * 0.04, 2, seed ^ 0xAAAA) - 0.5) * 2.2;
            let freq = 0.62;
            let wx = ((x + wobble_x) * freq).sin();
            let wy = ((y + wobble_y) * freq).sin();
            let warp = 0.5 + 0.5 * wx * (0.65 + 0.35 * wy);
            let weft = 0.5 + 0.5 * wy * (0.65 - 0.35 * wx);
            let weave = warp.max(weft);
            let slub = t_cold.sample_bilinear(x * 0.5 + ox1, y * 0.5 + oy1) * 0.30;
            let h = (0.72 * weave + 0.16 + slub).clamp(0.0, 1.0);
            let cap = (0.25 + 0.60 * (1.0 - h)).clamp(0.10, 0.90);
            let dir = if warp >= weft { [1.0, 0.0] } else { [0.0, 1.0] };
            (h, cap, dir)
        }
    }
}
