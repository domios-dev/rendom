//! Procedural deterministic paper and canvas substrates.
//!
//! Produces a multi-scale height field `height` (in `[0, 1]`, peaks high, valleys low),
//! fluid absorption capacity `capacity` (in `[0, 1]`), and cotton-fibre directionality
//! so dry brush, chalk, ink bleed, and watercolour granulation behave like physical paper.

use crate::rng::{fbm_2d, fibre_noise_2d, worley_2d};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Supported paper / substrate tooth presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum PaperKind {
    /// Traditional cold-press cotton rag watercolour paper: dimpled tooth + fine fibres.
    #[default]
    ColdPress,
    /// Smooth satin hot-press illustration paper: subtle cellulose micro-grain.
    HotPress,
    /// Heavy rough watercolour paper: deep dimples, bold granulation valleys and dry-brush skips.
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
            Self::ColdPress => 0.000_25,
            Self::HotPress => 0.000_06,
            Self::Rough => 0.000_55,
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
    /// Generates a deterministic paper field scaled cleanly so grain looks authentic from 512px to 4K.
    pub fn generate(width: u32, height: u32, kind: PaperKind, seed: u64) -> Self {
        let len = (width as usize) * (height as usize);
        let mut elevation = vec![0.5f32; len];
        let mut capacity = vec![0.5f32; len];
        let mut fibre = vec![[1.0f32, 0.0]; len];

        // Scale tooth so tactile cotton rag pebbles stay crisp (~5-8px at 1:1) across both
        // 420px study swatches and 2K/4K full sheets without turning blurry on large sheets.
        let min_dim = width.min(height).max(64) as f32;
        let grain_scale = match kind {
            PaperKind::Rough => (min_dim / 2200.0).clamp(0.45, 1.05),
            _ => (min_dim / 1400.0).clamp(0.45, 1.85),
        };

        let w = width as usize;
        elevation
            .par_chunks_mut(w)
            .zip(capacity.par_chunks_mut(w))
            .zip(fibre.par_chunks_mut(w))
            .enumerate()
            .for_each(|(y, ((e_row, c_row), f_row))| {
                let yf = y as f32 / grain_scale;
                for x in 0..w {
                    let xf = x as f32 / grain_scale;
                    let (h, cap, dir) = sample_substrate(xf, yf, kind, seed);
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

    /// Renders a subtle visual paper tint/tooth modulation factor around `1.0` for displaying on white paper.
    #[inline]
    pub fn visual_shade(&self, x: u32, y: u32) -> f32 {
        let h = self.elevation_at(x, y);
        let h_l = self.elevation_at(x.saturating_sub(1), y);
        let h_u = self.elevation_at(x, y.saturating_sub(1));
        let slope = (h - h_l) * 0.65 + (h - h_u) * 0.65;
        let strength = match self.kind {
            PaperKind::ColdPress => 0.045,
            PaperKind::HotPress => 0.015,
            PaperKind::Rough => 0.080,
            PaperKind::Canvas => 0.065,
            PaperKind::Smooth => 0.005,
        };
        (1.0 + slope * strength + (h - 0.5) * strength * 0.45).clamp(0.88, 1.04)
    }
}

fn sample_substrate(x: f32, y: f32, kind: PaperKind, seed: u64) -> (f32, f32, [f32; 2]) {
    match kind {
        PaperKind::Smooth => {
            let micro = fbm_2d(x * 0.12, y * 0.12, 2, seed);
            let h = 0.48 + 0.04 * micro;
            (h, 0.5, [1.0, 0.0])
        }
        PaperKind::HotPress => {
            let broad = fbm_2d(x * 0.04, y * 0.04, 3, seed);
            let fine = fbm_2d(x * 0.35, y * 0.35, 3, seed ^ 0x1111);
            let fib1 = fibre_noise_2d(x * 0.22, y * 0.22, 0.35, 4.5, seed ^ 0x2222);
            let h = (0.35 + 0.30 * broad + 0.22 * fine + 0.13 * fib1).clamp(0.0, 1.0);
            let cap = (0.65 - 0.35 * h + 0.10 * fib1).clamp(0.15, 0.90);
            (h, cap, [0.94, 0.34])
        }
        PaperKind::ColdPress => {
            // Cotton rag cold-press: irregular dimples (Worley) + soft mould-made hills + crossed fibres.
            let (f1, edge) = worley_2d(x * 0.13, y * 0.13, seed);
            let dimple = (1.0 - f1 * 0.85).clamp(0.0, 1.0);
            let broad = fbm_2d(x * 0.032, y * 0.032, 4, seed ^ 0x3333);
            let micro = fbm_2d(x * 0.38, y * 0.38, 3, seed ^ 0x4444);
            let fib_a = fibre_noise_2d(x * 0.18, y * 0.18, 0.42, 5.5, seed ^ 0x5555);
            let fib_b = fibre_noise_2d(x * 0.21, y * 0.21, 1.85, 5.0, seed ^ 0x6666);
            let fibres = (fib_a * 0.55 + fib_b * 0.45).clamp(0.0, 1.0);
            // Peaks sit between dimples; valleys sit in dimple troughs and catch pigment granulation.
            let raw = 0.34 * (1.0 - dimple) + 0.14 * edge + 0.24 * broad + 0.16 * micro + 0.12 * fibres;
            let h = ((raw - 0.14) / 0.72).clamp(0.0, 1.0);
            // Fluid capacity is higher in valleys and along fibrous channels.
            let cap = (0.18 + 0.72 * (1.0 - h) + 0.12 * fibres).clamp(0.08, 0.98);
            let ang = (broad * 6.283_185 + fib_a * 1.4).sin_cos();
            (h, cap, [ang.1, ang.0])
        }
        PaperKind::Rough => {
            // Heavy 19th-century rough cotton rag: tactile pebble dimples (~6-9px at 1:1)
            // with distinct raised cotton peaks and deep granulation pits where mineral pigment settles!
            let (f1, edge) = worley_2d(x * 0.088, y * 0.088, seed);
            let (f1_s, _) = worley_2d(x * 0.21, y * 0.21, seed ^ 0x7777);
            let broad = fbm_2d(x * 0.028, y * 0.028, 3, seed ^ 0x8888);
            let micro = fbm_2d(x * 0.45, y * 0.45, 2, seed ^ 0x6543);
            let fib_h = fibre_noise_2d(x * 0.14, y * 0.14, 0.05, 6.5, seed ^ 0x9999);
            let raw = 0.40 * f1 + 0.22 * f1_s + 0.12 * edge + 0.12 * broad + 0.08 * micro + 0.06 * fib_h;
            let h = ((raw - 0.24) / 0.52).clamp(0.0, 1.0);
            let cap = (0.06 + 0.90 * (1.0 - h) + 0.06 * fib_h).clamp(0.04, 0.99);
            let ang = (broad * 6.283_185).sin_cos();
            (h, cap, [ang.1, ang.0])
        }
        PaperKind::Canvas => {
            // Primed woven linen: orthogonal warp and weft threads with subtle hand-loom warp wobble.
            let wobble_x = (fbm_2d(x * 0.04, y * 0.04, 2, seed) - 0.5) * 2.2;
            let wobble_y = (fbm_2d(x * 0.04, y * 0.04, 2, seed ^ 0xAAAA) - 0.5) * 2.2;
            let freq = 0.62;
            let wx = ((x + wobble_x) * freq).sin();
            let wy = ((y + wobble_y) * freq).sin();
            // Plain weave alternates over/under at thread crossings.
            let warp = 0.5 + 0.5 * wx * (0.65 + 0.35 * wy);
            let weft = 0.5 + 0.5 * wy * (0.65 - 0.35 * wx);
            let weave = warp.max(weft);
            let slub = fbm_2d(x * 0.18, y * 0.05, 2, seed ^ 0xBBBB);
            let h = (0.72 * weave + 0.18 * slub + 0.10 * fbm_2d(x * 0.4, y * 0.4, 2, seed ^ 0xCCCC))
                .clamp(0.0, 1.0);
            let cap = (0.25 + 0.60 * (1.0 - h)).clamp(0.10, 0.90);
            let dir = if warp >= weft { [1.0, 0.0] } else { [0.0, 1.0] };
            (h, cap, dir)
        }
    }
}
