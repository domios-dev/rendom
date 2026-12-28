//! Shared stroke plan schema (`rendom.stone.plan/1`) and physical paint material renderer.
//!
//! Renders an ordered [`StonePlan`] onto either a pre-rendered engine look frame (`base_rgba`)
//! or blank paper using physical CPU brushes: batched wet-in-wet Curtis watercolour washes,
//! opaque flat-chisel gouache with optional scanned real dry-brush tips, and longitudinal-streak
//! sumi/dry ink.

use crate::brush::{BrushDynamics, BrushKind, BrushStroke, StrokePoint, paint_stroke_with_dynamics};
use crate::canvas::PaintCanvas;
use crate::colour::srgb3_to_linear;
use crate::paper::PaperKind;
use crate::rng::Rng;
use crate::stamp::{Stamp, stamp_once};
use crate::watercolour::{WashCharge, simulate_wash};
use serde::{Deserialize, Serialize};

/// Schema identifier for the unified stroke plan JSON document.
pub const STONE_PLAN_SCHEMA: &str = "rendom.stone.plan/1";

/// One kinematic control point in a planned stroke.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanPoint {
    pub x: f32,
    pub y: f32,
    #[serde(default = "default_one")]
    pub pressure: f32,
    #[serde(default)]
    pub speed: Option<f32>,
    #[serde(default)]
    pub angle_rad: Option<f32>,
    #[serde(default)]
    pub load: Option<f32>,
    #[serde(default)]
    pub split: Option<f32>,
}

/// One planned stroke rendered by the physical material engine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanStroke {
    /// Hierarchy tier: `"big"`, `"middle"`, or `"fine"`.
    #[serde(default = "default_role")]
    pub role: String,
    /// Medium: `"gouache"`, `"ink"`, `"dry"`, or `"wash"`.
    #[serde(default = "default_manner")]
    pub manner: String,
    /// Base brush width in pixels.
    pub size: f32,
    /// Target linear RGB `[0..1, 0..1, 0..1]`.
    pub colour: [f32; 3],
    #[serde(default = "default_dryness")]
    pub dryness: f32,
    #[serde(default = "default_wet")]
    pub wet: f32,
    #[serde(default = "default_amount")]
    pub amount: f32,
    #[serde(default)]
    pub lost_edge: bool,
    #[serde(default = "default_seed")]
    pub seed: u64,
    pub points: Vec<PlanPoint>,
}

/// Unified stroke plan JSON document (`rendom.stone.plan/1`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StonePlan {
    #[serde(default = "default_plan_schema")]
    pub schema: String,
    pub width: u32,
    pub height: u32,
    #[serde(default)]
    pub strokes: Vec<PlanStroke>,
}

fn default_one() -> f32 { 1.0 }
fn default_role() -> String { "middle".into() }
fn default_manner() -> String { "gouache".into() }
fn default_dryness() -> f32 { 0.22 }
fn default_wet() -> f32 { 0.22 }
fn default_amount() -> f32 { 0.92 }
fn default_seed() -> u64 { 1 }
fn default_plan_schema() -> String { STONE_PLAN_SCHEMA.into() }

/// Material rendering configuration for [`render_stone_plan`].
#[derive(Debug, Clone)]
pub struct MaterialConfig {
    pub seed: u64,
    pub paper: PaperKind,
    /// Optional pre-rendered engine look frame (`sRGB RGBA8`) to paint over instead of blank paper.
    pub base_rgba: Option<Vec<u8>>,
    /// Optional scanned public-domain gouache dry-brush tips.
    pub real_gouache_tips: Vec<Stamp>,
    /// Optional scanned public-domain ink tips.
    pub real_ink_tips: Vec<Stamp>,
}

impl Default for MaterialConfig {
    fn default() -> Self {
        Self {
            seed: 42,
            paper: PaperKind::ColdPress,
            base_rgba: None,
            real_gouache_tips: Vec::new(),
            real_ink_tips: Vec::new(),
        }
    }
}

#[inline]
fn target_luma(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// Renders a [`StonePlan`] (`rendom.stone.plan/1`) through physical paint materials:
/// batched wet-in-wet washes, opaque flat-chisel gouache with optional scanned dry-brush tips,
/// and longitudinal-streak ink/dry brush.
pub fn render_stone_plan(plan: &StonePlan, cfg: &MaterialConfig) -> PaintCanvas {
    let w = plan.width;
    let h = plan.height;
    let mut canvas = if let Some(ref base) = cfg.base_rgba {
        if base.len() == (w as usize) * (h as usize) * 4 {
            let mut lin = Vec::with_capacity((w as usize) * (h as usize));
            for px in base.chunks_exact(4) {
                lin.push(srgb3_to_linear([px[0], px[1], px[2]]));
            }
            let mut c = PaintCanvas::from_base(w, h, lin, None, cfg.paper, cfg.seed);
            c.show_paper_tooth = true;
            c
        } else {
            PaintCanvas::new(w, h, cfg.paper, cfg.seed, [244, 240, 231])
        }
    } else {
        PaintCanvas::new(w, h, cfg.paper, cfg.seed, [244, 240, 231])
    };

    let gouache_cnt = plan
        .strokes
        .iter()
        .filter(|s| s.manner.eq_ignore_ascii_case("gouache"))
        .count();
    let ink_cnt = plan
        .strokes
        .iter()
        .filter(|s| s.manner.eq_ignore_ascii_case("ink") || s.manner.eq_ignore_ascii_case("dry"))
        .count();
    let is_gouache_plan = gouache_cnt >= ink_cnt;

    canvas.ensure_layer("wash_under");
    canvas.ensure_layer("gouache_body");
    canvas.ensure_layer("ink_accents");

    let mut pending_washes: Vec<WashCharge> = Vec::new();
    let mut pending_wash_seed: u64 = cfg.seed ^ 0x55aa;
    let flush_washes = |canvas: &mut PaintCanvas, batch: &mut Vec<WashCharge>, seed: u64| {
        if !batch.is_empty() {
            simulate_wash(canvas, "wash_under", batch, seed, Some(26));
            batch.clear();
        }
    };

    for (si, st) in plan.strokes.iter().enumerate() {
        if st.points.len() < 2 || st.size <= 0.4 {
            continue;
        }
        let stroke_seed = st.seed ^ ((si as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let mut srng = Rng::new(stroke_seed);

        let avg_load = {
            let mut sum = 0.0f32;
            let mut cnt = 0usize;
            for p in &st.points {
                if let Some(l) = p.load {
                    sum += l;
                    cnt += 1;
                }
            }
            if cnt > 0 { sum / cnt as f32 } else { 1.0 }
        };
        let max_split = st
            .points
            .iter()
            .filter_map(|p| p.split)
            .fold(st.dryness, f32::max)
            .clamp(0.0, 1.0);

        let pts: Vec<StrokePoint> = st
            .points
            .iter()
            .map(|p| StrokePoint::with_kinematics(p.x, p.y, p.pressure, p.speed, p.angle_rad))
            .collect();

        let mid = &st.points[st.points.len() / 2];
        let lum = target_luma(st.colour);
        let col = if !is_gouache_plan {
            let k = if st.manner.eq_ignore_ascii_case("dry") {
                (lum * 0.36).clamp(0.035, 0.24)
            } else if st.manner.eq_ignore_ascii_case("wash") {
                (lum * 0.62).clamp(0.05, 0.42)
            } else {
                (lum * 0.50).clamp(0.014, 0.28)
            };
            [k * 0.96, k * 0.97, k * 1.02]
        } else {
            // Luminance-proportional micro-jitter so dark planes keep rich velvety hue
            // instead of clipping negative jitter to solid black patches!
            let j_scale = (lum * 0.035).min(0.012);
            let jr = srng.signed() * j_scale;
            let jg = srng.signed() * (j_scale * 0.8);
            let jb = srng.signed() * j_scale;
            [
                (st.colour[0] + jr).clamp(0.006, 0.985),
                (st.colour[1] + jg).clamp(0.006, 0.985),
                (st.colour[2] + jb).clamp(0.006, 0.985),
            ]
        };

        let lost_mul = if st.lost_edge { 0.72 } else { 1.0 };
        let eff_amount = (st.amount * lost_mul).clamp(0.10, 1.0);
        let manner_lc = st.manner.to_ascii_lowercase();
        let is_big_wet_wash =
            matches!(manner_lc.as_str(), "wash" | "watercolour" | "watercolor")
                && st.size >= 18.0
                && st.wet >= 0.40;
        if !is_big_wet_wash {
            flush_washes(&mut canvas, &mut pending_washes, pending_wash_seed);
        }

        match manner_lc.as_str() {
            "wash" | "watercolour" | "watercolor" => {
                if is_big_wet_wash && !is_gouache_plan {
                    if pending_washes.is_empty() {
                        pending_wash_seed = stroke_seed;
                    }
                    let mut charge = WashCharge::from_stroke(
                        col,
                        None,
                        st.size * 0.86,
                        (eff_amount * 0.78).clamp(0.18, 1.05),
                        st.wet.clamp(0.48, 0.88),
                        pts,
                    );
                    charge.granulation = 0.12;
                    pending_washes.push(charge);
                    if pending_washes.len() >= 12 {
                        flush_washes(&mut canvas, &mut pending_washes, pending_wash_seed);
                    }
                } else {
                    let b = BrushStroke {
                        kind: BrushKind::Gouache,
                        colour: col,
                        size_px: st.size * 0.88,
                        pressure: 0.84,
                        wet: 0.34,
                        amount: (eff_amount * 0.52).clamp(0.18, 0.68),
                        wild: 0.16 + 0.10 * st.dryness,
                        seed: stroke_seed,
                        points: pts,
                    };
                    paint_stroke_with_dynamics(
                        &mut canvas,
                        "wash_under",
                        &b,
                        BrushDynamics {
                            turn_follow: 0.76,
                            slant_rad: 0.34,
                            slant_lift: 0.56,
                            wet_start: 0.12,
                            uneven_load: 0.18,
                            split: 0.10,
                            ink_load: avg_load.max(0.75).clamp(0.75, 1.05),
                        },
                    );
                }
            }
            "ink" => {
                let layer = if st.role == "fine" { "ink_accents" } else { "gouache_body" };
                let b = BrushStroke {
                    kind: BrushKind::Ink,
                    colour: col,
                    size_px: st.size,
                    pressure: 0.92,
                    wet: st.wet.clamp(0.14, 0.65),
                    amount: (eff_amount * 1.35).clamp(0.42, 0.98),
                    wild: 0.18 + 0.20 * st.dryness,
                    seed: stroke_seed,
                    points: pts,
                };
                paint_stroke_with_dynamics(
                    &mut canvas,
                    layer,
                    &b,
                    BrushDynamics {
                        turn_follow: 0.88,
                        slant_rad: 0.44,
                        slant_lift: 0.84,
                        wet_start: (0.48 * (1.0 - st.dryness * 0.45)).clamp(0.16, 0.65),
                        uneven_load: (0.34 + 0.32 * st.dryness).clamp(0.20, 0.78),
                        split: (0.36 + 0.46 * max_split).clamp(0.20, 0.88),
                        ink_load: (avg_load.max(0.62) * (1.04 - 0.18 * st.dryness)).clamp(0.56, 1.15),
                    },
                );
            }
            "dry" => {
                let layer = if st.role == "fine" { "ink_accents" } else { "gouache_body" };
                let b = BrushStroke {
                    kind: BrushKind::Dry,
                    colour: col,
                    size_px: st.size,
                    pressure: 0.92,
                    wet: 0.12,
                    amount: (eff_amount * 1.35).clamp(0.16, 0.92),
                    wild: 0.20 + 0.16 * st.dryness,
                    seed: stroke_seed,
                    points: pts,
                };
                paint_stroke_with_dynamics(
                    &mut canvas,
                    layer,
                    &b,
                    BrushDynamics {
                        turn_follow: 0.84,
                        slant_rad: 0.44,
                        slant_lift: 0.74,
                        wet_start: 0.16,
                        uneven_load: (0.40 + 0.24 * st.dryness).clamp(0.30, 0.74),
                        split: (0.40 + 0.36 * max_split).clamp(0.30, 0.82),
                        ink_load: (avg_load.max(0.70) * (1.02 - 0.12 * st.dryness)).clamp(0.64, 1.08),
                    },
                );
            }
            _ => {
                let layer = if st.role == "fine" { "ink_accents" } else { "gouache_body" };
                let is_fine = st.role == "fine";
                let b = BrushStroke {
                    kind: BrushKind::Gouache,
                    colour: col,
                    size_px: st.size,
                    pressure: 0.94,
                    wet: st.wet.clamp(0.06, 0.26),
                    amount: eff_amount,
                    wild: 0.10 + 0.14 * st.dryness,
                    seed: stroke_seed,
                    points: pts,
                };
                paint_stroke_with_dynamics(
                    &mut canvas,
                    layer,
                    &b,
                    BrushDynamics {
                        turn_follow: 0.74,
                        slant_rad: 0.42,
                        slant_lift: if st.lost_edge { 0.62 } else if is_fine { 0.72 } else { 0.32 },
                        wet_start: 0.10,
                        uneven_load: (0.12 + 0.22 * st.dryness).clamp(0.08, 0.42),
                        split: (0.05 + 0.32 * max_split).clamp(0.04, 0.42),
                        ink_load: avg_load.max(0.78).clamp(0.78, 1.05),
                    },
                );
                if !cfg.real_gouache_tips.is_empty() && st.size >= 14.0 && target_luma(col) > 0.20 {
                    let tip = &cfg.real_gouache_tips[si % cfg.real_gouache_tips.len()];
                    let ang = mid.angle_rad.unwrap_or_else(|| {
                        let a = &st.points[0];
                        let b = &st.points[st.points.len() - 1];
                        (b.y - a.y).atan2(b.x - a.x)
                    });
                    let span = (st.points.last().unwrap().x - st.points[0].x)
                        .hypot(st.points.last().unwrap().y - st.points[0].y)
                        .clamp(st.size * 1.1, st.size * 3.2);
                    let dry_col = [
                        (col[0] * 1.12 + 0.04).clamp(0.02, 0.96),
                        (col[1] * 1.11 + 0.04).clamp(0.02, 0.96),
                        (col[2] * 1.08 + 0.03).clamp(0.02, 0.96),
                    ];
                    stamp_once(
                        &mut canvas,
                        layer,
                        tip,
                        mid.x,
                        mid.y,
                        span,
                        ang,
                        (stroke_seed & 1) == 0,
                        (stroke_seed & 2) == 0,
                        Some(dry_col),
                        (eff_amount * (0.26 + 0.32 * st.dryness)).clamp(0.16, 0.52),
                    );
                }
            }
        }
    }

    flush_washes(&mut canvas, &mut pending_washes, pending_wash_seed);
    canvas
}
