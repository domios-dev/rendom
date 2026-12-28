//! Physical multi-bristle, dry-brush, ink, gouache, oil impasto, chalk, airbrush, smear, and eraser engine.
//!
//! Every stroke has an entry, pressure swell, bristle splay/bend, per-bristle pigment depletion,
//! paper-tooth breakup, optional wet colour pickup, and physical relief height.

use crate::canvas::PaintCanvas;
use crate::colour::jitter_colour;
use crate::rng::Rng;
use serde::{Deserialize, Serialize};

/// All built-in brush media.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BrushKind {
    /// Expressive multi-bristle hog/sable brush with natural striations, pressure splay, and tapered tail.
    Bristle,
    /// Low-load dry bristle that breaks up over paper/canvas tooth peaks as pigment depletes.
    Dry,
    /// Pointed sumi-e / calligraphy brush with speed-linked weight, fibre bleed, and flying-white tail.
    Ink,
    /// Creamy opaque matte gouache with crisp flat-tuft silhouette, fine bristle lines, and subtle relief.
    Gouache,
    /// Thick buttery oil impasto with wet colour pickup/smearing and pronounced bristle-ridge relief.
    Oil,
    /// Powdery dry pastel/chalk catching only paper peaks with crumbly edges and very high roughness.
    Chalk,
    /// Soft atomized airbrush mist with fine stochastic droplet grain and zero relief.
    Airbrush,
    /// Pigmentless bristle blender that picks up, smears, and softens existing paint and relief.
    Smear,
    /// Soft kneaded/bristle eraser removing pigment, cover, and relief smoothly.
    Eraser,
    /// Physically simulated watercolour wash (Curtis 1997 shallow-water, granulation, dark edges, glazes).
    Watercolour,
    /// Dry-brush watercolour lifting out settled pigment back toward bare paper.
    Lift,
}

impl BrushKind {
    pub const ALL: &'static [Self] = &[
        Self::Bristle,
        Self::Dry,
        Self::Ink,
        Self::Gouache,
        Self::Oil,
        Self::Chalk,
        Self::Airbrush,
        Self::Smear,
        Self::Eraser,
        Self::Watercolour,
        Self::Lift,
    ];

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "bristle" | "brush" | "hog" | "round" => Some(Self::Bristle),
            "dry" | "dry-brush" | "drybrush" => Some(Self::Dry),
            "ink" | "sumi" | "sumi-e" | "calligraphy" | "nib" => Some(Self::Ink),
            "gouache" | "poster" | "matte" => Some(Self::Gouache),
            "oil" | "impasto" | "thick-oil" => Some(Self::Oil),
            "chalk" | "pastel" | "charcoal" => Some(Self::Chalk),
            "airbrush" | "spray" | "mist" => Some(Self::Airbrush),
            "smear" | "blend" | "smudge" => Some(Self::Smear),
            "eraser" | "erase" | "soft-eraser" => Some(Self::Eraser),
            "watercolour" | "watercolor" | "wash" | "aquarelle" => Some(Self::Watercolour),
            "lift" | "water-lift" | "dry-lift" => Some(Self::Lift),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Bristle => "bristle",
            Self::Dry => "dry",
            Self::Ink => "ink",
            Self::Gouache => "gouache",
            Self::Oil => "oil",
            Self::Chalk => "chalk",
            Self::Airbrush => "airbrush",
            Self::Smear => "smear",
            Self::Eraser => "eraser",
            Self::Watercolour => "watercolour",
            Self::Lift => "lift",
        }
    }

    pub fn summary(self) -> &'static str {
        match self {
            Self::Bristle => "Multi-bristle tuft with spacing, pressure splay, tangent turn, and depleting paint",
            Self::Dry => "Low-load dry bristle breaking up over high peaks of paper or surface grain",
            Self::Ink => "Pointed sumi-e brush with speed-linked weight, paper-fibre bleed, and dry-hair tail",
            Self::Gouache => "Opaque matte paint with subtle bristle ridges and crisp flat-brush edges",
            Self::Oil => "Thick buttery impasto with wet colour pickup, bristle ridges, and light-catching relief",
            Self::Chalk => "Dry powdery pastel catching surface tooth peaks with matte roughness",
            Self::Airbrush => "Fine soft atomized spray mist with gentle pass buildup and zero relief",
            Self::Smear => "Pigmentless wet blender picking up and dragging existing colour along the stroke",
            Self::Eraser => "Soft bristle eraser lifting paint, cover, and relief back to clean ground",
            Self::Watercolour => "Simulated shallow-water pigment wash with dark drying edges, granulation, blooms, and glazes",
            Self::Lift => "Damp/dry thirsty brush lifting settled watercolour pigment back toward paper",
        }
    }

    /// Dried surface roughness typical of this medium.
    pub fn dry_roughness(self, wet: f32) -> f32 {
        let base = match self {
            Self::Bristle => 0.72,
            Self::Dry => 0.88,
            Self::Ink => 0.62,
            Self::Gouache => 0.86,
            Self::Oil => 0.36,
            Self::Chalk => 0.95,
            Self::Airbrush => 0.70,
            Self::Smear => 0.52,
            Self::Eraser => 0.90,
            Self::Watercolour => 0.82,
            Self::Lift => 0.88,
        };
        // Extra wetness dries slightly glossier (sized sheen / wet streaks).
        (base - wet.clamp(0.0, 1.0) * 0.16).clamp(0.10, 0.98)
    }
}

/// One control point along a stroke path in pixel coordinates.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct StrokePoint {
    pub x: f32,
    pub y: f32,
    /// Pen/brush pressure in `[0, 1]`.
    pub pressure: f32,
    /// Optional explicit kinematic speed (e.g. from sigma-lognormal + 2/3 power law; `None` uses arc-progress speed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed: Option<f32>,
    /// Optional explicit ferrule/nib orientation angle in radians (`None` follows stroke tangent + `slant_rad`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub angle_rad: Option<f32>,
}

impl StrokePoint {
    /// Creates a standard stroke point with default arc-length speed and tangent-following angle.
    #[inline]
    pub const fn new(x: f32, y: f32, pressure: f32) -> Self {
        Self {
            x,
            y,
            pressure,
            speed: None,
            angle_rad: None,
        }
    }

    /// Creates a stroke point carrying explicit kinematic speed and ferrule orientation angle.
    #[inline]
    pub const fn with_kinematics(
        x: f32,
        y: f32,
        pressure: f32,
        speed: Option<f32>,
        angle_rad: Option<f32>,
    ) -> Self {
        Self {
            x,
            y,
            pressure,
            speed,
            angle_rad,
        }
    }
}

/// Parameters governing one physical brush stroke.
#[derive(Debug, Clone)]
pub struct BrushStroke {
    pub kind: BrushKind,
    /// Linear Rec.709 pigment colour.
    pub colour: [f32; 3],
    /// Nominal brush width (diameter) in pixels.
    pub size_px: f32,
    /// Overall pigment load / opacity multiplier `[0, 1]`.
    pub amount: f32,
    /// Organic wildness: hand jitter, bristle splay irregularity, tint micro-variation `[0, 1]`.
    pub wild: f32,
    /// Wetness `[0, 1]`: controls paint flow, colour pickup/mixing, and dried sheen.
    pub wet: f32,
    /// Overall pressure multiplier `[0.1, 1.5]`.
    pub pressure: f32,
    /// Deterministic seed.
    pub seed: u64,
    /// Control points in pixel space.
    pub points: Vec<StrokePoint>,
}

/// Physical dynamics of a bristle / calligraphic brush head — exposed so gesture engines (`hand`)
/// and agents can shape landing, turning, uneven loading, wet starts, and dry splitting tails.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BrushDynamics {
    /// Oblique ferrule / nib slant angle in radians relative to the stroke direction.
    pub slant_rad: f32,
    /// How strongly the ferrule rotates to follow the stroke tangent `[0, 1]` (1.0 = full turn-follow).
    pub turn_follow: f32,
    /// Extra juicy wet dark pooling at initial brush touchdown `[0, 1]`.
    pub wet_start: f32,
    /// Asymmetric pigment loading across ferrule width `[0, 1]` (creates tonal bands & internal gaps).
    pub uneven_load: f32,
    /// Dry bristle clump splitting & bare-paper channel opening as paint depletes toward the tail `[0, 1]`.
    pub split: f32,
    /// Staggered oblique bristle landing & lift-off `[0, 1]` (eliminates blunt cut-tube ends).
    pub slant_lift: f32,
    /// Starting ink/paint load `[0.05, 1.5]` (allows a phrase of strokes to run wet -> dry without re-dipping).
    pub ink_load: f32,
}

impl BrushDynamics {
    /// Returns physically calibrated dynamics for a built-in brush medium.
    pub fn for_kind(kind: BrushKind, wet: f32, wild: f32) -> Self {
        let w = wet.clamp(0.0, 1.0);
        let wd = wild.clamp(0.0, 1.0);
        match kind {
            BrushKind::Ink => Self {
                slant_rad: 0.44,
                turn_follow: 1.0,
                wet_start: (0.65 + 0.30 * w).clamp(0.0, 1.0),
                uneven_load: (0.48 + 0.32 * wd).clamp(0.0, 1.0),
                split: (0.78 + 0.22 * wd - 0.25 * w).clamp(0.25, 1.0),
                slant_lift: 0.92,
                ink_load: 1.0,
            },
            BrushKind::Dry => Self {
                slant_rad: 0.36,
                turn_follow: 1.0,
                wet_start: (0.28 + 0.20 * w).clamp(0.0, 1.0),
                uneven_load: (0.58 + 0.30 * wd).clamp(0.0, 1.0),
                split: (0.86 + 0.14 * wd).clamp(0.40, 1.0),
                slant_lift: 0.94,
                ink_load: 1.0,
            },
            BrushKind::Bristle => Self {
                slant_rad: 0.30,
                turn_follow: 1.0,
                wet_start: (0.42 + 0.28 * w).clamp(0.0, 1.0),
                uneven_load: (0.34 + 0.28 * wd).clamp(0.0, 1.0),
                split: (0.52 + 0.30 * wd - 0.20 * w).clamp(0.15, 0.95),
                slant_lift: 0.80,
                ink_load: 1.0,
            },
            BrushKind::Gouache => Self {
                slant_rad: 0.32,
                turn_follow: 1.0,
                wet_start: 0.14,
                uneven_load: (0.06 + 0.14 * wd).clamp(0.0, 0.45),
                split: (0.08 + 0.28 * wd - 0.12 * w).clamp(0.02, 0.55),
                slant_lift: (0.20 + 0.25 * wd).clamp(0.12, 0.55),
                ink_load: 1.0,
            },
            BrushKind::Oil => Self {
                slant_rad: 0.28,
                turn_follow: 1.0,
                wet_start: 0.32,
                uneven_load: (0.24 + 0.26 * wd).clamp(0.0, 0.85),
                split: (0.32 + 0.28 * wd).clamp(0.10, 0.85),
                slant_lift: 0.72,
                ink_load: 1.0,
            },
            BrushKind::Smear => Self {
                slant_rad: 0.22,
                turn_follow: 1.0,
                wet_start: 0.0,
                uneven_load: 0.15,
                split: 0.25,
                slant_lift: 0.60,
                ink_load: 1.0,
            },
            _ => Self {
                slant_rad: 0.0,
                turn_follow: 1.0,
                wet_start: 0.0,
                uneven_load: 0.0,
                split: 0.0,
                slant_lift: 0.0,
                ink_load: 1.0,
            },
        }
    }
}

/// One filament in a multi-bristle tuft.
#[derive(Debug, Clone)]
struct Bristle {
    /// Lateral offset across ferrule width in `[-1, 1]`.
    u: f32,
    /// Longitudinal offset along ferrule thickness in `[-1, 1]`.
    v: f32,
    /// Relative filament radius.
    radius: f32,
    /// Pressure threshold below which this bristle lifts off the paper.
    lift_threshold: f32,
    /// Arc-progress `t` at which this bristle lands on the paper (oblique staggered touchdown).
    t_land: f32,
    /// Arc-progress `t` at which this bristle lifts off the paper (oblique staggered dry-tail exit).
    t_lift: f32,
    /// Lateral separation vector of this bristle's clump when the brush runs dry and splits.
    clump_splay: f32,
    /// Current pigment load `[0, 1]`.
    load: f32,
    /// Rate at which this bristle loses paint per brush-diameter travelled.
    depletion_rate: f32,
    /// Per-bristle height ridge bias (`+` = raised ridge, `-` = furrow).
    ridge: f32,
    /// Colour currently carried by this bristle (linear RGB).
    carried_rgb: [f32; 3],
    /// How much colour is currently loaded in `carried_rgb`.
    carried_alpha: f32,
    /// Slight per-bristle organic wander phase.
    phase: f32,
}

#[derive(Debug, Clone, Copy)]
struct ResampledStep {
    x: f32,
    y: f32,
    tx: f32,
    ty: f32,
    pressure: f32,
    /// Normalized arc progress in `[0, 1]`.
    t: f32,
    /// Distance since previous step in pixels.
    ds: f32,
    /// Local speed (explicit kinematic speed when provided, otherwise natural arc-progress speed).
    speed: f32,
    /// Optional explicit ferrule orientation angle in radians.
    angle_rad: Option<f32>,
}

/// Builds a natural tapered stroke polyline from 2D points `(x, y)` in pixel coordinates,
/// giving every stroke a clear entry, pressure swell, and tapered release.
pub fn build_natural_path(pts: &[[f32; 2]], base_pressure: f32) -> Vec<StrokePoint> {
    if pts.is_empty() {
        return Vec::new();
    }
    if pts.len() == 1 {
        return vec![StrokePoint::new(pts[0][0], pts[0][1], base_pressure.clamp(0.1, 1.0))];
    }
    let mut cum = vec![0.0f32; pts.len()];
    for i in 1..pts.len() {
        let dx = pts[i][0] - pts[i - 1][0];
        let dy = pts[i][1] - pts[i - 1][1];
        cum[i] = cum[i - 1] + (dx * dx + dy * dy).sqrt();
    }
    let total = cum.last().copied().unwrap_or(1.0).max(1e-4);
    pts.iter()
        .enumerate()
        .map(|(i, p)| {
            let u = cum[i] / total;
            let entry = (u / 0.10).clamp(0.0, 1.0);
            let entry_curve = 0.42 + 0.58 * (entry * entry * (3.0 - 2.0 * entry));
            let tail = ((1.0 - u) / 0.28).clamp(0.0, 1.0);
            let tail_curve = tail.powf(0.75);
            let swell = 1.0 + 0.08 * (u * std::f32::consts::PI).sin();
            let p_val = (base_pressure * entry_curve * tail_curve * swell).clamp(0.05, 1.0);
            StrokePoint::new(p[0], p[1], p_val)
        })
        .collect()
}

#[inline]
fn lerp_opt_angle(a: Option<f32>, b: Option<f32>, f: f32) -> Option<f32> {
    match (a, b) {
        (Some(aa), Some(bb)) => {
            let mut d = (bb - aa) % std::f32::consts::TAU;
            if d > std::f32::consts::PI {
                d -= std::f32::consts::TAU;
            } else if d < -std::f32::consts::PI {
                d += std::f32::consts::TAU;
            }
            Some(aa + d * f)
        }
        (Some(aa), None) => Some(aa),
        (None, Some(bb)) => Some(bb),
        (None, None) => None,
    }
}

/// Evaluates a smooth Catmull-Rom curve and resamples it at uniform arc-length `step_px`.
fn resample_stroke(points: &[StrokePoint], step_px: f32) -> Vec<ResampledStep> {
    if points.is_empty() {
        return Vec::new();
    }
    if points.len() == 1 {
        return vec![ResampledStep {
            x: points[0].x,
            y: points[0].y,
            tx: 1.0,
            ty: 0.0,
            pressure: points[0].pressure.clamp(0.05, 1.0),
            t: 0.5,
            ds: step_px,
            speed: points[0].speed.unwrap_or(0.5).clamp(0.05, 2.5),
            angle_rad: points[0].angle_rad,
        }];
    }

    // First densify with centripetal Catmull-Rom splines.
    let mut dense = Vec::new();
    let n = points.len();
    for seg in 0..(n - 1) {
        let p0 = points[seg.saturating_sub(1)];
        let p1 = points[seg];
        let p2 = points[seg + 1];
        let p3 = points[(seg + 2).min(n - 1)];
        let chord = ((p2.x - p1.x).powi(2) + (p2.y - p1.y).powi(2)).sqrt();
        let subs = ((chord / (step_px * 0.5).max(0.5)).ceil() as usize).clamp(2, 512);
        for k in 0..subs {
            let u = k as f32 / subs as f32;
            let (x, y, pr) = catmull_rom(p0, p1, p2, p3, u);
            let sp = match (p1.speed, p2.speed) {
                (Some(s1), Some(s2)) => Some(s1 + (s2 - s1) * u),
                (Some(s1), None) => Some(s1),
                (None, Some(s2)) => Some(s2),
                (None, None) => None,
            };
            let ang = lerp_opt_angle(p1.angle_rad, p2.angle_rad, u);
            dense.push(StrokePoint::with_kinematics(x, y, pr, sp, ang));
        }
    }
    dense.push(*points.last().unwrap());

    // Measure cumulative arc length.
    let mut arc = vec![0.0f32; dense.len()];
    for i in 1..dense.len() {
        let dx = dense[i].x - dense[i - 1].x;
        let dy = dense[i].y - dense[i - 1].y;
        arc[i] = arc[i - 1] + (dx * dx + dy * dy).sqrt();
    }
    let total = arc.last().copied().unwrap_or(0.0);
    if total < 1e-3 {
        return vec![ResampledStep {
            x: points[0].x,
            y: points[0].y,
            tx: 1.0,
            ty: 0.0,
            pressure: points[0].pressure.clamp(0.05, 1.0),
            t: 0.5,
            ds: step_px,
            speed: points[0].speed.unwrap_or(0.5).clamp(0.05, 2.5),
            angle_rad: points[0].angle_rad,
        }];
    }

    let count = ((total / step_px.max(0.5)).ceil() as usize).max(2);
    let ds = total / (count - 1) as f32;
    let mut steps = Vec::with_capacity(count);
    let mut cursor = 0usize;

    for i in 0..count {
        let dist = i as f32 * ds;
        while cursor + 1 < arc.len() && arc[cursor + 1] < dist {
            cursor += 1;
        }
        let next = (cursor + 1).min(dense.len() - 1);
        let seg_len = (arc[next] - arc[cursor]).max(1e-6);
        let f = ((dist - arc[cursor]) / seg_len).clamp(0.0, 1.0);
        let a = dense[cursor];
        let b = dense[next];
        let x = a.x + (b.x - a.x) * f;
        let y = a.y + (b.y - a.y) * f;
        let pressure = (a.pressure + (b.pressure - a.pressure) * f).clamp(0.02, 1.0);
        let t = dist / total;
        let speed = match (a.speed, b.speed) {
            (Some(sa), Some(sb)) => (sa + (sb - sa) * f).clamp(0.05, 2.5),
            (Some(sa), None) => sa.clamp(0.05, 2.5),
            (None, Some(sb)) => sb.clamp(0.05, 2.5),
            (None, None) => (0.35 + 0.65 * (t * std::f32::consts::PI).sin()).clamp(0.2, 1.2),
        };
        let angle_rad = lerp_opt_angle(a.angle_rad, b.angle_rad, f);
        steps.push(ResampledStep {
            x,
            y,
            tx: 1.0,
            ty: 0.0,
            pressure,
            t,
            ds,
            speed,
            angle_rad,
        });
    }

    // Compute smooth tangents across neighbours.
    for i in 0..steps.len() {
        let prev = steps[i.saturating_sub(1)];
        let next = steps[(i + 1).min(steps.len() - 1)];
        let dx = next.x - prev.x;
        let dy = next.y - prev.y;
        let len = (dx * dx + dy * dy).sqrt();
        if len > 1e-5 {
            steps[i].tx = dx / len;
            steps[i].ty = dy / len;
        } else if i > 0 {
            steps[i].tx = steps[i - 1].tx;
            steps[i].ty = steps[i - 1].ty;
        }
    }
    steps
}

#[inline]
fn catmull_rom(p0: StrokePoint, p1: StrokePoint, p2: StrokePoint, p3: StrokePoint, t: f32) -> (f32, f32, f32) {
    let t2 = t * t;
    let t3 = t2 * t;
    let eval = |a: f32, b: f32, c: f32, d: f32| {
        0.5 * ((2.0 * b)
            + (-a + c) * t
            + (2.0 * a - 5.0 * b + 4.0 * c - d) * t2
            + (-a + 3.0 * b - 3.0 * c + d) * t3)
    };
    (
        eval(p0.x, p1.x, p2.x, p3.x),
        eval(p0.y, p1.y, p2.y, p3.y),
        eval(p0.pressure, p1.pressure, p2.pressure, p3.pressure),
    )
}

/// Paints a brush stroke onto `layer_name` of `canvas` using medium-calibrated physical dynamics.
pub fn paint_stroke(canvas: &mut PaintCanvas, layer_name: &str, stroke: &BrushStroke) {
    let dyn_cfg = BrushDynamics::for_kind(stroke.kind, stroke.wet, stroke.wild);
    paint_stroke_with_dynamics(canvas, layer_name, stroke, dyn_cfg);
}

/// Paints a brush stroke with explicit physical `BrushDynamics` (oblique slant, turn-follow,
/// wet dark start, uneven cross-width load, staggered landing/lift, and dry bristle splitting).
pub fn paint_stroke_with_dynamics(
    canvas: &mut PaintCanvas,
    layer_name: &str,
    stroke: &BrushStroke,
    dyn_cfg: BrushDynamics,
) {
    if stroke.points.is_empty() || stroke.size_px <= 0.25 {
        return;
    }
    match stroke.kind {
        BrushKind::Chalk => paint_chalk(canvas, layer_name, stroke),
        BrushKind::Airbrush => paint_airbrush(canvas, layer_name, stroke),
        BrushKind::Eraser => paint_eraser(canvas, layer_name, stroke),
        BrushKind::Ink
        | BrushKind::Bristle
        | BrushKind::Dry
        | BrushKind::Gouache
        | BrushKind::Oil
        | BrushKind::Smear => paint_bristle_media(canvas, layer_name, stroke, dyn_cfg),
        BrushKind::Watercolour | BrushKind::Lift => {
            // Dispatched to the full shallow-water simulator in watercolour.rs (Slice 2);
            // fall back cleanly to translucent wash here if called through brush directly.
            paint_watercolour_fallback(canvas, layer_name, stroke);
        }
    }
}

/// Multi-clump physical bristle simulation for Ink, Bristle, Dry, Gouache, Oil (Impasto), and Smear.
///
/// Every stroke turns with its direction, lands and lifts at an oblique slant (never blunt cut tubes!),
/// pools wet & dark at touchdown, carries uneven ink/paint across its width (leaving natural light
/// streaks inside dark strokes), and splits into separated bristle clumps with bare paper between
/// them as pigment depletes toward the tail.
fn paint_bristle_media(
    canvas: &mut PaintCanvas,
    layer_name: &str,
    stroke: &BrushStroke,
    dyn_cfg: BrushDynamics,
) {
    let mut rng = Rng::new(stroke.seed);
    let size = stroke.size_px.max(2.0);
    let step_px = match stroke.kind {
        BrushKind::Gouache => (size * 0.032).clamp(0.55, 1.45),
        BrushKind::Oil => (size * 0.048).clamp(0.60, 2.2),
        BrushKind::Ink => (size * 0.048).clamp(0.55, 2.2),
        _ => (size * 0.064).clamp(0.70, 3.2),
    };
    let steps = resample_stroke(&stroke.points, step_px);
    if steps.is_empty() {
        return;
    }

    let layer_idx = canvas.ensure_layer(layer_name);
    let rough = stroke.kind.dry_roughness(stroke.wet);
    let is_ink = stroke.kind == BrushKind::Ink;
    let is_dry = stroke.kind == BrushKind::Dry;
    let is_smear = stroke.kind == BrushKind::Smear;
    let is_oil = stroke.kind == BrushKind::Oil;
    let is_gouache = stroke.kind == BrushKind::Gouache;

    // Choose bristle tuft geometry and physics per medium.
    let (bristle_count, flat_aspect, base_depletion, pickup_rate, relief_scale_m, tooth_sens, load_init) =
        match stroke.kind {
            BrushKind::Ink => (
                ((size * 1.15) as usize).clamp(30, 110),
                0.26f32,
                0.048f32,
                0.0f32,
                0.0f32,
                0.62f32,
                0.98f32,
            ),
            BrushKind::Bristle => (
                ((size * 0.95) as usize).clamp(26, 96),
                0.32f32,
                0.068f32,
                0.16 * stroke.wet,
                0.000_22f32,
                0.55f32,
                0.96f32,
            ),
            BrushKind::Dry => (
                ((size * 1.25) as usize).clamp(36, 128),
                0.20,
                0.036,
                0.02,
                0.000_10,
                0.70,
                0.86,
            ),
            BrushKind::Gouache => (
                ((size * 0.85) as usize).clamp(28, 84),
                0.14, // crisp thin flat-chisel ferrule (square chisel corners, never round felt-pen pills!)
                0.022,
                if stroke.wet > 0.40 { 0.12 * (stroke.wet - 0.35) } else { 0.0 },
                0.000_18,
                0.34, // dry-tail bristle tooth break on lift-off
                1.0,
            ),
            BrushKind::Oil => (
                ((size * 0.90) as usize).clamp(26, 88),
                0.24,
                0.052,
                0.38 + 0.35 * stroke.wet,
                0.002_60,
                0.35,
                1.0,
            ),
            BrushKind::Smear => (
                ((size * 0.85) as usize).clamp(24, 72),
                0.36,
                0.0,
                0.62 + 0.25 * stroke.wet,
                0.000_45,
                0.20,
                0.0,
            ),
            _ => unreachable!(),
        };

    // Build coherent bristle clumps across the ferrule width so dry brushes split into
    // real bundled hairs with clean bare-paper channels between them (never uniform static!).
    let num_clumps = ((bristle_count / 7).clamp(5, 13)) as usize;
    let load_side_tilt = rng.signed() * dyn_cfg.uneven_load * 0.65;
    let slant_sign = if (stroke.seed & 1) == 0 { 1.0f32 } else { -1.0 };
    let slant_rad = dyn_cfg.slant_rad * slant_sign;
    let mut clump_load = Vec::with_capacity(num_clumps);
    let mut clump_splay = Vec::with_capacity(num_clumps);
    let mut clump_t_lift = Vec::with_capacity(num_clumps);
    // Pick 1-2 starved internal gaps when uneven_load is strong (leaves crisp paper streaks inside black ink!).
    let starved_a = if dyn_cfg.uneven_load > 0.30 {
        Some((rng.next_u64() as usize) % num_clumps)
    } else {
        None
    };
    let starved_b = if dyn_cfg.uneven_load > 0.55 && num_clumps >= 7 {
        Some(((rng.next_u64() as usize) % (num_clumps - 2)) + 1)
    } else {
        None
    };
    for c in 0..num_clumps {
        let cu = (c as f32 + 0.5) / num_clumps as f32 * 2.0 - 1.0;
        let mut cl = 1.0 + cu * load_side_tilt + rng.signed() * dyn_cfg.uneven_load * 0.48;
        if starved_a == Some(c) || starved_b == Some(c) {
            cl *= (1.0 - dyn_cfg.uneven_load * 0.78).clamp(0.14, 0.75);
        }
        clump_load.push(cl.clamp(0.12, 1.35));
        // Alternating outward clump splay creates real crisp white channels when splitting!
        let dir = if c % 2 == 0 { 1.0f32 } else { -1.0 };
        clump_splay.push((cu * 0.55 + dir * 0.45) * rng.range(0.55, 1.25));
        // Staggered clump lift-off: some clumps peel off early (0.58), a few trail all the way to 1.0!
        let lift_v = if c == num_clumps / 2 || c == 0 {
            rng.range(0.86, 1.00)
        } else {
            rng.range(0.54, 0.96)
        };
        clump_t_lift.push(lift_v);
    }

    // Initialize individual bristles grouped into their clumps.
    let mut bristles = Vec::with_capacity(bristle_count);
    for b in 0..bristle_count {
        let clump = (b * num_clumps) / bristle_count;
        let frac = (b as f32 + 0.5) / bristle_count as f32;
        let clump_center = (clump as f32 + 0.5) / num_clumps as f32 * 2.0 - 1.0;
        let raw_u = frac * 2.0 - 1.0;
        // Pull hairs slightly toward their clump spine so gaps open cleanly between clumps when dry!
        let clump_pull = (0.30 * dyn_cfg.split).clamp(0.0, 0.36);
        let u = (raw_u * (1.0 - clump_pull) + clump_center * clump_pull
            + rng.signed() * (0.7 / bristle_count as f32))
            .clamp(-1.0, 1.0);
        let max_v = (1.0 - u * u * 0.72).max(0.18).sqrt() * flat_aspect;
        let v = rng.signed() * max_v;
        let edge_dist = u.abs();
    // Keep flat-chisel gouache width bold on oblique landing and let speed+pressure taper
    // smoothly into a dry splitting chisel tail (zero round felt-pen pills!).
    let max_r = if is_dry {
        (size * 0.062).clamp(0.90, 2.35)
    } else if is_ink {
        (size * 0.135).clamp(1.2, 6.2)
    } else if is_gouache {
        (size * 0.085).clamp(0.90, 3.6)
    } else {
        (size * 0.16).max(0.95)
    };
        let radius = if is_dry {
            (size / (bristle_count as f32).powf(0.75) * rng.range(0.62, 1.28)).clamp(0.52, max_r)
        } else if is_ink {
            (size / (bristle_count as f32).powf(0.58) * rng.range(0.72, 1.35)).clamp(0.85, max_r)
        } else {
            (size / (bristle_count as f32).powf(0.62) * rng.range(0.75, 1.38)).clamp(0.65, max_r)
        };
        let lift_threshold = match stroke.kind {
            BrushKind::Gouache => edge_dist * 0.24 + rng.range(0.0, 0.14),
            BrushKind::Dry | BrushKind::Ink => edge_dist * 0.28 + rng.range(0.0, 0.42),
            _ => edge_dist * 0.34 + rng.range(0.0, 0.26),
        };
        let load = (load_init
            * dyn_cfg.ink_load.clamp(0.05, 1.5)
            * clump_load[clump]
            * rng.range(0.76, 1.16)
            * (1.0 - edge_dist * 0.18))
            .clamp(0.04, 1.35);
        let depletion_rate = base_depletion
            * rng.range(0.55, 1.65)
            * (1.0 + edge_dist * 0.55)
            * (1.35 - clump_load[clump].min(1.0) * 0.55);

        // Oblique slanted landing (`t_land`): leading corner touches first at t=0, trailing side lands over 0..0.14!
        let slant_order = 0.5 - 0.5 * u * slant_sign;
        let t_land = if dyn_cfg.slant_lift > 0.01 {
            (dyn_cfg.slant_lift * (slant_order * 0.11 + rng.range(0.0, 0.055))).clamp(0.0, 0.22)
        } else {
            0.0
        };
        // Oblique staggered dry-tail lift-off (`t_lift`): ZERO blunt cut tubes at the end!
        let t_lift = if dyn_cfg.slant_lift > 0.01 {
            let base_l = clump_t_lift[clump];
            let slant_bias = (0.5 + 0.5 * u * slant_sign) * 0.12;
            let raw_l = 1.0 - dyn_cfg.slant_lift * ((1.0 - base_l) * 0.78 + slant_bias + rng.range(0.0, 0.15));
            raw_l.clamp(t_land + 0.12, 1.0)
        } else {
            1.0
        };

        let ridge = if edge_dist > 0.78 {
            rng.range(0.65, 1.25)
        } else if b % 2 == 0 {
            rng.range(0.25, 0.85)
        } else {
            -rng.range(0.15, 0.55)
        };
        let bristle_rgb = jitter_colour(
            stroke.colour,
            rng.signed() * (0.03 + 0.07 * stroke.wild),
            rng.signed() * (0.02 + 0.04 * stroke.wild),
            rng.signed() * (0.015 + 0.025 * stroke.wild),
        );
        bristles.push(Bristle {
            u,
            v,
            radius,
            lift_threshold,
            t_land,
            t_lift,
            clump_splay: clump_splay[clump],
            load,
            depletion_rate,
            ridge,
            carried_rgb: bristle_rgb,
            carried_alpha: if is_smear { 0.0 } else { 1.0 },
            phase: rng.range(0.0, std::f32::consts::TAU),
        });
    }

    let w = canvas.width as i32;
    let h = canvas.height as i32;
    let init_tx = steps[0].tx;
    let init_ty = steps[0].ty;
    let cos_s = slant_rad.cos();
    let sin_s = slant_rad.sin();

    for (step_idx, step) in steps.iter().enumerate() {
        let p = (step.pressure * stroke.pressure).clamp(0.03, 1.25);
        // Smooth turn-following tangent, or explicit wrist/nib angle when provided by `hand`.
        let (f_tx, f_ty, f_nx, f_ny, use_slant) = if let Some(ang) = step.angle_rad {
            let (s, c) = ang.sin_cos();
            (c, s, -s, c, false)
        } else {
            let raw_tx = init_tx * (1.0 - dyn_cfg.turn_follow) + step.tx * dyn_cfg.turn_follow;
            let raw_ty = init_ty * (1.0 - dyn_cfg.turn_follow) + step.ty * dyn_cfg.turn_follow;
            let t_len = (raw_tx * raw_tx + raw_ty * raw_ty).sqrt().max(1e-5);
            let tx = raw_tx / t_len;
            let ty = raw_ty / t_len;
            (tx, ty, -ty, tx, true)
        };

        // Wet dark touchdown boost during initial 26% of stroke!
        let start_wet = if step.t < 0.26 {
            dyn_cfg.wet_start * (1.0 - step.t / 0.26).powi(2)
        } else {
            0.0
        };
        // Tail progress ramps up in the final 45% of the stroke so bristles dry out and split apart!
        let tail_frac = ((step.t - 0.52) / 0.48).clamp(0.0, 1.0);

        // Subtle organic wrist drift controlled by `wild`.
        let wobble = (step.t * 13.0 + stroke.seed as f32 * 0.01).sin() * stroke.wild * size * 0.045;
        let speed_narrow = if is_ink {
            (1.16 - 0.36 * step.speed).clamp(0.62, 1.16)
        } else {
            1.0
        };
        let half_w = size * 0.5 * (0.36 + 0.64 * p.powf(0.75)) * (1.0 + stroke.wild * 0.14) * speed_narrow;
        let half_l = size * 0.5 * (0.65 + 0.35 * p);
        let dist_diam = step.ds / size.max(1.0);

        for br in &mut bristles {
            // Staggered oblique landing & staggered dry-tail lift-off (ZERO blunt cut tubes!)
            if step.t < br.t_land || step.t > br.t_lift {
                continue;
            }
            if p < br.lift_threshold * 0.68 {
                continue;
            }
            let land_ramp = ((step.t - br.t_land) / 0.045).clamp(0.0, 1.0);
            let lift_ramp = ((br.t_lift - step.t) / 0.12).clamp(0.0, 1.0);
            let contact = ((p - br.lift_threshold * 0.58) / 0.42).clamp(0.0, 1.0)
                * land_ramp
                * lift_ramp.sqrt();
            if contact <= 0.01 || (!is_smear && br.load <= 0.015) {
                continue;
            }

            // As bristles run dry, move fast, or approach their lift-off tail, clumps separate laterally
            // and individual hairs narrow so crisp bare-paper channels open ALONG the bristles as streaks!
            let speed_dry = ((step.speed - 0.85) * 0.36).clamp(0.0, 0.40);
            let dryness = ((1.0 - br.load.min(1.0)) * 0.72
                + tail_frac * (1.0 - lift_ramp * 0.45) * 0.72
                + speed_dry)
                .clamp(0.0, 1.0);
            let split_amt = dyn_cfg.split * dryness;
            // Longitudinal dry-brush starvation: when a bristle dries out, it skips for a continuous
            // stretch ALONG its path (carving a clean white streak parallel to the stroke, NOT snow dots!).
            let streak_gate = if (is_ink || is_dry) && split_amt > 0.24 {
                let wave = 0.5
                    + 0.34 * (step.t * 4.2 + br.phase).sin()
                    + 0.16 * (step.t * 8.7 + br.phase * 1.7).cos();
                let cut = ((split_amt - 0.24) * 0.92 * (0.45 + 0.55 * br.u.abs())).clamp(0.0, 0.82);
                if wave < cut * 0.85 {
                    continue;
                }
                ((wave - cut * 0.72) / 0.18).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let dry_splay = split_amt * br.clump_splay * 0.42
                + dryness * stroke.wild * 0.09 * (step.t * 17.0 + br.phase).sin();

            // Rotate ferrule coordinates by oblique slant angle (or use explicit wrist angle from `hand`).
            let u_splayed = br.u + dry_splay;
            let (ru, rv) = if use_slant {
                (u_splayed * cos_s - br.v * sin_s, u_splayed * sin_s + br.v * cos_s)
            } else {
                (u_splayed, br.v)
            };
            let bx = step.x + f_nx * (ru * half_w + wobble) + f_tx * (rv * half_l);
            let by = step.y + f_ny * (ru * half_w + wobble) + f_ty * (rv * half_l);

            let cx = bx.round() as i32;
            let cy = by.round() as i32;
            if cx < -((br.radius * 2.0 + 3.0) as i32)
                || cx >= w + (br.radius * 2.0 + 3.0) as i32
                || cy < -((br.radius * 2.0 + 3.0) as i32)
                || cy >= h + (br.radius * 2.0 + 3.0) as i32
            {
                continue;
            }

            // Wet colour pickup from the layer beneath (gives authentic oil chromatic streaking & smear blending!).
            if pickup_rate > 0.005 && cx >= 0 && cx < w && cy >= 0 && cy < h {
                let sample_idx = (cy as usize) * (canvas.width as usize) + (cx as usize);
                let layer_ref = &canvas.layers[layer_idx];
                let under_a = layer_ref.alpha[sample_idx];
                if under_a > 0.04 {
                    let under_rgb = layer_ref.colour[sample_idx];
                    let mix_t = if is_smear && br.carried_alpha < 0.05 {
                        0.92
                    } else {
                        (pickup_rate * under_a * (if is_smear { 0.45 } else { 0.22 })).clamp(0.0, 0.85)
                    };
                    if br.carried_alpha < 0.05 {
                        br.carried_rgb = under_rgb;
                        br.carried_alpha = under_a;
                    } else {
                        br.carried_rgb = crate::pigment::mix_wet_rgb(br.carried_rgb, under_rgb, mix_t);
                        br.carried_alpha = (br.carried_alpha * (1.0 - mix_t * 0.35) + under_a * mix_t * 0.35)
                            .clamp(0.0, 1.0);
                    }
                } else if is_smear {
                    br.carried_alpha *= 0.965;
                }
            }

            if is_smear && br.carried_alpha < 0.02 {
                continue;
            }

            // Wet start merges adjacent hairs into juicy solid ink; dry tail narrows each hair
            // to a razor-sharp whisker so bare paper shines cleanly between split bristles!
            let wet_bridge = if is_ink {
                (1.12 + start_wet * 0.92 + stroke.wet * 0.35 * (1.0 - dryness)).clamp(0.65, 2.35)
            } else {
                (1.0 + start_wet * 0.42).clamp(0.8, 1.55)
            };
            let split_narrow = if is_ink {
                (1.0 - split_amt * 0.74).clamp(0.22, 1.0)
            } else {
                (1.0 - split_amt * 0.56).clamp(0.38, 1.0)
            };
            let rad = (br.radius * (0.62 + 0.44 * contact) * wet_bridge * split_narrow).max(0.62);
            let r_ceil = rad.ceil() as i32 + 1;
            let x0 = (cx - r_ceil).max(0);
            let x1 = (cx + r_ceil).min(w - 1);
            let y0 = (cy - r_ceil).max(0);
            let y1 = (cy + r_ceil).min(h - 1);

            let eff_load = if is_smear {
                br.carried_alpha * stroke.amount
            } else {
                (br.load.min(1.0) * (1.0 + start_wet * 0.48) * stroke.amount).clamp(0.0, 1.15)
            };
            // Dryness threshold against paper tooth: loaded wet start fills valleys; dry split tail
            // opens continuous LONGITUDINAL streaks along the bristle path (never isotropic snow specks!).
            let tooth_cut = ((1.0 - eff_load * (0.82 + 0.28 * contact) - stroke.wet * 0.24 - start_wet * 0.38)
                + split_amt * 0.30)
                .max(0.0)
                * tooth_sens;

            // Longitudinal per-bristle skip: when a dry bristle skates over a paper valley along its path,
            // it skips cleanly as a continuous streak instead of breaking into round snow-like pixel dots,
            // while still preserving 45-65% visible dry-bristle streaks even at high dryness!
            let bristle_skip = if (is_ink || is_dry || (is_gouache && tail_frac > 0.25)) && dryness > 0.26 {
                let path_wave = ((step.t * 11.0 + br.phase * 1.7).sin() * 0.5 + 0.5)
                    * 0.60
                    + ((step.t * 23.0 + br.phase * 3.1).cos() * 0.5 + 0.5) * 0.40;
                let px_c = bx.round().clamp(0.0, (w - 1) as f32) as u32;
                let py_c = by.round().clamp(0.0, (h - 1) as f32) as u32;
                let px_b = (bx - f_tx * 3.5).round().clamp(0.0, (w - 1) as f32) as u32;
                let py_b = (by - f_ty * 3.5).round().clamp(0.0, (h - 1) as f32) as u32;
                let drag_h = 0.55 * canvas.paper.elevation_at(px_c, py_c)
                    + 0.45 * canvas.paper.elevation_at(px_b, py_b);
                let skate_gate = (dryness - 0.26) * (if is_dry { 0.56 } else if is_gouache { 0.42 } else { 0.48 });
                let signal = drag_h * 0.48 + path_wave * 0.52;
                ((signal - skate_gate) / 0.26).clamp(0.0, 1.0)
            } else {
                1.0
            };
            if bristle_skip <= 0.02 {
                continue;
            }

            // Terminal paint dollop on the very last steps of thick oil paint!
            let end_dollop = if is_oil && step.t > 0.91 {
                1.0 + (step.t - 0.91) * 8.0
            } else {
                1.0
            };

            let inv_rad2 = 1.0 / (rad * rad).max(0.25);

            for py in y0..=y1 {
                let dy = py as f32 - by;
                let dy2 = dy * dy;
                for px in x0..=x1 {
                    let dx = px as f32 - bx;
                    let d2 = (dx * dx + dy2) * inv_rad2;
                    if d2 >= 1.0 {
                        continue;
                    }
                    // Crisp razor edge for ink/gouache/oil, softer filament for bristle.
                    let core = if is_ink {
                        (1.0 - d2).powf(0.45)
                    } else if is_gouache || is_oil {
                        (1.0 - d2).powf(0.85)
                    } else {
                        (1.0 - d2).powf(1.30)
                    };
                    // Anisotropically average paper height along the brush drag tangent so paper grain
                    // reads as directional bristle drag streaks instead of isotropic white snow specks!
                    let p0 = canvas.paper.elevation_at(px as u32, py as u32);
                    let paper_h = if is_ink || is_dry || is_gouache {
                        let ax1 = (px as f32 - f_tx * 2.5).round().clamp(0.0, (w - 1) as f32) as u32;
                        let ay1 = (py as f32 - f_ty * 2.5).round().clamp(0.0, (h - 1) as f32) as u32;
                        let ax2 = (px as f32 - f_tx * 5.0).round().clamp(0.0, (w - 1) as f32) as u32;
                        let ay2 = (py as f32 - f_ty * 5.0).round().clamp(0.0, (h - 1) as f32) as u32;
                        0.46 * p0
                            + 0.34 * canvas.paper.elevation_at(ax1, ay1)
                            + 0.20 * canvas.paper.elevation_at(ax2, ay2)
                    } else {
                        p0
                    };

                    let tooth_transfer = if tooth_cut <= 0.02 {
                        (0.88 + 0.12 * paper_h).clamp(0.0, 1.0)
                    } else {
                        let sharpness = if is_ink { 0.26 } else { (0.48 - 0.14 * stroke.wet).max(0.18) };
                        let raw_tr = ((paper_h - tooth_cut * 0.72) / sharpness).clamp(0.0, 1.0);
                        // Combine longitudinal bristle skate with directional tooth transfer (no snow dots!).
                        (raw_tr * bristle_skip).clamp(0.0, 1.0)
                    };
                    if tooth_transfer <= 1e-4 {
                        continue;
                    }

                    let alpha_step = if is_ink {
                        (core * tooth_transfer * streak_gate * contact * eff_load * (0.82 + 0.35 * start_wet)).clamp(0.0, 0.98)
                    } else if is_gouache {
                        (core * tooth_transfer * contact * eff_load * 0.72).clamp(0.0, 0.96)
                    } else if is_oil {
                        (core * tooth_transfer * contact * eff_load * 0.54).clamp(0.0, 0.92)
                    } else if is_smear {
                        (core * tooth_transfer * contact * eff_load * 0.28).clamp(0.0, 0.60)
                    } else {
                        (core * tooth_transfer * streak_gate * contact * eff_load * 0.44).clamp(0.0, 0.86)
                    };

                    let delta_h = if relief_scale_m > 0.0 {
                        let ridge_sign = br.ridge * end_dollop;
                        let existing = canvas.layers[layer_idx].relief
                            [(py as usize) * (canvas.width as usize) + (px as usize)];
                        let headroom = (1.0 - (existing.abs() / (relief_scale_m * 1.45)).clamp(0.0, 1.0)).max(0.05);
                        core * tooth_transfer * contact * eff_load * ridge_sign * relief_scale_m * 0.14 * headroom
                    } else {
                        0.0
                    };

                    canvas.layers[layer_idx].deposit(
                        px as u32,
                        py as u32,
                        br.carried_rgb,
                        alpha_step,
                        alpha_step,
                        rough,
                        delta_h,
                    );
                }
            }

            // Deplete paint along the stroke (outer & under-loaded clumps run dry and split first!).
            if !is_smear && step_idx > 0 {
                let wet_hold = (1.0 - stroke.wet * 0.42).clamp(0.35, 1.0);
                br.load = (br.load - br.depletion_rate * dist_diam * wet_hold * (0.7 + 0.5 * contact))
                    .max(0.0);
            }
        }
    }
}

/// Dry pastel / chalk stick: catches only paper tooth peaks with crumbly dusty fallout and high roughness.
fn paint_chalk(canvas: &mut PaintCanvas, layer_name: &str, stroke: &BrushStroke) {
    let mut rng = Rng::new(stroke.seed);
    let size = stroke.size_px.max(2.0);
    let step_px = (size * 0.10).clamp(1.0, 5.0);
    let steps = resample_stroke(&stroke.points, step_px);
    if steps.is_empty() {
        return;
    }

    let layer_idx = canvas.ensure_layer(layer_name);
    let rough = stroke.kind.dry_roughness(stroke.wet);
    let w = canvas.width as i32;
    let h = canvas.height as i32;

    for step in &steps {
        let p = (step.pressure * stroke.pressure).clamp(0.05, 1.2);
        let half_w = size * 0.5 * (0.65 + 0.35 * p);
        let half_l = size * 0.22; // rectangular stick side profile
        let nx = -step.ty;
        let ny = step.tx;

        let r_ceil = (half_w * 1.35).ceil() as i32 + 2;
        let cx = step.x.round() as i32;
        let cy = step.y.round() as i32;
        let x0 = (cx - r_ceil).max(0);
        let x1 = (cx + r_ceil).min(w - 1);
        let y0 = (cy - r_ceil).max(0);
        let y1 = (cy + r_ceil).min(h - 1);

        // Higher pressure pushes chalk deeper into paper valleys; light touch grazes only top peaks.
        let peak_cut = (0.66 - 0.44 * p * stroke.amount).clamp(0.10, 0.78);

        for py in y0..=y1 {
            let dy = py as f32 - step.y;
            for px in x0..=x1 {
                let dx = px as f32 - step.x;
                let u = (dx * nx + dy * ny) / half_w.max(1.0);
                let v = (dx * step.tx + dy * step.ty) / half_l.max(1.0);
                // Slightly rounded rectangular chalk stick footprint.
                let box_d = (u.abs().powf(3.0) + v.abs().powf(3.0)).powf(1.0 / 3.0);
                if box_d > 1.22 {
                    continue;
                }
                let paper_h = canvas.paper.elevation_at(px as u32, py as u32);
                let grain_jitter = rng.signed() * (0.14 + 0.14 * stroke.wild);
                // Crumbly dusty fallout right outside the stick edge.
                let edge_fall = if box_d <= 0.85 {
                    1.0
                } else {
                    let f = ((1.22 - box_d) / 0.37).clamp(0.0, 1.0);
                    if rng.next_f32() > f * 0.85 + 0.12 {
                        continue;
                    }
                    f * f
                };
                let catch = ((paper_h + grain_jitter - peak_cut) / 0.28).clamp(0.0, 1.0);
                if catch <= 1e-4 {
                    continue;
                }
                let a = (catch * edge_fall * stroke.amount * 0.42).clamp(0.0, 0.85);
                let col = jitter_colour(
                    stroke.colour,
                    rng.signed() * 0.05,
                    rng.signed() * 0.02,
                    0.0,
                );
                let dust_h = a * 0.000_08;
                canvas.layers[layer_idx].deposit(px as u32, py as u32, col, a, a, rough, dust_h);
            }
        }
    }
}

/// Soft atomized airbrush mist with fine droplet speckle and smooth gradual pass buildup.
fn paint_airbrush(canvas: &mut PaintCanvas, layer_name: &str, stroke: &BrushStroke) {
    let mut rng = Rng::new(stroke.seed);
    let size = stroke.size_px.max(3.0);
    let step_px = (size * 0.14).clamp(1.5, 8.0);
    let steps = resample_stroke(&stroke.points, step_px);
    if steps.is_empty() {
        return;
    }

    let layer_idx = canvas.ensure_layer(layer_name);
    let rough = stroke.kind.dry_roughness(stroke.wet);
    let w = canvas.width as i32;
    let h = canvas.height as i32;

    for step in &steps {
        let p = (step.pressure * stroke.pressure).clamp(0.05, 1.2);
        let rad = size * 0.55 * (0.75 + 0.35 * p);
        let r_ceil = rad.ceil() as i32;
        let cx = step.x.round() as i32;
        let cy = step.y.round() as i32;
        let x0 = (cx - r_ceil).max(0);
        let x1 = (cx + r_ceil).min(w - 1);
        let y0 = (cy - r_ceil).max(0);
        let y1 = (cy + r_ceil).min(h - 1);
        let inv_r2 = 1.0 / (rad * rad).max(1.0);

        for py in y0..=y1 {
            let dy = py as f32 - step.y;
            let dy2 = dy * dy;
            for px in x0..=x1 {
                let dx = px as f32 - step.x;
                let r2 = (dx * dx + dy2) * inv_r2;
                if r2 >= 1.0 {
                    continue;
                }
                // Conical atomized mist profile with crisp fine spray droplet speckle at the outer halo.
                let bell = (-r2 * 2.8).exp() * (1.0 - r2);
                let mist = if r2 > 0.38 {
                    // Outer spray halo breaks into fine atomized droplets!
                    let drop_prob = (1.0 - r2) * 1.45;
                    if rng.next_f32() > drop_prob {
                        continue;
                    }
                    0.55 + 0.95 * rng.next_f32()
                } else {
                    0.82 + 0.36 * rng.next_f32() * (0.5 + stroke.wild)
                };
                let a = (bell * mist * stroke.amount * p * 0.22).clamp(0.0, 0.45);
                if a <= 1e-5 {
                    continue;
                }
                canvas.layers[layer_idx].deposit(px as u32, py as u32, stroke.colour, a, a, rough, 0.0);
            }
        }
    }
}

/// Soft kneaded/bristle eraser smoothly lifting paint, cover, and relief.
fn paint_eraser(canvas: &mut PaintCanvas, layer_name: &str, stroke: &BrushStroke) {
    let size = stroke.size_px.max(2.0);
    let step_px = (size * 0.12).clamp(1.0, 6.0);
    let steps = resample_stroke(&stroke.points, step_px);
    if steps.is_empty() {
        return;
    }
    let layer_idx = canvas.ensure_layer(layer_name);
    let w = canvas.width as i32;
    let h = canvas.height as i32;

    for step in &steps {
        let p = (step.pressure * stroke.pressure).clamp(0.05, 1.2);
        let rad = size * 0.5 * (0.6 + 0.4 * p);
        let r_ceil = rad.ceil() as i32;
        let cx = step.x.round() as i32;
        let cy = step.y.round() as i32;
        let x0 = (cx - r_ceil).max(0);
        let x1 = (cx + r_ceil).min(w - 1);
        let y0 = (cy - r_ceil).max(0);
        let y1 = (cy + r_ceil).min(h - 1);
        let inv_r2 = 1.0 / (rad * rad).max(1.0);

        for py in y0..=y1 {
            let dy = py as f32 - step.y;
            let dy2 = dy * dy;
            for px in x0..=x1 {
                let dx = px as f32 - step.x;
                let r2 = (dx * dx + dy2) * inv_r2;
                if r2 >= 1.0 {
                    continue;
                }
                let fall = (1.0 - r2).powi(2);
                let s = (fall * stroke.amount * p * 0.45).clamp(0.0, 0.95);
                canvas.layers[layer_idx].erase(px as u32, py as u32, s);
            }
        }
    }
}

/// Lightweight translucent glaze fallback (full shallow-water simulation lives in `watercolour.rs`).
fn paint_watercolour_fallback(canvas: &mut PaintCanvas, layer_name: &str, stroke: &BrushStroke) {
    let size = stroke.size_px.max(3.0);
    let step_px = (size * 0.12).clamp(1.0, 6.0);
    let steps = resample_stroke(&stroke.points, step_px);
    let layer_idx = canvas.ensure_layer(layer_name);
    let rough = stroke.kind.dry_roughness(stroke.wet);
    let w = canvas.width as i32;
    let h = canvas.height as i32;

    for step in &steps {
        let p = (step.pressure * stroke.pressure).clamp(0.05, 1.2);
        let rad = size * 0.52 * (0.65 + 0.45 * p);
        let r_ceil = rad.ceil() as i32;
        let cx = step.x.round() as i32;
        let cy = step.y.round() as i32;
        let x0 = (cx - r_ceil).max(0);
        let x1 = (cx + r_ceil).min(w - 1);
        let y0 = (cy - r_ceil).max(0);
        let y1 = (cy + r_ceil).min(h - 1);
        let inv_r2 = 1.0 / (rad * rad).max(1.0);

        for py in y0..=y1 {
            let dy = py as f32 - step.y;
            let dy2 = dy * dy;
            for px in x0..=x1 {
                let dx = px as f32 - step.x;
                let r2 = (dx * dx + dy2) * inv_r2;
                if r2 >= 1.0 {
                    continue;
                }
                let cap = canvas.paper.capacity_at(px as u32, py as u32);
                let edge_boost = 0.72 + 0.55 * r2.powi(2);
                let s = ((1.0 - r2).sqrt() * edge_boost * (0.55 + 0.45 * cap) * stroke.amount * 0.12)
                    .clamp(0.0, 0.45);
                if stroke.kind == BrushKind::Lift {
                    canvas.layers[layer_idx].erase(px as u32, py as u32, s * 1.4);
                } else {
                    canvas.layers[layer_idx].deposit_glaze(px as u32, py as u32, stroke.colour, s, rough);
                }
            }
        }
    }
}
