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
    /// Local speed proxy (higher = faster).
    speed: f32,
}

/// Builds a natural tapered stroke polyline from 2D points `(x, y)` in pixel coordinates,
/// giving every stroke a clear entry, pressure swell, and tapered release.
pub fn build_natural_path(pts: &[[f32; 2]], base_pressure: f32) -> Vec<StrokePoint> {
    if pts.is_empty() {
        return Vec::new();
    }
    if pts.len() == 1 {
        return vec![StrokePoint {
            x: pts[0][0],
            y: pts[0][1],
            pressure: base_pressure.clamp(0.1, 1.0),
        }];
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
            // Realistic painter stroke envelope: crisp entry ramp (0..0.10), full body, graceful taper tail (0.72..1.0).
            let entry = (u / 0.10).clamp(0.0, 1.0);
            let entry_curve = 0.42 + 0.58 * (entry * entry * (3.0 - 2.0 * entry));
            let tail = ((1.0 - u) / 0.28).clamp(0.0, 1.0);
            let tail_curve = tail.powf(0.75);
            let swell = 1.0 + 0.08 * (u * std::f32::consts::PI).sin();
            let p_val = (base_pressure * entry_curve * tail_curve * swell).clamp(0.05, 1.0);
            StrokePoint {
                x: p[0],
                y: p[1],
                pressure: p_val,
            }
        })
        .collect()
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
            speed: 0.5,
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
            dense.push(StrokePoint { x, y, pressure: pr });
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
            speed: 0.5,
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
        // Speed rises cleanly in the middle and slows at entry/exit.
        let speed = (0.35 + 0.65 * (t * std::f32::consts::PI).sin()).clamp(0.2, 1.2);
        steps.push(ResampledStep {
            x,
            y,
            tx: 1.0,
            ty: 0.0,
            pressure,
            t,
            ds,
            speed,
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

/// Paints a brush stroke onto `layer_name` of `canvas`.
pub fn paint_stroke(canvas: &mut PaintCanvas, layer_name: &str, stroke: &BrushStroke) {
    if stroke.points.is_empty() || stroke.size_px <= 0.25 {
        return;
    }
    match stroke.kind {
        BrushKind::Chalk => paint_chalk(canvas, layer_name, stroke),
        BrushKind::Airbrush => paint_airbrush(canvas, layer_name, stroke),
        BrushKind::Eraser => paint_eraser(canvas, layer_name, stroke),
        BrushKind::Ink => paint_ink(canvas, layer_name, stroke),
        BrushKind::Bristle
        | BrushKind::Dry
        | BrushKind::Gouache
        | BrushKind::Oil
        | BrushKind::Smear => paint_bristle_media(canvas, layer_name, stroke),
        BrushKind::Watercolour | BrushKind::Lift => {
            // Dispatched to the full shallow-water simulator in watercolour.rs (Slice 2);
            // fall back cleanly to translucent wash here if called through brush directly.
            paint_watercolour_fallback(canvas, layer_name, stroke);
        }
    }
}

/// Multi-bristle physical simulation for Bristle, Dry, Gouache, Oil (Impasto), and Smear.
fn paint_bristle_media(canvas: &mut PaintCanvas, layer_name: &str, stroke: &BrushStroke) {
    let mut rng = Rng::new(stroke.seed);
    let size = stroke.size_px.max(2.0);
    let step_px = match stroke.kind {
        BrushKind::Oil | BrushKind::Gouache => (size * 0.042).clamp(0.55, 2.4),
        _ => (size * 0.068).clamp(0.70, 3.8),
    };
    let steps = resample_stroke(&stroke.points, step_px);
    if steps.is_empty() {
        return;
    }

    let layer_idx = canvas.ensure_layer(layer_name);
    let rough = stroke.kind.dry_roughness(stroke.wet);

    // Choose bristle tuft geometry and physics per medium.
    let (bristle_count, flat_aspect, base_depletion, pickup_rate, relief_scale_m, tooth_sens, load_init) =
        match stroke.kind {
            BrushKind::Bristle => (
                ((size * 0.95) as usize).clamp(24, 96),
                0.34f32,
                0.085f32,
                0.18 * stroke.wet,
                0.000_25f32,
                0.55f32,
                0.96f32,
            ),
            BrushKind::Dry => (
                ((size * 1.10) as usize).clamp(36, 120),
                0.28,
                0.042,
                0.04,
                0.000_14,
                0.76,
                0.86,
            ),
            BrushKind::Gouache => (
                ((size * 0.85) as usize).clamp(28, 84),
                0.22, // flat chisel gouache brush
                0.042,
                0.14 * stroke.wet,
                0.000_32,
                0.25,
                1.0,
            ),
            BrushKind::Oil => (
                ((size * 0.90) as usize).clamp(26, 88),
                0.24, // hog-bristle flat/filbert
                0.055,
                0.38 + 0.35 * stroke.wet, // strong wet pickup & chromatic streaking
                0.002_60,                 // rich 2-3 mm impasto ridges catching light!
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

    // Initialize individual bristles across the ferrule footprint.
    let mut bristles = Vec::with_capacity(bristle_count);
    for b in 0..bristle_count {
        let frac = (b as f32 + 0.5) / bristle_count as f32;
        // Stratified across ferrule width so striations are rich and evenly distributed without clumps.
        let u = (frac * 2.0 - 1.0 + rng.signed() * (0.9 / bristle_count as f32)).clamp(-1.0, 1.0);
        // Oval/filbert thickness profile: thicker in the middle, tapered toward the side edges.
        let max_v = (1.0 - u * u * 0.72).max(0.18).sqrt() * flat_aspect;
        let v = rng.signed() * max_v;
        let edge_dist = u.abs();
        let max_r = (size * 0.16).max(0.95);
        let radius = (size / (bristle_count as f32).powf(0.62) * rng.range(0.75, 1.38)).clamp(0.65, max_r);
        let lift_threshold = match stroke.kind {
            BrushKind::Gouache => edge_dist * 0.28 + rng.range(0.0, 0.16),
            BrushKind::Dry => edge_dist * 0.34 + rng.range(0.0, 0.32),
            _ => edge_dist * 0.36 + rng.range(0.0, 0.28),
        };
        let load = (load_init * rng.range(0.68, 1.15) * (1.0 - edge_dist * 0.28)).clamp(0.0, 1.0);
        let depletion_rate = base_depletion * rng.range(0.55, 1.65) * (1.0 + edge_dist * 0.55);
        // Outer bristles pile up impasto paint at the sides; interior bristles alternate ridge & furrow!
        let ridge = if edge_dist > 0.78 {
            rng.range(0.65, 1.25)
        } else if b % 2 == 0 {
            rng.range(0.25, 0.85)
        } else {
            -rng.range(0.15, 0.55)
        };
        let bristle_rgb = jitter_colour(
            stroke.colour,
            rng.signed() * (0.04 + 0.08 * stroke.wild),
            rng.signed() * (0.025 + 0.05 * stroke.wild),
            rng.signed() * (0.015 + 0.03 * stroke.wild),
        );
        bristles.push(Bristle {
            u,
            v,
            radius,
            lift_threshold,
            load,
            depletion_rate,
            ridge,
            carried_rgb: bristle_rgb,
            carried_alpha: if stroke.kind == BrushKind::Smear { 0.0 } else { 1.0 },
            phase: rng.range(0.0, std::f32::consts::TAU),
        });
    }

    let w = canvas.width as i32;
    let h = canvas.height as i32;
    let is_smear = stroke.kind == BrushKind::Smear;
    let is_oil = stroke.kind == BrushKind::Oil;
    let is_gouache = stroke.kind == BrushKind::Gouache;

    for (step_idx, step) in steps.iter().enumerate() {
        let p = (step.pressure * stroke.pressure).clamp(0.03, 1.25);
        let nx = -step.ty;
        let ny = step.tx;

        // Subtle organic wrist drift controlled by `wild`.
        let wobble = (step.t * 14.0 + stroke.seed as f32 * 0.01).sin() * stroke.wild * size * 0.04;
        // Splay widens under heavier pressure and narrows smoothly at entry/tail.
        let half_w = size * 0.5 * (0.38 + 0.62 * p.powf(0.75)) * (1.0 + stroke.wild * 0.14);
        let half_l = size * 0.5 * (0.65 + 0.35 * p);
        let dist_diam = step.ds / size.max(1.0);

        for br in &mut bristles {
            // Skip lifted bristles on light pressure / tapered tails.
            if p < br.lift_threshold * 0.72 {
                continue;
            }
            let contact = ((p - br.lift_threshold * 0.60) / 0.40).clamp(0.0, 1.0);
            if !is_smear && br.load <= 0.015 {
                continue;
            }

            // Slight per-bristle organic separation as it runs drier.
            let dry_splay = (1.0 - br.load) * stroke.wild * 0.12 * (step.t * 19.0 + br.phase).sin();
            let bx = step.x + nx * (br.u * half_w + wobble + dry_splay * size) + step.tx * (br.v * half_l);
            let by = step.y + ny * (br.u * half_w + wobble + dry_splay * size) + step.ty * (br.v * half_l);

            let cx = bx.round() as i32;
            let cy = by.round() as i32;
            if cx < -((br.radius + 2.0) as i32)
                || cx >= w + (br.radius + 2.0) as i32
                || cy < -((br.radius + 2.0) as i32)
                || cy >= h + (br.radius + 2.0) as i32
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
                    // On step 0 of smear, load directly from underlying paint!
                    let mix_t = if is_smear && br.carried_alpha < 0.05 {
                        0.92
                    } else {
                        (pickup_rate * under_a * (if is_smear { 0.45 } else { 0.22 })).clamp(0.0, 0.85)
                    };
                    if br.carried_alpha < 0.05 {
                        br.carried_rgb = under_rgb;
                        br.carried_alpha = under_a;
                    } else {
                        // True 7-band Kubelka-Munk wet mixing when bristles pick up wet colour on the canvas!
                        // Yellow oil dragged over blue oil mixes optically into lively green instead of muddy grey.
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

            let rad = (br.radius * (0.65 + 0.45 * contact)).max(0.75);
            let r_ceil = rad.ceil() as i32 + 1;
            let x0 = (cx - r_ceil).max(0);
            let x1 = (cx + r_ceil).min(w - 1);
            let y0 = (cy - r_ceil).max(0);
            let y1 = (cy + r_ceil).min(h - 1);

            let eff_load = if is_smear {
                br.carried_alpha * stroke.amount
            } else {
                br.load * stroke.amount
            };
            // Dryness threshold against paper tooth: loaded wet brush fills valleys; dry brush only grazes peaks!
            let tooth_cut = (1.0 - eff_load * (0.82 + 0.35 * contact) - stroke.wet * 0.25) * tooth_sens;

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
                    // Smooth bristle cross-section profile (harder edge for gouache/oil, softer for bristle).
                    let core = (1.0 - d2).powf(if is_gouache || is_oil { 0.85 } else { 1.35 });
                    let paper_h = canvas.paper.elevation_at(px as u32, py as u32);

                    // Paper tooth interaction: dry paint skips valleys and clings to peaks.
                    let tooth_transfer = if tooth_cut <= 0.02 {
                        (0.84 + 0.16 * paper_h).clamp(0.0, 1.0)
                    } else {
                        ((paper_h - tooth_cut) / (0.48 - 0.18 * stroke.wet).max(0.12)).clamp(0.0, 1.0)
                    };
                    if tooth_transfer <= 1e-4 {
                        continue;
                    }

                    let alpha_step = if is_gouache {
                        (core * tooth_transfer * contact * eff_load * 0.68).clamp(0.0, 0.96)
                    } else if is_oil {
                        (core * tooth_transfer * contact * eff_load * 0.54).clamp(0.0, 0.92)
                    } else if is_smear {
                        (core * tooth_transfer * contact * eff_load * 0.28).clamp(0.0, 0.60)
                    } else {
                        (core * tooth_transfer * contact * eff_load * 0.42).clamp(0.0, 0.85)
                    };

                    // Impasto relief height: raised bristle ridges and slight furrow plowing in thick oil/gouache.
                    let delta_h = if relief_scale_m > 0.0 {
                        let ridge_sign = br.ridge * end_dollop;
                        // Dampen relief slightly on repeated steps so it plateaus at realistic paint thickness.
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

            // Deplete paint along the stroke (outer & drier bristles run out first!).
            if !is_smear && step_idx > 0 {
                let wet_hold = (1.0 - stroke.wet * 0.45).clamp(0.35, 1.0);
                br.load = (br.load - br.depletion_rate * dist_diam * wet_hold * (0.7 + 0.5 * contact))
                    .max(0.0);
            }
        }
    }
}

/// Pointed sumi-e / calligraphy ink brush: crisp angled entry, speed-sensitive weight,
/// subtle fibrous capillary bleed, and flying-white (*kasure*) dry hair splitting at the tail.
fn paint_ink(canvas: &mut PaintCanvas, layer_name: &str, stroke: &BrushStroke) {
    let mut rng = Rng::new(stroke.seed);
    let size = stroke.size_px.max(1.5);
    let step_px = (size * 0.06).clamp(0.5, 3.0);
    let steps = resample_stroke(&stroke.points, step_px);
    if steps.is_empty() {
        return;
    }

    let layer_idx = canvas.ensure_layer(layer_name);
    let rough = stroke.kind.dry_roughness(stroke.wet);
    let w = canvas.width as i32;
    let h = canvas.height as i32;

    // Fine pointed hair bundle: dense calligraphic core + splitting filaments for flying-white (*kasure*) tails.
    let hair_count = ((size * 0.85) as usize).clamp(18, 64);
    let mut hairs: Vec<(f32, f32, f32)> = Vec::with_capacity(hair_count);
    for i in 0..hair_count {
        let u = (i as f32 + 0.5) / hair_count as f32 * 2.0 - 1.0;
        let load = (1.0 - u.abs() * 0.42) * rng.range(0.55, 1.15);
        let phase = rng.range(0.0, std::f32::consts::TAU);
        hairs.push((u, load.clamp(0.12, 1.0), phase));
    }

    let mut ink_load = (0.92 + 0.08 * stroke.wet).clamp(0.35, 1.0);

    for step in &steps {
        let p = (step.pressure * stroke.pressure).clamp(0.04, 1.2);
        // Calligraphic speed & pressure dynamics: crisp swelling body, slender fast arcs, razor-pointed exit.
        let speed_narrow = (1.22 - 0.48 * step.speed).clamp(0.52, 1.22);
        let half_w = (size * 0.55 * (0.10 + 0.90 * p.powf(1.08)) * speed_narrow).max(0.75);
        let nx = -step.ty;
        let ny = step.tx;

        // Flying-white (*kasure*) splits the brush hairs naturally on fast curves and as ink depletes!
        let split_factor = (((1.0 - ink_load) * 1.45) + (step.t.powi(2) * 0.45) + step.speed * 0.28 * stroke.wild)
            .clamp(0.0, 1.0);
        let r_ceil = (half_w + 3.0).ceil() as i32;
        let cx = step.x.round() as i32;
        let cy = step.y.round() as i32;
        let x0 = (cx - r_ceil).max(0);
        let x1 = (cx + r_ceil).min(w - 1);
        let y0 = (cy - r_ceil).max(0);
        let y1 = (cy + r_ceil).min(h - 1);

        for py in y0..=y1 {
            let dy = py as f32 - step.y;
            for px in x0..=x1 {
                let dx = px as f32 - step.x;
                // Slightly oblique calligraphic nib / pointed brush footprint.
                let along = dx * step.tx + dy * step.ty;
                let across = dx * nx + dy * ny;
                let norm_u = across / half_w.max(0.5);
                let norm_v = along / (half_w * 0.52).max(0.5);
                let r2 = norm_u * norm_u + norm_v * norm_v;
                if r2 >= 1.45 {
                    continue;
                }

                let paper_h = canvas.paper.elevation_at(px as u32, py as u32);
                let paper_cap = canvas.paper.capacity_at(px as u32, py as u32);
                let fib = canvas.paper.fibre[(py as usize) * (canvas.width as usize) + (px as usize)];

                // Crisp sumi-e edge: ink stays razor-sharp (never blurry airbrush!) with tiny fibre hairs!
                let fib_align = (dx * fib[0] + dy * fib[1]).abs() / half_w.max(1.0);
                let bleed_reach = 0.96 + (0.04 + stroke.wet * 0.14) * paper_cap * fib_align * fib_align;
                if r2 >= bleed_reach * bleed_reach {
                    continue;
                }

                let edge_alpha = if r2 <= 0.88 {
                    1.0
                } else {
                    let t = ((r2.sqrt() - 0.93) / (bleed_reach - 0.93).max(0.03)).clamp(0.0, 1.0);
                    1.0 - t * t * (3.0 - 2.0 * t)
                };

                // Sharp high-contrast flying-white (*kasure*) dry-hair streaks on fast curves & tail!
                let kasure = if split_factor > 0.22 {
                    let hair_pos = ((norm_u * 0.5 + 0.5) * hair_count as f32).clamp(0.0, (hair_count - 1) as f32);
                    let hair_idx = hair_pos as usize;
                    let (_, h_load, phase) = hairs[hair_idx];
                    let hair_rib = (0.5 + 0.5 * (norm_u * hair_count as f32 * 1.15 + phase).sin()).powf(0.8);
                    let dry_cut = (split_factor - 0.18) * (1.20 - h_load * 0.60);
                    let tooth_gate = ((paper_h - dry_cut * 0.78) / 0.14).clamp(0.0, 1.0);
                    let crisp_hair = ((hair_rib * tooth_gate - 0.28) / 0.22).clamp(0.0, 1.0);
                    let split_w = (split_factor * (0.45 + 0.55 * norm_u.abs())).clamp(0.0, 0.96);
                    ((1.0 - split_w) + split_w * crisp_hair).clamp(0.0, 1.0)
                } else {
                    1.0
                };

                let a = (edge_alpha * kasure * stroke.amount * (0.82 + 0.18 * ink_load)).clamp(0.0, 0.98);
                if a <= 1e-4 {
                    continue;
                }
                canvas.layers[layer_idx].deposit(
                    px as u32,
                    py as u32,
                    stroke.colour,
                    a,
                    a,
                    rough,
                    0.0,
                );
            }
        }

        // Ink depletes along long strokes so fast tails naturally show expressive dry-hair *kasure*!
        let dist_diam = step.ds / size.max(1.0);
        let dry_rate = 0.058 * (1.42 - stroke.wet * 0.72);
        ink_load = (ink_load - dry_rate * dist_diam).max(0.14);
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
