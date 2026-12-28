//! Human motor kinematics for single brush gestures.
//!
//! Models a brush stroke as one natural swing of arm, wrist, or fingers rather than jitter on a
//! straight line:
//! - **Sigma-lognormal velocity profile**: asymmetric bell peaking early (30–44% arc)
//!   with a long graceful deceleration/lift-off tail.
//! - **Two-thirds power law**: speed slows in tight curvature ($v \propto \kappa^{-1/3}$)
//!   and accelerates on flat stretches.
//! - **Pressure, width, and ink-load coupling**: slanted landing heel with rich ink seat, narrower
//!   drier fast mid-sweep, and slanted feathered lift-off where bristles split.
//! - **Partial wrist turn**: brush ferrule starts at an oblique slant, turns partially toward path
//!   tangent according to medium (`Manner`), and flicks cleanly at release.

use crate::hand::Manner;
use crate::rng::Rng;
use serde::{Deserialize, Serialize};
use std::f32::consts::{PI, TAU};

/// Kinematic scale of the painter's swing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum GestureScale {
    /// Broad sweeping shoulder/arm arc (long, confident, low curvature, strong overshoot).
    Arm,
    /// Medium wrist flick/arc (expressive camber, clear landing and release).
    Wrist,
    /// Tight finger accent/mark (short, crisp, quick taper).
    Fingers,
}

/// One kinematic sample along a hand stroke.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct HandPoint {
    pub x: f32,
    pub y: f32,
    /// Brush downward pressure in `[0.04, 1.25]`.
    pub pressure: f32,
    /// Normalized tangential hand speed in `[0.15, 1.60]` (peaks on fast flat sweeps).
    pub speed: f32,
    /// Relative stroke width scale `[0.15, 1.45]` (combines pressure swell + speed narrowing).
    pub width_scale: f32,
    /// Brush ferrule/nib orientation angle in radians (perpendicular to bristle row).
    pub angle_rad: f32,
    /// Remaining ink/paint load at this point `[0.0, 1.0]`.
    pub load: f32,
    /// Bristle split / flying-white tendency `[0.0, 1.0]` (high on fast dry sweeps & exit).
    pub split: f32,
}

/// Specification for synthesizing one human gesture along a guide polyline.
#[derive(Debug, Clone)]
pub struct GestureSpec {
    /// Intended 2D guide path in pixel coordinates (2 or more points).
    pub guide: Vec<[f32; 2]>,
    pub manner: Manner,
    pub scale: GestureScale,
    /// Single looseness knob `[0.0 = exact, 1.0 = wild]`.
    pub loose: f32,
    /// Nominal brush width in pixels.
    pub size_px: f32,
    /// Initial brush load `[0.15, 1.0]`.
    pub start_load: f32,
    /// Dryness / flying-white bias `[0.0, 1.0]`.
    pub dryness: f32,
    /// Oblique landing slant offset relative to initial path tangent (radians).
    pub slant_rad: f32,
    /// How strongly ferrule tracks path tangent (`0` = fixed wrist azimuth, `1` = tangent lock).
    pub turn_follow: f32,
    /// Overshoot fraction (multiplied by `size_px`) at entry and exit.
    pub overshoot: f32,
    /// Deterministic seed.
    pub seed: u64,
}

/// Evaluates a lognormal impulse velocity profile at normalized time `u in (0, 1]`.
///
/// $v(u) = \frac{1}{u \sigma \sqrt{2\pi}} \exp\left(-\frac{(\ln u - \mu)^2}{2\sigma^2}\right)$,
/// normalized so its peak is `1.0`.
#[inline]
fn lognormal_profile(u: f32, mu: f32, sigma: f32) -> f32 {
    let t = u.clamp(1e-4, 1.0);
    // Peak of lognormal occurs at t_mode = exp(mu - sigma^2).
    let t_mode = (mu - sigma * sigma).exp().clamp(0.05, 0.95);
    let eval = |x: f32| {
        let z = (x.ln() - mu) / sigma;
        (-0.5 * z * z).exp() / x
    };
    let peak = eval(t_mode).max(1e-6);
    (eval(t) / peak).clamp(0.0, 1.0)
}

/// Wraps an angle difference into `[-PI, PI]`.
#[inline]
fn wrap_angle_diff(delta: f32) -> f32 {
    let mut d = (delta + PI).rem_euclid(TAU) - PI;
    if d < -PI {
        d += TAU;
    }
    d
}

/// Evaluates centripetal Catmull-Rom spline at `t in [0, 1]`.
#[inline]
fn catmull_rom_2d(p0: [f32; 2], p1: [f32; 2], p2: [f32; 2], p3: [f32; 2], t: f32) -> [f32; 2] {
    let t2 = t * t;
    let t3 = t2 * t;
    let eval = |a: f32, b: f32, c: f32, d: f32| {
        0.5 * ((2.0 * b)
            + (-a + c) * t
            + (2.0 * a - 5.0 * b + 4.0 * c - d) * t2
            + (-a + 3.0 * b - 3.0 * c + d) * t3)
    };
    [
        eval(p0[0], p1[0], p2[0], p3[0]),
        eval(p0[1], p1[1], p2[1], p3[1]),
    ]
}

/// Synthesizes one human brush gesture from a guide polyline.
///
/// Key human invariants enforced:
/// 1. Smooth low-frequency arc camber (arm/wrist swing) — never high-frequency "drunk" sine jitter.
/// 2. Tangential entry approach and exit overshoot/flare scaled by `loose`.
/// 3. Asymmetric sigma-lognormal velocity modulated by the two-thirds power law ($v \propto \kappa^{-1/3}$).
/// 4. Slanted landing heel, speed-coupled pressure & width, partial wrist ferrule turn, and wet→dry load.
pub fn synthesize_gesture(spec: &GestureSpec) -> Vec<HandPoint> {
    if spec.guide.is_empty() {
        return Vec::new();
    }
    if spec.guide.len() == 1 {
        let p = spec.guide[0];
        return vec![HandPoint {
            x: p[0],
            y: p[1],
            pressure: 0.9,
            speed: 0.4,
            width_scale: 1.0,
            angle_rad: spec.slant_rad,
            load: spec.start_load.clamp(0.1, 1.0),
            split: spec.dryness * 0.25,
        }];
    }

    let mut rng = Rng::new(spec.seed);
    let loose = spec.loose.clamp(0.0, 1.0);
    let size = spec.size_px.max(1.5);

    // 1. Densify the raw guide cleanly via Catmull-Rom so we have true tangent & arc length.
    let mut raw = Vec::new();
    let gn = spec.guide.len();
    for seg in 0..(gn - 1) {
        let p0 = spec.guide[seg.saturating_sub(1)];
        let p1 = spec.guide[seg];
        let p2 = spec.guide[seg + 1];
        let p3 = spec.guide[(seg + 2).min(gn - 1)];
        let chord = ((p2[0] - p1[0]).powi(2) + (p2[1] - p1[1]).powi(2)).sqrt();
        let subs = ((chord / 4.0).ceil() as usize).clamp(4, 96);
        for k in 0..subs {
            raw.push(catmull_rom_2d(p0, p1, p2, p3, k as f32 / subs as f32));
        }
    }
    raw.push(*spec.guide.last().unwrap());

    let mut raw_arc = vec![0.0f32; raw.len()];
    for i in 1..raw.len() {
        let dx = raw[i][0] - raw[i - 1][0];
        let dy = raw[i][1] - raw[i - 1][1];
        raw_arc[i] = raw_arc[i - 1] + (dx * dx + dy * dy).sqrt();
    }
    let total_raw = raw_arc.last().copied().unwrap_or(0.0).max(1.0);

    // 2. Apply smooth low-frequency human swing deformation (NOT high-frequency jitter!):
    //    - A single natural arm/wrist arc bow (0.5 cycle sine)
    //    - A subtle S-inflection on looser gestures (1.0 cycle sine)
    //    - Entry & exit tangential overshoot and slight lift-off flare (curving away naturally)
    let scale_camber = match spec.scale {
        GestureScale::Arm => 0.042,
        GestureScale::Wrist => 0.068,
        GestureScale::Fingers => 0.052,
    };
    let bow_amp = total_raw * scale_camber * (0.20 + 0.95 * loose) * rng.signed();
    let s_amp = total_raw * 0.022 * loose * rng.signed();
    // Slight angular flare at the release end (the wrist swings off tangent as it lifts!).
    let exit_flare_amp = size * (0.12 + 0.65 * loose) * rng.signed();
    let entry_flare_amp = size * (0.06 + 0.25 * loose) * rng.signed();

    // Entry and exit overshoot distances along start/end tangents.
    let over_base = spec.overshoot * size * (0.25 + 0.95 * loose);
    let over_start = over_base * rng.range(0.18, 0.55);
    let over_end = over_base * rng.range(0.45, 1.15);

    // Compute start and end tangents of raw path.
    let start_t = {
        let k = (raw.len() / 8).clamp(1, raw.len() - 1);
        let dx = raw[k][0] - raw[0][0];
        let dy = raw[k][1] - raw[0][1];
        let l = (dx * dx + dy * dy).sqrt().max(1e-5);
        [dx / l, dy / l]
    };
    let end_t = {
        let k = raw.len().saturating_sub(1 + (raw.len() / 8).max(1));
        let last = raw.len() - 1;
        let dx = raw[last][0] - raw[k][0];
        let dy = raw[last][1] - raw[k][1];
        let l = (dx * dx + dy * dy).sqrt().max(1e-5);
        [dx / l, dy / l]
    };

    // Sample uniform count of kinematic control knots (~16..48 depending on length).
    let n_out = ((total_raw / (size * 0.35).clamp(4.0, 18.0)).ceil() as usize).clamp(14, 64);
    let mut xy = Vec::with_capacity(n_out);

    // Pre-build extended path with smooth entry/exit overshoot.
    let mut extended = Vec::with_capacity(raw.len() + 2);
    if over_start > 0.5 {
        extended.push([
            raw[0][0] - start_t[0] * over_start,
            raw[0][1] - start_t[1] * over_start,
        ]);
    }
    extended.extend_from_slice(&raw);
    if over_end > 0.5 {
        let last = *raw.last().unwrap();
        extended.push([last[0] + end_t[0] * over_end, last[1] + end_t[1] * over_end]);
    }

    let mut ext_arc = vec![0.0f32; extended.len()];
    for i in 1..extended.len() {
        let dx = extended[i][0] - extended[i - 1][0];
        let dy = extended[i][1] - extended[i - 1][1];
        ext_arc[i] = ext_arc[i - 1] + (dx * dx + dy * dy).sqrt();
    }
    let total_ext = ext_arc.last().copied().unwrap_or(1.0).max(1.0);

    // Resample `extended` at `n_out` points and apply smooth low-frequency human bow & flare.
    let mut cur = 0usize;
    for i in 0..n_out {
        let u = i as f32 / (n_out - 1) as f32;
        let dist = u * total_ext;
        while cur + 1 < ext_arc.len() && ext_arc[cur + 1] < dist {
            cur += 1;
        }
        let nxt = (cur + 1).min(extended.len() - 1);
        let seg = (ext_arc[nxt] - ext_arc[cur]).max(1e-6);
        let f = ((dist - ext_arc[cur]) / seg).clamp(0.0, 1.0);
        let px = extended[cur][0] + (extended[nxt][0] - extended[cur][0]) * f;
        let py = extended[cur][1] + (extended[nxt][1] - extended[cur][1]) * f;

        // Local tangent for normal offset.
        let p_prev = extended[cur.saturating_sub(1)];
        let p_next = extended[(nxt + 1).min(extended.len() - 1)];
        let tdx = p_next[0] - p_prev[0];
        let tdy = p_next[1] - p_prev[1];
        let tl = (tdx * tdx + tdy * tdy).sqrt().max(1e-5);
        let nx = -tdy / tl;
        let ny = tdx / tl;

        // Smooth human arm/wrist deflection (0 at ends for bow/S, quadratic flare at entry/exit).
        let bow = bow_amp * (u * PI).sin();
        let s_inflect = s_amp * (u * TAU).sin() * (u * PI).sin();
        let entry_f = entry_flare_amp * (1.0 - u).powi(3);
        let exit_f = exit_flare_amp * u.powi(3);
        let offset = bow + s_inflect + entry_f + exit_f;
        xy.push([px + nx * offset, py + ny * offset]);
    }

    // 3. Measure smoothed tangents and local curvature kappa(i) along the deformed stroke.
    let mut tangents = vec![[1.0f32, 0.0]; n_out];
    let mut angles = vec![0.0f32; n_out];
    let mut seg_lens = vec![0.0f32; n_out];
    let mut total_len = 0.0f32;
    for i in 0..n_out {
        let a = xy[i.saturating_sub(1)];
        let b = xy[(i + 1).min(n_out - 1)];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let l = (dx * dx + dy * dy).sqrt().max(1e-5);
        tangents[i] = [dx / l, dy / l];
        angles[i] = dy.atan2(dx);
        if i > 0 {
            let sdx = xy[i][0] - xy[i - 1][0];
            let sdy = xy[i][1] - xy[i - 1][1];
            seg_lens[i] = (sdx * sdx + sdy * sdy).sqrt();
            total_len += seg_lens[i];
        }
    }
    total_len = total_len.max(1.0);

    let mut curvature = vec![0.0f32; n_out];
    for i in 1..(n_out - 1) {
        let dtheta = wrap_angle_diff(angles[i + 1] - angles[i - 1]).abs();
        let ds = (seg_lens[i] + seg_lens[i + 1]).max(1e-4);
        curvature[i] = dtheta / ds;
    }
    curvature[0] = curvature[1];
    curvature[n_out - 1] = curvature[n_out - 2];

    // 4. Sigma-lognormal velocity + two-thirds power law + pressure/width/ferrule/load coupling!
    // Lognormal parameters: asymmetric peak around u ≈ 0.34..0.44 (quick acceleration, longer glide).
    let mu = match spec.scale {
        GestureScale::Arm => rng.range(-0.68, -0.45),
        GestureScale::Wrist => rng.range(-0.78, -0.52),
        GestureScale::Fingers => rng.range(-0.85, -0.60),
    };
    let sigma = rng.range(0.46, 0.64);
    let base_velocity = match spec.manner {
        Manner::Ink => rng.range(0.95, 1.32),
        Manner::Gouache => rng.range(0.68, 0.96),
    };

    // Initial ferrule azimuth: landing slant relative to start tangent.
    let slant_jitter = rng.signed() * (0.14 + 0.35 * loose);
    let start_ferrule = angles[0] + spec.slant_rad + slant_jitter;
    let exit_twist = rng.signed() * (0.12 + 0.36 * loose);

    let mut cur_load = spec.start_load.clamp(0.12, 1.0);
    let mut out = Vec::with_capacity(n_out);
    let mut accum_s = 0.0f32;

    // Depletion rate per brush-diameter travelled.
    let base_deplete = match spec.manner {
        Manner::Ink => 0.048 + 0.075 * spec.dryness + 0.025 * loose,
        Manner::Gouache => 0.014 + 0.032 * spec.dryness,
    };

    // Slight per-stroke organic pressure personality (some strokes are heavy-start, some belly-swell).
    let belly_bias = rng.range(-0.10, 0.14);

    for i in 0..n_out {
        accum_s += seg_lens[i];
        let u = (accum_s / total_len).clamp(0.0, 1.0);

        // Sigma-lognormal base speed (peaks early, long tail).
        let v_ln = lognormal_profile(0.06 + 0.94 * u, mu, sigma);
        // Two-thirds power law: v ~ (1 + c * kappa * L)^(-1/3).
        let k_norm = (curvature[i] * total_len * 0.22).clamp(0.0, 12.0);
        let power_law = (1.0 + k_norm).powf(-1.0 / 3.0);
        // Speed starts modest at landing, surges through the flat mid-body, eases slightly or glides out.
        let speed = (base_velocity * (0.28 + 0.95 * v_ln) * power_law).clamp(0.18, 1.55);

        // Pressure profile by manner & kinematic phase:
        // - Crisp oblique landing press (u in 0..0.12)
        // - Mid-body inversely linked to speed (slower bends press heavier; fast sweeps lift lighter!)
        // - Graceful tapered lift-off (u in 0.72..1.0)
        let landing_seat = if u < 0.11 {
            let t = u / 0.11;
            match spec.manner {
                Manner::Ink => 0.72 + 0.36 * (t * PI * 0.5).sin(), // firm sumi heel press!
                Manner::Gouache => 0.88 + 0.12 * t,                // crisp flat chisel touch
            }
        } else {
            1.0
        };

        let tail_start = match spec.manner {
            Manner::Ink => 0.66 - 0.10 * loose,
            Manner::Gouache => 0.86 - 0.06 * loose,
        };
        let tail_lift = if u > tail_start {
            let t = ((u - tail_start) / (1.0 - tail_start).max(0.05)).clamp(0.0, 1.0);
            match spec.manner {
                Manner::Ink => (1.0 - t).powf(0.85).max(0.10),
                Manner::Gouache => (1.0 - t * 0.58).max(0.36), // flat brush stays broad until crisp lift!
            }
        } else {
            1.0
        };

        let speed_pressure = (1.14 - 0.30 * (speed - 0.65)).clamp(0.58, 1.22);
        let swell = 1.0 + belly_bias * (u * PI).sin();
        let pressure = (landing_seat * tail_lift * speed_pressure * swell).clamp(0.06, 1.25);

        // Width scale: sumi ink varies dramatically with pressure & speed; gouache stays bold & flat.
        let width_scale = match spec.manner {
            Manner::Ink => {
                let sp_thin = (1.18 - 0.32 * speed).clamp(0.62, 1.18);
                (0.22 + 0.86 * pressure.powf(0.92)) * sp_thin
            }
            Manner::Gouache => 0.78 + 0.26 * pressure,
        }
        .clamp(0.16, 1.42);

        // Ferrule orientation: interpolate between fixed wrist azimuth and tangent + slant.
        let target_follow = angles[i] + spec.slant_rad * (1.0 - 0.35 * u) + exit_twist * u * u;
        let d_ang = wrap_angle_diff(target_follow - start_ferrule);
        let angle_rad = start_ferrule + d_ang * spec.turn_follow;

        // Deplete ink/paint along the stroke (faster speed & heavier pressure deplete faster!).
        if i > 0 {
            let diam_step = seg_lens[i] / size;
            cur_load = (cur_load - base_deplete * diam_step * (0.65 + 0.55 * speed)).max(0.06);
        }

        // Bristle splitting (*feibai*): surges when brush runs fast, dries out, or lifts off at the tail!
        let tail_split = if u > 0.60 {
            ((u - 0.60) / 0.40).powf(1.35)
        } else {
            0.0
        };
        let dry_term = (1.0 - cur_load).clamp(0.0, 1.0);
        let speed_term = ((speed - 0.68) * 0.95).clamp(0.0, 0.75);
        let split = match spec.manner {
            Manner::Ink => {
                (spec.dryness * 0.65 + dry_term * 0.90 + tail_split * (0.45 + 0.45 * loose) + speed_term * 0.55)
                    .clamp(0.0, 1.0)
            }
            Manner::Gouache => (spec.dryness * 0.35 + dry_term * 0.45 + tail_split * 0.38).clamp(0.0, 0.72),
        };

        out.push(HandPoint {
            x: xy[i][0],
            y: xy[i][1],
            pressure,
            speed,
            width_scale,
            angle_rad,
            load: cur_load,
            split,
        });
    }

    out
}
