//! Composition constraints for procedural landscapes (Gain et al. 2009 / Génevaux et al. 2013):
//!
//! Lets geomorphological formulas OBEY the author's silhouette, focus, path of the eye, and
//! calm resting spaces:
//! - [`apply_skyline`]: sculpts a drawn 3D ridge/skyline polyline `(x, y, z)` and records pin
//!   weights so subsequent uplift, erosion, and weathering respect the silhouette.
//! - [`enforce_skyline`]: gently re-locks pinned skyline crests after erosion while keeping
//!   organic carved flanks and gullies intact.
//! - [`apply_compose_mask`]: carves calm resting foreground basins, amplifies focal detail zones,
//!   or shapes big/mid/small compositional masses.
//! - [`measure_skyline_error`]: verifies exact max & RMS elevation error along every skyline line.

use crate::land::height::{DualHeightField, HeightGrid, multi_noise, smoothstep};
use crate::land::spec::{BlendMode, ComposeMaskKind, LandSpec, LayerSpec, NoiseMode};
use rayon::prelude::*;

#[inline]
fn blend_val(cur: f32, val: f32, mode: BlendMode) -> f32 {
    match mode {
        BlendMode::Add => cur + val,
        BlendMode::Sub => cur - val,
        BlendMode::Mul => cur * val,
        BlendMode::Max => cur.max(val),
        BlendMode::Min => cur.min(val),
        BlendMode::Replace => val,
    }
}

/// Evaluates closest point on a 3D polyline `[x, y, z]` in the horizontal XY plane.
/// Returns `(horizontal_dist, interpolated_z, tangent_xy)`.
#[inline]
fn nearest_on_skyline(points: &[[f32; 3]], x: f32, y: f32) -> (f32, f32, [f32; 2]) {
    let mut best_d = f32::INFINITY;
    let mut best_z = points[0][2];
    let mut best_tan = [1.0f32, 0.0];
    for s in 0..points.len() - 1 {
        let a = points[s];
        let b = points[s + 1];
        let abx = b[0] - a[0];
        let aby = b[1] - a[1];
        let len2 = abx * abx + aby * aby;
        let t = if len2 > 1e-8 {
            (((x - a[0]) * abx + (y - a[1]) * aby) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let px = a[0] + abx * t;
        let py = a[1] + aby * t;
        let d = ((x - px).powi(2) + (y - py).powi(2)).sqrt();
        if d < best_d {
            best_d = d;
            best_z = a[2] + (b[2] - a[2]) * t;
            let len = len2.sqrt().max(1e-6);
            best_tan = [abx / len, aby / len];
        }
    }
    (best_d, best_z, best_tan)
}

/// Applies a drawn 3D skyline / ridge-line constraint to `grid` and records pin weights
/// (`grid.skyline_pin`, `grid.skyline_weight`) so subsequent erosion/uplift respects it.
#[allow(clippy::too_many_arguments)]
pub fn apply_skyline(
    grid: &mut HeightGrid,
    points: &[[f32; 3]],
    width: f32,
    sharpness: f32,
    hold: f32,
    spurs: f32,
    blend: BlendMode,
    seed: u32,
) {
    if points.len() < 2 {
        return;
    }
    let w = grid.width;
    let h = grid.height;
    let bounds = grid.bounds;
    let half_w = width.max(4.0);
    let sharp = sharpness.clamp(0.05, 1.0);
    let hold_c = hold.clamp(0.0, 1.0);
    let spur_str = spurs.clamp(0.0, 1.0);

    let rows: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = (0..h)
        .into_par_iter()
        .map(|iy| {
            let v = iy as f32 / (h - 1).max(1) as f32;
            let y = bounds[1] + v * (bounds[3] - bounds[1]);
            let mut z_out = vec![0.0f32; w];
            let mut pin_out = vec![0.0f32; w];
            let mut wt_out = vec![0.0f32; w];
            for ix in 0..w {
                let u = ix as f32 / (w - 1).max(1) as f32;
                let x = bounds[0] + u * (bounds[2] - bounds[0]);
                let (dist, target_z, _tan) = nearest_on_skyline(points, x, y);
                let cur = grid.z[iy * w + ix];
                let reach = half_w * 2.2;
                if dist >= reach {
                    z_out[ix] = cur;
                    pin_out[ix] = grid.skyline_pin[iy * w + ix];
                    wt_out[ix] = grid.skyline_weight[iy * w + ix];
                    continue;
                }
                let d_norm = (dist / reach).clamp(0.0, 1.0);
                // Crisp ridge spine falling smoothly to flanks, with organic lateral buttress spurs
                // that taper strictly to 0 right on the drawn crest (`dist == 0`) so silhouette accuracy holds!
                let core = (1.0 - smoothstep(0.0, 1.0, d_norm)).powf(0.85 + 1.35 * sharp);
                let spur_mask = smoothstep(half_w * 0.08, half_w * 0.45, dist) * (1.0 - d_norm);
                let spur_n = if spur_str > 1e-3 && spur_mask > 1e-3 {
                    let rn = multi_noise(
                        x,
                        y,
                        NoiseMode::Ridged,
                        4,
                        half_w * 0.65,
                        0.5,
                        2.1,
                        half_w * 0.18,
                        half_w * 1.1,
                        seed + 43,
                    );
                    (rn - 0.35) * spur_str * spur_mask * 0.45
                } else {
                    0.0
                };
                let ridge_z = cur + (target_z - cur) * (core + spur_n).clamp(0.0, 1.05);
                // Smoothly blend crest onto existing terrain, locking exact `target_z` right on the spine.
                let blended = blend_val(cur, ridge_z, blend);
                let crest_lock = (1.0 - smoothstep(0.0, half_w * 0.22, dist)) * hold_c;
                z_out[ix] = blended * (1.0 - crest_lock) + target_z * crest_lock;

                // Record pin weight strongest on the crest so erosion carves flanks without losing silhouette.
                let new_wt = (1.0 - smoothstep(0.0, half_w * 0.35, dist)) * hold_c;
                if new_wt > grid.skyline_weight[iy * w + ix] {
                    pin_out[ix] = target_z;
                    wt_out[ix] = new_wt;
                } else {
                    pin_out[ix] = grid.skyline_pin[iy * w + ix];
                    wt_out[ix] = grid.skyline_weight[iy * w + ix];
                }
            }
            (z_out, pin_out, wt_out)
        })
        .collect();

    for (iy, (zr, pr, wr)) in rows.into_iter().enumerate() {
        let off = iy * w;
        grid.z[off..off + w].copy_from_slice(&zr);
        grid.skyline_pin[off..off + w].copy_from_slice(&pr);
        grid.skyline_weight[off..off + w].copy_from_slice(&wr);
    }
    grid.has_skyline = true;
}

/// Re-enforces pinned skyline elevations after erosion/weathering layers so the final terrain
/// obeys the author's silhouette within tolerance while keeping eroded flanks intact.
pub fn enforce_skyline(grid: &mut HeightGrid) {
    if !grid.has_skyline {
        return;
    }
    let n = grid.width * grid.height;
    for i in 0..n {
        let wt = grid.skyline_weight[i];
        if wt > 1e-4 {
            // Smoothly pull spine back toward its pinned silhouette height; at wt == 1.0, exact lock.
            let pull = wt.powf(0.55).clamp(0.0, 1.0);
            grid.z[i] = grid.z[i] + (grid.skyline_pin[i] - grid.z[i]) * pull;
        }
    }
}

/// Applies a compositional zone mask:
/// - `Calm`: quiets terrain into a restful basin / mirror plain (records `calm_mask` to damp erosion).
/// - `Detail`: amplifies local relief/crags around a focal zone.
/// - `Mass`: lifts or shapes a broad compositional foreground/midground/background mass.
#[allow(clippy::too_many_arguments)]
pub fn apply_compose_mask(
    grid: &mut HeightGrid,
    mode: ComposeMaskKind,
    at: [f32; 2],
    radius: f32,
    falloff: f32,
    strength: f32,
    target_height: Option<f32>,
    seed: u32,
) {
    let w = grid.width;
    let h = grid.height;
    let r = radius.max(2.0);
    let fo = falloff.max(2.0);
    let str = strength.clamp(0.0, 1.0);
    let default_target = grid.sample_z(at[0], at[1]);

    match mode {
        ComposeMaskKind::Calm => {
            // Smooth existing terrain inside the calm basin toward `target_height` (or local low mean).
            let target = target_height.unwrap_or(default_target);
            for iy in 0..h {
                for ix in 0..w {
                    let [x, y] = grid.world_xy(ix, iy);
                    let d = ((x - at[0]).powi(2) + (y - at[1]).powi(2)).sqrt();
                    if d >= r + fo {
                        continue;
                    }
                    let mask = (1.0 - smoothstep(r * 0.55, r + fo, d)) * str;
                    let i = iy * w + ix;
                    grid.z[i] = grid.z[i] * (1.0 - mask) + target * mask;
                    grid.calm_mask[i] = grid.calm_mask[i].max(mask);
                }
            }
        }
        ComposeMaskKind::Detail => {
            // Boost local craggy detail around the focal mass without shifting the broad silhouette.
            let prev = grid.clone_z();
            for iy in 1..h - 1 {
                for ix in 1..w - 1 {
                    let [x, y] = grid.world_xy(ix, iy);
                    let d = ((x - at[0]).powi(2) + (y - at[1]).powi(2)).sqrt();
                    if d >= r + fo {
                        continue;
                    }
                    let mask = (1.0 - smoothstep(r * 0.45, r + fo, d)) * str;
                    let i = iy * w + ix;
                    let avg = 0.25 * (prev[i - 1] + prev[i + 1] + prev[i - w] + prev[i + w]);
                    let hf_detail = prev[i] - avg;
                    let micro = multi_noise(
                        x,
                        y,
                        NoiseMode::Ridged,
                        4,
                        (r * 0.28).max(4.0),
                        0.52,
                        2.1,
                        r * 0.08,
                        r * 0.5,
                        seed + 71,
                    );
                    grid.z[i] += mask * (hf_detail * 0.75 + (micro - 0.35) * r * 0.09);
                }
            }
        }
        ComposeMaskKind::Mass => {
            let peak = target_height.unwrap_or(default_target + r * 0.35);
            for iy in 0..h {
                for ix in 0..w {
                    let [x, y] = grid.world_xy(ix, iy);
                    let d = ((x - at[0]).powi(2) + (y - at[1]).powi(2)).sqrt();
                    if d >= r + fo {
                        continue;
                    }
                    let env = (1.0 - smoothstep(0.0, r + fo, d)).powf(1.35) * str;
                    let i = iy * w + ix;
                    grid.z[i] = grid.z[i].max(peak * env) * 0.7 + (grid.z[i] + (peak - grid.z[i]) * env) * 0.3;
                }
            }
        }
    }
}

/// Measures exact maximum and RMS elevation error (in metres) along all `LayerSpec::Skyline`
/// polylines against the final [`DualHeightField`]. Returns `None` if no skyline layer exists.
pub fn measure_skyline_error(spec: &LandSpec, hf: &DualHeightField) -> Option<(f32, f32)> {
    let mut max_err = 0.0f32;
    let mut sum_sq = 0.0f64;
    let mut count = 0usize;

    for layer in &spec.layers {
        if let LayerSpec::Skyline { points, .. } = layer {
            if points.len() < 2 {
                continue;
            }
            for seg in 0..points.len() - 1 {
                let a = points[seg];
                let b = points[seg + 1];
                let samples = 16usize;
                for k in 0..=samples {
                    let t = k as f32 / samples as f32;
                    let x = a[0] + (b[0] - a[0]) * t;
                    let y = a[1] + (b[1] - a[1]) * t;
                    let target_z = a[2] + (b[2] - a[2]) * t;
                    let actual_z = hf.height_at(x, y);
                    let err = (actual_z - target_z).abs();
                    max_err = max_err.max(err);
                    sum_sq += (err as f64) * (err as f64);
                    count += 1;
                }
            }
        }
    }

    if count == 0 {
        None
    } else {
        Some((max_err, (sum_sq / count as f64).sqrt() as f32))
    }
}
