//! Coarse-to-fine **by-error** painterly overpainting over a rendered engine look frame.
//!
//! 1. Starts from an object- and depth-masked softened ground of the engine look frame.
//! 2. Computes multi-scale diffused structure-tensor flow (`rad_macro = w / 9`) so strokes on broad
//!    smooth slopes sweep long along the slope and crest rather than breaking into square patches.
//! 3. Keeps outer silhouettes of big dark planes razor-clean (`sil_dist` stops strokes before outer
//!    sky/depth edges; fine roughness only appears inside forms where light meets dark).
//! 4. Renders through the unified physical material engine (`rendom_brush::follow::render_stone_plan`).

use crate::colour::srgb_to_linear;
use crate::follow::{MaterialConfig, PlanPoint, PlanStroke, STONE_PLAN_SCHEMA, StonePlan, render_stone_plan};
use crate::hand::kinematics::{GestureScale, GestureSpec, synthesize_gesture};
use crate::hand::Manner;
use crate::paper::PaperKind;
use crate::rng::Rng;
use crate::stamp::load_stamp_png;
use rendom_core::{Error, Failure};
use serde::{Deserialize, Serialize};
use std::f32::consts::PI;
use std::path::Path;

/// Input buffers for by-error overpainting over a look frame.
#[derive(Debug, Clone)]
pub struct OverpaintBuffers {
    pub width: u32,
    pub height: u32,
    pub look_lin: Vec<[f32; 3]>,
    pub look_rgba: Vec<u8>,
    pub obj_ids: Option<Vec<u32>>,
    pub depth: Option<Vec<f32>>,
}

impl OverpaintBuffers {
    /// Loads `look_png` and optional capture buffers (`ids.bin`, `depth.png`) from `buffers_dir`.
    pub fn load(look_png: &Path, buffers_dir: Option<&Path>) -> Result<Self, Error> {
        let (width, height, look_rgba) = crate::read_rgba_png(look_png)?;
        if width == 0 || height == 0 {
            return Err(Error::new(
                Failure::Usage,
                "hand.overpaint_empty",
                "look frame is empty",
                "provide a non-empty PNG",
            ));
        }
        let n_px = (width as usize) * (height as usize);
        let mut look_lin = Vec::with_capacity(n_px);
        for i in 0..n_px {
            let p = i * 4;
            look_lin.push([
                srgb_to_linear(look_rgba[p]),
                srgb_to_linear(look_rgba[p + 1]),
                srgb_to_linear(look_rgba[p + 2]),
            ]);
        }

        let mut obj_ids = None;
        let mut depth = None;
        if let Some(dir) = buffers_dir {
            if let Ok(bytes) = std::fs::read(dir.join("ids.bin")) {
                if bytes.len() >= n_px * 8 {
                    let mut ids = Vec::with_capacity(n_px);
                    for i in 0..n_px {
                        let b = i * 8;
                        ids.push(u32::from_le_bytes([
                            bytes[b],
                            bytes[b + 1],
                            bytes[b + 2],
                            bytes[b + 3],
                        ]));
                    }
                    obj_ids = Some(ids);
                }
            }
            if let Ok((dw, dh, drgba)) = crate::read_rgba_png(&dir.join("depth.png")) {
                if (dw, dh) == (width, height) {
                    let mut d = Vec::with_capacity(n_px);
                    for i in 0..n_px {
                        d.push(drgba[i * 4] as f32 / 255.0);
                    }
                    depth = Some(d);
                }
            }
        }

        Ok(Self {
            width,
            height,
            look_lin,
            look_rgba,
            obj_ids,
            depth,
        })
    }
}

/// One coarse-to-fine scale round in the by-error overpaint planner.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OverpaintRound {
    pub role: String,
    pub brush_px: f32,
    pub grid_mul: f32,
    pub error_thresh: f32,
    pub len_range: [f32; 2],
    pub color_stop: f32,
    pub amount: f32,
    pub dryness: f32,
    pub max_strokes: usize,
}

/// Configuration for coarse-to-fine by-error overpainting.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OverpaintConfig {
    pub manner: Manner,
    pub rounds: Vec<OverpaintRound>,
    pub accent_count: usize,
    #[serde(default)]
    pub blown_sand_wisps: usize,
    pub loose: f32,
    pub focus_norm: Option<[f32; 2]>,
    pub seed: u64,
}

impl OverpaintConfig {
    /// Unified knob-driven configuration for `rendom shot paint auto`.
    pub fn from_knobs(
        manner: Manner,
        strokes: usize,
        loose: f32,
        focus_norm: Option<[f32; 2]>,
        wind_sand: usize,
        seed: u64,
    ) -> Self {
        let budget = strokes.clamp(80, 3000);
        let loose = loose.clamp(0.0, 1.0);
        let open_landscape = budget <= 950;
        let accents = ((budget as f32 * 0.045).round() as usize).clamp(16, 48);
        let rem = budget.saturating_sub(accents + wind_sand).max(60);
        let r0 = ((rem as f32 * if open_landscape { 0.16 } else { 0.13 }).round() as usize).max(20);
        let r1 = ((rem as f32 * 0.34).round() as usize).max(20);
        let r2 = ((rem as f32 * 0.34).round() as usize).max(20);
        let r3 = rem.saturating_sub(r0 + r1 + r2).max(16);

        let err_scale = if open_landscape { 0.60 } else { 1.0 };
        Self {
            manner,
            rounds: vec![
                OverpaintRound {
                    role: "big".into(),
                    brush_px: if open_landscape { 104.0 } else { 72.0 },
                    grid_mul: 1.06,
                    error_thresh: 0.007 * err_scale,
                    len_range: if open_landscape { [5.2, 10.6] } else { [3.4, 7.2] },
                    color_stop: if open_landscape { 0.11 } else { 0.15 },
                    amount: if open_landscape { 0.72 } else { 0.84 },
                    dryness: 0.10 + 0.08 * loose,
                    max_strokes: r0,
                },
                OverpaintRound {
                    role: "middle".into(),
                    brush_px: if open_landscape { 42.0 } else { 28.0 },
                    grid_mul: 1.08,
                    error_thresh: 0.014 * err_scale,
                    len_range: if open_landscape { [4.4, 9.0] } else { [2.8, 5.8] },
                    color_stop: if open_landscape { 0.095 } else { 0.12 },
                    amount: if open_landscape { 0.78 } else { 0.88 },
                    dryness: 0.12 + 0.10 * loose,
                    max_strokes: r1,
                },
                OverpaintRound {
                    role: "middle".into(),
                    brush_px: if open_landscape { 19.0 } else { 13.0 },
                    grid_mul: 1.12,
                    error_thresh: 0.023 * err_scale,
                    len_range: if open_landscape { [3.5, 7.2] } else { [2.4, 5.0] },
                    color_stop: if open_landscape { 0.085 } else { 0.10 },
                    amount: if open_landscape { 0.84 } else { 0.90 },
                    dryness: 0.14 + 0.10 * loose,
                    max_strokes: r2,
                },
                OverpaintRound {
                    role: "fine".into(),
                    brush_px: if open_landscape { 8.0 } else { 5.8 },
                    grid_mul: 1.16,
                    error_thresh: 0.034 * err_scale,
                    len_range: [2.4, 4.8],
                    color_stop: 0.085,
                    amount: 0.90,
                    dryness: 0.14 + 0.08 * loose,
                    max_strokes: r3,
                },
            ],
            accent_count: accents,
            blown_sand_wisps: wind_sand,
            loose,
            focus_norm,
            seed,
        }
    }
}

/// Summary statistics from a coarse-to-fine by-error overpaint run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OverpaintStats {
    pub total: usize,
    pub by_round: Vec<usize>,
    pub accents: usize,
    pub mean_error_before: f32,
    pub mean_error_after: f32,
}

/// Result of [`plan_overpaint_by_error`]: stats + unified `rendom.stone.plan/1` stroke plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OverpaintPlan {
    pub stats: OverpaintStats,
    pub shared: StonePlan,
}

#[inline]
fn lin_luma(c: [f32; 3]) -> f32 {
    0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
}

#[inline]
fn perceptual_dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    let sa = [a[0].max(0.0).sqrt(), a[1].max(0.0).sqrt(), a[2].max(0.0).sqrt()];
    let sb = [b[0].max(0.0).sqrt(), b[1].max(0.0).sqrt(), b[2].max(0.0).sqrt()];
    let dr = sa[0] - sb[0];
    let dg = sa[1] - sb[1];
    let db = sa[2] - sb[2];
    (0.30 * dr * dr + 0.59 * dg * dg + 0.11 * db * db).sqrt()
}

fn edge_aware_blur(
    src: &[[f32; 3]],
    ids: Option<&[u32]>,
    depth: Option<&[f32]>,
    w: usize,
    h: usize,
    rad: isize,
    color_sigma: f32,
) -> Vec<[f32; 3]> {
    if rad <= 0 {
        return src.to_vec();
    }
    let step = (rad / 6).max(1);
    let mut tmp = vec![[0.0f32; 3]; w * h];
    let mut out = vec![[0.0f32; 3]; w * h];
    let inv_sig2 = 1.0 / (color_sigma * color_sigma).max(1e-5);

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let i = row + x;
            let c0 = src[i];
            let id0 = ids.map(|v| v[i]);
            let d0 = depth.map(|v| v[i]);
            let mut sum = [0.0f32; 3];
            let mut wsum = 0.0f32;
            let mut dx = -rad;
            while dx <= rad {
                let xx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                let ni = row + xx;
                let same_id = id0.is_none() || id0 == ids.map(|v| v[ni]);
                let same_d = d0.map_or(true, |da| (da - depth.unwrap()[ni]).abs() < 0.05);
                if same_id && same_d {
                    let cn = src[ni];
                    let d = perceptual_dist(c0, cn);
                    let wt = (-d * d * inv_sig2).exp();
                    sum[0] += cn[0] * wt;
                    sum[1] += cn[1] * wt;
                    sum[2] += cn[2] * wt;
                    wsum += wt;
                }
                dx += step;
            }
            tmp[i] = if wsum > 1e-5 { [sum[0] / wsum, sum[1] / wsum, sum[2] / wsum] } else { c0 };
        }
    }

    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let c0 = tmp[i];
            let id0 = ids.map(|v| v[i]);
            let d0 = depth.map(|v| v[i]);
            let mut sum = [0.0f32; 3];
            let mut wsum = 0.0f32;
            let mut dy = -rad;
            while dy <= rad {
                let yy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                let ni = yy * w + x;
                let same_id = id0.is_none() || id0 == ids.map(|v| v[ni]);
                let same_d = d0.map_or(true, |da| (da - depth.unwrap()[ni]).abs() < 0.05);
                if same_id && same_d {
                    let cn = tmp[ni];
                    let d = perceptual_dist(c0, cn);
                    let wt = (-d * d * inv_sig2).exp();
                    sum[0] += cn[0] * wt;
                    sum[1] += cn[1] * wt;
                    sum[2] += cn[2] * wt;
                    wsum += wt;
                }
                dy += step;
            }
            out[i] = if wsum > 1e-5 { [sum[0] / wsum, sum[1] / wsum, sum[2] / wsum] } else { c0 };
        }
    }
    out
}

fn fast_box_blur(
    src: &[[f32; 3]],
    ids: Option<&[u32]>,
    depth: Option<&[f32]>,
    w: usize,
    h: usize,
    rad: isize,
) -> Vec<[f32; 3]> {
    if rad <= 0 {
        return src.to_vec();
    }
    let step = (rad / 6).max(1);
    let mut tmp = vec![[0.0f32; 3]; w * h];
    let mut out = vec![[0.0f32; 3]; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let i = row + x;
            let id0 = ids.map(|v| v[i]);
            let d0 = depth.map(|v| v[i]);
            let mut sum = [0.0f32; 3];
            let mut cnt = 0.0f32;
            let mut dx = -rad;
            while dx <= rad {
                let xx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                let ni = row + xx;
                let same_id = id0.is_none() || id0 == ids.map(|v| v[ni]);
                let same_d = d0.map_or(true, |da| (da - depth.unwrap()[ni]).abs() < 0.06);
                if same_id && same_d {
                    sum[0] += src[ni][0];
                    sum[1] += src[ni][1];
                    sum[2] += src[ni][2];
                    cnt += 1.0;
                }
                dx += step;
            }
            tmp[i] = if cnt > 0.0 { [sum[0] / cnt, sum[1] / cnt, sum[2] / cnt] } else { src[i] };
        }
    }
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let id0 = ids.map(|v| v[i]);
            let d0 = depth.map(|v| v[i]);
            let mut sum = [0.0f32; 3];
            let mut cnt = 0.0f32;
            let mut dy = -rad;
            while dy <= rad {
                let yy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                let ni = yy * w + x;
                let same_id = id0.is_none() || id0 == ids.map(|v| v[ni]);
                let same_d = d0.map_or(true, |da| (da - depth.unwrap()[ni]).abs() < 0.06);
                if same_id && same_d {
                    sum[0] += tmp[ni][0];
                    sum[1] += tmp[ni][1];
                    sum[2] += tmp[ni][2];
                    cnt += 1.0;
                }
                dy += step;
            }
            out[i] = if cnt > 0.0 { [sum[0] / cnt, sum[1] / cnt, sum[2] / cnt] } else { tmp[i] };
        }
    }
    out
}

/// Computes two distance fields:
/// - `edge_dist`: distance to any object ID border, depth jump, or sharp contrast step.
/// - `sil_dist`: distance strictly to outer silhouettes (sky `obj_id == 0` or steep depth cliffs)
///   so big dark planes keep clean, unchewed outer silhouettes!
fn compute_boundary_distances(
    ids: Option<&[u32]>,
    depth: Option<&[f32]>,
    target: &[[f32; 3]],
    w: usize,
    h: usize,
) -> (Vec<f32>, Vec<f32>) {
    let n_px = w * h;
    let inf = 128.0f32;
    let mut dist = vec![inf; n_px];
    let mut sil = vec![inf; n_px];

    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let i = y * w + x;
            let mut is_bound = false;
            let mut is_sil = false;
            if let Some(idb) = ids {
                let id0 = idb[i];
                for ni in [i - 1, i + 1, i - w, i + w] {
                    if idb[ni] != id0 {
                        is_bound = true;
                        if id0 == 0 || idb[ni] == 0 {
                            is_sil = true;
                        }
                    }
                }
            }
            if let Some(db) = depth {
                let d0 = db[i];
                let dd = (d0 - db[i - 1])
                    .abs()
                    .max((d0 - db[i + 1]).abs())
                    .max((d0 - db[i - w]).abs())
                    .max((d0 - db[i + w]).abs());
                if dd > 0.055 {
                    is_bound = true;
                    if dd > 0.10 {
                        is_sil = true;
                    }
                }
            }
            if !is_bound && ids.is_none() {
                let c0 = target[i];
                let dc = perceptual_dist(c0, target[i - 1])
                    .max(perceptual_dist(c0, target[i + 1]))
                    .max(perceptual_dist(c0, target[i - w]))
                    .max(perceptual_dist(c0, target[i + w]));
                if dc > 0.095 {
                    is_bound = true;
                    if dc > 0.18 {
                        is_sil = true;
                    }
                }
            }
            if is_bound {
                dist[i] = 0.0;
            }
            if is_sil {
                sil[i] = 0.0;
            }
        }
    }

    let propagate = |buf: &mut [f32]| {
        for y in 1..(h - 1) {
            for x in 1..(w - 1) {
                let i = y * w + x;
                let mut best = buf[i];
                best = best.min(buf[i - 1] + 1.0);
                best = best.min(buf[i - w] + 1.0);
                best = best.min(buf[i - w - 1] + 1.414);
                best = best.min(buf[i - w + 1] + 1.414);
                buf[i] = best;
            }
        }
        for y in (1..(h - 1)).rev() {
            for x in (1..(w - 1)).rev() {
                let i = y * w + x;
                let mut best = buf[i];
                best = best.min(buf[i + 1] + 1.0);
                best = best.min(buf[i + w] + 1.0);
                best = best.min(buf[i + w + 1] + 1.414);
                best = best.min(buf[i + w - 1] + 1.414);
                buf[i] = best;
            }
        }
    };
    propagate(&mut dist);
    propagate(&mut sil);
    (dist, sil)
}

fn compute_flow_and_salience(
    target: &[[f32; 3]],
    ids: Option<&[u32]>,
    depth: Option<&[f32]>,
    w: usize,
    h: usize,
    focus_norm: Option<[f32; 2]>,
) -> (Vec<[f32; 2]>, Vec<f32>, Vec<f32>) {
    let n_px = w * h;
    let mut jxx = vec![0.0f32; n_px];
    let mut jyy = vec![0.0f32; n_px];
    let mut jxy = vec![0.0f32; n_px];
    let mut grad_mag = vec![0.0f32; n_px];

    for y in 2..(h - 2) {
        for x in 2..(w - 2) {
            let i = y * w + x;
            let cl = target[i - 1];
            let cr = target[i + 1];
            let cu = target[i - w];
            let cd = target[i + w];
            let gx = lin_luma(cr).sqrt() - lin_luma(cl).sqrt();
            let gy = lin_luma(cd).sqrt() - lin_luma(cu).sqrt();
            let cx = perceptual_dist(cr, cl);
            let cy = perceptual_dist(cd, cu);
            let gmag = (gx * gx + gy * gy).sqrt().max(0.5 * (cx * cx + cy * cy).sqrt());
            grad_mag[i] = gmag;

            let sx = if gx >= 0.0 { cx } else { -cx };
            let sy = if gy >= 0.0 { cy } else { -cy };
            jxx[i] = sx * sx + gx * gx;
            jyy[i] = sy * sy + gy * gy;
            jxy[i] = sx * sy + gx * gy;
        }
    }

    let smooth_scalar = |buf: &[f32], rad: isize| -> Vec<f32> {
        let step = (rad / 5).max(1);
        let mut tmp = vec![0.0f32; n_px];
        let mut out = vec![0.0f32; n_px];
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let mut s = 0.0f32;
                let mut c = 0.0f32;
                let mut dx = -rad;
                while dx <= rad {
                    let xx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                    s += buf[row + xx];
                    c += 1.0;
                    dx += step;
                }
                tmp[row + x] = s / c.max(1.0);
            }
        }
        for y in 0..h {
            for x in 0..w {
                let mut s = 0.0f32;
                let mut c = 0.0f32;
                let mut dy = -rad;
                while dy <= rad {
                    let yy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                    s += tmp[yy * w + x];
                    c += 1.0;
                    dy += step;
                }
                out[y * w + x] = s / c.max(1.0);
            }
        }
        out
    };

    let rad_fine = ((w / 52) as isize).clamp(8, 22);
    let fxx = smooth_scalar(&jxx, rad_fine);
    let fyy = smooth_scalar(&jyy, rad_fine);
    let fxy = smooth_scalar(&jxy, rad_fine);

    let rad_macro = ((w / 9) as isize).clamp(32, 118);
    let mxx = smooth_scalar(&fxx, rad_macro);
    let myy = smooth_scalar(&fyy, rad_macro);
    let mxy = smooth_scalar(&fxy, rad_macro);

    let mut flow = vec![[1.0f32, 0.0]; n_px];
    for i in 0..n_px {
        if ids.map_or(false, |v| v[i] == 0) {
            flow[i] = [1.0, 0.0];
            continue;
        }
        let f_trace = fxx[i] + fyy[i];
        let m_trace = mxx[i] + myy[i];
        let fine_wt = (grad_mag[i] * 10.0).clamp(0.0, 0.80);
        let sxx_i = fxx[i] * fine_wt + mxx[i] * (1.0 - fine_wt);
        let syy_i = fyy[i] * fine_wt + myy[i] * (1.0 - fine_wt);
        let sxy_i = fxy[i] * fine_wt + mxy[i] * (1.0 - fine_wt);
        let trace = f_trace * fine_wt + m_trace * (1.0 - fine_wt);
        if trace > 1e-8 {
            let theta_grad = 0.5 * (2.0 * sxy_i).atan2(sxx_i - syy_i);
            let theta_tan = theta_grad + PI * 0.5;
            let (st, ct) = theta_tan.sin_cos();
            flow[i] = if ct < -0.15 { [-ct, -st] } else { [ct, st] };
        }
    }

    let mut raw_edge = vec![0.0f32; n_px];
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let i = y * w + x;
            let mut e = (grad_mag[i] * 7.5).clamp(0.0, 1.0);
            if let Some(id_buf) = ids {
                let id0 = id_buf[i];
                if id_buf[i - 1] != id0
                    || id_buf[i + 1] != id0
                    || id_buf[i - w] != id0
                    || id_buf[i + w] != id0
                {
                    e = 1.0;
                }
            }
            if let Some(dbuf) = depth {
                let d0 = dbuf[i];
                let dd = (d0 - dbuf[i - 1])
                    .abs()
                    .max((d0 - dbuf[i + 1]).abs())
                    .max((d0 - dbuf[i - w]).abs())
                    .max((d0 - dbuf[i + w]).abs());
                e = e.max((dd * 18.0).clamp(0.0, 1.0));
            }
            raw_edge[i] = e;
        }
    }
    let edge_halo = smooth_scalar(&raw_edge, ((w / 85) as isize).clamp(4, 12));

    let mut salience = vec![0.6f32; n_px];
    for y in 0..h {
        let ny = y as f32 / h.max(1) as f32;
        for x in 0..w {
            let nx = x as f32 / w.max(1) as f32;
            let i = y * w + x;
            let focus_boost = if let Some([fx, fy]) = focus_norm {
                let d2 = (nx - fx).powi(2) + (ny - fy).powi(2);
                0.85 * (-d2 / (2.0 * 0.16 * 0.16)).exp()
            } else {
                0.0
            };
            let is_sky = ids.map_or(false, |v| v[i] == 0);
            let base = if is_sky { 0.45 } else { 0.72 };
            salience[i] = (base + 1.35 * edge_halo[i] + focus_boost).clamp(0.45, 2.5);
        }
    }

    (flow, salience, grad_mag)
}

fn stamp_working_stroke(
    canvas: &mut [[f32; 3]],
    w: usize,
    h: usize,
    pts: &[[f32; 2]],
    radius: f32,
    colour: [f32; 3],
    alpha: f32,
) {
    if pts.len() < 2 {
        return;
    }
    let r = radius.max(1.0);
    let r_i = r.ceil() as i32;
    let r2 = r * r;
    for win in pts.windows(2) {
        let a = win[0];
        let b = win[1];
        let dist = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
        let steps = ((dist / (r * 0.45).max(1.0)).ceil() as usize).max(1);
        for k in 0..=steps {
            let t = k as f32 / steps as f32;
            let cx = a[0] + (b[0] - a[0]) * t;
            let cy = a[1] + (b[1] - a[1]) * t;
            let x0 = (cx.round() as i32 - r_i).max(0);
            let x1 = (cx.round() as i32 + r_i).min(w as i32 - 1);
            let y0 = (cy.round() as i32 - r_i).max(0);
            let y1 = (cy.round() as i32 + r_i).min(h as i32 - 1);
            for py in y0..=y1 {
                let dy = py as f32 - cy;
                let row = py as usize * w;
                for px in x0..=x1 {
                    let dx = px as f32 - cx;
                    let d2 = dx * dx + dy * dy;
                    if d2 <= r2 {
                        let edge = (1.0 - (d2 / r2).powf(2.0)).clamp(0.0, 1.0);
                        let a_eff = (alpha * (0.45 + 0.55 * edge)).clamp(0.0, 0.96);
                        let dst = &mut canvas[row + px as usize];
                        dst[0] = dst[0] * (1.0 - a_eff) + colour[0] * a_eff;
                        dst[1] = dst[1] * (1.0 - a_eff) + colour[1] * a_eff;
                        dst[2] = dst[2] * (1.0 - a_eff) + colour[2] * a_eff;
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn trace_by_error_spline(
    sx: f32,
    sy: f32,
    seed_col: [f32; 3],
    target: &[[f32; 3]],
    canvas: &[[f32; 3]],
    flow: &[[f32; 2]],
    ids: Option<&[u32]>,
    depth: Option<&[f32]>,
    edge_dist: &[f32],
    sil_dist: &[f32],
    min_edge_dist: f32,
    min_sil_dist: f32,
    w: usize,
    h: usize,
    step_px: f32,
    min_steps: usize,
    max_steps: usize,
    color_stop: f32,
) -> Vec<[f32; 2]> {
    let idx_of = |x: f32, y: f32| -> Option<usize> {
        let ix = x.round() as i32;
        let iy = y.round() as i32;
        if ix < 0 || ix >= w as i32 || iy < 0 || iy >= h as i32 {
            return None;
        }
        Some(iy as usize * w + ix as usize)
    };

    let Some(i0) = idx_of(sx, sy) else { return Vec::new() };
    if edge_dist[i0] < min_edge_dist || sil_dist[i0] < min_sil_dist {
        return Vec::new();
    }
    let id0 = ids.map(|v| v[i0]);
    let d0 = depth.map(|v| v[i0]);
    let f0 = flow[i0];

    let trace_dir = |sign: f32| -> Vec<[f32; 2]> {
        let mut pts = Vec::new();
        let mut cx = sx;
        let mut cy = sy;
        let base_dx = f0[0] * sign;
        let base_dy = f0[1] * sign;
        let mut dx = base_dx;
        let mut dy = base_dy;
        let half_max = (max_steps / 2).max(2);

        for s in 0..half_max {
            let nx = cx + dx * step_px;
            let ny = cy + dy * step_px;
            let Some(ni) = idx_of(nx, ny) else { break };
            if let (Some(a), Some(b)) = (id0, ids.map(|v| v[ni])) {
                if a != b {
                    break;
                }
            }
            if let (Some(da), Some(db)) = (d0, depth.map(|v| v[ni])) {
                if (da - db).abs() > 0.055 {
                    break;
                }
            }
            if edge_dist[ni] < min_edge_dist || sil_dist[ni] < min_sil_dist {
                break;
            }
            let tc = target[ni];
            let err_stroke = perceptual_dist(tc, seed_col);
            let err_canvas = perceptual_dist(tc, canvas[ni]);
            if s >= (min_steps / 2).max(1)
                && (err_stroke > color_stop || err_stroke > err_canvas + 0.035)
            {
                break;
            }
            let f = flow[ni];
            let dot_f = f[0] * dx + f[1] * dy;
            let (fx, fy) = if dot_f >= 0.0 { (f[0], f[1]) } else { (-f[0], -f[1]) };
            let bx = dx * 0.68 + fx * 0.32;
            let by = dy * 0.68 + fy * 0.32;
            let bl = (bx * bx + by * by).sqrt().max(1e-5);
            let cdx = bx / bl;
            let cdy = by / bl;
            if cdx * base_dx + cdy * base_dy >= 0.86 {
                dx = cdx;
                dy = cdy;
            }
            cx = nx;
            cy = ny;
            pts.push([cx, cy]);
        }
        pts
    };

    let mut back = trace_dir(-1.0);
    back.reverse();
    let fwd = trace_dir(1.0);
    let mut full = Vec::with_capacity(back.len() + 1 + fwd.len());
    full.extend(back);
    full.push([sx, sy]);
    full.extend(fwd);
    if full.len() <= 6 {
        return full;
    }
    let mut knots = Vec::with_capacity(6);
    for k in 0..6 {
        knots.push(full[(k * (full.len() - 1)) / 5]);
    }
    knots
}

struct PlannedStrokeItem {
    depth_band: i32,
    round_idx: usize,
    shared: PlanStroke,
}

/// Plans coarse-to-fine by-error human strokes over `buf.look_lin`, keeping big dark silhouettes
/// clean and emitting a unified `rendom.stone.plan/1` stroke plan.
pub fn plan_overpaint_by_error(buf: &OverpaintBuffers, cfg: &OverpaintConfig) -> OverpaintPlan {
    let mut rng = Rng::new(cfg.seed ^ 0x4F56_4552_5041_494E);

    let scale_down = if buf.width >= 1200 { 2usize } else { 1usize };
    let ww = (buf.width as usize / scale_down).max(1);
    let wh = (buf.height as usize / scale_down).max(1);
    let n_w = ww * wh;
    let sx_full = buf.width as f32 / ww as f32;
    let sy_full = buf.height as f32 / wh as f32;
    let res_scale = buf.width as f32 / 1920.0;

    let mut target_base = vec![[0.0f32; 3]; n_w];
    let mut w_ids = buf.obj_ids.as_ref().map(|_| vec![0u32; n_w]);
    let mut w_depth = buf.depth.as_ref().map(|_| vec![0.0f32; n_w]);

    for y in 0..wh {
        let fy = (y * scale_down).min(buf.height as usize - 1);
        for x in 0..ww {
            let fx = (x * scale_down).min(buf.width as usize - 1);
            let fi = fy * buf.width as usize + fx;
            let wi = y * ww + x;
            target_base[wi] = buf.look_lin[fi];
            if let (Some(dst), Some(src)) = (&mut w_ids, &buf.obj_ids) {
                dst[wi] = src[fi];
            }
            if let (Some(dst), Some(src)) = (&mut w_depth, &buf.depth) {
                dst[wi] = src[fi];
            }
        }
    }

    let ground_rad = ((ww / 32) as isize).clamp(8, 28);
    let mut canvas = fast_box_blur(&target_base, w_ids.as_deref(), w_depth.as_deref(), ww, wh, ground_rad);
    for c in &mut canvas {
        c[0] = (c[0] * 0.94 + 0.015).clamp(0.0, 1.0);
        c[1] = (c[1] * 0.94 + 0.014).clamp(0.0, 1.0);
        c[2] = (c[2] * 0.94 + 0.012).clamp(0.0, 1.0);
    }

    let ref_blur_rad = if cfg.blown_sand_wisps > 0 { 9 } else { 5 };
    let clean_ref = edge_aware_blur(
        &target_base,
        w_ids.as_deref(),
        w_depth.as_deref(),
        ww,
        wh,
        ref_blur_rad,
        0.15,
    );
    let (edge_dist, sil_dist) =
        compute_boundary_distances(w_ids.as_deref(), w_depth.as_deref(), &clean_ref, ww, wh);
    let (flow, salience, grad_mag) = compute_flow_and_salience(
        &clean_ref,
        w_ids.as_deref(),
        w_depth.as_deref(),
        ww,
        wh,
        cfg.focus_norm,
    );

    let depth_band_of = |idx: usize| -> i32 {
        if w_ids.as_ref().map_or(false, |v| v[idx] == 0) {
            return 4;
        }
        if let Some(ref db) = w_depth {
            let d = db[idx];
            if d > 0.82 { 3 } else if d > 0.50 { 2 } else if d > 0.16 { 1 } else { 0 }
        } else {
            1
        }
    };

    let mean_error_before = (0..n_w)
        .map(|i| perceptual_dist(clean_ref[i], canvas[i]))
        .sum::<f32>()
        / n_w.max(1) as f32;

    let mut items: Vec<PlannedStrokeItem> = Vec::with_capacity(2048);
    let mut by_round = Vec::with_capacity(cfg.rounds.len());
    let mut seq = 0usize;

    // 1. Broad serene horizontal sky bands (painted first in depth_band 4, kept clear of silhouettes).
    let mut sky_emitted = 0usize;
    if let Some(ref idb) = w_ids {
        let sky_brush_full = (84.0 * res_scale).max(28.0);
        let sky_r_w = (sky_brush_full / sy_full) * 0.50;
        let sky_row_step = (sky_r_w * 1.10).round().max(10.0) as usize;
        for sy_i in (sky_row_step / 2..wh).step_by(sky_row_step) {
            let mut x = 0usize;
            while x < ww {
                while x < ww && (idb[sy_i * ww + x] != 0 || sil_dist[sy_i * ww + x] < sky_r_w * 0.85) {
                    x += 2;
                }
                if x >= ww {
                    break;
                }
                let x0 = x;
                while x < ww && idb[sy_i * ww + x] == 0 && sil_dist[sy_i * ww + x] >= sky_r_w * 0.85 {
                    x += 2;
                }
                let x1 = x.min(ww - 1);
                if x1 > x0 + 20 {
                    let span = (x1 - x0) as f32;
                    let pieces = ((span / (ww as f32 * 0.45)).ceil() as usize).clamp(1, 3);
                    for p in 0..pieces {
                        let px0 = x0 as f32 + (p as f32 / pieces as f32) * span;
                        let px1 = x0 as f32 + ((p + 1) as f32 / pieces as f32) * span;
                        let mid_x = (((px0 + px1) * 0.5) as usize).min(ww - 1);
                        let base_col = clean_ref[sy_i * ww + mid_x];
                        let lum = lin_luma(base_col).max(0.05);
                        let drift = rng.signed() * 0.020 * lum;
                        let col = [
                            (base_col[0] + drift).clamp(0.01, 0.99),
                            (base_col[1] + drift * 0.85).clamp(0.01, 0.99),
                            (base_col[2] + drift * 0.65).clamp(0.01, 0.99),
                        ];
                        let guide_w = vec![
                            [px0, sy_i as f32 + rng.signed() * 2.0],
                            [(px0 + px1) * 0.5, sy_i as f32 + rng.signed() * 2.5],
                            [px1, sy_i as f32 + rng.signed() * 2.0],
                        ];
                        stamp_working_stroke(&mut canvas, ww, wh, &guide_w, sky_r_w, col, 0.55);
                        let guide_full: Vec<[f32; 2]> =
                            guide_w.iter().map(|&[gx, gy]| [gx * sx_full, gy * sy_full]).collect();
                        seq += 1;
                        let s_seed = cfg.seed ^ (seq as u64).wrapping_mul(0x2545_F491_4F6C_DD1D);
                        let sz_full = sky_brush_full * rng.range(0.88, 1.14);
                        let pts = synthesize_gesture(&GestureSpec {
                            guide: guide_full,
                            manner: cfg.manner,
                            scale: GestureScale::Arm,
                            loose: cfg.loose * 0.25,
                            size_px: sz_full,
                            start_load: 0.96,
                            dryness: 0.06,
                            slant_rad: 0.03,
                            turn_follow: 0.12,
                            overshoot: 0.0,
                            seed: s_seed,
                        });
                        if pts.len() >= 2 {
                            let n_p = pts.len();
                            let shared_pts: Vec<PlanPoint> = pts
                                .iter()
                                .enumerate()
                                .map(|(k, pt)| {
                                    let t = k as f32 / (n_p - 1).max(1) as f32;
                                    PlanPoint {
                                        x: pt.x,
                                        y: pt.y,
                                        pressure: pt.pressure,
                                        speed: Some(pt.speed.clamp(0.05, 1.5)),
                                        angle_rad: Some(pt.angle_rad),
                                        load: Some((0.96 - 0.16 * t).clamp(0.60, 1.0)),
                                        split: Some(0.04),
                                    }
                                })
                                .collect();
                            items.push(PlannedStrokeItem {
                                depth_band: 4,
                                round_idx: 0,
                                shared: PlanStroke {
                                    role: "big".into(),
                                    manner: "gouache".into(),
                                    size: sz_full,
                                    colour: col,
                                    dryness: 0.06,
                                    wet: 0.22,
                                    amount: 0.56,
                                    lost_edge: true,
                                    seed: s_seed,
                                    points: shared_pts,
                                },
                            });
                            sky_emitted += 1;
                        }
                    }
                }
            }
        }
    }

    // 2. Coarse-to-fine BY-ERROR rounds!
    for (ri, round) in cfg.rounds.iter().enumerate() {
        let brush_full = (round.brush_px * res_scale).max(3.5);
        let brush_w = (brush_full / sx_full).max(1.8);
        let blur_rad = ((brush_w * 0.38).round() as isize).clamp(2, 16);
        let target_r = edge_aware_blur(
            &target_base,
            w_ids.as_deref(),
            w_depth.as_deref(),
            ww,
            wh,
            blur_rad,
            0.15,
        );

        let base_min_ed = if ri == 0 {
            (brush_w * 0.62).max(5.0)
        } else if ri == 1 {
            (brush_w * 0.52).max(3.5)
        } else if ri == 2 {
            (brush_w * 0.42).max(2.0)
        } else {
            1.0
        };

        let grid = ((brush_w * round.grid_mul).round() as usize).max(3);
        let mut cell_cands: Vec<(f32, usize, usize)> = Vec::new();

        for gy in (0..wh).step_by(grid) {
            let y1 = (gy + grid).min(wh);
            for gx in (0..ww).step_by(grid) {
                let x1 = (gx + grid).min(ww);
                let mut err_sum = 0.0f32;
                let mut cnt = 0.0f32;
                let mut best_e = -1.0f32;
                let mut best_xy = (gx, gy);
                for y in gy..y1 {
                    let row = y * ww;
                    for x in gx..x1 {
                        let i = row + x;
                        if w_ids.as_ref().map_or(false, |v| v[i] == 0) && ri > 0 {
                            continue;
                        }
                        if edge_dist[i] < base_min_ed {
                            continue;
                        }
                        let e = perceptual_dist(target_r[i], canvas[i]) * salience[i];
                        err_sum += e;
                        cnt += 1.0;
                        if e > best_e {
                            best_e = e;
                            best_xy = (x, y);
                        }
                    }
                }
                if cnt > 0.0 {
                    let mean_e = err_sum / cnt;
                    if mean_e >= round.error_thresh {
                        cell_cands.push((mean_e, best_xy.0, best_xy.1));
                    }
                }
            }
        }

        cell_cands.sort_by(|a, b| b.0.total_cmp(&a.0));
        cell_cands.truncate(round.max_strokes);
        for i in (1..cell_cands.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            cell_cands.swap(i, j);
        }

        let mut emitted = if ri == 0 { sky_emitted } else { 0 };
        let step_w = (brush_w * 0.55).max(1.5);
        let min_steps = ((round.len_range[0] / 0.55).round() as usize).max(3);
        let max_steps = ((round.len_range[1] / 0.55).round() as usize).max(min_steps + 2);

        for &(_err, sx_i, sy_i) in &cell_cands {
            let idx = sy_i * ww + sx_i;
            let live_e = perceptual_dist(target_r[idx], canvas[idx]) * salience[idx];
            if live_e < round.error_thresh * 0.72 {
                continue;
            }

            let mut base_col = target_r[idx];
            let macro_col = canvas[idx];
            let base_y = lin_luma(base_col);
            let macro_y = lin_luma(macro_col);

            // Dissolve isolated dark shader smudges inside smooth bright planes.
            if base_y + 0.032 < macro_y && macro_y > 0.16 && salience[idx] < 0.92 {
                if ri > 0 {
                    continue;
                }
                base_col = macro_col;
            }

            // Clean dark-plane silhouette protection: keep dark strokes clear of outer sky/depth
            // silhouettes so dark arches/masses never get chewed edges!
            let is_dark_plane = lin_luma(base_col) < 0.14;
            let min_sil = if is_dark_plane {
                (brush_w * 0.88).max(4.0)
            } else {
                (brush_w * 0.52).max(1.0)
            };
            if sil_dist[idx] < min_sil {
                continue;
            }

            // Gentle luminance-proportional pigment harmony (never punching dark planes into black squares!).
            let lum = lin_luma(base_col).max(0.015);
            let tone_amp = if is_dark_plane {
                0.022
            } else if cfg.blown_sand_wisps > 0 {
                0.032
            } else {
                0.048
            };
            let shift = rng.signed() * tone_amp * lum * (0.4 + 0.6 * cfg.loose);
            let warm_cool = rng.signed() * (tone_amp * 0.45) * lum;
            let col = [
                (base_col[0] + shift + warm_cool).clamp(0.008, 0.98),
                (base_col[1] + shift).clamp(0.008, 0.98),
                (base_col[2] + shift - warm_cool).clamp(0.008, 0.98),
            ];

            let guide_w = trace_by_error_spline(
                sx_i as f32 + rng.signed() * 0.5,
                sy_i as f32 + rng.signed() * 0.5,
                col,
                &target_r,
                &canvas,
                &flow,
                w_ids.as_deref(),
                w_depth.as_deref(),
                &edge_dist,
                &sil_dist,
                base_min_ed,
                min_sil,
                ww,
                wh,
                step_w,
                min_steps,
                max_steps,
                round.color_stop,
            );
            if guide_w.len() < 2 {
                continue;
            }

            let guide_full: Vec<[f32; 2]> = guide_w
                .iter()
                .map(|&[x, y]| [x * sx_full, y * sy_full])
                .collect();
            let sz_full = brush_full * rng.range(0.88, 1.12);
            let arc_len: f32 = guide_full
                .windows(2)
                .map(|w2| ((w2[1][0] - w2[0][0]).powi(2) + (w2[1][1] - w2[0][1]).powi(2)).sqrt())
                .sum();
            let min_aspect = if is_dark_plane { 2.5 } else { 2.15 };
            if ri <= 2 && salience[idx] < 1.35 && arc_len < sz_full * min_aspect {
                continue;
            }

            let eff_amount = if is_dark_plane { (round.amount * 0.84).min(0.78) } else { round.amount };
            let eff_dry = if is_dark_plane { round.dryness.min(0.10) } else { round.dryness };
            stamp_working_stroke(&mut canvas, ww, wh, &guide_w, brush_w * 0.50, col, eff_amount);

            seq += 1;
            let s_seed = cfg.seed ^ (seq as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let scale = if ri == 0 {
                GestureScale::Arm
            } else if ri <= 2 {
                GestureScale::Wrist
            } else {
                GestureScale::Fingers
            };
            let edge_damp = ((sil_dist[idx] - min_sil) / (brush_w * 0.8 + 1.0)).clamp(0.15, 1.0);
            let pts = synthesize_gesture(&GestureSpec {
                guide: guide_full,
                manner: cfg.manner,
                scale,
                loose: cfg.loose * edge_damp * (0.40 + 0.14 * ri as f32).min(0.72),
                size_px: sz_full,
                start_load: rng.range(0.88, 1.0),
                dryness: eff_dry,
                slant_rad: rng.range(-0.18, 0.18),
                turn_follow: cfg.manner.default_turn_follow(),
                overshoot: 0.0,
                seed: s_seed,
            });
            if pts.len() < 2 {
                continue;
            }

            let lost_edge = salience[idx] < 0.72;
            let n_p = pts.len();
            let shared_pts: Vec<PlanPoint> = pts
                .iter()
                .enumerate()
                .map(|(k, p)| {
                    let t = k as f32 / (n_p - 1).max(1) as f32;
                    let load = (0.94 * (1.0 - t * (0.18 + 0.28 * eff_dry))).clamp(0.45, 1.0);
                    let split = (eff_dry * (0.20 + 0.80 * t)).clamp(0.0, 1.0);
                    PlanPoint {
                        x: p.x,
                        y: p.y,
                        pressure: p.pressure,
                        speed: Some(p.speed.clamp(0.05, 1.5)),
                        angle_rad: Some(p.angle_rad),
                        load: Some(load),
                        split: Some(split),
                    }
                })
                .collect();

            items.push(PlannedStrokeItem {
                depth_band: depth_band_of(idx),
                round_idx: ri,
                shared: PlanStroke {
                    role: round.role.clone(),
                    manner: cfg.manner.name().to_owned(),
                    size: sz_full,
                    colour: col,
                    dryness: eff_dry,
                    wet: if ri == 0 { 0.16 } else { 0.10 },
                    amount: eff_amount,
                    lost_edge,
                    seed: s_seed,
                    points: shared_pts,
                },
            });
            emitted += 1;
        }
        by_round.push(emitted);
    }

    // 3. Hand accents strictly at INTERIOR light-meets-dark borders (never chewing outer silhouettes!).
    let mut border_cands: Vec<(f32, usize, usize)> = Vec::new();
    for y in (4..(wh - 4)).step_by(4) {
        for x in (4..(ww - 4)).step_by(4) {
            let i = y * ww + x;
            if w_ids.as_ref().map_or(false, |v| v[i] == 0) {
                continue;
            }
            // Keep roughness strictly inside forms (`sil_dist >= 6.0`) where light meets dark!
            if sil_dist[i] < 6.0 || edge_dist[i] < 1.5 {
                continue;
            }
            let sc = grad_mag[i] * salience[i] * (0.65 + 2.5 * perceptual_dist(clean_ref[i], canvas[i]));
            if grad_mag[i] > 0.045 {
                border_cands.push((sc, x, y));
            }
        }
    }
    border_cands.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut accent_placed = 0usize;
    let mut accent_sites: Vec<(f32, f32)> = Vec::new();
    let min_acc_sep = (ww as f32 * 0.032).max(14.0);

    for &(_sc, sx_i, sy_i) in &border_cands {
        if accent_placed >= cfg.accent_count {
            break;
        }
        let sx = sx_i as f32;
        let sy = sy_i as f32;
        if accent_sites
            .iter()
            .any(|&(ax, ay)| (ax - sx).powi(2) + (ay - sy).powi(2) < min_acc_sep * min_acc_sep)
        {
            continue;
        }
        let idx = sy_i * ww + sx_i;
        let col = clean_ref[idx];
        let acc_sz_full = (rng.range(5.5, 11.0) * res_scale).max(3.5);
        let acc_w = (acc_sz_full / sx_full).max(1.8);
        let guide_w = trace_by_error_spline(
            sx,
            sy,
            col,
            &clean_ref,
            &canvas,
            &flow,
            w_ids.as_deref(),
            w_depth.as_deref(),
            &edge_dist,
            &sil_dist,
            1.0,
            5.0,
            ww,
            wh,
            (acc_w * 0.65).max(1.4),
            4,
            13,
            0.10,
        );
        if guide_w.len() < 3 {
            continue;
        }
        stamp_working_stroke(&mut canvas, ww, wh, &guide_w, acc_w * 0.48, col, 0.92);

        let guide_full: Vec<[f32; 2]> = guide_w
            .iter()
            .map(|&[x, y]| [x * sx_full, y * sy_full])
            .collect();
        seq += 1;
        let s_seed = cfg.seed ^ (seq as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93);
        let pts = synthesize_gesture(&GestureSpec {
            guide: guide_full,
            manner: cfg.manner,
            scale: GestureScale::Fingers,
            loose: cfg.loose * 0.42,
            size_px: acc_sz_full,
            start_load: 0.98,
            dryness: 0.14,
            slant_rad: rng.range(-0.16, 0.16),
            turn_follow: 0.72,
            overshoot: 0.0,
            seed: s_seed,
        });
        if pts.len() < 2 {
            continue;
        }

        let n_p = pts.len();
        let shared_pts: Vec<PlanPoint> = pts
            .iter()
            .enumerate()
            .map(|(k, p)| {
                let t = k as f32 / (n_p - 1).max(1) as f32;
                PlanPoint {
                    x: p.x,
                    y: p.y,
                    pressure: p.pressure,
                    speed: Some(p.speed.clamp(0.05, 1.5)),
                    angle_rad: Some(p.angle_rad),
                    load: Some((0.98 - 0.22 * t).clamp(0.55, 1.0)),
                    split: Some((0.14 * (0.2 + 0.8 * t)).clamp(0.0, 1.0)),
                }
            })
            .collect();

        items.push(PlannedStrokeItem {
            depth_band: depth_band_of(idx),
            round_idx: cfg.rounds.len(),
            shared: PlanStroke {
                role: "fine".into(),
                manner: cfg.manner.name().to_owned(),
                size: acc_sz_full,
                colour: col,
                dryness: 0.14,
                wet: 0.10,
                amount: 0.92,
                lost_edge: false,
                seed: s_seed,
                points: shared_pts,
            },
        });

        accent_sites.push((sx, sy));
        accent_placed += 1;
    }

    // 4. Optional soft torn sand-coloured blown-sand veils (OFF by default!).
    if cfg.blown_sand_wisps > 0 {
        let mut ridge_cands: Vec<(f32, usize, usize)> = Vec::new();
        for y in ((wh * 34) / 100..(wh * 90) / 100).step_by(5) {
            let row = y * ww;
            for x in ((ww * 35) / 100..(ww * 86) / 100).step_by(5) {
                let cl = clean_ref[row + x - 6];
                let cr = clean_ref[row + x + 7];
                let l_left = lin_luma(cl);
                let l_right = lin_luma(cr);
                let l_here = lin_luma(target_base[row + x]);
                let drop = l_left - l_right;
                let warm_left = cl[0] > cl[2] * 1.15;
                if drop > 0.085 && warm_left && l_left > 0.18 && l_right < 0.18 && l_here > 0.14 {
                    ridge_cands.push((drop, x, y));
                }
            }
        }
        ridge_cands.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut wisp_sites: Vec<(f32, f32)> = Vec::new();
        let min_wsep = (wh as f32 * 0.06).max(22.0);
        let mut wisps_done = 0usize;
        for &(_d, rx_i, ry_i) in &ridge_cands {
            if wisps_done >= cfg.blown_sand_wisps {
                break;
            }
            let rx = rx_i as f32;
            let ry = ry_i as f32;
            if wisp_sites
                .iter()
                .any(|&(wx, wy)| (wx - rx).powi(2) + (wy - ry).powi(2) < min_wsep * min_wsep)
            {
                continue;
            }
            let mut near_fig = false;
            for dy in (-14isize..=14).step_by(4) {
                let yy = (ry_i as isize + dy).clamp(0, wh as isize - 1) as usize;
                for dx in (-14isize..=14).step_by(4) {
                    let xx = (rx_i as isize + dx).clamp(0, ww as isize - 1) as usize;
                    let c = target_base[yy * ww + xx];
                    if lin_luma(c) < 0.08 && c[2] >= c[0] * 0.90 {
                        near_fig = true;
                        break;
                    }
                }
                if near_fig {
                    break;
                }
            }
            if near_fig {
                continue;
            }
            let base_lit = clean_ref[ry_i * ww + rx_i.saturating_sub(7)];
            let lit_col = [
                (base_lit[0] * rng.range(0.96, 1.03)).clamp(0.08, 0.92),
                (base_lit[1] * rng.range(0.95, 1.02)).clamp(0.06, 0.88),
                (base_lit[2] * rng.range(0.92, 1.00)).clamp(0.04, 0.82),
            ];
            let len_full = rng.range(85.0, 275.0) * res_scale;
            let dy_full = len_full * rng.range(-0.04, 0.28);
            let x0 = rx * sx_full - rng.range(6.0, 16.0) * res_scale;
            let y0 = ry * sy_full + rng.signed() * 6.0 * res_scale;
            let guide_full = vec![
                [x0, y0],
                [x0 + len_full * 0.46, y0 + dy_full * 0.35 + rng.signed() * 14.0 * res_scale],
                [(x0 + len_full).min(buf.width as f32 - 4.0), (y0 + dy_full).clamp(4.0, buf.height as f32 - 4.0)],
            ];
            let sz_full = (rng.range(10.0, 22.0) * res_scale).max(6.0);
            seq += 1;
            let s_seed = cfg.seed ^ (seq as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
            let pts = synthesize_gesture(&GestureSpec {
                guide: guide_full,
                manner: Manner::Ink,
                scale: GestureScale::Wrist,
                loose: 0.52,
                size_px: sz_full,
                start_load: 0.78,
                dryness: 0.88,
                slant_rad: rng.range(0.08, 0.34),
                turn_follow: 0.68,
                overshoot: 0.10,
                seed: s_seed,
            });
            if pts.len() >= 2 {
                let n_p = pts.len();
                let shared_pts: Vec<PlanPoint> = pts
                    .iter()
                    .enumerate()
                    .map(|(k, p)| {
                        let t = k as f32 / (n_p - 1).max(1) as f32;
                        PlanPoint {
                            x: p.x,
                            y: p.y,
                            pressure: p.pressure,
                            speed: Some(p.speed.clamp(0.05, 1.5)),
                            angle_rad: Some(p.angle_rad),
                            load: Some((0.76 * (1.0 - 0.62 * t)).clamp(0.22, 1.0)),
                            split: Some((0.88 * (0.25 + 0.75 * t)).clamp(0.0, 1.0)),
                        }
                    })
                    .collect();
                items.push(PlannedStrokeItem {
                    depth_band: 0,
                    round_idx: cfg.rounds.len() + 1,
                    shared: PlanStroke {
                        role: "fine".into(),
                        manner: "dry".into(),
                        size: sz_full,
                        colour: lit_col,
                        dryness: 0.88,
                        wet: 0.04,
                        amount: rng.range(0.14, 0.25),
                        lost_edge: true,
                        seed: s_seed,
                        points: shared_pts,
                    },
                });
                wisp_sites.push((rx, ry));
                wisps_done += 1;
                accent_placed += 1;
            }
        }
    }

    items.sort_by(|a, b| {
        b.depth_band
            .cmp(&a.depth_band)
            .then_with(|| a.round_idx.cmp(&b.round_idx))
    });

    let mean_error_after = (0..n_w)
        .map(|i| perceptual_dist(clean_ref[i], canvas[i]))
        .sum::<f32>()
        / n_w.max(1) as f32;

    let total = items.len();
    let shared_strokes: Vec<PlanStroke> = items.into_iter().map(|it| it.shared).collect();

    OverpaintPlan {
        stats: OverpaintStats {
            total,
            by_round,
            accents: accent_placed,
            mean_error_before,
            mean_error_after,
        },
        shared: StonePlan {
            schema: STONE_PLAN_SCHEMA.to_owned(),
            width: buf.width,
            height: buf.height,
            strokes: shared_strokes,
        },
    }
}

/// Renders an [`OverpaintPlan`] onto `buf.look_rgba` through the unified physical material engine.
pub fn render_overpaint_material(
    buf: &OverpaintBuffers,
    plan: &OverpaintPlan,
    tips_dir: Option<&Path>,
    seed: u64,
) -> Vec<u8> {
    let mut real_gouache_tips = Vec::new();
    let mut real_ink_tips = Vec::new();
    if let Some(dir) = tips_dir {
        for name in [
            "real_gouache_drydrag_01.png",
            "real_gouache_chisel_02.png",
            "real_gouache_sweep_03.png",
        ] {
            let p = dir.join(name);
            if p.is_file() {
                if let Ok(st) = load_stamp_png(&p) {
                    real_gouache_tips.push(st);
                }
            }
        }
        for name in ["real_ink_drytail_01.png", "real_ink_taper_02.png", "real_ink_flick_03.png"] {
            let p = dir.join(name);
            if p.is_file() {
                if let Ok(st) = load_stamp_png(&p) {
                    real_ink_tips.push(st);
                }
            }
        }
    }

    let mat_cfg = MaterialConfig {
        seed,
        paper: PaperKind::ColdPress,
        base_rgba: Some(buf.look_rgba.clone()),
        real_gouache_tips,
        real_ink_tips,
    };
    render_stone_plan(&plan.shared, &mat_cfg).to_srgb_rgba(0.06)
}

/// Visualizes the coarse-to-fine by-error stroke distribution (`amber = big`, `blue = middle`, `red = fine`).
pub fn render_overpaint_plan_map(buf: &OverpaintBuffers, plan: &OverpaintPlan) -> Vec<u8> {
    let w = buf.width as usize;
    let h = buf.height as usize;
    let mut rgba = vec![0u8; w * h * 4];
    for i in 0..(w * h) {
        let p = i * 4;
        let y = (0.299 * buf.look_rgba[p] as f32
            + 0.587 * buf.look_rgba[p + 1] as f32
            + 0.114 * buf.look_rgba[p + 2] as f32) as u8;
        let v = (185u16 + (y as u16) / 4).min(248) as u8;
        rgba[p] = v;
        rgba[p + 1] = v.saturating_sub(2);
        rgba[p + 2] = v.saturating_sub(6);
        rgba[p + 3] = 255;
    }

    let blend_disc = |out: &mut [u8], cx: f32, cy: f32, rad: f32, col: [u8; 3], alpha: f32| {
        let r = rad.max(1.0);
        let ri = r.ceil() as i32;
        let x0 = (cx.round() as i32 - ri).max(0);
        let x1 = (cx.round() as i32 + ri).min(w as i32 - 1);
        let y0 = (cy.round() as i32 - ri).max(0);
        let y1 = (cy.round() as i32 + ri).min(h as i32 - 1);
        let r2 = r * r;
        for py in y0..=y1 {
            let dy = py as f32 - cy;
            let row = py as usize * w;
            for px in x0..=x1 {
                let dx = px as f32 - cx;
                if dx * dx + dy * dy <= r2 {
                    let p = (row + px as usize) * 4;
                    for k in 0..3 {
                        out[p + k] = (out[p + k] as f32 * (1.0 - alpha) + col[k] as f32 * alpha)
                            .round()
                            .clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }
    };

    for role in ["big", "middle", "fine"] {
        let (col, alpha, mul) = match role {
            "big" => ([224u8, 145, 42], 0.18f32, 0.36f32),
            "middle" => ([37u8, 99, 235], 0.48f32, 0.34f32),
            _ => ([220u8, 38, 38], 0.85f32, 0.45f32),
        };
        for st in plan.shared.strokes.iter().filter(|s| s.role == role) {
            let r = (st.size * mul).max(1.2);
            for win in st.points.windows(2) {
                let a = &win[0];
                let b = &win[1];
                let dist = ((b.x - a.x).powi(2) + (b.y - a.y).powi(2)).sqrt();
                let steps = ((dist / (r * 0.6).max(1.0)).ceil() as usize).max(1);
                for k in 0..=steps {
                    let t = k as f32 / steps as f32;
                    blend_disc(&mut rgba, a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, r, col, alpha);
                }
            }
        }
    }
    rgba
}
