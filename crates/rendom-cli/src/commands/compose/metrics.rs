//! Pure composition measurements from RENDOM's exact scene, camera, `ids`, `depth`, and colour buffers.
//!
//! Never collapses a frame into a single "beauty score". Every rule returns its measured value,
//! screen place in `0..100` points, severity (`warning` or `info`), plain advice, and (when a
//! scene is present) a concrete `rendom scene ...` command that heals it.

use rendom_core::Camera;
use rendom_layout::{ScreenBox, horizon_y_camera, project_boxes_camera};
use rendom_scene::WorldBox;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

/// Severity of one composition finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    /// A fault that is nearly always a fault (calibrated to <= 10% false positives on good pictures).
    Warning,
    /// Descriptive measurement for the artist/agent; never pretends to declare beauty or failure.
    Info,
}

/// Calibrated thresholds for composition checks.
///
/// Warning thresholds are validated against a corpus of >= 60 public-domain pictures and their
/// broken perturbations (`<= 10%` false-positive rate on good pictures).
#[derive(Debug, Clone, Copy)]
pub struct Thresholds {
    /// Minimum visible pixel share of the named subject before warning it is missing/occluded.
    pub min_subject_area: f64,
    /// Minimum dynamic range (p95 - p05 luma) before warning that value separation is collapsed.
    pub min_luma_range: f64,
    /// Maximum distance (points) from horizon to subject top or neck to flag a horizon tangent.
    pub horizon_tangent_pts: f64,
    /// Margin (points) to frame edge that counts as an accidental "edge kiss" (neither clean margin nor bleed).
    pub edge_kiss_pts: f64,
    /// Minimum boundary luma contrast between subject silhouette and adjacent background pixels.
    pub min_silhouette_contrast: f64,
    /// Minimum headroom (points) for a tight person shot before warning of a cut/cramped head.
    pub min_person_headroom_pts: f64,
    /// Minimum lead room (points) in front of a facing/moving subject before warning.
    pub min_lead_room_pts: f64,
    /// Subject darker-and-flatter warning: subject mean luma below ring mean by at least this much...
    pub focus_darker_delta: f64,
    /// ...AND subject luma std below ring luma std times this factor.
    pub focus_flatter_ratio: f64,
    /// Competing centre warning: secondary peak distance from subject (points).
    pub competing_min_dist_pts: f64,
    /// Competing centre warning: secondary peak salience ratio relative to subject.
    pub competing_salience_ratio: f64,
    /// Low-gradient threshold defining a calm rest cell.
    pub rest_grad_threshold: f64,
    /// Minimum rest share before warning the frame has no quiet areas at all.
    pub min_rest_share: f64,
}

impl Default for Thresholds {
    fn default() -> Self {
        Self {
            min_subject_area: 0.002,
            min_luma_range: 0.14,
            horizon_tangent_pts: 2.0,
            edge_kiss_pts: 1.5,
            min_silhouette_contrast: 0.055,
            min_person_headroom_pts: 1.5,
            min_lead_room_pts: 8.0,
            focus_darker_delta: 0.08,
            focus_flatter_ratio: 0.85,
            competing_min_dist_pts: 28.0,
            competing_salience_ratio: 1.15,
            rest_grad_threshold: 0.065,
            min_rest_share: 0.06,
        }
    }
}

/// Optional wish metadata from the scene file so repair commands target editable wishes directly.
#[derive(Debug, Clone)]
pub struct WishContext {
    pub shot: String,
    pub key_suffix: String,
    pub uses_wishes: bool,
    pub subject_wish_name: Option<String>,
    pub key_light_name: Option<String>,
}

/// Complete input for analyzing a single frame (from GPU `Drawn` or a standalone PNG image).
pub struct AnalyzeInput {
    pub width: u32,
    pub height: u32,
    /// sRGB floats in `[0, 1]`, tightly packed `width * height * 3`.
    pub rgb: Vec<f32>,
    /// Optional `ids` layer: `[object_id, piece_id]` per pixel (`0` = sky/background).
    pub ids: Option<Vec<u32>>,
    /// Optional `depth` layer: view-axis metres per pixel (`0.0` = sky/background).
    pub depth: Option<Vec<f32>>,
    pub id_to_name: BTreeMap<u32, String>,
    pub subject_ids: BTreeSet<u32>,
    pub subject_name: Option<String>,
    pub subject_world_boxes: Vec<WorldBox>,
    /// Projected horizontal facing/motion sign (`+1` right, `-1` left), if known.
    pub subject_facing_x: Option<f64>,
    pub subject_is_person: bool,
    pub person_ids: BTreeSet<u32>,
    /// Stage/floor/wall object IDs that should not trigger false `competing_centres` warnings.
    pub stage_ids: BTreeSet<u32>,
    pub camera: Option<Camera>,
    pub horizon_y: Option<f64>,
    pub wish_ctx: Option<WishContext>,
    /// Optional 3D skyline ridge polyline projected to `0..100` screen points.
    pub skyline_screen: Vec<[f64; 2]>,
    /// Optional 3D leading path polyline projected to `0..100` screen points.
    pub leading_line_screen: Vec<[f64; 2]>,
    /// Optional explicit focus point in `0..100` screen points (for land without an object).
    pub focus_point: Option<[f64; 2]>,
    pub thresholds: Thresholds,
}

/// One measured composition rule finding.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuleFinding {
    pub rule: String,
    pub level: Severity,
    pub value: Value,
    /// Location in screen points `[x, y]` (`0..100`, top-left origin).
    pub place: [f64; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub region: Option<[f64; 4]>,
    pub advice: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
}

/// A detected dominant line segment in screen points (`0..100`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct LineSeg {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
    pub strength: f64,
    pub hits_focus: bool,
}

/// Structured numeric features for search diversity, filtering, and taste learning.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FrameFeatures {
    pub subject_box: Option<[f64; 4]>,
    pub subject_x: f64,
    pub subject_y: f64,
    pub subject_height: f64,
    pub subject_area: f64,
    pub horizon_y: f64,
    pub dark_share: f64,
    pub mid_share: f64,
    pub light_share: f64,
    pub luma_range: f64,
    pub focus_luma_delta: f64,
    pub focus_contrast_ratio: f64,
    pub rim_contrast: f64,
    pub silhouette_contrast: f64,
    pub colour_delta: f64,
    pub balance_x: f64,
    pub balance_y: f64,
    pub rest_share: f64,
    pub sky_share: f64,
    pub near_to_far_luma_step: f64,
    pub depth_layers: u32,
    pub overlap_edges: f64,
    pub leading_convergence: f64,
    pub frame_in_frame_sides: u32,
    pub figure_scale_ratio: Option<f64>,
    pub warnings: u32,
    pub hard_warnings: u32,
    /// Critic-calibrated secondary signals (used as Info notes & soft search penalties).
    #[serde(default)]
    pub edge_bright_pull: bool,
    #[serde(default)]
    pub edge_strip_in_sky: bool,
    #[serde(default)]
    pub crown_touch: bool,
    /// Camera & light parameters recorded for taste learning.
    #[serde(default)]
    pub eye_z_rel: f64,
    #[serde(default)]
    pub vfov: f64,
    #[serde(default)]
    pub round_deg: f64,
    #[serde(default)]
    pub light_preset: String,
    #[serde(default)]
    pub light_side: f64,
    #[serde(default)]
    pub light_elevation: f64,
    #[serde(default)]
    pub light_warmth: f64,
}

/// Data produced for rendering the diagnostic overlay image.
#[derive(Debug, Clone)]
pub struct OverlayData {
    /// 3-grey notan labels per pixel (`0` = dark, `1` = mid, `2` = light).
    pub three_greys: Vec<u8>,
    pub dark_share: f64,
    pub mid_share: f64,
    pub light_share: f64,
    pub subject_box: Option<[f64; 4]>,
    pub subject_mask: Vec<bool>,
    pub horizon_y: Option<f64>,
    pub fulcrum: [f64; 2],
    pub lines: Vec<LineSeg>,
    pub rest_grid: Vec<bool>,
    pub rest_grid_cols: u32,
    pub rest_grid_rows: u32,
    pub warnings: Vec<([f64; 2], String)>,
    pub skyline_screen: Vec<[f64; 2]>,
    pub leading_line_screen: Vec<[f64; 2]>,
}

/// Complete composition check result for one frame (never contains a single total beauty score).
#[derive(Debug, Clone)]
pub struct FrameReport {
    pub subject: Option<String>,
    pub subject_box: Option<[f64; 4]>,
    pub horizon_y: Option<f64>,
    pub warnings: Vec<RuleFinding>,
    pub info: Vec<RuleFinding>,
    pub features: FrameFeatures,
    pub overlay: OverlayData,
}

impl FrameReport {
    pub fn to_json(&self) -> Value {
        json!({
            "subject": self.subject,
            "subject_box": self.subject_box.map(round4),
            "horizon_y": self.horizon_y.map(r1),
            "warning_count": self.warnings.len(),
            "warnings": self.warnings,
            "info": self.info,
        })
    }
}

fn r1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn r2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn r3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn round2(p: [f64; 2]) -> [f64; 2] {
    [r1(p[0]), r1(p[1])]
}

fn round4(b: [f64; 4]) -> [f64; 4] {
    [r1(b[0]), r1(b[1]), r1(b[2]), r1(b[3])]
}

#[inline]
fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Perceived luminance in `[0, 1]` from sRGB triplet.
#[inline]
fn luma_srgb(r: f32, g: f32, b: f32) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// Approximate OkLab `[L, a, b]` from sRGB `[0..1]`.
fn srgb_to_oklab(r: f32, g: f32, b: f32) -> [f64; 3] {
    let rl = f64::from(srgb_to_linear(r));
    let gl = f64::from(srgb_to_linear(g));
    let bl = f64::from(srgb_to_linear(b));
    let l = (0.4122214708 * rl + 0.5363325363 * gl + 0.0514459929 * bl).cbrt();
    let m = (0.2119034982 * rl + 0.6806995451 * gl + 0.1073969566 * bl).cbrt();
    let s = (0.0883024619 * rl + 0.2817188376 * gl + 0.6299787005 * bl).cbrt();
    [
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    ]
}

/// Separable box blur (2 passes approximates Gaussian cleanly and fast).
fn blur_luma(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0.0f32; w * h];
    let mut dst = vec![0.0f32; w * h];
    let mut cur = src.to_vec();
    for _pass in 0..2 {
        // Horizontal
        for y in 0..h {
            let row = y * w;
            let mut acc = 0.0f32;
            let mut cnt = 0usize;
            for x in 0..=radius.min(w - 1) {
                acc += cur[row + x];
                cnt += 1;
            }
            for x in 0..w {
                tmp[row + x] = acc / cnt as f32;
                let add_x = x + radius + 1;
                if add_x < w {
                    acc += cur[row + add_x];
                    cnt += 1;
                }
                if x >= radius {
                    acc -= cur[row + x - radius];
                    cnt -= 1;
                }
            }
        }
        // Vertical
        for x in 0..w {
            let mut acc = 0.0f32;
            let mut cnt = 0usize;
            for y in 0..=radius.min(h - 1) {
                acc += tmp[y * w + x];
                cnt += 1;
            }
            for y in 0..h {
                dst[y * w + x] = acc / cnt as f32;
                let add_y = y + radius + 1;
                if add_y < h {
                    acc += tmp[add_y * w + x];
                    cnt += 1;
                }
                if y >= radius {
                    acc -= tmp[(y - radius) * w + x];
                    cnt -= 1;
                }
            }
        }
        std::mem::swap(&mut cur, &mut dst);
    }
    cur
}

/// Exact 3-level Otsu thresholding on a 64-bin luminance histogram -> `(t1, t2)` in `[0, 1]`.
fn otsu_three_levels(blurred: &[f32]) -> (f32, f32) {
    const BINS: usize = 64;
    let mut hist = [0.0f64; BINS];
    for &v in blurred {
        let b = ((v.clamp(0.0, 0.9999)) * BINS as f32) as usize;
        hist[b] += 1.0;
    }
    let total = blurred.len().max(1) as f64;
    for h in &mut hist {
        *h /= total;
    }
    let mut best_var = -1.0f64;
    let mut best_t1 = 21usize;
    let mut best_t2 = 42usize;

    let mut w0 = 0.0;
    let mut m0_sum = 0.0;
    for t1 in 1..BINS - 2 {
        w0 += hist[t1 - 1];
        m0_sum += (t1 - 1) as f64 * hist[t1 - 1];
        if w0 < 1e-6 {
            continue;
        }
        let mut w1 = 0.0;
        let mut m1_sum = 0.0;
        for t2 in (t1 + 1)..(BINS - 1) {
            w1 += hist[t2 - 1];
            m1_sum += (t2 - 1) as f64 * hist[t2 - 1];
            let w2 = (1.0 - w0 - w1).max(0.0);
            if w1 < 1e-6 || w2 < 1e-6 {
                continue;
            }
            let total_mean: f64 = hist.iter().enumerate().map(|(i, &p)| i as f64 * p).sum();
            let mu0 = m0_sum / w0;
            let mu1 = m1_sum / w1;
            let mu2 = (total_mean - m0_sum - m1_sum) / w2;
            let var = w0 * (mu0 - total_mean).powi(2)
                + w1 * (mu1 - total_mean).powi(2)
                + w2 * (mu2 - total_mean).powi(2);
            if var > best_var {
                best_var = var;
                best_t1 = t1;
                best_t2 = t2;
            }
        }
    }
    (best_t1 as f32 / BINS as f32, best_t2 as f32 / BINS as f32)
}

/// Largest connected component shares for the 3-grey map (downsampled for speed).
fn three_grey_mass_hierarchy(greys: &[u8], w: usize, h: usize) -> Vec<f64> {
    let step = (w.max(h) / 96).max(1);
    let gw = w.div_ceil(step);
    let gh = h.div_ceil(step);
    let mut grid = vec![0u8; gw * gh];
    for gy in 0..gh {
        let sy = (gy * step).min(h - 1);
        for gx in 0..gw {
            let sx = (gx * step).min(w - 1);
            grid[gy * gw + gx] = greys[sy * w + sx];
        }
    }
    let mut visited = vec![false; gw * gh];
    let mut areas = Vec::new();
    let total = (gw * gh).max(1) as f64;
    let mut stack = Vec::new();
    for i in 0..grid.len() {
        if visited[i] {
            continue;
        }
        let label = grid[i];
        visited[i] = true;
        stack.push(i);
        let mut count = 0usize;
        while let Some(curr) = stack.pop() {
            count += 1;
            let cx = curr % gw;
            let cy = curr / gw;
            let neighbors = [
                (cx > 0).then_some(curr.wrapping_sub(1)),
                (cx + 1 < gw).then_some(curr + 1),
                (cy > 0).then_some(curr.wrapping_sub(gw)),
                (cy + 1 < gh).then_some(curr + gw),
            ];
            for nb in neighbors.into_iter().flatten() {
                if !visited[nb] && grid[nb] == label {
                    visited[nb] = true;
                    stack.push(nb);
                }
            }
        }
        areas.push(count as f64 / total);
    }
    areas.sort_by(|a, b| b.total_cmp(a));
    areas
}

/// Computes Sobel `(gx, gy, mag)` on luminance.
fn sobel(luma: &[f32], w: usize, h: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut gx = vec![0.0f32; w * h];
    let mut gy = vec![0.0f32; w * h];
    let mut mag = vec![0.0f32; w * h];
    if w < 3 || h < 3 {
        return (gx, gy, mag);
    }
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let at = |xx: usize, yy: usize| luma[yy * w + xx];
            let dx = -at(x - 1, y - 1) + at(x + 1, y - 1)
                - 2.0 * at(x - 1, y) + 2.0 * at(x + 1, y)
                - at(x - 1, y + 1) + at(x + 1, y + 1);
            let dy = -at(x - 1, y - 1) - 2.0 * at(x, y - 1) - at(x + 1, y - 1)
                + at(x - 1, y + 1) + 2.0 * at(x, y + 1) + at(x + 1, y + 1);
            let idx = y * w + x;
            gx[idx] = dx * 0.25;
            gy[idx] = dy * 0.25;
            mag[idx] = (gx[idx] * gx[idx] + gy[idx] * gy[idx]).sqrt();
        }
    }
    (gx, gy, mag)
}

/// Estimates dominant leading line segments on a coarse grid and tests convergence to `focus`.
fn detect_leading_lines(
    gx: &[f32],
    gy: &[f32],
    mag: &[f32],
    w: usize,
    h: usize,
    focus: [f64; 2],
) -> (Vec<LineSeg>, f64) {
    let cols = 12usize;
    let rows = 8usize;
    let cw = (w / cols).max(1);
    let ch = (h / rows).max(1);
    let mut segs = Vec::new();
    for ry in 0..rows {
        for rx in 0..cols {
            let x0 = rx * cw;
            let y0 = ry * ch;
            let x1 = ((rx + 1) * cw).min(w);
            let y1 = ((ry + 1) * ch).min(h);
            // Structure tensor over cell to get dominant edge tangent
            let (mut sxx, mut syy, mut sxy, mut sum_m) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            let mut count = 0usize;
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = y * w + x;
                    let m = f64::from(mag[i]);
                    if m < 0.04 {
                        continue;
                    }
                    let dx = f64::from(gx[i]);
                    let dy = f64::from(gy[i]);
                    sxx += dx * dx;
                    syy += dy * dy;
                    sxy += dx * dy;
                    sum_m += m;
                    count += 1;
                }
            }
            if count < 6 {
                continue;
            }
            let trace = sxx + syy;
            let diff = sxx - syy;
            let disc = (diff * diff + 4.0 * sxy * sxy).sqrt();
            let l1 = 0.5 * (trace + disc);
            let l2 = 0.5 * (trace - disc);
            let coherence = if l1 + l2 > 1e-9 { (l1 - l2) / (l1 + l2) } else { 0.0 };
            if coherence < 0.52 {
                continue;
            }
            // Gradient angle; edge tangent is perpendicular
            let grad_angle = 0.5 * (2.0 * sxy).atan2(diff);
            let tang_angle = grad_angle + std::f64::consts::FRAC_PI_2;
            let tx = tang_angle.cos();
            let ty = tang_angle.sin();
            let cx = ((x0 + x1) as f64 * 0.5 / w as f64) * 100.0;
            let cy = ((y0 + y1) as f64 * 0.5 / h as f64) * 100.0;
            // Distance from focus point to infinite line through (cx, cy) along (tx, ty)
            let vx = focus[0] - cx;
            let vy = focus[1] - cy;
            let dist_to_focus = (vx * ty - vy * tx).abs();
            let dist_from_cell = vx.hypot(vy);
            // Ignore cells right on top of the focus center
            if dist_from_cell < 8.0 {
                continue;
            }
            let hits_focus = dist_to_focus <= 10.5;
            let len = 6.5;
            segs.push(LineSeg {
                x0: (cx - tx * len).clamp(0.0, 100.0),
                y0: (cy - ty * len).clamp(0.0, 100.0),
                x1: (cx + tx * len).clamp(0.0, 100.0),
                y1: (cy + ty * len).clamp(0.0, 100.0),
                strength: (sum_m / count as f64) * coherence,
                hits_focus,
            });
        }
    }
    segs.sort_by(|a, b| b.strength.total_cmp(&a.strength));
    segs.truncate(18);
    let total_w: f64 = segs.iter().map(|s| s.strength).sum();
    let hit_w: f64 = segs.iter().filter(|s| s.hits_focus).map(|s| s.strength).sum();
    let convergence = if total_w > 1e-6 { hit_w / total_w } else { 0.0 };
    (segs, convergence)
}

/// Estimates a salient focal box when no object IDs are available (for standalone PNGs).
fn estimate_salient_box(luma: &[f32], mag: &[f32], w: usize, h: usize) -> [f64; 4] {
    let cols = 16usize;
    let rows = 12usize;
    let cw = (w / cols).max(1);
    let ch = (h / rows).max(1);
    let mean_luma = luma.iter().map(|&v| f64::from(v)).sum::<f64>() / luma.len().max(1) as f64;
    let mut scores = vec![0.0f64; cols * rows];
    let mut max_s = 0.0f64;
    for ry in 0..rows {
        for rx in 0..cols {
            let x0 = rx * cw;
            let y0 = ry * ch;
            let x1 = ((rx + 1) * cw).min(w);
            let y1 = ((ry + 1) * ch).min(h);
            let mut sum_m = 0.0;
            let mut sum_l = 0.0;
            let mut n = 0usize;
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = y * w + x;
                    sum_m += f64::from(mag[i]);
                    sum_l += f64::from(luma[i]);
                    n += 1;
                }
            }
            if n == 0 {
                continue;
            }
            let avg_m = sum_m / n as f64;
            let avg_l = sum_l / n as f64;
            // Mild centre prior for fallback image-only mode
            let cx = (rx as f64 + 0.5) / cols as f64 - 0.5;
            let cy = (ry as f64 + 0.5) / rows as f64 - 0.5;
            let prior = 1.0 - 0.35 * (cx * cx + cy * cy).sqrt();
            let s = (avg_m * 1.6 + (avg_l - mean_luma).abs()) * prior;
            scores[ry * cols + rx] = s;
            if s > max_s {
                max_s = s;
            }
        }
    }
    let thresh = max_s * 0.55;
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (cols, rows, 0usize, 0usize);
    for ry in 0..rows {
        for rx in 0..cols {
            if scores[ry * cols + rx] >= thresh {
                min_x = min_x.min(rx);
                min_y = min_y.min(ry);
                max_x = max_x.max(rx + 1);
                max_y = max_y.max(ry + 1);
            }
        }
    }
    if min_x >= max_x || min_y >= max_y {
        return [35.0, 30.0, 65.0, 70.0];
    }
    [
        min_x as f64 / cols as f64 * 100.0,
        min_y as f64 / rows as f64 * 100.0,
        max_x as f64 / cols as f64 * 100.0,
        max_y as f64 / rows as f64 * 100.0,
    ]
}

fn repair_wish_or_camera(ctx: Option<&WishContext>, kind: &str, val: f64) -> Option<String> {
    let ctx = ctx?;
    let shot = &ctx.shot;
    let step = &ctx.key_suffix;
    match kind {
        "horizon_y" if ctx.uses_wishes => Some(format!(
            "rendom scene set {shot}.camera{step}.want.horizon_y {:.0} --dry-run",
            val.clamp(15.0, 82.0)
        )),
        "height" if ctx.uses_wishes => {
            let sub = ctx.subject_wish_name.as_deref()?;
            Some(format!(
                "rendom scene set {shot}.camera{step}.want.{sub}.height {:.0} --dry-run",
                val.clamp(12.0, 80.0)
            ))
        }
        "x" if ctx.uses_wishes => {
            let sub = ctx.subject_wish_name.as_deref()?;
            Some(format!(
                "rendom scene set {shot}.camera{step}.want.{sub}.x {:.0} --dry-run",
                val.clamp(22.0, 78.0)
            ))
        }
        "eye_z" if ctx.uses_wishes => Some(format!(
            "rendom scene set {shot}.camera{step}.eye_z {:.2} --dry-run",
            val
        )),
        "light_side" => {
            let light = ctx.key_light_name.as_deref().unwrap_or("sun");
            Some(format!(
                "rendom scene set looks.{light}.values.direction [0.82,-0.42,0.38] --dry-run"
            ))
        }
        "light_strength" => {
            let light = ctx.key_light_name.as_deref().unwrap_or("sun");
            Some(format!(
                "rendom scene set looks.{light}.values.strength {:.1} --dry-run",
                val
            ))
        }
        _ => Some(format!("rendom compose find --subject {}", ctx.subject_wish_name.as_deref().unwrap_or("subject"))),
    }
}

/// Runs all composition rules over one frame. Never returns a single total beauty score.
pub fn analyze_frame(input: &AnalyzeInput) -> FrameReport {
    let w = input.width as usize;
    let h = input.height as usize;
    let n_px = w * h;
    let thr = input.thresholds;
    let mut warnings = Vec::new();
    let mut info = Vec::new();
    let mut features = FrameFeatures::default();

    // 1. Luminance + Sobel gradients
    let mut luma = Vec::with_capacity(n_px);
    for i in 0..n_px {
        let r = input.rgb[i * 3];
        let g = input.rgb[i * 3 + 1];
        let b = input.rgb[i * 3 + 2];
        luma.push(luma_srgb(r, g, b));
    }
    let (gx, gy, mag) = sobel(&luma, w, h);

    // 2. Dynamic range (p05..p95) and 3-grey squint map (Notan)
    let mut sorted_luma = luma.clone();
    sorted_luma.sort_by(|a, b| a.total_cmp(b));
    let p05 = f64::from(sorted_luma[(n_px * 5 / 100).min(n_px.saturating_sub(1))]);
    let p95 = f64::from(sorted_luma[(n_px * 95 / 100).min(n_px.saturating_sub(1))]);
    let luma_range = (p95 - p05).max(0.0);
    features.luma_range = luma_range;

    let blur_r = ((w.max(h) as f64) * 0.022).round().max(2.0) as usize;
    let blurred = blur_luma(&luma, w, h, blur_r);
    let (t1, t2) = otsu_three_levels(&blurred);
    let mut three_greys = vec![0u8; n_px];
    let mut counts = [0usize; 3];
    for (i, &v) in blurred.iter().enumerate() {
        let g = if v < t1 {
            0
        } else if v < t2 {
            1
        } else {
            2
        };
        three_greys[i] = g;
        counts[g as usize] += 1;
    }
    let dark_share = counts[0] as f64 / n_px.max(1) as f64;
    let mid_share = counts[1] as f64 / n_px.max(1) as f64;
    let light_share = counts[2] as f64 / n_px.max(1) as f64;
    features.dark_share = dark_share;
    features.mid_share = mid_share;
    features.light_share = light_share;

    let value_masses_finding = RuleFinding {
        rule: "value_masses".into(),
        level: if luma_range < thr.min_luma_range {
            Severity::Warning
        } else {
            Severity::Info
        },
        value: json!({
            "dark_share": r3(dark_share),
            "mid_share": r3(mid_share),
            "light_share": r3(light_share),
            "luma_range": r3(luma_range),
            "thresholds": [r3(f64::from(t1)), r3(f64::from(t2))],
        }),
        place: [50.0, 50.0],
        region: None,
        advice: if luma_range < thr.min_luma_range {
            format!(
                "Value range is collapsed ({:.2}); move the key light to a raking side angle so light and shadow masses separate.",
                luma_range
            )
        } else {
            format!(
                "Three-grey squint split is {:.0}% dark / {:.0}% mid / {:.0}% light (range {:.2}).",
                dark_share * 100.0,
                mid_share * 100.0,
                light_share * 100.0,
                luma_range
            )
        },
        command: if luma_range < thr.min_luma_range {
            repair_wish_or_camera(input.wish_ctx.as_ref(), "light_side", 0.0)
        } else {
            None
        },
    };
    if value_masses_finding.level == Severity::Warning {
        warnings.push(value_masses_finding);
    } else {
        info.push(value_masses_finding);
    }

    // 3. Big / middle / small mass hierarchy
    let mass_areas = three_grey_mass_hierarchy(&three_greys, w, h);
    let m1 = mass_areas.first().copied().unwrap_or(0.0);
    let m2 = mass_areas.get(1).copied().unwrap_or(0.0);
    let m3 = mass_areas.get(2).copied().unwrap_or(0.0);
    info.push(RuleFinding {
        rule: "scale_hierarchy".into(),
        level: Severity::Info,
        value: json!({
            "largest_mass": r3(m1),
            "second_mass": r3(m2),
            "third_mass": r3(m3),
            "ratio_1_to_2": r2(if m2 > 1e-4 { m1 / m2 } else { 99.0 }),
        }),
        place: [50.0, 50.0],
        region: None,
        advice: if m1 < 0.25 {
            "Value masses are broken into small fragments; simplify lighting or step back so one big mass anchors the frame.".into()
        } else if (m1 - m2).abs() < 0.06 && m2 > 0.25 {
            "Two largest value masses are nearly equal in area; shift horizon or framing so one clearly dominates.".into()
        } else {
            format!(
                "Mass hierarchy reads {:.0}% / {:.0}% / {:.0}% across the three largest tonal shapes.",
                m1 * 100.0,
                m2 * 100.0,
                m3 * 100.0
            )
        },
        command: None,
    });

    // 4. Subject mask & screen box (exact from `ids`, or projected WorldBox, or salient box for PNG)
    let mut subject_mask = vec![false; n_px];
    let mut subject_pixels = 0usize;
    let (mut sx0, mut sy0, mut sx1, mut sy1) = (w, h, 0usize, 0usize);
    let mut sum_sx = 0.0f64;
    let mut sum_sy = 0.0f64;
    if let Some(ids) = &input.ids
        && !input.subject_ids.is_empty()
    {
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let oid = ids[i * 2];
                if input.subject_ids.contains(&oid) {
                    subject_mask[i] = true;
                    subject_pixels += 1;
                    sx0 = sx0.min(x);
                    sy0 = sy0.min(y);
                    sx1 = sx1.max(x + 1);
                    sy1 = sy1.max(y + 1);
                    sum_sx += x as f64;
                    sum_sy += y as f64;
                }
            }
        }
    }

    let aspect = w as f32 / h.max(1) as f32;
    let projected_box: Option<ScreenBox> = input
        .camera
        .as_ref()
        .and_then(|cam| project_boxes_camera(&input.subject_world_boxes, cam, aspect));

    let subject_box: Option<[f64; 4]> = if subject_pixels > 0 {
        Some([
            sx0 as f64 / w as f64 * 100.0,
            sy0 as f64 / h as f64 * 100.0,
            sx1 as f64 / w as f64 * 100.0,
            sy1 as f64 / h as f64 * 100.0,
        ])
    } else if let Some(pb) = projected_box {
        Some([pb.x0, pb.y0, pb.x1, pb.y1])
    } else if let Some(fp) = input.focus_point {
        Some([
            (fp[0] - 8.0).clamp(0.0, 100.0),
            (fp[1] - 8.0).clamp(0.0, 100.0),
            (fp[0] + 8.0).clamp(0.0, 100.0),
            (fp[1] + 8.0).clamp(0.0, 100.0),
        ])
    } else if input.ids.is_none() {
        Some(estimate_salient_box(&luma, &mag, w, h))
    } else {
        None
    };

    let subject_area = subject_pixels as f64 / n_px.max(1) as f64;
    features.subject_box = subject_box;
    features.subject_area = subject_area;

    // Missing / occluded subject check (only when a named subject with IDs was given)
    if input.ids.is_some() && !input.subject_ids.is_empty() && subject_area < thr.min_subject_area {
        warnings.push(RuleFinding {
            rule: "subject_missing".into(),
            level: Severity::Warning,
            value: json!({
                "visible_share": r3(subject_area),
                "projected_box": projected_box.map(|b| round4(b.to_array())),
            }),
            place: projected_box
                .map(|b| round2([b.mid_x().clamp(0.0, 100.0), b.mid_y().clamp(0.0, 100.0)]))
                .unwrap_or([50.0, 50.0]),
            region: projected_box.map(|b| round4(b.to_array())),
            advice: format!(
                "Subject \"{}\" covers only {:.2}% of the frame (off-frame or occluded); orbit or pull the camera back.",
                input.subject_name.as_deref().unwrap_or("subject"),
                subject_area * 100.0
            ),
            command: repair_wish_or_camera(input.wish_ctx.as_ref(), "height", 35.0),
        });
    }

    let focus_center = if subject_pixels > 0 {
        [
            sum_sx / subject_pixels as f64 / w as f64 * 100.0,
            sum_sy / subject_pixels as f64 / h as f64 * 100.0,
        ]
    } else if let Some(fp) = input.focus_point {
        fp
    } else if let Some(b) = subject_box {
        [0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])]
    } else {
        [50.0, 50.0]
    };
    features.subject_x = focus_center[0];
    features.subject_y = focus_center[1];
    features.subject_height = subject_box.map_or(0.0, |b| (b[3] - b[1]).max(0.0));

    // Horizon line (exact from camera)
    let horizon_y = input
        .horizon_y
        .or_else(|| input.camera.as_ref().map(horizon_y_camera).filter(|v| v.is_finite()));
    features.horizon_y = horizon_y.unwrap_or(50.0);

    // 5. Edges, headroom, and tangents
    if let Some(sb) = subject_box {
        let clipped_top = projected_box.is_some_and(|p| p.y0 < -0.5)
            || (subject_pixels > 0 && sy0 == 0 && (sb[3] - sb[1]) < 85.0);
        let clipped_bottom = projected_box.is_some_and(|p| p.y1 > 100.5);
        let clipped_left = projected_box.is_some_and(|p| p.x0 < -0.5);
        let clipped_right = projected_box.is_some_and(|p| p.x1 > 100.5);

        if clipped_top && (input.subject_is_person || input.subject_name.is_some()) {
            let target_h = (features.subject_height * 0.82).clamp(20.0, 75.0);
            let sides: Vec<&str> = [
                clipped_top.then_some("top"),
                clipped_bottom.then_some("bottom"),
                clipped_left.then_some("left"),
                clipped_right.then_some("right"),
            ]
            .into_iter()
            .flatten()
            .collect();
            warnings.push(RuleFinding {
                rule: "headroom_cut".into(),
                level: Severity::Warning,
                value: json!({
                    "top_y": r1(sb[1]),
                    "clipped_sides": sides,
                }),
                place: round2([focus_center[0].clamp(0.0, 100.0), 1.0]),
                region: Some(round4(sb)),
                advice: "The top of the subject is cut by the upper frame edge; reduce subject height or tilt up to leave clean headroom.".into(),
                command: repair_wish_or_camera(input.wish_ctx.as_ref(), "height", target_h),
            });
        } else if input.subject_is_person && sb[1] > 0.0 && sb[1] < thr.min_person_headroom_pts {
            let target_h = (features.subject_height * 0.88).clamp(18.0, 78.0);
            warnings.push(RuleFinding {
                rule: "headroom_cut".into(),
                level: Severity::Warning,
                value: json!({ "headroom_pts": r1(sb[1]) }),
                place: round2([focus_center[0], sb[1]]),
                region: Some(round4(sb)),
                advice: format!(
                    "Only {:.1} pts of headroom above the figure; give at least 4–8 pts above the head.",
                    sb[1]
                ),
                command: repair_wish_or_camera(input.wish_ctx.as_ref(), "height", target_h),
            });
        }

        // Frame-edge kiss (touching within 0.2..1.5 pts without clean margin or intentional bleed)
        let margins = [
            ("left", sb[0], [sb[0], focus_center[1]]),
            ("right", 100.0 - sb[2], [sb[2], focus_center[1]]),
            ("top", sb[1], [focus_center[0], sb[1]]),
            ("bottom", 100.0 - sb[3], [focus_center[0], sb[3]]),
        ];
        if let Some((side, margin, pt)) = margins
            .into_iter()
            .find(|(_, m, _)| *m > 0.15 && *m < thr.edge_kiss_pts)
        {
            let cmd = match side {
                "left" => repair_wish_or_camera(input.wish_ctx.as_ref(), "x", (focus_center[0] + 6.0).min(68.0)),
                "right" => repair_wish_or_camera(input.wish_ctx.as_ref(), "x", (focus_center[0] - 6.0).max(32.0)),
                _ => repair_wish_or_camera(input.wish_ctx.as_ref(), "height", (features.subject_height * 0.9).max(15.0)),
            };
            warnings.push(RuleFinding {
                rule: "edge_kiss".into(),
                level: Severity::Warning,
                value: json!({ "edge": side, "margin_pts": r1(margin) }),
                place: round2(pt),
                region: Some(round4(sb)),
                advice: format!(
                    "Subject grazes the {side} frame edge ({margin:.1} pts); either step back for breathing room or commit to a deliberate crop."
                ),
                command: cmd,
            });
        }

        // Horizon tangent through top of subject or person's neck
        if let Some(hy) = horizon_y {
            let sub_h = (sb[3] - sb[1]).max(1.0);
            let neck_y = sb[1] + 0.16 * sub_h;
            let top_dist = (hy - sb[1]).abs();
            let neck_dist = if input.subject_is_person {
                (hy - neck_y).abs()
            } else {
                f64::INFINITY
            };
            if neck_dist < thr.horizon_tangent_pts {
                let better_hz = if hy < 50.0 { (hy - 12.0).max(22.0) } else { (hy + 12.0).min(74.0) };
                warnings.push(RuleFinding {
                    rule: "horizon_tangent".into(),
                    level: Severity::Warning,
                    value: json!({ "horizon_y": r1(hy), "neck_y": r1(neck_y), "gap_pts": r1(neck_dist) }),
                    place: round2([focus_center[0], neck_y]),
                    region: Some(round4(sb)),
                    advice: format!(
                        "Horizon ({hy:.1}) slices across the subject's neck ({neck_y:.1}); raise or lower camera eye_z or shift horizon_y."
                    ),
                    command: repair_wish_or_camera(input.wish_ctx.as_ref(), "horizon_y", better_hz),
                });
            } else if top_dist < thr.horizon_tangent_pts && sub_h > 8.0 {
                let better_hz = if sb[1] > 35.0 { (hy + 10.0).min(72.0) } else { (hy - 10.0).max(20.0) };
                warnings.push(RuleFinding {
                    rule: "horizon_tangent".into(),
                    level: Severity::Warning,
                    value: json!({ "horizon_y": r1(hy), "subject_top_y": r1(sb[1]), "gap_pts": r1(top_dist) }),
                    place: round2([focus_center[0], sb[1]]),
                    region: Some(round4(sb)),
                    advice: format!(
                        "Horizon ({hy:.1}) forms a tangent with the top of the subject ({:.1}); separate them by raising/lowering eye_z or horizon_y.",
                        sb[1]
                    ),
                    command: repair_wish_or_camera(input.wish_ctx.as_ref(), "horizon_y", better_hz),
                });
            }
        }
    }

    // 6. Focus light, contrast, rim, silhouette contrast, and colour contrast against surrounding ring
    if let Some(sb) = subject_box {
        let bx0 = ((sb[0] / 100.0 * w as f64).floor().max(0.0) as usize).min(w.saturating_sub(1));
        let by0 = ((sb[1] / 100.0 * h as f64).floor().max(0.0) as usize).min(h.saturating_sub(1));
        let bx1 = ((sb[2] / 100.0 * w as f64).ceil() as usize).clamp(bx0 + 1, w);
        let by1 = ((sb[3] / 100.0 * h as f64).ceil() as usize).clamp(by0 + 1, h);
        let bw = (bx1 - bx0).max(1);
        let bh = (by1 - by0).max(1);
        let pad_x = (bw / 2).max(w / 12);
        let pad_y = (bh / 2).max(h / 12);
        let rx0 = bx0.saturating_sub(pad_x);
        let ry0 = by0.saturating_sub(pad_y);
        let rx1 = (bx1 + pad_x).min(w);
        let ry1 = (by1 + pad_y).min(h);

        let use_mask = subject_pixels >= 16;
        let mut sub_luma = Vec::new();
        let mut ring_luma = Vec::new();
        let mut sub_lab = [0.0f64; 3];
        let mut ring_lab = [0.0f64; 3];
        let mut sub_cnt = 0usize;
        let mut ring_cnt = 0usize;
        let mut boundary_contrast_sum = 0.0f64;
        let mut boundary_rim_sum = 0.0f64;
        let mut boundary_cnt = 0usize;

        for y in ry0..ry1 {
            for x in rx0..rx1 {
                let i = y * w + x;
                let inside = if use_mask {
                    subject_mask[i]
                } else {
                    x >= bx0 && x < bx1 && y >= by0 && y < by1
                };
                let l = f64::from(luma[i]);
                let lab = srgb_to_oklab(input.rgb[i * 3], input.rgb[i * 3 + 1], input.rgb[i * 3 + 2]);
                if inside {
                    sub_luma.push(l);
                    for c in 0..3 {
                        sub_lab[c] += lab[c];
                    }
                    sub_cnt += 1;
                    // Check silhouette boundary against 2px neighbour outside mask
                    if use_mask && x >= 2 && x + 2 < w && y >= 2 && y + 2 < h {
                        for (nx, ny) in [(x - 2, y), (x + 2, y), (x, y - 2), (x, y + 2)] {
                            let ni = ny * w + nx;
                            if !subject_mask[ni] {
                                let nl = f64::from(luma[ni]);
                                boundary_contrast_sum += (l - nl).abs();
                                if l > nl {
                                    boundary_rim_sum += l - nl;
                                }
                                boundary_cnt += 1;
                                break;
                            }
                        }
                    }
                } else {
                    ring_luma.push(l);
                    for c in 0..3 {
                        ring_lab[c] += lab[c];
                    }
                    ring_cnt += 1;
                }
            }
        }

        let mean_std = |vals: &[f64]| -> (f64, f64) {
            if vals.is_empty() {
                return (0.0, 0.0);
            }
            let m = vals.iter().sum::<f64>() / vals.len() as f64;
            let v = vals.iter().map(|x| (x - m).powi(2)).sum::<f64>() / vals.len() as f64;
            (m, v.sqrt())
        };
        let (sub_mean, sub_std) = mean_std(&sub_luma);
        let (ring_mean, ring_std) = mean_std(&ring_luma);
        let luma_delta = sub_mean - ring_mean;
        let contrast_ratio = if ring_std > 1e-4 { sub_std / ring_std } else { 1.0 };
        let rim_contrast = if boundary_cnt > 0 {
            boundary_rim_sum / boundary_cnt as f64
        } else {
            (sub_mean - ring_mean).max(0.0)
        };
        let sil_contrast = if boundary_cnt > 0 {
            boundary_contrast_sum / boundary_cnt as f64
        } else {
            (sub_mean - ring_mean).abs() + 0.5 * sub_std
        };
        features.focus_luma_delta = luma_delta;
        features.focus_contrast_ratio = contrast_ratio;
        features.rim_contrast = rim_contrast;
        features.silhouette_contrast = sil_contrast;

        // Focus darker AND flatter than a busier/brighter surround (never penalizes a clean dark silhouette against a smooth bright sky).
        let is_clean_sky_silhouette = sub_mean < 0.14 && ring_mean > 0.55 && ring_std < 0.14;
        let dark_and_flat = !is_clean_sky_silhouette
            && luma_delta < -thr.focus_darker_delta
            && contrast_ratio < thr.focus_flatter_ratio
            && sub_std < 0.08
            && ring_std > 0.06;
        let focus_light_finding = RuleFinding {
            rule: "focus_light".into(),
            level: if dark_and_flat {
                Severity::Warning
            } else {
                Severity::Info
            },
            value: json!({
                "subject_luma": r3(sub_mean),
                "surround_luma": r3(ring_mean),
                "subject_contrast": r3(sub_std),
                "surround_contrast": r3(ring_std),
                "rim_contrast": r3(rim_contrast),
            }),
            place: round2(focus_center),
            region: Some(round4(sb)),
            advice: if dark_and_flat {
                "Focus is both darker and flatter than its surroundings; rotate key light or add rim/backlight to lift the subject.".into()
            } else {
                format!(
                    "Focus luma {:.2} vs surround {:.2} (contrast {:.2} vs {:.2}, rim {:.2}).",
                    sub_mean, ring_mean, sub_std, ring_std, rim_contrast
                )
            },
            command: if dark_and_flat {
                repair_wish_or_camera(input.wish_ctx.as_ref(), "light_side", 0.0)
            } else {
                None
            },
        };
        if focus_light_finding.level == Severity::Warning {
            warnings.push(focus_light_finding);
        } else {
            info.push(focus_light_finding);
        }

        // Silhouette readability in black / boundary separation (calibrated on 72 museum artworks:
        // lost-and-found edges are intentional in fine art, so this stays Info rather than Warning).
        if use_mask && boundary_cnt >= 10 {
            let solidity = subject_pixels as f64 / (bw * bh).max(1) as f64;
            let merged = sil_contrast < thr.min_silhouette_contrast;
            info.push(RuleFinding {
                rule: "silhouette".into(),
                level: Severity::Info,
                value: json!({
                    "boundary_contrast": r3(sil_contrast),
                    "solidity": r3(solidity),
                    "area_share": r3(subject_area),
                }),
                place: round2(focus_center),
                region: Some(round4(sb)),
                advice: if merged {
                    format!(
                        "Subject silhouette blends softly into its background (edge contrast {:.3}); add rim light or contrast backdrop if a hard cutout is wanted.",
                        sil_contrast
                    )
                } else {
                    format!(
                        "Silhouette separates cleanly from background (edge contrast {:.2}, fill {:.0}%).",
                        sil_contrast,
                        solidity * 100.0
                    )
                },
                command: if merged {
                    repair_wish_or_camera(input.wish_ctx.as_ref(), "light_side", 0.0)
                } else {
                    None
                },
            });
        }

        // Colour contrast at focus (OkLab delta)
        if sub_cnt > 0 && ring_cnt > 0 {
            let sm = [sub_lab[0] / sub_cnt as f64, sub_lab[1] / sub_cnt as f64, sub_lab[2] / sub_cnt as f64];
            let rm = [ring_lab[0] / ring_cnt as f64, ring_lab[1] / ring_cnt as f64, ring_lab[2] / ring_cnt as f64];
            let chroma_delta = ((sm[1] - rm[1]).powi(2) + (sm[2] - rm[2]).powi(2)).sqrt();
            let lab_delta = ((sm[0] - rm[0]).powi(2) + chroma_delta * chroma_delta).sqrt();
            features.colour_delta = lab_delta;
            info.push(RuleFinding {
                rule: "focus_colour".into(),
                level: Severity::Info,
                value: json!({
                    "oklab_delta": r3(lab_delta),
                    "chroma_delta": r3(chroma_delta),
                }),
                place: round2(focus_center),
                region: Some(round4(sb)),
                advice: if chroma_delta < 0.03 {
                    "Subject and immediate surround share nearly the same hue/chroma; value and light carry the separation.".into()
                } else {
                    format!("Clear hue/chroma separation at focus (OkLab chroma delta {:.3}).", chroma_delta)
                },
                command: None,
            });
        }
    }

    // 7. Lead room (when facing or motion direction is known)
    if let (Some(sb), Some(dir_x)) = (subject_box, input.subject_facing_x)
        && dir_x.abs() > 0.25
    {
        let lead = if dir_x > 0.0 { 100.0 - sb[2] } else { sb[0] };
        let behind = if dir_x > 0.0 { sb[0] } else { 100.0 - sb[2] };
        let tight = lead < thr.min_lead_room_pts && behind > lead + 12.0;
        let target_x = if dir_x > 0.0 { 34.0 } else { 66.0 };
        let lead_finding = RuleFinding {
            rule: "lead_room".into(),
            level: if tight { Severity::Warning } else { Severity::Info },
            value: json!({
                "direction": if dir_x > 0.0 { "right" } else { "left" },
                "lead_room_pts": r1(lead),
                "behind_pts": r1(behind),
            }),
            place: round2([if dir_x > 0.0 { sb[2] } else { sb[0] }, focus_center[1]]),
            region: Some(round4(sb)),
            advice: if tight {
                format!(
                    "Subject faces/moves into the frame edge with only {:.1} pts of lead room; shift subject toward x={:.0}.",
                    lead, target_x
                )
            } else {
                format!("Lead room ahead of facing/motion is {:.1} pts.", lead)
            },
            command: if tight {
                repair_wish_or_camera(input.wish_ctx.as_ref(), "x", target_x)
            } else {
                None
            },
        };
        if lead_finding.level == Severity::Warning {
            warnings.push(lead_finding);
        } else {
            info.push(lead_finding);
        }
    }

    // 8. Balance of visual weight (fulcrum)
    let mean_l = luma.iter().map(|&v| f64::from(v)).sum::<f64>() / n_px.max(1) as f64;
    let (mut wx_sum, mut wy_sum, mut w_sum) = (0.0f64, 0.0f64, 0.0f64);
    let step = (w.max(h) / 120).max(1);
    for y in (0..h).step_by(step) {
        for x in (0..w).step_by(step) {
            let i = y * w + x;
            let weight = (f64::from(luma[i]) - mean_l).abs() + 1.4 * f64::from(mag[i]);
            wx_sum += weight * (x as f64 / w as f64 * 100.0);
            wy_sum += weight * (y as f64 / h as f64 * 100.0);
            w_sum += weight;
        }
    }
    let fulcrum = if w_sum > 1e-6 {
        [wx_sum / w_sum, wy_sum / w_sum]
    } else {
        [50.0, 50.0]
    };
    features.balance_x = fulcrum[0];
    features.balance_y = fulcrum[1];
    info.push(RuleFinding {
        rule: "balance".into(),
        level: Severity::Info,
        value: json!({
            "fulcrum": round2(fulcrum),
            "offset_from_centre": round2([fulcrum[0] - 50.0, fulcrum[1] - 50.0]),
        }),
        place: round2(fulcrum),
        region: None,
        advice: if (fulcrum[0] - 50.0).abs() > 14.0 {
            format!(
                "Visual weight pulls strongly {} (fulcrum x={:.1}); consider a small counter-weight on the opposite side.",
                if fulcrum[0] < 50.0 { "left" } else { "right" },
                fulcrum[0]
            )
        } else {
            format!("Visual weight balances near ({:.1}, {:.1}).", fulcrum[0], fulcrum[1])
        },
        command: None,
    });

    // 9. Rest areas (clutter vs quiet space on 16x9-ish grid)
    let rcols = 16u32;
    let rrows = 12u32;
    let rcw = (w / rcols as usize).max(1);
    let rch = (h / rrows as usize).max(1);
    let mut rest_grid = Vec::with_capacity((rcols * rrows) as usize);
    let mut rest_count = 0usize;
    for ry in 0..rrows as usize {
        for rx in 0..rcols as usize {
            let x0 = rx * rcw;
            let y0 = ry * rch;
            let x1 = ((rx + 1) * rcw).min(w);
            let y1 = ((ry + 1) * rch).min(h);
            let mut sum_m = 0.0f64;
            let mut cnt = 0usize;
            for y in y0..y1 {
                for x in x0..x1 {
                    sum_m += f64::from(mag[y * w + x]);
                    cnt += 1;
                }
            }
            let calm = cnt > 0 && (sum_m / cnt as f64) < thr.rest_grad_threshold;
            if calm {
                rest_count += 1;
            }
            rest_grid.push(calm);
        }
    }
    let rest_share = rest_count as f64 / rest_grid.len().max(1) as f64;
    features.rest_share = rest_share;
    let rest_finding = RuleFinding {
        rule: "rest_areas".into(),
        level: if rest_share < thr.min_rest_share {
            Severity::Warning
        } else {
            Severity::Info
        },
        value: json!({ "rest_share": r3(rest_share) }),
        place: [50.0, 50.0],
        region: None,
        advice: if rest_share < thr.min_rest_share {
            format!(
                "Only {:.0}% of the frame is quiet rest space; widen the shot, add haze/fog, or simplify the background.",
                rest_share * 100.0
            )
        } else {
            format!("{:.0}% of the frame reads as calm rest space.", rest_share * 100.0)
        },
        command: None,
    };
    if rest_finding.level == Severity::Warning {
        warnings.push(rest_finding);
    } else {
        info.push(rest_finding);
    }

    // 10. One focus vs competing centres (using `ids` object salience or coarse grid peaks)
    if let Some(ids) = &input.ids
        && !input.subject_ids.is_empty()
        && subject_pixels >= 16
    {
        let mut obj_stats: BTreeMap<u32, (usize, f64, f64, f64)> = BTreeMap::new();
        for y in (0..h).step_by(step) {
            for x in (0..w).step_by(step) {
                let i = y * w + x;
                let oid = ids[i * 2];
                if oid == 0 {
                    continue;
                }
                let sal = (f64::from(luma[i]) - mean_l).abs() + 1.5 * f64::from(mag[i]);
                let e = obj_stats.entry(oid).or_insert((0, 0.0, 0.0, 0.0));
                e.0 += 1;
                e.1 += sal;
                e.2 += x as f64 / w as f64 * 100.0;
                e.3 += y as f64 / h as f64 * 100.0;
            }
        }
        let mut sub_sal = 0.0f64;
        let mut sub_n = 0usize;
        for &sid in &input.subject_ids {
            if let Some(&(cnt, sal, ..)) = obj_stats.get(&sid) {
                sub_sal += sal;
                sub_n += cnt;
            }
        }
        let sub_score = if sub_n > 0 { (sub_sal / sub_n as f64) * (sub_n as f64).sqrt() } else { 0.0 };
        let mut rival: Option<(String, [f64; 2], f64)> = None;
        for (&oid, &(cnt, sal, sx, sy)) in &obj_stats {
            if input.subject_ids.contains(&oid) || input.stage_ids.contains(&oid) || cnt < 8 {
                continue;
            }
            let name = input.id_to_name.get(&oid).cloned().unwrap_or_else(|| format!("id:{oid}"));
            // Ignore huge stage/terrain/background envelopes (> 35% of sampled pixels)
            let sample_total = ((w / step).max(1) * (h / step).max(1)) as f64;
            if cnt as f64 / sample_total > 0.35 {
                continue;
            }
            let cx = sx / cnt as f64;
            let cy = sy / cnt as f64;
            let dist = (cx - focus_center[0]).hypot(cy - focus_center[1]);
            if dist < thr.competing_min_dist_pts {
                continue;
            }
            let score = (sal / cnt as f64) * (cnt as f64).sqrt();
            if sub_score > 1e-4 && score > sub_score * thr.competing_salience_ratio
                && rival.as_ref().is_none_or(|(_, _, bs)| score > *bs)
            {
                rival = Some((name, [cx, cy], score / sub_score));
            }
        }
        if let Some((rname, rpt, ratio)) = rival {
            warnings.push(RuleFinding {
                rule: "competing_centres".into(),
                level: Severity::Warning,
                value: json!({
                    "rival": rname,
                    "salience_ratio": r2(ratio),
                    "distance_pts": r1((rpt[0] - focus_center[0]).hypot(rpt[1] - focus_center[1])),
                }),
                place: round2(rpt),
                region: None,
                advice: format!(
                    "\"{rname}\" competes strongly with the focus ({ratio:.2}x visual pull); reframe, darken it, or tighten on the subject."
                ),
                command: repair_wish_or_camera(input.wish_ctx.as_ref(), "height", (features.subject_height * 1.15).min(65.0)),
            });
        }
    }

    // 11. Leading lines & eye path
    let (lines, convergence) = detect_leading_lines(&gx, &gy, &mag, w, h, focus_center);
    features.leading_convergence = convergence;
    info.push(RuleFinding {
        rule: "leading_lines".into(),
        level: Severity::Info,
        value: json!({
            "strong_segments": lines.len(),
            "converging_share": r3(convergence),
        }),
        place: round2(focus_center),
        region: None,
        advice: if lines.is_empty() {
            "No dominant hard leading lines detected; form and value masses carry the eye.".into()
        } else {
            format!(
                "{:.0}% of strong directional lines aim toward the focus ({} segments).",
                convergence * 100.0,
                lines.len()
            )
        },
        command: None,
    });

    // 12. Depth layers, plane value step (near/mid/far/sky), overlap, and frame-within-a-frame
    if let Some(depth) = &input.depth {
        let mut valid_d: Vec<f32> = Vec::new();
        let mut sky_cnt = 0usize;
        let mut sky_luma = 0.0f64;
        let mut total_s = 0usize;
        for y in (0..h).step_by(step.max(1)) {
            for x in (0..w).step_by(step.max(1)) {
                let i = y * w + x;
                let d = depth[i];
                total_s += 1;
                if d > 0.01 && d.is_finite() {
                    valid_d.push(d);
                } else {
                    sky_cnt += 1;
                    sky_luma += f64::from(luma[i]);
                }
            }
        }
        let sky_share = sky_cnt as f64 / total_s.max(1) as f64;
        features.sky_share = sky_share;
        let luma_sky = if sky_cnt > 0 { sky_luma / sky_cnt as f64 } else { 0.0 };

        if valid_d.len() >= 16 {
            valid_d.sort_by(|a, b| a.total_cmp(b));
            let d10 = f64::from(valid_d[valid_d.len() * 10 / 100]);
            let d30 = valid_d[valid_d.len() * 30 / 100];
            let d50 = f64::from(valid_d[valid_d.len() * 50 / 100]);
            let d70 = valid_d[valid_d.len() * 70 / 100];
            let d90 = f64::from(valid_d[valid_d.len() * 90 / 100]);
            let mut layers = 1u32;
            if d90 > d10 * 1.8 {
                layers = 2;
            }
            if d90 > d50 * 1.6 && d50 > d10 * 1.6 {
                layers = 3;
            }
            features.depth_layers = layers;

            // Measure value step across near / mid / far depth planes
            let (mut n_sum, mut n_cnt) = (0.0f64, 0usize);
            let (mut m_sum, mut m_cnt) = (0.0f64, 0usize);
            let (mut f_sum, mut f_cnt) = (0.0f64, 0usize);
            for y in (0..h).step_by(step.max(1)) {
                for x in (0..w).step_by(step.max(1)) {
                    let i = y * w + x;
                    let d = depth[i];
                    if d <= 0.01 || !d.is_finite() {
                        continue;
                    }
                    let lv = f64::from(luma[i]);
                    if d <= d30 {
                        n_sum += lv;
                        n_cnt += 1;
                    } else if d <= d70 {
                        m_sum += lv;
                        m_cnt += 1;
                    } else {
                        f_sum += lv;
                        f_cnt += 1;
                    }
                }
            }
            let luma_near = if n_cnt > 0 { n_sum / n_cnt as f64 } else { 0.0 };
            let luma_mid = if m_cnt > 0 { m_sum / m_cnt as f64 } else { 0.0 };
            let luma_far = if f_cnt > 0 { f_sum / f_cnt as f64 } else { 0.0 };
            let far_ref = if sky_share > 0.25 { luma_far.max(luma_sky) } else { luma_far };
            let near_to_far_step = far_ref - luma_near;
            features.near_to_far_luma_step = near_to_far_step;

            // Overlap edges: pixels where adjacent `ids` differ AND depth jumps by > 25%
            let mut overlap = 0usize;
            let mut samples_o = 0usize;
            if let Some(ids) = &input.ids {
                for y in (1..h - 1).step_by(step) {
                    for x in (1..w - 1).step_by(step) {
                        let i = y * w + x;
                        let j = y * w + (x + 1);
                        let da = depth[i];
                        let db = depth[j];
                        if ids[i * 2] != ids[j * 2] && da > 0.0 && db > 0.0 {
                            let ratio = (da.max(db)) / (da.min(db).max(1e-3));
                            if ratio > 1.25 {
                                overlap += 1;
                            }
                        }
                        samples_o += 1;
                    }
                }
            }
            let overlap_share = overlap as f64 / samples_o.max(1) as f64;
            features.overlap_edges = overlap_share;

            info.push(RuleFinding {
                rule: "depth_layers".into(),
                level: Severity::Info,
                value: json!({
                    "layers": layers,
                    "near_m": r2(d10),
                    "mid_m": r2(d50),
                    "far_m": r2(d90),
                    "sky_share": r3(sky_share),
                    "luma_near": r3(luma_near),
                    "luma_mid": r3(luma_mid),
                    "luma_far": r3(luma_far),
                    "luma_sky": r3(luma_sky),
                    "near_to_far_step": r3(near_to_far_step),
                    "overlap_edge_share": r3(overlap_share),
                }),
                place: [50.0, 50.0],
                region: None,
                advice: format!(
                    "{layers} depth layer(s) ({d10:.1} m -> {d90:.1} m), sky {:.0}%, near->far value step {:+.2}.",
                    sky_share * 100.0,
                    near_to_far_step
                ),
                command: None,
            });

            // Frame-within-a-frame: near occluders along border strips closer than 0.65 * subject depth
            let sub_depth = if subject_pixels > 0 {
                let mut sd: Vec<f32> = (0..n_px)
                    .filter(|&i| subject_mask[i] && depth[i] > 0.01)
                    .map(|i| depth[i])
                    .collect();
                sd.sort_by(|a, b| a.total_cmp(b));
                sd.get(sd.len() / 2).copied().map(f64::from)
            } else {
                Some(d50)
            };
            if let Some(sd) = sub_depth {
                let near_lim = (sd * 0.65) as f32;
                let border_frac = |x0: usize, y0: usize, x1: usize, y1: usize| -> f64 {
                    let mut near = 0usize;
                    let mut tot = 0usize;
                    for y in (y0..y1).step_by(step) {
                        for x in (x0..x1).step_by(step) {
                            let d = depth[y * w + x];
                            if d > 0.01 && d < near_lim {
                                near += 1;
                            }
                            tot += 1;
                        }
                    }
                    near as f64 / tot.max(1) as f64
                };
                let bw = (w / 10).max(1);
                let bh = (h / 10).max(1);
                let sides = [
                    border_frac(0, 0, bw, h) > 0.25,
                    border_frac(w - bw, 0, w, h) > 0.25,
                    border_frac(0, 0, w, bh) > 0.25,
                    border_frac(0, h - bh, w, h) > 0.25,
                ]
                .into_iter()
                .filter(|&b| b)
                .count() as u32;
                features.frame_in_frame_sides = sides;
                if sides >= 2 {
                    info.push(RuleFinding {
                        rule: "frame_in_frame".into(),
                        level: Severity::Info,
                        value: json!({ "framing_sides": sides, "subject_depth_m": r2(sd) }),
                        place: [50.0, 50.0],
                        region: None,
                        advice: format!("Foreground geometry frames the subject on {sides} sides."),
                        command: None,
                    });
                }
            }
        }
    }

    // 13. Scale by a figure (`class == "person"` in `ids`)
    if let Some(ids) = &input.ids
        && !input.person_ids.is_empty()
    {
        let (mut py0, mut py1, mut px0, mut px1, mut pcnt) = (h, 0usize, w, 0usize, 0usize);
        for y in 0..h {
            for x in 0..w {
                let oid = ids[(y * w + x) * 2];
                if input.person_ids.contains(&oid) {
                    py0 = py0.min(y);
                    py1 = py1.max(y + 1);
                    px0 = px0.min(x);
                    px1 = px1.max(x + 1);
                    pcnt += 1;
                }
            }
        }
        if pcnt >= 4 {
            let ph = (py1 - py0) as f64 / h as f64 * 100.0;
            let dom_h = features.subject_height.max(40.0);
            let ratio = dom_h / ph.max(0.2);
            features.figure_scale_ratio = Some(ratio);
            info.push(RuleFinding {
                rule: "figure_scale".into(),
                level: Severity::Info,
                value: json!({
                    "figure_height_pts": r1(ph),
                    "scale_ratio": r2(ratio),
                }),
                place: round2([
                    0.5 * (px0 + px1) as f64 / w as f64 * 100.0,
                    0.5 * (py0 + py1) as f64 / h as f64 * 100.0,
                ]),
                region: None,
                advice: format!(
                    "Human figure ({ph:.1} pts tall) gives scale ({ratio:.1}x ratio against main mass)."
                ),
                command: None,
            });
        }
    }

    // 13b. Empty-stage note: strong tonal planes & sky, yet no small focal figure/landmark present
    if features.sky_share >= 0.28
        && features.near_to_far_luma_step >= 0.08
        && features.figure_scale_ratio.is_none()
        && (features.subject_area > 0.45 || features.subject_area < 0.005)
    {
        info.push(RuleFinding {
            rule: "empty_stage".into(),
            level: Severity::Info,
            value: json!({
                "sky_share": r3(features.sky_share),
                "near_to_far_step": r3(features.near_to_far_luma_step),
                "has_figure": false,
            }),
            place: [50.0, 68.0],
            region: None,
            advice: "Good value masses and depth planes, but the stage is empty — add a small foreground figure or focal landmark to anchor the eye.".into(),
            command: None,
        });
    }

    // 13c. Seven critic-identified composition notes (Info only, each with place and concrete advice)
    // (a) Bright area along the frame's border stronger than the subject
    if let Some(sb) = subject_box {
        let bx0 = ((sb[0] / 100.0 * w as f64) as usize).min(w - 1);
        let by0 = ((sb[1] / 100.0 * h as f64) as usize).min(h - 1);
        let bx1 = ((sb[2] / 100.0 * w as f64) as usize).clamp(bx0 + 1, w);
        let by1 = ((sb[3] / 100.0 * h as f64) as usize).clamp(by0 + 1, h);
        let mut sub_l_sum = 0.0f64;
        let mut sub_l_cnt = 0usize;
        for y in by0..by1 {
            for x in bx0..bx1 {
                sub_l_sum += f64::from(luma[y * w + x]);
                sub_l_cnt += 1;
            }
        }
        let sub_mean_l = sub_l_sum / sub_l_cnt.max(1) as f64;
        let strip_w = (w / 14).max(4);
        let strip_mean = |x0: usize, x1: usize| -> f64 {
            let mut s = 0.0f64;
            let mut c = 0usize;
            for y in (h / 10)..(h * 9 / 10).max(h / 10 + 1) {
                for x in x0..x1 {
                    s += f64::from(luma[y * w + x]);
                    c += 1;
                }
            }
            s / c.max(1) as f64
        };
        let left_m = strip_mean(0, strip_w);
        let right_m = strip_mean(w - strip_w, w);
        let (side, val, pt) = if left_m >= right_m {
            ("left", left_m, [4.0, 50.0])
        } else {
            ("right", right_m, [96.0, 50.0])
        };
        if val > sub_mean_l + 0.22 && val > 0.65 && (side == "left" && sb[0] > 18.0 || side == "right" && sb[2] < 82.0) {
            features.edge_bright_pull = true;
            info.push(RuleFinding {
                rule: "edge_bright_pull".into(),
                level: Severity::Info,
                value: json!({ "edge": side, "edge_luma": r3(val), "subject_luma": r3(sub_mean_l) }),
                place: pt,
                region: None,
                advice: format!(
                    "Bright area at the {side} edge (luma {val:.2}) pulls harder than the subject ({sub_mean_l:.2}); pan 3-5 deg away from the {side} edge or darken it."
                ),
                command: None,
            });
        }

        // (b) Crown touching the upper frame edge (also for non-person landmarks/towers/heads)
        if sb[1] <= 2.5 && (sb[3] - sb[1]) < 92.0 {
            features.crown_touch = true;
            info.push(RuleFinding {
                rule: "crown_touch".into(),
                level: Severity::Info,
                value: json!({ "top_y": r1(sb[1]) }),
                place: round2([focus_center[0], sb[1].max(1.0)]),
                region: Some(round4(sb)),
                advice: format!(
                    "Top of subject grazes the upper frame edge ({:.1} pts); tilt up slightly or reduce height for clean breathing room.",
                    sb[1]
                ),
                command: repair_wish_or_camera(input.wish_ctx.as_ref(), "height", (features.subject_height * 0.90).clamp(18.0, 72.0)),
            });
        }

        // (c) Wall/vertical line running directly into the subject's outline
        let outline_tol = 3.0;
        if let Some(seg) = lines.iter().find(|s| {
            let vertical = (s.x1 - s.x0).abs() < 4.0 && (s.y1 - s.y0).abs() > 18.0;
            let near_left = (0.5 * (s.x0 + s.x1) - sb[0]).abs() < outline_tol;
            let near_right = (0.5 * (s.x0 + s.x1) - sb[2]).abs() < outline_tol;
            let overlaps_y = s.y0.min(s.y1) < sb[3] && s.y0.max(s.y1) > sb[1];
            vertical && (near_left || near_right) && overlaps_y
        }) {
            let sx = 0.5 * (seg.x0 + seg.x1);
            info.push(RuleFinding {
                rule: "wall_line_tangent".into(),
                level: Severity::Info,
                value: json!({ "line_x": r1(sx) }),
                place: round2([sx, focus_center[1]]),
                region: None,
                advice: format!(
                    "Strong vertical edge at x={sx:.0} runs into the subject's outline; orbit 4-8 deg to separate them."
                ),
                command: None,
            });
        }

        // (d) Dominant lines meeting where nothing stands
        if lines.len() >= 2 && convergence < 0.25 {
            let s0 = lines[0];
            let s1 = lines[1];
            let (dx0, dy0) = (s0.x1 - s0.x0, s0.y1 - s0.y0);
            let (dx1, dy1) = (s1.x1 - s1.x0, s1.y1 - s1.y0);
            let det = dx0 * dy1 - dy0 * dx1;
            if det.abs() > 1e-3 {
                let t = ((s1.x0 - s0.x0) * dy1 - (s1.y0 - s0.y0) * dx1) / det;
                let ix = s0.x0 + t * dx0;
                let iy = s0.y0 + t * dy0;
                let dist = (ix - focus_center[0]).hypot(iy - focus_center[1]);
                if (5.0..=95.0).contains(&ix) && (5.0..=95.0).contains(&iy) && dist > 26.0 {
                    info.push(RuleFinding {
                        rule: "empty_convergence".into(),
                        level: Severity::Info,
                        value: json!({ "meeting_point": round2([ix, iy]), "distance_from_focus_pts": r1(dist) }),
                        place: round2([ix, iy]),
                        region: None,
                        advice: format!(
                            "Strong lines converge at ({ix:.0}, {iy:.0}), {dist:.0} pts away from the subject; reframe so lines lead to the focus."
                        ),
                        command: None,
                    });
                }
            }
        }

        // (e) Small figure lost among high-frequency stripes/texture
        if subject_area > 0.001 && subject_area < 0.035 && features.silhouette_contrast < 0.24 {
            let rx0 = bx0.saturating_sub(w / 10);
            let ry0 = by0.saturating_sub(h / 10);
            let rx1 = (bx1 + w / 10).min(w);
            let ry1 = (by1 + h / 10).min(h);
            let mut g_sum = 0.0f64;
            let mut g_cnt = 0usize;
            for y in ry0..ry1 {
                for x in rx0..rx1 {
                    if x < bx0 || x >= bx1 || y < by0 || y >= by1 {
                        g_sum += f64::from(mag[y * w + x]);
                        g_cnt += 1;
                    }
                }
            }
            let local_busy = g_sum / g_cnt.max(1) as f64;
            if local_busy > 0.14 {
                info.push(RuleFinding {
                    rule: "figure_in_stripes".into(),
                    level: Severity::Info,
                    value: json!({ "subject_area": r3(subject_area), "surround_busyness": r3(local_busy) }),
                    place: round2(focus_center),
                    region: Some(round4(sb)),
                    advice: "Small subject sits against busy stripes/texture; move closer or place it against a calmer dark/light backdrop.".into(),
                    command: None,
                });
            }
        }
    }

    // (f) Unwanted vertical strip/backdrop edge cutting quiet upper sky
    if w >= 40 && h >= 40 {
        let top_h = (h * 35 / 100).max(8);
        let mut best_edge: Option<(usize, f64)> = None;
        for x in 2..(w - 2) {
            // Check edge strips near left or right (outer 25% of width)
            if x > w / 4 && x < w * 3 / 4 {
                continue;
            }
            let mut strong_rows = 0usize;
            let mut mean_jump = 0.0f64;
            for y in 2..top_h {
                let dl = (f64::from(luma[y * w + x + 1]) - f64::from(luma[y * w + x - 1])).abs();
                if dl > 0.08 {
                    strong_rows += 1;
                    mean_jump += dl;
                }
            }
            let frac = strong_rows as f64 / (top_h - 2).max(1) as f64;
            if frac > 0.65 {
                let score = mean_jump / strong_rows.max(1) as f64;
                if best_edge.is_none_or(|(_, bs)| score > bs) {
                    best_edge = Some((x, score));
                }
            }
        }
        if let Some((ex, jump)) = best_edge {
            features.edge_strip_in_sky = true;
            let ex_pts = r1(ex as f64 / w as f64 * 100.0);
            let side = if ex < w / 2 { "left" } else { "right" };
            info.push(RuleFinding {
                rule: "edge_strip_in_sky".into(),
                level: Severity::Info,
                value: json!({ "side": side, "x_pts": ex_pts, "luma_jump": r3(jump) }),
                place: [ex_pts, 18.0],
                region: None,
                advice: format!(
                    "Edge strip cutting quiet sky at {side} (x={ex_pts:.0}); pan 3-5 deg or narrow the lens to clear the border."
                ),
                command: None,
            });
        }
    }

    // (g) Two figures overlapping in screen space (`person_ids.len() >= 2`)
    if let Some(ids) = &input.ids
        && input.person_ids.len() >= 2
    {
        let mut pboxes: Vec<(u32, [f64; 4])> = Vec::new();
        for &pid in &input.person_ids {
            let (mut x0, mut y0, mut x1, mut y1, mut cnt) = (w, h, 0usize, 0usize, 0usize);
            for y in (0..h).step_by(2) {
                for x in (0..w).step_by(2) {
                    if ids[(y * w + x) * 2] == pid {
                        x0 = x0.min(x);
                        y0 = y0.min(y);
                        x1 = x1.max(x + 1);
                        y1 = y1.max(y + 1);
                        cnt += 1;
                    }
                }
            }
            if cnt >= 6 {
                pboxes.push((
                    pid,
                    [
                        x0 as f64 / w as f64 * 100.0,
                        y0 as f64 / h as f64 * 100.0,
                        x1 as f64 / w as f64 * 100.0,
                        y1 as f64 / h as f64 * 100.0,
                    ],
                ));
            }
        }
        'pair: for i in 0..pboxes.len() {
            for j in (i + 1)..pboxes.len() {
                let a = pboxes[i].1;
                let b = pboxes[j].1;
                let ix = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
                let iy = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
                let inter = ix * iy;
                let min_a = ((a[2] - a[0]) * (a[3] - a[1])).min((b[2] - b[0]) * (b[3] - b[1])).max(0.1);
                if inter / min_a > 0.15 {
                    let pt = [0.5 * (a[0].max(b[0]) + a[2].min(b[2])), 0.5 * (a[1].max(b[1]) + a[3].min(b[3]))];
                    info.push(RuleFinding {
                        rule: "figure_overlap".into(),
                        level: Severity::Info,
                        value: json!({ "overlap_share": r2(inter / min_a) }),
                        place: round2(pt),
                        region: None,
                        advice: "Two figures overlap in screen space; orbit 6-12 deg so each silhouette reads cleanly.".into(),
                        command: None,
                    });
                    break 'pair;
                }
            }
        }
    }

    // 14. Land skyline & leading path checks
    if input.skyline_screen.len() >= 2 {
        let ys: Vec<f64> = input.skyline_screen.iter().map(|p| p[1]).collect();
        let min_y = ys.iter().copied().fold(f64::INFINITY, f64::min);
        let max_y = ys.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let relief = (max_y - min_y).max(0.0);
        let in_frame = input
            .skyline_screen
            .iter()
            .filter(|p| (0.0..=100.0).contains(&p[0]) && (0.0..=100.0).contains(&p[1]))
            .count() as f64
            / input.skyline_screen.len() as f64;
        info.push(RuleFinding {
            rule: "land_skyline".into(),
            level: Severity::Info,
            value: json!({
                "points": input.skyline_screen.len(),
                "visible_share": r2(in_frame),
                "vertical_relief_pts": r1(relief),
                "peak_y": r1(min_y),
            }),
            place: round2([50.0, min_y.clamp(0.0, 100.0)]),
            region: None,
            advice: if relief < 5.0 {
                "Skyline reads nearly flat (< 5 pts vertical relief); vary camera height or ridge uplift.".into()
            } else {
                format!("Skyline silhouette spans {relief:.1} pts vertically ({:.0}% in frame).", in_frame * 100.0)
            },
            command: None,
        });
    }
    if input.leading_line_screen.len() >= 2 {
        let first = input.leading_line_screen[0];
        let last = *input.leading_line_screen.last().unwrap();
        let end_dist = (last[0] - focus_center[0]).hypot(last[1] - focus_center[1]);
        let starts_lower = first[1] > 60.0 || last[1] > 60.0;
        info.push(RuleFinding {
            rule: "land_leading_path".into(),
            level: Severity::Info,
            value: json!({
                "end_to_focus_pts": r1(end_dist),
                "starts_lower_third": starts_lower,
            }),
            place: round2(last),
            region: None,
            advice: format!(
                "Leading path terminates {end_dist:.1} pts from focus (lower-third entry: {starts_lower})."
            ),
            command: None,
        });
    }

    features.warnings = warnings.len() as u32;
    features.hard_warnings = warnings
        .iter()
        .filter(|w| {
            matches!(
                w.rule.as_str(),
                "subject_missing" | "headroom_cut" | "horizon_tangent" | "value_flat" | "value_masses"
            )
        })
        .count() as u32;

    let overlay_warnings: Vec<([f64; 2], String)> = warnings
        .iter()
        .map(|w| (w.place, w.rule.clone()))
        .collect();

    let overlay = OverlayData {
        three_greys,
        dark_share,
        mid_share,
        light_share,
        subject_box,
        subject_mask,
        horizon_y,
        fulcrum,
        lines,
        rest_grid,
        rest_grid_cols: rcols,
        rest_grid_rows: rrows,
        warnings: overlay_warnings,
        skyline_screen: input.skyline_screen.clone(),
        leading_line_screen: input.leading_line_screen.clone(),
    };

    FrameReport {
        subject: input.subject_name.clone(),
        subject_box,
        horizon_y,
        warnings,
        info,
        features,
        overlay,
    }
}

/// Checks continuity across a cut between two shots (`shot_a` outgoing -> `shot_b` incoming).
pub fn check_cut(
    outgoing: &FrameReport,
    incoming: &FrameReport,
    out_cam: &Camera,
    in_cam: &Camera,
    shot_a: &str,
    shot_b: &str,
) -> Vec<RuleFinding> {
    let mut findings = Vec::new();
    let eye_trace = (outgoing.features.subject_x - incoming.features.subject_x)
        .hypot(outgoing.features.subject_y - incoming.features.subject_y);

    // Angle between camera view directions in degrees
    let f_a = out_cam.axes()[1];
    let f_b = in_cam.axes()[1];
    let dot_f = f64::from(f_a[0] * f_b[0] + f_a[1] * f_b[1] + f_a[2] * f_b[2]).clamp(-1.0, 1.0);
    let angle_deg = dot_f.acos().to_degrees();

    let h_a = outgoing.features.subject_height.max(1.0);
    let h_b = incoming.features.subject_height.max(1.0);
    let size_ratio = (h_b / h_a).max(h_a / h_b);

    let jump_cut = angle_deg > 1.0 && angle_deg < 22.0 && size_ratio < 1.25;
    findings.push(RuleFinding {
        rule: "cut_continuity".into(),
        level: if jump_cut || eye_trace > 45.0 {
            Severity::Warning
        } else {
            Severity::Info
        },
        value: json!({
            "from_shot": shot_a,
            "to_shot": shot_b,
            "eye_trace_pts": r1(eye_trace),
            "camera_angle_deg": r1(angle_deg),
            "size_change_ratio": r2(size_ratio),
            "jump_cut": jump_cut,
        }),
        place: round2([incoming.features.subject_x, incoming.features.subject_y]),
        region: None,
        advice: if jump_cut {
            format!(
                "Cut {shot_a} -> {shot_b} looks like a jump cut (angle {angle_deg:.0}°, size ratio {size_ratio:.2}x); change camera angle by >= 30° or shot size by >= 1.4x."
            )
        } else if eye_trace > 45.0 {
            format!(
                "Focus jumps {eye_trace:.0} pts across cut {shot_a} -> {shot_b}; align incoming focus closer to outgoing eye trace."
            )
        } else {
            format!(
                "Cut {shot_a} -> {shot_b}: eye trace {eye_trace:.1} pts, angle {angle_deg:.0}°, size ratio {size_ratio:.2}x."
            )
        },
        command: if jump_cut {
            Some(format!("rendom scene set {shot_b}.camera.round 35 --dry-run"))
        } else {
            None
        },
    });
    findings
}
