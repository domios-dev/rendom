//! "A scene from a picture" (`rendom compose picture init|plane|project|check|status`).
//!
//! Generalized picture-to-scene workflow for any subject (landscape, street, room, cave, crowd):
//!   0:planes     -> init proposes numbered regions on `planes.png`; agent names/merges/orders/confirms
//!   1:clay       -> backlit dark-on-bright clay checked per plane (IoU for broad, outline distance for thin)
//!   2:four_views -> hero, forward, side, reverse sheet (`4views.png`) proves 3D mass (not a cardboard cutout)
//!   3:detail     -> silhouette preservation after dressing/surface detail
//!   4:final      -> final silhouette + frame-time check
//!
//! No later gate unlocks while an earlier gate fails, unless explicitly overridden with `--anyway "reason"`.
//! Every `next_cmd` emitted is a verbatim runnable `rendom ...` command.

use crate::commands::compose::search::{exact_aspect_size, extract_drawn_buffers, render_one_cached};
use crate::commands::draw::{film_time, resolve_frame};
use crate::commands::shown;
use crate::load::Laid;
use rendom_core::{Camera, Error, Failure};
use rendom_gpu::{Device, DeviceOptions};
use rendom_output::read_png;
use rendom_render::{Cache, FileFormat, Quality, Way};
use rendom_scene::{CameraKey, Ease, Scene, state_at};
use rendom_sheet::canvas::image_to_srgb_rgb8_bytes;
use rendom_sheet::font::draw_text;
use rendom_sheet::{Canvas, write_sheet_png};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Working mask resolution (exact aspect, compact enough for fast JSON storage & CPU IoU/outline).
const MASK_LONG_EDGE: u32 = 160;

/// Single table of gate start thresholds (stored in `plan.json` for empirical calibration across
/// landscapes, streets, and rooms).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateThresholds {
    /// Start IoU bar for primary (`near`, `main`) broad planes.
    pub primary_iou: f64,
    /// Start IoU bar for secondary broad planes (`mid`, `far`, `ground`, custom).
    pub secondary_iou: f64,
    /// Start mean symmetric outline distance (in `0..100` screen points) for thin planes (poles, trees).
    pub thin_outline_pts: f64,
    /// Minimum luminance contrast between sky (`depth == 0`) and solid (`depth > 0`) in backlit clay.
    pub min_clay_contrast: f64,
    /// Minimum solid coverage ratio on `side` and `reverse` views before flagging a flat stage-set cutout.
    pub min_side_solid_share: f64,
}

impl Default for GateThresholds {
    fn default() -> Self {
        Self {
            primary_iou: 0.90,
            secondary_iou: 0.85,
            thin_outline_pts: 3.5,
            min_clay_contrast: 0.40,
            min_side_solid_share: 0.04,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Gate {
    #[serde(rename = "0:planes")]
    Planes,
    #[serde(rename = "1:clay")]
    Clay,
    #[serde(rename = "2:four_views")]
    FourViews,
    #[serde(rename = "3:detail")]
    Detail,
    #[serde(rename = "4:final")]
    Final,
    #[serde(rename = "done")]
    Done,
}

impl Gate {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Planes => "0:planes",
            Self::Clay => "1:clay",
            Self::FourViews => "2:four_views",
            Self::Detail => "3:detail",
            Self::Final => "4:final",
            Self::Done => "done",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Planes => Self::Clay,
            Self::Clay => Self::FourViews,
            Self::FourViews => Self::Detail,
            Self::Detail => Self::Final,
            Self::Final | Self::Done => Self::Done,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PlaneKind {
    Broad,
    Thin,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanCamera {
    pub eye_z: f64,
    pub vfov: f64,
    pub pitch_deg: f64,
    pub horizon_y: f64,
    pub pos: [f64; 3],
    pub target: [f64; 3],
    pub reason: String,
}

impl PlanCamera {
    pub fn to_core(&self) -> Camera {
        Camera {
            pos: [self.pos[0] as f32, self.pos[1] as f32, self.pos[2] as f32],
            target: [self.target[0] as f32, self.target[1] as f32, self.target[2] as f32],
            vfov: self.vfov as f32,
            focus: 10.0,
            aperture: 0.0,
            shift: [0.0, 0.0],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegionSummary {
    pub id: u8,
    pub area_share: f64,
    pub mean_luma: f64,
    pub centroid: [f64; 2],
    pub box_pts: [f64; 4],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlaneDef {
    pub name: String,
    pub kind: PlaneKind,
    /// `0` = nearest, larger = farther; `sky` sits at the back (`is_sky = true`).
    pub order: i32,
    pub is_sky: bool,
    pub depth_m: f64,
    pub depth_reason: String,
    pub area_share: f64,
    pub box_pts: [f64; 4],
    pub regions: Vec<u8>,
    /// RLE-encoded boolean mask at `(mask_w, mask_h)`: runs of `[false_len, true_len, ...]`.
    pub mask_rle: Vec<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateOverride {
    pub gate: String,
    pub reason: String,
    pub timestamp_s: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlaneMetric {
    pub name: String,
    pub kind: PlaneKind,
    pub metric: String,
    pub value: f64,
    pub threshold: f64,
    pub passed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height_drift_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub missing_flank: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckFault {
    pub code: String,
    pub plane: Option<String>,
    pub message: String,
    pub advice: String,
    pub command: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LastCheck {
    pub gate: String,
    pub verdict: String,
    pub scene: String,
    pub render_ms: f64,
    pub clay_contrast: Option<f64>,
    pub planes: Vec<PlaneMetric>,
    pub faults: Vec<CheckFault>,
    pub next_cmd: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact_png: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PicturePlan {
    pub schema: String,
    pub source_picture: String,
    pub source_size: [u32; 2],
    pub mask_size: [u32; 2],
    pub scale_m: f64,
    pub gate: Gate,
    pub planes_confirmed: bool,
    pub camera: PlanCamera,
    pub thresholds: GateThresholds,
    pub regions: Vec<RegionSummary>,
    /// Region label per mask pixel (`1..=K`), RLE pairs `[label, count, ...]`.
    pub region_map_rle: Vec<u32>,
    pub planes: Vec<PlaneDef>,
    pub projected_planes: Vec<String>,
    pub overrides: Vec<GateOverride>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_check: Option<LastCheck>,
}

// ---------------------------------------------------------------------------
// RLE helpers
// ---------------------------------------------------------------------------

pub fn encode_mask_rle(mask: &[bool]) -> Vec<u32> {
    let mut out = Vec::new();
    let mut cur = false;
    let mut run = 0u32;
    for &b in mask {
        if b == cur {
            run += 1;
        } else {
            out.push(run);
            cur = b;
            run = 1;
        }
    }
    out.push(run);
    out
}

pub fn decode_mask_rle(rle: &[u32], len: usize) -> Vec<bool> {
    let mut out = Vec::with_capacity(len);
    let mut cur = false;
    for &cnt in rle {
        let take = (cnt as usize).min(len.saturating_sub(out.len()));
        out.resize(out.len() + take, cur);
        cur = !cur;
    }
    out.resize(len, false);
    out
}

fn encode_u8_rle(labels: &[u8]) -> Vec<u32> {
    let mut out = Vec::new();
    if labels.is_empty() {
        return out;
    }
    let mut cur = labels[0];
    let mut cnt = 1u32;
    for &v in &labels[1..] {
        if v == cur {
            cnt += 1;
        } else {
            out.push(u32::from(cur));
            out.push(cnt);
            cur = v;
            cnt = 1;
        }
    }
    out.push(u32::from(cur));
    out.push(cnt);
    out
}

fn decode_u8_rle(rle: &[u32], len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    for pair in rle.chunks_exact(2) {
        let val = pair[0] as u8;
        let take = (pair[1] as usize).min(len.saturating_sub(out.len()));
        out.resize(out.len() + take, val);
    }
    out.resize(len, 1);
    out
}

// ---------------------------------------------------------------------------
// Image resampling & region segmentation
// ---------------------------------------------------------------------------

fn mask_dims_for(w: u32, h: u32) -> [u32; 2] {
    if w >= h {
        let mw = MASK_LONG_EDGE.min(w.max(16));
        let mh = ((f64::from(h) / f64::from(w.max(1))) * f64::from(mw))
            .round()
            .max(16.0) as u32;
        [mw, mh]
    } else {
        let mh = MASK_LONG_EDGE.min(h.max(16));
        let mw = ((f64::from(w) / f64::from(h.max(1))) * f64::from(mh))
            .round()
            .max(16.0) as u32;
        [mw, mh]
    }
}

fn downsample_rgb(rgb: &[f32], w: u32, h: u32, mw: u32, mh: u32) -> Vec<[f32; 3]> {
    let mut out = vec![[0.0f32; 3]; (mw * mh) as usize];
    for my in 0..mh {
        let y0 = (my * h / mh) as usize;
        let y1 = (((my + 1) * h / mh).max(y0 as u32 + 1)).min(h) as usize;
        for mx in 0..mw {
            let x0 = (mx * w / mw) as usize;
            let x1 = (((mx + 1) * w / mw).max(x0 as u32 + 1)).min(w) as usize;
            let mut acc = [0.0f32; 3];
            let mut cnt = 0.0f32;
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = (y * w as usize + x) * 3;
                    acc[0] += rgb[i];
                    acc[1] += rgb[i + 1];
                    acc[2] += rgb[i + 2];
                    cnt += 1.0;
                }
            }
            let inv = if cnt > 0.0 { 1.0 / cnt } else { 1.0 };
            out[(my * mw + mx) as usize] = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
        }
    }
    out
}

fn luma_of(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// Deterministic spatial + tonal region segmentation yielding 6–12 clean, connected regions
/// numbered `1..=K` so even a weak agent can name/merge them by number from `planes.png`.
fn segment_numbered_regions(
    pixels: &[[f32; 3]],
    mw: usize,
    mh: usize,
    want_k: usize,
) -> (Vec<u8>, Vec<RegionSummary>) {
    let n = mw * mh;
    let k = want_k.clamp(5, 12);

    // 1. Initialize K cluster seeds on a stratified spatial grid (deterministic, no randomness)
    let cols = if k >= 9 { 3 } else { 2 };
    let rows = k.div_ceil(cols);
    let mut centers: Vec<[f64; 5]> = Vec::with_capacity(k);
    for r in 0..rows {
        for c in 0..cols {
            if centers.len() >= k {
                break;
            }
            let sx = ((c as f64 + 0.5) / cols as f64 * mw as f64) as usize;
            let sy = ((r as f64 + 0.5) / rows as f64 * mh as f64) as usize;
            let p = pixels[sy.min(mh - 1) * mw + sx.min(mw - 1)];
            centers.push([
                f64::from(p[0]),
                f64::from(p[1]),
                f64::from(p[2]),
                sx as f64 / mw as f64,
                sy as f64 / mh as f64,
            ]);
        }
    }

    // 2. K-means in [R, G, B, 0.35*x, 0.55*y] so tonal shapes stay coherent and spatially grouped
    let mut assign = vec![0usize; n];
    for _iter in 0..10 {
        for y in 0..mh {
            let fy = y as f64 / mh as f64;
            for x in 0..mw {
                let fx = x as f64 / mw as f64;
                let idx = y * mw + x;
                let p = pixels[idx];
                let mut best_c = 0usize;
                let mut best_d = f64::INFINITY;
                for (ci, cen) in centers.iter().enumerate() {
                    let dr = f64::from(p[0]) - cen[0];
                    let dg = f64::from(p[1]) - cen[1];
                    let db = f64::from(p[2]) - cen[2];
                    let dx = (fx - cen[3]) * 0.35;
                    let dy = (fy - cen[4]) * 0.55;
                    let d = 1.8 * (dr * dr + dg * dg + db * db) + dx * dx + dy * dy;
                    if d < best_d {
                        best_d = d;
                        best_c = ci;
                    }
                }
                assign[idx] = best_c;
            }
        }
        let mut sums = vec![[0.0f64; 5]; centers.len()];
        let mut cnts = vec![0usize; centers.len()];
        for y in 0..mh {
            let fy = y as f64 / mh as f64;
            for x in 0..mw {
                let fx = x as f64 / mw as f64;
                let idx = y * mw + x;
                let c = assign[idx];
                let p = pixels[idx];
                sums[c][0] += f64::from(p[0]);
                sums[c][1] += f64::from(p[1]);
                sums[c][2] += f64::from(p[2]);
                sums[c][3] += fx;
                sums[c][4] += fy;
                cnts[c] += 1;
            }
        }
        for (ci, cen) in centers.iter_mut().enumerate() {
            if cnts[ci] > 0 {
                let inv = 1.0 / cnts[ci] as f64;
                for j in 0..5 {
                    cen[j] = sums[ci][j] * inv;
                }
            }
        }
    }

    // 3. Majority-filter 2 passes to remove stray speckle pixels
    for _ in 0..2 {
        let prev = assign.clone();
        for y in 1..mh.saturating_sub(1) {
            for x in 1..mw.saturating_sub(1) {
                let mut counts = [0u8; 16];
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let c = prev[(y as i32 + dy) as usize * mw + (x as i32 + dx) as usize];
                        if c < 16 {
                            counts[c] += 1;
                        }
                    }
                }
                let mut best_c = prev[y * mw + x];
                let mut best_n = 0u8;
                for (ci, &cn) in counts.iter().enumerate() {
                    if cn > best_n {
                        best_n = cn;
                        best_c = ci;
                    }
                }
                assign[y * mw + x] = best_c;
            }
        }
    }

    // 4. Connected-component cleanup: absorb tiny components (< 1.5% of image) into largest adjacent neighbor
    let mut comp_id = vec![0usize; n];
    let mut comp_size = Vec::new();
    let mut comp_orig = Vec::new();
    let mut next_cid = 0usize;
    let mut stack = Vec::new();
    for i in 0..n {
        if comp_id[i] != 0 {
            continue;
        }
        next_cid += 1;
        let target_c = assign[i];
        comp_id[i] = next_cid;
        stack.push(i);
        let mut sz = 0usize;
        while let Some(u) = stack.pop() {
            sz += 1;
            let ux = u % mw;
            let uy = u / mw;
            for (nx, ny) in [
                (ux.wrapping_sub(1), uy),
                (ux + 1, uy),
                (ux, uy.wrapping_sub(1)),
                (ux, uy + 1),
            ] {
                if nx < mw && ny < mh {
                    let v = ny * mw + nx;
                    if comp_id[v] == 0 && assign[v] == target_c {
                        comp_id[v] = next_cid;
                        stack.push(v);
                    }
                }
            }
        }
        comp_size.push(sz);
        comp_orig.push(target_c);
    }

    let min_comp = ((n as f64) * 0.015).max(16.0) as usize;
    let mut remap: Vec<usize> = (0..=next_cid).collect();
    for cid in 1..=next_cid {
        if comp_size[cid - 1] >= min_comp {
            continue;
        }
        // Find most common larger neighbor component
        let mut neigh: BTreeMap<usize, usize> = BTreeMap::new();
        for (i, &c) in comp_id.iter().enumerate() {
            if c != cid {
                continue;
            }
            let ux = i % mw;
            let uy = i / mw;
            for (nx, ny) in [
                (ux.wrapping_sub(1), uy),
                (ux + 1, uy),
                (ux, uy.wrapping_sub(1)),
                (ux, uy + 1),
            ] {
                if nx < mw && ny < mh {
                    let nc = comp_id[ny * mw + nx];
                    if nc != cid && comp_size[nc - 1] >= min_comp {
                        *neigh.entry(nc).or_insert(0) += 1;
                    }
                }
            }
        }
        if let Some((&best_nc, _)) = neigh.iter().max_by_key(|&(_, &cnt)| cnt) {
            remap[cid] = best_nc;
        }
    }

    // Keep at most 12 largest distinct components (merge overflow into nearest neighbor by color+pos)
    let mut kept_counts: BTreeMap<usize, usize> = BTreeMap::new();
    for &c in &comp_id {
        *kept_counts.entry(remap[c]).or_insert(0) += 1;
    }
    let mut sorted_cids: Vec<(usize, usize)> = kept_counts.into_iter().collect();
    sorted_cids.sort_by(|a, b| b.1.cmp(&a.1));
    let keep_set: BTreeSet<usize> = sorted_cids.iter().take(12).map(|&(c, _)| c).collect();
    let fallback_cid = sorted_cids.first().map(|&(c, _)| c).unwrap_or(1);

    // Order kept regions top-to-bottom, left-to-right for human-friendly numbering `1..=K`
    let mut stats: BTreeMap<usize, (usize, f64, f64, f64, usize, usize, usize, usize)> = BTreeMap::new();
    for y in 0..mh {
        for x in 0..mw {
            let idx = y * mw + x;
            let mut cid = remap[comp_id[idx]];
            if !keep_set.contains(&cid) {
                cid = fallback_cid;
            }
            let e = stats.entry(cid).or_insert((0, 0.0, 0.0, 0.0, mw, mh, 0, 0));
            e.0 += 1;
            e.1 += f64::from(luma_of(pixels[idx]));
            e.2 += x as f64;
            e.3 += y as f64;
            e.4 = e.4.min(x);
            e.5 = e.5.min(y);
            e.6 = e.6.max(x + 1);
            e.7 = e.7.max(y + 1);
        }
    }
    let mut order_list: Vec<(usize, f64, f64)> = stats
        .iter()
        .map(|(&cid, &(cnt, _, sx, sy, ..))| {
            let cx = sx / cnt.max(1) as f64 / mw as f64 * 100.0;
            let cy = sy / cnt.max(1) as f64 / mh as f64 * 100.0;
            (cid, cy, cx)
        })
        .collect();
    order_list.sort_by(|a, b| {
        ((a.1 / 15.0).floor() as i32)
            .cmp(&((b.1 / 15.0).floor() as i32))
            .then_with(|| a.2.total_cmp(&b.2))
    });

    let mut cid_to_num: BTreeMap<usize, u8> = BTreeMap::new();
    let mut summaries = Vec::with_capacity(order_list.len());
    for (idx, &(cid, cy, cx)) in order_list.iter().enumerate() {
        let num = (idx + 1) as u8;
        cid_to_num.insert(cid, num);
        let &(cnt, sum_l, _, _, x0, y0, x1, y1) = &stats[&cid];
        summaries.push(RegionSummary {
            id: num,
            area_share: r3(cnt as f64 / n.max(1) as f64),
            mean_luma: r3(sum_l / cnt.max(1) as f64),
            centroid: [r1(cx), r1(cy)],
            box_pts: [
                r1(x0 as f64 / mw as f64 * 100.0),
                r1(y0 as f64 / mh as f64 * 100.0),
                r1(x1 as f64 / mw as f64 * 100.0),
                r1(y1 as f64 / mh as f64 * 100.0),
            ],
        });
    }

    let mut labels = vec![1u8; n];
    for i in 0..n {
        let mut cid = remap[comp_id[i]];
        if !keep_set.contains(&cid) {
            cid = fallback_cid;
        }
        labels[i] = *cid_to_num.get(&cid).unwrap_or(&1);
    }

    (labels, summaries)
}

/// Computes mask bounding box `[x0, y0, x1, y1]` in `0..100` pts, area share, and auto `Broad` vs `Thin`.
fn summarize_mask(mask: &[bool], mw: usize, mh: usize) -> (f64, [f64; 4], PlaneKind) {
    let mut cnt = 0usize;
    let (mut x0, mut y0, mut x1, mut y1) = (mw, mh, 0usize, 0usize);
    let mut perimeter = 0usize;
    for y in 0..mh {
        for x in 0..mw {
            let i = y * mw + x;
            if !mask[i] {
                continue;
            }
            cnt += 1;
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x + 1);
            y1 = y1.max(y + 1);
            if x == 0 || y == 0 || x + 1 == mw || y + 1 == mh
                || !mask[i - 1]
                || !mask[i + 1]
                || !mask[i - mw]
                || !mask[i + mw]
            {
                perimeter += 1;
            }
        }
    }
    let area = cnt as f64 / (mw * mh).max(1) as f64;
    let b = if cnt > 0 {
        [
            r1(x0 as f64 / mw as f64 * 100.0),
            r1(y0 as f64 / mh as f64 * 100.0),
            r1(x1 as f64 / mw as f64 * 100.0),
            r1(y1 as f64 / mh as f64 * 100.0),
        ]
    } else {
        [0.0, 0.0, 0.0, 0.0]
    };
    let bw = (b[2] - b[0]).max(0.1);
    let bh = (b[3] - b[1]).max(0.1);
    let aspect = (bw / bh).max(bh / bw);
    // Thin form (tree trunk, lamp post, mast, wire): slender strip OR small area with high perimeter/area
    let slender = (area < 0.045 && aspect > 3.2)
        || (cnt > 0 && perimeter as f64 / (cnt as f64).sqrt() > 11.0 && area < 0.08);
    let kind = if slender { PlaneKind::Thin } else { PlaneKind::Broad };
    (r3(area), b, kind)
}

/// Estimates initial depth in metres + human-readable reason for a plane.
fn estimate_plane_depth(
    box_pts: [f64; 4],
    order: i32,
    is_sky: bool,
    cam: &PlanCamera,
    scale_m: f64,
    ref_height_m: Option<f64>,
    depth_map: Option<&[f32]>,
    mask: &[bool],
) -> (f64, String) {
    if is_sky {
        return (r1(scale_m * 10.0), "background sky beyond scene bounds".into());
    }
    // 1. External depth map if provided (normalized 0..1 -> near..far)
    if let Some(dm) = depth_map {
        let mut vals: Vec<f32> = mask
            .iter()
            .zip(dm.iter())
            .filter_map(|(&m, &d)| if m { Some(d) } else { None })
            .collect();
        if !vals.is_empty() {
            vals.sort_by(|a, b| a.total_cmp(b));
            let med = f64::from(vals[vals.len() / 2]).clamp(0.02, 1.0);
            // Convention: brighter = closer (common MiDaS/DepthAnything inverse depth) or linear;
            // map (1.05 - med) into [0.05..1.0] * scale_m
            let d = (scale_m * (1.05 - med).clamp(0.05, 1.0)).max(1.0);
            return (
                r1(d),
                format!("from external depth map (median {:.2}, scale {:.0} m)", med, scale_m),
            );
        }
    }
    // 2. Known real-world height (person 1.7 m, door 2.0 m, storey 3.5 m)
    if let Some(rh) = ref_height_m {
        let span_frac = ((box_pts[3] - box_pts[1]) / 100.0).clamp(0.02, 0.95);
        let half_tan = (cam.vfov.to_radians() * 0.5).tan().max(0.05);
        let d = (rh / (2.0 * half_tan * span_frac)).clamp(1.0, scale_m * 5.0);
        return (
            r1(d),
            format!(
                "from known height {:.1} m spanning {:.0} pts at vfov {:.0} deg",
                rh,
                box_pts[3] - box_pts[1],
                cam.vfov
            ),
        );
    }
    // 3. Ground contact below horizon: d = eye_z / tan(angle below horizon)
    let below_hz = box_pts[3] - cam.horizon_y;
    if below_hz > 3.5 && cam.eye_z > 0.2 {
        let half_tan = (cam.vfov.to_radians() * 0.5).tan().max(0.05);
        let slope = (below_hz / 50.0) * half_tan;
        let d = (cam.eye_z / slope.max(0.01)).clamp(1.5, scale_m * 1.5);
        return (
            r1(d),
            format!(
                "ground contact y1={:.0} pts below horizon {:.0} pts with eye_z={:.1} m",
                box_pts[3], cam.horizon_y, cam.eye_z
            ),
        );
    }
    // 4. Layered fallback by depth order
    let frac = match order {
        i if i <= 0 => 0.16,
        1 => 0.42,
        2 => 0.72,
        _ => 1.0,
    };
    let d = (scale_m * frac).max(2.0);
    (
        r1(d),
        format!("depth layer #{order} of scene scale {:.0} m (override with --depth M or --ref-height M)", scale_m),
    )
}

/// Infers `PlanCamera` from explicit `--vfov`/`--pitch` OR from `--horizon-y` + known height/eye_z.
#[allow(clippy::too_many_arguments)]
fn infer_plan_camera(
    horizon_y: f64,
    vfov_opt: Option<f64>,
    pitch_opt: Option<f64>,
    eye_z_opt: Option<f64>,
    ref_height: Option<f64>,
    ref_span_pts: Option<f64>,
    ref_depth_m: Option<f64>,
    scale_m: f64,
) -> PlanCamera {
    let eye_z = eye_z_opt.unwrap_or_else(|| if scale_m <= 25.0 { 1.6 } else { 1.7 });
    let (vfov, vfov_reason) = if let Some(v) = vfov_opt {
        (v.clamp(12.0, 110.0), format!("explicit --vfov {v:.1} deg"))
    } else if let (Some(rh), Some(span)) = (ref_height, ref_span_pts) {
        let rd = ref_depth_m.unwrap_or((scale_m * 0.25).max(4.0));
        let frac = (span / 100.0).clamp(0.04, 0.95);
        let half_rad = (rh / (2.0 * rd * frac)).atan();
        let v = (half_rad.to_degrees() * 2.0).clamp(18.0, 85.0);
        (
            r1(v),
            format!("inferred from ref height {rh:.1} m spanning {span:.0} pts at {rd:.1} m"),
        )
    } else {
        (42.0, "default natural lens 42 deg (pass --vfov or --ref-height + --ref-span)".into())
    };

    let (pitch_deg, pitch_reason) = if let Some(p) = pitch_opt {
        (p.clamp(-65.0, 65.0), format!("explicit --pitch {p:.1} deg"))
    } else {
        let half_tan = (vfov.to_radians() * 0.5).tan();
        let p = (((horizon_y - 50.0) / 50.0) * half_tan).atan().to_degrees();
        (
            r1(p),
            format!("from horizon at y={horizon_y:.1} pts"),
        )
    };

    let pr = pitch_deg.to_radians();
    let dist = 20.0;
    let pos = [0.0, 0.0, r2(eye_z)];
    let target = [0.0, r2(dist * pr.cos()), r2(eye_z + dist * pr.sin())];
    PlanCamera {
        eye_z: r2(eye_z),
        vfov: r1(vfov),
        pitch_deg: r1(pitch_deg),
        horizon_y: r1(horizon_y),
        pos,
        target,
        reason: format!("{vfov_reason}; pitch {pitch_reason}"),
    }
}

/// Proposes initial named planes (`sky`, `near`, `main`, `mid`/`far`) from numbered regions.
fn propose_initial_planes(
    labels: &[u8],
    regions: &[RegionSummary],
    mw: usize,
    mh: usize,
    cam: &PlanCamera,
    scale_m: f64,
    depth_map: Option<&[f32]>,
) -> Vec<PlaneDef> {
    // Identify sky regions: touch top edge (y0 <= 2 pts) and sit mostly above horizon + brighter
    let sky_rids: Vec<u8> = regions
        .iter()
        .filter(|r| r.box_pts[1] <= 3.0 && r.centroid[1] < cam.horizon_y + 4.0 && r.mean_luma >= 0.32)
        .map(|r| r.id)
        .collect();
    let sky_set: BTreeSet<u8> = sky_rids.iter().copied().collect();

    let non_sky: Vec<&RegionSummary> = regions
        .iter()
        .filter(|r| !sky_set.contains(&r.id))
        .collect();

    // Near foreground regions: touch bottom edge (y1 >= 94 pts) or sit well below horizon & darker
    let near_rids: Vec<u8> = non_sky
        .iter()
        .filter(|r| r.box_pts[3] >= 92.0 || r.centroid[1] > (cam.horizon_y + 18.0).min(78.0))
        .map(|r| r.id)
        .collect();
    let near_set: BTreeSet<u8> = near_rids.iter().copied().collect();

    let mid_pool: Vec<&RegionSummary> = non_sky
        .iter()
        .copied()
        .filter(|r| !near_set.contains(&r.id))
        .collect();

    // Main subject: largest / most central non-sky, non-near region
    let main_rid = mid_pool
        .iter()
        .max_by(|a, b| {
            let sa = a.area_share * (1.2 - ((a.centroid[0] - 50.0).abs() / 100.0));
            let sb = b.area_share * (1.2 - ((b.centroid[0] - 50.0).abs() / 100.0));
            sa.total_cmp(&sb)
        })
        .map(|r| r.id);

    let mut planes = Vec::new();
    let build_plane = |name: &str, rids: &[u8], order: i32, is_sky: bool| -> PlaneDef {
        let rset: BTreeSet<u8> = rids.iter().copied().collect();
        let mask: Vec<bool> = labels.iter().map(|l| rset.contains(l)).collect();
        let (area, b, kind) = summarize_mask(&mask, mw, mh);
        let (depth_m, depth_reason) =
            estimate_plane_depth(b, order, is_sky, cam, scale_m, None, depth_map, &mask);
        PlaneDef {
            name: name.into(),
            kind: if is_sky { PlaneKind::Broad } else { kind },
            order,
            is_sky,
            depth_m,
            depth_reason,
            area_share: area,
            box_pts: b,
            regions: rids.to_vec(),
            mask_rle: encode_mask_rle(&mask),
        }
    };

    if !near_rids.is_empty() {
        planes.push(build_plane("near", &near_rids, 0, false));
    }
    if let Some(mrid) = main_rid {
        planes.push(build_plane("main", &[mrid], 1, false));
        let rest_rids: Vec<u8> = mid_pool
            .iter()
            .filter(|r| r.id != mrid)
            .map(|r| r.id)
            .collect();
        if !rest_rids.is_empty() {
            planes.push(build_plane("far", &rest_rids, 2, false));
        }
    } else if !non_sky.is_empty() && near_rids.is_empty() {
        let all_non: Vec<u8> = non_sky.iter().map(|r| r.id).collect();
        planes.push(build_plane("main", &all_non, 1, false));
    }
    if !sky_rids.is_empty() {
        planes.push(build_plane("sky", &sky_rids, 9, true));
    }
    planes
}

// ---------------------------------------------------------------------------
// Visual rendering of `planes.png` (numbered regions + named plane legend)
// ---------------------------------------------------------------------------

const REGION_PALETTE: &[[u8; 3]] = &[
    [70, 155, 240],
    [245, 165, 55],
    [95, 205, 130],
    [235, 88, 105],
    [185, 115, 240],
    [65, 210, 215],
    [240, 215, 70],
    [235, 125, 185],
    [135, 195, 75],
    [245, 120, 70],
    [120, 140, 245],
    [185, 185, 110],
];

fn render_planes_png(
    src_rgb: &[f32],
    w: u32,
    h: u32,
    plan: &PicturePlan,
    out_path: &Path,
) -> Result<(), Error> {
    let [mw, mh] = plan.mask_size;
    let labels = decode_u8_rle(&plan.region_map_rle, (mw * mh) as usize);

    // Target panel width ~640 px so side-by-side image stays crisp and fast
    let pw = 640u32.min(w.max(320));
    let ph = ((f64::from(h) / f64::from(w.max(1))) * f64::from(pw)).round().max(180.0) as u32;
    let pad = 16u32;
    let header_h = 44u32;
    let legend_h = 48u32;
    let total_w = pw * 2 + pad * 3;
    let total_h = header_h + ph + legend_h + pad * 2;
    let mut canvas = Canvas::new(total_w, total_h, [18, 20, 26]).map_err(|e| {
        Error::new(Failure::Engine, "compose.overlay", format!("{e}"), "check image dimensions")
    })?;

    let status_lbl = if plan.planes_confirmed { "CONFIRMED" } else { "PROPOSED - INSPECT & CONFIRM" };
    draw_text(
        &mut canvas,
        pad as i32,
        12,
        &format!("PICTURE PLANES ({status_lbl})  |  gate: {}", plan.gate.as_str()),
        18.0,
        [240, 242, 248],
        true,
    );

    // Left panel: original picture + numbered region contours & large badges
    // Right panel: tinted named planes (or region map) with plane names & guessed depths
    for py in 0..ph {
        let sy = (py as usize * h as usize / ph as usize).min(h as usize - 1);
        let my = (py as usize * mh as usize / ph as usize).min(mh as usize - 1);
        for px in 0..pw {
            let sx = (px as usize * w as usize / pw as usize).min(w as usize - 1);
            let mx = (px as usize * mw as usize / pw as usize).min(mw as usize - 1);
            let si = (sy * w as usize + sx) * 3;
            let r = (src_rgb[si].clamp(0.0, 1.0) * 255.0) as u8;
            let g = (src_rgb[si + 1].clamp(0.0, 1.0) * 255.0) as u8;
            let b = (src_rgb[si + 2].clamp(0.0, 1.0) * 255.0) as u8;

            let rid = labels[my * mw as usize + mx];
            let is_edge = (mx + 1 < mw as usize && labels[my * mw as usize + mx + 1] != rid)
                || (my + 1 < mh as usize && labels[(my + 1) * mw as usize + mx] != rid);
            let left_col = if is_edge { [255, 225, 70] } else { [r, g, b] };
            canvas.set_pixel((pad + px) as i32, (header_h + py) as i32, left_col);

            let pal = REGION_PALETTE[(rid.saturating_sub(1) as usize) % REGION_PALETTE.len()];
            let blend = [
                ((u16::from(r) * 3 + u16::from(pal[0]) * 5) / 8) as u8,
                ((u16::from(g) * 3 + u16::from(pal[1]) * 5) / 8) as u8,
                ((u16::from(b) * 3 + u16::from(pal[2]) * 5) / 8) as u8,
            ];
            let right_col = if is_edge { [18, 20, 26] } else { blend };
            canvas.set_pixel((pad * 2 + pw + px) as i32, (header_h + py) as i32, right_col);
        }
    }

    // Draw horizon line across both panels
    let hy_px = (header_h as f64 + plan.camera.horizon_y / 100.0 * f64::from(ph)) as i32;
    for px in (0..pw as i32).step_by(6) {
        for dx in 0..3 {
            canvas.set_pixel(pad as i32 + px + dx, hy_px, [80, 235, 255]);
            canvas.set_pixel((pad * 2 + pw) as i32 + px + dx, hy_px, [80, 235, 255]);
        }
    }

    // Draw crisp numbered badges on LEFT panel for every region
    for reg in &plan.regions {
        let cx = pad as i32 + (reg.centroid[0] / 100.0 * f64::from(pw)) as i32;
        let cy = header_h as i32 + (reg.centroid[1] / 100.0 * f64::from(ph)) as i32;
        let lbl = format!("{}", reg.id);
        let bw = (lbl.len() as i32 * 14 + 10).max(24);
        let bh = 22;
        let bx = (cx - bw / 2).clamp(pad as i32 + 2, (pad + pw) as i32 - bw - 2);
        let by = (cy - bh / 2).clamp(header_h as i32 + 2, (header_h + ph) as i32 - bh - 2);
        canvas.fill_rect(bx, by, bw, bh, [250, 204, 52]);
        draw_text(&mut canvas, bx + 6, by + 3, &lbl, 16.0, [14, 16, 22], true);
    }

    // Draw plane labels + depth on RIGHT panel
    for p in &plan.planes {
        let cx = (pad * 2 + pw) as i32 + (0.5 * (p.box_pts[0] + p.box_pts[2]) / 100.0 * f64::from(pw)) as i32;
        let cy = header_h as i32 + (0.5 * (p.box_pts[1] + p.box_pts[3]) / 100.0 * f64::from(ph)) as i32;
        let tag = if p.is_sky {
            format!("{} (sky)", p.name)
        } else {
            format!("{} ~{:.0}m", p.name, p.depth_m)
        };
        let bw = (tag.len() as i32 * 8 + 12).max(46);
        let bh = 20;
        let bx = (cx - bw / 2).clamp((pad * 2 + pw) as i32 + 2, (pad * 2 + pw * 2) as i32 - bw - 2);
        let by = (cy - bh / 2).clamp(header_h as i32 + 2, (header_h + ph) as i32 - bh - 2);
        canvas.fill_rect(bx, by, bw, bh, [16, 18, 26]);
        draw_text(&mut canvas, bx + 5, by + 3, &tag, 13.0, [245, 248, 255], true);
    }

    // Footer legend
    let legend_y = (header_h + ph + 10) as i32;
    let plane_str: Vec<String> = plan
        .planes
        .iter()
        .map(|p| format!("{}[r:{:?} d:{:.0}m]", p.name, p.regions, p.depth_m))
        .collect();
    draw_text(
        &mut canvas,
        pad as i32,
        legend_y,
        &format!("camera: vfov {:.0}deg pitch {:.1}deg hz {:.0}  |  planes: {}", plan.camera.vfov, plan.camera.pitch_deg, plan.camera.horizon_y, plane_str.join("  ")),
        13.0,
        [195, 205, 220],
        false,
    );
    draw_text(
        &mut canvas,
        pad as i32,
        legend_y + 18,
        "fix regions: rendom compose picture plane DIR --name NAME --regions 4,7   |   unlock gate: --confirm",
        13.0,
        [245, 204, 66],
        false,
    );

    if let Some(par) = out_path.parent() && !par.as_os_str().is_empty() {
        let _ = std::fs::create_dir_all(par);
    }
    let img = canvas.into_image().map_err(|e| {
        Error::new(Failure::Engine, "compose.overlay", format!("{e}"), "check output path")
    })?;
    write_sheet_png(&img, out_path)
}

// ---------------------------------------------------------------------------
// Polygon rasterization for `--add x0,y0;x1,y1;...`
// ---------------------------------------------------------------------------

pub fn parse_polygon_2d(raw: &str) -> Result<Vec<[f64; 2]>, Error> {
    let mut pts = Vec::new();
    for seg in raw.split(';').map(str::trim).filter(|s| !s.is_empty()) {
        let parts: Vec<&str> = seg.split(',').map(str::trim).collect();
        if parts.len() != 2 {
            return Err(Error::new(
                Failure::Usage,
                "cli.usage",
                format!("bad polygon point \"{seg}\" (need x,y in 0..100 points)"),
                "pass --add \"20,70;40,25;65,25;80,70\"",
            ));
        }
        let x: f64 = parts[0].parse().map_err(|_| {
            Error::new(Failure::Usage, "cli.usage", format!("bad x \"{}\" in --add", parts[0]), "use 0..100 screen points")
        })?;
        let y: f64 = parts[1].parse().map_err(|_| {
            Error::new(Failure::Usage, "cli.usage", format!("bad y \"{}\" in --add", parts[1]), "use 0..100 screen points")
        })?;
        pts.push([x.clamp(0.0, 100.0), y.clamp(0.0, 100.0)]);
    }
    if pts.len() < 3 {
        return Err(Error::new(
            Failure::Usage,
            "cli.usage",
            "--add polygon needs at least 3 points (x0,y0;x1,y1;x2,y2)",
            "pass at least three semicolon-separated x,y pairs in 0..100 points",
        ));
    }
    Ok(pts)
}

fn rasterize_polygon_into(poly: &[[f64; 2]], mask: &mut [bool], mw: usize, mh: usize) {
    let n = poly.len();
    for y in 0..mh {
        let py = (y as f64 + 0.5) / mh as f64 * 100.0;
        for x in 0..mw {
            let px = (x as f64 + 0.5) / mw as f64 * 100.0;
            let mut inside = false;
            let mut j = n - 1;
            for i in 0..n {
                let (xi, yi) = (poly[i][0], poly[i][1]);
                let (xj, yj) = (poly[j][0], poly[j][1]);
                if ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi) {
                    inside = !inside;
                }
                j = i;
            }
            if inside {
                mask[y * mw + x] = true;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3D inverse projection from plan camera
// ---------------------------------------------------------------------------

fn unproject_screen_point(cam: &Camera, aspect: f64, sx_pts: f64, sy_pts: f64, depth_m: f64) -> [f64; 3] {
    let [right, forward, up] = cam.axes();
    let half_h = (f64::from(cam.vfov).to_radians() * 0.5).tan();
    let half_w = half_h * aspect;
    let ndc_x = (sx_pts / 100.0) * 2.0 - 1.0;
    let ndc_y = 1.0 - (sy_pts / 100.0) * 2.0;
    let rx = f64::from(forward[0]) + f64::from(right[0]) * ndc_x * half_w + f64::from(up[0]) * ndc_y * half_h;
    let ry = f64::from(forward[1]) + f64::from(right[1]) * ndc_x * half_w + f64::from(up[1]) * ndc_y * half_h;
    let rz = f64::from(forward[2]) + f64::from(right[2]) * ndc_x * half_w + f64::from(up[2]) * ndc_y * half_h;
    [
        r2(f64::from(cam.pos[0]) + rx * depth_m),
        r2(f64::from(cam.pos[1]) + ry * depth_m),
        r2(f64::from(cam.pos[2]) + rz * depth_m),
    ]
}

// ---------------------------------------------------------------------------
// Per-plane metrics: IoU (broad), symmetric boundary outline distance (thin),
// height drift %, and missing horizontal flank detection
// ---------------------------------------------------------------------------

fn mask_boundary_points(mask: &[bool], mw: usize, mh: usize) -> Vec<[f64; 2]> {
    let mut pts = Vec::new();
    for y in 0..mh {
        for x in 0..mw {
            let i = y * mw + x;
            if !mask[i] {
                continue;
            }
            let edge = x == 0
                || y == 0
                || x + 1 == mw
                || y + 1 == mh
                || !mask[i - 1]
                || !mask[i + 1]
                || !mask[i - mw]
                || !mask[i + mw];
            if edge {
                pts.push([(x as f64 + 0.5) / mw as f64 * 100.0, (y as f64 + 0.5) / mh as f64 * 100.0]);
            }
        }
    }
    pts
}

fn symmetric_outline_distance_pts(a: &[bool], b: &[bool], mw: usize, mh: usize) -> f64 {
    let pa = mask_boundary_points(a, mw, mh);
    let pb = mask_boundary_points(b, mw, mh);
    if pa.is_empty() || pb.is_empty() {
        return 100.0;
    }
    let avg_min = |from: &[[f64; 2]], to: &[[f64; 2]]| -> f64 {
        let mut sum = 0.0;
        for p in from {
            let mut best = f64::INFINITY;
            for q in to {
                let d = (p[0] - q[0]).hypot(p[1] - q[1]);
                if d < best {
                    best = d;
                }
            }
            sum += best;
        }
        sum / from.len().max(1) as f64
    };
    0.5 * (avg_min(&pa, &pb) + avg_min(&pb, &pa))
}

fn compare_plane_masks(
    plane: &PlaneDef,
    target: &[bool],
    rendered: &[bool],
    mw: usize,
    mh: usize,
    thr: &GateThresholds,
) -> (PlaneMetric, Option<String>) {
    let mut inter = 0usize;
    let mut uni = 0usize;
    let mut t_top_sum = 0.0f64;
    let mut r_top_sum = 0.0f64;
    let mut top_cols = 0usize;
    let mut missing_cols: Vec<bool> = vec![false; mw];

    for x in 0..mw {
        let mut t_y0 = None;
        let mut r_y0 = None;
        let mut t_col = 0usize;
        let mut r_col = 0usize;
        for y in 0..mh {
            let i = y * mw + x;
            let t = target[i];
            let r = rendered[i];
            if t && r {
                inter += 1;
            }
            if t || r {
                uni += 1;
            }
            if t {
                t_col += 1;
                if t_y0.is_none() {
                    t_y0 = Some(y);
                }
            }
            if r {
                r_col += 1;
                if r_y0.is_none() {
                    r_y0 = Some(y);
                }
            }
        }
        if let (Some(ty), Some(ry)) = (t_y0, r_y0) {
            t_top_sum += ty as f64 / mh as f64 * 100.0;
            r_top_sum += ry as f64 / mh as f64 * 100.0;
            top_cols += 1;
        }
        if t_col >= 2 && (r_col as f64) < (t_col as f64) * 0.25 {
            missing_cols[x] = true;
        }
    }

    // Positive height_drift_pct = rendered top edge sits HIGHER on screen (smaller y) than target
    let height_drift = if top_cols > 0 {
        let dt = (t_top_sum - r_top_sum) / top_cols as f64;
        Some(r1(dt))
    } else {
        None
    };

    // Largest contiguous missing horizontal span (`u=0.00..0.18`)
    let mut best_span: Option<(usize, usize)> = None;
    let mut cur_start: Option<usize> = None;
    for (x, &miss) in missing_cols.iter().enumerate() {
        if miss {
            if cur_start.is_none() {
                cur_start = Some(x);
            }
        } else if let Some(s) = cur_start.take()
            && best_span.is_none_or(|(bs, be)| x - s > be - bs)
        {
            best_span = Some((s, x));
        }
    }
    if let Some(s) = cur_start
        && best_span.is_none_or(|(bs, be)| mw - s > be - bs)
    {
        best_span = Some((s, mw));
    }
    let missing_flank = best_span.and_then(|(s, e)| {
        let frac = (e - s) as f64 / mw.max(1) as f64;
        if frac < 0.06 {
            return None;
        }
        let u0 = s as f64 / mw as f64;
        let u1 = e as f64 / mw as f64;
        let side = if u1 < 0.45 {
            "left flank"
        } else if u0 > 0.55 {
            "right flank"
        } else {
            "middle span"
        };
        Some(format!("{side} missing from u={u0:.2}..{u1:.2}"))
    });

    match plane.kind {
        PlaneKind::Thin => {
            let dist = r2(symmetric_outline_distance_pts(target, rendered, mw, mh));
            let passed = dist <= thr.thin_outline_pts;
            let diag = if passed {
                None
            } else {
                let mut parts = vec![format!(
                    "plane '{}' (thin): outline distance {:.1} pts > {:.1} pts",
                    plane.name, dist, thr.thin_outline_pts
                )];
                if let Some(ref mf) = missing_flank {
                    parts.push(mf.clone());
                }
                Some(parts.join(" — "))
            };
            (
                PlaneMetric {
                    name: plane.name.clone(),
                    kind: PlaneKind::Thin,
                    metric: "outline_distance_pts".into(),
                    value: dist,
                    threshold: thr.thin_outline_pts,
                    passed,
                    height_drift_pct: height_drift,
                    missing_flank,
                },
                diag,
            )
        }
        PlaneKind::Broad => {
            let iou = if uni > 0 { r3(inter as f64 / uni as f64) } else { 0.0 };
            let bar = if matches!(plane.name.as_str(), "near" | "main") || plane.order <= 1 {
                thr.primary_iou
            } else {
                thr.secondary_iou
            };
            let passed = iou >= bar;
            let diag = if passed {
                None
            } else {
                let mut details = Vec::new();
                if let Some(hd) = height_drift
                    && hd.abs() >= 3.0
                {
                    let dir = if hd > 0.0 { "too high" } else { "too low" };
                    details.push(format!("'{}' is {:.0}% {dir}", plane.name, hd.abs()));
                }
                if let Some(ref mf) = missing_flank {
                    details.push(mf.clone());
                }
                if details.is_empty() {
                    details.push("silhouette outline diverges from target mask".into());
                }
                Some(format!(
                    "plane '{}': IoU {:.2} < {:.2} — {}",
                    plane.name,
                    iou,
                    bar,
                    details.join("; ")
                ))
            };
            (
                PlaneMetric {
                    name: plane.name.clone(),
                    kind: PlaneKind::Broad,
                    metric: "iou".into(),
                    value: iou,
                    threshold: bar,
                    passed,
                    height_drift_pct: height_drift,
                    missing_flank,
                },
                diag,
            )
        }
    }
}

/// Renders `overlay.png` comparing traced silhouettes vs rendered clay silhouette with per-plane numbers.
fn render_check_overlay(
    rendered_rgb: &[f32],
    rw: u32,
    rh: u32,
    target_solid: &[bool],
    rendered_solid: &[bool],
    mw: usize,
    mh: usize,
    metrics: &[PlaneMetric],
    out_path: &Path,
) -> Result<(), Error> {
    let pw = 640u32.min(rw.max(320));
    let ph = ((f64::from(rh) / f64::from(rw.max(1))) * f64::from(pw)).round().max(180.0) as u32;
    let pad = 14u32;
    let header_h = 40u32;
    let footer_h = 34u32;
    let mut canvas = Canvas::new(pw * 2 + pad * 3, header_h + ph + footer_h + pad, [16, 18, 24])
        .map_err(|e| Error::new(Failure::Engine, "compose.overlay", format!("{e}"), "check dimensions"))?;

    draw_text(&mut canvas, pad as i32, 10, "PICTURE CHECK OVERLAY  |  GREEN=MATCH  RED=MISSING  CYAN=EXTRA", 16.0, [240, 244, 250], true);

    for py in 0..ph {
        let sy = (py as usize * rh as usize / ph as usize).min(rh as usize - 1);
        let my = (py as usize * mh / ph as usize).min(mh - 1);
        for px in 0..pw {
            let sx = (px as usize * rw as usize / pw as usize).min(rw as usize - 1);
            let mx = (px as usize * mw / pw as usize).min(mw - 1);
            let si = (sy * rw as usize + sx) * 3;
            let r = (rendered_rgb[si].clamp(0.0, 1.0) * 255.0) as u8;
            let g = (rendered_rgb[si + 1].clamp(0.0, 1.0) * 255.0) as u8;
            let b = (rendered_rgb[si + 2].clamp(0.0, 1.0) * 255.0) as u8;
            canvas.set_pixel((pad + px) as i32, (header_h + py) as i32, [r, g, b]);

            let mi = my * mw + mx;
            let t = target_solid[mi];
            let d = rendered_solid[mi];
            let ov = match (t, d) {
                (true, true) => [55, 195, 115],   // match: green
                (true, false) => [225, 65, 70],   // missing mass: red
                (false, true) => [60, 185, 235],  // extra mass: cyan
                (false, false) => [28, 32, 42],   // sky match
            };
            canvas.set_pixel((pad * 2 + pw + px) as i32, (header_h + py) as i32, ov);
        }
    }

    let summary: Vec<String> = metrics
        .iter()
        .map(|m| {
            let ok = if m.passed { "PASS" } else { "FAIL" };
            format!("{}:{}={:.2}({ok})", m.name, if m.metric == "iou" { "IoU" } else { "dist" }, m.value)
        })
        .collect();
    draw_text(
        &mut canvas,
        pad as i32,
        (header_h + ph + 10) as i32,
        &summary.join("   "),
        13.0,
        [240, 220, 110],
        false,
    );

    let img = canvas.into_image().map_err(|e| Error::new(Failure::Engine, "compose.overlay", format!("{e}"), "check path"))?;
    write_sheet_png(&img, out_path)
}

/// Renders 2x2 four-views sheet (`4views.png`) for gate `2:four_views`.
fn render_four_views_sheet(
    views: &[(&str, u32, u32, Vec<f32>, f64)],
    out_path: &Path,
) -> Result<(), Error> {
    let pw = 480u32;
    let ph = views
        .first()
        .map(|(_, w, h, _, _)| ((f64::from(*h) / f64::from((*w).max(1))) * f64::from(pw)).round().max(160.0) as u32)
        .unwrap_or(270);
    let pad = 14u32;
    let header_h = 38u32;
    let cap_h = 24u32;
    let total_w = pw * 2 + pad * 3;
    let total_h = header_h + (ph + cap_h) * 2 + pad * 3;
    let mut canvas = Canvas::new(total_w, total_h, [16, 18, 24])
        .map_err(|e| Error::new(Failure::Engine, "compose.overlay", format!("{e}"), "check dims"))?;
    draw_text(&mut canvas, pad as i32, 10, "FOUR-VIEW WORLD CHECK (hero / forward / side / reverse)", 16.0, [240, 244, 250], true);

    for (idx, (label, w, h, rgb, solid_share)) in views.iter().enumerate().take(4) {
        let col = (idx % 2) as u32;
        let row = (idx / 2) as u32;
        let ox = pad + col * (pw + pad);
        let oy = header_h + pad + row * (ph + cap_h + pad);
        for py in 0..ph {
            let sy = (py as usize * *h as usize / ph as usize).min(*h as usize - 1);
            for px in 0..pw {
                let sx = (px as usize * *w as usize / pw as usize).min(*w as usize - 1);
                let si = (sy * *w as usize + sx) * 3;
                canvas.set_pixel(
                    (ox + px) as i32,
                    (oy + py) as i32,
                    [
                        (rgb[si].clamp(0.0, 1.0) * 255.0) as u8,
                        (rgb[si + 1].clamp(0.0, 1.0) * 255.0) as u8,
                        (rgb[si + 2].clamp(0.0, 1.0) * 255.0) as u8,
                    ],
                );
            }
        }
        draw_text(
            &mut canvas,
            ox as i32 + 4,
            (oy + ph + 5) as i32,
            &format!("{label}  |  solid {:.1}%", solid_share * 100.0),
            13.0,
            [235, 220, 130],
            true,
        );
    }

    let img = canvas.into_image().map_err(|e| Error::new(Failure::Engine, "compose.overlay", format!("{e}"), "check path"))?;
    write_sheet_png(&img, out_path)
}

// ---------------------------------------------------------------------------
// Plan I/O helpers
// ---------------------------------------------------------------------------

pub fn plan_file(dir: &Path) -> PathBuf {
    dir.join("plan.json")
}

pub fn load_plan(dir: &Path) -> Result<PicturePlan, Error> {
    let p = plan_file(dir);
    let txt = std::fs::read_to_string(&p).map_err(|e| {
        Error::new(
            Failure::NotFound,
            "compose.no_plan",
            format!("cannot read {}: {e}", shown(&p)),
            format!("initialize a plan first: rendom compose picture init PIC.png --out {}", shown(dir)),
        )
    })?;
    serde_json::from_str(&txt).map_err(|e| {
        Error::new(
            Failure::Engine,
            "compose.bad_plan",
            format!("invalid plan {}: {e}", shown(&p)),
            "re-run `rendom compose picture init`",
        )
    })
}

pub fn save_plan(dir: &Path, plan: &PicturePlan) -> Result<(), Error> {
    std::fs::create_dir_all(dir).map_err(|e| {
        Error::new(Failure::Engine, "compose.io", format!("cannot create {}: {e}", shown(dir)), "check directory permissions")
    })?;
    let p = plan_file(dir);
    let txt = serde_json::to_string_pretty(plan).expect("plan serializes");
    std::fs::write(&p, txt + "\n").map_err(|e| {
        Error::new(Failure::Engine, "compose.io", format!("cannot write {}: {e}", shown(&p)), "check path permissions")
    })
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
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

// ---------------------------------------------------------------------------
// Public entry points for the 5 subcommands
// ---------------------------------------------------------------------------

pub struct InitArgs<'a> {
    pub picture: &'a Path,
    pub out_dir: &'a Path,
    pub vfov: Option<f64>,
    pub pitch: Option<f64>,
    pub horizon_y: Option<f64>,
    pub eye_z: Option<f64>,
    pub ref_height: Option<f64>,
    pub ref_span: Option<f64>,
    pub ref_depth: Option<f64>,
    pub depth_map: Option<&'a Path>,
    pub scale_m: f64,
    pub regions_k: usize,
}

pub fn run_init(args: &InitArgs<'_>) -> Result<(Value, Vec<String>), Error> {
    let img = read_png(args.picture).map_err(|e| {
        Error::new(
            Failure::NotFound,
            "compose.picture_missing",
            format!("cannot read {}: {e}", shown(args.picture)),
            "pass an existing PNG file",
        )
    })?;
    let (w, h, rgb8) = image_to_srgb_rgb8_bytes(&img)?;
    let rgb: Vec<f32> = rgb8.iter().map(|&b| f32::from(b) / 255.0).collect();

    let [mw, mh] = mask_dims_for(w, h);
    let small = downsample_rgb(&rgb, w, h, mw, mh);

    // Optional external depth map (luminance channel)
    let depth_map_small: Option<Vec<f32>> = if let Some(dm_path) = args.depth_map {
        let dimg = read_png(dm_path).map_err(|e| {
            Error::new(Failure::NotFound, "compose.depth_missing", format!("cannot read depth map {}: {e}", shown(dm_path)), "check --depth-map path")
        })?;
        let (dw, dh, drgb8) = image_to_srgb_rgb8_bytes(&dimg)?;
        let drgb: Vec<f32> = drgb8.iter().map(|&b| f32::from(b) / 255.0).collect();
        let dsmall = downsample_rgb(&drgb, dw, dh, mw, mh);
        Some(dsmall.into_iter().map(luma_of).collect())
    } else {
        None
    };

    let (labels, regions) = segment_numbered_regions(&small, mw as usize, mh as usize, args.regions_k);

    // Estimate horizon_y from bottom of top-touching brighter regions unless explicitly given
    let horizon_y = args.horizon_y.unwrap_or_else(|| {
        let mut sky_bottoms: Vec<f64> = regions
            .iter()
            .filter(|r| r.box_pts[1] <= 3.0 && r.mean_luma >= 0.30)
            .map(|r| r.box_pts[3])
            .collect();
        sky_bottoms.sort_by(|a, b| a.total_cmp(b));
        sky_bottoms
            .get(sky_bottoms.len() / 2)
            .copied()
            .unwrap_or(52.0)
            .clamp(15.0, 82.0)
    });

    let camera = infer_plan_camera(
        horizon_y,
        args.vfov,
        args.pitch,
        args.eye_z,
        args.ref_height,
        args.ref_span,
        args.ref_depth,
        args.scale_m,
    );

    let planes = propose_initial_planes(
        &labels,
        &regions,
        mw as usize,
        mh as usize,
        &camera,
        args.scale_m,
        depth_map_small.as_deref(),
    );

    let plan = PicturePlan {
        schema: "rendom.picture_plan/1".into(),
        source_picture: shown(args.picture),
        source_size: [w, h],
        mask_size: [mw, mh],
        scale_m: args.scale_m,
        gate: Gate::Planes,
        planes_confirmed: false,
        camera,
        thresholds: GateThresholds::default(),
        regions,
        region_map_rle: encode_u8_rle(&labels),
        planes,
        projected_planes: Vec::new(),
        overrides: Vec::new(),
        last_check: None,
    };

    save_plan(args.out_dir, &plan)?;
    let planes_png = args.out_dir.join("planes.png");
    render_planes_png(&rgb, w, h, &plan, &planes_png)?;

    let dir_s = shown(args.out_dir);
    let next_cmd = format!("rendom compose picture plane {dir_s} --confirm");
    let data = json!({
        "plan": shown(&plan_file(args.out_dir)),
        "planes_png": shown(&planes_png),
        "gate": plan.gate.as_str(),
        "planes_confirmed": false,
        "camera": plan.camera,
        "regions": plan.regions,
        "planes": plan.planes.iter().map(|p| json!({
            "name": p.name, "kind": p.kind, "order": p.order, "is_sky": p.is_sky,
            "depth_m": p.depth_m, "depth_reason": p.depth_reason,
            "area_share": p.area_share, "box_pts": p.box_pts, "regions": p.regions,
        })).collect::<Vec<_>>(),
        "next_cmd": next_cmd,
    });
    Ok((data, vec![next_cmd]))
}

pub struct PlaneEditArgs<'a> {
    pub dir: &'a Path,
    pub name: Option<&'a str>,
    pub regions: Option<Vec<u8>>,
    pub add_polygon: Option<Vec<[f64; 2]>>,
    pub behind: Option<&'a str>,
    pub kind: Option<PlaneKind>,
    pub depth_m: Option<f64>,
    pub ref_height_m: Option<f64>,
    pub remove: Option<&'a str>,
    pub confirm: bool,
}

pub fn run_plane(args: &PlaneEditArgs<'_>) -> Result<(Value, Vec<String>), Error> {
    let mut plan = load_plan(args.dir)?;
    let [mw, mh] = [plan.mask_size[0] as usize, plan.mask_size[1] as usize];
    let n = mw * mh;
    let labels = decode_u8_rle(&plan.region_map_rle, n);

    if let Some(rem) = args.remove {
        plan.planes.retain(|p| p.name != rem);
    }

    if let Some(name) = args.name {
        let existing_idx = plan.planes.iter().position(|p| p.name == name);
        let mut mask = if let Some(rids) = &args.regions {
            let rset: BTreeSet<u8> = rids.iter().copied().collect();
            labels.iter().map(|l| rset.contains(l)).collect()
        } else if let Some(idx) = existing_idx {
            decode_mask_rle(&plan.planes[idx].mask_rle, n)
        } else {
            vec![false; n]
        };

        if let Some(poly) = &args.add_polygon {
            rasterize_polygon_into(poly, &mut mask, mw, mh);
        }

        let (area, box_pts, auto_kind) = summarize_mask(&mask, mw, mh);
        let is_sky = name.eq_ignore_ascii_case("sky");
        let kind = args.kind.unwrap_or_else(|| {
            if is_sky {
                PlaneKind::Broad
            } else {
                auto_kind
            }
        });

        let order = if let Some(other) = args.behind {
            plan.planes
                .iter()
                .find(|p| p.name == other)
                .map(|p| p.order + 1)
                .unwrap_or(2)
        } else if let Some(idx) = existing_idx {
            plan.planes[idx].order
        } else if is_sky {
            9
        } else {
            1
        };

        let (depth_m, depth_reason) = if let Some(d) = args.depth_m {
            (r1(d), format!("explicit --depth {d:.1} m"))
        } else if let Some(rh) = args.ref_height_m {
            estimate_plane_depth(box_pts, order, is_sky, &plan.camera, plan.scale_m, Some(rh), None, &mask)
        } else if let Some(other) = args.behind
            && let Some(op) = plan.planes.iter().find(|p| p.name == other)
        {
            let d = r1((op.depth_m * 1.6).max(op.depth_m + 5.0));
            (d, format!("placed behind '{other}' ({:.1} m)", op.depth_m))
        } else {
            estimate_plane_depth(box_pts, order, is_sky, &plan.camera, plan.scale_m, None, None, &mask)
        };

        let new_def = PlaneDef {
            name: name.to_owned(),
            kind,
            order,
            is_sky,
            depth_m,
            depth_reason,
            area_share: area,
            box_pts,
            regions: args.regions.clone().unwrap_or_else(|| {
                existing_idx.map(|i| plan.planes[i].regions.clone()).unwrap_or_default()
            }),
            mask_rle: encode_mask_rle(&mask),
        };
        if let Some(idx) = existing_idx {
            plan.planes[idx] = new_def;
        } else {
            plan.planes.push(new_def);
        }
        plan.planes.sort_by_key(|p| (p.is_sky, p.order, p.name.clone()));
    }

    if args.confirm {
        plan.planes_confirmed = true;
        if plan.gate == Gate::Planes {
            plan.gate = Gate::Clay;
        }
    }

    save_plan(args.dir, &plan)?;

    // Refresh `planes.png` if source picture is readable
    let planes_png = args.dir.join("planes.png");
    if let Ok(img) = read_png(Path::new(&plan.source_picture))
        && let Ok((w, h, rgb8)) = image_to_srgb_rgb8_bytes(&img)
    {
        let rgb: Vec<f32> = rgb8.iter().map(|&b| f32::from(b) / 255.0).collect();
        let _ = render_planes_png(&rgb, w, h, &plan, &planes_png);
    }

    let dir_s = shown(args.dir);
    let next_cmd = if !plan.planes_confirmed {
        format!("rendom compose picture plane {dir_s} --confirm")
    } else if let Some(first_solid) = plan.planes.iter().find(|p| !p.is_sky) {
        format!(
            "rendom compose picture project {dir_s} --plane {} --out {dir_s}/{}.json",
            first_solid.name, first_solid.name
        )
    } else {
        format!("rendom compose picture status {dir_s}")
    };

    let data = json!({
        "gate": plan.gate.as_str(),
        "planes_confirmed": plan.planes_confirmed,
        "planes_png": shown(&planes_png),
        "planes": plan.planes.iter().map(|p| json!({
            "name": p.name, "kind": p.kind, "order": p.order, "is_sky": p.is_sky,
            "depth_m": p.depth_m, "depth_reason": p.depth_reason,
            "area_share": p.area_share, "box_pts": p.box_pts, "regions": p.regions,
        })).collect::<Vec<_>>(),
        "next_cmd": next_cmd,
    });
    Ok((data, vec![next_cmd]))
}

pub fn run_project(
    dir: &Path,
    plane_name: &str,
    depth_override: Option<f64>,
    out_json: &Path,
) -> Result<(Value, Vec<String>), Error> {
    let mut plan = load_plan(dir)?;
    let plane = plan
        .planes
        .iter()
        .find(|p| p.name == plane_name)
        .ok_or_else(|| {
            let names: Vec<&str> = plan.planes.iter().map(|p| p.name.as_str()).collect();
            Error::new(
                Failure::NotFound,
                "compose.unknown_plane",
                format!("no plane \"{plane_name}\" in plan; available: {}", names.join(", ")),
                format!("list planes with: rendom compose picture status {}", shown(dir)),
            )
        })?
        .clone();

    let depth_m = depth_override.unwrap_or(plane.depth_m).max(0.5);
    let depth_reason = if let Some(d) = depth_override {
        format!("explicit --depth {d:.1} m")
    } else {
        plane.depth_reason.clone()
    };

    let [mw, mh] = [plan.mask_size[0] as usize, plan.mask_size[1] as usize];
    let mask = decode_mask_rle(&plane.mask_rle, mw * mh);
    let aspect = f64::from(plan.source_size[0]) / f64::from(plan.source_size[1].max(1));
    let cam = plan.camera.to_core();

    // Sample top silhouette (skyline / upper profile) & base contour across 15 columns of the plane's X span
    let x0_col = ((plane.box_pts[0] / 100.0 * mw as f64).floor() as usize).min(mw - 1);
    let x1_col = ((plane.box_pts[2] / 100.0 * mw as f64).ceil() as usize).clamp(x0_col + 1, mw);
    let samples = 15usize;
    let mut skyline_world = Vec::new();
    let mut base_world = Vec::new();
    let mut min_w = [f64::INFINITY; 3];
    let mut max_w = [f64::NEG_INFINITY; 3];

    for s in 0..samples {
        let col = x0_col + (s * (x1_col - x0_col - 1)) / (samples - 1).max(1);
        let mut y_top = None;
        let mut y_bot = None;
        for y in 0..mh {
            if mask[y * mw + col] {
                if y_top.is_none() {
                    y_top = Some(y);
                }
                y_bot = Some(y);
            }
        }
        let sx = (col as f64 + 0.5) / mw as f64 * 100.0;
        let ty = y_top.map_or(plane.box_pts[1], |y| (y as f64 + 0.5) / mh as f64 * 100.0);
        let by = y_bot.map_or(plane.box_pts[3], |y| (y as f64 + 0.5) / mh as f64 * 100.0);
        let pt_top = unproject_screen_point(&cam, aspect, sx, ty, depth_m);
        let pt_bot = unproject_screen_point(&cam, aspect, sx, by, depth_m);
        for p in [pt_top, pt_bot] {
            for k in 0..3 {
                min_w[k] = min_w[k].min(p[k]);
                max_w[k] = max_w[k].max(p[k]);
            }
        }
        skyline_world.push(pt_top);
        base_world.push(pt_bot);
    }

    let center = [
        r2(0.5 * (min_w[0] + max_w[0])),
        r2(0.5 * (min_w[1] + max_w[1])),
        r2(0.5 * (min_w[2] + max_w[2])),
    ];
    let width_m = (max_w[0] - min_w[0]).max(0.5);
    let height_m = (max_w[2] - min_w[2]).max(0.5);
    // Give 3D depth >= 25% of width so projected forms are solid volumes, not paper cutouts
    let thick_m = (width_m * 0.25).max(1.0);
    let size = [r2(width_m), r2(thick_m), r2(height_m)];

    let skyline_flag = format!(
        "--skyline \"{}\"",
        skyline_world
            .iter()
            .map(|p| format!("{:.1},{:.1},{:.1}", p[0], p[1], p[2]))
            .collect::<Vec<_>>()
            .join(";")
    );
    let focus_flag = format!("--focus {:.1},{:.1}", center[0], center[1]);
    let scene_add_cmd = format!(
        "rendom scene add {} class=free size=[{:.2},{:.2},{:.2}] at=[{:.2},{:.2},{:.2}] --by agent",
        plane.name, size[0], size[1], size[2], center[0], center[1], center[2]
    );

    let out_doc = json!({
        "schema": "rendom.picture_plane_projection/1",
        "plane": plane.name,
        "kind": plane.kind,
        "depth_m": r1(depth_m),
        "depth_reason": depth_reason,
        "camera": plan.camera,
        "bounds_world": {
            "min": [r2(min_w[0]), r2(min_w[1]), r2(min_w[2])],
            "max": [r2(max_w[0]), r2(max_w[1]), r2(max_w[2])],
            "center": center,
            "size": size,
        },
        "skyline_world": skyline_world,
        "base_world": base_world,
        "ready_flags": {
            "skyline_flag": skyline_flag,
            "focus_flag": focus_flag,
            "scene_add_cmd": scene_add_cmd,
        }
    });

    if let Some(par) = out_json.parent() && !par.as_os_str().is_empty() {
        let _ = std::fs::create_dir_all(par);
    }
    std::fs::write(out_json, serde_json::to_string_pretty(&out_doc).unwrap() + "\n").map_err(|e| {
        Error::new(Failure::Engine, "compose.io", format!("cannot write {}: {e}", shown(out_json)), "check output path")
    })?;

    if !plan.projected_planes.iter().any(|p| p == plane_name) {
        plan.projected_planes.push(plane_name.to_owned());
        save_plan(dir, &plan)?;
    }

    let dir_s = shown(dir);
    let next_cmd = if let Some(unproj) = plan
        .planes
        .iter()
        .find(|p| !p.is_sky && !plan.projected_planes.contains(&p.name))
    {
        format!(
            "rendom compose picture project {dir_s} --plane {} --out {dir_s}/{}.json",
            unproj.name, unproj.name
        )
    } else {
        format!("rendom compose picture status {dir_s}")
    };

    let mut data = out_doc;
    data["out"] = json!(shown(out_json));
    data["next_cmd"] = json!(next_cmd);
    Ok((data, vec![next_cmd]))
}

pub struct CheckArgs<'a> {
    pub dir: &'a Path,
    pub scene_path: Option<&'a Path>,
    pub image_path: Option<&'a Path>,
    pub side_image_path: Option<&'a Path>,
    pub reverse_image_path: Option<&'a Path>,
    pub time_path: Option<&'a Path>,
    pub shot: Option<&'a str>,
    pub at: Option<&'a str>,
    pub quality: Option<&'a str>,
    pub samples: Option<u32>,
    pub anyway: Option<&'a str>,
    pub usage: &'a str,
}

/// Extracts the rendered mask attributable to plane `p` from a combined solid mask:
/// excludes pixels intentionally covered by other target planes so adjacent/overlapping planes
/// never falsely penalize each other, while still penalizing all missing mass and all extra solid
/// spilling into sky!
fn rendered_mask_for_plane(
    plane_mask: &[bool],
    target_union: &[bool],
    rendered_solid: &[bool],
) -> Vec<bool> {
    let n = rendered_solid.len();
    let mut out = vec![false; n];
    for i in 0..n {
        let owned_by_other = target_union[i] && !plane_mask[i];
        out[i] = rendered_solid[i] && !owned_by_other;
    }
    out
}

/// Evaluates an offline PNG image (CPU-only) into `(w, h, rgb, solid_mask_on_grid, clay_contrast)`.
fn load_image_for_check(
    path: &Path,
    mw: usize,
    mh: usize,
) -> Result<(u32, u32, Vec<f32>, Vec<bool>, f64), Error> {
    let img = read_png(path).map_err(|e| {
        Error::new(
            Failure::NotFound,
            "compose.no_image",
            format!("cannot read {}: {e}", shown(path)),
            "pass an existing PNG file with --image",
        )
    })?;
    let (w, h, rgb8) = image_to_srgb_rgb8_bytes(&img)?;
    let rgb: Vec<f32> = rgb8.iter().map(|&b| f32::from(b) / 255.0).collect();
    let small = downsample_rgb(&rgb, w, h, mw as u32, mh as u32);
    // Estimate sky luma from top 2 rows (standard backlit dark-on-bright clay convention)
    let mut top_l: Vec<f64> = (0..(mw * 2).min(small.len()))
        .map(|i| f64::from(luma_of(small[i])))
        .collect();
    top_l.sort_by(|a, b| a.total_cmp(b));
    let sky_l = top_l.get(top_l.len() / 2).copied().unwrap_or(0.9);
    // Pixels notably darker (or much brighter if dark sky) than top-row sky count as solid
    let mut lumas: Vec<f64> = small.iter().map(|&c| f64::from(luma_of(c))).collect();
    let min_l = lumas.iter().copied().fold(1.0f64, f64::min);
    let max_l = lumas.iter().copied().fold(0.0f64, f64::max);
    let range = (max_l - min_l).max(0.0);
    let mut solid = vec![false; mw * mh];
    let mut sky_v = Vec::new();
    let mut sol_v = Vec::new();
    let sep = (range * 0.35).max(0.08);
    for (i, &lv) in lumas.iter().enumerate() {
        let is_sol = if sky_l >= 0.45 {
            sky_l - lv > sep
        } else {
            lv - sky_l > sep
        };
        solid[i] = is_sol;
        if is_sol {
            sol_v.push(lv);
        } else {
            sky_v.push(lv);
        }
    }
    lumas.sort_by(|a, b| a.total_cmp(b));
    let med = |v: &mut Vec<f64>| -> f64 {
        if v.is_empty() { 0.0 } else { v.sort_by(|a, b| a.total_cmp(b)); v[v.len() / 2] }
    };
    let contrast = if !sky_v.is_empty() && !sol_v.is_empty() {
        r3((med(&mut sky_v) - med(&mut sol_v)).abs())
    } else {
        r3(range)
    };
    Ok((w, h, rgb, solid, contrast))
}

pub fn run_check(args: &CheckArgs<'_>) -> Result<(Value, Vec<String>), Error> {
    let mut plan = load_plan(args.dir)?;
    let dir_s = shown(args.dir);
    let scene_s = args
        .scene_path
        .map(shown)
        .unwrap_or_else(|| "scene.json".into());

    // Handle explicit `--anyway "reason"` override on locked gates
    if let Some(reason) = args.anyway {
        if reason.trim().is_empty() {
            return Err(Error::new(
                Failure::Usage,
                "cli.usage",
                "--anyway requires a non-empty reason",
                "pass --anyway \"why this gate is overridden\"",
            ));
        }
        plan.overrides.push(GateOverride {
            gate: plan.gate.as_str().into(),
            reason: reason.trim().to_owned(),
            timestamp_s: now_secs(),
        });
        if plan.gate == Gate::Planes {
            plan.planes_confirmed = true;
            plan.gate = Gate::Clay;
        }
        save_plan(args.dir, &plan)?;
    }

    // Gate 0: refuse to check clay until planes have been looked at and confirmed once!
    if !plan.planes_confirmed || plan.gate == Gate::Planes {
        let next_cmd = format!("rendom compose picture plane {dir_s} --confirm");
        let fault = CheckFault {
            code: "picture.planes_unconfirmed".into(),
            plane: None,
            message: format!(
                "Gate '0:planes' is locked: inspect {dir_s}/planes.png and confirm or fix proposed regions before checking clay."
            ),
            advice: "Review numbered regions in planes.png, edit with --name/--regions/--add if needed, then run --confirm.".into(),
            command: next_cmd.clone(),
        };
        let data = json!({
            "verdict": "not_yet",
            "gate": Gate::Planes.as_str(),
            "faults": [fault],
            "next_cmd": next_cmd,
        });
        return Ok((data, vec![next_cmd]));
    }

    // CPU-only check path when `--image` is given (for offline clay / four-view verification)
    if let Some(img_path) = args.image_path {
        let t0 = Instant::now();
        let [mw, mh] = [plan.mask_size[0] as usize, plan.mask_size[1] as usize];
        let n = mw * mh;

        if plan.gate == Gate::FourViews {
            let mut faults = Vec::new();
            let mut view_stats = Vec::new();
            let (hw, hh, hrgb, hsol, _) = load_image_for_check(img_path, mw, mh)?;
            let hshare = hsol.iter().filter(|&&b| b).count() as f64 / n.max(1) as f64;
            let mut views = vec![("hero", hw, hh, hrgb, hshare)];
            view_stats.push(json!({ "view": "hero", "solid_share": r3(hshare) }));
            for (lbl, opt_p) in [("side", args.side_image_path), ("reverse", args.reverse_image_path)] {
                if let Some(p) = opt_p {
                    let (w, h, rgb, sol, _) = load_image_for_check(p, mw, mh)?;
                    let share = sol.iter().filter(|&&b| b).count() as f64 / n.max(1) as f64;
                    views.push((lbl, w, h, rgb, share));
                    view_stats.push(json!({ "view": lbl, "solid_share": r3(share) }));
                    if share < plan.thresholds.min_side_solid_share {
                        let fix_cmd = format!("rendom compose picture status {dir_s}");
                        faults.push(CheckFault {
                            code: "picture.stage_set_cutout".into(),
                            plane: None,
                            message: format!(
                                "view '{lbl}': solid fill drops to {:.1}% (< {:.1}%) — scene collapses to a thin stage-set cutout; gate '3:detail' stays locked.",
                                share * 100.0,
                                plan.thresholds.min_side_solid_share * 100.0
                            ),
                            advice: "Give main forms closed backs and >= 20% 3D thickness, then re-run compose picture check.".into(),
                            command: fix_cmd,
                        });
                    }
                }
            }
            let views_png = args.dir.join("4views.png");
            render_four_views_sheet(&views, &views_png)?;
            let render_ms = r1(t0.elapsed().as_secs_f64() * 1000.0);
            let passed = faults.is_empty() || args.anyway.is_some();
            if passed {
                plan.gate = Gate::Detail;
            }
            let next_cmd = if passed {
                format!("rendom compose picture status {dir_s}")
            } else {
                faults[0].command.clone()
            };
            plan.last_check = Some(LastCheck {
                gate: Gate::FourViews.as_str().into(),
                verdict: if passed { "pass".into() } else { "not_yet".into() },
                scene: scene_s.clone(),
                render_ms,
                clay_contrast: None,
                planes: Vec::new(),
                faults: faults.clone(),
                next_cmd: next_cmd.clone(),
                artifact_png: Some(shown(&views_png)),
            });
            save_plan(args.dir, &plan)?;
            return Ok((
                json!({
                    "verdict": if passed { "pass" } else { "not_yet" },
                    "gate": Gate::FourViews.as_str(),
                    "next_gate": plan.gate.as_str(),
                    "render_ms": render_ms,
                    "views": view_stats,
                    "four_views_png": shown(&views_png),
                    "faults": faults,
                    "next_cmd": next_cmd,
                }),
                vec![next_cmd],
            ));
        }

        let active_gate = plan.gate;
        let (rw, rh, rgb, rendered_solid, clay_contrast) = load_image_for_check(img_path, mw, mh)?;
        let render_ms = r1(t0.elapsed().as_secs_f64() * 1000.0);
        let mut faults = Vec::new();
        let mut plane_metrics = Vec::new();

        if active_gate == Gate::Clay && clay_contrast < plan.thresholds.min_clay_contrast {
            let fix_cmd = if let Some(sp) = args.scene_path {
                format!(
                    "rendom scene set looks.sky.values.low [1.24,1.24,1.26] --scene {} --by agent --dry-run",
                    shown(sp)
                )
            } else {
                format!("rendom compose picture status {dir_s}")
            };
            faults.push(CheckFault {
                code: "picture.flat_clay_contrast".into(),
                plane: None,
                message: format!(
                    "clay sky-to-solid contrast is {:.2} (< {:.2}): grey sky over bright ground washes out planes; silhouettes cannot be measured.",
                    clay_contrast, plan.thresholds.min_clay_contrast
                ),
                advice: "Use dark matte solids against a bright backlit sky before checking silhouettes.".into(),
                command: fix_cmd,
            });
        }

        let mut target_solid = vec![false; n];
        let solid_planes: Vec<&PlaneDef> = plan.planes.iter().filter(|p| !p.is_sky).collect();
        let plane_masks: Vec<Vec<bool>> = solid_planes
            .iter()
            .map(|p| decode_mask_rle(&p.mask_rle, n))
            .collect();
        for pm in &plane_masks {
            for i in 0..n {
                if pm[i] {
                    target_solid[i] = true;
                }
            }
        }
        for (p, pm) in solid_planes.iter().zip(plane_masks.iter()) {
            let r_for_p = rendered_mask_for_plane(pm, &target_solid, &rendered_solid);
            let (metric, diag) = compare_plane_masks(p, pm, &r_for_p, mw, mh, &plan.thresholds);
            if let Some(msg) = diag {
                let fix_cmd = format!(
                    "rendom compose picture project {dir_s} --plane {} --depth {:.1} --out {dir_s}/{}.json",
                    p.name, p.depth_m, p.name
                );
                faults.push(CheckFault {
                    code: "picture.plane_mismatch".into(),
                    plane: Some(p.name.clone()),
                    message: msg,
                    advice: format!(
                        "Adjust '{}' height/extents to match {dir_s}/overlay.png (red = missing, cyan = extra), then re-check.",
                        p.name
                    ),
                    command: fix_cmd,
                });
            }
            plane_metrics.push(metric);
        }

        let overlay_png = args.dir.join("overlay.png");
        render_check_overlay(&rgb, rw, rh, &target_solid, &rendered_solid, mw, mh, &plane_metrics, &overlay_png)?;
        let passed = faults.is_empty() || args.anyway.is_some();
        if passed {
            plan.gate = active_gate.next();
        }
        let next_cmd = if passed {
            format!("rendom compose picture status {dir_s}")
        } else {
            faults[0].command.clone()
        };
        plan.last_check = Some(LastCheck {
            gate: active_gate.as_str().into(),
            verdict: if passed { "pass".into() } else { "not_yet".into() },
            scene: scene_s,
            render_ms,
            clay_contrast: Some(clay_contrast),
            planes: plane_metrics.clone(),
            faults: faults.clone(),
            next_cmd: next_cmd.clone(),
            artifact_png: Some(shown(&overlay_png)),
        });
        save_plan(args.dir, &plan)?;
        return Ok((
            json!({
                "verdict": if passed { "pass" } else { "not_yet" },
                "gate": active_gate.as_str(),
                "next_gate": plan.gate.as_str(),
                "render_ms": render_ms,
                "clay_contrast": clay_contrast,
                "overlay_png": shown(&overlay_png),
                "planes": plane_metrics,
                "faults": faults,
                "next_cmd": next_cmd,
            }),
            vec![next_cmd],
        ));
    }

    let scene_path = args.scene_path.ok_or_else(|| {
        Error::new(
            Failure::Usage,
            "cli.usage",
            "pass --scene SCENE.json (or --image FILE for offline PNG check)",
            format!("rendom compose picture check {dir_s} --scene scene.json"),
        )
    })?;
    let folder = scene_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let strikes = crate::commands::load_time(Some(scene_path), args.time_path, args.usage)?
        .time
        .strikes;
    let laid = Laid::read(scene_path, &strikes)?;
    let scene = &laid.solved.scene;
    let time = film_time(scene_path, args.time_path, args.usage, scene)?;
    let frame_i = match args.at {
        Some(at_s) => resolve_frame(at_s, &time)?,
        None => {
            let shot = args
                .shot
                .and_then(|s| scene.shots.iter().find(|sh| sh.name.as_str() == s))
                .or_else(|| scene.shots.first());
            if let Some(sh) = shot {
                time.rate.tick_to_frame(sh.from.resolve(&time.strikes)?).max(0) as u32
            } else {
                0
            }
        }
    };

    let way = match args.quality {
        Some("clay") => Way::Clay,
        Some("raw") => Way::Raw,
        Some("draft" | "look" | "final") => Way::Full,
        _ => Way::Fast,
    };
    let quality = Quality {
        size: exact_aspect_size(scene.frame, 512),
        samples: args.samples.unwrap_or(2),
        half_size: BTreeSet::new(),
        denoise: false,
        file: FileFormat::Png16Small,
        way,
    };

    let gpu = Device::new(DeviceOptions::default()).map_err(rendom_render::error::of_card)?;
    let mut cache = Cache::new();

    match plan.gate {
        Gate::FourViews => {
            let t0 = Instant::now();
            let tick = time.rate.frame_to_tick(i64::from(frame_i));
            let base_cam = state_at(scene, &time.strikes, tick)?.camera;
            let shot_idx = args
                .shot
                .and_then(|n| scene.shots.iter().position(|s| s.name.as_str() == n))
                .unwrap_or(0);

            // Derive 4 views around scene main center: hero, forward, side (+65 deg), reverse (165 deg)
            let [right, fwd, _up] = base_cam.axes();
            let to_t = [
                base_cam.target[0] - base_cam.pos[0],
                base_cam.target[1] - base_cam.pos[1],
                base_cam.target[2] - base_cam.pos[2],
            ];
            let dist = (to_t[0] * to_t[0] + to_t[1] * to_t[1] + to_t[2] * to_t[2]).sqrt().max(5.0);
            let pivot = [
                base_cam.pos[0] + fwd[0] * dist * 0.65,
                base_cam.pos[1] + fwd[1] * dist * 0.65,
                base_cam.pos[2] + fwd[2] * dist * 0.65,
            ];
            let orbit = |deg: f32| -> Camera {
                let rad = deg.to_radians();
                let d0 = [base_cam.pos[0] - pivot[0], base_cam.pos[1] - pivot[1], base_cam.pos[2] - pivot[2]];
                let nx = d0[0] * rad.cos() - d0[1] * rad.sin();
                let ny = d0[0] * rad.sin() + d0[1] * rad.cos();
                Camera {
                    pos: [pivot[0] + nx, pivot[1] + ny, pivot[2] + d0[2].max(0.5)],
                    target: pivot,
                    vfov: base_cam.vfov,
                    focus: base_cam.focus,
                    aperture: base_cam.aperture,
                    shift: [0.0, 0.0],
                }
            };
            let forward_cam = Camera {
                pos: [
                    base_cam.pos[0] + fwd[0] * dist * 0.28 + right[0] * dist * 0.05,
                    base_cam.pos[1] + fwd[1] * dist * 0.28 + right[1] * dist * 0.05,
                    base_cam.pos[2] + fwd[2] * dist * 0.28,
                ],
                target: base_cam.target,
                ..base_cam
            };
            let cam_list = [
                ("hero", base_cam),
                ("forward", forward_cam),
                ("side", orbit(65.0)),
                ("reverse", orbit(165.0)),
            ];

            let mut rendered_views = Vec::with_capacity(4);
            let mut view_stats = Vec::with_capacity(4);
            let mut faults = Vec::new();
            let mut work_scene: Scene = scene.clone();

            for (label, cam) in cam_list {
                work_scene.shots[shot_idx].camera = vec![CameraKey {
                    at: work_scene.shots[shot_idx].from.clone(),
                    ease: Ease::Line,
                    corner: false,
                    camera: cam,
                }];
                let drawn = render_one_cached(&gpu, &mut cache, &work_scene, &time, folder, &quality, frame_i)?;
                let (w, h, rgb, _ids, depth) = extract_drawn_buffers(&drawn)?;
                let solid_share = if let Some(db) = &depth {
                    db.iter().filter(|&&d| d > 0.01 && d.is_finite()).count() as f64 / db.len().max(1) as f64
                } else {
                    // Fallback: non-flat pixels
                    1.0
                };
                rendered_views.push((label, w, h, rgb, solid_share));
                view_stats.push(json!({ "view": label, "solid_share": r3(solid_share) }));
                if (label == "side" || label == "reverse") && solid_share < plan.thresholds.min_side_solid_share {
                    let fix_cmd = format!(
                        "rendom compose picture status {dir_s}"
                    );
                    faults.push(CheckFault {
                        code: "picture.stage_set_cutout".into(),
                        plane: None,
                        message: format!(
                            "view '{label}': solid fill drops to {:.1}% (< {:.1}%) — scene collapses to a thin stage-set cutout from this angle; gate '3:detail' stays locked.",
                            solid_share * 100.0,
                            plan.thresholds.min_side_solid_share * 100.0
                        ),
                        advice: "Give main forms closed backs and >= 20% 3D thickness, then re-run compose picture check.".into(),
                        command: fix_cmd,
                    });
                }
            }

            let views_png = args.dir.join("4views.png");
            render_four_views_sheet(&rendered_views, &views_png)?;
            let render_ms = r1(t0.elapsed().as_secs_f64() * 1000.0);

            let passed = faults.is_empty() || args.anyway.is_some();
            if passed {
                plan.gate = Gate::Detail;
            }
            let next_cmd = format!("rendom compose picture check {dir_s} --scene {scene_s}");
            plan.last_check = Some(LastCheck {
                gate: Gate::FourViews.as_str().into(),
                verdict: if passed { "pass".into() } else { "not_yet".into() },
                scene: scene_s.clone(),
                render_ms,
                clay_contrast: None,
                planes: Vec::new(),
                faults: faults.clone(),
                next_cmd: next_cmd.clone(),
                artifact_png: Some(shown(&views_png)),
            });
            save_plan(args.dir, &plan)?;

            let data = json!({
                "verdict": if passed { "pass" } else { "not_yet" },
                "gate": Gate::FourViews.as_str(),
                "next_gate": plan.gate.as_str(),
                "render_ms": render_ms,
                "views": view_stats,
                "four_views_png": shown(&views_png),
                "faults": faults,
                "next_cmd": next_cmd,
            });
            Ok((data, vec![next_cmd]))
        }
        Gate::Clay | Gate::Detail | Gate::Final | Gate::Done => {
            let active_gate = plan.gate;
            let t0 = Instant::now();
            let drawn = render_one_cached(&gpu, &mut cache, scene, &time, folder, &quality, frame_i)?;
            let render_ms = r1(t0.elapsed().as_secs_f64() * 1000.0);
            let (rw, rh, rgb, _ids, depth) = extract_drawn_buffers(&drawn)?;
            let [mw, mh] = [plan.mask_size[0] as usize, plan.mask_size[1] as usize];
            let n = mw * mh;

            // Downsample rendered RGB and depth to mask grid
            let small_rgb = downsample_rgb(&rgb, rw, rh, mw as u32, mh as u32);
            let mut rendered_solid = vec![false; n];
            let mut sky_lumas = Vec::new();
            let mut solid_lumas = Vec::new();
            if let Some(db) = &depth {
                for my in 0..mh {
                    let sy = (my * rh as usize / mh).min(rh as usize - 1);
                    for mx in 0..mw {
                        let sx = (mx * rw as usize / mw).min(rw as usize - 1);
                        let d = db[sy * rw as usize + sx];
                        let lv = f64::from(luma_of(small_rgb[my * mw + mx]));
                        if d > 0.01 && d.is_finite() {
                            rendered_solid[my * mw + mx] = true;
                            solid_lumas.push(lv);
                        } else {
                            sky_lumas.push(lv);
                        }
                    }
                }
            } else {
                // Fallback without depth buffer: darker than median+0.05 = solid
                let mut lumas: Vec<f64> = small_rgb.iter().map(|&c| f64::from(luma_of(c))).collect();
                lumas.sort_by(|a, b| a.total_cmp(b));
                let thr_l = lumas[lumas.len() * 65 / 100];
                for i in 0..n {
                    let lv = f64::from(luma_of(small_rgb[i]));
                    if lv < thr_l {
                        rendered_solid[i] = true;
                        solid_lumas.push(lv);
                    } else {
                        sky_lumas.push(lv);
                    }
                }
            }

            let median = |v: &mut Vec<f64>| -> f64 {
                if v.is_empty() {
                    return 0.0;
                }
                v.sort_by(|a, b| a.total_cmp(b));
                v[v.len() / 2]
            };
            let sky_med = median(&mut sky_lumas);
            let solid_med = median(&mut solid_lumas);
            let clay_contrast = if !sky_lumas.is_empty() && !solid_lumas.is_empty() {
                r3((sky_med - solid_med).abs())
            } else {
                1.0
            };

            let mut faults = Vec::new();
            let mut plane_metrics = Vec::new();

            // Check flat clay contrast at Gate 1:clay (catches grey sky over grey clay washing out silhouettes)
            if active_gate == Gate::Clay
                && !sky_lumas.is_empty()
                && !solid_lumas.is_empty()
                && clay_contrast < plan.thresholds.min_clay_contrast
            {
                let sky_look = scene
                    .looks
                    .iter()
                    .find(|(_, l)| l.kind.as_str() == "light.sky")
                    .map(|(n, _)| n.as_str())
                    .unwrap_or("sky");
                let fix_cmd = format!(
                    "rendom scene set looks.{sky_look}.values.low [1.24,1.24,1.26] --scene {scene_s} --by agent --dry-run"
                );
                faults.push(CheckFault {
                    code: "picture.flat_clay_contrast".into(),
                    plane: None,
                    message: format!(
                        "clay sky-to-solid contrast is {:.2} (< {:.2}): grey sky over bright ground washes out planes; silhouettes cannot be measured.",
                        clay_contrast, plan.thresholds.min_clay_contrast
                    ),
                    advice: "Use dark matte solids against a bright backlit sky before checking silhouettes.".into(),
                    command: fix_cmd,
                });
            }

            // Build combined target solid mask + evaluate each non-sky plane
            let mut target_solid = vec![false; n];
            let solid_planes: Vec<&PlaneDef> = plan.planes.iter().filter(|p| !p.is_sky).collect();
            let plane_masks: Vec<Vec<bool>> = solid_planes
                .iter()
                .map(|p| decode_mask_rle(&p.mask_rle, n))
                .collect();
            for pm in &plane_masks {
                for i in 0..n {
                    if pm[i] {
                        target_solid[i] = true;
                    }
                }
            }

            for (p, pm) in solid_planes.iter().zip(plane_masks.iter()) {
                let r_for_p = rendered_mask_for_plane(pm, &target_solid, &rendered_solid);
                let (metric, diag) = compare_plane_masks(p, pm, &r_for_p, mw, mh, &plan.thresholds);
                if let Some(msg) = diag {
                    let fix_cmd = format!(
                        "rendom compose picture project {dir_s} --plane {} --depth {:.1} --out {dir_s}/{}.json",
                        p.name, p.depth_m, p.name
                    );
                    faults.push(CheckFault {
                        code: "picture.plane_mismatch".into(),
                        plane: Some(p.name.clone()),
                        message: msg,
                        advice: format!(
                            "Adjust '{}' height/extents to match {dir_s}/overlay.png (red = missing, cyan = extra), then re-check.",
                            p.name
                        ),
                        command: fix_cmd,
                    });
                }
                plane_metrics.push(metric);
            }

            // Overall silhouette summary overlay
            let overlay_png = args.dir.join("overlay.png");
            render_check_overlay(
                &rgb,
                rw,
                rh,
                &target_solid,
                &rendered_solid,
                mw,
                mh,
                &plane_metrics,
                &overlay_png,
            )?;

            let passed = faults.is_empty() || args.anyway.is_some();
            if passed {
                plan.gate = active_gate.next();
            }
            let next_cmd = if passed {
                if plan.gate == Gate::Done {
                    format!("rendom compose picture status {dir_s}")
                } else {
                    format!("rendom compose picture check {dir_s} --scene {scene_s}")
                }
            } else {
                faults
                    .first()
                    .map(|f| f.command.clone())
                    .unwrap_or_else(|| format!("rendom compose picture status {dir_s}"))
            };

            plan.last_check = Some(LastCheck {
                gate: active_gate.as_str().into(),
                verdict: if passed { "pass".into() } else { "not_yet".into() },
                scene: scene_s.clone(),
                render_ms,
                clay_contrast: Some(clay_contrast),
                planes: plane_metrics.clone(),
                faults: faults.clone(),
                next_cmd: next_cmd.clone(),
                artifact_png: Some(shown(&overlay_png)),
            });
            save_plan(args.dir, &plan)?;

            let data = json!({
                "verdict": if passed { "pass" } else { "not_yet" },
                "gate": active_gate.as_str(),
                "next_gate": plan.gate.as_str(),
                "render_ms": render_ms,
                "clay_contrast": clay_contrast,
                "overlay_png": shown(&overlay_png),
                "planes": plane_metrics,
                "faults": faults,
                "next_cmd": next_cmd,
            });
            Ok((data, vec![next_cmd]))
        }
        Gate::Planes => unreachable!("handled above"),
    }
}

pub fn run_status(dir: &Path) -> Result<(Value, Vec<String>), Error> {
    let plan = load_plan(dir)?;
    let dir_s = shown(dir);

    let (where_now, missing, next_cmd) = match plan.gate {
        Gate::Planes => (
            "Gate 0:planes — inspect numbered regions in planes.png, edit any wrong mask, then confirm.",
            vec!["planes not yet confirmed".to_owned()],
            format!("rendom compose picture plane {dir_s} --confirm"),
        ),
        Gate::Clay => {
            let unproj: Vec<String> = plan
                .planes
                .iter()
                .filter(|p| !p.is_sky && !plan.projected_planes.contains(&p.name))
                .map(|p| format!("plane '{}' not yet projected", p.name))
                .collect();
            let cmd = if let Some(lc) = &plan.last_check
                && lc.verdict == "not_yet"
            {
                lc.next_cmd.clone()
            } else if let Some(first) = plan
                .planes
                .iter()
                .find(|p| !p.is_sky && !plan.projected_planes.contains(&p.name))
            {
                format!(
                    "rendom compose picture project {dir_s} --plane {} --out {dir_s}/{}.json",
                    first.name, first.name
                )
            } else {
                format!("rendom compose picture check {dir_s} --scene scene.json")
            };
            (
                "Gate 1:clay — project planes and match backlit clay silhouettes (detail & dressing stay locked until clay passes).",
                if unproj.is_empty() { vec!["clay check not yet passed".into()] } else { unproj },
                cmd,
            )
        }
        Gate::FourViews => (
            "Gate 2:four_views — verify hero, forward, side, and reverse views are solid 3D forms (detail stays locked until 4 views pass).",
            vec!["four-view world check not yet passed".into()],
            plan.last_check
                .as_ref()
                .map(|lc| format!("rendom compose picture check {dir_s} --scene {}", lc.scene))
                .unwrap_or_else(|| format!("rendom compose picture check {dir_s} --scene scene.json")),
        ),
        Gate::Detail => (
            "Gate 3:detail — add surface relief, materials, light, and air while holding the approved silhouette.",
            vec!["detail silhouette check not yet passed".into()],
            plan.last_check
                .as_ref()
                .map(|lc| format!("rendom compose picture check {dir_s} --scene {}", lc.scene))
                .unwrap_or_else(|| format!("rendom compose picture check {dir_s} --scene scene.json")),
        ),
        Gate::Final => (
            "Gate 4:final — final silhouette and frame-time check.",
            vec!["final check not yet passed".into()],
            plan.last_check
                .as_ref()
                .map(|lc| format!("rendom compose picture check {dir_s} --scene {}", lc.scene))
                .unwrap_or_else(|| format!("rendom compose picture check {dir_s} --scene scene.json")),
        ),
        Gate::Done => (
            "All gates passed — scene matches the picture across silhouettes, four views, detail, and final check.",
            Vec::new(),
            format!("rendom compose picture status {dir_s}"),
        ),
    };

    let data = json!({
        "gate": plan.gate.as_str(),
        "where": where_now,
        "planes_confirmed": plan.planes_confirmed,
        "missing": missing,
        "camera": plan.camera,
        "thresholds": plan.thresholds,
        "planes": plan.planes.iter().map(|p| json!({
            "name": p.name, "kind": p.kind, "order": p.order, "is_sky": p.is_sky,
            "depth_m": p.depth_m, "depth_reason": p.depth_reason,
            "projected": plan.projected_planes.contains(&p.name),
        })).collect::<Vec<_>>(),
        "overrides": plan.overrides,
        "last_check": plan.last_check,
        "next_cmd": next_cmd,
    });
    Ok((data, vec![next_cmd]))
}
