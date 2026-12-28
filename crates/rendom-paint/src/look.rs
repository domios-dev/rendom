//! Alignment inspection and small-shift healing (`rendom shot paint look PAINT.png`).
//!
//! Picture models frequently shift silhouettes by a few pixels. `inspect_and_heal` measures:
//! 1. Exact dimensions against the session frame.
//! 2. Outside-mask changes (pixel count, max RGB delta, bounding box).
//! 3. Local edge shifts along true object silhouettes & depth edges inside the mask (in pixels
//!    and centimetres via `depth.exr`).
//! Small shifts (`<= heal_max_px`) are smoothly warped back onto the true silhouettes (`healed.png`)
//! while keeping pixels outside the mask bit-identical. Larger shifts (`> max_shift_px`) are
//! refused with `shot_paint.edge_shift` naming the worst place `(x, y)` in px & % and object.

use crate::refused;
use crate::session::{PaintSession, read_f32_buffer, read_ids_buffer};
use crate::tile::{read_rgba8_png, read_scalar_png, write_rgba8_png};
use rendom_core::Error;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct LookOptions {
    /// Shifts up to this many pixels can be smoothly healed.
    pub heal_max_px: f32,
    /// Shifts above this many pixels are refused outright.
    pub max_shift_px: f32,
    /// Outside-mask per-channel RGB delta threshold (in 0..255) counted as touched.
    pub outside_tol: u8,
}

impl Default for LookOptions {
    fn default() -> Self {
        Self {
            heal_max_px: 6.0,
            max_shift_px: 12.0,
            outside_tol: 2,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LookReport {
    pub width: u32,
    pub height: u32,
    pub edge_samples: usize,
    pub outside_mask_pixels: usize,
    pub outside_mask_max_delta: u8,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outside_mask_bbox: Option<[u32; 4]>,
    pub median_shift_px: f32,
    pub p95_shift_px: f32,
    pub max_shift_px: f32,
    pub max_shift_cm: f32,
    pub worst_place_px: [u32; 2],
    pub worst_place_pct: [f32; 2],
    pub worst_object: String,
    pub healed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub healed_path: Option<String>,
    pub after_median_shift_px: f32,
    pub after_max_shift_px: f32,
}

fn luma_u8(rgba: &[u8], idx: usize) -> f32 {
    let r = f32::from(rgba[4 * idx]) / 255.0;
    let g = f32::from(rgba[4 * idx + 1]) / 255.0;
    let b = f32::from(rgba[4 * idx + 2]) / 255.0;
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// Sobel gradient magnitude `[0, ~1.4]` for edge matching.
fn gradient_mag(rgba: &[u8], w: usize, h: usize) -> Vec<f32> {
    let mut luma = vec![0.0f32; w * h];
    for i in 0..w * h {
        luma[i] = luma_u8(rgba, i);
    }
    let mut grad = vec![0.0f32; w * h];
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let at = |xx: usize, yy: usize| luma[yy * w + xx];
            let gx = -at(x - 1, y - 1) - 2.0 * at(x - 1, y) - at(x - 1, y + 1)
                + at(x + 1, y - 1) + 2.0 * at(x + 1, y) + at(x + 1, y + 1);
            let gy = -at(x - 1, y - 1) - 2.0 * at(x, y - 1) - at(x + 1, y - 1)
                + at(x - 1, y + 1) + 2.0 * at(x, y + 1) + at(x + 1, y + 1);
            grad[y * w + x] = (gx * gx + gy * gy).sqrt();
        }
    }
    grad
}

struct ShiftAnchor {
    x: u32,
    y: u32,
    dx: f32,
    dy: f32,
    dist: f32,
}

/// Measures local shift `(dx, dy)` of painted edges relative to reference edges on sampled outline anchors.
fn measure_edge_shifts(
    ref_grad: &[f32],
    paint_grad: &[f32],
    outline: &[f32],
    mask: &[f32],
    w: usize,
    h: usize,
    search_radius: i32,
) -> Vec<ShiftAnchor> {
    let patch_r: i32 = 4;
    let margin = search_radius + patch_r + 1;
    let stride = ((w.max(h) / 160).max(2)) as usize;
    let mut anchors = Vec::new();

    for y in (margin as usize..h.saturating_sub(margin as usize)).step_by(stride) {
        for x in (margin as usize..w.saturating_sub(margin as usize)).step_by(stride) {
            let idx = y * w + x;
            if outline[idx] < 0.5 || mask[idx] < 0.5 {
                continue;
            }
            // Only anchor where the reference image actually has a visible edge gradient.
            let mut ref_energy = 0.0f32;
            let mut paint_energy = 0.0f32;
            for py in -patch_r..=patch_r {
                for px in -patch_r..=patch_r {
                    let i = ((y as i32 + py) as usize) * w + ((x as i32 + px) as usize);
                    ref_energy += ref_grad[i] * ref_grad[i];
                    paint_energy += paint_grad[i] * paint_grad[i];
                }
            }
            if ref_energy < 0.04 || paint_energy < 0.01 {
                continue;
            }
            let ref_norm = ref_energy.sqrt();
            // Zero-shift normalized correlation first; prefer zero if already aligned.
            let score_at = |dx: i32, dy: i32| -> f32 {
                let mut dot = 0.0f32;
                let mut pe = 0.0f32;
                for py in -patch_r..=patch_r {
                    let ry = (y as i32 + py) as usize;
                    let qy = (y as i32 + py + dy) as usize;
                    for px in -patch_r..=patch_r {
                        let rx = (x as i32 + px) as usize;
                        let qx = (x as i32 + px + dx) as usize;
                        let rg = ref_grad[ry * w + rx];
                        let pg = paint_grad[qy * w + qx];
                        dot += rg * pg;
                        pe += pg * pg;
                    }
                }
                if pe < 1e-6 {
                    return -1.0;
                }
                let ncc = dot / (ref_norm * pe.sqrt());
                // Tiny quadratic preference for smaller shifts prevents false jumps along straight edges.
                ncc - 0.0008 * ((dx * dx + dy * dy) as f32)
            };

            let s0 = score_at(0, 0);
            let mut best_score = s0;
            let mut best = (0i32, 0i32);
            // Coarse-to-fine search: step 2 then refine +-2 around best.
            for dy in (-search_radius..=search_radius).step_by(2) {
                for dx in (-search_radius..=search_radius).step_by(2) {
                    let s = score_at(dx, dy);
                    if s > best_score {
                        best_score = s;
                        best = (dx, dy);
                    }
                }
            }
            let (cx, cy) = best;
            for dy in (cy - 2).max(-search_radius)..=(cy + 2).min(search_radius) {
                for dx in (cx - 2).max(-search_radius)..=(cx + 2).min(search_radius) {
                    let s = score_at(dx, dy);
                    if s > best_score {
                        best_score = s;
                        best = (dx, dy);
                    }
                }
            }
            // Require meaningful improvement over zero-shift so noise isn't mistaken for a shift.
            if best != (0, 0) && best_score - s0 < 0.03 {
                best = (0, 0);
            }
            let dist = ((best.0 * best.0 + best.1 * best.1) as f32).sqrt();
            anchors.push(ShiftAnchor {
                x: x as u32,
                y: y as u32,
                dx: best.0 as f32,
                dy: best.1 as f32,
                dist,
            });
        }
    }
    anchors
}

/// Bilinear RGBA sample with clamping.
fn sample_rgba_bilinear(rgba: &[u8], w: usize, h: usize, x: f32, y: f32) -> [u8; 4] {
    let x = x.clamp(0.0, (w - 1) as f32);
    let y = y.clamp(0.0, (h - 1) as f32);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let mut out = [0u8; 4];
    for c in 0..4 {
        let p00 = f32::from(rgba[4 * (y0 * w + x0) + c]);
        let p10 = f32::from(rgba[4 * (y0 * w + x1) + c]);
        let p01 = f32::from(rgba[4 * (y1 * w + x0) + c]);
        let p11 = f32::from(rgba[4 * (y1 * w + x1) + c]);
        let top = p00 + (p10 - p00) * fx;
        let bot = p01 + (p11 - p01) * fx;
        out[c] = (top + (bot - top) * fy).round().clamp(0.0, 255.0) as u8;
    }
    out
}

/// Smooth inverse-distance-weighted warp field on a coarse grid, bilinearly upsampled,
/// applied strictly inside `mask` (outside `mask` copies reference `ref_rgba` bit-for-bit).
fn heal_warp(
    ref_rgba: &[u8],
    paint_rgba: &[u8],
    mask: &[f32],
    w: usize,
    h: usize,
    anchors: &[ShiftAnchor],
) -> Vec<u8> {
    let step = 16usize;
    let gw = (w + step - 1) / step + 1;
    let gh = (h + step - 1) / step + 1;
    let mut grid = vec![[0.0f32; 2]; gw * gh];
    let sigma2 = 64.0f32 * 64.0f32;

    for gy in 0..gh {
        let py = (gy * step).min(h - 1) as f32;
        for gx in 0..gw {
            let px = (gx * step).min(w - 1) as f32;
            let mut sum_w = 0.0f32;
            let mut sum_dx = 0.0f32;
            let mut sum_dy = 0.0f32;
            for a in anchors {
                let rx = px - a.x as f32;
                let ry = py - a.y as f32;
                let d2 = rx * rx + ry * ry;
                let wgt = (-d2 / (2.0 * sigma2)).exp();
                sum_w += wgt;
                sum_dx += wgt * a.dx;
                sum_dy += wgt * a.dy;
            }
            if sum_w > 1e-6 {
                grid[gy * gw + gx] = [sum_dx / sum_w, sum_dy / sum_w];
            }
        }
    }

    let mut out = ref_rgba.to_vec();
    for y in 0..h {
        let fy = (y as f32) / (step as f32);
        let gy0 = (fy.floor() as usize).min(gh - 2);
        let ty = fy - gy0 as f32;
        for x in 0..w {
            let i = y * w + x;
            if mask[i] < 0.5 {
                // Strictly untouched outside mask!
                continue;
            }
            let fx = (x as f32) / (step as f32);
            let gx0 = (fx.floor() as usize).min(gw - 2);
            let tx = fx - gx0 as f32;
            let g00 = grid[gy0 * gw + gx0];
            let g10 = grid[gy0 * gw + gx0 + 1];
            let g01 = grid[(gy0 + 1) * gw + gx0];
            let g11 = grid[(gy0 + 1) * gw + gx0 + 1];
            let dx = (g00[0] + (g10[0] - g00[0]) * tx) * (1.0 - ty)
                + (g01[0] + (g11[0] - g01[0]) * tx) * ty;
            let dy = (g00[1] + (g10[1] - g00[1]) * tx) * (1.0 - ty)
                + (g01[1] + (g11[1] - g01[1]) * tx) * ty;
            let px = sample_rgba_bilinear(paint_rgba, w, h, x as f32 + dx, y as f32 + dy);
            out[4 * i..4 * i + 4].copy_from_slice(&px);
        }
    }
    out
}

/// Inspects `paint_path` against `session` (in `session_dir`), measuring edge shift and outside-mask
/// touches. Heals small shifts into `out_healed` when `Some` and shift is within `heal_max_px`;
/// refuses larger shifts (`> max_shift_px`) with exact pixel/percent place and object name.
pub fn inspect_and_heal(
    session: &PaintSession,
    session_dir: &Path,
    paint_path: &Path,
    out_healed: Option<&Path>,
    opts: &LookOptions,
) -> Result<LookReport, Error> {
    let (pw, ph, paint_rgba, _) = read_rgba8_png(paint_path)?;
    if [pw, ph] != session.frame_size {
        return Err(refused(
            "shot_paint.wrong_size",
            format!(
                "painting {} is {pw}x{ph}, session frame is {}x{}",
                paint_path.display(),
                session.frame_size[0],
                session.frame_size[1]
            ),
            format!(
                "supply a painting matching {}x{}",
                session.frame_size[0], session.frame_size[1]
            ),
        ));
    }

    let ref_path = session_dir.join(&session.files.clean);
    let ref_path = if ref_path.is_file() {
        ref_path
    } else {
        session_dir.join(&session.files.frame)
    };
    let (rw, rh, ref_rgba, _) = read_rgba8_png(&ref_path)?;
    if [rw, rh] != session.frame_size {
        return Err(refused(
            "shot_paint.bad_session",
            format!("session reference {} has wrong size {rw}x{rh}", ref_path.display()),
            "re-run `rendom shot paint start`",
        ));
    }
    let (_, _, outline) = read_scalar_png(&session_dir.join(&session.files.outline))?;
    let (_, _, mask) = read_scalar_png(&session_dir.join(&session.files.mask))?;
    let (_, _, _, depth) = read_f32_buffer(&session_dir.join(&session.files.depth_exr))?;
    let ids = read_ids_buffer(
        &session_dir.join(&session.files.ids_bin),
        (pw as usize) * (ph as usize),
    )?;

    let (w, h) = (pw as usize, ph as usize);

    // 1. Check outside-mask touches.
    let mut outside_pixels = 0usize;
    let mut outside_max = 0u8;
    let mut ob_min = [u32::MAX, u32::MAX];
    let mut ob_max = [0u32, 0u32];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if mask[i] >= 0.5 {
                continue;
            }
            let d = (0..3)
                .map(|c| paint_rgba[4 * i + c].abs_diff(ref_rgba[4 * i + c]))
                .max()
                .unwrap_or(0);
            if d > outside_max {
                outside_max = d;
            }
            if d > opts.outside_tol {
                outside_pixels += 1;
                ob_min[0] = ob_min[0].min(x as u32);
                ob_min[1] = ob_min[1].min(y as u32);
                ob_max[0] = ob_max[0].max(x as u32);
                ob_max[1] = ob_max[1].max(y as u32);
            }
        }
    }
    let outside_bbox = (outside_pixels > 0).then(|| {
        [
            ob_min[0],
            ob_min[1],
            ob_max[0] - ob_min[0] + 1,
            ob_max[1] - ob_min[1] + 1,
        ]
    });

    // 2. Measure silhouette/depth edge shifts.
    let search_r = (opts.max_shift_px.ceil() as i32 + 4).clamp(6, 24);
    let ref_grad = gradient_mag(&ref_rgba, w, h);
    let paint_grad = gradient_mag(&paint_rgba, w, h);
    let anchors = measure_edge_shifts(&ref_grad, &paint_grad, &outline, &mask, w, h, search_r);

    let mut dists: Vec<f32> = anchors.iter().map(|a| a.dist).collect();
    dists.sort_by(f32::total_cmp);
    let median = if dists.is_empty() {
        0.0
    } else {
        dists[dists.len() / 2]
    };
    let p95 = if dists.is_empty() {
        0.0
    } else {
        dists[((dists.len() as f32 * 0.95) as usize).min(dists.len() - 1)]
    };
    let (max_shift_px, worst_x, worst_y) = anchors
        .iter()
        .max_by(|a, b| a.dist.total_cmp(&b.dist))
        .map_or((0.0, 0, 0), |a| (a.dist, a.x, a.y));

    let worst_idx = (worst_y as usize) * w + (worst_x as usize);
    let worst_depth = depth.get(worst_idx).copied().unwrap_or(0.0);
    let max_shift_cm = if worst_depth > 0.0 {
        max_shift_px * session.camera.pixel_size(worst_depth, ph) * 100.0
    } else {
        0.0
    };
    let worst_pct = [
        100.0 * (worst_x as f32) / (pw.max(1) as f32),
        100.0 * (worst_y as f32) / (ph.max(1) as f32),
    ];
    let worst_obj_id = ids.get(worst_idx).map_or(0, |p| p[0]);
    let worst_object = session
        .object_by_id(worst_obj_id)
        .map(|o| o.name.clone())
        .unwrap_or_else(|| "background".into());

    // Refuse if shift exceeds max_shift_px (using p95 to resist single outlier pixels, or max if few anchors).
    let check_shift = if anchors.len() >= 10 { p95 } else { max_shift_px };
    if check_shift > opts.max_shift_px {
        return Err(refused(
            "shot_paint.edge_shift",
            format!(
                "painting edges shifted by {:.1} px (p95 {:.1} px, {:.1} cm) at [{worst_x}, {worst_y}] ({:.1}%, {:.1}%) on \"{worst_object}\", exceeding limit {:.1} px",
                max_shift_px, p95, max_shift_cm, worst_pct[0], worst_pct[1], opts.max_shift_px
            ),
            "re-paint using outline.png and depth.png as guides, or raise --max-shift if intentional",
        ));
    }

    // 3. Heal small shifts (or clean outside-mask spill) if requested and beneficial.
    let needs_heal = (p95 > 0.75 && p95 <= opts.heal_max_px) || outside_pixels > 0;
    let mut healed = false;
    let mut healed_path = None;
    let mut after_median = median;
    let mut after_max = max_shift_px;

    if needs_heal
        && let Some(dst) = out_healed
    {
        let warped = if p95 > 0.75 && !anchors.is_empty() {
            heal_warp(&ref_rgba, &paint_rgba, &mask, w, h, &anchors)
        } else {
            // Only restore untouched pixels outside mask cleanly.
            let mut cleaned = ref_rgba.clone();
            for i in 0..w * h {
                if mask[i] >= 0.5 {
                    cleaned[4 * i..4 * i + 4].copy_from_slice(&paint_rgba[4 * i..4 * i + 4]);
                }
            }
            cleaned
        };
        write_rgba8_png(dst, pw, ph, &warped)?;
        let warped_grad = gradient_mag(&warped, w, h);
        let after_anchors = measure_edge_shifts(&ref_grad, &warped_grad, &outline, &mask, w, h, search_r);
        let mut ad: Vec<f32> = after_anchors.iter().map(|a| a.dist).collect();
        ad.sort_by(f32::total_cmp);
        after_median = if ad.is_empty() { 0.0 } else { ad[ad.len() / 2] };
        after_max = ad.last().copied().unwrap_or(0.0);
        healed = true;
        healed_path = Some(dst.to_string_lossy().replace('\\', "/"));
    }

    Ok(LookReport {
        width: pw,
        height: ph,
        edge_samples: anchors.len(),
        outside_mask_pixels: outside_pixels,
        outside_mask_max_delta: outside_max,
        outside_mask_bbox: outside_bbox,
        median_shift_px: median,
        p95_shift_px: p95,
        max_shift_px,
        max_shift_cm,
        worst_place_px: [worst_x, worst_y],
        worst_place_pct: worst_pct,
        worst_object,
        healed,
        healed_path,
        after_median_shift_px: after_median,
        after_max_shift_px: after_max,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::{SessionFiles, SessionObject, write_f32_buffer, write_ids_buffer};
    use crate::tile::write_gray8_png;
    use crate::tone::StrippedPost;
    use rendom_core::Camera;
    use rendom_shading::{Look as ShadingLook, ParamSet};

    fn make_synthetic_session(dir: &Path, w: u32, h: u32) -> PaintSession {
        let n = (w * h) as usize;
        let mut rgba = vec![40u8; n * 4];
        let mut outline = vec![0u8; n];
        let mut mask = vec![255u8; n];
        let mut depth = vec![5.0f32; n];
        let mut ids = vec![[1u32, 1]; n];
        // Bright square in the middle [24..72, 24..72]
        for y in 24..72 {
            for x in 24..72 {
                let i = (y * w + x) as usize;
                rgba[4 * i..4 * i + 4].copy_from_slice(&[220, 200, 180, 255]);
                depth[i] = 3.0;
                ids[i] = [2, 1];
                if x == 24 || x == 71 || y == 24 || y == 71 {
                    outline[i] = 255;
                }
            }
        }
        // Leave left border outside mask to test outside-mask detection.
        for y in 0..h {
            for x in 0..8 {
                mask[(y * w + x) as usize] = 0;
            }
        }
        let files = SessionFiles::default();
        write_rgba8_png(&dir.join(&files.frame), w, h, &rgba).unwrap();
        write_rgba8_png(&dir.join(&files.clean), w, h, &rgba).unwrap();
        write_gray8_png(&dir.join(&files.outline), w, h, &outline).unwrap();
        write_gray8_png(&dir.join(&files.mask), w, h, &mask).unwrap();
        write_f32_buffer(&dir.join(&files.depth_exr), w, h, 1, &depth, true).unwrap();
        write_ids_buffer(&dir.join(&files.ids_bin), &ids).unwrap();
        let post = ShadingLook::defaults().post.into();
        PaintSession {
            schema: crate::SESSION_SCHEMA.into(),
            scene: "scene.json".into(),
            time: "time.json".into(),
            scene_rev: 0,
            shot: "main".into(),
            frame: 0,
            tick: 0,
            quality: "fast".into(),
            frame_size: [w, h],
            camera: Camera {
                pos: [0.0, -5.0, 1.0],
                target: [0.0, 0.0, 1.0],
                vfov: 40.0,
                focus: 5.0,
                aperture: 0.0,
                shift: [0.0, 0.0],
            },
            box_rect: None,
            things: Vec::new(),
            film_post: post,
            clean_post: post,
            stripped_for_clean: StrippedPost {
                grain: 0.014,
                bloom: 0.045,
                max_aperture: 0.0,
                max_shutter: 0.0,
                had_fog: false,
            },
            depth_range_m: [3.0, 5.0],
            objects: vec![SessionObject {
                id: 2,
                name: "box_thing".into(),
                build_kind: "mesh".into(),
                mesh_file: None,
                mesh_digest: None,
                world_pos: [0.0; 3],
                world_turn: [0.0, 0.0, 0.0, 1.0],
                world_size: [1.0; 3],
                pixel_count: 48 * 48,
                bbox_px: Some([24, 24, 48, 48]),
                piece_ids: vec![1],
            }],
            files,
        }
    }

    #[test]
    fn detects_and_heals_small_shift_and_refuses_large_shift() {
        let dir = tempfile::tempdir().unwrap();
        let (w, h) = (96, 96);
        let session = make_synthetic_session(dir.path(), w, h);
        let (_, _, base, _) = read_rgba8_png(&dir.path().join("clean.png")).unwrap();

        // Shift square right by 3 px -> should heal!
        let mut shifted3 = vec![40u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 3..w {
                let src = ((y * w + (x - 3)) * 4) as usize;
                let dst = ((y * w + x) * 4) as usize;
                shifted3[dst..dst + 4].copy_from_slice(&base[src..src + 4]);
            }
        }
        let p3 = dir.path().join("shift3.png");
        write_rgba8_png(&p3, w, h, &shifted3).unwrap();
        let healed = dir.path().join("healed.png");
        let rep = inspect_and_heal(&session, dir.path(), &p3, Some(&healed), &LookOptions::default()).unwrap();
        assert!(rep.p95_shift_px >= 2.0 && rep.p95_shift_px <= 4.5, "got p95={}", rep.p95_shift_px);
        assert!(rep.healed);
        assert!(rep.after_median_shift_px < rep.median_shift_px, "healing should reduce shift");

        // Shift square right by 10 px with max_shift_px=6 -> must refuse naming box_thing!
        let mut shifted10 = vec![40u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 10..w {
                let src = ((y * w + (x - 10)) * 4) as usize;
                let dst = ((y * w + x) * 4) as usize;
                shifted10[dst..dst + 4].copy_from_slice(&base[src..src + 4]);
            }
        }
        let p10 = dir.path().join("shift10.png");
        write_rgba8_png(&p10, w, h, &shifted10).unwrap();
        let err = inspect_and_heal(
            &session,
            dir.path(),
            &p10,
            None,
            &LookOptions {
                max_shift_px: 6.0,
                ..Default::default()
            },
        )
        .unwrap_err();
        assert_eq!(err.code, "shot_paint.edge_shift");
        assert!(err.message.contains("box_thing"), "err: {}", err.message);
    }
}
