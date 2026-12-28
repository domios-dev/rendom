//! RGBA cutout stamps, built-in organic stamp packs, stamp-sheet cutting with clean de-fringed edges,
//! and single / along-path / Poisson-scattered placement with anti-repeat selection.

use crate::canvas::PaintCanvas;
use crate::colour::{jitter_colour, linear3_to_srgb, srgb3_to_linear};
use crate::rng::{Rng, fbm_2d, worley_2d};
use crate::tile::{read_rgba_png, write_rgba_png};
use rendom_core::{Error, Failure};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};

/// One alpha-cutout stamp with optional physical height and roughness.
#[derive(Debug, Clone)]
pub struct Stamp {
    pub name: String,
    pub width: u32,
    pub height: u32,
    /// Straight linear RGB per pixel.
    pub colour: Vec<[f32; 3]>,
    /// Cutout alpha in `[0, 1]`.
    pub alpha: Vec<f32>,
    /// Optional physical height in metres (`0.0` = neutral, `> 0` raised, `< 0` recessed).
    pub relief: Vec<f32>,
    /// Typical dried roughness of this stamp.
    pub roughness: f32,
    /// Whether tinting multiplies the stamp's own colour (`true`) or replaces hue while keeping internal shading (`true`).
    pub tintable: bool,
}

/// A named collection of stamp variants (e.g. 6 distinct moss tufts or mud splatters).
#[derive(Debug, Clone)]
pub struct StampPack {
    pub name: String,
    pub stamps: Vec<Stamp>,
}

/// Built-in procedural stamp pack names.
pub const BUILTIN_PACKS: &[&str] = &[
    "moss", "crack", "rust", "scratch", "leaf", "mud", "drop", "stain",
];

/// How stamps are placed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum StampMode {
    Single,
    Along,
    Scatter,
}

/// Options controlling stamp placement and organic variation.
#[derive(Debug, Clone)]
pub struct StampPlacement {
    /// Optional tint override (linear RGB). When `Some`, modulates stamp colour while preserving internal detail.
    pub tint: Option<[f32; 3]>,
    /// Base stamp diameter in pixels.
    pub size_px: f32,
    /// Opacity / amount multiplier `[0, 1]`.
    pub amount: f32,
    /// Organic variation `[0, 1]` (scale, rotation, tint, mirror).
    pub wild: f32,
    /// Base rotation angle in radians.
    pub angle_rad: f32,
    /// Random mirror horizontally/vertically.
    pub allow_mirror: bool,
    /// Minimum spacing multiplier (relative to `size_px`) for scatter/along.
    pub spacing: f32,
    /// Deterministic seed.
    pub seed: u64,
}

impl Default for StampPlacement {
    fn default() -> Self {
        Self {
            tint: None,
            size_px: 64.0,
            amount: 0.85,
            wild: 0.5,
            angle_rad: 0.0,
            allow_mirror: true,
            spacing: 0.72,
            seed: 1,
        }
    }
}

/// Loads a stamp or stamp pack by built-in name, PNG file path, or directory of PNGs.
pub fn load_stamp_pack(spec: &str, seed: u64) -> Result<StampPack, Error> {
    let key = spec.trim().to_ascii_lowercase().replace('_', "-");
    if BUILTIN_PACKS.contains(&key.as_str()) {
        return Ok(generate_builtin_pack(&key, seed));
    }
    let path = Path::new(spec);
    if path.is_file() {
        let stamp = load_stamp_png(path)?;
        return Ok(StampPack {
            name: stamp.name.clone(),
            stamps: vec![stamp],
        });
    }
    if path.is_dir() {
        let mut pngs: Vec<PathBuf> = std::fs::read_dir(path)
            .map_err(|e| {
                Error::new(
                    Failure::Usage,
                    "brush.stamp_dir",
                    format!("could not read stamp folder {}: {e}", path.display()),
                    "pass a built-in pack name, a PNG file, or a folder of PNG stamps",
                )
            })?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| {
                p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("png"))
            })
            .collect();
        pngs.sort();
        if pngs.is_empty() {
            return Err(Error::new(
                Failure::Usage,
                "brush.stamp_empty",
                format!("no PNG stamps found in {}", path.display()),
                "run rendom paint cut-sheet first or supply a folder with PNG cutouts",
            ));
        }
        let mut stamps = Vec::with_capacity(pngs.len());
        for p in pngs {
            stamps.push(load_stamp_png(&p)?);
        }
        return Ok(StampPack {
            name: path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
            stamps,
        });
    }
    Err(Error::new(
        Failure::NotFound,
        "brush.unknown_stamp",
        format!("unknown stamp or pack '{spec}'"),
        "use a built-in pack (moss, crack, rust, scratch, leaf, mud, drop, stain) or a PNG/folder path",
    ))
}

/// Loads a single RGBA PNG file as a cutout stamp.
pub fn load_stamp_png(path: &Path) -> Result<Stamp, Error> {
    let (w, h, rgba) = read_rgba_png(path)?;
    let len = (w as usize) * (h as usize);
    let mut colour = Vec::with_capacity(len);
    let mut alpha = Vec::with_capacity(len);
    let mut relief = Vec::with_capacity(len);
    for px in rgba.chunks_exact(4) {
        let a = f32::from(px[3]) / 255.0;
        colour.push(srgb3_to_linear([px[0], px[1], px[2]]));
        alpha.push(a);
        relief.push(a * 0.000_25);
    }
    let name = path
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    Ok(Stamp {
        name,
        width: w,
        height: h,
        colour,
        alpha,
        relief,
        roughness: 0.78,
        tintable: true,
    })
}

/// Places a single stamp centred at `(cx, cy)` with rotation, scale, mirror, and tint.
pub fn stamp_once(
    canvas: &mut PaintCanvas,
    layer_name: &str,
    stamp: &Stamp,
    cx: f32,
    cy: f32,
    size_px: f32,
    angle_rad: f32,
    mirror_x: bool,
    mirror_y: bool,
    tint: Option<[f32; 3]>,
    amount: f32,
) {
    if size_px <= 1.0 || amount <= 1e-4 {
        return;
    }
    let layer_idx = canvas.ensure_layer(layer_name);
    let max_dim = stamp.width.max(stamp.height).max(1) as f32;
    let scale = size_px / max_dim;
    let half_w = stamp.width as f32 * scale * 0.5;
    let half_h = stamp.height as f32 * scale * 0.5;
    let bound = (half_w * half_w + half_h * half_h).sqrt().ceil() as i32 + 1;

    let x0 = (cx.floor() as i32 - bound).max(0);
    let x1 = (cx.ceil() as i32 + bound).min(canvas.width as i32 - 1);
    let y0 = (cy.floor() as i32 - bound).max(0);
    let y1 = (cy.ceil() as i32 + bound).min(canvas.height as i32 - 1);

    let (sin_a, cos_a) = (-angle_rad).sin_cos();
    let inv_scale = 1.0 / scale.max(1e-5);
    let sw = stamp.width as f32;
    let sh = stamp.height as f32;

    for py in y0..=y1 {
        let dy = py as f32 - cy;
        for px in x0..=x1 {
            let dx = px as f32 - cx;
            // Inverse rotate into stamp local space.
            let lx = (dx * cos_a - dy * sin_a) * inv_scale;
            let ly = (dx * sin_a + dy * cos_a) * inv_scale;
            let mut u = lx + sw * 0.5;
            let mut v = ly + sh * 0.5;
            if mirror_x {
                u = sw - u;
            }
            if mirror_y {
                v = sh - v;
            }
            if u < 0.0 || v < 0.0 || u >= sw - 1.0 || v >= sh - 1.0 {
                continue;
            }
            let (col, a, h_m) = sample_stamp_bilinear(stamp, u, v);
            let out_a = (a * amount).clamp(0.0, 1.0);
            if out_a <= 1e-4 {
                continue;
            }
            let final_rgb = if let Some(t) = tint {
                // Preserve stamp's internal luminance & warm/cool modulation while adopting requested tint!
                let lum = (col[0] * 0.2126 + col[1] * 0.7152 + col[2] * 0.0722).clamp(0.05, 1.0);
                let gain = (0.48 + 0.85 * lum).clamp(0.25, 1.45);
                [
                    (t[0] * gain * (0.72 + 0.28 * col[0] / lum.max(0.08))).clamp(0.0, 1.0),
                    (t[1] * gain * (0.72 + 0.28 * col[1] / lum.max(0.08))).clamp(0.0, 1.0),
                    (t[2] * gain * (0.72 + 0.28 * col[2] / lum.max(0.08))).clamp(0.0, 1.0),
                ]
            } else {
                col
            };
            canvas.layers[layer_idx].deposit(
                px as u32,
                py as u32,
                final_rgb,
                out_a,
                out_a,
                stamp.roughness,
                h_m * amount,
            );
        }
    }
}

/// Stamps a pack along a polyline with tangent alignment, jitter, and anti-repeat variant selection.
pub fn stamp_along_path(
    canvas: &mut PaintCanvas,
    layer_name: &str,
    pack: &StampPack,
    pts: &[[f32; 2]],
    opts: &StampPlacement,
) -> usize {
    if pack.stamps.is_empty() || pts.is_empty() {
        return 0;
    }
    let mut rng = Rng::new(opts.seed);
    let step_px = (opts.size_px * opts.spacing.clamp(0.2, 3.0)).max(2.0);
    let mut placed = 0usize;
    let mut last_variant: Option<usize> = None;
    let mut carry = 0.0f32;

    for seg in 0..pts.len().saturating_sub(1) {
        let a = pts[seg];
        let b = pts[seg + 1];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len = (dx * dx + dy * dy).sqrt();
        if len < 1e-4 {
            continue;
        }
        let dir_angle = dy.atan2(dx);
        let mut d = carry;
        while d <= len {
            let t = d / len;
            let px = a[0] + dx * t + rng.signed() * opts.size_px * 0.14 * opts.wild;
            let py = a[1] + dy * t + rng.signed() * opts.size_px * 0.14 * opts.wild;
            let vi = pick_non_repeating(pack.stamps.len(), last_variant, &mut rng);
            last_variant = Some(vi);
            let sc = opts.size_px * (1.0 + rng.signed() * 0.32 * opts.wild).clamp(0.35, 1.8);
            let ang = dir_angle + opts.angle_rad + rng.signed() * (0.45 * opts.wild + 0.12);
            let mx = opts.allow_mirror && rng.chance(0.5);
            let my = opts.allow_mirror && rng.chance(0.35 * opts.wild);
            let tint = opts.tint.map(|c| {
                jitter_colour(
                    c,
                    rng.signed() * 0.18 * opts.wild,
                    rng.signed() * 0.12 * opts.wild,
                    rng.signed() * 0.08 * opts.wild,
                )
            });
            let amt = (opts.amount * (1.0 - rng.next_f32() * 0.25 * opts.wild)).clamp(0.05, 1.0);
            stamp_once(
                canvas,
                layer_name,
                &pack.stamps[vi],
                px,
                py,
                sc,
                ang,
                mx,
                my,
                tint,
                amt,
            );
            placed += 1;
            d += step_px * rng.range(0.82, 1.24);
        }
        carry = d - len;
    }
    placed
}

/// Scatters stamps across a rectangular area (and optional `[0, 1]` mask) using Poisson-disc
/// minimum-distance spacing and strict neighbour anti-repeat so no two identical stamps sit side by side.
pub fn stamp_scatter(
    canvas: &mut PaintCanvas,
    layer_name: &str,
    pack: &StampPack,
    region: [u32; 4],
    mask: Option<&[f32]>,
    count_hint: usize,
    opts: &StampPlacement,
) -> usize {
    if pack.stamps.is_empty() || region[2] == 0 || region[3] == 0 {
        return 0;
    }
    let mut rng = Rng::new(opts.seed);
    let min_dist = (opts.size_px * opts.spacing.clamp(0.25, 2.5)).max(4.0);
    let min_dist2 = min_dist * min_dist;
    let neighbour_dist2 = (min_dist * 2.15).powi(2);

    let area = (region[2] as f32) * (region[3] as f32);
    let target = if count_hint > 0 {
        count_hint
    } else {
        ((area / (min_dist * min_dist * 1.35)) * opts.amount.clamp(0.15, 1.0))
            .round()
            .clamp(1.0, 2500.0) as usize
    };

    let mut chosen: Vec<(f32, f32, usize)> = Vec::with_capacity(target);
    let max_tries = (target * 24).clamp(64, 40_000);

    for _ in 0..max_tries {
        if chosen.len() >= target {
            break;
        }
        let x = region[0] as f32 + rng.next_f32() * region[2] as f32;
        let y = region[1] as f32 + rng.next_f32() * region[3] as f32;
        let xi = (x.floor() as u32).min(canvas.width.saturating_sub(1));
        let yi = (y.floor() as u32).min(canvas.height.saturating_sub(1));

        let mask_val = mask.map_or(1.0, |m| m[(yi * canvas.width + xi) as usize]);
        if mask_val < 0.05 || rng.next_f32() > mask_val {
            continue;
        }

        // Enforce Poisson-disc spacing and track nearby variants for anti-repeat.
        let mut too_close = false;
        let mut banned_mask = 0u64;
        for &(ox, oy, ovi) in &chosen {
            let d2 = (x - ox) * (x - ox) + (y - oy) * (y - oy);
            if d2 < min_dist2 {
                too_close = true;
                break;
            }
            if d2 < neighbour_dist2 && ovi < 64 {
                banned_mask |= 1u64 << ovi;
            }
        }
        if too_close {
            continue;
        }

        // Choose a stamp variant not used by any close neighbour!
        let n_vars = pack.stamps.len();
        let mut candidates: Vec<usize> = (0..n_vars)
            .filter(|&v| v >= 64 || (banned_mask & (1u64 << v)) == 0)
            .collect();
        if candidates.is_empty() {
            candidates = (0..n_vars).collect();
        }
        let vi = candidates[rng.index(candidates.len())];
        chosen.push((x, y, vi));

        let sc = opts.size_px * (1.0 + rng.signed() * (0.38 * opts.wild + 0.10)).clamp(0.35, 1.85);
        let ang = opts.angle_rad + rng.signed() * std::f32::consts::PI * (0.35 + 0.65 * opts.wild);
        let mx = opts.allow_mirror && rng.chance(0.5);
        let my = opts.allow_mirror && rng.chance(0.4 * opts.wild);
        let tint = opts.tint.map(|c| {
            jitter_colour(
                c,
                rng.signed() * (0.20 * opts.wild + 0.05),
                rng.signed() * (0.14 * opts.wild + 0.03),
                rng.signed() * (0.10 * opts.wild + 0.02),
            )
        });
        let amt = (opts.amount * mask_val * rng.range(0.75, 1.05)).clamp(0.05, 1.0);
        stamp_once(
            canvas,
            layer_name,
            &pack.stamps[vi],
            x,
            y,
            sc,
            ang,
            mx,
            my,
            tint,
            amt,
        );
    }

    chosen.len()
}

fn pick_non_repeating(len: usize, last: Option<usize>, rng: &mut Rng) -> usize {
    if len <= 1 {
        return 0;
    }
    let idx = rng.index(len);
    if Some(idx) == last {
        (idx + 1 + rng.index(len - 1)) % len
    } else {
        idx
    }
}

#[inline]
fn sample_stamp_bilinear(stamp: &Stamp, u: f32, v: f32) -> ([f32; 3], f32, f32) {
    let x0 = u.floor() as usize;
    let y0 = v.floor() as usize;
    let x1 = (x0 + 1).min(stamp.width as usize - 1);
    let y1 = (y0 + 1).min(stamp.height as usize - 1);
    let fx = u - x0 as f32;
    let fy = v - y0 as f32;
    let w = stamp.width as usize;

    let i00 = y0 * w + x0;
    let i10 = y0 * w + x1;
    let i01 = y1 * w + x0;
    let i11 = y1 * w + x1;

    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;

    let a = stamp.alpha[i00] * w00
        + stamp.alpha[i10] * w10
        + stamp.alpha[i01] * w01
        + stamp.alpha[i11] * w11;
    let h = stamp.relief[i00] * w00
        + stamp.relief[i10] * w10
        + stamp.relief[i01] * w01
        + stamp.relief[i11] * w11;

    // Weight colour interpolation by alpha so zero-alpha border texels never bleed dark/white fringes!
    let wa00 = w00 * stamp.alpha[i00];
    let wa10 = w10 * stamp.alpha[i10];
    let wa01 = w01 * stamp.alpha[i01];
    let wa11 = w11 * stamp.alpha[i11];
    let wa_sum = wa00 + wa10 + wa01 + wa11;
    let col = if wa_sum > 1e-6 {
        let inv = 1.0 / wa_sum;
        [
            (stamp.colour[i00][0] * wa00
                + stamp.colour[i10][0] * wa10
                + stamp.colour[i01][0] * wa01
                + stamp.colour[i11][0] * wa11)
                * inv,
            (stamp.colour[i00][1] * wa00
                + stamp.colour[i10][1] * wa10
                + stamp.colour[i01][1] * wa01
                + stamp.colour[i11][1] * wa11)
                * inv,
            (stamp.colour[i00][2] * wa00
                + stamp.colour[i10][2] * wa10
                + stamp.colour[i01][2] * wa01
                + stamp.colour[i11][2] * wa11)
                * inv,
        ]
    } else {
        [0.0; 3]
    };
    (col, a, h)
}

/// Summary returned by [`cut_sheet`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CutSheetReport {
    pub schema: String,
    pub source: String,
    pub background: String,
    pub count: usize,
    pub stamps: Vec<CutStampEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CutStampEntry {
    pub file: String,
    pub size: [u32; 2],
    pub source_box: [u32; 4],
}

/// Slices a multi-stamp sheet PNG (e.g. generated by a picture model or hand-drawn on white/black/alpha)
/// into individual clean, de-fringed RGBA stamp cutouts plus `pack.json`.
pub fn cut_sheet(
    sheet_path: &Path,
    out_dir: &Path,
    prefix: &str,
    bg_mode: &str,
    min_pixels: usize,
    merge_gap: u32,
) -> Result<CutSheetReport, Error> {
    let (w, h, rgba) = read_rgba_png(sheet_path)?;
    std::fs::create_dir_all(out_dir).map_err(|e| {
        Error::new(
            Failure::Engine,
            "brush.cut_dir",
            format!("could not create output directory {}: {e}", out_dir.display()),
            "check write permissions",
        )
    })?;

    let len = (w as usize) * (h as usize);
    // Detect background mode if "auto": if image has transparent pixels -> alpha; else sample corners.
    let has_transparent = rgba.chunks_exact(4).any(|p| p[3] < 245);
    let mode = match bg_mode.trim().to_ascii_lowercase().as_str() {
        "alpha" | "transparent" => "alpha",
        "white" | "light" => "white",
        "black" | "dark" => "black",
        _ => {
            if has_transparent {
                "alpha"
            } else {
                // Sample border average luminance.
                let corners = [
                    0usize,
                    (w as usize - 1) * 4,
                    ((h as usize - 1) * w as usize) * 4,
                    (len - 1) * 4,
                ];
                let avg: f32 = corners
                    .iter()
                    .map(|&i| (f32::from(rgba[i]) + f32::from(rgba[i + 1]) + f32::from(rgba[i + 2])) / 3.0)
                    .sum::<f32>()
                    / 4.0;
                if avg > 128.0 { "white" } else { "black" }
            }
        }
    };

    // Estimate background colour from corners for colour decontamination (removes edge fringes!).
    let bg_rgb: [f32; 3] = match mode {
        "white" => [1.0, 1.0, 1.0],
        "black" => [0.0, 0.0, 0.0],
        _ => [0.0, 0.0, 0.0],
    };

    // Extract clean de-fringed straight-alpha pixels.
    let mut clean_rgba = vec![0u8; len * 4];
    let mut fg_mask = vec![false; len];
    for i in 0..len {
        let r = f32::from(rgba[i * 4]) / 255.0;
        let g = f32::from(rgba[i * 4 + 1]) / 255.0;
        let b = f32::from(rgba[i * 4 + 2]) / 255.0;
        let a_in = f32::from(rgba[i * 4 + 3]) / 255.0;

        let (cr, cg, cb, alpha) = match mode {
            "alpha" => (r, g, b, a_in),
            "white" => {
                // Distance from white; soft matte ramp removes paper halo cleanly.
                let dist = ((1.0 - r).max(1.0 - g).max(1.0 - b)).clamp(0.0, 1.0);
                let a = ((dist - 0.04) / 0.14).clamp(0.0, 1.0);
                if a > 0.02 {
                    // Decontaminate white fringe: C_fg = (C - (1 - a) * bg) / a
                    let inv = 1.0 / a.max(0.15);
                    (
                        ((r - (1.0 - a) * bg_rgb[0]) * inv).clamp(0.0, 1.0),
                        ((g - (1.0 - a) * bg_rgb[1]) * inv).clamp(0.0, 1.0),
                        ((b - (1.0 - a) * bg_rgb[2]) * inv).clamp(0.0, 1.0),
                        a,
                    )
                } else {
                    (0.0, 0.0, 0.0, 0.0)
                }
            }
            "black" => {
                let dist = r.max(g).max(b).clamp(0.0, 1.0);
                let a = ((dist - 0.04) / 0.14).clamp(0.0, 1.0);
                if a > 0.02 {
                    let inv = 1.0 / a.max(0.15);
                    (
                        (r * inv).clamp(0.0, 1.0),
                        (g * inv).clamp(0.0, 1.0),
                        (b * inv).clamp(0.0, 1.0),
                        a,
                    )
                } else {
                    (0.0, 0.0, 0.0, 0.0)
                }
            }
            _ => unreachable!(),
        };

        let a_u8 = (alpha * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        if a_u8 >= 10 {
            fg_mask[i] = true;
            clean_rgba[i * 4] = (cr * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            clean_rgba[i * 4 + 1] = (cg * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            clean_rgba[i * 4 + 2] = (cb * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            clean_rgba[i * 4 + 3] = a_u8;
        }
    }

    // Dilate mask by `merge_gap` pixels for component grouping so satellite drops stay with their splash.
    let mut group_mask = fg_mask.clone();
    if merge_gap > 0 {
        let r = merge_gap.min(24) as i32;
        let wi = w as i32;
        let hi = h as i32;
        for y in 0..hi {
            for x in 0..wi {
                if !fg_mask[(y * wi + x) as usize] {
                    continue;
                }
                let x0 = (x - r).max(0);
                let x1 = (x + r).min(wi - 1);
                let y0 = (y - r).max(0);
                let y1 = (y + r).min(hi - 1);
                for yy in y0..=y1 {
                    for xx in x0..=x1 {
                        if (xx - x) * (xx - x) + (yy - y) * (yy - y) <= r * r {
                            group_mask[(yy * wi + xx) as usize] = true;
                        }
                    }
                }
            }
        }
    }

    // 8-connected component labelling.
    let mut visited = vec![false; len];
    let mut boxes: Vec<(u32, u32, u32, u32, usize)> = Vec::new();
    let wi = w as i32;
    let hi = h as i32;
    let mut queue = VecDeque::new();

    for sy in 0..hi {
        for sx in 0..wi {
            let si = (sy * wi + sx) as usize;
            if !group_mask[si] || visited[si] {
                continue;
            }
            visited[si] = true;
            queue.push_back((sx, sy));
            let mut min_x = u32::MAX;
            let mut min_y = u32::MAX;
            let mut max_x = 0u32;
            let mut max_y = 0u32;
            let mut fg_count = 0usize;

            while let Some((cx, cy)) = queue.pop_front() {
                let ci = (cy * wi + cx) as usize;
                if fg_mask[ci] {
                    fg_count += 1;
                    min_x = min_x.min(cx as u32);
                    min_y = min_y.min(cy as u32);
                    max_x = max_x.max(cx as u32);
                    max_y = max_y.max(cy as u32);
                }
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = cx + dx;
                        let ny = cy + dy;
                        if nx >= 0 && nx < wi && ny >= 0 && ny < hi {
                            let ni = (ny * wi + nx) as usize;
                            if group_mask[ni] && !visited[ni] {
                                visited[ni] = true;
                                queue.push_back((nx, ny));
                            }
                        }
                    }
                }
            }
            if fg_count >= min_pixels && min_x <= max_x && min_y <= max_y {
                boxes.push((min_x, min_y, max_x, max_y, fg_count));
            }
        }
    }

    // Sort reading order (top-to-bottom bands, left-to-right).
    boxes.sort_by_key(|b| (b.1 / 64, b.0));

    let pad = 2u32;
    let mut entries = Vec::with_capacity(boxes.len());
    for (idx, &(x0, y0, x1, y1, _)) in boxes.iter().enumerate() {
        let cw = (x1 - x0 + 1) + pad * 2;
        let ch = (y1 - y0 + 1) + pad * 2;
        let mut crop = vec![0u8; (cw as usize) * (ch as usize) * 4];
        for y in y0..=y1 {
            for x in x0..=x1 {
                let si = ((y * w + x) as usize) * 4;
                let di = (((y - y0 + pad) * cw + (x - x0 + pad)) as usize) * 4;
                crop[di..di + 4].copy_from_slice(&clean_rgba[si..si + 4]);
            }
        }
        let fname = format!("{prefix}_{:03}.png", idx + 1);
        write_rgba_png(&out_dir.join(&fname), cw, ch, &crop)?;
        entries.push(CutStampEntry {
            file: fname,
            size: [cw, ch],
            source_box: [x0, y0, x1 - x0 + 1, y1 - y0 + 1],
        });
    }

    let report = CutSheetReport {
        schema: "rendom.paint.stamps/1".into(),
        source: sheet_path.display().to_string(),
        background: mode.into(),
        count: entries.len(),
        stamps: entries,
    };
    let json = serde_json::to_vec_pretty(&report).map_err(|e| {
        Error::new(
            Failure::Engine,
            "brush.cut_json",
            format!("failed to serialize pack.json: {e}"),
            "check output path",
        )
    })?;
    crate::save_bytes(&out_dir.join("pack.json"), &json)?;
    Ok(report)
}

/// Generates one of the 8 built-in organic stamp packs (6 distinct high-detail variants each).
pub fn generate_builtin_pack(name: &str, seed: u64) -> StampPack {
    let variants = 6usize;
    let mut stamps = Vec::with_capacity(variants);
    for v in 0..variants {
        let vseed = seed ^ (v as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let stamp = match name {
            "moss" => gen_moss_stamp(v, vseed),
            "crack" => gen_crack_stamp(v, vseed),
            "rust" => gen_rust_stamp(v, vseed),
            "scratch" => gen_scratch_stamp(v, vseed),
            "leaf" => gen_leaf_stamp(v, vseed),
            "mud" => gen_mud_stamp(v, vseed),
            "drop" => gen_drop_stamp(v, vseed),
            "stain" => gen_stain_stamp(v, vseed),
            _ => gen_moss_stamp(v, vseed),
        };
        stamps.push(stamp);
    }
    StampPack {
        name: name.to_owned(),
        stamps,
    }
}

/// Writes a built-in stamp pack into a folder of PNGs (useful for inspection or `cut-sheet` tests).
pub fn save_pack_pngs(pack: &StampPack, dir: &Path) -> Result<Vec<PathBuf>, Error> {
    std::fs::create_dir_all(dir).map_err(|e| {
        Error::new(
            Failure::Engine,
            "brush.pack_dir",
            format!("could not create {}: {e}", dir.display()),
            "check directory permissions",
        )
    })?;
    let mut paths = Vec::new();
    for stamp in &pack.stamps {
        let mut rgba = vec![0u8; (stamp.width as usize) * (stamp.height as usize) * 4];
        for i in 0..stamp.alpha.len() {
            let srgb = linear3_to_srgb(stamp.colour[i]);
            rgba[i * 4] = srgb[0];
            rgba[i * 4 + 1] = srgb[1];
            rgba[i * 4 + 2] = srgb[2];
            rgba[i * 4 + 3] = (stamp.alpha[i] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        }
        let path = dir.join(format!("{}.png", stamp.name));
        write_rgba_png(&path, stamp.width, stamp.height, &rgba)?;
        paths.push(path);
    }
    Ok(paths)
}

// ---------------------------------------------------------------------------
// High-detail procedural organic stamp generators (128x128 straight-alpha)
// ---------------------------------------------------------------------------

fn gen_moss_stamp(idx: usize, seed: u64) -> Stamp {
    let sz = 128u32;
    let mut rng = Rng::new(seed);
    let len = (sz * sz) as usize;
    let mut colour = vec![[0.0; 3]; len];
    let mut alpha = vec![0.0; len];
    let mut relief = vec![0.0; len];

    // Several overlapping velvety lichen/moss cushions.
    let lobes = 5 + (idx % 4);
    let mut centres = Vec::with_capacity(lobes);
    for _ in 0..lobes {
        centres.push((
            0.5 + rng.signed() * 0.22,
            0.5 + rng.signed() * 0.22,
            rng.range(0.14, 0.28),
        ));
    }
    let dark_moss = srgb3_to_linear([38, 56, 22]);
    let mid_moss = srgb3_to_linear([78, 102, 42]);
    let tip_moss = srgb3_to_linear([138, 152, 72]);

    for y in 0..sz {
        let v = y as f32 / sz as f32;
        for x in 0..sz {
            let u = x as f32 / sz as f32;
            let mut field = 0.0f32;
            for &(cx, cy, r) in &centres {
                let d = ((u - cx).powi(2) + (v - cy).powi(2)).sqrt() / r;
                field = field.max((1.0 - d).clamp(0.0, 1.0));
            }
            let n_coarse = fbm_2d(u * 9.0, v * 9.0, 4, seed);
            let n_tuft = fbm_2d(u * 32.0, v * 32.0, 3, seed ^ 0x4242);
            let (w1, _) = worley_2d(u * 18.0, v * 18.0, seed ^ 0x9999);
            let frond = (1.0 - w1).clamp(0.0, 1.0);
            let shape = field + (n_coarse - 0.5) * 0.52 + (n_tuft - 0.5) * 0.28;
            let a = ((shape - 0.28) / 0.22).clamp(0.0, 1.0) * (0.45 + 0.55 * frond);
            if a <= 0.01 {
                continue;
            }
            // Bright yellow-green velvety tips on cushion crowns, dark olive in crevices.
            let tip = (frond * 0.65 + n_tuft * 0.35) * (0.4 + 0.6 * field);
            let col = if tip < 0.5 {
                let t = tip * 2.0;
                [
                    dark_moss[0] * (1.0 - t) + mid_moss[0] * t,
                    dark_moss[1] * (1.0 - t) + mid_moss[1] * t,
                    dark_moss[2] * (1.0 - t) + mid_moss[2] * t,
                ]
            } else {
                let t = (tip - 0.5) * 2.0;
                [
                    mid_moss[0] * (1.0 - t) + tip_moss[0] * t,
                    mid_moss[1] * (1.0 - t) + tip_moss[1] * t,
                    mid_moss[2] * (1.0 - t) + tip_moss[2] * t,
                ]
            };
            let i = (y * sz + x) as usize;
            colour[i] = col;
            alpha[i] = a;
            relief[i] = a * (0.000_6 + 0.001_4 * tip);
        }
    }
    Stamp {
        name: format!("moss_{:02}", idx + 1),
        width: sz,
        height: sz,
        colour,
        alpha,
        relief,
        roughness: 0.93,
        tintable: true,
    }
}

fn gen_crack_stamp(idx: usize, seed: u64) -> Stamp {
    let sz = 128u32;
    let mut rng = Rng::new(seed);
    let len = (sz * sz) as usize;
    let mut colour = vec![[0.0; 3]; len];
    let mut alpha = vec![0.0; len];
    let mut relief = vec![0.0; len];

    // Branching jagged hairline crack segments.
    let mut segments: Vec<(f32, f32, f32, f32, f32)> = Vec::new();
    let branches = 3 + (idx % 3);
    for b in 0..branches {
        let mut x = sz as f32 * (0.14 + 0.72 * rng.next_f32());
        let mut y = sz as f32 * (0.18 + 0.64 * rng.next_f32());
        if b == 0 {
            x = sz as f32 * 0.12;
            y = sz as f32 * rng.range(0.35, 0.65);
        }
        let mut ang = if b == 0 {
            rng.range(-0.35, 0.35)
        } else {
            rng.range(0.0, std::f32::consts::TAU)
        };
        let steps = if b == 0 { 16 } else { 8 };
        let mut width = if b == 0 { rng.range(1.9, 3.2) } else { rng.range(0.9, 1.8) };
        for s in 0..steps {
            let step_len = rng.range(5.0, 9.5);
            ang += rng.signed() * 0.48;
            let nx = (x + ang.cos() * step_len).clamp(6.0, sz as f32 - 6.0);
            let ny = (y + ang.sin() * step_len).clamp(6.0, sz as f32 - 6.0);
            let w_here = width * (1.0 - (s as f32 / steps as f32) * 0.65);
            segments.push((x, y, nx, ny, w_here));
            x = nx;
            y = ny;
            width *= 0.96;
        }
    }

    let dark_core = srgb3_to_linear([24, 21, 18]);
    let chip_edge = srgb3_to_linear([88, 82, 74]);

    for y in 0..sz {
        for x in 0..sz {
            let px = x as f32;
            let py = y as f32;
            let mut best = 0.0f32;
            for &(x0, y0, x1, y1, width) in &segments {
                let d = dist_to_segment(px, py, x0, y0, x1, y1);
                let jitter = (fbm_2d(px * 0.18, py * 0.18, 2, seed) - 0.5) * 1.35;
                let a = (1.0 - (d + jitter) / width.max(0.6)).clamp(0.0, 1.0);
                best = best.max(a);
            }
            if best <= 0.02 {
                continue;
            }
            let i = (y * sz + x) as usize;
            let core = best.powf(0.65);
            colour[i] = [
                chip_edge[0] * (1.0 - core) + dark_core[0] * core,
                chip_edge[1] * (1.0 - core) + dark_core[1] * core,
                chip_edge[2] * (1.0 - core) + dark_core[2] * core,
            ];
            alpha[i] = best;
            relief[i] = -best * 0.002_2; // recessed fissure!
        }
    }
    Stamp {
        name: format!("crack_{:02}", idx + 1),
        width: sz,
        height: sz,
        colour,
        alpha,
        relief,
        roughness: 0.92,
        tintable: true,
    }
}

fn gen_rust_stamp(idx: usize, seed: u64) -> Stamp {
    let sz = 128u32;
    let len = (sz * sz) as usize;
    let mut colour = vec![[0.0; 3]; len];
    let mut alpha = vec![0.0; len];
    let mut relief = vec![0.0; len];

    let deep_rust = srgb3_to_linear([86, 32, 16]);
    let mid_rust = srgb3_to_linear([152, 62, 24]);
    let bright_ochre = srgb3_to_linear([196, 112, 42]);

    for y in 0..sz {
        let v = y as f32 / sz as f32;
        for x in 0..sz {
            let u = x as f32 / sz as f32;
            let dx = (u - 0.5) * 2.0;
            let dy = (v - 0.5) * 2.0;
            let radial = (1.0 - (dx * dx + dy * dy).sqrt()).clamp(0.0, 1.0);
            let blotch = fbm_2d(u * 7.0 + idx as f32 * 3.1, v * 7.0, 4, seed);
            let pit = fbm_2d(u * 26.0, v * 26.0, 3, seed ^ 0x5555);
            let shape = radial * 0.88 + (blotch - 0.5) * 0.72 + (pit - 0.5) * 0.25;
            let a = ((shape - 0.26) / 0.24).clamp(0.0, 1.0);
            if a <= 0.01 {
                continue;
            }
            let t = (blotch * 0.55 + pit * 0.45).clamp(0.0, 1.0);
            let col = if t < 0.5 {
                let f = t * 2.0;
                [
                    deep_rust[0] * (1.0 - f) + mid_rust[0] * f,
                    deep_rust[1] * (1.0 - f) + mid_rust[1] * f,
                    deep_rust[2] * (1.0 - f) + mid_rust[2] * f,
                ]
            } else {
                let f = (t - 0.5) * 2.0;
                [
                    mid_rust[0] * (1.0 - f) + bright_ochre[0] * f,
                    mid_rust[1] * (1.0 - f) + bright_ochre[1] * f,
                    mid_rust[2] * (1.0 - f) + bright_ochre[2] * f,
                ]
            };
            let i = (y * sz + x) as usize;
            colour[i] = col;
            alpha[i] = a;
            relief[i] = a * (pit - 0.35) * 0.001_2; // crusty flake relief
        }
    }
    Stamp {
        name: format!("rust_{:02}", idx + 1),
        width: sz,
        height: sz,
        colour,
        alpha,
        relief,
        roughness: 0.91,
        tintable: true,
    }
}

fn gen_scratch_stamp(idx: usize, seed: u64) -> Stamp {
    let sz = 128u32;
    let mut rng = Rng::new(seed);
    let len = (sz * sz) as usize;
    let mut colour = vec![[0.0; 3]; len];
    let mut alpha = vec![0.0; len];
    let mut relief = vec![0.0; len];

    // 2 to 4 fine parallel/slightly curved gouges & scuffs.
    let lines = 2 + (idx % 3);
    let mut curves = Vec::new();
    for _ in 0..lines {
        let y0 = rng.range(0.28, 0.72) * sz as f32;
        let y1 = y0 + rng.signed() * 14.0;
        let x0 = rng.range(0.08, 0.22) * sz as f32;
        let x1 = rng.range(0.76, 0.92) * sz as f32;
        let bend = rng.signed() * 8.0;
        let width = rng.range(1.1, 2.6);
        curves.push((x0, y0, x1, y1, bend, width));
    }

    let raw_wood = srgb3_to_linear([192, 168, 134]);

    for y in 0..sz {
        for x in 0..sz {
            let px = x as f32;
            let py = y as f32;
            let mut groove = 0.0f32;
            let mut burr = 0.0f32;
            for &(x0, y0, x1, y1, bend, width) in &curves {
                let u = ((px - x0) / (x1 - x0).max(1.0)).clamp(0.0, 1.0);
                let taper = (u * std::f32::consts::PI).sin().powf(0.65);
                if px < x0 - 2.0 || px > x1 + 2.0 {
                    continue;
                }
                let cy = y0 + (y1 - y0) * u + bend * (u * std::f32::consts::PI).sin();
                let dist = (py - cy).abs();
                let w_here = (width * taper).max(0.35);
                if dist < w_here {
                    let g = (1.0 - dist / w_here) * taper;
                    groove = groove.max(g);
                } else if dist < w_here * 2.1 {
                    let b = (1.0 - (dist - w_here) / (w_here * 1.1)) * taper * 0.35;
                    burr = burr.max(b);
                }
            }
            let a = groove.max(burr * 0.5);
            if a <= 0.02 {
                continue;
            }
            let i = (y * sz + x) as usize;
            let speckle = 0.85 + 0.30 * fbm_2d(x as f32 * 0.3, y as f32 * 0.3, 2, seed);
            colour[i] = [
                (raw_wood[0] * speckle).clamp(0.0, 1.0),
                (raw_wood[1] * speckle).clamp(0.0, 1.0),
                (raw_wood[2] * speckle).clamp(0.0, 1.0),
            ];
            alpha[i] = a.clamp(0.0, 1.0);
            // Recessed groove with tiny raised splinter burr on the sides!
            relief[i] = -groove * 0.001_4 + burr * 0.000_5;
        }
    }
    Stamp {
        name: format!("scratch_{:02}", idx + 1),
        width: sz,
        height: sz,
        colour,
        alpha,
        relief,
        roughness: 0.84,
        tintable: true,
    }
}

fn gen_leaf_stamp(idx: usize, seed: u64) -> Stamp {
    let sz = 128u32;
    let mut rng = Rng::new(seed);
    let len = (sz * sz) as usize;
    let mut colour = vec![[0.0; 3]; len];
    let mut alpha = vec![0.0; len];
    let mut relief = vec![0.0; len];

    let aspect = rng.range(0.38, 0.58);
    let curve = rng.signed() * 0.14;
    let serrate = if idx % 2 == 0 { 0.06 } else { 0.02 };
    let base_col = match idx % 3 {
        0 => srgb3_to_linear([92, 114, 48]),
        1 => srgb3_to_linear([146, 92, 38]),
        _ => srgb3_to_linear([128, 108, 44]),
    };
    let vein_col = srgb3_to_linear([68, 56, 30]);

    for y in 0..sz {
        let v = (y as f32 / sz as f32) * 2.0 - 1.0; // -1 base .. +1 tip
        for x in 0..sz {
            let u0 = (x as f32 / sz as f32) * 2.0 - 1.0;
            let u = u0 - curve * (1.0 - v * v);
            // Stem at bottom (-0.92..-0.72)
            let on_stem = v >= -0.92 && v <= -0.66 && u.abs() < 0.032;
            // Botanical leaf blade profile (-0.70..+0.88)
            let t = ((v + 0.70) / 1.58).clamp(0.0, 1.0);
            let blade_w = if v >= -0.70 && v <= 0.88 {
                let env = (t * std::f32::consts::PI).sin().powf(0.82) * (1.0 - 0.18 * t);
                let teeth = 1.0 + serrate * (t * 28.0).sin();
                aspect * env * teeth
            } else {
                0.0
            };
            let blade_a = if blade_w > 0.005 {
                ((blade_w - u.abs()) / 0.035).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let a = if on_stem { 1.0 } else { blade_a };
            if a <= 0.02 {
                continue;
            }
            // Midrib + lateral branching veins.
            let midrib = (1.0 - u.abs() / 0.025).clamp(0.0, 1.0);
            let vein_wave = ((t * 10.0 - u.abs() * 5.2) * std::f32::consts::PI).sin().abs();
            let lateral = (1.0 - vein_wave / 0.14).clamp(0.0, 1.0) * (1.0 - u.abs() / blade_w.max(0.05)).clamp(0.0, 1.0);
            let vein = midrib.max(lateral * 0.65);
            let mottle = 0.82 + 0.36 * fbm_2d(u * 5.0, v * 5.0, 3, seed);
            let col = [
                (base_col[0] * mottle * (1.0 - vein * 0.35) + vein_col[0] * vein * 0.35).clamp(0.0, 1.0),
                (base_col[1] * mottle * (1.0 - vein * 0.35) + vein_col[1] * vein * 0.35).clamp(0.0, 1.0),
                (base_col[2] * mottle * (1.0 - vein * 0.35) + vein_col[2] * vein * 0.35).clamp(0.0, 1.0),
            ];
            let i = (y * sz + x) as usize;
            colour[i] = col;
            alpha[i] = a;
            relief[i] = a * (0.000_25 + vein * 0.000_35);
        }
    }
    Stamp {
        name: format!("leaf_{:02}", idx + 1),
        width: sz,
        height: sz,
        colour,
        alpha,
        relief,
        roughness: 0.72,
        tintable: true,
    }
}

fn gen_mud_stamp(idx: usize, seed: u64) -> Stamp {
    let sz = 128u32;
    let mut rng = Rng::new(seed);
    let len = (sz * sz) as usize;
    let mut colour = vec![[0.0; 3]; len];
    let mut alpha = vec![0.0; len];
    let mut relief = vec![0.0; len];

    // Central irregular mud clump + radial impact splatter droplets.
    let mut blobs = vec![(0.5f32, 0.5f32, rng.range(0.16, 0.24))];
    for _ in 0..(10 + idx % 5) {
        let ang = rng.range(0.0, std::f32::consts::TAU);
        let dist = rng.range(0.18, 0.42);
        let r = rng.range(0.022, 0.075);
        blobs.push((0.5 + ang.cos() * dist, 0.5 + ang.sin() * dist, r));
    }

    let wet_mud = srgb3_to_linear([56, 42, 28]);
    let dry_mud = srgb3_to_linear([108, 86, 62]);

    for y in 0..sz {
        let v = y as f32 / sz as f32;
        for x in 0..sz {
            let u = x as f32 / sz as f32;
            let mut metaball = 0.0f32;
            for &(bx, by, br) in &blobs {
                let d2 = (u - bx).powi(2) + (v - by).powi(2);
                metaball += (br * br) / (d2 + 0.0008);
            }
            let n = fbm_2d(u * 14.0, v * 14.0, 3, seed);
            let grit = fbm_2d(u * 40.0, v * 40.0, 2, seed ^ 0x7777);
            let field = metaball + (n - 0.5) * 0.55;
            let a = ((field - 0.85) / 0.35).clamp(0.0, 1.0);
            if a <= 0.01 {
                continue;
            }
            let dry_mix = (0.35 + 0.55 * n + 0.25 * (1.0 - a)).clamp(0.0, 1.0);
            let col = [
                wet_mud[0] * (1.0 - dry_mix) + dry_mud[0] * dry_mix,
                wet_mud[1] * (1.0 - dry_mix) + dry_mud[1] * dry_mix,
                wet_mud[2] * (1.0 - dry_mix) + dry_mud[2] * dry_mix,
            ];
            let i = (y * sz + x) as usize;
            colour[i] = col;
            alpha[i] = a;
            relief[i] = a * (0.000_8 + 0.001_1 * grit);
        }
    }
    Stamp {
        name: format!("mud_{:02}", idx + 1),
        width: sz,
        height: sz,
        colour,
        alpha,
        relief,
        roughness: 0.78,
        tintable: true,
    }
}

fn gen_drop_stamp(idx: usize, seed: u64) -> Stamp {
    let sz = 128u32;
    let mut rng = Rng::new(seed);
    let len = (sz * sz) as usize;
    let mut colour = vec![[0.0; 3]; len];
    let mut alpha = vec![0.0; len];
    let mut relief = vec![0.0; len];

    // Ink/paint drop splash with elongated flying satellite beads.
    let mut drops = vec![(0.5f32, 0.5f32, rng.range(0.11, 0.17), 1.0f32, 0.0f32)];
    for _ in 0..(8 + idx % 5) {
        let ang = rng.range(0.0, std::f32::consts::TAU);
        let dist = rng.range(0.16, 0.42);
        let r = rng.range(0.016, 0.048);
        drops.push((0.5 + ang.cos() * dist, 0.5 + ang.sin() * dist, r, rng.range(1.2, 2.2), ang));
    }

    let ink = srgb3_to_linear([26, 30, 38]);
    for y in 0..sz {
        let v = y as f32 / sz as f32;
        for x in 0..sz {
            let u = x as f32 / sz as f32;
            let mut val = 0.0f32;
            for &(bx, by, br, stretch, ang) in &drops {
                let dx = u - bx;
                let dy = v - by;
                let (s, c) = ang.sin_cos();
                let rx = (dx * c + dy * s) / stretch;
                let ry = -dx * s + dy * c;
                let d = (rx * rx + ry * ry).sqrt() / br;
                val = val.max((1.0 - d).clamp(0.0, 1.0));
            }
            let edge_n = (fbm_2d(u * 18.0, v * 18.0, 2, seed) - 0.5) * 0.18;
            let a = ((val + edge_n - 0.18) / 0.16).clamp(0.0, 1.0);
            if a <= 0.01 {
                continue;
            }
            let i = (y * sz + x) as usize;
            colour[i] = ink;
            alpha[i] = a;
            relief[i] = a * 0.000_2;
        }
    }
    Stamp {
        name: format!("drop_{:02}", idx + 1),
        width: sz,
        height: sz,
        colour,
        alpha,
        relief,
        roughness: 0.42,
        tintable: true,
    }
}

fn gen_stain_stamp(idx: usize, seed: u64) -> Stamp {
    let sz = 128u32;
    let len = (sz * sz) as usize;
    let mut colour = vec![[0.0; 3]; len];
    let mut alpha = vec![0.0; len];
    let mut relief = vec![0.0; len];

    // Organic coffee/water ring stain with capillary darkened meniscus rim!
    let stain_mid = srgb3_to_linear([118, 86, 52]);
    let stain_rim = srgb3_to_linear([72, 48, 26]);

    for y in 0..sz {
        let v = y as f32 / sz as f32;
        for x in 0..sz {
            let u = x as f32 / sz as f32;
            let dx = (u - 0.5) * 2.0;
            let dy = (v - 0.5) * 2.0;
            let ang = dy.atan2(dx);
            let wobble = 0.12 * (ang * 3.0 + idx as f32).sin()
                + 0.07 * (ang * 5.0 - idx as f32 * 1.7).cos()
                + (fbm_2d(u * 6.0, v * 6.0, 3, seed) - 0.5) * 0.24;
            let r = (dx * dx + dy * dy).sqrt() / (0.76 + wobble).max(0.35);
            if r >= 1.04 {
                continue;
            }
            // Soft translucent interior + pronounced dark capillary ring around r ~ 0.88..0.98!
            let interior = (1.0 - r).clamp(0.0, 1.0).powf(0.45) * 0.42;
            let ring = (-(r - 0.91).powi(2) / 0.0045).exp() * 0.88;
            let outer_cut = ((1.03 - r) / 0.08).clamp(0.0, 1.0);
            let n = fbm_2d(u * 14.0, v * 14.0, 3, seed ^ 0x3333);
            let a = ((interior + ring) * outer_cut * (0.72 + 0.38 * n)).clamp(0.0, 0.95);
            if a <= 0.01 {
                continue;
            }
            let rim_w = (ring / (interior + ring + 1e-4)).clamp(0.0, 1.0);
            let col = [
                stain_mid[0] * (1.0 - rim_w) + stain_rim[0] * rim_w,
                stain_mid[1] * (1.0 - rim_w) + stain_rim[1] * rim_w,
                stain_mid[2] * (1.0 - rim_w) + stain_rim[2] * rim_w,
            ];
            let i = (y * sz + x) as usize;
            colour[i] = col;
            alpha[i] = a;
            relief[i] = 0.0;
        }
    }
    Stamp {
        name: format!("stain_{:02}", idx + 1),
        width: sz,
        height: sz,
        colour,
        alpha,
        relief,
        roughness: 0.75,
        tintable: true,
    }
}

#[inline]
fn dist_to_segment(px: f32, py: f32, x0: f32, y0: f32, x1: f32, y1: f32) -> f32 {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let l2 = dx * dx + dy * dy;
    if l2 <= 1e-6 {
        return ((px - x0).powi(2) + (py - y0).powi(2)).sqrt();
    }
    let t = (((px - x0) * dx + (py - y0) * dy) / l2).clamp(0.0, 1.0);
    let qx = x0 + dx * t;
    let qy = y0 + dy * t;
    ((px - qx).powi(2) + (py - qy).powi(2)).sqrt()
}
