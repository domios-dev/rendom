//! Multi-view map extraction, de-lighting, high-frequency-only normal relief,
//! seam-free dominant-angle projection, 4-side raking-light check, and
//! strong-height geometric displacement.

use crate::atlas::atlas_size;
use crate::check::shape;
use crate::maps::{
    EMPTY, add_picture, atlas_texels, byte, corners, decode, encode, gutter, neighbours, normal,
    place, source_picture, tangent,
};
use crate::view::{View, raster_view};
use crate::views_in::{
    OutlineAgreement, align_view_to_mask, camera_axes, canonical_view_name,
    euclidean_distance_2d, read_rgba_png,
};
use crate::{png, refused, save};
use parry3d::math::Vector;
use parry3d::query::{Ray, RayCast};
use parry3d::shape::TriMesh;
use rayon::prelude::*;
use rendom_core::Error;
use rendom_core::math::{Vec3, add, dot, normalize, scale, sub};
use rendom_mesh::{Material, Mesh};
use serde::Serialize;
use serde_json::json;
use std::collections::BTreeMap;
use std::path::Path;

pub const CAMERAS_3: [&str; 3] = ["front", "right", "left"];
pub const CAMERAS_6: [&str; 6] = ["front", "right", "back", "left", "top", "bottom"];
pub const CAMERAS_8: [&str; 8] = [
    "front",
    "front_right",
    "right",
    "back",
    "left",
    "front_left",
    "top",
    "bottom",
];

/// Render 3, 6, or 8 fixed orthographic views with clay, depth, camera-space normal,
/// outline, and binary foreground mask images, plus `views.json`.
pub fn render_views(
    mesh: &Mesh,
    size: u32,
    cameras: usize,
    folder: &Path,
) -> Result<Vec<&'static str>, Error> {
    render_views_in_box(mesh, size, cameras, None, folder)
}

/// Like [`render_views`], optionally framing a tight 3D sub-box (`[lo, hi]` in metres)
/// such as a close-up head region so detail views can be painted at full resolution.
pub fn render_views_in_box(
    mesh: &Mesh,
    size: u32,
    cameras: usize,
    crop_box: Option<[Vec3; 2]>,
    folder: &Path,
) -> Result<Vec<&'static str>, Error> {
    atlas_size(size)?;
    let list: &[&str] = match cameras {
        3 => &CAMERAS_3,
        6 => &CAMERAS_6,
        8 => &CAMERAS_8,
        _ => {
            return Err(refused(
                format!("unsupported camera count {cameras}"),
                "use 3, 6, or 8 fixed cameras",
            ));
        }
    };
    let mut entries = Vec::with_capacity(list.len());
    for &name in list {
        let [across, down, toward] = camera_axes(name)?;
        let view = match crop_box {
            Some(bounds) => View::from_box(bounds, [across, down, toward], size),
            None => View::new(mesh, [across, down, toward], size),
        };
        let samples = raster_view(mesh, view);
        let near = samples
            .iter()
            .map(|s| s.depth)
            .fold(f32::NEG_INFINITY, f32::max);
        let far = samples
            .iter()
            .filter(|s| s.face != EMPTY)
            .map(|s| s.depth)
            .fold(f32::INFINITY, f32::min);
        let mut clay = Vec::with_capacity(samples.len() * 4);
        let mut depth = Vec::with_capacity(samples.len() * 2);
        let mut outline = Vec::with_capacity(samples.len() * 4);
        let mut norm_img = Vec::with_capacity(samples.len() * 4);
        let mut mask_img = Vec::with_capacity(samples.len() * 4);
        for (i, sample) in samples.iter().enumerate() {
            if sample.face == EMPTY {
                clay.extend([0, 0, 0, 0]);
                depth.extend([0, 0]);
                outline.extend([0, 0, 0, 0]);
                norm_img.extend([128, 128, 255, 0]);
                mask_img.extend([0, 0, 0, 255]);
                continue;
            }
            let n = normal(corners(mesh, sample.face), sample.bary);
            let value = byte(0.57 + 0.25 * dot(n, toward).max(0.0) + 0.13 * dot(n, down).abs());
            clay.extend([value, value, value, 255]);
            let nx = dot(n, across);
            let ny = -dot(n, down);
            let nz = dot(n, toward).max(0.0);
            norm_img.extend([
                byte(0.5 * (nx + 1.0)),
                byte(0.5 * (ny + 1.0)),
                byte(0.5 * (nz + 1.0)),
                255,
            ]);
            mask_img.extend([255, 255, 255, 255]);
            let depth_value = 1
                + (65534.0 * (sample.depth - far) / (near - far).max(1e-8)).clamp(0.0, 65534.0)
                    as u16;
            depth.extend(depth_value.to_be_bytes());
            let edge = neighbours(i as u32, size).any(|j| {
                j.is_none_or(|j| {
                    samples[j as usize].face == EMPTY
                        || (samples[j as usize].depth - sample.depth).abs() > 5.0 * view.step
                })
            });
            outline.extend(if edge { [255; 4] } else { [0; 4] });
        }
        let paint = format!("{name}.png");
        let relief = format!("{name}-depth.png");
        let edges = format!("{name}-outline.png");
        let normal_file = format!("{name}-normal.png");
        let mask_file = format!("{name}-mask.png");
        save(&folder.join(&paint), &png([size; 2], &clay)?)?;
        save(&folder.join(&edges), &png([size; 2], &outline)?)?;
        save(&folder.join(&relief), &depth_png(size, &depth)?)?;
        save(&folder.join(&normal_file), &png([size; 2], &norm_img)?)?;
        save(&folder.join(&mask_file), &png([size; 2], &mask_img)?)?;
        entries.push(json!({
            "name": name,
            "image": paint,
            "depth": relief,
            "outline": edges,
            "normal": normal_file,
            "mask": mask_file,
            "right": across,
            "down": down,
            "toward_camera": toward,
            "far_m": far,
            "near_m": near,
            "metres_per_pixel": view.step,
            "centre_m": view.middle,
        }));
    }
    let manifest = json!({
        "schema": "rendom.model.views/1",
        "size": size,
        "views": entries
    });
    save(&folder.join("views.json"), manifest.to_string().as_bytes())?;
    Ok(list.to_vec())
}

fn depth_png(size: u32, depth: &[u8]) -> Result<Vec<u8>, Error> {
    let mut bytes = Vec::new();
    let mut encoder = png::Encoder::new(&mut bytes, size, size);
    encoder.set_color(png::ColorType::Grayscale);
    encoder.set_depth(png::BitDepth::Sixteen);
    let fail = |e: png::EncodingError| refused(e.to_string(), "check the view size");
    let mut writer = encoder.write_header().map_err(fail)?;
    writer.write_image_data(depth).map_err(fail)?;
    writer.finish().map_err(fail)?;
    Ok(bytes)
}

#[derive(Clone, Debug)]
pub struct ViewMapsOptions {
    pub atlas_size: u32,
    pub padding: u32,
    pub min_iou: f32,
    pub allow_warp: bool,
    pub max_warp_frac: f32,
    pub delight: bool,
    pub hf_radius_px: usize,
    pub detail_normal_strength: f32,
    pub gen_normal_weight: f32,
    pub default_roughness: f32,
    pub displace_mm: f32,
}

impl Default for ViewMapsOptions {
    fn default() -> Self {
        Self {
            atlas_size: 1024,
            padding: 8,
            min_iou: 0.97,
            allow_warp: true,
            max_warp_frac: 0.04,
            delight: true,
            hf_radius_px: 8,
            detail_normal_strength: 1.8,
            gen_normal_weight: 0.5,
            default_roughness: 0.82,
            displace_mm: 0.0,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct ViewMapsReport {
    pub atlas_size: u32,
    pub covered_texels: usize,
    pub projected_texels: usize,
    pub filled_texels: usize,
    pub outline_agreements: Vec<OutlineAgreement>,
    pub ao_radius_m: f32,
    pub height_range_m: [f32; 2],
    pub max_displacement_mm: f32,
    pub delighted: bool,
    pub hf_radius_px: usize,
}

fn box_blur_masked(src: &[f32], mask: &[bool], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 {
        return src.to_vec();
    }
    let r = radius as isize;
    let mut horiz = vec![0.0_f32; w * h];
    let mut h_wgt = vec![0.0_f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut sum = 0.0_f32;
            let mut cnt = 0.0_f32;
            let x0 = (x as isize - r).max(0) as usize;
            let x1 = (x as isize + r).min(w as isize - 1) as usize;
            for nx in x0..=x1 {
                let i = y * w + nx;
                if mask[i] {
                    sum += src[i];
                    cnt += 1.0;
                }
            }
            let idx = y * w + x;
            horiz[idx] = if cnt > 0.0 { sum / cnt } else { 0.0 };
            h_wgt[idx] = if cnt > 0.0 { 1.0 } else { 0.0 };
        }
    }
    let mut out = vec![0.0_f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut sum = 0.0_f32;
            let mut cnt = 0.0_f32;
            let y0 = (y as isize - r).max(0) as usize;
            let y1 = (y as isize + r).min(h as isize - 1) as usize;
            for ny in y0..=y1 {
                let i = ny * w + x;
                if h_wgt[i] > 0.0 {
                    sum += horiz[i];
                    cnt += 1.0;
                }
            }
            out[y * w + x] = if cnt > 0.0 { sum / cnt } else { 0.0 };
        }
    }
    out
}

/// Remove low-order directional lighting baked into a painted view by fitting
/// linear spherical harmonics `[1, nx, ny, nz]` against known mesh normals.
fn delight_rgb(rgba: &mut [u8], normals: &[Vec3], mask: &[bool]) {
    // Normal equations for 4-parameter linear fit: lum ~ c0 + c1*nx + c2*ny + c3*nz.
    let mut ata = [[0.0_f64; 4]; 4];
    let mut atb = [0.0_f64; 4];
    let mut count = 0usize;
    for (i, (&m, &n)) in mask.iter().zip(normals).enumerate() {
        if !m {
            continue;
        }
        let px = &rgba[4 * i..4 * i + 4];
        if px[3] < 128 {
            continue;
        }
        let r = decode(px[0]) as f64;
        let g = decode(px[1]) as f64;
        let b = decode(px[2]) as f64;
        let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        if lum < 0.015 {
            continue;
        }
        let f = [1.0, n[0] as f64, n[1] as f64, n[2] as f64];
        for r_i in 0..4 {
            atb[r_i] += f[r_i] * lum;
            for c_i in 0..4 {
                ata[r_i][c_i] += f[r_i] * f[c_i];
            }
        }
        count += 1;
    }
    if count < 64 {
        return;
    }
    // Small ridge regularization on directional terms so flat surfaces stay stable.
    for k in 1..4 {
        ata[k][k] += 0.05 * count as f64;
    }
    let Some(c) = solve_4x4(ata, atb) else {
        return;
    };
    let mean_l = c[0].max(0.05);
    for (i, (&m, &n)) in mask.iter().zip(normals).enumerate() {
        if !m {
            continue;
        }
        let px = &mut rgba[4 * i..4 * i + 4];
        if px[3] < 128 {
            continue;
        }
        let pred = (c[0] + c[1] * n[0] as f64 + c[2] * n[1] as f64 + c[3] * n[2] as f64).max(0.05);
        // Remove 75% of fitted directional shading to keep natural colour contrast intact.
        let gain = (mean_l / pred).powf(0.75).clamp(0.72, 1.38) as f32;
        for ch in 0..3 {
            let lin = (decode(px[ch]) * gain).clamp(0.0, 1.0);
            px[ch] = encode(lin);
        }
    }
}

fn solve_4x4(mut a: [[f64; 4]; 4], mut b: [f64; 4]) -> Option<[f64; 4]> {
    for i in 0..4 {
        let mut pivot = i;
        for r in i + 1..4 {
            if a[r][i].abs() > a[pivot][i].abs() {
                pivot = r;
            }
        }
        if a[pivot][i].abs() < 1e-12 {
            return None;
        }
        a.swap(i, pivot);
        b.swap(i, pivot);
        let inv = 1.0 / a[i][i];
        for c in i..4 {
            a[i][c] *= inv;
        }
        b[i] *= inv;
        for r in 0..4 {
            if r == i {
                continue;
            }
            let f = a[r][i];
            for c in i..4 {
                a[r][c] -= f * a[i][c];
            }
            b[r] -= f * b[i];
        }
    }
    Some(b)
}

/// Extract strictly high-frequency camera-space slope perturbations `(dx, dy)` and
/// high-frequency relative height `hf_h` from painted colour and optional generated
/// normal map. Broad low-frequency form from any generated normal map is ALWAYS
/// stripped out by high-pass filtering so broad form comes strictly from the mesh.
pub fn extract_hf_detail(
    rgba: &[u8],
    gen_normal_rgba: Option<&[u8]>,
    mask: &[bool],
    size: usize,
    hf_radius: usize,
    detail_strength: f32,
    gen_weight: f32,
) -> (Vec<[f32; 2]>, Vec<f32>) {
    let n = size * size;
    let mut lum = vec![0.0_f32; n];
    for i in 0..n {
        if mask[i] {
            let px = &rgba[4 * i..4 * i + 4];
            lum[i] = 0.2126 * decode(px[0]) + 0.7152 * decode(px[1]) + 0.0722 * decode(px[2]);
        }
    }
    let lum_low = box_blur_masked(&lum, mask, size, size, hf_radius);
    let mut lum_hf = vec![0.0_f32; n];
    for i in 0..n {
        if mask[i] {
            lum_hf[i] = lum[i] - lum_low[i];
        }
    }

    // Scharr gradient of high-passed luminance gives clean isotropic micro-relief slopes.
    let mut colour_slope = vec![[0.0_f32; 2]; n];
    for y in 1..size - 1 {
        for x in 1..size - 1 {
            let i = y * size + x;
            if !mask[i] {
                continue;
            }
            let get = |ox: isize, oy: isize| {
                let ni = (y as isize + oy) as usize * size + (x as isize + ox) as usize;
                if mask[ni] { lum_hf[ni] } else { lum_hf[i] }
            };
            let gx = (3.0 * (get(1, -1) - get(-1, -1))
                + 10.0 * (get(1, 0) - get(-1, 0))
                + 3.0 * (get(1, 1) - get(-1, 1)))
                / 32.0;
            let gy = (3.0 * (get(-1, 1) - get(-1, -1))
                + 10.0 * (get(0, 1) - get(0, -1))
                + 3.0 * (get(1, 1) - get(1, -1)))
                / 32.0;
            // Brighter fur/ridges protrude outward: positive gradient -> normal tilts toward -grad.
            // Note: camera +Y is UP (opposite image row y), so -d/d(up) = +gy.
            colour_slope[i] = [
                (-gx * detail_strength).clamp(-0.65, 0.65),
                (gy * detail_strength).clamp(-0.65, 0.65),
            ];
        }
    }

    if let Some(gn) = gen_normal_rgba {
        let mut gx_raw = vec![0.0_f32; n];
        let mut gy_raw = vec![0.0_f32; n];
        for i in 0..n {
            if mask[i] {
                let px = &gn[4 * i..4 * i + 4];
                let nx = (f32::from(px[0]) / 255.0) * 2.0 - 1.0;
                let ny = (f32::from(px[1]) / 255.0) * 2.0 - 1.0;
                let nz = ((f32::from(px[2]) / 255.0) * 2.0 - 1.0).max(0.25);
                gx_raw[i] = (nx / nz).clamp(-1.5, 1.5);
                gy_raw[i] = (ny / nz).clamp(-1.5, 1.5);
            }
        }
        // Strip ALL low-frequency broad form from the generated normal map!
        let gx_low = box_blur_masked(&gx_raw, mask, size, size, hf_radius);
        let gy_low = box_blur_masked(&gy_raw, mask, size, size, hf_radius);
        let gw = gen_weight.clamp(0.0, 1.0);
        let cw = 1.0 - gw;
        for i in 0..n {
            if mask[i] {
                let hx = (gx_raw[i] - gx_low[i]).clamp(-0.65, 0.65);
                let hy = (gy_raw[i] - gy_low[i]).clamp(-0.65, 0.65);
                colour_slope[i] = [
                    cw * colour_slope[i][0] + gw * hx,
                    cw * colour_slope[i][1] + gw * hy,
                ];
            }
        }
    }
    (colour_slope, lum_hf)
}

fn sample_rgba_at(rgba: &[u8], size: usize, x: f32, y: f32) -> Option<[f32; 3]> {
    let sx = x - 0.5;
    let sy = y - 0.5;
    if sx < 0.0 || sy < 0.0 || sx > (size - 1) as f32 || sy > (size - 1) as f32 {
        return None;
    }
    let x0 = sx.floor() as usize;
    let y0 = sy.floor() as usize;
    let x1 = (x0 + 1).min(size - 1);
    let y1 = (y0 + 1).min(size - 1);
    let fx = sx - x0 as f32;
    let fy = sy - y0 as f32;
    let mut rgb = [0.0_f32; 3];
    let mut wsum = 0.0_f32;
    for (px, py, wt) in [
        (x0, y0, (1.0 - fx) * (1.0 - fy)),
        (x1, y0, fx * (1.0 - fy)),
        (x0, y1, (1.0 - fx) * fy),
        (x1, y1, fx * fy),
    ] {
        let base = 4 * (py * size + px);
        let a = f32::from(rgba[base + 3]) / 255.0;
        if a > 0.5 {
            let wa = wt * a;
            for ch in 0..3 {
                rgb[ch] += wa * decode(rgba[base + ch]);
            }
            wsum += wa;
        }
    }
    (wsum > 0.25).then(|| rgb.map(|v| v / wsum))
}

fn sample_vec2_at(field: &[[f32; 2]], size: usize, x: f32, y: f32) -> [f32; 2] {
    let sx = (x - 0.5).clamp(0.0, (size - 1) as f32);
    let sy = (y - 0.5).clamp(0.0, (size - 1) as f32);
    let x0 = sx.floor() as usize;
    let y0 = sy.floor() as usize;
    let x1 = (x0 + 1).min(size - 1);
    let y1 = (y0 + 1).min(size - 1);
    let fx = sx - x0 as f32;
    let fy = sy - y0 as f32;
    let mut out = [0.0_f32; 2];
    for (px, py, wt) in [
        (x0, y0, (1.0 - fx) * (1.0 - fy)),
        (x1, y0, fx * (1.0 - fy)),
        (x0, y1, (1.0 - fx) * fy),
        (x1, y1, fx * fy),
    ] {
        let v = field[py * size + px];
        out[0] += wt * v[0];
        out[1] += wt * v[1];
    }
    out
}

fn sample_scalar_at(field: &[f32], size: usize, x: f32, y: f32) -> f32 {
    let sx = (x - 0.5).clamp(0.0, (size - 1) as f32);
    let sy = (y - 0.5).clamp(0.0, (size - 1) as f32);
    let x0 = sx.floor() as usize;
    let y0 = sy.floor() as usize;
    let x1 = (x0 + 1).min(size - 1);
    let y1 = (y0 + 1).min(size - 1);
    let fx = sx - x0 as f32;
    let fy = sy - y0 as f32;
    let a = field[y0 * size + x0] * (1.0 - fx) + field[y0 * size + x1] * fx;
    let b = field[y1 * size + x0] * (1.0 - fx) + field[y1 * size + x1] * fx;
    a * (1.0 - fy) + b * fy
}

struct PreparedView {
    view: View,
    depth: Vec<crate::view::Sample>,
    edge_dist: Vec<f32>,
    occ_dist: Vec<f32>,
    colour_rgba: Vec<u8>,
    hf_slope: Vec<[f32; 2]>,
    height_val: Vec<f32>,
    rough_val: Vec<f32>,
    is_detail: bool,
}

/// Suppress chroma-key green anti-aliasing spill & olive rags near silhouette and
/// self-occlusion boundaries, then bleed clean interior surface colour outward across
/// the outermost anti-aliased rim and any despilled green-rag pixels so no background
/// fringe or white tip speck can ever project onto ear tips, ridges, or paws.
fn despill_and_bleed_edges(
    rgba: &mut [u8],
    mask: &[bool],
    edge_dist: &[f32],
    occ_dist: &[f32],
    size: usize,
) {
    let rim_despill = (size as f32 * 0.018).clamp(6.0, 20.0);
    let occ_despill = (size as f32 * 0.012).clamp(4.0, 14.0);
    let rim_bleed = (size as f32 * 0.0055).clamp(2.5, 6.0);
    let mut green_rag = vec![false; size * size];
    // 1. Chroma-key green-spill suppression on silhouette & occlusion rims (never touches interior eyes).
    for i in 0..size * size {
        if !mask[i] {
            continue;
        }
        let near_rim = edge_dist[i] <= rim_despill || occ_dist[i] <= occ_despill;
        if near_rim {
            let p = &mut rgba[4 * i..4 * i + 4];
            let r = p[0];
            let g = p[1];
            let b = p[2];
            // Strictly green-dominant rag (chroma green or olive halo near edge/occlusion):
            // mark for clean neighbour replacement AND clamp green channel immediately.
            if g > r.saturating_add(4) && g > b.saturating_add(12) {
                green_rag[i] = true;
                let warm_cap = ((u16::from(r) * 3 + u16::from(b)) / 4) as u8;
                p[1] = g.min(warm_cap);
            } else if edge_dist[i] <= 6.0 {
                let rb_avg = ((u16::from(r) + u16::from(b)) / 2) as u8;
                let cap = r.min(rb_avg.saturating_add(12)).max(rb_avg);
                if g > cap {
                    p[1] = cap;
                }
            }
        }
    }
    // 2. Replace outermost anti-aliased rim pixels and green-rag edge pixels with nearest clean interior colour.
    let mut clean: Vec<bool> = (0..size * size)
        .map(|i| mask[i] && edge_dist[i] > rim_bleed && !green_rag[i])
        .collect();
    for _pass in 0..16 {
        let prev_rgba = rgba.to_vec();
        let prev_clean = clean.clone();
        let mut changed = 0usize;
        for y in 0..size {
            for x in 0..size {
                let i = y * size + x;
                if !mask[i] || prev_clean[i] {
                    continue;
                }
                let mut sum = [0u32; 3];
                let mut cnt = 0u32;
                for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)] {
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx >= 0 && ny >= 0 && (nx as usize) < size && (ny as usize) < size {
                        let j = ny as usize * size + nx as usize;
                        if prev_clean[j] {
                            sum[0] += u32::from(prev_rgba[4 * j]);
                            sum[1] += u32::from(prev_rgba[4 * j + 1]);
                            sum[2] += u32::from(prev_rgba[4 * j + 2]);
                            cnt += 1;
                        }
                    }
                }
                if cnt > 0 {
                    rgba[4 * i] = (sum[0] / cnt) as u8;
                    rgba[4 * i + 1] = (sum[1] / cnt) as u8;
                    rgba[4 * i + 2] = (sum[2] / cnt) as u8;
                    clean[i] = true;
                    changed += 1;
                }
            }
        }
        if changed == 0 {
            break;
        }
    }
}

/// Compute distance (in pixels) from background OR self-occlusion depth-jump edges
/// so occluded surfaces (e.g. a tail behind a head) fade smoothly without hard lines.
fn occlusion_edge_distance(depth: &[crate::view::Sample], step: f32, size: usize) -> Vec<f32> {
    let jump = 4.0 * step;
    let mut seam = vec![false; size * size];
    for y in 0..size {
        for x in 0..size {
            let i = y * size + x;
            let s = depth[i];
            if s.face == EMPTY {
                seam[i] = true;
                continue;
            }
            for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                if nx < 0 || ny < 0 || (nx as usize) >= size || (ny as usize) >= size {
                    continue;
                }
                let ns = depth[ny as usize * size + nx as usize];
                if ns.face == EMPTY || (ns.depth - s.depth) > jump {
                    seam[i] = true;
                    break;
                }
            }
        }
    }
    euclidean_distance_2d(&seam, size, size)
}

/// High-resolution sub-region painted view (e.g. a 1024px close-up head view)
/// whose orthographic framing `(centre_m, metres_per_pixel)` comes from `views.json`.
#[derive(Clone, Debug)]
pub struct DetailViewInput<'a> {
    pub name: String,
    pub path: &'a Path,
    pub centre_m: Vec3,
    pub metres_per_pixel: f32,
}

/// Read `(centre_m, metres_per_pixel)` per view name from a `views.json` manifest.
pub fn read_views_manifest(manifest_path: &Path) -> Result<BTreeMap<String, (Vec3, f32)>, Error> {
    let text = std::fs::read_to_string(manifest_path).map_err(|e| {
        refused(
            format!("{}: {e}", manifest_path.display()),
            "pass a valid views.json from rendom model views",
        )
    })?;
    let val: serde_json::Value = serde_json::from_str(&text).map_err(|e| {
        refused(
            format!("{}: invalid json: {e}", manifest_path.display()),
            "regenerate views.json with rendom model views",
        )
    })?;
    let arr = val
        .get("views")
        .and_then(|v| v.as_array())
        .ok_or_else(|| refused("views.json missing views array", "regenerate views.json"))?;
    let mut map = BTreeMap::new();
    for entry in arr {
        let Some(name) = entry.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let Some(mpp) = entry.get("metres_per_pixel").and_then(|v| v.as_f64()) else {
            continue;
        };
        let Some(c) = entry.get("centre_m").and_then(|v| v.as_array()) else {
            continue;
        };
        if c.len() != 3 {
            continue;
        }
        let centre = [
            c[0].as_f64().unwrap_or(0.0) as f32,
            c[1].as_f64().unwrap_or(0.0) as f32,
            c[2].as_f64().unwrap_or(0.0) as f32,
        ];
        map.insert(name.to_owned(), (centre, mpp as f32));
    }
    Ok(map)
}

/// Project painted views (with optional normal/roughness/height views) onto a UV-mapped
/// mesh: verifies outline IoU (>= min_iou) with optional small-shift warping, de-lights
/// colour, extracts strictly high-frequency normal relief, computes geometry AO, fills
/// hidden pockets smoothly, and optionally pushes real geometry where height is strong.
pub fn project_views_to_maps(
    mesh: &Mesh,
    colour_views: &BTreeMap<String, &Path>,
    normal_views: &BTreeMap<String, &Path>,
    rough_views: &BTreeMap<String, &Path>,
    height_views: &BTreeMap<String, &Path>,
    maps_dir: &Path,
    options: &ViewMapsOptions,
) -> Result<(Mesh, ViewMapsReport), Error> {
    project_views_to_maps_with_details(
        mesh,
        colour_views,
        &[],
        normal_views,
        rough_views,
        height_views,
        maps_dir,
        options,
    )
}

/// Like [`project_views_to_maps`], plus optional higher-resolution close-up detail
/// views (`detail_views`) that blend seamlessly over their sub-region using
/// resolution-density weighting and smooth crop-border fade.
#[allow(clippy::too_many_arguments)]
pub fn project_views_to_maps_with_details(
    mesh: &Mesh,
    colour_views: &BTreeMap<String, &Path>,
    detail_views: &[DetailViewInput<'_>],
    normal_views: &BTreeMap<String, &Path>,
    rough_views: &BTreeMap<String, &Path>,
    height_views: &BTreeMap<String, &Path>,
    maps_dir: &Path,
    options: &ViewMapsOptions,
) -> Result<(Mesh, ViewMapsReport), Error> {
    if colour_views.is_empty() && detail_views.is_empty() {
        return Err(refused(
            "at least one painted view is required",
            "pass --view NAME=FILE.png",
        ));
    }
    atlas_size(options.atlas_size)?;
    if options.padding > options.atlas_size / 16 {
        return Err(refused(
            "padding is too large for this atlas",
            "use at most one sixteenth of the edge",
        ));
    }
    let texels = atlas_texels(mesh, options.atlas_size)?;

    let mut prepared = Vec::with_capacity(colour_views.len() + detail_views.len());
    let mut agreements = Vec::with_capacity(colour_views.len() + detail_views.len());
    let mut base_step = 0.0_f32;
    for (raw_name, path) in colour_views {
        let name = canonical_view_name(raw_name)?;
        let [across, down, toward] = camera_axes(name)?;
        let img = read_rgba_png(path)?;
        if img.width != img.height {
            return Err(refused(
                format!("{}: painted view must be square", path.display()),
                "keep the square framing from rendom model views",
            ));
        }
        let v_size = img.width;
        atlas_size(v_size)?;
        let view = View::new(mesh, [across, down, toward], v_size);
        base_step = base_step.max(view.step);
        let depth = raster_view(mesh, view);
        let geom_mask: Vec<bool> = depth.iter().map(|s| s.face != EMPTY).collect();

        let (mut aligned_rgba, report) = align_view_to_mask(
            name,
            &geom_mask,
            &img,
            options.min_iou,
            options.allow_warp,
            options.max_warp_frac,
        )?;
        agreements.push(report.clone());
        if !report.accepted {
            return Err(refused(
                format!(
                    "view {name:?} outline agreement IoU {:.4} (raw {:.4}) is below required {:.3}",
                    report.warped_iou, report.raw_iou, options.min_iou
                ),
                "regenerate this view keeping the clay outline and framing, or pass a lower --min-iou only for diagnostics",
            ));
        }

        // Compute world normals per pixel for de-lighting.
        let view_normals: Vec<Vec3> = depth
            .iter()
            .map(|s| {
                if s.face == EMPTY {
                    [0.0; 3]
                } else {
                    normal(corners(mesh, s.face), s.bary)
                }
            })
            .collect();
        if options.delight {
            delight_rgb(&mut aligned_rgba, &view_normals, &geom_mask);
        }

        // Optional generated normal map (aligned to geom_mask, broad form strictly stripped!).
        let gen_norm_aligned: Option<Vec<u8>> = if let Some(npath) = normal_views.get(raw_name).or_else(|| normal_views.get(name)) {
            let nimg = read_rgba_png(npath)?;
            if nimg.width == v_size && nimg.height == v_size {
                let (aligned, _) = align_view_to_mask(
                    name,
                    &geom_mask,
                    &nimg,
                    0.0,
                    options.allow_warp,
                    options.max_warp_frac,
                )?;
                Some(aligned)
            } else {
                None
            }
        } else {
            None
        };

        let (hf_slope, lum_hf) = extract_hf_detail(
            &aligned_rgba,
            gen_norm_aligned.as_deref(),
            &geom_mask,
            v_size as usize,
            options.hf_radius_px,
            options.detail_normal_strength,
            options.gen_normal_weight,
        );

        let height_val: Vec<f32> = if let Some(hpath) = height_views.get(raw_name).or_else(|| height_views.get(name)) {
            let himg = read_rgba_png(hpath)?;
            if himg.width == v_size && himg.height == v_size {
                let (aligned, _) = align_view_to_mask(
                    name,
                    &geom_mask,
                    &himg,
                    0.0,
                    options.allow_warp,
                    options.max_warp_frac,
                )?;
                let raw_h: Vec<f32> = aligned
                    .chunks_exact(4)
                    .map(|p| (f32::from(p[0]) / 255.0) - 0.5)
                    .collect();
                let low_h = box_blur_masked(&raw_h, &geom_mask, v_size as usize, v_size as usize, options.hf_radius_px * 2);
                raw_h.into_iter().zip(low_h).map(|(a, b)| a - b).collect()
            } else {
                lum_hf.clone()
            }
        } else {
            lum_hf.clone()
        };

        let rough_val: Vec<f32> = if let Some(rpath) = rough_views.get(raw_name).or_else(|| rough_views.get(name)) {
            let rimg = read_rgba_png(rpath)?;
            if rimg.width == v_size && rimg.height == v_size {
                let (aligned, _) = align_view_to_mask(
                    name,
                    &geom_mask,
                    &rimg,
                    0.0,
                    options.allow_warp,
                    options.max_warp_frac,
                )?;
                aligned
                    .chunks_exact(4)
                    .map(|p| (f32::from(p[0]) / 255.0).clamp(0.15, 0.98))
                    .collect()
            } else {
                vec![options.default_roughness; (v_size * v_size) as usize]
            }
        } else {
            // Derive subtle roughness variation from micro-relief (grooves slightly rougher).
            lum_hf
                .iter()
                .map(|&h| (options.default_roughness - 0.35 * h).clamp(0.35, 0.96))
                .collect()
        };

        // Distance inside geometry silhouette & self-occlusion boundaries so rim & occlusion lines fade cleanly.
        let bg_mask: Vec<bool> = geom_mask.iter().map(|&m| !m).collect();
        let edge_dist = euclidean_distance_2d(&bg_mask, v_size as usize, v_size as usize);
        let occ_dist = occlusion_edge_distance(&depth, view.step, v_size as usize);
        despill_and_bleed_edges(&mut aligned_rgba, &geom_mask, &edge_dist, &occ_dist, v_size as usize);

        prepared.push(PreparedView {
            view,
            depth,
            edge_dist,
            occ_dist,
            colour_rgba: aligned_rgba,
            hf_slope,
            height_val,
            rough_val,
            is_detail: false,
        });
    }

    // Prepare high-resolution close-up detail views (e.g. 1024px head front/left/right).
    for dv in detail_views {
        let name = canonical_view_name(&dv.name)?;
        let [across, down, toward] = camera_axes(name)?;
        let img = read_rgba_png(dv.path)?;
        if img.width != img.height {
            return Err(refused(
                format!("{}: detail view must be square", dv.path.display()),
                "keep the square framing from rendom model views --box",
            ));
        }
        let v_size = img.width;
        atlas_size(v_size)?;
        let view = View::from_params([across, down, toward], dv.centre_m, dv.metres_per_pixel, v_size);
        let res_boost = if base_step > 1e-8 {
            (base_step / view.step).clamp(1.2, 4.5)
        } else {
            1.0
        };
        let depth = raster_view(mesh, view);
        let geom_mask: Vec<bool> = depth.iter().map(|s| s.face != EMPTY).collect();
        let label = format!("detail:{name}");
        let (mut aligned_rgba, report) = align_view_to_mask(
            &label,
            &geom_mask,
            &img,
            options.min_iou,
            options.allow_warp,
            options.max_warp_frac,
        )?;
        agreements.push(report.clone());
        if !report.accepted {
            return Err(refused(
                format!(
                    "detail view {name:?} outline agreement IoU {:.4} (raw {:.4}) is below required {:.3}",
                    report.warped_iou, report.raw_iou, options.min_iou
                ),
                "regenerate this close-up view keeping the clay outline and framing",
            ));
        }
        let view_normals: Vec<Vec3> = depth
            .iter()
            .map(|s| {
                if s.face == EMPTY {
                    [0.0; 3]
                } else {
                    normal(corners(mesh, s.face), s.bary)
                }
            })
            .collect();
        if options.delight {
            delight_rgb(&mut aligned_rgba, &view_normals, &geom_mask);
        }
        let detail_hf_r = ((options.hf_radius_px as f32 * res_boost).round() as usize).clamp(4, 32);
        let (hf_slope, lum_hf) = extract_hf_detail(
            &aligned_rgba,
            None,
            &geom_mask,
            v_size as usize,
            detail_hf_r,
            options.detail_normal_strength,
            0.0,
        );
        let rough_val: Vec<f32> = lum_hf
            .iter()
            .map(|&h| (options.default_roughness - 0.35 * h).clamp(0.35, 0.96))
            .collect();
        let bg_mask: Vec<bool> = geom_mask.iter().map(|&m| !m).collect();
        let edge_dist = euclidean_distance_2d(&bg_mask, v_size as usize, v_size as usize);
        let occ_dist = occlusion_edge_distance(&depth, view.step, v_size as usize);
        despill_and_bleed_edges(&mut aligned_rgba, &geom_mask, &edge_dist, &occ_dist, v_size as usize);

        prepared.push(PreparedView {
            view,
            depth,
            edge_dist,
            occ_dist,
            colour_rgba: aligned_rgba,
            hf_slope,
            height_val: lum_hf,
            rough_val,
            is_detail: true,
        });
    }

    // Build TriMesh for geometry-computed Ambient Occlusion (NEVER generated!).
    let tree = TriMesh::new(
        mesh.corners
            .iter()
            .map(|c| Vector::from_array(c.place))
            .collect(),
        mesh.triangles.clone(),
    )
    .map_err(|e| refused(format!("could not index mesh: {e}"), "check the mesh"))?;
    let extent = mesh.size();
    let ao_radius = 0.08 * extent.into_iter().fold(0.0_f32, f32::max);

    // Cross-view RGB exposure harmonization: match every view (especially high-res
    // close-up detail views and side views) to the shared overlap mean RGB so
    // transitions across forehead, cheeks, and neck have zero tone step.
    let view_gains: Vec<[f32; 3]> = if prepared.len() >= 2 {
        let mut self_sum = vec![[0.0_f64; 3]; prepared.len()];
        let mut ref_sum = vec![[0.0_f64; 3]; prepared.len()];
        let mut counts = vec![0usize; prepared.len()];
        for texel in texels.iter().step_by(4) {
            if texel.face == EMPTY {
                continue;
            }
            let c = corners(mesh, texel.face);
            let p = place(c, texel.weight);
            let n = normal(c, texel.weight);
            let mut hits: Vec<(usize, [f32; 3], bool)> = Vec::new();
            for (vi, pv) in prepared.iter().enumerate() {
                let facing = dot(n, pv.view.axes[2]);
                if facing < 0.30 {
                    continue;
                }
                let [fx, fy, z] = pv.view.project(p);
                if pv.is_detail && z.abs() > 0.58 * pv.view.step * pv.view.size as f32 {
                    continue;
                }
                let xi = fx.floor() as i32;
                let yi = fy.floor() as i32;
                if xi < 0 || yi < 0 || xi >= pv.view.size as i32 || yi >= pv.view.size as i32 {
                    continue;
                }
                let at = (yi as u32 * pv.view.size + xi as u32) as usize;
                if pv.depth[at].face == EMPTY
                    || pv.depth[at].depth - z > pv.view.step * (0.9 / facing).min(2.2)
                {
                    continue;
                }
                if let Some(rgb) = sample_rgba_at(&pv.colour_rgba, pv.view.size as usize, fx, fy) {
                    hits.push((vi, rgb, pv.is_detail));
                }
            }
            if hits.len() < 2 {
                continue;
            }
            // Prefer base (non-detail) views as the global brightness anchor when present.
            let has_base = hits.iter().any(|h| !h.2);
            let mut avg = [0.0_f64; 3];
            let mut acnt = 0.0_f64;
            for &(_, rgb, is_det) in &hits {
                if !has_base || !is_det {
                    for ch in 0..3 {
                        avg[ch] += f64::from(rgb[ch]);
                    }
                    acnt += 1.0;
                }
            }
            if acnt <= 0.0 {
                continue;
            }
            for ch in 0..3 {
                avg[ch] /= acnt;
            }
            for &(vi, rgb, _) in &hits {
                for ch in 0..3 {
                    self_sum[vi][ch] += f64::from(rgb[ch]);
                    ref_sum[vi][ch] += avg[ch];
                }
                counts[vi] += 1;
            }
        }
        (0..prepared.len())
            .map(|vi| {
                if counts[vi] < 32 {
                    [1.0; 3]
                } else {
                    std::array::from_fn(|ch| {
                        let ratio = (ref_sum[vi][ch] / self_sum[vi][ch].max(1e-6)) as f32;
                        ratio.powf(0.90).clamp(0.76, 1.32)
                    })
                }
            })
            .collect()
    } else {
        vec![[1.0; 3]; prepared.len()]
    };

    #[derive(Clone, Copy)]
    struct TexelSample {
        colour: [f32; 3],
        world_delta: Vec3,
        rough: f32,
        height: f32,
        projected: bool,
        ao: f32,
        tan_t: Vec3,
        tan_b: Vec3,
        base_n: Vec3,
    }

    let size = options.atlas_size;
    let mut samples: Vec<Option<TexelSample>> = texels
        .par_iter()
        .map(|texel| {
            if texel.face == EMPTY {
                return None;
            }
            let c = corners(mesh, texel.face);
            let p = place(c, texel.weight);
            let n = normal(c, texel.weight);
            let (t_vec, b_vec) = tangent(c, n);
            let ao = geometry_ao(&tree, Vector::from_array(p), n, ao_radius);

            // Evaluate base (full-body) views and close-up detail views separately, then blend
            // detail over base via a wide 3D form-following ellipsoidal feather so there is never
            // a hard box step across the chest, neck, or shoulder.
            struct Contrib {
                weight: f32,
                rgb: [f32; 3],
                delta_n: Vec3,
                rough: f32,
                height: f32,
            }
            let mut base_contribs: Vec<Contrib> = Vec::with_capacity(prepared.len());
            let mut detail_contribs: Vec<Contrib> = Vec::with_capacity(prepared.len());
            let mut base_max = 0.0_f32;
            let mut detail_max = 0.0_f32;
            let mut detail_alpha = 0.0_f32;

            for (vi, pv) in prepared.iter().enumerate() {
                let facing = dot(n, pv.view.axes[2]);
                if facing < 0.18 {
                    continue;
                }
                let [fx, fy, z] = pv.view.project(p);
                let xi = fx.floor() as i32;
                let yi = fy.floor() as i32;
                if xi < 0 || yi < 0 || xi >= pv.view.size as i32 || yi >= pv.view.size as i32 {
                    continue;
                }
                let at = (yi as u32 * pv.view.size + xi as u32) as usize;
                if pv.depth[at].face == EMPTY
                    || pv.depth[at].depth - z > pv.view.step * (0.9 / facing).min(2.2)
                {
                    continue;
                }
                let Some(raw_rgb) = sample_rgba_at(&pv.colour_rgba, pv.view.size as usize, fx, fy)
                else {
                    continue;
                };
                let gain = view_gains[vi];
                let rgb = std::array::from_fn(|ch| (raw_rgb[ch] * gain[ch]).clamp(0.0, 1.0));
                let ed = pv.edge_dist[at];
                let edge_w = ((ed - 1.0) / 4.0).clamp(0.04, 1.0);
                // Smooth fade away from self-occlusion edges (e.g. head occluding tail in front view).
                let occ_w = ((pv.occ_dist[at] - 1.0) / 8.0).clamp(0.02, 1.0);
                let slope = sample_vec2_at(&pv.hf_slope, pv.view.size as usize, fx, fy);
                let cam_up = scale(pv.view.axes[1], -1.0);
                let raw_delta = add(scale(pv.view.axes[0], slope[0]), scale(cam_up, slope[1]));
                let tan_delta = sub(raw_delta, scale(n, dot(raw_delta, n)));
                let rough = sample_scalar_at(&pv.rough_val, pv.view.size as usize, fx, fy);
                let height = sample_scalar_at(&pv.height_val, pv.view.size as usize, fx, fy);

                if pv.is_detail {
                    // Keep 100% sharp detail across the entire central head/muzzle/nose/whisker pads
                    // (r_ellip <= 0.72), fading smoothly only in the outer border ring (0.72..0.97)
                    // so there is never a hard box step across chest/neck/shoulder.
                    let half_span = 0.50 * pv.view.step * pv.view.size as f32;
                    let d3 = sub(p, pv.view.middle);
                    let rx = d3[0] / (1.02 * half_span);
                    let ry = d3[1] / (1.02 * half_span);
                    let rz = d3[2] / (1.02 * half_span);
                    let r_ellip = (rx * rx + ry * ry + rz * rz).sqrt();
                    if r_ellip >= 0.97 {
                        continue;
                    }
                    let t_rad = ((0.97 - r_ellip) / (0.97 - 0.72)).clamp(0.0, 1.0);
                    let smooth_rad = t_rad * t_rad * (3.0 - 2.0 * t_rad);
                    let s = pv.view.size as f32;
                    let margin = fx.min(fy).min(s - fx).min(s - fy);
                    let frame_t = (margin / (0.06 * s)).clamp(0.0, 1.0);
                    let frame_w = frame_t * frame_t * (3.0 - 2.0 * frame_t);
                    let local_alpha = smooth_rad * frame_w;
                    if local_alpha <= 1e-4 {
                        continue;
                    }
                    let w = facing.powi(5) * edge_w * occ_w;
                    if w <= 1e-6 {
                        continue;
                    }
                    detail_alpha = detail_alpha.max(local_alpha);
                    detail_max = detail_max.max(w);
                    detail_contribs.push(Contrib {
                        weight: w,
                        rgb,
                        delta_n: tan_delta,
                        rough,
                        height,
                    });
                } else {
                    let w = facing.powi(5) * edge_w * occ_w;
                    if w <= 1e-6 {
                        continue;
                    }
                    base_max = base_max.max(w);
                    base_contribs.push(Contrib {
                        weight: w,
                        rgb,
                        delta_n: tan_delta,
                        rough,
                        height,
                    });
                }
            }

            let combine = |contribs: &[Contrib], max_w: f32| -> Option<([f32; 3], Vec3, f32, f32)> {
                if contribs.is_empty() || max_w <= 1e-6 {
                    return None;
                }
                let mut rgb = [0.0_f32; 3];
                let mut delta_n = [0.0_f32; 3];
                let mut rough = 0.0_f32;
                let mut height = 0.0_f32;
                let mut w_total = 0.0_f32;
                for item in contribs {
                    let rel = item.weight / max_w;
                    if rel < 0.14 {
                        continue;
                    }
                    let f = ((rel - 0.14) / 0.86).powi(2);
                    for ch in 0..3 {
                        rgb[ch] += f * item.rgb[ch];
                        delta_n[ch] += f * item.delta_n[ch];
                    }
                    rough += f * item.rough;
                    height += f * item.height;
                    w_total += f;
                }
                if w_total <= 1e-6 {
                    return None;
                }
                let inv = 1.0 / w_total;
                Some((rgb.map(|v| v * inv), scale(delta_n, inv), rough * inv, height * inv))
            };

            let base_res = combine(&base_contribs, base_max);
            let detail_res = combine(&detail_contribs, detail_max);
            let final_res = match (base_res, detail_res) {
                (Some((bc, bd, br, bh)), Some((dc, dd, dr, dh))) => {
                    let a = detail_alpha.clamp(0.0, 1.0);
                    let ia = 1.0 - a;
                    Some((
                        std::array::from_fn(|ch| ia * bc[ch] + a * dc[ch]),
                        add(scale(bd, ia), scale(dd, a)),
                        ia * br + a * dr,
                        ia * bh + a * dh,
                    ))
                }
                (Some(b), None) => Some(b),
                (None, Some(d)) => Some(d),
                (None, None) => None,
            };

            let Some((rgb, delta_n, rough, height)) = final_res else {
                return Some(TexelSample {
                    colour: [0.5, 0.5, 0.5],
                    world_delta: [0.0; 3],
                    rough: options.default_roughness,
                    height: 0.0,
                    projected: false,
                    ao,
                    tan_t: t_vec,
                    tan_b: b_vec,
                    base_n: n,
                });
            };
            Some(TexelSample {
                colour: rgb,
                world_delta: delta_n,
                rough,
                height,
                projected: true,
                ao,
                tan_t: t_vec,
                tan_b: b_vec,
                base_n: n,
            })
        })
        .collect();

    let covered_texels = samples.iter().flatten().count();
    let projected_texels = samples
        .iter()
        .flatten()
        .filter(|s| s.projected)
        .count();
    if projected_texels == 0 {
        return Err(refused(
            "no painted pixels projected onto the model",
            "check that the model and painted views share framing",
        ));
    }

    // Smooth iterative diffusion hole fill for hidden/unprojected texels (belly, inner legs).
    let mut filled_texels = 0usize;
    let mut known: Vec<bool> = samples
        .iter()
        .map(|s| s.is_some_and(|t| t.projected))
        .collect();
    let mut prev = samples.clone();
    for _pass in 0..128 {
        let mut changed = 0usize;
        for i in 0..samples.len() {
            let Some(cur) = samples[i] else { continue };
            if known[i] {
                continue;
            }
            let mut c_sum = [0.0_f32; 3];
            let mut r_sum = 0.0_f32;
            let mut cnt = 0.0_f32;
            for nb in neighbours(i as u32, size).flatten() {
                let j = nb as usize;
                if known[j]
                    && let Some(ns) = prev[j]
                {
                    for ch in 0..3 {
                        c_sum[ch] += ns.colour[ch];
                    }
                    r_sum += ns.rough;
                    cnt += 1.0;
                }
            }
            if cnt > 0.0 {
                let mut updated = cur;
                updated.colour = c_sum.map(|v| v / cnt);
                updated.rough = r_sum / cnt;
                updated.world_delta = [0.0; 3];
                updated.height = 0.0;
                samples[i] = Some(updated);
                known[i] = true;
                changed += 1;
                filled_texels += 1;
            }
        }
        prev = samples.clone();
        if changed == 0 {
            break;
        }
    }
    // 4 passes of harmonic smoothing over filled-only texels to prevent streaks.
    for _ in 0..4 {
        let snap = samples.clone();
        for i in 0..samples.len() {
            let Some(mut cur) = samples[i] else { continue };
            if cur.projected {
                continue;
            }
            let mut c_sum = [0.0_f32; 3];
            let mut cnt = 0.0_f32;
            for nb in neighbours(i as u32, size).flatten() {
                if let Some(ns) = snap[nb as usize] {
                    for ch in 0..3 {
                        c_sum[ch] += ns.colour[ch];
                    }
                    cnt += 1.0;
                }
            }
            if cnt > 0.0 {
                cur.colour = c_sum.map(|v| v / cnt);
                samples[i] = Some(cur);
            }
        }
    }

    // Encode atlas maps + gutter padding.
    let owners = gutter(samples.iter().map(Option::is_some), size, options.padding);
    let mut colour_px = Vec::with_capacity((size * size * 4) as usize);
    let mut normal_px = Vec::with_capacity((size * size * 4) as usize);
    let mut rough_px = Vec::with_capacity((size * size * 4) as usize);
    let mut ao_px = Vec::with_capacity((size * size * 4) as usize);
    let mut height_vals = Vec::with_capacity((size * size) as usize);
    let mut h_min = f32::INFINITY;
    let mut h_max = f32::NEG_INFINITY;
    for s in samples.iter().flatten() {
        h_min = h_min.min(s.height);
        h_max = h_max.max(s.height);
    }
    if !h_min.is_finite() || (h_max - h_min).abs() < 1e-6 {
        h_min = -0.01;
        h_max = 0.01;
    }

    for &owner in &owners {
        if let Some(s) = samples.get(owner as usize).copied().flatten() {
            colour_px.extend([
                encode(s.colour[0]),
                encode(s.colour[1]),
                encode(s.colour[2]),
                255,
            ]);
            let perturbed = normalize(add(s.base_n, s.world_delta));
            let tx = dot(s.tan_t, perturbed).clamp(-1.0, 1.0);
            let ty = dot(s.tan_b, perturbed).clamp(-1.0, 1.0);
            let tz = dot(s.base_n, perturbed).clamp(0.05, 1.0);
            let nlen = (tx * tx + ty * ty + tz * tz).sqrt().max(1e-6);
            normal_px.extend([
                byte(0.5 * (tx / nlen + 1.0)),
                byte(0.5 * (ty / nlen + 1.0)),
                byte(0.5 * (tz / nlen + 1.0)),
                255,
            ]);
            let r_byte = byte(s.rough);
            rough_px.extend([255, r_byte, 0, 255]);
            let ao_b = byte(s.ao);
            ao_px.extend([ao_b, ao_b, ao_b, 255]);
            let hn = ((s.height - h_min) / (h_max - h_min).max(1e-6)).clamp(0.0, 1.0);
            height_vals.push(1 + (65534.0 * hn).round() as u16);
        } else {
            colour_px.extend([0, 0, 0, 0]);
            normal_px.extend([128, 128, 255, 255]);
            rough_px.extend([255, byte(options.default_roughness), 0, 255]);
            ao_px.extend([255, 255, 255, 255]);
            height_vals.push(0);
        }
    }

    save(&maps_dir.join("colour.png"), &png([size; 2], &colour_px)?)?;
    save(&maps_dir.join("normal.png"), &png([size; 2], &normal_px)?)?;
    save(&maps_dir.join("roughness.png"), &png([size; 2], &rough_px)?)?;
    save(&maps_dir.join("ao.png"), &png([size; 2], &ao_px)?)?;
    let h_bytes: Vec<u8> = height_vals.iter().flat_map(|v| v.to_be_bytes()).collect();
    save(&maps_dir.join("height.png"), &depth_png(size, &h_bytes)?)?;

    let mut out_mesh = mesh.clone();
    out_mesh.pictures.clear();
    for corner in &mut out_mesh.corners {
        corner.colour = [1.0; 4];
    }
    let p_col = add_picture(&mut out_mesh, "colour", size, colour_px);
    let p_nrm = add_picture(&mut out_mesh, "normal", size, normal_px);
    let p_ao = add_picture(&mut out_mesh, "ao", size, ao_px);
    let p_rgh = add_picture(&mut out_mesh, "roughness", size, rough_px);
    for material in &mut out_mesh.materials {
        *material = Material {
            name: std::mem::take(&mut material.name),
            colour_picture: Some(p_col),
            normal_picture: Some((p_nrm, 1.0)),
            occlusion_picture: Some((p_ao, 1.0)),
            rough_picture: Some(p_rgh),
            rough: 1.0,
            metal: 0.0,
            ..Material::default()
        };
    }

    // Step 6: Optional fine-shape geometric displacement where projected height is strong.
    let mut max_disp_mm = 0.0_f32;
    if options.displace_mm > 0.0 {
        max_disp_mm = displace_mesh_by_height(
            &mut out_mesh,
            &height_vals,
            size,
            options.displace_mm * 0.001,
        );
    }

    let report = ViewMapsReport {
        atlas_size: size,
        covered_texels,
        projected_texels,
        filled_texels,
        outline_agreements: agreements,
        ao_radius_m: ao_radius,
        height_range_m: [h_min * 0.01, h_max * 0.01],
        max_displacement_mm: max_disp_mm,
        delighted: options.delight,
        hf_radius_px: options.hf_radius_px,
    };
    let meta = json!({
        "schema": "rendom.model.view-maps/1",
        "report": report,
    });
    save(
        &maps_dir.join("maps.json"),
        serde_json::to_vec_pretty(&meta).unwrap_or_default().as_slice(),
    )?;
    Ok((out_mesh, report))
}

/// Push real geometry smoothly along welded vertex normals where the 16-bit height
/// map is strong (muzzle, paws, fur clumps), preserving closed manifold topology.
fn displace_mesh_by_height(
    mesh: &mut Mesh,
    height_u16: &[u16],
    size: u32,
    max_amp_m: f32,
) -> f32 {
    let orig = mesh.clone();
    // Group seam-split UV corners that share the same 3D position so the mesh stays closed!
    let mut groups: BTreeMap<[u32; 3], Vec<usize>> = BTreeMap::new();
    for (i, c) in mesh.corners.iter().enumerate() {
        let key = c.place.map(|v| if v == 0.0 { 0 } else { v.to_bits() });
        groups.entry(key).or_default().push(i);
    }
    let mut max_moved = 0.0_f32;
    for indices in groups.values() {
        let mut h_sum = 0.0_f32;
        let mut n_sum = [0.0_f32; 3];
        let mut cnt = 0.0_f32;
        for &i in indices {
            let c = mesh.corners[i];
            let u = (c.uv[0] * size as f32).clamp(0.0, (size - 1) as f32) as usize;
            let v = (c.uv[1] * size as f32).clamp(0.0, (size - 1) as f32) as usize;
            let raw = height_u16[v * size as usize + u];
            if raw > 0 {
                let centered = (f32::from(raw - 1) / 65534.0) * 2.0 - 1.0;
                // Only push where height magnitude is strong (deadzone around 0).
                let mag = (centered.abs() - 0.18).max(0.0) / 0.82;
                h_sum += centered.signum() * mag;
                cnt += 1.0;
            }
            n_sum = add(n_sum, c.normal);
        }
        if cnt <= 0.0 || dot(n_sum, n_sum) <= 1e-12 {
            continue;
        }
        let disp = (h_sum / cnt).clamp(-1.0, 1.0) * max_amp_m;
        let dir = normalize(n_sum);
        max_moved = max_moved.max(disp.abs() * 1000.0);
        for &i in indices {
            mesh.corners[i].place = add(mesh.corners[i].place, scale(dir, disp));
        }
    }
    // Recompute bounds and smooth normals; roll back if any degenerate face arose.
    if !shape(mesh).closed {
        *mesh = orig;
        return 0.0;
    }
    let mut low = [f32::INFINITY; 3];
    let mut high = [f32::NEG_INFINITY; 3];
    for c in &mesh.corners {
        for k in 0..3 {
            low[k] = low[k].min(c.place[k]);
            high[k] = high[k].max(c.place[k]);
        }
    }
    mesh.bounds = [low, high];
    max_moved
}

fn geometry_ao(tree: &TriMesh, point: Vector, n_arr: Vec3, radius: f32) -> f32 {
    const RAYS: u32 = 12;
    let n = Vector::from_array(n_arr);
    let along = (if n.z.abs() < 0.85 {
        Vector::Z
    } else {
        Vector::X
    })
    .cross(n)
    .normalize();
    let across = n.cross(along);
    let mut visible = 0u32;
    for i in 0..RAYS {
        let h = (i as f32 + 0.5) / RAYS as f32;
        let angle = i as f32 * 2.3999631;
        let (sin, cos) = angle.sin_cos();
        let direction = (along * cos + across * sin) * h.sqrt() + n * (1.0 - h).sqrt();
        let ray = Ray::new(point + n * (radius * 0.001), direction);
        visible += u32::from(tree.cast_local_ray(&ray, radius, false).is_none());
    }
    visible as f32 / RAYS as f32
}

/// Render a 2x2 diagnostic sheet under 15-degree raking light from Left, Right,
/// Top, and Bottom to verify normal-map direction and relief polarity.
pub fn raking_light_sheet(
    mesh: &Mesh,
    camera_name: &str,
    panel_size: u32,
    out_path: &Path,
) -> Result<(), Error> {
    let [across, down, toward] = camera_axes(camera_name)?;
    let up = scale(down, -1.0);
    let view = View::new(mesh, [across, down, toward], panel_size);
    let samples = raster_view(mesh, view);
    let s = panel_size as usize;
    let mut mat_for_face = vec![0usize; mesh.triangles.len()];
    for part in &mesh.parts {
        let start = part.first as usize;
        let end = (start + part.count as usize).min(mesh.triangles.len());
        mat_for_face[start..end].fill(part.material as usize);
    }

    // Four grazing light directions in camera basis (elevation 18 deg from surface).
    let dirs = [
        normalize(add(scale(across, -0.94), scale(toward, 0.34))), // Left
        normalize(add(scale(across, 0.94), scale(toward, 0.34))),  // Right
        normalize(add(scale(up, 0.94), scale(toward, 0.34))),      // Top
        normalize(add(scale(up, -0.94), scale(toward, 0.34))),     // Bottom
    ];
    let full_w = s * 2;
    let full_h = s * 2;
    let mut pixels = vec![0u8; full_w * full_h * 4];
    for (qi, &ldir) in dirs.iter().enumerate() {
        let ox = (qi % 2) * s;
        let oy = (qi / 2) * s;
        for y in 0..s {
            for x in 0..s {
                let sample = samples[y * s + x];
                let dst = 4 * ((oy + y) * full_w + (ox + x));
                if sample.face == EMPTY {
                    pixels[dst..dst + 4].copy_from_slice(&[22, 26, 32, 255]);
                    continue;
                }
                let c = corners(mesh, sample.face);
                let mut n = normal(c, sample.bary);
                let uv = std::array::from_fn(|k| dot(c.map(|v| v.uv[k]), sample.bary));
                let mat = &mesh.materials[mat_for_face[sample.face as usize]];
                if let Some((np, strength)) = mat.normal_picture {
                    let map = source_picture(&mesh.pictures[np.picture as usize], np, uv, true)
                        .map(|v| 2.0 * v - 1.0);
                    let (t, b) = tangent(c, n);
                    n = normalize(add(
                        scale(n, map[2]),
                        add(scale(t, strength * map[0]), scale(b, strength * map[1])),
                    ));
                }
                let ao = mat.occlusion_picture.map_or(1.0, |(ap, st)| {
                    let v = source_picture(&mesh.pictures[ap.picture as usize], ap, uv, true)[0];
                    1.0 - st * (1.0 - v)
                });
                let base_col = mat.colour_picture.map_or([0.65, 0.65, 0.65], |cp| {
                    source_picture(&mesh.pictures[cp.picture as usize], cp, uv, false)
                });
                let ndotl = dot(n, ldir).max(0.0);
                let half_v = normalize(add(ldir, toward));
                let rough = mat.rough_picture.map_or(mat.rough, |rp| {
                    source_picture(&mesh.pictures[rp.picture as usize], rp, uv, true)[1] * mat.rough
                });
                let spec_pow = (2.0 / (rough * rough).max(0.04) - 2.0).clamp(2.0, 64.0);
                let spec = dot(n, half_v).max(0.0).powf(spec_pow) * (1.0 - rough) * 0.25;
                let lit = |ch: usize| {
                    (base_col[ch] * (0.08 * ao + 0.92 * ndotl * (0.35 + 0.65 * ao)) + spec)
                        .clamp(0.0, 1.0)
                };
                pixels[dst..dst + 4].copy_from_slice(&[
                    encode(lit(0)),
                    encode(lit(1)),
                    encode(lit(2)),
                    255,
                ]);
            }
        }
    }
    save(out_path, &png([full_w as u32, full_h as u32], &pixels)?)
}
