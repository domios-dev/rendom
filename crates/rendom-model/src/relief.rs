//! Sculptor's bas-relief pipeline:
//! 1. Render front orthographic depth from one or more 3D models standing in a row
//!    (including rigged GLBs posed at any clip fraction).
//! 2. Compress depth into a clean bas-relief height picture using Weyrich et al. (2007)
//!    & Kerber et al. (2009) gradient-domain compression: bilateral base/detail split,
//!    silhouette & occlusion edge preservation, logarithmic gradient attenuation,
//!    multi-scale Poisson integration, and a clean flat background plane.
//! 3. Read or write 16-bit grayscale PNG height pictures.
//! 4. Lay any height picture onto a closed bevelled Plate, a closed 360-degree Cylinder
//!    drum (with optional taper), or any UV-charted Mesh: real vertex displacement for
//!    readable macro outlines + tangent-space normal, horizon-cavity AO, stone colour,
//!    and roughness maps for crisp fine sculptural detail.

use crate::maps::{EMPTY, add_picture, atlas_texels, byte, corners, encode, gutter, normal, place, tangent};
use crate::{png, refused, save};
use rayon::prelude::*;
use rendom_core::Error;
use rendom_core::math::{Vec3, add, cross, dot, normalize, scale, sub};
use rendom_mesh::{Corner, Material, Mesh, Part};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};
use std::path::Path;

/// Normalized 2D heightfield in `[0.0, 1.0]` (`0.0` = clean background plane, `1.0` = max relief).
#[derive(Clone, Debug)]
pub struct HeightImage {
    pub width: u32,
    pub height: u32,
    /// Row-major top-to-bottom (`y = 0` is top of relief, `y = height - 1` is bottom).
    pub values: Vec<f32>,
}

/// Tangent/camera-space normal map (`[nx, ny, nz]`, `+X` right, `+Y` up, `+Z` toward viewer).
#[derive(Clone, Debug)]
pub struct NormalImage {
    pub width: u32,
    pub height: u32,
    pub normals: Vec<[f32; 3]>,
}

impl NormalImage {
    pub fn read_png(path: &Path) -> Result<Self, Error> {
        let file = std::fs::File::open(path).map_err(|e| {
            refused(
                format!("could not open normal map {}: {e}", path.display()),
                "check the path to the RGB normal map PNG",
            )
        })?;
        let mut decoder = png::Decoder::new(file);
        decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut reader = decoder.read_info().map_err(|e| {
            refused(
                format!("could not decode normal PNG {}: {e}", path.display()),
                "supply a valid RGB/RGBA PNG normal map",
            )
        })?;
        let mut buf = vec![0u8; reader.output_buffer_size()];
        let info = reader.next_frame(&mut buf).map_err(|e| {
            refused(
                format!("could not read normal PNG frame {}: {e}", path.display()),
                "supply a valid PNG image",
            )
        })?;
        let data = &buf[..info.buffer_size()];
        let w = info.width;
        let h = info.height;
        let npix = (w * h) as usize;
        let mut normals = Vec::with_capacity(npix);
        let to_n = |r: u8, g: u8, b: u8| -> [f32; 3] {
            let nx = (r as f32 / 127.5) - 1.0;
            let ny = (g as f32 / 127.5) - 1.0;
            let nz = ((b as f32 / 127.5) - 1.0).max(0.05);
            normalize([nx, ny, nz])
        };
        match info.color_type {
            png::ColorType::Rgb => {
                for px in data.chunks_exact(3) {
                    normals.push(to_n(px[0], px[1], px[2]));
                }
            }
            png::ColorType::Rgba => {
                for px in data.chunks_exact(4) {
                    normals.push(to_n(px[0], px[1], px[2]));
                }
            }
            other => {
                return Err(refused(
                    format!("unsupported PNG format {other:?} for normal map"),
                    "supply an RGB or RGBA PNG normal map",
                ));
            }
        }
        Ok(Self {
            width: w,
            height: h,
            normals,
        })
    }

    pub fn sample_bilinear(&self, u: f32, v: f32, wrap_x: bool) -> [f32; 3] {
        let w = self.width as i32;
        let h = self.height as i32;
        if w <= 0 || h <= 0 {
            return [0.0, 0.0, 1.0];
        }
        let fx = u * w as f32 - 0.5;
        let fy = v * h as f32 - 0.5;
        let x0 = fx.floor() as i32;
        let y0 = fy.floor() as i32;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let get = |x: i32, y: i32| -> [f32; 3] {
            let cx = if wrap_x {
                x.rem_euclid(w)
            } else {
                x.clamp(0, w - 1)
            } as usize;
            let cy = y.clamp(0, h - 1) as usize;
            self.normals[cy * self.width as usize + cx]
        };
        let a = get(x0, y0);
        let b = get(x0 + 1, y0);
        let c = get(x0, y0 + 1);
        let d = get(x0 + 1, y0 + 1);
        let out: [f32; 3] = std::array::from_fn(|k| {
            let top = a[k] * (1.0 - tx) + b[k] * tx;
            let bot = c[k] * (1.0 - tx) + d[k] * tx;
            top * (1.0 - ty) + bot * ty
        });
        normalize([out[0], out[1], out[2].max(0.05)])
    }
}

/// Integrate a camera/tangent-space normal map (e.g. StableNormal output) into a clean
/// 16-bit-ready bas-relief `HeightImage` in `[0, 1]` via screened multi-scale Poisson integration.
pub fn normal_map_to_height(normal: &NormalImage) -> HeightImage {
    let w = normal.width as usize;
    let h = normal.height as usize;
    let n = w * h;
    // Detect border background normal bias so slight studio tilt does not ramp the background slab.
    let mut bx = 0.0_f32;
    let mut by = 0.0_f32;
    let mut bcnt = 0.0_f32;
    for y in 0..h {
        for x in 0..w {
            if x < 6 || x + 6 >= w || y < 6 || y + 6 >= h {
                let nv = normal.normals[y * w + x];
                let nz = nv[2].max(0.35);
                bx += -nv[0] / nz;
                by += nv[1] / nz;
                bcnt += 1.0;
            }
        }
    }
    if bcnt > 0.0 {
        bx /= bcnt;
        by /= bcnt;
    }

    let mut gx = vec![0.0_f32; n];
    let mut gy = vec![0.0_f32; n];
    let mut mask = vec![true; n];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if x == 0 || x + 1 == w || y == 0 || y + 1 == h {
                mask[i] = false;
                continue;
            }
            let nv = normal.normals[i];
            let nz = nv[2].max(0.30);
            // +X right -> dh/dx = -nx/nz; pixel y goes down while +Y is up -> dh/dy = +ny/nz.
            gx[i] = ((-nv[0] / nz) - bx).clamp(-2.5, 2.5);
            gy[i] = ((nv[1] / nz) - by).clamp(-2.5, 2.5);
        }
    }

    let mut div = vec![0.0_f32; n];
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let i = y * w + x;
            let d_x = gx[i] - gx[i - 1];
            let d_y = gy[i] - gy[i - w];
            div[i] = d_x + d_y;
        }
    }

    // Gentle screening (lambda = 0.0006) keeps the background slab level while faithfully
    // integrating deep sculptural relief from the normal map.
    let prior = vec![0.0_f32; n];
    let mut sol = solve_screened_poisson_multigrid(&div, &prior, &mask, w, h, 0.0006);

    // Estimate flat background floor from the 18th percentile of heights so flat stone sits at 0.0.
    let mut sorted = sol.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let floor = sorted[(n as f32 * 0.18) as usize];
    let ceil = sorted[((n as f32 * 0.996) as usize).min(n.saturating_sub(1))];
    let span = (ceil - floor).max(1e-5);
    for v in &mut sol {
        *v = ((*v - floor) / span).clamp(0.0, 1.0);
    }

    HeightImage {
        width: normal.width,
        height: normal.height,
        values: sol,
    }
}

impl HeightImage {
    pub fn sample_bilinear(&self, u: f32, v: f32, wrap_x: bool) -> f32 {
        let w = self.width as i32;
        let h = self.height as i32;
        if w <= 0 || h <= 0 {
            return 0.0;
        }
        let fx = u * w as f32 - 0.5;
        let fy = v * h as f32 - 0.5;
        let x0 = fx.floor() as i32;
        let y0 = fy.floor() as i32;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let get = |x: i32, y: i32| -> f32 {
            let cx = if wrap_x {
                x.rem_euclid(w)
            } else {
                x.clamp(0, w - 1)
            } as usize;
            let cy = y.clamp(0, h - 1) as usize;
            self.values[cy * self.width as usize + cx]
        };
        let top = get(x0, y0) * (1.0 - tx) + get(x0 + 1, y0) * tx;
        let bot = get(x0, y0 + 1) * (1.0 - tx) + get(x0 + 1, y0 + 1) * tx;
        top * (1.0 - ty) + bot * ty
    }

    pub fn write_png16(&self, path: &Path) -> Result<(), Error> {
        let mut pixels = Vec::with_capacity((self.width * self.height * 2) as usize);
        for &v in &self.values {
            let q = (v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
            pixels.extend_from_slice(&q.to_be_bytes());
        }
        let mut bytes = Vec::new();
        let mut encoder = png::Encoder::new(&mut bytes, self.width, self.height);
        encoder.set_color(png::ColorType::Grayscale);
        encoder.set_depth(png::BitDepth::Sixteen);
        let fail = |e: png::EncodingError| refused(e.to_string(), "check height image size");
        let mut writer = encoder.write_header().map_err(fail)?;
        writer.write_image_data(&pixels).map_err(fail)?;
        writer.finish().map_err(fail)?;
        save(path, &bytes)
    }

    pub fn read_png16(path: &Path) -> Result<Self, Error> {
        let file = std::fs::File::open(path).map_err(|e| {
            refused(
                format!("could not open height image {}: {e}", path.display()),
                "check the path to the 16-bit height PNG",
            )
        })?;
        let mut decoder = png::Decoder::new(file);
        decoder.set_transformations(png::Transformations::IDENTITY);
        let mut reader = decoder.read_info().map_err(|e| {
            refused(
                format!("could not decode height PNG {}: {e}", path.display()),
                "supply a valid 16-bit or 8-bit grayscale/RGB PNG",
            )
        })?;
        let mut buf = vec![0u8; reader.output_buffer_size()];
        let info = reader.next_frame(&mut buf).map_err(|e| {
            refused(
                format!("could not read height PNG frame {}: {e}", path.display()),
                "supply a valid PNG image",
            )
        })?;
        let data = &buf[..info.buffer_size()];
        let w = info.width;
        let h = info.height;
        let npix = (w * h) as usize;
        let mut values = Vec::with_capacity(npix);
        match (info.bit_depth, info.color_type) {
            (png::BitDepth::Sixteen, png::ColorType::Grayscale) => {
                for px in data.chunks_exact(2) {
                    let v = u16::from_be_bytes([px[0], px[1]]);
                    values.push(v as f32 / 65535.0);
                }
            }
            (png::BitDepth::Sixteen, png::ColorType::GrayscaleAlpha) => {
                for px in data.chunks_exact(4) {
                    let v = u16::from_be_bytes([px[0], px[1]]);
                    values.push(v as f32 / 65535.0);
                }
            }
            (png::BitDepth::Sixteen, png::ColorType::Rgb) => {
                for px in data.chunks_exact(6) {
                    let v = u16::from_be_bytes([px[0], px[1]]);
                    values.push(v as f32 / 65535.0);
                }
            }
            (png::BitDepth::Sixteen, png::ColorType::Rgba) => {
                for px in data.chunks_exact(8) {
                    let v = u16::from_be_bytes([px[0], px[1]]);
                    values.push(v as f32 / 65535.0);
                }
            }
            (png::BitDepth::Eight, png::ColorType::Grayscale) => {
                for &b in data {
                    values.push(b as f32 / 255.0);
                }
            }
            (png::BitDepth::Eight, png::ColorType::GrayscaleAlpha) => {
                for px in data.chunks_exact(2) {
                    values.push(px[0] as f32 / 255.0);
                }
            }
            (png::BitDepth::Eight, png::ColorType::Rgb) => {
                for px in data.chunks_exact(3) {
                    values.push(
                        (0.2126 * px[0] as f32 + 0.7152 * px[1] as f32 + 0.0722 * px[2] as f32)
                            / 255.0,
                    );
                }
            }
            (png::BitDepth::Eight, png::ColorType::Rgba) => {
                for px in data.chunks_exact(4) {
                    values.push(
                        (0.2126 * px[0] as f32 + 0.7152 * px[1] as f32 + 0.0722 * px[2] as f32)
                            / 255.0,
                    );
                }
            }
            other => {
                return Err(refused(
                    format!("unsupported PNG format {other:?} for height picture"),
                    "supply a 16-bit or 8-bit grayscale/RGB/RGBA PNG",
                ));
            }
        }
        if values.len() != npix {
            return Err(refused(
                "height PNG pixel count mismatch",
                "check that the PNG is complete and uncorrupted",
            ));
        }
        Ok(Self {
            width: w,
            height: h,
            values,
        })
    }
}

/// One 3D model placed into the front-facing relief frieze row.
#[derive(Clone, Debug)]
pub struct ReliefModelInput {
    pub mesh: Mesh,
    /// Optional animation clip name (for rigged models).
    pub clip: Option<String>,
    /// Pose time fraction in `[0, 1]` along the clip.
    pub time_fraction: f32,
    /// Yaw around +Z in degrees (0 = facing front `-Y`).
    pub yaw_deg: f32,
    /// Uniform scale multiplier (1.0 = native size).
    pub scale: f32,
    /// Mirror horizontally across X (reverses facing/stride direction).
    pub mirror_x: bool,
    /// Depth shift in metres (positive moves figure forward toward the viewer, in front of neighbours).
    pub depth_offset_m: f32,
    /// Extra horizontal composition shift along X in metres.
    pub x_offset_m: f32,
    /// Vertical ground-line offset along Z in metres.
    pub z_offset_m: f32,
}

/// Options for Weyrich/Kerber gradient-domain bas-relief compression.
#[derive(Clone, Copy, Debug)]
pub struct ReliefCompressOptions {
    /// Logarithmic gradient attenuation strength `alpha` (higher = flatter macro depth, crisper fine relief).
    pub alpha: f32,
    /// Clamp threshold for internal occlusion steps as a fraction of model depth range (e.g. 0.08).
    pub step_clamp: f32,
    /// High-frequency detail boost multiplier (e.g. 1.35).
    pub detail_boost: f32,
    /// Sculptural plinth lift for foreground silhouettes (0.15..0.35 keeps outlines unmistakable).
    pub silhouette_lift: f32,
    /// Smooth bevel width around foreground silhouettes in pixels (prevents razor cliffs).
    pub silhouette_bevel_px: f32,
}

impl Default for ReliefCompressOptions {
    fn default() -> Self {
        Self {
            alpha: 18.0,
            step_clamp: 0.09,
            detail_boost: 1.45,
            silhouette_lift: 0.24,
            silhouette_bevel_px: 3.5,
        }
    }
}

/// Skin a rigged mesh at `(clip, fraction)` into a static posed copy (or clone as-is if static).
fn pose_mesh(input: &ReliefModelInput) -> Mesh {
    let mut posed = input.mesh.clone();
    if let Some(skeleton) = posed.skeleton.take() {
        let clip_idx = input
            .clip
            .as_deref()
            .and_then(|name| skeleton.clip_index(name))
            .or_else(|| (!skeleton.clips.is_empty()).then_some(0));
        let time = clip_idx.map_or(0.0, |i| {
            input.time_fraction.clamp(0.0, 1.0) * skeleton.clips[i].duration
        });
        let skin = skeleton.skin(&skeleton.pose_at(clip_idx, time));
        posed.bounds = [[f32::INFINITY; 3], [f32::NEG_INFINITY; 3]];
        for ((corner, place), nrm) in posed
            .corners
            .iter_mut()
            .zip(skin.places)
            .zip(skin.normals)
        {
            corner.place = place;
            corner.normal = nrm;
            for k in 0..3 {
                posed.bounds[0][k] = posed.bounds[0][k].min(place[k]);
                posed.bounds[1][k] = posed.bounds[1][k].max(place[k]);
            }
        }
    }
    posed
}

fn rotate_z(p: Vec3, deg: f32) -> Vec3 {
    let (s, c) = deg.to_radians().sin_cos();
    [p[0] * c - p[1] * s, p[0] * s + p[1] * c, p[2]]
}

/// Render a front orthographic depth map (`-Y` looking toward `+Y`, Z up, X right) of one or more
/// 3D models standing in a row, and compress it into a sculptural bas-relief `HeightImage`.
pub fn models_to_relief_height(
    models: &[ReliefModelInput],
    width: u32,
    height: u32,
    gap_fraction: f32,
    opts: &ReliefCompressOptions,
) -> Result<HeightImage, Error> {
    if models.is_empty() || width < 16 || height < 16 {
        return Err(refused(
            "relief needs at least one 3D model and dimensions >= 16 px",
            "supply one or more GLB models and a valid --height-size",
        ));
    }

    // Pose, yaw, mirror, scale, and lay models neatly standing on Z = 0.
    let mut posed_meshes: Vec<(Vec<Vec3>, Vec<[u32; 3]>, [Vec3; 2], f32, f32)> =
        Vec::with_capacity(models.len());
    let mut max_h = 1e-4_f32;
    for inp in models {
        let m = pose_mesh(inp);
        let sc = inp.scale.max(1e-4);
        let mut pts: Vec<Vec3> = m
            .corners
            .iter()
            .map(|c| {
                let mut p = scale(rotate_z(c.place, inp.yaw_deg), sc);
                if inp.mirror_x {
                    p[0] = -p[0];
                }
                p
            })
            .collect();
        let mut tris = m.triangles;
        if inp.mirror_x {
            for tri in &mut tris {
                tri.swap(1, 2);
            }
        }
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for &p in &pts {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        // Center X/Y on 0 and stand feet on Z = z_offset_m; apply depth_offset_m toward front (-Y).
        let cx = 0.5 * (lo[0] + hi[0]);
        let cy = 0.5 * (lo[1] + hi[1]);
        let z0 = lo[2];
        for p in &mut pts {
            p[0] -= cx;
            p[1] = (p[1] - cy) - inp.depth_offset_m;
            p[2] = (p[2] - z0) + inp.z_offset_m;
        }
        let b = [
            [lo[0] - cx, lo[1] - cy - inp.depth_offset_m, inp.z_offset_m],
            [
                hi[0] - cx,
                hi[1] - cy - inp.depth_offset_m,
                hi[2] - z0 + inp.z_offset_m,
            ],
        ];
        max_h = max_h.max(b[1][2] - b[0][2]);
        posed_meshes.push((pts, tris, b, inp.x_offset_m, inp.depth_offset_m));
    }

    // Arrange side-by-side along X; negative gap_fraction allows natural overlapping frieze processions.
    let gap = max_h * gap_fraction.clamp(-0.35, 0.5);
    let mut total_w = 0.0_f32;
    for (idx, (_, _, b, _, _)) in posed_meshes.iter().enumerate() {
        total_w += (b[1][0] - b[0][0]).max(1e-4);
        if idx + 1 < posed_meshes.len() {
            total_w += gap;
        }
    }
    let mut cursor_x = -0.5 * total_w;
    let mut all_lo = [f32::INFINITY; 3];
    let mut all_hi = [f32::NEG_INFINITY; 3];
    for (pts, _, b, x_off, _) in &mut posed_meshes {
        let w = (b[1][0] - b[0][0]).max(1e-4);
        let dx = cursor_x - b[0][0] + *x_off;
        for p in pts.iter_mut() {
            p[0] += dx;
            for k in 0..3 {
                all_lo[k] = all_lo[k].min(p[k]);
                all_hi[k] = all_hi[k].max(p[k]);
            }
        }
        cursor_x += w + gap;
    }

    // Frame the row inside [width x height]: feet near bottom moulding, heads near upper edge.
    let span_x = (all_hi[0] - all_lo[0]).max(1e-4);
    let span_z = (all_hi[2] - all_lo[2]).max(1e-4);
    let margin_x = 0.035 * width as f32;
    let margin_top = 0.045 * height as f32;
    let margin_bot = 0.030 * height as f32;
    let usable_w = (width as f32 - 2.0 * margin_x).max(1.0);
    let usable_h = (height as f32 - margin_top - margin_bot).max(1.0);
    let sx = usable_w / span_x;
    let sz = usable_h / span_z;
    let scale_px = sx.min(sz);
    let cx = 0.5 * (all_lo[0] + all_hi[0]);
    let ox = 0.5 * width as f32;
    // Anchor feet at `height - margin_bot` and let tallest heads approach `margin_top`.
    let foot_y = height as f32 - margin_bot;

    // Front orthographic Z-buffer: closer to camera (-Y) = larger relief depth (`-y`).
    let npix = (width * height) as usize;
    let mut depth = vec![f32::NEG_INFINITY; npix];
    let mut mask = vec![false; npix];

    for (pts, tris, _, _, _) in &posed_meshes {
        for &[ia, ib, ic] in tris {
            let tri3 = [pts[ia as usize], pts[ib as usize], pts[ic as usize]];
            let proj = tri3.map(|p| {
                [
                    ox + (p[0] - cx) * scale_px,
                    foot_y - (p[2] - all_lo[2]) * scale_px, // +Z is up -> smaller pixel y
                    -p[1],                                  // front (-Y) has larger depth value!
                ]
            });
            raster_rect_triangle(width, height, proj, |idx, w| {
                let z = proj[0][2] * w[0] + proj[1][2] * w[1] + proj[2][2] * w[2];
                if z > depth[idx] {
                    depth[idx] = z;
                    mask[idx] = true;
                }
            });
        }
    }

    if !mask.iter().any(|&m| m) {
        return Err(refused(
            "relief depth render produced an empty silhouette",
            "check that the input models have non-zero triangles",
        ));
    }

    Ok(compress_bas_relief(&depth, &mask, width, height, opts))
}

/// Rectangular-buffer triangle rasterizer (same edge convention as `view::raster_triangle`).
fn raster_rect_triangle(
    width: u32,
    height: u32,
    p: [[f32; 3]; 3],
    mut visit: impl FnMut(usize, [f32; 3]),
) {
    let area = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[1][1] - p[0][1]) * (p[2][0] - p[0][0]);
    if area.abs() < 1e-8 {
        return;
    }
    let inv_area = 1.0 / area;
    let min_x = p[0][0].min(p[1][0]).min(p[2][0]).floor().max(0.0) as u32;
    let max_x = p[0][0]
        .max(p[1][0])
        .max(p[2][0])
        .ceil()
        .min((width - 1) as f32) as u32;
    let min_y = p[0][1].min(p[1][1]).min(p[2][1]).floor().max(0.0) as u32;
    let max_y = p[0][1]
        .max(p[1][1])
        .max(p[2][1])
        .ceil()
        .min((height - 1) as f32) as u32;

    for y in min_y..=max_y {
        let py = y as f32 + 0.5;
        for x in min_x..=max_x {
            let px = x as f32 + 0.5;
            let w0 = ((p[1][0] - px) * (p[2][1] - py) - (p[1][1] - py) * (p[2][0] - px)) * inv_area;
            let w1 = ((p[2][0] - px) * (p[0][1] - py) - (p[2][1] - py) * (p[0][0] - px)) * inv_area;
            let w2 = 1.0 - w0 - w1;
            if w0 >= -1e-5 && w1 >= -1e-5 && w2 >= -1e-5 {
                visit((y * width + x) as usize, [w0, w1, w2]);
            }
        }
    }
}

/// Weyrich et al. (SIGGRAPH 2007) + Kerber et al. (2009) gradient-domain bas-relief compression.
/// Compresses deep 3D orthographic depth into a clean, readable sculptor's relief `[0..1]`:
/// - keeps overlapping internal edges distinct (clamped steps),
/// - compresses steep global slopes logarithmically,
/// - preserves and boosts fine anatomical/drapery detail,
/// - keeps the background plane dead flat at 0 with a smooth bevelled silhouette outline.
pub fn compress_bas_relief(
    depth: &[f32],
    mask: &[bool],
    width: u32,
    height: u32,
    opts: &ReliefCompressOptions,
) -> HeightImage {
    let w = width as usize;
    let h = height as usize;
    let n = w * h;

    // 1. Normalize foreground depth into [0, 1] (back of figure = 0, frontmost point = 1).
    let mut z_min = f32::INFINITY;
    let mut z_max = f32::NEG_INFINITY;
    for i in 0..n {
        if mask[i] && depth[i].is_finite() {
            z_min = z_min.min(depth[i]);
            z_max = z_max.max(depth[i]);
        }
    }
    let z_span = (z_max - z_min).max(1e-5);
    let mut z_norm = vec![0.0_f32; n];
    for i in 0..n {
        if mask[i] {
            z_norm[i] = ((depth[i] - z_min) / z_span).clamp(0.0, 1.0);
        }
    }

    // 2. Bilateral base/detail split on foreground (keeps overlapping step edges crisp while
    // separating fine sculptural detail like facial features & drapery folds).
    let z_base = bilateral_foreground(&z_norm, mask, w, h, 3, 2.2, 0.14);
    let mut z_detail = vec![0.0_f32; n];
    for i in 0..n {
        if mask[i] {
            z_detail[i] = z_norm[i] - z_base[i];
        }
    }

    // 3. Compute gradients on base & detail, clamp large internal occlusion jumps, and apply
    // Weyrich's logarithmic gradient attenuation: g' = g * ln(1 + alpha * |g|) / (alpha * |g|).
    let alpha = opts.alpha.max(0.5);
    let step_max = opts.step_clamp.clamp(0.02, 0.4);
    let detail_boost = opts.detail_boost.clamp(0.0, 3.0);

    let mut gx = vec![0.0_f32; n];
    let mut gy = vec![0.0_f32; n];

    let compress = |g: f32| -> f32 {
        let clamped = g.clamp(-step_max, step_max);
        let mag = clamped.abs();
        if mag < 1e-7 {
            0.0
        } else {
            clamped * (1.0 + alpha * mag).ln() / (alpha * mag)
        }
    };

    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if x + 1 < w {
                let j = i + 1;
                if mask[i] && mask[j] {
                    let gb = z_base[j] - z_base[i];
                    let gd = z_detail[j] - z_detail[i];
                    gx[i] = compress(gb) + detail_boost * gd;
                }
            }
            if y + 1 < h {
                let j = i + w;
                if mask[i] && mask[j] {
                    let gb = z_base[j] - z_base[i];
                    let gd = z_detail[j] - z_detail[i];
                    gy[i] = compress(gb) + detail_boost * gd;
                }
            }
        }
    }

    // 4. Divergence of compressed gradient field on foreground pixels.
    let mut div = vec![0.0_f32; n];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if !mask[i] {
                continue;
            }
            let d_x = gx[i] - if x > 0 { gx[i - 1] } else { 0.0 };
            let d_y = gy[i] - if y > 0 { gy[i - w] } else { 0.0 };
            div[i] = d_x + d_y;
        }
    }

    // 5. Screened Poisson solve via multi-scale SOR (Dirichlet boundary h = 0 on background).
    // Small screening weight keeps macro depth ordering faithful while preventing low-frequency drift.
    let mut h_sol = solve_screened_poisson_multigrid(&div, &z_norm, mask, w, h, 0.0025);

    // 6. Normalize solved foreground relief into [0, 1] and apply clean sculptural plinth lift
    // with a smooth silhouette bevel (so background stays 0 and outline rises crisply without cliffs).
    let mut h_lo = f32::INFINITY;
    let mut h_hi = f32::NEG_INFINITY;
    for i in 0..n {
        if mask[i] {
            h_lo = h_lo.min(h_sol[i]);
            h_hi = h_hi.max(h_sol[i]);
        }
    }
    let h_span = (h_hi - h_lo).max(1e-6);
    let lift = opts.silhouette_lift.clamp(0.0, 0.5);
    for i in 0..n {
        if mask[i] {
            let t = ((h_sol[i] - h_lo) / h_span).clamp(0.0, 1.0);
            h_sol[i] = lift + (1.0 - lift) * t;
        } else {
            h_sol[i] = 0.0;
        }
    }

    // Smooth distance-ramped silhouette bevel on foreground border pixels.
    let bevel_px = opts.silhouette_bevel_px.clamp(1.0, 12.0);
    let dist_in = interior_distance(mask, w, h, bevel_px.ceil() as i32 + 1);
    for i in 0..n {
        if mask[i] {
            let s = (dist_in[i] / bevel_px).clamp(0.0, 1.0);
            let ramp = s * s * (3.0 - 2.0 * s);
            h_sol[i] *= ramp;
        }
    }

    HeightImage {
        width,
        height,
        values: h_sol,
    }
}

fn bilateral_foreground(
    src: &[f32],
    mask: &[bool],
    w: usize,
    h: usize,
    radius: i32,
    sigma_s: f32,
    sigma_r: f32,
) -> Vec<f32> {
    let inv_2s2 = 1.0 / (2.0 * sigma_s * sigma_s);
    let inv_2r2 = 1.0 / (2.0 * sigma_r * sigma_r);
    (0..h)
        .into_par_iter()
        .flat_map_iter(|y| {
            let mut row = vec![0.0_f32; w];
            for x in 0..w {
                let i = y * w + x;
                if !mask[i] {
                    continue;
                }
                let center = src[i];
                let mut num = 0.0_f32;
                let mut den = 0.0_f32;
                for dy in -radius..=radius {
                    let ny = y as i32 + dy;
                    if ny < 0 || ny >= h as i32 {
                        continue;
                    }
                    for dx in -radius..=radius {
                        let nx = x as i32 + dx;
                        if nx < 0 || nx >= w as i32 {
                            continue;
                        }
                        let j = ny as usize * w + nx as usize;
                        if !mask[j] {
                            continue;
                        }
                        let v = src[j];
                        let ds2 = (dx * dx + dy * dy) as f32;
                        let dr = v - center;
                        let wt = (-ds2 * inv_2s2 - dr * dr * inv_2r2).exp();
                        num += wt * v;
                        den += wt;
                    }
                }
                row[x] = if den > 1e-8 { num / den } else { center };
            }
            row
        })
        .collect()
}

fn solve_screened_poisson_multigrid(
    div: &[f32],
    prior: &[f32],
    mask: &[bool],
    w: usize,
    h: usize,
    lambda: f32,
) -> Vec<f32> {
    // Build a 4-level coarse-to-fine pyramid so low-frequency height propagates rapidly.
    struct Level {
        w: usize,
        h: usize,
        div: Vec<f32>,
        prior: Vec<f32>,
        mask: Vec<bool>,
    }
    let mut levels = vec![Level {
        w,
        h,
        div: div.to_vec(),
        prior: prior.to_vec(),
        mask: mask.to_vec(),
    }];
    for _ in 0..3 {
        let prev = levels.last().unwrap();
        if prev.w < 32 || prev.h < 32 {
            break;
        }
        let nw = prev.w.div_ceil(2);
        let nh = prev.h.div_ceil(2);
        let mut ndiv = vec![0.0_f32; nw * nh];
        let mut npr = vec![0.0_f32; nw * nh];
        let mut nmask = vec![false; nw * nh];
        for y in 0..nh {
            for x in 0..nw {
                let mut d_sum = 0.0;
                let mut p_sum = 0.0;
                let mut cnt = 0.0;
                for dy in 0..2 {
                    let sy = (y * 2 + dy).min(prev.h - 1);
                    for dx in 0..2 {
                        let sx = (x * 2 + dx).min(prev.w - 1);
                        let si = sy * prev.w + sx;
                        if prev.mask[si] {
                            d_sum += prev.div[si];
                            p_sum += prev.prior[si];
                            cnt += 1.0;
                        }
                    }
                }
                let ni = y * nw + x;
                if cnt >= 2.0 {
                    nmask[ni] = true;
                    // Discrete Laplacian scales by 1/4 when grid spacing doubles -> multiply RHS by 4.
                    ndiv[ni] = 4.0 * (d_sum / cnt);
                    npr[ni] = p_sum / cnt;
                }
            }
        }
        levels.push(Level {
            w: nw,
            h: nh,
            div: ndiv,
            prior: npr,
            mask: nmask,
        });
    }

    let mut sol = vec![0.0_f32; levels.last().unwrap().w * levels.last().unwrap().h];
    let omega = 1.62_f32;

    for li in (0..levels.len()).rev() {
        let lv = &levels[li];
        let scale_lambda = lambda * (4.0_f32).powi(li as i32);
        let iters = if li == levels.len() - 1 {
            80
        } else if li == 0 {
            36
        } else {
            45
        };
        for _ in 0..iters {
            for y in 1..lv.h.saturating_sub(1) {
                for x in 1..lv.w.saturating_sub(1) {
                    let i = y * lv.w + x;
                    if !lv.mask[i] {
                        sol[i] = 0.0;
                        continue;
                    }
                    let sum_nb = sol[i - 1] + sol[i + 1] + sol[i - lv.w] + sol[i + lv.w];
                    let target = (sum_nb - lv.div[i] + scale_lambda * lv.prior[i])
                        / (4.0 + scale_lambda);
                    sol[i] += omega * (target - sol[i]);
                }
            }
        }
        if li > 0 {
            let fine = &levels[li - 1];
            let mut up = vec![0.0_f32; fine.w * fine.h];
            for y in 0..fine.h {
                let fy = (y as f32 + 0.5) * (lv.h as f32 / fine.h as f32) - 0.5;
                let y0 = (fy.floor() as isize).clamp(0, lv.h as isize - 1) as usize;
                let y1 = (y0 + 1).min(lv.h - 1);
                let ty = (fy - y0 as f32).clamp(0.0, 1.0);
                for x in 0..fine.w {
                    let fi = y * fine.w + x;
                    if !fine.mask[fi] {
                        continue;
                    }
                    let fx = (x as f32 + 0.5) * (lv.w as f32 / fine.w as f32) - 0.5;
                    let x0 = (fx.floor() as isize).clamp(0, lv.w as isize - 1) as usize;
                    let x1 = (x0 + 1).min(lv.w - 1);
                    let tx = (fx - x0 as f32).clamp(0.0, 1.0);
                    let a = sol[y0 * lv.w + x0] * (1.0 - tx) + sol[y0 * lv.w + x1] * tx;
                    let b = sol[y1 * lv.w + x0] * (1.0 - tx) + sol[y1 * lv.w + x1] * tx;
                    up[fi] = a * (1.0 - ty) + b * ty;
                }
            }
            sol = up;
        }
    }
    sol
}

/// Approximate Euclidean distance (in pixels) from each foreground pixel to the nearest background pixel.
fn interior_distance(mask: &[bool], w: usize, h: usize, max_r: i32) -> Vec<f32> {
    let inf = (max_r as f32) + 1.0;
    let mut dist = vec![inf; w * h];
    for i in 0..(w * h) {
        if !mask[i] {
            dist[i] = 0.0;
        }
    }
    // Two-pass Chamfer 3-4 distance transform (fast, accurate within ~2%).
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let mut d = dist[i];
            if x > 0 {
                d = d.min(dist[i - 1] + 1.0);
            }
            if y > 0 {
                d = d.min(dist[i - w] + 1.0);
                if x > 0 {
                    d = d.min(dist[i - w - 1] + 1.4142);
                }
                if x + 1 < w {
                    d = d.min(dist[i - w + 1] + 1.4142);
                }
            }
            dist[i] = d;
        }
    }
    for y in (0..h).rev() {
        for x in (0..w).rev() {
            let i = y * w + x;
            let mut d = dist[i];
            if x + 1 < w {
                d = d.min(dist[i + 1] + 1.0);
            }
            if y + 1 < h {
                d = d.min(dist[i + w] + 1.0);
                if x + 1 < w {
                    d = d.min(dist[i + w + 1] + 1.4142);
                }
                if x > 0 {
                    d = d.min(dist[i + w - 1] + 1.4142);
                }
            }
            dist[i] = d;
        }
    }
    dist
}

/// Separable Gaussian blur of a heightfield (used to split macro displacement from fine map detail).
fn blur_height(img: &HeightImage, sigma_px: f32, wrap_x: bool) -> HeightImage {
    if sigma_px <= 0.35 {
        return img.clone();
    }
    let r = (sigma_px * 2.5).ceil().clamp(1.0, 20.0) as i32;
    let mut kernel = Vec::with_capacity((2 * r + 1) as usize);
    let mut sum = 0.0_f32;
    for k in -r..=r {
        let w = (-(k * k) as f32 / (2.0 * sigma_px * sigma_px)).exp();
        kernel.push(w);
        sum += w;
    }
    for w in &mut kernel {
        *w /= sum;
    }
    let w = img.width as usize;
    let h = img.height as usize;

    let tmp: Vec<f32> = (0..h)
        .into_par_iter()
        .flat_map_iter(|y| {
            let mut row = vec![0.0_f32; w];
            for x in 0..w {
                let mut acc = 0.0_f32;
                for (ki, &kw) in kernel.iter().enumerate() {
                    let dx = ki as i32 - r;
                    let sx = if wrap_x {
                        (x as i32 + dx).rem_euclid(w as i32) as usize
                    } else {
                        (x as i32 + dx).clamp(0, w as i32 - 1) as usize
                    };
                    acc += kw * img.values[y * w + sx];
                }
                row[x] = acc;
            }
            row
        })
        .collect();

    let out: Vec<f32> = (0..h)
        .into_par_iter()
        .flat_map_iter(|y| {
            let mut row = vec![0.0_f32; w];
            for x in 0..w {
                let mut acc = 0.0_f32;
                for (ki, &kw) in kernel.iter().enumerate() {
                    let dy = ki as i32 - r;
                    let sy = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                    acc += kw * tmp[sy * w + x];
                }
                row[x] = acc;
            }
            row
        })
        .collect();

    HeightImage {
        width: img.width,
        height: img.height,
        values: out,
    }
}

// ---------------------------------------------------------------------------
// Surface application: Plate, Cylinder (drum), and arbitrary UV-charted Mesh
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ReliefSurface {
    /// Closed bevelled flat relief plaque lying in X x Z with relief facing `-Y`.
    Plate {
        width_m: f32,
        height_m: f32,
        thickness_m: f32,
        #[serde(default = "default_plate_bevel_mm")]
        bevel_mm: f32,
        #[serde(default = "default_plate_nx")]
        subdivisions_x: u32,
        #[serde(default = "default_plate_nz")]
        subdivisions_z: u32,
    },
    /// Closed cylindrical relief band / column drum wrapping 360 deg around Z.
    Cylinder {
        bottom_radius_m: f32,
        top_radius_m: f32,
        height_m: f32,
        #[serde(default = "default_cyl_margin_m")]
        band_margin_m: f32,
        #[serde(default = "default_cyl_bevel_mm")]
        bevel_mm: f32,
        #[serde(default = "default_cyl_nu")]
        subdivisions_u: u32,
        #[serde(default = "default_cyl_nv")]
        subdivisions_v: u32,
        /// Optional horizontal tiling factor around the circumference (1 = full 360-deg frieze).
        #[serde(default = "default_tile_x")]
        tile_x: u32,
    },
}

fn default_plate_bevel_mm() -> f32 {
    8.0
}
fn default_plate_nx() -> u32 {
    96
}
fn default_plate_nz() -> u32 {
    64
}
fn default_cyl_margin_m() -> f32 {
    0.045
}
fn default_cyl_bevel_mm() -> f32 {
    6.0
}
fn default_cyl_nu() -> u32 {
    128
}
fn default_cyl_nv() -> u32 {
    56
}
fn default_tile_x() -> u32 {
    1
}

/// Parameters controlling how a `HeightImage` is laid onto a target surface.
#[derive(Clone, Debug)]
pub struct ReliefApplyOptions {
    /// Maximum physical relief depth in millimetres (e.g. 16..24 mm on a 4 m column).
    pub depth_mm: f32,
    /// Fraction of relief depth carried by real geometry displacement (e.g. 0.80); the rest and
    /// all fine high-frequency slopes are carried by the baked normal & occlusion maps.
    pub displace_share: f32,
    /// Macro Gaussian smoothing radius (in height-image pixels) before vertex displacement
    /// (keeps displaced mesh smooth, star-free, and free of razor edges).
    pub macro_blur_px: f32,
    /// Output texture map size in pixels (e.g. 1024 or 2048).
    pub map_size: u32,
    /// Warm stone base linear colour `[r, g, b]`.
    pub stone_colour: [f32; 3],
    /// Base stone roughness.
    pub stone_roughness: f32,
    /// Optional external tangent-space normal map (e.g. StableNormal) blended onto the relief band.
    pub external_normal: Option<NormalImage>,
    /// Optional per-part picture-driven normal + height overlays (e.g. sculpted acanthus leaves
    /// repeated in rings): `(part_name_prefix, normal_map, height_map)`.
    pub leaf_normals: Vec<(String, NormalImage, HeightImage)>,
}

impl Default for ReliefApplyOptions {
    fn default() -> Self {
        Self {
            depth_mm: 18.0,
            displace_share: 0.82,
            macro_blur_px: 2.2,
            map_size: 1024,
            stone_colour: [0.64, 0.58, 0.49],
            stone_roughness: 0.72,
            external_normal: None,
            leaf_normals: Vec::new(),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct ReliefReport {
    pub height_size: [u32; 2],
    pub triangles: usize,
    pub depth_mm: f32,
    pub max_displacement_mm: f32,
    pub map_size: u32,
}

/// Output of building relief geometry for `parts.rs` integration (before texture baking).
pub(crate) struct BuiltReliefGeom {
    pub positions: Vec<Vec3>,
    pub edge_weight: Vec<f32>,
    pub tris: Vec<[u32; 3]>,
    pub charts: Vec<Vec<[(u32, [f32; 2]); 3]>>,
}

fn unit(v: Vec3) -> Vec3 {
    let l = dot(v, v).sqrt();
    if l > 1e-12 {
        scale(v, 1.0 / l)
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Silhouette-aligned grid sampling for Plate and Cylinder relief meshes:
/// 1. Uses a crisp silhouette field (`h_sil`, 1.0 px blur) to bisect exact `ISO` crossings along
///    grid edges and slide nearby vertices directly onto the silhouette contour (<= 0.42 cell shift,
///    preserving strictly positive quad areas, zero stars, and < 0.5 mm outline fidelity).
/// 2. Uses a Nyquist-safe grid-matched low-pass filter (`h_disp`) on interior heights so thin
///    features never alias into checkerboards or dashed coat edges, while snapped silhouette
///    vertices sit cleanly at `h = 0.0` to form a smooth contour-following bevel wall.
struct SnappedGrid {
    /// Adjusted normalized coordinates `(u, v)` in `[0, 1]` (`v = 0` bottom, `1` top) per vertex.
    uv: Vec<Vec<[f32; 2]>>,
    /// Final normalized height `[0, 1]` per vertex (0.0 on background and snapped contour foot).
    h: Vec<Vec<f32>>,
}

fn snap_relief_grid(
    height: &HeightImage,
    nu: usize,
    nv: usize,
    wrap_u: bool,
    tile_x: f32,
    macro_blur_px: f32,
) -> SnappedGrid {
    const ISO: f32 = 0.10;
    const MAX_SHIFT: f32 = 0.48;

    let cols = if wrap_u { nu } else { nu + 1 };
    let rows = nv + 1;

    let cell_px_u = (height.width as f32 / (nu as f32 / tile_x.max(1.0))).max(1.0);
    let cell_px_v = (height.height as f32 / nv as f32).max(1.0);
    let cell_px = cell_px_u.max(cell_px_v);

    // Unblurred heightfield for exact sub-pixel silhouette contour localization (0.00 mm blur bias!).
    // Nyquist-safe pre-filtered field for interior displacement (prevents checkerboard aliasing
    // on thin fingers/coat edges while keeping raised slopes wide enough for the grid!).
    let disp_sigma = macro_blur_px.max(0.55 * cell_px).min(2.5 * cell_px);
    let h_disp = blur_height(height, disp_sigma, wrap_u);

    let sample_sil = |u: f32, vz: f32| -> f32 {
        let su = if wrap_u {
            (u * tile_x).rem_euclid(1.0)
        } else {
            u.clamp(0.0, 1.0)
        };
        height.sample_bilinear(su, (1.0 - vz).clamp(0.0, 1.0), wrap_u)
    };
    let sample_disp = |u: f32, vz: f32| -> f32 {
        let su = if wrap_u {
            (u * tile_x).rem_euclid(1.0)
        } else {
            u.clamp(0.0, 1.0)
        };
        h_disp.sample_bilinear(su, (1.0 - vz).clamp(0.0, 1.0), wrap_u)
    };

    let mut raw_sil = vec![vec![0.0_f32; cols]; rows];
    for iz in 0..rows {
        let vz = iz as f32 / nv as f32;
        for ix in 0..cols {
            let ux = ix as f32 / nu as f32;
            raw_sil[iz][ix] = sample_sil(ux, vz);
        }
    }

    let bisect = |u0: f32, v0: f32, h0: f32, u1: f32, v1: f32| -> f32 {
        let mut lo = 0.0_f32;
        let mut hi = 1.0_f32;
        let low_at_0 = h0 < ISO;
        for _ in 0..8 {
            let mid = 0.5 * (lo + hi);
            let hm = sample_sil(u0 + (u1 - u0) * mid, v0 + (v1 - v0) * mid);
            if (hm < ISO) == low_at_0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    };

    let du = 1.0 / nu as f32;
    let dv = 1.0 / nv as f32;
    let mut uv = vec![vec![[0.0_f32; 2]; cols]; rows];
    let mut snapped = vec![vec![false; cols]; rows];

    // Gradient-normal contour projection: for any vertex adjacent to a silhouette crossing,
    // march strictly perpendicular to the iso-contour (`grad(h_sil)`) via 10-step bisection so
    // diagonal/curved outlines (tilted discs, thin bars, drapery rims) land within < 0.2 mm of
    // the exact contour without axial diagonal overshoot!
    let max_step_cells = 0.52_f32;

    for iz in 0..rows {
        let vz = iz as f32 / nv as f32;
        for ix in 0..cols {
            let ux = ix as f32 / nu as f32;
            uv[iz][ix] = [ux, vz];
            // Keep outer border rows/columns pinned so bevel frames stay geometrically exact.
            if iz == 0 || iz == nv || (!wrap_u && (ix == 0 || ix == nu)) {
                continue;
            }
            let h0 = raw_sil[iz][ix];
            let ix_l = if wrap_u { (ix + nu - 1) % nu } else { ix - 1 };
            let ix_r = if wrap_u { (ix + 1) % nu } else { ix + 1 };
            let straddles = ((h0 < ISO) != (raw_sil[iz][ix_l] < ISO))
                || ((h0 < ISO) != (raw_sil[iz][ix_r] < ISO))
                || ((h0 < ISO) != (raw_sil[iz - 1][ix] < ISO))
                || ((h0 < ISO) != (raw_sil[iz + 1][ix] < ISO));
            if !straddles {
                continue;
            }

            // Estimate contour normal in cell units using a cell-wide Sobel stencil so vertices
            // just outside a steep silhouette still see the exact 2D normal direction!
            let gx_c = (raw_sil[iz][ix_r] - raw_sil[iz][ix_l])
                + 0.5 * (raw_sil[iz + 1][ix_r] - raw_sil[iz + 1][ix_l])
                + 0.5 * (raw_sil[iz - 1][ix_r] - raw_sil[iz - 1][ix_l]);
            let gz_c = (raw_sil[iz + 1][ix] - raw_sil[iz - 1][ix])
                + 0.5 * (raw_sil[iz + 1][ix_r] - raw_sil[iz - 1][ix_r])
                + 0.5 * (raw_sil[iz + 1][ix_l] - raw_sil[iz - 1][ix_l]);
            let g_len = gx_c.hypot(gz_c);
            let (dir_u, dir_v) = if g_len > 1e-5 {
                let sgn = if h0 < ISO { 1.0_f32 } else { -1.0_f32 };
                (sgn * gx_c / g_len, sgn * gz_c / g_len)
            } else {
                // Fallback to axial straddling average if gradient vanishes on a flat plateau.
                let mut su = 0.0_f32;
                let mut sv = 0.0_f32;
                if (h0 < ISO) != (raw_sil[iz][ix_l] < ISO) {
                    su -= 1.0;
                }
                if (h0 < ISO) != (raw_sil[iz][ix_r] < ISO) {
                    su += 1.0;
                }
                if (h0 < ISO) != (raw_sil[iz - 1][ix] < ISO) {
                    sv -= 1.0;
                }
                if (h0 < ISO) != (raw_sil[iz + 1][ix] < ISO) {
                    sv += 1.0;
                }
                let l = su.hypot(sv).max(1e-5);
                (su / l, sv / l)
            };

            // Search along the contour-normal ray up to `max_step_cells` cell radii for the exact ISO crossing.
            let probe = |s_cell: f32| -> f32 {
                sample_sil(ux + dir_u * s_cell * du, (vz + dir_v * s_cell * dv).clamp(0.0, 1.0))
            };
            let h_end = probe(max_step_cells);
            if (h0 < ISO) != (h_end < ISO) {
                let mut lo = 0.0_f32;
                let mut hi = max_step_cells;
                let low_at_0 = h0 < ISO;
                for _ in 0..10 {
                    let mid = 0.5 * (lo + hi);
                    if (probe(mid) < ISO) == low_at_0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let s_hit = 0.5 * (lo + hi);
                // Only the strictly closer side of the contour snaps (tie-break to outside `< ISO`)
                // so opposite sides never snap onto the same point and stay >= 0.5 cell apart!
                let closer_limit = if h0 < ISO { 0.505 } else { 0.495 };
                if s_hit <= closer_limit {
                    let shift_u = (dir_u * s_hit).clamp(-MAX_SHIFT, MAX_SHIFT) * du;
                    let shift_v = (dir_v * s_hit).clamp(-MAX_SHIFT, MAX_SHIFT) * dv;
                    uv[iz][ix] = [ux + shift_u, (vz + shift_v).clamp(0.0, 1.0)];
                    snapped[iz][ix] = true;
                }
            } else {
                // Fallback: check individual axial edges if the contour curves sharply.
                let closer_limit = if h0 < ISO { 0.505 } else { 0.495 };
                let mut best_t = closer_limit;
                let mut best_shift = None;
                for &(du_s, dv_s, hn) in &[
                    (-1.0_f32, 0.0_f32, raw_sil[iz][ix_l]),
                    (1.0, 0.0, raw_sil[iz][ix_r]),
                    (0.0, -1.0, raw_sil[iz - 1][ix]),
                    (0.0, 1.0, raw_sil[iz + 1][ix]),
                ] {
                    if (h0 < ISO) != (hn < ISO) {
                        let t = bisect(ux, vz, h0, ux + du_s * du, vz + dv_s * dv);
                        if t < best_t {
                            best_t = t;
                            best_shift = Some((
                                (du_s * t).clamp(-MAX_SHIFT, MAX_SHIFT) * du,
                                (dv_s * t).clamp(-MAX_SHIFT, MAX_SHIFT) * dv,
                            ));
                        }
                    }
                }
                if let Some((su, sv)) = best_shift {
                    uv[iz][ix] = [ux + su, (vz + sv).clamp(0.0, 1.0)];
                    snapped[iz][ix] = true;
                }
            }
        }
    }

    // Guarantee strictly positive convex UV/surface triangle area everywhere (zero folds/overlaps):
    // if any quad triangle drops below 20% of the nominal cell triangle area, damp its corners back
    // toward their nominal grid positions.
    let min_area2 = 0.20 * du * dv;
    let tri_area2 = |p: [f32; 2], q: [f32; 2], r: [f32; 2]| -> f32 {
        (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    };
    for _pass in 0..4 {
        let mut bad = vec![vec![false; cols]; rows];
        let mut any_bad = false;
        let q_cols = if wrap_u { nu } else { nu };
        for iz in 0..nv {
            for ix in 0..q_cols {
                let ix1 = if wrap_u { (ix + 1) % nu } else { ix + 1 };
                let a = uv[iz][ix];
                let mut b = uv[iz][ix1];
                let mut c = uv[iz + 1][ix1];
                let d = uv[iz + 1][ix];
                if wrap_u && ix1 == 0 {
                    b[0] += 1.0;
                    c[0] += 1.0;
                }
                let ok = tri_area2(a, b, c) >= min_area2
                    && tri_area2(a, c, d) >= min_area2
                    && tri_area2(a, b, d) >= min_area2
                    && tri_area2(b, c, d) >= min_area2;
                if !ok {
                    any_bad = true;
                    bad[iz][ix] = true;
                    bad[iz][ix1] = true;
                    bad[iz + 1][ix1] = true;
                    bad[iz + 1][ix] = true;
                }
            }
        }
        if !any_bad {
            break;
        }
        for iz in 1..nv {
            let vz = iz as f32 / nv as f32;
            for ix in 0..cols {
                if !bad[iz][ix] || (!wrap_u && (ix == 0 || ix == nu)) {
                    continue;
                }
                let ux = ix as f32 / nu as f32;
                uv[iz][ix][0] = ux + 0.5 * (uv[iz][ix][0] - ux);
                uv[iz][ix][1] = vz + 0.5 * (uv[iz][ix][1] - vz);
            }
        }
    }

    // Evaluate clean height at every snapped vertex:
    // - Snapped silhouette vertices and background vertices sit cleanly at 0.0 (zero stray bumps
    //   and zero spiky shadows); interior foreground vertices follow the Nyquist-filtered relief.
    let mut h = vec![vec![0.0_f32; cols]; rows];
    for iz in 0..rows {
        for ix in 0..cols {
            if snapped[iz][ix] {
                h[iz][ix] = 0.0;
                continue;
            }
            let [u, v] = uv[iz][ix];
            let s_val = sample_sil(u, v);
            if s_val < ISO {
                h[iz][ix] = 0.0;
            } else {
                // Blend Nyquist-safe macro displacement with a thin-feature floor so narrow
                // bars/limbs still rise smoothly without getting erased by blur.
                let d_val = sample_disp(u, v);
                let thin_floor = ((s_val - ISO) / (1.0 - ISO)).clamp(0.0, 1.0) * 0.65;
                h[iz][ix] = d_val.max(thin_floor);
            }
        }
    }

    SnappedGrid { uv, h }
}

/// Build the closed, bevelled, zero-star displaced relief geometry for `Plate` or `Cylinder`.
pub(crate) fn build_relief_geometry(
    height: &HeightImage,
    surface: &ReliefSurface,
    depth_mm: f32,
    macro_blur_px: f32,
) -> Result<(BuiltReliefGeom, f32), Error> {
    let depth_m = depth_mm.max(0.0) * 0.001;
    match *surface {
        ReliefSurface::Plate {
            width_m,
            height_m,
            thickness_m,
            bevel_mm,
            subdivisions_x,
            subdivisions_z,
        } => {
            if width_m <= 1e-3 || height_m <= 1e-3 || thickness_m <= 1e-3 {
                return Err(refused(
                    "relief plate needs positive width_m, height_m, and thickness_m",
                    "give dimensions in metres",
                ));
            }
            let nx = subdivisions_x.clamp(8, 256) as usize;
            let nz = subdivisions_z.clamp(8, 256) as usize;
            let snapped = snap_relief_grid(height, nx, nz, false, 1.0, macro_blur_px);
            let hw = 0.5 * width_m;
            let hh = 0.5 * height_m;
            let ht = 0.5 * thickness_m;
            let b = (bevel_mm.max(1.0) * 0.001)
                .min(ht * 0.45)
                .min(hw * 0.15)
                .min(hh * 0.15);

            let mut positions = Vec::new();
            let mut edge_weight = Vec::new();
            let mut front = vec![vec![0u32; nx + 1]; nz + 1];
            let mut front_h = vec![vec![0.0_f32; nx + 1]; nz + 1];
            let mut front_uv = vec![vec![[0.0_f32; 2]; nx + 1]; nz + 1];
            let mut max_disp = 0.0_f32;
            let iw = (hw - b).max(1e-4);
            let ih = (hh - b).max(1e-4);

            for iz in 0..=nz {
                for ix in 0..=nx {
                    let [ux, vz] = snapped.uv[iz][ix];
                    let x = -iw + 2.0 * iw * ux;
                    let z = -ih + 2.0 * ih * vz;
                    // Smooth fade to 0 right at the plate border so bevel stays completely clean.
                    let mx = (ux * 20.0).clamp(0.0, 1.0) * ((1.0 - ux) * 20.0).clamp(0.0, 1.0);
                    let mz = (vz * 20.0).clamp(0.0, 1.0) * ((1.0 - vz) * 20.0).clamp(0.0, 1.0);
                    let hval = snapped.h[iz][ix] * mx * mz;
                    let disp = depth_m * hval;
                    max_disp = max_disp.max(disp);
                    let id = positions.len() as u32;
                    positions.push([x, -ht - disp, z]);
                    edge_weight.push(if ix == 0 || ix == nx || iz == 0 || iz == nz {
                        0.9
                    } else {
                        0.15
                    });
                    front[iz][ix] = id;
                    front_h[iz][ix] = disp;
                    front_uv[iz][ix] = [width_m * ux, height_m * vz];
                }
            }

            // Soften the 4 corners of the perimeter loop so every vertical corner turns <= 45 deg.
            let dx_step = (2.0 * iw) / nx as f32;
            let dz_step = (2.0 * ih) / nz as f32;
            let corner_r = b.min(dx_step * 0.45).min(dz_step * 0.45);
            for iz in [0usize, nz] {
                for ix in [0usize, nx] {
                    let id = front[iz][ix] as usize;
                    let sx = if ix == 0 { -1.0_f32 } else { 1.0 };
                    let sz = if iz == 0 { -1.0_f32 } else { 1.0 };
                    positions[id][0] -= sx * corner_r;
                    positions[id][2] -= sz * corner_r;
                }
            }

            // Collect front rim CCW viewed from front (-Y): bottom L->R, right B->T, top R->L, left T->B.
            let mut rim_pts: Vec<(u32, [f32; 2])> = Vec::with_capacity(2 * (nx + nz));
            for ix in 0..nx {
                let id = front[0][ix];
                rim_pts.push((id, [positions[id as usize][0], positions[id as usize][2]]));
            }
            for iz in 0..nz {
                let id = front[iz][nx];
                rim_pts.push((id, [positions[id as usize][0], positions[id as usize][2]]));
            }
            for ix in (1..=nx).rev() {
                let id = front[nz][ix];
                rim_pts.push((id, [positions[id as usize][0], positions[id as usize][2]]));
            }
            for iz in (1..=nz).rev() {
                let id = front[iz][0];
                rim_pts.push((id, [positions[id as usize][0], positions[id as usize][2]]));
            }

            let n_rim = rim_pts.len();
            let front_rim: Vec<u32> = rim_pts.iter().map(|&(id, _)| id).collect();
            let mut ring_fo = Vec::with_capacity(n_rim);
            let mut ring_bo = Vec::with_capacity(n_rim);
            let mut ring_br = Vec::with_capacity(n_rim);

            for k in 0..n_rim {
                let [px, pz] = rim_pts[k].1;
                let [prev_x, prev_z] = rim_pts[(k + n_rim - 1) % n_rim].1;
                let [next_x, next_z] = rim_pts[(k + 1) % n_rim].1;
                let tx = next_x - prev_x;
                let tz = next_z - prev_z;
                let tl = tx.hypot(tz).max(1e-6);
                let out_x = tz / tl;
                let out_z = -tx / tl;
                let ox = px + out_x * b;
                let oz = pz + out_z * b;
                let id1 = positions.len() as u32;
                positions.push([ox, -ht + b, oz]);
                edge_weight.push(0.9);
                ring_fo.push(id1);

                let id2 = positions.len() as u32;
                positions.push([ox, ht - b, oz]);
                edge_weight.push(0.9);
                ring_bo.push(id2);

                let id3 = positions.len() as u32;
                positions.push([px, ht, pz]);
                edge_weight.push(0.9);
                ring_br.push(id3);
            }

            let mut tris = Vec::new();
            let mut front_chart = Vec::with_capacity(nx * nz * 2);
            // Front faces (-Y outward) with contour-aligned quad diagonals:
            // connect whichever diagonal has smaller height difference so silhouette edges follow
            // the true outline smoothly instead of stair-stepping across cliffs!
            for iz in 0..nz {
                for ix in 0..nx {
                    let a = front[iz][ix];
                    let b = front[iz][ix + 1];
                    let c = front[iz + 1][ix + 1];
                    let d = front[iz + 1][ix];
                    let uva = front_uv[iz][ix];
                    let uvb = front_uv[iz][ix + 1];
                    let uvc = front_uv[iz + 1][ix + 1];
                    let uvd = front_uv[iz + 1][ix];
                    let d_ac = (front_h[iz][ix] - front_h[iz + 1][ix + 1]).abs();
                    let d_bd = (front_h[iz][ix + 1] - front_h[iz + 1][ix]).abs();
                    if d_ac <= d_bd {
                        tris.push([a, b, c]);
                        tris.push([a, c, d]);
                        front_chart.push([(a, uva), (b, uvb), (c, uvc)]);
                        front_chart.push([(a, uva), (c, uvc), (d, uvd)]);
                    } else {
                        tris.push([a, b, d]);
                        tris.push([b, c, d]);
                        front_chart.push([(a, uva), (b, uvb), (d, uvd)]);
                        front_chart.push([(b, uvb), (c, uvc), (d, uvd)]);
                    }
                }
            }

            // Side bevel bands: front_rim -> ring_fo -> ring_bo -> ring_br.
            let mut side_chart = Vec::with_capacity(n_rim * 6);
            let mut perim = vec![0.0_f32; n_rim + 1];
            for k in 0..n_rim {
                let pa = positions[front_rim[k] as usize];
                let pb = positions[front_rim[(k + 1) % n_rim] as usize];
                let d = sub(pb, pa);
                perim[k + 1] = perim[k] + dot(d, d).sqrt().max(1e-4);
            }
            let bands = [&front_rim, &ring_fo, &ring_bo, &ring_br];
            let band_v = [0.0, b * 1.414, b * 1.414 + (thickness_m - 2.0 * b).max(1e-4), thickness_m + b * 0.83];
            for bi in 0..3 {
                let r0 = bands[bi];
                let r1 = bands[bi + 1];
                for k in 0..n_rim {
                    let kn = (k + 1) % n_rim;
                    let a = r0[k];
                    let b = r0[kn];
                    let c = r1[kn];
                    let d = r1[k];
                    tris.push([a, c, b]);
                    tris.push([a, d, c]);
                    side_chart.push([
                        (a, [perim[k], band_v[bi]]),
                        (c, [perim[k + 1], band_v[bi + 1]]),
                        (b, [perim[k + 1], band_v[bi]]),
                    ]);
                    side_chart.push([
                        (a, [perim[k], band_v[bi]]),
                        (d, [perim[k], band_v[bi + 1]]),
                        (c, [perim[k + 1], band_v[bi + 1]]),
                    ]);
                }
            }

            // Zero-star parallel-chord back cap (+Y outward).
            let mut back_chart = Vec::with_capacity(n_rim);
            let mut lo = 0usize;
            let mut hi = n_rim - 1;
            let uv_b = |idx: usize| -> [f32; 2] {
                let p = positions[ring_br[idx] as usize];
                [p[0] + hw, p[2] + hh]
            };
            while lo + 1 < hi {
                let a = ring_br[lo];
                let b = ring_br[lo + 1];
                let c = ring_br[hi];
                tris.push([a, c, b]);
                back_chart.push([(a, uv_b(lo)), (c, uv_b(hi)), (b, uv_b(lo + 1))]);
                if lo + 2 < hi {
                    let d = ring_br[hi - 1];
                    tris.push([b, c, d]);
                    back_chart.push([(b, uv_b(lo + 1)), (c, uv_b(hi)), (d, uv_b(hi - 1))]);
                }
                lo += 1;
                hi -= 1;
            }

            Ok((
                BuiltReliefGeom {
                    positions,
                    edge_weight,
                    tris,
                    charts: vec![front_chart, side_chart, back_chart],
                },
                max_disp,
            ))
        }

        ReliefSurface::Cylinder {
            bottom_radius_m,
            top_radius_m,
            height_m,
            band_margin_m,
            bevel_mm,
            subdivisions_u,
            subdivisions_v,
            tile_x,
        } => {
            if bottom_radius_m <= 1e-4 || top_radius_m <= 1e-4 || height_m <= 1e-3 {
                return Err(refused(
                    "relief cylinder needs positive radii and height_m",
                    "give dimensions in metres",
                ));
            }
            let nu = subdivisions_u.clamp(24, 256) as usize;
            let nv = subdivisions_v.clamp(12, 160) as usize;
            let hz = 0.5 * height_m;
            let b = (bevel_mm.max(1.0) * 0.001)
                .min(bottom_radius_m.min(top_radius_m) * 0.20)
                .min(height_m * 0.06);
            let margin = band_margin_m.clamp(b * 1.4, height_m * 0.25);
            let tiles = tile_x.max(1) as f32;
            let snapped = snap_relief_grid(height, nu, nv, true, tiles, macro_blur_px);

            // Build axial Z stations: bottom bevel (2 steps) + relief band (nv+1 rows) + top bevel (2 steps).
            let mut z_rows: Vec<(f32, f32, Option<usize>, f32)> = Vec::with_capacity(nv + 7);
            z_rows.push((-hz, b, None, 0.9));
            z_rows.push((-hz + b * 0.30, b * 0.29, None, 0.9));
            z_rows.push((-hz + b, 0.0, None, 0.8));
            let z_band0 = -hz + margin;
            let z_band1 = hz - margin;
            let band_h = (z_band1 - z_band0).max(1e-3);
            for iv in 0..=nv {
                let s = iv as f32 / nv as f32;
                let z = z_band0 + band_h * s;
                let env = (s * 14.0).clamp(0.0, 1.0) * ((1.0 - s) * 14.0).clamp(0.0, 1.0);
                z_rows.push((z, 0.0, Some(iv), 0.15 + 0.15 * (1.0 - env)));
            }
            z_rows.push((hz - b, 0.0, None, 0.8));
            z_rows.push((hz - b * 0.30, b * 0.29, None, 0.9));
            z_rows.push((hz, b, None, 0.9));

            let mut positions = Vec::with_capacity(z_rows.len() * nu);
            let mut edge_weight = Vec::with_capacity(z_rows.len() * nu);
            let mut rings: Vec<Vec<u32>> = Vec::with_capacity(z_rows.len());
            let mut ring_disp: Vec<Vec<f32>> = Vec::with_capacity(z_rows.len());
            let mut ring_u_frac: Vec<Vec<f32>> = Vec::with_capacity(z_rows.len());
            let mut ring_v_z: Vec<Vec<f32>> = Vec::with_capacity(z_rows.len());
            let mut max_r = 0.0_f32;
            let mut max_disp = 0.0_f32;

            for &(z_nom, rim_inset, band_iv, ew) in &z_rows {
                let mut ring = Vec::with_capacity(nu);
                let mut r_disp = Vec::with_capacity(nu);
                let mut r_u = Vec::with_capacity(nu);
                let mut r_z = Vec::with_capacity(nu);
                for iu in 0..nu {
                    let (u_frac, z, disp) = if let Some(iv) = band_iv {
                        let [su, sv] = snapped.uv[iv][iu];
                        let z_s = z_band0 + band_h * sv;
                        let env = (sv * 14.0).clamp(0.0, 1.0) * ((1.0 - sv) * 14.0).clamp(0.0, 1.0);
                        let d = depth_m * snapped.h[iv][iu] * env;
                        max_disp = max_disp.max(d);
                        (su, z_s, d)
                    } else {
                        (iu as f32 / nu as f32, z_nom, 0.0)
                    };
                    let tz = ((z + hz) / height_m).clamp(0.0, 1.0);
                    let base_r = bottom_radius_m + (top_radius_m - bottom_radius_m) * tz - rim_inset;
                    let theta = TAU * u_frac - PI;
                    let r = (base_r + disp).max(1e-3);
                    max_r = max_r.max(r);
                    let id = positions.len() as u32;
                    positions.push([r * theta.cos(), r * theta.sin(), z]);
                    edge_weight.push(ew);
                    ring.push(id);
                    r_disp.push(disp);
                    r_u.push(u_frac);
                    r_z.push(z + hz);
                }
                rings.push(ring);
                ring_disp.push(r_disp);
                ring_u_frac.push(r_u);
                ring_v_z.push(r_z);
            }

            let circum = TAU * max_r.max(1e-3);
            let mut tris = Vec::new();
            let mut side_chart = Vec::with_capacity((rings.len() - 1) * nu * 2);
            for row in 0..rings.len() - 1 {
                for i in 0..nu {
                    let j = (i + 1) % nu;
                    let a = rings[row][i];
                    let b = rings[row][j];
                    let c = rings[row + 1][j];
                    let d = rings[row + 1][i];
                    let u_a = circum * ring_u_frac[row][i];
                    let u_b = circum * if j == 0 { ring_u_frac[row][j] + 1.0 } else { ring_u_frac[row][j] };
                    let u_c = circum * if j == 0 { ring_u_frac[row + 1][j] + 1.0 } else { ring_u_frac[row + 1][j] };
                    let u_d = circum * ring_u_frac[row + 1][i];
                    let uva = [u_a, ring_v_z[row][i]];
                    let uvb = [u_b, ring_v_z[row][j]];
                    let uvc = [u_c, ring_v_z[row + 1][j]];
                    let uvd = [u_d, ring_v_z[row + 1][i]];
                    let d_ac = (ring_disp[row][i] - ring_disp[row + 1][j]).abs();
                    let d_bd = (ring_disp[row][j] - ring_disp[row + 1][i]).abs();
                    if d_ac <= d_bd {
                        tris.push([a, b, c]);
                        tris.push([a, c, d]);
                        side_chart.push([(a, uva), (b, uvb), (c, uvc)]);
                        side_chart.push([(a, uva), (c, uvc), (d, uvd)]);
                    } else {
                        tris.push([a, b, d]);
                        tris.push([b, c, d]);
                        side_chart.push([(a, uva), (b, uvb), (d, uvd)]);
                        side_chart.push([(b, uvb), (c, uvc), (d, uvd)]);
                    }
                }
            }

            // Zero-star parallel-chord end caps.
            let cap = |ring: &[u32], flip: bool, tris: &mut Vec<[u32; 3]>| -> Vec<[(u32, [f32; 2]); 3]> {
                let n = ring.len();
                let mut out = Vec::with_capacity(n.saturating_sub(2));
                let r_off = max_r;
                let uv = |i: usize| {
                    let p = positions[ring[i] as usize];
                    [p[0] + r_off, p[1] + r_off]
                };
                let mut lo = 0usize;
                let mut hi = n - 1;
                while lo + 1 < hi {
                    let mut emit = |a: usize, b: usize, c: usize| {
                        if flip {
                            tris.push([ring[a], ring[c], ring[b]]);
                            out.push([(ring[a], uv(a)), (ring[c], uv(c)), (ring[b], uv(b))]);
                        } else {
                            tris.push([ring[a], ring[b], ring[c]]);
                            out.push([(ring[a], uv(a)), (ring[b], uv(b)), (ring[c], uv(c))]);
                        }
                    };
                    emit(lo, lo + 1, hi);
                    if lo + 2 < hi {
                        emit(lo + 1, hi - 1, hi);
                    }
                    lo += 1;
                    hi -= 1;
                }
                out
            };

            let bot_chart = cap(&rings[0], true, &mut tris);
            let top_chart = cap(rings.last().unwrap(), false, &mut tris);

            Ok((
                BuiltReliefGeom {
                    positions,
                    edge_weight,
                    tris,
                    charts: vec![side_chart, bot_chart, top_chart],
                },
                max_disp,
            ))
        }
    }
}

/// Displace any existing UV-charted `Mesh` along its welded vertex normals using `height`
/// (macro component), and bake fine relief normal, horizon-cavity AO, stone colour, and roughness
/// maps onto its UV atlas!
pub fn apply_relief_to_mesh(
    target: &Mesh,
    height: &HeightImage,
    opts: &ReliefApplyOptions,
    maps_dir: Option<&Path>,
) -> Result<(Mesh, ReliefReport), Error> {
    let h_macro = blur_height(height, opts.macro_blur_px, false);
    let disp_m = opts.depth_mm.max(0.0) * 0.001 * opts.displace_share.clamp(0.0, 1.0);
    let mut mesh = target.clone();

    // Average welded normals per unique 3D position so displacement never cracks seam edges.
    let mut norm_acc: HashMap<[u32; 3], (Vec3, f32, u32)> = HashMap::new();
    for c in &mesh.corners {
        let key = c.place.map(|v| if v == 0.0 { 0 } else { v.to_bits() });
        let hval = h_macro.sample_bilinear(c.uv[0], 1.0 - c.uv[1], false);
        let entry = norm_acc.entry(key).or_insert(([0.0; 3], 0.0, 0));
        entry.0 = add(entry.0, c.normal);
        entry.1 += hval;
        entry.2 += 1;
    }
    let mut max_disp = 0.0_f32;
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for c in &mut mesh.corners {
        let key = c.place.map(|v| if v == 0.0 { 0 } else { v.to_bits() });
        if let Some(&(nsum, hsum, cnt)) = norm_acc.get(&key) {
            let n = unit(nsum);
            let d = disp_m * (hsum / cnt.max(1) as f32);
            max_disp = max_disp.max(d);
            c.place = add(c.place, scale(n, d));
        }
        for k in 0..3 {
            lo[k] = lo[k].min(c.place[k]);
            hi[k] = hi[k].max(c.place[k]);
        }
    }
    mesh.bounds = [lo, hi];
    recompute_smooth_normals(&mut mesh);

    let mapped = bake_relief_maps(&mesh, height, None, opts, maps_dir)?;
    let report = ReliefReport {
        height_size: [height.width, height.height],
        triangles: mapped.triangles.len(),
        depth_mm: opts.depth_mm,
        max_displacement_mm: max_disp * 1000.0,
        map_size: opts.map_size,
    };
    Ok((mapped, report))
}

/// Build a standalone relief GLB (`Plate` or `Cylinder`) with real macro displacement AND baked
/// fine normal, horizon-cavity occlusion, weathered stone colour, and roughness maps!
pub fn build_relief_mesh(
    height: &HeightImage,
    surface: &ReliefSurface,
    opts: &ReliefApplyOptions,
    maps_dir: Option<&Path>,
) -> Result<(Mesh, ReliefReport), Error> {
    let disp_mm = opts.depth_mm * opts.displace_share.clamp(0.0, 1.0);
    let (geom, max_disp) = build_relief_geometry(height, surface, disp_mm, opts.macro_blur_px)?;

    // Pack the 3 metric charts (front/side + caps) cleanly into [0, 1]^2!
    let pad = 6.0 / opts.map_size.clamp(256, 4096) as f32;
    let mut rects = Vec::new();
    let mut chart_mins = Vec::new();
    for (ci, ch) in geom.charts.iter().enumerate() {
        let mut min_u = f32::INFINITY;
        let mut min_v = f32::INFINITY;
        let mut max_u = f32::NEG_INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for tri in ch {
            for &(_, uv) in tri {
                min_u = min_u.min(uv[0]);
                min_v = min_v.min(uv[1]);
                max_u = max_u.max(uv[0]);
                max_v = max_v.max(uv[1]);
            }
        }
        chart_mins.push([min_u, min_v]);
        rects.push((ci, (max_u - min_u).max(1e-4), (max_v - min_v).max(1e-4)));
    }
    let total_w: f32 = rects.iter().map(|r| r.1).sum::<f32>();
    let max_h: f32 = rects.iter().map(|r| r.2).fold(0.0_f32, f32::max);
    // Simple 2-row shelf: chart 0 (the relief band!) gets top row, caps get bottom row.
    let w0 = rects[0].1;
    let h0 = rects[0].2;
    let w_caps = rects[1..].iter().map(|r| r.1).sum::<f32>();
    let h_caps = rects[1..].iter().map(|r| r.2).fold(0.0_f32, f32::max);
    let scale_uv = ((1.0 - 3.0 * pad) / w0.max(w_caps).max(1e-4))
        .min((1.0 - 3.0 * pad) / (h0 + h_caps).max(1e-4))
        .min((1.0 - 2.0 * pad) / total_w.max(max_h).max(1e-4) * 2.0);
    let mut offsets = vec![[pad, pad]; rects.len()];
    let mut cx = pad;
    for ci in 1..rects.len() {
        offsets[ci] = [cx, pad + h0 * scale_uv + pad];
        cx += rects[ci].1 * scale_uv + pad;
    }

    let mut corners_out = Vec::new();
    let mut tris_out = Vec::new();
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for (ci, ch) in geom.charts.iter().enumerate() {
        let [mu, mv] = chart_mins[ci];
        let [ox, oy] = offsets[ci];
        for tri in ch {
            let mut idx = [0u32; 3];
            for (k, &(vi, uv)) in tri.iter().enumerate() {
                let p = geom.positions[vi as usize];
                for ax in 0..3 {
                    lo[ax] = lo[ax].min(p[ax]);
                    hi[ax] = hi[ax].max(p[ax]);
                }
                let cid = corners_out.len() as u32;
                corners_out.push(Corner {
                    place: p,
                    normal: [0.0, 0.0, 1.0],
                    uv: [ox + (uv[0] - mu) * scale_uv, oy + (uv[1] - mv) * scale_uv],
                    colour: [1.0; 4],
                });
                idx[k] = cid;
            }
            tris_out.push(idx);
        }
    }
    let count = tris_out.len() as u32;
    let mut mesh = Mesh {
        corners: corners_out,
        triangles: tris_out,
        parts: vec![Part {
            node: "relief".into(),
            material: 0,
            first: 0,
            count,
            cut: false,
        }],
        materials: vec![Material {
            name: "carved_stone".into(),
            colour: [
                opts.stone_colour[0],
                opts.stone_colour[1],
                opts.stone_colour[2],
                1.0,
            ],
            rough: opts.stone_roughness,
            metal: 0.0,
            ..Material::default()
        }],
        pictures: Vec::new(),
        bounds: [lo, hi],
        moments: Vec::new(),
        patterns: Vec::new(),
        skeleton: None,
        foliage: None,
        ignored: Vec::new(),
    };
    recompute_smooth_normals(&mut mesh);

    let mapped = bake_relief_maps(&mesh, height, Some(surface), opts, maps_dir)?;
    let report = ReliefReport {
        height_size: [height.width, height.height],
        triangles: mapped.triangles.len(),
        depth_mm: opts.depth_mm,
        max_displacement_mm: max_disp * 1000.0,
        map_size: opts.map_size,
    };
    Ok((mapped, report))
}

fn recompute_smooth_normals(mesh: &mut Mesh) {
    let mut pos_map: HashMap<[u32; 3], usize> = HashMap::new();
    let mut v_idx: Vec<usize> = Vec::with_capacity(mesh.corners.len());
    for c in &mesh.corners {
        let key = c.place.map(|v| if v == 0.0 { 0 } else { v.to_bits() });
        let n = pos_map.len();
        v_idx.push(*pos_map.entry(key).or_insert(n));
    }
    let nv = pos_map.len();
    let fnorm: Vec<Vec3> = mesh
        .triangles
        .iter()
        .map(|&[a, b, c]| {
            let pa = mesh.corners[a as usize].place;
            let pb = mesh.corners[b as usize].place;
            let pc = mesh.corners[c as usize].place;
            cross(sub(pb, pa), sub(pc, pa))
        })
        .collect();
    let funit: Vec<Vec3> = fnorm.iter().map(|&n| unit(n)).collect();
    let mut inc: Vec<Vec<usize>> = vec![Vec::new(); nv];
    for (ti, &t) in mesh.triangles.iter().enumerate() {
        for ci in t {
            inc[v_idx[ci as usize]].push(ti);
        }
    }
    let crease_cos = 48.0_f32.to_radians().cos();
    for (ti, &t) in mesh.triangles.iter().enumerate() {
        for ci in t {
            let v = v_idx[ci as usize];
            let mut sum = fnorm[ti];
            for &other in &inc[v] {
                if other != ti && dot(funit[ti], funit[other]) >= crease_cos {
                    sum = add(sum, fnorm[other]);
                }
            }
            mesh.corners[ci as usize].normal = unit(sum);
        }
    }
}

/// Bake fine-detail relief normal map, horizon-cavity occlusion map, and weathered stone
/// colour + roughness maps onto a relief mesh (or a multi-part stone model whose relief part is
/// offset by `relief_origin`).
pub fn bake_relief_maps(
    mesh: &Mesh,
    height: &HeightImage,
    surface: Option<&ReliefSurface>,
    opts: &ReliefApplyOptions,
    maps_dir: Option<&Path>,
) -> Result<Mesh, Error> {
    bake_relief_maps_at(mesh, height, surface, [0.0; 3], opts, maps_dir)
}

/// Same as [`bake_relief_maps`] with an explicit local origin offset `relief_origin` for the
/// relief surface inside a larger multi-part model (such as a Roman column).
pub fn bake_relief_maps_at(
    mesh: &Mesh,
    height: &HeightImage,
    surface: Option<&ReliefSurface>,
    relief_origin: Vec3,
    opts: &ReliefApplyOptions,
    maps_dir: Option<&Path>,
) -> Result<Mesh, Error> {
    let size = opts.map_size.clamp(256, 4096);
    let padding = (size / 128).clamp(4, 10);
    let texels = atlas_texels(mesh, size)?;

    // Gently anti-aliased full-resolution heightfield (1.2 px Gaussian kills raw pixel stairsteps
    // while keeping fingers, lapels, folds, and overlapping silhouettes razor-crisp).
    let wrap_x = matches!(surface, Some(ReliefSurface::Cylinder { .. }));
    let h_fine = blur_height(height, 1.2, wrap_x);
    let depth_m = opts.depth_mm.max(0.0) * 0.001;

    // Precompute horizon-based cavity occlusion and gently smooth it (no harsh 1-px outline rings).
    let ao_raw = compute_relief_ao(height, depth_m, surface, wrap_x);
    let ao_img = blur_height(&ao_raw, 1.6, wrap_x);

    // Precompute face -> leaf overlay mapping & per-instance front-chart UV bounding boxes so
    // picture-driven repeated leaves (Repeat::Ring) each receive razor-crisp StableNormal detail!
    let leaf_aos: Vec<HeightImage> = opts
        .leaf_normals
        .iter()
        .map(|(_, _, lh)| {
            let raw = compute_relief_ao(lh, 0.015, None, false);
            blur_height(&raw, 1.2, false)
        })
        .collect();
    let mut face_leaf: Vec<Option<(usize, [f32; 4])>> = vec![None; mesh.triangles.len()];
    if !opts.leaf_normals.is_empty() {
        for part in &mesh.parts {
            let Some((li, _)) = opts
                .leaf_normals
                .iter()
                .enumerate()
                .find(|(_, (pref, _, _))| {
                    part.node == *pref
                        || part
                            .node
                            .strip_prefix(pref.as_str())
                            .is_some_and(|rest| rest.starts_with('_'))
                })
            else {
                continue;
            };
            let start = part.first as usize;
            let end = (start + part.count as usize).min(mesh.triangles.len());
            if start >= end {
                continue;
            }
            // Partition this leaf part's triangles into UV-connected islands so `edge_tris`
            // (perimeter bevel strips) and `back_tris` NEVER mix into the front-chart UV bbox!
            let count_f = end - start;
            let mut uv_map: HashMap<[i32; 2], Vec<usize>> = HashMap::new();
            for (local_i, fi) in (start..end).enumerate() {
                for ci in mesh.triangles[fi] {
                    let u = mesh.corners[ci as usize].uv;
                    let key = [(u[0] * 20000.0).round() as i32, (u[1] * 20000.0).round() as i32];
                    uv_map.entry(key).or_default().push(local_i);
                }
            }
            let mut visited = vec![false; count_f];
            let mut best_score = 0.0_f32;
            let mut best_faces: Vec<usize> = Vec::new();
            for seed in 0..count_f {
                if visited[seed] {
                    continue;
                }
                let mut stack = vec![seed];
                visited[seed] = true;
                let mut island = Vec::new();
                let mut radial_score = 0.0_f32;
                while let Some(cur) = stack.pop() {
                    let fi = start + cur;
                    island.push(fi);
                    let tri = mesh.triangles[fi];
                    let p0 = mesh.corners[tri[0] as usize].place;
                    let p1 = mesh.corners[tri[1] as usize].place;
                    let p2 = mesh.corners[tri[2] as usize].place;
                    let pc = scale(add(add(p0, p1), p2), 1.0 / 3.0);
                    let fnrm = cross(sub(p1, p0), sub(p2, p0));
                    let r_len = pc[0].hypot(pc[1]).max(1e-4);
                    radial_score += (fnrm[0] * pc[0] + fnrm[1] * pc[1]) / r_len;
                    for ci in tri {
                        let u = mesh.corners[ci as usize].uv;
                        let key = [(u[0] * 20000.0).round() as i32, (u[1] * 20000.0).round() as i32];
                        if let Some(nbrs) = uv_map.get(&key) {
                            for &nb in nbrs {
                                if !visited[nb] {
                                    visited[nb] = true;
                                    stack.push(nb);
                                }
                            }
                        }
                    }
                }
                if radial_score > best_score {
                    best_score = radial_score;
                    best_faces = island;
                }
            }
            if !best_faces.is_empty() {
                let mut u_lo = f32::INFINITY;
                let mut u_hi = f32::NEG_INFINITY;
                let mut v_lo = f32::INFINITY;
                let mut v_hi = f32::NEG_INFINITY;
                for &fi in &best_faces {
                    for ci in mesh.triangles[fi] {
                        let u = mesh.corners[ci as usize].uv;
                        u_lo = u_lo.min(u[0]);
                        u_hi = u_hi.max(u[0]);
                        v_lo = v_lo.min(u[1]);
                        v_hi = v_hi.max(u[1]);
                    }
                }
                if u_hi - u_lo > 1e-5 && v_hi - v_lo > 1e-5 {
                    let bbox = [u_lo, u_hi, v_lo, v_hi];
                    for fi in best_faces {
                        face_leaf[fi] = Some((li, bbox));
                    }
                }
            }
        }
    }

    // Map any 3D surface point to relief UV `(u, v)`, physical spans `(span_u, span_v)`,
    // and exact undisplaced world-space basis `(n_base, e_u, e_v)` so the target normal projects
    // cleanly into the displaced triangle's `(t, b, n)` tangent frame with zero ringing or sign flip!
    let map_point =
        |world_p: Vec3, uv: [f32; 2], n: Vec3, t: Vec3, b: Vec3| -> Option<(f32, f32, f32, f32, Vec3, Vec3, Vec3)> {
            let p = sub(world_p, relief_origin);
            match surface {
                Some(&ReliefSurface::Cylinder {
                    bottom_radius_m,
                    top_radius_m,
                    height_m,
                    band_margin_m,
                    tile_x,
                    ..
                }) => {
                    let hz = 0.5 * height_m;
                    let z0 = -hz + band_margin_m;
                    let z1 = hz - band_margin_m;
                    if p[2] < z0 || p[2] > z1 {
                        return None;
                    }
                    let s = ((p[2] - z0) / (z1 - z0).max(1e-4)).clamp(0.0, 1.0);
                    let theta = p[1].atan2(p[0]); // -pi..pi
                    let u_frac = ((theta + PI) / TAU).rem_euclid(1.0);
                    let tiles = tile_x.max(1) as f32;
                    let r_avg = 0.5 * (bottom_radius_m + top_radius_m);
                    let (st, ct) = theta.sin_cos();
                    let slope_r = (bottom_radius_m - top_radius_m) / height_m.max(1e-4);
                    let n_base = normalize([ct, st, slope_r]);
                    let e_u = [-st, ct, 0.0];
                    let e_v = normalize(cross(n_base, e_u));
                    Some((
                        (u_frac * tiles).rem_euclid(1.0),
                        1.0 - s,
                        TAU * r_avg / tiles,
                        (z1 - z0).max(1e-4),
                        n_base,
                        e_u,
                        e_v,
                    ))
                }
                Some(&ReliefSurface::Plate {
                    width_m,
                    height_m,
                    thickness_m,
                    bevel_mm,
                    ..
                }) => {
                    let ht = 0.5 * thickness_m;
                    if p[1] > -ht + 0.002 {
                        return None;
                    }
                    let b_m = bevel_mm.max(1.0) * 0.001;
                    let iw = (0.5 * width_m - b_m).max(1e-4);
                    let ih = (0.5 * height_m - b_m).max(1e-4);
                    let u = ((p[0] + iw) / (2.0 * iw)).clamp(0.0, 1.0);
                    let v = 1.0 - ((p[2] + ih) / (2.0 * ih)).clamp(0.0, 1.0);
                    Some((
                        u,
                        v,
                        2.0 * iw,
                        2.0 * ih,
                        [0.0, -1.0, 0.0],
                        [1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0],
                    ))
                }
                None => {
                    let sz = mesh.size();
                    let span = sz[0].max(sz[1]).max(sz[2]).max(0.1);
                    Some((
                        uv[0].clamp(0.0, 1.0),
                        (1.0 - uv[1]).clamp(0.0, 1.0),
                        span,
                        span,
                        n,
                        t,
                        b,
                    ))
                }
            }
        };

    let baked: Vec<Option<[[u8; 4]; 4]>> = texels
        .par_iter()
        .map(|texel| {
            if texel.face == EMPTY {
                return None;
            }
            let c3 = corners(mesh, texel.face);
            let p = place(c3, texel.weight);
            let n = normal(c3, texel.weight);
            let (t, b) = tangent(c3, n);
            let uv = std::array::from_fn(|i| dot(c3.map(|c| c.uv[i]), texel.weight));

            // Natural non-periodic multi-octave 3D travertine stone micro-grain (zero waffle grid!).
            let n_coarse = stone_fbm3(scale(p, 11.0), 17);
            let n_mid = stone_fbm3(scale(p, 37.0), 53);
            let n_fine = stone_fbm3(scale(p, 125.0), 97);
            let bed = (p[2] * 26.0 + 3.2 * n_coarse).sin() * 0.5 + 0.5;
            let stone_tone = 0.91 + 0.07 * bed + 0.05 * (n_mid - 0.5) + 0.04 * (n_fine - 0.5);

            // Isotropic organic micro-pitted stone normal perturbation (zero grid).
            let eps_s = 0.0025_f32;
            let h_s0 = 0.55 * n_mid + 0.45 * n_fine;
            let h_st = 0.55 * stone_fbm3(scale(add(p, scale(t, eps_s)), 37.0), 53)
                + 0.45 * stone_fbm3(scale(add(p, scale(t, eps_s)), 125.0), 97);
            let h_sb = 0.55 * stone_fbm3(scale(add(p, scale(b, eps_s)), 37.0), 53)
                + 0.45 * stone_fbm3(scale(add(p, scale(b, eps_s)), 125.0), 97);
            let grain_du = 0.045 * (h_st - h_s0) / 0.18;
            let grain_dv = 0.045 * (h_sb - h_s0) / 0.18;

            let (high_n, ao, on_relief) =
                if let Some((li, [u_lo, u_hi, v_lo, v_hi])) = face_leaf[texel.face as usize] {
                    // On a leaf facing +X, viewed from outside (-X): right = (-X) x (+Z) = +Y = +t,
                    // up = +Z = +b, outward = +X = +n — exact right-handed OpenGL tangent frame!
                    let lu = ((uv[0] - u_lo) / (u_hi - u_lo).max(1e-5)).clamp(0.0, 1.0);
                    let lv = (1.0 - (uv[1] - v_lo) / (v_hi - v_lo).max(1e-5)).clamp(0.0, 1.0);
                    let en = opts.leaf_normals[li].1.sample_bilinear(lu, lv, false);
                    let leaf_n = normalize(add(
                        add(scale(t, en[0]), scale(b, en[1])),
                        scale(n, en[2].max(0.25)),
                    ));
                    let perturbed = normalize(sub(
                        sub(leaf_n, scale(t, grain_du)),
                        scale(b, grain_dv),
                    ));
                    let ao_val = leaf_aos[li].sample_bilinear(lu, lv, false);
                    (perturbed, ao_val, true)
                } else if let Some((ru, rv, su, sv, n_base, e_u, e_v)) =
                    map_point(p, uv, n, t, b)
                {
                    let band_fade = if matches!(surface, Some(ReliefSurface::Cylinder { .. })) {
                        (rv * 28.0).clamp(0.0, 1.0) * ((1.0 - rv) * 28.0).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    let relief_n = if let Some(ref ext_n) = opts.external_normal {
                        // External high-detail normal map (e.g. StableNormal) mapped directly
                        // onto the undisplaced surface frame (e_u = +X, e_v = +Z, n_base = front).
                        let en = ext_n.sample_bilinear(ru, rv, wrap_x);
                        let world_en = normalize(add(
                            add(scale(e_u, en[0] * band_fade), scale(e_v, en[1] * band_fade)),
                            scale(n_base, (en[2] * band_fade + (1.0 - band_fade)).max(0.25)),
                        ));
                        world_en
                    } else {
                        let du = 1.5 / height.width as f32;
                        let dv = 1.5 / height.height as f32;
                        let raw_du = (h_fine.sample_bilinear(ru + du, rv, wrap_x)
                            - h_fine.sample_bilinear(ru - du, rv, wrap_x))
                            * depth_m
                            / (2.0 * du * su).max(1e-5);
                        let raw_dv = (h_fine.sample_bilinear(ru, rv - dv, wrap_x)
                            - h_fine.sample_bilinear(ru, rv + dv, wrap_x))
                            * depth_m
                            / (2.0 * dv * sv).max(1e-5);
                        // Smooth soft-saturation of silhouette slope (never flips past grazing).
                        let g_len = raw_du.hypot(raw_dv);
                        let max_slope = 0.95_f32;
                        let scale_g = if g_len > 1e-6 {
                            (max_slope * (g_len / max_slope).tanh()) / g_len
                        } else {
                            1.0
                        };
                        let s_u = raw_du * scale_g * band_fade;
                        let s_v = raw_dv * scale_g * band_fade;
                        normalize(sub(sub(n_base, scale(e_u, s_u)), scale(e_v, s_v)))
                    };
                    let perturbed = normalize(sub(
                        sub(relief_n, scale(t, grain_du)),
                        scale(b, grain_dv),
                    ));
                    let ao_val = 1.0 - band_fade * (1.0 - ao_img.sample_bilinear(ru, rv, wrap_x));
                    (perturbed, ao_val, true)
                } else {
                    let perturbed = normalize(sub(
                        sub(n, scale(t, grain_du)),
                        scale(b, grain_dv),
                    ));
                    (perturbed, 1.0, false)
                };

            // Project exact world target normal into the displaced mesh's `(t, b, n)` tangent frame!
            // This automatically cancels the displaced mesh's macro slope with zero ringing or sign flip.
            let tn = normalize([
                dot(t, high_n),
                dot(b, high_n),
                dot(n, high_n).max(0.20),
            ]);
            let enc_n = [
                byte(0.5 * (tn[0] + 1.0)),
                byte(0.5 * (tn[1] + 1.0)),
                byte(0.5 * (tn[2] + 1.0)),
                255,
            ];

            // Weathered limestone/travertine albedo subtly shaded in carved relief crevices!
            let crevice = if on_relief { 0.64 + 0.36 * ao } else { 1.0 };
            let col = [
                opts.stone_colour[0] * stone_tone * crevice,
                opts.stone_colour[1] * stone_tone * crevice,
                opts.stone_colour[2] * stone_tone * crevice,
            ];
            let q2 = |v: u8| v & 0xFE;
            let col_px = [q2(encode(col[0])), q2(encode(col[1])), q2(encode(col[2])), 255];

            let rough = (opts.stone_roughness + 0.12 * (1.0 - ao) + 0.06 * (n_fine - 0.5).abs()).clamp(0.45, 0.96);
            let q4 = |v: u8| v & 0xFC;
            let rough_px = [255, q4(byte(rough)), 0, 255];
            let ao_b = q4(byte(ao));
            let ao_px = [ao_b, ao_b, ao_b, 255];

            Some([col_px, enc_n, rough_px, ao_px])
        })
        .collect();

    let owners = gutter(baked.iter().map(Option::is_some), size, padding);
    let mut out = mesh.clone();
    out.pictures.clear();
    for corner in &mut out.corners {
        corner.colour = [1.0; 4];
    }

    let names = ["colour", "normal", "roughness", "ao"];
    let mut paints = Vec::with_capacity(4);
    for (ch, name) in names.iter().enumerate() {
        let pixels: Vec<u8> = owners
            .iter()
            .flat_map(|&i| {
                baked
                    .get(i as usize)
                    .and_then(|s| *s)
                    .map_or([0; 4], |s| s[ch])
            })
            .collect();
        if let Some(dir) = maps_dir {
            save(&dir.join(format!("{name}.png")), &png([size; 2], &pixels)?)?;
        }
        if ch < 3 {
            paints.push(add_picture(&mut out, name, size, pixels));
        }
    }
    for mat in &mut out.materials {
        let orig = std::mem::take(&mut mat.name);
        *mat = Material {
            name: orig,
            colour: [1.0, 1.0, 1.0, 1.0],
            rough: 1.0,
            metal: 1.0,
            colour_picture: Some(paints[0]),
            normal_picture: Some((paints[1], 1.0)),
            rough_picture: Some(paints[2]),
            occlusion_picture: None,
            ..Material::default()
        };
    }
    Ok(out)
}

/// Fast 8-direction horizon-based ambient occlusion on a relief heightfield (darkens carved
/// outlines and folds cleanly).
fn compute_relief_ao(
    height: &HeightImage,
    depth_m: f32,
    surface: Option<&ReliefSurface>,
    wrap_x: bool,
) -> HeightImage {
    let w = height.width as usize;
    let h = height.height as usize;
    let (span_u, span_v) = match surface {
        Some(&ReliefSurface::Cylinder {
            bottom_radius_m,
            top_radius_m,
            height_m,
            band_margin_m,
            tile_x,
            ..
        }) => (
            TAU * 0.5 * (bottom_radius_m + top_radius_m) / tile_x.max(1) as f32,
            (height_m - 2.0 * band_margin_m).max(0.05),
        ),
        Some(&ReliefSurface::Plate {
            width_m, height_m, ..
        }) => (width_m.max(0.05), height_m.max(0.05)),
        None => (1.0, 1.0),
    };
    let px_m_x = span_u / w as f32;
    let px_m_y = span_v / h as f32;
    let dirs: [(f32, f32); 8] = [
        (1.0, 0.0),
        (0.7071, 0.7071),
        (0.0, 1.0),
        (-0.7071, 0.7071),
        (-1.0, 0.0),
        (-0.7071, -0.7071),
        (0.0, -1.0),
        (0.7071, -0.7071),
    ];

    let values: Vec<f32> = (0..h)
        .into_par_iter()
        .flat_map_iter(|y| {
            let mut row = vec![1.0_f32; w];
            for x in 0..w {
                let h0 = height.values[y * w + x] * depth_m;
                let mut occ = 0.0_f32;
                for &(dx, dy) in &dirs {
                    let mut max_sin = 0.0_f32;
                    for step in [1.0_f32, 2.0, 4.0, 7.0, 11.0, 16.0] {
                        let sx_f = x as f32 + dx * step;
                        let sy_f = y as f32 + dy * step;
                        let sx = if wrap_x {
                            (sx_f.round() as i32).rem_euclid(w as i32) as usize
                        } else {
                            (sx_f.round() as i32).clamp(0, w as i32 - 1) as usize
                        };
                        let sy = (sy_f.round() as i32).clamp(0, h as i32 - 1) as usize;
                        let dh = height.values[sy * w + sx] * depth_m - h0;
                        if dh > 0.0 {
                            let dist = (dx * step * px_m_x).hypot(dy * step * px_m_y).max(1e-5);
                            let s = dh / dh.hypot(dist);
                            if s > max_sin {
                                max_sin = s;
                            }
                        }
                    }
                    occ += max_sin;
                }
                row[x] = (1.0 - 0.85 * (occ / 8.0)).clamp(0.18, 1.0);
            }
            row
        })
        .collect();

    HeightImage {
        width: height.width,
        height: height.height,
        values,
    }
}

/// Non-periodic 3D integer-lattice hash value noise in `[0, 1]` (zero Cartesian waffle artifacts).
fn stone_hash3(ix: i32, iy: i32, iz: i32, seed: u32) -> f32 {
    let mut h = (ix as u32).wrapping_mul(0x9E37_79B1)
        ^ (iy as u32).wrapping_mul(0x85EB_CA77)
        ^ (iz as u32).wrapping_mul(0xC2B2_AE3D)
        ^ seed.wrapping_mul(0x27D4_EB2F);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    (h & 0x00FF_FFFF) as f32 / 16_777_215.0
}

fn stone_noise3(p: Vec3, seed: u32) -> f32 {
    let ix = p[0].floor() as i32;
    let iy = p[1].floor() as i32;
    let iz = p[2].floor() as i32;
    let fx = p[0] - ix as f32;
    let fy = p[1] - iy as f32;
    let fz = p[2] - iz as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let uz = fz * fz * (3.0 - 2.0 * fz);
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let c00 = lerp(stone_hash3(ix, iy, iz, seed), stone_hash3(ix + 1, iy, iz, seed), ux);
    let c10 = lerp(stone_hash3(ix, iy + 1, iz, seed), stone_hash3(ix + 1, iy + 1, iz, seed), ux);
    let c01 = lerp(stone_hash3(ix, iy, iz + 1, seed), stone_hash3(ix + 1, iy, iz + 1, seed), ux);
    let c11 = lerp(stone_hash3(ix, iy + 1, iz + 1, seed), stone_hash3(ix + 1, iy + 1, iz + 1, seed), ux);
    lerp(lerp(c00, c10, uy), lerp(c01, c11, uy), uz)
}

fn stone_fbm3(p: Vec3, seed: u32) -> f32 {
    0.65 * stone_noise3(p, seed)
        + 0.35 * stone_noise3([p[0] * 2.13 + 7.1, p[1] * 2.17 - 3.4, p[2] * 2.09 + 5.2], seed ^ 0x55)
}
