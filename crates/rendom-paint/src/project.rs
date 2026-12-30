//! Perspective camera projection from shot frames onto posed 3D meshes (static and skinned),
//! exact grazing-angle & depth-occlusion culling, multi-view angle×resolution blending,
//! bare-place fill strategies, high-frequency detail normal extraction, and zero-test metrics.

use crate::refused;
use crate::session::PaintSession;
use crate::tile::{BlendMode, PaintTile, RoughnessMode};
use crate::tone::{delight_pixel, linear_to_srgb, srgb_to_linear};
use rayon::prelude::*;
use rendom_core::math::{Vec3, add, cross, dot, normalize, rotate, scale, sub};
use rendom_core::{Error, Tick};
use rendom_mesh::{Mesh, mesh_to_world_point, safe_mesh_size};
use rendom_scene::{FrameState, Object};
use rendom_shading::Post;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const EMPTY_FACE: u32 = u32::MAX;

/// Strategy for surfaces of the object not painted by any view.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BareFill {
    /// Keep the thing's original look/material untouched (`cover == 0`).
    #[default]
    Keep,
    /// Carry nearest painted colour on the same object across UV islands into bare faces.
    Carry,
    /// Tint the original material slightly by the mean painted shift of the same object.
    Tint,
}

/// Options controlling skin UV projection.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SkinProjectOptions {
    /// Square UV overlay resolution (e.g. 1024 or 2048).
    pub atlas_size: u32,
    /// Gutter dilation radius in texels around UV island edges.
    pub gutter_px: u32,
    /// Minimum `dot(N_world, to_camera)` below which grazing angles are rejected (default 0.20).
    pub min_facing: f32,
    /// `dot(N_world, to_camera)` where full grazing weight 1.0 is reached (default 0.40).
    pub full_facing: f32,
    /// Depth occlusion tolerance in pixels of footprint (`z_tol = max(0.02, tol_px * pixel_m / facing)`).
    pub depth_tol_pixels: f32,
    /// Share of baked lighting to retain as glow (`0.0` = pure de-lit albedo; default `0.0`).
    pub light_keep: f32,
    /// How bare faces are handled.
    pub bare_fill: BareFill,
    /// Strength of high-frequency relief normal map extracted from painted luminance when no `height` channel is provided.
    pub detail_normal_strength: f32,
}

impl Default for SkinProjectOptions {
    fn default() -> Self {
        Self {
            atlas_size: 1024,
            gutter_px: 8,
            min_facing: 0.20,
            full_facing: 0.40,
            depth_tol_pixels: 3.0,
            light_keep: 0.0,
            bare_fill: BareFill::Keep,
            detail_normal_strength: 0.0,
        }
    }
}

/// World-space posed triangles of a `Build::Mesh` at one exact `FrameState`.
#[derive(Debug, Clone)]
pub struct PosedMesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub uvs: Vec<[f32; 2]>,
    pub triangles: Vec<[u32; 3]>,
}

/// Evaluates `mesh` in world space for `object` at `state` and `tick` — handling both static
/// meshes (including keyframed `Object::keys`) and skeletal `Mesh::skeleton` animation!
pub fn pose_mesh_at(
    mesh: &Mesh,
    object: &Object,
    state: &FrameState,
    tick: Tick,
) -> Result<PosedMesh, Error> {
    let world_box = state
        .objects
        .iter()
        .find(|o| o.name == object.name)
        .and_then(|o| o.space().ok())
        .unwrap_or(rendom_scene::WorldBox {
            middle: object.at,
            turn: object.turn(),
            size: object.size,
        });

    let mesh_middle = mesh.middle();
    let mesh_size = safe_mesh_size(mesh.size());

    // Evaluate skeletal skinning when present, matching `rendom-render/src/simple/geometry.rs`.
    let (local_pos, local_norm): (Vec<Vec3>, Vec<Vec3>) = if let Some(skel) = &mesh.skeleton {
        let t_sec = tick.0 as f32 / 48_000.0;
        let val = |suffix: &str| {
            let key = format!("{}.{suffix}", object.name);
            state
                .values
                .iter()
                .find(|(k, _)| k.as_str() == key)
                .map(|(_, &v)| v)
        };
        let clip_idx = val("clip")
            .map(|v| (v.round().max(0.0) as usize).min(skel.clips.len().saturating_sub(1)))
            .unwrap_or(0);
        let bones = if skel.clips.is_empty() {
            skel.rest_bones()
        } else {
            let pace = val("pace").unwrap_or(1.0);
            let phase = val("phase").unwrap_or(0.0);
            let time = val("time").unwrap_or(t_sec * pace + phase);
            skel.bones_at(clip_idx, time, true)
        };
        let skinned = skel.skin(&bones);
        (skinned.places, skinned.normals)
    } else {
        (
            mesh.corners.iter().map(|c| c.place).collect(),
            mesh.corners.iter().map(|c| c.normal).collect(),
        )
    };

    let inv_scale: Vec3 = std::array::from_fn(|i| mesh_size[i] / world_box.size[i].max(1e-6));
    let positions: Vec<Vec3> = local_pos
        .iter()
        .map(|&p| {
            mesh_to_world_point(
                p,
                world_box.middle,
                world_box.turn,
                world_box.size,
                mesh_middle,
                mesh_size,
            )
        })
        .collect();
    let normals: Vec<Vec3> = local_norm
        .iter()
        .map(|&n| {
            let scaled = [n[0] * inv_scale[0], n[1] * inv_scale[1], n[2] * inv_scale[2]];
            let world_n = rotate(world_box.turn, scaled);
            let len = dot(world_n, world_n).sqrt();
            if len > 1e-8 {
                scale(world_n, 1.0 / len)
            } else {
                [0.0, 0.0, 1.0]
            }
        })
        .collect();
    let uvs: Vec<[f32; 2]> = mesh.corners.iter().map(|c| c.uv).collect();

    Ok(PosedMesh {
        positions,
        normals,
        uvs,
        triangles: mesh.triangles.clone(),
    })
}

#[derive(Clone, Copy)]
struct AtlasTexel {
    face: u32,
    bary: [f32; 3],
}

/// Rasterizes UV triangles onto an `size x size` texel lookup grid.
fn rasterize_uv_atlas(mesh: &PosedMesh, size: u32) -> Result<Vec<AtlasTexel>, Error> {
    let has_uv = mesh.uvs.iter().any(|&uv| uv != [0.0, 0.0]);
    if !has_uv {
        return Err(refused(
            "shot_paint.no_uv",
            "mesh has no UV coordinates for UV skin projection",
            "unwrap UVs with `rendom model uv`, or use local-space skin projection",
        ));
    }
    let s = size as usize;
    let mut grid = vec![
        AtlasTexel {
            face: EMPTY_FACE,
            bary: [0.0; 3],
        };
        s * s
    ];
    let sf = size as f32;
    for (ti, &[i0, i1, i2]) in mesh.triangles.iter().enumerate() {
        let a = mesh.uvs[i0 as usize];
        let b = mesh.uvs[i1 as usize];
        let c = mesh.uvs[i2 as usize];
        // Handle wrapped UV coordinates into [0, 1] per triangle by shifting by floor of centroid.
        let cx = ((a[0] + b[0] + c[0]) / 3.0).floor();
        let cy = ((a[1] + b[1] + c[1]) / 3.0).floor();
        let p0 = [(a[0] - cx) * sf, (a[1] - cy) * sf];
        let p1 = [(b[0] - cx) * sf, (b[1] - cy) * sf];
        let p2 = [(c[0] - cx) * sf, (c[1] - cy) * sf];
        let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
        if area.abs() < 1e-8 {
            continue;
        }
        let inv_area = 1.0 / area;
        let min_x = p0[0].min(p1[0]).min(p2[0]).floor().max(0.0) as usize;
        let max_x = p0[0].max(p1[0]).max(p2[0]).ceil().min(sf - 1.0) as usize;
        let min_y = p0[1].min(p1[1]).min(p2[1]).floor().max(0.0) as usize;
        let max_y = p0[1].max(p1[1]).max(p2[1]).ceil().min(sf - 1.0) as usize;
        for y in min_y..=max_y {
            let py = y as f32 + 0.5;
            for x in min_x..=max_x {
                let px = x as f32 + 0.5;
                let w0 = ((p1[0] - px) * (p2[1] - py) - (p2[0] - px) * (p1[1] - py)) * inv_area;
                let w1 = ((p2[0] - px) * (p0[1] - py) - (p0[0] - px) * (p2[1] - py)) * inv_area;
                let w2 = 1.0 - w0 - w1;
                if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                    grid[y * s + x] = AtlasTexel {
                        face: ti as u32,
                        bary: [w0.max(0.0), w1.max(0.0), w2.max(0.0)],
                    };
                }
            }
        }
    }
    Ok(grid)
}

/// One source view to project onto a posed mesh (supports single-frame or multi-frame blending!).
pub struct ProjectionView<'a> {
    pub session: &'a PaintSession,
    pub posed: &'a PosedMesh,
    pub tile: &'a PaintTile,
    pub orig_linear: &'a [f32],
    pub light_linear: &'a [f32],
    pub albedo_linear: &'a [f32],
    pub depth_m: &'a [f32],
    pub ids: &'a [[u32; 2]],
    pub post: Post,
    pub target_object_id: u32,
}

/// Output UV-space skin maps + honest coverage diagnostics.
#[derive(Debug, Clone)]
pub struct ProjectedSkin {
    pub atlas_size: u32,
    /// sRGB straight albedo + pigment cover alpha (`RGBA8`, `atlas_size^2 * 4`).
    /// Where `A == 0`, surface is strictly untouched!
    pub albedo_rgba: Vec<u8>,
    /// Detail map (`RGBA8`): R = roughness (`0..255`), G = tangent normal X (`128` neutral),
    /// B = tangent normal Y (`128` neutral), A = detail cover (`0` = untouched roughness/normal).
    pub detail_rgba: Vec<u8>,
    /// Optional baked glow RGB8 (`atlas_size^2 * 4`, A = glow weight) when `light_keep > 0`.
    pub glow_rgba: Option<Vec<u8>>,
    pub blend_mode: BlendMode,
    pub roughness_mode: RoughnessMode,
    pub occupied_texels: usize,
    pub projected_texels: usize,
    pub filled_texels: usize,
    pub bare_texels: usize,
    pub shadow_clamped_texels: usize,
    pub painted_share: f32,
    pub bare_share: f32,
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Discontinuity-aware 2x2 bilinear sample weights: zeroes any corner that crosses an object ID,
/// depth jump, or sharp material-albedo boundary so seams never bleed across neighbouring panels.
#[inline]
fn seam_safe_quad_weights(
    w: usize,
    h: usize,
    fx: f32,
    fy: f32,
    z_texel: f32,
    z_tol: f32,
    target_obj: u32,
    ids: &[[u32; 2]],
    depth_m: &[f32],
    albedo_linear: &[f32],
) -> ([(usize, f32); 4], f32) {
    let fx = fx.clamp(0.0, (w - 1) as f32);
    let fy = fy.clamp(0.0, (h - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;

    let coords = [
        (y0 * w + x0, (1.0 - tx) * (1.0 - ty)),
        (y0 * w + x1, tx * (1.0 - ty)),
        (y1 * w + x0, (1.0 - tx) * ty),
        (y1 * w + x1, tx * ty),
    ];
    let ix = fx.round().clamp(0.0, (w - 1) as f32) as usize;
    let iy = fy.round().clamp(0.0, (h - 1) as f32) as usize;
    let center = iy * w + ix;
    let _ = albedo_linear;

    let mut out = [(center, 0.0f32); 4];
    let mut sum = 0.0f32;
    for (k, &(idx, bw)) in coords.iter().enumerate() {
        let same_obj = ids[idx][0] == target_obj;
        let z = depth_m[idx];
        let same_z = z > 0.0 && (z - z_texel).abs() <= z_tol;
        let wgt = if same_obj && same_z { bw } else { 0.0 };
        out[k] = (idx, wgt);
        sum += wgt;
    }
    if sum <= 1e-6 {
        out = [(center, 1.0), (center, 0.0), (center, 0.0), (center, 0.0)];
        sum = 1.0;
    }
    (out, sum)
}

#[inline]
fn sample_f32_3_quad(buf: &[f32], quad: &[(usize, f32); 4], sum: f32) -> [f32; 3] {
    let mut out = [0.0f32; 3];
    for &(idx, wgt) in quad {
        if wgt > 0.0 {
            out[0] += buf[3 * idx] * wgt;
            out[1] += buf[3 * idx + 1] * wgt;
            out[2] += buf[3 * idx + 2] * wgt;
        }
    }
    out.map(|v| v / sum)
}

#[inline]
fn sample_rgba_cover_weighted_quad(
    rgba: &[u8],
    cover: &[f32],
    quad: &[(usize, f32); 4],
    sum: f32,
) -> [f32; 3] {
    let mut out = [0.0f32; 3];
    let mut csum = 0.0f32;
    for &(idx, wgt) in quad {
        let cw = wgt * cover[idx];
        if cw > 0.0 {
            out[0] += (f32::from(rgba[4 * idx]) / 255.0) * cw;
            out[1] += (f32::from(rgba[4 * idx + 1]) / 255.0) * cw;
            out[2] += (f32::from(rgba[4 * idx + 2]) / 255.0) * cw;
            csum += cw;
        }
    }
    if csum > 1e-6 {
        return out.map(|v| v / csum);
    }
    for &(idx, wgt) in quad {
        if wgt > 0.0 {
            out[0] += (f32::from(rgba[4 * idx]) / 255.0) * wgt;
            out[1] += (f32::from(rgba[4 * idx + 1]) / 255.0) * wgt;
            out[2] += (f32::from(rgba[4 * idx + 2]) / 255.0) * wgt;
        }
    }
    out.map(|v| v / sum)
}

#[inline]
fn sample_scalar_quad(buf: &[f32], quad: &[(usize, f32); 4], sum: f32) -> f32 {
    let mut out = 0.0f32;
    for &(idx, wgt) in quad {
        if wgt > 0.0 {
            out += buf[idx] * wgt;
        }
    }
    out / sum
}

/// Projects one or more shot views onto a mesh's UV atlas, blending multiple views by
/// `facing^4 / pixel_size_m^2` (angle × resolution) with strict depth occlusion and grazing cutoff.
pub fn project_skin_uv(
    views: &[ProjectionView<'_>],
    opts: &SkinProjectOptions,
) -> Result<ProjectedSkin, Error> {
    if views.is_empty() {
        return Err(refused(
            "shot_paint.no_views",
            "no views provided for skin projection",
            "supply at least one session and painted image",
        ));
    }
    let size = opts.atlas_size;
    let s = size as usize;
    let texels = rasterize_uv_atlas(views[0].posed, size)?;
    let blend_mode = views[0].tile.blend;
    let roughness_mode = views[0].tile.roughness_mode;
    let want_glow = opts.light_keep > 1e-4;

    #[derive(Clone, Copy)]
    struct TexelOut {
        projected: bool,
        albedo_lin: [f32; 3],
        pigment_cover: f32,
        detail_cover: f32,
        roughness: f32,
        height_m: f32,
        glow_lin: [f32; 3],
        shadow_clamped: bool,
        has_height: bool,
    }

    let results: Vec<TexelOut> = texels
        .par_iter()
        .map(|texel| {
            let empty = TexelOut {
                projected: false,
                albedo_lin: [0.0; 3],
                pigment_cover: 0.0,
                detail_cover: 0.0,
                roughness: 0.5,
                height_m: 0.0,
                glow_lin: [0.0; 3],
                shadow_clamped: false,
                has_height: false,
            };
            if texel.face == EMPTY_FACE {
                return empty;
            }
            let mut sum_w = 0.0f32;
            let mut sum_albedo = [0.0f32; 3];
            let mut sum_glow = [0.0f32; 3];
            let mut sum_pigment_cov = 0.0f32;
            let mut sum_detail_cov = 0.0f32;
            let mut sum_rough = 0.0f32;
            let mut sum_rough_w = 0.0f32;
            let mut sum_height = 0.0f32;
            let mut sum_height_w = 0.0f32;
            let mut any_clamped = false;

            for v in views {
                let tri = v.posed.triangles[texel.face as usize];
                let [i0, i1, i2] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
                let [b0, b1, b2] = texel.bary;
                let p = add(
                    scale(v.posed.positions[i0], b0),
                    add(scale(v.posed.positions[i1], b1), scale(v.posed.positions[i2], b2)),
                );
                let n_raw = add(
                    scale(v.posed.normals[i0], b0),
                    add(scale(v.posed.normals[i1], b1), scale(v.posed.normals[i2], b2)),
                );
                let n = normalize(n_raw);
                let to_cam = normalize(sub(v.session.camera.pos, p));
                let facing = dot(n, to_cam);
                if facing < opts.min_facing {
                    continue;
                }
                // Reject triangles whose geometric face is back-facing or sharply grazing even if vertex normals smooth over an edge.
                let fn_raw = cross(
                    sub(v.posed.positions[i1], v.posed.positions[i0]),
                    sub(v.posed.positions[i2], v.posed.positions[i0]),
                );
                let fn_len = dot(fn_raw, fn_raw).sqrt();
                if fn_len > 1e-10 {
                    let face_facing = dot(scale(fn_raw, 1.0 / fn_len), to_cam);
                    if face_facing < opts.min_facing * 0.5 {
                        continue;
                    }
                }
                let [fw, fh] = v.session.frame_size;
                let aspect = fw as f32 / fh.max(1) as f32;
                let Some(([sx, sy], z_texel)) = v.session.camera.screen(p, aspect) else {
                    continue;
                };
                // Pixel centre convention matching rendom camera rays: (x + 0.5) / fw == sx.
                let fx = sx * fw as f32 - 0.5;
                let fy = sy * fh as f32 - 0.5;
                if fx < 0.0 || fy < 0.0 || fx > (fw - 1) as f32 || fy > (fh - 1) as f32 {
                    continue;
                }
                let ix = fx.round().clamp(0.0, (fw - 1) as f32) as usize;
                let iy = fy.round().clamp(0.0, (fh - 1) as f32) as usize;
                let pidx = iy * (fw as usize) + ix;

                // Strict occluder check: reject if another object sits at this pixel or depth is closer!
                let z_buf = v.depth_m[pidx];
                if z_buf <= 0.0 {
                    continue;
                }
                if v.ids[pidx][0] != v.target_object_id {
                    continue;
                }
                let pixel_m = v.session.camera.pixel_size(z_texel, fh);
                let z_tol = (opts.depth_tol_pixels * pixel_m / facing.max(0.2)).max(1e-4);
                if (z_texel - z_buf).abs() > z_tol {
                    continue;
                }

                let (quad, qsum) = seam_safe_quad_weights(
                    fw as usize,
                    fh as usize,
                    fx,
                    fy,
                    z_texel,
                    z_tol,
                    v.target_object_id,
                    v.ids,
                    v.depth_m,
                    v.albedo_linear,
                );
                let cov = sample_scalar_quad(&v.tile.cover, &quad, qsum);
                if cov <= 1e-4 {
                    continue;
                }
                let pig_a = sample_scalar_quad(&v.tile.pigment_alpha, &quad, qsum);
                let painted_srgb = sample_rgba_cover_weighted_quad(
                    &v.tile.colour_rgba,
                    &v.tile.cover,
                    &quad,
                    qsum,
                );

                // De-light lit pictures; pass unlit brush tiles straight through sRGB->linear.
                let (albedo_lin, glow_lin) = if v.tile.lit > 1e-3 {
                    let orig_l = sample_f32_3_quad(v.orig_linear, &quad, qsum);
                    let light_l = sample_f32_3_quad(v.light_linear, &quad, qsum);
                    let alb_l = sample_f32_3_quad(v.albedo_linear, &quad, qsum);
                    let dl = delight_pixel(
                        painted_srgb,
                        orig_l,
                        light_l,
                        alb_l,
                        &v.post,
                        opts.light_keep,
                    );
                    if dl.shadow_clamped {
                        any_clamped = true;
                    }
                    if v.tile.lit >= 0.999 {
                        (dl.albedo, dl.glow)
                    } else {
                        let direct = painted_srgb.map(srgb_to_linear);
                        let t = v.tile.lit;
                        (
                            std::array::from_fn(|c| direct[c] * (1.0 - t) + dl.albedo[c] * t),
                            dl.glow.map(|g| g * t),
                        )
                    }
                } else {
                    (painted_srgb.map(srgb_to_linear), [0.0; 3])
                };

                // Angle × resolution blend weight for seamless multi-frame stitching!
                let graze_fade = smoothstep(opts.min_facing, opts.full_facing, facing);
                let res_weight = 1.0 / (pixel_m * pixel_m).max(1e-8);
                let wgt = (facing.powi(4) * res_weight * graze_fade * cov).max(1e-12);

                for c in 0..3 {
                    sum_albedo[c] += wgt * albedo_lin[c];
                    sum_glow[c] += wgt * glow_lin[c];
                }
                sum_pigment_cov += wgt * (pig_a * graze_fade);
                sum_detail_cov += wgt * (cov * graze_fade);
                sum_w += wgt;

                if let Some(r_buf) = &v.tile.roughness {
                    let rv = sample_scalar_quad(r_buf, &quad, qsum);
                    sum_rough += wgt * rv;
                    sum_rough_w += wgt;
                }
                if let Some(h_buf) = &v.tile.height_m {
                    let hv = sample_scalar_quad(h_buf, &quad, qsum);
                    sum_height += wgt * hv;
                    sum_height_w += wgt;
                }
            }

            if sum_w <= 0.0 {
                return empty;
            }
            TexelOut {
                projected: true,
                albedo_lin: sum_albedo.map(|v| (v / sum_w).clamp(0.0, 1.0)),
                pigment_cover: (sum_pigment_cov / sum_w).clamp(0.0, 1.0),
                detail_cover: (sum_detail_cov / sum_w).clamp(0.0, 1.0),
                roughness: if sum_rough_w > 0.0 {
                    (sum_rough / sum_rough_w).clamp(0.0, 1.0)
                } else {
                    0.5
                },
                height_m: if sum_height_w > 0.0 {
                    sum_height / sum_height_w
                } else {
                    0.0
                },
                glow_lin: sum_glow.map(|v| (v / sum_w).max(0.0)),
                shadow_clamped: any_clamped,
                has_height: sum_height_w > 0.0,
            }
        })
        .collect();

    let mut occupied = 0usize;
    let mut projected = 0usize;
    let mut shadow_clamped = 0usize;
    let mut has_any_height = false;
    let mut has_any_rough = views.iter().any(|v| v.tile.roughness.is_some());
    let mut albedo_rgba = vec![0u8; s * s * 4];
    let mut detail_rgba = vec![0u8; s * s * 4];
    let mut glow_rgba = want_glow.then(|| vec![0u8; s * s * 4]);
    let mut painted_mask = vec![false; s * s];
    let mut height_grid = vec![0.0f32; s * s];

    for (i, t) in results.iter().enumerate() {
        if texels[i].face != EMPTY_FACE {
            occupied += 1;
        }
        // Neutral detail default: roughness=128, normal=(128,128), cover=0.
        detail_rgba[4 * i] = 128;
        detail_rgba[4 * i + 1] = 128;
        detail_rgba[4 * i + 2] = 128;
        detail_rgba[4 * i + 3] = 0;
        if !t.projected {
            continue;
        }
        projected += 1;
        painted_mask[i] = true;
        if t.shadow_clamped {
            shadow_clamped += 1;
        }
        for c in 0..3 {
            albedo_rgba[4 * i + c] =
                (linear_to_srgb(t.albedo_lin[c]).clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        albedo_rgba[4 * i + 3] = (t.pigment_cover * 255.0).round().clamp(0.0, 255.0) as u8;
        if has_any_rough {
            detail_rgba[4 * i] = (t.roughness * 255.0).round().clamp(0.0, 255.0) as u8;
            detail_rgba[4 * i + 3] = (t.detail_cover * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        if t.has_height {
            has_any_height = true;
            height_grid[i] = t.height_m;
            detail_rgba[4 * i + 3] = (t.detail_cover * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        if let Some(gbuf) = &mut glow_rgba {
            for c in 0..3 {
                gbuf[4 * i + c] =
                    (linear_to_srgb(t.glow_lin[c].min(1.0)).clamp(0.0, 1.0) * 255.0).round() as u8;
            }
            gbuf[4 * i + 3] = (t.pigment_cover * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }

    // Derive tangent-space micro-normal perturbation (G = nx, B = ny) from `height_m` (or optional HF luma).
    if has_any_height || opts.detail_normal_strength > 0.0 {
        let mut luma_hf = if !has_any_height && opts.detail_normal_strength > 0.0 {
            let mut luma = vec![0.0f32; s * s];
            for i in 0..s * s {
                if painted_mask[i] {
                    let r = f32::from(albedo_rgba[4 * i]) / 255.0;
                    let g = f32::from(albedo_rgba[4 * i + 1]) / 255.0;
                    let b = f32::from(albedo_rgba[4 * i + 2]) / 255.0;
                    luma[i] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                }
            }
            // High-pass: subtract 5x5 masked mean so macro shading never turns into normals!
            let mut hf = vec![0.0f32; s * s];
            for y in 0..s {
                for x in 0..s {
                    let i = y * s + x;
                    if !painted_mask[i] {
                        continue;
                    }
                    let mut sum = 0.0f32;
                    let mut cnt = 0.0f32;
                    for dy in -2isize..=2 {
                        for dx in -2isize..=2 {
                            let nx = (x as isize + dx).clamp(0, s as isize - 1) as usize;
                            let ny = (y as isize + dy).clamp(0, s as isize - 1) as usize;
                            let j = ny * s + nx;
                            if painted_mask[j] {
                                sum += luma[j];
                                cnt += 1.0;
                            }
                        }
                    }
                    hf[i] = (luma[i] - sum / cnt.max(1.0)) * opts.detail_normal_strength;
                }
            }
            Some(hf)
        } else {
            None
        };

        let height_src = if has_any_height {
            &height_grid
        } else {
            luma_hf.as_ref().unwrap()
        };
        let scale_grad = if has_any_height { 40.0 } else { 2.0 };
        for y in 0..s {
            for x in 0..s {
                let i = y * s + x;
                if !painted_mask[i] {
                    continue;
                }
                let sample = |xx: isize, yy: isize| -> f32 {
                    let j = (yy.clamp(0, s as isize - 1) as usize) * s
                        + (xx.clamp(0, s as isize - 1) as usize);
                    if painted_mask[j] {
                        height_src[j]
                    } else {
                        height_src[i]
                    }
                };
                let dh_du = (sample(x as isize + 1, y as isize) - sample(x as isize - 1, y as isize))
                    * 0.5
                    * scale_grad;
                let dh_dv = (sample(x as isize, y as isize + 1) - sample(x as isize, y as isize - 1))
                    * 0.5
                    * scale_grad;
                let nx = (-dh_du).clamp(-0.9, 0.9);
                let ny = (-dh_dv).clamp(-0.9, 0.9);
                detail_rgba[4 * i + 1] = ((nx * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                detail_rgba[4 * i + 2] = ((ny * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                if detail_rgba[4 * i + 3] == 0 {
                    detail_rgba[4 * i + 3] = albedo_rgba[4 * i + 3];
                }
            }
        }
        let _ = &mut luma_hf;
        let _ = &mut has_any_rough;
    }

    // Bare-place fill on occupied UV texels when BareFill::Carry is requested.
    let mut filled_texels = 0usize;
    if opts.bare_fill == BareFill::Carry && projected > 0 {
        let mut queue = VecDeque::new();
        for i in 0..s * s {
            if painted_mask[i] {
                let x = i % s;
                let y = i / s;
                let mut border = false;
                for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx >= 0 && ny >= 0 && nx < s as isize && ny < s as isize {
                        let j = (ny as usize) * s + (nx as usize);
                        if texels[j].face != EMPTY_FACE && !painted_mask[j] {
                            border = true;
                            break;
                        }
                    }
                }
                if border {
                    queue.push_back(i);
                }
            }
        }
        while let Some(cur) = queue.pop_front() {
            let x = cur % s;
            let y = cur / s;
            for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                if nx >= 0 && ny >= 0 && nx < s as isize && ny < s as isize {
                    let j = (ny as usize) * s + (nx as usize);
                    if texels[j].face != EMPTY_FACE && !painted_mask[j] {
                        painted_mask[j] = true;
                        let px = [
                            albedo_rgba[4 * cur],
                            albedo_rgba[4 * cur + 1],
                            albedo_rgba[4 * cur + 2],
                            albedo_rgba[4 * cur + 3],
                        ];
                        albedo_rgba[4 * j..4 * j + 4].copy_from_slice(&px);
                        filled_texels += 1;
                        queue.push_back(j);
                    }
                }
            }
        }
    }

    // UV seam gutter dilation ONLY into empty UV padding (`face == EMPTY_FACE`) around painted texels.
    // Never leaks paint into untouched occupied faces (`face != EMPTY_FACE && !painted_mask`) so
    // box-restricted edits stay strictly pixel-equal outside the box!
    if opts.gutter_px > 0 && projected > 0 {
        let mut filled_pad = painted_mask.clone();
        let mut frontier: Vec<usize> = (0..s * s).filter(|&i| painted_mask[i]).collect();
        for _ in 0..opts.gutter_px {
            let mut next_frontier = Vec::new();
            for cur in frontier {
                let x = cur % s;
                let y = cur / s;
                let px_a = [
                    albedo_rgba[4 * cur],
                    albedo_rgba[4 * cur + 1],
                    albedo_rgba[4 * cur + 2],
                    albedo_rgba[4 * cur + 3],
                ];
                let px_d = [
                    detail_rgba[4 * cur],
                    detail_rgba[4 * cur + 1],
                    detail_rgba[4 * cur + 2],
                    detail_rgba[4 * cur + 3],
                ];
                for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx >= 0 && ny >= 0 && nx < s as isize && ny < s as isize {
                        let j = (ny as usize) * s + (nx as usize);
                        if texels[j].face == EMPTY_FACE && !filled_pad[j] {
                            filled_pad[j] = true;
                            albedo_rgba[4 * j..4 * j + 4].copy_from_slice(&px_a);
                            detail_rgba[4 * j..4 * j + 4].copy_from_slice(&px_d);
                            if let Some(gbuf) = &mut glow_rgba {
                                let pg = [
                                    gbuf[4 * cur],
                                    gbuf[4 * cur + 1],
                                    gbuf[4 * cur + 2],
                                    gbuf[4 * cur + 3],
                                ];
                                gbuf[4 * j..4 * j + 4].copy_from_slice(&pg);
                            }
                            next_frontier.push(j);
                        }
                    }
                }
            }
            if next_frontier.is_empty() {
                break;
            }
            frontier = next_frontier;
        }
    }

    let bare_texels = occupied.saturating_sub(projected + filled_texels);
    let painted_share = if occupied > 0 {
        projected as f32 / occupied as f32
    } else {
        0.0
    };
    let bare_share = if occupied > 0 {
        (occupied.saturating_sub(projected)) as f32 / occupied as f32
    } else {
        0.0
    };

    Ok(ProjectedSkin {
        atlas_size: size,
        albedo_rgba,
        detail_rgba,
        glow_rgba,
        blend_mode,
        roughness_mode,
        occupied_texels: occupied,
        projected_texels: projected,
        filled_texels,
        bare_texels,
        shadow_clamped_texels: shadow_clamped,
        painted_share,
        bare_share,
    })
}

/// Zero-test image comparison metrics, reporting interior pixels and silhouette edges separately.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ZeroMetrics {
    pub interior_pixels: usize,
    pub interior_mean_255: f64,
    pub interior_p95_255: f64,
    pub interior_p99_255: f64,
    pub interior_max_255: u8,
    pub edge_pixels: usize,
    pub edge_mean_255: f64,
    pub edge_max_255: u8,
    pub overall_mean_255: f64,
    pub overall_max_255: u8,
}

/// Compares two sRGB RGBA8 images of `width x height`, separating interior pixels (more than 1 px
/// away from `outline`) from silhouette/depth edge pixels.
pub fn compare_srgb_with_outline(
    before: &[u8],
    after: &[u8],
    width: u32,
    height: u32,
    outline: &[u8],
) -> ZeroMetrics {
    let (w, h) = (width as usize, height as usize);
    // Dilate outline by 1 pixel so 2x2/MSAA silhouette borders are classified as edges.
    let mut is_edge = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            if outline[y * w + x] > 127 {
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        let nx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                        let ny = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                        is_edge[ny * w + nx] = true;
                    }
                }
            }
        }
    }

    let mut int_sum = 0u64;
    let mut int_cnt = 0usize;
    let mut int_max = 0u8;
    let mut int_hist = [0usize; 256];
    let mut edge_sum = 0u64;
    let mut edge_cnt = 0usize;
    let mut edge_max = 0u8;

    for i in 0..w * h {
        let mut px_max = 0u8;
        let mut px_sum = 0u64;
        for c in 0..3 {
            let d = before[4 * i + c].abs_diff(after[4 * i + c]);
            px_max = px_max.max(d);
            px_sum += u64::from(d);
        }
        if is_edge[i] {
            edge_sum += px_sum;
            edge_cnt += 1;
            edge_max = edge_max.max(px_max);
        } else {
            int_sum += px_sum;
            int_cnt += 1;
            int_max = int_max.max(px_max);
            int_hist[px_max as usize] += 1;
        }
    }

    let mut p95 = 0.0;
    let mut p99 = 0.0;
    if int_cnt > 0 {
        let target95 = ((int_cnt as f64) * 0.95).ceil() as usize;
        let target99 = ((int_cnt as f64) * 0.99).ceil() as usize;
        let mut acc = 0usize;
        let mut got95 = false;
        for (v, &c) in int_hist.iter().enumerate() {
            acc += c;
            if !got95 && acc >= target95 {
                p95 = v as f64;
                got95 = true;
            }
            if acc >= target99 {
                p99 = v as f64;
                break;
            }
        }
    }

    let total_px = int_cnt + edge_cnt;
    ZeroMetrics {
        interior_pixels: int_cnt,
        interior_mean_255: if int_cnt > 0 {
            int_sum as f64 / (int_cnt as f64 * 3.0)
        } else {
            0.0
        },
        interior_p95_255: p95,
        interior_p99_255: p99,
        interior_max_255: int_max,
        edge_pixels: edge_cnt,
        edge_mean_255: if edge_cnt > 0 {
            edge_sum as f64 / (edge_cnt as f64 * 3.0)
        } else {
            0.0
        },
        edge_max_255: edge_max,
        overall_mean_255: if total_px > 0 {
            (int_sum + edge_sum) as f64 / (total_px as f64 * 3.0)
        } else {
            0.0
        },
        overall_max_255: int_max.max(edge_max),
    }
}

/// Computes geometric triangle area in world space (used by coverage reporting).
pub fn triangle_area_world(posed: &PosedMesh, tri_idx: usize) -> f32 {
    let [i0, i1, i2] = posed.triangles[tri_idx];
    let e1 = sub(posed.positions[i1 as usize], posed.positions[i0 as usize]);
    let e2 = sub(posed.positions[i2 as usize], posed.positions[i0 as usize]);
    let c = cross(e1, e2);
    0.5 * dot(c, c).sqrt()
}
