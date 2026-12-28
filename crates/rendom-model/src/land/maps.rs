//! Per-ring texture baking (albedo, tangent-space normal with micro-ripples/grain,
//! roughness, horizon-angle AO) and standalone mask + 16-bit heightmap PNG export.

use crate::land::height::{DualHeightField, perlin2, smoothstep};
use crate::land::spec::{LandSpec, ResolvedMaterial, RingConfig};
use crate::{png, save};
use rayon::prelude::*;
use rendom_core::{Error, Failure};
use rendom_mesh::{Beyond, Material, Paint, Picture};
use std::path::Path;

#[inline]
fn linear_to_srgb_u8(x: f32) -> u8 {
    let c = x.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

#[inline]
fn unorm_u8(x: f32) -> u8 {
    (x.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// Multi-direction horizon-angle ambient occlusion in `[0, 1]` (`1` = fully open sky).
fn horizon_ao(hf: &DualHeightField, x: f32, y: f32, z0: f32, step_m: f32) -> f32 {
    const DIRS: [[f32; 2]; 8] = [
        [1.0, 0.0],
        [0.707_106_8, 0.707_106_8],
        [0.0, 1.0],
        [-0.707_106_8, 0.707_106_8],
        [-1.0, 0.0],
        [-0.707_106_8, -0.707_106_8],
        [0.0, -1.0],
        [0.707_106_8, -0.707_106_8],
    ];
    let mut vis_sum = 0.0f32;
    for dir in &DIRS {
        let mut max_sin = 0.0f32;
        let mut dist = step_m;
        for _ in 0..5 {
            let dz = hf.height_at(x + dir[0] * dist, y + dir[1] * dist) - z0;
            if dz > 0.0 {
                let sin_h = dz / (dz * dz + dist * dist).sqrt();
                max_sin = max_sin.max(sin_h);
            }
            dist *= 2.0;
        }
        vis_sum += 1.0 - max_sin;
    }
    (vis_sum / 8.0).clamp(0.0, 1.0)
}

/// Two-scale wind-aligned sinuous ripple normal perturbation (in world `[gx, gy]` slope units).
/// Combines medium-scale desert megaripples (`2.8 * wavelength`, readable 15-150 m out in both
/// `fast` and `final`) with crisp close-up ripples (`wavelength`), auto-attenuated near Nyquist
/// (`texel_m`) and fading cleanly to zero on avalanche slip faces (`> 26 deg`).
fn sand_ripple_grad(
    x: f32,
    y: f32,
    wind_dir: [f32; 2],
    wavelength: f32,
    strength: f32,
    slope_deg: f32,
    wind_mask: f32,
    texel_m: f32,
    seed: u32,
) -> [f32; 2] {
    if wavelength <= 0.02 || strength <= 1e-4 {
        return [0.0, 0.0];
    }
    // Real wind ripples vanish on avalanche slip faces (> 26 deg) and sheltered lee troughs.
    let slip_fade = 1.0 - smoothstep(18.0, 28.0, slope_deg);
    let lee_fade = smoothstep(0.18, 0.50, wind_mask);
    let mask = slip_fade * lee_fade;
    if mask <= 1e-3 {
        return [0.0, 0.0];
    }
    let u = x * wind_dir[0] + y * wind_dir[1];
    let v = -x * wind_dir[1] + y * wind_dir[0];

    let mut du = 0.0f32;
    // 1. Medium-scale wind megaripples (~2.8x wavelength): crisp across 15-180 m without Nyquist washout.
    let mega_wl = wavelength * 2.8;
    let nyq_mega = smoothstep(texel_m * 2.2, texel_m * 4.5, mega_wl);
    if nyq_mega > 0.01 {
        let wav = perlin2(u / (mega_wl * 6.5), v / (mega_wl * 5.0), seed + 863) * 0.95
            + perlin2(u / (mega_wl * 18.0), v / (mega_wl * 14.0), seed + 877) * 1.5;
        let ph = (u / mega_wl) * std::f32::consts::TAU + wav;
        du += (ph.cos() + 0.36 * (2.0 * ph).cos()) * 0.34 * nyq_mega;
    }
    // 2. Fine wind ripples at exact `wavelength` for near-camera grain.
    let nyq_fine = smoothstep(texel_m * 2.2, texel_m * 4.5, wavelength);
    if nyq_fine > 0.01 {
        let wav = perlin2(u / (wavelength * 7.5), v / (wavelength * 6.0), seed + 881) * 0.85
            + perlin2(u / (wavelength * 22.0), v / (wavelength * 18.0), seed + 911) * 1.4;
        let ph = (u / wavelength) * std::f32::consts::TAU + wav;
        du += (ph.cos() + 0.32 * (2.0 * ph).cos()) * 0.42 * nyq_fine;
    }
    du *= strength * mask;
    [du * wind_dir[0], du * wind_dir[1]]
}

/// Baked per-ring pictures & glTF material ready to attach to a [`rendom_mesh::Mesh`].
pub struct BakedRingTextures {
    pub material: Material,
    pub albedo: Picture,
    pub normal: Picture,
    pub rough: Picture,
    pub ao: Picture,
}

/// Bakes albedo, tangent-space normal, metallicRoughness, and horizon AO textures for one ring.
pub fn bake_ring_textures(
    spec: &LandSpec,
    hf: &DualHeightField,
    ring: &RingConfig,
    uv_bounds: [f32; 4],
    mat: ResolvedMaterial,
    first_picture_idx: u32,
) -> BakedRingTextures {
    let size = ring.texture_size as usize;
    let bw = (uv_bounds[2] - uv_bounds[0]).max(1e-3);
    let bh = (uv_bounds[3] - uv_bounds[1]).max(1e-3);
    let texel_m = (bw.max(bh)) / size.max(1) as f32;
    let ripple_wl = ring.ripple_wavelength.unwrap_or(mat.ripple_wavelength);
    // Avoid aliasing ripples finer than 2.5 texels (fade smoothly on distant rings!).
    let ripple_nyquist = if ripple_wl > 0.0 {
        smoothstep(texel_m * 1.8, texel_m * 4.5, ripple_wl)
    } else {
        0.0
    };
    let ripple_str = ring.ripple_strength.unwrap_or(mat.ripple_strength) * ripple_nyquist;
    let ao_step = (texel_m * 2.5).max(1.5);

    let mut albedo_px = vec![0u8; size * size * 4];
    let mut normal_px = vec![0u8; size * size * 4];
    let mut rough_px = vec![0u8; size * size * 4];
    let mut ao_px = vec![0u8; size * size * 4];

    // Parallel row baking.
    let rows: Vec<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>)> = (0..size)
        .into_par_iter()
        .map(|py| {
            let mut a_row = vec![0u8; size * 4];
            let mut n_row = vec![0u8; size * 4];
            let mut r_row = vec![0u8; size * 4];
            let mut o_row = vec![0u8; size * 4];
            // UV v=0 is top (+Y north).
            let v = (py as f32 + 0.5) / size as f32;
            let y = uv_bounds[1] + (1.0 - v) * bh;
            for px in 0..size {
                let u = (px as f32 + 0.5) / size as f32;
                let x = uv_bounds[0] + u * bw;
                let z = hf.height_at(x, y);
                let eps = texel_m.max(hf.sample_eps(x, y) * 0.5);
                let [gx_base, gy_base] = hf.gradient_at(x, y, eps);
                let inv_len = 1.0 / (gx_base * gx_base + gy_base * gy_base + 1.0).sqrt();
                let n_macro = [-gx_base * inv_len, -gy_base * inv_len, inv_len];
                let slope_deg = n_macro[2].clamp(0.0, 1.0).acos().to_degrees();
                let [slope_m, height_m, wet_m, wind_m] = hf.masks_at(x, y, eps);

                // Micro-detail normal perturbation (sand ripples or fine rock strata grain).
                let [rgx, rgy] = sand_ripple_grad(
                    x,
                    y,
                    hf.wind_dir,
                    ripple_wl,
                    ripple_str,
                    slope_deg,
                    wind_m,
                    texel_m,
                    spec.seed,
                );
                let grain_scale = (texel_m * 6.0).max(0.8);
                let grain = perlin2(x / grain_scale, y / grain_scale, spec.seed + 503);
                // Gate strata micro-relief strictly to steep exposed rock faces (> 34 deg)
                // so lower grassy/scree slopes never show faint horizontal contour steps!
                let micro_rock = if mat.strata_strength > 0.0 && mat.strata_scale > 0.1 {
                    let dip = 0.14 * x - 0.06 * y;
                    let st = (((z + dip) / mat.strata_scale) * std::f32::consts::TAU
                        + 0.65 * perlin2(x / (mat.strata_scale * 12.0), y / (mat.strata_scale * 12.0), spec.seed + 613))
                        .cos();
                    st * mat.strata_strength * 0.28 * smoothstep(34.0, 52.0, slope_deg)
                } else {
                    0.0
                };
                let dgx = rgx + micro_rock * gx_base.signum();
                let dgy = rgy + micro_rock * gy_base.signum();

                // Project micro-perturbation into tangent space relative to vertex/macro normal:
                // Mesh UV tangent aligns with +X, bitangent with -Y (since v increases southward).
                // Our tangent-space normal encodes the fine perturbation on top of the smooth mesh normal!
                let n_fine_inv =
                    1.0 / ((gx_base + dgx).powi(2) + (gy_base + dgy).powi(2) + 1.0).sqrt();
                let n_world = [
                    -(gx_base + dgx) * n_fine_inv,
                    -(gy_base + dgy) * n_fine_inv,
                    n_fine_inv,
                ];
                // Construct exact orthonormal basis matching `meshMappedNormal` (T ~ +X, B ~ -Y, N = n_macro).
                let t_raw = [
                    1.0 - n_macro[0] * n_macro[0],
                    -n_macro[0] * n_macro[1],
                    -n_macro[0] * n_macro[2],
                ];
                let t_len = (t_raw[0] * t_raw[0] + t_raw[1] * t_raw[1] + t_raw[2] * t_raw[2])
                    .sqrt()
                    .max(1e-6);
                let t_vec = [t_raw[0] / t_len, t_raw[1] / t_len, t_raw[2] / t_len];
                // B = cross(N, T) flipped to point toward -Y (since dUV.y / dy < 0).
                let mut b_vec = [
                    n_macro[1] * t_vec[2] - n_macro[2] * t_vec[1],
                    n_macro[2] * t_vec[0] - n_macro[0] * t_vec[2],
                    n_macro[0] * t_vec[1] - n_macro[1] * t_vec[0],
                ];
                if b_vec[1] > 0.0 {
                    b_vec = [-b_vec[0], -b_vec[1], -b_vec[2]];
                }
                let nx_t = n_world[0] * t_vec[0] + n_world[1] * t_vec[1] + n_world[2] * t_vec[2];
                let ny_t = n_world[0] * b_vec[0] + n_world[1] * b_vec[1] + n_world[2] * b_vec[2];
                let nz_t = (n_world[0] * n_macro[0]
                    + n_world[1] * n_macro[1]
                    + n_world[2] * n_macro[2])
                    .max(0.05);

                let ao = horizon_ao(hf, x, y, z, ao_step);

                // Biome colour blending from masks (height, slope, wind side, wetness, strata, snow).
                let mut col = lerp3(mat.colour_low, mat.colour_high, smoothstep(0.08, 0.88, height_m));
                col = lerp3(col, mat.colour_wind, 0.55 * smoothstep(0.52, 0.92, wind_m));
                col = lerp3(col, mat.colour_steep, smoothstep(0.24, 0.62, slope_m));
                col = lerp3(col, mat.colour_wet, 0.72 * smoothstep(0.15, 0.85, wet_m));

                if mat.strata_strength > 0.0 && mat.strata_scale > 0.1 {
                    let dip = 0.14 * x - 0.06 * y;
                    let band = 0.5
                        + 0.5
                            * (((z + dip) / mat.strata_scale) * std::f32::consts::TAU
                                + 0.65
                                    * perlin2(
                                        x / (mat.strata_scale * 12.0),
                                        y / (mat.strata_scale * 12.0),
                                        spec.seed + 709,
                                    ))
                                .sin();
                    let band_tint = 1.0 - mat.strata_strength * (0.35 - 0.55 * band) * smoothstep(34.0, 52.0, slope_deg);
                    col = [col[0] * band_tint, col[1] * band_tint, col[2] * band_tint];
                }

                if let Some(snow_z) = mat.snow_line {
                    // Geologically natural snow distribution:
                    // - Gullies & couloirs (wet_m + concave AO) collect deep snow tongues well below snow_z.
                    // - Shaded north/east slopes hold snow lower; sun-facing slopes melt higher.
                    // - Wind-exposed ridges (high wind_m + convex ridges) blow bare dark rock!
                    let macro_var = perlin2(x / 680.0, y / 680.0, spec.seed + 751) * 190.0
                        + perlin2(x / 180.0, y / 180.0, spec.seed + 757) * 95.0;
                    let gully_bonus = wet_m * 460.0 + (1.0 - ao).max(0.0) * 260.0;
                    let shade_bonus = (-0.52 * n_macro[0] + 0.58 * n_macro[1]) * 310.0;
                    let wind_scour = smoothstep(0.45, 0.92, wind_m) * 340.0;
                    let effective_z = z + macro_var + gully_bonus + shade_bonus - wind_scour + grain * 65.0;
                    let snow_alt = smoothstep(snow_z - 160.0, snow_z + 240.0, effective_z);
                    let snow_slope = 1.0 - smoothstep(30.0, 48.0, slope_deg);
                    let snow_amt = (snow_alt * snow_slope).clamp(0.0, 1.0);
                    col = lerp3(col, [0.85, 0.89, 0.96], snow_amt);
                }

                // When a `SunWeather` layer ran, visibly separate sun-baked weathered ochre scree
                // on lit faces from frost-locked cool rock & persistent snow on shaded faces!
                if let Some(sun_exp) = hf.sun_at(x, y) {
                    let warm_scree = [0.62, 0.42, 0.26];
                    let cool_crag = [0.22, 0.26, 0.34];
                    let frost_snow = [0.84, 0.89, 0.96];
                    let lit_w = smoothstep(0.42, 0.85, sun_exp);
                    let shade_w = 1.0 - smoothstep(0.06, 0.42, sun_exp);
                    col = lerp3(col, warm_scree, 0.48 * lit_w);
                    col = lerp3(col, cool_crag, 0.42 * shade_w);
                    let shade_snow = shade_w * smoothstep(0.28, 0.72, height_m) * (1.0 - smoothstep(42.0, 68.0, slope_deg));
                    col = lerp3(col, frost_snow, 0.85 * shade_snow);
                }

                // Subtle macro grain & baked crevice AO so troughs and gullies read richly.
                let var = 1.0 + 0.055 * grain;
                let ao_mul = 1.0 - mat.ao_strength * (1.0 - ao);
                col = [
                    col[0] * var * ao_mul,
                    col[1] * var * ao_mul,
                    col[2] * var * ao_mul,
                ];

                // Roughness: wetter valleys slightly glossier; wind-packed sand slightly smoother than loose slip face.
                let rough = (mat.roughness - 0.35 * wet_m - 0.05 * wind_m + 0.04 * grain)
                    .clamp(0.18, 0.98);

                let o = px * 4;
                a_row[o] = linear_to_srgb_u8(col[0]);
                a_row[o + 1] = linear_to_srgb_u8(col[1]);
                a_row[o + 2] = linear_to_srgb_u8(col[2]);
                a_row[o + 3] = 255;

                n_row[o] = unorm_u8(0.5 * nx_t + 0.5);
                n_row[o + 1] = unorm_u8(0.5 * ny_t + 0.5);
                n_row[o + 2] = unorm_u8(0.5 * nz_t + 0.5);
                n_row[o + 3] = 255;

                r_row[o] = unorm_u8(ao);
                r_row[o + 1] = unorm_u8(rough);
                r_row[o + 2] = 0; // non-metallic
                r_row[o + 3] = 255;

                let ao_u8 = unorm_u8(ao);
                o_row[o] = ao_u8;
                o_row[o + 1] = ao_u8;
                o_row[o + 2] = ao_u8;
                o_row[o + 3] = 255;
            }
            (a_row, n_row, r_row, o_row)
        })
        .collect();

    for (py, (a, n, r, o)) in rows.into_iter().enumerate() {
        let off = py * size * 4;
        albedo_px[off..off + size * 4].copy_from_slice(&a);
        normal_px[off..off + size * 4].copy_from_slice(&n);
        rough_px[off..off + size * 4].copy_from_slice(&r);
        ao_px[off..off + size * 4].copy_from_slice(&o);
    }

    let hold = [Beyond::Hold, Beyond::Hold];
    let s32 = [size as u32, size as u32];
    let albedo = Picture {
        name: format!("{}_albedo", ring.name),
        size: s32,
        pixels: albedo_px,
    };
    let normal = Picture {
        name: format!("{}_normal", ring.name),
        size: s32,
        pixels: normal_px,
    };
    let rough = Picture {
        name: format!("{}_rough", ring.name),
        size: s32,
        pixels: rough_px,
    };
    let ao = Picture {
        name: format!("{}_ao", ring.name),
        size: s32,
        pixels: ao_px,
    };
    let material = Material {
        name: format!("land_{}", ring.name),
        colour: [1.0; 4],
        rough: 1.0,
        metal: 0.0,
        glow: [0.0; 3],
        colour_picture: Some(Paint {
            picture: first_picture_idx,
            beyond: hold,
        }),
        rough_picture: Some(Paint {
            picture: first_picture_idx + 2,
            beyond: hold,
        }),
        glow_picture: None,
        normal_picture: Some((
            Paint {
                picture: first_picture_idx + 1,
                beyond: hold,
            },
            1.0,
        )),
        occlusion_picture: Some((
            Paint {
                picture: first_picture_idx + 3,
                beyond: hold,
            },
            mat.ao_strength,
        )),
        cut: None,
    };
    BakedRingTextures {
        material,
        albedo,
        normal,
        rough,
        ao,
    }
}

/// Bakes a dedicated volcanic basalt column texture atlas (512x512 albedo, normal, roughness, AO):
/// - Upper half (`v in [0.0, 0.48]`): rough dark black-brown basalt tops with coastal yellow-olive lichen patches.
/// - Lower half (`v in [0.50, 0.86]`): rough cracked dark volcanic column walls with horizontal cooling joints.
/// - Bottom band (`v in [0.86, 1.00]`): dark glossy wet splash zone where the sea touches the column bases.
pub fn bake_basalt_column_textures(seed: u32, first_picture_idx: u32) -> BakedRingTextures {
    let size = 512usize;
    let mut albedo_px = vec![0u8; size * size * 4];
    let mut normal_px = vec![0u8; size * size * 4];
    let mut rough_px = vec![0u8; size * size * 4];
    let mut ao_px = vec![0u8; size * size * 4];

    for py in 0..size {
        let v = (py as f32 + 0.5) / size as f32;
        for px in 0..size {
            let u = (px as f32 + 0.5) / size as f32;
            let o = (py * size + px) * 4;
            let n1 = perlin2(u * 14.0, v * 14.0, seed + 101);
            let n2 = perlin2(u * 38.0, v * 38.0, seed + 211);
            let n3 = perlin2(u * 92.0, v * 92.0, seed + 307);

            // Base volcanic black-brown basalt (linear dark charcoal-umber, rough & matte!).
            let base_v = (0.026 + 0.014 * n1 + 0.008 * n2 + 0.005 * n3).clamp(0.012, 0.065);
            let mut col = [base_v * 1.06, base_v * 0.98, base_v * 0.90];
            let mut rough = (0.91 + 0.06 * n2).clamp(0.80, 0.98);
            let mut ao_v = (0.88 + 0.10 * n1).clamp(0.55, 1.0);
            let nx = (0.18 * n2 + 0.14 * n3).clamp(-0.6, 0.6);
            let mut ny = (0.18 * perlin2(u * 38.0 + 7.1, v * 38.0, seed + 223) + 0.14 * n3).clamp(-0.6, 0.6);

            if v < 0.49 {
                // Column top cap + bevel region: pitted stone + crusty olive-ochre coastal lichen!
                let lic_n = 0.5 + 0.5 * perlin2(u * 9.0, v * 9.0, seed + 409)
                    + 0.35 * perlin2(u * 26.0, v * 26.0, seed + 419);
                let lic = smoothstep(0.62, 0.84, lic_n);
                let lic_col = [0.13 + 0.04 * n2, 0.15 + 0.04 * n1, 0.055 + 0.02 * n2];
                col = lerp3(col, lic_col, lic * 0.82);
                rough = (rough + 0.05 * lic).min(0.98);
            } else {
                // Column vertical wall: horizontal cooling-joint cracks across every column!
                let warp = perlin2(u * 6.0, v * 12.0, seed + 503) * 0.012;
                let crack_coord = ((v - 0.50 + warp) * 26.0).fract();
                let dist_crack = crack_coord.min(1.0 - crack_coord);
                // Secondary finer horizontal micro-fractures.
                let crack2 = ((v - 0.50 - warp * 0.7) * 58.0 + 0.3).fract();
                let dist2 = crack2.min(1.0 - crack2);
                let crack_mask = (1.0 - smoothstep(0.015, 0.075, dist_crack))
                    .max(0.55 * (1.0 - smoothstep(0.01, 0.045, dist2)));
                // Darken crevice & etch strong horizontal crack normal!
                let dark = 1.0 - 0.76 * crack_mask;
                col = [col[0] * dark, col[1] * dark, col[2] * dark];
                ao_v *= 1.0 - 0.60 * crack_mask;
                let side_sign = if crack_coord < 0.5 { 1.0 } else { -1.0 };
                ny = (ny + side_sign * crack_mask * 0.82).clamp(-0.92, 0.92);

                // Dark glossy wet waterline band near the bottom of sea-touched columns (`v > 0.84`).
                let wet_edge = 0.84 + 0.03 * perlin2(u * 10.0, v * 4.0, seed + 601);
                let wet = smoothstep(wet_edge, wet_edge + 0.055, v);
                if wet > 0.001 {
                    let wet_dark = 1.0 - 0.62 * wet;
                    col = [col[0] * wet_dark, col[1] * wet_dark, col[2] * wet_dark];
                    rough = rough * (1.0 - wet) + 0.14 * wet;
                }
            }

            let nz = (1.0 - (nx * nx + ny * ny).min(0.94)).sqrt();
            albedo_px[o] = linear_to_srgb_u8(col[0]);
            albedo_px[o + 1] = linear_to_srgb_u8(col[1]);
            albedo_px[o + 2] = linear_to_srgb_u8(col[2]);
            albedo_px[o + 3] = 255;

            normal_px[o] = unorm_u8(0.5 * nx + 0.5);
            normal_px[o + 1] = unorm_u8(0.5 * ny + 0.5);
            normal_px[o + 2] = unorm_u8(0.5 * nz + 0.5);
            normal_px[o + 3] = 255;

            let ao8 = unorm_u8(ao_v);
            rough_px[o] = ao8;
            rough_px[o + 1] = unorm_u8(rough);
            rough_px[o + 2] = 0; // non-metallic volcanic rock!
            rough_px[o + 3] = 255;

            ao_px[o] = ao8;
            ao_px[o + 1] = ao8;
            ao_px[o + 2] = ao8;
            ao_px[o + 3] = 255;
        }
    }

    let wrap = [Beyond::Repeat, Beyond::Hold];
    let s32 = [size as u32, size as u32];
    let albedo = Picture { name: "basalt_col_albedo".to_owned(), size: s32, pixels: albedo_px };
    let normal = Picture { name: "basalt_col_normal".to_owned(), size: s32, pixels: normal_px };
    let rough = Picture { name: "basalt_col_rough".to_owned(), size: s32, pixels: rough_px };
    let ao = Picture { name: "basalt_col_ao".to_owned(), size: s32, pixels: ao_px };
    let material = Material {
        name: "land_basalt_columns".to_owned(),
        colour: [1.0, 1.0, 1.0, 1.0],
        rough: 1.0,
        metal: 0.0,
        glow: [0.0; 3],
        colour_picture: Some(Paint { picture: first_picture_idx, beyond: wrap }),
        normal_picture: Some((Paint { picture: first_picture_idx + 1, beyond: wrap }, 1.0)),
        rough_picture: Some(Paint { picture: first_picture_idx + 2, beyond: wrap }),
        occlusion_picture: Some((Paint { picture: first_picture_idx + 3, beyond: wrap }, 1.0)),
        glow_picture: None,
        cut: None,
    };
    BakedRingTextures { material, albedo, normal, rough, ao }
}

/// Writes a true 16-bit grayscale PNG heightmap (`[z_min, z_max] -> [0, 65535]`).
pub fn write_height16_png(path: &Path, hf: &DualHeightField, size: u32) -> Result<(), Error> {
    let s = size as usize;
    let b = hf.macro_grid.bounds;
    let bw = (b[2] - b[0]).max(1e-3);
    let bh = (b[3] - b[1]).max(1e-3);
    let span = (hf.z_max - hf.z_min).max(1e-3);
    let mut raw = vec![0u8; s * s * 2];
    for py in 0..s {
        let v = (py as f32 + 0.5) / s as f32;
        let y = b[1] + (1.0 - v) * bh;
        for px in 0..s {
            let u = (px as f32 + 0.5) / s as f32;
            let x = b[0] + u * bw;
            let z = hf.height_at(x, y);
            let q = (((z - hf.z_min) / span).clamp(0.0, 1.0) * 65535.0).round() as u16;
            let off = (py * s + px) * 2;
            let bytes = q.to_be_bytes();
            raw[off] = bytes[0];
            raw[off + 1] = bytes[1];
        }
    }
    let mut out = Vec::new();
    let mut enc = png::Encoder::new(&mut out, size, size);
    enc.set_color(png::ColorType::Grayscale);
    enc.set_depth(png::BitDepth::Sixteen);
    let err = |e: png::EncodingError| {
        Error::new(
            Failure::Engine,
            "model.png",
            e.to_string(),
            "check output map path",
        )
    };
    let mut writer = enc.write_header().map_err(err)?;
    writer.write_image_data(&raw).map_err(err)?;
    writer.finish().map_err(err)?;
    save(path, &out)
}

/// Exports standalone terrain mask PNGs (`mask_slope.png`, `mask_height.png`,
/// `mask_wetness.png`, `mask_wind.png`, `masks_rgba.png`), `height16.png`, and per-ring
/// normal/AO/albedo maps into `dir`.
pub fn export_maps_dir(
    dir: &Path,
    hf: &DualHeightField,
    baked: &[BakedRingTextures],
    ring_names: &[String],
    mask_size: u32,
) -> Result<Vec<String>, Error> {
    std::fs::create_dir_all(dir).map_err(|e| {
        Error::new(
            Failure::Engine,
            "model.write",
            format!("{}: {e}", dir.display()),
            "check the --maps directory",
        )
    })?;
    let mut written = Vec::new();

    // 1. 16-bit heightmap.
    let h16_path = dir.join("height16.png");
    write_height16_png(&h16_path, hf, mask_size)?;
    written.push("height16.png".to_owned());

    // 2. Four masks over the full world bounds: slope, height, wetness, wind side.
    let s = mask_size as usize;
    let b = hf.macro_grid.bounds;
    let bw = (b[2] - b[0]).max(1e-3);
    let bh = (b[3] - b[1]).max(1e-3);
    let eps = (bw.max(bh) / s.max(1) as f32).max(0.5);

    let mut m_slope = vec![0u8; s * s * 4];
    let mut m_height = vec![0u8; s * s * 4];
    let mut m_wet = vec![0u8; s * s * 4];
    let mut m_wind = vec![0u8; s * s * 4];
    let mut m_rgba = vec![0u8; s * s * 4];

    for py in 0..s {
        let v = (py as f32 + 0.5) / s as f32;
        let y = b[1] + (1.0 - v) * bh;
        for px in 0..s {
            let u = (px as f32 + 0.5) / s as f32;
            let x = b[0] + u * bw;
            let [sl, ht, wt, wn] = hf.masks_at(x, y, eps);
            let o = (py * s + px) * 4;
            let s8 = unorm_u8(sl);
            let h8 = unorm_u8(ht);
            let w8 = unorm_u8(wt);
            let n8 = unorm_u8(wn);
            m_slope[o..o + 4].copy_from_slice(&[s8, s8, s8, 255]);
            m_height[o..o + 4].copy_from_slice(&[h8, h8, h8, 255]);
            m_wet[o..o + 4].copy_from_slice(&[w8, w8, w8, 255]);
            m_wind[o..o + 4].copy_from_slice(&[n8, n8, n8, 255]);
            m_rgba[o..o + 4].copy_from_slice(&[s8, h8, w8, n8]);
        }
    }

    let dim = [mask_size, mask_size];
    for (name, buf) in [
        ("mask_slope.png", &m_slope),
        ("mask_height.png", &m_height),
        ("mask_wetness.png", &m_wet),
        ("mask_wind.png", &m_wind),
        ("masks_rgba.png", &m_rgba),
    ] {
        save(&dir.join(name), &png(dim, buf)?)?;
        written.push(name.to_owned());
    }

    // 3. Per-ring baked normal, AO, and albedo maps.
    for (ring_tex, rname) in baked.iter().zip(ring_names) {
        for (suffix, pic) in [
            ("normal", &ring_tex.normal),
            ("ao", &ring_tex.ao),
            ("albedo", &ring_tex.albedo),
        ] {
            let fname = format!("{rname}_{suffix}.png");
            save(&dir.join(&fname), &png(pic.size, &pic.pixels)?)?;
            written.push(fname);
        }
    }

    Ok(written)
}
