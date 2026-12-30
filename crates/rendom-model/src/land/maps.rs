//! Per-ring texture baking (albedo, tangent-space normal with micro-ripples/grain,
//! roughness, horizon-angle AO) and standalone mask + 16-bit heightmap PNG export.

use crate::land::height::{DualHeightField, multi_noise, perlin2, smoothstep};
use crate::land::spec::{LandSpec, MaterialPreset, NoiseMode, ResolvedMaterial, RingConfig};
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

/// Realistic 8-15 cm aeolian wind ripples (in world `[gx, gy]` slope units):
/// - Forks and merges organically (Y-junction bifurcations from two slightly angled warped wave trains)
/// - Turns smoothly with the local dune slope (cross-slope wind deflection)
/// - Vanishes cleanly on avalanche slip faces (`> 18..24 deg`) and shaded lee hollows
/// - Fades smoothly toward the outer boundary of tight foreground rings (`ring_fade`) so ripples
///   read crisply within ~30 m and dissolve into silky fine sand grain beyond (never corduroy stripes!).
#[allow(clippy::too_many_arguments)]
fn sand_ripple_grad(
    x: f32,
    y: f32,
    wind_dir: [f32; 2],
    gx_base: f32,
    gy_base: f32,
    wavelength: f32,
    strength: f32,
    slope_deg: f32,
    wind_mask: f32,
    texel_m: f32,
    ring_fade: f32,
    seed: u32,
) -> [f32; 2] {
    if wavelength <= 0.02 || strength <= 1e-4 || ring_fade <= 1e-3 {
        return [0.0, 0.0];
    }
    // Auto-fade cleanly before Nyquist aliasing so distant rings never turn into wide corduroy stripes.
    let nyq = smoothstep(texel_m * 1.9, texel_m * 3.8, wavelength);
    if nyq <= 1e-3 {
        return [0.0, 0.0];
    }
    // Real wind ripples vanish cleanly on glassy avalanche slip faces (> 18..24 deg) and lee hollows.
    let slip_fade = 1.0 - smoothstep(16.5, 23.5, slope_deg);
    let lee_fade = smoothstep(0.12, 0.45, wind_mask);
    let mask = slip_fade * lee_fade * nyq * ring_fade;
    if mask <= 1e-3 {
        return [0.0, 0.0];
    }

    // Turn ripples gracefully with the dune slope (deflect wind slightly along contour / up-slope curve).
    let g_len = (gx_base * gx_base + gy_base * gy_base).sqrt();
    let dir = if g_len > 0.03 {
        let mut sx = gx_base / g_len;
        let mut sy = gy_base / g_len;
        if sx * wind_dir[0] + sy * wind_dir[1] < 0.0 {
            sx = -sx;
            sy = -sy;
        }
        let deflect = 0.28 * smoothstep(2.0, 15.0, slope_deg);
        let dx = wind_dir[0] * (1.0 - deflect) + sx * deflect;
        let dy = wind_dir[1] * (1.0 - deflect) + sy * deflect;
        let dl = (dx * dx + dy * dy).sqrt().max(1e-5);
        [dx / dl, dy / dl]
    } else {
        wind_dir
    };

    let u = x * dir[0] + y * dir[1];
    let v = -x * dir[1] + y * dir[0];

    // One single domain-warped wave family across the wind (long continuous sinuous lines that
    // naturally curve & fork via smooth phase drift, NEVER a crossed diamond waffle grid!).
    let warp = perlin2(u / (wavelength * 9.5), v / (wavelength * 18.0), seed + 881) * 2.4
        + perlin2(u / (wavelength * 28.0), v / (wavelength * 42.0), seed + 911) * 3.6;
    let ph = (u / wavelength) * std::f32::consts::TAU + warp;
    // Asymmetric aeolian ripple profile (gentle windward rise, crisp mini-lee facet)
    let wave = ph.cos() + 0.35 * (2.0 * ph - 0.5).cos();
    let patch_amp = 0.35
        + 0.65
            * smoothstep(
                -0.45,
                0.65,
                perlin2(u / (wavelength * 28.0), v / (wavelength * 36.0), seed + 937),
            );
    let du = wave * 0.34 * patch_amp * strength * mask;
    [du * dir[0], du * dir[1]]
}

/// Baked per-ring pictures & glTF material ready to attach to a [`rendom_mesh::Mesh`].
pub struct BakedRingTextures {
    pub material: Material,
    pub albedo: Picture,
    pub normal: Picture,
    pub rough: Picture,
    pub ao: Picture,
}

/// Decoded RGB normal picture used to blend photo-like rock micro-normals onto steep cliffs.
struct NormalTile {
    width: usize,
    height: usize,
    /// Packed tangent-space `[nx, ny, nz]` in `[-1, 1]`.
    normals: Vec<[f32; 3]>,
}

impl NormalTile {
    fn load(path: &Path) -> Option<Self> {
        let bytes = std::fs::read(path).ok()?;
        let dec = png::Decoder::new(std::io::Cursor::new(&bytes));
        let mut reader = dec.read_info().ok()?;
        let mut buf = vec![0u8; reader.output_buffer_size()];
        let info = reader.next_frame(&mut buf).ok()?;
        let w = info.width as usize;
        let h = info.height as usize;
        let ch = match info.color_type {
            png::ColorType::Rgb => 3,
            png::ColorType::Rgba => 4,
            _ => return None,
        };
        if info.bit_depth != png::BitDepth::Eight {
            return None;
        }
        let mut normals = Vec::with_capacity(w * h);
        for i in 0..w * h {
            let o = i * ch;
            let nx = (buf[o] as f32 / 255.0) * 2.0 - 1.0;
            let ny = (buf[o + 1] as f32 / 255.0) * 2.0 - 1.0;
            let nz = ((buf[o + 2] as f32 / 255.0) * 2.0 - 1.0).max(0.05);
            normals.push([nx, ny, nz]);
        }
        Some(Self { width: w, height: h, normals })
    }

    fn sample(&self, u: f32, v: f32) -> [f32; 3] {
        let u = u.rem_euclid(1.0);
        let v = v.rem_euclid(1.0);
        let fx = u * self.width as f32;
        let fy = v * self.height as f32;
        let x0 = (fx.floor() as usize) % self.width;
        let y0 = (fy.floor() as usize) % self.height;
        let x1 = (x0 + 1) % self.width;
        let y1 = (y0 + 1) % self.height;
        let tx = fx - fx.floor();
        let ty = fy - fy.floor();
        let a = self.normals[y0 * self.width + x0];
        let b = self.normals[y0 * self.width + x1];
        let c = self.normals[y1 * self.width + x0];
        let d = self.normals[y1 * self.width + x1];
        let lerp = |p: f32, q: f32, t: f32| p + (q - p) * t;
        [
            lerp(lerp(a[0], b[0], tx), lerp(c[0], d[0], tx), ty),
            lerp(lerp(a[1], b[1], tx), lerp(c[1], d[1], tx), ty),
            lerp(lerp(a[2], b[2], tx), lerp(c[2], d[2], tx), ty),
        ]
    }
}

/// Bakes albedo, tangent-space normal, metallicRoughness, and horizon AO textures for one ring.
pub fn bake_ring_textures(
    spec: &LandSpec,
    base_dir: &Path,
    hf: &DualHeightField,
    ring: &RingConfig,
    uv_bounds: [f32; 4],
    mat: ResolvedMaterial,
    first_picture_idx: u32,
) -> BakedRingTextures {
    let rock_tile = spec.material.rock_normal_file.as_ref().and_then(|f| {
        let p = if Path::new(f).is_absolute() {
            std::path::PathBuf::from(f)
        } else {
            base_dir.join(f)
        };
        NormalTile::load(&p)
    });
    let rock_tile_scale = spec.material.rock_normal_scale.unwrap_or(28.0).max(1.0);
    let rock_tile_strength = spec.material.rock_normal_strength.unwrap_or(0.85).clamp(0.0, 2.0);
    let is_mountain = spec.material.preset == MaterialPreset::Mountain;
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

                // Smooth radial fade toward the outer edge of tight foreground rings (so ripples
                // dissolve invisibly into silky sand grain around ~30 m with zero ring seam!).
                let ring_cx = 0.5 * (uv_bounds[0] + uv_bounds[2]);
                let ring_cy = 0.5 * (uv_bounds[1] + uv_bounds[3]);
                let ring_r = 0.5 * bw.min(bh).max(1e-3);
                let dist_norm = ((x - ring_cx).hypot(y - ring_cy)) / ring_r;
                let ring_fade = if ring.radius <= 80.0 {
                    1.0 - smoothstep(0.58, 0.96, dist_norm)
                } else {
                    1.0
                };

                // Micro-detail normal perturbation (forking slope-turning sand ripples or fine grain).
                let [rgx, rgy] = sand_ripple_grad(
                    x,
                    y,
                    hf.wind_dir,
                    gx_base,
                    gy_base,
                    ripple_wl,
                    ripple_str,
                    slope_deg,
                    wind_m,
                    texel_m,
                    ring_fade,
                    spec.seed,
                );
                let grain_scale = (texel_m * 6.0).max(0.8);
                let grain = perlin2(x / grain_scale, y / grain_scale, spec.seed + 503);
                let ao = horizon_ao(hf, x, y, z, ao_step);

                // Compute snow amount first so rock strata and micro-fractures NEVER paint over snow or grass!
                let snow_amt = if let Some(snow_z) = mat.snow_line {
                    let macro_var = perlin2(x / 680.0, y / 680.0, spec.seed + 751) * 190.0
                        + perlin2(x / 180.0, y / 180.0, spec.seed + 757) * 95.0;
                    let gully_bonus = wet_m * 480.0 + (1.0 - ao).max(0.0) * 280.0;
                    let shade_bonus = (-0.52 * n_macro[0] + 0.58 * n_macro[1]) * 310.0;
                    let wind_scour = smoothstep(0.42, 0.90, wind_m) * 360.0;
                    let effective_z = z + macro_var + gully_bonus + shade_bonus - wind_scour + grain * 55.0;
                    let snow_alt = smoothstep(snow_z - 160.0, snow_z + 240.0, effective_z);
                    let snow_slope = 1.0 - smoothstep(28.0, 46.0, slope_deg);
                    (snow_alt * snow_slope).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let bare_rock_mask = smoothstep(34.0, 50.0, slope_deg) * (1.0 - snow_amt);

                // Broken, strongly tilted & warped geological strata ONLY on bare steep rock (>48 deg),
                // NEVER level across a whole mountain and NEVER on grass, scree, or snow!
                let (micro_rock, strata_tint) = if mat.strata_strength > 0.0 && mat.strata_scale > 0.1 {
                    let steep_bare = smoothstep(46.0, 62.0, slope_deg) * (1.0 - snow_amt);
                    if steep_bare > 0.01 {
                        let dip = 0.24 * x - 0.16 * y;
                        let warp = perlin2(x / (mat.strata_scale * 7.0), y / (mat.strata_scale * 7.0), spec.seed + 613)
                            * mat.strata_scale
                            * 2.2;
                        let break_m = smoothstep(0.15, 0.75, 0.5 + 0.5 * perlin2(x / 160.0, y / 160.0, spec.seed + 619));
                        let ph = ((z + dip + warp) / mat.strata_scale) * std::f32::consts::TAU;
                        let st = ph.cos() * mat.strata_strength * 0.24 * steep_bare * break_m;
                        let band = 0.5 + 0.5 * ph.sin();
                        let bt = 1.0 - mat.strata_strength * (0.28 - 0.42 * band) * steep_bare * break_m;
                        (st, bt)
                    } else {
                        (0.0, 1.0)
                    }
                } else {
                    (0.0, 1.0)
                };

                // Fine + macro fractured alpine granite detail along the fall line & cross-joints on bare steep rock:
                // long couloirs, granite ribs, fractured ledges, and photo-like stone normal (zero periodic bands on smooth slopes!).
                let mut f_dgx = 0.0f32;
                let mut f_dgy = 0.0f32;
                let mut rock_crevice = 0.0f32;
                let mut ledge_snow = 0.0f32;
                if is_mountain && bare_rock_mask > 0.01 {
                    let g_len = (gx_base * gx_base + gy_base * gy_base).sqrt().max(1e-4);
                    let fx = gx_base / g_len;
                    let fy = gy_base / g_len;
                    let sx_c = -fy;
                    let sy_c = fx;
                    let u_fall = x * fx + y * fy;
                    let u_across = x * sx_c + y * sy_c;
                    // Two-scale fall-line couloirs & granite ribs (macro 75 m + fine 22 m, stretched 4.2x along fall line!)
                    let mut rib_total = 0.0f32;
                    for &(r_scale, r_amp, s_off) in &[(72.0f32, 1.85f32, 941u32), ((texel_m * 4.5).max(18.0), 1.35f32, 967u32)] {
                        let ra = multi_noise(u_across / r_scale, u_fall / (r_scale * 4.2), NoiseMode::Ridged, 4, 1.0, 0.54, 2.1, 0.18, 2.4, spec.seed + s_off);
                        let rb = multi_noise((u_across + r_scale * 0.22) / r_scale, u_fall / (r_scale * 4.2), NoiseMode::Ridged, 4, 1.0, 0.54, 2.1, 0.18, 2.4, spec.seed + s_off);
                        let rc = multi_noise(u_across / r_scale, (u_fall + r_scale * 0.45) / (r_scale * 4.2), NoiseMode::Ridged, 4, 1.0, 0.54, 2.1, 0.18, 2.4, spec.seed + s_off);
                        let d_ac = (rb - ra) * r_amp;
                        let d_fl = (rc - ra) * (r_amp * 0.65);
                        f_dgx += (d_ac * sx_c + d_fl * fx) * bare_rock_mask;
                        f_dgy += (d_ac * sy_c + d_fl * fy) * bare_rock_mask;
                        rib_total += (1.0 - ra).clamp(0.0, 1.0) * 0.55;
                    }
                    rock_crevice = rib_total.clamp(0.0, 1.0) * bare_rock_mask;

                    // High steep rock walls above snowline: snow collects ONLY inside down-slope couloirs
                    // and irregular slope/shade/wind pockets (NEVER horizontal contour bands!).
                    if let Some(snow_z) = mat.snow_line {
                        let shade_b = (-0.52 * n_macro[0] + 0.58 * n_macro[1]).max(-0.4);
                        let wind_p = 1.0 - smoothstep(0.45, 0.92, wind_m);
                        let high_wall = smoothstep(snow_z - 160.0, snow_z + 320.0, z + shade_b * 260.0)
                            * smoothstep(34.0, 48.0, slope_deg)
                            * (1.0 - smoothstep(64.0, 76.0, slope_deg));
                        if high_wall > 0.01 {
                            let pocket_n = 0.5
                                + 0.5 * perlin2(x / 210.0, y / 210.0, spec.seed + 1009) * 0.65
                                + 0.5 * perlin2(x / 68.0, y / 68.0, spec.seed + 1013) * 0.35;
                            let couloir_vein = smoothstep(0.38, 0.74, rock_crevice)
                                * smoothstep(0.32, 0.72, pocket_n);
                            let slope_hold = 1.0 - smoothstep(42.0, 58.0, slope_deg);
                            let patch_snow = smoothstep(0.56, 0.80, pocket_n + 0.22 * shade_b)
                                * slope_hold
                                * (0.35 + 0.65 * wind_p);
                            ledge_snow = (couloir_vein.max(patch_snow) * high_wall).clamp(0.0, 0.88);
                        }
                    }
                }
                if let Some(ref tile) = rock_tile {
                    if bare_rock_mask > 0.01 {
                        // Two-scale triplanar photo rock normal (macro cliff blocks + crisp fine stone fractures)
                        let s_w = rock_tile_strength * bare_rock_mask;
                        let tu1 = (x * 0.72 + y * 0.69) / rock_tile_scale;
                        let tv1 = (z * 0.88 + (y * 0.72 - x * 0.69) * 0.32) / rock_tile_scale;
                        let tn1 = tile.sample(tu1, tv1);
                        let tu2 = (x * 0.65 - y * 0.76) / (rock_tile_scale * 2.9);
                        let tv2 = (z * 0.85 + (x * 0.76 + y * 0.65) * 0.28) / (rock_tile_scale * 2.9);
                        let tn2 = tile.sample(tu2, tv2);
                        let nx_c = tn1[0] * 0.65 + tn2[0] * 0.85;
                        let ny_c = tn1[1] * 0.65 + tn2[1] * 0.85;
                        f_dgx += nx_c * s_w * 1.35;
                        f_dgy += ny_c * s_w * 1.35;
                        // Subtle stone fracture shadow from photo normal map concavity
                        let photo_crev = (1.0 - (0.5 * (tn1[2] + tn2[2])).clamp(0.0, 1.0)) * 1.8;
                        rock_crevice = (rock_crevice + photo_crev * bare_rock_mask).clamp(0.0, 1.0);
                    }
                }

                let dgx = rgx + micro_rock * gx_base.signum() + f_dgx;
                let dgy = rgy + micro_rock * gy_base.signum() + f_dgy;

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

                // Biome colour blending from masks (height, slope, wind side, wetness, scree, rock crevices, snow).
                let mut col = lerp3(mat.colour_low, mat.colour_high, smoothstep(0.18, 0.72, height_m));
                if is_mountain {
                    // Alpine elevation belt transition: dark conifer-forest floor below timberline,
                    // warm grey-umber scree & talus above timberline on 16..38 deg aprons, bare dark granite on cliffs!
                    let scree_band = smoothstep(0.16, 0.36, height_m) * smoothstep(14.0, 32.0, slope_deg) * (1.0 - smoothstep(38.0, 52.0, slope_deg));
                    let scree_col = [0.23, 0.21, 0.19];
                    col = lerp3(col, scree_col, scree_band * 0.78);
                }
                col = lerp3(col, mat.colour_wind, 0.35 * smoothstep(0.55, 0.94, wind_m));
                col = lerp3(col, mat.colour_steep, smoothstep(0.30, 0.64, slope_m));
                col = lerp3(col, mat.colour_wet, 0.55 * smoothstep(0.18, 0.85, wet_m));
                col = [col[0] * strata_tint, col[1] * strata_tint, col[2] * strata_tint];
                if rock_crevice > 0.01 {
                    let cr_dark = 1.0 - 0.42 * rock_crevice;
                    col = [col[0] * cr_dark, col[1] * cr_dark, col[2] * cr_dark];
                }
                let total_snow = snow_amt.max(ledge_snow);
                if total_snow > 0.001 {
                    col = lerp3(col, [0.85, 0.89, 0.95], total_snow);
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
        paint_picture: None,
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

    let hold = [Beyond::Hold, Beyond::Hold];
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
        colour_picture: Some(Paint { picture: first_picture_idx, beyond: hold }),
        rough_picture: Some(Paint { picture: first_picture_idx + 2, beyond: hold }),
        glow_picture: None,
        normal_picture: Some((Paint { picture: first_picture_idx + 1, beyond: hold }, 1.0)),
        occlusion_picture: Some((Paint { picture: first_picture_idx + 3, beyond: hold }, 0.65)),
        paint_picture: None,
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
