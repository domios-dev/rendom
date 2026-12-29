//! Procedural heightfield evaluation, 16-bit PNG loading, and dual-cascade sampling
//! (supporting 100 m yards up to 40 km mountain ranges).

use crate::land::compose::{apply_compose_mask, apply_skyline, enforce_skyline};
use crate::land::dream::{
    apply_aeolian, apply_glacier, apply_gravity, apply_growth, apply_karst, apply_strata,
    apply_sun_weather, apply_uplift,
};
use crate::land::erosion::{ErosionParams, LandGpuHooks, erode_cpu};
use crate::land::spec::{BaseForm, BlendMode, DuneStyle, LandSpec, LayerSpec, NoiseMode};
use rayon::prelude::*;
use rendom_core::{Error, Failure};
use std::path::Path;

/// Deterministic 2D integer hash -> `[0, 1)`.
#[inline]
pub fn hash2(ix: i32, iy: i32, seed: u32) -> f32 {
    let mut h = (ix as u32)
        .wrapping_mul(0x9E37_79B1)
        .wrapping_add((iy as u32).wrapping_mul(0x85EB_CA77))
        .wrapping_add(seed.wrapping_mul(0xC2B2_AE3D));
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    (h as f32) * (1.0 / 4_294_967_296.0)
}

#[inline]
fn grad2(ix: i32, iy: i32, seed: u32) -> [f32; 2] {
    let a = hash2(ix, iy, seed) * std::f32::consts::TAU;
    [a.cos(), a.sin()]
}

#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
pub fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    if (e1 - e0).abs() < 1e-12 {
        return if x >= e1 { 1.0 } else { 0.0 };
    }
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Smooth 2D gradient noise in roughly `[-1, 1]`.
pub fn perlin2(x: f32, y: f32, seed: u32) -> f32 {
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let u = fade(fx);
    let v = fade(fy);

    let g00 = grad2(x0, y0, seed);
    let g10 = grad2(x0 + 1, y0, seed);
    let g01 = grad2(x0, y0 + 1, seed);
    let g11 = grad2(x0 + 1, y0 + 1, seed);

    let d00 = g00[0] * fx + g00[1] * fy;
    let d10 = g10[0] * (fx - 1.0) + g10[1] * fy;
    let d01 = g01[0] * fx + g01[1] * (fy - 1.0);
    let d11 = g11[0] * (fx - 1.0) + g11[1] * (fy - 1.0);

    let nx0 = d00 + (d10 - d00) * u;
    let nx1 = d01 + (d11 - d01) * u;
    (nx0 + (nx1 - nx0) * v) * 1.414_213_5
}

/// Multi-octave fBm / ridged / billow noise with optional domain warping.
#[allow(clippy::too_many_arguments)]
pub fn multi_noise(
    mut x: f32,
    mut y: f32,
    mode: NoiseMode,
    octaves: u32,
    scale: f32,
    persistence: f32,
    lacunarity: f32,
    warp_strength: f32,
    warp_scale: f32,
    seed: u32,
) -> f32 {
    if warp_strength > 0.0 && warp_scale > 1e-4 {
        let wx = perlin2(x / warp_scale, y / warp_scale, seed.wrapping_add(19));
        let wy = perlin2(
            x / warp_scale + 13.7,
            y / warp_scale - 9.3,
            seed.wrapping_add(47),
        );
        x += wx * warp_strength;
        y += wy * warp_strength;
    }
    let inv_scale = 1.0 / scale.max(1e-4);
    let mut freq = inv_scale;
    let mut amp = 1.0f32;
    let mut sum = 0.0f32;
    let mut norm = 0.0f32;
    let mut weight = 1.0f32;
    let octs = octaves.clamp(1, 12);
    for o in 0..octs {
        // Rotate each octave by an irrational angle to avoid axis-aligned grid artifacts.
        let px = x * freq;
        let py = y * freq;
        let rx = 0.8 * px - 0.6 * py + (o as f32) * 17.3;
        let ry = 0.6 * px + 0.8 * py - (o as f32) * 11.9;
        let n = perlin2(rx, ry, seed.wrapping_add(o * 101));
        let val = match mode {
            NoiseMode::Fbm => n,
            NoiseMode::Billow => 2.0 * n.abs() - 1.0,
            NoiseMode::Ridged => {
                let r = 1.0 - n.abs();
                let r2 = r * r * weight;
                weight = (r2 * 1.8).clamp(0.15, 1.0);
                r2
            }
        };
        sum += val * amp;
        norm += amp;
        amp *= persistence;
        freq *= lacunarity;
    }
    if norm > 0.0 { sum / norm } else { 0.0 }
}

/// Smooth maximum (polynomial smin/smax) so overlapping landforms join in clean
/// U-shaped valleys/pans rather than pinched V-creases.
#[inline]
fn smax(a: f32, b: f32, k: f32) -> f32 {
    if k <= 1e-6 {
        return a.max(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.max(b) + h * h * k * 0.25
}

/// Asymmetric dune wave profile in `[0, 1]` with flat interdune pan (playa) in the hollow,
/// gentle convex windward stoss ramp, razor-sharp crestline, and straight ~33° leeward slip face.
///
/// `phase` is wrapped to `[0, 1)`: wind blows from `0 -> 1`, pan occupies `[0, pan_frac]`,
/// windward stoss rises over `[pan_frac, crest_pos]` and straight avalanche slip face descends
/// cleanly over `[crest_pos, 1]`.
#[inline]
fn dune_wave(phase: f32, crest_pos: f32, sharpness: f32, pan_frac: f32) -> f32 {
    let p = phase.rem_euclid(1.0);
    let pan = pan_frac.clamp(0.0, 0.35);
    let c = crest_pos.clamp(pan + 0.25, 0.88);
    let sharp = sharpness.clamp(0.0, 1.0);
    if p <= pan {
        0.0
    } else if p < c {
        let u = (p - pan) / (c - pan);
        // Smooth tangent out of flat interdune pan, sweeping convexly right up to a razor-sharp apex at p == c.
        let toe = smoothstep(0.0, 0.24, u);
        let stoss = u.powf(0.84) * (0.24 + 0.76 * toe);
        if sharp >= 0.94 {
            stoss
        } else {
            let bevel = 0.03 * (1.0 - sharp);
            let round = smoothstep(c - bevel.max(1e-4), c, p);
            stoss * (1.0 - 0.02 * (1.0 - sharp) * round)
        }
    } else {
        let v = (p - c) / (1.0 - c);
        // Crisp planar avalanche slip face (~33 deg) starting razor-sharp right at the crest,
        // easing smoothly only at the bottom 14% apron into the flat pan.
        let linear_slip = (1.0 - v).max(0.0);
        let toe_blend = smoothstep(0.86, 1.0, v);
        let smooth_toe = (1.0 - v) * (1.0 - v) * 3.5;
        linear_slip * (1.0 - toe_blend) + smooth_toe.min(linear_slip) * toe_blend
    }
}

/// Hexagonal column grid coordinates: returns `(cell_center_x, cell_center_y, edge_dist_norm, cell_hash)`.
/// `edge_dist_norm` is `0.0` at the hex boundary and `1.0` at the hex centre.
pub fn hex_cell(x: f32, y: f32, cell_size: f32, seed: u32) -> ([f32; 2], f32, f32) {
    let s = cell_size.max(0.2);
    // Pointy-top hex axial transform.
    let qf = (x * (3.0f32.sqrt() / 3.0) - y / 3.0) / s;
    let rf = (y * (2.0 / 3.0)) / s;
    let sf = -qf - rf;

    let mut rq = qf.round();
    let mut rr = rf.round();
    let rs = sf.round();

    let dq = (rq - qf).abs();
    let dr = (rr - rf).abs();
    let ds = (rs - sf).abs();
    if dq > dr && dq > ds {
        rq = -rr - rs;
    } else if dr > ds {
        rr = -rq - rs;
    }

    let cx = s * 3.0f32.sqrt() * (rq + 0.5 * rr);
    let cy = s * 1.5 * rr;
    let dx = (x - cx).abs();
    let dy = (y - cy).abs();
    // Exact distance to pointy-top hex edge (inradius = s * sqrt(3)/2).
    let inradius = s * 0.866_025_4;
    let hex_dist = (dx * 0.866_025_4 + dy * 0.5).max(dy);
    let edge_norm = (1.0 - hex_dist / inradius).clamp(0.0, 1.0);
    let h = hash2(rq as i32, rr as i32, seed);
    ([cx, cy], edge_norm, h)
}

#[inline]
fn blend_height(cur: f32, val: f32, mode: BlendMode) -> f32 {
    match mode {
        BlendMode::Add => cur + val,
        BlendMode::Sub => cur - val,
        BlendMode::Mul => cur * val,
        BlendMode::Max => cur.max(val),
        BlendMode::Min => cur.min(val),
        BlendMode::Replace => val,
    }
}

/// Evaluates a single `Base` geological layer at world `(x, y)`.
#[allow(clippy::too_many_arguments)]
fn eval_base(
    x: f32,
    y: f32,
    form: BaseForm,
    height: f32,
    wavelength: f32,
    at: [f32; 2],
    radius: Option<f32>,
    angle_degrees: f32,
    wind_degrees: f32,
    slip_degrees: f32,
    style: DuneStyle,
    sharpness: f32,
    peaks: u32,
    width: Option<f32>,
    sea_level: f32,
    seed: u32,
) -> f32 {
    let lx = x - at[0];
    let ly = y - at[1];
    match form {
        BaseForm::Plain => {
            let n = multi_noise(lx, ly, NoiseMode::Fbm, 3, wavelength.max(20.0), 0.45, 2.0, 0.0, 1.0, seed);
            height * (0.5 + 0.5 * n)
        }
        BaseForm::Hills => {
            let n = multi_noise(
                lx,
                ly,
                NoiseMode::Fbm,
                5,
                wavelength.max(10.0),
                0.50,
                2.04,
                wavelength * 0.25,
                wavelength * 1.4,
                seed,
            );
            let h = height * (0.5 + 0.5 * n).powf(1.25);
            if let Some(r) = radius {
                let d = (lx * lx + ly * ly).sqrt() / r.max(1.0);
                h * (1.0 - smoothstep(0.5, 1.0, d))
            } else {
                h
            }
        }
        BaseForm::Ridge => {
            let rad = angle_degrees.to_radians();
            let ca = rad.cos();
            let sa = rad.sin();
            let along = lx * ca + ly * sa;
            let across = -lx * sa + ly * ca;
            let w = width.unwrap_or(wavelength * 1.2).max(10.0);
            let bend = multi_noise(along, 0.0, NoiseMode::Fbm, 3, w * 1.8, 0.5, 2.0, 0.0, 1.0, seed + 7)
                * w
                * 0.35;
            let d_across = ((across - bend).abs() / w).clamp(0.0, 1.5);
            let profile = (1.0 - smoothstep(0.0, 1.0, d_across)).powf(1.0 + sharpness);
            // Lateral buttress spurs radiating off the main spine.
            let spurs = multi_noise(
                lx,
                ly,
                NoiseMode::Ridged,
                5,
                w * 0.45,
                0.52,
                2.1,
                w * 0.18,
                w * 0.9,
                seed + 31,
            );
            let length_env = if let Some(r) = radius {
                1.0 - smoothstep(0.65, 1.0, along.abs() / r.max(1.0))
            } else {
                1.0
            };
            height * length_env * profile * (0.55 + 0.65 * spurs)
        }
        BaseForm::Massif => {
            let r = radius.unwrap_or(wavelength * 4.0).max(50.0);
            let dist = (lx * lx + ly * ly).sqrt();
            if dist > r * 1.40 {
                return 0.0;
            }
            // Curved main mountain spine passing through `at` along `angle_degrees`.
            let sp_rad = angle_degrees.to_radians();
            let cs = sp_rad.cos();
            let ss = sp_rad.sin();
            let along = lx * cs + ly * ss;
            let across = -lx * ss + ly * cs;
            let spine_bend = perlin2(along / (r * 0.85), 0.17, seed + 11) * r * 0.22;
            let across_b = across - spine_bend;

            // Helper: a glacial pyramid of 3-4 sharp radiating curved arête ridges with steep
            // 55-70° upper cirque rock headwalls transitioning into a 35° concave talus/scree apron.
            let pyramid_horn = |dx: f32, dy: f32, pr: f32, n_arms: usize, arm_seed: u32| -> f32 {
                let wx = dx + perlin2(dx / (pr * 0.42), dy / (pr * 0.42), arm_seed + 3) * pr * 0.14;
                let wy = dy + perlin2(dx / (pr * 0.42) + 7.1, dy / (pr * 0.42) - 5.3, arm_seed + 7) * pr * 0.14;
                let d = (wx * wx + wy * wy).sqrt();
                if d > pr * 1.25 {
                    return 0.0;
                }
                let theta = wy.atan2(wx);
                // Orient major arêtes so two dramatic sweeping ridges face the camera (-Y) in profile!
                let base_ang = -0.35 + hash2(arm_seed as i32, 19, seed) * 0.45;
                let mut best_arm = 0.0f32;
                for a in 0..n_arms {
                    let jitter = (hash2(a as i32, arm_seed as i32, seed + 23) - 0.5) * 0.32;
                    let ang = base_ang + (a as f32 / n_arms as f32) * std::f32::consts::TAU + jitter;
                    let mut dtheta = (theta - ang).rem_euclid(std::f32::consts::TAU);
                    if dtheta > std::f32::consts::PI {
                        dtheta = std::f32::consts::TAU - dtheta;
                    }
                    // Crisp glacial arête ridge separating deeply carved 55-65° cirque rock walls
                    // (broad Matterhorn/K2 rock pyramid shoulders, never a thin needle!).
                    let angular_ridge = (1.0 - (dtheta / (std::f32::consts::PI / n_arms as f32)).min(1.0)).powf(1.45);
                    let radial = (1.0 - d / pr).max(0.0);
                    // Broad-shouldered steep alpine pyramid (~50-65°) above a 35° concave scree apron.
                    let upper_horn = radial.powf(1.08) * (0.48 + 0.52 * angular_ridge);
                    let scree_skirt = radial.powf(1.95) * (0.60 + 0.40 * angular_ridge);
                    let h_arm = smax(upper_horn, scree_skirt, 0.035);
                    best_arm = smax(best_arm, h_arm, 0.020);
                }
                // Deeply incised radial couloir gullies and rock buttress ribs running down the faces.
                let warp_t = perlin2(dx / (pr * 0.18), dy / (pr * 0.18), arm_seed + 41) * 1.8;
                let rib = 1.0 - ((theta * (n_arms as f32 * 4.5) + warp_t).sin()).abs();
                let rib_boost = 0.80 + 0.28 * rib.powf(2.0) * (1.0 - d / pr).clamp(0.0, 1.0);
                best_arm * rib_boost
            };

            // 1. One unmistakable towering LEADER pyramid (4 sharp curved glacial arêtes).
            let mut peak_sum = pyramid_horn(lx, ly, r * 0.72, 4, 1);

            // 2. Subordinate asymmetric shoulders along the main spine (strictly lower than the leader!).
            let n_shoulders = peaks.saturating_sub(1).clamp(2, 10);
            for p in 0..n_shoulders {
                let side = if p % 2 == 0 { -1.0f32 } else { 1.0f32 };
                let tier = (p / 2 + 1) as f32;
                let s_along = side * r * (0.34 * tier + 0.10 * hash2(p as i32, 7, seed));
                let s_across = (hash2(p as i32, 13, seed) - 0.5) * r * 0.30;
                let px = s_along * cs - s_across * ss;
                let py = s_along * ss + s_across * cs;
                let pr = r * (0.38 - 0.05 * tier).clamp(0.16, 0.42);
                let ph = (0.64 - 0.10 * tier + 0.06 * hash2(p as i32, 29, seed)).clamp(0.28, 0.66);
                let h_sh = ph * pyramid_horn(lx - px, ly - py, pr, 3, 10 + p * 7);
                peak_sum = smax(peak_sum, h_sh, 0.025);
            }

            // 3. Knife-edge alpine spine connecting leader and shoulders.
            let spine_env = (1.0 - (across_b.abs() / (r * 0.36)).min(1.0)).powf(2.0)
                * (1.0 - (along.abs() / (r * 0.98)).min(1.0)).powf(1.3);
            let combined = smax(peak_sum, 0.44 * spine_env, 0.03);

            // 4. Multi-scale craggy rock fractures (5-50 m visible relief + broken strata ledges!).
            let ridge_hi = multi_noise(
                lx,
                ly,
                NoiseMode::Ridged,
                7,
                r * 0.11,
                0.58,
                2.15,
                r * 0.06,
                r * 0.24,
                seed + 53,
            );
            let ridge_mid = multi_noise(
                lx,
                ly,
                NoiseMode::Ridged,
                5,
                r * 0.28,
                0.54,
                2.08,
                r * 0.12,
                r * 0.60,
                seed + 97,
            );
            let detail = 0.64 + 0.28 * ridge_mid + 0.26 * ridge_hi * smoothstep(0.08, 0.65, combined);
            (height * combined * detail).max(0.0)
        }
        BaseForm::Dunes => {
            // Rotate into wind frame: `u` along wind direction, `v` across wind.
            let rad = wind_degrees.to_radians();
            let cw = rad.cos();
            let sw = rad.sin();
            let u = lx * cw + ly * sw;
            let v = -lx * sw + ly * cw;
            let wl = wavelength.max(12.0);

            // Exact slip-face run so the leeward face stands right at `slip_degrees` (32-34 deg):
            // slip_run * wl = height / tan(slip_degrees).
            let tan_slip = slip_degrees.clamp(22.0, 38.0).to_radians().tan();
            let slip_run = (height / (wl * tan_slip)).clamp(0.18, 0.42);
            let pan_frac = (0.20 * (1.0 - slip_run)).clamp(0.08, 0.20);
            let crest_pos = (1.0 - slip_run).clamp(pan_frac + 0.30, 0.84);

            // Broad sweeping S-curve crestline meander (long graceful Namib/Sahara arcs).
            let meander = multi_noise(
                u * 0.18,
                v,
                NoiseMode::Fbm,
                2,
                wl * 2.4,
                0.45,
                2.0,
                wl * 0.22,
                wl * 4.2,
                seed + 13,
            ) * wl
                * 0.46;
            let sub_curve = perlin2(u / (wl * 1.9), v / (wl * 1.1), seed + 29) * wl * 0.14;

            // Primary sweeping sinuous dune ridges with variable crest height (tall giants & lower saddles).
            let phase1 = (u + meander + sub_curve) / wl;
            let saddle = 0.55
                + 0.45
                    * smoothstep(
                        -0.65,
                        0.65,
                        perlin2(u / (wl * 2.4), v / (wl * 1.45), seed + 61),
                    );
            let primary = dune_wave(phase1, crest_pos, sharpness, pan_frac) * saddle;

            // True barchan crescent dunes with tapering downwind horns wrapping around flat pans.
            let barchan = {
                let cu = wl * 1.55;
                let cv = wl * 1.85;
                let cell_u = (u / cu).floor() as i32;
                let cell_v = (v / cv).floor() as i32;
                let mut best = 0.0f32;
                for dv in -1..=1 {
                    for du in -1..=1 {
                        let iu = cell_u + du;
                        let iv = cell_v + dv;
                        let jx = (hash2(iu, iv, seed + 101) - 0.5) * 0.36;
                        let jy = (hash2(iu, iv, seed + 137) - 0.5) * 0.36;
                        let sc = 0.72 + 0.50 * hash2(iu, iv, seed + 173);
                        let du_m = u - (iu as f32 + 0.5 + jx) * cu;
                        let dv_m = v - (iv as f32 + 0.5 + jy) * cv;
                        let half_w = 0.58 * cv * sc;
                        let half_l = 0.44 * cu * sc;
                        let vn = dv_m / half_w;
                        if vn.abs() < 1.10 {
                            // Pronounced downwind crescent bow: horns sweep far downwind (+u).
                            let horn_shift = 0.58 * half_l * vn * vn;
                            let u_rel = du_m - horn_shift;
                            let u_norm = (u_rel / (2.0 * half_l)) + 0.5;
                            if u_norm > 0.0 && u_norm < 1.0 {
                                // Smooth lateral taper to zero along the curved horns (zero cell clipping).
                                let lateral = (1.0 - smoothstep(0.08, 1.0, vn.abs())).powf(1.35);
                                let profile = dune_wave(u_norm, crest_pos, sharpness, 0.05);
                                let h_b = profile * lateral * (0.78 + 0.34 * sc);
                                best = smax(best, h_b, 0.06);
                            }
                        }
                    }
                }
                best
            };

            // Star / crossing seif ridge for Star style.
            let angle2 = (wind_degrees + 62.0).to_radians();
            let u2 = lx * angle2.cos() + ly * angle2.sin();
            let v2 = -lx * angle2.sin() + ly * angle2.cos();
            let meander2 = perlin2(u2 / (wl * 2.5), v2 / (wl * 1.8), seed + 211) * wl * 0.35;
            let secondary = dune_wave((u2 + meander2) / (wl * 1.4), crest_pos, sharpness * 0.9, pan_frac);

            // Subtle regional erg swell (keeps flat pans intact in low hollows).
            let erg_swell = 0.08
                * smoothstep(
                    -0.4,
                    0.8,
                    perlin2(u / (wl * 5.0), v / (wl * 4.0), seed + 263),
                );

            let combined = match style {
                DuneStyle::Linear => 0.92 * primary + erg_swell,
                DuneStyle::Barchan => smax(barchan, 0.22 * primary, 0.08) + erg_swell,
                DuneStyle::Star => smax(0.78 * primary, 0.72 * secondary, 0.07) + erg_swell,
                DuneStyle::Mixed => smax(0.86 * primary, 0.96 * barchan, 0.09) + erg_swell,
            };
            let env = if let Some(r) = radius {
                1.0 - smoothstep(0.6, 1.0, (lx * lx + ly * ly).sqrt() / r.max(1.0))
            } else {
                1.0
            };
            height * env * combined
        }
        BaseForm::Canyon => {
            let rad = angle_degrees.to_radians();
            let ca = rad.cos();
            let sa = rad.sin();
            let along = lx * ca + ly * sa;
            let across = -lx * sa + ly * ca;
            let cw = width.unwrap_or(wavelength * 0.65).max(12.0);
            // Winding river meander.
            let bend = multi_noise(along, 0.0, NoiseMode::Fbm, 3, wavelength * 2.4, 0.5, 2.0, 0.0, 1.0, seed + 17)
                * wavelength
                * 0.85;
            let d = (across - bend).abs();
            let wall_jitter = multi_noise(lx, ly, NoiseMode::Fbm, 4, cw * 0.45, 0.5, 2.0, 0.0, 1.0, seed + 43)
                * cw
                * 0.22;
            let edge = ((d + wall_jitter) / cw).clamp(0.0, 2.0);
            // Canyon plateau at `height`, carved gorge down to `0` with terraced benches.
            let raw = smoothstep(0.32, 1.15, edge);
            let steps = 5.0;
            let st = (raw * steps).floor();
            let frac = (raw * steps) - st;
            let terraced = (st + smoothstep(0.18, 0.82, frac).powf(1.0 + sharpness)) / steps;
            let plateau_var =
                multi_noise(lx, ly, NoiseMode::Fbm, 4, wavelength * 1.2, 0.5, 2.0, 0.0, 1.0, seed + 71)
                    * height
                    * 0.08;
            height * terraced + plateau_var * smoothstep(0.4, 1.0, edge)
        }
        BaseForm::Coast => {
            let rad = angle_degrees.to_radians();
            let ca = rad.cos();
            let sa = rad.sin();
            let inland = lx * ca + ly * sa;
            let along = -lx * sa + ly * ca;
            let w = wavelength.max(30.0);
            let cove = multi_noise(along, inland * 0.3, NoiseMode::Fbm, 4, w * 1.5, 0.52, 2.0, w * 0.3, w * 2.0, seed + 11)
                * w
                * 0.6;
            let dist_inland = inland + cove;
            let shelf = smoothstep(-w * 0.8, 0.0, dist_inland);
            let cliff = smoothstep(0.0, w * (0.28 - 0.16 * sharpness.clamp(0.0, 1.0)), dist_inland);
            let hills = multi_noise(lx, ly, NoiseMode::Fbm, 5, w * 0.9, 0.5, 2.0, w * 0.2, w * 1.6, seed + 37);
            let land_h = sea_level + height * (0.12 * shelf + 0.88 * cliff) * (0.75 + 0.35 * hills);
            let sea_bed = sea_level - height * 0.35 * (1.0 - shelf);
            if dist_inland < 0.0 {
                sea_bed + (land_h - sea_bed) * shelf
            } else {
                land_h
            }
        }
    }
}

/// A 2D regular grid holding height, erosion wetness, sediment accumulation, and optional
/// insolation / composition constraint buffers.
#[derive(Debug, Clone)]
pub struct HeightGrid {
    pub width: usize,
    pub height: usize,
    /// `[min_x, min_y, max_x, max_y]` in world metres.
    pub bounds: [f32; 4],
    pub z: Vec<f32>,
    pub wetness: Vec<f32>,
    pub sediment: Vec<f32>,
    pub sun_exposure: Vec<f32>,
    pub has_sun_mask: bool,
    pub skyline_pin: Vec<f32>,
    pub skyline_weight: Vec<f32>,
    pub has_skyline: bool,
    pub calm_mask: Vec<f32>,
}

impl HeightGrid {
    pub fn new(width: usize, height: usize, bounds: [f32; 4]) -> Self {
        let n = width * height;
        Self {
            width,
            height,
            bounds,
            z: vec![0.0; n],
            wetness: vec![0.0; n],
            sediment: vec![0.0; n],
            sun_exposure: vec![0.5; n],
            has_sun_mask: false,
            skyline_pin: vec![0.0; n],
            skyline_weight: vec![0.0; n],
            has_skyline: false,
            calm_mask: vec![0.0; n],
        }
    }

    pub fn clone_z(&self) -> Vec<f32> {
        self.z.clone()
    }

    #[inline]
    pub fn cell_size(&self) -> [f32; 2] {
        [
            (self.bounds[2] - self.bounds[0]) / (self.width - 1).max(1) as f32,
            (self.bounds[3] - self.bounds[1]) / (self.height - 1).max(1) as f32,
        ]
    }

    #[inline]
    pub fn world_xy(&self, ix: usize, iy: usize) -> [f32; 2] {
        let u = ix as f32 / (self.width - 1).max(1) as f32;
        let v = iy as f32 / (self.height - 1).max(1) as f32;
        [
            self.bounds[0] + u * (self.bounds[2] - self.bounds[0]),
            self.bounds[1] + v * (self.bounds[3] - self.bounds[1]),
        ]
    }

    #[inline]
    pub fn sample_slice(&self, slice: &[f32], x: f32, y: f32) -> f32 {
        let u = ((x - self.bounds[0]) / (self.bounds[2] - self.bounds[0])).clamp(0.0, 1.0);
        let v = ((y - self.bounds[1]) / (self.bounds[3] - self.bounds[1])).clamp(0.0, 1.0);
        let fx = u * (self.width - 1) as f32;
        let fy = v * (self.height - 1) as f32;
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let a = slice[y0 * self.width + x0];
        let b = slice[y0 * self.width + x1];
        let c = slice[y1 * self.width + x0];
        let d = slice[y1 * self.width + x1];
        let top = a + (b - a) * tx;
        let bot = c + (d - c) * tx;
        top + (bot - top) * ty
    }

    #[inline]
    pub fn sample_z(&self, x: f32, y: f32) -> f32 {
        self.sample_slice(&self.z, x, y)
    }

    #[inline]
    pub fn sample_wetness(&self, x: f32, y: f32) -> f32 {
        self.sample_slice(&self.wetness, x, y)
    }

    #[inline]
    pub fn sample_sediment(&self, x: f32, y: f32) -> f32 {
        self.sample_slice(&self.sediment, x, y)
    }

    #[inline]
    pub fn sample_sun(&self, x: f32, y: f32) -> f32 {
        self.sample_slice(&self.sun_exposure, x, y)
    }

    /// Normalizes wetness to `[0, 1]` using the 98th percentile so rivers/valleys read clearly.
    pub fn normalize_wetness(&mut self) {
        let max_w = self.wetness.iter().copied().fold(0.0f32, f32::max);
        if max_w <= 1e-8 {
            return;
        }
        // Combine flow accumulation with local concavity so valleys without heavy rain still carry subtle wetness.
        let mut sorted: Vec<f32> = self.wetness.iter().copied().filter(|&v| v > 1e-6).collect();
        if sorted.is_empty() {
            return;
        }
        sorted.sort_by(|a, b| a.total_cmp(b));
        let p98 = sorted[(sorted.len() * 98 / 100).min(sorted.len() - 1)].max(1e-6);
        for w in &mut self.wetness {
            *w = (*w / p98).clamp(0.0, 1.0).powf(0.65);
        }
    }
}

/// Decoded 16-bit or 8-bit PNG height picture in `[0, 1]`.
pub struct HeightPicture {
    pub width: usize,
    pub height: usize,
    pub samples: Vec<f32>,
}

impl HeightPicture {
    pub fn read(path: &Path) -> Result<Self, Error> {
        let file = std::fs::File::open(path).map_err(|e| {
            Error::new(
                if e.kind() == std::io::ErrorKind::NotFound {
                    Failure::NotFound
                } else {
                    Failure::Engine
                },
                "model.surface",
                format!("heightmap {}: {e}", path.display()),
                "check the heightmap PNG path",
            )
        })?;
        let decoder = png::Decoder::new(std::io::BufReader::new(file));
        let mut reader = decoder.read_info().map_err(|e| {
            Error::new(
                Failure::Refused,
                "model.png",
                format!("heightmap {}: {e}", path.display()),
                "provide a valid 16-bit or 8-bit PNG heightmap",
            )
        })?;
        let mut buf = vec![0u8; reader.output_buffer_size()];
        let info = reader.next_frame(&mut buf).map_err(|e| {
            Error::new(
                Failure::Refused,
                "model.png",
                format!("heightmap {}: {e}", path.display()),
                "provide an unreadable-free PNG heightmap",
            )
        })?;
        let w = info.width as usize;
        let h = info.height as usize;
        let channels = match info.color_type {
            png::ColorType::Grayscale => 1,
            png::ColorType::GrayscaleAlpha => 2,
            png::ColorType::Rgb => 3,
            png::ColorType::Rgba => 4,
            other => {
                return Err(Error::new(
                    Failure::Refused,
                    "model.png",
                    format!("heightmap {}: unsupported PNG colour type {other:?}", path.display()),
                    "convert the heightmap to 16-bit or 8-bit grayscale/RGB PNG",
                ));
            }
        };
        let mut samples = Vec::with_capacity(w * h);
        match info.bit_depth {
            png::BitDepth::Sixteen => {
                let stride = channels * 2;
                for i in 0..w * h {
                    let off = i * stride;
                    let v = u16::from_be_bytes([buf[off], buf[off + 1]]);
                    samples.push(f32::from(v) / 65535.0);
                }
            }
            png::BitDepth::Eight => {
                for i in 0..w * h {
                    let off = i * channels;
                    let v = if channels >= 3 {
                        0.299 * f32::from(buf[off])
                            + 0.587 * f32::from(buf[off + 1])
                            + 0.114 * f32::from(buf[off + 2])
                    } else {
                        f32::from(buf[off])
                    };
                    samples.push(v / 255.0);
                }
            }
            other => {
                return Err(Error::new(
                    Failure::Refused,
                    "model.png",
                    format!("heightmap {}: unsupported bit depth {other:?}", path.display()),
                    "use 16-bit or 8-bit PNG",
                ));
            }
        }
        Ok(Self {
            width: w,
            height: h,
            samples,
        })
    }

    pub fn sample(&self, u: f32, v: f32) -> f32 {
        let u = u.clamp(0.0, 1.0);
        // PNG y=0 is top (+Y north in world space).
        let v = (1.0 - v).clamp(0.0, 1.0);
        let fx = u * (self.width - 1) as f32;
        let fy = v * (self.height - 1) as f32;
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let a = self.samples[y0 * self.width + x0];
        let b = self.samples[y0 * self.width + x1];
        let c = self.samples[y1 * self.width + x0];
        let d = self.samples[y1 * self.width + x1];
        let top = a + (b - a) * tx;
        let bot = c + (d - c) * tx;
        top + (bot - top) * ty
    }
}

/// Dual-cascade heightfield: macro world grid (up to 40 km) + optional fine near grid
/// smoothly blended over the primary focus zone.
pub struct DualHeightField {
    pub macro_grid: HeightGrid,
    pub near_grid: Option<HeightGrid>,
    pub wind_dir: [f32; 2],
    pub z_min: f32,
    pub z_max: f32,
    pub used_gpu_erosion: bool,
    pub used_gpu_slang: bool,
}

impl DualHeightField {
    /// Builds macro (and optional near detail) heightfields from `spec`.
    pub fn build(
        spec: &LandSpec,
        base_dir: &Path,
        hooks: &mut dyn LandGpuHooks,
    ) -> Result<Self, Error> {
        let world_bounds = spec.world_bounds();
        let g = spec.grid as usize;
        let mut macro_grid = HeightGrid::new(g, g, world_bounds);
        let (used_gpu_erosion_m, used_gpu_slang_m) =
            eval_layers(&mut macro_grid, spec, base_dir, hooks, true)?;
        macro_grid.normalize_wetness();

        // Automatically create a fine near cascade when the world is large (> 1.5 km) so
        // near terrain, paths, flatten pads, and dune crests have sub-metre precision while
        // staying 100% height-continuous with the eroded macro world (zero boundary cliffs!).
        let rings = spec.effective_rings();
        let max_side = spec.size[0].max(spec.size[1]);
        let near_grid = if max_side > 1500.0 && rings.len() > 1 {
            let focus = spec.primary_focus();
            let near_r = (rings[0].radius * 1.25).clamp(120.0, max_side * 0.45);
            let near_bounds = [
                (focus[0] - near_r).max(world_bounds[0]),
                (focus[1] - near_r).max(world_bounds[1]),
                (focus[0] + near_r).min(world_bounds[2]),
                (focus[1] + near_r).min(world_bounds[3]),
            ];
            let dg = spec.detail_grid.unwrap_or(spec.grid.min(1024)) as usize;
            // Compute the exact macro erosion delta (eroded - uneroded) by checking if erosion ran;
            // if so, evaluate fine pre-erosion analytical layers + macro erosion delta + fine post-erosion
            // features (Flatten, Path, Basalt) so absolute elevation matches macro_grid to 0.0 m at the edge!
            let last_erosion_idx = spec
                .layers
                .iter()
                .rposition(|l| {
                    matches!(
                        l,
                        LayerSpec::Erosion { .. }
                            | LayerSpec::Uplift { .. }
                            | LayerSpec::Gravity { .. }
                            | LayerSpec::SunWeather { .. }
                            | LayerSpec::Strata { .. }
                            | LayerSpec::Glacier { .. }
                    )
                });
            let mut fine = HeightGrid::new(dg, dg, near_bounds);
            if let Some(e_idx) = last_erosion_idx {
                // Start fine grid directly from the smooth macro eroded surface (guaranteed 0.0 m seam!),
                // then re-apply any post-erosion local architectural/detail layers (Flatten, Path, Basalt, Noise)
                // at full sub-metre near resolution!
                fine.has_sun_mask = macro_grid.has_sun_mask;
                for iy in 0..dg {
                    for ix in 0..dg {
                        let [x, y] = fine.world_xy(ix, iy);
                        let i = iy * dg + ix;
                        fine.z[i] = macro_grid.sample_z(x, y);
                        fine.wetness[i] = macro_grid.sample_wetness(x, y);
                        fine.sediment[i] = macro_grid.sample_sediment(x, y);
                        if macro_grid.has_sun_mask {
                            fine.sun_exposure[i] = macro_grid.sample_sun(x, y);
                        }
                    }
                }
                if e_idx + 1 < spec.layers.len() {
                    let post_spec = LandSpec {
                        layers: spec.layers[e_idx + 1..].to_vec(),
                        ..spec.clone()
                    };
                    let _ = eval_layers(&mut fine, &post_spec, base_dir, hooks, false)?;
                }
            } else {
                let _ = eval_layers(&mut fine, spec, base_dir, hooks, false)?;
            }
            fine.normalize_wetness();
            Some(fine)
        } else {
            None
        };

        let mut z_min = f32::INFINITY;
        let mut z_max = f32::NEG_INFINITY;
        for &z in &macro_grid.z {
            z_min = z_min.min(z);
            z_max = z_max.max(z);
        }
        if let Some(ref ng) = near_grid {
            for &z in &ng.z {
                z_min = z_min.min(z);
                z_max = z_max.max(z);
            }
        }
        if !z_min.is_finite() || !z_max.is_finite() {
            z_min = 0.0;
            z_max = 1.0;
        }
        let wr = spec.wind_degrees.to_radians();
        Ok(Self {
            macro_grid,
            near_grid,
            wind_dir: [wr.cos(), wr.sin()],
            z_min,
            z_max,
            used_gpu_erosion: used_gpu_erosion_m,
            used_gpu_slang: used_gpu_slang_m,
        })
    }

    #[inline]
    fn near_blend(&self, x: f32, y: f32) -> f32 {
        let Some(ref ng) = self.near_grid else {
            return 0.0;
        };
        let [x0, y0, x1, y1] = ng.bounds;
        if x < x0 || x > x1 || y < y0 || y > y1 {
            return 0.0;
        }
        let mx = 0.14 * (x1 - x0);
        let my = 0.14 * (y1 - y0);
        let bx = smoothstep(x0, x0 + mx, x) * (1.0 - smoothstep(x1 - mx, x1, x));
        let by = smoothstep(y0, y0 + my, y) * (1.0 - smoothstep(y1 - my, y1, y));
        bx * by
    }

    /// World elevation `z(x, y)` in metres, seamlessly blending near and macro cascades.
    #[inline]
    pub fn height_at(&self, x: f32, y: f32) -> f32 {
        let zm = self.macro_grid.sample_z(x, y);
        let w = self.near_blend(x, y);
        if w <= 0.0 {
            zm
        } else {
            let zn = self.near_grid.as_ref().unwrap().sample_z(x, y);
            zm + (zn - zm) * w
        }
    }

    /// World wetness mask in `[0, 1]`.
    #[inline]
    pub fn wetness_at(&self, x: f32, y: f32) -> f32 {
        let wm = self.macro_grid.sample_wetness(x, y);
        let b = self.near_blend(x, y);
        if b <= 0.0 {
            wm
        } else {
            let wn = self.near_grid.as_ref().unwrap().sample_wetness(x, y);
            wm + (wn - wm) * b
        }
    }

    /// World sediment mask.
    #[inline]
    pub fn sediment_at(&self, x: f32, y: f32) -> f32 {
        let sm = self.macro_grid.sample_sediment(x, y);
        let b = self.near_blend(x, y);
        if b <= 0.0 {
            sm
        } else {
            let sn = self.near_grid.as_ref().unwrap().sample_sediment(x, y);
            sm + (sn - sm) * b
        }
    }

    /// World insolation / sun-exposure mask in `[0, 1]` when a `SunWeather` layer ran (`None` otherwise).
    #[inline]
    pub fn sun_at(&self, x: f32, y: f32) -> Option<f32> {
        if !self.macro_grid.has_sun_mask {
            return None;
        }
        let sm = self.macro_grid.sample_sun(x, y);
        let b = self.near_blend(x, y);
        if b <= 0.0 {
            Some(sm)
        } else if let Some(ref ng) = self.near_grid {
            if ng.has_sun_mask {
                let sn = ng.sample_sun(x, y);
                Some(sm + (sn - sm) * b)
            } else {
                Some(sm)
            }
        } else {
            Some(sm)
        }
    }

    /// Central-difference world gradient `[dz/dx, dz/dy]` at step `eps` metres.
    #[inline]
    pub fn gradient_at(&self, x: f32, y: f32, eps: f32) -> [f32; 2] {
        let e = eps.max(0.15);
        let hx0 = self.height_at(x - e, y);
        let hx1 = self.height_at(x + e, y);
        let hy0 = self.height_at(x, y - e);
        let hy1 = self.height_at(x, y + e);
        [(hx1 - hx0) / (2.0 * e), (hy1 - hy0) / (2.0 * e)]
    }

    /// Unit outward world-space surface normal (Z up).
    #[inline]
    pub fn normal_at(&self, x: f32, y: f32, eps: f32) -> [f32; 3] {
        let [gx, gy] = self.gradient_at(x, y, eps);
        let inv = 1.0 / (gx * gx + gy * gy + 1.0).sqrt();
        [-gx * inv, -gy * inv, inv]
    }

    /// Four terrain masks at `(x, y)`: `[slope_01, height_01, wetness_01, wind_side_01]`.
    /// - `slope_01`: `1 - normal.z` scaled so `45 deg -> ~0.7`, `90 deg -> 1.0` (`acos(nz) / (pi/2)`).
    /// - `height_01`: normalized `[z_min, z_max] -> [0, 1]`.
    /// - `wetness_01`: flow accumulation + valley concavity in `[0, 1]`.
    /// - `wind_side_01`: `1.0` facing directly into the wind (stoss), `0.0` sheltered leeward slip face.
    #[inline]
    pub fn masks_at(&self, x: f32, y: f32, eps: f32) -> [f32; 4] {
        let z = self.height_at(x, y);
        let n = self.normal_at(x, y, eps);
        let slope_rad = n[2].clamp(0.0, 1.0).acos();
        let slope_01 = (slope_rad / std::f32::consts::FRAC_PI_2).clamp(0.0, 1.0);
        let span = (self.z_max - self.z_min).max(1e-3);
        let height_01 = ((z - self.z_min) / span).clamp(0.0, 1.0);
        let wet = self.wetness_at(x, y).clamp(0.0, 1.0);
        // Upwind vector points opposite to wind travel direction (`-wind_dir`).
        let wind_dot = -(n[0] * self.wind_dir[0] + n[1] * self.wind_dir[1]);
        let wind_01 = (0.5 + 1.15 * wind_dot).clamp(0.0, 1.0);
        [slope_01, height_01, wet, wind_01]
    }

    /// Effective finest sample spacing at `(x, y)` in metres.
    #[inline]
    pub fn sample_eps(&self, x: f32, y: f32) -> f32 {
        if self.near_blend(x, y) > 0.25
            && let Some(ref ng) = self.near_grid
        {
            let [cx, cy] = ng.cell_size();
            return 0.5 * (cx + cy);
        }
        let [cx, cy] = self.macro_grid.cell_size();
        0.5 * (cx + cy)
    }
}

/// Evaluates all layers in `spec.layers` sequentially onto `grid`.
fn eval_layers(
    grid: &mut HeightGrid,
    spec: &LandSpec,
    base_dir: &Path,
    hooks: &mut dyn LandGpuHooks,
    run_full_erosion: bool,
) -> Result<(bool, bool), Error> {
    let w = grid.width;
    let h = grid.height;
    let [cx, cy] = grid.cell_size();
    let bounds = grid.bounds;
    let mut used_gpu_erosion = false;
    let mut used_gpu_slang = false;

    for (layer_idx, layer) in spec.layers.iter().enumerate() {
        let layer_seed = spec.seed.wrapping_add((layer_idx as u32).wrapping_mul(9973));
        match layer {
            LayerSpec::Base {
                form,
                height,
                wavelength,
                at,
                radius,
                angle_degrees,
                wind_degrees,
                slip_degrees,
                style,
                sharpness,
                peaks,
                width,
                sea_level,
                blend,
                seed_offset,
            } => {
                let wd = wind_degrees.unwrap_or(spec.wind_degrees);
                let s = layer_seed.wrapping_add(*seed_offset);
                grid.z.par_chunks_mut(w).enumerate().for_each(|(iy, row)| {
                    let v = iy as f32 / (h - 1).max(1) as f32;
                    let y = bounds[1] + v * (bounds[3] - bounds[1]);
                    for (ix, z) in row.iter_mut().enumerate() {
                        let u = ix as f32 / (w - 1).max(1) as f32;
                        let x = bounds[0] + u * (bounds[2] - bounds[0]);
                        let val = eval_base(
                            x,
                            y,
                            *form,
                            *height,
                            *wavelength,
                            *at,
                            *radius,
                            *angle_degrees,
                            wd,
                            *slip_degrees,
                            *style,
                            *sharpness,
                            *peaks,
                            *width,
                            *sea_level,
                            s,
                        );
                        *z = blend_height(*z, val, *blend);
                    }
                });
            }
            LayerSpec::Noise {
                mode,
                octaves,
                scale,
                amplitude,
                persistence,
                lacunarity,
                warp_strength,
                warp_scale,
                blend,
                at,
                radius,
                min_height,
                max_height,
                seed_offset,
            } => {
                let s = layer_seed.wrapping_add(*seed_offset);
                grid.z.par_chunks_mut(w).enumerate().for_each(|(iy, row)| {
                    let v = iy as f32 / (h - 1).max(1) as f32;
                    let y = bounds[1] + v * (bounds[3] - bounds[1]);
                    for (ix, z) in row.iter_mut().enumerate() {
                        let u = ix as f32 / (w - 1).max(1) as f32;
                        let x = bounds[0] + u * (bounds[2] - bounds[0]);
                        let mut weight = 1.0f32;
                        if let (Some(c), Some(r)) = (at, radius) {
                            let d = ((x - c[0]).powi(2) + (y - c[1]).powi(2)).sqrt();
                            weight *= 1.0 - smoothstep(r * 0.4, *r, d);
                        }
                        if let Some(lo) = min_height {
                            weight *= smoothstep(*lo - 5.0, *lo + 5.0, *z);
                        }
                        if let Some(hi) = max_height {
                            weight *= 1.0 - smoothstep(*hi - 5.0, *hi + 5.0, *z);
                        }
                        if weight <= 1e-4 {
                            continue;
                        }
                        let n = multi_noise(
                            x,
                            y,
                            *mode,
                            *octaves,
                            *scale,
                            *persistence,
                            *lacunarity,
                            *warp_strength,
                            *warp_scale,
                            s,
                        );
                        *z = blend_height(*z, n * *amplitude * weight, *blend);
                    }
                });
            }
            LayerSpec::Terraces {
                step_height,
                sharpness,
                warp,
                min_slope_degrees,
                min_height,
                max_height,
            } => {
                let step = step_height.max(0.25);
                let sharp = sharpness.clamp(0.05, 0.98);
                let min_tan = min_slope_degrees.clamp(0.0, 80.0).to_radians().tan();
                let prev = grid.z.clone();
                grid.z.par_chunks_mut(w).enumerate().for_each(|(iy, row)| {
                    let ym = iy.saturating_sub(1);
                    let yp = (iy + 1).min(h - 1);
                    let v = iy as f32 / (h - 1).max(1) as f32;
                    let y = bounds[1] + v * (bounds[3] - bounds[1]);
                    for (ix, z) in row.iter_mut().enumerate() {
                        let cur = prev[iy * w + ix];
                        let mut weight = 1.0f32;
                        if let Some(lo) = min_height {
                            weight *= smoothstep(*lo - step, *lo, cur);
                        }
                        if let Some(hi) = max_height {
                            weight *= 1.0 - smoothstep(*hi, *hi + step, cur);
                        }
                        if min_tan > 0.0 {
                            let xm = ix.saturating_sub(1);
                            let xp = (ix + 1).min(w - 1);
                            let gx = (prev[iy * w + xp] - prev[iy * w + xm])
                                / (((xp - xm).max(1) as f32) * cx);
                            let gy = (prev[yp * w + ix] - prev[ym * w + ix])
                                / (((yp - ym).max(1) as f32) * cy);
                            let slope = (gx * gx + gy * gy).sqrt();
                            weight *= smoothstep(min_tan * 0.7, min_tan * 1.3, slope);
                        }
                        if weight <= 1e-4 {
                            continue;
                        }
                        let u = ix as f32 / (w - 1).max(1) as f32;
                        let x = bounds[0] + u * (bounds[2] - bounds[0]);
                        let woff = if *warp > 0.0 {
                            perlin2(x / (step * 14.0), y / (step * 14.0), layer_seed) * *warp
                        } else {
                            0.0
                        };
                        let q = (cur + woff) / step;
                        let base_s = q.floor();
                        let f = q - base_s;
                        let margin = 0.5 * (1.0 - sharp);
                        let shaped = smoothstep(margin, 1.0 - margin, f);
                        let target = (base_s + shaped) * step - woff;
                        *z = cur + (target - cur) * weight;
                    }
                });
            }
            LayerSpec::Erosion {
                iterations,
                rain,
                evaporation,
                capacity,
                dissolve,
                deposit,
                talus_degrees,
                thermal_iterations,
                thermal_rate,
                gpu,
            } => {
                let iters = if run_full_erosion {
                    *iterations
                } else {
                    (*iterations / 3).min(40)
                };
                let t_iters = if run_full_erosion {
                    *thermal_iterations
                } else {
                    (*thermal_iterations / 2).min(15)
                };
                let params = ErosionParams {
                    iterations: iters,
                    rain: *rain,
                    evaporation: *evaporation,
                    capacity: *capacity,
                    dissolve: *dissolve,
                    deposit: *deposit,
                    talus_degrees: *talus_degrees,
                    thermal_iterations: t_iters,
                    thermal_rate: *thermal_rate,
                    gpu: *gpu,
                };
                // Multi-scale coarse-to-fine hydraulic stream erosion: when a large grid requests
                // long hydraulic erosion (iterations >= 160), carve deep macro valleys/gullies on
                // a 4x coarser grid first (fast + full-watershed reach), apply the delta, then refine!
                if run_full_erosion && iters >= 160 && w >= 512 && h >= 512 {
                    let cw = (w / 4).max(64);
                    let ch = (h / 4).max(64);
                    let mut coarse_z = vec![0.0f32; cw * ch];
                    for cy_i in 0..ch {
                        let sy = (cy_i * (h - 1)) / (ch - 1).max(1);
                        for cx_i in 0..cw {
                            let sx = (cx_i * (w - 1)) / (cw - 1).max(1);
                            coarse_z[cy_i * cw + cx_i] = grid.z[sy * w + sx];
                        }
                    }
                    let coarse_orig = coarse_z.clone();
                    let mut coarse_wet = vec![0.0f32; cw * ch];
                    let mut coarse_sed = vec![0.0f32; cw * ch];
                    let macro_params = ErosionParams {
                        iterations: (iters * 4).min(2400),
                        thermal_iterations: 0,
                        ..params
                    };
                    let ran_macro_gpu = if *gpu {
                        hooks.run_erosion(
                            cw,
                            ch,
                            cx * 4.0,
                            cy * 4.0,
                            &macro_params,
                            &mut coarse_z,
                            &mut coarse_wet,
                            &mut coarse_sed,
                        )?
                    } else {
                        false
                    };
                    if ran_macro_gpu {
                        used_gpu_erosion = true;
                    } else {
                        erode_cpu(
                            cw,
                            ch,
                            cx * 4.0,
                            cy * 4.0,
                            &macro_params,
                            &mut coarse_z,
                            &mut coarse_wet,
                            &mut coarse_sed,
                        );
                    }
                    // Bilinearly apply the macro-carved valley delta & watershed wetness to the fine grid.
                    let coarse_delta: Vec<f32> = coarse_z
                        .iter()
                        .zip(&coarse_orig)
                        .map(|(a, b)| a - b)
                        .collect();
                    let sample_coarse = |buf: &[f32], u: f32, v: f32| -> f32 {
                        let fx = u * (cw - 1) as f32;
                        let fy = v * (ch - 1) as f32;
                        let x0 = fx.floor() as usize;
                        let y0 = fy.floor() as usize;
                        let x1 = (x0 + 1).min(cw - 1);
                        let y1 = (y0 + 1).min(ch - 1);
                        let tx = fx - x0 as f32;
                        let ty = fy - y0 as f32;
                        let a = buf[y0 * cw + x0];
                        let b = buf[y0 * cw + x1];
                        let c = buf[y1 * cw + x0];
                        let d = buf[y1 * cw + x1];
                        (a + (b - a) * tx) * (1.0 - ty) + (c + (d - c) * tx) * ty
                    };
                    for iy in 0..h {
                        let v = iy as f32 / (h - 1).max(1) as f32;
                        for ix in 0..w {
                            let u = ix as f32 / (w - 1).max(1) as f32;
                            let idx = iy * w + ix;
                            grid.z[idx] += sample_coarse(&coarse_delta, u, v);
                            grid.wetness[idx] += sample_coarse(&coarse_wet, u, v) * 0.65;
                            grid.sediment[idx] += sample_coarse(&coarse_sed, u, v) * 0.5;
                        }
                    }
                }
                let ran_gpu = if *gpu {
                    hooks.run_erosion(
                        w,
                        h,
                        cx,
                        cy,
                        &params,
                        &mut grid.z,
                        &mut grid.wetness,
                        &mut grid.sediment,
                    )?
                } else {
                    false
                };
                if ran_gpu {
                    used_gpu_erosion = true;
                } else {
                    erode_cpu(
                        w,
                        h,
                        cx,
                        cy,
                        &params,
                        &mut grid.z,
                        &mut grid.wetness,
                        &mut grid.sediment,
                    );
                }
            }
            LayerSpec::Slang {
                file,
                function,
                blend,
                amplitude,
                offset,
            } => {
                let path = if Path::new(file).is_absolute() {
                    std::path::PathBuf::from(file)
                } else {
                    base_dir.join(file)
                };
                let evaluated =
                    hooks.eval_slang_height(&path, function, bounds, w, h, &grid.z)?;
                used_gpu_slang = true;
                for (z, &v) in grid.z.iter_mut().zip(&evaluated) {
                    let val = if v.is_finite() { v * *amplitude + *offset } else { 0.0 };
                    *z = blend_height(*z, val, *blend);
                }
            }
            LayerSpec::Heightmap {
                file,
                min_height,
                max_height,
                blend,
                bounds: hm_bounds,
            } => {
                let path = if Path::new(file).is_absolute() {
                    std::path::PathBuf::from(file)
                } else {
                    base_dir.join(file)
                };
                let pic = HeightPicture::read(&path)?;
                let b = hm_bounds.unwrap_or_else(|| spec.world_bounds());
                let bw = (b[2] - b[0]).max(1e-3);
                let bh = (b[3] - b[1]).max(1e-3);
                let span = max_height - min_height;
                grid.z.par_chunks_mut(w).enumerate().for_each(|(iy, row)| {
                    let v_grid = iy as f32 / (h - 1).max(1) as f32;
                    let y = bounds[1] + v_grid * (bounds[3] - bounds[1]);
                    for (ix, z) in row.iter_mut().enumerate() {
                        let u_grid = ix as f32 / (w - 1).max(1) as f32;
                        let x = bounds[0] + u_grid * (bounds[2] - bounds[0]);
                        if x < b[0] || x > b[2] || y < b[1] || y > b[3] {
                            continue;
                        }
                        let u = (x - b[0]) / bw;
                        let v = (y - b[1]) / bh;
                        let val = *min_height + pic.sample(u, v) * span;
                        *z = blend_height(*z, val, *blend);
                    }
                });
            }
            LayerSpec::Flatten {
                at,
                size,
                yaw,
                height,
                falloff,
            } => {
                let target_z = height.unwrap_or_else(|| grid.sample_z(at[0], at[1]));
                let hx = 0.5 * size[0];
                let hy = 0.5 * size[1];
                let rad = (-yaw).to_radians();
                let ca = rad.cos();
                let sa = rad.sin();
                let fo = falloff.max(0.5);
                grid.z.par_chunks_mut(w).enumerate().for_each(|(iy, row)| {
                    let v = iy as f32 / (h - 1).max(1) as f32;
                    let y = bounds[1] + v * (bounds[3] - bounds[1]);
                    for (ix, z) in row.iter_mut().enumerate() {
                        let u = ix as f32 / (w - 1).max(1) as f32;
                        let x = bounds[0] + u * (bounds[2] - bounds[0]);
                        let dx = x - at[0];
                        let dy = y - at[1];
                        let rx = dx * ca - dy * sa;
                        let ry = dx * sa + dy * ca;
                        let qx = (rx.abs() - hx).max(0.0);
                        let qy = (ry.abs() - hy).max(0.0);
                        let dist = (qx * qx + qy * qy).sqrt();
                        if dist < fo {
                            let t = 1.0 - smoothstep(0.0, fo, dist);
                            *z = *z + (target_z - *z) * t;
                        }
                    }
                });
            }
            LayerSpec::Path {
                points,
                width,
                falloff,
                depth,
                level,
            } => {
                if points.len() < 2 {
                    continue;
                }
                // Sample smoothed centerline elevations along polyline first.
                let seg_z: Vec<f32> = points.iter().map(|p| grid.sample_z(p[0], p[1])).collect();
                let hw = 0.5 * width;
                let fo = falloff.max(0.5);
                let max_d = hw + fo;
                let prev = grid.z.clone();
                grid.z.par_chunks_mut(w).enumerate().for_each(|(iy, row)| {
                    let v = iy as f32 / (h - 1).max(1) as f32;
                    let y = bounds[1] + v * (bounds[3] - bounds[1]);
                    for (ix, z) in row.iter_mut().enumerate() {
                        let u = ix as f32 / (w - 1).max(1) as f32;
                        let x = bounds[0] + u * (bounds[2] - bounds[0]);
                        let mut best_d = f32::INFINITY;
                        let mut best_z = prev[iy * w + ix];
                        for s in 0..points.len() - 1 {
                            let a = points[s];
                            let b = points[s + 1];
                            let abx = b[0] - a[0];
                            let aby = b[1] - a[1];
                            let len2 = abx * abx + aby * aby;
                            let t = if len2 > 1e-8 {
                                (((x - a[0]) * abx + (y - a[1]) * aby) / len2).clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
                            let px = a[0] + abx * t;
                            let py = a[1] + aby * t;
                            let d = ((x - px).powi(2) + (y - py).powi(2)).sqrt();
                            if d < best_d {
                                best_d = d;
                                best_z = seg_z[s] + (seg_z[s + 1] - seg_z[s]) * t;
                            }
                        }
                        if best_d < max_d {
                            let w_path = 1.0 - smoothstep(hw, max_d, best_d);
                            let cur = prev[iy * w + ix];
                            let base_target = if *level { best_z } else { cur };
                            let target = base_target - *depth;
                            *z = cur + (target - cur) * w_path;
                        }
                    }
                });
            }
            LayerSpec::Basalt {
                cell_size,
                height,
                step,
                bevel,
                at,
                radius,
                falloff,
                ..
            } => {
                let s = layer_seed;
                let fo = falloff.max(2.0);
                let bev = (bevel / cell_size.max(0.2)).clamp(0.03, 0.25);
                grid.z.par_chunks_mut(w).enumerate().for_each(|(iy, row)| {
                    let v = iy as f32 / (h - 1).max(1) as f32;
                    let y = bounds[1] + v * (bounds[3] - bounds[1]);
                    for (ix, z) in row.iter_mut().enumerate() {
                        let u = ix as f32 / (w - 1).max(1) as f32;
                        let x = bounds[0] + u * (bounds[2] - bounds[0]);
                        let dx = x - at[0];
                        let dy = y - at[1];
                        let dist = (dx * dx + dy * dy).sqrt();
                        if dist > *radius + fo {
                            continue;
                        }
                        let env = 1.0 - smoothstep(*radius * 0.55, *radius + fo, dist);
                        let ([cx_h, cy_h], edge_norm, cell_h) = hex_cell(dx, dy, *cell_size, s);
                        // Amphitheatre-like rising stepped columns toward the back (+Y) and flanks.
                        let radial_step = ((cx_h * cx_h + cy_h * cy_h).sqrt() / radius.max(1.0)).clamp(0.0, 1.0);
                        let back_rise = smoothstep(-0.6, 0.85, cy_h / radius.max(1.0));
                        let raw_h = height * (0.22 + 0.55 * back_rise + 0.35 * radial_step)
                            + (cell_h - 0.5) * (*step * 2.4);
                        let stepped = (raw_h / step.max(0.2)).round() * step.max(0.2);
                        // Crisp bevelled top rim on every hexagonal column.
                        let cap_bevel = smoothstep(0.0, bev, edge_norm);
                        let col_h = (stepped * (0.86 + 0.14 * cap_bevel)).max(0.0);
                        *z = *z + col_h * env;
                    }
                });
            }
            LayerSpec::RockCliff { .. } | LayerSpec::Overhang { .. } => {
                // Applied in 3D during mesh emission (`mesh.rs` / `overhang.rs`).
            }
            LayerSpec::Uplift {
                iterations,
                uplift,
                k_erode,
                area_exp,
                slope_exp,
                diffusion,
                talus_degrees,
                gravity_scale,
                ridge_bias,
                keep_skyline,
                seed_offset,
            } => {
                let iters = if run_full_erosion {
                    *iterations
                } else {
                    (*iterations / 3).min(24)
                };
                apply_uplift(
                    grid,
                    iters,
                    *uplift,
                    *k_erode,
                    *area_exp,
                    *slope_exp,
                    *diffusion,
                    *talus_degrees,
                    *gravity_scale,
                    *ridge_bias,
                    *keep_skyline,
                    layer_seed.wrapping_add(*seed_offset),
                );
            }
            LayerSpec::Gravity {
                scale,
                mode,
                direction_degrees,
                tilt_degrees,
                center,
                swirl,
                iterations,
                talus_degrees,
                strength,
                ..
            } => {
                let iters = if run_full_erosion {
                    *iterations
                } else {
                    (*iterations / 2).min(20)
                };
                apply_gravity(
                    grid,
                    *scale,
                    *mode,
                    *direction_degrees,
                    *tilt_degrees,
                    *center,
                    *swirl,
                    iters,
                    *talus_degrees,
                    *strength,
                );
            }
            LayerSpec::SunWeather {
                sun_azimuth_degrees,
                sun_elevation_degrees,
                iterations,
                lit_talus_degrees,
                shade_talus_degrees,
                melt_depth,
                shade_crispness,
            } => {
                let iters = if run_full_erosion {
                    *iterations
                } else {
                    (*iterations / 2).min(18)
                };
                apply_sun_weather(
                    grid,
                    *sun_azimuth_degrees,
                    *sun_elevation_degrees,
                    iters,
                    *lit_talus_degrees,
                    *shade_talus_degrees,
                    *melt_depth,
                    *shade_crispness,
                );
            }
            LayerSpec::Strata {
                band_height,
                cap_ratio,
                undercut,
                warp,
                dip_xy,
                iterations,
                seed_offset,
            } => {
                let iters = if run_full_erosion {
                    *iterations
                } else {
                    (*iterations / 2).min(12)
                };
                apply_strata(
                    grid,
                    *band_height,
                    *cap_ratio,
                    *undercut,
                    *warp,
                    *dip_xy,
                    iters,
                    layer_seed.wrapping_add(*seed_offset),
                );
            }
            LayerSpec::Karst {
                tower_spacing,
                tower_height,
                dissolution,
                sinkholes,
                pool_step,
                pool_level,
                rim_height,
                blend,
                seed_offset,
            } => {
                apply_karst(
                    grid,
                    *tower_spacing,
                    *tower_height,
                    *dissolution,
                    *sinkholes,
                    *pool_step,
                    *pool_level,
                    *rim_height,
                    *blend,
                    layer_seed.wrapping_add(*seed_offset),
                );
            }
            LayerSpec::Glacier {
                iterations,
                ice_depth,
                u_width,
                horn_sharpness,
                snowline,
            } => {
                let iters = if run_full_erosion {
                    *iterations
                } else {
                    (*iterations / 2).min(14)
                };
                apply_glacier(
                    grid,
                    iters,
                    *ice_depth,
                    *u_width,
                    *horn_sharpness,
                    *snowline,
                );
            }
            LayerSpec::Aeolian {
                mode,
                wind_degrees,
                secondary_wind_degrees,
                height,
                wavelength,
                sharpness,
                iterations,
                blend,
                seed_offset,
            } => {
                let wd = wind_degrees.unwrap_or(spec.wind_degrees);
                apply_aeolian(
                    grid,
                    *mode,
                    wd,
                    *secondary_wind_degrees,
                    *height,
                    *wavelength,
                    *sharpness,
                    *iterations,
                    *blend,
                    layer_seed.wrapping_add(*seed_offset),
                );
            }
            LayerSpec::Growth {
                form,
                height,
                scale,
                iterations,
                feed,
                kill,
                terrace_steps,
                arms,
                at,
                radius,
                blend,
                seed_offset,
            } => {
                apply_growth(
                    grid,
                    *form,
                    *height,
                    *scale,
                    *iterations,
                    *feed,
                    *kill,
                    *terrace_steps,
                    *arms,
                    *at,
                    *radius,
                    *blend,
                    layer_seed.wrapping_add(*seed_offset),
                );
            }
            LayerSpec::Skyline {
                points,
                width,
                sharpness,
                hold,
                spurs,
                blend,
            } => {
                apply_skyline(
                    grid,
                    points,
                    *width,
                    *sharpness,
                    *hold,
                    *spurs,
                    *blend,
                    layer_seed,
                );
            }
            LayerSpec::ComposeMask {
                mode,
                at,
                radius,
                falloff,
                strength,
                target_height,
            } => {
                apply_compose_mask(
                    grid,
                    *mode,
                    *at,
                    *radius,
                    *falloff,
                    *strength,
                    *target_height,
                    layer_seed,
                );
            }
            LayerSpec::Ridges {
                crests,
                river,
                valley_height,
                slope_degrees,
                concavity,
                spur_strength,
                spur_spacing,
                sharpness,
                skyline_relief,
                warp,
                soften,
                blend,
                seed_offset,
            } => {
                crate::land::ridges::apply_ridges_layer(
                    grid,
                    crests,
                    river.as_ref(),
                    *valley_height,
                    *slope_degrees,
                    *concavity,
                    *spur_strength,
                    *spur_spacing,
                    *sharpness,
                    *skyline_relief,
                    *warp,
                    *soften,
                    *blend,
                    layer_seed.wrapping_add(*seed_offset),
                );
            }
        }
    }
    if grid.has_skyline {
        enforce_skyline(grid);
    }
    Ok((used_gpu_erosion, used_gpu_slang))
}
