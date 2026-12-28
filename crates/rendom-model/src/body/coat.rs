//! Procedural coat (mackerel/classic/spotted/solid tabby), directional clumped fur
//! tangent-space normal map, roughness map, and glossy slit-pupil cat eye texture.

use super::spec::{CoatPattern, CoatSpec, ResolvedBody};
use crate::maps::{
    EMPTY, add_picture, atlas_texels, byte, corners, encode, gutter, normal, place, tangent,
};
use rayon::prelude::*;
use rendom_core::Error;
use rendom_core::math::{Vec3, add, cross, dot, normalize, scale, sub};
use rendom_mesh::Mesh;

fn hash3(x: i32, y: i32, z: i32) -> f32 {
    let mut n = x
        .wrapping_mul(374761393)
        .wrapping_add(y.wrapping_mul(668265263))
        .wrapping_add(z.wrapping_mul(2147483647));
    n = (n ^ (n >> 13)).wrapping_mul(1274126177);
    ((n ^ (n >> 16)) as u32) as f32 / (u32::MAX as f32)
}

fn value_noise(p: Vec3) -> f32 {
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
    let c000 = hash3(ix, iy, iz);
    let c100 = hash3(ix + 1, iy, iz);
    let c010 = hash3(ix, iy + 1, iz);
    let c110 = hash3(ix + 1, iy + 1, iz);
    let c001 = hash3(ix, iy, iz + 1);
    let c101 = hash3(ix + 1, iy, iz + 1);
    let c011 = hash3(ix, iy + 1, iz + 1);
    let c111 = hash3(ix + 1, iy + 1, iz + 1);

    let x00 = lerp(c000, c100, ux);
    let x10 = lerp(c010, c110, ux);
    let x01 = lerp(c001, c101, ux);
    let x11 = lerp(c011, c111, ux);
    let y0 = lerp(x00, x10, uy);
    let y1 = lerp(x01, x11, uy);
    lerp(y0, y1, uz)
}

fn fbm3(mut p: Vec3) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    for _ in 0..3 {
        sum += amp * value_noise(p);
        p = [p[0] * 2.07 + 13.1, p[1] * 2.03 + 7.7, p[2] * 2.05 + 3.3];
        amp *= 0.5;
    }
    sum
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

struct Landmarks {
    nose: Vec3,
    head: Vec3,
    chest: Vec3,
    pelvis: Vec3,
    ears: Vec<(Vec3, Vec3)>,
    eyes: Vec<Vec3>,
    tail: Vec<Vec3>,
    limbs: Vec<(Vec3, Vec3)>,
}

fn extract_landmarks(body: &ResolvedBody) -> Landmarks {
    let find = |name: &str| {
        body.joint_index
            .get(name)
            .map(|&i| body.joints[i].at)
    };
    let head = find("head").unwrap_or([0.0, -0.20, 0.29]);
    let nose = find("muzzle").unwrap_or([head[0], head[1] - 0.045, head[2] - 0.015]);
    let chest = find("chest").unwrap_or([0.0, -0.09, 0.21]);
    let pelvis = find("pelvis").unwrap_or([0.0, 0.14, 0.22]);

    let mut ears = Vec::new();
    for suf in ["_L", "_R"] {
        if let (Some(b), Some(t)) = (find(&format!("ear_base{suf}")), find(&format!("ear_tip{suf}"))) {
            ears.push((b, t));
        }
    }
    let eyes = body.eyes.iter().map(|e| e.at).collect();
    let mut tail = Vec::new();
    for j in &body.joints {
        if j.name.starts_with("tail") {
            tail.push(j.at);
        }
    }
    let mut limbs = Vec::new();
    for j in &body.joints {
        if let Some(p) = j.parent {
            let n = j.name.as_str();
            if n.starts_with("elbow")
                || n.starts_with("wrist")
                || n.starts_with("paw")
                || n.starts_with("knee")
                || n.starts_with("hock")
            {
                limbs.push((body.joints[p].at, j.at));
            }
        }
    }
    Landmarks {
        nose,
        head,
        chest,
        pelvis,
        ears,
        eyes,
        tail,
        limbs,
    }
}

fn seg_param(p: Vec3, a: Vec3, b: Vec3) -> (f32, f32) {
    let ab = sub(b, a);
    let len2 = dot(ab, ab).max(1e-8);
    let t = (dot(sub(p, a), ab) / len2).clamp(0.0, 1.0);
    let q = [a[0] + ab[0] * t, a[1] + ab[1] * t, a[2] + ab[2] * t];
    let d = sub(p, q);
    (dot(d, d).sqrt(), t)
}

/// Hair flow direction in world space for realistic fur combing across head, torso, legs, and tail.
fn hair_flow_dir(p: Vec3, lm: &Landmarks) -> Vec3 {
    // Near face/head: flows radially back from nose over forehead & cheeks.
    let d_head = sub(p, lm.head);
    if dot(d_head, d_head).sqrt() < 0.075 {
        let from_nose = sub(p, [lm.nose[0], lm.nose[1] - 0.01, lm.nose[2]]);
        return normalize(add(from_nose, [0.0, 0.06, -0.015]));
    }
    // Near tail: flows along tail axis toward tip.
    if lm.tail.len() >= 2 && p[1] > lm.pelvis[1] + 0.03 {
        let mut best_d = f32::MAX;
        let mut best_dir = [0.0, 1.0, 0.2];
        for w in lm.tail.windows(2) {
            let (d, _) = seg_param(p, w[0], w[1]);
            if d < best_d {
                best_d = d;
                best_dir = normalize(sub(w[1], w[0]));
            }
        }
        if best_d < 0.055 {
            return best_dir;
        }
    }
    // Near legs: flows down along limb segment.
    for &(a, b) in &lm.limbs {
        let (d, _) = seg_param(p, a, b);
        if d < 0.045 && p[2] < lm.chest[2] - 0.02 {
            return normalize(sub(b, a));
        }
    }
    // Torso: back along +Y and gently down the flanks.
    normalize([p[0] * 0.6, 1.0, -0.28])
}

/// Evaluate directional clumped fur height scalar (in metres-like units) along the surface.
fn fur_clump_height(p: Vec3, flow: Vec3, scale_f: f32) -> f32 {
    let f = normalize(flow);
    let hint = if f[2].abs() < 0.85 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let u = normalize(cross(f, hint));
    let v = cross(f, u);
    // Anisotropic coordinates: stretched along hair flow (0.24x frequency), tight across tufts (1.0x).
    let along = dot(p, f) * scale_f * 0.26;
    let c1 = dot(p, u) * scale_f * 1.15;
    let c2 = dot(p, v) * scale_f * 1.15;

    // Clump macro-tufts + fine strand grain.
    let clump = fbm3([along * 0.7, c1 * 0.7, c2 * 0.7]);
    let fine = value_noise([along * 2.1, c1 * 2.4, c2 * 2.4]);
    // Ridged tuft silhouette for soft painterly clumps.
    let ridge = 1.0 - (2.0 * clump - 1.0).abs();
    0.72 * ridge + 0.28 * fine
}

fn eval_coat_sample(p: Vec3, n: Vec3, coat: &CoatSpec, lm: &Landmarks) -> ([f32; 3], f32, f32) {
    // Returns (linear_rgb, roughness, fur_mask 0..1)
    let flow = hair_flow_dir(p, lm);
    let tuft = fur_clump_height(p, flow, coat.fur_scale * 0.90);
    // Multi-scale organic warp + fine agouti fur ticking (breaks any ruler-like regularity).
    let warp_macro = (fbm3([p[0] * 10.5, p[1] * 10.5, p[2] * 10.5]) - 0.5) * 0.044;
    let warp_mid = (fbm3([p[0] * 24.0 + 3.7, p[1] * 24.0, p[2] * 24.0 + 1.9]) - 0.5) * 0.018;
    let warp = warp_macro + warp_mid + (tuft - 0.5) * 0.011;
    let agouti_tick = (value_noise([p[0] * 210.0, p[1] * 210.0, p[2] * 210.0]) - 0.5) * 0.16;
    let grain = (fbm3([p[0] * 78.0, p[1] * 78.0, p[2] * 78.0]) - 0.5) * 0.15
        + (tuft - 0.5) * 0.12
        + agouti_tick;

    // 1. Rich warm mackerel tabby base: deep golden-chestnut dorsal warmth, warm sandy flanks.
    let mut col = coat.base_colour;
    let back_rich = smoothstep(-0.15, 0.72, n[2]);
    let warm_ochre = [
        (col[0] * 1.18).min(0.95),
        (col[1] * 1.06).min(0.95),
        (col[2] * 0.88).min(0.95),
    ];
    let deep_back = [col[0] * 0.76, col[1] * 0.68, col[2] * 0.58];
    col = mix3(mix3(warm_ochre, coat.belly_colour, 0.18), deep_back, back_rich);

    // 2. Dense, broken, varied-width organic mackerel tabby markings (never ruler-spaced!).
    let stripe_mask = match coat.pattern {
        CoatPattern::Solid => 0.0,
        CoatPattern::MackerelTabby | CoatPattern::ClassicTabby => {
            // Rich dark dorsal spine saddle from nape/neck all the way into the tail base.
            let spine_w = 0.016 + 0.014 * fbm3([p[0] * 18.0, p[1] * 12.0, p[2] * 18.0]);
            let dorsal_core = (1.0 - smoothstep(spine_w, spine_w + 0.030, p[0].abs() + warp * 0.32))
                * smoothstep(0.32, 0.78, n[2])
                * smoothstep(lm.head[1] + 0.015, lm.head[1] + 0.055, p[1]);
            // Subtle flanking parallel spine lines on either side of the dorsal saddle.
            let dorsal_flank = (1.0 - smoothstep(0.005, 0.013, (p[0].abs() - 0.028 + warp * 0.22).abs()))
                * smoothstep(0.30, 0.70, n[2])
                * smoothstep(lm.chest[1] - 0.04, lm.chest[1] + 0.02, p[1])
                * (1.0 - smoothstep(lm.pelvis[1] + 0.02, lm.pelvis[1] + 0.08, p[1]))
                * 0.65;
            let dorsal = dorsal_core.max(dorsal_flank);

            // Dense broken vertical mackerel stripes across neck, shoulders, ribs, flanks & upper haunches:
            // non-uniform phase spacing + varying bar thickness + vertical break-up into dashes/spots!
            let body_zone = smoothstep(lm.head[1] + 0.020, lm.chest[1] - 0.015, p[1])
                * (1.0 - smoothstep(lm.pelvis[1] + 0.050, lm.pelvis[1] + 0.095, p[1]))
                * smoothstep(0.080, 0.140, p[2])
                * smoothstep(-0.32, 0.14, n[2]);
            // Sweep lines naturally back along ribs, and slightly steeper down the haunch/shoulder.
            let sweep = if p[1] > 0.04 { 0.34 } else { 0.24 };
            let curve_y = p[1] + sweep * (0.22 - p[2]).max(0.0) + warp * 0.85;
            // Non-uniform phase distortion gives adjacent stripes different spacings & widths.
            let phase_jitter = 2.4 * (curve_y * 29.0 + 0.7).sin()
                + 1.7 * fbm3([p[0] * 13.0 + 5.1, curve_y * 15.0, p[2] * 13.0]);
            let primary_wave = (0.5 + 0.5 * (curve_y * 172.0 + phase_jitter).sin()).powf(1.55);
            // Secondary offset broken tiger wisps between main ribs for realistic varied thickness.
            let secondary_wave =
                (0.5 + 0.5 * (curve_y * 260.0 - phase_jitter * 0.8 + 1.7).sin()).powf(2.5) * 0.78;
            let combined_wave = primary_wave.max(secondary_wave);
            // Break vertical bars organically into dashes & spots (stronger break-up lower on flanks/haunches).
            let break_noise = fbm3([p[0] * 22.0 + 9.2, curve_y * 14.0, p[2] * 38.0 + 4.1]);
            let lower_break = 1.0 - smoothstep(0.11, 0.20, p[2]);
            let width_thresh = 0.32 + 0.22 * fbm3([p[0] * 16.0, p[1] * 22.0 + 2.3, p[2] * 16.0])
                + 0.16 * lower_break * (1.0 - break_noise);
            let break_keep = smoothstep(0.22 + 0.18 * lower_break, 0.58, break_noise);
            let torso_stripes = body_zone
                * smoothstep(width_thresh, (width_thresh + 0.22).min(0.92), combined_wave)
                * (0.48 + 0.52 * break_keep);

            // Curved tabby chest / throat "necklace" bands on upper chest front.
            let chest_zone = smoothstep(-0.20, -0.72, n[1])
                * smoothstep(0.155, 0.185, p[2])
                * (1.0 - smoothstep(0.235, 0.275, p[2]))
                * (1.0 - smoothstep(0.032, 0.062, p[0].abs()));
            let neck_arc = p[2] - 0.32 * p[0] * p[0] * 14.0 + warp * 0.35;
            let necklace = chest_zone
                * smoothstep(0.45, 0.78, (0.5 + 0.5 * (neck_arc * 220.0).sin()).powf(2.2))
                * 0.78;

            // Irregular dark tail rings along tail length + velvety dark tail tip.
            let mut tail_rings = 0.0f32;
            if lm.tail.len() >= 2 && p[1] > lm.pelvis[1] + 0.025 {
                let mut best_d = f32::MAX;
                let mut best_arc = 0.0f32;
                let mut accum = 0.0f32;
                for w in lm.tail.windows(2) {
                    let seg_len = dot(sub(w[1], w[0]), sub(w[1], w[0])).sqrt();
                    let (d, t) = seg_param(p, w[0], w[1]);
                    if d < best_d {
                        best_d = d;
                        best_arc = accum + t * seg_len;
                    }
                    accum += seg_len;
                }
                if best_d < 0.044 {
                    let tail_phase = best_arc * 175.0 + 1.2 * (best_arc * 31.0).sin() + warp * 55.0;
                    let ring = (0.5 + 0.5 * tail_phase.sin()).powf(1.9);
                    let tip_dark = smoothstep(accum * 0.74, accum * 0.93, best_arc);
                    tail_rings = smoothstep(0.32, 0.68, ring).max(tip_dark * 0.94);
                }
            }

            // Broken dark leg bracelets wrapping forelegs and hindlegs (slightly pitched & irregular).
            let mut leg_bars = 0.0f32;
            let max_leg_z = if p[1] < 0.0 { 0.165 } else { 0.135 };
            if p[2] > 0.028 && p[2] < max_leg_z {
                let leg_fade = 1.0 - smoothstep(max_leg_z - 0.028, max_leg_z, p[2]);
                for &(a, b) in &lm.limbs {
                    let (d, _) = seg_param(p, a, b);
                    if d < 0.042 {
                        let leg_coord = p[2] + 0.16 * p[1] + warp * 0.45;
                        let bar = (0.5 + 0.5 * (leg_coord * 195.0 + 0.9 * (leg_coord * 45.0).sin()).sin()).powf(2.0);
                        let brk = 0.55 + 0.45 * fbm3([p[0] * 35.0, p[1] * 35.0, p[2] * 35.0]);
                        leg_bars = leg_bars.max(smoothstep(0.38, 0.72, bar * brk) * 0.84 * leg_fade);
                    }
                }
            }

            // Crisp 5-line forehead tabby "M" fanning back over crown & nape + bold cheek mascara ribbons.
            let mut face_marks = 0.0f32;
            let rel_h = sub(p, lm.head);
            if dot(rel_h, rel_h).sqrt() < 0.082 {
                if p[1] < lm.head[1] + 0.042 && p[2] > lm.head[2] + 0.002 && p[2] < lm.head[2] + 0.056 {
                    let ax = p[0].abs() + warp * 0.08;
                    let fan = 0.16 * (p[1] - (lm.head[1] - 0.036)).max(0.0);
                    // Central tabby pair + brow M arches + outer temple stripes.
                    let s0 = 1.0 - smoothstep(0.0014, 0.0044, (ax - 0.0022).abs());
                    let s1 = 1.0 - smoothstep(0.0016, 0.0048, (ax - (0.0092 + fan * 0.45)).abs());
                    let s2 = 1.0 - smoothstep(0.0016, 0.0048, (ax - (0.0178 + fan * 0.85)).abs());
                    let s3 = 1.0 - smoothstep(0.0016, 0.0048, (ax - (0.0265 + fan * 1.05)).abs());
                    let m_mask = smoothstep(lm.head[2] + 0.003, lm.head[2] + 0.011, p[2])
                        * (1.0 - smoothstep(lm.head[2] + 0.046, lm.head[2] + 0.056, p[2]))
                        * smoothstep(lm.nose[1] - 0.002, lm.nose[1] + 0.012, p[1]);
                    face_marks = face_marks.max(s0.max(s1).max(s2).max(s3) * m_mask * 0.92);
                }
                // Bold feline cheek mascara ribbons sweeping back from outer eye corner & cheek.
                if p[0].abs() > 0.024 && p[1] > lm.nose[1] + 0.006 && p[1] < lm.head[1] + 0.036 {
                    let dy = p[1] - lm.head[1];
                    let dz1 = (p[2] - (lm.head[2] - 0.003 - 0.20 * dy + warp * 0.12)).abs();
                    let dz2 = (p[2] - (lm.head[2] - 0.015 - 0.16 * dy + warp * 0.12)).abs();
                    let line = (1.0 - smoothstep(0.0018, 0.0052, dz1))
                        .max(1.0 - smoothstep(0.0018, 0.0052, dz2));
                    let fade_back = 1.0 - smoothstep(lm.head[1] + 0.014, lm.head[1] + 0.034, p[1]);
                    face_marks = face_marks.max(line * fade_back * 0.88);
                }
            }

            dorsal
                .max(torso_stripes)
                .max(necklace)
                .max(tail_rings)
                .max(leg_bars)
                .max(face_marks)
        }
        CoatPattern::Spotted => {
            let s = fbm3([p[0] * 38.0, p[1] * 38.0, p[2] * 38.0]);
            smoothstep(0.55, 0.70, s) * smoothstep(-0.2, 0.3, n[2])
        }
    };
    col = mix3(col, coat.stripe_colour, stripe_mask * 0.94);

    // 3. Soft warm cream underside: belly, chest bib, chin, muzzle pads, eye-ring halo, and neat paw socks.
    let belly = smoothstep(-0.14, -0.68, n[2])
        * (1.0 - smoothstep(0.030, 0.068, p[0].abs()))
        * smoothstep(lm.chest[1] - 0.06, lm.chest[1] + 0.01, p[1])
        * (1.0 - smoothstep(lm.pelvis[1] + 0.02, lm.pelvis[1] + 0.07, p[1]));
    let chest_bib = (1.0 - smoothstep(0.016, 0.044, p[0].abs()))
        * smoothstep(-0.35, -0.78, n[1])
        * smoothstep(0.11, 0.16, p[2])
        * (1.0 - smoothstep(0.21, 0.25, p[2]))
        * (1.0 - smoothstep(lm.chest[1] + 0.01, lm.chest[1] + 0.06, p[1]));
    let d_muzzle = sub(p, [lm.nose[0], lm.nose[1] + 0.002, lm.nose[2] - 0.011]);
    let muzzle_cream = (1.0 - smoothstep(0.016, 0.028, dot(d_muzzle, d_muzzle).sqrt()))
        * smoothstep(lm.nose[2] + 0.004, lm.nose[2] - 0.006, p[2]);
    let paw_socks = 1.0 - smoothstep(0.018, 0.034, p[2] + warp * 0.25);

    // Warm creamy-tan feline eye-ring halo around the eyes (NO dark black hole / goggles!).
    let mut eye_halo = 0.0f32;
    for &eye_at in &lm.eyes {
        let de = dot(sub(p, eye_at), sub(p, eye_at)).sqrt();
        let halo = (1.0 - smoothstep(0.012, 0.020, de)) * smoothstep(-0.10, -0.55, n[1]);
        eye_halo = eye_halo.max(halo * 0.62);
    }

    let cream_mask = belly
        .max(chest_bib * 0.82)
        .max(muzzle_cream * 0.88)
        .max(paw_socks * 0.88)
        .max(eye_halo);
    col = mix3(col, coat.belly_colour, cream_mask);

    // 4. Ears: darker velvety back & tips, warm blush-pink inner concha.
    let mut fur_mask = 1.0f32;
    let mut rough = 0.85f32;
    for &(eb, et) in &lm.ears {
        let (de, t) = seg_param(p, eb, et);
        if de < 0.034 {
            let tip_t = smoothstep(0.55, 0.95, t);
            col = mix3(col, coat.stripe_colour, tip_t * 0.62);
            let inner = smoothstep(-0.22, -0.75, n[1])
                * (1.0 - smoothstep(0.008, 0.022, de))
                * (1.0 - smoothstep(0.72, 0.92, t));
            col = mix3(col, coat.inner_ear_colour, inner * 0.86);
            fur_mask *= 1.0 - 0.65 * inner;
            rough = rough * (1.0 - inner) + 0.68 * inner;
        }
    }

    // 5. Crisp 3D sculpted triangular cat nose leather + recessed nostril shade (NO painted straight mouth line!).
    let dn = sub(p, [lm.nose[0], lm.nose[1] - 0.009, lm.nose[2] + 0.0025]);
    // Inverted triangle nose leather matching the sculpted nose_leather + nose_tip_v volumes.
    let half_w = (0.0074 + 0.45 * dn[2]).clamp(0.0024, 0.0092);
    let nx = dn[0].abs() / half_w;
    let nz = (dn[2] - 0.0005) / 0.0056;
    let ny = dn[1] / 0.0095;
    let nose_sdf = (nx * nx + nz * nz + ny * ny).sqrt();
    let nose_mask = (1.0 - smoothstep(0.74, 1.04, nose_sdf)) * smoothstep(-0.18, -0.62, n[1]);
    // Subtle dark shading right inside the sculpted nostril dimples.
    let nostril_d = ((dn[0].abs() - 0.0038) / 0.0020).powi(2) + ((dn[2] + 0.0008) / 0.0015).powi(2);
    let nostril = (1.0 - smoothstep(0.45, 1.05, nostril_d.sqrt())) * nose_mask;
    let nose_final = mix3(coat.nose_colour, [0.09, 0.035, 0.035], nostril * 0.78);
    col = mix3(col, nose_final, nose_mask);
    fur_mask *= 1.0 - 0.92 * nose_mask;
    rough = rough * (1.0 - nose_mask) + 0.34 * nose_mask;

    // Delicate feline whisker-pad follicle dots (3 soft rows on each whisker pad).
    if p[1] < lm.nose[1] + 0.004 && p[2] < lm.nose[2] && p[2] > lm.nose[2] - 0.014 && p[0].abs() > 0.007 && p[0].abs() < 0.022 {
        let mut dot_m = 0.0f32;
        for row in 0..3 {
            let rz = lm.nose[2] - 0.0025 - row as f32 * 0.0038;
            for col_i in 0..3 {
                let rx = 0.0095 + col_i as f32 * 0.0042 + row as f32 * 0.0008;
                let dd = ((p[0].abs() - rx).powi(2) + (p[2] - rz).powi(2)).sqrt();
                dot_m = dot_m.max(1.0 - smoothstep(0.0007, 0.0016, dd));
            }
        }
        col = mix3(col, [0.10, 0.07, 0.05], dot_m * 0.58 * smoothstep(-0.20, -0.60, n[1]));
    }

    // Gentle dark-brown crevice shading ONLY deep inside the sculpted 3D parted lip & philtrum groove
    // (driven by normal turning inward/downward inside the sculpted groove, never a flat painted line!).
    if p[1] < lm.nose[1] - 0.001 && p[2] < lm.nose[2] - 0.001 && p[2] > lm.nose[2] - 0.019 && p[0].abs() < 0.017 {
        let groove_curve_z = (lm.nose[2] - 0.0102) - 0.0020 * (p[0].abs() / 0.013).clamp(0.0, 1.0);
        let near_lip = 1.0 - smoothstep(0.0010, 0.0030, (p[2] - groove_curve_z).abs());
        let near_philtrum = (1.0 - smoothstep(0.0008, 0.0024, p[0].abs()))
            * smoothstep(lm.nose[2] - 0.011, lm.nose[2] - 0.008, p[2])
            * (1.0 - smoothstep(lm.nose[2] - 0.002, lm.nose[2], p[2]));
        // Crevice AO intensifies softly where normals tuck inward toward midline/up/down inside the groove.
        let inward_shade = (1.0 - (-n[1]).clamp(0.0, 1.0)) * 0.55 + 0.25;
        let lip_ao = near_lip.max(near_philtrum) * (1.0 - smoothstep(0.012, 0.016, p[0].abs())) * inward_shade * 0.42;
        col = mix3(col, [0.16, 0.11, 0.09], lip_ao);
    }

    // 6. Natural fur tuft shading & agouti grain variation.
    col = [
        (col[0] * (1.0 + grain)).clamp(0.008, 0.96),
        (col[1] * (1.0 + grain)).clamp(0.008, 0.96),
        (col[2] * (1.0 + grain)).clamp(0.008, 0.96),
    ];

    (col, rough, fur_mask)
}

/// Paint procedural colour, directional clumped fur tangent-space normal, and roughness maps
/// directly onto the unwrapped body mesh (`parts[0]`).
pub fn paint_body_coat(mesh: &mut Mesh, body: &ResolvedBody, size: u32) -> Result<(), Error> {
    let coat = body.coat.clone().unwrap_or(CoatSpec {
        pattern: CoatPattern::MackerelTabby,
        base_colour: [0.46, 0.34, 0.24],
        stripe_colour: [0.10, 0.075, 0.06],
        belly_colour: [0.80, 0.74, 0.66],
        nose_colour: [0.62, 0.34, 0.32],
        inner_ear_colour: [0.68, 0.46, 0.44],
        fur_strength: 0.55,
        fur_scale: 95.0,
    });
    let texels = atlas_texels(mesh, size)?;
    let lm = extract_landmarks(body);

    let samples: Vec<Option<([u8; 4], [u8; 4], [u8; 4])>> = texels
        .par_iter()
        .map(|tex| {
            if tex.face == EMPTY {
                return None;
            }
            let cs = corners(mesh, tex.face);
            let p = place(cs, tex.weight);
            let n = normal(cs, tex.weight);
            let (t_vec, b_vec) = tangent(cs, n);

            let (rgb, rough, fur_mask) = eval_coat_sample(p, n, &coat, &lm);

            // Directional clumped fur tangent-space normal perturbation.
            let flow = hair_flow_dir(p, &lm);
            let eps = 0.0014;
            let h0 = fur_clump_height(p, flow, coat.fur_scale);
            let ht = fur_clump_height(add(p, scale(t_vec, eps)), flow, coat.fur_scale);
            let hb = fur_clump_height(add(p, scale(b_vec, eps)), flow, coat.fur_scale);
            let amp = coat.fur_strength * fur_mask;
            let dx = ((h0 - ht) / eps * 0.0042 * amp).clamp(-0.75, 0.75);
            let dy = ((h0 - hb) / eps * 0.0042 * amp).clamp(-0.75, 0.75);
            let tn = normalize([dx, dy, 1.0]);

            let col_px = [encode(rgb[0]), encode(rgb[1]), encode(rgb[2]), 255];
            let norm_px = [
                byte(0.5 * (tn[0] + 1.0)),
                byte(0.5 * (tn[1] + 1.0)),
                byte(0.5 * (tn[2] + 1.0)),
                255,
            ];
            let rough_px = [255, byte(rough), 0, 255];
            Some((col_px, norm_px, rough_px))
        })
        .collect();

    let owners = gutter(samples.iter().map(Option::is_some), size, 8);
    let mut col_buf = Vec::with_capacity((size * size * 4) as usize);
    let mut norm_buf = Vec::with_capacity((size * size * 4) as usize);
    let mut rough_buf = Vec::with_capacity((size * size * 4) as usize);
    for &i in &owners {
        let (c, n, r) = samples
            .get(i as usize)
            .and_then(|s| *s)
            .unwrap_or(([140, 118, 98, 255], [128, 128, 255, 255], [255, 215, 0, 255]));
        col_buf.extend_from_slice(&c);
        norm_buf.extend_from_slice(&n);
        rough_buf.extend_from_slice(&r);
    }

    let p_col = add_picture(mesh, "coat_colour", size, col_buf);
    let p_norm = add_picture(mesh, "coat_normal", size, norm_buf);
    let p_rough = add_picture(mesh, "coat_roughness", size, rough_buf);

    if let Some(mat) = mesh.materials.first_mut() {
        mat.colour = [1.0, 1.0, 1.0, 1.0];
        mat.rough = 1.0;
        mat.metal = 0.0;
        mat.colour_picture = Some(p_col);
        mat.normal_picture = Some((p_norm, 1.0));
        mat.rough_picture = Some(p_rough);
    }
    Ok(())
}

/// Generate a crisp 512x512 stylized feline eye texture (radial emerald/gold iris,
/// vertical slit pupil, dark limbal ring, warm upper-lid shadow) and attach to `"eye"` material.
pub fn paint_eye_texture(mesh: &mut Mesh, body: &ResolvedBody) -> Result<(), Error> {
    let Some(eye) = body.eyes.first() else {
        return Ok(());
    };
    let size = 512u32;
    let mut pixels = vec![0u8; (size * size * 4) as usize];
    let iris_base = eye.iris_colour;
    let slit = eye.pupil_slit.clamp(0.10, 0.85);

    for py in 0..size {
        for px in 0..size {
            let u = (px as f32 + 0.5) / size as f32;
            let v = (py as f32 + 0.5) / size as f32;
            let dx = (u - 0.5) / 0.42;
            let dy = (v - 0.5) / 0.42;
            let r = (dx * dx + dy * dy).sqrt();
            let ang = dy.atan2(dx);

            // Large luminous feline iris filling almost the entire almond aperture (no bug-eyed white ring!).
            let mut rgb = [0.76f32, 0.74, 0.66];
            if r < 0.96 {
                // Radial iris fiber variation + warm golden-amber inner halo + deep forest-green outer limbal ring.
                let fibers = 0.5 + 0.5 * (ang * 28.0 + (r * 14.0).sin() * 1.4).sin();
                let fibers2 = 0.5 + 0.5 * (ang * 53.0 - r * 9.0).cos();
                let fiber_mod = 0.80 + 0.32 * (0.65 * fibers + 0.35 * fibers2);
                let gold_inner = 1.0 - smoothstep(0.22, 0.56, r);
                let limbal = smoothstep(0.74, 0.93, r);

                let inner_gold = [
                    (iris_base[0] * 1.45 + 0.14).min(0.92),
                    (iris_base[1] * 1.15 + 0.06).min(0.92),
                    (iris_base[2] * 0.42).min(0.92),
                ];
                let mut iris = mix3(iris_base, inner_gold, gold_inner * 0.72);
                iris = [iris[0] * fiber_mod, iris[1] * fiber_mod, iris[2] * fiber_mod];
                iris = mix3(iris, [0.025, 0.045, 0.020], limbal * 0.92);
                let edge_t = 1.0 - smoothstep(0.88, 0.96, r);
                rgb = mix3(rgb, iris, edge_t);

                // Expressive feline vertical slit pupil (slightly fuller & warmer, not pin-prick frightened).
                let px_s = dx / (0.58 * slit);
                let py_s = dy / 0.58;
                let pr = (px_s * px_s + py_s * py_s).sqrt();
                let pupil = 1.0 - smoothstep(0.88, 1.02, pr);
                rgb = mix3(rgb, [0.005, 0.005, 0.007], pupil);
            }
            // Soft, warm cast shadow under the upper eyelid across the top third of the iris
            // (replaces harsh black goggle rings with natural depth & calm feline warmth).
            let lid_shadow = smoothstep(0.04, -0.62, dy);
            rgb = mix3(rgb, [rgb[0] * 0.26, rgb[1] * 0.27, rgb[2] * 0.30], lid_shadow * 0.78);

            let idx = ((py * size + px) * 4) as usize;
            pixels[idx] = encode(rgb[0]);
            pixels[idx + 1] = encode(rgb[1]);
            pixels[idx + 2] = encode(rgb[2]);
            pixels[idx + 3] = 255;
        }
    }

    let paint = add_picture(mesh, "eye_colour", size, pixels);
    // Hairline soft dark-brown lash edge strictly at the inner rim (v < 0.14), blending rapidly
    // into the warm pale-cream feline eye-ring fur so the lid joins the face skin invisibly.
    let lid_size = 128u32;
    let (coat_base, coat_belly) = body
        .coat
        .as_ref()
        .map_or(([0.30, 0.185, 0.098], [0.68, 0.57, 0.44]), |c| {
            (c.base_colour, c.belly_colour)
        });
    let lid_fur = mix3(coat_base, coat_belly, 0.56);
    let mut lid_px = vec![0u8; (lid_size * lid_size * 4) as usize];
    for py in 0..lid_size {
        let v = (py as f32 + 0.5) / lid_size as f32;
        let t = smoothstep(0.05, 0.32, v);
        let col = mix3([0.055, 0.040, 0.032], lid_fur, t);
        let px_rgba = [encode(col[0]), encode(col[1]), encode(col[2]), 255];
        for px in 0..lid_size {
            let idx = ((py * lid_size + px) * 4) as usize;
            lid_px[idx..idx + 4].copy_from_slice(&px_rgba);
        }
    }
    let lid_paint = add_picture(mesh, "eyelid_colour", lid_size, lid_px);

    for mat in &mut mesh.materials {
        if mat.name == "eye" {
            mat.colour = [1.0, 1.0, 1.0, 1.0];
            mat.rough = 0.05;
            mat.metal = 0.0;
            mat.colour_picture = Some(paint);
        } else if mat.name == "eyelid" {
            mat.colour = [1.0, 1.0, 1.0, 1.0];
            mat.rough = 0.85;
            mat.metal = 0.0;
            mat.colour_picture = Some(lid_paint);
        }
    }
    Ok(())
}
