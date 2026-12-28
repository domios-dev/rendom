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
    let warp = (fbm3([p[0] * 14.0, p[1] * 14.0, p[2] * 14.0]) - 0.5) * 0.026;
    let grain = (fbm3([p[0] * 65.0, p[1] * 65.0, p[2] * 65.0]) - 0.5) * 0.09;

    // 1. Base fur gradient: warmer/richer on back, lighter toward lower flanks.
    let mut col = coat.base_colour;
    let back_rich = smoothstep(-0.15, 0.75, n[2]);
    col = mix3(
        mix3(col, coat.belly_colour, 0.22),
        [col[0] * 0.94, col[1] * 0.91, col[2] * 0.88],
        back_rich,
    );

    // 2. Tabby / coat markings.
    let stripe_mask = match coat.pattern {
        CoatPattern::Solid => 0.0,
        CoatPattern::MackerelTabby | CoatPattern::ClassicTabby => {
            // Dorsal dark ridge along spine from neck to tail base.
            let dorsal = (1.0 - smoothstep(0.012, 0.042, p[0].abs()))
                * smoothstep(0.35, 0.78, n[2])
                * smoothstep(lm.head[1] + 0.01, lm.head[1] + 0.06, p[1]);

            // Torso vertical mackerel stripes wrapping over ribs & haunches.
            let body_zone = smoothstep(lm.chest[1] - 0.04, lm.chest[1] + 0.02, p[1])
                * (1.0 - smoothstep(lm.pelvis[1] + 0.04, lm.pelvis[1] + 0.09, p[1]))
                * smoothstep(-0.35, 0.15, n[2]);
            let rib_phase = (p[1] + warp + 0.18 * (p[2] - 0.20).abs()) * 92.0;
            let rib_wave = (0.5 + 0.5 * rib_phase.sin()).powf(2.4);
            let torso_stripes = body_zone * smoothstep(0.38, 0.72, rib_wave);

            // Tail rings along tail length.
            let mut tail_rings = 0.0f32;
            if lm.tail.len() >= 2 && p[1] > lm.pelvis[1] + 0.02 {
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
                if best_d < 0.042 {
                    let ring = (0.5 + 0.5 * ((best_arc + warp * 0.4) * 145.0).sin()).powf(2.0);
                    let tip_dark = smoothstep(accum * 0.76, accum * 0.94, best_arc);
                    tail_rings = smoothstep(0.35, 0.70, ring).max(tip_dark * 0.85);
                }
            }

            // Leg bracelets (horizontal rings on upper limbs).
            let mut leg_bars = 0.0f32;
            if p[2] > 0.032 && p[2] < lm.chest[2] + 0.01 {
                for &(a, b) in &lm.limbs {
                    let (d, _) = seg_param(p, a, b);
                    if d < 0.042 {
                        let bar = (0.5 + 0.5 * ((p[2] + warp * 0.5) * 135.0).sin()).powf(2.2);
                        leg_bars = leg_bars.max(smoothstep(0.45, 0.78, bar) * 0.75);
                    }
                }
            }

            // Forehead tabby "M" & mascara cheek stripes on head.
            let mut face_marks = 0.0f32;
            let rel_h = sub(p, lm.head);
            if dot(rel_h, rel_h).sqrt() < 0.072 {
                // Forehead M: 3 arched stripes between eyes and crown.
                if p[1] < lm.head[1] + 0.005 && p[2] > lm.head[2] + 0.002 && p[2] < lm.head[2] + 0.048 {
                    let ax = p[0].abs();
                    let s_mid = 1.0 - smoothstep(0.003, 0.009, ax);
                    let s_side = 1.0 - smoothstep(0.003, 0.009, (ax - 0.014 - 0.20 * (p[2] - lm.head[2])).abs());
                    let s_outer = 1.0 - smoothstep(0.003, 0.008, (ax - 0.028).abs());
                    let m_mask = smoothstep(lm.head[2] + 0.004, lm.head[2] + 0.014, p[2])
                        * (1.0 - smoothstep(lm.head[2] + 0.036, lm.head[2] + 0.046, p[2]));
                    face_marks = face_marks.max((s_mid.max(s_side).max(s_outer)) * m_mask * 0.85);
                }
                // Cheek mascara lines sweeping back from outer eye corners.
                if p[0].abs() > 0.020 && p[1] > lm.nose[1] && p[1] < lm.head[1] + 0.025 {
                    let dz1 = (p[2] - (lm.head[2] - 0.006 - 0.18 * (p[1] - lm.head[1]))).abs();
                    let dz2 = (p[2] - (lm.head[2] - 0.020 - 0.14 * (p[1] - lm.head[1]))).abs();
                    let line = (1.0 - smoothstep(0.0025, 0.0065, dz1))
                        .max(1.0 - smoothstep(0.0025, 0.0065, dz2));
                    face_marks = face_marks.max(line * 0.72);
                }
            }

            dorsal.max(torso_stripes).max(tail_rings).max(leg_bars).max(face_marks)
        }
        CoatPattern::Spotted => {
            let s = fbm3([p[0] * 38.0, p[1] * 38.0, p[2] * 38.0]);
            smoothstep(0.55, 0.70, s) * smoothstep(-0.2, 0.3, n[2])
        }
    };
    col = mix3(col, coat.stripe_colour, stripe_mask * 0.88);

    // 3. Soft cream/ivory underside: belly, chest bib, chin, muzzle pads, and paw "socks".
    let belly = smoothstep(-0.12, -0.68, n[2])
        * (1.0 - smoothstep(0.035, 0.075, p[0].abs()))
        * smoothstep(lm.chest[1] - 0.06, lm.chest[1] + 0.01, p[1])
        * (1.0 - smoothstep(lm.pelvis[1] + 0.02, lm.pelvis[1] + 0.07, p[1]));
    let chest_bib = (1.0 - smoothstep(0.018, 0.052, p[0].abs()))
        * smoothstep(-0.35, -0.78, n[1])
        * smoothstep(0.11, 0.17, p[2])
        * (1.0 - smoothstep(0.22, 0.27, p[2]))
        * (1.0 - smoothstep(lm.chest[1] + 0.01, lm.chest[1] + 0.06, p[1]));
    let d_muzzle = sub(p, [lm.nose[0], lm.nose[1] + 0.006, lm.nose[2] - 0.010]);
    let muzzle_cream = (1.0 - smoothstep(0.018, 0.034, dot(d_muzzle, d_muzzle).sqrt()))
        * smoothstep(lm.nose[2] + 0.008, lm.nose[2] - 0.008, p[2]);
    let paw_socks = 1.0 - smoothstep(0.018, 0.036, p[2] + warp * 0.35);

    let cream_mask = belly.max(chest_bib * 0.90).max(muzzle_cream * 0.92).max(paw_socks * 0.88);
    col = mix3(col, coat.belly_colour, cream_mask);

    // Subtle dark eyeliner around eye sockets so eyes read cleanly from afar and close up.
    for &eye_at in &lm.eyes {
        let de = dot(sub(p, eye_at), sub(p, eye_at)).sqrt();
        let rim = 1.0 - smoothstep(0.011, 0.0165, de);
        col = mix3(col, [0.06, 0.05, 0.05], rim * 0.82);
    }

    // 4. Ears: darker velvety back & tips, warm pink inner concha.
    let mut fur_mask = 1.0f32;
    let mut rough = 0.84f32;
    for &(eb, et) in &lm.ears {
        let (de, t) = seg_param(p, eb, et);
        if de < 0.032 {
            // Outer ear back & tip slightly darker.
            let tip_t = smoothstep(0.55, 0.95, t);
            col = mix3(col, coat.stripe_colour, tip_t * 0.55);
            // Concave inner ear facing forward (-Y).
            let inner = smoothstep(-0.25, -0.78, n[1]) * (1.0 - smoothstep(0.008, 0.022, de)) * (1.0 - smoothstep(0.72, 0.92, t));
            col = mix3(col, coat.inner_ear_colour, inner * 0.85);
            fur_mask *= 1.0 - 0.65 * inner;
            rough = rough * (1.0 - inner) + 0.68 * inner;
        }
    }

    // 5. Nose leather: triangular terracotta-pink tip at muzzle front, smoother surface.
    let d_nose = sub(p, [lm.nose[0], lm.nose[1] - 0.008, lm.nose[2] + 0.002]);
    let nose_r = ((d_nose[0] / 0.0095).powi(2) + (d_nose[1] / 0.009).powi(2) + (d_nose[2] / 0.0075).powi(2)).sqrt();
    let nose_mask = (1.0 - smoothstep(0.65, 1.05, nose_r)) * smoothstep(-0.2, -0.65, n[1]);
    col = mix3(col, coat.nose_colour, nose_mask);
    fur_mask *= 1.0 - 0.92 * nose_mask;
    rough = rough * (1.0 - nose_mask) + 0.42 * nose_mask;

    // 6. Subtle natural fur grain variation.
    col = [
        (col[0] * (1.0 + grain)).clamp(0.01, 0.98),
        (col[1] * (1.0 + grain)).clamp(0.01, 0.98),
        (col[2] * (1.0 + grain)).clamp(0.01, 0.98),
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

            // Sclera outside iris.
            let mut rgb = [0.82f32, 0.80, 0.74];
            if r < 0.78 {
                // Radial iris fiber variation + golden inner halo + deep outer limbal ring.
                let fibers = 0.5 + 0.5 * (ang * 28.0 + (r * 14.0).sin() * 1.4).sin();
                let fibers2 = 0.5 + 0.5 * (ang * 53.0 - r * 9.0).cos();
                let fiber_mod = 0.84 + 0.28 * (0.65 * fibers + 0.35 * fibers2);
                let gold_inner = 1.0 - smoothstep(0.18, 0.48, r);
                let limbal = smoothstep(0.60, 0.76, r);

                let inner_gold = [
                    (iris_base[0] * 1.35 + 0.16).min(0.95),
                    (iris_base[1] * 1.18 + 0.08).min(0.95),
                    (iris_base[2] * 0.55).min(0.95),
                ];
                let mut iris = mix3(iris_base, inner_gold, gold_inner * 0.70);
                iris = [iris[0] * fiber_mod, iris[1] * fiber_mod, iris[2] * fiber_mod];
                iris = mix3(iris, [0.05, 0.07, 0.04], limbal * 0.88);
                // Soft blend at iris outer border.
                let edge_t = 1.0 - smoothstep(0.72, 0.78, r);
                rgb = mix3(rgb, iris, edge_t);

                // Vertical cat slit pupil.
                let px_s = dx / (0.48 * slit);
                let py_s = dy / 0.48;
                let pr = (px_s * px_s + py_s * py_s).sqrt();
                let pupil = 1.0 - smoothstep(0.90, 1.02, pr);
                rgb = mix3(rgb, [0.008, 0.008, 0.010], pupil);
            }
            // Subtle upper-eyelid ambient shadow gradient on top of eyeball for depth.
            let lid_shadow = smoothstep(-0.35, -0.78, dy);
            rgb = mix3(rgb, [rgb[0] * 0.45, rgb[1] * 0.45, rgb[2] * 0.48], lid_shadow * 0.55);

            let idx = ((py * size + px) * 4) as usize;
            pixels[idx] = encode(rgb[0]);
            pixels[idx + 1] = encode(rgb[1]);
            pixels[idx + 2] = encode(rgb[2]);
            pixels[idx + 3] = 255;
        }
    }

    let paint = add_picture(mesh, "eye_colour", size, pixels);
    // Also paint a clean gradient texture for the concentric eyelid rings:
    // v = 0 (inner lash rim) = rich dark feline eyeliner -> v = 1 (outer fold) = warm tabby coat base!
    let lid_size = 128u32;
    let coat_base = body
        .coat
        .as_ref()
        .map_or([0.46, 0.34, 0.24], |c| c.base_colour);
    let mut lid_px = vec![0u8; (lid_size * lid_size * 4) as usize];
    for py in 0..lid_size {
        let v = (py as f32 + 0.5) / lid_size as f32;
        let t = smoothstep(0.18, 0.88, v);
        let col = mix3([0.045, 0.038, 0.036], coat_base, t);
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
            mat.rough = 0.06;
            mat.metal = 0.0;
            mat.colour_picture = Some(paint);
        } else if mat.name == "eyelid" {
            mat.colour = [1.0, 1.0, 1.0, 1.0];
            mat.rough = 0.78;
            mat.metal = 0.0;
            mat.colour_picture = Some(lid_paint);
        }
    }
    Ok(())
}
