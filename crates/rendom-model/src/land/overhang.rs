//! True 3D overhanging landscape solids baked from signed distance functions via
//! `rendom-form` dual contouring (`Ju 2002` / `Nielson 2004`).
//!
//! Honors AGENTS.md: solid forms with true overhangs (natural stone arches, mushroom/hoodoo
//! rocks, floating islands, ring-world monoliths) are thought up as distance functions, baked
//! ONCE into closed bevelled static triangle meshes, and drawn as ordinary models with zero
//! runtime SDF cost!

use crate::land::height::{DualHeightField, hash2, perlin2, smoothstep};
use crate::land::spec::OverhangKind;
use rendom_core::Error;
use rendom_core::math::Vec3;
use rendom_form::{Options, Said, bake_painted, in_parallel};
use rendom_mesh::{Beyond, Corner, Material, Paint, Picture};

/// Result of baking one or more 3D overhang formations into static mesh data.
pub struct OverhangBake {
    pub corners: Vec<Corner>,
    pub triangles: Vec<[u32; 3]>,
    pub formations: usize,
    pub max_sdf_error: f32,
}

#[inline]
fn smin(a: f32, b: f32, k: f32) -> f32 {
    if k <= 1e-5 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

#[inline]
fn smax(a: f32, b: f32, k: f32) -> f32 {
    -smin(-a, -b, k)
}

#[inline]
fn sd_box(p: Vec3, b: Vec3) -> f32 {
    let qx = p[0].abs() - b[0];
    let qy = p[1].abs() - b[1];
    let qz = p[2].abs() - b[2];
    let ox = qx.max(0.0);
    let oy = qy.max(0.0);
    let oz = qz.max(0.0);
    (ox * ox + oy * oy + oz * oz).sqrt() + qx.max(qy.max(qz)).min(0.0)
}

#[inline]
fn sd_capsule(p: Vec3, a: Vec3, b: Vec3, r: f32) -> f32 {
    let pax = p[0] - a[0];
    let pay = p[1] - a[1];
    let paz = p[2] - a[2];
    let bax = b[0] - a[0];
    let bay = b[1] - a[1];
    let baz = b[2] - a[2];
    let len2 = (bax * bax + bay * bay + baz * baz).max(1e-8);
    let h = ((pax * bax + pay * bay + paz * baz) / len2).clamp(0.0, 1.0);
    let dx = pax - bax * h;
    let dy = pay - bay * h;
    let dz = paz - baz * h;
    (dx * dx + dy * dy + dz * dz).sqrt() - r
}

#[inline]
fn rock_noise3(p: Vec3, freq: f32, seed: u32) -> f32 {
    let n1 = perlin2(p[0] * freq + p[2] * freq * 0.43, p[1] * freq - p[2] * freq * 0.31, seed);
    let n2 = perlin2(
        p[0] * freq * 2.1 - p[1] * freq * 0.7,
        p[2] * freq * 1.9 + p[0] * freq * 0.5,
        seed.wrapping_add(97),
    );
    0.65 * n1 + 0.35 * n2
}

#[inline]
fn rot_y(p: Vec3, ang: f32) -> Vec3 {
    let c = ang.cos();
    let s = ang.sin();
    [p[0] * c + p[2] * s, p[1], -p[0] * s + p[2] * c]
}

#[inline]
fn rot_x(p: Vec3, ang: f32) -> Vec3 {
    let c = ang.cos();
    let s = ang.sin();
    [p[0], p[1] * c - p[2] * s, p[1] * s + p[2] * c]
}

/// Evaluates an overhanging rock formation SDF at local `p` (centred at origin),
/// returning a conservative signed distance (`<= true distance`) so dual contouring is exact.
/// Zero periodic lathe rings: every formation is built from asymmetric fractured rock blocks,
/// uneven leaning bedding slabs, fallen rubble below, or torn-out flat-topped earth chunks.
fn eval_overhang_sdf(p: Vec3, kind: OverhangKind, scale: f32, seed: u32) -> f32 {
    let s = scale.max(3.0);
    // Non-periodic multi-scale 3D fracture noise (no periodic sin(z) rings!).
    let n_coarse = rock_noise3(p, 1.35 / s, seed + 17);
    let n_fine = rock_noise3(p, 3.4 / s, seed + 41);
    let angular_crack = (1.0 - perlin2(p[0] * (2.2 / s) + p[2] * (0.4 / s), p[1] * (2.2 / s), seed + 83).abs()).powi(2);
    let rock = (n_coarse * 0.048 + n_fine * 0.018 - angular_crack * 0.024) * s;

    match kind {
        OverhangKind::Arch => {
            // Monumental natural fractured sandstone bridge: asymmetric buttresses, leaning
            // broken caprock slabs of UNEVEN thickness, jagged undercut soffit, and fallen rubble!
            let span_half = s * 0.56;
            let arch_h = s * 0.46;
            let depth = s * 0.22;

            // Asymmetric skewed arch rib (higher shoulder on right, broader broken abutment on left).
            let mut d = f32::MAX;
            let pts: [[f32; 3]; 7] = [
                [-span_half * 1.05, 0.0, -s * 0.22],
                [-span_half * 0.88, s * 0.02, arch_h * 0.48],
                [-span_half * 0.42, -s * 0.01, arch_h * 0.94],
                [span_half * 0.08, 0.0, arch_h * 1.04],
                [span_half * 0.54, s * 0.02, arch_h * 0.84],
                [span_half * 0.86, -s * 0.01, arch_h * 0.36],
                [span_half * 1.02, 0.0, -s * 0.22],
            ];
            let radii: [f32; 6] = [s * 0.21, s * 0.16, s * 0.105, s * 0.095, s * 0.145, s * 0.19];
            for k in 0..6 {
                let cap = sd_capsule(p, pts[k], pts[k + 1], radii[k]);
                d = smin(d, cap, s * 0.06);
            }

            // Three leaning broken caprock blocks of uneven thickness crowning the span & shoulders.
            let slab_l = sd_box(
                rot_y([p[0] + span_half * 0.58, p[1], p[2] - arch_h * 0.78], 0.11),
                [span_half * 0.40, depth * 0.88, s * 0.095],
            ) - s * 0.024;
            let slab_mid = sd_box(
                rot_y([p[0] - span_half * 0.05, p[1], p[2] - arch_h * 1.08], -0.06),
                [span_half * 0.42, depth * 0.74, s * 0.055],
            ) - s * 0.020;
            let slab_r = sd_box(
                rot_y([p[0] - span_half * 0.64, p[1] - s * 0.02, p[2] - arch_h * 0.64], -0.14),
                [span_half * 0.34, depth * 0.82, s * 0.12],
            ) - s * 0.025;
            d = smin(d, slab_l, s * 0.04);
            d = smin(d, slab_mid, s * 0.035);
            d = smin(d, slab_r, s * 0.04);

            // Clean jagged opening underneath so sky/horizon shines cleanly through the span.
            let ox = (p[0] - s * 0.03) / (span_half * 0.56);
            let oz = (p[2] - arch_h * 0.22) / (arch_h * 0.58);
            let d_hole = ((ox * ox + oz * oz).sqrt() - 1.0) * (span_half * 0.44);
            d = smax(d, -d_hole, s * 0.045);

            // Fallen angular rubble boulders resting at the base of the abutments!
            for (bx, by, bz, br, tilt) in [
                (-span_half * 0.52, s * 0.12, s * 0.02, s * 0.09, 0.35f32),
                (span_half * 0.46, -s * 0.10, s * 0.01, s * 0.075, -0.42),
                (-span_half * 0.28, -s * 0.16, -s * 0.01, s * 0.055, 0.25),
            ] {
                let b = sd_box(
                    rot_y(rot_x([p[0] - bx, p[1] - by, p[2] - bz], tilt * 0.7), tilt),
                    [br * 1.25, br * 0.85, br * 0.65],
                ) - s * 0.016;
                d = d.min(b);
            }

            (d + rock) * 0.70
        }
        OverhangKind::Hoodoo => {
            // Broken tilted caprock slab of uneven thickness perched on a ragged asymmetric rock stem,
            // plus fallen broken stone chunks at the foot (zero lathe symmetry!).
            let stalk_h = s * 0.72;
            let lean_x = (hash2(seed as i32, 3, 19) - 0.5) * s * 0.14;
            let lean_y = (hash2(seed as i32, 7, 31) - 0.5) * s * 0.14;
            let cap_tilt_y = (hash2(seed as i32, 11, 47) - 0.5) * 0.24;
            let cap_tilt_x = (hash2(seed as i32, 13, 61) - 0.5) * 0.18;

            // Asymmetric tapered fractured stem (two offset capsules + angular base talus wedge).
            let stem_a = sd_capsule(
                p,
                [0.0, 0.0, -s * 0.12],
                [lean_x * 0.55, lean_y * 0.55, stalk_h * 0.52],
                s * 0.135,
            );
            let stem_b = sd_capsule(
                p,
                [lean_x * 0.55, lean_y * 0.55, stalk_h * 0.48],
                [lean_x, lean_y, stalk_h * 0.90],
                s * 0.088,
            );
            let mut d = smin(stem_a, stem_b, s * 0.05);
            // Jagged talus apron block at the foot.
            let foot = sd_box(
                rot_y([p[0] + s * 0.03, p[1] - s * 0.02, p[2] - s * 0.05], 0.18),
                [s * 0.24, s * 0.19, s * 0.11],
            ) - s * 0.03;
            d = smin(d, foot, s * 0.05);

            // Bold tilted angular caprock slab (hex/box-like broken ledge, NOT a round disc!).
            let p_cap = rot_x(
                rot_y([p[0] - lean_x, p[1] - lean_y, p[2] - stalk_h * 0.94], cap_tilt_y),
                cap_tilt_x,
            );
            let cap_main = sd_box(p_cap, [s * 0.42, s * 0.30, s * 0.105]) - s * 0.032;
            // Broken overhang spur jutting asymmetrically from one side of the caprock.
            let cap_spur = sd_box(
                rot_y([p_cap[0] - s * 0.14, p_cap[1] + s * 0.08, p_cap[2] - s * 0.04], -0.10),
                [s * 0.26, s * 0.21, s * 0.068],
            ) - s * 0.025;
            d = smin(d, cap_main, s * 0.04);
            d = smin(d, cap_spur, s * 0.03);

            // Fallen broken rubble slab lying at the base!
            let rubble = sd_box(
                rot_y([p[0] - s * 0.28, p[1] + s * 0.14, p[2] - s * 0.03], 0.32),
                [s * 0.13, s * 0.09, s * 0.05],
            ) - s * 0.015;
            d = d.min(rubble);

            (d + rock * 0.90) * 0.70
        }
        OverhangKind::FloatingIslands => {
            // Monumental torn-out piece of earth hovering in the sky (matching painting #9):
            // broad irregular flat-topped cliff plateau (`z = 0`) flaring slightly at the upper rim,
            // descending as a sheer, angular, deeply fractured granite monolith tapering to a ragged
            // hanging rock point at `z = -depth` (zero boxy ears, zero horizontal rings!).
            let rx = s * (0.38 + 0.05 * (hash2(seed as i32, 5, 13) - 0.5));
            let ry = s * (0.34 + 0.05 * (hash2(seed as i32, 9, 29) - 0.5));
            let depth = s * 1.52;
            let t_down = ((-p[2]) / depth).clamp(0.0, 1.3);

            // Upper overhang rim flares outward slightly near the flat plateau crown, then drops
            // as a rugged sheer cliff wall before tapering asymmetrically to a jagged rock point!
            let rim_flare = 0.16 * (1.0 - smoothstep(0.0, 0.16, t_down));
            let profile = if t_down < 0.62 {
                (1.0 + rim_flare) - 0.28 * (t_down / 0.62).powf(1.15)
            } else {
                let u = ((t_down - 0.62) / 0.38).clamp(0.0, 1.0);
                0.72 * (1.0 - u.powf(1.25))
            };

            let ang = p[1].atan2(p[0]);
            let facet = 1.0
                + 0.15 * (ang * 3.0 + 0.8 + (seed as f32) * 0.2).cos()
                + 0.10 * (ang * 5.0 - 0.5 + (seed as f32) * 0.4).sin()
                + 0.07 * (ang * 7.0 + 1.3).cos()
                + 0.04 * (ang * 11.0 - 0.9).sin();

            // Subtle organic crooked lean along the tall hanging root.
            let ox = p[0] - s * (0.04 * t_down - 0.03 * (t_down * 3.5).sin());
            let oy = p[1] + s * 0.025 * t_down;
            let r_ell = ((ox / rx).powi(2) + (oy / ry).powi(2)).sqrt();
            let mut d = (r_ell - profile * facet) * rx.min(ry);

            // Angular stepped granite cliff blocks & asymmetrical hanging rock facets along the sides
            // (eliminates any smooth single crease; reads as a torn fractured granite monolith!).
            for (k, &(ax, ay, z_top_f, z_bot_f, sx_f, sy_f, tilt)) in [
                (-0.24f32, 0.14, 0.08, 0.54, 0.18, 0.14, 0.12f32),
                (0.25, -0.06, 0.14, 0.62, 0.17, 0.15, -0.15),
                (-0.14, -0.18, 0.22, 0.78, 0.15, 0.13, 0.08),
                (0.14, 0.16, 0.10, 0.72, 0.16, 0.14, -0.10),
                (-0.04, 0.06, 0.45, 0.94, 0.13, 0.11, 0.18),
            ]
            .iter()
            .enumerate()
            {
                let jx = (hash2(seed as i32, k as i32, 71) - 0.5) * s * 0.05;
                let jy = (hash2(seed as i32, k as i32, 97) - 0.5) * s * 0.05;
                let z_mid = -0.5 * (z_top_f + z_bot_f) * depth;
                let z_hh = 0.5 * (z_bot_f - z_top_f) * depth;
                let pb = rot_y([p[0] - (ax * s + jx), p[1] - (ay * s + jy), p[2] - z_mid], tilt);
                let blk = sd_box(pb, [sx_f * s, sy_f * s, z_hh]) - s * 0.028;
                d = smin(d, blk, s * 0.04);
            }

            // Crisp flat walkable plateau crown at `z ≈ 0` with gentle soil undulation.
            let top_roll = perlin2(p[0] * (1.8 / s), p[1] * (1.8 / s), seed + 151) * s * 0.022;
            d = smax(d, p[2] - (s * 0.02 + top_roll), s * 0.020);
            d = smax(d, -depth - p[2], s * 0.03);

            // Bold stepped granite fracture relief + horizontal rock strata breaks along cliff faces.
            let side_mask = smoothstep(s * 0.005, -s * 0.06, p[2]);
            let crag_a = perlin2(p[0] * (4.2 / s) + p[2] * (0.45 / s), p[1] * (4.2 / s), seed + 211)
                * s
                * 0.058;
            let crag_b = (1.0 - perlin2(p[0] * (6.2 / s), p[1] * (6.2 / s) + p[2] * (1.1 / s), seed + 307).abs())
                * s
                * 0.036;
            (d + (rock * 1.05 + crag_a - crag_b) * side_mask) * 0.62
        }
        OverhangKind::RingWorld => {
            // Swept-mouth hollow striated stone shell curving overhead around the viewer (exact #11):
            // Camera at `y_cam = -0.68 * s` stands INSIDE the flared sweeping mouth.
            // Sleek crescent crown (`v = 0.075..0.332`), wide low opening (`u = 0.28..0.83`),
            // flanks sweeping cleanly out of left, right, and bottom corners, lengthwise curved
            // striations along the interior wall, and a completely open valley floor beyond the man!
            let d_cam = (p[1] + s * 0.68).max(s * 0.14);
            let half_w = 0.7915 * d_cam;
            let half_h = 0.4452 * d_cam;
            let su = p[0] / half_w;
            let sv = -p[2] / half_h;

            // Smooth conical mouth flare toward camera so interior striated walls curve right out
            // of all four corners around the viewer while locking the far rim to the exact ellipse!
            let t_near = ((s * 0.30 - p[1]) / (s * 0.80)).clamp(0.0, 1.0);
            let flare = 1.0 + 0.22 * t_near.powf(1.35);

            // Inner opening ellipse locked tightly to painting #11's traced inner contour:
            let su_c = 0.112f32;
            let sv_c = 0.340f32;
            let r_su = 0.512 * flare;
            let r_sv = 0.625 * flare;
            let eu = (su - su_c) / r_su;
            let ev = (sv - sv_c) / r_sv;
            let e_rad = (eu * eu + ev * ev).sqrt();
            let scale_m = 0.5 * (r_su * half_w + r_sv * half_h);
            let d_inside_open = (1.0 - e_rad) * scale_m;

            // Exact outer upper silhouette curve locked to painting #11's outer crown & flanks:
            let su_rel = su - 0.05;
            let sv_outer = if su_rel < 0.0 {
                let t = (-su_rel / 1.05).clamp(0.0, 1.5);
                -0.850 + 0.98 * t.powf(1.24)
            } else {
                let t = (su_rel / 0.95).clamp(0.0, 1.5);
                -0.850 + 1.15 * t.powf(1.66)
            };
            let d_outer_sky = (sv_outer - sv) * half_h;

            // Only the narrow bottom-center lip behind the man stops early so the deep river valley
            // opens completely while both lower-left & lower-right swept walls stay 100% solid!
            let ang = ev.atan2(eu);
            let center_bot = smoothstep(0.74, 0.96, ev) * (1.0 - smoothstep(0.28, 0.58, (su - 0.08).abs()));
            let y_back = s * (0.30 - 0.52 * center_bot);
            let y_front = -s * 0.50;
            let d_y = (p[1] - y_back).max(y_front - p[1]);

            let d_shell_2d = smax(d_outer_sky, d_inside_open, s * 0.012);
            let mut d = smax(d_shell_2d, d_y, s * 0.018);

            // Clean bottom bound just below camera frame bottom (`sv <= 1.12`).
            let d_bot_cut = (sv - 1.12) * half_h;
            d = smax(d, d_bot_cut, s * 0.012);

            // Sleek lengthwise sculptural striations sweeping cleanly around the curved shell!
            let inner_striation = (e_rad * 16.0 * std::f32::consts::TAU
                + perlin2(ang * 2.0, p[1] / (s * 0.45), seed + 313) * 0.9)
                .sin()
                * s
                * 0.0024;
            let outer_flow = (ang * 26.0 + (p[1] / (s * 0.30)) * 1.0).sin() * s * 0.0018;
            let fine_rock = rock_noise3(p, 2.2 / s, seed + 17) * s * 0.0022;
            (d + inner_striation + outer_flow + fine_rock) * 0.80
        }
    }
}

/// Shared architectural rock fracture step (vertical joints, uneven block widths, flat
/// planar facets, sharp bevelled breaks, stepped horizontal ledges, and chipped outline notches)
/// used across both overhanging monoliths and swept stone shells so rock never reads as smooth
/// curves or rounded potatoes.
fn fracture_block_step(ang: f32, z_norm: f32, seed: u32) -> (f32, f32) {
    // 11 uneven angular block boundaries around [0, TAU) — never periodic uniform wedges!
    const JOINTS: [f32; 12] = [
        0.00, 0.42, 0.98, 1.38, 2.04, 2.55, 3.12, 3.68, 4.34, 4.82, 5.56, std::f32::consts::TAU,
    ];
    let a = ang.rem_euclid(std::f32::consts::TAU);
    let mut blk = 0usize;
    let mut a0 = 0.0f32;
    let mut a1 = 0.42f32;
    for k in 0..11 {
        if a >= JOINTS[k] && a <= JOINTS[k + 1] {
            blk = k;
            a0 = JOINTS[k];
            a1 = JOINTS[k + 1];
            break;
        }
    }
    let width = (a1 - a0).max(0.1);
    let u = ((a - a0) / width).clamp(0.0, 1.0);
    // Flat planar facet across the block (`1 / cos(offset)` slightly flattened -> straight facet!).
    let mid_off = (u - 0.5) * width * 0.72;
    let flat_facet = (1.0 / mid_off.cos().max(0.75) - 1.0) * 0.42;
    // Sharp bevelled vertical fracture joint between uneven rock columns!
    let d_joint = u.min(1.0 - u) * width;
    let v_joint = 1.0 - smoothstep(0.0, 0.055, d_joint);

    // Uneven stepped horizontal cliff ledges (per-block vertical stagger so ledges break cleanly!).
    let z_stagger = z_norm * 5.2 + hash2(blk as i32, 13, seed + 17) * 0.9;
    let zi = z_stagger.floor() as i32;
    let zf = z_stagger - z_stagger.floor();
    let blk_step = (hash2(blk as i32, zi, seed + 41) - 0.48) * 0.14;
    let h_ledge = 1.0 - smoothstep(0.0, 0.14, zf.min(1.0 - zf));
    let chip = (hash2(blk as i32, (z_norm * 14.0) as i32, seed + 89) - 0.5) * 0.055;

    let radial_delta = blk_step - 0.11 * v_joint - 0.045 * h_ledge + flat_facet + chip;
    let groove_mask = (v_joint * 0.7 + h_ledge * 0.3).clamp(0.0, 1.0);
    (radial_delta, groove_mask)
}

/// Evaluates 8 broad concentric stepped rock ledges of uneven width along `t in [0, 1]`
/// with clean bevelled risers (never thin high-frequency sine waves!).
fn concentric_ledge_step(t: f32) -> (f32, f32) {
    const BANDS: [(f32, f32, f32); 8] = [
        (0.00, 0.09,  0.022),
        (0.09, 0.23, -0.016),
        (0.23, 0.32,  0.018),
        (0.32, 0.48, -0.024),
        (0.48, 0.59,  0.014),
        (0.59, 0.74, -0.020),
        (0.74, 0.85,  0.016),
        (0.85, 1.00, -0.010),
    ];
    let tc = t.clamp(0.0, 1.0);
    for &(b0, b1, depth) in &BANDS {
        if tc >= b0 && tc <= b1 {
            let bw = (b1 - b0).max(0.01);
            let u = (tc - b0) / bw;
            // Quiet broad flat shelf across the middle 75%, crisp bevelled riser at each seam!
            let bevel_in = smoothstep(0.0, 0.14, u);
            let bevel_out = 1.0 - smoothstep(0.86, 1.0, u);
            let riser = 1.0 - (bevel_in * bevel_out);
            return (depth * bevel_in * bevel_out - 0.012 * riser, riser);
        }
    }
    (0.0, 0.0)
}

/// Emits a watertight, valence-6, bevelled parametric swept-mouth striated stone shell
/// for `OverhangKind::RingWorld` with 8 broad uneven concentric rock ledges along the inner
/// mouth, sweeping broken left-shoulder slabs, and irregular falling mountain shoulders on back/sides.
#[allow(clippy::too_many_arguments)]
fn emit_ring_world_shell(
    wx: f32,
    wy: f32,
    wz: f32,
    s: f32,
    yaw: f32,
    seed: u32,
    corners: &mut Vec<Corner>,
    triangles: &mut Vec<[u32; 3]>,
) {
    let n_theta = 192usize;
    let n_in = 36usize;  // High depth resolution so all 8 broad concentric bevelled ledges read razor-sharp!
    let n_rim = 8usize;
    let n_out = 20usize;
    let n_near = 6usize;
    let n_prof = n_in + n_rim + n_out + n_near; // 70 closed-loop profile stations

    // Camera-relative perspective basis (`vfov = 48 deg`, `16:9` aspect, camera at local `y = -0.68 * s`).
    let half_w_k = 0.7915177f32;
    let half_h_k = 0.4452287f32;
    let su_c = 0.102f32;
    let sv_c = 0.312f32;
    let r_su = 0.542f32;
    let r_sv = 0.642f32;

    // Exact outer radial multiplier `rho_out(theta)` interpolated smoothly from the traced
    // crescent crown & diagonal flanks, sweeping cleanly past the left, right, and bottom
    // frame edges (`3.2`) everywhere below the mid-flanks (zero inward doughnut pinch!).
    let eval_rho_out = |theta: f32| -> f32 {
        let deg = theta.to_degrees().rem_euclid(360.0);
        // Piecewise control points `(deg, rho_out)` around 0..360 deg:
        // 0..180 = lower half sweeping off frame edges; 180..360 = exact crescent arch crown.
        const CTRL: [(f32, f32); 22] = [
            (0.0, 3.10),
            (168.0, 3.10),
            (178.0, 2.85),
            (184.0, 2.45),
            (190.0, 2.08),
            (198.0, 1.84),
            (208.0, 1.68),
            (220.0, 1.63),
            (230.0, 1.66),
            (240.0, 1.72),
            (250.0, 1.77),
            (260.0, 1.80),
            (270.0, 1.81),
            (280.0, 1.78),
            (290.0, 1.70),
            (300.0, 1.60),
            (310.0, 1.53),
            (320.0, 1.48),
            (330.0, 1.44),
            (340.0, 1.44),
            (350.0, 1.50),
            (360.0, 3.10),
        ];
        let mut base = 3.10f32;
        for k in 0..CTRL.len() - 1 {
            let (d0, r0) = CTRL[k];
            let (d1, r1) = CTRL[k + 1];
            if deg >= d0 && deg <= d1 {
                let t = ((deg - d0) / (d1 - d0).max(1e-4)).clamp(0.0, 1.0);
                // Smoothstep Hermite interpolation so shoulders have zero kinks.
                let s_t = t * t * (3.0 - 2.0 * t);
                base = r0 + (r1 - r0) * s_t;
                break;
            }
        }
        let ct = theta.cos();
        let st = theta.sin();
        // Torn outer-left flank ledges & organic rock-stratum silhouette break on upper arch:
        let upper = (-st).clamp(0.0, 1.0);
        let left_torn = smoothstep(186.0, 202.0, deg) * (1.0 - smoothstep(238.0, 256.0, deg));
        // Diagonal broken rock-strata shelves jutting & gouging along the torn left slope!
        let left_shelves = (perlin2(ct * 7.5 + 2.1, st * 7.5 - 1.4, seed + 821) * 0.045
            + (perlin2(ct * 15.0 - 3.3, st * 15.0 + 2.7, seed + 911).abs() - 0.35) * 0.032)
            * left_torn;
        let rock = (perlin2(ct * 3.8 + 1.7, st * 3.8 - 2.3, seed + 503) * 0.018
            + perlin2(ct * 9.5 - 4.1, st * 9.5 + 3.1, seed + 617) * 0.008)
            * upper;
        (base + rock + left_shelves).max(1.20)
    };

    // Build grid of local 3D positions `pts[i][j]` (`i in 0..=n_theta` so the seam at `theta = 2*PI`
    // has continuous UV `u = 6.0` with ZERO 3-o'clock wrap stripe, while sharing smooth seam normals!).
    let n_th_v = n_theta + 1;
    let mut pts = vec![[0.0f32; 3]; n_th_v * n_prof];
    let mut uvs = vec![[0.0f32; 2]; n_th_v * n_prof];
    let mut cols = vec![[0.0f32; 4]; n_th_v * n_prof];

    let yrad = yaw.to_radians();
    let cy = yrad.cos();
    let sy = yrad.sin();

    for i in 0..n_th_v {
        let u_th = i as f32 / n_theta as f32;
        let theta = if i == n_theta { 0.0 } else { u_th * std::f32::consts::TAU };
        let ct = theta.cos();
        let st = theta.sin();
        let rho_out = eval_rho_out(theta);

        // Bottom-center lip behind the viewer's feet ends early (`d_far = 0.42 * s`) on the inner
        // edge so the deep river valley opens cleanly beyond the traveller, while the outer cliff
        // face beneath the traveller drops solidly down to valley bedrock (ZERO square gate hole!).
        let bot_center = smoothstep(0.68, 0.94, st) * (1.0 - smoothstep(0.24, 0.56, ct.abs()));
        let d_near = s * (0.34 - 0.14 * bot_center);
        let d_far = s * (0.96 - 0.50 * bot_center);

        // Smooth mouth flare toward camera: keeps inner normals mostly radial (dark backlit
        // charcoal tunnel with bold curved striations) while opening cleanly in 3D space!
        let lower_blend = smoothstep(-0.18, 0.28, st);
        let upper_flare = (rho_out - 0.14).min(1.26);
        let max_flare = upper_flare * (1.0 - lower_blend) + 1.38 * lower_blend;

        // Every lower outer flank (INCLUDING the cliff headland directly beneath the traveller!)
        // slopes organically down into the deep valley floor (`z = -1.78 * s`) like a real mountain
        // ridge — ZERO floating wings, ZERO cut slabs, ZERO square hole underneath!
        let abutment_w = smoothstep(-0.08, 0.34, st);

        for j in 0..n_prof {
            let (d_cam, rho, ledge_riser, rim_bulge, root_down, outer_slope, back_t) = if j < n_in {
                // Inner swept mouth: 8 BROAD CONCENTRIC ROCK LEDGES of uneven width carved as
                // true 3D geometry running ALONG the ring (`theta`), with subtle organic drift!
                let t = j as f32 / n_in as f32;
                let dc = d_near + (d_far - d_near) * t;
                let fl = 1.0 + (max_flare - 1.0) * (1.0 - t).powf(1.85);
                let drift = 0.016 * (theta * 2.0).sin() + perlin2(ct * 1.6, t * 1.8, seed + 313) * 0.014;
                let (ledge_d, riser) = concentric_ledge_step((t + drift).clamp(0.0, 1.0));
                let rim_break = perlin2(ct * 9.0 + 1.3, t * 4.0, seed + 991) * 0.018 * bot_center;
                (dc, fl + ledge_d * (1.0 - 0.25 * t) + rim_break, riser, 0.0f32, 0.0f32, 0.0f32, 0.0f32)
            } else if j < n_in + n_rim {
                // Smoothly bevelled far stone lip transitioning from inner opening (`rho=1`) to outer silhouette (`rho_out`).
                let t = (j - n_in) as f32 / n_rim as f32;
                let a = t * std::f32::consts::PI;
                let rho_b = 1.0 + (rho_out - 1.0) * (0.5 - 0.5 * a.cos());
                let dc = d_far + s * 0.045 * a.sin();
                (dc, rho_b, 0.15f32, a.sin(), smoothstep(0.42, 1.0, t), smoothstep(0.55, 1.0, t), 0.0f32)
            } else if j < n_in + n_rim + n_out {
                // Outer sculpted mountain shell: sweeping stepped rock slabs on the left shoulder,
                // falling away as irregular fractured mountain ridges on back & sides (Views 3 & 4)!
                let t = (j - n_in - n_rim) as f32 / n_out as f32;
                let dc = d_far - (d_far - d_near) * t;
                let deg = theta.to_degrees().rem_euclid(360.0);
                let left_sh = smoothstep(186.0, 206.0, deg) * (1.0 - smoothstep(242.0, 260.0, deg));
                let (slab_d, slab_r) = concentric_ledge_step((t * 0.85 + 0.15 * (theta * 1.5).sin()).rem_euclid(1.0));
                let left_groove = slab_d * 1.45 * left_sh;
                (dc, rho_out + left_groove, slab_r * left_sh, 0.0f32, 1.0f32, 1.0f32, t)
            } else {
                // Smoothly bevelled near mountain lip closing watertightly around the wide vaulted entrance.
                let t = (j - n_in - n_rim - n_out) as f32 / n_near as f32;
                let a = t * std::f32::consts::PI;
                let rho_b = rho_out + (max_flare - rho_out) * (0.5 - 0.5 * a.cos());
                let dc = d_near - s * 0.045 * a.sin();
                (dc, rho_b, 0.0f32, 0.0f32, 1.0 - smoothstep(0.0, 0.65, t), 1.0 - smoothstep(0.0, 0.65, t), 1.0f32)
            };

            let su = su_c + r_su * rho * ct;
            let sv = sv_c + r_sv * rho * st;
            let mut lx = su * half_w_k * d_cam;
            let mut ly = d_cam - 0.68 * s;
            let mut lz = -sv * half_h_k * d_cam;

            // Irregular falling mountain ridges on the back/sides (Views 3 & 4):
            // breaks the flat horizontal slab top into jagged natural alpine shoulders sloping down into land!
            if abutment_w > 1e-4 && root_down > 1e-4 {
                let z_anchor = -1.78 * s;
                let wing_dist = ((lx.abs() - s * 0.38) / (s * 1.15)).clamp(0.0, 1.0);
                let (frac_d, _) = fracture_block_step(theta, (ly / s + 0.5).clamp(0.0, 1.0), seed + 1231);
                let ridge_noise = (perlin2(lx * 0.032, ly * 0.032, seed + 1231) * 0.24 + frac_d * 0.45) * s;
                // Steep irregular slope drop along the outer wings & back so no flat horizontal cut exists!
                let slope_drop = s * (1.28 * wing_dist.powf(1.05) + 0.42 * back_t * wing_dist) * outer_slope;
                let target_z = (z_anchor + ridge_noise).min(lz - slope_drop + ridge_noise * 0.55 * wing_dist);
                let drop = (abutment_w * root_down).clamp(0.0, 1.0);
                if lz > target_z {
                    lz = lz * (1.0 - drop) + target_z * drop;
                }
                let base_spread = smoothstep(-0.22 * s, -1.65 * s, lz) * outer_slope;
                lx += lx.signum() * s * 0.45 * base_spread;
                ly += s * 0.45 * base_spread;
            }

            let px = wx + lx * cy - ly * sy;
            let py = wy + lx * sy + ly * cy;
            let pz = wz + lz;
            let idx = i * n_prof + j;
            pts[idx] = [px, py, pz];
            // U runs ALONG the ring circumference (`theta`), V across depth (`j`), so faint fine
            // directional grooves in the material map strictly follow the 8 geometric ledges!
            uvs[idx] = [u_th * 6.0, (j as f32 / n_prof as f32) * 3.0];

            // Deep moody dark charcoal mouth; subtle soft light catch ONLY on the lower-left lip
            // (matching painting #11's quiet dark value discipline — zero bright inner ring!).
            let lower_left_lip = smoothstep(0.05, 0.85, -ct) * smoothstep(0.10, 0.80, st)
                * if j < n_in { 1.0 } else { 0.0 };
            let shade = 0.013 + 0.008 * ledge_riser + 0.007 * rim_bulge + 0.026 * lower_left_lip;
            cols[idx] = [shade * 0.94, shade * 0.97, shade * 1.04, 1.0];
        }
    }

    // Compute smooth area-weighted vertex normals directly from the closed periodic grid.
    let mut normals = vec![[0.0f32; 3]; n_th_v * n_prof];
    let base_v = corners.len() as u32;
    for i in 0..n_theta {
        let i1 = i + 1;
        for j in 0..n_prof {
            let j1 = (j + 1) % n_prof;
            let v00 = i * n_prof + j;
            let v10 = i1 * n_prof + j;
            let v01 = i * n_prof + j1;
            let v11 = i1 * n_prof + j1;

            // Outward normal = (P(v01) - P(v00)) x (P(v11) - P(v00))!
            for &(a, b, c) in &[(v00, v01, v11), (v00, v11, v10)] {
                let pa = pts[a];
                let pb = pts[b];
                let pc = pts[c];
                let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
                let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
                let n = [
                    e1[1] * e2[2] - e1[2] * e2[1],
                    e1[2] * e2[0] - e1[0] * e2[2],
                    e1[0] * e2[1] - e1[1] * e2[0],
                ];
                for &k in &[a, b, c] {
                    normals[k][0] += n[0];
                    normals[k][1] += n[1];
                    normals[k][2] += n[2];
                }
                triangles.push([base_v + a as u32, base_v + b as u32, base_v + c as u32]);
            }
        }
    }
    // Weld seam normals across `i = 0` and `i = n_theta` so lighting across 3-o'clock is 100% smooth!
    for j in 0..n_prof {
        let k0 = j;
        let k1 = n_theta * n_prof + j;
        let sum = [
            normals[k0][0] + normals[k1][0],
            normals[k0][1] + normals[k1][1],
            normals[k0][2] + normals[k1][2],
        ];
        normals[k0] = sum;
        normals[k1] = sum;
    }

    for k in 0..(n_th_v * n_prof) {
        let n = normals[k];
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-8);
        corners.push(Corner {
            place: pts[k],
            normal: [n[0] / len, n[1] / len, n[2] / len],
            uv: uvs[k],
            colour: cols[k],
        });
    }
}

/// Emits a watertight, star-free (max valence <= 6), bevelled torn-granite floating monolith
/// for `OverhangKind::FloatingIslands` using a quad-grid top cap, high-resolution vertical
/// fractured granite shaft, and quad-grid torn keel tip (zero poles, zero horizontal lathe rings!).
#[allow(clippy::too_many_arguments)]
fn emit_floating_island_monolith(
    wx: f32,
    wy: f32,
    wz: f32,
    s: f32,
    yaw: f32,
    seed: u32,
    corners: &mut Vec<Corner>,
    triangles: &mut Vec<[u32; 3]>,
) {
    // Subdivided cube-grid topology: `m x m` quad caps on top and bottom + `4*m` perimeter
    // swept vertically over `nz` rings -> 100% watertight, zero poles, max valence <= 6!
    let m = 16usize;
    let perim = 4 * m; // 64 angular segments around cliff shaft
    let nz = 56usize;  // 56 vertical stations from crown rim down to jagged keel tip

    let rx = s * 0.50;
    let ry = s * 0.40;
    let depth = s * 2.02; // Tall dramatic cliff monolith (~2:1 height-to-crown-width ratio)

    // Exact asymmetric vertical profile `(t, radius_scale, shift_x)` matching painting #9:
    // RAZOR-FLAT OVERHANGING TABLETOP CAPROCK PLATE (`1.06`), sharp angular undercut (`0.72`),
    // NARROW DRAMATIC WAIST (`0.54`), fractured lower-left buttress (`0.63`), sharp chipped tip!
    let eval_profile = |t: f32| -> (f32, f32) {
        const PROF: [(f32, f32, f32); 12] = [
            (0.000, 1.04,  0.00),
            (0.018, 1.07, -0.01),
            (0.048, 0.94, -0.02),
            (0.105, 0.72, -0.03),
            (0.240, 0.58, -0.03),
            (0.420, 0.54, -0.02),
            (0.560, 0.62, -0.05),
            (0.680, 0.58, -0.06),
            (0.790, 0.42, -0.03),
            (0.890, 0.25, -0.01),
            (0.960, 0.12,  0.01),
            (1.000, 0.04,  0.02),
        ];
        let tc = t.clamp(0.0, 1.0);
        for k in 0..PROF.len() - 1 {
            let (t0, r0, x0) = PROF[k];
            let (t1, r1, x1) = PROF[k + 1];
            if tc >= t0 && tc <= t1 {
                let u = ((tc - t0) / (t1 - t0).max(1e-5)).clamp(0.0, 1.0);
                // Crisp piecewise-linear bevelled breaks (NOT rounded potato curves!).
                let su = u * 0.65 + (u * u * (3.0 - 2.0 * u)) * 0.35;
                return (r0 + (r1 - r0) * su, x0 + (x1 - x0) * su);
            }
        }
        (0.04, 0.02)
    };

    // Sculpt one point on the monolith using the shared architectural `fracture_block_step`:
    // straight vertical facets, uneven block widths, sharp bevelled joints, stepped ledges, chips!
    let eval_surface = |gx: f32, gy: f32, t: f32, is_cap: bool| -> ([f32; 3], [f32; 4]) {
        let dx = gx * (1.0 - 0.5 * gy * gy).max(0.0).sqrt();
        let dy = gy * (1.0 - 0.5 * gx * gx).max(0.0).sqrt();
        let r_disk = (dx * dx + dy * dy).sqrt().min(1.0);
        let ang = dy.atan2(dx);
        let (prof_r, shift_x) = eval_profile(t);

        let side_w = smoothstep(0.01, 0.08, t) * (1.0 - smoothstep(0.94, 1.0, t));
        let (frac_delta, groove_m) = fracture_block_step(ang, t, seed + 211);
        // Subtle crisp overhang plate edge breaks at top (`t < 0.08`), full vertical fracture along shaft!
        let radial_mod = (1.0 + frac_delta * (0.45 + 0.95 * side_w)).clamp(0.55, 1.38);

        let lx = (dx * prof_r * radial_mod + shift_x * r_disk) * rx;
        let ly = (dy * prof_r * radial_mod) * ry;

        // Flat walkable overhanging crown plate tilted gently down-right (`-0.095`), sharp bevelled rim!
        let crown_tilt = -0.095 * (lx / rx.max(1.0)) * s;
        let top_roll = perlin2(dx * 2.2, dy * 2.2, seed + 151) * s * 0.014;
        let lz = if is_cap && t <= 0.001 {
            crown_tilt + top_roll + s * 0.018 * (1.0 - r_disk * r_disk)
        } else if is_cap && t >= 0.999 {
            -depth - s * 0.030 * (1.0 - r_disk * r_disk)
        } else {
            let tilt_w = (1.0 - smoothstep(0.0, 0.30, t)).max(0.0);
            -t * depth + crown_tilt * tilt_w + top_roll * tilt_w
        };

        let meadow = if t < 0.025 { 1.0 - smoothstep(0.85, 1.0, r_disk) } else { 0.0 };
        let dark = 0.085 - 0.032 * groove_m;
        let rock = [dark * 0.96, dark * 0.98, dark * 1.04];
        let grass = [0.09, 0.14, 0.07];
        let col = [
            rock[0] * (1.0 - meadow) + grass[0] * meadow,
            rock[1] * (1.0 - meadow) + grass[1] * meadow,
            rock[2] * (1.0 - meadow) + grass[2] * meadow,
            1.0,
        ];
        ([lx, ly, lz], col)
    };

    // Map perimeter index `p in 0..4*m` to `(gx, gy)` counter-clockwise around the square boundary:
    // bottom edge (-1..1, -1), right edge (1, -1..1), top edge (1..-1, 1), left edge (-1, 1..-1).
    let perim_g = |p: usize| -> (f32, f32) {
        let mf = m as f32;
        if p < m {
            (-1.0 + 2.0 * (p as f32) / mf, -1.0)
        } else if p < 2 * m {
            (1.0, -1.0 + 2.0 * ((p - m) as f32) / mf)
        } else if p < 3 * m {
            (1.0 - 2.0 * ((p - 2 * m) as f32) / mf, 1.0)
        } else {
            (-1.0, 1.0 - 2.0 * ((p - 3 * m) as f32) / mf)
        }
    };

    let mut local_pts: Vec<[f32; 3]> = Vec::new();
    let mut local_uvs: Vec<[f32; 2]> = Vec::new();
    let mut local_cols: Vec<[f32; 4]> = Vec::new();
    let mut local_tris: Vec<[usize; 3]> = Vec::new();

    // 1. Shaft rings `r in 0..=nz` x `p in 0..perim` (ring 0 = crown rim, ring nz = keel rim).
    let shaft_base = 0usize;
    for r in 0..=nz {
        let t = r as f32 / nz as f32;
        for p in 0..perim {
            let (gx, gy) = perim_g(p);
            let (pt, col) = eval_surface(gx, gy, t, false);
            local_pts.push(pt);
            local_uvs.push([(p as f32 / perim as f32) * 4.0, t * 4.0]);
            local_cols.push(col);
        }
    }
    for r in 0..nz {
        for p in 0..perim {
            let p1 = (p + 1) % perim;
            let a = shaft_base + r * perim + p;
            let b = shaft_base + (r + 1) * perim + p;
            let c = shaft_base + (r + 1) * perim + p1;
            let d = shaft_base + r * perim + p1;
            // Perimeter goes CCW in XY while r goes DOWN (-Z) -> (b-a) x (c-a) = (-Z) x (+CCW) = OUTWARD!
            local_tris.push([a, b, c]);
            local_tris.push([a, c, d]);
        }
    }

    // Helper to map grid cell `(ix, iy) in [0..=m]^2` on a cap to either existing shaft rim vertex
    // (when on boundary) or an interior cap vertex, guaranteeing 100% watertight zero-crack stitching!
    let mut build_cap = |t_cap: f32, rim_ring: usize, flip_winding: bool| {
        let mut grid_idx = vec![0usize; (m + 1) * (m + 1)];
        for iy in 0..=m {
            for ix in 0..=m {
                let on_bound = ix == 0 || ix == m || iy == 0 || iy == m;
                let idx = if on_bound {
                    let p = if iy == 0 {
                        ix
                    } else if ix == m {
                        m + iy
                    } else if iy == m {
                        2 * m + (m - ix)
                    } else {
                        3 * m + (m - iy)
                    } % perim;
                    shaft_base + rim_ring * perim + p
                } else {
                    let gx = -1.0 + 2.0 * (ix as f32) / (m as f32);
                    let gy = -1.0 + 2.0 * (iy as f32) / (m as f32);
                    let (pt, col) = eval_surface(gx, gy, t_cap, true);
                    let v = local_pts.len();
                    local_pts.push(pt);
                    local_uvs.push([0.5 + 0.5 * gx, 0.5 + 0.5 * gy]);
                    local_cols.push(col);
                    v
                };
                grid_idx[iy * (m + 1) + ix] = idx;
            }
        }
        for iy in 0..m {
            for ix in 0..m {
                let v00 = grid_idx[iy * (m + 1) + ix];
                let v10 = grid_idx[iy * (m + 1) + (ix + 1)];
                let v11 = grid_idx[(iy + 1) * (m + 1) + (ix + 1)];
                let v01 = grid_idx[(iy + 1) * (m + 1) + ix];
                if !flip_winding {
                    // Top cap (+Z normal): CCW in XY
                    local_tris.push([v00, v10, v11]);
                    local_tris.push([v00, v11, v01]);
                } else {
                    // Bottom cap (-Z normal): CW in XY
                    local_tris.push([v00, v11, v10]);
                    local_tris.push([v00, v01, v11]);
                }
            }
        }
    };

    build_cap(0.0, 0, false);
    build_cap(1.0, nz, true);

    // Transform to world space & compute area-weighted smooth vertex normals.
    let yrad = yaw.to_radians();
    let cy = yrad.cos();
    let sy = yrad.sin();
    let world_pts: Vec<[f32; 3]> = local_pts
        .iter()
        .map(|lp| {
            [
                wx + lp[0] * cy - lp[1] * sy,
                wy + lp[0] * sy + lp[1] * cy,
                wz + lp[2],
            ]
        })
        .collect();

    let mut normals = vec![[0.0f32; 3]; world_pts.len()];
    let base_v = corners.len() as u32;
    for &[a, b, c] in &local_tris {
        let pa = world_pts[a];
        let pb = world_pts[b];
        let pc = world_pts[c];
        let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        let n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        for &k in &[a, b, c] {
            normals[k][0] += n[0];
            normals[k][1] += n[1];
            normals[k][2] += n[2];
        }
        triangles.push([base_v + a as u32, base_v + b as u32, base_v + c as u32]);
    }
    for k in 0..world_pts.len() {
        let n = normals[k];
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-8);
        corners.push(Corner {
            place: world_pts[k],
            normal: [n[0] / len, n[1] / len, n[2] / len],
            uv: local_uvs[k],
            colour: local_cols[k],
        });
    }

    // Slender delicate hanging dark vines/roots descending from the overhanging crown plate lips
    // (closed 6-sided tapered vertical tendrils, max valence = 6, zero stars, matching painting #9!).
    const ROOTS: [(f32, f32, f32, f32); 4] = [
        (-0.96, -0.10, 0.42, 0.0065),
        (-0.84,  0.18, 0.26, 0.0055),
        ( 0.94, -0.12, 0.46, 0.0065),
        ( 0.80,  0.15, 0.30, 0.0055),
    ];
    for &(rx_f, ry_f, len_f, rad_f) in &ROOTS {
        let root_x = rx_f * rx;
        let root_y = ry_f * ry;
        let z_top = -0.095 * (root_x / rx.max(1.0)) * s - s * 0.04;
        let root_len = len_f * depth;
        let r_top = (rad_f * s).max(0.18);
        let n_seg = 12usize;
        let sides = 6usize;
        let rb = corners.len() as u32;
        for seg in 0..=n_seg {
            let tf = seg as f32 / n_seg as f32;
            let rad = r_top * (1.0 - 0.78 * tf).max(0.05);
            let sway_x = (tf * 5.0 + rx_f * 3.0).sin() * s * 0.008 * tf;
            let lz = z_top - tf * root_len;
            for sd in 0..sides {
                let a = (sd as f32 / sides as f32) * std::f32::consts::TAU;
                let lx = root_x + sway_x + a.cos() * rad;
                let ly = root_y + a.sin() * rad;
                let px = wx + lx * cy - ly * sy;
                let py = wy + lx * sy + ly * cy;
                let pz = wz + lz;
                let nx = a.cos() * cy - a.sin() * sy;
                let ny = a.cos() * sy + a.sin() * cy;
                corners.push(Corner {
                    place: [px, py, pz],
                    normal: [nx, ny, 0.0],
                    uv: [sd as f32 / sides as f32, tf],
                    colour: [0.03, 0.03, 0.035, 1.0],
                });
            }
        }
        for seg in 0..n_seg {
            for sd in 0..sides {
                let sd1 = (sd + 1) % sides;
                let a = rb + (seg * sides + sd) as u32;
                let b = rb + ((seg + 1) * sides + sd) as u32;
                let c = rb + ((seg + 1) * sides + sd1) as u32;
                let d = rb + (seg * sides + sd1) as u32;
                triangles.push([a, b, c]);
                triangles.push([a, c, d]);
            }
        }
        // Close top and bottom hexagon cleanly with 4 triangles (no center pole -> max valence <= 6!).
        let top0 = rb;
        let bot0 = rb + (n_seg * sides) as u32;
        for k in 1..(sides - 1) as u32 {
            triangles.push([top0, top0 + k, top0 + k + 1]);
            triangles.push([bot0, bot0 + k + 1, bot0 + k]);
        }
    }
}

/// Bakes one `LayerSpec::Overhang` into watertight, bevelled static triangle geometry via
/// `rendom-form` dual contouring and places the formation(s) accurately onto or above `hf`.
#[allow(clippy::too_many_arguments)]
pub fn bake_overhang_layer(
    hf: &DualHeightField,
    kind: OverhangKind,
    at: [f32; 2],
    elevation: f32,
    scale: f32,
    count: u32,
    yaw_degrees: f32,
    cell: f32,
    seed: u32,
) -> Result<OverhangBake, Error> {
    let n_items = count.clamp(1, 16) as usize;
    let s_base = scale.max(4.0);
    let mut corners: Vec<Corner> = Vec::new();
    let mut triangles: Vec<[u32; 3]> = Vec::new();
    let mut max_err = 0.0f32;

    for idx in 0..n_items {
        let item_seed = seed.wrapping_add((idx as u32).wrapping_mul(1619));
        let h1 = hash2(idx as i32, 11, item_seed);
        let h2 = hash2(idx as i32, 29, item_seed);
        let h3 = hash2(idx as i32, 47, item_seed);

        let (wx, wy, wz, item_scale, yaw) = match kind {
            OverhangKind::Arch => {
                let off_x = if idx == 0 { 0.0 } else { (h1 - 0.5) * s_base * 3.0 };
                let off_y = if idx == 0 { 0.0 } else { (h2 - 0.5) * s_base * 2.5 };
                let x = at[0] + off_x;
                let y = at[1] + off_y;
                let gz = hf.height_at(x, y) + elevation;
                let sc = if idx == 0 { s_base } else { s_base * (0.55 + 0.45 * h3) };
                (x, y, gz, sc, yaw_degrees + (h1 - 0.5) * 35.0 * if idx == 0 { 0.0 } else { 1.0 })
            }
            OverhangKind::Hoodoo => {
                let (x, y, sc) = if idx == 0 {
                    (at[0], at[1], s_base)
                } else {
                    let ang = (idx as f32 / n_items as f32) * std::f32::consts::TAU + h1 * 0.6;
                    let rad = s_base * (0.95 + 1.35 * h2);
                    (at[0] + ang.cos() * rad, at[1] + ang.sin() * rad, s_base * (0.52 + 0.55 * h3))
                };
                let gz = hf.height_at(x, y) + elevation;
                (x, y, gz, sc, yaw_degrees + h2 * 360.0)
            }
            OverhangKind::FloatingIslands => {
                let (x, y, sc, alt) = if idx == 0 {
                    // Hero monumental floating sky island (top sits at `ground + elevation`).
                    (at[0], at[1], s_base, elevation.max(s_base * 1.65))
                } else {
                    // Surrounding floating archipelago ring at varied altitudes!
                    let ang = ((idx - 1) as f32 / (n_items - 1).max(1) as f32) * std::f32::consts::TAU
                        + yaw_degrees.to_radians();
                    let ring_r = s_base * (1.55 + 0.85 * h1);
                    let sc_i = s_base * (0.42 + 0.42 * h2);
                    let alt_i = elevation.max(s_base * 1.55) + (h3 - 0.45) * s_base * 0.85;
                    (at[0] + ang.cos() * ring_r, at[1] + ang.sin() * ring_r, sc_i, alt_i)
                };
                let gz = hf.height_at(x, y) + alt;
                (x, y, gz, sc, yaw_degrees + if idx == 0 { 0.0 } else { h1 * 360.0 })
            }
            OverhangKind::RingWorld => {
                // Colossal swept-mouth hollow stone shell: placed at absolute `elevation` (`at` = mouth midpoint).
                let off_y = (idx as f32) * s_base * 1.2;
                let x = at[0];
                let y = at[1] + off_y;
                let gz = elevation;
                let sc_i = s_base * (1.0 + 0.15 * (idx as f32));
                (x, y, gz, sc_i, yaw_degrees)
            }
        };

        if kind == OverhangKind::RingWorld {
            emit_ring_world_shell(
                wx,
                wy,
                wz,
                item_scale,
                yaw,
                item_seed,
                &mut corners,
                &mut triangles,
            );
            continue;
        }
        if kind == OverhangKind::FloatingIslands {
            emit_floating_island_monolith(
                wx,
                wy,
                wz,
                item_scale,
                yaw,
                item_seed,
                &mut corners,
                &mut triangles,
            );
            continue;
        }

        let space = match kind {
            OverhangKind::Arch => [
                [-item_scale * 0.78, -item_scale * 0.42, -item_scale * 0.28],
                [item_scale * 0.78, item_scale * 0.42, item_scale * 0.72],
            ],
            OverhangKind::Hoodoo => [
                [-item_scale * 0.65, -item_scale * 0.65, -item_scale * 0.16],
                [item_scale * 0.65, item_scale * 0.65, item_scale * 0.92],
            ],
            OverhangKind::FloatingIslands => [
                [-item_scale * 0.62, -item_scale * 0.58, -item_scale * 1.64],
                [item_scale * 0.62, item_scale * 0.58, item_scale * 0.14],
            ],
            OverhangKind::RingWorld => [
                [-item_scale * 1.05, -item_scale * 0.52, -item_scale * 0.62],
                [item_scale * 1.05, item_scale * 0.42, item_scale * 0.54],
            ],
        };

        // Choose a fast yet crisp dual-contouring cell size proportional to item scale.
        let eff_cell = cell.max(item_scale / 54.0).clamp(0.18, item_scale / 16.0);
        let mut opts = Options::new(eff_cell);
        opts.fine = (eff_cell * 0.5).max(0.12);
        opts.keep = eff_cell * 0.18;
        opts.turn = 5.0;
        opts.probes = 4_000;

        let mut sdf_fn = |places: &[Vec3]| -> Result<Vec<Said>, Error> {
            Ok(in_parallel(places, |p| Said {
                distance: eval_overhang_sdf(*p, kind, item_scale, item_seed),
                ours: true,
            }))
        };

        // Vertex colours painted from local height + normal (caprock warmth, underside cliff shadow,
        // mossy/meadow island crowns) so the overhang reads richly in both clay and final!
        let mut painter = |pts: &[(Vec3, Vec3)]| -> Result<Vec<Vec3>, Error> {
            Ok(pts
                .iter()
                .map(|&(p, n)| {
                    let up = n[2].clamp(-1.0, 1.0);
                    let st = 0.5 + 0.5 * ((p[2] / (item_scale * 0.10)) * std::f32::consts::TAU).sin();
                    match kind {
                        OverhangKind::Arch | OverhangKind::Hoodoo => {
                            // Red-ochre sandstone strata + darker iron-hard caprock top.
                            let cap = smoothstep(0.45, 0.85, up);
                            let base = [0.64 - 0.14 * st, 0.34 - 0.08 * st, 0.19 - 0.05 * st];
                            let top = [0.46, 0.27, 0.16];
                            [
                                base[0] * (1.0 - cap) + top[0] * cap,
                                base[1] * (1.0 - cap) + top[1] * cap,
                                base[2] * (1.0 - cap) + top[2] * cap,
                            ]
                        }
                        OverhangKind::FloatingIslands | OverhangKind::RingWorld => {
                            // Lush mossy/grassy upper terrace over dark fractured granite underside.
                            let meadow = smoothstep(0.55, 0.88, up) * smoothstep(-item_scale * 0.04, item_scale * 0.03, p[2]);
                            let rock = [0.24 - 0.05 * st, 0.23 - 0.04 * st, 0.24 - 0.03 * st];
                            let grass = [0.22, 0.36, 0.16];
                            [
                                rock[0] * (1.0 - meadow) + grass[0] * meadow,
                                rock[1] * (1.0 - meadow) + grass[1] * meadow,
                                rock[2] * (1.0 - meadow) + grass[2] * meadow,
                            ]
                        }
                    }
                })
                .collect())
        };

        let baked = bake_painted(&mut sdf_fn, Some(&mut painter), space, &opts, &mut |_| {})?;
        max_err = max_err.max(baked.error.largest);

        let yrad = yaw.to_radians();
        let cy = yrad.cos();
        let sy = yrad.sin();
        let base_v = corners.len() as u32;
        for i in 0..baked.mesh.places.len() {
            let lp = baked.mesh.places[i];
            let ln = baked.mesh.normals[i];
            let lc = baked.mesh.colours.get(i).copied().unwrap_or([0.6, 0.55, 0.5]);
            let px = wx + lp[0] * cy - lp[1] * sy;
            let py = wy + lp[0] * sy + lp[1] * cy;
            let pz = wz + lp[2];
            let nx = ln[0] * cy - ln[1] * sy;
            let ny = ln[0] * sy + ln[1] * cy;
            let nz = ln[2];
            // Triplanar-friendly planar UV in metres so overhang material texture wraps cleanly.
            let u = ((lp[0] + lp[1]) / (item_scale * 0.5)).rem_euclid(1.0);
            let v = (lp[2] / (item_scale * 0.5)).rem_euclid(1.0);
            corners.push(Corner {
                place: [px, py, pz],
                normal: [nx, ny, nz],
                uv: [u, v],
                colour: [lc[0], lc[1], lc[2], 1.0],
            });
        }
        for &[a, b, c] in &baked.mesh.corners {
            triangles.push([base_v + a, base_v + b, base_v + c]);
        }
    }

    Ok(OverhangBake {
        corners,
        triangles,
        formations: n_items,
        max_sdf_error: max_err,
    })
}

/// Loads an 8-bit or 16-bit PNG relief picture into a grayscale height field `[0, 1]`
/// and de-lit RGB buffer, seamlessly mirrored-tiled to `out_size x out_size` so photo-real
/// rock striations and fractures wrap cleanly without seams (Vasari's rule).
fn load_relief_picture(path: &std::path::Path, out_size: usize) -> Option<(Vec<[f32; 3]>, Vec<f32>)> {
    let file = std::fs::File::open(path).ok()?;
    let mut decoder = png::Decoder::new(std::io::BufReader::new(file));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().ok()?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).ok()?;
    let sw = info.width as usize;
    let sh = info.height as usize;
    if sw < 4 || sh < 4 {
        return None;
    }
    let ch = match info.color_type {
        png::ColorType::Grayscale => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        _ => return None,
    };

    let sample_src = |fx: f32, fy: f32| -> [f32; 3] {
        // Mirror-tile so arbitrary rock photos wrap seamlessly without hard border seams.
        let mx = (fx.rem_euclid(2.0) - 1.0).abs();
        let my = (fy.rem_euclid(2.0) - 1.0).abs();
        let x0 = ((mx * (sw - 1) as f32).floor() as usize).min(sw - 1);
        let y0 = ((my * (sh - 1) as f32).floor() as usize).min(sh - 1);
        let o = (y0 * sw + x0) * ch;
        if ch <= 2 {
            let v = buf[o] as f32 / 255.0;
            [v, v, v]
        } else {
            [
                buf[o] as f32 / 255.0,
                buf[o + 1] as f32 / 255.0,
                buf[o + 2] as f32 / 255.0,
            ]
        }
    };

    let n = out_size * out_size;
    let mut rgb = vec![[0.0f32; 3]; n];
    let mut lum = vec![0.0f32; n];
    let mut mean_l = 0.0f32;
    for py in 0..out_size {
        let fy = py as f32 / out_size as f32;
        for px in 0..out_size {
            let fx = px as f32 / out_size as f32;
            let c = sample_src(fx, fy);
            let l = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
            rgb[py * out_size + px] = c;
            lum[py * out_size + px] = l;
            mean_l += l;
        }
    }
    mean_l /= n.max(1) as f32;

    // De-light low-frequency lighting gradient via separable periodic box blur (`radius = out_size / 16`)
    // so baked sun/shadow in the source photo does not conflict with scene lighting!
    let rad = (out_size / 16).max(4) as isize;
    let mut tmp = vec![0.0f32; n];
    let inv_k = 1.0 / (2 * rad + 1) as f32;
    for py in 0..out_size {
        let row = py * out_size;
        let mut acc = 0.0f32;
        for k in -rad..=rad {
            acc += lum[row + (k.rem_euclid(out_size as isize) as usize)];
        }
        for px in 0..out_size {
            tmp[row + px] = acc * inv_k;
            let add_x = ((px as isize + rad + 1).rem_euclid(out_size as isize)) as usize;
            let sub_x = ((px as isize - rad).rem_euclid(out_size as isize)) as usize;
            acc += lum[row + add_x] - lum[row + sub_x];
        }
    }
    let mut low = vec![0.0f32; n];
    for px in 0..out_size {
        let mut acc = 0.0f32;
        for k in -rad..=rad {
            acc += tmp[(k.rem_euclid(out_size as isize) as usize) * out_size + px];
        }
        for py in 0..out_size {
            low[py * out_size + px] = acc * inv_k;
            let add_y = ((py as isize + rad + 1).rem_euclid(out_size as isize)) as usize;
            let sub_y = ((py as isize - rad).rem_euclid(out_size as isize)) as usize;
            acc += tmp[add_y * out_size + px] - tmp[sub_y * out_size + px];
        }
    }
    for i in 0..n {
        let ratio = (mean_l.max(0.08) / low[i].max(0.08)).clamp(0.45, 2.2);
        rgb[i] = [
            (rgb[i][0] * ratio).clamp(0.05, 1.0),
            (rgb[i][1] * ratio).clamp(0.05, 1.0),
            (rgb[i][2] * ratio).clamp(0.05, 1.0),
        ];
        lum[i] = (lum[i] - low[i] + 0.5).clamp(0.0, 1.0);
    }
    Some((rgb, lum))
}

/// Builds a PBR material + tangent-space normal map for overhang parts.
/// When `relief_path` is provided, bakes de-lit albedo and sharp Sobel normal relief directly
/// from the picture (Vasari's rule); otherwise uses deterministic procedural stone grain.
pub fn bake_overhang_material(
    seed: u32,
    first_picture_idx: u32,
    relief_path: Option<&std::path::Path>,
    relief_strength: f32,
) -> (Material, Picture, Picture) {
    let loaded = relief_path.and_then(|p| load_relief_picture(p, 1024));
    let (size, alb, nrm) = if let Some((rgb, lum)) = loaded {
        let sz = 1024usize;
        let mut alb = vec![0u8; sz * sz * 4];
        let mut nrm = vec![0u8; sz * sz * 4];
        let k = relief_strength.clamp(0.2, 8.0);
        for py in 0..sz {
            let ym = (py + sz - 1) % sz;
            let yp = (py + 1) % sz;
            for px in 0..sz {
                let xm = (px + sz - 1) % sz;
                let xp = (px + 1) % sz;
                let i = py * sz + px;
                let o = i * 4;
                // Slightly neutralised high-pass albedo so vertex colours & lighting drive broad value.
                let c = rgb[i];
                alb[o] = ((0.55 + 0.45 * c[0]).clamp(0.1, 1.0) * 255.0).round() as u8;
                alb[o + 1] = ((0.55 + 0.45 * c[1]).clamp(0.1, 1.0) * 255.0).round() as u8;
                alb[o + 2] = ((0.55 + 0.45 * c[2]).clamp(0.1, 1.0) * 255.0).round() as u8;
                alb[o + 3] = 255;

                // 3x3 Sobel gradient for crisp carved rock striations!
                let gx = (lum[ym * sz + xp] + 2.0 * lum[py * sz + xp] + lum[yp * sz + xp])
                    - (lum[ym * sz + xm] + 2.0 * lum[py * sz + xm] + lum[yp * sz + xm]);
                let gy = (lum[yp * sz + xm] + 2.0 * lum[yp * sz + px] + lum[yp * sz + xp])
                    - (lum[ym * sz + xm] + 2.0 * lum[ym * sz + px] + lum[ym * sz + xp]);
                let nx = (-gx * k).clamp(-0.92, 0.92);
                let ny = (-gy * k).clamp(-0.92, 0.92);
                let nz = (1.0 - (nx * nx + ny * ny).min(0.95)).sqrt();
                nrm[o] = ((0.5 * nx + 0.5) * 255.0).round() as u8;
                nrm[o + 1] = ((0.5 * ny + 0.5) * 255.0).round() as u8;
                nrm[o + 2] = ((0.5 * nz + 0.5) * 255.0).round() as u8;
                nrm[o + 3] = 255;
            }
        }
        (sz, alb, nrm)
    } else {
        // Quiet, subtle directional micro-grooves strictly following `u` (circumferential along
        // the ring ledges / vertical along monolith joints) — zero noisy white-black wool!
        let size = 512usize;
        let mut alb = vec![0u8; size * size * 4];
        let mut nrm = vec![0u8; size * size * 4];
        for py in 0..size {
            let v = py as f32 / size as f32;
            for px in 0..size {
                let u = px as f32 / size as f32;
                // Long quiet parallel micro-grooves stretched 12:1 along `u`!
                let groove = perlin2(u * 4.0, v * 48.0, seed + 613) * 0.65
                    + perlin2(u * 9.0, v * 96.0, seed + 641) * 0.35;
                let grain = perlin2(u * 24.0, v * 24.0, seed + 677) * 0.15;
                let g = (0.90 + 0.08 * groove + 0.03 * grain).clamp(0.76, 1.0);
                let g_u8 = (g * 255.0).round() as u8;
                let o = (py * size + px) * 4;
                alb[o] = g_u8;
                alb[o + 1] = g_u8;
                alb[o + 2] = g_u8;
                alb[o + 3] = 255;

                // Subtle fine directional normal relief (ny across grooves, minimal nx along grooves).
                let nx = (perlin2(u * 10.0 + 3.1, v * 42.0, seed + 701) * 0.09).clamp(-0.35, 0.35);
                let ny = (perlin2(u * 4.5, v * 64.0 + 7.3, seed + 719) * 0.36).clamp(-0.55, 0.55);
                let nz = (1.0 - nx * nx - ny * ny).max(0.25).sqrt();
                nrm[o] = ((0.5 * nx + 0.5) * 255.0).round() as u8;
                nrm[o + 1] = ((0.5 * ny + 0.5) * 255.0).round() as u8;
                nrm[o + 2] = ((0.5 * nz + 0.5) * 255.0).round() as u8;
                nrm[o + 3] = 255;
            }
        }
        (size, alb, nrm)
    };
    let wrap = [Beyond::Repeat, Beyond::Repeat];
    let s32 = [size as u32, size as u32];
    let albedo = Picture {
        name: "overhang_albedo".to_owned(),
        size: s32,
        pixels: alb,
    };
    let normal = Picture {
        name: "overhang_normal".to_owned(),
        size: s32,
        pixels: nrm,
    };
    let mat = Material {
        name: "overhang_rock".to_owned(),
        colour: [1.0, 1.0, 1.0, 1.0],
        rough: 0.88,
        metal: 0.0,
        glow: [0.0; 3],
        colour_picture: Some(Paint {
            picture: first_picture_idx,
            beyond: wrap,
        }),
        rough_picture: None,
        glow_picture: None,
        normal_picture: Some((
            Paint {
                picture: first_picture_idx + 1,
                beyond: wrap,
            },
            1.0,
        )),
        occlusion_picture: None,
        cut: None,
    };
    (mat, albedo, normal)
}
