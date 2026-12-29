//! Land from drawn 3D ridge crest lines and an optional valley river polyline (`LayerSpec::Ridges`).
//!
//! Each drawn crest polyline (`[x, y, height_m]`) forms a sharp arête ridge edge where two taut
//! alpine slopes meet, descending nearly straight below the edge and curving concave toward the
//! valley foot / river. Sculpted two-faced triangular ribs (8-15 per slope, ~12-20% of slope
//! height) run from uneven skyline peaks down to the water, forking downwards into branching
//! buttresses with a distinct light side and shadow side on every rib.

use crate::land::height::{HeightGrid, perlin2};
use crate::land::spec::{BlendMode, LandSpec, LayerSpec, RidgeCrest, RidgeRiver};
use rayon::prelude::*;

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn smax(a: f32, b: f32, k: f32) -> f32 {
    let h = (0.5 + 0.5 * (b - a) / k.max(1e-4)).clamp(0.0, 1.0);
    a + (b - a) * h + k * h * (1.0 - h)
}

/// Exact sharp triangular gable rib in `[0, 1]`: `1.0` at the razor rib spine, `0.0` in the V-gully,
/// with two flat planar faces meeting at the spine so raking light cleanly splits every rib into a
/// lit side and a shadow side.
#[inline]
fn sharp_rib(phase: f32) -> f32 {
    let f = phase - phase.floor();
    1.0 - (2.0 * f - 1.0).abs()
}

/// One pre-processed smooth segment along a drawn crest polyline.
struct CrestSeg {
    ax: f32,
    ay: f32,
    az: f32,
    bz: f32,
    dx: f32,
    dy: f32,
    len_sq: f32,
    inv_len: f32,
    s0: f32,
    s1: f32,
    /// Local parameter `0..1` within the original span between two drawn control points.
    u0: f32,
    u1: f32,
}

/// Compiled ridge crest with dense Catmull-Rom segments and AABB for fast culling.
struct CompiledCrest {
    segs: Vec<CrestSeg>,
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
    max_reach: f32,
    tan_slope: f32,
    concavity: f32,
    width_override: Option<f32>,
    spur_strength: f32,
    sharpness: f32,
    skyline_relief: f32,
    seed: u32,
}

/// Pre-processed segment along the valley river centreline.
struct RiverSeg {
    ax: f32,
    ay: f32,
    dx: f32,
    dy: f32,
    len_sq: f32,
    u0: f32,
    u1: f32,
}

struct CompiledRiver {
    segs: Vec<RiverSeg>,
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
    height: f32,
    near_width: f32,
    far_width: f32,
    depth: f32,
    bank: f32,
}

/// Catmull-Rom subdivision passing strictly through every drawn control point,
/// returning `(point, span_local_u_in_0_1)` so skyline peaks pin cleanly at control points.
fn catmull_rom_3d_with_u(pts: &[[f32; 3]], subs: usize) -> Vec<([f32; 3], f32)> {
    if pts.len() < 2 {
        return pts.iter().map(|&p| (p, 0.0)).collect();
    }
    let n = pts.len();
    let mut out = Vec::with_capacity((n - 1) * subs + 1);
    for i in 0..(n - 1) {
        let p0 = pts[i.saturating_sub(1)];
        let p1 = pts[i];
        let p2 = pts[i + 1];
        let p3 = pts[(i + 2).min(n - 1)];
        for s in 0..subs {
            let t = s as f32 / subs as f32;
            let t2 = t * t;
            let t3 = t2 * t;
            let eval = |c: usize| -> f32 {
                0.5 * ((2.0 * p1[c])
                    + (-p0[c] + p2[c]) * t
                    + (2.0 * p0[c] - 5.0 * p1[c] + 4.0 * p2[c] - p3[c]) * t2
                    + (-p0[c] + 3.0 * p1[c] - 3.0 * p2[c] + p3[c]) * t3)
            };
            out.push(([eval(0), eval(1), eval(2)], t));
        }
    }
    out.push((*pts.last().unwrap(), 1.0));
    out
}

fn catmull_rom_2d(pts: &[[f32; 2]], subs: usize) -> Vec<[f32; 2]> {
    let p3: Vec<[f32; 3]> = pts.iter().map(|p| [p[0], p[1], 0.0]).collect();
    catmull_rom_3d_with_u(&p3, subs)
        .into_iter()
        .map(|(p, _)| [p[0], p[1]])
        .collect()
}

/// Collects subdivided 2D crest segments `[ax, ay, bx, by]` from all `LayerSpec::Ridges` layers
/// so the terrain mesher can place a continuous row of vertices directly ON every drawn crest line.
pub fn collect_crest_segments(spec: &LandSpec) -> Vec<[f32; 4]> {
    let mut out = Vec::new();
    for layer in &spec.layers {
        if let LayerSpec::Ridges { crests, .. } = layer {
            for crest in crests {
                if crest.points.len() < 2 {
                    continue;
                }
                let smooth = catmull_rom_3d_with_u(&crest.points, 6);
                for pair in smooth.windows(2) {
                    let a = pair[0].0;
                    let b = pair[1].0;
                    out.push([a[0], a[1], b[0], b[1]]);
                }
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn compile_crest(
    crest: &RidgeCrest,
    valley_height: f32,
    default_slope: f32,
    default_concavity: f32,
    default_spurs: f32,
    default_sharpness: f32,
    default_skyline_relief: f32,
    seed: u32,
) -> Option<CompiledCrest> {
    if crest.points.len() < 2 {
        return None;
    }
    let smooth_pts = catmull_rom_3d_with_u(&crest.points, 6);
    let slope_deg = crest.slope_degrees.unwrap_or(default_slope).clamp(8.0, 78.0);
    let tan_slope = slope_deg.to_radians().tan();
    let concavity = crest.concavity.unwrap_or(default_concavity).clamp(1.0, 4.5);
    let spur_strength = crest.spur_strength.unwrap_or(default_spurs).clamp(0.0, 1.0);
    let sharpness = crest.sharpness.unwrap_or(default_sharpness).clamp(0.0, 1.0);
    let skyline_relief = crest
        .skyline_relief
        .unwrap_or(default_skyline_relief)
        .clamp(0.0, 0.75);

    let mut segs = Vec::with_capacity(smooth_pts.len() - 1);
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut max_h_above = 0.0f32;
    let mut arc = 0.0f32;

    for pair in smooth_pts.windows(2) {
        let (a, u0) = pair[0];
        let (b, mut u1) = pair[1];
        // At a control point boundary `u` wraps back to `0.0` for the next span; clamp end of span to `1.0`.
        if u1 < u0 {
            u1 = 1.0;
        }
        min_x = min_x.min(a[0]).min(b[0]);
        min_y = min_y.min(a[1]).min(b[1]);
        max_x = max_x.max(a[0]).max(b[0]);
        max_y = max_y.max(a[1]).max(b[1]);
        max_h_above = max_h_above
            .max(a[2] - valley_height)
            .max(b[2] - valley_height);
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len_sq = dx * dx + dy * dy;
        let len = len_sq.sqrt().max(1e-5);
        segs.push(CrestSeg {
            ax: a[0],
            ay: a[1],
            az: a[2],
            bz: b[2],
            dx,
            dy,
            len_sq: len_sq.max(1e-8),
            inv_len: 1.0 / len,
            s0: arc,
            s1: arc + len,
            u0,
            u1,
        });
        arc += len;
    }

    let max_reach = crest
        .width
        .unwrap_or_else(|| (max_h_above / tan_slope) * (0.95 + 0.55 * concavity))
        .max(25.0);

    Some(CompiledCrest {
        segs,
        min_x,
        min_y,
        max_x,
        max_y,
        max_reach,
        tan_slope,
        concavity,
        width_override: crest.width,
        spur_strength,
        sharpness,
        skyline_relief,
        seed,
    })
}

fn compile_river(river: &RidgeRiver) -> Option<CompiledRiver> {
    if river.points.len() < 2 {
        return None;
    }
    let pts = catmull_rom_2d(&river.points, 6);
    let mut total_len = 0.0f32;
    for pair in pts.windows(2) {
        total_len += (pair[1][0] - pair[0][0]).hypot(pair[1][1] - pair[0][1]);
    }
    let inv_total = 1.0 / total_len.max(1e-4);
    let mut segs = Vec::with_capacity(pts.len() - 1);
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut acc = 0.0f32;
    for pair in pts.windows(2) {
        let a = pair[0];
        let b = pair[1];
        min_x = min_x.min(a[0]).min(b[0]);
        min_y = min_y.min(a[1]).min(b[1]);
        max_x = max_x.max(a[0]).max(b[0]);
        max_y = max_y.max(a[1]).max(b[1]);
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len_sq = dx * dx + dy * dy;
        let len = len_sq.sqrt();
        segs.push(RiverSeg {
            ax: a[0],
            ay: a[1],
            dx,
            dy,
            len_sq: len_sq.max(1e-8),
            u0: acc * inv_total,
            u1: (acc + len) * inv_total,
        });
        acc += len;
    }
    let near_width = river.width.max(1.0);
    let far_width = river.far_width.unwrap_or(near_width).max(1.0);
    Some(CompiledRiver {
        segs,
        min_x,
        min_y,
        max_x,
        max_y,
        height: river.height,
        near_width,
        far_width,
        depth: river.depth.max(0.0),
        bank: river.bank.max(2.0),
    })
}

/// Closest point on a compiled ridge crest: returns `(dist, crest_z, arc_s, side_sign, span_u)`.
#[inline]
fn closest_on_crest(c: &CompiledCrest, x: f32, y: f32) -> (f32, f32, f32, f32, f32) {
    let mut best_d2 = f32::INFINITY;
    let mut best_z = 0.0f32;
    let mut best_s = 0.0f32;
    let mut best_side = 1.0f32;
    let mut best_u = 0.0f32;
    for seg in &c.segs {
        let px = x - seg.ax;
        let py = y - seg.ay;
        let t = ((px * seg.dx + py * seg.dy) / seg.len_sq).clamp(0.0, 1.0);
        let qx = seg.ax + seg.dx * t;
        let qy = seg.ay + seg.dy * t;
        let rx = x - qx;
        let ry = y - qy;
        let d2 = rx * rx + ry * ry;
        if d2 < best_d2 {
            best_d2 = d2;
            best_z = seg.az + (seg.bz - seg.az) * t;
            best_s = seg.s0 + (seg.s1 - seg.s0) * t;
            best_u = seg.u0 + (seg.u1 - seg.u0) * t;
            let cross = (seg.dx * ry - seg.dy * rx) * seg.inv_len;
            best_side = if cross >= 0.0 { 1.0 } else { -1.0 };
        }
    }
    (best_d2.sqrt(), best_z, best_s, best_side, best_u)
}

/// Evaluates closest distance and normalized river progress `u in [0, 1]`.
#[inline]
fn closest_on_river(r: &CompiledRiver, x: f32, y: f32) -> (f32, f32) {
    let mut best_d2 = f32::INFINITY;
    let mut best_u = 0.0f32;
    for seg in &r.segs {
        let px = x - seg.ax;
        let py = y - seg.ay;
        let t = ((px * seg.dx + py * seg.dy) / seg.len_sq).clamp(0.0, 1.0);
        let rx = px - seg.dx * t;
        let ry = py - seg.dy * t;
        let d2 = rx * rx + ry * ry;
        if d2 < best_d2 {
            best_d2 = d2;
            best_u = seg.u0 + (seg.u1 - seg.u0) * t;
        }
    }
    (best_d2.sqrt(), best_u)
}

/// Rounds everything that stands out (peaks, crests, ribs) with a bell of `radius` metres. Heights are
/// only ever lowered, so valleys, gullies and the river bed stay where they were drawn.
fn round_off(rows: &mut [(Vec<f32>, Vec<f32>)], cell: [f32; 2], radius: f32) {
    let bell = |step: f32| -> Vec<f32> {
        let sigma = (radius * 0.5 / step.max(1e-3)).max(1e-3);
        let reach = (sigma * 3.0).ceil() as i32;
        let raw: Vec<f32> =
            (-reach..=reach).map(|i| (-0.5 * (i as f32 / sigma).powi(2)).exp()).collect();
        let sum: f32 = raw.iter().sum();
        raw.into_iter().map(|v| v / sum).collect()
    };
    let (across, along) = (bell(cell[0]), bell(cell[1]));
    let at = |i: usize, k: usize, half: usize, len: usize| (i + k).saturating_sub(half).min(len - 1);
    let wide: Vec<Vec<f32>> = rows
        .par_iter()
        .map(|(z, _)| {
            let half = across.len() / 2;
            (0..z.len())
                .map(|x| across.iter().enumerate().map(|(k, v)| v * z[at(x, k, half, z.len())]).sum())
                .collect()
        })
        .collect();
    let half = along.len() / 2;
    rows.par_iter_mut().enumerate().for_each(|(y, (z, _))| {
        for (x, z) in z.iter_mut().enumerate() {
            let mean: f32 =
                along.iter().enumerate().map(|(k, v)| v * wide[at(y, k, half, wide.len())][x]).sum();
            *z = z.min(mean);
        }
    });
}

/// Evaluates a `LayerSpec::Ridges` layer onto `grid` (parallelized across rows).
#[allow(clippy::too_many_arguments)]
pub fn apply_ridges_layer(
    grid: &mut HeightGrid,
    crests: &[RidgeCrest],
    river: Option<&RidgeRiver>,
    valley_height: f32,
    slope_degrees: f32,
    concavity: f32,
    spur_strength: f32,
    spur_spacing: f32,
    sharpness: f32,
    skyline_relief: f32,
    warp: f32,
    soften: f32,
    blend: BlendMode,
    seed: u32,
) {
    let compiled_crests: Vec<CompiledCrest> = crests
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            compile_crest(
                c,
                valley_height,
                slope_degrees,
                concavity,
                spur_strength,
                sharpness,
                skyline_relief,
                seed.wrapping_add((i as u32).wrapping_mul(1993)),
            )
        })
        .collect();
    if compiled_crests.is_empty() {
        return;
    }
    let compiled_river = river.and_then(compile_river);
    let spacing = spur_spacing.max(10.0);
    let w = grid.width;
    let h = grid.height;
    let bounds = grid.bounds;
    let bw = bounds[2] - bounds[0];
    let bh = bounds[3] - bounds[1];

    // Evaluate all rows in parallel.
    let mut rows: Vec<(Vec<f32>, Vec<f32>)> = (0..h)
        .into_par_iter()
        .map(|iy| {
            let y = bounds[1] + (iy as f32 / (h - 1).max(1) as f32) * bh;
            let mut z_row = vec![valley_height; w];
            let mut wet_row = vec![0.0f32; w];

            for ix in 0..w {
                let x = bounds[0] + (ix as f32 / (w - 1).max(1) as f32) * bw;

                // Gentle organic coordinate warp for non-uniform geological rib spacing.
                let wx = if warp > 0.01 {
                    perlin2(x / (spacing * 2.2), y / (spacing * 2.2), seed + 13) * warp
                } else {
                    0.0
                };
                let wy = if warp > 0.01 {
                    perlin2(x / (spacing * 2.2) + 5.7, y / (spacing * 2.2) - 3.9, seed + 29) * warp
                } else {
                    0.0
                };

                let mut best_h = 0.0f32;
                let mut gully_wet = 0.0f32;

                for c in &compiled_crests {
                    // Generous AABB padding so protruding buttress toes are NEVER clipped at a box edge!
                    let pad = c.max_reach * 1.90 + warp * 2.5;
                    if x < c.min_x - pad
                        || x > c.max_x + pad
                        || y < c.min_y - pad
                        || y > c.max_y + pad
                    {
                        continue;
                    }
                    let (dist_d, crest_z, arc_s, side, span_u) = closest_on_crest(c, x, y);
                    let base_h_above = (crest_z - valley_height).max(0.0);
                    if base_h_above <= 0.01 {
                        continue;
                    }
                    let base_reach = c
                        .width_override
                        .unwrap_or_else(|| (base_h_above / c.tan_slope) * (0.95 + 0.55 * c.concavity))
                        .max(20.0);
                    if dist_d >= base_reach * 1.65 {
                        continue;
                    }

                    // Organic along-crest phase (non-uniform rib widths + natural downhill slant).
                    let jitter_crest =
                        perlin2(arc_s / (spacing * 1.9), (c.seed & 255) as f32 * 0.37, c.seed + 17)
                            * 0.55;
                    let u_crest = arc_s / spacing + jitter_crest;
                    let rib_at_crest = sharp_rib(u_crest);

                    // Uneven skyline peaks & deep V-saddles BETWEEN drawn control points:
                    // - Pinned cleanly to 0 at every drawn control point (preserving exact anchors!)
                    // - Phase-locked to `rib_at_crest` so every major skyline peak launches a major
                    //   sharp rib directly down to the water, and every V-saddle launches a V-gully!
                    let mut h_above = base_h_above;
                    if c.skyline_relief > 1e-3 {
                        let pin = (span_u * std::f32::consts::PI).sin().clamp(0.0, 1.0).powf(0.55);
                        let peak_macro =
                            perlin2(arc_s / (spacing * 2.7), 1.37, c.seed + 41); // -1..1 uneven heights
                        let peak_shape = 0.68 * (rib_at_crest - 0.38) + 0.55 * peak_macro;
                        let delta_z = base_h_above * c.skyline_relief * pin * peak_shape;
                        h_above = (base_h_above + delta_z).max(base_h_above * 0.25);
                    }

                    // SCULPTURAL TWO-FACED FORKING RIBS (8-15 per slope, 12-20% of slope height):
                    // Each rib has a razor triangular spine (`sharp_rib`), so raking light cleanly
                    // splits it into a bright lit facet and a dark shadow facet. As it runs downhill,
                    // each primary spine splits in a Y-fork (`max(sharp_rib(u - sep), sharp_rib(u + sep))`)
                    // carving a crisp fresh V-gully between the diverging prongs down to the water!
                    let mut reach = base_reach;
                    let mut rib_height_add = 0.0f32;
                    let mut local_gully = 0.0f32;
                    let t_approx = (dist_d / base_reach).clamp(0.0, 1.5);

                    if c.spur_strength > 1e-3 {
                        let bend = perlin2(
                            u_crest * 0.48,
                            dist_d / (spacing * 2.6),
                            c.seed + 71,
                        ) * 0.42
                            + (wx * 0.45 + wy * 0.25) / spacing;
                        let u_down = u_crest + side * (dist_d / spacing) * 0.16 + bend;

                        // Per-rib variation in fork height & width so no two ribs look identical.
                        let fork_var = 0.70
                            + 0.60 * (0.5 + 0.5 * perlin2(u_crest * 0.85, 4.1, c.seed + 113));
                        let fork_sep = 0.24 * smoothstep(0.14, 0.72, t_approx) * fork_var;

                        // Primary Y-forking sharp gable rib: 1 spine near crest -> 2 diverging spines downhill!
                        let rib_primary =
                            sharp_rib(u_down - fork_sep).max(sharp_rib(u_down + fork_sep));

                        // Secondary finer prongs branching off in the lower half of the slope.
                        let sec_env = smoothstep(0.32, 0.78, t_approx);
                        let u_sub = u_down * 2.0 + 0.35 * side * t_approx;
                        let rib_sub = sharp_rib(u_sub);

                        // Asymmetric strength modulation per rib so major buttresses dominate minor ones.
                        let rib_amp_var = 0.72
                            + 0.56 * (0.5 + 0.5 * perlin2(u_crest * 0.55, 9.7, c.seed + 157));
                        let rib_comb = (rib_primary * (1.0 - 0.26 * sec_env)
                            + rib_sub * (0.34 * sec_env))
                            * rib_amp_var;

                        // Primary ribs physically jut out along the valley foot as sharp triangular spurs!
                        reach = base_reach * (1.0 + 0.38 * c.spur_strength * (rib_primary - 0.40));
                        if dist_d >= reach {
                            continue;
                        }
                        let t_r = (dist_d / reach).clamp(0.0, 1.0);
                        // Ribs begin right below the sharp crest edge and sweep all the way down to the foot.
                        let rib_env =
                            smoothstep(0.0, 0.08, t_r) * (1.0 - smoothstep(0.84, 1.0, t_r));
                        // 14-20% of slope height as real bold sculpted relief!
                        rib_height_add =
                            h_above * (0.24 * c.spur_strength) * (rib_comb - 0.42) * rib_env;
                        local_gully = (0.45 - rib_primary).max(0.0) * rib_env;
                    } else if dist_d >= reach {
                        continue;
                    }

                    let t = (dist_d / reach).clamp(0.0, 1.0);
                    // SHARP ARÊTE EDGE: `sharpness >= 0.96` gives `bevel == 0.0` (true razor V-edge
                    // where the two slopes meet!). Straight/taut planar face across the upper half,
                    // sweeping concave ONLY toward the foot (`t > 0.38`).
                    let bevel = if c.sharpness >= 0.96 {
                        0.0
                    } else {
                        (1.0 - c.sharpness).powi(2) * 0.04
                    };
                    let t_eff = if bevel > 0.0 {
                        ((t * t + bevel * bevel).sqrt() - bevel).clamp(0.0, 1.0)
                    } else {
                        t
                    };
                    let lin = 1.0 - t_eff;
                    let foot = lin.powf(c.concavity);
                    let foot_blend = smoothstep(0.36, 0.96, t_eff);
                    let profile = lin * (1.0 - foot_blend) + foot * foot_blend;

                    let h_k = (h_above * profile + rib_height_add * (0.25 + 0.75 * lin)).max(0.0);
                    // Crisp overlapping plane join (tight `k = 0.35 m` keeps receding silhouettes razor-sharp!).
                    if h_k > best_h {
                        gully_wet = local_gully;
                    }
                    best_h = smax(best_h, h_k, 0.35);
                }

                let mut z_final = valley_height + best_h;
                let mut wet_final = gully_wet * 0.65;

                // Optional valley river: smoothly sweep flanks down to the exact winding riverbank
                // and carve ONE continuous channel (zero puddles anywhere on land!).
                if let Some(ref r) = compiled_river {
                    let max_r = r.near_width.max(r.far_width) * 0.5 + r.bank * 1.6;
                    if x >= r.min_x - max_r
                        && x <= r.max_x + max_r
                        && y >= r.min_y - max_r
                        && y <= r.max_y + max_r
                    {
                        let (dr, ur) = closest_on_river(r, x, y);
                        let half_w = 0.5 * (r.near_width + (r.far_width - r.near_width) * ur);
                        let outer = half_w + r.bank;
                        if dr < outer {
                            if dr <= half_w {
                                let ch_t = 1.0 - (dr / half_w.max(0.5)).powi(2);
                                z_final = r.height - r.depth * ch_t.clamp(0.0, 1.0);
                                wet_final = 1.0;
                            } else {
                                let bank_t = smoothstep(half_w, outer, dr).powf(1.18);
                                let above_river = (z_final - r.height).max(0.0);
                                z_final = r.height + above_river * bank_t;
                                wet_final = wet_final.max(1.0 - bank_t);
                            }
                        }
                    }
                }

                z_row[ix] = z_final;
                wet_row[ix] = wet_final.clamp(0.0, 1.0);
            }
            (z_row, wet_row)
        })
        .collect();
    if soften > 0.0 {
        round_off(&mut rows, [bw / (w - 1).max(1) as f32, bh / (h - 1).max(1) as f32], soften);
    }

    for (iy, (z_row, wet_row)) in rows.into_iter().enumerate() {
        let base = iy * w;
        for ix in 0..w {
            let idx = base + ix;
            let cur = grid.z[idx];
            let val = z_row[ix];
            grid.z[idx] = match blend {
                BlendMode::Replace => val,
                BlendMode::Add => cur + val,
                BlendMode::Sub => cur - val,
                BlendMode::Mul => cur * val,
                BlendMode::Max => cur.max(val),
                BlendMode::Min => cur.min(val),
            };
            grid.wetness[idx] = grid.wetness[idx].max(wet_row[ix]);
        }
    }
}
