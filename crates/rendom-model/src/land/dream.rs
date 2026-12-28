//! Stylised geomorphological & non-Euclidean terrain formulas for `rendom model land`.
//!
//! Written fresh from geomorphology and graphics papers (zero foreign code copied):
//! - Stream-power tectonic uplift vs. fluvial incision (Cordonnier et al. 2016)
//! - Changed gravity (scaled 1/3g..3g, tilted/sideways, radial vortex, upward-bending world)
//! - Directional sun / insolation weathering (aspect + horizon shadow differential talus)
//! - Differential lithology / hard caprock over soft strata (Beneš & Forsbach 2001 / Paris 2019)
//! - Karst fracture dissolution towers, sinkholes & travertine terrace pools (Paris et al. 2021)
//! - Glacial U-valleys, cirques & pyramidal horns
//! - Aeolian Werner-style saltation star dunes, yardangs & frozen stone waves (Werner 1995)
//! - Additive growth: DLA dendritic mountain ridges, Gray-Scott reaction-diffusion plateaus,
//!   logarithmic spiral ridges, and faceted crystal spires.
//!
//! Every algorithm is strictly deterministic for a given `(seed, grid)` across thread counts.

use crate::land::height::{HeightGrid, hash2, multi_noise, perlin2, smoothstep};
use crate::land::spec::{AeolianMode, BlendMode, GravityMode, GrowthKind, NoiseMode};
use rayon::prelude::*;
use rendom_core::math::Vec3;

#[inline]
fn blend_val(cur: f32, val: f32, mode: BlendMode) -> f32 {
    match mode {
        BlendMode::Add => cur + val,
        BlendMode::Sub => cur - val,
        BlendMode::Mul => cur * val,
        BlendMode::Max => cur.max(val),
        BlendMode::Min => cur.min(val),
        BlendMode::Replace => val,
    }
}

/// Deterministic xorshift32 PRNG for DLA walkers and seeded scatter.
struct Rng32(u32);

impl Rng32 {
    fn new(seed: u32) -> Self {
        Self(seed ^ 0x9E37_79B9)
    }
    #[inline]
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        if x == 0 {
            x = 0x6D2B_79F5;
        }
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }
    #[inline]
    fn next_f32(&mut self) -> f32 {
        (self.next_u32() as f32) * (1.0 / 4_294_967_296.0)
    }
}

// ---------------------------------------------------------------------------
// 1. Stream-Power Uplift vs. Rivers (Cordonnier et al. 2016)
// ---------------------------------------------------------------------------

/// Coupled tectonic uplift against fluvial stream-power incision (`U - K * A^m * S^n`)
/// using deterministic topological D8 steepest-descent drainage accumulation, hillslope
/// diffusion, and talus relaxation. Carves branching leaf-vein valleys and sharp divides.
#[allow(clippy::too_many_arguments)]
pub fn apply_uplift(
    grid: &mut HeightGrid,
    iterations: u32,
    uplift: f32,
    k_erode: f32,
    area_exp: f32,
    slope_exp: f32,
    diffusion: f32,
    talus_degrees: f32,
    gravity_scale: f32,
    ridge_bias: f32,
    keep_skyline: bool,
    seed: u32,
) {
    let w = grid.width;
    let h = grid.height;
    let n = w * h;
    if n == 0 || w < 4 || h < 4 || iterations == 0 {
        return;
    }

    let [cx, cy] = grid.cell_size();
    let cell_m = 0.5 * (cx + cy).max(0.25);
    let cell_area = cx.max(0.25) * cy.max(0.25);
    let g_scale = gravity_scale.clamp(0.15, 6.0);
    // Gravity modulates angle of repose: lower g sustains steeper spires, higher g slumps slopes.
    let base_tan = talus_degrees.clamp(8.0, 82.0).to_radians().tan();
    let eff_tan = (base_tan / g_scale.powf(0.65)).clamp(0.12, 8.0);

    // Precompute spatially varying tectonic uplift field U(x, y) anchored to world bounds.
    let bw = (grid.bounds[2] - grid.bounds[0]).max(1.0);
    let bh = (grid.bounds[3] - grid.bounds[1]).max(1.0);
    let span = bw.max(bh);
    let mut u_field = vec![uplift; n];
    let has_initial_relief = {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &z in &grid.z {
            lo = lo.min(z);
            hi = hi.max(z);
        }
        (hi - lo) > 0.5
    };
    let z_lo = grid.z.iter().copied().fold(f32::INFINITY, f32::min);
    let z_hi = grid.z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let z_span = (z_hi - z_lo).max(1.0);

    for iy in 0..h {
        let vy = iy as f32 / (h - 1) as f32;
        let y = grid.bounds[1] + vy * bh;
        // Border boundary tapers to 0 so rivers exit cleanly at world edges.
        let edge_y = smoothstep(0.0, 0.10, vy) * (1.0 - smoothstep(0.90, 1.0, vy));
        for ix in 0..w {
            let vx = ix as f32 / (w - 1) as f32;
            let x = grid.bounds[0] + vx * bw;
            let edge_x = smoothstep(0.0, 0.10, vx) * (1.0 - smoothstep(0.90, 1.0, vx));
            let i = iy * w + ix;
            let n_tect = 0.5
                + 0.5
                    * multi_noise(
                        x,
                        y,
                        NoiseMode::Fbm,
                        4,
                        span * 0.34,
                        0.5,
                        2.05,
                        span * 0.08,
                        span * 0.45,
                        seed + 13,
                    );
            let existing_bias = if has_initial_relief {
                ((grid.z[i] - z_lo) / z_span).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let mut u = uplift
                * edge_x
                * edge_y
                * ((1.0 - ridge_bias) + ridge_bias * (0.45 + 1.1 * (0.55 * n_tect + 0.45 * existing_bias)));
            // If a skyline constraint is present, bias uplift toward the drawn skyline envelope.
            if keep_skyline && grid.skyline_weight[i] > 1e-4 {
                let target_delta = (grid.skyline_pin[i] - grid.z[i]).max(0.0);
                u += (target_delta / (iterations.max(1) as f32)) * grid.skyline_weight[i];
            }
            // Respect calm masks if present (reduce uplift in calm zones).
            u *= 1.0 - 0.75 * grid.calm_mask[i];
            u_field[i] = u.max(0.0);
        }
    }

    // Seed small deterministic micro-perturbation if starting from an exact flat plane so drainage
    // immediately breaks symmetry into branching river networks.
    if !has_initial_relief {
        for iy in 1..h - 1 {
            for ix in 1..w - 1 {
                let i = iy * w + ix;
                let [x, y] = grid.world_xy(ix, iy);
                grid.z[i] += 0.35 * perlin2(x / (cell_m * 9.0), y / (cell_m * 9.0), seed + 71)
                    + 0.08 * hash2(ix as i32, iy as i32, seed + 107);
            }
        }
    }

    let ddiag = (cx * cx + cy * cy).sqrt().max(0.25);
    let offsets: [(isize, isize, f32); 8] = [
        (-1, 0, cx.max(0.25)),
        (1, 0, cx.max(0.25)),
        (0, -1, cy.max(0.25)),
        (0, 1, cy.max(0.25)),
        (-1, -1, ddiag),
        (1, -1, ddiag),
        (-1, 1, ddiag),
        (1, 1, ddiag),
    ];

    let mut order: Vec<usize> = (0..n).collect();
    let mut receiver = vec![usize::MAX; n];
    let mut recv_dist = vec![cell_m; n];
    let mut area = vec![cell_area; n];
    let mut next_z = vec![0.0f32; n];
    let dt = 1.0f32;
    let m_exp = area_exp.clamp(0.15, 1.0);
    let n_exp = slope_exp.clamp(0.5, 2.0);
    let k_eff = k_erode.max(0.0) * g_scale.powf(0.35);
    let diff_k = diffusion.clamp(0.0, 0.24);

    for _iter in 0..iterations {
        // 1. Find D8 steepest-descent receiver for every interior cell.
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if x == 0 || y == 0 || x + 1 == w || y + 1 == h {
                    receiver[i] = usize::MAX;
                    continue;
                }
                let zi = grid.z[i];
                let mut best_slope = 0.0f32;
                let mut best_r = usize::MAX;
                let mut best_d = cell_m;
                for &(ox, oy, dist) in &offsets {
                    let ni = ((y as isize + oy) as usize) * w + (x as isize + ox) as usize;
                    let dz = zi - grid.z[ni];
                    if dz > 0.0 {
                        let s = dz / dist;
                        if s > best_slope {
                            best_slope = s;
                            best_r = ni;
                            best_d = dist;
                        }
                    }
                }
                receiver[i] = best_r;
                recv_dist[i] = best_d;
            }
        }

        // 2. Deterministic topological sort (highest -> lowest, tie-break by index).
        order.sort_unstable_by(|&a, &b| grid.z[b].total_cmp(&grid.z[a]).then_with(|| a.cmp(&b)));

        // 3. Downstream drainage area accumulation A.
        area.fill(cell_area);
        for &i in &order {
            let r = receiver[i];
            if r != usize::MAX {
                area[r] += area[i];
            }
        }

        // 4. Implicit/semi-implicit stream power incision (Braun & Willett 2013 / Cordonnier 2016)
        // sweeping bottom-up (lowest -> highest) so updates are unconditionally stable!
        next_z.copy_from_slice(&grid.z);
        for &i in order.iter().rev() {
            let r = receiver[i];
            if r == usize::MAX {
                continue;
            }
            let z_r = next_z[r];
            let z_up = grid.z[i] + u_field[i] * dt;
            let a_pow = area[i].max(cell_area).powf(m_exp);
            let d = recv_dist[i];
            let c = k_eff * a_pow * dt / d;
            // For n == 1: exact implicit linear step z_new = (z_up + c * z_r) / (1 + c).
            // For general n: one damped Newton-style implicit update clamped above z_r.
            let z_new = if (n_exp - 1.0).abs() < 0.05 {
                (z_up + c * z_r) / (1.0 + c)
            } else {
                let s = ((z_up - z_r).max(0.0) / d).powf(n_exp - 1.0);
                let c_nl = c * s;
                (z_up + c_nl * z_r) / (1.0 + c_nl)
            };
            let clamped = z_new.max(z_r);
            let carved = (z_up - clamped).max(0.0);
            next_z[i] = clamped;
            grid.sediment[i] -= carved * 0.25;
        }

        // 5. Hillslope diffusion + gravity-scaled thermal talus clamping.
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let i = y * w + x;
                let hc = next_z[i];
                let avg = 0.25
                    * (next_z[i - 1] + next_z[i + 1] + next_z[i - w] + next_z[i + w]);
                let mut h_out = hc + diff_k * (avg - hc);
                // Soft thermal talus limit against 4 cardinal neighbours.
                let mut excess = 0.0f32;
                for &(ox, oy, dist) in &offsets[..4] {
                    let ni = ((y as isize + oy) as usize) * w + (x as isize + ox) as usize;
                    let diff = hc - next_z[ni];
                    let thresh = eff_tan * dist;
                    if diff > thresh {
                        excess = excess.max(diff - thresh);
                    }
                }
                if excess > 0.0 {
                    h_out -= 0.22 * excess;
                }
                // Respect skyline pin softly during uplift so ridges grow onto the silhouette.
                if keep_skyline && grid.skyline_weight[i] > 1e-4 {
                    let pin = grid.skyline_pin[i];
                    let w_pin = (grid.skyline_weight[i] * 0.35).clamp(0.0, 0.85);
                    h_out = h_out + (pin - h_out) * w_pin;
                }
                grid.z[i] = h_out;
            }
        }
    }

    // Record drainage area into wetness mask so valleys/veins read clearly in albedo & scatter.
    for i in 0..n {
        let log_a = (area[i] / cell_area).max(1.0).ln();
        grid.wetness[i] += log_a * 0.45;
    }
}

// ---------------------------------------------------------------------------
// 2. Changed Gravity (0.33g, 3g, Tilted/Sideways, Radial Vortex, Upward Bend)
// ---------------------------------------------------------------------------

/// Applies modified gravitational physics to the terrain heightfield:
/// - `scale < 1` (e.g. 0.33g): steeper angle of repose, tall sharpened blades and slender spires.
/// - `scale > 1` (e.g. 3.0g): shallow angle of repose, heavy slumped domes and broad scree skirts.
/// - `Tilted`: sideways gravity component leans peaks, talus fans, and gullies asymmetrically.
/// - `RadialIn` / `RadialOut`: gravity twists radially/tangentially around `center` like a vortex.
/// - `UpwardBend`: gentle basin pre-conditioning on heightfield (main 3D bend runs in `mesh.rs`).
#[allow(clippy::too_many_arguments)]
pub fn apply_gravity(
    grid: &mut HeightGrid,
    scale: f32,
    mode: GravityMode,
    direction_degrees: f32,
    tilt_degrees: f32,
    center: [f32; 2],
    swirl: f32,
    iterations: u32,
    talus_degrees: f32,
    strength: f32,
) {
    let w = grid.width;
    let h = grid.height;
    let n = w * h;
    if n == 0 || w < 3 || h < 3 || strength <= 1e-4 {
        return;
    }

    let [cx, cy] = grid.cell_size();
    let dx = cx.max(0.25);
    let dy = cy.max(0.25);
    let ddiag = (dx * dx + dy * dy).sqrt();
    let offsets: [(isize, isize, f32, f32, f32); 8] = [
        (-1, 0, dx, -1.0, 0.0),
        (1, 0, dx, 1.0, 0.0),
        (0, -1, dy, 0.0, -1.0),
        (0, 1, dy, 0.0, 1.0),
        (-1, -1, ddiag, -0.707_106_8, -0.707_106_8),
        (1, -1, ddiag, 0.707_106_8, -0.707_106_8),
        (-1, 1, ddiag, -0.707_106_8, 0.707_106_8),
        (1, 1, ddiag, 0.707_106_8, 0.707_106_8),
    ];

    let g = scale.clamp(0.15, 6.0);
    let base_tan = talus_degrees.clamp(8.0, 82.0).to_radians().tan();
    let eff_tan = (base_tan / g.powf(0.68)).clamp(0.10, 7.5);
    let str = strength.clamp(0.0, 2.0);

    // 1. Vertical relief & spire sharpening under changed g:
    // Under low gravity (0.33g), rock holds near-vertical soaring needles (8-10x taller than wide);
    // under high gravity (3g), overburden slumps mountains into low squat heavy domes.
    if (g - 1.0).abs() > 0.05 {
        let z_min = grid.z.iter().copied().fold(f32::INFINITY, f32::min);
        let z_max = grid.z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let span = (z_max - z_min).max(1e-3);
        let spire_exp = if g < 1.0 {
            (1.0 / g).powf(0.72).clamp(1.0, 2.8)
        } else {
            (1.0 / g).powf(0.45).clamp(0.45, 1.0)
        };
        let relief_gain = if g < 1.0 {
            (1.0 / g).powf(0.75).clamp(1.0, 3.2)
        } else {
            (1.0 / g).powf(0.62).clamp(0.28, 1.0)
        };
        for z in &mut grid.z {
            let u = ((*z - z_min) / span).clamp(0.0, 1.0);
            let shaped = u.powf(spire_exp) * span * relief_gain;
            let target = z_min + shaped;
            *z = *z + (target - *z) * (0.94 * str).clamp(0.0, 1.0);
        }
    }

    // 2. Lateral / radial coordinate shear for tilted or vortex gravity so peaks, ridges,
    // and valleys physically lean strongly into the altered gravity vector!
    match mode {
        GravityMode::Tilted => {
            let az = direction_degrees.to_radians();
            let dir = [az.cos(), az.sin()];
            let tan_tilt = tilt_degrees.clamp(-70.0, 70.0).to_radians().tan() * 0.92 * str;
            let z_min = grid.z.iter().copied().fold(f32::INFINITY, f32::min);
            let prev = grid.clone_z();
            let mut next = vec![0.0f32; n];
            // Iterative fixed-point advection so tall peaks lean strongly in `dir` while bases stay rooted.
            for iy in 0..h {
                for ix in 0..w {
                    let [x, y] = grid.world_xy(ix, iy);
                    let mut sx = x;
                    let mut sy = y;
                    for _ in 0..6 {
                        let zh = (sample_buf(&prev, w, h, grid.bounds, sx, sy) - z_min).max(0.0);
                        sx = x - dir[0] * zh * tan_tilt;
                        sy = y - dir[1] * zh * tan_tilt;
                    }
                    next[iy * w + ix] = sample_buf(&prev, w, h, grid.bounds, sx, sy);
                }
            }
            grid.z.copy_from_slice(&next);
        }
        GravityMode::RadialIn | GravityMode::RadialOut => {
            let sign = if mode == GravityMode::RadialIn { 1.0 } else { -1.0 };
            let z_min = grid.z.iter().copied().fold(f32::INFINITY, f32::min);
            let z_max = grid.z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let span = (z_max - z_min).max(1.0);
            let bw = (grid.bounds[2] - grid.bounds[0]).max(1.0);
            let prev = grid.clone_z();
            let mut next = vec![0.0f32; n];
            for iy in 0..h {
                for ix in 0..w {
                    let [x, y] = grid.world_xy(ix, iy);
                    let rx = x - center[0];
                    let ry = y - center[1];
                    let r = (rx * rx + ry * ry).sqrt().max(1e-3);
                    let r_norm = (r / (0.5 * bw)).clamp(0.0, 1.5);
                    let h_local = ((prev[iy * w + ix] - z_min) / span).clamp(0.0, 1.0);
                    // Twist angle increases with elevation & proximity so ridges spiral around center.
                    let angle = swirl * str * (0.35 + 0.95 * h_local) * (1.0 - smoothstep(0.9, 1.5, r_norm));
                    let ca = angle.cos();
                    let sa = angle.sin();
                    let tx = rx * ca - ry * sa;
                    let ty = rx * sa + ry * ca;
                    // Radial lean inward or outward proportional to elevation.
                    let lean = sign * 0.22 * str * (prev[iy * w + ix] - z_min) * smoothstep(0.05, 0.35, r_norm);
                    let sx = center[0] + tx - (tx / r) * lean;
                    let sy = center[1] + ty - (ty / r) * lean;
                    next[iy * w + ix] = sample_buf(&prev, w, h, grid.bounds, sx, sy);
                }
            }
            grid.z.copy_from_slice(&next);
        }
        GravityMode::Vertical | GravityMode::UpwardBend => {}
    }

    // 3. Directional gravity-aware thermal talus relaxation:
    // Effective slope threshold depends on the dot product between each neighbour edge and the
    // local horizontal gravity pull (so scree slides far down-pull and stands cliff-steep up-pull!).
    let az = direction_degrees.to_radians();
    let tilt_dir = [az.cos(), az.sin()];
    let tilt_tan = tilt_degrees.clamp(-65.0, 65.0).to_radians().tan();
    let rate = (0.32 * str).clamp(0.05, 0.48);
    let mut delta = vec![0.0f32; n];

    for _ in 0..iterations {
        delta.fill(0.0);
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let i = y * w + x;
                let hc = grid.z[i];
                let [wx, wy] = grid.world_xy(x, y);
                // Local horizontal gravity pull vector (dimensionless tan of lean angle).
                let pull = match mode {
                    GravityMode::Vertical | GravityMode::UpwardBend => [0.0, 0.0],
                    GravityMode::Tilted => [tilt_dir[0] * tilt_tan, tilt_dir[1] * tilt_tan],
                    GravityMode::RadialIn | GravityMode::RadialOut => {
                        let sgn = if mode == GravityMode::RadialIn { -1.0 } else { 1.0 };
                        let rx = wx - center[0];
                        let ry = wy - center[1];
                        let r = (rx * rx + ry * ry).sqrt().max(1e-3);
                        let ux = rx / r;
                        let uy = ry / r;
                        // Combine radial pull + tangential swirl.
                        [
                            (sgn * ux - swirl * uy) * tilt_tan.abs().max(0.35),
                            (sgn * uy + swirl * ux) * tilt_tan.abs().max(0.35),
                        ]
                    }
                };

                let mut excess = [0.0f32; 8];
                let mut sum_ex = 0.0f32;
                let mut max_ex = 0.0f32;
                for (k, &(ox, oy, dist, ux, uy)) in offsets.iter().enumerate() {
                    let ni = ((y as isize + oy) as usize) * w + (x as isize + ox) as usize;
                    let pull_along = pull[0] * ux + pull[1] * uy;
                    // Down-pull direction has lower stability threshold; up-pull holds steeper cliffs!
                    let local_tan = (eff_tan - pull_along * 0.65).clamp(0.08, 8.5);
                    let diff = hc - grid.z[ni];
                    let thresh = local_tan * dist;
                    if diff > thresh {
                        let ex = diff - thresh;
                        excess[k] = ex;
                        sum_ex += ex;
                        max_ex = max_ex.max(ex);
                    }
                }
                if sum_ex > 1e-6 {
                    let move_total = 0.5 * rate * max_ex;
                    delta[i] -= move_total;
                    for (k, &(ox, oy, _, _, _)) in offsets.iter().enumerate() {
                        if excess[k] > 0.0 {
                            let ni = ((y as isize + oy) as usize) * w + (x as isize + ox) as usize;
                            let share = move_total * (excess[k] / sum_ex);
                            delta[ni] += share;
                            grid.sediment[ni] += share;
                        }
                    }
                }
            }
        }
        for i in 0..n {
            grid.z[i] += delta[i];
        }
    }
}

/// Pure, crack-free 3D cylindrical upward-bend transformation for `GravityMode::UpwardBend`.
/// Maps forward distance `d = y - center_y > 0` smoothly onto an upward-curving world horizon
/// of curvature `k` (`1 / radius_m`), rotating surface normals so mountains stand perpendicular
/// to the rising sky-wall with zero cracks across quadtree tiles and rings.
#[inline]
pub fn bend_vertex_upward(
    place: Vec3,
    normal: Vec3,
    center: [f32; 2],
    curvature: f32,
) -> (Vec3, Vec3) {
    let k = curvature.abs();
    if k <= 1e-7 {
        return (place, normal);
    }
    let d = place[1] - center[1];
    if d <= 0.0 {
        return (place, normal);
    }
    // Smooth quadratic onset over first 30 m so foreground camera footing stays strictly level.
    let ramp = smoothstep(0.0, 45.0, d);
    let theta = (d * k * (0.2 + 0.8 * ramp)).min(1.42);
    let r = 1.0 / k;
    let sin_t = theta.sin();
    let cos_t = theta.cos();
    let z = place[2];
    let y_new = center[1] + (r - z) * sin_t;
    let z_new = r * (1.0 - cos_t) + z * cos_t;

    let ny = normal[1] * cos_t - normal[2] * sin_t;
    let nz = normal[1] * sin_t + normal[2] * cos_t;
    let len = (normal[0] * normal[0] + ny * ny + nz * nz).sqrt().max(1e-6);
    ([place[0], y_new, z_new], [normal[0] / len, ny / len, nz / len])
}

// ---------------------------------------------------------------------------
// 3. Directional Sun / Insolation Weathering
// ---------------------------------------------------------------------------

/// Computes direct solar irradiance (normal dot sun * horizon-shadow visibility) and applies
/// asymmetric freeze-thaw / insolation weathering:
/// - Sunlit faces slump into gentler weathered talus slopes and lose jagged peaks.
/// - Shaded faces remain locked by frost, keeping crisp steep crags, arêtes, and snowpack.
/// Writes normalized `[0, 1]` irradiance into `grid.sun_exposure` for texture baking.
#[allow(clippy::too_many_arguments)]
pub fn apply_sun_weather(
    grid: &mut HeightGrid,
    sun_azimuth_degrees: f32,
    sun_elevation_degrees: f32,
    iterations: u32,
    lit_talus_degrees: f32,
    shade_talus_degrees: f32,
    melt_depth: f32,
    shade_crispness: f32,
) {
    let w = grid.width;
    let h = grid.height;
    let n = w * h;
    if n == 0 || w < 3 || h < 3 {
        return;
    }

    let [cx, cy] = grid.cell_size();
    let dx = cx.max(0.25);
    let dy = cy.max(0.25);
    let ddiag = (dx * dx + dy * dy).sqrt();
    let az = sun_azimuth_degrees.to_radians();
    let el = sun_elevation_degrees.clamp(4.0, 85.0).to_radians();
    let sun_xy = [az.cos(), az.sin()];
    let sun_dir = [sun_xy[0] * el.cos(), sun_xy[1] * el.cos(), el.sin()];
    let tan_el = el.tan();

    let tan_lit = lit_talus_degrees.clamp(8.0, 70.0).to_radians().tan();
    let tan_shade = shade_talus_degrees.clamp(15.0, 84.0).to_radians().tan();
    let offsets: [(isize, isize, f32); 8] = [
        (-1, 0, dx),
        (1, 0, dx),
        (0, -1, dy),
        (0, 1, dy),
        (-1, -1, ddiag),
        (1, -1, ddiag),
        (-1, 1, ddiag),
        (1, 1, ddiag),
    ];

    let compute_insolation = |z: &[f32], out_sun: &mut [f32]| {
        out_sun
            .par_chunks_mut(w)
            .enumerate()
            .for_each(|(y, row)| {
                let ym = y.saturating_sub(1);
                let yp = (y + 1).min(h - 1);
                for (x, cell) in row.iter_mut().enumerate() {
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(w - 1);
                    let gx = (z[y * w + xp] - z[y * w + xm]) / (((xp - xm).max(1) as f32) * dx);
                    let gy = (z[yp * w + x] - z[ym * w + x]) / (((yp - ym).max(1) as f32) * dy);
                    let inv = 1.0 / (gx * gx + gy * gy + 1.0).sqrt();
                    let nrm = [-gx * inv, -gy * inv, inv];
                    let ndotl = (nrm[0] * sun_dir[0] + nrm[1] * sun_dir[1] + nrm[2] * sun_dir[2])
                        .max(0.0);

                    // Horizon-shadow march toward the sun (12 logarithmic steps).
                    let z0 = z[y * w + x];
                    let mut vis = 1.0f32;
                    let mut dist_cells = 1.5f32;
                    for _ in 0..12 {
                        let sx = x as f32 + sun_xy[0] * dist_cells;
                        let sy = y as f32 + sun_xy[1] * dist_cells;
                        if sx < 0.0 || sy < 0.0 || sx >= (w - 1) as f32 || sy >= (h - 1) as f32 {
                            break;
                        }
                        let ix = sx.round() as usize;
                        let iy = sy.round() as usize;
                        let dz = z[iy * w + ix] - z0;
                        let dist_m = dist_cells * 0.5 * (dx + dy);
                        if dz > dist_m * tan_el {
                            vis = 0.0;
                            break;
                        }
                        dist_cells *= 1.45;
                    }
                    // Smooth direct + subtle sky diffuse bias so lit vs shaded reads cleanly.
                    *cell = (ndotl * (0.12 + 0.88 * vis)).clamp(0.0, 1.0);
                }
            });
    };

    let mut sun = vec![0.5f32; n];
    let mut delta = vec![0.0f32; n];
    let rate = (0.36 * melt_depth.clamp(0.1, 1.5)).clamp(0.06, 0.46);

    for step in 0..iterations {
        if step % 5 == 0 {
            compute_insolation(&grid.z, &mut sun);
        }
        delta.fill(0.0);
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let i = y * w + x;
                let s = sun[i];
                // Sunlit faces (high s) relax to gentle talus; shaded faces (low s) lock steep!
                let local_tan = tan_shade + (tan_lit - tan_shade) * smoothstep(0.18, 0.72, s);
                let hc = grid.z[i];
                let mut excess = [0.0f32; 8];
                let mut sum_ex = 0.0f32;
                let mut max_ex = 0.0f32;
                for (k, &(ox, oy, dist)) in offsets.iter().enumerate() {
                    let ni = ((y as isize + oy) as usize) * w + (x as isize + ox) as usize;
                    let diff = hc - grid.z[ni];
                    let thresh = local_tan * dist;
                    if diff > thresh {
                        let ex = diff - thresh;
                        excess[k] = ex;
                        sum_ex += ex;
                        max_ex = max_ex.max(ex);
                    }
                }
                if sum_ex > 1e-6 {
                    let move_total = 0.5 * rate * max_ex;
                    delta[i] -= move_total;
                    for (k, &(ox, oy, _)) in offsets.iter().enumerate() {
                        if excess[k] > 0.0 {
                            let ni = ((y as isize + oy) as usize) * w + (x as isize + ox) as usize;
                            let share = move_total * (excess[k] / sum_ex);
                            delta[ni] += share;
                            grid.sediment[ni] += share * s;
                        }
                    }
                }
                // Extra gentle rounding on strongly sunlit convexities; crispness preserved in shade.
                if s > 0.55 {
                    let lap = 0.25 * (grid.z[i - 1] + grid.z[i + 1] + grid.z[i - w] + grid.z[i + w]) - hc;
                    delta[i] += lap * 0.06 * (s - 0.55) * melt_depth;
                }
            }
        }
        for i in 0..n {
            grid.z[i] += delta[i];
        }
    }

    // Recompute final insolation mask and accentuate frost-shattered shaded crags slightly.
    compute_insolation(&grid.z, &mut sun);
    if shade_crispness > 1e-3 {
        let prev = grid.clone_z();
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let i = y * w + x;
                let shade = 1.0 - smoothstep(0.15, 0.55, sun[i]);
                if shade > 0.05 {
                    let avg = 0.25 * (prev[i - 1] + prev[i + 1] + prev[i - w] + prev[i + w]);
                    let ridge_curv = (prev[i] - avg).max(0.0);
                    grid.z[i] += ridge_curv * shade * shade_crispness * 0.65;
                }
            }
        }
        compute_insolation(&grid.z, &mut sun);
    }

    grid.sun_exposure.copy_from_slice(&sun);
    grid.has_sun_mask = true;
}

// ---------------------------------------------------------------------------
// 4. Hard Cap over Soft Strata / Differential Lithology
// ---------------------------------------------------------------------------

/// Models alternating hard resistant caprock bands over soft erodible shales:
/// soft beds recede rapidly while hard cap bands form crisp flat mesa tops, overhanging-look
/// cliff benches, and fluted pedestal talus slopes.
#[allow(clippy::too_many_arguments)]
pub fn apply_strata(
    grid: &mut HeightGrid,
    band_height: f32,
    cap_ratio: f32,
    undercut: f32,
    warp: f32,
    dip_xy: [f32; 2],
    iterations: u32,
    seed: u32,
) {
    let w = grid.width;
    let h = grid.height;
    let n = w * h;
    if n == 0 || w < 3 || h < 3 || iterations == 0 {
        return;
    }

    let bh = band_height.max(1.0);
    let cap = cap_ratio.clamp(0.1, 0.75);
    let u_str = undercut.clamp(0.0, 1.5);
    let [cx, cy] = grid.cell_size();
    let dx = cx.max(0.25);
    let dy = cy.max(0.25);

    // Precompute geological bedding warp field W(x, y).
    let mut warp_field = vec![0.0f32; n];
    for iy in 0..h {
        for ix in 0..w {
            let [x, y] = grid.world_xy(ix, iy);
            warp_field[iy * w + ix] =
                x * dip_xy[0] + y * dip_xy[1] + perlin2(x / (bh * 12.0), y / (bh * 12.0), seed + 31) * warp;
        }
    }

    let mut next = vec![0.0f32; n];
    for _ in 0..iterations {
        next.copy_from_slice(&grid.z);
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let i = y * w + x;
                let z = grid.z[i];
                let gx = (grid.z[i + 1] - grid.z[i - 1]) / (2.0 * dx);
                let gy = (grid.z[i + w] - grid.z[i - w]) / (2.0 * dy);
                let slope = (gx * gx + gy * gy).sqrt();
                let phase = ((z + warp_field[i]) / bh).rem_euclid(1.0);
                // Hard cap sits at top `[1 - cap, 1)` of each stratigraphic cycle; soft bed below.
                let hardness = smoothstep(1.0 - cap - 0.08, 1.0 - cap + 0.06, phase);
                // Soft beds erode fastest on steep flanks (retreating inward under the caprock);
                // hard caprock resists erosion and flattens toward its crisp table top.
                let avg = 0.25 * (grid.z[i - 1] + grid.z[i + 1] + grid.z[i - w] + grid.z[i + w]);
                let soft_retreat = (1.0 - hardness) * u_str * (slope / (1.0 + slope)) * 0.28 * bh / (iterations as f32).max(4.0) * 6.0;
                // Snap hard caprock slightly upward toward the flat top of its bedding band.
                let band_top = (((z + warp_field[i]) / bh).floor() + 1.0) * bh - warp_field[i];
                let cap_flatten = hardness * (1.0 - smoothstep(0.35, 1.1, slope)) * (band_top - z) * 0.14;
                let smooth_soft = (1.0 - hardness) * 0.12 * (avg - z);
                next[i] = z - soft_retreat + cap_flatten + smooth_soft;
            }
        }
        grid.z.copy_from_slice(&next);
    }
}

// ---------------------------------------------------------------------------
// 5. Karst Dissolution Towers, Sinkholes & Travertine Terrace Pools
// ---------------------------------------------------------------------------

/// Carves vertical-walled limestone karst towers (fenglin) along conjugate fracture joints,
/// dissolves circular doline sinkholes, and precipitates stepped travertine rim pools
/// at lower elevations.
#[allow(clippy::too_many_arguments)]
pub fn apply_karst(
    grid: &mut HeightGrid,
    tower_spacing: f32,
    tower_height: f32,
    dissolution: f32,
    sinkholes: u32,
    pool_step: f32,
    pool_level: f32,
    rim_height: f32,
    blend: BlendMode,
    seed: u32,
) {
    let w = grid.width;
    let h = grid.height;
    let sp = tower_spacing.max(6.0);
    let diss = dissolution.clamp(0.1, 1.0);
    let bw = grid.bounds[2] - grid.bounds[0];
    let bh = grid.bounds[3] - grid.bounds[1];

    // Generate deterministic sinkhole centres inside the central 70% of the domain.
    let mut rng = Rng32::new(seed.wrapping_add(419));
    let mut holes: Vec<[f32; 4]> = Vec::with_capacity(sinkholes as usize);
    for _ in 0..sinkholes {
        let sx = grid.bounds[0] + (0.15 + 0.70 * rng.next_f32()) * bw;
        let sy = grid.bounds[1] + (0.15 + 0.70 * rng.next_f32()) * bh;
        let sr = sp * (0.35 + 0.55 * rng.next_f32());
        let sd = tower_height * (0.18 + 0.22 * rng.next_f32());
        holes.push([sx, sy, sr, sd]);
    }

    let bounds = grid.bounds;
    let mut wet_add = vec![0.0f32; w * h];
    let rows: Vec<(Vec<f32>, Vec<f32>)> = (0..h)
        .into_par_iter()
        .map(|iy| {
            let v = iy as f32 / (h - 1).max(1) as f32;
            let y = bounds[1] + v * (bounds[3] - bounds[1]);
            let mut z_row = vec![0.0f32; w];
            let mut w_row = vec![0.0f32; w];
            for ix in 0..w {
                let u = ix as f32 / (w - 1).max(1) as f32;
                let x = bounds[0] + u * (bounds[2] - bounds[0]);

                // Domain-warped Voronoi fracture network: joints dissolve deep vertical corridors,
                // leaving steep domed karst limestone towers between fractures.
                let wx = x + perlin2(x / (sp * 1.4), y / (sp * 1.4), seed + 7) * sp * 0.35;
                let wy = y + perlin2(x / (sp * 1.4) + 11.3, y / (sp * 1.4) - 6.7, seed + 23) * sp * 0.35;
                let gx = (wx / sp).floor() as i32;
                let gy = (wy / sp).floor() as i32;
                let mut f1 = f32::INFINITY;
                let mut f2 = f32::INFINITY;
                let mut best_cell_h = 0.5f32;
                for oy in -1..=1 {
                    for ox in -1..=1 {
                        let cx_i = gx + ox;
                        let cy_i = gy + oy;
                        let px = (cx_i as f32 + 0.18 + 0.64 * hash2(cx_i, cy_i, seed + 101)) * sp;
                        let py = (cy_i as f32 + 0.18 + 0.64 * hash2(cx_i, cy_i, seed + 211)) * sp;
                        let d = ((wx - px).powi(2) + (wy - py).powi(2)).sqrt() / sp;
                        if d < f1 {
                            f2 = f1;
                            f1 = d;
                            best_cell_h = hash2(cx_i, cy_i, seed + 307);
                        } else if d < f2 {
                            f2 = d;
                        }
                    }
                }
                // Distance from Voronoi fracture border (`f2 - f1 == 0` on dissolved canyon joint).
                let joint_dist = (f2 - f1).max(0.0);
                let corridor = 0.08 + 0.24 * diss;
                // Steep vertical tower walls with rounded bevelled limestone crowns.
                let tower_mask = smoothstep(corridor, corridor + 0.18 * (1.2 - 0.6 * diss), joint_dist);
                let crown = (1.0 - (f1 * 1.15).powi(2)).clamp(0.0, 1.0).powf(0.45);
                // Sparse forest of towers: some cells fully dissolved into open pool basins!
                let survival = smoothstep(0.22 + 0.25 * diss, 0.55 + 0.20 * diss, best_cell_h);
                let fluting = 0.92
                    + 0.08
                        * perlin2(x / (sp * 0.22), y / (sp * 0.22), seed + 401);
                let mut z_val = tower_height * (0.45 + 0.75 * best_cell_h) * survival * tower_mask * (0.72 + 0.28 * crown) * fluting;

                // Carve circular doline sinkholes with steep funnel walls.
                for hole in &holes {
                    let d = ((x - hole[0]).powi(2) + (y - hole[1]).powi(2)).sqrt();
                    if d < hole[2] * 1.4 {
                        let funnel = 1.0 - smoothstep(hole[2] * 0.35, hole[2] * 1.25, d);
                        z_val -= hole[3] * funnel;
                        w_row[ix] += funnel * 0.8;
                    }
                }

                // Stepped calcified travertine terrace pools where elevation sits below `pool_level`.
                if pool_step > 0.1 && z_val < pool_level {
                    let base_slope = pool_level
                        * (0.15
                            + 0.45 * (0.5 + 0.5 * perlin2(x / (sp * 2.2), y / (sp * 2.2), seed + 509))
                            + 0.25 * (1.0 - v));
                    let raw = z_val.max(base_slope * (1.0 - survival * tower_mask));
                    let p_warp = perlin2(x / (sp * 0.55), y / (sp * 0.55), seed + 607) * pool_step * 0.65;
                    let q = (raw + p_warp) / pool_step;
                    let step_idx = q.floor();
                    let frac = q - step_idx;
                    // Flat mirror pool basin for `frac in [0, 0.82]`, crisp raised calcified travertine rim at `0.86`, then drop!
                    let rim = (-(frac - 0.85).powi(2) / 0.0045).exp() * rim_height;
                    let step_drop = smoothstep(0.86, 0.98, frac);
                    let terraced = (step_idx + step_drop) * pool_step + rim;
                    let pool_blend = 1.0 - smoothstep(pool_level * 0.65, pool_level, z_val);
                    z_val = z_val * (1.0 - pool_blend) + terraced * pool_blend;
                    // Interior of each pool is wet (high wetness mask -> glossy turquoise/mineral water!).
                    let in_pool = (1.0 - smoothstep(0.76, 0.85, frac)) * pool_blend;
                    w_row[ix] += in_pool * 1.4;
                }

                z_row[ix] = z_val;
            }
            (z_row, w_row)
        })
        .collect();

    for (iy, (zr, wr)) in rows.into_iter().enumerate() {
        for ix in 0..w {
            let i = iy * w + ix;
            grid.z[i] = blend_val(grid.z[i], zr[ix], blend);
            wet_add[i] = wr[ix];
        }
    }
    for i in 0..w * h {
        grid.wetness[i] += wet_add[i];
    }
}

// ---------------------------------------------------------------------------
// 6. Glacial Erosion: U-Valleys, Cirques & Pyramidal Horns
// ---------------------------------------------------------------------------

/// Carves parabolic U-shaped glacial troughs along high-accumulation valleys, scoops cirque
/// amphitheatres near the snowline, and sharpens interfluve divides into alpine horns/arêtes.
pub fn apply_glacier(
    grid: &mut HeightGrid,
    iterations: u32,
    ice_depth: f32,
    u_width: f32,
    horn_sharpness: f32,
    snowline: f32,
) {
    let w = grid.width;
    let h = grid.height;
    let n = w * h;
    if n == 0 || w < 4 || h < 4 || iterations == 0 {
        return;
    }

    let [cx, cy] = grid.cell_size();
    let cell_m = 0.5 * (cx + cy).max(0.25);
    let u_rad = (u_width / cell_m).round().clamp(1.0, 8.0) as isize;
    let mut ice = vec![0.0f32; n];
    let mut ice_next = vec![0.0f32; n];
    let mut carved = vec![0.0f32; n];

    // Accumulate snow above snowline and flow viscous ice downhill along gradients.
    for _ in 0..iterations {
        for i in 0..n {
            let accum = smoothstep(snowline - 15.0, snowline + 35.0, grid.z[i]) * 0.45;
            let melt = (1.0 - smoothstep(snowline - 35.0, snowline, grid.z[i])) * 0.18;
            ice[i] = (ice[i] + accum - melt).clamp(0.0, ice_depth);
        }
        ice_next.copy_from_slice(&ice);
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let i = y * w + x;
                if ice[i] <= 1e-4 {
                    continue;
                }
                let s0 = grid.z[i] + ice[i];
                let mut total_drop = 0.0f32;
                let mut drops = [0.0f32; 4];
                let nbrs = [i - 1, i + 1, i - w, i + w];
                for (k, &ni) in nbrs.iter().enumerate() {
                    let d = (s0 - (grid.z[ni] + ice[ni])).max(0.0);
                    drops[k] = d;
                    total_drop += d;
                }
                if total_drop > 1e-5 {
                    let flux = (0.24 * ice[i]).min(0.45 * total_drop);
                    ice_next[i] -= flux;
                    for (k, &ni) in nbrs.iter().enumerate() {
                        ice_next[ni] += flux * (drops[k] / total_drop);
                    }
                    // Basal glacial abrasion proportional to ice thickness * surface slope.
                    let abrade = 0.018 * flux * (total_drop / cell_m).min(2.0);
                    carved[i] += abrade;
                }
            }
        }
        ice.copy_from_slice(&ice_next);
    }

    // Widen carved valley floor with a flat-bottomed parabolic kernel (U-shaped trough, not V-notch!)
    // while sharpening exposed ridges above snowline into horns and knife-edge arêtes.
    let mut u_carve = vec![0.0f32; n];
    for y in 0..h {
        for x in 0..w {
            let mut sum = 0.0f32;
            let mut wsum = 0.0f32;
            for oy in -u_rad..=u_rad {
                let ny = (y as isize + oy).clamp(0, (h - 1) as isize) as usize;
                for ox in -u_rad..=u_rad {
                    let nx = (x as isize + ox).clamp(0, (w - 1) as isize) as usize;
                    let r2 = (ox * ox + oy * oy) as f32 / ((u_rad * u_rad) as f32).max(1.0);
                    if r2 <= 1.0 {
                        // Parabolic cross-section weight `(1 - r^2)`.
                        let wt = 1.0 - r2;
                        sum += carved[ny * w + nx] * wt;
                        wsum += wt;
                    }
                }
            }
            u_carve[y * w + x] = if wsum > 0.0 { sum / wsum } else { 0.0 };
        }
    }

    let prev = grid.clone_z();
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let i = y * w + x;
            let z_after = prev[i] - u_carve[i] * 2.2;
            // Sharpen interfluves above snowline where ice does not sit deeply (horns & arêtes).
            let ridge_curv = (prev[i] - 0.25 * (prev[i - 1] + prev[i + 1] + prev[i - w] + prev[i + w])).max(0.0);
            let above_snow = smoothstep(snowline, snowline + 40.0, prev[i]);
            let horn = ridge_curv * above_snow * horn_sharpness * 1.4;
            grid.z[i] = z_after + horn;
            grid.wetness[i] += (u_carve[i] * 0.35).min(1.5);
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Aeolian Wind: Werner Saltation, Star Dunes, Yardangs & Stone Waves
// ---------------------------------------------------------------------------

/// Models wind-sculpted landforms:
/// - `StarDunes`: multi-directional shifting winds intersecting into towering radial star crests
///   refined with Werner-style cellular leeward avalanche relaxation.
/// - `Yardangs`: streamlined aerodynamic rock fins carved parallel to fierce prevailing wind.
/// - `StoneWaves`: petrified asymmetric breaking wind-waves with sharp sweeping crests.
#[allow(clippy::too_many_arguments)]
pub fn apply_aeolian(
    grid: &mut HeightGrid,
    mode: AeolianMode,
    wind_degrees: f32,
    secondary_wind_degrees: f32,
    height: f32,
    wavelength: f32,
    sharpness: f32,
    iterations: u32,
    blend: BlendMode,
    seed: u32,
) {
    let w = grid.width;
    let h = grid.height;
    let bounds = grid.bounds;
    let wl = wavelength.max(8.0);
    let sharp = sharpness.clamp(0.1, 1.0);
    let w1 = wind_degrees.to_radians();
    let d1 = [w1.cos(), w1.sin()];
    let w2 = secondary_wind_degrees.to_radians();
    let d2 = [w2.cos(), w2.sin()];
    let w3 = (0.5 * (wind_degrees + secondary_wind_degrees) + 95.0).to_radians();
    let d3 = [w3.cos(), w3.sin()];

    let rows: Vec<Vec<f32>> = (0..h)
        .into_par_iter()
        .map(|iy| {
            let v = iy as f32 / (h - 1).max(1) as f32;
            let y = bounds[1] + v * (bounds[3] - bounds[1]);
            let mut row = vec![0.0f32; w];
            for ix in 0..w {
                let u = ix as f32 / (w - 1).max(1) as f32;
                let x = bounds[0] + u * (bounds[2] - bounds[0]);

                let val = match mode {
                    AeolianMode::StarDunes => {
                        // Three intersecting wind-train ridge waves -> tall central star peaks + radiating arms.
                        let mut acc = 0.0f32;
                        for (k, dir) in [d1, d2, d3].iter().enumerate() {
                            let along = x * dir[0] + y * dir[1];
                            let across = -x * dir[1] + y * dir[0];
                            let bend = perlin2(across / (wl * 1.4), along / (wl * 2.2), seed + (k as u32) * 37)
                                * wl
                                * 0.28;
                            let ph = ((along + bend) / wl).rem_euclid(1.0);
                            // Asymmetric sawtooth crest (gentle stoss, steep slip face).
                            let crest = 0.72;
                            let wave = if ph < crest {
                                (ph / crest).powf(0.85)
                            } else {
                                1.0 - ((ph - crest) / (1.0 - crest))
                            };
                            acc = acc.max(wave) * 0.65 + (acc + wave * 0.38) * 0.35;
                        }
                        height * acc.powf(0.85 + 0.55 * sharp)
                    }
                    AeolianMode::Yardangs => {
                        // Aerodynamic streamlined inverted-boat rock hulls elongated 5:1 along wind.
                        let along = x * d1[0] + y * d1[1];
                        let across = -x * d1[1] + y * d1[0];
                        let bend = perlin2(along / (wl * 3.0), across / (wl * 1.5), seed + 17) * wl * 0.22;
                        let u_a = along / (wl * 2.6);
                        let v_a = (across + bend) / (wl * 0.48);
                        let rib = 1.0 - perlin2(u_a, v_a, seed + 53).abs();
                        let hull = rib.powf(1.4 + 1.8 * sharp);
                        // Steep blunt windward prow, long tapering leeward tail.
                        let prow_phase = ((along + bend * 0.5) / (wl * 2.2)).rem_euclid(1.0);
                        let prow = if prow_phase < 0.22 {
                            smoothstep(0.0, 0.22, prow_phase)
                        } else {
                            (1.0 - (prow_phase - 0.22) / 0.78).powf(1.25)
                        };
                        let flutes = 0.85
                            + 0.15 * ((across / (wl * 0.09)) * std::f32::consts::TAU).sin();
                        height * hull * (0.35 + 0.65 * prow) * flutes
                    }
                    AeolianMode::StoneWaves => {
                        // Petrified breaking wind-waves: long sweeping crests with sculpted concave troughs.
                        let along = x * d1[0] + y * d1[1];
                        let across = -x * d1[1] + y * d1[0];
                        let curl = perlin2(across / (wl * 1.8), along / (wl * 2.5), seed + 89) * wl * 0.42;
                        let p = ((along + curl) / wl).rem_euclid(1.0);
                        let c = 0.78;
                        let wave = if p < c {
                            let t = p / c;
                            // Concave sweeping wave back rising sharply into a breaking curl.
                            t.powf(1.65)
                        } else {
                            let t = (p - c) / (1.0 - c);
                            (1.0 - t).powf(0.55)
                        };
                        let mod_env = 0.65
                            + 0.35 * (0.5 + 0.5 * perlin2(x / (wl * 3.0), y / (wl * 3.0), seed + 131));
                        let strata_rip = 0.94 + 0.06 * (wave * 18.0).sin();
                        height * wave * mod_env * strata_rip
                    }
                };
                row[ix] = val;
            }
            row
        })
        .collect();

    for (iy, row) in rows.into_iter().enumerate() {
        for ix in 0..w {
            let i = iy * w + ix;
            grid.z[i] = blend_val(grid.z[i], row[ix], blend);
        }
    }

    // Werner-style cellular saltation + 33 deg leeward slip-face sharpening passes.
    if iterations > 0 && mode == AeolianMode::StarDunes {
        let [cx, cy] = grid.cell_size();
        let step_m = 0.5 * (cx + cy).max(0.25);
        let tan_slip = 33.0f32.to_radians().tan();
        let mut next = vec![0.0f32; w * h];
        for _ in 0..iterations {
            next.copy_from_slice(&grid.z);
            for y in 1..h - 1 {
                for x in 1..w - 1 {
                    let i = y * w + x;
                    let hc = grid.z[i];
                    // Enforce avalanche angle of repose at 33 deg without rounding sharp crests.
                    let nbrs = [i - 1, i + 1, i - w, i + w];
                    let mut drop = 0.0f32;
                    for &ni in &nbrs {
                        let d = hc - grid.z[ni];
                        if d > tan_slip * step_m {
                            drop = drop.max(d - tan_slip * step_m);
                        }
                    }
                    if drop > 0.0 {
                        next[i] -= 0.25 * drop;
                    }
                }
            }
            grid.z.copy_from_slice(&next);
        }
    }
}

// ---------------------------------------------------------------------------
// 8. Additive Growth: DLA Ridges, Reaction-Diffusion Plateaus, Spirals, Crystals
// ---------------------------------------------------------------------------

/// Builds landscapes by additive growth rather than erosion:
/// - `DlaRidges`: Diffusion-Limited Aggregation branching dendritic spine skeletons lifted into ridges.
/// - `ReactionDiffusion`: Gray-Scott PDE labyrinthine coral mesas & stepped plateaus.
/// - `Spiral`: logarithmic nautilus/shell mountain amphitheatre spiraling around `at`.
/// - `Crystals`: faceted polygonal crystal spire clusters rising at geological cleavage angles.
#[allow(clippy::too_many_arguments)]
pub fn apply_growth(
    grid: &mut HeightGrid,
    kind: GrowthKind,
    height: f32,
    scale: f32,
    iterations: u32,
    feed: f32,
    kill: f32,
    terrace_steps: u32,
    arms: u32,
    at: [f32; 2],
    radius: Option<f32>,
    blend: BlendMode,
    seed: u32,
) {
    let w = grid.width;
    let h = grid.height;
    let bounds = grid.bounds;
    let bw = (bounds[2] - bounds[0]).max(1.0);
    let bh = (bounds[3] - bounds[1]).max(1.0);
    let sc = scale.max(0.1);

    let field: Vec<f32> = match kind {
        GrowthKind::DlaRidges => {
            // Run deterministic DLA on a fast 192x192 working lattice, then smooth distance-elevate & upsample.
            let gw = 192usize;
            let gh = 192usize;
            let mut stuck = vec![0.0f32; gw * gh];
            let cx0 = gw / 2;
            let cy0 = gh / 2;
            // Seed a short curved central backbone so ridges span the frame cleanly.
            for k in -6..=6isize {
                let sx = (cx0 as isize + k).clamp(2, gw as isize - 3) as usize;
                let sy = (cy0 as isize + (k / 3)).clamp(2, gh as isize - 3) as usize;
                stuck[sy * gw + sx] = 1.0;
            }
            let mut rng = Rng32::new(seed.wrapping_add(733));
            let n_walkers = iterations.clamp(400, 12_000);
            let mut max_r = 10.0f32;
            let max_allowed_r = (gw.min(gh) as f32) * 0.44;
            for w_idx in 0..n_walkers {
                let ang = rng.next_f32() * std::f32::consts::TAU;
                let spawn_r = (max_r + 6.0).min(max_allowed_r);
                let mut wx = (cx0 as f32 + ang.cos() * spawn_r).round() as isize;
                let mut wy = (cy0 as f32 + ang.sin() * spawn_r).round() as isize;
                for _step in 0..600 {
                    let dir = rng.next_u32() & 7;
                    match dir {
                        0 => wx += 1,
                        1 => wx -= 1,
                        2 => wy += 1,
                        3 => wy -= 1,
                        4 => { wx += 1; wy += 1; }
                        5 => { wx -= 1; wy += 1; }
                        6 => { wx += 1; wy -= 1; }
                        _ => { wx -= 1; wy -= 1; }
                    }
                    if wx < 2 || wy < 2 || wx >= gw as isize - 2 || wy >= gh as isize - 2 {
                        break;
                    }
                    let ux = wx as usize;
                    let uy = wy as usize;
                    let touches = stuck[uy * gw + (ux - 1)] > 0.0
                        || stuck[uy * gw + (ux + 1)] > 0.0
                        || stuck[(uy - 1) * gw + ux] > 0.0
                        || stuck[(uy + 1) * gw + ux] > 0.0;
                    if touches {
                        // Older inner trunk nodes stand taller than outer twigs!
                        let age_h = 1.0 - 0.62 * (w_idx as f32 / n_walkers as f32);
                        stuck[uy * gw + ux] = age_h;
                        let r = (((wx - cx0 as isize).pow(2) + (wy - cy0 as isize).pow(2)) as f32).sqrt();
                        if r > max_r {
                            max_r = r.min(max_allowed_r);
                        }
                        break;
                    }
                }
            }
            // Propagate ridge slopes outward via multi-pass morphological max-decay (creates crisp sloped mountain flanks!).
            let mut ridge = stuck;
            let mut next = vec![0.0f32; gw * gh];
            let decay = 0.028 / sc.clamp(0.4, 2.5);
            for _ in 0..34 {
                for y in 1..gh - 1 {
                    for x in 1..gw - 1 {
                        let i = y * gw + x;
                        let m_card = ridge[i - 1]
                            .max(ridge[i + 1])
                            .max(ridge[i - gw])
                            .max(ridge[i + gw])
                            - decay;
                        let m_diag = ridge[i - gw - 1]
                            .max(ridge[i - gw + 1])
                            .max(ridge[i + gw - 1])
                            .max(ridge[i + gw + 1])
                            - decay * 1.414_213_5;
                        next[i] = ridge[i].max(m_card).max(m_diag).max(0.0);
                    }
                }
                std::mem::swap(&mut ridge, &mut next);
            }
            // Gentle 2-pass blur to remove pixel stair-stepping while keeping sharp DLA arêtes.
            for _ in 0..2 {
                for y in 1..gh - 1 {
                    for x in 1..gw - 1 {
                        let i = y * gw + x;
                        next[i] = 0.5 * ridge[i]
                            + 0.125 * (ridge[i - 1] + ridge[i + 1] + ridge[i - gw] + ridge[i + gw]);
                    }
                }
                std::mem::swap(&mut ridge, &mut next);
            }
            upsample_bilinear(&ridge, gw, gh, w, h)
        }
        GrowthKind::ReactionDiffusion => {
            // Gray-Scott reaction-diffusion PDE on a 160x160 lattice (fast, crisp coral/labyrinth plateaus).
            let gw = 160usize;
            let gh = 160usize;
            let gn = gw * gh;
            let mut u = vec![1.0f32; gn];
            let mut v = vec![0.0f32; gn];
            let mut u2 = vec![1.0f32; gn];
            let mut v2 = vec![0.0f32; gn];

            // Seed deterministic organic coral nuclei across the entire field so labyrinth grows everywhere!
            let mut rng = Rng32::new(seed.wrapping_add(911));
            let nuclei = (64.0 * sc).round().clamp(28.0, 120.0) as usize;
            for _ in 0..nuclei {
                let sx = (8.0 + rng.next_f32() * (gw as f32 - 16.0)) as isize;
                let sy = (8.0 + rng.next_f32() * (gh as f32 - 16.0)) as isize;
                let r = 2 + (rng.next_u32() % 4) as isize;
                for oy in -r..=r {
                    for ox in -r..=r {
                        if ox * ox + oy * oy <= r * r {
                            let ix = (sx + ox).clamp(1, gw as isize - 2) as usize;
                            let iy = (sy + oy).clamp(1, gh as isize - 2) as usize;
                            let i = iy * gw + ix;
                            u[i] = 0.50;
                            v[i] = 0.25 + 0.08 * rng.next_f32();
                        }
                    }
                }
            }

            let du = 0.20f32;
            let dv = 0.10f32;
            let f = feed.clamp(0.015, 0.085);
            let k = kill.clamp(0.040, 0.075);
            let steps = iterations.clamp(450, 2000);
            for _ in 0..steps {
                for y in 0..gh {
                    let ym = if y == 0 { gh - 1 } else { y - 1 };
                    let yp = if y + 1 == gh { 0 } else { y + 1 };
                    for x in 0..gw {
                        let xm = if x == 0 { gw - 1 } else { x - 1 };
                        let xp = if x + 1 == gw { 0 } else { x + 1 };
                        let i = y * gw + x;
                        let uc = u[i];
                        let vc = v[i];
                        let lap_u = 0.2 * (u[y * gw + xm] + u[y * gw + xp] + u[ym * gw + x] + u[yp * gw + x])
                            + 0.05 * (u[ym * gw + xm] + u[ym * gw + xp] + u[yp * gw + xm] + u[yp * gw + xp])
                            - uc;
                        let lap_v = 0.2 * (v[y * gw + xm] + v[y * gw + xp] + v[ym * gw + x] + v[yp * gw + x])
                            + 0.05 * (v[ym * gw + xm] + v[ym * gw + xp] + v[yp * gw + xm] + v[yp * gw + xp])
                            - vc;
                        let uvv = uc * vc * vc;
                        u2[i] = (uc + (du * lap_u - uvv + f * (1.0 - uc))).clamp(0.0, 1.0);
                        v2[i] = (vc + (dv * lap_v + uvv - (f + k) * vc)).clamp(0.0, 1.0);
                    }
                }
                std::mem::swap(&mut u, &mut u2);
                std::mem::swap(&mut v, &mut v2);
            }

            let vmax = v.iter().copied().fold(1e-4f32, f32::max);
            let steps_f = terrace_steps.max(1) as f32;
            let normed: Vec<f32> = v
                .iter()
                .map(|&val| {
                    let t = (val / vmax).clamp(0.0, 1.0);
                    if terrace_steps > 1 {
                        let q = t * steps_f;
                        let b = q.floor();
                        let fr = q - b;
                        (b + smoothstep(0.28, 0.72, fr)) / steps_f
                    } else {
                        smoothstep(0.12, 0.85, t)
                    }
                })
                .collect();
            upsample_bilinear(&normed, gw, gh, w, h)
        }
        GrowthKind::Spiral => {
            // Logarithmic nautilus / shell spiral mountain ridge ascending around `at`.
            let n_arms = arms.max(1) as f32;
            let rad_max = radius.unwrap_or(0.45 * bw.max(bh)).max(10.0);
            let mut out = vec![0.0f32; w * h];
            for iy in 0..h {
                for ix in 0..w {
                    let [x, y] = grid.world_xy(ix, iy);
                    let dx = x - at[0];
                    let dy = y - at[1];
                    let r = (dx * dx + dy * dy).sqrt();
                    let theta = dy.atan2(dx);
                    let log_r = ((r / (rad_max * 0.08 * sc)).max(0.08)).ln();
                    // Logarithmic spiral phase.
                    let phase = (n_arms * theta - log_r * 3.2 * sc)
                        + 0.45 * perlin2(x / (rad_max * 0.25), y / (rad_max * 0.25), seed + 59);
                    let ridge = (0.5 + 0.5 * phase.cos()).powf(2.2);
                    // Chambered radial septa ribs like a giant nautilus shell!
                    let septa = (0.5 + 0.5 * (theta * 14.0 + log_r * 2.0).cos()).powf(4.0);
                    let env = smoothstep(rad_max * 0.04, rad_max * 0.18, r)
                        * (1.0 - smoothstep(rad_max * 0.72, rad_max * 1.05, r));
                    let climb = (r / rad_max).clamp(0.0, 1.0).powf(0.65);
                    out[iy * w + ix] = env * (0.28 + 0.72 * climb) * (0.78 * ridge + 0.22 * septa);
                }
            }
            out
        }
        GrowthKind::Crystals => {
            // Faceted crystal spire clusters: crisp hexagonal/rhombic pyramidal growth peaks.
            let n_clusters = arms.clamp(1, 24) as usize;
            let rad_max = radius.unwrap_or(0.42 * bw.max(bh)).max(15.0);
            let mut rng = Rng32::new(seed.wrapping_add(1217));
            struct Spire {
                cx: f32,
                cy: f32,
                r: f32,
                h: f32,
                rot: f32,
                sides: f32,
            }
            let mut spires = Vec::new();
            for _ in 0..n_clusters {
                let ca = rng.next_f32() * std::f32::consts::TAU;
                let cr = rad_max * 0.55 * rng.next_f32().sqrt();
                let bx = at[0] + ca.cos() * cr;
                let by = at[1] + ca.sin() * cr;
                for sub in 0..5 {
                    let sa = rng.next_f32() * std::f32::consts::TAU;
                    let sr = rad_max * 0.12 * rng.next_f32();
                    let size = rad_max * (0.09 + 0.14 * rng.next_f32()) / sc.clamp(0.4, 2.5);
                    let sh = if sub == 0 {
                        0.75 + 0.35 * rng.next_f32()
                    } else {
                        0.32 + 0.48 * rng.next_f32()
                    };
                    spires.push(Spire {
                        cx: bx + sa.cos() * sr,
                        cy: by + sa.sin() * sr,
                        r: size.max(4.0),
                        h: sh,
                        rot: rng.next_f32() * std::f32::consts::TAU,
                        sides: if rng.next_u32() % 2 == 0 { 6.0 } else { 5.0 },
                    });
                }
            }
            let mut out = vec![0.0f32; w * h];
            for iy in 0..h {
                for ix in 0..w {
                    let [x, y] = grid.world_xy(ix, iy);
                    let mut best = 0.0f32;
                    for sp in &spires {
                        let dx = x - sp.cx;
                        let dy = y - sp.cy;
                        let r = (dx * dx + dy * dy).sqrt();
                        if r > sp.r * 1.35 {
                            continue;
                        }
                        let a = dy.atan2(dx) - sp.rot;
                        let sector = std::f32::consts::TAU / sp.sides;
                        let a_loc = ((a.rem_euclid(sector)) - 0.5 * sector).abs();
                        // Exact polygonal apothem distance for flat crystal facets!
                        let poly_r = (r * a_loc.cos()) / (0.5 * sector).cos();
                        let u = (1.0 - poly_r / sp.r).clamp(0.0, 1.0);
                        // Steep prismatic body + bevelled pyramidal termination cap.
                        let shaft = smoothstep(0.0, 0.22, u) * 0.72;
                        let tip = smoothstep(0.20, 0.96, u) * 0.28;
                        let h_sp = sp.h * (shaft + tip);
                        best = best.max(h_sp);
                    }
                    out[iy * w + ix] = best;
                }
            }
            out
        }
    };

    let rad_opt = radius.filter(|&r| r > 1.0);
    for iy in 0..h {
        for ix in 0..w {
            let i = iy * w + ix;
            let mut val = field[i] * height;
            if let Some(r_lim) = rad_opt {
                let [x, y] = grid.world_xy(ix, iy);
                let d = ((x - at[0]).powi(2) + (y - at[1]).powi(2)).sqrt();
                val *= 1.0 - smoothstep(r_lim * 0.65, r_lim, d);
            }
            grid.z[i] = blend_val(grid.z[i], val, blend);
        }
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

#[inline]
fn sample_buf(buf: &[f32], w: usize, h: usize, bounds: [f32; 4], x: f32, y: f32) -> f32 {
    let u = ((x - bounds[0]) / (bounds[2] - bounds[0])).clamp(0.0, 1.0);
    let v = ((y - bounds[1]) / (bounds[3] - bounds[1])).clamp(0.0, 1.0);
    let fx = u * (w - 1) as f32;
    let fy = v * (h - 1) as f32;
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let a = buf[y0 * w + x0];
    let b = buf[y0 * w + x1];
    let c = buf[y1 * w + x0];
    let d = buf[y1 * w + x1];
    (a + (b - a) * tx) * (1.0 - ty) + (c + (d - c) * tx) * ty
}

fn upsample_bilinear(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; dw * dh];
    for iy in 0..dh {
        let v = iy as f32 / (dh - 1).max(1) as f32;
        let fy = v * (sh - 1) as f32;
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let ty = fy - y0 as f32;
        for ix in 0..dw {
            let u = ix as f32 / (dw - 1).max(1) as f32;
            let fx = u * (sw - 1) as f32;
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let tx = fx - x0 as f32;
            let a = src[y0 * sw + x0];
            let b = src[y0 * sw + x1];
            let c = src[y1 * sw + x0];
            let d = src[y1 * sw + x1];
            out[iy * dw + ix] = (a + (b - a) * tx) * (1.0 - ty) + (c + (d - c) * tx) * ty;
        }
    }
    out
}
