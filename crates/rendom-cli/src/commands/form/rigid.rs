//! Coarse moving-box scan and automatic static / rigid-motion detection for moving distance fields.
//!
//! - [`coarse_moving_boxes`] queries a coarse 3D grid across all moments in a single batched GPU
//!   call, shrinking each moment's bake box from the whole-shot trajectory envelope to the tight
//!   active region at that moment (and detecting empty moments immediately).
//! - [`detect_rigid_motion`] checks whether a moving distance field is actually static or moves
//!   rigidly `(translation, rotation)` across the shot, refining 6-DOF poses with batched
//!   Gauss-Newton SDF alignment and strictly verifying both forward & reverse fit plus
//!   `pattern_point` invariance so rigid forms bake ONCE instead of per frame.

use rendom_core::Error;
use rendom_core::math::{
    Turn, UPRIGHT, Vec3, add, cross, dot, rotate, rotate_back, scale, sub, turn_after, turn_around,
};
use rendom_form::Mesh;
use rendom_render::field::{Field, Moment};

pub(crate) type Space = [Vec3; 2];

/// Per-moment coarse scan result for one shared-field object.
#[derive(Debug, Clone)]
pub(crate) struct CoarseMoment {
    /// Tight bounding box covering all near-surface points at this moment, or `None` if empty.
    pub space: Option<Space>,
    /// Centroid of inside (`d <= 0 && ours`) coarse grid samples, if any.
    pub centroid: Option<Vec3>,
    /// Coarse inside points (`d <= 0 && ours`), capped for reverse rigid verification.
    pub inside_points: Vec<Vec3>,
    /// Coarse grid spacing used.
    pub step: f32,
}

/// Detected whole-shot motion class of a moving shared-field part.
#[derive(Debug, Clone)]
pub(crate) enum DetectedMotion {
    /// Identical surface and pattern at every moment: bake once as a plain static mesh.
    Static,
    /// Exact rigid motion `(t_k, q_k)` around `pivot` at every moment: bake once into a 1-bone rigid GLB.
    Rigid {
        pivot: Vec3,
        poses: Vec<(Vec3, Turn)>,
        max_error_m: f32,
    },
    /// Non-rigid / deforming motion: bake per moment (using tight moving boxes + thin-only cells).
    Deforming,
}

/// Generates a coarse regular grid of points inside `space`, targeting ~`target_points` samples.
fn coarse_grid(space: Space, target_points: usize) -> (Vec<Vec3>, f32) {
    let [low, high] = space;
    let ext = sub(high, low);
    let vol = (ext[0].max(1e-3) * ext[1].max(1e-3) * ext[2].max(1e-3)).max(1e-6);
    let longest = ext[0].max(ext[1]).max(ext[2]).max(1e-3);
    let raw_step = (vol / target_points.max(64) as f32).cbrt();
    let step = raw_step.clamp(longest / 20.0, longest / 4.0).max(0.05);
    let counts: [usize; 3] = std::array::from_fn(|i| ((ext[i] / step).ceil() as usize).clamp(2, 24));
    let mut pts = Vec::with_capacity(counts[0] * counts[1] * counts[2]);
    let steps: [f32; 3] = std::array::from_fn(|i| ext[i] / counts[i] as f32);
    for ix in 0..counts[0] {
        let x = low[0] + (ix as f32 + 0.5) * steps[0];
        for iy in 0..counts[1] {
            let y = low[1] + (iy as f32 + 0.5) * steps[1];
            for iz in 0..counts[2] {
                let z = low[2] + (iz as f32 + 0.5) * steps[2];
                pts.push([x, y, z]);
            }
        }
    }
    let diag_step = steps[0].max(steps[1]).max(steps[2]);
    (pts, diag_step)
}

fn clamp_space(inner: Space, outer: Space) -> Space {
    [
        std::array::from_fn(|i| inner[0][i].max(outer[0][i]).min(outer[1][i])),
        std::array::from_fn(|i| inner[1][i].min(outer[1][i]).max(outer[0][i])),
    ]
}

fn space_volume([low, high]: Space) -> f32 {
    (high[0] - low[0]).max(0.0) * (high[1] - low[1]).max(0.0) * (high[2] - low[2]).max(0.0)
}

/// Scans all `(part, moment)` pairs in batched GPU calls to compute tight per-moment moving boxes
/// and coarse inside-voxel centroids. Parts sharing identical `space` share a single GPU query!
pub(crate) fn coarse_moving_boxes(
    field: &mut Field,
    moments: &[Moment],
    parts: &[(u32, Space)],
) -> Result<(Vec<Vec<CoarseMoment>>, usize), Error> {
    if parts.is_empty() || moments.is_empty() {
        return Ok((vec![Vec::new(); parts.len()], 0));
    }
    // Deduplicate identical boxes (e.g. coat, legs, shoes, hair, skin all sharing the actor corridor box).
    let mut unique_boxes: Vec<Space> = Vec::new();
    let mut part_box_idx: Vec<usize> = Vec::with_capacity(parts.len());
    for &(_, space) in parts {
        if let Some(idx) = unique_boxes.iter().position(|b| *b == space) {
            part_box_idx.push(idx);
        } else {
            part_box_idx.push(unique_boxes.len());
            unique_boxes.push(space);
        }
    }
    let grids: Vec<(Vec<Vec3>, f32)> = unique_boxes.iter().map(|&sp| coarse_grid(sp, 1400)).collect();
    let mut results: Vec<Vec<CoarseMoment>> = vec![Vec::with_capacity(moments.len()); parts.len()];
    let mut total_asked = 0usize;

    for (bi, (grid_pts, step)) in grids.iter().enumerate() {
        let qs: Vec<(&Moment, &[Vec3])> = moments.iter().map(|m| (m, grid_pts.as_slice())).collect();
        total_asked += grid_pts.len() * moments.len();
        let all_answers = field.ask_at(&qs, |d, o| (d, o))?;
        let reach = 1.6 * 0.8661 * *step;
        let pad = 1.6 * *step;

        for (pi, &(obj_id, outer)) in parts.iter().enumerate() {
            if part_box_idx[pi] != bi {
                continue;
            }
            for ans in &all_answers {
                let mut low = [f32::MAX; 3];
                let mut high = [f32::MIN; 3];
                let mut hit_any = false;
                let mut c_sum = [0.0f64; 3];
                let mut c_cnt = 0usize;
                let mut inside_pts = Vec::new();
                for (&p, &(d, obj)) in grid_pts.iter().zip(ans) {
                    if obj == obj_id && d.is_finite() && d <= reach {
                        hit_any = true;
                        for k in 0..3 {
                            low[k] = low[k].min(p[k]);
                            high[k] = high[k].max(p[k]);
                        }
                        if d <= 0.25 * *step {
                            for k in 0..3 {
                                c_sum[k] += f64::from(p[k]);
                            }
                            c_cnt += 1;
                            if inside_pts.len() < 128 {
                                inside_pts.push(p);
                            }
                        }
                    }
                }
                let space = hit_any.then(|| {
                    clamp_space(
                        [
                            [low[0] - pad, low[1] - pad, low[2] - pad],
                            [high[0] + pad, high[1] + pad, high[2] + pad],
                        ],
                        outer,
                    )
                });
                let centroid = (c_cnt > 0).then(|| {
                    [
                        (c_sum[0] / c_cnt as f64) as f32,
                        (c_sum[1] / c_cnt as f64) as f32,
                        (c_sum[2] / c_cnt as f64) as f32,
                    ]
                });
                results[pi].push(CoarseMoment {
                    space,
                    centroid,
                    inside_points: inside_pts,
                    step: *step,
                });
            }
        }
    }

    // Stage 2: for any `(part, moment)` whose tight box shrank substantially (< 40% of outer volume)
    // and still has coarse step > 0.35 m, run one batched refinement scan inside the tight box to
    // trim empty air further (cuts octree leaves on moving actors by 3x-10x).
    let mut refine_jobs: Vec<(usize, usize, Vec<Vec3>, f32, Space)> = Vec::new();
    for (pi, &(_, outer)) in parts.iter().enumerate() {
        let outer_vol = space_volume(outer).max(1e-6);
        for (ti, cm) in results[pi].iter().enumerate() {
            let Some(tight) = cm.space else { continue };
            if cm.step > 0.35 && space_volume(tight) < 0.45 * outer_vol {
                let (pts, step2) = coarse_grid(tight, 512);
                if step2 < 0.7 * cm.step {
                    refine_jobs.push((pi, ti, pts, step2, tight));
                }
            }
        }
    }
    if !refine_jobs.is_empty() {
        let qs: Vec<(&Moment, &[Vec3])> = refine_jobs
            .iter()
            .map(|(_, ti, pts, _, _)| (&moments[*ti], pts.as_slice()))
            .collect();
        total_asked += refine_jobs.iter().map(|(_, _, pts, _, _)| pts.len()).sum::<usize>();
        let refined = field.ask_at(&qs, |d, o| (d, o))?;
        for ((pi, ti, pts, step2, tight), ans) in refine_jobs.into_iter().zip(refined) {
            let obj_id = parts[pi].0;
            let reach = 1.6 * 0.8661 * step2;
            let pad = 1.5 * step2;
            let mut low = [f32::MAX; 3];
            let mut high = [f32::MIN; 3];
            let mut hit_any = false;
            let mut c_sum = [0.0f64; 3];
            let mut c_cnt = 0usize;
            let mut inside_pts = Vec::new();
            for (&p, &(d, obj)) in pts.iter().zip(&ans) {
                if obj == obj_id && d.is_finite() && d <= reach {
                    hit_any = true;
                    for k in 0..3 {
                        low[k] = low[k].min(p[k]);
                        high[k] = high[k].max(p[k]);
                    }
                    if d <= 0.25 * step2 {
                        for k in 0..3 {
                            c_sum[k] += f64::from(p[k]);
                        }
                        c_cnt += 1;
                        if inside_pts.len() < 128 {
                            inside_pts.push(p);
                        }
                    }
                }
            }
            if hit_any {
                let tightened = clamp_space(
                    [
                        [low[0] - pad, low[1] - pad, low[2] - pad],
                        [high[0] + pad, high[1] + pad, high[2] + pad],
                    ],
                    tight,
                );
                let cm = &mut results[pi][ti];
                cm.space = Some(tightened);
                cm.step = step2;
                if c_cnt > 0 {
                    cm.centroid = Some([
                        (c_sum[0] / c_cnt as f64) as f32,
                        (c_sum[1] / c_cnt as f64) as f32,
                        (c_sum[2] / c_cnt as f64) as f32,
                    ]);
                    cm.inside_points = inside_pts;
                }
            }
        }
    }

    Ok((results, total_asked))
}

/// Evenly picks up to `count` surface points from a world-space mesh (triangles weighted by index stride).
pub(crate) fn sample_surface_points(mesh: &Mesh, origin: Vec3, count: usize) -> Vec<Vec3> {
    if mesh.corners.is_empty() || count == 0 {
        return Vec::new();
    }
    let n = mesh.corners.len();
    let take = count.min(n);
    let mut out = Vec::with_capacity(take);
    for i in 0..take {
        let idx = (i * n) / take;
        let [a, b, c] = mesh.corners[idx].map(|k| mesh.places[k as usize]);
        let mid = scale(add(a, add(b, c)), 1.0 / 3.0);
        out.push(add(mid, origin));
    }
    out
}

/// Applies rigid pose `(t, q)` around `pivot`: `rotate(q, p - pivot) + pivot + t`.
#[inline]
pub(crate) fn apply_rigid(p: Vec3, pivot: Vec3, t: Vec3, q: Turn) -> Vec3 {
    add(add(rotate(q, sub(p, pivot)), pivot), t)
}

/// Inverse rigid pose `(t, q)` around `pivot`.
#[inline]
pub(crate) fn apply_rigid_inv(p: Vec3, pivot: Vec3, t: Vec3, q: Turn) -> Vec3 {
    add(rotate_back(q, sub(p, add(pivot, t))), pivot)
}

/// Small rotation quaternion from Rodrigues vector `omega` (radians).
fn exp_so3(omega: Vec3) -> Turn {
    let angle = dot(omega, omega).sqrt();
    if angle < 1e-8 {
        return UPRIGHT;
    }
    let axis = scale(omega, 1.0 / angle);
    turn_around(axis, angle)
}

/// Solves a 6x6 symmetric positive-definite linear system `A x = b` via Gaussian elimination with partial pivoting.
pub(crate) fn solve_6x6(mut a: [[f64; 6]; 6], mut b: [f64; 6]) -> Option<[f64; 6]> {
    for col in 0..6 {
        let mut pivot_row = col;
        let mut best = a[col][col].abs();
        for row in (col + 1)..6 {
            let v = a[row][col].abs();
            if v > best {
                best = v;
                pivot_row = row;
            }
        }
        if best < 1e-12 {
            return None;
        }
        a.swap(col, pivot_row);
        b.swap(col, pivot_row);
        let inv = 1.0 / a[col][col];
        for row in (col + 1)..6 {
            let factor = a[row][col] * inv;
            for k in col..6 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0f64; 6];
    for col in (0..6).rev() {
        let mut sum = b[col];
        for k in (col + 1)..6 {
            sum -= a[col][k] * x[k];
        }
        x[col] = sum / a[col][col];
        if !x[col].is_finite() {
            return None;
        }
    }
    Some(x)
}

/// Detects whether a moving shared-field part is static or moves rigidly across `moments[0..N]`.
///
/// Uses moment 0's baked mesh (`mesh0`, in local coords relative to `origin`) as the template.
/// Returns `(DetectedMotion, extra_gpu_points_asked)`.
pub(crate) fn detect_static_or_rigid(
    field: &mut Field,
    moments: &[Moment],
    coarse: &[CoarseMoment],
    obj_id: u32,
    mesh0: &Mesh,
    origin: Vec3,
    cell: f32,
) -> Result<(DetectedMotion, usize), Error> {
    if moments.len() <= 1 || mesh0.corners.is_empty() {
        return Ok((DetectedMotion::Static, 0));
    }
    // If any moment is empty while moment 0 is non-empty, it cannot be static or rigid.
    if coarse.iter().any(|c| c.space.is_none()) {
        return Ok((DetectedMotion::Deforming, 0));
    }
    let samples = sample_surface_points(mesh0, origin, 256);
    if samples.len() < 16 {
        return Ok((DetectedMotion::Deforming, 0));
    }
    let mut asked = 0usize;

    // 1. Query moment 0 pattern_points at verification samples once.
    let pat0 = field.pattern_at(&moments[0], &samples)?;
    asked += samples.len();

    // 2. Fast STATIC check across all moments 1..N in ONE batched GPU call.
    let static_qs: Vec<(&Moment, &[Vec3])> = moments[1..].iter().map(|m| (m, samples.as_slice())).collect();
    asked += samples.len() * (moments.len() - 1);
    let static_ans = field.ask_at(&static_qs, |d, o| (d, o))?;

    let static_tol = (0.35 * cell).max(0.0015);
    let all_geom_static = static_ans.iter().all(|ans| {
        ans.iter()
            .all(|&(d, o)| o == obj_id && d.is_finite() && d.abs() <= static_tol)
    });
    if all_geom_static {
        // Reverse check: make sure no moment grew new geometry outside moment 0's surface.
        let rev_pts: Vec<&[Vec3]> = coarse[1..].iter().map(|c| c.inside_points.as_slice()).collect();
        let any_rev = rev_pts.iter().any(|p| !p.is_empty());
        let reverse_ok = if any_rev {
            let flat: Vec<Vec3> = rev_pts.iter().flat_map(|s| s.iter().copied()).collect();
            asked += flat.len();
            let ans0 = field.ask_at(&[(&moments[0], flat.as_slice())], |d, o| (d, o))?.remove(0);
            let mut off = 0;
            let mut ok = true;
            for (cm, pts) in coarse[1..].iter().zip(&rev_pts) {
                let slice = &ans0[off..off + pts.len()];
                off += pts.len();
                let limit = 1.25 * cm.step;
                if slice.iter().any(|&(d, o)| o != obj_id || !d.is_finite() || d > limit) {
                    ok = false;
                    break;
                }
            }
            ok
        } else {
            true
        };
        if reverse_ok {
            // Check pattern invariance on 64 points across all moments in ONE batched pattern call.
            let check_n = samples.len().min(64);
            let pat_qs: Vec<(&Moment, &[Vec3])> = moments[1..]
                .iter()
                .map(|m| (m, &samples[..check_n]))
                .collect();
            asked += check_n * (moments.len() - 1);
            let pats = field.pattern_at_many(&pat_qs)?;
            let pat_ok = pats.iter().all(|pm| {
                pm.iter().zip(&pat0[..check_n]).all(|(a, b)| {
                    let d = sub(*a, *b);
                    dot(d, d) <= 0.005 * 0.005
                })
            });
            if pat_ok {
                return Ok((DetectedMotion::Static, asked));
            }
        }
    }

    // 3. RIGID MOTION detection: fit `(t_k, q_k)` around moment 0's surface centroid.
    let pivot = {
        let sum = samples.iter().fold([0.0f64; 3], |acc, p| {
            [acc[0] + f64::from(p[0]), acc[1] + f64::from(p[1]), acc[2] + f64::from(p[2])]
        });
        [
            (sum[0] / samples.len() as f64) as f32,
            (sum[1] / samples.len() as f64) as f32,
            (sum[2] / samples.len() as f64) as f32,
        ]
    };
    let c0 = coarse[0].centroid.unwrap_or(pivot);
    let mut poses: Vec<(Vec3, Turn)> = Vec::with_capacity(moments.len());
    poses.push(([0.0; 3], UPRIGHT));
    for cm in &coarse[1..] {
        let ck = cm.centroid.unwrap_or(c0);
        poses.push((sub(ck, c0), UPRIGHT));
    }

    // Seed each moment's rotation using the 24 octahedral cube rotations in ONE batched GPU query
    // so arbitrarily large 3D rotations (up to 180/360 deg) start within <= 45 deg of the truth.
    let oct_turns: Vec<Turn> = {
        let mut out = Vec::with_capacity(24);
        let h = 0.5f32;
        let s = std::f32::consts::FRAC_1_SQRT_2;
        let raw: [[f32; 4]; 24] = [
            // Identity and 180-deg around axes
            [0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0],
            // 90-deg around X, Y, Z
            [s, 0.0, 0.0, s], [-s, 0.0, 0.0, s], [0.0, s, 0.0, s], [0.0, -s, 0.0, s],
            [0.0, 0.0, s, s], [0.0, 0.0, -s, s],
            // 180-deg around face diagonals
            [s, s, 0.0, 0.0], [s, -s, 0.0, 0.0], [s, 0.0, s, 0.0], [s, 0.0, -s, 0.0],
            [0.0, s, s, 0.0], [0.0, s, -s, 0.0],
            // 120-deg around body diagonals
            [h, h, h, h], [h, h, -h, h], [h, -h, h, h], [-h, h, h, h],
            [-h, -h, h, h], [-h, h, -h, h], [h, -h, -h, h], [-h, -h, -h, h],
        ];
        for q in raw {
            out.push(q);
        }
        out
    };
    let seed_n = samples.len().min(12);
    let seed_indices: Vec<usize> = (0..seed_n).map(|i| i * samples.len() / seed_n).collect();
    let seed_pts: Vec<Vec3> = seed_indices.iter().map(|&i| samples[i]).collect();
    let seed_pats: Vec<Vec3> = seed_indices.iter().map(|&i| pat0[i]).collect();
    let has_varied_pat = seed_pats.iter().any(|&p| {
        let d = sub(p, seed_pats[0]);
        dot(d, d) > 1e-4
    });
    let n_other = moments.len() - 1;
    {
        let mut per_moment_seed_pts: Vec<Vec<Vec3>> = Vec::with_capacity(n_other);
        for k in 1..moments.len() {
            let tk = poses[k].0;
            let mut pts = Vec::with_capacity(oct_turns.len() * seed_n);
            for &q in &oct_turns {
                for &p in &seed_pts {
                    pts.push(apply_rigid(p, pivot, tk, q));
                }
            }
            per_moment_seed_pts.push(pts);
        }
        let qs: Vec<(&Moment, &[Vec3])> = moments[1..]
            .iter()
            .zip(&per_moment_seed_pts)
            .map(|(m, pts)| (m, pts.as_slice()))
            .collect();
        asked += n_other * oct_turns.len() * seed_n;
        let answers = field.ask_at(&qs, |d, o| (d, o))?;
        let pat_answers = if has_varied_pat {
            asked += n_other * oct_turns.len() * seed_n;
            Some(field.pattern_at_many(&qs)?)
        } else {
            None
        };
        for (idx, ans) in answers.iter().enumerate() {
            let prev_q = poses[idx].1;
            let mut costs = [0.0f64; 24];
            let mut min_cost = f64::INFINITY;
            for (qi, &_q) in oct_turns.iter().enumerate() {
                let mut cost = 0.0f64;
                for j in 0..seed_n {
                    let sidx = qi * seed_n + j;
                    let (d, o) = ans[sidx];
                    if !d.is_finite() {
                        cost += 1e4;
                    } else {
                        let pen = if o == obj_id { 0.0 } else { 0.25 };
                        cost += f64::from(d.abs()) + pen;
                    }
                    if let Some(ref pa) = pat_answers {
                        let dp = sub(pa[idx][sidx], seed_pats[j]);
                        let plen = dot(dp, dp).sqrt();
                        if plen.is_finite() {
                            cost += 0.5 * f64::from(plen.min(4.0));
                        }
                    }
                }
                costs[qi] = cost;
                if cost < min_cost {
                    min_cost = cost;
                }
            }
            // Break any remaining near-ties by temporal continuity with previous moment.
            let tie_band = min_cost + 0.02 * seed_n as f64;
            let mut best_q = UPRIGHT;
            let mut best_align = -1.0f32;
            for (qi, &q) in oct_turns.iter().enumerate() {
                if costs[qi] <= tie_band {
                    let align = (q[0] * prev_q[0] + q[1] * prev_q[1] + q[2] * prev_q[2] + q[3] * prev_q[3]).abs();
                    if align > best_align {
                        best_align = align;
                        best_q = q;
                    }
                }
            }
            poses[idx + 1].1 = best_q;
        }
    }

    // Use 64 evenly spread surface points for fast batched 6-DOF Gauss-Newton SDF alignment.
    let fit_n = samples.len().min(64);
    let fit_pts: Vec<Vec3> = (0..fit_n)
        .map(|i| samples[i * samples.len() / fit_n])
        .collect();
    let eps = (0.5 * cell).clamp(0.002, 0.05);

    // 10 Gauss-Newton iterations batched across ALL moments 1..N simultaneously.
    for iter in 0..10 {
        let mut per_moment_pts: Vec<Vec<Vec3>> = Vec::with_capacity(n_other);
        for k in 1..moments.len() {
            let (tk, qk) = poses[k];
            let mut pts = Vec::with_capacity(fit_n * 4);
            for &p in &fit_pts {
                let x = apply_rigid(p, pivot, tk, qk);
                pts.push(x);
                pts.push([x[0] + eps, x[1], x[2]]);
                pts.push([x[0], x[1] + eps, x[2]]);
                pts.push([x[0], x[1], x[2] + eps]);
            }
            per_moment_pts.push(pts);
        }
        let qs: Vec<(&Moment, &[Vec3])> = moments[1..]
            .iter()
            .zip(&per_moment_pts)
            .map(|(m, pts)| (m, pts.as_slice()))
            .collect();
        asked += n_other * fit_n * 4;
        let answers = field.ask_at(&qs, |d, o| (d, o))?;

        let mut max_step = 0.0f64;
        for (idx, ans) in answers.iter().enumerate() {
            let k = idx + 1;
            let (tk, _qk) = poses[k];
            let center = add(pivot, tk);
            let mut jtj = [[0.0f64; 6]; 6];
            let mut jtr = [0.0f64; 6];
            let mut used = 0usize;
            for j in 0..fit_n {
                let base = 4 * j;
                let (d0, o0) = ans[base];
                if !d0.is_finite() || (iter >= 3 && o0 != obj_id) {
                    continue;
                }
                let gx = (ans[base + 1].0 - d0) / eps;
                let gy = (ans[base + 2].0 - d0) / eps;
                let gz = (ans[base + 3].0 - d0) / eps;
                let g = [gx, gy, gz];
                let glen = dot(g, g).sqrt();
                if !glen.is_finite() || glen < 0.25 || glen > 4.0 {
                    continue;
                }
                let g = scale(g, 1.0 / glen);
                let r = f64::from(d0 / glen);
                let x = per_moment_pts[idx][base];
                let arm = sub(x, center);
                let rot_jac = cross(arm, g);
                let jac = [
                    f64::from(g[0]),
                    f64::from(g[1]),
                    f64::from(g[2]),
                    f64::from(rot_jac[0]),
                    f64::from(rot_jac[1]),
                    f64::from(rot_jac[2]),
                ];
                for a in 0..6 {
                    jtr[a] += jac[a] * r;
                    for b in 0..6 {
                        jtj[a][b] += jac[a] * jac[b];
                    }
                }
                used += 1;
            }
            if used < 8 {
                continue;
            }
            let damp = if iter < 3 { 1e-2 } else { 1e-4 };
            for d in 0..6 {
                jtj[d][d] += damp;
            }
            let rhs = jtr.map(|v| -v);
            if let Some(delta) = solve_6x6(jtj, rhs) {
                let dt = [delta[0] as f32, delta[1] as f32, delta[2] as f32];
                let domega = [delta[3] as f32, delta[4] as f32, delta[5] as f32];
                // Clamp step per iteration for stability
                let t_len = dot(dt, dt).sqrt();
                let dt = if t_len > 2.0 { scale(dt, 2.0 / t_len) } else { dt };
                let o_len = dot(domega, domega).sqrt();
                let domega = if o_len > 0.5 { scale(domega, 0.5 / o_len) } else { domega };
                poses[k].0 = add(poses[k].0, dt);
                poses[k].1 = turn_after(exp_so3(domega), poses[k].1);
                max_step = max_step.max(f64::from(t_len)).max(f64::from(o_len));
            }
        }
        // Early-exit check: if a frame failed to converge even remotely after 4 steps, bail early.
        if iter >= 4 && max_step < 1e-4 {
            break;
        }
    }

    // 4. Strict two-sided verification on all 256 surface points + pattern invariance.
    let mut verify_pts: Vec<Vec<Vec3>> = Vec::with_capacity(n_other);
    for k in 1..moments.len() {
        let (tk, qk) = poses[k];
        verify_pts.push(
            samples
                .iter()
                .map(|&p| apply_rigid(p, pivot, tk, qk))
                .collect(),
        );
    }
    let v_qs: Vec<(&Moment, &[Vec3])> = moments[1..]
        .iter()
        .zip(&verify_pts)
        .map(|(m, pts)| (m, pts.as_slice()))
        .collect();
    asked += n_other * samples.len();
    let v_ans = field.ask_at(&v_qs, |d, o| (d, o))?;

    let strict_p99 = (0.25 * cell).max(0.0015);
    let strict_max = (0.60 * cell).max(0.003);
    let mut worst_err = 0.0f32;
    for ans in &v_ans {
        let mut errs: Vec<f32> = Vec::with_capacity(ans.len());
        for &(d, o) in ans {
            if o != obj_id || !d.is_finite() {
                return Ok((DetectedMotion::Deforming, asked));
            }
            errs.push(d.abs());
        }
        errs.sort_unstable_by(f32::total_cmp);
        let p99 = errs[(errs.len() * 99 / 100).min(errs.len() - 1)];
        let max_e = *errs.last().unwrap_or(&0.0);
        worst_err = worst_err.max(max_e);
        if p99 > strict_p99 || max_e > strict_max {
            return Ok((DetectedMotion::Deforming, asked));
        }
    }

    // Reverse check: map coarse inside points from every moment back into moment 0.
    let mut rev_flat: Vec<Vec3> = Vec::new();
    let mut rev_ranges: Vec<(usize, usize, f32)> = Vec::new();
    for (k, cm) in coarse.iter().enumerate().skip(1) {
        let start = rev_flat.len();
        let (tk, qk) = poses[k];
        for &p in &cm.inside_points {
            rev_flat.push(apply_rigid_inv(p, pivot, tk, qk));
        }
        rev_ranges.push((start, rev_flat.len(), cm.step));
    }
    if !rev_flat.is_empty() {
        asked += rev_flat.len();
        let rev_ans = field.ask_at(&[(&moments[0], rev_flat.as_slice())], |d, o| (d, o))?.remove(0);
        for (start, end, step) in rev_ranges {
            let limit = 1.25 * step;
            if rev_ans[start..end]
                .iter()
                .any(|&(d, o)| o != obj_id || !d.is_finite() || d > limit)
            {
                return Ok((DetectedMotion::Deforming, asked));
            }
        }
    }

    // Pattern invariance check on 64 transformed points across all moments.
    let check_n = samples.len().min(64);
    let pat_qs: Vec<(&Moment, &[Vec3])> = moments[1..]
        .iter()
        .zip(&verify_pts)
        .map(|(m, pts)| (m, &pts[..check_n]))
        .collect();
    asked += check_n * n_other;
    let pats = field.pattern_at_many(&pat_qs)?;
    let pat_ok = pats.iter().all(|pm| {
        pm.iter().zip(&pat0[..check_n]).all(|(a, b)| {
            let d = sub(*a, *b);
            dot(d, d) <= 0.01 * 0.01
        })
    });
    if !pat_ok {
        return Ok((DetectedMotion::Deforming, asked));
    }

    Ok((
        DetectedMotion::Rigid {
            pivot,
            poses,
            max_error_m: worst_err,
        },
        asked,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rigid_pose_roundtrip_and_6x6_solver() {
        let pivot = [1.0, 2.0, 3.0];
        let t = [0.5, -0.25, 1.2];
        let q = turn_around([0.0, 0.0, 1.0], 0.7);
        let p = [2.3, 1.1, 3.8];
        let moved = apply_rigid(p, pivot, t, q);
        let back = apply_rigid_inv(moved, pivot, t, q);
        let diff = sub(back, p);
        assert!(dot(diff, diff).sqrt() < 1e-5, "{back:?} vs {p:?}");

        let mut a = [[0.0; 6]; 6];
        for i in 0..6 {
            a[i][i] = 2.0;
        }
        let b = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0];
        let x = solve_6x6(a, b).unwrap();
        for i in 0..6 {
            assert!((x[i] - (i + 1) as f64).abs() < 1e-9);
        }
    }
}
