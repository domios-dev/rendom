//! Feature-aligned overhang rim & strong-bend edge snapping, edge flipping, and
//! rim-protected simplification for `model clean`.
//!
//! Eliminates single-triangle saw-tooth zigzags along scroll rims, leaf lips,
//! cornices, and rock shelves by pulling vertices onto raw feature lines, flipping
//! diagonal edges to run along them, and spending triangle budget on rims while
//! saving triangles on calm faces.

use crate::check::shape;
use crate::from_views::{build_clean_mesh, mesh_from_pos_tris};
use crate::view::{AXES, View, raster_view};
use rayon::prelude::*;
use rendom_core::math::{Vec3, add, cross, dot, normalize, scale, sub};
use rendom_mesh::Mesh;
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy)]
struct FeatureSample {
    place: Vec3,
    normal: Vec3,
    tangent: Vec3,
}

pub(crate) struct FeatureCloud {
    inv_cell: f32,
    buckets: HashMap<[i32; 3], Vec<FeatureSample>>,
}

impl FeatureCloud {
    /// Extract overhang rim lines (from 10 orthographic views' depth jumps & silhouettes)
    /// and strong-bend crease edges (dihedral > 37 deg) from the raw heavy mesh.
    pub fn from_mesh(src: &Mesh, cell_size: f32) -> Self {
        let cell = cell_size.max(1e-4);
        let inv_cell = 1.0 / cell;
        let sz = src.size();
        let span = sz.into_iter().fold(0.0_f32, f32::max).max(1e-4);

        // 1. Multi-view overhang rims: 6 canonical axes + 4 diagonal 45-degree azimuth views.
        let diag = std::f32::consts::FRAC_1_SQRT_2;
        let mut views: Vec<[Vec3; 3]> = AXES
            .iter()
            .map(|&(_, across, down, toward)| [across, down, toward])
            .collect();
        views.push([[diag, diag, 0.0], [0.0, 0.0, -1.0], [diag, -diag, 0.0]]);
        views.push([[diag, -diag, 0.0], [0.0, 0.0, -1.0], [-diag, -diag, 0.0]]);
        views.push([[-diag, -diag, 0.0], [0.0, 0.0, -1.0], [-diag, diag, 0.0]]);
        views.push([[-diag, diag, 0.0], [0.0, 0.0, -1.0], [diag, diag, 0.0]]);

        const RIM_RASTER: u32 = 384;
        // Real overhang rims (scroll lips, leaf rims, cornice ledges, rock shelves), not fine stone grain.
        let drop_m = 0.022 * span;
        let view_samples: Vec<Vec<FeatureSample>> = views
            .par_iter()
            .map(|&axes| {
                let view = View::new(src, axes, RIM_RASTER);
                let img = raster_view(src, view);
                let n = RIM_RASTER as usize;
                let mut out = Vec::new();
                for y in 1..n - 1 {
                    for x in 1..n - 1 {
                        let i = y * n + x;
                        let s = img[i];
                        if s.face == u32::MAX {
                            continue;
                        }
                        let mut gx = 0.0_f32;
                        let mut gy = 0.0_f32;
                        let mut hit_rim = false;
                        for (dx, dy) in [(-1_i32, 0_i32), (1, 0), (0, -1), (0, 1)] {
                            let j = ((y as i32 + dy) as usize) * n + (x as i32 + dx) as usize;
                            let nb = img[j];
                            if nb.face == u32::MAX || (s.depth - nb.depth) > drop_m {
                                hit_rim = true;
                                gx += dx as f32;
                                gy += dy as f32;
                            }
                        }
                        if !hit_rim {
                            continue;
                        }
                        let tri = src.triangles[s.face as usize];
                        let cs = tri.map(|idx| src.corners[idx as usize]);
                        let place = add(
                            add(scale(cs[0].place, s.bary[0]), scale(cs[1].place, s.bary[1])),
                            scale(cs[2].place, s.bary[2]),
                        );
                        let raw_n = add(
                            add(
                                scale(cs[0].normal, s.bary[0]),
                                scale(cs[1].normal, s.bary[1]),
                            ),
                            scale(cs[2].normal, s.bary[2]),
                        );
                        let normal = if dot(raw_n, raw_n) > 1e-12 {
                            normalize(raw_n)
                        } else {
                            axes[2]
                        };
                        // Rim runs perpendicular to the 2D drop gradient in the image plane.
                        let gl = gx.hypot(gy);
                        let tan3 = if gl > 1e-4 {
                            let tx = -gy / gl;
                            let ty = gx / gl;
                            add(scale(axes[0], tx), scale(axes[1], ty))
                        } else {
                            axes[0]
                        };
                        let proj_t = sub(tan3, scale(normal, dot(tan3, normal)));
                        let tangent = if dot(proj_t, proj_t) > 1e-10 {
                            normalize(proj_t)
                        } else {
                            axes[0]
                        };
                        out.push(FeatureSample {
                            place,
                            normal,
                            tangent,
                        });
                    }
                }
                out
            })
            .collect();

        let mut cloud = Self {
            inv_cell,
            buckets: HashMap::new(),
        };
        let min_sep2 = (0.28 * cell) * (0.28 * cell);
        for batch in view_samples {
            for sample in batch {
                cloud.insert(sample, min_sep2);
            }
        }

        // 2. Strong-bend crease edges on `src` (dihedral > 50 deg, cos < 0.64).
        let mut weld_map: HashMap<[i64; 3], u32> = HashMap::with_capacity(src.corners.len());
        let mut welded_pos: Vec<Vec3> = Vec::new();
        let mut vid: Vec<u32> = Vec::with_capacity(src.corners.len());
        for c in &src.corners {
            let key = c.place.map(|v| (f64::from(v) * 100_000.0).round() as i64);
            let id = *weld_map.entry(key).or_insert_with(|| {
                let next = welded_pos.len() as u32;
                welded_pos.push(c.place);
                next
            });
            vid.push(id);
        }
        let mut edge_faces: HashMap<[u32; 2], Vec<Vec3>> = HashMap::new();
        for tri in &src.triangles {
            let [a, b, c] = tri.map(|i| vid[i as usize]);
            if a == b || b == c || c == a {
                continue;
            }
            let [pa, pb, pc] = [
                welded_pos[a as usize],
                welded_pos[b as usize],
                welded_pos[c as usize],
            ];
            let n = cross(sub(pb, pa), sub(pc, pa));
            let n2 = dot(n, n);
            if n2 <= 1e-22 {
                continue;
            }
            let un = scale(n, 1.0 / n2.sqrt());
            for [u, v] in [[a, b], [b, c], [c, a]] {
                let entry = edge_faces.entry([u.min(v), u.max(v)]).or_default();
                if entry.len() < 2 {
                    entry.push(un);
                }
            }
        }
        for ([u, v], fns) in edge_faces {
            if fns.len() == 2 && dot(fns[0], fns[1]) < 0.64 {
                let pa = welded_pos[u as usize];
                let pb = welded_pos[v as usize];
                let e = sub(pb, pa);
                let el = dot(e, e).sqrt();
                if el <= 1e-6 {
                    continue;
                }
                let tangent = scale(e, 1.0 / el);
                let avg_n = add(fns[0], fns[1]);
                let normal = if dot(avg_n, avg_n) > 1e-10 {
                    normalize(avg_n)
                } else {
                    fns[0]
                };
                let mid = scale(add(pa, pb), 0.5);
                cloud.insert(
                    FeatureSample {
                        place: mid,
                        normal,
                        tangent,
                    },
                    min_sep2,
                );
            }
        }
        cloud
    }

    fn key(&self, p: Vec3) -> [i32; 3] {
        [
            (p[0] * self.inv_cell).floor() as i32,
            (p[1] * self.inv_cell).floor() as i32,
            (p[2] * self.inv_cell).floor() as i32,
        ]
    }

    fn insert(&mut self, sample: FeatureSample, min_sep2: f32) {
        let k = self.key(sample.place);
        let bucket = self.buckets.entry(k).or_default();
        if bucket.len() >= 14 {
            return;
        }
        for existing in bucket.iter() {
            let d = sub(existing.place, sample.place);
            if dot(d, d) < min_sep2 {
                return;
            }
        }
        bucket.push(sample);
    }

    /// Nearest feature sample within `max_r` whose surface normal agrees with `n`
    /// (`dot > 0.05` prevents overhang vertices from snapping to dark rear walls).
    pub fn nearest(&self, p: Vec3, n: Vec3, max_r: f32) -> Option<(Vec3, Vec3, f32)> {
        let [cx, cy, cz] = self.key(p);
        let reach = (max_r * self.inv_cell).ceil() as i32;
        let reach = reach.clamp(1, 2);
        let mut best_d2 = max_r * max_r;
        let mut best: Option<(Vec3, Vec3)> = None;
        for dz in -reach..=reach {
            for dy in -reach..=reach {
                for dx in -reach..=reach {
                    let Some(bucket) = self.buckets.get(&[cx + dx, cy + dy, cz + dz]) else {
                        continue;
                    };
                    for s in bucket {
                        if dot(s.normal, n) < 0.05 {
                            continue;
                        }
                        let d = sub(s.place, p);
                        let d2 = dot(d, d);
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best = Some((s.place, s.tangent));
                        }
                    }
                }
            }
        }
        best.map(|(pt, tan)| (pt, tan, best_d2.sqrt()))
    }

    pub fn is_empty(&self) -> bool {
        self.buckets.is_empty()
    }
}

fn tri_normal_and_area2(a: Vec3, b: Vec3, c: Vec3) -> (Vec3, f32) {
    let n = cross(sub(b, a), sub(c, a));
    let a2 = dot(n, n);
    if a2 > 1e-22 {
        (scale(n, 1.0 / a2.sqrt()), a2)
    } else {
        ([0.0; 3], 0.0)
    }
}

fn min_tri_angle_cos(a: Vec3, b: Vec3, c: Vec3) -> f32 {
    let verts = [a, b, c];
    let mut max_cos = -1.0_f32;
    for i in 0..3 {
        let e1 = sub(verts[(i + 1) % 3], verts[i]);
        let e2 = sub(verts[(i + 2) % 3], verts[i]);
        let l1 = dot(e1, e1).sqrt();
        let l2 = dot(e2, e2).sqrt();
        if l1 <= 1e-9 || l2 <= 1e-9 {
            return 1.0;
        }
        let cs = (dot(e1, e2) / (l1 * l2)).clamp(-1.0, 1.0);
        max_cos = max_cos.max(cs);
    }
    max_cos
}

fn vertex_normals(pos: &[Vec3], tris: &[[u32; 3]]) -> Vec<Vec3> {
    let mut v_nrm = vec![[0.0_f32; 3]; pos.len()];
    for t in tris {
        let [a, b, c] = t.map(|i| pos[i as usize]);
        let n = cross(sub(b, a), sub(c, a));
        for &i in t {
            v_nrm[i as usize] = add(v_nrm[i as usize], n);
        }
    }
    for n in &mut v_nrm {
        let l2 = dot(*n, *n);
        if l2 > 1e-20 {
            *n = scale(*n, 1.0 / l2.sqrt());
        } else {
            *n = [0.0, 0.0, 1.0];
        }
    }
    v_nrm
}

/// Pull mesh vertices cleanly onto raw overhang rims & strong-bend creases, then
/// flip diagonal interior edges so mesh edges run ALONG the rim lines rather than
/// zigzagging across them. Returns a per-vertex `is_rim` mask.
pub(crate) fn align_mesh_to_features(
    pos: &mut [Vec3],
    tris: &mut [[u32; 3]],
    features: &FeatureCloud,
    edge_scale: f32,
) -> Vec<bool> {
    let n_verts = pos.len();
    let mut is_rim = vec![false; n_verts];
    if features.is_empty() || n_verts == 0 || tris.is_empty() {
        return is_rim;
    }
    let mut rim_tan = vec![[0.0_f32; 3]; n_verts];

    let pull_pass = |pos: &mut [Vec3],
                     tris: &[[u32; 3]],
                     is_rim: &mut [bool],
                     rim_tan: &mut [Vec3],
                     search_r: f32,
                     max_move: f32| {
        let v_nrm = vertex_normals(pos, tris);
        let mut inc: Vec<Vec<usize>> = vec![Vec::new(); pos.len()];
        for (fi, t) in tris.iter().enumerate() {
            for &v in t {
                inc[v as usize].push(fi);
            }
        }
        // Compute target rim positions in parallel.
        let targets: Vec<Option<(Vec3, Vec3)>> = (0..pos.len())
            .into_par_iter()
            .map(|vi| {
                features
                    .nearest(pos[vi], v_nrm[vi], search_r)
                    .map(|(fp, tan, _)| (fp, tan))
            })
            .collect();
        // Apply safely one vertex at a time so no incident triangle ever flips or collapses.
        for (vi, target) in targets.into_iter().enumerate() {
            let Some((fp, tan)) = target else {
                continue;
            };
            is_rim[vi] = true;
            rim_tan[vi] = tan;
            let delta = sub(fp, pos[vi]);
            let dlen = dot(delta, delta).sqrt();
            if dlen < 1e-6 {
                continue;
            }
            let clamped = scale(delta, dlen.min(max_move) / dlen);
            let old_p = pos[vi];
            let old_tris: Vec<(Vec3, f32, f32)> = inc[vi]
                .iter()
                .map(|&fi| {
                    let [a, b, c] = tris[fi].map(|idx| pos[idx as usize]);
                    let (n, a2) = tri_normal_and_area2(a, b, c);
                    (n, a2, min_tri_angle_cos(a, b, c))
                })
                .collect();
            let angle_limit_cos = 12.0_f32.to_radians().cos();
            for frac in [1.0_f32, 0.5] {
                let cand = add(old_p, scale(clamped, frac));
                pos[vi] = cand;
                let ok = inc[vi].iter().zip(&old_tris).all(|(&fi, &(old_n, old_a2, old_cos))| {
                    let [a, b, c] = tris[fi].map(|idx| pos[idx as usize]);
                    let (new_n, new_a2) = tri_normal_and_area2(a, b, c);
                    let new_cos = min_tri_angle_cos(a, b, c);
                    new_a2 > old_a2 * 0.25
                        && dot(new_n, old_n) > 0.45
                        && new_cos <= old_cos.max(angle_limit_cos)
                });
                if ok {
                    break;
                }
                pos[vi] = old_p;
            }
        }
    };

    // Phase 1: Pull vertices onto nearby rim/bend lines (2 passes).
    for _ in 0..2 {
        pull_pass(
            pos,
            tris,
            &mut is_rim,
            &mut rim_tan,
            0.85 * edge_scale,
            0.60 * edge_scale,
        );
    }

    // Phase 2: Flip diagonal interior edges so edges run ALONG rim lines (4 passes).
    let max_cos_min_angle = 10.0_f32.to_radians().cos();
    for _pass in 0..4 {
        let mut edge_faces: HashMap<[u32; 2], Vec<(usize, u32)>> = HashMap::new();
        let mut edge_set: HashSet<[u32; 2]> = HashSet::with_capacity(tris.len() * 2);
        for (fi, t) in tris.iter().enumerate() {
            for k in 0..3 {
                let u = t[k];
                let v = t[(k + 1) % 3];
                let opp = t[(k + 2) % 3];
                let key = [u.min(v), u.max(v)];
                edge_set.insert(key);
                edge_faces.entry(key).or_default().push((fi, opp));
            }
        }
        let v_nrm = vertex_normals(pos, tris);
        let mut touched = vec![false; tris.len()];
        let mut flipped = 0usize;

        for ([a, b], list) in &edge_faces {
            if list.len() != 2 {
                continue;
            }
            let (f0, c) = list[0];
            let (f1, d) = list[1];
            if touched[f0] || touched[f1] || c == d {
                continue;
            }
            let cd_key = [c.min(d), c.max(d)];
            if edge_set.contains(&cd_key) {
                continue;
            }
            let both_ab = is_rim[*a as usize] && is_rim[*b as usize];
            let both_cd = is_rim[c as usize] && is_rim[d as usize];
            let any_cd = is_rim[c as usize] || is_rim[d as usize];
            if both_ab || !any_cd {
                continue;
            }

            // Preserve consistent outward winding for the two flipped triangles.
            let t0 = tris[f0];
            let ab_in_t0 = (t0[0] == *a && t0[1] == *b)
                || (t0[1] == *a && t0[2] == *b)
                || (t0[2] == *a && t0[0] == *b);
            let (new_t0, new_t1) = if ab_in_t0 {
                ([*a, d, c], [*b, c, d])
            } else {
                ([*a, c, d], [*b, d, c])
            };
            let (old_n0, _) = tri_normal_and_area2(
                pos[tris[f0][0] as usize],
                pos[tris[f0][1] as usize],
                pos[tris[f0][2] as usize],
            );
            let (old_n1, _) = tri_normal_and_area2(
                pos[tris[f1][0] as usize],
                pos[tris[f1][1] as usize],
                pos[tris[f1][2] as usize],
            );
            let old_avg = add(old_n0, old_n1);
            if dot(old_avg, old_avg) <= 1e-12 {
                continue;
            }
            let old_avg = normalize(old_avg);
            let (new_n0, new_a0) = tri_normal_and_area2(
                pos[new_t0[0] as usize],
                pos[new_t0[1] as usize],
                pos[new_t0[2] as usize],
            );
            let (new_n1, new_a1) = tri_normal_and_area2(
                pos[new_t1[0] as usize],
                pos[new_t1[1] as usize],
                pos[new_t1[2] as usize],
            );
            if new_a0 <= 1e-20 || new_a1 <= 1e-20 {
                continue;
            }
            if dot(new_n0, old_avg) < 0.30
                || dot(new_n1, old_avg) < 0.30
                || dot(new_n0, new_n1) < -0.25
            {
                continue;
            }
            let old_cos = min_tri_angle_cos(
                pos[tris[f0][0] as usize],
                pos[tris[f0][1] as usize],
                pos[tris[f0][2] as usize],
            )
            .max(min_tri_angle_cos(
                pos[tris[f1][0] as usize],
                pos[tris[f1][1] as usize],
                pos[tris[f1][2] as usize],
            ));
            let new_cos = min_tri_angle_cos(
                pos[new_t0[0] as usize],
                pos[new_t0[1] as usize],
                pos[new_t0[2] as usize],
            )
            .max(min_tri_angle_cos(
                pos[new_t1[0] as usize],
                pos[new_t1[1] as usize],
                pos[new_t1[2] as usize],
            ));
            if new_cos > max_cos_min_angle && new_cos > old_cos {
                continue;
            }

            // Compare feature alignment of diagonal (c, d) vs current edge (a, b).
            let dir_ab = normalize(sub(pos[*b as usize], pos[*a as usize]));
            let dir_cd = normalize(sub(pos[d as usize], pos[c as usize]));
            let mid_ab = scale(add(pos[*a as usize], pos[*b as usize]), 0.5);
            let mid_cd = scale(add(pos[c as usize], pos[d as usize]), 0.5);
            let n_ab = normalize(add(v_nrm[*a as usize], v_nrm[*b as usize]));
            let n_cd = normalize(add(v_nrm[c as usize], v_nrm[d as usize]));
            let d_ab = features
                .nearest(mid_ab, n_ab, 1.5 * edge_scale)
                .map_or(1.5 * edge_scale, |(_, _, dist)| dist);
            let d_cd = features
                .nearest(mid_cd, n_cd, 1.5 * edge_scale)
                .map_or(1.5 * edge_scale, |(_, _, dist)| dist);

            let ref_tan = if is_rim[c as usize] {
                rim_tan[c as usize]
            } else {
                rim_tan[d as usize]
            };
            let align_ab = dot(dir_ab, ref_tan).abs();
            let align_cd = dot(dir_cd, ref_tan).abs();

            let should_flip = (both_cd && d_cd <= d_ab * 1.15)
                || (any_cd && align_cd > align_ab + 0.22 && d_cd < d_ab * 0.85);
            if should_flip {
                tris[f0] = new_t0;
                tris[f1] = new_t1;
                edge_set.remove(&[*a, *b]);
                edge_set.insert(cd_key);
                touched[f0] = true;
                touched[f1] = true;
                flipped += 1;
            }
        }
        if flipped == 0 {
            break;
        }
    }

    // Phase 3: Final precision pull along newly aligned rim edges.
    pull_pass(
        pos,
        tris,
        &mut is_rim,
        &mut rim_tan,
        0.70 * edge_scale,
        0.40 * edge_scale,
    );
    is_rim
}

/// Tag vertices on an arbitrary mesh that lie on raw feature/overhang rim lines.
pub(crate) fn tag_rim_vertices(mesh: &Mesh, features: &FeatureCloud, tol: f32) -> Vec<bool> {
    if features.is_empty() {
        return vec![false; mesh.corners.len()];
    }
    mesh.corners
        .par_iter()
        .map(|c| features.nearest(c.place, c.normal, tol).is_some())
        .collect()
}

/// One staged meshopt QEM step with 4-attribute rim protection (`[nx, ny, nz, is_rim]`),
/// spending triangles along overhang rims & bends while aggressively thinning calm faces.
fn simplify_stage_with_rims(
    input: &Mesh,
    is_rim: &[bool],
    target_triangles: usize,
) -> Option<Mesh> {
    use meshopt::{SimplifyOptions, VertexDataAdapter};

    let original = shape(input);
    if original.triangles <= target_triangles {
        return Some(input.clone());
    }
    let places: Vec<Vec3> = input.corners.iter().map(|c| c.place).collect();
    let mut attrs = Vec::with_capacity(places.len() * 4);
    for (i, c) in input.corners.iter().enumerate() {
        let r = if is_rim.get(i).copied().unwrap_or(false) {
            1.0_f32
        } else {
            0.0_f32
        };
        attrs.extend_from_slice(&[c.normal[0], c.normal[1], c.normal[2], r]);
    }
    let adapter = VertexDataAdapter::new(bytemuck::cast_slice(&places), 12, 0).ok()?;
    let longest = original.size_m.into_iter().fold(0.0_f32, f32::max).max(1e-4);
    let source: Vec<u32> = input.triangles.as_flattened().to_vec();
    let target_indices = target_triangles.max(100) * 3;
    // Weight on the 4th (rim) attribute protects rim lines while still allowing
    // collinear edge collapses along straight rims and free thinning on calm faces.
    let attr_weights = [
        0.020 * longest,
        0.020 * longest,
        0.020 * longest,
        0.055 * longest,
    ];
    let mut locks = vec![false; places.len()];

    for attempt in 0..6 {
        let err_frac = match attempt {
            0..=1 => 0.035_f32,
            2..=3 => 0.065,
            _ => 0.12,
        };
        let mut out_err = 0.0_f32;
        let result = meshopt::simplify_with_attributes_and_locks(
            &source,
            &adapter,
            &attrs,
            &attr_weights,
            16,
            &locks,
            target_indices,
            longest * err_frac,
            SimplifyOptions::ErrorAbsolute
                | SimplifyOptions::LockBorder
                | SimplifyOptions::PreserveFolds
                | SimplifyOptions::Regularize,
            Some(&mut out_err),
        );
        if result.len() < 12 {
            continue;
        }
        let mut edge_normals: HashMap<[u32; 2], Vec<Vec3>> = HashMap::new();
        let mut clean_tris = Vec::with_capacity(result.len() / 3);
        let mut bad_verts = Vec::new();
        for tri in result.chunks_exact(3) {
            if tri[0] == tri[1] || tri[1] == tri[2] || tri[2] == tri[0] {
                bad_verts.extend_from_slice(tri);
                continue;
            }
            let [a, b, c] = [
                places[tri[0] as usize],
                places[tri[1] as usize],
                places[tri[2] as usize],
            ];
            let n = cross(sub(b, a), sub(c, a));
            let n2 = dot(n, n);
            if n2 <= 1e-22 {
                bad_verts.extend_from_slice(tri);
                continue;
            }
            let unit_n = scale(n, 1.0 / n2.sqrt());
            for [u, v] in [[tri[0], tri[1]], [tri[1], tri[2]], [tri[2], tri[0]]] {
                edge_normals
                    .entry([u.min(v), u.max(v)])
                    .or_default()
                    .push(unit_n);
            }
            clean_tris.push([tri[0], tri[1], tri[2]]);
        }
        // Only reject true flipped back-to-back hairpins (>148 deg, dot < -0.85), never valid
        // 90-135 deg overhang rock shelves or carved scroll rims!
        let fold_dot = -0.85_f32;
        let mut topology_bad = false;
        let mut hairpin_edges = 0usize;
        for ([u, v], fns) in &edge_normals {
            if fns.len() != 2 {
                topology_bad = true;
                bad_verts.push(*u);
                bad_verts.push(*v);
            } else if dot(fns[0], fns[1]) < fold_dot {
                hairpin_edges += 1;
                bad_verts.push(*u);
                bad_verts.push(*v);
            }
        }
        if !topology_bad && (hairpin_edges == 0 || attempt >= 3) && !clean_tris.is_empty() {
            let candidate = build_clean_mesh(places.clone(), clean_tris);
            let st = shape(&candidate);
            if st.closed
                && st.boundary_edges == 0
                && st.non_manifold_edges == 0
                && st.degenerate_faces == 0
            {
                return Some(candidate);
            }
        }
        let mut newly_locked = 0usize;
        let mut bad_set = HashSet::with_capacity(bad_verts.len());
        for v in bad_verts {
            bad_set.insert(v);
            if !locks[v as usize] {
                locks[v as usize] = true;
                newly_locked += 1;
            }
        }
        for tri in &input.triangles {
            if tri.iter().any(|v| bad_set.contains(v)) {
                for &v in tri {
                    if !locks[v as usize] {
                        locks[v as usize] = true;
                        newly_locked += 1;
                    }
                }
            }
        }
        if newly_locked == 0 && attempt >= 2 {
            break;
        }
    }
    None
}

/// Mean edge length of a triangle mesh (used to scale feature-snapping tolerances).
pub(crate) fn mean_edge_length(mesh: &Mesh) -> f32 {
    if mesh.triangles.is_empty() {
        return 0.01;
    }
    let mut sum = 0.0_f64;
    let mut count = 0usize;
    for t in &mesh.triangles {
        let [a, b, c] = t.map(|i| mesh.corners[i as usize].place);
        for e in [sub(b, a), sub(c, b), sub(a, c)] {
            sum += f64::from(dot(e, e).sqrt());
            count += 1;
        }
    }
    (sum / count.max(1) as f64) as f32
}

/// Smooth ONLY non-rim (calm) vertices via volume-preserving Taubin passes while
/// keeping every rim vertex strictly pinned to its raw overhang/crease line.
/// Eliminates micro-slivers and QEM facets on calm surfaces so UV charts merge cleanly.
fn smooth_calm_vertices(pos: &mut [Vec3], tris: &[[u32; 3]], is_rim: &[bool], passes: u32) {
    let n = pos.len();
    if n == 0 || tris.is_empty() {
        return;
    }
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
    for t in tris {
        for [a, b] in [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]] {
            adj[a as usize].push(b);
            adj[b as usize].push(a);
        }
    }
    for list in &mut adj {
        list.sort_unstable();
        list.dedup();
    }
    let mut buf = pos.to_vec();
    let step = |src: &[Vec3], dst: &mut [Vec3], w: f32| {
        for i in 0..n {
            if is_rim.get(i).copied().unwrap_or(false) || adj[i].is_empty() {
                dst[i] = src[i];
                continue;
            }
            let mut avg = [0.0_f32; 3];
            for &j in &adj[i] {
                avg = add(avg, src[j as usize]);
            }
            let lap = sub(scale(avg, 1.0 / adj[i].len() as f32), src[i]);
            dst[i] = add(src[i], scale(lap, w));
        }
    };
    for _ in 0..passes {
        step(pos, &mut buf, 0.30);
        step(&buf, pos, -0.31);
    }
}

/// Progressive rim-protected simplification + final feature-edge snapping & flipping.
pub(crate) fn simplify_organic_with_features(
    input: &Mesh,
    features: &FeatureCloud,
    target_triangles: usize,
) -> Option<Mesh> {
    let mut current = input.clone();
    if current.triangles.len() <= target_triangles {
        return None;
    }
    for _stage in 0..10 {
        let cur = current.triangles.len();
        if cur <= target_triangles * 105 / 100 {
            break;
        }
        let mel = mean_edge_length(&current);
        let is_rim = tag_rim_vertices(&current, features, 0.70 * mel);
        let mut stepped = None;
        for ratio in [0.42_f32, 0.62, 0.78] {
            let step_target = target_triangles.max((cur as f32 * ratio).round() as usize);
            if step_target >= cur {
                continue;
            }
            if let Some(next) = simplify_stage_with_rims(&current, &is_rim, step_target)
                && next.triangles.len() < cur
            {
                stepped = Some(next);
                break;
            }
        }
        match stepped {
            Some(next) => current = next,
            None => break,
        }
    }
    if current.triangles.len() < input.triangles.len() {
        // Final edge-flip & rim snap pass at the target triangle density, followed by
        // calm-only smoothing (rim vertices stay strictly pinned to the raw overhang lines).
        let mel = mean_edge_length(&current);
        let mut pos: Vec<Vec3> = current.corners.iter().map(|c| c.place).collect();
        let mut tris = current.triangles.clone();
        let is_rim = align_mesh_to_features(&mut pos, &mut tris, features, 0.70 * mel);
        smooth_calm_vertices(&mut pos, &tris, &is_rim, 2);
        let aligned = mesh_from_pos_tris(pos, tris);
        let st = shape(&aligned);
        if st.closed && st.boundary_edges == 0 && st.non_manifold_edges == 0 {
            Some(aligned)
        } else {
            Some(current)
        }
    } else {
        None
    }
}
