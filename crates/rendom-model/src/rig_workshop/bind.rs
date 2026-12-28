//! Universal CPU geodesic Laplacian skinning for any mesh + skeleton.
//!
//! Uses multi-source surface-geodesic distances (Dijkstra over welded mesh edges) seeded around
//! each bone segment, followed by edge-only Laplacian smoothing and strict left/right midline guards.
//! Because distances travel *along the surface*, flaring coats never bleed onto forearms and inner
//! thighs/fingers never bleed across air gaps.

use super::joints::{
    bone_side_oriented, detect_bilateral_left_x_sign, rest_world_matrices, skeleton_midline_x,
};
use rayon::prelude::*;
use rendom_core::math::{Vec3, add, dot, scale, sub};
use rendom_mesh::{Mesh, Skeleton, SkinWeight};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

pub(crate) fn pos_key(p: Vec3) -> [u32; 3] {
    p.map(|v| if v == 0.0 { 0 } else { v.to_bits() })
}

/// Welded skin vertex graph so UV seam duplicates share identical weights.
pub(crate) struct WeldedGraph {
    pub corner_to_unique: Vec<usize>,
    pub unique_pos: Vec<Vec3>,
    pub unique_normal: Vec<Vec3>,
    /// `(neighbour_unique_idx, edge_length_m)`
    pub adj: Vec<Vec<(usize, f32)>>,
}

impl WeldedGraph {
    pub fn build(mesh: &Mesh) -> Self {
        let mut key_to_unique: HashMap<[u32; 3], usize> = HashMap::new();
        let mut corner_to_unique = Vec::with_capacity(mesh.corners.len());
        let mut unique_pos: Vec<Vec3> = Vec::new();
        let mut unique_normal: Vec<Vec3> = Vec::new();
        let mut counts: Vec<u32> = Vec::new();

        for c in &mesh.corners {
            let k = pos_key(c.place);
            let u = *key_to_unique.entry(k).or_insert_with(|| {
                let id = unique_pos.len();
                unique_pos.push(c.place);
                unique_normal.push([0.0; 3]);
                counts.push(0);
                id
            });
            corner_to_unique.push(u);
            unique_normal[u] = add(unique_normal[u], c.normal);
            counts[u] += 1;
        }
        for (n, &cnt) in unique_normal.iter_mut().zip(&counts) {
            if cnt > 0 {
                let len = dot(*n, *n).sqrt();
                if len > 1e-8 {
                    *n = scale(*n, 1.0 / len);
                }
            }
        }

        let nu = unique_pos.len();
        let mut edge_sets: Vec<Vec<(usize, f32)>> = vec![Vec::new(); nu];
        for tri in &mesh.triangles {
            let [a, b, c] = tri.map(|i| corner_to_unique[i as usize]);
            for (p, q) in [(a, b), (b, c), (c, a)] {
                if p != q {
                    let d = sub(unique_pos[p], unique_pos[q]);
                    let len = dot(d, d).sqrt().max(1e-5);
                    if !edge_sets[p].iter().any(|&(nb, _)| nb == q) {
                        edge_sets[p].push((q, len));
                    }
                    if !edge_sets[q].iter().any(|&(nb, _)| nb == p) {
                        edge_sets[q].push((p, len));
                    }
                }
            }
        }
        Self {
            corner_to_unique,
            unique_pos,
            unique_normal,
            adj: edge_sets,
        }
    }
}

#[derive(Clone, Copy)]
struct HeapItem {
    dist: f32,
    node: usize,
}
impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits() && self.node == other.node
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other.dist.total_cmp(&self.dist).then(self.node.cmp(&other.node))
    }
}

pub(crate) fn point_segment_dist(p: Vec3, a: Vec3, b: Vec3) -> (f32, Vec3) {
    let ab = sub(b, a);
    let len2 = dot(ab, ab);
    if len2 < 1e-12 {
        let d = sub(p, a);
        return (dot(d, d).sqrt(), a);
    }
    let t = (dot(sub(p, a), ab) / len2).clamp(0.0, 1.0);
    let q = [a[0] + ab[0] * t, a[1] + ab[1] * t, a[2] + ab[2] * t];
    let d = sub(p, q);
    (dot(d, d).sqrt(), q)
}

pub(crate) fn top_k_normalized(row: &[f32], max_k: usize, drop_thresh: f32) -> SkinWeight {
    let k_limit = max_k.clamp(1, 4);
    let mut pairs: Vec<(usize, f32)> = row
        .iter()
        .enumerate()
        .filter(|&(_, &w)| w.is_finite() && w > drop_thresh.max(1e-6))
        .map(|(i, &w)| (i, w))
        .collect();
    if pairs.is_empty() {
        // Keep the single largest positive finite weight even if below drop_thresh.
        if let Some((i, &w)) = row
            .iter()
            .enumerate()
            .filter(|&(_, &w)| w.is_finite() && w > 0.0)
            .max_by(|a, b| a.1.total_cmp(b.1))
        {
            pairs.push((i, w));
        }
    }
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    pairs.truncate(k_limit);
    let sum: f32 = pairs.iter().map(|(_, w)| *w).sum();
    if pairs.is_empty() || sum <= 1e-12 {
        return SkinWeight {
            joints: [0, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        };
    }
    let mut joints = [0u16; 4];
    let mut weights = [0.0f32; 4];
    for (k, &(ji, w)) in pairs.iter().enumerate() {
        joints[k] = ji as u16;
        weights[k] = w / sum;
    }
    let actual: f32 = weights.iter().sum();
    weights[0] += 1.0 - actual;
    SkinWeight { joints, weights }
}

/// Bone segment geometry in rest pose.
pub(crate) struct BoneSeg {
    pub start: Vec3,
    pub end: Vec3,
    pub side: i8,
    pub is_origin_root: bool,
}

pub(crate) fn build_bone_segments(skel: &Skeleton, mesh: &Mesh) -> Vec<BoneSeg> {
    let worlds = rest_world_matrices(skel);
    let n_joints = skel.joints.len();
    let span = mesh.size();
    let max_span = span[0].max(span[1]).max(span[2]).max(1e-4);
    let mid_x = skeleton_midline_x(skel, mesh);

    let mut node_to_joint: HashMap<u32, usize> = HashMap::new();
    for (ji, j) in skel.joints.iter().enumerate() {
        node_to_joint.insert(j.node, ji);
    }
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n_joints];
    for (ji, j) in skel.joints.iter().enumerate() {
        let mut p = skel.nodes[j.node as usize].parent;
        while let Some(pn) = p {
            if let Some(&pji) = node_to_joint.get(&pn) {
                children[pji].push(ji);
                break;
            }
            p = skel.nodes[pn as usize].parent;
        }
    }

    let jpos: Vec<Vec3> = skel
        .joints
        .iter()
        .map(|j| {
            let w = &worlds[j.node as usize];
            [w[3][0] as f32, w[3][1] as f32, w[3][2] as f32]
        })
        .collect();

    let left_x_sign = detect_bilateral_left_x_sign(skel, mesh);
    (0..n_joints)
        .map(|ji| {
            let a = jpos[ji];
            let b = if children[ji].is_empty() {
                a
            } else if children[ji].len() == 1 {
                jpos[children[ji][0]]
            } else {
                // For branching joints (pelvis/chest), average child positions weighted slightly toward joint.
                let mut sum = [0.0f32; 3];
                for &ch in &children[ji] {
                    sum = add(sum, jpos[ch]);
                }
                let mean = scale(sum, 1.0 / children[ji].len() as f32);
                add(a, scale(sub(mean, a), 0.5))
            };
            let ab = sub(b, a);
            let length = dot(ab, ab).sqrt();
            let side = bone_side_oriented(&skel.joints[ji].name, a[0] - mid_x, span[0], left_x_sign);
            // Detect a floor-level non-deforming `root` node (like canonical root at Z=min with pelvis child).
            let lower_name = skel.joints[ji].name.to_ascii_lowercase();
            let is_origin_root = n_joints > 2
                && (lower_name == "root" || lower_name == "armature")
                && children[ji].len() == 1
                && (a[2] - mesh.bounds[0][2]).abs() < max_span * 0.08
                && length > max_span * 0.25;
            BoneSeg {
                start: a,
                end: b,
                side,
                is_origin_root,
            }
        })
        .collect()
}

/// Bind `mesh` to `skel` using surface-geodesic multi-source Dijkstra + edge-only Laplacian smoothing.
///
/// Replaces `mesh.skeleton` with a fully populated [`Skeleton`] whose weights sum to `1.0`,
/// have zero unweighted corners, and obey strict left/right symmetry guards.
pub fn bind_skeleton_geodesic(mesh: &mut Mesh, skel: &Skeleton, smooth_passes: u32) {
    let n_joints = skel.joints.len();
    if n_joints == 0 || mesh.corners.is_empty() {
        return;
    }

    let graph = WeldedGraph::build(mesh);
    let nu = graph.unique_pos.len();
    let segs = build_bone_segments(skel, mesh);
    let span = mesh.size();
    let max_span = span[0].max(span[1]).max(span[2]).max(1e-4);
    let mid_x = skeleton_midline_x(skel, mesh);
    let midline_guard = (span[0] * 0.015).max(0.006);
    let left_x_sign = detect_bilateral_left_x_sign(skel, mesh);

    let wrong_side = |side: i8, dx: f32| -> bool {
        if left_x_sign == 0.0 || side == 0 {
            return false;
        }
        let sdx = dx * left_x_sign;
        (side > 0 && sdx < -midline_guard) || (side < 0 && sdx > midline_guard)
    };

    // Precompute per-vertex best Euclidean bone distance so each bone only seeds vertices that
    // actually belong near THAT bone (never seeding across an air gap into another limb or coat hem!).
    let vertex_best_euc: Vec<f32> = (0..nu)
        .into_par_iter()
        .map(|vi| {
            let p = graph.unique_pos[vi];
            let dx = p[0] - mid_x;
            let mut best = f32::INFINITY;
            for seg in &segs {
                if seg.is_origin_root || wrong_side(seg.side, dx) {
                    continue;
                }
                let (d, q) = point_segment_dist(p, seg.start, seg.end);
                let radial = sub(p, q);
                let rlen = dot(radial, radial).sqrt();
                let penalty = if rlen > 1e-5 {
                    let align = dot(scale(radial, 1.0 / rlen), graph.unique_normal[vi]);
                    if align < -0.15 { 1.0 + (-align - 0.15) * 2.5 } else { 1.0 }
                } else {
                    1.0
                };
                best = best.min(d * penalty);
            }
            best
        })
        .collect();

    // Step 1: Per-bone multi-source surface-geodesic Dijkstra along connected mesh edges ONLY.
    let bone_geodesic: Vec<Vec<f32>> = (0..n_joints)
        .into_par_iter()
        .map(|bi| {
            let seg = &segs[bi];
            if seg.is_origin_root {
                return vec![f32::INFINITY; nu];
            }
            let mut euc = vec![f32::INFINITY; nu];
            let mut min_euc = f32::INFINITY;
            for vi in 0..nu {
                let p = graph.unique_pos[vi];
                let dx = p[0] - mid_x;
                if wrong_side(seg.side, dx) {
                    continue;
                }
                let (d, q) = point_segment_dist(p, seg.start, seg.end);
                let radial = sub(p, q);
                let rlen = dot(radial, radial).sqrt();
                let facing_penalty = if rlen > 1e-5 {
                    let align = dot(scale(radial, 1.0 / rlen), graph.unique_normal[vi]);
                    if align < -0.15 {
                        1.0 + (-align - 0.15) * 2.5
                    } else {
                        1.0
                    }
                } else {
                    1.0
                };
                let eff = d * facing_penalty;
                euc[vi] = eff;
                if eff < min_euc {
                    min_euc = eff;
                }
            }

            if !min_euc.is_finite() {
                return vec![f32::INFINITY; nu];
            }

            // Seed ONLY vertices that are closest (within 15% + tiny margin) to THIS bone, so a forearm
            // never grabs a flaring coat hem or chest!
            let seed_margin = max_span * 0.012;
            let mut dist = vec![f32::INFINITY; nu];
            let mut heap = BinaryHeap::new();
            for vi in 0..nu {
                if euc[vi] <= vertex_best_euc[vi] * 1.12 + seed_margin
                    && euc[vi] <= min_euc * 2.2 + max_span * 0.06
                {
                    dist[vi] = euc[vi];
                    heap.push(HeapItem { dist: euc[vi], node: vi });
                }
            }
            // Guarantee at least the single closest vertex seeds this bone.
            if heap.is_empty()
                && let Some((vi, &d)) = euc
                    .iter()
                    .enumerate()
                    .filter(|(_, d)| d.is_finite())
                    .min_by(|a, b| a.1.total_cmp(b.1))
            {
                dist[vi] = d;
                heap.push(HeapItem { dist: d, node: vi });
            }

            // Multi-source Dijkstra along connected mesh edges ONLY (never jumps air gaps!).
            while let Some(HeapItem { dist: d, node: u }) = heap.pop() {
                if d > dist[u] {
                    continue;
                }
                for &(nb, edge_len) in &graph.adj[u] {
                    let dx = graph.unique_pos[nb][0] - mid_x;
                    if wrong_side(seg.side, dx) {
                        continue;
                    }
                    let nd = d + edge_len;
                    if nd < dist[nb] {
                        dist[nb] = nd;
                        heap.push(HeapItem { dist: nd, node: nb });
                    }
                }
            }
            dist
        })
        .collect();

    // Step 2: Convert uniform-scale geodesic distances into smooth initial bone weights.
    let char_scale = (max_span * 0.045).max(1e-4);
    let mut weights_dense: Vec<Vec<f32>> = (0..nu)
        .into_par_iter()
        .map(|vi| {
            let p = graph.unique_pos[vi];
            let dx = p[0] - mid_x;
            let mut eff_dists = vec![f32::INFINITY; n_joints];
            let mut min_eff = f32::INFINITY;
            for bi in 0..n_joints {
                let seg = &segs[bi];
                if seg.is_origin_root || wrong_side(seg.side, dx) {
                    continue;
                }
                let gd = bone_geodesic[bi][vi];
                if gd.is_finite() {
                    let scaled = gd / char_scale;
                    eff_dists[bi] = scaled;
                    if scaled < min_eff {
                        min_eff = scaled;
                    }
                }
            }
            if !min_eff.is_finite() {
                for bi in 0..n_joints {
                    let seg = &segs[bi];
                    if seg.is_origin_root || wrong_side(seg.side, dx) {
                        continue;
                    }
                    let (d, _) = point_segment_dist(p, seg.start, seg.end);
                    let scaled = d / char_scale;
                    eff_dists[bi] = scaled;
                    if scaled < min_eff {
                        min_eff = scaled;
                    }
                }
            }
            if !min_eff.is_finite() {
                for bi in 0..n_joints {
                    let seg = &segs[bi];
                    if seg.is_origin_root {
                        continue;
                    }
                    let (d, _) = point_segment_dist(p, seg.start, seg.end);
                    let scaled = d / char_scale;
                    eff_dists[bi] = scaled;
                    if scaled < min_eff {
                        min_eff = scaled;
                    }
                }
            }

            let mut row = vec![0.0f32; n_joints];
            let mut total = 0.0f32;
            for bi in 0..n_joints {
                if eff_dists[bi].is_finite() {
                    let delta = (eff_dists[bi] - min_eff).max(0.0);
                    let w = (-delta * 3.8).exp();
                    if w > 1e-4 {
                        row[bi] = w;
                        total += w;
                    }
                }
            }
            if total > 1e-12 {
                for s in &mut row {
                    *s /= total;
                }
            } else {
                let fallback = segs.iter().position(|s| !s.is_origin_root).unwrap_or(0);
                row[fallback] = 1.0;
            }
            row
        })
        .collect();

    // Step 3: Geodesic edge-only Laplacian smoothing.
    let sides: Vec<i8> = segs.iter().map(|s| s.side).collect();
    laplacian_smooth_dense(
        &mut weights_dense,
        &graph,
        &sides,
        mid_x,
        midline_guard,
        left_x_sign,
        smooth_passes,
        None,
    );

    // Step 4: Top-4 pruning & exact normalization per unique skin vertex.
    let unique_skin: Vec<SkinWeight> = weights_dense
        .iter()
        .map(|row| top_k_normalized(row, 4, 1e-4))
        .collect();

    let mut weights = Vec::with_capacity(mesh.corners.len());
    let mut rest_places = Vec::with_capacity(mesh.corners.len());
    let mut rest_normals = Vec::with_capacity(mesh.corners.len());
    for (ci, c) in mesh.corners.iter().enumerate() {
        rest_places.push(c.place);
        rest_normals.push(c.normal);
        weights.push(unique_skin[graph.corner_to_unique[ci]]);
    }

    let mut out_skel = skel.clone();
    out_skel.rest_places = rest_places;
    out_skel.rest_normals = rest_normals;
    out_skel.weights = weights;
    out_skel.skin_mode = rendom_mesh::SkinMode::Dual;
    mesh.skeleton = Some(out_skel);
}

/// Edge-only inverse-distance Laplacian smoothing over dense per-unique-vertex weight rows.
/// If `mask` is `Some`, only vertices where `mask[vi] == true` are modified.
pub(crate) fn laplacian_smooth_dense(
    weights_dense: &mut [Vec<f32>],
    graph: &WeldedGraph,
    bone_sides: &[i8],
    mid_x: f32,
    midline_guard: f32,
    left_x_sign: f32,
    passes: u32,
    mask: Option<&[bool]>,
) {
    let nu = weights_dense.len();
    if nu == 0 || passes == 0 {
        return;
    }
    let n_joints = weights_dense[0].len();
    let mut next_dense = weights_dense.to_vec();
    let blend = 0.45f32;

    for _ in 0..passes {
        for vi in 0..nu {
            if let Some(m) = mask
                && !m[vi]
            {
                next_dense[vi].copy_from_slice(&weights_dense[vi]);
                continue;
            }
            if graph.adj[vi].is_empty() {
                next_dense[vi].copy_from_slice(&weights_dense[vi]);
                continue;
            }
            let mut w_sum = 0.0f32;
            for &(_, len) in &graph.adj[vi] {
                w_sum += 1.0 / len.max(1e-4);
            }
            if w_sum <= 1e-12 {
                next_dense[vi].copy_from_slice(&weights_dense[vi]);
                continue;
            }
            let row = &mut next_dense[vi];
            for bi in 0..n_joints {
                let mut nb = 0.0f32;
                for &(ni, len) in &graph.adj[vi] {
                    nb += weights_dense[ni][bi] * (1.0 / len.max(1e-4));
                }
                row[bi] = weights_dense[vi][bi] * (1.0 - blend) + (nb / w_sum) * blend;
            }
            // Enforce strict L/R midline guard after smoothing (when bilateral).
            if left_x_sign != 0.0 {
                let sdx = (graph.unique_pos[vi][0] - mid_x) * left_x_sign;
                if sdx > midline_guard {
                    for bi in 0..n_joints {
                        if bone_sides[bi] < 0 {
                            row[bi] = 0.0;
                        }
                    }
                } else if sdx < -midline_guard {
                    for bi in 0..n_joints {
                        if bone_sides[bi] > 0 {
                            row[bi] = 0.0;
                        }
                    }
                }
            }
            // Renormalize row after guard.
            let s: f32 = row.iter().sum();
            if s > 1e-12 {
                for v in row.iter_mut() {
                    *v /= s;
                }
            }
        }
        weights_dense.swap_with_slice(&mut next_dense);
    }
}
