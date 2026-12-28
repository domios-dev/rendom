//! Cloth-region rig audit and one-command hanging-cloth weight healer (`model weights cloth`).
//!
//! Detects:
//! - Corners weighted to an arm/hand/finger bone that hang on the torso or coat/skirt along the
//!   connected mesh surface (including raw scans where a hanging hand/forearm is physically welded
//!   into a flaring coat hem).
//! - Wide hanging cloth (coats, skirts, capes) around the hips/thighs that should be simulated
//!   with RENDOM cloth for film motion.
//!
//! Heals:
//! - If an arm/hand is welded to the torso/coat below the armpit, cuts the narrow bridge seam,
//!   closes every newly opened loop with star-free ear-clipping caps (preserving watertightness
//!   and outward winding), and reports the cut in the JSON output.
//! - Recomputes hanging-cloth weights strictly from pelvis, spine, chest (with a soft armpit
//!   border), and thighs/shins — never from arms, hands, or fingers — and cleans the detached arm.

use super::bend::{BendPreset, stretched_edges_in_bends};
use super::bind::{
    BoneSeg, WeldedGraph, build_bone_segments, laplacian_smooth_dense, point_segment_dist,
    top_k_normalized,
};
use super::joints::{
    bone_side_oriented, detect_bilateral_left_x_sign, rest_world_matrices, skeleton_midline_x,
};
use super::weights::{RigCheck, check_rig};
use rayon::prelude::*;
use rendom_core::math::{Vec3, add, cross, dot, normalize, scale, sub};
use rendom_core::{Error, Failure};
use rendom_mesh::{BoneNode, Corner, Joint, Mesh, Part, Skeleton, SkinWeight};
use serde::Serialize;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};

fn rig_err(msg: impl Into<String>, next: &str) -> Error {
    Error::new(Failure::Refused, "model.rig", msg, next)
}

/// True for distal arm/hand/finger bones (below the shoulder/upper arm).
pub(crate) fn is_distal_arm_bone(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    n.contains("forearm")
        || n.contains("lowerarm")
        || n.contains("lower_arm")
        || n.contains("elbow")
        || n.contains("hand")
        || n.contains("wrist")
        || n.contains("thumb")
        || n.contains("index")
        || n.contains("middle")
        || n.contains("ring")
        || n.contains("pinky")
        || n.contains("finger")
}

/// True for upper-arm bones (excluding `clavicle` and `armature`).
pub(crate) fn is_upper_arm_bone(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    if n.contains("armature") || n.contains("clavicle") {
        return false;
    }
    n.contains("upper_arm")
        || n.contains("upperarm")
        || n == "arm_l"
        || n == "arm_r"
        || n == "leftarm"
        || n == "rightarm"
        || n.ends_with(":leftarm")
        || n.ends_with(":rightarm")
}

/// True for any arm, forearm, hand, or finger bone.
pub(crate) fn is_arm_bone(name: &str) -> bool {
    is_distal_arm_bone(name) || is_upper_arm_bone(name)
}

/// True for torso, hip, or thigh bones allowed to carry hanging cloth (coats, skirts, capes).
/// Never includes arms, hands, fingers, or shins/feet.
pub(crate) fn is_cloth_support_bone(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    if is_arm_bone(&n)
        || n == "root"
        || n == "armature"
        || n.contains("clavicle")
        || n.contains("neck")
        || n.contains("head")
        || n.contains("jaw")
        || n.contains("eye")
        || n.contains("ear")
        || n.contains("shin")
        || n.contains("calf")
        || n.contains("knee")
        || n.contains("foot")
        || n.contains("toe")
        || n.contains("ankle")
        || n.contains("heel")
    {
        return false;
    }
    n.contains("pelvis")
        || n.contains("hip")
        || n.contains("spine")
        || n.contains("chest")
        || n.contains("waist")
        || n.contains("torso")
        || n.contains("thigh")
        || n.contains("upleg")
        || n.contains("up_leg")
        || n.contains("skirt")
        || n.contains("coat")
        || n.contains("cape")
}

/// True for core trunk/pelvis/thigh bones (used as torso/skirt anchors).
fn is_trunk_or_thigh_bone(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    if is_arm_bone(&n) {
        return false;
    }
    n.contains("pelvis")
        || n.contains("hip")
        || n.contains("spine")
        || n.contains("chest")
        || n.contains("thigh")
        || n.contains("upleg")
}

fn is_pelvis_bone(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    n.contains("pelvis") || n == "hips" || n.ends_with(":hips")
}

fn is_thigh_bone(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    n.contains("thigh") || n.contains("upleg") || n.contains("up_leg")
}

fn is_shin_bone(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    n.contains("shin")
        || n.contains("calf")
        || n == "leftleg"
        || n == "rightleg"
        || n.ends_with(":leftleg")
        || n.ends_with(":rightleg")
}

fn is_hand_bone(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    (n.contains("hand") || n.contains("wrist"))
        && !n.contains("thumb")
        && !n.contains("index")
        && !n.contains("middle")
        && !n.contains("ring")
        && !n.contains("pinky")
}

fn is_forearm_bone(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    n.contains("forearm") || n.contains("lowerarm") || n.contains("lower_arm") || n.contains("elbow")
}

#[derive(Debug, Clone)]
struct ArmChainInfo {
    label: &'static str,
    bone_indices: Vec<usize>,
    upper_arm_z: f32,
    hand_pos: Vec3,
    min_hand_z: f32,
    armpit_z: f32,
    segments: Vec<(Vec3, Vec3)>,
}

fn collect_arm_chains(skel: &Skeleton, mesh: &Mesh, segs: &[BoneSeg]) -> Vec<ArmChainInfo> {
    let worlds = rest_world_matrices(skel);
    let jpos: Vec<Vec3> = skel
        .joints
        .iter()
        .map(|j| {
            let w = &worlds[j.node as usize];
            [w[3][0] as f32, w[3][1] as f32, w[3][2] as f32]
        })
        .collect();
    let span = mesh.size();
    let height = span[2].max(1e-4);
    let mid_x = skeleton_midline_x(skel, mesh);
    let left_x_sign = detect_bilateral_left_x_sign(skel, mesh);

    // Require pelvis/spine/thigh bones so we don't misclassify standalone hand rigs.
    let has_trunk = skel.joints.iter().any(|j| is_trunk_or_thigh_bone(&j.name));
    if !has_trunk {
        return Vec::new();
    }

    let mut out = Vec::new();
    for &(side, label) in &[(1i8, "L"), (-1i8, "R")] {
        let mut bone_indices = Vec::new();
        let mut upper_z: Option<f32> = None;
        let mut forearm_z: Option<f32> = None;
        let mut hand_pos: Option<Vec3> = None;
        let mut min_hand_z = f32::INFINITY;
        let mut segments = Vec::new();

        for (bi, j) in skel.joints.iter().enumerate() {
            if !is_arm_bone(&j.name) {
                continue;
            }
            let bside = bone_side_oriented(&j.name, jpos[bi][0] - mid_x, span[0], left_x_sign);
            if bside != side {
                continue;
            }
            bone_indices.push(bi);
            if is_upper_arm_bone(&j.name) {
                upper_z = Some(upper_z.map_or(jpos[bi][2], |z| z.max(jpos[bi][2])));
            }
            if is_forearm_bone(&j.name) {
                forearm_z = Some(jpos[bi][2]);
            }
            if is_hand_bone(&j.name) {
                hand_pos = Some(jpos[bi]);
            }
            min_hand_z = min_hand_z.min(jpos[bi][2]);
            segments.push((segs[bi].start, segs[bi].end));
        }

        if bone_indices.is_empty() {
            continue;
        }
        let u_z = upper_z.unwrap_or_else(|| {
            bone_indices
                .iter()
                .map(|&bi| jpos[bi][2])
                .fold(f32::NEG_INFINITY, f32::max)
        });
        let f_z = forearm_z.unwrap_or(u_z - 0.12 * height);
        let h_pos = hand_pos.unwrap_or_else(|| {
            let lowest = bone_indices
                .iter()
                .copied()
                .min_by(|&a, &b| jpos[a][2].total_cmp(&jpos[b][2]))
                .unwrap_or(bone_indices[0]);
            jpos[lowest]
        });
        // Anatomical armpit crease sits ~7.5% of height below the shoulder joint (above the elbow),
        // keeping the shoulder socket intact while separating any upper-arm/forearm/hand weld below it.
        let armpit_z = (u_z - 0.075 * height).max(f_z + 0.02 * height);

        out.push(ArmChainInfo {
            label,
            bone_indices,
            upper_arm_z: u_z,
            hand_pos: h_pos,
            min_hand_z,
            armpit_z,
            segments,
        });
    }
    out
}

fn body_segments(skel: &Skeleton, segs: &[BoneSeg]) -> Vec<(Vec3, Vec3)> {
    let mut out = Vec::new();
    for (bi, j) in skel.joints.iter().enumerate() {
        if is_cloth_support_bone(&j.name) && !segs[bi].is_origin_root {
            out.push((segs[bi].start, segs[bi].end));
        }
    }
    out
}

fn min_dist_to_segs(p: Vec3, segs: &[(Vec3, Vec3)]) -> f32 {
    let mut best = f32::INFINITY;
    for &(a, b) in segs {
        let (d, _) = point_segment_dist(p, a, b);
        if d < best {
            best = d;
        }
    }
    best
}

fn pelvis_anchor_pos(skel: &Skeleton, mesh: &Mesh) -> Vec3 {
    let worlds = rest_world_matrices(skel);
    for j in &skel.joints {
        if is_pelvis_bone(&j.name) {
            let w = &worlds[j.node as usize];
            return [w[3][0] as f32, w[3][1] as f32, w[3][2] as f32];
        }
    }
    mesh.middle()
}

fn nearest_unique_vertex(graph: &WeldedGraph, target: Vec3) -> Option<usize> {
    graph
        .unique_pos
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            let da = sub(**a, target);
            let db = sub(**b, target);
            dot(da, da).total_cmp(&dot(db, db))
        })
        .map(|(i, _)| i)
}

/// BFS over welded vertices strictly below `z_ceiling` starting from `seeds`.
fn bfs_below_z(graph: &WeldedGraph, seeds: &[usize], z_ceiling: f32) -> Vec<bool> {
    let nu = graph.unique_pos.len();
    let mut vis = vec![false; nu];
    let mut q = VecDeque::new();
    for &s in seeds {
        if s < nu && graph.unique_pos[s][2] < z_ceiling && !vis[s] {
            vis[s] = true;
            q.push_back(s);
        }
    }
    while let Some(u) = q.pop_front() {
        for &(nb, _) in &graph.adj[u] {
            if !vis[nb] && graph.unique_pos[nb][2] < z_ceiling {
                vis[nb] = true;
                q.push_back(nb);
            }
        }
    }
    vis
}

#[derive(Debug, Clone, Default)]
pub(crate) struct ArmClothAudit {
    pub bleed_corners: usize,
    pub welded_arm_sides: Vec<String>,
    pub worst_bone: Option<String>,
    pub worst_at_m: Option<Vec3>,
    pub hanging_cloth_detected: bool,
}

/// Audit a rigged mesh for:
/// 1. Corners weighted to an arm/hand/finger bone while hanging on the torso or coat/skirt along
///    the mesh surface (and whether an arm is physically welded to the coat below the armpit).
/// 2. Wide hanging cloth (coat/skirt/cape) around the hips/thighs for film cloth-sim advice.
pub(crate) fn audit_arm_cloth(mesh: &Mesh) -> ArmClothAudit {
    let Some(skel) = mesh.skeleton.as_ref() else {
        return ArmClothAudit::default();
    };
    let segs = build_bone_segments(skel, mesh);
    let arms = collect_arm_chains(skel, mesh, &segs);
    if arms.is_empty() {
        return ArmClothAudit::default();
    }

    let graph = WeldedGraph::build(mesh);
    let span = mesh.size();
    let height = span[2].max(1e-4);
    let mid_x = skeleton_midline_x(skel, mesh);
    let b_segs = body_segments(skel, &segs);
    let pelv_pos = pelvis_anchor_pos(skel, mesh);
    let pelv_v = nearest_unique_vertex(&graph, pelv_pos);

    // Build torso/pelvis/thigh seed vertices for surface walk below armpit.
    let global_armpit_z = arms
        .iter()
        .map(|a| a.armpit_z)
        .fold(f32::INFINITY, f32::min);
    let all_arm_segs: Vec<(Vec3, Vec3)> = arms.iter().flat_map(|a| a.segments.iter().copied()).collect();
    let mut body_seeds = Vec::new();
    if let Some(pv) = pelv_v {
        body_seeds.push(pv);
    }
    for (u, &p) in graph.unique_pos.iter().enumerate() {
        if p[2] < global_armpit_z - 0.02 * height {
            let db = min_dist_to_segs(p, &b_segs);
            let da = min_dist_to_segs(p, &all_arm_segs);
            if db < height * 0.08 && db < da * 0.75 {
                body_seeds.push(u);
            }
        }
    }

    let reached_body = bfs_below_z(&graph, &body_seeds, global_armpit_z);

    // Check which arms are physically welded to the torso/coat below their armpit.
    let mut welded_arm_sides = Vec::new();
    for arm in &arms {
        let arm_body_vis = bfs_below_z(&graph, &body_seeds, arm.armpit_z);
        if let Some(hv) = nearest_unique_vertex(&graph, arm.hand_pos)
            && graph.unique_pos[hv][2] < arm.armpit_z
            && arm_body_vis[hv]
        {
            welded_arm_sides.push(arm.label.to_owned());
        }
    }

    let arm_tube_r = (height * 0.052).clamp(0.042, 0.095);
    let min_hand_z = arms
        .iter()
        .map(|a| a.min_hand_z)
        .fold(f32::INFINITY, f32::min);

    let mut bleed_corners = 0usize;
    let mut bleed_by_bone: HashMap<usize, Vec<Vec3>> = HashMap::new();
    let n_joints = skel.joints.len();

    for (ci, sw) in skel.weights.iter().enumerate() {
        let u = graph.corner_to_unique[ci];
        let p = graph.unique_pos[u];
        if p[2] >= global_armpit_z {
            continue;
        }
        let mut arm_bi: Option<usize> = None;
        let mut arm_w = 0.0f32;
        let mut distal_w = 0.0f32;
        for k in 0..4 {
            let w = sw.weights[k];
            let ji = sw.joints[k] as usize;
            if w > 0.05 && ji < n_joints && is_arm_bone(&skel.joints[ji].name) {
                arm_w += w;
                if is_distal_arm_bone(&skel.joints[ji].name) {
                    distal_w += w;
                }
                if arm_bi.is_none() || w > sw.weights[0] {
                    arm_bi = Some(ji);
                }
            }
        }
        if arm_w <= 0.05 {
            continue;
        }
        let d_arm = min_dist_to_segs(p, &all_arm_segs);
        let on_body_surface = reached_body[u];
        // Flag if:
        // 1) Hanging on torso/skirt along the surface below armpit with distal arm/hand weight
        //    OR outside the arm tube OR below the fingertips, OR
        // 2) Far outside the arm tube below armpit regardless of connectivity.
        let is_bleed = (on_body_surface
            && (distal_w > 0.05 || d_arm > arm_tube_r || p[2] < min_hand_z - 0.02 * height))
            || d_arm > arm_tube_r * 1.35
            || p[2] < min_hand_z - 0.03 * height;
        if is_bleed {
            bleed_corners += 1;
            if let Some(bi) = arm_bi {
                bleed_by_bone.entry(bi).or_default().push(p);
            }
        }
    }

    let (worst_bone, worst_at_m) = bleed_by_bone
        .into_iter()
        .max_by_key(|(_, pts)| pts.len())
        .map(|(bi, pts)| {
            let mut sum = [0.0f32; 3];
            for &p in &pts {
                sum = add(sum, p);
            }
            let c = scale(sum, 1.0 / pts.len().max(1) as f32);
            (Some(skel.joints[bi].name.clone()), Some(c))
        })
        .unwrap_or((None, None));

    // Detect wide hanging cloth (coat/skirt/cape) around the hips & thighs.
    let hanging_cloth_detected = detect_hanging_cloth(skel, &graph, &b_segs, &all_arm_segs, mid_x, height);

    ArmClothAudit {
        bleed_corners,
        welded_arm_sides,
        worst_bone,
        worst_at_m,
        hanging_cloth_detected,
    }
}

fn detect_hanging_cloth(
    skel: &Skeleton,
    graph: &WeldedGraph,
    b_segs: &[(Vec3, Vec3)],
    arm_segs: &[(Vec3, Vec3)],
    mid_x: f32,
    height: f32,
) -> bool {
    let worlds = rest_world_matrices(skel);
    let mut thigh_positions = Vec::new();
    let mut shin_z = f32::INFINITY;
    let mut pelvis_z = None;
    for j in &skel.joints {
        let w = &worlds[j.node as usize];
        let p = [w[3][0] as f32, w[3][1] as f32, w[3][2] as f32];
        if is_pelvis_bone(&j.name) {
            pelvis_z = Some(p[2]);
        } else if is_thigh_bone(&j.name) {
            thigh_positions.push(p);
        } else if is_shin_bone(&j.name) {
            shin_z = shin_z.min(p[2]);
        }
    }
    let (Some(pz), true) = (pelvis_z, thigh_positions.len() >= 2 && shin_z.is_finite()) else {
        return false;
    };
    let thigh_gap = (thigh_positions[0][0] - thigh_positions[1][0]).abs();
    if thigh_gap < height * 0.03 {
        return false;
    }
    let z_mid_lo = shin_z + 0.25 * (pz - shin_z);
    let z_mid_hi = pz - 0.15 * (pz - shin_z);
    if z_mid_hi <= z_mid_lo {
        return false;
    }

    let mut midline_bridging_verts = 0usize;
    let mut flaring_verts = 0usize;
    for &p in &graph.unique_pos {
        if p[2] < z_mid_lo || p[2] > z_mid_hi {
            continue;
        }
        let db = min_dist_to_segs(p, b_segs);
        let da = min_dist_to_segs(p, arm_segs);
        if da < db * 0.65 && da < height * 0.05 {
            continue;
        }
        if (p[0] - mid_x).abs() < thigh_gap * 0.28 {
            midline_bridging_verts += 1;
        }
        if db > height * 0.105 {
            flaring_verts += 1;
        }
    }
    midline_bridging_verts >= 12 || flaring_verts >= 24
}

pub struct ClothSelection {
    pub part_name: Option<String>,
    pub box_aabb: Option<[f32; 6]>,
    pub cloth_bones: bool,
    pub drape: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct CoatClothChain {
    pub name: String,
    pub bones: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct WeightsClothReport {
    pub cut_welds: bool,
    pub cut_sides: Vec<String>,
    pub removed_bridge_triangles: usize,
    pub capped_loops: usize,
    pub added_cap_triangles: usize,
    pub draped_vertices: usize,
    pub reweighted_corners: usize,
    pub total_corners: usize,
    pub arm_cloth_bleed_corners: usize,
    pub left_right_bleed_corners: usize,
    pub unweighted_corners: usize,
    pub max_weight_sum_error: f32,
    pub bend_max_stretch: f32,
    pub bend_stretch_over_3_faces: usize,
    pub cloth_chains: Vec<CoatClothChain>,
    pub accepted: bool,
    pub note: String,
    pub todo: Vec<String>,
}

/// Trace closed boundary half-edge loops from a set of directed half-edges `(u -> v)`.
fn trace_boundary_loops(edges: &[(usize, usize)]) -> Vec<Vec<usize>> {
    let mut next_map: HashMap<usize, Vec<usize>> = HashMap::new();
    for &(u, v) in edges {
        next_map.entry(u).or_default().push(v);
    }
    let mut used: HashSet<(usize, usize)> = HashSet::new();
    let mut loops = Vec::new();
    for &(u0, v0) in edges {
        if used.contains(&(u0, v0)) {
            continue;
        }
        let mut chain = vec![u0, v0];
        used.insert((u0, v0));
        let mut cur = v0;
        let mut closed = false;
        while chain.len() <= edges.len() + 1 {
            if cur == u0 {
                closed = true;
                chain.pop(); // remove duplicate closing vertex
                break;
            }
            let Some(cands) = next_map.get(&cur) else {
                break;
            };
            let Some(&nxt) = cands.iter().find(|&&v| !used.contains(&(cur, v))) else {
                break;
            };
            used.insert((cur, nxt));
            chain.push(nxt);
            cur = nxt;
        }
        if closed && chain.len() >= 3 {
            loops.push(chain);
        }
    }
    loops
}

fn polygon_newell_normal(pts: &[Vec3]) -> Vec3 {
    let mut n = [0.0f32; 3];
    let m = pts.len();
    for i in 0..m {
        let a = pts[i];
        let b = pts[(i + 1) % m];
        n[0] += (a[1] - b[1]) * (a[2] + b[2]);
        n[1] += (a[2] - b[2]) * (a[0] + b[0]);
        n[2] += (a[0] - b[0]) * (a[1] + b[1]);
    }
    let len = dot(n, n).sqrt();
    if len > 1e-10 {
        scale(n, 1.0 / len)
    } else {
        [0.0, 0.0, 1.0]
    }
}

fn point_in_tri_2d(p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> bool {
    let cross2 = |o: [f32; 2], u: [f32; 2], v: [f32; 2]| {
        (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])
    };
    let c1 = cross2(a, b, p);
    let c2 = cross2(b, c, p);
    let c3 = cross2(c, a, p);
    let eps = -1e-6;
    c1 >= eps && c2 >= eps && c3 >= eps
}

/// Star-free 3D ear-clipping triangulation of a closed boundary loop.
///
/// Input `kept_loop` follows the kept-mesh boundary half-edges `u_0 -> u_1 -> ... -> u_{m-1}`.
/// We reverse it so every emitted triangle `(a, b, c)` shares the opposite half-edge direction
/// and keeps consistent outward manifold winding with zero central star vertex.
/// When `outward_hint` is non-zero, the loop projection plane and every emitted triangle are
/// checked against `outward_hint` so curved or U-shaped seam caps never face inward.
fn triangulate_loop_star_free(
    kept_loop: &[usize],
    unique_pos: &[Vec3],
    outward_hint: Vec3,
) -> (Vec<[usize; 3]>, Vec3) {
    let mut poly: Vec<usize> = kept_loop.iter().rev().copied().collect();
    let pts: Vec<Vec3> = poly.iter().map(|&u| unique_pos[u]).collect();
    let mut normal = polygon_newell_normal(&pts);
    let has_hint = dot(outward_hint, outward_hint) > 1e-8;
    if has_hint && dot(normal, outward_hint) < 0.0 {
        normal = scale(normal, -1.0);
        poly.reverse();
    }

    // Orthonormal 2D projection basis in the loop plane.
    let hint = if normal[0].abs() < 0.8 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let axis_u = normalize(cross(normal, hint));
    let axis_v = cross(normal, axis_u);
    let proj2 = |u_idx: usize| -> [f32; 2] {
        let p = unique_pos[u_idx];
        [dot(p, axis_u), dot(p, axis_v)]
    };

    let mut tris = Vec::with_capacity(poly.len().saturating_sub(2));
    while poly.len() > 3 {
        let m = poly.len();
        let mut best_ear: Option<(usize, f32)> = None;
        let mut fallback_ear: Option<(usize, f32)> = None;

        for i in 0..m {
            let prev = poly[(i + m - 1) % m];
            let cur = poly[i];
            let next = poly[(i + 1) % m];
            let pa = unique_pos[prev];
            let pb = unique_pos[cur];
            let pc = unique_pos[next];
            let e1 = sub(pb, pa);
            let e2 = sub(pc, pa);
            let tn = cross(e1, e2);
            let area2 = dot(tn, tn).sqrt();
            if area2 < 1e-10 {
                continue;
            }
            let align = dot(scale(tn, 1.0 / area2), normal);

            // Quality metric: minimum sine of triangle angles (prefers equilateral, avoids slivers).
            let l0 = dot(sub(pb, pa), sub(pb, pa)).sqrt().max(1e-6);
            let l1 = dot(sub(pc, pb), sub(pc, pb)).sqrt().max(1e-6);
            let l2 = dot(sub(pa, pc), sub(pa, pc)).sqrt().max(1e-6);
            let quality = (area2 / (l0 * l1 + l1 * l2 + l2 * l0)) * align.max(0.05);

            if fallback_ear.is_none_or(|(_, s)| align > s) {
                fallback_ear = Some((i, align));
            }
            if align <= 0.0 {
                continue;
            }
            let a2 = proj2(prev);
            let b2 = proj2(cur);
            let c2 = proj2(next);
            let mut contains_other = false;
            for j in 0..m {
                let v = poly[j];
                if v == prev || v == cur || v == next {
                    continue;
                }
                if point_in_tri_2d(proj2(v), a2, b2, c2) {
                    contains_other = true;
                    break;
                }
            }
            if !contains_other && best_ear.is_none_or(|(_, q)| quality > q) {
                best_ear = Some((i, quality));
            }
        }

        let pick = best_ear
            .or(fallback_ear)
            .map(|(i, _)| i)
            .unwrap_or(0);
        let prev = poly[(pick + m - 1) % m];
        let cur = poly[pick];
        let next = poly[(pick + 1) % m];
        tris.push([prev, cur, next]);
        poly.remove(pick);
    }
    if poly.len() == 3 {
        tris.push([poly[0], poly[1], poly[2]]);
    }
    (tris, normal)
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

/// Multi-source geodesic Dijkstra restricted to vertices where `allowed_vert[u]` is true,
/// for a subset of `allowed_bones`.
fn geodesic_distances_subset(
    graph: &WeldedGraph,
    segs: &[BoneSeg],
    allowed_bones: &[usize],
    allowed_vert: &[bool],
    mid_x: f32,
    midline_guard: f32,
    left_x_sign: f32,
    max_span: f32,
) -> HashMap<usize, Vec<f32>> {
    let nu = graph.unique_pos.len();
    let wrong_side = |side: i8, dx: f32| -> bool {
        if left_x_sign == 0.0 || side == 0 {
            return false;
        }
        let sdx = dx * left_x_sign;
        (side > 0 && sdx < -midline_guard) || (side < 0 && sdx > midline_guard)
    };

    // Per-vertex closest allowed bone distance so each bone only seeds vertices closest to it.
    let best_euc: Vec<f32> = (0..nu)
        .into_par_iter()
        .map(|vi| {
            if !allowed_vert[vi] {
                return f32::INFINITY;
            }
            let p = graph.unique_pos[vi];
            let dx = p[0] - mid_x;
            let mut best = f32::INFINITY;
            for &bi in allowed_bones {
                let seg = &segs[bi];
                if seg.is_origin_root || wrong_side(seg.side, dx) {
                    continue;
                }
                let (d, _) = point_segment_dist(p, seg.start, seg.end);
                best = best.min(d);
            }
            best
        })
        .collect();

    let pairs: Vec<(usize, Vec<f32>)> = allowed_bones
        .par_iter()
        .map(|&bi| {
            let seg = &segs[bi];
            if seg.is_origin_root {
                return (bi, vec![f32::INFINITY; nu]);
            }
            let mut euc = vec![f32::INFINITY; nu];
            let mut min_euc = f32::INFINITY;
            for vi in 0..nu {
                if !allowed_vert[vi] {
                    continue;
                }
                let p = graph.unique_pos[vi];
                let dx = p[0] - mid_x;
                if wrong_side(seg.side, dx) {
                    continue;
                }
                let (d, _) = point_segment_dist(p, seg.start, seg.end);
                euc[vi] = d;
                if d < min_euc {
                    min_euc = d;
                }
            }
            if !min_euc.is_finite() {
                return (bi, vec![f32::INFINITY; nu]);
            }
            let seed_margin = max_span * 0.015;
            let mut dist = vec![f32::INFINITY; nu];
            let mut heap = BinaryHeap::new();
            for vi in 0..nu {
                if allowed_vert[vi]
                    && euc[vi] <= best_euc[vi] * 1.15 + seed_margin
                    && euc[vi] <= min_euc * 2.4 + max_span * 0.08
                {
                    dist[vi] = euc[vi];
                    heap.push(HeapItem { dist: euc[vi], node: vi });
                }
            }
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
            while let Some(HeapItem { dist: d, node: u }) = heap.pop() {
                if d > dist[u] {
                    continue;
                }
                for &(nb, edge_len) in &graph.adj[u] {
                    if !allowed_vert[nb] {
                        continue;
                    }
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
            (bi, dist)
        })
        .collect();

    pairs.into_iter().collect()
}

/// Heal hanging cloth (coats, skirts, capes) in one command:
/// 1. If any arm/hand is physically welded to the torso/coat below the armpit, cut the bridge
///    triangles along the narrow seam and close every opened loop with star-free ear-clipping caps.
/// 2. Recompute hanging-cloth weights strictly from pelvis, spine, chest (soft armpit border),
///    and thighs/shins — never from arms, hands, or fingers — and clean any separated arm.
pub fn weights_cloth(
    mesh: &mut Mesh,
    sel: ClothSelection,
    smooth_passes: u32,
) -> Result<WeightsClothReport, Error> {
    let skel_orig = mesh
        .skeleton
        .as_ref()
        .ok_or_else(|| rig_err("this model has no skeleton", "rig the model first with `rendom model rig`"))?
        .clone();
    let segs = build_bone_segments(&skel_orig, mesh);
    let arms = collect_arm_chains(&skel_orig, mesh, &segs);
    let b_segs = body_segments(&skel_orig, &segs);
    if b_segs.is_empty() {
        return Err(rig_err(
            "no torso/pelvis/thigh bones found for cloth weighting",
            "rename joints canonically first with `rendom model joints rename IN.glb --canonical --out named.glb`",
        ));
    }

    let span = mesh.size();
    let height = span[2].max(1e-4);
    let mid_x = skeleton_midline_x(&skel_orig, mesh);
    let left_x_sign = detect_bilateral_left_x_sign(&skel_orig, mesh);
    let pelv_pos = pelvis_anchor_pos(&skel_orig, mesh);

    // -----------------------------------------------------------------------
    // Step 1: Detect welded arm-to-coat seams, cut bridges, and cap both sides.
    // -----------------------------------------------------------------------
    let mut cut_sides: Vec<String> = Vec::new();
    let mut removed_bridge_triangles = 0usize;
    let mut capped_loops = 0usize;
    let mut added_cap_triangles = 0usize;
    let mut active_cut_z: f32 = arms
        .iter()
        .map(|a| a.armpit_z)
        .fold(f32::INFINITY, f32::min);

    for arm in &arms {
        let graph = WeldedGraph::build(mesh);
        let nu = graph.unique_pos.len();
        let Some(pelv_v) = nearest_unique_vertex(&graph, pelv_pos) else {
            continue;
        };
        let Some(hand_v) = nearest_unique_vertex(&graph, arm.hand_pos) else {
            continue;
        };
        if graph.unique_pos[hand_v][2] >= arm.armpit_z {
            continue;
        }
        let body_vis = bfs_below_z(&graph, &[pelv_v], arm.armpit_z);
        if !body_vis[hand_v] {
            continue; // Arm is already cleanly separated from the coat!
        }

        // Cut bridges up to just above `arm.armpit_z` (`z_cut = upper_arm_z - 0.06 * height`) so
        // the entire arm below the armpit crease separates cleanly from the torso and coat, leaving
        // only pure arm/body loops or a clean 2-transition armpit crease slit.
        let base_r = (height * 0.039).clamp(0.035, 0.085);
        let z_cut_top = (arm.upper_arm_z - 0.060 * height).max(arm.armpit_z + 0.015 * height);
        let mut chosen_cut: Option<(Vec<bool>, f32, Vec<bool>)> = None;

        'search: for r_step in 0..3 {
            let r_arm = base_r + (r_step as f32) * (height * 0.007);
            let mut is_arm = vec![false; nu];
            for (u, &p) in graph.unique_pos.iter().enumerate() {
                if p[2] < arm.upper_arm_z + 0.03 * height {
                    let da = min_dist_to_segs(p, &arm.segments);
                    let db = min_dist_to_segs(p, &b_segs);
                    if da < r_arm && da < db * 0.95 {
                        is_arm[u] = true;
                    }
                }
            }
            for z_step in 0..3 {
                let z_cut = z_cut_top - (z_step as f32) * (height * 0.015);
                if z_cut <= arm.hand_pos[2] + 0.03 * height {
                    break;
                }
                let mut remove_tri = vec![false; mesh.triangles.len()];
                for (ti, tri) in mesh.triangles.iter().enumerate() {
                    let us = tri.map(|ci| graph.corner_to_unique[ci as usize]);
                    let min_z = us
                        .iter()
                        .map(|&u| graph.unique_pos[u][2])
                        .fold(f32::INFINITY, f32::min);
                    if min_z >= z_cut {
                        continue;
                    }
                    let na = us.iter().filter(|&&u| is_arm[u]).count();
                    if na > 0 && na < 3 {
                        remove_tri[ti] = true;
                    }
                }
                // Verify hand_v is completely severed from pelv_v below `arm.armpit_z`.
                let check_z = arm.armpit_z.min(z_cut);
                let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nu];
                for (ti, tri) in mesh.triangles.iter().enumerate() {
                    if remove_tri[ti] {
                        continue;
                    }
                    let us = tri.map(|ci| graph.corner_to_unique[ci as usize]);
                    for (a, b) in [(us[0], us[1]), (us[1], us[2]), (us[2], us[0])] {
                        if graph.unique_pos[a][2] < check_z && graph.unique_pos[b][2] < check_z {
                            adj[a].push(b);
                            adj[b].push(a);
                        }
                    }
                }
                let mut vis = vec![false; nu];
                let mut q = VecDeque::new();
                vis[hand_v] = true;
                q.push_back(hand_v);
                while let Some(u) = q.pop_front() {
                    for &nb in &adj[u] {
                        if !vis[nb] {
                            vis[nb] = true;
                            q.push_back(nb);
                        }
                    }
                }
                if vis[pelv_v] {
                    continue;
                }
                chosen_cut = Some((remove_tri, z_cut, is_arm.clone()));
                break 'search;
            }
        }

        let Some((remove_tri, z_cut, is_arm)) = chosen_cut else {
            continue;
        };
        active_cut_z = active_cut_z.min(z_cut - 0.005 * height);

        // Record original half-edges and representative corner/part per unique vertex.
        let mut orig_he: HashSet<(usize, usize)> = HashSet::new();
        let mut unique_rep_corner: Vec<usize> = vec![0; nu];
        for (ci, &u) in graph.corner_to_unique.iter().enumerate() {
            unique_rep_corner[u] = ci;
        }
        let mut tri_part: Vec<usize> = vec![0; mesh.triangles.len()];
        for (pi, part) in mesh.parts.iter().enumerate() {
            let start = part.first as usize;
            let end = (start + part.count as usize).min(mesh.triangles.len());
            for tp in &mut tri_part[start..end] {
                *tp = pi;
            }
        }
        let mut kept_he_part: HashMap<(usize, usize), usize> = HashMap::new();
        for (ti, tri) in mesh.triangles.iter().enumerate() {
            let us = tri.map(|ci| graph.corner_to_unique[ci as usize]);
            for (a, b) in [(us[0], us[1]), (us[1], us[2]), (us[2], us[0])] {
                orig_he.insert((a, b));
                if !remove_tri[ti] {
                    kept_he_part.insert((a, b), tri_part[ti]);
                }
            }
        }

        // Remove bridge triangles, grouped by original part so `mesh.parts` stays valid.
        let mut per_part_tris: Vec<Vec<[u32; 3]>> = vec![Vec::new(); mesh.parts.len().max(1)];
        let mut removed_here = 0usize;
        for (ti, &tri) in mesh.triangles.iter().enumerate() {
            if remove_tri[ti] {
                removed_here += 1;
            } else {
                let pi = tri_part.get(ti).copied().unwrap_or(0).min(per_part_tris.len() - 1);
                per_part_tris[pi].push(tri);
            }
        }
        if removed_here == 0 {
            continue;
        }

        // Trace all newly opened boundary loops.
        // - Pure arm loops and pure body loops are capped directly (star-free ear clipping).
        // - A 2-transition armpit-slit loop (arm chain + body chain meeting at the armpit crease)
        //   is split into its pure arm chain (capped on the inner arm), its pure body chain
        //   (capped on the side of the torso/coat), plus 2 tiny armpit-crease bridge triangles
        //   at the top of the slit — keeping the mesh 100% watertight while keeping arm and coat
        //   completely separated below the armpit!
        let new_boundary: Vec<(usize, usize)> = kept_he_part
            .keys()
            .copied()
            .filter(|&(u, v)| !kept_he_part.contains_key(&(v, u)) && orig_he.contains(&(v, u)))
            .collect();
        let raw_loops = trace_boundary_loops(&new_boundary);

        let unique_rep_normals: Vec<Vec3> = (0..nu)
            .map(|u| mesh.corners[unique_rep_corner[u]].normal)
            .collect();
        let loop_outward_hint = |loop_verts: &[usize]| -> Vec3 {
            let mut acc = [0.0f32; 3];
            for &u in loop_verts {
                let n = unique_rep_normals[u];
                acc[0] += n[0];
                acc[1] += n[1];
                acc[2] += n[2];
            }
            let len = dot(acc, acc).sqrt();
            if len > 1e-6 {
                scale(acc, 1.0 / len)
            } else {
                [0.0, 0.0, 0.0]
            }
        };

        let max_part_idx = per_part_tris.len() - 1;
        let mut added_here = 0usize;
        let mut emit_cap_tri = |part_idx: usize, ua: usize, ub: usize, uc: usize, outward_ref: Vec3| {
            let pa = graph.unique_pos[ua];
            let pb = graph.unique_pos[ub];
            let pc = graph.unique_pos[uc];
            let raw_n = cross(sub(pb, pa), sub(pc, pa));
            let raw_len = dot(raw_n, raw_n).sqrt();
            let (v0, v1, v2, tri_n) = if raw_len > 1e-10 {
                let gn = scale(raw_n, 1.0 / raw_len);
                if dot(outward_ref, outward_ref) > 1e-8 && dot(gn, outward_ref) < 0.0 {
                    (ua, uc, ub, scale(gn, -1.0))
                } else {
                    (ua, ub, uc, gn)
                }
            } else {
                let fallback = if dot(outward_ref, outward_ref) > 1e-8 {
                    normalize(outward_ref)
                } else {
                    [0.0, 0.0, 1.0]
                };
                (ua, ub, uc, fallback)
            };
            let mut new_tri = [0u32; 3];
            for (slot, u) in [v0, v1, v2].into_iter().enumerate() {
                let rep = mesh.corners[unique_rep_corner[u]];
                let c = Corner {
                    place: graph.unique_pos[u],
                    normal: tri_n,
                    uv: rep.uv,
                    colour: rep.colour,
                };
                let idx = mesh.corners.len() as u32;
                mesh.corners.push(c);
                if let Some(skel) = &mut mesh.skeleton {
                    skel.rest_places.push(c.place);
                    skel.rest_normals.push(c.normal);
                    skel.weights.push(SkinWeight::default());
                }
                if !mesh.patterns.is_empty() {
                    let pat = mesh
                        .patterns
                        .get(unique_rep_corner[u])
                        .copied()
                        .unwrap_or(c.place);
                    mesh.patterns.push(pat);
                }
                new_tri[slot] = idx;
            }
            per_part_tris[part_idx].push(new_tri);
            added_here += 1;
        };

        for lp in &raw_loops {
            let part_idx = kept_he_part
                .get(&(lp[0], lp[1]))
                .copied()
                .unwrap_or(0)
                .min(max_part_idx);
            let m = lp.len();
            let arm_cnt = lp.iter().filter(|&&u| is_arm[u]).count();
            if arm_cnt == 0 || arm_cnt == m {
                // Pure arm-only or pure body-only loop: cap directly with outward normal orientation!
                let hint = loop_outward_hint(lp);
                let (cap_tris, cap_n) = triangulate_loop_star_free(lp, &graph.unique_pos, hint);
                let ref_n = if dot(hint, hint) > 1e-8 { hint } else { cap_n };
                for [ua, ub, uc] in cap_tris {
                    emit_cap_tri(part_idx, ua, ub, uc, ref_n);
                }
                capped_loops += 1;
            } else {
                // Split mixed armpit-slit loop at transitions between `is_arm` and `!is_arm`.
                let mut transitions = Vec::new();
                for i in 0..m {
                    if is_arm[lp[i]] != is_arm[lp[(i + 1) % m]] {
                        transitions.push(i);
                    }
                }
                if transitions.len() == 2 {
                    let (t0, t1) = (transitions[0], transitions[1]);
                    let mut seg_a = Vec::new();
                    let mut idx_c = (t0 + 1) % m;
                    loop {
                        seg_a.push(lp[idx_c]);
                        if idx_c == t1 {
                            break;
                        }
                        idx_c = (idx_c + 1) % m;
                    }
                    let mut seg_b = Vec::new();
                    let mut idx_c = (t1 + 1) % m;
                    loop {
                        seg_b.push(lp[idx_c]);
                        if idx_c == t0 {
                            break;
                        }
                        idx_c = (idx_c + 1) % m;
                    }
                    // Cap each pure side loop separately (zero cross-edges below armpit!).
                    for seg in [&seg_a, &seg_b] {
                        if seg.len() >= 3 {
                            let hint = loop_outward_hint(seg);
                            let (cap_tris, cap_n) =
                                triangulate_loop_star_free(seg, &graph.unique_pos, hint);
                            let ref_n = if dot(hint, hint) > 1e-8 { hint } else { cap_n };
                            for [ua, ub, uc] in cap_tris {
                                emit_cap_tri(part_idx, ua, ub, uc, ref_n);
                            }
                            capped_loops += 1;
                        }
                    }
                    // Close the tiny armpit-crease transition quad at the top of the slit:
                    let q0 = lp[(t0 + 1) % m];
                    let q1 = lp[t0];
                    let q2 = lp[(t1 + 1) % m];
                    let q3 = lp[t1];
                    let q_hint = loop_outward_hint(&[q0, q1, q2, q3]);
                    let qn = if dot(q_hint, q_hint) > 1e-8 {
                        q_hint
                    } else {
                        polygon_newell_normal(&[
                            graph.unique_pos[q0],
                            graph.unique_pos[q1],
                            graph.unique_pos[q2],
                            graph.unique_pos[q3],
                        ])
                    };
                    if q0 != q1 && q1 != q2 && q2 != q0 {
                        emit_cap_tri(part_idx, q0, q1, q2, qn);
                    }
                    if q0 != q2 && q2 != q3 && q3 != q0 {
                        emit_cap_tri(part_idx, q0, q2, q3, qn);
                    }
                }
            }
        }

        // Rebuild flat `mesh.triangles` and `mesh.parts`.
        mesh.triangles.clear();
        let mut new_parts = Vec::with_capacity(mesh.parts.len());
        for (pi, part) in mesh.parts.iter().enumerate() {
            let first = mesh.triangles.len() as u32;
            let tris = &per_part_tris[pi];
            mesh.triangles.extend_from_slice(tris);
            if !tris.is_empty() {
                new_parts.push(Part {
                    node: part.node.clone(),
                    material: part.material,
                    first,
                    count: tris.len() as u32,
                    cut: part.cut,
                });
            }
        }
        mesh.parts = new_parts;
        removed_bridge_triangles += removed_here;
        added_cap_triangles += added_here;
        cut_sides.push(arm.label.to_owned());
    }

    // Compact any unused corners after bridge removal so rest buffers stay clean and tight.
    if removed_bridge_triangles > 0 {
        compact_mesh_corners(mesh);
    }

    // -----------------------------------------------------------------------
    // Step 1.5 (optional `--drape`): Relax wind-blown / asymmetrically flared hanging coats,
    // capes, or skirts into a natural, left-right symmetric gravity-draped heavy-wool silhouette
    // (preserving vertical arc length and smooth normals) BEFORE re-weighting and placing chains.
    // -----------------------------------------------------------------------
    let draped_vertices = if sel.drape {
        drape_hanging_cloth(mesh, &skel_orig, &arms, &b_segs, mid_x, left_x_sign, active_cut_z)
    } else {
        0
    };

    // -----------------------------------------------------------------------
    // Step 2: Re-weight hanging cloth strictly from pelvis, spine, chest, and thighs
    // (never from arm/hand/finger bones), with soft armpit border, and clean detached arms.
    // -----------------------------------------------------------------------
    let skel = mesh.skeleton.as_ref().unwrap().clone();
    let span = mesh.size();
    let height = span[2].max(1e-4);
    let max_span = span[0].max(span[1]).max(span[2]).max(1e-4);
    let mid_x = skeleton_midline_x(&skel, mesh);
    let midline_guard = (span[0] * 0.015).max(0.008);
    let left_x_sign = detect_bilateral_left_x_sign(&skel, mesh);
    let n_joints = skel.joints.len();
    let graph = WeldedGraph::build(mesh);
    let nu = graph.unique_pos.len();
    let sides: Vec<i8> = segs.iter().map(|s| s.side).collect();

    // Start from existing weights on welded vertices.
    let mut dense = vec![vec![0.0f32; n_joints]; nu];
    for (ci, sw) in skel.weights.iter().enumerate() {
        let u = graph.corner_to_unique[ci];
        for k in 0..4 {
            let w = sw.weights[k];
            let ji = sw.joints[k] as usize;
            if w.is_finite() && w > 0.0 && ji < n_joints {
                dense[u][ji] += w;
            }
        }
    }
    for row in &mut dense {
        let s: f32 = row.iter().sum();
        if s > 1e-12 {
            for v in row.iter_mut() {
                *v /= s;
            }
        }
    }

    let cloth_bones: Vec<usize> = skel
        .joints
        .iter()
        .enumerate()
        .filter(|(bi, j)| is_cloth_support_bone(&j.name) && !segs[*bi].is_origin_root)
        .map(|(bi, _)| bi)
        .collect();
    let is_cloth_bone_flag: Vec<bool> = (0..n_joints)
        .map(|bi| cloth_bones.contains(&bi))
        .collect();
    let is_arm_bone_flag: Vec<bool> = skel
        .joints
        .iter()
        .map(|j| is_arm_bone(&j.name))
        .collect();
    let pelvis_bi = skel.joints.iter().position(|j| is_pelvis_bone(&j.name));

    let global_armpit_z = active_cut_z.min(
        arms.iter()
            .map(|a| a.armpit_z)
            .fold(f32::INFINITY, f32::min),
    );
    let shoulder_z = arms
        .iter()
        .map(|a| a.upper_arm_z)
        .fold(f32::NEG_INFINITY, f32::max);
    let all_arm_segs: Vec<(Vec3, Vec3)> = arms.iter().flat_map(|a| a.segments.iter().copied()).collect();

    // Build explicit or auto-detected cloth vertex mask.
    let mut cloth_mask = vec![false; nu];
    let explicit_sel = sel.part_name.is_some() || sel.box_aabb.is_some();
    if let Some(pname) = &sel.part_name {
        let mut found = false;
        for part in &mesh.parts {
            if part.node.eq_ignore_ascii_case(pname)
                || mesh
                    .materials
                    .get(part.material as usize)
                    .is_some_and(|m| m.name.eq_ignore_ascii_case(pname))
            {
                found = true;
                let start = part.first as usize;
                let end = (start + part.count as usize).min(mesh.triangles.len());
                for tri in &mesh.triangles[start..end] {
                    for &ci in tri {
                        cloth_mask[graph.corner_to_unique[ci as usize]] = true;
                    }
                }
            }
        }
        if !found {
            let avail: Vec<_> = mesh.parts.iter().map(|p| p.node.as_str()).collect();
            return Err(rig_err(
                format!("unknown part \"{pname}\""),
                &format!("available parts: {}", avail.join(", ")),
            ));
        }
    } else if let Some([x0, y0, z0, x1, y1, z1]) = sel.box_aabb {
        let (lo, hi) = (
            [x0.min(x1), y0.min(y1), z0.min(z1)],
            [x0.max(x1), y0.max(y1), z0.max(z1)],
        );
        for (u, &p) in graph.unique_pos.iter().enumerate() {
            if p[0] >= lo[0]
                && p[0] <= hi[0]
                && p[1] >= lo[1]
                && p[1] <= hi[1]
                && p[2] >= lo[2]
                && p[2] <= hi[2]
            {
                cloth_mask[u] = true;
            }
        }
    } else {
        // Auto-detect: everything reachable on the torso/skirt/legs surface from pelvis below
        // armpit (arms are now cleanly detached below armpit!).
        let mut seeds = Vec::new();
        if let Some(pv) = nearest_unique_vertex(&graph, pelv_pos) {
            seeds.push(pv);
        }
        for (u, &p) in graph.unique_pos.iter().enumerate() {
            if p[2] < global_armpit_z - 0.02 * height {
                let db = min_dist_to_segs(p, &b_segs);
                let da = min_dist_to_segs(p, &all_arm_segs);
                if db < height * 0.08 && db < da * 0.75 {
                    seeds.push(u);
                }
            }
        }
        let body_below = bfs_below_z(&graph, &seeds, global_armpit_z);
        for u in 0..nu {
            if body_below[u] {
                cloth_mask[u] = true;
            }
        }
    }

    // Identify detached arm vertices below armpit (for clean arm re-weighting after weld cut).
    let mut arm_masks: Vec<(usize, Vec<bool>)> = Vec::new();
    for (ai, arm) in arms.iter().enumerate() {
        if let Some(hv) = nearest_unique_vertex(&graph, arm.hand_pos)
            && graph.unique_pos[hv][2] < arm.armpit_z
        {
            let vis = bfs_below_z(&graph, &[hv], arm.armpit_z);
            let mut m = vec![false; nu];
            for u in 0..nu {
                if vis[u] && !cloth_mask[u] {
                    m[u] = true;
                }
            }
            if m.iter().any(|&b| b) {
                arm_masks.push((ai, m));
            }
        }
    }

    // Re-weight cloth vertices using geodesic distances strictly from cloth-support bones!
    let cloth_geo = geodesic_distances_subset(
        &graph,
        &segs,
        &cloth_bones,
        &cloth_mask,
        mid_x,
        midline_guard,
        left_x_sign,
        max_span,
    );

    // Find pelvis/shin Z band & thigh X span to identify continuous coat/skirt cloth bridging
    // across the midline between the thighs (so walk stride and squat twist never create a sharp
    // `thigh_L <-> thigh_R` cliff edge down the front or back of a coat/skirt!).
    let worlds = rest_world_matrices(&skel);
    let mut shin_z = f32::INFINITY;
    let mut thigh_xs = Vec::new();
    for j in &skel.joints {
        let p = [
            worlds[j.node as usize][3][0] as f32,
            worlds[j.node as usize][3][1] as f32,
            worlds[j.node as usize][3][2] as f32,
        ];
        if is_shin_bone(&j.name) {
            shin_z = shin_z.min(p[2]);
        } else if is_thigh_bone(&j.name) {
            thigh_xs.push(p[0]);
        }
    }
    let knee_z = if shin_z.is_finite() {
        shin_z
    } else {
        pelv_pos[2] - 0.25 * height
    };
    let thigh_half_gap = if thigh_xs.len() >= 2 {
        (thigh_xs[0] - thigh_xs[1]).abs() * 0.5
    } else {
        height * 0.055
    };
    let skirt_mid_band = (thigh_half_gap * 1.15).max(height * 0.055);
    let is_hanging_coat = detect_hanging_cloth(&skel, &graph, &b_segs, &all_arm_segs, mid_x, height);
    let leg_bones_flag: Vec<bool> = skel
        .joints
        .iter()
        .map(|j| is_thigh_bone(&j.name) || is_shin_bone(&j.name))
        .collect();

    let mut reweighted_unique = vec![false; nu];
    for u in 0..nu {
        if !cloth_mask[u] {
            continue;
        }
        let p = graph.unique_pos[u];
        let arm_w: f32 = (0..n_joints)
            .filter(|&bi| is_arm_bone_flag[bi])
            .map(|bi| dense[u][bi])
            .sum();
        let cur_sum: f32 = dense[u].iter().sum();
        let d_body = min_dist_to_segs(p, &b_segs);
        let in_coat_skirt = is_hanging_coat
            && p[2] > knee_z - 0.03 * height
            && p[2] < pelv_pos[2] + 0.16 * height;
        let in_coat_flare = in_coat_skirt && d_body > height * 0.060;
        let near_skirt_midline = in_coat_skirt && (p[0] - mid_x).abs() < skirt_mid_band;
        let needs_reweight =
            explicit_sel || arm_w > 1e-3 || cur_sum < 0.5 || in_coat_flare || near_skirt_midline;
        if !needs_reweight {
            continue;
        }

        // Compute soft cloth weights from allowed cloth-support bones only (NEVER arm/hand!).
        let char_scale = if in_coat_skirt {
            (max_span * 0.085).max(1e-4)
        } else {
            (max_span * 0.050).max(1e-4)
        };
        let mut min_eff = f32::INFINITY;
        let mut effs: Vec<(usize, f32)> = Vec::with_capacity(cloth_bones.len());
        for &bi in &cloth_bones {
            let mut gd = cloth_geo
                .get(&bi)
                .and_then(|v| v.get(u))
                .copied()
                .unwrap_or(f32::INFINITY);
            if !gd.is_finite() {
                let sdx = (p[0] - mid_x) * left_x_sign;
                if left_x_sign != 0.0
                    && ((segs[bi].side > 0 && sdx < -midline_guard)
                        || (segs[bi].side < 0 && sdx > midline_guard))
                {
                    continue;
                }
                gd = point_segment_dist(p, segs[bi].start, segs[bi].end).0;
            }
            if in_coat_flare && Some(bi) == pelvis_bi {
                gd *= 0.78;
            }
            let sc = gd / char_scale;
            if sc < min_eff {
                min_eff = sc;
            }
            effs.push((bi, sc));
        }

        let mut row = vec![0.0f32; n_joints];
        let mut total = 0.0f32;
        for (bi, sc) in effs {
            let delta = (sc - min_eff).max(0.0);
            let w = (-delta * 3.2).exp();
            if w > 1e-4 {
                row[bi] = w;
                total += w;
            }
        }
        if total > 1e-12 {
            for v in &mut row {
                *v /= total;
            }
        } else if let Some(pbi) = pelvis_bi {
            row[pbi] = 1.0;
        } else {
            row[cloth_bones[0]] = 1.0;
        }

        // Smooth pelvis bridge down the front/back midline of a continuous coat/skirt so opposing
        // stride angles (`thigh_L` forward, `thigh_R` backward) transition smoothly through `pelvis`
        // instead of creating a razor cliff across the midline!
        if let Some(pbi) = pelvis_bi
            && in_coat_skirt
        {
            let dx = (p[0] - mid_x).abs();
            let mid_factor = (-(dx / (skirt_mid_band * 0.75)).powi(2)).exp();
            let flare_factor = if in_coat_flare { 0.45 } else { 0.0 };
            let pelvis_blend = (mid_factor * 0.85).max(flare_factor).clamp(0.0, 0.90);
            if pelvis_blend > 0.02 {
                let mut shifted = 0.0f32;
                for bi in 0..n_joints {
                    if leg_bones_flag[bi] && row[bi] > 0.0 {
                        let take = row[bi] * pelvis_blend;
                        row[bi] -= take;
                        shifted += take;
                    }
                }
                row[pbi] += shifted;
                let s: f32 = row.iter().sum();
                if s > 1e-12 {
                    for v in &mut row {
                        *v /= s;
                    }
                }
            }
        }

        dense[u] = row;
        reweighted_unique[u] = true;
    }

    // Re-weight any detached arm vertices whose welds were cut (or that had body-bone bleed / zero weight).
    for (ai, arm_mask) in &arm_masks {
        let arm = &arms[*ai];
        let arm_geo = geodesic_distances_subset(
            &graph,
            &segs,
            &arm.bone_indices,
            arm_mask,
            mid_x,
            midline_guard,
            left_x_sign,
            max_span,
        );
        let char_scale = (max_span * 0.042).max(1e-4);
        for u in 0..nu {
            if !arm_mask[u] {
                continue;
            }
            let body_w: f32 = (0..n_joints)
                .filter(|&bi| is_cloth_bone_flag[bi])
                .map(|bi| dense[u][bi])
                .sum();
            let cur_sum: f32 = dense[u].iter().sum();
            if body_w <= 1e-3 && cur_sum > 0.5 && !cut_sides.iter().any(|s| s == arm.label) {
                continue;
            }
            let p = graph.unique_pos[u];
            let mut min_eff = f32::INFINITY;
            let mut effs = Vec::with_capacity(arm.bone_indices.len());
            for &bi in &arm.bone_indices {
                let mut gd = arm_geo
                    .get(&bi)
                    .and_then(|v| v.get(u))
                    .copied()
                    .unwrap_or(f32::INFINITY);
                if !gd.is_finite() {
                    gd = point_segment_dist(p, segs[bi].start, segs[bi].end).0;
                }
                let sc = gd / char_scale;
                if sc < min_eff {
                    min_eff = sc;
                }
                effs.push((bi, sc));
            }
            let mut row = vec![0.0f32; n_joints];
            let mut total = 0.0f32;
            for (bi, sc) in effs {
                let delta = (sc - min_eff).max(0.0);
                let w = (-delta * 3.8).exp();
                if w > 1e-4 {
                    row[bi] = w;
                    total += w;
                }
            }
            if total > 1e-12 {
                for v in &mut row {
                    *v /= total;
                }
            } else {
                row[arm.bone_indices[0]] = 1.0;
            }
            dense[u] = row;
            reweighted_unique[u] = true;
        }
    }

    // Soft armpit transition smoothing (armpit_z .. shoulder_z) + wide cloth surface smoothing.
    let mut armpit_band = vec![false; nu];
    for (u, &p) in graph.unique_pos.iter().enumerate() {
        if p[2] >= global_armpit_z - 0.02 * height && p[2] <= shoulder_z + 0.04 * height {
            armpit_band[u] = true;
        }
    }
    let cloth_smooth_passes = smooth_passes.max(12);
    laplacian_smooth_dense(
        &mut dense,
        &graph,
        &sides,
        mid_x,
        midline_guard,
        left_x_sign,
        cloth_smooth_passes,
        Some(&cloth_mask),
    );
    // Re-enforce zero arm weight on cloth_mask after smoothing (so armpit border never leaks down!).
    for u in 0..nu {
        if !cloth_mask[u] {
            continue;
        }
        let mut stripped = false;
        for bi in 0..n_joints {
            if is_arm_bone_flag[bi] && dense[u][bi] > 0.0 {
                dense[u][bi] = 0.0;
                stripped = true;
            }
        }
        if stripped {
            let s: f32 = dense[u].iter().sum();
            if s > 1e-12 {
                for v in &mut dense[u] {
                    *v /= s;
                }
            } else if let Some(pbi) = pelvis_bi {
                dense[u][pbi] = 1.0;
            }
        }
    }

    // Smooth each detached arm cleanly (strictly zero cloth/body weight below armpit).
    for (_, arm_mask) in &arm_masks {
        laplacian_smooth_dense(
            &mut dense,
            &graph,
            &sides,
            mid_x,
            midline_guard,
            left_x_sign,
            smooth_passes.clamp(3, 8),
            Some(arm_mask),
        );
        for u in 0..nu {
            if !arm_mask[u] {
                continue;
            }
            let mut stripped = false;
            for bi in 0..n_joints {
                if is_cloth_bone_flag[bi] && dense[u][bi] > 0.0 {
                    dense[u][bi] = 0.0;
                    stripped = true;
                }
            }
            if stripped {
                let s: f32 = dense[u].iter().sum();
                if s > 1e-12 {
                    for v in &mut dense[u] {
                        *v /= s;
                    }
                }
            }
        }
    }

    // Gentle armpit border smoothing around `z >= global_armpit_z` (soft armpit transition between
    // chest and upper_arm without leaking any arm weight below `global_armpit_z`).
    let mut upper_armpit_mask = vec![false; nu];
    for u in 0..nu {
        if armpit_band[u] && graph.unique_pos[u][2] >= global_armpit_z {
            upper_armpit_mask[u] = true;
        }
    }
    laplacian_smooth_dense(
        &mut dense,
        &graph,
        &sides,
        mid_x,
        midline_guard,
        left_x_sign,
        smooth_passes.clamp(4, 8),
        Some(&upper_armpit_mask),
    );

    // Helper to enforce strict hard invariants after any smoothing pass:
    // zero arm weights on cloth, zero cloth weights on detached arms, zero L/R bleed everywhere,
    // and keep thigh weights from climbing above the lower waist so waist vertices never hit a
    // 5-way top-4 truncation cliff against `chest`.
    let waist_thigh_ceiling = pelv_pos[2] + 0.09 * height;
    let enforce_invariants = |dense: &mut [Vec<f32>]| {
        for u in 0..nu {
            let mut changed = false;
            let pz = graph.unique_pos[u][2];
            if cloth_mask[u] {
                for bi in 0..n_joints {
                    if is_arm_bone_flag[bi] && dense[u][bi] > 0.0 {
                        dense[u][bi] = 0.0;
                        changed = true;
                    }
                    if pz > waist_thigh_ceiling && leg_bones_flag[bi] && dense[u][bi] > 0.0 {
                        dense[u][bi] = 0.0;
                        changed = true;
                    }
                }
            }
            for (_, arm_mask) in &arm_masks {
                if arm_mask[u] {
                    for bi in 0..n_joints {
                        if is_cloth_bone_flag[bi] && dense[u][bi] > 0.0 {
                            dense[u][bi] = 0.0;
                            changed = true;
                        }
                    }
                }
            }
            if left_x_sign != 0.0 {
                let sdx = (graph.unique_pos[u][0] - mid_x) * left_x_sign;
                if sdx > midline_guard {
                    for bi in 0..n_joints {
                        if sides[bi] < 0 && dense[u][bi] > 0.0 {
                            dense[u][bi] = 0.0;
                            changed = true;
                        }
                    }
                } else if sdx < -midline_guard {
                    for bi in 0..n_joints {
                        if sides[bi] > 0 && dense[u][bi] > 0.0 {
                            dense[u][bi] = 0.0;
                            changed = true;
                        }
                    }
                }
            }
            if changed {
                let s: f32 = dense[u].iter().sum();
                if s > 1e-12 {
                    for v in &mut dense[u] {
                        *v /= s;
                    }
                } else if let Some(pbi) = pelvis_bi {
                    dense[u][pbi] = 1.0;
                }
            }
        }
    };

    enforce_invariants(&mut dense);

    let write_dense_to_mesh = |mesh: &mut Mesh, dense: &mut [Vec<f32>]| {
        let unique_skin: Vec<SkinWeight> = dense
            .iter()
            .map(|row| top_k_normalized(row, 4, 1e-4))
            .collect();
        // Sync dense back to exact top-4 weights so subsequent relaxation sees exact GPU/CPU weights!
        for (u, sw) in unique_skin.iter().enumerate() {
            dense[u].fill(0.0);
            for k in 0..4 {
                let w = sw.weights[k];
                let ji = sw.joints[k] as usize;
                if w > 0.0 && ji < n_joints {
                    dense[u][ji] = w;
                }
            }
        }
        if let Some(skel_mut) = &mut mesh.skeleton {
            skel_mut.rest_places = mesh.corners.iter().map(|c| c.place).collect();
            skel_mut.rest_normals = mesh.corners.iter().map(|c| c.normal).collect();
            skel_mut.weights = (0..mesh.corners.len())
                .map(|ci| unique_skin[graph.corner_to_unique[ci]])
                .collect();
        }
    };

    write_dense_to_mesh(mesh, &mut dense);

    // Targeted edge-stretch relaxation: for any edge that still stretches > 2.4x across the
    // preset bend poses, relax weight differences across the edge on a shared top-4 bone support
    // (preventing 5-to-4 truncation jumps) while preserving all zero-bleed invariants.
    for round in 0..80 {
        let (max_s, bad_edges) = stretched_edges_in_bends(mesh, BendPreset::Auto, 2.35);
        if max_s <= 2.75 || bad_edges.is_empty() {
            break;
        }
        let mut accum = vec![vec![0.0f32; n_joints]; nu];
        let mut w_tot = vec![0.0f32; nu];
        let mut ring = vec![false; nu];
        for (ca, cb, stretch) in bad_edges {
            let ua = graph.corner_to_unique[ca];
            let ub = graph.corner_to_unique[cb];
            if ua == ub {
                continue;
            }
            ring[ua] = true;
            ring[ub] = true;
            // Project edge midpoint onto top-4 shared bones so `top_k_normalized(4)` never
            // flips between two competing 4th/5th bones across this edge!
            let mut sum_ab: Vec<(usize, f32)> = (0..n_joints)
                .filter_map(|bi| {
                    let s = dense[ua][bi] + dense[ub][bi];
                    (s > 1e-5).then_some((bi, s))
                })
                .collect();
            sum_ab.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            sum_ab.truncate(4);
            let mut target = vec![0.0f32; n_joints];
            let mut t_sum = 0.0f32;
            for &(bi, s) in &sum_ab {
                target[bi] = 0.5 * s;
                t_sum += target[bi];
            }
            if t_sum > 1e-6 {
                for v in &mut target {
                    *v /= t_sum;
                }
            }
            let strength = ((stretch - 2.0) * 0.7).clamp(0.45, 2.0);
            for bi in 0..n_joints {
                accum[ua][bi] += target[bi] * strength;
                accum[ub][bi] += target[bi] * strength;
            }
            w_tot[ua] += strength;
            w_tot[ub] += strength;
        }
        for u in 0..nu {
            if w_tot[u] > 1e-6 {
                let alpha = if round < 40 { 0.55f32 } else { 0.72f32 };
                for bi in 0..n_joints {
                    dense[u][bi] = dense[u][bi] * (1.0 - alpha) + (accum[u][bi] / w_tot[u]) * alpha;
                }
            }
        }
        // Uniform 1-ring smoothing on early rounds so surrounding triangles grade smoothly.
        if round < 40 {
            let prev = ring.clone();
            for u in 0..nu {
                if prev[u] {
                    for &(nb, _) in &graph.adj[u] {
                        ring[nb] = true;
                    }
                }
            }
            let snapshot = dense.clone();
            for u in 0..nu {
                if !ring[u] || graph.adj[u].is_empty() {
                    continue;
                }
                let deg = graph.adj[u].len() as f32;
                let blend = 0.20f32;
                for bi in 0..n_joints {
                    let mut sum = 0.0f32;
                    for &(nb, _) in &graph.adj[u] {
                        sum += snapshot[nb][bi];
                    }
                    dense[u][bi] = snapshot[u][bi] * (1.0 - blend) + (sum / deg) * blend;
                }
            }
        }
        enforce_invariants(&mut dense);
        write_dense_to_mesh(mesh, &mut dense);
    }

    // Optional: append hanging coat-skirt cloth chains (`coat_*`) parented to `pelvis` so
    // `rendom scene cloth` can simulate the coat physically with leg-capsule collision and wind.
    let cloth_chains = if sel.cloth_bones {
        add_coat_cloth_chains(mesh, &cloth_mask, &graph, mid_x, midline_guard, left_x_sign)
    } else {
        Vec::new()
    };

    let reweighted_corners = graph
        .corner_to_unique
        .iter()
        .filter(|&&u| reweighted_unique[u])
        .count();
    let audit: RigCheck = check_rig(mesh).ok_or_else(|| {
        rig_err("rig check failed after cloth weighting", "verify mesh has skeleton")
    })?;

    let cut_welds = !cut_sides.is_empty();
    let note = if cut_welds {
        format!(
            "Arm(s) [{}] were physically welded to the coat in the raw mesh; cut {} bridge triangle(s) along the narrow seam, closed {} loop(s) with {} star-free cap triangle(s), and weighted hanging cloth strictly to torso/hips/thighs{}.",
            cut_sides.join(", "),
            removed_bridge_triangles,
            capped_loops,
            added_cap_triangles,
            if cloth_chains.is_empty() {
                ""
            } else {
                " plus coat cloth chains for `rendom scene cloth`"
            }
        )
    } else if !cloth_chains.is_empty() {
        format!(
            "Hanging cloth weighted and fitted with {} cloth bone chain(s) for `rendom scene cloth`.",
            cloth_chains.len()
        )
    } else {
        "Hanging cloth weighted strictly to hips, spine, chest (soft armpit border), and thighs with zero arm or hand influence.".into()
    };

    let mut todo = Vec::new();
    let (_, cures) = audit.fault_messages_and_cures("OUT.glb");
    todo.extend(cures);
    if !cloth_chains.is_empty() {
        for ch in &cloth_chains {
            todo.push(format!(
                "rendom scene cloth add OBJ {} bones={} kind=heavy_wool --by NAME",
                ch.name,
                ch.bones.join(",")
            ));
        }
    } else if audit.hanging_cloth_detected {
        todo.push(
            "Hanging coat/skirt detected: for film motion, run `--cloth-bones` and simulate with `rendom scene cloth` (see `rendom guide wind`) instead of rigid leg skinning."
                .into(),
        );
    }
    if todo.is_empty() {
        todo.push("Clean rig: ready for `rendom model bend` or `rendom retarget map`.".into());
    }

    Ok(WeightsClothReport {
        cut_welds,
        cut_sides,
        removed_bridge_triangles,
        capped_loops,
        added_cap_triangles,
        draped_vertices,
        reweighted_corners,
        total_corners: mesh.corners.len(),
        arm_cloth_bleed_corners: audit.arm_cloth_bleed_corners,
        left_right_bleed_corners: audit.left_right_bleed_corners,
        unweighted_corners: audit.unweighted_corners,
        max_weight_sum_error: audit.max_weight_sum_error,
        bend_max_stretch: audit.bend_max_stretch,
        bend_stretch_over_3_faces: audit.bend_stretch_over_3_faces,
        cloth_chains,
        accepted: !audit.has_faults(),
        note,
        todo,
    })
}

/// Appends hanging coat-skirt cloth chains (`coat_front_L/R`, `coat_flank_L/R`, `coat_back_L/R`,
/// 3 joints each: `_up -> _mid -> _hem`) parented to `pelvis`, and smoothly transfers the flaring
/// coat skirt vertices onto them while leaving trousers/shins/boots weighted to the leg bones.
fn add_coat_cloth_chains(
    mesh: &mut Mesh,
    cloth_mask: &[bool],
    graph: &WeldedGraph,
    mid_x: f32,
    midline_guard: f32,
    left_x_sign: f32,
) -> Vec<CoatClothChain> {
    let Some(skel_snap) = mesh.skeleton.as_ref().cloned() else {
        return Vec::new();
    };
    let Some(pelvis_ji) = skel_snap.joints.iter().position(|j| is_pelvis_bone(&j.name)) else {
        return Vec::new();
    };
    let pelvis_node = skel_snap.joints[pelvis_ji].node;
    let worlds = rest_world_matrices(&skel_snap);
    let pw = &worlds[pelvis_node as usize];
    let pelv_pos = [pw[3][0] as f32, pw[3][1] as f32, pw[3][2] as f32];
    let segs = build_bone_segments(&skel_snap, mesh);
    let span = mesh.size();
    let height = span[2].max(1e-4);

    // Collect leg bone segments (thighs and shins) and knee/ankle heights.
    let mut leg_segs: Vec<(Vec3, Vec3)> = Vec::new();
    let mut knee_z = pelv_pos[2] - 0.22 * height;
    let mut knee_sum = 0.0f32;
    let mut knee_cnt = 0usize;
    for (bi, j) in skel_snap.joints.iter().enumerate() {
        if is_thigh_bone(&j.name) || is_shin_bone(&j.name) {
            leg_segs.push((segs[bi].start, segs[bi].end));
            if is_shin_bone(&j.name) {
                let w = &worlds[j.node as usize];
                knee_sum += w[3][2] as f32;
                knee_cnt += 1;
            }
        }
    }
    if knee_cnt > 0 {
        knee_z = knee_sum / knee_cnt as f32;
    }
    if leg_segs.is_empty() {
        return Vec::new();
    }

    // Character forward XY from left_x_sign (Z-up right-handed: left = +X -> fwd = -Y; left = -X -> fwd = +Y).
    let fwd_y: f32 = if left_x_sign < 0.0 { 1.0 } else { -1.0 };
    let left_x: f32 = if left_x_sign < 0.0 { -1.0 } else { 1.0 };

    // Identify flaring hanging coat-skirt vertices: below waist, above mid-calf, clearly outside
    // the tight leg-bone tubes (`d_leg > 0.055 * height`).
    let z_waist = pelv_pos[2] + 0.015 * height;
    let z_min_skirt = knee_z - 0.04 * height;
    let leg_core_r = (0.058 * height).clamp(0.085, 0.125);
    let nu = graph.unique_pos.len();

    let mut skirt_verts: Vec<usize> = Vec::new();
    let mut d_leg_all = vec![0.0f32; nu];
    for u in 0..nu {
        if !cloth_mask[u] {
            continue;
        }
        let p = graph.unique_pos[u];
        if p[2] > z_waist || p[2] < z_min_skirt {
            continue;
        }
        let dl = min_dist_to_segs(p, &leg_segs);
        d_leg_all[u] = dl;
        if dl > leg_core_r {
            skirt_verts.push(u);
        }
    }
    if skirt_verts.len() < 40 {
        return Vec::new();
    }

    // Six symmetric azimuth sectors around pelvis: angle 0 = forward, +90 = left, ±180 = back, -90 = right.
    struct SectorPair {
        base: &'static str,
        abs_deg: f32,
        default_r_frac: f32,
    }
    let pairs = [
        SectorPair { base: "coat_front", abs_deg: 32.0, default_r_frac: 0.105 },
        SectorPair { base: "coat_flank", abs_deg: 92.0, default_r_frac: 0.112 },
        SectorPair { base: "coat_back",  abs_deg: 148.0, default_r_frac: 0.112 },
    ];

    let vert_az_deg = |p: Vec3| -> f32 {
        let lf = (p[0] - mid_x) * left_x;
        let fw = (p[1] - pelv_pos[1]) * fwd_y;
        lf.atan2(fw).to_degrees()
    };
    let ang_diff = |a: f32, b: f32| -> f32 {
        let mut d = (a - b) % 360.0;
        if d > 180.0 {
            d -= 360.0;
        }
        if d < -180.0 {
            d += 360.0;
        }
        d.abs()
    };

    // Estimate symmetric leg centerline Y at hip and knee so vertical chains hang naturally
    // behind the seat/calves and in front of the thighs without ballooning out sideways.
    let mut leg_y_sum = 0.0f32;
    let mut leg_y_cnt = 0usize;
    for j in &skel_snap.joints {
        if is_thigh_bone(&j.name) || is_shin_bone(&j.name) {
            leg_y_sum += worlds[j.node as usize][3][1] as f32;
            leg_y_cnt += 1;
        }
    }
    let center_y = if leg_y_cnt > 0 {
        0.55 * pelv_pos[1] + 0.45 * (leg_y_sum / leg_y_cnt as f32)
    } else {
        pelv_pos[1]
    };
    let skirt_z_hi = skirt_verts
        .iter()
        .map(|&u| graph.unique_pos[u][2])
        .fold(f32::NEG_INFINITY, f32::max)
        .min(pelv_pos[2]);
    let skirt_z_lo = skirt_verts
        .iter()
        .map(|&u| graph.unique_pos[u][2])
        .fold(f32::INFINITY, f32::min);
    if skirt_z_hi - skirt_z_lo < 0.08 * height {
        return Vec::new();
    }
    let z_up = skirt_z_hi - 0.06 * (skirt_z_hi - skirt_z_lo);
    let z_hem = skirt_z_lo + 0.06 * (skirt_z_hi - skirt_z_lo);
    let z_mid = 0.5 * (z_up + z_hem);

    // Build all 6 symmetric vertical `-Z` coat chains so gravity and rest-spring agree on both sides!
    struct BuiltChain {
        name: String,
        side: i8,
        center_deg: f32,
        joint_indices: [usize; 3],
        positions: [Vec3; 3],
        bone_names: Vec<String>,
    }

    // Helper: pelvis world -> pelvis local translation (pelvis rest rotation may be non-identity).
    let world_to_pelvis_local = |wp: Vec3| -> Vec3 {
        let rel = [
            f64::from(wp[0]) - pw[3][0],
            f64::from(wp[1]) - pw[3][1],
            f64::from(wp[2]) - pw[3][2],
        ];
        let c0 = [pw[0][0], pw[0][1], pw[0][2]];
        let c1 = [pw[1][0], pw[1][1], pw[1][2]];
        let c2 = [pw[2][0], pw[2][1], pw[2][2]];
        let d0 = c0[0] * c0[0] + c0[1] * c0[1] + c0[2] * c0[2];
        let d1 = c1[0] * c1[0] + c1[1] * c1[1] + c1[2] * c1[2];
        let d2 = c2[0] * c2[0] + c2[1] * c2[1] + c2[2] * c2[2];
        let dot3 = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        [
            if d0 > 1e-12 { (dot3(c0, rel) / d0) as f32 } else { rel[0] as f32 },
            if d1 > 1e-12 { (dot3(c1, rel) / d1) as f32 } else { rel[1] as f32 },
            if d2 > 1e-12 { (dot3(c2, rel) / d2) as f32 } else { rel[2] as f32 },
        ]
    };

    let mut built: Vec<BuiltChain> = Vec::new();
    let skel_mut = mesh.skeleton.as_mut().unwrap();

    for pair in &pairs {
        // Measure symmetric pair radius from skirt vertices in both L and R sectors (median,
        // clamped snugly to natural heavy-wool coat envelope so chains never stick out as a sail).
        let mut radii: Vec<f32> = skirt_verts
            .iter()
            .map(|&u| graph.unique_pos[u])
            .filter(|&p| ang_diff(vert_az_deg(p).abs(), pair.abs_deg) <= 34.0)
            .map(|p| ((p[0] - mid_x).powi(2) + (p[1] - center_y).powi(2)).sqrt())
            .collect();
        let r_up = if radii.len() >= 8 {
            radii.sort_by(f32::total_cmp);
            radii[radii.len() / 2].clamp(0.092 * height, 0.132 * height)
        } else {
            pair.default_r_frac * height
        };
        let r_mid = r_up + 0.004 * height;
        let r_hem = r_up + 0.008 * height;

        for &(side, suffix) in &[(1i8, "L"), (-1i8, "R")] {
            let center_deg = if side > 0 { pair.abs_deg } else { -pair.abs_deg };
            let rad = center_deg.to_radians();
            let dir_x = left_x * rad.sin();
            let dir_y = fwd_y * rad.cos();
            let p_up = [mid_x + dir_x * r_up, center_y + dir_y * r_up, z_up];
            let p_mid = [mid_x + dir_x * r_mid, center_y + dir_y * r_mid, z_mid];
            let p_hem = [mid_x + dir_x * r_hem, center_y + dir_y * r_hem, z_hem];

            let sec_name = format!("{}_{}", pair.base, suffix);
            let suffixes = ["up", "mid", "hem"];
            let positions = [p_up, p_mid, p_hem];
            let mut joint_indices = [0usize; 3];
            let mut bone_names = Vec::with_capacity(3);
            let mut parent_node = pelvis_node;

            for k in 0..3 {
                let bname = format!("{}_{}", sec_name, suffixes[k]);
                let local_t = if k == 0 {
                    world_to_pelvis_local(positions[0])
                } else {
                    sub(
                        world_to_pelvis_local(positions[k]),
                        world_to_pelvis_local(positions[k - 1]),
                    )
                };
                let node_idx = skel_mut.nodes.len() as u32;
                skel_mut.nodes.push(BoneNode {
                    name: bname.clone(),
                    parent: Some(parent_node),
                    translation: local_t,
                    rotation: [0.0, 0.0, 0.0, 1.0],
                    scale: [1.0, 1.0, 1.0],
                    matrix: None,
                });
                let r0 = [pw[0][0] as f32, pw[0][1] as f32, pw[0][2] as f32];
                let r1 = [pw[1][0] as f32, pw[1][1] as f32, pw[1][2] as f32];
                let r2 = [pw[2][0] as f32, pw[2][1] as f32, pw[2][2] as f32];
                let wp = positions[k];
                let inv_bind = [
                    [r0[0], r0[1], r0[2], -dot(r0, wp)],
                    [r1[0], r1[1], r1[2], -dot(r1, wp)],
                    [r2[0], r2[1], r2[2], -dot(r2, wp)],
                ];
                let ji = skel_mut.joints.len();
                skel_mut.joints.push(Joint {
                    name: bname.clone(),
                    node: node_idx,
                    inverse_bind: inv_bind,
                });
                joint_indices[k] = ji;
                bone_names.push(bname);
                parent_node = node_idx;
            }

            built.push(BuiltChain {
                name: sec_name.to_ascii_lowercase(),
                side,
                center_deg,
                joint_indices,
                positions,
                bone_names,
            });
        }
    }

    if built.is_empty() {
        return Vec::new();
    }

    // Reweight flaring skirt vertices smoothly from their existing body weights onto the new coat
    // chains, strictly respecting L/R midline symmetry so zero L/R bleed is ever introduced.
    let total_joints = skel_mut.joints.len();
    let mut dense = vec![vec![0.0f32; total_joints]; nu];
    for (ci, sw) in skel_mut.weights.iter().enumerate() {
        let u = graph.corner_to_unique[ci];
        for k in 0..4 {
            let w = sw.weights[k];
            let ji = sw.joints[k] as usize;
            if w > 0.0 && ji < total_joints {
                dense[u][ji] += w;
            }
        }
    }
    for row in &mut dense {
        let s: f32 = row.iter().sum();
        if s > 1e-12 {
            for v in row.iter_mut() {
                *v /= s;
            }
        }
    }

    let z_skirt_hi = built
        .iter()
        .map(|c| c.positions[0][2])
        .fold(f32::NEG_INFINITY, f32::max);
    let z_skirt_lo = built
        .iter()
        .map(|c| c.positions[2][2])
        .fold(f32::INFINITY, f32::min);
    let z_span = (z_skirt_hi - z_skirt_lo).max(0.05);
    let smoothstep = |x: f32| {
        let t = x.clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };

    let mut skirt_mask = vec![false; nu];
    for &u in &skirt_verts {
        let p = graph.unique_pos[u];
        let sdx = (p[0] - mid_x) * left_x_sign;
        // Wide soft radial & vertical grading so coat-to-leg transitions stay well under 3x stretch
        // in static bend poses while the free coat hem is 90%+ driven by `rendom scene cloth`.
        let radial_t = smoothstep((d_leg_all[u] - leg_core_r) / (0.085 * height));
        let vert_t = smoothstep((z_waist - p[2]) / (0.095 * height));
        // Keep a soft pelvis bridge right along the midline so left/right coat chains never bleed across mid_x!
        let mid_fade = smoothstep((sdx.abs() - midline_guard * 0.6) / (0.030 * height));
        let cloth_alpha = (radial_t * vert_t * mid_fade).clamp(0.0, 0.95);
        if cloth_alpha < 0.02 {
            continue;
        }
        let az = vert_az_deg(p);
        let mut cands: Vec<(usize, f32)> = built
            .iter()
            .enumerate()
            .filter(|(_, ch)| {
                if left_x_sign == 0.0 {
                    true
                } else if sdx > midline_guard {
                    ch.side > 0
                } else if sdx < -midline_guard {
                    ch.side < 0
                } else {
                    true
                }
            })
            .map(|(ci, ch)| (ci, ang_diff(az, ch.center_deg)))
            .collect();
        if cands.is_empty() {
            continue;
        }
        cands.sort_by(|a, b| a.1.total_cmp(&b.1));
        cands.truncate(2);

        let mut coat_row = vec![0.0f32; total_joints];
        let mut w_tot = 0.0f32;
        for &(ci, dang) in &cands {
            let cw = (-((dang / 48.0).powi(2))).exp();
            let ch = &built[ci];
            let frac = ((ch.positions[0][2] - p[2]) / z_span).clamp(0.0, 1.0);
            // Piecewise linear along `_up (0.0) -> _mid (0.5) -> _hem (1.0)`
            let (w0, w1, w2) = if frac <= 0.5 {
                let f = frac * 2.0;
                (1.0 - f, f, 0.0)
            } else {
                let f = (frac - 0.5) * 2.0;
                (0.0, 1.0 - f, f)
            };
            coat_row[ch.joint_indices[0]] += cw * w0;
            coat_row[ch.joint_indices[1]] += cw * w1;
            coat_row[ch.joint_indices[2]] += cw * w2;
            w_tot += cw;
        }
        if w_tot <= 1e-8 {
            continue;
        }
        for v in &mut coat_row {
            *v /= w_tot;
        }
        for bi in 0..total_joints {
            dense[u][bi] = dense[u][bi] * (1.0 - cloth_alpha) + coat_row[bi] * cloth_alpha;
        }
        skirt_mask[u] = true;
    }

    // Smooth across the skirt + transition ring (respecting L/R midline & zero arm bleed).
    let is_arm_all: Vec<bool> = skel_mut.joints.iter().map(|j| is_arm_bone(&j.name)).collect();
    let skel_after = skel_mut.clone();
    let sides_all: Vec<i8> = build_bone_segments(&skel_after, mesh)
        .into_iter()
        .map(|s| s.side)
        .collect();
    let strict_guard = (midline_guard * 0.5).min(0.004);
    let mut smooth_mask = skirt_mask.clone();
    for _ in 0..3 {
        let prev = smooth_mask.clone();
        for u in 0..nu {
            if prev[u] {
                for &(nb, _) in &graph.adj[u] {
                    if cloth_mask[nb] {
                        smooth_mask[nb] = true;
                    }
                }
            }
        }
    }
    laplacian_smooth_dense(
        &mut dense,
        graph,
        &sides_all,
        mid_x,
        midline_guard,
        left_x_sign,
        14,
        Some(&smooth_mask),
    );

    let write_back = |mesh: &mut Mesh, dense: &mut [Vec<f32>]| {
        for u in 0..nu {
            if cloth_mask[u] {
                for bi in 0..total_joints {
                    if is_arm_all[bi] {
                        dense[u][bi] = 0.0;
                    }
                }
            }
            if left_x_sign != 0.0 {
                let sdx = (graph.unique_pos[u][0] - mid_x) * left_x_sign;
                if sdx > strict_guard {
                    for bi in 0..total_joints {
                        if sides_all[bi] < 0 {
                            dense[u][bi] = 0.0;
                        }
                    }
                } else if sdx < -strict_guard {
                    for bi in 0..total_joints {
                        if sides_all[bi] > 0 {
                            dense[u][bi] = 0.0;
                        }
                    }
                }
            }
            let s: f32 = dense[u].iter().sum();
            if s > 1e-12 {
                for v in &mut dense[u] {
                    *v /= s;
                }
            } else {
                dense[u][pelvis_ji] = 1.0;
            }
        }
        let unique_skin: Vec<SkinWeight> = dense
            .iter()
            .map(|row| top_k_normalized(row, 4, 1e-4))
            .collect();
        for (u, sw) in unique_skin.iter().enumerate() {
            dense[u].fill(0.0);
            for k in 0..4 {
                let w = sw.weights[k];
                let ji = sw.joints[k] as usize;
                if w > 0.0 && ji < total_joints {
                    dense[u][ji] = w;
                }
            }
        }
        if let Some(sk) = &mut mesh.skeleton {
            sk.weights = (0..mesh.corners.len())
                .map(|ci| unique_skin[graph.corner_to_unique[ci]])
                .collect();
        }
    };
    write_back(mesh, &mut dense);

    // Targeted edge-stretch relaxation along the coat-to-leg border so bend stretch stays < 3x.
    for round in 0..40 {
        let (max_s, bad_edges) = stretched_edges_in_bends(mesh, BendPreset::Auto, 2.45);
        if max_s <= 2.80 || bad_edges.is_empty() {
            break;
        }
        let mut accum = vec![vec![0.0f32; total_joints]; nu];
        let mut w_tot = vec![0.0f32; nu];
        for (ca, cb, stretch) in bad_edges {
            let ua = graph.corner_to_unique[ca];
            let ub = graph.corner_to_unique[cb];
            if ua == ub {
                continue;
            }
            let mut sum_ab: Vec<(usize, f32)> = (0..total_joints)
                .filter_map(|bi| {
                    let s = dense[ua][bi] + dense[ub][bi];
                    (s > 1e-5).then_some((bi, s))
                })
                .collect();
            sum_ab.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            sum_ab.truncate(4);
            let mut target = vec![0.0f32; total_joints];
            let mut t_sum = 0.0f32;
            for &(bi, s) in &sum_ab {
                target[bi] = 0.5 * s;
                t_sum += target[bi];
            }
            if t_sum > 1e-6 {
                for v in &mut target {
                    *v /= t_sum;
                }
            }
            let strength = ((stretch - 2.0) * 0.7).clamp(0.45, 2.0);
            for bi in 0..total_joints {
                accum[ua][bi] += target[bi] * strength;
                accum[ub][bi] += target[bi] * strength;
            }
            w_tot[ua] += strength;
            w_tot[ub] += strength;
        }
        let alpha = if round < 20 { 0.55f32 } else { 0.72f32 };
        for u in 0..nu {
            if w_tot[u] > 1e-6 {
                for bi in 0..total_joints {
                    dense[u][bi] = dense[u][bi] * (1.0 - alpha) + (accum[u][bi] / w_tot[u]) * alpha;
                }
            }
        }
        write_back(mesh, &mut dense);
    }

    built
        .into_iter()
        .map(|c| CoatClothChain {
            name: c.name,
            bones: c.bone_names,
        })
        .collect()
}

/// Symmetrically relaxes wind-blown or asymmetrically flared hanging coats, capes, or skirts
/// into a natural gravity-draped heavy-wool silhouette around the hips, seat, and thighs.
/// Keeps detached arms untouched, preserves fabric arc length by swinging lifted flaps downward,
/// smooths displaced vertices with zero-shrinkage Taubin passes, and recomputes smooth normals.
fn drape_hanging_cloth(
    mesh: &mut Mesh,
    skel: &Skeleton,
    arms: &[ArmChainInfo],
    b_segs: &[(Vec3, Vec3)],
    mid_x: f32,
    left_x_sign: f32,
    active_cut_z: f32,
) -> usize {
    let graph = WeldedGraph::build(mesh);
    let nu = graph.unique_pos.len();
    if nu == 0 {
        return 0;
    }
    let span = mesh.size();
    let height = span[2].max(1e-4);
    let worlds = rest_world_matrices(skel);
    let pelv_pos = pelvis_anchor_pos(skel, mesh);

    // Find knee/chest heights and spine/leg Y centerline.
    let mut chest_pos = [pelv_pos[0], pelv_pos[1], pelv_pos[2] + 0.24 * height];
    let mut knee_z = pelv_pos[2] - 0.22 * height;
    let mut knee_y = pelv_pos[1];
    let mut knee_cnt = 0usize;
    for j in &skel.joints {
        let p = [
            worlds[j.node as usize][3][0] as f32,
            worlds[j.node as usize][3][1] as f32,
            worlds[j.node as usize][3][2] as f32,
        ];
        let nl = j.name.to_ascii_lowercase();
        if nl.contains("chest") {
            chest_pos = p;
        } else if is_shin_bone(&j.name) {
            if knee_cnt == 0 {
                knee_z = p[2];
                knee_y = p[1];
            } else {
                knee_z = 0.5 * (knee_z + p[2]);
                knee_y = 0.5 * (knee_y + p[1]);
            }
            knee_cnt += 1;
        }
    }

    let fwd_y: f32 = if left_x_sign < 0.0 { 1.0 } else { -1.0 };
    let all_arm_segs: Vec<(Vec3, Vec3)> = arms.iter().flat_map(|a| a.segments.iter().copied()).collect();
    let global_armpit_z = active_cut_z.min(
        arms.iter()
            .map(|a| a.armpit_z)
            .fold(f32::INFINITY, f32::min),
    );

    // Identify body/coat surface vertices (excluding detached arms below armpit).
    let mut seeds = Vec::new();
    if let Some(pv) = nearest_unique_vertex(&graph, pelv_pos) {
        seeds.push(pv);
    }
    for (u, &p) in graph.unique_pos.iter().enumerate() {
        if p[2] < global_armpit_z - 0.02 * height {
            let db = min_dist_to_segs(p, b_segs);
            let da = min_dist_to_segs(p, &all_arm_segs);
            if db < height * 0.08 && db < da * 0.75 {
                seeds.push(u);
            }
        }
    }
    let body_below = bfs_below_z(&graph, &seeds, global_armpit_z);

    // Drape band: from just below the knee hem up to mid-upper-back (catches back cape sails
    // starting below the shoulder blades while leaving shoulders, collar, and boots untouched).
    let z_hem_lo = knee_z - 0.06 * height;
    let z_top_hi = (chest_pos[2] + 0.08 * height).min(global_armpit_z - 0.005 * height);
    if z_top_hi <= z_hem_lo + 0.05 * height {
        return 0;
    }

    let center_y_at = |z: f32| -> f32 {
        if z >= pelv_pos[2] {
            let t = ((z - pelv_pos[2]) / (chest_pos[2] - pelv_pos[2]).max(0.05)).clamp(0.0, 1.0);
            pelv_pos[1] + t * (chest_pos[1] - pelv_pos[1])
        } else {
            let t = ((pelv_pos[2] - z) / (pelv_pos[2] - knee_z).max(0.05)).clamp(0.0, 1.0);
            pelv_pos[1] + t * (knee_y - pelv_pos[1])
        }
    };

    let smoothstep = |x: f32| {
        let t = x.clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };

    let mut pos = graph.unique_pos.clone();
    let mut moved = vec![false; nu];
    let mut draped_count = 0usize;

    for u in 0..nu {
        if !body_below[u] {
            continue;
        }
        let p = pos[u];
        if p[2] < z_hem_lo || p[2] > z_top_hi {
            continue;
        }
        let cy = center_y_at(p[2]);
        let dx = p[0] - mid_x;
        let dy = (p[1] - cy) * fwd_y; // + = front, - = back

        // Smooth top fade so upper torso transitions invisibly into the draped coat.
        let top_fade = smoothstep((z_top_hi - p[2]) / (0.09 * height));
        // Normalized vertical progress from waist (0) to hem (1).
        let hem_t = ((pelv_pos[2] - p[2]) / (pelv_pos[2] - z_hem_lo).max(0.05)).clamp(0.0, 1.0);
        let back_t = smoothstep(-dy / (0.05 * height)); // 1 on back, 0 on front

        // Symmetric heavy-wool coat envelope (tailored at waist, gentle natural drape at hem).
        let rx = (0.098 + 0.018 * hem_t) * height;
        let ry_front = (0.084 + 0.022 * hem_t) * height;
        let ry_back = (0.082 + 0.030 * hem_t) * height;
        let ry = if dy >= 0.0 { ry_front } else { ry_back };

        let e = ((dx / rx).powi(2) + (dy / ry).powi(2)).sqrt();
        if e <= 1.0 {
            continue;
        }
        // Soft fold-preserving relaxation back onto the symmetric heavy-wool silhouette.
        let e_target = 1.0 + 0.06 * (e - 1.0).tanh();
        let e_new = e + top_fade * (e_target - e);
        let scale_xy = e_new / e;
        let new_dx = dx * scale_xy;
        let new_dy = dy * scale_xy;
        let dr = ((dx - new_dx).powi(2) + (dy - new_dy).powi(2)).sqrt();
        // Swing wind-lifted back flaps smoothly downward to preserve vertical fabric arc length.
        let drop_z = -0.28 * dr * top_fade * (0.35 + 0.65 * back_t) * (1.0 - 0.55 * hem_t);

        pos[u] = [
            mid_x + new_dx,
            cy + new_dy * fwd_y,
            (p[2] + drop_z).max(z_hem_lo),
        ];
        moved[u] = true;
        draped_count += 1;
    }

    if draped_count == 0 {
        return 0;
    }

    // Expand smooth mask by 2 rings for crease-free transition, then run zero-shrinkage Taubin smoothing.
    let mut smooth_mask = moved.clone();
    for _ in 0..2 {
        let prev = smooth_mask.clone();
        for u in 0..nu {
            if prev[u] {
                for &(nb, _) in &graph.adj[u] {
                    if body_below[nb] && pos[nb][2] < z_top_hi {
                        smooth_mask[nb] = true;
                    }
                }
            }
        }
    }
    for _ in 0..5 {
        for &coeff in &[0.45f32, -0.47f32] {
            let snap = pos.clone();
            for u in 0..nu {
                if !smooth_mask[u] || graph.adj[u].is_empty() {
                    continue;
                }
                let mut avg = [0.0f32; 3];
                for &(nb, _) in &graph.adj[u] {
                    avg[0] += snap[nb][0];
                    avg[1] += snap[nb][1];
                    avg[2] += snap[nb][2];
                }
                let inv = 1.0 / graph.adj[u].len() as f32;
                let w = if moved[u] { coeff } else { coeff * 0.45 };
                for k in 0..3 {
                    pos[u][k] = snap[u][k] + w * (avg[k] * inv - snap[u][k]);
                }
            }
        }
    }

    // Write draped positions back to corners and recompute smooth normals on affected vertices.
    for (ci, c) in mesh.corners.iter_mut().enumerate() {
        let u = graph.corner_to_unique[ci];
        if smooth_mask[u] {
            c.place = pos[u];
        }
    }
    let mut n_acc = vec![[0.0f32; 3]; nu];
    for tri in &mesh.triangles {
        let us = tri.map(|ci| graph.corner_to_unique[ci as usize]);
        if !smooth_mask[us[0]] && !smooth_mask[us[1]] && !smooth_mask[us[2]] {
            continue;
        }
        let pa = pos[us[0]];
        let pb = pos[us[1]];
        let pc = pos[us[2]];
        let fnrm = cross(sub(pb, pa), sub(pc, pa));
        for &u in &us {
            n_acc[u][0] += fnrm[0];
            n_acc[u][1] += fnrm[1];
            n_acc[u][2] += fnrm[2];
        }
    }
    for (ci, c) in mesh.corners.iter_mut().enumerate() {
        let u = graph.corner_to_unique[ci];
        if smooth_mask[u] {
            let n = n_acc[u];
            let l = dot(n, n).sqrt();
            if l > 1e-9 {
                c.normal = scale(n, 1.0 / l);
            }
        }
    }
    if let Some(sk) = &mut mesh.skeleton {
        sk.rest_places = mesh.corners.iter().map(|c| c.place).collect();
        sk.rest_normals = mesh.corners.iter().map(|c| c.normal).collect();
    }
    if !mesh.corners.is_empty() {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for c in &mesh.corners {
            for k in 0..3 {
                lo[k] = lo[k].min(c.place[k]);
                hi[k] = hi[k].max(c.place[k]);
            }
        }
        mesh.bounds = [lo, hi];
    }
    draped_count
}

/// Remove corners no longer referenced by any triangle and keep skeleton rest arrays + patterns synced.
fn compact_mesh_corners(mesh: &mut Mesh) {
    let n = mesh.corners.len();
    let mut remap = vec![u32::MAX; n];
    let mut new_corners = Vec::with_capacity(n);
    let mut new_patterns = Vec::new();
    let has_patterns = mesh.patterns.len() == n;
    let has_skel = mesh.skeleton.is_some();
    let mut new_rp = Vec::new();
    let mut new_rn = Vec::new();
    let mut new_w = Vec::new();

    for tri in &mut mesh.triangles {
        for ci in tri.iter_mut() {
            let old = *ci as usize;
            let mapped = remap[old];
            if mapped == u32::MAX {
                let nid = new_corners.len() as u32;
                remap[old] = nid;
                new_corners.push(mesh.corners[old]);
                if has_patterns {
                    new_patterns.push(mesh.patterns[old]);
                }
                if let Some(skel) = &mesh.skeleton {
                    new_rp.push(
                        skel.rest_places
                            .get(old)
                            .copied()
                            .unwrap_or(mesh.corners[old].place),
                    );
                    new_rn.push(
                        skel.rest_normals
                            .get(old)
                            .copied()
                            .unwrap_or(mesh.corners[old].normal),
                    );
                    new_w.push(skel.weights.get(old).copied().unwrap_or_default());
                }
                *ci = nid;
            } else {
                *ci = mapped;
            }
        }
    }

    mesh.corners = new_corners;
    if has_patterns {
        mesh.patterns = new_patterns;
    }
    if has_skel && let Some(skel) = &mut mesh.skeleton {
        skel.rest_places = new_rp;
        skel.rest_normals = new_rn;
        skel.weights = new_w;
    }
    if !mesh.corners.is_empty() {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for c in &mesh.corners {
            for k in 0..3 {
                lo[k] = lo[k].min(c.place[k]);
                hi[k] = hi[k].max(c.place[k]);
            }
        }
        mesh.bounds = [lo, hi];
    }
}
