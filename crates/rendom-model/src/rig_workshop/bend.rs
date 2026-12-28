//! Universal 6-panel bend inspection sheet (`rendom model bend`) for ANY rigged GLB:
//! 1. Rest + Skeleton overlay (outside-bbox joints highlighted bright magenta)
//! 2. Weight Zones + Skeleton overlay (unweighted corners highlighted magenta)
//! 3-5. Three posed bend tests (human, quadruped, bird, hand, auto-fallback, or custom `--pose`)
//! 6. Zoomed Worst-Tear Close-Up with red target reticle and quantitative stretch ratio readout.

use super::joints::{detect_bilateral_left_x_sign, infer_rig_kind, rest_world_matrices};
use super::templates::RigKind;
use super::weights::render_weight_panel;
use crate::body::rig::{pose_mesh, quat_axis_angle, quat_mul};
use crate::view::{View, raster_view};
use crate::{png, save};
use rendom_core::math::{Turn, Vec3, add, dot, normalize, scale, sub};
use rendom_core::{Error, Failure};
use rendom_mesh::{Mesh, Skeleton};
use serde::Serialize;
use std::collections::HashMap;
use std::path::Path;

const PANEL: u32 = 480;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BendPreset {
    Auto,
    Human,
    Quadruped,
    Bird,
    Hand,
}

impl BendPreset {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "human" | "biped" => Some(Self::Human),
            "quadruped" | "animal" | "cat" | "dog" | "horse" => Some(Self::Quadruped),
            "bird" | "avian" => Some(Self::Bird),
            "hand" => Some(Self::Hand),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PoseOverride {
    pub joint: String,
    pub axis: Vec3,
    pub degrees: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct BendReport {
    pub preset: String,
    pub poses_tested: Vec<String>,
    pub worst_stretch_ratio: f32,
    pub worst_compress_ratio: f32,
    pub faces_over_3x: usize,
    pub worst_tear_at_m: Vec3,
    pub worst_tear_pose: String,
    pub worst_tear_bone: Option<String>,
    pub inverted_tris: usize,
}

/// Fast headless bend-stretch audit (no PNG rasterization) used by `check_rig` / `model check` /
/// `model rig` to detect faces that stretch > 3.0x in any preset bend pose.
#[derive(Debug, Clone, Default)]
pub struct BendAudit {
    pub max_stretch: f32,
    pub faces_over_3x: usize,
    pub worst_pose: Option<String>,
    pub worst_at_m: Option<Vec3>,
    pub worst_bone: Option<String>,
}

pub fn audit_bend_poses(mesh: &Mesh, preset: BendPreset) -> Option<BendAudit> {
    let skel = mesh.skeleton.as_ref()?;
    if skel.joints.is_empty() || mesh.triangles.is_empty() {
        return None;
    }
    let kind = match preset {
        BendPreset::Auto => infer_rig_kind(skel, mesh),
        BendPreset::Human => RigKind::Human,
        BendPreset::Quadruped => RigKind::Quadruped,
        BendPreset::Bird => RigKind::Bird,
        BendPreset::Hand => RigKind::Hand,
    };
    let facing = detect_bilateral_left_x_sign(skel, mesh);
    let poses = preset_poses(skel, kind, facing);

    let mut max_stretch = 1.0f32;
    let mut worst_pose: Option<String> = None;
    let mut worst_at_m: Option<Vec3> = None;
    let mut worst_corner = 0usize;
    let mut over_3x_flags = vec![false; mesh.triangles.len()];

    for (label, rots) in poses.iter().take(3) {
        let rot_refs: Vec<(&str, Turn)> = rots.iter().map(|(n, q)| (n.as_str(), *q)).collect();
        let posed = pose_mesh(mesh, &rot_refs, None);
        for (ti, tri) in mesh.triangles.iter().enumerate() {
            let rp = tri.map(|i| mesh.corners[i as usize].place);
            let pp = tri.map(|i| posed.corners[i as usize].place);
            let mut tri_max = 1.0f32;
            for (a, b) in [(0, 1), (1, 2), (2, 0)] {
                let rd = sub(rp[b], rp[a]);
                let pd = sub(pp[b], pp[a]);
                let rlen = dot(rd, rd).sqrt();
                let plen = dot(pd, pd).sqrt();
                if rlen < 1e-5 {
                    continue;
                }
                let stretch = plen / rlen;
                if stretch > tri_max {
                    tri_max = stretch;
                }
                if stretch > max_stretch {
                    max_stretch = stretch;
                    worst_pose = Some((*label).to_owned());
                    worst_at_m = Some(scale(add(rp[a], rp[b]), 0.5));
                    worst_corner = tri[a] as usize;
                }
            }
            if tri_max > 3.0 {
                over_3x_flags[ti] = true;
            }
        }
    }

    let faces_over_3x = over_3x_flags.iter().filter(|&&f| f).count();
    let worst_bone = skel.weights.get(worst_corner).and_then(|sw| {
        let mut best_k = 0;
        for k in 1..4 {
            if sw.weights[k] > sw.weights[best_k] {
                best_k = k;
            }
        }
        skel.joints
            .get(sw.joints[best_k] as usize)
            .map(|j| j.name.clone())
    });

    Some(BendAudit {
        max_stretch,
        faces_over_3x,
        worst_pose,
        worst_at_m,
        worst_bone,
    })
}

/// Returns `(max_stretch, stretched_corner_pairs)` across the preset bend poses for every edge
/// whose stretch ratio exceeds `threshold`.
pub(crate) fn stretched_edges_in_bends(
    mesh: &Mesh,
    preset: BendPreset,
    threshold: f32,
) -> (f32, Vec<(usize, usize, f32)>) {
    let Some(skel) = mesh.skeleton.as_ref() else {
        return (1.0, Vec::new());
    };
    if skel.joints.is_empty() || mesh.triangles.is_empty() {
        return (1.0, Vec::new());
    }
    let kind = match preset {
        BendPreset::Auto => infer_rig_kind(skel, mesh),
        BendPreset::Human => RigKind::Human,
        BendPreset::Quadruped => RigKind::Quadruped,
        BendPreset::Bird => RigKind::Bird,
        BendPreset::Hand => RigKind::Hand,
    };
    let facing = detect_bilateral_left_x_sign(skel, mesh);
    let poses = preset_poses(skel, kind, facing);

    let mut max_stretch = 1.0f32;
    let mut edges: Vec<(usize, usize, f32)> = Vec::new();
    for (_, rots) in poses.iter().take(3) {
        let rot_refs: Vec<(&str, Turn)> = rots.iter().map(|(n, q)| (n.as_str(), *q)).collect();
        let posed = pose_mesh(mesh, &rot_refs, None);
        for tri in &mesh.triangles {
            let rp = tri.map(|i| mesh.corners[i as usize].place);
            let pp = tri.map(|i| posed.corners[i as usize].place);
            for (a, b) in [(0, 1), (1, 2), (2, 0)] {
                let rd = sub(rp[b], rp[a]);
                let pd = sub(pp[b], pp[a]);
                let rlen = dot(rd, rd).sqrt();
                let plen = dot(pd, pd).sqrt();
                if rlen < 1e-5 {
                    continue;
                }
                let stretch = plen / rlen;
                if stretch > max_stretch {
                    max_stretch = stretch;
                }
                if stretch > threshold {
                    edges.push((tri[a] as usize, tri[b] as usize, stretch));
                }
            }
        }
    }
    (max_stretch, edges)
}

fn find_bone_any(skel: &Skeleton, candidates: &[&str]) -> Option<String> {
    for &cand in candidates {
        if let Some(j) = skel.joints.iter().find(|j| j.name.eq_ignore_ascii_case(cand)) {
            return Some(j.name.clone());
        }
    }
    // Partial suffix/substring match (e.g. `mixamorig:LeftArm` -> `leftarm`).
    for &cand in candidates {
        let low = cand.to_ascii_lowercase();
        if let Some(j) = skel
            .joints
            .iter()
            .find(|j| j.name.to_ascii_lowercase().ends_with(&low))
        {
            return Some(j.name.clone());
        }
    }
    None
}

fn build_named_rotations(
    skel: &Skeleton,
    specs: &[(&[&str], Vec3, f32)],
) -> Vec<(String, Turn)> {
    let mut out = Vec::new();
    for &(names, axis, deg) in specs {
        if let Some(found) = find_bone_any(skel, names) {
            out.push((found, quat_axis_angle(axis, deg.to_radians())));
        }
    }
    out
}

/// Build fallback bends for an unnamed (`bone_*`) rig by bending mid-depth limb/spine joints.
fn build_generic_bends(skel: &Skeleton) -> Vec<(&'static str, Vec<(String, Turn)>)> {
    let n = skel.joints.len();
    let mut depth = vec![0usize; n];
    let mut node_to_j: HashMap<u32, usize> = HashMap::new();
    for (ji, j) in skel.joints.iter().enumerate() {
        node_to_j.insert(j.node, ji);
    }
    for (ji, j) in skel.joints.iter().enumerate() {
        let mut d = 0;
        let mut cur = skel.nodes[j.node as usize].parent;
        while let Some(pn) = cur {
            if node_to_j.contains_key(&pn) {
                d += 1;
            }
            cur = skel.nodes[pn as usize].parent;
        }
        depth[ji] = d;
    }
    let mut p1 = Vec::new();
    let mut p2 = Vec::new();
    let mut p3 = Vec::new();
    for (ji, j) in skel.joints.iter().enumerate() {
        if depth[ji] == 1 {
            p1.push((j.name.clone(), quat_axis_angle([1.0, 0.0, 0.0], 25f32.to_radians())));
        }
        if depth[ji] == 2 {
            p1.push((j.name.clone(), quat_axis_angle([0.0, 1.0, 0.0], 35f32.to_radians())));
            p2.push((j.name.clone(), quat_axis_angle([1.0, 0.0, 0.0], -45f32.to_radians())));
        }
        if depth[ji] == 3 {
            p2.push((j.name.clone(), quat_axis_angle([1.0, 0.0, 0.0], 55f32.to_radians())));
            p3.push((j.name.clone(), quat_axis_angle([0.0, 0.0, 1.0], 35f32.to_radians())));
        }
    }
    vec![("BEND POSE 1", p1), ("BEND POSE 2", p2), ("BEND POSE 3", p3)]
}

fn preset_poses(skel: &Skeleton, kind: RigKind, facing: f32) -> Vec<(&'static str, Vec<(String, Turn)>)> {
    let f = if facing < 0.0 { -1.0f32 } else { 1.0f32 };
    let poses: Vec<(&'static str, Vec<(String, Turn)>)> = match kind {
        RigKind::Human => vec![
            (
                "BEND ARMS RAISE",
                build_named_rotations(
                    skel,
                    &[
                        (&["upper_arm_L", "shoulder_L", "LeftArm"], [0.0, 1.0, 0.0], -55.0 * f),
                        (&["upper_arm_R", "shoulder_R", "RightArm"], [0.0, 1.0, 0.0], 55.0 * f),
                        (&["forearm_L", "elbow_L", "LeftForeArm"], [0.0, 0.0, 1.0], 72.0 * f),
                        (&["forearm_R", "elbow_R", "RightForeArm"], [0.0, 0.0, 1.0], -72.0 * f),
                    ],
                ),
            ),
            (
                "BEND WALK STRIDE",
                build_named_rotations(
                    skel,
                    &[
                        (&["thigh_L", "hip_L", "LeftUpLeg"], [1.0, 0.0, 0.0], -38.0 * f),
                        (&["shin_L", "knee_L", "LeftLeg"], [1.0, 0.0, 0.0], 42.0 * f),
                        (&["thigh_R", "hip_R", "RightUpLeg"], [1.0, 0.0, 0.0], 28.0 * f),
                        (&["shin_R", "knee_R", "RightLeg"], [1.0, 0.0, 0.0], 24.0 * f),
                        (&["upper_arm_L", "shoulder_L", "LeftArm"], [1.0, 0.0, 0.0], 26.0 * f),
                        (&["upper_arm_R", "shoulder_R", "RightArm"], [1.0, 0.0, 0.0], -30.0 * f),
                        (&["forearm_R", "elbow_R", "RightForeArm"], [1.0, 0.0, 0.0], -48.0 * f),
                    ],
                ),
            ),
            (
                "BEND SQUAT TWIST",
                build_named_rotations(
                    skel,
                    &[
                        (&["spine_mid", "Spine1", "Spine"], [0.0, 0.0, 1.0], 24.0),
                        (&["chest", "Spine2"], [1.0, 0.0, 0.0], 18.0 * f),
                        (&["neck", "neck_base", "Neck"], [0.0, 0.0, 1.0], -22.0),
                        (&["thigh_L", "hip_L", "LeftUpLeg"], [1.0, 0.0, 0.0], -68.0 * f),
                        (&["thigh_R", "hip_R", "RightUpLeg"], [1.0, 0.0, 0.0], -68.0 * f),
                        (&["shin_L", "knee_L", "LeftLeg"], [1.0, 0.0, 0.0], 95.0 * f),
                        (&["shin_R", "knee_R", "RightLeg"], [1.0, 0.0, 0.0], 95.0 * f),
                    ],
                ),
            ),
        ],
        RigKind::Quadruped => vec![
            (
                "BEND SIT FOLD",
                build_named_rotations(
                    skel,
                    &[
                        (&["pelvis"], [1.0, 0.0, 0.0], -30.0),
                        (&["spine_mid"], [1.0, 0.0, 0.0], -10.0),
                        (&["chest"], [1.0, 0.0, 0.0], 18.0),
                        (&["hip_L", "thigh_L"], [1.0, 0.0, 0.0], -62.0),
                        (&["hip_R", "thigh_R"], [1.0, 0.0, 0.0], -62.0),
                        (&["knee_L", "shin_L"], [1.0, 0.0, 0.0], 88.0),
                        (&["knee_R", "shin_R"], [1.0, 0.0, 0.0], 88.0),
                        (&["hock_L", "foot_L"], [1.0, 0.0, 0.0], -52.0),
                        (&["hock_R", "foot_R"], [1.0, 0.0, 0.0], -52.0),
                    ],
                ),
            ),
            (
                "BEND WALK STRIDE",
                build_named_rotations(
                    skel,
                    &[
                        (&["shoulder_L"], [1.0, 0.0, 0.0], -32.0),
                        (&["elbow_L"], [1.0, 0.0, 0.0], 54.0),
                        (&["shoulder_R"], [1.0, 0.0, 0.0], 26.0),
                        (&["hip_L"], [1.0, 0.0, 0.0], 30.0),
                        (&["hip_R"], [1.0, 0.0, 0.0], -36.0),
                        (&["knee_R"], [1.0, 0.0, 0.0], 45.0),
                    ],
                ),
            ),
            (
                "BEND NECK TAIL",
                build_named_rotations(
                    skel,
                    &[
                        (&["spine_mid"], [1.0, 0.0, 0.0], 18.0),
                        (&["neck_base", "neck"], [0.0, 0.0, 1.0], 28.0),
                        (&["neck_mid"], [0.0, 0.0, 1.0], 22.0),
                        (&["head"], [0.0, 1.0, 0.0], 16.0),
                        (&["tail_1"], [1.0, 0.0, 0.0], 30.0),
                        (&["tail_2"], [1.0, 0.0, 0.0], 32.0),
                        (&["tail_3"], [1.0, 0.0, 0.0], 32.0),
                        (&["tail_4"], [1.0, 0.0, 0.0], 28.0),
                    ],
                ),
            ),
        ],
        RigKind::Bird => vec![
            (
                "BEND WING UP",
                build_named_rotations(
                    skel,
                    &[
                        (&["wing_shoulder_L"], [0.0, 1.0, 0.0], 45.0),
                        (&["wing_shoulder_R"], [0.0, 1.0, 0.0], -45.0),
                        (&["wing_elbow_L"], [0.0, 1.0, 0.0], -20.0),
                        (&["wing_elbow_R"], [0.0, 1.0, 0.0], 20.0),
                    ],
                ),
            ),
            (
                "BEND WING DOWN",
                build_named_rotations(
                    skel,
                    &[
                        (&["wing_shoulder_L"], [0.0, 1.0, 0.0], -40.0),
                        (&["wing_shoulder_R"], [0.0, 1.0, 0.0], 40.0),
                        (&["thigh_L"], [1.0, 0.0, 0.0], -35.0),
                        (&["shin_L"], [1.0, 0.0, 0.0], 55.0),
                    ],
                ),
            ),
            (
                "BEND NECK TAIL",
                build_named_rotations(
                    skel,
                    &[
                        (&["neck"], [0.0, 0.0, 1.0], 32.0),
                        (&["head"], [1.0, 0.0, 0.0], -22.0),
                        (&["tail_1"], [1.0, 0.0, 0.0], -28.0),
                        (&["tail_2"], [1.0, 0.0, 0.0], -22.0),
                    ],
                ),
            ),
        ],
        RigKind::Hand => vec![
            (
                "BEND FIST CURL",
                build_named_rotations(
                    skel,
                    &[
                        (&["thumb_01", "thumb_01_L"], [0.0, 1.0, 0.0], -45.0),
                        (&["thumb_02", "thumb_02_L"], [0.0, 1.0, 0.0], -40.0),
                        (&["index_01", "index_01_L"], [1.0, 0.0, 0.0], -68.0),
                        (&["index_02", "index_02_L"], [1.0, 0.0, 0.0], -72.0),
                        (&["index_03", "index_03_L"], [1.0, 0.0, 0.0], -55.0),
                        (&["middle_01", "middle_01_L"], [1.0, 0.0, 0.0], -72.0),
                        (&["middle_02", "middle_02_L"], [1.0, 0.0, 0.0], -78.0),
                        (&["middle_03", "middle_03_L"], [1.0, 0.0, 0.0], -58.0),
                        (&["ring_01", "ring_01_L"], [1.0, 0.0, 0.0], -70.0),
                        (&["ring_02", "ring_02_L"], [1.0, 0.0, 0.0], -75.0),
                        (&["ring_03", "ring_03_L"], [1.0, 0.0, 0.0], -55.0),
                        (&["pinky_01", "pinky_01_L"], [1.0, 0.0, 0.0], -65.0),
                        (&["pinky_02", "pinky_02_L"], [1.0, 0.0, 0.0], -72.0),
                        (&["pinky_03", "pinky_03_L"], [1.0, 0.0, 0.0], -52.0),
                    ],
                ),
            ),
            (
                "BEND PINCH GRIP",
                build_named_rotations(
                    skel,
                    &[
                        (&["thumb_01", "thumb_01_L"], [0.0, 1.0, 0.0], -55.0),
                        (&["thumb_02", "thumb_02_L"], [1.0, 0.0, 0.0], -32.0),
                        (&["index_01", "index_01_L"], [1.0, 0.0, 0.0], -52.0),
                        (&["index_02", "index_02_L"], [1.0, 0.0, 0.0], -58.0),
                        (&["middle_01", "middle_01_L"], [1.0, 0.0, 0.0], -18.0),
                        (&["ring_01", "ring_01_L"], [1.0, 0.0, 0.0], -12.0),
                        (&["pinky_01", "pinky_01_L"], [1.0, 0.0, 0.0], -8.0),
                    ],
                ),
            ),
            (
                "BEND SPLAY WAVE",
                build_named_rotations(
                    skel,
                    &[
                        (&["wrist"], [1.0, 0.0, 0.0], 24.0),
                        (&["thumb_01", "thumb_01_L"], [0.0, 0.0, 1.0], 28.0),
                        (&["index_01", "index_01_L"], [0.0, 0.0, 1.0], 16.0),
                        (&["ring_01", "ring_01_L"], [0.0, 0.0, 1.0], -14.0),
                        (&["pinky_01", "pinky_01_L"], [0.0, 0.0, 1.0], -24.0),
                        (&["index_02", "index_02_L"], [1.0, 0.0, 0.0], -25.0),
                        (&["middle_02", "middle_02_L"], [1.0, 0.0, 0.0], -42.0),
                        (&["ring_02", "ring_02_L"], [1.0, 0.0, 0.0], -58.0),
                        (&["pinky_02", "pinky_02_L"], [1.0, 0.0, 0.0], -70.0),
                    ],
                ),
            ),
        ],
    };

    // If none of the canonical names matched (e.g. nameless `bone_*`), fall back to tree bends!
    let matched_any = poses.iter().any(|(_, r)| !r.is_empty());
    if matched_any {
        poses
    } else {
        build_generic_bends(skel)
    }
}

fn eval_posed_skeleton_world_positions(
    skel: &Skeleton,
    rotations: &[(&str, Turn)],
) -> Vec<Vec3> {
    let mut posed = skel.clone();
    for &(name, q) in rotations {
        if let Some(node) = posed.nodes.iter_mut().find(|n| n.name == name) {
            node.rotation = quat_mul(node.rotation, q);
        }
    }
    let worlds = rest_world_matrices(&posed);
    posed
        .joints
        .iter()
        .map(|j| {
            let w = &worlds[j.node as usize];
            [w[3][0] as f32, w[3][1] as f32, w[3][2] as f32]
        })
        .collect()
}

struct TearStats {
    max_stretch: f32,
    max_compress: f32,
    over_3x_tris: Vec<usize>,
    worst_corner: usize,
    worst_pos: Vec3,
    inverted_tris: usize,
}

fn measure_mesh_tear(rest: &Mesh, posed: &Mesh) -> TearStats {
    let mut max_stretch = 1.0f32;
    let mut max_compress = 1.0f32;
    let mut over_3x_tris = Vec::new();
    let mut worst_corner = 0usize;
    let mut worst_pos = posed.middle();
    let mut inverted_tris = 0usize;

    for (ti, tri) in rest.triangles.iter().enumerate() {
        let rp = tri.map(|i| rest.corners[i as usize].place);
        let pp = tri.map(|i| posed.corners[i as usize].place);
        let rn = rendom_core::math::cross(sub(rp[1], rp[0]), sub(rp[2], rp[0]));
        let pn = rendom_core::math::cross(sub(pp[1], pp[0]), sub(pp[2], pp[0]));
        let r_area2 = dot(rn, rn);
        let p_area2 = dot(pn, pn);
        if r_area2 > 1e-12 && p_area2 < r_area2 * 0.02 {
            inverted_tris += 1;
        }
        let mut tri_over_3 = false;
        for (a, b) in [(0, 1), (1, 2), (2, 0)] {
            let rd = sub(rp[b], rp[a]);
            let pd = sub(pp[b], pp[a]);
            let rlen = dot(rd, rd).sqrt();
            let plen = dot(pd, pd).sqrt();
            if rlen < 1e-5 {
                continue;
            }
            let stretch = plen / rlen;
            let compress = if plen > 1e-6 { rlen / plen } else { 10.0 };
            if stretch > 3.0 {
                tri_over_3 = true;
            }
            if stretch > max_stretch {
                max_stretch = stretch;
                worst_corner = tri[a] as usize;
                worst_pos = scale(add(pp[a], pp[b]), 0.5);
            }
            if compress > max_compress {
                max_compress = compress;
            }
        }
        if tri_over_3 {
            over_3x_tris.push(ti);
        }
    }

    TearStats {
        max_stretch,
        max_compress,
        over_3x_tris,
        worst_corner,
        worst_pos,
        inverted_tris,
    }
}

/// Render the universal 3x2 bend sheet (1440x960 PNG) and return quantitative tear metrics.
pub fn render_bend_sheet(
    mesh: &Mesh,
    preset: BendPreset,
    custom_poses: &[PoseOverride],
    out_path: &Path,
) -> Result<BendReport, Error> {
    let skel = mesh.skeleton.as_ref().ok_or_else(|| {
        Error::new(
            Failure::Refused,
            "model.rig",
            "this model has no skeleton",
            "rig it first with `rendom model rig IN.glb --as human|quadruped|bird --out OUT.glb`",
        )
    })?;

    let kind = match preset {
        BendPreset::Auto => infer_rig_kind(skel, mesh),
        BendPreset::Human => RigKind::Human,
        BendPreset::Quadruped => RigKind::Quadruped,
        BendPreset::Bird => RigKind::Bird,
        BendPreset::Hand => RigKind::Hand,
    };

    let facing = detect_bilateral_left_x_sign(skel, mesh);
    // Choose optimal hero camera axes per archetype (facing the character's front!).
    let (hero_axes, side_axes, q34_axes): ([Vec3; 3], [Vec3; 3], [Vec3; 3]) = match kind {
        RigKind::Human if facing < 0.0 => (
            [[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], // Front (+Y facing)
            [[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]], // Side
            [
                [-0.70710677, -0.70710677, 0.0],
                [-0.1830127, 0.1830127, -0.9659258],
                [-0.6830127, 0.6830127, 0.25881904],
            ],
        ),
        RigKind::Human => (
            [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]], // Front (-Y facing)
            [[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], // Side
            [
                [0.70710677, 0.70710677, 0.0],
                [0.1830127, -0.1830127, -0.9659258],
                [0.6830127, -0.6830127, 0.25881904],
            ],
        ),
        RigKind::Quadruped | RigKind::Bird => (
            [[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], // Side profile
            [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]], // Front
            [
                [0.70710677, 0.70710677, 0.0],
                [0.1830127, -0.1830127, -0.9659258],
                [0.6830127, -0.6830127, 0.25881904],
            ],
        ),
        RigKind::Hand => (
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], // Top dorsal view
            [[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], // Side profile
            [
                [0.70710677, 0.5, -0.5],
                [0.0, 0.70710677, 0.70710677],
                [0.70710677, -0.5, 0.5],
            ],
        ),
    };
    let _ = side_axes;

    let mut poses = preset_poses(skel, kind, facing);
    if !custom_poses.is_empty() {
        let custom_rots: Vec<(String, Turn)> = custom_poses
            .iter()
            .map(|p| (p.joint.clone(), quat_axis_angle(p.axis, p.degrees.to_radians())))
            .collect();
        poses[0] = ("CUSTOM POSE", custom_rots);
    }

    let w = PANEL * 3;
    let h = PANEL * 2;
    let mut canvas = vec![[30u8, 35, 43, 255]; (w * h) as usize];

    let make_view = |m: &Mesh, axes: [Vec3; 3], zoom: f32, center: Option<Vec3>| {
        let span = m.size().into_iter().fold(0.0f32, f32::max).max(1e-4);
        View {
            axes,
            middle: center.unwrap_or_else(|| m.middle()),
            step: (1.16 * span / zoom) / PANEL as f32,
            size: PANEL,
        }
    };

    // Panel 1: Rest + Skeleton
    let v_rest = make_view(mesh, hero_axes, 1.0, None);
    render_clay_panel(mesh, v_rest, false, &mut canvas, w, 0, 0);
    overlay_skeleton(skel, mesh, v_rest, &mut canvas, w, h, 0, 0, None);
    draw_label(
        &mut canvas,
        w,
        h,
        12,
        12,
        &format!("REST SKELETON ({}J)", skel.joints.len()),
        [238, 242, 248, 255],
    );

    // Panel 2: Weight Zones + Skeleton
    render_weight_panel(mesh, skel, v_rest, None, &mut canvas, w, PANEL, 0);
    overlay_skeleton(skel, mesh, v_rest, &mut canvas, w, h, PANEL, 0, None);
    draw_label(&mut canvas, w, h, PANEL + 12, 12, "WEIGHT ZONES", [238, 242, 248, 255]);

    // Panels 3, 4, 5: Three Posed Bends
    let panel_slots = [(2 * PANEL, 0, hero_axes), (0, PANEL, q34_axes), (PANEL, PANEL, q34_axes)];
    let mut worst_stretch = 1.0f32;
    let mut worst_compress = 1.0f32;
    let mut worst_pos = mesh.middle();
    let mut worst_corner = 0usize;
    let mut worst_pose_name = poses[0].0.to_owned();
    let mut worst_posed_mesh = mesh.clone();
    let mut worst_axes = q34_axes;
    let mut total_inverted = 0usize;
    let mut over_3x_flags = vec![false; mesh.triangles.len()];
    let mut poses_tested = Vec::new();

    for (idx, (label, rots)) in poses.iter().take(3).enumerate() {
        let rot_refs: Vec<(&str, Turn)> = rots.iter().map(|(n, q)| (n.as_str(), *q)).collect();
        let posed = pose_mesh(mesh, &rot_refs, None);
        let stats = measure_mesh_tear(mesh, &posed);
        total_inverted += stats.inverted_tris;
        for ti in stats.over_3x_tris {
            over_3x_flags[ti] = true;
        }
        poses_tested.push((*label).to_owned());

        let (ox, oy, axes) = panel_slots[idx];
        let v = make_view(&posed, axes, 1.0, None);
        render_clay_panel(&posed, v, false, &mut canvas, w, ox, oy);
        let posed_jpos = eval_posed_skeleton_world_positions(skel, &rot_refs);
        overlay_skeleton(skel, &posed, v, &mut canvas, w, h, ox, oy, Some(&posed_jpos));
        draw_label(&mut canvas, w, h, ox + 12, oy + 12, label, [238, 242, 248, 255]);

        if stats.max_stretch >= worst_stretch {
            worst_stretch = stats.max_stretch;
            worst_compress = worst_compress.max(stats.max_compress);
            worst_pos = stats.worst_pos;
            worst_corner = stats.worst_corner;
            worst_pose_name = (*label).to_owned();
            worst_posed_mesh = posed;
            worst_axes = axes;
        }
    }

    // Panel 6: Zoomed Worst-Tear Close-Up with red target reticle!
    let ox6 = 2 * PANEL;
    let oy6 = PANEL;
    let v_tear = make_view(&worst_posed_mesh, worst_axes, 2.8, Some(worst_pos));
    render_clay_panel(&worst_posed_mesh, v_tear, true, &mut canvas, w, ox6, oy6);
    let proj = v_tear.project(worst_pos);
    let cx = ox6 as i32 + proj[0].round() as i32;
    let cy = oy6 as i32 + proj[1].round() as i32;
    let reticle_col = if worst_stretch > 1.85 {
        [255, 52, 52, 255]
    } else if worst_stretch > 1.45 {
        [255, 195, 45, 255]
    } else {
        [70, 235, 130, 255]
    };
    draw_circle_outline(&mut canvas, w, h, cx, cy, 26, 2, reticle_col);
    draw_circle_outline(&mut canvas, w, h, cx, cy, 4, 2, reticle_col);
    draw_label(
        &mut canvas,
        w,
        h,
        ox6 + 12,
        oy6 + 12,
        &format!("WORST TEAR {:.2}X", worst_stretch),
        reticle_col,
    );

    let worst_tear_bone = skel.weights.get(worst_corner).and_then(|sw| {
        let mut best_k = 0;
        for k in 1..4 {
            if sw.weights[k] > sw.weights[best_k] {
                best_k = k;
            }
        }
        skel.joints
            .get(sw.joints[best_k] as usize)
            .map(|j| j.name.clone())
    });

    save(out_path, &png([w, h], bytemuck::cast_slice(&canvas))?)?;

    let faces_over_3x = over_3x_flags.iter().filter(|&&f| f).count();
    Ok(BendReport {
        preset: kind.as_str().to_owned(),
        poses_tested,
        worst_stretch_ratio: worst_stretch,
        worst_compress_ratio: worst_compress,
        faces_over_3x,
        worst_tear_at_m: worst_pos,
        worst_tear_pose: worst_pose_name,
        worst_tear_bone,
        inverted_tris: total_inverted,
    })
}

fn render_clay_panel(
    mesh: &Mesh,
    view: View,
    wire: bool,
    canvas: &mut [[u8; 4]],
    canvas_w: u32,
    ox: u32,
    oy: u32,
) {
    let samples = raster_view(mesh, view);
    let cam_dir = normalize(view.axes[2]);
    let right_dir = normalize(view.axes[0]);
    let up_dir = normalize(scale(view.axes[1], -1.0));
    let key_dir = normalize(add(
        add(scale(cam_dir, 0.65), scale(up_dir, 0.60)),
        scale(right_dir, -0.45),
    ));
    let fill_dir = normalize(add(
        add(scale(cam_dir, 0.45), scale(right_dir, 0.72)),
        scale(up_dir, -0.15),
    ));

    for py in 0..view.size {
        for px in 0..view.size {
            let s = samples[(py * view.size + px) as usize];
            let mut rgba = if s.face == u32::MAX {
                let t = py as f32 / view.size as f32;
                [
                    (34.0 + 10.0 * (1.0 - t)) as u8,
                    (39.0 + 10.0 * (1.0 - t)) as u8,
                    (47.0 + 12.0 * (1.0 - t)) as u8,
                    255,
                ]
            } else {
                let tri = mesh.triangles[s.face as usize];
                let cs = tri.map(|i| mesh.corners[i as usize]);
                let n = normalize([
                    dot(cs.map(|c| c.normal[0]), s.bary),
                    dot(cs.map(|c| c.normal[1]), s.bary),
                    dot(cs.map(|c| c.normal[2]), s.bary),
                ]);
                let ndl = dot(n, key_dir).max(0.0);
                let wrap = (dot(n, key_dir) * 0.5 + 0.5).clamp(0.0, 1.0);
                let fill = dot(n, fill_dir).max(0.0);
                let ndv = dot(n, cam_dir).abs();
                let rim = (1.0 - ndv).powf(2.6) * 0.45;
                let base = [0.80f32, 0.73, 0.65];
                let lit = [
                    base[0] * (0.20 + 0.70 * ndl + 0.14 * wrap) + 0.08 * fill + 0.14 * rim,
                    base[1] * (0.20 + 0.67 * ndl + 0.13 * wrap) + 0.10 * fill + 0.16 * rim,
                    base[2] * (0.22 + 0.62 * ndl + 0.12 * wrap) + 0.14 * fill + 0.20 * rim,
                ];
                let mut rgb = lit.map(|v| (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8);
                if wire {
                    let edge_d = s.bary[0].min(s.bary[1]).min(s.bary[2]);
                    if edge_d < 0.055 {
                        let a = 1.0 - (edge_d / 0.055).clamp(0.0, 1.0);
                        for k in 0..3 {
                            rgb[k] = ((rgb[k] as f32) * (1.0 - 0.65 * a) + 20.0 * (0.65 * a)) as u8;
                        }
                    }
                }
                [rgb[0], rgb[1], rgb[2], 255]
            };
            if px == 0 || py == 0 {
                rgba = [56, 63, 74, 255];
            }
            canvas[((oy + py) * canvas_w + (ox + px)) as usize] = rgba;
        }
    }
}

/// Draw skeleton bone sticks (yellow) and joint dots (cyan; root red; outside-bbox magenta) on a panel.
pub(crate) fn overlay_skeleton(
    skel: &Skeleton,
    mesh: &Mesh,
    view: View,
    canvas: &mut [[u8; 4]],
    canvas_w: u32,
    canvas_h: u32,
    ox: u32,
    oy: u32,
    jpos_override: Option<&[Vec3]>,
) {
    let owned_jpos;
    let jpos: &[Vec3] = match jpos_override {
        Some(p) => p,
        None => {
            let worlds = rest_world_matrices(skel);
            owned_jpos = skel
                .joints
                .iter()
                .map(|j| {
                    let w = &worlds[j.node as usize];
                    [w[3][0] as f32, w[3][1] as f32, w[3][2] as f32]
                })
                .collect::<Vec<_>>();
            &owned_jpos
        }
    };

    let mut node_to_j: HashMap<u32, usize> = HashMap::new();
    for (ji, j) in skel.joints.iter().enumerate() {
        node_to_j.insert(j.node, ji);
    }

    let proj: Vec<[i32; 2]> = jpos
        .iter()
        .map(|&p| {
            let q = view.project(p);
            [ox as i32 + q[0].round() as i32, oy as i32 + q[1].round() as i32]
        })
        .collect();

    let clip = (ox as i32, oy as i32, (ox + view.size) as i32, (oy + view.size) as i32);

    // Bone sticks first.
    for (ji, j) in skel.joints.iter().enumerate() {
        let mut p = skel.nodes[j.node as usize].parent;
        while let Some(pn) = p {
            if let Some(&pji) = node_to_j.get(&pn) {
                draw_line(
                    canvas,
                    canvas_w,
                    canvas_h,
                    clip,
                    proj[pji][0],
                    proj[pji][1],
                    proj[ji][0],
                    proj[ji][1],
                    [255, 224, 64, 255],
                );
                break;
            }
            p = skel.nodes[pn as usize].parent;
        }
    }

    let m_lo = mesh.bounds[0];
    let m_hi = mesh.bounds[1];
    let span = mesh.size();
    let pad = [
        (span[0] * 0.05).max(0.01),
        (span[1] * 0.05).max(0.01),
        (span[2] * 0.05).max(0.01),
    ];

    // Joint dots on top.
    for (ji, j) in skel.joints.iter().enumerate() {
        let p = jpos[ji];
        let is_root = skel.nodes[j.node as usize].parent.is_none();
        let outside = (0..3).any(|k| p[k] < m_lo[k] - pad[k] || p[k] > m_hi[k] + pad[k]);
        let col = if outside && jpos_override.is_none() {
            [255, 45, 210, 255]
        } else if is_root {
            [255, 72, 72, 255]
        } else {
            [62, 240, 255, 255]
        };
        let r = if is_root || outside { 4 } else { 3 };
        draw_disc(canvas, canvas_w, canvas_h, clip, proj[ji][0], proj[ji][1], r + 1, [14, 16, 20, 255]);
        draw_disc(canvas, canvas_w, canvas_h, clip, proj[ji][0], proj[ji][1], r, col);
    }
}

fn draw_line(
    canvas: &mut [[u8; 4]],
    w: u32,
    h: u32,
    clip: (i32, i32, i32, i32),
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    col: [u8; 4],
) {
    let steps = (x1 - x0).abs().max((y1 - y0).abs()).max(1);
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let px = (x0 as f32 + (x1 - x0) as f32 * t).round() as i32;
        let py = (y0 as f32 + (y1 - y0) as f32 * t).round() as i32;
        for dy in 0..=1 {
            for dx in 0..=1 {
                let x = px + dx;
                let y = py + dy;
                if x >= clip.0 && x < clip.2 && y >= clip.1 && y < clip.3 && x >= 0 && y >= 0 && (x as u32) < w && (y as u32) < h {
                    canvas[(y as u32 * w + x as u32) as usize] = col;
                }
            }
        }
    }
}

fn draw_disc(
    canvas: &mut [[u8; 4]],
    w: u32,
    h: u32,
    clip: (i32, i32, i32, i32),
    cx: i32,
    cy: i32,
    r: i32,
    col: [u8; 4],
) {
    for dy in -r..=r {
        for dx in -r..=r {
            if dx * dx + dy * dy <= r * r {
                let x = cx + dx;
                let y = cy + dy;
                if x >= clip.0 && x < clip.2 && y >= clip.1 && y < clip.3 && x >= 0 && y >= 0 && (x as u32) < w && (y as u32) < h {
                    canvas[(y as u32 * w + x as u32) as usize] = col;
                }
            }
        }
    }
}

fn draw_circle_outline(
    canvas: &mut [[u8; 4]],
    w: u32,
    h: u32,
    cx: i32,
    cy: i32,
    r: i32,
    thickness: i32,
    col: [u8; 4],
) {
    let r_out = (r + thickness) * (r + thickness);
    let r_in = (r - thickness).max(0) * (r - thickness).max(0);
    for dy in -(r + thickness)..=(r + thickness) {
        for dx in -(r + thickness)..=(r + thickness) {
            let d2 = dx * dx + dy * dy;
            if d2 <= r_out && d2 >= r_in {
                let x = cx + dx;
                let y = cy + dy;
                if x >= 0 && y >= 0 && (x as u32) < w && (y as u32) < h {
                    canvas[(y as u32 * w + x as u32) as usize] = col;
                }
            }
        }
    }
}

pub(crate) fn draw_label(
    canvas: &mut [[u8; 4]],
    w: u32,
    h: u32,
    mut x: u32,
    y: u32,
    text: &str,
    col: [u8; 4],
) {
    for ch in text.chars() {
        let bits = glyph_5x7(ch);
        for (ry, &row) in bits.iter().enumerate() {
            for rx in 0..5u32 {
                if (row >> (4 - rx)) & 1 != 0 {
                    for dy in 0..2u32 {
                        for dx in 0..2u32 {
                            let px = x + rx * 2 + dx;
                            let py = y + (ry as u32) * 2 + dy;
                            if px < w && py < h {
                                canvas[(py * w + px) as usize] = col;
                            }
                        }
                    }
                }
            }
        }
        x += 12;
    }
}

fn glyph_5x7(c: char) -> [u8; 7] {
    match c.to_ascii_uppercase() {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x0E, 0x11, 0x01, 0x06, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x0E, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x01, 0x0E],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        _ => [0; 7],
    }
}
