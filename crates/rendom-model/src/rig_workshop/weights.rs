//! Skin weight diagnostics (`check_rig`, `weights show`), editing (`smooth`, `limit`, `assign`,
//! `mirror`), cross-mesh LOD `transfer`, and heatmap rendering.

use super::bend::{BendPreset, audit_bend_poses};
use super::bind::{
    WeldedGraph, build_bone_segments, laplacian_smooth_dense, point_segment_dist, top_k_normalized,
};
use super::cloth_fix::audit_arm_cloth;
use super::joints::{
    bone_side_oriented, detect_bilateral_left_x_sign, find_joint, is_nameless_bone,
    matched_retarget_chains, opposite_side_name, rest_world_matrices, skeleton_midline_x,
};
use crate::view::{View, raster_view};
use crate::{png, save};
use rayon::prelude::*;
use rendom_core::math::{Vec3, add, cross, dot, normalize, scale, sub};
use rendom_core::{Error, Failure};
use rendom_mesh::retarget::matches_canonical_contract;
use rendom_mesh::{Mesh, Skeleton, SkinMode, SkinWeight};
use serde::Serialize;
use std::collections::HashMap;
use std::path::Path;

fn rig_err(msg: impl Into<String>, next: &str) -> Error {
    Error::new(Failure::Refused, "model.rig", msg, next)
}

#[derive(Debug, Clone, Serialize)]
pub struct OutsideJoint {
    pub name: String,
    pub at_m: Vec3,
    pub distance_m: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct RigCheck {
    pub joints: usize,
    pub skin_mode: String,
    pub clips: Vec<String>,
    pub unweighted_corners: usize,
    pub bad_weight_sum_corners: usize,
    pub max_weight_sum_error: f32,
    pub oob_joint_refs: usize,
    pub joints_outside_body: Vec<OutsideJoint>,
    pub nameless_chains: Vec<String>,
    pub left_right_bleed_corners: usize,
    pub far_assigned_corners: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub worst_far_bone: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub worst_far_box: Option<[f32; 6]>,
    pub arm_cloth_bleed_corners: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub welded_arm_sides: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub worst_arm_cloth_bone: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub worst_arm_cloth_at_m: Option<Vec3>,
    pub bend_max_stretch: f32,
    pub bend_stretch_over_3_faces: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bend_worst_pose: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bend_worst_at_m: Option<Vec3>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bend_worst_bone: Option<String>,
    pub hanging_cloth_detected: bool,
    pub avg_influences: f32,
    pub canonical_human: bool,
    pub retarget_chains_matched: Vec<String>,
}

impl RigCheck {
    pub fn has_faults(&self) -> bool {
        self.unweighted_corners > 0
            || self.bad_weight_sum_corners > 0
            || self.oob_joint_refs > 0
            || !self.joints_outside_body.is_empty()
            || !self.nameless_chains.is_empty()
            || self.left_right_bleed_corners > 0
            || self.far_assigned_corners > 0
            || self.arm_cloth_bleed_corners > 0
            || !self.welded_arm_sides.is_empty()
            || self.bend_stretch_over_3_faces > 0
            || self.bend_max_stretch > 3.0
    }

    /// Concrete fault reasons (with exact places) and matching single-command cures.
    pub fn fault_messages_and_cures(&self, input_label: &str) -> (Vec<String>, Vec<String>) {
        let mut reasons = Vec::new();
        let mut cures = Vec::new();
        if self.unweighted_corners > 0 || self.bad_weight_sum_corners > 0 || self.oob_joint_refs > 0
        {
            reasons.push(format!(
                "{} unweighted, {} bad-sum, {} out-of-range bone corner(s)",
                self.unweighted_corners, self.bad_weight_sum_corners, self.oob_joint_refs
            ));
            cures.push(format!(
                "rendom model weights limit {input_label} --out fixed.glb"
            ));
        }
        if let Some(first) = self.joints_outside_body.first() {
            reasons.push(format!(
                "{} joint(s) lie outside the body (e.g. `{}` at [{:.3}, {:.3}, {:.3}])",
                self.joints_outside_body.len(),
                first.name,
                first.at_m[0],
                first.at_m[1],
                first.at_m[2]
            ));
            cures.push(format!(
                "rendom model joints move {input_label} {} --by DX,DY,DZ --out fixed.glb",
                first.name
            ));
        }
        if !self.nameless_chains.is_empty() {
            reasons.push(format!(
                "{} unnamed bone(s) block retargeting (e.g. `{}`)",
                self.nameless_chains.len(),
                self.nameless_chains[0]
            ));
            cures.push(format!(
                "rendom model joints rename {input_label} --canonical --out named.glb"
            ));
        }
        if self.left_right_bleed_corners > 0 {
            reasons.push(format!(
                "{} corner(s) bleed across the left/right midline",
                self.left_right_bleed_corners
            ));
            cures.push(format!(
                "rendom model weights mirror {input_label} --from L --out clean.glb"
            ));
        }
        if self.arm_cloth_bleed_corners > 0 || !self.welded_arm_sides.is_empty() {
            let bone = self
                .worst_arm_cloth_bone
                .as_deref()
                .unwrap_or("arm/hand");
            let place = self
                .worst_arm_cloth_at_m
                .map(|p| format!(" at [{:.3}, {:.3}, {:.3}]", p[0], p[1], p[2]))
                .unwrap_or_default();
            let weld_note = if self.welded_arm_sides.is_empty() {
                String::new()
            } else {
                format!(
                    " (arm side(s) [{}] welded to coat below armpit)",
                    self.welded_arm_sides.join(", ")
                )
            };
            reasons.push(format!(
                "{} corner(s) on torso/coat follow `{bone}`{place}{weld_note}",
                self.arm_cloth_bleed_corners
            ));
            cures.push(format!(
                "rendom model weights cloth {input_label} --out clean.glb"
            ));
        }
        if self.bend_stretch_over_3_faces > 0 || self.bend_max_stretch > 3.0 {
            let pose = self.bend_worst_pose.as_deref().unwrap_or("bend pose");
            let bone = self.bend_worst_bone.as_deref().unwrap_or("joint");
            let place = self
                .bend_worst_at_m
                .map(|p| format!(" at [{:.3}, {:.3}, {:.3}]", p[0], p[1], p[2]))
                .unwrap_or_default();
            reasons.push(format!(
                "{} face(s) stretch over 3x (worst {:.2}x near `{bone}`{place} during {pose})",
                self.bend_stretch_over_3_faces, self.bend_max_stretch
            ));
            let cloth_cure = format!("rendom model weights cloth {input_label} --out clean.glb");
            if (self.arm_cloth_bleed_corners > 0
                || !self.welded_arm_sides.is_empty()
                || self.hanging_cloth_detected)
                && !cures.contains(&cloth_cure)
            {
                cures.push(cloth_cure);
            } else if !cures.iter().any(|c| c.contains("weights smooth")) {
                cures.push(format!(
                    "rendom model weights smooth {input_label} --passes 6 --out clean.glb"
                ));
            }
        }
        if self.far_assigned_corners > 0
            && let (Some(bone), Some(b)) = (&self.worst_far_bone, self.worst_far_box)
        {
            reasons.push(format!(
                "{} far-assigned corner(s) pulled by `{bone}`",
                self.far_assigned_corners
            ));
            cures.push(format!(
                "rendom model weights assign {input_label} --bone TARGET --from-bone {bone} --box {:.3},{:.3},{:.3},{:.3},{:.3},{:.3} --out clean.glb",
                b[0], b[1], b[2], b[3], b[4], b[5]
            ));
        }
        (reasons, cures)
    }
}

/// Comprehensive skeleton & skin-weight audit (used by `model check`, `model rig`, `model weights show`).
pub fn check_rig(mesh: &Mesh) -> Option<RigCheck> {
    let skel = mesh.skeleton.as_ref()?;
    let n_joints = skel.joints.len();
    let worlds = rest_world_matrices(skel);
    let segs = build_bone_segments(skel, mesh);
    let m_lo = mesh.bounds[0];
    let m_hi = mesh.bounds[1];
    let span = mesh.size();
    let max_span = span[0].max(span[1]).max(span[2]).max(1e-4);
    let mid_x = skeleton_midline_x(skel, mesh);
    let midline_guard = (span[0] * 0.015).max(0.008);
    let left_x_sign = detect_bilateral_left_x_sign(skel, mesh);
    let pad = [
        (span[0] * 0.05).max(0.01),
        (span[1] * 0.05).max(0.01),
        (span[2] * 0.05).max(0.01),
    ];

    // Check joints outside mesh bounding box.
    let mut joints_outside_body = Vec::new();
    let mut nameless_chains = Vec::new();
    for (ji, j) in skel.joints.iter().enumerate() {
        let w = &worlds[j.node as usize];
        let p = [w[3][0] as f32, w[3][1] as f32, w[3][2] as f32];
        if is_nameless_bone(&j.name) {
            nameless_chains.push(j.name.clone());
        }
        // Floor-level `root` node at Z=min is intentional; don't flag it unless far outside bbox.
        let low = j.name.to_ascii_lowercase();
        let is_root = low == "root" || low == "armature";
        let mut excess = [0.0f32; 3];
        for k in 0..3 {
            if p[k] < m_lo[k] - pad[k] {
                excess[k] = (m_lo[k] - pad[k]) - p[k];
            } else if p[k] > m_hi[k] + pad[k] {
                excess[k] = p[k] - (m_hi[k] + pad[k]);
            }
        }
        let dist = dot(excess, excess).sqrt();
        if dist > 0.0 && !(is_root && dist < max_span * 0.15) {
            joints_outside_body.push(OutsideJoint {
                name: j.name.clone(),
                at_m: p,
                distance_m: dist,
            });
        }
        let _ = ji;
    }

    // Per-corner weight inspection.
    let mut unweighted_corners = 0usize;
    let mut bad_weight_sum_corners = 0usize;
    let mut max_weight_sum_error = 0.0f32;
    let mut oob_joint_refs = 0usize;
    let mut left_right_bleed_corners = 0usize;
    let mut total_active_infl = 0usize;

    // Collect per-bone distances to detect far-assigned stray patches (e.g. coat hem on forearm).
    let mut bone_dists: Vec<Vec<f32>> = vec![Vec::new(); n_joints];
    let mut corner_dom: Vec<(usize, f32)> = Vec::with_capacity(skel.weights.len());

    for (ci, sw) in skel.weights.iter().enumerate() {
        let p = skel
            .rest_places
            .get(ci)
            .copied()
            .or_else(|| mesh.corners.get(ci).map(|c| c.place))
            .unwrap_or([0.0; 3]);
        let has_nan = sw.weights.iter().any(|w| !w.is_finite());
        let sum: f32 = sw.weights.iter().sum();
        if has_nan || sum < 1e-4 {
            unweighted_corners += 1;
            bad_weight_sum_corners += 1;
            corner_dom.push((usize::MAX, 0.0));
            continue;
        }
        let err = (sum - 1.0).abs();
        if err > max_weight_sum_error {
            max_weight_sum_error = err;
        }
        if err > 1e-3 {
            bad_weight_sum_corners += 1;
        }

        let dx = p[0] - mid_x;
        let mut bleed = false;
        let mut best_ji = 0usize;
        let mut best_w = -1.0f32;
        for k in 0..4 {
            let w = sw.weights[k];
            if w > 1e-4 {
                total_active_infl += 1;
                let ji = sw.joints[k] as usize;
                if ji >= n_joints {
                    oob_joint_refs += 1;
                    continue;
                }
                if w > best_w {
                    best_w = w;
                    best_ji = ji;
                }
                if w > 0.05 && left_x_sign != 0.0 {
                    let bside = segs[ji].side;
                    let sdx = dx * left_x_sign;
                    if (sdx > midline_guard && bside < 0) || (sdx < -midline_guard && bside > 0) {
                        bleed = true;
                    }
                }
            }
        }
        if bleed {
            left_right_bleed_corners += 1;
        }
        if best_w > 0.0 && best_ji < n_joints {
            let (d, _) = point_segment_dist(p, segs[best_ji].start, segs[best_ji].end);
            bone_dists[best_ji].push(d);
            corner_dom.push((best_ji, d));
        } else {
            corner_dom.push((usize::MAX, 0.0));
        }
    }

    // Compute per-bone median distance to identify true spatial outliers (like forearm pulling a coat hem).
    let mut bone_median = vec![0.0f32; n_joints];
    for (bi, ds) in bone_dists.iter_mut().enumerate() {
        if !ds.is_empty() {
            ds.sort_unstable_by(f32::total_cmp);
            bone_median[bi] = ds[ds.len() / 2];
        }
    }

    let mut far_assigned_corners = 0usize;
    let mut far_by_bone: HashMap<usize, Vec<Vec3>> = HashMap::new();
    let abs_far_thresh = max_span * 0.28;
    let rel_min_thresh = max_span * 0.13;
    for (ci, &(bi, d)) in corner_dom.iter().enumerate() {
        if bi >= n_joints {
            continue;
        }
        let is_far_dist = d > abs_far_thresh || (d > rel_min_thresh && d > bone_median[bi] * 2.8);
        if is_far_dist {
            let p = skel
                .rest_places
                .get(ci)
                .copied()
                .unwrap_or_else(|| mesh.corners[ci].place);
            // Only flag as mis-assigned when a DIFFERENT valid non-root bone is clearly closer
            // (so the outer tip of a flaring coat tail genuinely closest to pelvis is not a fault).
            let mut nearest_d = d;
            for (obi, oseg) in segs.iter().enumerate() {
                if obi == bi || oseg.is_origin_root {
                    continue;
                }
                let (od, _) = point_segment_dist(p, oseg.start, oseg.end);
                if od < nearest_d {
                    nearest_d = od;
                }
            }
            if d > nearest_d * 1.55 {
                far_assigned_corners += 1;
                far_by_bone.entry(bi).or_default().push(p);
            }
        }
    }

    let (worst_far_bone, worst_far_box) = far_by_bone
        .into_iter()
        .max_by_key(|(_, pts)| pts.len())
        .map(|(bi, pts)| {
            let mut lo = [f32::INFINITY; 3];
            let mut hi = [f32::NEG_INFINITY; 3];
            for p in pts {
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
            let pad_b = max_span * 0.01;
            (
                Some(skel.joints[bi].name.clone()),
                Some([
                    lo[0] - pad_b,
                    lo[1] - pad_b,
                    lo[2] - pad_b,
                    hi[0] + pad_b,
                    hi[1] + pad_b,
                    hi[2] + pad_b,
                ]),
            )
        })
        .unwrap_or((None, None));

    let avg_influences = if skel.weights.is_empty() {
        0.0
    } else {
        total_active_infl as f32 / skel.weights.len() as f32
    };

    let cloth_audit = audit_arm_cloth(mesh);
    let bend_audit = audit_bend_poses(mesh, BendPreset::Auto).unwrap_or_default();

    Some(RigCheck {
        joints: n_joints,
        skin_mode: skel.skin_mode.as_str().to_owned(),
        clips: skel.clips.iter().map(|c| c.name.clone()).collect(),
        unweighted_corners,
        bad_weight_sum_corners,
        max_weight_sum_error,
        oob_joint_refs,
        joints_outside_body,
        nameless_chains,
        left_right_bleed_corners,
        far_assigned_corners,
        worst_far_bone,
        worst_far_box,
        arm_cloth_bleed_corners: cloth_audit.bleed_corners,
        welded_arm_sides: cloth_audit.welded_arm_sides,
        worst_arm_cloth_bone: cloth_audit.worst_bone,
        worst_arm_cloth_at_m: cloth_audit.worst_at_m,
        bend_max_stretch: bend_audit.max_stretch,
        bend_stretch_over_3_faces: bend_audit.faces_over_3x,
        bend_worst_pose: bend_audit.worst_pose,
        bend_worst_at_m: bend_audit.worst_at_m,
        bend_worst_bone: bend_audit.worst_bone,
        hanging_cloth_detected: cloth_audit.hanging_cloth_detected,
        avg_influences,
        canonical_human: matches_canonical_contract(skel),
        retarget_chains_matched: matched_retarget_chains(skel),
    })
}

#[derive(Debug, Clone, Serialize)]
pub struct WeightsSkinReport {
    pub previous_mode: String,
    pub skin_mode: String,
    pub joints: usize,
}

/// Switch a rigged model between linear-blend skinning (`linear`) and dual-quaternion skinning
/// (`dual`), stored in the GLB skin extras so existing unmarked files stay linear bit-for-bit.
pub fn weights_skin(mesh: &mut Mesh, mode: SkinMode) -> Result<WeightsSkinReport, Error> {
    let skel = mesh
        .skeleton
        .as_mut()
        .ok_or_else(|| rig_err("this model has no skeleton", "rig the model first"))?;
    let previous_mode = skel.skin_mode.as_str().to_owned();
    skel.skin_mode = mode;
    Ok(WeightsSkinReport {
        previous_mode,
        skin_mode: mode.as_str().to_owned(),
        joints: skel.joints.len(),
    })
}

/// Convert `skel.weights` to dense welded-vertex rows `[nu][n_joints]`.
fn to_dense_welded(skel: &Skeleton, graph: &WeldedGraph) -> Vec<Vec<f32>> {
    let nu = graph.unique_pos.len();
    let n_joints = skel.joints.len();
    let mut dense = vec![vec![0.0f32; n_joints]; nu];
    let mut counts = vec![0u32; nu];
    for (ci, sw) in skel.weights.iter().enumerate() {
        let u = graph.corner_to_unique[ci];
        counts[u] += 1;
        for k in 0..4 {
            let w = sw.weights[k];
            let ji = sw.joints[k] as usize;
            if w.is_finite() && w > 0.0 && ji < n_joints {
                dense[u][ji] += w;
            }
        }
    }
    for u in 0..nu {
        let s: f32 = dense[u].iter().sum();
        if s > 1e-12 {
            for v in &mut dense[u] {
                *v /= s;
            }
        }
    }
    dense
}

fn write_back_dense(
    mesh: &mut Mesh,
    graph: &WeldedGraph,
    dense: &[Vec<f32>],
    max_k: usize,
    drop_thresh: f32,
) {
    let unique_skin: Vec<SkinWeight> = dense
        .iter()
        .map(|row| top_k_normalized(row, max_k, drop_thresh))
        .collect();
    if let Some(skel) = &mut mesh.skeleton {
        for (ci, sw) in skel.weights.iter_mut().enumerate() {
            *sw = unique_skin[graph.corner_to_unique[ci]];
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct WeightsEditReport {
    pub affected_corners: usize,
    pub total_corners: usize,
    pub unweighted_corners: usize,
    pub max_weight_sum_error: f32,
    pub left_right_bleed_corners: usize,
    pub far_assigned_corners: usize,
}

fn finish_weights_report(mesh: &Mesh, affected_corners: usize) -> WeightsEditReport {
    let audit = check_rig(mesh);
    WeightsEditReport {
        affected_corners,
        total_corners: mesh.corners.len(),
        unweighted_corners: audit.as_ref().map_or(0, |a| a.unweighted_corners),
        max_weight_sum_error: audit.as_ref().map_or(0.0, |a| a.max_weight_sum_error),
        left_right_bleed_corners: audit.as_ref().map_or(0, |a| a.left_right_bleed_corners),
        far_assigned_corners: audit.as_ref().map_or(0, |a| a.far_assigned_corners),
    }
}

pub enum SmoothRegion {
    All,
    Bone(String),
    Box([f32; 6]),
}

/// Geodesic edge-only Laplacian smoothing of skin weights (never leaks across air gaps).
pub fn weights_smooth(
    mesh: &mut Mesh,
    passes: u32,
    region: SmoothRegion,
) -> Result<WeightsEditReport, Error> {
    let skel = mesh
        .skeleton
        .as_ref()
        .ok_or_else(|| rig_err("this model has no skeleton", "rig the model first"))?
        .clone();
    let graph = WeldedGraph::build(mesh);
    let nu = graph.unique_pos.len();
    let mut dense = to_dense_welded(&skel, &graph);
    let segs = build_bone_segments(&skel, mesh);
    let sides: Vec<i8> = segs.iter().map(|s| s.side).collect();
    let span = mesh.size();
    let mid_x = skeleton_midline_x(&skel, mesh);
    let midline_guard = (span[0] * 0.015).max(0.008);

    let mask: Option<Vec<bool>> = match region {
        SmoothRegion::All => None,
        SmoothRegion::Bone(bname) => {
            let bi = find_joint(&skel, &bname).ok_or_else(|| {
                rig_err(format!("unknown bone \"{bname}\""), "check `rendom model joints show`")
            })?;
            let m: Vec<bool> = (0..nu).map(|vi| dense[vi][bi] > 0.02).collect();
            Some(m)
        }
        SmoothRegion::Box([x0, y0, z0, x1, y1, z1]) => {
            let (lo, hi) = (
                [x0.min(x1), y0.min(y1), z0.min(z1)],
                [x0.max(x1), y0.max(y1), z0.max(z1)],
            );
            let m: Vec<bool> = (0..nu)
                .map(|vi| {
                    let p = graph.unique_pos[vi];
                    p[0] >= lo[0]
                        && p[0] <= hi[0]
                        && p[1] >= lo[1]
                        && p[1] <= hi[1]
                        && p[2] >= lo[2]
                        && p[2] <= hi[2]
                })
                .collect();
            Some(m)
        }
    };

    let affected_unique = match &mask {
        Some(m) => m.iter().filter(|&&b| b).count(),
        None => nu,
    };
    let left_x_sign = detect_bilateral_left_x_sign(&skel, mesh);
    laplacian_smooth_dense(
        &mut dense,
        &graph,
        &sides,
        mid_x,
        midline_guard,
        left_x_sign,
        passes,
        mask.as_deref(),
    );
    write_back_dense(mesh, &graph, &dense, 4, 1e-4);
    let affected_corners = match &mask {
        Some(m) => graph.corner_to_unique.iter().filter(|&&u| m[u]).count(),
        None => mesh.corners.len(),
    };
    let _ = affected_unique;
    Ok(finish_weights_report(mesh, affected_corners))
}

/// Limit per-vertex influences to `max_influences` (1..=4), drop weights `< drop_threshold`,
/// fix unweighted corners via nearest bone, and renormalize strictly to `1.0`.
pub fn weights_limit(
    mesh: &mut Mesh,
    max_influences: usize,
    drop_threshold: f32,
) -> Result<WeightsEditReport, Error> {
    if !(1..=4).contains(&max_influences) {
        return Err(rig_err(
            format!("--max {max_influences} must be between 1 and 4"),
            "choose --max 1, 2, 3, or 4",
        ));
    }
    let skel = mesh
        .skeleton
        .as_ref()
        .ok_or_else(|| rig_err("this model has no skeleton", "rig the model first"))?
        .clone();
    let graph = WeldedGraph::build(mesh);
    let mut dense = to_dense_welded(&skel, &graph);
    let segs = build_bone_segments(&skel, mesh);

    // Repair any unweighted vertices by assigning to their nearest valid bone.
    for (vi, row) in dense.iter_mut().enumerate() {
        let s: f32 = row.iter().sum();
        if s <= 1e-6 || !s.is_finite() {
            let p = graph.unique_pos[vi];
            let best_bi = segs
                .iter()
                .enumerate()
                .filter(|(_, seg)| !seg.is_origin_root)
                .map(|(bi, seg)| (bi, point_segment_dist(p, seg.start, seg.end).0))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map_or(0, |(bi, _)| bi);
            row.fill(0.0);
            row[best_bi] = 1.0;
        }
    }
    write_back_dense(mesh, &graph, &dense, max_influences, drop_threshold.max(0.0));
    Ok(finish_weights_report(mesh, mesh.corners.len()))
}

pub struct AssignSelection {
    pub box_aabb: Option<[f32; 6]>,
    pub part_name: Option<String>,
    pub from_bone: Option<String>,
}

/// Reassign a selected patch (`--box`, `--part`, and/or `--from-bone`) to `target_bone` with
/// optional boundary smoothing so a stray coat hem moves cleanly from the arm to the thigh in one command.
pub fn weights_assign(
    mesh: &mut Mesh,
    target_bone: &str,
    sel: AssignSelection,
    blend: f32,
    smooth_passes: u32,
) -> Result<WeightsEditReport, Error> {
    let skel = mesh
        .skeleton
        .as_ref()
        .ok_or_else(|| rig_err("this model has no skeleton", "rig the model first"))?
        .clone();
    let target_bi = find_joint(&skel, target_bone).ok_or_else(|| {
        rig_err(
            format!("unknown bone \"{target_bone}\""),
            "check `rendom model joints show IN.glb`",
        )
    })?;
    let from_bi = match &sel.from_bone {
        Some(fb) => Some(find_joint(&skel, fb).ok_or_else(|| {
            rig_err(
                format!("unknown --from-bone \"{fb}\""),
                "check `rendom model joints show IN.glb`",
            )
        })?),
        None => None,
    };
    if sel.box_aabb.is_none() && sel.part_name.is_none() && from_bi.is_none() {
        return Err(rig_err(
            "weights assign needs --box, --part, or --from-bone",
            "specify which vertices to reassign",
        ));
    }

    let graph = WeldedGraph::build(mesh);
    let nu = graph.unique_pos.len();
    let mut dense = to_dense_welded(&skel, &graph);

    let mut part_mask: Option<Vec<bool>> = None;
    if let Some(pname) = &sel.part_name {
        let mut m = vec![false; nu];
        let mut found_part = false;
        for part in &mesh.parts {
            if part.node.eq_ignore_ascii_case(pname)
                || mesh
                    .materials
                    .get(part.material as usize)
                    .is_some_and(|mat| mat.name.eq_ignore_ascii_case(pname))
            {
                found_part = true;
                let start = part.first as usize;
                let end = (start + part.count as usize).min(mesh.triangles.len());
                for tri in &mesh.triangles[start..end] {
                    for &ci in tri {
                        m[graph.corner_to_unique[ci as usize]] = true;
                    }
                }
            }
        }
        if !found_part {
            let available: Vec<_> = mesh.parts.iter().map(|p| p.node.as_str()).collect();
            return Err(rig_err(
                format!("unknown part \"{pname}\""),
                &format!("available parts: {}", available.join(", ")),
            ));
        }
        part_mask = Some(m);
    }

    let box_bounds = sel.box_aabb.map(|[x0, y0, z0, x1, y1, z1]| {
        (
            [x0.min(x1), y0.min(y1), z0.min(z1)],
            [x0.max(x1), y0.max(y1), z0.max(z1)],
        )
    });
    let alpha = blend.clamp(0.0, 1.0);
    let mut selected = vec![false; nu];

    for vi in 0..nu {
        if let Some((lo, hi)) = box_bounds {
            let p = graph.unique_pos[vi];
            if p[0] < lo[0]
                || p[0] > hi[0]
                || p[1] < lo[1]
                || p[1] > hi[1]
                || p[2] < lo[2]
                || p[2] > hi[2]
            {
                continue;
            }
        }
        if let Some(ref pm) = part_mask
            && !pm[vi]
        {
            continue;
        }
        if let Some(fbi) = from_bi {
            // Transfer weight specifically from `from_bone` -> `target_bone` (keeps other bones' smooth falloff intact!).
            let fw = dense[vi][fbi];
            if fw <= 1e-4 {
                continue;
            }
            let moved = fw * alpha;
            dense[vi][fbi] -= moved;
            dense[vi][target_bi] += moved;
            selected[vi] = true;
        } else {
            for v in &mut dense[vi] {
                *v *= 1.0 - alpha;
            }
            dense[vi][target_bi] += alpha;
            selected[vi] = true;
        }
        let s: f32 = dense[vi].iter().sum();
        if s > 1e-12 {
            for v in &mut dense[vi] {
                *v /= s;
            }
        }
    }

    // Optional boundary smoothing around the edited patch so transitions bend cleanly.
    if smooth_passes > 0 {
        let mut ring = selected.clone();
        for vi in 0..nu {
            if selected[vi] {
                for &(nb, _) in &graph.adj[vi] {
                    ring[nb] = true;
                }
            }
        }
        let segs = build_bone_segments(&skel, mesh);
        let sides: Vec<i8> = segs.iter().map(|s| s.side).collect();
        let span = mesh.size();
        let mid_x = skeleton_midline_x(&skel, mesh);
        let midline_guard = (span[0] * 0.015).max(0.008);
        let left_x_sign = detect_bilateral_left_x_sign(&skel, mesh);
        laplacian_smooth_dense(
            &mut dense,
            &graph,
            &sides,
            mid_x,
            midline_guard,
            left_x_sign,
            smooth_passes,
            Some(&ring),
        );
    }

    write_back_dense(mesh, &graph, &dense, 4, 1e-4);
    let affected_corners = graph.corner_to_unique.iter().filter(|&&u| selected[u]).count();
    Ok(finish_weights_report(mesh, affected_corners))
}

/// Mirror skin weights across `X = mid_x` from side `L` (`+X`) or `R` (`-X`) to the opposite side,
/// swapping paired L/R bone indices and eliminating left-right bleed.
pub fn weights_mirror(mesh: &mut Mesh, from_left: bool) -> Result<WeightsEditReport, Error> {
    let skel = mesh
        .skeleton
        .as_ref()
        .ok_or_else(|| rig_err("this model has no skeleton", "rig the model first"))?
        .clone();
    let n_joints = skel.joints.len();
    let graph = WeldedGraph::build(mesh);
    let nu = graph.unique_pos.len();
    let mut dense = to_dense_welded(&skel, &graph);
    let worlds = rest_world_matrices(&skel);
    let jpos: Vec<Vec3> = skel
        .joints
        .iter()
        .map(|j| {
            let w = &worlds[j.node as usize];
            [w[3][0] as f32, w[3][1] as f32, w[3][2] as f32]
        })
        .collect();
    let mid_x = skeleton_midline_x(&skel, mesh);
    let span = mesh.size();
    let midline_guard = (span[0] * 0.015).max(0.008);

    let left_x_sign = detect_bilateral_left_x_sign(&skel, mesh);
    let mut mirror_bone: Vec<usize> = (0..n_joints).collect();
    for (bi, j) in skel.joints.iter().enumerate() {
        if let Some(opp) = opposite_side_name(&j.name, true)
            .or_else(|| opposite_side_name(&j.name, false))
            && let Some(obi) = find_joint(&skel, &opp)
        {
            mirror_bone[bi] = obi;
            continue;
        }
        let side = bone_side_oriented(&j.name, jpos[bi][0] - mid_x, span[0], left_x_sign);
        if side != 0 {
            let target_p = [2.0 * mid_x - jpos[bi][0], jpos[bi][1], jpos[bi][2]];
            if let Some((best_i, _)) = jpos
                .iter()
                .enumerate()
                .map(|(k, &p)| {
                    let d = sub(p, target_p);
                    (k, dot(d, d))
                })
                .min_by(|a, b| a.1.total_cmp(&b.1))
            {
                mirror_bone[bi] = best_i;
            }
        }
    }

    let bone_sides: Vec<i8> = (0..n_joints)
        .map(|bi| bone_side_oriented(&skel.joints[bi].name, jpos[bi][0] - mid_x, span[0], left_x_sign))
        .collect();

    // Collect source-side vertex indices.
    let src_verts: Vec<usize> = (0..nu)
        .filter(|&vi| {
            let dx = graph.unique_pos[vi][0] - mid_x;
            if from_left { dx >= -midline_guard } else { dx <= midline_guard }
        })
        .collect();

    // First clean source side of any opposite-side bleed.
    let src_dense = dense.clone();
    let mut affected = vec![false; nu];

    let updated: Vec<(usize, Vec<f32>)> = (0..nu)
        .into_par_iter()
        .filter_map(|vi| {
            let p = graph.unique_pos[vi];
            let dx = p[0] - mid_x;
            let is_target = if from_left { dx < -1e-4 } else { dx > 1e-4 };
            if !is_target {
                // Clean source side of opposite-side bleed.
                let mut row = src_dense[vi].clone();
                let mut changed = false;
                for bi in 0..n_joints {
                    if (dx > midline_guard && bone_sides[bi] < 0)
                        || (dx < -midline_guard && bone_sides[bi] > 0)
                    {
                        if row[bi] > 0.0 {
                            row[bi] = 0.0;
                            changed = true;
                        }
                    }
                }
                if changed {
                    let s: f32 = row.iter().sum();
                    if s > 1e-12 {
                        for v in &mut row {
                            *v /= s;
                        }
                    }
                    return Some((vi, row));
                }
                return None;
            }
            let mirror_p = [2.0 * mid_x - p[0], p[1], p[2]];
            let best_src = src_verts
                .iter()
                .copied()
                .min_by(|&a, &b| {
                    let da = sub(graph.unique_pos[a], mirror_p);
                    let db = sub(graph.unique_pos[b], mirror_p);
                    dot(da, da).total_cmp(&dot(db, db))
                })?;
            let mut row = vec![0.0f32; n_joints];
            for bi in 0..n_joints {
                let w = src_dense[best_src][bi];
                if w > 0.0 {
                    row[mirror_bone[bi]] += w;
                }
            }
            // Enforce target-side guard.
            for bi in 0..n_joints {
                if (dx > midline_guard && bone_sides[bi] < 0)
                    || (dx < -midline_guard && bone_sides[bi] > 0)
                {
                    row[bi] = 0.0;
                }
            }
            let s: f32 = row.iter().sum();
            if s > 1e-12 {
                for v in &mut row {
                    *v /= s;
                }
            }
            Some((vi, row))
        })
        .collect();

    for (vi, row) in updated {
        dense[vi] = row;
        affected[vi] = true;
    }

    write_back_dense(mesh, &graph, &dense, 4, 1e-4);
    let affected_corners = graph.corner_to_unique.iter().filter(|&&u| affected[u]).count();
    Ok(finish_weights_report(mesh, affected_corners))
}

#[derive(Debug, Clone, Serialize)]
pub struct WeightsTransferReport {
    pub joints: usize,
    pub clips: usize,
    pub target_corners: usize,
    pub mean_surface_distance_mm: f32,
    pub max_surface_distance_mm: f32,
    pub unweighted_corners: usize,
    pub max_weight_sum_error: f32,
}

/// Closest point on triangle `(a, b, c)` to `p`, returning `(dist2, barycentric [u, v, w])`.
fn closest_point_on_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (f32, [f32; 3]) {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        let d = sub(p, a);
        return (dot(d, d), [1.0, 0.0, 0.0]);
    }
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        let d = sub(p, b);
        return (dot(d, d), [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let q = add(a, scale(ab, v));
        let d = sub(p, q);
        return (dot(d, d), [1.0 - v, v, 0.0]);
    }
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        let d = sub(p, c);
        return (dot(d, d), [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let q = add(a, scale(ac, w));
        let d = sub(p, q);
        return (dot(d, d), [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let q = add(b, scale(sub(c, b), w));
        let d = sub(p, q);
        return (dot(d, d), [0.0, 1.0 - w, w]);
    }
    let denom = 1.0 / (va + vb + vc).max(1e-18);
    let v = vb * denom;
    let w = vc * denom;
    let u = 1.0 - v - w;
    let q = add(a, add(scale(ab, v), scale(ac, w)));
    let d = sub(p, q);
    (dot(d, d), [u, v, w])
}

/// Transfer skeleton, animation clips, and surface-interpolated skin weights from `source`
/// (e.g. high-poly near mesh) to `target` (e.g. far LOD or retopologized mesh).
pub fn weights_transfer(
    target: &mut Mesh,
    source: &Mesh,
    smooth_passes: u32,
) -> Result<WeightsTransferReport, Error> {
    let src_skel = source.skeleton.as_ref().ok_or_else(|| {
        rig_err(
            "source mesh has no skeleton to transfer from",
            "pass a rigged GLB to --from SRC.glb",
        )
    })?;
    let n_joints = src_skel.joints.len();
    if n_joints == 0 || source.triangles.is_empty() {
        return Err(rig_err(
            "source mesh has empty skeleton or triangles",
            "supply a valid rigged GLB",
        ));
    }

    // Build a uniform 3D spatial hash grid over source triangles for fast nearest-triangle queries.
    let s_lo = source.bounds[0];
    let s_hi = source.bounds[1];
    let s_span = source.size();
    let max_span = s_span[0].max(s_span[1]).max(s_span[2]).max(1e-4);
    let cell = (max_span / 28.0).max(1e-4);
    let cell_of = |p: Vec3| -> [i32; 3] {
        [
            ((p[0] - s_lo[0]) / cell).floor() as i32,
            ((p[1] - s_lo[1]) / cell).floor() as i32,
            ((p[2] - s_lo[2]) / cell).floor() as i32,
        ]
    };

    let src_pos = |ci: u32| -> Vec3 {
        src_skel
            .rest_places
            .get(ci as usize)
            .copied()
            .unwrap_or_else(|| source.corners[ci as usize].place)
    };

    let mut grid: HashMap<[i32; 3], Vec<usize>> = HashMap::new();
    for (ti, tri) in source.triangles.iter().enumerate() {
        let pts = tri.map(src_pos);
        let lo = [
            pts[0][0].min(pts[1][0]).min(pts[2][0]),
            pts[0][1].min(pts[1][1]).min(pts[2][1]),
            pts[0][2].min(pts[1][2]).min(pts[2][2]),
        ];
        let hi = [
            pts[0][0].max(pts[1][0]).max(pts[2][0]),
            pts[0][1].max(pts[1][1]).max(pts[2][1]),
            pts[0][2].max(pts[1][2]).max(pts[2][2]),
        ];
        let c0 = cell_of(lo);
        let c1 = cell_of(hi);
        for gx in c0[0]..=c1[0] {
            for gy in c0[1]..=c1[1] {
                for gz in c0[2]..=c1[2] {
                    grid.entry([gx, gy, gz]).or_default().push(ti);
                }
            }
        }
    }
    let _ = s_hi;

    let graph = WeldedGraph::build(target);
    let nu = graph.unique_pos.len();

    let transferred: Vec<(Vec<f32>, f32)> = (0..nu)
        .into_par_iter()
        .map(|vi| {
            let p = graph.unique_pos[vi];
            let gc = cell_of(p);
            let mut best_d2 = f32::INFINITY;
            let mut best_ti = 0usize;
            let mut best_bary = [1.0f32, 0.0, 0.0];

            // Expand ring radius in grid until we find candidates and beat the ring lower bound.
            for r in 0..=4i32 {
                let mut hit_any = false;
                for dx in -r..=r {
                    for dy in -r..=r {
                        for dz in -r..=r {
                            if r > 0 && dx.abs() < r && dy.abs() < r && dz.abs() < r {
                                continue;
                            }
                            if let Some(tris) = grid.get(&[gc[0] + dx, gc[1] + dy, gc[2] + dz]) {
                                hit_any = true;
                                for &ti in tris {
                                    let tri = source.triangles[ti];
                                    let (d2, bary) = closest_point_on_tri(
                                        p,
                                        src_pos(tri[0]),
                                        src_pos(tri[1]),
                                        src_pos(tri[2]),
                                    );
                                    if d2 < best_d2 {
                                        best_d2 = d2;
                                        best_ti = ti;
                                        best_bary = bary;
                                    }
                                }
                            }
                        }
                    }
                }
                let ring_lb = ((r as f32) * cell).powi(2);
                if hit_any && best_d2 <= ring_lb {
                    break;
                }
            }

            // Full fallback if vertex was far outside source grid.
            if !best_d2.is_finite() {
                for (ti, tri) in source.triangles.iter().enumerate() {
                    let (d2, bary) =
                        closest_point_on_tri(p, src_pos(tri[0]), src_pos(tri[1]), src_pos(tri[2]));
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_ti = ti;
                        best_bary = bary;
                    }
                }
            }

            let tri = source.triangles[best_ti];
            let mut row = vec![0.0f32; n_joints];
            for corner_k in 0..3 {
                let bw = best_bary[corner_k].max(0.0);
                if bw <= 0.0 {
                    continue;
                }
                let sw = src_skel.weights[tri[corner_k] as usize];
                for s in 0..4 {
                    let w = sw.weights[s];
                    let ji = sw.joints[s] as usize;
                    if w.is_finite() && w > 0.0 && ji < n_joints {
                        row[ji] += w * bw;
                    }
                }
            }
            let sum: f32 = row.iter().sum();
            if sum > 1e-12 {
                for v in &mut row {
                    *v /= sum;
                }
            } else {
                row[0] = 1.0;
            }
            (row, best_d2.sqrt())
        })
        .collect();

    let mut dense: Vec<Vec<f32>> = Vec::with_capacity(nu);
    let mut dist_sum = 0.0f64;
    let mut dist_max = 0.0f32;
    for (row, d) in transferred {
        dense.push(row);
        dist_sum += f64::from(d);
        dist_max = dist_max.max(d);
    }

    if smooth_passes > 0 {
        let segs = build_bone_segments(src_skel, target);
        let sides: Vec<i8> = segs.iter().map(|s| s.side).collect();
        let t_span = target.size();
        let mid_x = 0.5 * (target.bounds[0][0] + target.bounds[1][0]);
        let midline_guard = (t_span[0] * 0.015).max(0.008);
        let left_x_sign = detect_bilateral_left_x_sign(src_skel, target);
        laplacian_smooth_dense(
            &mut dense,
            &graph,
            &sides,
            mid_x,
            midline_guard,
            left_x_sign,
            smooth_passes,
            None,
        );
    }

    let unique_skin: Vec<SkinWeight> = dense
        .iter()
        .map(|row| top_k_normalized(row, 4, 1e-4))
        .collect();
    let weights: Vec<SkinWeight> = graph
        .corner_to_unique
        .iter()
        .map(|&u| unique_skin[u])
        .collect();
    let rest_places: Vec<Vec3> = target.corners.iter().map(|c| c.place).collect();
    let rest_normals: Vec<Vec3> = target.corners.iter().map(|c| c.normal).collect();

    let mut new_skel = src_skel.clone();
    new_skel.rest_places = rest_places;
    new_skel.rest_normals = rest_normals;
    new_skel.weights = weights;
    target.skeleton = Some(new_skel);

    let audit = check_rig(target);
    Ok(WeightsTransferReport {
        joints: n_joints,
        clips: src_skel.clips.len(),
        target_corners: target.corners.len(),
        mean_surface_distance_mm: if nu > 0 {
            (dist_sum / nu as f64) as f32 * 1000.0
        } else {
            0.0
        },
        max_surface_distance_mm: dist_max * 1000.0,
        unweighted_corners: audit.as_ref().map_or(0, |a| a.unweighted_corners),
        max_weight_sum_error: audit.as_ref().map_or(0.0, |a| a.max_weight_sum_error),
    })
}

/// Golden-ratio vibrant bone color palette (returns linear-ish RGB 0..1).
pub(crate) fn bone_palette_color(index: usize) -> [f32; 3] {
    let h = ((index as f32) * 0.61803398875) % 1.0;
    let sector = (h * 6.0).floor() as i32;
    let f = h * 6.0 - sector as f32;
    let p = 0.24f32;
    let q = 0.24 + 0.68 * (1.0 - f);
    let t = 0.24 + 0.68 * f;
    let v = 0.92f32;
    match sector % 6 {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

/// Heatmap color ramp for single-bone weights `w` in `[0, 1]`: dark slate -> blue -> cyan -> yellow -> bright red.
fn heat_color(w: f32) -> [f32; 3] {
    let w = w.clamp(0.0, 1.0);
    if w < 0.01 {
        return [0.22, 0.24, 0.28];
    }
    if w < 0.33 {
        let t = w / 0.33;
        [0.10, 0.28 + 0.55 * t, 0.72 + 0.22 * t]
    } else if w < 0.67 {
        let t = (w - 0.33) / 0.34;
        [0.10 + 0.85 * t, 0.83 + 0.12 * t, 0.94 * (1.0 - t)]
    } else {
        let t = (w - 0.67) / 0.33;
        [0.95, 0.95 * (1.0 - 0.78 * t), 0.08]
    }
}

/// Render a 3-panel weight diagnostic image (Front, Side, 3/4) either by dominant bone zone
/// or as a single-bone heatmap when `focus_bone` is `Some`.
pub fn render_weights_heatmap(
    mesh: &Mesh,
    out_path: &Path,
    focus_bone: Option<&str>,
) -> Result<(), Error> {
    let skel = mesh
        .skeleton
        .as_ref()
        .ok_or_else(|| rig_err("this model has no skeleton", "rig the model first"))?;
    let focus_bi = match focus_bone {
        Some(name) => Some(find_joint(skel, name).ok_or_else(|| {
            rig_err(format!("unknown bone \"{name}\""), "check `rendom model joints show`")
        })?),
        None => None,
    };

    const PANEL: u32 = 480;
    let w = PANEL * 3;
    let h = PANEL;
    let mut canvas = vec![[30u8, 34, 42, 255]; (w * h) as usize];

    let views: [(&str, [Vec3; 3]); 3] = [
        ("FRONT", [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]]),
        ("SIDE", [[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]]),
        (
            "THREE QUARTER",
            [
                [0.70710677, 0.70710677, 0.0],
                [0.1830127, -0.1830127, -0.9659258],
                [0.6830127, -0.6830127, 0.25881904],
            ],
        ),
    ];

    let span = mesh.size().into_iter().fold(0.0f32, f32::max).max(1e-4);
    for (idx, &(label, axes)) in views.iter().enumerate() {
        let view = View {
            axes,
            middle: mesh.middle(),
            step: (1.16 * span) / PANEL as f32,
            size: PANEL,
        };
        let ox = idx as u32 * PANEL;
        render_weight_panel(mesh, skel, view, focus_bi, &mut canvas, w, ox, 0);
        super::bend::overlay_skeleton(skel, mesh, view, &mut canvas, w, h, ox, 0, None);
        let title = match focus_bone {
            Some(b) => format!("{label}  {b}"),
            None => format!("{label} WEIGHT ZONES"),
        };
        super::bend::draw_label(&mut canvas, w, h, ox + 12, 12, &title, [235, 240, 246, 255]);
    }
    save(out_path, &png([w, h], bytemuck::cast_slice(&canvas))?)
}

pub(crate) fn render_weight_panel(
    mesh: &Mesh,
    skel: &Skeleton,
    view: View,
    focus_bi: Option<usize>,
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
        add(scale(cam_dir, 0.65), scale(up_dir, 0.58)),
        scale(right_dir, -0.45),
    ));

    for py in 0..view.size {
        for px in 0..view.size {
            let s = samples[(py * view.size + px) as usize];
            let mut rgba = if s.face == u32::MAX {
                let t = py as f32 / view.size as f32;
                [
                    (32.0 + 10.0 * (1.0 - t)) as u8,
                    (36.0 + 10.0 * (1.0 - t)) as u8,
                    (44.0 + 12.0 * (1.0 - t)) as u8,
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
                let shade = 0.30 + 0.70 * ndl;

                let base = if let Some(bi) = focus_bi {
                    let mut w_interp = 0.0f32;
                    for c_idx in 0..3 {
                        let sw = skel.weights[tri[c_idx] as usize];
                        let mut bw = 0.0f32;
                        for k in 0..4 {
                            if sw.joints[k] as usize == bi {
                                bw += sw.weights[k];
                            }
                        }
                        w_interp += bw * s.bary[c_idx];
                    }
                    heat_color(w_interp)
                } else {
                    // Dominant bone at strongest barycentric corner.
                    let max_c = if s.bary[0] >= s.bary[1] && s.bary[0] >= s.bary[2] {
                        tri[0]
                    } else if s.bary[1] >= s.bary[2] {
                        tri[1]
                    } else {
                        tri[2]
                    };
                    let sw = skel.weights[max_c as usize];
                    let sum: f32 = sw.weights.iter().sum();
                    if sum < 1e-4 || !sum.is_finite() {
                        [1.0, 0.1, 0.85] // bright magenta = unweighted error!
                    } else {
                        let mut best_k = 0;
                        for k in 1..4 {
                            if sw.weights[k] > sw.weights[best_k] {
                                best_k = k;
                            }
                        }
                        bone_palette_color(sw.joints[best_k] as usize)
                    }
                };
                let rgb = base.map(|v| ((v * shade).clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8);
                [rgb[0], rgb[1], rgb[2], 255]
            };
            if px == 0 || py == 0 {
                rgba = [56, 63, 74, 255];
            }
            canvas[((oy + py) * canvas_w + (ox + px)) as usize] = rgba;
        }
    }
    let _ = cross([0.0; 3], [0.0; 3]);
}
