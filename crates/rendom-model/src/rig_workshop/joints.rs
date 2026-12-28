//! Joint inspection and editing: `show`, `move`, `rename` (explicit + canonical/tree-based),
//! `mirror`, and `delete` — all preserving the rest-pose skin without tearing.

use super::templates::RigKind;
use rendom_core::math::{Turn, Vec3};
use rendom_core::{Error, Failure};
use rendom_mesh::retarget::{CANONICAL_CHAINS, matches_canonical_contract};
use rendom_mesh::{BoneMatrix, Mesh, Skeleton, SkinWeight};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet};

pub(crate) type Mat4d = [[f64; 4]; 4];

const ONE_D: Mat4d = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn rig_err(msg: impl Into<String>, next: &str) -> Error {
    Error::new(Failure::Refused, "model.rig", msg, next)
}

pub(crate) fn mul_d(a: &Mat4d, b: &Mat4d) -> Mat4d {
    std::array::from_fn(|col| std::array::from_fn(|row| (0..4).map(|k| a[k][row] * b[col][k]).sum()))
}

pub(crate) fn bone_to_mat4d(b: &BoneMatrix) -> Mat4d {
    [
        [f64::from(b[0][0]), f64::from(b[1][0]), f64::from(b[2][0]), 0.0],
        [f64::from(b[0][1]), f64::from(b[1][1]), f64::from(b[2][1]), 0.0],
        [f64::from(b[0][2]), f64::from(b[1][2]), f64::from(b[2][2]), 0.0],
        [f64::from(b[0][3]), f64::from(b[1][3]), f64::from(b[2][3]), 1.0],
    ]
}

pub(crate) fn mat4d_to_bone(m: &Mat4d) -> BoneMatrix {
    [
        [m[0][0] as f32, m[1][0] as f32, m[2][0] as f32, m[3][0] as f32],
        [m[0][1] as f32, m[1][1] as f32, m[2][1] as f32, m[3][1] as f32],
        [m[0][2] as f32, m[1][2] as f32, m[2][2] as f32, m[3][2] as f32],
    ]
}

fn trs_to_mat4d(t: Vec3, r: Turn, s: Vec3) -> Mat4d {
    let [qx, qy, qz, qw] = r.map(f64::from);
    let len = (qx * qx + qy * qy + qz * qz + qw * qw).sqrt();
    let (x, y, z, w) = if len > 1e-20 {
        (qx / len, qy / len, qz / len, qw / len)
    } else {
        (0.0, 0.0, 0.0, 1.0)
    };
    let (xx, yy, zz) = (x * x, y * y, z * z);
    let (xy, xz, yz) = (x * y, x * z, y * z);
    let (wx, wy, wz) = (w * x, w * y, w * z);
    let [sx, sy, sz] = s.map(f64::from);
    let [tx, ty, tz] = t.map(f64::from);
    [
        [(1.0 - 2.0 * (yy + zz)) * sx, (2.0 * (xy + wz)) * sx, (2.0 * (xz - wy)) * sx, 0.0],
        [(2.0 * (xy - wz)) * sy, (1.0 - 2.0 * (xx + zz)) * sy, (2.0 * (yz + wx)) * sy, 0.0],
        [(2.0 * (xz + wy)) * sz, (2.0 * (yz - wx)) * sz, (1.0 - 2.0 * (xx + yy)) * sz, 0.0],
        [tx, ty, tz, 1.0],
    ]
}

/// Exact inverse of an affine 4x4 matrix (bottom row `[0, 0, 0, 1]`).
pub(crate) fn invert_affine(m: &Mat4d) -> Option<Mat4d> {
    let a00 = m[0][0];
    let a01 = m[1][0];
    let a02 = m[2][0];
    let a10 = m[0][1];
    let a11 = m[1][1];
    let a12 = m[2][1];
    let a20 = m[0][2];
    let a21 = m[1][2];
    let a22 = m[2][2];

    let c00 = a11 * a22 - a12 * a21;
    let c01 = -(a10 * a22 - a12 * a20);
    let c02 = a10 * a21 - a11 * a20;
    let det = a00 * c00 + a01 * c01 + a02 * c02;
    if det.abs() < 1e-18 || !det.is_finite() {
        return None;
    }
    let inv_det = 1.0 / det;
    let r = [
        [
            c00 * inv_det,
            -(a01 * a22 - a02 * a21) * inv_det,
            (a01 * a12 - a02 * a11) * inv_det,
        ],
        [
            c01 * inv_det,
            (a00 * a22 - a02 * a20) * inv_det,
            -(a00 * a12 - a02 * a10) * inv_det,
        ],
        [
            c02 * inv_det,
            -(a00 * a21 - a01 * a20) * inv_det,
            (a00 * a11 - a01 * a10) * inv_det,
        ],
    ];
    let tx = m[3][0];
    let ty = m[3][1];
    let tz = m[3][2];
    let itx = -(r[0][0] * tx + r[0][1] * ty + r[0][2] * tz);
    let ity = -(r[1][0] * tx + r[1][1] * ty + r[1][2] * tz);
    let itz = -(r[2][0] * tx + r[2][1] * ty + r[2][2] * tz);
    Some([
        [r[0][0], r[1][0], r[2][0], 0.0],
        [r[0][1], r[1][1], r[2][1], 0.0],
        [r[0][2], r[1][2], r[2][2], 0.0],
        [itx, ity, itz, 1.0],
    ])
}

fn mat3_to_quat(c0: [f64; 3], c1: [f64; 3], c2: [f64; 3]) -> Turn {
    let m00 = c0[0];
    let m01 = c1[0];
    let m02 = c2[0];
    let m10 = c0[1];
    let m11 = c1[1];
    let m12 = c2[1];
    let m20 = c0[2];
    let m21 = c1[2];
    let m22 = c2[2];
    let trace = m00 + m11 + m22;
    let (x, y, z, w) = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        ((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s)
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
        (0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s)
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
        ((m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s)
    } else {
        let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
        ((m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s)
    };
    let len = (x * x + y * y + z * z + w * w).sqrt();
    if len > 1e-18 {
        [(x / len) as f32, (y / len) as f32, (z / len) as f32, (w / len) as f32]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

fn decompose_trs(m: &Mat4d) -> (Vec3, Turn, Vec3) {
    let t = [m[3][0] as f32, m[3][1] as f32, m[3][2] as f32];
    let c0 = [m[0][0], m[0][1], m[0][2]];
    let c1 = [m[1][0], m[1][1], m[1][2]];
    let c2 = [m[2][0], m[2][1], m[2][2]];
    let sx = (c0[0] * c0[0] + c0[1] * c0[1] + c0[2] * c0[2]).sqrt();
    let sy = (c1[0] * c1[0] + c1[1] * c1[1] + c1[2] * c1[2]).sqrt();
    let mut sz = (c2[0] * c2[0] + c2[1] * c2[1] + c2[2] * c2[2]).sqrt();
    let cross01 = [
        c0[1] * c1[2] - c0[2] * c1[1],
        c0[2] * c1[0] - c0[0] * c1[2],
        c0[0] * c1[1] - c0[1] * c1[0],
    ];
    let det = cross01[0] * c2[0] + cross01[1] * c2[1] + cross01[2] * c2[2];
    if det < 0.0 {
        sz = -sz;
    }
    let rx = if sx > 1e-12 { [c0[0] / sx, c0[1] / sx, c0[2] / sx] } else { [1.0, 0.0, 0.0] };
    let ry = if sy > 1e-12 { [c1[0] / sy, c1[1] / sy, c1[2] / sy] } else { [0.0, 1.0, 0.0] };
    let rz = if sz.abs() > 1e-12 { [c2[0] / sz, c2[1] / sz, c2[2] / sz] } else { [0.0, 0.0, 1.0] };
    let q = mat3_to_quat(rx, ry, rz);
    (t, q, [sx as f32, sy as f32, sz as f32])
}

/// Evaluate rest-pose world matrices (`Mat4d`) for every node in `skel.nodes`.
pub(crate) fn rest_world_matrices(skel: &Skeleton) -> Vec<Mat4d> {
    let mut worlds = vec![ONE_D; skel.nodes.len()];
    for (i, node) in skel.nodes.iter().enumerate() {
        let local = match node.matrix {
            Some(m) => m.map(|col| col.map(f64::from)),
            None => trs_to_mat4d(node.translation, node.rotation, node.scale),
        };
        worlds[i] = match node.parent {
            Some(p) => mul_d(&worlds[p as usize], &local),
            None => local,
        };
    }
    worlds
}

/// Determine explicit bone side (`+1` Left, `-1` Right, `0` Center) from name only.
pub(crate) fn explicit_bone_side(name: &str) -> i8 {
    let low = name.to_ascii_lowercase();
    if low.ends_with("_l")
        || low.ends_with(".l")
        || low.ends_with("-l")
        || low.contains("left")
        || low.starts_with("l_")
        || low.contains("_l_")
    {
        return 1;
    }
    if low.ends_with("_r")
        || low.ends_with(".r")
        || low.ends_with("-r")
        || low.contains("right")
        || low.starts_with("r_")
        || low.contains("_r_")
    {
        return -1;
    }
    0
}

/// Detect whether a skeleton is bilaterally symmetric across X and which X sign corresponds to
/// anatomical Left (`+1.0` when Left is `+X` / front `-Y`; `-1.0` when Left is `-X` / front `+Y`;
/// `0.0` when the rig is non-bilateral, such as a single hand!).
pub(crate) fn detect_bilateral_left_x_sign(skel: &Skeleton, mesh: &Mesh) -> f32 {
    let worlds = rest_world_matrices(skel);
    let mid_x = 0.5 * (mesh.bounds[0][0] + mesh.bounds[1][0]);
    let mut left_sum = 0.0f32;
    let mut left_cnt = 0usize;
    let mut right_sum = 0.0f32;
    let mut right_cnt = 0usize;

    for j in &skel.joints {
        let s = explicit_bone_side(&j.name);
        let x = worlds[j.node as usize][3][0] as f32 - mid_x;
        if s > 0 {
            left_sum += x;
            left_cnt += 1;
        } else if s < 0 {
            right_sum += x;
            right_cnt += 1;
        }
    }
    if left_cnt > 0 && right_cnt > 0 {
        let diff = (left_sum / left_cnt as f32) - (right_sum / right_cnt as f32);
        return if diff >= 0.0 { 1.0 } else { -1.0 };
    }
    // Single-side or hand rig without paired L/R names: check if it's a hand!
    if infer_rig_kind(skel, mesh) == RigKind::Hand {
        return 0.0;
    }
    // Check if nameless skeleton has roughly mirrored X joint pairs -> bilateral with default +1.0.
    let mut pos_x = 0usize;
    let mut neg_x = 0usize;
    let thresh = (mesh.size()[0] * 0.06).max(0.015);
    for j in &skel.joints {
        let x = worlds[j.node as usize][3][0] as f32 - mid_x;
        if x > thresh {
            pos_x += 1;
        } else if x < -thresh {
            neg_x += 1;
        }
    }
    if pos_x >= 2 && neg_x >= 2 {
        1.0
    } else {
        0.0
    }
}

/// True for named midline/trunk bones that always belong to the center (`side == 0`) even on
/// asymmetric poses where an outstretched arm or flaring coat shifts the mesh bounding box.
pub(crate) fn is_centerline_bone_name(name: &str) -> bool {
    if explicit_bone_side(name) != 0 {
        return false;
    }
    let low = name.to_ascii_lowercase();
    low == "root"
        || low == "armature"
        || low.contains("pelvis")
        || low == "hips"
        || low.ends_with(":hips")
        || low.contains("spine")
        || low.contains("chest")
        || low.contains("waist")
        || low.contains("torso")
        || low.contains("neck")
        || low.contains("head")
        || low.contains("jaw")
        || low.contains("chin")
        || low.contains("tail")
        || low.contains("beak")
}

/// Anatomical X midline of `skel`: median midpoint of bilateral L/R joint pairs (thighs, shins,
/// feet, shoulders, clavicles), falling back to trunk centerline X or mesh bounding-box center.
/// Immune to both asymmetric posed arms AND contrapposto hip shifts!
pub(crate) fn skeleton_midline_x(skel: &Skeleton, mesh: &Mesh) -> f32 {
    let worlds = rest_world_matrices(skel);
    let mut pair_mids: Vec<f32> = Vec::new();
    for (i, j) in skel.joints.iter().enumerate() {
        if explicit_bone_side(&j.name) != 1 {
            continue;
        }
        // Prefer structural limb/girdle pairs (avoid far-flung hands/fingers that may be posed asymmetrically).
        let low = j.name.to_ascii_lowercase();
        let structural = low.contains("thigh")
            || low.contains("hip")
            || low.contains("shin")
            || low.contains("knee")
            || low.contains("leg")
            || low.contains("foot")
            || low.contains("ankle")
            || low.contains("paw")
            || low.contains("clavicle")
            || low.contains("upper_arm")
            || low.contains("upperarm")
            || low.contains("shoulder")
            || low.ends_with("arm");
        if !structural {
            continue;
        }
        if let Some(opp_name) = opposite_side_name(&j.name, true)
            && let Some(oi) = find_joint(skel, &opp_name)
        {
            let lx = worlds[j.node as usize][3][0] as f32;
            let rx = worlds[skel.joints[oi].node as usize][3][0] as f32;
            pair_mids.push(0.5 * (lx + rx));
        }
        let _ = i;
    }
    if !pair_mids.is_empty() {
        pair_mids.sort_unstable_by(f32::total_cmp);
        return pair_mids[pair_mids.len() / 2];
    }
    let mut trunk_xs: Vec<f32> = Vec::new();
    for j in &skel.joints {
        let low = j.name.to_ascii_lowercase();
        if explicit_bone_side(&j.name) == 0
            && (low.contains("pelvis")
                || low == "hips"
                || low.ends_with(":hips")
                || low.contains("spine")
                || low.contains("chest")
                || low.contains("torso")
                || low.contains("neck"))
        {
            trunk_xs.push(worlds[j.node as usize][3][0] as f32);
        }
    }
    if !trunk_xs.is_empty() {
        trunk_xs.sort_unstable_by(f32::total_cmp);
        return trunk_xs[trunk_xs.len() / 2];
    }
    0.5 * (mesh.bounds[0][0] + mesh.bounds[1][0])
}

/// Determine bone side (`+1` Left, `-1` Right, `0` Center) from name first, then X offset
/// oriented by `left_x_sign` (`0.0` disables spatial side classification for asymmetric rigs like a hand).
pub(crate) fn bone_side_from_name_and_x(name: &str, x_from_mid: f32, span_x: f32) -> i8 {
    let explicit = explicit_bone_side(name);
    if explicit != 0 {
        return explicit;
    }
    if is_centerline_bone_name(name) {
        return 0;
    }
    let thresh = (span_x * 0.04).max(0.012);
    if x_from_mid > thresh {
        1
    } else if x_from_mid < -thresh {
        -1
    } else {
        0
    }
}

pub(crate) fn bone_side_oriented(name: &str, x_from_mid: f32, span_x: f32, left_x_sign: f32) -> i8 {
    if left_x_sign == 0.0 {
        return 0;
    }
    let explicit = explicit_bone_side(name);
    if explicit != 0 {
        return explicit;
    }
    if is_centerline_bone_name(name) {
        return 0;
    }
    let thresh = (span_x * 0.04).max(0.012);
    let sx = x_from_mid * left_x_sign;
    if sx > thresh {
        1
    } else if sx < -thresh {
        -1
    } else {
        0
    }
}

/// Returns `true` if a bone name looks like an auto-generated nameless identifier (`bone_0`, `joint_3`, etc.).
pub(crate) fn is_nameless_bone(name: &str) -> bool {
    let low = name.trim().to_ascii_lowercase();
    if low.is_empty() {
        return true;
    }
    for prefix in ["bone_", "bone", "joint_", "joint", "j_", "jnt_", "unnamed_", "node_"] {
        if let Some(rest) = low.strip_prefix(prefix)
            && !rest.is_empty()
            && rest.chars().all(|c| c.is_ascii_digit() || c == '_')
        {
            return true;
        }
    }
    false
}

/// Find joint index by exact match (or case-insensitive fallback).
pub(crate) fn find_joint(skel: &Skeleton, name: &str) -> Option<usize> {
    skel.joints
        .iter()
        .position(|j| j.name == name)
        .or_else(|| skel.joints.iter().position(|j| j.name.eq_ignore_ascii_case(name)))
}

#[derive(Debug, Clone, Serialize)]
pub struct JointInfo {
    pub index: usize,
    pub name: String,
    pub parent: Option<String>,
    pub at_m: Vec3,
    pub length_m: f32,
    pub side: String,
    pub outside_body: bool,
    pub owned_corners: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct JointsShowReport {
    pub joints: usize,
    pub clips: Vec<String>,
    pub outside_body_count: usize,
    pub nameless_count: usize,
    pub canonical_human: bool,
    pub retarget_chains_matched: Vec<String>,
    pub list: Vec<JointInfo>,
}

/// Inspect a rigged GLB's skeleton hierarchy, positions, bbox containment, and retarget readiness.
pub fn joints_show(mesh: &Mesh) -> Result<JointsShowReport, Error> {
    let skel = mesh.skeleton.as_ref().ok_or_else(|| {
        rig_err(
            "this model has no skeleton",
            "rig it first with `rendom model rig IN.glb --as human|quadruped|bird --out OUT.glb`",
        )
    })?;
    let worlds = rest_world_matrices(skel);
    let m_lo = mesh.bounds[0];
    let m_hi = mesh.bounds[1];
    let span = mesh.size();
    let mid_x = 0.5 * (m_lo[0] + m_hi[0]);
    let pad = [
        (span[0] * 0.05).max(0.01),
        (span[1] * 0.05).max(0.01),
        (span[2] * 0.05).max(0.01),
    ];

    let mut owned = vec![0usize; skel.joints.len()];
    for sw in &skel.weights {
        let mut best_k = 0;
        let mut best_w = 0.0f32;
        for k in 0..4 {
            if sw.weights[k] > best_w {
                best_w = sw.weights[k];
                best_k = k;
            }
        }
        if best_w > 1e-4 {
            let ji = sw.joints[best_k] as usize;
            if ji < owned.len() {
                owned[ji] += 1;
            }
        }
    }

    let mut node_to_joint: HashMap<u32, usize> = HashMap::new();
    for (ji, j) in skel.joints.iter().enumerate() {
        node_to_joint.insert(j.node, ji);
    }

    let mut list = Vec::with_capacity(skel.joints.len());
    let mut outside_body_count = 0usize;
    let mut nameless_count = 0usize;

    for (ji, j) in skel.joints.iter().enumerate() {
        let ni = j.node as usize;
        let w = &worlds[ni];
        let at_m = [w[3][0] as f32, w[3][1] as f32, w[3][2] as f32];
        let parent_name = skel.nodes[ni].parent.map(|p| skel.nodes[p as usize].name.clone());
        let length_m = skel.nodes[ni].parent.map_or(0.0, |p| {
            let pw = &worlds[p as usize];
            let dx = w[3][0] - pw[3][0];
            let dy = w[3][1] - pw[3][1];
            let dz = w[3][2] - pw[3][2];
            (dx * dx + dy * dy + dz * dz).sqrt() as f32
        });
        let outside = (0..3).any(|k| at_m[k] < m_lo[k] - pad[k] || at_m[k] > m_hi[k] + pad[k]);
        if outside {
            outside_body_count += 1;
        }
        if is_nameless_bone(&j.name) {
            nameless_count += 1;
        }
        let side = match bone_side_from_name_and_x(&j.name, at_m[0] - mid_x, span[0]) {
            1 => "L",
            -1 => "R",
            _ => "C",
        }
        .to_owned();
        list.push(JointInfo {
            index: ji,
            name: j.name.clone(),
            parent: parent_name,
            at_m,
            length_m,
            side,
            outside_body: outside,
            owned_corners: owned[ji],
        });
    }

    let retarget_chains_matched = matched_retarget_chains(skel);
    Ok(JointsShowReport {
        joints: skel.joints.len(),
        clips: skel.clips.iter().map(|c| c.name.clone()).collect(),
        outside_body_count,
        nameless_count,
        canonical_human: matches_canonical_contract(skel),
        retarget_chains_matched,
        list,
    })
}

pub(crate) fn matched_retarget_chains(skel: &Skeleton) -> Vec<String> {
    let names: HashSet<String> = skel
        .joints
        .iter()
        .map(|j| j.name.to_ascii_lowercase())
        .chain(skel.nodes.iter().map(|n| n.name.to_ascii_lowercase()))
        .collect();
    let mut matched = Vec::new();
    for &(chain_name, bones) in CANONICAL_CHAINS {
        let hits = bones
            .iter()
            .filter(|b| names.contains(&b.to_ascii_lowercase()))
            .count();
        if hits == bones.len() || (bones.len() >= 3 && hits + 1 >= bones.len()) {
            matched.push(chain_name.to_owned());
        }
    }
    matched
}

#[derive(Debug, Clone, Serialize)]
pub struct JointMoveReport {
    pub joint: String,
    pub old_at_m: Vec3,
    pub new_at_m: Vec3,
    pub max_rest_tear_mm: f32,
    pub reskinned: bool,
}

/// Move a joint to an absolute world position (`at`) or by a world delta (`by`) while preserving
/// the exact rest-pose skin (`W_after * IBM_new == W_old * IBM_old`, so zero rest-pose tearing!).
pub fn joints_move(
    mesh: &mut Mesh,
    name: &str,
    at: Option<Vec3>,
    by: Option<Vec3>,
    reskin: bool,
) -> Result<JointMoveReport, Error> {
    let skel = mesh.skeleton.as_ref().ok_or_else(|| {
        rig_err("this model has no skeleton", "rig the model first")
    })?;
    let ji = find_joint(skel, name).ok_or_else(|| {
        let names: Vec<_> = skel.joints.iter().take(12).map(|j| j.name.as_str()).collect();
        rig_err(
            format!("unknown joint \"{name}\""),
            &format!("inspect joints with `rendom model joints show`; e.g. {}", names.join(", ")),
        )
    })?;

    // Measure rest skin BEFORE move so we can report actual rest-pose tear in mm.
    let before_skin = skel.skin(&skel.rest_bones());

    let old_worlds = rest_world_matrices(skel);
    let ni = skel.joints[ji].node as usize;
    let old_at_m = [
        old_worlds[ni][3][0] as f32,
        old_worlds[ni][3][1] as f32,
        old_worlds[ni][3][2] as f32,
    ];
    let new_at_m = match (at, by) {
        (Some(p), None) => p,
        (None, Some(d)) => [old_at_m[0] + d[0], old_at_m[1] + d[1], old_at_m[2] + d[2]],
        _ => return Err(rig_err("give either --at X,Y,Z or --by DX,DY,DZ", "choose one")),
    };

    // Snapshot old skinning offsets `W_old[j] * IBM_old[j]` for every joint (usually identity).
    let old_skin_offsets: Vec<Mat4d> = skel
        .joints
        .iter()
        .map(|j| mul_d(&old_worlds[j.node as usize], &bone_to_mat4d(&j.inverse_bind)))
        .collect();

    let mut new_skel = skel.clone();
    // Build desired new world matrix for node `ni` (keep orientation/scale, set translation to `new_at_m`).
    let mut w_new_ni = old_worlds[ni];
    w_new_ni[3][0] = f64::from(new_at_m[0]);
    w_new_ni[3][1] = f64::from(new_at_m[1]);
    w_new_ni[3][2] = f64::from(new_at_m[2]);

    // Update node `ni`'s local TRS so `W_parent * local_new = W_new[ni]`.
    let local_new_ni = match new_skel.nodes[ni].parent {
        Some(p) => {
            let inv_p = invert_affine(&old_worlds[p as usize]).ok_or_else(|| {
                rig_err("singular parent transform", "check skeleton scale values")
            })?;
            mul_d(&inv_p, &w_new_ni)
        }
        None => w_new_ni,
    };
    let (t, r, s) = decompose_trs(&local_new_ni);
    new_skel.nodes[ni].translation = t;
    new_skel.nodes[ni].rotation = r;
    new_skel.nodes[ni].scale = s;
    new_skel.nodes[ni].matrix = None;

    // Update EVERY direct child of `ni` so its world matrix remains IDENTICAL (`W_new[ni] * local_child = W_old[child]`).
    let inv_w_new_ni = invert_affine(&w_new_ni)
        .ok_or_else(|| rig_err("singular joint transform", "check joint scale values"))?;
    for ci in 0..new_skel.nodes.len() {
        if new_skel.nodes[ci].parent == Some(ni as u32) {
            let local_c = mul_d(&inv_w_new_ni, &old_worlds[ci]);
            let (ct, cr, cs) = decompose_trs(&local_c);
            new_skel.nodes[ci].translation = ct;
            new_skel.nodes[ci].rotation = cr;
            new_skel.nodes[ci].scale = cs;
            new_skel.nodes[ci].matrix = None;
        }
    }

    // Recompute exact new world matrices & update every joint's `inverse_bind` so `W_after * IBM_new == old_skin_offset`.
    let after_worlds = rest_world_matrices(&new_skel);
    for (k, j) in new_skel.joints.iter_mut().enumerate() {
        if let Some(inv_w) = invert_affine(&after_worlds[j.node as usize]) {
            let ibm = mul_d(&inv_w, &old_skin_offsets[k]);
            j.inverse_bind = mat4d_to_bone(&ibm);
        }
    }

    // Measure rest-pose tear after update.
    let after_skin = new_skel.skin(&new_skel.rest_bones());
    let mut max_tear_m = 0.0f32;
    for (a, b) in before_skin.places.iter().zip(&after_skin.places) {
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        let dz = a[2] - b[2];
        max_tear_m = max_tear_m.max((dx * dx + dy * dy + dz * dz).sqrt());
    }

    let joint_name = new_skel.joints[ji].name.clone();
    mesh.skeleton = Some(new_skel);
    if reskin {
        let skel_copy = mesh.skeleton.clone().unwrap();
        super::bind::bind_skeleton_geodesic(mesh, &skel_copy, 8);
    }

    Ok(JointMoveReport {
        joint: joint_name,
        old_at_m,
        new_at_m,
        max_rest_tear_mm: max_tear_m * 1000.0,
        reskinned: reskin,
    })
}

#[derive(Debug, Clone, Serialize)]
pub struct JointRenameReport {
    pub renamed: usize,
    pub pairs: Vec<[String; 2]>,
    pub detected_kind: Option<String>,
    pub canonical_human: bool,
    pub retarget_chains_matched: Vec<String>,
}

/// Rename joints either by explicit `--map OLD=NEW` pairs or automatically via `--canonical`
/// (handles Mixamo, Blender, body.json, AND nameless `bone_*` chains from tree topology + 3D placement).
pub fn joints_rename(
    mesh: &mut Mesh,
    explicit_map: &[(String, String)],
    canonical: bool,
    kind_hint: Option<RigKind>,
) -> Result<JointRenameReport, Error> {
    let skel = mesh.skeleton.as_ref().ok_or_else(|| {
        rig_err("this model has no skeleton", "rig the model first")
    })?;
    let mut new_skel = skel.clone();
    let mut pairs: Vec<[String; 2]> = Vec::new();
    let mut detected_kind = kind_hint;

    if canonical {
        let kind = kind_hint.unwrap_or_else(|| infer_rig_kind(&new_skel, mesh));
        detected_kind = Some(kind);
        let nameless_count = new_skel
            .joints
            .iter()
            .filter(|j| is_nameless_bone(&j.name))
            .count();
        let mapping = if nameless_count * 2 >= new_skel.joints.len().max(1) {
            canonical_map_from_tree(&new_skel, mesh, kind)
        } else {
            canonical_map_from_names(&new_skel, mesh, kind)
        };
        apply_joint_renames(&mut new_skel, &mapping, &mut pairs);
    }

    if !explicit_map.is_empty() {
        let mut idx_map = BTreeMap::new();
        for (old, new_name) in explicit_map {
            let ji = find_joint(&new_skel, old).ok_or_else(|| {
                rig_err(
                    format!("unknown joint \"{old}\""),
                    "list joints with `rendom model joints show IN.glb`",
                )
            })?;
            idx_map.insert(ji, new_name.clone());
        }
        apply_joint_renames(&mut new_skel, &idx_map, &mut pairs);
    }

    let retarget_chains_matched = matched_retarget_chains(&new_skel);
    let canonical_human = matches_canonical_contract(&new_skel);
    mesh.skeleton = Some(new_skel);

    Ok(JointRenameReport {
        renamed: pairs.len(),
        pairs,
        detected_kind: detected_kind.map(|k| k.as_str().to_owned()),
        canonical_human,
        retarget_chains_matched,
    })
}

fn apply_joint_renames(
    skel: &mut Skeleton,
    mapping: &BTreeMap<usize, String>,
    pairs: &mut Vec<[String; 2]>,
) {
    // Ensure uniqueness across all final names by suffixing only if a real collision occurs.
    let mut used: HashSet<String> = HashSet::new();
    for (ji, j) in skel.joints.iter().enumerate() {
        if !mapping.contains_key(&ji) {
            used.insert(j.name.clone());
        }
    }
    for (&ji, wanted) in mapping {
        let old = skel.joints[ji].name.clone();
        if old == *wanted {
            used.insert(old);
            continue;
        }
        let mut final_name = wanted.clone();
        if !used.insert(final_name.clone()) {
            let mut k = 2;
            while !used.insert(format!("{wanted}_{k}")) {
                k += 1;
            }
            final_name = format!("{wanted}_{k}");
        }
        let ni = skel.joints[ji].node as usize;
        skel.joints[ji].name = final_name.clone();
        skel.nodes[ni].name = final_name.clone();
        pairs.push([old, final_name]);
    }
}

/// Infer archetype (`Human`, `Quadruped`, `Bird`, `Hand`) from bounding proportions & bone tree.
pub(crate) fn infer_rig_kind(skel: &Skeleton, mesh: &Mesh) -> RigKind {
    // Quick name-based hint first.
    let all_names: String = skel
        .joints
        .iter()
        .map(|j| j.name.to_ascii_lowercase())
        .collect::<Vec<_>>()
        .join(" ");
    if all_names.contains("paw_") || all_names.contains("hock") || all_names.contains("muzzle") {
        return RigKind::Quadruped;
    }
    if all_names.contains("wing_") || all_names.contains("beak") {
        return RigKind::Bird;
    }
    if all_names.contains("palm") && !all_names.contains("pelvis") && !all_names.contains("hips") {
        return RigKind::Hand;
    }
    if all_names.contains("mixamorig") || all_names.contains("clavicle") || all_names.contains("upleg") {
        return RigKind::Human;
    }

    let s = mesh.size();
    // Flat elongated hand without legs
    if s[2] < s[1] * 0.45 && s[0] < s[1] * 1.1 && skel.joints.len() <= 24 {
        return RigKind::Hand;
    }
    // Tall upright biped vs horizontal quadruped
    if s[2] > s[1] * 1.25 {
        RigKind::Human
    } else {
        RigKind::Quadruped
    }
}

/// Map named foreign skeletons (Mixamo, Blender, human.body.json, etc.) onto canonical names.
fn canonical_map_from_names(
    skel: &Skeleton,
    mesh: &Mesh,
    kind: RigKind,
) -> BTreeMap<usize, String> {
    let mut map = BTreeMap::new();
    let worlds = rest_world_matrices(skel);
    let mid_x = 0.5 * (mesh.bounds[0][0] + mesh.bounds[1][0]);
    let span_x = mesh.size()[0];

    // Collect spine chain joints to name lower/mid/chest cleanly.
    let mut spine_joints: Vec<(usize, f32)> = Vec::new();

    for (ji, j) in skel.joints.iter().enumerate() {
        let stripped = strip_rig_prefix(&j.name);
        let low = stripped.to_ascii_lowercase();
        let x = worlds[j.node as usize][3][0] as f32;
        let z = worlds[j.node as usize][3][2] as f32;
        let side = bone_side_from_name_and_x(&j.name, x - mid_x, span_x);
        let suf = match side {
            1 => "_L",
            -1 => "_R",
            _ => "",
        };

        if kind == RigKind::Human {
            // Strip side words to normalize body part.
            let core = strip_side_tokens(&low);
            let mapped = match core.as_str() {
                "root" | "armature" | "master" => Some("root".to_owned()),
                "hips" | "pelvis" | "cog" => Some("pelvis".to_owned()),
                "spine" | "spine0" | "spine1" | "spine2" | "spinemid" | "chest" | "upperchest" => {
                    spine_joints.push((ji, z));
                    None
                }
                "neck" | "neckbase" | "neck1" => Some("neck".to_owned()),
                "head" | "headtop" | "skull" => {
                    if low.contains("top") || low.contains("end") {
                        Some("head_end".to_owned())
                    } else {
                        Some("head".to_owned())
                    }
                }
                "shoulder" | "clavicle" | "collar" if side != 0 => {
                    // Distinguish Mixamo `LeftShoulder` (clavicle, child is `LeftArm`) from body.json `shoulder_L` (upper_arm, child is `elbow_L`)!
                    let has_arm_child = skel.joints.iter().any(|c| {
                        skel.nodes[c.node as usize].parent == Some(j.node)
                            && strip_side_tokens(&strip_rig_prefix(&c.name).to_ascii_lowercase())
                                == "arm"
                    });
                    if has_arm_child || core == "clavicle" || core == "collar" {
                        Some(format!("clavicle{suf}"))
                    } else {
                        Some(format!("upper_arm{suf}"))
                    }
                }
                "arm" | "upperarm" | "uarm" | "uparm" if side != 0 => {
                    Some(format!("upper_arm{suf}"))
                }
                "forearm" | "lowerarm" | "elbow" | "loarm" if side != 0 => {
                    Some(format!("forearm{suf}"))
                }
                "hand" | "wrist" if side != 0 => {
                    // If a skeleton has both `wrist_L` and `hand_L`, map `wrist_L` -> `hand_L` and `hand_L` -> `hand_tip_L`,
                    // otherwise map `hand` -> `hand_L`.
                    let has_wrist_parent = skel.nodes[j.node as usize].parent.is_some_and(|p| {
                        skel.nodes[p as usize].name.to_ascii_lowercase().contains("wrist")
                    });
                    if has_wrist_parent {
                        Some(format!("hand_tip{suf}"))
                    } else {
                        Some(format!("hand{suf}"))
                    }
                }
                "upleg" | "thigh" | "upperleg" | "hip" if side != 0 => Some(format!("thigh{suf}")),
                "leg" | "shin" | "calf" | "lowerleg" | "knee" if side != 0 => {
                    Some(format!("shin{suf}"))
                }
                "foot" | "ankle" if side != 0 => {
                    let has_ankle_parent = skel.nodes[j.node as usize].parent.is_some_and(|p| {
                        skel.nodes[p as usize].name.to_ascii_lowercase().contains("ankle")
                    });
                    if has_ankle_parent {
                        Some(format!("toe{suf}"))
                    } else {
                        Some(format!("foot{suf}"))
                    }
                }
                "toebase" | "toe" | "toes" if side != 0 => Some(format!("toe{suf}")),
                _ => map_finger_name(&core, suf),
            };
            if let Some(m) = mapped {
                map.insert(ji, m);
            }
        } else if kind == RigKind::Quadruped {
            // Preserve valid quadruped names; normalize common aliases (e.g. `hips` -> `pelvis`).
            let core = strip_side_tokens(&low);
            let mapped = match core.as_str() {
                "hips" | "pelvis" => Some("pelvis".to_owned()),
                "spine" | "spinemid" => Some("spine_mid".to_owned()),
                "chest" | "spine2" => Some("chest".to_owned()),
                "neck" => Some("neck_base".to_owned()),
                "head" => Some("head".to_owned()),
                _ => None,
            };
            if let Some(m) = mapped {
                map.insert(ji, m);
            }
        }
    }

    // Assign human spine chain bottom-to-top so `spine_mid` and `chest` are always present.
    if !spine_joints.is_empty() {
        spine_joints.sort_by(|a, b| a.1.total_cmp(&b.1));
        match spine_joints.len() {
            1 => {
                map.insert(spine_joints[0].0, "chest".into());
            }
            2 => {
                map.insert(spine_joints[0].0, "spine_mid".into());
                map.insert(spine_joints[1].0, "chest".into());
            }
            n => {
                // Highest is `chest`, second highest is `spine_mid`, earlier ones are `spine_lower`..
                map.insert(spine_joints[n - 1].0, "chest".into());
                map.insert(spine_joints[n - 2].0, "spine_mid".into());
                for (k, &(ji, _)) in spine_joints[..n - 2].iter().enumerate() {
                    let label = if k == 0 {
                        "spine_lower".into()
                    } else {
                        format!("spine_lower_{}", k + 1)
                    };
                    map.insert(ji, label);
                }
            }
        }
    }

    map
}

fn strip_rig_prefix(raw: &str) -> &str {
    let s = raw.trim();
    for prefix in [
        "mixamorig:",
        "mixamorig_",
        "mixamorig1:",
        "mixamorig2:",
        "bip01_",
        "bip001_",
        "cc_base_",
        "def-",
        "def_",
        "jnt_",
        "bn_",
    ] {
        if s.len() > prefix.len() && s[..prefix.len()].eq_ignore_ascii_case(prefix) {
            return &s[prefix.len()..];
        }
    }
    s
}

fn strip_side_tokens(low: &str) -> String {
    let mut s = low.to_owned();
    for tok in ["left", "right"] {
        s = s.replace(tok, "");
    }
    for suf in ["_l", "_r", ".l", ".r", "-l", "-r"] {
        if let Some(t) = s.strip_suffix(suf) {
            s = t.to_owned();
        }
    }
    for pre in ["l_", "r_"] {
        if let Some(t) = s.strip_prefix(pre) {
            s = t.to_owned();
        }
    }
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect()
}

fn map_finger_name(core: &str, suf: &str) -> Option<String> {
    if suf.is_empty() {
        return None;
    }
    let s = core.strip_prefix("hand").unwrap_or(core);
    let s = s.strip_prefix("finger").unwrap_or(s);
    for finger in ["thumb", "index", "middle", "ring", "pinky"] {
        if let Some(rest) = s.strip_prefix(finger) {
            let num: usize = rest
                .chars()
                .filter(|c| c.is_ascii_digit())
                .collect::<String>()
                .parse()
                .unwrap_or(1);
            if (1..=4).contains(&num) {
                return Some(format!("{finger}_{num:02}{suf}"));
            }
        }
    }
    None
}

/// Name a nameless skeleton (`bone_0..N` from UniRig or external tools) purely from its tree
/// topology and 3D world positions!
fn canonical_map_from_tree(
    skel: &Skeleton,
    mesh: &Mesh,
    kind: RigKind,
) -> BTreeMap<usize, String> {
    let mut map = BTreeMap::new();
    let n = skel.joints.len();
    if n == 0 {
        return map;
    }
    let worlds = rest_world_matrices(skel);
    let jpos: Vec<Vec3> = skel
        .joints
        .iter()
        .map(|j| {
            let w = &worlds[j.node as usize];
            [w[3][0] as f32, w[3][1] as f32, w[3][2] as f32]
        })
        .collect();

    let mut node_to_joint: HashMap<u32, usize> = HashMap::new();
    for (ji, j) in skel.joints.iter().enumerate() {
        node_to_joint.insert(j.node, ji);
    }
    let mut parent_j: Vec<Option<usize>> = vec![None; n];
    let mut children_j: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (ji, j) in skel.joints.iter().enumerate() {
        let mut p = skel.nodes[j.node as usize].parent;
        while let Some(pn) = p {
            if let Some(&pji) = node_to_joint.get(&pn) {
                parent_j[ji] = Some(pji);
                children_j[pji].push(ji);
                break;
            }
            p = skel.nodes[pn as usize].parent;
        }
    }

    let root = (0..n).find(|&i| parent_j[i].is_none()).unwrap_or(0);
    let mid_x = 0.5 * (mesh.bounds[0][0] + mesh.bounds[1][0]);
    let min_z = mesh.bounds[0][2];
    let max_z = mesh.bounds[1][2];
    let span_z = (max_z - min_z).max(1e-4);

    // Helper: collect all descendants of `start` (inclusive) in BFS order.
    let descendants = |start: usize| -> Vec<usize> {
        let mut out = vec![start];
        let mut head = 0;
        while head < out.len() {
            let cur = out[head];
            head += 1;
            for &ch in &children_j[cur] {
                out.push(ch);
            }
        }
        out
    };

    // Helper: longest single path descending from `start`.
    fn longest_path(start: usize, children_j: &[Vec<usize>]) -> Vec<usize> {
        if children_j[start].is_empty() {
            return vec![start];
        }
        let mut best: Vec<usize> = Vec::new();
        for &ch in &children_j[start] {
            let p = longest_path(ch, children_j);
            if p.len() > best.len() {
                best = p;
            }
        }
        let mut res = vec![start];
        res.extend(best);
        res
    }

    match kind {
        RigKind::Human => {
            map.insert(root, "pelvis".into());
            // Classify branches out of pelvis (or spine).
            // Legs descend toward min_z; spine ascends toward max_z.
            let mut spine_nodes = vec![root];
            let mut cur = root;
            let mut leg_roots = Vec::new();
            let mut arm_roots = Vec::new();
            let mut head_root: Option<usize> = None;

            // Walk upward along the center/ascending spine.
            loop {
                let kids = &children_j[cur];
                if kids.is_empty() {
                    break;
                }
                let mut next_spine: Option<usize> = None;
                for &ch in kids {
                    let desc = descendants(ch);
                    let avg_x: f32 =
                        desc.iter().map(|&i| jpos[i][0] - mid_x).sum::<f32>() / desc.len() as f32;
                    let min_child_z = desc
                        .iter()
                        .map(|&i| jpos[i][2])
                        .fold(f32::INFINITY, f32::min);
                    let max_child_z = desc
                        .iter()
                        .map(|&i| jpos[i][2])
                        .fold(f32::NEG_INFINITY, f32::max);
                    let goes_down = min_child_z < min_z + span_z * 0.25 && cur == root;
                    let is_lateral = avg_x.abs() > mesh.size()[0] * 0.10;
                    if goes_down && leg_roots.len() < 2 {
                        leg_roots.push(ch);
                    } else if cur != root && is_lateral && jpos[ch][2] > min_z + span_z * 0.55 {
                        arm_roots.push(ch);
                    } else if max_child_z >= jpos[cur][2] {
                        if next_spine.is_none_or(|prev| {
                            (jpos[ch][0] - mid_x).abs() < (jpos[prev][0] - mid_x).abs()
                        }) {
                            next_spine = Some(ch);
                        }
                    }
                }
                if let Some(ns) = next_spine {
                    spine_nodes.push(ns);
                    cur = ns;
                } else {
                    break;
                }
            }

            // Split spine_nodes into pelvis, spine_mid, chest, neck, head.
            let sn = spine_nodes.len();
            if sn >= 5 {
                map.insert(spine_nodes[1], "spine_mid".into());
                map.insert(spine_nodes[sn - 3], "chest".into());
                map.insert(spine_nodes[sn - 2], "neck".into());
                map.insert(spine_nodes[sn - 1], "head".into());
                head_root = Some(spine_nodes[sn - 1]);
            } else if sn == 4 {
                map.insert(spine_nodes[1], "spine_mid".into());
                map.insert(spine_nodes[2], "chest".into());
                map.insert(spine_nodes[3], "head".into());
                head_root = Some(spine_nodes[3]);
            } else if sn == 3 {
                map.insert(spine_nodes[1], "chest".into());
                map.insert(spine_nodes[2], "head".into());
                head_root = Some(spine_nodes[2]);
            }
            let _ = head_root;

            // Name legs (left = +X, right = -X).
            for &lr in &leg_roots {
                let path = longest_path(lr, &children_j);
                let avg_x: f32 =
                    path.iter().map(|&i| jpos[i][0] - mid_x).sum::<f32>() / path.len() as f32;
                let suf = if avg_x >= 0.0 { "_L" } else { "_R" };
                let slots = ["thigh", "shin", "foot", "toe"];
                for (k, &ji) in path.iter().enumerate() {
                    if let Some(slot) = slots.get(k) {
                        map.insert(ji, format!("{slot}{suf}"));
                    }
                }
            }

            // Name arms + fingers.
            for &ar in &arm_roots {
                let path = longest_path(ar, &children_j);
                let avg_x: f32 =
                    path.iter().map(|&i| jpos[i][0] - mid_x).sum::<f32>() / path.len() as f32;
                let suf = if avg_x >= 0.0 { "_L" } else { "_R" };
                // Find where hand branches into fingers (or use first 4 bones).
                let hand_pos = path
                    .iter()
                    .position(|&ji| children_j[ji].len() >= 2)
                    .unwrap_or(path.len().saturating_sub(1).min(3));
                let arm_slots = if hand_pos >= 3 {
                    &["clavicle", "upper_arm", "forearm", "hand"][..]
                } else {
                    &["upper_arm", "forearm", "hand"][..]
                };
                for (k, &ji) in path.iter().take(arm_slots.len()).enumerate() {
                    map.insert(ji, format!("{}{suf}", arm_slots[k]));
                }
                // Name finger chains below hand if present.
                if let Some(&hand_ji) = path.get(hand_pos)
                    && children_j[hand_ji].len() >= 2
                {
                    let mut fingers = children_j[hand_ji].clone();
                    // Sort fingers by forward (-Y) then +X so thumb/index/middle/ring/pinky order cleanly.
                    fingers.sort_by(|&a, &b| jpos[a][1].total_cmp(&jpos[b][1]));
                    let fnames = ["thumb", "index", "middle", "ring", "pinky"];
                    for (fi, &froot) in fingers.iter().take(5).enumerate() {
                        let fpath = longest_path(froot, &children_j);
                        for (seg, &fji) in fpath.iter().take(3).enumerate() {
                            map.insert(fji, format!("{}_{:02}{suf}", fnames[fi], seg + 1));
                        }
                    }
                }
            }
        }
        RigKind::Quadruped => {
            // Determine forward axis direction: head is usually higher Z than tail, or find front vs back along Y.
            let y_lo = mesh.bounds[0][1];
            let y_hi = mesh.bounds[1][1];
            let mid_y = 0.5 * (y_lo + y_hi);
            // Front is -Y in engine axes; verify which end has higher average joint Z at the upper front.
            let neg_y_max_z = jpos
                .iter()
                .filter(|p| p[1] < mid_y)
                .map(|p| p[2])
                .fold(f32::NEG_INFINITY, f32::max);
            let pos_y_max_z = jpos
                .iter()
                .filter(|p| p[1] > mid_y)
                .map(|p| p[2])
                .fold(f32::NEG_INFINITY, f32::max);
            // In engine axes, -Y is front (sign = -1). If the mesh faces +Y, flip sign.
            let front_sign = if neg_y_max_z >= pos_y_max_z - 0.05 * span_z {
                -1.0f32
            } else {
                1.0f32
            };

            // Find all leaf-reaching limb chains (4 legs end near min_z).
            // Walk from root: branches going backward (`(y - root_y) * front_sign < 0`) that stay high = tail;
            // branches descending toward min_z near pelvis = hind legs;
            // branch going forward (`(y - root_y) * front_sign > 0`) = spine -> chest -> (2 front legs + neck/head).
            map.insert(root, "pelvis".into());

            let mut hind_roots = Vec::new();
            let mut front_roots = Vec::new();
            let mut tail_root: Option<usize> = None;
            let mut spine_forward = vec![root];

            let mut cur = root;
            let mut visited = HashSet::from([root]);
            for _step in 0..n {
                let kids = &children_j[cur];
                if kids.is_empty() {
                    break;
                }
                let mut best_forward: Option<(usize, f32)> = None;
                for &ch in kids {
                    if !visited.insert(ch) {
                        continue;
                    }
                    let desc = descendants(ch);
                    let min_cz = desc.iter().map(|&i| jpos[i][2]).fold(f32::INFINITY, f32::min);
                    let end_y = jpos[*desc.last().unwrap_or(&ch)][1];
                    let avg_x =
                        desc.iter().map(|&i| jpos[i][0] - mid_x).sum::<f32>() / desc.len() as f32;
                    let reaches_ground = min_cz < min_z + span_z * 0.28;
                    let goes_back = (end_y - jpos[cur][1]) * front_sign < -mesh.size()[1] * 0.08;

                    let near_pelvis = cur == root
                        || (jpos[cur][0] - jpos[root][0]).abs()
                            + (jpos[cur][1] - jpos[root][1]).abs()
                            + (jpos[cur][2] - jpos[root][2]).abs()
                            < span_z * 0.08;
                    if reaches_ground && avg_x.abs() > mesh.size()[0] * 0.05 {
                        if near_pelvis || (jpos[ch][1] - mid_y) * front_sign < 0.0 {
                            hind_roots.push(ch);
                        } else {
                            front_roots.push(ch);
                        }
                    } else if near_pelvis && goes_back && tail_root.is_none() {
                        tail_root = Some(ch);
                    } else {
                        let fwd_score = (end_y - jpos[cur][1]) * front_sign - avg_x.abs() * 0.5;
                        if best_forward.is_none_or(|(_, s)| fwd_score > s) {
                            best_forward = Some((ch, fwd_score));
                        }
                    }
                }
                if let Some((nf, _)) = best_forward {
                    spine_forward.push(nf);
                    cur = nf;
                } else {
                    break;
                }
            }

            // Name tail chain.
            if let Some(tr) = tail_root {
                let tpath = longest_path(tr, &children_j);
                let tlen = tpath.len();
                for (k, &ji) in tpath.iter().enumerate() {
                    let name = if k + 1 == tlen && tlen > 1 {
                        "tail_tip".into()
                    } else {
                        format!("tail_{}", k + 1)
                    };
                    map.insert(ji, name);
                }
            }

            // Name spine -> neck -> head -> muzzle + ears.
            let chest_idx = spine_forward
                .iter()
                .position(|&ji| {
                    front_roots
                        .iter()
                        .any(|&fr| parent_j[fr] == Some(ji))
                })
                .unwrap_or((spine_forward.len() / 2).min(spine_forward.len().saturating_sub(1)));
            if chest_idx >= 1 {
                map.insert(spine_forward[chest_idx], "chest".into());
                if chest_idx >= 2 {
                    map.insert(spine_forward[chest_idx / 2], "spine_mid".into());
                }
            }
            let after_chest = &spine_forward[(chest_idx + 1).min(spine_forward.len())..];
            match after_chest.len() {
                0 => {}
                1 => {
                    map.insert(after_chest[0], "head".into());
                }
                2 => {
                    map.insert(after_chest[0], "neck_base".into());
                    map.insert(after_chest[1], "head".into());
                }
                3 => {
                    map.insert(after_chest[0], "neck_base".into());
                    map.insert(after_chest[1], "neck_mid".into());
                    map.insert(after_chest[2], "head".into());
                }
                m => {
                    map.insert(after_chest[0], "neck_base".into());
                    map.insert(after_chest[1], "neck_mid".into());
                    map.insert(after_chest[m - 2], "head".into());
                    map.insert(after_chest[m - 1], "muzzle".into());
                }
            }
            // Check ear branches off the head node.
            if let Some(&head_ji) = after_chest.iter().rev().nth(usize::from(after_chest.len() >= 4)) {
                for &ch in &children_j[head_ji] {
                    if map.contains_key(&ch) {
                        continue;
                    }
                    let dx = jpos[ch][0] - mid_x;
                    if dx.abs() > mesh.size()[0] * 0.06 {
                        let suf = if dx > 0.0 { "_L" } else { "_R" };
                        let epath = longest_path(ch, &children_j);
                        if let Some(&eb) = epath.first() {
                            map.insert(eb, format!("ear_base{suf}"));
                        }
                        if let Some(&et) = epath.get(1) {
                            map.insert(et, format!("ear_tip{suf}"));
                        }
                    }
                }
            }

            // Name front legs.
            for &fr in &front_roots {
                let path = longest_path(fr, &children_j);
                let avg_x = path.iter().map(|&i| jpos[i][0] - mid_x).sum::<f32>() / path.len() as f32;
                let suf = if avg_x >= 0.0 { "_L" } else { "_R" };
                let slots: &[&str] = if path.len() >= 5 {
                    &["scapula", "shoulder", "elbow", "wrist", "paw_F"]
                } else {
                    &["shoulder", "elbow", "wrist", "paw_F"]
                };
                for (k, &ji) in path.iter().enumerate() {
                    if let Some(slot) = slots.get(k) {
                        map.insert(ji, format!("{slot}{suf}"));
                    }
                }
            }

            // Name hind legs.
            for &hr in &hind_roots {
                let path = longest_path(hr, &children_j);
                let avg_x = path.iter().map(|&i| jpos[i][0] - mid_x).sum::<f32>() / path.len() as f32;
                let suf = if avg_x >= 0.0 { "_L" } else { "_R" };
                let slots = ["hip", "knee", "hock", "paw_B"];
                for (k, &ji) in path.iter().enumerate() {
                    if let Some(slot) = slots.get(k) {
                        map.insert(ji, format!("{slot}{suf}"));
                    }
                }
            }
        }
        RigKind::Bird => {
            map.insert(root, "pelvis".into());
            let mut wing_roots = Vec::new();
            let mut leg_roots = Vec::new();
            let mut tail_root = None;
            let mut spine = vec![root];
            let mut cur = root;
            for _ in 0..n {
                let mut next = None;
                for &ch in &children_j[cur] {
                    let desc = descendants(ch);
                    let avg_x = desc.iter().map(|&i| jpos[i][0] - mid_x).sum::<f32>() / desc.len() as f32;
                    let min_cz = desc.iter().map(|&i| jpos[i][2]).fold(f32::INFINITY, f32::min);
                    if min_cz < min_z + span_z * 0.25 && avg_x.abs() > mesh.size()[0] * 0.03 {
                        leg_roots.push(ch);
                    } else if avg_x.abs() > mesh.size()[0] * 0.15 {
                        wing_roots.push(ch);
                    } else if jpos[ch][1] > jpos[cur][1] + mesh.size()[1] * 0.04 && cur == root {
                        tail_root = Some(ch);
                    } else {
                        next = Some(ch);
                    }
                }
                if let Some(nx) = next {
                    spine.push(nx);
                    cur = nx;
                } else {
                    break;
                }
            }
            if spine.len() >= 3 {
                map.insert(spine[1], "chest".into());
                map.insert(*spine.last().unwrap(), "head".into());
            }
            if let Some(tr) = tail_root {
                for (k, &ji) in longest_path(tr, &children_j).iter().enumerate() {
                    map.insert(ji, format!("tail_{}", k + 1));
                }
            }
            for &wr in &wing_roots {
                let path = longest_path(wr, &children_j);
                let avg_x = path.iter().map(|&i| jpos[i][0] - mid_x).sum::<f32>() / path.len() as f32;
                let suf = if avg_x >= 0.0 { "_L" } else { "_R" };
                let slots = ["wing_shoulder", "wing_elbow", "wing_wrist", "wing_tip"];
                for (k, &ji) in path.iter().enumerate() {
                    if let Some(slot) = slots.get(k) {
                        map.insert(ji, format!("{slot}{suf}"));
                    }
                }
            }
            for &lr in &leg_roots {
                let path = longest_path(lr, &children_j);
                let avg_x = path.iter().map(|&i| jpos[i][0] - mid_x).sum::<f32>() / path.len() as f32;
                let suf = if avg_x >= 0.0 { "_L" } else { "_R" };
                let slots = ["thigh", "shin", "foot", "toe"];
                for (k, &ji) in path.iter().enumerate() {
                    if let Some(slot) = slots.get(k) {
                        map.insert(ji, format!("{slot}{suf}"));
                    }
                }
            }
        }
        RigKind::Hand => {
            map.insert(root, "wrist".into());
            let palm = if children_j[root].len() == 1 {
                let p = children_j[root][0];
                map.insert(p, "palm".into());
                p
            } else {
                root
            };
            let mut fingers: Vec<usize> = children_j[palm].clone();
            if palm != root {
                for &ch in &children_j[root] {
                    if ch != palm {
                        fingers.push(ch);
                    }
                }
            }
            // Sort fingers by X descending (+X thumb -> -X pinky).
            fingers.sort_by(|&a, &b| jpos[b][0].total_cmp(&jpos[a][0]));
            let fnames = ["thumb", "index", "middle", "ring", "pinky"];
            for (fi, &fr) in fingers.iter().take(5).enumerate() {
                let path = longest_path(fr, &children_j);
                for (seg, &ji) in path.iter().enumerate() {
                    let label = if seg < 3 {
                        format!("{}_{:02}", fnames[fi], seg + 1)
                    } else {
                        format!("{}_tip", fnames[fi])
                    };
                    map.insert(ji, label);
                }
            }
        }
    }

    map
}

#[derive(Debug, Clone, Serialize)]
pub struct JointMirrorReport {
    pub from_side: String,
    pub mirrored_pairs: usize,
    pub max_rest_tear_mm: f32,
}

/// Mirror joint positions across `X = 0` from `from_side` (`"L"` or `"R"`) to the opposite side,
/// preserving the rest-pose skin without tearing.
pub fn joints_mirror(mesh: &mut Mesh, from_left: bool) -> Result<JointMirrorReport, Error> {
    let skel = mesh.skeleton.as_ref().ok_or_else(|| {
        rig_err("this model has no skeleton", "rig the model first")
    })?;
    let worlds = rest_world_matrices(skel);
    let mid_x = 0.5 * (mesh.bounds[0][0] + mesh.bounds[1][0]);

    // Find paired (source_joint_name, target_joint_name, target_new_pos).
    let mut moves: Vec<(String, Vec3)> = Vec::new();
    for j in &skel.joints {
        let Some(other_name) = opposite_side_name(&j.name, from_left) else {
            continue;
        };
        if find_joint(skel, &other_name).is_some() {
            let w = &worlds[j.node as usize];
            let src_pos = [w[3][0] as f32, w[3][1] as f32, w[3][2] as f32];
            let mirrored_pos = [2.0 * mid_x - src_pos[0], src_pos[1], src_pos[2]];
            moves.push((other_name, mirrored_pos));
        }
    }

    let mut max_tear = 0.0f32;
    for (target_name, target_pos) in &moves {
        let rep = joints_move(mesh, target_name, Some(*target_pos), None, false)?;
        max_tear = max_tear.max(rep.max_rest_tear_mm);
    }

    Ok(JointMirrorReport {
        from_side: if from_left { "L".into() } else { "R".into() },
        mirrored_pairs: moves.len(),
        max_rest_tear_mm: max_tear,
    })
}

pub(crate) fn opposite_side_name(name: &str, from_left: bool) -> Option<String> {
    let (src_suf, dst_suf, src_word, dst_word) = if from_left {
        ("_L", "_R", "Left", "Right")
    } else {
        ("_R", "_L", "Right", "Left")
    };
    if let Some(stem) = name.strip_suffix(src_suf) {
        return Some(format!("{stem}{dst_suf}"));
    }
    if let Some(stem) = name.strip_suffix(&src_suf.to_ascii_lowercase()) {
        return Some(format!("{stem}{}", dst_suf.to_ascii_lowercase()));
    }
    if name.contains(src_word) {
        return Some(name.replacen(src_word, dst_word, 1));
    }
    let src_low = src_word.to_ascii_lowercase();
    let dst_low = dst_word.to_ascii_lowercase();
    if name.contains(&src_low) {
        return Some(name.replacen(&src_low, &dst_low, 1));
    }
    None
}

#[derive(Debug, Clone, Serialize)]
pub struct JointDeleteReport {
    pub deleted: String,
    pub merged_into: String,
    pub reparented_children: usize,
    pub merged_corners: usize,
    pub remaining_joints: usize,
    pub max_rest_tear_mm: f32,
}

/// Delete a joint, reparenting its children to its parent (keeping world rest transforms exact)
/// and merging its skin weights into its parent joint (renormalized to sum == 1.0).
pub fn joints_delete(mesh: &mut Mesh, name: &str) -> Result<JointDeleteReport, Error> {
    let skel = mesh.skeleton.as_ref().ok_or_else(|| {
        rig_err("this model has no skeleton", "rig the model first")
    })?;
    if skel.joints.len() <= 1 {
        return Err(rig_err(
            "cannot delete the only remaining joint",
            "a skinned model needs at least one joint",
        ));
    }
    let del_ji = find_joint(skel, name).ok_or_else(|| {
        rig_err(
            format!("unknown joint \"{name}\""),
            "list joints with `rendom model joints show IN.glb`",
        )
    })?;
    let del_ni = skel.joints[del_ji].node as usize;

    // Find parent joint to inherit weights (or fallback to first child joint if deleting root).
    let mut node_to_joint: HashMap<u32, usize> = HashMap::new();
    for (ji, j) in skel.joints.iter().enumerate() {
        node_to_joint.insert(j.node, ji);
    }
    let parent_node = skel.nodes[del_ni].parent;
    let merge_ji = {
        let mut cur = parent_node;
        let mut found = None;
        while let Some(pn) = cur {
            if let Some(&pji) = node_to_joint.get(&pn) {
                found = Some(pji);
                break;
            }
            cur = skel.nodes[pn as usize].parent;
        }
        match found {
            Some(pji) => pji,
            None => (0..skel.joints.len())
                .find(|&ji| ji != del_ji)
                .ok_or_else(|| rig_err("no fallback joint to absorb weights", "keep at least one joint"))?,
        }
    };

    let before_skin = skel.skin(&skel.rest_bones());
    let old_worlds = rest_world_matrices(skel);
    let old_skin_offsets: Vec<Mat4d> = skel
        .joints
        .iter()
        .map(|j| mul_d(&old_worlds[j.node as usize], &bone_to_mat4d(&j.inverse_bind)))
        .collect();

    let deleted_name = skel.joints[del_ji].name.clone();
    let merged_into_name = skel.joints[merge_ji].name.clone();
    let mut new_skel = skel.clone();

    // Reparent direct children of `del_ni` to `parent_node`, recomputing their local TRS.
    let mut reparented_children = 0usize;
    let inv_parent = match parent_node {
        Some(pn) => Some(
            invert_affine(&old_worlds[pn as usize])
                .ok_or_else(|| rig_err("singular parent transform", "check skeleton scale"))?,
        ),
        None => None,
    };
    for ci in 0..new_skel.nodes.len() {
        if new_skel.nodes[ci].parent == Some(del_ni as u32) {
            new_skel.nodes[ci].parent = parent_node;
            let local_c = match inv_parent {
                Some(ref ip) => mul_d(ip, &old_worlds[ci]),
                None => old_worlds[ci],
            };
            let (ct, cr, cs) = decompose_trs(&local_c);
            new_skel.nodes[ci].translation = ct;
            new_skel.nodes[ci].rotation = cr;
            new_skel.nodes[ci].scale = cs;
            new_skel.nodes[ci].matrix = None;
            reparented_children += 1;
        }
    }

    // Merge weights referencing `del_ji` into `merge_ji`, then remap joint indices after removing `del_ji`.
    let new_merge_ji = if merge_ji > del_ji { merge_ji - 1 } else { merge_ji };
    let mut merged_corners = 0usize;
    for sw in &mut new_skel.weights {
        let mut had_del = false;
        let mut acc: BTreeMap<u16, f32> = BTreeMap::new();
        for k in 0..4 {
            let w = sw.weights[k];
            if w <= 1e-6 || !w.is_finite() {
                continue;
            }
            let ji = sw.joints[k] as usize;
            let mapped = if ji == del_ji {
                had_del = true;
                new_merge_ji as u16
            } else if ji > del_ji {
                (ji - 1) as u16
            } else {
                ji as u16
            };
            *acc.entry(mapped).or_insert(0.0) += w;
        }
        if had_del {
            merged_corners += 1;
        }
        let mut pairs: Vec<(u16, f32)> = acc.into_iter().collect();
        pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        pairs.truncate(4);
        let sum: f32 = pairs.iter().map(|(_, w)| *w).sum();
        if pairs.is_empty() || sum <= 1e-12 {
            *sw = SkinWeight {
                joints: [new_merge_ji as u16, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            };
        } else {
            let mut joints = [0u16; 4];
            let mut weights = [0.0f32; 4];
            for (k, &(j, w)) in pairs.iter().enumerate() {
                joints[k] = j;
                weights[k] = w / sum;
            }
            let actual: f32 = weights.iter().sum();
            weights[0] += 1.0 - actual;
            *sw = SkinWeight { joints, weights };
        }
    }

    // Remove joint `del_ji` and node `del_ni`, remapping node indices across nodes, joints, and clips.
    new_skel.joints.remove(del_ji);
    let mut kept_offsets = old_skin_offsets;
    kept_offsets.remove(del_ji);

    new_skel.nodes.remove(del_ni);
    for node in &mut new_skel.nodes {
        if let Some(p) = node.parent {
            if p as usize > del_ni {
                node.parent = Some(p - 1);
            }
        }
    }
    for j in &mut new_skel.joints {
        if j.node as usize > del_ni {
            j.node -= 1;
        }
    }
    for clip in &mut new_skel.clips {
        clip.channels.retain(|ch| ch.node as usize != del_ni);
        for ch in &mut clip.channels {
            if ch.node as usize > del_ni {
                ch.node -= 1;
            }
        }
    }

    // Recompute IBMs to guarantee rest pose stays intact.
    let after_worlds = rest_world_matrices(&new_skel);
    for (k, j) in new_skel.joints.iter_mut().enumerate() {
        if let Some(inv_w) = invert_affine(&after_worlds[j.node as usize]) {
            j.inverse_bind = mat4d_to_bone(&mul_d(&inv_w, &kept_offsets[k]));
        }
    }

    let after_skin = new_skel.skin(&new_skel.rest_bones());
    let mut max_tear_m = 0.0f32;
    for (a, b) in before_skin.places.iter().zip(&after_skin.places) {
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        let dz = a[2] - b[2];
        max_tear_m = max_tear_m.max((dx * dx + dy * dy + dz * dz).sqrt());
    }

    let remaining = new_skel.joints.len();
    mesh.skeleton = Some(new_skel);
    Ok(JointDeleteReport {
        deleted: deleted_name,
        merged_into: merged_into_name,
        reparented_children,
        merged_corners,
        remaining_joints: remaining,
        max_rest_tear_mm: max_tear_m * 1000.0,
    })
}
