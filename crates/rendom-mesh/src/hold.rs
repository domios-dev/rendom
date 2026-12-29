//! Surface-contact hand grasping, wrist alignment, clip-layer GLB I/O, and hold auditing.
//!
//! All geometry runs in engine axes (Z up, front -Y) and works on any rigged humanoid figure
//! that exposes an arm (`upper_arm -> forearm -> hand`) and finger bone chains.

use crate::ik::{mesh_to_world_point, safe_mesh_size, world_to_mesh_point};
use crate::skin::{
    BoneMatrix, Channel, Clip, Interpolation, Mat4d, Skeleton, Track, bone_rotation,
    decompose_mat4d, mul_d, quat_to_engine, quat_to_gltf, trs_to_mat4d, vec_to_engine,
    vec_to_gltf,
};
use rendom_core::math::{
    Turn, Vec3, add, cross, dot, rotate, rotate_back, scale, sub,
};
use rendom_core::{Error, Failure};
use serde_json::json;
use std::collections::BTreeMap;

/// Side of a humanoid rig.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
}

/// Grip posture matching `rendom_scene::hold::GripKind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Grip {
    Fist,
    Pinch,
    Flat,
    Pen,
}

/// Finger identity in anatomical order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum FingerId {
    Thumb,
    Index,
    Middle,
    Ring,
    Pinky,
}

impl FingerId {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Thumb => "thumb",
            Self::Index => "index",
            Self::Middle => "middle",
            Self::Ring => "ring",
            Self::Pinky => "pinky",
        }
    }
}

/// One articulated finger chain on a skeleton.
#[derive(Debug, Clone)]
pub struct FingerChain {
    pub id: FingerId,
    /// Node indices in `Skeleton::nodes` ordered `[mcp, pip, dip]` (1 to 3 bones).
    pub nodes: Vec<u32>,
    /// Rest tip offset in the last bone's local engine frame (metres).
    pub tip_local: Vec3,
    /// Phalanx pad/skin radius in metres (typically 6-10 mm).
    pub radius: f32,
    /// Local flexion axis for each bone (unit vector in that bone's local frame; +angle curls inward).
    pub flex_axes: Vec<Vec3>,
    /// Local splay/abduction axis for the base bone (unit vector in bone 0's local frame).
    pub splay_axis: Vec3,
}

/// Discovered arm and hand rig for one side of a skeleton.
#[derive(Debug, Clone)]
pub struct HandRig {
    pub side: Side,
    pub spine: Option<u32>,
    pub chest: Option<u32>,
    pub clavicle: Option<u32>,
    pub upper_arm: u32,
    pub forearm: u32,
    pub hand: u32,
    pub upper_arm_len: f32,
    pub forearm_len: f32,
    /// Canonical rest hand basis in `hand`'s local engine frame:
    /// - `finger_dir`: wrist -> knuckles/fingertips
    /// - `radial_dir`: pinky -> index (toward thumb side)
    /// - `palm_normal`: outward from the palm surface
    pub finger_dir: Vec3,
    pub radial_dir: Vec3,
    pub palm_normal: Vec3,
    /// Palm center offset in `hand`'s local engine frame (metres).
    pub palm_center_local: Vec3,
    /// Approximate reach from wrist to index fingertip in rest pose (metres).
    pub index_reach: f32,
    /// Approximate distance from wrist to thumb tip in rest pose (metres).
    pub thumb_reach: f32,
    /// Hand skin thickness from palm bone plane to palm surface (metres).
    pub palm_pad: f32,
    pub fingers: Vec<FingerChain>,
}

/// World-space surface of a prop, used for exact contact closing and penetration checks.
#[derive(Debug, Clone)]
pub enum PropSurface {
    Box {
        middle: Vec3,
        turn: Turn,
        size: Vec3,
    },
    Cylinder {
        middle: Vec3,
        turn: Turn,
        /// Cylinder axis in local prop frame (`0=X, 1=Y, 2=Z`).
        axis: usize,
        radius: f32,
        half_len: f32,
    },
    Mesh {
        middle: Vec3,
        turn: Turn,
        size: Vec3,
        triangles: Vec<[Vec3; 3]>,
        normals: Vec<Vec3>,
        aabb_min: Vec3,
        aabb_max: Vec3,
    },
}

/// Resolved grasp site on a prop in world space.
#[derive(Debug, Clone, Copy)]
pub struct GraspAnchor {
    /// Point on (or centered in) the grasp site in world space.
    pub point: Vec3,
    /// Primary surface normal in world space (points out of the surface on the index/palm side).
    pub normal: Vec3,
    /// Approach vector pointing INTO the prop from the wrist side (perpendicular to `normal`).
    pub approach: Vec3,
    /// Tangent axis along the edge/handle/armrest (`cross(normal, approach)`).
    pub tangent: Vec3,
    /// Local prop thickness along `normal` at `point` (metres).
    pub thickness: f32,
    /// Local span along `tangent` at `point` (metres).
    pub span: f32,
}

/// Actor world transform parameters matching `world_to_mesh_point` / `mesh_to_world_point`.
#[derive(Debug, Clone, Copy)]
pub struct ActorSpace {
    pub middle: Vec3,
    pub turn: Turn,
    pub size: Vec3,
    pub mesh_middle: Vec3,
    pub mesh_size: Vec3,
}

impl ActorSpace {
    pub fn world_to_mesh(&self, p: Vec3) -> Vec3 {
        world_to_mesh_point(p, self.middle, self.turn, self.size, self.mesh_middle, self.mesh_size)
    }

    pub fn mesh_to_world(&self, p: Vec3) -> Vec3 {
        mesh_to_world_point(p, self.middle, self.turn, self.size, self.mesh_middle, self.mesh_size)
    }

    pub fn uniform_scale(&self) -> f32 {
        let ms = safe_mesh_size(self.mesh_size);
        let sx = self.size[0] / ms[0];
        let sy = self.size[1] / ms[1];
        let sz = self.size[2] / ms[2];
        ((sx + sy + sz) / 3.0).max(1e-4)
    }

    pub fn dir_mesh_to_world(&self, d: Vec3) -> Vec3 {
        unit(rotate(self.turn, d), [0.0, 0.0, 1.0])
    }

    pub fn dir_world_to_mesh(&self, d: Vec3) -> Vec3 {
        unit(rotate_back(self.turn, d), [0.0, 0.0, 1.0])
    }
}

/// Solved wrist and finger local rotations for one frame.
#[derive(Debug, Clone)]
pub struct SolvedHandFrame {
    /// Target wrist position in world space (drives `build.ik` TwoBone on `hand`).
    pub wrist_world: Vec3,
    /// Desired wrist world orientation quaternion (engine axes).
    pub wrist_world_rot: Turn,
    /// Local rotations `(node_idx, Turn)` for `hand` and every finger bone.
    pub local_rotations: Vec<(u32, Turn)>,
    /// Maximum penetration in millimetres reported after solving (0.0 when clean).
    pub max_penetration_mm: f32,
    /// Minimum fingertip/palm gap to the prop surface in millimetres.
    pub contact_gap_mm: f32,
}

/// Diagnostic result from auditing one frame of a hold.
#[derive(Debug, Clone)]
pub struct ContactAudit {
    /// Deepest finger penetration into the prop in millimetres (`0.0` when clear).
    pub max_penetration_mm: f32,
    /// Name of the deepest penetrating finger, if any.
    pub deepest_finger: Option<String>,
    /// Closest distance from any active finger pad to the prop surface in millimetres.
    pub min_gap_mm: f32,
    /// Distance by which the wrist target exceeds arm reach in millimetres (`0.0` when reachable).
    pub reach_shortfall_mm: f32,
    /// Wrist flexion/extension bend relative to the forearm axis (degrees, limit 60).
    pub wrist_bend_deg: f32,
    /// Wrist radial/ulnar sideways bend relative to the forearm axis (degrees, limit 25).
    pub wrist_side_deg: f32,
    /// Degrees by which wrist exceeds anatomical limits (`0.0` when within 60 deg bend / 25 deg side).
    pub wrist_over_deg: f32,
    /// Whether the hand makes at least two opposing surface contacts (required for pinch & fist).
    pub opposing_contacts: bool,
    /// Number of hand parts (thumb, fingers, palm) within contact distance of the surface.
    pub contact_count: usize,
    /// Most opposing dot product between any two contact surface normals (`-1.0` = directly opposite).
    pub best_opposition_dot: f32,
}

/// Hard anatomical wrist flexion/extension limit (degrees).
pub const WRIST_BEND_LIMIT_DEG: f32 = 60.0;
/// Hard anatomical wrist radial/ulnar sideways limit (degrees).
pub const WRIST_SIDE_LIMIT_DEG: f32 = 25.0;
/// Comfortable wrist flexion/extension target (degrees).
pub const WRIST_BEND_COMFORT_DEG: f32 = 30.0;
/// Comfortable wrist sideways target (degrees).
pub const WRIST_SIDE_COMFORT_DEG: f32 = 15.0;

fn invert(q: Turn) -> Turn {
    [-q[0], -q[1], -q[2], q[3]]
}

fn len3(v: Vec3) -> f32 {
    dot(v, v).sqrt()
}

fn unit(v: Vec3, fallback: Vec3) -> Vec3 {
    let l = len3(v);
    if l > 1e-8 && l.is_finite() {
        scale(v, 1.0 / l)
    } else {
        fallback
    }
}

fn q_mul(a: Turn, b: Turn) -> Turn {
    let q = [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ];
    let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if l > 1e-12 { q.map(|v| v / l) } else { [0.0, 0.0, 0.0, 1.0] }
}

fn q_axis_angle(axis: Vec3, radians: f32) -> Turn {
    let a = unit(axis, [1.0, 0.0, 0.0]);
    let (s, c) = (0.5 * radians).sin_cos();
    [a[0] * s, a[1] * s, a[2] * s, c]
}

/// Decomposes quaternion `q` into `(twist, swing)` around unit `axis` such that `q = twist * swing`.
fn decompose_twist_swing(q: Turn, axis: Vec3) -> (Turn, Turn) {
    let a = unit(axis, [0.0, 0.0, -1.0]);
    let proj = q[0] * a[0] + q[1] * a[1] + q[2] * a[2];
    let raw_t = [a[0] * proj, a[1] * proj, a[2] * proj, q[3]];
    let len = (raw_t[0] * raw_t[0] + raw_t[1] * raw_t[1] + raw_t[2] * raw_t[2] + raw_t[3] * raw_t[3]).sqrt();
    let twist = if len > 1e-8 {
        let mut t = raw_t.map(|v| v / len);
        if t[3] < 0.0 {
            t = t.map(|v| -v);
        }
        t
    } else {
        [0.0, 0.0, 0.0, 1.0]
    };
    let swing = q_mul(invert(twist), q);
    (twist, swing)
}

/// Signed rotation angle in radians of a pure twist quaternion around `axis`.
fn twist_angle_rad(twist: Turn, axis: Vec3) -> f32 {
    let a = unit(axis, [0.0, 0.0, -1.0]);
    let sin_half = twist[0] * a[0] + twist[1] * a[1] + twist[2] * a[2];
    let cos_half = twist[3].clamp(-1.0, 1.0);
    2.0 * sin_half.atan2(cos_half)
}

/// Measures wrist flexion/extension (`bend_deg`, limit 60) and radial/ulnar deviation (`side_deg`, limit 25)
/// directly from the forearm-to-hand bone line and the hand's anatomical `(finger_dir, palm_normal, radial_dir)`.
pub fn wrist_angles_deg(rig: &HandRig, worlds: &[Mat4d]) -> (f32, f32) {
    let p_fa = mat4_pos(&worlds[rig.forearm as usize]);
    let p_ha = mat4_pos(&worlds[rig.hand as usize]);
    let fa_dir = unit(sub(p_ha, p_fa), [0.0, 0.0, -1.0]);
    let h_rot = mat4_rot(&worlds[rig.hand as usize]);
    let f_h = unit(rotate(h_rot, rig.finger_dir), fa_dir);
    let p_h = unit(rotate(h_rot, rig.palm_normal), [0.0, 1.0, 0.0]);
    let r_h = unit(rotate(h_rot, rig.radial_dir), [1.0, 0.0, 0.0]);
    let along = dot(fa_dir, f_h);
    let bend_deg = dot(fa_dir, p_h).atan2(along).abs().to_degrees();
    let side_deg = dot(fa_dir, r_h).atan2(along).abs().to_degrees();
    (bend_deg, side_deg)
}

/// Splits a desired hand orientation into forearm pronation/supination twist (up to +-85 deg)
/// and anatomically clamped wrist bend (<= 58 deg) & sideways deviation (<= 23 deg).
fn split_forearm_twist_and_clamp_wrist(
    skeleton: &Skeleton,
    rig: &HandRig,
    ik_worlds: &[Mat4d],
    desired_wrist_rot_m: Turn,
) -> (Turn, Turn, Mat4d) {
    let fa_node = &skeleton.nodes[rig.forearm as usize];
    let ha_node = &skeleton.nodes[rig.hand as usize];
    let fa_parent_rot = fa_node
        .parent
        .map(|p| mat4_rot(&ik_worlds[p as usize]))
        .unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let fa_world_rot_ik = mat4_rot(&ik_worlds[rig.forearm as usize]);
    let fa_local_rot_ik = q_mul(invert(fa_parent_rot), fa_world_rot_ik);

    // Forearm longitudinal axis in forearm's local space = direction toward `hand`.
    // Rotating forearm around this axis leaves `hand`'s 3D position 100% invariant!
    let fa_axis_local = unit(ha_node.translation, [0.0, 0.0, -1.0]);
    let raw_hand_local = q_mul(invert(fa_world_rot_ik), desired_wrist_rot_m);
    let delta_from_rest = q_mul(raw_hand_local, invert(ha_node.rotation));
    let (q_twist, _) = decompose_twist_swing(delta_from_rest, fa_axis_local);
    let twist_rad = twist_angle_rad(q_twist, fa_axis_local);
    // Transfer 95% of pronation/supination twist (clamped to +-100 deg) to the forearm first!
    let max_pron = 100.0_f32.to_radians();
    let fa_twist_rad = (twist_rad * 0.95).clamp(-max_pron, max_pron);
    let q_fa_twist = q_axis_angle(fa_axis_local, fa_twist_rad);
    let fa_local_final = q_mul(fa_local_rot_ik, q_fa_twist);
    let fa_world_rot_final = q_mul(fa_parent_rot, fa_local_final);

    // Compute remaining local wrist rotation and enforce anatomical bend (58 deg) / side (23 deg) limits.
    let mut hand_local = q_mul(invert(fa_world_rot_final), desired_wrist_rot_m);
    let fa_world_mat = match fa_node.parent {
        Some(p) => mul_d(&ik_worlds[p as usize], &trs_to_mat4d(fa_node.translation, fa_local_final, fa_node.scale)),
        None => trs_to_mat4d(fa_node.translation, fa_local_final, fa_node.scale),
    };
    let fa_dir_m = unit(
        sub(
            mat4_pos(&mul_d(&fa_world_mat, &trs_to_mat4d(ha_node.translation, hand_local, ha_node.scale))),
            mat4_pos(&fa_world_mat),
        ),
        [0.0, 0.0, -1.0],
    );
    let check_angles = |h_loc: Turn| -> (f32, f32) {
        let h_w = q_mul(fa_world_rot_final, h_loc);
        let f_h = unit(rotate(h_w, rig.finger_dir), fa_dir_m);
        let p_h = unit(rotate(h_w, rig.palm_normal), [0.0, 1.0, 0.0]);
        let r_h = unit(rotate(h_w, rig.radial_dir), [1.0, 0.0, 0.0]);
        let along = dot(fa_dir_m, f_h);
        (
            dot(fa_dir_m, p_h).atan2(along).abs().to_degrees(),
            dot(fa_dir_m, r_h).atan2(along).abs().to_degrees(),
        )
    };
    let (b0, s0) = check_angles(hand_local);
    if b0 > 55.0 || s0 > 21.0 {
        // Neutral aligned wrist rotation (finger_dir aligned with forearm axis, palm kept closest to desired).
        let desired_palm_m = unit(rotate(desired_wrist_rot_m, rig.palm_normal), [0.0, 1.0, 0.0]);
        let neutral_w = rig.wrist_rot_for_basis(fa_dir_m, desired_palm_m);
        let neutral_loc = q_mul(invert(fa_world_rot_final), neutral_w);
        let mut lo = 0.0_f32;
        let mut hi = 1.0_f32;
        for _ in 0..10 {
            let mid = 0.5 * (lo + hi);
            let cand = rendom_core::math::slerp(neutral_loc, hand_local, mid);
            let (bm, sm) = check_angles(cand);
            if bm <= 55.0 && sm <= 21.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        hand_local = rendom_core::math::slerp(neutral_loc, hand_local, lo);
    }
    let hand_world_m = mul_d(
        &fa_world_mat,
        &trs_to_mat4d(ha_node.translation, hand_local, ha_node.scale),
    );
    (fa_local_final, hand_local, hand_world_m)
}

fn quat_from_basis(bx: Vec3, by: Vec3, bz: Vec3) -> Turn {
    let x = unit(bx, [1.0, 0.0, 0.0]);
    let z = unit(cross(x, by), [0.0, 0.0, 1.0]);
    let y = unit(cross(z, x), [0.0, 1.0, 0.0]);
    let m: BoneMatrix = [
        [x[0], y[0], z[0], 0.0],
        [x[1], y[1], z[1], 0.0],
        [x[2], y[2], z[2], 0.0],
    ];
    let _ = bz;
    bone_rotation(&m)
}

fn mat4_pos(m: &Mat4d) -> Vec3 {
    [m[3][0] as f32, m[3][1] as f32, m[3][2] as f32]
}

fn mat4_rot(m: &Mat4d) -> Turn {
    decompose_mat4d(m).1
}

fn mat4_point(m: &Mat4d, p: Vec3) -> Vec3 {
    [
        (m[3][0] + m[0][0] * p[0] as f64 + m[1][0] * p[1] as f64 + m[2][0] * p[2] as f64) as f32,
        (m[3][1] + m[0][1] * p[0] as f64 + m[1][1] * p[1] as f64 + m[2][1] * p[2] as f64) as f32,
        (m[3][2] + m[0][2] * p[0] as f64 + m[1][2] * p[1] as f64 + m[2][2] * p[2] as f64) as f32,
    ]
}

fn side_matches(name: &str, side: Side) -> bool {
    let low = name.to_ascii_lowercase();
    match side {
        Side::Left => {
            low.ends_with("_l")
                || low.ends_with(".l")
                || low.contains("left")
                || low.starts_with("l_")
                || low.contains("_l_")
        }
        Side::Right => {
            low.ends_with("_r")
                || low.ends_with(".r")
                || low.contains("right")
                || low.starts_with("r_")
                || low.contains("_r_")
        }
    }
}

fn is_descendant(skeleton: &Skeleton, node: u32, ancestor: u32) -> bool {
    let mut cur = skeleton.nodes.get(node as usize).and_then(|n| n.parent);
    while let Some(p) = cur {
        if p == ancestor {
            return true;
        }
        cur = skeleton.nodes.get(p as usize).and_then(|n| n.parent);
    }
    false
}

impl HandRig {
    /// Discovers arm, wrist, canonical hand axes, and finger chains on any rigged humanoid skeleton.
    pub fn discover(skeleton: &Skeleton, side: Side) -> Result<Self, Error> {
        let (_, rest_worlds) = skeleton.eval_locals_and_worlds_with_ik(None, 0.0, true, &[]);
        // Locate hand / wrist node matching side that has at least 2 ancestors (forearm -> upper_arm).
        let hand = skeleton
            .nodes
            .iter()
            .enumerate()
            .find(|(idx, n)| {
                let low = n.name.to_ascii_lowercase();
                (low.contains("hand") || low.contains("wrist"))
                    && !low.contains("thumb")
                    && !low.contains("finger")
                    && side_matches(&n.name, side)
                    && skeleton.nodes[*idx]
                        .parent
                        .and_then(|f| skeleton.nodes.get(f as usize)?.parent)
                        .is_some()
            })
            .map(|(i, _)| i as u32)
            .ok_or_else(|| {
                Error::new(
                    Failure::Refused,
                    "hold.no_hand",
                    format!(
                        "no {:?} hand bone found on skeleton",
                        side
                    ),
                    "use a rigged figure with hand_L / hand_R (or wrist_L / wrist_R) bones",
                )
            })?;

        let forearm = skeleton.nodes[hand as usize].parent.unwrap();
        let upper_arm = skeleton.nodes[forearm as usize].parent.unwrap();
        // Discover optional clavicle, chest, and spine ancestors so the body can lean naturally
        // when a target approaches or exceeds arm reach.
        let mut clavicle = None;
        let mut chest = None;
        let mut spine = None;
        let mut anc = skeleton.nodes[upper_arm as usize].parent;
        while let Some(ni) = anc {
            let low = skeleton.nodes[ni as usize].name.to_ascii_lowercase();
            if clavicle.is_none() && (low.contains("clavicle") || low.contains("shoulder")) {
                clavicle = Some(ni);
            } else if chest.is_none() && (low.contains("chest") || low.contains("upper_spine") || low.contains("spine2") || low.contains("spine_2")) {
                chest = Some(ni);
            } else if spine.is_none() && low.contains("spine") {
                spine = Some(ni);
            }
            anc = skeleton.nodes[ni as usize].parent;
        }
        let p_ua = mat4_pos(&rest_worlds[upper_arm as usize]);
        let p_fa = mat4_pos(&rest_worlds[forearm as usize]);
        let p_ha = mat4_pos(&rest_worlds[hand as usize]);
        let upper_arm_len = len3(sub(p_fa, p_ua)).max(0.05);
        let forearm_len = len3(sub(p_ha, p_fa)).max(0.05);

        // Collect weighted vertices per node so we can measure real fingertip reach & skin thickness.
        let mut node_verts: Vec<Vec<Vec3>> = vec![Vec::new(); skeleton.nodes.len()];
        for (p, sw) in skeleton.rest_places.iter().zip(&skeleton.weights) {
            for k in 0..4 {
                if sw.weights[k] >= 0.45 {
                    if let Some(j) = skeleton.joints.get(sw.joints[k] as usize) {
                        node_verts[j.node as usize].push(*p);
                    }
                }
            }
        }

        // Discover finger chains descending from `hand`.
        let mut finger_roots: Vec<(FingerId, u32)> = Vec::new();
        for (idx, n) in skeleton.nodes.iter().enumerate() {
            if n.parent != Some(hand) {
                continue;
            }
            let low = n.name.to_ascii_lowercase();
            let fid = if low.contains("thumb") {
                Some(FingerId::Thumb)
            } else if low.contains("index") {
                Some(FingerId::Index)
            } else if low.contains("middle") {
                Some(FingerId::Middle)
            } else if low.contains("ring") {
                Some(FingerId::Ring)
            } else if low.contains("pinky") || low.contains("little") {
                Some(FingerId::Pinky)
            } else {
                None
            };
            if let Some(id) = fid {
                finger_roots.push((id, idx as u32));
            }
        }
        finger_roots.sort_by_key(|(id, _)| *id);

        // Build canonical hand frame from rest bone geometry (works on any rig & bone roll!).
        let hand_rot = mat4_rot(&rest_worlds[hand as usize]);
        let pos_of = |id: FingerId| -> Option<Vec3> {
            finger_roots
                .iter()
                .find(|(f, _)| *f == id)
                .map(|(_, ni)| mat4_pos(&rest_worlds[*ni as usize]))
        };
        let mid_p = pos_of(FingerId::Middle)
            .or_else(|| pos_of(FingerId::Index))
            .unwrap_or_else(|| add(p_ha, scale(unit(sub(p_ha, p_fa), [0.0, 0.0, -1.0]), 0.075)));
        let finger_world = unit(sub(mid_p, p_ha), unit(sub(p_ha, p_fa), [0.0, 0.0, -1.0]));

        let idx_p = pos_of(FingerId::Index);
        let pnk_p = pos_of(FingerId::Pinky).or_else(|| pos_of(FingerId::Ring));
        let raw_radial = match (idx_p, pnk_p) {
            (Some(a), Some(b)) => sub(a, b),
            _ => [0.0, 1.0, 0.0],
        };
        let radial_world = unit(
            sub(raw_radial, scale(finger_world, dot(raw_radial, finger_world))),
            [0.0, 1.0, 0.0],
        );
        // Palm normal: cross(finger_world, radial_world) points outward from palm for Left,
        // and -cross for Right. Verify against thumb_02 position when available!
        let mut palm_world = unit(cross(finger_world, radial_world), [1.0, 0.0, 0.0]);
        if side == Side::Right {
            palm_world = scale(palm_world, -1.0);
        }
        if let Some((_, th_root)) = finger_roots.iter().find(|(f, _)| *f == FingerId::Thumb) {
            // Find thumb child (thumb_02) if present, else thumb_01.
            let th_ref = skeleton
                .nodes
                .iter()
                .enumerate()
                .find(|(_, n)| n.parent == Some(*th_root))
                .map(|(i, _)| i as u32)
                .unwrap_or(*th_root);
            let th_vec = sub(mat4_pos(&rest_worlds[th_ref as usize]), mid_p);
            if dot(th_vec, palm_world) < -0.005 {
                palm_world = scale(palm_world, -1.0);
            }
        }
        let flex_world = unit(cross(finger_world, palm_world), radial_world);

        let finger_dir = unit(rotate_back(hand_rot, finger_world), [0.0, 0.0, -1.0]);
        let radial_dir = unit(rotate_back(hand_rot, radial_world), [1.0, 0.0, 0.0]);
        let palm_normal = unit(rotate_back(hand_rot, palm_world), [0.0, 1.0, 0.0]);

        // Trace each finger chain (up to 3 phalanges) and measure real tip & radius.
        let mut fingers = Vec::new();
        let mut index_reach = 0.155_f32;
        let mut thumb_reach = 0.095_f32;
        for (fid, root_node) in finger_roots {
            let mut chain = vec![root_node];
            while chain.len() < 3 {
                let cur = *chain.last().unwrap();
                let next = skeleton
                    .nodes
                    .iter()
                    .enumerate()
                    .find(|(i, n)| n.parent == Some(cur) && is_descendant(skeleton, *i as u32, hand))
                    .map(|(i, _)| i as u32);
                match next {
                    Some(nxt) => chain.push(nxt),
                    None => break,
                }
            }
            let last_node = *chain.last().unwrap();
            let last_pos = mat4_pos(&rest_worlds[last_node as usize]);
            let last_rot = mat4_rot(&rest_worlds[last_node as usize]);
            let seg_dir_world = if chain.len() >= 2 {
                let prev_pos = mat4_pos(&rest_worlds[chain[chain.len() - 2] as usize]);
                unit(sub(last_pos, prev_pos), finger_world)
            } else {
                finger_world
            };
            let prev_len = if chain.len() >= 2 {
                let prev_pos = mat4_pos(&rest_worlds[chain[chain.len() - 2] as usize]);
                len3(sub(last_pos, prev_pos)).clamp(0.014, 0.045)
            } else {
                0.025
            };
            // Measure actual fingertip extent and finger pad radius from skin weights!
            let verts = &node_verts[last_node as usize];
            let tip_ext = if !verts.is_empty() {
                let max_along = verts
                    .iter()
                    .map(|&v| dot(sub(v, last_pos), seg_dir_world))
                    .fold(0.0_f32, f32::max);
                max_along.clamp(prev_len * 0.55, prev_len * 1.45)
            } else {
                prev_len * 0.85
            };
            let tip_world = add(last_pos, scale(seg_dir_world, tip_ext));
            let tip_local = rotate_back(last_rot, sub(tip_world, last_pos));

            // Estimate phalanx radius perpendicular to bone axis from skin vertices.
            let mut rad_samples = Vec::new();
            for &bn in &chain {
                let bp = mat4_pos(&rest_worlds[bn as usize]);
                for &v in &node_verts[bn as usize] {
                    let rel = sub(v, bp);
                    let along = dot(rel, seg_dir_world);
                    let perp = sub(rel, scale(seg_dir_world, along));
                    let r = len3(perp);
                    if r > 0.002 && r < 0.025 {
                        rad_samples.push(r);
                    }
                }
            }
            let radius = if !rad_samples.is_empty() {
                rad_samples.sort_by(|a, b| a.total_cmp(b));
                rad_samples[rad_samples.len() / 2].clamp(0.0055, 0.0115)
            } else if fid == FingerId::Thumb {
                0.0095
            } else if fid == FingerId::Pinky {
                0.0065
            } else {
                0.0080
            };

            let flex_axes = chain
                .iter()
                .map(|&bn| {
                    let br = mat4_rot(&rest_worlds[bn as usize]);
                    if fid == FingerId::Thumb {
                        // Thumb flexion curls inward toward palm + pinky (-radial_world + palm_world).
                        let th_flex_w = unit(
                            cross(seg_dir_world, add(palm_world, scale(radial_world, -0.65))),
                            flex_world,
                        );
                        unit(rotate_back(br, th_flex_w), [1.0, 0.0, 0.0])
                    } else {
                        unit(rotate_back(br, flex_world), [1.0, 0.0, 0.0])
                    }
                })
                .collect();
            let base_rot = mat4_rot(&rest_worlds[chain[0] as usize]);
            // Mirror `splay_axis` on Left hand so `+opp` / `+splay` moves identically across both sides!
            let splay_world = if side == Side::Left {
                scale(palm_world, -1.0)
            } else {
                palm_world
            };
            let splay_axis = unit(rotate_back(base_rot, splay_world), [0.0, 1.0, 0.0]);

            if fid == FingerId::Index {
                index_reach = len3(sub(tip_world, p_ha)).clamp(0.11, 0.22);
            } else if fid == FingerId::Thumb {
                thumb_reach = len3(sub(tip_world, p_ha)).clamp(0.06, 0.14);
            }

            fingers.push(FingerChain {
                id: fid,
                nodes: chain,
                tip_local,
                radius,
                flex_axes,
                splay_axis,
            });
        }

        let palm_mid_dist = (len3(sub(mid_p, p_ha)) * 0.82).clamp(0.045, 0.095);
        let palm_pad = 0.013_f32;
        let palm_center_local = add(
            scale(finger_dir, palm_mid_dist),
            scale(palm_normal, palm_pad),
        );

        Ok(Self {
            side,
            spine,
            chest,
            clavicle,
            upper_arm,
            forearm,
            hand,
            upper_arm_len,
            forearm_len,
            finger_dir,
            radial_dir,
            palm_normal,
            palm_center_local,
            index_reach,
            thumb_reach,
            palm_pad,
            fingers,
        })
    }

    /// World-space wrist quaternion aligning the hand's `(finger_dir, palm_normal)` with target
    /// world axes `(target_finger, target_palm)`, preserving exact left/right hand chirality!
    pub fn wrist_rot_for_basis(
        &self,
        target_finger: Vec3,
        target_palm: Vec3,
    ) -> Turn {
        let tf = unit(target_finger, [0.0, 1.0, 0.0]);
        let tp = unit(sub(target_palm, scale(tf, dot(target_palm, tf))), [0.0, 0.0, -1.0]);
        let tr = unit(cross(tf, tp), [1.0, 0.0, 0.0]);
        let tp_ortho = unit(cross(tr, tf), tp);

        // Local orthonormal frame of hand: (finger_dir, palm_normal, cross(finger_dir, palm_normal))
        let lf = self.finger_dir;
        let lp = unit(sub(self.palm_normal, scale(lf, dot(self.palm_normal, lf))), [0.0, 1.0, 0.0]);
        let lr = unit(cross(lf, lp), [1.0, 0.0, 0.0]);
        let lp_ortho = unit(cross(lr, lf), lp);

        let q_target = quat_from_basis(tf, tp_ortho, tr);
        let q_local = quat_from_basis(lf, lp_ortho, lr);
        q_mul(q_target, invert(q_local))
    }

    /// World-space palm normal derived from `(finger_dir, radial_dir)` respecting exact L/R chirality:
    /// on Right hand `cross(finger, palm) = +radial` => `palm = cross(radial, finger)`;
    /// on Left hand `cross(finger, palm) = -radial` => `palm = cross(finger, radial)`.
    pub fn palm_from_finger_radial(&self, finger: Vec3, radial: Vec3) -> Vec3 {
        let raw = match self.side {
            Side::Right => cross(radial, finger),
            Side::Left => cross(finger, radial),
        };
        // Check local chirality directly from discovered rest basis so any rig convention matches!
        let local_sign = dot(cross(self.finger_dir, self.palm_normal), self.radial_dir);
        let base = if local_sign >= 0.0 {
            cross(radial, finger)
        } else {
            cross(finger, radial)
        };
        let _ = raw;
        unit(base, [0.0, 1.0, 0.0])
    }

    /// World-space finger direction derived from `(palm_normal, radial_dir)` respecting exact L/R chirality.
    pub fn finger_from_palm_radial(&self, palm: Vec3, radial: Vec3) -> Vec3 {
        let local_sign = dot(cross(self.finger_dir, self.palm_normal), self.radial_dir);
        let base = if local_sign >= 0.0 {
            cross(palm, radial)
        } else {
            cross(radial, palm)
        };
        unit(base, [1.0, 0.0, 0.0])
    }
}

/// Closest point on triangle `(a, b, c)` to point `p`.
fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-12);
        return add(a, scale(ab, v));
    }
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-12);
        return add(a, scale(ac, w));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-12);
        return add(b, scale(sub(c, b), w));
    }
    let denom = 1.0 / (va + vb + vc).max(1e-12);
    let v = vb * denom;
    let w = vc * denom;
    add(a, add(scale(ab, v), scale(ac, w)))
}

impl PropSurface {
    /// Builds a prop surface from an oriented box (automatically treating long narrow rods/ropes
    /// as cylinders when their cross-section is nearly square and elongated >= 3:1).
    pub fn from_box(middle: Vec3, turn: Turn, size: Vec3) -> Self {
        let mut dims = [(0usize, size[0]), (1, size[1]), (2, size[2])];
        dims.sort_by(|a, b| a.1.total_cmp(&b.1));
        let (thin, mid, long) = (dims[0].1, dims[1].1, dims[2].1);
        if thin > 1e-4 && (mid / thin) <= 1.25 && (long / mid.max(1e-4)) >= 3.0 && mid <= 0.12 {
            Self::Cylinder {
                middle,
                turn,
                axis: dims[2].0,
                radius: 0.25 * (thin + mid),
                half_len: 0.5 * long,
            }
        } else {
            Self::Box { middle, turn, size }
        }
    }

    /// Builds a prop surface from a triangle mesh placed in world space.
    pub fn from_mesh(
        mesh: &crate::Mesh,
        middle: Vec3,
        turn: Turn,
        size: Vec3,
    ) -> Self {
        let mm = mesh.middle();
        let ms = mesh.size();
        let mut triangles = Vec::with_capacity(mesh.triangles.len());
        let mut normals = Vec::with_capacity(mesh.triangles.len());
        let mut aabb_min = [f32::INFINITY; 3];
        let mut aabb_max = [f32::NEG_INFINITY; 3];
        let mut signed_vol = 0.0_f64;
        for &[i0, i1, i2] in &mesh.triangles {
            let p0 = mesh_to_world_point(mesh.corners[i0 as usize].place, middle, turn, size, mm, ms);
            let p1 = mesh_to_world_point(mesh.corners[i1 as usize].place, middle, turn, size, mm, ms);
            let p2 = mesh_to_world_point(mesh.corners[i2 as usize].place, middle, turn, size, mm, ms);
            for p in [p0, p1, p2] {
                for a in 0..3 {
                    aabb_min[a] = aabb_min[a].min(p[a]);
                    aabb_max[a] = aabb_max[a].max(p[a]);
                }
            }
            let c = cross(sub(p1, p0), sub(p2, p0));
            signed_vol += f64::from(dot(sub(p0, middle), c));
            let n = unit(c, [0.0, 0.0, 1.0]);
            triangles.push([p0, p1, p2]);
            normals.push(n);
        }
        // Automatically orient outward normals even on meshes authored with inward winding!
        if signed_vol < 0.0 {
            for n in &mut normals {
                *n = scale(*n, -1.0);
            }
        }
        Self::Mesh {
            middle,
            turn,
            size,
            triangles,
            normals,
            aabb_min,
            aabb_max,
        }
    }

    pub fn bounds_frame(&self) -> (Vec3, Turn, Vec3) {
        match *self {
            Self::Box { middle, turn, size } | Self::Mesh { middle, turn, size, .. } => {
                (middle, turn, size)
            }
            Self::Cylinder { middle, turn, axis, radius, half_len } => {
                let mut size = [radius * 2.0; 3];
                size[axis] = half_len * 2.0;
                (middle, turn, size)
            }
        }
    }

    /// Exact signed distance in metres (`< 0` inside prop, `>= 0` outside) and unit outward normal.
    pub fn signed_distance(&self, point: Vec3) -> (f32, Vec3) {
        match self {
            Self::Box { middle, turn, size } => {
                let local = rotate_back(*turn, sub(point, *middle));
                let half = [0.5 * size[0], 0.5 * size[1], 0.5 * size[2]];
                let q = [
                    local[0].abs() - half[0],
                    local[1].abs() - half[1],
                    local[2].abs() - half[2],
                ];
                let max_q = q[0].max(q[1]).max(q[2]);
                if max_q > 0.0 {
                    let out = [q[0].max(0.0), q[1].max(0.0), q[2].max(0.0)];
                    let d = len3(out);
                    let n_loc = unit(
                        [
                            out[0].copysign(local[0]),
                            out[1].copysign(local[1]),
                            out[2].copysign(local[2]),
                        ],
                        [0.0, 0.0, 1.0],
                    );
                    (d, unit(rotate(*turn, n_loc), [0.0, 0.0, 1.0]))
                } else {
                    let (ax, d) = if q[0] >= q[1] && q[0] >= q[2] {
                        (0, q[0])
                    } else if q[1] >= q[2] {
                        (1, q[1])
                    } else {
                        (2, q[2])
                    };
                    let mut n_loc = [0.0; 3];
                    n_loc[ax] = if local[ax] >= 0.0 { 1.0 } else { -1.0 };
                    (d, unit(rotate(*turn, n_loc), [0.0, 0.0, 1.0]))
                }
            }
            Self::Cylinder { middle, turn, axis, radius, half_len } => {
                let local = rotate_back(*turn, sub(point, *middle));
                let a = local[*axis];
                let mut radial = local;
                radial[*axis] = 0.0;
                let r_dist = len3(radial);
                let dr = r_dist - *radius;
                let da = a.abs() - *half_len;
                let max_d = dr.max(da);
                if max_d > 0.0 {
                    let out_r = dr.max(0.0);
                    let out_a = da.max(0.0);
                    let d = (out_r * out_r + out_a * out_a).sqrt();
                    let r_dir = if r_dist > 1e-8 {
                        scale(radial, 1.0 / r_dist)
                    } else {
                        let mut f = [0.0; 3];
                        f[(*axis + 1) % 3] = 1.0;
                        f
                    };
                    let mut n_loc = scale(r_dir, out_r);
                    n_loc[*axis] = out_a.copysign(a);
                    (d, unit(rotate(*turn, n_loc), [0.0, 0.0, 1.0]))
                } else if dr >= da {
                    let r_dir = if r_dist > 1e-8 {
                        scale(radial, 1.0 / r_dist)
                    } else {
                        let mut f = [0.0; 3];
                        f[(*axis + 1) % 3] = 1.0;
                        f
                    };
                    (dr, unit(rotate(*turn, r_dir), [0.0, 0.0, 1.0]))
                } else {
                    let mut n_loc = [0.0; 3];
                    n_loc[*axis] = if a >= 0.0 { 1.0 } else { -1.0 };
                    (da, unit(rotate(*turn, n_loc), [0.0, 0.0, 1.0]))
                }
            }
            Self::Mesh { middle, turn, size, triangles, normals, .. } => {
                if triangles.is_empty() {
                    return Self::Box { middle: *middle, turn: *turn, size: *size }
                        .signed_distance(point);
                }
                let mut best_d2 = f32::INFINITY;
                let mut best_p = *middle;
                let mut best_n = [0.0, 0.0, 1.0];
                let mut avg_n = [0.0; 3];
                for (tri, &n) in triangles.iter().zip(normals) {
                    let cp = closest_point_on_triangle(point, tri[0], tri[1], tri[2]);
                    let d_vec = sub(point, cp);
                    let d2 = dot(d_vec, d_vec);
                    if d2 < best_d2 - 1e-10 {
                        best_d2 = d2;
                        best_p = cp;
                        best_n = n;
                        avg_n = n;
                    } else if (d2 - best_d2).abs() <= 1e-8 {
                        avg_n = add(avg_n, n);
                    }
                }
                let n_out = unit(avg_n, best_n);
                let delta = sub(point, best_p);
                let dist = best_d2.sqrt();
                let sign = if dot(delta, n_out) < 0.0 { -1.0 } else { 1.0 };
                (sign * dist, n_out)
            }
        }
    }

    /// Resolves a named anchor (`edge_left`, `top`, `handle`, `nearest`, ...) or explicit `[x,y,z]`
    /// point into a world-space [`GraspAnchor`].
    pub fn resolve_anchor(
        &self,
        at: &str,
        dir_override: Option<Vec3>,
        grip: Grip,
        hand_side_hint: Vec3,
    ) -> Result<GraspAnchor, Error> {
        let (middle, turn, size) = self.bounds_frame();
        let half = [0.5 * size[0], 0.5 * size[1], 0.5 * size[2]];
        let thin_axis = if size[0] <= size[1] && size[0] <= size[2] {
            0
        } else if size[1] <= size[2] {
            1
        } else {
            2
        };
        let long_axis = if size[0] >= size[1] && size[0] >= size[2] {
            0
        } else if size[1] >= size[2] {
            1
        } else {
            2
        };
        let e = |ax: usize, s: f32| -> Vec3 {
            let mut v = [0.0; 3];
            v[ax] = s;
            v
        };

        let key = at.trim().to_ascii_lowercase();
        let (loc_pt, loc_norm, loc_app, thk, span) = if key.starts_with('[') && key.ends_with(']') {
            let vals: Vec<f32> = key[1..key.len() - 1]
                .split(',')
                .map(|s| s.trim().parse::<f32>())
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| {
                    Error::new(
                        Failure::Usage,
                        "hold.bad_at",
                        format!("cannot parse --at {at:?}"),
                        "use a named site (edge_left, top, handle, nearest) or [x,y,z]",
                    )
                })?;
            if vals.len() != 3 || vals.iter().any(|v| !v.is_finite()) {
                return Err(Error::new(
                    Failure::Usage,
                    "hold.bad_at",
                    format!("--at {at:?} needs 3 finite numbers"),
                    "example: --at [0,0,0.2]",
                ));
            }
            let lp = [vals[0], vals[1], vals[2]];
            let wp = add(middle, rotate(turn, lp));
            let (_, wn) = self.signed_distance(wp);
            let ln = unit(rotate_back(turn, wn), e(thin_axis, 1.0));
            let (ln_out, la_out, thk_out) = match grip {
                Grip::Flat => {
                    let la = unit(sub(e(long_axis, 1.0), scale(ln, dot(e(long_axis, 1.0), ln))), [0.0, 1.0, 0.0]);
                    (ln, la, size[thin_axis])
                }
                Grip::Fist | Grip::Pen => {
                    // For a bar/rope/cylinder/cup/ball, approach MUST be perpendicular to the
                    // long axis (from hand side toward the shaft), so fingers wrap around the bar!
                    let h_loc = rotate_back(turn, sub(hand_side_hint, middle));
                    let mut to_hand = sub(h_loc, lp);
                    to_hand[long_axis] = 0.0;
                    let approach = unit(scale(to_hand, -1.0), e((long_axis + 1) % 3, 1.0));
                    let axis_v = e(long_axis, 1.0);
                    let normal = unit(cross(approach, axis_v), e((long_axis + 2) % 3, 1.0));
                    let diam = 0.5 * (size[(long_axis + 1) % 3] + size[(long_axis + 2) % 3]);
                    (normal, approach, diam)
                }
                Grip::Pinch => {
                    let la = unit(
                        sub(scale(lp, -1.0), scale(ln, dot(scale(lp, -1.0), ln))),
                        unit(cross(ln, e(long_axis, 1.0)), [1.0, 0.0, 0.0]),
                    );
                    (ln, la, size[thin_axis])
                }
            };
            (lp, ln_out, la_out, thk_out, size[long_axis])
        } else {
            match key.as_str() {
                "edge_left" | "left" => {
                    let n_ax = if thin_axis == 0 { 1 } else { thin_axis };
                    let t_ax = 3 - n_ax; // remaining axis
                    ([-half[0], 0.0, 0.0], e(n_ax, -1.0), [1.0, 0.0, 0.0], size[n_ax], size[t_ax])
                }
                "edge_right" | "right" => {
                    let n_ax = if thin_axis == 0 { 1 } else { thin_axis };
                    let t_ax = 3 - n_ax;
                    ([half[0], 0.0, 0.0], e(n_ax, -1.0), [-1.0, 0.0, 0.0], size[n_ax], size[t_ax])
                }
                "edge_top" => {
                    let n_ax = if thin_axis == 2 { 1 } else { thin_axis };
                    let t_ax = 3 - 2 - n_ax;
                    ([0.0, 0.0, half[2]], e(n_ax, -1.0), [0.0, 0.0, -1.0], size[n_ax], size[t_ax])
                }
                "edge_bottom" | "bottom" => {
                    let n_ax = if thin_axis == 2 { 1 } else { thin_axis };
                    let t_ax = 3 - 2 - n_ax;
                    ([0.0, 0.0, -half[2]], e(n_ax, -1.0), [0.0, 0.0, 1.0], size[n_ax], size[t_ax])
                }
                "edge_front" | "front" => {
                    let n_ax = if thin_axis == 1 { 2 } else { thin_axis };
                    let t_ax = 3 - 1 - n_ax;
                    ([0.0, -half[1], 0.0], e(n_ax, 1.0), [0.0, 1.0, 0.0], size[n_ax], size[t_ax])
                }
                "edge_back" | "back" => {
                    let n_ax = if thin_axis == 1 { 2 } else { thin_axis };
                    let t_ax = 3 - 1 - n_ax;
                    ([0.0, half[1], 0.0], e(n_ax, 1.0), [0.0, -1.0, 0.0], size[n_ax], size[t_ax])
                }
                "top" => {
                    let fwd = if size[1] >= size[0] { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
                    ([0.0, 0.0, half[2]], [0.0, 0.0, 1.0], fwd, size[2], size[0].max(size[1]))
                }
                "handle" | "center" | "centre" | "shaft" => {
                    let h_loc = rotate_back(turn, sub(hand_side_hint, middle));
                    let mut to_hand = h_loc;
                    to_hand[long_axis] = 0.0;
                    let approach = unit(scale(to_hand, -1.0), e((long_axis + 1) % 3, 1.0));
                    let normal = unit(cross(approach, e(long_axis, 1.0)), e((long_axis + 2) % 3, 1.0));
                    let diam = 0.5 * (size[(long_axis + 1) % 3] + size[(long_axis + 2) % 3]);
                    ([0.0, 0.0, 0.0], normal, approach, diam, size[long_axis])
                }
                "nearest" | "auto" | "" => {
                    match grip {
                        Grip::Flat => {
                            let fwd = if size[1] >= size[0] { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
                            ([0.0, 0.0, half[2]], [0.0, 0.0, 1.0], fwd, size[2], size[0].max(size[1]))
                        }
                        Grip::Fist | Grip::Pen => {
                            let h_loc = rotate_back(turn, sub(hand_side_hint, middle));
                            let diam = 0.5 * (size[(long_axis + 1) % 3] + size[(long_axis + 2) % 3]);
                            let mut pt = [0.0; 3];
                            // Only slide along `long_axis` for genuinely elongated bars/ropes/sticks;
                            // compact balls and cups are grasped squarely around their true center!
                            if size[long_axis] > 1.35 * diam {
                                pt[long_axis] = h_loc[long_axis].clamp(-half[long_axis] * 0.7, half[long_axis] * 0.7);
                            }
                            let mut to_hand = h_loc;
                            to_hand[long_axis] = 0.0;
                            let approach = unit(scale(to_hand, -1.0), e((long_axis + 1) % 3, 1.0));
                            let normal = unit(cross(approach, e(long_axis, 1.0)), e((long_axis + 2) % 3, 1.0));
                            (pt, normal, approach, diam, size[long_axis])
                        }
                        Grip::Pinch => {
                            // Prefer the nearest horizontal edge (left/right/front/back) over the
                            // bottom edge when grasping an upright plate or coin so the wrist stays natural!
                            let h_loc = rotate_back(turn, sub(hand_side_hint, middle));
                            let other_axes: [usize; 2] = match thin_axis {
                                0 => [1, 2],
                                1 => [0, 2],
                                _ => [0, 1],
                            };
                            let score_ax = |ax: usize| -> f32 {
                                let ratio = h_loc[ax].abs() / half[ax].max(1e-4);
                                // Slight preference for horizontal side edges (X/Y) over vertical Z
                                if ax == 2 { ratio * 0.45 } else { ratio }
                            };
                            let pick = if score_ax(other_axes[0]) >= score_ax(other_axes[1]) {
                                other_axes[0]
                            } else {
                                other_axes[1]
                            };
                            let sgn = if h_loc[pick] >= 0.0 { 1.0 } else { -1.0 };
                            let mut pt = [0.0; 3];
                            pt[pick] = sgn * half[pick];
                            let app = e(pick, -sgn);
                            let n_loc = e(thin_axis, -1.0);
                            let t_ax = 3 - thin_axis - pick;
                            (pt, n_loc, app, size[thin_axis], size[t_ax])
                        }
                    }
                }
                _ => {
                    return Err(Error::new(
                        Failure::Usage,
                        "hold.unknown_at",
                        format!("unknown grasp site {at:?}"),
                        "use edge_left, edge_right, edge_top, edge_bottom, edge_front, edge_back, top, handle, nearest, or [x,y,z]",
                    ));
                }
            }
        };

        let mut world_pt = add(middle, rotate(turn, loc_pt));
        let mut world_norm = unit(rotate(turn, loc_norm), [0.0, 0.0, 1.0]);
        let mut world_app = unit(rotate(turn, loc_app), [1.0, 0.0, 0.0]);
        if let Some(d) = dir_override {
            let wd = unit(rotate(turn, d), world_app);
            if grip == Grip::Flat {
                world_norm = wd;
                world_app = unit(sub(world_app, scale(world_norm, dot(world_app, world_norm))), [0.0, 1.0, 0.0]);
            } else {
                world_app = wd;
                world_norm = unit(sub(world_norm, scale(world_app, dot(world_norm, world_app))), [0.0, 0.0, 1.0]);
            }
        }
        // For Mesh surfaces on edge/top sites, project point cleanly onto the true mesh surface
        // along approach (for pinch) or normal (for flat) so curved/beveled props are exact.
        if matches!(self, Self::Mesh { .. }) && grip == Grip::Flat {
            let (sd, sn) = self.signed_distance(world_pt);
            if sd.abs() < 0.05 {
                world_pt = sub(world_pt, scale(sn, sd));
                world_norm = sn;
            }
        }
        // Orient `tangent` so thumb/radial naturally points UP (+Z) when grasping a vertical edge/rope/cup!
        let mut world_tan = unit(cross(world_norm, world_app), [0.0, 0.0, 1.0]);
        if world_tan[2] < -0.15 {
            world_tan = scale(world_tan, -1.0);
        }
        let world_norm = unit(cross(world_app, world_tan), world_norm);

        Ok(GraspAnchor {
            point: world_pt,
            normal: world_norm,
            approach: world_app,
            tangent: world_tan,
            thickness: thk.max(0.002),
            span: span.max(0.01),
        })
    }
}

/// Computes the target wrist world position and orientation for a given grip and anchor.
pub fn wrist_target_for_grip(
    rig: &HandRig,
    grip: Grip,
    anchor: &GraspAnchor,
    actor_scale: f32,
) -> (Vec3, Turn) {
    let sc = actor_scale;
    match grip {
        Grip::Fist => {
            // Palm-centered wrap around `anchor.tangent`: the prop's center line sits squarely
            // in the palm/proximal-finger cradle, fingers wrap around the far side, and thumb
            // closes on the opposite side.
            let r_dir = anchor.tangent;
            let p_dir = anchor.approach;
            let f_dir = rig.finger_from_palm_radial(p_dir, r_dir);
            let wrist_rot = rig.wrist_rot_for_basis(f_dir, p_dir);
            let bar_r = (0.5 * anchor.thickness).clamp(0.006, 0.058);
            let extra_clear = if anchor.thickness > 0.085 { 0.002 } else { 0.005 };
            // Sit the prop center line right in front of the palm crease so the palm flesh
            // contacts the near face while the MCP knuckles stay clear of the surface.
            let shift_center = if anchor.thickness > 0.075 { 0.010 * sc } else { 0.004 * sc };
            let palm_target = sub(
                sub(anchor.point, scale(anchor.approach, bar_r + extra_clear)),
                scale(f_dir, shift_center),
            );
            let palm_off = scale(rotate(wrist_rot, rig.palm_center_local), sc);
            let wrist_world = sub(palm_target, palm_off);
            (wrist_world, wrist_rot)
        }
        Grip::Pinch => {
            // Opposing-face pinch derived purely from prop span & thickness:
            // - Small thin disc/coin (`span < 55 mm`): tip-to-tip pad opposition where thumb pad
            //   presses the `-palm` broad face and arched index pad opposes on the `+palm` broad face.
            // - Wide plate/book (`span >= 55 mm`): broad-face pinch where the edge enters the
            //   thumb-index web (`~20 mm` thumb overlap), thumb pad presses `+palm` face and
            //   gently arched index+middle pads oppose squarely on the `-palm` face!
            let f_dir = anchor.approach;
            let r_dir = unit(
                sub(anchor.tangent, scale(f_dir, dot(anchor.tangent, f_dir))),
                anchor.tangent,
            );
            let p_dir = rig.palm_from_finger_radial(f_dir, r_dir);
            let wrist_rot = rig.wrist_rot_for_basis(f_dir, p_dir);
            let half_thk = 0.5 * anchor.thickness;
            let is_small = anchor.span < 0.055;
            let overlap = if is_small {
                (0.48 * anchor.span).clamp(0.010, 0.018)
            } else {
                (0.18 * anchor.span).clamp(0.018, 0.023)
            };
            let in_plane = unit(
                sub(anchor.approach, scale(anchor.normal, dot(anchor.approach, anchor.normal))),
                anchor.approach,
            );
            let pinch_center = add(anchor.point, scale(in_plane, overlap));
            let back_off = if is_small {
                (rig.thumb_reach * 0.82 * sc).clamp(0.064, 0.095)
            } else {
                (rig.thumb_reach * 0.94 * sc).clamp(0.072, 0.108)
            };
            let palm_off = if is_small {
                (0.036 * sc + half_thk).clamp(0.030, 0.056)
            } else {
                (0.023 * sc + half_thk).clamp(0.019, 0.055)
            };
            let rad_off = if is_small { 0.025 * sc } else { 0.028 * sc };
            let wrist_world = sub(
                sub(
                    sub(pinch_center, scale(f_dir, back_off)),
                    scale(p_dir, palm_off),
                ),
                scale(r_dir, rad_off),
            );
            (wrist_world, wrist_rot)
        }
        Grip::Flat => {
            // Palm, thenar pad, AND finger pads rest directly on the surface (zero floating palm
            // and zero sinking of the thumb base into the armrest!).
            let f_dir = anchor.approach;
            let p_dir = scale(anchor.normal, -1.0);
            let wrist_rot = rig.wrist_rot_for_basis(f_dir, p_dir);
            let palm_target = add(anchor.point, scale(anchor.normal, 0.0105 * sc));
            let palm_off = scale(rotate(wrist_rot, rig.palm_center_local), sc);
            let wrist_world = sub(palm_target, palm_off);
            (wrist_world, wrist_rot)
        }
        Grip::Pen => {
            // Tripod grasp: fingers point along shaft + slightly inward, palm faces inward/down.
            let f_dir = unit(add(scale(anchor.approach, 0.80), scale(anchor.tangent, 0.60)), anchor.approach);
            let p_dir = unit(sub(scale(anchor.normal, -0.75), scale(anchor.approach, 0.40)), scale(anchor.normal, -1.0));
            let wrist_rot = rig.wrist_rot_for_basis(f_dir, p_dir);
            let back_off = (rig.index_reach * 0.68 * sc).clamp(0.070, 0.130);
            let up_off = (0.5 * anchor.thickness + 0.024 * sc).clamp(0.018, 0.050);
            let wrist_world = add(
                sub(anchor.point, scale(anchor.approach, back_off)),
                scale(anchor.normal, up_off),
            );
            (wrist_world, wrist_rot)
        }
    }
}

/// Evaluates world transforms for one finger chain given local rotations on each bone in `chain.nodes`.
fn eval_finger_chain_world(
    skeleton: &Skeleton,
    hand_world_mesh: &Mat4d,
    chain: &FingerChain,
    rots: &[Turn],
    space: &ActorSpace,
) -> (Vec<Vec3>, Vec<Vec3>) {
    let mut cur = *hand_world_mesh;
    let mut joints_w = Vec::with_capacity(chain.nodes.len() + 1);
    let mut samples_w = Vec::with_capacity(chain.nodes.len() * 3);
    for (k, &ni) in chain.nodes.iter().enumerate() {
        let nd = &skeleton.nodes[ni as usize];
        let loc = trs_to_mat4d(nd.translation, rots[k], nd.scale);
        cur = mul_d(&cur, &loc);
        let jp = space.mesh_to_world(mat4_pos(&cur));
        joints_w.push(jp);
    }
    let tip_m = mat4_point(&cur, chain.tip_local);
    let tip_w = space.mesh_to_world(tip_m);
    joints_w.push(tip_w);
    for seg in joints_w.windows(2) {
        samples_w.push(add(scale(seg[0], 0.70), scale(seg[1], 0.30)));
        samples_w.push(add(scale(seg[0], 0.35), scale(seg[1], 0.65)));
        samples_w.push(seg[1]);
    }
    (joints_w, samples_w)
}

/// Minimum clearance `(signed_distance - pad_radius)` across a single phalanx segment `bone_k`.
fn finger_seg_clearance(
    samples_w: &[Vec3],
    bone_k: usize,
    pad_r: f32,
    surface: &PropSurface,
) -> f32 {
    let start = (bone_k * 3).min(samples_w.len());
    let end = ((bone_k + 1) * 3).min(samples_w.len());
    let mut min_c = f32::INFINITY;
    for &p in &samples_w[start..end] {
        let (sd, _) = surface.signed_distance(p);
        min_c = min_c.min(sd - pad_r);
    }
    min_c
}

/// Minimum clearance `(signed_distance - pad_radius)` across phalanx samples starting at `from_bone`.
fn finger_min_clearance(
    samples_w: &[Vec3],
    from_bone: usize,
    pad_r: f32,
    surface: &PropSurface,
) -> f32 {
    let start = (from_bone * 3).min(samples_w.len());
    let mut min_c = f32::INFINITY;
    for &p in &samples_w[start..] {
        let (sd, _) = surface.signed_distance(p);
        min_c = min_c.min(sd - pad_r);
    }
    min_c
}

/// Solves local wrist + finger rotations for exact real-surface contact at a single frame, given
/// the already IK-solved `locals` and `worlds` of the actor (so `forearm` world transform is exact).
pub fn solve_hand_pose(
    skeleton: &Skeleton,
    rig: &HandRig,
    grip: Grip,
    anchor: &GraspAnchor,
    surface: &PropSurface,
    space: &ActorSpace,
    ik_worlds: &[Mat4d],
    open_amount: f32,
) -> SolvedHandFrame {
    let sc = space.uniform_scale();
    let (wrist_world, desired_wrist_rot_w) = wrist_target_for_grip(rig, grip, anchor, sc);
    // Split desired hand orientation into forearm pronation/supination twist FIRST,
    // then anatomically clamped wrist bend (<= 58 deg) & sideways deviation (<= 23 deg)!
    let desired_wrist_rot_m = q_mul(invert(space.turn), desired_wrist_rot_w);
    let (forearm_local_rot, hand_local_rot, hand_world_m) =
        split_forearm_twist_and_clamp_wrist(skeleton, rig, ik_worlds, desired_wrist_rot_m);
    let actual_wrist_rot_w = q_mul(space.turn, mat4_rot(&hand_world_m));

    let mut local_rotations = Vec::with_capacity(2 + rig.fingers.len() * 3);
    local_rotations.push((rig.forearm, forearm_local_rot));
    local_rotations.push((rig.hand, hand_local_rot));

    let open = open_amount.clamp(0.0, 1.0);
    let is_small_prop = anchor.span < 0.055;
    let is_large_round = grip == Grip::Fist && anchor.thickness > 0.078;
    let mut max_pen_mm = 0.0_f32;
    let mut best_gap_mm = f32::INFINITY;

    for chain in &rig.fingers {
        let rest_rots: Vec<Turn> = chain
            .nodes
            .iter()
            .map(|&ni| skeleton.nodes[ni as usize].rotation)
            .collect();
        let pad_r = chain.radius * sc;
        let splay_deg: f32 = if is_large_round {
            // Spread fingers wide over more than half of a large ball/cup!
            match chain.id {
                FingerId::Index => 18.0,
                FingerId::Middle => 6.0,
                FingerId::Ring => -6.0,
                FingerId::Pinky => -18.0,
                FingerId::Thumb => 0.0,
            }
        } else {
            match (grip, chain.id) {
                (Grip::Flat, FingerId::Index) => 5.0,
                (Grip::Flat, FingerId::Ring) => -4.0,
                (Grip::Flat, FingerId::Pinky) => -8.0,
                (Grip::Pinch, FingerId::Index) => 3.0,
                (Grip::Pinch, FingerId::Pinky) => -6.0,
                _ => 0.0,
            }
        };
        let build_rots = |angles_deg: &[f32], extra_oppose_deg: f32| -> Vec<Turn> {
            chain
                .nodes
                .iter()
                .enumerate()
                .map(|(k, _)| {
                    let mut q = rest_rots[k];
                    if k == 0 {
                        let sp = if chain.id == FingerId::Thumb {
                            extra_oppose_deg
                        } else {
                            splay_deg
                        };
                        if sp.abs() > 1e-3 {
                            q = q_mul(q, q_axis_angle(chain.splay_axis, sp.to_radians()));
                        }
                    }
                    let ang = angles_deg.get(k).copied().unwrap_or(0.0);
                    q_mul(q, q_axis_angle(chain.flex_axes[k], ang.to_radians()))
                })
                .collect()
        };

        let n_b = chain.nodes.len();
        let mut solved_angles = vec![0.0_f32; n_b];
        let mut solved_oppose = 0.0_f32;

        if chain.id == FingerId::Thumb {
            // Compute actual world hand axes after wrist clamp so thumb always opposes
            // onto the exact opposite face/side of the prop!
            let hand_palm_w = unit(rotate(actual_wrist_rot_w, rig.palm_normal), anchor.normal);
            let hand_rad_w = unit(rotate(actual_wrist_rot_w, rig.radial_dir), anchor.tangent);
            let hand_fin_w = unit(rotate(actual_wrist_rot_w, rig.finger_dir), anchor.approach);
            let overlap = if is_small_prop {
                (0.48 * anchor.span).clamp(0.008, 0.018)
            } else {
                (0.18 * anchor.span).clamp(0.016, 0.022)
            };
            let in_plane = unit(
                sub(anchor.approach, scale(anchor.normal, dot(anchor.approach, anchor.normal))),
                anchor.approach,
            );
            let face_n = if dot(hand_palm_w, anchor.normal) >= 0.0 {
                anchor.normal
            } else {
                scale(anchor.normal, -1.0)
            };
            // On small discs/coins, thumb opposes from `-face_n` and arched index opposes on `+face_n`;
            // on wide plates/books, thumb sits on `+face_n` and straighter index+middle sit on `-face_n`!
            let thumb_side = if is_small_prop { -1.0_f32 } else { 1.0_f32 };
            let opp_target = match grip {
                Grip::Pinch => add(
                    add(anchor.point, scale(in_plane, overlap)),
                    scale(face_n, thumb_side * (0.5 * anchor.thickness + pad_r + 0.0005)),
                ),
                Grip::Fist => {
                    // Wrap thumb onto the OPPOSITE side of the cylinder/ball from the 4 fingers!
                    let r = 0.5 * anchor.thickness + pad_r + 0.001;
                    if is_large_round {
                        // On a large sphere/cup, oppose the thumb on the `-fin / +rad` side
                        // across the ball from the curled fingers (`+fin / -rad`) so
                        // fingers + thumb truly span more than half of the ball!
                        add(
                            anchor.point,
                            add(
                                scale(hand_fin_w, -r * 0.78),
                                add(scale(hand_rad_w, r * 0.60), scale(hand_palm_w, r * 0.12)),
                            ),
                        )
                    } else {
                        add(
                            anchor.point,
                            add(
                                scale(hand_fin_w, -r * 0.65),
                                add(scale(hand_palm_w, r * 0.60), scale(hand_rad_w, 0.016 * sc)),
                            ),
                        )
                    }
                }
                Grip::Flat => add(
                    anchor.point,
                    add(scale(anchor.normal, pad_r + 0.001), scale(hand_rad_w, 0.048 * sc)),
                ),
                Grip::Pen => add(
                    anchor.point,
                    scale(hand_palm_w, 0.5 * anchor.thickness + pad_r + 0.001),
                ),
            };
            // Strictly anatomical thumb range: CMC abduction/opposition up to 64 deg for thick
            // props (books/balls) with natural distal curl so thumb pad presses cleanly on the
            // opposing broad face!
            let (opp_lo, opp_hi): (f32, f32) = match grip {
                Grip::Flat => (-28.0, 28.0),
                _ => (-25.0, 48.0),
            };
            let (c0_lo, c0_hi): (f32, f32) = match grip {
                Grip::Flat => (-38.0, 14.0),
                _ => (-5.0, 68.0),
            };
            let (cd_lo, cd_hi): (f32, f32) = match grip {
                Grip::Flat => (-20.0, 12.0),
                Grip::Pinch => (-34.0, 42.0),
                _ => (-10.0, 46.0),
            };
            let want_thumb_n = scale(face_n, thumb_side);
            let min_clear_thumb = if grip == Grip::Fist { 0.0032 } else { 0.0005 };
            let eval_thumb_cost = |angs: &[f32], opp: f32| -> f32 {
                let rots = build_rots(angs, opp);
                let (jw, sw) = eval_finger_chain_world(skeleton, &hand_world_m, chain, &rots, space);
                let tip = *jw.last().unwrap();
                let min_c = finger_min_clearance(&sw, 0, pad_r, surface);
                let (tip_sd, tip_n) = surface.signed_distance(tip);
                let tip_gap = (tip_sd - pad_r).abs();
                let pen_cost = if min_c < min_clear_thumb { (min_clear_thumb - min_c) * 260.0 } else { 0.0 };
                let wrong_face = if grip == Grip::Pinch && dot(tip_n, want_thumb_n) < 0.65 {
                    0.15
                } else {
                    0.0
                };
                len3(sub(tip, opp_target)) + 1.5 * tip_gap + pen_cost + wrong_face
            };
            let mut best_score = f32::INFINITY;
            for oi in 0..=8 {
                let opp = opp_lo + (opp_hi - opp_lo) * (oi as f32 / 8.0);
                for c0i in 0..=8 {
                    let c0 = c0_lo + (c0_hi - c0_lo) * (c0i as f32 / 8.0);
                    for cdi in 0..=6 {
                        let cd = cd_lo + (cd_hi - cd_lo) * (cdi as f32 / 6.0);
                        let angs = match n_b {
                            1 => vec![c0],
                            2 => vec![c0, cd],
                            _ => vec![c0, cd, cd * 0.72],
                        };
                        let score = eval_thumb_cost(&angs, opp);
                        if score < best_score {
                            best_score = score;
                            solved_angles = angs;
                            solved_oppose = opp;
                        }
                    }
                }
            }
            // Direction-agnostic coordinate refinement on `(opp, angles)` so the thumb pad
            // settles squarely on `opp_target` with 0 mm penetration regardless of which side of
            // the prop the thumb approaches from!
            let mut cur_cost = best_score;
            for &step in &[8.0_f32, 4.0, 2.0, 1.0, 0.5] {
                for &dir in &[-1.0_f32, 1.0] {
                    let cand_opp = (solved_oppose + dir * step).clamp(opp_lo - 10.0, opp_hi + 10.0);
                    let c = eval_thumb_cost(&solved_angles, cand_opp);
                    if c < cur_cost {
                        cur_cost = c;
                        solved_oppose = cand_opp;
                    }
                }
                for k in 0..n_b {
                    let (lo_k, hi_k) = if k == 0 {
                        (c0_lo - 8.0, c0_hi + 10.0)
                    } else {
                        (cd_lo - 12.0, cd_hi + 18.0)
                    };
                    for &dir in &[-1.0_f32, 1.0] {
                        let mut cand = solved_angles.clone();
                        cand[k] = (cand[k] + dir * step).clamp(lo_k, hi_k);
                        let c = eval_thumb_cost(&cand, solved_oppose);
                        if c < cur_cost {
                            cur_cost = c;
                            solved_angles = cand;
                        }
                    }
                }
            }
        } else {
            // Four fingers: index, middle, ring, pinky!
            let cascade = match chain.id {
                FingerId::Index => 0.0,
                FingerId::Middle => 4.0,
                FingerId::Ring => 8.0,
                FingerId::Pinky => 12.0,
                FingerId::Thumb => 0.0,
            };
            match grip {
                Grip::Fist => {
                    // Sequentially close MCP -> PIP -> DIP phalanx-by-phalanx so large balls and
                    // cups wrap past the equator onto the far hemisphere instead of stopping
                    // straight when the fingertip first touches!
                    let max_caps = [76.0 + cascade * 0.4, 96.0 + cascade * 0.3, 68.0];
                    let clear_target = if is_large_round { 0.0008 } else { 0.0018 };
                    for k in 0..n_b {
                        let mut lo = if k == 0 { -28.0_f32 } else { -6.0 };
                        let mut hi = max_caps[k.min(2)];
                        let check_c = |sw: &[Vec3]| -> f32 {
                            if is_large_round {
                                finger_seg_clearance(sw, k, pad_r, surface)
                            } else {
                                finger_min_clearance(sw, k, pad_r, surface)
                            }
                        };
                        let mut probe = solved_angles.clone();
                        probe[k] = lo;
                        let (_, sw0) = eval_finger_chain_world(
                            skeleton,
                            &hand_world_m,
                            chain,
                            &build_rots(&probe, 0.0),
                            space,
                        );
                        if check_c(&sw0) <= clear_target {
                            solved_angles[k] = lo;
                            continue;
                        }
                        for _ in 0..12 {
                            let mid = 0.5 * (lo + hi);
                            probe[k] = mid;
                            let (_, sw) = eval_finger_chain_world(
                                skeleton,
                                &hand_world_m,
                                chain,
                                &build_rots(&probe, 0.0),
                                space,
                            );
                            if check_c(&sw) <= clear_target {
                                hi = mid;
                            } else {
                                lo = mid;
                            }
                        }
                        solved_angles[k] = lo;
                    }
                    // Final safety pass on large spheres so distal tip never grazes inside!
                    if is_large_round {
                        let (_, sw_fin) = eval_finger_chain_world(
                            skeleton, &hand_world_m, chain, &build_rots(&solved_angles, 0.0), space,
                        );
                        if finger_min_clearance(&sw_fin, 0, pad_r, surface) < 0.0003 {
                            for k in (0..n_b).rev() {
                                let mut lo = if k == 0 { -28.0_f32 } else { -12.0 };
                                let mut hi = solved_angles[k];
                                let mut probe = solved_angles.clone();
                                for _ in 0..10 {
                                    let mid = 0.5 * (lo + hi);
                                    probe[k] = mid;
                                    let (_, sw) = eval_finger_chain_world(
                                        skeleton, &hand_world_m, chain, &build_rots(&probe, 0.0), space,
                                    );
                                    if finger_min_clearance(&sw, 0, pad_r, surface) < 0.0003 {
                                        hi = mid;
                                    } else {
                                        lo = mid;
                                    }
                                }
                                solved_angles[k] = lo;
                                let (_, sw_chk) = eval_finger_chain_world(
                                    skeleton, &hand_world_m, chain, &build_rots(&solved_angles, 0.0), space,
                                );
                                if finger_min_clearance(&sw_chk, 0, pad_r, surface) >= 0.0003 {
                                    break;
                                }
                            }
                        }
                    }
                }
                Grip::Pinch => {
                    let hand_palm_w = unit(rotate(actual_wrist_rot_w, rig.palm_normal), anchor.normal);
                    let hand_rad_w = unit(rotate(actual_wrist_rot_w, rig.radial_dir), anchor.tangent);
                    let in_plane = unit(
                        sub(anchor.approach, scale(anchor.normal, dot(anchor.approach, anchor.normal))),
                        anchor.approach,
                    );
                    let face_n = if dot(hand_palm_w, anchor.normal) >= 0.0 {
                        anchor.normal
                    } else {
                        scale(anchor.normal, -1.0)
                    };
                    // Opposite face from thumb (`+face_n` for small coins, `-face_n` for wide plates/books)!
                    let finger_side = if is_small_prop { 1.0_f32 } else { -1.0_f32 };
                    let finger_overlap = if is_small_prop {
                        (0.48 * anchor.span).clamp(0.008, 0.018)
                    } else {
                        (0.32 * anchor.span).clamp(0.028, 0.056)
                    };
                    let is_active = chain.id == FingerId::Index
                        || (chain.id == FingerId::Middle && !is_small_prop);
                    if is_active {
                        let lat_off = if chain.id == FingerId::Middle { -0.022 * sc } else { 0.0 };
                        let target_pt = add(
                            add(
                                add(anchor.point, scale(in_plane, finger_overlap)),
                                scale(face_n, finger_side * (0.5 * anchor.thickness + pad_r + 0.0005)),
                            ),
                            scale(hand_rad_w, lat_off),
                        );
                        let want_n = scale(face_n, finger_side);
                        let mut best_score = f32::INFINITY;
                        for m_i in 0..=14 {
                            let mcp = -6.0 + 72.0 * (m_i as f32 / 14.0);
                            for p_i in 0..=12 {
                                let pip = 4.0 + 74.0 * (p_i as f32 / 12.0);
                                let dip = (pip * 0.50).clamp(4.0, 48.0);
                                let angs = match n_b {
                                    1 => vec![mcp],
                                    2 => vec![mcp, pip],
                                    _ => vec![mcp, pip, dip],
                                };
                                let rots = build_rots(&angs, 0.0);
                                let (jw, sw) = eval_finger_chain_world(
                                    skeleton, &hand_world_m, chain, &rots, space,
                                );
                                let tip = *jw.last().unwrap();
                                let min_c = finger_min_clearance(&sw, 0, pad_r, surface);
                                let (tip_sd, tip_n) = surface.signed_distance(tip);
                                let pen_cost = if min_c < 0.0002 { (0.0002 - min_c) * 260.0 } else { 0.0 };
                                let wrong_face = if dot(tip_n, want_n) < 0.65 { 0.12 } else { 0.0 };
                                let score = len3(sub(tip, target_pt))
                                    + 0.6 * (tip_sd - pad_r).abs()
                                    + pen_cost
                                    + wrong_face;
                                if score < best_score {
                                    best_score = score;
                                    solved_angles = angs;
                                }
                            }
                        }
                        // Direction-agnostic refinement on MCP/PIP/DIP so fingertip pad kisses the exact opposing face!
                        let eval_fin_cost = |angs: &[f32]| -> f32 {
                            let rots = build_rots(angs, 0.0);
                            let (jw, sw) = eval_finger_chain_world(
                                skeleton, &hand_world_m, chain, &rots, space,
                            );
                            let tip = *jw.last().unwrap();
                            let min_c = finger_min_clearance(&sw, 0, pad_r, surface);
                            let (tip_sd, tip_n) = surface.signed_distance(tip);
                            let pen_cost = if min_c < 0.0002 { (0.0002 - min_c) * 260.0 } else { 0.0 };
                            let wrong_face = if dot(tip_n, want_n) < 0.65 { 0.12 } else { 0.0 };
                            len3(sub(tip, target_pt)) + 1.5 * (tip_sd - pad_r).abs() + pen_cost + wrong_face
                        };
                        let mut cur_fc = eval_fin_cost(&solved_angles);
                        for &step in &[6.0_f32, 3.0, 1.5, 0.5] {
                            for k in 0..n_b {
                                let (lo_k, hi_k) = if k == 0 { (-18.0, 75.0) } else { (-8.0, 88.0) };
                                for &dir in &[-1.0_f32, 1.0] {
                                    let mut cand = solved_angles.clone();
                                    cand[k] = (cand[k] + dir * step).clamp(lo_k, hi_k);
                                    let c = eval_fin_cost(&cand);
                                    if c < cur_fc {
                                        cur_fc = c;
                                        solved_angles = cand;
                                    }
                                }
                            }
                        }
                    } else {
                        // Relaxed curved non-pinching fingers tucked softly into palm, clear of prop!
                        // Try natural tuck, tight palm tuck, and gentle open backoff so ring/pinky
                        // NEVER clip through a tilted plate or book!
                        let candidates = [
                            [74.0 + cascade * 0.6, 92.0 + cascade * 0.4, 60.0],
                            [56.0 + cascade * 0.8, 70.0 + cascade * 0.6, 44.0 + cascade * 0.4],
                            [30.0 + cascade * 0.5, 45.0, 28.0],
                            [-12.0, 12.0, 8.0],
                            [-22.0, 4.0, 4.0],
                        ];
                        let mut picked = false;
                        for cand in candidates {
                            let test: Vec<f32> = (0..n_b).map(|k| cand[k.min(2)]).collect();
                            let (_, sw) = eval_finger_chain_world(
                                skeleton, &hand_world_m, chain, &build_rots(&test, 0.0), space,
                            );
                            if finger_min_clearance(&sw, 0, pad_r + 0.001, surface) >= 0.0 {
                                solved_angles = test;
                                picked = true;
                                break;
                            }
                        }
                        if !picked {
                            let base = [52.0 + cascade * 0.8, 66.0 + cascade * 0.6, 42.0 + cascade * 0.4];
                            for k in 0..n_b {
                                let mut hi = base[k.min(2)];
                                let mut lo = -28.0_f32;
                                let mut probe = solved_angles.clone();
                                for _ in 0..10 {
                                    let mid = 0.5 * (lo + hi);
                                    probe[k] = mid;
                                    let (_, sw2) = eval_finger_chain_world(
                                        skeleton, &hand_world_m, chain, &build_rots(&probe, 0.0), space,
                                    );
                                    if finger_min_clearance(&sw2, k, pad_r + 0.001, surface) < 0.0 {
                                        hi = mid;
                                    } else {
                                        lo = mid;
                                    }
                                }
                                solved_angles[k] = lo;
                            }
                        }
                    }
                }
                Grip::Flat => {
                    // Palm AND full finger pads rest flat along the surface (no arched spider fingers!).
                    let rest_flat = [2.0 + cascade * 0.12, 4.0 + cascade * 0.15, 2.0];
                    for k in 0..n_b {
                        solved_angles[k] = rest_flat[k.min(2)];
                    }
                    // Gently adjust MCP so the full finger lies flat along the surface with zero penetration!
                    let mut lo = -22.0_f32;
                    let mut hi = 28.0_f32;
                    for _ in 0..12 {
                        let mid = 0.5 * (lo + hi);
                        let mut probe = solved_angles.clone();
                        probe[0] = mid;
                        let (_, sw) = eval_finger_chain_world(
                            skeleton, &hand_world_m, chain, &build_rots(&probe, 0.0), space,
                        );
                        if finger_min_clearance(&sw, 0, pad_r, surface) <= 0.0004 {
                            hi = mid;
                        } else {
                            lo = mid;
                        }
                    }
                    solved_angles[0] = lo;
                }
                Grip::Pen => {
                    // Tripod: index + middle contact shaft cleanly; ring + pinky tuck softly underneath.
                    let caps = match chain.id {
                        FingerId::Index => [48.0, 68.0, 42.0],
                        FingerId::Middle => [54.0, 74.0, 48.0],
                        _ => [64.0 + cascade * 0.5, 82.0, 52.0],
                    };
                    for k in 0..n_b {
                        let mut lo = -10.0_f32;
                        let mut hi = caps[k.min(2)];
                        let mut probe = solved_angles.clone();
                        for _ in 0..11 {
                            let mid = 0.5 * (lo + hi);
                            probe[k] = mid;
                            let (_, sw) = eval_finger_chain_world(
                                skeleton, &hand_world_m, chain, &build_rots(&probe, 0.0), space,
                            );
                            if finger_min_clearance(&sw, k, pad_r, surface) <= 0.0004 {
                                hi = mid;
                            } else {
                                lo = mid;
                            }
                        }
                        solved_angles[k] = lo;
                    }
                }
            }
        }

        // Apply pre-shape opening (`open` in 0..1: 0 = closed on surface, 1 = relaxed open approach).
        if open > 1e-4 {
            let open_scale = 1.0 - 0.72 * open;
            for a in &mut solved_angles {
                *a *= open_scale;
            }
            solved_oppose *= 1.0 - 0.55 * open;
        }

        let final_rots = build_rots(&solved_angles, solved_oppose);
        let (_, sw) = eval_finger_chain_world(skeleton, &hand_world_m, chain, &final_rots, space);
        let c = finger_min_clearance(&sw, 0, pad_r, surface);
        if c < 0.0 {
            max_pen_mm = max_pen_mm.max((-c) * 1000.0);
        }
        best_gap_mm = best_gap_mm.min((c.max(0.0)) * 1000.0);

        for (k, &ni) in chain.nodes.iter().enumerate() {
            local_rotations.push((ni, final_rots[k]));
        }
    }

    SolvedHandFrame {
        wrist_world,
        wrist_world_rot: desired_wrist_rot_w,
        local_rotations,
        max_penetration_mm: max_pen_mm,
        contact_gap_mm: if best_gap_mm.is_finite() { best_gap_mm } else { 0.0 },
    }
}

/// Audits a posed actor against a prop surface at one moment, reporting finger penetration (mm),
/// minimum surface contact gap (mm), arm reach shortfall (mm), wrist limit excess (deg), and
/// whether opposing contacts actually hold the prop (for pinch and fist).
pub fn audit_hand_contact(
    _skeleton: &Skeleton,
    rig: &HandRig,
    grip: Grip,
    worlds: &[Mat4d],
    space: &ActorSpace,
    surface: &PropSurface,
    wrist_target_world: Vec3,
) -> ContactAudit {
    let sc = space.uniform_scale();
    let shoulder_w = space.mesh_to_world(mat4_pos(&worlds[rig.upper_arm as usize]));
    let max_reach = (rig.upper_arm_len + rig.forearm_len) * sc;
    let dist = len3(sub(wrist_target_world, shoulder_w));
    let reach_shortfall_mm = ((dist - max_reach).max(0.0)) * 1000.0;

    let (wrist_bend_deg, wrist_side_deg) = wrist_angles_deg(rig, worlds);
    let wrist_over_deg = (wrist_bend_deg - WRIST_BEND_LIMIT_DEG)
        .max(0.0)
        .max((wrist_side_deg - WRIST_SIDE_LIMIT_DEG).max(0.0));

    let mut max_pen_mm = 0.0_f32;
    let mut deepest_finger: Option<String> = None;
    let mut min_gap_mm = f32::INFINITY;
    // Contact tag: 0 = palm, 1 = thumb, 2 = finger (index..pinky)
    let mut contacts: Vec<(u8, Vec3)> = Vec::new();

    // Check palm center contact (counts for fist/wrap holds, NOT for pinch!).
    if grip != Grip::Pinch {
        let palm_w = space.mesh_to_world(mat4_point(&worlds[rig.hand as usize], rig.palm_center_local));
        let (palm_sd, palm_n) = surface.signed_distance(palm_w);
        if palm_sd <= 0.014 * sc {
            contacts.push((0, palm_n));
        }
    }

    for chain in &rig.fingers {
        let pad_r = chain.radius * sc;
        let mut pts = Vec::with_capacity(chain.nodes.len() + 1);
        for &ni in &chain.nodes {
            pts.push(space.mesh_to_world(mat4_pos(&worlds[ni as usize])));
        }
        let last = *chain.nodes.last().unwrap();
        pts.push(space.mesh_to_world(mat4_point(&worlds[last as usize], chain.tip_local)));

        let mut finger_best_c = f32::INFINITY;
        let mut finger_best_n = [0.0, 0.0, 1.0];
        let mut tip_c = f32::INFINITY;
        let mut tip_n = [0.0, 0.0, 1.0];
        let tag = if chain.id == FingerId::Thumb { 1 } else { 2 };
        let n_seg = pts.len().saturating_sub(1);
        for (si, seg) in pts.windows(2).enumerate() {
            for &t in &[0.35_f32, 0.70, 1.0] {
                let p = add(scale(seg[0], 1.0 - t), scale(seg[1], t));
                let (sd, n) = surface.signed_distance(p);
                let clearance = sd - pad_r;
                if clearance < 0.0 {
                    let pen_mm = (-clearance) * 1000.0;
                    if pen_mm > max_pen_mm {
                        max_pen_mm = pen_mm;
                        deepest_finger = Some(chain.id.as_str().to_owned());
                    }
                }
                if clearance < finger_best_c {
                    finger_best_c = clearance;
                    finger_best_n = n;
                }
                if si + 1 == n_seg && t >= 0.99 {
                    tip_c = clearance;
                    tip_n = n;
                }
                min_gap_mm = min_gap_mm.min(clearance.max(0.0) * 1000.0);
            }
        }
        // Record the distal pad contact (true fingertip force direction) AND the closest phalanx
        // contact if different, so wrapped fingers around cups/balls/plates report their opposing
        // fingertip normal instead of only a side knuckle normal!
        let mut added_tip = false;
        if tip_c <= 0.008 * sc {
            contacts.push((tag, tip_n));
            added_tip = true;
        }
        if finger_best_c <= 0.008 * sc && (!added_tip || dot(finger_best_n, tip_n) < 0.7) {
            contacts.push((tag, finger_best_n));
        }
    }

    let mut best_opposition_dot = 1.0_f32;
    for i in 0..contacts.len() {
        for j in (i + 1)..contacts.len() {
            let valid_pair = match grip {
                // Pinch specifically requires thumb opposing a finger across the two broad faces!
                Grip::Pinch => (contacts[i].0 == 1 && contacts[j].0 == 2) || (contacts[i].0 == 2 && contacts[j].0 == 1),
                // Fist requires at least one finger opposing palm, thumb, or another wrapped finger!
                Grip::Fist => contacts[i].0 == 2 || contacts[j].0 == 2,
                _ => true,
            };
            if !valid_pair {
                continue;
            }
            let d = dot(contacts[i].1, contacts[j].1);
            if d < best_opposition_dot {
                best_opposition_dot = d;
            }
        }
    }
    // Pinch requires >= 120 deg face opposition (`dot <= -0.50`); Fist/ball wrap requires
    // fingers + palm/thumb to span past a hemisphere (>= 104.5 deg, `dot <= -0.25`).
    let opp_thresh = if grip == Grip::Pinch { -0.50 } else { -0.25 };
    let opposing_contacts = contacts.len() >= 2 && best_opposition_dot <= opp_thresh;

    ContactAudit {
        max_penetration_mm: max_pen_mm,
        deepest_finger,
        min_gap_mm: if min_gap_mm.is_finite() { min_gap_mm } else { 0.0 },
        reach_shortfall_mm,
        wrist_bend_deg,
        wrist_side_deg,
        wrist_over_deg,
        opposing_contacts,
        contact_count: contacts.len(),
        best_opposition_dot,
    }
}

/// Writes a compact, standard glTF 2.0 `.glb` containing only the animated nodes and clip channels.
///
/// The resulting file is typically 5-25 KB, leaves the actor's mesh `.glb` untouched, and can be
/// loaded back with [`read_clip_glb`] or any standard glTF reader.
pub fn write_clip_glb(skeleton: &Skeleton, clip: &Clip) -> Vec<u8> {
    let mut used_nodes: BTreeMap<u32, usize> = BTreeMap::new();
    for ch in &clip.channels {
        let next = used_nodes.len();
        used_nodes.entry(ch.node).or_insert(next);
    }

    let mut nodes_json = Vec::with_capacity(used_nodes.len());
    for (&skel_idx, _) in &used_nodes {
        let nd = &skeleton.nodes[skel_idx as usize];
        let t = vec_to_gltf(nd.translation);
        let r = quat_to_gltf(nd.rotation);
        let s = [nd.scale[0], nd.scale[2], nd.scale[1]];
        nodes_json.push(json!({
            "name": nd.name,
            "translation": t,
            "rotation": r,
            "scale": s,
        }));
    }

    let mut bin: Vec<u8> = Vec::new();
    let mut buffer_views = Vec::new();
    let mut accessors = Vec::new();
    let mut samplers = Vec::new();
    let mut channels = Vec::new();

    let push_f32_acc = |bin: &mut Vec<u8>,
                        bvs: &mut Vec<serde_json::Value>,
                        accs: &mut Vec<serde_json::Value>,
                        data: &[f32],
                        acc_type: &str,
                        count: usize,
                        min_max: Option<(Vec<f32>, Vec<f32>)>|
     -> usize {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let offset = bin.len();
        for &v in data {
            bin.extend_from_slice(&v.to_le_bytes());
        }
        let byte_len = bin.len() - offset;
        let bv_idx = bvs.len();
        bvs.push(json!({
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": byte_len,
        }));
        let mut acc = json!({
            "bufferView": bv_idx,
            "componentType": 5126,
            "count": count,
            "type": acc_type,
        });
        if let Some((mn, mx)) = min_max {
            acc["min"] = json!(mn);
            acc["max"] = json!(mx);
        }
        let acc_idx = accs.len();
        accs.push(acc);
        acc_idx
    };

    for ch in &clip.channels {
        if ch.times.is_empty() {
            continue;
        }
        let gltf_node = used_nodes[&ch.node];
        let t_min = ch.times.iter().copied().fold(f32::INFINITY, f32::min);
        let t_max = ch.times.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let in_acc = push_f32_acc(
            &mut bin,
            &mut buffer_views,
            &mut accessors,
            &ch.times,
            "SCALAR",
            ch.times.len(),
            Some((vec![t_min], vec![t_max])),
        );
        let (path, out_acc) = match &ch.values {
            Track::Translation(vs) => {
                let mut flat = Vec::with_capacity(vs.len() * 3);
                for &v in vs {
                    flat.extend_from_slice(&vec_to_gltf(v));
                }
                let a = push_f32_acc(
                    &mut bin,
                    &mut buffer_views,
                    &mut accessors,
                    &flat,
                    "VEC3",
                    vs.len(),
                    None,
                );
                ("translation", a)
            }
            Track::Rotation(qs) => {
                let mut flat = Vec::with_capacity(qs.len() * 4);
                let mut prev: Option<[f32; 4]> = None;
                for &q in qs {
                    let mut gq = quat_to_gltf(q);
                    if let Some(p) = prev {
                        let d = p[0] * gq[0] + p[1] * gq[1] + p[2] * gq[2] + p[3] * gq[3];
                        if d < 0.0 {
                            gq = gq.map(|x| -x);
                        }
                    }
                    prev = Some(gq);
                    flat.extend_from_slice(&gq);
                }
                let a = push_f32_acc(
                    &mut bin,
                    &mut buffer_views,
                    &mut accessors,
                    &flat,
                    "VEC4",
                    qs.len(),
                    None,
                );
                ("rotation", a)
            }
            Track::Scale(vs) => {
                let mut flat = Vec::with_capacity(vs.len() * 3);
                for &v in vs {
                    flat.extend_from_slice(&[v[0], v[2], v[1]]);
                }
                let a = push_f32_acc(
                    &mut bin,
                    &mut buffer_views,
                    &mut accessors,
                    &flat,
                    "VEC3",
                    vs.len(),
                    None,
                );
                ("scale", a)
            }
        };
        let interp = match ch.interpolation {
            Interpolation::Step => "STEP",
            Interpolation::Linear => "LINEAR",
            Interpolation::CubicSpline => "CUBICSPLINE",
        };
        let samp_idx = samplers.len();
        samplers.push(json!({
            "input": in_acc,
            "interpolation": interp,
            "output": out_acc,
        }));
        channels.push(json!({
            "sampler": samp_idx,
            "target": {
                "node": gltf_node,
                "path": path,
            },
        }));
    }

    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let doc = json!({
        "asset": { "version": "2.0", "generator": "rendom-hold" },
        "nodes": nodes_json,
        "animations": [{
            "name": clip.name,
            "channels": channels,
            "samplers": samplers,
        }],
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{ "byteLength": bin.len() }],
    });
    let mut json_bytes = serde_json::to_vec(&doc).expect("valid clip JSON");
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let total = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin);
    out
}

/// Reads a clip layer from a standard `.glb` file (either clip-only or full rigged `.glb`) and
/// binds its channels by node name onto `skeleton`.
pub fn read_clip_glb(
    bytes: &[u8],
    skeleton: &Skeleton,
    clip_name: Option<&str>,
) -> Result<Clip, Error> {
    let gltf = gltf::Gltf::from_slice(bytes).map_err(|e| {
        Error::new(
            Failure::Refused,
            "hold.bad_layer",
            format!("cannot read clip layer .glb: {e}"),
            "re-bake the hold with rendom scene hold",
        )
    })?;
    let bin = gltf.blob.as_deref().unwrap_or(&[]);
    let anim = if let Some(wanted) = clip_name {
        gltf.animations()
            .find(|a| a.name() == Some(wanted))
            .or_else(|| gltf.animations().next())
    } else {
        gltf.animations().next()
    }
    .ok_or_else(|| {
        Error::new(
            Failure::Refused,
            "hold.empty_layer",
            "clip layer .glb contains no animations",
            "re-bake the hold with rendom scene hold",
        )
    })?;

    let mut name_to_skel: BTreeMap<&str, u32> = BTreeMap::new();
    for (i, nd) in skeleton.nodes.iter().enumerate() {
        name_to_skel.insert(nd.name.as_str(), i as u32);
    }

    let mut channels = Vec::new();
    let mut duration = 0.0_f32;
    for ch in anim.channels() {
        let Some(target_name) = ch.target().node().name() else {
            continue;
        };
        let Some(&skel_node) = name_to_skel.get(target_name) else {
            continue;
        };
        let reader = ch.reader(|_| Some(bin));
        let Some(times_iter) = reader.read_inputs() else {
            continue;
        };
        let times: Vec<f32> = times_iter.collect();
        if let Some(&last) = times.last() {
            duration = duration.max(last);
        }
        let interpolation = match ch.sampler().interpolation() {
            gltf::animation::Interpolation::Step => Interpolation::Step,
            gltf::animation::Interpolation::Linear => Interpolation::Linear,
            gltf::animation::Interpolation::CubicSpline => Interpolation::CubicSpline,
        };
        let Some(outputs) = reader.read_outputs() else {
            continue;
        };
        let values = match outputs {
            gltf::animation::util::ReadOutputs::Translations(it) => {
                Track::Translation(it.map(vec_to_engine).collect())
            }
            gltf::animation::util::ReadOutputs::Rotations(it) => {
                Track::Rotation(it.into_f32().map(quat_to_engine).collect())
            }
            gltf::animation::util::ReadOutputs::Scales(it) => {
                Track::Scale(it.map(|s| [s[0], s[2], s[1]]).collect())
            }
            gltf::animation::util::ReadOutputs::MorphTargetWeights(_) => continue,
        };
        channels.push(Channel {
            node: skel_node,
            interpolation,
            times,
            values,
        });
    }

    Ok(Clip {
        name: anim.name().unwrap_or("hold").to_owned(),
        duration,
        channels,
    })
}

/// Result of automatic geometry-driven hand, site, and grip selection.
#[derive(Debug, Clone)]
pub struct AutoHoldChoice {
    pub side: Side,
    pub at_spec: String,
    pub grip: Grip,
    pub anchor: GraspAnchor,
    /// Chosen prop-local grasp point, normal, approach, and tangent so multi-frame holds
    /// preserve the exact ergonomically scored orientation as the prop moves.
    pub anchor_local_pt: Vec3,
    pub anchor_local_normal: Vec3,
    pub anchor_local_approach: Vec3,
    pub anchor_local_tangent: Vec3,
    /// Ergonomic elbow pole offset in actor-local space (used in `natural_elbow_pole`).
    pub pole_local_offset: Vec3,
    /// One-line explanation of what was chosen and why (e.g. `"right hand, left edge, pinch: 6 mm thick, 0.42 m away"`).
    pub reason: String,
}

/// Evaluates an anchor + elbow pole candidate analytically using exact 2-bone arm geometry
/// from the actor's live `shoulder_w` (works identically for standing, sitting, climbing, or bending!)
/// and measures reach shortfall and raw wrist bend / sideways deviation.
fn score_hold_candidate(
    rig: &HandRig,
    grip: Grip,
    anchor: &GraspAnchor,
    space: &ActorSpace,
    shoulder_w: Vec3,
    pole_local: Vec3,
) -> (f32, f32, f32, f32) {
    let sc = space.uniform_scale();
    let (wrist_w, desired_rot_w) = wrist_target_for_grip(rig, grip, anchor, sc);
    let l1 = rig.upper_arm_len * sc;
    let l2 = rig.forearm_len * sc;
    let arm_reach = l1 + l2;
    let to_w = sub(wrist_w, shoulder_w);
    let dist = len3(to_w);
    let reach_short = (dist - arm_reach * 0.96).max(0.0);

    // Analytic 2-bone elbow position from (shoulder_w, wrist_w, pole_w) -> exact forearm direction!
    let u = unit(to_w, [0.0, 1.0, 0.0]);
    let d_clamped = dist.clamp((l1 - l2).abs() + 1e-4, arm_reach - 1e-4);
    let cos_a = ((l1 * l1 + d_clamped * d_clamped - l2 * l2) / (2.0 * l1 * d_clamped)).clamp(-1.0, 1.0);
    let sin_a = (1.0 - cos_a * cos_a).max(0.0).sqrt();
    let mid = add(scale(shoulder_w, 0.5), scale(wrist_w, 0.5));
    let pole_w = add(mid, rotate(space.turn, pole_local));
    let to_p = sub(pole_w, shoulder_w);
    let b_raw = sub(to_p, scale(u, dot(to_p, u)));
    let b = unit(b_raw, rotate(space.turn, [0.0, -1.0, 0.0]));
    let elbow_w = add(shoulder_w, add(scale(u, l1 * cos_a), scale(b, l1 * sin_a)));
    let fa_dir_w = unit(sub(wrist_w, elbow_w), u);

    let f_h = unit(rotate(desired_rot_w, rig.finger_dir), fa_dir_w);
    let p_h = unit(rotate(desired_rot_w, rig.palm_normal), [0.0, 1.0, 0.0]);
    let r_h = unit(rotate(desired_rot_w, rig.radial_dir), [1.0, 0.0, 0.0]);
    let along = dot(fa_dir_w, f_h);
    let bend_deg = dot(fa_dir_w, p_h).atan2(along).abs().to_degrees();
    let side_deg = dot(fa_dir_w, r_h).atan2(along).abs().to_degrees();

    let over_comf_b = (bend_deg - WRIST_BEND_COMFORT_DEG).max(0.0);
    let over_comf_s = (side_deg - WRIST_SIDE_COMFORT_DEG).max(0.0);
    let over_hard_b = (bend_deg - WRIST_BEND_LIMIT_DEG).max(0.0);
    let over_hard_s = (side_deg - WRIST_SIDE_LIMIT_DEG).max(0.0);
    // Penalize folded/reversed hands where forearm points OPPOSITE fingers (along < 0),
    // and prefer natural thumb-up posture over upside-down pronation when wrist angles tie!
    let reverse_pen = if along < 0.0 { (-along) * 180.0 } else { 0.0 };
    let upside_down_pen = if matches!(grip, Grip::Pinch | Grip::Fist) {
        (-r_h[2]).max(0.0) * 10.0
    } else {
        0.0
    };
    let stab_down_pen = if grip == Grip::Pinch && anchor.span < 0.06 {
        (-f_h[2]).max(0.0) * 28.0
    } else {
        0.0
    };
    let score = reach_short * 320.0
        + over_hard_b * 18.0
        + over_hard_s * 28.0
        + over_comf_b * 2.4
        + over_comf_s * 4.2
        + bend_deg * 0.45
        + side_deg * 0.90
        + reverse_pen
        + upside_down_pen
        + stab_down_pen;
    (score, bend_deg, side_deg, reach_short)
}

/// Automatically chooses hand side, grasp site, ergonomic approach/orientation, and grip from
/// the prop's real shape, size, and position relative to the figure (with optional user overrides).
pub fn choose_hold_auto(
    skeleton: &Skeleton,
    surface: &PropSurface,
    space: &ActorSpace,
    base_worlds: &[Mat4d],
    side_override: Option<Side>,
    at_override: Option<&str>,
    grip_override: Option<Grip>,
    dir_override: Option<Vec3>,
) -> Result<AutoHoldChoice, Error> {
    let (prop_mid, prop_turn, prop_size) = surface.bounds_frame();
    let half = [0.5 * prop_size[0], 0.5 * prop_size[1], 0.5 * prop_size[2]];
    let rig_l = HandRig::discover(skeleton, Side::Left).ok();
    let rig_r = HandRig::discover(skeleton, Side::Right).ok();

    // 1) Pick hand side by proximity to the prop (without crossing the torso unless forced).
    let (side, rig) = match side_override {
        Some(Side::Left) => (Side::Left, rig_l.ok_or_else(|| HandRig::discover(skeleton, Side::Left).unwrap_err())?),
        Some(Side::Right) => (Side::Right, rig_r.ok_or_else(|| HandRig::discover(skeleton, Side::Right).unwrap_err())?),
        None => match (rig_l, rig_r) {
            (Some(rl), Some(rr)) => {
                let sh_l = space.mesh_to_world(mat4_pos(&base_worlds[rl.upper_arm as usize]));
                let sh_r = space.mesh_to_world(mat4_pos(&base_worlds[rr.upper_arm as usize]));
                let dl = len3(sub(prop_mid, sh_l));
                let dr = len3(sub(prop_mid, sh_r));
                if dl + 0.015 < dr {
                    (Side::Left, rl)
                } else {
                    (Side::Right, rr)
                }
            }
            (Some(rl), None) => (Side::Left, rl),
            (None, Some(rr)) => (Side::Right, rr),
            (None, None) => return Err(HandRig::discover(skeleton, Side::Right).unwrap_err()),
        },
    };

    let shoulder_w = space.mesh_to_world(mat4_pos(&base_worlds[rig.upper_arm as usize]));
    // Comfortable reach anchor near chest/elbow level (not hanging down by the hip!) so long
    // objects like sticks, ropes, and rails automatically pick the nearest reachable point first!
    let reach_hint_w = add(
        shoulder_w,
        rotate(space.turn, [0.0, 0.24, -0.22]),
    );
    let dist_m = len3(sub(prop_mid, shoulder_w));

    // 2) Derive grip purely from prop dimensions & approach geometry (zero object-name table!).
    let mut dims = [(0usize, prop_size[0]), (1, prop_size[1]), (2, prop_size[2])];
    dims.sort_by(|a, b| a.1.total_cmp(&b.1));
    let (d_thin, d_mid, d_long) = (dims[0].1, dims[1].1, dims[2].1);
    let long_axis = dims[2].0;

    let prop_up = rotate(prop_turn, [0.0, 0.0, 1.0]);
    let is_thin_slab = d_thin <= 0.038 && d_mid >= 2.8 * d_thin;
    let hand_above = !is_thin_slab
        && dot(sub(shoulder_w, prop_mid), prop_up) > 0.12
        && prop_size[0].min(prop_size[1]) >= 0.055
        && prop_size[0].max(prop_size[1]) >= 0.16
        && prop_size[2] <= 0.12;

    let (auto_grip, auto_at, shape_note) = if d_thin <= 0.016 && d_mid <= 0.018 && d_long >= 3.0 * d_mid {
        (Grip::Pen, "nearest", format!("{:.0} mm shaft", d_mid * 1000.0))
    } else if d_thin <= 0.045 && d_mid >= 2.1 * d_thin && !hand_above {
        (Grip::Pinch, "nearest", format!("{:.0} mm thick", d_thin * 1000.0))
    } else if hand_above && d_mid > 0.052 {
        (Grip::Flat, "top", format!("{:.0} mm wide surface", d_mid * 1000.0))
    } else if d_mid <= 0.115 {
        (Grip::Fist, "nearest", format!("{:.0} mm across", d_mid * 1000.0))
    } else {
        (Grip::Flat, "top", format!("{:.0} mm wide surface", d_mid * 1000.0))
    };

    let grip = grip_override.unwrap_or(auto_grip);
    let at_spec = at_override.unwrap_or(auto_at).to_owned();
    let base_anchor = surface.resolve_anchor(&at_spec, dir_override, grip, reach_hint_w)?;

    // 3) Build ergonomic candidate orientations (edges, approach angles, flips, near points) + elbow poles
    //    and pick the one where forearm and hand are closest to in-line and within reach!
    let sgn = match side {
        Side::Right => 1.0_f32,
        Side::Left => -1.0_f32,
    };
    let pole_candidates: [(Vec3, f32); 8] = [
        ([sgn * 0.28, -0.30, -0.22], 0.0),  // natural down-back-out
        ([sgn * 0.42, -0.15, -0.20], 1.5),  // elbow swung outward
        ([sgn * 0.22, -0.35, -0.38], 1.5),  // elbow dropped low
        ([sgn * 0.16, -0.48, -0.24], 2.0),  // elbow drawn back (ideal for armrests & tables!)
        ([sgn * 0.45,  0.05, -0.08], 3.5),  // elbow wide (great for holding plates/coins out front!)
        ([sgn * 0.18, -0.28,  0.10], 4.5),  // elbow slightly lifted (for overhead/tabletop)
        ([0.0,        -0.38, -0.18], 12.0), // emergency rib-tucked elbow (only when outward elbow breaks wrist!)
        ([-sgn * 0.22,-0.36, -0.14], 16.0), // emergency far-side elbow (for near-side plate edges!)
    ];

    let mut anchor_candidates: Vec<(GraspAnchor, String)> = Vec::new();
    let is_auto_at = at_override.is_none() || matches!(at_spec.as_str(), "nearest" | "auto" | "");
    let is_spherical = (d_long / d_thin.max(1e-4)) <= 1.35;

    match grip {
        Grip::Pinch => {
            // Only enumerate the 4 true rim edges perpendicular to `thin_axis` (never the 2 broad faces!).
            let thin_axis = dims[0].0;
            let edge_names: Vec<&str> = if is_auto_at {
                match thin_axis {
                    0 => vec!["edge_front", "edge_back", "edge_top", "edge_bottom"],
                    1 => vec!["edge_left", "edge_right", "edge_top", "edge_bottom"],
                    _ => vec!["edge_front", "edge_back", "edge_left", "edge_right"],
                }
            } else {
                vec![at_spec.as_str()]
            };
            for ename in edge_names {
                if let Ok(a0) = surface.resolve_anchor(ename, dir_override, Grip::Pinch, reach_hint_w) {
                    // Try BOTH face flips (±tangent), in-plane approach tilts (±28 deg), AND
                    // out-of-plane approach tilts (±24, ±38 deg toward the broad face normal) so
                    // the hand approaches comfortably along the forearm line instead of folding 90 deg!
                    for &tan_flip in &[1.0_f32, -1.0] {
                        let t0 = scale(a0.tangent, tan_flip);
                        let n0 = unit(cross(a0.approach, t0), a0.normal);
                        for &in_deg in &[0.0_f32, -26.0, 26.0] {
                            let ir = in_deg.to_radians();
                            let app_in = unit(
                                add(scale(a0.approach, ir.cos()), scale(t0, ir.sin())),
                                a0.approach,
                            );
                            let tan_in = unit(cross(n0, app_in), t0);
                            for &out_deg in &[0.0_f32, -12.0, 12.0] {
                                let or = out_deg.to_radians();
                                let app = unit(
                                    add(scale(app_in, or.cos()), scale(n0, or.sin())),
                                    app_in,
                                );
                                let mut cand = a0;
                                cand.approach = app;
                                cand.tangent = tan_in;
                                cand.normal = n0;
                                anchor_candidates.push((cand, ename.to_owned()));
                            }
                        }
                    }
                }
            }
        }
        Grip::Fist | Grip::Pen => {
            // Rule 4: On elongated props (stick, rope, bar), pick a point along the axis closest to
            // the shoulder FIRST (when auto) so reach is effortless!
            let mut center_pts: Vec<Vec3> = vec![base_anchor.point];
            if is_auto_at && d_long > 0.14 {
                let sh_loc = rotate_back(prop_turn, sub(reach_hint_w, prop_mid));
                let ax_clamped = sh_loc[long_axis].clamp(-half[long_axis] * 0.72, half[long_axis] * 0.72);
                let mut lp = [0.0; 3];
                lp[long_axis] = ax_clamped;
                center_pts.push(add(prop_mid, rotate(prop_turn, lp)));
                // Also try slightly closer to shoulder directly
                let sh_loc2 = rotate_back(prop_turn, sub(shoulder_w, prop_mid));
                let ax2 = sh_loc2[long_axis].clamp(-half[long_axis] * 0.72, half[long_axis] * 0.72);
                let mut lp2 = [0.0; 3];
                lp2[long_axis] = ax2;
                center_pts.push(add(prop_mid, rotate(prop_turn, lp2)));
            }
            for pt in center_pts {
                let mut axis_opts: Vec<Vec3> = Vec::new();
                let mut e_long = [0.0; 3];
                e_long[long_axis] = 1.0;
                let w_long = unit(rotate(prop_turn, e_long), [0.0, 0.0, 1.0]);
                axis_opts.push(w_long);
                axis_opts.push(scale(w_long, -1.0));
                if is_spherical {
                    // For a ball, hand can wrap around ANY principal axis (from side, above, or below)!
                    axis_opts.push(rotate(prop_turn, [1.0, 0.0, 0.0]));
                    axis_opts.push(rotate(prop_turn, [-1.0, 0.0, 0.0]));
                    axis_opts.push(rotate(prop_turn, [0.0, 1.0, 0.0]));
                    axis_opts.push(rotate(prop_turn, [0.0, -1.0, 0.0]));
                }
                for ax_w in axis_opts {
                    // Build orthonormal basis perpendicular to `ax_w`
                    let ref_v = if ax_w[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
                    let u_w = unit(cross(ax_w, ref_v), [1.0, 0.0, 0.0]);
                    let v_w = unit(cross(ax_w, u_w), [0.0, 1.0, 0.0]);
                    for k in 0..8 {
                        let ang = (k as f32) * std::f32::consts::FRAC_PI_4;
                        let app = unit(add(scale(u_w, ang.cos()), scale(v_w, ang.sin())), u_w);
                        let nrm = unit(cross(app, ax_w), v_w);
                        let mut cand = base_anchor;
                        cand.point = pt;
                        cand.approach = app;
                        cand.tangent = ax_w;
                        cand.normal = nrm;
                        anchor_candidates.push((cand, at_spec.clone()));
                    }
                }
            }
        }
        Grip::Flat => {
            // Sample 5 points along an elongated surface (armrest, rail, table) so the forearm
            // slopes gently onto the wood instead of coming straight down vertically at 90 deg!
            let mut flat_pts = vec![base_anchor.point];
            if is_auto_at && d_long > 0.16 {
                let base_lp = rotate_back(prop_turn, sub(base_anchor.point, prop_mid));
                for &frac in &[-0.65_f32, -0.32, 0.32, 0.65] {
                    let mut lp = base_lp;
                    lp[long_axis] = frac * half[long_axis];
                    flat_pts.push(add(prop_mid, rotate(prop_turn, lp)));
                }
            }
            for pt in flat_pts {
                let to_pt_h = sub(pt, shoulder_w);
                let along_fa = unit(
                    sub(to_pt_h, scale(base_anchor.normal, dot(to_pt_h, base_anchor.normal))),
                    base_anchor.approach,
                );
                for app_dir in [
                    base_anchor.approach,
                    scale(base_anchor.approach, -1.0),
                    along_fa,
                    unit(add(base_anchor.approach, along_fa), along_fa),
                ] {
                    let app = unit(
                        sub(app_dir, scale(base_anchor.normal, dot(app_dir, base_anchor.normal))),
                        base_anchor.approach,
                    );
                    let tan = unit(cross(base_anchor.normal, app), base_anchor.tangent);
                    let mut cand = base_anchor;
                    cand.point = pt;
                    cand.approach = app;
                    cand.tangent = tan;
                    anchor_candidates.push((cand, at_spec.clone()));
                }
            }
        }
    }

    let mut best_score = f32::INFINITY;
    let mut best_anchor = base_anchor;
    let mut best_label = at_spec.clone();
    let mut best_pole = pole_candidates[0].0;

    for (cand_anchor, cand_lbl) in &anchor_candidates {
        for &(pole_loc, pole_pen) in &pole_candidates {
            let (sc, _b, _s, _r) = score_hold_candidate(
                &rig,
                grip,
                cand_anchor,
                space,
                shoulder_w,
                pole_loc,
            );
            let total = sc + pole_pen;
            if total < best_score {
                best_score = total;
                best_anchor = *cand_anchor;
                best_label = cand_lbl.clone();
                best_pole = pole_loc;
            }
        }
    }

    // Store best anchor in prop-local space so Carry/Follow frames keep the exact ergonomic orientation!
    let anchor_local_pt = rotate_back(prop_turn, sub(best_anchor.point, prop_mid));
    let anchor_local_normal = unit(rotate_back(prop_turn, best_anchor.normal), [0.0, 0.0, 1.0]);
    let anchor_local_approach = unit(rotate_back(prop_turn, best_anchor.approach), [1.0, 0.0, 0.0]);
    let anchor_local_tangent = unit(rotate_back(prop_turn, best_anchor.tangent), [0.0, 1.0, 0.0]);

    let site_label = if !is_auto_at {
        at_spec.replace('_', " ")
    } else if best_label != "nearest" && best_label != "auto" && !best_label.is_empty() {
        best_label.replace('_', " ")
    } else {
        match grip {
            Grip::Flat => "top surface".to_owned(),
            Grip::Fist | Grip::Pen => "grip span".to_owned(),
            Grip::Pinch => {
                if anchor_local_pt[0].abs() >= anchor_local_pt[1].abs()
                    && anchor_local_pt[0].abs() >= anchor_local_pt[2].abs()
                {
                    if anchor_local_pt[0] < 0.0 { "left edge".to_owned() } else { "right edge".to_owned() }
                } else if anchor_local_pt[2].abs() >= anchor_local_pt[1].abs() {
                    if anchor_local_pt[2] > 0.0 { "top edge".to_owned() } else { "bottom edge".to_owned() }
                } else if anchor_local_pt[1] < 0.0 {
                    "front edge".to_owned()
                } else {
                    "back edge".to_owned()
                }
            }
        }
    };
    let side_word = match side {
        Side::Left => "left",
        Side::Right => "right",
    };
    let grip_word = match grip {
        Grip::Fist => "fist",
        Grip::Pinch => "pinch",
        Grip::Flat => "flat",
        Grip::Pen => "pen",
    };
    let reason = format!(
        "{side_word} hand, {site_label}, {grip_word}: {shape_note}, {dist_m:.2} m away"
    );
    Ok(AutoHoldChoice {
        side,
        at_spec: if is_auto_at && best_label != "nearest" && best_label != "auto" {
            best_label
        } else {
            at_spec
        },
        grip,
        anchor: best_anchor,
        anchor_local_pt,
        anchor_local_normal,
        anchor_local_approach,
        anchor_local_tangent,
        pole_local_offset: best_pole,
        reason,
    })
}

/// Computes gentle trunk (`spine_mid`/`chest`) and `clavicle` pre-IK rotations when the wrist
/// target nears or exceeds arm reach (`> 88%` of `upper_arm + forearm`), so the body leans
/// naturally into the reach before the elbow stretches straight.
pub fn solve_body_reach_help(
    skeleton: &Skeleton,
    rig: &HandRig,
    base_locals: &[Mat4d],
    base_worlds: &[Mat4d],
    space: &ActorSpace,
    wrist_target_world: Vec3,
    blend: f32,
) -> Vec<(u32, Turn)> {
    let sc = space.uniform_scale();
    let arm_reach = (rig.upper_arm_len + rig.forearm_len) * sc;
    let shoulder_w = space.mesh_to_world(mat4_pos(&base_worlds[rig.upper_arm as usize]));
    let to_target_w = sub(wrist_target_world, shoulder_w);
    let dist = len3(to_target_w);
    let soft_limit = 0.84 * arm_reach;
    let excess = (dist - soft_limit).max(0.0);
    let help = ((excess / (0.26 * arm_reach).max(0.05)).clamp(0.0, 1.0)) * blend.clamp(0.0, 1.0);
    if help <= 1e-3 {
        return Vec::new();
    }

    let mut out = Vec::new();
    let dir_m = space.dir_world_to_mesh(unit(to_target_w, [0.0, 1.0, 0.0]));
    // Desired yaw toward target (+Z turns right/left) and forward/sideways lean!
    let side_sign = match rig.side {
        Side::Right => 1.0_f32,
        Side::Left => -1.0_f32,
    };
    // Reaching across or forward: turn chest slightly toward target (`yaw`) and pitch forward (`lean`).
    let yaw_rad = (-dir_m[0] * 0.26 * help).clamp(-0.30, 0.30);
    let lean_fwd = (dir_m[1].max(-0.2) * 0.24 * help).clamp(-0.08, 0.28);
    let lean_side = (dir_m[0] * 0.14 * help).clamp(-0.18, 0.18);

    let apply_world_delta = |ni: u32, delta_world_m: Turn| -> (u32, Turn) {
        let (_, base_loc_rot, _) = decompose_mat4d(&base_locals[ni as usize]);
        let parent_rot_m = skeleton.nodes[ni as usize]
            .parent
            .map(|p| mat4_rot(&base_worlds[p as usize]))
            .unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let cur_world_m = q_mul(parent_rot_m, base_loc_rot);
        let new_world_m = q_mul(delta_world_m, cur_world_m);
        let new_local = q_mul(invert(parent_rot_m), new_world_m);
        (ni, new_local)
    };

    if let Some(sp) = rig.spine {
        let dq = q_mul(
            q_axis_angle([0.0, 0.0, 1.0], yaw_rad * 0.45),
            q_mul(
                q_axis_angle([1.0, 0.0, 0.0], -lean_fwd * 0.45),
                q_axis_angle([0.0, 1.0, 0.0], lean_side * 0.40),
            ),
        );
        out.push(apply_world_delta(sp, dq));
    }
    if let Some(ch) = rig.chest {
        let dq = q_mul(
            q_axis_angle([0.0, 0.0, 1.0], yaw_rad * 0.55),
            q_mul(
                q_axis_angle([1.0, 0.0, 0.0], -lean_fwd * 0.55),
                q_axis_angle([0.0, 1.0, 0.0], lean_side * 0.50),
            ),
        );
        out.push(apply_world_delta(ch, dq));
    }
    if let Some(cl) = rig.clavicle {
        // Protract clavicle forward (+Y) and lift slightly (+Z) toward target!
        let protract = (dir_m[1] * side_sign * 0.28 * help).clamp(-0.28, 0.28);
        let elevate = (dir_m[2] * side_sign * 0.22 * help).clamp(-0.18, 0.26);
        let dq = q_mul(
            q_axis_angle([0.0, 0.0, 1.0], protract),
            q_axis_angle([0.0, 1.0, 0.0], -elevate),
        );
        out.push(apply_world_delta(cl, dq));
    }
    out
}

/// Computes a natural anatomical elbow pole target in world space for an arm reaching from
/// `shoulder` to `wrist` on `side` of a figure whose world turn is `actor_turn`.
pub fn natural_elbow_pole(
    shoulder: Vec3,
    wrist: Vec3,
    side: Side,
    actor_turn: Turn,
) -> Vec3 {
    let mid = add(scale(shoulder, 0.5), scale(wrist, 0.5));
    let side_sign = match side {
        Side::Right => 1.0_f32,
        Side::Left => -1.0_f32,
    };
    let outward = rotate(actor_turn, [side_sign * 0.28, -0.30, -0.22]);
    add(mid, outward)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ik::IkConstraint;
    use crate::skin::{BoneNode, Joint, SkinMode, SkinWeight, IDENTITY_BONE};

    /// Builds a clean synthetic right arm + 5-finger articulated humanoid hand skeleton for testing.
    fn synthetic_hand_skeleton() -> Skeleton {
        let mut nodes = Vec::new();
        let add_node = |nodes: &mut Vec<BoneNode>, name: &str, parent: Option<u32>, t: Vec3| -> u32 {
            let idx = nodes.len() as u32;
            nodes.push(BoneNode {
                name: name.to_owned(),
                parent,
                translation: t,
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0, 1.0, 1.0],
                matrix: None,
            });
            idx
        };

        let root = add_node(&mut nodes, "root", None, [0.0, 0.0, 0.0]);
        let spine = add_node(&mut nodes, "spine_mid", Some(root), [0.0, 0.0, 1.05]);
        let chest = add_node(&mut nodes, "chest", Some(spine), [0.0, 0.0, 0.30]);
        let clav = add_node(&mut nodes, "clavicle_R", Some(chest), [0.04, 0.0, 0.05]);
        let ua = add_node(&mut nodes, "upper_arm_R", Some(clav), [0.12, 0.0, 0.0]);
        let fa = add_node(&mut nodes, "forearm_R", Some(ua), [0.0, 0.0, -0.28]);
        let ha = add_node(&mut nodes, "hand_R", Some(fa), [0.0, 0.0, -0.26]);

        // Rest hand hangs down (-Z = finger_dir), thumb on +Y (radial_dir), palm facing -X (inward)!
        let th1 = add_node(&mut nodes, "thumb_01_R", Some(ha), [-0.015, 0.025, -0.022]);
        let th2 = add_node(&mut nodes, "thumb_02_R", Some(th1), [-0.008, 0.018, -0.028]);
        let _th3 = add_node(&mut nodes, "thumb_03_R", Some(th2), [-0.004, 0.010, -0.024]);

        for (name, y_off, len1, len2) in [
            ("index", 0.032_f32, 0.032_f32, 0.024_f32),
            ("middle", 0.010, 0.036, 0.026),
            ("ring", -0.012, 0.033, 0.024),
            ("pinky", -0.032, 0.026, 0.020),
        ] {
            let f1 = add_node(&mut nodes, &format!("{name}_01_R"), Some(ha), [0.0, y_off, -0.080]);
            let f2 = add_node(&mut nodes, &format!("{name}_02_R"), Some(f1), [0.0, 0.0, -len1]);
            let _f3 = add_node(&mut nodes, &format!("{name}_03_R"), Some(f2), [0.0, 0.0, -len2]);
        }

        let joints: Vec<Joint> = nodes
            .iter()
            .enumerate()
            .map(|(i, n)| Joint {
                name: n.name.clone(),
                node: i as u32,
                inverse_bind: IDENTITY_BONE,
            })
            .collect();

        Skeleton {
            nodes,
            joints,
            rest_places: vec![[0.0, 0.0, 0.0]],
            rest_normals: vec![[0.0, 0.0, 1.0]],
            weights: vec![SkinWeight::default()],
            clips: Vec::new(),
            skin_mode: SkinMode::Linear,
        }
    }

    fn unit_actor_space() -> ActorSpace {
        ActorSpace {
            middle: [0.0, 0.0, 0.90],
            turn: [0.0, 0.0, 0.0, 1.0],
            size: [0.6, 0.4, 1.8],
            mesh_middle: [0.0, 0.0, 0.90],
            mesh_size: [0.6, 0.4, 1.8],
        }
    }

    #[test]
    fn pinch_plate_and_coin_stay_closed_without_penetration() {
        let skel = synthetic_hand_skeleton();
        let rig = HandRig::discover(&skel, Side::Right).expect("discover right hand");
        let space = unit_actor_space();
        let (_, base_w) = skel.eval_locals_and_worlds_with_ik(None, 0.0, false, &[]);

        // Thin 6 mm glass plate in front of figure (let ergonomic auto-choice pick the natural edge!)
        let plate = PropSurface::from_box([0.22, 0.35, 1.12], [0.0, 0.0, 0.0, 1.0], [0.24, 0.006, 0.18]);
        let choice = choose_hold_auto(&skel, &plate, &space, &base_w, Some(Side::Right), None, Some(Grip::Pinch), None)
            .expect("auto pinch");
        let anchor = choice.anchor;
        let (wrist_w, _) = wrist_target_for_grip(&rig, Grip::Pinch, &anchor, 1.0);
        let sh_w = space.mesh_to_world(mat4_pos(&base_w[rig.upper_arm as usize]));
        let pole_w = add(add(scale(sh_w, 0.5), scale(wrist_w, 0.5)), rotate(space.turn, choice.pole_local_offset));
        let mut ik_c = IkConstraint::two_bone("hand_R", space.world_to_mesh(wrist_w));
        ik_c.pole = Some(space.world_to_mesh(pole_w));
        let ik = skel.resolve_ik(&ik_c).expect("resolve arm ik");
        let (_, worlds_ik) = skel.eval_locals_and_worlds_with_ik(None, 0.0, false, &[ik.clone()]);
        let solved = solve_hand_pose(&skel, &rig, Grip::Pinch, &anchor, &plate, &space, &worlds_ik, 0.0);

        // Apply solved rotations as a baked layer (forearm twist + wrist + fingers post-IK) and audit!
        let channels: Vec<Channel> = solved
            .local_rotations
            .iter()
            .map(|&(node, q)| Channel {
                node,
                interpolation: Interpolation::Linear,
                times: vec![0.0, 1.0],
                values: Track::Rotation(vec![q, q]),
            })
            .collect();
        let clip = Clip { name: "pinch_plate".into(), duration: 1.0, channels };
        let (_, worlds) = skel.eval_locals_and_worlds_with_ik_and_layers(
            None, 0.0, false, &[ik], &[(&clip, 0.5, 1.0)],
        );

        let audit = audit_hand_contact(&skel, &rig, Grip::Pinch, &worlds, &space, &plate, wrist_w);
        assert!(
            audit.max_penetration_mm <= 1.2,
            "plate pinch penetrated by {} mm ({:?})",
            audit.max_penetration_mm,
            audit.deepest_finger
        );
        assert!(
            audit.min_gap_mm <= 3.0,
            "plate pinch stopped short by {} mm",
            audit.min_gap_mm
        );
        assert!(audit.reach_shortfall_mm <= 0.1, "plate was out of reach");
        assert!(
            audit.wrist_over_deg <= 0.1,
            "plate pinch exceeded wrist limits by {} deg (bend={}, side={})",
            audit.wrist_over_deg,
            audit.wrist_bend_deg,
            audit.wrist_side_deg
        );
        assert!(
            audit.opposing_contacts,
            "plate pinch should have opposing thumb/finger contacts (count={}, dot={})",
            audit.contact_count,
            audit.best_opposition_dot
        );

        // Verify glTF clip layer round-trip and frame-40 determinism!
        let glb = write_clip_glb(&skel, &clip);
        let read_back = read_clip_glb(&glb, &skel, Some("pinch_plate")).expect("read clip glb");
        assert_eq!(read_back.channels.len(), clip.channels.len());
        let (mut l2, mut w2) = skel.eval_locals_and_worlds_with_ik(None, 0.0, false, &[]);
        let (mut l3, mut w3) = skel.eval_locals_and_worlds_with_ik(None, 0.0, false, &[]);
        skel.apply_clip_layer(&mut l2, &mut w2, &read_back, 0.5, 1.0);
        skel.apply_clip_layer(&mut l3, &mut w3, &read_back, 0.5, 1.0);
        assert_eq!(w2, w3, "single frame evaluation must be deterministic");
    }

    #[test]
    fn fist_rope_and_flat_armrest_touch_surface_cleanly() {
        let skel = synthetic_hand_skeleton();
        let rig = HandRig::discover(&skel, Side::Right).expect("discover right hand");
        let space = unit_actor_space();
        let (_, base_w) = skel.eval_locals_and_worlds_with_ik(None, 0.0, false, &[]);
        let sh_w = space.mesh_to_world(mat4_pos(&base_w[rig.upper_arm as usize]));

        // Vertical 26 mm rope in front of hero
        let rope = PropSurface::from_box([0.20, 0.34, 1.15], [0.0, 0.0, 0.0, 1.0], [0.026, 0.026, 1.2]);
        assert!(matches!(rope, PropSurface::Cylinder { .. }), "rope should detect as cylinder");
        let ch_r = choose_hold_auto(&skel, &rope, &space, &base_w, Some(Side::Right), None, Some(Grip::Fist), None)
            .expect("auto rope fist");
        let (rw, _) = wrist_target_for_grip(&rig, Grip::Fist, &ch_r.anchor, 1.0);
        let pole_r = add(add(scale(sh_w, 0.5), scale(rw, 0.5)), rotate(space.turn, ch_r.pole_local_offset));
        let mut ik_rc = IkConstraint::two_bone("hand_R", space.world_to_mesh(rw));
        ik_rc.pole = Some(space.world_to_mesh(pole_r));
        let ik_r = skel.resolve_ik(&ik_rc).expect("arm ik");
        let (_, worlds_r) = skel.eval_locals_and_worlds_with_ik(None, 0.0, false, &[ik_r.clone()]);
        let s_r = solve_hand_pose(&skel, &rig, Grip::Fist, &ch_r.anchor, &rope, &space, &worlds_r, 0.0);
        let clip_r = Clip {
            name: "rope_fist".into(),
            duration: 1.0,
            channels: s_r.local_rotations.iter().map(|&(node, q)| Channel {
                node,
                interpolation: Interpolation::Linear,
                times: vec![0.0, 1.0],
                values: Track::Rotation(vec![q, q]),
            }).collect(),
        };
        let (_, worlds_rf) = skel.eval_locals_and_worlds_with_ik_and_layers(None, 0.0, false, &[ik_r], &[(&clip_r, 0.5, 1.0)]);
        let audit_r = audit_hand_contact(&skel, &rig, Grip::Fist, &worlds_rf, &space, &rope, rw);
        assert!(audit_r.max_penetration_mm <= 1.2, "rope fist pen {} mm", audit_r.max_penetration_mm);
        assert!(audit_r.min_gap_mm <= 3.0, "rope fist gap {} mm", audit_r.min_gap_mm);
        assert!(audit_r.wrist_over_deg <= 0.1, "rope fist wrist over {} deg", audit_r.wrist_over_deg);
        assert!(audit_r.opposing_contacts, "rope fist should have opposing contacts (dot={})", audit_r.best_opposition_dot);

        // Flat chair armrest beside hip
        let armrest = PropSurface::from_box([0.28, 0.24, 0.96], [0.0, 0.0, 0.0, 1.0], [0.07, 0.36, 0.04]);
        let ch_a = choose_hold_auto(&skel, &armrest, &space, &base_w, Some(Side::Right), Some("top"), Some(Grip::Flat), None)
            .expect("auto armrest flat");
        let (aw, _) = wrist_target_for_grip(&rig, Grip::Flat, &ch_a.anchor, 1.0);
        let pole_a = add(add(scale(sh_w, 0.5), scale(aw, 0.5)), rotate(space.turn, ch_a.pole_local_offset));
        let mut ik_ac = IkConstraint::two_bone("hand_R", space.world_to_mesh(aw));
        ik_ac.pole = Some(space.world_to_mesh(pole_a));
        let ik_a = skel.resolve_ik(&ik_ac).expect("arm ik");
        let (_, worlds_a) = skel.eval_locals_and_worlds_with_ik(None, 0.0, false, &[ik_a]);
        let s_a = solve_hand_pose(&skel, &rig, Grip::Flat, &ch_a.anchor, &armrest, &space, &worlds_a, 0.0);
        assert!(s_a.max_penetration_mm <= 1.2, "armrest flat pen {} mm", s_a.max_penetration_mm);
        assert!(s_a.contact_gap_mm <= 3.0, "armrest flat gap {} mm", s_a.contact_gap_mm);
    }

    #[test]
    fn zero_weight_layer_is_bit_identical_to_base_clip() {
        let skel = synthetic_hand_skeleton();
        let (l0, w0) = skel.eval_locals_and_worlds_with_ik(None, 0.0, false, &[]);
        let mut l1 = l0.clone();
        let mut w1 = w0.clone();
        let clip = Clip {
            name: "test".into(),
            duration: 1.0,
            channels: vec![Channel {
                node: 3,
                interpolation: Interpolation::Linear,
                times: vec![0.0, 1.0],
                values: Track::Rotation(vec![[0.0, 0.7071068, 0.0, 0.7071068]; 2]),
            }],
        };
        skel.apply_clip_layer(&mut l1, &mut w1, &clip, 0.5, 0.0);
        assert_eq!(l0, l1);
        assert_eq!(w0, w1);
    }

    #[test]
    fn auto_choice_derives_grip_from_shape_and_body_helps_long_reach() {
        let skel = synthetic_hand_skeleton();
        let rig = HandRig::discover(&skel, Side::Right).expect("discover right hand");
        let space = unit_actor_space();
        let (base_l, base_w) = skel.eval_locals_and_worlds_with_ik(None, 0.0, false, &[]);

        // Five unseen shapes: plate, stick, cup, ball, book -> purely from geometry!
        let plate = PropSurface::from_box([0.22, 0.36, 1.12], [0.0, 0.0, 0.0, 1.0], [0.22, 0.006, 0.16]);
        let c_plate = choose_hold_auto(&skel, &plate, &space, &base_w, None, None, None, None).unwrap();
        assert_eq!(c_plate.grip, Grip::Pinch);
        assert!(c_plate.reason.contains("pinch"));

        let stick = PropSurface::from_box([0.22, 0.36, 1.12], [0.0, 0.0, 0.0, 1.0], [0.026, 0.026, 0.70]);
        let c_stick = choose_hold_auto(&skel, &stick, &space, &base_w, None, None, None, None).unwrap();
        assert_eq!(c_stick.grip, Grip::Fist);

        let cup = PropSurface::from_box([0.22, 0.36, 1.12], [0.0, 0.0, 0.0, 1.0], [0.080, 0.080, 0.095]);
        let c_cup = choose_hold_auto(&skel, &cup, &space, &base_w, None, None, None, None).unwrap();
        assert_eq!(c_cup.grip, Grip::Fist);

        let ball = PropSurface::from_box([0.22, 0.36, 1.12], [0.0, 0.0, 0.0, 1.0], [0.090, 0.090, 0.090]);
        let c_ball = choose_hold_auto(&skel, &ball, &space, &base_w, None, None, None, None).unwrap();
        assert_eq!(c_ball.grip, Grip::Fist);

        let book = PropSurface::from_box([0.22, 0.36, 1.12], [0.0, 0.0, 0.0, 1.0], [0.16, 0.22, 0.030]);
        let c_book = choose_hold_auto(&skel, &book, &space, &base_w, None, None, None, None).unwrap();
        assert_eq!(c_book.grip, Grip::Pinch);

        // Long reach slightly beyond pure arm length (0.54 m): body help moves shoulder closer!
        let far_target = [0.22, 0.56, 1.25];
        let help = solve_body_reach_help(&skel, &rig, &base_l, &base_w, &space, far_target, 1.0);
        assert!(!help.is_empty(), "body should lean/protract when reaching past 88% arm length");
        let clip = Clip {
            name: "help".into(),
            duration: 1.0,
            channels: help
                .iter()
                .map(|&(node, q)| Channel {
                    node,
                    interpolation: Interpolation::Linear,
                    times: vec![0.0, 1.0],
                    values: Track::Rotation(vec![q, q]),
                })
                .collect(),
        };
        let sh_before = space.mesh_to_world(mat4_pos(&base_w[rig.upper_arm as usize]));
        let (_, w_after) = skel.eval_locals_and_worlds_with_ik_and_layers(None, 0.0, false, &[], &[(&clip, 0.5, 1.0)]);
        let sh_after = space.mesh_to_world(mat4_pos(&w_after[rig.upper_arm as usize]));
        assert!(
            len3(sub(far_target, sh_after)) < len3(sub(far_target, sh_before)) - 0.02,
            "trunk/clavicle help should bring shoulder closer to far target"
        );
    }
}
