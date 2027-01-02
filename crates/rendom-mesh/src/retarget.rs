//! UE-style skeletal animation retargeting across rigs of different proportions and bone counts.
//!
//! All internal math operates in `f64` in engine axes (`+X` right, `-Y` front / `+Y` character forward,
//! `+Z` up) and reuses [`crate::ik`] solvers directly for foot locking and optional hand contact targets.

#[path = "retarget_clearance.rs"]
mod clearance;

mod gait;
pub use gait::{ClipGait, FootContact, GaitLeg, GaitRig};

#[path = "retarget_joints.rs"]
pub mod joints;

use crate::ik::{
    DEFAULT_LOOK_AT_AIM_AXIS, DEFAULT_LOOK_AT_MAX_ANGLE_DEG, IkKind, ResolvedIk, nearest_bones,
    solve_two_bone_with_reach,
};
use crate::skin::{
    BoneMatrix, Mat4d, ONE_D, Skeleton, bone_to_mat4d, mat4d_to_bone, mul_d, quat_to_gltf,
    trs_to_mat4d, vec_to_gltf,
};
use rendom_core::math::{Turn, Vec3};
use rendom_core::{Error, Failure};
use serde::{Deserialize, Serialize};
use serde_json::value::{RawValue, to_raw_value};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

/// Schema identifier for serialized retarget map JSON files.
pub const RETARGET_MAP_SCHEMA: &str = "rendom.retarget/1";

/// Canonical 17-chain humanoid skeleton layout (shared-motion bone names in parent-to-child order).
pub const CANONICAL_CHAINS: &[(&str, &[&str])] = &[
    ("root", &["root"]),
    ("spine", &["pelvis", "spine_mid", "chest"]),
    ("neck_head", &["neck", "head"]),
    ("arm_L", &["clavicle_L", "upper_arm_L", "forearm_L", "hand_L"]),
    ("leg_L", &["thigh_L", "shin_L", "foot_L", "toe_L"]),
    ("thumb_L", &["thumb_01_L", "thumb_02_L", "thumb_03_L"]),
    ("index_L", &["index_01_L", "index_02_L", "index_03_L"]),
    ("middle_L", &["middle_01_L", "middle_02_L", "middle_03_L"]),
    ("ring_L", &["ring_01_L", "ring_02_L", "ring_03_L"]),
    ("pinky_L", &["pinky_01_L", "pinky_02_L", "pinky_03_L"]),
    ("arm_R", &["clavicle_R", "upper_arm_R", "forearm_R", "hand_R"]),
    ("leg_R", &["thigh_R", "shin_R", "foot_R", "toe_R"]),
    ("thumb_R", &["thumb_01_R", "thumb_02_R", "thumb_03_R"]),
    ("index_R", &["index_01_R", "index_02_R", "index_03_R"]),
    ("middle_R", &["middle_01_R", "middle_02_R", "middle_03_R"]),
    ("ring_R", &["ring_01_R", "ring_02_R", "ring_03_R"]),
    ("pinky_R", &["pinky_01_R", "pinky_02_R", "pinky_03_R"]),
];

/// Default foot plant speed threshold (m/s in source rig space).
pub const DEFAULT_PLANT_SPEED: f32 = 0.15;
/// Default foot plant height tolerance above rest/ground ankle height (m in source rig space).
pub const DEFAULT_PLANT_HEIGHT: f32 = 0.04;
/// Default blend window (seconds) smoothly easing into/out of foot plant locks.
const PLANT_BLEND_SECONDS: f32 = 0.06;
const PELVIS_SMOOTH_SECONDS: f32 = 0.085;
/// Pre-analysis sample rate (Hz) for deterministic foot plant interval detection.
const PLANT_SAMPLE_HZ: f32 = 60.0;
const PLANT_ROLL_BLEND_SECONDS: f32 = 0.17;

/// Optional hand IK goal mode.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HandIkMode {
    /// Pure FK retargeted arm (no hand position IK override).
    #[default]
    None,
    /// Drive the target hand toward the source hand's world position scaled by the hip-height ratio.
    SourceScaled,
    /// Drive the target hand toward an explicit contact point in skeleton local space (engine axes).
    World(Vec3),
}

/// Which IK solver to use when a hand contact goal is active.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HandSolver {
    /// Two-bone analytic IK on `[upper, lower, hand]` (or FABRIK when a 4+ bone chain is requested).
    #[default]
    Auto,
    /// Analytic two-bone IK via [`crate::ik::IkKind::TwoBone`].
    TwoBone,
    /// Iterative FABRIK via [`crate::ik::IkKind::Fabrik`].
    Fabrik,
}

/// Per-hand IK settings.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HandIkConfig {
    #[serde(default)]
    pub left: HandIkMode,
    #[serde(default)]
    pub right: HandIkMode,
    #[serde(default)]
    pub solver: HandSolver,
}

/// Maximum toe flex, as one limit in both directions or [up, down] in degrees.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ToeBendLimit {
    Symmetric(f32),
    UpDown([f32; 2]),
}

impl Default for ToeBendLimit {
    fn default() -> Self {
        Self::UpDown([30.0, 8.0])
    }
}

impl ToeBendLimit {
    fn limits(self) -> [f64; 2] {
        match self {
            Self::Symmetric(angle) => [f64::from(angle); 2],
            Self::UpDown(angles) => angles.map(f64::from),
        }
    }
}

/// Retarget IK goal configuration (stored in [`RetargetMap`] and customizable via override JSON).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RetargetIkConfig {
    /// Enable analytic two-bone IK on paired legs (default `true`).
    #[serde(default = "default_true")]
    pub feet: bool,
    /// Lock ground-space foot plants when foot IK is enabled (default `true`).
    #[serde(default = "default_true")]
    pub plant_lock: bool,
    /// Ground travel to restore to an in-place source clip, in engine XY meters per second.
    #[serde(default)]
    pub source_velocity: [f32; 2],
    /// Source foot speed threshold (m/s) below which a low foot is considered planted.
    #[serde(default = "default_plant_speed")]
    pub plant_speed: f32,
    /// Height above source ankle rest/ground height (m) within which a slow foot is planted.
    #[serde(default = "default_plant_height")]
    pub plant_height: f32,
    /// Maximum leg extension as a fraction of thigh plus shin length (default 1.0).
    #[serde(default = "default_leg_reach")]
    pub leg_reach: f32,
    /// Minimum gap between lower-leg surfaces, in millimetres. Zero disables clearance.
    #[serde(default, skip_serializing_if = "zero_gap")]
    pub leg_gap_mm: f32,
    /// Manual sole pitch correction in degrees for left/right. Null estimates from the clip.
    #[serde(default)]
    pub foot_pitch_degrees: [Option<f32>; 2],
    /// Maximum toe flex in degrees, as a scalar or [up, down]. Zero keeps the bind pose.
    #[serde(default)]
    pub toe_bend_max_degrees: ToeBendLimit,
    /// Fraction of recorded side roll retained in contact (0 levels the sole across).
    #[serde(default)]
    pub planted_side_roll: f32,
    /// Gently curl unmapped target fingers into a half-closed resting hand (palm facing thigh).
    #[serde(default)]
    pub relax_hands: bool,
    /// Optional hand contact IK settings.
    #[serde(default)]
    pub hands: HandIkConfig,
}

fn zero_gap(gap: &f32) -> bool {
    *gap == 0.0
}

fn default_leg_reach() -> f32 {
    1.0
}

fn default_true() -> bool {
    true
}

fn default_plant_speed() -> f32 {
    DEFAULT_PLANT_SPEED
}

fn default_plant_height() -> f32 {
    DEFAULT_PLANT_HEIGHT
}

impl Default for RetargetIkConfig {
    fn default() -> Self {
        Self {
            feet: true,
            plant_lock: true,
            source_velocity: [0.0; 2],
            plant_speed: DEFAULT_PLANT_SPEED,
            plant_height: DEFAULT_PLANT_HEIGHT,
            leg_reach: default_leg_reach(),
            leg_gap_mm: 0.0,
            foot_pitch_degrees: [None; 2],
            toe_bend_max_degrees: ToeBendLimit::default(),
            planted_side_roll: 0.0,
            relax_hands: false,
            hands: HandIkConfig::default(),
        }
    }
}

/// Optional JSON override file passed to `rendom retarget map --override FILE`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RetargetOverride {
    /// Force or replace bone lists for source chains (empty list deletes the chain).
    #[serde(default)]
    pub source_chains: BTreeMap<String, Vec<String>>,
    /// Force or replace bone lists for target chains (empty list deletes the chain).
    #[serde(default)]
    pub target_chains: BTreeMap<String, Vec<String>>,
    /// Rename detected chains (`old_name -> new_name`) on both skeletons.
    #[serde(default)]
    pub rename_chains: BTreeMap<String, String>,
    /// Override IK goal parameters (foot plant lock & optional hand contact targets).
    #[serde(default)]
    pub ik: Option<RetargetIkConfig>,
}

/// Per-target-bone rest alignment quaternion `[x, y, z, w]` in engine world space and angle in degrees.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RestOffset {
    pub bone: String,
    pub rotation: Turn,
    pub angle_deg: f32,
}

/// One paired chain between source and target skeletons.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChainMapping {
    pub name: String,
    pub source: Vec<String>,
    pub target: Vec<String>,
    /// Per-target-bone world-space rest alignment quaternion aligning target rest pose to source rest pose.
    pub rest_offsets: Vec<RestOffset>,
}

/// Complete serialized skeleton retarget map produced by `rendom retarget map`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetargetMap {
    pub schema: String,
    pub source_canonical: bool,
    pub target_canonical: bool,
    pub source_root: Option<String>,
    pub target_root: Option<String>,
    pub source_pelvis: Option<String>,
    pub target_pelvis: Option<String>,
    pub source_hip_height: f32,
    pub target_hip_height: f32,
    pub hip_height_ratio: f32,
    /// Horizontal yaw rotation (degrees around +Z) aligning source facing direction to target facing direction.
    #[serde(default)]
    pub facing_yaw_deg: f32,
    pub chains: Vec<ChainMapping>,
    pub unmapped_source: Vec<String>,
    pub unmapped_target: Vec<String>,
    #[serde(default)]
    pub ik: RetargetIkConfig,
}

/// Quantitative quality metrics for one retargeted clip.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetargetMetrics {
    pub frames: usize,
    pub planted_frames_l: usize,
    pub planted_frames_r: usize,
    pub foot_skate_l_max_mm: f32,
    pub foot_skate_l_mean_mm: f32,
    pub foot_skate_r_max_mm: f32,
    pub foot_skate_r_mean_mm: f32,
    pub foot_release_l_max_mm: Option<f32>,
    pub foot_release_r_max_mm: Option<f32>,
    pub hand_error_l_max_mm: Option<f32>,
    pub hand_error_l_mean_mm: Option<f32>,
    pub hand_l_unreachable_frames: usize,
    pub hand_error_r_max_mm: Option<f32>,
    pub hand_error_r_mean_mm: Option<f32>,
    pub hand_r_unreachable_frames: usize,
    pub left_leg: Option<RetargetLegMetrics>,
    pub right_leg: Option<RetargetLegMetrics>,
    pub pelvis_height_max_mm: f64,
    pub pelvis_height_fit: Option<RetargetHeightFit>,
    pub pelvis_vertical_speed_change_copy: Option<RetargetSpeedChange>,
    pub pelvis_vertical_speed_change_target: Option<RetargetSpeedChange>,
    pub pelvis_horizontal_max_mm: f64,
    pub pelvis_horizontal_step_max_mm: f64,
    pub pelvis_speed_change_copy: Option<RetargetSpeedChange>,
    pub pelvis_speed_change_target: Option<RetargetSpeedChange>,
    pub unmapped_source_count: usize,
    pub unmapped_target_count: usize,
}

/// Foot drift is measured in the ground plane from each plant's lock.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct RetargetLegMetrics {
    pub plants_seconds: Vec<[f32; 2]>,
    pub stance_knee_error_deg: Option<RetargetErrorStats>,
    pub swing_knee_error_deg: Option<RetargetErrorStats>,
    pub foot_pitch_degrees: f64,
    pub toe_neutral_degrees: Option<f64>,
    pub sole_bend_max_degrees: Option<f64>,
    pub planted_sole_gap: Option<RetargetSoleGap>,
    pub sole_gap_above_5mm: Vec<RetargetGapFrame>,
    pub sole_bend_step_max_degrees: Option<f64>,
    pub source_boot_turn_max_deg: Option<f64>,
    pub target_boot_turn_max_deg: Option<f64>,
    pub source_boot_pitch_step_max_deg: Option<f64>,
    pub target_boot_pitch_step_max_deg: Option<f64>,
    pub source_knee_step_max_deg: f64,
    pub target_knee_step_max_deg: f64,
    pub ankle_drift_max_mm: f64,
    pub toe_drift_max_mm: Option<f64>,
    pub unreachable_frames: usize,
    pub unreachable_frame_indices: Vec<usize>,
    pub stance_misses: Vec<RetargetStanceMiss>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetargetHeightFit {
    pub constant_mm: f64,
    pub min_offset_mm: f64,
    pub max_offset_mm: f64,
    pub max_offset_step_mm: f64,
    pub scaled_source_bob_mm: f64,
    pub target_bob_mm: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetargetSoleGap {
    pub median_mm: f64,
    pub p90_mm: f64,
    pub max_mm: f64,
    pub min_mm: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetargetGapFrame {
    pub frame: usize,
    pub time_seconds: f32,
    pub gap_mm: f64,
}

/// Norm of the change in horizontal velocity, in mm per frame at the measurement rate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetargetSpeedChange {
    pub p95_mm_per_frame: f64,
    pub max_mm_per_frame: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetargetErrorStats {
    pub mean: f64,
    pub max: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetargetStanceMiss {
    pub frame: usize,
    pub time_seconds: f32,
    pub knee_error_deg: f64,
    pub ankle_drift_mm: f64,
    pub toe_drift_mm: Option<f64>,
    pub unreachable: bool,
    pub floor_lift_mm: f64,
    pub sole_gap_mm: Option<f64>,
}

/// One self-judged motion fault found by `rendom retarget` (floating, sliding, crouching knees, or joint range).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetargetIssue {
    pub kind: String,
    pub place: String,
    pub measured: f64,
    pub limit: f64,
    pub unit: String,
    pub detail: String,
    pub cure: String,
}

/// Self-judging acceptance verdict returned by `rendom retarget clip` and `rendom retarget joints`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetargetVerdict {
    pub accepted: bool,
    pub summary: String,
    pub max_sole_gap_mm: f64,
    pub max_sole_penetration_mm: f64,
    pub max_foot_slide_mm: f64,
    pub min_knee_bend_l_deg: Option<f64>,
    pub min_knee_bend_r_deg: Option<f64>,
    /// Maximum lateral roll error (degrees) of the `pelvis -> neck` trunk line against the
    /// recording (or lateral lean drift in standalone `retarget check`). Limit: 2.0 deg.
    #[serde(default)]
    pub max_trunk_roll_error_deg: Option<f64>,
    pub issues: Vec<RetargetIssue>,
}

fn error_stats(values: &[f64]) -> Option<RetargetErrorStats> {
    (!values.is_empty()).then(|| RetargetErrorStats {
        mean: values.iter().sum::<f64>() / values.len() as f64,
        max: values.iter().copied().fold(0.0, f64::max),
    })
}

fn ground_mm(a: V3, b: V3) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1]) * 1000.0
}

// ---------------------------------------------------------------------------
// Double-precision linear algebra helpers (self-contained, NaN-safe)
// ---------------------------------------------------------------------------

type V3 = [f64; 3];
type Q4 = [f64; 4]; // [x, y, z, w]

const Q_ID: Q4 = [0.0, 0.0, 0.0, 1.0];

#[inline]
fn v_add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn v_sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn v_scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn v_dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn v_cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn v_len(a: V3) -> f64 {
    v_dot(a, a).sqrt()
}

#[inline]
fn v_norm(a: V3) -> Option<V3> {
    let l = v_len(a);
    if l > 1e-12 && l.is_finite() {
        Some(v_scale(a, 1.0 / l))
    } else {
        None
    }
}

#[inline]
fn pos_of(m: &Mat4d) -> V3 {
    [m[3][0], m[3][1], m[3][2]]
}

fn any_perp(u: V3) -> V3 {
    let hint = if u[1].abs() < 0.9 {
        [0.0, 1.0, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let p = v_sub(hint, v_scale(u, v_dot(hint, u)));
    v_norm(p).unwrap_or([1.0, 0.0, 0.0])
}

fn q_norm(q: Q4) -> Q4 {
    let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if l > 1e-15 && l.is_finite() {
        [q[0] / l, q[1] / l, q[2] / l, q[3] / l]
    } else {
        Q_ID
    }
}

fn q_inv(q: Q4) -> Q4 {
    let q = q_norm(q);
    [-q[0], -q[1], -q[2], q[3]]
}

fn q_mul(a: Q4, b: Q4) -> Q4 {
    let [ax, ay, az, aw] = a;
    let [bx, by, bz, bw] = b;
    q_norm([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ])
}

fn q_rot(q: Q4, v: V3) -> V3 {
    let axis = [q[0], q[1], q[2]];
    let t = v_scale(v_cross(axis, v), 2.0);
    v_add(v_add(v, v_scale(t, q[3])), v_cross(axis, t))
}

fn q_from_two_vecs(from: V3, to: V3) -> Q4 {
    let (Some(u), Some(v)) = (v_norm(from), v_norm(to)) else {
        return Q_ID;
    };
    let d = v_dot(u, v).clamp(-1.0, 1.0);
    if d > 1.0 - 1e-12 {
        return Q_ID;
    }
    if d < -1.0 + 1e-12 {
        let axis = any_perp(u);
        return [axis[0], axis[1], axis[2], 0.0];
    }
    let c = v_cross(u, v);
    q_norm([c[0], c[1], c[2], 1.0 + d])
}

fn q_slerp(a: Q4, b: Q4, t: f64) -> Q4 {
    let t = t.clamp(0.0, 1.0);
    let mut cos = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    let sign = if cos < 0.0 {
        cos = -cos;
        -1.0
    } else {
        1.0
    };
    cos = cos.clamp(-1.0, 1.0);
    let (wa, wb) = if cos > 0.999999 {
        (1.0 - t, t)
    } else {
        let angle = cos.acos();
        let sin_a = angle.sin();
        if sin_a.abs() < 1e-12 {
            (1.0 - t, t)
        } else {
            (((1.0 - t) * angle).sin() / sin_a, (t * angle).sin() / sin_a)
        }
    };
    q_norm([
        a[0] * wa + b[0] * wb * sign,
        a[1] * wa + b[1] * wb * sign,
        a[2] * wa + b[2] * wb * sign,
        a[3] * wa + b[3] * wb * sign,
    ])
}

fn q_angle_deg(q: Q4) -> f32 {
    let q = q_norm(q);
    let w = q[3].abs().clamp(-1.0, 1.0);
    (2.0 * w.acos()).to_degrees() as f32
}

fn q_to_turn(q: Q4) -> Turn {
    let q = q_norm(q);
    let q = if q[3] < 0.0 {
        [-q[0], -q[1], -q[2], -q[3]]
    } else {
        q
    };
    [q[0] as f32, q[1] as f32, q[2] as f32, q[3] as f32]
}

fn turn_to_q(t: Turn) -> Q4 {
    q_norm([f64::from(t[0]), f64::from(t[1]), f64::from(t[2]), f64::from(t[3])])
}

fn mat3_to_q(m: &[[f64; 3]; 3]) -> Q4 {
    let m00 = m[0][0];
    let m01 = m[1][0];
    let m02 = m[2][0];
    let m10 = m[0][1];
    let m11 = m[1][1];
    let m12 = m[2][1];
    let m20 = m[0][2];
    let m21 = m[1][2];
    let m22 = m[2][2];
    let trace = m00 + m11 + m22;
    let q = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        [(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s]
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
        [0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s]
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
        [(m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s]
    } else {
        let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
        [(m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s]
    };
    q_norm(q)
}

/// Extracts pure orthonormal rotation quaternion from a `Mat4d` (handling non-unit scale safely).
fn world_rot(m: &Mat4d) -> Q4 {
    let c0 = [m[0][0], m[0][1], m[0][2]];
    let c1 = [m[1][0], m[1][1], m[1][2]];
    let c2 = [m[2][0], m[2][1], m[2][2]];
    let x = v_norm(c0).unwrap_or([1.0, 0.0, 0.0]);
    let y_raw = v_sub(c1, v_scale(x, v_dot(c1, x)));
    let y = v_norm(y_raw).unwrap_or_else(|| any_perp(x));
    let mut z = v_cross(x, y);
    if v_dot(z, c2) < 0.0 {
        z = v_scale(z, -1.0);
    }
    mat3_to_q(&[x, y, z])
}

/// Decomposes a local `Mat4d` into `(translation, rotation, scale)` in engine axes.
fn decompose_trs(m: &Mat4d) -> (Vec3, Turn, Vec3) {
    let t = [m[3][0] as f32, m[3][1] as f32, m[3][2] as f32];
    let c0 = [m[0][0], m[0][1], m[0][2]];
    let c1 = [m[1][0], m[1][1], m[1][2]];
    let c2 = [m[2][0], m[2][1], m[2][2]];
    let sx = v_len(c0);
    let sy = v_len(c1);
    let mut sz = v_len(c2);
    let det = v_dot(c0, v_cross(c1, c2));
    if det < 0.0 {
        sz = -sz;
    }
    let rx = if sx > 1e-12 { v_scale(c0, 1.0 / sx) } else { [1.0, 0.0, 0.0] };
    let ry = if sy > 1e-12 { v_scale(c1, 1.0 / sy) } else { [0.0, 1.0, 0.0] };
    let rz = if sz.abs() > 1e-12 { v_scale(c2, 1.0 / sz) } else { [0.0, 0.0, 1.0] };
    let q = mat3_to_q(&[rx, ry, rz]);
    (t, q_to_turn(q), [sx as f32, sy as f32, sz as f32])
}

fn eval_worlds_from_locals(skel: &Skeleton, locals: &[Mat4d]) -> Vec<Mat4d> {
    let mut worlds = vec![ONE_D; skel.nodes.len()];
    for (i, node) in skel.nodes.iter().enumerate() {
        worlds[i] = match node.parent {
            Some(p) => mul_d(&worlds[p as usize], &locals[i]),
            None => locals[i],
        };
    }
    worlds
}

fn recompute_worlds_from(skel: &Skeleton, locals: &[Mat4d], worlds: &mut [Mat4d], start: usize) {
    for i in start..skel.nodes.len() {
        worlds[i] = match skel.nodes[i].parent {
            Some(p) => mul_d(&worlds[p as usize], &locals[i]),
            None => locals[i],
        };
    }
}

fn inv_rigid_pos(parent_w: &Mat4d, world_pos: V3) -> V3 {
    // Handles scale + rotation cleanly for parent world -> local translation.
    let rel = v_sub(world_pos, pos_of(parent_w));
    let c0 = [parent_w[0][0], parent_w[0][1], parent_w[0][2]];
    let c1 = [parent_w[1][0], parent_w[1][1], parent_w[1][2]];
    let c2 = [parent_w[2][0], parent_w[2][1], parent_w[2][2]];
    let d0 = v_dot(c0, c0);
    let d1 = v_dot(c1, c1);
    let d2 = v_dot(c2, c2);
    [
        if d0 > 1e-12 { v_dot(c0, rel) / d0 } else { rel[0] },
        if d1 > 1e-12 { v_dot(c1, rel) / d1 } else { rel[1] },
        if d2 > 1e-12 { v_dot(c2, rel) / d2 } else { rel[2] },
    ]
}

fn node_depth(skel: &Skeleton, idx: usize) -> usize {
    let mut d = 0usize;
    let mut cur = idx;
    while let Some(p) = skel.nodes[cur].parent {
        d += 1;
        cur = p as usize;
        if d > skel.nodes.len() {
            break;
        }
    }
    d
}

fn find_node(skel: &Skeleton, name: &str) -> Option<usize> {
    if let Some(j) = skel.joints.iter().find(|j| j.name == name) {
        return Some(j.node as usize);
    }
    if let Some(i) = skel.nodes.iter().position(|n| n.name == name) {
        return Some(i);
    }
    if let Some(j) = skel.joints.iter().find(|j| j.name.eq_ignore_ascii_case(name)) {
        return Some(j.node as usize);
    }
    skel.nodes.iter().position(|n| n.name.eq_ignore_ascii_case(name))
}

fn require_node(skel: &Skeleton, name: &str, side_label: &str) -> Result<usize, Error> {
    if let Some(idx) = find_node(skel, name) {
        return Ok(idx);
    }
    let available = skel.bone_names();
    let near = nearest_bones(name, &available, 4);
    let hint = if near.is_empty() {
        format!("inspect {side_label} bones with `rendom scene ik show`")
    } else {
        format!("nearest {side_label} bones: {}", near.join(", "))
    };
    Err(Error::new(
        Failure::NotFound,
        "retarget.unknown_bone",
        format!("unknown {side_label} bone \"{name}\""),
        hint,
    ))
}

// ---------------------------------------------------------------------------
// Bone name classification & canonical contract detection
// ---------------------------------------------------------------------------

/// Returns `true` if `skel` contains every bone of the canonical 17-chain humanoid layout.
pub fn matches_canonical_contract(skel: &Skeleton) -> bool {
    let names: BTreeSet<&str> = skel
        .joints
        .iter()
        .map(|j| j.name.as_str())
        .chain(skel.nodes.iter().map(|n| n.name.as_str()))
        .collect();
    CANONICAL_CHAINS
        .iter()
        .all(|(_, bones)| bones.iter().all(|b| names.contains(b)))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Side {
    Left,
    Right,
    Center,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ArmSlot {
    Clavicle = 0,
    Upper = 1,
    Lower = 2,
    Hand = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum LegSlot {
    Thigh = 0,
    Shin = 1,
    Foot = 2,
    Toe = 3,
}

fn tokenize_bone(raw: &str) -> Vec<String> {
    let mut s = raw.trim();
    // Strip common rig namespace prefixes (never strip `sk_` so skirt/cloth bones stay unmapped).
    for prefix in [
        "mixamorig:",
        "mixamorig_",
        "mixamorig1:",
        "mixamorig2:",
        "bip01_",
        "bip001_",
        "valvebiped_",
        "cc_base_",
        "def-",
        "def_",
        "org-",
        "mch-",
        "jnt_",
        "bn_",
        "bone_",
        "rig_",
    ] {
        if s.len() > prefix.len() && s[..prefix.len()].eq_ignore_ascii_case(prefix) {
            s = &s[prefix.len()..];
            break;
        }
    }
    // Split on delimiters AND camelCase / digit boundaries.
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = s.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        if matches!(c, '_' | '-' | '.' | ':' | '/' | ' ') {
            if !cur.is_empty() {
                tokens.push(cur.to_ascii_lowercase());
                cur.clear();
            }
            continue;
        }
        let split_camel = !cur.is_empty()
            && c.is_ascii_uppercase()
            && chars
                .get(i.wrapping_sub(1))
                .is_some_and(|p| p.is_ascii_lowercase() || p.is_ascii_digit());
        if split_camel {
            tokens.push(cur.to_ascii_lowercase());
            cur.clear();
        }
        cur.push(c);
    }
    if !cur.is_empty() {
        tokens.push(cur.to_ascii_lowercase());
    }
    tokens
}

fn detect_side(tokens: &[String]) -> (Side, Vec<String>) {
    let mut side = Side::Center;
    let mut rest = Vec::with_capacity(tokens.len());
    for tok in tokens {
        match tok.as_str() {
            "l" | "left" | "lt" => side = Side::Left,
            "r" | "right" | "rt" => side = Side::Right,
            _ => rest.push(tok.clone()),
        }
    }
    // Handle merged suffixes/prefixes like `leftarm`, `rightupleg`, `lhand`, `rfoot`.
    if side == Side::Center && rest.len() == 1 {
        let one = &rest[0];
        if let Some(tail) = one.strip_prefix("left")
            && !tail.is_empty()
        {
            return (Side::Left, vec![tail.to_owned()]);
        }
        if let Some(tail) = one.strip_prefix("right")
            && !tail.is_empty()
        {
            return (Side::Right, vec![tail.to_owned()]);
        }
    }
    (side, rest)
}

fn classify_arm_slot(name: &str) -> Option<ArmSlot> {
    let tokens = tokenize_bone(name);
    let (_, rest) = detect_side(&tokens);
    let joined = rest.join("");
    let no_digits: String = joined.chars().filter(|c| !c.is_ascii_digit()).collect();
    if matches!(no_digits.as_str(), "clavicle" | "collar" | "shoulder" | "clav") {
        return Some(ArmSlot::Clavicle);
    }
    if matches!(
        no_digits.as_str(),
        "upperarm" | "uarm" | "uparm" | "arm" | "bicep" | "humerus" | "armupper"
    ) {
        return Some(ArmSlot::Upper);
    }
    if matches!(
        no_digits.as_str(),
        "forearm" | "farm" | "lowerarm" | "lowarm" | "loarm" | "elbow" | "ulna" | "radius" | "armlower"
    ) {
        return Some(ArmSlot::Lower);
    }
    if matches!(no_digits.as_str(), "hand" | "wrist" | "palm") {
        return Some(ArmSlot::Hand);
    }
    None
}

fn classify_leg_slot(name: &str) -> Option<LegSlot> {
    let tokens = tokenize_bone(name);
    let (_, rest) = detect_side(&tokens);
    let joined = rest.join("");
    let no_digits: String = joined.chars().filter(|c| !c.is_ascii_digit()).collect();
    if matches!(
        no_digits.as_str(),
        "thigh" | "upleg" | "upperleg" | "uleg" | "femur" | "legupper"
    ) {
        return Some(LegSlot::Thigh);
    }
    if matches!(
        no_digits.as_str(),
        "shin" | "calf" | "lowerleg" | "lowleg" | "loleg" | "leg" | "knee" | "tibia" | "leglower"
    ) {
        return Some(LegSlot::Shin);
    }
    if matches!(no_digits.as_str(), "foot" | "ankle" | "heel") {
        return Some(LegSlot::Foot);
    }
    if matches!(no_digits.as_str(), "toe" | "toebase" | "toes" | "ball" | "foottoe") {
        return Some(LegSlot::Toe);
    }
    None
}

fn is_pelvis_name(name: &str) -> bool {
    let tokens = tokenize_bone(name);
    let (side, rest) = detect_side(&tokens);
    if side != Side::Center {
        return false;
    }
    let joined = rest.join("");
    let no_digits: String = joined.chars().filter(|c| !c.is_ascii_digit()).collect();
    matches!(no_digits.as_str(), "pelvis" | "hips" | "hip" | "cog")
}

/// Classifies one bone name into a canonical chain name (one of the 17 canonical chains), or `None`.
fn classify_bone_chain(name: &str) -> Option<&'static str> {
    let tokens = tokenize_bone(name);
    if tokens.is_empty() {
        return None;
    }
    // Reject obvious cloth / prop / scarf / skirt prefixes immediately.
    if matches!(
        tokens[0].as_str(),
        "sk" | "skirt" | "scarf" | "coat" | "cloak" | "cape" | "tail" | "lantern" | "prop" | "weapon" | "hair"
    ) {
        return None;
    }
    let (side, rest) = detect_side(&tokens);
    let joined = rest.join("");
    let no_digits: String = joined.chars().filter(|c| !c.is_ascii_digit()).collect();

    // Fingers first (so `handthumb1` is classified as thumb, not hand).
    if side != Side::Center {
        let finger_base = no_digits.strip_prefix("hand").unwrap_or(&no_digits);
        let finger_base = finger_base.strip_prefix("finger").unwrap_or(finger_base);
        let finger_chain = match finger_base {
            "thumb" | "pollex" => Some(("thumb_L", "thumb_R")),
            "index" | "pointer" => Some(("index_L", "index_R")),
            "middle" | "mid" => Some(("middle_L", "middle_R")),
            "ring" => Some(("ring_L", "ring_R")),
            "pinky" | "little" | "pinkie" => Some(("pinky_L", "pinky_R")),
            _ => None,
        };
        if let Some((l, r)) = finger_chain {
            return Some(if side == Side::Left { l } else { r });
        }
    }

    // Center chains: root, spine (pelvis..chest), neck_head.
    if side == Side::Center {
        if matches!(no_digits.as_str(), "root" | "armature" | "master" | "rigroot") {
            return Some("root");
        }
        if matches!(
            no_digits.as_str(),
            "pelvis"
                | "hips"
                | "hip"
                | "cog"
                | "spine"
                | "spinemid"
                | "spinelower"
                | "spineupper"
                | "torso"
                | "chest"
                | "upperchest"
                | "waist"
                | "abdomen"
                | "thorax"
                | "ribcage"
                | "back"
        ) {
            return Some("spine");
        }
        if matches!(no_digits.as_str(), "neck" | "head" | "skull" | "cranium") {
            return Some("neck_head");
        }
        return None;
    }

    // Sided limbs: arm_L/R, leg_L/R.
    if classify_arm_slot(name).is_some() {
        return Some(if side == Side::Left { "arm_L" } else { "arm_R" });
    }
    if classify_leg_slot(name).is_some() {
        return Some(if side == Side::Left { "leg_L" } else { "leg_R" });
    }
    None
}

/// Detects chains for a skeleton: exact canonical layout when matched, otherwise name-based auto-detect.
fn detect_chains(skel: &Skeleton) -> (bool, BTreeMap<String, Vec<String>>) {
    if matches_canonical_contract(skel) {
        let mut out = BTreeMap::new();
        for &(cname, bones) in CANONICAL_CHAINS {
            out.insert(
                cname.to_owned(),
                bones.iter().map(|s| (*s).to_owned()).collect(),
            );
        }
        return (true, out);
    }

    let mut grouped: BTreeMap<String, Vec<(usize, usize, String)>> = BTreeMap::new();
    let names = skel.bone_names();
    for (order_idx, name) in names.into_iter().enumerate() {
        if let Some(chain) = classify_bone_chain(name)
            && let Some(node_idx) = find_node(skel, name)
        {
            let depth = node_depth(skel, node_idx);
            grouped
                .entry(chain.to_owned())
                .or_default()
                .push((depth, order_idx, name.to_owned()));
        }
    }

    let mut out = BTreeMap::new();
    for (cname, mut list) in grouped {
        // Order bones parent-to-child by hierarchy depth (ties broken by joint order).
        list.sort_by_key(|(depth, order, _)| (*depth, *order));
        // Deduplicate if a bone name appeared twice.
        let mut seen = BTreeSet::new();
        let bones: Vec<String> = list
            .into_iter()
            .filter_map(|(_, _, n)| seen.insert(n.clone()).then_some(n))
            .collect();
        if !bones.is_empty() {
            out.insert(cname, bones);
        }
    }
    (false, out)
}

fn find_root_and_pelvis(skel: &Skeleton, chains: &BTreeMap<String, Vec<String>>) -> (Option<String>, Option<String>) {
    let root = chains
        .get("root")
        .and_then(|v| v.first())
        .cloned();
    let pelvis = chains
        .get("spine")
        .and_then(|v| {
            v.iter()
                .find(|b| is_pelvis_name(b))
                .or_else(|| v.first())
                .cloned()
        })
        .or_else(|| {
            skel.bone_names()
                .into_iter()
                .find(|n| is_pelvis_name(n))
                .map(str::to_owned)
        });
    (root, pelvis)
}

fn floor_z_of(skel: &Skeleton, rest_worlds: &[Mat4d], root: Option<&str>, pelvis: Option<&str>) -> f64 {
    let pelvis_z = pelvis
        .and_then(|p| find_node(skel, p))
        .map(|idx| pos_of(&rest_worlds[idx])[2]);
    let mesh_floor = skel
        .rest_places
        .iter()
        .map(|p| f64::from(p[2]))
        .reduce(f64::min);
    if let Some(root_z) = root
        .and_then(|r| find_node(skel, r))
        .map(|idx| pos_of(&rest_worlds[idx])[2])
    {
        let root_below_pelvis = pelvis_z.is_none_or(|pz| root_z < pz - 0.05);
        let root_near_mesh = mesh_floor.is_none_or(|mf| (root_z - mf).abs() < 0.15);
        if root_below_pelvis && root_near_mesh {
            return root_z;
        }
    }
    if let Some(mf) = mesh_floor {
        return mf;
    }
    rest_worlds
        .iter()
        .map(pos_of)
        .map(|p| p[2])
        .reduce(f64::min)
        .unwrap_or(0.0)
}

fn hip_height_of(skel: &Skeleton, rest_worlds: &[Mat4d], root: Option<&str>, pelvis: Option<&str>) -> f32 {
    let ground_z = floor_z_of(skel, rest_worlds, root, pelvis);
    let pelvis_z = pelvis
        .and_then(|p| find_node(skel, p))
        .map_or(1.0, |idx| pos_of(&rest_worlds[idx])[2]);
    let h = (pelvis_z - ground_z).abs();
    if h > 1e-4 && h.is_finite() { h as f32 } else { 1.0 }
}

/// Detects the character's horizontal forward unit direction `[fx, fy]` in engine XY axes.
/// Uses bilateral left-to-right limb pairs (`cross(left - right, +Z)`) first, falling back to
/// `foot -> toe` vectors when no bilateral pair is present.
fn detect_facing_xy(
    skel: &Skeleton,
    rest_worlds: &[Mat4d],
    chains: &BTreeMap<String, Vec<String>>,
) -> Option<[f64; 2]> {
    let mut lr = [0.0_f64; 2];
    let mut lr_count = 0usize;
    for (left_name, right_name) in [("leg_L", "leg_R"), ("arm_L", "arm_R")] {
        if let (Some(lb), Some(rb)) = (chains.get(left_name), chains.get(right_name)) {
            let pairs = lb.len().min(rb.len()).min(2);
            for k in 0..pairs {
                if let (Some(li), Some(ri)) = (find_node(skel, &lb[k]), find_node(skel, &rb[k])) {
                    let d = v_sub(pos_of(&rest_worlds[li]), pos_of(&rest_worlds[ri]));
                    if d[0].hypot(d[1]) > 0.02 {
                        lr[0] += d[0];
                        lr[1] += d[1];
                        lr_count += 1;
                    }
                }
            }
        }
    }
    if lr_count > 0 {
        // Right-handed Z-up: `cross(left - right, +Z) = (lr_y, -lr_x, 0)` points forward.
        let fwd = [lr[1], -lr[0]];
        let len = fwd[0].hypot(fwd[1]);
        if len > 1e-5 {
            return Some([fwd[0] / len, fwd[1] / len]);
        }
    }
    let mut ft = [0.0_f64; 2];
    let mut ft_count = 0usize;
    for leg_name in ["leg_L", "leg_R"] {
        if let Some(bones) = chains.get(leg_name)
            && bones.len() >= 4
            && let (Some(fi), Some(ti)) = (find_node(skel, &bones[2]), find_node(skel, &bones[3]))
        {
            let d = v_sub(pos_of(&rest_worlds[ti]), pos_of(&rest_worlds[fi]));
            if d[0].hypot(d[1]) > 0.02 {
                ft[0] += d[0];
                ft[1] += d[1];
                ft_count += 1;
            }
        }
    }
    if ft_count > 0 {
        let len = ft[0].hypot(ft[1]);
        if len > 1e-5 {
            return Some([ft[0] / len, ft[1] / len]);
        }
    }
    None
}

fn facing_yaw_rad(
    src: &Skeleton,
    src_rest_w: &[Mat4d],
    src_chains: &BTreeMap<String, Vec<String>>,
    tgt: &Skeleton,
    tgt_rest_w: &[Mat4d],
    tgt_chains: &BTreeMap<String, Vec<String>>,
) -> f64 {
    let (Some(sf), Some(tf)) = (
        detect_facing_xy(src, src_rest_w, src_chains),
        detect_facing_xy(tgt, tgt_rest_w, tgt_chains),
    ) else {
        return 0.0;
    };
    let dot2 = (sf[0] * tf[0] + sf[1] * tf[1]).clamp(-1.0, 1.0);
    let cross2 = sf[0] * tf[1] - sf[1] * tf[0];
    let yaw = cross2.atan2(dot2);
    if yaw.abs() < 2.0_f64.to_radians() {
        0.0
    } else {
        yaw
    }
}

fn facing_quat(yaw_deg: f32) -> Q4 {
    if !yaw_deg.is_finite() || yaw_deg.abs() < 0.01 {
        Q_ID
    } else {
        axis_turn([0.0, 0.0, 1.0], f64::from(yaw_deg).to_radians())
    }
}

// ---------------------------------------------------------------------------
// Per-bone rest direction & alignment computation
// ---------------------------------------------------------------------------

/// Computes a representative rest-pose unit direction in engine world space for each bone in a chain.
///
/// For interior bones (`i < chain.len() - 1`), uses `normalize(pos(chain[i+1]) - pos(chain[i]))`.
/// For a leaf bone (`i == chain.len() - 1`), first checks if it has a direct child node in the skeleton;
/// otherwise transforms its parent's local bone axis through the leaf's rest world rotation (capturing
/// bent leaf forearms like a seated rig while ignoring pure twist around the bone axis like wrist roll!).
fn chain_rest_directions(skel: &Skeleton, rest_worlds: &[Mat4d], chain_nodes: &[usize]) -> Vec<Option<V3>> {
    let n = chain_nodes.len();
    let mut dirs: Vec<Option<V3>> = vec![None; n];
    let mut local_axes: Vec<Option<V3>> = vec![None; n];

    for i in 0..n {
        let cur = chain_nodes[i];
        let cur_pos = pos_of(&rest_worlds[cur]);
        if i + 1 < n {
            let next = chain_nodes[i + 1];
            let next_pos = pos_of(&rest_worlds[next]);
            if let Some(dir) = v_norm(v_sub(next_pos, cur_pos)) {
                dirs[i] = Some(dir);
                let r_inv = q_inv(world_rot(&rest_worlds[cur]));
                local_axes[i] = v_norm(q_rot(r_inv, dir));
            }
        } else {
            // Leaf of chain: try parent's local bone axis rotated by this bone's rest orientation.
            if i > 0
                && let Some(parent_local_ax) = local_axes[i - 1]
            {
                let r_leaf = world_rot(&rest_worlds[cur]);
                dirs[i] = v_norm(q_rot(r_leaf, parent_local_ax));
            } else {
                // Single-bone chain: look for a direct child in the skeleton if unique.
                let children: Vec<usize> = skel
                    .nodes
                    .iter()
                    .enumerate()
                    .filter(|(_, nd)| nd.parent == Some(cur as u32))
                    .map(|(ci, _)| ci)
                    .collect();
                if children.len() == 1 {
                    dirs[i] = v_norm(v_sub(pos_of(&rest_worlds[children[0]]), cur_pos));
                }
            }
        }
    }
    dirs
}

/// Normalized `[0, 1]` arc-length intervals `[(a_k, b_k)]` along a chain of nodes.
fn chain_arc_intervals(rest_worlds: &[Mat4d], chain_nodes: &[usize]) -> Vec<(f64, f64)> {
    let n = chain_nodes.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![(0.0, 1.0)];
    }
    let mut seg_lens = Vec::with_capacity(n);
    let mut sum_real = 0.0;
    let mut count_real = 0usize;
    for i in 0..n - 1 {
        let l = v_len(v_sub(pos_of(&rest_worlds[chain_nodes[i + 1]]), pos_of(&rest_worlds[chain_nodes[i]])));
        if l > 1e-5 {
            sum_real += l;
            count_real += 1;
        }
        seg_lens.push(l);
    }
    let fallback = if count_real > 0 { sum_real / count_real as f64 } else { 1.0 };
    seg_lens.push(fallback); // Leaf bone gets positive weight so its rotation transfers cleanly.
    for l in &mut seg_lens {
        if *l <= 1e-5 {
            *l = fallback;
        }
    }
    let total: f64 = seg_lens.iter().sum();
    let mut acc = 0.0;
    let mut out = Vec::with_capacity(n);
    for l in seg_lens {
        let a = acc / total;
        acc += l;
        let b = (acc / total).min(1.0);
        out.push((a, b));
    }
    if let Some(last) = out.last_mut() {
        last.1 = 1.0;
    }
    out
}

/// Aligns anatomical slots between source and target limb chains so missing clavicles, hands, or toes
/// never bleed into adjacent joints (e.g. 45-bone hero -> 78-bone target keeps clavicle at bind;
/// 45-bone hero -> 7-bone spectator maps upper_arm->uarm and forearm->farm without mixing hand).
fn align_chain_bones(chain_name: &str, src: &[String], tgt: &[String]) -> (Vec<String>, Vec<String>) {
    if chain_name == "arm_L" || chain_name == "arm_R" {
        let src_slots: Vec<Option<ArmSlot>> = src.iter().map(|n| classify_arm_slot(n)).collect();
        let tgt_slots: Vec<Option<ArmSlot>> = tgt.iter().map(|n| classify_arm_slot(n)).collect();
        if src_slots.iter().all(Option::is_some) && tgt_slots.iter().all(Option::is_some) {
            let mut out_s = Vec::new();
            let mut out_t = Vec::new();
            for slot in [ArmSlot::Clavicle, ArmSlot::Upper, ArmSlot::Lower, ArmSlot::Hand] {
                let s_match: Vec<String> = src
                    .iter()
                    .zip(&src_slots)
                    .filter(|(_, sl)| **sl == Some(slot))
                    .map(|(n, _)| n.clone())
                    .collect();
                let t_match: Vec<String> = tgt
                    .iter()
                    .zip(&tgt_slots)
                    .filter(|(_, sl)| **sl == Some(slot))
                    .map(|(n, _)| n.clone())
                    .collect();
                if !s_match.is_empty() && !t_match.is_empty() {
                    out_s.extend(s_match);
                    out_t.extend(t_match);
                }
            }
            if !out_s.is_empty() && !out_t.is_empty() {
                return (out_s, out_t);
            }
        }
    }
    if chain_name == "leg_L" || chain_name == "leg_R" {
        let src_slots: Vec<Option<LegSlot>> = src.iter().map(|n| classify_leg_slot(n)).collect();
        let tgt_slots: Vec<Option<LegSlot>> = tgt.iter().map(|n| classify_leg_slot(n)).collect();
        if src_slots.iter().all(Option::is_some) && tgt_slots.iter().all(Option::is_some) {
            let mut out_s = Vec::new();
            let mut out_t = Vec::new();
            for slot in [LegSlot::Thigh, LegSlot::Shin, LegSlot::Foot, LegSlot::Toe] {
                let s_match: Vec<String> = src
                    .iter()
                    .zip(&src_slots)
                    .filter(|(_, sl)| **sl == Some(slot))
                    .map(|(n, _)| n.clone())
                    .collect();
                let t_match: Vec<String> = tgt
                    .iter()
                    .zip(&tgt_slots)
                    .filter(|(_, sl)| **sl == Some(slot))
                    .map(|(n, _)| n.clone())
                    .collect();
                if !s_match.is_empty() && !t_match.is_empty() {
                    out_s.extend(s_match);
                    out_t.extend(t_match);
                }
            }
            if !out_s.is_empty() && !out_t.is_empty() {
                return (out_s, out_t);
            }
        }
    }
    (src.to_vec(), tgt.to_vec())
}

/// Returns the anatomical radial-to-ulnar unit vector (`pinky -> index`, or `pinky -> thumb`)
/// perpendicular to `hand_dir` for a hand node when finger bones exist on `skel`.
fn hand_radial_dir(
    skel: &Skeleton,
    rest_worlds: &[Mat4d],
    is_left: bool,
    hand_dir: V3,
) -> Option<V3> {
    let suffix = if is_left { "_L" } else { "_R" };
    let find_any = |prefixes: &[&str]| -> Option<V3> {
        for p in prefixes {
            let name = format!("{p}{suffix}");
            if let Some(idx) = find_node(skel, &name) {
                return Some(pos_of(&rest_worlds[idx]));
            }
        }
        None
    };
    let pinky = find_any(&["pinky_01", "pinky1", "little_01"])?;
    let radial_pt = find_any(&["index_01", "index1", "thumb_01", "thumb1"])?;
    let raw = v_sub(radial_pt, pinky);
    let perp = v_sub(raw, v_scale(hand_dir, v_dot(raw, hand_dir)));
    v_norm(perp)
}

/// Computes the hand's distal finger direction (`hand -> middle_01` or mean finger MCP) if present.
fn hand_distal_dir(skel: &Skeleton, rest_worlds: &[Mat4d], hand_node: usize, is_left: bool) -> Option<V3> {
    let suffix = if is_left { "_L" } else { "_R" };
    let hp = pos_of(&rest_worlds[hand_node]);
    for p in ["middle_01", "middle1", "index_01", "ring_01"] {
        if let Some(idx) = find_node(skel, &format!("{p}{suffix}")) {
            if let Some(d) = v_norm(v_sub(pos_of(&rest_worlds[idx]), hp)) {
                return Some(d);
            }
        }
    }
    None
}

fn compile_relaxed_fingers(
    tgt: &Skeleton,
    tgt_rest_w: &[Mat4d],
    tgt_rest_rot: &[Q4],
    map: &RetargetMap,
) -> Vec<(usize, Q4)> {
    let mapped_chains: BTreeSet<&str> = map.chains.iter().map(|c| c.name.as_str()).collect();
    let (_, tgt_chains) = detect_chains(tgt);
    let mut out = Vec::new();

    for &(is_left, suffix) in &[(true, "L"), (false, "R")] {
        let Some(hand_idx) = find_node(tgt, &format!("hand_{suffix}")) else {
            continue;
        };
        let Some(fdir) = hand_distal_dir(tgt, tgt_rest_w, hand_idx, is_left) else {
            continue;
        };
        let Some(rad) = hand_radial_dir(tgt, tgt_rest_w, is_left, fdir) else {
            continue;
        };
        let Some(palm_n) = v_norm(if is_left {
            v_cross(fdir, rad)
        } else {
            v_cross(rad, fdir)
        }) else {
            continue;
        };
        let index_pos = find_node(tgt, &format!("index_01_{suffix}"))
            .map(|i| pos_of(&tgt_rest_w[i]));

        let finger_specs: &[(&str, [f64; 3], bool)] = &[
            ("index", [18.0, 28.0, 18.0], false),
            ("middle", [22.0, 34.0, 22.0], false),
            ("ring", [26.0, 38.0, 24.0], false),
            ("pinky", [30.0, 42.0, 26.0], false),
            ("thumb", [16.0, 18.0, 14.0], true),
        ];

        for &(base, degs, is_thumb) in finger_specs {
            let cname = format!("{base}_{suffix}");
            if mapped_chains.contains(cname.as_str()) {
                continue;
            }
            let Some(bones) = tgt_chains.get(&cname) else {
                continue;
            };
            let nodes: Vec<usize> = bones
                .iter()
                .filter_map(|b| find_node(tgt, b))
                .collect();
            if nodes.is_empty() {
                continue;
            }
            let dirs = chain_rest_directions(tgt, tgt_rest_w, &nodes);
            for (k, &node_idx) in nodes.iter().enumerate() {
                let deg = degs[k.min(2)];
                let bdir = dirs[k].unwrap_or(fdir);
                let target_in = if is_thumb {
                    if let Some(ip) = index_pos
                        && let Some(to_idx) = v_norm(v_sub(ip, pos_of(&tgt_rest_w[node_idx])))
                    {
                        v_norm(v_add(v_scale(palm_n, 0.65), v_scale(to_idx, 0.35)))
                            .unwrap_or(palm_n)
                    } else {
                        palm_n
                    }
                } else {
                    palm_n
                };
                // Rotating `bdir` by `+deg` around `bdir × target_in` curls the finger toward `target_in` (into the palm!).
                let Some(curl_axis_w) = v_norm(v_cross(bdir, target_in)) else {
                    continue;
                };
                let parent_rot = tgt.nodes[node_idx]
                    .parent
                    .map_or(Q_ID, |p| tgt_rest_rot[p as usize]);
                let axis_local = q_rot(q_inv(parent_rot), curl_axis_w);
                out.push((node_idx, axis_turn(axis_local, deg.to_radians())));
            }
        }
    }
    // Sort in topological node order so parent curls update worlds before child curls.
    out.sort_by_key(|(idx, _)| *idx);
    out
}

/// Computes per-target-bone rest alignment quaternions for one paired chain.
fn compute_chain_rest_offsets(
    chain_name: &str,
    src_skel: &Skeleton,
    src_rest_w: &[Mat4d],
    src_bones: &[String],
    tgt_skel: &Skeleton,
    tgt_rest_w: &[Mat4d],
    tgt_bones: &[String],
    facing_q: Q4,
    tgt_fwd_xy: Option<[f64; 2]>,
) -> Result<Vec<RestOffset>, Error> {
    let src_nodes: Vec<usize> = src_bones
        .iter()
        .map(|b| require_node(src_skel, b, "source"))
        .collect::<Result<_, _>>()?;
    let tgt_nodes: Vec<usize> = tgt_bones
        .iter()
        .map(|b| require_node(tgt_skel, b, "target"))
        .collect::<Result<_, _>>()?;

    let src_dirs = chain_rest_directions(src_skel, src_rest_w, &src_nodes);
    let tgt_dirs = chain_rest_directions(tgt_skel, tgt_rest_w, &tgt_nodes);
    let src_arcs = chain_arc_intervals(src_rest_w, &src_nodes);
    let tgt_arcs = chain_arc_intervals(tgt_rest_w, &tgt_nodes);

    let mut quats: Vec<Q4> = Vec::with_capacity(tgt_bones.len());
    let mut matched_src_dirs: Vec<Option<V3>> = Vec::with_capacity(tgt_bones.len());
    for (ti, tname) in tgt_bones.iter().enumerate() {
        // Root and pelvis always keep identity alignment so upright characters stay upright.
        if chain_name == "root" || (chain_name == "spine" && ti == 0 && is_pelvis_name(tname)) {
            quats.push(Q_ID);
            matched_src_dirs.push(None);
            continue;
        }
        // Find the corresponding source bone at the midpoint of target's arc interval.
        let t_mid = 0.5 * (tgt_arcs[ti].0 + tgt_arcs[ti].1);
        let si = if src_bones.len() == tgt_bones.len() {
            ti
        } else {
            src_arcs
                .iter()
                .position(|&(a, b)| t_mid >= a - 1e-9 && t_mid <= b + 1e-9)
                .unwrap_or(src_bones.len() - 1)
        };
        let (q, sd_al) = match (tgt_dirs[ti], src_dirs[si]) {
            (Some(td), Some(sd)) => {
                let sd_aligned = q_rot(facing_q, sd);
                // Preserve natural anatomical posture on upright spine/neck S-curves and
                // naturally sloped clavicles (transferring only animated deltas, never forcing
                // an upright torso backward or shrugging sloped shoulders into the collar).
                let preserve_posture = matches!(chain_name, "spine" | "neck_head")
                    || (matches!(chain_name, "arm_L" | "arm_R")
                        && classify_arm_slot(tname) == Some(ArmSlot::Clavicle));
                if preserve_posture && v_dot(td, sd_aligned) > 0.55 {
                    (Q_ID, Some(sd_aligned))
                } else {
                    (q_from_two_vecs(td, sd_aligned), Some(sd_aligned))
                }
            }
            _ => (Q_ID, None),
        };
        quats.push(q);
        matched_src_dirs.push(sd_al);
    }

    // 2-axis palm-frame alignment for hands: aligns axial twist so a twisted or hanging-arm scan's
    // palm matches the source T-pose palm orientation (palm facing inward toward the thigh during
    // walking rather than supinated palm-up). Splits 45% of axial twist onto forearm to avoid wrist pinch.
    if matches!(chain_name, "arm_L" | "arm_R") {
        let is_left = chain_name == "arm_L";
        if let Some(hi) = tgt_bones.iter().position(|b| classify_arm_slot(b) == Some(ArmSlot::Hand))
            && let Some(sd_hand) = matched_src_dirs[hi]
        {
            let td_hand = hand_distal_dir(tgt_skel, tgt_rest_w, tgt_nodes[hi], is_left)
                .or(tgt_dirs[hi]);
            if let Some(td) = td_hand
                && let Some(tgt_rad) = hand_radial_dir(tgt_skel, tgt_rest_w, is_left, td)
            {
                let src_rad = hand_radial_dir(src_skel, src_rest_w, is_left, q_rot(q_inv(facing_q), sd_hand))
                    .and_then(|r| {
                        let rr = q_rot(facing_q, r);
                        v_norm(v_sub(rr, v_scale(sd_hand, v_dot(rr, sd_hand))))
                    })
                    .or_else(|| {
                        if sd_hand[2].abs() < 0.45 {
                            let fwd = tgt_fwd_xy.map_or([0.0, 1.0, 0.0], |[x, y]| [x, y, 0.0]);
                            v_norm(v_sub(fwd, v_scale(sd_hand, v_dot(fwd, sd_hand))))
                        } else {
                            None
                        }
                    });
                if let Some(sr) = src_rad {
                    let q_swing = q_from_two_vecs(td, sd_hand);
                    let r_swung = q_rot(q_swing, tgt_rad);
                    let twist = v_dot(v_cross(r_swung, sr), sd_hand)
                        .atan2(v_dot(r_swung, sr));
                    if twist.abs() > 2.0_f64.to_radians() {
                        quats[hi] = q_mul(axis_turn(sd_hand, twist), q_swing);
                        if hi > 0
                            && classify_arm_slot(&tgt_bones[hi - 1]) == Some(ArmSlot::Lower)
                            && let Some(sd_fore) = matched_src_dirs[hi - 1]
                        {
                            quats[hi - 1] = q_mul(axis_turn(sd_fore, 0.45 * twist), quats[hi - 1]);
                        }
                    }
                }
            }
        }
    }

    // Align any slight rest-pose lateral trunk roll skew (e.g. a scan whose neck sits 1-2 deg off
    // pelvis midline) around the character forward axis so retargeted trunk roll matches the
    // recording within 2 degrees while keeping sagittal S-curve posture untouched.
    if chain_name == "spine" && tgt_nodes.len() >= 2 && src_nodes.len() >= 2 {
        let tgt_top = find_node(tgt_skel, "neck")
            .or_else(|| tgt_nodes.last().copied())
            .unwrap_or(tgt_nodes[tgt_nodes.len() - 1]);
        let src_top = find_node(src_skel, "neck")
            .or_else(|| find_node(src_skel, "neck1"))
            .or_else(|| src_nodes.last().copied())
            .unwrap_or(src_nodes[src_nodes.len() - 1]);
        let tv = v_sub(pos_of(&tgt_rest_w[tgt_top]), pos_of(&tgt_rest_w[tgt_nodes[0]]));
        let sv = q_rot(facing_q, v_sub(pos_of(&src_rest_w[src_top]), pos_of(&src_rest_w[src_nodes[0]])));
        if tv[2] > 0.10 && sv[2] > 0.10 {
            let fwd = tgt_fwd_xy.map_or([0.0, 1.0, 0.0], |[x, y]| [x, y, 0.0]);
            let left = v_norm(v_cross([0.0, 0.0, 1.0], fwd)).unwrap_or([-1.0, 0.0, 0.0]);
            let tgt_roll = v_dot(tv, left).atan2(tv[2]);
            let src_roll = v_dot(sv, left).atan2(sv[2]);
            let roll_fix = src_roll - tgt_roll;
            if roll_fix.abs() > 0.3_f64.to_radians() && roll_fix.abs() < 15.0_f64.to_radians() {
                // Positive roll around `fwd` tilts `+Z` toward `-left`, so rotate by `-roll_fix` around `fwd`.
                let q_fix = axis_turn(fwd, -roll_fix);
                for q in quats.iter_mut().skip(1) {
                    *q = q_mul(q_fix, *q);
                }
            }
        }
    }

    let offsets = tgt_bones
        .iter()
        .zip(quats)
        .map(|(tname, q)| RestOffset {
            bone: tname.clone(),
            rotation: q_to_turn(q),
            angle_deg: (q_angle_deg(q) * 100.0).round() / 100.0,
        })
        .collect();
    Ok(offsets)
}

impl RetargetMap {
    /// Automatically builds a retarget map between `src` and `tgt`, applying optional JSON overrides.
    pub fn build(
        src: &Skeleton,
        tgt: &Skeleton,
        override_cfg: Option<&RetargetOverride>,
    ) -> Result<Self, Error> {
        let (src_canonical, mut src_chains) = detect_chains(src);
        let (tgt_canonical, mut tgt_chains) = detect_chains(tgt);

        let mut ik = RetargetIkConfig::default();

        if let Some(ov) = override_cfg {
            // Apply renames first.
            for (old, new) in &ov.rename_chains {
                if let Some(v) = src_chains.remove(old) {
                    src_chains.insert(new.clone(), v);
                }
                if let Some(v) = tgt_chains.remove(old) {
                    tgt_chains.insert(new.clone(), v);
                }
            }
            // Apply explicit source/target chain overrides.
            for (cname, bones) in &ov.source_chains {
                if bones.is_empty() {
                    src_chains.remove(cname);
                } else {
                    for b in bones {
                        require_node(src, b, "source")?;
                    }
                    src_chains.insert(cname.clone(), bones.clone());
                }
            }
            for (cname, bones) in &ov.target_chains {
                if bones.is_empty() {
                    tgt_chains.remove(cname);
                } else {
                    for b in bones {
                        require_node(tgt, b, "target")?;
                    }
                    tgt_chains.insert(cname.clone(), bones.clone());
                }
            }
            if let Some(ov_ik) = &ov.ik {
                ik = ov_ik.clone();
            }
        }

        let src_rest_l = src.eval_locals(None, 0.0, true);
        let src_rest_w = eval_worlds_from_locals(src, &src_rest_l);
        let tgt_rest_l = tgt.eval_locals(None, 0.0, true);
        let tgt_rest_w = eval_worlds_from_locals(tgt, &tgt_rest_l);

        let (source_root, source_pelvis) = find_root_and_pelvis(src, &src_chains);
        let (target_root, target_pelvis) = find_root_and_pelvis(tgt, &tgt_chains);
        let source_hip_height = hip_height_of(src, &src_rest_w, source_root.as_deref(), source_pelvis.as_deref());
        let target_hip_height = hip_height_of(tgt, &tgt_rest_w, target_root.as_deref(), target_pelvis.as_deref());
        let hip_height_ratio = if source_hip_height > 1e-4 {
            target_hip_height / source_hip_height
        } else {
            1.0
        };
        let yaw_rad = facing_yaw_rad(src, &src_rest_w, &src_chains, tgt, &tgt_rest_w, &tgt_chains);
        let facing_yaw_deg = (yaw_rad.to_degrees() * 100.0).round() as f32 / 100.0;
        let facing_q = facing_quat(facing_yaw_deg);
        let tgt_fwd_xy = detect_facing_xy(tgt, &tgt_rest_w, &tgt_chains);

        // Order chains canonically first, then any custom renamed chains alphabetically.
        let mut chain_order: Vec<String> = CANONICAL_CHAINS
            .iter()
            .map(|(n, _)| (*n).to_owned())
            .collect();
        for k in src_chains.keys().chain(tgt_chains.keys()) {
            if !chain_order.contains(k) {
                chain_order.push(k.clone());
            }
        }

        let mut chains = Vec::new();
        let mut mapped_src = BTreeSet::new();
        let mut mapped_tgt = BTreeSet::new();

        for cname in chain_order {
            let (Some(sb), Some(tb)) = (src_chains.get(&cname), tgt_chains.get(&cname)) else {
                continue;
            };
            if sb.is_empty() || tb.is_empty() {
                continue;
            }
            let (aligned_s, aligned_t) = align_chain_bones(&cname, sb, tb);
            let rest_offsets = compute_chain_rest_offsets(
                &cname,
                src,
                &src_rest_w,
                &aligned_s,
                tgt,
                &tgt_rest_w,
                &aligned_t,
                facing_q,
                tgt_fwd_xy,
            )?;
            for b in &aligned_s {
                mapped_src.insert(b.clone());
            }
            for b in &aligned_t {
                mapped_tgt.insert(b.clone());
            }
            chains.push(ChainMapping {
                name: cname,
                source: aligned_s,
                target: aligned_t,
                rest_offsets,
            });
        }

        let unmapped_source: Vec<String> = src
            .bone_names()
            .into_iter()
            .filter(|n| !mapped_src.contains(*n))
            .map(str::to_owned)
            .collect();
        let unmapped_target: Vec<String> = tgt
            .bone_names()
            .into_iter()
            .filter(|n| !mapped_tgt.contains(*n))
            .map(str::to_owned)
            .collect();

        Ok(Self {
            schema: RETARGET_MAP_SCHEMA.to_owned(),
            source_canonical: src_canonical,
            target_canonical: tgt_canonical,
            source_root,
            target_root,
            source_pelvis,
            target_pelvis,
            source_hip_height,
            target_hip_height,
            hip_height_ratio,
            facing_yaw_deg,
            chains,
            unmapped_source,
            unmapped_target,
            ik,
        })
    }

    /// Parses a [`RetargetMap`] from JSON text.
    pub fn from_json(text: &str) -> Result<Self, Error> {
        let map: Self = serde_json::from_str(text.trim_start_matches('\u{feff}')).map_err(|e| {
            Error::new(
                Failure::Refused,
                "retarget.invalid",
                format!("cannot read retarget map JSON: {e}"),
                "generate a map with `rendom retarget map SRC.glb TGT.glb --out map.json`",
            )
        })?;
        if map.schema != RETARGET_MAP_SCHEMA {
            return Err(Error::new(
                Failure::Refused,
                "retarget.invalid",
                format!(
                    "unsupported retarget map schema \"{}\"; expected \"{RETARGET_MAP_SCHEMA}\"",
                    map.schema
                ),
                "regenerate the map with `rendom retarget map SRC.glb TGT.glb --out map.json`",
            ));
        }
        Ok(map)
    }

    /// Parses a [`RetargetOverride`] from JSON text.
    pub fn parse_override(text: &str) -> Result<RetargetOverride, Error> {
        serde_json::from_str(text.trim_start_matches('\u{feff}')).map_err(|e| {
            Error::new(
                Failure::Refused,
                "retarget.invalid",
                format!("cannot read retarget override JSON: {e}"),
                "check keys: source_chains, target_chains, rename_chains, ik",
            )
        })
    }
}

// ---------------------------------------------------------------------------
// Compiled Runtime RetargetSession (shared identically by bake and live!)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct CompiledChain {
    name: String,
    src_nodes: Vec<usize>,
    tgt_nodes: Vec<usize>,
    src_arcs: Vec<(f64, f64)>,
    tgt_arcs: Vec<(f64, f64)>,
    /// Per target bone: `Q_align * R_rest_T[tgt_node]` in engine world space.
    matched_rest_rot: Vec<Q4>,
    /// Whether bone 0 is pelvis and pinned 1-to-1 while `1..` spreads across upper spine.
    pin_first_bone: bool,
}

#[derive(Debug, Clone)]
struct PlantInterval {
    start: f32,
    end: f32,
    ankle: V3,
    toe: Option<V3>,
    rotation: Q4,
    toe_rotation: Option<Q4>,
}

impl PlantInterval {
    fn new(start: f32, end: f32) -> Self {
        Self {
            start,
            end,
            ankle: [0.0; 3],
            toe: None,
            rotation: Q_ID,
            toe_rotation: None,
        }
    }

    fn contains(&self, t: f32) -> bool {
        self.start <= t && t <= self.end
    }

    fn weight(&self, t: f32, window: f32) -> f64 {
        let distance = (self.start - t).max(t - self.end).max(0.0);
        let u = (1.0 - f64::from(distance / window)).max(0.0);
        u * u * (3.0 - 2.0 * u)
    }
}

#[derive(Debug, Clone)]
struct CompiledLeg {
    is_left: bool,
    src_thigh: usize,
    src_shin: usize,
    src_foot: usize,
    src_toe: Option<usize>,
    tgt_thigh: usize,
    tgt_shin: usize,
    tgt_foot: usize,
    tgt_toe: Option<usize>,
    rest_length_ratio: f64,
    pitch_degrees: f64,
    pitch_turn: Q4,
    toe_hinge: Option<ToeHinge>,
    sole_planes: Option<[[usize; 3]; 2]>,
    sole: Vec<SolePoint>,
    source_sole: Vec<SolePoint>,
    source_heel: V3,
    plants: Vec<PlantInterval>,
}

#[derive(Debug, Clone)]
struct ToeHinge {
    source_axis: V3,
    target_axis: V3,
    source_rest: Q4,
    target_rest: Q4,
    neutral: f64,
}

#[derive(Debug, Clone)]
struct SolePoint {
    corner: usize,
    ankle: V3,
    toe: V3,
    toe_weight: f64,
}

#[derive(Debug, Clone, Copy)]
struct FootGoal {
    position: V3,
    rotation: Q4,
    weight: f64,
    clearance: f64,
    turn: bool,
}

#[derive(Debug, Clone)]
struct CompiledArm {
    is_left: bool,
    src_upper: usize,
    src_lower: usize,
    src_hand: usize,
    tgt_chain: Vec<u32>,
    tgt_upper: usize,
    tgt_lower: usize,
    tgt_hand: usize,
    tgt_max_reach: f64,
    mode: HandIkMode,
    solver: HandSolver,
}

/// Precompiled per-clip retargeting evaluator shared identically between live rendering and glTF baking.
#[derive(Debug, Clone)]
pub struct RetargetSession {
    source: Skeleton,
    target: Skeleton,
    clip_index: usize,
    hip_ratio: f64,
    facing_q: Q4,
    facing_q_inv: Q4,
    source_velocity: [f64; 2],
    feet: bool,
    plant_lock: bool,
    leg_reach: f64,
    toe_limits: [f64; 2],
    planted_side_roll: f64,
    stride_ratio: f64,
    pelvis_offsets: Vec<(f32, V3)>,
    contact_track: Vec<(f32, [f64; CONTACT_CHANNELS])>,
    pelvis_height_constant: f64,
    src_ground_z: f64,
    tgt_ground_z: f64,
    tgt_floor_z: f64,
    src_root: Option<usize>,
    tgt_root: Option<usize>,
    src_pelvis: Option<usize>,
    tgt_pelvis: Option<usize>,
    src_rest_w: Vec<Mat4d>,
    src_rest_rot: Vec<Q4>,
    tgt_rest_l: Vec<Mat4d>,
    tgt_rest_w: Vec<Mat4d>,
    tgt_rest_rot: Vec<Q4>,
    chains: Vec<CompiledChain>,
    legs: Vec<CompiledLeg>,
    arms: Vec<CompiledArm>,
    /// Precomputed local-space resting finger curl `(node_idx, q_local_delta)` when `ik.relax_hands` is enabled.
    relaxed_fingers: Vec<(usize, Q4)>,
}

impl RetargetSession {
    /// Compiles a retarget session for `(source, clip_index)` -> `target` using `map`.
    /// Precomputes rest frames, plant intervals and the horizontal correction track once.
    pub fn new(
        source: Skeleton,
        target: Skeleton,
        map: &RetargetMap,
        clip_index: usize,
    ) -> Result<Self, Error> {
        Self::with_target_triangles(source, target, map, clip_index, &[])
    }

    /// Compiles a session with target triangles for optional lower-leg clearance.
    pub fn with_target_triangles(
        source: Skeleton,
        target: Skeleton,
        map: &RetargetMap,
        clip_index: usize,
        triangles: &[[u32; 3]],
    ) -> Result<Self, Error> {
        if clip_index >= source.clips.len() {
            let names: Vec<&str> = source.clips.iter().map(|c| c.name.as_str()).collect();
            return Err(Error::new(
                Failure::NotFound,
                "retarget.unknown_clip",
                format!(
                    "clip index {clip_index} out of range ({} clips available)",
                    source.clips.len()
                ),
                format!("available clips: {}", names.join(", ")),
            ));
        }

        let src_rest_l = source.eval_locals(None, 0.0, true);
        let src_rest_w = eval_worlds_from_locals(&source, &src_rest_l);
        let src_rest_rot: Vec<Q4> = src_rest_w.iter().map(world_rot).collect();

        let tgt_rest_l = target.eval_locals(None, 0.0, true);
        let tgt_rest_w = eval_worlds_from_locals(&target, &tgt_rest_l);
        let tgt_rest_rot: Vec<Q4> = tgt_rest_w.iter().map(world_rot).collect();

        let src_root = map
            .source_root
            .as_deref()
            .and_then(|n| find_node(&source, n));
        let tgt_root = map
            .target_root
            .as_deref()
            .and_then(|n| find_node(&target, n));
        let src_pelvis = map
            .source_pelvis
            .as_deref()
            .and_then(|n| find_node(&source, n));
        let tgt_pelvis = map
            .target_pelvis
            .as_deref()
            .and_then(|n| find_node(&target, n));

        let src_ground_z = floor_z_of(
            &source,
            &src_rest_w,
            map.source_root.as_deref(),
            map.source_pelvis.as_deref(),
        );
        let tgt_ground_z = floor_z_of(
            &target,
            &tgt_rest_w,
            map.target_root.as_deref(),
            map.target_pelvis.as_deref(),
        );
        let tgt_floor_z = target.rest_places.iter().map(|p| f64::from(p[2])).reduce(f64::min)
            .unwrap_or(tgt_ground_z);
        let hip_ratio = if map.hip_height_ratio.is_finite() && map.hip_height_ratio > 1e-4 {
            f64::from(map.hip_height_ratio)
        } else {
            1.0
        };
        let facing_q = facing_quat(map.facing_yaw_deg);
        let facing_q_inv = q_inv(facing_q);

        let mut chains = Vec::with_capacity(map.chains.len());
        for cm in &map.chains {
            let src_nodes: Vec<usize> = cm
                .source
                .iter()
                .map(|b| require_node(&source, b, "source"))
                .collect::<Result<_, _>>()?;
            let tgt_nodes: Vec<usize> = cm
                .target
                .iter()
                .map(|b| require_node(&target, b, "target"))
                .collect::<Result<_, _>>()?;
            let mut matched_rest_rot = Vec::with_capacity(tgt_nodes.len());
            for (ti, &tnode) in tgt_nodes.iter().enumerate() {
                let q_align = cm
                    .rest_offsets
                    .get(ti)
                    .map_or(Q_ID, |o| turn_to_q(o.rotation));
                matched_rest_rot.push(q_mul(q_align, tgt_rest_rot[tnode]));
            }
            let pin_first_bone = cm.name == "spine"
                && !src_nodes.is_empty()
                && !tgt_nodes.is_empty()
                && is_pelvis_name(&cm.source[0])
                && is_pelvis_name(&cm.target[0]);
            let src_arcs = if pin_first_bone && src_nodes.len() > 1 {
                chain_arc_intervals(&src_rest_w, &src_nodes[1..])
            } else {
                chain_arc_intervals(&src_rest_w, &src_nodes)
            };
            let tgt_arcs = if pin_first_bone && tgt_nodes.len() > 1 {
                chain_arc_intervals(&tgt_rest_w, &tgt_nodes[1..])
            } else {
                chain_arc_intervals(&tgt_rest_w, &tgt_nodes)
            };
            chains.push(CompiledChain {
                name: cm.name.clone(),
                src_nodes,
                tgt_nodes,
                src_arcs,
                tgt_arcs,
                matched_rest_rot,
                pin_first_bone,
            });
        }

        // Sort chains by minimum target node index so parent chains (root -> spine -> limbs) evaluate first!
        chains.sort_by_key(|c| c.tgt_nodes.first().copied().unwrap_or(usize::MAX));

        // Compile foot IK legs (requires thigh -> shin -> foot on both source and target).
        let mut legs = Vec::new();
        let source_velocity = map.ik.source_velocity.map(f64::from);
        for leg_name in ["leg_L", "leg_R"] {
            if let Some(ch) = chains.iter().find(|c| c.name == leg_name)
                && ch.src_nodes.len() >= 3
                && ch.tgt_nodes.len() >= 3
            {
                let (st, ss, sf) = (ch.src_nodes[0], ch.src_nodes[1], ch.src_nodes[2]);
                let (tt, ts, tf) = (ch.tgt_nodes[0], ch.tgt_nodes[1], ch.tgt_nodes[2]);
                let src_toe = ch.src_nodes.get(3).copied();
                let toe = ch
                    .tgt_nodes
                    .get(3)
                    .copied()
                    .filter(|&node| target.nodes[node].parent == Some(tf as u32));
                let (_, src_l1, src_l2) = limb_vectors(&src_rest_w, [st, ss, sf]);
                let (_, tgt_l1, tgt_l2) = limb_vectors(&tgt_rest_w, [tt, ts, tf]);
                if src_l1.min(src_l2).min(tgt_l1).min(tgt_l2) <= 1e-5 {
                    continue;
                }
                let sole = compile_sole(&target, tf, toe, &tgt_rest_w);
                let source_ankle = pos_of(&src_rest_w[sf]);
                let behind = src_toe.map_or([0.0; 3], |toe| {
                    v_scale(v_sub(source_ankle, pos_of(&src_rest_w[toe])), 1.0 / 3.0)
                });
                let source_heel = q_rot(
                    q_inv(src_rest_rot[sf]),
                    [behind[0], behind[1], src_ground_z - source_ankle[2]],
                );
                let bridge_support = map.ik.feet && map.ik.plant_lock && !sole.is_empty();
                legs.push(CompiledLeg {
                    is_left: leg_name == "leg_L",
                    src_thigh: st,
                    src_shin: ss,
                    src_foot: sf,
                    src_toe,
                    tgt_thigh: tt,
                    tgt_shin: ts,
                    tgt_foot: tf,
                    tgt_toe: toe,
                    rest_length_ratio: (tgt_l1 + tgt_l2) / (src_l1 + src_l2),
                    pitch_degrees: 0.0,
                    pitch_turn: Q_ID,
                    toe_hinge: None,
                    sole_planes: toe.and_then(|toe| {
                        Some([sole_plane(&target, tf)?, sole_plane(&target, toe)?])
                    }),
                    sole,
                    source_sole: compile_sole(&source, sf, src_toe, &src_rest_w),
                    source_heel,
                    plants: analyze_foot_plants(
                        &source,
                        clip_index,
                        sf,
                        pos_of(&src_rest_w[sf])[2],
                        source_velocity,
                        &map.ik,
                        bridge_support,
                    ),
                });
            }
        }
        let stride_ratio = if legs.is_empty() {
            hip_ratio
        } else {
            legs.iter().map(|leg| leg.rest_length_ratio).sum::<f64>() / legs.len() as f64
        };
        if !map.ik.leg_gap_mm.is_finite() || map.ik.leg_gap_mm < 0.0 {
            return Err(Error::new(
                Failure::Usage,
                "retarget.leg_gap_mm",
                "ik.leg_gap_mm must be a finite nonnegative distance",
                "use 0 to disable lower-leg clearance",
            ));
        }
        let leg_reach = f64::from(map.ik.leg_reach);
        if !(0.0 < leg_reach && leg_reach <= 1.0) {
            return Err(Error::new(
                Failure::Usage,
                "retarget.leg_reach",
                "ik.leg_reach must be in (0, 1]",
                "use 1.0 to allow full leg extension",
            ));
        }

        // Compile optional hand IK arms.
        let mut arms = Vec::new();
        for (arm_name, is_left, mode) in [
            ("arm_L", true, &map.ik.hands.left),
            ("arm_R", false, &map.ik.hands.right),
        ] {
            if matches!(mode, HandIkMode::None) {
                continue;
            }
            if let Some(ch) = chains.iter().find(|c| c.name == arm_name)
                && ch.src_nodes.len() >= 3
                && ch.tgt_nodes.len() >= 3
            {
                let sl = ch.src_nodes.len();
                let tl = ch.tgt_nodes.len();
                let (su, sf, sh) = (ch.src_nodes[sl - 3], ch.src_nodes[sl - 2], ch.src_nodes[sl - 1]);
                let (tu, tf, th) = (ch.tgt_nodes[tl - 3], ch.tgt_nodes[tl - 2], ch.tgt_nodes[tl - 1]);
                let use_fabrik = matches!(map.ik.hands.solver, HandSolver::Fabrik)
                    || (matches!(map.ik.hands.solver, HandSolver::Auto) && tl >= 4);
                let tgt_chain: Vec<u32> = if use_fabrik {
                    ch.tgt_nodes.iter().map(|&n| n as u32).collect()
                } else {
                    vec![tu as u32, tf as u32, th as u32]
                };
                let mut reach = 0.0;
                for w in tgt_chain.windows(2) {
                    reach += v_len(v_sub(
                        pos_of(&tgt_rest_w[w[1] as usize]),
                        pos_of(&tgt_rest_w[w[0] as usize]),
                    ));
                }
                if reach > 1e-5 {
                    arms.push(CompiledArm {
                        is_left,
                        src_upper: su,
                        src_lower: sf,
                        src_hand: sh,
                        tgt_chain,
                        tgt_upper: tu,
                        tgt_lower: tf,
                        tgt_hand: th,
                        tgt_max_reach: reach,
                        mode: mode.clone(),
                        solver: map.ik.hands.solver,
                    });
                }
            }
        }

        let toe_limits = map.ik.toe_bend_max_degrees.limits();
        if toe_limits
            .iter()
            .any(|angle| !(0.0..=180.0).contains(angle))
        {
            return Err(Error::new(
                Failure::Usage,
                "retarget.toe_bend",
                "ik.toe_bend_max_degrees must be between 0 and 180 degrees",
                "use a scalar or [up, down]",
            ));
        }
        let planted_side_roll = f64::from(map.ik.planted_side_roll);
        if !(0.0..=1.0).contains(&planted_side_roll) {
            return Err(Error::new(
                Failure::Usage,
                "retarget.planted_side_roll",
                "ik.planted_side_roll must be between 0 and 1",
                "use 0 for level across or 1 to keep recorded side roll",
            ));
        }
        let relaxed_fingers = if map.ik.relax_hands {
            compile_relaxed_fingers(&target, &tgt_rest_w, &tgt_rest_rot, map)
        } else {
            Vec::new()
        };

        let mut session = Self {
            source,
            target,
            clip_index,
            hip_ratio,
            facing_q,
            facing_q_inv,
            source_velocity,
            feet: map.ik.feet,
            plant_lock: map.ik.plant_lock,
            leg_reach,
            toe_limits,
            planted_side_roll,
            stride_ratio,
            pelvis_offsets: Vec::new(),
            contact_track: Vec::new(),
            pelvis_height_constant: 0.0,
            src_ground_z,
            tgt_ground_z,
            tgt_floor_z,
            src_root,
            tgt_root,
            src_pelvis,
            tgt_pelvis,
            src_rest_w,
            src_rest_rot,
            tgt_rest_l,
            tgt_rest_w,
            tgt_rest_rot,
            chains,
            legs,
            arms,
            relaxed_fingers,
        };
        if map
            .ik
            .foot_pitch_degrees
            .iter()
            .flatten()
            .any(|a| !a.is_finite() || a.abs() > 180.0)
        {
            return Err(Error::new(
                Failure::Usage,
                "retarget.foot_pitch",
                "ik.foot_pitch_degrees must be between -180 and 180",
                "use null for automatic pitch",
            ));
        }
        session.calibrate_foot_pitch(map.ik.foot_pitch_degrees);
        session.calibrate_toes();
        if session.feet && session.plant_lock && session.legs.iter().any(|leg| !leg.sole.is_empty()) {
            session.prepare_contact_track(triangles, f64::from(map.ik.leg_gap_mm) / 1000.0);
        } else {
            session.prepare_foot_locks();
        }
        Ok(session)
    }

    /// Clip duration in seconds.
    pub fn duration(&self) -> f32 {
        self.source.clips[self.clip_index].duration
    }

    /// Source clip name.
    pub fn clip_name(&self) -> &str {
        &self.source.clips[self.clip_index].name
    }

    /// Reference to the source skeleton.
    pub fn source(&self) -> &Skeleton {
        &self.source
    }

    /// Reference to the target skeleton.
    pub fn target(&self) -> &Skeleton {
        &self.target
    }

    #[inline]
    fn align_delta_rot(&self, delta: Q4) -> Q4 {
        if self.facing_q == Q_ID {
            delta
        } else {
            q_mul(q_mul(self.facing_q, delta), self.facing_q_inv)
        }
    }

    #[inline]
    fn align_vec(&self, v: V3) -> V3 {
        if self.facing_q == Q_ID {
            v
        } else {
            q_rot(self.facing_q, v)
        }
    }

    fn copy_pose(&self, src_worlds: &[Mat4d]) -> (Vec<Mat4d>, Vec<Mat4d>) {
        let src_anim_rot: Vec<Q4> = src_worlds.iter().map(world_rot).collect();

        // Start every target node at its exact rest local transform (unmapped bones stay held at bind!).
        let mut locals = self.tgt_rest_l.clone();
        let mut worlds = self.tgt_rest_w.clone();
        // Track world rotation delta applied per target node for smooth parent-child chain composition.
        let mut tgt_delta_w: Vec<Q4> = vec![Q_ID; self.target.nodes.len()];

        // 1. Root motion (horizontal travel scaled by leg length, rotation unscaled) when both have root.
        if let (Some(sr), Some(tr)) = (self.src_root, self.tgt_root) {
            let delta_p = self.align_vec(v_sub(pos_of(&src_worlds[sr]), pos_of(&self.src_rest_w[sr])));
            let new_world_p = v_add(pos_of(&self.tgt_rest_w[tr]), self.scale_travel(delta_p));
            let delta_r = self.align_delta_rot(q_mul(src_anim_rot[sr], q_inv(self.src_rest_rot[sr])));
            tgt_delta_w[tr] = delta_r;
            let new_world_r = q_mul(delta_r, self.tgt_rest_rot[tr]);
            set_node_world_tr(&self.target, &mut locals, &mut worlds, tr, Some(new_world_p), new_world_r);
        }

        // 2. Pelvis translation (vertical travel scaled by hip height) and rotation (unscaled).
        if let (Some(sp), Some(tp)) = (self.src_pelvis, self.tgt_pelvis) {
            let delta_p = self.align_vec(v_sub(pos_of(&src_worlds[sp]), pos_of(&self.src_rest_w[sp])));
            let new_world_p = v_add(pos_of(&self.tgt_rest_w[tp]), self.scale_travel(delta_p));
            let delta_r = self.align_delta_rot(q_mul(src_anim_rot[sp], q_inv(self.src_rest_rot[sp])));
            tgt_delta_w[tp] = delta_r;
            let new_world_r = q_mul(delta_r, self.tgt_rest_rot[tp]);
            set_node_world_tr(&self.target, &mut locals, &mut worlds, tp, Some(new_world_p), new_world_r);
        }

        // 3. Mapped chains: world-frame rest-aligned delta transfer with normalized arc-length spreading.
        for chain in &self.chains {
            if chain.name == "root" {
                continue;
            }
            let (src_sub, tgt_sub, match_sub, parent_src_delta, parent_tgt_delta) = if chain.pin_first_bone {
                // Pelvis (index 0) was already set above; spread upper spine bones `1..`.
                let sp = chain.src_nodes[0];
                let tp = chain.tgt_nodes[0];
                let sd = self.align_delta_rot(q_mul(src_anim_rot[sp], q_inv(self.src_rest_rot[sp])));
                if chain.src_nodes.len() <= 1 || chain.tgt_nodes.len() <= 1 {
                    continue;
                }
                (
                    &chain.src_nodes[1..],
                    &chain.tgt_nodes[1..],
                    &chain.matched_rest_rot[1..],
                    sd,
                    tgt_delta_w[tp],
                )
            } else {
                let parent_src_delta = self.source.nodes[chain.src_nodes[0]]
                    .parent
                    .map_or(Q_ID, |p| {
                        self.align_delta_rot(q_mul(src_anim_rot[p as usize], q_inv(self.src_rest_rot[p as usize])))
                    });
                let parent_tgt_delta = self.target.nodes[chain.tgt_nodes[0]]
                    .parent
                    .map_or(Q_ID, |p| tgt_delta_w[p as usize]);
                (
                    chain.src_nodes.as_slice(),
                    chain.tgt_nodes.as_slice(),
                    chain.matched_rest_rot.as_slice(),
                    parent_src_delta,
                    parent_tgt_delta,
                )
            };

            if src_sub.len() == tgt_sub.len() {
                // Exact 1-to-1 world-frame delta transfer.
                for (i, (&sn, &tn)) in src_sub.iter().zip(tgt_sub).enumerate() {
                    let delta_s = self.align_delta_rot(q_mul(src_anim_rot[sn], q_inv(self.src_rest_rot[sn])));
                    tgt_delta_w[tn] = delta_s;
                    let new_world_r = q_mul(delta_s, match_sub[i]);
                    set_node_world_tr(&self.target, &mut locals, &mut worlds, tn, None, new_world_r);
                }
            } else {
                // Different chain lengths: spread incremental source world deltas by normalized arc length.
                let mut src_inc: Vec<Q4> = Vec::with_capacity(src_sub.len());
                let mut prev_d = parent_src_delta;
                for &sn in src_sub {
                    let d = self.align_delta_rot(q_mul(src_anim_rot[sn], q_inv(self.src_rest_rot[sn])));
                    src_inc.push(q_mul(d, q_inv(prev_d)));
                    prev_d = d;
                }

                let mut cur_tgt_delta = parent_tgt_delta;
                for (ti, &tn) in tgt_sub.iter().enumerate() {
                    let (c, d) = chain.tgt_arcs[ti];
                    let mut step_delta = Q_ID;
                    for (si, &(a, b)) in chain.src_arcs.iter().enumerate() {
                        let span = (b - a).max(1e-9);
                        let overlap = (b.min(d) - a.max(c)).max(0.0);
                        let frac = (overlap / span).clamp(0.0, 1.0);
                        if frac > 1e-6 {
                            let part = q_slerp(Q_ID, src_inc[si], frac);
                            step_delta = q_mul(part, step_delta);
                        }
                    }
                    cur_tgt_delta = q_mul(step_delta, cur_tgt_delta);
                    tgt_delta_w[tn] = cur_tgt_delta;
                    let new_world_r = q_mul(cur_tgt_delta, match_sub[ti]);
                    set_node_world_tr(&self.target, &mut locals, &mut worlds, tn, None, new_world_r);
                }
            }
        }

        for leg in &self.legs {
            let Some(toe) = leg.tgt_toe else { continue };
            if self.toe_limits == [0.0; 2] {
                locals[toe] = self.tgt_rest_l[toe];
                recompute_worlds_from(&self.target, &locals, &mut worlds, toe);
            } else if let Some((source_toe, hinge)) = leg.src_toe.zip(leg.toe_hinge.as_ref()) {
                let relative = q_mul(
                    q_inv(world_rot(&src_worlds[leg.src_foot])),
                    world_rot(&src_worlds[source_toe]),
                );
                let angle =
                    toe_twist(relative, hinge.source_rest, hinge.source_axis) - hinge.neutral;
                let angle = soft_toe_limit(angle, self.toe_limits);
                let local = q_mul(axis_turn(hinge.target_axis, angle), hinge.target_rest);
                let rotation = q_mul(world_rot(&worlds[leg.tgt_foot]), local);
                set_node_world_tr(&self.target, &mut locals, &mut worlds, toe, None, rotation);
            }
        }

        // 4. Optional half-closed resting fingers for unmapped target finger chains (`--relax-hands`).
        if !self.relaxed_fingers.is_empty() {
            for &(node_idx, q_delta_local) in &self.relaxed_fingers {
                let parent_w = self.target.nodes[node_idx]
                    .parent
                    .map_or(Q_ID, |p| world_rot(&worlds[p as usize]));
                let rest_local_r = world_rot(&self.tgt_rest_l[node_idx]);
                let new_world_r = q_mul(parent_w, q_mul(q_delta_local, rest_local_r));
                set_node_world_tr(&self.target, &mut locals, &mut worlds, node_idx, None, new_world_r);
            }
        }

        (locals, worlds)
    }

    fn scale_travel(&self, delta: V3) -> V3 {
        [
            delta[0] * self.stride_ratio,
            delta[1] * self.stride_ratio,
            delta[2] * self.hip_ratio,
        ]
    }

    /// Evaluates retargeted local transforms and world transforms at `time_seconds`.
    pub(crate) fn eval_locals_and_worlds(
        &self,
        time_seconds: f32,
        looping: bool,
        extra_ik: &[ResolvedIk],
    ) -> (Vec<Mat4d>, Vec<Mat4d>) {
        let dur = self.duration();
        let t = if looping && dur > 0.0 {
            time_seconds.rem_euclid(dur)
        } else {
            time_seconds.clamp(0.0, dur.max(0.0))
        };
        let src_worlds = source_worlds(
            &self.source,
            self.clip_index,
            t,
            looping,
            self.source_velocity,
        );
        let (mut locals, mut worlds) = self.copy_pose(&src_worlds);
        if self.feet {
            self.apply_foot_locks(t, &mut locals, &mut worlds);
        }
        self.align_trunk_roll(&src_worlds, &mut locals, &mut worlds);

        // 5. Optional hand contact IK via `ik.rs` TwoBone or FABRIK with source elbow pole.
        if !self.arms.is_empty() {
            let mut hand_iks = Vec::with_capacity(self.arms.len());
            let mut saved_hand_rots = Vec::with_capacity(self.arms.len());
            for arm in &self.arms {
                let goal = self.hand_goal_for_arm(arm, &src_worlds);
                let fk_hand_rot = world_rot(&worlds[arm.tgt_hand]);
                saved_hand_rots.push((arm.tgt_hand, fk_hand_rot));
                let pole = compute_limb_pole(
                    pos_of(&src_worlds[arm.src_upper]),
                    pos_of(&src_worlds[arm.src_lower]),
                    pos_of(&src_worlds[arm.src_hand]),
                    pos_of(&worlds[arm.tgt_upper]),
                    goal,
                    arm.tgt_max_reach,
                    v_norm(v_sub(pos_of(&worlds[arm.tgt_lower]), pos_of(&worlds[arm.tgt_upper]))),
                );
                let kind = match arm.solver {
                    HandSolver::TwoBone => IkKind::TwoBone,
                    HandSolver::Fabrik => IkKind::Fabrik,
                    HandSolver::Auto => {
                        if arm.tgt_chain.len() == 3 {
                            IkKind::TwoBone
                        } else {
                            IkKind::Fabrik
                        }
                    }
                };
                hand_iks.push(ResolvedIk {
                    kind,
                    chain: arm.tgt_chain.clone(),
                    target: [goal[0] as f32, goal[1] as f32, goal[2] as f32],
                    pole: Some([pole[0] as f32, pole[1] as f32, pole[2] as f32]),
                    weight: 1.0,
                    iterations: 20,
                    tolerance: 1e-4,
                    max_angle_deg: DEFAULT_LOOK_AT_MAX_ANGLE_DEG,
                    aim_axis: DEFAULT_LOOK_AT_AIM_AXIS,
                });
            }
            self.target.apply_ik_to_locals(&mut locals, &mut worlds, &hand_iks);
            for (hand_idx, fk_rot) in saved_hand_rots {
                set_node_world_tr(&self.target, &mut locals, &mut worlds, hand_idx, None, fk_rot);
            }
        }

        // 6. Optional additional scene `build.ik` constraints layered on top of the retargeted pose.
        if !extra_ik.is_empty() {
            self.target
                .apply_ik_to_locals(&mut locals, &mut worlds, extra_ik);
            if self.toe_limits == [0.0; 2] {
                for toe in self.legs.iter().filter_map(|leg| leg.tgt_toe) {
                    locals[toe] = self.tgt_rest_l[toe];
                    recompute_worlds_from(&self.target, &locals, &mut worlds, toe);
                }
            }
        }

        // 4. Optional half-closed resting fingers for unmapped target finger chains (`--relax-hands`).
        if !self.relaxed_fingers.is_empty() {
            for &(node_idx, q_delta_local) in &self.relaxed_fingers {
                let parent_w = self.target.nodes[node_idx]
                    .parent
                    .map_or(Q_ID, |p| world_rot(&worlds[p as usize]));
                let rest_local_r = world_rot(&self.tgt_rest_l[node_idx]);
                let new_world_r = q_mul(parent_w, q_mul(q_delta_local, rest_local_r));
                set_node_world_tr(&self.target, &mut locals, &mut worlds, node_idx, None, new_world_r);
            }
        }

        (locals, worlds)
    }

    fn calibrate_foot_pitch(&mut self, manual: [Option<f32>; 2]) {
        if !self.feet {
            return;
        }
        for leg in &mut self.legs {
            let toe_dir = leg
                .tgt_toe
                .map(|toe| {
                    v_sub(
                        pos_of(&self.tgt_rest_w[toe]),
                        pos_of(&self.tgt_rest_w[leg.tgt_foot]),
                    )
                })
                .unwrap_or([0.0, 1.0, 0.0]);
            let axis = v_norm(v_cross(toe_dir, [0.0, 0.0, 1.0])).unwrap_or([1.0, 0.0, 0.0]);
            let axis = q_rot(q_inv(self.tgt_rest_rot[leg.tgt_foot]), axis);
            let mut degrees = manual[usize::from(!leg.is_left)].map(f64::from);
            if degrees.is_none()
                && let Some(src_toe) = leg.src_toe
                && leg.tgt_toe.is_some()
            {
                let mut pitches = Vec::new();
                for t in sample_times(self.source.clips[self.clip_index].duration, PLANT_SAMPLE_HZ)
                {
                    if leg.plants.iter().any(|p| p.contains(t)) {
                        let src = source_worlds(
                            &self.source,
                            self.clip_index,
                            t,
                            false,
                            self.source_velocity,
                        );
                        let axis = v_sub(pos_of(&src[src_toe]), pos_of(&src[leg.src_foot]));
                        pitches.push(boot_pitch(axis));
                    }
                }
                pitches.sort_by(f64::total_cmp);
                if let Some(&mid) = pitches.get(pitches.len() / 2) {
                    let median = (mid + pitches[(pitches.len() - 1) / 2]) * 0.5;
                    degrees = Some(boot_pitch(toe_dir) - median);
                } else {
                    let src_rest_toe = v_sub(
                        pos_of(&self.src_rest_w[src_toe]),
                        pos_of(&self.src_rest_w[leg.src_foot]),
                    );
                    degrees = Some(boot_pitch(toe_dir) - boot_pitch(src_rest_toe));
                }
            }
            leg.pitch_degrees = degrees.unwrap_or(0.0);
            let half = leg.pitch_degrees.to_radians() * 0.5;
            let xyz = v_scale(axis, half.sin());
            leg.pitch_turn = [xyz[0], xyz[1], xyz[2], half.cos()];
        }
    }

    fn calibrate_toes(&mut self) {
        for leg in &mut self.legs {
            let Some((source_toe, target_toe)) = leg.src_toe.zip(leg.tgt_toe) else {
                continue;
            };
            let Some(source_axis) = toe_axis(&self.src_rest_w, leg.src_foot, source_toe) else {
                continue;
            };
            let Some(target_axis) = toe_axis(&self.tgt_rest_w, leg.tgt_foot, target_toe) else {
                continue;
            };
            let source_rest = q_mul(
                q_inv(self.src_rest_rot[leg.src_foot]),
                self.src_rest_rot[source_toe],
            );
            let target_rest = world_rot(&self.tgt_rest_l[target_toe]);
            let mut pitches = Vec::new();
            for time in sample_times(self.source.clips[self.clip_index].duration, PLANT_SAMPLE_HZ) {
                if leg.plants.iter().any(|plant| plant.contains(time)) {
                    let source = source_worlds(
                        &self.source,
                        self.clip_index,
                        time,
                        false,
                        self.source_velocity,
                    );
                    let relative = q_mul(
                        q_inv(world_rot(&source[leg.src_foot])),
                        world_rot(&source[source_toe]),
                    );
                    pitches.push(toe_twist(relative, source_rest, source_axis));
                }
            }
            pitches.sort_by(f64::total_cmp);
            let neutral = pitches
                .get(pitches.len() / 2)
                .map_or(0.0, |mid| (mid + pitches[(pitches.len() - 1) / 2]) * 0.5);
            leg.toe_hinge = Some(ToeHinge {
                source_axis,
                target_axis,
                source_rest,
                target_rest,
                neutral,
            });
        }
    }

    fn set_plant_anchors(&mut self, t: f32, worlds: &[Mat4d], offset: V3) {
        for leg in &mut self.legs {
            if let Some(plant) = leg.plants.iter_mut().find(|p| p.start == t) {
                plant.ankle = v_add(pos_of(&worlds[leg.tgt_foot]), offset);
                if !self.feet || !self.plant_lock {
                    plant.toe = leg.tgt_toe.map(|toe| pos_of(&worlds[toe]));
                    continue;
                }
                plant.rotation = level_foot_rotation(
                    q_mul(world_rot(&worlds[leg.tgt_foot]), leg.pitch_turn),
                    self.tgt_rest_rot[leg.tgt_foot],
                );
                if let Some(toe) = leg.tgt_toe {
                    plant.toe_rotation = Some(world_rot(&self.tgt_rest_l[toe]));
                    let ankle_to_toe = v_sub(
                        pos_of(&self.tgt_rest_w[toe]),
                        pos_of(&self.tgt_rest_w[leg.tgt_foot]),
                    );
                    let local_offset = q_rot(q_inv(self.tgt_rest_rot[leg.tgt_foot]), ankle_to_toe);
                    plant.toe = Some(v_add(plant.ankle, q_rot(plant.rotation, local_offset)));
                }
            }
        }
    }

    fn prepare_foot_locks(&mut self) {
        let mut starts: Vec<_> = self
            .legs
            .iter()
            .flat_map(|leg| leg.plants.iter().map(|p| p.start))
            .collect();
        starts.sort_by(f32::total_cmp);
        starts.dedup();
        if self.feet && self.plant_lock && self.tgt_pelvis.or(self.tgt_root).is_some() {
            let mut times = sample_times(self.duration(), PLANT_SAMPLE_HZ);
            times.extend(starts.iter().copied());
            times.sort_by(f32::total_cmp);
            times.dedup();
            let mut offset = [0.0; 3];
            let mut raw = Vec::with_capacity(times.len());
            let mut bandwidths = Vec::with_capacity(times.len());
            for t in times {
                let planted = self
                    .legs
                    .iter()
                    .any(|leg| leg.plants.iter().any(|p| p.contains(t)));
                let mut vertical = 0.0_f64;
                if planted {
                    let src = source_worlds(
                        &self.source,
                        self.clip_index,
                        t,
                        false,
                        self.source_velocity,
                    );
                    let (_, worlds) = self.copy_pose(&src);
                    self.set_plant_anchors(t, &worlds, offset);
                    offset = self.solve_pelvis_offset(t, &worlds);
                    for leg in self
                        .legs
                        .iter()
                        .filter(|leg| leg.plants.iter().any(|p| p.contains(t)))
                    {
                        let (_, l1, l2) =
                            limb_vectors(&worlds, [leg.tgt_thigh, leg.tgt_shin, leg.tgt_foot]);
                        let z =
                            pos_of(&worlds[leg.tgt_thigh])[2] - pos_of(&worlds[leg.tgt_foot])[2];
                        vertical = vertical.max(z.abs() / (l1 + l2).max(1e-8));
                    }
                }
                // Tighten the filter near vertical full extension, where even a
                // small lateral lag can make a horizontal lock unreachable.
                let stiffness = ((vertical - 0.999) / 0.001).clamp(0.0, 1.0) as f32;
                bandwidths.push(PELVIS_SMOOTH_SECONDS - 0.06 * stiffness);
                // Keep the correction through unsupported frames. Contact positions
                // for the next plant inherit this translation.
                raw.push((t, offset));
            }
            self.pelvis_offsets = raw
                .iter()
                .zip(bandwidths)
                .map(|(&(t, _), bandwidth)| {
                    let span = 3.0 * bandwidth;
                    let start = raw.partition_point(|p| p.0 < t - span);
                    let end = raw.partition_point(|p| p.0 <= t + span);
                    let mut sum = [0.0; 3];
                    let mut weight = 0.0;
                    for &(at, offset) in &raw[start..end] {
                        let distance = f64::from((at - t) / bandwidth);
                        let w = (-0.5 * distance * distance).exp();
                        sum = v_add(sum, v_scale(offset, w));
                        weight += w;
                    }
                    (t, v_scale(sum, weight.recip()))
                })
                .collect();
            // Match the first contact's correction at the clip boundary. The
            // symmetric filter otherwise leans toward future motion on frame zero.
            if let Some(&(_, first)) = self.pelvis_offsets.first() {
                let edge = v_sub(first, raw[0].1);
                for (time, offset) in &mut self.pelvis_offsets {
                    let distance = f64::from(*time / PELVIS_SMOOTH_SECONDS);
                    *offset = v_sub(*offset, v_scale(edge, (-0.5 * distance * distance).exp()));
                }
            }
            // A sustained correction can accumulate across steps. Center long
            // excursions with one fixed translation, preserving speed and contacts.
            if self.pelvis_offsets.iter().any(|&(_, o)| v_len(o) > 0.07) {
                let (min, max) = self.pelvis_offsets.iter().fold(
                    ([0.0_f64; 3], [0.0_f64; 3]),
                    |(a, b), &(_, o)| {
                        (
                            std::array::from_fn(|i| a[i].min(o[i])),
                            std::array::from_fn(|i| b[i].max(o[i])),
                        )
                    },
                );
                let center = v_scale(v_add(min, max), 0.5);
                for (_, offset) in &mut self.pelvis_offsets {
                    *offset = v_sub(*offset, center);
                }
            }
        }
        // The published lock is at the final, smoothed pelvis position at contact.
        for t in starts {
            let src = source_worlds(
                &self.source,
                self.clip_index,
                t,
                false,
                self.source_velocity,
            );
            let (_, worlds) = self.copy_pose(&src);
            self.set_plant_anchors(t, &worlds, self.pelvis_offset_at(t));
        }
    }

    fn solve_pelvis_offset(&self, t: f32, worlds: &[Mat4d]) -> V3 {
        if self.tgt_pelvis.or(self.tgt_root).is_none() {
            return [0.0; 3];
        }
        let mut constraints = Vec::with_capacity(self.legs.len());
        let mut drift = [0.0; 3];
        let mut total_weight = 0.0;
        for leg in &self.legs {
            let ankle = pos_of(&worlds[leg.tgt_foot]);
            let hip = pos_of(&worlds[leg.tgt_thigh]);
            let Some(plant) = leg.plants.iter().find(|p| p.contains(t)) else {
                continue;
            };
            let goal = [plant.ankle[0], plant.ankle[1], ankle[2]];
            let (_, l1, l2) = limb_vectors(worlds, [leg.tgt_thigh, leg.tgt_shin, leg.tgt_foot]);
            let vertical = (hip[2] - ankle[2]).abs() / (l1 + l2).max(1e-8);
            // At full vertical extension the radial Jacobian has little horizontal
            // leverage. Give that leg's direct drift estimate priority in the prior.
            let weight = 1.0 + 5.0 * ((vertical - 0.995) / 0.005).clamp(0.0, 1.0);
            let delta = v_sub(goal, ankle);
            drift = v_add(drift, v_scale(delta, weight));
            total_weight += weight;
            constraints.push((v_sub(hip, goal), v_len(v_sub(hip, ankle)), weight));
        }
        // The mean ground drift gives a well-defined translation even with a vertical leg.
        // Penalize deviation from this prior and cap the solution in ambiguous double support.
        let prior = v_scale(drift, total_weight.max(1.0).recip());
        let cap = 0.20;
        let mut offset = v_scale(prior, cap / v_len(prior).max(cap));
        let damping = 0.025;
        for _ in 0..6 {
            let mut xx = damping;
            let mut xy = 0.0;
            let mut yy = damping;
            let mut g = v_scale(v_sub(offset, prior), damping);
            for &(base, distance, weight) in &constraints {
                let direction = v_add(base, offset);
                let length = v_len(direction).max(1e-9);
                let error = length - distance;
                let [x, y, _] = v_scale(direction, weight.sqrt() / length);
                xx += x * x;
                xy += x * y;
                yy += y * y;
                g[0] += x * error * weight.sqrt();
                g[1] += y * error * weight.sqrt();
            }
            let det = xx * yy - xy * xy;
            offset[0] -= (yy * g[0] - xy * g[1]) / det;
            offset[1] -= (xx * g[1] - xy * g[0]) / det;
            offset = v_scale(offset, cap / v_len(offset).max(cap));
        }
        offset
    }

    fn pelvis_horizontal_at(&self, t: f32) -> V3 {
        let i = self.pelvis_offsets.partition_point(|sample| sample.0 <= t);
        match (
            i.checked_sub(1).and_then(|i| self.pelvis_offsets.get(i)),
            self.pelvis_offsets.get(i),
        ) {
            (Some(&(a, x)), Some(&(b, y))) => {
                v_add(x, v_scale(v_sub(y, x), f64::from((t - a) / (b - a))))
            }
            (Some(&(_, x)), _) => x,
            _ => [0.0; 3],
        }
    }

    fn pelvis_offset_at(&self, t: f32) -> V3 {
        let mut offset = self.pelvis_horizontal_at(t);
        offset[2] = self.contact_pose_at(t)[0];
        offset
    }

    fn prepare_contact_track(&mut self, triangles: &[[u32; 3]], leg_gap: f64) {
        const HZ: f32 = 48.0;
        let times = sample_times(self.duration(), HZ);
        let mut frames = Vec::with_capacity(times.len());
        let mut source_hips = Vec::with_capacity(times.len());
        for &time in &times {
            let source = source_worlds(
                &self.source,
                self.clip_index,
                time,
                false,
                self.source_velocity,
            );
            let (_, worlds) = self.copy_pose(&source);
            source_hips.push(
                self.src_pelvis
                    .or(self.src_root)
                    .map_or(0.0, |hip| pos_of(&source[hip])[2]),
            );
            let legs: Vec<_> = self
                .legs
                .iter()
                .map(|leg| {
                    let (segments, l1, l2) =
                        limb_vectors(&worlds, [leg.tgt_thigh, leg.tgt_shin, leg.tgt_foot]);
                    let rotation = q_mul(world_rot(&worlds[leg.tgt_foot]), leg.pitch_turn);
                    let toe = leg.tgt_toe.map(|toe| {
                        let rotation = q_mul(
                            q_inv(world_rot(&worlds[leg.tgt_foot])),
                            world_rot(&worlds[toe]),
                        );
                        let offset = v_sub(
                            pos_of(&self.tgt_rest_w[toe]),
                            pos_of(&self.tgt_rest_w[leg.tgt_foot]),
                        );
                        (
                            q_rot(q_inv(self.tgt_rest_rot[leg.tgt_foot]), offset),
                            rotation,
                        )
                    });
                    ContactPose {
                        ankle: pos_of(&worlds[leg.tgt_foot]),
                        hip: pos_of(&worlds[leg.tgt_thigh]),
                        radius: v_len(v_add(segments[0], segments[1])),
                        max_reach: self.leg_reach * (l1 + l2),
                        lengths: [l1, l2],
                        rotation,
                        flat_rotation: level_foot_rotation(
                            rotation,
                            self.tgt_rest_rot[leg.tgt_foot],
                        ),
                        toe,
                        source_sole: source_sole_z(leg, &source),
                        source_toe: pos_of(&source[leg.src_toe.unwrap_or(leg.src_foot)]),
                        source_rotation: world_rot(&source[leg.src_foot]),
                        contact: None,
                        swing_clearance: 0.0,
                        swing: None,
                    }
                })
                .collect();
            frames.push(legs);
        }

        let rigid = self.toe_limits == [0.0; 2];
        let bases: Vec<_> = self
            .legs
            .iter()
            .map(|leg| {
                let delta = leg.tgt_toe.map_or([0.0, 1.0, 0.0], |toe| {
                    v_sub(
                        pos_of(&self.tgt_rest_w[toe]),
                        pos_of(&self.tgt_rest_w[leg.tgt_foot]),
                    )
                });
                BootBasis {
                    rest: self.tgt_rest_rot[leg.tgt_foot],
                    forward: v_norm([delta[0], delta[1], 0.0]).unwrap_or([0.0, 1.0, 0.0]),
                }
            })
            .collect();
        for (li, leg) in self.legs.iter_mut().enumerate() {
            if leg.sole.is_empty() {
                continue;
            }
            let rest_rotation = bases[li].rest;
            let boot_forward = rigid.then_some(bases[li].forward);
            for plant in &mut leg.plants {
                let first = times
                    .partition_point(|&time| time < plant.start)
                    .min(times.len() - 1);
                let last = times
                    .partition_point(|&time| time <= plant.end)
                    .saturating_sub(1)
                    .max(first);
                let mid = (first + last) / 2;
                let sample = frames[mid][li];
                plant.ankle = v_scale(
                    frames[first..=last]
                        .iter()
                        .map(|frame| frame[li].ankle)
                        .fold([0.0; 3], v_add),
                    1.0 / (last - first + 1) as f64,
                );
                plant.rotation = sample.flat_rotation;
                plant.toe_rotation = leg.tgt_toe.map(|toe| world_rot(&self.tgt_rest_l[toe]));
                plant.toe = sample
                    .toe
                    .map(|(offset, _)| v_add(plant.ankle, q_rot(plant.rotation, offset)));
                // Expand flat support to the continuous heel and toe contact.
                // A low ankle alone can also be the other side of a nearby step.
                let mut begin = first;
                let mut end = last;
                let near_edge = |i: usize, edge: usize, flat: usize| {
                    let pose = &frames[i][li];
                    let (_, point, _) = pose.lowest(&leg.sole, pose.rotation);
                    let flat_point = q_rot(plant.rotation, point);
                    let pivot = v_add(pose.ankle, v_sub(q_rot(pose.rotation, point), flat_point));
                    let clearance = if edge == 0 { 0.010 } else { 0.018 };
                    let patch = if rigid && edge == 0 && last - first < 2 {
                        0.045
                    } else {
                        0.095
                    };
                    (pivot[0] - plant.ankle[0]).hypot(pivot[1] - plant.ankle[1]) < patch
                        && pose.source_sole[edge] - frames[flat][li].source_sole[edge] < clearance
                        && (times[flat] - times[i]).abs() < 0.20
                };
                while begin > 0 && near_edge(begin - 1, 0, first) {
                    begin -= 1;
                }
                while end + 1 < times.len() {
                    let i = end + 1;
                    let toe_on_patch = rigid && {
                        // A stiff boot can keep its toe down as the tracked toe
                        // joint rises. Check travel along the floor as well as height.
                        let toe = frames[i][li].source_toe;
                        let start = frames[last][li].source_toe;
                        let step = v_sub(toe, frames[end][li].source_toe);
                        let travel = v_sub(toe, start);
                        let scale = self.stride_ratio;
                        travel[0].hypot(travel[1]) * scale < 0.040
                            && step[0].hypot(step[1]) * scale
                                < 0.30 * f64::from(times[i] - times[end])
                            && travel[2] * self.hip_ratio < 0.062
                            && times[i] - times[last] < 0.30
                    };
                    if !near_edge(i, 1, last) && !toe_on_patch {
                        break;
                    }
                    end += 1;
                }
                let flat_exit = frames[last][li].ankle[2];
                let heel_leads = boot_forward.is_some_and(|forward| {
                    let approach = &frames[begin][li];
                    let (_, point, _) = approach.lowest(&leg.sole, approach.rotation);
                    v_dot(q_rot(rest_rotation, point), forward) < 0.0
                });
                for (i, frame) in frames.iter_mut().enumerate().take(end + 1).skip(begin) {
                    if frame[li].contact.is_some() && i < first {
                        continue;
                    }
                    let pose = &mut frame[li];
                    let flat = (first..=last).contains(&i);
                    let phase = if i < first {
                        BootPhase::Heel {
                            load: if heel_leads {
                                smooth_unit(f64::from(
                                    (times[first] - times[i]) / (times[first] - times[begin]),
                                ))
                            } else {
                                0.0
                            },
                        }
                    } else if flat {
                        BootPhase::Flat
                    } else {
                        BootPhase::Toe {
                            rise: (pose.ankle[2] - flat_exit).max(0.0),
                        }
                    };
                    let orientation = boot_forward.map(|forward| {
                        pose.boot_orientation(
                            &leg.sole,
                            rest_rotation,
                            if flat { plant.rotation } else { pose.flat_rotation },
                            forward,
                            self.planted_side_roll,
                            phase,
                        )
                    });
                    pose.contact = Some(SoleContact {
                        ankle: plant.ankle,
                        rotation: plant.rotation,
                        flat,
                        orientation,
                    });
                }
            }

        }
        if self.legs.len() == 2 && self.legs.iter().all(|leg| !leg.sole.is_empty()) {
            self.bridge_walking_support(&times, &mut frames, &source_hips, &bases, rigid);
        }
        let mut turn_limit = vec![[f64::INFINITY; 2]; times.len()];
        for (li, leg) in self.legs.iter().enumerate() {
            if leg.sole.is_empty() {
                continue;
            }
            let mut first = 0;
            while first < times.len() {
                if frames[first][li].contact.is_some() {
                    first += 1;
                    continue;
                }
                let mut end = first + 1;
                while end < times.len() && frames[end][li].contact.is_none() {
                    end += 1;
                }
                let release = first.saturating_sub(1);
                let landing = end.min(times.len() - 1);
                if release < landing {
                    let before = times[release];
                    let span = times[landing] - before;
                    let swing = BootSwing {
                        release,
                        landing,
                        leading: first == 0,
                        trailing: end == times.len(),
                        deepest: frames[first..=first.midpoint(landing)].iter()
                            .map(|frame| bases[li].angles(frame[li].rotation).pitch)
                            .fold(0.0, f64::min),
                    };
                    if rigid {
                        for boundary in [
                            (!swing.leading).then_some(release),
                            (!swing.trailing).then_some(landing),
                        ].into_iter().flatten() {
                            let a = boundary.saturating_sub(6).max(1);
                            let b = (boundary + 5).min(times.len() - 2);
                            let peak = (a..=b)
                                .map(|j| v_len(turn_acceleration(
                                    frames[j - 1][li].source_rotation,
                                    frames[j][li].source_rotation,
                                    frames[j + 1][li].source_rotation,
                                )))
                                .fold(0.0, f64::max);
                            for frame in &mut turn_limit[a..=b] {
                                frame[li] = frame[li].min((1.27 * peak).max(0.002));
                            }
                        }
                    }
                    for (i, frame) in frames.iter_mut().enumerate().take(end).skip(first) {
                        if !swing.leading && !swing.trailing {
                            let u = f64::from((times[i] - before) / span);
                            frame[li].swing_clearance =
                                0.014 * smooth_unit(u / 0.35) * smooth_unit((1.0 - u) / 0.35);
                        }
                        frame[li].swing = rigid.then_some(swing);
                    }
                }
                first = end;
            }
        }

        let mut track = vec![[0.0_f64; CONTACT_CHANNELS]; times.len()];
        let orientation_iterations = if rigid { 25 } else { 9 };
        let iterations = orientation_iterations + if rigid { 3 } else { 0 };
        let grip_lags = if rigid { 2 } else { 1 };
        for iteration in 0..iterations {
            let settle = iteration >= orientation_iterations;
            let mut solve = ContactSystem::new(times.len() * CONTACT_CHANNELS);
            let mut knee_curves = vec![[None; 2]; times.len()];
            for (i, (poses, channels)) in frames.iter().zip(&track).enumerate() {
                let start = i * CONTACT_CHANNELS;
                for channel in 0..CONTACT_CHANNELS {
                    let id = start + channel;
                    if settle && channel >= 2 && (channel - 2) % 6 >= 3 {
                        // Settle the translations once the supporting edge has
                        // been chosen. Reopening its orientation on the last
                        // linearization can switch which edge is active again.
                        solve.term(&[(id, 1.0)], channels[channel], 1e12);
                    }
                    let size = if channel < 2 {
                        0.08
                    } else if (channel - 2) % 6 < 2 {
                        15.0
                    } else {
                        0.4
                    };
                    solve.term(&[(id, 1.0)], 0.0, size);
                    if i > 0 && i + 1 < times.len() {
                        let curvature = match (channel < 2, rigid) {
                            (true, true) => 12_000_000.0,
                            (true, false) => 3_500_000.0,
                            (false, _) => 1_300.0,
                        };
                        solve.term(
                            &[
                                (id - CONTACT_CHANNELS, 1.0),
                                (id, -2.0),
                                (id + CONTACT_CHANNELS, 1.0),
                            ],
                            0.0,
                            curvature,
                        );
                    }
                }
                let roll_limit = 0.20 * CONTACT_ROLL_SCALE;
                let roll = channels[1];
                if roll.abs() > roll_limit {
                    solve.term(
                        &[(start + 1, 1.0)],
                        roll.clamp(-roll_limit, roll_limit),
                        500.0,
                    );
                }
                let (pelvis_turn, pelvis_centre, roll_axis) = if let [a, b] = poses.as_slice() {
                    let (turn, centre) = pelvis_roll(a.hip, b.hip, roll / CONTACT_ROLL_SCALE);
                    let span = v_sub(b.hip, a.hip);
                    (
                        turn,
                        centre,
                        v_norm([span[1], -span[0], 0.0]).unwrap_or([0.0, 1.0, 0.0]),
                    )
                } else {
                    (Q_ID, [0.0; 3], [0.0; 3])
                };
                for (li, pose) in poses.iter().enumerate() {
                    let leg = &self.legs[li];
                    if leg.sole.is_empty() {
                        continue;
                    }
                    let channel = if leg.is_left { 2 } else { 8 };
                    let x = start + channel;
                    let shift = std::array::from_fn(|axis| channels[channel + axis]);
                    let correction = std::array::from_fn(|axis| channels[channel + 3 + axis]);
                    let rotation = apply_rotation_vector(pose.rotation, correction);
                    let (_, point, sole) = pose.lowest(&leg.sole, rotation);
                    let turn = if rigid { correction } else { [0.0; 3] };
                    let jacobian = |axis| contact_jacobian(x, axis, sole, turn);
                    let rotation_shift = |axis| {
                        let coeffs = jacobian(axis);
                        coeffs[1..]
                            .iter()
                            .zip(correction)
                            .map(|(&(_, dx), a)| dx * a)
                            .sum::<f64>()
                    };
                    let floor = self.tgt_floor_z - pose.ankle[2] - sole[2];
                    if let Some(contact) = pose.contact {
                        // Use the reference edge for the horizontal anchor.
                        // The lowest corner can alternate across the width of
                        // a nearly level edge during the height solve.
                        let pivot = contact.orientation.map_or(point, |boot| boot.pivot);
                        let posed_pivot = if contact.orientation.is_some() {
                            q_rot(rotation, pivot)
                        } else {
                            sole
                        };
                        let anchor = v_add(contact.ankle, q_rot(contact.rotation, pivot));
                        for axis in 0..2 {
                            let coefficients = contact_jacobian(x, axis, posed_pivot, turn);
                            let delta = coefficients[1..]
                                .iter()
                                .zip(correction)
                                .map(|(&(_, dx), a)| dx * a)
                                .sum::<f64>();
                            solve.term(
                                &coefficients,
                                anchor[axis] - pose.ankle[axis] - posed_pivot[axis] + delta,
                                if contact.flat {
                                    160_000.0
                                } else if let Some(boot) = contact.orientation {
                                    if boot.pitch_weight > 8_000.0 {
                                        220_000.0
                                    } else {
                                        65_000.0
                                    }
                                } else {
                                    14_400.0
                                },
                            );
                        }
                        let (height, weight) = if contact.orientation.is_some() {
                            (0.00085, 8_000_000.0)
                        } else if contact.flat {
                            // Allow for small skin and reach differences on moving
                            // legs. A sole held for the whole clip sits flush.
                            let full_clip_hold = leg.plants.first().is_some_and(|plant| {
                                plant.start == 0.0 && self.duration() - plant.end <= 1e-5
                            });
                            (if full_clip_hold { 0.0 } else { 0.0011 }, 1_152_000.0)
                        } else {
                            (0.0, 576_000.0)
                        };
                        solve.term(&jacobian(2), floor + rotation_shift(2) + height, weight);
                        if let Some(boot) = contact.orientation {
                            // Include the other edges near the floor. When the
                            // lowest corner changes, a tangent to that corner alone
                            // can trade penetration on one side for lift on the other.
                            let mut edges = [[0.0, 0.0, f64::INFINITY]; 4];
                            for vertex in &leg.sole {
                                let point = q_rot(rotation, pose.sole_point(vertex));
                                let side = usize::from(v_dot(point, boot.axes[1]) >= 0.0);
                                let toe = usize::from(v_dot(point, boot.axes[0]) >= 0.0);
                                let slot = &mut edges[2 * toe + side];
                                if point[2] < slot[2] {
                                    *slot = point;
                                }
                            }
                            for point in edges {
                                let height = point[2] + pose.ankle[2] + shift[2] - self.tgt_floor_z;
                                if height < 0.0002 && point != sole {
                                    let coefficients = contact_jacobian(x, 2, point, turn);
                                    let rotation_shift = coefficients[1..]
                                        .iter()
                                        .zip(correction)
                                        .map(|(&(_, dx), a)| dx * a)
                                        .sum::<f64>();
                                    let current = shift[2] + rotation_shift;
                                    solve.term(&coefficients, current - height + 0.0002, 4_000_000.0);
                                }
                            }
                            let desired = v_scale(
                                rotation_vector(q_mul(boot.rotation, q_inv(pose.rotation))),
                                CONTACT_PITCH_SCALE,
                            );
                            // Roll follows the floor across the sole. Give pitch
                            // more freedom so the knee can share the correction.
                            let turn_term = |axis: V3| {
                                std::array::from_fn::<_, 3, _>(|i| (x + 3 + i, axis[i]))
                            };
                            let weights = if contact.flat {
                                [128_000.0, 40_000.0, 65_000.0]
                            } else {
                                [128_000.0, boot.pitch_weight, 900.0]
                            };
                            for (axis, weight) in boot.axes.into_iter().zip(weights) {
                                solve.term(&turn_term(axis), v_dot(desired, axis), weight);
                            }
                        } else if contact.flat {
                            let desired = v_scale(
                                rotation_vector(q_mul(contact.rotation, q_inv(pose.rotation))),
                                CONTACT_PITCH_SCALE,
                            );
                            for (i, value) in desired.into_iter().enumerate() {
                                solve.term(&[(x + 3 + i, 1.0)], value, 96_000.0);
                            }
                        }
                    } else {
                        let minimum = floor + pose.swing_clearance.max(0.01);
                        let proximity = shift[2] - minimum;
                        if proximity < 0.001 {
                            solve.term(&jacobian(2), minimum + rotation_shift(2), 457_600.0);
                        }
                        if rigid && shift[2] < floor {
                            solve.term(&jacobian(2), floor + rotation_shift(2), 4_000_000.0);
                        }
                    }
                    let rotation_at = |k: usize| {
                        apply_rotation_vector(
                            frames[k][li].rotation,
                            std::array::from_fn(|axis| track[k][channel + 3 + axis]),
                        )
                    };
                    if let Some(swing) = pose.swing {
                        let u = f64::from(
                            (times[i] - times[swing.release])
                                / (times[swing.landing] - times[swing.release]),
                        );
                        let rotation = swing.orientation(
                            bases[li],
                            pose.rotation,
                            rotation_at(swing.release),
                            rotation_at(swing.landing),
                            u,
                        );
                        let desired = v_scale(
                            rotation_vector(q_mul(rotation, q_inv(pose.rotation))),
                            CONTACT_PITCH_SCALE,
                        );
                        for (axis, value) in desired.into_iter().enumerate() {
                            solve.term(&[(x + 3 + axis, 1.0)], value, 92_000.0);
                        }
                        if !swing.leading && u <= 0.5 {
                            let current = bases[li].angles(rotation);
                            let previous = bases[li].angles(rotation_at(i - 1));
                            let reversal = current.pitch - previous.pitch;
                            if reversal > 0.0 {
                                let old = &track[i - 1][channel + 3..channel + 6];
                                let old = [old[0], old[1], old[2]];
                                let gradient = exp_gradient(
                                    v_scale(correction, CONTACT_PITCH_SCALE.recip()), current.side(),
                                );
                                let old_gradient = exp_gradient(
                                    v_scale(old, CONTACT_PITCH_SCALE.recip()), previous.side(),
                                );
                                let applied = v_dot(gradient, correction) - v_dot(old_gradient, old);
                                let coefficients = std::array::from_fn::<_, 6, _>(|j| {
                                    let axis = j % 3;
                                    if j < 3 {
                                        (x + 3 + axis - CONTACT_CHANNELS, -old_gradient[axis])
                                    } else {
                                        (x + 3 + axis, gradient[axis])
                                    }
                                });
                                solve.term(
                                    &coefficients,
                                    applied - reversal * CONTACT_PITCH_SCALE,
                                    500_000.0,
                                );
                            }
                        }
                    }
                    if rigid && i > 0 && i + 1 < times.len() && turn_limit[i][li].is_finite() {
                        let incoming = rotation_vector(q_mul(rotation, q_inv(rotation_at(i - 1))));
                        let outgoing = rotation_vector(q_mul(rotation_at(i + 1), q_inv(rotation)));
                        let acceleration = v_sub(outgoing, incoming);
                        let length = v_len(acceleration);
                        let limit = turn_limit[i][li];
                        if length > 0.9 * limit {
                            let direction = v_scale(acceleration, length.recip());
                            let gradients = [
                                log_gradient(incoming, direction, true),
                                v_scale(v_add(log_gradient(incoming, direction, false),
                                    log_gradient(outgoing, direction, true)), -1.0),
                                log_gradient(outgoing, direction, false),
                            ];
                            let mut terms = [(0, 0.0); 9];
                            let mut applied = 0.0;
                            for (offset, world_gradient) in gradients.into_iter().enumerate() {
                                let key = i + offset - 1;
                                let turn = std::array::from_fn(|axis| track[key][channel + 3 + axis]);
                                let coefficients = exp_gradient(
                                    v_scale(turn, CONTACT_PITCH_SCALE.recip()), world_gradient,
                                );
                                applied += v_dot(turn, coefficients);
                                for (axis, coefficient) in coefficients.into_iter().enumerate() {
                                    terms[3 * offset + axis] =
                                        (key * CONTACT_CHANNELS + channel + 3 + axis, coefficient);
                                }
                            }
                            solve.term(
                                &terms,
                                applied - (length - limit).max(0.0) * CONTACT_PITCH_SCALE,
                                30_000_000.0,
                            );
                        }
                    }
                    for lag in 1..=grip_lags {
                        if iteration == 0 || i < lag || shift[2] - floor >= 0.006 {
                            continue;
                        }
                        let previous = &frames[i - lag][li];
                        let old_x = x - lag * CONTACT_CHANNELS;
                        let old = &track[i - lag];
                        let old_shift = std::array::from_fn(|axis| old[channel + axis]);
                        let old_correction = std::array::from_fn(|axis| old[channel + 3 + axis]);
                        let old_rotation = apply_rotation_vector(previous.rotation, old_correction);
                        let (vertex, _, old_point) = previous.lowest(&leg.sole, old_rotation);
                        let same = q_rot(rotation, pose.sole_point(vertex));
                        let old_place = v_add(v_add(previous.ankle, old_shift), old_point);
                        let place = v_add(v_add(pose.ankle, shift), same);
                        let old_height = old_place[2] - self.tgt_floor_z;
                        let height = place[2] - self.tgt_floor_z;
                        // Rolling contact may move from one edge to another. While
                        // the same vertex stays loaded it must have zero ground speed.
                        let near_floor = smooth_unit((0.006 - height.max(old_height)) / 0.004);
                        let supported = smooth_unit((0.014 + height.min(old_height)) / 0.009);
                        let same_patch = pose
                            .contact
                            .zip(previous.contact)
                            .is_some_and(|(a, b)| a.orientation.is_some() && a.ankle == b.ankle);
                        let grip = if same_patch && lag == 1 {
                            0.6 + 0.4 * near_floor
                        } else {
                            near_floor * supported
                        };
                        if grip > 0.0 {
                            for axis in 0..2 {
                                let a = contact_jacobian(x, axis, same, turn);
                                let old_turn = if rigid { old_correction } else { [0.0; 3] };
                                let b = contact_jacobian(old_x, axis, old_point, old_turn)
                                    .map(|(index, value)| (index, -value));
                                let terms = std::array::from_fn::<_, 8, _>(|j| {
                                    if j < 4 { a[j] } else { b[j - 4] }
                                });
                                let current = terms
                                    .iter()
                                    .map(|&(index, value)| {
                                        value
                                            * track[index / CONTACT_CHANNELS]
                                                [index % CONTACT_CHANNELS]
                                    })
                                    .sum::<f64>();
                                solve.term(
                                    &terms,
                                    current + old_place[axis] - place[axis],
                                    if rigid {
                                        let strength = if lag == 1 && same_patch {
                                            360_000.0
                                        } else {
                                            280_000.0
                                        };
                                        strength * grip
                                    } else {
                                        76_800.0 * grip
                                    },
                                );
                            }
                        }
                    }
                    if !pose.contact.is_some_and(|contact| contact.flat) {
                        // Off the flat sole, keep the calibrated orientation. A small
                        // correction toward level can make room for a deeper boot.
                        let tilt = rotation_vector(q_mul(pose.flat_rotation, q_inv(pose.rotation)));
                        let bound = 6.0_f64.to_radians() * CONTACT_PITCH_SCALE;
                        let preferred = v_norm(tilt).map_or([0.0; 3], |axis| {
                            v_scale(
                                axis,
                                v_dot(correction, axis)
                                    .clamp(0.0, bound.min(v_len(tilt) * CONTACT_PITCH_SCALE)),
                            )
                        });
                        for (i, value) in preferred.into_iter().enumerate() {
                            solve.term(&[(x + 3 + i, 1.0)], value, 1_040.0);
                        }
                    }

                    let hip_relative = q_rot(pelvis_turn, v_sub(pose.hip, pelvis_centre));
                    let hip = v_add(v_add(pelvis_centre, hip_relative), [0.0, 0.0, channels[0]]);
                    let roll_jacobian =
                        v_scale(v_cross(roll_axis, hip_relative), CONTACT_ROLL_SCALE.recip());
                    let ray = v_sub(v_add(pose.ankle, shift), hip);
                    let distance = v_len(ray);
                    let direction = v_norm(ray).unwrap_or([0.0, 0.0, -1.0]);
                    let radius = pose.radius.min(pose.max_reach);
                    let radial = [
                        (start, -direction[2]),
                        (start + 1, -v_dot(direction, roll_jacobian)),
                        (x, direction[0]),
                        (x + 1, direction[1]),
                        (x + 2, direction[2]),
                    ];
                    let value = v_dot(direction, shift)
                        - direction[2] * channels[0]
                        - v_dot(direction, roll_jacobian) * roll;
                    let bend = (pose.max_reach - radius).max(0.0);
                    // A small loss of reach can introduce a large angular error
                    // near a straight knee. Keep that part of the curve stiff.
                    let stiffness = (320.0 + 16.0 / (0.008 + bend)) * 2.0;
                    solve.term(&radial, value + radius - distance, stiffness);
                    let loaded_boot = pose.contact.is_some_and(|c| c.orientation.is_some());
                    let reach = pose.max_reach - if loaded_boot { 0.0004 } else { 0.0 };
                    if distance > reach {
                        let weight = if loaded_boot { 1_600_000.0 } else { 24_500.0 };
                        solve.term(&radial, value + reach - distance, weight);
                    }
                    let [upper, lower] = pose.lengths;
                    let knee_angle = |length: f64| {
                        ((length * length - upper * upper - lower * lower) / (2.0 * upper * lower))
                            .clamp(-1.0, 1.0)
                            .acos()
                    };
                    // The reach-to-bend derivative is singular at full extension.
                    // Continue linearly through that end of the range for fitting.
                    let floor_angle = 5.0_f64.to_radians();
                    let bend_radius =
                        (upper * upper + lower * lower + 2.0 * upper * lower * floor_angle.cos())
                            .sqrt();
                    let at = distance.min(bend_radius);
                    let angle = knee_angle(at);
                    let slope = -at / (upper * lower * angle.sin().max(floor_angle.sin()));
                    let corrected_angle = angle + slope * (distance - at);
                    let scale = 0.10;
                    let curve = KneeCurveSample {
                        slope: radial.map(|(id, coefficient)| (id, coefficient * slope * scale)),
                        constant: (corrected_angle - knee_angle(radius) - slope * value) * scale,
                    };
                    if rigid {
                        solve.term(&curve.slope, -curve.constant, 8_000.0);
                    }
                    knee_curves[i][li] = Some(curve);
                }
            }
            for samples in knee_curves.windows(3) {
                for side in 0..2 {
                    if let [Some(a), Some(b), Some(c)] =
                        [samples[0][side], samples[1][side], samples[2][side]]
                    {
                        let directions = [(a, 1.0), (b, -2.0), (c, 1.0)];
                        let terms = std::array::from_fn::<_, 15, _>(|j| {
                            let (sample, weight) = directions[j / 5];
                            let (id, coefficient) = sample.slope[j % 5];
                            (id, weight * coefficient)
                        });
                        solve.term(
                            &terms,
                            -a.constant + 2.0 * b.constant - c.constant,
                            if iteration < 2 {
                                10.0
                            } else if rigid {
                                600_000.0
                            } else {
                                55_000.0
                            },
                        );
                    }
                }
            }
            let values = solve.finish();
            for (row, values) in track.iter_mut().zip(values.chunks_exact(CONTACT_CHANNELS)) {
                // Contact corners and the active floor penalty can change between
                // linearizations. Damping keeps competing edges from alternating.
                let step = if iteration == 0 || settle {
                    1.0
                } else if rigid {
                    0.40
                } else {
                    0.55
                };
                for (value, &next) in row.iter_mut().zip(values) {
                    *value += step * (next - *value);
                }
            }
            if rigid && iteration + 1 == orientation_iterations {
                for (li, leg) in self.legs.iter().enumerate() {
                    let channel = if leg.is_left { 2 } else { 8 };
                    constrain_boot_turns(&frames, &mut track, &turn_limit, li, channel, bases[li]);
                }
            }
        }
        let mut height: Vec<_> = track.iter().map(|frame| frame[0]).collect();
        height.sort_by(f64::total_cmp);
        self.pelvis_height_constant = percentile(&height, 0.5);
        self.contact_track = times.iter().copied().zip(track).collect();
        if leg_gap > 0.0 && !triangles.is_empty() {
            clearance::prepare(self, triangles, leg_gap, &times, &frames);
        }
    }

    fn bridge_walking_support(
        &self,
        times: &[f32],
        frames: &mut [Vec<ContactPose>],
        source_hips: &[f64],
        bases: &[BootBasis],
        rigid: bool,
    ) {
        let toe_rest: Vec<_> = self
            .legs
            .iter()
            .map(|leg| {
                if leg.source_sole.is_empty() {
                    leg.src_toe
                        .map_or(0.0, |toe| pos_of(&self.src_rest_w[toe])[2] - self.src_ground_z)
                } else {
                    0.0
                }
            })
            .collect();
        let mut first = 0;
        let mut last_landing = None;
        while first < frames.len() {
            let adjacent_transfer = rigid && first > 0 && (0..2).any(|li| {
                frames[first - 1][li].contact.is_some()
                    && frames[first - 1][1 - li].contact.is_none()
                    && frames[first][li].contact.is_none()
                    && frames[first][1 - li].contact.is_some()
            });
            if !adjacent_transfer && frames[first].iter().any(|pose| pose.contact.is_some()) {
                if first > 0 && (0..2).any(|leg| frames[first][leg].contact.is_some()
                    && frames[first - 1][leg].contact.is_none())
                {
                    last_landing = Some(first);
                }
                first += 1;
                continue;
            }
            let end = if adjacent_transfer {
                first
            } else {
                (first + 1..frames.len())
                    .find(|&i| frames[i].iter().any(|pose| pose.contact.is_some()))
                    .unwrap_or(frames.len())
            };
            let left = first.saturating_sub(1);
            let right = end.min(frames.len() - 1);
            let mid = left.midpoint(right);
            let flight = left < mid && mid < right && {
                let ascend = (source_hips[mid] - source_hips[left])
                    / f64::from(times[mid] - times[left]);
                let descend = (source_hips[right] - source_hips[mid])
                    / f64::from(times[right] - times[mid]);
                // A moving marker alone is weak flight evidence. Both
                // source soles must clear the floor during a ballistic arc.
                2.0 * (descend - ascend) / f64::from(times[right] - times[left]) < -4.5
                    && frames[first..end].iter().filter(|frame| {
                        frame.iter().zip(&toe_rest).all(|(pose, toe)| {
                            pose.source_sole[0].min(pose.source_sole[1] - toe)
                                - self.src_ground_z > 0.022
                        })
                    }).count() * 3 >= 2 * (end - first)
            };
            if !rigid {
                // A flexible shoe can keep its own toe flex. Close an isolated
                // missing sample at a weight transfer without changing its roll.
                if !flight && first > 0 && end == first + 1
                    && let Some(li) = frames[left].iter().position(|pose| pose.contact.is_some())
                {
                    frames[first][li].contact = frames[left][li].contact.map(|contact| SoleContact {
                        flat: false,
                        ..contact
                    });
                }
                first = end;
                continue;
            }
            if !flight && first > 0 && end < frames.len() {
                let outgoing = frames[left].iter().position(|pose| pose.contact.is_some());
                if let Some(li) = outgoing.filter(|&li| frames[end][li].contact.is_none()) {
                    let step = last_landing.map_or(0.6, |landing| times[end] - times[landing]);
                    let overlap = (0.10 * step).clamp(0.025, 0.10);
                    let end_hold = times.partition_point(|&time| time <= times[end] + overlap);
                    let contact = frames[left][li].contact.expect("outgoing support");
                    let boot = contact.orientation.expect("rigid support orientation");
                    let basis = bases[li];
                    let release = basis.angles(boot.rotation);
                    let previous = frames[left.saturating_sub(1)][li].contact
                        .and_then(|contact| contact.orientation)
                        .map_or(release.pitch, |boot| basis.angles(boot.rotation).pitch);
                    let speed = ((release.pitch - previous) * 48.0).clamp(-1.6, -0.25);
                    let sole = &self.legs[li].sole;
                    let original = frames[left][li];
                    let (_, _, loaded) = original.lowest(sole, boot.rotation);
                    let (_, _, level) = original.lowest(sole, contact.rotation);
                    for i in first..end_hold {
                        let pose = &mut frames[i][li];
                        if pose.contact.is_some() {
                            break;
                        }
                        let reference = pose.boot_orientation(
                            sole,
                            basis.rest,
                            contact.rotation,
                            basis.forward,
                            self.planted_side_roll,
                            BootPhase::Toe { rise: (level[2] - loaded[2]
                                + pose.ankle[2] - original.ankle[2]).max(0.0) },
                        );
                        let elapsed = f64::from(times[i] - times[left]);
                        let pitch = basis.angles(reference.rotation).pitch
                            .clamp((release.pitch + speed * elapsed - 3.0 * elapsed * elapsed)
                                .max(-0.88).min(release.pitch), release.pitch);
                        let rotation = basis.rotation(BootAngles { pitch, ..release });
                        let angles = basis.angles(rotation);
                        pose.contact = Some(SoleContact {
                            flat: false,
                            orientation: Some(BootOrientation {
                                rotation,
                                axes: [
                                    q_rot(rotation, basis.local_forward()),
                                    angles.side(),
                                    v_cross(angles.side(), q_rot(rotation, basis.local_forward())),
                                ],
                                pitch_weight: 50_000.0,
                                ..boot
                            }),
                            ..contact
                        });
                    }
                }
            } else if !flight && first == 0 && end < frames.len() && times[end] <= 0.13 {
                // A clip can open between the true strike and the first flat plant.
                let li = frames[end].iter().position(|pose| pose.contact.is_some())
                    .expect("first support");
                let contact = frames[end][li].contact;
                for frame in &mut frames[..end] {
                    frame[li].contact = contact;
                }
            }
            first = end;
        }
    }

    fn contact_pose_at(&self, t: f32) -> [f64; CONTACT_CHANNELS] {
        let i = self.contact_track.partition_point(|sample| sample.0 <= t);
        let Some(&(a, x)) = i.checked_sub(1).and_then(|i| self.contact_track.get(i)) else {
            return [0.0; CONTACT_CHANNELS];
        };
        let Some(&(b, y)) = self.contact_track.get(i) else {
            return x;
        };
        let u = f64::from((t - a) / (b - a));
        std::array::from_fn(|channel| {
            let prev = i.checked_sub(2).and_then(|i| self.contact_track.get(i));
            let next = self.contact_track.get(i + 1);
            let out = prev.map_or(y[channel] - x[channel], |&(p, values)| {
                (y[channel] - values[channel]) * f64::from((b - a) / (b - p))
            });
            let into = next.map_or(y[channel] - x[channel], |&(n, values)| {
                (values[channel] - x[channel]) * f64::from((b - a) / (n - a))
            });
            let mix = smooth_unit(u);
            x[channel] + (y[channel] - x[channel]) * mix + out * u * (1.0 - u).powi(2)
                - into * u * u * (1.0 - u)
        })
    }

    fn foot_goal(
        &self,
        leg: &CompiledLeg,
        worlds: &[Mat4d],
        t: f32,
        track: &[f64; CONTACT_CHANNELS],
    ) -> FootGoal {
        let ankle = pos_of(&worlds[leg.tgt_foot]);
        let rotation = q_mul(world_rot(&worlds[leg.tgt_foot]), leg.pitch_turn);
        let weight = f64::from(leg.plants.iter().any(|plant| plant.contains(t)));
        if !self.contact_track.is_empty() && !leg.sole.is_empty() {
            let i = if leg.is_left { 2 } else { 8 };
            return FootGoal {
                position: v_add(ankle, [track[i], track[i + 1], track[i + 2]]),
                rotation: apply_rotation_vector(
                    rotation,
                    [track[i + 3], track[i + 4], track[i + 5]],
                ),
                weight,
                clearance: track[i + 2].max(0.0),
                turn: true,
            };
        }
        let (position, weight, locked, _) = if self.plant_lock {
            blended_plant(&leg.plants, t, ankle, PLANT_BLEND_SECONDS)
        } else {
            (ankle, 0.0, Q_ID, None)
        };
        FootGoal {
            position,
            rotation: q_slerp(rotation, locked, weight),
            weight,
            clearance: 0.0,
            turn: leg.pitch_degrees != 0.0,
        }
    }

    fn apply_foot_locks(&self, t: f32, locals: &mut [Mat4d], worlds: &mut [Mat4d]) {
        let track = self.contact_pose_at(t);
        let offset = self.pelvis_offset_at(t);
        let goals: Vec<_> = self
            .legs
            .iter()
            .map(|leg| self.foot_goal(leg, worlds, t, &track))
            .collect();
        if let Some(pelvis) = self.tgt_pelvis.or(self.tgt_root) {
            let angle = track[1] / CONTACT_ROLL_SCALE;
            let (turn, centre) = match self.legs.as_slice() {
                [a, b] if angle.abs() > 1e-8 => pelvis_roll(
                    pos_of(&worlds[a.tgt_thigh]),
                    pos_of(&worlds[b.tgt_thigh]),
                    angle,
                ),
                _ => (Q_ID, [0.0; 3]),
            };
            if offset != [0.0; 3] || turn != Q_ID {
                // Save upper-spine world rotation before applying `pelvis_roll` so hip-leveling roll
                // NEVER leans the trunk, shoulders, neck, or head sideways.
                let spine_child = (turn != Q_ID)
                    .then(|| {
                        self.chains
                            .iter()
                            .find(|c| c.name == "spine" && c.tgt_nodes.len() >= 2)
                            .map(|c| c.tgt_nodes[1])
                    })
                    .flatten();
                let pre_spine_rot = spine_child.map(|sc| world_rot(&worlds[sc]));
                let old = &worlds[pelvis];
                let target = v_add(
                    v_add(centre, q_rot(turn, v_sub(pos_of(old), centre))),
                    offset,
                );
                set_node_world_tr(
                    &self.target,
                    locals,
                    worlds,
                    pelvis,
                    Some(target),
                    q_mul(turn, world_rot(old)),
                );
                if let (Some(sc), Some(saved_r)) = (spine_child, pre_spine_rot) {
                    set_node_world_tr(&self.target, locals, worlds, sc, None, saved_r);
                }
            }
        }
        for (leg, goal) in self.legs.iter().zip(goals) {
            if goal.weight == 0.0 && !goal.turn {
                continue;
            }
            let chain = [leg.tgt_thigh, leg.tgt_shin, leg.tgt_foot];
            if v_len(v_sub(goal.position, pos_of(&worlds[leg.tgt_foot]))) > 1e-8 {
                solve_two_bone_with_reach(
                    &self.target.nodes,
                    locals,
                    worlds,
                    &chain.map(|i| i as u32),
                    goal.position,
                    None,
                    1.0,
                    self.leg_reach,
                );
            }
            set_node_world_tr(
                &self.target,
                locals,
                worlds,
                leg.tgt_foot,
                None,
                goal.rotation,
            );
        }
    }

    /// Smoothly distributes any remaining `pelvis -> neck` lateral roll discrepancy (from rest-pose
    /// contrapposto, zero-offset source spine helpers, or `pelvis_roll`) across the upper spine
    /// bones so the target trunk matches the recording's lateral roll within < 0.5 deg while
    /// keeping sagittal pitch and axial twist untouched.
    fn align_trunk_roll(&self, src_worlds: &[Mat4d], locals: &mut [Mat4d], worlds: &mut [Mat4d]) {
        let Some(tp) = self.tgt_pelvis else { return };
        let Some(sp) = self.src_pelvis else { return };
        let Some(spine_chain) = self.chains.iter().find(|c| c.name == "spine" && c.tgt_nodes.len() >= 2) else {
            return;
        };
        let Some(tn) = find_node(&self.target, "neck").or_else(|| {
            self.chains
                .iter()
                .find(|c| c.name == "neck_head")
                .and_then(|c| c.tgt_nodes.first().copied())
        }) else {
            return;
        };
        let Some(sn) = find_node(&self.source, "neck").or_else(|| {
            self.chains
                .iter()
                .find(|c| c.name == "neck_head")
                .and_then(|c| c.src_nodes.first().copied())
        }) else {
            return;
        };

        let (_, tgt_chains_map) = detect_chains(&self.target);
        let tgt_rest_fwd = detect_facing_xy(&self.target, &self.tgt_rest_w, &tgt_chains_map)
            .map_or([0.0, -1.0, 0.0], |[fx, fy]| [fx, fy, 0.0]);
        let tgt_p_delta = q_mul(world_rot(&worlds[tp]), q_inv(self.tgt_rest_rot[tp]));
        let src_p_delta = self.align_delta_rot(q_mul(world_rot(&src_worlds[sp]), q_inv(self.src_rest_rot[sp])));
        let cur_fwd = q_rot(tgt_p_delta, tgt_rest_fwd);
        let src_fwd = q_rot(src_p_delta, tgt_rest_fwd);
        let Some(fwd_h) = v_norm([cur_fwd[0], cur_fwd[1], 0.0]) else { return };
        let Some(tgt_left) = v_norm(v_cross([0.0, 0.0, 1.0], fwd_h)) else { return };
        let Some(src_left) = v_norm(v_cross([0.0, 0.0, 1.0], [src_fwd[0], src_fwd[1], 0.0])) else { return };

        let sv = self.align_vec(v_sub(pos_of(&src_worlds[sn]), pos_of(&src_worlds[sp])));
        if sv[2] <= 0.10 {
            return;
        }
        let src_roll = v_dot(sv, src_left).atan2(sv[2]);
        let upper_spine = &spine_chain.tgt_nodes[1..];
        if upper_spine.is_empty() {
            return;
        }
        // Two fast iterations converge `pelvis -> neck` lateral roll to < 0.05 deg.
        for _ in 0..2 {
            let tv = v_sub(pos_of(&worlds[tn]), pos_of(&worlds[tp]));
            if tv[2] <= 0.10 {
                break;
            }
            let tgt_roll = v_dot(tv, tgt_left).atan2(tv[2]);
            let err = src_roll - tgt_roll;
            if err.abs() < 0.5_f64.to_radians() {
                break;
            }
            let clamped = err.clamp(-18.0_f64.to_radians(), 18.0_f64.to_radians());
            // Positive roll around `fwd_h` tilts `+Z` toward `-tgt_left`, so rotate by `-clamped` around `fwd_h`.
            // Account for lever arm (`pelvis -> spine_lower` doesn't move when `spine_lower` rotates).
            let span_z = (pos_of(&worlds[tn])[2] - pos_of(&worlds[upper_spine[0]])[2]).max(0.10);
            let lever = (tv[2] / span_z).clamp(1.0, 1.5);
            let step = -(clamped * lever) / upper_spine.len() as f64;
            let q_step = axis_turn(fwd_h, step);
            let mut acc_q = Q_ID;
            for &ni in upper_spine {
                acc_q = q_mul(q_step, acc_q);
                let new_r = q_mul(acc_q, world_rot(&worlds[ni]));
                set_node_world_tr(&self.target, locals, worlds, ni, None, new_r);
            }
        }
    }

    fn hand_goal_for_arm(&self, arm: &CompiledArm, src_worlds: &[Mat4d]) -> V3 {
        match arm.mode {
            HandIkMode::None => pos_of(&self.tgt_rest_w[arm.tgt_hand]),
            HandIkMode::SourceScaled => {
                let p_src = pos_of(&src_worlds[arm.src_hand]);
                let rel = self.align_vec([p_src[0], p_src[1], p_src[2] - self.src_ground_z]);
                [
                    rel[0] * self.hip_ratio,
                    rel[1] * self.hip_ratio,
                    self.tgt_ground_z + rel[2] * self.hip_ratio,
                ]
            }
            HandIkMode::World(pt) => [f64::from(pt[0]), f64::from(pt[1]), f64::from(pt[2])],
        }
    }

    /// Evaluates skinning bone matrices for the target skeleton at `time_seconds`.
    pub fn bones_at(&self, time_seconds: f32, looping: bool) -> Vec<BoneMatrix> {
        self.bones_at_with_ik(time_seconds, looping, &[])
    }

    /// Evaluates skinning bone matrices with optional extra scene IK constraints.
    pub fn bones_at_with_ik(
        &self,
        time_seconds: f32,
        looping: bool,
        extra_ik: &[ResolvedIk],
    ) -> Vec<BoneMatrix> {
        let (_, worlds) = self.eval_locals_and_worlds(time_seconds, looping, extra_ik);
        self.bones_from_worlds(&worlds)
    }

    fn bones_from_worlds(&self, worlds: &[Mat4d]) -> Vec<BoneMatrix> {
        self.target
            .joints
            .iter()
            .map(|joint| {
                let inv = bone_to_mat4d(&joint.inverse_bind);
                mat4d_to_bone(&mul_d(&worlds[joint.node as usize], &inv))
            })
            .collect()
    }

    /// Evaluates per-node world transforms (`target.nodes` order) at `time_seconds`.
    pub fn node_worlds_at(&self, time_seconds: f32, looping: bool) -> Vec<BoneMatrix> {
        let (_, worlds) = self.eval_locals_and_worlds(time_seconds, looping, &[]);
        worlds.iter().map(mat4d_to_bone).collect()
    }

    /// Measures foot skate while planted (mm) and hand contact target error (mm) at `fps`.
    pub fn measure(&self, map: &RetargetMap, fps: f32) -> RetargetMetrics {
        let dur = self.duration().max(0.0);
        let times = sample_times(dur, fps);

        let mut prev_foot: Vec<Option<(f32, V3)>> = vec![None; self.legs.len()];
        let mut skate_l = Vec::new();
        let mut skate_r = Vec::new();
        let mut release_l = None::<f32>;
        let mut release_r = None::<f32>;
        let mut planted_l = 0usize;
        let mut planted_r = 0usize;

        let mut hand_err_l = Vec::new();
        let mut hand_err_r = Vec::new();
        let mut unreach_l = 0usize;
        let mut unreach_r = 0usize;

        let mut leg_metrics: Vec<_> = self
            .legs
            .iter()
            .map(|leg| RetargetLegMetrics {
                foot_pitch_degrees: leg.pitch_degrees,
                toe_neutral_degrees: leg.toe_hinge.as_ref().map(|toe| toe.neutral.to_degrees()),
                plants_seconds: leg.plants.iter().map(|p| [p.start, p.end]).collect(),
                ..RetargetLegMetrics::default()
            })
            .collect();
        let mut errors = vec![[Vec::new(), Vec::new()]; self.legs.len()];
        let mut prev_angles: Vec<Option<[f64; 2]>> = vec![None; self.legs.len()];
        let mut prev_offset = None;
        let mut prev_pelvis: Option<[V3; 2]> = None;
        let mut prev_velocity: Option<[V3; 2]> = None;
        let mut speed_changes = [Vec::new(), Vec::new()];
        let mut vertical_changes = [Vec::new(), Vec::new()];
        let mut z_offsets = Vec::new();
        let mut source_z = Vec::new();
        let mut target_z = Vec::new();
        let mut gaps = vec![Vec::new(); self.legs.len()];
        let mut prev_sole = vec![None; self.legs.len()];
        let mut prev_boots = vec![[None, None]; self.legs.len()];
        let mut pelvis_height_max_mm: f64 = 0.0;
        let mut pelvis_horizontal_max_mm: f64 = 0.0;
        let mut pelvis_horizontal_step_max_mm: f64 = 0.0;
        for (frame, &t) in times.iter().enumerate() {
            let (_, worlds) = self.eval_locals_and_worlds(t, false, &[]);
            let src_worlds = source_worlds(&self.source, self.clip_index, t, false, self.source_velocity);

            let (_, fk) = self.copy_pose(&src_worlds);
            if let Some(pelvis) = self.src_pelvis.or(self.src_root) {
                source_z.push((t, pos_of(&src_worlds[pelvis])[2] * self.stride_ratio));
            }
            if let Some(pelvis) = self.tgt_pelvis.or(self.tgt_root) {
                let positions = [pos_of(&fk[pelvis]), pos_of(&worlds[pelvis])];
                let offset = v_sub(positions[1], positions[0]);
                z_offsets.push(offset[2] * 1000.0);
                target_z.push((t, positions[1][2]));
                if let Some(prev) = prev_pelvis {
                    let dt = f64::from(t - times[frame - 1]);
                    if dt >= 0.999 * f64::from(fps.recip()) {
                        let steps = std::array::from_fn(|i| v_sub(positions[i], prev[i]));
                        if let Some(prior) = prev_velocity {
                            for (i, changes) in speed_changes.iter_mut().enumerate() {
                                changes.push(ground_mm(steps[i], prior[i]));
                                vertical_changes[i]
                                    .push((steps[i][2] - prior[i][2]).abs() * 1000.0);
                            }
                        }
                        prev_velocity = Some(steps);
                    }
                }
                prev_pelvis = Some(positions);
                pelvis_height_max_mm = pelvis_height_max_mm.max(offset[2].abs() * 1000.0);
                pelvis_horizontal_max_mm =
                    pelvis_horizontal_max_mm.max(ground_mm(offset, [0.0; 3]));
                if let Some(prev) = prev_offset {
                    pelvis_horizontal_step_max_mm =
                        pelvis_horizontal_step_max_mm.max(ground_mm(offset, prev));
                }
                prev_offset = Some(offset);
            }

            let skinned = self
                .legs
                .iter()
                .any(|leg| !leg.sole.is_empty())
                .then(|| self.target.skin(&self.bones_from_worlds(&worlds)));
            for (li, leg) in self.legs.iter().enumerate() {
                let chain = [leg.tgt_thigh, leg.tgt_shin, leg.tgt_foot];
                let (segments, l1, l2) = limb_vectors(&worlds, chain);
                let (source_segments, _, _) =
                    limb_vectors(&src_worlds, [leg.src_thigh, leg.src_shin, leg.src_foot]);
                let source_angle = bend_angle(source_segments).to_degrees();
                let target_angle = bend_angle(segments).to_degrees();
                let metric = &mut leg_metrics[li];
                if let Some((mesh, planes)) = skinned.as_ref().zip(leg.sole_planes) {
                    if let Some(axis) = sole_direction(&mesh.places, planes) {
                        let bend = step_angle([0.0, 0.0, 1.0], axis);
                        metric.sole_bend_max_degrees =
                            Some(metric.sole_bend_max_degrees.unwrap_or(0.0).max(bend));
                        if let Some(last) = prev_sole[li] {
                            metric.sole_bend_step_max_degrees = Some(
                                metric
                                    .sole_bend_step_max_degrees
                                    .unwrap_or(0.0)
                                    .max(step_angle(last, axis)),
                            );
                        }
                        prev_sole[li] = Some(axis);
                    }
                }
                let [prev_src_boot, prev_tgt_boot] = &mut prev_boots[li];
                for (toe, positions, foot, prev, turn, pitch) in [
                    (
                        leg.src_toe,
                        &src_worlds,
                        leg.src_foot,
                        prev_src_boot,
                        &mut metric.source_boot_turn_max_deg,
                        &mut metric.source_boot_pitch_step_max_deg,
                    ),
                    (
                        leg.tgt_toe,
                        &worlds,
                        leg.tgt_foot,
                        prev_tgt_boot,
                        &mut metric.target_boot_turn_max_deg,
                        &mut metric.target_boot_pitch_step_max_deg,
                    ),
                ] {
                    if let Some(toe) = toe {
                        let axis = v_sub(pos_of(&positions[toe]), pos_of(&positions[foot]));
                        if let Some(last) = *prev {
                            *turn = Some(turn.unwrap_or(0.0).max(step_angle(last, axis)));
                            *pitch = Some(
                                pitch
                                    .unwrap_or(0.0)
                                    .max((boot_pitch(axis) - boot_pitch(last)).abs()),
                            );
                        }
                        *prev = Some(axis);
                    }
                }
                if let Some([source_prev, target_prev]) = prev_angles[li] {
                    metric.source_knee_step_max_deg = metric
                        .source_knee_step_max_deg
                        .max(f64::abs(source_angle - source_prev));
                    metric.target_knee_step_max_deg = metric
                        .target_knee_step_max_deg
                        .max(f64::abs(target_angle - target_prev));
                }
                prev_angles[li] = Some([source_angle, target_angle]);
                let knee_error_deg = (target_angle - source_angle).abs();
                let plant = leg.plants.iter().find(|p| p.contains(t));
                errors[li][usize::from(plant.is_none())].push(knee_error_deg);
                let offset = self.pelvis_offset_at(t);
                let goal = self.foot_goal(leg, &fk, t, &self.contact_pose_at(t));
                let hip = v_add(pos_of(&fk[leg.tgt_thigh]), offset);
                let distance = v_len(v_sub(goal.position, hip));
                let min_reach = (l1 - l2).abs() + 1e-4 * (l1 + l2);
                let max_reach = (self.leg_reach * (l1 + l2)).max(min_reach);
                let unreachable = self.feet
                    && (goal.weight > 0.0 || goal.clearance > 1e-8)
                    && (distance > max_reach + 1e-6 || distance < min_reach - 1e-6);
                if unreachable {
                    metric.unreachable_frames += 1;
                    metric.unreachable_frame_indices.push(frame);
                }
                let cur_pos = pos_of(&worlds[leg.tgt_foot]);
                if let Some(plant) = plant {
                    let sole_gap_mm = skinned.as_ref().and_then(|mesh| {
                        leg.sole
                            .iter()
                            .map(|p| {
                                (f64::from(mesh.places[p.corner][2]) - self.tgt_floor_z) * 1000.0
                            })
                            .reduce(f64::min)
                    });
                    if let Some(gap) = sole_gap_mm {
                        gaps[li].push(gap);
                        if gap > 5.0 {
                            metric.sole_gap_above_5mm.push(RetargetGapFrame {
                                frame,
                                time_seconds: t,
                                gap_mm: gap,
                            });
                        }
                    }
                    let ankle_drift_mm = ground_mm(cur_pos, plant.ankle);
                    let toe_drift_mm = leg
                        .tgt_toe
                        .zip(plant.toe)
                        .map(|(toe, lock)| ground_mm(pos_of(&worlds[toe]), lock));
                    metric.ankle_drift_max_mm = metric.ankle_drift_max_mm.max(ankle_drift_mm);
                    if let Some(drift) = toe_drift_mm {
                        metric.toe_drift_max_mm =
                            Some(metric.toe_drift_max_mm.unwrap_or(0.0).max(drift));
                    }
                    if knee_error_deg >= 1.0
                        || sole_gap_mm.is_some_and(|gap| gap.abs() > 2.0)
                        || ankle_drift_mm > 5.0
                        || toe_drift_mm.is_some_and(|drift| drift > 5.0)
                    {
                        metric.stance_misses.push(RetargetStanceMiss {
                            frame,
                            time_seconds: t,
                            knee_error_deg,
                            ankle_drift_mm,
                            toe_drift_mm,
                            sole_gap_mm,
                            unreachable,
                            floor_lift_mm: if self.feet {
                                goal.clearance * 1000.0
                            } else {
                                0.0
                            },
                        });
                    }
                }
                let in_plant = plant.is_some();
                let (planted, skate, release) = if leg.is_left {
                    (&mut planted_l, &mut skate_l, &mut release_l)
                } else {
                    (&mut planted_r, &mut skate_r, &mut release_r)
                };
                if in_plant {
                    *planted += 1;
                }
                if let Some((prev_t, prev_pos)) = prev_foot[li] {
                    let travel_mm = (v_len(v_sub(cur_pos, prev_pos)) * 1000.0) as f32;
                    if leg.plants.iter().any(|p| prev_t >= p.start && t <= p.end) {
                        skate.push(travel_mm);
                    }
                    if leg.plants.iter().any(|p| t > p.end && prev_t < p.end + PLANT_BLEND_SECONDS) {
                        *release = Some(release.unwrap_or(0.0).max(travel_mm));
                    }
                }
                prev_foot[li] = Some((t, cur_pos));
            }

            for arm in &self.arms {
                let goal = self.hand_goal_for_arm(arm, &src_worlds);
                let actual = pos_of(&worlds[arm.tgt_hand]);
                let err_mm = (v_len(v_sub(actual, goal)) * 1000.0) as f32;
                let root_pos = pos_of(&worlds[arm.tgt_chain[0] as usize]);
                let unreachable = v_len(v_sub(goal, root_pos)) > arm.tgt_max_reach * 0.998;
                if arm.is_left {
                    hand_err_l.push(err_mm);
                    if unreachable {
                        unreach_l += 1;
                    }
                } else {
                    hand_err_r.push(err_mm);
                    if unreachable {
                        unreach_r += 1;
                    }
                }
            }
        }

        let stats = |v: &[f32]| -> (f32, f32) {
            if v.is_empty() {
                (0.0, 0.0)
            } else {
                let max = v.iter().copied().fold(0.0_f32, f32::max);
                let mean = v.iter().sum::<f32>() / v.len() as f32;
                (max, mean)
            }
        };
        let opt_stats = |v: &[f32]| -> (Option<f32>, Option<f32>) {
            if v.is_empty() {
                (None, None)
            } else {
                let (mx, mn) = stats(v);
                (Some(mx), Some(mn))
            }
        };

        let (foot_skate_l_max_mm, foot_skate_l_mean_mm) = stats(&skate_l);
        let (foot_skate_r_max_mm, foot_skate_r_mean_mm) = stats(&skate_r);
        let (hand_error_l_max_mm, hand_error_l_mean_mm) = opt_stats(&hand_err_l);
        let (hand_error_r_max_mm, hand_error_r_mean_mm) = opt_stats(&hand_err_r);

        let mut left_leg = None;
        let mut right_leg = None;
        for (((leg, mut metric), [stance, swing]), mut gap) in
            self.legs.iter().zip(leg_metrics).zip(errors).zip(gaps)
        {
            gap.sort_by(f64::total_cmp);
            if let (Some(&min), Some(&max)) = (gap.first(), gap.last()) {
                metric.planted_sole_gap = Some(RetargetSoleGap {
                    median_mm: percentile(&gap, 0.5),
                    p90_mm: percentile(&gap, 0.9),
                    min_mm: min,
                    max_mm: max,
                });
            }
            metric.stance_knee_error_deg = error_stats(&stance);
            metric.swing_knee_error_deg = error_stats(&swing);
            if leg.is_left {
                left_leg = Some(metric);
            } else {
                right_leg = Some(metric);
            }
        }

        let [copy_vertical, target_vertical] = vertical_changes;
        let pelvis_height_fit =
            (!z_offsets.is_empty() && !source_z.is_empty()).then(|| RetargetHeightFit {
                constant_mm: self.pelvis_height_constant * 1000.0,
                min_offset_mm: z_offsets.iter().copied().fold(f64::INFINITY, f64::min),
                max_offset_mm: z_offsets.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                max_offset_step_mm: z_offsets
                    .windows(2)
                    .map(|x| (x[1] - x[0]).abs())
                    .fold(0.0, f64::max),
                scaled_source_bob_mm: height_bob(&source_z),
                target_bob_mm: height_bob(&target_z),
            });
        let [copy_changes, target_changes] = speed_changes;
        RetargetMetrics {
            frames: times.len(),
            planted_frames_l: planted_l,
            planted_frames_r: planted_r,
            foot_skate_l_max_mm,
            foot_skate_l_mean_mm,
            foot_skate_r_max_mm,
            foot_skate_r_mean_mm,
            foot_release_l_max_mm: release_l,
            foot_release_r_max_mm: release_r,
            hand_error_l_max_mm,
            hand_error_l_mean_mm,
            hand_l_unreachable_frames: unreach_l,
            hand_error_r_max_mm,
            hand_error_r_mean_mm,
            hand_r_unreachable_frames: unreach_r,
            left_leg,
            right_leg,
            pelvis_height_max_mm,
            pelvis_height_fit,
            pelvis_vertical_speed_change_copy: speed_change_stats(copy_vertical),
            pelvis_vertical_speed_change_target: speed_change_stats(target_vertical),
            pelvis_horizontal_max_mm,
            pelvis_horizontal_step_max_mm,
            pelvis_speed_change_copy: speed_change_stats(copy_changes),
            pelvis_speed_change_target: speed_change_stats(target_changes),
            unmapped_source_count: map.unmapped_source.len(),
            unmapped_target_count: map.unmapped_target.len(),
        }
    }

    /// Self-judges a retargeted clip for floating, ground penetration, foot slide, permanent
    /// crouching knees, and out-of-range joints, naming exact places and cures when refused.
    pub fn judge(&self, metrics: &RetargetMetrics, fps: f32) -> RetargetVerdict {
        const MAX_FLOAT_MM: f64 = 12.0;
        const MAX_PEN_MM: f64 = 12.0;
        const MAX_SLIDE_MM: f64 = 15.0;
        const MAX_MIN_KNEE_DEG: f64 = 28.0;
        const MAX_KNEE_FLEX_DEG: f64 = 155.0;
        const MAX_KNEE_HYPER_DEG: f64 = 12.0;
        const MAX_ELBOW_FLEX_DEG: f64 = 160.0;
        const MAX_SPINE_BEND_DEG: f64 = 75.0;

        let dur = self.duration().max(0.0);
        let times = sample_times(dur, fps);
        let mut issues = Vec::new();
        let mut max_sole_gap_mm = 0.0_f64;
        let mut max_sole_pen_mm = 0.0_f64;
        let mut max_foot_slide_mm = f64::from(metrics.foot_skate_l_max_mm).max(f64::from(metrics.foot_skate_r_max_mm));

        for (label, leg_m) in [("leg_L", &metrics.left_leg), ("leg_R", &metrics.right_leg)] {
            if let Some(lm) = leg_m {
                max_foot_slide_mm = max_foot_slide_mm.max(lm.ankle_drift_max_mm);
                if let Some(gap) = &lm.planted_sole_gap {
                    max_sole_gap_mm = max_sole_gap_mm.max(gap.max_mm.max(0.0));
                    max_sole_pen_mm = max_sole_pen_mm.max((-gap.min_mm).max(0.0));
                    if gap.max_mm > MAX_FLOAT_MM {
                        let worst = lm
                            .sole_gap_above_5mm
                            .iter()
                            .max_by(|a, b| a.gap_mm.total_cmp(&b.gap_mm));
                        let place = worst.map_or_else(
                            || label.to_owned(),
                            |w| format!("{label} frame {} ({:.2}s)", w.frame, w.time_seconds),
                        );
                        issues.push(RetargetIssue {
                            kind: "floating".into(),
                            place,
                            measured: round2(gap.max_mm),
                            limit: MAX_FLOAT_MM,
                            unit: "mm".into(),
                            detail: format!("planted sole floats {:.1} mm above floor (median {:.1} mm)", gap.max_mm, gap.median_mm),
                            cure: "check target rest hip height, sole weights, and foot plant_lock in the retarget map".into(),
                        });
                    }
                    if -gap.min_mm > MAX_PEN_MM {
                        issues.push(RetargetIssue {
                            kind: "penetration".into(),
                            place: label.to_owned(),
                            measured: round2(-gap.min_mm),
                            limit: MAX_PEN_MM,
                            unit: "mm".into(),
                            detail: format!("planted sole penetrates {:.1} mm below floor", -gap.min_mm),
                            cure: "verify target sole rest Z and foot_pitch_degrees in the retarget map".into(),
                        });
                    }
                }
                if lm.ankle_drift_max_mm > MAX_SLIDE_MM {
                    let worst = lm
                        .stance_misses
                        .iter()
                        .max_by(|a, b| a.ankle_drift_mm.total_cmp(&b.ankle_drift_mm));
                    let place = worst.map_or_else(
                        || label.to_owned(),
                        |w| format!("{label} frame {} ({:.2}s)", w.frame, w.time_seconds),
                    );
                    issues.push(RetargetIssue {
                        kind: "sliding".into(),
                        place,
                        measured: round2(lm.ankle_drift_max_mm),
                        limit: MAX_SLIDE_MM,
                        unit: "mm".into(),
                        detail: format!("planted ankle drifts {:.1} mm horizontally during stance", lm.ankle_drift_max_mm),
                        cure: "enable ik.plant_lock=true and tune ik.plant_speed/plant_height to match stride".into(),
                    });
                }
            }
        }

        // Measure actual target knee straightness, knee hyperextension, elbow range, spine range,
        // and overall floor contact across all frames directly from evaluated world poses.
        let mut pelvis_travel_m = 0.0_f64;
        let mut pelvis_start: Option<V3> = None;
        let mut min_knee_l: Option<f64> = None;
        let mut min_knee_r: Option<f64> = None;
        let mut min_any_sole_gap_mm = f64::INFINITY;
        let mut worst_knee_flex: Option<(String, usize, f32, f64)> = None;
        let mut worst_knee_hyper: Option<(String, usize, f32, f64)> = None;
        let mut worst_elbow_flex: Option<(String, usize, f32, f64)> = None;
        let mut worst_spine_bend: Option<(String, usize, f32, f64)> = None;

        // Detect forward direction of target and source in rest pose for knee hyperextension and
        // trunk lateral roll comparison (`pelvis -> neck` line against recording, limit 2.0 deg).
        const MAX_TRUNK_ROLL_DIFF_DEG: f64 = 2.0;
        let (_, tgt_chains_map) = detect_chains(&self.target);
        let tgt_rest_fwd = detect_facing_xy(&self.target, &self.tgt_rest_w, &tgt_chains_map)
            .map_or([0.0, -1.0, 0.0], |[fx, fy]| [fx, fy, 0.0]);
        let pelvis_rest_rot_inv = self
            .tgt_pelvis
            .map(|p| q_inv(self.tgt_rest_rot[p]))
            .unwrap_or(Q_ID);
        let src_pelvis_rest_rot_inv = self
            .src_pelvis
            .map(|p| q_inv(self.src_rest_rot[p]))
            .unwrap_or(Q_ID);
        let tgt_neck_node = find_node(&self.target, "neck")
            .or_else(|| {
                self.chains
                    .iter()
                    .find(|c| c.name == "neck_head")
                    .and_then(|c| c.tgt_nodes.first().copied())
            });
        let src_neck_node = find_node(&self.source, "neck")
            .or_else(|| {
                self.chains
                    .iter()
                    .find(|c| c.name == "neck_head")
                    .and_then(|c| c.src_nodes.first().copied())
            });
        let mut worst_trunk_roll: Option<(usize, f32, f64, f64, f64)> = None;
        let mut max_trunk_roll_error_deg: Option<f64> = None;

        let arm_triples: Vec<(&str, usize, usize, usize)> = ["arm_L", "arm_R"]
            .into_iter()
            .filter_map(|aname| {
                let ch = self.chains.iter().find(|c| c.name == aname)?;
                let n = ch.tgt_nodes.len();
                (n >= 3).then_some((aname, ch.tgt_nodes[n - 3], ch.tgt_nodes[n - 2], ch.tgt_nodes[n - 1]))
            })
            .collect();
        let spine_nodes: Vec<(String, usize)> = self
            .chains
            .iter()
            .filter(|c| c.name == "spine" || c.name == "neck_head")
            .flat_map(|c| {
                c.tgt_nodes.iter().skip(usize::from(c.pin_first_bone)).map(|&ni| {
                    (self.target.nodes[ni].name.clone(), ni)
                })
            })
            .collect();

        for (frame, &t) in times.iter().enumerate() {
            let (_, worlds) = self.eval_locals_and_worlds(t, false, &[]);
            if let Some(pelvis) = self.tgt_pelvis.or(self.tgt_root) {
                let p = pos_of(&worlds[pelvis]);
                if let Some(start) = pelvis_start {
                    pelvis_travel_m = pelvis_travel_m.max((p[0] - start[0]).hypot(p[1] - start[1]));
                } else {
                    pelvis_start = Some(p);
                }
            }
            let pelvis_delta = self
                .tgt_pelvis
                .map(|p| q_mul(world_rot(&worlds[p]), pelvis_rest_rot_inv))
                .unwrap_or(Q_ID);
            let cur_fwd = q_rot(pelvis_delta, tgt_rest_fwd);
            // Measure trunk lateral roll (`pelvis -> neck`) against source recording on every frame.
            if let (Some(tp), Some(tn), Some(sp), Some(sn)) =
                (self.tgt_pelvis, tgt_neck_node, self.src_pelvis, src_neck_node)
            {
                let src_w = source_worlds(&self.source, self.clip_index, t, false, self.source_velocity);
                let src_p_delta = self.align_delta_rot(q_mul(world_rot(&src_w[sp]), src_pelvis_rest_rot_inv));
                let src_fwd = q_rot(src_p_delta, tgt_rest_fwd);
                let tgt_left = v_norm(v_cross([0.0, 0.0, 1.0], [cur_fwd[0], cur_fwd[1], 0.0]));
                let src_left = v_norm(v_cross([0.0, 0.0, 1.0], [src_fwd[0], src_fwd[1], 0.0]));
                let tv = v_sub(pos_of(&worlds[tn]), pos_of(&worlds[tp]));
                let sv = self.align_vec(v_sub(pos_of(&src_w[sn]), pos_of(&src_w[sp])));
                if let (Some(tl), Some(sl)) = (tgt_left, src_left)
                    && tv[2] > 0.10
                    && sv[2] > 0.10
                {
                    let tgt_roll = v_dot(tv, tl).atan2(tv[2]).to_degrees();
                    let src_roll = v_dot(sv, sl).atan2(sv[2]).to_degrees();
                    let diff = (tgt_roll - src_roll).abs();
                    max_trunk_roll_error_deg = Some(max_trunk_roll_error_deg.map_or(diff, |m| m.max(diff)));
                    if diff > MAX_TRUNK_ROLL_DIFF_DEG
                        && worst_trunk_roll.as_ref().is_none_or(|w| diff > w.2)
                    {
                        worst_trunk_roll = Some((frame, t, diff, tgt_roll, src_roll));
                    }
                }
            }
            let skinned = self
                .legs
                .iter()
                .any(|leg| !leg.sole.is_empty())
                .then(|| self.target.skin(&self.bones_from_worlds(&worlds)));

            for leg in &self.legs {
                let label = if leg.is_left { "leg_L" } else { "leg_R" };
                let (segs, _, _) = limb_vectors(&worlds, [leg.tgt_thigh, leg.tgt_shin, leg.tgt_foot]);
                let bend_deg = bend_angle(segs).to_degrees();
                if let Some(mesh) = &skinned {
                    if let Some(g) = leg
                        .sole
                        .iter()
                        .map(|p| (f64::from(mesh.places[p.corner][2]) - self.tgt_floor_z) * 1000.0)
                        .reduce(f64::min)
                    {
                        min_any_sole_gap_mm = min_any_sole_gap_mm.min(g);
                    }
                }
                let in_plant = leg.plants.iter().any(|p| p.contains(t));
                if in_plant || leg.plants.is_empty() {
                    let slot = if leg.is_left { &mut min_knee_l } else { &mut min_knee_r };
                    *slot = Some(slot.map_or(bend_deg, |cur| cur.min(bend_deg)));
                }
                if bend_deg > MAX_KNEE_FLEX_DEG
                    && worst_knee_flex.as_ref().is_none_or(|w| bend_deg > w.3)
                {
                    worst_knee_flex = Some((label.into(), frame, t, bend_deg));
                }
                // Check knee hyperextension: knee offset relative to hip-ankle chord should project forward (along cur_fwd), never backward!
                let hip = pos_of(&worlds[leg.tgt_thigh]);
                let knee = pos_of(&worlds[leg.tgt_shin]);
                let ankle = pos_of(&worlds[leg.tgt_foot]);
                if let Some(chord) = v_norm(v_sub(ankle, hip)) {
                    let rel = v_sub(knee, hip);
                    let perp = v_sub(rel, v_scale(chord, v_dot(rel, chord)));
                    if v_dot(perp, cur_fwd) < -0.015 && bend_deg > MAX_KNEE_HYPER_DEG {
                        if worst_knee_hyper.as_ref().is_none_or(|w| bend_deg > w.3) {
                            worst_knee_hyper = Some((label.into(), frame, t, bend_deg));
                        }
                    }
                }
            }

            for &(aname, u, f, h) in &arm_triples {
                let (segs, _, _) = limb_vectors(&worlds, [u, f, h]);
                let bend_deg = bend_angle(segs).to_degrees();
                if bend_deg > MAX_ELBOW_FLEX_DEG
                    && worst_elbow_flex.as_ref().is_none_or(|w| bend_deg > w.3)
                {
                    worst_elbow_flex = Some((aname.into(), frame, t, bend_deg));
                }
            }

            for (sname, ni) in &spine_nodes {
                if let Some(parent) = self.target.nodes[*ni].parent {
                    let cur_local = q_mul(q_inv(world_rot(&worlds[parent as usize])), world_rot(&worlds[*ni]));
                    let rest_local = q_mul(q_inv(self.tgt_rest_rot[parent as usize]), self.tgt_rest_rot[*ni]);
                    let delta_deg = f64::from(q_angle_deg(q_mul(cur_local, q_inv(rest_local))));
                    if delta_deg > MAX_SPINE_BEND_DEG
                        && worst_spine_bend.as_ref().is_none_or(|w| delta_deg > w.3)
                    {
                        worst_spine_bend = Some((sname.clone(), frame, t, delta_deg));
                    }
                }
            }
        }

        if !self.legs.is_empty() && min_any_sole_gap_mm.is_finite() && min_any_sole_gap_mm > MAX_FLOAT_MM {
            max_sole_gap_mm = max_sole_gap_mm.max(min_any_sole_gap_mm);
            if !issues.iter().any(|i| i.kind == "floating") {
                issues.push(RetargetIssue {
                    kind: "floating".into(),
                    place: "all frames".into(),
                    measured: round2(min_any_sole_gap_mm),
                    limit: MAX_FLOAT_MM,
                    unit: "mm".into(),
                    detail: format!("lowest sole never comes closer than {:.1} mm to floor", min_any_sole_gap_mm),
                    cure: "check target rest floor Z, hip height ratio, and foot plant_lock".into(),
                });
            }
        }

        // Permanent crouch check during a walking clip (> 0.30 m travel).
        if pelvis_travel_m > 0.30 {
            for (label, min_k) in [("leg_L", min_knee_l), ("leg_R", min_knee_r)] {
                if let Some(k) = min_k
                    && k > MAX_MIN_KNEE_DEG
                {
                    issues.push(RetargetIssue {
                        kind: "crouching_knees".into(),
                        place: label.into(),
                        measured: round2(k),
                        limit: MAX_MIN_KNEE_DEG,
                        unit: "deg".into(),
                        detail: format!("supporting knee never straightens below {:.1} deg during walk", k),
                        cure: "align source/target rest leg pose, verify facing yaw and hip height ratio, and keep ik.leg_reach=1.0".into(),
                    });
                }
            }
        }

        if let Some((label, frame, t, deg)) = worst_knee_hyper {
            issues.push(RetargetIssue {
                kind: "joint_range".into(),
                place: format!("{label} frame {frame} ({t:.2}s)"),
                measured: round2(deg),
                limit: MAX_KNEE_HYPER_DEG,
                unit: "deg".into(),
                detail: format!("knee bends backward (hyperextended) by {:.1} deg", deg),
                cure: "check facing yaw alignment between source and target rigs and knee pole direction".into(),
            });
        }
        if let Some((label, frame, t, deg)) = worst_knee_flex {
            issues.push(RetargetIssue {
                kind: "joint_range".into(),
                place: format!("{label} frame {frame} ({t:.2}s)"),
                measured: round2(deg),
                limit: MAX_KNEE_FLEX_DEG,
                unit: "deg".into(),
                detail: format!("knee bends {:.1} deg beyond anatomical flexion limit", deg),
                cure: "check source clip knee angles and hip height scaling".into(),
            });
        }
        if let Some((label, frame, t, deg)) = worst_elbow_flex {
            issues.push(RetargetIssue {
                kind: "joint_range".into(),
                place: format!("{label} frame {frame} ({t:.2}s)"),
                measured: round2(deg),
                limit: MAX_ELBOW_FLEX_DEG,
                unit: "deg".into(),
                detail: format!("elbow bends {:.1} deg beyond anatomical flexion limit", deg),
                cure: "check arm rest alignment in the retarget map".into(),
            });
        }
        if let Some((label, frame, t, deg)) = worst_spine_bend {
            issues.push(RetargetIssue {
                kind: "joint_range".into(),
                place: format!("{label} frame {frame} ({t:.2}s)"),
                measured: round2(deg),
                limit: MAX_SPINE_BEND_DEG,
                unit: "deg".into(),
                detail: format!("spine/neck joint rotates {:.1} deg from rest (limit {:.0} deg)", deg, MAX_SPINE_BEND_DEG),
                cure: "check facing yaw and spine chain bone order in the retarget map".into(),
            });
        }

        if let Some((frame, t, diff, tgt_r, src_r)) = worst_trunk_roll {
            issues.push(RetargetIssue {
                kind: "trunk_lean".into(),
                place: format!("pelvis->neck frame {frame} ({t:.2}s)"),
                measured: round2(diff),
                limit: MAX_TRUNK_ROLL_DIFF_DEG,
                unit: "deg".into(),
                detail: format!(
                    "trunk sideways roll is {tgt_r:+.1} deg vs recording {src_r:+.1} deg (error {diff:.1} deg > {MAX_TRUNK_ROLL_DIFF_DEG:.1} deg)"
                ),
                cure: "counter-rotate upper spine against pelvis_roll and align rest spine lateral roll".into(),
            });
        }

        let accepted = issues.is_empty();
        let summary = if accepted {
            format!(
                "accepted: sole gap <= {:.1} mm, penetration <= {:.1} mm, slide <= {:.1} mm, knees straighten cleanly",
                max_sole_gap_mm, max_sole_pen_mm, max_foot_slide_mm
            )
        } else {
            format!(
                "refused ({} issue(s)): {}",
                issues.len(),
                issues
                    .iter()
                    .map(|i| format!("{} at {} ({:.1} {} > {:.1} {})", i.kind, i.place, i.measured, i.unit, i.limit, i.unit))
                    .collect::<Vec<_>>()
                    .join("; ")
            )
        };

        RetargetVerdict {
            accepted,
            summary,
            max_sole_gap_mm: round2(max_sole_gap_mm),
            max_sole_penetration_mm: round2(max_sole_pen_mm),
            max_foot_slide_mm: round2(max_foot_slide_mm),
            min_knee_bend_l_deg: min_knee_l.map(round2),
            min_knee_bend_r_deg: min_knee_r.map(round2),
            max_trunk_roll_error_deg: max_trunk_roll_error_deg.map(round2),
            issues,
        }
    }
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

/// Self-judges any baked animation clip on a target skeleton (humanoid or quadruped) directly on
/// its skinned mesh and joint positions: floor contact (mm), foot/paw slide (mm), stance knee
/// straightness, and joint anatomical range.
pub fn audit_clip_motion(
    skel: &Skeleton,
    clip_index: usize,
    fps: f32,
    joint_metrics: Option<&joints::JointMetrics>,
) -> RetargetVerdict {
    const MAX_FLOAT_MM: f64 = 12.0;
    const MAX_PEN_MM: f64 = 12.0;
    const MAX_SLIDE_MM: f64 = 15.0;
    const MAX_MIN_KNEE_DEG: f64 = 28.0;
    const MAX_KNEE_FLEX_DEG: f64 = 155.0;

    let mut issues = Vec::new();
    let Some(clip) = skel.clips.get(clip_index) else {
        return RetargetVerdict {
            accepted: false,
            summary: "refused: clip index out of range".into(),
            max_sole_gap_mm: 0.0,
            max_sole_penetration_mm: 0.0,
            max_foot_slide_mm: 0.0,
            min_knee_bend_l_deg: None,
            min_knee_bend_r_deg: None,
            max_trunk_roll_error_deg: None,
            issues: vec![RetargetIssue {
                kind: "missing_clip".into(),
                place: format!("clip {clip_index}"),
                measured: 0.0,
                limit: 0.0,
                unit: "".into(),
                detail: "clip does not exist on skeleton".into(),
                cure: "choose a valid clip name".into(),
            }],
        };
    };

    let times = sample_times(clip.duration.max(0.0), fps);
    let rest_l = skel.eval_locals(None, 0.0, true);
    let rest_w = eval_worlds_from_locals(skel, &rest_l);
    let floor_z = skel
        .rest_places
        .iter()
        .map(|p| f64::from(p[2]))
        .reduce(f64::min)
        .unwrap_or(0.0);

    let (_, chains) = detect_chains(skel);
    let mut human_legs: Vec<(bool, [usize; 3], Vec<SolePoint>)> = Vec::new();
    for (name, is_l) in [("leg_L", true), ("leg_R", false)] {
        if let Some(bones) = chains.get(name)
            && bones.len() >= 3
            && let (Some(t), Some(s), Some(f)) = (
                find_node(skel, &bones[0]),
                find_node(skel, &bones[1]),
                find_node(skel, &bones[2]),
            )
        {
            let toe = bones.get(3).and_then(|b| find_node(skel, b));
            let sole = compile_sole(skel, f, toe, &rest_w);
            human_legs.push((is_l, [t, s, f], sole));
        }
    }

    let mut max_sole_gap_mm = 0.0_f64;
    let mut max_sole_pen_mm = 0.0_f64;
    let mut max_foot_slide_mm = 0.0_f64;
    let mut min_knee_l: Option<f64> = None;
    let mut min_knee_r: Option<f64> = None;

    if let Some(jm) = joint_metrics {
        max_sole_gap_mm = max_sole_gap_mm.max(jm.max_ground_error_mm);
        max_sole_pen_mm = max_sole_pen_mm.max(jm.max_ground_penetration_mm);
        max_foot_slide_mm = max_foot_slide_mm.max(jm.max_foot_slide_mm);
        if jm.max_ground_error_mm > MAX_FLOAT_MM {
            issues.push(RetargetIssue {
                kind: "floating".into(),
                place: "planted foot".into(),
                measured: round2(jm.max_ground_error_mm),
                limit: MAX_FLOAT_MM,
                unit: "mm".into(),
                detail: format!("planted foot deviates {:.1} mm from ground", jm.max_ground_error_mm),
                cure: "pass --lock-feet and verify ground Z matches target mesh rest sole Z".into(),
            });
        }
        if jm.max_ground_penetration_mm > MAX_PEN_MM {
            issues.push(RetargetIssue {
                kind: "penetration".into(),
                place: "planted foot".into(),
                measured: round2(jm.max_ground_penetration_mm),
                limit: MAX_PEN_MM,
                unit: "mm".into(),
                detail: format!("sole penetrates {:.1} mm below ground", jm.max_ground_penetration_mm),
                cure: "pass --lock-feet and --ground SCENE.json to enforce sole clearance".into(),
            });
        }
        if jm.max_foot_slide_mm > MAX_SLIDE_MM {
            issues.push(RetargetIssue {
                kind: "sliding".into(),
                place: "planted foot".into(),
                measured: round2(jm.max_foot_slide_mm),
                limit: MAX_SLIDE_MM,
                unit: "mm".into(),
                detail: format!("planted foot slides {:.1} mm on ground", jm.max_foot_slide_mm),
                cure: "pass --lock-feet so weight-bearing support stays pinned".into(),
            });
        }
    }

    // Evaluate skinned mesh & leg knees across frames.
    let mut pelvis_start: Option<V3> = None;
    let mut pelvis_travel_m = 0.0_f64;
    let pelvis_node = chains
        .get("spine")
        .and_then(|v| v.first())
        .and_then(|n| find_node(skel, n))
        .or(Some(0));
    let neck_node = find_node(skel, "neck")
        .or_else(|| {
            chains
                .get("neck_head")
                .and_then(|v| v.first())
                .and_then(|n| find_node(skel, n))
        });
    let rest_fwd_check = detect_facing_xy(skel, &rest_w, &chains)
        .map_or([0.0, -1.0, 0.0], |[fx, fy]| [fx, fy, 0.0]);
    let pelvis_rest_inv_check = pelvis_node
        .map(|p| q_inv(world_rot(&rest_w[p])))
        .unwrap_or(Q_ID);
    let mut trunk_rolls: Vec<f64> = Vec::with_capacity(times.len());

    let mut min_frame_floor_gap = f64::INFINITY;
    let mut max_frame_floor_gap = f64::NEG_INFINITY;
    let mut max_frame_pen = 0.0_f64;

    // Also detect quadruped paws (paw_F_L, paw_F_R, paw_B_L, paw_B_R) if humanoid legs aren't present.
    let paw_nodes: Vec<(String, usize, Vec<SolePoint>)> = if human_legs.is_empty() {
        skel.nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| {
                let l = n.name.to_ascii_lowercase();
                l.contains("paw") || l.contains("hoof") || l.contains("claw")
            })
            .map(|(ni, n)| (n.name.clone(), ni, compile_sole(skel, ni, None, &rest_w)))
            .collect()
    } else {
        Vec::new()
    };
    let mut prev_paw_pos: Vec<Option<V3>> = vec![None; paw_nodes.len()];
    let mut paw_slide_mm = 0.0_f64;

    for (frame, &t) in times.iter().enumerate() {
        let locals = skel.eval_locals(Some(clip_index), t, false);
        let worlds = eval_worlds_from_locals(skel, &locals);
        if let Some(pn) = pelvis_node {
            let p = pos_of(&worlds[pn]);
            if let Some(s) = pelvis_start {
                pelvis_travel_m = pelvis_travel_m.max((p[0] - s[0]).hypot(p[1] - s[1]));
            } else {
                pelvis_start = Some(p);
            }
            if let Some(nn) = neck_node {
                let p_delta = q_mul(world_rot(&worlds[pn]), pelvis_rest_inv_check);
                let cf = q_rot(p_delta, rest_fwd_check);
                if let Some(cl) = v_norm(v_cross([0.0, 0.0, 1.0], [cf[0], cf[1], 0.0])) {
                    let tv = v_sub(pos_of(&worlds[nn]), p);
                    if tv[2] > 0.10 {
                        trunk_rolls.push(v_dot(tv, cl).atan2(tv[2]).to_degrees());
                    }
                }
            }
        }
        let bones: Vec<BoneMatrix> = skel
            .joints
            .iter()
            .map(|j| mat4d_to_bone(&mul_d(&worlds[j.node as usize], &bone_to_mat4d(&j.inverse_bind))))
            .collect();
        let skinned = (!skel.rest_places.is_empty()).then(|| skel.skin(&bones));
        if let Some(mesh) = &skinned {
            if let Some(lo_z) = mesh.places.iter().map(|p| f64::from(p[2])).reduce(f64::min) {
                let gap = (lo_z - floor_z) * 1000.0;
                min_frame_floor_gap = min_frame_floor_gap.min(gap);
                max_frame_floor_gap = max_frame_floor_gap.max(gap);
                max_frame_pen = max_frame_pen.max((-gap).max(0.0));
            }
        }
        for &(is_l, chain, _) in &human_legs {
            let (segs, _, _) = limb_vectors(&worlds, chain);
            let k = bend_angle(segs).to_degrees();
            let slot = if is_l { &mut min_knee_l } else { &mut min_knee_r };
            *slot = Some(slot.map_or(k, |cur| cur.min(k)));
            if k > MAX_KNEE_FLEX_DEG {
                let label = if is_l { "leg_L" } else { "leg_R" };
                if !issues.iter().any(|i| i.kind == "joint_range" && i.place.starts_with(label)) {
                    issues.push(RetargetIssue {
                        kind: "joint_range".into(),
                        place: format!("{label} frame {frame} ({t:.2}s)"),
                        measured: round2(k),
                        limit: MAX_KNEE_FLEX_DEG,
                        unit: "deg".into(),
                        detail: format!("knee flexes {:.1} deg beyond anatomical range", k),
                        cure: "verify rest pose alignment and target leg lengths".into(),
                    });
                }
            }
        }
        for (pi, (_pname, ni, sole)) in paw_nodes.iter().enumerate() {
            let p = pos_of(&worlds[*ni]);
            let sole_gap = skinned
                .as_ref()
                .and_then(|m| {
                    sole.iter()
                        .map(|sp| (f64::from(m.places[sp.corner][2]) - floor_z) * 1000.0)
                        .reduce(f64::min)
                })
                .unwrap_or((p[2] - pos_of(&rest_w[*ni])[2]) * 1000.0);
            if sole_gap <= 8.0 {
                if let Some(prev) = prev_paw_pos[pi] {
                    paw_slide_mm = paw_slide_mm.max(ground_mm(p, prev));
                }
                prev_paw_pos[pi] = Some(p);
            } else {
                prev_paw_pos[pi] = None;
            }
        }
    }

    if min_frame_floor_gap.is_finite() {
        // In a walk, at least one foot/paw should stay near the floor on every frame.
        if max_frame_floor_gap > MAX_FLOAT_MM && !issues.iter().any(|i| i.kind == "floating") {
            max_sole_gap_mm = max_sole_gap_mm.max(max_frame_floor_gap);
            issues.push(RetargetIssue {
                kind: "floating".into(),
                place: "lowest sole across clip".into(),
                measured: round2(max_frame_floor_gap),
                limit: MAX_FLOAT_MM,
                unit: "mm".into(),
                detail: format!("all feet lift {:.1} mm off the floor during walk", max_frame_floor_gap),
                cure: "keep stance sole grounded at target floor Z with --lock-feet or retarget clip plant_lock".into(),
            });
        }
        max_sole_pen_mm = max_sole_pen_mm.max(max_frame_pen);
        if max_frame_pen > MAX_PEN_MM && !issues.iter().any(|i| i.kind == "penetration") {
            issues.push(RetargetIssue {
                kind: "penetration".into(),
                place: "lowest sole across clip".into(),
                measured: round2(max_frame_pen),
                limit: MAX_PEN_MM,
                unit: "mm".into(),
                detail: format!("sole dips {:.1} mm below rest floor Z", max_frame_pen),
                cure: "align foot contact height to target rest sole Z".into(),
            });
        }
    }
    if !paw_nodes.is_empty() {
        max_foot_slide_mm = max_foot_slide_mm.max(paw_slide_mm);
        if paw_slide_mm > MAX_SLIDE_MM && !issues.iter().any(|i| i.kind == "sliding") {
            issues.push(RetargetIssue {
                kind: "sliding".into(),
                place: "planted paw".into(),
                measured: round2(paw_slide_mm),
                limit: MAX_SLIDE_MM,
                unit: "mm".into(),
                detail: format!("planted paw slides {:.1} mm per frame on ground", paw_slide_mm),
                cure: "pin stance paw world XY during support phase".into(),
            });
        }
    }
    if pelvis_travel_m > 0.30 {
        for (label, min_k) in [("leg_L", min_knee_l), ("leg_R", min_knee_r)] {
            if let Some(k) = min_k
                && k > MAX_MIN_KNEE_DEG
            {
                issues.push(RetargetIssue {
                    kind: "crouching_knees".into(),
                    place: label.into(),
                    measured: round2(k),
                    limit: MAX_MIN_KNEE_DEG,
                    unit: "deg".into(),
                    detail: format!("supporting knee never straightens below {:.1} deg during walk", k),
                    cure: "use a recorded walk with straight stance knees and check target hip height".into(),
                });
            }
        }
    }

    let max_trunk_roll_error_deg = if trunk_rolls.len() >= 4 && !human_legs.is_empty() {
        let q = (trunk_rolls.len() / 4).max(1);
        let first_mean = trunk_rolls[..q].iter().sum::<f64>() / q as f64;
        let last_mean = trunk_rolls[trunk_rolls.len() - q..].iter().sum::<f64>() / q as f64;
        let drift = (last_mean - first_mean).abs();
        let mean_abs = (trunk_rolls.iter().sum::<f64>() / trunk_rolls.len() as f64).abs();
        if drift > 2.0 {
            issues.push(RetargetIssue {
                kind: "trunk_lean".into(),
                place: "pelvis->neck across clip".into(),
                measured: round2(drift),
                limit: 2.0,
                unit: "deg".into(),
                detail: format!("trunk lateral roll drifts by {drift:.1} deg (start {first_mean:+.1} deg -> end {last_mean:+.1} deg)"),
                cure: "counter-rotate upper spine against pelvis_roll so the trunk stays upright".into(),
            });
        } else if mean_abs > 4.5 {
            issues.push(RetargetIssue {
                kind: "trunk_lean".into(),
                place: "pelvis->neck across clip".into(),
                measured: round2(mean_abs),
                limit: 4.5,
                unit: "deg".into(),
                detail: format!("trunk leans sideways by {mean_abs:.1} deg on average across clip"),
                cure: "align rest spine lateral roll and keep pelvis_roll from tilting the upper body".into(),
            });
        }
        Some(round2(drift.max(mean_abs)))
    } else {
        None
    };

    let accepted = issues.is_empty();
    let summary = if accepted {
        format!(
            "accepted: sole gap <= {:.1} mm, penetration <= {:.1} mm, slide <= {:.1} mm",
            max_sole_gap_mm, max_sole_pen_mm, max_foot_slide_mm
        )
    } else {
        format!(
            "refused ({} issue(s)): {}",
            issues.len(),
            issues
                .iter()
                .map(|i| format!("{} at {} ({:.1} {} > {:.1} {})", i.kind, i.place, i.measured, i.unit, i.limit, i.unit))
                .collect::<Vec<_>>()
                .join("; ")
        )
    };

    RetargetVerdict {
        accepted,
        summary,
        max_sole_gap_mm: round2(max_sole_gap_mm),
        max_sole_penetration_mm: round2(max_sole_pen_mm),
        max_foot_slide_mm: round2(max_foot_slide_mm),
        min_knee_bend_l_deg: min_knee_l.map(round2),
        min_knee_bend_r_deg: min_knee_r.map(round2),
        max_trunk_roll_error_deg,
        issues,
    }
}

/// Sets a target node's world rotation (and optional world translation), preserving its rest local scale.
fn set_node_world_tr(
    skel: &Skeleton,
    locals: &mut [Mat4d],
    worlds: &mut [Mat4d],
    idx: usize,
    world_pos: Option<V3>,
    world_r: Q4,
) {
    let (_, _, sc) = decompose_trs(&locals[idx]);
    let local_t = match world_pos {
        Some(wp) => match skel.nodes[idx].parent {
            Some(p) => {
                let lt = inv_rigid_pos(&worlds[p as usize], wp);
                [lt[0] as f32, lt[1] as f32, lt[2] as f32]
            }
            None => [wp[0] as f32, wp[1] as f32, wp[2] as f32],
        },
        None => [locals[idx][3][0] as f32, locals[idx][3][1] as f32, locals[idx][3][2] as f32],
    };
    let local_r = match skel.nodes[idx].parent {
        Some(p) => q_mul(q_inv(world_rot(&worlds[p as usize])), world_r),
        None => world_r,
    };
    locals[idx] = trs_to_mat4d(local_t, q_to_turn(local_r), sc);
    recompute_worlds_from(skel, locals, worlds, idx);
}

/// Keeps the yaw of `fk_rot` while aligning its up/vertical axis back toward `rest_rot` (prevents sole dipping).
fn level_foot_rotation(fk_rot: Q4, rest_rot: Q4) -> Q4 {
    let up = [0.0, 0.0, 1.0];
    let cur_up = q_rot(q_mul(fk_rot, q_inv(rest_rot)), up);
    let swing = q_from_two_vecs(cur_up, up);
    q_mul(swing, fk_rot)
}

const CONTACT_CHANNELS: usize = 14;
const CONTACT_BAND: usize = 3 * CONTACT_CHANNELS - 1;
const CONTACT_PITCH_SCALE: f64 = 0.12;
const CONTACT_ROLL_SCALE: f64 = 0.15;

#[derive(Clone, Copy)]
struct SoleContact {
    ankle: V3,
    rotation: Q4,
    flat: bool,
    orientation: Option<BootOrientation>,
}

#[derive(Clone, Copy)]
struct ContactPose {
    ankle: V3,
    hip: V3,
    radius: f64,
    max_reach: f64,
    lengths: [f64; 2],
    rotation: Q4,
    flat_rotation: Q4,
    toe: Option<(V3, Q4)>,
    source_sole: [f64; 2],
    source_toe: V3,
    source_rotation: Q4,
    contact: Option<SoleContact>,
    swing_clearance: f64,
    swing: Option<BootSwing>,
}

#[derive(Clone, Copy)]
struct KneeCurveSample {
    slope: [(usize, f64); 5],
    constant: f64,
}

#[derive(Clone, Copy)]
struct BootBasis {
    rest: Q4,
    forward: V3,
}

#[derive(Clone, Copy)]
struct BootAngles {
    yaw: f64,
    pitch: f64,
    roll: f64,
}

impl BootAngles {
    fn side(self) -> V3 {
        [self.yaw.sin(), -self.yaw.cos(), 0.0]
    }
}

impl BootBasis {
    fn local_forward(self) -> V3 {
        q_rot(q_inv(self.rest), self.forward)
    }

    fn angles(self, rotation: Q4) -> BootAngles {
        let up = [0.0, 0.0, 1.0];
        let forward = q_rot(rotation, self.local_forward());
        let across = q_rot(q_mul(rotation, q_inv(self.rest)), v_cross(self.forward, up));
        let level = v_norm(v_cross(forward, up)).unwrap_or(across);
        BootAngles {
            yaw: forward[1].atan2(forward[0]),
            pitch: forward[2].atan2(forward[0].hypot(forward[1])),
            roll: v_dot(v_cross(level, across), forward).atan2(v_dot(level, across)),
        }
    }

    fn rotation(self, angles: BootAngles) -> Q4 {
        let yaw = angles.yaw - self.forward[1].atan2(self.forward[0]);
        let flat = q_mul(axis_turn([0.0, 0.0, 1.0], yaw), self.rest);
        let pitched = q_mul(axis_turn(angles.side(), angles.pitch), flat);
        q_mul(axis_turn(q_rot(pitched, self.local_forward()), angles.roll), pitched)
    }
}

#[derive(Clone, Copy)]
struct BootSwing {
    release: usize,
    landing: usize,
    leading: bool,
    trailing: bool,
    deepest: f64,
}

impl BootSwing {
    fn orientation(self, basis: BootBasis, recorded: Q4, release: Q4, landing: Q4, u: f64) -> Q4 {
        let from = basis.angles(release);
        let recording = basis.angles(recorded);
        let to = basis.angles(landing);
        let mix_angle = |a: f64, b: f64, blend: f64| {
            let delta = b - a;
            a + blend * delta.sin().atan2(delta.cos())
        };
        let max_up = 28.0_f64.to_radians();
        if self.leading {
            let weight = smooth_unit(u);
            return basis.rotation(BootAngles {
                yaw: mix_angle(recording.yaw, to.yaw, weight),
                pitch: (recording.pitch + weight * (to.pitch - recording.pitch)).min(max_up),
                roll: mix_angle(recording.roll, to.roll, weight),
            });
        }
        let early = u <= 0.5;
        let weight = smooth_unit(if early { 2.0 * u } else { 2.0 - 2.0 * u });
        let boundary = if early { from } else { to };
        let deepest = self.deepest.min(from.pitch);
        basis.rotation(BootAngles {
            yaw: mix_angle(boundary.yaw, recording.yaw, weight),
            pitch: (boundary.pitch + weight * (deepest - boundary.pitch)).min(max_up),
            roll: mix_angle(boundary.roll, recording.roll, weight),
        })
    }
}

/// Project the orientation variables to the turning limits before the last
/// linearizations fit ankle and pelvis position. Each correction is shared
/// across the samples that make up the offending change in turning speed.
fn constrain_boot_turns(
    frames: &[Vec<ContactPose>],
    track: &mut [[f64; CONTACT_CHANNELS]],
    limits: &[[f64; 2]],
    leg: usize,
    channel: usize,
    basis: BootBasis,
) {
    if frames.len() < 3 {
        return;
    }
    let mut turns: Vec<_> = frames.iter().zip(track.iter()).map(|(frame, values)| {
        apply_rotation_vector(frame[leg].rotation, [
            values[channel + 3], values[channel + 4], values[channel + 5],
        ])
    }).collect();
    let mobility = |i: usize| {
        if frames[i][leg].contact.is_some_and(|contact| contact.flat) { 0.08 } else { 1.0 }
    };
    for pass in 0..48 {
        for j in 1..turns.len() - 1 {
            let i = if pass % 2 == 0 { j } else { turns.len() - 1 - j };
            let limit = limits[i][leg];
            let accel = turn_acceleration(turns[i - 1], turns[i], turns[i + 1]);
            let length = v_len(accel);
            if length > limit {
                let weights = [mobility(i - 1), mobility(i), mobility(i + 1)];
                let norm = weights[0] + 4.0 * weights[1] + weights[2];
                let axis = v_scale(accel, length.recip());
                let excess = (length - limit) / norm;
                for (offset, derivative) in [1.0, -2.0, 1.0].into_iter().enumerate() {
                    let k = i + offset - 1;
                    turns[k] = q_mul(axis_turn(axis, -excess * derivative * weights[offset]), turns[k]);
                }
            }
            if let Some(swing) = frames[i][leg].swing
                && !swing.leading
                && i <= swing.release.midpoint(swing.landing)
            {
                let from = basis.angles(turns[i - 1]);
                let to = basis.angles(turns[i]);
                let back = to.pitch - from.pitch;
                if back > 0.0 {
                    turns[i - 1] = q_mul(axis_turn(from.side(), 0.5 * back), turns[i - 1]);
                    turns[i] = q_mul(axis_turn(to.side(), -0.5 * back), turns[i]);
                }
            }
        }
    }
    for (i, turn) in turns.into_iter().enumerate() {
        let correction = v_scale(
            rotation_vector(q_mul(turn, q_inv(frames[i][leg].rotation))),
            CONTACT_PITCH_SCALE,
        );
        track[i][channel + 3..channel + 6].copy_from_slice(&correction);
    }
}

fn turn_acceleration(before: Q4, at: Q4, after: Q4) -> V3 {
    v_sub(
        rotation_vector(q_mul(after, q_inv(at))),
        rotation_vector(q_mul(at, q_inv(before))),
    )
}

#[derive(Clone, Copy)]
struct BootOrientation {
    rotation: Q4,
    axes: [V3; 3],
    pivot: V3,
    pitch_weight: f64,
}

enum BootPhase {
    Heel { load: f64 },
    Flat,
    Toe { rise: f64 },
}

impl ContactPose {
    fn boot_orientation(
        &self,
        sole: &[SolePoint],
        rest: Q4,
        flat: Q4,
        forward: V3,
        side_roll: f64,
        phase: BootPhase,
    ) -> BootOrientation {
        let up = [0.0, 0.0, 1.0];
        let rest_side = v_cross(forward, up);
        let local_forward = q_rot(q_inv(rest), forward);
        let recorded = q_rot(self.rotation, local_forward);
        let recorded_side = q_rot(q_mul(self.rotation, q_inv(rest)), rest_side);
        let level_side = v_norm(v_cross(recorded, up)).unwrap_or(recorded_side);
        let roll = v_dot(v_cross(level_side, recorded_side), recorded)
            .atan2(v_dot(level_side, recorded_side))
            * side_roll;
        let side = v_norm(v_cross(q_rot(flat, local_forward), up)).unwrap_or(level_side);
        let pitched = |pitch: f64| {
            let turn = q_mul(axis_turn(side, pitch), flat);
            q_mul(axis_turn(q_rot(turn, local_forward), roll), turn)
        };
        let recorded_pitch = boot_pitch(recorded).to_radians();
        let mut pitch_weight = 8_000.0;
        let wanted = match phase {
            BootPhase::Heel { load } => {
                // Keep the forefoot clear on a recorded heel strike, clamped to <= 30 deg
                // so the front toe never stands up like a hook at landing.
                pitch_weight += 32_000.0 * load;
                recorded_pitch.clamp(5.0_f64.to_radians() * load, 30.0_f64.to_radians())
            }
            BootPhase::Flat => 0.0,
            BootPhase::Toe { rise } => {
                // In the flat pose the sole sits at floor height. Find the
                // toe-down angle that keeps its lowest point there at this rise.
                // The solve can trade against this reference to preserve the knee.
                let (_, _, flat_sole) = self.lowest(sole, pitched(0.0));
                let (mut low, mut high) = (0.0, 50.0_f64.to_radians());
                for _ in 0..12 {
                    let angle = (low + high) * 0.5;
                    let (_, _, tilted_sole) = self.lowest(sole, pitched(-angle));
                    if flat_sole[2] - tilted_sole[2] < rise {
                        low = angle;
                    } else {
                        high = angle;
                    }
                }
                recorded_pitch.min(-low)
            }
        };
        let rotation = pitched(wanted);
        let forward = q_rot(rotation, local_forward);
        let pivot_rotation = match phase {
            BootPhase::Heel { load } if load > 0.0 => pitched(18.0_f64.to_radians()),
            _ => rotation,
        };
        let (_, _, lowest) = self.lowest(sole, pivot_rotation);
        let mut centre = [0.0; 3];
        let mut weight = 0.0;
        for vertex in sole {
            let point = self.sole_point(vertex);
            let height = q_rot(pivot_rotation, point)[2] - lowest[2];
            let share = smooth_unit(1.0 - height / 0.002);
            centre = v_add(centre, v_scale(point, share));
            weight += share;
        }
        BootOrientation {
            rotation,
            axes: [forward, side, v_cross(side, forward)],
            pivot: v_scale(centre, 1.0 / weight),
            pitch_weight,
        }
    }

    fn sole_point(&self, point: &SolePoint) -> V3 {
        self.toe.map_or(point.ankle, |(offset, local)| {
            let toe = v_add(offset, q_rot(local, point.toe));
            v_add(
                point.ankle,
                v_scale(v_sub(toe, point.ankle), point.toe_weight),
            )
        })
    }

    fn lowest<'a>(&self, sole: &'a [SolePoint], rotation: Q4) -> (&'a SolePoint, V3, V3) {
        sole.iter()
            .map(|p| {
                let point = self.sole_point(p);
                (p, point, q_rot(rotation, point))
            })
            .min_by(|a, b| a.2[2].total_cmp(&b.2[2]))
            .expect("contact poses have a sole")
    }
}

// Transposed SO(3) derivatives for rotation-vector corrections and world turns.
fn exp_gradient(omega: V3, gradient: V3) -> V3 {
    let angle = v_len(omega);
    if angle < 1e-5 {
        return gradient;
    }
    let cross = v_cross(omega, gradient);
    v_add(
        v_sub(gradient, v_scale(cross, (1.0 - angle.cos()) / angle.powi(2))),
        v_scale(v_cross(omega, cross), (angle - angle.sin()) / angle.powi(3)),
    )
}

fn log_gradient(omega: V3, gradient: V3, right: bool) -> V3 {
    let angle = v_len(omega);
    let cross = v_cross(omega, gradient);
    let linear = v_add(gradient, v_scale(cross, if right { -0.5 } else { 0.5 }));
    if angle < 1e-5 {
        return linear;
    }
    let half = 0.5 * angle;
    let quadratic = (1.0 - half / half.tan()) / (angle * angle);
    v_add(linear, v_scale(v_cross(omega, cross), quadratic))
}

fn contact_jacobian(base: usize, axis: usize, point: V3, turn: V3) -> [(usize, f64); 4] {
    let mut direction = [0.0; 3];
    direction[axis] = 1.0;
    let derivative = exp_gradient(
        v_scale(turn, CONTACT_PITCH_SCALE.recip()),
        v_scale(v_cross(point, direction), CONTACT_PITCH_SCALE.recip()),
    );
    [
        (base + axis, 1.0),
        (base + 3, derivative[0]),
        (base + 4, derivative[1]),
        (base + 5, derivative[2]),
    ]
}

fn rotation_vector(mut turn: Q4) -> V3 {
    if turn[3] < 0.0 {
        turn = turn.map(|part| -part);
    }
    let axis = [turn[0], turn[1], turn[2]];
    let sin = v_len(axis);
    if sin < 1e-8 {
        return v_scale(axis, 2.0);
    }
    v_scale(axis, 2.0 * sin.atan2(turn[3]) / sin)
}

fn apply_rotation_vector(base: Q4, correction: V3) -> Q4 {
    let magnitude = v_len(correction);
    v_norm(correction).map_or(base, |axis| {
        q_mul(axis_turn(axis, magnitude / CONTACT_PITCH_SCALE), base)
    })
}

/// Normal equations with two adjacent sample blocks on either side of the diagonal.
/// Each row stores the diagonal followed by its lower band.
struct ContactSystem {
    band: Vec<[f64; CONTACT_BAND + 1]>,
    rhs: Vec<f64>,
}

impl ContactSystem {
    fn new(size: usize) -> Self {
        Self {
            band: vec![[0.0; CONTACT_BAND + 1]; size],
            rhs: vec![0.0; size],
        }
    }

    fn term(&mut self, coefficients: &[(usize, f64)], target: f64, weight: f64) {
        for &(i, a) in coefficients {
            self.rhs[i] += weight * a * target;
            for &(j, b) in coefficients {
                if j <= i {
                    self.band[i][i - j] += weight * a * b;
                }
            }
        }
    }

    fn finish(mut self) -> Vec<f64> {
        // Banded Cholesky followed by forward and back substitution.
        // The size penalty makes the system positive definite.
        let n = self.rhs.len();
        for i in 0..n {
            let first = i.saturating_sub(CONTACT_BAND);
            for j in first..=i {
                let mut value = self.band[i][i - j];
                for k in first..j {
                    value -= self.band[i][i - k] * self.band[j][j - k];
                }
                self.band[i][i - j] = if i == j {
                    value.sqrt()
                } else {
                    value / self.band[j][0]
                };
            }
            for j in first..i {
                self.rhs[i] -= self.band[i][i - j] * self.rhs[j];
            }
            self.rhs[i] /= self.band[i][0];
        }
        for i in (0..n).rev() {
            for j in i + 1..n.min(i + CONTACT_BAND + 1) {
                self.rhs[i] -= self.band[j][j - i] * self.rhs[j];
            }
            self.rhs[i] /= self.band[i][0];
        }
        self.rhs
    }
}

fn pelvis_roll(left: V3, right: V3, angle: f64) -> (Q4, V3) {
    let span = v_sub(right, left);
    let axis = v_norm([span[1], -span[0], 0.0]).unwrap_or([0.0, 1.0, 0.0]);
    (axis_turn(axis, angle), v_scale(v_add(left, right), 0.5))
}

fn smooth_height(track: &[(f32, f64)], t: f32, sigma: f32) -> f64 {
    let first = track.partition_point(|p| p.0 < t - 3.0 * sigma);
    let last = track.partition_point(|p| p.0 <= t + 3.0 * sigma);
    let (sum, total) =
        track[first..last]
            .iter()
            .fold((0.0, 0.0), |(sum, total), &(time, height)| {
                let d = f64::from((time - t) / sigma);
                let w = (-0.5 * d * d).exp();
                (sum + w * height, total + w)
            });
    sum / total
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    let rank = (sorted.len() - 1) as f64 * q;
    let low = sorted[rank.floor() as usize];
    let high = sorted[rank.ceil() as usize];
    low + (high - low) * rank.fract()
}

fn height_bob(track: &[(f32, f64)]) -> f64 {
    let mut residuals: Vec<_> = track
        .iter()
        .map(|&(t, z)| z - smooth_height(track, t, 0.30))
        .collect();
    residuals.sort_by(f64::total_cmp);
    (percentile(&residuals, 0.95) - percentile(&residuals, 0.05)) * 1000.0
}

fn smooth_unit(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

fn axis_turn(axis: V3, angle: f64) -> Q4 {
    let (sin, cos) = (angle * 0.5).sin_cos();
    let [x, y, z] = v_scale(axis, sin);
    [x, y, z, cos]
}

fn toe_axis(worlds: &[Mat4d], foot: usize, toe: usize) -> Option<V3> {
    let forward = v_sub(pos_of(&worlds[toe]), pos_of(&worlds[foot]));
    let axis = v_norm(v_cross(forward, [0.0, 0.0, 1.0]))?;
    Some(q_rot(q_inv(world_rot(&worlds[foot])), axis))
}

fn toe_twist(relative: Q4, rest: Q4, axis: V3) -> f64 {
    let [x, y, z, w] = q_mul(relative, q_inv(rest));
    let sin = v_dot([x, y, z], axis) * if w < 0.0 { -1.0 } else { 1.0 };
    2.0 * sin.atan2(w.abs())
}

fn soft_toe_limit(angle: f64, limits: [f64; 2]) -> f64 {
    let limit = limits[usize::from(angle < 0.0)].to_radians();
    if limit <= 0.0 {
        return 0.0;
    }
    let knee = 0.7 * limit;
    let magnitude = angle.abs();
    let eased = if magnitude <= knee {
        magnitude
    } else {
        limit - (limit - knee) * (-(magnitude - knee) / (limit - knee)).exp()
    };
    eased.copysign(angle)
}

fn sole_vertices(target: &Skeleton, bone: usize) -> Vec<usize> {
    let Some(joint) = target
        .joints
        .iter()
        .position(|joint| joint.node as usize == bone)
    else {
        return Vec::new();
    };
    let mut vertices: Vec<_> = target
        .weights
        .iter()
        .enumerate()
        .filter_map(|(i, skin)| {
            let weight: f32 = skin
                .joints
                .map(usize::from)
                .into_iter()
                .zip(skin.weights)
                .filter_map(|(j, w)| (j == joint).then_some(w))
                .sum();
            (weight >= 0.9).then_some(i)
        })
        .collect();
    let lowest = vertices
        .iter()
        .map(|&i| target.rest_places[i][2])
        .reduce(f32::min);
    vertices.retain(|&i| lowest.is_some_and(|z| target.rest_places[i][2] <= z + 0.001));
    vertices
}

fn plane_normal(places: &[Vec3], [a, b, c]: [usize; 3]) -> V3 {
    let a = places[a].map(f64::from);
    v_cross(
        v_sub(places[b].map(f64::from), a),
        v_sub(places[c].map(f64::from), a),
    )
}

fn sole_direction(places: &[Vec3], [heel, toe]: [[usize; 3]; 2]) -> Option<V3> {
    let n = v_norm(plane_normal(places, heel))?;
    let x = v_norm(v_sub(
        places[heel[1]].map(f64::from),
        places[heel[0]].map(f64::from),
    ))?;
    let y = v_cross(n, x);
    let front = v_norm(plane_normal(places, toe))?;
    Some([v_dot(front, x), v_dot(front, y), v_dot(front, n)])
}

fn sole_plane(target: &Skeleton, bone: usize) -> Option<[usize; 3]> {
    let points = sole_vertices(target, bone);
    let &a = points.first()?;
    let at = target.rest_places[a].map(f64::from);
    let &b = points.iter().max_by(|&&i, &&j| {
        v_len(v_sub(target.rest_places[i].map(f64::from), at))
            .total_cmp(&v_len(v_sub(target.rest_places[j].map(f64::from), at)))
    })?;
    let &c = points.iter().max_by(|&&i, &&j| {
        v_len(plane_normal(&target.rest_places, [a, b, i]))
            .total_cmp(&v_len(plane_normal(&target.rest_places, [a, b, j])))
    })?;
    let normal = plane_normal(&target.rest_places, [a, b, c]);
    (v_len(normal) > 1e-8).then_some(if normal[2] > 0.0 {
        [a, c, b]
    } else {
        [a, b, c]
    })
}

fn compile_sole(
    target: &Skeleton,
    ankle: usize,
    toe: Option<usize>,
    rest: &[Mat4d],
) -> Vec<SolePoint> {
    let ankle_joint = target
        .joints
        .iter()
        .position(|joint| joint.node as usize == ankle);
    let toe_joint = toe.and_then(|node| {
        target
            .joints
            .iter()
            .position(|joint| joint.node as usize == node)
    });
    let mut seen = BTreeSet::new();
    target
        .rest_places
        .iter()
        .zip(&target.weights)
        .enumerate()
        .filter_map(|(corner, (&position, skin))| {
            let mut ankle_weight = 0.0;
            let mut toe_weight = 0.0;
            for (joint, weight) in skin.joints.map(usize::from).into_iter().zip(skin.weights) {
                if Some(joint) == ankle_joint {
                    ankle_weight += weight;
                } else if Some(joint) == toe_joint {
                    toe_weight += weight;
                }
            }
            if ankle_weight + toe_weight < 0.5
                || !seen.insert((position.map(f32::to_bits), toe_weight.to_bits()))
            {
                return None;
            }
            // A shin contribution on the upper shoe follows the ankle in this support estimate.
            let world = position.map(f64::from);
            let joint_position = |node| {
                q_rot(
                    q_inv(world_rot(&rest[node])),
                    v_sub(world, pos_of(&rest[node])),
                )
            };
            Some(SolePoint {
                corner,
                ankle: joint_position(ankle),
                toe: toe.map_or([0.0; 3], joint_position),
                toe_weight: f64::from(toe_weight),
            })
        })
        .collect()
}

/// Computes a knee or elbow pole target from the source limb's bend plane.
fn compute_limb_pole(
    src_a: V3,
    src_b: V3,
    src_e: V3,
    tgt_a: V3,
    tgt_goal: V3,
    tgt_len: f64,
    fallback_dir: Option<V3>,
) -> V3 {
    let v_ae = v_sub(src_e, src_a);
    let bend_dir = v_norm(v_ae)
        .and_then(|dir_ae| {
            let v_ab = v_sub(src_b, src_a);
            let perp = v_sub(v_ab, v_scale(dir_ae, v_dot(v_ab, dir_ae)));
            let len = v_len(perp);
            // Only trust source bend plane when limb has clear bend (> 1 cm offset).
            if len > 0.01 {
                Some(v_scale(perp, 1.0 / len))
            } else {
                None
            }
        })
        .or(fallback_dir)
        .unwrap_or([0.0, 1.0, 0.0]);
    let mid = v_scale(v_add(tgt_a, tgt_goal), 0.5);
    v_add(mid, v_scale(bend_dir, tgt_len.max(0.25)))
}

fn source_sole_z(leg: &CompiledLeg, worlds: &[Mat4d]) -> [f64; 2] {
    let ankle = &worlds[leg.src_foot];
    let toe = leg.src_toe.map(|toe| &worlds[toe]);
    let point_height = |world: &Mat4d, point: V3| {
        world[3][2] + point[0] * world[0][2] + point[1] * world[1][2] + point[2] * world[2][2]
    };
    leg.source_sole
        .iter()
        .map(|point| {
            let a = point_height(ankle, point.ankle);
            toe.map_or(a, |toe| {
                a + (point_height(toe, point.toe) - a) * point.toe_weight
            })
        })
        .reduce(f64::min)
        .map_or_else(
            // Motion-only captures have no foot skin. Estimate clearance from
            // the heel on approach and the tracked toe joint after push-off.
            || {
                [
                    point_height(ankle, leg.source_heel),
                    toe.unwrap_or(ankle)[3][2],
                ]
            },
            |height| [height; 2],
        )
}

fn source_worlds(
    source: &Skeleton,
    clip: usize,
    time: f32,
    looping: bool,
    velocity: [f64; 2],
) -> Vec<Mat4d> {
    let locals = source.eval_locals(Some(clip), time, looping);
    let mut worlds = eval_worlds_from_locals(source, &locals);
    let [dx, dy] = velocity.map(|speed| speed * f64::from(time));
    for world in &mut worlds {
        world[3][0] += dx;
        world[3][1] += dy;
    }
    worlds
}

fn boot_pitch(axis: V3) -> f64 {
    axis[2].atan2(axis[0].hypot(axis[1])).to_degrees()
}

fn step_angle(a: V3, b: V3) -> f64 {
    v_len(v_cross(a, b)).atan2(v_dot(a, b)).to_degrees()
}

fn speed_change_stats(mut samples: Vec<f64>) -> Option<RetargetSpeedChange> {
    samples.sort_by(f64::total_cmp);
    let max = *samples.last()?;
    let rank = (samples.len() - 1) as f64 * 0.95;
    let low = samples[rank.floor() as usize];
    let high = samples[rank.ceil() as usize];
    Some(RetargetSpeedChange {
        p95_mm_per_frame: low + (high - low) * rank.fract(),
        max_mm_per_frame: max,
    })
}

fn limb_vectors(worlds: &[Mat4d], [a, b, c]: [usize; 3]) -> ([V3; 2], f64, f64) {
    let first = v_sub(pos_of(&worlds[b]), pos_of(&worlds[a]));
    let second = v_sub(pos_of(&worlds[c]), pos_of(&worlds[b]));
    ([first, second], v_len(first), v_len(second))
}

fn bend_angle([first, second]: [V3; 2]) -> f64 {
    v_len(v_cross(first, second)).atan2(v_dot(first, second))
}

/// Blend ankle XY and shoe orientation across plant boundaries. Keep FK ankle Z.
fn blended_plant(
    plants: &[PlantInterval],
    t: f32,
    ankle: V3,
    window: f32,
) -> (V3, f64, Q4, Option<Q4>) {
    let right = plants.partition_point(|p| p.start <= t);
    let left = right.checked_sub(1).and_then(|i| plants.get(i));
    if let Some(p) = left.filter(|p| p.contains(t)) {
        return (
            [p.ankle[0], p.ankle[1], ankle[2]],
            1.0,
            p.rotation,
            p.toe_rotation,
        );
    }
    let right = plants.get(right);
    let wl = left.map_or(0.0, |p| p.weight(t, window));
    let wr = right.map_or(0.0, |p| p.weight(t, window));
    if wl + wr == 0.0 {
        return (ankle, 0.0, Q_ID, None);
    }
    let a = left.filter(|_| wl > 0.0).or(right).unwrap();
    let b = right.filter(|_| wr > 0.0).unwrap_or(a);
    let mix = wr * (1.0 - wl);
    let weight = wl + mix;
    let preference = wl * (1.0 - wr) + mix;
    let u = if preference > 0.0 {
        mix / preference
    } else {
        0.0
    };
    let lock = v_add(a.ankle, v_scale(v_sub(b.ankle, a.ankle), u));
    let target = [
        ankle[0] + (lock[0] - ankle[0]) * weight,
        ankle[1] + (lock[1] - ankle[1]) * weight,
        ankle[2],
    ];
    let toe = a
        .toe_rotation
        .zip(b.toe_rotation)
        .map(|(x, y)| q_slerp(x, y, u));
    (target, weight, q_slerp(a.rotation, b.rotation, u), toe)
}

fn analyze_foot_plants(
    source: &Skeleton,
    clip_index: usize,
    src_foot: usize,
    rest_ankle_height: f64,
    source_velocity: [f64; 2],
    ik: &RetargetIkConfig,
    bridge_support: bool,
) -> Vec<PlantInterval> {
    let plant_height = f64::from(ik.plant_height.max(0.0));
    let dur = source.clips[clip_index].duration;
    if dur <= 1e-5 {
        return vec![PlantInterval::new(0.0, 0.0)];
    }
    let n = ((dur * PLANT_SAMPLE_HZ).ceil() as usize).max(2);
    let dt = dur / n as f32;
    let mut times = Vec::with_capacity(n + 1);
    let mut pos = Vec::with_capacity(n + 1);
    let mut min_z = rest_ankle_height;
    let mut clip_min_z = f64::INFINITY;

    for i in 0..=n {
        let t = (i as f32 * dt).min(dur);
        let worlds = source_worlds(source, clip_index, t, false, source_velocity);
        let p = pos_of(&worlds[src_foot]);
        min_z = min_z.min(p[2]);
        clip_min_z = clip_min_z.min(p[2]);
        times.push(t);
        pos.push(p);
    }

    // If the rest pose ankle sits slightly lower than every stance frame in the clip (e.g. a
    // T-pose with straightened legs vs walking frames), anchor plant detection to `clip_min_z`.
    let base_z = if clip_min_z.is_finite()
        && clip_min_z > min_z
        && clip_min_z - min_z < 0.08
    {
        clip_min_z
    } else {
        min_z
    };
    let z_thresh = base_z + plant_height;
    let v_thresh = f64::from(ik.plant_speed.max(0.0));
    let mut planted = vec![false; n + 1];
    for i in 0..=n {
        let i0 = i.saturating_sub(1);
        let i1 = (i + 1).min(n);
        let span = f64::from((times[i1] - times[i0]).max(1e-5));
        let speed = v_len(v_sub(pos[i1], pos[i0])) / span;
        planted[i] = pos[i][2] <= z_thresh && speed <= v_thresh;
    }

    let rigid = ik.toe_bend_max_degrees.limits() == [0.0; 2];
    let bridge_seconds = if rigid { 0.23 } else { PLANT_ROLL_BLEND_SECONDS };
    let bridge_radius = if rigid { 0.048 } else { 0.020 };
    let mut intervals: Vec<PlantInterval> = Vec::new();
    let within_patch = |a: V3, b: V3, radius: f64| {
        (a[0] - b[0]).hypot(a[1] - b[1]) <= radius
            && (a[2] - b[2]).abs() <= plant_height
    };
    let mut last_end: Option<usize> = None;
    let mut i = 0;
    while i <= n {
        if !planted[i] {
            i += 1;
            continue;
        }
        let start_i = i;
        while i + 1 <= n && planted[i + 1] {
            i += 1;
        }
        let end_i = i;
        // Ankle speed can cross the threshold during a roll or due to capture
        // noise. Keep a single anchor across short gaps over the same patch.
        if bridge_support
            && let Some(previous) = last_end
            && let Some(last) = intervals.last_mut()
            && times[start_i] - times[previous] <= bridge_seconds
            && pos[previous..=start_i].iter().all(|&p| within_patch(p, pos[previous], bridge_radius))
        {
            last.end = times[end_i];
        } else {
            intervals.push(PlantInterval::new(times[start_i], times[end_i]));
        }
        last_end = Some(end_i);
        i += 1;
    }
    // A clip may end after the ankle rises during weight transfer but stays
    // above the same patch. Ignore short tails cut during a push-off.
    if bridge_support
        && let Some(end) = last_end
        && let Some(last) = intervals.last_mut()
        && dur - times[end] >= 0.25
        && pos[end..].iter().all(|&p| within_patch(p, pos[end], 0.025))
    {
        last.end = dur;
    }
    intervals
}

// ---------------------------------------------------------------------------
// Bit-preserving GLB clip baker (`rendom retarget clip`)
// ---------------------------------------------------------------------------

fn sample_times(duration: f32, fps: f32) -> Vec<f32> {
    let fps = fps.max(1.0);
    (0..(duration * fps).ceil() as usize)
        .map(|frame| frame as f32 / fps)
        .take_while(|&time| time < duration)
        .chain(std::iter::once(duration))
        .collect()
}

type GlbFields = BTreeMap<String, Box<RawValue>>;

fn glb_json_error(error: serde_json::Error) -> Error {
    Error::new(
        Failure::Refused,
        "retarget.invalid",
        format!("invalid JSON in target .glb: {error}"),
        "re-export the target .glb",
    )
}

fn original_array(doc: &GlbFields, name: &str) -> Result<Vec<Box<RawValue>>, Error> {
    match doc.get(name) {
        Some(raw) => serde_json::from_str(raw.get()).map_err(glb_json_error),
        None => Ok(Vec::new()),
    }
}

/// Bakes a retargeted animation clip onto a target `.glb`, preserving the target's mesh, skin,
/// materials, textures, and all other animation clips bit-identically.
pub fn bake_clip_to_glb(
    session: &RetargetSession,
    target_glb_bytes: &[u8],
    fps: f32,
    clip_name: Option<&str>,
) -> Result<Vec<u8>, Error> {
    // Sample retargeted local TRS across the clip duration at `fps`.
    let times = sample_times(session.duration().max(0.0), fps);
    let frame_count = times.len();
    let node_count = session.target.nodes.len();
    let mut trans_tracks: Vec<Vec<[f32; 3]>> = vec![Vec::with_capacity(frame_count); node_count];
    let mut rot_tracks: Vec<Vec<[f32; 4]>> = vec![Vec::with_capacity(frame_count); node_count];

    for &t in &times {
        let (locals, _) = session.eval_locals_and_worlds(t, false, &[]);
        for ni in 0..node_count {
            let (lt, lr, _) = decompose_trs(&locals[ni]);
            trans_tracks[ni].push(lt);
            rot_tracks[ni].push(lr);
        }
    }

    append_baked_clip(
        &session.target, target_glb_bytes, &times, &trans_tracks, &rot_tracks,
        clip_name.unwrap_or_else(|| session.clip_name()), true,
    )
}

fn append_baked_clip(
    target: &Skeleton,
    target_glb_bytes: &[u8],
    times: &[f32],
    trans_tracks: &[Vec<Vec3>],
    rot_tracks: &[Vec<Turn>],
    out_name: &str,
    replace: bool,
) -> Result<Vec<u8>, Error> {
    let node_count = target.nodes.len();
    let trans_tracks: Vec<Vec<_>> = trans_tracks.iter().map(|track| track.iter().copied().map(vec_to_gltf).collect()).collect();
    let rot_tracks: Vec<Vec<_>> = rot_tracks.iter().map(|track| track.iter().copied().map(quat_to_gltf).collect()).collect();
    if target_glb_bytes.len() < 20 || &target_glb_bytes[0..4] != b"glTF" {
        return Err(Error::new(
            Failure::Refused,
            "retarget.invalid",
            "target file is not a binary glTF 2.0 (.glb)",
            "pass a .glb target skeleton file to `rendom retarget clip --to TGT.glb`",
        ));
    }
    let version = u32::from_le_bytes(target_glb_bytes[4..8].try_into().unwrap());
    if version != 2 {
        return Err(Error::new(
            Failure::Refused,
            "retarget.invalid",
            format!("unsupported glTF version {version}; expected 2"),
            "export the target model as glTF 2.0 (.glb)",
        ));
    }
    let json_len = u32::from_le_bytes(target_glb_bytes[12..16].try_into().unwrap()) as usize;
    let json_type = &target_glb_bytes[16..20];
    if json_type != b"JSON" || 20 + json_len > target_glb_bytes.len() {
        return Err(Error::new(
            Failure::Refused,
            "retarget.invalid",
            "corrupted JSON chunk in target .glb",
            "re-export the target .glb",
        ));
    }
    let original_json = &target_glb_bytes[20..20 + json_len];
    let mut doc: Value = serde_json::from_slice(original_json).map_err(glb_json_error)?;

    // Extract original BIN chunk verbatim (preserving every existing byte offset bit-identically!).
    let bin_header_off = 20 + json_len;
    let mut bin_data: Vec<u8> = if bin_header_off + 8 <= target_glb_bytes.len()
        && &target_glb_bytes[bin_header_off + 4..bin_header_off + 8] == b"BIN\0"
    {
        let bin_len =
            u32::from_le_bytes(target_glb_bytes[bin_header_off..bin_header_off + 4].try_into().unwrap()) as usize;
        let end = (bin_header_off + 8 + bin_len).min(target_glb_bytes.len());
        target_glb_bytes[bin_header_off + 8..end].to_vec()
    } else {
        Vec::new()
    };
    bin_data.resize(bin_data.len().next_multiple_of(4), 0);

    // Map each target Skeleton::nodes[i] to its glTF node index in `doc["nodes"]`.
    let gltf_nodes = doc["nodes"].as_array().ok_or_else(|| {
        Error::new(
            Failure::Refused,
            "retarget.invalid",
            "target .glb has no nodes array",
            "re-export the target .glb with a skeleton",
        )
    })?;
    let mut skel_to_gltf = Vec::with_capacity(target.nodes.len());
    for node in &target.nodes {
        let mut matches = gltf_nodes
            .iter()
            .enumerate()
            .filter(|(index, gn)| {
                match gn.get("name").and_then(Value::as_str) {
                    Some(name) => name == node.name,
                    None => node.name.strip_prefix("node_").and_then(|i| i.parse().ok()) == Some(*index),
                }
            })
            .map(|(index, _)| index);
        skel_to_gltf.push((matches.next(), matches.next().is_some()));
    }

    // Ensure arrays exist in glTF JSON.
    let doc_obj = doc.as_object_mut().expect("glTF root is JSON object");
    if !doc_obj.contains_key("buffers") {
        doc_obj.insert("buffers".into(), json!([{"byteLength": 0}]));
    }
    if !doc_obj.contains_key("bufferViews") {
        doc_obj.insert("bufferViews".into(), json!([]));
    }
    if !doc_obj.contains_key("accessors") {
        doc_obj.insert("accessors".into(), json!([]));
    }
    if !doc_obj.contains_key("animations") {
        doc_obj.insert("animations".into(), json!([]));
    }

    let append_accessor = |doc_obj: &mut serde_json::Map<String, Value>,
                           bin: &mut Vec<u8>,
                           bytes: &[u8],
                           count: usize,
                           kind: &str,
                           minmax: Option<(Value, Value)>|
     -> usize {
        bin.resize(bin.len().next_multiple_of(4), 0);
        let offset = bin.len();
        bin.extend_from_slice(bytes);
        bin.resize(bin.len().next_multiple_of(4), 0);

        let bvs = doc_obj["bufferViews"].as_array_mut().unwrap();
        let bv_idx = bvs.len();
        bvs.push(json!({
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": bytes.len()
        }));

        let accs = doc_obj["accessors"].as_array_mut().unwrap();
        let acc_idx = accs.len();
        let mut acc = json!({
            "bufferView": bv_idx,
            "componentType": 5126,
            "count": count,
            "type": kind
        });
        if let Some((lo, hi)) = minmax {
            acc["min"] = lo;
            acc["max"] = hi;
        }
        accs.push(acc);
        acc_idx
    };

    // Shared input time accessor for all channels of this clip.
    let time_bytes: Vec<u8> = times.iter().flat_map(|x| x.to_le_bytes()).collect();
    let t_min = times.first().copied().unwrap_or(0.0);
    let t_max = times.last().copied().unwrap_or(0.0);
    let time_acc = append_accessor(
        doc_obj,
        &mut bin_data,
        &time_bytes,
        times.len(),
        "SCALAR",
        Some((json!([t_min]), json!([t_max]))),
    );

    let mut samplers = Vec::new();
    let mut channels = Vec::new();
    let mut animated_matrices = Vec::new();

    for ni in 0..node_count {
        let bone = &target.nodes[ni];
        let rest_t_gltf = vec_to_gltf(bone.translation);
        let rest_r_gltf = quat_to_gltf(bone.rotation);

        let trans_changed = (!replace && ni == 0) || trans_tracks[ni].iter().any(|v| {
            (v[0] - rest_t_gltf[0]).abs() > 1e-6
                || (v[1] - rest_t_gltf[1]).abs() > 1e-6
                || (v[2] - rest_t_gltf[2]).abs() > 1e-6
        });
        let rot_changed = rot_tracks[ni].iter().any(|q| {
            let dot = (q[0] * rest_r_gltf[0]
                + q[1] * rest_r_gltf[1]
                + q[2] * rest_r_gltf[2]
                + q[3] * rest_r_gltf[3])
                .abs();
            dot < 1.0 - 1e-7
        });
        if !trans_changed && !rot_changed {
            continue;
        }
        let (gltf_node, ambiguous) = skel_to_gltf[ni];
        if !replace && (gltf_node.is_none() || ambiguous) {
            return Err(Error::new(
                Failure::Refused, "retarget.invalid",
                format!("cannot identify a unique GLB node for {:?}", bone.name),
                "export the driven nodes with unique names",
            ));
        }
        let Some(gltf_node) = gltf_node else { continue };
        if !replace && bone.matrix.is_some() {
            // glTF animation channels require TRS on the node. Its bind pose is identical.
            animated_matrices.push((gltf_node, ni));
        }

        if trans_changed {
            let t_bytes: Vec<u8> = trans_tracks[ni]
                .iter()
                .flat_map(|v| v.iter().flat_map(|x| x.to_le_bytes()))
                .collect();
            let out_acc = append_accessor(doc_obj, &mut bin_data, &t_bytes, times.len(), "VEC3", None);
            let s_idx = samplers.len();
            samplers.push(json!({
                "input": time_acc,
                "interpolation": "LINEAR",
                "output": out_acc
            }));
            channels.push(json!({
                "sampler": s_idx,
                "target": {"node": gltf_node, "path": "translation"}
            }));
        }

        if rot_changed {
            let r_bytes: Vec<u8> = rot_tracks[ni]
                .iter()
                .flat_map(|q| q.iter().flat_map(|x| x.to_le_bytes()))
                .collect();
            let out_acc = append_accessor(doc_obj, &mut bin_data, &r_bytes, times.len(), "VEC4", None);
            let s_idx = samplers.len();
            samplers.push(json!({
                "input": time_acc,
                "interpolation": "LINEAR",
                "output": out_acc
            }));
            channels.push(json!({
                "sampler": s_idx,
                "target": {"node": gltf_node, "path": "rotation"}
            }));
        }
    }

    let new_anim = json!({
        "name": out_name,
        "samplers": samplers,
        "channels": channels
    });
    let anims = doc_obj["animations"].as_array_mut().unwrap();
    let existing = anims.iter().position(|a| a.get("name").and_then(Value::as_str) == Some(out_name));
    if existing.is_some() && !replace {
        return Err(Error::new(
            Failure::Refused, "retarget.invalid", format!("target already has a clip named {out_name:?}"),
            "use an unused clip name or a fresh target",
        ));
    }
    let replaced_animation = existing;
    if let Some(index) = replaced_animation {
        anims[index] = new_anim;
    } else {
        anims.push(new_anim);
    }

    // Reuse original JSON for retained fields and array entries, preserving exact numeric literals.
    let mut original: GlbFields = serde_json::from_slice(original_json).map_err(glb_json_error)?;
    if !animated_matrices.is_empty() {
        let mut entries = original_array(&original, "nodes")?;
        for (index, bone) in animated_matrices {
            let node = &target.nodes[bone];
            let mut fields: GlbFields = serde_json::from_str(entries[index].get()).map_err(glb_json_error)?;
            fields.remove("matrix");
            fields.insert("translation".into(), to_raw_value(&vec_to_gltf(node.translation)).expect("finite translation"));
            fields.insert("rotation".into(), to_raw_value(&quat_to_gltf(node.rotation)).expect("finite rotation"));
            let [x, y, z] = node.scale;
            fields.insert("scale".into(), to_raw_value(&[x, z, y]).expect("finite scale"));
            entries[index] = to_raw_value(&fields).expect("valid node");
        }
        original.insert("nodes".into(), to_raw_value(&entries).expect("valid nodes"));
    }
    for name in ["bufferViews", "accessors", "animations"] {
        let mut entries = original_array(&original, name)?;
        let updated = doc_obj[name].as_array().expect("output array");
        if name == "animations" && let Some(index) = replaced_animation {
            entries[index] = to_raw_value(&updated[index]).expect("valid animation");
        }
        entries.extend(updated[entries.len()..].iter().map(|value| to_raw_value(value).expect("valid entry")));
        original.insert(name.into(), to_raw_value(&entries).expect("valid array"));
    }

    // Only the embedded buffer's byte length changes.
    let mut buffers = original_array(&original, "buffers")?;
    let mut embedded: GlbFields = match buffers.first() {
        Some(buffer) => serde_json::from_str(buffer.get()).map_err(glb_json_error)?,
        None => BTreeMap::new(),
    };
    embedded.insert("byteLength".into(), to_raw_value(&bin_data.len()).expect("valid buffer length"));
    let embedded = to_raw_value(&embedded).expect("valid buffer");
    if buffers.is_empty() {
        buffers.push(embedded);
    } else {
        buffers[0] = embedded;
    }
    original.insert("buffers".into(), to_raw_value(&buffers).expect("valid array"));

    let mut json_bytes = serde_json::to_vec(&original).expect("valid JSON");
    json_bytes.resize(json_bytes.len().next_multiple_of(4), b' ');
    bin_data.resize(bin_data.len().next_multiple_of(4), 0);

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin_data.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin_data.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin_data);
    Ok(out)
}

/// Computes the maximum element-wise difference between two slices of [`BoneMatrix`].
pub fn max_bone_diff(a: &[BoneMatrix], b: &[BoneMatrix]) -> f32 {
    if a.len() != b.len() {
        return f32::INFINITY;
    }
    a.iter()
        .zip(b)
        .flat_map(|(ma, mb)| ma.iter().flatten().zip(mb.iter().flatten()))
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}
