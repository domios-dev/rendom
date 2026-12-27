//! Deterministic, NaN-safe runtime Inverse Kinematics (IK) solvers over [`Skeleton`]:
//! - Analytic 2-Bone IK (`IkKind::TwoBone`, Law of Cosines with pole vector & soft reach clamp)
//! - Multi-Bone FABRIK (`IkKind::Fabrik`, iterative Forward And Backward Reaching IK with optional pole bias)
//! - Look-At / Aim IK (`IkKind::LookAt`, axis aiming with world-up stabilization & cone angle clamp)
//!
//! All solvers run in `f64` internally in mesh/skeleton local engine axes (Z up, front -Y) and
//! return bit-identical FK results when `constraints` is empty or all weights are `<= 0.0`.

use crate::skin::{Mat4d, ONE_D, Skeleton, bone_to_mat4d, mat4d_to_bone, mul_d};
use rendom_core::math::{Turn, Vec3, add, rotate, rotate_back, sub};
use rendom_core::{Error, Failure};

/// Default FABRIK iteration count.
pub const DEFAULT_FABRIK_ITERATIONS: u32 = 12;
/// Default FABRIK convergence tolerance in metres (`0.1 mm`).
pub const DEFAULT_FABRIK_TOLERANCE: f32 = 1e-4;
/// Default Look-At cone clamp in degrees.
pub const DEFAULT_LOOK_AT_MAX_ANGLE_DEG: f32 = 75.0;
/// Default Look-At bone local forward axis (engine front `-Y`).
pub const DEFAULT_LOOK_AT_AIM_AXIS: Vec3 = [0.0, -1.0, 0.0];
/// Soft reach factor for 2-bone IK so fully extended limbs never snap or produce NaN.
const TWO_BONE_SOFT_REACH: f64 = 0.999;

/// Which inverse kinematics solver evaluates a constraint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IkKind {
    /// Exact analytic Law-of-Cosines solver over `(grandparent -> parent -> bone)`.
    TwoBone,
    /// Iterative Forward And Backward Reaching IK over `(root -> ... -> bone)`.
    Fabrik,
    /// Single-bone aim solver aligning `aim_axis` toward `target` with up stabilization.
    LookAt,
}

/// Unresolved IK constraint referencing bones by name in mesh/skeleton local space.
#[derive(Debug, Clone, PartialEq)]
pub struct IkConstraint {
    pub kind: IkKind,
    /// Effector bone/node name (matched against `Skeleton::joints` then `Skeleton::nodes`).
    pub bone: String,
    /// Optional chain root bone/node name for [`IkKind::Fabrik`].
    /// When `None`, defaults to walking up to 4 ancestors above `bone`.
    pub root: Option<String>,
    /// Target position in mesh/skeleton local space (engine axes).
    pub target: Vec3,
    /// Optional pole target position in mesh/skeleton local space.
    pub pole: Option<Vec3>,
    /// Blend weight in `[0.0, 1.0]`. Values `<= 0.0` preserve FK bit-identically.
    pub weight: f32,
    /// Maximum iterations for [`IkKind::Fabrik`] (default [`DEFAULT_FABRIK_ITERATIONS`]).
    pub iterations: u32,
    /// Convergence tolerance in metres for [`IkKind::Fabrik`] (default [`DEFAULT_FABRIK_TOLERANCE`]).
    pub tolerance: f32,
    /// Maximum cone angle in degrees for [`IkKind::LookAt`] (default [`DEFAULT_LOOK_AT_MAX_ANGLE_DEG`]).
    pub max_angle_deg: f32,
    /// Bone local axis aimed toward `target` for [`IkKind::LookAt`] (default `[0, -1, 0]`).
    pub aim_axis: Vec3,
}

impl IkConstraint {
    /// Creates an analytic 2-bone IK constraint with default parameters (`weight = 1.0`).
    pub fn two_bone(bone: impl Into<String>, target: Vec3) -> Self {
        Self {
            kind: IkKind::TwoBone,
            bone: bone.into(),
            root: None,
            target,
            pole: None,
            weight: 1.0,
            iterations: DEFAULT_FABRIK_ITERATIONS,
            tolerance: DEFAULT_FABRIK_TOLERANCE,
            max_angle_deg: DEFAULT_LOOK_AT_MAX_ANGLE_DEG,
            aim_axis: DEFAULT_LOOK_AT_AIM_AXIS,
        }
    }

    /// Creates a multi-bone FABRIK constraint with default parameters (`iterations = 12`, `tolerance = 1e-4`).
    pub fn fabrik(bone: impl Into<String>, target: Vec3) -> Self {
        Self {
            kind: IkKind::Fabrik,
            ..Self::two_bone(bone, target)
        }
    }

    /// Creates a Look-At IK constraint with default parameters (`aim_axis = [0, -1, 0]`, `max_angle_deg = 75.0`).
    pub fn look_at(bone: impl Into<String>, target: Vec3) -> Self {
        Self {
            kind: IkKind::LookAt,
            ..Self::two_bone(bone, target)
        }
    }
}

/// Validated, node-indexed IK constraint ready for per-sample evaluation with zero string lookups.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedIk {
    pub kind: IkKind,
    /// Node indices in [`Skeleton::nodes`] ordered from chain root to effector:
    /// - `TwoBone`: `[grandparent, parent, effector]` (len == 3)
    /// - `Fabrik`: `[root, ..., effector]` (len >= 2)
    /// - `LookAt`: `[effector]` (len == 1)
    pub chain: Vec<u32>,
    /// Target position in mesh/skeleton local space (engine axes).
    pub target: Vec3,
    /// Optional pole target position in mesh/skeleton local space.
    pub pole: Option<Vec3>,
    /// Blend weight in `[0.0, 1.0]`.
    pub weight: f32,
    pub iterations: u32,
    pub tolerance: f32,
    pub max_angle_deg: f32,
    pub aim_axis: Vec3,
}

/// Safe mesh bounding-box size matching `rendom_geometry`'s unit-box normalization.
pub fn safe_mesh_size(mesh_size: Vec3) -> Vec3 {
    let least = 1e-3 * mesh_size.iter().copied().fold(0.0f32, f32::max);
    let floor = if least > 0.0 && least.is_finite() { least } else { 1e-6 };
    mesh_size.map(|x| if x > 0.0 && x.is_finite() { x } else { floor })
}

/// Transforms a world-space point into mesh/skeleton local space, matching `skin.slang` + `instances.slang`.
pub fn world_to_mesh_point(
    world_point: Vec3,
    actor_middle: Vec3,
    actor_turn: Turn,
    actor_size: Vec3,
    mesh_middle: Vec3,
    mesh_size: Vec3,
) -> Vec3 {
    let rel = rotate_back(actor_turn, sub(world_point, actor_middle));
    let ms = safe_mesh_size(mesh_size);
    std::array::from_fn(|i| {
        let inv_scale = if actor_size[i].abs() > 1e-12 && actor_size[i].is_finite() {
            ms[i] / actor_size[i]
        } else {
            1.0
        };
        mesh_middle[i] + rel[i] * inv_scale
    })
}

/// Inverse of [`world_to_mesh_point`]: transforms a mesh/skeleton local point into world space.
pub fn mesh_to_world_point(
    mesh_point: Vec3,
    actor_middle: Vec3,
    actor_turn: Turn,
    actor_size: Vec3,
    mesh_middle: Vec3,
    mesh_size: Vec3,
) -> Vec3 {
    let ms = safe_mesh_size(mesh_size);
    let scaled: Vec3 = std::array::from_fn(|i| (mesh_point[i] - mesh_middle[i]) * (actor_size[i] / ms[i]));
    add(actor_middle, rotate(actor_turn, scaled))
}

/// Levenshtein edit distance for suggesting nearest bone names on typos.
fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.to_lowercase().chars().collect();
    let b: Vec<char> = b.to_lowercase().chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0usize; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

/// Suggests up to `limit` nearest candidate bone names.
pub fn nearest_bones<'a>(query: &str, candidates: &[&'a str], limit: usize) -> Vec<&'a str> {
    let mut scored: Vec<(usize, &str)> = candidates
        .iter()
        .copied()
        .map(|cand| (edit_distance(query, cand), cand))
        .collect();
    scored.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
    scored.into_iter().take(limit).map(|(_, name)| name).collect()
}

impl Skeleton {
    /// Lists the skeleton's joint names (or node names when no joints are present).
    pub fn bone_names(&self) -> Vec<&str> {
        if !self.joints.is_empty() {
            self.joints.iter().map(|j| j.name.as_str()).collect()
        } else {
            self.nodes.iter().map(|n| n.name.as_str()).collect()
        }
    }

    /// Resolves a bone/node name to its index in [`Skeleton::nodes`].
    fn find_bone_node(&self, name: &str) -> Result<u32, Error> {
        if let Some(j) = self.joints.iter().find(|j| j.name == name) {
            return Ok(j.node);
        }
        if let Some(idx) = self.nodes.iter().position(|n| n.name == name) {
            return Ok(idx as u32);
        }
        if let Some(j) = self.joints.iter().find(|j| j.name.eq_ignore_ascii_case(name)) {
            return Ok(j.node);
        }
        if let Some(idx) = self.nodes.iter().position(|n| n.name.eq_ignore_ascii_case(name)) {
            return Ok(idx as u32);
        }
        let available = self.bone_names();
        let near = nearest_bones(name, &available, 4);
        let listed = if available.len() <= 16 {
            available.join(", ")
        } else {
            format!("{}, ... ({} total)", available[..16].join(", "), available.len())
        };
        let hint = if near.is_empty() {
            "inspect the skeleton bones with `rendom scene ik show OBJECT`".to_owned()
        } else {
            format!("nearest bones: {}; list all with `rendom scene ik show OBJECT`", near.join(", "))
        };
        Err(Error::new(
            Failure::NotFound,
            "ik.unknown_bone",
            format!("unknown IK bone \"{name}\"; available bones: {listed}"),
            hint,
        ))
    }

    /// Validates and resolves an [`IkConstraint`] into node indices for fast per-sample solving.
    pub fn resolve_ik(&self, constraint: &IkConstraint) -> Result<ResolvedIk, Error> {
        let effector = self.find_bone_node(&constraint.bone)?;
        let chain = match constraint.kind {
            IkKind::TwoBone => {
                let parent = self.nodes[effector as usize].parent;
                let grandparent = parent.and_then(|p| self.nodes[p as usize].parent);
                match (grandparent, parent) {
                    (Some(gp), Some(p)) => vec![gp, p, effector],
                    _ => {
                        let depth = usize::from(parent.is_some());
                        return Err(Error::new(
                            Failure::Refused,
                            "ik.short_chain",
                            format!(
                                "two_bone IK on bone \"{}\" requires at least 2 ancestors (grandparent -> parent -> bone), found {depth}",
                                constraint.bone
                            ),
                            "choose an effector bone with at least 2 parent bones (e.g. foot or hand), or use look_at",
                        ));
                    }
                }
            }
            IkKind::Fabrik => {
                if let Some(root_name) = &constraint.root {
                    let root_idx = self.find_bone_node(root_name)?;
                    let mut rev_chain = vec![effector];
                    let mut cur = effector;
                    let mut found = false;
                    while let Some(p) = self.nodes[cur as usize].parent {
                        rev_chain.push(p);
                        if p == root_idx {
                            found = true;
                            break;
                        }
                        cur = p;
                    }
                    if !found || rev_chain.len() < 2 {
                        return Err(Error::new(
                            Failure::Refused,
                            "ik.short_chain",
                            format!(
                                "fabrik root \"{root_name}\" is not a proper ancestor of bone \"{}\"",
                                constraint.bone
                            ),
                            "set root to an ancestor bone above the effector, or omit root to use the 3-4 nearest ancestors",
                        ));
                    }
                    rev_chain.reverse();
                    rev_chain
                } else {
                    // Default to walking up to 4 ancestors (up to 5 nodes / 4 segments).
                    let mut rev_chain = vec![effector];
                    let mut cur = effector;
                    for _ in 0..4 {
                        let Some(p) = self.nodes[cur as usize].parent else {
                            break;
                        };
                        rev_chain.push(p);
                        cur = p;
                    }
                    if rev_chain.len() < 2 {
                        return Err(Error::new(
                            Failure::Refused,
                            "ik.short_chain",
                            format!(
                                "fabrik IK on bone \"{}\" requires at least 1 ancestor bone",
                                constraint.bone
                            ),
                            "choose a child bone with at least one parent bone, or use look_at",
                        ));
                    }
                    rev_chain.reverse();
                    rev_chain
                }
            }
            IkKind::LookAt => vec![effector],
        };

        let weight = if constraint.weight.is_finite() {
            constraint.weight.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let iterations = constraint.iterations.max(1);
        let tolerance = if constraint.tolerance.is_finite() && constraint.tolerance > 0.0 {
            constraint.tolerance
        } else {
            DEFAULT_FABRIK_TOLERANCE
        };
        let max_angle_deg = if constraint.max_angle_deg.is_finite() {
            constraint.max_angle_deg.clamp(0.0, 180.0)
        } else {
            DEFAULT_LOOK_AT_MAX_ANGLE_DEG
        };
        let ax_len = (constraint.aim_axis[0] * constraint.aim_axis[0]
            + constraint.aim_axis[1] * constraint.aim_axis[1]
            + constraint.aim_axis[2] * constraint.aim_axis[2])
            .sqrt();
        let aim_axis = if ax_len > 1e-8 && ax_len.is_finite() {
            constraint.aim_axis.map(|v| v / ax_len)
        } else {
            DEFAULT_LOOK_AT_AIM_AXIS
        };

        Ok(ResolvedIk {
            kind: constraint.kind,
            chain,
            target: constraint.target,
            pole: constraint.pole,
            weight,
            iterations,
            tolerance,
            max_angle_deg,
            aim_axis,
        })
    }

    /// Evaluates FK skinning matrices for `clip` (or rest pose when `None`) at `time` seconds (looping).
    pub fn pose_at(&self, clip: Option<usize>, time: f32) -> Vec<crate::BoneMatrix> {
        match clip {
            Some(c) => self.bones_at(c, time, true),
            None => self.rest_bones(),
        }
    }

    /// Evaluates FK + runtime IK skinning matrices for `clip` (or rest pose when `None`) at `time` seconds (looping).
    ///
    /// When `constraints` is empty or every constraint has `weight <= 0.0`, returns results
    /// **bit-identical** to [`Skeleton::pose_at`].
    pub fn pose_with_ik(
        &self,
        clip: Option<usize>,
        time: f32,
        constraints: &[ResolvedIk],
    ) -> Vec<crate::BoneMatrix> {
        self.pose_with_ik_looping(clip, time, true, constraints)
    }

    /// Same as [`Skeleton::pose_with_ik`] with explicit `looping` control.
    pub fn pose_with_ik_looping(
        &self,
        clip: Option<usize>,
        time: f32,
        looping: bool,
        constraints: &[ResolvedIk],
    ) -> Vec<crate::BoneMatrix> {
        if !constraints.iter().any(|c| c.weight.is_finite() && c.weight > 0.0) {
            return match clip {
                Some(c) => self.bones_at(c, time, looping),
                None => self.rest_bones(),
            };
        }
        let worlds = self.eval_worlds_with_ik(clip, time, looping, constraints);
        self.joints
            .iter()
            .map(|joint| {
                let inv = bone_to_mat4d(&joint.inverse_bind);
                mat4d_to_bone(&mul_d(&worlds[joint.node as usize], &inv))
            })
            .collect()
    }

    /// Evaluates per-node world transforms (`Skeleton::nodes` order) after FK and IK constraints.
    pub fn node_worlds_with_ik(
        &self,
        clip: Option<usize>,
        time: f32,
        looping: bool,
        constraints: &[ResolvedIk],
    ) -> Vec<crate::BoneMatrix> {
        let worlds = self.eval_worlds_with_ik(clip, time, looping, constraints);
        worlds.iter().map(mat4d_to_bone).collect()
    }

    /// Applies resolved IK constraints in-place to precomputed local and world transforms.
    pub(crate) fn apply_ik_to_locals(
        &self,
        locals: &mut [Mat4d],
        worlds: &mut [Mat4d],
        constraints: &[ResolvedIk],
    ) {
        for c in constraints {
            if !c.weight.is_finite() || c.weight <= 0.0 {
                continue;
            }
            if !c.target.iter().all(|v| v.is_finite()) {
                continue;
            }
            let weight = f64::from(c.weight.clamp(0.0, 1.0));
            match c.kind {
                IkKind::TwoBone => solve_two_bone(&self.nodes, locals, worlds, c, weight),
                IkKind::Fabrik => solve_fabrik(&self.nodes, locals, worlds, c, weight),
                IkKind::LookAt => solve_look_at(&self.nodes, locals, worlds, c, weight),
            }
        }
    }

    fn eval_worlds_with_ik(
        &self,
        clip: Option<usize>,
        time: f32,
        looping: bool,
        constraints: &[ResolvedIk],
    ) -> Vec<Mat4d> {
        let mut locals = self.eval_locals(clip, time, looping);
        let mut worlds = vec![ONE_D; self.nodes.len()];
        recompute_worlds_from(&self.nodes, &locals, &mut worlds, 0);
        self.apply_ik_to_locals(&mut locals, &mut worlds, constraints);
        worlds
    }
}

// ---------------------------------------------------------------------------
// Double-precision linear algebra & quaternion helpers (NaN-safe)
// ---------------------------------------------------------------------------

type V3 = [f64; 3];
type Q4 = [f64; 4]; // [x, y, z, w]

const Q_ID: Q4 = [0.0, 0.0, 0.0, 1.0];

#[inline]
fn to_v3(v: Vec3) -> V3 {
    [f64::from(v[0]), f64::from(v[1]), f64::from(v[2])]
}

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

#[inline]
fn mat3_mul_v(m: &Mat4d, v: V3) -> V3 {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

/// Deterministic unit vector perpendicular to unit vector `u`.
fn any_perp(u: V3) -> V3 {
    let hint = if u[1].abs() < 0.9 {
        [0.0, -1.0, 0.0]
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

fn q_from_axis_angle(axis: V3, radians: f64) -> Q4 {
    let Some(a) = v_norm(axis) else {
        return Q_ID;
    };
    if !radians.is_finite() {
        return Q_ID;
    }
    let (s, c) = (0.5 * radians).sin_cos();
    q_norm([a[0] * s, a[1] * s, a[2] * s, c])
}

/// Shortest-arc unit quaternion mapping unit vector `from` to unit vector `to`.
fn q_from_two_vecs(from: V3, to: V3, fallback_hint: Option<V3>) -> Q4 {
    let (Some(u), Some(v)) = (v_norm(from), v_norm(to)) else {
        return Q_ID;
    };
    let d = v_dot(u, v).clamp(-1.0, 1.0);
    if d > 1.0 - 1e-12 {
        return Q_ID;
    }
    if d < -1.0 + 1e-12 {
        let axis = fallback_hint
            .and_then(|h| v_norm(v_sub(h, v_scale(u, v_dot(h, u)))))
            .unwrap_or_else(|| any_perp(u));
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

fn q_to_mat3(q: Q4) -> [[f64; 3]; 3] {
    let [x, y, z, w] = q_norm(q);
    let (xx, yy, zz) = (x * x, y * y, z * z);
    let (xy, xz, yz) = (x * y, x * z, y * z);
    let (wx, wy, wz) = (w * x, w * y, w * z);
    // Column-major 3x3
    [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy)],
        [2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx)],
        [2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy)],
    ]
}

fn mat3_to_q(m: &[[f64; 3]; 3]) -> Q4 {
    // Column-major m[col][row]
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

fn mul3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|col| {
        std::array::from_fn(|row| a[0][row] * b[col][0] + a[1][row] * b[col][1] + a[2][row] * b[col][2])
    })
}

fn inv3(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c0 = v_cross(m[1], m[2]);
    let c1 = v_cross(m[2], m[0]);
    let c2 = v_cross(m[0], m[1]);
    let det = v_dot(m[0], c0);
    if det.abs() < 1e-18 || !det.is_finite() {
        return None;
    }
    let inv_det = 1.0 / det;
    // Transpose of cofactor matrix, column-major:
    Some([
        [c0[0] * inv_det, c1[0] * inv_det, c2[0] * inv_det],
        [c0[1] * inv_det, c1[1] * inv_det, c2[1] * inv_det],
        [c0[2] * inv_det, c1[2] * inv_det, c2[2] * inv_det],
    ])
}

fn mat4_linear(m: &Mat4d) -> [[f64; 3]; 3] {
    [
        [m[0][0], m[0][1], m[0][2]],
        [m[1][0], m[1][1], m[1][2]],
        [m[2][0], m[2][1], m[2][2]],
    ]
}

fn set_mat4_linear(m: &mut Mat4d, lin: &[[f64; 3]; 3]) {
    for col in 0..3 {
        for row in 0..3 {
            m[col][row] = lin[col][row];
        }
    }
}

fn recompute_worlds_from(nodes: &[crate::BoneNode], locals: &[Mat4d], worlds: &mut [Mat4d], start: usize) {
    for i in start..nodes.len() {
        worlds[i] = match nodes[i].parent {
            Some(parent) => mul_d(&worlds[parent as usize], &locals[i]),
            None => locals[i],
        };
    }
}

/// Applies a world-space rotation `dq` around node `idx`'s current world origin, updating `locals[idx]`
/// and propagating `worlds` from `idx` forward. Preserves local translation and scale exactly.
fn apply_world_rotation(
    nodes: &[crate::BoneNode],
    locals: &mut [Mat4d],
    worlds: &mut [Mat4d],
    idx: usize,
    dq: Q4,
) {
    let r = q_to_mat3(dq);
    let w_lin = mat4_linear(&worlds[idx]);
    let new_w_lin = mul3(&r, &w_lin);
    let new_l_lin = match nodes[idx].parent {
        Some(p) => {
            let p_lin = mat4_linear(&worlds[p as usize]);
            if let Some(p_inv) = inv3(&p_lin) {
                mul3(&p_inv, &new_w_lin)
            } else {
                mat4_linear(&locals[idx])
            }
        }
        None => new_w_lin,
    };
    set_mat4_linear(&mut locals[idx], &new_l_lin);
    recompute_worlds_from(nodes, locals, worlds, idx);
}

/// Blends local rotations on `indices` from saved `fk_locals` toward current `locals` by `weight in (0, 1)`.
fn blend_chain_locals(
    nodes: &[crate::BoneNode],
    fk_locals: &[(usize, Mat4d)],
    locals: &mut [Mat4d],
    worlds: &mut [Mat4d],
    weight: f64,
) {
    if weight >= 1.0 - 1e-7 {
        return;
    }
    let mut min_idx = nodes.len();
    for &(idx, ref fk_l) in fk_locals {
        min_idx = min_idx.min(idx);
        let fk_lin = mat4_linear(fk_l);
        let ik_lin = mat4_linear(&locals[idx]);
        if let Some(fk_inv) = inv3(&fk_lin) {
            let delta = mul3(&ik_lin, &fk_inv);
            let dq = mat3_to_q(&delta);
            let dq_w = q_slerp(Q_ID, dq, weight);
            let blended = mul3(&q_to_mat3(dq_w), &fk_lin);
            locals[idx] = *fk_l;
            set_mat4_linear(&mut locals[idx], &blended);
        }
    }
    if min_idx < nodes.len() {
        recompute_worlds_from(nodes, locals, worlds, min_idx);
    }
}

// ---------------------------------------------------------------------------
// Solver 1: Analytic 2-Bone IK (Law of Cosines)
// ---------------------------------------------------------------------------

fn solve_two_bone(
    nodes: &[crate::BoneNode],
    locals: &mut [Mat4d],
    worlds: &mut [Mat4d],
    c: &ResolvedIk,
    weight: f64,
) {
    solve_two_bone_with_reach(
        nodes,
        locals,
        worlds,
        &c.chain,
        to_v3(c.target),
        c.pole.map(to_v3),
        weight,
        TWO_BONE_SOFT_REACH,
    );
}

pub(crate) fn solve_two_bone_with_reach(
    nodes: &[crate::BoneNode],
    locals: &mut [Mat4d],
    worlds: &mut [Mat4d],
    chain: &[u32],
    target: V3,
    pole: Option<V3>,
    weight: f64,
    reach: f64,
) {
    let [a, b, e] = chain else {
        return;
    };
    let (a, b, e) = (*a as usize, *b as usize, *e as usize);
    if a >= nodes.len() || b >= nodes.len() || e >= nodes.len() {
        return;
    }

    let pos_a = pos_of(&worlds[a]);
    let pos_b = pos_of(&worlds[b]);
    let pos_e = pos_of(&worlds[e]);

    let v_ab = v_sub(pos_b, pos_a);
    let v_be = v_sub(pos_e, pos_b);
    let l1 = v_len(v_ab);
    let l2 = v_len(v_be);
    if l1 < 1e-7 || l2 < 1e-7 || !l1.is_finite() || !l2.is_finite() {
        return;
    }

    let v_at = v_sub(target, pos_a);
    let d_raw = v_len(v_at);
    let min_reach = (l1 - l2).abs() + 1e-4 * (l1 + l2);
    let max_reach = (reach * (l1 + l2)).max(min_reach);
    let d = d_raw.clamp(min_reach, max_reach);

    let dir_ab = v_scale(v_ab, 1.0 / l1);
    let dir_at = if d_raw > 1e-9 {
        v_scale(v_at, 1.0 / d_raw)
    } else {
        dir_ab
    };
    let clamped_target = v_add(pos_a, v_scale(dir_at, d));

    // Law of Cosines for interior angle alpha at joint A.
    let cos_alpha = ((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)).clamp(-1.0, 1.0);
    let sin_alpha = (1.0 - cos_alpha * cos_alpha).max(0.0).sqrt();

    // Determine bend direction orthogonal to `dir_at`:
    // 1. Explicit pole vector if valid and not collinear with A -> T.
    // 2. Otherwise rotate the current FK bend plane smoothly to align with A -> T.
    // 3. Fallback to deterministic perpendicular axis if FK limb is straight.
    let pole_bend = pole.and_then(|p| {
        if !p.iter().all(|x| x.is_finite()) {
            return None;
        }
        let vp = v_sub(p, pos_a);
        let perp = v_sub(vp, v_scale(dir_at, v_dot(vp, dir_at)));
        v_norm(perp)
    });
    let bend_dir = pole_bend.unwrap_or_else(|| {
        let v_ae = v_sub(pos_e, pos_a);
        let fk_bend = if let Some(dir_ae) = v_norm(v_ae) {
            let perp_fk = v_sub(v_ab, v_scale(dir_ae, v_dot(v_ab, dir_ae)));
            if let Some(perp_u) = v_norm(perp_fk) {
                let q_align = q_from_two_vecs(dir_ae, dir_at, Some(perp_u));
                let rotated = q_rot(q_align, perp_u);
                v_norm(v_sub(rotated, v_scale(dir_at, v_dot(rotated, dir_at))))
            } else {
                None
            }
        } else {
            None
        };
        fk_bend.unwrap_or_else(|| any_perp(dir_at))
    });

    // Solved middle joint position B' in mesh local space.
    let new_b = v_add(
        v_add(pos_a, v_scale(dir_at, l1 * cos_alpha)),
        v_scale(bend_dir, l1 * sin_alpha),
    );
    let new_v_ab = v_sub(new_b, pos_a);

    let fk_snapshot = if weight < 1.0 - 1e-7 {
        vec![(a, locals[a]), (b, locals[b])]
    } else {
        Vec::new()
    };

    // 1. Swing grandparent `a` so `a -> b` reaches `new_b`.
    let q_a = q_from_two_vecs(v_ab, new_v_ab, Some(bend_dir));
    apply_world_rotation(nodes, locals, worlds, a, q_a);

    // 2. Swing parent `b` so `b -> e` reaches `clamped_target`.
    let cur_b = pos_of(&worlds[b]);
    let cur_e = pos_of(&worlds[e]);
    let q_b = q_from_two_vecs(v_sub(cur_e, cur_b), v_sub(clamped_target, cur_b), Some(bend_dir));
    apply_world_rotation(nodes, locals, worlds, b, q_b);

    if !fk_snapshot.is_empty() {
        blend_chain_locals(nodes, &fk_snapshot, locals, worlds, weight);
    }
}

// ---------------------------------------------------------------------------
// Solver 2: Multi-Bone FABRIK
// ---------------------------------------------------------------------------

fn solve_fabrik(
    nodes: &[crate::BoneNode],
    locals: &mut [Mat4d],
    worlds: &mut [Mat4d],
    c: &ResolvedIk,
    weight: f64,
) {
    let n = c.chain.len();
    if n < 2 || c.chain.iter().any(|&idx| idx as usize >= nodes.len()) {
        return;
    }

    let mut pts: Vec<V3> = c.chain.iter().map(|&idx| pos_of(&worlds[idx as usize])).collect();
    let seg_count = n - 1;
    let mut lengths = Vec::with_capacity(seg_count);
    let mut total_len = 0.0;
    for i in 0..seg_count {
        let l = v_len(v_sub(pts[i + 1], pts[i]));
        lengths.push(l);
        total_len += l;
    }
    if total_len < 1e-7 || !total_len.is_finite() {
        return;
    }

    let origin = pts[0];
    let target = to_v3(c.target);
    let to_target = v_sub(target, origin);
    let dist = v_len(to_target);
    let tol = f64::from(c.tolerance.max(1e-6));

    // Optional pole bend direction orthogonal to `origin -> target`.
    let axis = v_norm(to_target).unwrap_or_else(|| {
        v_norm(v_sub(pts[seg_count], origin)).unwrap_or([0.0, 0.0, 1.0])
    });
    let pole_dir = c.pole.and_then(|p| {
        if !p.iter().all(|x| x.is_finite()) {
            return None;
        }
        let vp = v_sub(to_v3(p), origin);
        v_norm(v_sub(vp, v_scale(axis, v_dot(vp, axis))))
    });

    if dist >= total_len * 0.9999 {
        // Target out of reach: stretch smoothly along `origin -> target`.
        pts[0] = origin;
        for i in 0..seg_count {
            pts[i + 1] = v_add(pts[i], v_scale(axis, lengths[i]));
        }
    } else {
        // Break exact collinear singularity if chain starts straight along `origin -> target`.
        let max_off = (1..seg_count)
            .map(|i| {
                let rel = v_sub(pts[i], origin);
                let perp = v_sub(rel, v_scale(axis, v_dot(rel, axis)));
                v_len(perp)
            })
            .fold(0.0_f64, f64::max);
        let nudge_dir = pole_dir.unwrap_or_else(|| any_perp(axis));
        if max_off < 1e-5 * total_len {
            for i in 1..seg_count {
                let frac = (i as f64 / seg_count as f64) * std::f64::consts::PI;
                pts[i] = v_add(pts[i], v_scale(nudge_dir, 0.02 * total_len * frac.sin()));
            }
        }

        for _ in 0..c.iterations {
            if v_len(v_sub(pts[seg_count], target)) <= tol {
                break;
            }
            // Optional gentle pole-plane bias on interior points (before backward+forward pass).
            if let Some(pdir) = pole_dir {
                for i in 1..seg_count {
                    let rel = v_sub(pts[i], origin);
                    let along = v_scale(axis, v_dot(rel, axis));
                    let radial = v_sub(rel, along);
                    let r = v_len(radial);
                    if r > 1e-7 {
                        let cur_dir = v_scale(radial, 1.0 / r);
                        let blended = v_norm(v_add(v_scale(cur_dir, 0.65), v_scale(pdir, 0.35)))
                            .unwrap_or(pdir);
                        pts[i] = v_add(v_add(origin, along), v_scale(blended, r));
                    } else {
                        pts[i] = v_add(pts[i], v_scale(pdir, 1e-3 * total_len));
                    }
                }
            }
            // Backward reaching (effector -> root).
            pts[seg_count] = target;
            for i in (0..seg_count).rev() {
                if lengths[i] < 1e-9 {
                    pts[i] = pts[i + 1];
                    continue;
                }
                let dir = v_norm(v_sub(pts[i], pts[i + 1])).unwrap_or(v_scale(axis, -1.0));
                pts[i] = v_add(pts[i + 1], v_scale(dir, lengths[i]));
            }
            // Forward reaching (root -> effector).
            pts[0] = origin;
            for i in 0..seg_count {
                if lengths[i] < 1e-9 {
                    pts[i + 1] = pts[i];
                    continue;
                }
                let dir = v_norm(v_sub(pts[i + 1], pts[i])).unwrap_or(axis);
                pts[i + 1] = v_add(pts[i], v_scale(dir, lengths[i]));
            }
        }
    }

    let fk_snapshot: Vec<(usize, Mat4d)> = if weight < 1.0 - 1e-7 {
        c.chain[..seg_count]
            .iter()
            .map(|&idx| (idx as usize, locals[idx as usize]))
            .collect()
    } else {
        Vec::new()
    };

    // Convert solved positions into clean bone rotations down the hierarchy.
    for i in 0..seg_count {
        if lengths[i] < 1e-7 {
            continue;
        }
        let cur_idx = c.chain[i] as usize;
        let child_idx = c.chain[i + 1] as usize;
        let cur_pos = pos_of(&worlds[cur_idx]);
        let child_pos = pos_of(&worlds[child_idx]);
        let cur_dir = v_sub(child_pos, cur_pos);
        let des_dir = v_sub(pts[i + 1], cur_pos);
        let dq = q_from_two_vecs(cur_dir, des_dir, pole_dir);
        apply_world_rotation(nodes, locals, worlds, cur_idx, dq);
    }

    if !fk_snapshot.is_empty() {
        blend_chain_locals(nodes, &fk_snapshot, locals, worlds, weight);
    }
}

// ---------------------------------------------------------------------------
// Solver 3: Look-At / Aim IK
// ---------------------------------------------------------------------------

fn solve_look_at(
    nodes: &[crate::BoneNode],
    locals: &mut [Mat4d],
    worlds: &mut [Mat4d],
    c: &ResolvedIk,
    weight: f64,
) {
    let Some(&bone_u32) = c.chain.first() else {
        return;
    };
    let idx = bone_u32 as usize;
    if idx >= nodes.len() {
        return;
    }

    let origin = pos_of(&worlds[idx]);
    let target = to_v3(c.target);
    let Some(desired_dir) = v_norm(v_sub(target, origin)) else {
        return;
    };

    let aim_local = v_norm(to_v3(c.aim_axis)).unwrap_or([0.0, -1.0, 0.0]);
    let Some(cur_dir) = v_norm(mat3_mul_v(&worlds[idx], aim_local)) else {
        return;
    };

    // Cone angle clamp relative to current FK aim direction.
    let cos_ang = v_dot(cur_dir, desired_dir).clamp(-1.0, 1.0);
    let ang = cos_ang.acos();
    let max_rad = f64::from(c.max_angle_deg).to_radians();
    let aim_dir = if ang > max_rad {
        if max_rad <= 1e-9 {
            cur_dir
        } else {
            let full_q = q_from_two_vecs(cur_dir, desired_dir, Some([0.0, 0.0, 1.0]));
            let clamped_q = q_slerp(Q_ID, full_q, max_rad / ang);
            v_norm(q_rot(clamped_q, cur_dir)).unwrap_or(cur_dir)
        }
    } else {
        desired_dir
    };

    let dq_swing = q_from_two_vecs(cur_dir, aim_dir, Some([0.0, 0.0, 1.0]));

    // Up-axis stabilization: keep the bone's local up aligned with world +Z `[0, 0, 1]`
    // (avoiding unnatural roll when aiming diagonally), unless aiming nearly straight up/down.
    let world_up = [0.0, 0.0, 1.0];
    let local_up = if v_dot(aim_local, world_up).abs() < 0.99 {
        v_norm(v_sub(world_up, v_scale(aim_local, v_dot(aim_local, world_up))))
            .unwrap_or([0.0, 0.0, 1.0])
    } else {
        [0.0, 1.0, 0.0]
    };

    let dq_full = if v_dot(aim_dir, world_up).abs() < 0.995 {
        if let Some(cur_up_world) = v_norm(mat3_mul_v(&worlds[idx], local_up)) {
            let swung_up = q_rot(dq_swing, cur_up_world);
            let cur_up_perp = v_norm(v_sub(swung_up, v_scale(aim_dir, v_dot(swung_up, aim_dir))));
            let target_up_perp = v_norm(v_sub(world_up, v_scale(aim_dir, v_dot(world_up, aim_dir))));
            if let (Some(u0), Some(u1)) = (cur_up_perp, target_up_perp) {
                let sin_twist = v_dot(v_cross(u0, u1), aim_dir);
                let cos_twist = v_dot(u0, u1).clamp(-1.0, 1.0);
                let twist_angle = sin_twist.atan2(cos_twist);
                let dq_twist = q_from_axis_angle(aim_dir, twist_angle);
                q_mul(dq_twist, dq_swing)
            } else {
                dq_swing
            }
        } else {
            dq_swing
        }
    } else {
        dq_swing
    };

    let dq = if weight < 1.0 - 1e-7 {
        q_slerp(Q_ID, dq_full, weight)
    } else {
        dq_full
    };
    apply_world_rotation(nodes, locals, worlds, idx, dq);
}
