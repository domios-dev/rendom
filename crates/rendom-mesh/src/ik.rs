//! Deterministic, NaN-safe runtime Inverse Kinematics (IK) solvers over [`Skeleton`]:
//! - Analytic 2-Bone IK (`IkKind::TwoBone`, Law of Cosines with pole vector & soft reach clamp)
//! - Multi-Bone FABRIK (`IkKind::Fabrik`, iterative Forward And Backward Reaching IK with optional pole bias)
//! - Look-At / Aim IK (`IkKind::LookAt`, axis aiming with world-up stabilization & cone angle clamp)
//!
//! All solvers run in `f64` internally in mesh/skeleton local engine axes (Z up, front -Y) and
//! return bit-identical FK results when `constraints` is empty or all weights are `<= 0.0`.

use crate::skin::{Mat4d, Skeleton, bone_to_mat4d, mat4d_to_bone, mul_d};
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
    pub fn apply_ik_to_locals(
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

    /// Evaluates per-node local and world transforms after FK and IK constraints.
    pub fn eval_locals_and_worlds_with_ik(
        &self,
        clip: Option<usize>,
        time: f32,
        looping: bool,
        constraints: &[ResolvedIk],
    ) -> (Vec<Mat4d>, Vec<Mat4d>) {
        let (mut locals, mut worlds) = self.mix(&crate::ClipSample::single(clip, time), looping);
        self.apply_ik_to_locals(&mut locals, &mut worlds, constraints);
        (locals, worlds)
    }

    /// Evaluates FK, applies pre-IK layer channels (such as trunk/clavicle reach help), solves IK,
    /// and applies post-IK layer channels (wrist and finger poses).
    ///
    /// When `layers` is empty this is bit-identical to [`Self::eval_locals_and_worlds_with_ik`].
    pub fn eval_locals_and_worlds_with_ik_and_layers(
        &self,
        clip: Option<usize>,
        time: f32,
        looping: bool,
        constraints: &[ResolvedIk],
        layers: &[(&crate::Clip, f32, f32)],
    ) -> (Vec<Mat4d>, Vec<Mat4d>) {
        self.mix_with_ik_and_layers(&crate::ClipSample::single(clip, time), looping, constraints, layers)
    }

    /// Mixes the base clips, then applies the authored IK and hold layers.
    pub fn mix_with_ik_and_layers(
        &self,
        clips: &[crate::ClipSample; 4],
        looping: bool,
        constraints: &[ResolvedIk],
        layers: &[(&crate::Clip, f32, f32)],
    ) -> (Vec<Mat4d>, Vec<Mat4d>) {
        let (mut locals, mut worlds) = self.mix(clips, looping);
        self.apply_ik_with_layers(&mut locals, &mut worlds, constraints, layers);
        (locals, worlds)
    }

    /// Applies the authored trunk, arm and wrist layers to a resolved base pose.
    pub fn apply_ik_with_layers(
        &self,
        locals: &mut [Mat4d],
        worlds: &mut [Mat4d],
        constraints: &[ResolvedIk],
        layers: &[(&crate::Clip, f32, f32)],
    ) {
        if layers.is_empty() {
            self.apply_ik_to_locals(locals, worlds, constraints);
            return;
        }

        // Identify nodes at or below any IK effector (hand + fingers), plus the forearm
        // immediately above the effector so baked longitudinal forearm pronation/supination twist
        // applies cleanly after 2-bone IK without moving the wrist target position.
        // Trunk/clavicle ancestors stay pre-IK so body reach help moves the shoulder before IK.
        let mut post_ik = vec![false; self.nodes.len()];
        for c in constraints {
            if let Some(&eff) = c.chain.last()
                && (eff as usize) < post_ik.len()
            {
                post_ik[eff as usize] = true;
            }
            if c.chain.len() >= 2 {
                let forearm = c.chain[c.chain.len() - 2] as usize;
                if forearm < post_ik.len() {
                    post_ik[forearm] = true;
                }
            }
        }
        for i in 0..self.nodes.len() {
            if !post_ik[i]
                && self.nodes[i].parent.is_some_and(|p| post_ik[p as usize])
            {
                post_ik[i] = true;
            }
        }

        for &(layer_clip, layer_t, w) in layers {
            self.apply_clip_layer_if(locals, worlds, layer_clip, layer_t, w, |n| {
                !post_ik.get(n as usize).copied().unwrap_or(false)
            });
        }
        self.apply_ik_to_locals(locals, worlds, constraints);
        for &(layer_clip, layer_t, w) in layers {
            self.apply_clip_layer_if(locals, worlds, layer_clip, layer_t, w, |n| {
                post_ik.get(n as usize).copied().unwrap_or(false)
            });
        }
    }

    /// Sets an effector orientation after positional IK, preserving the pivot of that joint.
    /// The rotation is in the rig's model axes.
    pub fn orient_effector(
        &self, locals: &mut [Mat4d], worlds: &mut [Mat4d], node: usize, target: Turn, weight: f32,
    ) {
        if node >= self.nodes.len() || !weight.is_finite() || weight <= 0.0 {
            return;
        }
        let current = crate::skin::decompose_mat4d(&worlds[node]).1.map(f64::from);
        let inverse = [-current[0], -current[1], -current[2], current[3]];
        let delta = q_mul(target.map(f64::from), inverse);
        apply_world_rotation(
            &self.nodes, locals, worlds, node,
            q_slerp(Q_ID, delta, f64::from(weight.min(1.0))),
        );
    }

    /// Converts solved node world transforms into joint skinning matrices.
    pub fn worlds_to_skin_bones(&self, worlds: &[Mat4d]) -> Vec<crate::BoneMatrix> {
        self.joints
            .iter()
            .map(|joint| {
                let inv = bone_to_mat4d(&joint.inverse_bind);
                mat4d_to_bone(&mul_d(&worlds[joint.node as usize], &inv))
            })
            .collect()
    }

    /// Resolves an arm chain (`[upper_arm, forearm, hand]`) plus optional clavicle and chest
    /// for a two-rig hand-holding link.
    pub fn resolve_hand_link(&self, bone: &str) -> Result<HandLinkChain, Error> {
        let hand = self.find_bone_node(bone)?;
        let forearm = self.nodes[hand as usize].parent.ok_or_else(|| {
            Error::new(
                Failure::Refused,
                "ik.short_chain",
                format!("hand link bone \"{bone}\" requires at least 2 ancestors (upper_arm -> forearm -> hand)"),
                "choose a hand or wrist bone at the end of a two-bone limb",
            )
        })?;
        let upper_arm = self.nodes[forearm as usize].parent.ok_or_else(|| {
            Error::new(
                Failure::Refused,
                "ik.short_chain",
                format!("hand link bone \"{bone}\" requires at least 2 ancestors (upper_arm -> forearm -> hand)"),
                "choose a hand or wrist bone at the end of a two-bone limb",
            )
        })?;
        let above_upper = self.nodes[upper_arm as usize].parent;
        let (clavicle, chest) = match above_upper {
            Some(p) => {
                let pname = self.nodes[p as usize].name.to_ascii_lowercase();
                if pname.contains("clav") || pname.contains("shoulder") || pname.contains("collar") {
                    (Some(p), self.nodes[p as usize].parent)
                } else {
                    (None, Some(p))
                }
            }
            None => (None, None),
        };
        Ok(HandLinkChain {
            arm: [upper_arm, forearm, hand],
            clavicle,
            chest,
        })
    }

    fn eval_worlds_with_ik(
        &self,
        clip: Option<usize>,
        time: f32,
        looping: bool,
        constraints: &[ResolvedIk],
    ) -> Vec<Mat4d> {
        self.eval_locals_and_worlds_with_ik(clip, time, looping, constraints)
            .1
    }
}

/// Resolved bone indices for one side of a two-rig hand-holding link.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HandLinkChain {
    /// `[upper_arm, forearm, hand]` node indices.
    pub arm: [u32; 3],
    /// Optional clavicle/shoulder node above `upper_arm`.
    pub clavicle: Option<u32>,
    /// Optional chest/torso node above the shoulder.
    pub chest: Option<u32>,
}

/// Placement of a skinned mesh instance in world space (matching `world_to_mesh_point`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RigTransform {
    pub actor_middle: Vec3,
    pub actor_turn: Turn,
    pub actor_size: Vec3,
    pub mesh_middle: Vec3,
    pub mesh_size: Vec3,
}

impl RigTransform {
    pub fn to_world(&self, mesh_pt: V3) -> V3 {
        let p = mesh_to_world_point(
            [mesh_pt[0] as f32, mesh_pt[1] as f32, mesh_pt[2] as f32],
            self.actor_middle,
            self.actor_turn,
            self.actor_size,
            self.mesh_middle,
            self.mesh_size,
        );
        to_v3(p)
    }

    pub fn to_mesh(&self, world_pt: V3) -> V3 {
        let p = world_to_mesh_point(
            [world_pt[0] as f32, world_pt[1] as f32, world_pt[2] as f32],
            self.actor_middle,
            self.actor_turn,
            self.actor_size,
            self.mesh_middle,
            self.mesh_size,
        );
        to_v3(p)
    }

    fn world_dir_to_mesh(&self, dir_w: V3) -> V3 {
        let o = self.to_mesh([0.0, 0.0, 0.0]);
        let d = self.to_mesh(dir_w);
        v_norm(v_sub(d, o)).unwrap_or(dir_w)
    }
}

/// Parameters controlling a two-rig hand-holding solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HandLinkParams {
    /// Blend weight in `0..=1`. Values `<= 0` leave both rigs bit-identical.
    pub weight: f32,
    /// Meeting point bias (`0` = A leads, `0.5` = midpoint, `1` = B leads).
    pub bias: f32,
    /// Shoulder/clavicle pull share in `0..=1`.
    pub pull: f32,
}

impl Default for HandLinkParams {
    fn default() -> Self {
        Self {
            weight: 1.0,
            bias: 0.5,
            pull: 0.75,
        }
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

// ---------------------------------------------------------------------------
// Solver 4: Two-Rig Hand-Holding Constraint (with shoulder pull)
// ---------------------------------------------------------------------------

fn clamp_point_to_two_balls(mut p: V3, ca: V3, ra: f64, cb: V3, rb: f64) -> V3 {
    let ab = v_sub(cb, ca);
    let d = v_len(ab);
    if d > ra + rb && d > 1e-9 {
        let frac = ra / (ra + rb).max(1e-9);
        return v_add(ca, v_scale(ab, frac));
    }
    for _ in 0..4 {
        let va = v_sub(p, ca);
        let da = v_len(va);
        if da > ra && da > 1e-9 {
            p = v_add(ca, v_scale(va, ra / da));
        }
        let vb = v_sub(p, cb);
        let db = v_len(vb);
        if db > rb && db > 1e-9 {
            p = v_add(cb, v_scale(vb, rb / db));
        }
    }
    p
}

fn rotate_bone_toward_world(
    nodes: &[crate::BoneNode],
    locals: &mut [Mat4d],
    worlds: &mut [Mat4d],
    xf: &RigTransform,
    bone: usize,
    child_ref: usize,
    target_w: V3,
    fraction: f64,
    max_rad: f64,
) {
    if fraction <= 1e-6 || max_rad <= 1e-6 {
        return;
    }
    let pivot_m = pos_of(&worlds[bone]);
    let child_m = pos_of(&worlds[child_ref]);
    let target_m = xf.to_mesh(target_w);
    let Some(cur_dir) = v_norm(v_sub(child_m, pivot_m)) else {
        return;
    };
    let Some(des_dir) = v_norm(v_sub(target_m, pivot_m)) else {
        return;
    };
    let cos_a = v_dot(cur_dir, des_dir).clamp(-1.0, 1.0);
    let ang = cos_a.acos();
    if ang < 1e-5 {
        return;
    }
    let step = (ang * fraction).min(max_rad);
    let q_full = q_from_two_vecs(cur_dir, des_dir, None);
    let dq = q_slerp(Q_ID, q_full, (step / ang).clamp(0.0, 1.0));
    apply_world_rotation(nodes, locals, worlds, bone, dq);
}

fn body_up_world(nodes: &[crate::BoneNode], worlds: &[Mat4d], xf: &RigTransform, chest: Option<u32>) -> V3 {
    if let Some(ch) = chest {
        if let Some(parent) = nodes[ch as usize].parent {
            let p0 = xf.to_world(pos_of(&worlds[parent as usize]));
            let p1 = xf.to_world(pos_of(&worlds[ch as usize]));
            if let Some(u) = v_norm(v_sub(p1, p0)) {
                return u;
            }
        }
    }
    [0.0, 0.0, 1.0]
}

fn hand_pole_world(
    shoulder_w: V3,
    elbow_w: V3,
    target_w: V3,
    chest_w: V3,
    up_w: V3,
) -> V3 {
    let chord = v_sub(target_w, shoulder_w);
    let chord_dir = v_norm(chord).unwrap_or(v_scale(up_w, -1.0));
    let down_w = v_scale(up_w, -1.0);
    // Outward horizontal direction from chest toward this shoulder (removing any upward component).
    let sh_rel = v_sub(shoulder_w, chest_w);
    let sh_horiz = v_sub(sh_rel, v_scale(up_w, v_dot(sh_rel, up_w)));
    let outward = v_norm(sh_horiz).unwrap_or([1.0, 0.0, 0.0]);
    // Natural hanging elbow bends downward and slightly outward, NEVER arching upward.
    let raw_hint = v_add(v_scale(down_w, 0.85), v_scale(outward, 0.28));
    let fk_vec = v_sub(elbow_w, shoulder_w);
    let fk_perp = v_sub(fk_vec, v_scale(chord_dir, v_dot(fk_vec, chord_dir)));
    let hint_perp = v_sub(raw_hint, v_scale(chord_dir, v_dot(raw_hint, chord_dir)));
    let mut chosen = match (v_norm(fk_perp), v_norm(hint_perp)) {
        (Some(fk_u), Some(h_u)) => {
            let fk_up = v_dot(fk_u, up_w);
            let fk_out = v_dot(fk_u, outward);
            // If FK elbow was lifted upward or folded inward across the chest, guide it smoothly downward/outward.
            let w_hint = if fk_up > 0.15 || fk_out < -0.20 { 0.85 } else { 0.25 };
            v_norm(v_add(v_scale(fk_u, 1.0 - w_hint), v_scale(h_u, w_hint))).unwrap_or(h_u)
        }
        (Some(fk_u), None) => fk_u,
        (None, Some(h_u)) => h_u,
        (None, None) => any_perp(chord_dir),
    };
    // Hard guard: never let the elbow pole point upward above the shoulder-to-hand line.
    let up_comp = v_dot(chosen, up_w);
    if up_comp > 0.05 {
        let clamped = v_sub(chosen, v_scale(up_w, up_comp - 0.05));
        let perp = v_sub(clamped, v_scale(chord_dir, v_dot(clamped, chord_dir)));
        if let Some(u) = v_norm(perp) {
            chosen = u;
        }
    }
    let mid = v_add(shoulder_w, v_scale(chord, 0.5));
    v_add(mid, v_scale(chosen, 0.45))
}

/// Couples two skinned rigs' hands together in world space, propagating pull through both shoulders.
/// Leaves both skeletons bit-identical when `params.weight <= 0.0`.
#[allow(clippy::too_many_arguments)]
pub fn solve_two_rig_hand_link_locals(
    skel_a: &Skeleton,
    locals_a: &mut [Mat4d],
    worlds_a: &mut [Mat4d],
    xf_a: &RigTransform,
    chain_a: HandLinkChain,
    skel_b: &Skeleton,
    locals_b: &mut [Mat4d],
    worlds_b: &mut [Mat4d],
    xf_b: &RigTransform,
    chain_b: HandLinkChain,
    params: HandLinkParams,
) {
    let weight = if params.weight.is_finite() {
        f64::from(params.weight.clamp(0.0, 1.0))
    } else {
        0.0
    };
    if weight <= 0.0 {
        return;
    }
    let bias = f64::from(params.bias.clamp(0.0, 1.0));
    let pull = f64::from(params.pull.clamp(0.0, 1.0));

    let [ua_a, fa_a, ha_a] = chain_a.arm.map(|i| i as usize);
    let [ua_b, fa_b, ha_b] = chain_b.arm.map(|i| i as usize);
    if ua_a >= skel_a.nodes.len()
        || fa_a >= skel_a.nodes.len()
        || ha_a >= skel_a.nodes.len()
        || ua_b >= skel_b.nodes.len()
        || fa_b >= skel_b.nodes.len()
        || ha_b >= skel_b.nodes.len()
    {
        return;
    }

    let snapshot = |chain: HandLinkChain, locals: &[Mat4d]| -> Vec<(usize, Mat4d)> {
        let mut s = Vec::with_capacity(5);
        if let Some(c) = chain.chest {
            s.push((c as usize, locals[c as usize]));
        }
        if let Some(cl) = chain.clavicle {
            s.push((cl as usize, locals[cl as usize]));
        }
        for b in chain.arm {
            s.push((b as usize, locals[b as usize]));
        }
        s
    };
    let fk_a = if weight < 1.0 - 1e-7 {
        snapshot(chain_a, locals_a)
    } else {
        Vec::new()
    };
    let fk_b = if weight < 1.0 - 1e-7 {
        snapshot(chain_b, locals_b)
    } else {
        Vec::new()
    };

    let sh_a = xf_a.to_world(pos_of(&worlds_a[ua_a]));
    let el_a = xf_a.to_world(pos_of(&worlds_a[fa_a]));
    let hd_a = xf_a.to_world(pos_of(&worlds_a[ha_a]));
    let ch_a = chain_a
        .chest
        .map_or(sh_a, |c| xf_a.to_world(pos_of(&worlds_a[c as usize])));
    let up_a = body_up_world(&skel_a.nodes, worlds_a, xf_a, chain_a.chest);

    let sh_b = xf_b.to_world(pos_of(&worlds_b[ua_b]));
    let el_b = xf_b.to_world(pos_of(&worlds_b[fa_b]));
    let hd_b = xf_b.to_world(pos_of(&worlds_b[ha_b]));
    let ch_b = chain_b
        .chest
        .map_or(sh_b, |c| xf_b.to_world(pos_of(&worlds_b[c as usize])));
    let up_b = body_up_world(&skel_b.nodes, worlds_b, xf_b, chain_b.chest);

    let len_a = v_len(v_sub(el_a, sh_a)) + v_len(v_sub(hd_a, el_a));
    let len_b = v_len(v_sub(el_b, sh_b)) + v_len(v_sub(hd_b, el_b));
    if len_a < 1e-5 || len_b < 1e-5 {
        return;
    }

    let dir_ab = v_norm(v_sub(sh_b, sh_a)).unwrap_or([1.0, 0.0, 0.0]);
    let dir_ba = v_scale(dir_ab, -1.0);
    let fk_gap = v_len(v_sub(hd_b, hd_a));

    // When the two FK hands are separated (e.g., one character turned away so her hand came in front),
    // guide the stray hand back to the corridor facing the partner at natural hip height.
    // When hands already meet cleanly in FK, keep their natural hanging height untouched.
    let smooth = |x: f64| {
        let t = x.clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let gap_need = smooth((fk_gap - 0.06) / 0.16);
    let down_a = v_scale(up_a, -1.0);
    let down_b = v_scale(up_b, -1.0);
    let corridor_a = v_add(v_add(sh_a, v_scale(dir_ab, 0.28 * len_a)), v_scale(down_a, 0.72 * len_a));
    let side_a = v_dot(v_sub(hd_a, ch_a), dir_ab);
    let fix_a = gap_need * smooth((0.06 * len_a - side_a) / (0.20 * len_a).max(1e-5));
    let cand_a = v_add(v_scale(hd_a, 1.0 - fix_a), v_scale(corridor_a, fix_a));

    let corridor_b = v_add(v_add(sh_b, v_scale(dir_ba, 0.28 * len_b)), v_scale(down_b, 0.72 * len_b));
    let side_b = v_dot(v_sub(hd_b, ch_b), dir_ba);
    let fix_b = gap_need * smooth((0.06 * len_b - side_b) / (0.20 * len_b).max(1e-5));
    let cand_b = v_add(v_scale(hd_b, 1.0 - fix_b), v_scale(corridor_b, fix_b));

    let mut meet = v_add(v_scale(cand_a, 1.0 - bias), v_scale(cand_b, bias));

    // Keep the meeting point clear of both torsos only if it actually penetrates a torso cylinder.
    if gap_need > 1e-4 {
        for (chest, up, arm_len, toward_partner) in [
            (ch_a, up_a, len_a, dir_ab),
            (ch_b, up_b, len_b, dir_ba),
        ] {
            let rel = v_sub(meet, chest);
            let rel_horiz = v_sub(rel, v_scale(up, v_dot(rel, up)));
            let tp_horiz = v_sub(toward_partner, v_scale(up, v_dot(toward_partner, up)));
            let push_dir = v_norm(tp_horiz).unwrap_or([1.0, 0.0, 0.0]);
            let min_clear = 0.16 * arm_len;
            let d_h = v_len(rel_horiz);
            let along = v_dot(rel_horiz, push_dir);
            if d_h < min_clear || along < 0.04 * arm_len {
                let need = gap_need * (min_clear - along).max(0.0);
                meet = v_add(meet, v_scale(push_dir, need));
            }
        }
    }

    meet = clamp_point_to_two_balls(meet, sh_a, 0.955 * len_a, sh_b, 0.955 * len_b);

    // Pull goes through both shoulders proportionally to actual pull/extension (no distortion when already hanging comfortably).
    if pull > 1e-4 {
        let ext_a = (v_len(v_sub(meet, sh_a)) / len_a).clamp(0.0, 1.2);
        let ext_b = (v_len(v_sub(meet, sh_b)) / len_b).clamp(0.0, 1.2);
        let shift_a = v_len(v_sub(meet, hd_a));
        let shift_b = v_len(v_sub(meet, hd_b));
        let active_a = smooth((ext_a - 0.72) / 0.25).max(smooth((shift_a - 0.06) / 0.22));
        let active_b = smooth((ext_b - 0.72) / 0.25).max(smooth((shift_b - 0.06) / 0.22));
        let active = active_a.max(active_b);

        if active > 1e-4 {
            if let Some(ch) = chain_a.chest {
                rotate_bone_toward_world(
                    &skel_a.nodes,
                    locals_a,
                    worlds_a,
                    xf_a,
                    ch as usize,
                    ua_a,
                    meet,
                    pull * active * 0.12,
                    (8.0_f64 * pull * active).to_radians(),
                );
            }
            if let Some(cl) = chain_a.clavicle {
                rotate_bone_toward_world(
                    &skel_a.nodes,
                    locals_a,
                    worlds_a,
                    xf_a,
                    cl as usize,
                    ua_a,
                    meet,
                    pull * active * 0.35,
                    (16.0_f64 * pull * active).to_radians(),
                );
            }
            if let Some(ch) = chain_b.chest {
                rotate_bone_toward_world(
                    &skel_b.nodes,
                    locals_b,
                    worlds_b,
                    xf_b,
                    ch as usize,
                    ua_b,
                    meet,
                    pull * active * 0.16,
                    (11.0_f64 * pull * active).to_radians(),
                );
            }
            if let Some(cl) = chain_b.clavicle {
                rotate_bone_toward_world(
                    &skel_b.nodes,
                    locals_b,
                    worlds_b,
                    xf_b,
                    cl as usize,
                    ua_b,
                    meet,
                    pull * active * 0.42,
                    (20.0_f64 * pull * active).to_radians(),
                );
            }
        }
    }

    let [target_a_w, target_b_w] = reach_link_hands(
        skel_a, locals_a, worlds_a, xf_a, chain_a,
        skel_b, locals_b, worlds_b, xf_b, chain_b,
        meet, len_a, len_b, up_a, up_b, dir_ab,
    );
    align_link_wrists(
        skel_a, locals_a, worlds_a, xf_a, chain_a,
        skel_b, locals_b, worlds_b, xf_b, chain_b,
        target_a_w, target_b_w,
    );

    if !fk_a.is_empty() {
        blend_chain_locals(&skel_a.nodes, &fk_a, locals_a, worlds_a, weight);
    }
    if !fk_b.is_empty() {
        blend_chain_locals(&skel_b.nodes, &fk_b, locals_b, worlds_b, weight);
    }
}

#[allow(clippy::too_many_arguments)]
fn reach_link_hands(
    skel_a: &Skeleton,
    locals_a: &mut [Mat4d],
    worlds_a: &mut [Mat4d],
    xf_a: &RigTransform,
    chain_a: HandLinkChain,
    skel_b: &Skeleton,
    locals_b: &mut [Mat4d],
    worlds_b: &mut [Mat4d],
    xf_b: &RigTransform,
    chain_b: HandLinkChain,
    meet: V3,
    len_a: f64,
    len_b: f64,
    up_a: V3,
    up_b: V3,
    dir_ab: V3,
) -> [V3; 2] {
    // Recompute shoulders after pull and clamp meeting point strictly inside both updated reach spheres.
    let [ua_a, fa_a, _] = chain_a.arm.map(|i| i as usize);
    let [ua_b, fa_b, _] = chain_b.arm.map(|i| i as usize);
    let sh_a2 = xf_a.to_world(pos_of(&worlds_a[ua_a]));
    let el_a2 = xf_a.to_world(pos_of(&worlds_a[fa_a]));
    let ch_a2 = chain_a
        .chest
        .map_or(sh_a2, |c| xf_a.to_world(pos_of(&worlds_a[c as usize])));
    let sh_b2 = xf_b.to_world(pos_of(&worlds_b[ua_b]));
    let el_b2 = xf_b.to_world(pos_of(&worlds_b[fa_b]));
    let ch_b2 = chain_b
        .chest
        .map_or(sh_b2, |c| xf_b.to_world(pos_of(&worlds_b[c as usize])));

    let meet = clamp_point_to_two_balls(meet, sh_a2, 0.965 * len_a, sh_b2, 0.965 * len_b);
    let grip_axis = v_norm(v_sub(sh_b2, sh_a2)).unwrap_or(dir_ab);
    // Offset by half-palm thickness (1 cm) so palms press cleanly together instead of wrists overlapping.
    let palm_half = v_scale(grip_axis, 0.010);
    let target_a_w = v_sub(meet, palm_half);
    let target_b_w = v_add(meet, palm_half);

    let pole_a_w = hand_pole_world(sh_a2, el_a2, target_a_w, ch_a2, up_a);
    let pole_b_w = hand_pole_world(sh_b2, el_b2, target_b_w, ch_b2, up_b);

    solve_two_bone_with_reach(
        &skel_a.nodes,
        locals_a,
        worlds_a,
        &chain_a.arm,
        xf_a.to_mesh(target_a_w),
        Some(xf_a.to_mesh(pole_a_w)),
        1.0,
        0.995,
    );
    solve_two_bone_with_reach(
        &skel_b.nodes,
        locals_b,
        worlds_b,
        &chain_b.arm,
        xf_b.to_mesh(target_b_w),
        Some(xf_b.to_mesh(pole_b_w)),
        1.0,
        0.995,
    );

    [target_a_w, target_b_w]
}

#[allow(clippy::too_many_arguments)]
fn align_link_wrists(
    skel_a: &Skeleton,
    locals_a: &mut [Mat4d],
    worlds_a: &mut [Mat4d],
    xf_a: &RigTransform,
    chain_a: HandLinkChain,
    skel_b: &Skeleton,
    locals_b: &mut [Mat4d],
    worlds_b: &mut [Mat4d],
    xf_b: &RigTransform,
    chain_b: HandLinkChain,
    target_a_w: V3,
    target_b_w: V3,
) {
    // Align each hand along its forearm-to-grip axis so palms meet naturally without wrist overlap.
    let [_, fa_a, ha_a] = chain_a.arm.map(|i| i as usize);
    let [_, fa_b, ha_b] = chain_b.arm.map(|i| i as usize);
    for (nodes, locals, worlds, xf, fa, ha, toward_w) in [
        (&skel_a.nodes, &mut *locals_a, &mut *worlds_a, xf_a, fa_a, ha_a, target_b_w),
        (&skel_b.nodes, &mut *locals_b, &mut *worlds_b, xf_b, fa_b, ha_b, target_a_w),
    ] {
        // Use a child finger node if present, else local -Z axis, as the hand's forward direction.
        let child_dir_m = nodes
            .iter()
            .enumerate()
            .find(|(_, n)| n.parent == Some(ha as u32))
            .and_then(|(ci, _)| v_norm(v_sub(pos_of(&worlds[ci]), pos_of(&worlds[ha]))));
        if let Some(cur_h) = child_dir_m {
            let forearm_axis_m = v_norm(v_sub(pos_of(&worlds[ha]), pos_of(&worlds[fa])));
            let grip_dir_m = xf.world_dir_to_mesh(v_sub(toward_w, xf.to_world(pos_of(&worlds[ha]))));
            let des = match forearm_axis_m {
                Some(fa_u) => v_norm(v_add(v_scale(fa_u, 0.7), v_scale(grip_dir_m, 0.3))).unwrap_or(fa_u),
                None => grip_dir_m,
            };
            let dq = q_from_two_vecs(cur_h, des, None);
            apply_world_rotation(nodes, locals, worlds, ha, q_slerp(Q_ID, dq, 0.85));
        }
    }
}
