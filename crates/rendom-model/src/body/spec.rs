//! General vertebrate skeleton-and-volume specification (`*.body.json`).
//!
//! A single text file describes an animal's skeleton, bone capsules, muscle/fat
//! volumes, symmetry plane, optional rigid parts (eyes, whiskers), procedural
//! coat, and procedural motions. Works for cats, dogs, horses, birds, and other
//! vertebrates alike.

use rendom_core::math::{Vec3, dot};
use rendom_core::{Error, Failure};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

fn default_true() -> bool {
    true
}
fn default_cell_m() -> f32 {
    0.0045
}
fn default_smooth_m() -> f32 {
    0.015
}
fn default_unit_vec3() -> Vec3 {
    [1.0, 1.0, 1.0]
}
fn default_aim() -> Vec3 {
    [0.0, -1.0, 0.0]
}
fn default_iris() -> [f32; 3] {
    [0.42, 0.62, 0.22]
}
fn default_pupil_slit() -> f32 {
    0.26
}
fn default_whisker_r0() -> f32 {
    0.00055
}
fn default_whisker_r1() -> f32 {
    0.00018
}
fn default_fur_strength() -> f32 {
    0.55
}
fn default_fur_scale() -> f32 {
    95.0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Symmetry {
    /// Mirror across `X = 0`: authored `+X` entries expand into `_L` (`+X`) and `_R` (`-X`).
    #[default]
    X,
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum VolumeKind {
    #[default]
    Ellipsoid,
    Capsule,
    Cone,
    RoundedBox,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BooleanMode {
    #[default]
    Add,
    Subtract,
    Intersect,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BodySpec {
    pub name: String,
    #[serde(default)]
    pub symmetry: Symmetry,
    #[serde(default = "default_cell_m")]
    pub cell_m: f32,
    /// Optional floor plane `Z = ground_z` trimming the bottom of paws cleanly.
    #[serde(default)]
    pub ground_z: Option<f32>,
    /// Smooth bevel radius (metres) where paws meet `ground_z`.
    #[serde(default)]
    pub ground_bevel_m: Option<f32>,
    /// Joint hierarchy (parents precede or reference any joint name).
    pub joints: Vec<JointSpec>,
    /// Muscle, fat, skull, ear, and negative carve volumes hung on bones.
    #[serde(default)]
    pub volumes: Vec<VolumeSpec>,
    /// Optional separate rigid anatomical parts (eyes, whiskers).
    #[serde(default)]
    pub eyes: Vec<EyeSpec>,
    #[serde(default)]
    pub whiskers: Vec<WhiskerSpec>,
    /// Procedural coat & fur normal settings.
    #[serde(default)]
    pub coat: Option<CoatSpec>,
    /// Procedural animation clips to generate from the skeleton.
    #[serde(default)]
    pub motions: Vec<MotionSpec>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JointSpec {
    pub name: String,
    #[serde(default)]
    pub parent: Option<String>,
    /// World-space rest position in engine axes (Z up, front -Y, left +X), metres.
    pub at: Vec3,
    /// Cross-section radius at this joint (metres). `0` means no implicit bone capsule.
    #[serde(default)]
    pub radius: f32,
    /// Optional override radius at the parent end of this bone segment.
    #[serde(default)]
    pub parent_radius: Option<f32>,
    /// Optional cross-section width/height aspect `[sx, sy]` perpendicular to bone axis.
    #[serde(default)]
    pub aspect: Option<[f32; 2]>,
    /// Smooth union blend radius `k` (metres) when joining this bone capsule into the skin.
    #[serde(default)]
    pub smooth_m: Option<f32>,
    /// Relative retopology edge length near this joint (`< 1.0` = denser, e.g. 0.45 for face/paws).
    #[serde(default)]
    pub density: Option<f32>,
    /// Whether to emit an implicit bone capsule from `parent` to `this` (default true when `radius > 0`).
    #[serde(default = "default_true")]
    pub capsule: bool,
    /// Smooth this bone segment along a Catmull-Rom spline through parent/child joints (eliminates corners on tails/spines/necks).
    #[serde(default)]
    pub spline: bool,
    /// Mirror across the symmetry plane (`_L` on `+X`, `_R` on `-X`).
    #[serde(default)]
    pub mirror: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VolumeSpec {
    pub name: String,
    /// Joint name (base name if `mirror: true` and joint is mirrored) that owns this volume.
    pub bone: String,
    #[serde(default)]
    pub kind: VolumeKind,
    #[serde(default)]
    pub mode: BooleanMode,
    /// World-space centre (or capsule start). Takes priority over `offset` if present.
    #[serde(default)]
    pub at: Option<Vec3>,
    /// Offset relative to `bone.at` when `at` is omitted.
    #[serde(default)]
    pub offset: Option<Vec3>,
    /// World-space endpoint for `capsule` / `cone`.
    #[serde(default)]
    pub to: Option<Vec3>,
    /// Offset relative to `bone.at` for `capsule` / `cone` endpoint.
    #[serde(default)]
    pub to_offset: Option<Vec3>,
    /// Half-extents `[rx, ry, rz]` for ellipsoid/rounded_box, or anisotropy scale for capsule.
    #[serde(default = "default_unit_vec3")]
    pub size: Vec3,
    /// Start radius for `capsule` / `cone`, or corner bevel for `rounded_box`.
    #[serde(default)]
    pub radius_a: Option<f32>,
    /// End radius for `capsule` / `cone`.
    #[serde(default)]
    pub radius_b: Option<f32>,
    /// Euler XYZ rotation in degrees (intrinsic X, then Y, then Z).
    #[serde(default)]
    pub rotate_deg: Vec3,
    /// Smooth boolean radius `k` in metres.
    #[serde(default = "default_smooth_m")]
    pub smooth_m: f32,
    /// Mirror across symmetry plane (`+X` -> `_L`, `-X` -> `_R`).
    #[serde(default)]
    pub mirror: bool,
    /// Only included when `enable_fur_tufts` is active (keeps clean clay free of fur puffs).
    #[serde(default)]
    pub fur_only: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EyeSpec {
    pub name: String,
    pub bone: String,
    pub at: Vec3,
    pub radius: f32,
    #[serde(default = "default_aim")]
    pub aim: Vec3,
    #[serde(default = "default_iris")]
    pub iris_colour: [f32; 3],
    #[serde(default = "default_pupil_slit")]
    pub pupil_slit: f32,
    #[serde(default)]
    pub mirror: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WhiskerSpec {
    pub name: String,
    pub bone: String,
    pub root: Vec3,
    pub tip: Vec3,
    #[serde(default)]
    pub droop: f32,
    #[serde(default = "default_whisker_r0")]
    pub radius_base: f32,
    #[serde(default = "default_whisker_r1")]
    pub radius_tip: f32,
    #[serde(default)]
    pub mirror: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoatSpec {
    #[serde(default)]
    pub pattern: CoatPattern,
    pub base_colour: [f32; 3],
    pub stripe_colour: [f32; 3],
    pub belly_colour: [f32; 3],
    pub nose_colour: [f32; 3],
    pub inner_ear_colour: [f32; 3],
    #[serde(default = "default_fur_strength")]
    pub fur_strength: f32,
    #[serde(default = "default_fur_scale")]
    pub fur_scale: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CoatPattern {
    #[default]
    MackerelTabby,
    ClassicTabby,
    Spotted,
    Solid,
}

/// General gait timing table traced from a reference video ("gait from a video").
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GaitTable {
    /// Full stride cycle duration in seconds.
    pub cycle_s: f32,
    /// Optional override stride length per cycle in metres.
    #[serde(default)]
    pub stride_m: Option<f32>,
    /// Optional override paw lift height during swing in metres.
    #[serde(default)]
    pub step_height_m: Option<f32>,
    /// Optional provenance note (e.g., reference video & traced frames).
    #[serde(default)]
    pub source: Option<String>,
    /// Per-limb traced touchdown phase (`0..1`) and ground duty fraction (`0..1`).
    pub limbs: Vec<LimbGait>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LimbGait {
    /// Paw joint name (`paw_B_L`, `paw_B_R`, `paw_F_L`, `paw_F_R`).
    pub paw: String,
    /// Normalized touchdown phase within `[0, 1)`.
    pub touchdown: f32,
    /// Fraction of the stride cycle spent planted on the ground (`0.2..0.95`).
    pub duty: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MotionSpec {
    pub name: String,
    pub kind: MotionKind,
    #[serde(default)]
    pub duration_s: Option<f32>,
    #[serde(default)]
    pub stride_m: Option<f32>,
    #[serde(default)]
    pub step_height_m: Option<f32>,
    /// Optional gait timing table traced from a reference video.
    #[serde(default)]
    pub gait: Option<GaitTable>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MotionKind {
    Sit,
    WalkInPlace,
    WalkForward,
    IdleBreath,
    BendTest,
}

/// Expanded, validated skeleton + volumes ready for SDF, remeshing, and skinning.
#[derive(Debug, Clone)]
pub struct ResolvedBody {
    pub name: String,
    pub cell_m: f32,
    pub ground_z: Option<f32>,
    pub ground_bevel_m: f32,
    /// Topologically sorted joints (parents always have index < children).
    pub joints: Vec<ResolvedJoint>,
    pub joint_index: HashMap<String, usize>,
    pub volumes: Vec<ResolvedVolume>,
    pub eyes: Vec<ResolvedEye>,
    pub whiskers: Vec<ResolvedWhisker>,
    pub coat: Option<CoatSpec>,
    pub motions: Vec<MotionSpec>,
}

#[derive(Debug, Clone)]
pub struct ResolvedJoint {
    pub name: String,
    pub parent: Option<usize>,
    pub at: Vec3,
    pub radius: f32,
    pub parent_radius: Option<f32>,
    pub aspect: [f32; 2],
    pub smooth_m: f32,
    pub density: f32,
    pub capsule: bool,
    pub spline: bool,
    /// `-1` for right (`_R`, `-X`), `+1` for left (`_L`, `+X`), `0` for midline.
    pub side: i8,
}

#[derive(Debug, Clone)]
pub struct ResolvedVolume {
    pub name: String,
    pub bone: usize,
    pub kind: VolumeKind,
    pub mode: BooleanMode,
    pub at: Vec3,
    pub to: Option<Vec3>,
    pub size: Vec3,
    pub radius_a: f32,
    pub radius_b: f32,
    pub rotate_deg: Vec3,
    pub smooth_m: f32,
    pub fur_only: bool,
    pub side: i8,
}

#[derive(Debug, Clone)]
pub struct ResolvedEye {
    pub name: String,
    pub bone: usize,
    pub at: Vec3,
    pub radius: f32,
    pub aim: Vec3,
    pub iris_colour: [f32; 3],
    pub pupil_slit: f32,
}

#[derive(Debug, Clone)]
pub struct ResolvedWhisker {
    pub name: String,
    pub bone: usize,
    pub root: Vec3,
    pub tip: Vec3,
    pub droop: f32,
    pub radius_base: f32,
    pub radius_tip: f32,
}

fn refused(msg: impl Into<String>, next: &str) -> Error {
    Error::new(Failure::Refused, "model.body", msg, next)
}

fn finite3(v: Vec3) -> bool {
    v.iter().all(|x| x.is_finite())
}

fn mirror_vec(v: Vec3) -> Vec3 {
    [-v[0], v[1], v[2]]
}

fn mirror_rot_x(r: Vec3) -> Vec3 {
    // Reflection across X = 0 preserves pitch (X rot) and negates roll (Y) and yaw (Z).
    [r[0], -r[1], -r[2]]
}

impl BodySpec {
    /// Validate and expand symmetry (`mirror: true`) into a topologically ordered [`ResolvedBody`].
    pub fn resolve(&self) -> Result<ResolvedBody, Error> {
        if self.name.trim().is_empty() {
            return Err(refused("body spec needs a non-empty name", "set \"name\" in the body JSON"));
        }
        if !self.cell_m.is_finite() || self.cell_m <= 0.0005 || self.cell_m > 0.5 {
            return Err(refused(
                format!("cell_m {} is out of range (0.0005..=0.5 m)", self.cell_m),
                "set cell_m around 0.003 to 0.01 m",
            ));
        }
        if self.joints.is_empty() {
            return Err(refused("body spec has no joints", "define at least one root joint"));
        }

        // First record which base joint names are mirrored so child/volume refs resolve cleanly.
        let mut mirrored_joints = HashSet::new();
        for j in &self.joints {
            if j.mirror && self.symmetry == Symmetry::X {
                mirrored_joints.insert(j.name.clone());
            }
        }

        struct RawJoint {
            name: String,
            parent: Option<String>,
            at: Vec3,
            radius: f32,
            parent_radius: Option<f32>,
            aspect: [f32; 2],
            smooth_m: f32,
            density: f32,
            capsule: bool,
            spline: bool,
            side: i8,
        }

        let mut raw = Vec::new();
        let mut seen = HashSet::new();
        for j in &self.joints {
            if j.name.trim().is_empty() {
                return Err(refused("joint has empty name", "give every joint a unique name"));
            }
            if !finite3(j.at) || !j.radius.is_finite() || j.radius < 0.0 {
                return Err(refused(
                    format!("joint \"{}\" has invalid position or radius", j.name),
                    "use finite metre coordinates and non-negative radius",
                ));
            }
            let aspect = j.aspect.unwrap_or([1.0, 1.0]);
            if !aspect[0].is_finite() || !aspect[1].is_finite() || aspect[0] <= 0.1 || aspect[1] <= 0.1 {
                return Err(refused(
                    format!("joint \"{}\" has invalid aspect {:?}", j.name, aspect),
                    "use positive aspect ratios (e.g. [0.85, 1.15])",
                ));
            }
            let smooth = j.smooth_m.unwrap_or(0.014).max(0.0);
            let density = j.density.unwrap_or(1.0).clamp(0.25, 2.5);
            if j.mirror && self.symmetry == Symmetry::X {
                for (suffix, sign) in [("_L", 1i8), ("_R", -1i8)] {
                    let name = format!("{}{}", j.name, suffix);
                    if !seen.insert(name.clone()) {
                        return Err(refused(
                            format!("duplicate joint name \"{name}\""),
                            "keep every joint name unique",
                        ));
                    }
                    let parent = j.parent.as_ref().map(|p| {
                        if mirrored_joints.contains(p) {
                            format!("{p}{suffix}")
                        } else {
                            p.clone()
                        }
                    });
                    let at = if sign > 0 { j.at } else { mirror_vec(j.at) };
                    raw.push(RawJoint {
                        name,
                        parent,
                        at,
                        radius: j.radius,
                        parent_radius: j.parent_radius,
                        aspect,
                        smooth_m: smooth,
                        density,
                        capsule: j.capsule,
                        spline: j.spline,
                        side: sign,
                    });
                }
            } else {
                if !seen.insert(j.name.clone()) {
                    return Err(refused(
                        format!("duplicate joint name \"{}\"", j.name),
                        "keep every joint name unique",
                    ));
                }
                let side = if j.at[0] > 1e-4 {
                    1
                } else if j.at[0] < -1e-4 {
                    -1
                } else {
                    0
                };
                raw.push(RawJoint {
                    name: j.name.clone(),
                    parent: j.parent.clone(),
                    at: j.at,
                    radius: j.radius,
                    parent_radius: j.parent_radius,
                    aspect,
                    smooth_m: smooth,
                    density,
                    capsule: j.capsule,
                    spline: j.spline,
                    side,
                });
            }
        }

        // Topological sort so parents always precede children.
        let mut joints: Vec<ResolvedJoint> = Vec::with_capacity(raw.len());
        let mut joint_index: HashMap<String, usize> = HashMap::with_capacity(raw.len());
        let mut remaining: Vec<RawJoint> = raw;
        while !remaining.is_empty() {
            let mut progressed = false;
            let mut next_remaining = Vec::new();
            for item in remaining {
                match &item.parent {
                    None => {
                        let idx = joints.len();
                        joint_index.insert(item.name.clone(), idx);
                        joints.push(ResolvedJoint {
                            name: item.name,
                            parent: None,
                            at: item.at,
                            radius: item.radius,
                            parent_radius: item.parent_radius,
                            aspect: item.aspect,
                            smooth_m: item.smooth_m,
                            density: item.density,
                            capsule: item.capsule,
                            spline: item.spline,
                            side: item.side,
                        });
                        progressed = true;
                    }
                    Some(p) => {
                        if let Some(&pidx) = joint_index.get(p) {
                            let idx = joints.len();
                            joint_index.insert(item.name.clone(), idx);
                            joints.push(ResolvedJoint {
                                name: item.name,
                                parent: Some(pidx),
                                at: item.at,
                                radius: item.radius,
                                parent_radius: item.parent_radius,
                                aspect: item.aspect,
                                smooth_m: item.smooth_m,
                                density: item.density,
                                capsule: item.capsule,
                                spline: item.spline,
                                side: item.side,
                            });
                            progressed = true;
                        } else {
                            next_remaining.push(item);
                        }
                    }
                }
            }
            if !progressed {
                let bad: Vec<_> = next_remaining
                    .iter()
                    .map(|j| format!("{} -> {:?}", j.name, j.parent))
                    .collect();
                return Err(refused(
                    format!("cyclic or unknown joint parents: {}", bad.join(", ")),
                    "check joint parent names and ensure at least one root with parent: null",
                ));
            }
            remaining = next_remaining;
        }

        let lookup_bone = |base: &str, suffix: Option<&str>| -> Result<usize, Error> {
            if let Some(suf) = suffix {
                let suffixed = format!("{base}{suf}");
                if let Some(&i) = joint_index.get(&suffixed) {
                    return Ok(i);
                }
            }
            joint_index.get(base).copied().ok_or_else(|| {
                refused(
                    format!("unknown bone \"{base}\""),
                    "reference a joint declared in \"joints\"",
                )
            })
        };

        // Expand volumes.
        let mut volumes = Vec::new();
        for v in &self.volumes {
            if !finite3(v.size) || !finite3(v.rotate_deg) || !v.smooth_m.is_finite() || v.smooth_m < 0.0 {
                return Err(refused(
                    format!("volume \"{}\" has invalid size, rotation or smooth_m", v.name),
                    "use finite numbers and non-negative smooth_m",
                ));
            }
            let sides: &[(&str, i8)] = if v.mirror && self.symmetry == Symmetry::X {
                &[("_L", 1), ("_R", -1)]
            } else {
                &[("", 0)]
            };
            for &(suffix, sign) in sides {
                let bone = lookup_bone(&v.bone, (!suffix.is_empty()).then_some(suffix))?;
                let bone_at = joints[bone].at;
                let at = if let Some(abs_at) = v.at {
                    if sign < 0 { mirror_vec(abs_at) } else { abs_at }
                } else {
                    let off = v.offset.unwrap_or([0.0; 3]);
                    let off = if sign < 0 { mirror_vec(off) } else { off };
                    [bone_at[0] + off[0], bone_at[1] + off[1], bone_at[2] + off[2]]
                };
                let to = if let Some(abs_to) = v.to {
                    Some(if sign < 0 { mirror_vec(abs_to) } else { abs_to })
                } else {
                    v.to_offset.map(|off| {
                        let off = if sign < 0 { mirror_vec(off) } else { off };
                        [bone_at[0] + off[0], bone_at[1] + off[1], bone_at[2] + off[2]]
                    })
                };
                let rotate_deg = if sign < 0 {
                    mirror_rot_x(v.rotate_deg)
                } else {
                    v.rotate_deg
                };
                let side = if sign != 0 {
                    sign
                } else {
                    joints[bone].side
                };
                volumes.push(ResolvedVolume {
                    name: format!("{}{}", v.name, suffix),
                    bone,
                    kind: v.kind,
                    mode: v.mode,
                    at,
                    to,
                    size: v.size,
                    radius_a: v.radius_a.unwrap_or_else(|| v.size[0].min(v.size[1]).min(v.size[2])),
                    radius_b: v.radius_b.unwrap_or_else(|| v.radius_a.unwrap_or(v.size[0])),
                    rotate_deg,
                    smooth_m: v.smooth_m,
                    fur_only: v.fur_only,
                    side,
                });
            }
        }

        // Expand eyes.
        let mut eyes = Vec::new();
        for e in &self.eyes {
            if !finite3(e.at) || !e.radius.is_finite() || e.radius <= 0.0 {
                return Err(refused(
                    format!("eye \"{}\" has invalid position or radius", e.name),
                    "use finite position and positive radius",
                ));
            }
            let sides: &[(&str, i8)] = if e.mirror && self.symmetry == Symmetry::X {
                &[("_L", 1), ("_R", -1)]
            } else {
                &[("", 0)]
            };
            for &(suffix, sign) in sides {
                let bone = lookup_bone(&e.bone, (!suffix.is_empty()).then_some(suffix))?;
                let at = if sign < 0 { mirror_vec(e.at) } else { e.at };
                let aim = if sign < 0 { mirror_vec(e.aim) } else { e.aim };
                let aim_len = dot(aim, aim).sqrt();
                let aim = if aim_len > 1e-6 {
                    aim.map(|x| x / aim_len)
                } else {
                    [0.0, -1.0, 0.0]
                };
                eyes.push(ResolvedEye {
                    name: format!("{}{}", e.name, suffix),
                    bone,
                    at,
                    radius: e.radius,
                    aim,
                    iris_colour: e.iris_colour,
                    pupil_slit: e.pupil_slit.clamp(0.05, 0.9),
                });
            }
        }

        // Expand whiskers.
        let mut whiskers = Vec::new();
        for w in &self.whiskers {
            if !finite3(w.root) || !finite3(w.tip) {
                return Err(refused(
                    format!("whisker \"{}\" has non-finite endpoints", w.name),
                    "use finite metre coordinates",
                ));
            }
            let sides: &[(&str, i8)] = if w.mirror && self.symmetry == Symmetry::X {
                &[("_L", 1), ("_R", -1)]
            } else {
                &[("", 0)]
            };
            for &(suffix, sign) in sides {
                let bone = lookup_bone(&w.bone, (!suffix.is_empty()).then_some(suffix))?;
                whiskers.push(ResolvedWhisker {
                    name: format!("{}{}", w.name, suffix),
                    bone,
                    root: if sign < 0 { mirror_vec(w.root) } else { w.root },
                    tip: if sign < 0 { mirror_vec(w.tip) } else { w.tip },
                    droop: w.droop,
                    radius_base: w.radius_base.max(0.00015),
                    radius_tip: w.radius_tip.max(0.00008),
                });
            }
        }

        Ok(ResolvedBody {
            name: self.name.clone(),
            cell_m: self.cell_m,
            ground_z: self.ground_z,
            ground_bevel_m: self.ground_bevel_m.unwrap_or(0.003).max(0.0),
            joints,
            joint_index,
            volumes,
            eyes,
            whiskers,
            coat: self.coat.clone(),
            motions: self.motions.clone(),
        })
    }
}
