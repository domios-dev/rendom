//! Meshes of triangles from files: glTF, as `.glb` or as `.gltf` with its neighbours.
//!
//! [`Mesh::read`] gives everything in the axes of the engine: Z is up and the front looks to -Y, while the file has Y up
//! and its front at +Z. The unit stays that of the file; how large the thing is, the scene says. Nodes are unfolded, so
//! a place is a place. What the engine does not draw is not refused but listed in [`Mesh::ignored`]; what would leave a
//! hole in the picture is refused, with a code that begins with `mesh.`.
//!
//! No card, no scene: whoever has the bytes has everything.

mod cut;
mod file;
pub mod foliage;
pub mod ik;
pub mod meshlet;
mod picture;
pub mod retarget;
pub mod cloth;
pub mod hold;
pub mod rope;
mod skin;
mod walk;

pub use file::{Bytes, neighbours};
pub use foliage::{
    BentFoliage, BoneChainWind, BoneJointWind, BoneSocketWind, BonesWindMeta, BrushObstacle,
    FOLIAGE_SCHEMA, Foliage, FoliageSpecies, FoliageVoxel, GpuWindBranch, GpuWindCorner,
    ImpostorLod, MAX_BRANCH_DEPTH, MiddleLod, NO_BRANCH, PlantKind, StormDistortion, VoxelLod,
    WindBranch, WindCorner, WindRole, WindSample, bake_from_skeleton, carries_wind_map, eval_wind_pose,
    measure_storm_distortion,
};
pub use ik::{
    DEFAULT_FABRIK_ITERATIONS, DEFAULT_FABRIK_TOLERANCE, DEFAULT_LOOK_AT_AIM_AXIS, DEFAULT_LOOK_AT_MAX_ANGLE_DEG,
    HandLinkChain, HandLinkParams, IkConstraint, IkKind, ResolvedIk, RigTransform,
    mesh_to_world_point, nearest_bones, safe_mesh_size, solve_two_rig_hand_link_locals, world_to_mesh_point,
};
pub use meshlet::{
    ClusterBvhNode, ClusterGroupDesc, ClusterLodLevel, DrawIndexedIndirectCommand, MAX_MESHLET_TRIANGLES,
    MAX_MESHLET_VERTICES, MeshTransform, MeshletBuffers, MeshletConfig, MeshletDesc, MeshletHierarchy,
    MeshletSummary, MeshletVertex, PartMeshletRange, SelectOptions, SelectionResult, is_meshlet_backfacing,
    projected_pixel_error,
};
pub use picture::Picture;
pub use retarget::{
    CANONICAL_CHAINS, ChainMapping, ClipGait, FootContact, GaitLeg, GaitRig, DEFAULT_PLANT_HEIGHT, DEFAULT_PLANT_SPEED, HandIkConfig,
    HandIkMode, HandSolver, RETARGET_MAP_SCHEMA, RestOffset, RetargetErrorStats, RetargetGapFrame,
    RetargetHeightFit, RetargetIkConfig, RetargetIssue, RetargetLegMetrics, RetargetMap,
    RetargetMetrics, RetargetOverride, RetargetSession, RetargetSoleGap, RetargetSpeedChange,
    RetargetStanceMiss, RetargetVerdict, ToeBendLimit, audit_clip_motion, bake_clip_to_glb,
    matches_canonical_contract, max_bone_diff,
};
pub use skin::{
    BoneMatrix, BoneNode, Channel, Clip, ClipSample, IDENTITY_BONE, Interpolation, Joint, Skeleton, SkinMode, SkinWeight, Skinned,
    Track, bone_rotation, clip_time, frame_from_axes, invert_rigid, mul_bone,
};

use rendom_core::math::Vec3;
use rendom_core::{Digest, Error, Failure, Name, Tick};
use std::collections::BTreeSet;
use std::path::Path;

/// A mesh with all its parts.
#[derive(Debug, Clone, PartialEq)]
pub struct Mesh {
    pub corners: Vec<Corner>,
    /// Three numbers of corners each, part by part.
    pub triangles: Vec<[u32; 3]>,
    pub parts: Vec<Part>,
    pub materials: Vec<Material>,
    /// As the file has them, decoded. Materials name them by number.
    pub pictures: Vec<Picture>,
    /// The lowest and the highest place of all triangles.
    pub bounds: [Vec3; 2],
    /// A form that changes with time: one mesh of the file for each moment, in the order of time. Empty: one for ever.
    pub moments: Vec<Moment>,
    /// Baked `pattern_point` from `_RENDOM_PATTERN`, one for each corner when present; empty otherwise.
    pub patterns: Vec<Vec3>,
    /// Skeleton, per-corner weights, bind-pose geometry, and animations when the file has a skin.
    pub skeleton: Option<Skeleton>,
    /// Plant wind map, branch hierarchy, and optional middle/far LODs when the file carries foliage data.
    pub foliage: Option<Foliage>,
    /// What is in the file and not in the picture, each in one line for people.
    pub ignored: Vec<String>,
}

/// A corner of triangles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Corner {
    pub place: Vec3,
    /// Of length 1. A mesh without normals gets those of its triangles, so it looks faceted.
    pub normal: Vec3,
    /// Place in the pictures: (0, 0) is the upper left corner. Zero without any.
    pub uv: [f32; 2],
    /// Multiplies the colour of the material: linear light, and how much is there. White without any.
    pub colour: [f32; 4],
}

/// The triangles that stand there from a tick on, until the next moment; before the first one they stand there, too.
///
/// The file says so with one node and mesh for each moment, and in `asset.extras`
/// `{"rendom": {"ticks": [0, 2000], "box": [[x, y, z], [x, y, z]]}}`: ticks from the start of the film, and the box
/// around all moments in our axes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Moment {
    pub tick: Tick,
    pub first: u32,
    pub count: u32,
}

impl Default for Corner {
    fn default() -> Self {
        Self { place: [0.0; 3], normal: [0.0; 3], uv: [0.0; 2], colour: [1.0; 4] }
    }
}

/// Triangles that belong together: those of one node with one material.
#[derive(Debug, Clone, PartialEq)]
pub struct Part {
    /// Name of the node; without one that of its mesh, or `part_7`.
    pub node: String,
    /// Number in [`Mesh::materials`].
    pub material: u32,
    /// The first of its triangles, and how many.
    pub first: u32,
    pub count: u32,
    /// Its picture cuts an edge through each of these triangles, so whoever meets one has to ask the picture. Those that
    /// are wholly there are a part by themselves, with the same names. Such parts stand behind the others of a moment.
    pub cut: bool,
}

/// The colours of the file.
#[derive(Debug, Clone, PartialEq)]
pub struct Material {
    pub name: String,
    /// Linear light, and how much is there.
    pub colour: [f32; 4],
    pub rough: f32,
    pub metal: f32,
    /// Light it gives by itself, linear.
    pub glow: Vec3,
    /// Multiplies `colour`; its numbers are those of a screen (sRGB).
    pub colour_picture: Option<Paint>,
    /// Green multiplies `rough`, blue `metal`.
    pub rough_picture: Option<Paint>,
    /// Multiplies `glow`; sRGB.
    pub glow_picture: Option<Paint>,
    /// Tangent-space normal, with glTF's scale applied to its X and Y.
    pub normal_picture: Option<(Paint, f32)>,
    /// Ambient occlusion, with its glTF strength. Scene lighting traces its own occlusion.
    pub occlusion_picture: Option<(Paint, f32)>,
    /// Optional screen-projected overpaint layer (sRGB RGB + cover alpha; alpha 0 keeps the base material untouched).
    pub paint_picture: Option<Paint>,
    /// Where less than this is there, there is nothing: leaves cut out of a card. `None`: it is solid.
    pub cut: Option<f32>,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            name: String::new(),
            colour: [1.0; 4],
            rough: 1.0,
            metal: 0.0,
            glow: [0.0; 3],
            colour_picture: None,
            rough_picture: None,
            glow_picture: None,
            normal_picture: None,
            occlusion_picture: None,
            paint_picture: None,
            cut: None,
        }
    }
}

/// A picture on a material.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Paint {
    /// Number in [`Mesh::pictures`].
    pub picture: u32,
    /// What happens beyond its sides, along u and v.
    pub beyond: [Beyond; 2],
}

/// How a picture goes on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Beyond {
    #[default]
    Repeat,
    Mirror,
    /// Its last row goes on for ever.
    Hold,
}

impl Mesh {
    /// Reads a file and, for `.gltf`, what lies beside it.
    pub fn read(path: &Path) -> Result<Self, Error> {
        Self::of(&Bytes::read(path)?)
    }

    /// The same from bytes that were read already.
    pub fn of(bytes: &Bytes) -> Result<Self, Error> {
        Self::read_moments(bytes, None)
    }

    /// Reads a mesh from `bytes`, optionally decoding only the baked moment nodes needed for `ticks`.
    ///
    /// When `ticks` is `Some(needed)` on a multi-frame mesh (`asset.extras.rendom.ticks` present),
    /// selects for each tick `t` the last moment with `moment.tick <= t` (or moment `0` if
    /// `t < moments[0].tick`; an empty slice selects moment `0`), decodes only those moment nodes,
    /// and preserves the full-sequence `bounds`. Single-moment / static / skeletal meshes ignore `ticks`.
    pub fn read_moments(bytes: &Bytes, ticks: Option<&[Tick]>) -> Result<Self, Error> {
        let all = file::parse(bytes)?;
        let selected = ticks.filter(|_| !all.ticks.is_empty()).map(|needed| {
            let mut indices = BTreeSet::new();
            if needed.is_empty() {
                indices.insert(0);
            } else {
                for &tick in needed {
                    let idx = all.ticks.partition_point(|&m| m <= tick.0).saturating_sub(1);
                    indices.insert(idx);
                }
            }
            indices
        });
        walk::mesh(bytes, &all, selected.as_ref())
    }

    /// Reads only the full list of baked moment ticks from `asset.extras.rendom.ticks` without decoding buffers.
    pub fn file_ticks(bytes: &Bytes) -> Result<Vec<Tick>, Error> {
        file::ticks(bytes)
    }

    /// The first ticks of its moments; empty when its form never changes.
    pub fn ticks(&self) -> Vec<Tick> {
        self.moments.iter().map(|moment| moment.tick).collect()
    }

    /// For each moment, or for the one form: its first triangle, how many there are, and how many of them are solid.
    pub fn forms(&self) -> Vec<[u32; 3]> {
        let solid = |first: u32, count: u32| {
            let cut = self.parts.iter().filter(|part| part.cut && (first..first + count).contains(&part.first));
            [first, count, count - cut.map(|part| part.count).sum::<u32>()]
        };
        match self.moments.is_empty() {
            true => vec![solid(0, self.triangles.len() as u32)],
            false => self.moments.iter().map(|moment| solid(moment.first, moment.count)).collect(),
        }
    }

    /// Width, depth and height, in the unit of the file.
    pub fn size(&self) -> Vec3 {
        std::array::from_fn(|i| self.bounds[1][i] - self.bounds[0][i])
    }

    /// The middle of its box, in the unit of the file.
    pub fn middle(&self) -> Vec3 {
        std::array::from_fn(|i| 0.5 * (self.bounds[0][i] + self.bounds[1][i]))
    }

    /// The names by which a scene may call this part, the longest first: `node/material`, `node`, `material`.
    pub fn names(&self, part: &Part) -> [String; 3] {
        let material = in_scene(&self.materials[part.material as usize].name);
        let node = in_scene(&part.node);
        [format!("{node}/{material}"), node, material]
    }
}

/// A name of the file as a scene can write it: small letters, digits and `_`.
pub fn in_scene(name: &str) -> String {
    let mut out = String::new();
    for letter in name.chars().flat_map(char::to_lowercase) {
        match letter {
            'a'..='z' | '0'..='9' => out.push(letter),
            _ if out.ends_with('_') || out.is_empty() => {}
            _ => out.push('_'),
        }
    }
    let out = out.trim_end_matches('_');
    let out = match out.chars().next() {
        None => "unnamed".to_owned(),
        Some(first) if first.is_ascii_digit() => format!("n{out}"),
        Some(_) => out.to_owned(),
    };
    debug_assert!(Name::new(&out).is_ok(), "{out}");
    out
}

pub(crate) fn refused(code: &str, message: impl Into<String>, next: &str) -> Error {
    Error::new(Failure::Refused, code, message.into(), next)
}

/// Of the file and everything it names, so that a changed picture beside a `.gltf` is another mesh.
pub fn digest(bytes: &Bytes) -> Digest {
    if bytes.beside.is_empty() {
        return Digest::of(&bytes.file);
    }
    let beside = bytes.beside.iter();
    let parts = beside.map(|(name, bytes)| (name.as_str(), bytes.as_slice()));
    Digest::of_parts(std::iter::once(("", bytes.file.as_slice())).chain(parts))
}
