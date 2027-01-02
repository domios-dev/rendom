//! Skeletons, animation clips, and plain (CPU) linear-blend skinning, all in engine axes (Z up, front -Y).

use rendom_core::math::{Turn, Vec3, cross, dot, normalize, slerp};

/// Affine transform in engine axes, stored as three rows `[row0, row1, row2]`:
/// `out[r] = row[r][0]*x + row[r][1]*y + row[r][2]*z + row[r][3]`.
///
/// Matches the 48-byte `BoneMatrix` layout read by the skinning shader on the card.
pub type BoneMatrix = [[f32; 4]; 3];

/// Identity affine transform.
pub const IDENTITY_BONE: BoneMatrix = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
];

/// A node in the skeleton's transform hierarchy (parents always precede children).
#[derive(Debug, Clone, PartialEq)]
pub struct BoneNode {
    pub name: String,
    /// Parent index in [`Skeleton::nodes`], or `None` for a root node.
    pub parent: Option<u32>,
    /// Rest local translation in engine axes.
    pub translation: Vec3,
    /// Rest local rotation quaternion `[x, y, z, w]` in engine axes.
    pub rotation: Turn,
    /// Rest local scale in engine axes.
    pub scale: Vec3,
    /// Explicit local matrix in engine axes when the file supplied a raw matrix (kept verbatim when not animated).
    pub matrix: Option<[[f32; 4]; 4]>,
}

/// One joint of a skin, referencing a node in [`Skeleton::nodes`].
#[derive(Debug, Clone, PartialEq)]
pub struct Joint {
    pub name: String,
    /// Index in [`Skeleton::nodes`].
    pub node: u32,
    /// Inverse bind matrix in engine axes (mesh bind space -> joint space).
    pub inverse_bind: BoneMatrix,
}

/// Up to four bone influences for one corner of a skinned mesh.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkinWeight {
    /// Four joint indices into [`Skeleton::joints`].
    pub joints: [u16; 4],
    /// Four weights summing to 1.0, or all 0.0 for rigid/unskinned corners in a mixed file.
    pub weights: [f32; 4],
}

impl Default for SkinWeight {
    fn default() -> Self {
        Self { joints: [0; 4], weights: [0.0; 4] }
    }
}

/// How an animation channel moves between keyframes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Interpolation {
    Step,
    Linear,
    CubicSpline,
}

/// Keyframe values of one animation channel, in engine axes.
///
/// For [`Interpolation::CubicSpline`], each keyframe stores three consecutive entries: `[in_tangent, value, out_tangent]`.
#[derive(Debug, Clone, PartialEq)]
pub enum Track {
    Translation(Vec<Vec3>),
    Rotation(Vec<Turn>),
    Scale(Vec<Vec3>),
}

/// One animated property of one node in [`Skeleton::nodes`].
#[derive(Debug, Clone, PartialEq)]
pub struct Channel {
    /// Index in [`Skeleton::nodes`].
    pub node: u32,
    pub interpolation: Interpolation,
    /// Keyframe times in seconds, non-decreasing.
    pub times: Vec<f32>,
    pub values: Track,
}

/// One named animation clip over the skeleton.
#[derive(Debug, Clone, PartialEq)]
pub struct Clip {
    pub name: String,
    /// Duration in seconds (greatest keyframe time across channels).
    pub duration: f32,
    pub channels: Vec<Channel>,
}

/// One sample of a base pose. Positive weights are normalized across the active clips.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ClipSample {
    pub clip: usize,
    pub time: f32,
    pub weight: f32,
}

impl ClipSample {
    pub fn single(clip: Option<usize>, time: f32) -> [Self; 4] {
        let mut samples = [Self::default(); 4];
        if let Some(clip) = clip {
            samples[0] = Self { clip, time, weight: 1.0 };
        }
        samples
    }
}

/// Skinning blend formula stored on a skeleton.
///
/// Files that do not declare a skin mode default to [`SkinMode::Linear`] so existing scenes
/// stay bit-for-bit unchanged on CPU and GPU. Newly rigged files opt into [`SkinMode::Dual`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SkinMode {
    #[default]
    Linear,
    Dual,
}

impl SkinMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Dual => "dual",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "linear" | "lbs" => Some(Self::Linear),
            "dual" | "dqs" | "dual_quaternion" => Some(Self::Dual),
            _ => None,
        }
    }
}

/// A skeleton kept after reading a glTF file, ready for plain (CPU) or card (GPU) skinning.
#[derive(Debug, Clone, PartialEq)]
pub struct Skeleton {
    /// Ancestor-closed transform hierarchy in topological order (parents before children).
    pub nodes: Vec<BoneNode>,
    /// Skin joints indexed by [`SkinWeight::joints`].
    pub joints: Vec<Joint>,
    /// Bind-pose corner places in engine axes, one per corner in [`crate::Mesh::corners`].
    pub rest_places: Vec<Vec3>,
    /// Bind-pose unit corner normals in engine axes, one per corner in [`crate::Mesh::corners`].
    pub rest_normals: Vec<Vec3>,
    /// Per-corner bone influences, one per corner in [`crate::Mesh::corners`].
    pub weights: Vec<SkinWeight>,
    /// Animation clips targeting nodes of this skeleton.
    pub clips: Vec<Clip>,
    /// Skinning blend formula (`Linear` by default for files without a `rendom.skin` marker).
    pub skin_mode: SkinMode,
}

/// Corner places and unit normals after skinning.
#[derive(Debug, Clone, PartialEq)]
pub struct Skinned {
    pub places: Vec<Vec3>,
    pub normals: Vec<Vec3>,
}

/// Column-major 4x4 matrix in `f64` for exact hierarchy composition.
pub(crate) type Mat4d = [[f64; 4]; 4];

pub(crate) const ONE_D: Mat4d = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

/// Rotation from glTF axes (Y up, +Z front) to engine axes (Z up, -Y front): `(x, y, z) -> (x, -z, y)`.
const C_TO_ENGINE: Mat4d = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

/// Inverse of [`C_TO_ENGINE`]: `(x, y, z) -> (x, z, -y)`.
const C_TO_GLTF: Mat4d = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

pub(crate) fn mul_d(a: &Mat4d, b: &Mat4d) -> Mat4d {
    std::array::from_fn(|col| std::array::from_fn(|row| (0..4).map(|k| a[k][row] * b[col][k]).sum()))
}

/// Converts a glTF vector `(x, y, z)` to engine axes `(x, -z, y)`.
pub(crate) fn vec_to_engine(v: [f32; 3]) -> Vec3 {
    [v[0], -v[2], v[1]]
}

/// Converts an engine vector `(x, y, z)` to glTF axes `(x, z, -y)`.
pub(crate) fn vec_to_gltf(v: Vec3) -> [f32; 3] {
    [v[0], v[2], -v[1]]
}

/// Converts a glTF scale `(sx, sy, sz)` to engine axes `(sx, sz, sy)`.
pub(crate) fn scale_to_engine(s: [f32; 3]) -> Vec3 {
    [s[0], s[2], s[1]]
}

/// Converts a glTF quaternion `[x, y, z, w]` to engine axes `[x, -z, y, w]`.
pub(crate) fn quat_to_engine(q: [f32; 4]) -> Turn {
    let out = [q[0], -q[2], q[1], q[3]];
    let len = (out[0] * out[0] + out[1] * out[1] + out[2] * out[2] + out[3] * out[3]).sqrt();
    if len > 1e-20 && len.is_finite() {
        out.map(|x| x / len)
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

/// Converts an engine quaternion `[x, y, z, w]` to glTF axes `[x, z, -y, w]`.
pub(crate) fn quat_to_gltf(q: Turn) -> [f32; 4] {
    let out = [q[0], q[2], -q[1], q[3]];
    let len = (out[0] * out[0] + out[1] * out[1] + out[2] * out[2] + out[3] * out[3]).sqrt();
    if len > 1e-20 && len.is_finite() {
        out.map(|x| x / len)
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

/// Linear map for cubic-spline quaternion tangents/values before normalization.
pub(crate) fn quat_raw_to_engine(q: [f32; 4]) -> [f32; 4] {
    [q[0], -q[2], q[1], q[3]]
}

/// Conjugates a glTF column-major 4x4 matrix into engine axes: `C * m * C^T`.
pub(crate) fn mat_to_engine(m: &Mat4d) -> Mat4d {
    mul_d(&mul_d(&C_TO_ENGINE, m), &C_TO_GLTF)
}

pub(crate) fn mat4d_to_bone(m: &Mat4d) -> BoneMatrix {
    [
        [m[0][0] as f32, m[1][0] as f32, m[2][0] as f32, m[3][0] as f32],
        [m[0][1] as f32, m[1][1] as f32, m[2][1] as f32, m[3][1] as f32],
        [m[0][2] as f32, m[1][2] as f32, m[2][2] as f32, m[3][2] as f32],
    ]
}

pub(crate) fn bone_to_mat4d(b: &BoneMatrix) -> Mat4d {
    [
        [f64::from(b[0][0]), f64::from(b[1][0]), f64::from(b[2][0]), 0.0],
        [f64::from(b[0][1]), f64::from(b[1][1]), f64::from(b[2][1]), 0.0],
        [f64::from(b[0][2]), f64::from(b[1][2]), f64::from(b[2][2]), 0.0],
        [f64::from(b[0][3]), f64::from(b[1][3]), f64::from(b[2][3]), 1.0],
    ]
}

/// Composes `T * R * S` in `f64` (column-major).
pub(crate) fn trs_to_mat4d(t: Vec3, r: Turn, s: Vec3) -> Mat4d {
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

/// Multiplies two affine [`BoneMatrix`] transforms: `a * b`.
pub fn mul_bone(a: &BoneMatrix, b: &BoneMatrix) -> BoneMatrix {
    mat4d_to_bone(&mul_d(&bone_to_mat4d(a), &bone_to_mat4d(b)))
}

/// Builds a rigid orthonormal [`BoneMatrix`] from an origin, a primary Z axis direction (`tip - origin`),
/// and a secondary X hint direction (orthogonalized against Z; Y = Z x X).
///
/// Falls back to an arbitrary perpendicular axis if `secondary` is parallel to `primary`.
pub fn frame_from_axes(origin: Vec3, primary_z: Vec3, secondary_x: Vec3) -> BoneMatrix {
    let z_len = dot(primary_z, primary_z).sqrt();
    let z = if z_len > 1e-12 && z_len.is_finite() {
        primary_z.map(|v| v / z_len)
    } else {
        [0.0, 0.0, 1.0]
    };
    let proj = dot(secondary_x, z);
    let raw_x = [
        secondary_x[0] - z[0] * proj,
        secondary_x[1] - z[1] * proj,
        secondary_x[2] - z[2] * proj,
    ];
    let x_len = dot(raw_x, raw_x).sqrt();
    let x = if x_len > 1e-8 && x_len.is_finite() {
        raw_x.map(|v| v / x_len)
    } else {
        let fallback = if z[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        normalize(cross(fallback, z))
    };
    let y = cross(z, x);
    [
        [x[0], y[0], z[0], origin[0]],
        [x[1], y[1], z[1], origin[1]],
        [x[2], y[2], z[2], origin[2]],
    ]
}

/// Inverts a rigid orthonormal [`BoneMatrix`] (rotation + translation).
pub fn invert_rigid(b: &BoneMatrix) -> BoneMatrix {
    let t = [b[0][3], b[1][3], b[2][3]];
    let r = [
        [b[0][0], b[1][0], b[2][0]],
        [b[0][1], b[1][1], b[2][1]],
        [b[0][2], b[1][2], b[2][2]],
    ];
    [
        [r[0][0], r[0][1], r[0][2], -dot(r[0], t)],
        [r[1][0], r[1][1], r[1][2], -dot(r[1], t)],
        [r[2][0], r[2][1], r[2][2], -dot(r[2], t)],
    ]
}

/// Extracts `(translation, rotation, scale)` from a column-major `Mat4d`.
pub(crate) fn decompose_mat4d(m: &Mat4d) -> (Vec3, Turn, Vec3) {
    let t = [m[3][0] as f32, m[3][1] as f32, m[3][2] as f32];
    let c0 = [m[0][0], m[0][1], m[0][2]];
    let c1 = [m[1][0], m[1][1], m[1][2]];
    let c2 = [m[2][0], m[2][1], m[2][2]];
    let sx = (c0[0] * c0[0] + c0[1] * c0[1] + c0[2] * c0[2]).sqrt();
    let sy = (c1[0] * c1[0] + c1[1] * c1[1] + c1[2] * c1[2]).sqrt();
    let sz = (c2[0] * c2[0] + c2[1] * c2[1] + c2[2] * c2[2]).sqrt();
    let nx = if sx > 1e-12 { c0.map(|v| (v / sx) as f32) } else { [1.0, 0.0, 0.0] };
    let ny = if sy > 1e-12 { c1.map(|v| (v / sy) as f32) } else { [0.0, 1.0, 0.0] };
    let nz = if sz > 1e-12 { c2.map(|v| (v / sz) as f32) } else { [0.0, 0.0, 1.0] };
    let rot_bone: BoneMatrix = [
        [nx[0], ny[0], nz[0], 0.0],
        [nx[1], ny[1], nz[1], 0.0],
        [nx[2], ny[2], nz[2], 0.0],
    ];
    (t, bone_rotation(&rot_bone), [sx as f32, sy as f32, sz as f32])
}

/// Extracts the unit quaternion `[x, y, z, w]` from the upper-left 3x3 rotation of a rigid [`BoneMatrix`].
pub fn bone_rotation(b: &BoneMatrix) -> Turn {
    let m00 = f64::from(b[0][0]);
    let m01 = f64::from(b[0][1]);
    let m02 = f64::from(b[0][2]);
    let m10 = f64::from(b[1][0]);
    let m11 = f64::from(b[1][1]);
    let m12 = f64::from(b[1][2]);
    let m20 = f64::from(b[2][0]);
    let m21 = f64::from(b[2][1]);
    let m22 = f64::from(b[2][2]);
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
    if len > 1e-20 {
        [(x / len) as f32, (y / len) as f32, (z / len) as f32, (w / len) as f32]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

fn hermite_vec3(v0: Vec3, b0: Vec3, v1: Vec3, a1: Vec3, dt: f32, s: f32) -> Vec3 {
    let s2 = s * s;
    let s3 = s2 * s;
    let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
    let h10 = s3 - 2.0 * s2 + s;
    let h01 = -2.0 * s3 + 3.0 * s2;
    let h11 = s3 - s2;
    std::array::from_fn(|i| h00 * v0[i] + h10 * dt * b0[i] + h01 * v1[i] + h11 * dt * a1[i])
}

fn hermite_quat(v0: Turn, b0: Turn, v1: Turn, a1: Turn, dt: f32, s: f32) -> Turn {
    let s2 = s * s;
    let s3 = s2 * s;
    let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
    let h10 = s3 - 2.0 * s2 + s;
    let h01 = -2.0 * s3 + 3.0 * s2;
    let h11 = s3 - s2;
    let q: [f32; 4] = std::array::from_fn(|i| h00 * v0[i] + h10 * dt * b0[i] + h01 * v1[i] + h11 * dt * a1[i]);
    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if len > 1e-20 && len.is_finite() {
        q.map(|x| x / len)
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

fn key_segment(times: &[f32], t: f32) -> (usize, usize, f32, f32) {
    if times.len() <= 1 || t <= times[0] {
        return (0, 0, 0.0, 0.0);
    }
    let last = times.len() - 1;
    if t >= times[last] {
        return (last, last, 0.0, 0.0);
    }
    let next = times.partition_point(|&key| key <= t).min(last);
    let prev = next.saturating_sub(1);
    let dt = times[next] - times[prev];
    let s = if dt > 0.0 { ((t - times[prev]) / dt).clamp(0.0, 1.0) } else { 0.0 };
    (prev, next, dt, s)
}

impl Channel {
    fn sample_vec3(values: &[Vec3], times: &[f32], interpolation: Interpolation, t: f32) -> Vec3 {
        let (i0, i1, dt, s) = key_segment(times, t);
        match interpolation {
            Interpolation::Step => values[i0],
            Interpolation::Linear => {
                if i0 == i1 {
                    values[i0]
                } else {
                    std::array::from_fn(|k| values[i0][k] + (values[i1][k] - values[i0][k]) * s)
                }
            }
            Interpolation::CubicSpline => {
                if i0 == i1 {
                    values[3 * i0 + 1]
                } else {
                    hermite_vec3(values[3 * i0 + 1], values[3 * i0 + 2], values[3 * i1 + 1], values[3 * i1], dt, s)
                }
            }
        }
    }

    fn sample_quat(values: &[Turn], times: &[f32], interpolation: Interpolation, t: f32) -> Turn {
        let (i0, i1, dt, s) = key_segment(times, t);
        match interpolation {
            Interpolation::Step => values[i0],
            Interpolation::Linear => {
                if i0 == i1 {
                    values[i0]
                } else {
                    slerp(values[i0], values[i1], s)
                }
            }
            Interpolation::CubicSpline => {
                if i0 == i1 {
                    let q = values[3 * i0 + 1];
                    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
                    if len > 1e-20 { q.map(|x| x / len) } else { [0.0, 0.0, 0.0, 1.0] }
                } else {
                    hermite_quat(values[3 * i0 + 1], values[3 * i0 + 2], values[3 * i1 + 1], values[3 * i1], dt, s)
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct LocalPose {
    translation: Vec3,
    rotation: Turn,
    scale: Vec3,
    animated: bool,
}

impl From<&BoneNode> for LocalPose {
    fn from(node: &BoneNode) -> Self {
        Self {
            translation: node.translation,
            rotation: node.rotation,
            scale: node.scale,
            animated: false,
        }
    }
}

impl LocalPose {
    fn matrix(self, node: &BoneNode) -> Mat4d {
        if !self.animated && let Some(matrix) = node.matrix {
            return matrix.map(|col| col.map(f64::from));
        }
        trs_to_mat4d(self.translation, self.rotation, self.scale)
    }

    fn blend(&mut self, next: Self, weight: f32) {
        let mix = |from: Vec3, to: Vec3| {
            std::array::from_fn(|i| from[i] + (to[i] - from[i]) * weight)
        };
        self.translation = mix(self.translation, next.translation);
        self.rotation = slerp(self.rotation, next.rotation, weight);
        self.scale = mix(self.scale, next.scale);
        self.animated |= next.animated;
    }
}

impl Skeleton {
    /// Resolves the authored clip selector and clock. The returned time is unwrapped.
    pub fn clip_clock(
        &self,
        seconds: f32,
        value: impl Fn(&str) -> Option<f32>,
    ) -> (Option<usize>, f32, f32) {
        if self.clips.is_empty() {
            return (None, 0.0, 0.0);
        }
        let clip = value("clip").map_or(0, |v| v.max(0.0).round() as usize).min(self.clips.len() - 1);
        let duration = self.clips[clip].duration;
        (Some(clip), clip_time(seconds, duration, value), duration)
    }

    fn sample_locals(&self, clip: &Clip, time_seconds: f32, looping: bool) -> Vec<LocalPose> {
        let t = if looping && clip.duration > 0.0 {
            time_seconds.rem_euclid(clip.duration)
        } else {
            time_seconds.clamp(0.0, clip.duration.max(0.0))
        };
        let mut locals: Vec<_> = self.nodes.iter().map(LocalPose::from).collect();
        for channel in &clip.channels {
            if channel.times.is_empty() {
                continue;
            }
            let Some(local) = locals.get_mut(channel.node as usize) else {
                continue;
            };
            local.animated = true;
            match &channel.values {
                Track::Translation(vals) => {
                    local.translation = Channel::sample_vec3(vals, &channel.times, channel.interpolation, t);
                }
                Track::Rotation(vals) => {
                    local.rotation = Channel::sample_quat(vals, &channel.times, channel.interpolation, t);
                }
                Track::Scale(vals) => {
                    local.scale = Channel::sample_vec3(vals, &channel.times, channel.interpolation, t);
                }
            }
        }
        locals
    }

    fn mixed_locals(&self, samples: &[ClipSample; 4], looping: bool) -> Vec<Mat4d> {
        let mut active = samples.iter().filter_map(|s| {
            if !s.weight.is_finite() || s.weight <= 0.0 {
                return None;
            }
            Some((self.clips.get(s.clip)?, s.time, f64::from(s.weight)))
        });
        let Some((clip, time, mut total)) = active.next() else {
            return self.nodes.iter().map(|node| LocalPose::from(node).matrix(node)).collect();
        };
        let mut locals = self.sample_locals(clip, time, looping);
        for (clip, time, weight) in active {
            total += weight;
            let share = (weight / total) as f32;
            for (local, next) in locals.iter_mut().zip(self.sample_locals(clip, time, looping)) {
                local.blend(next, share);
            }
        }
        self.nodes.iter().zip(locals).map(|(node, local)| local.matrix(node)).collect()
    }

    /// Mixes up to four clips into local and world transforms before IK. Each clip wraps
    /// independently when looping. With no valid share this returns the rest pose.
    pub fn mix(&self, samples: &[ClipSample; 4], looping: bool) -> (Vec<Mat4d>, Vec<Mat4d>) {
        let locals = self.mixed_locals(samples, looping);
        let mut worlds = vec![ONE_D; self.nodes.len()];
        for (i, node) in self.nodes.iter().enumerate() {
            worlds[i] = match node.parent {
                Some(parent) => mul_d(&worlds[parent as usize], &locals[i]),
                None => locals[i],
            };
        }
        (locals, worlds)
    }

    pub(crate) fn eval_locals(&self, clip_index: Option<usize>, time_seconds: f32, looping: bool) -> Vec<Mat4d> {
        self.mixed_locals(&ClipSample::single(clip_index, time_seconds), looping)
    }

    /// Applies an extra clip layer (for example, baked wrist and finger rotations) over already
    /// evaluated `locals` and `worlds`, blended by `weight` in `[0, 1]`.
    ///
    /// Only nodes animated by `clip` are modified; when `weight <= 0.0` or `clip.channels` is
    /// empty this is a bit-exact no-op.
    pub fn apply_clip_layer(
        &self,
        locals: &mut [Mat4d],
        worlds: &mut [Mat4d],
        clip: &Clip,
        time_seconds: f32,
        weight: f32,
    ) {
        self.apply_clip_layer_if(locals, worlds, clip, time_seconds, weight, |_| true);
    }

    /// Applies an extra clip layer only to nodes accepted by `accept`.
    pub fn apply_clip_layer_if(
        &self,
        locals: &mut [Mat4d],
        worlds: &mut [Mat4d],
        clip: &Clip,
        time_seconds: f32,
        weight: f32,
        accept: impl Fn(u32) -> bool,
    ) {
        let w = weight.clamp(0.0, 1.0);
        if w <= 0.0 || clip.channels.is_empty() || locals.len() != self.nodes.len() || worlds.len() != self.nodes.len() {
            return;
        }
        let t = if time_seconds.is_finite() {
            if clip.duration > 0.0 {
                time_seconds.clamp(0.0, clip.duration)
            } else {
                0.0
            }
        } else {
            0.0
        };
        let mut dirty = vec![false; self.nodes.len()];
        let mut trs: Vec<Option<(Vec3, Turn, Vec3)>> = vec![None; self.nodes.len()];
        for channel in &clip.channels {
            if !accept(channel.node) {
                continue;
            }
            let idx = channel.node as usize;
            if idx >= self.nodes.len() {
                continue;
            }
            let entry = trs[idx].get_or_insert_with(|| decompose_mat4d(&locals[idx]));
            match &channel.values {
                Track::Translation(vals) => {
                    let target = Channel::sample_vec3(vals, &channel.times, channel.interpolation, t);
                    entry.0 = [
                        entry.0[0] + (target[0] - entry.0[0]) * w,
                        entry.0[1] + (target[1] - entry.0[1]) * w,
                        entry.0[2] + (target[2] - entry.0[2]) * w,
                    ];
                }
                Track::Rotation(vals) => {
                    let target = Channel::sample_quat(vals, &channel.times, channel.interpolation, t);
                    entry.1 = if w >= 1.0 - 1e-6 {
                        target
                    } else {
                        slerp(entry.1, target, w)
                    };
                }
                Track::Scale(vals) => {
                    let target = Channel::sample_vec3(vals, &channel.times, channel.interpolation, t);
                    entry.2 = [
                        entry.2[0] + (target[0] - entry.2[0]) * w,
                        entry.2[1] + (target[1] - entry.2[1]) * w,
                        entry.2[2] + (target[2] - entry.2[2]) * w,
                    ];
                }
            }
            dirty[idx] = true;
        }
        let mut any_dirty = false;
        for i in 0..self.nodes.len() {
            if let Some((tr, rot, sc)) = trs[i] {
                locals[i] = trs_to_mat4d(tr, rot, sc);
                any_dirty = true;
            }
        }
        if !any_dirty {
            return;
        }
        for i in 0..self.nodes.len() {
            let parent_dirty = self.nodes[i].parent.is_some_and(|p| dirty[p as usize]);
            if dirty[i] || parent_dirty {
                dirty[i] = true;
                worlds[i] = match self.nodes[i].parent {
                    Some(parent) => mul_d(&worlds[parent as usize], &locals[i]),
                    None => locals[i],
                };
            }
        }
    }

    /// Skinning matrices (`world[joint] * inverse_bind[joint]`) for the file's default rest pose.
    pub fn rest_bones(&self) -> Vec<BoneMatrix> {
        let (_, worlds) = self.mix(&[ClipSample::default(); 4], true);
        self.worlds_to_skin_bones(&worlds)
    }

    /// Evaluates clip `clip_index` at `time_seconds` into per-joint skinning matrices.
    ///
    /// When `looping` is true and the clip has positive duration, `time_seconds` wraps modulo `duration`.
    /// If `clip_index` is out of range, returns [`Skeleton::rest_bones`].
    pub fn bones_at(&self, clip_index: usize, time_seconds: f32, looping: bool) -> Vec<BoneMatrix> {
        let (_, worlds) = self.mix(&ClipSample::single(Some(clip_index), time_seconds), looping);
        self.worlds_to_skin_bones(&worlds)
    }

    /// Computes skinning matrices from explicit world-space transforms for each joint in engine axes.
    pub fn bones_from_world(&self, joint_worlds: &[BoneMatrix]) -> Vec<BoneMatrix> {
        self.joints
            .iter()
            .enumerate()
            .map(|(j, joint)| {
                let world = joint_worlds.get(j).copied().unwrap_or(IDENTITY_BONE);
                mul_bone(&world, &joint.inverse_bind)
            })
            .collect()
    }

    /// Plain (CPU) linear-blend skinning of all corners by `bones`.
    ///
    /// Matches the GPU LBS skinning formula: 4-bone affine blend for positions and cofactor of the blended 3x3
    /// for normals (exact under non-uniform scale and reflection).
    pub fn skin_lbs(&self, bones: &[BoneMatrix]) -> Skinned {
        let n = self.rest_places.len();
        let mut places = Vec::with_capacity(n);
        let mut normals = Vec::with_capacity(n);
        for i in 0..n {
            let w = self.weights[i];
            let sum = w.weights[0] + w.weights[1] + w.weights[2] + w.weights[3];
            if sum <= 0.0 {
                places.push(self.rest_places[i]);
                normals.push(self.rest_normals[i]);
                continue;
            }
            let (place, normal) = lbs_one(self.rest_places[i], self.rest_normals[i], w, bones);
            places.push(place);
            normals.push(normal);
        }
        Skinned { places, normals }
    }

    /// Plain (CPU) Dual-Quaternion Skinning (Kavan et al. 2008) for rigid bone transforms,
    /// seamlessly falling back to affine LBS + cofactor on any vertex influenced by a scaled or
    /// reflected bone. Preserves joint volume at large bends (hip, elbow, shoulder) with zero
    /// candy-wrapper twist collapse.
    pub fn skin_dqs(&self, bones: &[BoneMatrix]) -> Skinned {
        let n = self.rest_places.len();
        let mut places = Vec::with_capacity(n);
        let mut normals = Vec::with_capacity(n);

        // Precompute per-bone rigid flag and unit dual quaternion `(qr, qd)` once per frame.
        let dq_bones: Vec<Option<([f32; 4], [f32; 4])>> = bones.iter().map(bone_to_dual_quat).collect();

        for i in 0..n {
            let w = self.weights[i];
            let sum = w.weights[0] + w.weights[1] + w.weights[2] + w.weights[3];
            if sum <= 0.0 {
                places.push(self.rest_places[i]);
                normals.push(self.rest_normals[i]);
                continue;
            }
            let mut all_rigid = true;
            let mut has_first = false;
            let mut q0 = [0.0f32, 0.0, 0.0, 1.0];
            let mut br = [0.0f32; 4];
            let mut bd = [0.0f32; 4];

            for k in 0..4 {
                let wk = w.weights[k];
                if wk == 0.0 {
                    continue;
                }
                let idx = usize::from(w.joints[k]);
                let Some(Some((qr, qd))) = dq_bones.get(idx) else {
                    if idx < dq_bones.len() {
                        all_rigid = false;
                        break;
                    }
                    // Out-of-range fallback = identity dual quat ([0,0,0,1], [0,0,0,0]).
                    let qr = [0.0f32, 0.0, 0.0, 1.0];
                    if !has_first {
                        q0 = qr;
                        has_first = true;
                    }
                    let sgn = if dot4(q0, qr) < 0.0 { -wk } else { wk };
                    for c in 0..4 {
                        br[c] += qr[c] * sgn;
                    }
                    continue;
                };
                if !has_first {
                    q0 = *qr;
                    has_first = true;
                }
                let sgn = if dot4(q0, *qr) < 0.0 { -wk } else { wk };
                for c in 0..4 {
                    br[c] += qr[c] * sgn;
                    bd[c] += qd[c] * sgn;
                }
            }

            if !all_rigid {
                let (place, normal) = lbs_one(self.rest_places[i], self.rest_normals[i], w, bones);
                places.push(place);
                normals.push(normal);
                continue;
            }

            let len = dot4(br, br).sqrt();
            if len <= 1e-12 || !len.is_finite() {
                places.push(self.rest_places[i]);
                normals.push(self.rest_normals[i]);
                continue;
            }
            let inv = 1.0 / len;
            let r = br.map(|v| v * inv);
            let mut d = bd.map(|v| v * inv);
            // Enforce strict dual orthogonality `dot(r, d) == 0`.
            let rd = dot4(r, d);
            for c in 0..4 {
                d[c] -= rd * r[c];
            }
            let rv = [r[0], r[1], r[2]];
            let dv = [d[0], d[1], d[2]];
            let c_rd = cross(rv, dv);
            let t = [
                2.0 * (dv[0] * r[3] - rv[0] * d[3] + c_rd[0]),
                2.0 * (dv[1] * r[3] - rv[1] * d[3] + c_rd[1]),
                2.0 * (dv[2] * r[3] - rv[2] * d[3] + c_rd[2]),
            ];
            let p = self.rest_places[i];
            let cp = cross(rv, p);
            let cp2 = cross(rv, [cp[0] + r[3] * p[0], cp[1] + r[3] * p[1], cp[2] + r[3] * p[2]]);
            let place = [
                p[0] + 2.0 * cp2[0] + t[0],
                p[1] + 2.0 * cp2[1] + t[1],
                p[2] + 2.0 * cp2[2] + t[2],
            ];
            let rn = self.rest_normals[i];
            let cn = cross(rv, rn);
            let cn2 = cross(rv, [cn[0] + r[3] * rn[0], cn[1] + r[3] * rn[1], cn[2] + r[3] * rn[2]]);
            let raw_n = [rn[0] + 2.0 * cn2[0], rn[1] + 2.0 * cn2[1], rn[2] + 2.0 * cn2[2]];
            let nlen = dot(raw_n, raw_n).sqrt();
            let normal = if nlen > 1e-20 && nlen.is_finite() {
                [raw_n[0] / nlen, raw_n[1] / nlen, raw_n[2] / nlen]
            } else {
                rn
            };
            places.push(place);
            normals.push(normal);
        }
        Skinned { places, normals }
    }

    /// Plain (CPU) skinning of all corners by `bones`.
    ///
    /// Matches the GPU skinning pass (`skin.slang`), dispatching on [`Skeleton::skin_mode`]:
    /// [`SkinMode::Linear`] uses 4-bone affine LBS + cofactor normals (exact match for existing
    /// files); [`SkinMode::Dual`] uses rigid dual-quaternion skinning with affine LBS fallback.
    pub fn skin(&self, bones: &[BoneMatrix]) -> Skinned {
        match self.skin_mode {
            SkinMode::Linear => self.skin_lbs(bones),
            SkinMode::Dual => self.skin_dqs(bones),
        }
    }

    /// Finds a clip by exact name (case-sensitive, then case-insensitive fallback).
    pub fn clip_index(&self, name: &str) -> Option<usize> {
        self.clips
            .iter()
            .position(|clip| clip.name == name)
            .or_else(|| self.clips.iter().position(|clip| clip.name.eq_ignore_ascii_case(name)))
    }
}

/// Resolves an explicit time or the pace and phase of an authored clip clock.
pub fn clip_time(seconds: f32, duration: f32, value: impl Fn(&str) -> Option<f32>) -> f32 {
    value("time").unwrap_or_else(|| {
        let pace = value("pace").unwrap_or(1.0);
        let phase = value("phase").unwrap_or(0.0);
        seconds * pace + phase * duration
    })
}

#[inline]
fn dot4(a: [f32; 4], b: [f32; 4]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

fn bone_to_dual_quat(b: &BoneMatrix) -> Option<([f32; 4], [f32; 4])> {
    let c0 = [b[0][0], b[1][0], b[2][0]];
    let c1 = [b[0][1], b[1][1], b[2][1]];
    let c2 = [b[0][2], b[1][2], b[2][2]];
    let n0 = dot(c0, c0);
    let n1 = dot(c1, c1);
    let n2 = dot(c2, c2);
    let det = dot(c0, cross(c1, c2));
    if (n0 - 1.0).abs() > 1e-2
        || (n1 - 1.0).abs() > 1e-2
        || (n2 - 1.0).abs() > 1e-2
        || dot(c0, c1).abs() > 1e-2
        || dot(c0, c2).abs() > 1e-2
        || dot(c1, c2).abs() > 1e-2
        || det < 0.98
    {
        return None;
    }
    let qr = bone_rotation(b);
    let t = [b[0][3], b[1][3], b[2][3]];
    let qd = [
        0.5 * (t[0] * qr[3] + t[1] * qr[2] - t[2] * qr[1]),
        0.5 * (-t[0] * qr[2] + t[1] * qr[3] + t[2] * qr[0]),
        0.5 * (t[0] * qr[1] - t[1] * qr[0] + t[2] * qr[3]),
        0.5 * (-t[0] * qr[0] - t[1] * qr[1] - t[2] * qr[2]),
    ];
    Some((qr, qd))
}

fn lbs_one(p: Vec3, rn: Vec3, w: SkinWeight, bones: &[BoneMatrix]) -> (Vec3, Vec3) {
    let mut m = [[0.0f32; 4]; 3];
    for k in 0..4 {
        let wk = w.weights[k];
        if wk != 0.0 {
            let b = bones.get(usize::from(w.joints[k])).copied().unwrap_or(IDENTITY_BONE);
            for r in 0..3 {
                for c in 0..4 {
                    m[r][c] += b[r][c] * wk;
                }
            }
        }
    }
    let place = [
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    ];
    let r0 = [m[0][0], m[0][1], m[0][2]];
    let r1 = [m[1][0], m[1][1], m[1][2]];
    let r2 = [m[2][0], m[2][1], m[2][2]];
    let c0 = cross(r1, r2);
    let c1 = cross(r2, r0);
    let c2 = cross(r0, r1);
    let sign = if dot(r0, c0) < 0.0 { -1.0 } else { 1.0 };
    let raw_n = [sign * dot(c0, rn), sign * dot(c1, rn), sign * dot(c2, rn)];
    let len = dot(raw_n, raw_n).sqrt();
    let normal = if len > 1e-20 && len.is_finite() {
        [raw_n[0] / len, raw_n[1] / len, raw_n[2] / len]
    } else {
        rn
    };
    (place, normal)
}
