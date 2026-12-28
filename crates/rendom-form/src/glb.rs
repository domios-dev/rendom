//! Writes meshes as one .glb (glTF 2.0, from the specification of the Khronos Group).

use crate::Mesh;
use rendom_core::math::Vec3;
use serde_json::{Map, Value, json};
use std::io::{self, Cursor, Read, Seek, Write};

/// What stands in asset.extras.rendom, for whoever reads the file later.
pub type Extras = Map<String, Value>;

/// Y is up in a glTF file: our (x, y, z) is written as (x, z, -y).
fn turned(v: Vec3) -> Vec3 {
    [v[0], v[2], -v[1]]
}

/// Accumulates GLB metadata and writes each mesh's binary payload to a separate seekable stream.
/// A scene baker can use a temporary file for that stream and release each frame after encoding it.
pub struct GlbWriter<W> {
    data: W,
    len: u64,
    views: Vec<Value>,
    accessors: Vec<Value>,
    meshes: Vec<Value>,
    nodes: Vec<Value>,
}

impl<W: Write> GlbWriter<W> {
    pub fn new(data: W) -> Self {
        Self {
            data,
            len: 0,
            views: Vec::new(),
            accessors: Vec::new(),
            meshes: Vec::new(),
            nodes: Vec::new(),
        }
    }

    fn put(&mut self, bytes: &[u8], target: u32) -> io::Result<usize> {
        let start = self.len;
        self.len += bytes.len() as u64;
        if self.len > u64::from(u32::MAX) {
            return Err(too_long());
        }
        self.data.write_all(bytes)?;
        self.views
            .push(json!({"buffer": 0, "byteOffset": start, "byteLength": bytes.len(), "target": target}));
        Ok(self.views.len() - 1)
    }

    fn access(&mut self, value: Value) -> usize {
        self.accessors.push(value);
        self.accessors.len() - 1
    }

    /// Appends one moment, including a declared absence if there are no triangles.
    pub fn push(&mut self, mesh: &Mesh) -> io::Result<()> {
        if mesh.corners.is_empty() {
            self.nodes.push(json!({"extras": {"rendom_empty_moment": true}}));
            return Ok(());
        }
        const FLOAT: u32 = 5126;
        const WHOLE: u32 = 5125;
        let places: Vec<Vec3> = mesh.places.iter().map(|place| turned(*place)).collect();
        let normals: Vec<Vec3> = mesh.normals.iter().map(|normal| turned(*normal)).collect();
        let start = [[f32::MAX; 3], [f32::MIN; 3]];
        let [low, high]: [Vec3; 2] = places.iter().fold(start, |[low, high], place| {
            [
                std::array::from_fn(|i| low[i].min(place[i])),
                std::array::from_fn(|i| high[i].max(place[i])),
            ]
        });
        let count = places.len();
        let view = self.put(bytemuck::cast_slice(&places), 34962)?;
        let place = self.access(json!({"bufferView": view, "componentType": FLOAT, "count": count, "type": "VEC3", "min": low, "max": high}));
        let view = self.put(bytemuck::cast_slice(&normals), 34962)?;
        let normal = self.access(json!({"bufferView": view, "componentType": FLOAT, "count": count, "type": "VEC3"}));
        let mut attributes = json!({"POSITION": place, "NORMAL": normal});
        if !mesh.colours.is_empty() {
            let view = self.put(bytemuck::cast_slice(&mesh.colours), 34962)?;
            attributes["COLOR_0"] =
                json!(self.access(json!({"bufferView": view, "componentType": FLOAT, "count": count, "type": "VEC3"})));
        }
        if !mesh.patterns.is_empty() {
            // Pattern points are in shader space, independent of the glTF up axis.
            let view = self.put(bytemuck::cast_slice(&mesh.patterns), 34962)?;
            attributes["_RENDOM_PATTERN"] =
                json!(self.access(json!({"bufferView": view, "componentType": FLOAT, "count": count, "type": "VEC3"})));
        }
        let view = self.put(bytemuck::cast_slice(&mesh.corners), 34963)?;
        let corners = self.access(
            json!({"bufferView": view, "componentType": WHOLE, "count": 3 * mesh.corners.len(), "type": "SCALAR"}),
        );
        self.nodes.push(json!({"mesh": self.meshes.len()}));
        self.meshes
            .push(json!({"primitives": [{"attributes": attributes, "indices": corners, "material": 0, "mode": 4}]}));
        Ok(())
    }
}

fn too_long() -> io::Error {
    io::Error::other("mesh exceeds the 4 GiB GLB limit")
}

impl<W: Write + Read + Seek> GlbWriter<W> {
    /// Writes the complete GLB and returns its length in bytes.
    pub fn finish(mut self, name: &str, extras: &Extras, mut output: impl Write) -> io::Result<u64> {
        let count = self.nodes.len();
        for (n, node) in self.nodes.iter_mut().enumerate() {
            let label = if count == 1 {
                name.to_owned()
            } else {
                format!("{name}.{n:04}")
            };
            if let Some(mesh) = node["mesh"].as_u64() {
                self.meshes[mesh as usize]["name"] = json!(label);
            }
            node["name"] = json!(label);
        }
        let mut document = json!({
            "asset": {"version": "2.0", "generator": "rendom bake form", "extras": {"rendom": extras}},
            "materials": [{"name": "plain", "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 0.9}}],
            "scene": 0, "scenes": [{"nodes": (0..count).collect::<Vec<_>>()}], "nodes": self.nodes,
        });
        if self.len != 0 {
            document["meshes"] = json!(self.meshes);
            document["accessors"] = json!(self.accessors);
            document["bufferViews"] = json!(self.views);
            document["buffers"] = json!([{"byteLength": self.len}]);
        }
        let mut text = document.to_string().into_bytes();
        text.resize(text.len().next_multiple_of(4), b' ');
        // All supported payloads are arrays of 32 bit values.
        let binary = if self.len == 0 { 0 } else { 8 + self.len };
        let total = 20 + text.len() as u64 + binary;
        let size = u32::try_from(total).map_err(|_| too_long())?;
        output.write_all(b"glTF")?;
        for word in [2, size, text.len() as u32] {
            output.write_all(&word.to_le_bytes())?;
        }
        output.write_all(b"JSON")?;
        output.write_all(&text)?;
        if self.len != 0 {
            output.write_all(&(self.len as u32).to_le_bytes())?;
            output.write_all(b"BIN\0")?;
            self.data.rewind()?;
            if io::copy(&mut self.data, &mut output)? != self.len {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "mesh binary payload is incomplete",
                ));
            }
        }
        output.flush()?;
        Ok(total)
    }
}

/// One file with a mesh for each of the moments, in their order.
pub fn write_glb(name: &str, meshes: &[Mesh], extras: &Extras) -> Vec<u8> {
    let mut writer = GlbWriter::new(Cursor::new(Vec::new()));
    for mesh in meshes {
        writer.push(mesh).expect("baked mesh fits in a GLB");
    }
    let mut file = Vec::new();
    writer
        .finish(name, extras, &mut file)
        .expect("baked mesh fits in a GLB");
    file
}

fn quat_to_gltf(q: rendom_core::math::Turn) -> [f32; 4] {
    let out = [q[0], q[2], -q[1], q[3]];
    let len = (out[0] * out[0] + out[1] * out[1] + out[2] * out[2] + out[3] * out[3]).sqrt();
    if len > 1e-20 && len.is_finite() {
        out.map(|x| x / len)
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

/// Writes a single mesh baked ONCE with a 1-bone rigid-motion skeleton and animation clip.
///
/// `mesh.places` are in local coordinates around the object origin; each pose `(t_k, q_k)` transforms
/// a local vertex `p` at `times_s[k]` to `rotate(q_k, p - pivot) + pivot + t_k` (in engine axes).
/// A trailing hold keyframe is appended 1 second past the last keyframe so looping playback never wraps
/// on the final frame.
pub fn write_rigid_glb(
    name: &str,
    mesh: &Mesh,
    pivot: Vec3,
    times_s: &[f32],
    poses: &[(Vec3, rendom_core::math::Turn)],
    extras: &Extras,
    mut output: impl Write,
) -> io::Result<u64> {
    const FLOAT: u32 = 5126;
    const WHOLE: u32 = 5125;
    const USHORT: u32 = 5123;
    let mut bin: Vec<u8> = Vec::new();
    let mut views: Vec<Value> = Vec::new();
    let mut accessors: Vec<Value> = Vec::new();

    let mut put = |bytes: &[u8], target: Option<u32>| -> io::Result<usize> {
        bin.resize(bin.len().next_multiple_of(4), 0);
        let start = bin.len();
        bin.extend_from_slice(bytes);
        if bin.len() > u32::MAX as usize {
            return Err(too_long());
        }
        let mut v = json!({"buffer": 0, "byteOffset": start, "byteLength": bytes.len()});
        if let Some(t) = target {
            v["target"] = json!(t);
        }
        views.push(v);
        Ok(views.len() - 1)
    };

    let places: Vec<Vec3> = mesh.places.iter().map(|p| turned(*p)).collect();
    let normals: Vec<Vec3> = mesh.normals.iter().map(|n| turned(*n)).collect();
    let start = [[f32::MAX; 3], [f32::MIN; 3]];
    let [low, high]: [Vec3; 2] = places.iter().fold(start, |[low, high], p| {
        [
            std::array::from_fn(|i| low[i].min(p[i])),
            std::array::from_fn(|i| high[i].max(p[i])),
        ]
    });
    let count = places.len();

    let v_pos = put(bytemuck::cast_slice(&places), Some(34962))?;
    let a_pos = accessors.len();
    accessors.push(json!({"bufferView": v_pos, "componentType": FLOAT, "count": count, "type": "VEC3", "min": low, "max": high}));

    let v_nrm = put(bytemuck::cast_slice(&normals), Some(34962))?;
    let a_nrm = accessors.len();
    accessors.push(json!({"bufferView": v_nrm, "componentType": FLOAT, "count": count, "type": "VEC3"}));

    let joints_data = vec![[0u16; 4]; count];
    let v_jnt = put(bytemuck::cast_slice(&joints_data), Some(34962))?;
    let a_jnt = accessors.len();
    accessors.push(json!({"bufferView": v_jnt, "componentType": USHORT, "count": count, "type": "VEC4"}));

    let weights_data = vec![[1.0f32, 0.0, 0.0, 0.0]; count];
    let v_wgt = put(bytemuck::cast_slice(&weights_data), Some(34962))?;
    let a_wgt = accessors.len();
    accessors.push(json!({"bufferView": v_wgt, "componentType": FLOAT, "count": count, "type": "VEC4"}));

    let mut attributes = json!({
        "POSITION": a_pos,
        "NORMAL": a_nrm,
        "JOINTS_0": a_jnt,
        "WEIGHTS_0": a_wgt,
    });
    if !mesh.colours.is_empty() {
        let v = put(bytemuck::cast_slice(&mesh.colours), Some(34962))?;
        let a = accessors.len();
        accessors.push(json!({"bufferView": v, "componentType": FLOAT, "count": count, "type": "VEC3"}));
        attributes["COLOR_0"] = json!(a);
    }
    if !mesh.patterns.is_empty() {
        let v = put(bytemuck::cast_slice(&mesh.patterns), Some(34962))?;
        let a = accessors.len();
        accessors.push(json!({"bufferView": v, "componentType": FLOAT, "count": count, "type": "VEC3"}));
        attributes["_RENDOM_PATTERN"] = json!(a);
    }

    let v_idx = put(bytemuck::cast_slice(&mesh.corners), Some(34963))?;
    let a_idx = accessors.len();
    accessors.push(json!({"bufferView": v_idx, "componentType": WHOLE, "count": 3 * mesh.corners.len(), "type": "SCALAR"}));

    // Inverse bind matrix translates by -pivot in glTF axes (column-major 4x4).
    let gp = turned(pivot);
    let ibm: [f32; 16] = [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        -gp[0], -gp[1], -gp[2], 1.0,
    ];
    let v_ibm = put(bytemuck::cast_slice(&ibm), None)?;
    let a_ibm = accessors.len();
    accessors.push(json!({"bufferView": v_ibm, "componentType": FLOAT, "count": 1, "type": "MAT4"}));

    // Keyframes: append a hold keyframe 1 s past the final time so looping rem_euclid never wraps.
    let mut anim_times: Vec<f32> = Vec::with_capacity(times_s.len() + 1);
    let mut anim_trans: Vec<[f32; 3]> = Vec::with_capacity(poses.len() + 1);
    let mut anim_rots: Vec<[f32; 4]> = Vec::with_capacity(poses.len() + 1);
    for (&t, &(tr, rot)) in times_s.iter().zip(poses) {
        anim_times.push(t);
        anim_trans.push(turned([pivot[0] + tr[0], pivot[1] + tr[1], pivot[2] + tr[2]]));
        anim_rots.push(quat_to_gltf(rot));
    }
    if let (Some(&last_t), Some(&last_tr), Some(&last_rot)) = (anim_times.last(), anim_trans.last(), anim_rots.last()) {
        anim_times.push(last_t + 1.0);
        anim_trans.push(last_tr);
        anim_rots.push(last_rot);
    }
    let t_min = anim_times.first().copied().unwrap_or(0.0);
    let t_max = anim_times.last().copied().unwrap_or(0.0);

    let v_t = put(bytemuck::cast_slice(&anim_times), None)?;
    let a_t = accessors.len();
    accessors.push(json!({"bufferView": v_t, "componentType": FLOAT, "count": anim_times.len(), "type": "SCALAR", "min": [t_min], "max": [t_max]}));

    let v_tr = put(bytemuck::cast_slice(&anim_trans), None)?;
    let a_tr = accessors.len();
    accessors.push(json!({"bufferView": v_tr, "componentType": FLOAT, "count": anim_trans.len(), "type": "VEC3"}));

    let v_rot = put(bytemuck::cast_slice(&anim_rots), None)?;
    let a_rot = accessors.len();
    accessors.push(json!({"bufferView": v_rot, "componentType": FLOAT, "count": anim_rots.len(), "type": "VEC4"}));

    let document = json!({
        "asset": {"version": "2.0", "generator": "rendom bake form (rigid)", "extras": {"rendom": extras}},
        "materials": [{"name": "plain", "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 0.9}}],
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [
            {"name": "rigid_root", "translation": gp, "rotation": [0.0, 0.0, 0.0, 1.0]},
            {"name": name, "mesh": 0, "skin": 0}
        ],
        "skins": [{"name": "rigid_skin", "joints": [0], "inverseBindMatrices": a_ibm}],
        "meshes": [{"name": name, "primitives": [{"attributes": attributes, "indices": a_idx, "material": 0, "mode": 4}]}],
        "animations": [{
            "name": "rigid",
            "samplers": [
                {"input": a_t, "interpolation": "LINEAR", "output": a_tr},
                {"input": a_t, "interpolation": "LINEAR", "output": a_rot}
            ],
            "channels": [
                {"sampler": 0, "target": {"node": 0, "path": "translation"}},
                {"sampler": 1, "target": {"node": 0, "path": "rotation"}}
            ]
        }],
        "bufferViews": views,
        "accessors": accessors,
        "buffers": [{"byteLength": bin.len()}],
    });
    let mut text = document.to_string().into_bytes();
    text.resize(text.len().next_multiple_of(4), b' ');
    bin.resize(bin.len().next_multiple_of(4), 0);
    let total = 20 + text.len() as u64 + 8 + bin.len() as u64;
    let size = u32::try_from(total).map_err(|_| too_long())?;
    output.write_all(b"glTF")?;
    for word in [2, size, text.len() as u32] {
        output.write_all(&word.to_le_bytes())?;
    }
    output.write_all(b"JSON")?;
    output.write_all(&text)?;
    output.write_all(&(bin.len() as u32).to_le_bytes())?;
    output.write_all(b"BIN\0")?;
    output.write_all(&bin)?;
    output.flush()?;
    Ok(total)
}
