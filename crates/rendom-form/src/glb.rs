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
