//! Writes meshes as one `.glb` (glTF 2.0, from the specification of the Khronos Group).

use crate::Mesh;
use rendom_core::math::Vec3;
use serde_json::{Map, Value, json};

/// What stands in `asset.extras.rendom`, for whoever reads the file later.
pub type Extras = Map<String, Value>;

/// Y is up in a glTF file: our (x, y, z) is written as (x, z, -y).
fn turned(v: Vec3) -> Vec3 {
    [v[0], v[2], -v[1]]
}

/// One file with a mesh for each of `meshes`, in their order. `extras` goes into `asset.extras.rendom`.
pub fn write_glb(name: &str, meshes: &[Mesh], extras: &Extras) -> Vec<u8> {
    let mut data: Vec<u8> = Vec::new();
    let (mut views, mut accessors, mut own, mut nodes) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut put = |bytes: &[u8], target: u32| {
        let at = data.len();
        data.extend_from_slice(bytes);
        views.push(json!({"buffer": 0, "byteOffset": at, "byteLength": bytes.len(), "target": target}));
        views.len() - 1
    };
    const FLOAT: u32 = 5126;
    const WHOLE: u32 = 5125;
    let mut access = |value: Value| {
        accessors.push(value);
        accessors.len() - 1
    };
    for (n, mesh) in meshes.iter().enumerate() {
        let places: Vec<Vec3> = mesh.places.iter().map(|place| turned(*place)).collect();
        let normals: Vec<Vec3> = mesh.normals.iter().map(|normal| turned(*normal)).collect();
        let start = [[f32::MAX; 3], [f32::MIN; 3]];
        let [low, high]: [Vec3; 2] = places.iter().fold(start, |[low, high], place| {
            [std::array::from_fn(|i| low[i].min(place[i])), std::array::from_fn(|i| high[i].max(place[i]))]
        });
        let count = places.len();
        let view = put(bytemuck::cast_slice(&places), 34962);
        let place = access(json!({"bufferView": view, "componentType": FLOAT, "count": count, "type": "VEC3", "min": low, "max": high}));
        let view = put(bytemuck::cast_slice(&normals), 34962);
        let normal = access(json!({"bufferView": view, "componentType": FLOAT, "count": count, "type": "VEC3"}));
        let mut attributes = json!({"POSITION": place, "NORMAL": normal});
        if !mesh.colours.is_empty() {
            let view = put(bytemuck::cast_slice(&mesh.colours), 34962);
            attributes["COLOR_0"] = json!(access(json!({"bufferView": view, "componentType": FLOAT, "count": count, "type": "VEC3"})));
        }
        if !mesh.patterns.is_empty() {
            // stored verbatim in engine/shader space (never rotated to glTF Y-up)
            let view = put(bytemuck::cast_slice(&mesh.patterns), 34962);
            attributes["_RENDOM_PATTERN"] = json!(access(json!({"bufferView": view, "componentType": FLOAT, "count": count, "type": "VEC3"})));
        }
        let view = put(bytemuck::cast_slice(&mesh.corners), 34963);
        let corners = access(json!({"bufferView": view, "componentType": WHOLE, "count": 3 * mesh.corners.len(), "type": "SCALAR"}));
        let label = if meshes.len() == 1 { name.to_owned() } else { format!("{name}.{n:04}") };
        own.push(json!({"name": label, "primitives": [{"attributes": attributes, "indices": corners, "material": 0, "mode": 4}]}));
        nodes.push(json!({"name": label, "mesh": n}));
    }
    let numbers: Vec<usize> = (0..nodes.len()).collect();
    let text = json!({
        "asset": {"version": "2.0", "generator": "rendom bake form", "extras": {"rendom": extras}},
        // without these words a glTF is polished metal
        "materials": [{"name": "plain", "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 0.9}}],
        "scene": 0, "scenes": [{"nodes": numbers}], "nodes": nodes, "meshes": own,
        "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": data.len()}],
    });
    let mut text = text.to_string().into_bytes();
    text.resize(text.len().next_multiple_of(4), b' ');
    data.resize(data.len().next_multiple_of(4), 0);
    let all = 12 + 8 + text.len() + 8 + data.len();
    let mut file = Vec::with_capacity(all);
    file.extend_from_slice(b"glTF");
    file.extend([2u32, all as u32, text.len() as u32].iter().flat_map(|x| x.to_le_bytes()));
    file.extend_from_slice(b"JSON");
    file.extend_from_slice(&text);
    file.extend_from_slice(&(data.len() as u32).to_le_bytes());
    file.extend_from_slice(b"BIN\0");
    file.extend_from_slice(&data);
    file
}
