use crate::{png, save};
use rendom_core::{Error, Failure};
use rendom_mesh::{Beyond, Mesh, Paint};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::Path;

#[derive(Default)]
struct Glb {
    data: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
    images: Vec<Value>,
    textures: Vec<Value>,
    samplers: Vec<Value>,
}

impl Glb {
    fn view(&mut self, data: &[u8], target: Option<u32>) -> usize {
        self.data.resize(self.data.len().next_multiple_of(4), 0);
        let mut view =
            json!({"buffer": 0, "byteOffset": self.data.len(), "byteLength": data.len()});
        if let Some(target) = target {
            view["target"] = json!(target);
        }
        self.data.extend_from_slice(data);
        self.views.push(view);
        self.views.len() - 1
    }

    fn accessor(
        &mut self,
        data: &[u8],
        count: usize,
        shape: &str,
        bounds: Option<[[f32; 3]; 2]>,
    ) -> usize {
        let scalar = shape == "SCALAR";
        let view = self.view(data, Some(if scalar { 34963 } else { 34962 }));
        let mut accessor = json!({"bufferView": view, "componentType": if scalar { 5125 } else { 5126 }, "type": shape, "count": count});
        if let Some([low, high]) = bounds {
            accessor["min"] = json!(low);
            accessor["max"] = json!(high);
        }
        self.accessors.push(accessor);
        self.accessors.len() - 1
    }

    fn picture(&mut self, paint: Paint) -> Value {
        let [wrap_s, wrap_t] = paint.beyond.map(|mode| match mode {
            Beyond::Repeat => 10497,
            Beyond::Mirror => 33648,
            Beyond::Hold => 33071,
        });
        let index = self.textures.len();
        self.textures
            .push(json!({"source": paint.picture, "sampler": index}));
        self.samplers
            .push(json!({"wrapS": wrap_s, "wrapT": wrap_t}));
        json!({"index": index})
    }
}

fn turned(v: [f32; 3]) -> [f32; 3] {
    [v[0], v[2], -v[1]]
}

pub fn write(path: &Path, mesh: &Mesh) -> Result<(), Error> {
    let mut glb = Glb::default();
    for picture in &mesh.pictures {
        let buffer_view = glb.view(&png(picture.size, &picture.pixels)?, None);
        glb.images.push(
            json!({"bufferView": buffer_view, "mimeType": "image/png", "name": picture.name}),
        );
    }
    let materials: Vec<_> = mesh.materials.iter().map(|own| {
        let mut pbr = json!({"baseColorFactor": own.colour, "roughnessFactor": own.rough, "metallicFactor": own.metal});
        if let Some(paint) = own.colour_picture {
            pbr["baseColorTexture"] = glb.picture(paint);
        }
        if let Some(paint) = own.rough_picture {
            pbr["metallicRoughnessTexture"] = glb.picture(paint);
        }
        let mut material = json!({"name": own.name, "pbrMetallicRoughness": pbr, "emissiveFactor": own.glow});
        if let Some(paint) = own.glow_picture {
            material["emissiveTexture"] = glb.picture(paint);
        }
        if let Some((paint, scale)) = own.normal_picture {
            material["normalTexture"] = glb.picture(paint);
            material["normalTexture"]["scale"] = json!(scale);
        }
        if let Some((paint, strength)) = own.occlusion_picture {
            material["occlusionTexture"] = glb.picture(paint);
            material["occlusionTexture"]["strength"] = json!(strength);
        }
        if let Some(cutoff) = own.cut {
            material["alphaMode"] = json!("MASK");
            material["alphaCutoff"] = json!(cutoff);
            material["doubleSided"] = json!(true);
        }
        material
    }).collect();
    let mut nodes = Vec::new();
    let mut meshes = Vec::new();
    for part in mesh.parts.iter().filter(|part| part.count > 0) {
        let mut aliases = HashMap::new();
        let mut corners = Vec::new();
        let start = part.first as usize;
        let end = start + part.count as usize;
        let indices: Vec<_> = mesh.triangles[start..end]
            .iter()
            .flatten()
            .map(|&index| {
                *aliases.entry(index).or_insert_with(|| {
                    let local = corners.len() as u32;
                    corners.push(index as usize);
                    local
                })
            })
            .collect();
        let places: Vec<_> = corners
            .iter()
            .map(|&i| turned(mesh.corners[i].place))
            .collect();
        let normals: Vec<_> = corners
            .iter()
            .map(|&i| turned(mesh.corners[i].normal))
            .collect();
        let colours: Vec<_> = corners.iter().map(|&i| mesh.corners[i].colour).collect();
        let uvs: Vec<_> = corners.iter().map(|&i| mesh.corners[i].uv).collect();
        let bounds = places.iter().fold(
            [[f32::INFINITY; 3], [f32::NEG_INFINITY; 3]],
            |[low, high], p| {
                [
                    std::array::from_fn(|i| low[i].min(p[i])),
                    std::array::from_fn(|i| high[i].max(p[i])),
                ]
            },
        );
        let count = corners.len();
        let place = glb.accessor(bytemuck::cast_slice(&places), count, "VEC3", Some(bounds));
        let normal = glb.accessor(bytemuck::cast_slice(&normals), count, "VEC3", None);
        let mut attributes = json!({"POSITION": place, "NORMAL": normal});
        if colours.iter().any(|c| *c != [1.0; 4]) {
            attributes["COLOR_0"] =
                json!(glb.accessor(bytemuck::cast_slice(&colours), count, "VEC4", None));
        }
        if uvs.iter().any(|uv| *uv != [0.0; 2]) {
            attributes["TEXCOORD_0"] =
                json!(glb.accessor(bytemuck::cast_slice(&uvs), count, "VEC2", None));
        }
        if !mesh.patterns.is_empty() {
            let patterns: Vec<_> = corners.iter().map(|&i| mesh.patterns[i]).collect();
            attributes["_RENDOM_PATTERN"] =
                json!(glb.accessor(bytemuck::cast_slice(&patterns), count, "VEC3", None));
        }
        let indices = glb.accessor(
            bytemuck::cast_slice(&indices),
            indices.len(),
            "SCALAR",
            None,
        );
        nodes.push(json!({"name": part.node, "mesh": meshes.len()}));
        meshes.push(json!({"name": part.node, "primitives": [{"attributes": attributes, "indices": indices, "material": part.material}]}));
    }
    let mut document = json!({
        "asset": {"version": "2.0", "generator": "rendom model"},
        "scene": 0, "scenes": [{"nodes": (0..nodes.len()).collect::<Vec<_>>()}],
        "nodes": nodes, "meshes": meshes, "materials": materials,
        "bufferViews": glb.views, "accessors": glb.accessors,
        "buffers": [{"byteLength": glb.data.len()}],
    });
    if !glb.textures.is_empty() {
        document["images"] = json!(glb.images);
        document["textures"] = json!(glb.textures);
        document["samplers"] = json!(glb.samplers);
    }
    let mut text = document.to_string().into_bytes();
    text.resize(text.len().next_multiple_of(4), b' ');
    glb.data.resize(glb.data.len().next_multiple_of(4), 0);
    let size = u32::try_from(28 + text.len() + glb.data.len()).map_err(|_| {
        Error::new(
            Failure::Refused,
            "model.size",
            "GLB exceeds 4 GiB",
            "reduce the input mesh or image sizes",
        )
    })?;
    let mut file = Vec::with_capacity(size as usize);
    file.extend_from_slice(b"glTF");
    file.extend(
        [2, size, text.len() as u32]
            .into_iter()
            .flat_map(u32::to_le_bytes),
    );
    file.extend_from_slice(b"JSON");
    file.extend_from_slice(&text);
    file.extend_from_slice(&(glb.data.len() as u32).to_le_bytes());
    file.extend_from_slice(b"BIN\0");
    file.extend_from_slice(&glb.data);
    save(path, &file)
}
