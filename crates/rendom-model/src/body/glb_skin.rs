//! Write a glTF 2.0 binary (`.glb`) preserving static OR skinned meshes:
//! `JOINTS_0`, `WEIGHTS_0`, `skins` + `inverseBindMatrices`, embedded PNG textures,
//! and `animations` clips. Exact inverse of `rendom_mesh::walk` (engine Z-up/-Y-front
//! <-> glTF Y-up/+Z-front).

use crate::{png, save};
use rendom_core::math::{Turn, Vec3};
use rendom_core::{Error, Failure};
use rendom_mesh::{Beyond, BoneMatrix, Interpolation, Mesh, Paint, Track};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::Path;

#[derive(Default)]
struct GlbBuf {
    data: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
    images: Vec<Value>,
    textures: Vec<Value>,
    samplers: Vec<Value>,
}

impl GlbBuf {
    fn view(&mut self, data: &[u8], target: Option<u32>) -> usize {
        self.data.resize(self.data.len().next_multiple_of(4), 0);
        let mut v = json!({
            "buffer": 0,
            "byteOffset": self.data.len(),
            "byteLength": data.len(),
        });
        if let Some(t) = target {
            v["target"] = json!(t);
        }
        self.data.extend_from_slice(data);
        self.views.push(v);
        self.views.len() - 1
    }

    fn accessor_raw(
        &mut self,
        data: &[u8],
        count: usize,
        component_type: u32,
        shape: &str,
        target: Option<u32>,
        minmax: Option<(Value, Value)>,
    ) -> usize {
        let view = self.view(data, target);
        let mut acc = json!({
            "bufferView": view,
            "componentType": component_type,
            "count": count,
            "type": shape,
        });
        if let Some((lo, hi)) = minmax {
            acc["min"] = lo;
            acc["max"] = hi;
        }
        self.accessors.push(acc);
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

/// Engine `(x, y, z)` (Z up, -Y front) -> glTF `(x, z, -y)` (Y up, +Z front).
#[inline]
fn vec_to_gltf(v: Vec3) -> [f32; 3] {
    [v[0], v[2], -v[1]]
}

#[inline]
fn scale_to_gltf(s: Vec3) -> [f32; 3] {
    [s[0], s[2], s[1]]
}

#[inline]
fn quat_to_gltf(q: Turn) -> [f32; 4] {
    let out = [q[0], q[2], -q[1], q[3]];
    let len = (out[0] * out[0] + out[1] * out[1] + out[2] * out[2] + out[3] * out[3]).sqrt();
    if len > 1e-20 && len.is_finite() {
        out.map(|x| x / len)
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

/// Conjugate an engine-space 3x4 `BoneMatrix` to a glTF column-major 4x4 matrix:
/// `M_gltf = C_TO_GLTF * M_engine * C_TO_ENGINE`.
fn bone_to_gltf_mat4(b: &BoneMatrix) -> [f32; 16] {
    type M4 = [[f64; 4]; 4];
    let c_to_eng: M4 = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let c_to_gltf: M4 = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let m: M4 = [
        [f64::from(b[0][0]), f64::from(b[1][0]), f64::from(b[2][0]), 0.0],
        [f64::from(b[0][1]), f64::from(b[1][1]), f64::from(b[2][1]), 0.0],
        [f64::from(b[0][2]), f64::from(b[1][2]), f64::from(b[2][2]), 0.0],
        [f64::from(b[0][3]), f64::from(b[1][3]), f64::from(b[2][3]), 1.0],
    ];
    let mul = |a: &M4, b: &M4| -> M4 {
        std::array::from_fn(|col| {
            std::array::from_fn(|row| (0..4).map(|k| a[k][row] * b[col][k]).sum())
        })
    };
    let g = mul(&mul(&c_to_gltf, &m), &c_to_eng);
    let mut out = [0.0f32; 16];
    for col in 0..4 {
        for row in 0..4 {
            out[col * 4 + row] = g[col][row] as f32;
        }
    }
    out
}

/// Write a `.glb` file carrying all geometry, textures, materials, skeleton, skin weights, and animation clips.
pub fn write_skinned_glb(path: &Path, mesh: &Mesh) -> Result<(), Error> {
    let mut glb = GlbBuf::default();

    for picture in &mesh.pictures {
        let bv = glb.view(&png(picture.size, &picture.pixels)?, None);
        glb.images.push(json!({
            "bufferView": bv,
            "mimeType": "image/png",
            "name": picture.name,
        }));
    }

    let materials: Vec<Value> = mesh
        .materials
        .iter()
        .map(|own| {
            let mut pbr = json!({
                "baseColorFactor": own.colour,
                "roughnessFactor": own.rough,
                "metallicFactor": own.metal,
            });
            if let Some(paint) = own.colour_picture {
                pbr["baseColorTexture"] = glb.picture(paint);
            }
            if let Some(paint) = own.rough_picture {
                pbr["metallicRoughnessTexture"] = glb.picture(paint);
            }
            let mut mat = json!({
                "name": own.name,
                "pbrMetallicRoughness": pbr,
                "emissiveFactor": own.glow,
            });
            if let Some(paint) = own.glow_picture {
                mat["emissiveTexture"] = glb.picture(paint);
            }
            if let Some((paint, scale)) = own.normal_picture {
                mat["normalTexture"] = glb.picture(paint);
                mat["normalTexture"]["scale"] = json!(scale);
            }
            if let Some((paint, strength)) = own.occlusion_picture {
                mat["occlusionTexture"] = glb.picture(paint);
                mat["occlusionTexture"]["strength"] = json!(strength);
            }
            if let Some(cutoff) = own.cut {
                mat["alphaMode"] = json!("MASK");
                mat["alphaCutoff"] = json!(cutoff);
            }
            mat
        })
        .collect();

    let mut nodes: Vec<Value> = Vec::new();
    let mut scene_roots: Vec<usize> = Vec::new();
    let mut meshes_json: Vec<Value> = Vec::new();

    let has_skin = mesh.skeleton.is_some();

    for part in mesh.parts.iter().filter(|p| p.count > 0) {
        let mut aliases: HashMap<u32, u32> = HashMap::new();
        let mut corners: Vec<usize> = Vec::new();
        let start = part.first as usize;
        let end = start + part.count as usize;
        let indices: Vec<u32> = mesh.triangles[start..end]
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

        let places: Vec<[f32; 3]> = corners
            .iter()
            .map(|&i| {
                let p = mesh
                    .skeleton
                    .as_ref()
                    .map_or(mesh.corners[i].place, |s| s.rest_places[i]);
                vec_to_gltf(p)
            })
            .collect();
        let normals: Vec<[f32; 3]> = corners
            .iter()
            .map(|&i| {
                let n = mesh
                    .skeleton
                    .as_ref()
                    .map_or(mesh.corners[i].normal, |s| s.rest_normals[i]);
                vec_to_gltf(n)
            })
            .collect();
        let colours: Vec<[f32; 4]> = corners.iter().map(|&i| mesh.corners[i].colour).collect();
        let uvs: Vec<[f32; 2]> = corners.iter().map(|&i| mesh.corners[i].uv).collect();

        let bounds = places.iter().fold(
            [[f32::INFINITY; 3], [f32::NEG_INFINITY; 3]],
            |[lo, hi], p| {
                [
                    std::array::from_fn(|k| lo[k].min(p[k])),
                    std::array::from_fn(|k| hi[k].max(p[k])),
                ]
            },
        );

        let count = corners.len();
        let pos_acc = glb.accessor_raw(
            bytemuck::cast_slice(&places),
            count,
            5126,
            "VEC3",
            Some(34962),
            Some((json!(bounds[0]), json!(bounds[1]))),
        );
        let norm_acc = glb.accessor_raw(
            bytemuck::cast_slice(&normals),
            count,
            5126,
            "VEC3",
            Some(34962),
            None,
        );
        let mut attributes = json!({
            "POSITION": pos_acc,
            "NORMAL": norm_acc,
        });
        if colours.iter().any(|c| *c != [1.0; 4]) {
            let acc = glb.accessor_raw(
                bytemuck::cast_slice(&colours),
                count,
                5126,
                "VEC4",
                Some(34962),
                None,
            );
            attributes["COLOR_0"] = json!(acc);
        }
        if uvs.iter().any(|uv| *uv != [0.0; 2]) {
            let acc = glb.accessor_raw(
                bytemuck::cast_slice(&uvs),
                count,
                5126,
                "VEC2",
                Some(34962),
                None,
            );
            attributes["TEXCOORD_0"] = json!(acc);
        }
        if let Some(skel) = &mesh.skeleton {
            let j0: Vec<[u16; 4]> = corners.iter().map(|&i| skel.weights[i].joints).collect();
            let w0: Vec<[f32; 4]> = corners.iter().map(|&i| skel.weights[i].weights).collect();
            let j_acc = glb.accessor_raw(
                bytemuck::cast_slice(&j0),
                count,
                5123, // UNSIGNED_SHORT
                "VEC4",
                Some(34962),
                None,
            );
            let w_acc = glb.accessor_raw(
                bytemuck::cast_slice(&w0),
                count,
                5126, // FLOAT
                "VEC4",
                Some(34962),
                None,
            );
            attributes["JOINTS_0"] = json!(j_acc);
            attributes["WEIGHTS_0"] = json!(w_acc);
        }

        let idx_acc = glb.accessor_raw(
            bytemuck::cast_slice(&indices),
            indices.len(),
            5125, // UNSIGNED_INT
            "SCALAR",
            Some(34963),
            None,
        );
        let node_idx = nodes.len();
        let mesh_idx = meshes_json.len();
        let mut node_obj = json!({
            "name": part.node,
            "mesh": mesh_idx,
        });
        if has_skin {
            node_obj["skin"] = json!(0);
        }
        nodes.push(node_obj);
        scene_roots.push(node_idx);
        meshes_json.push(json!({
            "name": part.node,
            "primitives": [{
                "attributes": attributes,
                "indices": idx_acc,
                "material": part.material,
            }]
        }));
    }

    let mut skins_json: Vec<Value> = Vec::new();
    let mut animations_json: Vec<Value> = Vec::new();

    if let Some(skel) = &mesh.skeleton {
        let base_bone_node = nodes.len();
        let mut children_map: Vec<Vec<usize>> = vec![Vec::new(); skel.nodes.len()];
        for (i, bn) in skel.nodes.iter().enumerate() {
            if let Some(p) = bn.parent {
                children_map[p as usize].push(base_bone_node + i);
            } else {
                scene_roots.push(base_bone_node + i);
            }
        }
        for (i, bn) in skel.nodes.iter().enumerate() {
            let mut n = json!({
                "name": bn.name,
                "translation": vec_to_gltf(bn.translation),
                "rotation": quat_to_gltf(bn.rotation),
                "scale": scale_to_gltf(bn.scale),
            });
            if !children_map[i].is_empty() {
                n["children"] = json!(children_map[i]);
            }
            nodes.push(n);
        }

        let joint_nodes: Vec<usize> = skel
            .joints
            .iter()
            .map(|j| base_bone_node + j.node as usize)
            .collect();
        let ibms: Vec<[f32; 16]> = skel
            .joints
            .iter()
            .map(|j| bone_to_gltf_mat4(&j.inverse_bind))
            .collect();
        let ibm_acc = glb.accessor_raw(
            bytemuck::cast_slice(&ibms),
            ibms.len(),
            5126,
            "MAT4",
            None,
            None,
        );
        let mut skin_obj = json!({
            "name": "skeleton",
            "joints": joint_nodes,
            "inverseBindMatrices": ibm_acc,
        });
        if skel.skin_mode == rendom_mesh::SkinMode::Dual {
            skin_obj["extras"] = json!({"rendom": {"skin": "dual"}});
        }
        skins_json.push(skin_obj);

        for clip in &skel.clips {
            let mut samplers = Vec::new();
            let mut channels = Vec::new();
            for ch in &clip.channels {
                if ch.times.is_empty() {
                    continue;
                }
                let t_min = ch.times.first().copied().unwrap_or(0.0);
                let t_max = ch.times.last().copied().unwrap_or(0.0);
                let in_acc = glb.accessor_raw(
                    bytemuck::cast_slice(&ch.times),
                    ch.times.len(),
                    5126,
                    "SCALAR",
                    None,
                    Some((json!([t_min]), json!([t_max]))),
                );
                let (path_str, out_acc) = match &ch.values {
                    Track::Translation(vals) => {
                        let gltf_v: Vec<[f32; 3]> = vals.iter().copied().map(vec_to_gltf).collect();
                        let acc = glb.accessor_raw(
                            bytemuck::cast_slice(&gltf_v),
                            gltf_v.len(),
                            5126,
                            "VEC3",
                            None,
                            None,
                        );
                        ("translation", acc)
                    }
                    Track::Rotation(vals) => {
                        let gltf_q: Vec<[f32; 4]> = vals.iter().copied().map(quat_to_gltf).collect();
                        let acc = glb.accessor_raw(
                            bytemuck::cast_slice(&gltf_q),
                            gltf_q.len(),
                            5126,
                            "VEC4",
                            None,
                            None,
                        );
                        ("rotation", acc)
                    }
                    Track::Scale(vals) => {
                        let gltf_s: Vec<[f32; 3]> = vals.iter().copied().map(scale_to_gltf).collect();
                        let acc = glb.accessor_raw(
                            bytemuck::cast_slice(&gltf_s),
                            gltf_s.len(),
                            5126,
                            "VEC3",
                            None,
                            None,
                        );
                        ("scale", acc)
                    }
                };
                let interp = match ch.interpolation {
                    Interpolation::Step => "STEP",
                    Interpolation::Linear => "LINEAR",
                    Interpolation::CubicSpline => "CUBICSPLINE",
                };
                let sampler_idx = samplers.len();
                samplers.push(json!({
                    "input": in_acc,
                    "interpolation": interp,
                    "output": out_acc,
                }));
                channels.push(json!({
                    "sampler": sampler_idx,
                    "target": {
                        "node": base_bone_node + ch.node as usize,
                        "path": path_str,
                    }
                }));
            }
            if !channels.is_empty() {
                animations_json.push(json!({
                    "name": clip.name,
                    "samplers": samplers,
                    "channels": channels,
                }));
            }
        }
    }

    let mut document = json!({
        "asset": {"version": "2.0", "generator": "rendom model body"},
        "scene": 0,
        "scenes": [{"nodes": scene_roots}],
        "nodes": nodes,
        "meshes": meshes_json,
        "materials": materials,
        "bufferViews": glb.views,
        "accessors": glb.accessors,
        "buffers": [{"byteLength": glb.data.len()}],
    });
    if !glb.textures.is_empty() {
        document["images"] = json!(glb.images);
        document["textures"] = json!(glb.textures);
        document["samplers"] = json!(glb.samplers);
    }
    if !skins_json.is_empty() {
        document["skins"] = json!(skins_json);
    }
    if !animations_json.is_empty() {
        document["animations"] = json!(animations_json);
    }

    let mut text = document.to_string().into_bytes();
    text.resize(text.len().next_multiple_of(4), b' ');
    glb.data.resize(glb.data.len().next_multiple_of(4), 0);
    let size = u32::try_from(28 + text.len() + glb.data.len()).map_err(|_| {
        Error::new(
            Failure::Refused,
            "model.size",
            "GLB exceeds 4 GiB",
            "reduce the mesh or image size",
        )
    })?;
    let mut file = Vec::with_capacity(size as usize);
    file.extend_from_slice(b"glTF");
    file.extend([2u32, size, text.len() as u32].into_iter().flat_map(u32::to_le_bytes));
    file.extend_from_slice(b"JSON");
    file.extend_from_slice(&text);
    file.extend_from_slice(&(glb.data.len() as u32).to_le_bytes());
    file.extend_from_slice(b"BIN\0");
    file.extend_from_slice(&glb.data);
    save(path, &file)
}
