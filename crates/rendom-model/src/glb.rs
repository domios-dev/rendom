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
        self.accessor_typed(data, count, shape, if shape == "SCALAR" { 5125 } else { 5126 }, bounds)
    }

    fn accessor_typed(
        &mut self,
        data: &[u8],
        count: usize,
        shape: &str,
        component_type: u32,
        bounds: Option<[[f32; 3]; 2]>,
    ) -> usize {
        let scalar = shape == "SCALAR";
        let view = self.view(data, Some(if scalar { 34963 } else { 34962 }));
        let mut accessor = json!({"bufferView": view, "componentType": component_type, "type": shape, "count": count});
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
        if let Some(paint) = own.paint_picture {
            material["extras"] = json!({"rendom": {"paint": glb.picture(paint)}});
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
        if let Some(fol) = &mesh.foliage {
            let winds: Vec<[f32; 4]> = corners
                .iter()
                .map(|&i| {
                    let w = fol.corners.get(i).copied().unwrap_or_default();
                    [w.branch_along, w.stiffness, w.leaf_flutter, w.phase]
                })
                .collect();
            let pivots: Vec<[f32; 3]> = corners
                .iter()
                .map(|&i| turned(fol.corners.get(i).copied().unwrap_or_default().pivot))
                .collect();
            let ids: Vec<[u16; 4]> = corners
                .iter()
                .map(|&i| {
                    let w = fol.corners.get(i).copied().unwrap_or_default();
                    [
                        w.branch_id,
                        u16::from(w.level),
                        w.role as u16,
                        (w.trunk_flex.clamp(0.0, 1.0) * 65535.0).round() as u16,
                    ]
                })
                .collect();
            attributes["_RENDOM_WIND"] =
                json!(glb.accessor(bytemuck::cast_slice(&winds), count, "VEC4", None));
            attributes["_RENDOM_WIND_PIVOT"] =
                json!(glb.accessor(bytemuck::cast_slice(&pivots), count, "VEC3", None));
            attributes["_RENDOM_WIND_ID"] =
                json!(glb.accessor_typed(bytemuck::cast_slice(&ids), count, "VEC4", 5123, None));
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
    let mut asset = json!({"version": "2.0", "generator": "rendom model"});
    if let Some(fol) = &mesh.foliage {
        let branches: Vec<Value> = fol
            .branches
            .iter()
            .map(|b| {
                let role = match b.role {
                    rendom_mesh::WindRole::Sways => "sways",
                    rendom_mesh::WindRole::Hangs => "hangs",
                    rendom_mesh::WindRole::Rigid => "rigid",
                };
                json!({
                    "parent": b.parent,
                    "level": b.level,
                    "role": role,
                    "pivot": turned(b.pivot),
                    "tip": turned(b.tip),
                    "radius": b.radius,
                    "stiffness": b.stiffness,
                    "damping": b.damping,
                    "phase": b.phase,
                    "drag": b.drag,
                })
            })
            .collect();
        let mut lod = json!({});
        if let Some(mid) = &fol.middle {
            let c_floats: Vec<[f32; 12]> = mid
                .corners
                .iter()
                .map(|c| {
                    [
                        c.place[0], c.place[1], c.place[2], c.normal[0], c.normal[1], c.normal[2],
                        c.uv[0], c.uv[1], c.colour[0], c.colour[1], c.colour[2], c.colour[3],
                    ]
                })
                .collect();
            let c_bv = glb.view(bytemuck::cast_slice(&c_floats), None);
            let t_bv = glb.view(bytemuck::cast_slice(&mid.triangles), None);
            let mut w_bytes = Vec::with_capacity(mid.wind.len() * 40);
            for w in &mid.wind {
                let f = [
                    w.branch_along, w.stiffness, w.leaf_flutter, w.phase, w.trunk_flex,
                    w.pivot[0], w.pivot[1], w.pivot[2],
                ];
                let u = [w.branch_id, u16::from(w.level), w.role as u16, 0u16];
                w_bytes.extend_from_slice(bytemuck::cast_slice(&f));
                w_bytes.extend_from_slice(bytemuck::cast_slice(&u));
            }
            let w_bv = glb.view(&w_bytes, None);
            let parts: Vec<Value> = mid
                .parts
                .iter()
                .map(|p| {
                    json!({
                        "node": p.node,
                        "material": p.material,
                        "first": p.first,
                        "count": p.count,
                        "cut": p.cut,
                    })
                })
                .collect();
            lod["middle"] = json!({
                "cornersBufferView": c_bv,
                "trianglesBufferView": t_bv,
                "windBufferView": w_bv,
                "parts": parts,
                "area_ratio": mid.area_ratio,
            });
        }
        if let Some(vox) = &fol.voxels {
            let bv = glb.view(bytemuck::cast_slice(&vox.voxels), None);
            let cbv = glb.view(bytemuck::cast_slice(&vox.coarse_voxels), None);
            lod["voxels"] = json!({
                "bounds": [vox.bounds[0], vox.bounds[1]],
                "dims": vox.dims,
                "bufferView": bv,
                "coarse_dims": vox.coarse_dims,
                "coarseBufferView": cbv,
                "area_ratio": vox.area_ratio,
            });
        }
        if let Some(im) = &fol.impostor {
            let a_bv = glb.view(&im.albedo_alpha, None);
            let n_bv = glb.view(&im.normal_depth, None);
            lod["impostor"] = json!({
                "grid": im.grid,
                "tile_size": im.tile_size,
                "center": im.center,
                "radius": im.radius,
                "hemisphere": im.hemisphere,
                "albedoBufferView": a_bv,
                "normalBufferView": n_bv,
            });
        }
        asset["extras"] = json!({
            "rendom": {
                "foliage": {
                    "schema": rendom_mesh::FOLIAGE_SCHEMA,
                    "kind": fol.species.kind.as_str(),
                    "wood": fol.species.wood,
                    "stiffness": fol.species.stiffness,
                    "damping": fol.species.damping,
                    "flutter_hz": fol.species.flutter_hz,
                    "tear_speed": fol.species.tear_speed,
                    "pale_underside": fol.species.pale_underside,
                    "wood_materials": fol.species.wood_materials,
                    "foliage_materials": fol.species.foliage_materials,
                    "branches": branches,
                    "lod": lod,
                }
            }
        });
    }
    let mut document = json!({
        "asset": asset,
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

/// Non-destructively appends a screen-projected overpaint RGBA PNG layer (`extras.rendom.paint`)
/// onto a copy of an existing `.glb` file, preserving all skins, animations, materials, textures,
/// and vertex attributes verbatim.
pub fn append_paint_to_glb(
    src_bytes: &[u8],
    paint_png: &[u8],
    paint_name: &str,
    materials_filter: Option<&[bool]>,
) -> Result<Vec<u8>, Error> {
    if src_bytes.len() < 20 || &src_bytes[0..4] != b"glTF" {
        return Err(Error::new(
            Failure::Refused,
            "model.glb",
            "source mesh is not a binary .glb file",
            "convert the model to .glb first",
        ));
    }
    let json_len = u32::from_le_bytes(src_bytes[12..16].try_into().unwrap()) as usize;
    let json_type = u32::from_le_bytes(src_bytes[16..20].try_into().unwrap());
    if json_type != 0x4E4F_534A || 20 + json_len > src_bytes.len() {
        return Err(Error::new(
            Failure::Refused,
            "model.glb",
            "malformed GLB JSON chunk",
            "re-export the model as a valid .glb",
        ));
    }
    let mut doc: Value = serde_json::from_slice(&src_bytes[20..20 + json_len]).map_err(|e| {
        Error::new(
            Failure::Refused,
            "model.glb",
            format!("invalid GLB JSON: {e}"),
            "re-export the model as a valid .glb",
        )
    })?;
    let bin_start = 20 + json_len;
    let mut bin: Vec<u8> = if bin_start + 8 <= src_bytes.len()
        && &src_bytes[bin_start + 4..bin_start + 8] == b"BIN\0"
    {
        let bin_len =
            u32::from_le_bytes(src_bytes[bin_start..bin_start + 4].try_into().unwrap()) as usize;
        let end = (bin_start + 8 + bin_len).min(src_bytes.len());
        src_bytes[bin_start + 8..end].to_vec()
    } else {
        Vec::new()
    };

    bin.resize(bin.len().next_multiple_of(4), 0);
    let byte_offset = bin.len();
    let byte_length = paint_png.len();
    bin.extend_from_slice(paint_png);
    bin.resize(bin.len().next_multiple_of(4), 0);

    let root = doc.as_object_mut().ok_or_else(|| {
        Error::new(
            Failure::Refused,
            "model.glb",
            "GLB root JSON is not an object",
            "re-export the model as a valid .glb",
        )
    })?;

    // Ensure buffers[0].byteLength covers the appended PNG.
    let buffers = root
        .entry("buffers")
        .or_insert_with(|| json!([]))
        .as_array_mut()
        .unwrap();
    if buffers.is_empty() {
        buffers.push(json!({"byteLength": bin.len()}));
    } else {
        buffers[0]["byteLength"] = json!(bin.len());
    }

    let views = root
        .entry("bufferViews")
        .or_insert_with(|| json!([]))
        .as_array_mut()
        .unwrap();
    let bv_idx = views.len();
    views.push(json!({"buffer": 0, "byteOffset": byte_offset, "byteLength": byte_length}));

    let images = root
        .entry("images")
        .or_insert_with(|| json!([]))
        .as_array_mut()
        .unwrap();
    let img_idx = images.len();
    images.push(json!({"bufferView": bv_idx, "mimeType": "image/png", "name": paint_name}));

    let samplers = root
        .entry("samplers")
        .or_insert_with(|| json!([]))
        .as_array_mut()
        .unwrap();
    let samp_idx = samplers.len();
    samplers.push(json!({"wrapS": 33071, "wrapT": 33071}));

    let textures = root
        .entry("textures")
        .or_insert_with(|| json!([]))
        .as_array_mut()
        .unwrap();
    let tex_idx = textures.len();
    textures.push(json!({"source": img_idx, "sampler": samp_idx}));

    let has_materials = root
        .get("materials")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty());
    if !has_materials {
        root.insert(
            "materials".into(),
            json!([{"name": "default", "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0]}}]),
        );
        if let Some(meshes) = root.get_mut("meshes").and_then(Value::as_array_mut) {
            for m in meshes {
                if let Some(prims) = m.get_mut("primitives").and_then(Value::as_array_mut) {
                    for p in prims {
                        if let Some(obj) = p.as_object_mut() {
                            obj.entry("material").or_insert_with(|| json!(0));
                        }
                    }
                }
            }
        }
    }
    if let Some(materials) = root.get_mut("materials").and_then(Value::as_array_mut) {
        for (mi, mat) in materials.iter_mut().enumerate() {
            if let Some(filter) = materials_filter
                && !filter.get(mi).copied().unwrap_or(false)
            {
                continue;
            }
            if let Some(mobj) = mat.as_object_mut() {
                let extras = mobj.entry("extras").or_insert_with(|| json!({}));
                if !extras.is_object() {
                    *extras = json!({});
                }
                let rendom = extras
                    .as_object_mut()
                    .unwrap()
                    .entry("rendom")
                    .or_insert_with(|| json!({}));
                if !rendom.is_object() {
                    *rendom = json!({});
                }
                rendom
                    .as_object_mut()
                    .unwrap()
                    .insert("paint".into(), json!({"index": tex_idx}));
            }
        }
    }

    let mut text = serde_json::to_vec(&doc).map_err(|e| {
        Error::new(
            Failure::Engine,
            "model.glb",
            format!("cannot serialize GLB JSON: {e}"),
            "retry",
        )
    })?;
    text.resize(text.len().next_multiple_of(4), b' ');
    let total_size = u32::try_from(28 + text.len() + bin.len()).map_err(|_| {
        Error::new(
            Failure::Refused,
            "model.size",
            "GLB exceeds 4 GiB",
            "reduce --atlas size",
        )
    })?;
    let mut out = Vec::with_capacity(total_size as usize);
    out.extend_from_slice(b"glTF");
    out.extend(
        [2u32, total_size, text.len() as u32]
            .into_iter()
            .flat_map(u32::to_le_bytes),
    );
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&text);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin);
    Ok(out)
}
