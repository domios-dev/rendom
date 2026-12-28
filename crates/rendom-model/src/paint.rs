use crate::atlas::atlas_size;
use crate::maps::{
    EMPTY, add_picture, atlas_texels, byte, corners, decode, encode, gutter, neighbours, normal,
    place,
};
use crate::view::{AXES, View, raster_view};
use crate::{png, refused, save};
use rendom_core::Error;
use rendom_core::math::dot;
use rendom_mesh::{Mesh, Picture};
use serde::Serialize;
use serde_json::json;
use std::collections::{BTreeMap, VecDeque};
use std::io::BufReader;
use std::path::Path;

pub fn views(mesh: &Mesh, size: u32, folder: &Path) -> Result<Vec<&'static str>, Error> {
    atlas_size(size)?;
    let mut entries = Vec::new();
    for (name, across, down, toward) in AXES {
        let view = View::new(mesh, [across, down, toward], size);
        let samples = raster_view(mesh, view);
        let near = samples
            .iter()
            .map(|s| s.depth)
            .fold(f32::NEG_INFINITY, f32::max);
        let far = samples
            .iter()
            .filter(|s| s.face != EMPTY)
            .map(|s| s.depth)
            .fold(f32::INFINITY, f32::min);
        let mut clay = Vec::with_capacity(samples.len() * 4);
        let mut depth = Vec::with_capacity(samples.len() * 2);
        let mut outline = Vec::with_capacity(samples.len() * 4);
        for (i, sample) in samples.iter().enumerate() {
            if sample.face == EMPTY {
                clay.extend([0; 4]);
                depth.extend([0; 2]);
                outline.extend([0; 4]);
                continue;
            }
            let n = normal(corners(mesh, sample.face), sample.bary);
            let value = byte(0.57 + 0.25 * dot(n, toward).max(0.0) + 0.13 * dot(n, down).abs());
            clay.extend([value, value, value, 255]);
            let depth_value = 1
                + (65534.0 * (sample.depth - far) / (near - far).max(1e-8)).clamp(0.0, 65534.0)
                    as u16;
            depth.extend(depth_value.to_be_bytes());
            let edge = neighbours(i as u32, size).any(|j| {
                j.is_none_or(|j| {
                    samples[j as usize].face == EMPTY
                        || (samples[j as usize].depth - sample.depth).abs() > 5.0 * view.step
                })
            });
            outline.extend(if edge { [255; 4] } else { [0; 4] });
        }
        let [paint, relief, edges] = [
            format!("{name}.png"),
            format!("{name}-depth.png"),
            format!("{name}-outline.png"),
        ];
        save(&folder.join(&paint), &png([size; 2], &clay)?)?;
        save(&folder.join(&edges), &png([size; 2], &outline)?)?;
        save(&folder.join(&relief), &depth_png(size, &depth)?)?;
        entries.push(
            json!({"name": name, "image": paint, "depth": relief, "outline": edges,
            "right": across, "down": down, "toward_camera": toward,
            "far_m": far, "near_m": near, "metres_per_pixel": view.step, "centre_m": view.middle}),
        );
    }
    let manifest = json!({"schema": "rendom.model.views/1", "size": size, "views": entries});
    save(&folder.join("views.json"), manifest.to_string().as_bytes())?;
    Ok(AXES.map(|(name, _, _, _)| name).to_vec())
}

fn depth_png(size: u32, depth: &[u8]) -> Result<Vec<u8>, Error> {
    let mut bytes = Vec::new();
    let mut encoder = png::Encoder::new(&mut bytes, size, size);
    encoder.set_color(png::ColorType::Grayscale);
    encoder.set_depth(png::BitDepth::Sixteen);
    let fail = |e: png::EncodingError| refused(e.to_string(), "check the view size");
    let mut writer = encoder.write_header().map_err(fail)?;
    writer.write_image_data(depth).map_err(fail)?;
    writer.finish().map_err(fail)?;
    Ok(bytes)
}

fn read_picture(path: &Path) -> Result<Picture, Error> {
    let fail = |why: String| {
        refused(
            format!("{}: {why}", path.display()),
            "supply a square RGB or RGBA PNG of 64 to 4096 pixels",
        )
    };
    let file = std::fs::File::open(path).map_err(|e| fail(e.to_string()))?;
    let mut decoder = png::Decoder::new_with_limits(
        BufReader::new(file),
        png::Limits {
            bytes: 96 * 1024 * 1024,
        },
    );
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().map_err(|e| fail(e.to_string()))?;
    let size = reader.info().width;
    if size != reader.info().height {
        return Err(fail("image is not square".into()));
    }
    atlas_size(size)?;
    let mut data = vec![0; reader.output_buffer_size()];
    let info = reader
        .next_frame(&mut data)
        .map_err(|e| fail(e.to_string()))?;
    let data = &data[..info.buffer_size()];
    let pixels = match info.color_type {
        png::ColorType::Rgba => data.to_vec(),
        png::ColorType::Rgb => data
            .chunks_exact(3)
            .flat_map(|p| [p[0], p[1], p[2], 255])
            .collect(),
        _ => return Err(fail("image must contain RGB colour channels".into())),
    };
    Ok(Picture {
        name: path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into(),
        size: [size; 2],
        pixels,
    })
}

#[derive(Serialize)]
pub struct Painted {
    pub size: u32,
    pub projected_texels: usize,
    pub filled_texels: usize,
    pub fallback_texels: usize,
}

pub fn paint_atlas(mesh: &Mesh, atlas: &Path, padding: u32) -> Result<(Mesh, Painted), Error> {
    let picture = read_picture(atlas)?;
    let size = picture.size[0];
    let texels = atlas_texels(mesh, size)?;
    let turn_face = tall_chart_faces(mesh);
    let mut pixels = vec![None; (size * size) as usize];
    for y in 0..size {
        for x in 0..size {
            let i = (y * size + x) as usize;
            let face = texels[i].face;
            if face == EMPTY {
                continue;
            }
            let (sx, sy) = if turn_face[face as usize] {
                (y, x)
            } else {
                (x, y)
            };
            let si = (sy * size + sx) as usize * 4;
            let p = &picture.pixels[si..si + 4];
            if p[3] > 0 {
                pixels[i] = Some([p[0], p[1], p[2], 255]);
            }
        }
    }
    install(mesh, size, padding, &texels, pixels)
}

/// Returns true for faces belonging to a UV chart whose long axis lies along V rather than U
/// (`v_span > u_span * 1.05`), so directional grain in an atlas follows the length of each part.
fn tall_chart_faces(mesh: &Mesh) -> Vec<bool> {
    let n_faces = mesh.triangles.len();
    let mut turn = vec![false; n_faces];
    if n_faces == 0 || mesh.corners.is_empty() {
        return turn;
    }
    // Group faces connected in UV space via quantized corner UVs.
    let mut uv_to_faces: BTreeMap<[i32; 2], Vec<usize>> = BTreeMap::new();
    for (fi, tri) in mesh.triangles.iter().enumerate() {
        for &ci in tri {
            let uv = mesh.corners[ci as usize].uv;
            let key = [(uv[0] * 10000.0).round() as i32, (uv[1] * 10000.0).round() as i32];
            uv_to_faces.entry(key).or_default().push(fi);
        }
    }
    let mut visited = vec![false; n_faces];
    let mut stack = Vec::new();
    let mut comp = Vec::new();
    for start in 0..n_faces {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        stack.push(start);
        comp.clear();
        let mut u_min = f32::INFINITY;
        let mut u_max = f32::NEG_INFINITY;
        let mut v_min = f32::INFINITY;
        let mut v_max = f32::NEG_INFINITY;
        while let Some(fi) = stack.pop() {
            comp.push(fi);
            for &ci in &mesh.triangles[fi] {
                let uv = mesh.corners[ci as usize].uv;
                u_min = u_min.min(uv[0]);
                u_max = u_max.max(uv[0]);
                v_min = v_min.min(uv[1]);
                v_max = v_max.max(uv[1]);
                let key = [(uv[0] * 10000.0).round() as i32, (uv[1] * 10000.0).round() as i32];
                if let Some(nbrs) = uv_to_faces.get(&key) {
                    for &nf in nbrs {
                        if !visited[nf] {
                            visited[nf] = true;
                            stack.push(nf);
                        }
                    }
                }
            }
        }
        if (v_max - v_min) > (u_max - u_min) * 1.05 {
            for &fi in &comp {
                turn[fi] = true;
            }
        }
    }
    turn
}

pub fn paint_views(
    mesh: &Mesh,
    painted: &BTreeMap<String, &Path>,
    size: u32,
    padding: u32,
) -> Result<(Mesh, Painted), Error> {
    let texels = atlas_texels(mesh, size)?;
    let mut projectors = Vec::new();
    for (name, path) in painted {
        let Some(&(_, across, down, toward)) = AXES.iter().find(|(axis, _, _, _)| *axis == name)
        else {
            return Err(refused(
                format!("unknown view {name}"),
                "use front, right, back, left, top or bottom",
            ));
        };
        let picture = read_picture(path)?;
        if projectors
            .first()
            .is_some_and(|(first, _, _): &(View, _, _)| first.size != picture.size[0])
        {
            return Err(refused(
                "painted view dimensions differ",
                "keep the common size from rendom model views",
            ));
        }
        let view = View::new(mesh, [across, down, toward], picture.size[0]);
        let depth = raster_view(mesh, view);
        projectors.push((view, picture.pixels, depth));
    }
    let pixels = texels
        .iter()
        .map(|texel| {
            if texel.face == EMPTY {
                return None;
            }
            let corners = corners(mesh, texel.face);
            let p = place(corners, texel.weight);
            let n = normal(corners, texel.weight);
            let mut rgb = [0.0; 3];
            let mut total = 0.0;
            for (view, picture, depth) in &projectors {
                let facing = dot(n, view.axes[2]);
                if facing < 0.1 {
                    continue;
                }
                let [x, y, z] = view.project(p);
                let [x, y] = [x.floor() as u32, y.floor() as u32];
                if x >= view.size || y >= view.size {
                    continue;
                }
                let at = (y * view.size + x) as usize;
                if depth[at].face == EMPTY
                    || depth[at].depth - z > view.step * (0.9 / facing).min(2.5)
                {
                    continue;
                }
                let pixel = &picture[4 * at..4 * at + 4];
                let weight = facing.powi(4) * f32::from(pixel[3]) / 255.0;
                for i in 0..3 {
                    rgb[i] += weight * decode(pixel[i]);
                }
                total += weight;
            }
            (total > 0.0).then(|| {
                [
                    encode(rgb[0] / total),
                    encode(rgb[1] / total),
                    encode(rgb[2] / total),
                    255,
                ]
            })
        })
        .collect();
    install(mesh, size, padding, &texels, pixels)
}

fn install(
    mesh: &Mesh,
    size: u32,
    padding: u32,
    texels: &[crate::maps::Texel],
    mut pixels: Vec<Option<[u8; 4]>>,
) -> Result<(Mesh, Painted), Error> {
    if padding > size / 16 {
        return Err(refused(
            "padding is too large for this atlas",
            "use at most one sixteenth of the edge",
        ));
    }
    if mesh.materials.iter().any(|m| m.cut.is_some()) {
        return Err(refused(
            "paint requires solid materials",
            "supply a mesh without alpha cutouts",
        ));
    }
    let projected_texels = pixels.iter().flatten().count();
    if projected_texels == 0 {
        return Err(refused(
            "no painted pixels land on the model",
            "use the matching atlas or views without changing their framing",
        ));
    }
    let mut queue = VecDeque::new();
    for (i, pix) in pixels.iter().enumerate() {
        if pix.is_some()
            && neighbours(i as u32, size)
                .flatten()
                .any(|j| texels[j as usize].face != EMPTY && pixels[j as usize].is_none())
        {
            queue.push_back(i as u32);
        }
    }
    let mut filled_texels = 0;
    while let Some(at) = queue.pop_front() {
        for next in neighbours(at, size).flatten().map(|p| p as usize) {
            if texels[next].face != EMPTY && pixels[next].is_none() {
                pixels[next] = pixels[at as usize];
                queue.push_back(next as u32);
                filled_texels += 1;
            }
        }
    }
    let mut material = vec![0; mesh.triangles.len()];
    for part in &mesh.parts {
        let start = part.first as usize;
        material[start..start + part.count as usize].fill(part.material as usize);
    }
    let mut fallback_texels = 0;
    for (i, pix) in pixels.iter_mut().enumerate() {
        let texel = texels[i];
        if pix.is_some() || texel.face == EMPTY {
            continue;
        }
        let own = &mesh.materials[material[texel.face as usize]];
        let v = corners(mesh, texel.face);
        let uv = std::array::from_fn(|j| dot(v.map(|c| c.uv[j]), texel.weight));
        let base = own.colour_picture.map_or([1.0; 3], |p| {
            crate::maps::source_picture(&mesh.pictures[p.picture as usize], p, uv, false)
        });
        *pix = Some(std::array::from_fn(|j| {
            if j == 3 {
                255
            } else {
                encode(base[j] * own.colour[j] * dot(v.map(|c| c.colour[j]), texel.weight))
            }
        }));
        fallback_texels += 1;
    }
    let owners = gutter(pixels.iter().map(Option::is_some), size, padding);
    let pixels = owners
        .into_iter()
        .flat_map(|p| pixels.get(p as usize).copied().flatten().unwrap_or([0; 4]))
        .collect();
    let mut mesh = mesh.clone();
    let paint = add_picture(&mut mesh, "paint", size, pixels);
    for corner in &mut mesh.corners {
        corner.colour = [1.0; 4];
    }
    for material in &mut mesh.materials {
        material.colour = [1.0; 4];
        material.colour_picture = Some(paint);
    }
    Ok((
        mesh,
        Painted {
            size,
            projected_texels,
            filled_texels,
            fallback_texels,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rendom_mesh::{Corner, Material, Part};

    #[test]
    fn tall_chart_turns_atlas_grain_to_long_axis() {
        // Two disjoint quad charts: chart 0 is wide (u=[0.05..0.45], v=[0.05..0.15]),
        // chart 1 is tall (u=[0.60..0.70], v=[0.05..0.85]).
        let mk = |u: f32, v: f32, x: f32, y: f32| Corner {
            place: [x, y, 0.0],
            normal: [0.0, 0.0, 1.0],
            uv: [u, v],
            colour: [1.0; 4],
        };
        let mesh = Mesh {
            corners: vec![
                mk(0.05, 0.05, 0.0, 0.0),
                mk(0.45, 0.05, 0.4, 0.0),
                mk(0.45, 0.15, 0.4, 0.1),
                mk(0.05, 0.15, 0.0, 0.1),
                mk(0.60, 0.05, 1.0, 0.0),
                mk(0.70, 0.05, 1.1, 0.0),
                mk(0.70, 0.85, 1.1, 0.8),
                mk(0.60, 0.85, 1.0, 0.8),
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]],
            parts: vec![Part {
                node: "all".into(),
                first: 0,
                count: 4,
                material: 0,
                cut: false,
            }],
            materials: vec![Material::default()],
            pictures: Vec::new(),
            bounds: [[0.0, 0.0, 0.0], [1.1, 0.8, 0.0]],
            skeleton: None,
            foliage: None,
            moments: Vec::new(),
            patterns: Vec::new(),
            ignored: Default::default(),
        };
        let turn = tall_chart_faces(&mesh);
        assert_eq!(turn, vec![false, false, true, true]);
    }
}
