use crate::atlas::atlas_size;
use crate::view::raster_triangle;
use crate::{check, png, refused, save};
use parry3d::math::Vector;
use parry3d::query::{PointQueryWithLocation, Ray, RayCast};
use parry3d::shape::TriMesh;
use rayon::prelude::*;
use rendom_core::Error;
use rendom_core::math::{Vec3, add, cross, dot, normalize, scale, sub};
use rendom_mesh::{Beyond, Corner, Material, Mesh, Paint, Picture};
use serde::Serialize;
use std::collections::VecDeque;
use std::path::Path;

#[derive(Clone, Copy)]
pub(crate) struct Texel {
    pub face: u32,
    pub weight: Vec3,
}

pub(crate) const EMPTY: u32 = u32::MAX;

pub(crate) fn atlas_texels(mesh: &Mesh, size: u32) -> Result<Vec<Texel>, Error> {
    atlas_size(size)?;
    let audit = check(mesh, size);
    if audit.uv_faces != audit.triangles
        || audit.uv_overlap_pairs != 0
        || audit.uv_outside_faces != 0
    {
        return Err(refused(
            "a complete atlas with unique UVs is required",
            "run rendom model unwrap first",
        ));
    }
    let mut texels = vec![
        Texel {
            face: EMPTY,
            weight: [0.0; 3]
        };
        (size * size) as usize
    ];
    for (face, triangle) in mesh.triangles.iter().enumerate() {
        let tri = triangle.map(|index| {
            let [x, y] = mesh.corners[index as usize].uv;
            [x * size as f32, y * size as f32, 0.0]
        });
        raster_triangle(size, tri, |i, weight| {
            texels[i] = Texel {
                face: face as u32,
                weight,
            }
        });
    }
    if texels.iter().all(|texel| texel.face == EMPTY) {
        return Err(refused(
            "no faces cover atlas texel centres at this size",
            "increase --size and unwrap again",
        ));
    }
    Ok(texels)
}

pub(crate) fn corners(mesh: &Mesh, face: u32) -> [Corner; 3] {
    mesh.triangles[face as usize].map(|i| mesh.corners[i as usize])
}

pub(crate) fn place(corners: [Corner; 3], weight: Vec3) -> Vec3 {
    std::array::from_fn(|i| dot(corners.map(|c| c.place[i]), weight))
}

pub(crate) fn normal(corners: [Corner; 3], weight: Vec3) -> Vec3 {
    let n: Vec3 = std::array::from_fn(|i| dot(corners.map(|c| c.normal[i]), weight));
    if dot(n, n) > 1e-12 {
        normalize(n)
    } else {
        normalize(cross(
            sub(corners[1].place, corners[0].place),
            sub(corners[2].place, corners[0].place),
        ))
    }
}

pub(crate) fn tangent([a, b, c]: [Corner; 3], normal: Vec3) -> (Vec3, Vec3) {
    let b_uv = [b.uv[0] - a.uv[0], b.uv[1] - a.uv[1]];
    let c_uv = [c.uv[0] - a.uv[0], c.uv[1] - a.uv[1]];
    let det = b_uv[0] * c_uv[1] - b_uv[1] * c_uv[0];
    let fallback = || {
        let axis = if normal[2].abs() < 0.85 {
            [0.0, 0.0, 1.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        let t = normalize(cross(axis, normal));
        (t, cross(normal, t))
    };
    if det.abs() < 1e-14 {
        return fallback();
    }
    let sign = det.signum();
    let b = sub(b.place, a.place);
    let c = sub(c.place, a.place);
    let u = scale(sub(scale(b, c_uv[1]), scale(c, b_uv[1])), sign);
    let v = scale(sub(scale(c, b_uv[0]), scale(b, c_uv[0])), sign);
    let ortho = sub(u, scale(normal, dot(normal, u)));
    if dot(ortho, ortho) < 1e-24 {
        return fallback();
    }
    let t = normalize(ortho);
    let clockwise = cross(normal, t);
    let hand = if dot(clockwise, v) < 0.0 { -1.0 } else { 1.0 };
    (t, scale(clockwise, hand))
}

pub(crate) fn source_picture(picture: &Picture, paint: Paint, uv: [f32; 2], linear: bool) -> Vec3 {
    let [width, height] = picture.size;
    let [x, y] = [uv[0] * width as f32 - 0.5, uv[1] * height as f32 - 0.5];
    let [fx, fy] = [x - x.floor(), y - y.floor()];
    let wrap = |value: i32, size: u32, mode: Beyond| {
        let size = size as i32;
        (match mode {
            Beyond::Repeat => value.rem_euclid(size),
            Beyond::Hold => value.clamp(0, size - 1),
            Beyond::Mirror => {
                let q = value.rem_euclid(size * 2);
                q.min(2 * size - q - 1)
            }
        }) as usize
    };
    let get = |dx: i32, dy: i32| {
        let s = wrap(x.floor() as i32 + dx, width, paint.beyond[0]);
        let t = wrap(y.floor() as i32 + dy, height, paint.beyond[1]);
        std::array::from_fn(|i| {
            let v = picture.pixels[4 * (t * width as usize + s) + i];
            if linear {
                f32::from(v) / 255.0
            } else {
                decode(v)
            }
        })
    };
    let top = add(scale(get(0, 0), 1.0 - fx), scale(get(1, 0), fx));
    let bottom = add(scale(get(0, 1), 1.0 - fx), scale(get(1, 1), fx));
    add(scale(top, 1.0 - fy), scale(bottom, fy))
}

pub(crate) fn decode(value: u8) -> f32 {
    let v = f32::from(value) / 255.0;
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

pub(crate) fn encode(v: f32) -> u8 {
    byte(if v <= 0.0031308 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    })
}

pub(crate) fn byte(v: f32) -> u8 {
    (255.0 * v.clamp(0.0, 1.0) + 0.5) as u8
}

// Extend valid pixels out into nearby gutters. A texel is filled once, with
// the nearest source in grid distance. Existing islands always keep their data.
pub(crate) fn gutter(valid: impl Iterator<Item = bool>, size: u32, padding: u32) -> Vec<u32> {
    let mut source: Vec<u32> = valid
        .enumerate()
        .map(|(i, valid)| if valid { i as u32 } else { EMPTY })
        .collect();
    let mut queue = VecDeque::new();
    for at in 0..size * size {
        if source[at as usize] != EMPTY
            && neighbours(at, size)
                .flatten()
                .any(|i| source[i as usize] == EMPTY)
        {
            queue.push_back(at);
        }
    }
    for _ in 0..padding {
        for _ in 0..queue.len() {
            let at = queue.pop_front().expect("queue length");
            for next in neighbours(at, size).flatten() {
                if source[next as usize] == EMPTY {
                    source[next as usize] = source[at as usize];
                    queue.push_back(next);
                }
            }
        }
        if queue.is_empty() {
            break;
        }
    }
    source
}

pub(crate) fn neighbours(at: u32, size: u32) -> impl Iterator<Item = Option<u32>> {
    [
        (at % size != 0).then(|| at - 1),
        (at % size != size - 1).then(|| at + 1),
        (at >= size).then(|| at - size),
        (at + size < size * size).then(|| at + size),
    ]
    .into_iter()
}

pub(crate) fn add_picture(mesh: &mut Mesh, name: &str, size: u32, pixels: Vec<u8>) -> Paint {
    let picture = mesh.pictures.len() as u32;
    mesh.pictures.push(Picture {
        name: name.into(),
        size: [size; 2],
        pixels,
    });
    Paint {
        picture,
        beyond: [Beyond::Hold; 2],
    }
}

#[derive(Serialize)]
pub struct Maps {
    pub size: u32,
    pub covered_texels: usize,
    pub fallback_texels: usize,
    pub neighbour_filled_texels: usize,
    pub padding: u32,
    pub largest_transfer_mm: f32,
    pub ao_radius_m: f32,
    pub height_range_m: [f32; 2],
    pub position_bounds_m: [Vec3; 2],
}

pub(crate) type Pixel = [u8; 4];
#[derive(Clone, Copy)]
pub(crate) struct Baked {
    pub pixels: [Pixel; 6],
    pub distance: f32,
    pub height: f32,
    pub curvature: f32,
    pub pattern: Option<Vec3>,
}

pub fn maps(
    heavy: &Mesh,
    light: &Mesh,
    size: u32,
    padding: u32,
    folder: &Path,
) -> Result<(Mesh, Maps), Error> {
    if light
        .materials
        .iter()
        .chain(&heavy.materials)
        .any(|m| m.cut.is_some())
    {
        return Err(refused(
            "texture transfer requires solid materials",
            "supply meshes without alpha cutouts",
        ));
    }
    let texels = atlas_texels(light, size)?;
    let tree = TriMesh::new(
        heavy
            .corners
            .iter()
            .map(|c| Vector::from_array(c.place))
            .collect(),
        heavy.triangles.clone(),
    )
    .map_err(|e| {
        refused(
            format!("could not index the source mesh: {e}"),
            "check the heavy mesh",
        )
    })?;
    let mut material = vec![0; heavy.triangles.len()];
    for part in &heavy.parts {
        let start = part.first as usize;
        material[start..start + part.count as usize].fill(part.material as usize);
    }
    let [low, _] = heavy.bounds;
    let extent = heavy.size();
    let max_extent = extent.into_iter().fold(0.0, f32::max).max(1e-4);
    let radius = 0.08 * max_extent;
    let cage = 0.04 * max_extent;
    let total_covered = texels.iter().filter(|t| t.face != EMPTY).count();
    let baked_flags: Vec<(Option<Baked>, bool, bool)> = texels
        .par_iter()
        .map(|texel| {
            if texel.face == EMPTY {
                return (None, false, false);
            }
            let target = corners(light, texel.face);
            let point_arr = place(target, texel.weight);
            let point = Vector::from_array(point_arr);
            let n = normal(target, texel.weight);
            // Match mesh_skin.slang's exact per-triangle UV tangent basis so reconstructed
            // world normals match identically on both sides of every UV seam.
            let (t, b) = tangent(target, n);
            let face_flat = cross(
                sub(target[1].place, target[0].place),
                sub(target[2].place, target[0].place),
            );
            let face_n = if dot(face_flat, face_flat) > 1e-20 {
                normalize(face_flat)
            } else {
                n
            };

            // Find the closest front-facing heavy surface point: check nearest point and
            // bidirectional short cage rays so thin undercut leaves never snap to back faces.
            let hit = front_facing_heavy_hit(heavy, &tree, point, n, face_n, cage);
            let (hit_point, face, weights, mut high_normal, use_heavy_normal) = match hit {
                Some((hp, f, w, hn)) => (hp, f, w, hn, true),
                None => {
                    // Never write black or studio-grey [204,204,204] holes when a ray misses:
                    // take the nearest heavy surface point if nearby, else leave empty so
                    // neighbour fill (`gutter`) interpolates cleanly from surrounding valid texels.
                    let (proj, (nf, nloc)) = tree.project_local_point_and_get_location(point, false);
                    if point.distance(proj.point) > cage * 2.5 {
                        return (None, true, true);
                    }
                    let nw = nloc.barycentric_coordinates().unwrap_or([1.0, 0.0, 0.0]);
                    (proj.point, nf, nw, n, false)
                }
            };
            let source = corners(heavy, face);
            let own = &heavy.materials[material[face as usize]];
            let uv = std::array::from_fn(|i| dot(source.map(|v| v.uv[i]), weights));
            let paint = |paint: Option<Paint>, linear| {
                paint.map_or([1.0; 3], |p| {
                    source_picture(&heavy.pictures[p.picture as usize], p, uv, linear)
                })
            };
            let colour = paint(own.colour_picture, false);
            let colour = std::array::from_fn::<_, 3, _>(|i| {
                encode(colour[i] * own.colour[i] * dot(source.map(|v| v.colour[i]), weights))
            });
            let rough = paint(own.rough_picture, true);
            if use_heavy_normal
                && let Some((p, strength)) = own.normal_picture
            {
                let map = paint(Some(p), true).map(|v| 2.0 * v - 1.0);
                let (st, sb) = tangent(source, high_normal);
                high_normal = normalize(add(
                    scale(high_normal, map[2]),
                    add(scale(st, strength * map[0]), scale(sb, strength * map[1])),
                ));
            }
            if !use_heavy_normal {
                high_normal = n;
            }
            // Enforce positive hemisphere consistency against the target surface normal.
            let mut tz = dot(n, high_normal);
            let tx = dot(t, high_normal);
            let ty = dot(b, high_normal);
            if tz < 0.12 {
                tz = 0.12;
            }
            let nlen = (tx * tx + ty * ty + tz * tz).sqrt().max(1e-6);
            let encoded_normal = [tx / nlen, ty / nlen, tz / nlen].map(|v| byte(0.5 * (v + 1.0)));
            let position = std::array::from_fn::<_, 3, _>(|i| {
                byte((hit_point[i] - low[i]) / extent[i].max(1e-8))
            });
            // On nearest-point fallbacks, evaluate AO from the light surface along its outward
            // normal (never from a trapped back wall that would cast all rays into the shell -> black).
            let ao_val = if use_heavy_normal {
                ambient(&tree, hit_point, high_normal, radius)
            } else {
                ambient(&tree, point + Vector::from_array(n) * (radius * 0.01), n, radius).max(0.25)
            };
            let shadow = byte(ao_val);
            let id = (material[face as usize] + 1) as u32;
            let rgb = |[r, g, b]: [u8; 3]| [r, g, b, 255];
            (
                Some(Baked {
                    pixels: [
                        rgb(colour),
                        rgb(encoded_normal),
                        rgb([shadow; 3]),
                        rgb(position),
                        rgb([id as u8, (id >> 8) as u8, (id >> 16) as u8]),
                        rgb([255, byte(own.rough * rough[1]), byte(own.metal * rough[2])]),
                    ],
                    distance: point.distance(hit_point),
                    height: dot((hit_point - point).to_array(), n),
                    curvature: 0.0,
                    pattern: None,
                }),
                !use_heavy_normal,
                false,
            )
        })
        .collect();
    let mut baked: Vec<Option<Baked>> = Vec::with_capacity(baked_flags.len());
    let mut fallback_texels = 0usize;
    let mut neighbour_filled_texels = 0usize;
    for (sample, is_fallback, is_neighbour) in baked_flags {
        baked.push(sample);
        fallback_texels += usize::from(is_fallback);
        neighbour_filled_texels += usize::from(is_neighbour);
    }
    // If every single covered texel missed the cage, ensure at least nearest-point samples
    // populate the atlas instead of leaving an all-empty gutter.
    if total_covered > 0 && baked.iter().all(Option::is_none) {
        for (i, texel) in texels.iter().enumerate() {
            if texel.face == EMPTY {
                continue;
            }
            let target = corners(light, texel.face);
            let point = Vector::from_array(place(target, texel.weight));
            let n = normal(target, texel.weight);
            let (proj, (face, loc)) = tree.project_local_point_and_get_location(point, false);
            let weights = loc.barycentric_coordinates().unwrap_or([1.0, 0.0, 0.0]);
            let source = corners(heavy, face);
            let own = &heavy.materials[material[face as usize]];
            let uv = std::array::from_fn(|k| dot(source.map(|v| v.uv[k]), weights));
            let colour = own.colour_picture.map_or([1.0; 3], |p| {
                source_picture(&heavy.pictures[p.picture as usize], p, uv, false)
            });
            let colour = std::array::from_fn::<_, 3, _>(|k| {
                encode(colour[k] * own.colour[k] * dot(source.map(|v| v.colour[k]), weights))
            });
            let rough = own.rough_picture.map_or([1.0; 3], |p| {
                source_picture(&heavy.pictures[p.picture as usize], p, uv, true)
            });
            let position = std::array::from_fn::<_, 3, _>(|k| {
                byte((proj.point[k] - low[k]) / extent[k].max(1e-8))
            });
            let id = (material[face as usize] + 1) as u32;
            let rgb = |[r, g, b]: [u8; 3]| [r, g, b, 255];
            baked[i] = Some(Baked {
                pixels: [
                    rgb(colour),
                    [128, 128, 255, 255],
                    [200, 200, 200, 255],
                    rgb(position),
                    rgb([id as u8, (id >> 8) as u8, (id >> 16) as u8]),
                    rgb([255, byte(own.rough * rough[1]), byte(own.metal * rough[2])]),
                ],
                distance: point.distance(proj.point),
                height: dot((proj.point - point).to_array(), n),
                curvature: 0.0,
                pattern: None,
            });
        }
        neighbour_filled_texels = 0;
    }
    finish(
        light,
        size,
        padding,
        folder,
        &baked,
        total_covered,
        fallback_texels,
        neighbour_filled_texels,
        radius,
        heavy.bounds,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn finish(
    light: &Mesh,
    size: u32,
    padding: u32,
    folder: &Path,
    baked: &[Option<Baked>],
    covered_texels: usize,
    fallback_texels: usize,
    neighbour_filled_texels: usize,
    radius: f32,
    position_bounds_m: [Vec3; 2],
    formula: bool,
) -> Result<(Mesh, Maps), Error> {
    let count = covered_texels.max(baked.iter().flatten().count());
    let height_range = range(baked.iter().flatten().map(|sample| sample.height));
    // Fill any neighbour-missed texels plus chart gutters from the nearest valid texel.
    let spread = if neighbour_filled_texels > 0 {
        size
    } else {
        padding.max(32)
    };
    let owners = gutter(baked.iter().map(Option::is_some), size, spread);
    let mut mesh = light.clone();
    mesh.pictures.clear();
    for corner in &mut mesh.corners {
        corner.colour = [1.0; 4];
    }
    let mut paints = Vec::new();
    let neutral: [[u8; 4]; 6] = [
        [255, 255, 255, 255], // colour
        [128, 128, 255, 255], // normal (+Z neutral tangent normal, never (-1,-1,-1))
        [255, 255, 255, 255], // ao (unoccluded, never pitch black)
        [0, 0, 0, 255],       // position
        [0, 0, 0, 255],       // id
        [255, 230, 0, 255],   // roughness
    ];
    for (channel, name) in ["colour", "normal", "ao", "position", "id", "roughness"]
        .into_iter()
        .enumerate()
    {
        let fallback = neutral[channel];
        let pixels: Vec<u8> = owners
            .iter()
            .flat_map(|&i| {
                baked
                    .get(i as usize)
                    .and_then(|sample| *sample)
                    .map_or(fallback, |sample| sample.pixels[channel])
            })
            .collect();
        save(
            &folder.join(format!("{name}.png")),
            &png([size; 2], &pixels)?,
        )?;
        if matches!(channel, 0 | 1 | 2 | 5) {
            paints.push(add_picture(&mut mesh, name, size, pixels));
        }
    }
    write_scalar(
        &folder.join("height.png"),
        size,
        &owners,
        |at| baked[at].map(|s| s.height),
        height_range,
    )?;
    let mut metadata = serde_json::json!({
        "height": {"units": "metres", "range": height_range, "encoding": "unsigned 16-bit grayscale", "zero_reserved_for_background": true},
        "position": {"units": "metres", "bounds": position_bounds_m},
    });
    if formula {
        let span = range(baked.iter().flatten().map(|sample| sample.curvature));
        write_scalar(
            &folder.join("curvature.png"),
            size,
            &owners,
            |at| baked[at].map(|s| s.curvature),
            span,
        )?;
        metadata["curvature"] = serde_json::json!({"units": "1/metre", "range": span, "sign": "positive on convex surfaces"});
        if baked
            .iter()
            .flatten()
            .any(|sample| sample.pattern.is_some())
        {
            let span: [[f32; 2]; 3] = std::array::from_fn(|i| {
                range(
                    baked
                        .iter()
                        .flatten()
                        .filter_map(|s| s.pattern.map(|p| p[i])),
                )
            });
            let pixels = owners
                .iter()
                .flat_map(|&i| {
                    baked
                        .get(i as usize)
                        .and_then(|b| b.and_then(|s| s.pattern))
                        .map_or([0; 4], |p| {
                            [
                                byte(normalized(p[0], span[0])),
                                byte(normalized(p[1], span[1])),
                                byte(normalized(p[2], span[2])),
                                255,
                            ]
                        })
                })
                .collect::<Vec<_>>();
            save(&folder.join("pattern.png"), &png([size; 2], &pixels)?)?;
            metadata["pattern"] = serde_json::json!({"ranges": span});
        }
    }
    save(&folder.join("maps.json"), metadata.to_string().as_bytes())?;
    for material in &mut mesh.materials {
        *material = Material {
            name: std::mem::take(&mut material.name),
            colour_picture: Some(paints[0]),
            normal_picture: Some((paints[1], 1.0)),
            occlusion_picture: Some((paints[2], 1.0)),
            rough_picture: Some(paints[3]),
            metal: 1.0,
            ..Material::default()
        };
    }
    Ok((
        mesh,
        Maps {
            size,
            padding,
            covered_texels: count,
            fallback_texels,
            neighbour_filled_texels,
            ao_radius_m: radius,
            height_range_m: height_range,
            position_bounds_m,
            largest_transfer_mm: baked
                .iter()
                .flatten()
                .map(|sample| sample.distance)
                .fold(0.0, f32::max)
                * 1000.0,
        },
    ))
}

fn range(values: impl Iterator<Item = f32>) -> [f32; 2] {
    values.fold([f32::INFINITY, f32::NEG_INFINITY], |[min, max], v| {
        [min.min(v), max.max(v)]
    })
}

fn normalized(value: f32, [min, max]: [f32; 2]) -> f32 {
    ((value - min) / (max - min).max(1.0e-20)).clamp(0.0, 1.0)
}

fn write_scalar(
    path: &Path,
    size: u32,
    owners: &[u32],
    value: impl Fn(usize) -> Option<f32>,
    span: [f32; 2],
) -> Result<(), Error> {
    let pixels: Vec<_> = owners
        .iter()
        .flat_map(|&i| {
            let code = if i == EMPTY {
                0
            } else {
                value(i as usize).map_or(0, |v| 1 + (65534.0 * normalized(v, span)).round() as u16)
            };
            code.to_be_bytes()
        })
        .collect();
    let mut bytes = Vec::new();
    let mut encoder = png::Encoder::new(&mut bytes, size, size);
    encoder.set_color(png::ColorType::Grayscale);
    encoder.set_depth(png::BitDepth::Sixteen);
    let fail = |e: png::EncodingError| refused(e.to_string(), "check the atlas size");
    let mut writer = encoder.write_header().map_err(fail)?;
    writer.write_image_data(&pixels).map_err(fail)?;
    writer.finish().map_err(fail)?;
    save(path, &bytes)
}

fn ambient(tree: &TriMesh, point: Vector, normal: Vec3, radius: f32) -> f32 {
    const RAYS: u32 = 12;
    let n = Vector::from_array(normal);
    let along = (if n.z.abs() < 0.85 {
        Vector::Z
    } else {
        Vector::X
    })
    .cross(n)
    .normalize();
    let across = n.cross(along);
    let mut visible = 0;
    for i in 0..RAYS {
        let h = (i as f32 + 0.5) / RAYS as f32;
        let angle = i as f32 * 2.3999631;
        let (sin, cos) = angle.sin_cos();
        let direction = (along * cos + across * sin) * h.sqrt() + n * (1.0 - h).sqrt();
        let ray = Ray::new(point + n * (radius * 0.0007), direction);
        visible += u32::from(tree.cast_local_ray(&ray, radius, false).is_none());
    }
    visible as f32 / RAYS as f32
}

/// Find the closest heavy-mesh point whose normal agrees with both the interpolated
/// vertex normal `n` (`dot >= 0.15`) and the light triangle's geometric normal `face_n`
/// (`dot >= -0.05`), preventing thin undercut leaves from snapping onto back-facing walls.
fn front_facing_heavy_hit(
    heavy: &Mesh,
    tree: &TriMesh,
    point: Vector,
    n: Vec3,
    face_n: Vec3,
    cage: f32,
) -> Option<(Vector, u32, Vec3, Vec3)> {
    let mut best: Option<(f32, Vector, u32, Vec3, Vec3)> = None;
    let nv = Vector::from_array(n);
    let agrees = |hn: Vec3| dot(hn, n) >= 0.15 && dot(hn, face_n) >= -0.05;

    // 1. Check nearest local point first.
    let (proj, (p_face, p_loc)) = tree.project_local_point_and_get_location(point, false);
    let p_w = p_loc.barycentric_coordinates().unwrap_or([1.0, 0.0, 0.0]);
    let p_n = normal(corners(heavy, p_face), p_w);
    let p_dist = point.distance(proj.point);
    if agrees(p_n) && p_dist <= cage * 2.5 {
        best = Some((p_dist, proj.point, p_face, p_w, p_n));
    }

    // 2. Cast short rays outward (+n) and inward (-n) to catch front-facing leaves
    //    whenever nearest-point snapped onto an opposite back-facing wall.
    for sign in [1.0_f32, -1.0_f32] {
        let origin = point + nv * (sign * cage);
        let dir = nv * (-sign);
        let max_t = 2.0 * cage;
        let mut t_cur = 0.0_f32;
        for _step in 0..4 {
            let ray = Ray::new(origin + dir * t_cur, dir);
            let Some(hit) = tree.cast_local_ray_and_get_normal(&ray, max_t - t_cur, false) else {
                break;
            };
            let hit_p = origin + dir * (t_cur + hit.time_of_impact);
            let (hp, (h_face, h_loc)) = tree.project_local_point_and_get_location(hit_p, false);
            let h_w = h_loc.barycentric_coordinates().unwrap_or([1.0, 0.0, 0.0]);
            let h_n = normal(corners(heavy, h_face), h_w);
            if agrees(h_n) {
                let d = point.distance(hp.point);
                if best.is_none_or(|(bd, _, _, _, _)| d < bd) {
                    best = Some((d, hp.point, h_face, h_w, h_n));
                }
                break;
            }
            t_cur += hit.time_of_impact + cage * 0.002;
            if t_cur >= max_t {
                break;
            }
        }
    }

    best.map(|(_, pt, f, w, hn)| (pt, f, w, hn))
}
