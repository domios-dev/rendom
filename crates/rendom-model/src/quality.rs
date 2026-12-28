use crate::check::{all_parts_closed, topology, topology_range};
use crate::view::{View, raster_view};
use crate::{png, save};
use rendom_core::Error;
use rendom_core::math::{Vec3, cross, dot, sub};
use rendom_mesh::Mesh;
use serde::Serialize;
use std::collections::{BTreeMap, HashSet};
use std::path::Path;

#[derive(Debug, Default, Serialize)]
pub struct TriangleQuality {
    pub stars: usize,
    pub flat_stars: usize,
    pub sliver_fans: usize,
    pub smallest_angle_degrees: f32,
    pub triangles_at_least_15_degrees_pct: f32,
}

pub(crate) fn key(p: Vec3) -> [u32; 3] {
    p.map(|x| if x == 0.0 { 0 } else { x.to_bits() })
}

#[derive(Default)]
struct Vertex {
    degree: usize,
    boundary: bool,
    slender: usize,
    normal: Option<Vec3>,
    flat: bool,
}

pub(crate) fn audit(mesh: &Mesh) -> (TriangleQuality, HashSet<[u32; 3]>, Vec<f32>) {
    let by_part = all_parts_closed(mesh);
    let mut vertices = BTreeMap::<(usize, [u32; 3]), Vertex>::new();
    let mut face_part = vec![0usize; mesh.triangles.len()];
    if by_part {
        for (pi, p) in mesh.parts.iter().enumerate() {
            let start = p.first as usize;
            let end = (start + p.count as usize).min(mesh.triangles.len());
            for slot in &mut face_part[start..end] {
                *slot = pi;
            }
            for edge in topology_range(mesh, start, p.count as usize).values() {
                for pt in edge.endpoints {
                    let at = vertices.entry((pi, key(pt))).or_insert_with(|| Vertex {
                        flat: true,
                        ..Vertex::default()
                    });
                    at.degree += 1;
                    at.boundary |= edge.faces.len() != 2;
                }
            }
        }
    } else {
        for edge in topology(mesh).values() {
            for p in edge.endpoints {
                let at = vertices.entry((0, key(p))).or_insert_with(|| Vertex {
                    flat: true,
                    ..Vertex::default()
                });
                at.degree += 1;
                at.boundary |= edge.faces.len() != 2;
            }
        }
    }
    let angles: Vec<_> = mesh
        .triangles
        .iter()
        .enumerate()
        .map(|(fi, t)| {
            let pid = face_part[fi];
            let p = t.map(|i| mesh.corners[i as usize].place);
            let flat = cross(sub(p[1], p[0]), sub(p[2], p[0]));
            let area = dot(flat, flat).sqrt();
            let normal = if area > 0.0 {
                flat.map(|v| v / area)
            } else {
                [0.0; 3]
            };
            let mut least = 180.0_f32;
            for i in 0..3 {
                let angle = area
                    .atan2(dot(sub(p[(i + 1) % 3], p[i]), sub(p[(i + 2) % 3], p[i])))
                    .to_degrees();
                least = least.min(angle);
                let spoke = vertices
                    .get_mut(&(pid, key(p[i])))
                    .expect("triangle vertices have edges");
                spoke.slender += usize::from(angle < 15.0);
                let first = *spoke.normal.get_or_insert(normal);
                spoke.flat &= dot(first, normal) >= 0.98480775;
            }
            least
        })
        .collect();
    let mut result = TriangleQuality {
        smallest_angle_degrees: angles.iter().copied().reduce(f32::min).unwrap_or_default(),
        triangles_at_least_15_degrees_pct: 100.0
            * angles.iter().filter(|&&a| a >= 15.0).count() as f32
            / angles.len().max(1) as f32,
        ..TriangleQuality::default()
    };
    let mut marks = HashSet::new();
    for (&(_, k), at) in &vertices {
        if at.boundary {
            continue;
        }
        let star = at.degree > 8;
        let fan = at.slender >= 3;
        result.stars += usize::from(star);
        result.flat_stars += usize::from(star && at.flat);
        result.sliver_fans += usize::from(fan);
        if star || fan {
            marks.insert(k);
        }
    }
    (result, marks, angles)
}

pub(crate) fn bad_slivers(mesh: &Mesh, marks: &HashSet<[u32; 3]>, angles: &[f32]) -> Vec<bool> {
    mesh.triangles
        .iter()
        .enumerate()
        .map(|(fi, t)| {
            if angles[fi] >= 15.0 {
                return false;
            }
            let c = t.map(|i| mesh.corners[i as usize]);
            let p = c.map(|v| v.place);
            let n = c.map(|v| v.normal);
            // If any corner is a star or sliver fan, this narrow triangle contributes to bad shading.
            if (0..3).any(|i| marks.contains(&key(p[i]))) {
                return true;
            }
            let d01 = dot(n[0], n[1]);
            let d12 = dot(n[1], n[2]);
            let d20 = dot(n[2], n[0]);
            let min_ndot = d01.min(d12).min(d20);
            // Thin triangles on a flat face (uniform normals) harm nothing.
            if min_ndot >= 0.996 {
                return false;
            }
            // Measure the largest interior angle to distinguish clean right-angled bevel quads
            // (~90 deg) from pinched obtuse needles (> 140 deg).
            let flat = cross(sub(p[1], p[0]), sub(p[2], p[0]));
            let twice_area = dot(flat, flat).sqrt();
            let max_angle = (0..3)
                .map(|i| {
                    twice_area
                        .atan2(dot(sub(p[(i + 1) % 3], p[i]), sub(p[(i + 2) % 3], p[i])))
                        .to_degrees()
                })
                .fold(0.0_f32, f32::max);
            // Obtuse needle across curved normals pinches and crawls under grazing light.
            if max_angle > 140.0 {
                return true;
            }
            // Extreme twisted needle (< 4 deg with all 3 normals diverging > 10 deg).
            let max_ndot = d01.max(d12).max(d20);
            angles[fi] < 4.0 && max_ndot < 0.985
        })
        .collect()
}

pub fn triangle_quality(mesh: &Mesh, picture: Option<&Path>) -> Result<TriangleQuality, Error> {
    let (result, marks, angles) = audit(mesh);
    let bad = bad_slivers(mesh, &marks, &angles);
    if let Some(path) = picture {
        let size = 384;
        let axes = [
            [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]],
            [
                [0.8660254, 0.5, 0.0],
                [0.12940952, -0.22414386, -0.9659258],
                [0.4829629, -0.8365163, 0.25881904],
            ],
            [[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]],
        ];
        let views = axes.map(|axis| View::new(mesh, axis, size));
        let images = views.map(|v| raster_view(mesh, v));
        let mut pixels = Vec::with_capacity((size * size * 12) as usize);
        for y in 0..size {
            for (image, view) in images.iter().zip(views) {
                for x in 0..size {
                    let sample = image[(y * size + x) as usize];
                    let colour = if sample.face == u32::MAX {
                        [25, 31, 37, 255]
                    } else {
                        let t =
                            mesh.triangles[sample.face as usize].map(|i| mesh.corners[i as usize]);
                        let at = t.map(|p| view.project(p.place));
                        let mark = (0..3).any(|i| {
                            marks.contains(&key(t[i].place))
                                && (at[i][0] - x as f32).hypot(at[i][1] - y as f32) <= 2.4
                        });
                        if mark {
                            [255, 214, 99, 255]
                        } else if bad[sample.face as usize] {
                            [199, 83, 74, 255]
                        } else {
                            let n =
                                std::array::from_fn(|i| dot(t.map(|p| p.normal[i]), sample.bary));
                            let v = (120.0 + 62.0 * dot(n, view.axes[2]).max(0.0)) as u8;
                            [v, v.saturating_add(12), v.saturating_add(22), 255]
                        }
                    };
                    pixels.extend(colour);
                }
            }
        }
        save(path, &png([3 * size, size], &pixels)?)?;
    }
    Ok(result)
}
