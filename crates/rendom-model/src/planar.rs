use crate::check::shape;
use crate::refused;
use parry3d::math::Vector;
use parry3d::query::{PointQuery, Ray, RayCast};
use parry3d::shape::TriMesh;
use rayon::prelude::*;
use rendom_core::Error;
use rendom_core::math::{cross, dot, sub};
use rendom_mesh::{Corner, Mesh};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Serialize)]
pub struct Planar {
    pub planes: [usize; 3],
    pub rectangles: usize,
    pub output_triangles: usize,
    pub output_slivers: usize,
    pub sampled_error_mm: f32,
}

fn planes(mesh: &Mesh, error: f32) -> [Vec<f32>; 3] {
    let mut samples: [Vec<(f32, f32)>; 3] = std::array::from_fn(|_| Vec::new());
    let mut total = 0.0;
    for face in &mesh.triangles {
        let c = face.map(|i| mesh.corners[i as usize]);
        let [a, b, c_pos] = c.map(|c| c.place);
        let flat = cross(sub(b, a), sub(c_pos, a));
        let area = dot(flat, flat).sqrt();
        total += area;
        let axis = (0..3)
            .max_by(|&i, &j| flat[i].abs().total_cmp(&flat[j].abs()))
            .unwrap();
        if area > 0.0
            && flat[axis].abs() > 0.999 * area
            && c.iter().all(|c| c.normal[axis].abs() >= 0.90)
        {
            samples[axis].push(((a[axis] + b[axis] + c_pos[axis]) / 3.0, area));
        }
    }
    samples.map(|mut samples| {
        samples.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut result = Vec::new();
        let mut start = 0;
        while start < samples.len() {
            let at = samples[start].0;
            let end = start
                + samples[start..].partition_point(|&(position, _)| position <= at + error * 0.33);
            let area = samples[start..end].iter().map(|&(_, a)| a).sum::<f32>();
            if area > 0.0005 * total {
                result.push(samples[start..end].iter().map(|&(p, a)| p * a / area).sum());
            }
            start = end;
        }
        result
    })
}

pub(crate) fn make_tree(mesh: &Mesh) -> Result<TriMesh, Error> {
    let points = mesh
        .corners
        .iter()
        .map(|c| Vector::from_array(c.place))
        .collect();
    TriMesh::new(points, mesh.triangles.clone()).map_err(|why| {
        refused(
            format!("could not index the surface: {why}"),
            "run model check on the source",
        )
    })
}

pub(crate) fn distance(from: &Mesh, to: &TriMesh) -> f32 {
    from.triangles
        .par_iter()
        .map(|face| {
            let [a, b, c] = face.map(|i| Vector::from_array(from.corners[i as usize].place));
            [
                a,
                b,
                c,
                (a + b) * 0.5,
                (a + c) * 0.5,
                (b + c) * 0.5,
                (a + b + c) / 3.0,
            ]
            .into_iter()
            .map(|p| to.distance_to_local_point(p, false))
            .fold(0.0, f32::max)
        })
        .reduce(|| 0.0, f32::max)
}

fn no_fit(why: &str) -> Error {
    refused(
        format!("planar reduction: {why}"),
        "use conventional model light, or rebake a crisp board or masonry shape; compare the wire to the source",
    )
}

fn millimetres(mm: f32) -> Result<f32, Error> {
    if !mm.is_finite() || !(0.001..=100.0).contains(&mm) {
        return Err(no_fit("give a finite error between 0.001 and 100 mm"));
    }
    Ok(0.001 * mm)
}

#[derive(Clone, Copy)]
struct Rectangle {
    axis: usize,
    plane: usize,
    first: [usize; 2],
    last: [usize; 2],
    positive: bool,
}

impl Rectangle {
    fn corners(self) -> [[usize; 3]; 4] {
        let [a, b] = self.first;
        let [c, d] = self.last;
        [[a, b], [c, b], [c, d], [a, d]].map(|[u, v]| {
            let mut result = [0; 3];
            result[self.axis] = self.plane;
            result[(self.axis + 1) % 3] = u;
            result[(self.axis + 2) % 3] = v;
            result
        })
    }
}

/// Rebuild a closed, axis-aligned surface by merging wall cells into rectangles.
/// Plane intersections bound the cells. Parity on the original mesh decides what is solid.
pub fn planar(input: &Mesh, mm: f32) -> Result<(Mesh, Planar), Error> {
    let error = millimetres(mm)?;
    if input.parts.len() != 1
        || !input.pictures.is_empty()
        || !input.patterns.is_empty()
        || input.corners.iter().any(|c| c.colour != [1.0; 4])
        || !shape(input).closed
    {
        return Err(no_fit(
            "requires a closed single-part surface without vertex colour, patterns or images",
        ));
    }
    let plane = planes(input, error);
    if plane.iter().any(|p| !(2..=36).contains(&p.len())) {
        return Err(no_fit(
            "could not identify a bounded set of supported axis-aligned planes",
        ));
    }
    let count = plane.each_ref().map(|p| p.len() - 1);
    let [nx, ny, nz] = count;
    let tree = make_tree(input)?;
    let pitch = input.size().into_iter().fold(0.0, f32::max);
    let advance = pitch * 1.0e-6;
    let inside: Vec<_> = (0..nx * ny * nz)
        .into_par_iter()
        .map(|i| {
            let cell = [i / (ny * nz), (i / nz) % ny, i % nz];
            let p = Vector::from_array(std::array::from_fn(|k| {
                let low = plane[k][cell[k]];
                let high = plane[k][cell[k] + 1];
                // Avoid triangle-edge coincidences when the cells and source are symmetric.
                low + [0.507, 0.493, 0.503][k] * (high - low)
            }));
            let direction = Vector::new(1.0, 0.017, 0.009).normalize();
            let mut ray = Ray::new(p, direction);
            let mut hits = 0;
            while let Some(t) = tree.cast_local_ray(&ray, 2.0 * pitch, false) {
                ray.origin += direction * (t + advance);
                hits += 1;
                if hits > 128 {
                    return false;
                }
            }
            hits % 2 == 1
        })
        .collect();
    let filled = |cell: [usize; 3]| {
        cell.iter().zip(count).all(|(&i, n)| i < n)
            && inside[(cell[0] * ny + cell[1]) * nz + cell[2]]
    };
    let mut faces = Vec::new();
    for axis in 0..3 {
        let [u, v] = [(axis + 1) % 3, (axis + 2) % 3];
        let [w, h] = [count[u], count[v]];
        for k in 0..=count[axis] {
            let mut grid = vec![0i8; w * h];
            for j in 0..h {
                for i in 0..w {
                    let mut cell = [0; 3];
                    cell[u] = i;
                    cell[v] = j;
                    cell[axis] = k;
                    let above = filled(cell);
                    cell[axis] = k.wrapping_sub(1);
                    let below = filled(cell);
                    grid[j * w + i] = i8::from(below) - i8::from(above);
                }
            }
            for j in 0..h {
                for i in 0..w {
                    let side = grid[j * w + i];
                    if side == 0 {
                        continue;
                    }
                    let right = i + grid[j * w + i..j * w + w]
                        .iter()
                        .take_while(|&&s| s == side)
                        .count();
                    let bottom = j
                        + (j..h)
                            .take_while(|&y| {
                                grid[y * w + i..y * w + right].iter().all(|&s| s == side)
                            })
                            .count();
                    for y in j..bottom {
                        grid[y * w + i..y * w + right].fill(0);
                    }
                    faces.push(Rectangle {
                        axis,
                        plane: k,
                        first: [i, j],
                        last: [right, bottom],
                        positive: side > 0,
                    });
                }
            }
        }
    }
    let mut lines: [BTreeMap<[usize; 2], BTreeSet<usize>>; 3] =
        std::array::from_fn(|_| BTreeMap::new());
    for r in &faces {
        for p in r.corners() {
            for axis in 0..3 {
                lines[axis]
                    .entry([p[(axis + 1) % 3], p[(axis + 2) % 3]])
                    .or_default()
                    .insert(p[axis]);
            }
        }
    }

    let at = |p: [usize; 3]| std::array::from_fn(|axis| plane[axis][p[axis]]);
    let mut mesh = input.clone();
    mesh.corners.clear();
    mesh.triangles.clear();
    let mut points = Vec::new();
    for rect in &faces {
        let nodes = rect.corners();
        points.clear();
        for i in 0..4 {
            let a = nodes[i];
            let b = nodes[(i + 1) % 4];
            let axis = (0..3).find(|&k| a[k] != b[k]).expect("rectangle edge");
            let line = &lines[axis][&[a[(axis + 1) % 3], a[(axis + 2) % 3]]];
            let min = a[axis].min(b[axis]);
            let max = a[axis].max(b[axis]);
            let mut segment: Vec<_> = line.range(min..=max).copied().collect();
            if a[axis] > b[axis] {
                segment.reverse();
            }
            segment.pop(); // the next edge supplies this endpoint
            points.extend(segment.into_iter().map(|value| {
                let mut p = a;
                p[axis] = value;
                at(p)
            }));
        }
        if !rect.positive {
            points.reverse();
        }
        let start = mesh.corners.len() as u32;
        let mut normal = [0.0; 3];
        normal[rect.axis] = if rect.positive { 1.0 } else { -1.0 };
        mesh.corners.extend(points.iter().map(|&place| Corner {
            place,
            normal,
            ..Corner::default()
        }));
        if points.len() == 4 {
            mesh.triangles
                .extend([[start, start + 1, start + 2], [start, start + 2, start + 3]]);
        } else {
            let middle = std::array::from_fn(|i| 0.5 * (at(nodes[0])[i] + at(nodes[2])[i]));
            let centre = mesh.corners.len() as u32;
            mesh.corners.push(Corner {
                place: middle,
                normal,
                ..Corner::default()
            });
            let n = points.len() as u32;
            mesh.triangles
                .extend((0..n).map(|i| [centre, start + i, start + (i + 1) % n]));
        }
    }
    mesh.parts[0].count = mesh.triangles.len() as u32;
    let audit = shape(&mesh);
    let original = shape(input);
    if !audit.closed
        || audit.components != original.components
        || audit.euler_characteristic != original.euler_characteristic
        || mesh.triangles.len() >= input.triangles.len()
    {
        return Err(no_fit(
            "the rectangle surface was open, touching, empty or larger than the input",
        ));
    }
    let reduced_tree = make_tree(&mesh)?;
    let sampled_error = distance(input, &reduced_tree).max(distance(&mesh, &tree));
    if sampled_error > error {
        return Err(no_fit(&format!(
            "sampled surface displacement {:.2} mm exceeds {mm} mm",
            1000.0 * sampled_error
        )));
    }
    Ok((
        mesh,
        Planar {
            planes: plane.each_ref().map(Vec::len),
            rectangles: faces.len(),
            output_triangles: audit.triangles,
            output_slivers: audit.slivers,
            sampled_error_mm: 1000.0 * sampled_error,
        },
    ))
}
