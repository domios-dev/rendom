use crate::{png, save};
use rendom_core::Error;
use rendom_core::math::{Vec3, dot, sub};
use rendom_mesh::Mesh;
use serde::Serialize;
use std::path::Path;

pub(crate) const AXES: [(&str, Vec3, Vec3, Vec3); 6] = [
    ("front", [1., 0., 0.], [0., 0., -1.], [0., -1., 0.]),
    ("right", [0., 1., 0.], [0., 0., -1.], [1., 0., 0.]),
    ("back", [-1., 0., 0.], [0., 0., -1.], [0., 1., 0.]),
    ("left", [0., -1., 0.], [0., 0., -1.], [-1., 0., 0.]),
    ("top", [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]),
    ("bottom", [1., 0., 0.], [0., -1., 0.], [0., 0., -1.]),
];

#[derive(Clone, Copy)]
pub(crate) struct View {
    pub axes: [Vec3; 3],
    pub middle: Vec3,
    pub step: f32,
    pub size: u32,
}

impl View {
    pub fn new(mesh: &Mesh, axes: [Vec3; 3], size: u32) -> Self {
        Self::from_box(mesh.bounds, axes, size)
    }

    pub fn from_box(bounds: [Vec3; 2], axes: [Vec3; 3], size: u32) -> Self {
        let sz = [
            bounds[1][0] - bounds[0][0],
            bounds[1][1] - bounds[0][1],
            bounds[1][2] - bounds[0][2],
        ];
        let span = sz.into_iter().fold(0.0, f32::max).max(0.000001);
        let middle = [
            0.5 * (bounds[0][0] + bounds[1][0]),
            0.5 * (bounds[0][1] + bounds[1][1]),
            0.5 * (bounds[0][2] + bounds[1][2]),
        ];
        Self {
            axes,
            middle,
            step: 1.1 * span / size as f32,
            size,
        }
    }

    pub fn from_params(axes: [Vec3; 3], middle: Vec3, step: f32, size: u32) -> Self {
        Self {
            axes,
            middle,
            step,
            size,
        }
    }

    pub fn project(self, point: Vec3) -> Vec3 {
        let [x, y, z] = self.axes.map(|axis| dot(sub(point, self.middle), axis));
        [
            x / self.step + self.size as f32 / 2.0,
            y / self.step + self.size as f32 / 2.0,
            z,
        ]
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Sample {
    pub face: u32,
    pub bary: [f32; 3],
    pub depth: f32,
}

pub(crate) fn raster_triangle(size: u32, tri: [Vec3; 3], mut write: impl FnMut(usize, [f32; 3])) {
    let edge =
        |a: Vec3, b: Vec3, x: f32, y: f32| (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
    let [a, b, c] = tri;
    let area = edge(a, b, c[0], c[1]);
    if area == 0.0 {
        return;
    }
    let ranges: [(u32, u32); 2] = std::array::from_fn(|i| {
        let low = a[i].min(b[i]).min(c[i]).floor() as u32;
        let high = (a[i].max(b[i]).max(c[i]).ceil() as u32).min(size);
        (low, high)
    });
    for y in ranges[1].0..ranges[1].1 {
        for x in ranges[0].0..ranges[0].1 {
            let px = x as f32 + 0.5;
            let py = y as f32 + 0.5;
            let weights =
                [edge(b, c, px, py), edge(c, a, px, py), edge(a, b, px, py)].map(|w| w / area);
            if weights.iter().all(|&w| w >= -1.0e-6) {
                write((y * size + x) as usize, weights);
            }
        }
    }
}

pub(crate) fn raster_view(mesh: &Mesh, view: View) -> Vec<Sample> {
    let points: Vec<_> = mesh
        .corners
        .iter()
        .map(|corner| view.project(corner.place))
        .collect();
    let mut image = vec![
        Sample {
            face: u32::MAX,
            bary: [0.0; 3],
            depth: f32::NEG_INFINITY
        };
        (view.size * view.size) as usize
    ];
    for (face, triangle) in mesh.triangles.iter().enumerate() {
        let vertices = triangle.map(|index| points[index as usize]);
        raster_triangle(view.size, vertices, |at, bary| {
            let depth = dot(vertices.map(|v| v[2]), bary);
            if depth > image[at].depth {
                image[at] = Sample {
                    face: face as u32,
                    bary,
                    depth,
                };
            }
        });
    }
    image
}

#[derive(Debug, Serialize)]
pub struct Silhouette {
    pub max_sampled_mm: f32,
    pub pixel_mm: f32,
    pub view_count: usize,
}

const PREVIEW_SIZE: u32 = 384;

pub fn compare(heavy: &Mesh, light: &Mesh, preview: Option<&Path>) -> Result<Silhouette, Error> {
    let mut max_pixels = 0.0_f32;
    let mut pixel_mm = 0.0_f32;
    for (name, across, down, toward) in AXES {
        let view = View::new(heavy, [across, down, toward], PREVIEW_SIZE);
        pixel_mm = view.step * 1000.0;
        let a = raster_view(heavy, view);
        let b = raster_view(light, view);
        let outlines = [outline(&a), outline(&b)];
        for (i, own) in outlines.iter().enumerate() {
            let target = &outlines[1 - i];
            let distance = outline_distance(target);
            max_pixels = max_pixels.max(
                own.iter()
                    .zip(distance)
                    .filter(|(at, _)| **at)
                    .map(|(_, distance)| distance)
                    .fold(0.0, f32::max),
            );
        }
        if name == "front"
            && let Some(path) = preview
        {
            let view = View::new(
                heavy,
                [
                    [0.8660254, 0.5, 0.0],
                    [0.12940952, -0.22414386, -0.9659258],
                    [0.4829629, -0.8365163, 0.25881904],
                ],
                PREVIEW_SIZE,
            );
            wire_pair(path, view, [heavy, light])?;
        }
    }
    Ok(Silhouette {
        max_sampled_mm: max_pixels * pixel_mm,
        pixel_mm,
        view_count: AXES.len(),
    })
}

fn outline(samples: &[Sample]) -> Vec<bool> {
    let size = PREVIEW_SIZE as usize;
    samples
        .iter()
        .enumerate()
        .map(|(i, s)| {
            s.face != u32::MAX
                && (i < size
                    || i + size >= samples.len()
                    || i % size == 0
                    || i % size == size - 1
                    || [i - 1, i + 1, i - size, i + size]
                        .iter()
                        .any(|&j| samples[j].face == u32::MAX))
        })
        .collect()
}

// Eight-neighbour chamfer distance between sampled outline pixels.
fn outline_distance(mask: &[bool]) -> Vec<f32> {
    let size = PREVIEW_SIZE as usize;
    let mut d: Vec<_> = mask
        .iter()
        .map(|&m| if m { 0.0 } else { (2 * size) as f32 })
        .collect();
    let diagonal = std::f32::consts::SQRT_2;
    for i in 0..d.len() {
        let x = i % size;
        if x > 0 {
            d[i] = d[i].min(d[i - 1] + 1.0);
        }
        if i >= size {
            d[i] = d[i].min(d[i - size] + 1.0);
            if x > 0 {
                d[i] = d[i].min(d[i - size - 1] + diagonal);
            }
            if x + 1 < size {
                d[i] = d[i].min(d[i - size + 1] + diagonal);
            }
        }
    }
    for i in (0..d.len()).rev() {
        let x = i % size;
        if x + 1 < size {
            d[i] = d[i].min(d[i + 1] + 1.0);
        }
        if i + size < d.len() {
            d[i] = d[i].min(d[i + size] + 1.0);
            if x > 0 {
                d[i] = d[i].min(d[i + size - 1] + diagonal);
            }
            if x + 1 < size {
                d[i] = d[i].min(d[i + size + 1] + diagonal);
            }
        }
    }
    d
}

fn wire_pair(path: &Path, view: View, models: [&Mesh; 2]) -> Result<(), Error> {
    let images = models.map(|model| raster_view(model, view));
    let stride = view.size as usize;
    let mut pixels = Vec::with_capacity(stride * stride * 8);
    for y in 0..stride {
        for (mesh, image) in models.iter().zip(&images) {
            for x in 0..stride {
                let sample = image[y * stride + x];
                let colour = if sample.face == u32::MAX {
                    [28, 32, 38, 255]
                } else {
                    let corners =
                        mesh.triangles[sample.face as usize].map(|i| mesh.corners[i as usize]);
                    let projected = corners.map(|corner| view.project(corner.place));
                    let [a, b, c] = projected;
                    let twice_area =
                        ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs();
                    let distance = (0..3)
                        .map(|i| {
                            let edge = sub(projected[(i + 1) % 3], projected[(i + 2) % 3]);
                            sample.bary[i] * twice_area / edge[0].hypot(edge[1]).max(1.0e-8)
                        })
                        .fold(f32::INFINITY, f32::min);
                    let normal =
                        std::array::from_fn(|i| dot(corners.map(|c| c.normal[i]), sample.bary));
                    let value = (155.0 + 65.0 * dot(normal, [0.35, -0.48, 0.8])) as u8;
                    let line = (distance / 0.9).clamp(0.0, 1.0);
                    let tone = (43.0 + (f32::from(value) - 43.0) * line) as u8;
                    [tone, tone.saturating_add(9), tone.saturating_add(15), 255]
                };
                pixels.extend_from_slice(&colour);
            }
        }
    }
    save(path, &png([view.size * 2, view.size], &pixels)?)
}
