use crate::maps::{corners, place};
use crate::planar::make_tree;
use crate::quality::{audit, key};
use crate::view::{AXES, Sample, View, raster_view};
use parry3d::{math::Vector, query::PointQuery, shape::TriMesh};
use rendom_core::Error;
use rendom_core::math::{Vec3, dot, normalize, sub};
use rendom_mesh::Mesh;
use serde::Serialize;

pub const PANEL: u32 = 240;
pub const BACKGROUND: [u8; 3] = [24, 30, 39];
const ANGLE: [Vec3; 3] = [
    [0.8660254, 0.5, 0.0],
    [0.12940952, -0.22414386, -0.9659258],
    [0.4829629, -0.8365163, 0.25881904],
];

type Pixel = [u8; 3];

#[derive(Clone, Copy, Serialize)]
pub struct RoundMetrics {
    pub triangles: usize,
    pub stars: usize,
    pub max_sampled_mm: f32,
    pub shading_rms: f32,
}

pub struct RoundPreview {
    pub metrics: RoundMetrics,
    pub shaded: Vec<Pixel>,
    pub wire: Vec<Pixel>,
    pub quality: Vec<Pixel>,
    pub error_mm: Vec<Option<f32>>,
}

/// One reference index and set of rasterized reference views, shared by every candidate.
pub struct RoundReference {
    view: View,
    tree: TriMesh,
    main: Vec<Sample>,
    sides: Vec<(View, Vec<Sample>)>,
}

impl RoundReference {
    pub fn new(heavy: &Mesh) -> Result<Self, Error> {
        let view = View::new(heavy, ANGLE, PANEL);
        let sides = AXES
            .iter()
            .map(|&(_, x, y, z)| {
                let view = View::new(heavy, [x, y, z], 96);
                (view, raster_view(heavy, view))
            })
            .collect();
        Ok(Self {
            view,
            tree: make_tree(heavy)?,
            main: raster_view(heavy, view),
            sides,
        })
    }

    pub fn project_percent(&self, point: Vec3) -> [f32; 2] {
        let p = self.view.project(point);
        [p[0] * 100.0 / PANEL as f32, p[1] * 100.0 / PANEL as f32]
    }

    pub fn inspect(&self, heavy: &Mesh, mesh: &Mesh) -> Result<RoundPreview, Error> {
        let faces = raster_view(mesh, self.view);
        let same = std::ptr::eq(heavy, mesh);
        let target = if same { None } else { Some(make_tree(mesh)?) };
        let (quality, marks, angles) = audit(mesh);
        let mut result = RoundPreview {
            metrics: RoundMetrics {
                triangles: mesh.triangles.len(),
                stars: quality.stars,
                max_sampled_mm: 0.0,
                shading_rms: 0.0,
            },
            shaded: Vec::with_capacity(faces.len()),
            wire: Vec::with_capacity(faces.len()),
            quality: Vec::with_capacity(faces.len()),
            error_mm: Vec::with_capacity(faces.len()),
        };
        let direction = light_direction(0);
        let mut maximum = 0.0_f32;
        for (i, (&a, &b)) in self.main.iter().zip(&faces).enumerate() {
            let error = error_at(a, heavy, target.as_ref(), b, mesh, &self.tree);
            maximum = maximum.max(error.unwrap_or_default());
            result.error_mm.push(error);
            let tone = shaded(mesh, b, self.view, direction);
            result.shaded.push(tone);
            if b.face == u32::MAX {
                result.wire.push(BACKGROUND);
                result.quality.push(BACKGROUND);
                continue;
            }

            let vertices = corners(mesh, b.face);
            let projected = vertices.map(|c| self.view.project(c.place));
            let x = (i % PANEL as usize) as f32 + 0.5;
            let y = (i / PANEL as usize) as f32 + 0.5;
            let mark = (0..3).any(|j| {
                (projected[j][0] - x).hypot(projected[j][1] - y) < 2.4
                    && marks.contains(&key(vertices[j].place))
            });
            result.quality.push(if mark {
                [255, 213, 100]
            } else if angles[b.face as usize] < 15.0 {
                [216, 79, 74]
            } else {
                tone.map(|c| c / 2 + 25)
            });
            let [p, q, r] = projected;
            let twice_area = ((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])).abs();
            let distance = (0..3)
                .map(|j| {
                    let edge = sub(projected[(j + 1) % 3], projected[(j + 2) % 3]);
                    b.bary[j] * twice_area / edge[0].hypot(edge[1]).max(1.0e-8)
                })
                .fold(f32::INFINITY, f32::min);
            result.wire.push(
                tone.map(|c| (36.0 + (c as f32 - 36.0) * (distance / 0.9).clamp(0.0, 1.0)) as u8),
            );
        }
        let mut squared = 0.0_f64;
        let mut count = 0;
        for (view, original) in &self.sides {
            let candidate = raster_view(mesh, *view);
            for (&a, b) in original.iter().zip(candidate) {
                if let Some(error) = error_at(a, heavy, target.as_ref(), b, mesh, &self.tree) {
                    maximum = maximum.max(error);
                    let a = pixel_normal(heavy, a, *view);
                    let b = pixel_normal(mesh, b, *view);
                    for i in [0, 2, 4, 6] {
                        let light = light_direction(i);
                        let delta = luminance(a, light) - luminance(b, light);
                        squared += f64::from(delta * delta);
                        count += 1;
                    }
                }
            }
        }
        result.metrics.max_sampled_mm = maximum;
        result.metrics.shading_rms = (squared / f64::from(count.max(1))).sqrt() as f32;
        Ok(result)
    }

    pub fn turn(&self, heavy: &Mesh, mesh: &Mesh) -> (Vec<[Vec<Pixel>; 2]>, f32) {
        let candidate = raster_view(mesh, self.view);
        let mut maximum = 0.0_f32;
        let frames = (0..8)
            .map(|i| {
                let light = light_direction(i);
                let mut a_pixels = Vec::with_capacity(candidate.len());
                let mut b_pixels = Vec::with_capacity(candidate.len());
                for (&a, &b) in self.main.iter().zip(&candidate) {
                    let a = pixel_normal(heavy, a, self.view);
                    let b = pixel_normal(mesh, b, self.view);
                    let l = luminance(a, light);
                    let r = luminance(b, light);
                    maximum = maximum.max((l - r).abs());
                    a_pixels.push(colour(a, l));
                    b_pixels.push(colour(b, r));
                }
                [a_pixels, b_pixels]
            })
            .collect();
        (frames, maximum)
    }
}

fn error_at(
    a: Sample,
    heavy: &Mesh,
    target: Option<&TriMesh>,
    b: Sample,
    mesh: &Mesh,
    source: &TriMesh,
) -> Option<f32> {
    let Some(target) = target else {
        return (a.face != u32::MAX).then_some(0.0);
    };
    [(a, heavy, target), (b, mesh, source)]
        .into_iter()
        .filter(|(s, _, _)| s.face != u32::MAX)
        .map(|(s, mesh, other)| {
            let p = place(corners(mesh, s.face), s.bary);
            1000.0
                * other
                    .distance_to_local_point(Vector::from_array(p), false)
                    .abs()
        })
        .reduce(f32::max)
}

fn pixel_normal(mesh: &Mesh, sample: Sample, view: View) -> Option<Vec3> {
    if sample.face == u32::MAX {
        return None;
    }
    let vertices = corners(mesh, sample.face);
    let n: Vec3 = std::array::from_fn(|i| dot(vertices.map(|c| c.normal[i]), sample.bary));
    let n = if dot(n, n) > 1e-10 {
        normalize(n)
    } else {
        view.axes[2]
    };
    Some(view.axes.map(|axis| dot(axis, n)))
}

fn light_direction(i: u32) -> Vec3 {
    let radians = (i as f32 - 1.0) * std::f32::consts::FRAC_PI_4 - 0.8;
    let (sin, cos) = radians.sin_cos();
    [0.94 * cos, 0.94 * sin, 0.34]
}

fn luminance(normal: Option<Vec3>, direction: Vec3) -> f32 {
    normal.map_or(0.0, |n| 0.16 + 0.8 * dot(n, direction).max(0.0))
}

fn colour(normal: Option<Vec3>, level: f32) -> Pixel {
    normal.map_or(BACKGROUND, |_| {
        [235.0, 212.0, 186.0].map(|c| (c * level.sqrt()) as u8)
    })
}

fn shaded(mesh: &Mesh, sample: Sample, view: View, direction: Vec3) -> Pixel {
    let n = pixel_normal(mesh, sample, view);
    colour(n, luminance(n, direction))
}
