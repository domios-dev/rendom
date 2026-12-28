use crate::maps::{corners, place};
use crate::planar::make_tree;
use crate::view::{AXES, View, raster_view};
use crate::{png, save};
use parry3d::math::Vector;
use parry3d::query::PointQuery;
use rayon::prelude::*;
use rendom_core::Error;
use rendom_core::math::{Vec3, cross, dot, sub};
use rendom_mesh::Mesh;
use serde::Serialize;
use std::path::Path;

#[derive(Clone, Default, Serialize)]
pub struct ErrorRegion {
    pub name: String,
    pub centre_m: Vec3,
    pub size_m: Vec3,
    pub max_sampled_mm: f32,
    pub triangles: usize,
    pub slivers: usize,
}

#[derive(Serialize)]
pub struct ErrorPicture {
    pub scale_mm: f32,
    pub sides: Vec<&'static str>,
    pub regions: Vec<ErrorRegion>,
}

const GRID: usize = 4;
const SIZE: u32 = 256;

pub fn error_picture(heavy: &Mesh, light: &Mesh, path: &Path) -> Result<ErrorPicture, Error> {
    let source = make_tree(heavy)?;
    let target = make_tree(light)?;
    let bounds = heavy.bounds;
    let size = heavy.size().map(|side| side.max(1e-8));
    let bin = |point: Vec3| -> usize {
        let q: [usize; 3] = std::array::from_fn(|i| {
            (((point[i] - bounds[0][i]) / size[i]).clamp(0.0, 0.99999) * GRID as f32) as usize
        });
        (q[2] * GRID + q[1]) * GRID + q[0]
    };
    let regions: Vec<_> = (0..GRID.pow(3))
        .map(|i| {
            let q = [i % GRID, (i / GRID) % GRID, i / (GRID * GRID)];
            ErrorRegion {
                name: format!("r{}{}{}", q[0], q[1], q[2]),
                centre_m: std::array::from_fn(|j| {
                    bounds[0][j] + size[j] * (q[j] as f32 + 0.5) / GRID as f32
                }),
                size_m: size.map(|s| s / GRID as f32),
                ..ErrorRegion::default()
            }
        })
        .collect();
    let mut regions = regions;
    for triangle in &light.triangles {
        let [a, b, c] = triangle.map(|i| light.corners[i as usize].place);
        let middle = std::array::from_fn(|i| (a[i] + b[i] + c[i]) / 3.0);
        let ab = sub(b, a);
        let ac = sub(c, a);
        let bc = sub(c, b);
        let area = cross(ab, ac);
        let region = &mut regions[bin(middle)];
        region.triangles += 1;
        region.slivers += usize::from(
            dot(area, area).sqrt() < 0.01 * dot(ab, ab).max(dot(ac, ac)).max(dot(bc, bc)),
        );
    }
    let mut images = Vec::new();
    for (name, across, down, toward) in AXES {
        let view = View::new(heavy, [across, down, toward], SIZE);
        let a = raster_view(heavy, view);
        let b = raster_view(light, view);
        let samples: Vec<_> = a
            .par_iter()
            .zip(&b)
            .map(|(a, b)| {
                let at = [(a, heavy, &target), (b, light, &source)]
                    .into_iter()
                    .filter(|(s, _, _)| s.face != u32::MAX)
                    .map(|(s, m, other)| {
                        let p = place(corners(m, s.face), s.bary);
                        let error =
                            1000.0 * other.distance_to_local_point(Vector::from_array(p), false);
                        (bin(p), error)
                    })
                    .max_by(|a, b| a.1.total_cmp(&b.1));
                at
            })
            .collect();
        let mut worst = 0.0_f32;
        for &(index, mm) in samples.iter().flatten() {
            worst = worst.max(mm);
            regions[index].max_sampled_mm = regions[index].max_sampled_mm.max(mm);
        }
        images.push((name, worst, samples));
    }
    images.sort_by(|a, b| b.1.total_cmp(&a.1));
    images.truncate(3);
    let scale = images.iter().map(|entry| entry.1).fold(0.1_f32, f32::max);
    let mut picture = Vec::with_capacity((SIZE * SIZE * 12) as usize);
    for y in 0..SIZE {
        for (_, _, samples) in &images {
            for x in 0..SIZE {
                let shade =
                    samples[(y * SIZE + x) as usize].map_or([25, 30, 36, 255], |(_, distance)| {
                        let t = (distance / scale).sqrt().clamp(0.0, 1.0);
                        [
                            (32.0 + 222.0 * t) as u8,
                            (125.0 - 61.0 * t) as u8,
                            (213.0 - 185.0 * t) as u8,
                            255,
                        ]
                    });
                picture.extend(shade);
            }
        }
    }
    regions.retain(|r| r.triangles > 0 || r.max_sampled_mm > 0.0);
    regions.sort_by(|a, b| b.max_sampled_mm.total_cmp(&a.max_sampled_mm));
    save(path, &png([3 * SIZE, SIZE], &picture)?)?;
    Ok(ErrorPicture {
        scale_mm: scale,
        sides: images.into_iter().map(|i| i.0).collect(),
        regions,
    })
}
