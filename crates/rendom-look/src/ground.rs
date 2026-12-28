//! One compact height map for the static mesh that carries ground-hugging air.

use rendom_core::math::Vec3;
use rendom_core::{Error, Failure};
use rendom_mesh::{Bytes, Mesh, mesh_to_world_point};
use rendom_motion::card_air::{GROUND_SIDE, Ground};
use rendom_scene::{Build, Scene};
use std::path::Path;

pub(crate) fn ground_of(scene: &Scene, folder: &Path) -> Result<Option<Ground>, Error> {
    let Some(name) = &scene.film.fog_ground else {
        return Ok(None);
    };
    let refused = |message| {
        Error::new(
            Failure::Refused,
            "fog.ground",
            message,
            "set film.fog_ground to a static mesh of the walkable surface",
        )
    };
    let object = scene
        .objects
        .iter()
        .find(|object| object.name == *name)
        .ok_or_else(|| refused(format!("fog ground object \"{name}\" does not exist")))?;
    let Build::Mesh {
        file,
        digest,
        ticks,
        operators,
        ..
    } = &object.build
    else {
        return Err(refused(format!("fog ground \"{name}\" needs a mesh")));
    };
    if !ticks.is_empty() || !operators.nodes.is_empty() {
        return Err(refused(format!("fog ground \"{name}\" must stand still")));
    }
    let bytes = Bytes::read(&folder.join(file))?;
    if rendom_mesh::digest(&bytes) != *digest {
        return Err(refused(format!(
            "fog ground mesh \"{file}\" does not match its saved digest"
        )));
    }
    let mesh = Mesh::of(&bytes)?;
    if mesh.skeleton.is_some() {
        return Err(refused(format!(
            "fog ground \"{name}\" needs an unskinned mesh"
        )));
    }
    let [lo, hi] = mesh.bounds;
    let size = std::array::from_fn(|i| hi[i] - lo[i]);
    let middle = std::array::from_fn(|i| (lo[i] + hi[i]) * 0.5);
    let points: Vec<_> = mesh
        .corners
        .iter()
        .map(|corner| {
            mesh_to_world_point(
                corner.place,
                object.at,
                object.turn(),
                object.body(),
                middle,
                size,
            )
        })
        .collect();
    let mut low = [f32::INFINITY; 3];
    let mut high = [f32::NEG_INFINITY; 3];
    for point in &points {
        for i in 0..3 {
            low[i] = low[i].min(point[i]);
            high[i] = high[i].max(point[i]);
        }
    }
    let n = GROUND_SIDE;
    let lower = [low[0], low[1]];
    let step = [
        (high[0] - low[0]) / (n - 1) as f32,
        (high[1] - low[1]) / (n - 1) as f32,
    ];
    if !step.iter().all(|size| size.is_finite() && *size >= 0.0001) {
        return Err(refused(format!(
            "fog ground \"{name}\" needs nonzero width and depth"
        )));
    }
    let mut heights = vec![f32::NEG_INFINITY; n * n];
    let edge = |from: Vec3, to: Vec3, x: f32, y: f32| {
        (to[0] - from[0]) * (y - from[1]) - (to[1] - from[1]) * (x - from[0])
    };
    for triangle in &mesh.triangles {
        let [a, b, c] = triangle.map(|index| points[index as usize]);
        let area = edge(a, b, c[0], c[1]);
        if area <= 1e-8 {
            continue;
        }
        let bounds = |axis: usize| {
            let from = a[axis].min(b[axis]).min(c[axis]);
            let to = a[axis].max(b[axis]).max(c[axis]);
            let grid = |v: f32| ((v - lower[axis]) / step[axis]).clamp(0.0, (n - 1) as f32);
            grid(from).floor() as usize..=grid(to).ceil() as usize
        };
        for iy in bounds(1) {
            for ix in bounds(0) {
                let x = lower[0] + ix as f32 * step[0];
                let y = lower[1] + iy as f32 * step[1];
                let u = edge(b, c, x, y) / area;
                let v = edge(c, a, x, y) / area;
                let w = 1.0 - u - v;
                if u.min(v).min(w) >= -1e-5 {
                    let z = a[2] * u + b[2] * v + c[2] * w;
                    let old = &mut heights[iy * n + ix];
                    *old = old.max(z);
                }
            }
        }
    }
    let mut top = f32::NEG_INFINITY;
    for z in &mut heights {
        top = top.max(*z);
        if !z.is_finite() {
            // A sentinel is safe in the half-precision image and marks gaps in the mesh.
            *z = -65504.0;
        }
    }
    if !top.is_finite() {
        return Err(refused(format!(
            "fog ground \"{name}\" needs upward-facing triangles"
        )));
    }
    Ok(Some(Ground {
        cells: heights,
        lower,
        step,
        top,
    }))
}
