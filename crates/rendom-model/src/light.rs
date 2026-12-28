use crate::check::{shape, topology};
use meshopt::{SimplifyOptions, VertexDataAdapter};
use rendom_core::Error;
use rendom_core::math::{Vec3, cross, dot, sub};
use rendom_mesh::Mesh;
use serde::Serialize;

#[derive(Clone, Copy)]
pub enum Limit {
    Triangles(usize),
    Millimetres(f32),
    Both { triangles: usize, millimetres: f32 },
}

#[derive(Debug, Serialize)]
pub struct Light {
    pub input_triangles: usize,
    pub output_triangles: usize,
    pub input_slivers: usize,
    pub output_slivers: usize,
    pub output_turned_faces: usize,
    pub requested_triangles: Option<usize>,
    pub requested_error_mm: Option<f32>,
    pub meshopt_error_mm: f32,
    pub protected_corners: usize,
    pub retained_for_topology: bool,
    pub attempts_rejected: Vec<String>,
}

pub fn light(input: &Mesh, limit: Limit) -> Result<(Mesh, Light), Error> {
    let (requested_triangles, requested_error_mm) = match limit {
        Limit::Triangles(n) if n >= 1 => (Some(n), None),
        Limit::Millimetres(mm) if mm.is_finite() && mm > 0.0 => (None, Some(mm)),
        Limit::Both {
            triangles,
            millimetres,
        } if triangles >= 1 && millimetres.is_finite() && millimetres > 0.0 => {
            (Some(triangles), Some(millimetres))
        }
        _ => {
            return Err(crate::refused(
                "a simplification limit must be positive",
                "pass --triangles N or --error MM",
            ));
        }
    };
    let original = shape(input);
    let places: Vec<_> = input.corners.iter().map(|c| c.place).collect();
    let normals: Vec<_> = input.corners.iter().map(|c| c.normal).collect();
    let adapter = VertexDataAdapter::new(bytemuck::cast_slice(&places), 12, 0)
        .expect("three floats per position");
    let mut locks = vec![false; places.len()];
    let flat: Vec<_> = input
        .triangles
        .iter()
        .map(|face| {
            let [a, b, c] = face.map(|i| places[i as usize]);
            let normal = cross(sub(b, a), sub(c, a));
            let length = dot(normal, normal).sqrt();
            if length == 0.0 {
                [0.0; 3]
            } else {
                normal.map(|v| v / length)
            }
        })
        .collect();
    // Protect both sides of creases by exact position, including split normals and material seams.
    let mut crease_places = std::collections::HashSet::new();
    for edge in topology(input).values() {
        let [a, b] = edge.faces.as_slice() else {
            continue;
        };
        if dot(flat[*a], flat[*b]) >= std::f32::consts::FRAC_1_SQRT_2 {
            continue;
        }
        let p = input.triangles[*a].map(|i| position_key(places[i as usize]));
        let q = input.triangles[*b].map(|i| position_key(places[i as usize]));
        crease_places.extend(p.into_iter().filter(|v| q.contains(v)));
    }
    for (i, &place) in places.iter().enumerate() {
        locks[i] = crease_places.contains(&position_key(place));
    }
    let mut report = Light {
        input_triangles: original.triangles,
        output_triangles: original.triangles,
        input_slivers: original.slivers,
        output_slivers: original.slivers,
        output_turned_faces: original.turned_faces,
        requested_triangles,
        requested_error_mm,
        meshopt_error_mm: 0.0,
        protected_corners: locks.iter().filter(|&&b| b).count(),
        retained_for_topology: false,
        attempts_rejected: Vec::new(),
    };
    let longest = original.size_m.into_iter().fold(0.0, f32::max);
    let max_error = requested_error_mm.map_or(0.025 * longest, |mm| mm / 1000.0);

    // Check each candidate on the complete surface. An aggressive collapse can delete a small
    // shell or introduce degenerates despite the local edge rules.
    let mut locked_places = crease_places;
    for factor in [1.0, 1.0, 1.0, 0.5, 0.25, 0.125, 0.04, 0.01] {
        let mut mesh = input.clone();
        let mut error = 0.0_f32;
        mesh.triangles.clear();
        for part in &mut mesh.parts {
            let start = part.first as usize;
            let source = &input.triangles[start..start + part.count as usize];
            part.first = mesh.triangles.len() as u32;
            let target = requested_triangles.map_or(0, |n| {
                ((n.min(original.triangles) as f64 * source.len() as f64
                    / original.triangles as f64)
                    .round() as usize)
                    .clamp(1, source.len().max(1))
            });
            let mut distance = 0.0;
            let result = if source.len() > target.max(1) {
                meshopt::simplify_with_attributes_and_locks(
                    source.as_flattened(),
                    &adapter,
                    normals.as_flattened(),
                    &[0.025 * longest; 3],
                    12,
                    &locks,
                    target * 3,
                    max_error * factor,
                    SimplifyOptions::ErrorAbsolute
                        | SimplifyOptions::LockBorder
                        | SimplifyOptions::PreserveFolds,
                    Some(&mut distance),
                )
            } else {
                source.as_flattened().to_vec()
            };
            part.count = (result.len() / 3) as u32;
            mesh.triangles
                .extend(result.chunks_exact(3).map(|p| [p[0], p[1], p[2]]));
            error = error.max(distance);
        }
        let reduced = shape(&mesh);
        if mesh
            .parts
            .iter()
            .zip(&input.parts)
            .all(|(a, b)| a.count > 0 || b.count == 0)
            && reduced.components == original.components
            && (!original.closed || reduced.euler_characteristic == original.euler_characteristic)
            && reduced.non_manifold_vertices <= original.non_manifold_vertices
            && reduced.boundary_edges <= original.boundary_edges
            && reduced.non_manifold_edges <= original.non_manifold_edges
            && reduced.turned_edges <= original.turned_edges
            && reduced.degenerate_faces <= original.degenerate_faces
            && (!original.closed || reduced.closed)
        {
            report.protected_corners = locks.iter().filter(|&&b| b).count();
            report.meshopt_error_mm = 1000.0 * error;
            report.output_triangles = reduced.triangles;
            report.output_slivers = reduced.slivers;
            report.output_turned_faces = reduced.turned_faces;
            // Keep the frame of the surviving surface for measurements and previews.
            mesh.bounds = mesh.triangles.iter().flatten().fold(
                [[f32::INFINITY; 3], [f32::NEG_INFINITY; 3]],
                |[low, high], &i| {
                    let p = mesh.corners[i as usize].place;
                    [
                        std::array::from_fn(|j| low[j].min(p[j])),
                        std::array::from_fn(|j| high[j].max(p[j])),
                    ]
                },
            );
            return Ok((mesh, report));
        }
        // Pin both faces and their original neighbours at newly broken edges.
        // Lock by position so that each split corner remains on its own side.
        let mut bad = std::collections::HashSet::new();
        for edge in topology(&mesh).values() {
            if edge.faces.len() != 2 || edge.winding != 0 {
                for &face in &edge.faces {
                    bad.extend(mesh.triangles[face].map(|i| position_key(places[i as usize])));
                }
            }
        }
        for triangle in &input.triangles {
            let keys = triangle.map(|i| position_key(places[i as usize]));
            if keys.iter().any(|key| bad.contains(key)) {
                locked_places.extend(keys);
            }
        }
        for (i, &place) in places.iter().enumerate() {
            locks[i] = locked_places.contains(&position_key(place));
        }
        report.retained_for_topology = true;
        report.attempts_rejected.push(format!(
            "{} triangles had {} boundary, {} non-manifold and {} reversed edges, {} degenerate faces, {} pinched vertices and {} components (Euler {})",
            reduced.triangles, reduced.boundary_edges, reduced.non_manifold_edges, reduced.turned_edges,
            reduced.degenerate_faces, reduced.non_manifold_vertices, reduced.components, reduced.euler_characteristic,
        ));
    }
    Ok((input.clone(), report))
}

/// Reduce within both automatic limits, using sampled surface distance rather
/// than only the simplifier's collapse estimate.
pub fn auto_light(input: &Mesh, target: usize, mm: f32) -> Result<(Mesh, Light, f32), Error> {
    let source = crate::planar::make_tree(input)?;
    for factor in [1.0, 0.6, 0.3, 0.12] {
        let (mesh, mut report) = light(
            input,
            Limit::Both {
                triangles: target,
                millimetres: mm * factor,
            },
        )?;
        let nearby = crate::planar::make_tree(&mesh)?;
        let sampled = 1000.0
            * crate::planar::distance(&mesh, &source).max(crate::planar::distance(input, &nearby));
        if sampled <= mm {
            report.requested_error_mm = Some(mm);
            return Ok((mesh, report, sampled));
        }
    }
    let (_, mut report) = light(input, Limit::Triangles(input.triangles.len()))?;
    report.requested_triangles = Some(target);
    report.requested_error_mm = Some(mm);
    Ok((input.clone(), report, 0.0))
}

fn position_key(place: Vec3) -> [u32; 3] {
    place.map(|v| if v == 0.0 { 0 } else { v.to_bits() })
}
