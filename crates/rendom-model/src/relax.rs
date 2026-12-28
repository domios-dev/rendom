use crate::check::{shape, topology};
use crate::planar::{distance, make_tree};
use crate::refused;
use parry3d::math::Vector;
use parry3d::query::PointQueryWithLocation;
use rendom_core::Error;
use rendom_core::math::{Vec3, add, cross, dot, normalize, scale, sub};
use rendom_mesh::Mesh;
use serde::Serialize;
use std::collections::{BTreeSet, HashMap};

#[derive(Serialize)]
pub struct Relaxed {
    pub flips: usize,
    pub moved_vertices: usize,
    pub rejected_passes: u32,
    pub sampled_error_mm: f32,
}

fn point_key(p: Vec3) -> [u32; 3] {
    p.map(|v| if v == 0.0 { 0 } else { v.to_bits() })
}
fn face_normal(mesh: &Mesh, face: [u32; 3]) -> Vec3 {
    let [a, b, c] = face.map(|i| mesh.corners[i as usize].place);
    cross(sub(b, a), sub(c, a))
}
fn minimum(mesh: &Mesh, face: [u32; 3]) -> f32 {
    let p = face.map(|i| mesh.corners[i as usize].place);
    let cross = face_normal(mesh, face);
    let area = dot(cross, cross).sqrt();
    (0..3)
        .map(|i| area.atan2(dot(sub(p[(i + 1) % 3], p[i]), sub(p[(i + 2) % 3], p[i]))))
        .fold(std::f32::consts::PI, f32::min)
}

/// Change diagonals on nearly flat patches, without moving any of their vertices.
pub(crate) fn flip(mesh: &mut Mesh, passes: u32) -> usize {
    flip_constrained(mesh, passes, &BTreeSet::new(), 0.9945219)
}

pub(crate) fn flip_constrained(
    mesh: &mut Mesh,
    passes: u32,
    fixed: &BTreeSet<[u32; 2]>,
    normal_cosine: f32,
) -> usize {
    let mut flips = 0;
    for _ in 0..passes {
        let edges = topology(mesh);
        let mut order: Vec<_> = edges.iter().collect();
        order.sort_unstable_by_key(|(key, _)| **key);
        let mut aliases = HashMap::new();
        let indices: Vec<_> = mesh
            .corners
            .iter()
            .map(|c| {
                let at = aliases.len() as u32;
                *aliases.entry(point_key(c.place)).or_insert(at)
            })
            .collect();
        let mut changed = vec![false; mesh.triangles.len()];
        let mut inserted = BTreeSet::<[u32; 2]>::new();
        let mut count = 0;
        for (&key, edge) in order {
            let [f, g] = edge.faces.as_slice() else {
                continue;
            };
            let [f, g] = [*f, *g];
            if edge.winding != 0 || changed[f] || changed[g] {
                continue;
            }
            if !fixed.is_empty() {
                let first = mesh.triangles[f];
                let kept: Vec<_> = first
                    .into_iter()
                    .filter(|&i| key.contains(&indices[i as usize]))
                    .collect();
                if let [a, b] = kept.as_slice()
                    && fixed.contains(&[(*a).min(*b), (*a).max(*b)])
                {
                    continue;
                }
            }
            let [first, second] = [mesh.triangles[f], mesh.triangles[g]];
            let [n, m] = [face_normal(mesh, first), face_normal(mesh, second)];
            if dot(n, n) == 0.0
                || dot(m, m) == 0.0
                || dot(normalize(n), normalize(m)) < normal_cosine
            {
                continue;
            }
            let Some(i) = (0..3).find(|&i| {
                key.contains(&indices[first[i] as usize])
                    && key.contains(&indices[first[(i + 1) % 3] as usize])
            }) else {
                continue;
            };
            let [a, b, c] = [first[i], first[(i + 1) % 3], first[(i + 2) % 3]];
            let Some(d) = second
                .into_iter()
                .find(|&i| !key.contains(&indices[i as usize]))
            else {
                continue;
            };
            let shared = second.into_iter().all(|i| {
                let v = indices[i as usize];
                !key.contains(&v) || i == a || i == b
            });
            if !shared {
                continue;
            }
            let [u, v] = [indices[c as usize], indices[d as usize]];
            let diagonal = [u.min(v), u.max(v)];
            if u == v || edges.contains_key(&diagonal) || inserted.contains(&diagonal) {
                continue;
            }
            let [p, q] = [[c, d, b], [d, c, a]];
            let an = face_normal(mesh, p);
            let bn = face_normal(mesh, q);
            let old_area = dot(n, n).sqrt() + dot(m, m).sqrt();
            if dot(an, an) < 1e-20
                || dot(bn, bn) < 1e-20
                || dot(normalize(an), normalize(n)) < 0.99
                || dot(normalize(bn), normalize(m)) < 0.99
                || (dot(an, an).sqrt() + dot(bn, bn).sqrt() - old_area).abs() > old_area * 0.02
            {
                continue;
            }
            if minimum(mesh, p).min(minimum(mesh, q))
                > minimum(mesh, first).min(minimum(mesh, second)) + 0.006
            {
                mesh.triangles[f] = p;
                mesh.triangles[g] = q;
                changed[f] = true;
                changed[g] = true;
                inserted.insert(diagonal);
                count += 1;
            }
        }
        flips += count;
        if count == 0 {
            break;
        }
    }
    flips
}

pub fn relax(
    input: &Mesh,
    reference: &Mesh,
    millimetres: f32,
    passes: u32,
) -> Result<(Mesh, Relaxed), Error> {
    let tolerance = millimetres * 0.001;
    if !(1..=12).contains(&passes) || !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(refused(
            "relax needs a positive error and 1 to 12 passes",
            "pass --error MM and --passes N",
        ));
    }
    if !input.pictures.is_empty() || !input.patterns.is_empty() || input.parts.len() != 1 {
        return Err(refused(
            "relax works on a single unpainted surface",
            "relax the mesh before unwrapping and painting",
        ));
    }
    let source = make_tree(reference)?;
    let mut mesh = input.clone();
    let mut indices = HashMap::new();
    let mut originals = Vec::new();
    let aliases: Vec<_> = input
        .corners
        .iter()
        .map(|c| {
            *indices.entry(point_key(c.place)).or_insert_with(|| {
                let i = originals.len();
                originals.push(c.place);
                i
            })
        })
        .collect();
    let mut fixed = vec![false; originals.len()];
    let mut neighbours = vec![Vec::<u32>::new(); originals.len()];
    for ([a, b], edge) in topology(input) {
        neighbours[a as usize].push(b);
        neighbours[b as usize].push(a);
        let smooth = if let [f, g] = edge.faces.as_slice() {
            let [n, m] = [*f, *g].map(|i| normalize(face_normal(input, input.triangles[i])));
            dot(n, m) >= 0.94
        } else {
            false
        };
        if !smooth || edge.winding != 0 {
            fixed[a as usize] = true;
            fixed[b as usize] = true;
        }
    }
    for n in &mut neighbours {
        n.sort_unstable();
    }
    let mut places = originals.clone();
    let before = shape(input);
    let mut rejected_passes = 0;
    let mut flips = 0;
    for _ in 0..passes {
        let checkpoint = mesh.clone();
        let mut normals = vec![[0.0; 3]; originals.len()];
        for &face in &mesh.triangles {
            let n = face_normal(&mesh, face);
            for i in face {
                let at = aliases[i as usize];
                normals[at] = add(normals[at], n);
            }
        }
        let mut next = places.clone();
        for (i, &before) in places.iter().enumerate() {
            if fixed[i] || neighbours[i].is_empty() || dot(normals[i], normals[i]) < 1e-20 {
                continue;
            }
            let average = scale(
                neighbours[i]
                    .iter()
                    .fold([0.0; 3], |sum, &j| add(sum, places[j as usize])),
                1.0 / neighbours[i].len() as f32,
            );
            let n = normalize(normals[i]);
            let delta = sub(average, before);
            let tangent = sub(delta, scale(n, dot(delta, n)));
            let projected = add(before, scale(tangent, 0.35));
            let (on, (source_face, _)) =
                source.project_local_point_and_get_location(Vector::from_array(projected), false);
            let normal = normalize(face_normal(
                reference,
                reference.triangles[source_face as usize],
            ));
            let point = on.point.to_array();
            let shift = sub(point, originals[i]);
            if dot(shift, shift) <= tolerance * tolerance && dot(n, normal) > 0.88 {
                next[i] = point;
            }
        }
        // Reject vertex moves adjacent to disappearing or reversed faces.
        let mut refused = BTreeSet::new();
        for &face in &mesh.triangles {
            let ids = face.map(|i| aliases[i as usize]);
            let [a, b, c] = ids.map(|i| next[i]);
            let old = face_normal(&mesh, face);
            let normal = cross(sub(b, a), sub(c, a));
            if dot(normal, normal) <= 1e-20 || dot(normal, old) <= 0.0 {
                refused.extend(ids);
            }
        }
        for i in refused {
            next[i] = places[i];
        }
        for (i, c) in mesh.corners.iter_mut().enumerate() {
            c.place = next[aliases[i]];
        }
        let count = flip(&mut mesh, 2);
        // Accumulate geometric area at a welded point, respecting fixed ridges.
        let mut weighted = vec![[0.0; 3]; originals.len()];
        for &face in &mesh.triangles {
            let n = face_normal(&mesh, face);
            for corner in face {
                let i = aliases[corner as usize];
                weighted[i] = add(weighted[i], n);
            }
        }
        for (i, c) in mesh.corners.iter_mut().enumerate() {
            let at = aliases[i];
            if !fixed[at] && dot(weighted[at], weighted[at]) > 1e-20 {
                let average = normalize(weighted[at]);
                if dot(average, c.normal) > 0.88 {
                    c.normal = normalize(add(c.normal, average));
                }
            }
        }
        let pass = shape(&mesh);
        if pass.components != before.components
            || pass.euler_characteristic != before.euler_characteristic
            || pass.non_manifold_edges > before.non_manifold_edges
            || pass.non_manifold_vertices > before.non_manifold_vertices
            || pass.turned_edges > before.turned_edges
            || pass.turned_faces > before.turned_faces
            || (before.closed && !pass.closed)
        {
            mesh = checkpoint;
            rejected_passes += 1;
            break;
        }
        places = next;
        flips += count;
    }
    let after = shape(&mesh);
    let target = make_tree(&mesh)?;
    let error = distance(reference, &target).max(distance(&mesh, &source));
    if after.components != before.components
        || after.euler_characteristic != before.euler_characteristic
        || after.non_manifold_edges > before.non_manifold_edges
        || after.turned_faces > before.turned_faces
        || error > tolerance
    {
        return Err(refused(
            format!(
                "relax would change topology or exceeds the error budget ({:.2} mm sampled)",
                1000.0 * error
            ),
            "raise the mesh resolution, reduce passes or use a wider error budget",
        ));
    }
    Ok((
        mesh,
        Relaxed {
            flips,
            rejected_passes,
            moved_vertices: places
                .iter()
                .zip(&originals)
                .filter(|(a, b)| a != b)
                .count(),
            sampled_error_mm: 1000.0 * error,
        },
    ))
}
