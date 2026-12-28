use crate::check::{shape, topology};
use crate::refused;
use rendom_core::Error;
use rendom_core::math::{Vec3, add, cross, dot, normalize, scale, sub};
use rendom_mesh::{Corner, Mesh};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Copy)]
pub enum Bevel {
    Millimetres(f32),
    Worn,
}

#[derive(Serialize)]
pub struct BevelReport {
    pub selected_edges: usize,
    pub strips: usize,
    pub corner_patches: usize,
    pub concave_edges_left: usize,
    pub width_mm: [f32; 2],
}

struct Rim {
    a: u32,
    b: u32,
    sides: [usize; 2],
    width: f32,
}

fn index(place: Vec3) -> [u32; 3] {
    place.map(|v| if v == 0.0 { 0 } else { v.to_bits() })
}

pub fn bevel(input: &Mesh, settings: Bevel) -> Result<(Mesh, BevelReport), Error> {
    let source = shape(input);
    if !source.closed
        || input.parts.len() != 1
        || !input.pictures.is_empty()
        || !input.patterns.is_empty()
        || input.corners.iter().any(|c| c.colour != [1.0; 4])
    {
        return Err(refused(
            "bevel needs one closed, solid, unpainted part",
            "check the mesh and bevel before unwrapping and painting",
        ));
    }
    let raw = match settings {
        Bevel::Millimetres(mm) => mm,
        Bevel::Worn => 4.0,
    };
    if !raw.is_finite() || !(0.05..=100.0).contains(&raw) {
        return Err(refused(
            "bevel width must be from 0.05 to 100 mm",
            "pass --bevel 4mm",
        ));
    }
    let mut lookup = HashMap::new();
    let mut points = Vec::new();
    let aliases: Vec<_> = input
        .corners
        .iter()
        .map(|c| {
            *lookup.entry(index(c.place)).or_insert_with(|| {
                let i = points.len() as u32;
                points.push(c.place);
                i
            })
        })
        .collect();
    let original: Vec<_> = input
        .triangles
        .iter()
        .map(|t| t.map(|i| aliases[i as usize]))
        .collect();
    let normal: Vec<_> = original
        .iter()
        .map(|f| {
            let [a, b, c] = f.map(|i| points[i as usize]);
            cross(sub(b, a), sub(c, a))
        })
        .collect();
    let mut edges: Vec<_> = topology(input).into_iter().collect();
    edges.sort_unstable_by_key(|e| e.0);
    let mut restrictions = vec![Vec::<(usize, Vec3, f32)>::new(); points.len()];
    let mut adjacent = vec![Vec::<[usize; 2]>::new(); points.len()];
    let mut touching = vec![Vec::<usize>::new(); points.len()];
    for (face, t) in original.iter().enumerate() {
        for &i in t {
            touching[i as usize].push(face);
        }
    }
    let mut rims = Vec::new();
    let mut concave_edges_left = 0;
    for ([lo, hi], edge) in edges {
        let [f, g] = edge.faces.as_slice() else {
            continue;
        };
        let [f, g] = [*f, *g];
        let first = original[f];
        let second = original[g];
        let forward = (0..3).any(|i| first[i] == lo && first[(i + 1) % 3] == hi);
        let [a, b] = if forward { [lo, hi] } else { [hi, lo] };
        let from = points[a as usize];
        let delta = sub(points[b as usize], from);
        let len = dot(delta, delta).sqrt();
        let n = normal[f].map(|v| v / dot(normal[f], normal[f]).sqrt());
        let m = normal[g].map(|v| v / dot(normal[g], normal[g]).sqrt());
        let third = second
            .into_iter()
            .find(|&i| i != a && i != b)
            .expect("edge joins distinct vertices");
        let hard = dot(n, m) < 0.57357645;
        let convex = dot(n, sub(points[third as usize], from)) < -1e-8;
        if !hard || !convex {
            concave_edges_left += usize::from(hard && !convex);
            for i in [a, b] {
                adjacent[i as usize].push([f, g]);
            }
            continue;
        }
        let altitude = dot(normal[f], normal[f])
            .sqrt()
            .min(dot(normal[g], normal[g]).sqrt())
            / len;
        let width = (0.001 * raw).min(0.22 * len).min(0.22 * altitude);
        let edge = delta.map(|v| v / len);
        let [into_f, into_g] = [cross(n, edge), cross(edge, m)];
        rims.push(Rim {
            a,
            b,
            sides: [f, g],
            width,
        });
        for i in [a, b] {
            let hash = (i.wrapping_mul(0x9E37_79B9) ^ (i >> 3)).wrapping_add(0xA6C8_10D7);
            let factor = if matches!(settings, Bevel::Worn) {
                0.64 + 0.36 * (hash & 255) as f32 / 255.0
            } else {
                1.0
            };
            restrictions[i as usize]
                .extend([(f, into_f, width * factor), (g, into_g, width * factor)]);
        }
    }
    if rims.is_empty() {
        return Err(refused(
            "no convex edges meet the bevel angle threshold",
            "use the source bevel or the formula normal map for its relief",
        ));
    }

    let mut mesh = input.clone();
    mesh.corners.clear();
    mesh.triangles.clear();
    let mut records = HashMap::new();
    let mut limits = [f32::INFINITY, 0.0_f32];
    for (i, faces) in touching.iter().enumerate() {
        let mut groups = vec![usize::MAX; faces.len()];
        for seed in 0..faces.len() {
            if groups[seed] != usize::MAX {
                continue;
            }
            let mut queue = vec![seed];
            groups[seed] = seed;
            while let Some(at) = queue.pop() {
                for &[a, b] in &adjacent[i] {
                    let neighbour = if faces[at] == a {
                        b
                    } else if faces[at] == b {
                        a
                    } else {
                        continue;
                    };
                    let next = faces
                        .binary_search(&neighbour)
                        .expect("edge touches this vertex");
                    if groups[next] == usize::MAX {
                        groups[next] = seed;
                        queue.push(next);
                    }
                }
            }
        }
        for seed in 0..faces.len() {
            if groups[seed] != seed {
                continue;
            }
            let group: Vec<_> = faces
                .iter()
                .zip(&groups)
                .filter(|(_, tag)| **tag == seed)
                .map(|(&f, _)| f)
                .collect();
            let weights = group.iter().fold([0.0; 3], |n, &f| add(n, normal[f]));
            let axis = if dot(weights, weights) > 1e-20 {
                normalize(weights)
            } else {
                normalize(normal[group[0]])
            };
            let ridge = if axis[2].abs() < 0.8 {
                [0.0, 0.0, 1.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            let x = normalize(cross(ridge, axis));
            let y = cross(axis, x);
            let (mut aa, mut ab, mut bb, mut ar, mut br, mut max) =
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0_f32);
            for &(face, direction, width) in &restrictions[i] {
                if group.binary_search(&face).is_err() {
                    continue;
                }
                let [a, b] = [dot(x, direction), dot(y, direction)];
                aa += a * a;
                ab += a * b;
                bb += b * b;
                ar += a * width;
                br += b * width;
                max = max.max(width);
            }
            let determinant = aa * bb - ab * ab;
            let mut offset = if determinant > 1e-5 {
                add(
                    scale(x, (ar * bb - br * ab) / determinant),
                    scale(y, (br * aa - ar * ab) / determinant),
                )
            } else if aa + bb > 1e-5 {
                scale(add(scale(x, ar), scale(y, br)), 1.0 / (aa + bb))
            } else {
                [0.0; 3]
            };
            let distance = dot(offset, offset).sqrt();
            if distance > 2.4 * max {
                offset = scale(offset, 2.4 * max / distance);
            }
            if max > 0.0 {
                limits[0] = limits[0].min(max);
                limits[1] = limits[1].max(max);
            }
            let index = mesh.corners.len() as u32;
            mesh.corners.push(Corner {
                place: add(points[i], offset),
                normal: axis,
                ..Corner::default()
            });
            for f in group {
                records.insert((i as u32, f), index);
            }
        }
    }
    for (face, t) in original.iter().enumerate() {
        mesh.triangles.push(t.map(|i| records[&(i, face)]));
    }
    let mut caps = vec![BTreeMap::<u32, u32>::new(); points.len()];
    let mut strips = 0;
    for Rim {
        a,
        b,
        sides: [f, g],
        width,
    } in &rims
    {
        let (a, b, f, g, width) = (*a, *b, *f, *g, *width);
        let af = records[&(a, f)];
        let ag = records[&(a, g)];
        let bf = records[&(b, f)];
        let bg = records[&(b, g)];
        if af == ag && bf == bg {
            continue;
        }
        if af != ag {
            if caps[a as usize].insert(ag, af).is_some() {
                return Err(no_corner());
            }
            mesh.triangles.push([bf, af, ag]);
        }
        if bf != bg {
            if caps[b as usize].insert(bf, bg).is_some() {
                return Err(no_corner());
            }
            mesh.triangles.push([bf, ag, bg]);
        }
        if width > 0.0 {
            strips += 1;
        }
    }
    let mut corners = 0;
    for mut cap in caps {
        while let Some((&start, _)) = cap.first_key_value() {
            let mut loop_ = Vec::new();
            let mut current = start;
            loop {
                let next = cap.remove(&current).ok_or_else(no_corner)?;
                loop_.push(current);
                current = next;
                if current == start {
                    break;
                }
            }
            if loop_.len() >= 3 {
                corners += 1;
                mesh.triangles
                    .extend(loop_[1..].windows(2).map(|p| [loop_[0], p[0], p[1]]));
            }
        }
    }
    mesh.parts[0].count = mesh.triangles.len() as u32;
    let after = shape(&mesh);
    if !after.closed
        || after.components != source.components
        || after.euler_characteristic != source.euler_characteristic
        || after.turned_faces > source.turned_faces
    {
        return Err(no_corner());
    }
    Ok((
        mesh,
        BevelReport {
            selected_edges: rims.len(),
            strips,
            corner_patches: corners,
            concave_edges_left,
            width_mm: limits.map(|m| m * 1000.0),
        },
    ))
}

fn no_corner() -> Error {
    refused(
        "the proposed bevel would make an inconsistent corner or change topology",
        "try a narrower bevel or keep the source bevel and use a normal map",
    )
}
