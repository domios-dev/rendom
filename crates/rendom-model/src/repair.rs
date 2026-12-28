use crate::check::shape;
use crate::refused;
use rendom_core::Error;
use rendom_core::math::{Vec3, add, cross, dot, normalize, scale, sub};
use rendom_mesh::Mesh;
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};

#[derive(Serialize)]
pub struct Repair {
    pub separated_positions: usize,
    pub max_shift_mm: f32,
}

fn bits(place: Vec3) -> [u32; 3] {
    place.map(|v| if v == 0.0 { 0 } else { v.to_bits() })
}

fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

fn pair(parent: &mut [usize], a: usize, b: usize) {
    let a = root(parent, a);
    let b = root(parent, b);
    parent[a.max(b)] = a.min(b);
}

struct Side {
    from: usize,
    to: usize,
    forward: bool,
    normal: Vec3,
}

/// Separate closed sheets that meet only at welded edges or vertices.
/// The tiny displacement leaves each sheet independently representable in GLB.
pub fn separate(input: &Mesh, maximum_mm: f32) -> Result<(Mesh, Repair), Error> {
    let report = shape(input);
    if report.closed {
        return Ok((
            input.clone(),
            Repair {
                separated_positions: 0,
                max_shift_mm: 0.0,
            },
        ));
    }
    if report.boundary_edges > 0
        || report.turned_edges > 0
        || report.degenerate_faces > 0
        || !maximum_mm.is_finite()
        || !(0.001..=5.0).contains(&maximum_mm)
    {
        return Err(refused(
            "sheet separation requires matching edge windings and no open or degenerate faces",
            "inspect the source report and give a separation from 0.001 to 5 mm",
        ));
    }
    let indices = input.triangles.as_flattened();
    let places: Vec<_> = indices
        .iter()
        .map(|&i| input.corners[i as usize].place)
        .collect();
    let mut edges = BTreeMap::<[[u32; 3]; 2], Vec<Side>>::new();
    let mut normals = Vec::new();
    for (f, p) in places.chunks_exact(3).enumerate() {
        let n = cross(sub(p[1], p[0]), sub(p[2], p[0]));
        normals.push(n);
        for k in 0..3 {
            let from = 3 * f + k;
            let to = 3 * f + (k + 1) % 3;
            let [a, b] = [bits(places[from]), bits(places[to])];
            edges.entry([a.min(b), a.max(b)]).or_default().push(Side {
                from,
                to,
                forward: a < b,
                normal: normalize(n),
            });
        }
    }
    let mut parents: Vec<_> = (0..indices.len()).collect();
    for edge in edges.values() {
        let mut forward: Vec<_> = edge.iter().filter(|s| s.forward).collect();
        let mut reverse: Vec<_> = edge.iter().filter(|s| !s.forward).collect();
        if forward.len() != reverse.len() {
            return Err(refused(
                "a touching edge has unmatched windings",
                "repair reversed faces before separating sheets",
            ));
        }
        while !forward.is_empty() {
            let (i, j) = forward
                .iter()
                .enumerate()
                .flat_map(|(i, a)| {
                    reverse
                        .iter()
                        .enumerate()
                        .map(move |(j, b)| (i, j, dot(a.normal, b.normal)))
                })
                .max_by(|a, b| a.2.total_cmp(&b.2))
                .map(|(i, j, _)| (i, j))
                .expect("matched edge sides");
            let a = forward.swap_remove(i);
            let b = reverse.swap_remove(j);
            pair(&mut parents, a.from, b.to);
            pair(&mut parents, a.to, b.from);
        }
    }
    let roots: Vec<_> = (0..indices.len()).map(|i| root(&mut parents, i)).collect();
    let mut sheets = BTreeMap::<[u32; 3], BTreeMap<usize, Vec3>>::new();
    for (i, &r) in roots.iter().enumerate() {
        let sum = sheets
            .entry(bits(places[i]))
            .or_default()
            .entry(r)
            .or_insert([0.0; 3]);
        *sum = add(*sum, normals[i / 3]);
    }
    let mut moved = vec![None; indices.len()];
    let mut separated_positions = 0;
    for groups in sheets.values().filter(|group| group.len() > 1) {
        separated_positions += 1;
        let mut used = Vec::new();
        for (nth, (&r, &n)) in groups.iter().enumerate() {
            let axis = if dot(n, n) > 1e-20 {
                normalize(n)
            } else {
                [1.0, 0.0, 0.0]
            };
            let displacement = scale(
                axis,
                0.001 * maximum_mm * (0.6 + 0.4 * nth as f32 / groups.len() as f32),
            );
            let out = add(places[r], displacement);
            if used.contains(&bits(out)) || bits(out) == bits(places[r]) {
                return Err(refused(
                    "two sheets would still coincide after separation",
                    "try a slightly larger displacement",
                ));
            }
            used.push(bits(out));
            moved[r] = Some(out);
        }
    }
    let mut mesh = input.clone();
    mesh.corners.clear();
    mesh.patterns.clear();
    let mut reuse = HashMap::<(u32, usize), u32>::new();
    for (f, t) in mesh.triangles.iter_mut().enumerate() {
        for (k, i) in t.iter_mut().enumerate() {
            let id = 3 * f + k;
            let r = roots[id];
            let old = indices[id];
            *i = *reuse.entry((old, r)).or_insert_with(|| {
                let mut c = input.corners[old as usize];
                if let Some(p) = moved[r] {
                    c.place = p;
                }
                let i = mesh.corners.len() as u32;
                mesh.corners.push(c);
                if !input.patterns.is_empty() {
                    mesh.patterns.push(input.patterns[old as usize]);
                }
                i
            });
        }
    }
    let updated = shape(&mesh);
    if !updated.closed || updated.turned_faces > report.turned_faces {
        return Err(refused(
            "the touching surface could not be separated into closed sheets",
            "inspect the indicated contact or rebake at another grid phase",
        ));
    }
    Ok((
        mesh,
        Repair {
            separated_positions,
            max_shift_mm: maximum_mm,
        },
    ))
}
