//! Living-form adaptive retopology: importance-weighted PMP split/collapse/relax/flip
//! with exact analytical SDF projection and explicit star / sliver-fan elimination.

use super::sdf::BodyField;
use super::spec::ResolvedBody;
use crate::check::shape;
use rayon::prelude::*;
use rendom_core::Error;
use rendom_core::math::{Vec3, add, cross, dot, normalize, scale, sub};
use rendom_mesh::{Corner, Mesh};
use std::collections::{BTreeMap, BTreeSet, HashMap};

type Edge = [u32; 2];

#[inline]
fn edge(a: u32, b: u32) -> Edge {
    [a.min(b), a.max(b)]
}

#[inline]
fn length(v: Vec3) -> f32 {
    dot(v, v).sqrt()
}

#[inline]
fn unit(v: Vec3) -> Vec3 {
    let l = length(v);
    if l > 1e-12 && l.is_finite() {
        scale(v, 1.0 / l)
    } else {
        [0.0; 3]
    }
}

fn holds(old_flat: Vec3, [a, b, c]: [Vec3; 3], min_cos: f32) -> bool {
    let new_flat = cross(sub(b, a), sub(c, a));
    let old_l = length(old_flat);
    let new_l = length(new_flat);
    new_l > 1e-12 && dot(old_flat, new_flat) > min_cos * old_l * new_l
}

fn min_tri_angle([a, b, c]: [Vec3; 3]) -> f32 {
    let ab = sub(b, a);
    let bc = sub(c, b);
    let ca = sub(a, c);
    let area = length(cross(ab, sub(c, a)));
    if area <= 1e-14 {
        return 0.0;
    }
    let ang = |u: Vec3, v: Vec3| area.atan2(dot(u, v));
    ang(ab, sub(c, a))
        .min(ang(bc, sub(a, b)))
        .min(ang(ca, sub(b, c)))
}

struct MeshGraph {
    edges: BTreeMap<Edge, Vec<usize>>,
    around: Vec<Vec<u32>>,
    incident: Vec<Vec<usize>>,
    flat: Vec<Vec3>,
    normal: Vec<Vec3>,
}

fn build_graph(mesh: &Mesh) -> MeshGraph {
    let n = mesh.corners.len();
    let mut edges: BTreeMap<Edge, Vec<usize>> = BTreeMap::new();
    let mut around = vec![Vec::new(); n];
    let mut incident = vec![Vec::new(); n];
    let mut flat = Vec::with_capacity(mesh.triangles.len());
    let mut normal = vec![[0.0; 3]; n];

    for (fi, t) in mesh.triangles.iter().enumerate() {
        let [a, b, c] = t.map(|i| mesh.corners[i as usize].place);
        let f = cross(sub(b, a), sub(c, a));
        flat.push(f);
        for k in 0..3 {
            let vi = t[k] as usize;
            incident[vi].push(fi);
            normal[vi] = add(normal[vi], f);
            edges.entry(edge(t[k], t[(k + 1) % 3])).or_default().push(fi);
        }
    }
    for &[a, b] in edges.keys() {
        around[a as usize].push(b);
        around[b as usize].push(a);
    }
    for list in &mut around {
        list.sort_unstable();
    }
    for nrm in &mut normal {
        *nrm = unit(*nrm);
    }
    MeshGraph {
        edges,
        around,
        incident,
        flat,
        normal,
    }
}

fn weld_mesh(input: &Mesh) -> Mesh {
    let mut mesh = input.clone();
    mesh.corners.clear();
    let mut map = HashMap::new();
    for tri in &mut mesh.triangles {
        for idx in tri {
            let c = input.corners[*idx as usize];
            let key = c.place.map(|v| if v == 0.0 { 0 } else { v.to_bits() });
            *idx = *map.entry(key).or_insert_with(|| {
                let id = mesh.corners.len() as u32;
                mesh.corners.push(c);
                id
            });
        }
    }
    mesh
}

fn compact_mesh(mesh: &mut Mesh) {
    let mut used = vec![u32::MAX; mesh.corners.len()];
    let mut new_corners = Vec::with_capacity(mesh.corners.len());
    for tri in &mut mesh.triangles {
        for idx in tri {
            let u = &mut used[*idx as usize];
            if *u == u32::MAX {
                *u = new_corners.len() as u32;
                new_corners.push(mesh.corners[*idx as usize]);
            }
            *idx = *u;
        }
    }
    mesh.corners = new_corners;
    if let Some(p) = mesh.parts.first_mut() {
        p.first = 0;
        p.count = mesh.triangles.len() as u32;
    }
}

/// Compute per-vertex target edge lengths calibrated so the weighted surface area
/// yields approximately `target_triangles`, denser at face/ears/paws/joints and high curvature.
fn desired_lengths(
    mesh: &Mesh,
    g: &MeshGraph,
    body: &ResolvedBody,
    target_triangles: usize,
) -> Vec<f32> {
    let n = mesh.corners.len();
    // 1. Anatomical density factor per vertex (smooth Gaussian blend over joint densities).
    let mut mult = vec![1.0f32; n];
    for (vi, c) in mesh.corners.iter().enumerate() {
        let p = c.place;
        let mut w_sum = 0.0f32;
        let mut d_sum = 0.0f32;
        for j in &body.joints {
            let dist = length(sub(p, j.at));
            let sigma = (j.radius * 2.2).max(0.032);
            let w = (-0.5 * (dist / sigma).powi(2)).exp();
            if w > 1e-4 {
                w_sum += w;
                d_sum += w * j.density;
            }
        }
        mult[vi] = if w_sum > 1e-4 {
            (d_sum / w_sum).clamp(0.42, 1.5)
        } else {
            1.0
        };
    }

    // 2. Mild curvature tightening (ear rims, eyelids, toes, nose bridge).
    let mut curv = vec![1.0f32; n];
    for &[a, b] in g.edges.keys() {
        let [ai, bi] = [a as usize, b as usize];
        let sine = length(cross(g.normal[ai], g.normal[bi])).min(1.0);
        let d = length(sub(mesh.corners[ai].place, mesh.corners[bi].place)).max(1e-5);
        let kappa = sine / d; // ~ 1 / radius of curvature
        // Cap tightening so smooth curves stay even and never explode triangles.
        let factor = (1.0 / (1.0 + 0.012 * kappa).sqrt()).clamp(0.55, 1.0);
        curv[ai] = curv[ai].min(factor);
        curv[bi] = curv[bi].min(factor);
    }
    for i in 0..n {
        mult[i] = (mult[i] * curv[i]).clamp(0.38, 1.45);
    }

    // 3. Global scale factor `s` so integral(dA / (0.4330127 * (s * mult)^2)) == target_triangles.
    let mut weighted_area = 0.0f64;
    for (fi, tri) in mesh.triangles.iter().enumerate() {
        let area = 0.5 * f64::from(length(g.flat[fi]));
        let m = (f64::from(mult[tri[0] as usize])
            + f64::from(mult[tri[1] as usize])
            + f64::from(mult[tri[2] as usize]))
            / 3.0;
        weighted_area += area / (m * m).max(1e-6);
    }
    let s = (weighted_area / (0.4330127 * target_triangles.max(64) as f64)).sqrt() as f32;
    mult.into_iter().map(|m| (s * m).max(0.0012)).collect()
}

fn split_edges(mesh: &mut Mesh, g: &MeshGraph, lengths: &[f32], field: &BodyField) -> usize {
    let mut cut: BTreeMap<Edge, u32> = BTreeMap::new();
    for &[a, b] in g.edges.keys() {
        let [pa, pb] = [mesh.corners[a as usize].place, mesh.corners[b as usize].place];
        let lim = lengths[a as usize].min(lengths[b as usize]);
        if length(sub(pb, pa)) <= 1.3333 * lim {
            continue;
        }
        let mid = field.project(scale(add(pa, pb), 0.5));
        let id = mesh.corners.len() as u32;
        mesh.corners.push(Corner {
            place: mid,
            normal: field.normal(mid),
            ..Corner::default()
        });
        cut.insert([a, b], id);
    }
    if cut.is_empty() {
        return 0;
    }
    let mut triangles = Vec::with_capacity(mesh.triangles.len() + 2 * cut.len());
    for &t in &mesh.triangles {
        let mut own = vec![t];
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            if let Some(&mid) = cut.get(&edge(a, b)) {
                let (i, j) = own
                    .iter()
                    .enumerate()
                    .find_map(|(i, f)| {
                        (0..3)
                            .find(|&j| f[j] == a && f[(j + 1) % 3] == b)
                            .map(|j| (i, j))
                    })
                    .expect("edge still present");
                let opp = own.swap_remove(i)[(j + 2) % 3];
                own.extend([[a, mid, opp], [mid, b, opp]]);
            }
        }
        triangles.extend(own);
    }
    mesh.triangles = triangles;
    mesh.parts[0].count = mesh.triangles.len() as u32;
    cut.len()
}

fn collapse_edges(mesh: &mut Mesh, lengths: &[f32], field: &BodyField) -> usize {
    let g = build_graph(mesh);
    let mut candidates: Vec<(f32, Edge)> = g
        .edges
        .iter()
        .filter_map(|(&key, faces)| {
            if faces.len() != 2 {
                return None;
            }
            let [a, b] = key.map(|i| i as usize);
            let lim = lengths.get(a).copied()?.min(*lengths.get(b)?);
            let d = length(sub(mesh.corners[a].place, mesh.corners[b].place));
            (d < 0.78 * lim).then_some((d, key))
        })
        .collect();
    candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));

    let mut changed = vec![false; mesh.corners.len()];
    let mut replace: Vec<u32> = (0..mesh.corners.len() as u32).collect();
    let mut count = 0usize;

    for (_, key) in candidates {
        let [a, b] = key.map(|i| i as usize);
        if changed[a] || changed[b] {
            continue;
        }
        // Prevent creating a star (degree > 8) when collapsing two vertices.
        let deg_merged = g.around[a].len() + g.around[b].len() - 4;
        if deg_merged > 8 {
            continue;
        }
        // Manifold link condition: exactly 2 common neighbors.
        let shared = g.around[b]
            .iter()
            .filter(|j| g.around[a].binary_search(j).is_ok())
            .count();
        if shared != 2 {
            continue;
        }
        let mid = field.project(scale(add(mesh.corners[a].place, mesh.corners[b].place), 0.5));
        let ok = g.incident[a].iter().chain(&g.incident[b]).all(|&f| {
            let face = mesh.triangles[f];
            if face.contains(&(a as u32)) && face.contains(&(b as u32)) {
                return true;
            }
            let verts = face.map(|id| {
                if id as usize == a || id as usize == b {
                    mid
                } else {
                    mesh.corners[id as usize].place
                }
            });
            holds(g.flat[f], verts, 0.25)
        });
        if !ok {
            continue;
        }
        replace[b] = a as u32;
        mesh.corners[a].place = mid;
        for &nb in g.around[a].iter().chain(&g.around[b]) {
            changed[nb as usize] = true;
        }
        changed[a] = true;
        changed[b] = true;
        count += 1;
    }

    if count > 0 {
        mesh.triangles.retain_mut(|f| {
            *f = f.map(|i| replace[i as usize]);
            f[0] != f[1] && f[0] != f[2] && f[1] != f[2]
        });
        compact_mesh(mesh);
    }
    count
}

fn tangential_relax(mesh: &mut Mesh, field: &BodyField, strength: f32) {
    let g = build_graph(mesh);
    let points: Vec<Vec3> = mesh.corners.iter().map(|c| c.place).collect();
    let candidate: Vec<Vec3> = (0..points.len())
        .into_par_iter()
        .map(|i| {
            let adj = &g.around[i];
            if adj.is_empty() {
                return points[i];
            }
            let p = points[i];
            let n = g.normal[i];
            let avg = scale(
                adj.iter().fold([0.0; 3], |acc, &j| add(acc, points[j as usize])),
                1.0 / adj.len() as f32,
            );
            let d = sub(avg, p);
            let t = sub(d, scale(n, dot(d, n)));
            field.project(add(p, scale(t, strength)))
        })
        .collect();

    let mut prevent = BTreeSet::new();
    for (f, t) in mesh.triangles.iter().enumerate() {
        if !holds(g.flat[f], t.map(|i| candidate[i as usize]), 0.20) {
            prevent.extend(t.iter().copied());
        }
    }
    for (i, p) in candidate.into_iter().enumerate() {
        if !prevent.contains(&(i as u32)) {
            mesh.corners[i].place = p;
        }
    }
}

/// Flip edges to equalize vertex valences toward 6 and explicitly break stars (degree > 8)
/// and sliver fans (triangles with small angles).
fn valence_and_quality_flip(mesh: &mut Mesh, passes: u32, min_normal_cos: f32, force_stars: bool) -> usize {
    let mut total_flips = 0usize;
    for _ in 0..passes {
        let g = build_graph(mesh);
        let mut degree: Vec<i32> = g.around.iter().map(|v| v.len() as i32).collect();
        let mut changed = vec![false; mesh.triangles.len()];
        let mut inserted: BTreeSet<Edge> = BTreeSet::new();
        let mut flips = 0usize;

        for (&key, faces) in &g.edges {
            if faces.len() != 2 {
                continue;
            }
            let [f, h] = [faces[0], faces[1]];
            if changed[f] || changed[h] {
                continue;
            }
            let [tf, th] = [mesh.triangles[f], mesh.triangles[h]];
            let Some(k) = (0..3).find(|&i| {
                edge(tf[i], tf[(i + 1) % 3]) == key
            }) else {
                continue;
            };
            let [a, b, c] = [tf[k], tf[(k + 1) % 3], tf[(k + 2) % 3]];
            let Some(d) = th.into_iter().find(|&v| v != a && v != b) else {
                continue;
            };
            if c == d {
                continue;
            }
            let diag = edge(c, d);
            if g.edges.contains_key(&diag) || inserted.contains(&diag) {
                continue;
            }
            let [da, db, dc, dd] = [
                degree[a as usize],
                degree[b as usize],
                degree[c as usize],
                degree[d as usize],
            ];
            let has_star = da > 8 || db > 8;
            // Never create a new star!
            if dc >= 8 || dd >= 8 {
                continue;
            }
            let [p, q] = [[c, d, b], [d, c, a]];
            let nf = g.flat[f];
            let nh = g.flat[h];
            let np = cross(
                sub(mesh.corners[p[1] as usize].place, mesh.corners[p[0] as usize].place),
                sub(mesh.corners[p[2] as usize].place, mesh.corners[p[0] as usize].place),
            );
            let nq = cross(
                sub(mesh.corners[q[1] as usize].place, mesh.corners[q[0] as usize].place),
                sub(mesh.corners[q[2] as usize].place, mesh.corners[q[0] as usize].place),
            );
            if length(np) < 1e-12 || length(nq) < 1e-12 {
                continue;
            }
            let (unf, unh) = (unit(nf), unit(nh));
            let (unp, unq) = (unit(np), unit(nq));
            let cos_lim = if has_star && force_stars { 0.45 } else { min_normal_cos };
            if dot(unf, unh) < cos_lim || dot(unp, unf) < 0.35 || dot(unq, unh) < 0.35 {
                continue;
            }
            let old_ang = min_tri_angle(tf.map(|i| mesh.corners[i as usize].place))
                .min(min_tri_angle(th.map(|i| mesh.corners[i as usize].place)));
            let new_ang = min_tri_angle(p.map(|i| mesh.corners[i as usize].place))
                .min(min_tri_angle(q.map(|i| mesh.corners[i as usize].place)));

            let old_val_err = (da - 6).abs() + (db - 6).abs() + (dc - 6).abs() + (dd - 6).abs();
            let new_val_err =
                (da - 7).abs() + (db - 7).abs() + (dc - 5).abs() + (dd - 5).abs();

            let improve_star = has_star && force_stars && new_ang > 0.14; // > ~8 deg
            let improve_val = new_val_err < old_val_err && new_ang > 0.22 && new_ang >= old_ang * 0.72;
            let improve_ang = new_ang > old_ang + 0.08 && new_val_err <= old_val_err + 1;

            if improve_star || improve_val || improve_ang {
                mesh.triangles[f] = p;
                mesh.triangles[h] = q;
                degree[a as usize] -= 1;
                degree[b as usize] -= 1;
                degree[c as usize] += 1;
                degree[d as usize] += 1;
                changed[f] = true;
                changed[h] = true;
                inserted.insert(diag);
                flips += 1;
            }
        }
        total_flips += flips;
        if flips == 0 {
            break;
        }
    }
    total_flips
}

/// Retopologize a heavy closed animal skin to approximately `target_triangles` with
/// bone-aware density (denser at face, ears, paws, joints), analytical SDF projection,
/// and strict star elimination.
pub fn remesh_body_skin(
    heavy: &Mesh,
    body: &ResolvedBody,
    field: &BodyField,
    target_triangles: usize,
    passes: u32,
) -> Result<Mesh, Error> {
    let mut mesh = weld_mesh(heavy);
    let orig = shape(&mesh);

    for _pass in 0..passes.clamp(1, 16) {
        let prev = mesh.clone();
        let g = build_graph(&mesh);
        let lengths = desired_lengths(&mesh, &g, body, target_triangles);
        split_edges(&mut mesh, &g, &lengths, field);
        for _ in 0..3 {
            let lengths_now = if mesh.corners.len() == lengths.len() {
                lengths.clone()
            } else {
                let g2 = build_graph(&mesh);
                desired_lengths(&mesh, &g2, body, target_triangles)
            };
            if collapse_edges(&mut mesh, &lengths_now, field) == 0 {
                break;
            }
        }
        valence_and_quality_flip(&mut mesh, 3, 0.75, false);
        tangential_relax(&mut mesh, field, 0.45);
        valence_and_quality_flip(&mut mesh, 2, 0.75, false);

        let audit = shape(&mesh);
        if !audit.closed
            || audit.non_manifold_edges > 0
            || audit.non_manifold_vertices > 0
            || audit.turned_edges > 0
            || audit.components != orig.components
        {
            mesh = prev;
            break;
        }
    }

    // Final star & sliver-fan elimination + smoothing.
    for _ in 0..8 {
        let prev = mesh.clone();
        let flips = valence_and_quality_flip(&mut mesh, 4, 0.55, true);
        tangential_relax(&mut mesh, field, 0.30);
        let audit = shape(&mesh);
        if !audit.closed || audit.non_manifold_edges > 0 || audit.turned_edges > 0 {
            mesh = prev;
            break;
        }
        if flips == 0 {
            break;
        }
    }

    // Recompute exact analytical SDF normals and bounds.
    let normals: Vec<Vec3> = mesh
        .corners
        .par_iter()
        .map(|c| normalize(field.normal(c.place)))
        .collect();
    for (c, n) in mesh.corners.iter_mut().zip(normals) {
        c.normal = n;
    }
    mesh.bounds = mesh.corners.iter().fold(
        [[f32::INFINITY; 3], [f32::NEG_INFINITY; 3]],
        |[lo, hi], c| {
            [
                std::array::from_fn(|i| lo[i].min(c.place[i])),
                std::array::from_fn(|i| hi[i].max(c.place[i])),
            ]
        },
    );
    Ok(mesh)
}
