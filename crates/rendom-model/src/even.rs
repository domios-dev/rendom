//! Incremental remeshing following the split/collapse/flip/slide/project passes
//! in PMP, src/pmp/algorithms/remeshing.cpp at 2e24fdd5f7e178ae260b80b5496ce5073f65ef5c.
//! PMP is MIT. The implementation here uses RENDOM triangles and has no PMP,
//! Eigen, or viewer dependency. See vendor/pmp-notice/LICENSE.txt.

use crate::check::shape;
use crate::planar::{distance, make_tree};
use crate::refused;
use parry3d::math::Vector;
use parry3d::query::PointQuery;
use rayon::prelude::*;
use rendom_core::Error;
use rendom_core::math::{Vec3, add, cross, dot, normalize, scale, sub};
use rendom_mesh::{Corner, Mesh};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, HashMap};

type Edge = [u32; 2];
fn edge(a: u32, b: u32) -> Edge {
    [a.min(b), a.max(b)]
}
fn vector(p: Vec3) -> Vector {
    Vector::from_array(p)
}
fn length(p: Vec3) -> f32 {
    dot(p, p).sqrt()
}
fn unit(p: Vec3) -> Vec3 {
    if dot(p, p) > 1e-20 {
        normalize(p)
    } else {
        [0.0; 3]
    }
}

pub type Project<'a> = dyn FnMut(&[Vec3], &[Vec3]) -> Result<Vec<Vec3>, Error> + 'a;

pub struct EvenOptions {
    pub triangles: usize,
    pub error_mm: f32,
    pub passes: u32,
    pub adaptive: bool,
    pub feature_angle_degrees: f32,
}

#[derive(Serialize)]
pub struct Even {
    pub input_triangles: usize,
    pub output_triangles: usize,
    pub feature_edges: usize,
    pub splits: usize,
    pub collapses: usize,
    pub flips: usize,
    pub rejected_passes: usize,
    pub sampled_error_mm: f32,
    pub target_edge_m: f32,
}

struct Graph {
    edges: BTreeMap<Edge, Vec<usize>>,
    around: Vec<Vec<u32>>,
    incident: Vec<Vec<usize>>,
    flat: Vec<Vec3>,
    normal: Vec<Vec3>,
}

fn graph(mesh: &Mesh) -> Graph {
    let count = mesh.corners.len();
    let mut result = Graph {
        edges: BTreeMap::new(),
        around: vec![Vec::new(); count],
        incident: vec![Vec::new(); count],
        flat: Vec::with_capacity(mesh.triangles.len()),
        normal: vec![[0.0; 3]; count],
    };
    for (f, t) in mesh.triangles.iter().enumerate() {
        let [a, b, c] = t.map(|i| mesh.corners[i as usize].place);
        let flat = cross(sub(b, a), sub(c, a));
        result.flat.push(flat);
        for k in 0..3 {
            let at = t[k] as usize;
            result.incident[at].push(f);
            result.normal[at] = add(result.normal[at], flat);
            result
                .edges
                .entry(edge(t[k], t[(k + 1) % 3]))
                .or_default()
                .push(f);
        }
    }
    for &[a, b] in result.edges.keys() {
        result.around[a as usize].push(b);
        result.around[b as usize].push(a);
    }
    for list in &mut result.around {
        list.sort_unstable();
    }
    for n in &mut result.normal {
        *n = unit(*n);
    }
    result
}

fn welded(input: &Mesh) -> Mesh {
    let mut mesh = input.clone();
    mesh.corners.clear();
    let mut known = HashMap::new();
    for triangle in &mut mesh.triangles {
        for i in triangle {
            let c = input.corners[*i as usize];
            let key = c.place.map(|v| if v == 0.0 { 0 } else { v.to_bits() });
            *i = *known.entry(key).or_insert_with(|| {
                let next = mesh.corners.len() as u32;
                mesh.corners.push(c);
                next
            });
        }
    }
    mesh
}

pub fn even(
    input: &Mesh,
    settings: EvenOptions,
    project: Option<&mut Project<'_>>,
) -> Result<(Mesh, Even), Error> {
    remesh(input, settings, project, false)
}

pub(crate) fn remesh(
    input: &Mesh,
    settings: EvenOptions,
    mut project: Option<&mut Project<'_>>,
    open_patch: bool,
) -> Result<(Mesh, Even), Error> {
    let original = shape(input);
    if (!original.closed
        && (!open_patch || original.non_manifold_edges > 0 || original.turned_edges > 0))
        || input.parts.len() != 1
        || !input.pictures.is_empty()
        || !input.patterns.is_empty()
        || input.corners.iter().any(|c| c.colour != [1.0; 4])
    {
        return Err(refused(
            "even remeshing requires one closed static part without UV textures, pattern coordinates or vertex colours",
            "check the source and remesh before painting",
        ));
    }
    if settings.triangles < 8
        || settings.triangles > 2_000_000
        || !(1..=16).contains(&settings.passes)
        || !settings.error_mm.is_finite()
        || settings.error_mm <= 0.0
        || !(15.0..=89.0).contains(&settings.feature_angle_degrees)
    {
        return Err(refused(
            "invalid remeshing density, error, feature angle or number of passes",
            "pass --triangles N, a positive --error MM and 1 to 16 passes",
        ));
    }
    let mut mesh = welded(input);
    let initial = graph(&mesh);
    let cosine = settings.feature_angle_degrees.to_radians().cos();
    let boundary: BTreeSet<_> = initial
        .edges
        .iter()
        .filter(|(_, faces)| faces.len() == 1)
        .map(|(&edge, _)| edge)
        .collect();
    let boundary_vertices = feature_vertices(&boundary, mesh.corners.len());
    let mut features: BTreeSet<_> = initial
        .edges
        .iter()
        .filter_map(|(&key, faces)| {
            let [a, b] = faces.as_slice() else {
                return Some(key);
            };
            (dot(unit(initial.flat[*a]), unit(initial.flat[*b])) < cosine).then_some(key)
        })
        .collect();
    let error = settings.error_mm * 0.001;
    let area = 0.5 * initial.flat.iter().map(|&n| length(n)).sum::<f32>();
    let target = (area / (0.4330127 * settings.triangles as f32)).sqrt();
    let source = make_tree(input)?;
    let mut report = Even {
        input_triangles: input.triangles.len(),
        output_triangles: input.triangles.len(),
        feature_edges: features.len(),
        splits: 0,
        collapses: 0,
        flips: 0,
        rejected_passes: 0,
        sampled_error_mm: 0.0,
        target_edge_m: target,
    };
    for _ in 0..settings.passes {
        let previous = mesh.clone();
        let prior_features = features.clone();
        let now = graph(&mesh);
        let lengths = desired(&mesh, &now, target, error, settings.adaptive);
        let splits = split(&mut mesh, &now, &lengths, &mut features, &boundary);
        let mut collapses = 0;
        for _ in 0..3 {
            let removed = collapse(&mut mesh, &lengths, &mut features, &boundary_vertices);
            collapses += removed;
            if removed == 0 {
                break;
            }
        }
        let graph = graph(&mesh);
        let fixed = feature_vertices(&features, mesh.corners.len());
        let points: Vec<_> = mesh.corners.iter().map(|c| c.place).collect();
        let mut candidate = points.clone();
        let mut moved = Vec::new();
        for (i, &p) in points.iter().enumerate() {
            if fixed[i] != 0 || graph.around[i].is_empty() {
                continue;
            }
            let n = graph.normal[i];
            let adjacent = &graph.around[i];
            let average = scale(
                adjacent
                    .iter()
                    .fold([0.0; 3], |a, &j| add(a, points[j as usize])),
                1.0 / adjacent.len() as f32,
            );
            let d = sub(average, p);
            let t = sub(d, scale(n, dot(d, n)));
            candidate[i] = add(p, scale(t, 0.42));
            moved.push(i);
        }
        let query: Vec<_> = moved.iter().map(|&i| candidate[i]).collect();
        let normals: Vec<_> = moved.iter().map(|&i| graph.normal[i]).collect();
        let answer = if let Some(formula) = project.as_deref_mut() {
            formula(&query, &normals)?
        } else {
            query
                .par_iter()
                .map(|&p| {
                    source
                        .project_local_point(vector(p), false)
                        .point
                        .to_array()
                })
                .collect()
        };
        if answer.len() != query.len() || answer.iter().flatten().any(|v| !v.is_finite()) {
            return Err(refused(
                "the projection returned incomplete or non-finite positions",
                "check the projection formula and its origin",
            ));
        }
        for (&i, p) in moved.iter().zip(answer) {
            candidate[i] = p;
        }
        let mut prevent = BTreeSet::new();
        for (f, t) in mesh.triangles.iter().enumerate() {
            if !holds(graph.flat[f], t.map(|i| candidate[i as usize]), 0.25) {
                prevent.extend(t.iter().copied());
            }
        }
        for (i, p) in candidate.into_iter().enumerate() {
            if !prevent.contains(&(i as u32)) {
                mesh.corners[i].place = p;
            }
        }
        let flips = crate::relax::flip_constrained(&mut mesh, 2, &features, 0.94);
        let audit = shape(&mesh);
        if (!audit.closed && !open_patch)
            || audit.boundary_edges != original.boundary_edges
            || audit.non_manifold_edges > original.non_manifold_edges
            || audit.turned_edges > original.turned_edges
            || audit.non_manifold_vertices > original.non_manifold_vertices
            || audit.components != original.components
            || audit.euler_characteristic != original.euler_characteristic
        {
            mesh = previous;
            features = prior_features;
            report.rejected_passes += 1;
            break;
        }
        report.splits += splits;
        report.collapses += collapses;
        report.flips += flips;
    }
    let mapped = make_tree(&mesh)?;
    let sampled = distance(&mesh, &source).max(distance(input, &mapped));
    report.sampled_error_mm = 1000.0 * sampled;
    report.output_triangles = mesh.triangles.len();
    report.feature_edges = features.len();
    // Formula geometry can differ from its finite-cell reference. Keep reporting
    // both surfaces' sampled distance and leave acceptance to the requested budget.
    if sampled > error {
        return Err(refused(
            format!(
                "even remeshing sampled {:.2} mm of error with {:.2} mm allowed",
                report.sampled_error_mm, settings.error_mm
            ),
            "increase the triangle target or reduce the edge-length budget",
        ));
    }
    corner_normals(&mut mesh, &features);
    Ok((mesh, report))
}

fn desired(mesh: &Mesh, g: &Graph, target: f32, error: f32, adaptive: bool) -> Vec<f32> {
    let mut result = vec![target; mesh.corners.len()];
    if !adaptive {
        return result;
    }
    for &[a, b] in g.edges.keys() {
        let [a, b] = [a as usize, b as usize];
        let sine = length(cross(g.normal[a], g.normal[b])).min(1.0);
        let d = length(sub(mesh.corners[a].place, mesh.corners[b].place)).max(1e-6);
        let radius = d / sine.max(0.001);
        let safe = (2.0 * error * radius).sqrt().clamp(0.16 * target, target);
        result[a] = result[a].min(safe);
        result[b] = result[b].min(safe);
    }
    result
}

fn split(
    mesh: &mut Mesh,
    g: &Graph,
    lengths: &[f32],
    features: &mut BTreeSet<Edge>,
    fixed: &BTreeSet<Edge>,
) -> usize {
    let mut cut = BTreeMap::new();
    for &[a, b] in g.edges.keys() {
        if fixed.contains(&[a, b]) {
            continue;
        }
        let [x, y] = [a, b].map(|i| mesh.corners[i as usize].place);
        if length(sub(y, x)) <= 1.33333 * lengths[a as usize].min(lengths[b as usize]) {
            continue;
        }
        let i = mesh.corners.len() as u32;
        mesh.corners.push(Corner {
            place: scale(add(x, y), 0.5),
            ..Corner::default()
        });
        cut.insert([a, b], i);
        if features.remove(&[a, b]) {
            features.extend([edge(a, i), edge(i, b)]);
        }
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
                let (i, k) = own
                    .iter()
                    .enumerate()
                    .find_map(|(i, f)| {
                        (0..3)
                            .find(|&j| f[j] == a && f[(j + 1) % 3] == b)
                            .map(|k| (i, k))
                    })
                    .expect("the original side remains until split");
                let opposite = own.swap_remove(i)[(k + 2) % 3];
                own.extend([[a, mid, opposite], [mid, b, opposite]]);
            }
        }
        triangles.extend(own);
    }
    mesh.triangles = triangles;
    mesh.parts[0].count = mesh.triangles.len() as u32;
    cut.len()
}

fn feature_vertices(features: &BTreeSet<Edge>, count: usize) -> Vec<usize> {
    let mut result = vec![0; count];
    for &[a, b] in features {
        result[a as usize] += 1;
        result[b as usize] += 1;
    }
    result
}

fn collapse(
    mesh: &mut Mesh,
    lengths: &[f32],
    features: &mut BTreeSet<Edge>,
    boundary: &[usize],
) -> usize {
    let g = graph(mesh);
    let vertices = feature_vertices(features, mesh.corners.len());
    let mut candidates: Vec<_> = g
        .edges
        .iter()
        .filter_map(|(&key, faces)| {
            let [a, b] = key.map(|i| i as usize);
            let limit = lengths.get(a).copied()?.min(*lengths.get(b)?);
            if faces.len() != 2 || limit <= 0.0 {
                return None;
            }
            let d = length(sub(mesh.corners[a].place, mesh.corners[b].place));
            (d < 0.79 * limit).then_some((d, key))
        })
        .collect();
    candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut changed = vec![false; mesh.corners.len()];
    let mut replace: Vec<_> = (0..mesh.corners.len() as u32).collect();
    let mut count = 0;
    for (_, key) in candidates {
        let [a, b] = key.map(|i| i as usize);
        if changed[a] || changed[b] || vertices[a] > 2 && vertices[b] > 2 {
            continue;
        }
        if vertices[a] != 0 && vertices[b] != 0 && !features.contains(&key) {
            continue;
        }
        let [keep, drop] = if vertices[b] > vertices[a] {
            [b, a]
        } else {
            [a, b]
        };
        if boundary.get(drop).is_some_and(|&n| n > 0) {
            continue;
        }
        if vertices[drop] != 0 {
            if vertices[drop] != 2 || !features.contains(&key) {
                continue;
            }
            let point = mesh.corners[drop].place;
            let directions: Vec<_> = g.around[drop]
                .iter()
                .filter(|&&other| features.contains(&edge(drop as u32, other)))
                .map(|&other| unit(sub(mesh.corners[other as usize].place, point)))
                .collect();
            // Re-sample a straight run, but keep the bends and branch points.
            let [a, b] = directions.as_slice() else {
                continue;
            };
            if dot(*a, *b) > -0.91 {
                continue;
            }
        }
        let shared = g.around[drop]
            .iter()
            .filter(|j| g.around[keep].binary_search(j).is_ok())
            .count();
        if shared != 2 {
            continue;
        } // manifold edge link condition
        let [p, q] = [keep, drop].map(|i| mesh.corners[i].place);
        let point = if vertices[keep] != 0 {
            p
        } else {
            scale(add(p, q), 0.5)
        };
        let can = g.incident[keep].iter().chain(&g.incident[drop]).all(|&f| {
            let face = mesh.triangles[f];
            if face.contains(&(keep as u32)) && face.contains(&(drop as u32)) {
                return true;
            }
            let vertices = face.map(|id| {
                if id as usize == keep || id as usize == drop {
                    point
                } else {
                    mesh.corners[id as usize].place
                }
            });
            holds(g.flat[f], vertices, 0.25)
        });
        if !can {
            continue;
        }
        replace[drop] = keep as u32;
        mesh.corners[keep].place = point;
        for &i in g.around[keep].iter().chain(&g.around[drop]) {
            changed[i as usize] = true;
        }
        changed[keep] = true;
        changed[drop] = true;
        count += 1;
    }
    if count > 0 {
        *features = std::mem::take(features)
            .into_iter()
            .filter_map(|[a, b]| {
                let [a, b] = [replace[a as usize], replace[b as usize]];
                (a != b).then_some(edge(a, b))
            })
            .collect();
    }
    mesh.triangles.retain_mut(|f| {
        *f = f.map(|i| replace[i as usize]);
        f[0] != f[1] && f[0] != f[2] && f[1] != f[2]
    });
    mesh.parts[0].count = mesh.triangles.len() as u32;
    count
}

fn holds(old: Vec3, [a, b, c]: [Vec3; 3], cosine: f32) -> bool {
    let new = cross(sub(b, a), sub(c, a));
    dot(new, new) > 1e-20 && dot(old, new) > cosine * length(old) * length(new)
}

fn corner_normals(mesh: &mut Mesh, features: &BTreeSet<Edge>) {
    let g = graph(mesh);
    let fixed = feature_vertices(features, mesh.corners.len());
    let mut groups = BTreeMap::<(u32, usize), u32>::new();
    let input = mesh.corners.clone();
    let mut own = Vec::new();
    for (i, t) in mesh.triangles.iter_mut().enumerate() {
        for id in t {
            let at = *id as usize;
            let smooth = fixed[at] == 0;
            let key = (*id, if smooth { usize::MAX } else { i });
            *id = *groups.entry(key).or_insert_with(|| {
                let n = if smooth {
                    g.normal[at]
                } else {
                    let axis = unit(g.flat[i]);
                    unit(
                        g.incident[at]
                            .iter()
                            .filter(|&&f| dot(unit(g.flat[f]), axis) > 0.88)
                            .fold([0.0; 3], |sum, &f| add(sum, g.flat[f])),
                    )
                };
                let idx = own.len() as u32;
                own.push(Corner {
                    normal: n,
                    ..input[at]
                });
                idx
            });
        }
    }
    mesh.corners = own;
}
