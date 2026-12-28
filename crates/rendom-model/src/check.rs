use crate::part_conflicts::{FaceFight, face_fights};
use rendom_core::math::{Vec3, add, cross, dot, sub};
use rendom_mesh::Mesh;
use serde::Serialize;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Serialize)]
pub struct Check {
    pub triangles: usize,
    pub size_m: Vec3,
    pub closed: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub open_parts: Vec<String>,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
    pub non_manifold_vertices: usize,
    pub components: usize,
    pub euler_characteristic: isize,
    pub turned_edges: usize,
    pub turned_faces: usize,
    pub degenerate_faces: usize,
    pub slivers: usize,
    pub uv_faces: usize,
    pub uv_charts: usize,
    pub uv_outside_faces: usize,
    pub uv_overlap_pairs: usize,
    pub texels_per_metre: Option<f64>,
    pub atlas_size: u32,
    pub hard_edges: HardEdges,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub face_fights: Vec<FaceFight>,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub flat_fill_blocks: usize,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

#[derive(Default)]
pub(crate) struct Edge {
    pub faces: Vec<usize>,
    pub winding: i32,
    pub endpoints: [Vec3; 2],
}

pub(crate) fn topology(mesh: &Mesh) -> HashMap<[u32; 2], Edge> {
    let mut positions = HashMap::new();
    let weld: Vec<u32> = mesh
        .corners
        .iter()
        .map(|corner| {
            let next = positions.len() as u32;
            let key = corner.place.map(|v| if v == 0.0 { 0 } else { v.to_bits() });
            *positions.entry(key).or_insert(next)
        })
        .collect();
    let mut unique = vec![[0.0; 3]; positions.len()];
    for (corner, &vertex) in mesh.corners.iter().zip(&weld) {
        unique[vertex as usize] = corner.place;
    }
    let mut edges = HashMap::new();
    for (face, triangle) in mesh.triangles.iter().enumerate() {
        let [a, b, c] = triangle.map(|index| weld[index as usize]);
        for [start, end] in [[a, b], [b, c], [c, a]] {
            let edge: &mut Edge = edges.entry([start.min(end), start.max(end)]).or_default();
            edge.endpoints = [
                unique[start.min(end) as usize],
                unique[start.max(end) as usize],
            ];
            edge.faces.push(face);
            edge.winding += if start < end { 1 } else { -1 };
        }
    }
    edges
}

pub(crate) fn topology_range(mesh: &Mesh, first: usize, count: usize) -> HashMap<[u32; 2], Edge> {
    let end = (first + count).min(mesh.triangles.len());
    let mut positions = HashMap::new();
    let mut unique: Vec<Vec3> = Vec::new();
    let mut edges = HashMap::new();
    for (face, triangle) in mesh.triangles.iter().enumerate().take(end).skip(first) {
        let [a, b, c] = triangle.map(|index| {
            let p = mesh.corners[index as usize].place;
            let key = p.map(|v| if v == 0.0 { 0 } else { v.to_bits() });
            *positions.entry(key).or_insert_with(|| {
                let id = unique.len() as u32;
                unique.push(p);
                id
            })
        });
        for [start, end] in [[a, b], [b, c], [c, a]] {
            let edge: &mut Edge = edges.entry([start.min(end), start.max(end)]).or_default();
            edge.endpoints = [
                unique[start.min(end) as usize],
                unique[start.max(end) as usize],
            ];
            edge.faces.push(face);
            edge.winding += if start < end { 1 } else { -1 };
        }
    }
    edges
}

struct PartTopo {
    closed: bool,
    components: usize,
    euler_characteristic: isize,
}

fn check_part_topo(mesh: &Mesh, first: usize, count: usize) -> PartTopo {
    let end = (first + count).min(mesh.triangles.len());
    let nfaces = end.saturating_sub(first);
    let edges = topology_range(mesh, first, nfaces);
    let boundary_edges = edges.values().filter(|e| e.faces.len() == 1).count();
    let non_manifold_edges = edges.values().filter(|e| e.faces.len() > 2).count();
    let turned_edges = edges
        .values()
        .filter(|e| e.faces.len() == 2 && e.winding != 0)
        .count();
    let vertices: HashSet<_> = edges.keys().flatten().copied().collect();
    let slots = vertices.iter().max().map_or(0, |&i| i as usize + 1);
    let mut local_edges = HashMap::with_capacity(edges.len());
    for (&k, e) in &edges {
        local_edges.insert(
            k,
            Edge {
                faces: e.faces.iter().map(|&f| f - first).collect(),
                winding: e.winding,
                endpoints: e.endpoints,
            },
        );
    }
    let (components, non_manifold_vertices) = components_and_pinches(&local_edges, nfaces, slots);
    let euler_characteristic = vertices.len() as isize - edges.len() as isize + nfaces as isize;
    let mut degen = 0usize;
    for triangle in &mesh.triangles[first..end] {
        let [a, b, c] = triangle.map(|i| mesh.corners[i as usize]);
        let flat = cross(sub(b.place, a.place), sub(c.place, a.place));
        if dot(flat, flat) == 0.0 {
            degen += 1;
        }
    }
    let closed = nfaces > 0
        && boundary_edges == 0
        && non_manifold_edges == 0
        && non_manifold_vertices == 0
        && turned_edges == 0
        && degen == 0;
    PartTopo {
        closed,
        components,
        euler_characteristic,
    }
}

pub(crate) fn all_parts_closed(mesh: &Mesh) -> bool {
    if mesh.parts.len() <= 1 {
        return false;
    }
    let covered: usize = mesh.parts.iter().map(|p| p.count as usize).sum();
    if covered != mesh.triangles.len() {
        return false;
    }
    mesh.parts
        .iter()
        .all(|p| check_part_topo(mesh, p.first as usize, p.count as usize).closed)
}

fn root(nodes: &mut [usize], mut index: usize) -> usize {
    while nodes[index] != index {
        nodes[index] = nodes[nodes[index]];
        index = nodes[index];
    }
    index
}

fn components_and_pinches(
    edges: &HashMap<[u32; 2], Edge>,
    faces: usize,
    vertex_count: usize,
) -> (usize, usize) {
    let mut groups: Vec<_> = (0..faces).collect();
    let mut fans = vec![Vec::new(); vertex_count];
    for (&[a, b], edge) in edges {
        let start = root(&mut groups, edge.faces[0]);
        for &face in &edge.faces[1..] {
            let other = root(&mut groups, face);
            groups[other] = start;
        }
        if let [f, g] = edge.faces.as_slice() {
            fans[a as usize].push((*f, *g));
            fans[b as usize].push((*f, *g));
        }
    }
    let components = (0..faces).filter(|&i| groups[i] == i).count();
    let pinches = fans
        .iter()
        .filter(|fan| {
            if fan.is_empty() {
                return false;
            }
            let mut visited = HashSet::from([fan[0].0]);
            let mut remaining = fan.len();
            loop {
                let before = remaining;
                remaining = 0;
                for &(a, b) in *fan {
                    if visited.contains(&a) || visited.contains(&b) {
                        visited.extend([a, b]);
                    } else {
                        remaining += 1;
                    }
                }
                if remaining == 0 {
                    return false;
                }
                if remaining >= before {
                    return true;
                }
            }
        })
        .count();
    (components, pinches)
}

pub(crate) fn shape(mesh: &Mesh) -> Check {
    let edges = topology(mesh);
    let mut boundary_edges = edges.values().filter(|e| e.faces.len() == 1).count();
    let mut non_manifold_edges = edges.values().filter(|e| e.faces.len() > 2).count();
    let mut turned_edges = edges
        .values()
        .filter(|e| e.faces.len() == 2 && e.winding != 0)
        .count();
    let vertices: HashSet<_> = edges.keys().flatten().copied().collect();
    let slots = vertices.iter().max().map_or(0, |&i| i as usize + 1);
    let (mut components, mut non_manifold_vertices) =
        components_and_pinches(&edges, mesh.triangles.len(), slots);
    let mut euler_characteristic =
        vertices.len() as isize - edges.len() as isize + mesh.triangles.len() as isize;

    let mut open_parts = Vec::new();
    let covered: usize = mesh.parts.iter().map(|p| p.count as usize).sum();
    if mesh.parts.len() > 1 && covered == mesh.triangles.len() {
        let part_topos: Vec<PartTopo> = mesh
            .parts
            .iter()
            .map(|p| check_part_topo(mesh, p.first as usize, p.count as usize))
            .collect();
        if part_topos.iter().all(|pt| pt.closed) {
            boundary_edges = 0;
            non_manifold_edges = 0;
            non_manifold_vertices = 0;
            turned_edges = 0;
            components = part_topos.iter().map(|pt| pt.components).sum();
            euler_characteristic = part_topos.iter().map(|pt| pt.euler_characteristic).sum();
        } else {
            let global_closed = mesh.triangles.len() > 0
                && boundary_edges == 0
                && non_manifold_edges == 0
                && non_manifold_vertices == 0
                && turned_edges == 0;
            if !global_closed {
                for (p, pt) in mesh.parts.iter().zip(&part_topos) {
                    if !pt.closed {
                        open_parts.push(p.node.clone());
                    }
                }
            }
        }
    }

    let mut report = Check {
        triangles: mesh.triangles.len(),
        size_m: mesh.size(),
        closed: false,
        open_parts,
        boundary_edges,
        non_manifold_edges,
        non_manifold_vertices,
        components,
        euler_characteristic,
        turned_edges,
        turned_faces: 0,
        degenerate_faces: 0,
        slivers: 0,
        uv_faces: 0,
        uv_charts: 0,
        uv_outside_faces: 0,
        uv_overlap_pairs: 0,
        texels_per_metre: None,
        atlas_size: 0,
        hard_edges: HardEdges::default(),
        face_fights: Vec::new(),
        flat_fill_blocks: 0,
    };
    for triangle in &mesh.triangles {
        let [a, b, c] = triangle.map(|i| mesh.corners[i as usize]);
        let ab = sub(b.place, a.place);
        let bc = sub(c.place, b.place);
        let ac = sub(c.place, a.place);
        let flat = cross(ab, ac);
        let area = dot(flat, flat).sqrt();
        let longest_squared = dot(ab, ab).max(dot(ac, ac)).max(dot(bc, bc));
        if area == 0.0 {
            report.degenerate_faces += 1;
        } else if area < 0.01 * longest_squared {
            report.slivers += 1;
        }
        if dot(flat, add(a.normal, add(b.normal, c.normal))) < 0.0 {
            report.turned_faces += 1;
        }
    }
    report.closed = report.triangles > 0
        && boundary_edges == 0
        && non_manifold_edges == 0
        && non_manifold_vertices == 0
        && turned_edges == 0
        && report.degenerate_faces == 0;
    report
}

#[derive(Debug, Default, Serialize)]
pub struct HardEdges {
    pub hard_m: f32,
    pub razor_m: f32,
    pub razor_percent: f32,
    pub worst: Vec<RazorPlace>,
}

#[derive(Debug, Serialize)]
pub struct RazorPlace {
    pub at_m: Vec3,
    pub length_m: f32,
    pub turn_degrees: f32,
}

impl HardEdges {
    pub fn warning(&self) -> Option<String> {
        (self.razor_m > 0.0).then(|| {
            format!(
                "{:.3} m of razor edges ({:.0}% of hard edges). Inspect them under grazing light.",
                self.razor_m, self.razor_percent
            )
        })
    }
}

pub fn hard_edges(mesh: &Mesh) -> HardEdges {
    if all_parts_closed(mesh) {
        let mut combined = HardEdges::default();
        let mut worst: Vec<RazorPlace> = Vec::new();
        for p in &mesh.parts {
            let sub_rep = edge_report(
                mesh,
                &topology_range(mesh, p.first as usize, p.count as usize),
            );
            combined.hard_m += sub_rep.hard_m;
            combined.razor_m += sub_rep.razor_m;
            worst.extend(sub_rep.worst);
        }
        combined.razor_percent = 100.0 * combined.razor_m / combined.hard_m.max(f32::MIN_POSITIVE);
        worst.sort_unstable_by(|a, b| b.length_m.total_cmp(&a.length_m));
        combined.worst = worst.into_iter().take(5).collect();
        return combined;
    }
    edge_report(mesh, &topology(mesh))
}

fn edge_report(mesh: &Mesh, edges: &HashMap<[u32; 2], Edge>) -> HardEdges {
    let normals: Vec<_> = mesh
        .triangles
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| mesh.corners[i as usize].place);
            let n = cross(sub(b, a), sub(c, a));
            let length = dot(n, n).sqrt();
            if length == 0.0 {
                [0.0; 3]
            } else {
                n.map(|v| v / length)
            }
        })
        .collect();
    let mut report = HardEdges::default();
    let mut razor_edges = Vec::new();
    for (&key, edge) in edges {
        let [a, b] = edge.faces.as_slice() else {
            continue;
        };
        let cosine = dot(normals[*a], normals[*b]).clamp(-1.0, 1.0);
        if cosine > 0.81915206 {
            continue;
        } // 35 degrees
        let delta = sub(edge.endpoints[1], edge.endpoints[0]);
        let length_m = dot(delta, delta).sqrt();
        report.hard_m += length_m;
        // A one-segment 45-degree chamfer on a right angle has two 45-degree transitions.
        if cosine < 0.57357645 {
            // 55 degrees
            report.razor_m += length_m;
            razor_edges.push((
                key,
                RazorPlace {
                    length_m,
                    at_m: add(edge.endpoints[0], edge.endpoints[1]).map(|v| v * 0.5),
                    turn_degrees: cosine.acos().to_degrees(),
                },
            ));
        }
    }
    report.razor_percent = 100.0 * report.razor_m / report.hard_m.max(f32::MIN_POSITIVE);
    razor_edges.sort_unstable_by(|a, b| b.1.length_m.total_cmp(&a.1.length_m).then(a.0.cmp(&b.0)));
    report.worst = razor_edges
        .into_iter()
        .take(5)
        .map(|(_, edge)| edge)
        .collect();
    report
}

pub fn check(mesh: &Mesh, atlas_size: u32) -> Check {
    let mut report = shape(mesh);
    report.atlas_size = atlas_size;
    report.hard_edges = hard_edges(mesh);
    report.face_fights = face_fights(mesh);
    report.flat_fill_blocks = detect_flat_fill_blocks(mesh);
    let mut surface_area = 0.0;
    let mut uv_area = 0.0;
    let mut bounds = Vec::new();
    for triangle in &mesh.triangles {
        let [a, b, c] = triangle.map(|i| mesh.corners[i as usize]);
        let uv = [a.uv, b.uv, c.uv].map(|p| p.map(f64::from));
        let area = orient(uv[0], uv[1], uv[2]).abs();
        if area == 0.0 {
            continue;
        }
        let flat = cross(sub(b.place, a.place), sub(c.place, a.place));
        surface_area += f64::from(dot(flat, flat).sqrt());
        uv_area += area;
        let (low, high) = uv.iter().fold(
            ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]),
            |(lo, hi), p| {
                (
                    [lo[0].min(p[0]), lo[1].min(p[1])],
                    [hi[0].max(p[0]), hi[1].max(p[1])],
                )
            },
        );
        if low.iter().any(|&v| v < 0.0) || high.iter().any(|&v| v > 1.0) {
            report.uv_outside_faces += 1;
        }
        bounds.push((low, high, uv));
    }
    report.uv_faces = bounds.len();
    report.uv_charts = count_uv_charts(mesh);
    report.texels_per_metre =
        (surface_area > 0.0).then(|| (uv_area / surface_area).sqrt() * f64::from(atlas_size));
    bounds.sort_unstable_by(|a, b| a.0[0].total_cmp(&b.0[0]));
    for (i, (low, high, uv)) in bounds.iter().enumerate() {
        for (other_low, other_high, other_uv) in &bounds[i + 1..] {
            if other_low[0] >= high[0] {
                break;
            }
            if other_low[1] < high[1] && other_high[1] > low[1] && overlap(*uv, *other_uv) {
                report.uv_overlap_pairs += 1;
            }
        }
    }
    report
}

/// Return ONE triangle index per overlapping 2D UV pair (preferring the smaller-UV
/// or folded face) so `unwrap` detaches the minimum set of faces without doubling charts.
pub(crate) fn overlapping_uv_faces(mesh: &Mesh) -> Vec<usize> {
    let mut bounds = Vec::with_capacity(mesh.triangles.len());
    for (fi, triangle) in mesh.triangles.iter().enumerate() {
        let uv = triangle.map(|i| mesh.corners[i as usize].uv.map(f64::from));
        let area = orient(uv[0], uv[1], uv[2]);
        if area.abs() == 0.0 {
            continue;
        }
        let (low, high) = uv.iter().fold(
            ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]),
            |(lo, hi), p| {
                (
                    [lo[0].min(p[0]), lo[1].min(p[1])],
                    [hi[0].max(p[0]), hi[1].max(p[1])],
                )
            },
        );
        bounds.push((low, high, uv, area.abs(), fi));
    }
    bounds.sort_unstable_by(|a, b| a.0[0].total_cmp(&b.0[0]));
    let mut flagged = HashSet::new();
    for (i, (low, high, uv, area_i, fi)) in bounds.iter().enumerate() {
        for (other_low, other_high, other_uv, area_j, fj) in &bounds[i + 1..] {
            if other_low[0] >= high[0] {
                break;
            }
            if other_low[1] < high[1] && other_high[1] > low[1] && overlap(*uv, *other_uv) {
                if flagged.contains(fi) || flagged.contains(fj) {
                    continue;
                }
                if area_i <= area_j {
                    flagged.insert(*fi);
                } else {
                    flagged.insert(*fj);
                }
            }
        }
    }
    let mut out: Vec<usize> = flagged.into_iter().collect();
    out.sort_unstable();
    out
}

/// Report comparing position-welded open boundary edges of a candidate mesh
/// against its source mesh so `model check --against` fails when a step tears holes.
#[derive(Debug, Clone, Serialize)]
pub struct OpenedEdges {
    pub source_open_edges: usize,
    pub candidate_open_edges: usize,
    pub opened_count: usize,
    pub places_m: Vec<[f32; 3]>,
}

fn position_welded_open_edges(mesh: &Mesh) -> (usize, Vec<[f32; 3]>) {
    let mut vmap: HashMap<[i64; 3], u32> = HashMap::with_capacity(mesh.corners.len());
    let mut welded_pos: Vec<[f32; 3]> = Vec::new();
    let mut vid: Vec<u32> = Vec::with_capacity(mesh.corners.len());
    for c in &mesh.corners {
        let key = c.place.map(|v| (f64::from(v) * 100_000.0).round() as i64);
        let id = *vmap.entry(key).or_insert_with(|| {
            let next = welded_pos.len() as u32;
            welded_pos.push(c.place);
            next
        });
        vid.push(id);
    }
    let mut counts: HashMap<[u32; 2], usize> = HashMap::new();
    for tri in &mesh.triangles {
        let [a, b, c] = tri.map(|i| vid[i as usize]);
        if a == b || b == c || c == a {
            continue;
        }
        for [u, v] in [[a, b], [b, c], [c, a]] {
            *counts.entry([u.min(v), u.max(v)]).or_insert(0) += 1;
        }
    }
    let mut open_places = Vec::new();
    let mut open_count = 0usize;
    for ([u, v], cnt) in counts {
        if cnt == 1 {
            open_count += 1;
            let pa = welded_pos[u as usize];
            let pb = welded_pos[v as usize];
            open_places.push([
                0.5 * (pa[0] + pb[0]),
                0.5 * (pa[1] + pb[1]),
                0.5 * (pa[2] + pb[2]),
            ]);
        }
    }
    open_places.sort_by(|a, b| {
        a[0].total_cmp(&b[0])
            .then(a[1].total_cmp(&b[1]))
            .then(a[2].total_cmp(&b[2]))
    });
    open_places.truncate(5);
    (open_count, open_places)
}

/// Compare position-welded open edges between `source` and `candidate`.
/// `opened_count > 0` indicates the candidate tore open boundary edges not present in `source`.
pub fn check_opened_edges(source: &Mesh, candidate: &Mesh) -> OpenedEdges {
    let (source_open_edges, _) = position_welded_open_edges(source);
    let (candidate_open_edges, places_m) = position_welded_open_edges(candidate);
    let opened_count = candidate_open_edges.saturating_sub(source_open_edges);
    OpenedEdges {
        source_open_edges,
        candidate_open_edges,
        opened_count,
        places_m: if opened_count > 0 { places_m } else { Vec::new() },
    }
}

fn orient(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}

/// Count connected UV islands (triangles sharing an edge in UV space).
fn count_uv_charts(mesh: &Mesh) -> usize {
    let mut uv_map: HashMap<[u32; 2], u32> = HashMap::new();
    let mut valid_faces = Vec::new();
    let mut edge_faces: HashMap<[u32; 2], Vec<usize>> = HashMap::new();
    for (fi, tri) in mesh.triangles.iter().enumerate() {
        let uv = tri.map(|i| mesh.corners[i as usize].uv.map(f64::from));
        if orient(uv[0], uv[1], uv[2]).abs() == 0.0 {
            continue;
        }
        let local_id = valid_faces.len();
        valid_faces.push(fi);
        let vid = tri.map(|i| {
            let p = mesh.corners[i as usize].uv;
            // Quantize to 1e-5 UV units so welded chart edges always match.
            let key = [
                (p[0] * 100_000.0).round() as i32 as u32,
                (p[1] * 100_000.0).round() as i32 as u32,
            ];
            let next = uv_map.len() as u32;
            *uv_map.entry(key).or_insert(next)
        });
        for [a, b] in [[vid[0], vid[1]], [vid[1], vid[2]], [vid[2], vid[0]]] {
            edge_faces
                .entry([a.min(b), a.max(b)])
                .or_default()
                .push(local_id);
        }
    }
    let n = valid_faces.len();
    if n == 0 {
        return 0;
    }
    let mut parent: Vec<usize> = (0..n).collect();
    for faces in edge_faces.values() {
        if faces.len() >= 2 {
            let r0 = root(&mut parent, faces[0]);
            for &f in &faces[1..] {
                let rf = root(&mut parent, f);
                parent[rf] = r0;
            }
        }
    }
    (0..n).filter(|&i| root(&mut parent, i) == i).count()
}

fn overlap(a: [[f64; 2]; 3], b: [[f64; 2]; 3]) -> bool {
    // Triangle separating axes. Shared edges and corners have no overlap area.
    let separated = |p: [[f64; 2]; 3], q: [[f64; 2]; 3]| {
        let side = orient(p[0], p[1], p[2]).signum();
        (0..3).any(|i| {
            q.iter()
                .all(|&point| orient(p[i], p[(i + 1) % 3], point) * side <= 0.0)
        })
    };
    !separated(a, b) && !separated(b, a)
}

/// Detect unintended flat-fill / background patches (32x32 opaque blocks with near-zero luminance
/// variance) inside textured colour maps that otherwise contain real surface detail.
pub fn detect_flat_fill_blocks(mesh: &Mesh) -> usize {
    let mut bad = 0usize;
    let mut seen = HashSet::new();
    for mat in &mesh.materials {
        let Some(paint) = mat.colour_picture else {
            continue;
        };
        if !seen.insert(paint.picture) {
            continue;
        }
        let Some(pic) = mesh.pictures.get(paint.picture as usize) else {
            continue;
        };
        let [w, h] = pic.size;
        if w < 64 || h < 64 || pic.pixels.len() < (w as usize) * (h as usize) * 4 {
            continue;
        }
        let (w, h) = (w as usize, h as usize);
        // Compute overall opaque luminance std-dev; skip intentionally uniform/solid colour maps.
        let (mut sum, mut sum2, mut count) = (0.0f64, 0.0f64, 0usize);
        for px in pic.pixels.chunks_exact(4) {
            if px[3] < 245 {
                continue;
            }
            let lum = 0.299 * f64::from(px[0]) + 0.587 * f64::from(px[1]) + 0.114 * f64::from(px[2]);
            sum += lum;
            sum2 += lum * lum;
            count += 1;
        }
        if count < 1024 {
            continue;
        }
        let mean = sum / count as f64;
        let global_std = (sum2 / count as f64 - mean * mean).max(0.0).sqrt();
        if global_std < 12.0 {
            continue;
        }
        // Check each full opaque 32x32 tile inside the colour map for leaked plain fill.
        let step = 32usize;
        for by in (0..h.saturating_sub(step - 1)).step_by(step) {
            for bx in (0..w.saturating_sub(step - 1)).step_by(step) {
                let (mut bs, mut bs2, mut bc) = (0.0f64, 0.0f64, 0usize);
                for y in by..by + step {
                    let row = y * w;
                    for x in bx..bx + step {
                        let i = (row + x) * 4;
                        if pic.pixels[i + 3] < 250 {
                            bc = 0;
                            break;
                        }
                        let lum = 0.299 * f64::from(pic.pixels[i])
                            + 0.587 * f64::from(pic.pixels[i + 1])
                            + 0.114 * f64::from(pic.pixels[i + 2]);
                        bs += lum;
                        bs2 += lum * lum;
                        bc += 1;
                    }
                    if bc == 0 {
                        break;
                    }
                }
                if bc == step * step {
                    let bm = bs / bc as f64;
                    let bstd = (bs2 / bc as f64 - bm * bm).max(0.0).sqrt();
                    if bstd < 2.2 {
                        bad += 1;
                    }
                }
            }
        }
    }
    bad
}
