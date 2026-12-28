use rendom_core::math::{Vec3, add, cross, dot, sub};
use rendom_mesh::Mesh;
use serde::Serialize;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Serialize)]
pub struct Check {
    pub triangles: usize,
    pub size_m: Vec3,
    pub closed: bool,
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
    pub uv_outside_faces: usize,
    pub uv_overlap_pairs: usize,
    pub texels_per_metre: Option<f64>,
    pub atlas_size: u32,
    pub hard_edges: HardEdges,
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
    let boundary_edges = edges.values().filter(|e| e.faces.len() == 1).count();
    let non_manifold_edges = edges.values().filter(|e| e.faces.len() > 2).count();
    let turned_edges = edges
        .values()
        .filter(|e| e.faces.len() == 2 && e.winding != 0)
        .count();
    let vertices: HashSet<_> = edges.keys().flatten().copied().collect();
    let slots = vertices.iter().max().map_or(0, |&i| i as usize + 1);
    let (components, non_manifold_vertices) =
        components_and_pinches(&edges, mesh.triangles.len(), slots);
    let euler_characteristic =
        vertices.len() as isize - edges.len() as isize + mesh.triangles.len() as isize;
    let mut report = Check {
        triangles: mesh.triangles.len(),
        size_m: mesh.size(),
        closed: false,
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
        uv_outside_faces: 0,
        uv_overlap_pairs: 0,
        texels_per_metre: None,
        atlas_size: 0,
        hard_edges: HardEdges::default(),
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

fn orient(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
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
