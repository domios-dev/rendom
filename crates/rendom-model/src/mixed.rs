use crate::check::{shape, topology};
use crate::light::{Light, Limit, light};
use crate::planar::{distance, make_tree};
use crate::refused;
use rendom_core::Error;
use rendom_core::math::{Vec3, add, cross, dot, normalize, scale, sub};
use rendom_mesh::Mesh;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

const NONE: usize = usize::MAX;

#[derive(Serialize)]
pub struct Mixed {
    pub structured: bool,
    pub flat_regions: usize,
    pub bevel_strips: usize,
    pub corner_patches: usize,
    pub border_curves: usize,
    pub fitted_regions: usize,
    pub region_rejection: Option<String>,
    pub flat_triangles_removed: usize,
    pub shared_border_vertices_removed: usize,
    pub sampled_error_mm: f32,
    pub angle_flips: usize,
    pub reduction: Light,
}

pub(crate) struct Region {
    pub(crate) faces: Vec<usize>,
    pub(crate) axis: Vec3,
    pub(crate) flat: bool,
}

pub fn mixed(input: &Mesh, mm: f32) -> Result<(Mesh, Mixed), Error> {
    if !mm.is_finite() || mm <= 0.0 {
        return Err(refused(
            "mixed reduction needs a positive error",
            "pass --mixed --error MM",
        ));
    }
    let structured_note = match crate::structured::remesh_structured(input, mm)? {
        crate::structured::StructuredOutcome::Done(mesh, report) => {
            let before = shape(input);
            let after = shape(&mesh);
            let removed = input.triangles.len().saturating_sub(mesh.triangles.len());
            return Ok((
                mesh,
                Mixed {
                    structured: true,
                    flat_regions: report.flat_regions,
                    bevel_strips: report.bevel_strips,
                    corner_patches: report.corner_patches,
                    border_curves: report.border_curves,
                    fitted_regions: report.flat_regions,
                    region_rejection: None,
                    flat_triangles_removed: removed,
                    shared_border_vertices_removed: 0,
                    sampled_error_mm: report.sampled_error_mm,
                    angle_flips: 0,
                    reduction: Light {
                        input_triangles: before.triangles,
                        output_triangles: after.triangles,
                        requested_triangles: None,
                        requested_error_mm: Some(mm),
                        meshopt_error_mm: report.sampled_error_mm,
                        protected_corners: 0,
                        input_slivers: before.slivers,
                        output_slivers: after.slivers,
                        output_turned_faces: after.turned_faces,
                        retained_for_topology: false,
                        attempts_rejected: Vec::new(),
                    },
                },
            ));
        }
        crate::structured::StructuredOutcome::Skipped(why) => Some(why),
    };
    let tolerance = 0.001 * mm;
    let (canonical, region, patches) = fitted_patches(input, tolerance);
    let mut candidate = input.clone();
    candidate.triangles.clear();
    let fitted_regions = patches
        .iter()
        .filter(|r| r.flat && r.faces.len() >= 6)
        .count();
    let retopologize = input.pictures.is_empty()
        && input.patterns.is_empty()
        && input.corners.iter().all(|c| c.colour == [1.0; 4]);
    let mut borders = BTreeSet::new();
    let mut cooked = vec![None; patches.len()];
    if retopologize {
        let edges = topology(input);
        borders = shared_border(input, &canonical, &region, &patches, tolerance * 0.18);
        for pass in 0..4 {
            cooked.fill(None);
            let mut used = BTreeSet::new();
            let mut failed = BTreeSet::new();
            for (id, patch) in patches
                .iter()
                .enumerate()
                .filter(|(_, r)| r.flat && r.faces.len() >= 6)
            {
                let allowed = |key| {
                    !used.contains(&key)
                        && !edges
                            .get(&key)
                            .is_some_and(|edge| edge.faces.iter().any(|&face| region[face] != id))
                };
                if let Some(triangles) = triangulate(input, &canonical, patch, &borders, &allowed) {
                    let inside = internal_edges(&triangles, &canonical);
                    used.extend(inside);
                    cooked[id] = Some(triangles);
                } else {
                    failed.extend(
                        patch
                            .faces
                            .iter()
                            .flat_map(|&f| input.triangles[f])
                            .map(|v| canonical[v as usize])
                            .filter(|v| borders.contains(v)),
                    );
                }
            }
            if failed.is_empty() {
                break;
            }
            if pass == 2 {
                borders.clear();
            } else {
                borders.retain(|v| !failed.contains(v));
            }
        }
    }
    let rewritten = cooked.iter().flatten().count();
    let mut written = vec![false; patches.len()];
    for part in &mut candidate.parts {
        let start = part.first as usize;
        let before = candidate.triangles.len();
        part.first = before as u32;
        for face in start..start + part.count as usize {
            let id = region[face];
            if let Some(triangles) = &cooked[id] {
                if !written[id] {
                    candidate.triangles.extend(triangles);
                    written[id] = true;
                }
            } else {
                candidate.triangles.push(input.triangles[face]);
            }
        }
        part.count = (candidate.triangles.len() - before) as u32;
    }
    let old = shape(input);
    let revised = shape(&candidate);
    let topology_ok = revised.components == old.components
        && revised.euler_characteristic == old.euler_characteristic
        && revised.boundary_edges == old.boundary_edges
        && revised.non_manifold_edges <= old.non_manifold_edges
        && revised.turned_edges <= old.turned_edges
        && revised.degenerate_faces <= old.degenerate_faces
        && revised.non_manifold_vertices <= old.non_manifold_vertices;
    let (source, regions, removed) = if topology_ok {
        (
            &candidate,
            rewritten,
            input
                .triangles
                .len()
                .saturating_sub(candidate.triangles.len()),
        )
    } else {
        (input, 0, 0)
    };
    let tree = make_tree(input)?;
    let mut last = None;
    for fraction in [0.6, 0.25, 0.08] {
        let (mut mesh, reduction) = light(source, Limit::Millimetres(mm * fraction))?;
        let angle_flips = if retopologize && mesh.parts.len() == 1 {
            crate::relax::flip(&mut mesh, 4)
        } else {
            0
        };
        let other = make_tree(&mesh)?;
        let sampled = distance(&mesh, &tree).max(distance(input, &other));
        if sampled <= tolerance {
            return Ok((
                mesh,
                Mixed {
                    structured: false,
                    flat_regions: regions,
                    bevel_strips: 0,
                    corner_patches: 0,
                    border_curves: 0,
                    fitted_regions,
                    region_rejection: (!topology_ok)
                        .then(|| {
                            format!(
                                "retriangulation changed topology ({} pinched vertices, {} non-manifold edges, Euler {}); structured: {}",
                                revised.non_manifold_vertices,
                                revised.non_manifold_edges,
                                revised.euler_characteristic,
                                structured_note.as_deref().unwrap_or("none"),
                            )
                        })
                        .or(structured_note.clone()),
                    flat_triangles_removed: removed,
                shared_border_vertices_removed: if topology_ok {borders.len()} else {0},
                    sampled_error_mm: sampled * 1000.0,
                angle_flips,
                    reduction,
                },
            ));
        }
        last = Some(sampled);
    }
    Err(refused(
        format!(
            "mixed reduction sampled {:.2} mm of error against {mm} mm requested",
            last.unwrap_or(0.0) * 1000.0
        ),
        "try a higher error budget or conventional model light",
    ))
}

pub(crate) fn fitted_patches(input: &Mesh, tolerance: f32) -> (Vec<u32>, Vec<usize>, Vec<Region>) {
    let mut weld = HashMap::new();
    let canonical: Vec<u32> = input
        .corners
        .iter()
        .map(|p| {
            let i = weld.len() as u32;
            *weld
                .entry(p.place.map(|v| if v == 0.0 { 0 } else { v.to_bits() }))
                .or_insert(i)
        })
        .collect();
    let mut region = vec![NONE; input.triangles.len()];
    let mut neighbours = vec![Vec::new(); input.triangles.len()];
    let mut part_of = vec![0; input.triangles.len()];
    for (i, p) in input.parts.iter().enumerate() {
        let first = p.first as usize;
        part_of[first..first + p.count as usize].fill(i);
    }
    for edge in topology(input).values() {
        if let [a, b] = edge.faces.as_slice()
            && edge.winding == 0
            && part_of[*a] == part_of[*b]
        {
            neighbours[*a].push(*b);
            neighbours[*b].push(*a);
        }
    }
    for n in &mut neighbours {
        n.sort_unstable();
    }
    let faces: Vec<_> = input
        .triangles
        .iter()
        .map(|t| t.map(|i| input.corners[i as usize]))
        .collect();
    let flat: Vec<_> = faces
        .iter()
        .map(|f| {
            let [a, b, c] = f.map(|p| p.place);
            let n = cross(sub(b, a), sub(c, a));
            let area = dot(n, n).sqrt();
            let normal = if area > 0.0 {
                scale(n, 1.0 / area)
            } else {
                [0.0; 3]
            };
            let smooth = add(f[0].normal, add(f[1].normal, f[2].normal));
            let direction = if dot(smooth, smooth) > 0.0 && dot(normal, smooth) > 0.0 {
                normalize(smooth)
            } else {
                normal
            };
            (direction, area)
        })
        .collect();
    let mut large: Vec<_> = (0..faces.len()).collect();
    large.sort_unstable_by(|&a, &b| flat[b].1.total_cmp(&flat[a].1).then(a.cmp(&b)));
    // Find dominant directions across the source before fitting local offsets.
    // The global average suppresses short-wave normal noise on a large plane.
    let mut directions: Vec<(Vec3, f32)> = Vec::new();
    for &face in &large {
        let (axis, area) = flat[face];
        if area == 0.0 {
            continue;
        }
        let best = directions
            .iter()
            .enumerate()
            .map(|(i, (sum, _))| (i, dot(axis, normalize(*sum))))
            .filter(|&(_, cosine)| cosine > 0.9988)
            .max_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((i, _)) = best {
            directions[i].0 = add(directions[i].0, scale(axis, area));
            directions[i].1 += area;
        } else if directions.len() < 128 {
            directions.push((scale(axis, area), area));
        }
    }
    let area: f32 = flat.iter().map(|(_, a)| a).sum();
    let modes: Vec<_> = directions
        .into_iter()
        .filter(|(_, support)| *support >= area * 0.001)
        .map(|(n, _)| {
            let axis = normalize(n);
            let aligned = (0..3).find(|&i| axis[i].abs() > 0.9998);
            aligned.map_or(axis, |i| {
                std::array::from_fn(|j| if i == j { axis[i].signum() } else { 0.0 })
            })
        })
        .collect();

    // Vote for offsets separately from orientation. A bowed or noisy flank can
    // have many similar local normals yet no consistently supported plane.
    let centres: Vec<_> = faces
        .iter()
        .map(|c| scale(add(c[0].place, add(c[1].place, c[2].place)), 1.0 / 3.0))
        .collect();
    let mut planes: Vec<(Vec3, f32, f32)> = Vec::new();
    for axis in modes {
        let mut offsets: Vec<_> = flat
            .iter()
            .enumerate()
            .filter(|(_, (n, _))| dot(*n, axis) > 0.994)
            .map(|(i, (_, support))| (dot(axis, centres[i]), *support))
            .collect();
        offsets.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut first = 0;
        while first < offsets.len() {
            let end = first
                + offsets[first..]
                    .partition_point(|&(d, _)| d <= offsets[first].0 + 0.6 * tolerance);
            let samples = &offsets[first..end];
            let support = samples.iter().map(|&(_, a)| a).sum::<f32>();
            if support >= area * 0.0007 {
                let offset = samples.iter().map(|&(d, a)| d * a).sum::<f32>() / support;
                planes.push((axis, offset, support));
            }
            first = end;
        }
    }

    let class: Vec<_> = faces
        .iter()
        .enumerate()
        .map(|(i, face)| {
            planes
                .iter()
                .enumerate()
                .filter_map(|(j, &(axis, offset, support))| {
                    let facing = dot(axis, flat[i].0);
                    let d = face
                        .iter()
                        .map(|p| (dot(axis, p.place) - offset).abs())
                        .fold(0.0, f32::max);
                    (facing > 0.976 && d <= 0.38 * tolerance).then_some((
                        j,
                        d / tolerance + 9.0 * (1.0 - facing) - 0.02 * (support / area).sqrt(),
                    ))
                })
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(j, _)| j)
        })
        .collect();
    let mut patches = Vec::new();
    for seed in large {
        if region[seed] != NONE {
            continue;
        }
        let kind = class[seed];
        let axis = kind.map_or(flat[seed].0, |i| planes[i].0);
        let id = patches.len();
        let mut queue = VecDeque::from([seed]);
        let mut patch = Vec::new();
        region[seed] = id;
        while let Some(face) = queue.pop_front() {
            patch.push(face);
            for &next in &neighbours[face] {
                if region[next] == NONE
                    && class[next] == kind
                    && (kind.is_some() || dot(flat[face].0, flat[next].0) > 0.985)
                {
                    region[next] = id;
                    queue.push_back(next);
                }
            }
        }
        let support = patch.iter().map(|&i| flat[i].1).sum::<f32>();
        patches.push(Region {
            faces: patch,
            axis,
            flat: kind.is_some() && support >= area * 0.0005,
        });
    }
    (canonical, region, patches)
}

fn patch_euler(triangles: impl Iterator<Item = [u32; 3]>, canonical: &[u32]) -> isize {
    let mut vertices = BTreeSet::new();
    let mut edges = BTreeSet::new();
    let mut count = 0_isize;
    for face in triangles {
        let t = face.map(|i| canonical[i as usize]);
        vertices.extend(t);
        edges.extend((0..3).map(|i| {
            let [a, b] = [t[i], t[(i + 1) % 3]];
            [a.min(b), a.max(b)]
        }));
        count += 1;
    }
    vertices.len() as isize - edges.len() as isize + count
}

fn internal_edges(triangles: &[[u32; 3]], canonical: &[u32]) -> BTreeSet<[u32; 2]> {
    let mut once = BTreeSet::new();
    let mut twice = BTreeSet::new();
    for &triangle in triangles {
        let t = triangle.map(|i| canonical[i as usize]);
        for i in 0..3 {
            let [a, b] = [t[i], t[(i + 1) % 3]];
            let edge = [a.min(b), a.max(b)];
            if !once.insert(edge) {
                twice.insert(edge);
            }
        }
    }
    twice
}

fn boundary(
    triangles: impl Iterator<Item = [u32; 3]>,
    canonical: &[u32],
) -> Option<BTreeMap<[u32; 2], [u32; 2]>> {
    let mut edges = BTreeMap::<[u32; 2], [u32; 2]>::new();
    let mut paired = BTreeSet::new();
    for t in triangles {
        for i in 0..3 {
            let [a, b] = [t[i], t[(i + 1) % 3]];
            let [x, y] = [canonical[a as usize], canonical[b as usize]];
            if x == y {
                return None;
            }
            let key = [x.min(y), x.max(y)];
            if paired.contains(&key) {
                return None;
            }
            match edges.remove(&key) {
                Some([from, to])
                    if canonical[from as usize] == y && canonical[to as usize] == x =>
                {
                    paired.insert(key);
                }
                Some(_) => return None,
                None => {
                    edges.insert([x.min(y), x.max(y)], [a, b]);
                }
            }
        }
    }
    Some(edges)
}

// Simplify each common border once. Only vertices incident to this pair of
// fitted regions can disappear. Junctions also anchor the ends of the curves.
fn shared_border(
    mesh: &Mesh,
    canonical: &[u32],
    region: &[usize],
    patches: &[Region],
    tolerance: f32,
) -> BTreeSet<u32> {
    let count = canonical
        .iter()
        .copied()
        .max()
        .map_or(0, |i| i as usize + 1);
    let mut positions = vec![[0.0; 3]; count];
    let mut incident = vec![BTreeSet::new(); count];
    for (&id, corner) in canonical.iter().zip(&mesh.corners) {
        positions[id as usize] = corner.place;
    }
    for (f, t) in mesh.triangles.iter().enumerate() {
        for &i in t {
            incident[canonical[i as usize] as usize].insert(region[f]);
        }
    }
    let edges = topology(mesh);
    let mut curves = BTreeMap::<[usize; 2], BTreeMap<u32, Vec<u32>>>::new();
    for (&[a, b], edge) in &edges {
        let [f, g] = edge.faces.as_slice() else {
            continue;
        };
        let [p, q] = [region[*f], region[*g]];
        if p == q || !patches[p].flat || !patches[q].flat {
            continue;
        }
        let curve = curves.entry([p.min(q), p.max(q)]).or_default();
        curve.entry(a).or_default().push(b);
        curve.entry(b).or_default().push(a);
    }
    let mut removed = BTreeSet::new();
    for curve in curves.values_mut() {
        let mut links = BTreeSet::new();
        for (&a, neighbours) in curve.iter_mut() {
            neighbours.sort_unstable();
            links.extend(neighbours.iter().map(|&b| [a.min(b), a.max(b)]));
        }
        let junction = |i: u32| curve[&i].len() != 2 || incident[i as usize].len() != 2;
        let starts: Vec<_> = curve.keys().copied().filter(|&i| junction(i)).collect();
        for start in starts {
            for &next in &curve[&start] {
                if !links.remove(&[start.min(next), start.max(next)]) {
                    continue;
                }
                let mut path = vec![start, next];
                let (mut prev, mut at) = (start, next);
                while !junction(at) {
                    let ahead = *curve[&at]
                        .iter()
                        .find(|&&i| i != prev)
                        .expect("two distinct neighbours");
                    if !links.remove(&[at.min(ahead), at.max(ahead)]) {
                        break;
                    }
                    path.push(ahead);
                    (prev, at) = (at, ahead);
                }
                let mut work = vec![(0, path.len() - 1)];
                while let Some((a, b)) = work.pop() {
                    if b - a <= 1 {
                        continue;
                    }
                    let first = positions[path[a] as usize];
                    let delta = sub(positions[path[b] as usize], first);
                    let length = dot(delta, delta);
                    if length == 0.0 {
                        continue;
                    }
                    let (i, error) = (a + 1..b)
                        .map(|i| {
                            let shift = sub(positions[path[i] as usize], first);
                            let off = sub(
                                shift,
                                scale(delta, (dot(delta, shift) / length).clamp(0.0, 1.0)),
                            );
                            (i, dot(off, off))
                        })
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                        .expect("non-empty segment");
                    if error <= tolerance * tolerance {
                        removed.extend(path[a + 1..b].iter().copied());
                    } else {
                        work.extend([(a, i), (i, b)]);
                    }
                }
            }
        }
    }
    removed
}

pub(crate) fn triangulate(
    input: &Mesh,
    canonical: &[u32],
    region: &Region,
    removed: &BTreeSet<u32>,
    allowed: &impl Fn([u32; 2]) -> bool,
) -> Option<Vec<[u32; 3]>> {
    let edges = boundary(
        region.faces.iter().map(|&face| input.triangles[face]),
        canonical,
    )?;
    let mut link = BTreeMap::new();
    for &[a, b] in edges.values() {
        if link.insert(canonical[a as usize], [a, b]).is_some() {
            return None;
        }
    }
    let aim = region.axis;
    let right = normalize(cross(
        if aim[2].abs() < 0.8 {
            [0.0, 0.0, 1.0]
        } else {
            [1.0, 0.0, 0.0]
        },
        aim,
    ));
    let up = cross(aim, right);
    let project = |i: u32| {
        let p = input.corners[i as usize].place;
        [f64::from(dot(p, right)), f64::from(dot(p, up))]
    };
    let mut loops = Vec::new();
    while let Some((start, _)) = link.first_key_value() {
        let start = *start;
        let mut at = start;
        let mut ring = Vec::new();
        loop {
            let [a, b] = link.remove(&at)?;
            if !removed.contains(&canonical[a as usize]) {
                ring.push(a);
            }
            at = canonical[b as usize];
            if at == start {
                break;
            }
        }
        if ring.len() < 3 {
            return None;
        }
        let coords: Vec<_> = ring.iter().map(|&i| project(i)).collect();
        let area = coords
            .iter()
            .zip(coords.iter().cycle().skip(1))
            .map(|(a, b)| a[0] * b[1] - a[1] * b[0])
            .sum::<f64>();
        loops.push((area, ring, coords));
    }
    loops.sort_unstable_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
    let largest = loops.first()?.0;
    if largest <= 0.0 || loops[1..].iter().any(|ring| ring.0 >= 0.0) {
        return None;
    }
    let mut coords = Vec::new();
    let mut indices = Vec::new();
    let mut holes = Vec::new();
    let rings: Vec<_> = loops.iter().map(|(_, ring, _)| ring.clone()).collect();
    let expected: BTreeSet<_> = rings
        .iter()
        .flat_map(|ring| ring.iter().zip(ring.iter().cycle().skip(1)))
        .map(|(&a, &b)| {
            let [x, y] = [canonical[a as usize], canonical[b as usize]];
            [x.min(y), x.max(y)]
        })
        .collect();
    for (_, ring, points) in loops {
        if !indices.is_empty() {
            holes.push(indices.len());
        }
        indices.extend(ring);
        coords.extend(points.into_iter().flatten());
    }
    let recipe = earcutr::earcut(&coords, &holes, 2).ok()?;
    let mut result: Vec<_> = recipe
        .chunks_exact(3)
        .map(|p| {
            let [a, b, c] = [indices[p[0]], indices[p[1]], indices[p[2]]];
            let [x, y, z] = [a, b, c].map(|i| input.corners[i as usize].place);
            if dot(aim, cross(sub(y, x), sub(z, x))) < 0.0 {
                [a, c, b]
            } else {
                [a, b, c]
            }
        })
        .collect();
    // Earcut may omit collinear vertices. Restore every omitted boundary vertex
    // using the opposing triangle corner, so neighbouring patches have the same edges.
    let used: std::collections::BTreeSet<_> = result
        .iter()
        .flatten()
        .map(|&i| canonical[i as usize])
        .collect();
    for ring in rings {
        let start = ring
            .iter()
            .position(|&i| used.contains(&canonical[i as usize]))?;
        let mut chain = vec![ring[start]];
        for &i in ring.iter().cycle().skip(start + 1).take(ring.len()) {
            chain.push(i);
            if !used.contains(&canonical[i as usize]) {
                continue;
            }
            if chain.len() > 2 {
                let a = canonical[chain[0] as usize];
                let b = canonical[i as usize];
                let (index, edge) = result.iter().enumerate().find_map(|(j, face)| {
                    (0..3)
                        .find(|&k| {
                            canonical[face[k] as usize] == a
                                && canonical[face[(k + 1) % 3] as usize] == b
                        })
                        .map(|edge| (j, edge))
                })?;
                let opposite = result.swap_remove(index)[(edge + 2) % 3];
                result.extend(chain.windows(2).map(|p| [p[0], p[1], opposite]));
            }
            chain.clear();
            chain.push(i);
        }
    }
    if result.len() >= region.faces.len() {
        return None;
    }
    let remade = boundary(result.iter().copied(), canonical)?;
    if !remade.keys().copied().eq(expected) {
        return None;
    }
    if !internal_edges(&result, canonical).into_iter().all(allowed) {
        return None;
    }
    if patch_euler(
        region.faces.iter().map(|&face| input.triangles[face]),
        canonical,
    ) != patch_euler(result.iter().copied(), canonical)
    {
        return None;
    }
    Some(result)
}
