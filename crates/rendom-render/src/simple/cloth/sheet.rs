//! A coarse sheet follows the garment's triangles. The fine surface is bound
//! to ordinary skin matrices and uses the same drawing path as the body.

use super::*;
use crate::simple::cloth_support::CLEARANCE;
mod lead;
mod surface;
pub(crate) mod free;

use rayon::prelude::*;
use rendom_core::math::{mix, slerp};
use rendom_mesh::{
    IDENTITY_BONE, Joint, SkinWeight, bone_rotation, frame_from_axes, invert_rigid, mul_bone,
};
use std::collections::BTreeSet;
use surface::{Posed, Surface};

pub(super) const STRIDE: i64 = STEP * 2;
const DT: f32 = cloth::DT * 2.0;
const ENTRY: f32 = 1.0;

pub(super) fn preroll_steps(seconds: f32) -> i64 {
    (seconds.max(ENTRY) / DT).round() as i64
}

#[derive(Clone, Copy)]
struct Point {
    rest: Vec3,
    anchor: SkinWeight,
    pinned: bool,
    scarf: bool,
    margin: f32,
    friction: f32,
    air_drag: f32,
    attachment: f32,
    fall: f32,
    front_seam: Option<usize>,
}

#[derive(Default)]
struct Cell {
    sum: Vec3,
    count: u32,
    anchor: SkinWeight,
    highest_share: f32,
    held: f32,
    skirt_weights: BTreeMap<u16, f32>,
}

impl Cell {
    fn anchor(&self) -> SkinWeight {
        if self.skirt_weights.is_empty() {
            return self.anchor;
        }
        let mut influences: Vec<_> = self.skirt_weights.iter().collect();
        influences.sort_by(|a, b| b.1.total_cmp(a.1));
        influences.truncate(4);
        let total: f32 = influences.iter().map(|(_, weight)| **weight).sum();
        let mut anchor = SkinWeight::default();
        for (i, (&joint, &weight)) in influences.into_iter().enumerate() {
            anchor.joints[i] = joint;
            anchor.weights[i] = weight / total;
        }
        anchor
    }
}

struct Edge {
    ends: [usize; 2],
    stiffness: f32,
}

struct LapFace {
    corners: [usize; 3],
    normal: Vec3,
    area: f32,
}

struct SkirtRow {
    edges: Vec<[usize; 2]>,
    free: Vec<usize>,
}

struct Frame {
    neighbours: Vec<(usize, [f32; 2])>,
    inverse: BoneMatrix,
}

struct FineProbe {
    rest: Vec3,
    weights: SkinWeight,
    scarf: bool,
}

struct FineState {
    previous: Option<Vec3>,
    set: Vec<Option<Vec3>>,
    correction: Option<FineCorrection>,
}

#[derive(Clone, Copy)]
struct FineCorrection {
    delta: Vec3,
    weight_sq: f32,
    thigh: Option<usize>,
    on_set: bool,
    on_body: bool,
}

#[derive(Clone, Copy)]
struct Thigh {
    joint: usize,
    hip: Vec3,
    knee: Vec3,
    axis: Vec3,
    radius: f32,
}

impl Thigh {
    fn bend(self) -> f32 {
        (-self.axis[2]).clamp(-1.0, 1.0).acos()
    }

    fn track(self, point: Vec3, previous: Self) -> (f32, f32) {
        let axis = sub(self.knee, self.hip);
        let t = (dot(sub(point, self.hip), axis) / dot(axis, axis).max(1e-8)).clamp(0.0, 1.0);
        let on = add(self.hip, scale(axis, t));
        let then = add(previous.hip, scale(sub(previous.knee, previous.hip), t));
        let gap = sub(point, on);
        let travel = sub(on, then);
        (dot(gap, gap), dot(travel, travel).sqrt())
    }
}

pub(in crate::simple) struct Sheet {
    pub(super) rig: Rig,
    pub(in crate::simple) joints: usize,
    points: Vec<Point>,
    edges: Vec<Edge>,
    faces: Vec<[usize; 3]>,
    sides: Vec<[usize; 2]>,
    skirt_rows: Vec<SkirtRow>,
    front_columns: Vec<Vec<usize>>,
    lap_faces: Vec<LapFace>,
    axes: Vec<Option<Frame>>,
    surface: Surface,
    waist: Vec3,
    fine: Vec<FineProbe>,
    thigh_bodies: Vec<usize>,
    trunk_body: Option<usize>,
}

#[derive(Clone, Copy)]
struct Chart {
    origin: Vec3,
    major: Vec3,
    minor: Vec3,
    scarf: bool,
    friction: f32,
    air_drag: f32,
}

impl Chart {
    fn coordinates(&self, place: Vec3) -> [f32; 2] {
        let v = sub(place, self.origin);
        if self.scarf {
            [dot(v, self.minor), dot(v, self.major)]
        } else {
            // The interval ends on the open front of the skirt.
            [v[0].atan2(v[1]).rem_euclid(std::f32::consts::TAU), -v[2]]
        }
    }
}

impl Sheet {
    pub(in crate::simple) fn bind(
        mesh: &Mesh,
        chains: &[ClothChain],
        setup: &ClothSetup,
        prop: Option<usize>,
    ) -> Result<(Self, Mesh), Error> {
        let skeleton = mesh
            .skeleton
            .as_ref()
            .ok_or_else(|| error("sheet cloth needs a skeleton"))?;
        let rig = Rig::with_prop(skeleton, chains, Some(setup), prop)?;
        let joints = skeleton.joints.len();
        let trunk_body = rig.body.iter().position(|b| b.role == Region::Trunk);
        let pelvis = trunk_body.map_or_else(|| mesh.middle(), |i| rig.body[i].point_a);
        let wool = rig.chains.iter().find(|c| !c.material.free_root);
        let mut charts = vec![Chart {
            origin: pelvis,
            major: [0., 0., -1.],
            minor: [1., 0., 0.],
            scarf: false,
            friction: wool.map_or(0.25, |c| c.material.friction),
            air_drag: wool.map_or(0.6 * 0.59 / 1.05, |c| {
                0.6 * c.material.drag / c.material.weight
            }),
        }];
        let mut groups = vec![None; joints];
        for chain in &rig.chains {
            let group = if chain.material.free_root {
                let origin = chain.bind[0];
                let major = unit(sub(*chain.bind.last().unwrap(), origin), [0., -1., 0.]);
                let minor = unit(cross([0., 0., 1.], major), chain.across);
                let group = charts.len();
                charts.push(Chart {
                    origin,
                    major,
                    minor,
                    scarf: true,
                    friction: chain.material.friction,
                    air_drag: 0.6 * chain.material.drag / chain.material.weight,
                });
                group
            } else {
                0
            };
            for &id in &chain.ids {
                groups[id] = Some(group);
            }
        }

        let classify = |weight: SkinWeight| {
            let mut candidates = [(usize::MAX, 0.0_f32); 4];
            for (i, (&joint, share)) in weight.joints.iter().zip(weight.weights).enumerate() {
                if let Some(group) = groups[joint as usize] {
                    let slot = candidates
                        .iter()
                        .position(|&(g, _)| g == group)
                        .unwrap_or(i);
                    candidates[slot].0 = group;
                    candidates[slot].1 += share;
                }
            }
            candidates
                .into_iter()
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .filter(|&(_, share)| share >= 0.14)
        };
        let mut selection: Vec<_> = skeleton.weights.iter().copied().map(classify).collect();
        let seam = Self::attach_waist(mesh, skeleton, &rig, &mut selection);
        let mut width = vec![[0.0; 6]; charts.len()];
        for (&place, selected) in skeleton.rest_places.iter().zip(&selection) {
            let Some((g, _)) = *selected else { continue };
            let chart = charts[g];
            if chart.scarf {
                let offset = sub(place, chart.origin);
                let x = dot(offset, chart.minor);
                let y = dot(offset, cross(chart.major, chart.minor));
                for (sum, value) in width[g].iter_mut().zip([1.0, x, y, x * x, x * y, y * y]) {
                    *sum += value;
                }
            }
        }
        for (chart, [n, x, y, xx, xy, yy]) in charts.iter_mut().zip(width) {
            if chart.scarf && n > 1.0 {
                // Fit the transverse axis to the strip's own rest surface.
                // A vertical width shouldn't collapse into a horizontal bin.
                let (sin, cos) = (0.5
                    * (2.0 * (xy - x * y / n)).atan2(xx - x * x / n - (yy - y * y / n)))
                .sin_cos();
                chart.minor = add(
                    scale(chart.minor, cos),
                    scale(cross(chart.major, chart.minor), sin),
                );
            }
        }
        let mut selected = Vec::with_capacity(selection.len());
        let mut extents = vec![
            [
                f32::INFINITY,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY
            ];
            charts.len()
        ];
        for (&place, selection) in skeleton.rest_places.iter().zip(selection) {
            let entry = selection.map(|(g, strength)| {
                let coordinate = charts[g].coordinates(place);
                for i in 0..2 {
                    extents[g][i] = extents[g][i].min(coordinate[i]);
                    extents[g][i + 2] = extents[g][i + 2].max(coordinate[i]);
                }
                (g, coordinate, strength)
            });
            selected.push(entry);
        }
        let mut cells = BTreeMap::<[usize; 3], Cell>::new();
        let mut assignment = vec![None; selected.len()];
        for (i, entry) in selected.iter().enumerate() {
            let Some((g, mut c, strength)) = *entry else {
                continue;
            };
            let dimensions = if charts[g].scarf { [3, 20] } else { [32, 14] };
            let [u0, v0, u1, v1] = extents[g];
            let widths = [(u1 - u0).max(0.0001), (v1 - v0).max(0.0001)];
            c[0] = (c[0] - u0) / widths[0];
            c[1] = (c[1] - v0) / widths[1];
            let cell = std::array::from_fn::<_, 2, _>(|j| {
                ((c[j] * dimensions[j] as f32) as usize).min(dimensions[j] - 1)
            });
            let key = [g, cell[0], cell[1]];
            let record = cells.entry(key).or_default();
            record.sum = add(record.sum, skeleton.rest_places[i]);
            record.count += 1;
            record.held += 1.0 - seam[i];
            let weight = skeleton.weights[i];
            if !charts[g].scarf {
                for (&joint, share) in weight.joints.iter().zip(weight.weights) {
                    if share > 0.0 {
                        *record.skirt_weights.entry(joint).or_default() += share;
                    }
                }
            } else if strength > record.highest_share {
                record.highest_share = strength;
                record.anchor = weight;
            }
            assignment[i] = Some(key);
        }
        if cells.is_empty() || cells.len() + joints > u16::MAX as usize {
            return Err(error("sheet cloth has no surface, or too many skin joints"));
        }

        let mut ids = BTreeMap::new();
        let mut points = Vec::with_capacity(cells.len());
        let mut point_group = Vec::with_capacity(cells.len());
        let mut held = BTreeMap::new();
        for (key @ [group, column, row], cell) in cells {
            let rest = scale(cell.sum, (cell.count as f32).recip());
            let scarf = charts[group].scarf;
            let id = points.len();
            let &(held_row, held_id) = &*held.entry([group, column]).or_insert((row, id));
            let attachment = cell.held / cell.count as f32;
            let attachment = if scarf {
                attachment
            } else {
                attachment.max(match row - held_row {
                    1 => 0.45,
                    2 => 0.18,
                    _ => 0.0,
                })
            };
            ids.insert(key, id);
            point_group.push(group);
            points.push(Point {
                rest,
                anchor: cell.anchor(),
                pinned: id == held_id,
                scarf,
                margin: 0.006,
                friction: charts[group].friction,
                air_drag: charts[group].air_drag,
                attachment,
                fall: row as f32 / if scarf { 19.0 } else { 13.0 },
                front_seam: (!scarf && id != held_id && rest[1] > pelvis[1]).then_some(held_id),
            });
        }
        let mut indices: Vec<_> = assignment
            .iter()
            .map(|key| key.map(|key| ids[&key]))
            .collect();
        let mut edges = BTreeMap::<[usize; 2], Vec<usize>>::new();
        let mut faces = BTreeSet::new();
        let part_triangles = |part: &rendom_mesh::Part| {
            &mesh.triangles[part.first as usize..(part.first + part.count) as usize]
        };
        let facing: Vec<f32> = mesh
            .parts
            .iter()
            .map(|part| {
                part_triangles(part)
                    .iter()
                    .filter_map(|tri| {
                        if !tri.iter().any(|&corner| {
                            indices[corner as usize].is_some_and(|j| !points[j].scarf)
                        }) {
                            return None;
                        }
                        let [a, b, c] = tri.map(|i| skeleton.rest_places[i as usize]);
                        let outward = sub(scale(add(a, add(b, c)), 1.0 / 3.0), pelvis);
                        Some(dot(
                            cross(sub(b, a), sub(c, a)),
                            [outward[0], outward[1], 0.0],
                        ))
                    })
                    .sum()
            })
            .collect();
        let has_outer = facing.iter().any(|&f| f > 0.0);
        let retained = &indices;
        let grid = &points;
        let triangles = mesh
            .parts
            .iter()
            .zip(facing.iter().copied())
            .flat_map(|(part, facing)| {
                part_triangles(part).iter().filter(move |tri| {
                    // The lining skins to the same grid. Its differently
                    // triangulated inside must not add another set of edges
                    // and diagonals to the physical sheet.
                    !has_outer
                        || facing >= 0.0
                        || tri
                            .iter()
                            .any(|&corner| retained[corner as usize].is_some_and(|j| grid[j].scarf))
                })
            });
        for tri in triangles {
            let [a, b, c] = tri.map(|index| indices[index as usize]);
            for (a, b, opposite) in [(a, b, c), (b, c, a), (c, a, b)] {
                let (Some(a), Some(b)) = (a, b) else { continue };
                if a != b {
                    let entry = edges.entry([a.min(b), a.max(b)]).or_default();
                    if let Some(c) = opposite
                        && c != a
                        && c != b
                        && !entry.contains(&c)
                    {
                        entry.push(c);
                    }
                }
            }
            if let [Some(a), Some(b), Some(c)] = [a, b, c]
                && a != b
                && b != c
                && c != a
            {
                let mut face = [a, b, c];
                face.sort_unstable();
                faces.insert(face);
            }
        }
        let mut neighbours = vec![Vec::new(); points.len()];
        let mut constraints = BTreeMap::new();
        for (&[a, b], across) in &edges {
            neighbours[a].push(b);
            neighbours[b].push(a);
            constraints.insert([a, b], 0.95);
            if let [c, d] = across.as_slice() {
                constraints.entry([*c.min(d), *c.max(d)]).or_insert(0.12);
            }
        }
        let sides = edges.keys().copied().collect();
        let skirt_rows = (0..14)
            .map(|row| {
                let edges: Vec<_> = (0..32)
                    .filter_map(|column| {
                        let a = *ids.get(&[0, column, row])?;
                        let b = *ids.get(&[0, (column + 1) % 32, row])?;
                        let edge = [a.min(b), a.max(b)];
                        edges.contains_key(&edge).then_some(edge)
                    })
                    .collect();
                let free = edges
                    .iter()
                    .flatten()
                    .copied()
                    .filter(|&i| !points[i].pinned)
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect();
                SkirtRow { edges, free }
            })
            .collect();
        let front_columns = (0..32)
            .filter_map(|column| {
                let (_, &first) = ids.range([0, column, 0]..=[0, column, 13]).next()?;
                let places: Vec<_> = (0..14)
                    .filter_map(|row| ids.get(&[0, column, row]).copied())
                    .collect();
                // Stop at a slit. The two sides of an opening remain independent.
                let mut connected = vec![first];
                for pair in places.windows(2) {
                    if !edges.contains_key(&[pair[0], pair[1]]) {
                        break;
                    }
                    connected.push(pair[1]);
                }
                (connected.len() > 2
                    && connected
                        .iter()
                        .skip(1)
                        .all(|&id| points[id].front_seam.is_some()))
                .then_some(connected)
            })
            .collect();
        let lap_faces = faces
            .iter()
            .filter_map(|&corners| {
                let [a, b, c] = corners.map(|i| points[i].rest);
                let center = scale(add(a, add(b, c)), 1.0 / 3.0);
                let front = sub(center, pelvis);
                if front[1] <= 0.025
                    || corners
                        .iter()
                        .any(|&i| points[i].scarf || points[i].fall > 0.85)
                {
                    return None;
                }
                let mut corners = corners;
                let mut normal = cross(sub(b, a), sub(c, a));
                if dot(normal, [front[0], front[1], 0.0]) < 0.0 {
                    corners.swap(1, 2);
                    normal = scale(normal, -1.0);
                }
                let area = dot(normal, normal).sqrt();
                (normal[1] > 0.20 * area).then_some(LapFace {
                    corners,
                    normal: scale(normal, area.recip()),
                    area,
                })
            })
            .collect();
        let vec_at = |i: usize, j: usize| sub(points[j].rest, points[i].rest);
        let axes = neighbours
            .iter()
            .enumerate()
            .map(|(i, neighbours)| {
                let a = *neighbours.iter().max_by(|&&a, &&b| {
                    let a = vec_at(i, a);
                    let b = vec_at(i, b);
                    dot(a, a).total_cmp(&dot(b, b))
                })?;
                let direction = vec_at(i, a);
                let b = *neighbours.iter().max_by(|&&b, &&c| {
                    let b = cross(direction, vec_at(i, b));
                    let c = cross(direction, vec_at(i, c));
                    dot(b, b).total_cmp(&dot(c, c))
                })?;
                let second = vec_at(i, b);
                let area = cross(direction, second);
                if dot(area, area) <= 1e-10 {
                    return None;
                }
                let rest = frame_from_axes(points[i].rest, direction, second);
                let u = rest.map(|row| row[2]);
                let v = rest.map(|row| row[0]);
                let local: Vec<_> = neighbours
                    .iter()
                    .map(|&j| {
                        let delta = vec_at(i, j);
                        (
                            j,
                            dot(delta, u),
                            dot(delta, v),
                            dot(delta, delta).max(1e-8).recip(),
                        )
                    })
                    .collect();
                let [uu, uv, vv] = local.iter().fold([0.0; 3], |[uu, uv, vv], &(_, a, b, w)| {
                    [uu + w * a * a, uv + w * a * b, vv + w * b * b]
                });
                let determinant = uu * vv - uv * uv;
                if determinant <= 1e-6 {
                    return None;
                }
                let neighbours: Vec<_> = local
                    .into_iter()
                    .map(|(j, a, b, w)| {
                        (
                            j,
                            [
                                (vv * a - uv * b) * w / determinant,
                                (uu * b - uv * a) * w / determinant,
                            ],
                        )
                    })
                    .collect();
                // In curved cloth the fitted rest tangents include a
                // component from the curvature. Bind the very same fit
                // used at runtime so the rest transform is the identity.
                let [u, v] = neighbours.iter().fold([[0.0; 3]; 2], |[u, v], &(j, w)| {
                    let delta = vec_at(i, j);
                    [add(u, scale(delta, w[0])), add(v, scale(delta, w[1]))]
                });
                Some(Frame {
                    neighbours,
                    inverse: invert_rigid(&frame_from_axes(points[i].rest, u, v)),
                })
            })
            .collect();

        let mut drawing = mesh.clone();
        let bound = drawing.skeleton.as_mut().expect("cloned skeleton");
        let nearby: Vec<BTreeSet<usize>> = neighbours
            .iter()
            .enumerate()
            .map(|(i, near)| {
                std::iter::once(i)
                    .chain(near.iter().copied())
                    .chain(near.iter().flat_map(|&j| neighbours[j].iter().copied()))
                    .filter(|&j| point_group[j] == point_group[i])
                    .collect()
            })
            .collect();
        let mut incident = vec![Vec::new(); points.len()];
        for &face in &faces {
            for id in face {
                incident[id].push(face);
            }
        }
        let [u0, v0, u1, v1] = extents[0];
        let pitch = (v1 - v0) / 14.0;
        let body_joints: BTreeSet<_> = rig
            .body
            .iter()
            .flat_map(|b| [b.joint_a, b.joint_b])
            .collect();
        let mut inner_flap = vec![false; indices.len()];
        if has_outer {
            for (part, &facing) in mesh.parts.iter().zip(&facing) {
                if facing >= 0.0 {
                    continue;
                }
                for &corner in part_triangles(part).iter().flatten() {
                    let i = corner as usize;
                    if indices[i].is_some() {
                        continue;
                    }
                    let place = skeleton.rest_places[i];
                    let [u, v] = charts[0].coordinates(place);
                    if !(v0..=v1).contains(&v) || !(u0..=u1).contains(&u) {
                        continue;
                    }
                    let weight = skeleton.weights[i];
                    let unclaimed: f32 = weight
                        .joints
                        .into_iter()
                        .zip(weight.weights)
                        .filter(|&(joint, _)| {
                            groups[joint as usize].is_none()
                                && !body_joints.contains(&(joint as usize))
                        })
                        .map(|(_, share)| share)
                        .sum();
                    if unclaimed < 0.14 {
                        continue;
                    }
                    let column = (((u - u0) / (u1 - u0) * 32.0) as usize).min(31);
                    let row = (((v - v0) / (v1 - v0) * 14.0) as usize).min(13);
                    let Some(&home) = ids.get(&[0, column, row]) else {
                        continue;
                    };
                    let offset = sub(place, points[home].rest);
                    if dot(offset, offset) > (3.0 * pitch).powi(2) {
                        continue;
                    }
                    // This lower lining already belongs to the garment, but
                    // its hem joint wasn't in the authored cloth chains.
                    // Skin its rest offset from the same sheet without
                    // inserting a second layer of stretch or wind constraints.
                    indices[i] = Some(home);
                    selected[i] = Some((0, [u, v], 0.0));
                    inner_flap[i] = true;
                }
            }
        }
        let mut fine = BTreeMap::new();
        for (i, entry) in selected.into_iter().enumerate() {
            let Some((group, _, _)) = entry else { continue };
            let mut nearest = [(f32::INFINITY, usize::MAX); 4];
            let home = indices[i].expect("selected corner");
            let place = skeleton.rest_places[i];
            for &j in &nearby[home] {
                // In the overlap near the front opening, stay on the
                // connected side of the garment.
                let delta = sub(place, points[j].rest);
                let d = dot(delta, delta);
                if let Some(at) = nearest.iter().position(|&(best, _)| d < best) {
                    nearest[at..].rotate_right(1);
                    nearest[at] = (d, j);
                }
            }
            let mut weight = SkinWeight::default();
            let mut total = 0.0;
            for (slot, (distance, joint)) in nearest
                .into_iter()
                .take_while(|(_, j)| *j != usize::MAX)
                .enumerate()
            {
                weight.joints[slot] = (joints + joint) as u16;
                weight.weights[slot] = (0.000025 + distance).recip();
                total += weight.weights[slot];
            }
            weight.weights = weight.weights.map(|w| w / total);
            // Clearance is measured from the real fine corner to the
            // rest grid surface, rather than to the grid point centers.
            let home_delta = sub(place, points[home].rest);
            let offset = incident[home]
                .iter()
                .filter_map(|face| {
                    let [a, b, c] = face.map(|id| points[id].rest);
                    let normal = unit(cross(sub(b, a), sub(c, a)), [0.0; 3]);
                    if normal == [0.0; 3] {
                        return None;
                    }
                    let delta = sub(place, surface::nearest(place, a, b, c, normal));
                    Some(dot(delta, delta))
                })
                .fold(dot(home_delta, home_delta), f32::min)
                .sqrt();
            for (id, w) in weight.joints.into_iter().zip(weight.weights) {
                if w > 0.0 && !inner_flap[i] {
                    let p = &mut points[id as usize - joints];
                    p.margin = p.margin.max(0.006 + seam[i] * offset);
                }
            }
            bound.weights[i] = if seam[i] == 1.0 {
                weight
            } else {
                blend_seam(skeleton.weights[i], weight, seam[i])
            };
            let weights = bound.weights[i];
            let movable = weights
                .joints
                .into_iter()
                .zip(weights.weights)
                .any(|(j, w)| {
                    w > 0.0 && j as usize >= joints && !points[j as usize - joints].pinned
                });
            if movable && !inner_flap[i] {
                let [x, y, z] = place.map(|p| (p / 0.024).floor() as i32);
                fine.entry([group as i32, x, y, z]).or_insert(FineProbe {
                    rest: place,
                    weights,
                    scarf: charts[group].scarf,
                });
            }
        }
        for i in 0..points.len() {
            bound.joints.push(Joint {
                name: format!("sheet_{i}"),
                node: 0,
                inverse_bind: IDENTITY_BONE,
            });
        }
        let thigh_bodies: Vec<_> = rig
            .body
            .iter()
            .enumerate()
            .filter(|(_, body)| {
                body.role == Region::Leg && skeleton.joints[body.joint_a].name.starts_with("thigh")
            })
            .map(|(i, _)| i)
            .collect();
        let thigh_joints: Vec<_> = thigh_bodies.iter().map(|&i| rig.body[i].joint_a).collect();
        let surface = Surface::bind(mesh, &indices, &points, &facing, pelvis, &thigh_joints);
        Ok((
            Self {
                rig,
                joints: points.len(),
                points,
                edges: constraints
                    .into_iter()
                    .map(|(ends, stiffness)| Edge { ends, stiffness })
                    .collect(),
                faces: faces.into_iter().collect(),
                sides,
                skirt_rows,
                front_columns,
                lap_faces,
                axes,
                surface,
                waist: pelvis,
                fine: fine.into_values().collect(),
                thigh_bodies,
                trunk_body,
            },
            drawing,
        ))
    }

    fn anchors(&self, sample: &Sample, mesh: &Mesh, output: &mut [Vec3]) {
        let space = sample.space;
        for (point, out) in self.points.iter().zip(output) {
            let mut pos = [0.0; 3];
            for (&joint, weight) in point.anchor.joints.iter().zip(point.anchor.weights) {
                if weight > 0.0 {
                    pos = add(
                        pos,
                        scale(transform(&sample.bones[joint as usize], point.rest), weight),
                    );
                }
            }
            *out = mesh_to_world_point(
                pos,
                space.middle,
                space.turn,
                space.size,
                mesh.middle(),
                mesh.size(),
            );
        }
    }

    fn attach_waist(
        mesh: &Mesh,
        skeleton: &Skeleton,
        rig: &Rig,
        selection: &mut [Option<(usize, f32)>],
    ) -> Vec<f32> {
        let mut seam = vec![1.0; selection.len()];
        let extent = selection
            .iter()
            .zip(&skeleton.rest_places)
            .filter_map(|(selected, p)| (*selected).filter(|&(g, _)| g == 0).map(|_| p[2]))
            .fold([f32::INFINITY, f32::NEG_INFINITY], |[lo, hi], z| {
                [lo.min(z), hi.max(z)]
            });
        let [bottom, top] = extent;
        if bottom >= top {
            return seam;
        }
        // Include the sewn overlap so the held row reaches the part of
        // the coat weighted to the torso as well as the pelvis.
        let upper = top + (top - bottom) * 4.0 / 14.0;
        let lower = top - (top - bottom) / 14.0;
        let torso: BTreeSet<_> = rig
            .body
            .iter()
            .filter(|body| body.role == Region::Trunk)
            .flat_map(|body| [body.joint_a, body.joint_b])
            .collect();
        for part in &mesh.parts {
            let triangles =
                &mesh.triangles[part.first as usize..(part.first + part.count) as usize];
            if !triangles
                .iter()
                .flatten()
                .any(|&corner| selection[corner as usize].is_some_and(|(g, _)| g == 0))
            {
                continue;
            }
            // Cloth weights can end below the actual seam. Hold a row on
            // the adjoining authored upper coat, above the folding thigh.
            for &corner in triangles.iter().flatten() {
                let i = corner as usize;
                let z = skeleton.rest_places[i][2];
                if selection[i].is_some() || z > upper || z < lower {
                    continue;
                }
                let skinned = skeleton.weights[i];
                let share: f32 = skinned
                    .joints
                    .into_iter()
                    .zip(skinned.weights)
                    .filter(|(j, _)| torso.contains(&(*j as usize)))
                    .map(|(_, w)| w)
                    .sum();
                if share >= 0.5 {
                    selection[i] = Some((0, share));
                    let t = (upper - z) / (upper - lower);
                    seam[i] = t * t * (3.0 - 2.0 * t);
                }
            }
        }
        seam
    }

    pub(super) fn history(
        &self,
        start: Tick,
        end: Tick,
        first: Sample,
        mesh: &Mesh,
        ground: f32,
        mut supports: Vec<(Support, WorldBox)>,
        read: impl Fn(Tick, &mut [(Support, WorldBox)]) -> Result<Sample, Error>,
        wind: impl Fn(Tick, Vec3) -> Vec3 + Sync,
        hanging: Option<&super::hang::Binding>,
        broad_wind: bool,
    ) -> Result<History, Error> {
        let n = self.points.len();
        let mut anchors = vec![[0.0; 3]; n];
        let skeleton = mesh.skeleton.as_ref().expect("sheet rig");
        let rest_pose = skeleton.rest_bones();
        let mut lead = lead::Lead::new(skeleton, &rest_pose, &first.bones)?;
        let mut sample = Sample {
            bones: rest_pose.clone(),
            clock: first.clock,
            space: first.space,
        };
        let drop = self.hip_drop(&sample, &first, mesh);
        self.anchors(&sample, mesh, &mut anchors);
        let planted = if drop > 0.0 && !supports.is_empty() {
            self.footprint(&sample, mesh)
                .zip(self.footprint(&first, mesh))
        } else {
            None
        };
        let feet = planted.map_or([0.0; 3], |(rest, first)| sub(first, rest));
        let approach = self.approach(&first, mesh, &anchors, &supports, feet);
        sample.space.middle = add(first.space.middle, approach);
        self.anchors(&sample, mesh, &mut anchors);
        let mut places = anchors.clone();
        let mut before = places.clone();
        let mut body = self.surface.pose(&sample, mesh);
        let mut thighs = self.thighs(&sample, mesh);
        let rest: Vec<_> = self.points.iter().map(|p| p.rest).collect();
        let space = first.space;
        let size = rendom_mesh::safe_mesh_size(mesh.size());
        let stretch: Vec3 = std::array::from_fn(|i| space.size[i] / size[i]);
        let lengths: Vec<_> = self
            .edges
            .iter()
            .map(|edge| {
                let [a, b] = edge.ends;
                let delta = sub(rest[a], rest[b]);
                let delta = std::array::from_fn(|i| delta[i] * stretch[i]);
                dot(delta, delta).sqrt()
            })
            .collect();
        let stretched_rest: Vec<Vec3> = rest
            .iter()
            .map(|&p| std::array::from_fn(|i| p[i] * stretch[i]))
            .collect();
        let mut incident_area = vec![0.0; n];
        for &face in &self.faces {
            let [a, b, c] = face.map(|i| stretched_rest[i]);
            let normal = cross(sub(b, a), sub(c, a));
            let area = dot(normal, normal).sqrt();
            for i in face {
                incident_area[i] += area;
            }
        }
        let air_mass: Vec<_> = self
            .points
            .iter()
            .zip(incident_area)
            .map(|(point, area)| {
                if area > 0.0 {
                    point.air_drag / area
                } else {
                    0.0
                }
            })
            .collect();
        let mut airflow = vec![[0.0; 3]; n];
        let mut air_force = vec![[0.0; 3]; n];
        let mut velocities = vec![[0.0; 3]; n];
        let mut adjacent_flow = vec![([0.0; 3], 0); n];
        let width: Vec<_> = self
            .skirt_rows
            .iter()
            .map(|row| {
                row.edges
                    .iter()
                    .map(|&[a, b]| {
                        let span = sub(stretched_rest[b], stretched_rest[a]);
                        dot(span, span).sqrt()
                    })
                    .sum::<f32>()
            })
            .collect();
        let mut width_gradient = vec![[0.0; 3]; n];
        let mut lap_guide = vec![None; n];
        let tethers = self.tethers(&lengths);
        let joints: Vec<_> = (first.bones.len()..first.bones.len() + n)
            .chain(hanging.map(|lamp| lamp.joint))
            .collect();
        let span = end.0 - 1 - start.0;
        let count = if hanging.is_some() {
            (span + STRIDE - 1).div_euclid(STRIDE) + 1
        } else {
            span.div_euclid(STRIDE) + 2
        };
        let mut history = History {
            start,
            last: Tick(end.0 - 1),
            stride: STRIDE,
            joints,
            bones: Vec::new(),
            jumps: Vec::new(),
        };
        let capacity = (count as usize)
            .checked_mul(history.joints.len())
            .ok_or_else(|| error("sheet history is too large"))?;
        history
            .bones
            .try_reserve_exact(capacity)
            .map_err(|_| error("sheet history is too large"))?;
        let ramp = preroll_steps(0.0);
        let preroll = preroll_steps(self.rig.preroll);
        let margin_scale = stretch.into_iter().fold(0.0, f32::max);
        let mut contacts = self.contacts(margin_scale, supports.len());
        let mut response = Response::new(n);
        let mut release = vec![0_u8; n];
        let mut step_reach = vec![f32::INFINITY; n];
        let mut rendered = places.clone();
        let mut catching_up = vec![false; n];
        let mut peel = 0_u8;
        let mut fine_state: Vec<_> = self
            .fine
            .iter()
            .map(|_| FineState {
                previous: None,
                set: vec![None; supports.len()],
                correction: None,
            })
            .collect();
        let mut hang_motion = super::hang::Motion::default();
        let mut authored_prop = hanging.map(|lamp| sample.bones[lamp.joint]);
        for i in -preroll..count {
            let at = Tick((start.0 + i * STRIDE).min(end.0 - 1));
            let mut jump = false;
            let old_waist = anchors[0];
            if let Some((lamp, bone)) = hanging.zip(authored_prop) {
                sample.bones[lamp.joint] = bone;
            }
            if (-ramp..=0).contains(&i) {
                let part = (i + ramp) as f32 / ramp as f32;
                let amount = part * part * (3.0 - 2.0 * part);
                sample.space.middle = add(first.space.middle, scale(approach, 1.0 - amount));
                // In the unseen approach, allow the legs to catch the
                // hanging cloth before the pelvis settles onto the seat.
                sample.space.middle[2] += drop * amount * (1.0 - amount);
                if amount == 1.0 {
                    sample.bones.copy_from_slice(&first.bones);
                } else if amount > 0.0 {
                    lead.write(amount, &mut sample.bones);
                }
                if let Some((_, goal)) = planted
                    && let Some(place) = self.footprint(&sample, mesh)
                {
                    // Enter from the seated footprints. Keeping the rest
                    // pelvis over the seat starts the legs inside the stone.
                    let target = add(goal, scale(sub(approach, feet), 1.0 - amount));
                    sample.space.middle = add(sample.space.middle, sub(target, place));
                }
                self.anchors(&sample, mesh, &mut anchors);
                if hanging.is_none() {
                    body.update(&sample, mesh);
                }
            } else if i > 0 {
                let next = read(at, &mut supports)?;
                jump = next.clock.discontinuity(sample.clock);
                let old_anchor = anchors[0];
                self.anchors(&next, mesh, &mut anchors);
                sample = next;
                if hanging.is_none() {
                    body.update(&sample, mesh);
                }
                if jump {
                    let travel = sub(anchors[0], old_anchor);
                    for point in &mut places {
                        *point = add(*point, travel);
                    }
                    before.copy_from_slice(&places);
                    for contact in &mut contacts {
                        contact.safe.fill(None);
                        contact.exterior = None;
                        contact.body_face = None;
                    }
                    for probe in &mut fine_state {
                        probe.previous = None;
                        probe.set.fill(None);
                    }
                    release.fill(0);
                    peel = 0;
                }
            }
            if let Some(lamp) = hanging {
                authored_prop = Some(sample.bones[lamp.joint]);
                let dt = if i <= 0 { DT } else {
                    (at.0 - (start.0 + (i - 1) * STRIDE)) as f32
                        / rendom_core::time::TICKS_PER_SECOND as f32
                };
                lamp.advance(&mut hang_motion, &mut sample, mesh, &self.rig, dt, jump, |p| wind(at, p));
                body.update(&sample, mesh);
            }
            let prop = hanging.and_then(|lamp| {
                self.rig.body.iter().find(|body| body.role == Region::Prop && body.joint_a == lamp.joint)
                    .map(|body| self.rig.capsule(body, &sample, mesh))
            });
            let next_thighs = self.thighs(&sample, mesh);
            let bending = if next_thighs.len() >= 2 && i != 0 && !jump {
                next_thighs
                    .iter()
                    .zip(&thighs)
                    .map(|(&now, &then)| ((now.bend() - then.bend()) / DT).max(0.0))
                    .fold(f32::INFINITY, f32::min)
                    .min(2.0)
            } else {
                0.0
            };
            let previous_thighs = std::mem::replace(&mut thighs, next_thighs);
            let standing_up = i > 0
                && !jump
                && !supports.is_empty()
                && thighs
                    .iter()
                    .zip(&previous_thighs)
                    .all(|(&now, &old)| old.bend() - now.bend() > 0.6 * DT)
                && !thighs.is_empty();
            peel = if standing_up {
                24
            } else {
                peel.saturating_sub(1)
            };
            self.sample_air(&places, &mut airflow, |p| wind(at, p), broad_wind);
            for (j, &position) in places.iter().enumerate() {
                velocities[j] = sub(position, before[j]);
            }
            let blowing = airflow.iter().any(|&v| v != [0.0; 3]);
            let waist_travel = sub(anchors[0], old_waist);
            let waist_distance = dot(waist_travel, waist_travel).sqrt();
            let support_step = i > 0 && !jump && !supports.is_empty();
            for (j, point) in self.points.iter().enumerate() {
                let resting_skirt = support_step && !blowing && !point.scarf;
                let reach = if !point.pinned && (release[j] > 0 || resting_skirt) {
                    let body = thighs
                        .iter()
                        .zip(&previous_thighs)
                        .map(|(&now, &then)| now.track(places[j], then))
                        .min_by(|a, b| a.0.total_cmp(&b.0))
                        .map_or(waist_distance, |(_, travel)| travel);
                    if resting_skirt && body.max(waist_distance) < 0.00065 {
                        0.00032
                    } else {
                        let fall = (-velocities[j][2]).clamp(0.0, DT) + 9.81 * DT * DT;
                        2.0 * body.max(waist_distance) + fall
                    }
                } else {
                    f32::INFINITY
                };
                step_reach[j] = reach;
            }
            if blowing {
                air_force.fill([0.0; 3]);
                self.air_forces(
                    &places,
                    &velocities,
                    &airflow,
                    &air_mass,
                    &body,
                    &mut air_force,
                );
                adjacent_flow.fill(([0.0; 3], 0));
                for &[a, b] in &self.sides {
                    adjacent_flow[a].0 = add(adjacent_flow[a].0, velocities[b]);
                    adjacent_flow[a].1 += 1;
                    adjacent_flow[b].0 = add(adjacent_flow[b].0, velocities[a]);
                    adjacent_flow[b].1 += 1;
                }
            }
            for (j, p) in places.iter_mut().enumerate() {
                let velocity = velocities[j];
                before[j] = *p;
                if self.points[j].pinned {
                    *p = anchors[j];
                } else {
                    let force = if blowing {
                        air_force[j]
                    } else {
                        let relative = sub(airflow[j], scale(velocity, DT.recip()));
                        let drag = if self.points[j].scarf { 2.3 } else { 0.38 };
                        scale(relative, drag * dot(relative, relative).sqrt().min(25.0))
                    };
                    let mut acceleration = add([0., 0., -9.81], force);
                    if !self.points[j].scarf && bending > 0.0 {
                        let relative = sub(self.points[j].rest, self.waist);
                        let front = unit([relative[0], relative[1], 0.0], [0.; 3])[1].max(0.0);
                        if let Some(thigh) = thighs.iter().min_by(|a, b| {
                            let distance = |thigh: &Thigh| {
                                let delta = sub(*p, thigh.hip);
                                let side = sub(delta, scale(thigh.axis, dot(delta, thigh.axis)));
                                dot(side, side)
                            };
                            distance(a).total_cmp(&distance(b))
                        }) {
                            // Follow the moving thigh toward the knee.
                            // The drive is zero when the bending stops.
                            let forward = [thigh.axis[0], thigh.axis[1], 0.0];
                            // While the thigh is nearly vertical, there
                            // is no lap to smooth toward. Let gravity set
                            // the fall and use the forward stroke to spread.
                            let reach = dot(forward, forward).sqrt();
                            acceleration = add(
                                acceleration,
                                scale(forward, 2.0 * front * bending * reach * self.points[j].fall),
                            );
                        }
                    }
                    let velocity = if blowing && adjacent_flow[j].1 > 0 {
                        let (sum, neighbours) = adjacent_flow[j];
                        let local = scale(sum, (neighbours as f32).recip());
                        add(velocity, scale(sub(local, velocity), 0.18))
                    } else {
                        velocity
                    };
                    *p = add(*p, add(scale(velocity, 0.93), scale(acceleration, DT * DT)));
                }
            }
            response.travel.fill([0.0; 3]);
            response.carrier.fill(([0.0; 3], 0));
            response.thigh.fill(None);
            response.on_set.fill(false);
            response.on_body.fill(false);
            response.correction_distance.fill(0.0);
            response.limit_trapped = support_step;
            let trunk_up = self.trunk_up(&sample, stretch);
            let gravity_up = [0.0, 0.0, 1.0];
            self.lap_guides(
                &anchors,
                &thighs,
                gravity_up,
                &stretched_rest,
                sample.space.turn,
                &mut lap_guide,
            );
            let lap = thighs.len() >= 2 && thighs.iter().all(|thigh| thigh.bend() > 0.9);
            let side = rotate(sample.space.turn, [1.0, 0.0, 0.0]);
            for pass in 0..5 {
                for (j, ((position, &anchor), point)) in places
                    .iter_mut()
                    .zip(&anchors)
                    .zip(&self.points)
                    .enumerate()
                {
                    if let Some((goal, forward, amount)) = lap_guide[j] {
                        let shift = sub(goal, *position);
                        let section = add(
                            scale(forward, dot(shift, forward)),
                            scale(gravity_up, shift[2]),
                        );
                        *position = add(*position, scale(section, amount));
                    } else if !point.pinned && point.attachment > 0.0 {
                        *position = add(*position, scale(sub(anchor, *position), point.attachment));
                    }
                }
                for (edge, length) in self.edges.iter().zip(&lengths) {
                    let [a, b] = edge.ends;
                    let wa: f32 = if self.points[a].pinned { 0.0 } else { 1.0 };
                    let wb: f32 = if self.points[b].pinned { 0.0 } else { 1.0 };
                    project_edge(&mut places, [a, b], *length, edge.stiffness, [wa, wb]);
                }
                for (j, &(a, reach)) in tethers.iter().enumerate() {
                    if j == a {
                        continue;
                    }
                    let delta = sub(places[j], places[a]);
                    let length_sq = dot(delta, delta);
                    if length_sq > reach * reach {
                        places[j] = add(places[a], scale(delta, reach / length_sq.sqrt()));
                    }
                }
                if blowing {
                    self.keep_skirt_width(&mut places, &width, &mut width_gradient);
                }
                self.keep_lap_order(
                    &mut places,
                    &anchors,
                    &thighs,
                    trunk_up,
                    &stretched_rest,
                    sample.space.turn,
                );
                if lap {
                    self.keep_lap_facing(&mut places, gravity_up, side);
                }
                self.keep_below_seam(&mut places, &anchors, trunk_up);
                solve_contact(
                    &mut contacts,
                    &mut places,
                    &before,
                    Some(&body),
                    ground,
                    &supports,
                    &mut response,
                    &lap_guide,
                    trunk_up,
                    pass == 0,
                    false,
                    None,
                );
            }
            // Stretch can pull a vertex back through an obstacle. End with
            // unilateral contact on triangle interiors, edges and vertices.
            for pass in 0..2 {
                if blowing && pass == 1 {
                    self.keep_skirt_width(&mut places, &width, &mut width_gradient);
                }
                if pass == 1 {
                    // Bound elastic release before the last separation.
                    // Otherwise the limit can undo separation at the knee.
                    for ((point, &prior), &reach) in places.iter_mut().zip(&before).zip(&step_reach)
                    {
                        let delta = sub(*point, prior);
                        let square = dot(delta, delta);
                        if square > reach * reach {
                            *point = add(prior, scale(delta, reach / square.sqrt()));
                        }
                    }
                }
                if lap {
                    self.keep_lap_facing(&mut places, gravity_up, side);
                }
                solve_contact(
                    &mut contacts,
                    &mut places,
                    &before,
                    Some(&body),
                    ground,
                    &supports,
                    &mut response,
                    &lap_guide,
                    trunk_up,
                    pass == 1,
                    true,
                    (pass == 1).then_some(sample.space.turn),
                );
            }
            self.keep_below_seam(&mut places, &anchors, trunk_up);
            self.protect_fine(
                &mut places,
                &sample,
                mesh,
                &body,
                prop,
                ground,
                &supports,
                &mut fine_state,
                &mut response,
                &lap_guide,
                trunk_up,
            );
            for (j, point) in places.iter_mut().enumerate() {
                let trapped = response.limit_trapped && response.on_set[j] && response.on_body[j];
                release[j] = if trapped {
                    12
                } else {
                    release[j].saturating_sub(1)
                };
                if !response.on_body[j] && !response.on_set[j] {
                    let delta = sub(*point, before[j]);
                    let square = dot(delta, delta);
                    let reach = step_reach[j];
                    if square > reach * reach {
                        *point = add(before[j], scale(delta, reach / square.sqrt()));
                    }
                }
                let contact = response.travel[j];
                if dot(contact, contact) > 1e-12 {
                    let normal = unit(contact, [0.0; 3]);
                    let (sum, count) = response.carrier[j];
                    let carrier = scale(sum, (count.max(1) as f32).recip());
                    let velocity = sub(sub(*point, before[j]), carrier);
                    let tangent = sub(velocity, scale(normal, dot(velocity, normal)));
                    let friction = self.points[j].friction
                        * dot(contact, contact).sqrt()
                        * if trapped { 0.1 } else { 1.0 };
                    let slow = |v: Vec3, limit: f32| {
                        scale(v, (1.0 - limit / dot(v, v).sqrt().max(1e-8)).max(0.0))
                    };
                    let thigh = response.thigh[j]
                        .and_then(|joint| thighs.iter().find(|thigh| thigh.joint == joint));
                    let slide = match thigh {
                        Some(thigh) if !response.on_set[j] => {
                            if i < 0 {
                                tangent
                            } else {
                                let direction = unit(
                                    sub(thigh.axis, scale(normal, dot(thigh.axis, normal))),
                                    [0.; 3],
                                );
                                let along = scale(direction, dot(tangent, direction));
                                add(
                                    slow(along, friction * 0.1),
                                    slow(sub(tangent, along), friction),
                                )
                            }
                        }
                        _ => slow(tangent, friction),
                    };
                    // Separation corrects position without adding a bounce.
                    before[j] = sub(*point, add(slide, carrier));
                }
            }
            if i >= 0 {
                let space = sample.space;
                for (j, (&point, out)) in places.iter().zip(&mut rendered).enumerate() {
                    let delta = sub(point, *out);
                    let limit = 1.05 * DT;
                    let square = dot(delta, delta);
                    // Ease the visible release without feeding the lag
                    // back into the cloth's contact and velocity history.
                    let limit_speed = i > 0
                        && !jump
                        && (peel > 0 || catching_up[j])
                        && !self.points[j].scarf
                        && !self.points[j].pinned;
                    catching_up[j] = limit_speed && square > limit * limit;
                    *out = if catching_up[j] {
                        add(*out, scale(delta, limit / square.sqrt()))
                    } else {
                        point
                    };
                    if let Some(prop) = prop && !self.points[j].pinned {
                        // Visual release follows the cage. Keep its lag from
                        // putting the fine surface back through a swinging prop.
                        *out = clear_prop(prop, *out, 0.024, sub(anchors[j], *out));
                    }
                }
                let local: Vec<_> = rendered
                    .iter()
                    .map(|&p| {
                        world_to_mesh_point(
                            p,
                            space.middle,
                            space.turn,
                            space.size,
                            mesh.middle(),
                            mesh.size(),
                        )
                    })
                    .collect();
                history.bones.par_extend(
                    (0..local.len())
                        .into_par_iter()
                        .with_min_len(48)
                        .map(|j| self.matrix(j, &local)),
                );
                if let Some(lamp) = hanging {
                    history.bones.push(sample.bones[lamp.joint]);
                }
                history.jumps.push(jump);
            }
        }
        Ok(history)
    }

    fn keep_skirt_width(&self, places: &mut [Vec3], width: &[f32], gradient: &mut [Vec3]) {
        gradient.fill([0.0; 3]);
        for (row, &rest) in self.skirt_rows.iter().zip(width) {
            let mut current = 0.0;
            for &[a, b] in &row.edges {
                let span = sub(places[b], places[a]);
                let length = dot(span, span).sqrt();
                let direction = scale(span, length.max(1e-8).recip());
                gradient[a] = sub(gradient[a], direction);
                gradient[b] = add(gradient[b], direction);
                current += length;
            }
            if current >= rest {
                continue;
            }
            let norm: f32 = row
                .free
                .iter()
                .map(|&i| dot(gradient[i], gradient[i]))
                .sum();
            let amount = (rest - current) / norm.max(1e-8);
            for &i in &row.free {
                places[i] = add(places[i], scale(gradient[i], amount));
            }
        }
    }

    fn sample_air(
        &self,
        places: &[Vec3],
        air: &mut [Vec3],
        wind: impl Fn(Vec3) -> Vec3 + Sync,
        broad_wind: bool,
    ) {
        let grid = broad_wind
            .then(|| {
                let (lo, hi) = places
                    .iter()
                    .zip(&self.points)
                    .filter(|(_, point)| !point.scarf)
                    .fold(
                        ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]),
                        |(lo, hi), (&p, _)| {
                            (
                                std::array::from_fn(|i| lo[i].min(p[i])),
                                std::array::from_fn(|i| hi[i].max(p[i])),
                            )
                        },
                    );
                if !lo[0].is_finite() {
                    return None;
                }
                // Sample long gusts on a garment-sized lattice. Local wind
                // sources and the narrow scarf retain exact point samples.
                let step = scale(sub(hi, lo), 0.5);
                let samples: [Vec3; 27] = std::array::from_fn(|i| {
                    wind(add(
                        lo,
                        [
                            step[0] * (i % 3) as f32,
                            step[1] * (i / 3 % 3) as f32,
                            step[2] * (i / 9) as f32,
                        ],
                    ))
                });
                Some((lo, step.map(|extent| extent.max(1e-8).recip()), samples))
            })
            .flatten();
        let sample = |(i, output): (usize, &mut Vec3)| {
            let p = places[i];
            if let Some((lo, scale, samples)) = &grid
                && !self.points[i].scarf
            {
                let t: Vec3 = std::array::from_fn(|axis| {
                    ((p[axis] - lo[axis]) * scale[axis]).clamp(0.0, 2.0)
                });
                let [x, y, z] = t.map(|v| usize::from(v >= 1.0));
                let [u, v, w] = [t[0] - x as f32, t[1] - y as f32, t[2] - z as f32];
                let plane = |z| {
                    let i = x + 3 * y + 9 * z;
                    mix(
                        mix(samples[i], samples[i + 1], u),
                        mix(samples[i + 3], samples[i + 4], u),
                        v,
                    )
                };
                *output = mix(plane(z), plane(z + 1), w);
            } else {
                *output = wind(p);
            }
        };
        if broad_wind {
            air.par_iter_mut()
                .enumerate()
                .with_min_len(32)
                .for_each(sample);
        } else {
            air.iter_mut().enumerate().for_each(sample);
        }
    }

    fn air_forces(
        &self,
        places: &[Vec3],
        velocity: &[Vec3],
        air: &[Vec3],
        air_mass: &[f32],
        body: &Posed<'_>,
        output: &mut [Vec3],
    ) {
        air_forces(&self.faces, places, velocity, air, air_mass, output,
            |i, center, source| !self.points[i].scarf && body.shades(center, source));
    }

    fn matrix(&self, j: usize, points: &[Vec3]) -> BoneMatrix {
        let p = points[j];
        if let Some(frame) = &self.axes[j] {
            // Fit to all incident edges. A single changing diagonal
            // shouldn't turn a patch of the fine mesh inside out.
            let [u, v] = frame
                .neighbours
                .iter()
                .fold([[0.0; 3]; 2], |[u, v], &(i, w)| {
                    let span = sub(points[i], p);
                    [add(u, scale(span, w[0])), add(v, scale(span, w[1]))]
                });
            let area = cross(u, v);
            if dot(area, area) > 1e-10 {
                return mul_bone(&frame_from_axes(p, u, v), &frame.inverse);
            }
        }
        self.translate(j, p)
    }

    fn trunk_up(&self, sample: &Sample, stretch: Vec3) -> Vec3 {
        let local = self.trunk_body.map_or([0.0, 0.0, 1.0], |index| {
            let b = &self.rig.body[index];
            sub(
                transform(&sample.bones[b.joint_b], b.point_b),
                transform(&sample.bones[b.joint_a], b.point_a),
            )
        });
        unit(
            rotate(
                sample.space.turn,
                std::array::from_fn(|i| local[i] * stretch[i]),
            ),
            [0.0, 0.0, 1.0],
        )
    }

    fn lap_guides(
        &self,
        anchors: &[Vec3],
        thighs: &[Thigh],
        up: Vec3,
        rest: &[Vec3],
        turn: Turn,
        guides: &mut [Option<(Vec3, Vec3, f32)>],
    ) {
        guides.fill(None);
        if thighs.len() < 2 || thighs.iter().any(|thigh| thigh.bend() < 0.9) {
            return;
        }
        let front = unit(rotate(turn, [0.0, 1.0, 0.0]), [0., 1., 0.]);
        for column in &self.front_columns {
            let seam = anchors[column[0]];
            let Some(thigh) = thighs
                .iter()
                .min_by(|a, b| a.track(seam, **a).0.total_cmp(&b.track(seam, **b).0))
            else {
                continue;
            };
            let forward = unit(sub(thigh.axis, scale(up, dot(thigh.axis, up))), front);
            let mut travel = 0.0;
            for (row, pair) in column.windows(2).take(7).enumerate() {
                let edge = sub(rest[pair[1]], rest[pair[0]]);
                travel += dot(edge, edge).sqrt();
                // Use the rest length along the cloth. The part that goes
                // into the initial descent is unavailable to travel forward.
                let ease = (travel / 0.12).min(1.0);
                let top = thigh.hip[2] + travel * thigh.axis[2] + thigh.radius + 0.018;
                let descent = ((seam[2] - top) * ease).clamp(0.0, travel * 0.75);
                let advance = (travel * travel - descent * descent).sqrt();
                let goal = add(seam, sub(scale(forward, advance), scale(up, descent)));
                let amount = [0.55, 0.65, 0.60, 0.48, 0.34, 0.23, 0.12][row];
                guides[pair[1]] = Some((goal, forward, amount));
            }
        }
    }

    fn keep_lap_order(
        &self,
        places: &mut [Vec3],
        anchors: &[Vec3],
        thighs: &[Thigh],
        up: Vec3,
        rest: &[Vec3],
        turn: Turn,
    ) {
        let front = rotate(turn, [0.0, 1.0, 0.0]);
        let seated = thighs.len() >= 2 && thighs.iter().all(|thigh| thigh.bend() > 0.9);
        for column in &self.front_columns {
            let seam = anchors[column[0]];
            if !seated {
                // In the standing coat, excess at the overlap can fall
                // downward. It cannot turn into a forward-facing pocket.
                for (row, &b) in column.iter().skip(1).take(4).enumerate() {
                    let allowed = dot(rotate(turn, sub(rest[b], rest[column[0]])), front)
                        + [0.009, 0.013, 0.019, 0.029][row];
                    let pouch = (dot(sub(places[b], seam), front) - allowed).max(0.0);
                    places[b] = sub(places[b], scale(front, pouch));
                }
                continue;
            }
            let Some(thigh) = thighs
                .iter()
                .min_by(|a, b| a.track(seam, **a).0.total_cmp(&b.track(seam, **b).0))
            else {
                continue;
            };
            let axis = unit(sub(thigh.axis, scale(up, dot(thigh.axis, up))), front);
            let normal = unit(sub(up, scale(thigh.axis, dot(up, thigh.axis))), up);
            for (row, pair) in column.windows(2).enumerate() {
                let [a, b] = [pair[0], pair[1]];
                let along = dot(sub(places[b], thigh.hip), thigh.axis);
                if along > dot(sub(thigh.knee, thigh.hip), thigh.axis) + 0.035 {
                    break;
                }
                let direction = if row < 2 && along < 0.05 {
                    unit(sub(axis, scale(normal, 0.6)), axis)
                } else {
                    axis
                };
                let folded = (0.002 - dot(sub(places[b], places[a]), direction)).max(0.0);
                if row == 0 {
                    places[b] = add(places[b], scale(direction, folded));
                } else {
                    places[a] = sub(places[a], scale(direction, 0.35 * folded));
                    places[b] = add(places[b], scale(direction, 0.65 * folded));
                }
            }
        }
    }

    fn keep_lap_facing(&self, places: &mut [Vec3], up: Vec3, side: Vec3) {
        for face in &self.lap_faces {
            let [a, b, c] = face.corners.map(|i| places[i]);
            // Rotating the coat from the belly onto the thighs turns
            // its front outwards toward the top of the lap.
            let normal = add(scale(side, face.normal[0]), scale(up, face.normal[1]));
            let area = dot(cross(sub(b, a), sub(c, a)), normal);
            let deficit = 0.025 * face.area - area;
            if deficit <= 0.0 {
                continue;
            }
            let mut gradients = [sub(b, c), sub(c, a), sub(a, b)].map(|edge| cross(edge, normal));
            for (i, gradient) in face.corners.into_iter().zip(&mut gradients) {
                if self.points[i].pinned {
                    *gradient = [0.0; 3];
                }
            }
            let norm = gradients.iter().map(|&g| dot(g, g)).sum::<f32>();
            let amount = (deficit / norm.max(1e-8)).min(0.35);
            for (i, gradient) in face.corners.into_iter().zip(gradients) {
                places[i] = add(places[i], scale(gradient, amount));
            }
        }
    }

    fn keep_below_seam(&self, places: &mut [Vec3], anchors: &[Vec3], up: Vec3) {
        for (place, point) in places.iter_mut().zip(&self.points) {
            if let Some(seam) = point.front_seam {
                let excess = (dot(sub(*place, anchors[seam]), up) - 0.01).max(0.0);
                *place = sub(*place, scale(up, excess));
            }
        }
    }

    fn thighs(&self, sample: &Sample, mesh: &Mesh) -> Vec<Thigh> {
        let space = sample.space;
        let world = |p| {
            mesh_to_world_point(
                p,
                space.middle,
                space.turn,
                space.size,
                mesh.middle(),
                mesh.size(),
            )
        };
        let size = rendom_mesh::safe_mesh_size(mesh.size());
        let stretch = (0..3)
            .map(|i| space.size[i].abs() / size[i])
            .fold(0.0, f32::max);
        self.thigh_bodies
            .iter()
            .map(|&i| {
                let b = &self.rig.body[i];
                let hip = world(transform(&sample.bones[b.joint_a], b.point_a));
                let knee = world(transform(&sample.bones[b.joint_b], b.point_b));
                Thigh {
                    joint: b.joint_a,
                    hip,
                    knee,
                    axis: unit(sub(knee, hip), [0.0, 0.0, -1.0]),
                    radius: b.radius * if b.mesh_units { stretch } else { 1.0 },
                }
            })
            .collect()
    }

    fn tethers(&self, lengths: &[f32]) -> Vec<(usize, f32)> {
        let n = self.points.len();
        let mut edges = vec![Vec::new(); n];
        for (edge, &length) in self.edges.iter().zip(lengths) {
            if edge.stiffness > 0.5 {
                let [a, b] = edge.ends;
                edges[a].push((b, length));
                edges[b].push((a, length));
            }
        }
        let mut model: Vec<_> = self
            .points
            .iter()
            .enumerate()
            .map(|(i, p)| (i, if p.pinned { 0.0 } else { f32::INFINITY }))
            .collect();
        let mut done = vec![false; n];
        // A point cannot be farther from the seam than the shortest rest
        // path through its own panel. A whole-panel tether transmits this
        // bound without waiting for each adjacent edge to propagate it.
        for _ in 0..n {
            let Some(i) = (0..n)
                .filter(|&i| !done[i])
                .min_by(|&a, &b| model[a].1.total_cmp(&model[b].1))
            else {
                break;
            };
            let (anchor, reachable) = model[i];
            if !reachable.is_finite() {
                break;
            }
            done[i] = true;
            for &(j, length) in &edges[i] {
                let through = reachable + length;
                if through < model[j].1 {
                    model[j] = (anchor, through);
                }
            }
        }
        model
    }

    fn protect_fine(
        &self,
        points: &mut [Vec3],
        sample: &Sample,
        mesh: &Mesh,
        body: &Posed<'_>,
        prop: Option<Capsule>,
        ground: f32,
        supports: &[(Support, WorldBox)],
        state: &mut [FineState],
        response: &mut Response,
        lap: &[Option<(Vec3, Vec3, f32)>],
        up: Vec3,
    ) {
        let space = sample.space;
        let local: Vec<_> = points
            .iter()
            .map(|&p| {
                world_to_mesh_point(
                    p,
                    space.middle,
                    space.turn,
                    space.size,
                    mesh.middle(),
                    mesh.size(),
                )
            })
            .collect();
        let skin: Vec<_> = (0..local.len())
            .into_par_iter()
            .with_min_len(48)
            .map(|i| self.matrix(i, &local))
            .collect();
        let joints = sample.bones.len();
        self.fine
            .par_iter()
            .zip(state.par_iter_mut())
            .with_min_len(32)
            .for_each(|(probe, state)| {
                let mut location = [0.0; 3];
                let mut weight_sq = 0.0;
                for (id, weight) in probe.weights.joints.into_iter().zip(probe.weights.weights) {
                    if weight == 0.0 {
                        continue;
                    }
                    weight_sq += weight * weight;
                    let id = id as usize;
                    let bone = if id < joints {
                        &sample.bones[id]
                    } else {
                        &skin[id - joints]
                    };
                    location = add(location, scale(transform(bone, probe.rest), weight));
                }
                let target = mesh_to_world_point(
                    location,
                    space.middle,
                    space.turn,
                    space.size,
                    mesh.middle(),
                    mesh.size(),
                );
                let before = state.previous.unwrap_or(target);
                let guide = sub(probe.rest, self.waist);
                let side = rotate(space.turn, unit([guide[0], guide[1], 0.0], [0., -1., 0.]));
                let hit = body.push(before, target, 0.004, probe.scarf);
                let thigh = hit.and_then(|hit| body.thigh(hit.face));
                let push = hit.map_or_else(
                    || body.recover(target, side, 0.004, probe.scarf),
                    |hit| {
                        let over_lap = probe
                            .weights
                            .joints
                            .into_iter()
                            .zip(probe.weights.weights)
                            .any(|(i, weight)| {
                                weight > 0.2
                                    && (i as usize) >= joints
                                    && lap[i as usize - joints].is_some()
                            });
                        if over_lap && thigh.is_none() {
                            slide_away_from_belly(hit.push, hit.normal, up)
                        } else {
                            hit.push
                        }
                    },
                );
                let mut outside = add(target, push);
                if let Some(prop) = prop {
                    outside = clear_prop(prop, outside, 0.009, scale(side, -1.0));
                }
                let body_limit = outside;
                for ((support, space), safe) in supports.iter().zip(&mut state.set) {
                    outside = keep_out(support, space, safe, outside, 0.004);
                }
                outside[2] = outside[2].max(ground + 0.004);
                let delta = sub(outside, target);
                state.previous = Some(outside);
                state.correction = (dot(delta, delta) >= 1e-12).then_some(FineCorrection {
                    delta,
                    weight_sq,
                    thigh,
                    on_set: outside != body_limit,
                    on_body: body_limit != target,
                });
            });
        // Keep the accumulation in mesh order so thread scheduling cannot
        // change the history's floating-point sums.
        for (probe, state) in self.fine.iter().zip(state) {
            let Some(FineCorrection {
                delta,
                weight_sq,
                thigh,
                on_set,
                on_body,
            }) = state.correction
            else {
                continue;
            };
            for (id, weight) in probe.weights.joints.into_iter().zip(probe.weights.weights) {
                let id = id as usize;
                if weight > 0.0 && id >= joints && !self.points[id - joints].pinned {
                    let pending = &mut response.pending[id - joints];
                    // A mostly sewn corner cannot be displaced in full
                    // by its small share of free cloth. Normalize by all
                    // its influences, then apply only to free particles.
                    pending.0 = add(pending.0, scale(delta, weight / weight_sq));
                    pending.1 += 1;
                    if let Some(thigh) = thigh {
                        response.thigh[id - joints] = Some(thigh);
                    }
                    response.on_set[id - joints] |= on_set;
                    response.on_body[id - joints] |= on_body;
                }
            }
        }
        response.apply(points);
    }

    fn translate(&self, j: usize, p: Vec3) -> BoneMatrix {
        let delta = sub(p, self.points[j].rest);
        let mut bone = IDENTITY_BONE;
        for axis in 0..3 {
            bone[axis][3] = delta[axis];
        }
        bone
    }

    fn approach(
        &self,
        first: &Sample,
        mesh: &Mesh,
        rest: &[Vec3],
        supports: &[(Support, WorldBox)],
        initial: Vec3,
    ) -> Vec3 {
        let outside = |offset| {
            rest.iter().all(|&point| {
                supports.iter().all(|(support, space)| {
                    let push = support.correction(space, add(point, offset));
                    dot(push, push) <= CLEARANCE * CLEARANCE
                })
            })
        };
        if outside(initial) {
            return initial;
        }
        let pose = self.rig.pose(first, mesh);
        let reach = self
            .rig
            .body
            .iter()
            .zip(pose.capsules)
            .filter(|(bone, _)| {
                bone.role == Region::Leg && bone.point_a[2] - bone.point_b[2] > 0.25
            })
            .map(|(_, capsule)| {
                let [x, y, _] = sub(capsule.b, capsule.a);
                [x, y, 0.0]
            })
            .fold([0.0; 3], add);
        let steps = (dot(reach, reach).sqrt() / (2.0 * CLEARANCE)).floor() as usize;
        let forward = unit(reach, [0.0; 3]);
        (1..=steps)
            .map(|i| add(initial, scale(forward, i as f32 * CLEARANCE)))
            .find(|&offset| outside(offset))
            .unwrap_or(initial)
    }

    fn footprint(&self, sample: &Sample, mesh: &Mesh) -> Option<Vec3> {
        let skeleton = mesh.skeleton.as_ref()?;
        let space = sample.space;
        let mut count = 0;
        let mut feet = [0.0; 3];
        for body in &self.rig.body {
            if body.role != Region::Leg || !skeleton.joints[body.joint_b].name.starts_with("foot") {
                continue;
            }
            let p = transform(&sample.bones[body.joint_b], body.point_b);
            let p = mesh_to_world_point(
                p,
                space.middle,
                space.turn,
                space.size,
                mesh.middle(),
                mesh.size(),
            );
            feet = add(feet, [p[0], p[1], 0.0]);
            count += 1;
        }
        (count > 0).then(|| scale(feet, 1.0 / count as f32))
    }

    fn hip_drop(&self, rest: &Sample, first: &Sample, mesh: &Mesh) -> f32 {
        let Some(index) = self.rig.body.iter().position(|b| b.role == Region::Trunk) else {
            return 0.0;
        };
        (self.rig.pose(rest, mesh).capsules[index].a[2]
            - self.rig.pose(first, mesh).capsules[index].a[2])
            .max(0.0)
    }

    fn contacts(&self, scale: f32, supports: usize) -> Vec<Contact> {
        // Finish a sweep on the vertices, after the edge and face supports
        // have moved them.
        let faces = self.faces.iter().map(|&face| (face, 3));
        let sides = self.sides.iter().map(|&[a, b]| ([a, b, a], 2));
        let vertices = (0..self.points.len()).map(|i| ([i; 3], 1));
        faces
            .chain(sides)
            .chain(vertices)
            .filter_map(|(ids, len)| {
                let free = ids.map(|i| !self.points[i].pinned);
                let movable = free[..len].iter().filter(|&&free| free).count();
                if movable == 0 {
                    return None;
                }
                let margin = ids[..len]
                    .iter()
                    .map(|&i| self.points[i].margin)
                    .fold(0., f32::max)
                    * scale;
                Some(Contact {
                    ids,
                    len,
                    free,
                    movable,
                    margin,
                    scarf: self.points[ids[0]].scarf,
                    guide: {
                        let relative = sub(self.points[ids[0]].rest, self.waist);
                        unit([relative[0], relative[1], 0.0], [0., -1., 0.])
                    },
                    exterior: None,
                    body_face: None,
                    body_thigh: None,
                    carrier: [0.0; 3],
                    safe: vec![None; supports],
                    plane: None,
                    set_plane: None,
                    push: [0.0; 3],
                    on_set: false,
                    on_body: false,
                })
            })
            .collect()
    }
}

fn clear_prop(prop: Capsule, point: Vec3, margin: f32, fallback: Vec3) -> Vec3 {
    let axis = prop.nearest(point);
    let offset = sub(point, axis);
    let limit = prop.radius + margin;
    if dot(offset, offset) < limit * limit {
        add(axis, scale(unit(offset, unit(fallback, [1.0, 0.0, 0.0])), limit))
    } else {
        point
    }
}

struct Contact {
    ids: [usize; 3],
    len: usize,
    free: [bool; 3],
    movable: usize,
    margin: f32,
    scarf: bool,
    guide: Vec3,
    exterior: Option<Vec3>,
    body_face: Option<usize>,
    body_thigh: Option<usize>,
    carrier: Vec3,
    safe: Vec<Option<Vec3>>,
    plane: Option<(Vec3, f32)>,
    set_plane: Option<(Vec3, f32)>,
    push: Vec3,
    on_set: bool,
    on_body: bool,
}

fn blend_seam(body: SkinWeight, sheet: SkinWeight, share: f32) -> SkinWeight {
    let mut influences: [(u16, f32); 8] = std::array::from_fn(|i| {
        if i < 4 {
            (body.joints[i], body.weights[i] * (1.0 - share))
        } else {
            (sheet.joints[i - 4], sheet.weights[i - 4] * share)
        }
    });
    influences.sort_by(|a, b| b.1.total_cmp(&a.1));
    let total: f32 = influences[..4].iter().map(|(_, w)| w).sum();
    SkinWeight {
        joints: std::array::from_fn(|i| influences[i].0),
        weights: std::array::from_fn(|i| influences[i].1 / total),
    }
}

struct Response {
    pending: Vec<(Vec3, u32)>,
    travel: Vec<Vec3>,
    carrier: Vec<(Vec3, u32)>,
    thigh: Vec<Option<usize>>,
    on_set: Vec<bool>,
    on_body: Vec<bool>,
    correction_distance: Vec<f32>,
    limit_trapped: bool,
}

impl Response {
    fn new(count: usize) -> Self {
        Self {
            pending: vec![([0.0; 3], 0); count],
            travel: vec![[0.0; 3]; count],
            carrier: vec![([0.0; 3], 0); count],
            thigh: vec![None; count],
            on_set: vec![false; count],
            on_body: vec![false; count],
            correction_distance: vec![0.0; count],
            limit_trapped: false,
        }
    }

    fn apply(&mut self, points: &mut [Vec3]) {
        for (i, ((point, correction), travel)) in points
            .iter_mut()
            .zip(&mut self.pending)
            .zip(&mut self.travel)
            .enumerate()
        {
            if correction.1 > 0 {
                let mut delta = scale(correction.0, (correction.1 as f32).recip());
                if self.limit_trapped {
                    let mut distance = dot(delta, delta).sqrt();
                    if self.on_set[i] && self.on_body[i] {
                        let available = (DT - self.correction_distance[i]).max(0.0);
                        if distance > available {
                            delta = scale(delta, available / distance);
                            distance = available;
                        }
                    }
                    self.correction_distance[i] += distance;
                }
                *point = add(*point, delta);
                *travel = add(*travel, delta);
                *correction = ([0.0; 3], 0);
            }
        }
    }
}

fn project_edge(points: &mut [Vec3], [a, b]: [usize; 2], length: f32, stiffness: f32, [wa, wb]: [f32; 2]) {
    let delta = sub(points[b], points[a]);
    let distance = dot(delta, delta).sqrt();
    let correction = scale(delta,
        stiffness * (distance - length) / (distance.max(1e-8) * (wa + wb).max(1.0)));
    points[a] = add(points[a], scale(correction, wa));
    points[b] = sub(points[b], scale(correction, wb));
}

fn air_forces(
    faces: &[[usize; 3]], places: &[Vec3], velocity: &[Vec3], air: &[Vec3],
    air_mass: &[f32], output: &mut [Vec3], shaded: impl Fn(usize, Vec3, Vec3) -> bool,
) {
    for &face in faces {
        let [a, b, c] = face.map(|i| places[i]);
        let normal = cross(sub(b, a), sub(c, a));
        let area = dot(normal, normal).sqrt();
        if area <= 1e-10 { continue; }
        let normal = scale(normal, area.recip());
        let relative = face.iter().copied().fold([0.0; 3], |sum, i| {
            add(sum, sub(air[i], scale(velocity[i], DT.recip())))
        });
        let relative = scale(relative, 1.0 / 3.0);
        let speed = dot(relative, relative).sqrt();
        let relative = scale(relative, 25.0 / speed.max(25.0));
        let across = dot(relative, normal);
        let tangent = sub(relative, scale(normal, across));
        let source = if across > 0.0 { scale(normal, -1.0) } else { normal };
        let center = scale(add(a, add(b, c)), 1.0 / 3.0);
        let across = if across.abs() > 0.05 && shaded(face[0], center, source) { 0.0 } else { across };
        let force = add(scale(normal, across * across.abs()), scale(tangent, 0.1 * dot(tangent, tangent).sqrt()));
        for i in face {
            output[i] = add(output[i], scale(force, area * air_mass[i]));
        }
    }
}

fn solve_contact(
    contacts: &mut [Contact],
    points: &mut [Vec3],
    before: &[Vec3],
    body: Option<&Posed<'_>>,
    ground: f32,
    supports: &[(Support, WorldBox)],
    response: &mut Response,
    lap: &[Option<(Vec3, Vec3, f32)>],
    up: Vec3,
    refresh_all: bool,
    refresh_scarf: bool,
    recover: Option<Turn>,
) {
    let samples = contacts.partition_point(|c| c.len > 1);
    let (cells, vertices) = contacts.split_at_mut(samples);
    for batch in [cells, vertices] {
        let query = |contact: &mut Contact| {
            if contact.movable == 0 {
                contact.push = [0.0; 3];
                return;
            }
            let refresh = refresh_all || (refresh_scarf && contact.scarf);
            let ids = &contact.ids[..contact.len];
            let over_lap = !contact.scarf && ids.iter().any(|&i| lap[i].is_some());
            // The clearance for the loose hem accounts for the full
            // separation between fine cloth and cage. At the lap the
            // skin is additionally checked directly by the fine probes.
            let body_margin = if over_lap {
                contact.margin.min(0.026)
            } else {
                contact.margin
            };
            let separate = |push, normal, above_thigh| {
                if over_lap && above_thigh {
                    slide_away_from_belly(push, normal, up)
                } else {
                    push
                }
            };
            let center = |p: &[Vec3]| {
                scale(
                    ids.iter().fold([0.; 3], |v, &i| add(v, p[i])),
                    (ids.len() as f32).recip(),
                )
            };
            let target = center(points);
            let mut resolved = None;
            if refresh && let Some(body) = body {
                let old = center(before);
                let hit = body
                    .push(old, target, body_margin, contact.scarf)
                    .or_else(|| {
                        contact
                            .body_face
                            .and_then(|face| body.follow(face, old, target, body_margin))
                    });
                contact.body_face = hit.map(|hit| hit.face);
                contact.body_thigh = hit.and_then(|hit| body.thigh(hit.face));
                contact.carrier = hit.map_or([0.0; 3], |hit| hit.travel);
                let mut push = hit.map_or([0.0; 3], |hit| {
                    separate(hit.push, hit.normal, contact.body_thigh.is_none())
                });
                if dot(push, push) > 1e-12 {
                    contact.exterior = hit.map(|hit| hit.normal);
                } else if let Some(turn) = recover
                    && contact.len == 1
                {
                    let direction = contact
                        .exterior
                        .unwrap_or_else(|| rotate(turn, contact.guide));
                    push = body.recover(target, direction, body_margin, contact.scarf);
                }
                contact.plane = (dot(push, push) > 1e-12).then(|| {
                    let normal = hit.map_or_else(|| unit(push, contact.guide), |hit| hit.normal);
                    (normal, dot(normal, add(target, push)))
                });
                resolved = Some(add(target, push));
            }
            let mut outside = resolved.unwrap_or_else(|| {
                contact.plane.map_or(target, |(normal, limit)| {
                    add(
                        target,
                        separate(
                            scale(normal, (limit - dot(normal, target)).max(0.0)),
                            normal,
                            contact.body_thigh.is_none(),
                        ),
                    )
                })
            });
            let body_limit = outside;
            if refresh {
                let from = outside;
                for ((support, space), safe) in supports.iter().zip(&mut contact.safe) {
                    if body.is_none() && safe.is_none() {
                        outside = add(outside, support.correction_for(space, outside, contact.margin));
                    }
                    outside = keep_out(support, space, safe, outside, contact.margin);
                }
                let push = sub(outside, from);
                contact.set_plane = (dot(push, push) > 1e-12).then(|| {
                    let normal = unit(push, [0.0; 3]);
                    (normal, dot(normal, outside))
                });
            } else if let Some((normal, limit)) = contact.set_plane {
                outside = add(
                    outside,
                    scale(normal, (limit - dot(normal, outside)).max(0.0)),
                );
            }
            outside[2] = outside[2].max(ground + contact.margin);
            let push = scale(
                sub(outside, target),
                ids.len() as f32 / contact.movable as f32,
            );
            contact.push = push;
            contact.on_set = outside != body_limit;
            contact.on_body = body_limit != target;
        };
        // Refresh does the triangle queries. The intervening stretch
        // passes only project against the planes we already found.
        if refresh_all || refresh_scarf {
            batch.par_iter_mut().with_min_len(32).for_each(query);
        } else {
            batch.iter_mut().for_each(query);
        }
        for contact in batch {
            let push = contact.push;
            if dot(push, push) > 1e-12 {
                for (&i, &free) in contact.ids[..contact.len].iter().zip(&contact.free) {
                    if free {
                        let pending = &mut response.pending[i];
                        pending.0 = add(pending.0, push);
                        pending.1 += 1;
                        if contact.body_face.is_some() {
                            let carried = &mut response.carrier[i];
                            carried.0 = add(carried.0, contact.carrier);
                            carried.1 += 1;
                        }
                        if let Some(thigh) = contact.body_thigh {
                            response.thigh[i] = Some(thigh);
                        }
                        response.on_set[i] |= contact.on_set;
                        response.on_body[i] |= contact.on_body;
                    }
                }
            }
        }
        response.apply(points);
    }
}

fn slide_away_from_belly(push: Vec3, normal: Vec3, up: Vec3) -> Vec3 {
    let towards_up = dot(normal, up);
    let lift = dot(push, up);
    let outward = sub(normal, scale(up, towards_up));
    let square = dot(outward, outward);
    if lift <= 0.0 || towards_up < 0.25 || square < 0.36 {
        return push;
    }
    // Preserve separation along the contact normal while spending
    // the correction on outward travel instead of lifting a fold.
    let up_to_slide = (0.9 * lift).min(0.025);
    add(
        sub(push, scale(up, up_to_slide)),
        scale(outward, up_to_slide * towards_up / square),
    )
}

fn keep_out(
    support: &Support,
    space: &WorldBox,
    safe: &mut Option<Vec3>,
    point: Vec3,
    margin: f32,
) -> Vec3 {
    let correction = |p| support.correction_for(space, p, margin);
    let clear = |p| {
        let push = correction(p);
        dot(push, push) < 1e-10
    };
    let Some(previous) = *safe else {
        if clear(point) {
            *safe = Some(point);
        }
        return point;
    };
    let middle = scale(add(previous, point), 0.5);
    let mut inside = if !clear(middle) {
        middle
    } else if !clear(point) {
        point
    } else {
        *safe = Some(point);
        return point;
    };
    if !clear(previous) {
        // A named support may have moved. Use its surface to update the
        // formerly safe side before following the contact.
        let p = add(previous, correction(previous));
        *safe = Some(p);
        return p;
    }
    let mut outside = previous;
    for _ in 0..8 {
        let half = scale(add(inside, outside), 0.5);
        if clear(half) {
            outside = half;
        } else {
            inside = half;
        }
    }
    let reverse = unit(
        sub(outside, inside),
        unit(sub(previous, point), [0., 0., 1.]),
    );
    let outward = unit(correction(inside), reverse);
    if dot(outward, reverse) > 0.0 {
        let slide = add(
            point,
            scale(outward, dot(sub(outside, point), outward).max(0.0)),
        );
        if clear(slide) {
            *safe = Some(slide);
            return slide;
        }
    }
    *safe = Some(outside);
    outside
}
