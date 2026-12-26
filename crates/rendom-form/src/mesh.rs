//! Fewer triangles, and a normal for each side of an edge.

use crate::contour::{Surface, normals};
use crate::measure::Near;
use crate::Form;
use meshopt::{SimplifyOptions, VertexDataAdapter};
use rayon::prelude::*;
use rendom_core::Error;
use rendom_core::math::{Vec3, add, cross, dot, scale, sub};
use std::collections::HashMap;

/// Triangles with normals. A corner on an edge stands there once for each side.
#[derive(Debug, Clone, Default)]
pub struct Mesh {
    /// Places of the corners, in metres.
    pub places: Vec<Vec3>,
    /// Outward, one for each corner.
    pub normals: Vec<Vec3>,
    /// Linear light, one for each corner, or none at all.
    pub colours: Vec<Vec3>,
    /// `pattern_point` from the distance function, one for each corner, or none at all (`--pattern`).
    pub patterns: Vec<Vec3>,
    /// Three corners for each triangle, against the clock seen from outside.
    pub corners: Vec<[u32; 3]>,
    /// For each corner: it closes the thing where another begins, or where its box ends.
    pub(crate) cut: Vec<bool>,
}

impl Mesh {
    /// Lowest and highest corner.
    pub fn space(&self) -> [Vec3; 2] {
        let start = [[f32::MAX; 3], [f32::MIN; 3]];
        self.places.iter().fold(start, |[low, high], place| {
            [std::array::from_fn(|i| low[i].min(place[i])), std::array::from_fn(|i| high[i].max(place[i]))]
        })
    }

    /// Edges that do not go there and back equally often: 0 in a closed surface.
    pub fn open_edges(&self) -> usize {
        let mut known: HashMap<[u32; 3], u32> = HashMap::new();
        let place = |corner: u32, known: &mut HashMap<[u32; 3], u32>| {
            let next = known.len() as u32;
            *known.entry(self.places[corner as usize].map(f32::to_bits)).or_insert(next)
        };
        let mut edges: HashMap<(u32, u32), i32> = HashMap::new();
        for corners in &self.corners {
            let at = corners.map(|corner| place(corner, &mut known));
            for i in 0..3 {
                let (a, b) = (at[i], at[(i + 1) % 3]);
                *edges.entry((a.min(b), a.max(b))).or_default() += if a < b { 1 } else { -1 };
            }
        }
        edges.values().filter(|count| **count != 0).count()
    }
}

/// Takes corners away while the surface moves by no more than `keep` metres, and while no normal turns by more than `turn`
/// degrees: on a large triangle a normal that is a little wrong is seen sooner than a place that is, most of all by a look
/// that paints light in bands. What the simplifier says of normals is a mean, so each triangle that was there before is
/// looked up on the new ones, and where its normal is not found its corners stay and all is done again.
pub(crate) fn fewer(mesh: &Mesh, keep: f32, turn: f32, cell: f32) -> Mesh {
    if keep <= 0.0 {
        return mesh.clone();
    }
    let mut stay = vec![false; mesh.places.len()];
    let least = turn.to_radians().cos();
    // all corners at one place stay together
    let mut same: HashMap<[u32; 3], Vec<u32>> = HashMap::new();
    for (i, place) in mesh.places.iter().enumerate() {
        same.entry(place.map(f32::to_bits)).or_default().push(i as u32);
    }
    // lock vertices sitting on a pattern_point jump so simplification never bridges across a band seam
    if !mesh.patterns.is_empty() {
        for group in same.values() {
            if group.len() > 1 {
                let first = mesh.patterns[group[0] as usize];
                let jumps = group[1..].iter().any(|&i| pat_dist(first, mesh.patterns[i as usize]) > 0.05);
                if jumps {
                    for &i in group {
                        stay[i as usize] = true;
                    }
                }
            }
        }
    }
    for _ in 0..ROUNDS {
        let less = once(mesh, keep, &stay);
        let near = Near::new(&less, 2.0 * cell);
        let turned: Vec<&[u32; 3]> = mesh
            .corners
            .par_iter()
            .filter(|corners| {
                let [a, b, c] = corners.map(|i| mesh.places[i as usize]);
                let flat = cross(sub(b, a), sub(c, a));
                // a sliver has no side of its own
                if dot(flat, flat).sqrt() < 0.05 * cell * cell || corners.iter().all(|i| stay[*i as usize]) {
                    return false;
                }
                let normal = unit(corners.iter().fold([0.0; 3], |sum, i| add(sum, mesh.normals[*i as usize])));
                let middle = scale(add(a, add(b, c)), 1.0 / 3.0);
                near.likeness(middle, normal, 2.0 * keep) < least
            })
            .collect();
        let mut more = false;
        for i in turned.iter().copied().flatten() {
            for i in &same[&mesh.places[*i as usize].map(f32::to_bits)] {
                more |= !std::mem::replace(&mut stay[*i as usize], true);
            }
        }
        if !more {
            return less;
        }
    }
    once(mesh, keep, &stay)
}

/// Times the saving is done again.
const ROUNDS: usize = 6;

fn once(mesh: &Mesh, keep: f32, stay: &[bool]) -> Mesh {
    let indices: Vec<u32> = mesh.corners.as_flattened().to_vec();
    let places = VertexDataAdapter::new(bytemuck::cast_slice(&mesh.places), 12, 0).expect("three floats for each corner");
    // a normal may be six degrees off, a colour a twentieth of the brightest one, a pattern_point by keep
    let bright = mesh.colours.as_flattened().iter().copied().fold(1e-6, f32::max);
    let mut weights = vec![10.0 * keep; 3];
    if !mesh.colours.is_empty() {
        weights.extend([20.0 * keep / bright; 3]);
    }
    if !mesh.patterns.is_empty() {
        weights.extend([1.0; 3]);
    }
    let values: Vec<f32> = if mesh.colours.is_empty() && mesh.patterns.is_empty() {
        mesh.normals.as_flattened().to_vec()
    } else {
        let mut out = Vec::with_capacity(mesh.places.len() * weights.len());
        for i in 0..mesh.places.len() {
            out.extend_from_slice(&mesh.normals[i]);
            if !mesh.colours.is_empty() {
                out.extend_from_slice(&mesh.colours[i]);
            }
            if !mesh.patterns.is_empty() {
                out.extend_from_slice(&mesh.patterns[i]);
            }
        }
        out
    };
    let kept = meshopt::simplify_with_attributes_and_locks(
        &indices,
        &places,
        &values,
        &weights,
        4 * weights.len(),
        stay,
        0,
        keep,
        SimplifyOptions::ErrorAbsolute | SimplifyOptions::Permissive,
        None,
    );
    // Each corner of a triangle takes the normal that fits it, out of all that the function has given at this place: the
    // triangles of two sides may have come to share one.
    let key = |place: Vec3| place.map(f32::to_bits);
    let mut given: HashMap<[u32; 3], Vec<u32>> = HashMap::new();
    for (i, place) in mesh.places.iter().enumerate() {
        given.entry(key(*place)).or_default().push(i as u32);
    }
    let mut less = Mesh::default();
    let mut there: HashMap<[u32; 3], Vec<u32>> = HashMap::new();
    let mut faces: Vec<([u32; 3], Vec3)> = kept
        .as_chunks::<3>()
        .0
        .iter()
        .map(|three| {
            let [a, b, c] = three.map(|i| mesh.places[i as usize]);
            (*three, cross(sub(b, a), sub(c, a)))
        })
        .collect();
    // the large ones first, so that a sliver finds the sides that are there
    faces.sort_by(|a, b| dot(b.1, b.1).total_cmp(&dot(a.1, a.1)));
    for (three, normal) in faces {
        let flat = unit(normal);
        let [pa, pb, pc] = three.map(|i| mesh.places[i as usize]);
        let longest_sq = [sub(pb, pa), sub(pc, pb), sub(pa, pc)]
            .into_iter()
            .map(|e| dot(e, e))
            .fold(0.0f32, f32::max);
        // a needle along an edge (altitude narrower than a quarter of keep) has an accidental geometric normal
        let sliver = dot(normal, normal) < (0.25 * keep.max(1e-9)).powi(2) * longest_sq
            || dot(normal, normal).sqrt() < 1e-3 * keep.max(1e-9);
        let mut best_from = [0u32; 3];
        let mut best_n = [[0.0f32; 3]; 3];
        if !mesh.patterns.is_empty() {
            let normal_of = |i: u32| mesh.normals[i as usize];
            let like = |a: &u32, b: &u32| dot(normal_of(*a), flat).total_cmp(&dot(normal_of(*b), flat));
            let cands: [&[u32]; 3] = three.map(|old| given[&key(mesh.places[old as usize])].as_slice());
            let has_split = |cs: &[u32]| cs.len() > 1 && cs[1..].iter().any(|&c| pat_dist(mesh.patterns[cs[0] as usize], mesh.patterns[c as usize]) > 0.05);
            let ref_pat = (0..3).find(|&k| !has_split(cands[k])).map(|k| mesh.patterns[cands[k][0] as usize]);
            if let Some(target) = ref_pat {
                for k in 0..3 {
                    let min_d = cands[k]
                        .iter()
                        .map(|&c| pat_dist(mesh.patterns[c as usize], target))
                        .fold(f32::MAX, f32::min);
                    let from = cands[k]
                        .iter()
                        .copied()
                        .filter(|&c| pat_dist(mesh.patterns[c as usize], target) <= min_d + 0.05)
                        .max_by(like)
                        .unwrap_or(three[k]);
                    best_from[k] = from;
                    best_n[k] = normal_of(from);
                }
            } else {
                // all three corners sit on a pattern jump seam: pick one consistent side across all three corners
                let mut best_score = (f32::MAX, f32::NEG_INFINITY);
                best_from = three;
                for &a in cands[0] {
                    for &b in cands[1] {
                        let dab = pat_dist(mesh.patterns[a as usize], mesh.patterns[b as usize]);
                        for &c in cands[2] {
                            let spread = dab
                                .max(pat_dist(mesh.patterns[b as usize], mesh.patterns[c as usize]))
                                .max(pat_dist(mesh.patterns[c as usize], mesh.patterns[a as usize]));
                            let align = dot(normal_of(a), flat) + dot(normal_of(b), flat) + dot(normal_of(c), flat);
                            if spread + 0.05 < best_score.0 || ((spread - best_score.0).abs() <= 0.05 && align > best_score.1) {
                                best_score = (spread, align);
                                best_from = [a, b, c];
                            }
                        }
                    }
                }
                for k in 0..3 {
                    best_n[k] = normal_of(best_from[k]);
                }
            }
        } else {
            for (k, &old) in three.iter().enumerate() {
                let place = mesh.places[old as usize];
                let normal_of = |i: u32| mesh.normals[i as usize];
                let like = |a: &u32, b: &u32| dot(normal_of(*a), flat).total_cmp(&dot(normal_of(*b), flat));
                let from = given[&key(place)].iter().copied().max_by(like).unwrap_or(old);
                best_from[k] = from;
                best_n[k] = normal_of(from);
            }
        }
        let flat_corners = best_n.iter().filter(|n| dot(**n, flat) > 0.985).count();
        less.corners.push(std::array::from_fn(|k| {
            let old = three[k];
            let from = best_from[k];
            let place = mesh.places[old as usize];
            let own = there.entry(key(place)).or_default();
            // 0.85 (31.8 deg): separates a 45-degree chamfer normal (0.707) leaked onto a flat face (other two corners flat) from smooth curvature
            let leaked = flat_corners >= 2 && dot(best_n[k], flat) < 0.85;
            let best = if !sliver && (dot(best_n[k], flat) < 0.5 || leaked) { flat } else { best_n[k] };
            let pat = mesh.patterns.get(from as usize).copied();
            let same_pat = |i: u32| pat.is_none_or(|p| pat_dist(less.patterns[i as usize], p) < 1e-4);
            let known = own.iter().copied().find(|i| dot(less.normals[*i as usize], best) > 0.9998 && same_pat(*i));
            let known = known.or_else(|| own.iter().copied().find(|i| same_pat(*i)).filter(|_| sliver));
            known.unwrap_or_else(|| {
                less.places.push(place);
                less.normals.push(best);
                less.colours.extend(mesh.colours.get(from as usize));
                less.patterns.extend(pat);
                less.cut.push(mesh.cut[old as usize]);
                own.push(less.places.len() as u32 - 1);
                less.places.len() as u32 - 1
            })
        }));
    }
    less
}

fn unit(v: Vec3) -> Vec3 {
    let long = dot(v, v).sqrt();
    if long > 1e-12 { scale(v, 1.0 / long) } else { [0.0; 3] }
}

fn pat_dist(a: Vec3, b: Vec3) -> f32 {
    let d = sub(a, b);
    dot(d, d).sqrt()
}

/// True when two `pattern_point` values jump discontinuously (e.g. a band index `k` or `10 * who`) rather than
/// varying smoothly over the distance `d_world` between their probe positions.
fn pat_jumps(a: Vec3, b: Vec3, pa: Vec3, pb: Vec3) -> bool {
    pat_dist(a, b) > 8.0 * pat_dist(pa, pb) + 0.05
}

/// Asks the function for the normals (and optional `pattern_point`). A little way into each triangle it is known on
/// which side of an edge or pattern jump one stands.
pub(crate) fn with_normals(
    form: &mut dyn Form,
    surface: &Surface,
    pattern: Option<crate::Patterner>,
    cell: f32,
) -> Result<Mesh, Error> {
    let fine = surface.fine;
    let place = |corner: u32| surface.places[corner as usize];
    let (mut faces, mut areas) = (Vec::new(), Vec::new());
    let mut into = Vec::new();
    let mut into_pat = Vec::new();
    let want_pat = pattern.is_some();
    for corners in &surface.corners {
        let [a, b, c] = corners.map(place);
        let normal = cross(sub(b, a), sub(c, a));
        faces.push(unit(normal));
        areas.push(0.5 * dot(normal, normal).sqrt());
        let cell_here = if surface.sizes.is_empty() {
            cell
        } else {
            corners.iter().map(|i| surface.sizes[*i as usize]).fold(f32::MAX, f32::min)
        };
        let middle = scale(add(a, add(b, c)), 1.0 / 3.0);
        let pat_step = (0.05 * cell_here).min(0.002);
        for at in [a, b, c] {
            let way = sub(middle, at);
            let long = dot(way, way).sqrt();
            into.push(add(at, scale(way, (0.35 * cell_here / long.max(1e-9)).min(0.6))));
            if want_pat {
                into_pat.push(add(at, scale(way, (pat_step / long.max(1e-9)).min(0.35))));
            }
        }
    }
    let flat: Vec<Vec3> = faces.iter().flat_map(|flat| [*flat; 3]).collect();
    let of_corners = normals(form, &into, &flat, cell, fine)?;
    let (mut pat_corners, pat_places) = if let Some(ask_pat) = pattern {
        let n_into = into_pat.len();
        let mut ask = Vec::with_capacity(n_into + surface.places.len());
        ask.extend_from_slice(&into_pat);
        ask.extend_from_slice(&surface.places);
        let all = ask_pat(&ask)?;
        let mut pc = all[..n_into].to_vec();
        let pp = all[n_into..].to_vec();
        // A triangle that straddles a pattern jump must not linearly interpolate across the jump:
        // snap its minority corner to the closest agreeing corner so the jump falls cleanly on a triangle edge.
        for f in 0..surface.corners.len() {
            let base = 3 * f;
            let ps = [pc[base], pc[base + 1], pc[base + 2]];
            let qs = [into_pat[base], into_pat[base + 1], into_pat[base + 2]];
            let jump = |i: usize, j: usize| pat_dist(ps[i], ps[j]) > 4.0 * pat_dist(qs[i], qs[j]) + 0.05;
            let (j01, j12, j20) = (jump(0, 1), jump(1, 2), jump(2, 0));
            if j01 || j12 || j20 {
                let snap = |bad: usize, a: usize, b: usize| {
                    if pat_dist(qs[bad], qs[a]) <= pat_dist(qs[bad], qs[b]) { ps[a] } else { ps[b] }
                };
                if !j01 && j12 && j20 {
                    pc[base + 2] = snap(2, 0, 1);
                } else if !j12 && j01 && j20 {
                    pc[base] = snap(0, 1, 2);
                } else if !j20 && j01 && j12 {
                    pc[base + 1] = snap(1, 0, 2);
                } else {
                    // all three jumped: pin all three to the first corner so no midpoint value is invented
                    pc[base + 1] = ps[0];
                    pc[base + 2] = ps[0];
                }
            }
        }
        (pc, pp)
    } else {
        (Vec::new(), Vec::new())
    };
    let mut flat = vec![[0.0; 3]; surface.places.len()];
    for ((corners, face), area) in surface.corners.iter().zip(&faces).zip(&areas) {
        corners.iter().for_each(|i| flat[*i as usize] = add(flat[*i as usize], scale(*face, *area)));
    }
    flat.iter_mut().for_each(|flat| *flat = unit(*flat));
    let of_places = normals(form, &surface.places, &flat, cell, fine)?;
    let mut around: Vec<Vec<(u32, u8)>> = vec![Vec::new(); surface.places.len()];
    for (i, corners) in surface.corners.iter().enumerate() {
        for (k, corner) in corners.iter().enumerate() {
            around[*corner as usize].push((i as u32, k as u8));
        }
    }
    let mut mesh = Mesh { corners: surface.corners.clone(), ..Mesh::default() };
    for (at, own) in around.iter().enumerate() {
        // the function's word counts while it is not against the triangle itself
        let normals: Vec<Vec3> = own
            .iter()
            .map(|(face, k)| {
                let (flat, said) = (faces[*face as usize], unit(of_corners[3 * *face as usize + *k as usize]));
                // that of a sliver is an accident
                let sliver = areas[*face as usize] < 0.01 * fine * fine;
                if surface.cut[at] || (dot(flat, said) < 0.1 && !sliver) { flat } else { said }
            })
            .collect();
        let mut sides: Vec<Vec3> = Vec::new();
        let mut max_areas: Vec<f32> = Vec::new();
        let mut of = Vec::new();
        // the large ones first: they have asked farthest from the edges
        let mut seeds: Vec<Vec3> = Vec::new();
        let mut pat_seeds: Vec<(Vec3, Vec3)> = Vec::new();
        let mut pat_sums: Vec<(Vec3, f32)> = Vec::new();
        let area = |n: &usize| areas[own[*n].0 as usize];
        let mut order: Vec<usize> = (0..own.len()).collect();
        order.sort_by(|a, b| area(b).total_cmp(&area(a)));
        of.resize(own.len(), 0);
        for n in order {
            let normal = normals[n];
            let idx = 3 * own[n].0 as usize + own[n].1 as usize;
            // 25 degrees: separates sharp bevels/creases (e.g. a 45-degree chamfer) from smooth curvature across one cell;
            // a pattern_point jump splits the vertex like a crease even on a flat face
            let near = seeds.iter().enumerate().position(|(s, seed)| {
                dot(*seed, normal) > 0.906
                    && (!want_pat || !pat_jumps(pat_seeds[s].0, pat_corners[idx], pat_seeds[s].1, into_pat[idx]))
            });
            let side = near.unwrap_or_else(|| {
                seeds.push(normal);
                sides.push([0.0; 3]);
                max_areas.push(0.0);
                if want_pat {
                    pat_seeds.push((pat_corners[idx], into_pat[idx]));
                    pat_sums.push(([0.0; 3], 0.0));
                }
                sides.len() - 1
            });
            let face_area = area(&n);
            let weight = face_area.min(cell * cell) + 1e-4 * fine * fine;
            // 5 degrees: separates flat-face samples from edge-straddling bisector samples so bisectors do not tilt a face normal
            if dot(seeds[side], normal) > 0.996 {
                sides[side] = add(sides[side], scale(normal, weight));
            }
            if want_pat {
                pat_sums[side].0 = add(pat_sums[side].0, scale(pat_corners[idx], weight));
                pat_sums[side].1 += weight;
            }
            max_areas[side] = max_areas[side].max(face_area);
            of[n] = side;
        }
        // only a side made wholly of slivers joins the one it is most alike (never across a pattern jump);
        // a real chamfer beside a big wall keeps its own normal
        let sliver_limit = 0.02 * fine * fine;
        let any_real = max_areas.iter().any(|a| *a >= sliver_limit);
        let light = |side: usize| any_real && max_areas[side] < sliver_limit;
        let to: Vec<usize> = (0..sides.len())
            .map(|side| {
                if !light(side) {
                    return side;
                }
                let others = (0..sides.len()).filter(|other| {
                    !light(*other)
                        && (!want_pat || !pat_jumps(pat_seeds[*other].0, pat_seeds[side].0, pat_seeds[*other].1, pat_seeds[side].1))
                });
                let like = |other: &usize| dot(unit(sides[*other]), unit(sides[side]));
                others.max_by(|a, b| like(a).total_cmp(&like(b))).unwrap_or(side)
            })
            .collect();
        let used: Vec<usize> = (0..sides.len()).filter(|side| to[*side] == *side).collect();
        of.iter_mut().for_each(|side| *side = used.iter().position(|own| *own == to[*side]).unwrap_or(0));
        let mut sides: Vec<Vec3> = used.iter().map(|side| sides[*side]).collect();
        if sides.len() == 1 && !surface.cut[at] {
            let there = unit(of_places[at]);
            // It counts on a bend, where the triangles around look different ways. On a flat face the interior samples are exact.
            let bend = normals.iter().zip(own).filter(|(_, (face, _))| areas[*face as usize] > 0.05 * fine * fine);
            let bend = bend.map(|(normal, _)| dot(*normal, unit(sides[0]))).fold(1.0, f32::min);
            if bend < 0.998 && dot(there, unit(sides[0])) > bend.max(0.8) {
                sides[0] = there;
            }
        }
        let first = mesh.places.len() as u32;
        for (slot, side) in sides.into_iter().enumerate() {
            mesh.places.push(surface.places[at]);
            mesh.normals.push(unit(side));
            if want_pat {
                let orig = used[slot];
                let mean = scale(pat_sums[orig].0, 1.0 / pat_sums[orig].1.max(1e-20));
                let exact = pat_places[at];
                // use exact corner value when it lies on this side of any jump; otherwise keep this side's interior mean
                let pat = if !pat_jumps(exact, pat_seeds[orig].0, surface.places[at], pat_seeds[orig].1) {
                    exact
                } else {
                    mean
                };
                mesh.patterns.push(pat);
            }
            mesh.cut.push(surface.cut[at]);
        }
        for ((face, k), side) in own.iter().zip(of) {
            mesh.corners[*face as usize][*k as usize] = first + side as u32;
        }
    }
    let _ = &mut pat_corners;
    if fine < cell {
        calm(&mut mesh, 0.5 * cell);
    }
    Ok(mesh)
}

/// A function may have a pattern in its form that is finer than a large cell, such as the weave of a cloth. Large cells pass
/// over it. Small ones, which are there for an edge nearby, meet it here and there, and blotches come of it in every soft
/// border of light. So a corner between small triangles takes the mean of those around it, as far as a large cell reaches.
/// A corner on an edge stands there once for each side, so nothing is taken from beyond it.
fn calm(mesh: &mut Mesh, small: f32) {
    let mut around: Vec<Vec<u32>> = vec![Vec::new(); mesh.places.len()];
    let mut stays = vec![false; mesh.places.len()];
    for corners in &mesh.corners {
        for k in 0..3 {
            let (a, b) = (corners[k], corners[(k + 1) % 3]);
            around[a as usize].push(b);
            around[b as usize].push(a);
            let way = sub(mesh.places[a as usize], mesh.places[b as usize]);
            if dot(way, way) > small * small {
                (stays[a as usize], stays[b as usize]) = (true, true);
            }
        }
    }
    stays.iter_mut().zip(&mesh.cut).for_each(|(stays, cut)| *stays |= cut);
    // corners sitting on a crease (more than one normal at the same place) never smooth
    let mut counts: HashMap<[u32; 3], u32> = HashMap::new();
    for place in &mesh.places {
        *counts.entry(place.map(f32::to_bits)).or_default() += 1;
    }
    for (stay, place) in stays.iter_mut().zip(&mesh.places) {
        if counts[&place.map(f32::to_bits)] > 1 {
            *stay = true;
        }
    }
    for _ in 0..10 {
        let old = &mesh.normals;
        let mean = |i: usize| {
            // 10 degrees: separates fine-cell surface noise/weave from real bends so smoothing never rounds across a fold or crease
            let near = around[i].iter().map(|k| old[*k as usize]).filter(|normal| dot(*normal, old[i]) > 0.985);
            unit(near.fold(scale(old[i], 2.0), add))
        };
        mesh.normals = (0..old.len()).into_par_iter().map(|i| if stays[i] { old[i] } else { mean(i) }).collect();
    }
}
