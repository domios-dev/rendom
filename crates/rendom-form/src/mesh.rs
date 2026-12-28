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
    /// Identity of the attributes that are stored in the GLB.
    pub fn stored_digest(&self) -> rendom_core::Digest {
        rendom_core::Digest::of_parts([
            ("places", bytemuck::cast_slice(&self.places)),
            ("normals", bytemuck::cast_slice(&self.normals)),
            ("colours", bytemuck::cast_slice(&self.colours)),
            ("patterns", bytemuck::cast_slice(&self.patterns)),
            ("corners", bytemuck::cast_slice(&self.corners)),
        ])
    }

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
    // For pattern-split seams, each pre-simplification corner keeps the unit edge wedges `(e1, e2)` of its
    // incident triangles. Testing which corner's wedge contains `to_mid` selects the exact geometric side of the
    // seam regardless of triangle length, tangential bias, or pattern_point jump direction.
    let wedges: Vec<Vec<(Vec3, Vec3)>> = if !mesh.patterns.is_empty() {
        let mut all = vec![Vec::new(); mesh.places.len()];
        for tri in &mesh.corners {
            let p = tri.map(|i| mesh.places[i as usize]);
            for k in 0..3 {
                let e1 = unit(sub(p[(k + 1) % 3], p[k]));
                let e2 = unit(sub(p[(k + 2) % 3], p[k]));
                if e1 != [0.0; 3] && e2 != [0.0; 3] {
                    all[tri[k] as usize].push((e1, e2));
                }
            }
        }
        all
    } else {
        Vec::new()
    };
    // Returns `(strictly_inside_cone, cos_angle)` so strict interior hits beat boundary edge hits even on needle strips.
    let wedge_fit = |u: Vec3, corner: u32| -> (bool, f32) {
        wedges[corner as usize]
            .iter()
            .map(|&(e1, e2)| {
                let d1 = dot(u, e1);
                let d2 = dot(u, e2);
                let c12 = dot(e1, e2);
                let det = 1.0 - c12 * c12;
                if det > 1e-6 {
                    let a = (d1 - c12 * d2) / det;
                    let b = (d2 - c12 * d1) / det;
                    if a > 0.0 && b > 0.0 {
                        let proj = unit(add(scale(e1, a), scale(e2, b)));
                        return (true, dot(u, proj));
                    }
                }
                (false, d1.max(d2))
            })
            .fold((false, f32::NEG_INFINITY), |best, cand| {
                if (cand.0 && !best.0) || (cand.0 == best.0 && cand.1 > best.1) { cand } else { best }
            })
    };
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
    let keep_safe = keep.max(1e-9);
    for (three, normal) in faces {
        let flat = unit(normal);
        let [pa, pb, pc] = three.map(|i| mesh.places[i as usize]);
        let longest_sq = [sub(pb, pa), sub(pc, pb), sub(pa, pc)]
            .into_iter()
            .map(|e| dot(e, e))
            .fold(0.0f32, f32::max);
        // a needle along an edge (altitude < 0.25*keep or 2*area < 1e-3*keep^2) has an accidental geometric normal
        let sliver = dot(normal, normal) < (0.25 * keep_safe).powi(2) * longest_sq
            || dot(normal, normal).sqrt() < 1e-3 * keep_safe * keep_safe;
        let tri_mid = scale(add(pa, add(pb, pc)), 1.0 / 3.0);
        let mut best_from = [0u32; 3];
        let mut best_n = [[0.0f32; 3]; 3];
        if !mesh.patterns.is_empty() {
            let normal_of = |i: u32| mesh.normals[i as usize];
            let like = |a: &u32, b: &u32| dot(normal_of(*a), flat).total_cmp(&dot(normal_of(*b), flat));
            // Resolve unambiguous (non-seam) corners first so split seam corners on the same
            // simplified triangle have a tie-breaker when geometric wedge containment is ambiguous.
            let mut split_flag = [false; 3];
            let mut anchor_sum = [0.0f32; 3];
            let mut anchor_pos_sum = [0.0f32; 3];
            let mut anchor_count = 0usize;
            for (k, &old) in three.iter().enumerate() {
                let place = mesh.places[old as usize];
                let cands = &given[&key(place)];
                let has_pat_split = cands.len() > 1
                    && cands[1..]
                        .iter()
                        .any(|&c| pat_dist(mesh.patterns[cands[0] as usize], mesh.patterns[c as usize]) > 0.05);
                split_flag[k] = has_pat_split;
                if !has_pat_split {
                    let from = cands.iter().copied().max_by(like).unwrap_or(old);
                    best_from[k] = from;
                    best_n[k] = normal_of(from);
                    anchor_sum = add(anchor_sum, mesh.patterns[from as usize]);
                    anchor_pos_sum = add(anchor_pos_sum, place);
                    anchor_count += 1;
                }
            }
            let anchor = (anchor_count > 0).then(|| {
                (
                    scale(anchor_sum, 1.0 / anchor_count as f32),
                    scale(anchor_pos_sum, 1.0 / anchor_count as f32),
                )
            });
            let mut strict_hit = [false; 3];
            for (k, &old) in three.iter().enumerate() {
                if !split_flag[k] {
                    strict_hit[k] = true;
                    continue;
                }
                let place = mesh.places[old as usize];
                let cands = &given[&key(place)];
                let to_mid = unit(sub(tri_mid, place));
                let on_face = |c: &u32| dot(normal_of(*c), flat) > 0.906;
                let any_face = cands.iter().any(on_face);
                let face_cands: Vec<u32> = cands.iter().copied().filter(|c| !any_face || on_face(c)).collect();
                let scored: Vec<(u32, bool, f32)> = face_cands
                    .iter()
                    .copied()
                    .map(|c| {
                        let (inside_cone, s) = wedge_fit(to_mid, c);
                        (c, inside_cone, s)
                    })
                    .collect();
                let any_strict = scored.iter().any(|&(_, inside_cone, _)| inside_cone);
                // Geometric wedge containment is invariant to triangle span and aligned pattern jumps:
                // prefer strict interior cone hits first, and fall back to anchor proximity only when
                // wedge containment is ambiguous (e.g., curved seam where both sides tie on the shared edge).
                let wedge_pool: Vec<(u32, bool, f32)> = if any_strict {
                    scored.into_iter().filter(|&(_, inside_cone, _)| inside_cone).collect()
                } else {
                    scored
                };
                let best_s = wedge_pool.iter().map(|&(_, _, s)| s).fold(f32::NEG_INFINITY, f32::max);
                let top_wedge: Vec<(u32, bool, f32)> = wedge_pool
                    .iter()
                    .copied()
                    .filter(|&(_, _, s)| best_s - s <= 0.05)
                    .collect();
                let top_has_split = top_wedge.len() > 1
                    && top_wedge[1..].iter().any(|&(c, _, _)| {
                        pat_dist(mesh.patterns[top_wedge[0].0 as usize], mesh.patterns[c as usize]) > 0.05
                    });
                let chosen = if top_has_split
                    && let Some((anchor_pat, anchor_pos)) = anchor
                {
                    let world_span = pat_dist(place, anchor_pos);
                    // Only let raw anchor_pat break a tie when the jump exceeds world_span drift
                    // or when the non-jumping candidate is unique.
                    let non_jump: Vec<(u32, bool, f32)> = top_wedge
                        .iter()
                        .copied()
                        .filter(|&(c, _, _)| !pat_jumps(mesh.patterns[c as usize], anchor_pat, place, anchor_pos))
                        .collect();
                    let tie_pool = if !non_jump.is_empty() {
                        non_jump
                    } else if world_span < 0.25 {
                        let best_d = top_wedge
                            .iter()
                            .map(|&(c, _, _)| pat_dist(mesh.patterns[c as usize], anchor_pat))
                            .fold(f32::INFINITY, f32::min);
                        top_wedge
                            .iter()
                            .copied()
                            .filter(|&(c, _, _)| pat_dist(mesh.patterns[c as usize], anchor_pat) <= best_d + 0.05)
                            .collect()
                    } else {
                        top_wedge
                    };
                    tie_pool
                        .into_iter()
                        .max_by(|a, b| {
                            a.1.cmp(&b.1).then_with(|| {
                                if (a.2 - b.2).abs() > 1e-6 { a.2.total_cmp(&b.2) } else { like(&a.0, &b.0) }
                            })
                        })
                        .map(|(c, i, _)| (c, i))
                        .unwrap_or((old, false))
                } else {
                    wedge_pool
                        .into_iter()
                        .max_by(|a, b| {
                            a.1.cmp(&b.1).then_with(|| {
                                if (a.2 - b.2).abs() > 1e-6 { a.2.total_cmp(&b.2) } else { like(&a.0, &b.0) }
                            })
                        })
                        .map(|(c, i, _)| (c, i))
                        .unwrap_or((old, false))
                };
                best_from[k] = chosen.0;
                strict_hit[k] = chosen.1;
                best_n[k] = normal_of(chosen.0);
            }
            // If all three corners are split seam vertices and one ambiguous corner picked the opposite side,
            // align the odd corner to the matching side of the other two when available.
            if anchor.is_none() {
                let edge_jumps = |a: usize, b: usize| {
                    pat_jumps(
                        mesh.patterns[best_from[a] as usize],
                        mesh.patterns[best_from[b] as usize],
                        mesh.places[three[a] as usize],
                        mesh.places[three[b] as usize],
                    )
                };
                let (j01, j12, j20) = (edge_jumps(0, 1), edge_jumps(1, 2), edge_jumps(2, 0));
                let odd = if !j01 && j12 && j20 && !strict_hit[2] {
                    Some((2usize, scale(add(mesh.patterns[best_from[0] as usize], mesh.patterns[best_from[1] as usize]), 0.5)))
                } else if !j12 && j01 && j20 && !strict_hit[0] {
                    Some((0usize, scale(add(mesh.patterns[best_from[1] as usize], mesh.patterns[best_from[2] as usize]), 0.5)))
                } else if !j20 && j01 && j12 && !strict_hit[1] {
                    Some((1usize, scale(add(mesh.patterns[best_from[2] as usize], mesh.patterns[best_from[0] as usize]), 0.5)))
                } else {
                    None
                };
                if let Some((k, target_pat)) = odd {
                    let place = mesh.places[three[k] as usize];
                    if let Some(better) = given[&key(place)]
                        .iter()
                        .copied()
                        .min_by(|a, b| {
                            pat_dist(mesh.patterns[*a as usize], target_pat)
                                .total_cmp(&pat_dist(mesh.patterns[*b as usize], target_pat))
                        })
                    {
                        if pat_dist(mesh.patterns[better as usize], target_pat) + 0.1
                            < pat_dist(mesh.patterns[best_from[k] as usize], target_pat)
                        {
                            best_from[k] = better;
                            best_n[k] = normal_of(better);
                        }
                    }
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
/// Assumes metre-scale `pattern_point` (`|grad| <= 8`, discrete jumps `> 0.05`; smaller normalized steps are not split).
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
    let mut tri_mids = Vec::new();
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
        if want_pat {
            tri_mids.push(middle);
        }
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
    let (mut pat_corners, pat_places, pat_rejected) = if let Some(ask_pat) = pattern {
        let n_into = into_pat.len();
        let n_places = surface.places.len();
        let mut ask = Vec::with_capacity(n_into + n_places + tri_mids.len());
        ask.extend_from_slice(&into_pat);
        ask.extend_from_slice(&surface.places);
        ask.extend_from_slice(&tri_mids);
        let all = ask_pat(&ask)?;
        let mut pc = all[..n_into].to_vec();
        let pp = all[n_into..n_into + n_places].to_vec();
        let pm = &all[n_into + n_places..];
        // For coarse edges (length > 0.02 m) whose pattern_point varies by > 0.05, query the edge midpoint
        // in one batch: a smooth linear pattern matches the midpoint mean, whereas a step jump deviates by ~0.5*|jump|.
        let mut mid_edges: Vec<(usize, usize, usize)> = Vec::new();
        let mut mid_places: Vec<Vec3> = Vec::new();
        for f in 0..surface.corners.len() {
            let base = 3 * f;
            for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                if pat_dist(into_pat[base + i], into_pat[base + j]) > 0.02
                    && pat_dist(pc[base + i], pc[base + j]) > 0.05
                {
                    mid_edges.push((f, i, j));
                    mid_places.push(scale(add(into_pat[base + i], into_pat[base + j]), 0.5));
                }
            }
        }
        let mut coarse_jump: HashMap<(usize, usize, usize), bool> = HashMap::new();
        if !mid_places.is_empty() {
            let mid_pats = ask_pat(&mid_places)?;
            for ((f, i, j), mp) in mid_edges.into_iter().zip(mid_pats) {
                let base = 3 * f;
                let linear = scale(add(pc[base + i], pc[base + j]), 0.5);
                coarse_jump.insert((f, i, j), pat_dist(mp, linear) > 0.05);
            }
        }
        // Identify every straddling triangle and test each of its corners against the triangle centroid
        // so two seam-adjacent corners cannot outvote the triangle's true interior side.
        let mut straddling: Vec<usize> = Vec::new();
        let mut cent_checks: Vec<(usize, usize)> = Vec::new();
        let mut cent_places: Vec<Vec3> = Vec::new();
        for f in 0..surface.corners.len() {
            let base = 3 * f;
            let ps = [pc[base], pc[base + 1], pc[base + 2]];
            let qs = [into_pat[base], into_pat[base + 1], into_pat[base + 2]];
            let jump = |i: usize, j: usize| {
                if let Some(&j_flag) = coarse_jump.get(&(f, i, j)) {
                    j_flag
                } else {
                    pat_dist(ps[i], ps[j]) > 4.0 * pat_dist(qs[i], qs[j]) + 0.05
                }
            };
            if jump(0, 1) || jump(1, 2) || jump(2, 0) {
                straddling.push(f);
                for i in 0..3 {
                    if pat_dist(qs[i], tri_mids[f]) > 0.02 && pat_dist(ps[i], pm[f]) > 0.05 {
                        cent_checks.push((f, i));
                        cent_places.push(scale(add(qs[i], tri_mids[f]), 0.5));
                    }
                }
            }
        }
        let mut cent_jump: HashMap<(usize, usize), bool> = HashMap::new();
        if !cent_places.is_empty() {
            let cent_pats = ask_pat(&cent_places)?;
            for ((f, i), mp) in cent_checks.into_iter().zip(cent_pats) {
                let base = 3 * f;
                let linear = scale(add(pc[base + i], pm[f]), 0.5);
                cent_jump.insert((f, i), pat_dist(mp, linear) > 0.05);
            }
        }
        // When a straddling triangle snaps corner `bad` to `src`, remember the rejected pattern at `bad`
        // so vertex clustering never merges this snapped corner back with neighbors on the rejected side.
        let mut rejected: Vec<Option<Vec3>> = vec![None; n_into];
        for f in straddling {
            let base = 3 * f;
            let ps = [pc[base], pc[base + 1], pc[base + 2]];
            let qs = [into_pat[base], into_pat[base + 1], into_pat[base + 2]];
            let mut agrees = [false; 3];
            for i in 0..3 {
                let jumps = if let Some(&j_flag) = cent_jump.get(&(f, i)) {
                    j_flag
                } else {
                    pat_dist(ps[i], pm[f]) > 4.0 * pat_dist(qs[i], tri_mids[f]) + 0.05
                };
                agrees[i] = !jumps;
            }
            for bad in 0..3 {
                if agrees[bad] {
                    continue;
                }
                rejected[base + bad] = Some(ps[bad]);
                if let Some(src) = (0..3)
                    .filter(|&i| agrees[i])
                    .min_by(|&a, &b| pat_dist(qs[bad], qs[a]).total_cmp(&pat_dist(qs[bad], qs[b])))
                {
                    pc[base + bad] = ps[src];
                    into_pat[base + bad] = qs[src];
                } else {
                    pc[base + bad] = pm[f];
                    into_pat[base + bad] = tri_mids[f];
                }
            }
        }
        (pc, pp, rejected)
    } else {
        (Vec::new(), Vec::new(), Vec::new())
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
        let mut pat_seeds: Vec<(Vec3, Vec3, Option<Vec3>)> = Vec::new();
        // (weighted_sum, total_weight, has_unsnapped) so snapped straddling corners never shift an unsnapped cluster's value
        let mut pat_sums: Vec<(Vec3, f32, bool)> = Vec::new();
        let area = |n: &usize| areas[own[*n].0 as usize];
        let is_snapped = |n: &usize| want_pat && pat_rejected[3 * own[*n].0 as usize + own[*n].1 as usize].is_some();
        let mut order: Vec<usize> = (0..own.len()).collect();
        order.sort_by(|a, b| is_snapped(a).cmp(&is_snapped(b)).then_with(|| area(b).total_cmp(&area(a))));
        of.resize(own.len(), 0);
        let pair_jumps = |a: Vec3, pa: Vec3, rej_a: Option<Vec3>, b: Vec3, pb: Vec3, rej_b: Option<Vec3>| -> bool {
            if let (Some(ra), Some(rb)) = (rej_a, rej_b) {
                if pat_dist(ra, rb) > 0.08 {
                    return true;
                }
            }
            if rej_a.is_some_and(|r| pat_dist(b, r) <= 0.08) || rej_b.is_some_and(|r| pat_dist(a, r) <= 0.08) {
                return true;
            }
            pat_jumps(a, b, pa, pb)
        };
        for n in order {
            let normal = normals[n];
            let idx = 3 * own[n].0 as usize + own[n].1 as usize;
            // 25 degrees: separates sharp bevels/creases (e.g. a 45-degree chamfer) from smooth curvature across one cell;
            // a pattern_point jump splits the vertex like a crease even on a flat face
            let near = seeds.iter().enumerate().position(|(s, seed)| {
                dot(*seed, normal) > 0.906
                    && (!want_pat
                        || !pair_jumps(
                            pat_seeds[s].0,
                            pat_seeds[s].1,
                            pat_seeds[s].2,
                            pat_corners[idx],
                            into_pat[idx],
                            pat_rejected[idx],
                        ))
            });
            let side = near.unwrap_or_else(|| {
                seeds.push(normal);
                sides.push([0.0; 3]);
                max_areas.push(0.0);
                if want_pat {
                    pat_seeds.push((pat_corners[idx], into_pat[idx], pat_rejected[idx]));
                    pat_sums.push(([0.0; 3], 0.0, false));
                }
                sides.len() - 1
            });
            let face_area = area(&n);
            let weight = face_area.min(cell * cell) + 1e-4 * fine * fine;
            // 5 degrees: separates flat-face samples from edge-straddling bisector samples so bisectors do not tilt a face normal
            // (on a curved rim meeting a sharp crease, normals > 5 deg from the largest triangle are also excluded)
            if dot(seeds[side], normal) > 0.996 {
                sides[side] = add(sides[side], scale(normal, weight));
            }
            if want_pat {
                let unsnapped = pat_rejected[idx].is_none();
                if unsnapped && !pat_sums[side].2 {
                    pat_sums[side] = (scale(pat_corners[idx], weight), weight, true);
                } else if unsnapped || !pat_sums[side].2 {
                    pat_sums[side].0 = add(pat_sums[side].0, scale(pat_corners[idx], weight));
                    pat_sums[side].1 += weight;
                }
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
                        && (!want_pat
                            || !pair_jumps(
                                pat_seeds[*other].0,
                                pat_seeds[*other].1,
                                pat_seeds[*other].2,
                                pat_seeds[side].0,
                                pat_seeds[side].1,
                                pat_seeds[side].2,
                            ))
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
                let pat = if !pair_jumps(exact, surface.places[at], None, pat_seeds[orig].0, pat_seeds[orig].1, pat_seeds[orig].2) {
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
