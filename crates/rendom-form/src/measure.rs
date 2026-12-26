//! How far the triangles lie from the function, in both directions.

use crate::contour::{Surface, normals, onto, slopes};
use crate::{Form, Mesh, Options};
use rayon::prelude::*;
use rendom_core::Error;
use rendom_core::math::{Vec3, add, cross, dot, scale, sub};
use rendom_core::random::{of_element, unit};
use std::collections::HashMap;

/// Metres between the triangles and the function's surface. Where the thing was cut off nothing is measured.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Measured {
    /// The largest from a random place on the triangles to the function.
    pub largest: f32,
    /// The mean of these.
    pub mean: f32,
    /// 99 of 100 are smaller.
    pub most: f32,
    /// The largest from a place on the function to the triangles: more than a cell is a piece that was lost.
    pub missed: f32,
    /// The share of places on the function that are farther than half a cell from any triangle.
    pub lost: f32,
    /// Degrees between the normal of the triangles and that of the function at the same place: 99 of 100 are smaller.
    pub turned: f32,
    /// The share of the surface where it is more than [`Options::turn`]. No distance tells of it, a look with bands does.
    pub bent: f32,
}

pub(crate) fn measure(form: &mut dyn Form, mesh: &Mesh, surface: &Surface, options: &Options) -> Result<Measured, Error> {
    let (cell, count) = (options.cell, options.probes.max(1));
    let area = |corners: &[u32; 3]| {
        let [a, b, c] = corners.map(|corner| mesh.places[corner as usize]);
        let n = cross(sub(b, a), sub(c, a));
        0.5 * f64::from(dot(n, n)).sqrt()
    };
    let mut sums = Vec::with_capacity(mesh.corners.len());
    let mut all = 0.0;
    for corners in &mesh.corners {
        all += if corners.iter().any(|corner| mesh.cut[*corner as usize]) { 0.0 } else { area(corners) };
        sums.push(all);
    }
    let chance = |n: usize, k: u32| unit(of_element(of_element(77, n as u32), k));
    let (on, own): (Vec<Vec3>, Vec<Vec3>) = (0..count)
        .map(|n| {
            let at = (n as f64 + f64::from(chance(n, 0))) / count as f64 * all;
            let face = sums.partition_point(|sum| *sum < at).min(sums.len() - 1);
            let [a, b, c] = mesh.corners[face].map(|corner| mesh.places[corner as usize]);
            let (mut u, mut v) = (chance(n, 1), chance(n, 2));
            if u + v > 1.0 {
                (u, v) = (1.0 - u, 1.0 - v);
            }
            let [na, nb, nc] = mesh.corners[face].map(|corner| mesh.normals[corner as usize]);
            let normal = add(scale(na, 1.0 - u - v), add(scale(nb, u), scale(nc, v)));
            (add(a, add(scale(sub(b, a), u), scale(sub(c, a), v))), normal)
        })
        .unzip();
    let reach = surface.sizes.iter().copied().fold(cell, f32::max);
    let mut there = on.clone();
    onto(form, &mut there, cell, 4.0 * reach, 4)?;
    let said = crate::contour::ask_chunked(form, &there)?;
    let long = |a: &Vec3, b: &Vec3| {
        let way = sub(*a, *b);
        dot(way, way).sqrt()
    };
    // one that has not arrived lies near a cut or in a fold; it says nothing
    let pairs = on.iter().zip(&there).zip(&said);
    let mut far: Vec<f32> = pairs
        .filter(|(_, said)| said.distance.abs() < 0.02 * cell)
        .map(|((a, b), _)| long(a, b))
        .collect();
    far.sort_unstable_by(f32::total_cmp);
    let flat: Vec<Vec3> = own.iter().map(|way| scale(*way, 1.0 / dot(*way, *way).sqrt().max(1e-6))).collect();
    let ways = normals(form, &there, &flat, cell, surface.fine)?;
    let pairs = own.iter().zip(&ways).zip(&said).filter(|(_, said)| said.distance.abs() < 0.02 * cell);
    let angle = |a: &Vec3, b: &Vec3| (dot(*a, *b) / (dot(*a, *a) * dot(*b, *b)).sqrt().max(1e-12)).clamp(-1.0, 1.0).acos().to_degrees();
    let mut turned: Vec<f32> = pairs.map(|((own, way), _)| angle(own, way)).collect();
    turned.sort_unstable_by(f32::total_cmp);
    let straight = turned.partition_point(|angle| *angle <= options.turn);

    // the other direction, from beside the places that were found, and from everywhere the function calls near: there a
    // sheet may stand that no edge of the grid has met
    let step = (surface.found.len() / count).max(1);
    let found = surface.found.iter().step_by(step).map(|place| (*place, 3.0));
    let some = (surface.near.len() / count).max(1);
    let each = (count / surface.near.len().max(1)).max(1);
    let near = surface.near.iter().step_by(some).flat_map(|place| std::iter::repeat_n((*place, 8.0), each));
    let from = found.chain(near).enumerate();
    let from = from.map(|(n, (place, wide))| add(place, [3, 4, 5].map(|k| wide * cell * (chance(n, k) - 0.5))));
    let mut from: Vec<Vec3> = from.collect();
    onto(form, &mut from, cell, 8.0 * cell, 6)?;
    let said = form.ask(&from)?;
    // where two parts of a thing touch inside it the distance is 0 as well, but there is no air on either side
    let ways = slopes(form, &from, 0.02 * cell)?;
    let step = |way: &Vec3, far: f32| scale(*way, far * cell / dot(*way, *way).sqrt().max(1e-6));
    let around: Vec<Vec3> = from.iter().zip(&ways).flat_map(|(place, way)| [add(*place, step(way, 0.1)), sub(*place, step(way, 0.1))]).collect();
    let around = form.ask(&around)?;
    let from: Vec<Vec3> = from
        .iter()
        .zip(&said)
        .zip(around.chunks(2))
        .filter(|((_, said), around)| said.ours && said.distance.abs() < 0.02 * cell && around.iter().any(|said| said.distance > 0.0))
        .map(|((place, _), _)| *place)
        .collect();
    let near = Near::new(mesh, 4.0 * cell);
    let away: Vec<f32> = from.par_iter().map(|place| near.distance(*place)).collect();
    // For camera-adaptive bakes, compare each probe against its own local adaptive cell size rather than min_cell.
    let lost = from
        .iter()
        .zip(&away)
        .filter(|(place, far)| {
            let local = if options.views.is_empty() {
                cell
            } else {
                crate::octree::want_of(&options.views, **place, **place, cell, options.max_cell)
            };
            **far > 0.5 * local
        })
        .count();
    Ok(Measured {
        largest: far.last().copied().unwrap_or(0.0),
        mean: (far.iter().map(|x| f64::from(*x)).sum::<f64>() / far.len().max(1) as f64) as f32,
        most: far.get(far.len() * 99 / 100).copied().unwrap_or(0.0),
        missed: away.iter().copied().fold(0.0, f32::max),
        lost: lost as f32 / away.len().max(1) as f32,
        turned: turned.get(turned.len() * 99 / 100).copied().unwrap_or(0.0),
        bent: (turned.len() - straight) as f32 / turned.len().max(1) as f32,
    })
}

/// Finds the nearest triangle across both fine and coarse adaptive scales in O(1) buckets per level.
pub(crate) struct Near<'a> {
    mesh: &'a Mesh,
    side: f32,
    /// Power-of-4 stepped grids: each triangle sits in the smallest level with `extent <= 2 * step`,
    /// so every bucket at every scale holds O(1) triangles even on multi-scale adaptive meshes.
    levels: Vec<(f32, HashMap<[i32; 3], Vec<u32>>)>,
}

impl<'a> Near<'a> {
    pub(crate) fn new(mesh: &'a Mesh, side: f32) -> Self {
        let side = side.max(1e-6);
        let mut levels: Vec<(f32, HashMap<[i32; 3], Vec<u32>>)> = Vec::new();
        let insert = |grid: &mut HashMap<[i32; 3], Vec<u32>>, step: f32, low: Vec3, high: Vec3, n: u32| {
            let [lo, hi] = [low, high].map(|at| at.map(|x| (x / step).floor() as i32));
            for x in lo[0]..=hi[0] {
                for y in lo[1]..=hi[1] {
                    for z in lo[2]..=hi[2] {
                        let own = grid.entry([x, y, z]).or_default();
                        if own.last() != Some(&n) {
                            own.push(n);
                        }
                    }
                }
            }
        };
        for (n, corners) in mesh.corners.iter().enumerate() {
            let [a, b, c] = corners.map(|corner| mesh.places[corner as usize]);
            let low: Vec3 = std::array::from_fn(|i| a[i].min(b[i]).min(c[i]));
            let high: Vec3 = std::array::from_fn(|i| a[i].max(b[i]).max(c[i]));
            let extent = (0..3).map(|i| high[i] - low[i]).fold(0.0f32, f32::max);
            let mut k = 0usize;
            let mut step = side;
            while extent > 2.0 * step && k < 12 {
                k += 1;
                step *= 4.0;
            }
            while levels.len() <= k {
                let s = side * 4.0f32.powi(levels.len() as i32);
                levels.push((s, HashMap::new()));
            }
            insert(&mut levels[k].1, step, low, high, n as u32);
        }
        levels.retain(|(_, map)| !map.is_empty());
        Self { mesh, side, levels }
    }

    fn distance(&self, place: Vec3) -> f32 {
        let mut best = 2.0 * self.side;
        self.visit_within(place, 2.0 * self.side, |face| {
            let d = to_triangle(place, self.places_of(face)).0;
            if d < best {
                best = d;
            }
        });
        best
    }

    /// How well a normal at this place is found on a triangle that is no farther than `within`: the cosine of the angle
    /// between them, the best of all. A triangle that looks the
    /// other way does not count.
    pub(crate) fn likeness(&self, place: Vec3, normal: Vec3, within: f32) -> f32 {
        let mut best = -1.0f32;
        self.visit_within(place, within, |face| {
            let three = self.places_of(face);
            let (far, share) = to_triangle(place, three);
            let [a, b, c] = three;
            let flat = cross(sub(b, a), sub(c, a));
            if far > within || dot(flat, normal) < 0.5 * dot(flat, flat).sqrt() {
                return;
            }
            let own = self.mesh.corners[face as usize].map(|corner| self.mesh.normals[corner as usize]);
            let own = (0..3).fold([0.0; 3], |sum, i| add(sum, scale(own[i], share[i])));
            let like = dot(own, normal) / dot(own, own).sqrt().max(1e-6);
            if like > best {
                best = like;
            }
        });
        best
    }

    fn places_of(&self, face: u32) -> [Vec3; 3] {
        self.mesh.corners[face as usize].map(|corner| self.mesh.places[corner as usize])
    }

    /// Visits every triangle whose AABB overlaps `[place - within, place + within]`.
    fn visit_within(&self, place: Vec3, within: f32, mut f: impl FnMut(u32)) {
        for (step, map) in &self.levels {
            let lo = place.map(|x| ((x - within) / *step).floor() as i32);
            let hi = place.map(|x| ((x + within) / *step).floor() as i32);
            for x in lo[0]..=hi[0] {
                for y in lo[1]..=hi[1] {
                    for z in lo[2]..=hi[2] {
                        if let Some(list) = map.get(&[x, y, z]) {
                            for &face in list {
                                f(face);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// The distance from a place to a triangle: to its plane if it lies over it, else to the nearest side. And the shares of the
/// three corners in the place on it that is nearest.
fn to_triangle(p: Vec3, [a, b, c]: [Vec3; 3]) -> (f32, [f32; 3]) {
    let n = cross(sub(b, a), sub(c, a));
    let over = |from: Vec3, to: Vec3| dot(cross(sub(to, from), sub(p, from)), n) >= 0.0;
    let flat = dot(n, n);
    if flat > 0.0 && over(a, b) && over(b, c) && over(c, a) {
        let share = |from: Vec3, to: Vec3| dot(cross(sub(to, from), sub(p, from)), n) / flat;
        return (dot(sub(p, a), n).abs() / flat.sqrt(), [share(b, c), share(c, a), share(a, b)]);
    }
    let side = |from: Vec3, to: Vec3| {
        let way = sub(to, from);
        let t = (dot(sub(p, from), way) / dot(way, way).max(1e-20)).clamp(0.0, 1.0);
        let off = sub(p, add(from, scale(way, t)));
        (dot(off, off).sqrt(), t)
    };
    let (ab, bc, ca) = (side(a, b), side(b, c), side(c, a));
    if ab.0 <= bc.0 && ab.0 <= ca.0 {
        (ab.0, [1.0 - ab.1, ab.1, 0.0])
    } else if bc.0 <= ca.0 {
        (bc.0, [0.0, 1.0 - bc.1, bc.1])
    } else {
        (ca.0, [ca.1, 0.0, 1.0 - ca.1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn near_handles_multiscale_adaptive_triangles_fast_and_exact() {
        let mut places = Vec::new();
        let mut normals = Vec::new();
        let mut corners = Vec::new();
        let mut push_tri = |a: Vec3, b: Vec3, c: Vec3| {
            let base = places.len() as u32;
            places.extend([a, b, c]);
            normals.extend([[0.0, 0.0, 1.0]; 3]);
            corners.push([base, base + 1, base + 2]);
        };
        // Mix fine 8 mm, medium 120 mm, and coarse 2.0 m triangles across a 40 m span
        for i in 0..2000 {
            let x = (i % 100) as f32 * 0.01;
            let y = (i / 100) as f32 * 0.01;
            push_tri([x, y, 0.0], [x + 0.008, y, 0.0], [x, y + 0.008, 0.0]);
        }
        for i in 0..2000 {
            let x = 2.0 + (i % 100) as f32 * 0.15;
            let y = (i / 100) as f32 * 0.15;
            push_tri([x, y, 0.0], [x + 0.12, y, 0.0], [x, y + 0.12, 0.0]);
        }
        for i in 0..500 {
            let x = 20.0 + (i % 25) as f32 * 2.1;
            let y = (i / 25) as f32 * 2.1;
            push_tri([x, y, 0.0], [x + 2.0, y, 0.0], [x, y + 2.0, 0.0]);
        }
        let mesh = Mesh { places, normals, colours: Vec::new(), patterns: Vec::new(), corners, cut: Vec::new() };
        let near = Near::new(&mesh, 0.016);
        assert!(near.levels.len() >= 3, "expected >=3 scale levels, got {}", near.levels.len());
        // Check exact likeness & distance across all 3 scales
        for probe in [[0.502, 0.052, 0.001], [5.04, 0.34, 0.001], [24.5, 4.5, 0.001]] {
            let got = near.likeness(probe, [0.0, 0.0, 1.0], 0.005);
            assert!(got > 0.999, "missed triangle at {probe:?}: got {got}");
            let d = near.distance(probe);
            assert!((d - 0.001).abs() < 1e-4, "wrong distance at {probe:?}: {d}");
        }
    }
}
