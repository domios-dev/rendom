//! Put shared vertices where a discontinuous field pattern crosses a triangle edge.

use crate::{Patterner, Surface};
use rendom_core::Error;
use rendom_core::math::{Vec3, add, dot, scale, sub};
use std::collections::{BTreeSet, HashMap};

type Edge = [u32; 2];

struct Crossing {
    edge: Edge,
    place: [Vec3; 2],
    pattern: [Vec3; 2],
}

fn middle(a: Vec3, b: Vec3) -> Vec3 {
    scale(add(a, b), 0.5)
}

fn square(v: Vec3) -> f32 {
    dot(v, v)
}

fn edge(a: u32, b: u32) -> Edge {
    [a.min(b), a.max(b)]
}

fn edges([a, b, c]: [u32; 3]) -> [Edge; 3] {
    [edge(a, b), edge(b, c), edge(c, a)]
}

/// Triangulates each half of a discontinuity without a T-junction on the neighbouring face.
/// Runs up to two passes so double-crossing edges and curved seams that cross newly created
/// chords are bisected cleanly too.
pub(crate) fn split(surface: &mut Surface, pattern: Patterner<'_>) -> Result<(), Error> {
    for _ in 0..2 {
        if !split_once(surface, pattern)? {
            break;
        }
    }
    Ok(())
}

fn split_once(surface: &mut Surface, pattern: Patterner<'_>) -> Result<bool, Error> {
    let labels = pattern(&surface.places)?;
    let mut keys = BTreeSet::new();
    for triangle in &surface.corners {
        for [a, b] in edges(*triangle) {
            if square(sub(labels[a as usize], labels[b as usize])) > 0.05f32.powi(2) {
                keys.insert([a, b]);
            }
        }
    }
    let candidates: Vec<_> = keys
        .into_iter()
        .map(|edge| Crossing {
            edge,
            place: edge.map(|v| surface.places[v as usize]),
            pattern: edge.map(|v| labels[v as usize]),
        })
        .collect();
    if candidates.is_empty() {
        return Ok(false);
    }

    let midpoints: Vec<_> = candidates.iter().map(|e| middle(e.place[0], e.place[1])).collect();
    let found = pattern(&midpoints)?;
    let mut crossings = Vec::new();
    let mut double_crossings = Vec::new();
    for (edge, p) in candidates.into_iter().zip(found) {
        let expected = middle(edge.pattern[0], edge.pattern[1]);
        // A step has a jump across a small neighbourhood of the edge. A curved but
        // continuous mapping can disagree with the midpoint too, so validate the final bracket.
        if square(sub(p, expected)) <= 0.05f32.powi(2) {
            continue;
        }
        // When both endpoints sit on the same side while the midpoint sits on another (either
        // identical endpoints or midpoint farther from both endpoints than they are from each
        // other), split at the midpoint in this pass so the second pass bisects both crossings.
        let end_sq = square(sub(edge.pattern[0], edge.pattern[1]));
        let d0_sq = square(sub(p, edge.pattern[0]));
        let d1_sq = square(sub(p, edge.pattern[1]));
        if end_sq <= 0.05f32.powi(2) || (d0_sq > end_sq + 0.05f32.powi(2) && d1_sq > end_sq + 0.05f32.powi(2)) {
            double_crossings.push((edge.edge, middle(edge.place[0], edge.place[1])));
        } else {
            crossings.push(edge);
        }
    }

    for _ in 0..12 {
        if crossings.is_empty() {
            break;
        }
        let places: Vec<_> = crossings.iter().map(|e| middle(e.place[0], e.place[1])).collect();
        for ((e, place), p) in crossings.iter_mut().zip(&places).zip(pattern(&places)?) {
            // The interval with the greater pattern change brackets the step.
            let side = usize::from(square(sub(e.pattern[1], p)) <= square(sub(e.pattern[0], p)));
            e.place[side] = *place;
            e.pattern[side] = p;
        }
    }

    let mut inserted = HashMap::new();
    let mut insert_at = |e_edge: Edge, p: Vec3| {
        let [a, b] = e_edge.map(|v| v as usize);
        let span = square(sub(surface.places[a], surface.places[b]));
        // Keep a true split rather than a sliver next to an endpoint already sitting on the seam.
        let min_sq = (2e-3f32 * 2e-3f32 * span).max(1e-12);
        if square(sub(p, surface.places[a])) < min_sq || square(sub(p, surface.places[b])) < min_sq {
            return;
        }
        inserted.insert(e_edge, surface.places.len() as u32);
        surface.places.push(p);
        surface.cut.push(surface.cut[a] && surface.cut[b]);
        if !surface.sizes.is_empty() {
            surface.sizes.push(surface.sizes[a].min(surface.sizes[b]));
        }
    };
    for (e_edge, p) in double_crossings {
        insert_at(e_edge, p);
    }
    for e in crossings {
        let p = middle(e.place[0], e.place[1]);
        if square(sub(e.pattern[0], e.pattern[1])) <= 0.05f32.powi(2) {
            continue;
        }
        insert_at(e.edge, p);
    }
    if inserted.is_empty() {
        return Ok(false);
    }
    let old = std::mem::take(&mut surface.corners);
    surface.corners.reserve(old.len() + 2 * inserted.len());
    for triangle in old {
        let [a, b, c] = triangle;
        let [ab, bc, ca] = edges(triangle).map(|key| inserted.get(&key).copied());
        let target = &mut surface.corners;
        match (ab, bc, ca) {
            (None, None, None) => target.push(triangle),
            (Some(x), None, None) => target.extend([[a, x, c], [x, b, c]]),
            (None, Some(x), None) => target.extend([[b, x, a], [x, c, a]]),
            (None, None, Some(x)) => target.extend([[c, x, b], [x, a, b]]),
            (Some(x), Some(y), None) => target.extend([[b, y, x], [a, x, y], [a, y, c]]),
            (None, Some(x), Some(y)) => target.extend([[c, y, x], [b, x, y], [b, y, a]]),
            (Some(y), None, Some(x)) => target.extend([[a, y, x], [c, x, y], [c, y, b]]),
            (Some(x), Some(y), Some(z)) => target.extend([[a, x, z], [x, b, y], [z, y, c], [x, y, z]]),
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighbouring_faces_share_the_corner_on_the_pattern_step() {
        let mut surface = Surface {
            places: vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
            corners: vec![[0, 1, 2], [0, 2, 3]],
            cut: vec![false; 4],
            sizes: Vec::new(),
            found: Vec::new(),
            near: Vec::new(),
            fine: 0.1,
        };
        let mut pattern = |p: &[Vec3]| {
            Ok(p.iter()
                .map(|&[x, y, _]| [x, y, if x < 0.37 { 1.0 } else { 1.5 }])
                .collect())
        };
        split(&mut surface, &mut pattern).unwrap();
        assert_eq!(surface.corners.len(), 6);
        for p in &surface.places[4..] {
            assert!((p[0] - 0.37).abs() < 0.004, "{p:?}");
        }
        let seam = surface
            .places
            .iter()
            .position(|p| (p[0] - p[1]).abs() < 0.002 && (0.36..0.38).contains(&p[0]))
            .unwrap() as u32;
        // The middle of the diagonal must be shared, not merely two coincident positions.
        assert_eq!(surface.corners.iter().filter(|t| t.contains(&seam)).count(), 4);
    }

    #[test]
    fn double_crossing_edge_bisects_both_borders_in_two_passes() {
        let mut surface = Surface {
            places: vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
            corners: vec![[0, 1, 2], [0, 2, 3]],
            cut: vec![false; 4],
            sizes: Vec::new(),
            found: Vec::new(),
            near: Vec::new(),
            fine: 0.1,
        };
        let mut pattern = |p: &[Vec3]| {
            Ok(p.iter()
                .map(|&[x, y, _]| [x, y, if (0.32..0.68).contains(&x) { 3.5 } else { 3.0 }])
                .collect())
        };
        split(&mut surface, &mut pattern).unwrap();
        let has_left = surface.places.iter().any(|p| (p[0] - 0.32).abs() < 0.002);
        let has_right = surface.places.iter().any(|p| (p[0] - 0.68).abs() < 0.002);
        assert!(has_left && has_right, "places: {:?}", surface.places);
    }
}
