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
pub(crate) fn split(surface: &mut Surface, pattern: Patterner<'_>) -> Result<(), Error> {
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
        return Ok(());
    }

    let midpoints: Vec<_> = candidates.iter().map(|e| middle(e.place[0], e.place[1])).collect();
    let found = pattern(&midpoints)?;
    let mut crossings: Vec<_> = candidates
        .into_iter()
        .zip(found)
        .filter_map(|(edge, p)| {
            let expected = middle(edge.pattern[0], edge.pattern[1]);
            // A step has a jump across a small neighbourhood of the edge. A curved but
            // continuous mapping can disagree with the midpoint too, so validate the final bracket.
            (square(sub(p, expected)) > 0.05f32.powi(2)).then_some(edge)
        })
        .collect();

    for _ in 0..8 {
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
    for e in crossings {
        let p = middle(e.place[0], e.place[1]);
        if square(sub(e.pattern[0], e.pattern[1])) <= 0.05f32.powi(2) {
            continue;
        }
        let [a, b] = e.edge.map(|v| v as usize);
        // Keep a true edge rather than a second corner with the same position.
        if square(sub(p, surface.places[a])) < 1e-12 || square(sub(p, surface.places[b])) < 1e-12 {
            continue;
        }
        inserted.insert(e.edge, surface.places.len() as u32);
        surface.places.push(p);
        surface.cut.push(surface.cut[a] && surface.cut[b]);
        if !surface.sizes.is_empty() {
            surface.sizes.push(surface.sizes[a].min(surface.sizes[b]));
        }
    }
    if inserted.is_empty() {
        return Ok(());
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
    Ok(())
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
}
