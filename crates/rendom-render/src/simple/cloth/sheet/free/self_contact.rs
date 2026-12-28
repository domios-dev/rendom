//! Two-sided contact between nearby pieces of a free sheet.

use super::{Vec3, add, cross, dot, mix, scale, squared, sub};

const GAP: f32 = 0.008;

#[derive(Clone, Copy)]
struct Bounds {
    lo: Vec3,
    hi: Vec3,
}

impl Bounds {
    fn new([a, b, c]: [Vec3; 3], margin: f32) -> Self {
        Self {
            lo: std::array::from_fn(|i| a[i].min(b[i]).min(c[i]) - margin),
            hi: std::array::from_fn(|i| a[i].max(b[i]).max(c[i]) + margin),
        }
    }

    fn overlaps(self, other: Self) -> bool {
        (0..3).all(|axis| self.lo[axis] <= other.hi[axis] && other.lo[axis] <= self.hi[axis])
    }
}

pub(super) struct SelfContact<'a> {
    faces: &'a [[usize; 3]],
    bounds: Vec<(usize, Bounds)>,
    affected: Vec<bool>,
    proposed: Vec<Vec3>,
    floor: f32,
}

impl<'a> SelfContact<'a> {
    pub(super) fn new(faces: &'a [[usize; 3]], floor: f32) -> Self {
        Self {
            faces,
            bounds: Vec::with_capacity(faces.len()),
            affected: Vec::new(),
            proposed: Vec::new(),
            floor,
        }
    }

    fn order(&mut self, points: &[Vec3], margin: f32) {
        self.bounds.clear();
        self.bounds.extend(
            self.faces
                .iter()
                .enumerate()
                .map(|(i, face)| (i, Bounds::new(face.map(|j| points[j]), margin))),
        );
        self.bounds
            .sort_unstable_by(|a, b| a.1.lo[0].total_cmp(&b.1.lo[0]).then(a.0.cmp(&b.0)));
    }

    pub(super) fn separate(&mut self, points: &mut [Vec3], before: &[Vec3], mass: &[f32]) {
        self.order(points, GAP);
        for (i, &(a, bounds)) in self.bounds.iter().enumerate() {
            for &(b, other) in &self.bounds[i + 1..] {
                if other.lo[0] > bounds.hi[0] {
                    break;
                }
                if !bounds.overlaps(other) {
                    continue;
                }
                let [a, b] = [self.faces[a], self.faces[b]];
                if a.iter().any(|i| b.contains(i)) {
                    continue;
                }
                for (vertices, face) in [(a, b), (b, a)] {
                    if let Some(plane) = Plane::new(face, points, before, self.floor) {
                        for vertex in vertices {
                            plane.vertex(vertex, points, before, mass);
                        }
                    }
                    if let Some(plane) = Plane::new(face, points, before, self.floor) {
                        for [x, y] in [
                            [vertices[0], vertices[1]],
                            [vertices[1], vertices[2]],
                            [vertices[2], vertices[0]],
                        ] {
                            plane.crossing(x, y, points, before, mass);
                        }
                    }
                }
            }
        }
    }

    /// The floor can undo a separation by stopping the lower layer midway.
    /// Shorten the sweep of the affected patch back toward its prior side.
    pub(super) fn finish_on_floor(
        &mut self,
        points: &mut [Vec3],
        before: &[Vec3],
        mass: &[f32],
        restore_strain: impl Fn(&mut [Vec3]),
    ) {
        if points.iter().all(|p| p[2] > self.floor + 0.015) {
            return;
        }
        self.affected.resize(points.len(), false);
        let released = mass.iter().all(|&m| m > 0.0);
        if !self.crossings(points, !released) {
            return;
        }
        if released {
            let original = points.to_vec();
            for _ in 0..8 {
                self.separate(points, before, mass);
                restore_strain(points);
                for p in points.iter_mut() {
                    p[2] = p[2].max(self.floor);
                }
                if !self.crossings(points, false) {
                    return;
                }
            }
            // Advance the released sheet to the near side of the impact.
            // Using one fraction for the whole sweep preserves the strain
            // bound of its two end poses.
            self.proposed.clear();
            self.proposed.extend_from_slice(&original);
            for fraction in [0.5, 0.25, 0.125, 0.0625] {
                for ((p, &old), &goal) in points.iter_mut().zip(before).zip(&self.proposed) {
                    *p = mix(old, goal, fraction);
                }
                if !self.crossings(points, false) {
                    return;
                }
            }
            points.copy_from_slice(before);
            return;
        }
        for attempt in 0..5 {
            if !self.crossings(points, true) {
                return;
            }
            for (i, p) in points.iter_mut().enumerate() {
                if self.affected[i] && mass[i] > 0.0 {
                    *p = mix(before[i], *p, if attempt < 3 { 0.5 } else { 0.0 });
                }
            }
        }
    }

    fn crossings(&mut self, points: &[Vec3], collect: bool) -> bool {
        if collect {
            self.affected.fill(false);
        }
        self.order(points, 0.0);
        let mut hit = false;
        for (i, &(a, bounds)) in self.bounds.iter().enumerate() {
            for &(b, other) in &self.bounds[i + 1..] {
                if other.lo[0] > bounds.hi[0] {
                    break;
                }
                if !bounds.overlaps(other) {
                    continue;
                }
                let [a, b] = [self.faces[a], self.faces[b]];
                if a.iter().filter(|index| b.contains(index)).count() >= 2 {
                    continue;
                }
                let [ta, tb] = [a, b].map(|face| face.map(|j| points[j]));
                if cuts(ta, tb) || cuts(tb, ta) {
                    if !collect {
                        return true;
                    }
                    hit = true;
                    for j in a.into_iter().chain(b) {
                        self.affected[j] = true;
                    }
                }
            }
        }
        hit
    }
}

fn cuts([p, q, r]: [Vec3; 3], [a, b, c]: [Vec3; 3]) -> bool {
    let u = sub(b, a);
    let v = sub(c, a);
    let normal = cross(u, v);
    let d = [p, q, r].map(|point| dot(sub(point, a), normal));
    if d.iter().all(|&d| d >= 0.0) || d.iter().all(|&d| d <= 0.0) {
        return false;
    }
    let inverse = squared(normal).recip();
    let uv = dot(u, v);
    [[p, q], [q, r], [r, p]]
        .into_iter()
        .zip([[d[0], d[1]], [d[1], d[2]], [d[2], d[0]]])
        .any(|([p, q], [x, y])| {
            if x * y >= 0.0 {
                return false;
            }
            let t = x / (x - y);
            if !(0.00001..0.99999).contains(&t) {
                return false;
            }
            let d = sub(mix(p, q, t), a);
            let s = (squared(v) * dot(u, d) - uv * dot(v, d)) * inverse;
            let v = (squared(u) * dot(v, d) - uv * dot(u, d)) * inverse;
            s > 0.00001 && v > 0.00001 && s + v < 0.99999
        })
}

struct Plane {
    ids: [usize; 3],
    origin: Vec3,
    normal: Vec3,
    old_origin: Vec3,
    old_normal: Vec3,
    edge: [Vec3; 2],
    lengths: [f32; 3],
    inverse: f32,
    floor: f32,
}

impl Plane {
    fn new(ids: [usize; 3], points: &[Vec3], before: &[Vec3], floor: f32) -> Option<Self> {
        let [a, b, c] = ids.map(|i| points[i]);
        let [aa, bb, cc] = ids.map(|i| before[i]);
        let [u, v] = [sub(b, a), sub(c, a)];
        let normal = cross(u, v);
        let area = squared(normal);
        if area < 1e-14 {
            return None;
        }
        let old = cross(sub(bb, aa), sub(cc, aa));
        Some(Self {
            ids,
            origin: a,
            normal: scale(normal, area.sqrt().recip()),
            old_origin: aa,
            old_normal: super::unit(old, scale(normal, area.sqrt().recip())),
            edge: [u, v],
            lengths: [squared(u), dot(u, v), squared(v)],
            inverse: area.recip(),
            floor,
        })
    }

    fn weights(&self, p: Vec3) -> Option<[f32; 3]> {
        let rel = sub(p, self.origin);
        let [u, v] = self.edge.map(|axis| dot(axis, rel));
        let [a, b, c] = self.lengths;
        let s = (c * u - b * v) * self.inverse;
        let t = (a * v - b * u) * self.inverse;
        let weights = [1.0 - s - t, s, t];
        weights.iter().all(|&v| v >= 0.0).then_some(weights)
    }

    fn side(&self, p: Vec3) -> f32 {
        dot(sub(p, self.origin), self.normal)
    }

    fn previous_side(&self, p: Vec3) -> f32 {
        dot(sub(p, self.old_origin), self.old_normal)
    }

    fn vertex(&self, i: usize, points: &mut [Vec3], before: &[Vec3], mass: &[f32]) {
        let now = self.side(points[i]);
        let then = self.previous_side(before[i]);
        let side = if then.abs() > 0.0001 {
            then.signum()
        } else {
            now.signum()
        };
        let need = GAP - now * side;
        if need <= 0.0 || now.abs() > 0.04 {
            return;
        }
        if let Some(weights) = self.weights(points[i]) {
            self.push(i, weights, side, need, points, mass);
        }
    }

    fn crossing(&self, a: usize, b: usize, points: &mut [Vec3], before: &[Vec3], mass: &[f32]) {
        let da = self.side(points[a]);
        let db = self.side(points[b]);
        if da * db >= 0.0 {
            return;
        }
        let place = super::mix(points[a], points[b], da / (da - db));
        let Some(weights) = self.weights(place) else {
            return;
        };
        let old = [a, b].map(|i| self.previous_side(before[i]));
        let (i, d) = if mass[b] == 0.0
            || mass[a] > 0.0
                && (old[0] * da < 0.0 && old[1] * db >= 0.0
                    || da.abs() <= db.abs() && old[1] * db >= 0.0)
        {
            (a, da)
        } else {
            (b, db)
        };
        self.push(i, weights, -d.signum(), GAP + d.abs(), points, mass);
    }

    fn push(
        &self,
        vertex: usize,
        weights: [f32; 3],
        side: f32,
        amount: f32,
        points: &mut [Vec3],
        mass: &[f32],
    ) {
        let up = self.normal[2] * side;
        // A layer on the floor cannot pay its share by moving through the
        // floor. Transfer that share to the upper layer instead.
        let movable = |i: usize, vertical: f32| {
            if vertical < -0.15 && points[i][2] <= self.floor + 0.0015 {
                0.0
            } else {
                mass[i]
            }
        };
        let vertex_mass = movable(vertex, up);
        let face_mass = self.ids.map(|i| movable(i, -up));
        let denominator = vertex_mass
            + face_mass
                .iter()
                .zip(weights)
                .map(|(&m, w)| w * w * m)
                .sum::<f32>();
        if denominator <= 0.0 {
            return;
        }
        let delta = scale(self.normal, side * amount.min(0.035) / denominator);
        points[vertex] = add(points[vertex], scale(delta, vertex_mass));
        for ((&i, w), m) in self.ids.iter().zip(weights).zip(face_mass) {
            points[i] = sub(points[i], scale(delta, w * m));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cloth_floor_sweep_stops_a_layer_crossing() {
        let faces = [[0, 1, 2], [3, 4, 5]];
        let before = [
            [0.0, 0.0, 0.005],
            [1.0, 0.0, 0.005],
            [0.0, 1.0, 0.005],
            [0.2, 0.2, 0.030],
            [0.6, 0.2, 0.030],
            [0.2, 0.6, 0.030],
        ];
        let mut points = before;
        points[3][2] = -0.02;
        let mut contact = SelfContact::new(&faces, 0.005);
        contact.affected.resize(points.len(), false);
        assert!(contact.crossings(&points, false));
        contact.finish_on_floor(&mut points, &before, &[1.0; 6], |_| {});
        assert!(!contact.crossings(&points, false));
        assert!(points[3][2] < before[3][2]);
    }
}
