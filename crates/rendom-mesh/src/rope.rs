//! A point-mass line with an inextensible backbone and one or two moving pins.

use rendom_core::math::{Vec3, add, cross, dot, scale, sub};

pub const MAX_LINKS: usize = 24;
const DOWN: Vec3 = [0.0, 0.0, -1.0];
const EPSILON: f32 = 1e-8;

fn magnitude(v: Vec3) -> f32 {
    dot(v, v).sqrt()
}

/// One integration state, in world metres and seconds.
pub struct Line {
    pub points: Vec<Vec3>,
    velocity: Vec<Vec3>,
    inverse_mass: Vec<f32>,
    length: f32,
}

impl Line {
    pub fn new(from: Vec3, to: Option<Vec3>, length: f32, masses: &[f32]) -> Option<Self> {
        let links = masses.len().checked_sub(1)?;
        if !(1..=MAX_LINKS).contains(&links)
            || !(length > 0.0)
            || masses.iter().any(|mass| !mass.is_finite() || *mass <= 0.0)
        {
            return None;
        }
        let mut line = Self {
            points: vec![from; links + 1],
            velocity: vec![[0.0; 3]; links + 1],
            inverse_mass: masses.iter().map(|mass| mass.recip()).collect(),
            length,
        };
        line.inverse_mass[0] = 0.0;
        if let Some(to) = to {
            line.inverse_mass[links] = 0.0;
            if !line.fits(from, to) {
                return None;
            }
            line.arc(from, to);
        } else {
            for (i, p) in line.points.iter_mut().enumerate() {
                *p = add(from, scale(DOWN, i as f32 * length));
            }
        }
        Some(line)
    }

    fn fits(&self, from: Vec3, to: Vec3) -> bool {
        let links = self.points.len() - 1;
        let distance = magnitude(sub(to, from));
        let total = self.length * links as f32;
        distance <= total * 1.00001 && (links > 1 || (distance - total).abs() <= total * 0.00001)
    }

    // Equal chords on a resting arc give a smooth start even for a slack line.
    fn arc(&mut self, from: Vec3, to: Vec3) {
        let links = self.points.len() - 1;
        let gap = sub(to, from);
        let distance = magnitude(gap);
        let along = if distance > EPSILON {
            scale(gap, distance.recip())
        } else {
            [1.0, 0.0, 0.0]
        };
        let dip = sub(DOWN, scale(along, dot(DOWN, along)));
        let dip = if magnitude(dip) > EPSILON {
            scale(dip, magnitude(dip).recip())
        } else {
            let normal = cross(along, [1.0, 0.0, 0.0]);
            scale(normal, magnitude(normal).recip())
        };
        let (mut low, mut high) = (0.0, std::f32::consts::TAU / links as f32);
        let chord = |i: usize, angle| (i as f32 + 0.5 - links as f32 * 0.5) * angle;
        for _ in 0..24 {
            let middle = (low + high) * 0.5;
            let span = (0..links).map(|i| chord(i, middle).cos()).sum::<f32>() * self.length;
            if span > distance {
                low = middle;
            } else {
                high = middle;
            }
        }
        self.points[0] = from;
        for i in 0..links {
            let (y, x) = chord(i, (low + high) * 0.5).sin_cos();
            self.points[i + 1] = add(
                self.points[i],
                scale(add(scale(along, x), scale(dip, -y)), self.length),
            );
        }
        self.points[links] = to;
    }

    /// Moves points under acceleration, then alternates contact with length projection.
    /// The caller can move the colliding points but must leave pinned points alone.
    pub fn step(
        &mut self,
        from: Vec3,
        to: Option<Vec3>,
        dt: f32,
        acceleration: impl Fn(usize, Vec3, Vec3) -> Vec3,
        mut contact: impl FnMut(&mut [Vec3], &[f32]),
    ) -> bool {
        let count = self.points.len();
        if to.is_some_and(|to| !self.fits(from, to)) {
            return false;
        }
        let mut before = [[0.0; 3]; MAX_LINKS + 1];
        before[..count].copy_from_slice(&self.points);
        for i in 0..count {
            if self.inverse_mass[i] > 0.0 {
                let speed = self.velocity[i];
                let moved = add(
                    scale(speed, (-1.9 * dt).exp()),
                    scale(acceleration(i, self.points[i], speed), dt),
                );
                self.points[i] = add(self.points[i], scale(moved, dt));
            }
        }
        self.points[0] = from;
        if let Some(to) = to {
            self.points[count - 1] = to;
            // A taut line between two pins has only one possible shape.
            if magnitude(sub(to, from)) >= self.length * (count - 1) as f32 * 0.99999 {
                for (i, p) in self.points.iter_mut().enumerate() {
                    *p = rendom_core::math::mix(from, to, i as f32 / (count - 1) as f32);
                }
                return true;
            }
        }
        let mut converged = false;
        for _ in 0..12 {
            contact(&mut self.points, &self.inverse_mass);
            if project_once(&mut self.points, &self.inverse_mass, self.length) < 0.0001 {
                converged = true;
                break;
            }
        }
        if !converged {
            for _ in 0..12 {
                if project_once(&mut self.points, &self.inverse_mass, self.length) < 0.0001 {
                    converged = true;
                    break;
                }
            }
        }
        for (i, point) in self.points.iter().enumerate() {
            self.velocity[i] = scale(sub(*point, before[i]), dt.recip());
        }
        converged
    }

    /// Reprojects interpolated samples to their physical length at shutter time.
    pub fn sample(points: &mut [Vec3], from: Vec3, to: Option<Vec3>, length: f32) -> bool {
        let count = points.len();
        let mut mass = [1.0; MAX_LINKS + 1];
        mass[0] = 0.0;
        points[0] = from;
        if let Some(to) = to {
            mass[count - 1] = 0.0;
            points[count - 1] = to;
            let span = magnitude(sub(to, from));
            let total = length * (count - 1) as f32;
            if span > total * 1.00001 || count == 2 && (span - total).abs() > total * 0.00001 {
                return false;
            }
            if span >= total * 0.99999 {
                for (i, p) in points.iter_mut().enumerate() {
                    *p = rendom_core::math::mix(from, to, i as f32 / (count - 1) as f32);
                }
                return true;
            }
        }
        for _ in 0..12 {
            if project_once(points, &mass[..count], length) < 0.0001 {
                return true;
            }
        }
        points
            .windows(2)
            .all(|p| (magnitude(sub(p[1], p[0])) - length).abs() <= 0.001 * length)
    }
}

/// Solve all link constraints together. Adjacent links share one point, so
/// the mass-weighted Jacobian is tridiagonal and a sweep is linear in links.
fn project_once(points: &mut [Vec3], mass: &[f32], length: f32) -> f32 {
    let links = points.len() - 1;
    let mut axis = [[0.0; 3]; MAX_LINKS];
    let mut diagonal = [0.0; MAX_LINKS];
    let mut coupling = [0.0; MAX_LINKS];
    let mut rhs = [0.0; MAX_LINKS];
    let mut largest: f32 = 0.0;
    for i in 0..links {
        let delta = sub(points[i + 1], points[i]);
        let span = magnitude(delta);
        axis[i] = if span > EPSILON {
            scale(delta, span.recip())
        } else {
            DOWN
        };
        rhs[i] = length - span;
        largest = largest.max(rhs[i].abs() / length);
        diagonal[i] = mass[i] + mass[i + 1] + EPSILON;
        if i > 0 {
            coupling[i] = -mass[i] * dot(axis[i - 1], axis[i]);
        }
    }
    if largest < 0.0001 {
        return largest;
    }
    for i in 1..links {
        let factor = coupling[i] / diagonal[i - 1];
        diagonal[i] = (diagonal[i] - factor * coupling[i]).max(EPSILON);
        rhs[i] -= factor * rhs[i - 1];
    }
    for i in (0..links).rev() {
        let after = if i + 1 < links {
            coupling[i + 1] * rhs[i + 1]
        } else {
            0.0
        };
        rhs[i] = (rhs[i] - after) / diagonal[i];
    }
    for i in 0..links {
        points[i] = sub(points[i], scale(axis[i], mass[i] * rhs[i]));
        points[i + 1] = add(points[i + 1], scale(axis[i], mass[i + 1] * rhs[i]));
    }
    largest
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cloth_line_holds_lengths_with_moving_pins_and_floor() {
        let from = [-1.0, 0.0, 1.0];
        let to = [1.0, 0.0, 1.0];
        let length = 0.12;
        let mut line = Line::new(from, Some(to), length, &[1.0; 25]).unwrap();
        for i in 0..400 {
            let moving = add(to, [0.0, (i as f32 * 0.0006).min(0.15), 0.0]);
            assert!(line.step(
                from,
                Some(moving),
                1.0 / 120.0,
                |_, _, _| [0.0, 3.0, -9.81],
                |points, mass| for (point, &mass) in points.iter_mut().zip(mass) {
                    if mass > 0.0 {
                        point[2] = point[2].max(0.20);
                    }
                },
            ));
            assert_eq!(line.points[24], moving);
            for pair in line.points.windows(2) {
                assert!((magnitude(sub(pair[1], pair[0])) - length).abs() <= 0.001 * length);
            }
            assert!(line.points.iter().all(|p| p[2] >= 0.199));
        }
    }
}
