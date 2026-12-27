//! Fixed-step, world-space cloth links and contacts.

use rendom_core::math::{Vec3, add, cross, dot, normalize, scale, sub};

pub const HZ: i64 = 120;
pub const DT: f32 = 1.0 / HZ as f32;

#[derive(Clone, Copy, Debug)]
pub struct Material {
    pub weight: f32,
    pub width: f32,
    pub drag: f32,
    pub damping: f32,
    pub stiffness: f32,
    pub friction: f32,
    pub bend: f32,
    pub cone: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Capsule {
    pub a: Vec3,
    pub b: Vec3,
    pub radius: f32,
}

impl Capsule {
    pub fn nearest(self, point: Vec3) -> Vec3 {
        let span = sub(self.b, self.a);
        let part = dot(sub(point, self.a), span) / dot(span, span).max(1e-12);
        add(self.a, scale(span, part.clamp(0.0, 1.0)))
    }

    fn near_link(self, a: Vec3, b: Vec3, margin: f32) -> bool {
        let reach = self.radius + margin;
        (0..3).all(|axis| {
            self.a[axis].min(self.b[axis]) <= a[axis].max(b[axis]) + reach
                && a[axis].min(b[axis]) <= self.a[axis].max(self.b[axis]) + reach
        })
    }
}

pub struct Chain {
    pub points: Vec<Vec3>,
    pub lengths: Vec<f32>,
    velocities: Vec<Vec3>,
    material: Material,
}

fn length(v: Vec3) -> f32 {
    dot(v, v).sqrt()
}

fn direction(v: Vec3, fallback: Vec3) -> Vec3 {
    let len = length(v);
    if len > 1e-8 {
        scale(v, 1.0 / len)
    } else {
        fallback
    }
}

fn inside_cone(way: Vec3, axis: Vec3, limit: f32, hint: Vec3) -> Vec3 {
    let alignment = dot(way, axis);
    if alignment >= limit {
        return way;
    }
    let lateral = sub(way, scale(axis, alignment));
    let sideways = sub(hint, scale(axis, dot(hint, axis)));
    let fallback = if axis[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let lateral = direction(
        lateral,
        direction(sideways, normalize(cross(axis, fallback))),
    );
    add(
        scale(axis, limit),
        scale(lateral, (1.0 - limit * limit).sqrt()),
    )
}

impl Chain {
    pub fn new(points: Vec<Vec3>, material: Material, velocity: Vec3) -> Self {
        let lengths = points.windows(2).map(|p| length(sub(p[1], p[0]))).collect();
        let velocities = vec![velocity; points.len()];
        Self {
            points,
            lengths,
            velocities,
            material,
        }
    }

    pub fn transport(&mut self, map: impl Fn(Vec3) -> Vec3, twist: impl Fn(Vec3) -> Vec3) {
        for p in &mut self.points {
            *p = map(*p);
        }
        for v in &mut self.velocities {
            *v = twist(*v);
        }
    }

    fn half_thickness(&self) -> f32 {
        (self.material.width * 0.045).clamp(0.004, 0.018)
    }

    fn predict(&mut self, authored: &[Vec3], crosswise: Vec3, wind: &impl Fn(Vec3) -> Vec3) {
        self.points[0] = authored[0];
        let m = self.material;
        let damping = (-m.damping * DT).exp();
        for i in 1..self.points.len() {
            let at = self.points[i];
            let tangent = direction(sub(at, self.points[i - 1]), [0.0, 0.0, -1.0]);
            let normal = direction(cross(tangent, crosswise), [0.0; 3]);
            let relative = sub(wind(at), self.velocities[i]);
            let speed = length(relative);
            let incidence = dot(relative, normal) / speed.max(1e-6);
            // Area and mass both scale with a link's length and width. A small
            // edge area remains when the band is exactly along the flow.
            let pressure = 0.6125 * m.drag * speed / m.weight;
            let drag = scale(relative, pressure * (0.12 + 0.88 * incidence.abs()));
            let lift = scale(
                sub(normal, scale(relative, incidence / speed.max(1e-6))),
                pressure * speed * 0.18 * incidence,
            );
            let bend = if i + 1 < self.points.len() {
                scale(
                    sub(add(self.points[i - 1], self.points[i + 1]), scale(at, 2.0)),
                    m.bend,
                )
            } else {
                [0.0; 3]
            };
            let memory = scale(sub(authored[i], at), m.stiffness);
            let force = add(add(add(drag, lift), add(memory, bend)), [0.0, 0.0, -9.81]);
            let force = scale(force, 1.0_f32.min(350.0 / length(force).max(1e-6)));
            let v = add(scale(self.velocities[i], damping), scale(force, DT));
            self.points[i] = add(at, scale(v, DT));
        }
    }

    fn limited_way(&self, i: usize, target: Vec3, authored: &[Vec3], old: &[Vec3]) -> Vec3 {
        let base = self.points[i - 1];
        let rest = direction(sub(authored[i], authored[i - 1]), [0.0, 0.0, -1.0]);
        let axis = if i > 1 {
            direction(sub(base, self.points[i - 2]), rest)
        } else {
            rest
        };
        let previous = direction(sub(old[i], old[i - 1]), rest);
        let way = direction(sub(target, base), previous);
        let way = inside_cone(way, axis, self.material.cone, previous);
        // Keep contact corrections angular as well as inertial. Over a render
        // frame even a small angular correction moves the end of a long scarf.
        inside_cone(way, previous, 0.9996, axis)
    }

    fn lengths_and_limits(&mut self, authored: &[Vec3], old: &[Vec3]) {
        for i in 1..self.points.len() {
            let way = self.limited_way(i, self.points[i], authored, old);
            self.points[i] = add(self.points[i - 1], scale(way, self.lengths[i - 1]));
        }
    }

    fn turn_link(&mut self, i: usize, way: Vec3) {
        let position = add(self.points[i - 1], scale(way, self.lengths[i - 1]));
        let delta = sub(position, self.points[i]);
        for point in &mut self.points[i..] {
            *point = add(*point, delta);
        }
    }

    fn contact(
        &mut self,
        capsules: &[Capsule],
        ground: f32,
        authored: &[Vec3],
        old: &[Vec3],
        across: Vec3,
        normals: &mut [Vec3],
    ) {
        let radius = self.half_thickness();
        let width = self.material.width * 0.38;
        for i in 1..self.points.len() {
            let before = self.points[i - 1];
            let after = self.points[i];
            let max_push = self.lengths[i - 1] * 0.25;
            for capsule in capsules
                .iter()
                .filter(|c| c.near_link(before, after, radius + width + max_push))
            {
                let axis = direction(sub(self.points[i], before), [0.0, 0.0, -1.0]);
                let across = direction(sub(across, scale(axis, dot(across, axis))), [0.0; 3]);
                let reach = capsule.radius + radius;
                // Check the edges as well as the centre. Correct the deepest
                // point first to avoid stacking several pushes from one limb.
                let mut contact = None;
                for part in [0.35, 0.70, 1.0] {
                    let center = add(before, scale(sub(self.points[i], before), part));
                    for edge in [-width, 0.0, width] {
                        let shift = scale(across, edge);
                        let point = add(center, shift);
                        let near = capsule.nearest(point);
                        let away = sub(point, near);
                        let gap = dot(away, away);
                        if gap >= reach * reach {
                            continue;
                        }
                        let carried = add(
                            add(
                                authored[i - 1],
                                scale(sub(authored[i], authored[i - 1]), part),
                            ),
                            shift,
                        );
                        let authored_side = sub(carried, capsule.nearest(carried));
                        if i == 1
                            && part < 0.5
                            && dot(authored_side, authored_side) < capsule.radius.powi(2)
                        {
                            // The seam can begin inside the body envelope.
                            continue;
                        }
                        let depth = reach - gap.sqrt();
                        let last =
                            add(add(old[i - 1], scale(sub(old[i], old[i - 1]), part)), shift);
                        let previous_side = direction(
                            sub(last, capsule.nearest(last)),
                            direction(authored_side, [1.0, 0.0, 0.0]),
                        );
                        let normal = inside_cone(
                            direction(away, previous_side),
                            previous_side,
                            0.35,
                            authored_side,
                        );
                        let distance = (depth / part).min(max_push);
                        if contact.is_none_or(|(previous, _)| distance > previous) {
                            contact = Some((distance, normal));
                        }
                    }
                }
                if let Some((distance, normal)) = contact {
                    let target = add(self.points[i], scale(normal, distance));
                    let way = self.limited_way(i, target, authored, old);
                    self.turn_link(i, way);
                    normals[i] = normal;
                }
            }

            // Constrain the height on the link's sphere instead of shortening
            // it against the ground. Endpoints are visited from root to tip.
            let surface = ground + radius;
            if self.points[i][2] < surface {
                let height =
                    ((surface - before[2]) / self.lengths[i - 1].max(1e-6)).clamp(-1.0, 1.0);
                let mut horizontal = sub(self.points[i], before);
                horizontal[2] = 0.0;
                let [x, y, _] = scale(
                    direction(horizontal, [1.0, 0.0, 0.0]),
                    (1.0 - height * height).sqrt(),
                );
                self.turn_link(i, [x, y, height]);
                normals[i] = [0.0, 0.0, 1.0];
            }
        }
    }
}

/// Advance all chains together so neighbouring garments share the same contact solve.
pub fn step(
    chains: &mut [Chain],
    authored: &[Vec<Vec3>],
    crosswise: &[Vec3],
    capsules: &[Capsule],
    ground: f32,
    wind: impl Fn(Vec3) -> Vec3,
) {
    let old: Vec<_> = chains.iter().map(|chain| chain.points.clone()).collect();
    let mut normals: Vec<_> = old.iter().map(|p| vec![[0.0; 3]; p.len()]).collect();
    for ((chain, pose), across) in chains.iter_mut().zip(authored).zip(crosswise) {
        chain.predict(pose, *across, &wind);
    }
    for _ in 0..5 {
        for j in 1..chains.len() {
            let (left, right) = chains.split_at_mut(j);
            for (i, other) in left.iter_mut().enumerate() {
                separate(other, &mut right[0], &authored[i], &authored[j]);
            }
        }
        for ((((chain, pose), previous), across), normal) in chains
            .iter_mut()
            .zip(authored)
            .zip(&old)
            .zip(crosswise)
            .zip(&mut normals)
        {
            chain.lengths_and_limits(pose, previous);
            chain.contact(capsules, ground, pose, previous, *across, normal);
        }
    }
    for ((chain, old), normals) in chains.iter_mut().zip(old).zip(normals) {
        for (i, (p, before)) in chain.points.iter().zip(old).enumerate() {
            let v = scale(sub(*p, before), 1.0 / DT);
            let n = normals[i];
            let normal = dot(n, v);
            let tangent = sub(v, scale(n, normal));
            let friction = if n == [0.0; 3] {
                0.0
            } else {
                chain.material.friction
            };
            let v = add(scale(tangent, 1.0 - friction), scale(n, normal.max(0.0)));
            chain.velocities[i] = scale(v, 1.0_f32.min(7.5 / length(v).max(1e-6)));
        }
    }
}

fn nearest_on_links(a: [Vec3; 2], b: [Vec3; 2]) -> (f32, f32, Vec3) {
    let u = sub(a[1], a[0]);
    let v = sub(b[1], b[0]);
    let w = sub(a[0], b[0]);
    let uu = dot(u, u).max(1e-12);
    let vv = dot(v, v).max(1e-12);
    let uv = dot(u, v);
    let uw = dot(u, w);
    let vw = dot(v, w);
    let determinant = uu * vv - uv * uv;
    let s = if determinant > 1e-11 {
        ((uv * vw - vv * uw) / determinant).clamp(0.0, 1.0)
    } else {
        0.5
    };
    let t = (vw + uv * s) / vv;
    let (s, t) = if t < 0.0 {
        ((-uw / uu).clamp(0.0, 1.0), 0.0)
    } else if t > 1.0 {
        (((uv - uw) / uu).clamp(0.0, 1.0), 1.0)
    } else {
        (s, t)
    };
    let away = add(scale(w, -1.0), sub(scale(v, t), scale(u, s)));
    (s, t, away)
}

fn separate(a: &mut Chain, b: &mut Chain, rest_a: &[Vec3], rest_b: &[Vec3]) {
    let clearance = a.half_thickness() + b.half_thickness();
    for i in 1..a.points.len() {
        for j in 1..b.points.len() {
            let edges_a = [a.points[i - 1], a.points[i]];
            let edges_b = [b.points[j - 1], b.points[j]];
            let bounds_b = Capsule {
                a: edges_b[0],
                b: edges_b[1],
                radius: clearance,
            };
            if !bounds_b.near_link(edges_a[0], edges_a[1], 0.0) {
                continue;
            }
            let (s, t, delta) = nearest_on_links(edges_a, edges_b);
            let dist = length(delta);
            if dist >= clearance {
                continue;
            }
            let (_, _, rest) =
                nearest_on_links([rest_a[i - 1], rest_a[i]], [rest_b[j - 1], rest_b[j]]);
            if length(rest) <= clearance {
                continue; // Authored seams can touch.
            }
            let outside = direction(rest, [1.0, 0.0, 0.0]);
            let normal = inside_cone(direction(delta, outside), outside, 0.15, rest);
            let left_a = if i > 1 { 1.0 - s } else { 0.0 };
            let left_b = if j > 1 { 1.0 - t } else { 0.0 };
            let mobility = left_a * left_a + s * s + left_b * left_b + t * t;
            let push = scale(normal, (clearance - dist) / mobility.max(0.5));
            a.points[i - 1] = sub(a.points[i - 1], scale(push, left_a));
            a.points[i] = sub(a.points[i], scale(push, s));
            b.points[j - 1] = add(b.points[j - 1], scale(push, left_b));
            b.points[j] = add(b.points[j], scale(push, t));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn material() -> Material {
        Material {
            weight: 0.2,
            width: 0.1,
            drag: 1.0,
            damping: 1.0,
            stiffness: 0.0,
            friction: 0.2,
            bend: 0.0,
            cone: -0.5,
        }
    }

    #[test]
    fn still_air_does_not_move_a_hanging_chain() {
        let rest = vec![[0.0, 0.0, 2.0], [0.0, 0.0, 1.5], [0.0, 0.0, 1.0]];
        let mut chains = [Chain::new(rest.clone(), material(), [0.0; 3])];
        for _ in 0..240 {
            step(
                &mut chains,
                std::slice::from_ref(&rest),
                &[[0.0, 1.0, 0.0]],
                &[],
                0.0,
                |_| [0.0; 3],
            );
        }
        assert_eq!(chains[0].points, rest);
    }

    #[test]
    fn a_displaced_link_loses_energy_in_still_air() {
        let rest = vec![[0.0, 0.0, 2.0], [0.0, 0.0, 1.5]];
        let initial = vec![[0.0, 0.0, 2.0], [0.3, 0.0, 1.6]];
        let mut chains = [Chain::new(initial, material(), [0.0; 3])];
        let energy = |chain: &Chain| {
            let velocity = chain.velocities[1];
            0.5 * dot(velocity, velocity) + 9.81 * (chain.points[1][2] - 1.5)
        };
        let start = energy(&chains[0]);
        for _ in 0..(12 * HZ) {
            step(
                &mut chains,
                std::slice::from_ref(&rest),
                &[[0.0, 1.0, 0.0]],
                &[],
                0.0,
                |_| [0.0; 3],
            );
            assert!(energy(&chains[0]) <= start + 0.015);
        }
        assert!(energy(&chains[0]) < 0.002);
    }

    #[test]
    fn steady_wind_balances_gravity_and_drag() {
        let rest = vec![[0.0, 0.0, 2.0], [0.0, 0.0, 1.5]];
        let m = material();
        let mut chains = [Chain::new(rest.clone(), m, [0.0; 3])];
        let speed = 2.0_f32;
        // Across is parallel to the flow, so there is only edge drag and no lift.
        for _ in 0..(12 * HZ) {
            step(
                &mut chains,
                std::slice::from_ref(&rest),
                &[[1.0, 0.0, 0.0]],
                &[],
                0.0,
                |_| [speed, 0.0, 0.0],
            );
        }
        let p = chains[0].points[1];
        let expected = 0.6125 * m.drag * speed * speed * 0.12 / (m.weight * 9.81);
        assert!((p[0] / (2.0 - p[2]) - expected).abs() < 0.01);
        assert!((length(sub(p, rest[0])) - 0.5).abs() < 1e-5);
    }
}
