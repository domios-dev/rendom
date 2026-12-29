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
    pub free_root: bool,
    pub stream: f32,
    pub stream_dir: Vec3,
    pub lag: f32,
    pub smooth_ribbon: bool,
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

    pub fn set_stream_dir(&mut self, dir: Vec3) {
        self.material.stream_dir = dir;
    }

    pub fn material(&self) -> Material {
        self.material
    }

    pub fn half_thickness(&self) -> f32 {
        (self.material.width * 0.045).clamp(0.004, 0.018)
    }

    fn predict(
        &mut self,
        authored: &[Vec3],
        crosswise: Vec3,
        time_s: f32,
        wind: &impl Fn(Vec3) -> Vec3,
    ) {
        self.points[0] = authored[0];
        let m = self.material;
        let has_stream_or_lag = m.stream > 0.0 || m.lag > 0.0;
        let base_damping = (-m.damping * DT).exp();
        let stream_dir = if has_stream_or_lag {
            if dot(m.stream_dir, m.stream_dir) > 1e-6 {
                direction(m.stream_dir, [-1.0, 0.0, 0.0])
            } else {
                let rest = sub(*authored.last().unwrap_or(&authored[0]), authored[0]);
                direction([rest[0], rest[1], 0.0], [-1.0, 0.0, 0.0])
            }
        } else {
            [0.0; 3]
        };
        let side_dir = [-stream_dir[1], stream_dir[0], 0.0];
        let last_idx = (self.points.len().saturating_sub(1)).max(1) as f32;
        for i in 1..self.points.len() {
            let at = self.points[i];
            let frac = i as f32 / last_idx;
            // Keep the first half of a lagged secondary tail coupled to the primary
            // tail over the shoulder so both leave as one broad shape and part from
            // about half the length with a clean narrow gap.
            let eff_lag = if m.lag > 0.0 {
                let split = ((frac - 0.38) / 0.32).clamp(0.0, 1.0);
                m.lag * split
            } else {
                0.0
            };
            let eff_weight = if eff_lag > 0.0 {
                m.weight * (1.0 + 0.25 * eff_lag)
            } else {
                m.weight
            };
            let damping = if eff_lag > 0.0 {
                (-(m.damping / (1.0 + 0.15 * eff_lag)) * DT).exp()
            } else {
                base_damping
            };
            let eff_stream = if m.stream > 0.0 {
                m.stream / (1.0 + 0.13 * eff_lag)
            } else {
                0.0
            };
            let tangent = direction(sub(at, self.points[i - 1]), [0.0, 0.0, -1.0]);
            let normal = direction(cross(tangent, crosswise), [0.0; 3]);
            let mut air = if eff_lag > 0.0 {
                wind(sub(at, scale(stream_dir, eff_lag * 0.9)))
            } else {
                wind(at)
            };
            let raw_along = dot(air, stream_dir);
            if eff_stream > 0.0 && raw_along < eff_stream {
                air = add(air, scale(stream_dir, eff_stream - raw_along));
            }
            let relative = sub(air, self.velocities[i]);
            let speed = length(relative);
            let incidence = dot(relative, normal) / speed.max(1e-6);
            // Area and mass both scale with a link's length and width. A small
            // edge area remains when the band is exactly along the flow.
            let pressure = 0.6125 * m.drag * speed / eff_weight;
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
            let mut force = add(add(add(drag, lift), add(memory, bend)), [0.0, 0.0, -9.81]);
            let brake = pressure * (0.12 + 0.88 * incidence.abs());
            if eff_stream > 0.0 {
                let flow = eff_stream.max(raw_along.max(0.0));
                // Tapered horizontal draft: stronger near the shoulder so the scarf
                // arches out into a long bow in light wind while strong wind lifts it level.
                let bow = 1.32 - 0.82 * frac;
                let pull = (0.38 * eff_stream * eff_stream * bow).min(30.0);
                // Non-resonant traveling double-bend (S) aerodynamic wave from shoulder
                // to tip, phase-lagged on the outer half of secondary tails.
                let phase = 5.35 * (time_s - eff_lag * 0.30) - 7.1 * frac;
                let phase2 = 3.45 * (time_s - eff_lag * 0.38) - 4.5 * frac + 1.45 * eff_lag;
                let amp = frac.powf(0.82) * (0.55 + 0.38 * (flow / 3.0).clamp(0.0, 2.0));
                let wave_z = 6.8 * amp * phase.sin() + 2.4 * amp * phase2.sin();
                let wave_side = 4.2 * amp * phase2.cos();
                force = add(
                    force,
                    add(
                        scale(stream_dir, pull),
                        add(scale(side_dir, wave_side), [0.0, 0.0, wave_z]),
                    ),
                );
            }

            // Integrate quadratic drag implicitly along the current relative flow.
            let acceleration = scale(force, 1.0 / (1.0 + brake * DT));
            let v = add(scale(self.velocities[i], damping), scale(acceleration, DT));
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
        if i == 1 && self.material.free_root {
            way
        } else {
            inside_cone(way, axis, self.material.cone, previous)
        }
    }

    fn lengths_and_limits(&mut self, authored: &[Vec3], old: &[Vec3]) {
        for i in 1..self.points.len() {
            let way = self.limited_way(i, self.points[i], authored, old);
            let previous = direction(sub(old[i], old[i - 1]), way);
            // Rotational drag damps short-wavelength bending and dissipates
            // energy continuously, without clipping to a fixed angular step.
            let change = sub(way, previous);
            let rotational_speed = length(change) / DT;
            let resistance = 0.03 + 0.012 * rotational_speed;
            let damped = direction(add(way, scale(previous, resistance)), way);
            self.points[i] = add(self.points[i - 1], scale(damped, self.lengths[i - 1]));
        }
    }

    fn turn_link(&mut self, i: usize, way: Vec3) {
        let position = add(self.points[i - 1], scale(way, self.lengths[i - 1]));
        let delta = sub(position, self.points[i]);
        for point in &mut self.points[i..] {
            *point = add(*point, delta);
        }
    }

    fn ground_contact(&mut self, ground: f32, normals: &mut [Vec3]) {
        let radius = self.half_thickness();
        for i in 1..self.points.len() {
            let before = self.points[i - 1];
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
    pub fn clamp_lateral(&mut self, center: Vec3, right: Vec3, max_abs_lat: f32) {
        let base_lat = dot(sub(self.points[0], center), right);
        for i in 1..self.points.len() {
            let prev = self.points[i - 1];
            let p = self.points[i];
            let lat = dot(sub(p, center), right);
            if lat.abs() <= max_abs_lat {
                continue;
            }
            let prev_lat = if i == 1 {
                base_lat
            } else {
                dot(sub(prev, center), right)
            };
            let target_lat = lat.clamp(-max_abs_lat, max_abs_lat);
            let link_len = self.lengths[i - 1];
            let d_lat = (target_lat - prev_lat).clamp(-0.98 * link_len, 0.98 * link_len);
            let rem = (link_len * link_len - d_lat * d_lat).max(0.0).sqrt();
            let raw = sub(p, prev);
            let sagittal = sub(raw, scale(right, dot(raw, right)));
            let sag_dir = direction(sagittal, [0.0, 0.0, -1.0]);
            self.points[i] = add(prev, add(scale(right, d_lat), scale(sag_dir, rem)));
        }
    }

    /// Keep every chain point on the positive side of a plane (`dot(p - origin, normal) >= 0`)
    /// while preserving exact link lengths.
    pub fn clamp_halfspace(&mut self, origin: Vec3, normal: Vec3, fallback_tangent: Vec3) {
        let normal = direction(normal, [0.0, 1.0, 0.0]);
        for i in 1..self.points.len() {
            let prev = self.points[i - 1];
            let p = self.points[i];
            if dot(sub(p, origin), normal) >= 0.0 {
                continue;
            }
            let link_len = self.lengths[i - 1];
            let prev_d = dot(sub(prev, origin), normal);
            let d_n = (-prev_d).clamp(-0.98 * link_len, 0.98 * link_len);
            let rem = (link_len * link_len - d_n * d_n).max(0.0).sqrt();
            let raw = sub(p, prev);
            let tang = sub(raw, scale(normal, dot(raw, normal)));
            let t_dir = direction(tang, fallback_tangent);
            self.points[i] = add(prev, add(scale(normal, d_n), scale(t_dir, rem)));
        }
    }
}

/// Advance all chains together so neighbouring garments share the same contact solve.
pub fn step(
    chains: &mut [Chain],
    authored: &[Vec<Vec3>],
    crosswise: &[Vec3],
    contact: impl FnMut(&mut [Chain], &mut [Vec<Vec3>]),
    ground: f32,
    wind: impl Fn(Vec3) -> Vec3,
) {
    step_with_post(chains, authored, crosswise, contact, |_| {}, ground, 0.0, wind);
}

/// Advance all chains with an optional post-length constraint pass (e.g. lateral coat width cap).
pub fn step_with_post(
    chains: &mut [Chain],
    authored: &[Vec<Vec3>],
    crosswise: &[Vec3],
    mut contact: impl FnMut(&mut [Chain], &mut [Vec<Vec3>]),
    mut post: impl FnMut(&mut [Chain]),
    ground: f32,
    time_s: f32,
    wind: impl Fn(Vec3) -> Vec3,
) {
    let old: Vec<_> = chains.iter().map(|chain| chain.points.clone()).collect();
    let mut normals: Vec<_> = old.iter().map(|p| vec![[0.0; 3]; p.len()]).collect();
    for ((chain, pose), across) in chains.iter_mut().zip(authored).zip(crosswise) {
        chain.predict(pose, *across, time_s, &wind);
    }
    for _ in 0..5 {
        for j in 1..chains.len() {
            let (left, right) = chains.split_at_mut(j);
            for (i, other) in left.iter_mut().enumerate() {
                separate(other, &mut right[0], &authored[i], &authored[j]);
            }
        }
        contact(chains, &mut normals);
        for (((chain, pose), previous), normal) in
            chains.iter_mut().zip(authored).zip(&old).zip(&mut normals)
        {
            chain.lengths_and_limits(pose, previous);
            chain.ground_contact(ground, normal);
        }
        post(chains);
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
            let emitted = normal
                .max(0.0)
                .min(dot(chain.velocities[i], n).max(0.0) + 0.04);
            let v = add(scale(tangent, 1.0 - friction), scale(n, emitted));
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
            let push = scale(normal, 0.12 * (clearance - dist) / mobility.max(0.5));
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
            free_root: false,
            stream: 0.0,
            stream_dir: [0.0; 3],
            lag: 0.0,
            smooth_ribbon: false,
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
                |_, _| {},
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
                |_, _| {},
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
                |_, _| {},
                0.0,
                |_| [speed, 0.0, 0.0],
            );
        }
        let p = chains[0].points[1];
        let expected = 0.6125 * m.drag * speed * speed * 0.12 / (m.weight * 9.81);
        assert!((p[0] / (2.0 - p[2]) - expected).abs() < 0.01);
        assert!((length(sub(p, rest[0])) - 0.5).abs() < 1e-5);
    }

    #[test]
    fn streaming_scarf_holds_length_and_lift_when_wind_drops_and_lags_second_tail() {
        let rest: Vec<Vec3> = (0..6).map(|i| [-0.12 * i as f32, 0.0, 1.5]).collect();
        let rest_len: f32 = rest.windows(2).map(|p| length(sub(p[1], p[0]))).sum();
        let mut ma = material();
        ma.stream = 3.8;
        ma.stream_dir = [-1.0, 0.0, 0.0];
        ma.cone = 22.0_f32.to_radians().cos();
        ma.free_root = true;
        ma.smooth_ribbon = true;
        let mut mb = ma;
        mb.lag = 1.0;

        let mut chains = [
            Chain::new(rest.clone(), ma, [0.0; 3]),
            Chain::new(rest.clone(), mb, [0.0; 3]),
        ];
        let authored = [rest.clone(), rest.clone()];
        let across = [[0.0, 1.0, 0.0]; 2];
        let mut max_phase_diff = 0.0_f32;
        for step_i in 0..(4 * HZ) {
            let t = step_i as f32 * DT;
            // Strong gust that drops completely to zero wind after 1.5 s.
            let gust = if t < 1.5 {
                let w = 5.0 * (1.0 - t / 1.5);
                [-w, 1.8 * (t * 6.0).sin(), 0.0]
            } else {
                [0.0, 0.0, 0.0]
            };
            step(&mut chains, &authored, &across, |_, _| {}, 0.0, |_| gust);
            for chain in &chains {
                let len: f32 = chain
                    .points
                    .windows(2)
                    .map(|p| length(sub(p[1], p[0])))
                    .sum();
                assert!((len - rest_len).abs() / rest_len < 1e-4);
            }
            let diff = length(sub(*chains[0].points.last().unwrap(), *chains[1].points.last().unwrap()));
            max_phase_diff = max_phase_diff.max(diff);
        }
        // Even in zero wind, the streaming scarf extends cleanly along -X (never collapses into a knot).
        let tip_a = *chains[0].points.last().unwrap();
        assert!(tip_a[0] < -0.65 * rest_len, "tip_a={tip_a:?}");
        // Two tails with different lag move distinctly rather than as one strip.
        assert!(max_phase_diff > 0.04, "max_phase_diff={max_phase_diff}");
    }

    #[test]
    fn clamp_lateral_enforces_width_while_preserving_exact_link_length() {
        let rest = vec![[0.16, 0.0, 0.9], [0.16, 0.0, 0.7], [0.16, 0.0, 0.5]];
        let mut chain = Chain::new(rest, material(), [0.0; 3]);
        // Flare far sideways (+X) and slightly forward (+Y).
        chain.points[1] = [0.30, 0.05, 0.72];
        chain.points[2] = [0.42, 0.10, 0.55];
        chain.clamp_lateral([0.0, 0.0, 0.9], [1.0, 0.0, 0.0], 0.20);
        for (i, p) in chain.points.iter().enumerate().skip(1) {
            assert!(p[0].abs() <= 0.2001, "point {i} exceeded lateral limit: {p:?}");
            let seg = length(sub(*p, chain.points[i - 1]));
            assert!((seg - chain.lengths[i - 1]).abs() < 1e-4, "seg {i} changed length: {seg}");
        }
    }
}
