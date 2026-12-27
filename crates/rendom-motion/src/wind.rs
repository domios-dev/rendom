//! One world-space wind field. The clock describes both the current wind and the
//! distance its gusts have travelled, so steering or speeding up cannot move a gust discontinuously.

use crate::noise::vector;
use rendom_core::math::{Vec3, add, cross, dot, mix, normalize, scale, sub};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Preset {
    Calm,
    Breeze,
    WindyRidge,
    Storm,
    RidgeGust,
    DustDevil,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Wind {
    Preset(Preset),
    Defined(Settings),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Settings {
    /// Direction the air travels in, in degrees counterclockwise from +X toward +Y.
    pub direction: f32,
    /// Metres per second at reference height.
    pub speed: f32,
    pub gust_size: f32,
    pub gust_strength: f32,
    pub irregularity: f32,
    pub turbulence: f32,
    pub ground: f32,
    pub reference_height: f32,
    pub height_exponent: f32,
    pub seed: u32,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub keys: Vec<Key>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<Source>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Source {
    Vortex {
        position: Vec3,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        keys: Vec<PositionKey>,
        axis: Vec3,
        radius: f32,
        height: f32,
        spin: f32,
        pull: f32,
        lift: f32,
    },
    ObstacleEddies {
        obstacle: String,
    },
    Wake {
        object: String,
    },
    GustFront {
        position: Vec3,
        direction: f32,
        width: f32,
        speed: f32,
        strength: f32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PositionKey {
    pub at: f32,
    pub position: Vec3,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Key {
    pub at: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direction: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gust_strength: Option<f32>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            direction: 0.0,
            speed: 0.0,
            gust_size: 6.0,
            gust_strength: 0.0,
            irregularity: 0.5,
            turbulence: 0.0,
            ground: 0.0,
            reference_height: 2.0,
            height_exponent: 0.0,
            seed: 0,
            keys: Vec::new(),
            sources: Vec::new(),
        }
    }
}

impl Preset {
    pub fn settings(self) -> Settings {
        let (speed, gust_size, gust_strength, turbulence, height_exponent) = match self {
            Self::Calm => (0.0, 6.0, 0.0, 0.0, 0.0),
            Self::Breeze => (2.5, 6.0, 0.30, 0.08, 0.17),
            Self::WindyRidge => (8.0, 9.0, 0.55, 0.15, 0.18),
            Self::Storm => (20.0, 15.0, 0.75, 0.25, 0.22),
            Self::RidgeGust => (5.0, 7.0, 0.4, 0.09, 0.15),
            Self::DustDevil => (1.3, 5.0, 0.15, 0.05, 0.1),
        };
        let sources = match self {
            Self::RidgeGust => vec![Source::GustFront {
                position: [-8.0, 0.0, 0.0],
                direction: 0.0,
                width: 3.0,
                speed: 5.0,
                strength: 8.0,
            }],
            Self::DustDevil => vec![Source::Vortex {
                position: [0.0, 0.0, 1.8],
                keys: Vec::new(),
                axis: [0.0, 0.0, 1.0],
                radius: 2.8,
                height: 5.5,
                spin: 24.0,
                pull: 8.0,
                lift: 12.0,
            }],
            _ => Vec::new(),
        };
        Settings {
            speed,
            gust_size,
            gust_strength,
            turbulence,
            height_exponent,
            sources,
            ..Settings::default()
        }
    }
}

impl Wind {
    pub fn settings(&self) -> Settings {
        match self {
            Self::Preset(preset) => preset.settings(),
            Self::Defined(settings) => settings.clone(),
        }
    }
}

impl Settings {
    pub fn validate(&self) -> Result<(), &'static str> {
        let in_speed = |s: f32| (0.0..=150.0).contains(&s);
        let in_strength = |s: f32| (0.0..=3.0).contains(&s);
        if !self.direction.is_finite()
            || !self.ground.is_finite()
            || !in_speed(self.speed)
            || !in_strength(self.gust_strength)
            || !(0.05..=10_000.0).contains(&self.gust_size)
            || !(0.0..=4.0).contains(&self.irregularity)
            || !(0.0..=2.0).contains(&self.turbulence)
            || !(0.05..=10_000.0).contains(&self.reference_height)
            || !(0.0..=1.0).contains(&self.height_exponent)
        {
            return Err("invalid wind settings");
        }
        let mut previous = -1.0;
        for key in &self.keys {
            if !key.at.is_finite()
                || key.at < 0.0
                || key.at <= previous
                || key.direction.is_some_and(|d| !d.is_finite())
                || key.speed.is_some_and(|s| !in_speed(s))
                || key.gust_strength.is_some_and(|s| !in_strength(s))
                || (key.direction.is_none() && key.speed.is_none() && key.gust_strength.is_none())
            {
                return Err("wind keys must be valid, nonempty, and strictly increasing from zero");
            }
            previous = key.at;
        }
        for source in &self.sources {
            if let Source::GustFront { position, direction, width, speed, strength } = source {
                if !position.iter().all(|v| v.is_finite())
                    || !direction.is_finite()
                    || !(0.05..=10_000.0).contains(width)
                    || !in_speed(*speed)
                    || !in_speed(*strength)
                {
                    return Err("invalid wind gust front");
                }
                continue;
            }
            let Source::Vortex {
                position,
                keys,
                axis,
                radius,
                height,
                spin,
                pull,
                lift,
            } = source
            else {
                return Err(match source {
                    Source::ObstacleEddies { .. } => "wind obstacle eddies are not yet supported",
                    Source::Wake { .. } => "wind wakes are not yet supported",
                    _ => unreachable!(),
                });
            };
            let finite_place = |p: &Vec3| p.iter().all(|v| v.is_finite());
            if !finite_place(position)
                || !finite_place(axis)
                || !(0.0001..=1e8).contains(&dot(*axis, *axis))
                || ![radius, height]
                    .iter()
                    .all(|v| (0.05..=10_000.0).contains(*v))
                || ![spin, pull, lift]
                    .iter()
                    .all(|v| (-150.0..=150.0).contains(*v))
            {
                return Err("invalid wind vortex");
            }
            let mut last = -1.0;
            for key in keys {
                if !key.at.is_finite()
                    || key.at < 0.0
                    || key.at <= last
                    || !finite_place(&key.position)
                {
                    return Err("invalid wind vortex position key");
                }
                last = key.at;
            }
        }
        Ok(())
    }
}

/// One span of the wind clock. The three vector coefficients give velocity
/// as a quadratic in the part of the span, with its exact antiderivative.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Span {
    pub at: f32,
    pub seconds: f32,
    pub travel: Vec3,
    pub constant: Vec3,
    pub linear: Vec3,
    pub quadratic: Vec3,
    pub scalar: [f32; 2],
    pub gust: [f32; 2],
}

impl Span {
    fn motion(&self, time: f32) -> (Vec3, Vec3, f32, f32) {
        let elapsed = time - self.at;
        let part = if self.seconds > 0.0 {
            elapsed / self.seconds
        } else {
            0.0
        };
        let mean = add(
            self.constant,
            scale(add(self.linear, scale(self.quadratic, part)), part),
        );
        let average = add(
            self.constant,
            scale(
                add(scale(self.linear, 0.5), scale(self.quadratic, part / 3.0)),
                part,
            ),
        );
        (
            mean,
            add(self.travel, scale(average, elapsed)),
            self.scalar[0] + self.scalar[1] * part,
            self.gust[0] + self.gust[1] * part,
        )
    }
}

/// Upload-ready vortex parameters at one film time. Each member is a full
/// Slang float4, so the structured buffer has the same layout on either side.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct VortexSample {
    pub position_radius: [f32; 4],
    pub axis_height: [f32; 4],
    pub speeds: [f32; 4],
}

pub struct Field {
    pub settings: Settings,
    pub spans: Vec<Span>,
    before: Span,
    vortices: Vec<Vortex>,
    fronts: Vec<Front>,
}

fn way(degrees: f32) -> Vec3 {
    let (y, x) = degrees.rem_euclid(360.0).to_radians().sin_cos();
    [x, y, 0.0]
}

fn key_at<T: Copy>(keys: &[(f32, T)], at: f32, mix: impl FnOnce(T, T, f32) -> T) -> T {
    let i = keys.partition_point(|k| k.0 <= at).saturating_sub(1);
    let (t, a) = keys[i];
    let at = at.max(t);
    keys.get(i + 1)
        .map_or(a, |&(end, b)| mix(a, b, (at - t) / (end - t)))
}

impl Field {
    pub fn new(settings: Settings) -> Result<Self, &'static str> {
        settings.validate()?;
        let mut directions = vec![(0.0, way(settings.direction))];
        let mut speeds = vec![(0.0, settings.speed)];
        let mut gusts = vec![(0.0, settings.gust_strength)];
        for key in &settings.keys {
            if let Some(value) = key.direction {
                put(&mut directions, key.at, way(value));
            }
            if let Some(value) = key.speed {
                put(&mut speeds, key.at, value);
            }
            if let Some(value) = key.gust_strength {
                put(&mut gusts, key.at, value);
            }
        }
        let times =
            std::iter::once(0.0).chain(settings.keys.iter().map(|k| k.at).filter(|at| *at > 0.0));
        let scalar_mix = |a, b, part| a + (b - a) * part;
        let mut nodes = times
            .map(|at| {
                (
                    at,
                    key_at(&directions, at, mix),
                    key_at(&speeds, at, scalar_mix),
                    key_at(&gusts, at, scalar_mix),
                )
            })
            .peekable();
        let mut spans = Vec::new();
        let mut travel = [0.0; 3];
        while let Some((at, direction, speed, gust)) = nodes.next() {
            let (end, next_direction, next_speed, next_gust) = nodes
                .peek()
                .copied()
                .unwrap_or((at, direction, speed, gust));
            let delta = sub(next_direction, direction);
            let speed_change = next_speed - speed;
            let span = Span {
                at,
                seconds: end - at,
                travel,
                constant: scale(direction, speed),
                linear: add(scale(direction, speed_change), scale(delta, speed)),
                quadratic: scale(delta, speed_change),
                scalar: [speed, speed_change],
                gust: [gust, next_gust - gust],
            };
            travel = span.motion(end).1;
            spans.push(span);
        }
        let before = Span {
            seconds: 0.0,
            linear: [0.0; 3],
            quadratic: [0.0; 3],
            scalar: [speeds[0].1, 0.0],
            gust: [gusts[0].1, 0.0],
            ..spans[0]
        };
        let vortices = settings
            .sources
            .iter()
            .filter_map(Vortex::from_source)
            .collect();
        let fronts = settings.sources.iter().filter_map(Front::from_source).collect();
        Ok(Self {
            settings,
            spans,
            before,
            vortices,
            fronts,
        })
    }

    pub fn span_at(&self, time: f32) -> &Span {
        let next = self.spans.partition_point(|span| span.at <= time);
        if next == 0 {
            &self.before
        } else {
            &self.spans[next - 1]
        }
    }

    /// Dynamic inputs of the field at this instant. Used for causal frame identities.
    pub fn clock_packet(&self, time: f32) -> (Vec3, Vec3, f32, f32, Vec<Vec3>) {
        let (mean, travel, speed, gust) = self.span_at(time).motion(time);
        let centers = self
            .vortices
            .iter()
            .map(|v| key_at(&v.keys, time, mix))
            .collect();
        (mean, travel, speed, gust, centers)
    }

    pub fn vortex_samples(&self, time: f32) -> impl Iterator<Item = VortexSample> + '_ {
        self.vortices.iter().map(move |v| v.at(time))
    }

    pub fn source_samples(&self, time: f32) -> impl Iterator<Item = VortexSample> + '_ {
        self.vortex_samples(time).chain(self.fronts.iter().map(move |front| front.at(time)))
    }

    pub fn has_sources(&self) -> bool {
        !self.vortices.is_empty() || !self.fronts.is_empty()
    }

    /// The velocity of the air at a point in metres, at film time in seconds.
    pub fn velocity(&self, place: Vec3, time: f32) -> Vec3 {
        let (mean, travel, speed, strength) = self.span_at(time).motion(time);
        let s = &self.settings;
        let height = ((place[2] - s.ground) / s.reference_height)
            .max(0.01)
            .powf(s.height_exponent);
        let advected = scale(sub(place, travel), 1.0 / s.gust_size);
        let mean = scale(mean, height);
        let mut velocity = mean;
        if strength != 0.0 && speed != 0.0 {
            let gust = sample(s.seed, advected, time * s.irregularity / 5.0);
            velocity = add(velocity, scale(mean, gust[0] * strength));
        }
        let above_ground = (place[2] - s.ground).max(0.0);
        if s.turbulence != 0.0 && speed != 0.0 {
            let wall = (above_ground / s.reference_height).min(1.0);
            let fade = wall * wall * (3.0 - 2.0 * wall);
            // Curl of the potential multiplied by the wall envelope. The extra
            // term is the product rule and keeps the result divergence-free.
            let eddy_scale = 3.0 / s.gust_size;
            let gradient = 6.0 * wall * (1.0 - wall) / (s.reference_height * eddy_scale);
            let (curl, potential) = eddy(
                s.seed ^ 0x7ea9_d48b,
                scale(advected, 3.0),
                time * s.irregularity,
            );
            let wall_curl = cross([0.0, 0.0, gradient], potential);
            velocity = add(
                velocity,
                scale(add(scale(curl, fade), wall_curl), speed * s.turbulence),
            );
        }
        for vortex in &self.vortices {
            velocity = add(velocity, vortex.velocity(place, time, above_ground));
        }
        for front in &self.fronts {
            let across = dot(sub(place, front.center(time)), front.way) / front.width;
            let high = above_ground / (0.6 * front.width);
            let ridge = (1.0 - across * across).max(0.0);
            let roof = (1.0 - high).max(0.0);
            let along = ridge * ridge * roof * (1.0 - 3.0 * high);
            let up = (4.0 * 0.6) * across * ridge * high * roof * roof;
            velocity = add(velocity, scale(add(scale(front.way, along), [0.0, 0.0, up]), front.strength));
        }
        velocity
    }
}

struct Front {
    position: Vec3,
    way: Vec3,
    width: f32,
    speed: f32,
    strength: f32,
}

impl Front {
    fn from_source(source: &Source) -> Option<Self> {
        let Source::GustFront { position, direction, width, speed, strength } = *source else {
            return None;
        };
        Some(Self { position, way: way(direction), width, speed, strength })
    }

    fn center(&self, time: f32) -> Vec3 {
        add(self.position, scale(self.way, self.speed * time))
    }

    fn at(&self, time: f32) -> VortexSample {
        let [x, y, z] = self.center(time);
        VortexSample {
            position_radius: [x, y, z, self.width],
            axis_height: [self.way[0], self.way[1], 0.0, 0.6 * self.width],
            speeds: [self.strength, 0.0, 0.0, 1.0],
        }
    }
}

struct Vortex {
    keys: Vec<(f32, Vec3)>,
    axis: Vec3,
    radius: f32,
    height: f32,
    spin: f32,
    pull: f32,
    lift: f32,
}

impl Vortex {
    fn from_source(source: &Source) -> Option<Self> {
        let Source::Vortex {
            position,
            keys,
            axis,
            radius,
            height,
            spin,
            pull,
            lift,
        } = source
        else {
            return None;
        };
        let mut positions = vec![(0.0, *position)];
        for key in keys {
            put(&mut positions, key.at, key.position);
        }
        Some(Self {
            keys: positions,
            axis: normalize(*axis),
            radius: *radius,
            height: *height,
            spin: *spin,
            pull: *pull,
            lift: *lift,
        })
    }

    fn at(&self, time: f32) -> VortexSample {
        let [x, y, z] = key_at(&self.keys, time, mix);
        let [ax, ay, az] = self.axis;
        VortexSample {
            position_radius: [x, y, z, self.radius],
            axis_height: [ax, ay, az, self.height],
            speeds: [self.spin, self.pull, self.lift, 0.0],
        }
    }

    fn velocity(&self, place: Vec3, time: f32, above_ground: f32) -> Vec3 {
        let delta = sub(place, key_at(&self.keys, time, mix));
        let axial = dot(delta, self.axis);
        let radial = scale(sub(delta, scale(self.axis, axial)), 1.0 / self.radius);
        let radius_fade = (1.0 - dot(radial, radial)).max(0.0);
        let height_fade = (1.0 - (2.0 * axial / self.height).powi(2)).max(0.0);
        let fade = (radius_fade * height_fade).powi(2);
        let mut velocity = add(
            add(
                scale(cross(self.axis, radial), self.spin),
                scale(radial, -self.pull),
            ),
            scale(self.axis, self.lift),
        );
        velocity[2] *= (above_ground / self.radius).min(1.0);
        scale(velocity, fade)
    }
}

/// Analytic curl of a smooth random vector potential. Interpolation and its
/// derivatives share the same 16 corner hashes.
fn eddy(seed: u32, [x, y, z]: Vec3, time: f32) -> (Vec3, Vec3) {
    let point = [x, y, z, time];
    let cell = point.map(f32::floor);
    let at = cell.map(|c| c as i32);
    let part: [f32; 4] = std::array::from_fn(|i| point[i] - cell[i]);
    let soft = part.map(|t| t * t * t * (t * (t * 6.0 - 15.0) + 10.0));
    let deriv = part.map(|t| 30.0 * t * t * (t - 1.0) * (t - 1.0));
    let mut curl = [0.0; 3];
    let mut potential = [0.0; 3];
    for corner in 0..16 {
        let side: [i32; 4] = std::array::from_fn(|i| (corner >> i) & 1);
        let lattice: [u32; 4] = std::array::from_fn(|i| at[i].wrapping_add(side[i]) as u32);
        let w: [f32; 4] =
            std::array::from_fn(|i| if side[i] == 1 { soft[i] } else { 1.0 - soft[i] });
        let d: [f32; 3] = std::array::from_fn(|i| if side[i] == 1 { deriv[i] } else { -deriv[i] });
        let h = rendom_core::random::of_sample(
            seed.into(),
            lattice[3],
            [lattice[0], lattice[1]],
            lattice[2],
            0,
        );
        let noise = std::array::from_fn(|i| ((h >> (10 * i)) & 1023) as f32 / 511.5 - 1.0);
        let gradient = scale(
            [d[0] * w[1] * w[2], w[0] * d[1] * w[2], w[0] * w[1] * d[2]],
            w[3],
        );
        curl = add(curl, cross(gradient, noise));
        potential = add(potential, scale(noise, w[0] * w[1] * w[2] * w[3]));
    }
    (curl, potential)
}

fn put<T>(keys: &mut Vec<(f32, T)>, at: f32, value: T) {
    if at == 0.0 {
        keys[0] = (at, value);
    } else {
        keys.push((at, value));
    }
}

fn sample(seed: u32, [x, y, z]: Vec3, time: f32) -> Vec3 {
    let here = [x, y, z, time];
    let cell = here.map(f32::floor);
    vector(
        seed,
        cell.map(|c| c as i32),
        std::array::from_fn(|i| here[i] - cell[i]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn advection_integrates_a_speed_ramp_and_a_turn() {
        let field = Field::new(Settings {
            speed: 2.0,
            keys: vec![Key {
                at: 2.0,
                speed: Some(4.0),
                direction: Some(90.0),
                gust_strength: None,
            }],
            ..Settings::default()
        })
        .unwrap();
        let (_, travel, _, _) = field.span_at(2.0).motion(2.0);
        assert!((travel[0] - 8.0 / 3.0).abs() < 1e-5);
        assert!((travel[1] - 10.0 / 3.0).abs() < 1e-5);
        let (_, before, _, _) = field.span_at(1.9999).motion(1.9999);
        let (_, after, _, _) = field.span_at(2.0001).motion(2.0001);
        assert!((after[1] - before[1]).abs() < 0.001);
    }

    #[test]
    fn keyed_gust_and_noise_are_continuous() {
        let field = Field::new(Settings {
            keys: vec![Key {
                at: 2.0,
                speed: Some(10.0),
                direction: None,
                gust_strength: Some(0.9),
            }],
            ..Preset::WindyRidge.settings()
        })
        .unwrap();
        let p = [-11.0, 7.0, 1.2];
        let velocity = |t| field.velocity(p, t);
        assert!(
            sub(velocity(2.0), velocity(2.00001))
                .iter()
                .all(|v| v.abs() < 0.002)
        );
        assert!(
            sub(velocity(2.0), velocity(1.99999))
                .iter()
                .all(|v| v.abs() < 0.002)
        );
        assert_ne!(velocity(2.0), velocity(122.0));
    }
}
