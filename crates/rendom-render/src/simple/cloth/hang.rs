//! A point mass constrained to a fixed distance from the handle.

#[cfg(test)]
mod replay;

use super::{Region, Rig, Sample, bind_origin, swing, transform, unit};
use rendom_core::math::{Vec3, add, cross, dot, rotate, scale, sub};
use rendom_core::{Error, Failure, Name};
use rendom_mesh::{BoneMatrix, Mesh, Skeleton, mesh_to_world_point, world_to_mesh_point};
use rendom_scene::cloth::Hang;

const DOWN: Vec3 = [0.0, 0.0, -1.0];
const GRAVITY: Vec3 = [0.0, 0.0, -9.81];
const HINGE_DAMPING: f32 = 1.45;
const CLEARANCE: f32 = 0.003;

pub(in crate::simple) struct Binding {
    from: usize,
    pub joint: usize,
    handle: Vec3,
    pivot: Vec3,
    centre: Vec3,
    probes: Vec<Vec3>,
    air: f32,
    light: Option<(Name, Vec3)>,
}

#[derive(Default)]
pub(super) struct Motion {
    point: Vec3,
    anchor: Vec3,
    velocity: Vec3,
    length: f32,
}

fn error(message: impl Into<String>) -> Error {
    Error::new(
        Failure::Refused,
        "hang.rig",
        message,
        "check the mesh skin and build.hang",
    )
}

impl Binding {
    pub(in crate::simple) fn bind(spec: &Hang, skeleton: &Skeleton) -> Result<Self, Error> {
        let find = |name| {
            skeleton
                .joints
                .iter()
                .position(|joint| joint.name == name)
                .ok_or_else(|| error(format!("unknown hanging prop bone {name:?}")))
        };
        let from = find(spec.from.as_str())?;
        let joint = find(spec.joint.as_str())?;
        let node = skeleton.joints[joint].node;
        if from == joint
            || skeleton
                .nodes
                .iter()
                .any(|other| other.parent == Some(node))
        {
            return Err(error(
                "the hanging joint must be a leaf distinct from the holding joint",
            ));
        }
        let place = |joint: usize, point: Vec3| {
            let mut bind = skeleton.joints[joint].inverse_bind;
            for (row, value) in bind.iter_mut().zip(point) {
                row[3] -= value;
            }
            bind_origin(&bind).ok_or_else(|| error("singular inverse bind on a hanging prop"))
        };
        let pivot = place(joint, [0.0; 3])?;
        let mut points = Vec::new();
        for (&point, weight) in skeleton.rest_places.iter().zip(&skeleton.weights) {
            let share: f32 = weight
                .joints
                .iter()
                .zip(weight.weights)
                .filter(|&(&id, _)| id as usize == joint)
                .map(|(_, weight)| weight)
                .sum();
            if share > 0.0 {
                if share < 0.999 {
                    return Err(error(
                        "hanging prop vertices must be rigidly weighted to its joint",
                    ));
                }
                points.push(point);
            }
        }
        if points.is_empty() {
            return Err(error("the hanging joint has no weighted vertices"));
        }
        let (lo, hi) = points.iter().fold(
            ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]),
            |(lo, hi), p| {
                (
                    std::array::from_fn(|i| lo[i].min(p[i])),
                    std::array::from_fn(|i| hi[i].max(p[i])),
                )
            },
        );
        let centre = scale(add(lo, hi), 0.5);
        if dot(sub(centre, pivot), sub(centre, pivot)) < 1e-8 {
            return Err(error(
                "put the hanging joint at the handle, away from the prop centre",
            ));
        }
        // Keep real surface extrema in every octant and along each axis.
        let mut probes = Vec::new();
        for i in 0..27 {
            let axis = [
                (i % 3) as f32 - 1.0,
                (i / 3 % 3) as f32 - 1.0,
                (i / 9) as f32 - 1.0,
            ];
            if i != 13 {
                let point = *points
                    .iter()
                    .max_by(|a, b| dot(**a, axis).total_cmp(&dot(**b, axis)))
                    .expect("weighted vertices");
                if !probes.contains(&point) {
                    probes.push(point);
                }
            }
        }
        Ok(Self {
            from,
            joint,
            pivot,
            centre,
            probes,
            handle: place(from, spec.at)?,
            // F = 1/2 air density × drag area × relative speed squared.
            air: 0.6 * spec.drag_area / spec.mass,
            light: spec
                .light
                .as_ref()
                .map(|light| Ok::<_, Error>((light.look.clone(), place(joint, light.at)?)))
                .transpose()?,
        })
    }

    pub(super) fn anchor(&self, sample: &Sample, mesh: &Mesh) -> Vec3 {
        to_world(
            sample,
            mesh,
            transform(&sample.bones[self.from], self.handle),
        )
    }

    fn axes(&self, sample: &Sample, mesh: &Mesh) -> (Vec3, Vec3) {
        let posed = |point| to_world(sample, mesh, transform(&sample.bones[self.joint], point));
        (posed(self.pivot), posed(self.centre))
    }

    fn matrix(&self, sample: &Sample, mesh: &Mesh, anchor: Vec3, direction: Vec3) -> BoneMatrix {
        let (pivot, centre) = self.axes(sample, mesh);
        let turn = swing(sub(centre, pivot), direction);
        let space = sample.space;
        let place = |p| {
            let posed = to_world(sample, mesh, transform(&sample.bones[self.joint], p));
            world_to_mesh_point(
                add(anchor, rotate(turn, sub(posed, pivot))),
                space.middle,
                space.turn,
                space.size,
                mesh.middle(),
                mesh.size(),
            )
        };
        let origin = place([0.0; 3]);
        let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            .map(|axis| sub(place(axis), origin));
        std::array::from_fn(|i| [axes[0][i], axes[1][i], axes[2][i], origin[i]])
    }

    pub(in crate::simple) fn apply(&self, sample: &mut Sample, mesh: &Mesh, solved: BoneMatrix) {
        let posed = |p| to_world(sample, mesh, transform(&solved, p));
        let direction = sub(posed(self.centre), posed(self.pivot));
        // Interpolate the swing, then rebuild the rigid pose at the exact shutter-time handle.
        sample.bones[self.joint] = self.matrix(sample, mesh, self.anchor(sample, mesh), direction);
    }

    pub(in crate::simple) fn light(&self, sample: &Sample, mesh: &Mesh) -> Option<(Name, Vec3)> {
        let (look, at) = self.light.as_ref()?;
        Some((
            look.clone(),
            to_world(sample, mesh, transform(&sample.bones[self.joint], *at)),
        ))
    }

    pub(super) fn advance(
        &self,
        motion: &mut Motion,
        sample: &mut Sample,
        mesh: &Mesh,
        rig: &Rig,
        dt: f32,
        jump: bool,
        wind: impl Fn(Vec3) -> Vec3,
    ) {
        let anchor = self.anchor(sample, mesh);
        let (pivot, centre) = self.axes(sample, mesh);
        if motion.length == 0.0 {
            motion.length = dot(sub(centre, pivot), sub(centre, pivot))
                .sqrt()
                .max(0.001);
            motion.point = add(anchor, scale(DOWN, motion.length));
            motion.anchor = anchor;
        }
        if jump {
            motion.point = add(motion.point, sub(anchor, motion.anchor));
            motion.anchor = anchor;
            motion.velocity = [0.0; 3];
        }
        let relative = sub(wind(motion.point), motion.velocity);
        let air_speed = dot(relative, relative).sqrt();
        let hinge_velocity = scale(sub(anchor, motion.anchor), dt.recip());
        let velocity = add(
            add(
                hinge_velocity,
                scale(
                    sub(motion.velocity, hinge_velocity),
                    (-HINGE_DAMPING * dt).exp(),
                ),
            ),
            scale(
                add(
                    GRAVITY,
                    scale(relative, (self.air * air_speed).min(dt.recip())),
                ),
                dt,
            ),
        );
        let mut direction = unit(sub(add(motion.point, scale(velocity, dt)), anchor), DOWN);
        let legs: Vec<_> = rig
            .body
            .iter()
            .filter(|body| body.role == Region::Leg)
            .map(|body| rig.capsule(body, sample, mesh))
            .collect();
        let probes: Vec<_> = self
            .probes
            .iter()
            .map(|&point| {
                sub(
                    to_world(sample, mesh, transform(&sample.bones[self.joint], point)),
                    pivot,
                )
            })
            .collect();
        for _ in 0..12 {
            let turn = swing(sub(centre, pivot), direction);
            let mut deepest = 0.0;
            let mut correction = [0.0; 3];
            for &probe in &probes {
                let lever = rotate(turn, probe);
                let point = add(anchor, lever);
                for leg in &legs {
                    let out = sub(point, leg.nearest(point));
                    let distance = dot(out, out).sqrt();
                    let depth = leg.radius + CLEARANCE - distance;
                    let torque = cross(lever, unit(out, scale(DOWN, -1.0)));
                    let tangent = cross(torque, direction);
                    // The fixed bow permits only changes tangent to its sphere.
                    // Twist about the bow cannot move the contact out of the leg.
                    let power = dot(tangent, tangent);
                    if depth > deepest && power > 1e-8 {
                        deepest = depth;
                        correction = scale(tangent, (depth / power).min(0.25 / power.sqrt()));
                    }
                }
            }
            if deepest == 0.0 {
                break;
            }
            direction = unit(add(direction, correction), direction);
        }
        let point = add(anchor, scale(direction, motion.length));
        let angular = sub(scale(sub(point, motion.point), dt.recip()), hinge_velocity);
        motion.velocity = add(
            hinge_velocity,
            sub(angular, scale(direction, dot(angular, direction))),
        );
        motion.point = point;
        motion.anchor = anchor;
        sample.bones[self.joint] = self.matrix(sample, mesh, anchor, direction);
    }
}

fn to_world(sample: &Sample, mesh: &Mesh, point: Vec3) -> Vec3 {
    let space = sample.space;
    mesh_to_world_point(
        point,
        space.middle,
        space.turn,
        space.size,
        mesh.middle(),
        mesh.size(),
    )
}
