//! Contact timing and pace measured from a clip's recorded poses.

use super::{compile_sole, detect_chains, find_node, pos_of};
use crate::skin::{Mat4d, decompose_mat4d};
use crate::{ClipSample, IkConstraint, ResolvedIk, Skeleton};
use rendom_core::math::{Turn, Vec3, dot, normalize, sub};

#[derive(Debug, Clone)]
pub struct GaitLeg {
    /// Thigh, shin and ankle nodes in hierarchy order.
    pub chain: [usize; 3],
    pub toe: Option<usize>,
    /// Place of the ankle in the rest pose.
    pub ankle: Vec3,
    /// Height of the shoe's sole in the rest pose.
    pub sole_z: f32,
}

impl GaitLeg {
    pub fn constraint(&self, skeleton: &Skeleton) -> Option<ResolvedIk> {
        let name = &skeleton.nodes.get(self.chain[2])?.name;
        let resolved = skeleton.resolve_ik(&IkConstraint::two_bone(name, [0.0; 3])).ok()?;
        (resolved.chain == self.chain.map(|node| node as u32)).then_some(resolved)
    }
}

#[derive(Debug, Clone)]
pub struct GaitRig {
    /// The left leg, then the right leg.
    pub legs: [GaitLeg; 2],
    /// Local heading, measured from the feet of the rig.
    pub forward: Vec3,
    root: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FootContact {
    /// Seconds in the clip. A contact across the loop ends after the duration.
    pub lands: f32,
    pub lifts: f32,
    /// Where the ankle lands in model space.
    pub ankle: Vec3,
}

#[derive(Debug, Clone)]
pub struct ClipGait {
    pub duration: f32,
    /// Estimated ground speed in model units per second.
    pub speed: f32,
    /// Mean distance between consecutive footfalls in model units.
    pub step_length: f32,
    /// Contacts in clip time, left then right.
    pub contacts: [Vec<FootContact>; 2],
    /// Largest sampled local angular velocity in radians per second.
    pub max_joint_speed: f32,
}

impl GaitRig {
    pub fn from_skeleton(skeleton: &Skeleton) -> Option<Self> {
        let (_, chains) = detect_chains(skeleton);
        let (_, worlds) = skeleton.mix(&[ClipSample::default(); 4], false);
        let leg = |name| {
            let joints = chains.get(name)?;
            let [thigh, shin, ankle, ..] = joints.as_slice() else {
                return None;
            };
            let chain = [
                find_node(skeleton, thigh)?,
                find_node(skeleton, shin)?,
                find_node(skeleton, ankle)?,
            ];
            let toe = joints.get(3).and_then(|name| find_node(skeleton, name));
            let ankle = point(&worlds[chain[2]]);
            let sole_z = compile_sole(skeleton, chain[2], toe, &worlds)
                .iter()
                .map(|sole| skeleton.rest_places[sole.corner][2])
                .reduce(f32::min)?;
            let leg = GaitLeg { chain, toe, ankle, sole_z };
            let hip = point(&worlds[chain[0]]);
            let knee = point(&worlds[chain[1]]);
            let valid_segment = |upper: Vec3, lower: Vec3| {
                let delta = sub(upper, lower);
                dot(delta, delta) > 1e-8 && delta[2] > 0.0
            };
            if !valid_segment(hip, knee) || !valid_segment(knee, ankle) {
                return None;
            }
            leg.constraint(skeleton)?;
            Some(leg)
        };
        let legs = [leg("leg_L")?, leg("leg_R")?];
        let mut forward = [0.0; 3];
        for leg in &legs {
            if let Some(toe) = leg.toe {
                let direction = sub(point(&worlds[toe]), leg.ankle);
                forward[0] += direction[0];
                forward[1] += direction[1];
            }
        }
        let forward = if dot(forward, forward) > 1e-8 {
            normalize(forward)
        } else {
            [0.0, -1.0, 0.0]
        };
        let mut root = legs[0].chain[0];
        while let Some(parent) = skeleton.nodes[root].parent {
            root = parent as usize;
        }
        Some(Self { legs, forward, root })
    }

    /// Measures stance on the low part of each ankle's travel. A moving-root clip supplies
    /// its own pace. For an in-place clip, stance travels backward at the intended pace.
    pub fn measure(&self, skeleton: &Skeleton, clip: usize) -> Option<ClipGait> {
        let duration = skeleton.clips.get(clip)?.duration;
        if !duration.is_finite() || duration <= 0.0 {
            return None;
        }
        let count = (duration * 120.0).ceil().clamp(2.0, 14_400.0) as usize;
        let dt = duration / count as f32;
        let mut ankles = [Vec::with_capacity(count), Vec::with_capacity(count)];
        let mut roots = Vec::with_capacity(count + 1);
        let mut previous: Vec<Turn> = Vec::new();
        let mut max_joint_speed = 0.0_f32;
        for i in 0..=count {
            let (locals, worlds) = skeleton.mix(
                &ClipSample::single(Some(clip), (i as f32 * dt).min(duration)),
                false,
            );
            roots.push(point(&worlds[self.root]));
            if i < count {
                for (points, leg) in ankles.iter_mut().zip(&self.legs) {
                    points.push(point(&worlds[leg.chain[2]]));
                }
            }
            let rotations: Vec<_> = locals.iter().map(|m| decompose_mat4d(m).1).collect();
            for (a, b) in rotations.iter().zip(&previous) {
                // Pick the sign of the shorter quaternion arc. The chord retains
                // precision at small per-sample rotations.
                let sign = if (0..4).map(|k| a[k] * b[k]).sum::<f32>() < 0.0 { -1.0 } else { 1.0 };
                let chord = (0..4).map(|k| (a[k] - sign * b[k]).powi(2)).sum::<f32>().sqrt();
                max_joint_speed = max_joint_speed.max(4.0 * (0.5 * chord).min(1.0).asin() / dt);
            }
            previous = rotations;
        }

        let root_motion = sub(roots[count], roots[0]);
        let root_speed = dot(root_motion, self.forward) / duration;
        let translating = root_speed > 0.02;
        let mut back = 0.0_f32;
        let mut stance_time = 0.0_f32;
        let contacts = ankles.map(|points| {
            let (low, high) = points.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), p| {
                (lo.min(p[2]), hi.max(p[2]))
            });
            if high - low <= 0.015 {
                return Vec::new();
            }

            let band = (0.1 * (high - low)).clamp(0.012, 0.035);
            let supporting = |i: usize| {
                let p = points[i % count];
                let next = points[(i + 1) % count];
                // At heel strike the ankle can already be low while the foot is still
                // reaching forward. An in-place stance starts when that reach reverses.
                p[2] <= low + band
                    && (translating || dot(sub(next, p), self.forward) < -0.005 * dt)
            };
            let mut contacts = Vec::new();
            for i in 0..count {
                if !supporting(i) || supporting(i + count - 1) {
                    continue;
                }
                let mut end = i + 1;
                while supporting(end) {
                    end += 1;
                }
                if end - i < (0.06 / dt).ceil() as usize {
                    continue;
                }
                let last = end - 1;
                let travel = -dot(sub(points[last % count], points[i]), self.forward);
                if !translating && travel <= 0.02 {
                    continue;
                }
                back += travel;
                stance_time += (last - i) as f32 * dt;
                contacts.push(FootContact {
                    lands: i as f32 * dt,
                    lifts: end as f32 * dt,
                    ankle: points[i],
                });
            }
            contacts
        });
        let contacts_count = contacts.iter().map(Vec::len).sum::<usize>();
        let speed = if translating {
            root_speed
        } else if stance_time > 0.0 {
            back / stance_time
        } else {
            0.0
        };
        let step_length = if contacts_count > 0 { speed * duration / contacts_count as f32 } else { 0.0 };
        Some(ClipGait { duration, speed, step_length, contacts, max_joint_speed })
    }
}

fn point(matrix: &Mat4d) -> Vec3 {
    pos_of(matrix).map(|x| x as f32)
}
