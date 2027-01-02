//! Measuring a recorded rig's shoe geometry and walk cycle from its skeleton.

use crate::feet::Walker;
use crate::order::refused;
use crate::pelvis::Pelvis;
use crate::swing::pivot_share;
use crate::walk::length;
use rendom_core::math::{Turn, Vec3, add, dot, mix, slerp, sub};
use rendom_core::{Error, Name};
use rendom_mesh::{ClipSample, GaitLeg, GaitRig, Mesh, Skeleton, bone_rotation, safe_mesh_size};
use rendom_scene::WorldBox;
use serde::Serialize;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Serialize)]
pub(crate) struct Roll {
    pub(crate) ankle: Vec3,
    pub(crate) turn: Turn,
    pub(crate) heel: Vec3,
    pub(crate) ball: Vec3,
    pub(crate) floor: [f32; 2],
    pub(crate) sole: [Vec3; 10],
    pub(crate) span: [Vec3; 2],
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct Shoe {
    pub(crate) idle: Roll,
    pub(crate) stance: Vec<Roll>,
    pub(crate) swing: Vec<Roll>,
    pub(crate) swing_share: f32,
    pub(crate) swing_seconds: f32,
    pub(crate) swing_travel: Vec3,
    pub(crate) swing_peak: f32,
    pub(crate) heel_strike: f32,
    pub(crate) transfer: f32,
    pub(crate) ball_landing: f32,
    pub(crate) planted_ball: Vec3,
    pub(crate) sole_outline: [Vec3; 4],
}

impl Shoe {
    pub(crate) fn frames(poses: &[Roll], phase: f32) -> (&Roll, &Roll, f32) {
        let last = poses.len() - 1;
        let x = phase.clamp(0.0, 1.0) * last as f32;
        let i = x as usize;
        (&poses[i], &poses[(i + 1).min(last)], x - i as f32)
    }

    pub(crate) fn sample(poses: &[Roll], phase: f32) -> Roll {
        let (a, b, u) = Self::frames(poses, phase);
        Roll {
            ankle: mix(a.ankle, b.ankle, u),
            turn: slerp(a.turn, b.turn, u),
            heel: mix(a.heel, b.heel, u),
            ball: mix(a.ball, b.ball, u),
            floor: std::array::from_fn(|i| a.floor[i] + (b.floor[i] - a.floor[i]) * u),
            sole: std::array::from_fn(|i| mix(a.sole[i], b.sole[i], u)),
            span: std::array::from_fn(|i| mix(a.span[i], b.span[i], u)),
        }
    }

    pub(crate) fn flat_height(&self) -> Option<f32> {
        self.stance
            .iter()
            .filter(|pose| (pose.floor[0] - pose.floor[1]).abs() <= 0.01)
            .map(|pose| pose.floor[0].min(pose.floor[1]))
            .min_by(f32::total_cmp)
    }
}

struct ShoeProbe {
    skin: Skeleton,
    ball: Vec<bool>,
    pivots: [usize; 2],
    rim: [usize; 8],
}

impl ShoeProbe {
    fn new(skeleton: &Skeleton, leg: &GaitLeg, heading: Vec3) -> Option<Self> {
        let joints: Vec<_> = skeleton
            .joints
            .iter()
            .enumerate()
            .filter(|(_, joint)| {
                joint.node as usize == leg.chain[2] || Some(joint.node as usize) == leg.toe
            })
            .map(|(index, _)| index as u16)
            .collect();
        let indices: Vec<_> = skeleton
            .weights
            .iter()
            .enumerate()
            .filter_map(|(i, weight)| {
                let influence: f32 = weight
                    .joints
                    .iter()
                    .zip(weight.weights)
                    .filter(|(index, _)| joints.contains(index))
                    .map(|(_, weight)| weight)
                    .sum();
                (influence >= 0.5).then_some(i)
            })
            .collect();
        let place: Vec<_> = indices.iter().map(|&i| skeleton.rest_places[i]).collect();
        let (low, high) = place
            .iter()
            .map(|&p| dot(heading, p))
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), x| {
                (lo.min(x), hi.max(x))
            });
        let middle = (low + high) * 0.5;
        let ball: Vec<_> = place.iter().map(|&p| dot(heading, p) >= middle).collect();
        if !ball.contains(&false) || !ball.contains(&true) {
            return None;
        }
        let pivots = [false, true].map(|front| ball.iter().position(|&b| b == front).unwrap());
        let floor = place.iter().map(|p| p[2]).fold(f32::INFINITY, f32::min);
        let side = [-heading[1], heading[0], 0.0];
        let rim = [
            heading,
            heading.map(|x| -x),
            side,
            side.map(|x| -x),
            add(heading, side),
            sub(heading, side),
            sub(side, heading),
            add(heading, side).map(|x| -x),
        ]
        .map(|direction| {
            place
                .iter()
                .enumerate()
                .filter(|(_, p)| p[2] <= floor + 0.025)
                .max_by(|(_, a), (_, b)| dot(direction, **a).total_cmp(&dot(direction, **b)))
                .map(|(i, _)| i)
                .unwrap()
        });
        Some(Self {
            ball,
            pivots,
            rim,
            skin: Skeleton {
                nodes: Vec::new(),
                joints: Vec::new(),
                clips: Vec::new(),
                rest_places: place,
                rest_normals: indices.iter().map(|&i| skeleton.rest_normals[i]).collect(),
                weights: indices.iter().map(|&i| skeleton.weights[i]).collect(),
                skin_mode: skeleton.skin_mode,
            },
        })
    }

    fn sample(
        &self,
        skeleton: &Skeleton,
        ankle: usize,
        clip: usize,
        time: f32,
        looping: bool,
    ) -> Roll {
        let (_, worlds) = skeleton.mix(&ClipSample::single(Some(clip), time), looping);
        let matrix = worlds[ankle];
        let bones = skeleton.worlds_to_skin_bones(&worlds);
        let skin = self.skin.skin(&bones);
        let lowest = |ball| {
            skin.places
                .iter()
                .zip(&self.ball)
                .filter_map(|(&p, &front)| (ball == front).then_some(p))
                .min_by(|a, b| a[2].total_cmp(&b[2]))
                .unwrap()
        };
        let mut span = [[f32::INFINITY; 3], [f32::NEG_INFINITY; 3]];
        for point in &skin.places {
            for axis in 0..3 {
                span[0][axis] = span[0][axis].min(point[axis]);
                span[1][axis] = span[1][axis].max(point[axis]);
            }
        }
        let [heel_floor, ball_floor] = [lowest(false), lowest(true)];
        let mut sole = [heel_floor; 10];
        sole[1] = ball_floor;
        sole[2..].copy_from_slice(&self.rim.map(|i| skin.places[i]));
        Roll {
            ankle: std::array::from_fn(|axis| matrix[3][axis] as f32),
            turn: bone_rotation(&std::array::from_fn(|row| {
                std::array::from_fn(|col| matrix[col][row] as f32)
            })),
            heel: skin.places[self.pivots[0]],
            ball: skin.places[self.pivots[1]],
            floor: [heel_floor[2], ball_floor[2]],
            sole,
            span,
        }
    }

    fn fit_pivots(&mut self, skeleton: &Skeleton, clip: usize, heel: f32, ball: f32) {
        self.pivots = [(heel, false), (ball, true)].map(|(time, front)| {
            let (_, worlds) = skeleton.mix(&ClipSample::single(Some(clip), time), true);
            let skin = self.skin.skin(&skeleton.worlds_to_skin_bones(&worlds));
            skin.places
                .iter()
                .enumerate()
                .filter(|(i, _)| self.ball[*i] == front)
                .min_by(|(_, a), (_, b)| a[2].total_cmp(&b[2]))
                .map(|(i, _)| i)
                .unwrap()
        });
    }
}

impl Walker {
    pub fn from_mesh(mesh: Mesh, space: WorldBox, limbs: [Name; 2]) -> Result<Option<Self>, Error> {
        let middle = mesh.middle();
        let size = safe_mesh_size(mesh.size());
        let Some(skeleton) = mesh.skeleton else {
            return Ok(None);
        };
        let missing = || {
            refused(
                "act.walk_clip",
                "the skinned body needs a stand clip, a walking clip and two resolved legs",
                "choose a recorded walking rig with stand and walk clips",
            )
        };
        let rig = GaitRig::from_skeleton(&skeleton).ok_or_else(|| {
            refused(
                "act.walk_rig",
                "cannot resolve two upright thigh, shin and foot chains with skinned soles",
                "use a rig with two direct thigh–shin–foot chains and vertices weighted to each shoe",
            )
        })?;
        let stand = skeleton.clip_index("stand").ok_or_else(missing)?;
        let walk = skeleton.clip_index("walk").ok_or_else(missing)?;
        let gait = rig
            .measure(&skeleton, walk)
            .filter(|gait| {
                gait.speed > 0.0 && gait.contacts.iter().all(|contacts| !contacts.is_empty())
            })
            .ok_or_else(missing)?;
        let metres = std::array::from_fn(|i| rig.forward[i] * space.size[i] / size[i]);
        let fact_scale = dot(metres, metres).sqrt();
        let shoe = |side: usize| {
            let leg = &rig.legs[side];
            let mut probe = ShoeProbe::new(&skeleton, leg, rig.forward).ok_or_else(missing)?;
            let ankle = leg.chain[2];
            let contact = &gait.contacts[side][0];
            let next_land = gait.contacts[side]
                .get(1)
                .map_or(contact.lands + gait.duration, |next| next.lands);
            let period = next_land - contact.lands;
            // The captured heel and toe can dip through the nominal floor. Measure
            // the swing from the ankle's excursion instead of treating those dips as impacts.
            let whole_count = (period * 120.0).ceil().max(2.0) as usize;
            let source: Vec<_> = (0..=whole_count)
                .map(|i| {
                    probe.sample(
                        &skeleton,
                        ankle,
                        walk,
                        contact.lands + period * i as f32 / whole_count as f32,
                        true,
                    )
                })
                .collect();
            let peak = (0..source.len())
                .max_by(|&a, &b| source[a].ankle[2].total_cmp(&source[b].ankle[2]))
                .unwrap();
            let low = source
                .iter()
                .map(|sample| sample.ankle[2])
                .fold(f32::INFINITY, f32::min);
            let edge = low + 0.2 * (source[peak].ankle[2] - low);
            let crossing = |a: usize, b: usize| {
                let za = source[a].ankle[2];
                let zb = source[b].ankle[2];
                let u = if (zb - za).abs() > 1e-8 {
                    ((edge - za) / (zb - za)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                contact.lands + (a as f32 + u) * period / whole_count as f32
            };
            let lift = (0..peak)
                .rev()
                .find(|&i| source[i].ankle[2] <= edge)
                .map_or(contact.lifts, |i| crossing(i, i + 1));
            let heel_strike = (peak + 1..source.len())
                .find(|&i| source[i].ankle[2] <= edge)
                .map_or(next_land, |i| crossing(i - 1, i));
            let swing_share = ((heel_strike - lift) / period).clamp(0.20, 0.70);
            let read = |probe: &ShoeProbe, from: f32, to: f32| -> Vec<Roll> {
                let count = ((to - from) * 120.0).ceil().max(1.0) as usize;
                (0..=count)
                    .map(|i| {
                        let t = from + (to - from) * i as f32 / count as f32;
                        probe.sample(&skeleton, ankle, walk, t, true)
                    })
                    .collect()
            };
            let first_contact = heel_strike - period;
            let heel_candidates = read(&probe, first_contact, first_contact + period * 0.22);
            let chosen = heel_candidates
                .iter()
                .position(|sample| sample.floor[1] - sample.floor[0] >= 0.012)
                .unwrap_or_else(|| {
                    (0..heel_candidates.len())
                        .max_by(|&a, &b| {
                            let rise = |i: usize| {
                                heel_candidates[i].floor[1] - heel_candidates[i].floor[0]
                            };
                            rise(a).total_cmp(&rise(b))
                        })
                        .unwrap()
                });
            let heel_pitch_time =
                first_contact + period * 0.22 * chosen as f32 / (heel_candidates.len() - 1) as f32;
            probe.fit_pivots(&skeleton, walk, heel_pitch_time, lift);
            let idle = probe.sample(&skeleton, ankle, stand, 0.0, false);
            let stance = read(&probe, heel_pitch_time, lift);
            let transfer = stance
                .iter()
                .enumerate()
                .filter(|(i, _)| (stance.len() / 4..3 * stance.len() / 4).contains(i))
                .min_by(|(_, a), (_, b)| {
                    let gap = |p: &Roll| (p.floor[0] - p.floor[1]).abs();
                    gap(a).total_cmp(&gap(b))
                })
                .map_or(0.5, |(i, _)| i as f32 / (stance.len() - 1) as f32);
            // Transfer weight to the ball where it arrives while the heel
            // is pinned. The two pivots agree in the transfer pose.
            let flat = Shoe::sample(&stance, transfer);
            let planted_ball = add(idle.heel, sub(flat.ball, flat.heel));
            let ball_landing = stance
                .iter()
                .enumerate()
                .skip((transfer * (stance.len() - 1) as f32).ceil() as usize)
                .find(|(_, pose)| pose.floor[0] - pose.floor[1] >= 0.017)
                .map_or(1.0, |(i, _)| i as f32 / (stance.len() - 1) as f32);
            // Bound the sole after the captured heel-to-ball roll, including which point
            // stays fixed. The neutral shoe alone can miss an adjacent tread at toe-off.
            let mut outline = idle.span;
            for (i, roll) in stance.iter().enumerate() {
                let progress = i as f32 / (stance.len() - 1) as f32;
                let ball = pivot_share(progress, transfer);
                let rest_pivot = mix(idle.heel, planted_ball, ball);
                let pivot = mix(roll.heel, roll.ball, ball);
                let correction = sub(rest_pivot, pivot);
                for axis in 0..2 {
                    outline[0][axis] = outline[0][axis].min(roll.span[0][axis] + correction[axis]);
                    outline[1][axis] = outline[1][axis].max(roll.span[1][axis] + correction[axis]);
                }
            }
            let [low, high] = outline;
            let sole_outline = [
                [low[0] - 0.01, low[1] - 0.01, low[2]],
                [low[0] - 0.01, high[1] + 0.01, low[2]],
                [high[0] + 0.01, low[1] - 0.01, low[2]],
                [high[0] + 0.01, high[1] + 0.01, low[2]],
            ];
            let swing = read(&probe, lift, heel_strike);
            let dt = (heel_strike - lift) / (swing.len() - 1) as f32;
            let swing_peak = swing
                .windows(2)
                .map(|pair| {
                    let v = add(
                        sub(pair[1].ankle, pair[0].ankle).map(|x| x / dt),
                        rig.forward.map(|x| x * gait.speed),
                    );
                    let scaled = std::array::from_fn(|i| v[i] * space.size[i] / size[i]);
                    dot(scaled, scaled).sqrt()
                })
                .fold(0.0, f32::max);
            Ok::<_, Error>(Shoe {
                idle,
                stance,
                swing,
                swing_share,
                swing_seconds: heel_strike - lift,
                swing_travel: rig.forward.map(|x| x * gait.speed * (heel_strike - lift)),
                swing_peak,
                heel_strike: heel_pitch_time,
                transfer,
                ball_landing,
                planted_ball,
                sole_outline,
            })
        };
        let shoes = [shoe(0)?, shoe(1)?];
        let stand_ankles = shoes.each_ref().map(|shoe| shoe.idle.ankle);
        let scale_z = space.size[2] / size[2];
        let stance_lift = shoes
            .iter()
            .filter_map(|shoe| {
                shoe.flat_height()
                    .map(|z| (shoe.idle.floor[0].min(shoe.idle.floor[1]) - z) * scale_z)
            })
            .fold(0.0, f32::max);
        let reach = (0.20 * space.size[2]).max(0.02);
        let pelvis = Pelvis::from_clips(&skeleton, &rig, stand, walk);
        let scaled_length = |a, b| {
            let delta = sub(a, b);
            length(std::array::from_fn(|axis| {
                delta[axis] * space.size[axis] / size[axis]
            }))
        };
        let leg_length = pelvis
            .idle
            .iter()
            .map(|leg| scaled_length(leg.hip, leg.knee) + scaled_length(leg.knee, leg.ankle))
            .fold(f32::INFINITY, f32::min);
        let max_stride = 0.92 * leg_length;
        Ok(Some(Self {
            stand: stand as u32,
            walk: walk as u32,
            rig,
            speed: gait.speed * fact_scale,
            step_m: gait.step_length * fact_scale,
            phase_step: gait.duration / gait.contacts.iter().map(Vec::len).sum::<usize>() as f32,
            first_phase: shoes[usize::from(gait.contacts[1][0].lands < gait.contacts[0][0].lands)]
                .heel_strike,
            first_foot: usize::from(gait.contacts[1][0].lands < gait.contacts[0][0].lands),
            mesh_middle: middle,
            mesh_size: size,
            stand_ankles,
            shoes: Arc::new(shoes),
            pelvis: Arc::new(pelvis),
            stance_lift,
            reach,
            leg_length,
            max_stride,
            limbs,
        }))
    }
}
