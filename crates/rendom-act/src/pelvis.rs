//! Pelvis height, forward shift, and leg-reach envelope solver.

use crate::feet::{FootGoal, Footwork, StepSegment};
use crate::steps::StepPose;
use crate::swing::{ease, surface, swing};
use crate::walk::length;
use rendom_core::Tick;
use rendom_core::math::{Vec3, add, dot, mix, rotate, sub};
use rendom_mesh::{ClipSample, GaitRig, Skeleton};
use rendom_scene::{Base, ROW_STEP};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize)]
pub(crate) struct LegPose {
    pub(crate) hip: Vec3,
    pub(crate) knee: Vec3,
    pub(crate) ankle: Vec3,
}

impl LegPose {
    fn from_worlds(worlds: &[[[f64; 4]; 4]], chain: [usize; 3]) -> Self {
        let [hip, knee, ankle] =
            chain.map(|node| std::array::from_fn(|axis| worlds[node][3][axis] as f32));
        Self { hip, knee, ankle }
    }

    fn mix(self, other: Self, share: f32) -> Self {
        Self {
            hip: mix(self.hip, other.hip, share),
            knee: mix(self.knee, other.knee, share),
            ankle: mix(self.ankle, other.ankle, share),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct Pelvis {
    pub(crate) idle: [LegPose; 2],
    cycle: Vec<[LegPose; 2]>,
    duration: f32,
}

impl Pelvis {
    pub(crate) fn from_clips(skeleton: &Skeleton, rig: &GaitRig, stand: usize, walk: usize) -> Self {
        let read = |clip, time| {
            let (_, worlds) = skeleton.mix(&ClipSample::single(Some(clip), time), false);
            rig.legs
                .each_ref()
                .map(|leg| LegPose::from_worlds(&worlds, leg.chain))
        };
        let duration = skeleton.clips[walk].duration;
        let count = (duration * 120.0).ceil().clamp(2.0, 1440.0) as usize;
        let cycle = (0..=count)
            .map(|i| read(walk, duration * i as f32 / count as f32))
            .collect();
        Self {
            idle: read(stand, 0.0),
            cycle,
            duration,
        }
    }

    pub(crate) fn at(&self, time: f32, weight: f32) -> [LegPose; 2] {
        let last = self.cycle.len() - 1;
        let x = time.rem_euclid(self.duration) / self.duration * last as f32;
        let i = (x as usize).min(last);
        std::array::from_fn(|side| {
            self.idle[side].mix(
                self.cycle[i][side].mix(self.cycle[(i + 1).min(last)][side], x - i as f32),
                weight,
            )
        })
    }

    pub(crate) fn mid_stance_drop(&self, leg_length: f32, size_ratio: Vec3) -> f32 {
        let max_span = self
            .cycle
            .iter()
            .flat_map(|pair| pair.iter())
            .map(|leg| {
                let d = sub(leg.hip, leg.ankle);
                length(std::array::from_fn(|i| d[i] * size_ratio[i]))
            })
            .fold(0.0_f32, f32::max);
        (leg_length - max_span).max(0.0)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct HeightState {
    pub(crate) tick: Tick,
    pub(crate) forward: f32,
    pub(crate) forward_rate: f32,
    #[serde(default)]
    pub(crate) lateral_carry: [f32; 2],
    #[serde(default)]
    pub(crate) last_tangent: Option<Vec3>,
    pub(crate) vertical: Option<(f32, f32, f32)>,
    pub(crate) last_place: Option<Vec3>,
}

impl HeightState {
    pub(crate) fn new(tick: Tick) -> Self {
        Self {
            tick,
            forward: 0.0,
            forward_rate: 0.0,
            lateral_carry: [0.0; 2],
            last_tangent: None,
            vertical: None,
            last_place: None,
        }
    }
}

impl Footwork {
    pub(crate) fn height_through(
        &mut self,
        segment: &StepSegment,
        entry: Base,
        state: &mut HeightState,
        horizon: Tick,
        uneven: bool,
        poses: bool,
    ) -> (Vec<StepPose>, f32) {
        // The current swing supplies the furthest terrain we can use. The
        // previews and the reverse reach envelope stop at its touchdown.
        let mut at = if state.vertical.is_none() {
            self.starts
        } else {
            state.tick + ROW_STEP
        };
        if at > horizon && state.tick >= horizon {
            return (Vec::new(), 0.0);
        }
        at = at.min(horizon);
        let body_scale = self.body_scale();
        let initial_z = self.initial_place_z;
        let rows_in_step = ((horizon - at + ROW_STEP - Tick(1)).0 / ROW_STEP.0 + 1) as usize;
        let mut targets = Vec::with_capacity(rows_in_step);
        self.height.reserve(rows_in_step);
        let end_distance = segment.start_distance + segment.distance;
        let mut previous = state.tick;
        let reach_share = if uneven { 0.998 } else { 0.997 };
        let rise = self
            .legs
            .iter()
            .enumerate()
            .find_map(|(side, (_, steps))| {
                let landing = steps.last()?;
                (landing.land == horizon && landing.lift < landing.land)
                    .then(|| landing.at.sole[2] - surface(&self.legs[1 - side].1, horizon))
            })
            .unwrap_or(0.0);
        let ascent = (rise - 0.08 * body_scale).max(0.0);
        let stepping_up = rise > 0.02 * body_scale;
        let bound_ramp = 0.20 * body_scale;
        // Keep wide flat strides within the 50 mm vertical bob band without
        // stacking extra crouch on top of a clip that already bends at mid-stance.
        let half_stride = 0.5 * segment.stride;
        let stride_drop = self.leg_length
            - (self.leg_length * self.leg_length - half_stride * half_stride)
                .max(0.0)
                .sqrt();
        let natural_drop = self.pelvis.mid_stance_drop(self.leg_length, self.size_ratio);
        let needed_crouch = (stride_drop - 0.018 * body_scale).max(0.0) * 0.72;
        let steady_crouch = if uneven || segment.turning {
            0.0
        } else if let Some(crouch) = self.crouch {
            crouch.clamp(0.0, 0.25 * body_scale)
        } else {
            (needed_crouch - natural_drop).max(0.0)
        };
        let tangent = segment.travel_tangent();
        if let Some(prev_tangent) = state.last_tangent
            && (state.forward != 0.0 || state.lateral_carry != [0.0, 0.0])
        {
            let old_shift = [
                prev_tangent[0] * state.forward + state.lateral_carry[0],
                prev_tangent[1] * state.forward + state.lateral_carry[1],
            ];
            let along = old_shift[0] * tangent[0] + old_shift[1] * tangent[1];
            state.lateral_carry = [
                old_shift[0] - tangent[0] * along,
                old_shift[1] - tangent[1] * along,
            ];
            state.forward = along;
        }
        state.last_tangent = Some(tangent);

        let sample = |at| {
            let motion = segment.motion(at);
            let mut base = self.compose_base(segment, entry, at, motion, None);
            let heights = self.legs.each_ref().map(|(_, steps)| surface(steps, at));
            let terrain = (heights[0] + heights[1]) * 0.5 - self.initial_ground;
            let walk_clip = base.clips[1];
            let crouch = steady_crouch * walk_clip.weight;
            base.place[2] =
                initial_z + terrain + self.idle_lift + self.stance_lift * walk_clip.weight;
            let start_bound = if segment.moving_entry {
                1.0
            } else {
                ease(motion.distance / bound_ramp)
            };
            let end_bound = if segment.end_speed <= 0.01 {
                ease((end_distance - motion.distance) / bound_ramp)
            } else {
                1.0
            };
            let bound = if segment.turning || segment.distance <= 1e-4 {
                0.0
            } else {
                0.18 * body_scale * start_bound * end_bound
            };
            let goals = self.foot_goals(at);
            let legs = self.pelvis.at(walk_clip.time, walk_clip.weight);
            let shift = self.start_shift(at);
            let evaluate = self.height_probe(base, at, &legs, &goals, reach_share);
            let seg = *segment;
            let candidate = move |xy_shift: [f32; 2]| {
                let place = seg.place_with_shift(motion, xy_shift);
                let place = add(place, shift);
                let (desired, ceiling) = evaluate(place);
                (desired - crouch, ceiling)
            };
            // With split support heights, favour the upper end of the reachable
            // band. The lower leg's extension is still a hard ceiling.
            let turn_lift = if motion.turning {
                0.016 * body_scale * walk_clip.weight
            } else {
                0.0
            };
            let bias = (heights[0] - heights[1]).abs() * 0.10 + turn_lift;
            (base.place[2], bound, candidate, bias, motion, goals)
        };
        let mut probes = Vec::with_capacity(rows_in_step);
        loop {
            probes.push((at, sample(at)));
            if at == horizon {
                break;
            }
            at = (at + ROW_STEP).min(horizon);
        }
        const FORWARD_LEAD_ROWS: usize = 9;
        // Let small leg-reach dips be absorbed vertically rather than surging
        // forward and back along the path, and smoothly cap the horizontal shift
        // rate to a small share of the walking speed in steady flat cruise.
        let vertical_crouch_allowance = 0.032 * body_scale;
        let ramp = segment.stride.max(0.25 * body_scale);
        for (i, (at, (z, bound, candidate, height_bias, motion, _))) in probes.iter().enumerate() {
            let at = *at;
            let travel = motion.distance;
            let path_speed = motion.speed;
            let turning = motion.turning;
            let (_, preview_bound, predicted, preview_bias, ..) =
                &probes[(i + FORWARD_LEAD_ROWS).min(probes.len() - 1)].1;
            let start_share = if segment.moving_entry {
                0.0
            } else {
                1.0 - ease((travel - 1.8 * ramp) / (0.6 * ramp))
            };
            let end_share = if segment.stop {
                1.0 - ease((end_distance - travel - 1.8 * ramp) / (0.6 * ramp))
            } else {
                0.0
            };
            let turn_share = if turning || segment.near_turn { 1.0 } else { 0.0 };
            let transition = if uneven {
                1.0
            } else {
                start_share.max(end_share).max(turn_share)
            };
            let allowance = vertical_crouch_allowance * (1.0 - transition);
            let requested = if *preview_bound == 0.0 {
                0.0
            } else {
                let (wish0, ceil0) = predicted([0.0, 0.0]);
                if wish0 + preview_bias - ceil0 <= allowance {
                    0.0
                } else {
                    let bias = if uneven {
                        0.05
                    } else {
                        0.20 - 0.10 * transition
                    };
                    [-1.0_f32, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0]
                        .into_iter()
                        .map(|share| {
                            let d = share * preview_bound;
                            let (wish, ceiling) = predicted([tangent[0] * d, tangent[1] * d]);
                            (
                                d,
                                (wish + preview_bias - ceiling - allowance).max(0.0)
                                    + bias * d.abs(),
                            )
                        })
                        .min_by(|a, b| a.1.total_cmp(&b.1))
                        .map_or(0.0, |choice| choice.0)
                }
            };
            // Shift toward the lower planted leg just before reaching a tall
            // tread. That leg can then carry the pelvis higher at touchdown.
            let approach = ease(1.0 - (horizon - at).seconds() as f32 / 0.25);
            let requested = (requested - (0.5 * ascent).min(0.035 * body_scale) * approach)
                .clamp(-bound, *bound);
            let dt = (at - previous).seconds() as f32;
            let freq = 14.0 + 9.0 * transition;
            let drift = state.forward - requested;
            let response = (state.forward_rate + freq * drift) * dt;
            let decay = (-freq * dt).exp();
            let limit = bound.max(state.forward.abs());
            let candidate_forward =
                (requested + (drift + response) * decay).clamp(-limit, limit);
            let candidate_rate = (state.forward_rate - freq * response) * decay;
            if transition >= 0.999 {
                state.forward = candidate_forward;
                state.forward_rate = candidate_rate;
            } else {
                let max_shift_rate = 0.11 * path_speed.max(0.0) + transition * 2.0 * body_scale;
                let next_forward = if dt > 0.0 {
                    let delta = (candidate_forward - state.forward)
                        .clamp(-max_shift_rate * dt, max_shift_rate * dt);
                    (state.forward + delta).clamp(-limit, limit)
                } else {
                    candidate_forward
                };
                state.forward_rate = if (next_forward - candidate_forward).abs() < 1e-6 {
                    candidate_rate.clamp(-max_shift_rate, max_shift_rate)
                } else if dt > 0.0 {
                    ((next_forward - state.forward) / dt).clamp(-max_shift_rate, max_shift_rate)
                } else {
                    0.0
                };
                state.forward = next_forward;
            }
            let carry_decay = (-14.0 * dt).exp();
            state.lateral_carry = [
                state.lateral_carry[0] * carry_decay,
                state.lateral_carry[1] * carry_decay,
            ];
            let xy_shift = [
                tangent[0] * state.forward + state.lateral_carry[0],
                tangent[1] * state.forward + state.lateral_carry[1],
            ];
            let (desired, ceiling) = candidate(xy_shift);
            targets.push((at, z + desired + height_bias, z + ceiling, xy_shift));
            previous = at;
        }

        // Every planted ankle must remain within reach. Spread a drop in the
        // reachable pelvis height before touchdown rather than dropping at contact.
        let vertical_rate = 0.60 * body_scale;
        let upward_rate = if stepping_up {
            0.90 * body_scale
        } else {
            vertical_rate
        };
        if let Some((_, _, ceiling)) = state.vertical {
            let dt = (targets[0].0 - state.tick).seconds() as f32;
            targets[0].2 = targets[0].2.min(ceiling + upward_rate * dt);
        }
        for i in 1..targets.len() {
            let dt = (targets[i].0 - targets[i - 1].0).seconds() as f32;
            targets[i].2 = targets[i].2.min(targets[i - 1].2 + upward_rate * dt);
        }
        let mut down_rate = vertical_rate;
        if let Some((prev_h, _, _)) = state.vertical {
            for &(at, _, ceiling, _) in &targets {
                let dt = (at - state.tick).seconds() as f32;
                if dt > 0.0 && prev_h > ceiling {
                    down_rate = down_rate.max((prev_h - ceiling) / dt);
                }
            }
        }
        for i in (0..targets.len() - 1).rev() {
            let dt = (targets[i + 1].0 - targets[i].0).seconds() as f32;
            targets[i].2 = targets[i].2.min(targets[i + 1].2 + down_rate * dt);
        }

        // Solve the critically damped spring against the known support target.
        // Its response is anticipated so the filter does not lift a foot at touchdown.
        // A tall tread needs weight transfer before its contact. Lead the
        // current support change sooner without querying the next swing.
        let frequency = if stepping_up { 29.0 } else { 19.0 };
        let lead_rows = if stepping_up { 20 } else { 12 };
        let (mut height, mut velocity, _) =
            state
                .vertical
                .unwrap_or((initial_z.min(targets[0].2), 0.0, targets[0].2));
        let body_limit = (segment.peak_speed * 1.4 + 1.1 * body_scale).max(2.5 * body_scale);
        let mut body_speed_ratio = 0.0_f32;
        let mut rows = Vec::with_capacity(if poses { targets.len() } else { 0 });
        for (i, &(at, _, ceiling, xy_shift)) in targets.iter().enumerate() {
            let dt = (at - state.tick).seconds() as f32;
            let (_, desired, predicted_limit, _) = targets[(i + lead_rows).min(targets.len() - 1)];
            let target = desired.min(predicted_limit);
            let drift = height - target;
            let response = (velocity + frequency * drift) * dt;
            let decay = (-frequency * dt).exp();
            let next_height = target + (drift + response) * decay;
            let next_velocity = (velocity - frequency * response) * decay;
            height = next_height.min(ceiling);
            velocity = if next_height <= ceiling {
                next_velocity
            } else {
                next_velocity.min(0.0)
            };
            self.height.push((at, height, xy_shift));
            let (_, _, _, _, motion, goals) = &probes[i].1;
            let base = self.compose_base(segment, entry, at, *motion, Some((height, xy_shift)));
            if let Some(previous) = state.last_place
                && dt > 0.0
            {
                let speed = length(sub(base.place, previous)) / dt;
                body_speed_ratio = body_speed_ratio.max(speed / body_limit);
            }
            state.last_place = Some(base.place);
            if poses {
                rows.push(StepPose {
                    tick: at,
                    base,
                    goals: self.named_goals(*goals),
                });
            }
            state.tick = at;
            state.vertical = Some((height, velocity, ceiling));
        }
        (rows, body_speed_ratio)
    }

    fn height_probe(
        &self,
        base: Base,
        at: Tick,
        legs: &[LegPose; 2],
        goals: &[FootGoal; 2],
        reach_share: f32,
    ) -> impl Fn(Vec3) -> (f32, f32) + use<> {
        let body_scale = self.body_scale();
        let world = |p: Vec3| {
            add(
                [0.0, 0.0, base.place[2]],
                rotate(
                    base.turn,
                    std::array::from_fn(|axis| {
                        (p[axis] - self.mesh_middle[axis]) * self.size_ratio[axis]
                    }),
                ),
            )
        };
        let length = |v| dot(v, v).sqrt();
        let probes = legs.each_ref().map(|leg| {
            let (hip, knee, ankle) = (world(leg.hip), world(leg.knee), world(leg.ankle));
            let longest = (length(sub(hip, knee)) + length(sub(knee, ankle))) * reach_share;
            (
                hip,
                longest * longest,
                dot(sub(hip, ankle), sub(hip, ankle)),
            )
        });
        let constraints = std::array::from_fn::<_, 2, _>(|side| {
            let (hip, reach, relaxed) = probes[side];
            let (_, moving, u) = swing(&self.legs[side].1, at);
            let planted = moving.is_none();
            let weight = if planted {
                1.0
            } else {
                1.0 - ease(u.min(1.0 - u) / 0.035)
            };
            (sub(hip, goals[side].target), reach, relaxed, weight, planted)
        });
        let ik = goals[0].weight;
        move |place| {
            let mut desired = f32::NEG_INFINITY;
            let mut reach = f32::INFINITY;
            for (delta, longest, relaxed, support, _planted) in constraints {
                let x = place[0] + delta[0];
                let y = place[1] + delta[1];
                let across = x * x + y * y;
                let offset = |span_squared: f32| (span_squared - across).max(0.0).sqrt() - delta[2];
                reach = reach.min(offset(longest));
                if support > 0.0 {
                    desired = desired.max(offset(relaxed) * support);
                }
            }
            let desired = if desired.is_finite() { desired } else { 0.0 };
            (
                desired.clamp(-0.10 * body_scale, 0.15 * body_scale) * ik,
                reach,
            )
        }
    }
}
