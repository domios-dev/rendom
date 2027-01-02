//! A planned walk has immutable foot contacts. Its clock can be saved independently.

use crate::pelvis::Pelvis;
use crate::shoe::Shoe;
use crate::swing::{
    Clearance, SwingCurve, ease, heading, horizontal_unit, rotate_horizontal, signed_yaw_delta,
    stance_contact, swing,
};
use crate::walk::{ACCEL_SECONDS, Motion, length};
use rendom_core::math::{Turn, Vec3, add, dot, mix, normalize, rotate, sub};
use rendom_core::{Name, ObjectId, Tick};
use rendom_mesh::GaitRig;
use rendom_scene::{Base, ClipShare, LimbGoal, WorldBox};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

pub(crate) const EDGE_STEP: f32 = 0.50;
pub(crate) const MAX_CADENCE: f32 = 2.15;
const COMFORTABLE_CADENCE: f32 = 1.95;
pub(crate) const REFERENCE_LEG_LENGTH_M: f32 = 0.82;
pub(crate) const MAX_CROUCH_SHARE: f32 = 0.25;
pub(crate) const WEIGHT_SHIFT_SECONDS: f64 = 0.18;
pub(crate) const FOOT_BLEND_SECONDS: f64 = 0.10;
pub(crate) const RELEASE_SECONDS: f64 = 0.18;
const SETTLE_SECONDS: f64 = 0.36;

pub(crate) fn body_scale_for(leg_length: f32) -> f32 {
    (leg_length / REFERENCE_LEG_LENGTH_M).max(0.05)
}

pub(crate) fn settled_end(arrival: Tick, film_end: Tick) -> Tick {
    // Let a cut trim the release, but still refuse an arrival beyond the film.
    arrival.max((arrival + Tick::from_seconds(SETTLE_SECONDS)).min(film_end))
}

#[derive(Debug)]
pub struct Walker {
    pub(crate) stand: u32,
    pub(crate) walk: u32,
    pub(crate) rig: GaitRig,
    pub(crate) speed: f32,
    pub(crate) phase_step: f32,
    pub(crate) first_phase: f32,
    pub(crate) step_m: f32,
    pub(crate) first_foot: usize,
    pub(crate) mesh_middle: Vec3,
    pub(crate) mesh_size: Vec3,
    pub(crate) stand_ankles: [Vec3; 2],
    pub(crate) shoes: Arc<[Shoe; 2]>,
    pub(crate) pelvis: Arc<Pelvis>,
    pub(crate) stance_lift: f32,
    pub(crate) reach: f32,
    pub(crate) leg_length: f32,
    pub(crate) max_stride: f32,
    pub(crate) limbs: [Name; 2],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Plant {
    pub(crate) ankle: Vec3,
    pub(crate) basis: Turn,
    pub(crate) sole: Vec3,
    pub(crate) ground: ObjectId,
    pub(crate) anchor: Vec3,
    pub(crate) support: WorldBox,
    pub(crate) footprint: [Vec3; 7],
    pub(crate) chosen_at: Tick,
    pub(crate) level: bool,
    pub(crate) descends: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) override_pose: Option<(Vec3, Turn)>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct FootStep {
    pub(crate) land: Tick,
    pub(crate) lift: Tick,
    pub(crate) at: Plant,
    pub(crate) clearance: Clearance,
    pub(crate) strength: f32,
    pub(crate) roll_until: Tick,
    pub(crate) terminal: bool,
    pub(crate) swing: Option<SwingCurve>,
}

/// Motion profile for a single planned step (built from StepInput, independent of Walk).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) struct StepSegment {
    pub(crate) start_tick: Tick,
    pub(crate) move_start_tick: Tick,
    pub(crate) end_tick: Tick,
    pub(crate) start_place: Vec3,
    pub(crate) end_place: Vec3,
    pub(crate) start_body_dir: Vec3,
    pub(crate) end_body_dir: Vec3,
    pub(crate) start_speed: f32,
    pub(crate) end_speed: f32,
    pub(crate) peak_speed: f32,
    pub(crate) cruise_speed: f32,
    pub(crate) ramp: f64,
    pub(crate) brake: f64,
    pub(crate) acceleration: f64,
    pub(crate) start_distance: f32,
    pub(crate) distance: f32,
    pub(crate) start_phase: f32,
    pub(crate) end_phase: f32,
    pub(crate) start_walk_weight: f32,
    pub(crate) end_walk_weight: f32,
    pub(crate) stride: f32,
    pub(crate) turning: bool,
    pub(crate) near_turn: bool,
    pub(crate) stop: bool,
    pub(crate) moving_entry: bool,
}

impl StepSegment {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        start_tick: Tick,
        move_start_tick: Tick,
        end_tick: Tick,
        start_place: Vec3,
        end_place: Vec3,
        start_body_dir: Vec3,
        end_body_dir: Vec3,
        start_speed: f32,
        end_speed: f32,
        peak_speed: f32,
        start_distance: f32,
        start_phase: f32,
        end_phase: f32,
        start_walk_weight: f32,
        end_walk_weight: f32,
        stride: f32,
        turning: bool,
        near_turn: bool,
        stop: bool,
        moving_entry: bool,
    ) -> Self {
        let distance = length(sub(end_place, start_place));
        let duration = (end_tick - move_start_tick).seconds().max(0.0);
        let peak = f64::from(peak_speed.max(start_speed).max(end_speed).max(0.05));
        let accel = peak / ACCEL_SECONDS;
        let (cruise_speed, ramp, brake) = if distance > 1e-5 && duration > 1e-5 {
            let v0 = f64::from(start_speed.max(0.0));
            let v1 = f64::from(end_speed.max(0.0));
            let d = f64::from(distance);
            let p = peak.min((accel * d + 0.5 * (v0 * v0 + v1 * v1)).sqrt());
            let r = (p - v0).max(0.0) / accel;
            let b = (p - v1).max(0.0) / accel;
            let total = r + b + (d - 0.5 * (p + v0) * r - 0.5 * (p + v1) * b).max(0.0) / p;
            if total > 1e-5 {
                let scale = duration / total;
                (p as f32 / scale as f32, r * scale, b * scale)
            } else {
                ((d / duration) as f32, 0.0, 0.0)
            }
        } else {
            (0.0, 0.0, 0.0)
        };
        Self {
            start_tick,
            move_start_tick,
            end_tick,
            start_place,
            end_place,
            start_body_dir: horizontal_unit(start_body_dir),
            end_body_dir: horizontal_unit(end_body_dir),
            start_speed,
            end_speed,
            peak_speed: peak_speed.max(0.05),
            cruise_speed,
            ramp,
            brake,
            acceleration: accel,
            start_distance,
            distance,
            start_phase,
            end_phase,
            start_walk_weight,
            end_walk_weight,
            stride: stride.max(1e-4),
            turning,
            near_turn,
            stop,
            moving_entry,
        }
    }

    pub(crate) fn settling(
        start_tick: Tick,
        end_tick: Tick,
        place: Vec3,
        body_dir: Vec3,
        peak_speed: f32,
        distance: f32,
        phase: f32,
        start_walk_weight: f32,
        stride: f32,
        moving_entry: bool,
    ) -> Self {
        Self::new(
            start_tick,
            start_tick,
            end_tick,
            place,
            place,
            body_dir,
            body_dir,
            0.0,
            0.0,
            peak_speed,
            distance,
            phase,
            phase,
            start_walk_weight,
            0.0,
            stride,
            false,
            false,
            true,
            moving_entry,
        )
    }

    pub(crate) fn direction_at(&self, tick: Tick) -> Vec3 {
        let total = (self.end_tick - self.move_start_tick).0.max(1) as f32;
        let u = ((tick - self.move_start_tick).0 as f32 / total).clamp(0.0, 1.0);
        let delta = signed_yaw_delta(self.start_body_dir, self.end_body_dir);
        rotate_horizontal(self.start_body_dir, delta * ease(u))
    }

    pub(crate) fn motion(&self, tick: Tick) -> Motion {
        let direction = self.direction_at(tick);
        if tick <= self.move_start_tick {
            return Motion {
                place: self.start_place,
                direction,
                distance: self.start_distance,
                speed: self.start_speed,
                turning: self.turning,
            };
        }
        if tick >= self.end_tick {
            return Motion {
                place: self.end_place,
                direction: self.end_body_dir,
                distance: self.start_distance + self.distance,
                speed: self.end_speed,
                turning: self.turning,
            };
        }
        let duration = (self.end_tick - self.move_start_tick).seconds();
        if self.distance <= 1e-5 || duration <= 1e-6 {
            let u = ((tick - self.move_start_tick).seconds() / duration.max(1e-6)) as f32;
            let speed = self.start_speed + (self.end_speed - self.start_speed) * ease(u);
            return Motion {
                place: mix(self.start_place, self.end_place, ease(u)),
                direction,
                distance: self.start_distance + self.distance * ease(u),
                speed,
                turning: self.turning,
            };
        }
        let within = (tick - self.move_start_tick).seconds();
        let v0 = f64::from(self.start_speed.max(0.0));
        let v1 = f64::from(self.end_speed.max(0.0));
        let d = f64::from(self.distance);
        let v_avg = d / duration;
        let steady = (v0 - v1).abs() <= 0.05 * v_avg.max(0.1)
            && (v_avg - 0.5 * (v0 + v1)).abs() <= 0.20 * v_avg.max(0.1);
        let (travelled, speed) = if steady {
            let u = (within / duration).clamp(0.0, 1.0);
            (d * u, v_avg)
        } else {
            let v_mid = 2.0 * v_avg - 0.5 * (v0 + v1);
            if v_mid >= 0.0 {
                let half = 0.5 * duration;
                if within <= half {
                    let s = v0 + (v_mid - v0) * (within / half);
                    (0.5 * (v0 + s) * within, s)
                } else {
                    let past = within - half;
                    let s = v_mid + (v1 - v_mid) * (past / half);
                    (0.5 * (v0 + v_mid) * half + 0.5 * (v_mid + s) * past, s)
                }
            } else if v0 > 1e-6 && v1 <= 1e-6 {
                let t_stop = (2.0 * d / v0).min(duration);
                if within <= t_stop {
                    let s = v0 * (1.0 - within / t_stop);
                    (0.5 * (v0 + s) * within, s)
                } else {
                    (d, 0.0)
                }
            } else {
                let u = (within / duration).clamp(0.0, 1.0);
                (d * u, v_avg)
            }
        };
        let progress = (travelled / d).clamp(0.0, 1.0) as f32;
        Motion {
            place: mix(self.start_place, self.end_place, progress),
            direction,
            distance: self.start_distance + self.distance * progress,
            speed: (speed as f32).max(0.0),
            turning: self.turning,
        }
    }

    pub(crate) fn travel_tangent(&self) -> Vec3 {
        if self.distance > 1e-5 {
            let d = sub(self.end_place, self.start_place);
            let h = horizontal_unit(d);
            if h != [0.0; 3] {
                return h;
            }
        }
        horizontal_unit(self.end_body_dir)
    }

    pub(crate) fn place_with_shift(&self, motion: Motion, xy_shift: [f32; 2]) -> Vec3 {
        add(motion.place, [xy_shift[0], xy_shift[1], 0.0])
    }

    pub(crate) fn phase_at(&self, tick: Tick, motion: Motion) -> f32 {
        let u = if self.distance > 1e-5 {
            ((motion.distance - self.start_distance) / self.distance).clamp(0.0, 1.0)
        } else {
            let total = (self.end_tick - self.move_start_tick).0.max(1) as f32;
            ((tick - self.move_start_tick).0 as f32 / total).clamp(0.0, 1.0)
        };
        self.start_phase + (self.end_phase - self.start_phase) * u
    }

    pub(crate) fn walk_weight_at(&self, tick: Tick, _motion: Motion) -> f32 {
        if tick <= self.move_start_tick {
            return self.start_walk_weight.clamp(0.0, 1.0);
        }
        let total = (self.end_tick - self.move_start_tick).0.max(1) as f32;
        let u = ((tick - self.move_start_tick).0 as f32 / total).clamp(0.0, 1.0);
        (self.start_walk_weight + (self.end_walk_weight - self.start_walk_weight) * ease(u))
            .clamp(0.0, 1.0)
    }
}

#[derive(Debug, Serialize)]
pub(crate) struct Footwork {
    pub(crate) stand: u32,
    pub(crate) walk: u32,
    pub(crate) forward: Vec3,
    pub(crate) starts: Tick,
    pub(crate) first_lift: Tick,
    pub(crate) first_land: Tick,
    pub(crate) weight_shift: Vec3,
    pub(crate) initial_ground: f32,
    pub(crate) initial_place_z: f32,
    pub(crate) idle_lift: f32,
    pub(crate) stance_lift: f32,
    pub(crate) leg_length: f32,
    pub(crate) size_ratio: Vec3,
    pub(crate) mesh_middle: Vec3,
    pub(crate) foot_weight_floor: f32,
    pub(crate) moving_entry: bool,
    pub(crate) crouch: Option<f32>,
    pub(crate) pelvis: Arc<Pelvis>,
    pub(crate) shoes: Arc<[Shoe; 2]>,
    pub(crate) segments: Vec<StepSegment>,
    pub(crate) height: Vec<(Tick, f32, [f32; 2])>,
    pub(crate) speed_ratio: f32,
    pub(crate) body_speed_ratio: f32,
    pub(crate) legs: [(Name, Vec<FootStep>); 2],
}

pub(crate) struct Footfall {
    pub tick: Tick,
    pub foot: u32,
    pub place: Vec3,
    pub ground: ObjectId,
    pub strength: f32,
    pub lift: Tick,
    pub swing_share: f32,
    pub swing_peak: f32,
}

#[derive(Clone, Copy)]
pub(crate) struct FootGoal {
    pub(crate) target: Vec3,
    pub(crate) turn: Turn,
    pub(crate) pole: Vec3,
    pub(crate) weight: f32,
}

impl Walker {
    pub fn speed(&self) -> f32 {
        self.speed
    }

    pub(crate) fn needs_turn(&self, points: &[Vec3], turn: Turn) -> bool {
        let facing = rotate(turn, self.rig.forward);
        let directions = points
            .windows(2)
            .map(|pair| sub(pair[1], pair[0]))
            .map(|v| [v[0], v[1], 0.0])
            .filter(|&v| dot(v, v) > 1e-8)
            .map(normalize);
        let mut previous = normalize([facing[0], facing[1], 0.0]);
        for direction in directions {
            if dot(previous, direction) < 0.5 {
                return true;
            }
            previous = direction;
        }
        false
    }

    pub(crate) fn steps_for(&self, distance: f32) -> usize {
        if distance <= 0.0 {
            return 0;
        }
        let nominal = self.captured_stride();
        (distance / nominal + 1.0 - 2.0 * EDGE_STEP)
            .round()
            .max(1.0) as usize
    }

    pub(crate) fn body_scale(&self) -> f32 {
        body_scale_for(self.leg_length)
    }

    pub fn max_stride(&self) -> f32 {
        self.max_stride
    }

    pub fn max_cadence(&self) -> f32 {
        self.phase_step.recip().max(MAX_CADENCE)
    }

    pub fn max_crouch(&self) -> f32 {
        MAX_CROUCH_SHARE * self.body_scale()
    }

    pub fn validate_knobs(&self, knobs: rendom_scene::WalkKnobs) -> Result<(), rendom_core::Error> {
        knobs.check()?;
        let cadence_limit = self.max_cadence();
        let max_crouch = self.max_crouch();
        if let Some(stride) = knobs.stride
            && stride > self.max_stride * 1.0001
        {
            return Err(crate::order::refused(
                "act.bad_walk",
                format!(
                    "stride {stride:.3} m exceeds this rig's leg reach limit {:.3} m",
                    (self.max_stride * 1000.0).floor() / 1000.0
                ),
                "lower stride or omit it",
            ));
        }
        if let Some(cadence) = knobs.cadence
            && cadence > cadence_limit * 1.0001
        {
            return Err(crate::order::refused(
                "act.pace_too_fast",
                format!(
                    "cadence {cadence:.3} steps/s exceeds this rig's limit {:.3} steps/s",
                    (cadence_limit * 1000.0).floor() / 1000.0
                ),
                "lower cadence or omit it",
            ));
        }
        if let Some(crouch) = knobs.crouch
            && crouch > max_crouch * 1.0001
        {
            return Err(crate::order::refused(
                "act.bad_walk",
                format!(
                    "crouch {crouch:.3} m exceeds this rig's limit {:.3} m",
                    (max_crouch * 1000.0).floor() / 1000.0
                ),
                "lower crouch or omit it",
            ));
        }
        Ok(())
    }

    pub(crate) fn captured_stride(&self) -> f32 {
        self.step_m
            .clamp(0.06 * self.body_scale().min(1.0), self.reach)
    }

    pub(crate) fn captured_pace_limit(&self, distance: f32) -> f32 {
        if distance <= 0.0 {
            return f32::INFINITY;
        }
        let intervals = self.steps_for(distance) as f32 - 1.0 + 2.0 * EDGE_STEP;
        let stride = distance / intervals;
        // A shorter stride has a slower maximum pace instead of a faster cycle.
        stride / self.phase_step
    }

    pub fn fastest_pace(&self) -> f32 {
        self.max_stride * self.phase_step.recip().max(MAX_CADENCE)
    }

    pub fn fastest_pace_for(&self, distance: f32) -> f32 {
        if distance <= 0.0 {
            return f32::INFINITY;
        }
        let cadence_limit = self.phase_step.recip().max(MAX_CADENCE);
        distance.min(self.max_stride) * cadence_limit
    }

    pub(crate) fn preferred_stride(&self, pace: f32) -> f32 {
        let captured = self.captured_stride();
        let captured_cadence = self.phase_step.recip();
        let cadence_limit = captured_cadence.max(MAX_CADENCE);
        let reference_cadence = COMFORTABLE_CADENCE.min(cadence_limit);
        let reference_pace = captured * reference_cadence;
        if pace <= reference_pace {
            return captured;
        }
        let cadence = (reference_cadence * (pace / reference_pace).sqrt()).min(cadence_limit);
        (pace / cadence).min(self.max_stride)
    }

    pub(crate) fn stride_and_cadence_with_knobs(
        &self,
        pace: f32,
        distance: f32,
        knobs: rendom_scene::WalkKnobs,
    ) -> Result<(f32, f32), rendom_core::Error> {
        self.validate_knobs(knobs)?;
        let cadence_limit = self.max_cadence();
        let (mut stride, mut cadence) = self.stride_and_cadence(pace, distance);
        if let Some(s) = knobs.stride {
            stride = s.min(distance.max(1e-4)).max(1e-4);
            if knobs.cadence.is_none() && pace > 0.0 {
                cadence = (pace / stride).clamp(rendom_scene::MIN_CADENCE, cadence_limit);
            }
        }
        if let Some(c) = knobs.cadence {
            cadence = c;
            if knobs.stride.is_none() && pace > 0.0 {
                stride = (pace / cadence).clamp(1e-4, self.max_stride);
            }
        }
        Ok((stride, cadence))
    }

    pub(crate) fn stride_and_cadence(&self, pace: f32, distance: f32) -> (f32, f32) {
        let captured = self.captured_stride();
        let captured_cadence = self.phase_step.recip();
        let cadence_limit = captured_cadence.max(MAX_CADENCE);
        if distance <= 0.0 || pace <= 0.0 {
            return (captured, captured_cadence);
        }
        let faster = pace > self.captured_pace_limit(distance) * 1.0001;
        if !faster {
            let steps = self.steps_for(distance);
            let intervals = (steps as f32 - 1.0 + 2.0 * EDGE_STEP).max(1.0);
            let stride = (distance / intervals).max(1e-4);
            let cadence = (pace / stride).clamp(rendom_scene::MIN_CADENCE, cadence_limit);
            return (stride, cadence);
        }
        let preferred = self.preferred_stride(pace);
        let wanted = (distance / preferred).round();
        let least = (distance / self.max_stride).ceil().max(1.0);
        let most = (distance * cadence_limit / pace).floor().max(least);
        let steps = wanted.clamp(least, most) as usize;
        let intervals = (steps as f32 - 1.0 + 2.0 * EDGE_STEP).max(1.0);
        let stride = (distance / intervals).max(1e-4);
        let cadence = (pace / stride).clamp(captured_cadence, cadence_limit);
        (stride, cadence)
    }
}

impl Footwork {
    pub(crate) fn plants(&self, end: Tick) -> impl Iterator<Item = (Tick, Tick, &Plant)> {
        self.legs.iter().flat_map(move |(_, steps)| {
            steps.iter().enumerate().map(move |(index, step)| {
                let lift = steps.get(index + 1).map_or(end, |next| next.lift);
                (step.land, lift, &step.at)
            })
        })
    }

    pub fn speed_ratio(&self) -> f32 {
        self.speed_ratio
    }

    pub fn body_speed_ratio(&self) -> f32 {
        self.body_speed_ratio
    }

    pub(crate) fn body_scale(&self) -> f32 {
        body_scale_for(self.leg_length)
    }

    pub fn ends(&self) -> Tick {
        self.legs[0]
            .1
            .last()
            .unwrap()
            .land
            .max(self.legs[1].1.last().unwrap().land)
    }

    pub fn slots(&self) -> [u32; 2] {
        [self.stand, self.walk]
    }

    fn segment_at(&self, tick: Tick) -> Option<&StepSegment> {
        if self.segments.is_empty() {
            return None;
        }
        let n = self.segments.partition_point(|seg| seg.end_tick < tick);
        Some(&self.segments[n.min(self.segments.len() - 1)])
    }

    pub fn base(&self, base: Base, tick: Tick) -> Base {
        let Some(seg) = self.segment_at(tick) else {
            return base;
        };
        let motion = seg.motion(tick);
        self.compose_base(seg, base, tick, motion, self.height_at(tick))
    }

    fn height_at(&self, tick: Tick) -> Option<(f32, [f32; 2])> {
        let n = self.height.partition_point(|(at, _, _)| *at <= tick);
        self.height
            .get(n.saturating_sub(1))
            .map(|&(time, from, shift)| {
                self.height
                    .get(n)
                    .map_or((from, shift), |&(next, to, end_shift)| {
                        let share =
                            ((tick - time).0 as f32 / (next - time).0 as f32).clamp(0.0, 1.0);
                        (
                            from + (to - from) * share,
                            [
                                shift[0] + (end_shift[0] - shift[0]) * share,
                                shift[1] + (end_shift[1] - shift[1]) * share,
                            ],
                        )
                    })
            })
    }

    /// Single pose builder used by both film playback and incremental step output.
    pub(crate) fn compose_base(
        &self,
        segment: &StepSegment,
        mut base: Base,
        tick: Tick,
        motion: Motion,
        height_shift: Option<(f32, [f32; 2])>,
    ) -> Base {
        let weight = segment.walk_weight_at(tick, motion);
        base.turn = heading(self.forward, motion.direction, base.turn);
        base.place = motion.place;
        if let Some((z, xy_shift)) = height_shift {
            if xy_shift != [0.0, 0.0] {
                let place = segment.place_with_shift(motion, xy_shift);
                base.place[..2].copy_from_slice(&place[..2]);
            }
            base.place[2] = z;
        }
        base.place = add(base.place, self.start_shift(tick));
        let phase = segment.phase_at(tick, motion);
        base.clips[..2].copy_from_slice(&[
            ClipShare {
                clip: self.stand,
                time: 0.0,
                weight: 1.0 - weight,
            },
            ClipShare {
                clip: self.walk,
                time: phase,
                weight,
            },
        ]);
        base
    }

    pub(crate) fn start_shift(&self, tick: Tick) -> Vec3 {
        if self.moving_entry || self.weight_shift == [0.0; 3] {
            return [0.0; 3];
        }
        let shift_time =
            Tick::from_seconds(WEIGHT_SHIFT_SECONDS).min(self.first_lift - self.starts);
        // Establish contact before moving the pelvis over the standing leg.
        let blend = Tick::from_seconds(FOOT_BLEND_SECONDS).min(Tick(shift_time.0 / 2));
        let before =
            ease((tick - self.starts - blend).0 as f32 / (shift_time - blend).0.max(1) as f32);
        let after = ease(
            (tick - self.first_lift).0 as f32 / (self.first_land - self.first_lift).0.max(1) as f32,
        );
        self.weight_shift.map(|axis| axis * before * (1.0 - after))
    }

    pub fn goals(&self, at: Tick) -> [LimbGoal; 2] {
        self.named_goals(self.foot_goals(at))
    }

    pub(crate) fn named_goals(&self, goals: [FootGoal; 2]) -> [LimbGoal; 2] {
        std::array::from_fn(|side| {
            let FootGoal {
                target,
                turn,
                pole,
                weight,
            } = goals[side];
            LimbGoal {
                limb: self.legs[side].0.clone(),
                target,
                turn: Some(turn),
                pole: Some(pole),
                weight,
            }
        })
    }

    pub(crate) fn foot_goals(&self, at: Tick) -> [FootGoal; 2] {
        std::array::from_fn(|side| {
            let (_, steps) = &self.legs[side];
            let n = steps.partition_point(|step| step.land <= at).max(1);
            let landed = &steps[n - 1];
            let next = steps.get(n);
            let during_swing = next.filter(|step| at > step.lift);
            let until = during_swing.map_or(at, |step| step.lift);
            let toe_off = stance_contact(&self.shoes[side], self.size_ratio, landed, until);
            let (_, active, _) = swing(steps, at);
            let (ankle, turn, basis) = if let Some(step) = active
                && let Some(curve) = step.swing.as_ref()
            {
                curve.at_tick(&self.shoes[side], step.lift, step.land, at, step.clearance)
            } else {
                (toe_off.0, toe_off.1, landed.at.basis)
            };
            let forward = rotate(basis, self.forward);
            let body_scale = self.body_scale();
            let knee = add(
                ankle,
                [
                    0.8 * body_scale * forward[0],
                    0.8 * body_scale * forward[1],
                    0.36 * body_scale,
                ],
            );
            let start_support = &steps[0].at;
            let inclined = rotate(start_support.basis, [0.0, 0.0, 1.0])[2] < 0.998;
            let fade = if inclined || self.foot_weight_floor >= 0.999 {
                1.0
            } else {
                let ramp = ease(((at - self.starts).seconds() / FOOT_BLEND_SECONDS) as f32);
                self.foot_weight_floor + (1.0 - self.foot_weight_floor) * ramp
            };
            FootGoal {
                target: ankle,
                turn,
                pole: knee,
                weight: fade,
            }
        })
    }

    pub fn events(&self) -> impl Iterator<Item = Footfall> + '_ {
        self.legs
            .iter()
            .enumerate()
            .flat_map(move |(foot, (_, steps))| {
                steps.iter().skip(1).map(move |step| Footfall {
                    tick: step.land,
                    foot: (foot + 1) as u32,
                    place: step.at.sole,
                    ground: step.at.ground,
                    strength: step.strength,
                    lift: step.lift,
                    swing_share: self.shoes[foot].swing_share,
                    swing_peak: self.shoes[foot].swing_peak,
                })
            })
    }
}
