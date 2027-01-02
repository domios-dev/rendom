//! Incremental footstep planner and checkpoint state shared by film and game.

use crate::feet::{
    EDGE_STEP, FootStep, Footwork, Plant, StepSegment, WEIGHT_SHIFT_SECONDS, Walker,
};
use crate::order::refused;
use crate::pelvis::HeightState;
use crate::shoe::Shoe;
use crate::swing::{
    Clearance, SwingCurve, SwingSplice, TurnBlend, check_plant_support, heading, horizontal_unit,
    landing_contact, lift_shape, rotate_horizontal, signed_yaw_delta, sole_samples, stance_contact,
};
use crate::walk::{ACCEL_SECONDS, Walk, length};
use rendom_core::math::{
    Turn, Vec3, add, cross, dot, normalize, rotate, rotate_back, sub, turn_after, turn_around,
};
use rendom_core::{Error, ObjectId, Tick};
use rendom_mesh::{mesh_to_world_point, world_to_mesh_point};
use rendom_scene::{Base, LimbGoal, MIN_CADENCE, ROW_STEP, WalkKnobs};
use rendom_solid::{Capsule, Here, Touch};
use serde::{Deserialize, Serialize};

const MAX_BODY_TURN_PER_STEP: f32 = std::f32::consts::FRAC_PI_4;
const TURN_ENTER_RAD: f32 = 50.0 * std::f32::consts::PI / 180.0;
const TURN_EXIT_RAD: f32 = 20.0 * std::f32::consts::PI / 180.0;

fn turn_thresholds(turn_rate_deg: f32) -> (f32, f32, f32) {
    let max_foot_turn = turn_rate_deg.to_radians();
    let turn_enter = (max_foot_turn * 1.65).min(TURN_ENTER_RAD.max(max_foot_turn * 1.1));
    let turn_exit = (max_foot_turn * 0.67).min(TURN_EXIT_RAD);
    (max_foot_turn, turn_enter, turn_exit)
}

/// Steering input for a single planned step, built from a film route or a game stick.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StepInput {
    pub place: Vec3,
    pub direction: Vec3,
    pub speed: f32,
    pub stride: f32,
    pub cadence: f32,
    pub stop: bool,
}

/// Complete checkpoint at the end of a planned swing. Contains all walk state
/// needed to save, reload, or change goal without re-querying the start world.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FootstepState {
    version: u32,
    actor: ObjectId,
    size: Vec3,
    entry: Base,
    starts: Tick,
    step_index: usize,
    next_foot: usize,
    contacts: [FootStep; 2],
    height: HeightState,
    first: Option<(Tick, Tick)>,
    place: Vec3,
    feet_direction: Vec3,
    body_direction: Vec3,
    speed: f32,
    distance: f32,
    clip_phase: f32,
    stride: f32,
    cadence: f32,
    peak_speed: f32,
    walk_weight: f32,
    foot_weight: f32,
    initial_ground: f32,
    idle_lift: f32,
    weight_shift: Vec3,
    uneven: bool,
    moving_entry: bool,
    closing_pending: bool,
    stop_place: Option<Vec3>,
    stopped: bool,
    turning_in_place: bool,
    route_distance: f32,
    #[serde(default)]
    knobs: WalkKnobs,
}

impl FootstepState {
    /// The end of the last planned packet on the walk clock.
    pub fn tick(&self) -> Tick {
        self.height.tick
    }

    pub fn knobs(&self) -> WalkKnobs {
        self.knobs
    }

    pub fn set_knobs(&mut self, knobs: WalkKnobs) -> Result<(), Error> {
        knobs.check()?;
        self.knobs = knobs;
        Ok(())
    }

    pub fn place(&self) -> Vec3 {
        self.place
    }

    pub fn feet_direction(&self) -> Vec3 {
        self.feet_direction
    }

    pub fn body_direction(&self) -> Vec3 {
        self.body_direction
    }

    pub fn speed(&self) -> f32 {
        self.speed
    }

    pub fn distance(&self) -> f32 {
        self.distance
    }

    pub fn stride(&self) -> f32 {
        self.stride
    }

    pub fn cadence(&self) -> f32 {
        self.cadence
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    pub fn is_closing(&self) -> bool {
        self.closing_pending
    }
}

/// Thin route adapter that feeds one `StepInput` per step from a `Walk` into `Walker::step`.
pub struct StepPlan<'a> {
    profile: &'a Walker,
    path: &'a Walk,
    pace: f32,
}

/// One pose on the 120 Hz clock, ready to apply to the actor's skeleton.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepPose {
    pub tick: Tick,
    pub base: Base,
    pub goals: [LimbGoal; 2],
}

/// One planned swing and the poses up to its touchdown.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalkStep {
    contact: PlannedContact,
    segments: Vec<StepSegment>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    prefix_heights: Vec<(Tick, HeightState)>,
    reaim_limit: f32,
    #[serde(skip)]
    height: Vec<(Tick, f32, [f32; 2])>,
    pub poses: Vec<StepPose>,
}

/// Complete serializable mid-swing checkpoint: the saved state before the active
/// swing, the active swing, the saved tick inside that swing, and the state at
/// touchdown if no redirect happens.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalkCheckpoint {
    pub before: FootstepState,
    pub active: WalkStep,
    pub at: Tick,
    pub after: FootstepState,
}

impl WalkCheckpoint {
    /// Tick at which this checkpoint was saved.
    pub fn tick(&self) -> Tick {
        self.at
    }

    /// Whether the active swing may still be re-aimed at this checkpoint's tick.
    pub fn can_reaim(&self) -> bool {
        self.active.can_reaim_at(self.at)
    }

    /// Poses strictly after `self.at` through the active swing's touchdown.
    pub fn remaining_poses(&self) -> Vec<StepPose> {
        self.active
            .poses
            .iter()
            .filter(|pose| pose.tick > self.at)
            .cloned()
            .collect()
    }
}

impl WalkStep {
    pub fn lift_off(&self) -> Tick {
        self.contact.step.lift
    }

    pub fn touchdown(&self) -> Tick {
        self.contact.step.land
    }

    pub fn foot(&self) -> u32 {
        (self.contact.side + 1) as u32
    }

    pub fn support(&self) -> ObjectId {
        self.contact.step.at.ground
    }

    pub fn place(&self) -> Vec3 {
        self.contact.step.at.sole
    }

    pub fn swing_speed_ratio(&self) -> f32 {
        self.contact.speed_ratio
    }

    pub fn body_speed_ratio(&self) -> f32 {
        self.contact.body_speed_ratio
    }

    pub fn strength(&self) -> f32 {
        self.contact.step.strength
    }

    /// Progress in `[0.0, 1.0]` along this swing at `tick`.
    pub fn progress_at(&self, tick: Tick) -> f32 {
        let lift = self.contact.step.lift;
        let land = self.contact.step.land;
        self.contact.step.swing.as_ref().map_or_else(
            || {
                if tick <= lift {
                    0.0
                } else if tick >= land {
                    1.0
                } else {
                    (tick - lift).0 as f32 / (land - lift).0.max(1) as f32
                }
            },
            |curve| curve.phase_at(lift, land, tick),
        )
    }

    /// Whether this swing may still be re-aimed at `tick`: strictly inside the
    /// active swing `[lift_off, touchdown)` and at or before `reaim_limit`.
    pub fn can_reaim_at(&self, tick: Tick) -> bool {
        tick >= self.contact.step.lift
            && tick < self.contact.step.land
            && self.progress_at(tick) <= self.reaim_limit
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PlannedContact {
    step: FootStep,
    side: usize,
    speed_ratio: f32,
    body_speed_ratio: f32,
}

struct ResolvedSteering {
    start_place: Vec3,
    end_place: Vec3,
    plant_place: Vec3,
    stop_target: Option<Vec3>,
    start_body_dir: Vec3,
    next_feet_dir: Vec3,
    next_body_dir: Vec3,
    start_speed: f32,
    end_speed: f32,
    peak_speed: f32,
    stride: f32,
    cadence: f32,
    cadence_scale: f32,
    swing_stride_scale: f32,
    turning: bool,
    near_turn: bool,
    closing: bool,
    terminal: bool,
    stop: bool,
}

struct StepTiming {
    foot: usize,
    capture_swing: f32,
    move_start: Tick,
    lift: Tick,
    land: Tick,
    terminal: bool,
}

impl Walker {
    /// Initializes a saved footstep state from a standing pose in the current world.
    pub fn start_standing(
        &self,
        starts: Tick,
        base: Base,
        size: Vec3,
        actor: ObjectId,
        initial_world: &Here<'_>,
    ) -> Result<FootstepState, Error> {
        self.start_standing_with_knobs(
            starts,
            base,
            size,
            actor,
            initial_world,
            WalkKnobs::default(),
        )
    }

    /// Initializes a saved footstep state from a standing pose with explicit walk knobs.
    pub fn start_standing_with_knobs(
        &self,
        starts: Tick,
        base: Base,
        size: Vec3,
        actor: ObjectId,
        initial_world: &Here<'_>,
        knobs: WalkKnobs,
    ) -> Result<FootstepState, Error> {
        self.validate_knobs(knobs)?;
        let body_scale = self.body_scale();
        let query_scale = body_scale.max(0.5);
        let initial_surface = add(base.place, [0.0, 0.0, -0.5 * size[2]]);
        let initial_ground = self
            .ground_at(
                initial_world,
                actor,
                initial_surface,
                0.25 * query_scale,
                0.35 * query_scale,
            )?
            .map_or(initial_surface[2], |hit| hit.place[2]);
        let facing_dir = horizontal_unit(rotate(base.turn, self.rig.forward));
        let facing_dir = if facing_dir == [0.0; 3] {
            [1.0, 0.0, 0.0]
        } else {
            facing_dir
        };
        let stride = self.captured_stride();
        let cadence = self.phase_step.recip();
        let contact = |foot| {
            let plant = self.plant_at(
                foot,
                base.place,
                facing_dir,
                base.turn,
                starts,
                size,
                actor,
                stride,
                initial_ground,
                initial_world,
                true,
                0.0,
                None,
            )?;
            Ok::<_, Error>(FootStep {
                land: starts,
                lift: starts,
                at: plant,
                clearance: Clearance::default(),
                strength: 0.0,
                roll_until: starts,
                terminal: false,
                swing: None,
            })
        };
        let contacts = [contact(0)?, contact(1)?];
        let lateral = [-facing_dir[1], facing_dir[0], 0.0];
        let standing = contacts[1 - self.first_foot].at.ankle;
        let shift_limit = 0.045 * body_scale;
        let shift =
            (dot(sub(standing, base.place), lateral) * 0.35).clamp(-shift_limit, shift_limit);
        let weight_shift = lateral.map(|x| x * shift);
        let radius = size[0].hypot(size[1]) * 0.5;
        let margin = (size[2] * 0.10).min(0.18 * body_scale.max(1.0));
        let from = add(initial_surface, [0.0, 0.0, margin]);
        let body = Capsule {
            radius,
            height: (size[2] - margin).max(2.0 * radius),
        };
        let share = if shift != 0.0 {
            initial_world
                .sweep_ignoring(body, from, add(from, weight_shift), actor)?
                .map_or(1.0, |hit| hit.share)
        } else {
            0.0
        };
        let weight_shift = weight_shift.map(|x| x * share);
        let idle_lift = initial_ground
            - mesh_to_world_point(
                [
                    self.mesh_middle[0],
                    self.mesh_middle[1],
                    self.shoes[0].idle.floor[0].min(self.shoes[0].idle.floor[1]),
                ],
                base.place,
                base.turn,
                size,
                self.mesh_middle,
                self.mesh_size,
            )[2];
        let walk_clip = base.clips.iter().find(|c| c.clip == self.walk && c.weight > 0.01);
        let (walk_weight, clip_phase, foot_weight, moving_entry) = match walk_clip {
            Some(c) => (c.weight, c.time, 1.0, true),
            None => (0.0, self.first_phase - EDGE_STEP * self.phase_step, 0.0, false),
        };
        Ok(FootstepState {
            version: crate::stored::SOLVER_VERSION,
            actor,
            size,
            entry: base,
            starts,
            step_index: 0,
            next_foot: self.first_foot,
            contacts,
            height: HeightState::new(starts),
            first: None,
            place: base.place,
            feet_direction: facing_dir,
            body_direction: facing_dir,
            speed: 0.0,
            distance: 0.0,
            clip_phase,
            stride,
            cadence,
            peak_speed: self.speed,
            walk_weight,
            foot_weight,
            initial_ground,
            idle_lift,
            weight_shift,
            uneven: false,
            moving_entry,
            closing_pending: false,
            stop_place: None,
            stopped: false,
            turning_in_place: false,
            route_distance: 0.0,
            knobs,
        })
    }

    /// Validates and updates the walk knobs stored on a saved footstep state.
    pub fn set_knobs(&self, state: &mut FootstepState, knobs: WalkKnobs) -> Result<(), Error> {
        self.validate_knobs(knobs)?;
        state.knobs = knobs;
        Ok(())
    }

    /// Validates a direct steering input against this rig's effective limits.
    pub fn validate_input(&self, input: StepInput) -> Result<(), Error> {
        if !input.place.iter().all(|v| v.is_finite())
            || !input.direction.iter().all(|v| v.is_finite())
            || !input.speed.is_finite()
            || !input.stride.is_finite()
            || !input.cadence.is_finite()
        {
            return Err(refused(
                "act.bad_walk",
                "step input values must be finite",
                "pass finite place, direction, speed, stride and cadence",
            ));
        }
        if input.speed < 0.0 {
            return Err(refused(
                "act.bad_walk",
                format!("step speed {:.3} m/s cannot be negative", input.speed),
                "pass a non-negative speed",
            ));
        }
        if input.stride <= 0.0 || input.stride > self.max_stride * 1.0001 {
            return Err(refused(
                "act.bad_walk",
                format!(
                    "stride {:.3} m must be within (0, {:.3}] m for this rig",
                    input.stride,
                    (self.max_stride * 1000.0).floor() / 1000.0
                ),
                "pass a positive stride within leg reach",
            ));
        }
        let cadence_limit = self.max_cadence();
        if input.cadence < MIN_CADENCE {
            return Err(refused(
                "act.bad_walk",
                format!(
                    "cadence {:.3} steps/s is below the minimum {:.3} steps/s",
                    input.cadence, MIN_CADENCE
                ),
                "raise cadence to at least 0.4 steps/s",
            ));
        }
        if input.cadence > cadence_limit * 1.0001 {
            return Err(refused(
                "act.pace_too_fast",
                format!(
                    "cadence {:.3} steps/s exceeds this rig's limit {:.3} steps/s",
                    input.cadence,
                    (cadence_limit * 1000.0).floor() / 1000.0
                ),
                "lower cadence to within this rig's limit",
            ));
        }
        Ok(())
    }

    /// Initializes a saved footstep state from an in-motion `StepPose` with no
    /// jump in clip weights, foot weights, foot targets, or body speed.
    pub fn start_from_pose(
        &self,
        pose: &StepPose,
        velocity: Vec3,
        size: Vec3,
        actor: ObjectId,
        world: &Here<'_>,
        knobs: WalkKnobs,
    ) -> Result<FootstepState, Error> {
        self.validate_knobs(knobs)?;
        let base = pose.base;
        let starts = pose.tick;
        let body_scale = self.body_scale();
        let query_scale = body_scale.max(0.5);
        let initial_surface = add(base.place, [0.0, 0.0, -0.5 * size[2]]);
        let initial_ground = self
            .ground_at(
                world,
                actor,
                initial_surface,
                0.35 * query_scale,
                0.55 * query_scale,
            )?
            .map_or(initial_surface[2], |hit| hit.place[2]);
        let mut facing_dir = horizontal_unit(rotate(base.turn, self.rig.forward));
        if facing_dir == [0.0; 3] {
            facing_dir = horizontal_unit(velocity);
        }
        if facing_dir == [0.0; 3] {
            facing_dir = [1.0, 0.0, 0.0];
        }
        let scale_z = size[2] / self.mesh_size[2];
        let mut contacts_vec = Vec::with_capacity(2);
        let mut ground_gaps = [0.0_f32; 2];
        for side in 0..2 {
            let goal = &pose.goals[side];
            let ankle_z_offset = (self.stand_ankles[side][2]
                - self.shoes[side].idle.floor[0].min(self.shoes[side].idle.floor[1]))
                * scale_z;
            let hit = self
                .ground_at(
                    world,
                    actor,
                    goal.target,
                    0.35 * query_scale,
                    0.75 * query_scale,
                )?
                .ok_or_else(|| {
                    refused(
                        "act.no_ground",
                        format!("no support under moving foot at {:?}", goal.target),
                        "ensure solid ground beneath the actor",
                    )
                })?;
            let sole = [goal.target[0], goal.target[1], hit.place[2]];
            ground_gaps[side] = (goal.target[2] - ankle_z_offset) - hit.place[2];
            let support = world.support_space(hit.thing).ok_or_else(|| {
                refused(
                    "act.no_ground",
                    format!("no support space for {:?}", hit.thing),
                    "ensure solid ground beneath the actor",
                )
            })?;
            let anchor = world_to_mesh_point(
                sole,
                support.middle,
                support.turn,
                support.size,
                [0.0; 3],
                [1.0; 3],
            );
            let turn = goal
                .turn
                .unwrap_or_else(|| turn_after(base.turn, self.shoes[side].idle.turn));
            let plant = Plant {
                ankle: goal.target,
                basis: base.turn,
                sole,
                ground: hit.thing,
                anchor,
                support,
                footprint: [sole; 7],
                chosen_at: starts,
                level: true,
                descends: false,
                override_pose: Some((goal.target, turn)),
            };
            contacts_vec.push(FootStep {
                land: starts,
                lift: starts,
                at: plant,
                clearance: Clearance::default(),
                strength: 1.0,
                roll_until: starts,
                terminal: false,
                swing: None,
            });
        }
        let contacts: [FootStep; 2] = contacts_vec.try_into().unwrap();
        // Pick the airborne foot to continue swinging, or if both are on the ground,
        // the trailing foot behind the body along the motion direction.
        let horiz_vel = [velocity[0], velocity[1], 0.0];
        let speed = length(horiz_vel);
        let travel_dir = if speed > 0.05 {
            horizontal_unit(horiz_vel)
        } else {
            facing_dir
        };
        let next_foot = if (ground_gaps[0] - ground_gaps[1]).abs() > 0.01 * body_scale {
            usize::from(ground_gaps[1] > ground_gaps[0])
        } else {
            let proj0 = dot(sub(contacts[0].at.ankle, base.place), travel_dir);
            let proj1 = dot(sub(contacts[1].at.ankle, base.place), travel_dir);
            usize::from(proj1 < proj0)
        };
        let walk_clip = base.clips.iter().find(|c| c.clip == self.walk);
        let walk_weight = walk_clip.map_or(1.0, |c| c.weight);
        let clip_phase = walk_clip.map_or(self.first_phase, |c| c.time);
        let foot_weight = pose.goals[0].weight.max(pose.goals[1].weight);
        let idle_lift = initial_ground
            - mesh_to_world_point(
                [
                    self.mesh_middle[0],
                    self.mesh_middle[1],
                    self.shoes[0].idle.floor[0].min(self.shoes[0].idle.floor[1]),
                ],
                base.place,
                base.turn,
                size,
                self.mesh_middle,
                self.mesh_size,
            )[2];
        let pace = speed.max(self.speed);
        let stride = knobs
            .stride
            .unwrap_or_else(|| self.preferred_stride(pace));
        let cadence = knobs.cadence.unwrap_or_else(|| {
            (pace / stride.max(1e-4)).clamp(MIN_CADENCE, self.max_cadence())
        });
        let height = HeightState {
            tick: starts,
            forward: 0.0,
            forward_rate: 0.0,
            lateral_carry: [0.0; 2],
            last_tangent: Some(facing_dir),
            vertical: Some((base.place[2], velocity[2], base.place[2] + 0.05 * body_scale)),
            last_place: Some(base.place),
        };
        Ok(FootstepState {
            version: crate::stored::SOLVER_VERSION,
            actor,
            size,
            entry: base,
            starts,
            step_index: 1,
            next_foot,
            contacts,
            height,
            first: Some((starts, starts)),
            place: base.place,
            feet_direction: facing_dir,
            body_direction: facing_dir,
            speed,
            distance: 0.0,
            clip_phase,
            stride,
            cadence,
            peak_speed: pace,
            walk_weight,
            foot_weight,
            initial_ground,
            idle_lift,
            weight_shift: [0.0; 3],
            uneven: false,
            moving_entry: true,
            closing_pending: false,
            stop_place: None,
            stopped: false,
            turning_in_place: false,
            route_distance: 0.0,
            knobs,
        })
    }

    /// Advances one swing directly from a per-step steering input (no route required).
    pub fn step<'solid>(
        &self,
        state: &mut FootstepState,
        input: StepInput,
        snap_contact: impl Fn(Tick) -> Tick,
        mut world: impl FnMut(Tick) -> Result<Here<'solid>, Error>,
    ) -> Result<WalkStep, Error> {
        if state.version != crate::stored::SOLVER_VERSION {
            return Err(refused(
                "act.stale_step",
                "the saved footstep uses a different solver version",
                "start a new walk from the actor's current stance",
            ));
        }
        let mut candidate = state.clone();
        let default_label = |id: ObjectId| format!("support {}", id.0);
        let step = self.plan_single_step(
            &mut candidate,
            input,
            &snap_contact,
            &default_label,
            &mut world,
            true,
        )?;
        if step.swing_speed_ratio() > 1.0 {
            return Err(refused(
                "act.swing_speed",
                "the swing cannot reach its footfall at the clip's swing speed",
                "lower the pace or choose closer support",
            ));
        }
        if step.body_speed_ratio() > 1.0 {
            return Err(refused(
                "act.body_speed",
                "the body would move faster than its pelvis speed limit",
                "lower the pace or smooth the terrain transition",
            ));
        }
        *state = candidate;
        Ok(step)
    }

    /// Re-aims a saved mid-swing checkpoint in place, returning an updated
    /// serializable checkpoint if the swing is still within `reaim_limit`.
    pub fn reaim_checkpoint<'solid>(
        &self,
        checkpoint: &WalkCheckpoint,
        input: StepInput,
        snap_contact: impl Fn(Tick) -> Tick,
        world: impl FnMut(Tick) -> Result<Here<'solid>, Error>,
    ) -> Result<Option<WalkCheckpoint>, Error> {
        let Some((after, active)) = self.reaim_step(
            &checkpoint.before,
            &checkpoint.active,
            checkpoint.at,
            input,
            snap_contact,
            world,
        )?
        else {
            return Ok(None);
        };
        Ok(Some(WalkCheckpoint {
            before: checkpoint.before.clone(),
            active,
            at: checkpoint.at,
            after,
        }))
    }

    /// Re-aims an in-flight swing at `at` if `at` is inside `[lift_off, touchdown)`
    /// and its swing phase is at or before `before.knobs.reaim_limit`.
    /// Returns `Ok(None)` when past `reaim_limit` (the landing is fixed; apply `input`
    /// on the next step), and refuses ticks outside `[lift_off, touchdown)`.
    pub fn reaim_step<'solid>(
        &self,
        before: &FootstepState,
        current: &WalkStep,
        at: Tick,
        input: StepInput,
        snap_contact: impl Fn(Tick) -> Tick,
        mut world: impl FnMut(Tick) -> Result<Here<'solid>, Error>,
    ) -> Result<Option<(FootstepState, WalkStep)>, Error> {
        if before.version != crate::stored::SOLVER_VERSION {
            return Err(refused(
                "act.stale_step",
                "the saved footstep uses a different solver version",
                "start a new walk from the actor's current stance",
            ));
        }
        self.validate_knobs(before.knobs)?;
        self.validate_input(input)?;
        if at < current.lift_off() || at >= current.touchdown() {
            return Err(refused(
                "act.outside_swing",
                format!(
                    "tick {:.4} s is outside the active swing [{:.4} s, {:.4} s)",
                    at.seconds(),
                    current.lift_off().seconds(),
                    current.touchdown().seconds()
                ),
                "re-aim only while the foot is in flight between lift-off and touchdown",
            ));
        }
        let u = current.progress_at(at);
        if u > before.knobs.reaim_limit {
            return Ok(None);
        }
        let foot = current.contact.side;
        let orig_step = &current.contact.step;
        let Some(orig_curve) = orig_step.swing.as_ref() else {
            return Ok(None);
        };
        let clamp_at = at.clamp(before.tick(), orig_step.land);

        // Reproduce exact height state at `clamp_at` from `before` (or from the
        // latest saved splice checkpoint <= `clamp_at`) + `current.segments`.
        let mut prefix_state = before.clone();
        let mut prefix_window = self.footwork_from_state(before);
        prefix_window.legs[foot].1.push(orig_step.clone());
        let mut prefix_segments = Vec::new();
        let mut prefix_heights = Vec::new();
        let mut active_seg = *current.segments.last().unwrap();
        let saved_idx = current
            .prefix_heights
            .iter()
            .rposition(|(t, _)| *t <= clamp_at);
        let start_seg = if let Some(idx) = saved_idx {
            let (saved_tick, saved_h) = current.prefix_heights[idx].clone();
            prefix_state.height = saved_h;
            prefix_heights.extend_from_slice(&current.prefix_heights[..=idx]);
            // Keep all segments before the saved splice intact.
            let seg_idx = current
                .segments
                .iter()
                .position(|s| s.start_tick == saved_tick)
                .unwrap_or(0);
            prefix_segments.extend_from_slice(&current.segments[..seg_idx]);
            seg_idx
        } else {
            0
        };
        for i in start_seg..current.segments.len() {
            let seg = current.segments[i];
            let handoff = current
                .segments
                .get(i + 1)
                .map_or(seg.end_tick, |next| next.start_tick);
            let seg_end = handoff.min(clamp_at);
            if seg_end > prefix_state.tick() || prefix_state.height.vertical.is_none() {
                let _ = prefix_window.height_through(
                    &seg,
                    before.entry,
                    &mut prefix_state.height,
                    seg_end,
                    before.uneven,
                    false,
                );
            }
            prefix_segments.push(seg);
            active_seg = seg;
            if handoff >= clamp_at {
                break;
            }
        }
        let motion_at = active_seg.motion(clamp_at);
        let phase_at = active_seg.phase_at(clamp_at, motion_at);
        let weight_at = active_seg.walk_weight_at(clamp_at, motion_at);
        let height_at_splice = prefix_state.height.clone();

        // Enforce per-step turn limits relative to `before.feet_direction` and `motion_at.direction`.
        let mut steered = self.resolve_steering(before, input);
        steered.start_place = motion_at.place;
        steered.start_body_dir = motion_at.direction;
        steered.start_speed = motion_at.speed;
        let remaining_u = (1.0 - u).max(0.05);
        let capture_swing = self.shoes[foot].swing_share * 2.0;
        let full_swing_s = self.shoes[foot].swing_seconds / steered.cadence_scale;
        let remaining_dist = length(sub(steered.end_place, motion_at.place));
        let remaining_dur = if steered.turning || remaining_dist < 1e-4 {
            f64::from(full_swing_s * remaining_u)
        } else {
            let nominal = self.step_travel_duration(
                remaining_dist,
                steered.start_speed,
                steered.end_speed,
                steered.peak_speed,
            );
            nominal.max(f64::from(full_swing_s * remaining_u * 0.75))
        };
        let new_land = snap_contact(clamp_at + Tick::from_seconds(remaining_dur))
            .max(snap_contact(clamp_at + ROW_STEP));
        let landing_world = world(new_land)?;
        if let Some(fault) = check_plant_support(
            &landing_world,
            before.actor,
            &before.contacts[1 - foot].at,
            new_land,
            |id| format!("support {}", id.0),
        )? {
            return Err(fault);
        }
        let previous_step = &before.contacts[foot];
        let standing_z = before.contacts[1 - foot].at.sole[2];
        let reach_share = if steered.terminal || steered.turning {
            0.0
        } else if before.step_index == 0 && !before.moving_entry {
            0.50
        } else {
            1.0
        };
        let mut new_at = self.plant_at(
            foot,
            steered.plant_place,
            steered.next_feet_dir,
            before.entry.turn,
            new_land,
            before.size,
            before.actor,
            steered.stride,
            before.initial_ground,
            &landing_world,
            false,
            reach_share,
            Some(standing_z.max(previous_step.at.sole[2])),
        )?;
        if (steered.turning || steered.near_turn) && !new_at.descends {
            new_at.level = true;
        }
        let shoe = &self.shoes[foot];
        let ratio: Vec3 = std::array::from_fn(|axis| before.size[axis] / self.mesh_size[axis]);
        let (start_ankle, start_turn, start_basis) = orig_curve.at_tick(
            shoe,
            orig_step.lift,
            orig_step.land,
            clamp_at,
            orig_step.clearance,
        );
        let new_into = landing_contact(shoe, ratio, &new_at, steered.terminal);
        let mut curve = orig_curve.clone();
        let mut splice = SwingSplice {
            from_tick: clamp_at,
            to_tick: new_land,
            prev_to_tick: orig_step.land,
            from_u: u,
            start_ankle,
            start_turn,
            start_basis,
            end_ankle: new_into.0,
            end_turn: new_into.1,
            end_basis: new_at.basis,
            extra_clearance: Clearance::default(),
        };
        splice.extra_clearance = self.solve_splice_clearance(
            foot,
            before.size,
            before.actor,
            before.initial_ground,
            before.knobs.toe_clearance,
            &curve,
            &splice,
            &previous_step.at,
            &new_at,
            steered.next_body_dir,
            &landing_world,
        )?;
        curve.push_splice(splice);

        let speed_ratio = self.measure_splice_swing_speed(
            foot,
            &curve,
            &splice,
            capture_swing,
            steered.cadence_scale,
            steered.swing_stride_scale,
        );
        if speed_ratio > 1.0 {
            return Err(refused(
                "act.swing_speed",
                "the re-aimed swing cannot reach its footfall at the clip's swing speed",
                "choose a closer target or wait for touchdown",
            ));
        }
        let stance =
            (2.0 - capture_swing) * steered.stride / steered.peak_speed.max(0.01);
        let new_foot_step = FootStep {
            land: new_land,
            lift: orig_step.lift,
            at: new_at,
            clearance: orig_step.clearance,
            strength: (steered.end_speed.max(steered.start_speed) / self.speed).clamp(0.12, 1.0),
            roll_until: new_land + Tick::from_seconds(f64::from(stance)),
            terminal: steered.terminal,
            swing: Some(curve),
        };

        let delta_phase = if steered.closing {
            0.0
        } else if steered.turning {
            self.phase_step * remaining_u
        } else {
            (remaining_dist / steered.stride.max(1e-4)).clamp(0.2, 1.35) * self.phase_step
        };
        let end_phase = phase_at + delta_phase;
        let end_walk_weight = if steered.closing {
            0.0
        } else if steered.stop {
            0.25
        } else if steered.turning {
            0.45
        } else {
            1.0
        };
        let post_segment = StepSegment::new(
            clamp_at,
            clamp_at,
            new_land,
            motion_at.place,
            steered.end_place,
            motion_at.direction,
            steered.next_body_dir,
            motion_at.speed,
            steered.end_speed,
            steered.peak_speed,
            motion_at.distance,
            phase_at,
            end_phase,
            weight_at,
            end_walk_weight,
            steered.stride,
            steered.turning,
            steered.near_turn,
            steered.stop,
            true,
        );

        let mut new_state = prefix_state;
        new_state.knobs = before.knobs;
        new_state.contacts[foot] = new_foot_step.clone();
        new_state.step_index = before.step_index + 1;
        new_state.next_foot = 1 - foot;
        if before.first.is_none() {
            new_state.first = Some((new_foot_step.lift, new_foot_step.land));
        }
        let body_scale = self.body_scale();
        new_state.uneven |= (new_foot_step.at.sole[2] - before.initial_ground).abs()
            > 0.01 * body_scale.min(1.0);
        new_state.place = steered.end_place;
        new_state.feet_direction = steered.next_feet_dir;
        new_state.body_direction = steered.next_body_dir;
        new_state.speed = steered.end_speed;
        new_state.distance = motion_at.distance + remaining_dist;
        new_state.clip_phase = end_phase;
        new_state.stride = steered.stride;
        new_state.cadence = steered.cadence;
        new_state.peak_speed = steered.peak_speed;
        new_state.walk_weight = end_walk_weight;
        new_state.foot_weight = 1.0;
        new_state.turning_in_place = steered.turning;
        if steered.closing {
            new_state.closing_pending = false;
            new_state.stop_place = None;
            new_state.stopped = true;
        } else if steered.stop {
            new_state.closing_pending = true;
            new_state.stop_place = steered.stop_target;
            new_state.stopped = false;
        } else {
            new_state.closing_pending = false;
            new_state.stop_place = None;
            new_state.stopped = false;
        }

        let mut post_window = self.footwork_from_state(before);
        if let Some((fl, fnl)) = new_state.first {
            post_window.first_lift = fl;
            post_window.first_land = fnl;
        }
        post_window.legs[foot].1.push(new_foot_step.clone());
        let (suffix_poses, body_speed_ratio) = post_window.height_through(
            &post_segment,
            before.entry,
            &mut new_state.height,
            new_land,
            new_state.uneven,
            true,
        );
        if body_speed_ratio > 1.0 {
            return Err(refused(
                "act.body_speed",
                "the re-aimed body motion exceeds its pelvis speed limit",
                "choose a closer target or lower pace",
            ));
        }

        let mut poses: Vec<StepPose> = current
            .poses
            .iter()
            .filter(|pose| pose.tick <= clamp_at)
            .cloned()
            .collect();
        poses.extend(suffix_poses);

        let mut height = prefix_window.height;
        height.extend(post_window.height);

        prefix_segments.push(post_segment);
        prefix_heights.retain(|(t, _)| *t < clamp_at);
        prefix_heights.push((clamp_at, height_at_splice));

        Ok(Some((
            new_state,
            WalkStep {
                contact: PlannedContact {
                    step: new_foot_step,
                    side: foot,
                    speed_ratio,
                    body_speed_ratio,
                },
                segments: prefix_segments,
                prefix_heights,
                reaim_limit: before.knobs.reaim_limit,
                height,
                poses,
            },
        )))
    }

    /// Finishes the standing release after stopping.
    pub fn finish(&self, state: &mut FootstepState) -> Vec<StepPose> {
        if state.version != crate::stored::SOLVER_VERSION {
            return Vec::new();
        }
        self.settle_state(state, true).2
    }

    /// Prepares a film route adapter and initializes the saved stance from the current world.
    pub fn prepare_steps<'a>(
        &'a self,
        walk: &'a Walk,
        starts: Tick,
        base: Base,
        size: Vec3,
        actor: ObjectId,
        initial_world: &Here<'_>,
    ) -> Result<(StepPlan<'a>, FootstepState), Error> {
        self.prepare_steps_with_knobs(
            walk,
            starts,
            base,
            size,
            actor,
            initial_world,
            WalkKnobs::default(),
        )
    }

    /// Prepares a film route adapter with explicit walk knobs.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_steps_with_knobs<'a>(
        &'a self,
        walk: &'a Walk,
        starts: Tick,
        base: Base,
        size: Vec3,
        actor: ObjectId,
        initial_world: &Here<'_>,
        knobs: WalkKnobs,
    ) -> Result<(StepPlan<'a>, FootstepState), Error> {
        knobs.check()?;
        let ends = walk.ends();
        let row_count = (ends - starts).0.div_euclid(ROW_STEP.0) as usize;
        if row_count > crate::rows::MAX_BYTES / 128 {
            return Err(refused(
                "perform.too_large",
                "the walk alone exceeds the performance limit",
                "shorten the film or split the walk",
            ));
        }
        let distance = walk.total_distance();
        let pace = walk.peak_speed();
        let pace_limit = self.fastest_pace_for(distance);
        if pace > pace_limit * 1.0001 {
            return Err(refused(
                "act.pace_too_fast",
                format!(
                    "the walk requests {pace:.3} m/s; this leg reach and cadence allow at most {:.3} m/s",
                    (pace_limit * 1000.0).floor() / 1000.0
                ),
                "lower the requested pace",
            ));
        }
        let (stride, cadence) = self.stride_and_cadence_with_knobs(pace, distance, knobs)?;
        let est_steps = (distance / stride.max(1e-4)).ceil() as usize;
        if est_steps > 14_400 {
            return Err(refused(
                "act.too_long",
                "the walk needs more than 14,400 footfalls",
                "split the walk",
            ));
        }
        let mut state =
            self.start_standing_with_knobs(starts, base, size, actor, initial_world, knobs)?;
        state.stride = stride;
        state.cadence = cadence;
        state.peak_speed = pace.max(self.speed);
        let plan = StepPlan {
            profile: self,
            path: walk,
            pace,
        };
        Ok((plan, state))
    }

    /// Prepares a film route adapter starting smoothly from an in-motion `StepPose`
    /// while preserving explicit walk knobs.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_steps_from_pose<'a>(
        &'a self,
        walk: &'a Walk,
        pose: &StepPose,
        velocity: Vec3,
        size: Vec3,
        actor: ObjectId,
        world: &Here<'_>,
        knobs: WalkKnobs,
    ) -> Result<(StepPlan<'a>, FootstepState), Error> {
        let distance = walk.total_distance();
        let pace = walk.peak_speed().max(length([velocity[0], velocity[1], 0.0]));
        let pace_limit = self.fastest_pace_for(distance);
        if pace > pace_limit * 1.0001 {
            return Err(refused(
                "act.pace_too_fast",
                format!(
                    "the walk requests {pace:.3} m/s; this leg reach and cadence allow at most {:.3} m/s",
                    (pace_limit * 1000.0).floor() / 1000.0
                ),
                "lower the requested pace",
            ));
        }
        let (stride, cadence) = self.stride_and_cadence_with_knobs(pace, distance, knobs)?;
        let mut state = self.start_from_pose(pose, velocity, size, actor, world, knobs)?;
        state.stride = stride;
        state.cadence = cadence;
        state.peak_speed = pace.max(self.speed);
        let plan = StepPlan {
            profile: self,
            path: walk,
            pace,
        };
        Ok((plan, state))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan<'solid>(
        &self,
        walk: &Walk,
        starts: Tick,
        base: Base,
        size: Vec3,
        actor: ObjectId,
        knobs: WalkKnobs,
        snap_contact: impl Fn(Tick) -> Tick,
        label: impl Fn(ObjectId) -> String,
        mut world: impl FnMut(Tick) -> Result<Here<'solid>, Error>,
    ) -> Result<Footwork, Error> {
        let initial_world = world(starts)?;
        let (plan, mut state) =
            self.prepare_steps_with_knobs(walk, starts, base, size, actor, &initial_world, knobs)?;
        let mut footwork = self.footwork_from_state(&state);
        while let Some(step) = plan.advance(&mut state, &snap_contact, &label, &mut world, false)? {
            if state.step_index == 1 {
                (footwork.first_lift, footwork.first_land) = state.first.unwrap();
            }
            footwork.speed_ratio = footwork.speed_ratio.max(step.contact.speed_ratio);
            footwork.body_speed_ratio = footwork
                .body_speed_ratio
                .max(step.contact.body_speed_ratio);
            footwork.legs[step.contact.side].1.push(step.contact.step);
            footwork.segments.extend(step.segments);
            footwork.height.extend(step.height);
        }
        let (tail, tail_seg, _, tail_body_ratio) = self.settle_state(&mut state, false);
        footwork.body_speed_ratio = footwork.body_speed_ratio.max(tail_body_ratio);
        footwork.segments.push(tail_seg);
        footwork.height.extend(tail.height);
        Ok(footwork)
    }

    fn footwork_from_state(&self, state: &FootstepState) -> Footwork {
        let (first_lift, first_land) = state.first.unwrap_or((state.starts, state.starts));
        let [left, right] = state.contacts.clone();
        let recent = |step| {
            let mut steps = Vec::with_capacity(2);
            steps.push(step);
            steps
        };
        Footwork {
            stand: self.stand,
            walk: self.walk,
            forward: self.rig.forward,
            starts: state.starts,
            first_lift,
            first_land,
            weight_shift: state.weight_shift,
            initial_ground: state.initial_ground,
            initial_place_z: state.entry.place[2],
            idle_lift: state.idle_lift,
            stance_lift: self.stance_lift,
            leg_length: self.leg_length,
            size_ratio: std::array::from_fn(|i| state.size[i] / self.mesh_size[i]),
            mesh_middle: self.mesh_middle,
            foot_weight_floor: state.foot_weight,
            moving_entry: state.moving_entry,
            crouch: state.knobs.crouch,
            pelvis: self.pelvis.clone(),
            shoes: self.shoes.clone(),
            segments: Vec::new(),
            height: Vec::new(),
            speed_ratio: 1.0,
            body_speed_ratio: 1.0,
            legs: [
                (self.limbs[0].clone(), recent(left)),
                (self.limbs[1].clone(), recent(right)),
            ],
        }
    }

    fn settle_state(
        &self,
        state: &mut FootstepState,
        poses: bool,
    ) -> (Footwork, StepSegment, Vec<StepPose>, f32) {
        let mut window = self.footwork_from_state(state);
        let start = state.tick();
        let ends = window.ends().max(start) + Tick::from_seconds(0.30);
        let seg = StepSegment::settling(
            start,
            ends,
            state.place,
            state.body_direction,
            state.peak_speed,
            state.distance,
            state.clip_phase,
            state.walk_weight,
            state.stride,
            state.moving_entry,
        );
        let (poses, body_speed_ratio) = window.height_through(
            &seg,
            state.entry,
            &mut state.height,
            ends,
            state.uneven,
            poses,
        );
        state.walk_weight = 0.0;
        (window, seg, poses, body_speed_ratio)
    }

    fn ground_at(
        &self,
        here: &Here<'_>,
        actor: ObjectId,
        place: Vec3,
        rise: f32,
        drop: f32,
    ) -> Result<Option<Touch>, Error> {
        here.ground_below(add(place, [0.0, 0.0, rise]), rise + drop, actor)
    }

    #[allow(clippy::too_many_arguments)]
    fn plant_at(
        &self,
        foot: usize,
        body_place: Vec3,
        feet_direction: Vec3,
        fallback_turn: Turn,
        chosen_at: Tick,
        size: Vec3,
        actor: ObjectId,
        step_m: f32,
        initial_ground: f32,
        here: &Here<'_>,
        initial: bool,
        reach_share: f32,
        drop_from: Option<f32>,
    ) -> Result<Plant, Error> {
        let ground = |place, rise, drop| self.ground_at(here, actor, place, rise, drop);
        let missed = |place| {
            refused(
                "act.no_ground",
                format!("no support for a foot at {place:?}"),
                "add a solid floor or a reachable waypoint",
            )
        };
        let scale_z = size[2] / self.mesh_size[2];
        let turn = if initial {
            fallback_turn
        } else {
            heading(self.rig.forward, feet_direction, fallback_turn)
        };
        let ankle = self.stand_ankles[foot];
        let sole_z = self.shoes[foot].idle.floor[0].min(self.shoes[foot].idle.floor[1]);
        let shoe = self.shoes[foot].idle;
        // Place the material heel marker. The contact solve adds the
        // ankle's offset from that marker when the shoe rolls.
        let stride = sub(self.shoes[foot].stance[0].heel, shoe.heel);
        let fore = dot(stride, self.rig.forward);
        let lateral = sub(stride, self.rig.forward.map(|axis| axis * fore));
        let scaled_stride = add(
            lateral,
            self.rig
                .forward
                .map(|axis| axis * fore * step_m / self.step_m),
        );
        let floor_position = add(
            [ankle[0], ankle[1], sole_z],
            [
                scaled_stride[0] * reach_share,
                scaled_stride[1] * reach_share,
                0.0,
            ],
        );
        let flat = mesh_to_world_point(
            floor_position,
            body_place,
            turn,
            size,
            self.mesh_middle,
            self.mesh_size,
        );
        let travel = rotate(turn, self.rig.forward);
        let world_patch = |local: Vec3| {
            mesh_to_world_point(
                add(
                    local,
                    [
                        scaled_stride[0] * reach_share,
                        scaled_stride[1] * reach_share,
                        0.0,
                    ],
                ),
                body_place,
                turn,
                size,
                self.mesh_middle,
                self.mesh_size,
            )
        };
        let body_scale = self.body_scale();
        let query_scale = body_scale.max(0.5);
        let heel = world_patch(shoe.heel);
        let ball = world_patch(shoe.ball);
        let mut landing = None;
        let reach = 0.12 * step_m;
        let sideways_step = 0.035 * body_scale;
        let drop_threshold = 0.025 * body_scale;
        let nominal = ground(
            [flat[0], flat[1], flat[2].max(initial_ground)],
            0.30 * query_scale,
            0.45 * query_scale,
        )?;
        let descending = drop_from
            .zip(nominal.as_ref())
            .is_some_and(|(from, hit)| from - hit.place[2] > drop_threshold);
        let offsets: &[(f32, f32)] = if initial {
            &[(0.0, 0.0)]
        } else if descending && reach_share > 0.0 {
            &[
                (-reach, 0.0),
                (0.0, 0.0),
                (-reach, sideways_step),
                (-reach, -sideways_step),
                (0.0, sideways_step),
                (0.0, -sideways_step),
                (reach, 0.0),
                (reach, sideways_step),
                (reach, -sideways_step),
            ]
        } else {
            &[
                (0.0, 0.0),
                (reach, 0.0),
                (-reach, 0.0),
                (0.0, sideways_step),
                (0.0, -sideways_step),
                (reach, sideways_step),
                (reach, -sideways_step),
                (-reach, sideways_step),
                (-reach, -sideways_step),
            ]
        };
        for &(offset, sideways) in offsets {
            let position = |point: Vec3| {
                [
                    point[0] + travel[0] * offset - travel[1] * sideways,
                    point[1] + travel[1] * offset + travel[0] * sideways,
                    flat[2].max(initial_ground),
                ]
            };
            let centre = ground(position(flat), 0.30 * query_scale, 0.45 * query_scale)?;
            const MIN_UP: f32 = std::f32::consts::FRAC_1_SQRT_2;
            const PLANE_TOLERANCE: f32 = 0.008;
            let on_plane = |a: &rendom_solid::Touch, b: &rendom_solid::Touch| {
                a.thing == b.thing
                    && a.up[2] >= MIN_UP
                    && b.up[2] >= MIN_UP
                    && dot(a.up, b.up) > 0.96
                    && dot(a.up, sub(a.place, b.place)).abs() <= PLANE_TOLERANCE
            };
            let mut same = centre.as_ref().is_some_and(|hit| hit.up[2] >= MIN_UP);
            let mut high = centre.clone();
            let quad = self.shoes[foot].sole_outline.map(world_patch);
            let interior = sole_samples(quad);
            let footprint = [quad[0], quad[1], quad[2], quad[3], heel, ball, flat].map(position);
            let mut samples = Vec::with_capacity(35);
            for patch in [heel, ball].into_iter().chain(interior) {
                let hit = ground(position(patch), 0.30 * query_scale, 0.45 * query_scale)?;
                same &= centre
                    .as_ref()
                    .zip(hit.as_ref())
                    .is_some_and(|(centre, hit)| on_plane(centre, hit));
                if let Some(hit) = &hit
                    && high.as_ref().is_none_or(|old| hit.place[2] > old.place[2])
                {
                    high = Some(hit.clone());
                }
                samples.push(hit);
            }
            let Some(mut high) = high else {
                continue;
            };
            let xy = position(flat);
            let matches = if same {
                samples.len()
            } else {
                // A point or a strip beneath the shoe cannot carry a level footprint.
                // Prove area with three corners of a sampled sole cell.
                let bears = |x: usize, y: usize| {
                    samples[2 + x * 7 + y].as_ref().is_some_and(|hit| {
                        on_plane(&high, hit) && high.place[2] - hit.place[2] <= PLANE_TOLERANCE
                    })
                };
                let area = (0..4).any(|x| {
                    (0..6).any(|y| {
                        [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)]
                            .into_iter()
                            .filter(|&(x, y)| bears(x, y))
                            .count()
                            >= 3
                    })
                });
                if !area {
                    continue;
                }
                (0..5)
                    .map(|x| (0..7).filter(|&y| bears(x, y)).count())
                    .sum()
            };
            if same {
                let z = high.place[2]
                    - (high.up[0] * (xy[0] - high.place[0]) + high.up[1] * (xy[1] - high.place[1]))
                        / high.up[2];
                high.place = [xy[0], xy[1], z];
            } else {
                // When a shoe straddles supports, keep it level at the highest one.
                high.up = [0.0, 0.0, 1.0];
            }
            if same {
                if !descending
                    || drop_from.is_some_and(|from| from - high.place[2] > drop_threshold)
                {
                    landing = Some((matches, xy, high, false, footprint));
                    break;
                }
                if landing.as_ref().is_none_or(|(_, _, _, level, _)| *level) {
                    landing = Some((matches, xy, high, false, footprint));
                }
            } else if landing
                .as_ref()
                .is_none_or(|(best, _, _, level, _)| *level && matches > *best)
            {
                landing = Some((matches, xy, high, true, footprint));
            }
        }
        let (_, flat, hit, level, footprint) = landing.ok_or_else(|| missed(flat))?;
        let footprint = footprint.map(|[x, y, _]| {
            let z = hit.place[2]
                - (hit.up[0] * (x - hit.place[0]) + hit.up[1] * (y - hit.place[1])) / hit.up[2];
            [x, y, z]
        });
        let axis = cross([0.0, 0.0, 1.0], hit.up);
        let slope = if dot(axis, axis) > 1e-10 {
            turn_around(normalize(axis), hit.up[2].clamp(0.0, 1.0).acos())
        } else {
            rendom_core::math::UPRIGHT
        };
        let lift = rotate(slope, [0.0, 0.0, (ankle[2] - sole_z) * scale_z]);
        let support = here.support_space(hit.thing).ok_or_else(|| missed(flat))?;
        let anchor = world_to_mesh_point(
            hit.place,
            support.middle,
            support.turn,
            support.size,
            [0.0; 3],
            [1.0; 3],
        );
        Ok(Plant {
            ankle: add([flat[0], flat[1], hit.place[2]], lift),
            basis: turn_after(slope, turn),
            sole: hit.place,
            ground: hit.thing,
            anchor,
            support,
            footprint,
            chosen_at,
            level,
            descends: !level && drop_from.is_some_and(|from| from - hit.place[2] > drop_threshold),
            override_pose: None,
        })
    }

    fn resolve_steering(&self, state: &FootstepState, input: StepInput) -> ResolvedSteering {
        let stride = input.stride;
        let cadence = input.cadence;
        let cadence_scale = (cadence * self.phase_step).max(1.0);
        let swing_stride_scale = (stride / self.captured_stride()).max(1.0);
        let start_place = state.place;
        let start_body_dir = state.body_direction;
        let start_speed = state.speed;
        let closing = input.stop && state.closing_pending;

        let raw_disp = sub(input.place, start_place);
        let raw_dist = length(raw_disp);
        let mut desired_dir = horizontal_unit(input.direction);
        if desired_dir == [0.0; 3] && raw_dist > 1e-4 {
            desired_dir = horizontal_unit(raw_disp);
        }
        if desired_dir == [0.0; 3] {
            desired_dir = start_body_dir;
        }

        let (max_foot_turn, turn_enter, turn_exit) = turn_thresholds(state.knobs.turn_rate);
        let max_body_lead = state.knobs.body_lead.to_radians();
        let delta_from_feet = signed_yaw_delta(state.feet_direction, desired_dir);
        let sharp_turn = !closing
            && (delta_from_feet.abs() > turn_enter
                || (state.turning_in_place && delta_from_feet.abs() > turn_exit)
                || (raw_dist <= 1e-4 && delta_from_feet.abs() > 0.03 && !input.stop));

        let (turning, end_place, plant_place, stop_target, end_speed, stop) = if closing {
            let target = state.stop_place.unwrap_or(input.place);
            (false, target, target, Some(target), 0.0, true)
        } else if sharp_turn {
            if start_speed > 0.15 {
                // Brake smoothly along current travel before pivoting in place.
                let brake_dist = (start_speed * start_speed
                    / (2.0 * (state.peak_speed.max(0.2) / ACCEL_SECONDS as f32)))
                    .min(0.5 * stride)
                    .min(raw_dist.max(0.0));
                let brake_place = add(start_place, state.feet_direction.map(|x| x * brake_dist));
                (false, brake_place, brake_place, None, 0.0, false)
            } else {
                (true, start_place, start_place, None, 0.0, false)
            }
        } else if input.stop {
            // Plant the lead foot at the stop destination while gliding the body
            // to a half-stride behind it; the closing step glides the rest of the way.
            let stop_at = input.place;
            let trail = (0.5 * stride).min(0.5 * raw_dist);
            let dir = if raw_dist > 1e-5 {
                raw_disp.map(|x| x / raw_dist)
            } else {
                desired_dir
            };
            let body_end = sub(stop_at, dir.map(|x| x * trail));
            let cruise = (stride * cadence).max(start_speed).max(0.05);
            let accel = cruise / ACCEL_SECONDS as f32;
            let glide_speed = (2.0 * accel * trail).sqrt().min(cruise);
            (false, body_end, stop_at, Some(stop_at), glide_speed, true)
        } else {
            (
                false,
                input.place,
                input.place,
                None,
                input.speed.max(0.0),
                false,
            )
        };

        // Clamp foot rotation per step to `turn_rate` and keep body facing within `body_lead` of the feet.
        let foot_turn = delta_from_feet.clamp(-max_foot_turn, max_foot_turn);
        let next_feet_dir = rotate_horizontal(state.feet_direction, foot_turn);
        let lead_wanted =
            signed_yaw_delta(next_feet_dir, desired_dir).clamp(-max_body_lead, max_body_lead);
        let target_body_dir = rotate_horizontal(next_feet_dir, lead_wanted);
        let max_body_turn = MAX_BODY_TURN_PER_STEP.max(max_foot_turn);
        let body_delta = signed_yaw_delta(start_body_dir, target_body_dir)
            .clamp(-max_body_turn, max_body_turn);
        let mut next_body_dir = rotate_horizontal(start_body_dir, body_delta);
        let actual_lead = signed_yaw_delta(next_feet_dir, next_body_dir);
        if actual_lead.abs() > max_body_lead {
            next_body_dir = rotate_horizontal(
                next_feet_dir,
                actual_lead.clamp(-max_body_lead, max_body_lead),
            );
        }

        let peak_speed = (stride * cadence)
            .max(start_speed)
            .max(end_speed)
            .max(state.peak_speed * 0.25)
            .max(0.05);
        let near_turn = turning || delta_from_feet.abs() > 0.25;
        let terminal = closing || stop;
        ResolvedSteering {
            start_place,
            end_place,
            plant_place,
            stop_target,
            start_body_dir,
            next_feet_dir,
            next_body_dir,
            start_speed,
            end_speed,
            peak_speed,
            stride,
            cadence,
            cadence_scale,
            swing_stride_scale,
            turning,
            near_turn,
            closing,
            terminal,
            stop,
        }
    }

    fn step_travel_duration(&self, distance: f32, start_speed: f32, end_speed: f32, peak: f32) -> f64 {
        let d = f64::from(distance);
        let v0 = f64::from(start_speed.max(0.0));
        let v1 = f64::from(end_speed.max(0.0));
        let vp = f64::from(peak.max(start_speed).max(end_speed).max(0.05));
        let a = vp / ACCEL_SECONDS;
        let p = vp.min((a * d + 0.5 * (v0 * v0 + v1 * v1)).sqrt());
        if p <= 1e-6 {
            return 0.25;
        }
        let ramp = (p - v0).max(0.0) / a;
        let brake = (p - v1).max(0.0) / a;
        let cruise = (d - 0.5 * (p + v0) * ramp - 0.5 * (p + v1) * brake).max(0.0) / p;
        ramp + cruise + brake
    }

    fn step_timing(
        &self,
        state: &FootstepState,
        steered: &ResolvedSteering,
        snap_contact: &impl Fn(Tick) -> Tick,
    ) -> StepTiming {
        let foot = state.next_foot;
        let capture_swing = self.shoes[foot].swing_share * 2.0;
        let swing_seconds = self.shoes[foot].swing_seconds / steered.cadence_scale;
        let step_dist = length(sub(steered.end_place, steered.start_place));
        let first_standing = state.step_index == 0 && !state.moving_entry;
        let move_start = if first_standing {
            state.starts + Tick::from_seconds(WEIGHT_SHIFT_SECONDS)
        } else {
            state.tick()
        };
        let min_step_time = f64::from(swing_seconds / capture_swing.max(1.0));
        let body_yaw = signed_yaw_delta(steered.start_body_dir, steered.next_body_dir).abs();
        let min_yaw_time = f64::from(body_yaw) * 1.5 / 1.75;
        let duration = if steered.closing {
            let travel_t = if step_dist > 1e-4 {
                self.step_travel_duration(
                    step_dist,
                    steered.start_speed,
                    0.0,
                    steered.peak_speed,
                )
            } else {
                0.0
            };
            travel_t.max(f64::from(swing_seconds)).max(min_yaw_time)
        } else if steered.turning || step_dist <= 1e-4 {
            let turn_dur = (1.0 / f64::from(steered.cadence))
                .max(f64::from(swing_seconds) * 1.05)
                .max(min_yaw_time);
            turn_dur.max(0.28)
        } else {
            let travel_t = self.step_travel_duration(
                step_dist,
                steered.start_speed,
                steered.end_speed,
                steered.peak_speed,
            );
            if first_standing {
                travel_t.max(min_step_time * 0.55).max(min_yaw_time)
            } else {
                travel_t.max(min_step_time * 0.85).max(min_yaw_time)
            }
        };
        let mut land = snap_contact(move_start + Tick::from_seconds(duration));
        let capture_lift = land - Tick::from_seconds(f64::from(swing_seconds));
        let regular_lift =
            land - Tick::from_seconds(duration * f64::from(capture_swing.min(1.0)));
        let mut lift = if steered.closing {
            let ready = state.contacts[1 - foot].land.max(capture_lift);
            land = snap_contact(ready + Tick::from_seconds(duration));
            ready
        } else if first_standing {
            let shift_complete = state.starts + Tick::from_seconds(WEIGHT_SHIFT_SECONDS);
            capture_lift.max(shift_complete.min(land - ROW_STEP))
        } else if state.moving_entry && state.step_index == 1 {
            state.tick()
        } else if state.step_index < 2 || steered.stop {
            regular_lift
                .min(capture_lift)
                .max(state.contacts[1 - foot].land)
        } else {
            regular_lift.max(state.contacts[foot].land)
        };
        lift = lift.max(state.contacts[1 - foot].land);
        let floor_swing = if first_standing {
            min_step_time * 0.55
        } else if steered.turning {
            f64::from(swing_seconds)
        } else {
            min_step_time * 0.80
        };
        land = land.max(snap_contact(lift + Tick::from_seconds(floor_swing).max(ROW_STEP)));
        StepTiming {
            foot,
            capture_swing,
            move_start,
            lift,
            land,
            terminal: steered.terminal,
        }
    }

    fn select_plant(
        &self,
        state: &FootstepState,
        steered: &ResolvedSteering,
        timing: &mut StepTiming,
        landing_world: &Here<'_>,
    ) -> Result<Plant, Error> {
        let foot = timing.foot;
        let previous_sole = state.contacts[foot].at.sole[2];
        let standing_z = state.contacts[1 - foot].at.sole[2];
        let reach_share = if steered.terminal || steered.turning || steered.end_speed <= 0.01 {
            0.0
        } else if (state.step_index == 0 || state.turning_in_place) && !state.moving_entry {
            0.50
        } else {
            1.0
        };
        let mut at = self.plant_at(
            foot,
            steered.plant_place,
            steered.next_feet_dir,
            state.entry.turn,
            timing.land,
            state.size,
            state.actor,
            steered.stride,
            state.initial_ground,
            landing_world,
            false,
            reach_share,
            Some(standing_z.max(previous_sole)),
        )?;
        if (steered.turning || steered.near_turn || steered.end_speed <= 0.01) && !at.descends {
            // Turning in place or pausing at a corner transfers weight across a full planted sole.
            // The heel-to-ball roll is for travelling over a planted shoe.
            at.level = true;
        }
        if at.descends && state.step_index > 0 {
            let standing = state.contacts[1 - foot].land + ROW_STEP;
            let release = (timing.lift - Tick::from_seconds(0.10)).max(standing);
            timing.lift = release.min(timing.lift);
        }
        Ok(at)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_swing_curve(
        &self,
        foot: usize,
        size: Vec3,
        previous_step: &FootStep,
        at: &Plant,
        lift: Tick,
        terminal: bool,
        capture_swing: f32,
        swing_stride_scale: f32,
    ) -> (SwingCurve, (Vec3, Turn)) {
        let shoe = &self.shoes[foot];
        let ratio: Vec3 = std::array::from_fn(|axis| size[axis] / self.mesh_size[axis]);
        let from = stance_contact(shoe, ratio, previous_step, lift);
        let into = landing_contact(shoe, ratio, at, terminal);
        let mut curve = SwingCurve::new(
            shoe,
            from,
            into,
            TurnBlend::new(previous_step.at.basis, at.basis),
            ratio,
        );
        let forward_span = dot(sub(into.0, from.0), rotate(curve.basis, self.rig.forward));
        if swing_stride_scale > 1.0 && capture_swing > 1.0 && forward_span > 0.35 * self.step_m {
            curve.fit_forward(self.rig.forward, into.0);
        }
        (curve, from)
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_clearance(
        &self,
        foot: usize,
        size: Vec3,
        actor: ObjectId,
        initial_ground: f32,
        toe_clearance: f32,
        curve: &SwingCurve,
        previous: &Plant,
        at: &Plant,
        direction: Vec3,
        standing_z: f32,
        landing_world: &Here<'_>,
    ) -> Result<Clearance, Error> {
        let shoe = &self.shoes[foot];
        let ratio: Vec3 = std::array::from_fn(|axis| size[axis] / self.mesh_size[axis]);
        let body_scale = self.body_scale();
        let scaled_foot =
            std::array::from_fn(|i| (shoe.idle.ball[i] - shoe.idle.heel[i]) * ratio[i]);
        let foot_length = dot(self.rig.forward, scaled_foot).abs();
        let radius = (size[2] * 0.020).clamp(0.025 * body_scale, 0.055 * body_scale);
        let shoe_cap = Capsule {
            radius,
            height: 2.0 * radius,
        };
        let sole_offset = (at.ankle[2] - at.sole[2]).max(0.0);
        let toe = |u, raise| {
            let ankle = curve.ankle(shoe, u, raise);
            add(
                ankle,
                [
                    direction[0] * foot_length * 0.6,
                    direction[1] * foot_length * 0.6,
                    -sole_offset + 0.012 * body_scale,
                ],
            )
        };
        let mut clearance = Clearance {
            soft_departure: at.descends,
            lip: if at.descends {
                (0.19 * (standing_z.max(previous.sole[2]) - at.sole[2])).min(0.024 * body_scale)
            } else {
                0.0
            },
            ..Clearance::default()
        };
        let query_scale = body_scale.max(0.5);
        let margin = toe_clearance * body_scale.min(1.0);
        for segment in 1..16 {
            let u = segment as f32 / 16.0;
            let at = toe(u, Clearance::default());
            if let Some(hit) = self.ground_at(
                landing_world,
                actor,
                at,
                0.26 * query_scale,
                0.06 * query_scale,
            )? {
                let needed = (hit.place[2] + margin - at[2]).max(0.0) / lift_shape(u).max(0.18);
                clearance.arc = clearance.arc.max(needed);
            }
        }
        // The heel can still be over a tread after the toe clears it.
        // Check the skinned underside and rim along the captured swing.
        let lower = initial_ground.min(previous.sole[2]).min(at.sole[2]);
        let forward = [direction[0], direction[1], 0.0];
        let raised: Vec<_> = landing_world
            .bounds_above(lower + 0.01 * body_scale.min(1.0), actor)
            .collect();
        let rim_samples = if !raised.is_empty() { 1..48 } else { 1..1 };
        for segment in rim_samples {
            let u = segment as f32 / 48.0;
            let shape = clearance.edge_shape(u);
            let padding = (0.09 * shape * body_scale).min(0.014 * body_scale);
            let raw = Shoe::sample(&shoe.swing, u);
            let (ankle, turn) = curve.at(
                shoe,
                u,
                Clearance {
                    edge: 0.0,
                    ..clearance
                },
            );
            for local in raw.sole {
                let offset = rotate_back(raw.turn, sub(local, raw.ankle));
                let offset = std::array::from_fn(|i| offset[i] * ratio[i]);
                let point = add(ankle, rotate(turn, offset));
                for offset in [-padding, 0.0, padding] {
                    let point = add(point, forward.map(|x| x * offset));
                    if raised.iter().any(|&(low, high)| {
                        (low[0]..=high[0]).contains(&point[0])
                            && (low[1]..=high[1]).contains(&point[1])
                    }) && let Some(hit) = self.ground_at(
                        landing_world,
                        actor,
                        point,
                        0.26 * query_scale,
                        0.03 * query_scale,
                    )? && hit.place[2] > lower + 0.01 * body_scale.min(1.0)
                    {
                        let needed = (hit.place[2] + margin * shape - point[2]).max(0.0) / shape;
                        clearance.edge = clearance.edge.max(needed);
                    }
                }
            }
        }
        // Sweep the middle arc. The contact ends use the planted sole and heel/ball pivot.
        for segment in 3..=12 {
            let u = segment as f32 / 16.0;
            let v = (segment + 1) as f32 / 16.0;
            if raised.is_empty()
                && toe(u, clearance)[2].min(toe(v, clearance)[2])
                    > lower + 0.01 * body_scale.min(1.0)
            {
                continue;
            }
            while let Some(hit) = landing_world.sweep_ignoring(
                shoe_cap,
                toe(u, clearance),
                toe(v, clearance),
                actor,
            )? {
                clearance.arc += 0.025 * body_scale;
                if clearance.at(0.5) > 0.18 * body_scale {
                    return Err(refused(
                        "act.swing_blocked",
                        format!(
                            "a shoe meets solid {} at {:?}",
                            hit.touch.thing.0, hit.touch.place
                        ),
                        "use a shorter step or give a waypoint around the obstruction",
                    ));
                }
            }
        }
        Ok(clearance)
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_splice_clearance(
        &self,
        foot: usize,
        size: Vec3,
        actor: ObjectId,
        initial_ground: f32,
        toe_clearance: f32,
        curve: &SwingCurve,
        splice: &SwingSplice,
        previous: &Plant,
        at: &Plant,
        direction: Vec3,
        landing_world: &Here<'_>,
    ) -> Result<Clearance, Error> {
        let shoe = &self.shoes[foot];
        let ratio: Vec3 = std::array::from_fn(|axis| size[axis] / self.mesh_size[axis]);
        let body_scale = self.body_scale();
        let scaled_foot =
            std::array::from_fn(|i| (shoe.idle.ball[i] - shoe.idle.heel[i]) * ratio[i]);
        let foot_length = dot(self.rig.forward, scaled_foot).abs();
        let radius = (size[2] * 0.020).clamp(0.025 * body_scale, 0.055 * body_scale);
        let shoe_cap = Capsule {
            radius,
            height: 2.0 * radius,
        };
        let sole_offset = (at.ankle[2] - at.sole[2]).max(0.0);
        let toe = |w: f32, raise: Clearance| {
            let mut probe = *splice;
            probe.extra_clearance = raise;
            let (ankle, _, _) = curve.eval_splice(shoe, &probe, w);
            add(
                ankle,
                [
                    direction[0] * foot_length * 0.6,
                    direction[1] * foot_length * 0.6,
                    -sole_offset + 0.012 * body_scale,
                ],
            )
        };
        let mut extra = Clearance::default();
        let query_scale = body_scale.max(0.5);
        let margin = toe_clearance * body_scale.min(1.0);
        for segment in 1..16 {
            let w = segment as f32 / 16.0;
            let pt = toe(w, Clearance::default());
            if let Some(hit) = self.ground_at(
                landing_world,
                actor,
                pt,
                0.26 * query_scale,
                0.06 * query_scale,
            )? {
                let needed = (hit.place[2] + margin - pt[2]).max(0.0) / lift_shape(w).max(0.18);
                extra.arc = extra.arc.max(needed);
            }
        }
        let lower = initial_ground.min(previous.sole[2]).min(at.sole[2]);
        let raised: Vec<_> = landing_world
            .bounds_above(lower + 0.01 * body_scale.min(1.0), actor)
            .collect();
        for segment in 2..=13 {
            let w = segment as f32 / 16.0;
            let v = (segment + 1) as f32 / 16.0;
            if raised.is_empty()
                && toe(w, extra)[2].min(toe(v, extra)[2]) > lower + 0.01 * body_scale.min(1.0)
            {
                continue;
            }
            while let Some(hit) = landing_world.sweep_ignoring(
                shoe_cap,
                toe(w, extra),
                toe(v, extra),
                actor,
            )? {
                extra.arc += 0.025 * body_scale;
                if extra.at(0.5) > 0.18 * body_scale {
                    return Err(refused(
                        "act.swing_blocked",
                        format!(
                            "a shoe meets solid {} at {:?}",
                            hit.touch.thing.0, hit.touch.place
                        ),
                        "use a shorter step or give a waypoint around the obstruction",
                    ));
                }
            }
        }
        Ok(extra)
    }

    #[allow(clippy::too_many_arguments)]
    fn measure_splice_swing_speed(
        &self,
        foot: usize,
        curve: &SwingCurve,
        splice: &SwingSplice,
        capture_swing: f32,
        cadence_scale: f32,
        swing_stride_scale: f32,
    ) -> f32 {
        let shoe = &self.shoes[foot];
        let mut speed_ratio = 1.0_f32;
        let dt = (splice.to_tick - splice.from_tick).seconds() as f32 / 64.0;
        if dt > 0.0 && shoe.swing_peak > 0.0 {
            let duty_scale = if swing_stride_scale > 1.0 {
                capture_swing.max(1.0)
            } else {
                1.0
            };
            let swing_limit =
                1.3 * shoe.swing_peak * cadence_scale * swing_stride_scale * duty_scale;
            let mut last = splice.start_ankle;
            for sample in 1..=64 {
                let w = sample as f32 / 64.0;
                let (here, _, _) = curve.eval_splice(shoe, splice, w);
                let displacement = sub(here, last);
                let speed = dot(displacement, displacement).sqrt() / dt;
                speed_ratio = speed_ratio.max(speed / swing_limit);
                last = here;
            }
        }
        speed_ratio
    }

    #[allow(clippy::too_many_arguments)]
    fn recheck_closing_landing<'solid>(
        &self,
        state: &FootstepState,
        steered: &ResolvedSteering,
        foot: usize,
        previous: &Plant,
        at: &Plant,
        standing_z: f32,
        clearance: Clearance,
        land: Tick,
        snap_contact: &impl Fn(Tick) -> Tick,
        label: &impl Fn(ObjectId) -> String,
        world: &mut impl FnMut(Tick) -> Result<Here<'solid>, Error>,
    ) -> Result<Tick, Error> {
        let body_scale = self.body_scale();
        let descent = (previous.sole[2] - at.sole[2]).max(0.0);
        let extra = (descent + clearance.edge) / (0.6 * body_scale);
        let land = snap_contact(land + Tick::from_seconds(f64::from(extra)));
        if land != at.chosen_at {
            let touchdown_world = world(land)?;
            if let Some(fault) = check_plant_support(
                &touchdown_world,
                state.actor,
                &state.contacts[1 - foot].at,
                land,
                label,
            )? {
                return Err(fault);
            }
            let touchdown = self.plant_at(
                foot,
                steered.plant_place,
                steered.next_feet_dir,
                state.entry.turn,
                land,
                state.size,
                state.actor,
                steered.stride,
                state.initial_ground,
                &touchdown_world,
                false,
                0.0,
                Some(standing_z.max(previous.sole[2])),
            )?;
            if touchdown.ground != at.ground
                || touchdown.sole != at.sole
                || touchdown.ankle != at.ankle
                || touchdown.basis != at.basis
            {
                return Err(refused(
                    "act.landing_changed",
                    "the final support changes before the swing can reach it",
                    "keep the landing clear through touchdown, or give the walk another destination",
                ));
            }
        }
        Ok(land)
    }

    #[allow(clippy::too_many_arguments)]
    fn measure_swing_speed(
        &self,
        foot: usize,
        from_ankle: Vec3,
        curve: &SwingCurve,
        clearance: Clearance,
        lift: Tick,
        land: Tick,
        capture_swing: f32,
        cadence_scale: f32,
        swing_stride_scale: f32,
    ) -> f32 {
        let shoe = &self.shoes[foot];
        let mut speed_ratio = 1.0_f32;
        let dt = (land - lift).seconds() as f32 / 96.0;
        if dt > 0.0 && shoe.swing_peak > 0.0 {
            // Retiming and widening a captured swing both increase its
            // speed. Long captured swings must also fit inside the period
            // during which the other shoe is on the ground.
            let duty_scale = if swing_stride_scale > 1.0 {
                capture_swing.max(1.0)
            } else {
                1.0
            };
            let swing_limit =
                1.3 * shoe.swing_peak * cadence_scale * swing_stride_scale * duty_scale;
            let mut last = from_ankle;
            for sample in 1..=96 {
                let u = sample as f32 / 96.0;
                let here = curve.ankle(shoe, u, clearance);
                let displacement = sub(here, last);
                let speed = dot(displacement, displacement).sqrt() / dt;
                speed_ratio = speed_ratio.max(speed / swing_limit);
                last = here;
            }
        }
        speed_ratio
    }

    fn plan_single_step<'solid>(
        &self,
        state: &mut FootstepState,
        input: StepInput,
        snap_contact: &impl Fn(Tick) -> Tick,
        label: &impl Fn(ObjectId) -> String,
        world: &mut impl FnMut(Tick) -> Result<Here<'solid>, Error>,
        poses: bool,
    ) -> Result<WalkStep, Error> {
        self.validate_knobs(state.knobs)?;
        self.validate_input(input)?;
        let steered = self.resolve_steering(state, input);
        let mut timing = self.step_timing(state, &steered, snap_contact);
        let foot = timing.foot;
        let landing_world = world(timing.land)?;
        if let Some(fault) = check_plant_support(
            &landing_world,
            state.actor,
            &state.contacts[1 - foot].at,
            timing.land,
            label,
        )? {
            return Err(fault);
        }
        let at = self.select_plant(state, &steered, &mut timing, &landing_world)?;
        let previous_step = &state.contacts[foot];
        let previous = &previous_step.at;
        let standing_z = state.contacts[1 - foot].at.sole[2];
        let (curve, from) = self.build_swing_curve(
            foot,
            state.size,
            previous_step,
            &at,
            timing.lift,
            timing.terminal,
            timing.capture_swing,
            steered.swing_stride_scale,
        );
        let clearance = self.solve_clearance(
            foot,
            state.size,
            state.actor,
            state.initial_ground,
            state.knobs.toe_clearance,
            &curve,
            previous,
            &at,
            steered.next_body_dir,
            standing_z,
            &landing_world,
        )?;
        // The touchdown and the whole swing curve are fixed before it starts.
        // If that curve cannot fit the requested time, the caller refuses it.
        if steered.closing {
            timing.land = self.recheck_closing_landing(
                state,
                &steered,
                foot,
                previous,
                &at,
                standing_z,
                clearance,
                timing.land,
                snap_contact,
                label,
                world,
            )?;
        }
        let speed_ratio = self.measure_swing_speed(
            foot,
            from.0,
            &curve,
            clearance,
            timing.lift,
            timing.land,
            timing.capture_swing,
            steered.cadence_scale,
            steered.swing_stride_scale,
        );
        let stance =
            (2.0 - timing.capture_swing) * steered.stride / steered.peak_speed.max(0.01);
        let step_dist = length(sub(steered.end_place, steered.start_place));
        let contact_speed = steered.end_speed.max(steered.start_speed);
        let step = FootStep {
            land: timing.land,
            lift: timing.lift,
            at,
            clearance,
            strength: (contact_speed / self.speed).clamp(0.12, 1.0),
            roll_until: timing.land + Tick::from_seconds(f64::from(stance)),
            terminal: timing.terminal,
            swing: Some(curve),
        };

        let delta_phase = if steered.closing {
            (step_dist / steered.stride.max(1e-4)).min(EDGE_STEP) * self.phase_step
        } else if (state.step_index == 0 || state.turning_in_place) && !state.moving_entry {
            EDGE_STEP * self.phase_step
        } else {
            self.phase_step
        };
        let end_phase = state.clip_phase + delta_phase;
        let end_walk_weight = if steered.closing { 0.0 } else { 1.0 };
        let seg_start = if state.height.vertical.is_none() {
            state.starts
        } else {
            state.tick()
        };
        let segment = StepSegment::new(
            seg_start,
            timing.move_start,
            timing.land,
            steered.start_place,
            steered.end_place,
            steered.start_body_dir,
            steered.next_body_dir,
            steered.start_speed,
            steered.end_speed,
            steered.peak_speed,
            state.distance,
            state.clip_phase,
            end_phase,
            state.walk_weight,
            end_walk_weight,
            steered.stride,
            steered.turning,
            steered.near_turn,
            steered.stop,
            state.moving_entry,
        );

        let mut window = self.footwork_from_state(state);
        if state.first.is_none() {
            state.first = Some((step.lift, step.land));
            (window.first_lift, window.first_land) = state.first.unwrap();
        }
        let body_scale = self.body_scale();
        state.uneven |=
            (step.at.sole[2] - state.initial_ground).abs() > 0.01 * body_scale.min(1.0);
        window.legs[foot].1.push(step.clone());
        let (poses, body_speed_ratio) = window.height_through(
            &segment,
            state.entry,
            &mut state.height,
            step.land,
            state.uneven,
            poses,
        );

        state.contacts[foot] = step.clone();
        state.step_index += 1;
        state.next_foot = 1 - foot;
        state.place = steered.end_place;
        state.feet_direction = steered.next_feet_dir;
        state.body_direction = steered.next_body_dir;
        state.speed = steered.end_speed;
        state.distance += step_dist;
        state.clip_phase = end_phase;
        state.stride = steered.stride;
        state.cadence = steered.cadence;
        state.peak_speed = steered.peak_speed;
        state.walk_weight = end_walk_weight;
        state.foot_weight = 1.0;
        state.turning_in_place = steered.turning;
        if steered.closing {
            state.closing_pending = false;
            state.stop_place = None;
            state.stopped = true;
        } else if steered.stop {
            state.closing_pending = true;
            state.stop_place = steered.stop_target;
            state.stopped = false;
        } else {
            state.closing_pending = false;
            state.stop_place = None;
            state.stopped = false;
        }

        Ok(WalkStep {
            contact: PlannedContact {
                step,
                side: foot,
                speed_ratio,
                body_speed_ratio,
            },
            segments: vec![segment],
            prefix_heights: Vec::new(),
            reaim_limit: state.knobs.reaim_limit,
            height: window.height,
            poses,
        })
    }
}

impl StepPlan<'_> {
    fn next_input(&self, state: &FootstepState) -> Result<Option<(StepInput, f32)>, Error> {
        if state.stopped {
            return Ok(None);
        }
        let total_distance = self.path.total_distance();
        if total_distance <= 1e-4 {
            return Ok(None);
        }
        let (stride, cadence) =
            self.profile
                .stride_and_cadence_with_knobs(self.pace, total_distance, state.knobs)?;
        if state.closing_pending {
            let stop_at = state.stop_place.unwrap_or(state.place);
            return Ok(Some((
                StepInput {
                    place: stop_at,
                    direction: state.body_direction,
                    speed: 0.0,
                    stride,
                    cadence,
                    stop: true,
                },
                total_distance,
            )));
        }
        let remaining = (total_distance - state.route_distance).max(0.0);
        if remaining <= 1e-4 {
            return Ok(None);
        }

        let (max_foot_turn, turn_enter, turn_exit) = turn_thresholds(state.knobs.turn_rate);
        let probe_dist = (state.route_distance + 0.005).min(total_distance);
        let here = self.path.motion_at_distance(probe_dist);
        let leg_dir = horizontal_unit(here.direction);
        let yaw_gap = signed_yaw_delta(state.feet_direction, leg_dir).abs();
        if yaw_gap > turn_enter || (state.turning_in_place && yaw_gap > turn_exit) {
            return Ok(Some((
                StepInput {
                    place: state.place,
                    direction: leg_dir,
                    speed: 0.0,
                    stride,
                    cadence,
                    stop: false,
                },
                state.route_distance,
            )));
        }

        let first_advancing =
            (!state.moving_entry && state.distance <= 1e-4) || state.turning_in_place;
        let (mut wanted, mut arriving) = if remaining <= stride * 1.55 {
            (remaining, true)
        } else if first_advancing {
            ((stride * EDGE_STEP).min(remaining), false)
        } else if remaining < stride * 2.25 {
            (remaining - 1.25 * stride, false)
        } else {
            (stride, false)
        };

        let mut corner_stop = false;
        if let Some(corner_d) = self
            .path
            .next_sharp_corner(state.route_distance, turn_enter * 0.85)
        {
            let to_corner = corner_d - state.route_distance;
            if to_corner > 1e-4 && to_corner <= wanted + 0.25 * stride {
                wanted = to_corner;
                arriving = false;
                corner_stop = true;
            }
        }
        let next_d = (state.route_distance + wanted).min(total_distance);
        if total_distance - next_d <= 1e-4 {
            arriving = true;
        }
        let end_motion = self.path.motion_at_distance(next_d);
        let chord = horizontal_unit(sub(end_motion.place, state.place));
        let raw_end_dir = if corner_stop || arriving {
            if chord != [0.0; 3] {
                chord
            } else {
                leg_dir
            }
        } else {
            let out_dir = horizontal_unit(end_motion.direction);
            if out_dir != [0.0; 3] {
                out_dir
            } else {
                chord
            }
        };
        // Keep advancing steps aligned with the step chord so `resolve_steering`
        // cannot oscillate between the current leg and a sharp bend beyond `next_d`.
        let direction = if signed_yaw_delta(state.feet_direction, raw_end_dir).abs()
            >= turn_enter * 0.95
        {
            let fallback = if chord != [0.0; 3] { chord } else { leg_dir };
            let delta = signed_yaw_delta(state.feet_direction, fallback)
                .clamp(-max_foot_turn, max_foot_turn);
            rotate_horizontal(state.feet_direction, delta)
        } else {
            raw_end_dir
        };
        let speed = if arriving || corner_stop {
            0.0
        } else {
            end_motion.speed.min(self.pace).max(0.1 * self.pace)
        };
        Ok(Some((
            StepInput {
                place: end_motion.place,
                direction,
                speed,
                stride,
                cadence,
                stop: arriving,
            },
            next_d,
        )))
    }

    /// Advances one swing along the route. The callback sees only its predicted
    /// landing tick and, when closing clearance delays touchdown, the adjusted tick.
    pub fn step<'solid>(
        &self,
        state: &mut FootstepState,
        snap_contact: impl Fn(Tick) -> Tick,
        mut world: impl FnMut(Tick) -> Result<Here<'solid>, Error>,
    ) -> Result<Option<WalkStep>, Error> {
        if state.version != crate::stored::SOLVER_VERSION {
            return Err(refused(
                "act.stale_step",
                "the saved footstep uses a different solver version",
                "start a new walk from the actor's current stance",
            ));
        }
        let mut candidate = state.clone();
        let default_label = |id: ObjectId| format!("support {}", id.0);
        let step = self.advance(&mut candidate, &snap_contact, &default_label, &mut world, true)?;
        if step
            .as_ref()
            .is_some_and(|step| step.swing_speed_ratio() > 1.0)
        {
            return Err(refused(
                "act.swing_speed",
                "the swing cannot reach its footfall at the clip's swing speed",
                "lower the pace or choose closer support",
            ));
        }
        if step
            .as_ref()
            .is_some_and(|step| step.body_speed_ratio() > 1.0)
        {
            return Err(refused(
                "act.body_speed",
                "the body would move faster than its pelvis speed limit",
                "lower the pace or smooth the terrain transition",
            ));
        }
        *state = candidate;
        Ok(step)
    }

    fn advance<'solid>(
        &self,
        state: &mut FootstepState,
        snap_contact: &impl Fn(Tick) -> Tick,
        label: &impl Fn(ObjectId) -> String,
        world: &mut impl FnMut(Tick) -> Result<Here<'solid>, Error>,
        poses: bool,
    ) -> Result<Option<WalkStep>, Error> {
        if state.step_index >= 14_400 {
            return Err(refused(
                "act.too_long",
                "the walk needs more than 14,400 footfalls",
                "split the walk",
            ));
        }
        let Some((input, next_route_distance)) = self.next_input(state)? else {
            return Ok(None);
        };
        let prev_turning = state.turning_in_place;
        let start_place = state.place;
        let step = self
            .profile
            .plan_single_step(state, input, snap_contact, label, world, poses)?;
        // Advance route progress only when this step actually progressed along the route.
        let turning = step.segments.last().is_some_and(|seg| seg.turning);
        if !turning && !(prev_turning && input.place == start_place) {
            state.route_distance = next_route_distance;
        }
        Ok(Some(step))
    }

    /// Finishes the standing release after the last swing.
    pub fn finish(&self, state: &mut FootstepState) -> Vec<StepPose> {
        if state.version != crate::stored::SOLVER_VERSION || !state.stopped {
            return Vec::new();
        }
        self.profile.finish(state)
    }
}
