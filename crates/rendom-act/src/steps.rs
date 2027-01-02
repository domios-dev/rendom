//! Incremental footstep planner and checkpoint state shared by film and game.

use crate::feet::{EDGE_STEP, FootStep, Footwork, MAX_CADENCE, Plant, WEIGHT_SHIFT_SECONDS, Walker};
use crate::order::refused;
use crate::pelvis::HeightState;
use crate::shoe::Shoe;
use crate::swing::{
    Clearance, SwingCurve, TurnBlend, heading, landing_contact, lift_shape, sole_samples,
    stance_contact,
};
use crate::walk::Walk;
use rendom_core::math::{
    Turn, Vec3, add, cross, dot, normalize, rotate, rotate_back, slerp, sub, turn_after,
    turn_around,
};
use rendom_core::{Error, ObjectId, Tick};
use rendom_mesh::{mesh_to_world_point, world_to_mesh_point};
use rendom_scene::{Base, LimbGoal, ROW_STEP};
use rendom_solid::{Capsule, Here, Touch};
use serde::{Deserialize, Serialize};

/// Checkpoint at the end of a planned swing. To save during playback of a
/// swing, keep its packet and the playback tick with this checkpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FootstepState {
    version: u32,
    next: usize,
    contacts: [FootStep; 2],
    height: HeightState,
    first: Option<(Tick, Tick)>,
    phase: (Tick, f32),
    uneven: bool,
}

impl FootstepState {
    /// The end of the last planned packet on the walk clock.
    pub fn tick(&self) -> Tick {
        self.height.tick
    }
}

pub struct StepPlan<'a> {
    profile: &'a Walker,
    path: &'a Walk,
    entry: Base,
    size: Vec3,
    actor: ObjectId,
    steps: usize,
    stride: f32,
    cadence_scale: f32,
    swing_stride_scale: f32,
    initial_ground: f32,
    starts: Tick,
    weight_shift: Vec3,
    idle_lift: f32,
}

/// One pose on the 120 Hz clock, ready to apply to the actor's skeleton.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepPose {
    pub tick: Tick,
    pub base: Base,
    pub goals: [LimbGoal; 2],
}

/// One planned swing and the poses up to its touchdown.
#[derive(Debug, Serialize, Deserialize)]
pub struct WalkStep {
    contact: PlannedContact,
    #[serde(skip)]
    height: Vec<(Tick, f32, f32)>,
    pub poses: Vec<StepPose>,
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
}

#[derive(Debug, Serialize, Deserialize)]
struct PlannedContact {
    step: FootStep,
    side: usize,
    phase: Option<(Tick, f32)>,
    speed_ratio: f32,
    body_speed_ratio: f32,
}

struct StepTiming {
    i: usize,
    foot: usize,
    capture_swing: f32,
    lift: Tick,
    land: Tick,
    phase: Option<(Tick, f32)>,
    terminal: bool,
}

impl Walker {
    /// Prepares the immutable route and initializes the saved stance from the current world.
    pub fn prepare_steps<'a>(
        &'a self,
        walk: &'a Walk,
        starts: Tick,
        base: Base,
        size: Vec3,
        actor: ObjectId,
        initial_world: &Here<'_>,
    ) -> Result<(StepPlan<'a>, FootstepState), Error> {
        let ends = walk.ends();
        let row_count = (ends - starts).0.div_euclid(ROW_STEP.0) as usize;
        if row_count > crate::rows::MAX_BYTES / 128 {
            return Err(refused(
                "perform.too_large",
                "the walk alone exceeds the performance limit",
                "shorten the film or split the walk",
            ));
        }
        let distance = walk.motion(ends).distance;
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
        let cadence_limit = self.phase_step.recip().max(MAX_CADENCE);
        let max_cadence_scale = (self.phase_step * cadence_limit).max(1.0);
        let faster = pace > self.captured_pace_limit(distance) * 1.0001;
        let steps = if faster {
            let stride = self.preferred_stride(pace);
            let wanted = (distance / stride).round();
            let least = (distance / self.max_stride).ceil().max(1.0);
            let most = (distance * cadence_limit / pace).floor().max(least);
            wanted.clamp(least, most) as usize
        } else {
            self.steps_for(distance)
        };
        let intervals = (steps as f32 - 1.0 + 2.0 * EDGE_STEP).max(1.0);
        let distance_step = (distance / intervals).max(1.0e-4);
        if steps > 14_400 {
            return Err(refused(
                "act.too_long",
                "the walk needs more than 14,400 footfalls",
                "split the walk",
            ));
        }
        let body_scale = self.body_scale();
        let ground =
            |here: &Here<'_>, place: Vec3, rise: f32, drop: f32| -> Result<Option<Touch>, Error> {
                here.ground_below(add(place, [0.0, 0.0, rise]), rise + drop, actor)
            };
        let initial_surface = add(base.place, [0.0, 0.0, -0.5 * size[2]]);
        let query_scale = body_scale.max(0.5);
        let initial_ground = ground(
            initial_world,
            initial_surface,
            0.25 * query_scale,
            0.35 * query_scale,
        )?
        .map_or(initial_surface[2], |hit| hit.place[2]);
        let mut plan = StepPlan {
            profile: self,
            path: walk,
            entry: base,
            size,
            actor,
            steps,
            stride: distance_step,
            cadence_scale: if faster {
                (pace * self.phase_step / distance_step).clamp(1.0, max_cadence_scale)
            } else {
                1.0
            },
            swing_stride_scale: if faster {
                (distance_step / self.captured_stride()).max(1.0)
            } else {
                1.0
            },
            initial_ground,
            starts,
            weight_shift: [0.0; 3],
            idle_lift: 0.0,
        };
        let state = plan.start(starts, initial_world)?;
        let facing = heading(self.rig.forward, walk.motion(starts).direction, base.turn);
        let forward = rotate(facing, self.rig.forward);
        let lateral = [-forward[1], forward[0], 0.0];
        let standing = state.contacts[1 - self.first_foot].at.ankle;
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
        plan.idle_lift = initial_ground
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
        plan.weight_shift = weight_shift;
        Ok((plan, state))
    }

    pub(crate) fn plan<'solid>(
        &self,
        walk: &Walk,
        starts: Tick,
        base: Base,
        size: Vec3,
        actor: ObjectId,
        snap_contact: impl Fn(Tick) -> Tick,
        mut world: impl FnMut(Tick) -> Result<Here<'solid>, Error>,
    ) -> Result<Footwork, Error> {
        let initial_world = world(starts)?;
        let (plan, mut state) =
            self.prepare_steps(walk, starts, base, size, actor, &initial_world)?;
        let mut footwork = plan.footwork(&state);
        while let Some(step) = plan.advance(&mut state, &snap_contact, &mut world, false)? {
            if state.next == 1 {
                (footwork.first_lift, footwork.first_land) = state.first.unwrap();
            }
            if let Some(phase) = step.contact.phase {
                footwork.phase_adjustments.push(phase);
            }
            footwork.speed_ratio = footwork.speed_ratio.max(step.contact.speed_ratio);
            footwork.body_speed_ratio = footwork
                .body_speed_ratio
                .max(step.contact.body_speed_ratio);
            footwork.legs[step.contact.side].1.push(step.contact.step);
            footwork.height.extend(step.height);
        }
        let (tail, _, tail_body_ratio) = plan.settle(&mut state, false);
        footwork.body_speed_ratio = footwork.body_speed_ratio.max(tail_body_ratio);
        footwork.height.extend(tail.height);
        Ok(footwork)
    }
}

impl StepPlan<'_> {
    fn footwork(&self, state: &FootstepState) -> Footwork {
        let profile = self.profile;
        let (first_lift, first_land) = state.first.unwrap_or((self.starts, self.starts));
        let [left, right] = state.contacts.clone();
        let recent = |step| {
            let mut steps = Vec::with_capacity(2);
            steps.push(step);
            steps
        };
        let direction = self.path.motion(state.tick()).direction;
        let facing = heading(profile.rig.forward, direction, self.entry.turn);
        Footwork {
            stand: profile.stand,
            walk: profile.walk,
            phase_step: profile.phase_step,
            first_phase: profile.first_phase,
            distance_step: self.stride,
            forward: profile.rig.forward,
            direction,
            facing,
            faced: slerp(self.entry.turn, facing, 1.0),
            starts: self.starts,
            first_lift,
            first_land,
            weight_shift: self.weight_shift,
            phase_adjustments: vec![state.phase],
            initial_ground: self.initial_ground,
            idle_lift: self.idle_lift,
            stance_lift: profile.stance_lift,
            leg_length: profile.leg_length,
            size_ratio: std::array::from_fn(|i| self.size[i] / profile.mesh_size[i]),
            mesh_middle: profile.mesh_middle,
            pelvis: profile.pelvis.clone(),
            shoes: profile.shoes.clone(),
            height: Vec::new(),
            speed_ratio: 1.0,
            body_speed_ratio: 1.0,
            legs: [
                (profile.limbs[0].clone(), recent(left)),
                (profile.limbs[1].clone(), recent(right)),
            ],
        }
    }

    /// Advances one swing. The callback sees only its predicted landing tick
    /// and, when terminal clearance delays touchdown, the adjusted landing tick.
    /// Use the same prepared route and profile when reopening a state.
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
        let step = self.advance(&mut candidate, snap_contact, &mut world, true)?;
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
        snap_contact: impl Fn(Tick) -> Tick,
        world: &mut impl FnMut(Tick) -> Result<Here<'solid>, Error>,
        poses: bool,
    ) -> Result<Option<WalkStep>, Error> {
        if self.steps == 0 || state.next > self.steps {
            return Ok(None);
        }
        let mut window = self.footwork(state);
        let mut contact = self
            .next(state, snap_contact, world)?
            .expect("pending contact");
        if state.first.is_none() {
            state.first = Some((contact.step.lift, contact.step.land));
            (window.first_lift, window.first_land) = state.first.unwrap();
        }
        if let Some(phase) = contact.phase {
            state.phase = phase;
            window.phase_adjustments.push(phase);
        }
        let body_scale = self.profile.body_scale();
        state.uneven |=
            (contact.step.at.sole[2] - self.initial_ground).abs() > 0.01 * body_scale.min(1.0);
        window.legs[contact.side].1.push(contact.step.clone());
        let (poses, body_speed_ratio) = window.height_through(
            self.path,
            self.entry,
            &mut state.height,
            contact.step.land,
            state.uneven,
            poses,
        );
        contact.body_speed_ratio = body_speed_ratio;
        Ok(Some(WalkStep {
            contact,
            poses,
            height: window.height,
        }))
    }

    /// Finishes the standing release after the last swing.
    pub fn finish(&self, state: &mut FootstepState) -> Vec<StepPose> {
        if state.version != crate::stored::SOLVER_VERSION
            || (self.steps > 0 && state.next <= self.steps)
        {
            return Vec::new();
        }
        self.settle(state, true).1
    }

    fn settle(&self, state: &mut FootstepState, poses: bool) -> (Footwork, Vec<StepPose>, f32) {
        let mut window = self.footwork(state);
        let ends = window.ends().max(self.path.ends()) + Tick::from_seconds(0.30);
        let (poses, body_speed_ratio) = window.height_through(
            self.path,
            self.entry,
            &mut state.height,
            ends,
            state.uneven,
            poses,
        );
        (window, poses, body_speed_ratio)
    }

    fn ground(
        &self,
        here: &Here<'_>,
        place: Vec3,
        rise: f32,
        drop: f32,
    ) -> Result<Option<Touch>, Error> {
        here.ground_below(add(place, [0.0, 0.0, rise]), rise + drop, self.actor)
    }

    fn start(&self, starts: Tick, world: &Here<'_>) -> Result<FootstepState, Error> {
        let contact = |foot| {
            Ok::<_, Error>(FootStep {
                land: starts,
                lift: starts,
                at: self.plant(foot, starts, starts, world, true, 0.0, None)?,
                clearance: Clearance::default(),
                strength: 0.0,
                roll_until: starts,
                terminal: false,
                swing: None,
            })
        };
        Ok(FootstepState {
            version: crate::stored::SOLVER_VERSION,
            next: 0,
            contacts: [contact(0)?, contact(1)?],
            height: HeightState::new(starts),
            first: None,
            phase: (starts, 0.0),
            uneven: false,
        })
    }

    fn plant(
        &self,
        foot: usize,
        path_tick: Tick,
        chosen_at: Tick,
        here: &Here<'_>,
        initial: bool,
        reach_share: f32,
        drop_from: Option<f32>,
    ) -> Result<Plant, Error> {
        let Self {
            profile,
            path: walk,
            entry: base,
            size,
            stride: step_m,
            initial_ground,
            ..
        } = *self;
        let ground = |place, rise, drop| self.ground(here, place, rise, drop);
        let missed = |place| {
            refused(
                "act.no_ground",
                format!("no support for a foot at {place:?}"),
                "add a solid floor or a reachable waypoint",
            )
        };
        let scale_z = size[2] / profile.mesh_size[2];
        let motion = walk.motion(path_tick);
        let turn = if initial {
            base.turn
        } else {
            heading(profile.rig.forward, motion.direction, base.turn)
        };
        let ankle = profile.stand_ankles[foot];
        let sole_z = profile.shoes[foot].idle.floor[0].min(profile.shoes[foot].idle.floor[1]);
        let shoe = profile.shoes[foot].idle;
        // Place the material heel marker. The contact solve adds the
        // ankle's offset from that marker when the shoe rolls.
        let stride = sub(profile.shoes[foot].stance[0].heel, shoe.heel);
        let fore = dot(stride, profile.rig.forward);
        let lateral = sub(stride, profile.rig.forward.map(|axis| axis * fore));
        let scaled_stride = add(
            lateral,
            profile
                .rig
                .forward
                .map(|axis| axis * fore * step_m / profile.step_m),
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
            motion.place,
            turn,
            size,
            profile.mesh_middle,
            profile.mesh_size,
        );
        let travel = rotate(turn, profile.rig.forward);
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
                motion.place,
                turn,
                size,
                profile.mesh_middle,
                profile.mesh_size,
            )
        };
        let body_scale = profile.body_scale();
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
            let quad = profile.shoes[foot].sole_outline.map(world_patch);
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
        })
    }

    fn step_timing(
        &self,
        state: &FootstepState,
        snap_contact: &impl Fn(Tick) -> Tick,
    ) -> StepTiming {
        let i = state.next;
        let ends = self.path.ends();
        let distance = self.path.motion(ends).distance;
        let foot = (self.profile.first_foot + i) % 2;
        let capture_swing = self.profile.shoes[foot].swing_share * 2.0;
        let landing_distance = if i == self.steps {
            distance
        } else {
            self.stride * (i as f32 + EDGE_STEP)
        };
        let mut land = snap_contact(if i == self.steps {
            ends
        } else {
            self.path.at_distance(landing_distance)
        });
        let regular_lift = self
            .path
            .at_distance((landing_distance - self.stride * capture_swing).max(0.0));
        let swing_seconds = self.profile.shoes[foot].swing_seconds / self.cadence_scale;
        let capture_lift = land - Tick::from_seconds(f64::from(swing_seconds));
        let mut lift = if i == self.steps {
            let ready = state.contacts[1 - foot].land.max(capture_lift);
            land = snap_contact(ready + Tick::from_seconds(f64::from(swing_seconds)));
            ready
        } else if i == 0 {
            let shift_complete = self.starts + Tick::from_seconds(WEIGHT_SHIFT_SECONDS);
            capture_lift.max(shift_complete.min(land - ROW_STEP))
        } else if i < 2 || i + 2 >= self.steps {
            regular_lift
                .min(capture_lift)
                .max(state.contacts[1 - foot].land)
        } else {
            regular_lift.max(state.contacts[foot].land)
        };
        lift = lift.max(state.contacts[1 - foot].land);
        land = land.max(snap_contact(lift + ROW_STEP));
        let phase = (i < self.steps).then(|| {
            let delta = landing_distance - self.path.motion(land).distance;
            (land, delta * self.profile.phase_step / self.stride)
        });
        StepTiming {
            i,
            foot,
            capture_swing,
            lift,
            land,
            phase,
            terminal: i + 1 >= self.steps,
        }
    }

    fn select_plant(
        &self,
        state: &FootstepState,
        timing: &mut StepTiming,
        landing_world: &Here<'_>,
    ) -> Result<Plant, Error> {
        let foot = timing.foot;
        let previous_sole = state.contacts[foot].at.sole[2];
        let standing_z = state.contacts[1 - foot].at.sole[2];
        let motion = self.path.motion(timing.land);
        let turning = motion.turning;
        let mut at = self.plant(
            foot,
            if timing.terminal {
                self.path.ends()
            } else {
                timing.land
            },
            timing.land,
            landing_world,
            false,
            if timing.terminal || turning {
                0.0
            } else if timing.i == 0 {
                0.50
            } else {
                1.0
            },
            Some(standing_z.max(previous_sole)),
        )?;
        if (turning || self.path.turn_ahead(motion.distance, 0.90 * self.stride)) && !at.descends {
            // Turning in place transfers weight across a full planted sole.
            // The heel-to-ball roll is for travelling over a planted shoe.
            at.level = true;
        }
        if at.descends && timing.i > 0 {
            let standing = state.contacts[1 - foot].land + ROW_STEP;
            let release = (timing.lift - Tick::from_seconds(0.10)).max(standing);
            timing.lift = release.min(timing.lift);
        }
        Ok(at)
    }

    fn build_swing_curve(
        &self,
        foot: usize,
        previous_step: &FootStep,
        at: &Plant,
        lift: Tick,
        terminal: bool,
        capture_swing: f32,
    ) -> (SwingCurve, (Vec3, Turn)) {
        let shoe = &self.profile.shoes[foot];
        let ratio: Vec3 = std::array::from_fn(|axis| self.size[axis] / self.profile.mesh_size[axis]);
        let from = stance_contact(shoe, ratio, previous_step, lift);
        let into = landing_contact(shoe, ratio, at, terminal);
        let mut curve = SwingCurve::new(
            shoe,
            from,
            into,
            TurnBlend::new(previous_step.at.basis, at.basis),
            ratio,
        );
        let forward_span = dot(
            sub(into.0, from.0),
            rotate(curve.basis, self.profile.rig.forward),
        );
        if self.swing_stride_scale > 1.0
            && capture_swing > 1.0
            && forward_span > 0.35 * self.profile.step_m
        {
            curve.fit_forward(self.profile.rig.forward, into.0);
        }
        (curve, from)
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_clearance(
        &self,
        foot: usize,
        curve: &SwingCurve,
        previous: &Plant,
        at: &Plant,
        direction: Vec3,
        standing_z: f32,
        landing_world: &Here<'_>,
    ) -> Result<Clearance, Error> {
        let shoe = &self.profile.shoes[foot];
        let ratio: Vec3 = std::array::from_fn(|axis| self.size[axis] / self.profile.mesh_size[axis]);
        let body_scale = self.profile.body_scale();
        let scaled_foot =
            std::array::from_fn(|i| (shoe.idle.ball[i] - shoe.idle.heel[i]) * ratio[i]);
        let foot_length = dot(self.profile.rig.forward, scaled_foot).abs();
        let radius = (self.size[2] * 0.020).clamp(0.025 * body_scale, 0.055 * body_scale);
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
        for segment in 1..16 {
            let u = segment as f32 / 16.0;
            let at = toe(u, Clearance::default());
            if let Some(hit) =
                self.ground(landing_world, at, 0.26 * query_scale, 0.06 * query_scale)?
            {
                let needed = (hit.place[2] + 0.008 * body_scale.min(1.0) - at[2]).max(0.0)
                    / lift_shape(u).max(0.18);
                clearance.arc = clearance.arc.max(needed);
            }
        }
        // The heel can still be over a tread after the toe clears it.
        // Check the skinned underside and rim along the captured swing.
        let lower = self.initial_ground.min(previous.sole[2]).min(at.sole[2]);
        let forward = [direction[0], direction[1], 0.0];
        let raised: Vec<_> = landing_world
            .bounds_above(lower + 0.01 * body_scale.min(1.0), self.actor)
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
                    }) && let Some(hit) = self.ground(
                        landing_world,
                        point,
                        0.26 * query_scale,
                        0.03 * query_scale,
                    )? && hit.place[2] > lower + 0.01 * body_scale.min(1.0)
                    {
                        let needed = (hit.place[2] + 0.008 * body_scale.min(1.0) * shape - point[2])
                            .max(0.0)
                            / shape;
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
                self.actor,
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
    fn recheck_terminal_landing<'solid>(
        &self,
        foot: usize,
        previous: &Plant,
        at: &Plant,
        standing_z: f32,
        clearance: Clearance,
        land: Tick,
        snap_contact: &impl Fn(Tick) -> Tick,
        world: &mut impl FnMut(Tick) -> Result<Here<'solid>, Error>,
    ) -> Result<Tick, Error> {
        let body_scale = self.profile.body_scale();
        let descent = (previous.sole[2] - at.sole[2]).max(0.0);
        let extra = (descent + clearance.edge) / (0.6 * body_scale);
        let land = snap_contact(land + Tick::from_seconds(f64::from(extra)));
        if land != at.chosen_at {
            let touchdown_world = world(land)?;
            let touchdown = self.plant(
                foot,
                self.path.ends(),
                land,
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
    ) -> f32 {
        let shoe = &self.profile.shoes[foot];
        let mut speed_ratio = 1.0_f32;
        let dt = (land - lift).seconds() as f32 / 96.0;
        if dt > 0.0 && shoe.swing_peak > 0.0 {
            // Retiming and widening a captured swing both increase its
            // speed. Long captured swings must also fit inside the period
            // during which the other shoe is on the ground.
            let duty_scale = if self.swing_stride_scale > 1.0 {
                capture_swing.max(1.0)
            } else {
                1.0
            };
            let swing_limit = 1.3
                * shoe.swing_peak
                * self.cadence_scale
                * self.swing_stride_scale
                * duty_scale;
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

    /// Plans a single swing from the last two contacts. Terrain is read at
    /// its own touchdown only, including a final check if that time moves.
    fn next<'solid>(
        &self,
        state: &mut FootstepState,
        snap_contact: impl Fn(Tick) -> Tick,
        world: &mut impl FnMut(Tick) -> Result<Here<'solid>, Error>,
    ) -> Result<Option<PlannedContact>, Error> {
        if self.steps == 0 || state.next > self.steps {
            return Ok(None);
        }
        let mut timing = self.step_timing(state, &snap_contact);
        let foot = timing.foot;
        let landing_world = world(timing.land)?;
        let at = self.select_plant(state, &mut timing, &landing_world)?;
        let previous_step = &state.contacts[foot];
        let previous = &previous_step.at;
        let standing_z = state.contacts[1 - foot].at.sole[2];
        let (curve, from) = self.build_swing_curve(
            foot,
            previous_step,
            &at,
            timing.lift,
            timing.terminal,
            timing.capture_swing,
        );
        let direction = self.path.motion(timing.land).direction;
        let clearance = self.solve_clearance(
            foot,
            &curve,
            previous,
            &at,
            direction,
            standing_z,
            &landing_world,
        )?;
        // The touchdown and the whole swing curve are fixed before it starts.
        // If that curve cannot fit the requested time, the caller refuses it.
        if timing.i == self.steps {
            timing.land = self.recheck_terminal_landing(
                foot,
                previous,
                &at,
                standing_z,
                clearance,
                timing.land,
                &snap_contact,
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
        );
        let speed = self.path.motion(timing.land).speed;
        // Stance timing comes from the current clip cadence. It does not need
        // to know where this foot will land two footfalls from now.
        let stance = (2.0 - timing.capture_swing) * self.stride / self.path.peak_speed().max(0.01);
        let step = FootStep {
            land: timing.land,
            lift: timing.lift,
            at,
            clearance,
            strength: (speed / self.profile.speed).clamp(0.12, 1.0),
            roll_until: timing.land + Tick::from_seconds(f64::from(stance)),
            terminal: timing.terminal,
            swing: Some(curve),
        };
        state.contacts[foot] = step.clone();
        state.next += 1;
        Ok(Some(PlannedContact {
            step,
            side: foot,
            phase: timing.phase,
            speed_ratio,
            body_speed_ratio: 0.0,
        }))
    }
}
