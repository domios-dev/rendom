//! A planned walk has immutable foot contacts. Its clock can be saved independently.

use crate::order::refused;
use crate::walk::{Motion, Walk, length};
use rendom_core::math::{
    Turn, Vec3, add, cross, dot, mix, normalize, rotate, rotate_back, slerp, sub, turn_after,
    turn_around,
};
use rendom_core::{Error, Name, ObjectId, Tick};
use rendom_mesh::{
    ClipSample, GaitLeg, GaitRig, Mesh, Skeleton, bone_rotation, mesh_to_world_point,
    safe_mesh_size, world_to_mesh_point,
};
use rendom_scene::{Base, ClipShare, LimbGoal, ROW_STEP, WorldBox};
use rendom_solid::{Capsule, Here, Touch};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

const EDGE_STEP: f32 = 0.50;
const MAX_CADENCE: f32 = 2.15;
const COMFORTABLE_CADENCE: f32 = 1.5;
pub(crate) const WEIGHT_SHIFT_SECONDS: f64 = 0.18;
const FOOT_BLEND_SECONDS: f64 = 0.10;
pub(crate) const RELEASE_SECONDS: f64 = 0.18;
const SETTLE_SECONDS: f64 = 0.36;

pub(crate) fn settled_end(arrival: Tick, film_end: Tick) -> Tick {
    // Let a cut trim the release, but still refuse an arrival beyond the film.
    arrival.max((arrival + Tick::from_seconds(SETTLE_SECONDS)).min(film_end))
}

#[derive(Debug)]
pub struct Walker {
    stand: u32,
    walk: u32,
    rig: GaitRig,
    speed: f32,
    phase_step: f32,
    first_phase: f32,
    step_m: f32,
    first_foot: usize,
    mesh_middle: Vec3,
    mesh_size: Vec3,
    stand_ankles: [Vec3; 2],
    shoes: Arc<[Shoe; 2]>,
    pelvis: Arc<Pelvis>,
    stance_lift: f32,
    reach: f32,
    leg_length: f32,
    max_stride: f32,
    limbs: [Name; 2],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Plant {
    ankle: Vec3,
    basis: Turn,
    pub(crate) sole: Vec3,
    pub(crate) ground: ObjectId,
    pub(crate) anchor: Vec3,
    pub(crate) support: WorldBox,
    pub(crate) footprint: [Vec3; 7],
    chosen_at: Tick,
    level: bool,
    descends: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct FootStep {
    land: Tick,
    lift: Tick,
    at: Plant,
    clearance: Clearance,
    strength: f32,
    roll_until: Tick,
    terminal: bool,
    swing: Option<SwingCurve>,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
struct Clearance {
    arc: f32,
    edge: f32,
    lip: f32,
    soft_departure: bool,
}

impl Clearance {
    fn lift_phase(self, u: f32) -> f32 {
        const JOIN: f32 = 0.15;
        if self.soft_departure && u < JOIN {
            let x = u / JOIN;
            u * x * (2.0 - x)
        } else {
            u
        }
    }

    fn edge_shape(self, phase: f32) -> f32 {
        let u = self.lift_phase(phase);
        4.0 * u * (1.0 - u)
    }

    fn at(self, phase: f32) -> f32 {
        // Keep the rear of a descending shoe above the lip until it has
        // crossed. Touchdown still occurs at the chosen lower contact.
        let lip = ease((phase - 0.64) / 0.22) * ease((1.0 - phase) / 0.08);
        self.arc * lift_shape(phase) + self.edge * self.edge_shape(phase) + self.lip * lip
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
struct Roll {
    ankle: Vec3,
    turn: Turn,
    heel: Vec3,
    ball: Vec3,
    floor: [f32; 2],
    sole: [Vec3; 10],
    span: [Vec3; 2],
}

#[derive(Clone, Debug, Serialize)]
struct Shoe {
    idle: Roll,
    stance: Vec<Roll>,
    swing: Vec<Roll>,
    swing_share: f32,
    swing_seconds: f32,
    swing_travel: Vec3,
    swing_peak: f32,
    heel_strike: f32,
    transfer: f32,
    ball_landing: f32,
    planted_ball: Vec3,
    sole_outline: [Vec3; 4],
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct TurnBlend {
    from: Turn,
    to: Turn,
    sign: f32,
    angle: Option<f32>,
}

impl TurnBlend {
    fn new(from: Turn, to: Turn) -> Self {
        let cosine = (0..4).map(|i| from[i] * to[i]).sum::<f32>();
        let sign = if cosine < 0.0 { -1.0 } else { 1.0 };
        let angle = (cosine.abs() <= 0.9995).then(|| cosine.abs().acos());
        Self {
            from,
            to,
            sign,
            angle,
        }
    }

    fn at(self, u: f32) -> Turn {
        let (a, b) = self.angle.map_or((1.0 - u, u), |angle| {
            (((1.0 - u) * angle).sin(), (u * angle).sin())
        });
        let q: Turn = std::array::from_fn(|i| self.from[i] * a + self.to[i] * b * self.sign);
        let length = q.iter().map(|x| x * x).sum::<f32>().sqrt();
        q.map(|x| x / length)
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct SwingCurve {
    from: Vec3,
    shift: Vec3,
    basis: Turn,
    scale: Vec3,
    capture_turn: TurnBlend,
    contact_turn: TurnBlend,
    direction: TurnBlend,
    forward_fit: Option<(Vec3, f32)>,
}

impl SwingCurve {
    fn new(
        shoe: &Shoe,
        from: (Vec3, Turn),
        to: (Vec3, Turn),
        direction: TurnBlend,
        scale: Vec3,
    ) -> Self {
        let basis = direction.at(0.5);
        let (first, last) = (&shoe.swing[0], shoe.swing.last().unwrap());
        let span = add(sub(last.ankle, first.ankle), shoe.swing_travel);
        let span = rotate(basis, std::array::from_fn(|i| span[i] * scale[i]));
        Self {
            from: from.0,
            shift: sub(sub(to.0, from.0), span),
            basis,
            scale,
            capture_turn: TurnBlend::new(first.turn, last.turn),
            contact_turn: TurnBlend::new(from.1, to.1),
            direction,
            forward_fit: None,
        }
    }

    fn fit_forward(&mut self, forward: Vec3, to: Vec3) {
        let forward = rotate(self.basis, forward);
        self.forward_fit = Some((forward, dot(sub(to, self.from), forward)));
    }

    fn at(self, shoe: &Shoe, u: f32, clearance: Clearance) -> (Vec3, Turn) {
        let ankle = self.ankle(shoe, u, clearance);
        let (a, b, share) = Shoe::frames(&shoe.swing, u);
        let raw = slerp(a.turn, b.turn, share);
        let [x, y, z, w] = self.capture_turn.at(u);
        let roll = turn_after([-x, -y, -z, w], raw);
        (ankle, turn_after(self.contact_turn.at(u), roll))
    }

    fn ankle(self, shoe: &Shoe, u: f32, clearance: Clearance) -> Vec3 {
        let first = shoe.swing[0].ankle;
        let point = |phase: f32| {
            let (a, b, share) = Shoe::frames(&shoe.swing, phase);
            let source = mix(a.ankle, b.ankle, share);
            let travelled = add(sub(source, first), shoe.swing_travel.map(|x| x * phase));
            let travelled = rotate(
                self.basis,
                std::array::from_fn(|i| travelled[i] * self.scale[i]),
            );
            let shift = self.shift.map(|x| x * ease(phase));
            if let Some((forward, span)) = self.forward_fit {
                let travelled = add(travelled, shift);
                // A captured swing longer than half a cycle must be
                // shortened to leave the other foot down. Spread its forward
                // travel over the available time, easing only at the ends.
                const RAMP: f32 = 0.16;
                let progress = if phase < RAMP {
                    0.5 * phase * phase / RAMP
                } else if phase > 1.0 - RAMP {
                    1.0 - RAMP - 0.5 * (1.0 - phase).powi(2) / RAMP
                } else {
                    phase - 0.5 * RAMP
                } / (1.0 - RAMP);
                let extra = span * progress - dot(travelled, forward);
                add(self.from, add(travelled, forward.map(|axis| axis * extra)))
            } else {
                add(add(self.from, travelled), shift)
            }
        };
        let mut ankle = point(u);
        let departure = clearance.lift_phase(u);
        if departure != u {
            ankle[2] = point(departure)[2];
        }
        // Ease the vertical approach while preserving horizontal timing and pitch.
        const APPROACH: f32 = 0.22;
        if u > 1.0 - APPROACH {
            let left = (1.0 - u) / APPROACH;
            let slowed = 1.0 - APPROACH * left * (0.25 + 0.75 * left * (2.0 - left));
            ankle[2] = point(slowed)[2];
        }
        ankle[2] += clearance.at(u);
        ankle
    }
}

impl Shoe {
    fn frames(poses: &[Roll], phase: f32) -> (&Roll, &Roll, f32) {
        let last = poses.len() - 1;
        let x = phase.clamp(0.0, 1.0) * last as f32;
        let i = x as usize;
        (&poses[i], &poses[(i + 1).min(last)], x - i as f32)
    }

    fn sample(poses: &[Roll], phase: f32) -> Roll {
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

    fn flat_height(&self) -> Option<f32> {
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

#[derive(Clone, Copy, Debug, Serialize)]
struct LegPose {
    hip: Vec3,
    knee: Vec3,
    ankle: Vec3,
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
struct Pelvis {
    idle: [LegPose; 2],
    cycle: Vec<[LegPose; 2]>,
    duration: f32,
}

impl Pelvis {
    fn from_clips(skeleton: &Skeleton, rig: &GaitRig, stand: usize, walk: usize) -> Self {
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

    fn at(&self, time: f32, weight: f32) -> [LegPose; 2] {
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
}

#[derive(Debug, Serialize)]
pub(crate) struct Footwork {
    stand: u32,
    walk: u32,
    phase_step: f32,
    first_phase: f32,
    distance_step: f32,
    forward: Vec3,
    #[serde(skip)]
    direction: Vec3,
    #[serde(skip)]
    facing: Turn,
    #[serde(skip)]
    faced: Turn,
    starts: Tick,
    first_lift: Tick,
    first_land: Tick,
    weight_shift: Vec3,
    phase_adjustments: Vec<(Tick, f32)>,
    initial_ground: f32,
    idle_lift: f32,
    stance_lift: f32,
    leg_length: f32,
    size_ratio: Vec3,
    mesh_middle: Vec3,
    pelvis: Arc<Pelvis>,
    shoes: Arc<[Shoe; 2]>,
    height: Vec<(Tick, f32, f32)>,
    speed_ratio: f32,
    body_speed_ratio: f32,
    legs: [(Name, Vec<FootStep>); 2],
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
struct FootGoal {
    target: Vec3,
    turn: Turn,
    pole: Vec3,
    weight: f32,
}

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

#[derive(Debug, Clone, Serialize, Deserialize)]
struct HeightState {
    tick: Tick,
    forward: f32,
    forward_rate: f32,
    vertical: Option<(f32, f32, f32)>,
    last_place: Option<Vec3>,
}

impl HeightState {
    fn new(tick: Tick) -> Self {
        Self {
            tick,
            forward: 0.0,
            forward_rate: 0.0,
            vertical: None,
            last_place: None,
        }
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
        let rig = GaitRig::from_skeleton(&skeleton).ok_or_else(|| refused(
            "act.walk_rig",
            "cannot resolve two upright thigh, shin and foot chains with skinned soles",
            "use a rig with two direct thigh–shin–foot chains and vertices weighted to each shoe",
        ))?;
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
            length(std::array::from_fn(|axis| delta[axis] * space.size[axis] / size[axis]))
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

    pub(crate) fn turning_path(
        &self,
        starts: Tick,
        route: &[(Vec3, f64)],
        pace: f32,
        turn: Turn,
    ) -> Result<Walk, Error> {
        let facing = rotate(turn, self.rig.forward);
        Walk::along_turns(starts, route, pace, facing, self.preferred_stride(pace))
    }

    fn steps_for(&self, distance: f32) -> usize {
        if distance <= 0.0 {
            return 0;
        }
        let nominal = self.captured_stride();
        (distance / nominal + 1.0 - 2.0 * EDGE_STEP)
            .round()
            .max(1.0) as usize
    }

    fn body_scale(&self) -> f32 {
        (self.leg_length / 0.82).max(0.05)
    }

    fn captured_stride(&self) -> f32 {
        self.step_m.clamp(0.06 * self.body_scale().min(1.0), self.reach)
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

    fn preferred_stride(&self, pace: f32) -> f32 {
        let captured = self.captured_stride();
        let captured_cadence = self.phase_step.recip();
        let cadence_limit = captured_cadence.max(MAX_CADENCE);
        let reference_cadence = COMFORTABLE_CADENCE.min(cadence_limit);
        let reference_pace = captured * reference_cadence;
        if pace <= reference_pace {
            return self.step_m;
        }
        let cadence = (reference_cadence * (pace / reference_pace).sqrt()).min(cadence_limit);
        (pace / cadence).min(self.max_stride)
    }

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
            swing_stride_scale: if faster { (distance_step / self.captured_stride()).max(1.0) } else { 1.0 },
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
        let shift = (dot(sub(standing, base.place), lateral) * 0.35).clamp(-shift_limit, shift_limit);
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
            footwork.body_speed_ratio = footwork.body_speed_ratio.max(step.contact.body_speed_ratio);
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
        state.uneven |= (contact.step.at.sole[2] - self.initial_ground).abs() > 0.01 * body_scale.min(1.0);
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
                if !descending || drop_from.is_some_and(|from| from - high.place[2] > drop_threshold) {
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

    /// Plans a single swing from the last two contacts. Terrain is read at
    /// its own touchdown only, including a final check if that time moves.
    fn next<'solid>(
        &self,
        state: &mut FootstepState,
        snap_contact: impl Fn(Tick) -> Tick,
        world: &mut impl FnMut(Tick) -> Result<Here<'solid>, Error>,
    ) -> Result<Option<PlannedContact>, Error> {
        let Self {
            profile,
            path: walk,
            size,
            actor,
            steps,
            stride: distance_step,
            initial_ground,
            ..
        } = *self;
        let i = state.next;
        if steps == 0 || i > steps {
            return Ok(None);
        }
        let ends = walk.ends();
        let distance = walk.motion(ends).distance;
        let foot = (profile.first_foot + i) % 2;
        let capture_swing = profile.shoes[foot].swing_share * 2.0;
        let landing_distance = if i == steps {
            distance
        } else {
            distance_step * (i as f32 + EDGE_STEP)
        };
        let mut land = snap_contact(if i == steps {
            ends
        } else {
            walk.at_distance(landing_distance)
        });
        let regular_lift =
            walk.at_distance((landing_distance - distance_step * capture_swing).max(0.0));
        let swing_seconds = profile.shoes[foot].swing_seconds / self.cadence_scale;
        let capture_lift = land - Tick::from_seconds(f64::from(swing_seconds));
        let mut lift = if i == steps {
            let ready = state.contacts[1 - foot].land.max(capture_lift);
            land = snap_contact(
                ready + Tick::from_seconds(f64::from(swing_seconds)),
            );
            ready
        } else if i == 0 {
            let shift_complete = self.starts + Tick::from_seconds(WEIGHT_SHIFT_SECONDS);
            capture_lift.max(shift_complete.min(land - ROW_STEP))
        } else if i < 2 || i + 2 >= steps {
            regular_lift
                .min(capture_lift)
                .max(state.contacts[1 - foot].land)
        } else {
            regular_lift.max(state.contacts[foot].land)
        };
        lift = lift.max(state.contacts[1 - foot].land);
        land = land.max(snap_contact(lift + ROW_STEP));
        let phase = (i < steps).then(|| {
            let delta = landing_distance - walk.motion(land).distance;
            (land, delta * profile.phase_step / distance_step)
        });
        let terminal = i + 1 >= steps;
        let previous_step = &state.contacts[foot];
        let previous = &previous_step.at;
        let standing_z = state.contacts[1 - foot].at.sole[2];
        let landing_world = world(land)?;
        let motion = walk.motion(land);
        let turning = motion.turning;
        let mut at = self.plant(
            foot,
            if terminal { ends } else { land },
            land,
            &landing_world,
            false,
            if terminal || turning {
                0.0
            } else if i == 0 {
                0.50
            } else {
                1.0
            },
            Some(standing_z.max(previous.sole[2])),
        )?;
        if (turning || walk.turn_ahead(motion.distance, 0.90 * distance_step)) && !at.descends {
            // Turning in place transfers weight across a full planted sole.
            // The heel-to-ball roll is for travelling over a planted shoe.
            at.level = true;
        }
        if at.descends && i > 0 {
            let standing = state.contacts[1 - foot].land + ROW_STEP;
            let release = (lift - Tick::from_seconds(0.10)).max(standing);
            lift = release.min(lift);
        }
        let shoe = &profile.shoes[foot];
        let ratio = std::array::from_fn(|axis| size[axis] / profile.mesh_size[axis]);
        let body_scale = profile.body_scale();
        let from = stance_contact(shoe, ratio, previous_step, lift);
        let into = landing_contact(shoe, ratio, &at, terminal);
        let mut curve = SwingCurve::new(
            shoe,
            from,
            into,
            TurnBlend::new(previous.basis, at.basis),
            ratio,
        );
        let forward_span = dot(sub(into.0, from.0), rotate(curve.basis, profile.rig.forward));
        if self.swing_stride_scale > 1.0
            && capture_swing > 1.0
            && forward_span > 0.35 * profile.step_m
        {
            curve.fit_forward(profile.rig.forward, into.0);
        }
        let direction = walk.motion(land).direction;
        let scaled_foot = std::array::from_fn(|i| (shoe.idle.ball[i] - shoe.idle.heel[i]) * ratio[i]);
        let foot_length = dot(profile.rig.forward, scaled_foot).abs();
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
        for segment in 1..16 {
            let u = segment as f32 / 16.0;
            let at = toe(u, Clearance::default());
            if let Some(hit) = self.ground(&landing_world, at, 0.26 * query_scale, 0.06 * query_scale)? {
                let needed = (hit.place[2] + 0.008 * body_scale.min(1.0) - at[2]).max(0.0)
                    / lift_shape(u).max(0.18);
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
                    }) && let Some(hit) = self.ground(
                        &landing_world,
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
                && toe(u, clearance)[2].min(toe(v, clearance)[2]) > lower + 0.01 * body_scale.min(1.0)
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
        // The touchdown and the whole swing curve are fixed before it starts.
        // If that curve cannot fit the requested time, the caller refuses it.
        if i == steps {
            let descent = (previous.sole[2] - at.sole[2]).max(0.0);
            let extra = (descent + clearance.edge) / (0.6 * body_scale);
            land = snap_contact(land + Tick::from_seconds(f64::from(extra)));
            if land != at.chosen_at {
                let touchdown_world = world(land)?;
                let touchdown = self.plant(
                    foot,
                    ends,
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
        }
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
            let swing_limit = 1.3 * shoe.swing_peak * self.cadence_scale * self.swing_stride_scale * duty_scale;
            let mut last = from.0;
            for sample in 1..=96 {
                let u = sample as f32 / 96.0;
                let here = curve.ankle(shoe, u, clearance);
                let displacement = sub(here, last);
                let speed = dot(displacement, displacement).sqrt() / dt;
                speed_ratio = speed_ratio.max(speed / swing_limit);
                last = here;
            }
        }
        let speed = walk.motion(land).speed;
        // Stance timing comes from the current clip cadence. It does not need
        // to know where this foot will land two footfalls from now.
        let stance = (2.0 - capture_swing) * distance_step / walk.peak_speed().max(0.01);
        let step = FootStep {
            land,
            lift,
            at,
            clearance,
            strength: (speed / profile.speed).clamp(0.12, 1.0),
            roll_until: land + Tick::from_seconds(f64::from(stance)),
            terminal,
            swing: Some(curve),
        };
        state.contacts[foot] = step.clone();
        state.next += 1;
        Ok(Some(PlannedContact {
            step,
            side: foot,
            phase,
            speed_ratio,
            body_speed_ratio: 0.0,
        }))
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

    fn body_scale(&self) -> f32 {
        (self.leg_length / 0.82).max(0.05)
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

    pub fn base(&self, walk: &Walk, base: Base, tick: Tick) -> Base {
        let motion = walk.motion(tick);
        self.base_for(walk, base, tick, motion)
    }

    fn base_for(&self, walk: &Walk, mut base: Base, tick: Tick, motion: Motion) -> Base {
        let join =
            ease((tick - self.starts).0 as f32 / (self.first_land - self.starts).0.max(1) as f32);
        let weight = ease(motion.speed / walk.peak_speed().max(0.01)).min(join);
        let turn_share = ease((tick - self.starts).seconds() as f32 / 0.25);
        base.turn = if motion.direction == self.direction {
            if turn_share == 1.0 {
                self.faced
            } else {
                slerp(base.turn, self.facing, turn_share)
            }
        } else {
            slerp(
                base.turn,
                heading(self.forward, motion.direction, base.turn),
                turn_share,
            )
        };
        base.place = motion.place;
        let n = self.height.partition_point(|(at, _, _)| *at <= tick);
        if let Some(&(time, from, shift)) = self.height.get(n.saturating_sub(1)) {
            let (z, shift) = self
                .height
                .get(n)
                .map_or((from, shift), |&(next, to, end_shift)| {
                    let share = ((tick - time).0 as f32 / (next - time).0 as f32).clamp(0.0, 1.0);
                    (
                        from + (to - from) * share,
                        shift + (end_shift - shift) * share,
                    )
                });
            if shift != 0.0 {
                let place = walk.point_at_distance(motion.distance + shift);
                base.place[..2].copy_from_slice(&place[..2]);
            }
            base.place[2] = z;
        }
        base.place = add(base.place, self.start_shift(tick));
        let n = self
            .phase_adjustments
            .partition_point(|(at, _)| *at <= tick);
        let (at, adjustment) = self.phase_adjustments[n.saturating_sub(1)];
        let adjustment = self
            .phase_adjustments
            .get(n)
            .map_or(adjustment, |&(next, end)| {
                let u = (tick - at).0 as f32 / (next - at).0.max(1) as f32;
                adjustment + (end - adjustment) * u.clamp(0.0, 1.0)
            });
        let phase = self.first_phase
            + (motion.distance / self.distance_step - EDGE_STEP) * self.phase_step
            + adjustment;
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

    fn start_shift(&self, tick: Tick) -> Vec3 {
        let shift_time =
            Tick::from_seconds(WEIGHT_SHIFT_SECONDS).min(self.first_lift - self.starts);
        // Establish contact before moving the pelvis over the standing leg.
        let blend = Tick::from_seconds(FOOT_BLEND_SECONDS).min(Tick(shift_time.0 / 2));
        let before = ease((tick - self.starts - blend).0 as f32 / (shift_time - blend).0.max(1) as f32);
        let after = ease(
            (tick - self.first_lift).0 as f32 / (self.first_land - self.first_lift).0.max(1) as f32,
        );
        self.weight_shift.map(|axis| axis * before * (1.0 - after))
    }

    fn height_through(
        &mut self,
        walk: &Walk,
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
        let initial_z = walk.motion(self.starts).place[2];
        let rows_in_step = ((horizon - at + ROW_STEP - Tick(1)).0 / ROW_STEP.0 + 1) as usize;
        let mut targets = Vec::with_capacity(rows_in_step);
        self.height.reserve(rows_in_step);
        let distance = walk.motion(walk.ends()).distance;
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
        // Carry the pelvis slightly lower during wide strides instead of rising
        // to full standing height at mid-stance and plunging back down at contact.
        let half_stride = 0.5 * self.distance_step;
        let stride_drop = self.leg_length
            - (self.leg_length * self.leg_length - half_stride * half_stride)
                .max(0.0)
                .sqrt();
        let steady_crouch = if uneven {
            0.0
        } else {
            (stride_drop - 0.018 * body_scale).max(0.0) * 0.72
        };
        let sample = |at| {
            let motion = walk.motion(at);
            let raw_base = self.base_for(walk, entry, at, motion);
            let mut base = raw_base;
            let heights = self.legs.each_ref().map(|(_, steps)| surface(steps, at));
            let terrain = (heights[0] + heights[1]) * 0.5 - self.initial_ground;
            let walk_clip = base.clips[1];
            let crouch = steady_crouch * walk_clip.weight;
            base.place[2] =
                initial_z + terrain + self.idle_lift + self.stance_lift * walk_clip.weight;
            let bound = 0.18
                * body_scale
                * ease(motion.distance / bound_ramp)
                * ease((distance - motion.distance) / bound_ramp);
            let goals = self.foot_goals(at);
            let legs = self.pelvis.at(walk_clip.time, walk_clip.weight);
            let shift = self.start_shift(at);
            let evaluate = self.height_probe(base, at, &legs, &goals, reach_share);
            let candidate = move |d: f32| {
                let place = walk.point_at_distance(motion.distance + d);
                let place = add(place, shift);
                let (desired, ceiling) = evaluate(place);
                (desired - crouch, ceiling)
            };
            // With split support heights, favour the upper end of the reachable
            // band. The lower leg's extension is still a hard ceiling.
            let turn_lift = if motion.turning {
                0.016 * body_scale * ease(motion.speed / walk.peak_speed().max(0.01))
            } else {
                0.0
            };
            let bias = (heights[0] - heights[1]).abs() * 0.10 + turn_lift;
            (
                base.place[2],
                bound,
                candidate,
                bias,
                raw_base,
                goals,
                motion.distance,
                motion.speed,
                motion.turning,
                shift,
            )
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
        let ramp = self.distance_step.max(0.25 * body_scale);
        for (i, (at, (z, bound, candidate, height_bias, _, _, travel, path_speed, turning, _))) in
            probes.iter().enumerate()
        {
            let at = *at;
            let (_, preview_bound, predicted, preview_bias, ..) =
                &probes[(i + FORWARD_LEAD_ROWS).min(probes.len() - 1)].1;
            let start_share = 1.0 - ease((*travel - 1.8 * ramp) / (0.6 * ramp));
            let end_share = 1.0 - ease((distance - *travel - 1.8 * ramp) / (0.6 * ramp));
            let turn_share = if *turning || walk.near_turn(*travel, 1.5 * self.distance_step) {
                1.0
            } else {
                0.0
            };
            let transition = if uneven {
                1.0
            } else {
                start_share.max(end_share).max(turn_share)
            };
            let allowance = vertical_crouch_allowance * (1.0 - transition);
            let requested = if *preview_bound == 0.0 {
                0.0
            } else {
                let (wish0, ceil0) = predicted(0.0);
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
                            let (wish, ceiling) = predicted(d);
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
            let requested =
                (requested - (0.5 * ascent).min(0.035 * body_scale) * approach).clamp(-bound, *bound);
            let dt = (at - previous).seconds() as f32;
            let freq = 14.0 + 9.0 * transition;
            let drift = state.forward - requested;
            let response = (state.forward_rate + freq * drift) * dt;
            let decay = (-freq * dt).exp();
            let candidate_forward = (requested + (drift + response) * decay).clamp(-bound, *bound);
            let candidate_rate = (state.forward_rate - freq * response) * decay;
            if transition >= 0.999 {
                state.forward = candidate_forward;
                state.forward_rate = candidate_rate;
            } else {
                let max_shift_rate = 0.11 * path_speed.max(0.0) + transition * 2.0 * body_scale;
                let next_forward = if dt > 0.0 {
                    let delta = (candidate_forward - state.forward)
                        .clamp(-max_shift_rate * dt, max_shift_rate * dt);
                    (state.forward + delta).clamp(-bound, *bound)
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
            let (desired, ceiling) = candidate(state.forward);
            targets.push((at, z + desired + height_bias, z + ceiling, state.forward));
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
        let body_limit = (walk.peak_speed() * 1.4 + 1.1 * body_scale).max(2.5 * body_scale);
        let mut body_speed_ratio = 0.0_f32;
        let mut rows = Vec::with_capacity(if poses { targets.len() } else { 0 });
        for (i, &(at, _, ceiling, advance)) in targets.iter().enumerate() {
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
            self.height.push((at, height, advance));
            let (_, _, _, _, base, goals, travel, _, _, shift) = &probes[i].1;
            let mut base = *base;
            if advance != 0.0 {
                let place = add(walk.point_at_distance(travel + advance), *shift);
                base.place[..2].copy_from_slice(&place[..2]);
            }
            base.place[2] = height + shift[2];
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

    pub fn goals(&self, at: Tick) -> [LimbGoal; 2] {
        self.named_goals(self.foot_goals(at))
    }

    fn named_goals(&self, goals: [FootGoal; 2]) -> [LimbGoal; 2] {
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

    fn foot_goals(&self, at: Tick) -> [FootGoal; 2] {
        std::array::from_fn(|side| {
            let (_, steps) = &self.legs[side];
            let n = steps.partition_point(|step| step.land <= at).max(1);
            let landed = &steps[n - 1];
            let next = steps.get(n);
            let during_swing = next.filter(|step| at > step.lift);
            let until = during_swing.map_or(at, |step| step.lift);
            let toe_off = stance_contact(&self.shoes[side], self.size_ratio, landed, until);
            let (_, active, u) = swing(steps, at);
            let (ankle, turn, basis) = if let Some(step) = active
                && let Some(curve) = step.swing
            {
                let (ankle, turn) = curve.at(&self.shoes[side], u, step.clearance);
                (ankle, turn, curve.direction.at(u))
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
            let fade = if inclined {
                1.0
            } else {
                ease(((at - self.starts).seconds() / FOOT_BLEND_SECONDS) as f32)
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

pub(crate) fn sole_samples(quad: [Vec3; 4]) -> impl Iterator<Item = Vec3> {
    (0..5).flat_map(move |x| {
        (0..7).map(move |y| {
            let u = x as f32 / 4.0;
            let v = y as f32 / 6.0;
            mix(mix(quad[0], quad[2], u), mix(quad[1], quad[3], u), v)
        })
    })
}

fn shoe_contact(shoe: &Shoe, ratio: Vec3, plant: &Plant, phase: f32) -> (Vec3, Turn) {
    if phase < 0.0 || plant.level {
        return (plant.ankle, turn_after(plant.basis, shoe.idle.turn));
    }
    let (phase, ball) = if plant.descends {
        const SETTLE: f32 = 0.24;
        let phase = if phase < SETTLE {
            shoe.ball_landing + (shoe.transfer - shoe.ball_landing) * ease(phase / SETTLE)
        } else {
            shoe.transfer + (1.0 - shoe.transfer) * (phase - SETTLE) / (1.0 - SETTLE)
        };
        (phase, 1.0)
    } else {
        (phase, pivot_share(phase, shoe.transfer))
    };
    let roll = Shoe::sample(&shoe.stance, phase);
    let idle_pivot = mix(shoe.idle.heel, shoe.planted_ball, ball);
    roll_about(
        shoe,
        ratio,
        plant,
        roll,
        mix(roll.heel, roll.ball, ball),
        idle_pivot,
    )
}

fn stance_contact(shoe: &Shoe, ratio: Vec3, step: &FootStep, at: Tick) -> (Vec3, Turn) {
    if step.terminal && step.at.descends {
        let settle = ease((at - step.land).seconds() as f32 / 0.18);
        settling_contact(shoe, ratio, &step.at, settle)
    } else {
        let phase = if step.terminal || step.roll_until == step.land {
            -1.0
        } else {
            (at - step.land).0 as f32 / (step.roll_until - step.land).0.max(1) as f32
        };
        shoe_contact(shoe, ratio, &step.at, phase)
    }
}

fn roll_about(
    shoe: &Shoe,
    ratio: Vec3,
    plant: &Plant,
    roll: Roll,
    pivot: Vec3,
    idle_pivot: Vec3,
) -> (Vec3, Turn) {
    let mut shift = sub(sub(roll.ankle, pivot), sub(shoe.idle.ankle, idle_pivot));
    shift[2] = roll.ankle[2]
        - roll.floor[0].min(roll.floor[1])
        - (shoe.idle.ankle[2] - shoe.idle.floor[0].min(shoe.idle.floor[1]));
    let shift = std::array::from_fn(|i| shift[i] * ratio[i]);
    (
        add(plant.ankle, rotate(plant.basis, shift)),
        turn_after(plant.basis, roll.turn),
    )
}

fn settling_contact(shoe: &Shoe, ratio: Vec3, plant: &Plant, share: f32) -> (Vec3, Turn) {
    let first = Shoe::sample(&shoe.stance, shoe.ball_landing);
    let roll = Shoe::sample(&[first, shoe.idle], share);
    roll_about(shoe, ratio, plant, roll, roll.ball, shoe.idle.ball)
}

fn landing_contact(shoe: &Shoe, ratio: Vec3, plant: &Plant, terminal: bool) -> (Vec3, Turn) {
    if terminal && plant.descends {
        settling_contact(shoe, ratio, plant, 0.0)
    } else {
        shoe_contact(shoe, ratio, plant, if terminal { -1.0 } else { 0.0 })
    }
}

fn pivot_share(phase: f32, transfer: f32) -> f32 {
    ease((phase - transfer + 0.045) / 0.09)
}

fn lift_shape(u: f32) -> f32 {
    (std::f32::consts::PI * u).sin().powi(2)
}

fn swing(steps: &[FootStep], tick: Tick) -> (&Plant, Option<&FootStep>, f32) {
    let n = steps.partition_point(|step| step.land <= tick).max(1);
    let plant = &steps[n - 1].at;
    if let Some(next) = steps.get(n).filter(|next| tick > next.lift) {
        let share = (tick - next.lift).0 as f32 / (next.land - next.lift).0.max(1) as f32;
        (plant, Some(next), share)
    } else {
        (plant, None, 0.0)
    }
}

fn surface(steps: &[FootStep], tick: Tick) -> f32 {
    let (a, b, u) = swing(steps, tick);
    b.map_or(a.sole[2], |b| {
        let progress = if b.at.descends { u / 0.76 } else { u };
        a.sole[2] + (b.at.sole[2] - a.sole[2]) * ease(progress)
    })
}

fn heading(front: Vec3, direction: Vec3, fallback: Turn) -> Turn {
    if direction[0].abs() + direction[1].abs() < 1e-5 {
        fallback
    } else {
        turn_around(
            [0.0, 0.0, 1.0],
            direction[1].atan2(direction[0]) - front[1].atan2(front[0]),
        )
    }
}

fn ease(value: f32) -> f32 {
    let u = value.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}
