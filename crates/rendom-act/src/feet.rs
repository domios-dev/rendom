//! A planned walk has immutable foot contacts. Its clock can be saved independently.

use crate::order::refused;
use crate::walk::Walk;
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
use serde::Serialize;

const EDGE_STEP: f32 = 0.50;
pub(crate) const WEIGHT_SHIFT_SECONDS: f64 = 0.18;
pub(crate) const RELEASE_SECONDS: f64 = 0.18;
const SETTLE_SECONDS: f64 = 0.36;

pub(crate) fn settled_end(arrival: Tick, film_end: Tick) -> Tick {
    // Let a cut trim the release, but still refuse an arrival beyond the film.
    arrival.max((arrival + Tick::from_seconds(SETTLE_SECONDS)).min(film_end))
}

#[derive(Debug)]
pub(crate) struct Walker {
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
    shoes: [Shoe; 2],
    pelvis: Pelvis,
    stance_lift: f32,
    reach: f32,
    limbs: [Name; 2],
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct Plant {
    ankle: Vec3,
    basis: Turn,
    pub(crate) sole: Vec3,
    pub(crate) ground: ObjectId,
    pub(crate) anchor: Vec3,
    #[serde(skip)]
    pub(crate) support: WorldBox,
    #[serde(skip)]
    pub(crate) footprint: [Vec3; 7],
    chosen_at: Tick,
    level: bool,
    descends: bool,
}

#[derive(Debug, Serialize)]
struct FootStep {
    land: Tick,
    lift: Tick,
    at: Plant,
    clearance: Clearance,
    strength: f32,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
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

impl Shoe {
    fn sample(poses: &[Roll], phase: f32) -> Roll {
        let last = poses.len() - 1;
        let x = phase.clamp(0.0, 1.0) * last as f32;
        let i = x as usize;
        let u = x - i as f32;
        let (a, b) = (poses[i], poses[(i + 1).min(last)]);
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

    fn swing_at(
        &self,
        u: f32,
        from: (Vec3, Turn),
        to: (Vec3, Turn),
        basis: Turn,
        scale: Vec3,
        clearance: Clearance,
    ) -> (Vec3, Turn) {
        let raw = Self::sample(&self.swing, u);
        let (first, last) = (self.swing[0], self.swing[self.swing.len() - 1]);
        let world_delta = |delta: Vec3| rotate(basis, std::array::from_fn(|i| delta[i] * scale[i]));
        let span = world_delta(add(sub(last.ankle, first.ankle), self.swing_travel));
        let shift = sub(sub(to.0, from.0), span);
        let point = |phase: f32, source: Vec3| {
            let travelled = add(
                sub(source, first.ankle),
                self.swing_travel.map(|x| x * phase),
            );
            add(
                add(from.0, world_delta(travelled)),
                shift.map(|x| x * ease(phase)),
            )
        };
        let mut ankle = point(u, raw.ankle);
        let departure = clearance.lift_phase(u);
        if departure != u {
            ankle[2] = point(departure, Self::sample(&self.swing, departure).ankle)[2];
        }
        // Ease the vertical approach into support over the last part of the
        // swing. The swing clock, horizontal path and heel pitch stay intact.
        const APPROACH: f32 = 0.22;
        if u > 1.0 - APPROACH {
            let left = (1.0 - u) / APPROACH;
            let slowed = 1.0 - APPROACH * left * (0.25 + 0.75 * left * (2.0 - left));
            ankle[2] = point(slowed, Self::sample(&self.swing, slowed).ankle)[2];
        }
        ankle[2] += clearance.at(u);
        let [x, y, z, w] = slerp(first.turn, last.turn, u);
        let roll = turn_after([-x, -y, -z, w], raw.turn);
        (ankle, turn_after(slerp(from.1, to.1, u), roll))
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
    starts: Tick,
    first_lift: Tick,
    first_land: Tick,
    weight_shift: Vec3,
    phase_adjustments: Vec<(Tick, f32)>,
    initial_ground: f32,
    idle_lift: f32,
    stance_lift: f32,
    size_ratio: Vec3,
    mesh_middle: Vec3,
    pelvis: Pelvis,
    shoes: [Shoe; 2],
    height: Vec<(Tick, f32, f32)>,
    speed_ratio: f32,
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
        let reach = (0.20 * space.size[2]).max(0.06);
        let pelvis = Pelvis::from_clips(&skeleton, &rig, stand, walk);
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
            shoes,
            pelvis,
            stance_lift,
            reach,
            limbs,
        }))
    }

    pub fn speed(&self) -> f32 {
        self.speed
    }

    pub fn check_turns(&self, points: &[Vec3], turn: Turn) -> Result<(), Error> {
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
                return Err(refused(
                    "act.turn_required",
                    "a turn greater than 60 degrees needs a separate turn between planted steps",
                    "split the walk and face the new direction with stand, or give gentler waypoints",
                ));
            }
            previous = direction;
        }
        Ok(())
    }

    fn steps_for(&self, distance: f32) -> usize {
        if distance <= 0.0 {
            return 0;
        }
        let nominal = self.step_m.clamp(0.06, self.reach);
        (distance / nominal + 1.0 - 2.0 * EDGE_STEP)
            .round()
            .max(1.0) as usize
    }

    pub fn pace_limit(&self, distance: f32) -> f32 {
        if distance <= 0.0 {
            return f32::INFINITY;
        }
        let intervals = self.steps_for(distance) as f32 - 1.0 + 2.0 * EDGE_STEP;
        let stride = distance / intervals;
        // A shorter stride has a slower maximum pace instead of a faster cycle.
        stride / self.phase_step
    }

    pub fn plan<'solid>(
        &self,
        walk: &Walk,
        starts: Tick,
        base: Base,
        size: Vec3,
        actor: ObjectId,
        snap_contact: impl Fn(Tick) -> Tick,
        mut world: impl FnMut(Tick) -> Result<Here<'solid>, Error>,
    ) -> Result<Footwork, Error> {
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
        let steps = self.steps_for(distance);
        let intervals = (steps as f32 - 1.0 + 2.0 * EDGE_STEP).max(1.0);
        let distance_step = (distance / intervals).max(0.01);
        let step_m = distance_step;
        if steps > 14_400 {
            return Err(refused(
                "act.too_long",
                "the walk needs more than 14,400 footfalls",
                "split the walk",
            ));
        }
        let initial_world = world(starts)?;
        let ground =
            |here: &Here<'_>, place: Vec3, rise: f32, drop: f32| -> Result<Option<Touch>, Error> {
                here.ground_below(add(place, [0.0, 0.0, rise]), rise + drop, actor)
            };
        let initial_surface = add(base.place, [0.0, 0.0, -0.5 * size[2]]);
        let missed = |place| {
            refused(
                "act.no_ground",
                format!("no support for a foot at {place:?}"),
                "add a solid floor or a reachable waypoint",
            )
        };
        let scale_z = size[2] / self.mesh_size[2];
        let initial_ground = ground(&initial_world, initial_surface, 0.25, 0.35)?
            .map_or(initial_surface[2], |hit| hit.place[2]);
        let plant = |foot: usize,
                     path_tick: Tick,
                     chosen_at: Tick,
                     here: &Here<'_>,
                     initial: bool,
                     reach_share: f32,
                     drop_from: Option<f32>|
         -> Result<Plant, Error> {
            let motion = walk.motion(path_tick);
            let turn = if initial {
                base.turn
            } else {
                heading(self.rig.forward, motion.direction, base.turn)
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
                motion.place,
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
                    motion.place,
                    turn,
                    size,
                    self.mesh_middle,
                    self.mesh_size,
                )
            };
            let heel = world_patch(shoe.heel);
            let ball = world_patch(shoe.ball);
            let mut landing = None;
            let reach = 0.12 * step_m;
            let nominal = ground(
                here,
                [flat[0], flat[1], flat[2].max(initial_ground)],
                0.30,
                0.45,
            )?;
            let descending = drop_from
                .zip(nominal.as_ref())
                .is_some_and(|(from, hit)| from - hit.place[2] > 0.025);
            let offsets: &[(f32, f32)] = if initial {
                &[(0.0, 0.0)]
            } else if descending && reach_share > 0.0 {
                &[
                    (-reach, 0.0),
                    (0.0, 0.0),
                    (-reach, 0.035),
                    (-reach, -0.035),
                    (0.0, 0.035),
                    (0.0, -0.035),
                    (reach, 0.0),
                    (reach, 0.035),
                    (reach, -0.035),
                ]
            } else {
                &[
                    (0.0, 0.0),
                    (reach, 0.0),
                    (-reach, 0.0),
                    (0.0, 0.035),
                    (0.0, -0.035),
                    (reach, 0.035),
                    (reach, -0.035),
                    (-reach, 0.035),
                    (-reach, -0.035),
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
                let centre = ground(here, position(flat), 0.30, 0.45)?;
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
                let footprint =
                    [quad[0], quad[1], quad[2], quad[3], heel, ball, flat].map(position);
                let mut samples = Vec::with_capacity(35);
                for patch in [heel, ball].into_iter().chain(interior) {
                    let hit = ground(here, position(patch), 0.30, 0.45)?;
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
                        - (high.up[0] * (xy[0] - high.place[0])
                            + high.up[1] * (xy[1] - high.place[1]))
                            / high.up[2];
                    high.place = [xy[0], xy[1], z];
                } else {
                    // When a shoe straddles supports, keep it level at the highest one.
                    high.up = [0.0, 0.0, 1.0];
                }
                if same {
                    if !descending || drop_from.is_some_and(|from| from - high.place[2] > 0.025) {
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
                descends: !level && drop_from.is_some_and(|from| from - hit.place[2] > 0.025),
            })
        };
        let starts_at = |foot| {
            Ok::<_, Error>(vec![FootStep {
                land: starts,
                lift: starts,
                at: plant(foot, starts, starts, &initial_world, true, 0.0, None)?,
                clearance: Clearance::default(),
                strength: 0.0,
            }])
        };
        let mut contacts = [starts_at(0)?, starts_at(1)?];
        let mut phase_adjustments = vec![(starts, 0.0)];
        let mut speed_ratio = 1.0_f32;
        for i in 0..=steps {
            if steps == 0 {
                break;
            }
            let foot = (self.first_foot + i) % 2;
            let capture_swing = self.shoes[foot].swing_share * 2.0;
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
            let capture_lift = land - Tick::from_seconds(f64::from(self.shoes[foot].swing_seconds));
            let mut lift = if i == steps {
                let ready = contacts[1 - foot].last().unwrap().land.max(capture_lift);
                land = snap_contact(
                    ready + Tick::from_seconds(f64::from(self.shoes[foot].swing_seconds)),
                );
                ready
            } else if i == 0 {
                capture_lift.max(contacts[foot].last().unwrap().land)
            } else if i < 2 || i + 2 >= steps {
                regular_lift
                    .min(capture_lift)
                    .max(contacts[1 - foot].last().unwrap().land)
            } else {
                regular_lift.max(contacts[foot].last().unwrap().land)
            };
            land = land.max(snap_contact(lift + ROW_STEP));
            if i < steps {
                let delta = landing_distance - walk.motion(land).distance;
                phase_adjustments.push((land, delta * self.phase_step / distance_step));
            }
            let terminal = i + 1 >= steps;
            let previous = &contacts[foot].last().unwrap().at;
            let standing_z = contacts[1 - foot].last().unwrap().at.sole[2];
            let landing_world = world(land)?;
            let at = plant(
                foot,
                if terminal { ends } else { land },
                land,
                &landing_world,
                false,
                if terminal {
                    0.0
                } else if i == 0 {
                    0.50
                } else {
                    1.0
                },
                Some(standing_z.max(previous.sole[2])),
            )?;
            if at.descends && i > 0 {
                let standing = contacts[1 - foot].last().unwrap().land + ROW_STEP;
                let release = (lift - Tick::from_seconds(0.10)).max(standing);
                lift = release.min(lift);
            }
            let shoe = &self.shoes[foot];
            let ratio = std::array::from_fn(|axis| size[axis] / self.mesh_size[axis]);
            let from = shoe_contact(
                shoe,
                ratio,
                previous,
                if contacts[foot].len() == 1 { -1.0 } else { 1.0 },
            );
            let into = landing_contact(shoe, ratio, &at, terminal);
            let basis = slerp(previous.basis, at.basis, 0.5);
            let direction = walk.motion(land).direction;
            let foot_length = dot(self.rig.forward, sub(shoe.idle.ball, shoe.idle.heel)).abs();
            let radius = (size[2] * 0.020).clamp(0.025, 0.055);
            let shoe_cap = Capsule {
                radius,
                height: 2.0 * radius,
            };
            let sole_offset = (at.ankle[2] - at.sole[2]).max(0.0);
            let toe = |u, raise| {
                let ankle = shoe.swing_at(u, from, into, basis, ratio, raise).0;
                add(
                    ankle,
                    [
                        direction[0] * foot_length * 0.6,
                        direction[1] * foot_length * 0.6,
                        -sole_offset + 0.012,
                    ],
                )
            };
            let mut clearance = Clearance {
                soft_departure: at.descends,
                lip: if at.descends {
                    (0.19 * (standing_z.max(previous.sole[2]) - at.sole[2])).min(0.024)
                } else {
                    0.0
                },
                ..Clearance::default()
            };
            for segment in 1..16 {
                let u = segment as f32 / 16.0;
                let at = toe(u, Clearance::default());
                if let Some(hit) = ground(&landing_world, at, 0.26, 0.06)? {
                    let needed = (hit.place[2] + 0.008 - at[2]).max(0.0) / lift_shape(u).max(0.18);
                    clearance.arc = clearance.arc.max(needed);
                }
            }
            // The heel can still be over a tread after the toe clears it.
            // Check the skinned underside and rim along the captured swing.
            let lower = initial_ground.min(previous.sole[2]).min(at.sole[2]);
            let forward = [direction[0], direction[1], 0.0];
            for segment in 1..48 {
                let u = segment as f32 / 48.0;
                let shape = clearance.edge_shape(u);
                let padding = (0.09 * shape).min(0.014);
                let raw = Shoe::sample(&shoe.swing, u);
                let (ankle, turn) = shoe.swing_at(
                    u,
                    from,
                    into,
                    basis,
                    ratio,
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
                        if let Some(hit) = ground(&landing_world, point, 0.26, 0.03)?
                            && hit.place[2] > lower + 0.01
                        {
                            let needed = (hit.place[2] + 0.008 * shape - point[2]).max(0.0) / shape;
                            clearance.edge = clearance.edge.max(needed);
                        }
                    }
                }
            }
            // Sweep the middle arc. The contact ends use the planted sole and heel/ball pivot.
            for segment in 3..=12 {
                let u = segment as f32 / 16.0;
                let v = (segment + 1) as f32 / 16.0;
                while let Some(hit) = landing_world.sweep_ignoring(
                    shoe_cap,
                    toe(u, clearance),
                    toe(v, clearance),
                    actor,
                )? {
                    clearance.arc += 0.025;
                    if clearance.at(0.5) > 0.18 {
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
            // If that curve cannot fit the requested time, the caller slows the walk.
            if i == steps {
                let descent = (previous.sole[2] - at.sole[2]).max(0.0);
                let extra = (descent + clearance.edge) / 0.6;
                land = snap_contact(land + Tick::from_seconds(f64::from(extra)));
                if land != at.chosen_at {
                    let touchdown_world = world(land)?;
                    let touchdown = plant(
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
            let dt = (land - lift).seconds() as f32 / 96.0;
            if dt > 0.0 && shoe.swing_peak > 0.0 {
                let mut last = from.0;
                for sample in 1..=96 {
                    let u = sample as f32 / 96.0;
                    let here = shoe.swing_at(u, from, into, basis, ratio, clearance).0;
                    let displacement = sub(here, last);
                    let speed = dot(displacement, displacement).sqrt() / dt;
                    speed_ratio = speed_ratio.max(speed / (1.3 * shoe.swing_peak));
                    last = here;
                }
            }
            let speed = walk.motion(land).speed;
            contacts[foot].push(FootStep {
                land,
                lift,
                at,
                clearance,
                strength: (speed / self.speed).clamp(0.12, 1.0),
            });
        }
        let first = contacts[self.first_foot].get(1);
        let first_lift = first.map_or(starts, |step| step.lift);
        let first_land = first.map_or(starts, |step| step.land);
        let facing = heading(self.rig.forward, walk.motion(starts).direction, base.turn);
        let forward = rotate(facing, self.rig.forward);
        let lateral = [-forward[1], forward[0], 0.0];
        let standing = contacts[1 - self.first_foot][0].at.ankle;
        let shift = (dot(sub(standing, base.place), lateral) * 0.35).clamp(-0.045, 0.045);
        let weight_shift = lateral.map(|x| x * shift);
        let radius = size[0].hypot(size[1]) * 0.5;
        let margin = (size[2] * 0.10).min(0.18);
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
        let mut footwork = Footwork {
            stand: self.stand,
            walk: self.walk,
            forward: self.rig.forward,
            phase_step: self.phase_step,
            first_phase: self.first_phase,
            distance_step,
            starts,
            first_lift,
            first_land,
            weight_shift,
            phase_adjustments,
            initial_ground,
            idle_lift: initial_ground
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
                )[2],
            stance_lift: self.stance_lift,
            size_ratio: std::array::from_fn(|i| size[i] / self.mesh_size[i]),
            mesh_middle: self.mesh_middle,
            pelvis: self.pelvis.clone(),
            shoes: self.shoes.clone(),
            height: Vec::new(),
            speed_ratio,
            legs: {
                let [left, right] = contacts;
                [
                    (self.limbs[0].clone(), left),
                    (self.limbs[1].clone(), right),
                ]
            },
        };
        if footwork.speed_ratio <= 1.0 {
            footwork.filter_height(walk, base);
        }
        Ok(footwork)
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

    pub fn base(&self, walk: &Walk, mut base: Base, tick: Tick) -> Base {
        let motion = walk.motion(tick);
        let join =
            ease((tick - self.starts).0 as f32 / (self.first_land - self.starts).0.max(1) as f32);
        let weight = ease(motion.speed / walk.peak_speed().max(0.01)).min(join);
        let turn = heading(self.forward, motion.direction, base.turn);
        base.turn = slerp(
            base.turn,
            turn,
            ease((tick - self.starts).seconds() as f32 / 0.25),
        );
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
        let before = ease((tick - self.starts).0 as f32 / shift_time.0.max(1) as f32);
        let after = ease(
            (tick - self.first_lift).0 as f32 / (self.first_land - self.first_lift).0.max(1) as f32,
        );
        self.weight_shift.map(|axis| axis * before * (1.0 - after))
    }

    fn filter_height(&mut self, walk: &Walk, entry: Base) {
        // Film planning has the whole route. The horizontal spring previews 75 ms
        // and the height spring samples 12 rows ahead. The reach ceiling's reverse
        // pass can propagate a lower constraint back through the remaining route.
        let ends = self.ends().max(walk.ends()) + Tick::from_seconds(0.30);
        let initial_z = walk.motion(self.starts).place[2];
        let mut at = self.starts;
        let mut targets = Vec::new();
        let mut advance = 0.0_f32;
        let mut advance_rate = 0.0_f32;
        let distance = walk.motion(walk.ends()).distance;
        let mut previous = at;
        let uneven = self
            .legs
            .iter()
            .flat_map(|(_, steps)| steps)
            .any(|step| (step.at.sole[2] - self.initial_ground).abs() > 0.01);
        let reach_share = if uneven { 0.998 } else { 0.997 };
        let sample = |at| {
            let mut base = self.base(walk, entry, at);
            let motion = walk.motion(at);
            let heights = self.legs.each_ref().map(|(_, steps)| surface(steps, at));
            let terrain = (heights[0] + heights[1]) * 0.5 - self.initial_ground;
            let walk_clip = base.clips[1];
            base.place[2] =
                initial_z + terrain + self.idle_lift + self.stance_lift * walk_clip.weight;
            let bound =
                0.18 * ease(motion.distance / 0.2) * ease((distance - motion.distance) / 0.2);
            let goals = self.goals(at);
            let legs = self.pelvis.at(walk_clip.time, walk_clip.weight);
            let shift = self.start_shift(at);
            let performer = &*self;
            let candidate = move |d: f32| {
                let mut pose = base;
                let place = walk.point_at_distance(motion.distance + d);
                let place = add(place, shift);
                pose.place[..2].copy_from_slice(&place[..2]);
                performer.body_height(pose, at, &legs, &goals, reach_share)
            };
            (base.place[2], bound, candidate)
        };
        loop {
            let (z, bound, candidate) = sample(at);
            let preview = (at + Tick::from_seconds(0.075)).min(ends);
            let (_, preview_bound, predicted) = sample(preview);
            let requested = [-1.0_f32, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0]
                .into_iter()
                .map(|share| {
                    let distance = share * preview_bound;
                    let (wish, ceiling) = predicted(distance);
                    (distance, (wish - ceiling).max(0.0) + 0.10 * distance.abs())
                })
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map_or(0.0, |choice| choice.0);
            let dt = (at - previous).seconds() as f32;
            let drift = advance - requested;
            let response = (advance_rate + 23.0 * drift) * dt;
            let decay = (-23.0 * dt).exp();
            advance = (requested + (drift + response) * decay).clamp(-bound, bound);
            advance_rate = (advance_rate - 23.0 * response) * decay;
            let (desired, ceiling) = candidate(advance);
            targets.push((at, z + desired, z + ceiling, advance));
            if at == ends {
                break;
            }
            previous = at;
            at = (at + ROW_STEP).min(ends);
        }

        // Every planted ankle must remain within reach. Spread a drop in the
        // reachable pelvis height before touchdown rather than dropping at contact.
        const VERTICAL_RATE: f32 = 0.60;
        for i in 1..targets.len() {
            let dt = (targets[i].0 - targets[i - 1].0).seconds() as f32;
            targets[i].2 = targets[i].2.min(targets[i - 1].2 + VERTICAL_RATE * dt);
        }
        for i in (0..targets.len() - 1).rev() {
            let dt = (targets[i + 1].0 - targets[i].0).seconds() as f32;
            targets[i].2 = targets[i].2.min(targets[i + 1].2 + VERTICAL_RATE * dt);
        }

        // Solve the critically damped spring against the known support target.
        // Its response is anticipated so the filter does not lift a foot at touchdown.
        const FREQUENCY: f32 = 19.0;
        const LEAD_ROWS: usize = 12;
        let mut height = initial_z.min(targets[0].2);
        let mut velocity = 0.0_f32;
        self.height.reserve_exact(targets.len());
        self.height.push((self.starts, height, 0.0));
        for (i, &(at, _, ceiling, advance)) in targets.iter().enumerate().skip(1) {
            let dt = (at - targets[i - 1].0).seconds() as f32;
            let (_, desired, predicted_limit, _) = targets[(i + LEAD_ROWS).min(targets.len() - 1)];
            let target = desired.min(predicted_limit);
            let drift = height - target;
            let response = (velocity + FREQUENCY * drift) * dt;
            let decay = (-FREQUENCY * dt).exp();
            let next_height = target + (drift + response) * decay;
            let next_velocity = (velocity - FREQUENCY * response) * decay;
            height = next_height.min(ceiling);
            velocity = if next_height <= ceiling {
                next_velocity
            } else {
                next_velocity.min(0.0)
            };
            self.height.push((at, height, advance));
        }
    }

    fn body_height(
        &self,
        base: Base,
        at: Tick,
        legs: &[LegPose; 2],
        goals: &[LimbGoal; 2],
        reach_share: f32,
    ) -> (f32, f32) {
        let world = |p: Vec3| {
            add(
                base.place,
                rotate(
                    base.turn,
                    std::array::from_fn(|axis| {
                        (p[axis] - self.mesh_middle[axis]) * self.size_ratio[axis]
                    }),
                ),
            )
        };
        let length = |v| dot(v, v).sqrt();
        let mut desired = f32::NEG_INFINITY;
        let mut reach = f32::INFINITY;
        for (i, leg) in legs.into_iter().enumerate() {
            let (hip, knee, ankle) = (world(leg.hip), world(leg.knee), world(leg.ankle));
            let delta = sub(hip, goals[i].target);
            let across = dot([delta[0], delta[1], 0.0], delta);
            let offset = |span: f32| (span * span - across).max(0.0).sqrt() - delta[2];
            let longest = (length(sub(hip, knee)) + length(sub(knee, ankle))) * reach_share;
            let (_, moving, u) = swing(&self.legs[i].1, at);
            let support = moving.map_or(1.0, |_| 1.0 - ease(u.min(1.0 - u) / 0.035));
            reach = reach.min(offset(longest));
            if support > 0.0 {
                desired = desired.max(offset(length(sub(hip, ankle))) * support);
            }
        }
        let desired = if desired.is_finite() { desired } else { 0.0 };
        (desired.clamp(-0.10, 0.15) * goals[0].weight, reach)
    }

    pub fn goals(&self, at: Tick) -> [LimbGoal; 2] {
        std::array::from_fn(|side| {
            let (name, steps) = &self.legs[side];
            let n = steps.partition_point(|step| step.land <= at).max(1);
            let landed = &steps[n - 1];
            let next = steps.get(n);
            let phase = next.map_or(0.0, |step| {
                (at - landed.land).0 as f32 / (step.lift - landed.land).0.max(1) as f32
            });
            let mut toe_off = self.contact(
                side,
                &landed.at,
                if next.is_some() && n > 1 { phase } else { -1.0 },
            );
            if next.is_none() && landed.at.descends {
                let shoe = &self.shoes[side];
                let settle = ease((at - landed.land).seconds() as f32 / 0.18);
                toe_off = settling_contact(shoe, self.size_ratio, &landed.at, settle);
            }
            let (ankle, turn) = match swing(steps, at) {
                (_, Some(step), u) => {
                    let heel_strike = landing_contact(
                        &self.shoes[side],
                        self.size_ratio,
                        &step.at,
                        n + 1 == steps.len(),
                    );
                    self.shoes[side].swing_at(
                        u,
                        toe_off,
                        heel_strike,
                        slerp(landed.at.basis, step.at.basis, 0.5),
                        self.size_ratio,
                        step.clearance,
                    )
                }
                _ => toe_off,
            };
            let basis = next.map_or(landed.at.basis, |step| {
                let (_, active, u) = swing(steps, at);
                if active.is_some() {
                    slerp(landed.at.basis, step.at.basis, u)
                } else {
                    landed.at.basis
                }
            });
            let forward = rotate(basis, self.forward);
            let knee = add(ankle, [0.8 * forward[0], 0.8 * forward[1], 0.36]);
            let start_support = &steps[0].at;
            let inclined = rotate(start_support.basis, [0.0, 0.0, 1.0])[2] < 0.998;
            let fade = if inclined {
                1.0
            } else {
                ease((at - self.starts).seconds() as f32 / 0.10)
            };
            LimbGoal {
                limb: name.clone(),
                target: ankle,
                turn: Some(turn),
                pole: Some(knee),
                weight: fade,
            }
        })
    }

    fn contact(&self, side: usize, plant: &Plant, phase: f32) -> (Vec3, Turn) {
        shoe_contact(&self.shoes[side], self.size_ratio, plant, phase)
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
