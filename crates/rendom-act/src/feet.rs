//! A planned walk has immutable foot contacts. Its clock can be saved independently.

use crate::order::refused;
use crate::walk::Walk;
use rendom_core::math::{
    Turn, Vec3, add, cross, dot, mix, normalize, rotate, slerp, sub, turn_after, turn_around,
};
use rendom_core::{Error, Name, ObjectId, Tick};
use rendom_mesh::{
    ClipSample, GaitLeg, GaitRig, Mesh, Skeleton, bone_rotation, mesh_to_world_point,
    safe_mesh_size,
};
use rendom_scene::{Base, ClipShare, LimbGoal, ROW_STEP, WorldBox};
use rendom_solid::{Capsule, Here, Touch};
use serde::Serialize;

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
struct Plant {
    ankle: Vec3,
    basis: Turn,
    sole: Vec3,
    ground: ObjectId,
}

#[derive(Debug, Serialize)]
struct FootStep {
    land: Tick,
    lift: Tick,
    at: Plant,
    apex: f32,
    strength: f32,
}

#[derive(Clone, Copy, Debug, Serialize)]
struct Roll {
    ankle: Vec3,
    turn: Turn,
    heel: Vec3,
    ball: Vec3,
}

#[derive(Clone, Debug, Serialize)]
struct Shoe {
    idle: Roll,
    stance: Vec<Roll>,
    sole_outline: [Vec3; 4],
}

impl Shoe {
    fn sample(&self, phase: f32) -> Roll {
        let last = self.stance.len() - 1;
        let x = phase.clamp(0.0, 1.0) * last as f32;
        let i = x as usize;
        let u = x - i as f32;
        let (a, b) = (self.stance[i], self.stance[(i + 1).min(last)]);
        Roll {
            ankle: mix(a.ankle, b.ankle, u),
            turn: slerp(a.turn, b.turn, u),
            heel: mix(a.heel, b.heel, u),
            ball: mix(a.ball, b.ball, u),
        }
    }

    fn flat_height(&self) -> Option<f32> {
        self.stance
            .iter()
            .filter(|pose| (pose.heel[2] - pose.ball[2]).abs() <= 0.01)
            .map(|pose| pose.heel[2].min(pose.ball[2]))
            .min_by(f32::total_cmp)
    }
}

struct ShoeProbe {
    skin: Skeleton,
    ball: Vec<bool>,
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
        Some(Self {
            ball,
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
        Roll {
            ankle: std::array::from_fn(|axis| matrix[3][axis] as f32),
            turn: bone_rotation(&std::array::from_fn(|row| {
                std::array::from_fn(|col| matrix[col][row] as f32)
            })),
            heel: lowest(false),
            ball: lowest(true),
        }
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
    speed: f32,
    phase_step: f32,
    first_phase: f32,
    distance_step: f32,
    forward: Vec3,
    starts: Tick,
    initial_ground: f32,
    idle_lift: f32,
    stance_lift: f32,
    size_ratio: Vec3,
    mesh_middle: Vec3,
    pelvis: Pelvis,
    shoes: [Shoe; 2],
    legs: [(Name, Vec<FootStep>); 2],
}

pub(crate) struct Footfall {
    pub tick: Tick,
    pub foot: u32,
    pub place: Vec3,
    pub ground: ObjectId,
    pub strength: f32,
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
        let rig = GaitRig::from_skeleton(&skeleton).ok_or_else(missing)?;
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
            let probe = ShoeProbe::new(&skeleton, leg, rig.forward).ok_or_else(missing)?;
            let ankle = leg.chain[2];
            let idle = probe.sample(&skeleton, ankle, stand, 0.0, false);
            let neutral = probe.skin.skin(&skeleton.bones_at(stand, 0.0, false));
            let (mut low, mut high) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
            for p in neutral.places {
                for axis in 0..3 {
                    low[axis] = low[axis].min(p[axis]);
                    high[axis] = high[axis].max(p[axis]);
                }
            }
            let sole_outline = [
                [low[0] - 0.01, low[1] - 0.025, low[2]],
                [low[0] - 0.01, high[1] + 0.025, low[2]],
                [high[0] + 0.01, low[1] - 0.025, low[2]],
                [high[0] + 0.01, high[1] + 0.025, low[2]],
            ];
            let contact = &gait.contacts[side][0];
            let count = ((contact.lifts - contact.lands) * 120.0).ceil().max(1.0) as usize;
            let stance = (0..=count)
                .map(|i| {
                    let t =
                        contact.lands + (contact.lifts - contact.lands) * i as f32 / count as f32;
                    probe.sample(&skeleton, ankle, walk, t, true)
                })
                .collect();
            Ok::<_, Error>(Shoe {
                idle,
                stance,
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
                    .map(|z| (shoe.idle.heel[2].min(shoe.idle.ball[2]) - z) * scale_z)
            })
            .fold(0.0, f32::max);
        let reach = (0.24 * space.size[2]).max(0.06);
        let pelvis = Pelvis::from_clips(&skeleton, &rig, stand, walk);
        Ok(Some(Self {
            stand: stand as u32,
            walk: walk as u32,
            rig,
            speed: gait.speed * fact_scale,
            step_m: gait.step_length * fact_scale,
            phase_step: gait.duration / gait.contacts.iter().map(Vec::len).sum::<usize>() as f32,
            first_phase: gait.contacts[0][0].lands.min(gait.contacts[1][0].lands),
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

    pub fn plan(
        &self,
        walk: &Walk,
        starts: Tick,
        base: Base,
        size: Vec3,
        here: &Here<'_>,
        actor: ObjectId,
    ) -> Result<Footwork, Error> {
        let ends = walk.ends();
        let distance = walk.motion(ends).distance;
        let step_m = self.step_m.clamp(0.06, self.reach);
        let steps = (distance / step_m).ceil() as usize;
        if steps > 14_400 {
            return Err(refused(
                "act.too_long",
                "the walk needs more than 14,400 footfalls",
                "split the walk",
            ));
        }
        let ground = |place: Vec3, rise: f32, drop: f32| -> Result<Option<Touch>, Error> {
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
        let initial_ground = ground(initial_surface, 0.25, 0.35)?
            .ok_or_else(|| missed(initial_surface))?
            .place[2];
        let plant = |foot: usize, at: Tick, initial: bool| -> Result<Plant, Error> {
            let motion = walk.motion(at);
            let turn = if initial {
                base.turn
            } else {
                heading(self.rig.forward, motion.direction, base.turn)
            };
            let ankle = self.stand_ankles[foot];
            let sole_z = self.shoes[foot].idle.heel[2].min(self.shoes[foot].idle.ball[2]);
            let flat = mesh_to_world_point(
                [ankle[0], ankle[1], sole_z],
                motion.place,
                turn,
                size,
                self.mesh_middle,
                self.mesh_size,
            );
            let shoe = self.shoes[foot].idle;
            let travel = rotate(turn, self.rig.forward);
            let world_patch = |local: Vec3| {
                mesh_to_world_point(
                    local,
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
            let offsets: &[f32] = if initial {
                &[0.0]
            } else {
                &[0.0, 0.055, -0.055, 0.11, -0.11, 0.16, -0.16]
            };
            for &offset in offsets {
                let position = |point: Vec3| {
                    [
                        point[0] + travel[0] * offset,
                        point[1] + travel[1] * offset,
                        flat[2].max(initial_ground),
                    ]
                };
                let Some(centre) = ground(position(flat), 0.30, 0.45)? else {
                    continue;
                };
                let (mut low, mut high) = (centre.place[2], centre);
                for patch in [heel, ball]
                    .into_iter()
                    .chain(self.shoes[foot].sole_outline.map(world_patch))
                {
                    if let Some(hit) = ground(position(patch), 0.30, 0.45)? {
                        low = low.min(hit.place[2]);
                        if hit.place[2] > high.place[2] {
                            high = hit;
                        }
                    }
                }
                let uneven = high.place[2] - low;
                let xy = position(flat);
                if high.up[2] > 0.6 {
                    high.place[2] -= (high.up[0] * (xy[0] - high.place[0])
                        + high.up[1] * (xy[1] - high.place[1]))
                        / high.up[2];
                }
                if landing
                    .as_ref()
                    .is_none_or(|(spread, _, _)| uneven < *spread)
                {
                    landing = Some((uneven, xy, high));
                }
                if uneven <= 0.012 {
                    break;
                }
            }
            let (_, flat, hit) = landing.ok_or_else(|| missed(flat))?;
            let axis = cross([0.0, 0.0, 1.0], hit.up);
            let slope = if dot(axis, axis) > 1e-10 {
                turn_around(normalize(axis), hit.up[2].clamp(0.0, 1.0).acos())
            } else {
                rendom_core::math::UPRIGHT
            };
            let lift = rotate(slope, [0.0, 0.0, (ankle[2] - sole_z) * scale_z]);
            Ok(Plant {
                ankle: add([flat[0], flat[1], hit.place[2]], lift),
                basis: turn_after(slope, turn),
                sole: hit.place,
                ground: hit.thing,
            })
        };
        let starts_at = |foot| {
            Ok::<_, Error>(vec![FootStep {
                land: starts,
                lift: starts,
                at: plant(foot, starts, true)?,
                apex: 0.0,
                strength: 0.0,
            }])
        };
        let mut contacts = [starts_at(0)?, starts_at(1)?];
        for i in 0..=steps {
            if steps == 0 {
                break;
            }
            let foot = (self.first_foot + i) % 2;
            let share = |j| j as f32 / (steps + 1) as f32;
            let lift = walk.at_distance(distance * share(i));
            let land = if i == steps {
                ends
            } else {
                walk.at_distance(distance * share(i + 1))
            };
            let ahead = if i + 1 >= steps {
                ends
            } else {
                walk.at_distance(distance * (i as f32 + 1.5) / (steps + 1) as f32)
            };
            let at = plant(foot, ahead, false)?;
            let previous = &contacts[foot].last().unwrap().at;
            let heading = walk.motion(land).direction;
            let mut apex = previous.ankle[2].max(at.ankle[2]) + 0.045;
            for probe in 1..8 {
                let along = probe as f32 / 8.0;
                let sole = mix(previous.sole, at.sole, along);
                for offset in [0.0, 0.10, -0.06] {
                    let toe = add(sole, [heading[0] * offset, heading[1] * offset, 0.0]);
                    if let Some(hit) = ground(toe, 0.27, 0.05)? {
                        apex = apex.max(hit.place[2] + (at.ankle[2] - at.sole[2]) + 0.025);
                    }
                }
            }
            // The ball of the foot travels at the apex. Sweep its volume across the
            // gap so a thin step edge between the ground probes cannot be missed.
            let shoe = self.shoes[foot].idle;
            let toe = (dot(self.rig.forward, sub(shoe.ball, shoe.ankle))).abs();
            let toe = toe * (size[0] / self.mesh_size[0]).max(size[1] / self.mesh_size[1]);
            let toe_x = heading[0] * toe;
            let toe_y = heading[1] * toe;
            let sole_offset = (at.ankle[2] - at.sole[2]).max(0.0);
            let radius = (size[2] * 0.025).clamp(0.025, 0.065);
            let shoe_cap = Capsule {
                radius,
                height: 2.0 * radius,
            };
            let start_apex = apex;
            loop {
                let from = [
                    previous.ankle[0] + toe_x,
                    previous.ankle[1] + toe_y,
                    apex - sole_offset,
                ];
                let to = [at.ankle[0] + toe_x, at.ankle[1] + toe_y, apex - sole_offset];
                let Some(hit) = here.sweep_ignoring(shoe_cap, from, to, actor)? else {
                    break;
                };
                apex += 0.035;
                if apex - start_apex > 0.21 {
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
            let speed = walk.motion(land).speed;
            contacts[foot].push(FootStep {
                land,
                lift,
                at,
                apex,
                strength: (speed / self.speed).clamp(0.12, 1.0),
            });
        }
        Ok(Footwork {
            stand: self.stand,
            walk: self.walk,
            speed: self.speed,
            forward: self.rig.forward,
            phase_step: self.phase_step,
            first_phase: self.first_phase,
            distance_step: (distance / (steps + 1) as f32).max(0.01),
            starts,
            initial_ground,
            idle_lift: initial_ground
                - mesh_to_world_point(
                    [
                        self.mesh_middle[0],
                        self.mesh_middle[1],
                        self.shoes[0].idle.heel[2].min(self.shoes[0].idle.ball[2]),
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
            legs: {
                let [left, right] = contacts;
                [
                    (self.limbs[0].clone(), left),
                    (self.limbs[1].clone(), right),
                ]
            },
        })
    }
}

impl Footwork {
    pub fn slots(&self) -> [u32; 2] {
        [self.stand, self.walk]
    }

    pub fn base(&self, walk: &Walk, mut base: Base, tick: Tick) -> Base {
        let motion = walk.motion(tick);
        let weight = ease((motion.speed / self.speed).min(1.0));
        let turn = heading(self.forward, motion.direction, base.turn);
        base.turn = slerp(
            base.turn,
            turn,
            ease((tick - self.starts).seconds() as f32 / 0.25),
        );
        base.place = motion.place;
        let heights = self.legs.each_ref().map(|(_, steps)| surface(steps, tick));
        let correction = (heights[0] + heights[1]) * 0.5 - self.initial_ground;
        base.place[2] = walk.motion(self.starts).place[2]
            + correction
            + self.idle_lift
            + self.stance_lift * weight;
        let phase =
            self.first_phase + (motion.distance / self.distance_step - 1.0) * self.phase_step;
        base.place[2] += self.body_height(base, tick, phase, weight);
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

    fn body_height(&self, base: Base, at: Tick, phase: f32, weight: f32) -> f32 {
        let legs = self.pelvis.at(phase, weight);
        let goals = self.goals(at);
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
        let mut height = 0.0;
        let mut share = 0.0;
        let mut reach = f32::INFINITY;
        for (i, leg) in legs.into_iter().enumerate() {
            let (hip, knee, ankle) = (world(leg.hip), world(leg.knee), world(leg.ankle));
            let delta = sub(hip, goals[i].target);
            let across = dot([delta[0], delta[1], 0.0], delta);
            let offset = |span: f32| (span * span - across).max(0.0).sqrt() - delta[2];
            let longest = (length(sub(hip, knee)) + length(sub(knee, ankle))) * 0.996;
            let (_, moving, u) = swing(&self.legs[i].1, at);
            let support = moving.map_or(1.0, |_| 1.0 - ease(u.min(1.0 - u) / 0.10));
            if support > 0.0 {
                reach = reach.min(offset(longest) + (1.0 - support) * 0.12);
            }
            height += support * offset(length(sub(hip, ankle)));
            share += support;
        }
        let desired = if share > 0.0 { height / share } else { 0.0 };
        desired.min(reach).clamp(-0.15, 0.15) * goals[0].weight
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
            let toe_off = self.contact(
                side,
                &landed.at,
                if next.is_some() && n > 1 { phase } else { -1.0 },
            );
            let (ankle, turn) = match swing(steps, at) {
                (_, Some(step), u) => {
                    let heel_strike = self.contact(
                        side,
                        &step.at,
                        if n + 1 == steps.len() { -1.0 } else { 0.0 },
                    );
                    let travel = ease(((u - 0.25) / 0.50).clamp(0.0, 1.0));
                    let mut ankle = mix(toe_off.0, heel_strike.0, travel);
                    let apex = step.apex.max(toe_off.0[2]).max(heel_strike.0[2]);
                    ankle[2] = if u < 0.25 {
                        toe_off.0[2] + (apex - toe_off.0[2]) * ease(u * 4.0)
                    } else if u > 0.75 {
                        apex + (heel_strike.0[2] - apex) * ease((u - 0.75) * 4.0)
                    } else {
                        apex
                    };
                    (ankle, slerp(toe_off.1, heel_strike.1, travel))
                }
                _ => toe_off,
            };
            let fade = ease((at - self.starts - ROW_STEP).0 as f32 / ROW_STEP.0 as f32);
            LimbGoal {
                limb: name.clone(),
                target: ankle,
                turn: Some(turn),
                pole: None,
                weight: fade,
            }
        })
    }

    fn contact(&self, side: usize, plant: &Plant, phase: f32) -> (Vec3, Turn) {
        let shoe = &self.shoes[side];
        if phase < 0.0 {
            return (plant.ankle, turn_after(plant.basis, shoe.idle.turn));
        }
        let roll = shoe.sample(phase);
        let ball = ease((roll.heel[2] - roll.ball[2] + 0.004) / 0.008);
        let idle_pivot = mix(shoe.idle.heel, shoe.idle.ball, ball);
        let pivot = mix(roll.heel, roll.ball, ball);
        let shift = sub(sub(roll.ankle, pivot), sub(shoe.idle.ankle, idle_pivot));
        let shift = std::array::from_fn(|i| shift[i] * self.size_ratio[i]);
        (
            add(plant.ankle, rotate(plant.basis, shift)),
            turn_after(plant.basis, roll.turn),
        )
    }

    pub fn events(&self) -> impl Iterator<Item = Footfall> + '_ {
        self.legs.iter().enumerate().flat_map(|(foot, (_, steps))| {
            steps.iter().skip(1).map(move |step| Footfall {
                tick: step.land,
                foot: (foot + 1) as u32,
                place: step.at.sole,
                ground: step.at.ground,
                strength: step.strength,
            })
        })
    }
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
        a.sole[2] + (b.at.sole[2] - a.sole[2]) * ease(u)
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
