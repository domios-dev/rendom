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
    clearance: f32,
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
    swing: Vec<Roll>,
    swing_share: f32,
    swing_peak: f32,
    heel_strike: f32,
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
        }
    }

    fn swing_at(
        &self,
        u: f32,
        from: (Vec3, Turn),
        to: (Vec3, Turn),
        basis: Turn,
        scale: Vec3,
        clearance: f32,
    ) -> (Vec3, Turn) {
        let raw = Self::sample(&self.swing, u);
        let (first, last) = (self.swing[0], self.swing[self.swing.len() - 1]);
        let drift = sub(raw.ankle, mix(first.ankle, last.ankle, u));
        let correction = rotate(basis, std::array::from_fn(|i| drift[i] * scale[i]));
        let mut ankle = add(mix(from.0, to.0, u), correction);
        ankle[2] += clearance * lift_shape(u);
        let [x, y, z, w] = slerp(first.turn, last.turn, u);
        let roll = turn_after([-x, -y, -z, w], raw.turn);
        (ankle, turn_after(slerp(from.1, to.1, u), roll))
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
                [low[0] - 0.01, low[1] - 0.055, low[2]],
                [low[0] - 0.01, high[1] + 0.055, low[2]],
                [high[0] + 0.01, low[1] - 0.055, low[2]],
                [high[0] + 0.01, high[1] + 0.055, low[2]],
            ];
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
            let read = |from: f32, to: f32| -> Vec<Roll> {
                let count = ((to - from) * 120.0).ceil().max(1.0) as usize;
                (0..=count)
                    .map(|i| {
                        let t = from + (to - from) * i as f32 / count as f32;
                        probe.sample(&skeleton, ankle, walk, t, true)
                    })
                    .collect()
            };
            let stance = read(heel_strike - period, lift);
            let swing = read(lift, heel_strike);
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
                swing_peak,
                heel_strike,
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

    pub fn pace_for(&self, distance: f32, requested: f32) -> f32 {
        if distance <= 0.0 {
            return requested;
        }
        let steps = (distance / self.step_m.clamp(0.06, self.reach)).ceil();
        let stride = distance / (steps + 1.0);
        // Keep the requested stride within the clip's time between alternating contacts.
        // A shorter stride therefore has a slower maximum pace instead of a faster cycle.
        requested.min(stride / self.phase_step)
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
            let reach = 0.12 * step_m;
            let offsets: &[(f32, f32)] = if initial {
                &[(0.0, 0.0)]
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
                let Some(centre) = ground(position(flat), 0.30, 0.45)? else {
                    continue;
                };
                let (mut same, mut matches, mut high) = (true, 0, centre.clone());
                let quad = self.shoes[foot].sole_outline.map(world_patch);
                let interior = (0..5).flat_map(|x| {
                    (0..7).map(move |y| {
                        let u = x as f32 / 4.0;
                        let v = y as f32 / 6.0;
                        mix(mix(quad[0], quad[2], u), mix(quad[1], quad[3], u), v)
                    })
                });
                let outline = [heel, ball].into_iter().chain(interior);
                for patch in outline {
                    if let Some(hit) = ground(position(patch), 0.30, 0.45)? {
                        same &= hit.thing == centre.thing;
                        if hit.thing == high.thing {
                            matches += 1;
                        } else if hit.place[2] > high.place[2] {
                            high = hit;
                            matches = 1;
                        }
                    } else {
                        same = false;
                    }
                }
                let xy = position(flat);
                if same && high.up[2] > 0.6 {
                    high.place[2] -= (high.up[0] * (xy[0] - high.place[0])
                        + high.up[1] * (xy[1] - high.place[1]))
                        / high.up[2];
                } else {
                    // When a shoe straddles supports, keep it level at the highest one.
                    high.up = [0.0, 0.0, 1.0];
                }
                if same {
                    landing = Some((matches, xy, high));
                    break;
                }
                if landing.as_ref().is_none_or(|(best, _, _)| matches > *best) {
                    landing = Some((matches, xy, high));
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
                clearance: 0.0,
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
            let capture_swing = self.shoes[foot].swing_share * 2.0;
            let lift = walk.at_distance(
                distance * ((i as f32 + 1.0 - capture_swing) / (steps + 1) as f32).max(0.0),
            );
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
            let shoe = &self.shoes[foot];
            let ratio = std::array::from_fn(|axis| size[axis] / self.mesh_size[axis]);
            let from = shoe_contact(
                shoe,
                ratio,
                previous,
                if contacts[foot].len() == 1 { -1.0 } else { 1.0 },
            );
            let into = shoe_contact(shoe, ratio, &at, if i + 1 >= steps { -1.0 } else { 0.0 });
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
            let mut clearance = 0.0;
            for segment in 1..16 {
                let u = segment as f32 / 16.0;
                let at = toe(u, 0.0);
                if let Some(hit) = ground(at, 0.26, 0.06)? {
                    let needed = (hit.place[2] + 0.008 - at[2]).max(0.0) / lift_shape(u).max(0.18);
                    clearance = f32::max(clearance, needed);
                }
            }
            // Sweep the middle arc. The contact ends use the planted sole and heel/ball pivot.
            for segment in 3..=12 {
                let u = segment as f32 / 16.0;
                let v = (segment + 1) as f32 / 16.0;
                while let Some(hit) =
                    here.sweep_ignoring(shoe_cap, toe(u, clearance), toe(v, clearance), actor)?
                {
                    clearance += 0.025;
                    if clearance > 0.18 {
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
            let speed = walk.motion(land).speed;
            contacts[foot].push(FootStep {
                land,
                lift,
                at,
                clearance,
                strength: (speed / self.speed).clamp(0.12, 1.0),
            });
        }
        Ok(Footwork {
            stand: self.stand,
            walk: self.walk,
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
        let weight = ease(motion.speed / walk.peak_speed().max(0.01));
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
            let support = moving.map_or(1.0, |_| 1.0 - ease(u.min(1.0 - u) / 0.035));
            if support > 0.0 {
                reach = reach.min(offset(longest) + (1.0 - support) * 0.12);
            }
            height += support * offset(length(sub(hip, ankle)));
            share += support;
        }
        let desired = if share > 0.0 { height / share } else { 0.0 };
        desired.min(reach).clamp(-0.10, 0.15) * goals[0].weight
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
            let fade = ease((at - self.starts - ROW_STEP).0 as f32 / ROW_STEP.0 as f32);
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

fn shoe_contact(shoe: &Shoe, ratio: Vec3, plant: &Plant, phase: f32) -> (Vec3, Turn) {
    if phase < 0.0 {
        return (plant.ankle, turn_after(plant.basis, shoe.idle.turn));
    }
    let roll = Shoe::sample(&shoe.stance, phase);
    let preferred = ease((roll.heel[2] - roll.ball[2] + 0.004) / 0.008);
    let ball = preferred.max(ease((phase - 0.70) / 0.28));
    let idle_pivot = mix(shoe.idle.heel, shoe.idle.ball, ball);
    let pivot = mix(roll.heel, roll.ball, ball);
    let mut shift = sub(sub(roll.ankle, pivot), sub(shoe.idle.ankle, idle_pivot));
    shift[2] -= idle_pivot[2] - shoe.idle.heel[2].min(shoe.idle.ball[2]);
    let shift = std::array::from_fn(|i| shift[i] * ratio[i]);
    (
        add(plant.ankle, rotate(plant.basis, shift)),
        turn_after(plant.basis, roll.turn),
    )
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
