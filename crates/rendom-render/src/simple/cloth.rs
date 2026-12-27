//! Samples cloth histories in world metres and returns mesh-space skin matrices.

use crate::identity::json;
use crate::parts::Film;
use rendom_core::math::{
    Turn, Vec3, add, cross, dot, normalize, rotate, rotate_back, scale, sub, turn_after,
};
use rendom_core::{Digest, Error, Failure, Tick};
use rendom_mesh::cloth::{self, Capsule, Chain, Material};
use rendom_mesh::{BoneMatrix, Mesh, Skeleton, mesh_to_world_point, world_to_mesh_point};
use rendom_motion::wind;
use rendom_scene::cloth::{ClothChain, ClothKind, ClothSetup};
use rendom_scene::{Build, FrameState, Object, WorldBox, state_at};
use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};

const STEP: i64 = rendom_core::time::TICKS_PER_SECOND / cloth::HZ;

fn error(message: impl Into<String>) -> Error {
    Error::new(
        Failure::Refused,
        "cloth.rig",
        message,
        "check the mesh and the bone names in scene cloth show OBJ",
    )
}

#[derive(Clone, Copy)]
pub(super) struct AnimationClock {
    pub clip: Option<usize>,
    pub time: f32,
    pub duration: f32,
}

impl AnimationClock {
    fn discontinuity(self, previous: Self) -> bool {
        self.clip != previous.clip
            || (self.duration > 0.0
                && (self.time / self.duration).floor() != (previous.time / self.duration).floor())
            || (self.time - previous.time).abs() > 0.15
    }
}

struct LinkList {
    ids: Vec<usize>,
    bind: Vec<Vec3>,
    across: Vec3,
    material: Material,
}

struct Body {
    joint_a: usize,
    joint_b: usize,
    point_a: Vec3,
    point_b: Vec3,
    radius: f32,
    mesh_units: bool,
}

pub(super) struct Rig {
    chains: Vec<LinkList>,
    body: Vec<Body>,
    pub preroll: f32,
}

fn transform(bone: &BoneMatrix, point: Vec3) -> Vec3 {
    bone.map(|[x, y, z, t]| dot([x, y, z], point) + t)
}

fn bind_origin(bone: &BoneMatrix) -> Option<Vec3> {
    let rows = bone.map(|[x, y, z, _]| [x, y, z]);
    let [a, b, c] = rows;
    let [ca, cb, cc] = [cross(b, c), cross(c, a), cross(a, b)];
    let det = dot(a, ca);
    if !det.is_finite() || det.abs() < 1e-10 {
        return None;
    }
    Some(scale(
        add(
            add(scale(ca, -bone[0][3]), scale(cb, -bone[1][3])),
            scale(cc, -bone[2][3]),
        ),
        1.0 / det,
    ))
}

fn unit(v: Vec3, fallback: Vec3) -> Vec3 {
    let length = dot(v, v).sqrt();
    if length > 1e-8 {
        scale(v, 1.0 / length)
    } else {
        fallback
    }
}

fn weighted_places(skeleton: &Skeleton) -> Vec<Vec<Vec3>> {
    let mut places = vec![Vec::new(); skeleton.joints.len()];
    for (p, influences) in skeleton.rest_places.iter().zip(&skeleton.weights) {
        for (i, weight) in influences.weights.iter().enumerate() {
            if *weight >= 0.5 {
                places[usize::from(influences.joints[i])].push(*p);
            }
        }
    }
    places
}

impl Rig {
    pub fn new(
        skeleton: &Skeleton,
        chains: &[ClothChain],
        setup: Option<&ClothSetup>,
    ) -> Result<Self, Error> {
        let find = |name: &str| skeleton.joints.iter().position(|joint| joint.name == name);
        let id =
            |name: &str| find(name).ok_or_else(|| error(format!("unknown cloth bone {name:?}")));
        let mut bind = BTreeMap::new();
        let weighted = weighted_places(skeleton);
        let mut origin = |i: usize| {
            if let Some(point) = bind.get(&i) {
                return Ok(*point);
            }
            let point = bind_origin(&skeleton.joints[i].inverse_bind).ok_or_else(|| {
                error(format!(
                    "singular inverse bind for {}",
                    skeleton.joints[i].name
                ))
            })?;
            bind.insert(i, point);
            Ok(point)
        };
        let mut lists = Vec::new();
        for chain in chains {
            let ids = chain
                .bones
                .iter()
                .map(|name| id(name))
                .collect::<Result<Vec<_>, _>>()?;
            let mut bind = ids
                .iter()
                .map(|&i| origin(i))
                .collect::<Result<Vec<_>, _>>()?;
            if bind
                .windows(2)
                .any(|p| dot(sub(p[1], p[0]), sub(p[1], p[0])) < 1e-8)
            {
                return Err(error(format!(
                    "cloth chain {} has coincident bind joints",
                    chain.name
                )));
            }
            let tip = bind[bind.len() - 1];
            let tail = sub(tip, bind[bind.len() - 2]);
            let segment = dot(tail, tail).sqrt();
            let tangent = scale(tail, 1.0 / segment);
            let across_hint = if chain.kind == ClothKind::HeavyWool {
                let outward = [bind[0][0], bind[0][1], 0.0];
                unit(cross(tangent, outward), [1.0, 0.0, 0.0])
            } else {
                [1.0, 0.0, 0.0]
            };
            let across = unit(
                sub(across_hint, scale(tangent, dot(across_hint, tangent))),
                [0.0, 1.0, 0.0],
            );
            let last = *ids.last().expect("two or more joints");
            let reach = weighted[last]
                .iter()
                .map(|&p| dot(sub(p, tip), tangent))
                .fold(0.0, f32::max);
            bind.push(add(
                tip,
                scale(tangent, reach.clamp(segment * 0.35, segment * 2.0)),
            ));
            let (weight, width, drag, damping, stiffness, bend, cone) = match chain.kind {
                ClothKind::HeavyWool => (1.05, 0.22, 0.73, 4.2, 48.0, 12.0, 0.32),
                ClothKind::LightScarf => (0.14, 0.12, 0.96, 2.8, 2.0, 12.0, 0.15),
            };
            let material = Material {
                weight: chain.weight.unwrap_or(weight),
                width: chain.width.unwrap_or(width),
                drag: chain.drag.unwrap_or(drag),
                damping: chain.damping.unwrap_or(damping),
                stiffness: chain.stiffness.unwrap_or(stiffness),
                friction: chain.friction.unwrap_or(0.25),
                bend,
                cone,
            };
            lists.push(LinkList {
                ids,
                bind,
                across,
                material,
            });
        }
        let mut body = Vec::new();
        if let Some(capsules) = setup.and_then(|s| s.capsules.as_ref()) {
            for item in capsules {
                let (joint_a, joint_b) = (id(&item.from)?, id(&item.to)?);
                body.push(Body {
                    joint_a,
                    joint_b,
                    point_a: origin(joint_a)?,
                    point_b: origin(joint_b)?,
                    radius: item.radius,
                    mesh_units: false,
                });
            }
        } else {
            for (a, b) in [
                ("thigh_L", "shin_L"),
                ("shin_L", "foot_L"),
                ("thigh_R", "shin_R"),
                ("shin_R", "foot_R"),
                ("pelvis", "spine_mid"),
                ("spine_mid", "chest"),
                ("chest", "neck"),
                ("neck", "head"),
                ("upper_arm_L", "forearm_L"),
                ("forearm_L", "hand_L"),
                ("upper_arm_R", "forearm_R"),
                ("forearm_R", "hand_R"),
            ] {
                let (Some(joint_a), Some(joint_b)) = (find(a), find(b)) else {
                    continue;
                };
                let (point_a, point_b) = (origin(joint_a)?, origin(joint_b)?);
                let mut distances: Vec<_> = weighted[joint_a]
                    .iter()
                    .map(|&p| {
                        let nearest = Capsule {
                            a: point_a,
                            b: point_b,
                            radius: 0.0,
                        }
                        .nearest(p);
                        let d = sub(p, nearest);
                        dot(d, d).sqrt()
                    })
                    .collect();
                if !distances.is_empty() {
                    let rank = (distances.len() - 1) * 90 / 100;
                    let (_, radius, _) = distances.select_nth_unstable_by(rank, f32::total_cmp);
                    body.push(Body {
                        joint_a,
                        joint_b,
                        point_a,
                        point_b,
                        radius: *radius,
                        mesh_units: true,
                    });
                }
            }
        }
        // A rigid accessory is posed by its own joint, even if it is parented to the root.
        for (joint, bone) in skeleton.joints.iter().enumerate() {
            if !(bone.name.ends_with("_lantern") || bone.name.ends_with("_lamp"))
                || weighted[joint].is_empty()
            {
                continue;
            }
            let bounds = weighted[joint].iter().fold(
                ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]),
                |(lo, hi), p| {
                    (
                        std::array::from_fn(|i| lo[i].min(p[i])),
                        std::array::from_fn(|i| hi[i].max(p[i])),
                    )
                },
            );
            let middle = scale(add(bounds.0, bounds.1), 0.5);
            let half = scale(sub(bounds.1, bounds.0), 0.5);
            let radius = half[0].hypot(half[1]);
            let extent = (half[2] - radius).max(0.0);
            let point_a = sub(middle, [0.0, 0.0, extent]);
            let point_b = add(middle, [0.0, 0.0, extent]);
            body.push(Body {
                joint_a: joint,
                joint_b: joint,
                point_a,
                point_b,
                radius,
                mesh_units: true,
            });
        }
        Ok(Self {
            chains: lists,
            body,
            preroll: setup.map_or_else(|| ClothSetup::default().preroll, |s| s.preroll),
        })
    }

    fn pose(&self, sample: &Sample, mesh: &Mesh) -> Pose {
        let space = sample.space;
        let to_world = |p| {
            mesh_to_world_point(
                p,
                space.middle,
                space.turn,
                space.size,
                mesh.middle(),
                mesh.size(),
            )
        };
        let authored = self
            .chains
            .iter()
            .map(|chain| {
                let last = chain.ids.len() - 1;
                chain
                    .bind
                    .iter()
                    .enumerate()
                    .map(|(i, &p)| to_world(transform(&sample.bones[chain.ids[i.min(last)]], p)))
                    .collect()
            })
            .collect();
        let across = self
            .chains
            .iter()
            .map(|chain| {
                let bone = &sample.bones[chain.ids[0]];
                let a = to_world(transform(bone, chain.bind[0]));
                unit(
                    sub(
                        to_world(transform(bone, add(chain.bind[0], chain.across))),
                        a,
                    ),
                    [1.0, 0.0, 0.0],
                )
            })
            .collect();
        let safe = rendom_mesh::safe_mesh_size(mesh.size());
        let stretch = (0..3)
            .map(|i| space.size[i].abs() / safe[i])
            .fold(0.0, f32::max);
        let capsules = self
            .body
            .iter()
            .map(|body| Capsule {
                a: to_world(transform(&sample.bones[body.joint_a], body.point_a)),
                b: to_world(transform(&sample.bones[body.joint_b], body.point_b)),
                radius: body.radius * if body.mesh_units { stretch } else { 1.0 },
            })
            .collect();
        Pose {
            authored,
            across,
            capsules,
        }
    }

    fn skin(&self, chains: &[Chain], sample: &mut Sample, mesh: &Mesh) {
        let space = sample.space;
        let to_mesh = |p| {
            world_to_mesh_point(
                p,
                space.middle,
                space.turn,
                space.size,
                mesh.middle(),
                mesh.size(),
            )
        };
        for (chain, list) in chains.iter().zip(&self.chains) {
            let mut twist = rendom_core::math::UPRIGHT;
            for (i, (&j, link)) in list.ids.iter().zip(chain.points.windows(2)).enumerate() {
                let bone = &sample.bones[j];
                let start = transform(bone, list.bind[i]);
                let end = if let Some(&next) = list.ids.get(i + 1) {
                    transform(&sample.bones[next], list.bind[i + 1])
                } else {
                    transform(bone, list.bind[i + 1])
                };
                let position = to_mesh(link[0]);
                let current = rotate(twist, sub(end, start));
                let dir = sub(to_mesh(link[1]), position);
                twist = turn_after(swing(current, dir), twist);
                let bone = &mut sample.bones[j];
                for col in 0..3 {
                    let v = rotate(twist, [bone[0][col], bone[1][col], bone[2][col]]);
                    for k in 0..3 {
                        bone[k][col] = v[k];
                    }
                }
                let wrong = transform(bone, list.bind[i]);
                for k in 0..3 {
                    bone[k][3] += position[k] - wrong[k];
                }
            }
        }
    }
}

fn anchor_turn(points: &[Vec3], across: Vec3) -> Turn {
    let frame = rendom_mesh::frame_from_axes([0.0; 3], sub(points[1], points[0]), across);
    rendom_mesh::bone_rotation(&frame)
}

fn swing(a: Vec3, b: Vec3) -> Turn {
    let a = unit(a, [0.0, 0.0, -1.0]);
    let b = unit(b, a);
    let dot = dot(a, b);
    if dot < -0.99999 {
        let right = if a[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let [x, y, z] = normalize(cross(a, right));
        return [x, y, z, 0.0];
    }
    let [x, y, z] = cross(a, b);
    let w = 1.0 + dot;
    let n = (x * x + y * y + z * z + w * w).sqrt();
    [x / n, y / n, z / n, w / n]
}

struct Pose {
    authored: Vec<Vec<Vec3>>,
    across: Vec<Vec3>,
    capsules: Vec<Capsule>,
}

pub(super) struct Sample {
    pub bones: Vec<BoneMatrix>,
    pub clock: AnimationClock,
    pub space: WorldBox,
}

pub(crate) struct History {
    start: Tick,
    last: Tick,
    joints: Vec<usize>,
    bones: Vec<BoneMatrix>,
    jumps: Vec<bool>,
}

impl History {
    pub(super) fn write_at(&self, tick: Tick, output: &mut [BoneMatrix]) {
        let offset = (tick.0 - self.start.0).clamp(0, self.last.0 - self.start.0);
        let low = (offset / STEP) as usize;
        let width = (self.last.0 - self.start.0 - low as i64 * STEP).clamp(1, STEP);
        let part = (offset % STEP) as f32 / width as f32;
        let stride = self.joints.len();
        let a = &self.bones[low * stride..][..stride];
        let high = low + 1;
        if part == 0.0 || high >= self.jumps.len() || self.jumps[high] {
            for (&joint, &bone) in self.joints.iter().zip(a) {
                output[joint] = bone;
            }
        } else {
            let b = &self.bones[high * stride..][..stride];
            for ((&joint, a), b) in self.joints.iter().zip(a).zip(b) {
                output[joint] = std::array::from_fn(|i| {
                    std::array::from_fn(|j| a[i][j] + (b[i][j] - a[i][j]) * part)
                });
            }
        }
    }
}

pub(crate) type Histories = Arc<Mutex<VecDeque<(Digest, Arc<History>)>>>;

fn keep_pose_inputs(scene: &mut rendom_scene::Scene) {
    for shot in &mut scene.shots {
        // Camera animation has no effect on a body pose. In particular, a
        // tracked camera can have more keys than all the actors in the shot.
        shot.camera.truncate(1);
    }
}

/// Reuse only immutable histories with the same complete simulation inputs. Work continues under
/// the lock so concurrent requests using the resident cache share the one build of the history.
pub(super) fn history(
    cache: &Histories,
    film: Film<'_>,
    object: &Object,
    state: &FrameState,
    rig: &Rig,
    mesh: &Mesh,
    retarget_assets: Option<Digest>,
    sample: impl Fn(&FrameState, WorldBox) -> Sample,
) -> Result<Arc<History>, Error> {
    let shot = film
        .scene
        .shots
        .iter()
        .find(|s| s.name == state.shot)
        .expect("known shot");
    let start = shot.from.resolve(&film.time.strikes)?;
    let end = state.shot_end;
    let mut scene = film.scene.clone();
    scene.objects.retain(|o| o.name == object.name);
    scene
        .tracks
        .retain(|name, _| is_pose_track(&object.name, name.as_str()));
    scene.shots.retain(|s| s.name == state.shot);
    keep_pose_inputs(&mut scene);
    let key = Digest::of(&json(&(
        object.at,
        object.yaw,
        object.size,
        &object.build,
        retarget_assets,
        &scene.wind,
        &scene.tracks,
        &film.time.strikes,
        start,
        end,
    )));
    let mut cache = cache.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(pos) = cache.iter().position(|(id, _)| *id == key) {
        let entry = cache.remove(pos).expect("known history");
        let history = Arc::clone(&entry.1);
        cache.push_back(entry);
        return Ok(history);
    }
    let field = scene
        .wind
        .as_ref()
        .map(|w| wind::Field::new(w.settings()).map_err(error))
        .transpose()?;
    let read = |tick| {
        let state = state_at(&scene, &film.time.strikes, tick)?;
        let space = state
            .object(object.name.as_str())
            .expect("actor in scene")
            .space()?;
        Ok::<_, Error>(sample(&state, space))
    };
    let first = read(start)?;
    let ahead = read(Tick((start.0 + STEP).min(end.0 - 1)))?;
    let pose = rig.pose(&first, mesh);
    let next = rig.pose(&ahead, mesh);
    let velocities: Vec<_> = pose
        .authored
        .iter()
        .zip(&next.authored)
        .map(|(a, b)| {
            let v = scale(sub(b[0], a[0]), 1.0 / cloth::DT);
            if dot(v, v) > 225.0 || ahead.clock.discontinuity(first.clock) {
                [0.0; 3]
            } else {
                v
            }
        })
        .collect();
    let pre = (rig.preroll * cloth::HZ as f32).round() as i64;
    let mut chains: Vec<_> = pose
        .authored
        .iter()
        .zip(&rig.chains)
        .zip(&velocities)
        .map(|((p, chain), &v)| {
            Chain::new(
                p.iter()
                    .map(|&p| sub(p, scale(v, pre as f32 * cloth::DT)))
                    .collect(),
                chain.material,
                v,
            )
        })
        .collect();
    let ground = field.as_ref().map_or(0.0, |f| f.settings.ground);
    let wind_at = |tick: Tick, p| {
        field
            .as_ref()
            .map_or([0.0; 3], |f| f.velocity(p, tick.seconds() as f32))
    };
    let entry = if first.space.middle != ahead.space.middle {
        scale(sub(ahead.space.middle, first.space.middle), 1.0 / cloth::DT)
    } else {
        velocities.first().copied().unwrap_or_default()
    };
    for step in (1..=pre).rev() {
        let t = -((step - 1) as f32) * cloth::DT;
        let authored: Vec<_> = pose
            .authored
            .iter()
            .zip(&velocities)
            .map(|(points, &v)| points.iter().map(|&p| add(p, scale(v, t))).collect())
            .collect();
        let capsules: Vec<_> = pose
            .capsules
            .iter()
            .map(|b| Capsule {
                a: add(b.a, scale(entry, t)),
                b: add(b.b, scale(entry, t)),
                ..*b
            })
            .collect();
        cloth::step(
            &mut chains,
            &authored,
            &pose.across,
            &capsules,
            ground,
            |p| wind_at(Tick(start.0 - (step - 1) * STEP), p),
        );
    }
    let count = (end.0 - 1 - start.0).div_euclid(STEP) + 2;
    let joints: Vec<_> = rig
        .chains
        .iter()
        .flat_map(|chain| chain.ids.iter().copied())
        .collect();
    let total = (count as usize)
        .checked_mul(joints.len())
        .ok_or_else(|| error("cloth history is too large"))?;
    let mut bones = Vec::new();
    bones
        .try_reserve_exact(total)
        .map_err(|_| error("cloth history is too large"))?;
    let mut history = History {
        start,
        last: Tick(end.0 - 1),
        joints,
        bones,
        jumps: Vec::new(),
    };
    let mut available = Some(first);
    let mut previous = None;
    for i in 0..count {
        let tick = Tick((start.0 + i * STEP).min(end.0 - 1));
        let mut sample = if let Some(first) = available.take() {
            first
        } else {
            read(tick)?
        };
        let pose = rig.pose(&sample, mesh);
        let mut jump = false;
        if let Some((old_clock, old_space, old_pose)) = &previous {
            let old_turn = *old_space;
            let turn: Turn = sample.space.turn;
            let clock_jump = sample.clock.discontinuity(*old_clock);
            let rotated = turn
                .iter()
                .zip(old_turn)
                .map(|(a, b)| a * b)
                .sum::<f32>()
                .abs()
                < 0.996;
            for (k, chain) in chains.iter_mut().enumerate() {
                let old: &Pose = old_pose;
                let before = old.authored[k][0];
                let now = pose.authored[k][0];
                let delta = sub(now, before);
                let too_far = dot(delta, delta) > 0.12 * 0.12;
                if clock_jump || rotated || too_far {
                    let before_turn = anchor_turn(&old.authored[k], old.across[k]);
                    let after_turn = anchor_turn(&pose.authored[k], pose.across[k]);
                    let from_old = |p| rotate(after_turn, rotate_back(before_turn, p));
                    chain.transport(|p| add(now, from_old(sub(p, before))), from_old);
                    let anchor_rotated = before_turn
                        .iter()
                        .zip(after_turn)
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        .abs()
                        < 0.996;
                    jump |= rotated || too_far || anchor_rotated;
                }
            }
        }
        if i != 0 || pre == 0 {
            cloth::step(
                &mut chains,
                &pose.authored,
                &pose.across,
                &pose.capsules,
                ground,
                |p| wind_at(tick, p),
            );
        }
        previous = Some((sample.clock, sample.space.turn, pose));
        rig.skin(&chains, &mut sample, mesh);
        history
            .bones
            .extend(history.joints.iter().map(|&joint| sample.bones[joint]));
        history.jumps.push(jump);
    }
    let history = Arc::new(history);
    // Keep recently used shots, subject to a memory budget. A single long shot still fits as a unit.
    while cache.iter().map(|(_, h)| h.bones.len()).sum::<usize>() + history.bones.len() > 2_500_000
    {
        if cache.pop_front().is_none() {
            break;
        }
    }
    cache.push_back((key, Arc::clone(&history)));
    Ok(history)
}

pub(crate) fn is_pose_track(actor: &rendom_core::Name, name: &str) -> bool {
    name.strip_prefix(actor.as_str())
        .and_then(|s| s.strip_prefix('.'))
        .is_some_and(|suffix| {
            matches!(suffix, "pace" | "phase" | "time" | "clip") || suffix.starts_with("ik.")
        })
}

pub(crate) fn has_cloth(object: &Object) -> bool {
    matches!(&object.build, Build::Mesh { cloth, .. } if !cloth.is_empty())
}

/// Causal identities are a rolling digest of each fixed step's inputs, reset at
/// each cut. A frame consumes at most the next simulation sample for interpolation.
pub(crate) fn frame_inputs(
    inputs: &crate::FrameInputs<'_>,
    frames: std::ops::Range<u32>,
) -> Result<BTreeMap<u32, Digest>, Error> {
    let actors: Vec<_> = inputs
        .scene
        .objects
        .iter()
        .filter(|o| has_cloth(o))
        .collect();
    if inputs.scene.wind.is_none() || actors.is_empty() || frames.is_empty() {
        return Ok(BTreeMap::new());
    }
    let mut scene = inputs.scene.clone();
    scene.objects.retain(has_cloth);
    keep_pose_inputs(&mut scene);
    scene.tracks.retain(|name, _| {
        actors
            .iter()
            .any(|actor| is_pose_track(&actor.name, name.as_str()))
    });
    let field = scene
        .wind
        .as_ref()
        .map(|w| wind::Field::new(w.settings()).map_err(error))
        .transpose()?;
    let mut settings = field.as_ref().map(|field| field.settings.clone());
    if let Some(settings) = &mut settings {
        settings.keys.clear();
        // Runtime packets carry these positions. Only static source properties
        // belong in the reset digest.
        for source in &mut settings.sources {
            if let wind::Source::Vortex { keys, position, .. } = source {
                *position = [0.0; 3];
                keys.clear();
            }
        }
        settings.speed = 0.0;
        settings.direction = 0.0;
        settings.gust_strength = 0.0;
    }
    let folder = inputs.pictures.film_folder.as_deref();
    let mut asset_inputs = Vec::new();
    let mut prerolls = Vec::new();
    for actor in &actors {
        let Build::Mesh {
            digest,
            ik,
            retarget,
            cloth,
            cloth_setup,
            ..
        } = &actor.build
        else {
            unreachable!()
        };
        let retarget_assets = match (retarget, folder) {
            (Some(spec), Some(folder)) => {
                let source = rendom_mesh::Bytes::read(&folder.join(&spec.from))?;
                let map = spec
                    .map
                    .as_ref()
                    .map(|map| std::fs::read(folder.join(map)))
                    .transpose()
                    .map_err(|e| error(e.to_string()))?;
                Some((rendom_mesh::digest(&source), map.map(|m| Digest::of(&m))))
            }
            _ => None,
        };
        let pre = cloth_setup
            .as_ref()
            .map_or_else(|| ClothSetup::default().preroll, |s| s.preroll);
        prerolls.push((pre * cloth::HZ as f32).round() as i64);
        asset_inputs.push(json(&(
            &actor.name,
            digest,
            ik,
            retarget,
            retarget_assets,
            cloth,
            cloth_setup,
        )));
    }
    let seed = Digest::of(&json(&(asset_inputs, settings)));
    let pre = prerolls.into_iter().max().unwrap_or_default();
    let strikes = &inputs.time.strikes;
    let rate = inputs.time.rate;
    let mut result = BTreeMap::new();
    for shot in &scene.shots {
        let start = shot.from.resolve(strikes)?;
        let end = shot.to.resolve(strikes)?;
        let asked: Vec<_> = frames
            .clone()
            .filter_map(|frame| {
                let open = rate.frame_to_tick(i64::from(frame));
                if !(start..end).contains(&open) {
                    return None;
                }
                let length = rate
                    .shutter(i64::from(frame), shot.shutter)
                    .min(end - open)
                    .max(Tick(0));
                let last = (0..inputs.quality.samples)
                    .map(|s| rendom_core::time::sample_tick(open, length, s))
                    .chain(std::iter::once(open))
                    .max()
                    .unwrap_or(open);
                Some((frame, ((last.0 - start.0 + STEP - 1) / STEP).max(0)))
            })
            .collect();
        if asked.is_empty() {
            continue;
        }
        let mut digest = Digest::of_parts([
            ("inputs", seed.0.as_slice()),
            ("cut", &start.0.to_le_bytes()),
        ]);
        let wind_packet = |t: Tick| field.as_ref().map(|f| f.clock_packet(t.seconds() as f32));
        // The first velocity is taken from the first two samples, independently of the shutter.
        let first = state_at(&scene, strikes, start)?;
        let ahead = state_at(&scene, strikes, Tick((start.0 + STEP).min(end.0 - 1)))?;
        let packed_pose = |state: &FrameState| -> Result<Vec<u8>, Error> {
            let boxes = state
                .objects
                .iter()
                .map(|o| o.space().map(|s| (s.middle, s.turn, s.size)))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(json(&(boxes, &state.values)))
        };
        digest = Digest::of_parts([
            ("inputs", digest.0.as_slice()),
            ("first", &packed_pose(&first)?),
            ("ahead", &packed_pose(&ahead)?),
        ]);
        if field.is_some() {
            for j in (0..pre).rev() {
                digest = Digest::of_parts([
                    ("previous", digest.0.as_slice()),
                    ("wind", &json(&wind_packet(Tick(start.0 - j * STEP)))),
                ]);
            }
        }
        let mut i = 0;
        for (frame, through) in asked {
            while i <= through {
                let tick = Tick((start.0 + i * STEP).min(end.0 - 1));
                let pose = packed_pose(&state_at(&scene, strikes, tick)?)?;
                digest = Digest::of_parts([
                    ("previous", digest.0.as_slice()),
                    ("pose", &pose),
                    ("wind", &json(&wind_packet(tick))),
                ]);
                i += 1;
            }
            result.insert(frame, digest);
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rendom_core::{FilmTime, FrameRate, Strikes};
    use rendom_mesh::{BoneNode, IDENTITY_BONE, Joint};
    use serde_json::json;
    use std::path::Path;

    fn sample(mesh: &Mesh, state: &FrameState, space: WorldBox) -> Sample {
        let skel = mesh.skeleton.as_ref().unwrap();
        let time = state
            .values
            .iter()
            .find(|(k, _)| k.as_str().ends_with(".time"))
            .map_or(state.tick.seconds() as f32, |(_, time)| *time);
        let duration = skel.clips.first().map_or(0.0, |clip| clip.duration);
        Sample {
            bones: skel.bones_at(0, time, true),
            clock: AnimationClock {
                clip: Some(0),
                time,
                duration,
            },
            space,
        }
    }

    fn simple_scene() -> rendom_scene::Scene {
        serde_json::from_value(json!({
            "schema": "rendom.scene/1", "name": "links", "frame": [640,480], "seed": 1,
            "wind": "breeze",
            "objects": [{"name": "actor", "class": "free", "at": [0,0,1.5], "size": [1,1,1],
                "build": {"kind":"mesh", "file": "rig.glb", "digest": Digest::of(b"rig"),
                    "cloth": [{"name":"panel", "bones":["base","tip"], "kind":"light_scarf"}]}}],
            "shots": [{"name":"shot", "from":0.0, "to":3.0, "shutter":0.5,
                "camera":[{"at":0.0,"pos":[0,-4,2],"target":[0,0,1],"vfov":40}]}]
        }))
        .unwrap()
    }

    fn sibling_rig() -> Mesh {
        let mut nodes = Vec::new();
        let mut joints = Vec::new();
        for (i, name) in ["anchor", "base", "tip"].into_iter().enumerate() {
            let z = 1.0 - i as f32 * 0.3;
            nodes.push(BoneNode {
                name: name.into(),
                parent: (i > 0).then_some(0),
                translation: [0.0, 0.0, z - if i > 0 { 1.0 } else { 0.0 }],
                rotation: rendom_core::math::UPRIGHT,
                scale: [1.0; 3],
                matrix: None,
            });
            let mut inverse_bind = IDENTITY_BONE;
            inverse_bind[2][3] = -z;
            joints.push(Joint {
                name: name.into(),
                node: i as u32,
                inverse_bind,
            });
        }
        let skeleton = Skeleton {
            nodes,
            joints,
            rest_places: Vec::new(),
            rest_normals: Vec::new(),
            weights: Vec::new(),
            clips: Vec::new(),
        };
        Mesh {
            corners: Vec::new(),
            triangles: Vec::new(),
            parts: Vec::new(),
            materials: Vec::new(),
            pictures: Vec::new(),
            bounds: [[-0.5, -0.5, 0.0], [0.5, 0.5, 1.0]],
            moments: Vec::new(),
            patterns: Vec::new(),
            skeleton: Some(skeleton),
            ignored: Vec::new(),
        }
    }

    #[test]
    fn sibling_links_are_deterministic_for_isolated_and_out_of_order_reads() {
        let scene = simple_scene();
        let mut time = FilmTime {
            rate: FrameRate::new(24, 1).unwrap(),
            end: Tick(144_000),
            strikes: Strikes::default(),
        };
        let actor = &scene.objects[0];
        let mesh = sibling_rig();
        let Build::Mesh { cloth, .. } = &actor.build else {
            unreachable!()
        };
        let rig = Rig::new(mesh.skeleton.as_ref().unwrap(), cloth, None).unwrap();
        let build = |time: &FilmTime, ask| {
            let cache = Histories::default();
            let state = state_at(&scene, &time.strikes, ask).unwrap();
            let film = Film {
                scene: &scene,
                time,
                folder: Path::new("."),
            };
            history(&cache, film, actor, &state, &rig, &mesh, None, |s, b| {
                sample(&mesh, s, b)
            })
            .unwrap()
        };
        let at = Tick(32_137);
        let query = |h: &History, t| {
            let mut bones = mesh.skeleton.as_ref().unwrap().rest_bones();
            h.write_at(t, &mut bones);
            bones
        };
        let row = build(&time, Tick(0));
        for n in 0..15 {
            query(&row, time.rate.frame_to_tick(n));
        }
        let expected = query(&row, at);
        assert_ne!(expected[2], IDENTITY_BONE);
        let single = build(&time, at);
        assert_eq!(query(&single, at), expected);
        time.rate = FrameRate::new(60, 1).unwrap();
        assert_eq!(query(&build(&time, Tick(100_000)), at), expected);
    }

    #[test]
    fn loop_rebases_cloth_without_a_velocity_impulse() {
        let mut scene = simple_scene();
        scene.wind = Some(wind::Wind::Preset(wind::Preset::Calm));
        let time = FilmTime {
            rate: FrameRate::new(24, 1).unwrap(),
            end: Tick(144_000),
            strikes: Strikes::default(),
        };
        let actor = &scene.objects[0];
        let mesh = sibling_rig();
        let skeleton = mesh.skeleton.as_ref().unwrap();
        let Build::Mesh { cloth, .. } = &actor.build else {
            unreachable!()
        };
        let rig = Rig::new(skeleton, cloth, None).unwrap();
        let film = Film {
            scene: &scene,
            time: &time,
            folder: Path::new("."),
        };
        let state = state_at(&scene, &time.strikes, Tick(0)).unwrap();
        let history = history(
            &Histories::default(),
            film,
            actor,
            &state,
            &rig,
            &mesh,
            None,
            |state, space| {
                let time = state.tick.seconds() as f32;
                let position = time.rem_euclid(1.0);
                let mut bones = skeleton.rest_bones();
                for bone in &mut bones {
                    bone[0][3] += position;
                }
                Sample {
                    bones,
                    clock: AnimationClock {
                        clip: Some(0),
                        time,
                        duration: 1.0,
                    },
                    space,
                }
            },
        )
        .unwrap();
        let offset = |tick| {
            let mut bones = skeleton.rest_bones();
            history.write_at(Tick(tick), &mut bones);
            let base = transform(&bones[1], rig.chains[0].bind[0]);
            let tip = transform(&bones[2], *rig.chains[0].bind.last().unwrap());
            sub(tip, base)
        };
        let before = offset(48_000 - STEP);
        let after = offset(48_000);
        let change = sub(after, before);
        assert!(dot(change, change) < 0.0025, "{before:?} to {after:?}");
    }

    #[test]
    fn later_wind_keys_only_invalidate_frames_that_can_feel_them() {
        let quality = crate::Quality::named("draft").unwrap();
        let time = FilmTime {
            rate: FrameRate::new(24, 1).unwrap(),
            end: Tick(144_000),
            strikes: Strikes::default(),
        };
        let mut scene = simple_scene();
        let keys = |speed| {
            vec![
                wind::Key {
                    at: 1.0,
                    direction: None,
                    speed: Some(2.5),
                    gust_strength: None,
                },
                wind::Key {
                    at: 2.0,
                    direction: None,
                    speed: Some(speed),
                    gust_strength: None,
                },
            ]
        };
        let identities = |scene: &rendom_scene::Scene, frames| {
            crate::FrameInputs {
                frame: 0,
                scene,
                time: &time,
                shaders: &[],
                quality: &quality,
                caches: &[],
                pictures: crate::Pictures::none(),
                engine: "test",
                tracing: "test",
            }
            .identities(frames)
            .unwrap()
        };
        scene.wind = Some(wind::Wind::Defined(wind::Settings {
            keys: keys(4.0),
            ..wind::Preset::Breeze.settings()
        }));
        let a = identities(&scene, 0..72);
        assert_eq!(identities(&scene, 32..33), a[32..33]);
        scene.wind = Some(wind::Wind::Defined(wind::Settings {
            keys: keys(12.0),
            ..wind::Preset::Breeze.settings()
        }));
        let b = identities(&scene, 0..72);
        assert_eq!(&a[..24], &b[..24]);
        assert_ne!(a[30], b[30]);
    }
    use std::time::Instant;

    #[test]
    #[ignore = "requires material supplied for the wind proof"]
    fn proof_metrics() {
        let dir = std::env::var_os("RENDOM_WIND_PROOF").expect("path to the staged proof inputs");
        let dir = Path::new(&dir);
        let read = |name: &str| {
            let path = dir.join(name);
            std::fs::read_to_string(path).unwrap()
        };
        let mut time = FilmTime::read("time.json", &read("time.json")).unwrap();
        let clock = &time;
        let rate = clock.rate;
        let mut result = BTreeMap::new();
        for variant in ["ridge", "gust", "calm"] {
            let scene = rendom_scene::Scene::read(
                "proof.scene.json",
                &read(&format!("{variant}.scene.json")),
            )
            .unwrap();
            let actor = scene
                .objects
                .iter()
                .find(|o| o.name.as_str() == "actor")
                .unwrap();
            let Build::Mesh {
                file,
                cloth,
                cloth_setup,
                ..
            } = &actor.build
            else {
                unreachable!()
            };
            let mesh = Mesh::of(&rendom_mesh::Bytes::read(&dir.join(file)).unwrap()).unwrap();
            let skeleton = mesh.skeleton.as_ref().unwrap();
            let rig = Rig::new(skeleton, cloth, cloth_setup.as_ref()).unwrap();
            let cloth_joints: std::collections::BTreeSet<_> = rig
                .chains
                .iter()
                .flat_map(|c| c.ids.iter().copied())
                .collect();
            let corners: Vec<_> = skeleton
                .rest_places
                .iter()
                .zip(&skeleton.weights)
                .filter(|(_, w)| {
                    w.joints
                        .iter()
                        .zip(w.weights)
                        .filter(|(j, _)| cloth_joints.contains(&usize::from(**j)))
                        .map(|(_, w)| w)
                        .sum::<f32>()
                        > 0.1
                })
                .collect();
            let film = Film {
                scene: &scene,
                time: clock,
                folder: dir,
            };
            let cache = Histories::default();
            let mut built = 0.0;
            for shot in &scene.shots {
                let at = shot.from.resolve(&clock.strikes).unwrap();
                let state = state_at(&scene, &clock.strikes, at).unwrap();
                let begin = Instant::now();
                history(&cache, film, actor, &state, &rig, &mesh, None, |s, b| {
                    sample(&mesh, s, b)
                })
                .unwrap();
                built += begin.elapsed().as_secs_f64();
            }
            let mut old = vec![None; rig.chains.len()];
            let mut old_step = vec![None; rig.chains.len()];
            let mut worst = vec![[0.0_f32; 3]; rig.chains.len()];
            let mut old_shot = None;
            let mut old_time = 0.0;
            let mut wraps = BTreeMap::new();
            let mut leg = BTreeMap::new();
            let mut body = BTreeMap::new();
            let mut lamp = BTreeMap::new();
            let mut rest_lengths: Option<Vec<Vec<f32>>> = None;
            let mut tick = Tick(0);
            let mut frame = 0;
            while tick < clock.end {
                let state = state_at(&scene, &clock.strikes, tick).unwrap();
                let space = state.object(actor.name.as_str()).unwrap().space().unwrap();
                let authored = sample(&mesh, &state, space);
                let fresh_cut = old_shot.as_ref() != Some(&state.shot);
                if fresh_cut {
                    old.fill(None);
                    old_step.fill(None);
                    old_shot = Some(state.shot.clone());
                    let pose = rig.pose(&authored, &mesh);
                    rest_lengths = Some(
                        pose.authored
                            .iter()
                            .map(|chain| chain.windows(2).map(|p| distance(p[0], p[1])).collect())
                            .collect(),
                    );
                }
                let h = history(&cache, film, actor, &state, &rig, &mesh, None, |s, b| {
                    sample(&mesh, s, b)
                })
                .unwrap();
                let mut bones = authored.bones.clone();
                h.write_at(tick, &mut bones);
                let to_world = |p| {
                    mesh_to_world_point(
                        p,
                        space.middle,
                        space.turn,
                        space.size,
                        mesh.middle(),
                        mesh.size(),
                    )
                };
                let mut steps = BTreeMap::new();
                for (i, c) in rig.chains.iter().enumerate() {
                    let last = *c.ids.last().unwrap();
                    let tip = to_world(transform(&bones[last], *c.bind.last().unwrap()));
                    if let Some(before) = old[i] {
                        let step = sub(tip, before);
                        let size = distance(step, [0.0; 3]);
                        worst[i][0] = worst[i][0].max(size);
                        steps.insert(cloth[i].name.as_str(), size * 1000.0);
                        if let Some(before_step) = old_step[i] {
                            worst[i][1] = worst[i][1].max(distance(step, before_step));
                        }
                        old_step[i] = Some(step);
                    }
                    old[i] = Some(tip);
                    let current: Vec<_> = c
                        .bind
                        .iter()
                        .enumerate()
                        .map(|(i, &p)| {
                            to_world(transform(&bones[c.ids.get(i).copied().unwrap_or(last)], p))
                        })
                        .collect();
                    for (p, rest) in current.windows(2).zip(&rest_lengths.as_ref().unwrap()[i]) {
                        worst[i][2] = worst[i][2].max((distance(p[0], p[1]) - rest).abs());
                    }
                }
                if !fresh_cut
                    && authored.clock.duration > 0.0
                    && (old_time / authored.clock.duration).floor()
                        != (authored.clock.time / authored.clock.duration).floor()
                {
                    wraps.insert(frame, steps);
                }
                old_time = authored.clock.time;
                let capsules = rig.pose(&authored, &mesh).capsules;
                let mut depth = [0.0_f32; 3];
                for (p, w) in &corners {
                    let skin = w
                        .joints
                        .iter()
                        .zip(w.weights)
                        .filter(|(_, weight)| *weight > 0.0)
                        .fold([0.0; 3], |p0, (&j, weight)| {
                            add(p0, scale(transform(&bones[usize::from(j)], **p), weight))
                        });
                    let point = to_world(skin);
                    for (i, b) in capsules.iter().enumerate() {
                        let name = &skeleton.joints[rig.body[i].joint_a].name;
                        let group = if name.starts_with("thigh_") || name.starts_with("shin_") {
                            0
                        } else if name.ends_with("_lantern") || name.ends_with("_lamp") {
                            2
                        } else {
                            1
                        };
                        depth[group] =
                            depth[group].max(b.radius - distance(b.nearest(point), point));
                    }
                }
                for (out, depth) in [&mut leg, &mut body, &mut lamp].into_iter().zip(depth) {
                    if depth > 0.00001 {
                        out.insert(frame, depth * 1000.0);
                    }
                }
                frame += 1;
                tick = rate.frame_to_tick(frame);
            }
            result.insert(variant, json!({
            "history_seconds_two_shots": built, "cloth_corners": corners.len(),
            "chain_max_step_delta_stretch_mm": cloth.iter().zip(worst).map(|(c, w)| (c.name.as_str(), w.map(|v| v * 1000.0))).collect::<BTreeMap<_,_>>(),
            "wraps":wraps, "leg_capsule_mm":leg, "body_capsule_mm":body, "lamp_capsule_mm":lamp,
        }));
        }
        let mut scene =
            rendom_scene::Scene::read("ridge.scene.json", &read("ridge.scene.json")).unwrap();
        scene.shots.truncate(1);
        scene.shots[0].to = serde_json::from_value(json!(60.0)).unwrap();
        time.end = Tick(60 * 48_000);
        let actor = scene
            .objects
            .iter()
            .find(|o| o.name.as_str() == "actor")
            .unwrap();
        let Build::Mesh {
            file,
            cloth,
            cloth_setup,
            ..
        } = &actor.build
        else {
            unreachable!()
        };
        let mesh = Mesh::of(&rendom_mesh::Bytes::read(&dir.join(file)).unwrap()).unwrap();
        let rig = Rig::new(mesh.skeleton.as_ref().unwrap(), cloth, cloth_setup.as_ref()).unwrap();
        let state = state_at(&scene, &time.strikes, Tick(0)).unwrap();
        let film = Film {
            scene: &scene,
            time: &time,
            folder: dir,
        };
        let mut past = Vec::new();
        let start = Instant::now();
        for _ in 0..5 {
            let cache = Histories::default();
            history(&cache, film, actor, &state, &rig, &mesh, None, |s, b| {
                sample(&mesh, s, b)
            })
            .unwrap();
            past.push(start.elapsed().as_secs_f64());
        }
        let field = wind::Field::new(wind::Preset::WindyRidge.settings()).unwrap();
        let start = Instant::now();
        for i in 0..300_000 {
            std::hint::black_box(field.velocity(
                std::hint::black_box([i as f32 * 0.001, -1.0, 1.5]),
                i as f32 * 0.002,
            ));
        }
        let ns = start.elapsed().as_nanos() as f64 / 300_000.0;
        result.insert(
            "cpu",
            json!({"elapsed_history_1_through_5_actors_seconds":past, "field_ns_per_query":ns}),
        );
        std::fs::write(
            dir.join("metrics.json"),
            serde_json::to_string_pretty(&result).unwrap(),
        )
        .unwrap();
    }

    fn distance(a: Vec3, b: Vec3) -> f32 {
        let delta = sub(a, b);
        dot(delta, delta).sqrt()
    }
}
