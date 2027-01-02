//! Base clips, IK and links shared by drawn skin and cloth samples.

use super::super::cloth::{AnimationClock, Sample};
use super::{ActorLink, SkinnedActor};
use rendom_core::math::{Vec3, rotate, rotate_back, turn_after};
use rendom_core::{Name, Tick};
use rendom_mesh::{
    ClipSample, GaitRig, HandLinkParams, IkConstraint, ResolvedIk, RigTransform, Skeleton,
    solve_two_rig_hand_link_locals, world_to_mesh_point,
};
use rendom_scene::{FrameState, IkSpace, LimbGoal, WorldBox};
use std::collections::{BTreeMap, BTreeSet};

fn link_weight_at(link: &ActorLink, tick: Tick) -> f32 {
    if link.weight <= 0.0 || !link.weight.is_finite() {
        return 0.0;
    }
    let smooth = |x: f32| {
        let t = x.clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let fade_ticks = (link.fade_sec.max(0.0) * 48_000.0) as f64;
    let t = tick.0 as f64;
    let in_w = match link.from_tick {
        Some(from) => {
            let f = from as f64;
            if t < f {
                return 0.0;
            }
            if fade_ticks > 1.0 {
                smooth(((t - f) / fade_ticks) as f32)
            } else {
                1.0
            }
        }
        None => 1.0,
    };
    let out_w = match link.to_tick {
        Some(to) => {
            let e = to as f64;
            if t > e {
                return 0.0;
            }
            if fade_ticks > 1.0 {
                smooth(((e - t) / fade_ticks) as f32)
            } else {
                1.0
            }
        }
        None => 1.0,
    };
    link.weight * in_w.min(out_w)
}

fn actor_ik(actor: &SkinnedActor, state: &FrameState, world_box: WorldBox) -> Vec<ResolvedIk> {
    let val_key = |key: &str| {
        state
            .values
            .iter()
            .find(|(k, _)| k.as_str() == key)
            .map(|(_, v)| *v)
    };
    let mesh_middle = actor.mesh.middle();
    let mesh_size = actor.mesh.size();
    let mut resolved = Vec::with_capacity(actor.ik.len());
    let performed = goals(actor, state);
    let mut ordered: Vec<_> = actor.ik.iter().collect();
    if !performed.is_empty() {
        ordered.sort_by_key(|entry| {
            if entry.base.kind == rendom_mesh::IkKind::LookAt {
                2
            } else if Name::new(&entry.name).is_ok_and(|name| rendom_scene::is_foot(&name)) {
                0
            } else {
                1
            }
        });
    }
    for entry in ordered {
        let prefix = format!("{}.ik.{}", actor.name, entry.name);
        let mut target = [
            val_key(&format!("{prefix}.x")).unwrap_or(entry.base.target[0]),
            val_key(&format!("{prefix}.y")).unwrap_or(entry.base.target[1]),
            val_key(&format!("{prefix}.z")).unwrap_or(entry.base.target[2]),
        ];
        let weight = val_key(&format!("{prefix}.weight")).unwrap_or(entry.base.weight);
        let px = val_key(&format!("{prefix}.pole.x"));
        let py = val_key(&format!("{prefix}.pole.y"));
        let pz = val_key(&format!("{prefix}.pole.z"));
        let mut pole = if px.is_some() || py.is_some() || pz.is_some() {
            let base_p = entry.base.pole.unwrap_or([0.0; 3]);
            Some([
                px.unwrap_or(base_p[0]),
                py.unwrap_or(base_p[1]),
                pz.unwrap_or(base_p[2]),
            ])
        } else {
            entry.base.pole
        };
        let goal = performed
            .iter()
            .find(|goal| {
                goal.limb.as_str() == entry.name
                    && (goal.weight > 0.0 || !rendom_scene::is_foot(&goal.limb))
            });
        let (weight, world) = if let Some(goal) = goal {
            target = goal.target;
            pole = goal.pole;
            (goal.weight, true)
        } else {
            (weight, entry.space == IkSpace::World)
        };
        if world {
            target = world_to_mesh_point(
                target,
                world_box.middle,
                world_box.turn,
                world_box.size,
                mesh_middle,
                mesh_size,
            );
            pole = pole.map(|p| {
                world_to_mesh_point(
                    p,
                    world_box.middle,
                    world_box.turn,
                    world_box.size,
                    mesh_middle,
                    mesh_size,
                )
            });
        }
        resolved.push(ResolvedIk {
            target,
            pole,
            weight,
            ..entry.base.clone()
        });
    }
    if performed
        .iter()
        .any(|goal| automatic_foot(&goal.limb).is_some())
    {
        for goal in performed {
            if actor
                .ik
                .iter()
                .any(|entry| entry.name == goal.limb.as_str())
            {
                continue;
            }
            if let Some(base) = walking_ik(actor, &goal.limb) {
                let local = |target| {
                    world_to_mesh_point(
                        target,
                        world_box.middle,
                        world_box.turn,
                        world_box.size,
                        mesh_middle,
                        mesh_size,
                    )
                };
                resolved.insert(
                    0,
                    ResolvedIk {
                        target: local(goal.target),
                        pole: goal.pole.map(local),
                        weight: goal.weight,
                        ..base.clone()
                    },
                );
            }
        }
    }
    resolved
}

fn goals<'a>(actor: &SkinnedActor, state: &'a FrameState) -> &'a [LimbGoal] {
    state
        .object(&actor.name)
        .map_or(&[][..], |object| object.pose.goals.as_slice())
}

fn automatic_foot(name: &Name) -> Option<usize> {
    ["foot_l", "foot_r"]
        .iter()
        .position(|&foot| foot == name.as_str())
}

fn walking_ik<'a>(actor: &'a SkinnedActor, limb: &Name) -> Option<&'a ResolvedIk> {
    let foot = automatic_foot(limb)?;
    let constraints = actor.walking_ik.get_or_init(|| {
        let skeleton = actor.mesh.skeleton.as_ref()?;
        let rig = GaitRig::from_skeleton(skeleton)?;
        let resolve = |side: usize| {
            let name = &skeleton.nodes[rig.legs[side].chain[2]].name;
            skeleton
                .resolve_ik(&IkConstraint::two_bone(name, [0.0; 3]))
                .ok()
        };
        Some([resolve(0)?, resolve(1)?])
    });
    constraints.as_ref().map(|constraints| &constraints[foot])
}

type Matrix = [[f64; 4]; 4];

fn node_turn(world: &Matrix) -> [f32; 4] {
    rendom_mesh::bone_rotation(&std::array::from_fn(|row| {
        std::array::from_fn(|col| world[col][row] as f32)
    }))
}

fn apply_turn_goals(
    actor: &SkinnedActor,
    skeleton: &Skeleton,
    state: &FrameState,
    space: WorldBox,
    locals: &mut [Matrix],
    worlds: &mut [Matrix],
    linked_hands: &BTreeSet<u32>,
) {
    let [x, y, z, w] = space.turn;
    let inverse = [-x, -y, -z, w];
    for goal in goals(actor, state) {
        let Some(turn) = goal.turn else { continue };
        let constraint = actor
            .ik
            .iter()
            .find(|entry| entry.name == goal.limb.as_str())
            .map(|entry| &entry.base)
            .or_else(|| walking_ik(actor, &goal.limb));
        if let Some(&node) = constraint.and_then(|ik| ik.chain.last())
            && !linked_hands.contains(&node)
        {
            skeleton.orient_effector(
                locals,
                worlds,
                node as usize,
                turn_after(inverse, turn),
                goal.weight,
            );
        }
    }
}

fn performed_look(actor: &SkinnedActor, state: &FrameState, ik: &[ResolvedIk]) -> Option<usize> {
    if !goals(actor, state)
        .iter()
        .any(|goal| goal.limb.as_str() == "gaze" && goal.weight > 0.0)
    {
        return None;
    }
    let base = &actor.ik.iter().find(|entry| entry.name == "gaze")?.base;
    ik.iter().position(|constraint| {
        constraint.kind == rendom_mesh::IkKind::LookAt && constraint.chain == base.chain
    })
}

fn aim_ancestor(
    skeleton: &Skeleton,
    locals: &mut [Matrix],
    worlds: &mut [Matrix],
    gaze: &ResolvedIk,
    name: impl Fn(&str) -> bool,
    share: f32,
    limit: f32,
) {
    let Some(&head) = gaze.chain.last() else {
        return;
    };
    let mut ancestor = skeleton.nodes[head as usize].parent;
    while let Some(node) = ancestor {
        let bone = &skeleton.nodes[node as usize];
        if name(&bone.name.to_ascii_lowercase()) {
            let axis: Vec3 = rotate(node_turn(&worlds[head as usize]), gaze.aim_axis);
            let aim = ResolvedIk {
                chain: vec![node],
                weight: gaze.weight * share,
                max_angle_deg: gaze.max_angle_deg.min(limit),
                aim_axis: rotate_back(node_turn(&worlds[node as usize]), axis),
                ..gaze.clone()
            };
            skeleton.apply_ik_to_locals(locals, worlds, &[aim]);
            break;
        }
        ancestor = bone.parent;
    }
}

fn aim_head(skeleton: &Skeleton, locals: &mut [Matrix], worlds: &mut [Matrix], gaze: &ResolvedIk) {
    aim_ancestor(
        skeleton,
        locals,
        worlds,
        gaze,
        |bone| bone.contains("neck"),
        0.35,
        40.0,
    );
    skeleton.apply_ik_to_locals(locals, worlds, std::slice::from_ref(gaze));
}

fn base_clips(
    actor: &SkinnedActor,
    skeleton: &Skeleton,
    state: &FrameState,
    looping: bool,
) -> ([ClipSample; 4], AnimationClock) {
    if let Some(base) = state
        .object(&actor.name)
        .and_then(|object| object.pose.base)
        && base.clips.iter().any(|clip| clip.weight > 0.0)
    {
        let samples = base.clips.map(|clip| ClipSample {
            clip: clip.clip as usize,
            time: clip.time,
            weight: clip.weight,
        });
        let mut active = samples.iter().filter(|sample| sample.weight > 0.0);
        if let Some(one) = active.next()
            && one.weight == 1.0
            && active.next().is_none()
            && !goals(actor, state).iter().any(|goal| rendom_scene::is_foot(&goal.limb))
        {
            let duration = skeleton.clips.get(one.clip).map_or(0.0, |clip| clip.duration);
            return (samples, AnimationClock {
                clip: Some(one.clip), time: one.time, duration: if looping { duration } else { 0.0 }
            });
        }
        // Performed clips carry a continuous unwrapped clock. A blend or a loop
        // inside that performance does not cut the cloth history.
        let clock = AnimationClock {
            clip: None,
            time: seconds(state),
            duration: 0.0,
        };
        return (samples, clock);
    }
    let (clip, time, duration) =
        skeleton.clip_clock(seconds(state), |word| actor_value(actor, state, word));
    let clock = AnimationClock {
        clip,
        time,
        duration: if looping { duration } else { 0.0 },
    };
    (ClipSample::single(clip, time), clock)
}

fn seconds(state: &FrameState) -> f32 {
    state.tick.0 as f32 / 48_000.0
}

fn actor_value(actor: &SkinnedActor, state: &FrameState, suffix: &str) -> Option<f32> {
    let key = format!("{}.{suffix}", actor.name);
    state
        .values
        .iter()
        .find(|(k, _)| k.as_str() == key)
        .map(|(_, v)| *v)
}

pub(super) fn actor_sample(
    actor: &SkinnedActor,
    state: &FrameState,
    world_box: WorldBox,
) -> Sample {
    let looping = actor.hang.is_none();
    let (bones, clock) = if let Some(rt) = &actor.retarget {
        let duration = rt.duration();
        let time = rendom_mesh::clip_time(seconds(state), duration, |word| {
            actor_value(actor, state, word)
        });
        let resolved = actor_ik(actor, state, world_box);
        let clock = AnimationClock {
            clip: None,
            time,
            duration: if looping { duration } else { 0.0 },
        };
        (rt.bones_at_with_ik(time, looping, &resolved), clock)
    } else {
        let (locals, worlds, clock) = actor_locals_and_worlds(actor, state, world_box, false);
        let skeleton = actor.mesh.skeleton.as_ref().expect("skinned body");
        drop(locals);
        (skeleton.worlds_to_skin_bones(&worlds), clock)
    };
    Sample {
        bones,
        clock,
        space: world_box,
    }
}

/// Evaluates per-node locals and worlds for a clip-based [`SkinnedActor`] so two-rig links can
/// couple its arm/shoulder hierarchy in world space before generating skinning matrices.
fn actor_locals_and_worlds(
    actor: &SkinnedActor,
    state: &FrameState,
    world_box: WorldBox,
    linked: bool,
) -> (Vec<Matrix>, Vec<Matrix>, AnimationClock) {
    let skeleton = actor.mesh.skeleton.as_ref().expect("skinned body");
    let looping = actor.hang.is_none();
    let (clips, clock) = base_clips(actor, skeleton, state, looping);
    let mut resolved = actor_ik(actor, state, world_box);
    let layers: Vec<_> = actor
        .layers
        .iter()
        .map(|(name, clip)| {
            let weight = actor_value(actor, state, &format!("layer.{name}.weight")).unwrap_or(1.0);
            (clip, seconds(state), weight)
        })
        .collect();
    let gaze = performed_look(actor, state, &resolved).map(|index| resolved.remove(index));
    let (mut locals, mut worlds) = skeleton.mix(&clips, looping);
    if let Some(gaze) = &gaze {
        aim_ancestor(
            skeleton,
            &mut locals,
            &mut worlds,
            gaze,
            |bone| bone.contains("chest") || bone == "thorax",
            0.22,
            25.0,
        );
    }
    skeleton.apply_ik_with_layers(&mut locals, &mut worlds, &resolved, &layers);
    if !linked {
        apply_turn_goals(
            actor,
            skeleton,
            state,
            world_box,
            &mut locals,
            &mut worlds,
            &BTreeSet::new(),
        );
        if let Some(gaze) = &gaze {
            aim_head(skeleton, &mut locals, &mut worlds, gaze);
        }
    }
    (locals, worlds, clock)
}

pub(super) fn solve_links(
    actors: &[SkinnedActor],
    links: &[ActorLink],
    state: &FrameState,
) -> Vec<Option<Sample>> {
    // Pre-solve any active two-rig links (such as holding hands) in world space.
    let mut linked_samples: Vec<Option<Sample>> = vec![None; actors.len()];
    if !links.is_empty() {
        let active_links: Vec<(&ActorLink, f32)> = links
            .iter()
            .filter_map(|link| {
                let w = link_weight_at(link, state.tick);
                (w > 0.0).then_some((link, w))
            })
            .collect();
        if !active_links.is_empty() {
            let mut states: Vec<
                Option<(
                    Vec<[[f64; 4]; 4]>,
                    Vec<[[f64; 4]; 4]>,
                    AnimationClock,
                    WorldBox,
                )>,
            > = vec![None; actors.len()];
            for &(link, _) in &active_links {
                for idx in [link.actor_a, link.actor_b] {
                    if states[idx].is_none()
                        && actors[idx].free.is_none()
                        && actors[idx].retarget.is_none()
                    {
                        let actor = &actors[idx];
                        let space = state
                            .object(&actor.name)
                            .and_then(|o| o.space().ok())
                            .unwrap_or(actor.rest_box);
                        let (locals, worlds, clock) =
                            actor_locals_and_worlds(actor, state, space, true);
                        states[idx] = Some((locals, worlds, clock, space));
                    }
                }
            }
            let mut linked_hands = BTreeMap::<usize, BTreeSet<u32>>::new();
            for (link, weight) in active_links {
                if link.actor_a == link.actor_b {
                    continue;
                }
                let (lo, hi, a_is_lo) = if link.actor_a < link.actor_b {
                    (link.actor_a, link.actor_b, true)
                } else {
                    (link.actor_b, link.actor_a, false)
                };
                let (left, right) = states.split_at_mut(hi);
                let (Some(st_lo), Some(st_hi)) = (&mut left[lo], &mut right[0]) else {
                    continue;
                };
                let (st_a, st_b) = if a_is_lo {
                    (st_lo, st_hi)
                } else {
                    (st_hi, st_lo)
                };
                linked_hands
                    .entry(link.actor_a)
                    .or_default()
                    .insert(link.chain_a.arm[2]);
                linked_hands
                    .entry(link.actor_b)
                    .or_default()
                    .insert(link.chain_b.arm[2]);
                let actor_a = &actors[link.actor_a];
                let actor_b = &actors[link.actor_b];
                let skel_a = actor_a
                    .mesh
                    .skeleton
                    .as_ref()
                    .expect("skinned actor has skeleton");
                let skel_b = actor_b
                    .mesh
                    .skeleton
                    .as_ref()
                    .expect("skinned actor has skeleton");
                let xf_a = RigTransform {
                    actor_middle: st_a.3.middle,
                    actor_turn: st_a.3.turn,
                    actor_size: st_a.3.size,
                    mesh_middle: actor_a.mesh.middle(),
                    mesh_size: actor_a.mesh.size(),
                };
                let xf_b = RigTransform {
                    actor_middle: st_b.3.middle,
                    actor_turn: st_b.3.turn,
                    actor_size: st_b.3.size,
                    mesh_middle: actor_b.mesh.middle(),
                    mesh_size: actor_b.mesh.size(),
                };
                solve_two_rig_hand_link_locals(
                    skel_a,
                    &mut st_a.0,
                    &mut st_a.1,
                    &xf_a,
                    link.chain_a,
                    skel_b,
                    &mut st_b.0,
                    &mut st_b.1,
                    &xf_b,
                    link.chain_b,
                    HandLinkParams {
                        bias: link.bias,
                        pull: link.pull,
                        weight,
                    },
                );
            }
            for (idx, st) in states.into_iter().enumerate() {
                if let Some((mut locals, mut worlds, clock, space)) = st {
                    let skel = actors[idx]
                        .mesh
                        .skeleton
                        .as_ref()
                        .expect("skinned actor has skeleton");
                    let actor = &actors[idx];
                    if goals(actor, state).iter().any(|goal| goal.weight > 0.0) {
                        let linked = linked_hands.remove(&idx).unwrap_or_default();
                        let mut ik = actor_ik(actor, state, space);
                        let gaze = performed_look(actor, state, &ik).map(|index| ik.remove(index));
                        ik.retain(|constraint| {
                            constraint.kind != rendom_mesh::IkKind::LookAt
                                && constraint
                                    .chain
                                    .last()
                                    .is_some_and(|node| !linked.contains(node))
                        });
                        skel.apply_ik_to_locals(&mut locals, &mut worlds, &ik);
                        apply_turn_goals(
                            actor,
                            skel,
                            state,
                            space,
                            &mut locals,
                            &mut worlds,
                            &linked,
                        );
                        if let Some(gaze) = &gaze {
                            aim_head(skel, &mut locals, &mut worlds, gaze);
                        }
                    }
                    let bones = skel.worlds_to_skin_bones(&worlds);
                    linked_samples[idx] = Some(Sample {
                        bones,
                        clock,
                        space,
                    });
                }
            }
        }
    }
    linked_samples
}
