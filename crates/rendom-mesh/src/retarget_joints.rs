//! Fit a skeleton to named position observations, with optional planted-foot IK.

use super::{
    DEFAULT_PLANT_HEIGHT, DEFAULT_PLANT_SPEED, Mat4d, Q4, Skeleton, V3, append_baked_clip,
    decompose_trs, eval_worlds_from_locals, level_foot_rotation, pos_of, q_from_two_vecs, q_inv,
    q_mul, q_rot, q_slerp, sample_times, set_node_world_tr, sole_vertices,
    solve_two_bone_with_reach, v_add, v_dot, v_len, v_norm, v_scale, v_sub, world_rot,
};
use rendom_core::{Error, Failure};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JointTable {
    names: Vec<String>,
    parents: Vec<Option<usize>>,
    times: Vec<f32>,
    people: Vec<Person>,
    #[serde(default)]
    feet: Vec<Foot>,
    #[serde(default)]
    limbs: Vec<[String; 3]>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Person {
    positions: Vec<Vec<V3>>,
    /// Scale of the model's instance in the scene. The GLB retains its bind lengths.
    #[serde(default = "unit_scale")]
    scale: f64,
    #[serde(default)]
    ground: Vec<Vec<f64>>,
    #[serde(default)]
    root: Vec<[f64; 4]>,
}

fn unit_scale() -> f64 {
    1.0
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Foot {
    chain: [String; 3],
    contact: String,
    contact_height: f64,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JointMap {
    #[serde(default)]
    bones: BTreeMap<String, Option<String>>,
    #[serde(default)]
    markers: BTreeMap<String, Marker>,
    root: Option<String>,
    pose: Option<Pose>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pose {
    clip: String,
    time: f32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Marker {
    bone: String,
    /// Offset in the bone's local coordinates.
    offset: V3,
}

#[derive(Debug, Serialize)]
pub struct JointMetrics {
    pub frames: usize,
    pub mapped_joints: usize,
    pub mean_joint_error_mm: f64,
    pub max_joint_error_mm: f64,
    pub planted_samples: usize,
    pub max_foot_slide_mm: f64,
    pub max_ground_error_mm: f64,
    pub jump_frames: Vec<usize>,
}

fn invalid(message: impl Into<String>) -> Error {
    Error::new(
        Failure::Refused,
        "retarget.invalid",
        message,
        "see the joint table format in rendom guide joints",
    )
}

fn unknown(name: &str) -> Error {
    Error::new(
        Failure::NotFound,
        "retarget.unknown_bone",
        format!("unknown joint {name:?}"),
        "use an existing joint name or explicitly skip the observation in --map",
    )
}

struct Binding {
    by_bone: Vec<Option<usize>>,
    rest_points: Vec<V3>,
    children: Vec<Vec<usize>>,
}

impl JointTable {
    fn validate(&self, person: usize) -> Result<&Person, Error> {
        let person = self
            .people
            .get(person)
            .ok_or_else(|| invalid("person index is out of range"))?;
        if self.names.is_empty()
            || self.names.iter().any(String::is_empty)
            || self.names.iter().collect::<BTreeSet<_>>().len() != self.names.len()
            || self.parents.len() != self.names.len()
            || self.parents[0].is_some()
            || self
                .parents
                .iter()
                .enumerate()
                .skip(1)
                .any(|(i, p)| !p.is_some_and(|p| p < i))
        {
            return Err(invalid(
                "expected unique names and a single parent-first joint hierarchy",
            ));
        }
        if self.times.is_empty()
            || self.times[0] < 0.0
            || self.times.iter().any(|t| !t.is_finite())
            || self.times.windows(2).any(|pair| pair[0] >= pair[1])
            || person.positions.len() != self.times.len()
            || person.positions.iter().any(|row| {
                row.len() != self.names.len() || row.iter().flatten().any(|v| !v.is_finite())
            })
            || !person.scale.is_finite()
            || person.scale <= 0.0
            || (!person.ground.is_empty()
                && (person.ground.len() != self.times.len()
                    || person.ground.iter().any(|row| {
                        row.len() != self.feet.len() || row.iter().any(|v| !v.is_finite())
                    })))
            || (!person.root.is_empty()
                && (person.root.len() != self.times.len()
                    || person.root.iter().flatten().any(|v| !v.is_finite())))
        {
            return Err(invalid(
                "expected finite positions, ground heights and increasing sample times",
            ));
        }
        Ok(person)
    }

    fn binding(&self, target: &Skeleton, map: &JointMap, rest: &[Mat4d]) -> Result<Binding, Error> {
        for name in map.bones.keys().chain(map.markers.keys()) {
            if !self.names.contains(name) {
                return Err(unknown(name));
            }
        }
        let mut by_bone = vec![None; rest.len()];
        let mut rest_points = vec![[0.0; 3]; self.names.len()];
        let mut children = vec![vec![]; self.names.len()];
        let mut source_bones = vec![None; self.names.len()];
        for (i, name) in self.names.iter().enumerate() {
            let mut parent = self.parents[i];
            while let Some(p) = parent {
                if source_bones[p].is_some() {
                    break;
                }
                parent = self.parents[p];
            }
            if let Some(marker) = map.markers.get(name) {
                if map.bones.contains_key(name) || marker.offset.iter().any(|v| !v.is_finite()) {
                    return Err(invalid(format!("invalid marker {name:?}")));
                }
                let bone = super::require_node(target, &marker.bone, "target")?;
                if parent.and_then(|p| source_bones[p]) != Some(bone) {
                    return Err(invalid(format!(
                        "marker {name:?} must be a child of its bone"
                    )));
                }
                let m = &rest[bone];
                rest_points[i] = std::array::from_fn(|r| {
                    m[3][r] + (0..3).map(|c| m[c][r] * marker.offset[c]).sum::<f64>()
                });
            } else {
                let target_name = match map.bones.get(name) {
                    Some(None) => continue,
                    Some(Some(name)) => name,
                    None => name,
                };
                let bone = super::require_node(target, target_name, "target")?;
                if by_bone[bone].replace(i).is_some() {
                    return Err(invalid(format!(
                        "target bone {target_name:?} is mapped more than once"
                    )));
                }
                if let Some(ancestor) = parent.and_then(|p| source_bones[p]) {
                    let mut candidate = target.nodes[bone].parent;
                    while let Some(node) = candidate {
                        if node as usize == ancestor {
                            break;
                        }
                        candidate = target.nodes[node as usize].parent;
                    }
                    if candidate.is_none() {
                        return Err(invalid(format!(
                            "target bone {target_name:?} is outside its mapped parent's branch"
                        )));
                    }
                }
                rest_points[i] = pos_of(&rest[bone]);
                source_bones[i] = Some(bone);
            }
            if let Some(parent) = parent {
                children[parent].push(i);
            }
        }
        if source_bones[0].is_none() {
            return Err(invalid("the root observation must map to a bone"));
        }
        Ok(Binding {
            by_bone,
            rest_points,
            children,
        })
    }
}

fn projected(unit: V3, hint: V3) -> V3 {
    v_sub(hint, v_scale(unit, v_dot(unit, hint)))
}

/// Fit an outgoing axis and use the best available second direction as a twist observation.
/// Near a straight limb, phase out the bend plane as it becomes unobservable.
fn aim(joint: usize, bind: &Binding, points: &[V3], inherited: Q4) -> Q4 {
    let rest_delta = |other| v_sub(bind.rest_points[other], bind.rest_points[joint]);
    let delta = |other| v_sub(points[other], points[joint]);
    let children = &bind.children[joint];
    let Some((child, rest_dir, dir)) = children
        .iter()
        .find_map(|&child| Some((child, v_norm(rest_delta(child))?, v_norm(delta(child))?)))
    else {
        return inherited;
    };
    let swing = q_mul(q_from_two_vecs(q_rot(inherited, rest_dir), dir), inherited);
    let candidates = children
        .iter()
        .copied()
        .filter(|&other| other != child)
        .chain(bind.children[child].iter().copied());
    let twist = candidates
        .filter_map(|other| {
            let observed = projected(dir, v_norm(delta(other))?);
            let rest = projected(rest_dir, v_norm(rest_delta(other))?);
            let confidence = v_len(rest) * v_len(observed);
            Some((confidence, v_norm(rest)?, v_norm(observed)?))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0));
    if let Some((confidence, rest, observed)) = twist {
        let twist = q_from_two_vecs(q_rot(swing, rest), observed);
        q_slerp(
            swing,
            q_mul(twist, swing),
            super::smooth_unit((confidence / 0.08).clamp(0.0, 1.0)),
        )
    } else {
        swing
    }
}

struct Leg {
    limb: Limb,
    sole_local: Vec<V3>,
    ball_local: Option<V3>,
    plants: Vec<Option<Plant>>,
}

struct Limb {
    bones: [u32; 3],
    source: [usize; 3],
}

fn observation(table: &JointTable, name: &str) -> Result<usize, Error> {
    table
        .names
        .iter()
        .position(|n| n == name)
        .ok_or_else(|| unknown(name))
}

fn limb(
    table: &JointTable,
    names: &[String; 3],
    target: &Skeleton,
    bind: &Binding,
) -> Result<Limb, Error> {
    let node_of = |i| {
        bind.by_bone
            .iter()
            .position(|source| *source == Some(i))
            .map(|n| n as u32)
            .ok_or_else(|| {
                invalid(format!(
                    "chain joint {:?} must map to a bone",
                    table.names[i]
                ))
            })
    };
    let [a, b, e] = names;
    let source = [
        observation(table, a)?,
        observation(table, b)?,
        observation(table, e)?,
    ];
    let bones = [
        node_of(source[0])?,
        node_of(source[1])?,
        node_of(source[2])?,
    ];
    if target.nodes[bones[2] as usize].parent != Some(bones[1])
        || target.nodes[bones[1] as usize].parent != Some(bones[0])
    {
        return Err(invalid(format!(
            "chain {names:?} must map to three consecutive bones"
        )));
    }
    Ok(Limb { bones, source })
}

#[derive(Clone, Copy)]
struct Plant {
    id: usize,
    anchor: V3,
}

fn legs(
    table: &JointTable,
    person: &Person,
    target: &Skeleton,
    bind: &Binding,
    rest: &[Mat4d],
) -> Result<Vec<Leg>, Error> {
    if table.feet.is_empty() {
        return Err(invalid(
            "--lock-feet needs foot definitions in the joint table",
        ));
    }
    table
        .feet
        .iter()
        .enumerate()
        .map(|(foot_id, foot)| {
            let limb = limb(table, &foot.chain, target, bind)?;
            let bones = limb.bones;
            let contact = observation(table, &foot.contact)?;
            let ankle = bones[2] as usize;
            if !foot.contact_height.is_finite() {
                return Err(invalid("foot contact height must be finite"));
            }
            let toe = bind
                .by_bone
                .iter()
                .position(|source| *source == Some(contact))
                .filter(|&toe| target.nodes[toe].parent == Some(bones[2]));
            let mut vertices = sole_vertices(target, ankle);
            if let Some(toe) = toe {
                vertices.extend(sole_vertices(target, toe));
            }
            let ball_local = toe.map(|toe| super::inv_rigid_pos(&rest[ankle], pos_of(&rest[toe])));
            let sole_local = if vertices.is_empty() {
                let mut sole = pos_of(&rest[ankle]);
                sole[2] = 0.0;
                vec![super::inv_rigid_pos(&rest[ankle], sole)]
            } else {
                vertices
                    .into_iter()
                    .map(|i| {
                        super::inv_rigid_pos(&rest[ankle], target.rest_places[i].map(f64::from))
                    })
                    .collect()
            };
            let mut plants = vec![None; table.times.len()];
            let ground = |i: usize| person.ground.get(i).map_or(0.0, |row| row[foot_id]);
            let point = |i: usize| person.positions[i][contact];
            let low = |i: usize| {
                (point(i)[2] - ground(i) - foot.contact_height).abs()
                    <= f64::from(DEFAULT_PLANT_HEIGHT)
            };
            let mut start = 0;
            let mut next_id = 0usize;
            while start + 1 < plants.len() {
                let mut end = start;
                while end + 1 < plants.len()
                    && low(end)
                    && low(end + 1)
                    && (ground(end + 1) - ground(start)).abs() <= 0.001
                    && v_len(v_sub(point(end + 1), point(end)))
                        <= f64::from(
                            DEFAULT_PLANT_SPEED * (table.times[end + 1] - table.times[end]),
                        )
                    && v_len(v_sub(point(end + 1), point(start))) <= 0.035
                {
                    end += 1;
                }
                if end > start && table.times[end] - table.times[start] >= 0.04 {
                    let center = (start + end) / 2;
                    let mid = point(center);
                    let anchor = v_scale([mid[0], mid[1], ground(start)], person.scale.recip());
                    plants[start..=end].fill(Some(Plant { id: next_id, anchor }));
                    next_id += 1;
                }
                start = end + 1;
            }
            Ok(Leg {
                limb,
                sole_local,
                ball_local,
                plants,
            })
        })
        .collect()
}

fn ankle_offset(ankle: &Mat4d, point: V3) -> V3 {
    std::array::from_fn(|r| (0..3).map(|c| ankle[c][r] * point[c]).sum())
}

fn sole_height(leg: &Leg, ankle: &Mat4d, turn: Q4) -> f64 {
    leg.sole_local
        .iter()
        .map(|&p| q_rot(turn, ankle_offset(ankle, p))[2])
        .min_by(f64::total_cmp)
        .expect("at least one sole point")
}

/// Stabilize a two-bone bend pole across frames in the parent bone's frame when nearly straight.
/// Frame 0 has no prior pole and matches the raw bend plane identically.
fn stable_pole(
    start: V3,
    mid: V3,
    end: V3,
    parent_rot: Q4,
    dt: f64,
    prev_local: &mut Option<V3>,
) -> Option<V3> {
    let chord = v_sub(end, start);
    let chord_len = v_len(chord);
    if chord_len < 1e-6 {
        return Some(mid);
    }
    let chord_dir = v_scale(chord, 1.0 / chord_len);
    let v_sm = v_sub(mid, start);
    let l_sm = v_len(v_sm);
    let perp = projected(chord_dir, v_sm);
    let perp_len = v_len(perp);
    let sin_bend = if l_sm > 1e-6 {
        (perp_len / l_sm).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let obs_dir = if perp_len > 1e-6 {
        Some(v_scale(perp, 1.0 / perp_len))
    } else {
        None
    };
    let prev_dir = prev_local.and_then(|p| v_norm(projected(chord_dir, q_rot(parent_rot, p))));
    let dir = match (obs_dir, prev_dir) {
        (Some(obs), Some(prev_d)) if dt > 0.0 => {
            let cos_a = v_dot(prev_d, obs).clamp(-1.0, 1.0);
            let ang = cos_a.acos();
            let blend = super::smooth_unit((sin_bend / 0.45).clamp(0.0, 1.0));
            let max_step = (3.0 + 11.0 * blend) * dt;
            if ang <= max_step || ang < 1e-6 {
                obs
            } else if ang > std::f64::consts::PI - 1e-4 {
                prev_d
            } else {
                let t = (max_step / ang).clamp(0.0, 1.0);
                let sin_a = ang.sin();
                let a = ((1.0 - t) * ang).sin() / sin_a;
                let b = (t * ang).sin() / sin_a;
                v_norm(v_add(v_scale(prev_d, a), v_scale(obs, b))).unwrap_or(prev_d)
            }
        }
        (Some(obs), _) => obs,
        (None, Some(prev_d)) => prev_d,
        (None, None) => return Some(mid),
    };
    *prev_local = Some(q_rot(q_inv(parent_rot), dir));
    let mid_chord = v_add(start, v_scale(chord, 0.5));
    Some(v_add(mid_chord, v_scale(dir, 0.5)))
}

/// Bake in the source time domain. Original sample instants are retained even when a bake rate is supplied.
pub fn bake(
    table: &JointTable,
    target: &Skeleton,
    target_glb: &[u8],
    map: &JointMap,
    person: usize,
    fps: Option<f32>,
    lock_feet: bool,
    name: &str,
) -> Result<(Vec<u8>, JointMetrics), Error> {
    let person = table.validate(person)?;
    let rest_locals = target.eval_locals(None, 0.0, false);
    let rest = eval_worlds_from_locals(target, &rest_locals);
    let binding = table.binding(target, map, &rest)?;
    let root = binding
        .by_bone
        .iter()
        .position(|i| *i == Some(0))
        .expect("validated root mapping");
    let motion_root = match &map.root {
        Some(name) => {
            let bone = super::require_node(target, name, "target")?;
            if target.nodes[root].parent.map(|p| p as usize) != Some(bone) || person.root.is_empty()
            {
                return Err(invalid(
                    "the motion root must directly parent the first mapped bone and have root samples",
                ));
            }
            Some(bone)
        }
        None if !person.root.is_empty() => {
            return Err(invalid("root samples need a target root name in --map"));
        }
        None => None,
    };
    let base_locals = if let Some(pose) = &map.pose {
        let clip = target
            .clip_index(&pose.clip)
            .ok_or_else(|| invalid(format!("unknown pose clip {:?}", pose.clip)))?;
        if !pose.time.is_finite() || pose.time < 0.0 || pose.time > target.clips[clip].duration {
            return Err(invalid("pose time is outside its clip"));
        }
        target
            .eval_locals(Some(clip), pose.time, false)
            .iter()
            .enumerate()
            .map(|(i, m)| {
                if binding.by_bone[i].is_some() || motion_root == Some(i) {
                    return rest_locals[i];
                }
                let (translation, _, scale) = decompose_trs(&rest_locals[i]);
                let (_, rotation, _) = decompose_trs(m);
                super::trs_to_mat4d(translation, rotation, scale)
            })
            .collect()
    } else {
        rest_locals
    };
    let base_worlds = eval_worlds_from_locals(target, &base_locals);
    let legs = if lock_feet {
        legs(table, person, target, &binding, &rest)?
    } else {
        Vec::new()
    };
    let limbs = table
        .limbs
        .iter()
        .map(|chain| limb(table, chain, target, &binding))
        .collect::<Result<Vec<_>, _>>()?;
    let times = &table.times;
    let n_frames = times.len();

    // First pass: FK pose for every frame and planted-frame ankle correction offsets.
    // Holding full contact lock across [plant.start..=plant.end] and easing the correction
    // offset in swing (before touchdown and after liftoff) eliminates contact-edge snaps
    // without letting planted feet slide.
    let mut fk_frames = Vec::with_capacity(n_frames);
    let mut plant_deltas = vec![vec![None::<V3>; n_frames]; legs.len()];
    let mut plant_support = vec![vec![None::<Q4>; n_frames]; legs.len()];
    for (frame, row) in person.positions.iter().enumerate() {
        let points: Vec<_> = row
            .iter()
            .map(|p| v_scale(*p, person.scale.recip()))
            .collect();
        let mut locals = base_locals.clone();
        let mut worlds = base_worlds.clone();
        if let Some(bone) = motion_root {
            let [x, y, z, yaw] = person.root[frame];
            let rotation = q_mul(
                super::axis_turn([0.0, 0.0, 1.0], yaw),
                world_rot(&rest[bone]),
            );
            set_node_world_tr(
                target,
                &mut locals,
                &mut worlds,
                bone,
                Some(v_scale([x, y, z], person.scale.recip())),
                rotation,
            );
        }
        for (bone, source) in binding.by_bone.iter().enumerate() {
            let Some(source) = *source else { continue };
            let rest_rot = world_rot(&rest[bone]);
            let inherited = q_mul(world_rot(&worlds[bone]), q_inv(rest_rot));
            let delta = aim(source, &binding, &points, inherited);
            set_node_world_tr(
                target,
                &mut locals,
                &mut worlds,
                bone,
                (bone == root).then_some(points[0]),
                q_mul(delta, rest_rot),
            );
        }
        for (i, leg) in legs.iter().enumerate() {
            let Some(plant) = leg.plants[frame] else {
                continue;
            };
            let e = leg.limb.bones[2] as usize;
            let fk_rotation = world_rot(&worlds[e]);
            let observed = points[leg.limb.source[2]];
            let support_rotation = if leg.ball_local.is_some() {
                fk_rotation
            } else {
                level_foot_rotation(fk_rotation, world_rot(&rest[e]))
            };
            let to_support = q_mul(support_rotation, q_inv(fk_rotation));
            let sole = sole_height(leg, &worlds[e], to_support);
            let ball = leg
                .ball_local
                .map_or([0.0; 3], |p| ankle_offset(&worlds[e], p));
            let desired = v_sub(plant.anchor, [ball[0], ball[1], sole]);
            plant_deltas[i][frame] = Some(v_sub(desired, observed));
            plant_support[i][frame] = Some(support_rotation);
        }
        fk_frames.push((points, locals, worlds));
    }

    // Precompute previous and next planted frame index for each swing frame.
    let mut prev_planted = vec![vec![None::<usize>; n_frames]; legs.len()];
    let mut next_planted = vec![vec![None::<usize>; n_frames]; legs.len()];
    for (i, leg) in legs.iter().enumerate() {
        let mut last = None;
        for f in 0..n_frames {
            if leg.plants[f].is_some() {
                last = Some(f);
            }
            prev_planted[i][f] = last;
        }
        let mut next = None;
        for f in (0..n_frames).rev() {
            if leg.plants[f].is_some() {
                next = Some(f);
            }
            next_planted[i][f] = next;
        }
    }

    let mut translations = vec![Vec::with_capacity(n_frames); rest.len()];
    let mut rotations = vec![Vec::with_capacity(n_frames); rest.len()];
    let mut metrics = JointMetrics {
        frames: n_frames,
        mapped_joints: binding.by_bone.iter().flatten().count(),
        mean_joint_error_mm: 0.0,
        max_joint_error_mm: 0.0,
        planted_samples: 0,
        max_foot_slide_mm: 0.0,
        max_ground_error_mm: 0.0,
        jump_frames: Vec::new(),
    };
    let mm = person.scale * 1000.0;
    let fade = 0.095_f32;
    let mut previous_residual = vec![[0.0; 3]; rest.len()];
    let mut previous_sole: Vec<Option<(usize, V3)>> = vec![None; legs.len()];
    let mut limb_poles = vec![None::<V3>; limbs.len()];
    let mut prev_pelvis_drop = 0.0_f64;

    for (frame, (points, mut locals, mut worlds)) in fk_frames.into_iter().enumerate() {
        let dt = if frame > 0 {
            f64::from((times[frame] - times[frame - 1]).max(0.0))
        } else {
            0.0
        };
        let mut goals = Vec::with_capacity(legs.len());
        let mut pelvis_drop: f64 = 0.0;
        for (i, leg) in legs.iter().enumerate() {
            let [a, b, e] = leg.limb.bones.map(|n| n as usize);
            let ankle = pos_of(&worlds[e]);
            let fk_rotation = world_rot(&worlds[e]);
            let observed = points[leg.limb.source[2]];
            let (goal, rotation, pelvis_weight, locked) = if let Some(delta) = plant_deltas[i][frame] {
                let support_rotation = plant_support[i][frame].unwrap_or(fk_rotation);
                (v_add(observed, delta), support_rotation, 1.0, true)
            } else {
                let prev_f = prev_planted[i][frame];
                let next_f = next_planted[i][frame];
                let gap = match (prev_f, next_f) {
                    (Some(pf), Some(nf)) => (times[nf] - times[pf]).max(1e-6),
                    _ => f32::INFINITY,
                };
                let span = fade.min(gap);
                let w_prev = prev_f.map_or(0.0, |pf| {
                    super::smooth_unit(
                        (1.0 - f64::from((times[frame] - times[pf]) / span)).clamp(0.0, 1.0),
                    )
                });
                let w_next = next_f.map_or(0.0, |nf| {
                    super::smooth_unit(
                        (1.0 - f64::from((times[nf] - times[frame]) / span)).clamp(0.0, 1.0),
                    )
                });
                let mut delta = [0.0; 3];
                if let Some(pf) = prev_f {
                    if w_prev > 0.0 {
                        delta = v_add(delta, v_scale(plant_deltas[i][pf].unwrap(), w_prev));
                    }
                }
                if let Some(nf) = next_f {
                    if w_next > 0.0 {
                        delta = v_add(delta, v_scale(plant_deltas[i][nf].unwrap(), w_next));
                    }
                }
                let ease_w = (w_prev + w_next).clamp(0.0, 1.0);
                let support_rotation = if leg.ball_local.is_some() {
                    fk_rotation
                } else {
                    q_slerp(
                        fk_rotation,
                        level_foot_rotation(fk_rotation, world_rot(&rest[e])),
                        ease_w,
                    )
                };
                (v_add(observed, delta), support_rotation, ease_w, false)
            };
            if pelvis_weight > 0.0 {
                let hip = pos_of(&worlds[a]);
                let lengths = v_len(v_sub(hip, pos_of(&worlds[b])))
                    + v_len(v_sub(pos_of(&worlds[b]), ankle));
                let reach = lengths * 0.997;
                let diff = v_sub(hip, goal);
                pelvis_drop = pelvis_drop.max(
                    pelvis_weight
                        * (diff[2]
                            - (reach * reach - diff[0] * diff[0] - diff[1] * diff[1])
                                .max(0.0)
                                .sqrt())
                        .max(0.0),
                );
            }
            goals.push((i, goal, rotation, locked));
        }
        let raw_drop = pelvis_drop.min(0.12 / person.scale);
        let smooth_drop = if frame > 0 {
            raw_drop.max((prev_pelvis_drop - (0.55 / person.scale) * dt).max(0.0))
        } else {
            raw_drop
        };
        prev_pelvis_drop = smooth_drop;
        if smooth_drop > 0.0 {
            let mut pelvis = pos_of(&worlds[root]);
            pelvis[2] -= smooth_drop;
            let rotation = world_rot(&worlds[root]);
            set_node_world_tr(
                target,
                &mut locals,
                &mut worlds,
                root,
                Some(pelvis),
                rotation,
            );
        }
        for (idx, limb) in limbs.iter().enumerate() {
            let parent_rot = target.nodes[limb.bones[0] as usize]
                .parent
                .map_or([0.0, 0.0, 0.0, 1.0], |p| world_rot(&worlds[p as usize]));
            let pole = stable_pole(
                points[limb.source[0]],
                points[limb.source[1]],
                points[limb.source[2]],
                parent_rot,
                dt,
                &mut limb_poles[idx],
            );
            solve_two_bone_with_reach(
                &target.nodes,
                &mut locals,
                &mut worlds,
                &limb.bones,
                points[limb.source[2]],
                pole,
                1.0,
                0.999,
            );
        }
        for (i, goal, rotation, locked) in goals {
            let leg = &legs[i];
            let ankle = leg.limb.bones[2] as usize;
            solve_two_bone_with_reach(
                &target.nodes,
                &mut locals,
                &mut worlds,
                &leg.limb.bones,
                goal,
                Some(points[leg.limb.source[1]]),
                1.0,
                0.997,
            );
            set_node_world_tr(target, &mut locals, &mut worlds, ankle, None, rotation);
            if locked {
                let plant = leg.plants[frame].expect("planted foot goal");
                let ankle_world = &worlds[ankle];
                let ball = leg
                    .ball_local
                    .map_or([0.0; 3], |p| ankle_offset(ankle_world, p));
                let now = v_add(pos_of(ankle_world), ball);
                if let Some((prev_id, before)) = previous_sole[i] {
                    if prev_id == plant.id {
                        metrics.max_foot_slide_mm = metrics
                            .max_foot_slide_mm
                            .max(person.scale * super::ground_mm(now, before));
                    }
                }
                previous_sole[i] = Some((plant.id, now));
                let sole = sole_height(leg, ankle_world, [0.0, 0.0, 0.0, 1.0]);
                metrics.max_ground_error_mm = metrics
                    .max_ground_error_mm
                    .max(mm * (ankle_world[3][2] + sole - plant.anchor[2]).abs());
                metrics.planted_samples += 1;
            } else {
                previous_sole[i] = None;
            }
        }
        let mut jump = false;
        for (i, local) in locals.iter().enumerate() {
            let (translation, rotation, _) = decompose_trs(local);
            translations[i].push(translation);
            rotations[i].push(rotation);
            if let Some(source) = binding.by_bone[i] {
                let residual = v_sub(pos_of(&worlds[i]), points[source]);
                let error = v_len(residual) * mm;
                metrics.mean_joint_error_mm += error;
                metrics.max_joint_error_mm = metrics.max_joint_error_mm.max(error);
                if frame > 0
                    && v_len(v_sub(residual, previous_residual[i])) * person.scale
                        > 2.4 * f64::from(times[frame] - times[frame - 1])
                {
                    jump = true;
                }
                previous_residual[i] = residual;
            }
        }
        if jump {
            metrics.jump_frames.push(frame);
        }
    }
    metrics.mean_joint_error_mm /= (metrics.mapped_joints * metrics.frames) as f64;

    let mut output_times = times.clone();
    if let Some(fps) = fps {
        if !(fps > 0.0 && fps <= 480.0) {
            return Err(invalid("fps must be in (0, 480]"));
        }
        let start = times[0];
        let duration = times[times.len() - 1] - start;
        if f64::from(duration) * f64::from(fps) > 1_000_000.0 {
            return Err(invalid(
                "fps and duration would create more than one million samples",
            ));
        }
        output_times.extend(sample_times(duration, fps).into_iter().map(|t| t + start));
        output_times.sort_unstable_by(f32::total_cmp);
        output_times.dedup();
        let spans: Vec<_> = output_times
            .iter()
            .map(|time| {
                let lo = times.partition_point(|t| t <= time).saturating_sub(1);
                let hi = (lo + 1).min(times.len() - 1);
                let weight = if lo == hi {
                    0.0
                } else {
                    (*time - times[lo]) / (times[hi] - times[lo])
                };
                (lo, hi, weight)
            })
            .collect();
        for track in &mut translations {
            *track = spans
                .iter()
                .map(|&(lo, hi, w)| {
                    std::array::from_fn(|c| track[lo][c] + w * (track[hi][c] - track[lo][c]))
                })
                .collect();
        }
        for track in &mut rotations {
            *track = spans
                .iter()
                .map(|&(lo, hi, w)| {
                    super::q_to_turn(q_slerp(
                        super::turn_to_q(track[lo]),
                        super::turn_to_q(track[hi]),
                        f64::from(w),
                    ))
                })
                .collect();
        }
    }
    Ok((
        append_baked_clip(
            target,
            target_glb,
            &output_times,
            &translations,
            &rotations,
            name,
            false,
        )?,
        metrics,
    ))
}
