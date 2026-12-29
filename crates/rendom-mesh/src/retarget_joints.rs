//! Fit a skeleton to named position observations, with optional planted-foot IK.

use super::{
    DEFAULT_PLANT_HEIGHT, DEFAULT_PLANT_SPEED, Mat4d, Q4, Skeleton, V3, append_baked_clip,
    axis_turn, decompose_trs, eval_worlds_from_locals, level_foot_rotation, pos_of,
    q_from_two_vecs, q_inv, q_mul, q_rot, q_slerp, sample_times, set_node_world_tr,
    smooth_unit, sole_vertices, solve_two_bone_with_reach, v_add, v_cross, v_dot, v_len, v_norm,
    v_scale, v_sub, world_rot,
};
use rendom_core::{Error, Failure};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// One solid box (stair tread, stone, or floor slab) in the clip's Z-up gravity frame.
#[derive(Clone, Copy, Debug)]
pub struct GroundBox {
    pub center: V3,
    pub inv_turn: Q4,
    pub half: V3,
}

impl GroundBox {
    /// Axis-aligned ground box spanning `min..=max` in world metres.
    pub fn aabb(min: V3, max: V3) -> Self {
        Self {
            center: [
                0.5 * (min[0] + max[0]),
                0.5 * (min[1] + max[1]),
                0.5 * (min[2] + max[2]),
            ],
            inv_turn: [0.0, 0.0, 0.0, 1.0],
            half: [
                0.5 * (max[0] - min[0]).abs(),
                0.5 * (max[1] - min[1]).abs(),
                0.5 * (max[2] - min[2]).abs(),
            ],
        }
    }

    /// Top Z of this box if horizontal `(x, y)` lies inside its footprint.
    pub fn top_at(&self, x: f64, y: f64) -> Option<f64> {
        let local = q_rot(self.inv_turn, [x - self.center[0], y - self.center[1], 0.0]);
        if local[0].abs() <= self.half[0] + 1e-4 && local[1].abs() <= self.half[1] + 1e-4 {
            Some(self.center[2] + self.half[2])
        } else {
            None
        }
    }

    fn bottom(&self) -> f64 {
        self.center[2] - self.half[2]
    }
}

/// Collection of solid ground boxes (such as stair treads from a scene) queried during retargeting.
#[derive(Clone, Debug, Default)]
pub struct GroundSurface {
    pub boxes: Vec<GroundBox>,
}

impl GroundSurface {
    pub fn is_empty(&self) -> bool {
        self.boxes.is_empty()
    }

    /// Highest ground top covering `(x, y)` whose underside does not float above `ceiling_z`.
    pub fn height_at(&self, x: f64, y: f64, ceiling_z: f64) -> Option<f64> {
        let mut best: Option<f64> = None;
        for b in &self.boxes {
            if b.bottom() > ceiling_z {
                continue;
            }
            if let Some(top) = b.top_at(x, y) {
                if top <= ceiling_z && best.is_none_or(|cur| top > cur) {
                    best = Some(top);
                }
            }
        }
        best
    }
}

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

impl JointMap {
    /// Set the fallback pose clip and time used for unmapped target bones (e.g. fingers).
    pub fn with_pose(mut self, clip: impl Into<String>, time: f32) -> Self {
        self.pose = Some(Pose {
            clip: clip.into(),
            time,
        });
        self
    }

    /// Add a local marker on a target bone if no mapping or marker exists for `name` yet.
    pub fn with_marker(
        mut self,
        name: impl Into<String>,
        bone: impl Into<String>,
        offset: V3,
    ) -> Self {
        let key = name.into();
        if !self.bones.contains_key(&key) && !self.markers.contains_key(&key) {
            self.markers.insert(
                key,
                Marker {
                    bone: bone.into(),
                    offset,
                },
            );
        }
        self
    }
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
    pub max_ground_penetration_mm: f64,
    pub converted_slide_steps: usize,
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

#[derive(Clone, Copy)]
struct SlideStep {
    /// Desired contact world position (in skeleton units) along the lifted step arc.
    contact: V3,
    /// Heel-lift pitch angle in radians (toe down on liftoff, level at touchdown).
    heel_pitch_rad: f64,
}

struct Leg {
    limb: Limb,
    contact_obs: usize,
    contact_height: f64,
    toe_node: Option<usize>,
    sole_ankle: Vec<V3>,
    sole_toe: Vec<V3>,
    ball_local: Option<V3>,
    ground_z: Vec<f64>,
    plants: Vec<Option<Plant>>,
    slide_steps: Vec<Option<SlideStep>>,
    converted_slides: usize,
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

/// Collect all vertices belonging to the lower 25 mm hull of a foot bone (heel, arch, ball, toe).
fn boot_sole_vertices(target: &Skeleton, bone: usize) -> Vec<usize> {
    let Some(joint) = target
        .joints
        .iter()
        .position(|joint| joint.node as usize == bone)
    else {
        return Vec::new();
    };
    let mut verts: Vec<usize> = target
        .weights
        .iter()
        .enumerate()
        .filter_map(|(i, skin)| {
            let weight: f32 = skin
                .joints
                .map(usize::from)
                .into_iter()
                .zip(skin.weights)
                .filter_map(|(j, w)| (j == joint).then_some(w))
                .sum();
            (weight >= 0.5).then_some(i)
        })
        .collect();
    let lowest = verts
        .iter()
        .map(|&i| target.rest_places[i][2])
        .reduce(f32::min);
    verts.retain(|&i| lowest.is_some_and(|z| target.rest_places[i][2] <= z + 0.025));
    verts
}

/// Keep a compact, representative lower-envelope subset of extremal sole vertices across all 16 horizontal directions.
fn compact_sole(points: Vec<V3>) -> Vec<V3> {
    if points.len() <= 24 {
        return points;
    }
    let mut keep = BTreeSet::new();
    let mut cx = 0.0_f64;
    let mut cy = 0.0_f64;
    for p in &points {
        cx += p[0];
        cy += p[1];
    }
    let inv = 1.0 / points.len() as f64;
    cx *= inv;
    cy *= inv;

    for axis in 0..3 {
        if let Some((i, _)) = points
            .iter()
            .enumerate()
            .min_by(|a, b| a.1[axis].total_cmp(&b.1[axis]))
        {
            keep.insert(i);
        }
        if let Some((i, _)) = points
            .iter()
            .enumerate()
            .max_by(|a, b| a.1[axis].total_cmp(&b.1[axis]))
        {
            keep.insert(i);
        }
    }
    // In each of 16 horizontal angular sectors, keep the lowest vertex and the farthest-out low vertex.
    const SECTORS: usize = 16;
    let mut best_low: [Option<(usize, f64)>; SECTORS] = [None; SECTORS];
    let mut best_rim: [Option<(usize, f64)>; SECTORS] = [None; SECTORS];
    for (i, p) in points.iter().enumerate() {
        let dx = p[0] - cx;
        let dy = p[1] - cy;
        let ang = dy.atan2(dx);
        let sec = (((ang + std::f64::consts::PI) / (2.0 * std::f64::consts::PI)) * SECTORS as f64)
            .floor() as usize
            % SECTORS;
        if best_low[sec].is_none_or(|(_, z)| p[2] < z) {
            best_low[sec] = Some((i, p[2]));
        }
        let score = dx.hypot(dy) - 2.0 * p[2];
        if best_rim[sec].is_none_or(|(_, s)| score > s) {
            best_rim[sec] = Some((i, score));
        }
    }
    for entry in best_low.into_iter().chain(best_rim) {
        if let Some((i, _)) = entry {
            keep.insert(i);
        }
    }
    keep.into_iter().map(|i| points[i]).collect()
}

fn legs(
    table: &JointTable,
    person: &Person,
    target: &Skeleton,
    bind: &Binding,
    rest: &[Mat4d],
    ground_surface: Option<&GroundSurface>,
) -> Result<Vec<Leg>, Error> {
    if table.feet.is_empty() {
        return Err(invalid(
            "--lock-feet needs foot definitions in the joint table",
        ));
    }
    let n_frames = table.times.len();
    let mut built: Vec<Leg> = table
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
            let ankle_verts = {
                let v = boot_sole_vertices(target, ankle);
                if v.is_empty() { sole_vertices(target, ankle) } else { v }
            };
            let toe_verts = toe
                .map(|t| {
                    let v = boot_sole_vertices(target, t);
                    if v.is_empty() { sole_vertices(target, t) } else { v }
                })
                .unwrap_or_default();
            let ball_local = toe.map(|toe| super::inv_rigid_pos(&rest[ankle], pos_of(&rest[toe])));
            let sole_ankle = if ankle_verts.is_empty() && toe_verts.is_empty() {
                let mut sole = pos_of(&rest[ankle]);
                sole[2] = 0.0;
                vec![super::inv_rigid_pos(&rest[ankle], sole)]
            } else {
                compact_sole(
                    ankle_verts
                        .into_iter()
                        .map(|i| {
                            super::inv_rigid_pos(
                                &rest[ankle],
                                target.rest_places[i].map(f64::from),
                            )
                        })
                        .collect(),
                )
            };
            let sole_toe = match toe {
                Some(t) => compact_sole(
                    toe_verts
                        .into_iter()
                        .map(|i| {
                            super::inv_rigid_pos(&rest[t], target.rest_places[i].map(f64::from))
                        })
                        .collect(),
                ),
                None => Vec::new(),
            };
            let hip_node = bones[0] as usize;
            let knee_node = bones[1] as usize;
            let leg_len_world = (v_len(v_sub(pos_of(&rest[hip_node]), pos_of(&rest[knee_node])))
                + v_len(v_sub(pos_of(&rest[knee_node]), pos_of(&rest[ankle]))))
                * person.scale;

            let ground_z: Vec<f64> = (0..n_frames)
                .map(|i| {
                    let pt = person.positions[i][contact];
                    let hip_z = person.positions[i][limb.source[0]][2];
                    let fallback = person.ground.get(i).map_or(0.0, |row| row[foot_id]);
                    ground_surface
                        .filter(|s| !s.is_empty())
                        .and_then(|s| s.height_at(pt[0], pt[1], hip_z + 0.25))
                        .unwrap_or(fallback)
                })
                .collect();

            let mut plants = vec![None; n_frames];
            let point = |i: usize| person.positions[i][contact];
            let low = |i: usize| {
                let dz = point(i)[2] - ground_z[i] - foot.contact_height;
                dz <= f64::from(DEFAULT_PLANT_HEIGHT) && dz >= -0.18
            };
            let reachable = |i: usize, anchor_xy: [f64; 2], g: f64| {
                let hip = person.positions[i][limb.source[0]];
                let ankle_est = [anchor_xy[0], anchor_xy[1], g + foot.contact_height + 0.05 * person.scale];
                // Allow modest pelvis drop (~8 cm) to reach the planted anchor; beyond that, the foot has left support.
                v_len(v_sub(hip, ankle_est)) <= leg_len_world * 1.03 + 0.05
            };
            let mut start = 0;
            let mut next_id = 0usize;
            while start + 1 < plants.len() {
                let mut end = start;
                let s_pt = point(start);
                while end + 1 < plants.len()
                    && low(end)
                    && low(end + 1)
                    && (ground_z[end + 1] - ground_z[start]).abs() <= 0.005
                    && v_len(v_sub(point(end + 1), point(end)))
                        <= f64::from(
                            DEFAULT_PLANT_SPEED * (table.times[end + 1] - table.times[end]),
                        )
                    && v_len(v_sub(point(end + 1), s_pt)) <= 0.035
                    && reachable(end + 1, [s_pt[0], s_pt[1]], ground_z[start])
                {
                    end += 1;
                }
                if end > start && table.times[end] - table.times[start] >= 0.04 {
                    let center = (start + end) / 2;
                    let mid = point(center);
                    let anchor = v_scale([mid[0], mid[1], ground_z[start]], person.scale.recip());
                    plants[start..=end].fill(Some(Plant { id: next_id, anchor }));
                    next_id += 1;
                }
                start = end + 1;
            }
            Ok(Leg {
                limb,
                contact_obs: contact,
                contact_height: foot.contact_height,
                toe_node: toe,
                sole_ankle,
                sole_toe,
                ball_local,
                ground_z,
                plants,
                slide_steps: vec![None; n_frames],
                converted_slides: 0,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;

    // Convert weight-bearing ground slides (foot skidding flush along a tread without lifting)
    // into clean steps: hold weight briefly until support transfers, lift gently, step round, place.
    convert_ground_slides(table, person, &mut built);
    // Shorten spare mid-air toe-down hovers on a flat tread into decisive brief steps.
    shorten_airborne_stalls(table, person, &mut built);
    Ok(built)
}

fn quintic_unit(u: f64) -> f64 {
    let t = u.clamp(0.0, 1.0);
    t * t * t * (10.0 + t * (-15.0 + 6.0 * t))
}

/// Smooth horizontal pelvis shift onto the supporting foot on flat-tread single-leg stands and turns,
/// leading lifts by ~0.14 s so hips move onto support before the free knee rises.
fn compute_pelvis_support_shift(
    table: &JointTable,
    person: &Person,
    legs: &[Leg],
) -> Vec<[f64; 2]> {
    let n_frames = table.times.len();
    let mut raw = vec![[0.0_f64; 2]; n_frames];
    if legs.len() < 2 || n_frames < 3 {
        return raw;
    }
    let inv_scale = person.scale.recip();
    let max_shift_w = 0.095 * person.scale;
    // Mark frames where leg j is lifted or about to lift into a converted step (lead by 0.14 s).
    let mut lifting = vec![vec![false; n_frames]; legs.len()];
    for (j, leg) in legs.iter().enumerate() {
        for f in 0..n_frames {
            let p = person.positions[f][leg.contact_obs];
            let dz = p[2] - leg.ground_z[f] - leg.contact_height;
            if dz > 0.045 || leg.slide_steps[f].is_some() {
                lifting[j][f] = true;
                // Lead the lift so pelvis shifts onto the supporting foot before liftoff.
                let t_f = table.times[f];
                let mut k = f;
                while k > 0 && (t_f - table.times[k - 1]) <= 0.14 {
                    k -= 1;
                    lifting[j][k] = true;
                }
            }
        }
    }
    for f in 0..n_frames {
        // Only apply on flat-tread balance/turns where both feet share the same tread height.
        let g0 = legs[0].ground_z[f];
        if legs.iter().any(|l| (l.ground_z[f] - g0).abs() > 0.025) {
            continue;
        }
        // Identify the single supporting foot (not lifting, and either planted or lowest).
        let mut support_leg: Option<usize> = None;
        let mut active_lift = false;
        for j in 0..legs.len() {
            if lifting[j][f] && legs[j].plants[f].is_none() {
                active_lift = true;
            }
        }
        if !active_lift {
            // Also check imminent lift (foot about to enter slide_step while other foot is planted/low).
            for j in 0..legs.len() {
                if lifting[j][f] && legs[j].slide_steps[f].is_none() {
                    let other_low = (0..legs.len()).any(|k| {
                        k != j
                            && (person.positions[f][legs[k].contact_obs][2]
                                - legs[k].ground_z[f]
                                - legs[k].contact_height)
                                <= 0.045
                    });
                    if other_low {
                        active_lift = true;
                    }
                }
            }
        }
        if !active_lift {
            continue;
        }
        // Pick the non-lifting planted (or lowest) foot as support.
        let mut best_dz = f64::INFINITY;
        for j in 0..legs.len() {
            if legs[j].slide_steps[f].is_some() {
                continue;
            }
            let dz = person.positions[f][legs[j].contact_obs][2]
                - legs[j].ground_z[f]
                - legs[j].contact_height;
            let is_planted = legs[j].plants[f].is_some();
            if (is_planted || dz <= 0.045) && !lifting[j][f] && dz < best_dz {
                best_dz = dz;
                support_leg = Some(j);
            }
        }
        // Fallback: if both marked lifting due to lookahead, support is the currently planted foot.
        if support_leg.is_none() {
            for j in 0..legs.len() {
                if legs[j].plants[f].is_some() && legs[j].slide_steps[f].is_none() {
                    support_leg = Some(j);
                    break;
                }
            }
        }
        let Some(sup) = support_leg else { continue };
        let sup_w = legs[sup].plants[f]
            .map(|p| v_scale(p.anchor, person.scale))
            .unwrap_or(person.positions[f][legs[sup].contact_obs]);
        let pelv_w = person.positions[f][0];
        let dx = sup_w[0] - pelv_w[0];
        let dy = sup_w[1] - pelv_w[1];
        let d = dx.hypot(dy);
        if d > 0.03 {
            let mag = (0.42 * d).min(max_shift_w);
            raw[f] = [(dx / d) * mag * inv_scale, (dy / d) * mag * inv_scale];
        }
    }
    // Smooth temporally with a 0.14 s triangular window so hips glide without hitches.
    let radius = 0.14_f32;
    let mut out = vec![[0.0_f64; 2]; n_frames];
    for f in 0..n_frames {
        let tf = table.times[f];
        let mut sx = 0.0_f64;
        let mut sy = 0.0_f64;
        let mut wsum = 0.0_f64;
        for k in 0..n_frames {
            let dt = (table.times[k] - tf).abs();
            if dt > radius {
                if table.times[k] > tf {
                    break;
                }
                continue;
            }
            let w = f64::from(1.0 - dt / radius);
            sx += raw[k][0] * w;
            sy += raw[k][1] * w;
            wsum += w;
        }
        if wsum > 1e-9 {
            out[f] = [sx / wsum, sy / wsum];
        }
    }
    out
}

/// Shortens spare mid-air foot hovers (foot lifts, stalls motionless toe-down for >= 0.12 s,
/// then returns near the same place on the same tread) into a brief, lower weight-shift step.
fn shorten_airborne_stalls(table: &JointTable, person: &Person, legs: &mut [Leg]) {
    let n_frames = table.times.len();
    if legs.len() < 2 || n_frames < 8 {
        return;
    }
    let inv_scale = person.scale.recip();
    for i in 0..legs.len() {
        let mut next_id = legs[i]
            .plants
            .iter()
            .flatten()
            .map(|p| p.id + 1)
            .max()
            .unwrap_or(0);
        let mut f = 0;
        while f < n_frames {
            if legs[i].plants[f].is_some() || legs[i].slide_steps[f].is_some() {
                f += 1;
                continue;
            }
            let s0 = f;
            let g0 = legs[i].ground_z[s0];
            let mut s1 = s0;
            while s1 + 1 < n_frames
                && legs[i].plants[s1 + 1].is_none()
                && legs[i].slide_steps[s1 + 1].is_none()
                && (legs[i].ground_z[s1 + 1] - g0).abs() <= 0.02
            {
                s1 += 1;
            }
            let plant_before = s0 > 0
                && legs[i].plants[s0 - 1].is_some()
                && (legs[i].ground_z[s0 - 1] - g0).abs() <= 0.02;
            let plant_after = s1 + 1 < n_frames
                && legs[i].plants[s1 + 1].is_some()
                && (legs[i].ground_z[s1 + 1] - g0).abs() <= 0.02;
            let span_sec = f64::from(table.times[s1] - table.times[s0]);
            if !plant_before || !plant_after || span_sec < 0.28 {
                f = s1 + 1;
                continue;
            }
            let p_start_w = v_scale(legs[i].plants[s0 - 1].unwrap().anchor, person.scale);
            let p_end_w = v_scale(legs[i].plants[s1 + 1].unwrap().anchor, person.scale);
            let dist = (p_end_w[0] - p_start_w[0]).hypot(p_end_w[1] - p_start_w[1]);
            // Measure how long the foot stalls nearly stationary in mid-air (dz > 0.06 m, speed < 0.14 m/s).
            let mut stall_sec = 0.0_f64;
            let mut peak_dz = 0.0_f64;
            for k in s0..=s1 {
                let p = person.positions[k][legs[i].contact_obs];
                let dz = p[2] - g0 - legs[i].contact_height;
                peak_dz = peak_dz.max(dz);
                if k > s0 && dz > 0.06 {
                    let prev = person.positions[k - 1][legs[i].contact_obs];
                    let dt = f64::from((table.times[k] - table.times[k - 1]).max(1e-5));
                    let spd = (p[0] - prev[0]).hypot(p[1] - prev[1]) / dt;
                    if spd < 0.14 {
                        stall_sec += dt;
                    }
                }
            }
            if dist <= 0.26 && peak_dz >= 0.065 && stall_sec >= 0.12 {
                // Hold the start plant for the first ~40% of the spare gesture, then execute a
                // crisp, low step (~4.5 cm lift) directly into the end plant with no frozen hover.
                let hold_end = s0 + ((s1 - s0) * 40) / 100;
                let hold_id = legs[i].plants[s0 - 1].map(|p| p.id).unwrap_or_else(|| {
                    let id = next_id;
                    next_id += 1;
                    id
                });
                let start_anchor = v_scale([p_start_w[0], p_start_w[1], g0], inv_scale);
                for k in s0..hold_end {
                    legs[i].plants[k] = Some(Plant {
                        id: hold_id,
                        anchor: start_anchor,
                    });
                }
                let step_start = hold_end.saturating_sub(1).max(s0);
                let t0 = f64::from(table.times[step_start]);
                let t_end = f64::from(table.times[(s1 + 1).min(n_frames - 1)]);
                let denom = (t_end - t0).max(1e-5);
                let lift_h = (0.032 + 0.10 * dist).clamp(0.032, 0.050);
                for k in hold_end..=s1 {
                    let u = ((f64::from(table.times[k]) - t0) / denom).clamp(0.0, 1.0);
                    let hu = quintic_unit(u);
                    let x = p_start_w[0] + hu * (p_end_w[0] - p_start_w[0]);
                    let y = p_start_w[1] + hu * (p_end_w[1] - p_start_w[1]);
                    let s_u = (std::f64::consts::PI * u).sin().max(0.0);
                    let z = g0 + (s_u * s_u) * lift_h;
                    let heel_pitch_rad = 0.18 * s_u * (1.0 - 0.5 * u);
                    legs[i].slide_steps[k] = Some(SlideStep {
                        contact: v_scale([x, y, z], inv_scale),
                        heel_pitch_rad,
                    });
                }
            }
            f = s1 + 1;
        }
    }
}

fn convert_ground_slides(table: &JointTable, person: &Person, legs: &mut [Leg]) {
    let n_frames = table.times.len();
    if n_frames < 3 || legs.is_empty() {
        return;
    }
    let inv_scale = person.scale.recip();
    let other_low: Vec<Vec<bool>> = (0..legs.len())
        .map(|i| {
            (0..n_frames)
                .map(|f| {
                    let p = person.positions[f][legs[i].contact_obs];
                    let dz = p[2] - legs[i].ground_z[f] - legs[i].contact_height;
                    dz <= 0.055
                })
                .collect()
        })
        .collect();

    for i in 0..legs.len() {
        let mut next_id = legs[i]
            .plants
            .iter()
            .flatten()
            .map(|p| p.id + 1)
            .max()
            .unwrap_or(0);
        let mut f = 0;
        while f < n_frames {
            if legs[i].plants[f].is_some() {
                f += 1;
                continue;
            }
            let dz_at = |k: usize| {
                person.positions[k][legs[i].contact_obs][2]
                    - legs[i].ground_z[k]
                    - legs[i].contact_height
            };
            if dz_at(f) > 0.065 {
                f += 1;
                continue;
            }
            let s0 = f;
            let g0 = legs[i].ground_z[s0];
            let mut s1 = s0;
            while s1 + 1 < n_frames
                && legs[i].plants[s1 + 1].is_none()
                && dz_at(s1 + 1) <= 0.055
                && (legs[i].ground_z[s1 + 1] - g0).abs() <= 0.015
            {
                s1 += 1;
            }
            // Only convert true flat-surface skids between two plants on the SAME tread/floor;
            // never hijack a normal liftoff or touchdown across different stair steps.
            let plant_before = s0 > 0
                && legs[i].plants[s0 - 1].is_some()
                && (legs[i].ground_z[s0 - 1] - g0).abs() <= 0.015;
            let plant_after = s1 + 1 < n_frames
                && legs[i].plants[s1 + 1].is_some()
                && (legs[i].ground_z[s1 + 1] - g0).abs() <= 0.015;
            if !plant_before || !plant_after {
                f = s1 + 1;
                continue;
            }
            let p_start_w = v_scale(legs[i].plants[s0 - 1].unwrap().anchor, person.scale);
            let p_end_w = v_scale(legs[i].plants[s1 + 1].unwrap().anchor, person.scale);
            let dist = (p_end_w[0] - p_start_w[0]).hypot(p_end_w[1] - p_start_w[1]);
            let peak_dz = (s0..=s1).map(dz_at).fold(f64::NEG_INFINITY, f64::max);
            let span_sec = f64::from(table.times[s1] - table.times[s0]);
            if s1 > s0 && dist >= 0.055 && peak_dz < 0.045 && span_sec >= 0.06 {
                // While every other foot is airborne, hold this foot planted briefly so it never skids under load,
                // capped at 25% of the turn so the step lift spreads smoothly without a one-frame knee hitch.
                let mut hold_end = s0;
                if legs.len() > 1 {
                    let max_hold = s0 + ((s1 - s0) * 25) / 100;
                    while hold_end < max_hold {
                        let any_other_support =
                            (0..legs.len()).any(|j| j != i && other_low[j][hold_end]);
                        if any_other_support {
                            break;
                        }
                        hold_end += 1;
                    }
                }
                if hold_end > s0 {
                    let hold_id = if s0 > 0 {
                        legs[i].plants[s0 - 1].map(|p| p.id).unwrap_or_else(|| {
                            let id = next_id;
                            next_id += 1;
                            id
                        })
                    } else {
                        let id = next_id;
                        next_id += 1;
                        id
                    };
                    let anchor = v_scale([p_start_w[0], p_start_w[1], g0], inv_scale);
                    for k in s0..hold_end {
                        legs[i].plants[k] = Some(Plant { id: hold_id, anchor });
                    }
                }
                // Step smoothly from hold_end..=s1: gentle boot lift spread across the full turn
                // (never more than ~28% of lift height per 24 fps frame) so knee lift stays fluid.
                let step_start = hold_end.saturating_sub(1).max(s0);
                let t0 = f64::from(table.times[step_start]);
                let t_end = f64::from(table.times[(s1 + 1).min(n_frames - 1)]);
                let denom = (t_end - t0).max(1e-5);
                let lift_h = (0.026 + 0.14 * dist).clamp(0.032, 0.052);
                let mut step_z: Vec<f64> = (hold_end..=s1)
                    .map(|k| {
                        let u = ((f64::from(table.times[k]) - t0) / denom).clamp(0.0, 1.0);
                        let s_u = (std::f64::consts::PI * u).sin().max(0.0);
                        (s_u * s_u) * lift_h
                    })
                    .collect();
                // Enforce per-frame knee/foot lift speed limit (<= 0.30 * lift_h per 1/24s frame).
                let max_rate = 0.30 * lift_h * 24.0;
                for idx in 1..step_z.len() {
                    let dt = f64::from((table.times[hold_end + idx] - table.times[hold_end + idx - 1]).max(1e-5));
                    let cap = max_rate * dt;
                    step_z[idx] = step_z[idx].clamp(step_z[idx - 1] - cap, step_z[idx - 1] + cap);
                }
                for idx in (0..step_z.len().saturating_sub(1)).rev() {
                    let dt = f64::from((table.times[hold_end + idx + 1] - table.times[hold_end + idx]).max(1e-5));
                    let cap = max_rate * dt;
                    step_z[idx] = step_z[idx].clamp(step_z[idx + 1] - cap, step_z[idx + 1] + cap);
                }
                for (idx, k) in (hold_end..=s1).enumerate() {
                    let u = ((f64::from(table.times[k]) - t0) / denom).clamp(0.0, 1.0);
                    let hu = quintic_unit(u);
                    let x = p_start_w[0] + hu * (p_end_w[0] - p_start_w[0]);
                    let y = p_start_w[1] + hu * (p_end_w[1] - p_start_w[1]);
                    let z = g0 + step_z[idx];
                    // Gentle heel-first pitch (toe down ~11 deg on liftoff), level by touchdown.
                    let s_u = (std::f64::consts::PI * u).sin().max(0.0);
                    let heel_pitch_rad = 0.20 * s_u * (1.0 - 0.50 * u);
                    legs[i].slide_steps[k] = Some(SlideStep {
                        contact: v_scale([x, y, z], inv_scale),
                        heel_pitch_rad,
                    });
                }
                legs[i].converted_slides += 1;
            }
            f = s1 + 1;
        }
    }
}

fn transform_point(m: &Mat4d, p: V3) -> V3 {
    std::array::from_fn(|r| m[3][r] + (0..3).map(|c| m[c][r] * p[c]).sum::<f64>())
}

fn ankle_offset(ankle: &Mat4d, point: V3) -> V3 {
    std::array::from_fn(|r| (0..3).map(|c| ankle[c][r] * point[c]).sum())
}

/// Lowest sole Z offset relative to the ankle origin (accounting for both ankle and toe sole vertices).
fn sole_height(leg: &Leg, worlds: &[Mat4d], turn: Q4) -> f64 {
    let ankle = &worlds[leg.limb.bones[2] as usize];
    let ankle_pos = pos_of(ankle);
    let mut lowest = leg
        .sole_ankle
        .iter()
        .map(|&p| q_rot(turn, ankle_offset(ankle, p))[2])
        .min_by(f64::total_cmp)
        .unwrap_or(0.0);
    if let Some(toe) = leg.toe_node {
        let toe_m = &worlds[toe];
        for &p in &leg.sole_toe {
            let rel = v_sub(transform_point(toe_m, p), ankle_pos);
            let z = q_rot(turn, rel)[2];
            if z < lowest {
                lowest = z;
            }
        }
    }
    lowest
}

/// Maximum penetration (metres in world space, >= 0) of any sole vertex below the ground surface.
fn sole_penetration_world(
    leg: &Leg,
    worlds: &[Mat4d],
    scale: f64,
    fallback_ground: f64,
    ground_surface: Option<&GroundSurface>,
    hip_z_world: f64,
) -> f64 {
    let ankle = &worlds[leg.limb.bones[2] as usize];
    let mut max_pen = 0.0_f64;
    let mut check = |v_skel: V3| {
        let v = v_scale(v_skel, scale);
        let tread = ground_surface
            .filter(|s| !s.is_empty())
            .and_then(|s| s.height_at(v[0], v[1], (v[2] + 0.14).min(hip_z_world)))
            .unwrap_or(fallback_ground);
        let pen = tread - v[2];
        if pen > max_pen {
            max_pen = pen;
        }
    };
    for &p in &leg.sole_ankle {
        check(transform_point(ankle, p));
    }
    if let Some(toe) = leg.toe_node {
        let toe_m = &worlds[toe];
        for &p in &leg.sole_toe {
            check(transform_point(toe_m, p));
        }
    }
    max_pen
}

/// Apply heel-first pitch (toe down around lateral axis) to a foot world rotation.
fn apply_heel_pitch(rot: Q4, ball_local: Option<V3>, ankle_world: &Mat4d, angle_rad: f64) -> Q4 {
    if angle_rad.abs() < 1e-5 {
        return rot;
    }
    let forward = ball_local
        .and_then(|b| {
            let off = ankle_offset(ankle_world, b);
            v_norm([off[0], off[1], 0.0])
        })
        .unwrap_or([0.0, 1.0, 0.0]);
    let lateral = v_norm(v_cross([0.0, 0.0, 1.0], forward)).unwrap_or([1.0, 0.0, 0.0]);
    // Positive angle tilts forward vector downward (heel lifts, toe points down).
    q_mul(axis_turn(lateral, -angle_rad), rot)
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
    bake_with_ground(table, target, target_glb, map, person, fps, lock_feet, None, name)
}

/// Bake in the source time domain against an optional solid ground surface from a scene.
#[allow(clippy::too_many_arguments)]
pub fn bake_with_ground(
    table: &JointTable,
    target: &Skeleton,
    target_glb: &[u8],
    map: &JointMap,
    person: usize,
    fps: Option<f32>,
    lock_feet: bool,
    ground_surface: Option<&GroundSurface>,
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
    let enforce_feet = lock_feet || ground_surface.is_some_and(|s| !s.is_empty());
    let legs = if enforce_feet {
        legs(table, person, target, &binding, &rest, ground_surface)?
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
            let sole = sole_height(leg, &worlds, to_support);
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
        max_ground_penetration_mm: 0.0,
        converted_slide_steps: legs.iter().map(|l| l.converted_slides).sum(),
        jump_frames: Vec::new(),
    };
    let mm = person.scale * 1000.0;
    let fade = 0.095_f32;
    let mut previous_residual = vec![[0.0; 3]; rest.len()];
    let mut previous_sole: Vec<Option<(usize, V3)>> = vec![None; legs.len()];
    let mut limb_poles = vec![None::<V3>; limbs.len()];
    let pelvis_shift_xy = compute_pelvis_support_shift(table, person, &legs);
    let mut prev_pelvis_drop = 0.0_f64;
    let mut prev_pelvis_lift = 0.0_f64;

    for (frame, (points, mut locals, mut worlds)) in fk_frames.into_iter().enumerate() {
        let dt = if frame > 0 {
            f64::from((times[frame] - times[frame - 1]).max(0.0))
        } else {
            0.0
        };
        let mut goals = Vec::with_capacity(legs.len());
        let mut pelvis_drop: f64 = 0.0;
        let mut pelvis_lift: f64 = 0.0;
        for (i, leg) in legs.iter().enumerate() {
            let [a, b, e] = leg.limb.bones.map(|n| n as usize);
            let ankle = pos_of(&worlds[e]);
            let fk_rotation = world_rot(&worlds[e]);
            let observed = points[leg.limb.source[2]];
            let (mut goal, rotation, pelvis_weight, locked) =
                if let Some(step) = leg.slide_steps[frame] {
                    let pitched =
                        apply_heel_pitch(fk_rotation, leg.ball_local, &worlds[e], step.heel_pitch_rad);
                    let to_step = q_mul(pitched, q_inv(fk_rotation));
                    let sole = sole_height(leg, &worlds, to_step);
                    let ball = leg
                        .ball_local
                        .map_or([0.0; 3], |p| q_rot(to_step, ankle_offset(&worlds[e], p)));
                    let desired = v_sub(step.contact, [ball[0], ball[1], sole]);
                    (desired, pitched, 0.5, false)
                } else if let Some(delta) = plant_deltas[i][frame] {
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
                        smooth_unit(
                            (1.0 - f64::from((times[frame] - times[pf]) / span)).clamp(0.0, 1.0),
                        )
                    });
                    let w_next = next_f.map_or(0.0, |nf| {
                        smooth_unit(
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

            // Enforce ground clearance on EVERY frame (planted, landing, and swing):
            // a source that dips below the tread is held up; the remaining drop is absorbed by knee and hip.
            let to_rot = q_mul(rotation, q_inv(fk_rotation));
            let sole_off = sole_height(leg, &worlds, to_rot);
            let ball_off = leg
                .ball_local
                .map_or([0.0; 3], |p| q_rot(to_rot, ankle_offset(&worlds[e], p)));
            let contact_xy = [
                (goal[0] + ball_off[0]) * person.scale,
                (goal[1] + ball_off[1]) * person.scale,
            ];
            let hip_z_world = pos_of(&worlds[a])[2] * person.scale;
            let ground_here = ground_surface
                .filter(|s| !s.is_empty())
                .and_then(|s| s.height_at(contact_xy[0], contact_xy[1], hip_z_world + 0.25))
                .unwrap_or(leg.ground_z[frame]);
            let min_ankle_z = ground_here / person.scale - sole_off;
            if goal[2] < min_ankle_z {
                goal[2] = min_ankle_z;
            }

            let hip = pos_of(&worlds[a]);
            let lengths =
                v_len(v_sub(hip, pos_of(&worlds[b]))) + v_len(v_sub(pos_of(&worlds[b]), ankle));
            let reach = lengths * 0.997;
            let diff = v_sub(hip, goal);
            if pelvis_weight > 0.0 && diff[2] > 0.0 {
                let horiz2 = diff[0] * diff[0] + diff[1] * diff[1];
                if horiz2 < reach * reach {
                    let drop_needed = (diff[2] - (reach * reach - horiz2).sqrt()).max(0.0);
                    pelvis_drop = pelvis_drop.max(pelvis_weight * drop_needed);
                }
            }
            // If holding a landing sole up on a tread compresses the hip below natural crouch, absorb the excess in the hip.
            let min_hip_above_ankle = lengths * 0.48;
            if diff[2] < min_hip_above_ankle && locked {
                pelvis_lift = pelvis_lift.max(min_hip_above_ankle - diff[2]);
            }
            goals.push((i, goal, rotation, locked, ground_here));
        }
        let raw_drop = pelvis_drop.min(0.065 / person.scale);
        let smooth_drop = if frame > 0 {
            let max_step = (0.45 / person.scale) * dt;
            raw_drop.clamp((prev_pelvis_drop - max_step).max(0.0), prev_pelvis_drop + max_step)
        } else {
            raw_drop
        };
        prev_pelvis_drop = smooth_drop;
        let raw_lift = pelvis_lift.min(0.10 / person.scale);
        let smooth_lift = if frame > 0 {
            let max_step = (0.45 / person.scale) * dt;
            raw_lift.clamp((prev_pelvis_lift - max_step).max(0.0), prev_pelvis_lift + max_step)
        } else {
            raw_lift
        };
        prev_pelvis_lift = smooth_lift;
        let net_pelvis_dz = smooth_lift - smooth_drop;
        let shift_xy = pelvis_shift_xy[frame];
        if net_pelvis_dz.abs() > 1e-7 || shift_xy[0].abs() > 1e-7 || shift_xy[1].abs() > 1e-7 {
            let mut pelvis = pos_of(&worlds[root]);
            pelvis[0] += shift_xy[0];
            pelvis[1] += shift_xy[1];
            pelvis[2] += net_pelvis_dz;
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
        for (i, mut goal, rotation, locked, ground_here) in goals {
            let leg = &legs[i];
            let ankle = leg.limb.bones[2] as usize;
            let hip_node = leg.limb.bones[0] as usize;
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
            // Post-IK whole-sole clearance verification: never allow any sole vertex below its tread.
            let hip_z_world = pos_of(&worlds[hip_node])[2] * person.scale;
            let pen = sole_penetration_world(
                leg,
                &worlds,
                person.scale,
                ground_here,
                ground_surface,
                hip_z_world,
            );
            if pen > 1e-5 {
                goal[2] += (pen + 2e-4) / person.scale;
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
                // If reach clamped the leg below the tread, lift pelvis only by the residual needed to clear the tread.
                let residual = sole_penetration_world(
                    leg,
                    &worlds,
                    person.scale,
                    ground_here,
                    ground_surface,
                    pos_of(&worlds[hip_node])[2] * person.scale,
                );
                if residual > 1e-5 {
                    let mut pelvis = pos_of(&worlds[root]);
                    pelvis[2] += (residual + 2e-4) / person.scale;
                    let prot = world_rot(&worlds[root]);
                    set_node_world_tr(target, &mut locals, &mut worlds, root, Some(pelvis), prot);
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
                }
            }
            let final_pen = sole_penetration_world(
                leg,
                &worlds,
                person.scale,
                ground_here,
                ground_surface,
                pos_of(&worlds[hip_node])[2] * person.scale,
            );
            metrics.max_ground_penetration_mm =
                metrics.max_ground_penetration_mm.max(final_pen * 1000.0);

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
                let sole = sole_height(leg, &worlds, [0.0, 0.0, 0.0, 1.0]);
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
