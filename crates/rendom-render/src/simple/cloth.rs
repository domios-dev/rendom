//! Samples cloth histories in world metres and returns mesh-space skin matrices.

pub(super) mod sheet;
pub(super) mod hang;
pub(crate) use sheet::free::inputs as free_inputs;

use super::cloth_support::Support;
use crate::identity::json;
use crate::parts::Film;
use rendom_core::math::{
    Turn, Vec3, add, cross, dot, normalize, rotate, rotate_back, scale, sub, turn_after,
};
use rendom_core::{Digest, Error, Failure, Name, Tick};
use rendom_mesh::cloth::{self, Capsule, Chain, Material};
use rendom_mesh::{BoneMatrix, Mesh, Skeleton, mesh_to_world_point, world_to_mesh_point};
use rendom_motion::wind;
use rendom_scene::cloth::{ClothChain, ClothKind, ClothSetup};
use rendom_scene::{Build, FrameState, Object, WorldBox};
#[cfg(test)]
use rendom_scene::state_at;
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
    stream_dir_fixed: Option<Vec3>,
    ribbon_up: Vec3,
    hem_overhang: f32,
}

/// A surface sample retains the same four influences as the rendered corner.
/// Multiple influences let a panel between chains push on both of its edges.
struct Probe {
    point: Vec3,
    weights: rendom_mesh::SkinWeight,
    links: [Option<(usize, usize)>; 4],
    free: bool,
}

impl Probe {
    fn sample(skeleton: &Skeleton, lists: &[LinkList]) -> Vec<Self> {
        let mut link = vec![None; skeleton.joints.len()];
        for (chain, list) in lists.iter().enumerate() {
            for (segment, &joint) in list.ids.iter().enumerate() {
                link[joint] = Some((chain, segment));
            }
        }
        let mut cells = BTreeMap::new();
        for (&point, &weights) in skeleton.rest_places.iter().zip(&skeleton.weights) {
            let links = std::array::from_fn(|i| {
                let id = weights.joints[i] as usize;
                if weights.weights[i] > 0.0 {
                    link.get(id).copied().flatten()
                } else {
                    None
                }
            });
            let share: f32 = links
                .iter()
                .zip(weights.weights)
                .filter(|(link, _)| link.is_some())
                .map(|(_, w)| w)
                .sum();
            if share < 0.15 {
                continue;
            }
            // Sample once per 48 mm bind-space cell. The remaining weight of
            // each sample is evaluated against the ordinary animated bones.
            let cell = point.map(|v| (v / 0.048).floor() as i32);
            let free = links
                .iter()
                .flatten()
                .any(|(c, _)| lists[*c].material.free_root);
            cells.entry(cell).or_insert(Self {
                point,
                weights,
                links,
                free,
            });
        }
        cells.into_values().collect()
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Region {
    Leg,
    Trunk,
    Arm,
    Head,
    Hand,
    Prop,
    Custom,
}

struct Body {
    joint_a: usize,
    joint_b: usize,
    point_a: Vec3,
    point_b: Vec3,
    radius: f32,
    mesh_units: bool,
    role: Region,
}

struct ContactBounds {
    role: Region,
    capsule: Capsule,
    axis: Vec3,
    axis_length_sq: f32,
    flank: f32,
    front_clearance: f32,
    lo: Vec3,
    hi: Vec3,
    reach: f32,
    sweep: [Vec3; 2],
    max_sq: f32,
}

pub(super) struct Rig {
    chains: Vec<LinkList>,
    body: Vec<Body>,
    probes: Vec<Probe>,
    pub preroll: f32,
    coat_width: Option<f32>,
    shoulder_width: f32,
    coat_radius: f32,
    coat_depth: f32,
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
    #[cfg(test)]
    pub fn new(
        skeleton: &Skeleton,
        chains: &[ClothChain],
        setup: Option<&ClothSetup>,
    ) -> Result<Self, Error> {
        Self::with_prop(skeleton, chains, setup, None)
    }

    fn with_prop(
        skeleton: &Skeleton,
        chains: &[ClothChain],
        setup: Option<&ClothSetup>,
        prop: Option<usize>,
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
            let (weight, width, drag, damping, stiffness, default_bend, default_cone) =
                match chain.kind {
                    ClothKind::HeavyWool => (1.05, 0.22, 0.59, 4.2, 32.0, 12.0, 0.70),
                    ClothKind::LightScarf => (0.19, 0.12, 0.8, 5.2, 0.0, 18.0, 0.25),
                };
            let smooth_ribbon = chain.stream.is_some() || chain.max_bend.is_some();
            let calm_drape = chain.stream == Some(0.0) && chain.max_bend.is_none();
            let bend = if calm_drape && chain.kind == ClothKind::LightScarf {
                0.8
            } else if smooth_ribbon && chain.kind == ClothKind::LightScarf {
                1.4
            } else {
                default_bend
            };
            let cone = if let Some(deg) = chain.max_bend {
                deg.to_radians().cos()
            } else if calm_drape {
                62.0_f32.to_radians().cos()
            } else if chain.stream.is_some() {
                28.0_f32.to_radians().cos()
            } else {
                default_cone
            };
            let stream_dir_fixed = chain.stream_direction.map(|deg| {
                let (s, c) = deg.rem_euclid(360.0).to_radians().sin_cos();
                [c, s, 0.0]
            });
            let ribbon_up = if tangent[2].abs() > 0.7 {
                unit(
                    sub([1.0, 0.0, 0.0], scale(tangent, tangent[0])),
                    [1.0, 0.0, 0.0],
                )
            } else {
                unit(
                    sub([0.0, 0.0, 1.0], scale(tangent, tangent[2])),
                    [0.0, 1.0, 0.0],
                )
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
                free_root: chain.kind == ClothKind::LightScarf,
                stream: chain.stream.unwrap_or(0.0),
                stream_dir: stream_dir_fixed.unwrap_or([0.0; 3]),
                lag: chain.lag.unwrap_or(0.0),
                smooth_ribbon,
            };
            lists.push(LinkList {
                ids,
                bind,
                across,
                material,
                stream_dir_fixed,
                ribbon_up,
                hem_overhang: 0.0,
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
                    role: Region::Custom,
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
                ("hand_R", "middle_02_R"),
                ("hand_L", "middle_02_L"),
            ] {
                let (Some(joint_a), Some(joint_b)) = (find(a), find(b)) else {
                    continue;
                };
                let (point_a, point_b) = (origin(joint_a)?, origin(joint_b)?);
                let mut distances: Vec<_> = weighted[joint_a]
                    .iter()
                    .filter(|&&p| {
                        let axis = sub(point_b, point_a);
                        let t = dot(sub(p, point_a), axis) / dot(axis, axis).max(1e-8);
                        (0.05..0.95).contains(&t)
                    })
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
                    let percentile = if a.starts_with("thigh") || a.starts_with("shin") {
                        97
                    } else {
                        72
                    };
                    let rank = (distances.len() - 1) * percentile / 100;
                    let (_, radius, _) = distances.select_nth_unstable_by(rank, f32::total_cmp);
                    body.push(Body {
                        joint_a,
                        joint_b,
                        point_a,
                        point_b,
                        radius: *radius,
                        mesh_units: true,
                        role: if a.starts_with("thigh") || a.starts_with("shin") {
                            Region::Leg
                        } else if a.starts_with("hand") {
                            Region::Hand
                        } else if a.contains("arm") {
                            Region::Arm
                        } else if a == "neck" {
                            Region::Head
                        } else {
                            Region::Trunk
                        },
                    });
                }
            }
        }
        // A rigid accessory is posed by its own joint, even if it is parented to the root.
        for (joint, bone) in skeleton.joints.iter().enumerate() {
            if !(prop == Some(joint) || bone.name.ends_with("_lantern") || bone.name.ends_with("_lamp"))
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
            let (point_a, point_b, radius) = if prop == Some(joint) {
                // Fit the caps to the actual rim and handle. Shortening a
                // bounding box by the full radius leaves a wide rim outside.
                let radial = |p: Vec3| (p[0] - middle[0]).hypot(p[1] - middle[1]);
                let radius = weighted[joint].iter().copied().map(radial).fold(0.0, f32::max);
                let (low, high) = weighted[joint].iter().fold(
                    (f32::INFINITY, f32::NEG_INFINITY),
                    |(low, high), &p| {
                        let r = radial(p);
                        let cap = (radius * radius - r * r).max(0.0).sqrt();
                        (low.min(p[2] + cap), high.max(p[2] - cap))
                    },
                );
                let centre = (low + high) * 0.5;
                (
                    [middle[0], middle[1], low.min(centre)],
                    [middle[0], middle[1], high.max(centre)],
                    radius,
                )
            } else {
                let radius = half[0].max(half[1]);
                let extent = (half[2] - radius).max(0.0);
                (
                    sub(middle, [0.0, 0.0, extent]),
                    add(middle, [0.0, 0.0, extent]),
                    radius,
                )
            };
            body.push(Body {
                joint_a: joint,
                joint_b: joint,
                point_a,
                point_b,
                radius,
                mesh_units: true,
                role: Region::Prop,
            });
        }
        let pelvis_origin = find("pelvis")
            .and_then(|j| origin(j).ok())
            .unwrap_or([0.0; 3]);
        let mid_x = pelvis_origin[0];
        let (mut min_z, mut max_z) = (f32::INFINITY, f32::NEG_INFINITY);
        for p in &skeleton.rest_places {
            min_z = min_z.min(p[2]);
            max_z = max_z.max(p[2]);
        }
        let mesh_h = if max_z > min_z { max_z - min_z } else { 1.8 };
        let sh_z = match (
            find("upper_arm_L").and_then(|j| origin(j).ok()),
            find("upper_arm_R").and_then(|j| origin(j).ok()),
        ) {
            (Some(l), Some(r)) => Some(0.5 * (l[2] + r[2])),
            _ => find("chest").and_then(|j| origin(j).ok()).map(|p| p[2]),
        };
        let is_excluded_shoulder = |name: &str| {
            let n = name.to_ascii_lowercase();
            n.contains("forearm")
                || n.contains("hand")
                || n.contains("thumb")
                || n.contains("index")
                || n.contains("middle")
                || n.contains("ring")
                || n.contains("pinky")
                || n.contains("scarf")
                || n.contains("lantern")
                || n.contains("lamp")
        };
        let shoulder_width = if let Some(sz) = sh_z {
            let lo = sz - 0.06 * mesh_h;
            let hi = sz + 0.04 * mesh_h;
            let (mut x0, mut x1) = (f32::INFINITY, f32::NEG_INFINITY);
            for (p, sw) in skeleton.rest_places.iter().zip(&skeleton.weights) {
                if p[2] < lo || p[2] > hi {
                    continue;
                }
                let excluded: f32 = sw
                    .joints
                    .iter()
                    .zip(sw.weights)
                    .filter(|&(&j, w)| {
                        w > 0.0
                            && skeleton
                                .joints
                                .get(j as usize)
                                .is_some_and(|b| is_excluded_shoulder(&b.name))
                    })
                    .map(|(_, w)| w)
                    .sum();
                if excluded < 0.1 {
                    x0 = x0.min(p[0]);
                    x1 = x1.max(p[0]);
                }
            }
            if x1 > x0 + 0.05 {
                x1 - x0
            } else {
                0.45
            }
        } else {
            let (mut x0, mut x1) = (f32::INFINITY, f32::NEG_INFINITY);
            for p in &skeleton.rest_places {
                x0 = x0.min(p[0]);
                x1 = x1.max(p[0]);
            }
            if x1 > x0 + 0.05 { x1 - x0 } else { 0.45 }
        };
        let mut coat_radius = body
            .iter()
            .filter(|b| b.role == Region::Trunk)
            .map(|b| b.radius)
            .fold(0.14_f32, f32::max);
        let mut coat_depth = 0.095_f32;
        for p in &skeleton.rest_places {
            if p[2] >= pelvis_origin[2] + 0.05
                && p[2] <= pelvis_origin[2] + 0.48 * mesh_h
                && (p[0] - mid_x).abs() < 0.10
            {
                coat_depth = coat_depth.max((p[1] - pelvis_origin[1]).abs());
            }
        }
        for list in &mut lists {
            if list.material.free_root {
                continue;
            }
            let tip_abs_x = (list.bind.last().expect("two or more points")[0] - mid_x).abs();
            let mut max_abs_x = tip_abs_x;
            for (p, sw) in skeleton.rest_places.iter().zip(&skeleton.weights) {
                if p[2] > pelvis_origin[2] - 0.03 {
                    continue;
                }
                let share: f32 = sw
                    .joints
                    .iter()
                    .zip(sw.weights)
                    .filter(|&(&j, w)| w > 0.0 && list.ids.contains(&(j as usize)))
                    .map(|(_, w)| w)
                    .sum();
                if share >= 0.25 {
                    let ax = (p[0] - mid_x).abs();
                    max_abs_x = max_abs_x.max(ax);
                    coat_radius = coat_radius.max((p[0] - mid_x).hypot(p[1] - pelvis_origin[1]));
                }
            }
            list.hem_overhang = (max_abs_x - tip_abs_x).clamp(0.0, 0.14);
        }
        Ok(Self {
            probes: Probe::sample(skeleton, &lists),
            chains: lists,
            body,
            preroll: setup.map_or_else(|| ClothSetup::default().preroll, |s| s.preroll),
            coat_width: setup.and_then(|s| s.coat_width),
            shoulder_width,
            coat_radius: coat_radius.min(0.24),
            coat_depth: coat_depth.clamp(0.095, 0.125),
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
        Pose {
            authored,
            across,
            capsules: self.body.iter().map(|body| self.capsule(body, sample, mesh)).collect(),
            sweep: Vec::new(),
        }
    }

    fn capsule(&self, body: &Body, sample: &Sample, mesh: &Mesh) -> Capsule {
        let space = sample.space;
        let to_world = |p| mesh_to_world_point(
            p, space.middle, space.turn, space.size, mesh.middle(), mesh.size(),
        );
        let safe = rendom_mesh::safe_mesh_size(mesh.size());
        let stretch = (0..3)
            .map(|i| space.size[i].abs() / safe[i])
            .fold(0.0, f32::max);
        Capsule {
            a: to_world(transform(&sample.bones[body.joint_a], body.point_a)),
            b: to_world(transform(&sample.bones[body.joint_b], body.point_b)),
            radius: body.radius * if body.mesh_units { stretch } else { 1.0 },
        }
    }

    fn panel_limits(
        &self,
        chains: &mut [Chain],
        normals: &mut [Vec<Vec3>],
        pose: &Pose,
        center: Vec3,
        back: Vec3,
        stretch: f32,
    ) {
        let coat_cap = Capsule {
            a: center,
            b: add(center, [0.0, 0.0, -0.45 * stretch]),
            radius: self.coat_radius * stretch,
        };
        for (((chain, list), normal), authored) in chains
            .iter_mut()
            .zip(&self.chains)
            .zip(normals.iter_mut())
            .zip(&pose.authored)
        {
            let anchor = chain.points[0];
            if !list.material.free_root {
                // Cloth around the waist can billow and fold, but
                // the fabric running across the panels resists
                // sliding around the hips as the wearer turns.
                let radial = sub(anchor, center);
                let outside = unit([radial[0], radial[1], 0.], [0.0; 3]);
                let across = [-outside[1], outside[0], 0.0];
                for (point, &target) in chain.points.iter_mut().zip(authored).skip(1) {
                    let delta = sub(*point, target);
                    let shear = dot(across, delta);
                    let inward = dot(outside, delta).min(0.0);
                    *point = sub(
                        *point,
                        add(scale(across, shear * 0.08), scale(outside, inward * 0.18)),
                    );
                }
                // Allow coat panels to clear swinging thighs/shins cleanly in the
                // sagittal (+/-back) plane when coat_width caps lateral flare.
                if self.coat_width.is_some() {
                    let right = [-back[1], back[0], 0.0];
                    let is_sagittal = dot(outside, back).abs() > 0.35;
                    let sag_sign = if dot(outside, back) >= 0.0 { 1.0 } else { -1.0 };
                    let sag_dir = scale(back, sag_sign);
                    if is_sagittal {
                        for i in 1..chain.points.len() {
                            for &t in &[0.5_f32, 1.0] {
                                let pt = add(
                                    scale(chain.points[i - 1], 1.0 - t),
                                    scale(chain.points[i], t),
                                );
                                for (body, &cap) in self.body.iter().zip(&pose.capsules) {
                                    if body.role != Region::Leg {
                                        continue;
                                    }
                                    let near = cap.nearest(pt);
                                    let away = sub(pt, near);
                                    let dist = dot(away, away).sqrt();
                                    let need = cap.radius + 0.032 * stretch;
                                    if dist < need {
                                        let pen = need - dist;
                                        let push_dir = unit(
                                            add(
                                                sub(away, scale(right, dot(away, right) * 0.85)),
                                                scale(sag_dir, 0.65 * need),
                                            ),
                                            sag_dir,
                                        );
                                        chain.points[i] =
                                            add(chain.points[i], scale(push_dir, pen * 0.72));
                                        normal[i] = push_dir;
                                    }
                                }
                            }
                        }
                    }
                }
                continue;
            }
            if list.material.smooth_ribbon {
                // Keep streaming and calm scarves outside the head, trunk, arms,
                // props, and coat envelope on endpoints and interior chords while
                // respecting true front-back torso depth so a calm scarf lies on the back.
                let is_calm = list.material.stream == 0.0;
                let extra = chain.half_thickness() + if is_calm { 0.008 } else { 0.012 } * stretch;
                let depth_cap = self.coat_depth * if is_calm { 0.92 } else { 1.0 } * stretch;
                let push_capsule =
                    |point: Vec3, cap: Capsule, margin: f32, clamp_back: bool| -> Option<(Vec3, Vec3)> {
                        let nearest = cap.nearest(point);
                        let away = sub(point, nearest);
                        let dist = dot(away, away).sqrt();
                        let n = if dist > 1e-5 {
                            scale(away, 1.0 / dist)
                        } else {
                            back
                        };
                        let r_eff = if clamp_back {
                            // Elliptical cross-section: narrow front-to-back depth along `back`,
                            // full shoulder/coat width laterally so the scarf lies on the back.
                            let along_back = dot(n, back).abs();
                            let r_back = cap.radius.min(depth_cap);
                            cap.radius * (1.0 - along_back * along_back)
                                + r_back * (along_back * along_back)
                        } else {
                            cap.radius
                        };
                        let need = r_eff + margin;
                        if dist < need {
                            Some((scale(n, need - dist), n))
                        } else {
                            None
                        }
                    };
                let last_idx = chain.points.len();
                for i in 1..last_idx {
                    for &t in &[0.35_f32, 0.68, 1.0] {
                        if i == 1 && (t < 0.5 || (is_calm && t < 0.9)) {
                            continue;
                        }
                        let sample_pt = add(
                            scale(chain.points[i - 1], 1.0 - t),
                            scale(chain.points[i], t),
                        );
                        let mut total_push = [0.0; 3];
                        let mut hit_n = [0.0; 3];
                        for (body, &cap) in self.body.iter().zip(&pose.capsules) {
                            if !matches!(
                                body.role,
                                Region::Head | Region::Trunk | Region::Arm | Region::Prop
                            ) {
                                continue;
                            }
                            if is_calm && body.role == Region::Head {
                                continue;
                            }
                            let clamp_back = body.role == Region::Trunk;
                            if let Some((push, n)) = push_capsule(sample_pt, cap, extra, clamp_back) {
                                total_push = add(total_push, push);
                                hit_n = n;
                            }
                        }
                        if let Some((push, n)) =
                            push_capsule(sample_pt, coat_cap, extra * 0.75, true)
                        {
                            total_push = add(total_push, push);
                            hit_n = n;
                        }
                        if dot(total_push, total_push) > 1e-12 {
                            // Keep shoulder/neck wrap horizontal rather than lifting the scarf upward like a sail.
                            let mag = dot(total_push, total_push).sqrt();
                            if total_push[2] > 0.0 {
                                total_push[2] = total_push[2].min(0.06 * mag);
                            }
                            let w_prev = if i > 1 { 1.0 - t } else { 0.0 };
                            let w_cur = t;
                            let denom = (w_prev * w_prev + w_cur * w_cur).max(0.25);
                            let step_push = scale(total_push, 0.55 / denom);
                            if i > 1 && w_prev > 0.0 {
                                chain.points[i - 1] =
                                    add(chain.points[i - 1], scale(step_push, w_prev));
                            }
                            chain.points[i] = add(chain.points[i], scale(step_push, w_cur));
                            normal[i] = hit_n;
                        }
                    }
                }
                continue;
            }
            if !self.body.iter().any(|b| {
                b.role == Region::Trunk
                    && list.bind[0][1] < b.point_b[1]
                    && list.bind[0][2] >= b.point_b[2]
            }) {
                continue;
            }
            // Allow the collar to wrap around either shoulder,
            // but prevent a gust from flipping it through the torso.
            for (point, n) in chain.points.iter_mut().zip(normal).skip(1) {
                let relative = sub(*point, anchor);
                let behind = dot(relative, back);
                let offset = sub(relative, scale(back, behind));
                let side = offset[0].hypot(offset[1]);
                let clearance = list.material.width * 0.62 - 0.12 * side;
                if behind < clearance {
                    *point = add(*point, scale(back, (clearance - behind) * 0.32));
                    *n = back;
                }
            }
        }
    }

    fn surface_contacts(
        &self,
        chains: &[Chain],
        pose: &Pose,
        bones: &[BoneMatrix],
        to_world: impl Fn(Vec3) -> Vec3,
        center: Option<Vec3>,
        back: Option<Vec3>,
        corrections: &mut [Vec<(Vec3, f32)>],
    ) {
        // Reuse the expanded bounds for all skinned probes in this pass.
        let bounds: Vec<_> = self
            .body
            .iter()
            .zip(&pose.capsules)
            .enumerate()
            .map(|(i, (body, capsule))| {
                let margin = match body.role {
                    Region::Leg => 0.028,
                    Region::Prop => 0.021,
                    Region::Hand => 0.018,
                    _ => 0.008,
                };
                let reach = capsule.radius + margin;
                let axis = sub(capsule.b, capsule.a);
                let axis_length_sq = dot(axis, axis).max(1e-12);
                let flank = capsule.radius * 0.84;
                // Give the opening room for a knee that reaches forward.
                // Large standing clearance makes both front panels billow.
                let opens = back.map_or(0.0, |back| {
                    ((-dot(axis, back) - 0.13) / 0.025).clamp(0.0, 1.0)
                });
                let front_clearance = 0.015 + 0.040 * opens;
                let sweep = pose.sweep.get(i).copied().unwrap_or_default();
                let [a, b] = sweep;
                let bound = if body.role == Region::Leg {
                    reach.max(flank + front_clearance) + dot(a, a).max(dot(b, b)).sqrt()
                } else {
                    reach
                };
                let lo: Vec3 = std::array::from_fn(|j| capsule.a[j].min(capsule.b[j]) - bound);
                let hi: Vec3 = std::array::from_fn(|j| capsule.a[j].max(capsule.b[j]) + bound);
                ContactBounds {
                    role: body.role,
                    capsule: *capsule,
                    axis,
                    axis_length_sq,
                    flank,
                    front_clearance,
                    lo,
                    hi,
                    reach,
                    sweep,
                    max_sq: bound * bound,
                }
            })
            .collect();
        for probe in &self.probes {
            let mut point = [0.0; 3];
            for (j, w) in probe.weights.joints.iter().zip(probe.weights.weights) {
                if w > 0.0 {
                    point = add(point, scale(transform(&bones[*j as usize], probe.point), w));
                }
            }
            let point = to_world(point);
            let mut push = [0.0; 3];
            let scarf = probe.free;
            let side = center.map(|center| {
                let mut normal = [0.; 3];
                for (influence, weight) in probe.links.iter().zip(probe.weights.weights) {
                    if let Some((c, _)) = influence {
                        normal = add(normal, scale(sub(pose.authored[*c][0], center), weight));
                    }
                }
                unit([normal[0], normal[1], 0.], [0.; 3])
            });
            // Interpolate across the opening using the anchors, not the
            // instantaneous fold direction. A fold must not change its
            // own clearance as it rolls around a moving knee.
            let front = match (side, back) {
                (Some(n), Some(b)) => (-dot(n, b)).clamp(0., 1.),
                _ => 0.,
            };
            let opening = ((front - 0.2) / 0.55).clamp(0., 1.).powi(2);
            for &ContactBounds {
                role,
                capsule,
                axis,
                axis_length_sq,
                flank,
                front_clearance,
                lo,
                hi,
                reach,
                sweep: [a, b],
                max_sq,
            } in &bounds
            {
                if (0..3).any(|axis| point[axis] < lo[axis] || point[axis] > hi[axis])
                    || (!scarf && role == Region::Head)
                {
                    continue;
                }
                let axial = dot(sub(point, capsule.a), axis) / axis_length_sq;
                // The fitted pelvis capsule follows the torso. Its rounded
                // lower end artificially supports the skirt below the seat.
                // The legs provide the contact surface there.
                if !scarf && role == Region::Trunk && axial < 0.0 {
                    continue;
                }
                let part = axial.clamp(0.0, 1.0);
                let nearest = add(capsule.a, scale(axis, part));
                let away = sub(point, nearest);
                let distance_sq = dot(away, away);
                if distance_sq > max_sq {
                    continue;
                }
                let distance = distance_sq.sqrt();
                // A fixed padded thigh pushes even stationary side panels
                // out at the waist. Only the approaching surface needs room
                // for motion during the compliant contact response.
                let is_smooth_scarf = scarf
                    && probe
                        .links
                        .iter()
                        .flatten()
                        .any(|&(c, _)| self.chains[c].material.smooth_ribbon);
                let is_calm_scarf = scarf
                    && probe.links.iter().flatten().any(|&(c, _)| {
                        self.chains[c].material.smooth_ribbon && self.chains[c].material.stream == 0.0
                    });
                if is_calm_scarf && matches!(role, Region::Head | Region::Trunk | Region::Arm) {
                    // Calm smooth scarves already resolve tight elliptical back clearance in
                    // panel_limits; skip oversized circular torso/head probe pushes that create
                    // an open loop behind the neck.
                    continue;
                }
                let reach = if role == Region::Leg && !scarf && distance > 1e-7 {
                    let shift = add(a, scale(sub(b, a), part));
                    let lead = (dot(away, shift) / distance).max(0.);
                    // The fitted envelope uses the 97th percentile over
                    // the full limb. Narrow the side to its typical girth.
                    // The joint bulges beyond the shaft when the limb bends.
                    // Taper that clearance to zero at the middle of the span.
                    let end = (part * 2. - 1.).powi(4);
                    let base_reach =
                        flank + front_clearance * opening + 0.006 * end * (1. - opening) + lead;
                    if self.coat_width.is_some()
                        && let (Some(n), Some(b)) = (side, back)
                    {
                        let sag = ((dot(n, b).abs() - 0.25) / 0.50).clamp(0.0, 1.0);
                        let sag_reach = capsule.radius + 0.024 + lead;
                        base_reach + (sag_reach - base_reach).max(0.0) * sag
                    } else {
                        base_reach
                    }
                } else if is_smooth_scarf
                    && role == Region::Trunk
                    && distance > 1e-7
                    && let Some(b) = back
                {
                    let along_b = (dot(away, b) / distance).abs();
                    let r_back = capsule.radius.min(self.coat_depth);
                    let r_eff = capsule.radius * (1.0 - along_b * along_b)
                        + r_back * (along_b * along_b);
                    r_eff + 0.008
                } else {
                    reach
                };
                if distance < reach && distance > 1e-7 {
                    let mut normal = scale(away, 1.0 / distance);
                    if !is_smooth_scarf {
                        let outward = match role {
                            Region::Head | Region::Trunk if scarf => back,
                            Region::Leg | Region::Trunk => side,
                            _ => None,
                        };
                        if let Some(outward) = outward {
                            let along = dot(normal, outward);
                            if along < 0.4 {
                                normal = unit(add(normal, scale(outward, 1.0 - along)), outward);
                            }
                        }
                        if scarf && matches!(role, Region::Head | Region::Trunk | Region::Arm) {
                            normal = unit([normal[0], normal[1], normal[2].min(0.0)], normal);
                        }
                    }
                    // When coat_width is set, let leg pushes open the coat
                    // forward/back in the sagittal plane instead of flaring
                    // the flanks wide sideways.
                    if !scarf
                        && role == Region::Leg
                        && self.coat_width.is_some()
                        && let Some(back) = back
                    {
                        let right = [-back[1], back[0], 0.0];
                        let lat = dot(normal, right);
                        let trimmed = sub(normal, scale(right, lat * 0.78));
                        normal = unit(trimmed, normal);
                    }
                    // Give priority to external rigid obstacles, where
                    // the cloth has to slide between two bodies.
                    let strength = match role {
                        Region::Prop => 2.0,
                        Region::Leg if !scarf && self.coat_width.is_some() => 2.3,
                        Region::Leg => 1.5,
                        _ => 1.0,
                    };
                    push = add(push, scale(normal, (reach - distance) * strength));
                }
            }
            if dot(push, push) < 1e-12 {
                continue;
            }
            for (link, w) in probe.links.iter().zip(probe.weights.weights) {
                let Some((c, i)) = *link else { continue };
                if w < 0.01 {
                    continue;
                }
                let chain = &chains[c];
                let edge = sub(chain.points[i + 1], chain.points[i]);
                let part = (dot(sub(point, chain.points[i]), edge) / dot(edge, edge).max(1e-8))
                    .clamp(0.0, 1.0);
                for (at, share) in [(i, 1.0 - part), (i + 1, part)] {
                    if at == 0 || share < 0.01 {
                        continue;
                    }
                    let (sum, weight) = &mut corrections[c][at];
                    *sum = add(*sum, scale(push, w * share));
                    *weight += w * share;
                }
            }
        }
    }

    fn advance(
        &self,
        chains: &mut [Chain],
        pose: &Pose,
        sample: &Sample,
        mesh: &Mesh,
        offset: Vec3,
        ground: f32,
        time_s: f32,
        live_wind_dir: Vec3,
        supports: &[(Support, WorldBox)],
        wind: impl Fn(Vec3) -> Vec3,
    ) {
        let mut projected = Sample {
            bones: sample.bones.clone(),
            clock: sample.clock,
            space: sample.space,
        };
        projected.space.middle = add(projected.space.middle, offset);
        let space = projected.space;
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
        let safe = rendom_mesh::safe_mesh_size(mesh.size());
        let stretch = (0..3)
            .map(|i| space.size[i].abs() / safe[i])
            .fold(0.0, f32::max);
        for (chain, list) in chains.iter_mut().zip(&self.chains) {
            if list.material.stream > 0.0 || list.material.lag > 0.0 {
                let dir = list.stream_dir_fixed.unwrap_or_else(|| {
                    if dot(live_wind_dir, live_wind_dir) > 1e-6 {
                        live_wind_dir
                    } else {
                        [0.0; 3]
                    }
                });
                chain.set_stream_dir(dir);
            }
        }
        let mut corrections: Vec<_> = chains
            .iter()
            .map(|chain| vec![([0.0; 3], 0.0f32); chain.points.len()])
            .collect();
        let mut pass = 0;
        let center = self
            .body
            .iter()
            .zip(&pose.capsules)
            .find(|(b, _)| b.role == Region::Trunk)
            .map(|(_, b)| b.a);
        let back = self
            .body
            .iter()
            .rposition(|b| b.role == Region::Trunk)
            .map(|i| {
                let b = &self.body[i];
                let matrix = &sample.bones[b.joint_a];
                let facing = rotate(
                    space.turn,
                    sub(transform(matrix, [0., -1., 0.]), transform(matrix, [0.; 3])),
                );
                unit([facing[0], facing[1], 0.], [0., -1., 0.])
            });
        let right = back.map(|b| [-b[1], b[0], 0.0]);
        let coat_max_half = self
            .coat_width
            .map(|ratio| 0.5 * ratio * self.shoulder_width * stretch);
        cloth::step_with_post(
            chains,
            &pose.authored,
            &pose.across,
            |chains, normals| {
                if let (Some(center), Some(back)) = (center, back) {
                    self.panel_limits(chains, normals, pose, center, back, stretch);
                }
                if !supports.is_empty() {
                    for (chain, normal) in chains.iter_mut().zip(normals.iter_mut()) {
                        let margin = chain.half_thickness() + 0.012 * stretch;
                        let n_pts = chain.points.len();
                        let root = chain.points[0];
                        let root_z = root[2];
                        for i in 1..n_pts {
                            for &t in &[0.5_f32, 1.0] {
                                let pt = add(
                                    scale(chain.points[i - 1], 1.0 - t),
                                    scale(chain.points[i], t),
                                );
                                for (support, wbox) in supports {
                                    // 1) Horizontal top-surface containment (chair seat): when root
                                    // sits above top_z, keep points over the seat XY footprint on
                                    // top of the seat so the coat lies on the seat and drapes past
                                    // its edges instead of sinking through a thin slab.
                                    let top_z = wbox.middle[2] + 0.5 * wbox.size[2];
                                    let own = rotate_back(wbox.turn, sub(pt, wbox.middle));
                                    let root_own = rotate_back(wbox.turn, sub(root, wbox.middle));
                                    let is_vertical_panel = wbox.size[2] > wbox.size[1] * 2.0
                                        && wbox.size[0] > wbox.size[1] * 2.0;
                                    let over_top = !is_vertical_panel
                                        && root_z >= top_z - 0.04
                                        && own[0].abs() <= 0.5 * wbox.size[0] + margin
                                        && own[1].abs() <= 0.5 * wbox.size[1] + margin
                                        && pt[2] < top_z + margin;
                                    // 2) Vertical panel containment (chair backrest / wall): keep
                                    // cloth strictly on the same side of the panel as its root so a
                                    // seated coat or scarf never tunnels behind the backrest.
                                    let behind_panel = is_vertical_panel
                                        && root_own[1].abs() > 0.5 * wbox.size[1] * 0.4
                                        && own[0].abs() <= 0.5 * wbox.size[0] + margin * 2.5
                                        && own[2] <= 0.5 * wbox.size[2] + margin
                                        && own[2] >= -0.5 * wbox.size[2] - 0.25
                                        && own[1] * root_own[1].signum() < 0.5 * wbox.size[1] + margin;
                                    let push = if over_top {
                                        [0.0, 0.0, (top_z + margin - pt[2]).max(0.0)]
                                    } else if behind_panel {
                                        let s = root_own[1].signum();
                                        let need = 0.5 * wbox.size[1] + margin - own[1] * s;
                                        // If a coat chain is compressed between seat and backrest,
                                        // bias it slightly forward/sideways so it drapes over the
                                        // seat's side/front edges instead of buckling backward.
                                        let lat_bias = if !chain.material().free_root {
                                            let sx = if own[0] >= 0.0 { 1.0 } else { -1.0 };
                                            sx * 0.04
                                        } else {
                                            0.0
                                        };
                                        let fwd = if !chain.material().free_root && own[1] * s < 0.0 {
                                            need.max(0.0) + 0.08
                                        } else {
                                            need.max(0.0) + 0.015
                                        };
                                        rotate(wbox.turn, [lat_bias, s * fwd, 0.0])
                                    } else {
                                        support.correction_for(wbox, pt, margin)
                                    };
                                    if dot(push, push) > 1e-12 {
                                        chain.points[i] =
                                            add(chain.points[i], scale(push, t));
                                        if i > 1 && t < 1.0 {
                                            chain.points[i - 1] =
                                                add(chain.points[i - 1], scale(push, 1.0 - t));
                                        }
                                        normal[i] = unit(push, normal[i]);
                                    }
                                }
                            }
                        }
                    }
                }
                pass += 1;
                if pass != 1 && pass != 4 {
                    return;
                }
                projected.bones.copy_from_slice(&sample.bones);
                self.skin(chains, &mut projected, mesh);
                self.surface_contacts(
                    chains,
                    pose,
                    &projected.bones,
                    to_world,
                    center,
                    back,
                    &mut corrections,
                );
                for ((chain, changes), normal) in
                    chains.iter_mut().zip(&mut corrections).zip(normals)
                {
                    for (i, (sum, weight)) in changes.iter_mut().enumerate().skip(1) {
                        if *weight > 0.0 {
                            let delta = scale(*sum, 1.0 / weight.max(0.5));
                            // Compliant contact with a bounded impulse avoids
                            // launching a light tail from a deep initial overlap.
                            let correction =
                                scale(delta, 0.22 / (1.0 + dot(delta, delta).sqrt() / 0.035));
                            normal[i] = unit(correction, [0.0; 3]);
                            chain.points[i] = add(chain.points[i], correction);
                            *weight = 0.0;
                            *sum = [0.0; 3];
                        }
                    }
                }
            },
            |chains| {
                if let (Some(max_half), Some(center), Some(right)) = (coat_max_half, center, right)
                {
                    for (chain, list) in chains.iter_mut().zip(&self.chains) {
                        if !list.material.free_root {
                            let limit =
                                (max_half - (list.hem_overhang + 0.006) * stretch).max(0.03);
                            chain.clamp_lateral(center, right, limit);
                        }
                    }
                }
                if !supports.is_empty() {
                    for chain in chains.iter_mut() {
                        let margin = chain.half_thickness() + 0.012 * stretch;
                        let root = chain.points[0];
                        let is_streaming_scarf =
                            chain.material().free_root && chain.material().stream > 0.0;
                        // 1) Keep coat (and calm scarf) strictly on the root side of any
                        //    vertical backrest panel while preserving exact link lengths.
                        for (_, wbox) in supports {
                            let is_vertical_panel = wbox.size[2] > wbox.size[1] * 2.0
                                && wbox.size[0] > wbox.size[1] * 2.0;
                            if !is_vertical_panel || is_streaming_scarf {
                                continue;
                            }
                            let root_own = rotate_back(wbox.turn, sub(root, wbox.middle));
                            if root_own[1].abs() <= 0.5 * wbox.size[1] * 0.4
                                || root_own[0].abs() > 0.5 * wbox.size[0] + 0.12
                            {
                                continue;
                            }
                            let s = root_own[1].signum();
                            let plane_normal = rotate(wbox.turn, [0.0, s, 0.0]);
                            let plane_origin = add(
                                wbox.middle,
                                scale(plane_normal, 0.5 * wbox.size[1] + margin),
                            );
                            let fallback = if chain.material().free_root {
                                [0.0, 0.0, -1.0]
                            } else {
                                rotate(
                                    wbox.turn,
                                    [if root_own[0] >= 0.0 { 1.0 } else { -1.0 }, 0.0, 0.0],
                                )
                            };
                            chain.clamp_halfspace(plane_origin, plane_normal, fallback);
                            // Keep a calm hanging scarf tucked inside the backrest's width
                            // so the torso does not squeeze it sideways past the chair post.
                            if chain.material().free_root && chain.material().stream == 0.0 {
                                let half_x = (0.5 * wbox.size[0] - 0.085).max(0.05);
                                let side_x = rotate(wbox.turn, [1.0, 0.0, 0.0]);
                                let left_o = add(wbox.middle, scale(side_x, -half_x));
                                let right_o = add(wbox.middle, scale(side_x, half_x));
                                chain.clamp_halfspace(left_o, side_x, [0.0, 0.0, -1.0]);
                                chain.clamp_halfspace(right_o, scale(side_x, -1.0), [0.0, 0.0, -1.0]);
                            }
                        }
                        // 2) Keep coat links (and calm hanging scarves) whose root sits above
                        //    a horizontal seat slab on top of the seat while inside its XY
                        //    footprint so nothing pokes out beneath or beside the seat.
                        if !chain.material().free_root || chain.material().stream == 0.0 {
                            for (_, wbox) in supports {
                                let is_vertical_panel = wbox.size[2] > wbox.size[1] * 2.0
                                    && wbox.size[0] > wbox.size[1] * 2.0;
                                if is_vertical_panel {
                                    continue;
                                }
                                let top_z = wbox.middle[2] + 0.5 * wbox.size[2];
                                if root[2] < top_z - 0.04 {
                                    continue;
                                }
                                let is_calm_scarf =
                                    chain.material().free_root && chain.material().stream == 0.0;
                                let seat_margin = if is_calm_scarf {
                                    margin + 0.065
                                } else {
                                    margin
                                };
                                let tip = *chain.points.last().unwrap_or(&root);
                                let own = rotate_back(wbox.turn, sub(tip, wbox.middle));
                                let any_under_seat = is_calm_scarf
                                    && chain.points.iter().skip(1).any(|&pt| {
                                        let o = rotate_back(wbox.turn, sub(pt, wbox.middle));
                                        o[0].abs() <= 0.5 * wbox.size[0] + 0.08
                                            && o[1].abs() <= 0.5 * wbox.size[1] + 0.14
                                            && pt[2] < top_z + seat_margin
                                    });
                                if any_under_seat
                                    || (own[0].abs() <= 0.5 * wbox.size[0] + margin
                                        && own[1].abs() <= 0.5 * wbox.size[1] + margin
                                        && tip[2] < top_z + seat_margin)
                                {
                                    let fwd = back.map_or([0.0, 1.0, 0.0], |b| scale(b, -1.0));
                                    let fallback = if is_calm_scarf {
                                        // Calm scarf: fold gently inward toward the spine behind
                                        // the back rather than poking below or beside the seat.
                                        rotate(
                                            wbox.turn,
                                            [if own[0] <= 0.0 { 1.0 } else { -1.0 }, 0.0, 0.0],
                                        )
                                    } else {
                                        let side = [
                                            if own[0] >= 0.0 { 0.45 } else { -0.45 },
                                            0.0,
                                            0.0,
                                        ];
                                        unit(add(fwd, rotate(wbox.turn, side)), fwd)
                                    };
                                    chain.clamp_halfspace(
                                        [wbox.middle[0], wbox.middle[1], top_z + seat_margin],
                                        [0.0, 0.0, 1.0],
                                        fallback,
                                    );
                                }
                            }
                        }
                    }
                }
            },
            ground,
            time_s,
            wind,
        );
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
        let mesh_up = rotate_back(space.turn, [0.0, 0.0, 1.0]);
        let mesh_right = self
            .body
            .iter()
            .rposition(|b| b.role == Region::Trunk)
            .map(|i| {
                let matrix = &sample.bones[self.body[i].joint_a];
                let back_m = sub(transform(matrix, [0., -1., 0.]), transform(matrix, [0.; 3]));
                unit(cross(mesh_up, back_m), [1.0, 0.0, 0.0])
            })
            .unwrap_or([1.0, 0.0, 0.0]);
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
                let orig_up = if list.material.smooth_ribbon {
                    sub(transform(bone, add(list.bind[i], list.ribbon_up)), start)
                } else {
                    [0.0; 3]
                };
                let position = to_mesh(link[0]);
                let current = rotate(twist, sub(end, start));
                let dir = sub(to_mesh(link[1]), position);
                twist = turn_after(swing(current, dir), twist);
                if list.material.smooth_ribbon {
                    let dir_u = unit(dir, [0.0, 0.0, -1.0]);
                    // Streaming scarves always hold their broad face upright (mesh_up) so
                    // sinking bows never twist edge-on; calm scarves (stream == 0) lie flat
                    // across the back (mesh_right) when hanging downward.
                    let target_up = if list.material.stream == 0.0 {
                        let down = ((-dot(dir_u, mesh_up) - 0.25) / 0.35).clamp(0.0, 1.0);
                        unit(
                            add(scale(mesh_up, 1.0 - down), scale(mesh_right, down)),
                            mesh_right,
                        )
                    } else {
                        mesh_up
                    };
                    let cur_up = rotate(twist, orig_up);
                    let cur_p = unit(sub(cur_up, scale(dir_u, dot(cur_up, dir_u))), [0.0; 3]);
                    let mut want_p =
                        unit(sub(target_up, scale(dir_u, dot(target_up, dir_u))), [0.0; 3]);
                    if dot(cur_p, cur_p) > 0.5 && dot(want_p, want_p) > 0.5 {
                        // For downstream links, stay in the same hemisphere as the incoming
                        // ribbon frame so a dipping wave can never flip 180° into a bow-tie pinch.
                        if i > 0 && dot(cur_p, want_p) < 0.0 {
                            want_p = scale(want_p, -1.0);
                        }
                        let sin_a = dot(cross(cur_p, want_p), dir_u);
                        let cos_a = dot(cur_p, want_p).clamp(-1.0, 1.0);
                        let half = 0.5 * sin_a.atan2(cos_a);
                        let (s, c) = half.sin_cos();
                        let roll = [dir_u[0] * s, dir_u[1] * s, dir_u[2] * s, c];
                        twist = turn_after(roll, twist);
                    }
                }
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
    sweep: Vec<[Vec3; 2]>,
}

impl Pose {
    // Relative endpoint travel over the contact response time. Subtract
    // the carrier translation so riding a moving platform adds no pressure.
    fn leg_sweep(&self, before: &Pose) -> Vec<[Vec3; 2]> {
        let Some((now, old)) = self.authored.first().zip(before.authored.first()) else {
            return Vec::new();
        };
        let travel = sub(now[0], old[0]);
        let lead = |a, b| {
            let delta = sub(sub(a, b), travel);
            if dot(delta, delta) > 0.06 * 0.06 {
                return [0.; 3];
            }
            scale(
                delta,
                (0.055 / cloth::DT).min(0.075 / dot(delta, delta).sqrt().max(1e-6)),
            )
        };
        self.capsules
            .iter()
            .zip(&before.capsules)
            .map(|(a, b)| [lead(a.a, b.a), lead(a.b, b.b)])
            .collect()
    }
}

#[derive(Clone)]
pub(super) struct Sample {
    pub bones: Vec<BoneMatrix>,
    pub clock: AnimationClock,
    pub space: WorldBox,
}

#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct History {
    start: Tick,
    last: Tick,
    stride: i64,
    joints: Vec<usize>,
    bones: Vec<BoneMatrix>,
    jumps: Vec<bool>,
}

impl History {
    pub(super) fn write_at(&self, tick: Tick, output: &mut [BoneMatrix]) {
        let offset = (tick.0 - self.start.0).clamp(0, self.last.0 - self.start.0);
        let low = (offset / self.stride) as usize;
        let width = (self.last.0 - self.start.0 - low as i64 * self.stride).clamp(1, self.stride);
        let part = (offset % self.stride) as f32 / width as f32;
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

pub(super) fn touched(object: &Object) -> &[Name] {
    match &object.build {
        Build::Mesh {
            cloth_setup: Some(setup),
            ..
        } => &setup.touch,
        _ => &[],
    }
}

pub(super) fn row_history_key(film: Film<'_>, shot: &Name, key: Digest) -> Digest {
    let rows = film.rows.and_then(|rows| rows.shots.get(shot));
    let mut limbs: Vec<_> = film.led_limbs().collect();
    if rows.is_none() && limbs.is_empty() {
        return key;
    }
    limbs.sort_by_key(|(object, limb, from)| (*object, limb.clone(), from.to_string()));
    let limb_bytes = (!limbs.is_empty()).then(|| serde_json::to_vec(&limbs).expect("serializable led limbs"));
    let rows = rows.map(|rows| rows.history_digest());
    Digest::of_parts(
        [("cloth", key.0.as_slice())].into_iter()
            .chain(rows.as_ref().map(|digest| ("performance", digest.0.as_slice())))
            .chain(limb_bytes.as_deref().map(|bytes| ("led limbs", bytes))),
    )
}

fn linked_objects<'a>(film: Film<'a>, seeds: impl IntoIterator<Item = &'a Name>) -> std::collections::BTreeSet<&'a Name> {
    if film.rows.is_none() || film.scene.links.is_empty() {
        return Default::default();
    }
    let mut objects: std::collections::BTreeSet<_> = seeds.into_iter().collect();
    loop {
        let before = objects.len();
        for link in &film.scene.links {
            if link.weight > 0.0 && (objects.contains(&link.a) || objects.contains(&link.b)) {
                objects.extend([&link.a, &link.b]);
            }
        }
        if objects.len() == before {
            return objects;
        }
    }
}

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
    mesh: &Mesh,
    retarget_assets: Option<Digest>,
    meshes: &BTreeMap<Digest, Arc<Mesh>>,
    sheet: Option<&sheet::Sheet>,
    sample: impl Fn(&FrameState, WorldBox) -> Sample,
) -> Result<Arc<History>, Error> {
    let Build::Mesh { cloth, cloth_setup, hang, .. } = &object.build else {
        unreachable!()
    };
    let skeleton = mesh.skeleton.as_ref().expect("skinned mesh");
    let binding = hang.as_ref().map(|spec| hang::Binding::bind(spec, skeleton)).transpose()?;
    let hanging = binding.as_ref();
    let shot = film
        .scene
        .shots
        .iter()
        .find(|s| s.name == state.shot)
        .expect("known shot");
    let start = shot.from.resolve(&film.time.strikes)?;
    let end = state.shot_end;
    let linked = linked_objects(film, [&object.name]);
    let pose_track = |name: &Name| is_pose_track(&object.name, name.as_str())
        || linked.iter().any(|actor| is_pose_track(actor, name.as_str()));
    let tracks: Vec<_> = film
        .scene
        .tracks
        .iter()
        .filter(|(name, _)| pose_track(name))
        .collect();
    let touches = touched(object);
    let targets: Vec<_> = touches
        .iter()
        .map(|name| {
            film.scene
                .objects
                .iter()
                .find(|other| other.name == *name)
                .ok_or_else(|| error(format!("unknown cloth support {name}")))
        })
        .collect::<Result<_, _>>()?;
    let key = Digest::of(&json(&(
        object.at,
        object.yaw,
        object.size,
        &object.build,
        retarget_assets,
        &film.scene.wind,
        tracks,
        &film.time.strikes,
        start,
        end,
    )));
    let wake_objects = rendom_scene::wake_objects(film.scene).collect::<Vec<_>>();
    let key = if wake_objects.is_empty() {
        key
    } else {
        Digest::of_parts([
            ("cloth", key.0.as_slice()),
            ("wake objects", &json(&wake_objects)),
        ])
    };
    let key = if targets.is_empty() {
        key
    } else {
        Digest::of_parts([("cloth", key.0.as_slice()), ("supports", &json(&targets))])
    };
    let key = if linked.is_empty() {
        key
    } else {
        let bodies: Vec<_> = film.scene.objects.iter().filter(|object| linked.contains(&object.name)).collect();
        let links: Vec<_> = film.scene.links.iter().filter(|link| linked.contains(&link.a) && linked.contains(&link.b)).collect();
        Digest::of_parts([("cloth", key.0.as_slice()), ("linked", &json(&(bodies, links)))])
    };
    let key = row_history_key(film, &state.shot, key);
    let mut cache = cache.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(pos) = cache.iter().position(|(id, _)| *id == key) {
        let entry = cache.remove(pos).expect("known history");
        let history = Arc::clone(&entry.1);
        cache.push_back(entry);
        return Ok(history);
    }
    let prepared = (sheet.is_some() || cloth_setup.is_some()).then(|| {
        let directory = rendom_shader::default_cache_dir().join("cloth");
        let disk_key = Digest::of_parts([
            ("engine", crate::ENGINE.as_bytes()),
            (if sheet.is_some() { "sheet history" } else { "link history" }, key.0.as_slice()),
        ]);
        if let Some(history) =
            rendom_geometry::load_prepared::<History>("CLOTH", &directory, disk_key)
            && history.start == start
            && history.last == Tick(end.0 - 1)
            && history.stride == sheet.map_or(STEP, |_| sheet::STRIDE)
            && sheet.is_none_or(|sheet| history.joints.len() == sheet.joints + usize::from(hanging.is_some()))
            && (sheet.is_some() || history.joints.iter().all(|&joint| joint < skeleton.joints.len()))
            && history.bones.len() == history.jumps.len().saturating_mul(history.joints.len())
        {
            return (directory, disk_key, Some(Arc::new(history)));
        }
        (directory, disk_key, None)
    });
    if let Some((_, _, Some(history))) = &prepared {
        remember(&mut cache, key, history);
        return Ok(Arc::clone(history));
    }
    let self_driven = cloth.iter().any(|c| c.stream.is_some())
        || cloth_setup.as_ref().is_some_and(|s| s.coat_width.is_some());
    let cloth = if film.scene.wind.is_some() || self_driven {
        cloth.as_slice()
    } else {
        &[]
    };
    let links = sheet
        .is_none()
        .then(|| {
            Rig::with_prop(
                skeleton,
                cloth,
                cloth_setup.as_ref(),
                hanging.map(|lamp| lamp.joint),
            )
        })
        .transpose()?;
    let mut scene = film.scene.clone();
    scene
        .objects
        .retain(|o| o.name == object.name || touches.contains(&o.name) || linked.contains(&o.name));
    scene
        .tracks
        .retain(|name, _| pose_track(name));
    scene.shots.retain(|s| s.name == state.shot);
    keep_pose_inputs(&mut scene);
    let mut supports = targets
        .iter()
        .map(|target| {
            let support = match &target.build {
                Build::Solid { .. } => Support::Box,
                Build::Mesh { digest, ticks, .. } if ticks.is_empty() => {
                    let mesh = meshes.get(digest).ok_or_else(|| {
                        error(format!("missing cloth support mesh {}", target.name))
                    })?;
                    if mesh.skeleton.is_some() {
                        return Err(error(format!(
                            "cloth support {} needs a rigid mesh",
                            target.name
                        )));
                    }
                    if sheet.is_some() {
                        Support::sheet_mesh(mesh)
                    } else {
                        Support::mesh(mesh)
                    }
                }
                _ => {
                    return Err(error(format!(
                        "cloth support {} needs a solid box or rigid mesh",
                        target.name
                    )));
                }
            };
            Ok((
                support,
                WorldBox {
                    middle: [0.0; 3],
                    turn: rendom_core::math::UPRIGHT,
                    size: [0.0; 3],
                },
            ))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let field = film.wind_field()?;
    let read = |tick, supports: &mut [(Support, WorldBox)]| {
        let state = (Film { scene: &scene, ..film }).state_at(tick)?;
        for (name, (_, space)) in touches.iter().zip(supports) {
            *space = state
                .object(name.as_str())
                .expect("support in scene")
                .space()?;
        }
        let space = state
            .object(object.name.as_str())
            .expect("actor in scene")
            .space()?;
        Ok::<_, Error>(sample(&state, space))
    };
    let ground = field.as_ref().map_or(0.0, |f| f.settings.ground);
    let wind_at = |tick: Tick, p| {
        field
            .as_ref()
            .map_or([0.0; 3], |f| f.velocity(p, tick.seconds() as f32))
    };
    let wind_dir_at = |tick: Tick| {
        field.as_ref().map_or([0.0; 3], |f| {
            let (mean, _, _, _, _) = f.clock_packet(tick.seconds() as f32);
            let horiz = [mean[0], mean[1], 0.0];
            if dot(horiz, horiz) > 1e-8 {
                unit(horiz, [0.0; 3])
            } else {
                let (s, c) = f.settings.direction.rem_euclid(360.0).to_radians().sin_cos();
                [c, s, 0.0]
            }
        })
    };
    if let Some(sheet) = sheet {
        let first = read(start, &mut supports)?;
        let history = Arc::new(sheet.history(
            start,
            end,
            first,
            mesh,
            ground,
            supports,
            read,
            wind_at,
            hanging,
            field.as_ref().is_some_and(|field| {
                !field.has_sources()
                    && field.settings.gust_size >= 2.0
                    && (field.settings.speed != 0.0 || !field.settings.keys.is_empty())
            }),
        )?);
        if let Some((directory, disk_key, _)) = prepared {
            rendom_geometry::save_prepared("CLOTH", &directory, disk_key, history.as_ref());
        }
        remember(&mut cache, key, &history);
        return Ok(history);
    }
    let rig = links.expect("links prepared without a sheet");
    let mut first = read(start, &mut supports)?;
    let ahead = read(Tick((start.0 + STEP).min(end.0 - 1)), &mut supports)?;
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
    let entry = if let Some(lamp) = hanging && !ahead.clock.discontinuity(first.clock) {
        scale(sub(lamp.anchor(&ahead, mesh), lamp.anchor(&first, mesh)), cloth::DT.recip())
    } else if first.space.middle != ahead.space.middle {
        scale(sub(ahead.space.middle, first.space.middle), 1.0 / cloth::DT)
    } else {
        velocities.first().copied().unwrap_or_default()
    };
    // Give pre-roll the same leading contact as the first moving step.
    let incoming = if ahead.clock.discontinuity(first.clock) {
        Vec::new()
    } else {
        next.leg_sweep(&pose)
    };
    let mut hang_motion = hang::Motion::default();
    let mut pre_lamp = None;
    for step in (1..=pre).rev() {
        let t = -((step - 1) as f32) * cloth::DT;
        let authored: Vec<_> = pose
            .authored
            .iter()
            .zip(&velocities)
            .map(|(points, &v)| points.iter().map(|&p| add(p, scale(v, t))).collect())
            .collect();
        let mut capsules: Vec<_> = pose
            .capsules
            .iter()
            .map(|b| Capsule {
                a: add(b.a, scale(entry, t)),
                b: add(b.b, scale(entry, t)),
                ..*b
            })
            .collect();
        if let Some(lamp) = hanging {
            let mut sample = first.clone();
            sample.space.middle = add(sample.space.middle, scale(entry, t));
            let tick = Tick(start.0 - (step - 1) * STEP);
            lamp.advance(&mut hang_motion, &mut sample, mesh, &rig, cloth::DT, false, |p| wind_at(tick, p));
            pre_lamp = Some((lamp.joint, sample.bones[lamp.joint]));
            for (body, capsule) in rig.body.iter().zip(&mut capsules) {
                if body.role == Region::Prop && body.joint_a == lamp.joint {
                    *capsule = rig.capsule(body, &sample, mesh);
                }
            }
        }
        let shifted = Pose {
            authored,
            across: pose.across.clone(),
            capsules,
            sweep: incoming.clone(),
        };
        let pre_tick = Tick(start.0 - (step - 1) * STEP);
        rig.advance(
            &mut chains,
            &shifted,
            &first,
            mesh,
            scale(entry, t),
            ground,
            pre_tick.seconds() as f32,
            wind_dir_at(pre_tick),
            &supports,
            |p| wind_at(pre_tick, p),
        );
    }
    let span = end.0 - 1 - start.0;
    let count = if hanging.is_some() {
        (span + STEP - 1).div_euclid(STEP) + 1
    } else {
        span.div_euclid(STEP) + 2
    };
    if let Some((joint, bone)) = pre_lamp {
        first.bones[joint] = bone;
    }
    let joints: Vec<_> = rig
        .chains
        .iter()
        .flat_map(|chain| chain.ids.iter().copied())
        .chain(hanging.map(|lamp| lamp.joint))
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
        stride: STEP,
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
            read(tick, &mut supports)?
        };
        if let Some(lamp) = hanging
            && (i != 0 || pre == 0)
        {
            let jump = previous.as_ref().is_some_and(|(clock, _, _)| sample.clock.discontinuity(*clock));
            let dt = if i == 0 { cloth::DT } else {
                (tick.0 - (start.0 + (i - 1) * STEP)) as f32 / rendom_core::time::TICKS_PER_SECOND as f32
            };
            if dt > 0.0 {
                lamp.advance(&mut hang_motion, &mut sample, mesh, &rig, dt, jump, |p| wind_at(tick, p));
            }
        }
        let mut pose = rig.pose(&sample, mesh);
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
            if !clock_jump && !rotated {
                pose.sweep = pose.leg_sweep(old_pose);
            }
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
            rig.advance(
                &mut chains,
                &pose,
                &sample,
                mesh,
                [0.0; 3],
                ground,
                tick.seconds() as f32,
                wind_dir_at(tick),
                &supports,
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
    if let Some((directory, disk_key, _)) = prepared {
        rendom_geometry::save_prepared("CLOTH", &directory, disk_key, history.as_ref());
    }
    remember(&mut cache, key, &history);
    Ok(history)
}

fn remember(cache: &mut VecDeque<(Digest, Arc<History>)>, key: Digest, history: &Arc<History>) {
    // Keep recently used shots, subject to a memory budget. A single long shot still fits as a unit.
    while cache.iter().map(|(_, h)| h.bones.len()).sum::<usize>() + history.bones.len() > 2_500_000
    {
        if cache.pop_front().is_none() {
            break;
        }
    }
    cache.push_back((key, Arc::clone(history)));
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
    film: Film<'_>,
    frames: std::ops::Range<u32>,
) -> Result<BTreeMap<u32, Digest>, Error> {
    let actors: Vec<_> = inputs
        .scene
        .objects
        .iter()
        .filter(|o| has_cloth(o) || matches!(&o.build, Build::Mesh { hang: Some(_), .. }))
        .collect();
    let hanging = |o: &Object| matches!(&o.build, Build::Mesh { hang: Some(_), .. });
    let self_driven = |o: &Object| {
        matches!(&o.build, Build::Mesh { cloth, cloth_setup, .. }
            if cloth.iter().any(|c| c.stream.is_some())
                || cloth_setup.as_ref().is_some_and(|s| s.coat_width.is_some()))
    };
    if (inputs.scene.wind.is_none() && !actors.iter().any(|o| hanging(o) || self_driven(o)))
        || actors.is_empty()
        || frames.is_empty()
    {
        return Ok(BTreeMap::new());
    }
    let uses_sheet = |actor: &Object| {
        matches!(&actor.build, Build::Mesh {
            cloth, cloth_setup: Some(setup), ..
        } if setup.kind == rendom_scene::cloth::ClothSolver::Sheet
            && (!hanging(actor) || !cloth.is_empty() && inputs.scene.wind.is_some()))
    };
    let sampling = if actors.iter().any(|actor| uses_sheet(actor))
        && !actors.iter().any(|actor| hanging(actor) && !uses_sheet(actor))
    {
        sheet::STRIDE
    } else {
        STEP
    };
    let mut scene = inputs.scene.clone();
    let supports: Vec<_> = scene
        .objects
        .iter()
        .filter(|o| actors.iter().any(|actor| touched(actor).contains(&o.name)))
        .map(|o| o.name.clone())
        .collect();
    let linked = linked_objects(film, actors.iter().map(|actor| &actor.name));
    scene.objects.retain(|o| has_cloth(o) || hanging(o) || supports.contains(&o.name) || linked.contains(&o.name));
    keep_pose_inputs(&mut scene);
    scene.tracks.retain(|name, _| {
        actors
            .iter()
            .any(|actor| is_pose_track(&actor.name, name.as_str()))
            || linked.iter().any(|actor| is_pose_track(actor, name.as_str()))
    });
    let field = film.wind_field()?;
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
            hang,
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
        let preroll_steps = if uses_sheet(actor) {
            sheet::preroll_steps(pre) * (sheet::STRIDE / STEP)
        } else {
            (pre * cloth::HZ as f32).round() as i64
        };
        prerolls.push(preroll_steps);
        let mut asset = json(&(
            &actor.name,
            digest,
            ik,
            retarget,
            retarget_assets,
            cloth,
            cloth_setup,
        ));
        if let Some(hang) = hang {
            asset.extend(json(hang));
        }
        asset_inputs.push(asset);
    }
    let seed = Digest::of(&json(&(asset_inputs, settings)));
    let seed = if supports.is_empty() {
        seed
    } else {
        let builds: Vec<_> = scene
            .objects
            .iter()
            .filter(|o| supports.contains(&o.name))
            .map(|o| (&o.name, &o.build))
            .collect();
        Digest::of_parts([
            ("cloth", seed.0.as_slice()),
            ("support shapes", &json(&builds)),
        ])
    };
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
                let through = ((last.0 - start.0 + sampling - 1) / sampling).max(0);
                Some((frame, through * (sampling / STEP)))
            })
            .collect();
        if asked.is_empty() {
            continue;
        }
        let mut digest = Digest::of_parts([
            ("inputs", seed.0.as_slice()),
            ("cut", &start.0.to_le_bytes()),
        ]);
        let wind_packet = |tick: Tick| {
            let at = tick.seconds() as f32;
            let clock = field.as_ref().map(|f| f.clock_packet(at));
            let wakes: Vec<_> = field
                .iter()
                .flat_map(|f| f.wake_samples(at).chain(f.shelter_samples()))
                .map(|p| [p.position_radius, p.axis_height, p.speeds])
                .collect();
            if wakes.is_empty() {
                json(&clock)
            } else {
                json(&(clock, wakes))
            }
        };
        // The first velocity is taken from the first two samples, independently of the shutter.
        let film = Film { scene: &scene, ..film };
        let first = film.state_at(start)?;
        let ahead = film.state_at(Tick((start.0 + STEP).min(end.0 - 1)))?;
        let packed_pose = |state: &FrameState| -> Result<Vec<u8>, Error> {
            let boxes = state
                .objects
                .iter()
                .map(|o| o.space().map(|s| (s.middle, s.turn, s.size)))
                .collect::<Result<Vec<_>, _>>()?;
            let mut packed = json(&(boxes, &state.values));
            if film.rows.is_some() {
                let poses: Vec<_> = state.objects.iter().map(|object| &object.pose).collect();
                packed.extend(json(&poses));
            }
            Ok(packed)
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
                    ("wind", &wind_packet(Tick(start.0 - j * STEP))),
                ]);
            }
        }
        let mut i = 0;
        for (frame, through) in asked {
            while i <= through {
                let tick = Tick((start.0 + i * STEP).min(end.0 - 1));
                let pose = packed_pose(&film.state_at(tick)?)?;
                digest = Digest::of_parts([
                    ("previous", digest.0.as_slice()),
                    ("pose", &pose),
                    ("wind", &wind_packet(tick)),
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
        let mut joints: Vec<Joint> = Vec::new();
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
            skin_mode: Default::default(),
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
            foliage: None,
            ignored: Vec::new(),
        }
    }

    #[test]
    fn held_lamp_swings_after_a_stop_and_keeps_the_handle_at_subframes() {
        let mut scene = simple_scene();
        scene.wind = None;
        scene.shots[0].to = serde_json::from_value(json!(5.0)).unwrap();
        if let Build::Mesh { cloth, hang, .. } = &mut scene.objects[0].build {
            cloth.clear();
            *hang = Some(serde_json::from_value(json!({
                "from": "anchor", "at": [0.1, 0, 0], "joint": "tip"
            })).unwrap());
        }
        let mut mesh = sibling_rig();
        let skeleton = mesh.skeleton.as_mut().unwrap();
        skeleton.rest_places = vec![[0.0, 0.0, 0.2]];
        skeleton.weights = vec![rendom_mesh::SkinWeight {
            joints: [2, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        }];
        let actor = &scene.objects[0];
        let Build::Mesh { hang: Some(spec), .. } = &actor.build else { unreachable!() };
        let bone = skeleton.joints[2].inverse_bind;
        let pivot = bind_origin(&bone).unwrap();
        let lamp = hang::Binding::bind(spec, skeleton).unwrap();
        let time = FilmTime {
            rate: FrameRate::new(24, 1).unwrap(), end: Tick(240_000), strikes: Strikes::default(),
        };
        let film = Film { scene: &scene, time: &time, folder: Path::new("."), rows: None };
        let read = |state: &FrameState, space: WorldBox| {
            let mut sample = sample(&mesh, state, space);
            sample.bones[0][0][3] = 0.8 * (state.tick.seconds() as f32).min(0.5);
            sample
        };
        let build = |at| {
            let state = state_at(&scene, &time.strikes, at).unwrap();
            history(&Histories::default(), film, actor, &state, &mesh,
                None, &BTreeMap::new(), None, read).unwrap()
        };
        let query = |history: &History, at| {
            let state = state_at(&scene, &time.strikes, at).unwrap();
            let mut frame = read(&state, state.objects[0].space().unwrap());
            let authored = frame.bones[2];
            history.write_at(at, &mut frame.bones);
            let solved = std::mem::replace(&mut frame.bones[2], authored);
            lamp.apply(&mut frame, &mesh, solved);
            let handle = transform(&frame.bones[2], pivot);
            assert!((handle[0] - frame.bones[0][0][3] - 0.1).abs() < 1e-5);
            let delta = sub(transform(&frame.bones[2], [0., 0., 0.2]), handle);
            assert!((dot(delta, delta).sqrt() - 0.2).abs() < 1e-5);
            delta
        };
        let after_stop = Tick(29_173);
        let row = build(Tick(0));
        let swung = query(&row, after_stop);
        assert_eq!(swung, query(&build(after_stop), after_stop));
        let peak = (12..36)
            .map(|frame| query(&row, time.rate.frame_to_tick(frame))[0].abs())
            .fold(0.0, f32::max);
        assert!(peak > 0.02);
        for frame in 108..120 {
            assert!(query(&row, time.rate.frame_to_tick(frame))[0].abs() < 0.01);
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
        let build = |time: &FilmTime, ask| {
            let cache = Histories::default();
            let state = state_at(&scene, &time.strikes, ask).unwrap();
            let film = Film {
                scene: &scene,
                time,
                folder: Path::new("."),
                rows: None,
            };
            history(
                &cache,
                film,
                actor,
                &state,
                &mesh,
                None,
                &BTreeMap::new(),
                None,
                |s, b| sample(&mesh, s, b),
            )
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
            rows: None,
        };
        let state = state_at(&scene, &time.strikes, Tick(0)).unwrap();
        let history = history(
            &Histories::default(),
            film,
            actor,
            &state,
            &mesh,
            None,
            &BTreeMap::new(),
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
        let quality = crate::Quality::named(crate::Quality::DEFAULT).unwrap();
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

    #[test]
    fn moving_a_named_support_invalidates_cloth_history() {
        let mut scene = simple_scene();
        let Build::Mesh { cloth_setup, .. } = &mut scene.objects[0].build else {
            unreachable!()
        };
        *cloth_setup =
            Some(serde_json::from_value(json!({"kind": "sheet", "touch": ["bench"]})).unwrap());
        scene.objects.push(
            serde_json::from_value(json!({
                "name": "bench", "class": "free", "at": [0,0,1.5], "size": [1,1,1],
                "build": {"kind": "solid"}
            }))
            .unwrap(),
        );
        let time = FilmTime {
            rate: FrameRate::new(24, 1).unwrap(),
            end: Tick(144_000),
            strikes: Strikes::default(),
        };
        let quality = crate::Quality::named(crate::Quality::DEFAULT).unwrap();
        let cloth_id = |scene: &rendom_scene::Scene, frames| {
            frame_inputs(
                &crate::FrameInputs {
                    frame: 0,
                    scene,
                    time: &time,
                    shaders: &[],
                    quality: &quality,
                    caches: &[],
                    pictures: crate::Pictures::none(),
                    engine: "test",
                    tracing: "test",
                },
                Film { scene, time: &time, folder: Path::new("."), rows: None },
                frames,
            )
            .unwrap()
        };
        let row = cloth_id(&scene, 0..12);
        let single = cloth_id(&scene, 10..11);
        assert_eq!(row[&10], single[&10]);
        scene.objects[1].at[2] += 0.1;
        assert_ne!(row[&10], cloth_id(&scene, 10..11)[&10]);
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
            let mut matrices = Vec::new();
            let mut samples = Vec::new();
            if variant == "calm" {
                let state = state_at(&scene, &clock.strikes, Tick(280_000)).unwrap();
                let space = state.object(actor.name.as_str()).unwrap().space().unwrap();
                let pose = rig.pose(&sample(&mesh, &state, space), &mesh);

                let body = sample(&mesh, &state, space);
                let mut chains: Vec<_> = rig
                    .chains
                    .iter()
                    .zip(&pose.authored)
                    .map(|(list, points)| Chain::new(points.clone(), list.material, [0.; 3]))
                    .collect();
                for _ in 0..360 {
                    rig.advance(&mut chains, &pose, &body, &mesh, [0.; 3], 0., 0., [0.; 3], &[], |_| [0.; 3]);
                }
                for (list, chain) in rig
                    .chains
                    .iter()
                    .zip(&chains)
                    .filter(|(list, _)| list.material.free_root)
                {
                    for (joint, link) in list.ids.iter().zip(chain.points.windows(2)) {
                        let angle = (-unit(sub(link[1], link[0]), [0.; 3])[2])
                            .clamp(-1., 1.)
                            .acos()
                            .to_degrees();
                        let mut gap = f32::INFINITY;
                        for b in &pose.capsules {
                            for n in 1..=12 {
                                let p = rendom_core::math::mix(link[0], link[1], n as f32 / 12.);
                                gap = gap.min(distance(p, b.nearest(p)) - b.radius);
                            }
                        }
                        eprintln!(
                            "{} angle {:.1}, closest support {:.1} mm",
                            skeleton.joints[*joint].name,
                            angle,
                            gap * 1000.
                        );
                        assert!(
                            angle <= 15.0 || gap <= 0.01,
                            "unsupported scarf link after three seconds in calm"
                        );
                    }
                }
            }
            let film = Film {
                scene: &scene,
                time: clock,
                folder: dir,
                rows: None,
            };
            let cache = Histories::default();
            let mut built = 0.0;
            for shot in &scene.shots {
                let at = shot.from.resolve(&clock.strikes).unwrap();
                let state = state_at(&scene, &clock.strikes, at).unwrap();
                let begin = Instant::now();
                history(
                    &cache,
                    film,
                    actor,
                    &state,
                    &mesh,
                    None,
                    &BTreeMap::new(),
                    None,
                    |s, b| sample(&mesh, s, b),
                )
                .unwrap();
                built += begin.elapsed().as_secs_f64();
            }
            let mut old = vec![None; rig.chains.len()];
            let mut old_step = vec![None; rig.chains.len()];
            let mut worst = vec![[0.0_f32; 3]; rig.chains.len()];
            let mut old_shot = None;
            let mut old_time = 0.0;
            let mut wraps = BTreeMap::new();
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
                let h = history(
                    &cache,
                    film,
                    actor,
                    &state,
                    &mesh,
                    None,
                    &BTreeMap::new(),
                    None,
                    |s, b| sample(&mesh, s, b),
                )
                .unwrap();
                let mut bones = authored.bones.clone();
                h.write_at(tick, &mut bones);
                matrices.extend_from_slice(&bones);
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
                    samples.push(tip);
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
                frame += 1;
                tick = rate.frame_to_tick(frame);
            }
            std::fs::write(
                dir.join(format!("{variant}.bones")),
                bytemuck::cast_slice(&matrices),
            )
            .unwrap();
            std::fs::write(
                dir.join(format!("{variant}.tips")),
                bytemuck::cast_slice(&samples),
            )
            .unwrap();
            result.insert(variant, json!({
            "history_seconds_two_shots": built,
            "chain_max_step_delta_stretch_mm": cloth.iter().zip(worst).map(|(c, w)| (c.name.as_str(), w.map(|v| v * 1000.0))).collect::<BTreeMap<_,_>>(),
            "wraps":wraps,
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
        let Build::Mesh { file, .. } = &actor.build else {
            unreachable!()
        };
        let mesh = Mesh::of(&rendom_mesh::Bytes::read(&dir.join(file)).unwrap()).unwrap();
        let state = state_at(&scene, &time.strikes, Tick(0)).unwrap();
        let film = Film {
            scene: &scene,
            time: &time,
            folder: dir,
            rows: None,
        };
        let mut past = Vec::new();
        let start = Instant::now();
        for _ in 0..5 {
            let cache = Histories::default();
            history(
                &cache,
                film,
                actor,
                &state,
                &mesh,
                None,
                &BTreeMap::new(),
                None,
                |s, b| sample(&mesh, s, b),
            )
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

    /// Build a small watertight closed-surface 3D ribbon scarf (5 links, 14 mm thick)
    /// plus a trunk body capsule and optional coat chains for synthetic verification.
    fn synthetic_scarf_and_coat_mesh() -> Mesh {
        let mut nodes = Vec::new();
        let mut joints: Vec<Joint> = Vec::new();
        let mut add_joint = |name: &str, parent: Option<u32>, world_pos: Vec3| {
            let parent_pos = parent.map_or([0.0; 3], |pi| {
                // In this helper every parent is stored with its world pos in inverse_bind.
                let inv = joints[pi as usize].inverse_bind;
                [-inv[0][3], -inv[1][3], -inv[2][3]]
            });
            let idx = nodes.len() as u32;
            nodes.push(BoneNode {
                name: name.into(),
                parent,
                translation: sub(world_pos, parent_pos),
                rotation: rendom_core::math::UPRIGHT,
                scale: [1.0; 3],
                matrix: None,
            });
            let mut inv = IDENTITY_BONE;
            inv[0][3] = -world_pos[0];
            inv[1][3] = -world_pos[1];
            inv[2][3] = -world_pos[2];
            joints.push(Joint {
                name: name.into(),
                node: idx,
                inverse_bind: inv,
            });
            idx
        };

        let pelvis = add_joint("pelvis", None, [0.0, 0.0, 0.92]);
        let chest = add_joint("chest", Some(pelvis), [0.0, 0.0, 1.40]);
        let _neck = add_joint("neck", Some(chest), [0.0, 0.0, 1.50]);
        let _head = add_joint("head", Some(_neck), [0.0, 0.0, 1.72]);
        let _arm_l = add_joint("upper_arm_L", Some(chest), [-0.20, 0.0, 1.40]);
        let _arm_r = add_joint("upper_arm_R", Some(chest), [0.20, 0.0, 1.40]);
        let _thigh_l = add_joint("thigh_L", Some(pelvis), [-0.08, 0.0, 0.90]);
        let _shin_l = add_joint("shin_L", Some(_thigh_l), [-0.08, 0.0, 0.48]);
        let _thigh_r = add_joint("thigh_R", Some(pelvis), [0.08, 0.0, 0.90]);
        let _shin_r = add_joint("shin_R", Some(_thigh_r), [0.08, 0.0, 0.48]);

        // Scarf A: 5 joints extending along -X behind neck (y = -0.14, z = 1.46)
        let mut scarf_a = Vec::new();
        for k in 0..5 {
            scarf_a.push(add_joint(
                &format!("scarf_a{k}"),
                Some(chest),
                [-0.04 - 0.12 * k as f32, -0.14, 1.46],
            ));
        }
        // Scarf B: 5 joints slightly lower and offset
        let mut scarf_b = Vec::new();
        for k in 0..5 {
            scarf_b.push(add_joint(
                &format!("scarf_b{k}"),
                Some(chest),
                [-0.02 - 0.10 * k as f32, -0.16, 1.40],
            ));
        }
        // Coat flanks (L = +X, R = -X)
        let fl_up = add_joint("sk_flank_L_up", Some(pelvis), [0.16, 0.0, 0.92]);
        let fl_hem = add_joint("sk_flank_L_hem", Some(fl_up), [0.16, 0.0, 0.62]);
        let fr_up = add_joint("sk_flank_R_up", Some(pelvis), [-0.16, 0.0, 0.92]);
        let fr_hem = add_joint("sk_flank_R_hem", Some(fr_up), [-0.16, 0.0, 0.62]);

        let mut rest_places = Vec::new();
        let mut rest_normals = Vec::new();
        let mut weights = Vec::new();
        let mut triangles = Vec::new();

        // Add trunk & shoulder & leg vertices so auto-capsules & shoulder_width fit cleanly.
        for &(j, p) in &[
            (pelvis, [0.13, 0.0, 1.05]),
            (pelvis, [-0.13, 0.0, 1.05]),
            (pelvis, [0.0, 0.12, 1.05]),
            (pelvis, [0.0, -0.12, 1.05]),
            (chest, [0.24, 0.0, 1.40]),
            (chest, [-0.24, 0.0, 1.40]),
            (chest, [0.0, 0.13, 1.43]),
            (chest, [0.0, -0.13, 1.43]),
            (_thigh_l, [-0.08, 0.075, 0.70]),
            (_thigh_l, [-0.155, 0.0, 0.70]),
            (_thigh_r, [0.08, 0.075, 0.70]),
            (_thigh_r, [0.155, 0.0, 0.70]),
        ] {
            rest_places.push(p);
            rest_normals.push([0.0, -1.0, 0.0]);
            weights.push(rendom_mesh::SkinWeight {
                joints: [j as u16, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
        }
        // Coat hem vertices at X = ±0.19 (overhang ~0.03 m beyond flank bone at ±0.16)
        for &(j_up, j_hem, sx) in &[(fl_up, fl_hem, 1.0_f32), (fr_up, fr_hem, -1.0_f32)] {
            for k in 0..4 {
                let z = 0.85 - 0.12 * k as f32;
                let w_hem = (k as f32 / 3.0).clamp(0.0, 1.0);
                rest_places.push([sx * 0.19, 0.0, z]);
                rest_normals.push([sx, 0.0, 0.0]);
                weights.push(rendom_mesh::SkinWeight {
                    joints: [j_up as u16, j_hem as u16, 0, 0],
                    weights: [1.0 - w_hem, w_hem, 0.0, 0.0],
                });
            }
        }

        // Build a watertight closed rectangular prism tube for scarf_a (20 cross-section rings, 4 corners each).
        // Ring corners around perimeter in CCW order when looking along -X:
        //   0: (y - ty, z + hz) top-back   (normal ~ -Y/+Z)
        //   1: (y - ty, z - hz) bot-back   (normal ~ -Y/-Z)
        //   2: (y + ty, z - hz) bot-front  (normal ~ +Y/-Z)
        //   3: (y + ty, z + hz) top-front  (normal ~ +Y/+Z)
        let scarf_ring_start = rest_places.len() as u32;
        let rings = 21usize;
        let ty = 0.007_f32; // 14 mm thick closed ribbon
        let hz = 0.065_f32; // 130 mm tall ribbon
        let ring_offsets = [
            ([0.0, -ty, hz], [0.0, -0.92, 0.39]),
            ([0.0, -ty, -hz], [0.0, -0.92, -0.39]),
            ([0.0, ty, -hz], [0.0, 0.92, -0.39]),
            ([0.0, ty, hz], [0.0, 0.92, 0.39]),
        ];
        for r in 0..rings {
            let u = r as f32 / (rings - 1) as f32; // 0..1 over 0.60 m
            let x = -0.04 - 0.60 * u;
            // Smooth linear weights along scarf_a0..scarf_a4
            let seg_f = (u * 4.0).clamp(0.0, 4.0);
            let i0 = (seg_f.floor() as usize).min(4);
            let i1 = (i0 + 1).min(4);
            let frac = seg_f - i0 as f32;
            let sw = if i0 == i1 {
                rendom_mesh::SkinWeight {
                    joints: [scarf_a[i0] as u16, 0, 0, 0],
                    weights: [1.0, 0.0, 0.0, 0.0],
                }
            } else {
                rendom_mesh::SkinWeight {
                    joints: [scarf_a[i0] as u16, scarf_a[i1] as u16, 0, 0],
                    weights: [1.0 - frac, frac, 0.0, 0.0],
                }
            };
            for &(off, nrm) in &ring_offsets {
                rest_places.push([x + off[0], -0.14 + off[1], 1.46 + off[2]]);
                rest_normals.push(nrm);
                weights.push(sw);
            }
        }
        // Connect rings with outward-winding triangles (positive signed volume!).
        for r in 0..(rings - 1) {
            let a = scarf_ring_start + (r * 4) as u32;
            let b = scarf_ring_start + ((r + 1) * 4) as u32;
            for c in 0..4u32 {
                let cn = (c + 1) % 4;
                triangles.push([a + c, b + c, b + cn]);
                triangles.push([a + c, b + cn, a + cn]);
            }
        }
        // Close root cap (r=0, outward +X) and tip cap (r=rings-1, outward -X).
        let r0 = scarf_ring_start;
        triangles.push([r0, r0 + 1, r0 + 2]);
        triangles.push([r0, r0 + 2, r0 + 3]);
        let r1 = scarf_ring_start + ((rings - 1) * 4) as u32;
        triangles.push([r1, r1 + 2, r1 + 1]);
        triangles.push([r1, r1 + 3, r1 + 2]);

        let corners = rest_places
            .iter()
            .zip(&rest_normals)
            .map(|(&place, &normal)| rendom_mesh::Corner {
                place,
                normal,
                ..rendom_mesh::Corner::default()
            })
            .collect();
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for p in &rest_places {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        Mesh {
            corners,
            triangles,
            parts: Vec::new(),
            materials: Vec::new(),
            pictures: Vec::new(),
            bounds: [lo, hi],
            moments: Vec::new(),
            patterns: Vec::new(),
            skeleton: Some(Skeleton {
                nodes,
                joints,
                rest_places,
                rest_normals,
                weights,
                clips: Vec::new(),
                skin_mode: Default::default(),
            }),
            ignored: Vec::new(),
            foliage: None,
        }
    }

    #[test]
    fn synthetic_scarf_keeps_length_within_3_percent_and_closed_surface_when_wind_drops() {
        let mesh = synthetic_scarf_and_coat_mesh();
        let skel = mesh.skeleton.as_ref().unwrap();
        let chains_spec: Vec<ClothChain> = serde_json::from_value(json!([
            {
                "name": "scarf_a",
                "bones": ["scarf_a0", "scarf_a1", "scarf_a2", "scarf_a3", "scarf_a4"],
                "kind": "light_scarf",
                "stream": 3.8,
                "stream_direction": 195.0,
                "lag": 0.0,
                "max_bend": 22.0
            },
            {
                "name": "scarf_b",
                "bones": ["scarf_b0", "scarf_b1", "scarf_b2", "scarf_b3", "scarf_b4"],
                "kind": "light_scarf",
                "stream": 3.8,
                "stream_direction": 195.0,
                "lag": 1.0,
                "max_bend": 22.0
            },
            {
                "name": "coat_flank_l",
                "bones": ["sk_flank_L_up", "sk_flank_L_hem"],
                "kind": "heavy_wool"
            },
            {
                "name": "coat_flank_r",
                "bones": ["sk_flank_R_up", "sk_flank_R_hem"],
                "kind": "heavy_wool"
            }
        ]))
        .unwrap();
        let setup: ClothSetup = serde_json::from_value(json!({ "coat_width": 0.95 })).unwrap();
        let rig = Rig::new(skel, &chains_spec, Some(&setup)).unwrap();

        let space = WorldBox {
            middle: mesh.middle(),
            turn: rendom_core::math::UPRIGHT,
            size: mesh.size(),
        };
        let rest_sample = Sample {
            bones: skel.rest_bones(),
            clock: AnimationClock {
                clip: None,
                time: 0.0,
                duration: 0.0,
            },
            space,
        };
        let pose = rig.pose(&rest_sample, &mesh);
        let mut chains: Vec<_> = rig
            .chains
            .iter()
            .zip(&pose.authored)
            .map(|(list, pts)| Chain::new(pts.clone(), list.material, [0.0; 3]))
            .collect();

        // Measure rest scarf_a mesh centerline arc length and closed signed volume.
        let ring_start = skel.rest_places.len() - 21 * 4;
        let centerline_arc = |places: &[Vec3]| -> f32 {
            let centers: Vec<Vec3> = (0..21)
                .map(|r| {
                    let base = ring_start + r * 4;
                    let sum = add(
                        add(places[base], places[base + 1]),
                        add(places[base + 2], places[base + 3]),
                    );
                    scale(sum, 0.25)
                })
                .collect();
            centers.windows(2).map(|w| distance(w[0], w[1])).sum()
        };
        let signed_volume = |places: &[Vec3]| -> f32 {
            mesh.triangles
                .iter()
                .map(|&[a, b, c]| {
                    dot(
                        places[a as usize],
                        cross(places[b as usize], places[c as usize]),
                    ) / 6.0
                })
                .sum()
        };
        let rest_arc = centerline_arc(&skel.rest_places);
        let rest_vol = signed_volume(&skel.rest_places);
        assert!(rest_vol > 1e-4, "synthetic scarf must be closed outward: vol={rest_vol}");

        // Simulate 3 seconds: strong gust (6 m/s) -> complete calm (0 m/s) -> cross gust!
        for step_i in 0..(3 * cloth::HZ) {
            let t = step_i as f32 * cloth::DT;
            let wind_vec = if t < 1.0 {
                [-5.8, -1.5, 0.0]
            } else if t < 2.0 {
                [0.0, 0.0, 0.0]
            } else {
                [-2.0, -3.5, 0.0]
            };
            let wdir = if dot(wind_vec, wind_vec) > 1e-6 {
                unit(wind_vec, [-1.0, 0.0, 0.0])
            } else {
                [-0.966, -0.259, 0.0]
            };
            rig.advance(
                &mut chains,
                &pose,
                &rest_sample,
                &mesh,
                [0.0; 3],
                0.0,
                t,
                wdir,
                &[],
                |_| wind_vec,
            );
            if step_i % 24 == 0 {
                let mut posed = rest_sample.clone();
                rig.skin(&chains, &mut posed, &mesh);
                let skinned = skel.skin_lbs(&posed.bones);
                let arc = centerline_arc(&skinned.places);
                let err = (arc - rest_arc).abs() / rest_arc;
                assert!(
                    err < 0.03,
                    "step {step_i}: scarf length drifted {:.2}% (arc={arc:.4}, rest={rest_arc:.4})",
                    err * 100.0
                );
                let vol = signed_volume(&skinned.places);
                assert!(
                    vol > rest_vol * 0.75,
                    "step {step_i}: scarf closed volume collapsed ({vol:.6} vs rest {rest_vol:.6})"
                );
                // Every ring corner normal must stay outward from the ribbon centerline
                // and opposite faces must remain separated (closed, uninverted surface).
                for r in 1..20 {
                    let base = ring_start + r * 4;
                    let center = scale(
                        add(
                            add(skinned.places[base], skinned.places[base + 1]),
                            add(skinned.places[base + 2], skinned.places[base + 3]),
                        ),
                        0.25,
                    );
                    for c in 0..4 {
                        let out = sub(skinned.places[base + c], center);
                        assert!(
                            dot(skinned.normals[base + c], out) > 0.0,
                            "step {step_i} ring {r} corner {c}: normal inverted inward: n={:?} out={out:?}",
                            skinned.normals[base + c]
                        );
                    }
                    assert!(
                        dot(skinned.normals[base], skinned.normals[base + 3]) < -0.4,
                        "step {step_i} ring {r}: front/back faces collapsed or crossed"
                    );
                    // Roll stabilization keeps the ribbon upright (top corner stays above bottom corner).
                    assert!(
                        skinned.places[base][2] > skinned.places[base + 1][2] + 0.05,
                        "step {step_i} ring {r}: ribbon rolled upside-down"
                    );
                }
                // Scarf must remain streaming even during zero wind (tip extends > 70% of rest length).
                let tip = *chains[0].points.last().unwrap();
                let root = chains[0].points[0];
                assert!(
                    distance(tip, root) > 0.70 * rest_arc,
                    "step {step_i}: scarf collapsed to knot (chord={:.3}, rest={rest_arc:.3})",
                    distance(tip, root)
                );
                // Coat hem width must stay within coat_width * shoulder_width.
                let hem_l_x = chains[2].points.last().unwrap()[0];
                let hem_r_x = chains[3].points.last().unwrap()[0];
                let hem_w = (hem_l_x - hem_r_x).abs() + 2.0 * rig.chains[2].hem_overhang;
                assert!(
                    hem_w <= 0.95 * rig.shoulder_width + 0.015,
                    "step {step_i}: coat hem {hem_w:.3}m exceeded 0.95 * shoulder {:.3}m",
                    rig.shoulder_width
                );
            }
        }
    }

    #[test]
    fn single_frame_equals_clip_frame_with_stream_and_coat_width() {
        let mesh = synthetic_scarf_and_coat_mesh();
        let mut scene = simple_scene();
        scene.objects[0].at = mesh.middle();
        scene.objects[0].size = mesh.size();
        scene.objects[0].build = serde_json::from_value(json!({
            "kind": "mesh",
            "file": "rig.glb",
            "digest": Digest::of(b"rig"),
            "cloth": [
                {"name": "scarf_a", "bones": ["scarf_a0","scarf_a1","scarf_a2","scarf_a3","scarf_a4"], "kind": "light_scarf", "stream": 3.5, "stream_direction": 200.0, "lag": 0.0},
                {"name": "scarf_b", "bones": ["scarf_b0","scarf_b1","scarf_b2","scarf_b3","scarf_b4"], "kind": "light_scarf", "stream": 3.5, "stream_direction": 200.0, "lag": 1.0},
                {"name": "coat_flank_l", "bones": ["sk_flank_L_up","sk_flank_L_hem"], "kind": "heavy_wool"},
                {"name": "coat_flank_r", "bones": ["sk_flank_R_up","sk_flank_R_hem"], "kind": "heavy_wool"}
            ],
            "cloth_setup": {"coat_width": 0.95}
        }))
        .unwrap();
        let time = FilmTime {
            rate: FrameRate::new(24, 1).unwrap(),
            end: Tick(144_000),
            strikes: Strikes::default(),
        };
        let actor = &scene.objects[0];
        let build = |ask| {
            let state = state_at(&scene, &time.strikes, ask).unwrap();
            let film = Film {
                scene: &scene,
                time: &time,
                folder: Path::new("."),
                rows: None,
            };
            history(
                &Histories::default(),
                film,
                actor,
                &state,
                &mesh,
                None,
                &BTreeMap::new(),
                None,
                |s, b| sample(&mesh, s, b),
            )
            .unwrap()
        };
        let at = time.rate.frame_to_tick(42);
        let clip_h = build(Tick(0));
        let alone_h = build(at);
        let mut bones_clip = mesh.skeleton.as_ref().unwrap().rest_bones();
        let mut bones_alone = bones_clip.clone();
        clip_h.write_at(at, &mut bones_clip);
        alone_h.write_at(at, &mut bones_alone);
        assert_eq!(bones_clip, bones_alone);
    }

    #[test]
    fn calm_zero_stream_scarf_hangs_long_and_quiet_without_bunching() {
        let mesh = synthetic_scarf_and_coat_mesh();
        let skel = mesh.skeleton.as_ref().unwrap();
        let chains_spec: Vec<ClothChain> = serde_json::from_value(json!([
            {
                "name": "scarf_a",
                "bones": ["scarf_a0", "scarf_a1", "scarf_a2", "scarf_a3", "scarf_a4"],
                "kind": "light_scarf",
                "stream": 0.0,
                "max_bend": 24.0
            }
        ]))
        .unwrap();
        let rig = Rig::new(skel, &chains_spec, None).unwrap();
        let space = WorldBox {
            middle: mesh.middle(),
            turn: rendom_core::math::UPRIGHT,
            size: mesh.size(),
        };
        let rest_sample = Sample {
            bones: skel.rest_bones(),
            clock: AnimationClock {
                clip: None,
                time: 0.0,
                duration: 0.0,
            },
            space,
        };
        let pose = rig.pose(&rest_sample, &mesh);
        let mut chains: Vec<_> = rig
            .chains
            .iter()
            .zip(&pose.authored)
            .map(|(list, pts)| Chain::new(pts.clone(), list.material, [0.0; 3]))
            .collect();
        let rest_len: f32 = chains[0].lengths.iter().sum();
        for step_i in 0..(4 * cloth::HZ) {
            rig.advance(
                &mut chains,
                &pose,
                &rest_sample,
                &mesh,
                [0.0; 3],
                0.0,
                step_i as f32 * cloth::DT,
                [0.0; 3],
                &[],
                |_| [0.0; 3],
            );
        }
        let root = chains[0].points[0];
        let tip = *chains[0].points.last().unwrap();
        let chord = distance(tip, root);
        // Must hang downward quietly and unbunched (chord > 80% of full length, tip well below root).
        assert!(tip[2] < root[2] - 0.65 * rest_len, "tip did not hang down: root={root:?} tip={tip:?}");
        assert!(chord > 0.80 * rest_len, "calm scarf bunched: chord={chord:.3} rest={rest_len:.3}");
    }

    #[test]
    fn coat_rests_on_chair_seat_and_drapes_over_edge_with_touch() {
        let mesh = synthetic_scarf_and_coat_mesh();
        let skel = mesh.skeleton.as_ref().unwrap();
        let chains_spec: Vec<ClothChain> = serde_json::from_value(json!([
            {
                "name": "coat_flank_l",
                "bones": ["sk_flank_L_up", "sk_flank_L_hem"],
                "kind": "heavy_wool",
                "stiffness": 5.0
            },
            {
                "name": "coat_flank_r",
                "bones": ["sk_flank_R_up", "sk_flank_R_hem"],
                "kind": "heavy_wool",
                "stiffness": 5.0
            }
        ]))
        .unwrap();
        let setup: ClothSetup = serde_json::from_value(json!({
            "coat_width": 0.95,
            "touch": ["chair_seat"]
        }))
        .unwrap();
        let rig = Rig::new(skel, &chains_spec, Some(&setup)).unwrap();
        // Lower actor so coat hem starts above a 0.45 m seat box and settles onto it.
        let space = WorldBox {
            middle: [mesh.middle()[0], mesh.middle()[1], mesh.middle()[2] - 0.28],
            turn: rendom_core::math::UPRIGHT,
            size: mesh.size(),
        };
        let rest_sample = Sample {
            bones: skel.rest_bones(),
            clock: AnimationClock {
                clip: None,
                time: 0.0,
                duration: 0.0,
            },
            space,
        };
        let pose = rig.pose(&rest_sample, &mesh);
        let mut chains: Vec<_> = rig
            .chains
            .iter()
            .zip(&pose.authored)
            .map(|(list, pts)| Chain::new(pts.clone(), list.material, [0.0; 3]))
            .collect();
        let seat = [
            (
                Support::Box,
                WorldBox {
                    middle: [0.0, -0.05, 0.225],
                    turn: rendom_core::math::UPRIGHT,
                    size: [0.55, 0.45, 0.45],
                },
            ),
            (
                Support::Box,
                WorldBox {
                    middle: [0.0, -0.26, 0.69],
                    turn: rendom_core::math::UPRIGHT,
                    size: [0.55, 0.04, 0.48],
                },
            ),
        ];
        for step_i in 0..(2 * cloth::HZ) {
            rig.advance(
                &mut chains,
                &pose,
                &rest_sample,
                &mesh,
                [0.0; 3],
                0.0,
                step_i as f32 * cloth::DT,
                [0.0; 3],
                &seat,
                |_| [0.0; 3],
            );
        }
        // Coat link over the 0.45 m seat must stay supported on top of the seat (midpoint >= 0.45),
        // stay strictly in front of the backrest (y >= -0.24), and drape over side/front edges.
        for chain in &chains {
            let p0 = chain.points[0];
            let tip = *chain.points.last().unwrap();
            let mid = scale(add(p0, tip), 0.5);
            assert!(
                mid[2] >= 0.45,
                "coat body sank through 0.45 m chair seat: mid={mid:?} tip={tip:?}"
            );
            assert!(
                tip[1] >= -0.245,
                "coat hem went behind chair backrest: tip={tip:?}"
            );
            let over_seat = (tip[0]).abs() <= 0.275 && (tip[1] - (-0.05)).abs() <= 0.225;
            if over_seat {
                assert!(
                    tip[2] >= 0.44,
                    "coat hem over seat sank through 0.45 m chair seat: tip={tip:?}"
                );
            } else {
                // Draped smoothly over the front/side seat edge (above unsupported 0.20 m rest height).
                assert!(
                    tip[2] >= 0.28,
                    "coat hem fell below chair edge instead of draping: tip={tip:?}"
                );
            }
        }
    }
}
