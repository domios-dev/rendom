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
            let (weight, width, drag, damping, stiffness, bend, cone) = match chain.kind {
                ClothKind::HeavyWool => (1.05, 0.22, 0.59, 4.2, 32.0, 12.0, 0.70),
                ClothKind::LightScarf => (0.19, 0.12, 0.8, 5.2, 0.0, 18.0, 0.25),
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
        Ok(Self {
            probes: Probe::sample(skeleton, &lists),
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
    ) {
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
                let reach = if role == Region::Leg && !scarf && distance > 1e-7 {
                    let shift = add(a, scale(sub(b, a), part));
                    let lead = (dot(away, shift) / distance).max(0.);
                    // The fitted envelope uses the 97th percentile over
                    // the full limb. Narrow the side to its typical girth.
                    // The joint bulges beyond the shaft when the limb bends.
                    // Taper that clearance to zero at the middle of the span.
                    let end = (part * 2. - 1.).powi(4);
                    flank + front_clearance * opening + 0.006 * end * (1. - opening) + lead
                } else {
                    reach
                };
                if distance < reach && distance > 1e-7 {
                    let mut normal = scale(away, 1.0 / distance);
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
                    // Give priority to external rigid obstacles, where
                    // the cloth has to slide between two bodies.
                    let strength = match role {
                        Region::Prop => 2.0,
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
        cloth::step(
            chains,
            &pose.authored,
            &pose.across,
            |chains, normals| {
                if let (Some(center), Some(back)) = (center, back) {
                    self.panel_limits(chains, normals, pose, center, back);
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
            ground,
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
    let tracks: Vec<_> = film
        .scene
        .tracks
        .iter()
        .filter(|(name, _)| is_pose_track(&object.name, name.as_str()))
        .collect();
    let touches = if sheet.is_some() {
        touched(object)
    } else {
        &[]
    };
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
    let cloth = if film.scene.wind.is_some() { cloth.as_slice() } else { &[] };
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
        .retain(|o| o.name == object.name || touches.contains(&o.name));
    scene
        .tracks
        .retain(|name, _| is_pose_track(&object.name, name.as_str()));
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
    let field = rendom_scene::wind_field(film.scene, &film.time.strikes)?;
    let read = |tick, supports: &mut [(Support, WorldBox)]| {
        let state = state_at(&scene, &film.time.strikes, tick)?;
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
        rig.advance(
            &mut chains,
            &shifted,
            &first,
            mesh,
            scale(entry, t),
            ground,
            |p| wind_at(Tick(start.0 - (step - 1) * STEP), p),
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
            rig.advance(&mut chains, &pose, &sample, mesh, [0.0; 3], ground, |p| {
                wind_at(tick, p)
            });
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
    frames: std::ops::Range<u32>,
) -> Result<BTreeMap<u32, Digest>, Error> {
    let actors: Vec<_> = inputs
        .scene
        .objects
        .iter()
        .filter(|o| has_cloth(o) || matches!(&o.build, Build::Mesh { hang: Some(_), .. }))
        .collect();
    let hanging = |o: &Object| matches!(&o.build, Build::Mesh { hang: Some(_), .. });
    if (inputs.scene.wind.is_none() && !actors.iter().any(|o| hanging(o))) || actors.is_empty() || frames.is_empty() {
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
    scene
        .objects
        .retain(|o| has_cloth(o) || hanging(o) || supports.contains(&o.name));
    keep_pose_inputs(&mut scene);
    scene.tracks.retain(|name, _| {
        actors
            .iter()
            .any(|actor| is_pose_track(&actor.name, name.as_str()))
    });
    let field = rendom_scene::wind_field(inputs.scene, &inputs.time.strikes)?;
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
                    ("wind", &wind_packet(Tick(start.0 - j * STEP))),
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
        let film = Film { scene: &scene, time: &time, folder: Path::new(".") };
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
                    rig.advance(&mut chains, &pose, &body, &mesh, [0.; 3], 0., |_| [0.; 3]);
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
}
