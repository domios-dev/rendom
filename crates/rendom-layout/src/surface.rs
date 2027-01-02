//! Surface height sampling for `on=<mesh>` and `on=<copies>` placement, checks, and probing.
//!
//! `rendom-layout` stays free of file I/O and mesh decoding (enforced by crate borders). Callers
//! that have loaded meshes pass a [`SurfaceSampler`] implementation; without one, placement falls
//! back to the top of the support's bounding box.

use crate::solve::world_half_extents;
use crate::spec::LayoutObject;
use rendom_core::Name;
use rendom_core::math::Turn;
use rendom_scene::{Build, Object, WorldBox, turn_from_angles};
use std::collections::BTreeMap;

/// One solved object's world placement passed to a [`SurfaceSampler`].
#[derive(Debug, Clone, Copy)]
pub struct SurfaceTarget<'a> {
    pub name: &'a str,
    pub build: &'a Build,
    pub centre: [f64; 3],
    pub size: [f64; 3],
    pub turn: Turn,
}

impl<'a> SurfaceTarget<'a> {
    /// Builds a [`SurfaceTarget`] from a solved scene [`Object`] at rest.
    pub fn from_object(object: &'a Object) -> Self {
        Self {
            name: object.name.as_str(),
            build: &object.build,
            centre: object.at.map(f64::from),
            size: object.size.map(f64::from),
            turn: object.turn(),
        }
    }

    /// Builds a [`SurfaceTarget`] from a scene [`Object`] at a frame's [`WorldBox`].
    pub fn from_world_box(object: &'a Object, wb: &WorldBox) -> Self {
        Self {
            name: object.name.as_str(),
            build: &object.build,
            centre: wb.middle.map(f64::from),
            size: wb.size.map(f64::from),
            turn: wb.turn,
        }
    }
}

/// Queries the real surface elevation (highest world Z) of a mesh or copies support at `(x, y)`.
///
/// Plain boxes, planes, and solids return `false` from [`SurfaceSampler::is_surface`] so existing
/// flat supports remain bit-for-bit identical.
pub trait SurfaceSampler {
    /// True when `target` carries a surface that should be sampled directly rather than using the
    /// top of its bounding box (for example, a mesh or copies of meshes).
    fn is_surface(&self, target: &SurfaceTarget<'_>) -> bool;

    /// Highest world-Z point on `target`'s surface directly under `(x, y)`, or `None` when `(x, y)`
    /// does not hit the surface.
    fn height_at(&self, target: &SurfaceTarget<'_>, x: f64, y: f64) -> Option<f64>;
}

/// Top used by placement, before world coordinates are rounded for drawing.
pub struct PlacementTop {
    /// Bounding box fallback elevation.
    pub box_z: f64,
    /// Surface elevation at the centre, if the sampler hit it there.
    pub sampled_z: Option<f64>,
    /// A box placed elsewhere on this support may have to sample a different elevation.
    pub sculpted: bool,
}

pub(crate) fn placement_tops(
    objects: &BTreeMap<Name, &LayoutObject>,
    groups: &BTreeMap<Name, Vec<Name>>,
    sizes: &BTreeMap<Name, [f64; 3]>,
    centres: &BTreeMap<Name, [f64; 3]>,
    sampler: Option<&dyn SurfaceSampler>,
) -> BTreeMap<Name, PlacementTop> {
    let bounds: BTreeMap<_, _> = objects
        .iter()
        .map(|(name, object)| {
            let centre = centres[name];
            let half = world_half_extents(sizes[name], object.yaw, object.pitch, object.roll);
            let low = std::array::from_fn::<_, 3, _>(|axis| centre[axis] - half[axis]);
            let high = std::array::from_fn::<_, 3, _>(|axis| centre[axis] + half[axis]);
            (name, (low, high))
        })
        .collect();
    objects
        .keys()
        .chain(groups.keys())
        .filter_map(|name| {
            let members = groups
                .get(name)
                .map(Vec::as_slice)
                .unwrap_or(std::slice::from_ref(name));
            let mut low = [f64::INFINITY; 3];
            let mut high = [f64::NEG_INFINITY; 3];
            for member in members {
                let (lo, hi) = bounds[member];
                for axis in 0..3 {
                    low[axis] = low[axis].min(lo[axis]);
                    high[axis] = high[axis].max(hi[axis]);
                }
            }
            if members.is_empty() {
                return None;
            }
            let surface = sampler.filter(|sampler| {
                entity_has_surface(name, objects, groups, sizes, centres, *sampler)
            });
            let sampled_z = surface.and_then(|sampler| {
                entity_surface_height_at(
                    name,
                    objects,
                    groups,
                    sizes,
                    centres,
                    sampler,
                    f64::midpoint(low[0], high[0]),
                    f64::midpoint(low[1], high[1]),
                )
            });
            Some((
                name.clone(),
                PlacementTop {
                    box_z: high[2],
                    sampled_z,
                    sculpted: surface.is_some(),
                },
            ))
        })
        .collect()
}

/// True if `entity` (an object or any member of a group) is a sculpted surface according to `sampler`.
pub(crate) fn entity_has_surface(
    entity: &Name,
    obj_map: &BTreeMap<Name, &LayoutObject>,
    group_members: &BTreeMap<Name, Vec<Name>>,
    sizes: &BTreeMap<Name, [f64; 3]>,
    centres: &BTreeMap<Name, [f64; 3]>,
    sampler: &dyn SurfaceSampler,
) -> bool {
    let members: &[Name] = group_members
        .get(entity)
        .map(Vec::as_slice)
        .unwrap_or(std::slice::from_ref(entity));
    members.iter().any(|m| {
        let (Some(&om), Some(&c), Some(&s)) = (obj_map.get(m), centres.get(m), sizes.get(m)) else {
            return false;
        };
        let target = SurfaceTarget {
            name: m.as_str(),
            build: &om.build,
            centre: c,
            size: s,
            turn: turn_from_angles(om.yaw, om.pitch, om.roll),
        };
        sampler.is_surface(&target)
    })
}

/// Samples the highest surface Z of `entity` at `(x, y)` when `entity` has at least one sculpted
/// surface member. Returns `None` if no member covers `(x, y)`.
pub(crate) fn entity_surface_height_at(
    entity: &Name,
    obj_map: &BTreeMap<Name, &LayoutObject>,
    group_members: &BTreeMap<Name, Vec<Name>>,
    sizes: &BTreeMap<Name, [f64; 3]>,
    centres: &BTreeMap<Name, [f64; 3]>,
    sampler: &dyn SurfaceSampler,
    x: f64,
    y: f64,
) -> Option<f64> {
    let members: &[Name] = group_members
        .get(entity)
        .map(Vec::as_slice)
        .unwrap_or(std::slice::from_ref(entity));
    let mut best: Option<f64> = None;
    for m in members {
        let (Some(&om), Some(&c), Some(&s)) = (obj_map.get(m), centres.get(m), sizes.get(m)) else {
            continue;
        };
        let target = SurfaceTarget {
            name: m.as_str(),
            build: &om.build,
            centre: c,
            size: s,
            turn: turn_from_angles(om.yaw, om.pitch, om.roll),
        };
        let hit = if sampler.is_surface(&target) {
            sampler.height_at(&target, x, y)
        } else {
            let he = world_half_extents(s, om.yaw, om.pitch, om.roll);
            ((c[0] - he[0] - 1e-6..=c[0] + he[0] + 1e-6).contains(&x)
                && (c[1] - he[1] - 1e-6..=c[1] + he[1] + 1e-6).contains(&y))
            .then_some(c[2] + he[2])
        };
        if let Some(z) = hit {
            best = Some(best.map_or(z, |b| b.max(z)));
        }
    }
    best
}

/// Resolves the support top Z for `on = entity` at `(x, y)`, falling back to `fallback_hi_z`
/// whenever no sampler is provided, `entity` is not a sculpted surface, or `(x, y)` misses.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_entity_surface_z(
    entity: &Name,
    obj_map: &BTreeMap<Name, &LayoutObject>,
    group_members: &BTreeMap<Name, Vec<Name>>,
    sizes: &BTreeMap<Name, [f64; 3]>,
    centres: &BTreeMap<Name, [f64; 3]>,
    surfaces: Option<&dyn SurfaceSampler>,
    x: f64,
    y: f64,
    fallback_hi_z: f64,
) -> f64 {
    let Some(sampler) = surfaces else {
        return fallback_hi_z;
    };
    if !entity_has_surface(entity, obj_map, group_members, sizes, centres, sampler) {
        return fallback_hi_z;
    }
    entity_surface_height_at(entity, obj_map, group_members, sizes, centres, sampler, x, y)
        .unwrap_or(fallback_hi_z)
}
