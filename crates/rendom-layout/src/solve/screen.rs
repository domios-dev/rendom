//! Phase 3: dependency tracking for `screen`-placed objects and solving them from the finished
//! cameras at their declared `screen.at` time.

use super::keys::camera_at_tick;
use super::places::object_place_refs;
use super::world_half_extents;
use crate::camera::solve_screen_x;
use crate::spec::LayoutObject;
use crate::surface::{SurfaceSampler, resolve_entity_surface_z};
use rendom_core::{Error, Failure, Name, Strikes};
use rendom_scene::Shot;
use std::collections::{BTreeMap, BTreeSet};

/// Returns the set of objects that declare `screen` or transitively depend on one.
pub(crate) fn find_screen_dependent(
    obj_map: &BTreeMap<Name, &LayoutObject>,
    group_members: &BTreeMap<Name, Vec<Name>>,
) -> BTreeSet<Name> {
    let mut deps: BTreeMap<Name, Vec<Name>> = BTreeMap::new();
    for (name, o) in obj_map {
        let mut list = Vec::new();
        for target in object_place_refs(o) {
            if let Some(members) = group_members.get(&target) {
                list.extend(members.iter().cloned());
            } else {
                list.push(target);
            }
        }
        deps.insert(name.clone(), list);
    }

    let mut is_screen: BTreeSet<Name> = obj_map
        .iter()
        .filter_map(|(n, o)| o.screen.as_ref().map(|_| n.clone()))
        .collect();

    loop {
        let mut changed = false;
        for (name, list) in &deps {
            if !is_screen.contains(name) && list.iter().any(|d| is_screen.contains(d)) {
                is_screen.insert(name.clone());
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    is_screen
}

pub(crate) fn is_screen_entity(
    name: &Name,
    screen_placed: &BTreeSet<Name>,
    group_members: &BTreeMap<Name, Vec<Name>>,
) -> bool {
    if let Some(members) = group_members.get(name) {
        members.iter().any(|m| screen_placed.contains(m))
    } else {
        screen_placed.contains(name)
    }
}

pub(crate) fn first_screen_member(
    name: &Name,
    screen_placed: &BTreeSet<Name>,
    group_members: &BTreeMap<Name, Vec<Name>>,
) -> Name {
    if let Some(members) = group_members.get(name) {
        members
            .iter()
            .find(|m| screen_placed.contains(*m))
            .cloned()
            .unwrap_or_else(|| name.clone())
    } else {
        name.clone()
    }
}

#[allow(clippy::too_many_arguments)]
fn entity_bounds_phase3(
    name: &Name,
    obj_map: &BTreeMap<Name, &LayoutObject>,
    group_members: &BTreeMap<Name, Vec<Name>>,
    sizes: &BTreeMap<Name, [f64; 3]>,
    x_shifts: &BTreeMap<Name, f64>,
    inherited_lifts: &BTreeMap<Name, f64>,
    shots: &[Shot],
    strikes: &Strikes,
    aspect: f64,
    surfaces: Option<&dyn SurfaceSampler>,
    stack: &mut Vec<Name>,
    centres: &mut BTreeMap<Name, [f64; 3]>,
) -> Result<([f64; 3], [f64; 3]), Error> {
    if let Some(members) = group_members.get(name) {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for m in members {
            let c = solve_object_phase3(
                m,
                obj_map,
                group_members,
                sizes,
                x_shifts,
                inherited_lifts,
                shots,
                strikes,
                aspect,
                surfaces,
                stack,
                centres,
            )?;
            let om = obj_map[m];
            let he = world_half_extents(sizes[m], om.yaw, om.pitch, om.roll);
            for i in 0..3 {
                lo[i] = lo[i].min(c[i] - he[i]);
                hi[i] = hi[i].max(c[i] + he[i]);
            }
        }
        Ok((lo, hi))
    } else {
        let c = solve_object_phase3(
            name,
            obj_map,
            group_members,
            sizes,
            x_shifts,
            inherited_lifts,
            shots,
            strikes,
            aspect,
            surfaces,
            stack,
            centres,
        )?;
        let on = obj_map[name];
        let he = world_half_extents(sizes[name], on.yaw, on.pitch, on.roll);
        Ok((
            [c[0] - he[0], c[1] - he[1], c[2] - he[2]],
            [c[0] + he[0], c[1] + he[1], c[2] + he[2]],
        ))
    }
}

/// Solves a `screen`-placed object (or one depending on it) in Phase 3 using the solved cameras.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_object_phase3(
    name: &Name,
    obj_map: &BTreeMap<Name, &LayoutObject>,
    group_members: &BTreeMap<Name, Vec<Name>>,
    sizes: &BTreeMap<Name, [f64; 3]>,
    x_shifts: &BTreeMap<Name, f64>,
    inherited_lifts: &BTreeMap<Name, f64>,
    shots: &[Shot],
    strikes: &Strikes,
    aspect: f64,
    surfaces: Option<&dyn SurfaceSampler>,
    stack: &mut Vec<Name>,
    centres: &mut BTreeMap<Name, [f64; 3]>,
) -> Result<[f64; 3], Error> {
    if let Some(&c) = centres.get(name) {
        return Ok(c);
    }
    if let Some(pos) = stack.iter().position(|n| n == name) {
        let mut chain: Vec<&str> = stack[pos..].iter().map(Name::as_str).collect();
        chain.push(name.as_str());
        return Err(Error::new(
            Failure::Refused,
            "place.circle",
            format!("circle: {}", chain.join(" -> ")),
            format!("break the cycle by giving {} a plain place", chain[0]),
        ));
    }
    stack.push(name.clone());
    let o = obj_map[name];
    let s = sizes[name];
    let he = world_half_extents(s, o.yaw, o.pitch, o.roll);
    let mut c = [f64::NAN; 3];

    if let Some(ref at) = o.at {
        c[0] = at[0];
        c[1] = at[1];
        if at.len() == 3 {
            c[2] = at[2];
        }
    }

    let mut fallback_on: Option<Name> = None;
    let mut fallback_neighbour: Option<Name> = None;
    let mut on_hi_z: Option<f64> = None;

    macro_rules! bounds_of {
        ($target:expr) => {
            entity_bounds_phase3(
                $target,
                obj_map,
                group_members,
                sizes,
                x_shifts,
                inherited_lifts,
                shots,
                strikes,
                aspect,
                surfaces,
                stack,
                centres,
            )?
        };
    }

    let lift = o.lift.unwrap_or(0.0) + inherited_lifts.get(name).copied().unwrap_or(0.0);
    let sink = o.sink.unwrap_or(0.0);
    if let Some(ref target) = o.on {
        let (_, thi) = bounds_of!(target);
        on_hi_z = Some(thi[2]);
        c[2] = thi[2] + he[2] + lift - sink;
        fallback_on = Some(target.clone());
    }

    let gap = o.gap.unwrap_or(0.0);
    if let Some(ref target) = o.left_of {
        let (tlo, _) = bounds_of!(target);
        c[0] = tlo[0] - gap - he[0];
        fallback_neighbour = Some(target.clone());
    }
    if let Some(ref target) = o.right_of {
        let (_, thi) = bounds_of!(target);
        c[0] = thi[0] + gap + he[0];
        fallback_neighbour = Some(target.clone());
    }
    if let Some(ref target) = o.front_of {
        let (tlo, _) = bounds_of!(target);
        c[1] = tlo[1] - gap - he[1];
        fallback_neighbour = Some(target.clone());
    }
    if let Some(ref target) = o.behind {
        let (_, thi) = bounds_of!(target);
        c[1] = thi[1] + gap + he[1];
        fallback_neighbour = Some(target.clone());
    }

    if let Some(ref inside) = o.inside
        && let Some(ref on_target) = o.on
    {
        let (tlo, thi) = bounds_of!(on_target);
        if let Some(v) = inside.left {
            c[0] = tlo[0] + v + he[0];
        }
        if let Some(v) = inside.right {
            c[0] = thi[0] - v - he[0];
        }
        if let Some(v) = inside.front {
            c[1] = tlo[1] + v + he[1];
        }
        if let Some(v) = inside.back {
            c[1] = thi[1] - v - he[1];
        }
    }

    if let Some(ref align) = o.align {
        for (axis, edge, target) in [
            (0, 0, &align.x),
            (0, -1, &align.left),
            (0, 1, &align.right),
            (1, 0, &align.y),
            (1, -1, &align.front),
            (1, 1, &align.back),
        ] {
            if let Some(t) = target {
                let (tlo, thi) = bounds_of!(t);
                c[axis] = match edge {
                    0 => 0.5 * (tlo[axis] + thi[axis]),
                    -1 => tlo[axis] + he[axis],
                    _ => thi[axis] - he[axis],
                };
            }
        }
    }

    // Resolve Y fallback first so Y is ready before `screen.x`.
    if c[1].is_nan()
        && let Some(r) = fallback_neighbour.as_ref().or(fallback_on.as_ref())
    {
        let (tlo, thi) = bounds_of!(r);
        c[1] = 0.5 * (tlo[1] + thi[1]);
    }
    let [aside_x, aside_y] = o.aside.unwrap_or_default();
    c[1] += aside_y;

    if let Some(ref screen) = o.screen {
        let tick = screen.at.resolve(strikes)?;
        let cam = camera_at_tick(shots, strikes, tick)?;
        c[0] = solve_screen_x(
            name.as_str(),
            c[1],
            c[2],
            s,
            rendom_scene::turn_from_angles(o.yaw, o.pitch, o.roll),
            screen.x,
            &cam,
            aspect,
        )?;
    } else if c[0].is_nan()
        && let Some(r) = fallback_neighbour.as_ref().or(fallback_on.as_ref())
    {
        let (tlo, thi) = bounds_of!(r);
        c[0] = 0.5 * (tlo[0] + thi[0]);
    }

    c[0] += aside_x;
    if let Some(&dx) = x_shifts.get(name) {
        c[0] += dx;
    }

    if let Some(ref target) = o.on {
        let fallback_z = on_hi_z.expect("on target resolved above");
        let new_z = resolve_entity_surface_z(
            target,
            obj_map,
            group_members,
            sizes,
            centres,
            surfaces,
            c[0],
            c[1],
            fallback_z,
        ) + he[2]
            + lift
            - sink;
        if let Some(ref screen) = o.screen
            && (new_z - c[2]).abs() > 1e-4
        {
            c[2] = new_z;
            let tick = screen.at.resolve(strikes)?;
            let cam = camera_at_tick(shots, strikes, tick)?;
            c[0] = solve_screen_x(
                name.as_str(),
                c[1],
                c[2],
                s,
                rendom_scene::turn_from_angles(o.yaw, o.pitch, o.roll),
                screen.x,
                &cam,
                aspect,
            )? + aside_x
                + x_shifts.get(name).copied().unwrap_or(0.0);
            c[2] = resolve_entity_surface_z(
                target,
                obj_map,
                group_members,
                sizes,
                centres,
                surfaces,
                c[0],
                c[1],
                fallback_z,
            ) + he[2]
                + lift
                - sink;
        } else {
            c[2] = new_z;
        }
    }

    stack.pop();
    centres.insert(name.clone(), c);
    Ok(c)
}
