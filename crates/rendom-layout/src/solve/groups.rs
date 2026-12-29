//! Group expansion, scale/lift inheritance, X-root discovery, and `centre_x` resolution.

use super::places::entity_bounds_phase1;
use super::screen::is_screen_entity;
use super::unknown_name_error;
use crate::spec::{LayoutGroup, LayoutObject};
use crate::surface::SurfaceSampler;
use rendom_core::{Error, Failure, Name};
use std::collections::{BTreeMap, BTreeSet};

type GroupInheritance = (
    BTreeMap<Name, Vec<(Name, f32)>>,
    BTreeMap<Name, f32>,
    BTreeMap<Name, f64>,
);

/// Validates group references, scales, and lifts before solving.
pub(crate) fn validate_groups(
    groups: &[LayoutGroup],
    all_names: &BTreeSet<Name>,
    known_strs: &[&str],
    errors: &mut Vec<Error>,
) {
    for g in groups {
        for m in &g.members {
            if !all_names.contains(m) {
                errors.push(unknown_name_error(
                    "object or group",
                    m.as_str(),
                    known_strs.iter().copied(),
                ));
            }
        }
        if let Some(ref cx) = g.centre_x
            && !all_names.contains(cx)
        {
            errors.push(unknown_name_error(
                "object or group",
                cx.as_str(),
                known_strs.iter().copied(),
            ));
        }
        if let Some(sc) = g.scale
            && (!sc.is_finite() || sc <= 0.0)
        {
            errors.push(Error::new(
                Failure::Refused,
                "size.invalid_value",
                format!("group \"{}\": scale {sc} must be finite and above zero", g.name),
                format!("set a positive scale on group \"{}\"", g.name),
            ));
        }
        if let Some(l) = g.lift
            && !l.is_finite()
        {
            errors.push(Error::new(
                Failure::Refused,
                "place.invalid",
                format!("group \"{}\": lift is not finite", g.name),
                format!("set a finite lift in metres on group \"{}\"", g.name),
            ));
        }
    }
}

/// Expands every group recursively into deduplicated member object names, catching group cycles.
pub(crate) fn expand_all_groups(
    grp_map: &BTreeMap<Name, &LayoutGroup>,
) -> Result<BTreeMap<Name, Vec<Name>>, Error> {
    let mut group_members = BTreeMap::new();
    for gname in grp_map.keys() {
        let mut flat = Vec::new();
        let mut seen_objs = BTreeSet::new();
        let mut stack = Vec::new();
        expand_group(gname, grp_map, &mut stack, &mut seen_objs, &mut flat)?;
        group_members.insert(gname.clone(), flat);
    }
    Ok(group_members)
}

fn expand_group(
    name: &Name,
    grp_map: &BTreeMap<Name, &LayoutGroup>,
    stack: &mut Vec<Name>,
    seen_objs: &mut BTreeSet<Name>,
    out: &mut Vec<Name>,
) -> Result<(), Error> {
    if let Some(pos) = stack.iter().position(|n| n == name) {
        let mut chain: Vec<&str> = stack[pos..].iter().map(Name::as_str).collect();
        chain.push(name.as_str());
        return Err(Error::new(
            Failure::Refused,
            "place.circle",
            format!("group circle: {}", chain.join(" -> ")),
            "remove the circular group membership",
        ));
    }
    stack.push(name.clone());
    if let Some(g) = grp_map.get(name) {
        for m in &g.members {
            if grp_map.contains_key(m) {
                expand_group(m, grp_map, stack, seen_objs, out)?;
            } else if seen_objs.insert(m.clone()) {
                out.push(m.clone());
            }
        }
    }
    stack.pop();
    Ok(())
}

/// Does what an object stands on, directly or further down, belong to the group? Then it is lifted
/// along and must not be lifted again.
fn stands_inside(
    name: &Name,
    members: &[Name],
    obj_map: &BTreeMap<Name, &LayoutObject>,
    group_members: &BTreeMap<Name, Vec<Name>>,
) -> bool {
    let mut stack = vec![name];
    let mut seen = BTreeSet::new();
    while let Some(at) = stack.pop() {
        let Some(on) = obj_map.get(at).and_then(|o| o.on.as_ref()) else {
            continue;
        };
        let below = group_members.get(on).map_or(std::slice::from_ref(on), Vec::as_slice);
        for thing in below.iter().filter(|thing| seen.insert(*thing)) {
            if members.contains(thing) {
                return true;
            }
            stack.push(thing);
        }
    }
    false
}

/// Computes inherited scales and lifts for every object across all enclosing groups.
pub(crate) fn inherit_group_props(
    obj_map: &BTreeMap<Name, &LayoutObject>,
    grp_map: &BTreeMap<Name, &LayoutGroup>,
    group_members: &BTreeMap<Name, Vec<Name>>,
) -> GroupInheritance {
    let mut inherited_scales: BTreeMap<Name, Vec<(Name, f32)>> =
        obj_map.keys().map(|n| (n.clone(), Vec::new())).collect();
    let mut inherited_lifts: BTreeMap<Name, f64> = BTreeMap::new();

    for (gname, members) in group_members {
        let g = grp_map[gname];
        if g.scale.is_none() && g.lift.is_none() {
            continue;
        }
        for oname in members {
            if let Some(sc) = g.scale
                && let Some(list) = inherited_scales.get_mut(oname)
            {
                list.push((gname.clone(), sc));
            }
            if let Some(l) = g.lift
                && l != 0.0
                && !stands_inside(oname, members, obj_map, group_members)
            {
                *inherited_lifts.entry(oname.clone()).or_insert(0.0) += l;
            }
        }
    }

    let scales: BTreeMap<Name, f32> = inherited_scales
        .iter()
        .map(|(n, list)| (n.clone(), list.first().map(|(_, s)| *s).unwrap_or(1.0)))
        .collect();
    (inherited_scales, scales, inherited_lifts)
}

/// Solves X-shifts for all groups carrying `centre_x` by shifting each group's X-roots until
/// convergence (order-independent, detects `centre_x` cycles).
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_centre_x(
    obj_map: &BTreeMap<Name, &LayoutObject>,
    grp_map: &BTreeMap<Name, &LayoutGroup>,
    group_members: &BTreeMap<Name, Vec<Name>>,
    sizes: &BTreeMap<Name, [f64; 3]>,
    inherited_lifts: &BTreeMap<Name, f64>,
    screen_placed: &BTreeSet<Name>,
    surfaces: Option<&dyn SurfaceSampler>,
    centres: &mut BTreeMap<Name, [f64; 3]>,
) -> Result<BTreeMap<Name, f64>, Error> {
    let mut x_shifts: BTreeMap<Name, f64> = BTreeMap::new();
    let centre_groups: Vec<Name> = grp_map
        .iter()
        .filter_map(|(n, g)| g.centre_x.as_ref().map(|_| n.clone()))
        .collect();

    for gname in &centre_groups {
        let target = grp_map[gname].centre_x.as_ref().unwrap();
        for m in &group_members[gname] {
            if screen_placed.contains(m) {
                return Err(Error::new(
                    Failure::Refused,
                    "place.circle",
                    format!(
                        "group \"{gname}\" has centre_x and contains screen-placed object \"{m}\""
                    ),
                    format!("give \"{m}\" a place in the scene or take it out of \"{gname}\""),
                ));
            }
        }
        if is_screen_entity(target, screen_placed, group_members) {
            return Err(Error::new(
                Failure::Refused,
                "place.circle",
                format!("group \"{gname}\" uses centre_x on screen-placed \"{target}\""),
                format!("give \"{target}\" a place in the scene"),
            ));
        }
    }

    if centre_groups.is_empty() {
        return Ok(x_shifts);
    }

    let max_passes = centre_groups.len() + 2;
    let mut converged = false;
    for _ in 0..max_passes {
        let mut max_dx = 0.0_f64;
        for gname in &centre_groups {
            let target = grp_map[gname].centre_x.as_ref().unwrap();
            let (g_lo, g_hi) = entity_bounds_phase1(
                gname,
                obj_map,
                group_members,
                sizes,
                &x_shifts,
                inherited_lifts,
                centres,
                screen_placed,
                surfaces,
            )?;
            let (t_lo, t_hi) = entity_bounds_phase1(
                target,
                obj_map,
                group_members,
                sizes,
                &x_shifts,
                inherited_lifts,
                centres,
                screen_placed,
                surfaces,
            )?;
            let dx = 0.5 * ((t_lo[0] + t_hi[0]) - (g_lo[0] + g_hi[0]));
            if dx.abs() > 1e-9 {
                max_dx = max_dx.max(dx.abs());
                let member_set: BTreeSet<&Name> = group_members[gname].iter().collect();
                let x_roots =
                    find_group_x_roots(&group_members[gname], &member_set, obj_map, group_members);
                for root in x_roots {
                    *x_shifts.entry(root).or_insert(0.0) += dx;
                }
            }
        }
        if max_dx <= 1e-9 {
            converged = true;
            break;
        }
        centres.clear();
    }

    if !converged {
        let names: Vec<&str> = centre_groups.iter().map(Name::as_str).collect();
        return Err(Error::new(
            Failure::Refused,
            "place.circle",
            format!("centre_x circle among groups: {}", names.join(", ")),
            "break the circular centre_x reference between groups",
        ));
    }

    Ok(x_shifts)
}

/// Finds members of a group whose X coordinate does not depend on another member of the group.
fn find_group_x_roots(
    members: &[Name],
    member_set: &BTreeSet<&Name>,
    obj_map: &BTreeMap<Name, &LayoutObject>,
    group_members: &BTreeMap<Name, Vec<Name>>,
) -> Vec<Name> {
    let mut roots = Vec::new();
    for m in members {
        let o = obj_map[m];
        let x_dep = x_dependency_of(o);
        let depends_inside = match x_dep {
            None => false,
            Some(ref dep) => {
                if let Some(sub) = group_members.get(dep) {
                    sub.iter().any(|s| member_set.contains(s))
                } else {
                    member_set.contains(dep)
                }
            }
        };
        if !depends_inside {
            roots.push(m.clone());
        }
    }
    if roots.is_empty()
        && let Some(first) = members.first()
    {
        roots.push(first.clone());
    }
    roots
}

/// Returns the entity name that determines `o`'s X coordinate (explicitly or via fallback).
fn x_dependency_of(o: &LayoutObject) -> Option<Name> {
    if o.at.is_some() || o.screen.is_some() {
        return None;
    }
    if let Some(ref t) = o.left_of {
        return Some(t.clone());
    }
    if let Some(ref t) = o.right_of {
        return Some(t.clone());
    }
    if let Some(ref inside) = o.inside
        && (inside.left.is_some() || inside.right.is_some())
    {
        return o.on.clone();
    }
    if let Some(ref align) = o.align {
        if let Some(ref t) = align.x {
            return Some(t.clone());
        }
        if let Some(ref t) = align.left {
            return Some(t.clone());
        }
        if let Some(ref t) = align.right {
            return Some(t.clone());
        }
    }
    if let Some(ref t) = o.front_of {
        return Some(t.clone());
    }
    if let Some(ref t) = o.behind {
        return Some(t.clone());
    }
    o.on.clone()
}
