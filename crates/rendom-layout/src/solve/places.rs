//! Phase 1b & 1c: validating per-object placement relations (one source per direction) and
//! solving all scene-placed objects via memoized topological recursion.

use super::{unknown_name_error, world_half_extents};
use crate::spec::{LayoutGroup, LayoutObject};
use crate::surface::{SurfaceSampler, resolve_entity_surface_z};
use rendom_core::{Error, Failure, Name};
use std::collections::{BTreeMap, BTreeSet};

type LayoutMeta = (
    BTreeMap<Name, Name>,
    BTreeMap<Name, f64>,
    BTreeMap<Name, Vec<Name>>,
    BTreeMap<Name, String>,
    BTreeMap<Name, Name>,
);

/// Validates placement sources and numeric finiteness for one object.
pub(crate) fn validate_object_relations(
    name: &Name,
    o: &LayoutObject,
    all_names: &BTreeSet<Name>,
    known_strs: &[&str],
    errors: &mut Vec<Error>,
) {
    let mut x_src: Vec<String> = Vec::new();
    let mut y_src: Vec<String> = Vec::new();
    let mut z_src: Vec<String> = Vec::new();

    if let Some(ref at) = o.at {
        if at.len() != 2 && at.len() != 3 {
            errors.push(Error::new(
                Failure::Refused,
                "place.invalid",
                format!("{name}: at must have 2 or 3 numbers, got {}", at.len()),
                "write \"at\": [x, y] or [x, y, z]",
            ));
        } else if at.iter().any(|v| !v.is_finite()) {
            errors.push(Error::new(
                Failure::Refused,
                "place.invalid",
                format!("{name}: at contains a non-finite number"),
                "give finite metres for at",
            ));
        } else {
            x_src.push("at".to_owned());
            y_src.push("at".to_owned());
            if at.len() == 3 {
                z_src.push("at".to_owned());
            }
        }
    }

    let check_ref = |target: &Name, errors: &mut Vec<Error>| {
        if !all_names.contains(target) {
            errors.push(unknown_name_error(
                "object or group",
                target.as_str(),
                known_strs.iter().copied(),
            ));
        }
    };

    if let Some(ref target) = o.on {
        check_ref(target, errors);
        z_src.push("on".to_owned());
    }
    if let Some(ref target) = o.left_of {
        check_ref(target, errors);
        x_src.push("left_of".to_owned());
    }
    if let Some(ref target) = o.right_of {
        check_ref(target, errors);
        x_src.push("right_of".to_owned());
    }
    if let Some(ref target) = o.front_of {
        check_ref(target, errors);
        y_src.push("front_of".to_owned());
    }
    if let Some(ref target) = o.behind {
        check_ref(target, errors);
        y_src.push("behind".to_owned());
    }
    if let Some(l) = o.lift
        && !l.is_finite()
    {
        errors.push(Error::new(
            Failure::Refused,
            "place.invalid",
            format!("{name}: lift is not finite"),
            format!("give a finite number in metres for {name}.lift"),
        ));
    }
    if let Some(s) = o.sink
        && (!s.is_finite() || s < 0.0)
    {
        errors.push(Error::new(
            Failure::Refused,
            "place.invalid",
            format!("{name}: sink must be a finite number >= 0"),
            format!("give non-negative metres for {name}.sink, or use lift to raise it"),
        ));
    }
    if let Some(g) = o.gap
        && !g.is_finite()
    {
        errors.push(Error::new(
            Failure::Refused,
            "place.invalid",
            format!("{name}: gap is not finite"),
            format!("give a finite number in metres for {name}.gap"),
        ));
    }
    if let Some(aside) = o.aside
        && aside.iter().any(|v| !v.is_finite())
    {
        errors.push(Error::new(
            Failure::Refused,
            "place.invalid",
            format!("{name}: aside is not finite"),
            format!("give two finite numbers in metres for {name}.aside"),
        ));
    }
    for (angle_name, value) in [("yaw", o.yaw), ("pitch", o.pitch), ("roll", o.roll)] {
        if !value.is_finite() {
            errors.push(Error::new(
                Failure::Refused,
                "place.invalid",
                format!("{name}: {angle_name} is not finite"),
                format!("give a finite angle in degrees for {name}.{angle_name}"),
            ));
        }
    }
    if let Some(ref inside) = o.inside {
        if o.on.is_none() {
            errors.push(Error::new(
                Failure::Refused,
                "place.missing",
                format!("{name}: inside needs \"on\" to know which edge to measure from"),
                format!("add \"on\": \"<surface>\" to {name}"),
            ));
        }
        for (edge, v) in [
            ("left", inside.left),
            ("right", inside.right),
            ("front", inside.front),
            ("back", inside.back),
        ] {
            if let Some(val) = v
                && !val.is_finite()
            {
                errors.push(Error::new(
                    Failure::Refused,
                    "place.invalid",
                    format!("{name}: inside.{edge} is not finite"),
                    format!("give a finite number in metres for {name}.inside.{edge}"),
                ));
            }
        }
        if inside.left.is_some() {
            x_src.push("inside.left".to_owned());
        }
        if inside.right.is_some() {
            x_src.push("inside.right".to_owned());
        }
        if inside.front.is_some() {
            y_src.push("inside.front".to_owned());
        }
        if inside.back.is_some() {
            y_src.push("inside.back".to_owned());
        }
    }
    if let Some(ref align) = o.align {
        for (edge, target, is_x) in [
            ("x", &align.x, true),
            ("left", &align.left, true),
            ("right", &align.right, true),
            ("y", &align.y, false),
            ("front", &align.front, false),
            ("back", &align.back, false),
        ] {
            if let Some(t) = target {
                check_ref(t, errors);
                if is_x {
                    x_src.push(format!("align.{edge}"));
                } else {
                    y_src.push(format!("align.{edge}"));
                }
            }
        }
    }
    if o.screen.is_some() {
        x_src.push("screen.x".to_owned());
    }
    for target in &o.into {
        check_ref(target, errors);
    }

    for (axis, sources) in [("x", &x_src), ("y", &y_src), ("z", &z_src)] {
        if sources.len() > 1 {
            errors.push(Error::new(
                Failure::Refused,
                "place.twice",
                format!(
                    "{name}: {axis} is fixed by {}; remove one",
                    sources.join(" and ")
                ),
                format!("remove one of {} on {name}", sources.join(", ")),
            ));
        }
    }

    if z_src.is_empty() {
        errors.push(Error::new(
            Failure::Refused,
            "place.missing",
            format!("{name}: z has no source; give \"on\" or \"at\" with three numbers"),
            format!("add \"on\": \"<surface>\" or \"at\": [x, y, z] to {name}"),
        ));
    }

    let has_fallback = o.on.is_some()
        || o.left_of.is_some()
        || o.right_of.is_some()
        || o.front_of.is_some()
        || o.behind.is_some();
    if x_src.is_empty() && !has_fallback {
        errors.push(Error::new(
            Failure::Refused,
            "place.missing",
            format!("{name}: x has no source"),
            format!("add at, left_of, right_of, align, inside or on to {name}"),
        ));
    }
    if y_src.is_empty() && !has_fallback {
        errors.push(Error::new(
            Failure::Refused,
            "place.missing",
            format!("{name}: y has no source"),
            format!("add at, front_of, behind, align, inside or on to {name}"),
        ));
    }
}

/// Collects relation metadata (`stands_on`, `into`, `hangs`, `group_centres`) and records cause
/// edges for `diff_layouts`.
pub(crate) fn collect_layout_metadata(
    obj_map: &BTreeMap<Name, &LayoutObject>,
    grp_map: &BTreeMap<Name, &LayoutGroup>,
    causes: &mut BTreeMap<Name, Vec<(Name, String)>>,
) -> LayoutMeta {
    let mut stands_on = BTreeMap::new();
    let mut sink = BTreeMap::new();
    let mut into = BTreeMap::new();
    let mut hangs = BTreeMap::new();
    let mut group_centres = BTreeMap::new();

    for (gname, g) in grp_map {
        if let Some(ref cx) = g.centre_x {
            group_centres.insert(gname.clone(), cx.clone());
        }
    }
    for (oname, o) in obj_map {
        let c = causes.entry(oname.clone()).or_default();
        if let Some(ref target) = o.on {
            stands_on.insert(oname.clone(), target.clone());
            c.push((target.clone(), format!("on {target}")));
        }
        if let Some(s) = o.sink
            && s > 0.0
        {
            sink.insert(oname.clone(), s);
        }
        if let Some(ref target) = o.left_of {
            c.push((target.clone(), format!("left_of {target}")));
        }
        if let Some(ref target) = o.right_of {
            c.push((target.clone(), format!("right_of {target}")));
        }
        if let Some(ref target) = o.front_of {
            c.push((target.clone(), format!("front_of {target}")));
        }
        if let Some(ref target) = o.behind {
            c.push((target.clone(), format!("behind {target}")));
        }
        if let Some(ref align) = o.align {
            for (k, v) in [
                ("x", &align.x),
                ("y", &align.y),
                ("left", &align.left),
                ("right", &align.right),
                ("front", &align.front),
                ("back", &align.back),
            ] {
                if let Some(target) = v {
                    c.push((target.clone(), format!("align.{k} {target}")));
                }
            }
        }
        if !o.into.is_empty() {
            into.insert(oname.clone(), o.into.clone());
        }
        if let Some(ref h) = o.hangs {
            hangs.insert(oname.clone(), h.clone());
        }
    }
    (stands_on, sink, into, hangs, group_centres)
}

/// All entity names referenced by an object's placement relations.
pub(crate) fn object_place_refs(o: &LayoutObject) -> Vec<Name> {
    let mut out = Vec::new();
    for t in [&o.on, &o.left_of, &o.right_of, &o.front_of, &o.behind]
        .into_iter()
        .flatten()
    {
        out.push(t.clone());
    }
    if let Some(ref align) = o.align {
        for t in [
            &align.x,
            &align.y,
            &align.left,
            &align.right,
            &align.front,
            &align.back,
        ]
        .into_iter()
        .flatten()
        {
            out.push(t.clone());
        }
    }
    out
}

/// Computes world AABB `(lo, hi)` of an object or group in Phase 1.
#[allow(clippy::too_many_arguments)]
pub(crate) fn entity_bounds_phase1(
    name: &Name,
    obj_map: &BTreeMap<Name, &LayoutObject>,
    group_members: &BTreeMap<Name, Vec<Name>>,
    sizes: &BTreeMap<Name, [f64; 3]>,
    x_shifts: &BTreeMap<Name, f64>,
    inherited_lifts: &BTreeMap<Name, f64>,
    centres: &mut BTreeMap<Name, [f64; 3]>,
    screen_placed: &BTreeSet<Name>,
    surfaces: Option<&dyn SurfaceSampler>,
) -> Result<([f64; 3], [f64; 3]), Error> {
    let mut stack = Vec::new();
    entity_bounds_phase1_inner(
        name,
        obj_map,
        group_members,
        sizes,
        x_shifts,
        inherited_lifts,
        screen_placed,
        surfaces,
        &mut stack,
        centres,
    )
}

#[allow(clippy::too_many_arguments)]
fn entity_bounds_phase1_inner(
    name: &Name,
    obj_map: &BTreeMap<Name, &LayoutObject>,
    group_members: &BTreeMap<Name, Vec<Name>>,
    sizes: &BTreeMap<Name, [f64; 3]>,
    x_shifts: &BTreeMap<Name, f64>,
    inherited_lifts: &BTreeMap<Name, f64>,
    screen_placed: &BTreeSet<Name>,
    surfaces: Option<&dyn SurfaceSampler>,
    stack: &mut Vec<Name>,
    centres: &mut BTreeMap<Name, [f64; 3]>,
) -> Result<([f64; 3], [f64; 3]), Error> {
    if let Some(members) = group_members.get(name) {
        if members.is_empty() {
            return Err(Error::new(
                Failure::Refused,
                "place.missing",
                format!("group \"{name}\" has no members"),
                format!("add at least one object to group \"{name}\""),
            ));
        }
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for m in members {
            let c = solve_object_phase1(
                m,
                obj_map,
                group_members,
                sizes,
                x_shifts,
                inherited_lifts,
                screen_placed,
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
        let c = solve_object_phase1(
            name,
            obj_map,
            group_members,
            sizes,
            x_shifts,
            inherited_lifts,
            screen_placed,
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

/// Solves one scene-placed object in Phase 1 (before cameras and `screen` objects).
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_object_phase1(
    name: &Name,
    obj_map: &BTreeMap<Name, &LayoutObject>,
    group_members: &BTreeMap<Name, Vec<Name>>,
    sizes: &BTreeMap<Name, [f64; 3]>,
    x_shifts: &BTreeMap<Name, f64>,
    inherited_lifts: &BTreeMap<Name, f64>,
    screen_placed: &BTreeSet<Name>,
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
    let he = world_half_extents(sizes[name], o.yaw, o.pitch, o.roll);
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
            entity_bounds_phase1_inner(
                $target,
                obj_map,
                group_members,
                sizes,
                x_shifts,
                inherited_lifts,
                screen_placed,
                surfaces,
                stack,
                centres,
            )?
        };
    }

    if let Some(ref target) = o.on {
        let (_, thi) = bounds_of!(target);
        on_hi_z = Some(thi[2]);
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

    for axis in 0..2 {
        if c[axis].is_nan()
            && let Some(r) = fallback_neighbour.as_ref().or(fallback_on.as_ref())
        {
            let (tlo, thi) = bounds_of!(r);
            c[axis] = 0.5 * (tlo[axis] + thi[axis]);
        }
    }

    if let Some([x, y]) = o.aside {
        c[0] += x;
        c[1] += y;
    }
    if let Some(&dx) = x_shifts.get(name) {
        c[0] += dx;
    }

    if let Some(ref target) = o.on {
        let base_z = resolve_entity_surface_z(
            target,
            obj_map,
            group_members,
            sizes,
            centres,
            surfaces,
            c[0],
            c[1],
            on_hi_z.expect("on target resolved above"),
        );
        let lift = o.lift.unwrap_or(0.0) + inherited_lifts.get(name).copied().unwrap_or(0.0);
        let sink = o.sink.unwrap_or(0.0);
        c[2] = base_z + he[2] + lift - sink;
    }

    stack.pop();
    centres.insert(name.clone(), c);
    Ok(c)
}
