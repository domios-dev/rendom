//! Deterministic relation solver (`docs/AGENT_WORKFLOW.md`, sections 3 and 4).
//!
//! Order of solving ("Who gives way", section 4):
//! 1. Sizes (including cross-object references) and scene-placed objects, plus group `centre_x`.
//! 2. Camera wishes on those objects.
//! 3. Objects placed by `screen` (and anything depending on them), from the finished camera at one time.
//!
//! Pure calculation: never searches, and gives identical places regardless of input object order.

use crate::camera::{CameraSolveReport, solve_camera_intent, solve_screen_x};
use crate::spec::{
    CameraSpec, LayoutGroup, LayoutObject, LayoutScene, ParsedCamera, ShotCamera, SizeValue,
};
use rendom_core::math::{Vec3, turn_around};
use rendom_core::{Camera, Error, Failure, Name, Strikes, Tick, When};
use rendom_scene::{CameraKey, Ease, Group, Look, Object, SCHEMA, Scene, Shot, WorldBox};
use std::collections::{BTreeMap, BTreeSet};

/// A solved scene together with layout metadata needed by `check`, `probe`, `diff` and `show`.
#[derive(Debug, Clone, PartialEq)]
pub struct SolvedLayout {
    /// The plain `rendom_scene::Scene`, ready for `state_at` and rendering.
    pub scene: Scene,
    /// Inherited scale factor per object (default 1.0 when not in any scaled group).
    pub scales: BTreeMap<Name, f32>,
    /// All scale factors inherited by each object (used to detect `size.scale_twice`).
    pub inherited_scales: BTreeMap<Name, Vec<(Name, f32)>>,
    /// The object/group each object declared it stands `on`, if any.
    pub stands_on: BTreeMap<Name, Name>,
    /// Objects/groups each object is intentionally allowed to overlap (`into`).
    pub into: BTreeMap<Name, Vec<Name>>,
    /// Optional `hangs` reason per object.
    pub hangs: BTreeMap<Name, String>,
    /// Names of objects placed by `screen` (or depending on a screen-placed object).
    pub screen_placed: BTreeSet<Name>,
    /// Camera solve reports per shot (one per camera key).
    pub camera_reports: BTreeMap<Name, Vec<CameraSolveReport>>,
    /// Subjects referenced in camera `want` clauses across all shots.
    pub wanted_subjects: Vec<Name>,
    /// Expanded member object names for every group (including nested groups).
    pub group_members: BTreeMap<Name, Vec<Name>>,
    /// Dependency edges: `object -> list of (source_name, relation_label)` explaining what drives it.
    pub causes: BTreeMap<Name, Vec<(Name, String)>>,
    /// Groups that have `centre_x` applied: `group_name -> target_name`.
    pub group_centres: BTreeMap<Name, Name>,
    /// Raw missing/invalid size/class issues collected for `check` if requested.
    pub authored_missing_size: BTreeSet<Name>,
}

/// Finds the closest known names to `needle` for actionable `scene.unknown_name` messages.
pub fn nearest_names<'a>(needle: &str, known: impl IntoIterator<Item = &'a str>, max: usize) -> Vec<String> {
    let mut ranked: Vec<(usize, &str)> = known
        .into_iter()
        .map(|k| (edit_distance(needle, k), k))
        .collect();
    ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
    ranked.into_iter().take(max).map(|(_, s)| s.to_owned()).collect()
}

fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

fn unknown_name_error<'a>(
    what: &str,
    name: &str,
    known: impl IntoIterator<Item = &'a str>,
) -> Error {
    let near = nearest_names(name, known, 5);
    Error::new(
        Failure::NotFound,
        "scene.unknown_name",
        format!("no {what} \"{name}\"; nearest: {}", near.join(", ")),
        "rendom scene show",
    )
}

/// Half-extents of a Z-rotated box along world X, Y, Z.
fn world_half_extents(size: [f64; 3], yaw_deg: f32) -> [f64; 3] {
    let r = f64::from(yaw_deg).to_radians();
    let c = r.cos().abs();
    let s = r.sin().abs();
    [
        0.5 * (size[0] * c + size[1] * s),
        0.5 * (size[0] * s + size[1] * c),
        0.5 * size[2],
    ]
}

/// Parses a size reference string such as `"lawn"`, `"lawn+0.3"`, `"hall-1"`.
fn parse_size_ref(text: &str) -> Result<(&str, f64), String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("empty size reference".to_owned());
    }
    // Find '+' or '-' separating object name and offset.
    if let Some(pos) = trimmed.find(['+', '-']) {
        let name = trimmed[..pos].trim();
        let rest: String = trimmed[pos..].chars().filter(|c| !c.is_whitespace()).collect();
        let offset = rest
            .parse::<f64>()
            .map_err(|_| format!("invalid offset in \"{text}\""))?;
        if !offset.is_finite() || name.is_empty() {
            return Err(format!("invalid size reference \"{text}\""));
        }
        Ok((name, offset))
    } else {
        Ok((trimmed, 0.0))
    }
}

/// Scales the written sizes of an object or all objects in a group once by `factor`, matching
/// `rendom scene scale <name> <factor>`. Plain numeric components are multiplied; size references
/// (like `"lawn+0.3"`) keep referring to their target object unless the offset is on a scaled
/// object (offsets are left alone unless numeric).
pub fn scale_written(scene: &mut LayoutScene, name: &str, factor: f64) -> Result<(), Error> {
    if !factor.is_finite() || factor <= 0.0 {
        return Err(Error::new(
            Failure::Refused,
            "size.invalid_value",
            format!("scale factor {factor} must be finite and above zero"),
            "give a positive scale factor such as 4/3 or 1.5",
        ));
    }
    let groups: BTreeMap<&str, &LayoutGroup> = scene
        .groups
        .iter()
        .map(|g| (g.name.as_str(), g))
        .collect();
    let mut targets = BTreeSet::new();
    if groups.contains_key(name) {
        let mut stack = vec![name];
        let mut visited = BTreeSet::new();
        while let Some(gname) = stack.pop() {
            if !visited.insert(gname) {
                continue;
            }
            if let Some(g) = groups.get(gname) {
                for m in &g.members {
                    if groups.contains_key(m.as_str()) {
                        stack.push(m.as_str());
                    } else {
                        targets.insert(m.as_str().to_owned());
                    }
                }
            }
        }
    } else if scene.objects.iter().any(|o| o.name.as_str() == name) {
        targets.insert(name.to_owned());
    } else {
        let all: Vec<&str> = scene
            .objects
            .iter()
            .map(|o| o.name.as_str())
            .chain(scene.groups.iter().map(|g| g.name.as_str()))
            .collect();
        return Err(unknown_name_error("object or group", name, all));
    }

    for obj in &mut scene.objects {
        if targets.contains(obj.name.as_str())
            && let Some(ref mut sz) = obj.size
        {
            for val in sz.iter_mut() {
                if let SizeValue::Number(n) = val {
                    *n *= factor;
                }
            }
        }
    }
    Ok(())
}

/// Solves all relations, group `centre_x`, camera wishes, and `screen` placements.
///
/// The result is deterministic and independent of the order of objects in `scene.objects`.
pub fn solve(layout: &LayoutScene, strikes: &Strikes) -> Result<SolvedLayout, Error> {
    let mut errors: Vec<Error> = Vec::new();

    if layout.schema != SCHEMA {
        errors.push(Error::new(
            Failure::Refused,
            "scene.schema",
            format!("schema \"{}\" is not \"{SCHEMA}\"", layout.schema),
            "write \"schema\": \"rendom.scene/1\"",
        ));
    }
    if layout.frame.contains(&0) {
        errors.push(Error::new(
            Failure::Refused,
            "scene.frame",
            format!("{:?} is not a picture", layout.frame),
            "write width and height above zero: [1080, 1920]",
        ));
    }

    // Index objects and groups in deterministic BTreeMaps (order-independent!).
    let mut obj_map: BTreeMap<Name, &LayoutObject> = BTreeMap::new();
    let mut grp_map: BTreeMap<Name, &LayoutGroup> = BTreeMap::new();
    let mut all_names: BTreeSet<Name> = BTreeSet::new();

    for o in &layout.objects {
        if !all_names.insert(o.name.clone()) {
            errors.push(Error::new(
                Failure::Refused,
                "scene.duplicate_name",
                format!("\"{}\" is used twice", o.name),
                "give each object and group its own name",
            ));
        } else {
            obj_map.insert(o.name.clone(), o);
        }
    }
    for g in &layout.groups {
        if !all_names.insert(g.name.clone()) {
            errors.push(Error::new(
                Failure::Refused,
                "scene.duplicate_name",
                format!("\"{}\" is used twice", g.name),
                "give each object and group its own name",
            ));
        } else {
            grp_map.insert(g.name.clone(), g);
        }
    }

    let known_strs: Vec<&str> = all_names.iter().map(Name::as_str).collect();

    // Validate group members and detect group membership cycles.
    for g in &layout.groups {
        for m in &g.members {
            if !all_names.contains(m) {
                errors.push(unknown_name_error("object or group", m.as_str(), known_strs.iter().copied()));
            }
        }
        if let Some(ref cx) = g.centre_x
            && !all_names.contains(cx)
        {
            errors.push(unknown_name_error("object or group", cx.as_str(), known_strs.iter().copied()));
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

    if let Some(err) = Error::all(errors) {
        return Err(err);
    }

    // Expand group members recursively, checking for group cycles.
    let mut group_members: BTreeMap<Name, Vec<Name>> = BTreeMap::new();
    for gname in grp_map.keys() {
        let mut flat = Vec::new();
        let mut seen_objs = BTreeSet::new();
        let mut stack = Vec::new();
        expand_group(gname, &grp_map, &mut stack, &mut seen_objs, &mut flat)?;
        group_members.insert(gname.clone(), flat);
    }

    // Compute inherited scales and lifts per object (supports nested groups).
    let mut inherited_scales: BTreeMap<Name, Vec<(Name, f32)>> = BTreeMap::new();
    let mut inherited_lifts: BTreeMap<Name, f64> = BTreeMap::new();
    for oname in obj_map.keys() {
        let mut found = Vec::new();
        let mut extra_lift = 0.0_f64;
        for (gname, members) in &group_members {
            if members.contains(oname) {
                if let Some(sc) = grp_map[gname].scale {
                    found.push((gname.clone(), sc));
                }
                if let Some(l) = grp_map[gname].lift {
                    extra_lift += l;
                }
            }
        }
        inherited_scales.insert(oname.clone(), found);
        if extra_lift != 0.0 {
            inherited_lifts.insert(oname.clone(), extra_lift);
        }
    }
    let scales: BTreeMap<Name, f32> = inherited_scales
        .iter()
        .map(|(n, list)| (n.clone(), list.first().map(|(_, s)| *s).unwrap_or(1.0)))
        .collect();

    // 1. Resolve sizes (order-independent, with cycle detection, no groups allowed).
    let mut sizes: BTreeMap<Name, [f64; 3]> = BTreeMap::new();
    let mut size_causes: BTreeMap<Name, Vec<(Name, String)>> = BTreeMap::new();
    let mut authored_missing_size: BTreeSet<Name> = BTreeSet::new();
    let mut size_errors: Vec<Error> = Vec::new();

    for oname in obj_map.keys() {
        if sizes.contains_key(oname) {
            continue;
        }
        let mut stack = Vec::new();
        match resolve_size(
            oname,
            &obj_map,
            &grp_map,
            &known_strs,
            &mut stack,
            &mut sizes,
            &mut size_causes,
            &mut authored_missing_size,
        ) {
            Ok(_) => {}
            Err(e) => size_errors.push(e),
        }
    }
    if let Some(err) = Error::all(size_errors) {
        return Err(err);
    }

    // 2. Validate per-object placement sources (one source per axis; known references).
    let mut place_errors: Vec<Error> = Vec::new();
    for (oname, o) in &obj_map {
        validate_object_relations(oname, o, &all_names, &known_strs, &mut place_errors);
    }
    if let Some(err) = Error::all(place_errors) {
        return Err(err);
    }

    // Identify objects directly or transitively depending on `screen`.
    let screen_placed = find_screen_dependent(&obj_map, &grp_map, &group_members)?;

    // Build dependency cause map for every object.
    let mut causes = size_causes;
    let mut stands_on = BTreeMap::new();
    let mut into = BTreeMap::new();
    let mut hangs = BTreeMap::new();
    let mut group_centres = BTreeMap::new();
    for (gname, g) in &grp_map {
        if let Some(ref cx) = g.centre_x {
            group_centres.insert(gname.clone(), cx.clone());
        }
    }
    for (oname, o) in &obj_map {
        let c = causes.entry(oname.clone()).or_default();
        if let Some(ref target) = o.on {
            stands_on.insert(oname.clone(), target.clone());
            c.push((target.clone(), format!("on {target}")));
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

    // 3. Phase 1: Solve scene-placed objects, applying group `centre_x` shifts.
    // To stay order-independent, we iterate groups with `centre_x` in topological order
    // (respecting dependencies between groups if any, deterministic by name).
    let mut x_shifts: BTreeMap<Name, f64> = BTreeMap::new();
    let mut centres: BTreeMap<Name, [f64; 3]> = BTreeMap::new();

    let centre_groups: Vec<Name> = grp_map
        .iter()
        .filter_map(|(n, g)| g.centre_x.as_ref().map(|_| n.clone()))
        .collect();

    // First validate screen/cycle constraints on centre_x groups, then iterate to convergence
    // (handles nested or chained centre_x groups in any order, and catches centre_x cycles).
    for gname in &centre_groups {
        let g = grp_map[gname];
        let target = g.centre_x.as_ref().unwrap();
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
        if is_screen_entity(target, &screen_placed, &group_members) {
            return Err(Error::new(
                Failure::Refused,
                "place.circle",
                format!("group \"{gname}\" uses centre_x on screen-placed \"{target}\""),
                format!("give \"{target}\" a place in the scene"),
            ));
        }
    }

    if !centre_groups.is_empty() {
        let max_passes = centre_groups.len() + 2;
        let mut converged = false;
        for _ in 0..max_passes {
            let mut max_dx = 0.0_f64;
            for gname in &centre_groups {
                let target = grp_map[gname].centre_x.as_ref().unwrap();
                let (g_lo, g_hi) = entity_bounds_phase1(
                    gname,
                    &obj_map,
                    &group_members,
                    &sizes,
                    &x_shifts,
                    &inherited_lifts,
                    &mut centres,
                    &screen_placed,
                )?;
                let (t_lo, t_hi) = entity_bounds_phase1(
                    target,
                    &obj_map,
                    &group_members,
                    &sizes,
                    &x_shifts,
                    &inherited_lifts,
                    &mut centres,
                    &screen_placed,
                )?;
                let dx = 0.5 * ((t_lo[0] + t_hi[0]) - (g_lo[0] + g_hi[0]));
                if dx.abs() > 1e-9 {
                    max_dx = max_dx.max(dx.abs());
                    let member_set: BTreeSet<&Name> = group_members[gname].iter().collect();
                    let x_roots =
                        find_group_x_roots(&group_members[gname], &member_set, &obj_map, &group_members);
                    for root in x_roots {
                        *x_shifts.entry(root).or_insert(0.0) += dx;
                    }
                    centres.clear();
                }
            }
            if max_dx <= 1e-9 {
                converged = true;
                break;
            }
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
    }

    // Solve every non-screen object cleanly with final x_shifts.
    for oname in obj_map.keys() {
        if !screen_placed.contains(oname) {
            let mut stack = Vec::new();
            solve_object_phase1(
                oname,
                &obj_map,
                &group_members,
                &sizes,
                &x_shifts,
                &inherited_lifts,
                &screen_placed,
                &mut stack,
                &mut centres,
            )?;
        }
    }

    // 4. Phase 2: Solve cameras for all shots.
    let aspect = layout.aspect();
    let mut solved_shots: Vec<Shot> = Vec::with_capacity(layout.shots.len());
    let mut camera_reports: BTreeMap<Name, Vec<CameraSolveReport>> = BTreeMap::new();
    let mut wanted_subjects: Vec<Name> = Vec::new();

    for shot in &layout.shots {
        let raw_keys: Vec<(When, Ease, CameraSpec)> = match &shot.camera {
            ShotCamera::Single(spec) => vec![(shot.from.clone(), Ease::Line, (**spec).clone())],
            ShotCamera::Keys(keys) => {
                if keys.is_empty() {
                    return Err(Error::new(
                        Failure::Refused,
                        "scene.no_camera",
                        format!("shot \"{}\" has no camera keys", shot.name),
                        "give the shot a camera or at least one camera key",
                    ));
                }
                keys.iter()
                    .map(|k| (k.at.clone(), k.ease.into(), k.spec()))
                    .collect()
            }
        };

        let mut solved_keys = Vec::with_capacity(raw_keys.len());
        let mut reports = Vec::with_capacity(raw_keys.len());

        for (at, ease, spec) in raw_keys {
            // Ensure the time expression resolves against strikes (if not plain seconds).
            let _ = at.resolve(strikes)?;
            match spec.parse()? {
                ParsedCamera::Plain(cam) => {
                    reports.push(CameraSolveReport {
                        pos: cam.pos,
                        target: cam.target,
                        vfov: cam.vfov,
                        wishes: Vec::new(),
                    });
                    solved_keys.push(CameraKey {
                        at,
                        ease,
                        camera: cam,
                    });
                }
                ParsedCamera::Intent(intent) => {
                    if !all_names.contains(&intent.subject) {
                        return Err(unknown_name_error(
                            "object or group",
                            intent.subject.as_str(),
                            known_strs.iter().copied(),
                        ));
                    }
                    // Check for circle: camera wants something placed by screen!
                    if is_screen_entity(&intent.subject, &screen_placed, &group_members) {
                        let offender = first_screen_member(&intent.subject, &screen_placed, &group_members);
                        return Err(Error::new(
                            Failure::Refused,
                            "place.circle",
                            format!(
                                "circle: camera -> {} -> screen -> camera",
                                if offender == intent.subject {
                                    offender.to_string()
                                } else {
                                    format!("{} -> {}", intent.subject, offender)
                                }
                            ),
                            format!(
                                "give {offender} a place in the scene, or take {} out of want",
                                intent.subject
                            ),
                        ));
                    }
                    if !wanted_subjects.contains(&intent.subject) {
                        wanted_subjects.push(intent.subject.clone());
                    }
                    let subject_boxes = world_boxes_for_entity(
                        &intent.subject,
                        &obj_map,
                        &group_members,
                        &centres,
                        &sizes,
                    );
                    let (cam, report) = solve_camera_intent(&intent, &subject_boxes, aspect)?;
                    reports.push(report);
                    solved_keys.push(CameraKey {
                        at,
                        ease,
                        camera: cam,
                    });
                }
            }
        }

        // Validate shot bounds against strikes too.
        let _ = shot.from.resolve(strikes)?;
        let _ = shot.to.resolve(strikes)?;

        camera_reports.insert(shot.name.clone(), reports);
        solved_shots.push(Shot {
            name: shot.name.clone(),
            from: shot.from.clone(),
            to: shot.to.clone(),
            shutter: shot.shutter,
            camera: solved_keys,
        });
    }

    // 5. Phase 3: Solve screen-placed objects (and anything depending on them) from the finished
    // cameras at their declared `screen.at` time.
    for oname in &screen_placed {
        let mut stack = Vec::new();
        solve_object_phase3(
            oname,
            &obj_map,
            &group_members,
            &sizes,
            &x_shifts,
            &inherited_lifts,
            &solved_shots,
            strikes,
            aspect,
            &mut stack,
            &mut centres,
        )?;
    }

    // 6. Assemble plain `rendom_scene::Scene`, synthesizing default looks where needed
    // (per docs/ARCHITECTURE.md section 10 AE-24).
    let default_look_name = Name::new("default").expect("valid literal name");
    let mut looks = layout.looks.clone();
    let mut plain_objects = Vec::with_capacity(layout.objects.len());

    for o in &layout.objects {
        let look_name = o.look.clone().unwrap_or_else(|| default_look_name.clone());
        looks.entry(look_name.clone()).or_insert_with(|| Look {
            kind: Name::new("material.plain").expect("valid literal name"),
            surface: None,
            values: BTreeMap::new(),
        });
        let c = centres[&o.name];
        let s = sizes[&o.name];
        plain_objects.push(Object {
            name: o.name.clone(),
            class: o.class.clone().unwrap_or_default(),
            size: [s[0] as f32, s[1] as f32, s[2] as f32],
            size_reason: o.size_reason.clone(),
            at: [c[0] as f32, c[1] as f32, c[2] as f32],
            yaw: o.yaw,
            look: look_name,
            build: o.build.clone(),
        });
    }

    let plain_groups: Vec<Group> = layout
        .groups
        .iter()
        .map(|g| Group {
            name: g.name.clone(),
            members: g.members.clone(),
            scale: g.scale,
        })
        .collect();

    let scene = Scene {
        schema: layout.schema.clone(),
        name: layout.name.clone(),
        frame: layout.frame,
        seed: layout.seed,
        film: layout.film.clone(),
        objects: plain_objects,
        groups: plain_groups,
        looks,
        tracks: layout.tracks.clone(),
        shots: solved_shots,
    };

    // Run `Scene::check()` to catch any contract-level faults (e.g. id collisions, operator issues),
    // deferring `attribute.no_size` for objects already tracked in `authored_missing_size` so
    // `check_layout` reports `size.missing` together with all other faults.
    let contract_errors: Vec<Error> = scene
        .check()
        .into_iter()
        .filter(|e| !(e.code == "attribute.no_size" && !authored_missing_size.is_empty()))
        .collect();
    if let Some(err) = Error::all(contract_errors) {
        return Err(err);
    }

    Ok(SolvedLayout {
        scene,
        scales,
        inherited_scales,
        stands_on,
        into,
        hangs,
        screen_placed,
        camera_reports,
        wanted_subjects,
        group_members,
        causes,
        group_centres,
        authored_missing_size,
    })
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

#[allow(clippy::too_many_arguments)]
fn resolve_size(
    name: &Name,
    obj_map: &BTreeMap<Name, &LayoutObject>,
    grp_map: &BTreeMap<Name, &LayoutGroup>,
    known_strs: &[&str],
    stack: &mut Vec<Name>,
    resolved: &mut BTreeMap<Name, [f64; 3]>,
    causes: &mut BTreeMap<Name, Vec<(Name, String)>>,
    authored_missing_size: &mut BTreeSet<Name>,
) -> Result<[f64; 3], Error> {
    if let Some(&s) = resolved.get(name) {
        return Ok(s);
    }
    if let Some(pos) = stack.iter().position(|n| n == name) {
        let mut chain: Vec<&str> = stack[pos..].iter().map(Name::as_str).collect();
        chain.push(name.as_str());
        return Err(Error::new(
            Failure::Refused,
            "place.circle",
            format!("size circle: {}", chain.join(" -> ")),
            "give one of these objects a plain number for its size",
        ));
    }
    let o = obj_map[name];
    let Some(raw) = &o.size else {
        authored_missing_size.insert(name.clone());
        resolved.insert(name.clone(), [0.0, 0.0, 0.0]);
        return Ok([0.0, 0.0, 0.0]);
    };
    if raw.len() != 3 {
        return Err(Error::new(
            Failure::Refused,
            "size.missing",
            format!("{name}: size must have 3 values [x, y, z], got {}", raw.len()),
            format!("write \"size\": [width, depth, height] in metres for {name}"),
        ));
    }
    stack.push(name.clone());
    let mut out = [0.0_f64; 3];
    for (axis, val) in raw.iter().enumerate() {
        match val {
            SizeValue::Number(v) => {
                if !v.is_finite() {
                    stack.pop();
                    return Err(Error::new(
                        Failure::Refused,
                        "size.missing",
                        format!("{name}: size on axis {axis} is not finite"),
                        format!("give finite positive metres for {name}.size"),
                    ));
                }
                if *v <= 0.0 {
                    authored_missing_size.insert(name.clone());
                }
                out[axis] = *v;
            }
            SizeValue::Ref(text) => {
                let (ref_str, offset) = parse_size_ref(text).map_err(|msg| {
                    Error::new(
                        Failure::Refused,
                        "size.invalid_ref",
                        format!("{name}: {msg}"),
                        "write another object name, optionally with + or - metres: \"lawn+0.3\"",
                    )
                })?;
                let ref_name = Name::new(ref_str).map_err(|_| {
                    unknown_name_error("object", ref_str, known_strs.iter().copied())
                })?;
                if grp_map.contains_key(&ref_name) {
                    stack.pop();
                    return Err(Error::new(
                        Failure::Refused,
                        "size.invalid_ref",
                        format!("{name}: size \"{text}\" refers to group \"{ref_name}\"; groups are not allowed in size"),
                        "refer to an object name instead of a group",
                    ));
                }
                if !obj_map.contains_key(&ref_name) {
                    stack.pop();
                    return Err(unknown_name_error(
                        "object",
                        ref_str,
                        known_strs.iter().copied(),
                    ));
                }
                let ref_sz = resolve_size(
                    &ref_name,
                    obj_map,
                    grp_map,
                    known_strs,
                    stack,
                    resolved,
                    causes,
                    authored_missing_size,
                )?;
                out[axis] = ref_sz[axis] + offset;
                causes
                    .entry(name.clone())
                    .or_default()
                    .push((ref_name.clone(), format!("size from {ref_name}")));
            }
        }
    }
    stack.pop();
    resolved.insert(name.clone(), out);
    Ok(out)
}

fn validate_object_relations(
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
    if !o.yaw.is_finite() {
        errors.push(Error::new(
            Failure::Refused,
            "place.invalid",
            format!("{name}: yaw is not finite"),
            format!("give a finite angle in degrees for {name}.yaw"),
        ));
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

/// Returns the set of objects that have `screen` or transitively depend on a `screen` object.
fn find_screen_dependent(
    obj_map: &BTreeMap<Name, &LayoutObject>,
    _grp_map: &BTreeMap<Name, &LayoutGroup>,
    group_members: &BTreeMap<Name, Vec<Name>>,
) -> Result<BTreeSet<Name>, Error> {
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
    Ok(is_screen)
}

fn object_place_refs(o: &LayoutObject) -> Vec<Name> {
    let mut out = Vec::new();
    if let Some(ref t) = o.on {
        out.push(t.clone());
    }
    if let Some(ref t) = o.left_of {
        out.push(t.clone());
    }
    if let Some(ref t) = o.right_of {
        out.push(t.clone());
    }
    if let Some(ref t) = o.front_of {
        out.push(t.clone());
    }
    if let Some(ref t) = o.behind {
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

fn is_screen_entity(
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

fn first_screen_member(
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
    if roots.is_empty() && let Some(first) = members.first() {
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
    // Fallback for X: neighbour (front_of / behind), else `on`.
    if let Some(ref t) = o.front_of {
        return Some(t.clone());
    }
    if let Some(ref t) = o.behind {
        return Some(t.clone());
    }
    o.on.clone()
}

#[allow(clippy::too_many_arguments)]
fn entity_bounds_phase1(
    name: &Name,
    obj_map: &BTreeMap<Name, &LayoutObject>,
    group_members: &BTreeMap<Name, Vec<Name>>,
    sizes: &BTreeMap<Name, [f64; 3]>,
    x_shifts: &BTreeMap<Name, f64>,
    inherited_lifts: &BTreeMap<Name, f64>,
    centres: &mut BTreeMap<Name, [f64; 3]>,
    screen_placed: &BTreeSet<Name>,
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
                stack,
                centres,
            )?;
            let he = world_half_extents(sizes[m], obj_map[m].yaw);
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
            stack,
            centres,
        )?;
        let he = world_half_extents(sizes[name], obj_map[name].yaw);
        Ok((
            [c[0] - he[0], c[1] - he[1], c[2] - he[2]],
            [c[0] + he[0], c[1] + he[1], c[2] + he[2]],
        ))
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_object_phase1(
    name: &Name,
    obj_map: &BTreeMap<Name, &LayoutObject>,
    group_members: &BTreeMap<Name, Vec<Name>>,
    sizes: &BTreeMap<Name, [f64; 3]>,
    x_shifts: &BTreeMap<Name, f64>,
    inherited_lifts: &BTreeMap<Name, f64>,
    screen_placed: &BTreeSet<Name>,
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
    let he = world_half_extents(s, o.yaw);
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

    if let Some(ref target) = o.on {
        let (_, thi) = entity_bounds_phase1_inner(
            target,
            obj_map,
            group_members,
            sizes,
            x_shifts,
            inherited_lifts,
            screen_placed,
            stack,
            centres,
        )?;
        let lift = o.lift.unwrap_or(0.0) + inherited_lifts.get(name).copied().unwrap_or(0.0);
        c[2] = thi[2] + he[2] + lift;
        fallback_on = Some(target.clone());
    }

    let gap = o.gap.unwrap_or(0.0);
    if let Some(ref target) = o.left_of {
        let (tlo, _) = entity_bounds_phase1_inner(
            target,
            obj_map,
            group_members,
            sizes,
            x_shifts,
            inherited_lifts,
            screen_placed,
            stack,
            centres,
        )?;
        c[0] = tlo[0] - gap - he[0];
        fallback_neighbour = Some(target.clone());
    }
    if let Some(ref target) = o.right_of {
        let (_, thi) = entity_bounds_phase1_inner(
            target,
            obj_map,
            group_members,
            sizes,
            x_shifts,
            inherited_lifts,
            screen_placed,
            stack,
            centres,
        )?;
        c[0] = thi[0] + gap + he[0];
        fallback_neighbour = Some(target.clone());
    }
    if let Some(ref target) = o.front_of {
        let (tlo, _) = entity_bounds_phase1_inner(
            target,
            obj_map,
            group_members,
            sizes,
            x_shifts,
            inherited_lifts,
            screen_placed,
            stack,
            centres,
        )?;
        c[1] = tlo[1] - gap - he[1];
        fallback_neighbour = Some(target.clone());
    }
    if let Some(ref target) = o.behind {
        let (_, thi) = entity_bounds_phase1_inner(
            target,
            obj_map,
            group_members,
            sizes,
            x_shifts,
            inherited_lifts,
            screen_placed,
            stack,
            centres,
        )?;
        c[1] = thi[1] + gap + he[1];
        fallback_neighbour = Some(target.clone());
    }

    if let Some(ref inside) = o.inside
        && let Some(ref on_target) = o.on
    {
        let (tlo, thi) = entity_bounds_phase1_inner(
            on_target,
            obj_map,
            group_members,
            sizes,
            x_shifts,
            inherited_lifts,
            screen_placed,
            stack,
            centres,
        )?;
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
                let (tlo, thi) = entity_bounds_phase1_inner(
                    t,
                    obj_map,
                    group_members,
                    sizes,
                    x_shifts,
                    inherited_lifts,
                    screen_placed,
                    stack,
                    centres,
                )?;
                c[axis] = match edge {
                    0 => 0.5 * (tlo[axis] + thi[axis]),
                    -1 => tlo[axis] + he[axis],
                    _ => thi[axis] - he[axis],
                };
            }
        }
    }

    // Fallback for unfixed X or Y: middle of neighbour, else middle of `on`.
    for axis in 0..2 {
        if c[axis].is_nan()
            && let Some(r) = fallback_neighbour.as_ref().or(fallback_on.as_ref())
        {
            let (tlo, thi) = entity_bounds_phase1_inner(
                r,
                obj_map,
                group_members,
                sizes,
                x_shifts,
                inherited_lifts,
                screen_placed,
                stack,
                centres,
            )?;
            c[axis] = 0.5 * (tlo[axis] + thi[axis]);
        }
    }

    if let Some(&dx) = x_shifts.get(name) {
        c[0] += dx;
    }

    stack.pop();
    centres.insert(name.clone(), c);
    Ok(c)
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
                stack,
                centres,
            )?;
            let he = world_half_extents(sizes[m], obj_map[m].yaw);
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
            stack,
            centres,
        )?;
        let he = world_half_extents(sizes[name], obj_map[name].yaw);
        Ok((
            [c[0] - he[0], c[1] - he[1], c[2] - he[2]],
            [c[0] + he[0], c[1] + he[1], c[2] + he[2]],
        ))
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_object_phase3(
    name: &Name,
    obj_map: &BTreeMap<Name, &LayoutObject>,
    group_members: &BTreeMap<Name, Vec<Name>>,
    sizes: &BTreeMap<Name, [f64; 3]>,
    x_shifts: &BTreeMap<Name, f64>,
    inherited_lifts: &BTreeMap<Name, f64>,
    shots: &[Shot],
    strikes: &Strikes,
    aspect: f64,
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
    let he = world_half_extents(s, o.yaw);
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

    if let Some(ref target) = o.on {
        let (_, thi) = entity_bounds_phase3(
            target,
            obj_map,
            group_members,
            sizes,
            x_shifts,
            inherited_lifts,
            shots,
            strikes,
            aspect,
            stack,
            centres,
        )?;
        let lift = o.lift.unwrap_or(0.0) + inherited_lifts.get(name).copied().unwrap_or(0.0);
        c[2] = thi[2] + he[2] + lift;
        fallback_on = Some(target.clone());
    }

    let gap = o.gap.unwrap_or(0.0);
    if let Some(ref target) = o.left_of {
        let (tlo, _) = entity_bounds_phase3(
            target,
            obj_map,
            group_members,
            sizes,
            x_shifts,
            inherited_lifts,
            shots,
            strikes,
            aspect,
            stack,
            centres,
        )?;
        c[0] = tlo[0] - gap - he[0];
        fallback_neighbour = Some(target.clone());
    }
    if let Some(ref target) = o.right_of {
        let (_, thi) = entity_bounds_phase3(
            target,
            obj_map,
            group_members,
            sizes,
            x_shifts,
            inherited_lifts,
            shots,
            strikes,
            aspect,
            stack,
            centres,
        )?;
        c[0] = thi[0] + gap + he[0];
        fallback_neighbour = Some(target.clone());
    }
    if let Some(ref target) = o.front_of {
        let (tlo, _) = entity_bounds_phase3(
            target,
            obj_map,
            group_members,
            sizes,
            x_shifts,
            inherited_lifts,
            shots,
            strikes,
            aspect,
            stack,
            centres,
        )?;
        c[1] = tlo[1] - gap - he[1];
        fallback_neighbour = Some(target.clone());
    }
    if let Some(ref target) = o.behind {
        let (_, thi) = entity_bounds_phase3(
            target,
            obj_map,
            group_members,
            sizes,
            x_shifts,
            inherited_lifts,
            shots,
            strikes,
            aspect,
            stack,
            centres,
        )?;
        c[1] = thi[1] + gap + he[1];
        fallback_neighbour = Some(target.clone());
    }

    if let Some(ref inside) = o.inside
        && let Some(ref on_target) = o.on
    {
        let (tlo, thi) = entity_bounds_phase3(
            on_target,
            obj_map,
            group_members,
            sizes,
            x_shifts,
            inherited_lifts,
            shots,
            strikes,
            aspect,
            stack,
            centres,
        )?;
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
                let (tlo, thi) = entity_bounds_phase3(
                    t,
                    obj_map,
                    group_members,
                    sizes,
                    x_shifts,
                    inherited_lifts,
                    shots,
                    strikes,
                    aspect,
                    stack,
                    centres,
                )?;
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
        let (tlo, thi) = entity_bounds_phase3(
            r,
            obj_map,
            group_members,
            sizes,
            x_shifts,
            inherited_lifts,
            shots,
            strikes,
            aspect,
            stack,
            centres,
        )?;
        c[1] = 0.5 * (tlo[1] + thi[1]);
    }

    if let Some(ref screen) = o.screen {
        let tick = screen.at.resolve(strikes)?;
        let cam = camera_at_tick(shots, strikes, tick)?;
        c[0] = solve_screen_x(name.as_str(), c[1], c[2], s, o.yaw, screen.x, &cam, aspect)?;
    } else if c[0].is_nan()
        && let Some(r) = fallback_neighbour.as_ref().or(fallback_on.as_ref())
    {
        let (tlo, thi) = entity_bounds_phase3(
            r,
            obj_map,
            group_members,
            sizes,
            x_shifts,
            inherited_lifts,
            shots,
            strikes,
            aspect,
            stack,
            centres,
        )?;
        c[0] = 0.5 * (tlo[0] + thi[0]);
    }

    if let Some(&dx) = x_shifts.get(name) {
        c[0] += dx;
    }

    stack.pop();
    centres.insert(name.clone(), c);
    Ok(c)
}

fn world_boxes_for_entity(
    name: &Name,
    obj_map: &BTreeMap<Name, &LayoutObject>,
    group_members: &BTreeMap<Name, Vec<Name>>,
    centres: &BTreeMap<Name, [f64; 3]>,
    sizes: &BTreeMap<Name, [f64; 3]>,
) -> Vec<WorldBox> {
    let make = |n: &Name| {
        let c = centres[n];
        let s = sizes[n];
        let yaw = obj_map[n].yaw;
        WorldBox {
            middle: [c[0] as f32, c[1] as f32, c[2] as f32],
            turn: turn_around([0.0, 0.0, 1.0], yaw.to_radians()),
            size: [s[0] as f32, s[1] as f32, s[2] as f32],
        }
    };
    if let Some(members) = group_members.get(name) {
        members.iter().map(make).collect()
    } else {
        vec![make(name)]
    }
}

/// Evaluates the interpolated camera across shots at `tick`, matching `rendom_scene::state_at`.
pub(crate) fn camera_at_tick(
    shots: &[Shot],
    strikes: &Strikes,
    tick: Tick,
) -> Result<Camera, Error> {
    let shot = shots
        .iter()
        .find(|s| {
            let Ok(from) = s.from.resolve(strikes) else {
                return false;
            };
            let Ok(to) = s.to.resolve(strikes) else {
                return false;
            };
            (from..to).contains(&tick)
        })
        .ok_or_else(|| {
            Error::new(
                Failure::NotFound,
                "clock.outside",
                format!("no shot at tick {} ({:.3} s)", tick.0, tick.seconds()),
                "rendom scene show",
            )
        })?;

    let mut last: Option<(Tick, Ease, Camera)> = None;
    for key in &shot.camera {
        let at = key.at.resolve(strikes)?;
        match last {
            _ if at <= tick => last = Some((at, key.ease, key.camera)),
            None => return Ok(key.camera),
            Some((_, Ease::Hold, before)) => return Ok(before),
            Some((from, Ease::Line, before)) => {
                let share = ((tick - from).0 as f64 / (at - from).0 as f64) as f32;
                let mix_v = |a: Vec3, b: Vec3| rendom_core::math::mix(a, b, share);
                let mix_f = |a: f32, b: f32| a + (b - a) * share;
                return Ok(Camera {
                    pos: mix_v(before.pos, key.camera.pos),
                    target: mix_v(before.target, key.camera.target),
                    vfov: mix_f(before.vfov, key.camera.vfov),
                    focus: mix_f(before.focus, key.camera.focus),
                    aperture: mix_f(before.aperture, key.camera.aperture),
                });
            }
        }
    }
    last.map(|(_, _, cam)| cam).ok_or_else(|| {
        Error::new(
            Failure::Refused,
            "scene.no_keys",
            format!("shot \"{}\" has no camera keys", shot.name),
            "give it at least one camera key",
        )
    })
}
