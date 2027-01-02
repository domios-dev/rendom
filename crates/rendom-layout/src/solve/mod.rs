//! Deterministic relation solver (`docs/AGENT_WORKFLOW.md`, sections 3 and 4).
//!
//! Order of solving ("Who gives way", section 4):
//! 1. Sizes (including cross-object references) and scene-placed objects, plus group `centre_x`.
//! 2. Camera wishes on those objects.
//! 3. Objects placed by `screen` (and anything depending on them), from the finished camera at one time.
//!
//! Pure calculation: never searches, and gives identical places regardless of input object order.

mod groups;
pub(crate) mod keys;
mod places;
mod screen;
mod sizes;

pub(crate) use keys::camera_at_tick;

use crate::camera::{CameraSolveReport, solve_camera_intent, with_ways_out};
use crate::spec::{
    CameraSpec, LayoutGroup, LayoutObject, LayoutScene, ParsedCamera, ShotCamera, SizeValue,
};
use crate::surface::{
    PlacementTop, SurfaceSampler, entity_has_surface, entity_surface_height_at, placement_tops,
    resolve_entity_surface_z,
};
use rendom_core::math::{rotate, rotate_back};
use rendom_core::{Column, Error, Failure, Name, Strikes, When};
use rendom_scene::{
    Build, CameraKey, Ease, Group, Look, Object, SCHEMA, Scene, Shot, WorldBox, turn_from_angles,
};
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
    /// Optional positive `sink` in metres declared per object when standing `on` a surface.
    pub sink: BTreeMap<Name, f64>,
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
    /// Objects with missing or non-positive sizes deferred to `check_layout` as `size.missing`.
    pub authored_missing_size: BTreeSet<Name>,
}

/// Finds the closest known names to `needle` for actionable `scene.unknown_name` messages.
pub fn nearest_names<'a>(
    needle: &str,
    known: impl IntoIterator<Item = &'a str>,
    max: usize,
) -> Vec<String> {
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

pub(crate) fn unknown_name_error<'a>(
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

/// Half-extents of a turned box along world X, Y, Z.
pub(crate) fn world_half_extents(
    size: [f64; 3],
    yaw_deg: f32,
    pitch_deg: f32,
    roll_deg: f32,
) -> [f64; 3] {
    if pitch_deg == 0.0 && roll_deg == 0.0 {
        let r = f64::from(yaw_deg).to_radians();
        let c = r.cos().abs();
        let s = r.sin().abs();
        return [
            0.5 * (size[0] * c + size[1] * s),
            0.5 * (size[0] * s + size[1] * c),
            0.5 * size[2],
        ];
    }
    let q = turn_from_angles(yaw_deg, pitch_deg, roll_deg);
    let ex = rotate(q, [1.0, 0.0, 0.0]);
    let ey = rotate(q, [0.0, 1.0, 0.0]);
    let ez = rotate(q, [0.0, 0.0, 1.0]);
    [0, 1, 2].map(|k| {
        0.5 * (size[0] * f64::from(ex[k]).abs()
            + size[1] * f64::from(ey[k]).abs()
            + size[2] * f64::from(ez[k]).abs())
    })
}

/// Scales the written sizes of an object or all objects in a group once by `factor`, matching
/// `rendom scene scale <name> <factor>`.
pub fn scale_written(scene: &mut LayoutScene, name: &str, factor: f64) -> Result<(), Error> {
    if !factor.is_finite() || factor <= 0.0 {
        return Err(Error::new(
            Failure::Refused,
            "size.invalid_value",
            format!("scale factor {factor} must be finite and above zero"),
            "give a positive scale factor such as 4/3 or 1.5",
        ));
    }
    let grp_map: BTreeMap<&str, &LayoutGroup> = scene
        .groups
        .iter()
        .map(|g| (g.name.as_str(), g))
        .collect();
    let mut targets = BTreeSet::new();
    if grp_map.contains_key(name) {
        let mut stack = vec![name];
        let mut visited = BTreeSet::new();
        while let Some(gname) = stack.pop() {
            if !visited.insert(gname) {
                continue;
            }
            if let Some(g) = grp_map.get(gname) {
                for m in &g.members {
                    if grp_map.contains_key(m.as_str()) {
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
/// The result is deterministic and independent of the order of objects in `layout.objects`.
pub fn solve(layout: &LayoutScene, strikes: &Strikes) -> Result<SolvedLayout, Error> {
    solve_with_surfaces(layout, strikes, None)
}

/// Same as [`solve`], querying `surfaces` for the real elevation under `(x, y)` whenever an object
/// stands `on` a sculpted mesh or copies support.
pub fn solve_with_surfaces(
    layout: &LayoutScene,
    strikes: &Strikes,
    surfaces: Option<&dyn SurfaceSampler>,
) -> Result<SolvedLayout, Error> {
    solve_layout(layout, strikes, surfaces, None)
}

/// Solve with the box and sampled surface elevations used by placement.
pub fn solve_with_placement_tops(
    layout: &LayoutScene,
    strikes: &Strikes,
    surfaces: Option<&dyn SurfaceSampler>,
) -> Result<(SolvedLayout, BTreeMap<Name, PlacementTop>), Error> {
    let mut tops = BTreeMap::new();
    let solved = solve_layout(layout, strikes, surfaces, Some(&mut tops))?;
    Ok((solved, tops))
}

fn solve_layout(
    layout: &LayoutScene,
    strikes: &Strikes,
    surfaces: Option<&dyn SurfaceSampler>,
    tops: Option<&mut BTreeMap<Name, PlacementTop>>,
) -> Result<SolvedLayout, Error> {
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
    groups::validate_groups(&layout.groups, &all_names, &known_strs, &mut errors);
    if let Some(err) = Error::all(errors) {
        return Err(err);
    }

    // Expand groups and inherit per-object scale and lift.
    let group_members = groups::expand_all_groups(&grp_map)?;
    let (inherited_scales, scales, inherited_lifts) =
        groups::inherit_group_props(&obj_map, &grp_map, &group_members);

    // Phase 1a: Resolve all sizes (order-independent, cycle-checked, no groups).
    let (sizes, mut causes, authored_missing_size) =
        sizes::resolve_all_sizes(&obj_map, &grp_map, &known_strs)?;

    // Phase 1b: Validate placement sources on every object.
    let mut place_errors = Vec::new();
    for (oname, o) in &obj_map {
        places::validate_object_relations(oname, o, &all_names, &known_strs, &mut place_errors);
    }
    if let Some(err) = Error::all(place_errors) {
        return Err(err);
    }

    let screen_placed = screen::find_screen_dependent(&obj_map, &group_members);
    let (stands_on, sink, into, hangs, group_centres) =
        places::collect_layout_metadata(&obj_map, &grp_map, &mut causes);

    // Phase 1c: Solve group `centre_x` shifts and all scene-placed objects.
    let mut centres: BTreeMap<Name, [f64; 3]> = BTreeMap::new();
    let x_shifts = groups::apply_centre_x(
        &obj_map,
        &grp_map,
        &group_members,
        &sizes,
        &inherited_lifts,
        &screen_placed,
        surfaces,
        &mut centres,
    )?;
    for oname in obj_map.keys() {
        if !screen_placed.contains(oname) {
            let mut stack = Vec::new();
            places::solve_object_phase1(
                oname,
                &obj_map,
                &group_members,
                &sizes,
                &x_shifts,
                &inherited_lifts,
                &screen_placed,
                surfaces,
                &mut stack,
                &mut centres,
            )?;
        }
    }

    // Phase 2: Solve shot cameras.
    let aspect = layout.aspect();
    let waiting: Vec<_> = layout.acts.iter().flat_map(|act| rendom_scene::act_strikes(&act.name))
        .filter_map(|name| strikes.get(&name).err()).collect();
    let (solved_shots, camera_reports, wanted_subjects) = solve_all_shots(
        &layout.shots,
        &all_names,
        &known_strs,
        &obj_map,
        &group_members,
        &centres,
        &sizes,
        &screen_placed,
        strikes,
        &waiting,
        !layout.scripts.is_empty(),
        aspect,
    )?;

    // Phase 3: Solve screen-placed objects (and anything depending on them).
    for oname in &screen_placed {
        let mut stack = Vec::new();
        screen::solve_object_phase3(
            oname,
            &obj_map,
            &group_members,
            &sizes,
            &x_shifts,
            &inherited_lifts,
            &solved_shots,
            strikes,
            aspect,
            surfaces,
            &mut stack,
            &mut centres,
        ).map_err(|error| {
            if waiting.contains(&error) {
                Error::new(Failure::Refused, "perform.screen_time",
                    format!("{oname} needs a camera or a time before its act is performed: {}", error.message),
                    "place the object in world space or give its screen placement a clock time and camera without act strikes")
            } else {
                error
            }
        })?;
    }

    if let Some(tops) = tops {
        *tops = placement_tops(&obj_map, &group_members, &sizes, &centres, surfaces);
    }

    // Assemble plain `rendom_scene::Scene`, synthesizing default looks where needed.
    let default_look_name = Name::new("default").expect("valid literal name");
    let mut looks = layout.looks.clone();
    let mut plain_objects = Vec::with_capacity(layout.objects.len());

    for o in &layout.objects {
        // a mesh without a look has the colours of its file
        let (default_look_name, kind) = match o.build {
            rendom_scene::Build::Mesh { .. } => (rendom_scene::own_colours(), rendom_scene::OWN_COLOURS),
            _ => (default_look_name.clone(), "material.plain"),
        };
        let look_name = match &o.look {
            None => {
                looks.entry(default_look_name.clone()).or_insert_with(|| Look::plain(kind));
                default_look_name
            }
            Some(name) => {
                looks.entry(name.clone()).or_insert_with(|| Look::plain("material.plain"));
                name.clone()
            }
        };
        let c = centres[&o.name];
        let s = sizes[&o.name];
        let mut build = o.build.clone();
        // When a Build::Copies object stands `on` a sculpted surface, follow the real surface
        // height under each copy row's own world (x, y). Flat supports have zero delta.
        if let Build::Copies { ref mut table, .. } = build
            && let Some(ref target) = o.on
            && let Some(sampler) = surfaces
            && entity_has_surface(target, &obj_map, &group_members, &sizes, &centres, sampler)
            && let Some(places) = table.vec3s("rest_place").map(|v| v.to_vec())
        {
            let he = world_half_extents(s, o.yaw, o.pitch, o.roll);
            let ref_z = resolve_entity_surface_z(
                target,
                &obj_map,
                &group_members,
                &sizes,
                &centres,
                Some(sampler),
                c[0],
                c[1],
                c[2] - he[2],
            );
            let turn = turn_from_angles(o.yaw, o.pitch, o.roll);
            let mut moved_any = false;
            let adjusted: Vec<[f32; 3]> = places
                .into_iter()
                .map(|mut rp| {
                    let world_off = rotate(turn, rp);
                    let wx = c[0] + f64::from(world_off[0]);
                    let wy = c[1] + f64::from(world_off[1]);
                    if let Some(row_z) = entity_surface_height_at(
                        target,
                        &obj_map,
                        &group_members,
                        &sizes,
                        &centres,
                        sampler,
                        wx,
                        wy,
                    ) {
                        let dz = row_z - ref_z;
                        if dz.abs() > 1e-6 {
                            let local_delta = rotate_back(turn, [0.0, 0.0, dz as f32]);
                            rp[0] += local_delta[0];
                            rp[1] += local_delta[1];
                            rp[2] += local_delta[2];
                            moved_any = true;
                        }
                    }
                    rp
                })
                .collect();
            if moved_any {
                *table = std::mem::take(table).with("rest_place", Column::Vec3(adjusted));
            }
        }
        plain_objects.push(Object {
            name: o.name.clone(),
            class: o.class.clone().unwrap_or_default(),
            size: [s[0] as f32, s[1] as f32, s[2] as f32],
            size_reason: o.size_reason.clone(),
            at: [c[0] as f32, c[1] as f32, c[2] as f32],
            yaw: o.yaw,
            pitch: o.pitch,
            roll: o.roll,
            look: look_name,
            seen: o.seen,
            casts: o.casts,
            hidden: o.hidden,
            keys: o.keys.clone(),
            build,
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

    let mut scene = Scene {
        schema: layout.schema.clone(),
        name: layout.name.clone(),
        frame: layout.frame,
        seed: layout.seed,
        speed: layout.speed,
        wind: layout.wind.clone(),
        film: layout.film.clone(),
        objects: plain_objects,
        models: layout.models.clone(),
        groups: plain_groups,
        looks,
        tracks: layout.tracks.clone(),
        links: layout.links.clone(),
        light_zones: layout.light_zones.clone(),
        acts: layout.acts.clone(),
        scripts: layout.scripts.clone(),
        sound: layout.sound,
        sounds: layout.sounds.clone(),
        buses: layout.buses.clone(),
        rooms: layout.rooms.clone(),
        shots: solved_shots,
    };
    scene.settle();

    // Defer `attribute.no_size` / `scene.bad_size` for objects already flagged in
    // `authored_missing_size` so `check_layout` reports `size.missing` together with all faults.
    let contract_errors: Vec<Error> = scene
        .check()
        .into_iter()
        .filter(|e| {
            !((e.code == "attribute.no_size" || e.code == "scene.bad_size")
                && !authored_missing_size.is_empty())
        })
        .collect();
    if let Some(err) = Error::all(contract_errors) {
        return Err(err);
    }

    Ok(SolvedLayout {
        scene,
        scales,
        inherited_scales,
        stands_on,
        sink,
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

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn solve_all_shots(
    shots: &[crate::spec::LayoutShot],
    all_names: &BTreeSet<Name>,
    known_strs: &[&str],
    obj_map: &BTreeMap<Name, &LayoutObject>,
    group_members: &BTreeMap<Name, Vec<Name>>,
    centres: &BTreeMap<Name, [f64; 3]>,
    sizes: &BTreeMap<Name, [f64; 3]>,
    screen_placed: &BTreeSet<Name>,
    strikes: &Strikes,
    waiting: &[Error],
    scripts_pending: bool,
    aspect: f64,
) -> Result<(Vec<Shot>, BTreeMap<Name, Vec<CameraSolveReport>>, Vec<Name>), Error> {
    let check_time = |at: &When| match at.resolve(strikes) {
        Ok(_) => Ok(()),
        Err(error) if waiting.contains(&error)
            || (scripts_pending && rendom_scene::waits_for_script(at, &error)) => Ok(()),
        Err(error) => Err(error),
    };
    let mut solved_shots = Vec::with_capacity(shots.len());
    let mut camera_reports = BTreeMap::new();
    let mut wanted_subjects = Vec::new();

    for shot in shots {
        let raw_keys: Vec<(When, Ease, bool, CameraSpec)> = match &shot.camera {
            ShotCamera::Single(spec) => {
                vec![(shot.from.clone(), Ease::Line, false, (**spec).clone())]
            }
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
                    .map(|k| (k.at.clone(), k.ease, k.corner, k.spec()))
                    .collect()
            }
        };

        let mut solved_keys = Vec::with_capacity(raw_keys.len());
        let mut reports = Vec::with_capacity(raw_keys.len());

        let timed = matches!(shot.camera, ShotCamera::Keys(_));
        for (i, (at, ease, corner, spec)) in raw_keys.into_iter().enumerate() {
            check_time(&at)?;
            match spec.parse()? {
                ParsedCamera::Plain(cam) => {
                    reports.push(CameraSolveReport {
                        pos: cam.pos,
                        target: cam.target,
                        vfov: cam.vfov,
                        shift: cam.shift,
                        wishes: Vec::new(),
                    });
                    solved_keys.push(CameraKey {
                        at,
                        ease,
                        corner,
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
                    if screen::is_screen_entity(&intent.subject, screen_placed, group_members) {
                        let offender =
                            screen::first_screen_member(&intent.subject, screen_placed, group_members);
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
                        obj_map,
                        group_members,
                        centres,
                        sizes,
                    );
                    let solved = solve_camera_intent(&intent, &subject_boxes, aspect);
                    let (cam, report) = solved.map_err(|error| {
                        let step = if timed { format!(".{i}") } else { String::new() };
                        let path = format!("{}.camera{step}", shot.name);
                        let mut error = with_ways_out(error, &path, &intent, &subject_boxes, aspect);
                        error.message = format!("{path}: {}", error.message);
                        error
                    })?;
                    reports.push(report);
                    solved_keys.push(CameraKey {
                        at,
                        ease,
                        corner,
                        camera: cam,
                    });
                }
            }
        }

        check_time(&shot.from)?;
        check_time(&shot.to)?;

        camera_reports.insert(shot.name.clone(), reports);
        solved_shots.push(Shot {
            name: shot.name.clone(),
            from: shot.from.clone(),
            to: shot.to.clone(),
            shutter: shot.shutter,
            path: shot.path,
            camera: solved_keys,
        });
    }

    Ok((solved_shots, camera_reports, wanted_subjects))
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
        let o = obj_map[n];
        WorldBox {
            middle: [c[0] as f32, c[1] as f32, c[2] as f32],
            turn: turn_from_angles(o.yaw, o.pitch, o.roll),
            size: [s[0] as f32, s[1] as f32, s[2] as f32],
        }
    };
    if let Some(members) = group_members.get(name) {
        members.iter().map(make).collect()
    } else {
        vec![make(name)]
    }
}
