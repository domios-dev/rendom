//! Size class table (`docs/SCALE.md`, section 3) and full scene check (`docs/SCALE.md`,
//! section 4).
//!
//! All seven codes are implemented and every failure is collected at once, never stopping at the
//! first mistake.

use crate::solve::SolvedLayout;
use rendom_core::math::{Vec3, rotate, rotate_back, sub, turn_around};
use rendom_core::{Camera, Column, Error, Failure, Name, Strikes};
use rendom_scene::{Build, Object, Scene, WorldBox, state_at};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Allowed real-metre range for one size class (`docs/SCALE.md`, section 3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SizeClass {
    /// Primary class name as written in `docs/SCALE.md`.
    pub name: &'static str,
    /// Optional alias accepted in scenes (e.g. `"furniture"` for `"table_top"`).
    pub alias: Option<&'static str>,
    /// Allowed real height (Z) in metres `(min, max)`, or `None` for `"any"`.
    pub height: Option<(f64, f64)>,
    /// Allowed real longest side `max(x, y, z)` in metres `(min, max)`, or `None` for `"any"`.
    pub side: Option<(f64, f64)>,
    /// Whether this class always requires a non-empty `size_reason` (true for `free`).
    pub needs_reason: bool,
    /// Whether objects of this class act as a known human-scale reference for `scale.compare`.
    pub is_reference: bool,
}

/// The authoritative size class table matching `docs/SCALE.md`, section 3.
///
/// Compared directly against `docs/SCALE.md` by an automated test so the two cannot drift apart.
pub const CLASSES: &[SizeClass] = &[
    SizeClass {
        name: "person",
        alias: None,
        height: Some((1.45, 2.05)),
        side: Some((1.45, 2.05)),
        needs_reason: false,
        is_reference: true,
    },
    SizeClass {
        name: "child",
        alias: None,
        height: Some((0.8, 1.5)),
        side: Some((0.8, 1.5)),
        needs_reason: false,
        is_reference: true,
    },
    SizeClass {
        name: "door",
        alias: None,
        height: Some((1.9, 3.0)),
        side: Some((0.0, 3.0)),
        needs_reason: false,
        is_reference: true,
    },
    SizeClass {
        name: "gate_door",
        alias: None,
        height: Some((2.5, 8.0)),
        side: Some((0.0, 8.0)),
        needs_reason: false,
        is_reference: true,
    },
    SizeClass {
        name: "step",
        alias: None,
        height: Some((0.12, 0.22)),
        side: Some((0.2, 20.0)),
        needs_reason: false,
        is_reference: true,
    },
    SizeClass {
        name: "table_top",
        alias: Some("furniture"),
        height: Some((0.3, 2.5)),
        side: Some((0.3, 6.0)),
        needs_reason: false,
        is_reference: true,
    },
    SizeClass {
        name: "broom",
        alias: None,
        height: None,
        side: Some((1.0, 2.2)),
        needs_reason: false,
        is_reference: true,
    },
    SizeClass {
        name: "window",
        alias: None,
        height: Some((0.4, 12.0)),
        side: Some((0.0, 12.0)),
        needs_reason: false,
        is_reference: true,
    },
    SizeClass {
        name: "block",
        alias: None,
        height: Some((0.1, 1.5)),
        side: Some((0.15, 3.0)),
        needs_reason: false,
        is_reference: false,
    },
    SizeClass {
        name: "wall",
        alias: None,
        height: Some((0.5, 15.0)),
        side: Some((1.0, 400.0)),
        needs_reason: false,
        is_reference: false,
    },
    SizeClass {
        name: "hall",
        alias: None,
        height: Some((6.0, 80.0)),
        side: Some((10.0, 200.0)),
        needs_reason: false,
        is_reference: false,
    },
    SizeClass {
        name: "tower",
        alias: None,
        height: Some((8.0, 160.0)),
        side: Some((8.0, 160.0)),
        needs_reason: false,
        is_reference: false,
    },
    SizeClass {
        name: "fantasy_tower",
        alias: None,
        height: Some((20.0, 350.0)),
        side: Some((20.0, 350.0)),
        needs_reason: false,
        is_reference: false,
    },
    SizeClass {
        name: "gatehouse",
        alias: None,
        height: Some((6.0, 60.0)),
        side: Some((6.0, 80.0)),
        needs_reason: false,
        is_reference: false,
    },
    SizeClass {
        name: "bridge",
        alias: None,
        height: Some((1.0, 80.0)),
        side: Some((3.0, 600.0)),
        needs_reason: false,
        is_reference: false,
    },
    SizeClass {
        name: "lawn",
        alias: None,
        height: Some((0.0, 2.0)),
        side: Some((3.0, 300.0)),
        needs_reason: false,
        is_reference: false,
    },
    SizeClass {
        name: "tree",
        alias: None,
        height: Some((1.0, 60.0)),
        side: Some((1.0, 60.0)),
        needs_reason: false,
        is_reference: false,
    },
    SizeClass {
        name: "rock",
        alias: None,
        height: Some((1.0, 400.0)),
        side: Some((2.0, 2000.0)),
        needs_reason: false,
        is_reference: false,
    },
    SizeClass {
        name: "stage",
        alias: None,
        height: Some((0.0, 1.0)),
        side: Some((1.0, 5000.0)),
        needs_reason: false,
        is_reference: false,
    },
    SizeClass {
        name: "free",
        alias: None,
        height: None,
        side: None,
        needs_reason: true,
        is_reference: false,
    },
];

/// Looks up a class by name or alias.
pub fn lookup_class(name: &str) -> Option<&'static SizeClass> {
    CLASSES
        .iter()
        .find(|c| c.name == name || c.alias == Some(name))
}

/// Result of running `scene check`: all refusals and all warnings collected at once.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckReport {
    /// Refusals that block rendering (`size.missing`, `size.outside_class`, `size.scale_twice`,
    /// `place.floating`, `place.overlap`).
    pub errors: Vec<Error>,
    /// Non-blocking warnings (`copies.leans_far`, `block.too_large`, `scale.compare`).
    pub warnings: Vec<Error>,
}

impl CheckReport {
    /// True when no refusal occurred (warnings may still be present).
    pub fn ok(&self) -> bool {
        self.errors.is_empty()
    }

    /// Combines all refusals into a single [`Error`] with `more`, or `None` if clean.
    pub fn into_error(&self) -> Option<Error> {
        Error::all(self.errors.clone())
    }
}

/// Contact tolerance in metres (1 cm, `docs/SCALE.md` section 4).
pub const CONTACT_TOLERANCE_M: f64 = 0.01;
/// Overlap tolerance in metres (1 cm, `docs/SCALE.md` section 4).
pub const OVERLAP_TOLERANCE_M: f64 = 0.01;
/// Metres sideways for each metre of height, beyond which `copies.leans_far` warns: a blade is 12 % longer there.
pub const MOST_LEAN: f32 = 0.5;
/// Maximum stone width as percentage of frame width before warning `block.too_large`.
pub const MAX_BLOCK_FRAME_PCT: f64 = 1.5;

/// Runs all seven checks of `docs/SCALE.md` section 4 on a [`SolvedLayout`].
///
/// Always collects every failure and every warning in a single pass.
pub fn check_layout(layout: &SolvedLayout, strikes: &Strikes) -> CheckReport {
    check_internal(
        &layout.scene,
        strikes,
        &layout.inherited_scales,
        &layout.stands_on,
        &layout.into,
        &layout.hangs,
        &layout.group_members,
        &layout.authored_missing_size,
    )
}

/// Runs all seven checks of `docs/SCALE.md` section 4 on a plain [`Scene`].
pub fn check_scene(scene: &Scene, strikes: &Strikes) -> CheckReport {
    let group_members = expand_scene_groups(scene);
    let mut inherited_scales: BTreeMap<Name, Vec<(Name, f32)>> = BTreeMap::new();
    for o in &scene.objects {
        let mut found = Vec::new();
        for g in &scene.groups {
            if let Some(sc) = g.scale
                && group_members
                    .get(&g.name)
                    .is_some_and(|ms| ms.contains(&o.name))
            {
                found.push((g.name.clone(), sc));
            }
        }
        inherited_scales.insert(o.name.clone(), found);
    }
    check_internal(
        scene,
        strikes,
        &inherited_scales,
        &BTreeMap::new(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        &group_members,
        &BTreeSet::new(),
    )
}

fn expand_scene_groups(scene: &Scene) -> BTreeMap<Name, Vec<Name>> {
    let grp_map: BTreeMap<&Name, &Vec<Name>> = scene
        .groups
        .iter()
        .map(|g| (&g.name, &g.members))
        .collect();
    let mut out = BTreeMap::new();
    for g in &scene.groups {
        let mut flat = Vec::new();
        let mut seen_objs = BTreeSet::new();
        let mut stack = vec![&g.name];
        let mut visited_groups = BTreeSet::new();
        while let Some(cur) = stack.pop() {
            if !visited_groups.insert(cur) {
                continue;
            }
            if let Some(ms) = grp_map.get(cur) {
                for m in *ms {
                    if grp_map.contains_key(m) {
                        stack.push(m);
                    } else if seen_objs.insert(m.clone()) {
                        flat.push(m.clone());
                    }
                }
            }
        }
        out.insert(g.name.clone(), flat);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn check_internal(
    scene: &Scene,
    strikes: &Strikes,
    inherited_scales: &BTreeMap<Name, Vec<(Name, f32)>>,
    stands_on: &BTreeMap<Name, Name>,
    into: &BTreeMap<Name, Vec<Name>>,
    hangs: &BTreeMap<Name, String>,
    group_members: &BTreeMap<Name, Vec<Name>>,
    authored_missing_size: &BTreeSet<Name>,
) -> CheckReport {
    let mut errors: Vec<Error> = Vec::new();
    let mut warnings: Vec<Error> = Vec::new();

    // Sort objects by name for deterministic reporting regardless of input order.
    let mut objs: Vec<&Object> = scene.objects.iter().collect();
    objs.sort_by(|a, b| a.name.cmp(&b.name));

    let obj_by_name: BTreeMap<&Name, &Object> = objs.iter().map(|o| (&o.name, *o)).collect();

    // 1. size.missing, size.scale_twice, size.outside_class
    for o in &objs {
        let scales = inherited_scales.get(&o.name).map(Vec::as_slice).unwrap_or(&[]);
        if scales.len() > 1 {
            let desc: Vec<String> = scales.iter().map(|(g, s)| format!("{g}={s}")).collect();
            errors.push(Error::new(
                Failure::Refused,
                "size.scale_twice",
                format!(
                    "{}: has {} scales ({}); one object may have at most one scale",
                    o.name,
                    scales.len(),
                    desc.join(", ")
                ),
                format!("remove the duplicate scale on one of the groups containing {}", o.name),
            ));
        }

        // a flat sign has a depth of 0, and a body all the same
        let words = matches!(o.build, Build::Letters { .. });
        let bad_size = !words && authored_missing_size.contains(&o.name)
            || o.body().iter().any(|&v| !v.is_finite() || v <= 0.0);
        let missing_class = o.class.trim().is_empty();
        let class_def = if missing_class {
            None
        } else {
            lookup_class(o.class.as_str())
        };

        if bad_size || missing_class || class_def.is_none() {
            let reason = if bad_size && missing_class {
                format!("{}: missing size and class", o.name)
            } else if bad_size {
                format!(
                    "{}: size {:?} must have three positive numbers in metres",
                    o.name, o.size
                )
            } else if missing_class {
                format!("{}: missing class", o.name)
            } else {
                format!("{}: unknown class \"{}\"", o.name, o.class)
            };
            errors.push(Error::new(
                Failure::Refused,
                "size.missing",
                reason,
                format!(
                    "give {} a positive [x, y, z] size and a class from docs/SCALE.md",
                    o.name
                ),
            ));
            continue;
        }

        let class_def = class_def.unwrap();
        let scale = f64::from(scales.first().map(|(_, s)| *s).unwrap_or(1.0));
        let real = [
            f64::from(o.size[0]) * scale,
            f64::from(o.size[1]) * scale,
            f64::from(o.size[2]) * scale,
        ];
        let real_h = real[2];
        let real_side = real[0].max(real[1]).max(real[2]);

        let height_ok = class_def
            .height
            .is_none_or(|(lo, hi)| real_h >= lo - 1e-6 && real_h <= hi + 1e-6);
        let side_ok = class_def
            .side
            .is_none_or(|(lo, hi)| real_side >= lo - 1e-6 && real_side <= hi + 1e-6);

        let valid_reason = o
            .size_reason
            .as_deref()
            .is_some_and(|r| !r.trim().is_empty());
        let empty_reason = o
            .size_reason
            .as_deref()
            .is_some_and(|r| r.trim().is_empty());

        if empty_reason {
            errors.push(Error::new(
                Failure::Refused,
                "size.outside_class",
                format!(
                    "{}: size_reason is empty; write a real explanation",
                    o.name
                ),
                format!("write a non-empty \"size_reason\" on {}", o.name),
            ));
        } else if class_def.needs_reason && !valid_reason {
            errors.push(Error::new(
                Failure::Refused,
                "size.outside_class",
                format!(
                    "{}: class \"{}\" requires a non-empty size_reason",
                    o.name, class_def.name
                ),
                format!("add \"size_reason\": \"why\" to {}", o.name),
            ));
        } else if (!height_ok || !side_ok) && !valid_reason {
            let h_desc = class_def
                .height
                .map(|(a, b)| format!("{a}..{b} m"))
                .unwrap_or_else(|| "any".to_owned());
            let s_desc = class_def
                .side
                .map(|(a, b)| format!("{a}..{b} m"))
                .unwrap_or_else(|| "any".to_owned());
            errors.push(Error::new(
                Failure::Refused,
                "size.outside_class",
                format!(
                    "{}: real size [{:.2}, {:.2}, {:.2}] m (scale {scale}) is outside class {} (height {}, longest side {})",
                    o.name, real[0], real[1], real[2], class_def.name, h_desc, s_desc
                ),
                format!(
                    "correct {}.size or group scale, or add \"size_reason\": \"why\" on {}",
                    o.name, o.name
                ),
            ));
        }
    }

    // Build resting world boxes for all objects with positive finite size.
    let valid_boxes: Vec<(&Object, WorldBox, [f64; 3], [f64; 3])> = objs
        .iter()
        // A simulated line is placed by its pins and history, rather than its authored box.
        .filter(|o| !matches!(o.build, Build::Copies { hang: Some(_), .. }))
        .filter(|o| !matches!(&o.build, Build::Mesh { cloth_setup: Some(setup), .. } if setup.free.is_some()))
        .filter(|o| o.body().iter().all(|&v| v.is_finite() && v > 0.0))
        .map(|o| {
            let wb = object_world_box(o);
            let (lo, hi) = world_box_aabb(&wb);
            (*o, wb, lo, hi)
        })
        .collect();

    // 2. place.floating
    for (o, wb, lo, _hi) in &valid_boxes {
        // the air stands on nothing
        if o.class == "stage" || matches!(o.build, Build::Points { .. }) {
            continue;
        }
        if let Some(reason) = hangs.get(&o.name) {
            if reason.trim().is_empty() {
                errors.push(Error::new(
                    Failure::Refused,
                    "place.floating",
                    format!("{}: hangs reason is empty; write a real explanation", o.name),
                    format!("write a non-empty \"hangs\": \"why\" on {}, or place it on a surface", o.name),
                ));
            }
            continue;
        }

        // Determine candidate supporting objects: declared `on` target (expanded if group) or all
        // other objects if plain Scene without `stands_on`.
        let candidates: Vec<&Object> = if let Some(on_target) = stands_on.get(&o.name) {
            if let Some(members) = group_members.get(on_target) {
                members
                    .iter()
                    .filter_map(|m| obj_by_name.get(m).copied())
                    .filter(|cand| cand.name != o.name)
                    .collect()
            } else {
                obj_by_name
                    .get(on_target)
                    .copied()
                    .filter(|cand| cand.name != o.name)
                    .into_iter()
                    .collect()
            }
        } else {
            objs.iter()
                .copied()
                .filter(|cand| cand.name != o.name && cand.body().iter().all(|&v| v.is_finite() && v > 0.0))
                .collect()
        };

        let mut best: Option<(f64, f64, &str, f64)> = None;
        for cand in candidates {
            let cwb = object_world_box(cand);
            let (clo, chi) = world_box_aabb(&cwb);
            // two things that share a foot stand in each other and not on each other: copies, and the pieces they become
            if (clo[2] - lo[2]).abs() < 1e-3
                && (is_allowed_into(&o.name, &cand.name, into, group_members)
                    || is_allowed_into(&cand.name, &o.name, into, group_members))
            {
                continue;
            }
            let share = footprint_overlap_share(wb, &cwb);
            if share > 1e-6 {
                let gap = lo[2] - chi[2];
                let score = gap.abs();
                let better = best.is_none_or(|(bs, _, _, bsh)| {
                    score < bs - 1e-9 || ((score - bs).abs() <= 1e-9 && share > bsh)
                });
                if better {
                    best = Some((score, gap, cand.name.as_str(), share));
                }
            }
        }

        match best {
            Some((abs_gap, _gap, _sup, share))
                if abs_gap <= CONTACT_TOLERANCE_M + 1e-6 && share >= 0.5 - 1e-6 => {}
            Some((_, gap, sup, share)) => {
                let msg = if gap.abs() > CONTACT_TOLERANCE_M + 1e-6 {
                    format!(
                        "{}: floats {:+.3} m from \"{sup}\" ({:.0}% of its foot on it; max gap 0.010 m)",
                        o.name,
                        gap,
                        share * 100.0
                    )
                } else {
                    format!(
                        "{}: only {:.0}% of its foot rests on \"{sup}\" (needs at least 50%)",
                        o.name,
                        share * 100.0
                    )
                };
                let next = if gap.abs() > CONTACT_TOLERANCE_M + 1e-6 {
                    format!(
                        "rendom scene set {}.lift 0 --dry-run (or correct on/place, or add \"hangs\": \"why\")",
                        o.name
                    )
                } else {
                    format!(
                        "move {} further onto \"{sup}\", or add \"hangs\": \"why\"",
                        o.name
                    )
                };
                errors.push(Error::new(Failure::Refused, "place.floating", msg, next));
            }
            None => {
                errors.push(Error::new(
                    Failure::Refused,
                    "place.floating",
                    format!("{}: nothing below its foot", o.name),
                    format!(
                        "place {} \"on\" a surface, or add \"hangs\": \"why\"",
                        o.name
                    ),
                ));
            }
        }
    }

    // 3. place.overlap (AABB pre-filter + exact 2D SAT in XY and Z)
    for i in 0..valid_boxes.len() {
        let (a, wb_a, lo_a, hi_a) = &valid_boxes[i];
        for (b, wb_b, lo_b, hi_b) in &valid_boxes[i + 1..] {
            // Points are air: dust and snow lie around everything, also around what stands in them.
            if [a, b].iter().any(|o| matches!(o.build, Build::Points { .. })) {
                continue;
            }
            // Fast AABB rejection: must overlap by more than 1 cm on all 3 axes to exceed tolerance.
            if hi_a[0] <= lo_b[0] + OVERLAP_TOLERANCE_M
                || hi_b[0] <= lo_a[0] + OVERLAP_TOLERANCE_M
                || hi_a[1] <= lo_b[1] + OVERLAP_TOLERANCE_M
                || hi_b[1] <= lo_a[1] + OVERLAP_TOLERANCE_M
                || hi_a[2] <= lo_b[2] + OVERLAP_TOLERANCE_M
                || hi_b[2] <= lo_a[2] + OVERLAP_TOLERANCE_M
            {
                continue;
            }
            if is_allowed_into(&a.name, &b.name, into, group_members)
                || is_allowed_into(&b.name, &a.name, into, group_members)
            {
                continue;
            }
            let depth = box_overlap_depth(wb_a, wb_b);
            if depth > OVERLAP_TOLERANCE_M + 1e-6 {
                errors.push(Error::new(
                    Failure::Refused,
                    "place.overlap",
                    format!(
                        "{} and {} overlap by {:.3} m (max 0.010 m)",
                        a.name, b.name, depth
                    ),
                    format!(
                        "increase gap between {} and {}, or write \"into\": [\"{}\"] on {}",
                        a.name, b.name, b.name, a.name
                    ),
                ));
            }
        }
    }

    // 4. Copies that lean so far that one sees their blades grow longer
    for object in objs.iter() {
        let Build::Copies { table, .. } = &object.build else {
            continue;
        };
        let lean = |lean: &Vec3| lean[0].hypot(lean[1]);
        let far = table.vec3s("lean").unwrap_or_default().iter().map(lean);
        let count = far.clone().filter(|lean| *lean > MOST_LEAN).count();
        if count > 0 {
            let most = far.fold(0.0, f32::max);
            warnings.push(Error::new(
                Failure::Refused,
                "copies.leans_far",
                format!(
                    "{}: {count} copies lean by more than {MOST_LEAN}, up to {most:.2}; a lean pushes and does not turn, so they grow {:.0}% longer",
                    object.name,
                    100.0 * (f64::from(1.0 + most * most).sqrt() - 1.0)
                ),
                "lean them less, or turn them with rest_turn",
            ));
        }
    }

    // 5. Shot-dependent warnings: block.too_large and scale.compare
    let aspect = if scene.frame[1] > 0 {
        f64::from(scene.frame[0]) / f64::from(scene.frame[1])
    } else {
        9.0 / 16.0
    };

    let any_moving_solid = objs.iter().any(|o| {
        matches!(
            &o.build,
            Build::Solid { operators, .. } | Build::Letters { operators, .. } | Build::Mesh { operators, .. } | Build::Field { operators, .. } if !operators.nodes.is_empty()
        )
    });

    for shot in &scene.shots {
        let (Ok(from), Ok(to)) = (shot.from.resolve(strikes), shot.to.resolve(strikes)) else {
            continue;
        };
        if to <= from {
            continue;
        }
        // Sample start, midpoint and end (plus camera keys) when camera or solids move;
        // for a static single-key shot with static solids, one sample suffices.
        let mut ticks = vec![from];
        if shot.camera.len() > 1 || any_moving_solid {
            let mid = rendom_core::Tick((from.0 + to.0) / 2);
            if mid > from && mid < to {
                ticks.push(mid);
            }
            let end = rendom_core::Tick(to.0 - 1);
            if end > from {
                ticks.push(end);
            }
            for key in &shot.camera {
                if let Ok(t) = key.at.resolve(strikes)
                    && t >= from
                    && t < to
                    && !ticks.contains(&t)
                {
                    ticks.push(t);
                }
            }
        }

        let mut has_reference_in_shot = false;
        let mut worst_block: BTreeMap<Name, (f64, f64)> = BTreeMap::new(); // obj -> (max_pct, depth)

        for tick in ticks {
            let dyn_state = if any_moving_solid {
                state_at(scene, strikes, tick).ok()
            } else {
                None
            };
            let cam = if let Some(ref fs) = dyn_state {
                fs.camera
            } else {
                let Ok(c) = crate::solve::camera_at_tick(&scene.shots, strikes, tick) else {
                    continue;
                };
                c
            };
            for o in &objs {
                let space = dyn_state
                    .as_ref()
                    // A place known only on the card is judged where the scene puts the object.
                    .and_then(|fs| fs.object(o.name.as_str())?.space().ok())
                    .unwrap_or_else(|| object_world_box(o));

                if lookup_class(o.class.as_str()).is_some_and(|c| c.is_reference)
                    && box_touches_frame(&space, &cam, aspect as f32)
                {
                    has_reference_in_shot = true;
                }

                // Check block.too_large on `class == "block"` solids and `Build::Pieces` stones.
                if o.class == "block"
                    && let Some((pct, depth)) = block_width_pct(space.middle, space.size, &cam, aspect)
                    && pct > MAX_BLOCK_FRAME_PCT
                {
                    let entry = worst_block.entry(o.name.clone()).or_insert((0.0, depth));
                    if pct > entry.0 {
                        *entry = (pct, depth);
                    }
                }
                if let Build::Pieces { table, .. } = &o.build
                    && let (Some(Column::Vec3(places)), Some(Column::Vec3(fsizes))) =
                        (table.column("rest_place"), table.column("full_size"))
                {
                    for (&p, &sz) in places.iter().zip(fsizes.iter()) {
                        let world_p = rendom_core::math::add(o.at, rotate(o.turn(), p));
                        if let Some((pct, depth)) = block_width_pct(world_p, sz, &cam, aspect)
                            && pct > MAX_BLOCK_FRAME_PCT
                        {
                            let entry = worst_block.entry(o.name.clone()).or_insert((0.0, depth));
                            if pct > entry.0 {
                                *entry = (pct, depth);
                            }
                        }
                    }
                }
            }
        }

        for (obj_name, (pct, depth)) in worst_block {
            warnings.push(Error::new(
                Failure::Refused,
                "block.too_large",
                format!(
                    "{} in shot \"{}\": stone is {:.1}% of frame width at {:.1} m (warn above {:.1}%)",
                    obj_name, shot.name, pct, depth, MAX_BLOCK_FRAME_PCT
                ),
                "use smaller stones, or accept this warning in a near shot",
            ));
        }

        if !has_reference_in_shot {
            warnings.push(Error::new(
                Failure::Refused,
                "scale.compare",
                format!(
                    "shot \"{}\" has no person or other known scale reference in frame",
                    shot.name
                ),
                "add a person (1.75 m) or known reference object to the shot, or accept this warning",
            ));
        }
    }

    CheckReport { errors, warnings }
}

/// Computes `stone_longest_side / frame_width_at_depth * 100`, matching `docs/SCALE.md` section 4.
/// Returns `None` if the stone is behind the camera or completely outside the frame.
fn block_width_pct(middle: Vec3, size: Vec3, camera: &Camera, aspect: f64) -> Option<(f64, f64)> {
    let ([sx, sy], depth) = camera.screen(middle, aspect as f32)?;
    if depth <= 0.0 || !(-0.1..=1.1).contains(&sx) || !(-0.1..=1.1).contains(&sy) {
        return None;
    }
    let half_h = (f64::from(camera.vfov).to_radians() * 0.5).tan();
    let frame_width = 2.0 * f64::from(depth) * half_h * aspect;
    if frame_width <= 1e-6 {
        return None;
    }
    let stone_len = f64::from(size[0].max(size[1]).max(size[2]));
    Some((100.0 * stone_len / frame_width, f64::from(depth)))
}

fn box_touches_frame(wb: &WorldBox, camera: &Camera, aspect: f32) -> bool {
    let mut x0 = f32::INFINITY;
    let mut y0 = f32::INFINITY;
    let mut x1 = f32::NEG_INFINITY;
    let mut y1 = f32::NEG_INFINITY;
    let mut any_in_front = false;
    for c in wb.corners() {
        if let Some(([sx, sy], _)) = camera.screen(c, aspect) {
            any_in_front = true;
            x0 = x0.min(sx);
            y0 = y0.min(sy);
            x1 = x1.max(sx);
            y1 = y1.max(sy);
        }
    }
    any_in_front && x1 >= 0.0 && x0 <= 1.0 && y1 >= 0.0 && y0 <= 1.0
}

fn is_allowed_into(
    a: &Name,
    b: &Name,
    into: &BTreeMap<Name, Vec<Name>>,
    group_members: &BTreeMap<Name, Vec<Name>>,
) -> bool {
    let Some(list) = into.get(a) else {
        return false;
    };
    list.iter().any(|entry| {
        entry == b
            || group_members
                .get(entry)
                .is_some_and(|members| members.contains(b))
    })
}

/// Builds a resting [`WorldBox`] for a plain [`Object`].
pub fn object_world_box(o: &Object) -> WorldBox {
    WorldBox {
        middle: o.at,
        turn: turn_around([0.0, 0.0, 1.0], o.yaw.to_radians()),
        size: o.body(),
    }
}

/// Axis-aligned bounding box `(lo, hi)` of a turned [`WorldBox`] in `f64`.
pub fn world_box_aabb(wb: &WorldBox) -> ([f64; 3], [f64; 3]) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for c in wb.corners() {
        for i in 0..3 {
            lo[i] = lo[i].min(f64::from(c[i]));
            hi[i] = hi[i].max(f64::from(c[i]));
        }
    }
    (lo, hi)
}

/// Returns the 4 XY footprint corners of a Z-rotated box in counterclockwise order.
fn xy_polygon(wb: &WorldBox) -> [[f64; 2]; 4] {
    let hx = wb.size[0] * 0.5;
    let hy = wb.size[1] * 0.5;
    let local = [[-hx, -hy, 0.0], [hx, -hy, 0.0], [hx, hy, 0.0], [-hx, hy, 0.0]];
    local.map(|p| {
        let w = rotate(wb.turn, p);
        [
            f64::from(wb.middle[0] + w[0]),
            f64::from(wb.middle[1] + w[1]),
        ]
    })
}

/// Exact area of a 2D polygon using the shoelace formula.
fn polygon_area(poly: &[[f64; 2]]) -> f64 {
    if poly.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * sum.abs()
}

/// Clips a convex 2D polygon against the directed half-plane to the left of `e0 -> e1`
/// (Sutherland-Hodgman).
fn clip_polygon(poly: &[[f64; 2]], e0: [f64; 2], e1: [f64; 2]) -> Vec<[f64; 2]> {
    if poly.is_empty() {
        return Vec::new();
    }
    let inside = |p: [f64; 2]| (e1[0] - e0[0]) * (p[1] - e0[1]) - (e1[1] - e0[1]) * (p[0] - e0[0]);
    let mut out = Vec::with_capacity(poly.len() + 1);
    let mut prev = *poly.last().unwrap();
    let mut prev_d = inside(prev);
    for &curr in poly {
        let curr_d = inside(curr);
        if curr_d >= -1e-12 {
            if prev_d < -1e-12 {
                let t = prev_d / (prev_d - curr_d);
                out.push([
                    prev[0] + t * (curr[0] - prev[0]),
                    prev[1] + t * (curr[1] - prev[1]),
                ]);
            }
            out.push(curr);
        } else if prev_d >= -1e-12 {
            let t = prev_d / (prev_d - curr_d);
            out.push([
                prev[0] + t * (curr[0] - prev[0]),
                prev[1] + t * (curr[1] - prev[1]),
            ]);
        }
        prev = curr;
        prev_d = curr_d;
    }
    out
}

/// Exact fraction (`0.0..=1.0`) of `top`'s XY footprint covered by `support`'s XY footprint.
pub fn footprint_overlap_share(top: &WorldBox, support: &WorldBox) -> f64 {
    let top_area = f64::from(top.size[0]) * f64::from(top.size[1]);
    if top_area <= 1e-12 {
        return 0.0;
    }
    // Zero-allocation fast path for unrotated boxes (the common case).
    if top.turn == rendom_core::math::UPRIGHT && support.turn == rendom_core::math::UPRIGHT {
        let ox = ((f64::from(top.middle[0]) + 0.5 * f64::from(top.size[0]))
            .min(f64::from(support.middle[0]) + 0.5 * f64::from(support.size[0]))
            - (f64::from(top.middle[0]) - 0.5 * f64::from(top.size[0]))
                .max(f64::from(support.middle[0]) - 0.5 * f64::from(support.size[0])))
        .max(0.0);
        let oy = ((f64::from(top.middle[1]) + 0.5 * f64::from(top.size[1]))
            .min(f64::from(support.middle[1]) + 0.5 * f64::from(support.size[1]))
            - (f64::from(top.middle[1]) - 0.5 * f64::from(top.size[1]))
                .max(f64::from(support.middle[1]) - 0.5 * f64::from(support.size[1])))
        .max(0.0);
        return ((ox * oy) / top_area).clamp(0.0, 1.0);
    }
    let clip_rect = xy_polygon(support);
    let mut poly = xy_polygon(top).to_vec();
    for i in 0..4 {
        poly = clip_polygon(&poly, clip_rect[i], clip_rect[(i + 1) % 4]);
        if poly.is_empty() {
            return 0.0;
        }
    }
    (polygon_area(&poly) / top_area).clamp(0.0, 1.0)
}

/// Separating-axis penetration depth (in metres) between two Z-rotated boxes, or 0.0 if separated.
pub fn box_overlap_depth(a: &WorldBox, b: &WorldBox) -> f64 {
    let (lo_a, hi_a) = world_box_aabb(a);
    let (lo_b, hi_b) = world_box_aabb(b);
    let mut min_depth = hi_a[2].min(hi_b[2]) - lo_a[2].max(lo_b[2]);
    if min_depth <= 0.0 {
        return 0.0;
    }

    let pa = xy_polygon(a);
    let pb = xy_polygon(b);

    for poly in [&pa, &pb] {
        for edge in 0..2 {
            let p0 = poly[edge];
            let p1 = poly[edge + 1];
            let dx = p1[0] - p0[0];
            let dy = p1[1] - p0[1];
            let len = dx.hypot(dy);
            if len <= 1e-12 {
                continue;
            }
            let nx = -dy / len;
            let ny = dx / len;
            let proj = |pts: &[[f64; 2]; 4]| -> (f64, f64) {
                let mut lo = f64::INFINITY;
                let mut hi = f64::NEG_INFINITY;
                for p in pts {
                    let v = p[0] * nx + p[1] * ny;
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
                (lo, hi)
            };
            let (a0, a1) = proj(&pa);
            let (b0, b1) = proj(&pb);
            let d = a1.min(b1) - a0.max(b0);
            if d <= 0.0 {
                return 0.0;
            }
            min_depth = min_depth.min(d);
        }
    }
    min_depth.max(0.0)
}

/// Ray-OBB slab intersection test for sightline occlusion checks in `probe`.
/// Returns `true` if segment `origin -> target` hits `blocker` strictly before `target`.
pub(crate) fn segment_hits_box(origin: Vec3, target: Vec3, blocker: &WorldBox) -> bool {
    let rel_origin = rotate_back(blocker.turn, sub(origin, blocker.middle));
    let rel_dir = rotate_back(blocker.turn, sub(target, origin));
    let half = [
        blocker.size[0] * 0.5,
        blocker.size[1] * 0.5,
        blocker.size[2] * 0.5,
    ];
    let mut tmin = 0.0_f64;
    let mut tmax = 0.999_f64;
    for i in 0..3 {
        let o = f64::from(rel_origin[i]);
        let d = f64::from(rel_dir[i]);
        let h = f64::from(half[i]);
        if d.abs() < 1e-12 {
            if o < -h || o > h {
                return false;
            }
        } else {
            let mut t0 = (-h - o) / d;
            let mut t1 = (h - o) / d;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmin > tmax {
                return false;
            }
        }
    }
    tmin < tmax && tmax > 1e-6 && tmin < 0.999
}
