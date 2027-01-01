//! Probe without pictures (`docs/AGENT_WORKFLOW.md`, section 6).
//!
//! Answers by numbers alone whether an object or group is in frame, what share of its box lies
//! inside the frame, where it stands, what might cover it, and how tall it is compared to other
//! objects. Over a time range or shot, samples every frame and reports the worst time along with
//! the first and last bad frame. `covered` and `contrast` remain `null` with `"needs --picture"`.

use crate::camera::{ScreenBox, project_boxes_camera};
use crate::scale::{footprint_overlap_share, segment_hits_box, world_box_aabb};
use crate::solve::{SolvedLayout, nearest_names};
use crate::surface::{SurfaceSampler, SurfaceTarget};
use rendom_core::math::{dot, sub};
use rendom_core::{Camera, Error, Failure, FilmTime, FrameRate, Name, Strikes, Tick, When};
use rendom_scene::{Film, FrameState, Scene, WorldBox, state_at};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Reason string returned whenever picture-only fields (`covered`, `contrast`) are `null`.
pub const NULL_BECAUSE_NO_PICTURE: &str = "needs --picture";

/// Framing status of an object or group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InFrame {
    /// Entire projected screen box lies inside `[0, 100] x [0, 100]`.
    Yes,
    /// Part of the projected screen box lies inside `[0, 100] x [0, 100]`.
    Part,
    /// Completely outside `[0, 100] x [0, 100]` or behind the camera.
    No,
    /// Nobody can say without the card: see [`ObjectProbe::known_only_on_the_card`].
    Unknown,
}

/// Probe result for one object or group at one moment (`docs/AGENT_WORKFLOW.md`, section 6).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObjectProbe {
    /// Human-readable time label (e.g. `"light.on"` or `"1.200s"`).
    pub at: String,
    /// Exact tick probed.
    pub tick: Tick,
    /// Frame number (`None` when probed without a frame rate).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame: Option<i64>,
    /// Whether the thing is inside the frame.
    pub in_frame: InFrame,
    /// Share (`0.0..=1.0`) of the projected screen box area inside `[0, 100] x [0, 100]`.
    pub inside_share: f64,
    /// Projected screen box in points (`None` if any corner is behind the camera).
    pub screen: Option<ScreenBox>,
    /// Depth of the box centre along the camera view axis in metres.
    pub depth_m: f64,
    /// Name of the supporting surface below the object, if any.
    pub stands_on: Option<Name>,
    /// Vertical gap in metres to `stands_on` (`0.0` means flush contact).
    pub gap_m: Option<f64>,
    /// True covered share: always `None` (`null`) without `--picture`.
    pub covered: Option<f64>,
    /// Candidate blockers whose boxes intersect sightlines to this target.
    pub maybe_covered_by: Vec<Name>,
    /// Full `[width, depth, height]` in scene metres.
    pub size_m: [f32; 3],
    /// Height ratio against notable comparison objects (e.g. `{"main_tower": 0.175}`).
    pub as_high_as: BTreeMap<Name, f64>,
    /// Foreground-background contrast: always `None` (`null`) without `--picture`.
    pub contrast: Option<f64>,
    /// Explains why `covered` and `contrast` are `null`.
    pub null_because: String,
    /// Objects whose place is known only on the card, because an operator of the film moves them.
    /// If the target is one of them, `in_frame` is `unknown` and its numbers are zero or `null`;
    /// the others were left out of `stands_on` and `maybe_covered_by`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub known_only_on_the_card: Vec<Name>,
    /// Suggested next commands when something is out of frame or floating.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub next: Vec<String>,
}

/// Probe summary over a time range or shot for one object or group.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RangeProbe {
    /// Worst moment in the range (lowest `inside_share`, breaking ties by furthest off-screen).
    pub worst: ObjectProbe,
    /// First frame in the range where `in_frame != InFrame::Yes`, if any.
    pub first_bad_frame: Option<i64>,
    /// Tick of the first bad frame.
    pub first_bad_tick: Option<Tick>,
    /// Last frame in the range where `in_frame != InFrame::Yes`, if any.
    pub last_bad_frame: Option<i64>,
    /// Tick of the last bad frame.
    pub last_bad_tick: Option<Tick>,
    /// Total number of frames where `in_frame != InFrame::Yes`.
    pub bad_frames: usize,
    /// Frames in which the place is known only on the card; they count neither as good nor as bad.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub unknown_frames: usize,
    /// Total number of frames sampled.
    pub total_frames: usize,
}

fn is_zero(count: &usize) -> bool {
    *count == 0
}

/// Resolves default probe targets when the caller passes an empty list:
/// every object with `class == "person"` plus every object or group wanted by the camera.
pub fn default_probe_targets(layout: &SolvedLayout) -> Vec<Name> {
    let mut out = Vec::new();
    for o in &layout.scene.objects {
        if o.class == "person" && !out.contains(&o.name) {
            out.push(o.name.clone());
        }
    }
    for sub in &layout.wanted_subjects {
        if !out.contains(sub) {
            out.push(sub.clone());
        }
    }
    out
}

/// Probes one or more named objects/groups in a [`SolvedLayout`] at a [`When`] time.
/// If `names` is empty, uses [`default_probe_targets`].
pub fn probe_at(
    layout: &SolvedLayout,
    strikes: &Strikes,
    when: &When,
    at_label: Option<&str>,
    rate: Option<FrameRate>,
    names: &[&str],
) -> Result<BTreeMap<Name, ObjectProbe>, Error> {
    probe_at_with_surfaces(layout, strikes, when, at_label, rate, names, None)
}

/// Same as [`probe_at`], using `surfaces` to report true `gap_m` against sculpted meshes/copies.
pub fn probe_at_with_surfaces(
    layout: &SolvedLayout,
    strikes: &Strikes,
    when: &When,
    at_label: Option<&str>,
    rate: Option<FrameRate>,
    names: &[&str],
    surfaces: Option<&dyn SurfaceSampler>,
) -> Result<BTreeMap<Name, ObjectProbe>, Error> {
    let tick = when.resolve(strikes)?;
    let label = at_label
        .map(str::to_owned)
        .unwrap_or_else(|| format_when(when, tick));
    let state = state_at(&layout.scene, strikes, tick)?;
    probe_layout_state(layout, &state, &label, rate, names, surfaces)
}

/// Probes the already resolved state of a ready film using the layout's entity names.
pub fn probe_layout_state(
    layout: &SolvedLayout,
    state: &FrameState,
    label: &str,
    rate: Option<FrameRate>,
    names: &[&str],
    surfaces: Option<&dyn SurfaceSampler>,
) -> Result<BTreeMap<Name, ObjectProbe>, Error> {
    let targets = resolve_targets(&layout.scene, Some(layout), names)?;
    let frame = rate.map(|r| r.tick_to_frame(state.tick));
    let aspect = aspect_of(&layout.scene);

    let mut out = BTreeMap::new();
    for name in targets {
        let probe = probe_entity_in_state(
            &layout.scene,
            Some(layout),
            state,
            &name,
            label,
            frame,
            aspect,
            surfaces,
        );
        out.insert(name, probe);
    }
    Ok(out)
}

/// Probes one or more named objects/groups in a plain [`Scene`] at a [`Tick`].
pub fn probe_scene_at(
    scene: &Scene,
    strikes: &Strikes,
    tick: Tick,
    at_label: Option<&str>,
    rate: Option<FrameRate>,
    names: &[&str],
) -> Result<BTreeMap<Name, ObjectProbe>, Error> {
    probe_scene_at_with_surfaces(scene, strikes, tick, at_label, rate, names, None)
}

/// Same as [`probe_scene_at`], using `surfaces` to report true `gap_m` against sculpted supports.
pub fn probe_scene_at_with_surfaces(
    scene: &Scene,
    strikes: &Strikes,
    tick: Tick,
    at_label: Option<&str>,
    rate: Option<FrameRate>,
    names: &[&str],
    surfaces: Option<&dyn SurfaceSampler>,
) -> Result<BTreeMap<Name, ObjectProbe>, Error> {
    let label = at_label
        .map(str::to_owned)
        .unwrap_or_else(|| format!("{:.3}s", tick.seconds()));
    let targets = resolve_targets(scene, None, names)?;
    let state = state_at(scene, strikes, tick)?;
    let frame = rate.map(|r| r.tick_to_frame(tick));
    let aspect = aspect_of(scene);

    let mut out = BTreeMap::new();
    for name in targets {
        let probe =
            probe_entity_in_state(scene, None, &state, &name, &label, frame, aspect, surfaces);
        out.insert(name, probe);
    }
    Ok(out)
}

/// Probes every frame of a shot in a [`SolvedLayout`].
pub fn probe_shot(
    layout: &SolvedLayout,
    time: &FilmTime,
    shot_name: &str,
    names: &[&str],
) -> Result<BTreeMap<Name, RangeProbe>, Error> {
    probe_shot_with_surfaces(layout, time, shot_name, names, None)
}

/// Same as [`probe_shot`], using `surfaces` to report true `gap_m` against sculpted supports.
pub fn probe_shot_with_surfaces(
    layout: &SolvedLayout,
    time: &FilmTime,
    shot_name: &str,
    names: &[&str],
    surfaces: Option<&dyn SurfaceSampler>,
) -> Result<BTreeMap<Name, RangeProbe>, Error> {
    let shot = named_shot(&layout.scene, shot_name)?;
    let from = shot.from.resolve(&time.strikes)?;
    let to = shot.to.resolve(&time.strikes)?;
    probe_range_internal(&layout.scene, Some(layout), time, from, to, names, surfaces,
        |tick| state_at(&layout.scene, &time.strikes, tick))
}

/// Probes every frame of the named shot using the performance of a ready film.
pub fn probe_film_shot(
    film: Film<'_>,
    layout: Option<&SolvedLayout>,
    shot_name: &str,
    names: &[&str],
    surfaces: Option<&dyn SurfaceSampler>,
) -> Result<BTreeMap<Name, RangeProbe>, Error> {
    let shot = named_shot(film.scene, shot_name)?;
    let from = shot.from.resolve(&film.time.strikes)?;
    let to = shot.to.resolve(&film.time.strikes)?;
    probe_film_range(film, layout, from, to, names, surfaces)
}

fn named_shot<'a>(scene: &'a Scene, shot_name: &str) -> Result<&'a rendom_scene::Shot, Error> {
    scene
        .shots
        .iter()
        .find(|s| s.name.as_str() == shot_name)
        .ok_or_else(|| {
            let known = scene.shots.iter().map(|s| s.name.as_str());
            let near = nearest_names(shot_name, known, 5);
            Error::new(
                Failure::NotFound,
                "scene.unknown_name",
                format!("no shot \"{shot_name}\"; nearest: {}", near.join(", ")),
                "rendom scene show",
            )
        })
}

/// Probes every frame across `[from, to)` on a [`SolvedLayout`].
pub fn probe_range(
    layout: &SolvedLayout,
    time: &FilmTime,
    from: &When,
    to: &When,
    names: &[&str],
) -> Result<BTreeMap<Name, RangeProbe>, Error> {
    probe_range_with_surfaces(layout, time, from, to, names, None)
}

/// Same as [`probe_range`], using `surfaces` to report true `gap_m` against sculpted supports.
pub fn probe_range_with_surfaces(
    layout: &SolvedLayout,
    time: &FilmTime,
    from: &When,
    to: &When,
    names: &[&str],
    surfaces: Option<&dyn SurfaceSampler>,
) -> Result<BTreeMap<Name, RangeProbe>, Error> {
    let from_tick = from.resolve(&time.strikes)?;
    let to_tick = to.resolve(&time.strikes)?;
    probe_range_internal(
        &layout.scene,
        Some(layout),
        time,
        from_tick,
        to_tick,
        names,
        surfaces,
        |tick| state_at(&layout.scene, &time.strikes, tick),
    )
}

/// Probes every frame across `[from, to)` on a plain [`Scene`].
pub fn probe_scene_range(
    scene: &Scene,
    time: &FilmTime,
    from: Tick,
    to: Tick,
    names: &[&str],
) -> Result<BTreeMap<Name, RangeProbe>, Error> {
    probe_scene_range_with_surfaces(scene, time, from, to, names, None)
}

/// Same as [`probe_scene_range`], using `surfaces` to report true `gap_m` against sculpted supports.
pub fn probe_scene_range_with_surfaces(
    scene: &Scene,
    time: &FilmTime,
    from: Tick,
    to: Tick,
    names: &[&str],
    surfaces: Option<&dyn SurfaceSampler>,
) -> Result<BTreeMap<Name, RangeProbe>, Error> {
    probe_range_internal(scene, None, time, from, to, names, surfaces,
        |tick| state_at(scene, &time.strikes, tick))
}

/// Probes an interval of a ready film through its snapshot.
pub fn probe_film_range(
    film: Film<'_>,
    layout: Option<&SolvedLayout>,
    from: Tick,
    to: Tick,
    names: &[&str],
    surfaces: Option<&dyn SurfaceSampler>,
) -> Result<BTreeMap<Name, RangeProbe>, Error> {
    probe_range_internal(film.scene, layout, film.time, from, to, names, surfaces, |tick| film.state_at(tick))
}

fn probe_range_internal(
    scene: &Scene,
    layout: Option<&SolvedLayout>,
    time: &FilmTime,
    from: Tick,
    to: Tick,
    names: &[&str],
    surfaces: Option<&dyn SurfaceSampler>,
    state_at: impl Fn(Tick) -> Result<FrameState, Error>,
) -> Result<BTreeMap<Name, RangeProbe>, Error> {
    if to <= from {
        return Err(Error::new(
            Failure::Refused,
            "clock.outside",
            format!(
                "empty range {:.3}s..{:.3}s (end must be after start)",
                from.seconds(),
                to.seconds()
            ),
            "give a range where end is later than start",
        ));
    }

    let targets = resolve_targets(scene, layout, names)?;
    let aspect = aspect_of(scene);

    // Build exact frame sequence covering [from, to) using FrameRate::tick_to_frame / frame_to_tick.
    let first_frame = time.rate.tick_to_frame(from);
    let mut frames: Vec<(i64, Tick)> = Vec::new();
    let mut f = first_frame;
    loop {
        let tick = time.rate.frame_to_tick(f);
        if tick >= to {
            break;
        }
        if tick >= from {
            frames.push((f, tick));
        }
        f += 1;
    }
    if frames.is_empty() {
        frames.push((first_frame, from));
    }

    struct Acc {
        worst: Option<ObjectProbe>,
        first_bad_frame: Option<i64>,
        first_bad_tick: Option<Tick>,
        last_bad_frame: Option<i64>,
        last_bad_tick: Option<Tick>,
        bad_frames: usize,
        unknown_frames: usize,
        total_frames: usize,
    }

    let mut accs: BTreeMap<Name, Acc> = targets
        .iter()
        .map(|n| {
            (
                n.clone(),
                Acc {
                    worst: None,
                    first_bad_frame: None,
                    first_bad_tick: None,
                    last_bad_frame: None,
                    last_bad_tick: None,
                    bad_frames: 0,
                    unknown_frames: 0,
                    total_frames: 0,
                },
            )
        })
        .collect();

    for (frame_num, tick) in frames {
        let state = state_at(tick)?;
        let label = format!("{:.3}s", tick.seconds());
        for name in &targets {
            let sample = probe_entity_in_state(
                scene,
                layout,
                &state,
                name,
                &label,
                Some(frame_num),
                aspect,
                surfaces,
            );
            let acc = accs.get_mut(name).unwrap();
            acc.total_frames += 1;
            if sample.in_frame == InFrame::Unknown {
                acc.unknown_frames += 1;
            } else if sample.in_frame != InFrame::Yes {
                acc.bad_frames += 1;
                if acc.first_bad_frame.is_none() {
                    acc.first_bad_frame = Some(frame_num);
                    acc.first_bad_tick = Some(tick);
                }
                acc.last_bad_frame = Some(frame_num);
                acc.last_bad_tick = Some(tick);
            }
            let is_worse = match &acc.worst {
                None => true,
                Some(prev) => worse_than(&sample, prev),
            };
            if is_worse {
                acc.worst = Some(sample);
            }
        }
    }

    let mut out = BTreeMap::new();
    for (name, acc) in accs {
        out.insert(
            name,
            RangeProbe {
                worst: acc.worst.expect("at least one frame sampled"),
                first_bad_frame: acc.first_bad_frame,
                first_bad_tick: acc.first_bad_tick,
                last_bad_frame: acc.last_bad_frame,
                last_bad_tick: acc.last_bad_tick,
                bad_frames: acc.bad_frames,
                unknown_frames: acc.unknown_frames,
                total_frames: acc.total_frames,
            },
        );
    }
    Ok(out)
}

/// True when `a` is strictly worse in framing than `b`.
fn worse_than(a: &ObjectProbe, b: &ObjectProbe) -> bool {
    // A moment nobody can judge says nothing: any other one is taken before it.
    let unknown = [a, b].map(|probe| probe.in_frame == InFrame::Unknown);
    if unknown != [false; 2] {
        return unknown == [false, true];
    }
    // 1. Lower inside_share is worse.
    if (a.inside_share - b.inside_share).abs() > 1e-6 {
        return a.inside_share < b.inside_share;
    }
    // 2. Further outside `[0, 100]` is worse (e.g. x=111.8 vs x=104.3 when both have inside_share=0).
    let ea = offscreen_excess(a.screen);
    let eb = offscreen_excess(b.screen);
    if (ea - eb).abs() > 1e-6 {
        return ea > eb;
    }
    false
}

fn offscreen_excess(screen: Option<ScreenBox>) -> f64 {
    let Some(s) = screen else {
        return f64::INFINITY;
    };
    let mut ex = 0.0_f64;
    if s.x0 < 0.0 {
        ex = ex.max(-s.x0);
    }
    if s.x1 > 100.0 {
        ex = ex.max(s.x1 - 100.0);
    }
    if s.y0 < 0.0 {
        ex = ex.max(-s.y0);
    }
    if s.y1 > 100.0 {
        ex = ex.max(s.y1 - 100.0);
    }
    ex
}

fn resolve_targets(
    scene: &Scene,
    layout: Option<&SolvedLayout>,
    names: &[&str],
) -> Result<Vec<Name>, Error> {
    if names.is_empty() {
        if let Some(l) = layout {
            let defaults = default_probe_targets(l);
            if !defaults.is_empty() {
                return Ok(defaults);
            }
        } else {
            let persons: Vec<Name> = scene
                .objects
                .iter()
                .filter(|o| o.class == "person")
                .map(|o| o.name.clone())
                .collect();
            if !persons.is_empty() {
                return Ok(persons);
            }
        }
        return Ok(scene.objects.iter().map(|o| o.name.clone()).collect());
    }

    let known: Vec<&str> = scene
        .objects
        .iter()
        .map(|o| o.name.as_str())
        .chain(scene.groups.iter().map(|g| g.name.as_str()))
        .collect();

    let mut out = Vec::with_capacity(names.len());
    for &raw in names {
        if let Some(found) = scene
            .objects
            .iter()
            .map(|o| &o.name)
            .chain(scene.groups.iter().map(|g| &g.name))
            .find(|n| n.as_str() == raw)
        {
            out.push(found.clone());
        } else {
            let near = nearest_names(raw, known.iter().copied(), 5);
            return Err(Error::new(
                Failure::NotFound,
                "scene.unknown_name",
                format!("no object or group \"{raw}\"; nearest: {}", near.join(", ")),
                "rendom scene show",
            ));
        }
    }
    Ok(out)
}

fn entity_member_names(scene: &Scene, layout: Option<&SolvedLayout>, name: &Name) -> Vec<Name> {
    if let Some(l) = layout
        && let Some(ms) = l.group_members.get(name)
    {
        return ms.clone();
    }
    if scene.groups.iter().any(|g| &g.name == name) {
        let mut out = Vec::new();
        let mut stack = vec![name.clone()];
        let mut visited = BTreeSet::new();
        while let Some(cur) = stack.pop() {
            if !visited.insert(cur.clone()) {
                continue;
            }
            if let Some(g) = scene.groups.iter().find(|g| g.name == cur) {
                for m in &g.members {
                    if scene.groups.iter().any(|gg| &gg.name == m) {
                        stack.push(m.clone());
                    } else if !out.contains(m) {
                        out.push(m.clone());
                    }
                }
            }
        }
        return out;
    }
    vec![name.clone()]
}

#[allow(clippy::too_many_arguments)]
fn probe_entity_in_state(
    scene: &Scene,
    layout: Option<&SolvedLayout>,
    state: &FrameState,
    name: &Name,
    at_label: &str,
    frame: Option<i64>,
    aspect: f32,
    surfaces: Option<&dyn SurfaceSampler>,
) -> ObjectProbe {
    let members = entity_member_names(scene, layout, name);
    let member_set: BTreeSet<&Name> = members.iter().collect();
    let boxes: Vec<WorldBox> = members
        .iter()
        .filter_map(|m| state.object(m.as_str())?.space().ok())
        .collect();
    let known_only_on_the_card: Vec<Name> = state
        .objects
        .iter()
        .filter(|os| os.space().is_err())
        .map(|os| os.name.clone())
        .collect();
    if known_only_on_the_card.iter().any(|n| member_set.contains(n)) {
        return ObjectProbe {
            at: at_label.to_owned(),
            tick: state.tick,
            frame,
            in_frame: InFrame::Unknown,
            inside_share: 0.0,
            screen: None,
            depth_m: 0.0,
            stands_on: None,
            gap_m: None,
            covered: None,
            maybe_covered_by: Vec::new(),
            size_m: [0.0; 3],
            as_high_as: BTreeMap::new(),
            contrast: None,
            null_because: "known only on the card".to_owned(),
            known_only_on_the_card,
            next: vec!["draw the frame, or ask for a moment after a stop or strike".to_owned()],
        };
    }

    // Combined AABB and size.
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for wb in &boxes {
        let (blo, bhi) = world_box_aabb(wb);
        for i in 0..3 {
            lo[i] = lo[i].min(blo[i]);
            hi[i] = hi[i].max(bhi[i]);
        }
    }
    let size_m = if boxes.len() == 1 {
        boxes[0].size
    } else if lo[0].is_finite() {
        [
            (hi[0] - lo[0]) as f32,
            (hi[1] - lo[1]) as f32,
            (hi[2] - lo[2]) as f32,
        ]
    } else {
        [0.0; 3]
    };

    let mid = if lo[0].is_finite() {
        [
            (0.5 * (lo[0] + hi[0])) as f32,
            (0.5 * (lo[1] + hi[1])) as f32,
            (0.5 * (lo[2] + hi[2])) as f32,
        ]
    } else {
        [0.0; 3]
    };
    let [_r, forward, _u] = state.camera.axes();
    let depth_m = f64::from(dot(sub(mid, state.camera.pos), forward));

    // Screen box, inside_share, and in_frame.
    let screen = project_boxes_camera(&boxes, &state.camera, aspect);
    let (in_frame, inside_share) = classify_framing(&boxes, screen, &state.camera, aspect);

    // Contact: stands_on and gap_m.
    let (stands_on, gap_m) =
        find_support(scene, layout, state, name, &member_set, &boxes, lo, surfaces);

    // Candidate blockers via ray-OBB sampling (matching trial.py's 5x9 grid, reporting names only).
    let maybe_covered_by = candidate_blockers(&boxes, state, &member_set);

    // Height comparison `as_high_as`: compare against tallest non-stage other object (and person).
    let mut as_high_as = BTreeMap::new();
    let my_h = f64::from(size_m[2]);
    if my_h > 0.0 {
        let mut tallest: Option<(&Name, f64)> = None;
        for o in &scene.objects {
            if member_set.contains(&o.name) || o.class == "stage" {
                continue;
            }
            let h = f64::from(o.size[2]);
            if h > 0.0 && tallest.is_none_or(|(_, th)| h > th) {
                tallest = Some((&o.name, h));
            }
        }
        if let Some((tname, th)) = tallest {
            as_high_as.insert(tname.clone(), my_h / th);
        }
        // If target is not a person, also compare against any person in the scene.
        let is_person = scene
            .object(name.as_str())
            .is_some_and(|o| o.class == "person");
        if !is_person
            && let Some(p) = scene.objects.iter().find(|o| o.class == "person" && o.size[2] > 0.0)
        {
            as_high_as.insert(p.name.clone(), my_h / f64::from(p.size[2]));
        }
    }

    // Actionable next steps when out of frame or floating.
    let mut next = Vec::new();
    if in_frame != InFrame::Yes {
        if layout.is_some_and(|l| l.screen_placed.contains(name)) {
            next.push(format!("rendom scene set {name}.screen.x 82 --dry-run"));
        } else {
            next.push(format!(
                "adjust camera or move {name} back inside the frame (0..100 points)"
            ));
        }
    }
    let obj_sink = layout.and_then(|l| l.sink.get(name).copied()).unwrap_or(0.0);
    if let Some(gap) = gap_m
        && (gap + obj_sink).abs() > 0.01 + 1e-6
    {
        next.push(format!("rendom scene set {name}.lift 0 --dry-run"));
    }

    ObjectProbe {
        at: at_label.to_owned(),
        tick: state.tick,
        frame,
        in_frame,
        inside_share,
        screen,
        depth_m,
        stands_on,
        gap_m,
        covered: None,
        maybe_covered_by,
        size_m,
        as_high_as,
        contrast: None,
        null_because: NULL_BECAUSE_NO_PICTURE.to_owned(),
        known_only_on_the_card,
        next,
    }
}

fn classify_framing(
    boxes: &[WorldBox],
    screen: Option<ScreenBox>,
    camera: &Camera,
    aspect: f32,
) -> (InFrame, f64) {
    if let Some(s) = screen {
        let w = (s.x1 - s.x0).max(0.0);
        let h = (s.y1 - s.y0).max(0.0);
        let area = w * h;
        let iw = (s.x1.min(100.0) - s.x0.max(0.0)).max(0.0);
        let ih = (s.y1.min(100.0) - s.y0.max(0.0)).max(0.0);
        let share = if area > 1e-12 {
            ((iw * ih) / area).clamp(0.0, 1.0)
        } else if s.x0 >= 0.0 && s.x1 <= 100.0 && s.y0 >= 0.0 && s.y1 <= 100.0 {
            1.0
        } else {
            0.0
        };
        let status = if s.x0 >= 0.0 && s.y0 >= 0.0 && s.x1 <= 100.0 && s.y1 <= 100.0 {
            InFrame::Yes
        } else if share <= 0.0 {
            InFrame::No
        } else {
            InFrame::Part
        };
        return (status, share);
    }

    // Some corners were behind the camera: check if any corner projects inside the frame.
    let mut inside_count = 0usize;
    let mut total = 0usize;
    for b in boxes {
        for c in b.corners() {
            total += 1;
            if let Some(([sx, sy], _)) = camera.screen(c, aspect)
                && (0.0..=1.0).contains(&sx)
                && (0.0..=1.0).contains(&sy)
            {
                inside_count += 1;
            }
        }
    }
    if inside_count == 0 {
        (InFrame::No, 0.0)
    } else {
        (InFrame::Part, inside_count as f64 / total.max(1) as f64)
    }
}

#[allow(clippy::too_many_arguments)]
fn find_support(
    scene: &Scene,
    layout: Option<&SolvedLayout>,
    state: &FrameState,
    name: &Name,
    member_set: &BTreeSet<&Name>,
    boxes: &[WorldBox],
    lo: [f64; 3],
    surfaces: Option<&dyn SurfaceSampler>,
) -> (Option<Name>, Option<f64>) {
    if boxes.is_empty() {
        return (None, None);
    }
    if scene
        .object(name.as_str())
        .is_some_and(|o| o.class == "stage")
    {
        return (None, None);
    }

    let primary = boxes[0];
    let cx = f64::from(primary.middle[0]);
    let cy = f64::from(primary.middle[1]);
    let support_top = |obj_name: &Name, space: &WorldBox| -> Option<f64> {
        if let Some(sampler) = surfaces
            && let Some(obj) = scene.object(obj_name.as_str())
        {
            let target = SurfaceTarget::from_world_box(obj, space);
            if sampler.is_surface(&target) {
                return sampler.height_at(&target, cx, cy);
            }
        }
        Some(world_box_aabb(space).1[2])
    };

    // Prefer declared `on` target if present.
    if let Some(l) = layout
        && let Some(on_name) = l.stands_on.get(name)
    {
        if let Some(os) = state.object(on_name.as_str()) {
            let gap = os.space().ok().map(|space| {
                let top = support_top(on_name, &space)
                    .unwrap_or_else(|| world_box_aabb(&space).1[2]);
                lo[2] - top
            });
            return (Some(on_name.clone()), gap);
        }
        if let Some(members) = l.group_members.get(on_name) {
            let mut best_top: Option<f64> = None;
            for m in members {
                if let Some(os) = state.object(m.as_str())
                    && let Ok(space) = os.space()
                    && let Some(top) = support_top(m, &space)
                {
                    best_top = Some(best_top.map_or(top, |b| b.max(top)));
                }
            }
            if let Some(top) = best_top {
                return (Some(on_name.clone()), Some(lo[2] - top));
            }
        }
    }

    let mut best: Option<(f64, f64, Name)> = None;
    for os in &state.objects {
        if member_set.contains(&os.name) {
            continue;
        }
        // Whoever is left out here stands in `known_only_on_the_card`.
        let Ok(space) = os.space() else { continue };
        let share = footprint_overlap_share(&primary, &space);
        if share > 1e-6 {
            let Some(top) = support_top(&os.name, &space) else {
                continue;
            };
            let gap = lo[2] - top;
            if best.as_ref().is_none_or(|(bg, _, _)| gap.abs() < *bg) {
                best = Some((gap.abs(), gap, os.name.clone()));
            }
        }
    }
    match best {
        Some((_, gap, sup)) => (Some(sup), Some(gap)),
        None => (None, None),
    }
}

fn candidate_blockers(
    target_boxes: &[WorldBox],
    state: &FrameState,
    target_members: &BTreeSet<&Name>,
) -> Vec<Name> {
    if target_boxes.is_empty() {
        return Vec::new();
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for wb in target_boxes {
        let (blo, bhi) = world_box_aabb(wb);
        for i in 0..3 {
            lo[i] = lo[i].min(blo[i]);
            hi[i] = hi[i].max(bhi[i]);
        }
    }

    let mut blockers = BTreeSet::new();
    let cam_pos = state.camera.pos;
    let mid_y = (0.5 * (lo[1] + hi[1])) as f32;

    for ix in 0..5 {
        let fx = 0.1 + 0.8 * (ix as f64 / 4.0);
        let qx = (lo[0] + fx * (hi[0] - lo[0])) as f32;
        for iz in 0..9 {
            let fz = 0.05 + 0.9 * (iz as f64 / 8.0);
            let qz = (lo[2] + fz * (hi[2] - lo[2])) as f32;
            let q = [qx, mid_y, qz];
            for other in &state.objects {
                if target_members.contains(&other.name) || blockers.contains(&other.name) {
                    continue;
                }
                let space = other.space();
                if space.is_ok_and(|space| segment_hits_box(cam_pos, q, &space)) {
                    blockers.insert(other.name.clone());
                }
            }
        }
    }
    blockers.into_iter().collect()
}

fn aspect_of(scene: &Scene) -> f32 {
    if scene.frame[1] > 0 {
        scene.frame[0] as f32 / scene.frame[1] as f32
    } else {
        9.0 / 16.0
    }
}

fn format_when(when: &When, tick: Tick) -> String {
    match &when.strike {
        Some(name) if when.plus == Tick(0) => name.to_string(),
        Some(name) => format!("{name}{:+}", when.plus.seconds()),
        None => format!("{:.3}s", tick.seconds()),
    }
}
