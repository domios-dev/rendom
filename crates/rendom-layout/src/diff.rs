//! "What moved": compares two solved scenes and lists every named object whose place, size, yaw,
//! or screen box changed, and why (`docs/AGENT_WORKFLOW.md`, sections 4 and 7).

use crate::camera::{ScreenBox, project_boxes_camera};
use crate::scale::object_world_box;
use crate::solve::{SolvedLayout, camera_at_tick};
use rendom_core::{Camera, Error, Name, Strikes, Tick};
use rendom_scene::Object;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// World position / size difference threshold (0.5 mm).
const WORLD_EPS: f32 = 5e-4;
/// Yaw difference threshold (0.01 deg).
const YAW_EPS: f32 = 1e-2;
/// Screen box difference threshold (0.05 point).
const SCREEN_EPS: f64 = 0.05;

/// One object that changed between two solved scenes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MovedObject {
    /// Object name.
    pub name: Name,
    /// `[before, after]` world middle, if changed by more than 0.5 mm.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub place: Option<([f32; 3], [f32; 3])>,
    /// `[before, after]` full size, if changed by more than 0.5 mm.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<([f32; 3], [f32; 3])>,
    /// `[before, after]` yaw in degrees, if changed by more than 0.01 deg.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yaw: Option<(f32, f32)>,
    /// `[before, after]` pitch in degrees, if changed by more than 0.01 deg.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pitch: Option<(f32, f32)>,
    /// `[before, after]` roll in degrees, if changed by more than 0.01 deg.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roll: Option<(f32, f32)>,
    /// `[before, after]` screen box `[x0, y0, x1, y1]`, if changed by more than 0.05 points.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen: Option<([f64; 4], [f64; 4])>,
    /// `[before, after]` screen X midpoint, if screen X changed by more than 0.05 points.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_x: Option<(f64, f64)>,
    /// Why this object moved (e.g. `"person.screen"`, `"right_of hall"`, `"centre_x base"`, `"camera"`).
    pub because: String,
}

impl MovedObject {
    /// True if its 3D place, size or rotation changed in the world.
    pub fn world_moved(&self) -> bool {
        self.place.is_some()
            || self.size.is_some()
            || self.yaw.is_some()
            || self.pitch.is_some()
            || self.roll.is_some()
    }

    /// True if only its screen box changed (while staying still in 3D).
    pub fn screen_only(&self) -> bool {
        !self.world_moved() && self.screen.is_some()
    }
}

/// Complete diff of two solved scenes at one moment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneDiff {
    /// Every named object that changed place, size, yaw, or screen box, and no other.
    pub moved: Vec<MovedObject>,
    /// Objects added in `after`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub added: Vec<Name>,
    /// Objects removed from `before`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub removed: Vec<Name>,
    /// True if the camera position, target, or vfov changed at the compared time.
    pub camera_moved: bool,
}

impl SceneDiff {
    /// Names of all objects in `moved` (place, size, yaw, or screen box changed).
    pub fn moved_names(&self) -> Vec<&str> {
        self.moved.iter().map(|m| m.name.as_str()).collect()
    }

    /// Names of objects whose 3D world place, size or yaw changed.
    pub fn world_moved_names(&self) -> Vec<&str> {
        self.moved
            .iter()
            .filter(|m| m.world_moved())
            .map(|m| m.name.as_str())
            .collect()
    }
}

/// Compares two solved layouts at `tick` (or the start of the first shot if `tick` is `None`).
pub fn diff_layouts(
    before: &SolvedLayout,
    after: &SolvedLayout,
    strikes: &Strikes,
    tick: Option<Tick>,
) -> Result<SceneDiff, Error> {
    let at = match tick {
        Some(t) => t,
        None => match after.scene.shots.first() {
            Some(s) => s.from.resolve(strikes)?,
            None => Tick(0),
        },
    };

    let cam_before = camera_at_tick(&before.scene.shots, strikes, at).ok();
    let cam_after = camera_at_tick(&after.scene.shots, strikes, at).ok();
    let camera_moved = match (&cam_before, &cam_after) {
        (Some(a), Some(b)) => camera_changed(a, b),
        (None, None) => false,
        _ => true,
    };

    let aspect_before = aspect_of(&before.scene);
    let aspect_after = aspect_of(&after.scene);

    let before_map: BTreeMap<&Name, &Object> = before
        .scene
        .objects
        .iter()
        .map(|o| (&o.name, o))
        .collect();
    let after_map: BTreeMap<&Name, &Object> = after
        .scene
        .objects
        .iter()
        .map(|o| (&o.name, o))
        .collect();

    let added: Vec<Name> = after_map
        .keys()
        .filter(|n| !before_map.contains_key(*n))
        .map(|n| (*n).clone())
        .collect();
    let removed: Vec<Name> = before_map
        .keys()
        .filter(|n| !after_map.contains_key(*n))
        .map(|n| (*n).clone())
        .collect();

    // First pass: detect raw per-object world changes.
    let mut world_changed: BTreeSet<Name> = BTreeSet::new();
    let mut size_changed: BTreeSet<Name> = BTreeSet::new();
    let mut yaw_changed: BTreeSet<Name> = BTreeSet::new();
    let mut place_changed: BTreeSet<Name> = BTreeSet::new();

    for (&name, &obj_a) in &after_map {
        let Some(&obj_b) = before_map.get(name) else {
            continue;
        };
        let dp = vec3_changed(obj_b.at, obj_a.at);
        let ds = vec3_changed(obj_b.size, obj_a.size);
        let dy = (obj_b.yaw - obj_a.yaw).abs() > YAW_EPS;
        let dpitch = (obj_b.pitch - obj_a.pitch).abs() > YAW_EPS;
        let droll = (obj_b.roll - obj_a.roll).abs() > YAW_EPS;
        if dp {
            place_changed.insert(name.clone());
        }
        if ds {
            size_changed.insert(name.clone());
        }
        if dy || dpitch || droll {
            yaw_changed.insert(name.clone());
        }
        if dp || ds || dy || dpitch || droll {
            world_changed.insert(name.clone());
        }
    }

    // Second pass: build moved entries with accurate `because` explanations.
    let mut moved = Vec::new();
    for (&name, &obj_a) in &after_map {
        let Some(&obj_b) = before_map.get(name) else {
            continue;
        };
        let place = place_changed
            .contains(name)
            .then_some((obj_b.at, obj_a.at));
        let size = size_changed
            .contains(name)
            .then_some((obj_b.size, obj_a.size));
        let yaw = ((obj_b.yaw - obj_a.yaw).abs() > YAW_EPS).then_some((obj_b.yaw, obj_a.yaw));
        let pitch =
            ((obj_b.pitch - obj_a.pitch).abs() > YAW_EPS).then_some((obj_b.pitch, obj_a.pitch));
        let roll =
            ((obj_b.roll - obj_a.roll).abs() > YAW_EPS).then_some((obj_b.roll, obj_a.roll));

        let sb_b = cam_before
            .as_ref()
            .and_then(|c| project_boxes_camera(&[object_world_box(obj_b)], c, aspect_before));
        let sb_a = cam_after
            .as_ref()
            .and_then(|c| project_boxes_camera(&[object_world_box(obj_a)], c, aspect_after));

        let (screen, screen_x) = match (sb_b, sb_a) {
            (Some(a), Some(b)) if screen_changed(a, b) => {
                let sx = ((a.mid_x() - b.mid_x()).abs() > SCREEN_EPS)
                    .then_some((round1(a.mid_x()), round1(b.mid_x())));
                (Some((round_box(a), round_box(b))), sx)
            }
            _ => (None, None),
        };

        if place.is_none()
            && size.is_none()
            && yaw.is_none()
            && pitch.is_none()
            && roll.is_none()
            && screen.is_none()
        {
            continue;
        }

        let turn_cause = if yaw.is_some() {
            Some("yaw")
        } else if pitch.is_some() {
            Some("pitch")
        } else if roll.is_some() {
            Some("roll")
        } else {
            None
        };
        let because = explain_cause(
            name,
            after,
            place.is_some(),
            size.is_some(),
            turn_cause,
            camera_moved,
            &world_changed,
            &size_changed,
        );

        moved.push(MovedObject {
            name: name.clone(),
            place,
            size,
            yaw,
            pitch,
            roll,
            screen,
            screen_x,
            because,
        });
    }

    Ok(SceneDiff {
        moved,
        added,
        removed,
        camera_moved,
    })
}

#[allow(clippy::too_many_arguments)]
fn explain_cause(
    name: &Name,
    after: &SolvedLayout,
    place_changed: bool,
    size_changed: bool,
    turn_cause: Option<&str>,
    camera_moved: bool,
    world_changed: &BTreeSet<Name>,
    all_size_changed: &BTreeSet<Name>,
) -> String {
    if !place_changed && !size_changed && turn_cause.is_none() {
        return "camera".to_owned();
    }

    // Screen-placed object whose X moved.
    if after.screen_placed.contains(name) && place_changed && !size_changed {
        return format!("{name}.screen");
    }

    // Check if size changed because of a size reference to another changed object.
    if size_changed {
        if let Some(deps) = after.causes.get(name) {
            for (src, label) in deps {
                if label.starts_with("size from ") && all_size_changed.contains(src) {
                    return label.clone();
                }
            }
        }
        return format!("{name}.size");
    }

    // Check if any direct placement dependency moved in the world (skip size-ref edges when size didn't change).
    if let Some(deps) = after.causes.get(name) {
        for (src, label) in deps {
            if !label.starts_with("size from ")
                && entity_in_set(src, world_changed, &after.group_members)
            {
                return label.clone();
            }
        }
    }

    // Check if this object belongs to a group with `centre_x` whose members changed size/place.
    for (gname, target) in &after.group_centres {
        if let Some(members) = after.group_members.get(gname)
            && members.contains(name)
            && members.iter().any(|m| world_changed.contains(m))
        {
            return format!("{gname}.centre_x {target}");
        }
    }

    if let Some(axis) = turn_cause {
        return format!("{name}.{axis}");
    }
    if camera_moved {
        return "camera".to_owned();
    }
    format!("{name}.at")
}

fn entity_in_set(
    name: &Name,
    set: &BTreeSet<Name>,
    group_members: &BTreeMap<Name, Vec<Name>>,
) -> bool {
    if set.contains(name) {
        return true;
    }
    group_members
        .get(name)
        .is_some_and(|ms| ms.iter().any(|m| set.contains(m)))
}

fn vec3_changed(a: [f32; 3], b: [f32; 3]) -> bool {
    (a[0] - b[0]).abs() > WORLD_EPS
        || (a[1] - b[1]).abs() > WORLD_EPS
        || (a[2] - b[2]).abs() > WORLD_EPS
}

fn camera_changed(a: &Camera, b: &Camera) -> bool {
    vec3_changed(a.pos, b.pos)
        || vec3_changed(a.target, b.target)
        || (a.vfov - b.vfov).abs() > 1e-3
        || (a.shift[0] - b.shift[0]).abs() > 1e-4
        || (a.shift[1] - b.shift[1]).abs() > 1e-4
}

fn screen_changed(a: ScreenBox, b: ScreenBox) -> bool {
    (a.x0 - b.x0).abs() > SCREEN_EPS
        || (a.y0 - b.y0).abs() > SCREEN_EPS
        || (a.x1 - b.x1).abs() > SCREEN_EPS
        || (a.y1 - b.y1).abs() > SCREEN_EPS
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn round_box(s: ScreenBox) -> [f64; 4] {
    [round1(s.x0), round1(s.y0), round1(s.x1), round1(s.y1)]
}

fn aspect_of(scene: &rendom_scene::Scene) -> f32 {
    if scene.frame[1] > 0 {
        scene.frame[0] as f32 / scene.frame[1] as f32
    } else {
        9.0 / 16.0
    }
}
