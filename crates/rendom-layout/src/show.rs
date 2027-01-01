//! Summary of `scene show` (`docs/AGENT_WORKFLOW.md`, section 7).
//!
//! Produces one compact entry per object: where it is, scene size and real size, what it stands
//! on, its screen box, any `size_reason` or `hangs` explanation, when it moves, and check warnings.

use crate::camera::project_boxes_camera;
use crate::scale::{check_layout, object_world_box};
use crate::solve::{SolvedLayout, camera_at_tick, nearest_names};
use rendom_core::{Error, Failure, Name, Strikes, Tick};
use rendom_scene::{Build, Object};
use serde::{Deserialize, Serialize};

/// One object's line in `scene show`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObjectSummary {
    /// Object name.
    pub name: Name,
    /// Size class.
    pub class: String,
    /// World middle `[x, y, z]` in scene metres.
    pub at: [f32; 3],
    /// Full `[width, depth, height]` in scene metres.
    pub size: [f32; 3],
    /// Full `[width, depth, height]` in real metres (`size * scale`).
    pub real: [f32; 3],
    /// What the object stands on, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on: Option<Name>,
    /// Screen box `[x0, y0, x1, y1]` in points (rounded to 1 decimal place), if in front of camera.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen: Option<[f64; 4]>,
    /// Motion operators attached to this object.
    pub moves: Vec<String>,
    /// Preserved `size_reason` from the object (`docs/SCALE.md`, section 4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_reason: Option<String>,
    /// Preserved `hangs` reason from the object (`docs/SCALE.md`, section 4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hangs: Option<String>,
}

/// Complete summary returned by `scene show`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneSummary {
    /// Summarized objects (all objects, or filtered to `name`).
    pub objects: Vec<ObjectSummary>,
    /// Warnings from `scene check` (e.g. `block.too_large`, `scale.compare`).
    pub warnings: Vec<Error>,
}

/// Builds the summary for `scene show [name]`.
///
/// If `filter` is `Some(name)`, returns that object or all members of that group, or
/// `scene.unknown_name` with the nearest known names.
pub fn summarize(
    layout: &SolvedLayout,
    strikes: &Strikes,
    at: Option<Tick>,
    filter: Option<&str>,
) -> Result<SceneSummary, Error> {
    let tick = match at {
        Some(t) => t,
        None => match layout.scene.shots.first() {
            Some(s) => s.from.resolve(strikes)?,
            None => Tick(0),
        },
    };
    let cam = camera_at_tick(&layout.scene.shots, strikes, tick).ok();
    let aspect = if layout.scene.frame[1] > 0 {
        layout.scene.frame[0] as f32 / layout.scene.frame[1] as f32
    } else {
        9.0 / 16.0
    };

    let selected: Vec<&Object> = match filter {
        None => layout.scene.objects.iter().collect(),
        Some(name) => {
            if let Some(obj) = layout.scene.object(name) {
                vec![obj]
            } else if let Some((_, members)) = layout
                .group_members
                .iter()
                .find(|(g, _)| g.as_str() == name)
            {
                members
                    .iter()
                    .filter_map(|m| layout.scene.object(m.as_str()))
                    .collect()
            } else {
                let known: Vec<&str> = layout
                    .scene
                    .objects
                    .iter()
                    .map(|o| o.name.as_str())
                    .chain(layout.scene.groups.iter().map(|g| g.name.as_str()))
                    .collect();
                let near = nearest_names(name, known, 5);
                return Err(Error::new(
                    Failure::NotFound,
                    "scene.unknown_name",
                    format!("no object or group \"{name}\"; nearest: {}", near.join(", ")),
                    "rendom scene show",
                ));
            }
        }
    };

    let mut objects = Vec::with_capacity(selected.len());
    for o in selected {
        let scale = layout.scales.get(&o.name).copied().unwrap_or(1.0);
        let real = [o.size[0] * scale, o.size[1] * scale, o.size[2] * scale];
        let screen = cam
            .as_ref()
            .and_then(|c| project_boxes_camera(&[object_world_box(o)], c, aspect))
            .map(|s| {
                [
                    round1(s.x0),
                    round1(s.y0),
                    round1(s.x1),
                    round1(s.y1),
                ]
            });
        let moves = describe_moves(o);
        objects.push(ObjectSummary {
            name: o.name.clone(),
            class: o.class.clone(),
            at: o.at,
            size: o.size,
            real,
            on: layout.stands_on.get(&o.name).cloned(),
            screen,
            moves,
            size_reason: o.size_reason.clone(),
            hangs: layout.hangs.get(&o.name).cloned(),
        });
    }

    let check = check_layout(layout, strikes);
    Ok(SceneSummary {
        objects,
        warnings: check.warnings,
    })
}

fn describe_moves(o: &Object) -> Vec<String> {
    let graph = match &o.build {
        Build::Solid { operators, .. }
        | Build::Letters { operators, .. }
        | Build::Mesh { operators, .. }
        | Build::Pieces { operators, .. }
        | Build::Copies { operators, .. }
        | Build::Points { operators, .. } => operators,
        Build::Field { operators, .. } => operators,
        Build::Plane | Build::Volume { .. } | Build::Water { .. } => return Vec::new(),
    };
    graph
        .nodes
        .iter()
        .map(|node| format!("{} ({})", node.name, node.operator))
        .collect()
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}
