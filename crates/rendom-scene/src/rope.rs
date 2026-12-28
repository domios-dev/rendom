//! A line of equal links drawn as copies of authored models.

use crate::{Build, Scene, WorldBox, cloth::HangLight};
use rendom_core::Name;
use rendom_core::math::{Vec3, add, rotate};
use serde::{Deserialize, Serialize};

/// A point in world metres, or a point in the axes of a named solid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum Anchor {
    World(Vec3),
    Object { object: Name, at: Vec3 },
}

impl Anchor {
    pub fn object(&self) -> Option<&Name> {
        match self {
            Self::World(_) => None,
            Self::Object { object, .. } => Some(object),
        }
    }

    pub fn place(&self, space: impl FnOnce(&Name) -> Option<WorldBox>) -> Option<Vec3> {
        match self {
            Self::World(place) => Some(*place),
            Self::Object { object, at } => {
                let space = space(object)?;
                Some(add(space.middle, rotate(space.turn, *at)))
            }
        }
    }

    pub(crate) fn valid(&self, scene: &Scene, own: &Name) -> bool {
        let at = match self {
            Self::World(at) => at,
            Self::Object { object, at } => {
                if object == own
                    || !scene.object(object.as_str()).is_some_and(|object| {
                        matches!(
                            object.build,
                            Build::Solid { .. } | Build::Mesh { .. } | Build::Letters { .. }
                        )
                    })
                {
                    return false;
                }
                at
            }
        };
        at.iter().all(|v| v.is_finite())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinkKind {
    #[default]
    Rope,
    Chain,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LineBody {
    /// The attachment node, counting from zero at the first anchor.
    pub node: u8,
    /// A named model with its zero at the attachment.
    pub model: Name,
    #[serde(default = "body_mass")]
    pub mass: f32,
    #[serde(default = "body_drag")]
    pub drag_area: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub light: Option<HangLight>,
}

fn body_mass() -> f32 {
    0.65
}
fn body_drag() -> f32 {
    0.035
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Line {
    #[serde(default)]
    pub kind: LinkKind,
    pub from: Anchor,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to: Option<Anchor>,
    pub links: u8,
    /// Total unstretched length in metres.
    pub length: f32,
    /// Rope diameter or equivalent crosswind width of a chain in metres.
    pub thickness: f32,
    /// Kilograms per metre of line.
    pub weight: f32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bodies: Vec<LineBody>,
}

impl Line {
    pub fn link_length(&self) -> f32 {
        self.length / f32::from(self.links)
    }

    pub(crate) fn valid(&self, scene: &Scene, own: &Name, models: &[Name]) -> bool {
        (1..=24).contains(&self.links)
            && (0.01..=50.0).contains(&self.link_length())
            && (0.001..=5.0).contains(&self.thickness)
            && (0.001..=100.0).contains(&self.weight)
            && self.from.valid(scene, own)
            && self.to.as_ref().is_none_or(|anchor| anchor.valid(scene, own))
            && models.first().and_then(|model| scene.models.get(model)).is_some_and(|objects| {
                matches!(objects.as_slice(), [object] if matches!(object.build, Build::Mesh { .. })
                    && object.at == [0.0; 3] && !object.has_turn() && object.size.iter().all(|s| *s > 0.0))
            })
            && self.bodies.len() <= 24
            && self.bodies.iter().all(|body| {
                body.node <= self.links && models.contains(&body.model)
                    && (0.01..=100.0).contains(&body.mass)
                    && (0.0..=10.0).contains(&body.drag_area)
                    && body.light.as_ref().is_none_or(|light| light.at.iter().all(|v| v.is_finite()))
            })
    }
}
