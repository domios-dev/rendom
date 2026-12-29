//! Authored cloth chains. A chain is ordered explicitly and can span sibling joints.

use rendom_core::{Name, math::Vec3};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClothKind {
    HeavyWool,
    LightScarf,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClothSolver {
    #[default]
    Links,
    Sheet,
}

impl ClothSolver {
    fn is_links(&self) -> bool {
        *self == Self::Links
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClothChain {
    pub name: Name,
    pub bones: Vec<String>,
    pub kind: ClothKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drag: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub damping: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stiffness: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub friction: Option<f32>,
    /// Minimum streaming flow speed (m/s) that keeps a scarf lifted even when scene wind drops.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<f32>,
    /// World direction (degrees +X toward +Y) for streaming lift; defaults to scene wind direction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_direction: Option<f32>,
    /// Inertial and gust-phase lag so multiple tails trail at distinct phases instead of as one strip.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lag: Option<f32>,
    /// Maximum bend angle per link in degrees (prevents sharp kinks, surface inversion, and length collapse).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_bend: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClothCapsule {
    pub from: String,
    pub to: String,
    /// Radius in world metres.
    pub radius: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Hang {
    pub from: String,
    /// Handle position in the holding joint's local engine axes.
    pub at: Vec3,
    pub joint: String,
    /// Body mass in kilograms.
    #[serde(default = "lamp_mass")]
    pub mass: f32,
    /// Drag coefficient times projected area in square metres.
    #[serde(default = "lamp_drag_area")]
    pub drag_area: f32,
    /// Grip friction and wrist compliance. Zero is a freely hanging handle.
    #[serde(default = "lamp_grip")]
    pub grip: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub light: Option<HangLight>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HangLight {
    pub look: Name,
    /// Emitter position in the rigid prop joint's local engine axes.
    pub at: Vec3,
}

fn lamp_mass() -> f32 { 0.65 }
fn lamp_drag_area() -> f32 { 0.035 }
fn lamp_grip() -> f32 { 1.0 }

impl Hang {
    pub(crate) fn valid(&self, cloth: &[ClothChain]) -> bool {
        !self.from.trim().is_empty()
            && !self.joint.trim().is_empty()
            && self.from != self.joint
            && self.at.iter().all(|v| v.is_finite())
            && (0.01..=100.0).contains(&self.mass)
            && (0.0..=10.0).contains(&self.drag_area)
            && (0.0..=4.0).contains(&self.grip)
            && self.light.as_ref().is_none_or(|light| light.at.iter().all(|v| v.is_finite()))
            && !cloth.iter().flat_map(|chain| &chain.bones)
                .any(|joint| joint == &self.from || joint == &self.joint)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClothSetup {
    #[serde(default, skip_serializing_if = "ClothSolver::is_links")]
    pub kind: ClothSolver,
    #[serde(default = "preroll")]
    pub preroll: f32,
    /// Replaces inferred body capsules when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capsules: Option<Vec<ClothCapsule>>,
    /// Named solid boxes and rigid meshes that can support the cloth.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub touch: Vec<Name>,
    /// Boundary anchors for a sheet without a skeleton.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub free: Option<FreeSheet>,
    /// Maximum coat hem width expressed as a ratio against shoulder width (e.g. 0.95).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coat_width: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FreeSheet {
    pub pins: Vec<SheetPin>,
    #[serde(default = "sheet_weight")]
    pub weight: f32,
    #[serde(default = "sheet_drag")]
    pub drag: f32,
}

fn sheet_weight() -> f32 { 0.6 }
fn sheet_drag() -> f32 { 0.8 }

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SheetPin {
    /// One vertex or two ends of a straight boundary edge in mesh coordinates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub point: Option<rendom_core::math::Vec3>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edge: Option<[rendom_core::math::Vec3; 2]>,
    /// Omit the target to hold the vertex at its authored placement.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<crate::rope::Anchor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to: Option<crate::rope::Anchor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line: Option<SheetLine>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub release: Option<rendom_core::When>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SheetLine {
    pub object: Name,
    /// Fractions of the line's length, from its first pin.
    pub span: [f32; 2],
}

impl SheetPin {
    pub(crate) fn valid(&self, scene: &crate::Scene, own: &Name) -> bool {
        let edge = self.edge.is_some();
        if self.point.is_some() == edge || self.edge.is_some_and(|[a, b]| a == b)
            || !self.point.iter().chain(self.edge.iter().flatten()).flatten().all(|v| v.is_finite())
        {
            return false;
        }
        if let Some(line) = &self.line {
            return edge && self.from.is_none() && self.to.is_none()
                && line.span[0] != line.span[1] && line.span.iter().all(|t| (0.0..=1.0).contains(t))
                && scene.object(line.object.as_str()).is_some_and(|object| {
                    matches!(&object.build, crate::Build::Copies { hang: Some(line), .. } if line.to.is_some())
                });
        }
        (!edge && self.to.is_none() || edge && self.from.is_some() == self.to.is_some())
            && self.from.iter().chain(&self.to).all(|anchor| anchor.valid(scene, own))
    }

    pub fn targets(&self) -> impl Iterator<Item = &Name> {
        self.from.iter().chain(&self.to).filter_map(crate::rope::Anchor::object)
            .chain(self.line.iter().map(|line| &line.object))
    }
}

fn preroll() -> f32 {
    2.0
}

impl Default for ClothSetup {
    fn default() -> Self {
        Self {
            kind: ClothSolver::Links,
            preroll: preroll(),
            capsules: None,
            touch: Vec::new(),
            free: None,
            coat_width: None,
        }
    }
}

pub(crate) fn validate(
    chains: &[ClothChain],
    setup: Option<&ClothSetup>,
) -> Result<(), &'static str> {
    let (mut names, mut bones) = (BTreeSet::new(), BTreeSet::new());
    let in_range = |v: Option<f32>, min, max| v.is_none_or(|v| (min..=max).contains(&v));
    for chain in chains {
        if !names.insert(&chain.name)
            || chain.bones.len() < 2
            || chain
                .bones
                .iter()
                .any(|b| b.trim().is_empty() || !bones.insert(b))
        {
            return Err("give each cloth chain a unique name and at least two unshared bones");
        }
        if !in_range(chain.weight, 0.01, 20.0)
            || !in_range(chain.width, 0.001, 10.0)
            || !in_range(chain.drag, 0.0, 5.0)
            || !in_range(chain.damping, 0.0, 80.0)
            || !in_range(chain.stiffness, 0.0, 250.0)
            || !in_range(chain.friction, 0.0, 1.0)
            || !in_range(chain.stream, 0.0, 25.0)
            || chain.stream_direction.is_some_and(|d| !d.is_finite())
            || !in_range(chain.lag, 0.0, 4.0)
            || !in_range(chain.max_bend, 2.0, 85.0)
        {
            return Err("cloth material values are out of range");
        }
    }
    if let Some(setup) = setup {
        if !(0.0..=20.0).contains(&setup.preroll) {
            return Err("cloth preroll must be in 0..=20 seconds");
        }
        if !in_range(setup.coat_width, 0.5, 2.5) {
            return Err("cloth coat_width must be in 0.5..=2.5");
        }
        for item in setup.capsules.iter().flatten() {
            if item.from.trim().is_empty()
                || item.to.trim().is_empty()
                || !(0.001..=5.0).contains(&item.radius)
            {
                return Err("cloth capsules need two bone names and a positive radius");
            }
        }
        if let Some(free) = &setup.free
            && (setup.kind != ClothSolver::Sheet || !chains.is_empty() || setup.capsules.is_some()
                || !(0.05..=10.0).contains(&free.weight) || !(0.0..=3.0).contains(&free.drag)
                || free.pins.is_empty() || free.pins.len() > 32)
        {
            return Err("use a sheet with 1–32 pins, weight 0.05–10 kg/m², and drag 0–3");
        }
    }
    Ok(())
}
