//! Declarative hand holds and baked clip layers for rigged figures.
//!
//! A hold is authored by `rendom scene hold` and baked into ordinary arm IK tracks, a lightweight
//! clip layer for wrist and fingers, and (in carry mode) ordinary editable `object.keys` on the
//! held prop. Scenes without `layers` or `holds` are completely unaffected.

use rendom_core::math::Vec3;
use rendom_core::{Name, When};
use serde::{Deserialize, Serialize};

/// Which hand of the figure performs a hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HoldSide {
    Left,
    Right,
}

impl HoldSide {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Left => "left",
            Self::Right => "right",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "left" | "l" => Some(Self::Left),
            "right" | "r" => Some(Self::Right),
            _ => None,
        }
    }
}

/// Grip posture used to orient the wrist and close fingers onto the prop's real surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GripKind {
    /// Wrap all fingers around a handle or rope with thumb opposing across.
    Fist,
    /// Oppose thumb and index (plus middle on wider plates) on opposite faces of a thin edge or coin.
    Pinch,
    /// Lay palm and extended fingers flat onto a surface such as an armrest, glass pane, or table.
    Flat,
    /// Tripod grasp (thumb, index, middle) around a thin shaft or probe, ring and pinky tucked.
    Pen,
}

impl GripKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fist => "fist",
            Self::Pinch => "pinch",
            Self::Flat => "flat",
            Self::Pen => "pen",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fist" | "wrap" | "handle" => Some(Self::Fist),
            "pinch" | "edge" => Some(Self::Pinch),
            "flat" | "palm" | "open" => Some(Self::Flat),
            "pen" | "probe" | "tripod" => Some(Self::Pen),
            _ => None,
        }
    }
}

/// Whether the prop follows the hand (`carry`) or the hand follows the prop (`follow`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HoldMode {
    /// The prop moves with the hand via ordinary `object.keys`.
    #[default]
    Carry,
    /// The prop stays fixed or moves by itself, and the hand follows it.
    Follow,
}

impl HoldMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Carry => "carry",
            Self::Follow => "follow",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "carry" | "move" => Some(Self::Carry),
            "follow" | "fixed" => Some(Self::Follow),
            _ => None,
        }
    }
}

/// One baked animation clip layer applied over the running clip and arm IK.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClipLayer {
    /// Layer name; optional spline weight track `<actor>.layer.<name>.weight` defaults to 1.0.
    pub name: Name,
    /// Optional companion `.glb` file (relative to the scene) holding this layer's clip.
    /// When omitted, `clip` (or `name`) is read from the actor's own `.glb`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// Optional clip name inside `file`; defaults to `name` or the first clip.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clip: Option<String>,
}

/// Declarative record of a baked hand hold for inspection, removal, and `scene check`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HandHold {
    pub name: Name,
    pub side: HoldSide,
    pub prop: Name,
    /// Anchor name (`edge_left`, `top`, `handle`, `nearest`, ...) or explicit `[x,y,z]` point.
    #[serde(default = "default_at")]
    pub at: String,
    /// Optional approach/palm direction override in prop local space.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dir: Option<Vec3>,
    pub grip: GripKind,
    pub from: When,
    pub to: When,
    #[serde(default)]
    pub mode: HoldMode,
    /// Pre-reach approach time in seconds before `from`.
    #[serde(default = "default_lead")]
    pub lead: f32,
    /// Release transition time in seconds after `to`.
    #[serde(default = "default_lead")]
    pub release: f32,
}

fn default_at() -> String {
    "nearest".to_owned()
}

fn default_lead() -> f32 {
    0.35
}
