//! Authored sound data. The mixer is owned by a separate crate.

use crate::Track;
use rendom_core::{Name, When};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sound {
    pub name: Name,
    pub files: Vec<String>,
    pub bus: Name,
    pub starts: SoundStart,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<Name>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub world: Option<Track>,
    pub gain: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gain_keys: Option<Track>,
    pub near: f32,
    pub far: f32,
    pub looped: bool,
    pub trim: [f32; 2],
    pub fade: [f32; 2],
    pub pan: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SoundStart {
    From(When),
    On(Name),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bus {
    pub name: Name,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub into: Option<Name>,
    pub gain: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub under: Option<Under>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Under {
    pub bus: Name,
    pub gain: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Room {
    pub name: Name,
    pub inside: Name,
    pub decay: f32,
    pub wet: f32,
}
