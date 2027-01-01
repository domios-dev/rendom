//! Authored acts and the rows that a performer supplies.

use crate::{Scene, TableFile};
use rendom_core::math::{Turn, Vec3};
use rendom_core::{Digest, FilmTime, Name, Table, Tick, When};
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Act {
    pub name: Name,
    pub who: Name,
    pub from: When,
    #[serde(flatten)]
    pub deed: Deed,
}

impl<'de> Deserialize<'de> for Act {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Written {
            name: Name,
            who: Name,
            from: When,
            #[serde(flatten)]
            deed: serde_json::Map<String, serde_json::Value>,
        }

        let Written {
            name,
            who,
            from,
            deed,
        } = Written::deserialize(deserializer)?;
        let deed =
            Deed::deserialize(serde_json::Value::Object(deed)).map_err(serde::de::Error::custom)?;
        Ok(Self {
            name,
            who,
            from,
            deed,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "do", rename_all = "snake_case", deny_unknown_fields)]
pub enum Deed {
    Stand {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        at: Option<Goal>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        face: Option<Goal>,
    },
    WalkTo {
        to: Goal,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        by: Vec<Goal>,
        #[serde(default, skip_serializing_if = "is_zero")]
        stop: f32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pace: Option<f32>,
    },
    LookAt {
        at: Goal,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        lasts: Option<f32>,
        #[serde(default = "one", skip_serializing_if = "is_one")]
        share: f32,
    },
    Play {
        clip: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        lasts: Option<f32>,
        #[serde(default = "quarter", skip_serializing_if = "is_quarter")]
        blend: f32,
    },
    FloatOn {
        water: Name,
    },
    Steered {
        input: TableFile,
    },
}

fn is_zero(value: &f32) -> bool {
    *value == 0.0
}
fn one() -> f32 {
    1.0
}
fn is_one(value: &f32) -> bool {
    *value == one()
}
fn quarter() -> f32 {
    0.25
}
fn is_quarter(value: &f32) -> bool {
    *value == quarter()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Goal {
    Thing(Name),
    Place(Vec3),
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pose {
    /// The base is absent when a graph or a bake leads the object.
    pub base: Option<Base>,
    pub goals: Vec<LimbGoal>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Base {
    pub place: Vec3,
    pub turn: Turn,
    pub scale: Vec3,
    pub clips: [ClipShare; 4],
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClipShare {
    pub clip: u32,
    pub time: f32,
    pub weight: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LimbGoal {
    pub limb: Name,
    pub target: Vec3,
    pub turn: Option<Turn>,
    pub pole: Option<Vec3>,
    pub weight: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SceneId {
    pub rev: u64,
    pub digest: Digest,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Performance {
    pub of: SceneId,
    pub shots: BTreeMap<Name, Arc<Performed>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Performed {
    pub first: Tick,
    pub known: Tick,
    pub end: Option<Tick>,
    pub bodies: BTreeMap<Name, Table>,
    pub channels: BTreeMap<Name, Channel>,
    pub events: Table,
    pub events_since: Tick,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Channel {
    pub values: Vec<f32>,
    pub steps: bool,
}

/// A checked scene awaiting performance rows and their strikes.
#[derive(Debug)]
pub struct Draft {
    id: SceneId,
    scene: Scene,
    time: FilmTime,
    folder: PathBuf,
}

impl Draft {
    pub fn scene(&self) -> &Scene {
        &self.scene
    }
}

/// A ready film, held for the duration of a read.
#[derive(Debug, Clone)]
pub struct Snapshot {
    id: SceneId,
    scene: Arc<Scene>,
    time: Arc<FilmTime>,
    folder: Arc<Path>,
    rows: Option<Arc<Performance>>,
}

impl Snapshot {
    pub fn id(&self) -> SceneId {
        self.id
    }

    pub fn film(&self) -> Film<'_> {
        Film {
            scene: &self.scene,
            time: &self.time,
            folder: &self.folder,
            rows: self.rows.as_deref(),
        }
    }
}

/// A borrow of the data used to ask or draw a film.
#[derive(Debug, Clone, Copy)]
pub struct Film<'a> {
    pub scene: &'a Scene,
    pub time: &'a FilmTime,
    pub folder: &'a Path,
    pub rows: Option<&'a Performance>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn act_requires_the_fields_of_its_deed() {
        let text = r#"{"name":"go","who":"hero","from":0.0,"do":"walk_to","to":[1.0,2.0,3.0]}"#;
        let act: Act = serde_json::from_str(text).unwrap();
        assert_eq!(serde_json::to_string(&act).unwrap(), text);
        let typo = text.replace("\"to\"", "\"too\"");
        assert!(
            serde_json::from_str::<Act>(&typo)
                .unwrap_err()
                .to_string()
                .contains("unknown field `too`")
        );
        let wrong_deed = text.replace("\"walk_to\"", "\"stand\"");
        assert!(serde_json::from_str::<Act>(&wrong_deed).is_err());
    }
}
