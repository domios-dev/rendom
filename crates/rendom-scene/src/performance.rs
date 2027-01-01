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
    /// Name of the act and prefix of its two strikes.
    pub name: Name,
    /// Object that carries out the act.
    pub who: Name,
    /// Start on the film clock.
    pub from: When,
    #[serde(flatten)]
    /// Action and its arguments.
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
        /// Position to hold. Omit to keep the current position.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        at: Option<Goal>,
        /// Point to face. Omit to keep the current orientation.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        face: Option<Goal>,
    },
    WalkTo {
        /// Destination.
        to: Goal,
        /// Intermediate destinations in order.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        by: Vec<Goal>,
        /// Distance in metres to leave between the body and its destination.
        #[serde(default, skip_serializing_if = "is_zero")]
        stop: f32,
        /// Speed in metres per second. Omit to use the walk clip's speed or 1.4.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pace: Option<f32>,
    },
    LookAt {
        /// Point toward which the character looks.
        at: Goal,
        /// Duration in seconds. Omit to hold until the next writer of this limb.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        lasts: Option<f32>,
        /// Share of the gaze to apply, from 0 to 1.
        #[serde(default = "one", skip_serializing_if = "is_one")]
        share: f32,
    },
    Play {
        /// Clip by its name in the mesh.
        clip: String,
        /// Duration in seconds. Omit to play until the next base writer.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        lasts: Option<f32>,
        /// Blend length in seconds.
        #[serde(default = "quarter", skip_serializing_if = "is_quarter")]
        blend: f32,
    },
    FloatOn {
        /// Pool that supports the object.
        water: Name,
    },
    Steered {
        /// Recorded player input.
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
    /// Location of a named object.
    Thing(Name),
    /// A world point in metres.
    Place(Vec3),
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pose {
    /// The base is absent when a graph or a bake leads the object.
    pub base: Option<Base>,
    /// One world-space goal per named limb.
    pub goals: Vec<LimbGoal>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Base {
    /// World position in metres.
    pub place: Vec3,
    /// Unit quaternion from object axes to world axes.
    pub turn: Turn,
    /// Scale relative to the authored size. Zero in any axis hides the object.
    pub scale: Vec3,
    /// Clips that supply the base animation. Zero weights defer to scene tracks.
    pub clips: [ClipShare; 4],
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClipShare {
    /// Zero-based index into the mesh's animation clips.
    pub clip: u32,
    /// Unwrapped clip time in seconds.
    pub time: f32,
    /// Mix share from 0 to 1.
    pub weight: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LimbGoal {
    /// Name of the constraint in the mesh's IK setup.
    pub limb: Name,
    /// World target position in metres.
    pub target: Vec3,
    /// Optional world orientation as a unit quaternion.
    pub turn: Option<Turn>,
    /// World pole position in metres.
    pub pole: Option<Vec3>,
    /// Mix share from 0 to 1.
    pub weight: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SceneId {
    /// Revision of the scene in the store.
    pub rev: u64,
    /// Content digest of scene, time and input files.
    pub digest: Digest,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Performance {
    /// Revision and content these rows describe.
    pub of: SceneId,
    /// Rows by shot name.
    pub shots: BTreeMap<Name, Arc<Performed>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Performed {
    /// Tick of the first row on the 48 kHz film clock.
    pub first: Tick,
    /// Latest tick with a row.
    pub known: Tick,
    /// Exclusive end of the shot, or no end for live play.
    pub end: Option<Tick>,
    /// Base and goal columns by object name.
    pub bodies: BTreeMap<Name, Table>,
    /// Named channels sampled on the same row grid.
    pub channels: BTreeMap<Name, Channel>,
    /// Events on their own clock, independent of the row grid.
    pub events: Table,
    /// Earliest tick for which events are retained.
    pub events_since: Tick,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Channel {
    /// One value per row, in the unit of the channel.
    pub values: Vec<f32>,
    /// Hold each value until the next row instead of interpolating.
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
    /// Resolved scene data.
    pub scene: &'a Scene,
    /// Frame rate, clock length and resolved strikes.
    pub time: &'a FilmTime,
    /// Folder from which relative paths are read.
    pub folder: &'a Path,
    /// Performed data, when this film has it.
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

    #[test]
    fn new_entities_share_the_store_namespace() {
        let mut scene: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/first/scene.json")).unwrap();
        let who = scene["objects"][0]["name"].clone();
        scene["acts"] = serde_json::json!([{"name":who,"who":who,"from":0,"do":"stand"}]);
        let error = Scene::read("scene.json", &scene.to_string()).unwrap_err();
        assert_eq!(error.code, "scene.duplicate_name");
    }
}
