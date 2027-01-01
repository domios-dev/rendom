//! Authored acts and the rows that a performer supplies.

use crate::{Scene, TableFile};
use rendom_core::math::{Turn, Vec3};
use rendom_core::{Digest, Error, Failure, FilmTime, Name, Strikes, Table, Tick, When};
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
    /// Base and goal columns by object name. A base uses `place` (vec3), `turn` (quaternion),
    /// `scale` (vec3) and optionally `base` (u32 presence). Each clip slot uses its index
    /// (`clip`, `clip_b`, `clip_c` or `clip_d`, u32) and suffixes `.time` and `.weight` (f32).
    /// A named goal uses `ik.<limb>.target` (vec3), `.weight` (f32) and optionally
    /// `.present` (u32) and `.pole` (vec3).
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
    /// Checks the authored scene and the times that depend only on the clock.
    pub fn new(id: SceneId, scene: Scene, time: FilmTime, folder: &Path) -> Result<Self, Error> {
        if let Some(error) = Error::all(scene.check()) {
            return Err(error);
        }
        let waiting = scene.acts.iter().flat_map(|act| act_strikes(&act.name));
        let waiting: Vec<_> = waiting
            .filter_map(|name| time.strikes.get(&name).err())
            .collect();
        let faults: Vec<_> = scene
            .check_time(&time)
            .into_iter()
            .filter(|error| !waiting.contains(error))
            .collect();
        if let Some(error) = Error::all(faults) {
            return Err(error);
        }
        for act in &scene.acts {
            if let Err(error) = act.from.resolve(&time.strikes)
                && !waiting.contains(&error)
            {
                return Err(error);
            }
        }
        Ok(Self {
            id,
            scene,
            time,
            folder: folder.to_owned(),
        })
    }

    pub fn id(&self) -> SceneId {
        self.id
    }

    pub fn scene(&self) -> &Scene {
        &self.scene
    }

    /// The clock before the acts add strikes.
    pub fn time(&self) -> &FilmTime {
        &self.time
    }

    /// The scene's input folder.
    pub fn folder(&self) -> &Path {
        &self.folder
    }

    /// An act may depend on another act whose strike the performer has yet to supply.
    pub fn resolve(&self, when: &When) -> Result<Tick, Error> {
        when.resolve(&self.time.strikes).map_err(|error| {
            if error.code == "clock.unknown_strike"
                && when.strike.as_ref().is_some_and(|name| {
                    self.scene
                        .acts
                        .iter()
                        .any(|act| act_strikes(&act.name).contains(name))
                })
            {
                perform_error(
                    "perform.pending",
                    format!("{when} waits for an act to finish"),
                    "supply the act's strikes before resolving the time",
                )
            } else {
                error
            }
        })
    }

    /// Combines the two strike sources and checks all dependent times against the resulting clock.
    pub fn finish(mut self, rows: Performance, made: Strikes) -> Result<Snapshot, Error> {
        check_scene_id(self.id, rows.of)?;
        for (name, tick) in &made.0 {
            if self.time.strikes.0.insert(name.clone(), *tick).is_some() {
                return Err(perform_error(
                    "perform.two_writers",
                    format!("the clock and performance both set strike {name}"),
                    "give the clock and the performance distinct strike names",
                ));
            }
        }
        let mut spans = if self.scene.acts.is_empty() {
            Vec::new()
        } else {
            crate::writers::existing_writers(&self.scene, Some(&self.time.strikes))?
        };
        let needs_rows = !self.scene.acts.is_empty() || !self.scene.scripts.is_empty();
        for act in &self.scene.acts {
            let [starts, ends] = act_strikes(&act.name);
            let require = |name| {
                made.get(name)
                    .map_err(|_| missing(format!("no performed strike {name}")))
            };
            let (start, end) = (require(&starts)?, require(&ends)?);
            if start != act.from.resolve(&self.time.strikes)? || end < start {
                return Err(perform_error(
                    "perform.bad_span",
                    format!("act {} has invalid strikes", act.name),
                    "give the act its resolved start and an end at or after the start",
                ));
            }
            let object = self
                .scene
                .object(act.who.as_str())
                .expect("subject checked by Draft::new");
            spans.extend(
                act.deed
                    .layers(object)
                    .into_iter()
                    .map(|layer| crate::WriterSpan {
                        who: act.who.clone(),
                        layer,
                        ticks: start..end,
                        writer: act.name.clone(),
                        place: None,
                    }),
            );
        }
        if !self.scene.acts.is_empty() {
            crate::check_writers(&spans)?;
        }
        if let Some(error) = Error::all(self.scene.check_time(&self.time)) {
            return Err(error);
        }
        for shot in &self.scene.shots {
            let (first, end) = (
                shot.from.resolve(&self.time.strikes)?,
                shot.to.resolve(&self.time.strikes)?,
            );
            match rows.shots.get(&shot.name) {
                None if needs_rows => {
                    return Err(missing(format!("no rows for shot {}", shot.name)));
                }
                Some(shot_rows)
                    if shot_rows.first != first
                        || (shot_rows.end.is_some()
                            && (shot_rows.end != Some(end)
                                || shot_rows.known != end - Tick(1))) =>
                {
                    return Err(missing(format!(
                        "rows for {} do not cover the whole shot",
                        shot.name
                    )));
                }
                _ => {}
            }
            if let Some(shot_rows) = rows.shots.get(&shot.name) {
                for act in &self.scene.acts {
                    let [starts, ends] = act_strikes(&act.name);
                    let (start, stop) = (made.get(&starts)?, made.get(&ends)?);
                    if start < end && stop >= first && !shot_rows.bodies.contains_key(&act.who) {
                        return Err(missing(format!(
                            "shot {} has no rows for {} ({})",
                            shot.name, act.who, act.name
                        )));
                    }
                }
            }
        }
        for (name, shot) in &rows.shots {
            if !self.scene.shots.iter().any(|s| s.name == *name) {
                return Err(perform_error(
                    "perform.outside",
                    format!("no shot named {name}"),
                    "supply rows for a shot in the scene",
                ));
            }
            shot.check_shape()?;
            shot.check_bodies(&self.scene, &self.time.strikes)?;
        }
        let rows = (!rows.shots.is_empty()).then(|| Arc::new(rows));
        Ok(Snapshot {
            id: self.id,
            scene: Arc::new(self.scene),
            time: Arc::new(self.time),
            folder: self.folder.into(),
            rows,
        })
    }
}

fn act_strikes(name: &Name) -> [Name; 2] {
    ["starts", "ends"].map(|edge| Name::new(&format!("{name}.{edge}")).expect("checked act name"))
}

pub(crate) fn missing(message: impl Into<String>) -> Error {
    perform_error(
        "perform.missing",
        message,
        "finish the film's performance before drawing or asking",
    )
}

pub(crate) fn perform_error(code: &str, message: impl Into<String>, next: &str) -> Error {
    Error::new(Failure::Refused, code, message, next)
}

fn check_scene_id(id: SceneId, of: SceneId) -> Result<(), Error> {
    if id != of {
        return Err(perform_error(
            "perform.other_scene",
            format!(
                "rows of revision {} ({}) do not belong to revision {} ({})",
                of.rev, of.digest, id.rev, id.digest
            ),
            "use rows from this scene revision",
        ));
    }
    Ok(())
}

/// Performance and cloth both sample at 120 Hz.
pub const ROW_STEP: Tick = Tick(400);

impl Performed {
    fn check_shape(&self) -> Result<(), Error> {
        let invalid = |message| {
            perform_error(
                "perform.bad_rows",
                message,
                "write one value per performance row",
            )
        };
        let Some(span) = self.known.0.checked_sub(self.first.0) else {
            return Err(invalid("row time overflows"));
        };
        if span < 0
            || self.end.is_some_and(|end| end <= self.known)
            || (span % ROW_STEP.0 != 0 && self.end != self.known.0.checked_add(1).map(Tick))
        {
            return Err(invalid("invalid first, known or end tick"));
        }
        let count =
            usize::try_from(span.div_euclid(ROW_STEP.0) + 1 + i64::from(span % ROW_STEP.0 != 0))
                .map_err(|_| invalid("too many rows"))?;
        if self
            .bodies
            .values()
            .any(|table| table.columns.values().any(|column| column.rows() != count))
            || self.channels.values().any(|channel| {
                channel.values.len() != count || channel.values.iter().any(|v| !v.is_finite())
            })
        {
            return Err(invalid(
                "body or channel length differs from the row grid, or a channel is not finite",
            ));
        }
        if !self.events.columns.is_empty() {
            let ticks = self
                .events
                .i32s("tick")
                .ok_or_else(|| invalid("events need an i32 tick column"))?;
            if self
                .events
                .columns
                .values()
                .any(|column| column.rows() != ticks.len())
                || ticks.windows(2).any(|pair| pair[0] > pair[1])
                || ticks
                    .iter()
                    .any(|tick| !(self.events_since..=self.known).contains(&Tick(i64::from(*tick))))
            {
                return Err(invalid(
                    "events must be ordered in the retained event interval",
                ));
            }
        }
        Ok(())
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

    /// Publishes a new immutable row window over the same scene, clock and assets.
    pub fn with_rows(&self, rows: Arc<Performance>) -> Result<Self, Error> {
        check_scene_id(self.id, rows.of)?;
        for (name, shot) in &rows.shots {
            if !self.scene.shots.iter().any(|known| known.name == *name) {
                return Err(perform_error(
                    "perform.outside",
                    format!("no shot named {name}"),
                    "supply rows for a shot in the scene",
                ));
            }
            shot.check_shape()?;
            shot.check_bodies(&self.scene, &self.time.strikes)?;
        }
        if (!self.scene.acts.is_empty() || !self.scene.scripts.is_empty()) && rows.shots.is_empty()
        {
            return Err(missing("the replacement performance has no rows"));
        }
        Ok(Self {
            rows: Some(rows),
            ..self.clone()
        })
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

    #[test]
    fn reserved_drawing_rules_are_recognized_and_refused() {
        let mut scene: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/first/scene.json")).unwrap();
        scene["film"]["rules"] = serde_json::json!(2);
        assert_eq!(
            Scene::read("scene.json", &scene.to_string())
                .unwrap_err()
                .code,
            "scene.not_yet"
        );
    }

    #[test]
    fn finish_resolves_camera_against_made_strikes() {
        let mut value: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/first/scene.json")).unwrap();
        let who = serde_json::json!("still_box");
        value["acts"] = serde_json::json!([{"name":"wait","who":who,"from":0,"do":"stand"}]);
        let last = value["shots"][0]["camera"].as_array().unwrap().len() - 1;
        value["shots"][0]["camera"][last]["at"] = serde_json::json!("wait.ends");
        let scene = Scene::read("scene.json", &value.to_string()).unwrap();
        let time: FilmTime =
            serde_json::from_str(include_str!("../../../tests/fixtures/first/time.json")).unwrap();
        let id = SceneId {
            rev: 42,
            digest: Digest::of(b"scene"),
        };
        let draft = || Draft::new(id, scene.clone(), time.clone(), Path::new(".")).unwrap();
        assert_eq!(
            draft()
                .resolve(&When::parse("wait.ends").unwrap())
                .unwrap_err()
                .code,
            "perform.pending"
        );
        let name = |word| Name::new(word).unwrap();
        let made = || {
            Strikes(BTreeMap::from([
                (name("wait.starts"), Tick(0)),
                (name("wait.ends"), Tick(400)),
            ]))
        };
        let empty = || Performance {
            of: id,
            shots: BTreeMap::new(),
        };
        assert_eq!(
            draft().finish(empty(), made()).unwrap_err().code,
            "perform.missing"
        );
        let mut rows = empty();
        for shot in &scene.shots {
            let end = shot.to.resolve(&time.strikes).unwrap();
            let first = shot.from.resolve(&time.strikes).unwrap();
            let bodies = if first == Tick(0) {
                let count = ((end - Tick(1)).0.div_euclid(ROW_STEP.0) + 2) as usize;
                use rendom_core::{Column, math::UPRIGHT};
                let body = Table::default()
                    .with("place", Column::Vec3(vec![[0.0; 3]; count]))
                    .with("turn", Column::Turn(vec![UPRIGHT; count]))
                    .with("scale", Column::Vec3(vec![[1.0; 3]; count]));
                BTreeMap::from([(name("still_box"), body)])
            } else {
                BTreeMap::new()
            };
            rows.shots.insert(
                shot.name.clone(),
                Arc::new(Performed {
                    first,
                    known: end - Tick(1),
                    end: Some(end),
                    bodies,
                    channels: BTreeMap::new(),
                    events: Table::default(),
                    events_since: Tick(0),
                }),
            );
        }
        let film = draft().finish(rows, made()).unwrap();
        assert_eq!(
            film.film().time.strikes.get(&name("wait.ends")).unwrap(),
            Tick(400)
        );
        assert_eq!(
            film.film().state_at(Tick(400)).unwrap().camera.pos,
            scene.shots[0].camera[last].camera.pos
        );
        let mut duplicate = draft();
        duplicate.time.strikes.0.insert(name("wait.ends"), Tick(10));
        assert_eq!(
            duplicate.finish(empty(), made()).unwrap_err().code,
            "perform.two_writers"
        );
    }
}
