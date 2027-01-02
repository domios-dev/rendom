//! Authored acts and the rows that a performer supplies.

use crate::{Scene, TableFile};
use rendom_core::math::{Turn, Vec3};
use rendom_core::{Digest, Error, Failure, FilmTime, Name, Place, Strikes, Table, Tick, When};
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

pub const MIN_CADENCE: f32 = 0.4;
pub const DEFAULT_TURN_RATE_DEG: f32 = 30.0;
pub const DEFAULT_BODY_LEAD_DEG: f32 = 30.0;
pub const DEFAULT_REAIM_LIMIT: f32 = 0.60;
pub const DEFAULT_TOE_CLEARANCE_M: f32 = 0.008;

/// Named walk shaping parameters with defaults, shared across scene acts, scripts, CLI, and steppers.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WalkKnobs {
    /// Target stride length in metres. Omit to derive from the clip and pace.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stride: Option<f32>,
    /// Target cadence in steps per second. Omit to derive from the clip and pace.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cadence: Option<f32>,
    /// Steady flat-ground pelvis lowering in metres. Omit for automatic stride compensation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crouch: Option<f32>,
    /// Maximum foot heading change per step, in degrees (default 30).
    #[serde(default = "default_turn_rate", skip_serializing_if = "is_default_turn_rate")]
    pub turn_rate: f32,
    /// Maximum angle by which the body facing may lead the feet, in degrees (default 30).
    #[serde(default = "default_body_lead", skip_serializing_if = "is_default_body_lead")]
    pub body_lead: f32,
    /// Share of a swing during which the landing target may still be re-aimed (default 0.60).
    #[serde(default = "default_reaim_limit", skip_serializing_if = "is_default_reaim_limit")]
    pub reaim_limit: f32,
    /// Extra toe and sole clearance margin above floor and steps, in metres (default 0.008).
    #[serde(default = "default_toe_clearance", skip_serializing_if = "is_default_toe_clearance")]
    pub toe_clearance: f32,
}

impl Default for WalkKnobs {
    fn default() -> Self {
        Self {
            stride: None,
            cadence: None,
            crouch: None,
            turn_rate: DEFAULT_TURN_RATE_DEG,
            body_lead: DEFAULT_BODY_LEAD_DEG,
            reaim_limit: DEFAULT_REAIM_LIMIT,
            toe_clearance: DEFAULT_TOE_CLEARANCE_M,
        }
    }
}

impl WalkKnobs {
    pub fn check(&self) -> Result<(), Error> {
        let bad = |message: String, next: &str| {
            Error::new(rendom_core::Failure::Refused, "act.bad_walk", message, next)
        };
        if let Some(stride) = self.stride
            && (!stride.is_finite() || stride <= 0.0)
        {
            return Err(bad(
                format!("stride {stride} must be positive"),
                "give a positive stride in metres or omit it",
            ));
        }
        if let Some(cadence) = self.cadence
            && (!cadence.is_finite() || cadence < MIN_CADENCE)
        {
            return Err(bad(
                format!("cadence {cadence} must be at least {MIN_CADENCE} steps/s"),
                "give a cadence of at least 0.4 steps per second or omit it",
            ));
        }
        if let Some(crouch) = self.crouch
            && (!crouch.is_finite() || !(0.0..=0.5).contains(&crouch))
        {
            return Err(bad(
                format!("crouch {crouch} must be between 0 and 0.5 metres"),
                "give crouch in [0, 0.5] metres or omit it",
            ));
        }
        if !self.turn_rate.is_finite() || !(self.turn_rate > 0.0 && self.turn_rate <= 90.0) {
            return Err(bad(
                format!("turn_rate {} must be in (0, 90] degrees", self.turn_rate),
                "give turn_rate in (0, 90] degrees per step",
            ));
        }
        if !self.body_lead.is_finite() || !(0.0..=60.0).contains(&self.body_lead) {
            return Err(bad(
                format!("body_lead {} must be in [0, 60] degrees", self.body_lead),
                "give body_lead in [0, 60] degrees",
            ));
        }
        if !self.reaim_limit.is_finite() || !(0.0..=1.0).contains(&self.reaim_limit) {
            return Err(bad(
                format!("reaim_limit {} must be in [0, 1]", self.reaim_limit),
                "give reaim_limit between 0 and 1",
            ));
        }
        if !self.toe_clearance.is_finite() || !(0.0..=0.15).contains(&self.toe_clearance) {
            return Err(bad(
                format!("toe_clearance {} must be in [0, 0.15] metres", self.toe_clearance),
                "give toe_clearance in [0, 0.15] metres",
            ));
        }
        Ok(())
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
        /// Target stride length in metres. Omit to derive from the clip and pace.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        stride: Option<f32>,
        /// Target cadence in steps per second. Omit to derive from the clip and pace.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cadence: Option<f32>,
        /// Steady flat-ground pelvis lowering in metres. Omit for automatic stride compensation.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        crouch: Option<f32>,
        /// Maximum foot heading change per step, in degrees (default 30).
        #[serde(default = "default_turn_rate", skip_serializing_if = "is_default_turn_rate")]
        turn_rate: f32,
        /// Maximum angle by which the body facing may lead the feet, in degrees (default 30).
        #[serde(default = "default_body_lead", skip_serializing_if = "is_default_body_lead")]
        body_lead: f32,
        /// Share of a swing during which the landing target may still be re-aimed (default 0.60).
        #[serde(default = "default_reaim_limit", skip_serializing_if = "is_default_reaim_limit")]
        reaim_limit: f32,
        /// Extra toe and sole clearance margin above floor and steps, in metres (default 0.008).
        #[serde(default = "default_toe_clearance", skip_serializing_if = "is_default_toe_clearance")]
        toe_clearance: f32,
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

impl Deed {
    pub fn walk_knobs(&self) -> Option<WalkKnobs> {
        match *self {
            Self::WalkTo {
                stride,
                cadence,
                crouch,
                turn_rate,
                body_lead,
                reaim_limit,
                toe_clearance,
                ..
            } => Some(WalkKnobs {
                stride,
                cadence,
                crouch,
                turn_rate,
                body_lead,
                reaim_limit,
                toe_clearance,
            }),
            _ => None,
        }
    }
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
fn default_turn_rate() -> f32 {
    DEFAULT_TURN_RATE_DEG
}
fn is_default_turn_rate(value: &f32) -> bool {
    *value == DEFAULT_TURN_RATE_DEG
}
fn default_body_lead() -> f32 {
    DEFAULT_BODY_LEAD_DEG
}
fn is_default_body_lead(value: &f32) -> bool {
    *value == DEFAULT_BODY_LEAD_DEG
}
fn default_reaim_limit() -> f32 {
    DEFAULT_REAIM_LIMIT
}
fn is_default_reaim_limit(value: &f32) -> bool {
    *value == DEFAULT_REAIM_LIMIT
}
fn default_toe_clearance() -> f32 {
    DEFAULT_TOE_CLEARANCE_M
}
fn is_default_toe_clearance(value: &f32) -> bool {
    *value == DEFAULT_TOE_CLEARANCE_M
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
    /// Content digest of the performed scene and clock.
    pub digest: Digest,
}

impl SceneId {
    /// Identifies the authored scene and clock used to prepare a draft or publish rows.
    pub fn of(rev: u64, scene: &Scene, time: &FilmTime) -> Self {
        let scene = if scene.acts.is_empty() {
            serde_json::to_vec(scene)
        } else {
            let mut ordered = scene.clone();
            ordered.acts.sort_by(|a, b| a.name.cmp(&b.name));
            serde_json::to_vec(&ordered)
        }.expect("serializable scene");
        let time = serde_json::to_vec(time).expect("serializable clock");
        let digest = Digest::of_parts([("scene", scene.as_slice()), ("time", time.as_slice())]);
        Self { rev, digest }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Performance {
    /// Revision and content these rows describe.
    pub of: SceneId,
    /// Rows by shot name.
    pub shots: BTreeMap<Name, Arc<Performed>>,
}

/// The two sides of an exact change to a body, on the film clock.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BaseStep {
    pub before: Base,
    pub after: Base,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Performed {
    /// Tick of the first row on the 48 kHz film clock.
    pub(crate) first: Tick,
    /// Latest tick with a row.
    pub(crate) known: Tick,
    /// Exclusive end of the shot, or no end for live play.
    pub(crate) end: Option<Tick>,
    /// Base and goal columns by object name. A base uses `place` (vec3), `turn` (quaternion),
    /// `scale` (vec3) and optionally `base` (u32 presence). Each clip slot uses its index
    /// (`clip`, `clip_b`, `clip_c` or `clip_d`, u32) and suffixes `.time` and `.weight` (f32).
    /// A named goal uses `ik.<limb>.target` (vec3), `.weight` (f32) and optionally
    /// `.present` (u32) and `.pole` (vec3).
    pub(crate) bodies: BTreeMap<Name, crate::rows::BodyColumns>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub(crate) steps: BTreeMap<Name, BTreeMap<Tick, BaseStep>>,
    /// Named channels sampled on the same row grid.
    pub(crate) channels: BTreeMap<Name, Channel>,
    /// Events on their own clock, independent of the row grid.
    pub events: Table,
    /// Earliest tick for which events are retained.
    pub events_since: Tick,
    #[serde(skip)]
    history: std::sync::OnceLock<Digest>,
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
#[derive(Debug, Clone)]
pub struct Draft {
    id: SceneId,
    scene: Arc<Scene>,
    time: FilmTime,
    folder: PathBuf,
    source: Option<(String, BTreeMap<String, u32>)>,
}

impl Draft {
    /// Checks the authored scene and the times that depend only on the clock.
    pub fn new(id: SceneId, scene: Scene, time: FilmTime, folder: &Path) -> Result<Self, Error> {
        if let Some(error) = Error::all(scene.check()) {
            return Err(error);
        }
        if let Some(error) = Error::all(scene.check_awaiting_acts(&time)) {
            return Err(error);
        }
        Ok(Self {
            id,
            scene: Arc::new(scene),
            time,
            folder: folder.to_owned(),
            source: None,
        })
    }

    pub fn id(&self) -> SceneId {
        self.id
    }

    /// Binds the rows to the same inputs as the caller that prepared them.
    pub fn with_input_digest(mut self, digest: Digest) -> Self {
        self.id.digest = digest;
        self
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

    /// The immutable geometry input also used by the finished snapshot.
    pub fn shared_scene(&self) -> Arc<Scene> {
        Arc::clone(&self.scene)
    }

    /// Retains the authored locations of declarations for performance diagnostics.
    pub fn with_source(mut self, file: String, text: &str) -> Self {
        self.source = Some((file, crate::read::scan_json_lines(text)));
        self
    }

    /// The authored line, or the nearest enclosing entry after layout has been solved.
    pub fn place(&self, path: &str) -> Place {
        let Some((file, lines)) = &self.source else {
            return Place { file: "scene.json".into(), line: 1 };
        };
        let mut path = path;
        loop {
            if let Some(line) = lines.get(path) {
                return Place { file: file.clone(), line: *line };
            }
            let Some((parent, _)) = path.rsplit_once('/') else {
                return Place { file: file.clone(), line: 1 };
            };
            path = parent;
        }
    }

    /// Checks the authored writers together with the spans supplied by the performer.
    pub fn check_writers(&self, strikes: Option<&Strikes>, performed: &[crate::WriterSpan]) -> Result<(), Error> {
        let mut spans = self.authored_writers(strikes)?;
        spans.extend_from_slice(performed);
        crate::check_writers(&spans)
    }

    /// The authored pose writers and their source locations, before adding performed spans.
    pub fn authored_writers(&self, strikes: Option<&Strikes>) -> Result<Vec<crate::WriterSpan>, Error> {
        let mut spans = crate::writers::existing_writers(&self.scene, strikes)?;
        for span in &mut spans {
            let path = if self.scene.tracks.contains_key(&span.writer) {
                format!("/tracks/{}", span.writer)
            } else if let Some(index) = self.scene.links.iter().position(|link| link.name == span.writer) {
                format!("/links/{index}")
            } else if let Some(index) = self.scene.objects.iter().position(|object| object.name == span.who) {
                format!("/objects/{index}/keys")
            } else {
                String::new()
            };
            span.place = Some(self.place(&path));
        }
        Ok(spans)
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

    /// The base and solid box before publication, without reading unrelated cameras or tracks.
    pub fn body_at(
        &self, object: &crate::Object, strikes: &Strikes, tick: Tick, base: Option<Base>,
    ) -> Result<crate::ObjectState, Error> {
        crate::state::draft_body_at(object, strikes, tick, base)
    }

    /// An authored body whose box is independent of the clock.
    pub fn resting_body(&self, object: &crate::Object) -> Option<crate::ObjectState> {
        crate::state::is_static_rest_object(object).then(|| {
            self.body_at(object, &self.time.strikes, Tick(0), None)
                .expect("a rest body has no time dependencies")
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
        let mut spans = Vec::new();
        for (index, act) in self.scene.acts.iter().enumerate() {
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
                        place: Some(self.place(&format!("/acts/{index}"))),
                    }),
            );
        }
        if !self.scene.acts.is_empty() {
            self.check_writers(Some(&self.time.strikes), &spans)?;
        }
        if let Some(error) = Error::all(self.scene.check_time(&self.time)) {
            return Err(error);
        }
        check_coverage(&self.scene, &self.time, &rows, None, true)?;
        let rows = (!rows.shots.is_empty()).then(|| Arc::new(rows));
        Ok(Snapshot {
            id: self.id,
            scene: self.scene,
            time: Arc::new(self.time),
            folder: self.folder.into(),
            rows,
            lazy_digest: None,
            notes: Default::default(),
            inputs: Default::default(),
        })
    }
}

fn check_coverage(
    scene: &Scene, time: &FilmTime, rows: &Performance, previous: Option<&Performance>, offline: bool,
) -> Result<(), Error> {
    if scene.acts.is_empty() && scene.scripts.is_empty() && rows.shots.is_empty() && previous.is_none() {
        return Ok(());
    }
    for name in rows.shots.keys() {
        if !scene.shots.iter().any(|shot| shot.name == *name) {
            return Err(perform_error("perform.outside", format!("no shot named {name}"),
                "supply rows for a shot in the scene"));
        }
    }
    for shot in &scene.shots {
        let first = shot.from.resolve(&time.strikes)?;
        let end = shot.to.resolve(&time.strikes)?;
        let previous = previous.and_then(|rows| rows.shots.get(&shot.name));
        let required = required_layers(scene, &time.strikes, first, end)?;
        let Some(window) = rows.shots.get(&shot.name) else {
            if !scene.scripts.is_empty() || !required.is_empty()
                || previous.is_some_and(|window| window.led_bodies().next().is_some())
            {
                return Err(missing(format!("no rows for shot {}", shot.name)));
            }
            continue;
        };
        let full = offline || !required.is_empty() || !scene.scripts.is_empty();
        if full && (window.first != first || window.end != Some(end) || window.known != end - Tick(1)) {
            return Err(missing(format!("rows for {} do not cover the whole shot", shot.name)));
        }
        window.check_shape()?;
        for name in previous.into_iter().flat_map(|window| window.led_bodies()) {
            if !window.bodies.get(name).is_some_and(crate::rows::BodyColumns::base_exists) {
                return Err(missing(format!("shot {} lacks replacement base rows for {name}", shot.name)));
            }
        }
        for name in window.channels.keys() {
            if scene.tracks.contains_key(name) {
                return Err(perform_error("perform.two_writers",
                    format!("the authored track and performed channel both write {name}"),
                    "use distinct names for authored tracks and performed channels"));
            }
        }
        for (act, layer, start) in required {
            let body = window.bodies.get(&act.who);
            let present = match &layer {
                crate::Layer::Base => body.is_some_and(|body| {
                    matches!(body.column("place"), Some(rendom_core::Column::Vec3(_)))
                        && matches!(body.column("turn"), Some(rendom_core::Column::Turn(_)))
                        && matches!(body.column("scale"), Some(rendom_core::Column::Vec3(_)))
                        && match body.column("base") {
                            None => true,
                            Some(rendom_core::Column::U32(mask)) => mask.iter().enumerate().all(|(i, &on)| {
                            let tick = (window.first + Tick(i as i64 * ROW_STEP.0)).min(window.known);
                                tick < start || on != 0
                            }),
                            _ => false,
                        }
                }),
                crate::Layer::Limb(limb) => body.is_some_and(|body| {
                    let prefix = format!("ik.{limb}");
                    matches!(body.column(&format!("{prefix}.target")), Some(rendom_core::Column::Vec3(_)))
                        && matches!(body.column(&format!("{prefix}.weight")), Some(rendom_core::Column::F32(_)))
                }),
            };
            if !present {
                return Err(missing(format!("shot {} lacks {:?} rows for {} ({})",
                    shot.name, layer, act.who, act.name)));
            }
        }
        window.check_bodies(scene, &time.strikes)?;
        window.history_digest();
    }
    Ok(())
}

pub(crate) fn required_layers<'a>(
    scene: &'a Scene, strikes: &Strikes, first: Tick, end: Tick,
) -> Result<Vec<(&'a Act, crate::Layer, Tick)>, Error> {
    let mut required = Vec::new();
    for act in &scene.acts {
        let [starts, ends] = act_strikes(&act.name);
        let strike = |name| strikes.get(name).map_err(|_| missing(format!("no performed strike {name}")));
        let start = strike(&starts)?;
        let stop = strike(&ends)?;
        if start >= end {
            continue;
        }
        let object = scene.object(act.who.as_str()).expect("validated act subject");
        required.extend(act.deed.layers(object).into_iter().filter_map(|layer| {
            (layer == crate::Layer::Base || (stop > first && stop > start)).then_some((act, layer, start))
        }));
    }
    Ok(required)
}

pub fn act_strikes(name: &Name) -> [Name; 2] {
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
    /// Creates a shot's immutable row data. A draft validates the rows before publishing them.
    pub fn new(
        first: Tick,
        known: Tick,
        end: Option<Tick>,
        bodies: BTreeMap<Name, Table>,
        channels: BTreeMap<Name, Channel>,
        events: Table,
        events_since: Tick,
    ) -> Self {
        let bodies = bodies.into_iter().map(|(name, table)| {
            (name, crate::rows::BodyColumns::new(table))
        }).collect();
        Self { first, known, end, bodies, steps: BTreeMap::new(), channels, events, events_since, history: Default::default() }
    }

    /// Supplies exact ticks between the regular rows for cuts in body motion.
    pub fn with_base_steps(mut self, steps: BTreeMap<Name, BTreeMap<Tick, BaseStep>>) -> Self {
        self.steps = steps;
        self
    }

    /// Tick of the first row on the 48 kHz film clock.
    pub fn first(&self) -> Tick { self.first }

    /// Latest tick with a row on the 48 kHz film clock.
    pub fn known(&self) -> Tick { self.known }

    /// Exclusive end tick of the shot, if closed.
    pub fn end(&self) -> Option<Tick> { self.end }

    /// Whether this window supplies a body table for the object.
    pub fn has_body(&self, name: &Name) -> bool {
        self.bodies.contains_key(name)
    }

    /// Names of objects whose base can be supplied by this window.
    pub fn led_bodies(&self) -> impl Iterator<Item = &Name> {
        self.bodies.iter().filter(|(_, table)| table.base_exists()).map(|(name, _)| name)
    }

    /// Digest of the pose and channel data this window supplies to historical readers.
    pub fn history_digest(&self) -> Digest {
        *self.history.get_or_init(|| {
            let bodies: Vec<_> = self.bodies.iter().map(|(name, body)| (name, &body.columns)).collect();
            let bytes = serde_json::to_vec(&(self.first, self.known, self.end, bodies, &self.channels))
                .expect("serializable performance rows");
            if self.steps.is_empty() {
                Digest::of(&bytes)
            } else {
                let steps = serde_json::to_vec(&self.steps).expect("serializable base steps");
                Digest::of_parts([("rows", bytes.as_slice()), ("steps", steps.as_slice())])
            }
        })
    }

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
            .any(|table| table.columns.iter().any(|(_, column)| column.rows() != count))
            || self.channels.values().any(|channel| {
                channel.values.len() != count || channel.values.iter().any(|v| !v.is_finite())
            })
        {
            return Err(invalid(
                "body or channel length differs from the row grid, or a channel is not finite",
            ));
        }
        for (name, steps) in &self.steps {
            if !self.bodies.get(name).is_some_and(crate::rows::BodyColumns::base_exists)
                || steps.iter().any(|(at, step)| {
                    !(self.first..=self.known).contains(at)
                        || [step.before, step.after].into_iter().any(|base| {
                            !base.place.into_iter().chain(base.turn).chain(base.scale).all(f32::is_finite)
                                || base.clips.iter().any(|clip| {
                                    !clip.time.is_finite() || !(0.0..=1.0).contains(&clip.weight)
                                })
                        })
                })
            {
                return Err(invalid("base steps must name a body and use finite poses within its row window"));
            }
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
                || ticks.iter().any(|tick| {
                    let tick = Tick(i64::from(*tick));
                    tick < self.events_since || (tick > self.known && Some(tick) != self.end)
                })
            {
                return Err(invalid(
                    "events must be ordered in the retained event interval",
                ));
            }
        }
        Ok(())
    }
}

/// Side of a footfall on a biped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Foot {
    Left,
    Right,
}

/// An occurrence reported by the performer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Event {
    pub tick: Tick,
    pub who: Name,
    pub what: Name,
    pub place: Vec3,
    pub strength: f32,
    pub ground: Option<rendom_core::ObjectId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub foot: Option<Foot>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swing_from: Option<Tick>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clip_swing_share: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clip_peak_foot_speed: Option<f32>,
}

/// A script declaration that supplied act strikes in this performance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DirectedAct {
    pub name: Name,
    pub who: Name,
    pub source: Place,
}

/// Diagnostics from planning, carried with kept and frozen rows.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PerformanceNotes {
    pub omitted: Vec<Name>,
    pub held: Vec<Name>,
    pub route_warnings: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub directed_acts: Vec<DirectedAct>,
}

/// A ready film, held for the duration of a read.
#[derive(Debug, Clone)]
pub struct Snapshot {
    id: SceneId,
    scene: Arc<Scene>,
    time: Arc<FilmTime>,
    folder: Arc<Path>,
    rows: Option<Arc<Performance>>,
    lazy_digest: Option<Arc<std::sync::OnceLock<Digest>>>,
    notes: Arc<PerformanceNotes>,
    inputs: Arc<[PathBuf]>,
}

impl Snapshot {
    /// Source files used by the loader to make this snapshot.
    pub fn inputs(&self) -> &[PathBuf] { &self.inputs }

    /// Adds the loader's file dependencies to the ready snapshot.
    pub fn with_inputs(mut self, mut inputs: Vec<PathBuf>) -> Self {
        inputs.extend_from_slice(&self.inputs);
        inputs.sort();
        inputs.dedup();
        self.inputs = inputs.into();
        self
    }

    pub fn performance_notes(&self) -> &PerformanceNotes { &self.notes }

    pub fn with_performance_notes(mut self, notes: PerformanceNotes) -> Self {
        self.notes = Arc::new(notes);
        self
    }

    /// The immutable scene, shared with prepared geometry and kept as a reference across a reload.
    pub fn shared_scene(&self) -> Arc<Scene> {
        Arc::clone(&self.scene)
    }

    /// Prepares an authored film without calculating the identity of its scene contents.
    pub fn unperformed(scene: Scene, time: FilmTime, folder: &Path, rev: u64) -> Result<Self, Error> {
        if !scene.acts.is_empty() || !scene.scripts.is_empty() {
            return Err(missing("the scene requires a finished performance"));
        }
        let id = SceneId { rev, digest: Digest::of(b"") };
        if let Some(error) = Error::all(scene.check()) {
            return Err(error);
        }
        if let Some(error) = Error::all(scene.check_time(&time)) {
            return Err(error);
        }
        Ok(Self {
            id,
            scene: Arc::new(scene),
            time: Arc::new(time),
            folder: folder.into(),
            rows: None,
            lazy_digest: Some(Default::default()),
            notes: Default::default(),
            inputs: Default::default(),
        })
    }

    /// Revision in the store.
    pub fn revision(&self) -> u64 {
        self.id.rev
    }

    /// Identity of the scene and clock used for row publication.
    pub fn id(&self) -> SceneId {
        let Some(digest) = &self.lazy_digest else { return self.id };
        let digest = *digest.get_or_init(|| SceneId::of(self.id.rev, &self.scene, &self.time).digest);
        SceneId { digest, ..self.id }
    }

    /// A named strike from the one resolved film clock.
    pub fn strike(&self, name: &str) -> Result<Tick, Error> {
        self.time.strikes.get(&Name::new(name)?)
    }

    /// Reads the retained occurrences of a named act or body event.
    pub fn events(&self, name: &str) -> Result<Vec<Event>, Error> {
        let (source, kind) = name.rsplit_once('.').ok_or_else(|| {
            perform_error("perform.bad_event", format!("{name} has no event name"),
                "write an act or body name followed by .starts or .ends")
        })?;
        let source = Name::new(source)?;
        let number = match kind {
            "starts" => 1,
            "ends" => 2,
            "step" => 3,
            _ => return Err(perform_error("perform.bad_event", format!("unknown event {name}"),
                "use starts, ends or step")),
        };
        let what = Name::new(kind)?;
        let id = source.object_id().0;
        let mut found = Vec::new();
        let windows = self.rows.iter().flat_map(|rows| rows.shots.values());
        for window in windows {
            let data = &window.events;
            let (Some(ticks), Some(subjects), Some(kinds), Some(acts), Some(places), Some(strengths), Some(grounds)) = (
                data.i32s("tick"), data.u32s("who"), data.u32s("what"), data.u32s("act"),
                data.vec3s("place"), data.f32s("strength"), data.u32s("ground"),
            ) else { continue };
            for (row, &tick) in ticks.iter().enumerate() {
                if kinds[row] != number || (subjects[row] != id && acts[row] != id) {
                    continue;
                }
                let Some(object) = self.scene.objects.iter().find(|object| object.id().0 == subjects[row]) else {
                    continue;
                };
                found.push(Event { tick: Tick(i64::from(tick)), who: object.name.clone(), what: what.clone(),
                    place: places[row], strength: strengths[row],
                    ground: (grounds[row] != 0).then_some(rendom_core::ObjectId(grounds[row])),
                    foot: match data.u32s("foot").and_then(|feet| feet.get(row)) {
                        Some(1) => Some(Foot::Left),
                        Some(2) => Some(Foot::Right),
                        _ => None,
                    },
                    swing_from: (number == 3).then(|| data.i32s("swing_from")
                        .and_then(|values| values.get(row)).map(|&tick| Tick(i64::from(tick)))).flatten(),
                    clip_swing_share: (number == 3).then(|| data.f32s("clip_swing_share")
                        .and_then(|values| values.get(row)).copied()).flatten(),
                    clip_peak_foot_speed: (number == 3).then(|| data.f32s("clip_peak_foot_speed")
                        .and_then(|values| values.get(row)).copied()).flatten(),
                });
            }
        }
        found.sort_by_key(|event| event.tick);
        Ok(found)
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
    /// A renderer can reopen it with its resident cache to reuse meshes and static BLASes.
    pub fn with_rows(&self, rows: Arc<Performance>) -> Result<Self, Error> {
        check_scene_id(self.id(), rows.of)?;
        check_coverage(&self.scene, &self.time, &rows, self.rows.as_deref(), false)?;
        Ok(Self {
            rows: (!rows.shots.is_empty()).then_some(rows),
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
        let gaze = r#"{"name":"see","who":"hero","from":0.0,"do":"look_at","at":[1.0,2.0,3.0]}"#;
        let act: Act = serde_json::from_str(gaze).unwrap();
        assert_eq!(serde_json::to_string(&act).unwrap(), gaze);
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
        assert!(Scene::read("scene.json", &scene.to_string()).is_ok());
        scene["film"]["rules"] = serde_json::json!(3);
        assert_eq!(
            Scene::read("scene.json", &scene.to_string())
                .unwrap_err()
                .code,
            "scene.film_rules"
        );
    }

    #[test]
    fn shots_without_rows_use_authored_state() {
        let scene = Scene::read(
            "scene.json", include_str!("../../../tests/fixtures/first/scene.json"),
        ).unwrap();
        let time = FilmTime::read(
            "time.json", include_str!("../../../tests/fixtures/first/time.json"),
        ).unwrap();
        let name = |word| Name::new(word).unwrap();
        let id = SceneId::of(1, &scene, &time);
        let cut = time.strikes.get(&name("cut")).unwrap();
        let count = ((cut.0 - 1 + ROW_STEP.0 - 1) / ROW_STEP.0 + 1) as usize;
        let window = |bodies| Arc::new(Performed::new(
            Tick(0), cut - Tick(1), Some(cut), bodies,
            BTreeMap::from([(name("performed_value"), Channel { values: vec![4.0; count], steps: false })]),
            Table::default(), Tick(0),
        ));
        let rows = |bodies| Performance {
            of: id, shots: BTreeMap::from([(name("near"), window(bodies))]),
        };
        use rendom_core::{Column, math::UPRIGHT};
        let body = Table::default()
            .with("place", Column::Vec3(vec![[5.0, 0.6, 0.7]; count]))
            .with("turn", Column::Turn(vec![UPRIGHT; count]))
            .with("scale", Column::Vec3(vec![[1.0; 3]; count]));
        let draft = || Draft::new(id, scene.clone(), time.clone(), Path::new(".")).unwrap();
        let snapshot = draft().finish(rows(BTreeMap::from([(name("still_box"), body)])), Strikes::default()).unwrap();
        let film = snapshot.film();
        let body = scene.object("still_box").unwrap();
        let mut state = film.state_at(cut - Tick(1)).unwrap();
        assert_eq!(state.object("still_box").unwrap().space().unwrap().middle[0], 5.0);
        let authored = film.state_at(cut).unwrap();
        assert_eq!(authored.object("still_box").unwrap().space().unwrap().middle[0], body.at[0]);
        assert_eq!(film.pose_at(body, cut).unwrap().base.unwrap().place, body.at);
        film.update_state_at(cut, &mut state).unwrap();
        assert_eq!(state.object("still_box").unwrap().pose, authored.object("still_box").unwrap().pose);
        assert_eq!(state.values, authored.values);

    }

    #[test]
    fn empty_replacement_rows_leave_an_authored_film() {
        let scene = Scene::read(
            "scene.json", include_str!("../../../tests/fixtures/first/scene.json"),
        ).unwrap();
        let time = FilmTime::read(
            "time.json", include_str!("../../../tests/fixtures/first/time.json"),
        ).unwrap();
        let snapshot = Snapshot::unperformed(scene, time, Path::new("."), 1).unwrap();
        let id = snapshot.id();
        let empty = Arc::new(Performance { of: id, shots: BTreeMap::new() });
        let cleared = snapshot.with_rows(empty).unwrap();
        let film = cleared.film();
        assert!(film.rows.is_none());
        let body = film.scene.object("still_box").unwrap();
        assert_eq!(film.pose_at(body, Tick(0)).unwrap().base.unwrap().place, body.at);
        assert!(film.state_at(Tick(0)).is_ok());
    }

    #[test]
    fn an_acted_limb_has_zero_weight_at_absent_rows_and_after_the_cut() {
        let mut raw: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/first/scene.json")).unwrap();
        let name = |word| Name::new(word).unwrap();
        raw["objects"][2]["build"] = serde_json::json!({
            "kind":"mesh","file":"actor.glb","digest":Digest::of(b"no asset read"),
            "ik":[{"name":"gaze","kind":"look_at","bone":"head","target":[0,0,1]}]
        });
        raw["acts"] = serde_json::json!([
            {"name":"look","who":"still_box","from":0.008333333333333333,"do":"look_at","at":[1,2,3]}
        ]);
        let scene = Scene::read("scene.json", &raw.to_string()).unwrap();
        let time = FilmTime::read(
            "time.json", include_str!("../../../tests/fixtures/first/time.json"),
        ).unwrap();
        let id = SceneId::of(1, &scene, &time);
        let cut = time.strikes.get(&name("cut")).unwrap();
        let count = |span: Tick| ((span.0 - 1 + ROW_STEP.0 - 1) / ROW_STEP.0 + 1) as usize;
        let rows = count(cut);
        let mut present = vec![0; rows];
        present[1..4].fill(1);
        let mut weight = vec![0.0; rows];
        weight[2] = 1.0;
        use rendom_core::Column;
        let goals = Table::default()
            .with("ik.gaze.target", Column::Vec3(vec![[1.0, 2.0, 3.0]; rows]))
            .with("ik.gaze.weight", Column::F32(weight))
            .with("ik.gaze.present", Column::U32(present));
        let near = Arc::new(Performed::new(
            Tick(0), cut - Tick(1), Some(cut), BTreeMap::from([(name("still_box"), goals)]),
            BTreeMap::new(), Table::default(), Tick(0),
        ));
        let far = Arc::new(Performed::new(
            cut, time.end - Tick(1), Some(time.end), BTreeMap::new(), BTreeMap::new(), Table::default(), Tick(0),
        ));
        for include_far in [true, false] {
            let mut shots = BTreeMap::from([(name("near"), near.clone())]);
            if include_far {
                shots.insert(name("far"), far.clone());
            }
            let made = Strikes(BTreeMap::from([(name("look.starts"), Tick(400)), (name("look.ends"), Tick(2_000))]));
            let snapshot = Draft::new(id, scene.clone(), time.clone(), Path::new(".")).unwrap()
                .finish(Performance { of: id, shots }, made).unwrap();
            let film = snapshot.film();
            let object = film.scene.object("still_box").unwrap();
            let crate::Build::Mesh { ik, .. } = &object.build else { unreachable!() };
            assert_eq!(ik[0].weight, 1.0);
            let weight = |tick| film.pose_at(object, tick).unwrap().goals.first().unwrap().weight;
            assert!(film.pose_at(object, Tick(0)).unwrap().goals.is_empty());
            assert_eq!(weight(Tick(400)), 0.0);
            assert_eq!(weight(Tick(800)), 1.0);
            assert_eq!(weight(Tick(2_000)), 0.0);
            assert_eq!(weight(cut), 0.0);
            let mut state = film.state_at(Tick(800)).unwrap();
            film.update_state_at(cut, &mut state).unwrap();
            assert_eq!(state.object("still_box").unwrap().pose.goals[0].weight, 0.0);
        }
    }

    #[test]
    fn large_authored_snapshot_defers_content_digest() {
        let mut scene = Scene::read(
            "scene.json", include_str!("../../../tests/fixtures/first/scene.json"),
        ).unwrap();
        let time = FilmTime::read(
            "time.json", include_str!("../../../tests/fixtures/first/time.json"),
        ).unwrap();
        let wall = scene.objects.iter_mut().find(|object| object.name.as_str() == "wall").unwrap();
        let crate::Build::Pieces { table, .. } = &mut wall.build else { unreachable!() };
        for column in table.columns.values_mut() {
            use rendom_core::Column;
            match column {
                Column::U32(values) => values.resize(200_000, 1),
                Column::I32(values) => values.resize(200_000, 0),
                Column::F32(values) => values.resize(200_000, 0.0),
                Column::Vec3(values) => values.resize(200_000, [1.0; 3]),
                _ => unreachable!(),
            }
        }
        table.columns.insert(Name::new("id").unwrap(), rendom_core::Column::U32((1..=200_000).collect()));
        let start = std::time::Instant::now();
        let snapshot = Snapshot::unperformed(scene, time, Path::new("."), 42).unwrap();
        assert_eq!(snapshot.revision(), 42);
        assert!(snapshot.lazy_digest.as_ref().unwrap().get().is_none());
        let prepared = start.elapsed();
        let start = std::time::Instant::now();
        let id = snapshot.id();
        assert_eq!(snapshot.lazy_digest.as_ref().unwrap().get(), Some(&id.digest));
        eprintln!("200,000 pieces: prepare {prepared:?}, requested content digest {:?}", start.elapsed());
    }

    #[test]
    fn unknown_act_destination_is_refused_by_name() {
        let mut value: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/first/scene.json")).unwrap();
        value["acts"] = serde_json::json!([{
            "name":"go","who":"still_box","from":0,"do":"walk_to","to":"nobody_here"
        }]);
        let error = Scene::read("scene.json", &value.to_string()).unwrap_err();
        assert!(error.to_string().contains("nobody_here"), "{error:?}");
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
        assert_eq!(crate::wind_field(&scene, &time.strikes).err().unwrap().code, "perform.missing");
        assert_eq!(
            crate::object_pose_at(&scene, scene.object("still_box").unwrap(), &time.strikes, Tick(0))
                .unwrap_err().code,
            "perform.missing"
        );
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
            let bodies = {
                let count = ((end - first - Tick(1)).0 + ROW_STEP.0 - 1).div_euclid(ROW_STEP.0) as usize + 1;
                use rendom_core::{Column, math::UPRIGHT};
                let body = Table::default()
                    .with("place", Column::Vec3(vec![[0.0; 3]; count]))
                    .with("turn", Column::Turn(vec![UPRIGHT; count]))
                    .with("scale", Column::Vec3(vec![[1.0; 3]; count]));
                BTreeMap::from([(name("still_box"), body)])
            };
            rows.shots.insert(
                shot.name.clone(),
                Arc::new(Performed::new(
                    first,
                    end - Tick(1),
                    Some(end),
                    bodies,
                    BTreeMap::new(),
                    Table::default(),
                    Tick(0),
                )),
            );
        }
        let bad = |shot| {
            let mut rows = rows.clone();
            rows.shots.insert(name("far"), Arc::new(shot));
            rows
        };
        let far = &rows.shots[&name("far")];
        let replace = |end, bodies, channels| Performed::new(
            far.first, far.known, end, bodies, channels, Table::default(), Tick(0),
        );
        let no_body = bad(replace(far.end, BTreeMap::new(), BTreeMap::new()));
        assert_eq!(draft().finish(no_body.clone(), made()).unwrap_err().code, "perform.missing");
        let body = Table::default().with("scale", rendom_core::Column::Vec3(
            vec![[1.0; 3]; far.bodies[&name("still_box")].rows()],
        ));
        let no_place = bad(replace(far.end, BTreeMap::from([(name("still_box"), body)]), BTreeMap::new()));
        assert_eq!(draft().finish(no_place, made()).unwrap_err().code, "perform.missing");
        let open = bad(replace(None, far.bodies.iter().map(|(n, body)| (n.clone(), body.to_table())).collect(), BTreeMap::new()));
        assert_eq!(draft().finish(open, made()).unwrap_err().code, "perform.missing");
        let channels = BTreeMap::from([(name("window_light"), Channel {
            values: vec![9.0; far.bodies[&name("still_box")].rows()], steps: false,
        })]);
        let clash = bad(replace(far.end, far.bodies.iter().map(|(n, body)| (n.clone(), body.to_table())).collect(), channels));
        assert_eq!(draft().finish(clash, made()).unwrap_err().code, "perform.two_writers");
        let far_first = far.first;
        let film = draft().finish(rows, made()).unwrap();
        assert_eq!(film.with_rows(Arc::new(no_body)).unwrap_err().code, "perform.missing");
        assert_eq!(film.film().pose_at(scene.object("still_box").unwrap(), far_first).unwrap().base.unwrap().place, [0.0; 3]);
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
