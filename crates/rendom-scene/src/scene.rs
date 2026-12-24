//! The scene with plain places. Relations such as "right of the hall" are solved before, by
//! `rendom-layout`.

use rendom_core::math::{Turn, Vec3, turn_around};
use rendom_core::{Camera, Column, Error, Failure, Name, ObjectId, Table, When};
use rendom_motion::evaluate::engine_operators;
use rendom_motion::{Graph, Operator};
use serde::{Deserialize, Serialize};
use serde_json::error::Category;
use std::collections::{BTreeMap, BTreeSet};

/// The schema this version reads.
pub const SCHEMA: &str = "rendom.scene/1";

/// A whole film without its times: those are in [`rendom_core::FilmTime`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scene {
    /// [`SCHEMA`].
    pub schema: String,
    /// Name of the film.
    pub name: Name,
    /// The shape of the picture, width and height. Only their ratio counts.
    pub frame: [u32; 2],
    /// Source of all random choices of the film.
    pub seed: u64,
    /// The film's own shader functions and operators.
    #[serde(default)]
    pub film: Film,
    /// Everything that can be seen.
    pub objects: Vec<Object>,
    /// Things one speaks about together.
    #[serde(default)]
    pub groups: Vec<Group>,
    /// Materials, lights, fog and water, by name.
    #[serde(default)]
    pub looks: BTreeMap<Name, Look>,
    /// Numbers that change with film time, by name: `window_light`.
    #[serde(default)]
    pub tracks: BTreeMap<Name, Track>,
    /// The shots in the order of the film.
    pub shots: Vec<Shot>,
}

/// One named thing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Object {
    /// Stable name.
    pub name: Name,
    /// What it is compared with (`docs/SCALE.md`). Carried here, checked by `rendom-layout`.
    pub class: String,
    /// Full width, depth and height in metres.
    pub size: Vec3,
    /// Why the size may lie outside its class.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_reason: Option<String>,
    /// The middle of its box in the world.
    pub at: Vec3,
    /// Turn around Z in degrees, counterclockwise seen from above.
    #[serde(default)]
    pub yaw: f32,
    /// Name of its material in [`Scene::looks`].
    pub look: Name,
    /// What it is made of.
    #[serde(default)]
    pub build: Build,
}

/// What an object is made of.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Build {
    /// One solid piece as large as the object.
    Solid {
        /// Attributes its operators need, one row: `start_place`, `arrive`.
        #[serde(default)]
        extra: Table,
        /// How it moves.
        #[serde(default)]
        operators: Graph,
    },
    /// Many pieces, with places in the world.
    Pieces {
        /// One row for each piece.
        table: Table,
        /// How they move.
        #[serde(default)]
        operators: Graph,
    },
    /// Many points, with places in the world.
    Points {
        /// One row for each point.
        table: Table,
        /// How they move.
        #[serde(default)]
        operators: Graph,
    },
    /// The flat top of the object's box, such as water or a table.
    Plane,
    /// A part of the film's distance field; its box says where it is.
    Field,
}

impl Default for Build {
    fn default() -> Self {
        Self::Solid {
            extra: Table::default(),
            operators: Graph::default(),
        }
    }
}

/// Things with one name together.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Group {
    /// Stable name, different from all objects.
    pub name: Name,
    /// Objects and other groups.
    pub members: Vec<Name>,
    /// One metre here stands for so many real ones. Carried, never applied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<f32>,
}

/// A material, light, fog or water as named numbers. Which kinds and values exist is decided
/// by the crate that draws them; the scene only carries them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Look {
    /// `material.slate`, `light.key`, `air.fog`; for a look with its own shader `material.film`.
    pub kind: Name,
    /// A Slang file of the film with `film_surface`, relative to the scene file. It becomes a
    /// pass of its own, so that a change in it compiles nothing else.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface: Option<String>,
    /// Values that differ from the default of the kind; all values of a look of the film.
    #[serde(default)]
    pub values: BTreeMap<Name, Vec<f32>>,
}

/// What the film brings along besides the surfaces of its looks. Each function has its own
/// Slang file, relative to the scene file; the signatures stand in `film.slang`. Without a
/// file the engine's own is used.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Film {
    /// File with `film_distance`, the film's distance field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub distance: Option<String>,
    /// File with `film_light`, which replaces the light of the engine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub light: Option<String>,
    /// File with `film_air`, which is added to the engine's fog.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub air: Option<String>,
    /// Operators of the film.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub operators: Vec<Operator>,
}

/// The way from one key to the next.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Ease {
    /// Evenly.
    #[default]
    Line,
    /// Not at all; it jumps at the next key.
    Hold,
}

/// One value of a track.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrackKey {
    /// When.
    pub at: When,
    /// The value there.
    pub value: f32,
    /// The way to the next key.
    #[serde(default)]
    pub ease: Ease,
}

/// A number that changes with film time. Before the first and after the last key it stands still.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Track {
    /// The keys in the order of time.
    pub keys: Vec<TrackKey>,
}

/// The camera at one time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraKey {
    /// When.
    pub at: When,
    /// The way to the next key.
    #[serde(default)]
    pub ease: Ease,
    /// Place, target and lens.
    #[serde(flatten)]
    pub camera: Camera,
}

/// A stretch of the film without a cut.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shot {
    /// Stable name.
    pub name: Name,
    /// Its first tick.
    pub from: When,
    /// The first tick after it.
    pub to: When,
    /// How much of each frame's time the shutter is open, 0 to 1. 0: no motion blur.
    #[serde(default)]
    pub shutter: f32,
    /// The camera, in the order of time.
    pub camera: Vec<CameraKey>,
}

fn refused(code: &str, message: String, next: &str) -> Error {
    Error::new(Failure::Refused, code, message, next)
}

impl Object {
    /// Its number on the card.
    pub fn id(&self) -> ObjectId {
        self.name.object_id()
    }

    /// Its turn in the world.
    pub fn turn(&self) -> Turn {
        turn_around([0.0, 0.0, 1.0], self.yaw.to_radians())
    }

    /// Table and motion of its pieces. A solid object is a table of one row, whose id is 1.
    /// `None` for planes, fields and points.
    pub fn pieces(&self) -> Option<(Table, &Graph)> {
        match &self.build {
            Build::Solid { extra, operators } => {
                let table = extra
                    .clone()
                    .with("id", Column::U32(vec![1]))
                    .with("rest_place", Column::Vec3(vec![self.at]))
                    .with("rest_turn", Column::Turn(vec![self.turn()]))
                    .with("full_size", Column::Vec3(vec![self.size]));
                Some((table, operators))
            }
            Build::Pieces { table, operators } => Some((table.clone(), operators)),
            _ => None,
        }
    }
}

impl Scene {
    /// Reads a scene and checks its form. A mistake in the text names file and line.
    pub fn read(file: &str, text: &str) -> Result<Self, Error> {
        let scene: Self = serde_json::from_str(text).map_err(|error| {
            let message = error.to_string();
            let code = match error.classify() {
                Category::Data if message.starts_with("unknown field") => "scene.unknown_key",
                Category::Data => "scene.invalid_value",
                _ => "scene.invalid_json",
            };
            refused(
                code,
                message,
                "correct this line; docs/ARCHITECTURE.md, section 11, shows the form",
            )
            .at(file, error.line() as u32)
        })?;
        Error::all(scene.check()).map_or(Ok(scene), Err)
    }

    /// An object by name.
    pub fn object(&self, name: &str) -> Option<&Object> {
        self.objects
            .iter()
            .find(|object| object.name.as_str() == name)
    }

    /// Everything that is wrong with names, references and tables. Sizes are only carried.
    pub fn check(&self) -> Vec<Error> {
        let mut errors = Vec::new();
        if self.schema != SCHEMA {
            errors.push(refused(
                "scene.schema",
                format!("schema \"{}\" is not \"{SCHEMA}\"", self.schema),
                "write the schema this version reads",
            ));
        }
        if self.frame.contains(&0) {
            errors.push(refused(
                "scene.frame",
                format!("{:?} is not a picture", self.frame),
                "write width and height: [1080, 1920]",
            ));
        }
        let mut names = BTreeSet::new();
        let all = self.objects.iter().map(|o| &o.name);
        for name in all.chain(self.groups.iter().map(|g| &g.name)) {
            if !names.insert(name) {
                errors.push(refused(
                    "scene.duplicate_name",
                    format!("\"{name}\" is used twice"),
                    "give each object and group its own name",
                ));
            }
        }
        let mut ids = BTreeMap::new();
        for object in &self.objects {
            if let Some(other) = ids.insert(object.id(), &object.name)
                && *other != object.name
            {
                errors.push(refused(
                    "scene.id_twice",
                    format!("\"{other}\" and \"{}\" get the same number", object.name),
                    "rename one of them",
                ));
            }
            if !self.looks.contains_key(&object.look) {
                errors.push(self.unknown("look", &object.look, self.looks.keys()));
            }
            if object.build == Build::Field && self.film.distance.is_none() {
                errors.push(refused(
                    "scene.no_field",
                    format!(
                        "\"{}\" is a field, but the film has no distance function",
                        object.name
                    ),
                    "name its file under \"film\": {\"distance\": \"field.slang\"}",
                ));
            }
            let mut operators = engine_operators();
            operators.extend(self.film.operators.iter().cloned());
            if let Some((table, graph)) = object.pieces() {
                errors.extend(table.check_pieces());
                errors.extend(graph.check(&operators, &table));
            }
            if let Build::Points {
                table,
                operators: graph,
            } = &object.build
            {
                errors.extend(table.check_points());
                errors.extend(graph.check(&operators, table));
            }
        }
        for member in self.groups.iter().flat_map(|group| &group.members) {
            if !names.contains(member) {
                errors.push(self.unknown("object or group", member, names.iter().copied()));
            }
        }
        for shot in self.shots.iter().filter(|shot| shot.camera.is_empty()) {
            errors.push(refused(
                "scene.no_camera",
                format!("shot \"{}\" has no camera", shot.name),
                "give it at least one key with at, pos, target and vfov",
            ));
        }
        errors
    }

    fn unknown<'a>(&self, what: &str, name: &Name, known: impl Iterator<Item = &'a Name>) -> Error {
        let known: Vec<&str> = known.map(Name::as_str).collect();
        Error::new(
            Failure::NotFound,
            "scene.unknown_name",
            format!("no {what} \"{name}\"; known: {}", known.join(", ")),
            "rendom scene show",
        )
    }
}
