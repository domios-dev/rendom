//! The scene with plain places. Relations such as "right of the hall" are solved before, by
//! `rendom-layout`.

use rendom_core::math::{Turn, Vec3, add, cross, dot, rotate, sub, turn_around};
use rendom_core::{
    Camera, Column, Digest, Error, Failure, FilmTime, Name, ObjectId, PieceNow, Strikes, Table,
    Tick, When,
};
use rendom_motion::evaluate::{engine_operators, pieces_at};
use rendom_motion::{Graph, Operator, Value};
use serde::{Deserialize, Serialize};
use serde_json::error::Category;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// The schema this version reads for a scene file.
pub const SCHEMA: &str = "rendom.scene/1";

/// The schema this version reads for an external piece or point table file.
pub const TABLE_SCHEMA: &str = "rendom.table/1";

/// Keys belonging to `rendom-layout` relations rather than a plain scene.
const OBJECT_RELATION_KEYS: &[&str] = &[
    "on", "lift", "left_of", "right_of", "front_of", "behind", "gap", "align", "inside", "screen",
];
const GROUP_RELATION_KEYS: &[&str] = &["centre_x", "center_x"];
const CAMERA_WISH_KEYS: &[&str] = &["want", "eye_z", "round"];

const ROOT_KEYS: &[&str] = &[
    "schema", "name", "frame", "seed", "film", "objects", "groups", "looks", "tracks", "shots",
];
const OBJECT_KEYS: &[&str] = &[
    "name",
    "class",
    "size",
    "size_reason",
    "at",
    "yaw",
    "look",
    "build",
];
const GROUP_KEYS: &[&str] = &["name", "members", "scale"];
const SHOT_KEYS: &[&str] = &["name", "from", "to", "shutter", "camera"];
const CAMERA_KEY_KEYS: &[&str] = &[
    "at", "ease", "pos", "target", "vfov", "focus", "aperture", "shift",
];
const TRACK_KEY_KEYS: &[&str] = &["at", "value", "ease"];
const LOOK_KEYS: &[&str] = &["kind", "surface", "values"];
const FILM_KEYS: &[&str] = &["distance", "light", "air", "operators"];

/// Who made an external table file: script, parameters, and a digest of both.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TableMaker {
    /// Script or generator that produced the table (e.g. `"make_tower.py"`).
    pub script: String,
    /// Named parameters passed to the generator.
    #[serde(default)]
    pub parameters: BTreeMap<String, serde_json::Value>,
    /// SHA-256 digest of script and parameters.
    pub digest: Digest,
}

/// An external table file referenced by `"table": {"file": "tables/tower_wall.5a46bf0d.json", "digest": "..."}`.
///
/// The versioned `schema` (`rendom.table/1`) allows future binary table formats without changing
/// scene files.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TableFile {
    /// [`TABLE_SCHEMA`].
    pub schema: String,
    /// Provenance of the generated table.
    pub maker: TableMaker,
    /// The columns, in the exact same JSON form as an inline [`Table`].
    pub columns: Table,
}

impl TableFile {
    /// Reads and validates an external table file from JSON text.
    pub fn read(file: &str, text: &str) -> Result<Self, Error> {
        let table: Self = serde_json::from_str(text).map_err(|error| {
            let message = error.to_string();
            let code = match error.classify() {
                Category::Data if message.starts_with("unknown field") => "table.unknown_key",
                Category::Data => "table.invalid_value",
                _ => "table.invalid_json",
            };
            refused(
                code,
                message,
                "regenerate the table file or repair this line; schema is rendom.table/1",
            )
            .at(file, error.line() as u32)
        })?;
        let lines = scan_json_lines(text);
        let line_of = |path: &str| lines.get(path).copied().unwrap_or(1);
        let mut errors = Vec::new();
        if table.schema != TABLE_SCHEMA {
            errors.push(
                refused(
                    "table.schema",
                    format!("table schema \"{}\" is not \"{TABLE_SCHEMA}\"", table.schema),
                    "write \"schema\": \"rendom.table/1\" or regenerate the table",
                )
                .at(file, line_of("/schema")),
            );
        }
        if table.maker.script.trim().is_empty() {
            errors.push(
                refused(
                    "table.maker",
                    "table maker \"script\" is empty".into(),
                    "record the script that generated this table under \"maker\"",
                )
                .at(file, line_of("/maker/script")),
            );
        }
        Error::all(errors).map_or(Ok(table), Err)
    }
}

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
    /// Stable name, without dots (`tower_wall`).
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
///
/// Places (`rest_place`, `start_place`) and turns (`rest_turn`) in a table are stored in the
/// object's own unturned space (counting from `at` with `yaw = 0`). [`Object::pieces`] and
/// [`Object::points`] apply `at` and `yaw` once on the processor so motion, geometry and the card
/// always receive world places and turns.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Build {
    /// One solid piece as large as the object.
    Solid {
        /// Attributes its operators need, one row in object space: `start_place`, `arrive`.
        #[serde(default)]
        extra: Table,
        /// How it moves.
        #[serde(default)]
        operators: Graph,
    },
    /// Many pieces, with places and turns relative to the object's middle, unturned.
    Pieces {
        /// One row for each piece, in object space.
        table: Table,
        /// How they move.
        #[serde(default)]
        operators: Graph,
    },
    /// Many points, with places relative to the object's middle, unturned.
    Points {
        /// One row for each point, in object space.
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
    /// Stable name, without dots, different from all objects.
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
    /// Smooth start and smooth stop (cubic smoothstep); never overshoots.
    Smooth,
    /// Accelerates smoothly from zero speed (`u^2`); never overshoots.
    In,
    /// Decelerates smoothly to zero speed (`1 - (1 - u)^2`); never overshoots.
    #[serde(alias = "stop")]
    Out,
    /// Monotone cubic Hermite (PCHIP) spline across adjacent `spline` keys:
    /// continuous position and speed, never overshoots its keys.
    Spline,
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

/// Quaternion composition: `a` after `b`.
fn turn_after(a: Turn, b: Turn) -> Turn {
    let [ax, ay, az, aw] = a;
    let [bx, by, bz, bw] = b;
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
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

    /// Transforms an object-space table into world space by applying `self.yaw` and `self.at`.
    ///
    /// - `rest_place` and `start_place` are rotated by `yaw` and shifted by `at`.
    /// - `rest_turn` is left-multiplied by `self.turn()` (and inserted if omitted with non-zero
    ///   `yaw` on pieces). Because `arrival` right-multiplies `spin` in the piece's own frame,
    ///   spin turns automatically with the object while `lift` stays upright along +Z.
    /// - `anchor_place`, `anchor_turn` and `pattern_offset` stay in the piece's own frame.
    fn place_table_in_world(&self, source: &Table, with_turns: bool) -> Table {
        let obj_turn = self.turn();
        let has_yaw = self.yaw != 0.0;
        let has_shift = self.at != [0.0, 0.0, 0.0];
        let mut table = source.clone();

        if has_yaw || has_shift {
            for col_name in ["rest_place", "start_place"] {
                if let Some(places) = source.vec3s(col_name) {
                    let moved: Vec<Vec3> = places
                        .iter()
                        .map(|&p| {
                            let rotated = if has_yaw { rotate(obj_turn, p) } else { p };
                            add(self.at, rotated)
                        })
                        .collect();
                    table = table.with(col_name, Column::Vec3(moved));
                }
            }
        }

        if with_turns && has_yaw {
            if let Some(turns) = source.turns("rest_turn") {
                let turned: Vec<Turn> = turns.iter().map(|&q| turn_after(obj_turn, q)).collect();
                table = table.with("rest_turn", Column::Turn(turned));
            } else if source.rows() > 0 {
                table = table.with("rest_turn", Column::Turn(vec![obj_turn; source.rows()]));
            }
        }

        table
    }

    /// Table and motion of its pieces, transformed into world space. A solid object is a table
    /// of one row, whose id is 1. `None` for planes, fields and points.
    pub fn pieces(&self) -> Option<(Table, &Graph)> {
        match &self.build {
            Build::Solid { extra, operators } => {
                let table = self
                    .place_table_in_world(extra, false)
                    .with("id", Column::U32(vec![1]))
                    .with("rest_place", Column::Vec3(vec![self.at]))
                    .with("rest_turn", Column::Turn(vec![self.turn()]))
                    .with("full_size", Column::Vec3(vec![self.size]));
                Some((table, operators))
            }
            Build::Pieces { table, operators } => {
                Some((self.place_table_in_world(table, true), operators))
            }
            _ => None,
        }
    }

    /// Table and motion of its points, transformed into world space. `None` for non-point builds.
    pub fn points(&self) -> Option<(Table, &Graph)> {
        match &self.build {
            Build::Points { table, operators } => {
                Some((self.place_table_in_world(table, false), operators))
            }
            _ => None,
        }
    }

    /// Evaluates every piece of this object at `tick` in world space on the processor.
    /// `None` for planes, fields and points.
    pub fn pieces_at(&self, strikes: &Strikes, tick: Tick) -> Result<Option<Vec<PieceNow>>, Error> {
        let Some((table, operators)) = self.pieces() else {
            return Ok(None);
        };
        pieces_at(&table, self.id(), operators, strikes, tick).map(Some)
    }
}

impl Scene {
    /// Reads a scene from pure text and checks its form. Every mistake reports its place and next
    /// step, and all mistakes found in one pass are returned together.
    ///
    /// If any object references an external table file (`"table": {"file": "..."}`), use
    /// [`Scene::load`] or [`Scene::load_file`] instead.
    pub fn read(file: &str, text: &str) -> Result<Self, Error> {
        Self::load_inner(file, text, None)
    }

    /// Reads a scene and loads every external table file
    /// (`"table": {"file": "tables/tower_wall.5a46bf0d.json", "digest": "..."}`) through
    /// `read_file`. `read_file` receives the relative path written in the scene, so tests need no
    /// disk. Missing, damaged or unfitting table files are reported with file, line where
    /// possible, and next step.
    pub fn load<F>(file: &str, text: &str, mut read_file: F) -> Result<Self, Error>
    where
        F: FnMut(&str) -> Result<String, String>,
    {
        Self::load_inner(file, text, Some(&mut read_file))
    }

    /// Loads a scene file from disk together with any external table files relative to its folder.
    pub fn load_file(path: impl AsRef<Path>) -> Result<Self, Error> {
        let path = path.as_ref();
        let file_label = path.to_string_lossy().into_owned();
        let text = std::fs::read_to_string(path).map_err(|error| {
            Error::new(
                Failure::NotFound,
                "scene.missing",
                format!("cannot read scene \"{file_label}\": {error}"),
                "check the path to the scene file",
            )
        })?;
        let folder = path.parent().unwrap_or_else(|| Path::new("."));
        Self::load(&file_label, &text, |rel| {
            std::fs::read_to_string(folder.join(rel)).map_err(|error| error.to_string())
        })
    }

    fn load_inner(
        file: &str,
        text: &str,
        mut read_file: Option<&mut dyn FnMut(&str) -> Result<String, String>>,
    ) -> Result<Self, Error> {
        let mut value: serde_json::Value = serde_json::from_str(text).map_err(|error| {
            refused(
                "scene.invalid_json",
                error.to_string(),
                "correct this line; docs/ARCHITECTURE.md, section 11, shows the form",
            )
            .at(file, error.line() as u32)
        })?;
        let lines = scan_json_lines(text);

        let mut pre_errors = check_raw_value(file, &value, &lines);
        let mut table_sources: BTreeMap<usize, String> = BTreeMap::new();
        let mut resolved_any = false;

        if let Some(objects) = value.get_mut("objects").and_then(|v| v.as_array_mut()) {
            for (i, obj_val) in objects.iter_mut().enumerate() {
                let obj_path = format!("/objects/{i}");
                let table_path = format!("{obj_path}/build/table");
                let line = lines
                    .get(&table_path)
                    .or_else(|| lines.get(&obj_path))
                    .copied()
                    .unwrap_or(1);
                let Some(obj) = obj_val.as_object_mut() else {
                    continue;
                };
                let label = obj
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("<unnamed>")
                    .to_owned();
                let Some(build) = obj.get_mut("build").and_then(|v| v.as_object_mut()) else {
                    continue;
                };
                let is_table_build = matches!(
                    build.get("kind").and_then(|v| v.as_str()),
                    Some("pieces" | "points")
                );
                if !is_table_build {
                    continue;
                }
                let Some(table_obj) = build.get("table").and_then(|v| v.as_object()) else {
                    continue;
                };
                if !table_obj.contains_key("file") {
                    continue;
                }
                let mut bad_ref = false;
                for key in table_obj.keys() {
                    if key != "file" && key != "digest" {
                        pre_errors.push(
                            refused(
                                "scene.unknown_key",
                                format!(
                                    "unknown field `{key}` in table reference of object \"{label}\"; allowed: file, digest"
                                ),
                                "write \"table\": {\"file\": \"tables/name.<digest8>.json\", \"digest\": \"...\"}",
                            )
                            .at(file, line),
                        );
                        bad_ref = true;
                    }
                }
                let Some(rel) = table_obj.get("file").and_then(|v| v.as_str()) else {
                    pre_errors.push(
                        refused(
                            "scene.invalid_value",
                            format!("object \"{label}\" table \"file\" must be a relative path string"),
                            "write \"table\": {\"file\": \"tables/name.<digest8>.json\"}",
                        )
                        .at(file, line),
                    );
                    continue;
                };
                if rel.trim().is_empty() || Path::new(rel).is_absolute() {
                    pre_errors.push(
                        refused(
                            "table.invalid_path",
                            format!(
                                "object \"{label}\" table path \"{rel}\" must be a non-empty path relative to the scene file"
                            ),
                            "write a relative path such as \"tables/tower_wall.5a46bf0d.json\"",
                        )
                        .at(file, line),
                    );
                    continue;
                }
                let expected_digest = match table_obj.get("digest") {
                    None => None,
                    Some(v) => match v.as_str() {
                        Some(s) => match Digest::try_from(s.to_owned()) {
                            Ok(d) => Some(d),
                            Err(err) => {
                                pre_errors.push(err.at(file, line));
                                bad_ref = true;
                                None
                            }
                        },
                        None => {
                            pre_errors.push(
                                refused(
                                    "table.invalid_value",
                                    format!(
                                        "object \"{label}\" table \"digest\" must be a 64-digit hex string"
                                    ),
                                    "write the SHA-256 hex digest of the table file",
                                )
                                .at(file, line),
                            );
                            bad_ref = true;
                            None
                        }
                    },
                };
                if bad_ref {
                    continue;
                }
                let rel = rel.to_owned();
                let Some(reader) = read_file.as_deref_mut() else {
                    pre_errors.push(
                        refused(
                            "scene.external_table",
                            format!(
                                "object \"{label}\" stores its table in \"{rel}\"; Scene::read handles pure text only"
                            ),
                            "load the scene with Scene::load or Scene::load_file",
                        )
                        .at(file, line),
                    );
                    continue;
                };
                match reader(&rel) {
                    Err(reason) => {
                        pre_errors.push(
                            Error::new(
                                Failure::NotFound,
                                "table.missing",
                                format!(
                                    "cannot read table file \"{rel}\" for object \"{label}\": {reason}"
                                ),
                                format!("generate or restore \"{rel}\", or check the path in {file}"),
                            )
                            .at(file, line),
                        );
                    }
                    Ok(table_text) => {
                        if let Some(expected) = expected_digest {
                            let actual = Digest::of(table_text.as_bytes());
                            if actual != expected {
                                pre_errors.push(
                                    refused(
                                        "table.digest_mismatch",
                                        format!(
                                            "table file \"{rel}\" has digest {actual}, but {file} expects {expected}"
                                        ),
                                        &format!(
                                            "restore the matching table file for {expected}, or regenerate the scene"
                                        ),
                                    )
                                    .at(file, line),
                                );
                                continue;
                            }
                        }
                        match TableFile::read(&rel, &table_text) {
                            Err(err) => {
                                pre_errors.push(Error {
                                    more: Vec::new(),
                                    ..err.clone()
                                });
                                pre_errors.extend(err.more);
                            }
                            Ok(tf) => {
                                let cols = serde_json::to_value(&tf.columns).map_err(|e| {
                                    refused(
                                        "table.invalid_value",
                                        e.to_string(),
                                        "regenerate the table file",
                                    )
                                    .at(&rel, 1)
                                })?;
                                build.insert("table".to_owned(), cols);
                                table_sources.insert(i, rel);
                                resolved_any = true;
                            }
                        }
                    }
                }
            }
        }

        if let Some(error) = Error::all(pre_errors) {
            return Err(error);
        }

        let scene: Self = if resolved_any {
            serde_json::from_value(value).map_err(|error| {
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
                .at(file, 1)
            })?
        } else {
            serde_json::from_str(text).map_err(|error| {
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
            })?
        };
        Error::all(scene.check_located(Some((file, &lines)), &table_sources)).map_or(Ok(scene), Err)
    }

    /// An object by name.
    pub fn object(&self, name: &str) -> Option<&Object> {
        self.objects
            .iter()
            .find(|object| object.name.as_str() == name)
    }

    /// A group by name.
    pub fn group(&self, name: &str) -> Option<&Group> {
        self.groups.iter().find(|group| group.name.as_str() == name)
    }

    /// Everything that is wrong with names, references, shapes and tables. Sizes are only
    /// carried (class limits are checked by `rendom-layout`).
    pub fn check(&self) -> Vec<Error> {
        self.check_located(None, &BTreeMap::new())
    }

    /// Checks every time reference, shot boundary, and key ordering against `time`.
    pub fn check_time(&self, time: &FilmTime) -> Vec<Error> {
        let mut errors = Vec::new();
        let mut shot_spans: Vec<(Tick, Tick, &str)> = Vec::new();
        for shot in &self.shots {
            let from = shot.from.resolve(&time.strikes);
            let to = shot.to.resolve(&time.strikes);
            if let Err(err) = &from {
                errors.push(err.clone());
            }
            if let Err(err) = &to {
                errors.push(err.clone());
            }
            if let (Ok(from), Ok(to)) = (from, to) {
                if from >= to {
                    errors.push(refused(
                        "scene.shot_order",
                        format!(
                            "shot \"{}\" starts at tick {} which is not before its end {}",
                            shot.name, from.0, to.0
                        ),
                        "make shot.from strictly earlier than shot.to",
                    ));
                } else {
                    shot_spans.push((from, to, shot.name.as_str()));
                }
            }
            let mut prev_tick: Option<Tick> = None;
            for key in &shot.camera {
                match key.at.resolve(&time.strikes) {
                    Err(err) => errors.push(err),
                    Ok(tick) => {
                        if let Some(prev) = prev_tick
                            && tick <= prev
                        {
                            errors.push(refused(
                                "scene.key_order",
                                format!(
                                    "camera keys in shot \"{}\" are not strictly increasing (tick {} after {})",
                                    shot.name, tick.0, prev.0
                                ),
                                "order camera keys in strictly increasing time",
                            ));
                        }
                        prev_tick = Some(tick);
                    }
                }
            }
        }
        for pair in shot_spans.windows(2) {
            let (prev_from, prev_to, prev_name) = pair[0];
            let (cur_from, _, cur_name) = pair[1];
            if cur_from < prev_to {
                errors.push(refused(
                    "scene.shot_overlap",
                    format!(
                        "shot \"{cur_name}\" (from {}) overlaps or precedes \"{prev_name}\" ({}..{})",
                        cur_from.0, prev_from.0, prev_to.0
                    ),
                    "order shots without overlap",
                ));
            }
        }
        for (name, track) in &self.tracks {
            let mut prev_tick: Option<Tick> = None;
            for key in &track.keys {
                match key.at.resolve(&time.strikes) {
                    Err(err) => errors.push(err),
                    Ok(tick) => {
                        if let Some(prev) = prev_tick
                            && tick <= prev
                        {
                            errors.push(refused(
                                "scene.key_order",
                                format!(
                                    "track \"{name}\" keys are not strictly increasing (tick {} after {})",
                                    tick.0, prev.0
                                ),
                                "order track keys in strictly increasing time",
                            ));
                        }
                        prev_tick = Some(tick);
                    }
                }
            }
        }
        for object in &self.objects {
            let ops = match &object.build {
                Build::Solid { operators, .. }
                | Build::Pieces { operators, .. }
                | Build::Points { operators, .. } => &operators.nodes,
                Build::Plane | Build::Field => continue,
            };
            for node in ops {
                for value in node.set.values() {
                    if let Value::Time(when) = value
                        && let Err(err) = when.resolve(&time.strikes)
                    {
                        errors.push(err);
                    }
                }
            }
        }
        errors
    }

    fn check_located(
        &self,
        located: Option<(&str, &BTreeMap<String, u32>)>,
        table_sources: &BTreeMap<usize, String>,
    ) -> Vec<Error> {
        let locate = |err: Error, path: &str, fallback_path: &str| -> Error {
            if let Some((file, lines)) = located {
                let line = lines
                    .get(path)
                    .or_else(|| lines.get(fallback_path))
                    .copied()
                    .unwrap_or(1);
                err.at(file, line)
            } else {
                err
            }
        };

        let mut errors = Vec::new();
        if self.schema != SCHEMA {
            errors.push(locate(
                refused(
                    "scene.schema",
                    format!("schema \"{}\" is not \"{SCHEMA}\"", self.schema),
                    "write the schema this version reads",
                ),
                "/schema",
                "",
            ));
        }
        if self.frame.contains(&0) {
            errors.push(locate(
                refused(
                    "scene.frame",
                    format!("{:?} is not a picture", self.frame),
                    "write width and height: [1080, 1920]",
                ),
                "/frame",
                "",
            ));
        }
        let mut names = BTreeSet::new();
        for (i, object) in self.objects.iter().enumerate() {
            if object.name.as_str().contains('.') {
                let suggested = object.name.as_str().replace('.', "_");
                errors.push(locate(
                    refused(
                        "scene.dotted_name",
                        format!(
                            "object name \"{}\" must not contain a dot (dots are for strikes and kinds)",
                            object.name
                        ),
                        &format!("rename \"{}\" to \"{suggested}\"", object.name),
                    ),
                    &format!("/objects/{i}/name"),
                    &format!("/objects/{i}"),
                ));
            }
            if !names.insert(&object.name) {
                errors.push(locate(
                    refused(
                        "scene.duplicate_name",
                        format!("\"{}\" is used twice", object.name),
                        "give each object and group its own name",
                    ),
                    &format!("/objects/{i}/name"),
                    &format!("/objects/{i}"),
                ));
            }
        }
        for (j, group) in self.groups.iter().enumerate() {
            if group.name.as_str().contains('.') {
                let suggested = group.name.as_str().replace('.', "_");
                errors.push(locate(
                    refused(
                        "scene.dotted_name",
                        format!(
                            "group name \"{}\" must not contain a dot (dots are for strikes and kinds)",
                            group.name
                        ),
                        &format!("rename \"{}\" to \"{suggested}\"", group.name),
                    ),
                    &format!("/groups/{j}/name"),
                    &format!("/groups/{j}"),
                ));
            }
            if !names.insert(&group.name) {
                errors.push(locate(
                    refused(
                        "scene.duplicate_name",
                        format!("\"{}\" is used twice", group.name),
                        "give each object and group its own name",
                    ),
                    &format!("/groups/{j}/name"),
                    &format!("/groups/{j}"),
                ));
            }
        }

        let mut operators = engine_operators();
        operators.extend(self.film.operators.iter().cloned());

        let mut ids = BTreeMap::new();
        for (i, object) in self.objects.iter().enumerate() {
            let obj_path = format!("/objects/{i}");
            if let Some(other) = ids.insert(object.id(), &object.name)
                && *other != object.name
            {
                errors.push(locate(
                    refused(
                        "scene.id_twice",
                        format!("\"{other}\" and \"{}\" get the same number", object.name),
                        "rename one of them",
                    ),
                    &format!("{obj_path}/name"),
                    &obj_path,
                ));
            }
            if !self.looks.contains_key(&object.look) {
                errors.push(locate(
                    self.unknown("look", &object.look, self.looks.keys()),
                    &format!("{obj_path}/look"),
                    &obj_path,
                ));
            }
            if object.size.iter().any(|s| !s.is_finite() || *s <= 0.0) {
                errors.push(locate(
                    refused(
                        "scene.bad_size",
                        format!(
                            "object \"{}\" has non-positive or non-finite size {:?}",
                            object.name, object.size
                        ),
                        "give each object positive full width, depth and height in metres",
                    ),
                    &format!("{obj_path}/size"),
                    &obj_path,
                ));
            }
            if object.at.iter().any(|x| !x.is_finite()) || !object.yaw.is_finite() {
                errors.push(locate(
                    refused(
                        "scene.invalid_value",
                        format!("object \"{}\" has a non-finite place or yaw", object.name),
                        "write finite numbers for at and yaw",
                    ),
                    &format!("{obj_path}/at"),
                    &obj_path,
                ));
            }
            if object.build == Build::Field && self.film.distance.is_none() {
                errors.push(locate(
                    refused(
                        "scene.no_field",
                        format!(
                            "\"{}\" is a field, but the film has no distance function",
                            object.name
                        ),
                        "name its file under \"film\": {\"distance\": \"field.slang\"}",
                    ),
                    &format!("{obj_path}/build"),
                    &obj_path,
                ));
            }
            let locate_table_err = |err: Error, path: &str| -> Error {
                if let Some(rel) = table_sources.get(&i) {
                    err.at(rel, 1)
                } else {
                    locate(err, path, &obj_path)
                }
            };
            if let Some((table, graph)) = object.pieces() {
                let table_path = format!("{obj_path}/build/table");
                let ops_path = format!("{obj_path}/build/operators");
                for err in table.check_pieces() {
                    errors.push(locate_table_err(err, &table_path));
                }
                for err in graph.check(&operators, &table) {
                    if err.code == "operator.missing_attribute" && table_sources.contains_key(&i) {
                        errors.push(locate_table_err(err, &table_path));
                    } else {
                        errors.push(locate(err, &ops_path, &obj_path));
                    }
                }
            }
            if let Some((table, graph)) = object.points() {
                let table_path = format!("{obj_path}/build/table");
                let ops_path = format!("{obj_path}/build/operators");
                for err in table.check_points() {
                    errors.push(locate_table_err(err, &table_path));
                }
                for err in graph.check(&operators, &table) {
                    if err.code == "operator.missing_attribute" && table_sources.contains_key(&i) {
                        errors.push(locate_table_err(err, &table_path));
                    } else {
                        errors.push(locate(err, &ops_path, &obj_path));
                    }
                }
            }
        }

        let group_map: BTreeMap<&Name, &Group> =
            self.groups.iter().map(|g| (&g.name, g)).collect();
        for (j, group) in self.groups.iter().enumerate() {
            let grp_path = format!("/groups/{j}");
            if let Some(scale) = group.scale
                && (!scale.is_finite() || scale <= 0.0)
            {
                errors.push(locate(
                    refused(
                        "scene.bad_scale",
                        format!("group \"{}\" has invalid scale {scale}", group.name),
                        "set scale to a positive number or omit it",
                    ),
                    &format!("{grp_path}/scale"),
                    &grp_path,
                ));
            }
            for member in &group.members {
                if !names.contains(member) {
                    errors.push(locate(
                        self.unknown("object or group", member, names.iter().copied()),
                        &format!("{grp_path}/members"),
                        &grp_path,
                    ));
                }
            }
            if group_has_cycle(&group.name, &group_map) {
                errors.push(locate(
                    refused(
                        "scene.group_cycle",
                        format!("group \"{}\" refers to itself through its members", group.name),
                        "remove the cyclic group reference",
                    ),
                    &format!("{grp_path}/members"),
                    &grp_path,
                ));
            }
        }

        for (name, track) in &self.tracks {
            if track.keys.is_empty() {
                errors.push(locate(
                    refused(
                        "scene.no_keys",
                        format!("track \"{name}\" has no keys"),
                        "give it at least one key with at and value",
                    ),
                    &format!("/tracks/{name}"),
                    "/tracks",
                ));
            }
            for (k, key) in track.keys.iter().enumerate() {
                if !key.value.is_finite() {
                    errors.push(locate(
                        refused(
                            "scene.invalid_value",
                            format!("track \"{name}\" key {k} has non-finite value"),
                            "write a finite number for value",
                        ),
                        &format!("/tracks/{name}/{k}"),
                        &format!("/tracks/{name}"),
                    ));
                }
            }
        }

        if self.shots.is_empty() {
            errors.push(locate(
                refused(
                    "scene.no_shots",
                    "scene has no shots".into(),
                    "add at least one shot with name, from, to and camera",
                ),
                "/shots",
                "",
            ));
        }
        let mut shot_names = BTreeSet::new();
        for (s, shot) in self.shots.iter().enumerate() {
            let shot_path = format!("/shots/{s}");
            if !shot_names.insert(&shot.name) {
                errors.push(locate(
                    refused(
                        "scene.duplicate_shot",
                        format!("shot \"{}\" is defined twice", shot.name),
                        "give each shot its own name",
                    ),
                    &format!("{shot_path}/name"),
                    &shot_path,
                ));
            }
            if !shot.shutter.is_finite() || !(0.0..=1.0).contains(&shot.shutter) {
                errors.push(locate(
                    refused(
                        "scene.bad_shutter",
                        format!("shot \"{}\" has shutter {} outside 0..=1", shot.name, shot.shutter),
                        "set shutter between 0 and 1",
                    ),
                    &format!("{shot_path}/shutter"),
                    &shot_path,
                ));
            }
            if shot.camera.is_empty() {
                errors.push(locate(
                    refused(
                        "scene.no_camera",
                        format!("shot \"{}\" has no camera", shot.name),
                        "give it at least one key with at, pos, target and vfov",
                    ),
                    &format!("{shot_path}/camera"),
                    &shot_path,
                ));
            }
            for (k, key) in shot.camera.iter().enumerate() {
                if let Some(msg) = check_camera(&key.camera) {
                    errors.push(locate(
                        refused(
                            "scene.bad_camera",
                            format!("shot \"{}\" camera key {k}: {msg}", shot.name),
                            "give finite pos != target (not straight up/down), vfov in (0, 180), focus > 0, aperture >= 0",
                        ),
                        &format!("{shot_path}/camera/{k}"),
                        &format!("{shot_path}/camera"),
                    ));
                }
            }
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

fn check_camera(cam: &Camera) -> Option<&'static str> {
    if cam.pos.iter().any(|x| !x.is_finite()) || cam.target.iter().any(|x| !x.is_finite()) {
        return Some("pos or target is not finite");
    }
    let dir = sub(cam.target, cam.pos);
    let len2 = dot(dir, dir);
    if len2 <= 1e-12 {
        return Some("target equals pos");
    }
    let side = cross(dir, [0.0, 0.0, 1.0]);
    if dot(side, side) <= 1e-12 * len2 {
        return Some("camera looks straight up or down");
    }
    if !cam.vfov.is_finite() || cam.vfov <= 0.0 || cam.vfov >= 180.0 {
        return Some("vfov must lie strictly between 0 and 180 degrees");
    }
    if !cam.focus.is_finite() || cam.focus <= 0.0 {
        return Some("focus must be finite and above 0");
    }
    if !cam.aperture.is_finite() || cam.aperture < 0.0 {
        return Some("aperture must be finite and at least 0");
    }
    if cam.shift.iter().any(|x| !x.is_finite()) {
        return Some("shift must be finite");
    }
    None
}

fn group_has_cycle(start: &Name, groups: &BTreeMap<&Name, &Group>) -> bool {
    let mut stack = vec![start];
    let mut seen = BTreeSet::new();
    while let Some(cur) = stack.pop() {
        if let Some(group) = groups.get(cur) {
            for member in &group.members {
                if member == start {
                    return true;
                }
                if groups.contains_key(member) && seen.insert(member) {
                    stack.push(member);
                }
            }
        }
    }
    false
}

/// Checks raw JSON for unsolved layout/camera-wish keys and unknown keys, reporting all of them
/// with their exact file and line number in a single pass.
fn check_raw_value(
    file: &str,
    value: &serde_json::Value,
    lines: &BTreeMap<String, u32>,
) -> Vec<Error> {
    let mut errors = Vec::new();
    let line_of = |path: &str, fallback: &str| {
        lines
            .get(path)
            .or_else(|| lines.get(fallback))
            .copied()
            .unwrap_or(1)
    };

    let Some(root) = value.as_object() else {
        errors.push(
            refused(
                "scene.invalid_value",
                "scene root must be a JSON object".into(),
                "correct this line; docs/ARCHITECTURE.md, section 11, shows the form",
            )
            .at(file, 1),
        );
        return errors;
    };

    for key in root.keys() {
        let path = format!("/{key}");
        if key == "clock" {
            errors.push(
                refused(
                    "scene.unsolved_layout",
                    "\"clock\" is not a key of a plain scene; pass time.json beside the scene"
                        .into(),
                    "remove \"clock\" from the plain scene or solve with rendom-layout first",
                )
                .at(file, line_of(&path, "")),
            );
        } else if !ROOT_KEYS.contains(&key.as_str()) {
            errors.push(
                refused(
                    "scene.unknown_key",
                    format!(
                        "unknown field `{key}` at scene root; allowed: {}",
                        ROOT_KEYS.join(", ")
                    ),
                    "correct this line; docs/ARCHITECTURE.md, section 11, shows the form",
                )
                .at(file, line_of(&path, "")),
            );
        }
    }

    if let Some(film) = root.get("film").and_then(|v| v.as_object()) {
        for key in film.keys() {
            if !FILM_KEYS.contains(&key.as_str()) {
                let path = format!("/film/{key}");
                errors.push(
                    refused(
                        "scene.unknown_key",
                        format!(
                            "unknown field `{key}` in film; allowed: {}",
                            FILM_KEYS.join(", ")
                        ),
                        "correct this line; docs/ARCHITECTURE.md, section 11, shows the form",
                    )
                    .at(file, line_of(&path, "/film")),
                );
            }
        }
    }

    if let Some(objects) = root.get("objects").and_then(|v| v.as_array()) {
        for (i, obj_val) in objects.iter().enumerate() {
            let obj_path = format!("/objects/{i}");
            let Some(obj) = obj_val.as_object() else {
                continue;
            };
            let label = obj
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("<unnamed>");
            for key in obj.keys() {
                let path = format!("{obj_path}/{key}");
                if OBJECT_RELATION_KEYS.contains(&key.as_str()) {
                    errors.push(
                        refused(
                            "scene.unsolved_layout",
                            format!(
                                "object \"{label}\" uses layout relation key \"{key}\"; plain scenes require plain \"at\""
                            ),
                            "solve relations with rendom-layout before loading into rendom-scene",
                        )
                        .at(file, line_of(&path, &obj_path)),
                    );
                } else if !OBJECT_KEYS.contains(&key.as_str()) {
                    errors.push(
                        refused(
                            "scene.unknown_key",
                            format!(
                                "unknown field `{key}` on object \"{label}\"; allowed: {}",
                                OBJECT_KEYS.join(", ")
                            ),
                            "correct this line; docs/ARCHITECTURE.md, section 11, shows the form",
                        )
                        .at(file, line_of(&path, &obj_path)),
                    );
                }
            }
            if let Some(size_arr) = obj.get("size").and_then(|v| v.as_array())
                && size_arr.iter().any(|v| v.is_string())
            {
                let path = format!("{obj_path}/size");
                errors.push(
                    refused(
                        "scene.unsolved_layout",
                        format!(
                            "object \"{label}\" uses a relative size expression; plain scenes need three numbers in metres"
                        ),
                        "solve relative sizes with rendom-layout before loading into rendom-scene",
                    )
                    .at(file, line_of(&path, &obj_path)),
                );
            }
        }
    }

    if let Some(groups) = root.get("groups").and_then(|v| v.as_array()) {
        for (j, grp_val) in groups.iter().enumerate() {
            let grp_path = format!("/groups/{j}");
            let Some(grp) = grp_val.as_object() else {
                continue;
            };
            let label = grp
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("<unnamed>");
            for key in grp.keys() {
                let path = format!("{grp_path}/{key}");
                if GROUP_RELATION_KEYS.contains(&key.as_str()) {
                    errors.push(
                        refused(
                            "scene.unsolved_layout",
                            format!(
                                "group \"{label}\" uses layout relation key \"{key}\"; plain scenes take solved places only"
                            ),
                            "solve relations with rendom-layout before loading into rendom-scene",
                        )
                        .at(file, line_of(&path, &grp_path)),
                    );
                } else if !GROUP_KEYS.contains(&key.as_str()) {
                    errors.push(
                        refused(
                            "scene.unknown_key",
                            format!(
                                "unknown field `{key}` on group \"{label}\"; allowed: {}",
                                GROUP_KEYS.join(", ")
                            ),
                            "correct this line; docs/ARCHITECTURE.md, section 11, shows the form",
                        )
                        .at(file, line_of(&path, &grp_path)),
                    );
                }
            }
        }
    }

    if let Some(looks) = root.get("looks").and_then(|v| v.as_object()) {
        for (name, look_val) in looks {
            let look_path = format!("/looks/{name}");
            let Some(look) = look_val.as_object() else {
                continue;
            };
            for key in look.keys() {
                if !LOOK_KEYS.contains(&key.as_str()) {
                    let path = format!("{look_path}/{key}");
                    errors.push(
                        refused(
                            "scene.unknown_key",
                            format!(
                                "unknown field `{key}` on look \"{name}\"; allowed: {}",
                                LOOK_KEYS.join(", ")
                            ),
                            "correct this line; docs/ARCHITECTURE.md, section 11, shows the form",
                        )
                        .at(file, line_of(&path, &look_path)),
                    );
                }
            }
        }
    }

    if let Some(tracks) = root.get("tracks").and_then(|v| v.as_object()) {
        for (name, track_val) in tracks {
            let track_path = format!("/tracks/{name}");
            let Some(arr) = track_val.as_array() else {
                continue;
            };
            for (k, key_val) in arr.iter().enumerate() {
                let kp = format!("{track_path}/{k}");
                let Some(obj) = key_val.as_object() else {
                    continue;
                };
                for key in obj.keys() {
                    if !TRACK_KEY_KEYS.contains(&key.as_str()) {
                        let path = format!("{kp}/{key}");
                        errors.push(
                            refused(
                                "scene.unknown_key",
                                format!(
                                    "unknown field `{key}` on track \"{name}\" key {k}; allowed: {}",
                                    TRACK_KEY_KEYS.join(", ")
                                ),
                                "correct this line; docs/ARCHITECTURE.md, section 11, shows the form",
                            )
                            .at(file, line_of(&path, &kp)),
                        );
                    }
                }
            }
        }
    }

    if let Some(shots) = root.get("shots").and_then(|v| v.as_array()) {
        for (s, shot_val) in shots.iter().enumerate() {
            let shot_path = format!("/shots/{s}");
            let Some(shot) = shot_val.as_object() else {
                continue;
            };
            let label = shot
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("<unnamed>");
            for key in shot.keys() {
                let path = format!("{shot_path}/{key}");
                if !SHOT_KEYS.contains(&key.as_str()) {
                    errors.push(
                        refused(
                            "scene.unknown_key",
                            format!(
                                "unknown field `{key}` on shot \"{label}\"; allowed: {}",
                                SHOT_KEYS.join(", ")
                            ),
                            "correct this line; docs/ARCHITECTURE.md, section 11, shows the form",
                        )
                        .at(file, line_of(&path, &shot_path)),
                    );
                }
            }
            if let Some(cam_val) = shot.get("camera") {
                let cam_path = format!("{shot_path}/camera");
                if let Some(cam_obj) = cam_val.as_object() {
                    let has_wish = cam_obj
                        .keys()
                        .any(|k| CAMERA_WISH_KEYS.contains(&k.as_str()));
                    if has_wish {
                        errors.push(
                            refused(
                                "scene.unsolved_layout",
                                format!(
                                    "shot \"{label}\" uses camera wishes (want/eye_z/round); plain scenes need a list of pos/target/vfov keys"
                                ),
                                "solve camera wishes with rendom-layout before loading into rendom-scene",
                            )
                            .at(file, line_of(&cam_path, &shot_path)),
                        );
                    } else {
                        errors.push(
                            refused(
                                "scene.invalid_value",
                                format!("shot \"{label}\" camera must be a list of camera keys"),
                                "wrap the camera key in a JSON array: \"camera\": [{...}]",
                            )
                            .at(file, line_of(&cam_path, &shot_path)),
                        );
                    }
                } else if let Some(cam_arr) = cam_val.as_array() {
                    for (k, ck_val) in cam_arr.iter().enumerate() {
                        let ck_path = format!("{cam_path}/{k}");
                        let Some(ck) = ck_val.as_object() else {
                            continue;
                        };
                        for key in ck.keys() {
                            let path = format!("{ck_path}/{key}");
                            if CAMERA_WISH_KEYS.contains(&key.as_str()) {
                                errors.push(
                                    refused(
                                        "scene.unsolved_layout",
                                        format!(
                                            "shot \"{label}\" camera key {k} uses camera wish key \"{key}\"; plain scenes need pos, target and vfov"
                                        ),
                                        "solve camera wishes with rendom-layout before loading into rendom-scene",
                                    )
                                    .at(file, line_of(&path, &ck_path)),
                                );
                            } else if !CAMERA_KEY_KEYS.contains(&key.as_str()) {
                                errors.push(
                                    refused(
                                        "scene.unknown_key",
                                        format!(
                                            "unknown field `{key}` on shot \"{label}\" camera key {k}; allowed: {}",
                                            CAMERA_KEY_KEYS.join(", ")
                                        ),
                                        "correct this line; docs/ARCHITECTURE.md, section 11, shows the form",
                                    )
                                    .at(file, line_of(&path, &ck_path)),
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    errors
}

/// Scans valid JSON text to record the 1-based line number of every JSON path up to depth 5,
/// enough to locate root fields, objects, groups, looks, tracks, shots, builds and camera keys.
fn scan_json_lines(text: &str) -> BTreeMap<String, u32> {
    struct Scanner<'a> {
        bytes: &'a [u8],
        pos: usize,
        line: u32,
        out: BTreeMap<String, u32>,
    }

    impl<'a> Scanner<'a> {
        fn skip_ws(&mut self) {
            while self.pos < self.bytes.len() {
                match self.bytes[self.pos] {
                    b' ' | b'\t' | b'\r' => self.pos += 1,
                    b'\n' => {
                        self.pos += 1;
                        self.line += 1;
                    }
                    _ => break,
                }
            }
        }

        fn parse_string(&mut self) -> String {
            let mut s = String::new();
            if self.pos >= self.bytes.len() || self.bytes[self.pos] != b'"' {
                return s;
            }
            self.pos += 1;
            while self.pos < self.bytes.len() {
                let b = self.bytes[self.pos];
                self.pos += 1;
                match b {
                    b'"' => break,
                    b'\\' if self.pos < self.bytes.len() => {
                        let esc = self.bytes[self.pos];
                        self.pos += 1;
                        match esc {
                            b'"' => s.push('"'),
                            b'\\' => s.push('\\'),
                            b'/' => s.push('/'),
                            b'n' => s.push('\n'),
                            b'r' => s.push('\r'),
                            b't' => s.push('\t'),
                            b'u' => {
                                let end = (self.pos + 4).min(self.bytes.len());
                                self.pos = end;
                            }
                            other => s.push(other as char),
                        }
                    }
                    b'\n' => {
                        self.line += 1;
                        s.push('\n');
                    }
                    other => s.push(other as char),
                }
            }
            s
        }

        fn skip_string(&mut self) {
            if self.pos >= self.bytes.len() || self.bytes[self.pos] != b'"' {
                return;
            }
            self.pos += 1;
            while self.pos < self.bytes.len() {
                let b = self.bytes[self.pos];
                self.pos += 1;
                match b {
                    b'"' => break,
                    b'\\' if self.pos < self.bytes.len() => {
                        if self.bytes[self.pos] == b'\n' {
                            self.line += 1;
                        }
                        self.pos += 1;
                    }
                    b'\n' => self.line += 1,
                    _ => {}
                }
            }
        }

        fn skip_value(&mut self) {
            self.skip_ws();
            if self.pos >= self.bytes.len() {
                return;
            }
            match self.bytes[self.pos] {
                b'"' => self.skip_string(),
                b'{' | b'[' => {
                    let mut depth = 0usize;
                    while self.pos < self.bytes.len() {
                        match self.bytes[self.pos] {
                            b'"' => self.skip_string(),
                            b'{' | b'[' => {
                                depth += 1;
                                self.pos += 1;
                            }
                            b'}' | b']' => {
                                depth = depth.saturating_sub(1);
                                self.pos += 1;
                                if depth == 0 {
                                    break;
                                }
                            }
                            b'\n' => {
                                self.line += 1;
                                self.pos += 1;
                            }
                            _ => self.pos += 1,
                        }
                    }
                }
                _ => {
                    while self.pos < self.bytes.len()
                        && !matches!(
                            self.bytes[self.pos],
                            b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n'
                        )
                    {
                        self.pos += 1;
                    }
                }
            }
        }

        fn scan(&mut self, path: &str, depth: usize) {
            self.skip_ws();
            if self.pos >= self.bytes.len() {
                return;
            }
            let start_line = self.line;
            self.out.entry(path.to_owned()).or_insert(start_line);
            if depth >= 5 {
                self.skip_value();
                return;
            }
            match self.bytes[self.pos] {
                b'{' => {
                    self.pos += 1;
                    loop {
                        self.skip_ws();
                        if self.pos >= self.bytes.len() || self.bytes[self.pos] == b'}' {
                            if self.pos < self.bytes.len() {
                                self.pos += 1;
                            }
                            break;
                        }
                        let key_line = self.line;
                        let key = self.parse_string();
                        self.skip_ws();
                        if self.pos < self.bytes.len() && self.bytes[self.pos] == b':' {
                            self.pos += 1;
                        }
                        let child = format!("{path}/{key}");
                        self.out.entry(child.clone()).or_insert(key_line);
                        // Do not recurse into large piece/point tables: keep scanning fast for
                        // scenes with thousands of rows.
                        if (key == "table" || key == "columns") && depth >= 1 {
                            self.skip_value();
                        } else {
                            self.scan(&child, depth + 1);
                        }
                        self.skip_ws();
                        if self.pos < self.bytes.len() && self.bytes[self.pos] == b',' {
                            self.pos += 1;
                        }
                    }
                }
                b'[' => {
                    self.pos += 1;
                    let mut idx = 0usize;
                    loop {
                        self.skip_ws();
                        if self.pos >= self.bytes.len() || self.bytes[self.pos] == b']' {
                            if self.pos < self.bytes.len() {
                                self.pos += 1;
                            }
                            break;
                        }
                        let child = format!("{path}/{idx}");
                        self.scan(&child, depth + 1);
                        idx += 1;
                        self.skip_ws();
                        if self.pos < self.bytes.len() && self.bytes[self.pos] == b',' {
                            self.pos += 1;
                        }
                    }
                }
                _ => self.skip_value(),
            }
        }
    }

    let mut scanner = Scanner {
        bytes: text.as_bytes(),
        pos: 0,
        line: 1,
        out: BTreeMap::new(),
    };
    scanner.scan("", 0);
    scanner.out
}
