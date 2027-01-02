//! The scene with plain places. Relations such as "right of the hall" are solved before, by
//! `rendom-layout`.

use crate::check::{Folders, check_located, check_time};
use crate::read::{load_scene, read_table_bytes, read_table_file};
use crate::table_bin::{TableHeader, decode_rtab_header, encode_rtab, write_rtab_file};
use crate::transform::place_table_in_world;
use rendom_core::math::{Turn, UPRIGHT, Vec3, rotate, rotate_back, turn_around};
use rendom_core::{
    Camera, Column, Digest, Error, Failure, FilmTime, Name, ObjectId, PieceRest, PieceNow, Shape, Strikes,
    Table, Tick, When,
};
use rendom_motion::evaluate::pieces_at;
use rendom_kit::Shape as FieldShape;
use rendom_motion::{Graph, Operator};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// The schema this version reads for a scene file.
pub const SCHEMA: &str = "rendom.scene/1";

/// The schema this version reads for an external piece or point table file.
pub const TABLE_SCHEMA: &str = "rendom.table/1";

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

/// An external table file referenced by
/// `"table": {"file": "tables/tower_wall.5a46bf0d.json", "digest": "..."}`.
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
    /// The shapes that the column `shape` counts from 1, as in `shapes` of a build. An object has them here or in the
    /// scene, never in both. A stone broken into thousands of parts has one for each, too many for the text of a scene.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shapes: Vec<Shape>,
}

impl TableFile {
    /// Reads and validates an external table file from JSON text (`rendom.table/1`).
    pub fn read(file: &str, text: &str) -> Result<Self, Error> {
        read_table_file(file, text)
    }

    /// Reads and validates an external table file from raw bytes: accepts binary `.rtab`
    /// (`rendom.table/2`) and JSON text (`rendom.table/1`).
    pub fn read_bytes(file: &str, bytes: &[u8]) -> Result<Self, Error> {
        read_table_bytes(file, bytes)
    }

    /// Reads and validates an external table file (`.rtab` or `.json`) from disk.
    pub fn read_file(path: impl AsRef<Path>) -> Result<Self, Error> {
        let path = path.as_ref();
        let label = path.to_string_lossy().replace('\\', "/");
        let bytes = std::fs::read(path).map_err(|error| {
            let failure = match error.kind() {
                std::io::ErrorKind::NotFound => Failure::NotFound,
                _ => Failure::Engine,
            };
            Error::new(
                failure,
                "table.missing",
                format!("cannot read table \"{label}\": {error}"),
                "check the path to the table file",
            )
            .at(&label, 1)
        })?;
        Self::read_bytes(&label, &bytes)
    }

    /// Encodes this table into canonical binary `.rtab` bytes (`rendom.table/2`).
    pub fn to_rtab_bytes(&self) -> Result<Vec<u8>, Error> {
        encode_rtab(self)
    }

    /// Encodes and writes this table atomically as `.rtab` (`rendom.table/2`), returning the
    /// SHA-256 digest of the written file.
    pub fn write_rtab(&self, path: impl AsRef<Path>) -> Result<Digest, Error> {
        write_rtab_file(self, path.as_ref())
    }

    /// Verifies and decodes only the header of a binary `.rtab` file without unpacking columns.
    pub fn read_rtab_header(file: &str, bytes: &[u8]) -> Result<TableHeader, Error> {
        decode_rtab_header(file, bytes).map(|(header, _)| header)
    }
}

/// How the light of a film is calculated, in one word. What each means stands in `rendom-look/src/speed.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Speed {
    /// Quicker methods that come nearer to the truth, each where it pays.
    Auto,
    /// None of the methods that change the picture, for comparison and in doubt.
    Exact,
}

/// How a lamp participates in baked and realtime light.
///
/// When omitted on a lamp look, lamps that move by keys or flicker default to [`LightMode::Live`],
/// while standing lamps default to [`LightMode::Mixed`] (live direct light and ray shadow, baked bounce).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LightMode {
    /// Direct light, shadow, and bounced light all computed live per frame (never baked).
    Live,
    /// Direct light and shadow computed live per frame; indirect bounce baked into light zones.
    Mixed,
    /// Direct light and indirect bounce both baked into light zones.
    Baked,
}

fn default_zone_spacing() -> f32 {
    0.5
}

fn default_zone_fade() -> f32 {
    0.75
}

fn default_zone_bounces() -> u32 {
    2
}

fn default_zone_rays() -> u32 {
    128
}

/// A named 3D volume (a box or the inside of a named object/group) whose bounced light is baked
/// into a 3D L1-SH + Chebyshev probe grid and blended smoothly into live surroundings across `fade`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LightZone {
    /// Unique zone name (e.g. `"hall"`, `"tower"`, `"cave"`).
    pub name: Name,
    /// Optional explicit world-space lower corner `[x, y, z]` in metres.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<[f32; 3]>,
    /// Optional explicit world-space upper corner `[x, y, z]` in metres.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<[f32; 3]>,
    /// Optional object or group name whose world bounds define the zone box.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inside: Option<Name>,
    /// Probe spacing in metres (finer zones win where zones overlap).
    #[serde(default = "default_zone_spacing")]
    pub spacing: f32,
    /// Soft border transition width in metres where baked and live light meet.
    #[serde(default = "default_zone_fade")]
    pub fade: f32,
    /// Indirect bounce passes baked into the zone probes (default 2).
    #[serde(default = "default_zone_bounces")]
    pub bounces: u32,
    /// Hardware rays per probe per bake pass (default 128).
    #[serde(default = "default_zone_rays")]
    pub rays: u32,
    /// Optional explicit subset of lamp look names baked into this zone (empty = all standing `mixed`/`baked` lamps).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lamps: Vec<Name>,
    /// Optional relative `.rlight` cache path; defaults to `.rendom/light/<name>.rlight`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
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
    /// How its light is calculated; without the word as the finish says.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed: Option<Speed>,
    /// The world air velocity field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wind: Option<crate::wind::Wind>,
    /// The film's own shader functions and operators.
    #[serde(default)]
    pub film: Film,
    /// Everything that can be seen.
    pub objects: Vec<Object>,
    /// Things that are drawn only as copies ([`Build::Copies`]), by name. `at` counts from the zero of the model, and
    /// that is where a copy stands.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub models: BTreeMap<Name, Vec<Object>>,
    /// Things one speaks about together.
    #[serde(default)]
    pub groups: Vec<Group>,
    /// Materials, lights, fog and water, by name.
    #[serde(default)]
    pub looks: BTreeMap<Name, Look>,
    /// Tracks that change with film time, by name: `tower_pane.glow`.
    #[serde(default)]
    pub tracks: BTreeMap<Name, Track>,
    /// Contact constraints between two skinned rigs (such as holding hands).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub links: Vec<RigLink>,
    /// Optional named 3D baked-light zones (`fast` renderer only; empty leaves existing scenes untouched).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub light_zones: Vec<LightZone>,
    /// Directions performed before drawing.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub acts: Vec<crate::Act>,
    /// Film script files in execution order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scripts: Vec<Script>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sound: Option<crate::SoundSettings>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sounds: Vec<crate::Sound>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub buses: Vec<crate::Bus>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rooms: Vec<crate::Room>,
    /// The shots in the order of the film.
    pub shots: Vec<Shot>,
}

/// A possible script strike can wait while the authored clock is being checked.
pub fn waits_for_script(at: &When, error: &Error) -> bool {
    error.code == "clock.unknown_strike" && at.strike.as_ref().is_some_and(|name| {
        name.as_str().ends_with(".starts") || name.as_str().ends_with(".ends")
    })
}

/// A film script in declaration order. The short form is a file running API 1.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Script {
    Named(ScriptFile),
    File(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScriptFile {
    pub name: Name,
    pub file: String,
    #[serde(default = "script_api")]
    pub api: u32,
}

const fn script_api() -> u32 { 1 }

impl Script {
    pub fn file(&self) -> &str {
        match self {
            Self::Named(script) => &script.file,
            Self::File(file) => file,
        }
    }

    pub fn api(&self) -> u32 {
        match self {
            Self::Named(script) => script.api,
            Self::File(_) => script_api(),
        }
    }

    /// The name used to remove this declaration.
    pub fn label(&self) -> &str {
        match self {
            Self::Named(script) => script.name.as_str(),
            Self::File(file) => file,
        }
    }
}

/// One authored keyframe of an object's world pose over film time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObjectKey {
    /// When this key holds (seconds, frame `24f`, or strike name).
    pub at: When,
    /// Speed along the stretch to the next key (`line` even, `smooth`, `in`, `out`, `hold`).
    #[serde(default)]
    pub ease: Ease,
    /// Break the smooth spline into a deliberate corner at this key.
    #[serde(default, skip_serializing_if = "is_false")]
    pub corner: bool,
    /// World centre `[x, y, z]` in metres (defaults to the object's rest `at`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pos: Option<Vec3>,
    /// Turn around Z in degrees (defaults to the object's rest `yaw`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yaw: Option<f32>,
    /// Tilt around X in degrees (defaults to the object's rest `pitch`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pitch: Option<f32>,
    /// Tilt around Y in degrees (defaults to the object's rest `roll`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roll: Option<f32>,
    /// Size multiplier `[sx, sy, sz]` relative to the object's rest `size` (defaults to `[1, 1, 1]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<Vec3>,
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
    /// Tilt around X in degrees (right-hand rule around +X).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub pitch: f32,
    /// Tilt around Y in degrees (right-hand rule around +Y).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub roll: f32,
    /// Name of its material in [`Scene::looks`]. A mesh without one has the colours of its file: [`own_colours`].
    #[serde(default = "own_colours")]
    pub look: Name,
    /// Which rays meet it. A distance field is always seen by both.
    #[serde(default, skip_serializing_if = "Seen::is_both")]
    pub seen: Seen,
    /// Does light notice it? `false`: it casts no shadow, and neither the light it gives nor the light it throws back
    /// reaches anything. Camera and mirrors see it as [`Object::seen`] says. For small things in the air: snow, dust,
    /// sparks, birds.
    #[serde(default = "yes", skip_serializing_if = "is_yes")]
    pub casts: bool,
    /// When `true`, the object stays in the scene and layout relations but is omitted from rendering.
    #[serde(default, skip_serializing_if = "is_false")]
    pub hidden: bool,
    /// Keyframes moving this object over film time (smooth PCHIP spline by default; corner per key).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keys: Vec<ObjectKey>,
    /// What it is made of.
    #[serde(default)]
    pub build: Build,
}

/// The look of a mesh that names none. Whoever describes it in the scene changes all such meshes.
pub fn own_colours() -> Name {
    Name::new("mesh_colours").expect("a good name")
}

/// The kind of look that shows a mesh as its file says.
pub const OWN_COLOURS: &str = "material.mesh";

fn yes() -> bool {
    true
}

fn is_yes(value: &bool) -> bool {
    *value
}

/// Builds a world orientation from `yaw` (around Z), `pitch` (around X), and `roll` (around Y)
/// in degrees. Intrinsic Z-X-Y order: `yaw` outermost, then `pitch`, then `roll`.
/// When `pitch` and `roll` are zero, equals `turn_around([0, 0, 1], yaw.to_radians())`.
pub fn turn_from_angles(yaw: f32, pitch: f32, roll: f32) -> Turn {
    let qz = turn_around([0.0, 0.0, 1.0], yaw.to_radians());
    if pitch == 0.0 && roll == 0.0 {
        return qz;
    }
    let qx = turn_around([1.0, 0.0, 0.0], pitch.to_radians());
    let qy = turn_around([0.0, 1.0, 0.0], roll.to_radians());
    rendom_core::math::turn_after(qz, rendom_core::math::turn_after(qx, qy))
}

/// Which rays meet an object. Shadow rays, also those of light in fog, meet what the camera sees
/// directly and never what only a mirror shows.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Seen {
    /// Everybody's.
    #[default]
    Both,
    /// The camera's, but no mirror's: it has no reflection.
    Direct,
    /// Only a mirror's: a reflection of something that is not there.
    Mirror,
}

impl Seen {
    /// The usual case, which is not written.
    pub fn is_both(&self) -> bool {
        *self == Self::Both
    }
}

/// What an object is made of.
///
/// Every `vec3` column ending in `_place` (except `anchor_place`) and every `turn` column ending
/// in `_turn` (except `anchor_turn`) is stored in the object's own unturned space.
/// [`Object::pieces`] and [`Object::points`] apply `at` and `yaw` once on the processor so motion,
/// geometry and the card always receive world places and turns.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Build {
    /// A water surface reserved for the water solver.
    Water {
        /// Wave height in m.
        waves: f32,
        /// Wavelength in m.
        length: f32,
        /// World wind direction in degrees, counterclockwise from +X.
        wind: f32,
        /// Solver cell size in m.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cell: Option<f32>,
        /// Name of the bottom surface.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bed: Option<Name>,
    },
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
        /// What the column `shape` of the table counts, from 1 on: other convex bodies than boxes. 0 is a box.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        shapes: Vec<Shape>,
        /// How they move.
        #[serde(default)]
        operators: Graph,
    },
    /// Many copies of models, stored once: a meadow of three tufts. A copy moves as a whole, like a piece.
    Copies {
        /// Names in [`Scene::models`]. The column `variant` counts them, from 0.
        of: Vec<Name>,
        /// One row for each copy, in object space: `rest_place` is where the zero of the model stands. Beside the
        /// attributes of pieces `variant` (left out: 0), `scale` (1) and `lean` ([0, 0, 0]): metres sideways for each
        /// metre of height.
        table: Table,
        /// How they move.
        #[serde(default)]
        operators: Graph,
        /// For each of `of` the full size of the box around the zero of the model that holds it. [`Scene::settle`]
        /// writes it.
        #[serde(skip)]
        sizes: Vec<Vec3>,
        /// A line that places its link and body copies from a cut history.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        hang: Option<crate::rope::Line>,
        /// Run-up and collision objects, in the same form as skinned cloth.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cloth_setup: Option<crate::cloth::ClothSetup>,
    },
    /// Many points, with places relative to the object's middle, unturned.
    Points {
        /// One row for each point, in object space.
        table: Table,
        /// How they move.
        #[serde(default)]
        operators: Graph,
    },
    /// Words, as solid as the object is deep. Its `size` is the box of their ink: width, depth, height. A depth of 0 is
    /// a flat sign. They are read along x by whoever looks along +y; `yaw` turns them. They move as a solid does.
    Letters {
        /// What cuts them out, written by `rendom scene letters add`.
        layer: LayerFile,
        /// How far their edges are rounded, in metres.
        #[serde(default, skip_serializing_if = "is_zero")]
        bevel: f32,
        /// As for [`Build::Solid`].
        #[serde(default, skip_serializing_if = "no_columns")]
        extra: Table,
        /// How they move.
        #[serde(default)]
        operators: Graph,
    },
    /// Triangles from a glTF file, which fill the box of the object: Z is up and its front looks to -Y, whatever the
    /// file says. It is stored once, however often it stands in the film. For everybody but rays it is its box, and it
    /// moves as a solid does.
    Mesh {
        /// Its place, relative to the scene file: `.glb`, or `.gltf` with what lies beside it.
        file: String,
        /// SHA-256 of the file and its neighbours, from `rendom scene mesh show`. Another file under this name is refused.
        digest: Digest,
        /// Looks for some of its parts, by the name of a node, of a material, or `node/material`, in small letters with
        /// `_` for everything else: `{"leaves": "leaf"}`. All others have the look of the object.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        parts: BTreeMap<String, Name>,
        /// When its form changes, if the file holds one for each of several moments: the first tick of each, from the
        /// start of the film. As the file says it; `rendom scene mesh add` writes them.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        ticks: Vec<Tick>,
        /// Runtime inverse kinematics constraints solved on the mesh's skeleton after clip evaluation.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        ik: Vec<IkTarget>,
        /// Optional live skeletal animation retargeting from another rig's clip.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        retarget: Option<RetargetSpec>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        cloth: Vec<crate::cloth::ClothChain>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cloth_setup: Option<crate::cloth::ClothSetup>,
        /// A rigid prop hung from another joint in this skin.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        hang: Option<crate::cloth::Hang>,
        /// Extra baked clip layers (such as wrist and finger holds) applied over the running clip and IK.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        layers: Vec<crate::hold::ClipLayer>,
        /// Declarative hand holds backed by arm IK, baked finger layers, and prop keys.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        holds: Vec<crate::hold::HandHold>,
        /// As for [`Build::Solid`].
        #[serde(default, skip_serializing_if = "no_columns")]
        extra: Table,
        /// How it moves.
        #[serde(default, skip_serializing_if = "no_nodes")]
        operators: Graph,
    },
    /// The flat top of the object's box, such as water or a table.
    Plane,
    /// A body that a distance function gives. With `shape` a named one, of `rendom-kit` or of the film: its own box holds
    /// it, what sticks out is cut off, and it moves as a solid does. Without `shape` a part of the film's one distance
    /// field; then the box says where it is, and nothing else may be given.
    Field {
        /// The name of its shape.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        shape: Option<Name>,
        /// Values that differ from the defaults of the shape. A track `<object>.<value>` moves one.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        set: BTreeMap<Name, f32>,
        /// Another number is another body of the same kind. Without it the name of the object decides.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        seed: Option<u32>,
        /// Files with numbers, one for each layer the shape reads: `.exr`, or `.rdl` for words.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        layers: BTreeMap<Name, LayerFile>,
        /// As for [`Build::Solid`].
        #[serde(default, skip_serializing_if = "no_columns")]
        extra: Table,
        /// How it moves.
        #[serde(default, skip_serializing_if = "no_nodes")]
        operators: Graph,
    },
    /// A 3D volume of air: mist, fog bank, cloud, smoke or steam.
    /// Drawn through the unified froxel air grid and cloud raymarcher; never solid geometry.
    Volume {
        /// Outer form: `"box"`, `"sphere"`, `"slab"`, `"path"`, `"mould"`, or `"grid"`.
        #[serde(default = "default_volume_shape")]
        shape: String,
        /// Optional 3D path control points in object space `[[x, y, z], ...]` for `shape: "path"`.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        path: Vec<Vec3>,
        /// Tube radius in metres for `shape: "path"`.
        #[serde(default, skip_serializing_if = "is_zero")]
        radius: f32,
        /// Optional 2D outline polygon in object XY `[[x, y], ...]` to shape a cloud or mist bank.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        outline: Vec<[f32; 2]>,
        /// Optional `.glb`/`.gltf` model used as a 3D mould (`shape: "mould"`), relative to scene file.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mould: Option<LayerFile>,
        /// Optional 2D coverage/height/type map (`.png` or `.exr`, top-down), relative to scene file.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        map: Option<LayerFile>,
        /// Optional stored 3D density grid file (`.rvol`), relative to scene file.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        grid: Option<LayerFile>,
        /// Optional seed for procedural billow/patch noise (defaults to object name hash).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        seed: Option<u32>,
    },
}

fn default_volume_shape() -> String {
    "box".to_owned()
}

/// A layer in a file of the film: distances of words (`.rdl`, from `rendom-letters`), or numbers for a named shape.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayerFile {
    /// Its place, relative to the scene file.
    pub file: String,
    /// SHA-256 of its bytes. Whoever reads another file under this name refuses it.
    pub digest: Digest,
}

/// Which runtime IK solver drives an [`IkTarget`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IkKind {
    TwoBone,
    Fabrik,
    LookAt,
}

/// Coordinate space of an [`IkTarget`]'s `target` and `pole`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IkSpace {
    /// Scene world metres (Z up, front -Y); transformed into the actor's mesh space per sample.
    #[default]
    World,
    /// Mesh/skeleton local space (engine axes).
    Local,
}

impl IkSpace {
    pub fn is_world(&self) -> bool {
        *self == Self::World
    }
}

/// One declarative inverse kinematics constraint on a skinned [`Build::Mesh`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IkTarget {
    /// Stable name used by tracks `<obj>.ik.<name>.{x,y,z,weight,pole.x,pole.y,pole.z}`.
    pub name: Name,
    /// Solver kind (`two_bone`, `fabrik`, or `look_at`).
    pub kind: IkKind,
    /// Effector bone name in the mesh's skeleton.
    pub bone: String,
    /// Optional chain root bone name (for `fabrik`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root: Option<String>,
    /// Target position in [`IkTarget::space`].
    pub target: Vec3,
    /// Optional pole target position in [`IkTarget::space`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pole: Option<Vec3>,
    /// Coordinate space of `target` and `pole` (`world` by default).
    #[serde(default, skip_serializing_if = "IkSpace::is_world")]
    pub space: IkSpace,
    /// Blend weight in `[0, 1]` (default `1.0`).
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub weight: f32,
    /// For `look_at`: maximum aim cone angle in degrees (default `75.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_angle: Option<f32>,
    /// For `look_at`: bone local aim axis (default `[0, -1, 0]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aim_axis: Option<Vec3>,
}

fn default_link_fade() -> f32 {
    0.15
}

fn default_link_bias() -> f32 {
    0.5
}

fn default_link_pull() -> f32 {
    0.75
}

/// A contact constraint coupling two bones on two skinned rigs (for example, holding hands).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RigLink {
    /// Stable name, without dots or slashes.
    pub name: Name,
    /// First skinned mesh object.
    pub a: Name,
    /// Effector bone on `a` (for example `hand_L`).
    pub bone_a: String,
    /// Second skinned mesh object.
    pub b: Name,
    /// Effector bone on `b` (for example `hand_R`).
    pub bone_b: String,
    /// Optional start time (active from shot start when omitted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<When>,
    /// Optional end time (active until shot end when omitted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to: Option<When>,
    /// Smooth ease-in and ease-out duration in seconds (default `0.15`).
    #[serde(default = "default_link_fade")]
    pub fade: f32,
    /// Share of the meeting point toward `b` (`0` = `a` leads, `0.5` = midpoint, `1` = `b` leads).
    #[serde(default = "default_link_bias")]
    pub bias: f32,
    /// How strongly pull propagates into both shoulders (`0..=1`, default `0.75`).
    #[serde(default = "default_link_pull")]
    pub pull: f32,
    /// Blend weight in `0..=1` (default `1.0`).
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub weight: f32,
}

/// Live skeletal animation retargeting configuration on a [`Build::Mesh`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RetargetSpec {
    /// Source `.glb` or `.gltf` holding the driving animation clips, relative to the scene file.
    pub from: String,
    /// Clip name in `from` to retarget onto this mesh's skeleton.
    pub clip: String,
    /// Optional retarget map JSON file produced by `rendom retarget map`, relative to the scene file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub map: Option<String>,
}

/// How deep a flat sign is, in metres: it is seen from both sides and casts a shadow.
pub const FLAT: f32 = 0.001;

fn no_columns(table: &Table) -> bool {
    table.columns.is_empty()
}

fn no_nodes(graph: &Graph) -> bool {
    graph.nodes.is_empty()
}

fn is_zero(value: &f32) -> bool {
    *value == 0.0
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
    /// `material.slate`, `material.pane`, `light.key`, `air.fog`; for a film shader `material.film`.
    pub kind: Name,
    /// A Slang file of the film with `film_surface`, relative to the scene file. It becomes a
    /// pass of its own, so that a change in it compiles nothing else.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface: Option<String>,
    /// For a light: the object or group it lights. It finds its place on the camera's side by itself.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lights: Option<Name>,
    /// For a light or the moon: the object or group it stands behind, seen by the camera at the start of the shot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub behind: Option<Name>,
    /// The pictures or frames it shows, for a kind that shows some: `material.screen`. The last one that has begun is
    /// seen. One alone stands without brackets.
    #[serde(default, with = "pictures", skip_serializing_if = "Vec::is_empty")]
    pub picture: Vec<Picture>,
    /// For a light: whether it is `live`, `mixed` (default for standing lamps), or `baked`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub light_mode: Option<LightMode>,
    /// Values that differ from the default of the kind; all values of a look of the film.
    /// One number stands without brackets, `"roughness": 0.8`; brackets are read as well.
    #[serde(default, with = "numbers")]
    pub values: BTreeMap<Name, Vec<f32>>,
}

/// The value of a `material.film` that holds its colours from shadow to light. `raw` draws with them, and its shader gets
/// one with `filmBand(light)`. `air.fog` has a number of this name; only a list of colours is meant here.
pub const BANDS: &str = "bands";
/// So many colours at most.
pub const MOST_BANDS: usize = 8;

impl Look {
    /// A look of this kind with its default values.
    pub fn plain(kind: &str) -> Self {
        Self {
            kind: Name::new(kind).expect("a kind is a name"),
            surface: None,
            lights: None,
            behind: None,
            picture: Vec::new(),
            light_mode: None,
            values: BTreeMap::new(),
        }
    }

    /// Resolves whether a light look is `live`, `mixed`, or `baked` in `scene`.
    ///
    /// Lamps that move by keys or flicker automatically default to [`LightMode::Live`];
    /// standing lamps default to [`LightMode::Mixed`] unless explicitly tagged.
    pub fn effective_light_mode(&self, name: &Name, scene: &Scene) -> LightMode {
        self.light_mode_with(name, scene, |matches| scene.tracks.keys().any(matches),
            |object| scene.can_lead(object))
    }

    /// Resolves light mode using the same declared channels the film evaluates.
    pub fn film_light_mode(&self, name: &Name, film: crate::Film<'_>) -> LightMode {
        self.light_mode_with(name, film.scene, |matches| film.has_track_matching(matches),
            |object| film.can_lead(object))
    }

    fn light_mode_with(
        &self, name: &Name, scene: &Scene,
        has_track: impl FnOnce(&dyn Fn(&Name) -> bool) -> bool,
        can_lead: impl Fn(&Object) -> bool,
    ) -> LightMode {
        if let Some(mode) = self.light_mode {
            return mode;
        }
        let prefix = format!("{name}.");
        if has_track(&|key| key.as_str().starts_with(&prefix)) {
            return LightMode::Live;
        }
        let carried_by_moving = scene.objects.iter().any(|o| {
            o.look == *name && (can_lead(o) || matches!(o.build, Build::Pieces { ref operators, .. } if !operators.nodes.is_empty()))
        });
        if carried_by_moving {
            return LightMode::Live;
        }
        LightMode::Mixed
    }

    /// Its [`BANDS`]: red, green, blue and the light at which each begins, always [`MOST_BANDS`] rows; those that nobody
    /// has written begin above 1.
    pub fn bands(&self) -> Option<&[f32]> {
        let (_, all) = self.values.iter().find(|(name, _)| name.as_str() == BANDS)?;
        (all.len() == 4 * MOST_BANDS).then_some(all)
    }
}

/// A picture out of a file, or a row of frames that runs with the time of the film. It says nothing about what it lies on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Picture {
    /// Relative to the scene file: one PNG, or a folder with numbered PNGs and `pictures.json`.
    pub source: String,
    /// When its first frame is seen; without it from the beginning of the film. Before it there is no picture.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start: Option<When>,
    /// 1 is the rate of the source, 0.5 half as fast, 0 its first frame for ever.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub speed: f32,
    /// How it lies on a face of another shape.
    #[serde(default)]
    pub fit: Fit,
    /// What comes after its last frame.
    #[serde(default)]
    pub end: End,
}

fn one() -> f32 {
    1.0
}

fn is_one(value: &f32) -> bool {
    *value == 1.0
}

/// How a picture lies on a face that has another shape.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fit {
    /// It fills the face; what does not fit is cut off on both sides alike.
    #[default]
    Fill,
    /// All of it is seen, with dark bars beside it.
    Whole,
}

/// What comes after the last frame.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum End {
    /// The last frame stays.
    #[default]
    Hold,
    /// It begins again.
    Loop,
    /// No picture.
    Black,
}

impl Film {
    /// The Slang file of the film's own last pass; `None` for a style of the engine, which has a
    /// name without `.slang`.
    pub fn picture_file(&self) -> Option<&str> {
        self.picture.as_deref().filter(|p| p.ends_with(".slang"))
    }
}

/// One picture as `{..}`, several as `[{..}, {..}]`.
mod pictures {
    use super::Picture;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use serde_json::Value;

    pub fn serialize<S: Serializer>(pictures: &[Picture], to: S) -> Result<S::Ok, S::Error> {
        match pictures {
            [one] => one.serialize(to),
            _ => pictures.serialize(to),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(from: D) -> Result<Vec<Picture>, D::Error> {
        // read as plain data first, so that a wrong word is named and not only refused
        let written = match Value::deserialize(from)? {
            Value::Array(all) => all,
            one => vec![one],
        };
        let read = written.into_iter().map(serde_json::from_value);
        read.collect::<Result<_, _>>().map_err(serde::de::Error::custom)
    }
}

/// One number as `0.8`, several as `[1, 0.8, 0.6]`.
mod numbers {
    use rendom_core::Name;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::collections::BTreeMap;

    #[derive(Serialize, Deserialize)]
    #[serde(
        untagged,
        expecting = "a value is a number or a list of numbers: 0.8 or [1, 0.8, 0.6]"
    )]
    enum Written {
        One(f32),
        Many(Vec<f32>),
        Rows(Vec<Vec<f32>>),
    }

    const BANDS: &str = super::BANDS;

    /// [`BANDS`] as shaders read them: always eight rows of red, green, blue and the light at which it begins. Rows that
    /// nobody has written begin beyond all light.
    fn bands(rows: &[Vec<f32>]) -> Result<Vec<f32>, String> {
        let number = rows.len();
        if !(1..=super::MOST_BANDS).contains(&number) {
            return Err(format!("\"{BANDS}\" has {number} colours; 1 to {} are possible", super::MOST_BANDS));
        }
        let mut all: Vec<f32> = Vec::new();
        for (i, row) in rows.iter().enumerate() {
            let begins = match row[..] {
                [_, _, _] => i as f32 / number as f32,
                [_, _, _, begins] => begins,
                _ => return Err(format!("a colour of \"{BANDS}\" is [red, green, blue], or with the light at which it begins, 0 to 1")),
            };
            if !row.iter().all(|share| share.is_finite() && *share >= 0.0) {
                return Err(format!("\"{BANDS}\" holds a number below 0"));
            }
            let before = all.last().copied();
            if i == 0 && begins != 0.0 || before.is_some_and(|before| begins <= before) || begins > 1.0 {
                return Err(format!("\"{BANDS}\" go from shadow to light: the first begins at 0, each one above the one before it, none above 1"));
            }
            all.extend([row[0], row[1], row[2], begins]);
        }
        let last = [all[all.len() - 4], all[all.len() - 3], all[all.len() - 2], NEVER];
        while all.len() < 4 * super::MOST_BANDS {
            all.extend(last);
        }
        Ok(all)
    }

    /// More than any light.
    const NEVER: f32 = 2.0;

    pub fn serialize<S: Serializer>(
        values: &BTreeMap<Name, Vec<f32>>,
        to: S,
    ) -> Result<S::Ok, S::Error> {
        to.collect_map(values.iter().map(|(name, v)| match v[..] {
            // the fog has a value of this name, too, and it is one number
            _ if name.as_str() == BANDS && v.len() == 4 * super::MOST_BANDS => {
                let rows = v.chunks(4).filter(|row| row.last().is_some_and(|begins| *begins < NEVER));
                (name, Written::Rows(rows.map(<[f32]>::to_vec).collect()))
            }
            [one] => (name, Written::One(one)),
            _ => (name, Written::Many(v.clone())),
        }))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        from: D,
    ) -> Result<BTreeMap<Name, Vec<f32>>, D::Error> {
        let written = BTreeMap::<Name, Written>::deserialize(from)?;
        let values = written.into_iter().map(|(name, value)| match value {
            Written::Rows(rows) if name.as_str() == BANDS => {
                bands(&rows).map(|all| (name, all)).map_err(serde::de::Error::custom)
            }
            Written::Rows(_) => Err(serde::de::Error::custom(format!(
                "\"{name}\" is a number or a list of numbers: 0.8 or [1, 0.8, 0.6]"
            ))),
            Written::One(one) => Ok((name, vec![one])),
            Written::Many(many) => Ok((name, many)),
        });
        values.collect()
    }
}

/// How dense forests and cut-out leaves are drawn in `fast` quality.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Forest {
    /// Exact cut-out leaf shadows everywhere and no small-plant thinning (default).
    #[default]
    Exact,
    /// Direct cut-out leaf shadows within 30 m (opaque cards beyond 30 m and in sky probes)
    /// and angular thinning of small plants below 4 px.
    Light,
}

impl Forest {
    /// The default mode, omitted when serialising.
    pub fn is_exact(&self) -> bool {
        *self == Self::Exact
    }
}

/// What the film brings along besides the surfaces of its looks. Each function has its own
/// Slang file, relative to the scene file; the signatures stand in `film.slang`. Without a
/// file the engine's own is used.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Film {
    /// Opt in to the living scene drawing rules.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rules: Option<u32>,
    /// File with `film_distance`, the film's distance field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub distance: Option<String>,
    /// File with `film_light`, which replaces the light of the engine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub light: Option<String>,
    /// File with `film_air`, which is added to the engine's fog.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub air: Option<String>,
    /// Static, walkable mesh that the shared ground-height field follows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fog_ground: Option<rendom_motion::wind::ObjectNames>,
    /// How dense forests and cut-out leaves are drawn in `fast` (`"exact"` default, `"light"` faster).
    #[serde(default, skip_serializing_if = "Forest::is_exact")]
    pub forest: Forest,
    /// The last pass over the finished picture: a style of the engine by name, `"wash"`, or a Slang
    /// file of the film with `film_picture`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub picture: Option<String>,
    /// Values of the last pass that differ from their defaults. A track `picture.<value>` moves one.
    #[serde(default, with = "numbers", skip_serializing_if = "BTreeMap::is_empty")]
    pub picture_values: BTreeMap<Name, Vec<f32>>,
    /// Objects the last pass leaves bare, without a line: falling snow. At most four.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub picture_spared: Vec<Name>,
    /// Optional world-anchored 3D strokes or baked paint layer JSON manifest (`rendom.strokes.3d/1`)
    /// applied by the style pass (`film.picture`). Relative to the scene folder; zero cost when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub picture_strokes: Option<String>,
    /// Operators of the film.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub operators: Vec<Operator>,
    /// Shapes of the film, for objects that name them: `"build": {"kind": "field", "shape": ...}`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shapes: Vec<FieldShape>,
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

/// Curve shape through a shot's camera keys.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShotPath {
    /// Straight segments between keys unless a key sets `ease: "spline"` (legacy default).
    #[default]
    Line,
    /// Monotone cubic Hermite (PCHIP) spline through keys: continuous place and speed, never
    /// overshoots; breaks into a deliberate corner only at keys with `corner: true`.
    Spline,
}

impl ShotPath {
    /// The legacy default, which is omitted when serialising.
    pub fn is_line(&self) -> bool {
        *self == Self::Line
    }
}

fn is_false(value: &bool) -> bool {
    !*value
}

/// The camera at one time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraKey {
    /// When.
    pub at: When,
    /// Speed along the stretch to the next key.
    #[serde(default)]
    pub ease: Ease,
    /// Break a spline camera path into a deliberate corner at this key.
    #[serde(default, skip_serializing_if = "is_false")]
    pub corner: bool,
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
    /// Curve shape through the camera keys (`"line"` default for old scenes, `"spline"` for smooth paths).
    #[serde(default, skip_serializing_if = "ShotPath::is_line")]
    pub path: ShotPath,
    /// The camera, in the order of time.
    pub camera: Vec<CameraKey>,
}

impl Scene {
    /// A shape by its name: of the engine or of this film.
    pub fn shape(&self, name: &Name) -> Option<FieldShape> {
        let own = self.film.shapes.iter().find(|shape| shape.name == *name);
        own.cloned().or_else(|| FieldShape::find(name.as_str()))
    }

    /// The named shape of an object and its values, one for each value of the shape: a track `<object>.<value>` in
    /// `tracks`, else what the object sets, else the default. `None` for every other object.
    pub fn shape_of(
        &self,
        object: &Object,
        tracks: &BTreeMap<Name, f32>,
    ) -> Result<Option<(FieldShape, Vec<f32>)>, Error> {
        let Build::Field {
            shape: Some(name),
            set,
            ..
        } = &object.build
        else {
            return Ok(None);
        };
        // `Scene::check` has refused a name that nobody knows
        let Some(shape) = self.shape(name) else {
            return Ok(None);
        };
        let mut values = shape.values_of(set)?;
        for (value, knob) in values.iter_mut().zip(&shape.values) {
            let track = Name::new(&format!("{}.{}", object.name, knob.name));
            if let Some(moved) = track.ok().and_then(|track| tracks.get(&track)) {
                *value = *moved;
            }
        }
        Ok(Some((shape, values)))
    }
}

impl Object {
    /// Small lights carried by a hanging prop or line.
    pub fn hanging_lights(&self) -> impl Iterator<Item = &crate::cloth::HangLight> {
        let (held, line) = match &self.build {
            Build::Mesh { hang, .. } => (hang.as_ref().and_then(|hang| hang.light.as_ref()), None),
            Build::Copies { hang, .. } => (None, hang.as_ref()),
            _ => (None, None),
        };
        held.into_iter().chain(line.into_iter().flat_map(|line| {
            line.bodies.iter().filter_map(|body| body.light.as_ref())
        }))
    }

    /// The looks it is made of: its own, and those of the parts of a mesh.
    pub fn looks(&self) -> impl Iterator<Item = &Name> {
        let parts = match &self.build {
            Build::Mesh { parts, .. } => Some(parts.values()),
            _ => None,
        };
        std::iter::once(&self.look).chain(parts.into_iter().flatten())
    }

    /// Its number on the card.
    pub fn id(&self) -> ObjectId {
        self.name.object_id()
    }

    /// True when any of `yaw`, `pitch`, or `roll` is non-zero.
    pub fn has_turn(&self) -> bool {
        self.yaw != 0.0 || self.pitch != 0.0 || self.roll != 0.0
    }

    /// Its turn in the world.
    pub fn turn(&self) -> Turn {
        turn_from_angles(self.yaw, self.pitch, self.roll)
    }

    /// Table and motion of its pieces, transformed into world space. A solid object is a table
    /// of one row, whose id is 1. `None` for planes, fields and points.
    pub fn pieces(&self) -> Option<(Table, &Graph)> {
        match &self.build {
            Build::Solid { extra, operators }
            | Build::Letters {
                extra, operators, ..
            }
            | Build::Mesh {
                extra, operators, ..
            }
            | Build::Field {
                shape: Some(_),
                extra,
                operators,
                ..
            } => {
                let mut table = place_table_in_world(self, extra, true)
                    .with("id", Column::U32(vec![1]))
                    .with("rest_place", Column::Vec3(vec![self.at]))
                    .with("rest_turn", Column::Turn(vec![self.turn()]))
                    .with("full_size", Column::Vec3(vec![self.body()]));
                if let Build::Field {
                    seed: Some(seed), ..
                } = self.build
                {
                    table = table.with("seed", Column::U32(vec![seed]));
                }
                Some((table, operators))
            }
            Build::Pieces {
                table, operators, ..
            } => Some((place_table_in_world(self, table, true), operators)),
            Build::Copies {
                table,
                operators,
                sizes,
                hang: None,
                ..
            } => Some((self.copies(table, sizes), operators)),
            Build::Copies { hang: Some(_), .. } => None,
            _ => None,
        }
    }

    /// Is it a part of the film's one distance field?
    pub fn is_film_field(&self) -> bool {
        matches!(self.build, Build::Field { shape: None, .. })
    }

    /// Is it a 3D air volume (fog, cloud, smoke or steam)?
    pub fn is_volume(&self) -> bool {
        matches!(self.build, Build::Volume { .. })
    }

    /// Its full size as a body: that of the scene, but a flat sign has two sides.
    pub fn body(&self) -> Vec3 {
        let [width, depth, height] = self.size;
        match self.build {
            Build::Letters { .. } => [width, depth.max(FLAT), height],
            _ => self.size,
        }
    }

    /// Copies as pieces: each is a box around the zero of its model, and grows out of it.
    fn copies(&self, table: &Table, sizes: &[Vec3]) -> Table {
        let rows = table.rows();
        let scale = |row: usize| table.f32s("scale").map_or(1.0, |all| all[row]);
        let size = |row: usize| {
            let variant = table.u32s("variant").map_or(0, |all| all[row] as usize);
            sizes.get(variant).copied().unwrap_or([0.0; 3])
        };
        let full = (0..rows).map(|row| size(row).map(|x| x * scale(row)));
        let full = Column::Vec3(full.collect());
        let mut placed = place_table_in_world(self, table, true)
            .with("full_size", full)
            .with("anchor_place", Column::Vec3(vec![[0.0; 3]; rows]));
        if let (Some(leans), true) = (table.vec3s("lean"), self.has_turn()) {
            let turned = leans.iter().map(|lean| rotate(self.turn(), *lean));
            placed = placed.with("lean", Column::Vec3(turned.collect()));
        }
        placed
    }

    /// Table and motion of its points, transformed into world space. `None` for non-point builds.
    pub fn points(&self) -> Option<(Table, &Graph)> {
        match &self.build {
            Build::Points { table, operators } => {
                Some((place_table_in_world(self, table, false), operators))
            }
            _ => None,
        }
    }

    /// The shapes of its pieces: for each row 0, a box, or a number that counts the list from 1. Both are empty when all
    /// are boxes.
    pub fn shapes(&self) -> (&[u32], &[Shape]) {
        match &self.build {
            Build::Pieces { table, shapes, .. } if !shapes.is_empty() => table
                .u32s("shape")
                .map_or((&[], &[]), |of| (of, &shapes[..])),
            _ => (&[], &[]),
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

/// The full size of the box around zero that holds all pieces of a model.
fn around_zero(objects: &[Object]) -> Vec3 {
    let mut far = [0.0f32; 3];
    for (table, _) in objects.iter().filter_map(Object::pieces) {
        let places = table.vec3s("rest_place").unwrap_or_default();
        let sizes = table.vec3s("full_size").unwrap_or_default();
        for (row, (place, size)) in places.iter().zip(sizes).enumerate() {
            let turn = table.turns("rest_turn").map_or(UPRIGHT, |turns| turns[row]);
            for axis in 0..3 {
                // how far the box reaches along this axis of the world
                let mut unit = [0.0; 3];
                unit[axis] = 1.0;
                let own = rotate_back(turn, unit);
                let reach: f32 = (0..3).map(|i| 0.5 * size[i] * own[i].abs()).sum();
                far[axis] = far[axis].max(place[axis].abs() + reach);
            }
        }
    }
    far.map(|x| 2.0 * x)
}

impl Scene {
    /// Reads a scene from pure text and checks its form. Every mistake reports its place and next
    /// step, and all mistakes found in one pass are returned together.
    ///
    /// If any object references an external table file (`"table": {"file": "..."}`), use
    /// [`Scene::load`] or [`Scene::load_file`] instead.
    pub fn read(file: &str, text: &str) -> Result<Self, Error> {
        load_scene(file, text, None, None)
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
        let mut read_bytes = |rel: &str| read_file(rel).map(String::into_bytes);
        load_scene(file, text, Some(&mut read_bytes), None)
    }

    /// Reads a scene and loads every external table file (`.rtab` binary or `.json` text)
    /// through `read_file`. `read_file` receives the relative path written in the scene, so tests
    /// need no disk. Missing, damaged or unfitting table files are reported with file, line where
    /// possible, and next step.
    pub fn load_bytes<F>(file: &str, text: &str, mut read_file: F) -> Result<Self, Error>
    where
        F: FnMut(&str) -> Result<Vec<u8>, String>,
    {
        load_scene(file, text, Some(&mut read_file), None)
    }

    /// Loads a scene file from disk together with any external table files (`.rtab` or `.json`)
    /// relative to its folder. Every path in it must be spelled as the file is, or another system
    /// would not find it.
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
        let folders = Folders::default();
        let mut read = |rel: &str| {
            if let Some(real) = folders.other_spelling(folder, rel) {
                return Err(format!("on the disk it is spelled \"{real}\""));
            }
            std::fs::read(folder.join(rel)).map_err(|error| error.to_string())
        };
        load_scene(&file_label, &text, Some(&mut read), Some(folder))
    }

    /// The ticks at which the triangles of an object, or of a model it copies, become others, in the order of time.
    pub fn changes(&self, object: &Object) -> Vec<Tick> {
        let own = |object: &Object| match &object.build {
            // from the beginning on the first form stands there
            Build::Mesh { ticks, .. } => ticks.iter().skip(1).copied().collect(),
            _ => Vec::new(),
        };
        let Build::Copies { of, .. } = &object.build else {
            return own(object);
        };
        let models = of.iter().filter_map(|name| self.models.get(name));
        let mut all: Vec<Tick> = models.flatten().flat_map(own).collect();
        all.sort();
        all.dedup();
        all
    }

    /// The objects in the order of their names. Whatever is drawn is joined in this order, so the order in the text of a
    /// scene has no say in a picture: it would decide which of two stones that touch is met.
    pub fn by_name(&self) -> Vec<&Object> {
        let mut objects: Vec<_> = self.objects.iter().collect();
        objects.sort_by(|a, b| a.name.cmp(&b.name));
        objects
    }

    /// The objects of all models, in the order in which their bodies lie on the card: models by name, their objects as
    /// written.
    pub fn model_objects(&self) -> impl Iterator<Item = &Object> {
        self.models.values().flatten()
    }

    /// So many bits the row of a hit keeps for the number of a body in its model: `COPY_BITS` of `rest.slang`. 0 without
    /// copies.
    pub fn copy_bits(&self) -> u32 {
        let copies = |object: &Object| matches!(object.build, Build::Copies { .. });
        if !self.objects.iter().any(copies) {
            return 0;
        }
        let bodies = |objects: &Vec<Object>| {
            let tables = objects.iter().filter_map(Object::pieces);
            tables.map(|(table, _)| table.rows()).sum::<usize>()
        };
        let most = self.models.values().map(bodies).max().unwrap_or(0);
        usize::BITS - most.saturating_sub(1).max(1).leading_zeros()
    }

    /// Measures the models and tells the copies. Whoever builds or changes a scene in memory calls it before
    /// [`Scene::check`]; reading a scene does it.
    pub fn settle(&mut self) {
        let own = own_colours();
        let bare = |object: &Object| object.look == own && matches!(object.build, Build::Mesh { .. });
        if self.objects.iter().chain(self.model_objects()).any(bare) {
            self.looks.entry(own).or_insert_with(|| Look::plain(OWN_COLOURS));
        }
        let sizes: BTreeMap<&Name, Vec3> = self
            .models
            .iter()
            .map(|(name, objects)| (name, around_zero(objects)))
            .collect();
        for object in &mut self.objects {
            if let Build::Copies {
                of,
                sizes: found,
                table,
                operators,
                ..
            } = &mut object.build
            {
                // wind leans what stands upright, without a word in the table
                let sways = operators.nodes.iter().any(|node| node.operator.as_str() == rendom_motion::sway::NAME);
                if sways && table.column("lean").is_none() {
                    let upright = Column::Vec3(vec![[0.0; 3]; table.rows()]);
                    *table = std::mem::take(table).with("lean", upright);
                }
                let size = |name| sizes.get(name).copied().unwrap_or([0.0; 3]);
                *found = of.iter().map(size).collect();
            }
        }
    }

    /// The bodies of these copies as pieces, in the own space of the object that sets them: one table for each object
    /// of its models, whose list of shapes belongs to it. Place, size, turn, tone, seed and pattern are those that a ray meets in the copy; a lean is lost,
    /// because a box cannot have it. `which` gets the id of a copy.
    pub fn written_out(
        &self,
        object: &Object,
        which: impl Fn(u32) -> bool,
    ) -> Result<Vec<(&Object, Table)>, Error> {
        let Build::Copies { of, table, hang: None, .. } = &object.build else {
            return Ok(Vec::new());
        };
        let own = Object {
            at: [0.0; 3],
            yaw: 0.0,
            pitch: 0.0,
            roll: 0.0,
            ..object.clone()
        };
        let (records, _) = own.pieces().expect("copies are pieces");
        let copies = records.pieces(object.id())?;
        let (variant, scale) = (table.u32s("variant"), table.f32s("scale"));
        let mut all = Vec::new();
        for (n, name) in of.iter().enumerate() {
            let ours = |row: &usize| {
                which(copies[*row].id) && variant.map_or(0, |all| all[*row] as usize) == n
            };
            let rows: Vec<usize> = (0..copies.len()).filter(ours).collect();
            for inner in self.models.get(name).into_iter().flatten() {
                let Some((bodies, _)) = inner.pieces().filter(|_| !rows.is_empty()) else {
                    continue;
                };
                let bodies = bodies.pieces(inner.id())?;
                let found = rows.iter().flat_map(|row| {
                    let scale = scale.map_or(1.0, |all| all[*row]);
                    let copy = &copies[*row];
                    bodies.iter().map(move |body| body.in_copy(copy, scale, [0.0; 3]))
                });
                let mut found: Vec<PieceRest> = found.collect();
                // ids are mixed of two numbers, so among very many two may be the same
                let mut taken = std::collections::BTreeSet::new();
                for piece in &mut found {
                    while !taken.insert(piece.id) {
                        piece.id = piece.id.wrapping_add(1);
                    }
                }
                let vec3 = |of: fn(&PieceRest) -> Vec3| Column::Vec3(found.iter().map(of).collect());
                let turn = |of: fn(&PieceRest) -> Turn| Column::Turn(found.iter().map(of).collect());
                let u32 = |of: fn(&PieceRest) -> u32| Column::U32(found.iter().map(of).collect());
                let table = Table::default()
                    .with("id", u32(|p| p.id))
                    .with("seed", u32(|p| p.seed))
                    .with("group", u32(|p| p.group))
                    .with("rest_place", vec3(|p| p.rest_place))
                    .with("rest_turn", turn(|p| p.rest_turn))
                    .with("full_size", vec3(|p| p.full_size))
                    .with("anchor_place", vec3(|p| p.anchor_place))
                    .with("anchor_turn", turn(|p| p.anchor_turn))
                    .with("pattern_offset", vec3(|p| p.pattern_offset))
                    .with("colour", vec3(|p| p.colour));
                let (of, _) = inner.shapes();
                let table = match of.is_empty() {
                    true => table,
                    false => {
                        let of = rows.iter().flat_map(|_| of).copied().collect();
                        table.with("shape", Column::U32(of))
                    }
                };
                all.push((inner, table));
            }
        }
        Ok(all)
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
        check_located(self, None, &BTreeMap::new(), None)
    }

    /// The same, and whether every file it names is spelled as on the disk, for a scene that was
    /// not read by [`Scene::load_file`].
    pub fn check_in(&self, folder: &Path) -> Vec<Error> {
        check_located(self, None, &BTreeMap::new(), Some(folder))
    }

    /// Checks the authored clock while declared act strikes are still waiting for performance.
    pub fn check_awaiting_acts(&self, time: &FilmTime) -> Vec<Error> {
        let waiting: Vec<_> = self.acts.iter().flat_map(|act| crate::act_strikes(&act.name))
            .filter_map(|name| time.strikes.get(&name).err()).collect();
        check_time(self, time, !self.scripts.is_empty()).into_iter()
            .chain(self.acts.iter().filter_map(|act| {
                act.from.resolve(&time.strikes).err().filter(|error| {
                    self.scripts.is_empty() || !waits_for_script(&act.from, error)
                })
            }))
            .filter(|error| !waiting.contains(error))
            .collect()
    }

    /// Checks every time reference, shot boundary, and key ordering against `time`.
    pub fn check_time(&self, time: &FilmTime) -> Vec<Error> {
        check_time(self, time, false)
    }
}

#[cfg(test)]
mod forest_tests {
    use super::*;
    use serde_json::json;

    fn scene_json(film: serde_json::Value) -> String {
        json!({
            "schema": SCHEMA,
            "name": "forest_setting",
            "frame": [16, 9],
            "seed": 1,
            "film": film,
            "objects": [],
            "shots": [{"name": "s1", "from": 0, "to": 1, "camera": [
                {"at": 0, "pos": [0.0, -5.0, 2.0], "target": [0.0, 0.0, 1.0], "vfov": 45.0}
            ]}]
        })
        .to_string()
    }

    #[test]
    fn forest_defaults_to_exact_and_refuses_unknown_word() {
        let def = Scene::read("default.json", &scene_json(json!({}))).unwrap();
        assert_eq!(def.film.forest, Forest::Exact);

        let exact = Scene::read("exact.json", &scene_json(json!({"forest": "exact"}))).unwrap();
        assert_eq!(exact.film.forest, Forest::Exact);

        let light = Scene::read("light.json", &scene_json(json!({"forest": "light"}))).unwrap();
        assert_eq!(light.film.forest, Forest::Light);

        let err = Scene::read("bad.json", &scene_json(json!({"forest": "cheap"}))).unwrap_err();
        assert_eq!(err.code, "scene.invalid_value");
    }
}
