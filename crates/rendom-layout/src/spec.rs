//! Scene text types with relations, camera wishes and groups (`docs/AGENT_WORKFLOW.md`,
//! sections 3 and 5; `docs/SCALE.md`, sections 2 and 4).

use rendom_core::{Camera, Error, Failure, Name, When};
use rendom_scene::{Build, Ease, FilmHooks, Look, SCHEMA, Seen, Track};
use serde::{Deserialize, Serialize};
use serde_json::error::Category;
use std::collections::BTreeMap;

fn yes() -> bool {
    true
}

fn is_yes(value: &bool) -> bool {
    *value
}

fn is_zero(value: &f32) -> bool {
    *value == 0.0
}

fn is_false(value: &bool) -> bool {
    !*value
}

/// A scene as written by an agent, before relations and camera wishes are solved into plain
/// coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayoutScene {
    /// [`SCHEMA`] (`"rendom.scene/1"`).
    pub schema: String,
    /// Name of the film.
    pub name: Name,
    /// Optional clock file name from the authored scene text. Not carried into `rendom_scene::Scene`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clock: Option<String>,
    /// Picture shape `[width, height]`. Only their ratio counts here.
    pub frame: [u32; 2],
    /// Random seed of the film.
    pub seed: u64,
    /// How its light is calculated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed: Option<rendom_scene::Speed>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wind: Option<rendom_scene::wind::Wind>,
    /// The film's own shader functions and operators.
    #[serde(default)]
    pub film: FilmHooks,
    /// Objects with plain places or relations.
    pub objects: Vec<LayoutObject>,
    /// Things that are drawn only as copies. Their objects have plain places, counted from the zero of the model.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub models: BTreeMap<Name, Vec<rendom_scene::Object>>,
    /// Named groups, optionally with `centre_x` or `scale`.
    #[serde(default)]
    pub groups: Vec<LayoutGroup>,
    /// Materials, lights, fog and water, by name.
    #[serde(default)]
    pub looks: BTreeMap<Name, Look>,
    /// Tracks that change with film time.
    #[serde(default)]
    pub tracks: BTreeMap<Name, Track>,
    /// Contact constraints between two skinned rigs (such as holding hands).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub links: Vec<rendom_scene::RigLink>,
    /// Optional named 3D baked-light zones.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub light_zones: Vec<rendom_scene::LightZone>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub acts: Vec<rendom_scene::Act>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scripts: Vec<rendom_scene::Script>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sound: Option<rendom_scene::SoundSettings>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sounds: Vec<rendom_scene::Sound>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub buses: Vec<rendom_scene::Bus>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rooms: Vec<rendom_scene::Room>,
    /// Shots in the order of the film.
    pub shots: Vec<LayoutShot>,
}

impl LayoutScene {
    /// Parses a scene text and checks JSON syntax and keys. File and line are attached on error.
    pub fn read(file: &str, text: &str) -> Result<Self, Error> {
        serde_json::from_str(text).map_err(|error| {
            let message = error.to_string();
            let code = match error.classify() {
                Category::Data if message.starts_with("sound.two_starts") => "sound.two_starts",
                Category::Data if message.starts_with("unknown field") => "scene.unknown_key",
                Category::Data => "scene.invalid_value",
                _ => "scene.invalid_json",
            };
            Error::new(
                Failure::Refused,
                code,
                message,
                "correct this line; docs/AGENT_WORKFLOW.md, section 3, lists the allowed keys",
            )
            .at(file, error.line() as u32)
        })
    }

    /// Picture aspect ratio `width / height`.
    pub fn aspect(&self) -> f64 {
        f64::from(self.frame[0]) / f64::from(self.frame[1])
    }

    /// Checks whether `schema` matches the supported schema string.
    pub fn has_valid_schema(&self) -> bool {
        self.schema == SCHEMA
    }
}

/// One component of an object's `size`: a plain number in metres or a reference to another
/// object's measure on the same axis (`"lawn"`, `"lawn+0.3"`, `"hall-1"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum SizeValue {
    /// Plain metres.
    Number(f64),
    /// Reference to another object's size on the same axis, plus or minus metres.
    Ref(String),
}

/// Alignment against another object or group.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AlignSpec {
    /// Same X centre.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x: Option<Name>,
    /// Same Y centre.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y: Option<Name>,
    /// Same left (-X) face.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left: Option<Name>,
    /// Same right (+X) face.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub right: Option<Name>,
    /// Same front (-Y) face.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub front: Option<Name>,
    /// Same back (+Y) face.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub back: Option<Name>,
}

/// Inset from an edge of the object named in `on`, in metres.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InsideSpec {
    /// Metres inward from the left (-X) edge of `on`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left: Option<f64>,
    /// Metres inward from the right (+X) edge of `on`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub right: Option<f64>,
    /// Metres inward from the front (-Y) edge of `on`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub front: Option<f64>,
    /// Metres inward from the back (+Y) edge of `on`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub back: Option<f64>,
}

/// Screen-based X placement, solved once from the finished camera at one time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScreenSpec {
    /// Target horizontal centre in screen points (0 left to 100 right).
    pub x: f64,
    /// Moment at which the screen placement is solved.
    pub at: When,
}

/// One authored object in the scene text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayoutObject {
    /// Stable name.
    pub name: Name,
    /// Size class from `docs/SCALE.md`. Optional during parsing so `size.missing` can be reported
    /// together with all other faults.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class: Option<String>,
    /// Full `[width, depth, height]` in scene metres, or size references.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<Vec<SizeValue>>,
    /// Explanation when a size lies outside its class (or for class `free`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_reason: Option<String>,
    /// Plain middle `[x, y]` or `[x, y, z]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<Vec<f64>>,
    /// Stands on the top face of this object or group.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on: Option<Name>,
    /// Metres above the top face of `on`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lift: Option<f64>,
    /// Metres to sink the foot into the surface of `on` (so wide bases sit flush on a slope).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sink: Option<f64>,
    /// Placed immediately to the left (-X) of this object or group.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left_of: Option<Name>,
    /// Placed immediately to the right (+X) of this object or group.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub right_of: Option<Name>,
    /// Placed immediately in front (-Y) of this object or group.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub front_of: Option<Name>,
    /// Placed immediately behind (+Y) of this object or group.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub behind: Option<Name>,
    /// Metres between touching faces for `left_of` / `right_of` / `front_of` / `behind`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gap: Option<f64>,
    /// Align faces or centres with another object or group.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub align: Option<AlignSpec>,
    /// Metres inward from an edge of `on`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inside: Option<InsideSpec>,
    /// Horizontal placement in screen points at one time, solved after the camera.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen: Option<ScreenSpec>,
    /// Metres `[to the right, to the back]` away from the place that the other keys give: one of a
    /// ring is the middle of the ring plus this. It fixes no direction by itself.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aside: Option<[f64; 2]>,
    /// Turn around Z in degrees, counterclockwise seen from above.
    #[serde(default)]
    pub yaw: f32,
    /// Tilt around X in degrees (right-hand rule around +X).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub pitch: f32,
    /// Tilt around Y in degrees (right-hand rule around +Y).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub roll: f32,
    /// Material name. Defaults to `"default"` if omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub look: Option<Name>,
    /// Which rays meet it, carried into the scene.
    #[serde(default, skip_serializing_if = "Seen::is_both")]
    pub seen: Seen,
    /// Does light notice it? Carried into the scene.
    #[serde(default = "yes", skip_serializing_if = "is_yes")]
    pub casts: bool,
    /// When `true`, the object stays in the scene and layout relations but is omitted from rendering.
    #[serde(default, skip_serializing_if = "is_false")]
    pub hidden: bool,
    /// Keyframes moving this object over film time (smooth spline by default; corner per key).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keys: Vec<rendom_scene::ObjectKey>,
    /// What the object is made of.
    #[serde(default)]
    pub build: Build,
    /// Optional landing time for piece objects.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub land: Option<When>,
    /// Why this object is allowed to hang or float without standing on another object.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hangs: Option<String>,
    /// Names of objects or groups this object is intentionally allowed to overlap with.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub into: Vec<Name>,
}

/// A named group in the scene text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayoutGroup {
    /// Stable group name, sharing namespace with objects.
    pub name: Name,
    /// Objects and/or other groups in this group.
    pub members: Vec<Name>,
    /// Moves the whole group in X so its midpoint lies over the midpoint of this object or group.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub centre_x: Option<Name>,
    /// Scale factor for size checks: real size = scene size * scale.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<f32>,
    /// Metres by which the whole group is lifted: every member that stands on something outside the
    /// group takes them, and what stands on members comes along.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lift: Option<f64>,
}

/// Ease mode in layout camera keys (re-exported from `rendom_scene::Ease`, which accepts `"stop"`
/// as an alias for `Out`).
pub type LayoutEase = Ease;

/// Camera specification: either a single camera or a timed list of camera keys.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ShotCamera {
    /// A single static camera for the shot.
    Single(Box<CameraSpec>),
    /// A timed list of camera keys (moving camera).
    Keys(Vec<LayoutCameraKey>),
}

/// One camera specification: either plain (`pos`, `target`, `vfov`) or by intent (`eye_z`, `want`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CameraSpec {
    /// Plain camera position.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pos: Option<[f32; 3]>,
    /// Plain camera target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<[f32; 3]>,
    /// Vertical field of view in degrees.
    pub vfov: f64,
    /// Focus distance in metres (defaults to 1.0 or distance to subject).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focus: Option<f32>,
    /// Lens aperture diameter in metres (defaults to 0.0).
    #[serde(default)]
    pub aperture: f32,
    /// Lens shift `[sideways, up]` in shares of the picture height (defaults to `[0, 0]`).
    #[serde(default)]
    pub shift: [f32; 2],
    /// Camera eye height in metres for camera-by-intent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eye_z: Option<f64>,
    /// Orbit angle in degrees around the subject footprint centre (+ right, - left).
    #[serde(default)]
    pub round: f64,
    /// Screen wishes for camera-by-intent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub want: Option<BTreeMap<String, serde_json::Value>>,
}

/// One timed camera key in a moving camera list.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayoutCameraKey {
    /// When this key holds.
    pub at: When,
    /// Interpolation mode to the next key.
    #[serde(default)]
    pub ease: LayoutEase,
    /// Break a spline camera path into a deliberate corner at this key.
    #[serde(default, skip_serializing_if = "is_false")]
    pub corner: bool,
    /// Plain camera position.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pos: Option<[f32; 3]>,
    /// Plain camera target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<[f32; 3]>,
    /// Vertical field of view in degrees.
    pub vfov: f64,
    /// Focus distance in metres.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focus: Option<f32>,
    /// Lens aperture diameter in metres.
    #[serde(default)]
    pub aperture: f32,
    /// Lens shift `[sideways, up]` in shares of the picture height (defaults to `[0, 0]`).
    #[serde(default)]
    pub shift: [f32; 2],
    /// Camera eye height in metres for camera-by-intent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eye_z: Option<f64>,
    /// Orbit angle in degrees around the subject footprint centre.
    #[serde(default)]
    pub round: f64,
    /// Screen wishes for camera-by-intent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub want: Option<BTreeMap<String, serde_json::Value>>,
}

impl LayoutCameraKey {
    /// Extracts the underlying [`CameraSpec`].
    pub fn spec(&self) -> CameraSpec {
        CameraSpec {
            pos: self.pos,
            target: self.target,
            vfov: self.vfov,
            focus: self.focus,
            aperture: self.aperture,
            shift: self.shift,
            eye_z: self.eye_z,
            round: self.round,
            want: self.want.clone(),
        }
    }
}

/// Parsed form of a [`CameraSpec`].
#[derive(Debug, Clone, PartialEq)]
pub enum ParsedCamera {
    /// Plain camera, passed through untouched.
    Plain(Camera),
    /// Camera by intent, to be solved from wishes.
    Intent(CameraIntent),
}

/// Parsed wishes for a single subject.
#[derive(Debug, Clone, PartialEq)]
pub struct CameraIntent {
    /// Eye height in metres.
    pub eye_z: f64,
    /// Vertical field of view in degrees.
    pub vfov: f64,
    /// Orbit angle in degrees around subject footprint centre (+ right, - left).
    pub round: f64,
    /// Optional focus override.
    pub focus: Option<f32>,
    /// Lens aperture.
    pub aperture: f32,
    /// Lens shift `[sideways, up]` in shares of the picture height.
    pub shift: [f32; 2],
    /// Subject object or group name.
    pub subject: Name,
    /// Desired projected height in points (0..100).
    pub height: f64,
    /// Desired projected horizontal centre in points (0..100).
    pub x: f64,
    /// Desired horizon height from top in points (0..100). Defaults to 45 if omitted.
    pub horizon_y: f64,
    /// Whether `horizon_y` was explicitly requested.
    pub horizon_explicit: bool,
    /// Whether `x` was explicitly requested.
    pub x_explicit: bool,
}

impl CameraSpec {
    /// Validates and classifies this camera spec as plain or intent-based.
    pub fn parse(&self) -> Result<ParsedCamera, Error> {
        let has_plain = self.pos.is_some() || self.target.is_some();
        let has_intent = self.want.is_some() || self.eye_z.is_some();

        if has_plain && has_intent {
            return Err(Error::new(
                Failure::Refused,
                "camera.too_many",
                "camera mixes plain pos/target with intent eye_z/want",
                "use either plain pos/target/vfov or eye_z/vfov/want, not both",
            ));
        }

        if !self.shift.iter().all(|v| v.is_finite()) {
            return Err(Error::new(
                Failure::Refused,
                "camera.no_answer",
                format!("camera shift {:?} contains a non-finite number", self.shift),
                "give finite numbers for shift: [sideways, up]",
            ));
        }
        if !self.aperture.is_finite() || self.focus.is_some_and(|f| !f.is_finite()) {
            return Err(Error::new(
                Failure::Refused,
                "camera.no_answer",
                "camera focus or aperture is not finite",
                "give finite numbers for focus and aperture",
            ));
        }

        if has_plain {
            let (Some(pos), Some(target)) = (self.pos, self.target) else {
                return Err(Error::new(
                    Failure::Refused,
                    "camera.no_answer",
                    "plain camera needs both pos and target",
                    "give pos: [x, y, z] and target: [x, y, z]",
                ));
            };
            if !pos.iter().all(|v| v.is_finite()) || !target.iter().all(|v| v.is_finite()) {
                return Err(Error::new(
                    Failure::Refused,
                    "camera.no_answer",
                    "plain camera pos or target contains a non-finite number",
                    "give finite metres for pos and target",
                ));
            }
            if !self.vfov.is_finite() || self.vfov <= 0.0 || self.vfov >= 180.0 {
                return Err(Error::new(
                    Failure::Refused,
                    "camera.no_answer",
                    format!("vfov {} is outside (0, 180)", self.vfov),
                    "give a vertical field of view between 1 and 179 degrees",
                ));
            }
            return Ok(ParsedCamera::Plain(Camera {
                pos,
                target,
                vfov: self.vfov as f32,
                focus: self.focus.unwrap_or(1.0),
                aperture: self.aperture,
                shift: self.shift,
            }));
        }

        let Some(want) = &self.want else {
            return Err(Error::new(
                Failure::Refused,
                "camera.no_answer",
                "camera has neither pos/target nor want",
                "give pos/target or eye_z/want",
            ));
        };
        let Some(eye_z) = self.eye_z else {
            return Err(Error::new(
                Failure::Refused,
                "camera.no_answer",
                "camera with want is missing eye_z",
                "add \"eye_z\": <metres> to the camera",
            ));
        };
        if !eye_z.is_finite() || !self.vfov.is_finite() || !self.round.is_finite() {
            return Err(Error::new(
                Failure::Refused,
                "camera.no_answer",
                "camera eye_z, vfov or round is not a finite number",
                "give finite numbers for eye_z, vfov and round",
            ));
        }
        if self.vfov <= 0.0 || self.vfov >= 180.0 {
            return Err(Error::new(
                Failure::Refused,
                "camera.no_answer",
                format!("vfov {} is outside (0, 180)", self.vfov),
                "give a vertical field of view between 1 and 179 degrees",
            ));
        }

        let mut horizon_y: Option<f64> = None;
        let mut subjects: Vec<(String, &serde_json::Value)> = Vec::new();
        let mut wish_names: Vec<String> = Vec::new();

        for (key, value) in want {
            if key == "horizon_y" {
                let Some(v) = value.as_f64().filter(|v| v.is_finite()) else {
                    return Err(Error::new(
                        Failure::Refused,
                        "camera.no_answer",
                        format!("horizon_y must be a finite number, got {value}"),
                        "write \"horizon_y\": 45",
                    ));
                };
                horizon_y = Some(v);
                wish_names.push("horizon_y".to_owned());
            } else {
                subjects.push((key.clone(), value));
                if let Some(map) = value.as_object() {
                    for prop in map.keys() {
                        wish_names.push(format!("{key}.{prop}"));
                    }
                } else {
                    wish_names.push(key.clone());
                }
            }
        }

        if subjects.is_empty() {
            return Err(Error::new(
                Failure::Refused,
                "camera.no_answer",
                "camera.want names no subject",
                "add one object or group to want, e.g. \"castle\": {\"height\": 32, \"x\": 40}",
            ));
        }

        if subjects.len() > 1 || wish_names.len() > 3 {
            return Err(Error::new(
                Failure::Refused,
                "camera.too_many",
                format!(
                    "camera.want has {} wishes ({}); at most three wishes on one subject are supported",
                    wish_names.len(),
                    wish_names.join(", ")
                ),
                "keep three wishes on one subject, or place one thing by screen",
            ));
        }

        let (sub_key, sub_val) = &subjects[0];
        let subject = Name::new(sub_key)?;
        let Some(sub_map) = sub_val.as_object() else {
            return Err(Error::new(
                Failure::Refused,
                "camera.no_answer",
                format!("want.{sub_key} must be an object with height and x"),
                format!("write \"{sub_key}\": {{\"height\": 32, \"x\": 40}}"),
            ));
        };

        let mut height: Option<f64> = None;
        let mut x: Option<f64> = None;
        for (prop, val) in sub_map {
            match prop.as_str() {
                "height" => {
                    let Some(v) = val.as_f64().filter(|v| v.is_finite()) else {
                        return Err(Error::new(
                            Failure::Refused,
                            "camera.no_answer",
                            format!("{sub_key}.height must be a finite number, got {val}"),
                            format!("write \"{sub_key}\": {{\"height\": 32, \"x\": 40}}"),
                        ));
                    };
                    height = Some(v);
                }
                "x" => {
                    let Some(v) = val.as_f64().filter(|v| v.is_finite()) else {
                        return Err(Error::new(
                            Failure::Refused,
                            "camera.no_answer",
                            format!("{sub_key}.x must be a finite number, got {val}"),
                            format!("write \"{sub_key}\": {{\"height\": 32, \"x\": 40}}"),
                        ));
                    };
                    x = Some(v);
                }
                other => {
                    return Err(Error::new(
                        Failure::Refused,
                        "camera.too_many",
                        format!(
                            "unsupported camera wish \"{sub_key}.{other}\" (wishes: {}); only height, x and horizon_y are solved",
                            wish_names.join(", ")
                        ),
                        "keep three wishes (height, x, horizon_y), or place one thing by screen",
                    ));
                }
            }
        }

        let Some(height) = height else {
            return Err(Error::new(
                Failure::Refused,
                "camera.no_answer",
                format!("want.{sub_key} is missing height"),
                format!("add \"height\" to want.{sub_key}, e.g. \"height\": 32"),
            ));
        };

        Ok(ParsedCamera::Intent(CameraIntent {
            eye_z,
            vfov: self.vfov,
            round: self.round,
            focus: self.focus,
            aperture: self.aperture,
            shift: self.shift,
            subject,
            height,
            x: x.unwrap_or(50.0),
            horizon_y: horizon_y.unwrap_or(45.0),
            horizon_explicit: horizon_y.is_some(),
            x_explicit: x.is_some(),
        }))
    }
}

/// One authored shot in the scene text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayoutShot {
    /// Stable shot name.
    pub name: Name,
    /// First moment of the shot.
    pub from: When,
    /// First moment after the shot.
    pub to: When,
    /// Open share of the frame's time (0..=1).
    #[serde(default)]
    pub shutter: f32,
    /// Curve shape through the camera keys (`"line"` legacy default, `"spline"` smooth curve).
    #[serde(default, skip_serializing_if = "rendom_scene::ShotPath::is_line")]
    pub path: rendom_scene::ShotPath,
    /// Static camera or timed list of camera keys.
    pub camera: ShotCamera,
    /// Optional scale overrides for displaying a model group at another scale in this shot.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub show: BTreeMap<Name, f32>,
}
