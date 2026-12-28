use super::edit::{Action as EditAction, CameraField};
use super::gizmo::Mode as EditMode;
use super::path::{KeyPart, vfov_from_mm};
use super::{COMMANDS, PlayClock, ShotSpan, resolve_moment, usage_error};
use rendom_core::{Error, Failure, FilmTime};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddrV4, TcpListener, TcpStream};
use std::time::{Duration, Instant};

pub(super) const DEFAULT_PORT: u16 = 47841;
const LIMIT: usize = 4096;
const TIMEOUT: Duration = Duration::from_secs(3);

fn usage(message: impl Into<String>) -> Error {
    usage_error(message, COMMANDS[0].usage)
}

fn unavailable(port: u16, error: impl std::fmt::Display) -> Error {
    Error::new(
        Failure::NotFound,
        "play.control",
        format!("play control on 127.0.0.1:{port} is unavailable: {error}"),
        "open rendom play or select its port with --port",
    )
}

fn address(port: u16) -> SocketAddrV4 {
    SocketAddrV4::new(Ipv4Addr::LOCALHOST, port)
}

#[derive(Clone, Copy)]
pub(super) enum CameraRequest {
    Film,
    Free,
    Pose(rendom_core::Camera, Duration),
}

#[derive(Default)]
pub(super) struct Request {
    at: Option<String>,
    paused: Option<bool>,
    loop_points: Option<String>,
    pub step: Option<i32>,
    pub once: Option<String>,
    pub quality: Option<String>,
    pub resolution: Option<[u32; 2]>,
    pub pixels: Option<bool>,
    pub visible: Option<String>,
    pub cache: Option<bool>,
    pub fullscreen: Option<bool>,
    pub view: Option<rendom_render::View>,
    pub camera: Option<CameraRequest>,
    pub focus: Option<Option<String>>,
    pub note: Option<Option<(String, Option<Duration>)>>,
    pub choose: Option<Option<String>>,
    pub path: Option<bool>,
    pub path_key: Option<Option<usize>>,
    pub key_part: Option<KeyPart>,
    pub path_curve: Option<bool>,
    pub edit: Option<EditAction>,
    pub object_edit: Option<ObjectEditRequest>,
    pub camera_key_edit: Option<CameraKeyEditRequest>,
    pub reclaim: Option<Option<String>>,
    pub dismiss_superseded: Option<Option<String>>,
    pub apply_legacy: bool,
    pub tool: Option<EditMode>,
    pub copy_camera: bool,
    pub picture: Option<(std::path::PathBuf, bool)>,
}

#[derive(Clone, Debug)]
pub(super) enum ObjectEditRequest {
    Drop,
    Duplicate(Option<String>),
    Hide,
    Unhide(String),
    UnhideAll,
    Delete,
}

#[derive(Clone, Debug)]
pub(super) struct CameraKeyEditRequest {
    pub key: Option<usize>,
    pub field: CameraKeyEditField,
}

#[derive(Clone, Debug)]
pub(super) enum CameraKeyEditField {
    Pos([f64; 3]),
    Target([f64; 3]),
    Vfov(f64),
    LensMm(f64),
    Corner(bool),
    Ease(rendom_scene::Ease),
}

fn edit_action(value: &Value) -> Result<EditAction, Error> {
    let number = |value: &Value| {
        value
            .as_f64()
            .filter(|n| n.is_finite())
            .ok_or_else(|| usage("edit values must be finite numbers"))
    };
    match value.as_str() {
        Some("undo") => return Ok(EditAction::Undo),
        Some("redo") => return Ok(EditAction::Redo),
        Some("save") => return Ok(EditAction::Save),
        _ => (),
    }
    let object = value
        .as_object()
        .filter(|obj| obj.len() == 1)
        .ok_or_else(|| usage("edit needs move, turn, size, undo, redo or save"))?;
    let (verb, data) = object.iter().next().expect("one edit");
    match verb.as_str() {
        "move" => {
            let Some([x, y, z]) = data.as_array().map(Vec::as_slice) else {
                return Err(usage("move needs [x,y,z] offsets in metres"));
            };
            Ok(EditAction::Move([number(x)?, number(y)?, number(z)?]))
        }
        "turn" => {
            if let Some(turn) = data.as_object() {
                let degrees = turn
                    .get("degrees")
                    .ok_or_else(|| usage("turn needs degrees"))?;
                let axis = match turn.get("axis") {
                    None => 2,
                    Some(axis) => match axis.as_str() {
                        Some("x" | "pitch") => 0,
                        Some("y" | "roll") => 1,
                        Some("z" | "yaw") => 2,
                        _ => return Err(usage("turn axis needs x, y, z, pitch, roll or yaw")),
                    },
                };
                Ok(EditAction::Turn {
                    degrees: number(degrees)?,
                    axis,
                })
            } else {
                Ok(EditAction::Turn {
                    degrees: number(data)?,
                    axis: 2,
                })
            }
        }
        "size" => {
            let (factor, axis) = if let Some(size) = data.as_object() {
                let factor = size
                    .get("factor")
                    .ok_or_else(|| usage("size needs a factor"))?;
                let axis = match size.get("axis") {
                    None => None,
                    Some(axis) => Some(match axis.as_str() {
                        Some("x") => 0,
                        Some("y") => 1,
                        Some("z") => 2,
                        _ => return Err(usage("size axis needs x, y or z")),
                    }),
                };
                (number(factor)?, axis)
            } else {
                (number(data)?, None)
            };
            if factor <= 0.0 {
                return Err(usage("size factor must be positive"));
            }
            Ok(EditAction::Size { factor, axis })
        }
        _ => Err(usage("unknown edit")),
    }
}

fn camera_key_edit(value: &Value) -> Result<CameraKeyEditRequest, Error> {
    let obj = value
        .as_object()
        .ok_or_else(|| usage("camera_key needs an object with pos, target, vfov or lens"))?;
    let key = obj
        .get("key")
        .map(|v| {
            v.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| usage("camera_key.key needs a non-negative integer"))
        })
        .transpose()?;
    let vec3 = |v: &Value, label: &str| -> Result<[f64; 3], Error> {
        let Some([x, y, z]) = v.as_array().map(Vec::as_slice) else {
            return Err(usage(format!("{label} needs [x, y, z]")));
        };
        let num = |a: &Value| {
            a.as_f64()
                .filter(|n| n.is_finite())
                .ok_or_else(|| usage(format!("{label} must contain finite numbers")))
        };
        Ok([num(x)?, num(y)?, num(z)?])
    };
    let field = if let Some(pos) = obj.get("pos") {
        CameraKeyEditField::Pos(vec3(pos, "pos")?)
    } else if let Some(target) = obj.get("target") {
        CameraKeyEditField::Target(vec3(target, "target")?)
    } else if let Some(vfov) = obj.get("vfov") {
        let deg = vfov
            .as_f64()
            .filter(|n| n.is_finite() && *n > 0.0 && *n < 180.0)
            .ok_or_else(|| usage("vfov must be between 1 and 179 degrees"))?;
        CameraKeyEditField::Vfov(deg)
    } else if let Some(lens) = obj.get("lens") {
        let mm = lens
            .as_f64()
            .filter(|n| n.is_finite() && (8.0..=400.0).contains(n))
            .ok_or_else(|| usage("lens must be between 8 and 400 mm"))?;
        CameraKeyEditField::LensMm(mm)
    } else if let Some(corner) = obj.get("corner") {
        let on = corner
            .as_bool()
            .ok_or_else(|| usage("corner needs true or false"))?;
        CameraKeyEditField::Corner(on)
    } else if let Some(ease) = obj.get("ease") {
        let parsed = match ease.as_str() {
            Some("line") => rendom_scene::Ease::Line,
            Some("smooth") => rendom_scene::Ease::Smooth,
            Some("in") => rendom_scene::Ease::In,
            Some("out" | "stop") => rendom_scene::Ease::Out,
            Some("hold") => rendom_scene::Ease::Hold,
            Some("spline") => rendom_scene::Ease::Spline,
            _ => return Err(usage("ease needs line, smooth, in, out, hold or spline")),
        };
        CameraKeyEditField::Ease(parsed)
    } else {
        return Err(usage(
            "camera_key needs pos, target, vfov, lens, corner or ease",
        ));
    };
    Ok(CameraKeyEditRequest { key, field })
}

pub(super) fn resolve_camera_key_edit(
    req: &CameraKeyEditRequest,
    shot: &str,
    slot: Option<usize>,
    aspect: f32,
) -> EditAction {
    let field = match req.field {
        CameraKeyEditField::Pos(p) => CameraField::Pos(p),
        CameraKeyEditField::Target(t) => CameraField::Target(t),
        CameraKeyEditField::Vfov(v) => CameraField::Vfov(v),
        CameraKeyEditField::LensMm(mm) => {
            CameraField::Vfov(f64::from(vfov_from_mm(mm as f32, aspect)))
        }
        CameraKeyEditField::Corner(c) => CameraField::Corner(c),
        CameraKeyEditField::Ease(e) => CameraField::Ease(e),
    };
    EditAction::CameraKey {
        shot: shot.to_owned(),
        index: slot,
        field,
    }
}

fn duration(value: &Value) -> Result<Duration, Error> {
    let seconds = value
        .as_f64()
        .filter(|s| s.is_finite() && (0.0..=3600.0).contains(s))
        .ok_or_else(|| usage("seconds must be between 0 and 3600"))?;
    Ok(Duration::from_secs_f64(seconds))
}

fn pose(value: &Value) -> Result<CameraRequest, Error> {
    match value.as_str() {
        Some("film") => return Ok(CameraRequest::Film),
        Some("free") => return Ok(CameraRequest::Free),
        Some(_) => {
            return Err(usage(
                "choose film, free, or a camera with pos, target and vfov",
            ));
        }
        _ => (),
    }
    let mut object = value
        .as_object()
        .cloned()
        .ok_or_else(|| usage("camera must be an object"))?;
    let time = object
        .remove("seconds")
        .as_ref()
        .map(duration)
        .transpose()?
        .unwrap_or_default();
    let lens: rendom_core::Camera = serde_json::from_value(Value::Object(object))
        .map_err(|error| usage(format!("invalid camera: {error}")))?;
    rendom_scene::check_view_camera(&lens)?;
    Ok(CameraRequest::Pose(lens, time))
}

fn resolution(raw: &str) -> Result<[u32; 2], Error> {
    let (a, b) = raw
        .split_once(['x', '×'])
        .ok_or_else(|| usage("resolution needs WIDTHxHEIGHT"))?;
    match (a.parse(), b.parse()) {
        (Ok(w), Ok(h))
            if [[960, 540], [1920, 1080], [3840, 2160], [1080, 1920]].contains(&[w, h]) =>
        {
            Ok([w, h])
        }
        _ => Err(usage("use 960x540, 1920x1080, 3840x2160 or 1080x1920")),
    }
}

impl Request {
    fn parse(bytes: &[u8]) -> Result<Self, Error> {
        let value: Value = serde_json::from_slice(bytes)
            .map_err(|error| usage(format!("invalid --tell object: {error}")))?;
        let object = value
            .as_object()
            .ok_or_else(|| usage("--tell needs a JSON object"))?;
        if object.contains_key("edit")
            && object
                .keys()
                .any(|key| !matches!(key.as_str(), "choose" | "path" | "path_key" | "edit"))
        {
            return Err(usage("send an edit with its selection in one request"));
        }
        let mut request = Self::default();
        for (name, value) in object {
            let text = || {
                value
                    .as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| usage(format!("{name} needs a string")))
            };
            let boolean = || {
                value
                    .as_bool()
                    .ok_or_else(|| usage(format!("{name} needs true or false")))
            };
            match name.as_str() {
                "at" => request.at = Some(text()?),
                "loop" => request.loop_points = Some(text()?),
                "paused" => request.paused = Some(boolean()?),
                "step" => {
                    request.step = Some(
                        value
                            .as_i64()
                            .and_then(|n| i32::try_from(n).ok())
                            .ok_or_else(|| usage("step needs an integer"))?,
                    )
                }
                "once" => request.once = Some(text()?),
                "quality" => {
                    let quality = text()?;
                    rendom_render::Quality::named(&quality)?;
                    request.quality = Some(quality);
                }
                "resolution" => request.resolution = Some(resolution(&text()?)?),
                "scale" => {
                    request.pixels = Some(match text()?.as_str() {
                        "fit" => false,
                        "1:1" => true,
                        _ => return Err(usage("scale needs fit or 1:1")),
                    })
                }
                "fullscreen" => request.fullscreen = Some(boolean()?),
                "visible" => request.visible = Some(text()?),
                "cache" => {
                    request.cache = Some(match text()?.as_str() {
                        "start" => true,
                        "stop" => false,
                        _ => return Err(usage("cache needs start or stop")),
                    })
                }
                "view" => request.view = Some(text()?.parse()?),
                "camera" => request.camera = Some(pose(value)?),
                "focus" => request.focus = Some((!value.is_null()).then(text).transpose()?),
                "note" => {
                    request.note = Some(if value.is_null() {
                        None
                    } else if let Some(line) = value.as_str() {
                        Some((line.to_owned(), None))
                    } else {
                        let line = value
                            .get("text")
                            .and_then(Value::as_str)
                            .ok_or_else(|| usage("note needs text"))?
                            .to_owned();
                        let time = value.get("seconds").map(duration).transpose()?;
                        Some((line, time))
                    })
                }
                "choose" => request.choose = Some((!value.is_null()).then(text).transpose()?),
                "path" => request.path = Some(boolean()?),
                "path_key" => {
                    request.path_key = Some(if value.is_null() {
                        None
                    } else {
                        Some(
                            value
                                .as_u64()
                                .and_then(|n| usize::try_from(n).ok())
                                .ok_or_else(|| usage("path_key needs a non-negative integer or null"))?,
                        )
                    })
                }
                "key_part" => {
                    request.key_part = Some(match text()?.as_str() {
                        "pos" => KeyPart::Pos,
                        "target" => KeyPart::Target,
                        _ => return Err(usage("key_part needs pos or target")),
                    })
                }
                "path_curve" => {
                    request.path_curve = Some(match text()?.as_str() {
                        "spline" => true,
                        "line" => false,
                        _ => return Err(usage("path_curve needs spline or line")),
                    })
                }
                "edit" => {
                    if let Some(word) = value.as_str() {
                        match word {
                            "drop" => request.object_edit = Some(ObjectEditRequest::Drop),
                            "duplicate" | "copy" => {
                                request.object_edit = Some(ObjectEditRequest::Duplicate(None));
                            }
                            "hide" => request.object_edit = Some(ObjectEditRequest::Hide),
                            "unhide_all" => {
                                request.object_edit = Some(ObjectEditRequest::UnhideAll);
                            }
                            "delete" => request.object_edit = Some(ObjectEditRequest::Delete),
                            _ => request.edit = Some(edit_action(value)?),
                        }
                    } else if let Some(obj) = value.as_object()
                        && let Some(ck) = obj.get("camera_key")
                        && obj.len() == 1
                    {
                        request.camera_key_edit = Some(camera_key_edit(ck)?);
                    } else if let Some(obj) = value.as_object()
                        && let Some(dup) = obj.get("duplicate").or_else(|| obj.get("copy"))
                        && obj.len() == 1
                    {
                        let custom = if dup.is_null() {
                            None
                        } else {
                            Some(
                                dup.as_str()
                                    .filter(|s| !s.is_empty())
                                    .ok_or_else(|| usage("duplicate needs a name or null"))?
                                    .to_owned(),
                            )
                        };
                        request.object_edit = Some(ObjectEditRequest::Duplicate(custom));
                    } else if let Some(obj) = value.as_object()
                        && let Some(unhide) = obj.get("unhide")
                        && obj.len() == 1
                    {
                        let name = unhide
                            .as_str()
                            .filter(|s| !s.is_empty())
                            .ok_or_else(|| usage("unhide needs an object name"))?
                            .to_owned();
                        request.object_edit = Some(ObjectEditRequest::Unhide(name));
                    } else {
                        request.edit = Some(edit_action(value)?);
                    }
                }
                "reclaim" => {
                    request.reclaim = Some(if value.is_null() || value.as_bool() == Some(true) {
                        None
                    } else if let Some(field) = value.as_str().filter(|s| !s.is_empty()) {
                        Some(field.to_owned())
                    } else {
                        return Err(usage("reclaim needs true, null, or a field name"));
                    });
                }
                "dismiss_superseded" => {
                    request.dismiss_superseded =
                        Some(if value.is_null() || value.as_bool() == Some(true) {
                            None
                        } else if let Some(field) = value.as_str().filter(|s| !s.is_empty()) {
                            Some(field.to_owned())
                        } else {
                            return Err(usage(
                                "dismiss_superseded needs true, null, or a field name",
                            ));
                        });
                }
                "apply_legacy" => {
                    request.apply_legacy = boolean()?;
                }
                "tool" => {
                    request.tool = Some(match text()?.as_str() {
                        "move" => EditMode::Move,
                        "rotate" => EditMode::Rotate,
                        "scale" => EditMode::Scale,
                        _ => return Err(usage("tool needs move, rotate or scale")),
                    })
                }
                "copy_camera" => request.copy_camera = boolean()?,
                "picture" => {
                    let path = value
                        .get("out")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| usage("picture needs out"))?;
                    let controls = value
                        .get("controls")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    request.picture = Some((path.into(), controls));
                }
                _ => return Err(usage(format!("unknown --tell field {name}"))),
            }
        }
        Ok(request)
    }

    pub fn apply(
        &self,
        clock: &mut PlayClock,
        span: &ShotSpan,
        time: &FilmTime,
        shown: u32,
        now: Instant,
    ) -> Result<bool, Error> {
        let seek = self
            .at
            .as_deref()
            .map(|at| resolve_moment(at, time))
            .transpose()?;
        let points = match self.loop_points.as_deref() {
            None => None,
            Some("clear") => Some((None, None)),
            Some(text) => {
                let (a, b) = text
                    .split_once("..")
                    .ok_or_else(|| usage("loop needs A..B or clear"))?;
                let first = resolve_moment(a, time)?;
                let last = resolve_moment(b, time)?;
                if first > last {
                    return Err(usage("loop start must be at or before its end"));
                }
                Some((
                    Some(span.playable(first, true)),
                    Some(span.playable(last, false)),
                ))
            }
        };
        if let Some((Some(first), Some(last))) = points
            && first > last
        {
            return Err(usage("loop must contain a playable frame"));
        }
        if let Some((first, last)) = points {
            clock.set_loop(first, last, now);
        }
        if let Some(frame) = seek {
            clock.seek(span.playable(frame, true), now);
        }
        if let Some(step) = self.step {
            let start = if seek.is_some() {
                clock.current_frame()
            } else {
                shown
            };
            let next = clock.step_from(start, step, now);
            clock.seek(span.playable(next, step >= 0), now);
        }
        if let Some(paused) = self.paused {
            clock.set_paused(paused, now);
        }
        Ok(seek.is_some() || self.paused.is_some() || points.is_some() || self.step.is_some())
    }
}

pub(super) fn range(text: &str, span: &ShotSpan, time: &FilmTime) -> Result<(u32, u32), Error> {
    let (a, b) = text
        .split_once("..")
        .ok_or_else(|| usage("range needs A..B"))?;
    let a = span.playable(resolve_moment(a, time)?, true);
    let b = span.playable(resolve_moment(b, time)?, false);
    if b < a {
        return Err(usage("range must contain a playable frame"));
    }
    Ok((a, b))
}

pub(super) fn plain(words: &[String]) -> Result<Value, Error> {
    let verb = words[0].as_str();
    let mut fields = serde_json::Map::new();
    let mut picture = serde_json::Map::new();
    let mut port = DEFAULT_PORT;
    let mut args = words[1..].iter().peekable();
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--json" => continue,
            "--apply-legacy" if verb == "show" => {
                fields.insert("apply_legacy".into(), Value::Bool(true));
                continue;
            }
            "--mine-again" | "--reclaim" if verb == "show" => {
                let target = if args.peek().is_some_and(|next| !next.starts_with("--")) {
                    Value::String(args.next().unwrap().clone())
                } else {
                    Value::Bool(true)
                };
                if fields.insert("reclaim".into(), target).is_some() {
                    return Err(usage("--mine-again was given twice"));
                }
                continue;
            }
            "--dismiss-superseded" if verb == "show" => {
                let target = if args.peek().is_some_and(|next| !next.starts_with("--")) {
                    Value::String(args.next().unwrap().clone())
                } else {
                    Value::Bool(true)
                };
                fields.insert("dismiss_superseded".into(), target);
                continue;
            }
            "--drop" | "--hide" | "--unhide-all" | "--delete" | "--duplicate" | "--copy"
                if verb == "show" =>
            {
                let action = match flag.as_str() {
                    "--drop" => "drop",
                    "--hide" => "hide",
                    "--unhide-all" => "unhide_all",
                    "--delete" => "delete",
                    "--duplicate" | "--copy" => "duplicate",
                    _ => unreachable!(),
                };
                if fields
                    .insert("edit".into(), Value::String(action.into()))
                    .is_some()
                {
                    return Err(usage("choose one edit action"));
                }
                continue;
            }
            "--paused" | "--play" if verb == "show" => {
                if fields
                    .insert("paused".into(), Value::Bool(flag == "--paused"))
                    .is_some()
                {
                    return Err(usage("choose --paused or --play once"));
                }
                continue;
            }
            "--with-controls" if verb == "picture" => {
                picture.insert("controls".into(), Value::Bool(true));
                continue;
            }
            _ => (),
        }
        if verb == "show" && matches!(flag.as_str(), "--undo" | "--redo" | "--save") {
            if fields.insert("edit".into(), json!(&flag[2..])).is_some() {
                return Err(usage("choose one edit action"));
            }
            continue;
        }
        let value = args
            .next()
            .filter(|s| !s.starts_with("--"))
            .ok_or_else(|| usage(format!("{flag} needs a value")))?;
        if flag == "--port" {
            port = value
                .parse::<u16>()
                .ok()
                .filter(|p| *p > 0)
                .ok_or_else(|| usage("invalid port"))?;
            continue;
        }
        if verb == "picture" && flag == "--out" {
            picture.insert("out".into(), Value::String(value.clone()));
            continue;
        }
        if verb != "show" {
            return Err(usage(format!("unknown flag {flag}")));
        }
        let name = flag
            .strip_prefix("--")
            .ok_or_else(|| usage("expected a flag"))?;
        let data = match name {
            "step" => json!(
                value
                    .parse::<i32>()
                    .map_err(|_| usage("step needs an integer"))?
            ),
            "fullscreen" => json!(
                value
                    .parse::<bool>()
                    .map_err(|_| usage("fullscreen needs true or false"))?
            ),
            "path" => json!(match value.as_str() {
                "on" | "true" => true,
                "off" | "false" => false,
                _ => return Err(usage("path needs on or off")),
            }),
            "path-key" => {
                let v = if value == "none" {
                    Value::Null
                } else {
                    json!(
                        value
                            .parse::<usize>()
                            .map_err(|_| usage("path-key needs a key index or none"))?
                    )
                };
                if fields.insert("path_key".into(), v).is_some() {
                    return Err(usage("--path-key was given twice"));
                }
                continue;
            }
            "key-part" => {
                if fields
                    .insert("key_part".into(), Value::String(value.clone()))
                    .is_some()
                {
                    return Err(usage("--key-part was given twice"));
                }
                continue;
            }
            "lens" | "vfov" => {
                let n = value
                    .parse::<f64>()
                    .ok()
                    .filter(|n| n.is_finite() && *n > 0.0)
                    .ok_or_else(|| usage(format!("{name} needs a positive number")))?;
                let payload = if name == "lens" {
                    json!({"camera_key": {"lens": n}})
                } else {
                    json!({"camera_key": {"vfov": n}})
                };
                if fields.insert("edit".into(), payload).is_some() {
                    return Err(usage("choose one edit action"));
                }
                continue;
            }
            "corner" => {
                let on = match value.as_str() {
                    "on" | "true" => true,
                    "off" | "false" => false,
                    _ => return Err(usage("corner needs on or off")),
                };
                if fields
                    .insert("edit".into(), json!({"camera_key": {"corner": on}}))
                    .is_some()
                {
                    return Err(usage("choose one edit action"));
                }
                continue;
            }
            "ease" => {
                if fields
                    .insert("edit".into(), json!({"camera_key": {"ease": value}}))
                    .is_some()
                {
                    return Err(usage("choose one edit action"));
                }
                continue;
            }
            "path-curve" => {
                if fields
                    .insert("path_curve".into(), Value::String(value.clone()))
                    .is_some()
                {
                    return Err(usage("--path-curve was given twice"));
                }
                continue;
            }
            "unhide" => {
                if fields
                    .insert("edit".into(), json!({"unhide": value}))
                    .is_some()
                {
                    return Err(usage("choose one edit action"));
                }
                continue;
            }
            "copy-as" | "duplicate-as" => {
                if fields
                    .insert("edit".into(), json!({"duplicate": value}))
                    .is_some()
                {
                    return Err(usage("choose one edit action"));
                }
                continue;
            }
            "move" | "turn" | "size" => {
                let data: Value = if name == "move" {
                    let numbers = value
                        .split(',')
                        .map(str::parse::<f64>)
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|_| usage("move needs X,Y,Z"))?;
                    json!(numbers)
                } else if name == "turn" && value.contains(':') {
                    let (degrees, axis) = value.split_once(':').expect("axis separator");
                    let degrees = degrees
                        .parse::<f64>()
                        .map_err(|_| usage("turn needs DEG[:x|y|z|pitch|roll|yaw]"))?;
                    json!({"degrees": degrees, "axis": axis})
                } else if name == "size" && value.contains(':') {
                    let (factor, axis) = value.split_once(':').expect("axis separator");
                    let factor = factor
                        .parse::<f64>()
                        .map_err(|_| usage("size needs FACTOR[:AXIS]"))?;
                    json!({"factor": factor, "axis": axis})
                } else {
                    json!(
                        value
                            .parse::<f64>()
                            .map_err(|_| usage("edit needs a number"))?
                    )
                };
                if fields
                    .insert("edit".into(), json!({ (name): data }))
                    .is_some()
                {
                    return Err(usage("choose one edit action"));
                }
                continue;
            }
            "choose" if value == "none" => Value::Null,
            "camera" if value.starts_with('{') => {
                serde_json::from_str(value).map_err(|error| usage(error.to_string()))?
            }
            "at" | "loop" | "once" | "quality" | "resolution" | "scale" | "view" | "camera"
            | "focus" | "note" | "visible" | "cache" | "choose" | "tool" => {
                Value::String(value.clone())
            }
            _ => return Err(usage(format!("unknown flag {flag}"))),
        };
        if fields.insert(name.into(), data).is_some() {
            return Err(usage(format!("{flag} was given twice")));
        }
    }
    if verb == "picture" {
        fields.insert("picture".into(), Value::Object(picture));
    }
    tell(port, &Value::Object(fields).to_string())
}

pub(super) fn tell(port: u16, raw: &str) -> Result<Value, Error> {
    if raw.len() >= LIMIT {
        return Err(usage("--tell takes at most 4095 bytes"));
    }
    let request = Request::parse(raw.as_bytes())?;
    // Send compact JSON so pretty-printed shell arguments are a single wire line.
    let payload: Value = serde_json::from_str(raw).map_err(|error| usage(error.to_string()))?;
    let connect = || -> std::io::Result<String> {
        let mut stream = TcpStream::connect_timeout(&address(port).into(), TIMEOUT)?;
        let budget = if payload.as_object().is_some_and(|fields| fields.is_empty()) {
            TIMEOUT
        } else {
            let flight = match request.camera {
                Some(CameraRequest::Pose(_, duration)) => duration,
                _ => Duration::ZERO,
            };
            flight + Duration::from_secs(30)
        };
        stream.set_read_timeout(Some(budget))?;
        stream.set_write_timeout(Some(TIMEOUT))?;
        writeln!(stream, "{payload}")?;
        let mut answer = String::new();
        BufReader::new(stream)
            .take(LIMIT as u64)
            .read_line(&mut answer)?;
        Ok(answer)
    };
    let answer = connect().map_err(|error| unavailable(port, error))?;
    let value: Value = serde_json::from_str(&answer).map_err(|error| unavailable(port, error))?;
    if let Some(error) = value.get("error") {
        return Err(usage(
            error.as_str().unwrap_or("the window refused the request"),
        ));
    }
    Ok(value)
}

pub(super) struct Server {
    listener: TcpListener,
    client: Option<Client>,
}

struct Client {
    socket: TcpStream,
    input: Vec<u8>,
    deadline: Instant,
}

impl Server {
    pub fn bind(port: u16) -> Result<Self, Error> {
        let listener =
            TcpListener::bind(address(port)).map_err(|error| unavailable(port, error))?;
        listener
            .set_nonblocking(true)
            .map_err(|error| unavailable(port, error))?;
        Ok(Self {
            listener,
            client: None,
        })
    }

    pub fn poll(&mut self, now: Instant) -> Option<(TcpStream, Result<Request, Error>)> {
        if self
            .client
            .as_ref()
            .is_some_and(|client| client.deadline <= now)
        {
            self.client = None;
        }
        if self.client.is_none() {
            let (socket, _) = self.listener.accept().ok()?;
            socket.set_nonblocking(true).ok()?;
            self.client = Some(Client {
                socket,
                input: Vec::new(),
                deadline: now + TIMEOUT,
            });
        }
        let client = self.client.as_mut()?;
        let mut read = [0; LIMIT];
        match client.socket.read(&mut read[..LIMIT - client.input.len()]) {
            Ok(0) => {
                self.client = None;
                return None;
            }
            Ok(n) => client.input.extend_from_slice(&read[..n]),
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => return None,
            Err(_) => {
                self.client = None;
                return None;
            }
        }
        let end = client.input.iter().position(|byte| *byte == b'\n');
        if end.is_none() && client.input.len() < LIMIT {
            return None;
        }
        let client = self.client.take()?;
        let request = end.map_or_else(
            || Err(usage("control request exceeds the line limit")),
            |end| Request::parse(&client.input[..end]),
        );
        Some((client.socket, request))
    }
}

pub(super) fn reply(mut socket: TcpStream, result: Result<Value, Error>) {
    let line = result.unwrap_or_else(|error| json!({"error": error.message}));
    let _ = writeln!(socket, "{line}");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::play::Cut;
    use rendom_core::{FrameRate, Strikes, Tick};

    #[test]
    fn tell_applies_a_complete_request_or_leaves_state_alone() {
        let now = Instant::now();
        let mut clock = PlayClock::new(0, 100, 24.0, true, None, now);
        let span = ShotSpan {
            name: "cut".into(),
            start_frame: 0,
            end_frame: 100,
            fps: 24.0,
            strikes: vec![],
            cuts: vec![Cut {
                name: "cut".into(),
                first: 0,
                end: 100,
            }],
        };
        let time = FilmTime {
            rate: FrameRate::new(24, 1).unwrap(),
            end: Tick(200_000),
            strikes: Strikes::default(),
        };
        let request = Request::parse(br#"{"at":"1.5s","paused":true,"loop":"24f..48f"}"#).unwrap();
        assert!(request.apply(&mut clock, &span, &time, 0, now).unwrap());
        assert_eq!(
            (clock.current_frame(), clock.is_paused(), clock.range()),
            (36, true, (24, 48))
        );
        let reversed = Request::parse(br#"{"at":"2f","paused":false,"loop":"48f..24f"}"#).unwrap();
        assert!(reversed.apply(&mut clock, &span, &time, 36, now).is_err());
        assert_eq!(
            (clock.current_frame(), clock.is_paused(), clock.range()),
            (36, true, (24, 48))
        );
        assert!(Request::parse(br#"{"position":12}"#).is_err());
    }

    #[test]
    fn tell_parses_choose_tool_and_pose_edits() {
        let moved = Request::parse(br#"{"choose":"box","edit":{"move":[0.5,0.0,-0.2]}}"#).unwrap();
        assert_eq!(moved.choose, Some(Some("box".into())));
        assert!(matches!(moved.edit, Some(EditAction::Move([0.5, 0.0, -0.2]))));

        let sized = Request::parse(br#"{"edit":{"size":{"factor":1.5,"axis":"z"}}}"#).unwrap();
        assert!(matches!(
            sized.edit,
            Some(EditAction::Size { factor: 1.5, axis: Some(2) })
        ));

        let yaw_turn = Request::parse(br#"{"edit":{"turn":45}}"#).unwrap();
        assert!(matches!(
            yaw_turn.edit,
            Some(EditAction::Turn { degrees: 45.0, axis: 2 })
        ));

        let pitch_turn =
            Request::parse(br#"{"edit":{"turn":{"degrees":30,"axis":"x"}}}"#).unwrap();
        assert!(matches!(
            pitch_turn.edit,
            Some(EditAction::Turn { degrees: 30.0, axis: 0 })
        ));

        let roll_turn =
            Request::parse(br#"{"edit":{"turn":{"degrees":-15,"axis":"roll"}}}"#).unwrap();
        assert!(matches!(
            roll_turn.edit,
            Some(EditAction::Turn { degrees: -15.0, axis: 1 })
        ));

        let tool = Request::parse(br#"{"choose":null,"tool":"rotate"}"#).unwrap();
        assert_eq!(tool.choose, Some(None));
        assert!(matches!(tool.tool, Some(EditMode::Rotate)));

        assert!(Request::parse(br#"{"edit":{"size":0}}"#).is_err());
        assert!(Request::parse(br#"{"edit":"save","at":"0f"}"#).is_err());
    }
}
