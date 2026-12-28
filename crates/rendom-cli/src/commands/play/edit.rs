use crate::commands::words::of_store;
use rendom_core::{Error, Failure};
use rendom_scene::Ease;
use rendom_store::{SceneOp, SceneStore};
use serde_json::{Value, json};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub(super) type Commands = Arc<Vec<String>>;

#[derive(Clone, Debug)]
pub(super) enum CameraField {
    Pos([f64; 3]),
    Target([f64; 3]),
    Vfov(f64),
    Corner(bool),
    Ease(Ease),
}

#[derive(Clone, Debug)]
pub(super) enum Action {
    Move([f64; 3]),
    Turn { degrees: f64, axis: usize },
    Size { factor: f64, axis: Option<usize> },
    CameraKey {
        shot: String,
        index: Option<usize>,
        field: CameraField,
    },
    ShotPath {
        shot: String,
        spline: bool,
    },
    Undo,
    Redo,
    Save,
}

impl Action {
    pub fn command(&self, name: Option<&str>) -> Option<String> {
        let quoted = |name| Value::String(name).to_string();
        match self {
            Self::Move([x, y, z]) => {
                Some(format!("move {} --by {x} {y} {z}", quoted(name?.into())))
            }
            Self::Turn { degrees, axis } => {
                let field = ["pitch", "roll", "yaw"][(*axis).min(2)];
                Some(format!("set {} {degrees}", quoted(format!("{}.{field}", name?))))
            }
            Self::Size { factor, axis } => {
                let one = format!("scale {} {factor}", quoted(name?.into()));
                Some(axis.map_or_else(
                    || one.clone(),
                    |index| format!("{one} --axis {}", ["x", "y", "z"][index]),
                ))
            }
            Self::CameraKey { shot, index, field } => {
                let prefix = match index {
                    Some(i) => format!("{shot}.camera.{i}"),
                    None => format!("{shot}.camera"),
                };
                match field {
                    CameraField::Pos([x, y, z]) => Some(format!(
                        "set {} [{x}, {y}, {z}]",
                        quoted(format!("{prefix}.pos"))
                    )),
                    CameraField::Target([x, y, z]) => Some(format!(
                        "set {} [{x}, {y}, {z}]",
                        quoted(format!("{prefix}.target"))
                    )),
                    CameraField::Vfov(vfov) => {
                        Some(format!("set {} {vfov}", quoted(format!("{prefix}.vfov"))))
                    }
                    CameraField::Corner(corner) => Some(format!(
                        "set {} {}",
                        quoted(format!("{prefix}.corner")),
                        if *corner { "true" } else { "false" }
                    )),
                    CameraField::Ease(ease) => Some(format!(
                        "set {} {}",
                        quoted(format!("{prefix}.ease")),
                        quoted(ease_name(*ease).into())
                    )),
                }
            }
            Self::ShotPath { shot, spline } => Some(format!(
                "set {} {}",
                quoted(format!("{shot}.path")),
                quoted(if *spline { "spline" } else { "line" }.into())
            )),
            Self::Undo | Self::Redo | Self::Save => None,
        }
    }
}

pub(super) fn ease_name(ease: Ease) -> &'static str {
    match ease {
        Ease::Line => "line",
        Ease::Hold => "hold",
        Ease::Smooth => "smooth",
        Ease::In => "in",
        Ease::Out => "out",
        Ease::Spline => "spline",
    }
}

/// Each committed drag is one undo item. The persisted revision is independent of undo and redo.
#[derive(Clone, Default)]
pub(super) struct History {
    pub current: Commands,
    persisted: Commands,
    undo: Vec<Commands>,
    redo: Vec<Commands>,
}

impl History {
    pub fn new(current: Commands) -> Self {
        Self {
            persisted: current.clone(),
            current,
            ..Self::default()
        }
    }

    pub fn dirty(&self) -> bool {
        self.current != self.persisted
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub fn apply(&mut self, name: Option<&str>, action: &Action) -> Result<bool, Error> {
        match action {
            Action::Undo => {
                let Some(previous) = self.undo.pop() else {
                    return Ok(false);
                };
                self.redo
                    .push(std::mem::replace(&mut self.current, previous));
            }
            Action::Redo => {
                let Some(next) = self.redo.pop() else {
                    return Ok(false);
                };
                self.undo.push(std::mem::replace(&mut self.current, next));
            }
            Action::Save => return Ok(false),
            action => {
                let command = action
                    .command(name)
                    .ok_or_else(|| refused("Choose a thing first"))?;
                self.undo.push(self.current.clone());
                Arc::make_mut(&mut self.current).push(command);
                self.redo.clear();
            }
        }
        Ok(true)
    }

    pub fn save(&mut self, scene: &Path) -> Result<PathBuf, Error> {
        let path = sidecar_path(scene);
        let mut contents = serde_json::to_vec_pretty(&json!({
            "schema": "rendom.edits/1",
            "commands": &*self.current,
        }))
        .map_err(|error| bad_sidecar(&path, error))?;
        contents.push(b'\n');
        rendom_store::atomic_write(&path, &contents).map_err(of_store)?;
        self.persisted = self.current.clone();
        Ok(path)
    }
}

pub(super) fn refused(message: impl Into<String>) -> Error {
    Error::new(
        Failure::Refused,
        "play.edit",
        message,
        "Choose an editable scene object by name.",
    )
}

fn bad_sidecar(path: &Path, error: impl std::fmt::Display) -> Error {
    Error::new(
        Failure::Refused,
        "play.edits",
        format!("{} · {error}", crate::commands::shown(path)),
        "Check the edits file and save it again.",
    )
}

fn sidecar_path(scene: &Path) -> PathBuf {
    let stem = scene.file_stem().unwrap_or_default().to_string_lossy();
    let name = stem.strip_suffix(".scene").unwrap_or(&stem);
    scene.with_file_name(format!("{name}.edits.json"))
}

pub(super) fn open(scene: &Path) -> Result<Commands, Error> {
    let path = sidecar_path(scene);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(Commands::default()),
        Err(error) => return Err(bad_sidecar(&path, error)),
    };
    let commands =
        rendom_store::sidecar_commands(text.trim_start_matches('\u{feff}')).map_err(of_store)?;
    commands
        .map(Arc::new)
        .ok_or_else(|| bad_sidecar(&path, "Expected rendom.edits/1"))
}

pub(super) fn overlay(path: &Path, commands: &[String]) -> Result<(Value, Vec<String>), Error> {
    let text = std::fs::read_to_string(path).map_err(|error| bad_sidecar(path, error))?;
    let source: Value = serde_json::from_str(text.trim_start_matches('\u{feff}'))
        .map_err(|error| bad_sidecar(path, error))?;
    let names = rendom_store::known_names(&source);
    let mut ops = Vec::new();
    let mut missing = Vec::new();
    for command in rendom_store::parse_batch_text(&commands.join("\n")).map_err(of_store)? {
        let (name, is_shot) = match &command.op {
            SceneOp::Move { name, .. } | SceneOp::Scale { name, .. } => (name.as_str(), false),
            SceneOp::Set { path, value } => {
                if let Some(shot_name) = camera_key_shot(path, value) {
                    (shot_name, true)
                } else if value.as_f64().is_some_and(f64::is_finite) {
                    let obj_name = path
                        .strip_suffix(".yaw")
                        .or_else(|| path.strip_suffix(".pitch"))
                        .or_else(|| path.strip_suffix(".roll"))
                        .ok_or_else(|| {
                            refused("An edits file may only set object angles or camera keys")
                        })?;
                    (obj_name, false)
                } else {
                    return Err(refused(
                        "An edits file may only set object angles or camera keys",
                    ));
                }
            }
            _ => {
                return Err(refused(
                    "Expected move, scale, turn angles, or camera keys in the edits file",
                ));
            }
        };
        if !names.iter().any(|entry| entry == name) {
            if !missing.iter().any(|entry| entry == name) {
                missing.push(name.to_owned());
            }
            continue;
        }
        if !is_shot {
            rendom_parts::guard(&source, name)?;
        }
        ops.push(command.op);
    }
    let scene = SceneStore::open(path)
        .preview_transforms(&source, &ops)
        .map_err(of_store)?;
    Ok((scene, missing))
}

fn finite_vec3(value: &Value) -> bool {
    value.as_array().is_some_and(|arr| {
        arr.len() == 3
            && arr
                .iter()
                .all(|item| item.as_f64().is_some_and(f64::is_finite))
    })
}

fn camera_key_shot<'a>(path: &'a str, value: &Value) -> Option<&'a str> {
    let segs: Vec<&str> = path.split('.').collect();
    if let [shot, "path"] = segs.as_slice() {
        let ok = matches!(value.as_str(), Some("line" | "spline"));
        return ok.then_some(*shot);
    }
    let (shot, field) = match segs.as_slice() {
        [shot, "camera", field] => (*shot, *field),
        [shot, "camera", idx, field] if idx.parse::<usize>().is_ok() => (*shot, *field),
        _ => return None,
    };
    let ok = match field {
        "pos" | "target" => finite_vec3(value),
        "vfov" => value
            .as_f64()
            .is_some_and(|v| v.is_finite() && v > 0.0 && v < 180.0),
        "corner" => value.is_boolean(),
        "ease" => matches!(
            value.as_str(),
            Some("line" | "hold" | "smooth" | "in" | "out" | "stop" | "spline")
        ),
        _ => false,
    };
    ok.then_some(shot)
}

/// Checks whether `shot_name`'s camera in the raw scene JSON is directly editable (array of keys or
/// explicit static camera) and returns `Some(key_index)` for keyed arrays or `None` for static object.
pub(super) fn shot_camera_slot(
    scene_path: &Path,
    shot_name: &str,
    key_index: usize,
) -> Result<Option<usize>, Error> {
    let text =
        std::fs::read_to_string(scene_path).map_err(|error| bad_sidecar(scene_path, error))?;
    let source: Value = serde_json::from_str(text.trim_start_matches('\u{feff}'))
        .map_err(|error| bad_sidecar(scene_path, error))?;
    let shot = source
        .get("shots")
        .and_then(Value::as_array)
        .and_then(|shots| {
            shots
                .iter()
                .find(|s| s.get("name").and_then(Value::as_str) == Some(shot_name))
        })
        .ok_or_else(|| refused(format!("No shot named {shot_name}")))?;
    match shot.get("camera") {
        Some(Value::Array(keys)) => {
            if key_index >= keys.len() {
                return Err(refused(format!(
                    "Shot {shot_name} has no camera key {key_index}"
                )));
            }
            if keys[key_index].get("want").is_some() {
                return Err(refused(
                    "This camera key is solved from want; author pos and target to edit it",
                ));
            }
            Ok(Some(key_index))
        }
        Some(Value::Object(obj)) => {
            if obj.contains_key("want") {
                return Err(refused(
                    "This shot camera is solved from want; author camera keys to edit its path",
                ));
            }
            if key_index != 0 {
                return Err(refused(format!(
                    "Shot {shot_name} has only one camera key"
                )));
            }
            Ok(None)
        }
        _ => Err(refused(format!(
            "Shot {shot_name} has no editable camera keys"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn history_tracks_undo_redo_and_dirty_round_trip() {
        let mut history = History::default();
        assert!(!history.dirty());
        assert!(!history.can_undo());
        assert!(history.apply(None, &Action::Move([1.0, 0.0, 0.0])).is_err());

        assert!(
            history
                .apply(Some("box"), &Action::Move([0.5, 0.0, 0.0]))
                .unwrap()
        );
        assert!(history.dirty());
        assert!(history.can_undo());
        assert_eq!(history.current.as_slice(), &["move \"box\" --by 0.5 0 0"]);

        assert!(
            history
                .apply(Some("box"), &Action::Turn { degrees: 30.0, axis: 2 })
                .unwrap()
        );
        assert_eq!(history.current.len(), 2);
        assert_eq!(history.current[1], "set \"box.yaw\" 30");

        assert!(
            history
                .apply(Some("box"), &Action::Turn { degrees: 20.0, axis: 0 })
                .unwrap()
        );
        assert_eq!(history.current[2], "set \"box.pitch\" 20");
        assert!(history.apply(None, &Action::Undo).unwrap());

        assert!(history.apply(None, &Action::Undo).unwrap());
        assert_eq!(history.current.len(), 1);
        assert!(history.dirty());

        assert!(history.apply(None, &Action::Undo).unwrap());
        assert!(history.current.is_empty());
        assert!(!history.dirty());
        assert!(!history.can_undo());

        assert!(history.apply(None, &Action::Redo).unwrap());
        assert_eq!(history.current.len(), 1);
        assert!(history.dirty());
    }

    #[test]
    fn sidecar_save_open_and_overlay_report_missing_names() {
        let dir = std::env::temp_dir().join(format!(
            "rendom-play-edit-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let scene_path = dir.join("test.scene.json");
        let scene = json!({
            "schema": "rendom.scene/1",
            "name": "edit_test",
            "frame": [16, 9],
            "seed": 1,
            "objects": [
                {"name": "box", "class": "block", "size": [1, 1, 1], "at": [0, 0, 0.5], "look": "paint"}
            ],
            "looks": {
                "paint": {"kind": "material.plain", "values": {"colour": [0.5, 0.5, 0.5]}}
            },
            "shots": [{"name": "main", "from": 0, "to": 1, "camera": [{"at": 0, "pos": [0, -5, 1], "target": [0, 0, 0.5], "vfov": 40}]}]
        });
        std::fs::write(&scene_path, serde_json::to_vec_pretty(&scene).unwrap()).unwrap();

        let mut history = History::default();
        history
            .apply(Some("box"), &Action::Move([1.25, 0.0, 0.0]))
            .unwrap();
        history
            .apply(Some("box"), &Action::Size { factor: 2.0, axis: Some(2) })
            .unwrap();
        history
            .apply(Some("box"), &Action::Turn { degrees: 25.0, axis: 0 })
            .unwrap();
        history
            .apply(Some("box"), &Action::Turn { degrees: -15.0, axis: 1 })
            .unwrap();
        history
            .apply(Some("gone"), &Action::Move([0.5, 0.0, 0.0]))
            .unwrap();
        history
            .apply(
                None,
                &Action::CameraKey {
                    shot: "main".into(),
                    index: Some(0),
                    field: CameraField::Pos([1.0, -4.5, 1.25]),
                },
            )
            .unwrap();
        history
            .apply(
                None,
                &Action::CameraKey {
                    shot: "main".into(),
                    index: Some(0),
                    field: CameraField::Vfov(35.0),
                },
            )
            .unwrap();
        let saved = history.save(&scene_path).unwrap();
        assert!(saved.ends_with("test.edits.json"));
        assert!(!history.dirty());

        let reopened = open(&scene_path).unwrap();
        assert_eq!(reopened, history.current);

        let (updated, missing) = overlay(&scene_path, &reopened).unwrap();
        assert_eq!(missing, vec!["gone".to_owned()]);
        let box_obj = &updated["objects"][0];
        assert_eq!(box_obj["at"][0].as_f64().unwrap(), 1.25);
        assert_eq!(box_obj["size"][2].as_f64().unwrap(), 2.0);
        assert_eq!(box_obj["pitch"].as_f64().unwrap(), 25.0);
        assert_eq!(box_obj["roll"].as_f64().unwrap(), -15.0);
        assert_eq!(updated["shots"][0]["camera"][0]["pos"][0].as_f64().unwrap(), 1.0);
        assert_eq!(updated["shots"][0]["camera"][0]["vfov"].as_f64().unwrap(), 35.0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
