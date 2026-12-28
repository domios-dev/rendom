use crate::commands::words::of_store;
use rendom_core::{Error, Failure, Strikes, Tick, When};
use rendom_scene::{Ease, Object, ObjectKey, ObjectPose};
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
    Hide { name: String, hidden: bool },
    UnhideAll(Vec<String>),
    Delete(String),
    Duplicate {
        source: String,
        new_name: String,
        offset: Option<[f64; 3]>,
    },
    ObjectKeys {
        name: String,
        keys: Vec<ObjectKey>,
    },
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
    pub fn commands(&self, name: Option<&str>) -> Option<Vec<String>> {
        let quoted = |name| Value::String(name).to_string();
        match self {
            Self::Move([x, y, z]) => {
                Some(vec![format!("move {} --by {x} {y} {z}", quoted(name?.into()))])
            }
            Self::Turn { degrees, axis } => {
                let field = ["pitch", "roll", "yaw"][(*axis).min(2)];
                Some(vec![format!("set {} {degrees}", quoted(format!("{}.{field}", name?)))])
            }
            Self::Size { factor, axis } => {
                let one = format!("scale {} {factor}", quoted(name?.into()));
                Some(vec![axis.map_or_else(
                    || one.clone(),
                    |index| format!("{one} --axis {}", ["x", "y", "z"][index]),
                )])
            }
            Self::Hide { name, hidden } => Some(vec![format!(
                "set {} {}",
                quoted(format!("{name}.hidden")),
                if *hidden { "true" } else { "false" }
            )]),
            Self::UnhideAll(names) => {
                if names.is_empty() {
                    None
                } else {
                    Some(
                        names
                            .iter()
                            .map(|n| format!("set {} false", quoted(format!("{n}.hidden"))))
                            .collect(),
                    )
                }
            }
            Self::Delete(name) => Some(vec![format!("rm {}", quoted(name.clone()))]),
            Self::Duplicate {
                source,
                new_name,
                offset,
            } => {
                let mut out = vec![format!(
                    "copy {} {}",
                    quoted(source.clone()),
                    quoted(new_name.clone())
                )];
                if let Some([dx, dy, dz]) = offset
                    && (dx.abs() > 1e-9 || dy.abs() > 1e-9 || dz.abs() > 1e-9)
                {
                    out.push(format!("move {} --by {dx} {dy} {dz}", quoted(new_name.clone())));
                }
                Some(out)
            }
            Self::ObjectKeys { name, keys } => {
                let value = serde_json::to_string(keys).ok()?;
                Some(vec![format!(
                    "set {} {value}",
                    quoted(format!("{name}.keys"))
                )])
            }
            Self::CameraKey { shot, index, field } => {
                let prefix = match index {
                    Some(i) => format!("{shot}.camera.{i}"),
                    None => format!("{shot}.camera"),
                };
                match field {
                    CameraField::Pos([x, y, z]) => Some(vec![format!(
                        "set {} [{x}, {y}, {z}]",
                        quoted(format!("{prefix}.pos"))
                    )]),
                    CameraField::Target([x, y, z]) => Some(vec![format!(
                        "set {} [{x}, {y}, {z}]",
                        quoted(format!("{prefix}.target"))
                    )]),
                    CameraField::Vfov(vfov) => {
                        Some(vec![format!("set {} {vfov}", quoted(format!("{prefix}.vfov")))])
                    }
                    CameraField::Corner(corner) => Some(vec![format!(
                        "set {} {}",
                        quoted(format!("{prefix}.corner")),
                        if *corner { "true" } else { "false" }
                    )]),
                    CameraField::Ease(ease) => Some(vec![format!(
                        "set {} {}",
                        quoted(format!("{prefix}.ease")),
                        quoted(ease_name(*ease).into())
                    )]),
                }
            }
            Self::ShotPath { shot, spline } => Some(vec![format!(
                "set {} {}",
                quoted(format!("{shot}.path")),
                quoted(if *spline { "spline" } else { "line" }.into())
            )]),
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
                let commands = action
                    .commands(name)
                    .ok_or_else(|| refused("Choose a thing first"))?;
                self.undo.push(self.current.clone());
                Arc::make_mut(&mut self.current).extend(commands);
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
    let original_names = rendom_store::known_names(&source);
    let mut names = original_names.clone();
    let mut ops = Vec::new();
    let mut missing = Vec::new();
    for command in rendom_store::parse_batch_text(&commands.join("\n")).map_err(of_store)? {
        let (name, is_shot, created, removed) = match &command.op {
            SceneOp::Move { name, .. } | SceneOp::Scale { name, .. } => {
                (name.as_str(), false, None, None)
            }
            SceneOp::Rm { name } => (name.as_str(), false, None, Some(name.as_str())),
            SceneOp::Copy {
                source: src,
                new_name,
                ..
            } => (src.as_str(), false, Some(new_name.as_str()), None),
            SceneOp::Set { path, value } => {
                if let Some(shot_name) = camera_key_shot(path, value) {
                    (shot_name, true, None, None)
                } else if value.is_boolean()
                    && let Some(obj_name) = path.strip_suffix(".hidden")
                {
                    (obj_name, false, None, None)
                } else if value.is_array()
                    && let Some(obj_name) = path.strip_suffix(".keys")
                {
                    let parsed: Result<Vec<ObjectKey>, _> = serde_json::from_value(value.clone());
                    if parsed.is_err() {
                        return Err(refused("Invalid object keyframe array in edits file"));
                    }
                    (obj_name, false, None, None)
                } else if value.as_f64().is_some_and(f64::is_finite) {
                    let obj_name = path
                        .strip_suffix(".yaw")
                        .or_else(|| path.strip_suffix(".pitch"))
                        .or_else(|| path.strip_suffix(".roll"))
                        .ok_or_else(|| {
                            refused("An edits file may only set object angles, visibility, or camera keys")
                        })?;
                    (obj_name, false, None, None)
                } else {
                    return Err(refused(
                        "An edits file may only set object angles, visibility, or camera keys",
                    ));
                }
            }
            _ => {
                return Err(refused(
                    "Expected move, scale, copy, rm, turn angles, visibility, or camera keys in the edits file",
                ));
            }
        };
        if !names.iter().any(|entry| entry == name) {
            if !missing.iter().any(|entry| entry == name) {
                missing.push(name.to_owned());
            }
            continue;
        }
        if !is_shot && original_names.iter().any(|entry| entry == name) {
            rendom_parts::guard(&source, name)?;
        }
        if let Some(added) = created {
            if !names.iter().any(|entry| entry == added) {
                names.push(added.to_owned());
            }
        }
        if let Some(gone) = removed {
            names.retain(|entry| entry != gone);
        }
        ops.push(command.op);
    }
    let scene = SceneStore::open(path)
        .preview_transforms(&source, &ops)
        .map_err(of_store)?;
    Ok((scene, missing))
}

/// Picks a unique object name for duplicating `base` inside `scene` (e.g. `pillar` -> `pillar_2`).
pub(super) fn next_copy_name(scene: &rendom_scene::Scene, base: &str) -> String {
    let taken = |cand: &str| {
        scene.objects.iter().any(|o| o.name.as_str() == cand)
            || scene.groups.iter().any(|g| g.name.as_str() == cand)
            || scene.shots.iter().any(|s| s.name.as_str() == cand)
            || scene.models.keys().any(|m| m.as_str() == cand)
    };
    let (stem, start) = match base.rsplit_once('_') {
        Some((prefix, digits))
            if !prefix.is_empty() && !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()) =>
        {
            (prefix, digits.parse::<usize>().unwrap_or(1).saturating_add(1))
        }
        _ => (base, 2),
    };
    for n in start..start + 10_000 {
        let cand = format!("{stem}_{n}");
        if !taken(&cand) {
            return cand;
        }
    }
    format!("{base}_copy")
}

/// Half-extents of a rotated `[w, d, h]` box along world X, Y, Z.
fn world_half_extents(size: [f32; 3], yaw: f32, pitch: f32, roll: f32) -> [f64; 3] {
    let turn = rendom_scene::turn_from_angles(yaw, pitch, roll);
    let axes = [
        rendom_core::math::rotate(turn, [1.0, 0.0, 0.0]),
        rendom_core::math::rotate(turn, [0.0, 1.0, 0.0]),
        rendom_core::math::rotate(turn, [0.0, 0.0, 1.0]),
    ];
    let h = [
        f64::from(size[0]) * 0.5,
        f64::from(size[1]) * 0.5,
        f64::from(size[2]) * 0.5,
    ];
    std::array::from_fn(|world_axis| {
        axes[0][world_axis].abs() as f64 * h[0]
            + axes[1][world_axis].abs() as f64 * h[1]
            + axes[2][world_axis].abs() as f64 * h[2]
    })
}

/// Computes the vertical delta `dz` needed to drop `name` onto the highest non-hidden surface
/// underneath its XY footprint (or `z = 0.0` if nothing sits below it).
pub(super) fn ground_snap_dz(scene: &rendom_scene::Scene, name: &str) -> Result<f64, Error> {
    let obj = scene
        .objects
        .iter()
        .find(|o| o.name.as_str() == name)
        .ok_or_else(|| refused(format!("No object named {name}")))?;
    let [hx, hy, hz] = world_half_extents(obj.size, obj.yaw, obj.pitch, obj.roll);
    let mut support_z: Option<f64> = None;
    for other in &scene.objects {
        if other.hidden || other.name.as_str() == name {
            continue;
        }
        let [ohx, ohy, ohz] = world_half_extents(other.size, other.yaw, other.pitch, other.roll);
        let overlap_x = (f64::from(other.at[0]) - f64::from(obj.at[0])).abs() < hx + ohx;
        let overlap_y = (f64::from(other.at[1]) - f64::from(obj.at[1])).abs() < hy + ohy;
        if !overlap_x || !overlap_y {
            continue;
        }
        let other_top = f64::from(other.at[2]) + ohz;
        if other_top <= f64::from(obj.at[2]) + 0.01 {
            support_z = Some(support_z.map_or(other_top, |best| best.max(other_top)));
        }
    }
    let ground = support_z.unwrap_or(0.0);
    let target_z = ground + hz;
    Ok(target_z - f64::from(obj.at[2]))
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

/// Sets or updates an object keyframe at `at_tick`. If the object has no keys yet and
/// `at_tick > start_tick`, automatically inserts the rest pose at `start_tick` first so the object
/// does not jump.
pub(super) fn upsert_object_key(
    object: &Object,
    strikes: &Strikes,
    start_tick: Tick,
    at_tick: Tick,
    pose: ObjectPose,
    corner: Option<bool>,
    ease: Option<Ease>,
) -> Result<Vec<ObjectKey>, Error> {
    let mut keys = object.keys.clone();
    if keys.is_empty() && at_tick > start_tick {
        keys.push(ObjectKey {
            at: When::tick(start_tick),
            ease: Ease::Line,
            corner: false,
            pos: Some(object.at),
            yaw: Some(object.yaw),
            pitch: (object.pitch != 0.0).then_some(object.pitch),
            roll: (object.roll != 0.0).then_some(object.roll),
            scale: Some([1.0, 1.0, 1.0]),
        });
    }
    let mut resolved: Vec<(Tick, ObjectKey)> = keys
        .into_iter()
        .map(|k| Ok((k.at.resolve(strikes)?, k)))
        .collect::<Result<_, Error>>()?;
    if let Some((_, existing)) = resolved.iter_mut().find(|(t, _)| (t.0 - at_tick.0).abs() <= 1) {
        existing.pos = Some(pose.pos);
        existing.yaw = Some(pose.yaw);
        existing.pitch = Some(pose.pitch);
        existing.roll = Some(pose.roll);
        existing.scale = Some(pose.scale);
        if let Some(c) = corner {
            existing.corner = c;
        }
        if let Some(e) = ease {
            existing.ease = e;
        }
    } else {
        resolved.push((
            at_tick,
            ObjectKey {
                at: When::tick(at_tick),
                ease: ease.unwrap_or(Ease::Line),
                corner: corner.unwrap_or(false),
                pos: Some(pose.pos),
                yaw: Some(pose.yaw),
                pitch: Some(pose.pitch),
                roll: Some(pose.roll),
                scale: Some(pose.scale),
            },
        ));
    }
    resolved.sort_by_key(|(t, _)| t.0);
    Ok(resolved.into_iter().map(|(_, k)| k).collect())
}

/// Shifts `indices` of `keys` by `delta_ticks`, clamped to `[min_tick, max_tick]`, keeping keys
/// strictly ordered in time.
pub(super) fn move_object_keys(
    keys: &[ObjectKey],
    strikes: &Strikes,
    indices: &[usize],
    delta_ticks: i64,
    range: (i64, i64),
) -> Result<Vec<ObjectKey>, Error> {
    let mut resolved: Vec<(i64, ObjectKey)> = keys
        .iter()
        .cloned()
        .map(|k| Ok((k.at.resolve(strikes)?.0, k)))
        .collect::<Result<_, Error>>()?;
    for &idx in indices {
        if let Some((t, k)) = resolved.get_mut(idx) {
            let next = (*t + delta_ticks).clamp(range.0, range.1);
            *t = next;
            k.at = When::tick(Tick(next));
        }
    }
    resolved.sort_by_key(|(t, _)| *t);
    for w in resolved.windows(2) {
        if w[0].0 == w[1].0 {
            return Err(refused("Two keys cannot sit on the exact same tick"));
        }
    }
    Ok(resolved.into_iter().map(|(_, k)| k).collect())
}

/// Copies all keys at `indices` to start at `to_tick`, preserving their exact relative `Tick`
/// intervals and inserting them atomically in time order.
pub(super) fn copy_object_keys(
    keys: &[ObjectKey],
    strikes: &Strikes,
    indices: &[usize],
    to_tick: Tick,
) -> Result<Vec<ObjectKey>, Error> {
    let mut picked: Vec<usize> = indices.to_vec();
    picked.sort_unstable();
    picked.dedup();
    if picked.is_empty() {
        return Err(refused("Select at least one key to copy"));
    }
    let mut resolved: Vec<(i64, ObjectKey)> = keys
        .iter()
        .cloned()
        .map(|k| Ok((k.at.resolve(strikes)?.0, k)))
        .collect::<Result<_, Error>>()?;
    let first_src_tick = resolved
        .get(picked[0])
        .ok_or_else(|| refused(format!("No object key {}", picked[0])))?
        .0;
    let shift = to_tick.0 - first_src_tick;
    let mut copies = Vec::with_capacity(picked.len());
    for &idx in &picked {
        let (src_t, src_k) = resolved
            .get(idx)
            .ok_or_else(|| refused(format!("No object key {idx}")))?;
        let dest_t = (*src_t + shift).max(0);
        if resolved.iter().any(|(t, _)| (*t - dest_t).abs() <= 1)
            || copies.iter().any(|(t, _): &(i64, ObjectKey)| (*t - dest_t).abs() <= 1)
        {
            return Err(refused("A key already exists at the destination time"));
        }
        let mut dup = src_k.clone();
        dup.at = When::tick(Tick(dest_t));
        copies.push((dest_t, dup));
    }
    resolved.extend(copies);
    resolved.sort_by_key(|(t, _)| *t);
    Ok(resolved.into_iter().map(|(_, k)| k).collect())
}

/// Copies key `index` to `to_tick` (inserting in time order).
#[cfg(test)]
pub(super) fn copy_object_key(
    keys: &[ObjectKey],
    strikes: &Strikes,
    index: usize,
    to_tick: Tick,
) -> Result<Vec<ObjectKey>, Error> {
    copy_object_keys(keys, strikes, &[index], to_tick)
}

/// Removes `indices` from `keys`.
pub(super) fn delete_object_keys(keys: &[ObjectKey], indices: &[usize]) -> Vec<ObjectKey> {
    keys.iter()
        .enumerate()
        .filter(|(i, _)| !indices.contains(i))
        .map(|(_, k)| k.clone())
        .collect()
}

/// Scales the time intervals of keys in `[from_idx..=to_idx]` around `from_idx` by `factor`,
/// shifting subsequent keys by the same total delta so downstream spacing stays intact.
pub(super) fn stretch_object_keys(
    keys: &[ObjectKey],
    strikes: &Strikes,
    from_idx: usize,
    to_idx: usize,
    factor: f64,
    max_tick: i64,
) -> Result<Vec<ObjectKey>, Error> {
    if !factor.is_finite() || factor < 0.05 || factor > 20.0 {
        return Err(refused("Stretch factor must be between 0.05 and 20"));
    }
    if from_idx >= to_idx || to_idx >= keys.len() {
        return Err(refused("Stretch needs two distinct keys in order"));
    }
    let mut resolved: Vec<(i64, ObjectKey)> = keys
        .iter()
        .cloned()
        .map(|k| Ok((k.at.resolve(strikes)?.0, k)))
        .collect::<Result<_, Error>>()?;
    let anchor = resolved[from_idx].0;
    let old_end = resolved[to_idx].0;
    let new_end = (anchor + ((old_end - anchor) as f64 * factor).round() as i64).clamp(anchor + 1, max_tick);
    let tail_shift = new_end - old_end;
    for (i, (t, k)) in resolved.iter_mut().enumerate() {
        let next = if i <= from_idx {
            *t
        } else if i <= to_idx {
            (anchor + ((*t - anchor) as f64 * factor).round() as i64).clamp(anchor + 1, max_tick)
        } else {
            (*t + tail_shift).clamp(0, max_tick)
        };
        *t = next;
        k.at = When::tick(Tick(next));
    }
    for w in resolved.windows(2) {
        if w[1].0 <= w[0].0 {
            return Err(refused("Stretch collapsed two keys onto the same tick"));
        }
    }
    Ok(resolved.into_iter().map(|(_, k)| k).collect())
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
    fn play6c_hide_delete_duplicate_and_ground_snap_work_and_undo_atomically() {
        let dir = std::env::temp_dir().join(format!(
            "rendom-play-edit6c-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let scene_path = dir.join("stage.scene.json");
        let raw = json!({
            "schema": "rendom.scene/1",
            "name": "play6c_test",
            "frame": [16, 9],
            "seed": 1,
            "objects": [
                {"name": "floor", "class": "stage", "size": [20, 20, 0.2], "at": [0, 0, -0.1], "look": "g"},
                {"name": "pillar", "class": "block", "size": [0.5, 0.5, 1.0], "at": [0, 0, 2.5], "look": "g"}
            ],
            "looks": {"g": {"kind": "material.plain", "values": {"colour": [0.4, 0.4, 0.4]}}},
            "shots": [{"name": "main", "from": 0, "to": 1, "camera": [{"at": 0, "pos": [0, -5, 1], "target": [0, 0, 0.5], "vfov": 40}]}]
        });
        std::fs::write(&scene_path, serde_json::to_vec_pretty(&raw).unwrap()).unwrap();
        let parsed: rendom_scene::Scene = serde_json::from_value(raw).unwrap();

        // Ground snap: pillar at z=2.5 (half-height 0.5) above floor top z=0.0 -> dz = -2.0!
        let dz = ground_snap_dz(&parsed, "pillar").unwrap();
        assert!((dz - (-2.0)).abs() < 1e-4, "expected dz=-2.0, got {dz}");
        assert_eq!(next_copy_name(&parsed, "pillar"), "pillar_2");

        // Duplicate (copy + move) is one atomic Undo step and overlay allows moving the copy.
        let mut h = History::default();
        h.apply(
            None,
            &Action::Duplicate {
                source: "pillar".into(),
                new_name: "pillar_2".into(),
                offset: Some([1.0, 0.0, 0.0]),
            },
        )
        .unwrap();
        assert_eq!(h.current.len(), 2);
        let (after_dup, missing) = overlay(&scene_path, &h.current).unwrap();
        assert!(missing.is_empty());
        let objs = after_dup["objects"].as_array().unwrap();
        assert_eq!(objs.len(), 3);
        assert_eq!(objs[2]["name"], "pillar_2");
        assert_eq!(objs[2]["at"][0], 1.0);

        // Hide sets hidden=true on the duplicate, Delete removes it.
        h.apply(
            None,
            &Action::Hide {
                name: "pillar_2".into(),
                hidden: true,
            },
        )
        .unwrap();
        let (after_hide, _) = overlay(&scene_path, &h.current).unwrap();
        assert_eq!(after_hide["objects"][2]["hidden"], true);

        h.apply(None, &Action::Delete("pillar_2".into())).unwrap();
        let (after_del, _) = overlay(&scene_path, &h.current).unwrap();
        assert_eq!(after_del["objects"].as_array().unwrap().len(), 2);

        // Undo Delete -> Undo Hide -> Undo Duplicate (atomically removes both copy and move!)
        h.apply(None, &Action::Undo).unwrap();
        h.apply(None, &Action::Undo).unwrap();
        h.apply(None, &Action::Undo).unwrap();
        assert!(h.current.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn play7_object_keys_auto_anchor_move_copy_stretch_and_delete() {
        let strikes = Strikes::default();
        let obj = Object {
            name: rendom_core::Name::new("stone").unwrap(),
            class: "block".into(),
            size: [0.5, 0.5, 1.0],
            size_reason: None,
            at: [0.0, 0.0, 0.5],
            yaw: 0.0,
            pitch: 0.0,
            roll: 0.0,
            look: rendom_core::Name::new("g").unwrap(),
            seen: Default::default(),
            casts: true,
            hidden: false,
            keys: Vec::new(),
            build: Default::default(),
        };
        // Setting first key at t=1.0s automatically anchors rest pose at t=0.0s so the object never jumps!
        let k2 = upsert_object_key(
            &obj,
            &strikes,
            Tick(0),
            Tick(48_000),
            ObjectPose {
                pos: [2.0, 1.0, 0.5],
                yaw: 45.0,
                pitch: 0.0,
                roll: 0.0,
                scale: [1.0, 1.0, 1.0],
            },
            None,
            None,
        )
        .unwrap();
        assert_eq!(k2.len(), 2);
        assert_eq!(k2[0].at.resolve(&strikes).unwrap(), Tick(0));
        assert_eq!(k2[0].pos, Some([0.0, 0.0, 0.5]));
        assert_eq!(k2[1].at.resolve(&strikes).unwrap(), Tick(48_000));
        assert_eq!(k2[1].pos, Some([2.0, 1.0, 0.5]));

        // Copy key 1 to t=2.0s, then stretch 0..2 by 1.5x (0, 1.5s, 3.0s)
        let k3 = copy_object_key(&k2, &strikes, 1, Tick(96_000)).unwrap();
        assert_eq!(k3.len(), 3);
        let stretched = stretch_object_keys(&k3, &strikes, 0, 2, 1.5, 240_000).unwrap();
        assert_eq!(stretched[0].at.resolve(&strikes).unwrap(), Tick(0));
        assert_eq!(stretched[1].at.resolve(&strikes).unwrap(), Tick(72_000));
        assert_eq!(stretched[2].at.resolve(&strikes).unwrap(), Tick(144_000));

        // Multi-key copy preserves relative Tick intervals atomically.
        let copied_two = copy_object_keys(&stretched, &strikes, &[1, 2], Tick(10_000)).unwrap();
        assert_eq!(copied_two.len(), 5);
        let ticks: Vec<i64> = copied_two
            .iter()
            .map(|k| k.at.resolve(&strikes).unwrap().0)
            .collect();
        assert!(ticks.contains(&10_000));
        assert!(ticks.contains(&(10_000 + (144_000 - 72_000))));

        // Move key 1 by +12_000 ticks, then delete key 2
        let moved = move_object_keys(&stretched, &strikes, &[1], 12_000, (0, 240_000)).unwrap();
        assert_eq!(moved[1].at.resolve(&strikes).unwrap(), Tick(84_000));
        let deleted = delete_object_keys(&moved, &[2]);
        assert_eq!(deleted.len(), 2);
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
