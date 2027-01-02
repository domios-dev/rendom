//! The one way a command reads a scene, in both its forms.
//!
//! A plain scene is read by `rendom_scene::Scene` as ever. A written one, with relations, parts,
//! repeats, camera wishes or tables that scripts make, is unfolded, solved and checked by
//! `rendom-parts` and `rendom-layout`, and is a plain scene from then on.

use crate::surface::MeshSurfaceSampler;
use rendom_core::{Error, Failure, FilmTime, Name, Strikes, Tick};
use rendom_layout::{
    CameraSpec, CheckReport, ParsedCamera, ScreenBox, SolvedLayout, largest_height, object_world_box, project_boxes_camera,
};
use rendom_parts::{Counts, Job, Unfolded, is_written, unfold, unfold_value};
use rendom_scene::{Build, Scene, Snapshot, WorldBox, state_at};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;

/// Unfolds any `"preset": "<name>"` entries inside `"looks"` into plain `{"kind": ..., "values": {...}}`
/// before `rendom-parts`, `rendom-layout`, or `rendom-scene` reads the JSON. In the same way a shape by its name,
/// `{"stone": "corbel"}`, becomes plain faces.
///
/// Precedence from weak to strong: material defaults < preset < compound knob set by hand (`soaked`)
/// < fine value set by hand. Overrides may sit under `"values"` or directly beside `"preset"`.
/// A look with a preset alone keeps its exact unfolded values. Returns `true` if at least one preset
/// was unfolded.
pub fn unfold_presets(scene: &mut Value) -> Result<bool, Error> {
    // a scene with parts has knobs in its stones; rendom-parts unfolds those when their values are known
    let mut changed = !is_written(scene) && rendom_parts::unfold_stones(scene)?;
    let soaked_tracks: std::collections::BTreeSet<String> = scene
        .get("tracks")
        .and_then(Value::as_object)
        .map(|tracks| {
            tracks
                .keys()
                .filter_map(|k| k.strip_suffix(".soaked").map(str::to_owned))
                .collect()
        })
        .unwrap_or_default();
    let Some(looks) = scene.get_mut("looks").and_then(Value::as_object_mut) else {
        return Ok(changed);
    };
    let mut errors = Vec::new();
    for (look_name, entry) in looks.iter_mut() {
        let Some(map) = entry.as_object() else {
            continue;
        };
        let Some(preset_val) = map.get("preset") else {
            continue;
        };
        let Some(preset_name) = preset_val.as_str() else {
            errors.push(Error::new(
                Failure::Refused,
                "look.unknown_preset",
                format!("look \"{look_name}\": \"preset\" must be a preset name string"),
                "write \"preset\": \"wet_slate\"; run `rendom guide list presets` to see all",
            ));
            continue;
        };
        let Some(preset) = rendom_shading::presets::find(preset_name) else {
            let near = rendom_shading::presets::nearest(preset_name, 3);
            errors.push(Error::new(
                Failure::NotFound,
                "look.unknown_preset",
                format!("look \"{look_name}\": no preset \"{preset_name}\""),
                format!(
                    "nearest presets: {}; run `rendom guide list presets` to see all",
                    near.join(", ")
                ),
            ));
            continue;
        };
        if let Some(kind_val) = map.get("kind").and_then(Value::as_str)
            && kind_val != preset.kind
        {
            errors.push(Error::new(
                Failure::Refused,
                "look.preset_kind",
                format!(
                    "look \"{look_name}\": preset \"{preset_name}\" is {}, not {kind_val}",
                    preset.kind
                ),
                "remove \"kind\" so the preset supplies it, or choose a preset of the same kind",
            ));
            continue;
        }

        let mut hand_values = serde_json::Map::new();
        if let Some(explicit) = map.get("values") {
            let Some(explicit_map) = explicit.as_object() else {
                errors.push(Error::new(
                    Failure::Refused,
                    "look.wrong_form",
                    format!("look \"{look_name}\": \"values\" must be an object"),
                    "write \"values\": {\"wet\": 0.6}",
                ));
                continue;
            };
            for (k, v) in explicit_map {
                hand_values.insert(k.clone(), v.clone());
            }
        }
        // Overrides written directly beside `"preset"` also apply on top of the preset defaults.
        for (k, v) in map {
            if matches!(k.as_str(), "preset" | "kind" | "surface" | "values" | "lights" | "behind") {
                continue;
            }
            hand_values.insert(k.clone(), v.clone());
        }

        let mut merged = preset.values_json();
        // A preset must not lock a compound knob set by hand: when `soaked` (> 0 or driven by a
        // track) is set by hand on a stone preset, preset-supplied fine fields controlled by
        // `soaked` yield to `soaked`, while fine values written by hand still win over `soaked`.
        let hand_soaked_active = matches!(preset.kind, "material.slate" | "material.rock")
            && (hand_values
                .get("soaked")
                .and_then(Value::as_f64)
                .is_some_and(|v| v > 0.0)
                || soaked_tracks.contains(look_name.as_str()));
        if hand_soaked_active {
            for field in rendom_shading::params::SOAKED_FIELDS {
                merged.remove(*field);
            }
        }
        for (k, v) in hand_values {
            merged.insert(k, v);
        }

        let mut unfolded = serde_json::Map::new();
        unfolded.insert("kind".into(), Value::String(preset.kind.to_owned()));
        for word in ["surface", "lights", "behind"] {
            if let Some(own) = map.get(word) {
                unfolded.insert(word.into(), own.clone());
            }
        }
        unfolded.insert("values".into(), Value::Object(merged));
        *entry = Value::Object(unfolded);
        changed = true;
    }
    Error::all(errors).map_or(Ok(changed), Err)
}

/// Returns `true` if any look in `scene` uses `"preset"`.
pub fn has_presets(scene: &Value) -> bool {
    scene
        .get("looks")
        .and_then(Value::as_object)
        .is_some_and(|looks| {
            looks
                .values()
                .any(|entry| entry.as_object().is_some_and(|m| m.contains_key("preset")))
        })
}

/// A scene that can be drawn.
pub struct Loaded {
    pub scene: Scene,
    pub made: BTreeMap<String, rendom_parts::Origin>,
    /// What was solved; `None` for a plain scene.
    solved: Option<Counts>,
}

impl Loaded {
    /// Adds to the answer of a command what was solved. Nothing for a plain scene.
    pub fn tell(&self, data: &mut Value) {
        if let Some(counts) = self.solved {
            data["solved"] = json!({
                "objects": self.scene.objects.len(),
                "parts": counts.parts,
                "repeats": counts.repeats,
                "tables": counts.tables,
            });
        }
    }

    /// The same in words, for the log.
    pub fn words(&self) -> String {
        let objects = format!("{} objects", self.scene.objects.len());
        match self.solved {
            None => objects,
            Some(Counts { parts, repeats, tables }) => {
                format!("{objects}, solved from {parts} parts, {repeats} repeats and {tables} tables")
            }
        }
    }
}

/// A scene in either form, solved for the commands that ask about it or change it.
pub struct Laid {
    /// The scene as it is written.
    pub written: Value,
    pub unfolded: Unfolded,
    pub solved: SolvedLayout,
    pub strikes: Strikes,
    /// Sampler for real surface elevations of mesh and copies objects in this film folder.
    pub surfaces: MeshSurfaceSampler,
    /// Tables that are out of date. Their objects are taken as plain boxes here, so that a change
    /// may make a table old; nobody draws them so.
    pub old: Vec<Job>,
    /// Faults of the scene itself: unknown looks, bad cameras, shots that overlap.
    faults: Vec<Error>,
}

impl Laid {
    /// Reads and solves the scene file. An error names file and line.
    pub fn read(path: &Path, strikes: &Strikes) -> Result<Self, Error> {
        let shown = crate::commands::shown(path);
        let text = read(path).ok_or_else(|| {
            Error::new(
                Failure::NotFound,
                "scene.missing",
                format!("there is no scene \"{shown}\""),
                "give its path with --scene FILE, or make one: rendom scene new --name castle",
            )
        })?;
        let written: Value = serde_json::from_str(&text).unwrap_or_default();
        let unfolded = if has_presets(&written) {
            let mut expanded = written.clone();
            unfold_presets(&mut expanded)?;
            let expanded_text = serde_json::to_string_pretty(&expanded).unwrap_or_else(|_| text.clone());
            unfold(&shown, &expanded_text)?
        } else {
            unfold(&shown, &text).map_err(|mut error| {
                let history = rendom_store::SceneStore::open(path).history_dir().is_dir();
                if error.code == "scene.invalid_json" && history {
                    error.next = "bring back the last good revision, this text is kept beside it: rendom scene undo".into();
                }
                error
            })?
        };
        Self::solve(written, unfolded, path, strikes)
    }

    /// The same for a scene that is not in the file, such as one that is about to be written.
    pub fn of(scene: &Value, path: &Path, strikes: &Strikes) -> Result<Self, Error> {
        Self::of_with_tables(scene, path, strikes, BTreeMap::new())
    }

    /// The same as [`Self::of`], substituting `extra_tables` in memory for objects whose built-in
    /// tables were generated in memory (used by `--dry-run` so no `.rtab` files are written).
    pub fn of_with_tables(
        scene: &Value,
        path: &Path,
        strikes: &Strikes,
        extra_tables: BTreeMap<String, rendom_core::Table>,
    ) -> Result<Self, Error> {
        let mut expanded = scene.clone();
        unfold_presets(&mut expanded)?;
        Self::solve_with_tables(scene.clone(), unfold_value(&expanded)?, path, strikes, extra_tables)
    }

    fn solve(
        written: Value,
        unfolded: Unfolded,
        path: &Path,
        strikes: &Strikes,
    ) -> Result<Self, Error> {
        Self::solve_with_tables(written, unfolded, path, strikes, BTreeMap::new())
    }

    fn solve_with_tables(
        written: Value,
        unfolded: Unfolded,
        path: &Path,
        strikes: &Strikes,
        extra_tables: BTreeMap<String, rendom_core::Table>,
    ) -> Result<Self, Error> {
        let folder = folder_of(path);
        let mut unfolded = unfolded.in_folder(folder);
        let mut plan_scene = written.clone();
        unfold_presets(&mut plan_scene)?;
        let old = rendom_parts::plan(&crate::commands::shown(path), &plan_scene, folder, &[])?.jobs;
        let is_old = |name: &str| {
            !extra_tables.contains_key(name)
                && old.iter().any(|job| job.objects.iter().any(|o| o == name))
        };
        let objects = unfolded.scene.get_mut("objects").and_then(Value::as_array_mut);
        for object in objects.into_iter().flatten() {
            if object["name"].as_str().is_some_and(is_old) {
                object["build"] = json!({"kind": "solid"});
            }
        }
        let surfaces = MeshSurfaceSampler::from_scene_value(folder, &unfolded.scene);
        let solved = if extra_tables.is_empty() {
            unfolded.solve_with_surfaces(strikes, Some(&surfaces))?
        } else {
            unfolded.solve_with_tables_and_surfaces(strikes, extra_tables, Some(&surfaces))?
        };
        let surfaces = MeshSurfaceSampler::new(folder, solved.scene.models.clone());
        let mut faults = solved.scene.check_in(folder);
        faults.extend(rendom_look::check(&solved.scene));
        faults.extend(rendom_look::styles::check(&solved.scene));
        Ok(Self { written, unfolded, solved, strikes: strikes.clone(), surfaces, old, faults })
    }

    /// Everything the check refuses, and its warnings.
    pub fn check(&self) -> CheckReport {
        let mut report = self
            .unfolded
            .check_with_surfaces(&self.solved, &self.strikes, Some(&self.surfaces));
        for error in report.errors.iter_mut().filter(|error| error.code == "place.floating") {
            if let Some(next) = self.back_down(&error.message) {
                error.next = next;
            }
        }
        report.errors.extend(self.faults.iter().cloned());
        report.warnings.extend(rendom_look::authored_track_warnings(&self.solved.scene));
        report.warnings.extend(self.undescribed_looks().into_iter().map(|(look, objects)| {
            let looks = self.written["looks"].as_object().into_iter().flatten();
            let known = looks.filter(|(_, form)| {
                form["kind"]
                    .as_str()
                    .is_some_and(|kind| kind.starts_with("material."))
                    || form["preset"]
                        .as_str()
                        .and_then(rendom_shading::presets::find)
                        .is_some_and(|preset| preset.kind.starts_with("material."))
            });
            let near = rendom_layout::nearest_names(&look, known.map(|(name, _)| name.as_str()), 1).pop();
            let first = &objects[0];
            let describe = format!("rendom scene set looks.{look}.kind material.slate");
            Error::new(
                Failure::Refused,
                "look.not_described",
                format!(
                    "{}: the scene does not describe the look \"{look}\", so it is drawn as plain grey; nearest: {}",
                    objects.join(", "),
                    near.as_deref().unwrap_or("none")
                ),
                match near {
                    Some(near) => format!("rendom scene set {first}.look {near}; or describe it: {describe}"),
                    None => describe,
                },
            )
        }));
        let overruled = rendom_look::speed::overruled(&self.solved.scene);
        if !overruled.is_empty() {
            report.warnings.push(Error::new(
                Failure::Refused,
                "speed.overruled",
                format!("\"speed\": \"exact\" turns off what the finish names: {}", overruled.join(", ")),
                "rendom scene set speed auto: there the finish wins; or take these values out of it",
            ));
        }
        report
    }

    /// Looks that objects name and the scene does not describe, with these objects.
    pub fn undescribed_looks(&self) -> BTreeMap<String, Vec<String>> {
        let mut found: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for object in self.unfolded.scene["objects"].as_array().into_iter().flatten() {
            let Some(look) = object["look"].as_str() else {
                continue;
            };
            if self.written["looks"].get(look).is_none() {
                let owner = self.owner(object["name"].as_str().unwrap_or_default()).to_owned();
                let objects = found.entry(look.to_owned()).or_default();
                if !objects.contains(&owner) {
                    objects.push(owner);
                }
            }
        }
        found
    }

    /// Every object that a name of the text stands for: all members of a group, all copies.
    pub fn boxes(&self, name: &str) -> Vec<WorldBox> {
        let members = self.solved.group_members.iter().find(|(group, _)| group.as_str() == name);
        let belongs = |one: &Name| match members {
            Some((_, members)) => members.contains(one),
            None => one.as_str() == name || self.owner(one.as_str()) == name,
        };
        let own = self.solved.scene.objects.iter().filter(|object| belongs(&object.name));
        own.map(object_world_box).collect()
    }

    /// Where the whole of it is in the picture at this time.
    pub fn on_screen(&self, name: &str, tick: Tick) -> Option<ScreenBox> {
        let scene = &self.solved.scene;
        let state = state_at(scene, &self.strikes, tick).ok()?;
        let aspect = scene.frame[0] as f32 / scene.frame[1] as f32;
        project_boxes_camera(&self.boxes(name), &state.camera, aspect)
    }

    /// The largest height, not above the present one, at which a wished thing is not cut by the
    /// edge of the picture. The camera is solved anew for each try.
    pub fn height_that_fits(&self, scene_file: &Path, wish: &Wish, tick: Tick) -> Option<f64> {
        let mut height = wish.height;
        let mut screen = self.on_screen(&wish.thing, tick)?;
        for _ in 0..6 {
            let inside = screen.x0 >= 0.0 && screen.x1 <= 100.0 && screen.y0 >= 0.0 && screen.y1 <= 100.0;
            if inside {
                return Some(height);
            }
            let middle = screen.mid_x();
            if middle <= 0.0 || middle >= 100.0 {
                return None;
            }
            let share = [
                middle / (middle - screen.x0),
                (100.0 - middle) / (screen.x1 - middle),
                100.0 / screen.height(),
            ];
            let share = share.into_iter().fold(0.98, f64::min);
            height = (height * share * 10.0).floor() / 10.0;
            if height < 1.0 {
                return None;
            }
            let mut scene = self.written.clone();
            *scene.pointer_mut(&wish.pointer)? = json!(height);
            screen = Self::of(&scene, scene_file, &self.strikes).ok()?.on_screen(&wish.thing, tick)?;
        }
        None
    }

    /// The largest height up to `wanted` that the camera of this wish can give without cutting the thing.
    pub fn largest_height(&self, wish: &Wish, wanted: f64) -> Option<f64> {
        let (camera, _) = wish.pointer.split_once("/want/")?;
        let mut camera = self.written.pointer(camera)?.clone();
        let keys = camera.as_object_mut()?;
        ["at", "ease"].iter().for_each(|key| drop(keys.remove(*key)));
        let ParsedCamera::Intent(intent) = serde_json::from_value::<CameraSpec>(camera).ok()?.parse().ok()? else {
            return None;
        };
        let [across, down] = self.solved.scene.frame.map(f64::from);
        largest_height(&intent, &self.boxes(&wish.thing), across / down, wish.height.min(wanted), wanted)
    }

    /// `still_box: floats +0.050 m from "floor" (...)`. What stands by numbers has no lift, it is
    /// moved by what is missing.
    fn back_down(&self, message: &str) -> Option<String> {
        let (name, rest) = message.split_once(": floats ")?;
        let metres: f64 = rest.split_once(" m ")?.0.parse().ok()?;
        let owner = self.owner(name);
        let object = self.written["objects"].as_array()?.iter().find(|one| one["name"] == owner)?;
        object.get("at")?;
        Some(format!(
            "rendom scene move {owner} 0 0 {} --dry-run (or add hangs=<reason>)",
            -metres
        ))
    }

    /// The object of the text that a solved object belongs to: `tower` of `tower/3_wall`.
    pub fn owner<'a>(&'a self, name: &'a str) -> &'a str {
        self.unfolded.made.get(name).map_or(name, |origin| &origin.object)
    }
}

/// A shot that wishes a thing so high in the picture.
pub struct Wish {
    pub shot: String,
    /// The number of the camera key.
    pub key: usize,
    pub thing: String,
    pub height: f64,
    /// `s1.camera.want.castle.height`, for a command.
    pub path: String,
    /// The same place in the text of the scene.
    pointer: String,
}

/// All wishes for a height in a written scene.
pub fn wishes(scene: &Value) -> Vec<Wish> {
    let mut found = Vec::new();
    for (s, shot) in scene["shots"].as_array().into_iter().flatten().enumerate() {
        let name = shot["name"].as_str().unwrap_or_default();
        let keys = match &shot["camera"] {
            Value::Array(keys) => keys.iter().enumerate().map(|(i, key)| (i, format!(".{i}"), key)).collect(),
            one => vec![(0, String::new(), one)],
        };
        for (key, step, camera) in keys {
            for (thing, wish) in camera["want"].as_object().into_iter().flatten() {
                if let Some(height) = wish["height"].as_f64() {
                    found.push(Wish {
                        shot: name.to_owned(),
                        key,
                        thing: thing.clone(),
                        height,
                        path: format!("{name}.camera{step}.want.{thing}.height"),
                        pointer: format!("/shots/{s}/camera{}/want/{}/height", step.replace('.', "/"), thing.replace('/', "~1")),
                    });
                }
            }
        }
    }
    found
}

fn folder_of(path: &Path) -> &Path {
    match path.parent() {
        Some(folder) if !folder.as_os_str().is_empty() => folder,
        _ => Path::new("."),
    }
}

/// Reads a scene to draw it. `strikes` is asked only for a written scene: a thing may stand where
/// the camera sees it at a strike.
pub fn scene(
    path: &Path,
    strikes: impl FnOnce() -> Result<Strikes, Error>,
) -> Result<Loaded, Error> {
    let unfolded = match either(path)? {
        Form::Plain(scene) => {
            return Ok(Loaded { scene: *scene, solved: None, made: BTreeMap::new() });
        }
        Form::Written(unfolded) => unfolded,
    };
    let strikes = strikes()?;
    let folder = folder_of(path);
    let surfaces = MeshSurfaceSampler::from_scene_value(folder, &unfolded.scene);
    let solved = unfolded.solve_with_surfaces(&strikes, Some(&surfaces))?;
    let surfaces = MeshSurfaceSampler::new(folder, solved.scene.models.clone());
    if let Some(error) = unfolded
        .check_with_surfaces(&solved, &strikes, Some(&surfaces))
        .into_error()
    {
        return Err(error);
    }
    if let Some(error) = Error::all(solved.scene.check_in(folder)) {
        return Err(error);
    }
    Ok(Loaded {
        scene: solved.scene,
        solved: Some(unfolded.counts()?),
        made: unfolded.made,
    })
}

/// Solve the current edits for script placement queries, including authored parts and surfaces.
/// The edit is fully checked when the caller applies the batch.
pub(crate) fn script_placement(
    value: &Value,
    path: &Path,
    strikes: &Strikes,
) -> Result<(SolvedLayout, BTreeMap<Name, rendom_layout::surface::PlacementTop>), Error> {
    let mut expanded = value.clone();
    unfold_presets(&mut expanded)?;
    let folder = folder_of(path);
    let unfolded = unfold_value(&expanded)?.in_folder(folder);
    let surfaces = MeshSurfaceSampler::from_scene_value(folder, &unfolded.scene);
    rendom_layout::solve_with_placement_tops(&unfolded.layout()?, strikes, Some(&surfaces))
}

/// Finishes already loaded scene data and its chosen clock before a command draws or asks it.
pub fn snapshot(
    scene: &Scene,
    time: &FilmTime,
    folder: &Path,
    source: Option<&Path>,
) -> Result<Snapshot, Error> {
    if !needs_performance(scene) {
        let rev = source.map_or(0, crate::commands::read_scene_revision);
        return Snapshot::unperformed(scene.clone(), time.clone(), folder, rev)
            .map(|snapshot| snapshot.with_inputs(source.into_iter().map(Path::to_owned).collect()));
    }
    if std::env::var_os("RENDOM_FARM_FROZEN").is_some() && let Some(source) = source {
        return frozen(scene, time, source);
    }
    let draft = draft(scene, time, folder, source)?;
    let solid = rendom_solid::Solid::prepare_draft(&draft)?;
    perform(draft, &solid, source).map(|(snapshot, _)| snapshot)
}

/// Shares one preparation of the rigid geometry between performing the scene and its caller.
pub fn with_solid(
    scene: &Scene, time: &FilmTime, folder: &Path, source: Option<&Path>,
) -> Result<(Snapshot, std::sync::Arc<rendom_solid::Solid>), Error> {
    if !needs_performance(scene) || std::env::var_os("RENDOM_FARM_FROZEN").is_some() {
        let snapshot = snapshot(scene, time, folder, source)?;
        let solid = rendom_solid::Solid::prepare(&snapshot)?;
        return Ok((snapshot, solid.into()));
    }
    let draft = draft(scene, time, folder, source)?;
    let solid = rendom_solid::Solid::prepare_draft(&draft)?;
    let (snapshot, _) = perform(draft, &solid, source)?;
    Ok((snapshot, solid.into()))
}

pub fn needs_performance(scene: &Scene) -> bool {
    !scene.acts.is_empty() || !scene.scripts.is_empty()
}

fn draft(
    scene: &Scene, time: &FilmTime, folder: &Path, source: Option<&Path>,
) -> Result<rendom_scene::Draft, Error> {
    let rev = source.map_or(0, crate::commands::read_scene_revision);
    let id = rendom_scene::SceneId::of(rev, scene, time);
    let mut draft = rendom_scene::Draft::new(id, scene.clone(), time.clone(), folder)?;
    if let Some(path) = source && let Some(text) = read(path) {
        draft = draft.with_source(crate::commands::shown(path), &text);
    }
    Ok(draft)
}

struct FilmSource {
    path: std::path::PathBuf,
    file: String,
    text: String,
    api: u32,
    name: Option<Name>,
}

impl FilmSource {
    fn read(path: std::path::PathBuf, file: String, api: u32) -> Result<Self, Error> {
        let text = crate::commands::script::read_script(&crate::commands::shown(&path))?;
        Ok(Self { path, file, text, api, name: None })
    }
}

/// Read exactly the sources the director will run, binding the cache to those bytes.
fn film_sources(draft: rendom_scene::Draft) -> Result<(rendom_scene::Draft, Vec<FilmSource>), Error> {
    let source = &draft.scene().scripts;
    if source.is_empty() {
        return Ok((draft, Vec::new()));
    }
    if source.len() > 1000 {
        return Err(Error::new(Failure::Refused, "script.too_much",
            "a film can name at most 1000 scripts", "combine small scripts or remove unused entries"));
    }
    let mut scripts = Vec::new();
    let mut bytes = 0usize;
    for script in source {
        let file = script.file();
        if let Some(spelling) = rendom_scene::other_spelling(draft.folder(), file) {
            return Err(Error::new(Failure::Refused, "scene.path",
                format!("script {file:?} is spelled {spelling:?} on disk"),
                "match the spelling of the script on disk"));
        }
        let mut script_file = FilmSource::read(draft.folder().join(file), file.into(), script.api())?;
        if let rendom_scene::Script::Named(named) = script {
            script_file.name = Some(named.name.clone());
        }
        bytes = bytes.saturating_add(script_file.text.len());
        if bytes > rendom_script::MAX_FILE_BYTES {
            return Err(Error::new(Failure::Refused, "script.too_much",
                "the film's scripts total more than 64 MiB", "reduce the total size of the scripts"));
        }
        scripts.push(script_file);
    }
    let id = draft.id().digest;
    let version = rendom_script::direction_version();
    let head = [("scene and clock", id.0.as_slice()), ("direction", version.0.as_slice())];
    let input = rendom_core::Digest::of_parts(head.into_iter().chain(
        scripts.iter().map(|script| (script.file.as_str(), script.text.as_bytes())),
    ));
    Ok((draft.with_input_digest(input), scripts))
}

fn direct(
    play: &mut rendom_act::Play<'_>, scripts: &[FilmSource], untrusted: bool,
) -> Result<(), Error> {
    if scripts.is_empty() {
        return Ok(());
    }
    let vm = rendom_script::Vm::new(untrusted)?;
    for item in scripts {
        vm.named_film_script(&rendom_script::Source {
            file: &item.file,
            text: item.text.trim_start_matches('\u{feff}'),
            api: item.api,
        }, item.name.as_ref(), play)?;
    }
    Ok(())
}

fn perform(
    draft: rendom_scene::Draft, solid: &rendom_solid::Solid, source: Option<&Path>,
) -> Result<(Snapshot, rendom_act::Stored), Error> {
    let (draft, scripts) = film_sources(draft)?;
    let (snapshot, stored) = match source {
        Some(path) => rendom_act::perform_cached_with(draft, solid, &rendom_act::home(path),
            |play| direct(play, &scripts, false))?,
        None => {
            let mut play = rendom_act::Play::new(draft, solid)?;
            direct(&mut play, &scripts, false)?;
            (play.finish()?, Default::default())
        }
    };
    let inputs = source.into_iter().map(Path::to_owned)
        .chain(scripts.into_iter().map(|script| script.path)).collect();
    Ok((snapshot.with_inputs(inputs), stored))
}

/// The farm draws the already performed scene from the read-only performance in the bundle.
pub fn frozen(scene: &Scene, time: &FilmTime, path: &Path) -> Result<Snapshot, Error> {
    let folder = folder_of(path);
    let home = rendom_act::home(path).join("frozen");
    if needs_performance(scene) || home.join("performance.json").exists() {
        return rendom_act::open_frozen(draft(scene, time, folder, Some(path))?, &home);
    }
    Snapshot::unperformed(scene.clone(), time.clone(), folder, 0)
}

/// Performs the same sources in two fresh machines, without consulting the row cache.
pub fn check_scripts(
    scene_path: &Path,
    time: Option<&Path>,
    script: Option<(&Path, u32)>,
    untrusted: bool,
) -> Result<Value, Error> {
    let (loaded, time) = read_film(scene_path, time, "rendom script check [FILE] [--film]")?;
    let folder = folder_of(scene_path);
    let draft = draft(&loaded.scene, &time.time, folder, Some(scene_path))?;
    let (draft, mut scripts) = film_sources(draft)?;
    if let Some((path, api)) = script {
        let show = crate::commands::shown(path);
        let absolute = path.canonicalize().ok();
        let matching = scripts.iter().any(|script| {
            script.path == path || absolute.as_ref().is_some_and(|path| {
                script.path.canonicalize().is_ok_and(|candidate| candidate == *path)
            })
        });
        if !matching {
            scripts.push(FilmSource::read(path.to_owned(), show, api)?);
        }
    }
    let solid = rendom_solid::Solid::prepare_draft(&draft)?;
    let run = || {
        let mut play = rendom_act::Play::new(draft.clone(), &solid)?;
        direct(&mut play, &scripts, untrusted)?;
        let snapshot = play.finish()?;
        let film = snapshot.film();
        let rows = film.rows.map(|rows| rows.shots.iter().map(|(name, shot)| (name, shot.as_ref())).collect::<BTreeMap<_, _>>());
        serde_json::to_vec(&(&film.time.strikes, rows)).map_err(|error| Error::new(
            Failure::Engine, "script.run", error.to_string(), "rendom guide film-scripts"
        ))
    };
    let first = run()?;
    if first != run()? {
        let file = scripts.first().map_or_else(|| crate::commands::shown(scene_path), |item| item.file.clone());
        return Err(Error::new(Failure::Refused, "script.not_same_twice",
            "two fresh performances produced different bytes", "rendom guide film-scripts").at(file, 1));
    }
    Ok(json!({
        "scripts": scripts.iter().map(|item| &item.file).collect::<Vec<_>>(),
        "bytes": first.len(),
        "digest": rendom_core::Digest::of(&first),
    }))
}

/// Reads a ready film and exposes how many shot grids were sampled or reused.
pub fn performed_file(
    path: &Path, explicit_time: Option<&Path>, usage: &str,
) -> Result<(Snapshot, rendom_act::Stored), Error> {
    let (loaded, time) = read_film(path, explicit_time, usage)?;
    let folder = folder_of(path);
    if !needs_performance(&loaded.scene) || std::env::var_os("RENDOM_FARM_FROZEN").is_some() {
        return snapshot(&loaded.scene, &time.time, folder, Some(path))
            .map(|snapshot| (snapshot.with_inputs(vec![path.to_owned(), time.path]), Default::default()));
    }
    let draft = draft(&loaded.scene, &time.time, folder, Some(path))?;
    let solid = rendom_solid::Solid::prepare_draft(&draft)?;
    let (snapshot, stored) = perform(draft, &solid, Some(path))?;
    Ok((snapshot.with_inputs(vec![time.path]), stored))
}

/// Builds the same film for a preview or status check without updating the performance cache.
pub fn preview_file(
    path: &Path, explicit_time: Option<&Path>, usage: &str,
) -> Result<(Snapshot, Loaded, crate::commands::LoadedTime), Error> {
    let (loaded, time) = read_film(path, explicit_time, usage)?;
    let folder = folder_of(path);
    let home = rendom_act::home(path);
    let snapshot = if !needs_performance(&loaded.scene) || std::env::var_os("RENDOM_FARM_FROZEN").is_some() {
        snapshot(&loaded.scene, &time.time, folder, Some(path))?
    } else {
        let draft = draft(&loaded.scene, &time.time, folder, Some(path))?;
        let solid = rendom_solid::Solid::prepare_draft(&draft)?;
        let (draft, scripts) = film_sources(draft)?;
        rendom_act::preview_with(draft, &solid, &home, |play| direct(play, &scripts, false))?
            .with_inputs(scripts.into_iter().map(|script| script.path).collect())
    };
    let snapshot = snapshot.with_inputs(vec![path.to_owned(), time.path.clone()]);
    Ok((snapshot, loaded, time))
}

/// Reads the scene and selected clock once and returns the ready film with load diagnostics.
pub fn snapshot_file(
    path: &Path,
    explicit_time: Option<&Path>,
    usage: &str,
) -> Result<(Snapshot, Loaded, crate::commands::LoadedTime), Error> {
    let (loaded, time) = read_film(path, explicit_time, usage)?;
    let snapshot = snapshot(&loaded.scene, &time.time, folder_of(path), Some(path))?;
    let snapshot = snapshot.with_inputs(vec![path.to_owned(), time.path.clone()]);
    Ok((snapshot, loaded, time))
}

fn read_film(
    path: &Path, explicit_time: Option<&Path>, usage: &str,
) -> Result<(Loaded, crate::commands::LoadedTime), Error> {
    let read_clock = || crate::commands::load_time(Some(path), explicit_time, usage);
    let mut time = None;
    let loaded = scene(path, || {
        let loaded = read_clock()?;
        let strikes = loaded.time.strikes.clone();
        time = Some(loaded);
        Ok(strikes)
    })?;
    Ok((loaded, time.map_or_else(read_clock, Ok)?))
}

/// One object as far as it can be known without the times of the film.
pub struct Built {
    pub name: String,
    pub build: Build,
    /// The file of its table, relative to the scene.
    pub file: Option<String>,
    /// Whether a script makes this table.
    pub made: bool,
}

/// Reads what the objects of a scene are made of, with their tables.
pub fn builds(path: &Path) -> Result<Vec<Built>, Error> {
    match either(path)? {
        Form::Plain(scene) => {
            // The scene has forgotten the names of the files; its text has them.
            let text: Value = read(path)
                .and_then(|text| serde_json::from_str(&text).ok())
                .unwrap_or(Value::Null);
            let file = |i: usize| {
                let file = text.pointer(&format!("/objects/{i}/build/table/file"))?;
                Some(file.as_str()?.to_owned())
            };
            let objects = scene.objects.into_iter().enumerate();
            Ok(objects
                .map(|(i, object)| Built {
                    name: object.name.to_string(),
                    build: object.build,
                    file: file(i),
                    made: false,
                })
                .collect())
        }
        Form::Written(unfolded) => {
            let mut files = unfolded.table_files()?;
            let objects = unfolded.layout()?.objects.into_iter();
            Ok(objects
                .map(|object| {
                    let file = files.remove(object.name.as_str());
                    Built {
                        name: object.name.to_string(),
                        build: object.build,
                        made: file.as_ref().is_some_and(|(_, made)| *made),
                        file: file.map(|(file, _)| file),
                    }
                })
                .collect())
        }
    }
}

/// The shots and tracks of a scene in either form, for its cuts and held steps. Its objects are
/// left out, so no table is read and nothing is solved. The place of a camera that is only wished
/// for is not known here; two wishes are the same camera if they are the same text.
pub fn shots(path: &Path) -> Result<Scene, Error> {
    let shown = crate::commands::shown(path);
    let text = read(path).ok_or_else(|| {
        Error::new(
            Failure::NotFound,
            "scene.missing",
            format!("cannot read {shown}"),
            "check the path to the scene file",
        )
    })?;
    let wrong = |error: serde_json::Error| {
        Error::new(
            Failure::Refused,
            "scene.invalid_json",
            format!("the shots cannot be read: {error}"),
            format!("rendom render draft --scene {shown} --dry-run names every mistake"),
        )
        .at(shown.as_str(), error.line().max(1) as u32)
    };
    let mut scene: Value = serde_json::from_str(&text).map_err(wrong)?;
    if let Some(root) = scene.as_object_mut() {
        root.retain(|key, _| {
            ["schema", "name", "frame", "seed", "shots", "tracks"].contains(&key.as_str())
        });
        root.insert("objects".into(), json!([]));
    }
    let mut wishes: Vec<Value> = Vec::new();
    let shots = scene.get_mut("shots").and_then(Value::as_array_mut);
    for shot in shots.into_iter().flatten().filter_map(Value::as_object_mut) {
        shot.remove("show");
        let from = shot.get("from").cloned().unwrap_or_default();
        let Some(camera) = shot.get_mut("camera") else { continue };
        if let Some(single) = camera.as_object_mut() {
            single.insert("at".into(), from);
            *camera = json!([camera.take()]);
        }
        let keys = camera.as_array_mut().into_iter().flatten();
        for key in keys.filter(|key| key.get("want").is_some() || key.get("eye_z").is_some()) {
            let mut wish = key.clone();
            let place = wish.as_object_mut().map(|wish| [wish.remove("at"), wish.remove("ease")]);
            let [at, ease] = place.unwrap_or_default().map(Option::unwrap_or_default);
            let number = wishes.iter().position(|known| *known == wish).unwrap_or_else(|| {
                wishes.push(wish);
                wishes.len() - 1
            });
            *key = json!({"at": at, "pos": [number, -1, 0], "target": [number, 0, 0], "vfov": 30});
            if !ease.is_null() {
                key["ease"] = ease;
            }
        }
    }
    serde_json::from_value(scene).map_err(wrong)
}

enum Form {
    Plain(Box<Scene>),
    Written(Box<Unfolded>),
}

fn read(path: &Path) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    Some(text.trim_start_matches('\u{feff}').to_owned())
}

/// Reads an in-memory scene JSON value (plain or written, with or without presets) to draw it,
/// resolving external tables and film shaders relative to `path`. Never touches `path` on disk.
pub fn scene_from_value(
    value: &Value,
    path: &Path,
    strikes: impl FnOnce() -> Result<Strikes, Error>,
) -> Result<Loaded, Error> {
    let mut expanded = value.clone();
    unfold_presets(&mut expanded)?;
    let folder = folder_of(path);
    let label = crate::commands::shown(path);
    if !is_written(&expanded) {
        let text = serde_json::to_string(&expanded).map_err(|error| {
            Error::new(
                Failure::Engine,
                "scene.invalid_json",
                format!("cannot serialize scene: {error}"),
                "check the scene JSON",
            )
        })?;
        let scene = Scene::load_bytes(&label, &text, |rel| {
            std::fs::read(folder.join(rel)).map_err(|e| e.to_string())
        })?;
        if let Some(error) = Error::all(scene.check_in(folder)) {
            return Err(error);
        }
        return Ok(Loaded { scene, solved: None, made: BTreeMap::new() });
    }
    let unfolded = unfold_value(&expanded)?.in_folder(folder);
    let strikes = strikes()?;
    let surfaces = MeshSurfaceSampler::from_scene_value(folder, &unfolded.scene);
    let solved = unfolded.solve_with_surfaces(&strikes, Some(&surfaces))?;
    let surfaces = MeshSurfaceSampler::new(folder, solved.scene.models.clone());
    if let Some(error) = unfolded
        .check_with_surfaces(&solved, &strikes, Some(&surfaces))
        .into_error()
    {
        return Err(error);
    }
    if let Some(error) = Error::all(solved.scene.check_in(folder)) {
        return Err(error);
    }
    Ok(Loaded {
        scene: solved.scene,
        solved: Some(unfolded.counts()?),
        made: unfolded.made,
    })
}

/// A plain scene costs no second look: only what cannot be read as one may be a written one,
/// or a plain scene carrying `"preset"` entries to unfold first.
fn either(path: &Path) -> Result<Form, Error> {
    let error = match Scene::load_file(path) {
        Ok(scene) => return Ok(Form::Plain(Box::new(scene))),
        Err(error) => error,
    };
    let Some(text) = read(path) else {
        return Err(error);
    };
    match serde_json::from_str::<Value>(&text) {
        Ok(mut value) => {
            let had_presets = unfold_presets(&mut value)?;
            if is_written(&value) {
                let unfolded = if had_presets {
                    let expanded = serde_json::to_string_pretty(&value).unwrap_or(text);
                    unfold(&crate::commands::shown(path), &expanded)?
                } else {
                    unfold(&crate::commands::shown(path), &text)?
                };
                Ok(Form::Written(Box::new(unfolded.in_folder(folder_of(path)))))
            } else if had_presets {
                let folder = folder_of(path);
                let label = crate::commands::shown(path);
                let expanded = serde_json::to_string(&value).map_err(|e| {
                    Error::new(
                        Failure::Engine,
                        "scene.invalid_json",
                        e.to_string(),
                        "check the scene JSON",
                    )
                })?;
                let scene = Scene::load_bytes(&label, &expanded, |rel| {
                    std::fs::read(folder.join(rel)).map_err(|e| e.to_string())
                })?;
                Ok(Form::Plain(Box::new(scene)))
            } else {
                Err(error)
            }
        }
        Err(_) => Err(error),
    }
}

/// Refuses to change rows that the scene does not hold itself: those of a copy or a member, and
/// those that a script makes.
pub fn may_change_rows(path: &Path, object: &Built) -> Result<(), Error> {
    if let Some(scene) = read(path).and_then(|text| serde_json::from_str(&text).ok()) {
        rendom_parts::guard(&scene, &object.name)?;
    }
    if !object.made {
        return Ok(());
    }
    let (name, scene) = (&object.name, crate::commands::shown(path));
    Err(Error::new(
        Failure::Refused,
        "table.made",
        format!("a script makes the table of \"{name}\"; the next run would undo a change of its rows"),
        format!("change the script or its parameters, then: rendom table make {name} --scene {scene}"),
    ))
}

/// Computes the inclusive `[open, close]` sample-tick intervals for `frames` in `scene` under `time`.
///
/// Every sample tick evaluated by `Renderer` (`sample_tick(open, length, sample)`) for any frame in
/// `frames` lies inside the returned intervals, including open-shutter spans clipped at shot cuts.
pub fn frame_tick_intervals(
    scene: &Scene,
    time: &FilmTime,
    frames: impl IntoIterator<Item = u32>,
) -> Vec<(Tick, Tick)> {
    let mut intervals = Vec::new();
    for frame in frames {
        let open = time.rate.frame_to_tick(i64::from(frame));
        if open >= time.end {
            continue;
        }
        let close = match state_at(scene, &time.strikes, open) {
            Ok(first) => {
                let length = time.rate.shutter(i64::from(frame), first.shutter);
                let length = length.min(first.shot_end - open).max(Tick(0));
                if length.0 > 0 {
                    Tick(open.0 + length.0 - 1)
                } else {
                    open
                }
            }
            // Conservatively cover the full frame if state_at fails (e.g. out-of-shot), letting
            // Renderer::start report the exact error at draw time.
            Err(_) => {
                let next = time.rate.frame_to_tick(i64::from(frame) + 1);
                if next.0 > open.0 { Tick(next.0 - 1) } else { open }
            }
        };
        intervals.push((open, close));
    }
    intervals
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn old_authored_tracks_with_unknown_owners_open_with_warnings() {
        let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/first");
        let path = folder.join("scene.json");
        let mut data: Value = serde_json::from_str(include_str!("../../../tests/fixtures/first/scene.json")).unwrap();
        let time: FilmTime = serde_json::from_str(include_str!("../../../tests/fixtures/first/time.json")).unwrap();
        let keys = ["team.sharp", "s1.fade", "music.volume", "glwo.strength"];
        for key in keys {
            data["tracks"][key] = json!([{"at": 0.0, "value": 0.5}]);
        }
        let laid = Laid::of(&data, &path, &time.strikes).unwrap();
        let report = laid.check();
        assert!(report.errors.iter().all(|error| error.code != "look.unknown"));
        // This film has shaders of its own, which may read any channel.
        assert!(report.warnings.iter().all(|warning| warning.code != "look.unknown"));
        let mut plain = laid.solved.scene.clone();
        plain.film.distance = None;
        plain.looks.values_mut().for_each(|look| look.surface = None);
        let warnings = rendom_look::authored_track_warnings(&plain);
        assert_eq!(warnings.len(), keys.len());
        for key in keys {
            assert!(warnings.iter().any(|warning| warning.message.contains(key)
                && warning.next.starts_with("nearest names: ")), "{key}");
        }
        let snapshot = snapshot(&laid.solved.scene, &time, &folder, None).unwrap();
        assert!(snapshot.film().state_at(Tick(0)).is_ok());
    }

    #[test]
    fn frame_tick_intervals_match_closed_and_open_shutter_bounds() {
        use rendom_core::FrameRate;
        let make_scene = |shutter: f32, to_sec: f64| -> Scene {
            let text = serde_json::json!({
                "schema": "rendom.scene/1",
                "name": "t",
                "frame": [9, 16],
                "seed": 1,
                "objects": [],
                "looks": {},
                "shots": [{
                    "name": "s1",
                    "from": 0.0,
                    "to": to_sec,
                    "shutter": shutter,
                    "camera": [{ "at": 0.0, "pos": [0, -5, 1], "target": [0, 0, 1], "vfov": 40.0 }]
                }]
            })
            .to_string();
            Scene::load_bytes("t.json", &text, |_| Err("none".into())).unwrap()
        };
        let time = FilmTime {
            rate: FrameRate::new(24, 1).unwrap(),
            end: Tick(48_000),
            strikes: Strikes::default(),
        };
        // Closed shutter: [open, open]
        let closed = make_scene(0.0, 1.0);
        assert_eq!(frame_tick_intervals(&closed, &time, [0, 5]), vec![(Tick(0), Tick(0)), (Tick(10_000), Tick(10_000))]);
        // 50% shutter at 24 fps (frame = 2000 ticks -> length = 1000 -> samples in [open, open + 999])
        let half = make_scene(0.5, 1.0);
        assert_eq!(frame_tick_intervals(&half, &time, [0, 2]), vec![(Tick(0), Tick(999)), (Tick(4000), Tick(4999))]);
        // 100% shutter does NOT spill into next frame's start tick (samples lie in [open, open + 1999])
        let full = make_scene(1.0, 1.0);
        assert_eq!(frame_tick_intervals(&full, &time, [1]), vec![(Tick(2000), Tick(3999))]);
        // Shot cut at 0.05 s = 2400 ticks clips frame 1 (open=2000) shutter to [2000, 2399]
        let clipped = make_scene(1.0, 0.05);
        assert_eq!(frame_tick_intervals(&clipped, &time, [1]), vec![(Tick(2000), Tick(2399))]);
    }

    /// Every plain scene of the repository is read as ever, to the byte that its identity is made
    /// of, and nobody asks for its times.
    #[test]
    fn a_plain_scene_stays_what_it_was() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        for file in [
            "tests/fixtures/first/scene.json",
            "tests/fixtures/motion/motion.scene.json",
            "tests/fixtures/tower/tower.scene.json",
        ] {
            let path = root.join(file);
            let loaded = scene(&path, || panic!("a plain scene needs no strikes")).unwrap();
            let before = Scene::load_file(&path).unwrap();
            let bytes = |scene: &Scene| serde_json::to_vec(scene).unwrap();
            assert!(bytes(&loaded.scene) == bytes(&before), "{file}");
            let mut answer = json!({"scene": file});
            loaded.tell(&mut answer);
            assert_eq!(answer, json!({"scene": file}));
        }
    }
}
