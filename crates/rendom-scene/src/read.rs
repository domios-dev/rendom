//! Reading scene and external table JSON files with line-accurate error locations.

use crate::check::{check_located, path_fault};
use crate::scene::{Build, Ease, Scene, TABLE_SCHEMA, TableFile, Track, TrackKey};
use rendom_core::{Digest, Error, Failure, Name, Shape, Table, Tick, When};
use serde_json::error::Category;
use std::cell::OnceCell;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::{Arc, Mutex};

/// Keys belonging to `rendom-layout` relations rather than a plain scene.
pub const OBJECT_RELATION_KEYS: &[&str] = &[
    "on", "lift", "left_of", "right_of", "front_of", "behind", "gap", "align", "inside", "screen",
    "aside",
];
const GROUP_RELATION_KEYS: &[&str] = &["centre_x", "center_x"];
const CAMERA_WISH_KEYS: &[&str] = &["want", "eye_z", "round"];

const ROOT_KEYS: &[&str] = &[
    "schema", "name", "frame", "seed", "speed", "wind", "film", "objects", "models", "groups", "looks",
    "tracks", "links", "light_zones", "acts", "scripts", "sound", "sounds", "buses", "rooms", "shots",
];
const OBJECT_KEYS: &[&str] = &[
    "name",
    "class",
    "size",
    "size_reason",
    "at",
    "yaw",
    "pitch",
    "roll",
    "seen",
    "casts",
    "hidden",
    "keys",
    "look",
    "build",
];
const GROUP_KEYS: &[&str] = &["name", "members", "scale"];
const SHOT_KEYS: &[&str] = &["name", "from", "to", "shutter", "path", "camera"];
const CAMERA_KEY_KEYS: &[&str] = &[
    "at", "ease", "corner", "pos", "target", "vfov", "focus", "aperture", "shift",
];
const TRACK_KEY_KEYS: &[&str] = &["at", "value", "ease"];
const LOOK_KEYS: &[&str] = &["kind", "surface", "lights", "behind", "picture", "light_mode", "values"];
const FILM_KEYS: &[&str] = &[
    "rules",
    "distance",
    "light",
    "air",
    "fog_ground",
    "forest",
    "picture",
    "picture_values",
    "picture_spared",
    "picture_strokes",
    "shapes",
    "operators",
];

fn refused(code: &str, message: String, next: &str) -> Error {
    Error::new(Failure::Refused, code, message, next)
}

/// Some Windows editors put a byte order mark in front of a text. It says nothing.
fn without_mark(text: &str) -> &str {
    text.trim_start_matches('\u{feff}')
}

pub(crate) fn read_table_file(file: &str, text: &str) -> Result<TableFile, Error> {
    let text = without_mark(text);
    let table: TableFile = serde_json::from_str(text).map_err(|error| {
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
    let schema_bad = table.schema != TABLE_SCHEMA;
    let maker_bad = table.maker.script.trim().is_empty();
    if !schema_bad && !maker_bad {
        return Ok(table);
    }
    let lines = Lines::of(text);
    let line_of = |path: &str| lines.get(path).copied().unwrap_or(1);
    let mut errors = Vec::new();
    if schema_bad {
        errors.push(
            refused(
                "table.schema",
                format!(
                    "table schema \"{}\" is not \"{TABLE_SCHEMA}\"",
                    table.schema
                ),
                "write \"schema\": \"rendom.table/1\" or regenerate the table",
            )
            .at(file, line_of("/schema")),
        );
    }
    if maker_bad {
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

pub(crate) fn read_table_bytes(file: &str, bytes: &[u8]) -> Result<TableFile, Error> {
    if crate::table_bin::is_rtab(file, bytes) {
        return crate::table_bin::decode_rtab(file, bytes);
    }
    let text = std::str::from_utf8(bytes).map_err(|_| {
        refused(
            "table.damaged",
            format!("table file \"{file}\" is neither a valid .rtab file nor UTF-8 JSON"),
            "regenerate the table file or convert it again with `rendom table convert`",
        )
        .at(file, 1)
    })?;
    read_table_file(file, text)
}

/// The shapes of an object stand in its table file or in the scene, never in both: nobody could tell which ones count.
pub fn shapes_twice(object: &str, rel: &str, file: &[Shape], scene: usize) -> Option<Error> {
    (scene > 0 && !file.is_empty()).then(|| {
        refused(
            "table.shapes_twice",
            format!(
                "object \"{object}\" has {scene} shapes in the scene and {} in its table \"{rel}\"",
                file.len()
            ),
            "take \"shapes\" out of the build, or name a table without shapes",
        )
    })
}

/// Tables that a program which stays open has read, by the digest of their file.
static KEPT: Mutex<Option<HashMap<Digest, Arc<TableFile>>>> = Mutex::new(None);

/// From now on a table file that has not changed is read once. For a program that reads the same scene again and again.
pub fn keep_tables() {
    KEPT.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default();
}

/// So many files are kept; then all go, and those in use come back with the next reading.
const MOST_KEPT: usize = 1024;

fn read_kept(rel: &str, bytes: &[u8], digest: Option<Digest>) -> Result<TableFile, Error> {
    let kept = || KEPT.lock().unwrap_or_else(|e| e.into_inner());
    if kept().is_none() {
        return TableFile::read_bytes(rel, bytes);
    }
    let digest = digest.unwrap_or_else(|| Digest::of(bytes));
    let there = kept().as_ref().and_then(|kept| kept.get(&digest).cloned());
    if let Some(table) = there {
        return Ok((*table).clone());
    }
    let table = TableFile::read_bytes(rel, bytes)?;
    if let Some(kept) = kept().as_mut() {
        if kept.len() >= MOST_KEPT {
            kept.clear();
        }
        kept.insert(digest, Arc::new(table.clone()));
    }
    Ok(table)
}

/// Reads the table file `rel` that `object` of the scene `file` refers to, and refuses it if it is
/// not there or is not the one with this digest. Everything that loads tables goes through here.
pub fn read_table_ref(
    object: &str,
    file: &str,
    rel: &str,
    digest: Option<Digest>,
    read: &mut dyn FnMut(&str) -> Result<Vec<u8>, String>,
) -> Result<TableFile, Error> {
    let bytes = read(rel).map_err(|reason| {
        Error::new(
            Failure::NotFound,
            "table.missing",
            format!("cannot read table file \"{rel}\" for object \"{object}\": {reason}"),
            format!("generate or restore \"{rel}\", or check the path in {file}"),
        )
    })?;
    if let Some(expected) = digest {
        let actual = Digest::of(&bytes);
        if actual != expected {
            return Err(refused(
                "table.digest_mismatch",
                format!("table file \"{rel}\" has digest {actual}, but {file} expects {expected}"),
                &format!("restore the matching table file for {expected}, or regenerate the scene"),
            ));
        }
    }
    // only a digest that was compared stands for these bytes
    read_kept(rel, &bytes, digest)
}

pub(crate) fn load_scene(
    file: &str,
    text: &str,
    mut read_file: Option<&mut dyn FnMut(&str) -> Result<Vec<u8>, String>>,
    folder: Option<&Path>,
) -> Result<Scene, Error> {
    let text = without_mark(text);
    let mut value: serde_json::Value = serde_json::from_str(text).map_err(|error| {
        refused(
            "scene.invalid_json",
            error.to_string(),
            "correct this line; docs/ARCHITECTURE.md, section 11, shows the form",
        )
        .at(file, error.line() as u32)
    })?;
    let lines = Lines::of(text);

    let mut pre_errors = check_raw_value(file, &value, &lines);
    let mut table_sources: BTreeMap<String, String> = BTreeMap::new();
    let mut external_tables: BTreeMap<String, (Table, Vec<Shape>)> = BTreeMap::new();
    let mut resolved_any = false;

    {
        for (obj_path, obj_val) in written_objects(&mut value) {
            let table_path = format!("{obj_path}/build/table");
            let line = || {
                let own = lines.get(&table_path).or_else(|| lines.get(&obj_path));
                own.copied().unwrap_or(1)
            };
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
                Some("pieces" | "points" | "copies")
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
                        .at(file, line()),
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
                    .at(file, line()),
                );
                continue;
            };
            if let Some(fault) = path_fault(rel) {
                pre_errors.push(
                    refused(
                        "table.invalid_path",
                        format!(
                            "object \"{label}\" table path \"{rel}\" {fault}: it must be a non-empty relative path inside the film folder"
                        ),
                        "write a relative path such as \"tables/tower_wall.5a46bf0d.json\"",
                    )
                    .at(file, line()),
                );
                continue;
            }
            let expected_digest = match table_obj.get("digest") {
                None => None,
                Some(v) => match v.as_str() {
                    Some(s) => match Digest::try_from(s.to_owned()) {
                        Ok(d) => Some(d),
                        Err(err) => {
                            pre_errors.push(err.at(file, line()));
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
                            .at(file, line()),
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
                    .at(file, line()),
                );
                continue;
            };
            match read_table_ref(&label, file, &rel, expected_digest, reader) {
                Err(error) => {
                    let placed = |error: Error| match error.place {
                        None => error.at(file, line()),
                        Some(_) => error,
                    };
                    pre_errors.push(placed(Error {
                        more: Vec::new(),
                        ..error.clone()
                    }));
                    pre_errors.extend(error.more);
                }
                Ok(tf) => {
                    let own = build.get("shapes").and_then(|v| v.as_array());
                    if let Some(error) = shapes_twice(&label, &rel, &tf.shapes, own.map_or(0, Vec::len)) {
                        pre_errors.push(error.at(file, line()));
                    }
                    build.insert(
                        "table".to_owned(),
                        serde_json::Value::Object(serde_json::Map::new()),
                    );
                    external_tables.insert(obj_path.clone(), (tf.columns, tf.shapes));
                    table_sources.insert(obj_path, rel);
                    resolved_any = true;
                }
            }
        }
    }

    if let Some(error) = Error::all(pre_errors) {
        return Err(error);
    }

    let mut scene: Scene = if resolved_any {
        // Fast path for scenes with thousands of tracks: pull `"tracks"` out before `from_value`
        // so valid numeric tracks avoid serde's `Value` Deserializer overhead (~15 ms on 10k tracks).
        let fast_tracks = try_take_fast_tracks(&mut value);
        let mut scene: Scene = serde_json::from_value(value).map_err(|error| {
            let message = error.to_string();
            let code = match error.classify() {
                Category::Data if message.starts_with("sound.two_starts") => "sound.two_starts",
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
        })?;
        if let Some(tracks) = fast_tracks {
            scene.tracks = tracks;
        }
        scene
    } else {
        serde_json::from_str(text).map_err(|error| {
            let message = error.to_string();
            let code = match error.classify() {
                Category::Data if message.starts_with("sound.two_starts") => "sound.two_starts",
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
    let Scene {
        objects, models, ..
    } = &mut scene;
    let named = models.iter_mut().flat_map(|(name, objects)| {
        let objects = objects.iter_mut().enumerate();
        objects.map(move |(i, object)| (format!("/models/{name}/{i}"), object))
    });
    let objects = objects.iter_mut().enumerate();
    let all = objects.map(|(i, object)| (format!("/objects/{i}"), object));
    for (path, object) in all.chain(named) {
        let Some((table, own)) = external_tables.remove(&path) else {
            continue;
        };
        match &mut object.build {
            Build::Pieces { table: slot, shapes, .. } => {
                *slot = table;
                if !own.is_empty() {
                    *shapes = own;
                }
            }
            Build::Points { table: slot, .. } | Build::Copies { table: slot, .. } => *slot = table,
            _ => {}
        }
    }
    scene.settle();
    let errors = check_located(&scene, Some((file, &lines)), &table_sources, folder);
    Error::all(errors).map_or(Ok(scene), Err)
}

/// Fast direct conversion of `"tracks"` from `serde_json::Value` when every key has standard
/// numeric `at`/`value` and optional ease. Returns `None` (leaving `"tracks"` untouched for
/// `serde_json::from_value`) if any track uses strike expressions or fails validation, preserving
/// identical diagnostics.
fn try_take_fast_tracks(root: &mut serde_json::Value) -> Option<BTreeMap<Name, Track>> {
    let map = root.as_object_mut()?;
    let tracks_val = map.get("tracks")?.as_object()?;
    if tracks_val.is_empty() {
        return None;
    }
    let mut out = BTreeMap::new();
    for (name_str, val) in tracks_val {
        let name = Name::new(name_str).ok()?;
        let arr = val.as_array()?;
        let mut keys = Vec::with_capacity(arr.len());
        for item in arr {
            let obj = item.as_object()?;
            let at_val = obj.get("at")?;
            let at = if let Some(sec) = at_val.as_f64() {
                if !sec.is_finite() {
                    return None;
                }
                When::tick(Tick::from_seconds(sec))
            } else if let Some(s) = at_val.as_str() {
                When::parse(s).ok()?
            } else {
                return None;
            };
            let v = obj.get("value")?.as_f64()?;
            if !v.is_finite() {
                return None;
            }
            let ease = match obj.get("ease") {
                None => Ease::default(),
                Some(e) => match e.as_str()? {
                    "line" => Ease::Line,
                    "hold" => Ease::Hold,
                    "smooth" => Ease::Smooth,
                    "in" => Ease::In,
                    "out" | "stop" => Ease::Out,
                    "spline" => Ease::Spline,
                    _ => return None,
                },
            };
            if obj.len() != 2 + usize::from(obj.contains_key("ease")) {
                return None;
            }
            keys.push(TrackKey {
                at,
                value: v as f32,
                ease,
            });
        }
        out.insert(name, Track { keys });
    }
    map.remove("tracks");
    Some(out)
}

/// Every object of the text with its path, those of the models too.
fn written_objects(value: &mut serde_json::Value) -> Vec<(String, &mut serde_json::Value)> {
    let mut all = Vec::new();
    let Some(root) = value.as_object_mut() else {
        return all;
    };
    for (key, value) in root {
        match key.as_str() {
            "objects" => {
                let list = value.as_array_mut().into_iter().flatten().enumerate();
                all.extend(list.map(|(i, object)| (format!("/objects/{i}"), object)));
            }
            "models" => {
                for (name, list) in value.as_object_mut().into_iter().flatten() {
                    let list = list.as_array_mut().into_iter().flatten().enumerate();
                    all.extend(list.map(|(i, object)| (format!("/models/{name}/{i}"), object)));
                }
            }
            _ => {}
        }
    }
    all
}

/// Checks raw JSON for unsolved layout/camera-wish keys and unknown keys, reporting all of them
/// with their exact file and line number in a single pass.
fn check_raw_value(
    file: &str,
    value: &serde_json::Value,
    lines: &Lines,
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

    let models = root.get("models").and_then(|v| v.as_object());
    let models = models.into_iter().flatten();
    let models = models.map(|(name, list)| (format!("/models/{name}"), list));
    let objects = root
        .get("objects")
        .map(|list| ("/objects".to_owned(), list));
    for (list, objects) in objects.into_iter().chain(models) {
        for (i, obj_val) in objects.as_array().into_iter().flatten().enumerate() {
            let obj_path = format!("{list}/{i}");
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
            let Some(arr) = track_val.as_array() else {
                continue;
            };
            for (k, key_val) in arr.iter().enumerate() {
                let Some(obj) = key_val.as_object() else {
                    continue;
                };
                for key in obj.keys() {
                    if !TRACK_KEY_KEYS.contains(&key.as_str()) {
                        let kp = format!("/tracks/{name}/{k}");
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

/// The lines of a text by the path of what stands there. Only a fault asks for them, and most scenes have none.
pub(crate) struct Lines<'a> {
    text: &'a str,
    known: OnceCell<BTreeMap<String, u32>>,
}

impl<'a> Lines<'a> {
    fn of(text: &'a str) -> Self {
        Self { text, known: OnceCell::new() }
    }

    pub fn get(&self, path: &str) -> Option<&u32> {
        self.known.get_or_init(|| scan_json_lines(self.text)).get(path)
    }
}

/// Scans valid JSON text to record the 1-based line number of every JSON path up to depth 5,
/// enough to locate root fields, objects, groups, looks, tracks, shots, builds and camera keys.
pub(crate) fn scan_json_lines(text: &str) -> BTreeMap<String, u32> {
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
                                self.pos = (self.pos + 4).min(self.bytes.len());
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
                        if key == "columns" || (key == "table" && depth >= 1) {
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

#[cfg(test)]
mod known_keys {
    use super::*;

    /// The lists of this file say what the types say. A new field that is missing here is refused in a film's scene.
    #[test]
    fn the_lists_are_the_fields_of_the_types() {
        fn fields<T: serde::de::DeserializeOwned>() -> Vec<String> {
            let said = serde_json::from_str::<T>(r#"{"nobody_knows_this": 0}"#).err().unwrap().to_string();
            let (_, known) = said.split_once("expected").unwrap();
            known.split('`').skip(1).step_by(2).map(str::to_owned).collect()
        }
        for (of, list, fields) in [
            ("scene", ROOT_KEYS, fields::<Scene>()),
            ("object", OBJECT_KEYS, fields::<crate::scene::Object>()),
            ("group", GROUP_KEYS, fields::<crate::scene::Group>()),
            ("look", LOOK_KEYS, fields::<crate::scene::Look>()),
            ("film", FILM_KEYS, fields::<crate::scene::Film>()),
            ("shot", SHOT_KEYS, fields::<crate::scene::Shot>()),
        ] {
            let sorted = |mut all: Vec<String>| { all.sort(); all };
            assert_eq!(sorted(list.iter().map(|k| k.to_string()).collect()), sorted(fields), "{of}");
        }
    }
}
