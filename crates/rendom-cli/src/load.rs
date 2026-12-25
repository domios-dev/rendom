//! The one way a command reads a scene, in both its forms.
//!
//! A plain scene is read by `rendom_scene::Scene` as ever. A written one, with relations, parts,
//! repeats, camera wishes or tables that scripts make, is unfolded, solved and checked by
//! `rendom-parts` and `rendom-layout`, and is a plain scene from then on.

use rendom_core::{Error, Failure, Strikes};
use rendom_parts::{Counts, Unfolded, is_written, unfold};
use rendom_scene::{Build, Scene};
use serde_json::{Value, json};
use std::path::Path;

/// A scene that can be drawn.
pub struct Loaded {
    pub scene: Scene,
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
            return Ok(Loaded { scene: *scene, solved: None });
        }
        Form::Written(unfolded) => unfolded,
    };
    let strikes = strikes()?;
    let solved = unfolded.solve(&strikes)?;
    if let Some(error) = unfolded.check(&solved, &strikes).into_error() {
        return Err(error);
    }
    if let Some(error) = Error::all(solved.scene.check_in(folder_of(path))) {
        return Err(error);
    }
    Ok(Loaded {
        scene: solved.scene,
        solved: Some(unfolded.counts()?),
    })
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

/// A plain scene costs no second look: only what cannot be read as one may be a written one.
fn either(path: &Path) -> Result<Form, Error> {
    let error = match Scene::load_file(path) {
        Ok(scene) => return Ok(Form::Plain(Box::new(scene))),
        Err(error) => error,
    };
    let Some(text) = read(path) else {
        return Err(error);
    };
    match serde_json::from_str(&text) {
        Ok(value) if is_written(&value) => {
            let unfolded = unfold(&crate::commands::shown(path), &text)?;
            Ok(Form::Written(Box::new(unfolded.in_folder(folder_of(path)))))
        }
        _ => Err(error),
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Every plain scene of the repository is read as ever, to the byte that its identity is made
    /// of, and nobody asks for its times.
    #[test]
    fn a_plain_scene_stays_what_it_was() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        for file in [
            "tests/fixtures/first/scene.json",
            "films/motion/motion.scene.json",
            "films/tower/tower.scene.json",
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
