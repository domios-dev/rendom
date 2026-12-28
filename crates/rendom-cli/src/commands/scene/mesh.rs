//! `rendom scene mesh add` and `show`: a glTF file as an object, and what is in such a file.

use super::change::{Made, keys_and_values, perform};
use crate::commands::words::Words;
use rendom_core::{Error, Failure};
use rendom_mesh::{Bytes, Mesh, Paint, digest, in_scene, neighbours};
use rendom_scene::{other_spelling, path_fault};
use rendom_store::SceneOp;
use serde_json::{Map, Value, json};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};

type Answer = Result<(Value, Vec<String>), Error>;

fn round(x: f32) -> f64 {
    (f64::from(x) * 1e4).round() / 1e4
}

/// Parts named in an answer; more are counted.
const MOST: usize = 40;

/// What a file holds, in the axes of the engine.
fn about(file: &str, bytes: &Bytes, mesh: &Mesh) -> Value {
    let picture = |paint: &Option<Paint>| {
        let picture = &mesh.pictures[paint.as_ref()?.picture as usize];
        Some(json!({"name": picture.name, "size": picture.size}))
    };
    let parts = mesh.parts.iter().take(MOST).map(|part| {
        let own = &mesh.materials[part.material as usize];
        let [long, node, material] = mesh.names(part);
        let mut about = json!({
            "names": [long, node, material],
            "triangles": part.count,
            "colour": own.colour[..3].iter().map(|x| round(*x)).collect::<Vec<_>>(),
            "roughness": round(own.rough),
        });
        let pictures = [
            ("metal", (own.metal > 0.0).then(|| json!(round(own.metal)))),
            ("glow", (own.glow != [0.0; 3]).then(|| json!(own.glow.map(round)))),
            ("cut_out", own.cut.map(|cut| json!(round(cut)))),
            ("colour_picture", picture(&own.colour_picture)),
            ("roughness_picture", picture(&own.rough_picture)),
            ("normal_picture", picture(&own.normal_picture.map(|(paint, _)| paint))),
            ("occlusion_picture", picture(&own.occlusion_picture.map(|(paint, _)| paint))),
            ("glow_picture", picture(&own.glow_picture)),
        ];
        for (name, value) in pictures {
            if let Some(value) = value {
                about[name] = value;
            }
        }
        about
    });
    let mut all = json!({
        "file": file,
        "digest": digest(bytes),
        "bytes": bytes.file.len() + bytes.beside.values().map(Vec::len).sum::<usize>(),
        "triangles": mesh.triangles.len(),
        "size": mesh.size().map(round),
        "parts": parts.collect::<Vec<_>>(),
        "ignored": mesh.ignored,
    });
    if !mesh.moments.is_empty() {
        all["ticks"] = json!(mesh.ticks());
    }
    if let Some(skel) = &mesh.skeleton {
        all["bones"] = json!(skel.joints.len());
        if !skel.clips.is_empty() {
            all["clips"] = json!(
                skel.clips
                    .iter()
                    .map(|c| json!({"name": c.name, "seconds": round(c.duration)}))
                    .collect::<Vec<_>>()
            );
        }
    }
    if mesh.parts.len() > MOST {
        all["more_parts"] = json!(mesh.parts.len() - MOST);
    }
    all
}

pub fn show(words: &Words) -> Answer {
    let [file] = words.exactly("one .glb or .gltf file")?;
    let bytes = Bytes::read(Path::new(file))?;
    let mesh = Mesh::of(&bytes)?;
    let name = Path::new(file).file_stem().map_or("mesh".into(), |name| in_scene(&name.to_string_lossy()));
    let high = round(mesh.size()[2]);
    let next = format!("rendom scene mesh add {name} {file} height={high} on=ground --by NAME");
    Ok((about(file, &bytes, &mesh), vec![next]))
}

/// The size in metres: as in the file, or grown evenly so that one side has the asked length.
fn size(words: &Words, mesh: &Mesh, asked: Option<(usize, f32)>) -> Result<[f64; 3], Error> {
    let own = mesh.size();
    let by = match asked {
        None => 1.0,
        Some((side, long)) if own[side] > 0.0 => long / own[side],
        Some(_) => return Err(words.wrong("the mesh is flat in that direction; give another side")),
    };
    // a thing without any thickness gets a tenth of a millimetre, for every object has a size
    let size = own.map(|x| round(x * by).max(1e-4));
    match size.iter().all(|x| *x < 1e5) {
        true => Ok(size),
        false => Err(words.wrong(format!("{size:?} metres; give height=, width= or depth= in metres"))),
    }
}

fn refused(message: String, next: impl Into<String>) -> Error {
    Error::new(Failure::Refused, "mesh.file", message, next)
}

/// A mesh that lies outside the film folder comes into it: a film can be moved and drawn elsewhere only with all it names.
struct Coming {
    /// Where the scene finds it, from the film folder.
    file: String,
    /// Each file by its place in the film folder.
    files: Vec<(String, Vec<u8>)>,
    /// What this command has made, folders before what lies in them.
    made: Vec<PathBuf>,
}

impl Coming {
    /// Into `meshes/`; one that names others gets a folder of its own there, for many call theirs `scene.bin`.
    fn new(bytes: &Bytes, from: &Path) -> Result<Self, Error> {
        let name = from.file_name().map(|name| name.to_string_lossy().into_owned()).unwrap_or_default();
        let beside = neighbours(bytes)?;
        let folder = match from.file_stem() {
            Some(stem) if !beside.is_empty() => format!("meshes/{}", stem.to_string_lossy()),
            _ => "meshes".to_owned(),
        };
        let file = format!("{folder}/{name}");
        let mut files = vec![(file.clone(), bytes.file.clone())];
        for own in beside {
            // `./scene.bin` is `scene.bin`
            let parts: Vec<&str> = own.path.split(['/', '\\']).filter(|part| *part != ".").collect();
            let path = parts.join("/");
            if let Some(fault) = path_fault(&path) {
                return Err(refused(
                    format!("\"{}\" names \"{}\", which {fault}", bytes.name, own.path),
                    "export one .glb, which carries everything itself",
                ));
            }
            files.push((format!("{folder}/{path}"), bytes.beside[&own.text].clone()));
        }
        Ok(Self { file, files, made: Vec::new() })
    }

    /// Never over a file with other content; one with the same is taken as it is.
    fn check(&self, film: &Path) -> Result<(), Error> {
        for (place, own) in &self.files {
            match std::fs::read(film.join(place)) {
                Ok(there) if there == *own => {}
                Err(error) if error.kind() == ErrorKind::NotFound => {}
                Ok(_) => {
                    return Err(refused(
                        format!("the film has another \"{place}\" already, and it stays"),
                        "give the new file another name, or, if the film's own is meant, name that one",
                    ));
                }
                Err(error) => return Err(refused(format!("cannot read \"{place}\" of the film: {error}"), "look at what lies there")),
            }
        }
        Ok(())
    }

    fn copy(&mut self, film: &Path) -> Result<(), Error> {
        self.check(film)?;
        let done = self.write(film);
        done.map_err(|(place, error)| {
            self.take_back();
            refused(format!("cannot copy to \"{place}\": {error}"), "look whether the disk is full or the folder closed")
        })
    }

    fn write(&mut self, film: &Path) -> Result<(), (String, std::io::Error)> {
        for (place, own) in &self.files {
            let fault = |error| (place.clone(), error);
            let path = film.join(place);
            let folders: Vec<&Path> = path.ancestors().skip(1).take_while(|folder| *folder != film).collect();
            for folder in folders.into_iter().rev() {
                match std::fs::create_dir(folder) {
                    Ok(()) => self.made.push(folder.to_owned()),
                    Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
                    Err(error) => return Err(fault(error)),
                }
            }
            // `create_new`: whatever has come there since the check stays
            match std::fs::File::create_new(&path) {
                Ok(mut file) => {
                    self.made.push(path.clone());
                    file.write_all(own).and_then(|()| file.sync_all()).map_err(fault)?;
                }
                Err(error) if error.kind() == ErrorKind::AlreadyExists && std::fs::read(&path).is_ok_and(|there| there == *own) => {}
                Err(error) => return Err(fault(error)),
            }
        }
        Ok(())
    }

    /// The scene did not take the mesh: what this command made goes, and nothing else. A folder goes only if it is empty.
    fn take_back(&mut self) {
        for path in self.made.drain(..).rev() {
            let gone = if path.is_dir() { std::fs::remove_dir(&path) } else { std::fs::remove_file(&path) };
            gone.ok();
        }
    }
}

/// The mesh the words mean: in the film folder by its place there, or, outside of it, where it comes from.
fn found(film: &Path, file: &str) -> Result<(String, Option<PathBuf>), Error> {
    let from_film = film.join(file);
    if path_fault(file).is_none() && from_film.is_file() {
        return Ok((other_spelling(film, file).unwrap_or_else(|| file.to_owned()), None));
    }
    let here = PathBuf::from(file);
    let Some(from) = [from_film, here].into_iter().find(|path| path.is_file()) else {
        return Err(refused(
            format!("there is no \"{file}\", neither from the folder of the scene nor from here"),
            "check the path; a file from elsewhere is copied into meshes/ of the film",
        ));
    };
    // the film's own file by its full path
    let film = if film.as_os_str().is_empty() { Path::new(".") } else { film };
    if let (Ok(film), Ok(real)) = (film.canonicalize(), from.canonicalize())
        && let Ok(own) = real.strip_prefix(&film)
    {
        return Ok((own.to_string_lossy().replace('\\', "/"), None));
    }
    Ok((file.to_owned(), Some(from)))
}

pub fn add(words: &Words) -> Answer {
    let [name, file, pairs @ ..] = &words.plain[..] else {
        return Err(words.wrong("give a name and a .glb or .gltf file"));
    };
    let (mut asked, mut rest) = (None, Vec::new());
    for pair in pairs {
        let (key, value) = pair.split_once('=').ok_or_else(|| words.wrong(format!("\"{pair}\" is not KEY=VALUE")))?;
        let side = ["width", "depth", "height"].iter().position(|side| *side == key);
        match (side, key) {
            (Some(_), _) if asked.is_some() => {
                return Err(words.wrong("give one of width, depth and height; the others follow, so nothing is stretched"));
            }
            (Some(side), _) => {
                let long = value.parse::<f32>().ok().filter(|x| x.is_finite() && *x > 0.0);
                asked = Some((side, long.ok_or_else(|| words.wrong(format!("{key}={value}: give metres")))?));
            }
            (_, "size" | "build") => {
                return Err(words.wrong(format!("{key} follows from the file; give height, width or depth")));
            }
            _ => rest.push(pair.clone()),
        }
    }
    let scene = words.scene();
    let folder = scene.parent().unwrap_or(Path::new("."));
    let file = file.replace('\\', "/");
    let (mut file, from) = found(folder, &file)?;
    let mut bytes = Bytes::read(&from.clone().unwrap_or_else(|| folder.join(&file)))?;
    bytes.name = file.clone();
    let mesh = Mesh::of(&bytes)?;
    let mut coming = from.map(|from| Coming::new(&bytes, &from)).transpose()?;
    if let Some(coming) = &coming {
        file = coming.file.clone();
    }
    let mut item = keys_and_values(name, &rest)?;
    if !item.contains_key("class") {
        item.insert("class".into(), json!("free"));
        item.entry("size_reason").or_insert_with(|| json!("the size of its mesh"));
    }
    item.insert("size".into(), json!(size(words, &mesh, asked)?));
    let mut about = about(&file, &bytes, &mesh);
    if mesh.moments.is_empty() && mesh.skeleton.is_none()
        && let Some(warning) = rendom_model::hard_edges(&mesh).warning()
    {
        about["edge_warning"] = json!(warning);
    }
    let mut build = json!({"kind": "mesh", "file": file, "digest": about["digest"]});
    if let Some(ticks) = about.get("ticks") {
        build["ticks"] = ticks.clone();
    }
    item.insert("build".into(), build);
    let op = SceneOp::Add {
        collection: "objects".into(),
        item: Value::Object(item),
    };
    let mut more = Map::from_iter([("mesh".to_owned(), about)]);
    if let Some(coming) = &mut coming {
        let places: Vec<&String> = coming.files.iter().map(|(place, _)| place).collect();
        more.insert("copied".to_owned(), json!(places));
        match words.has("--dry-run") {
            true => coming.check(folder)?,
            false => coming.copy(folder)?,
        }
    }
    let answer = perform("mesh add", words, false, |_| {
        Ok(Made {
            ops: vec![op.clone()],
            more: more.clone(),
            ..Made::default()
        })
    });
    if let (Err(_), Some(coming)) = (&answer, &mut coming) {
        coming.take_back();
    }
    answer
}
