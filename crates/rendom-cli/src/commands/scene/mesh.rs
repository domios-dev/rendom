//! `rendom scene mesh add` and `show`: a glTF file as an object, and what is in such a file.

use super::change::{Made, keys_and_values, perform};
use crate::commands::words::Words;
use rendom_core::{Error, Failure};
use rendom_mesh::{Bytes, Mesh, Paint, digest, in_scene};
use rendom_scene::{other_spelling, path_fault};
use rendom_store::SceneOp;
use serde_json::{Map, Value, json};
use std::path::Path;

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
    if let Some(fault) = path_fault(&file) {
        return Err(Error::new(
            Failure::Refused,
            "mesh.file",
            format!("\"{file}\" {fault}"),
            "copy it into the film folder, with what lies beside it, and name it from there: meshes/oak.glb",
        ));
    }
    let file = other_spelling(folder, &file).unwrap_or(file);
    let mut bytes = Bytes::read(&folder.join(&file))?;
    bytes.name = file.clone();
    let mesh = Mesh::of(&bytes)?;
    let mut item = keys_and_values(name, &rest)?;
    if !item.contains_key("class") {
        item.insert("class".into(), json!("free"));
        item.entry("size_reason").or_insert_with(|| json!("the size of its mesh"));
    }
    item.insert("size".into(), json!(size(words, &mesh, asked)?));
    let about = about(&file, &bytes, &mesh);
    let mut build = json!({"kind": "mesh", "file": file, "digest": about["digest"]});
    if let Some(ticks) = about.get("ticks") {
        build["ticks"] = ticks.clone();
    }
    item.insert("build".into(), build);
    let op = SceneOp::Add {
        collection: "objects".into(),
        item: Value::Object(item),
    };
    perform("mesh add", words, false, |_| {
        Ok(Made {
            ops: vec![op.clone()],
            more: Map::from_iter([("mesh".to_owned(), about.clone())]),
            ..Made::default()
        })
    })
}
