//! `rendom scene retarget show|set|rm`: inspect and manage live `build.retarget` on rigged meshes.

use super::change::{Made, perform, sections};
use crate::commands::words::{Words, of_store};
use rendom_core::{Error, Failure};
use rendom_layout::nearest_names;
use rendom_mesh::{Bytes, Mesh, RetargetMap, RetargetSession};
use rendom_store::SceneStore;
use serde_json::{Map, Value, json};
use std::path::Path;

type Answer = Result<(Value, Vec<String>), Error>;

pub fn run(words: &Words) -> Answer {
    let Some(verb) = words.plain.first().map(String::as_str) else {
        return Err(words.wrong("give a verb: show, set, or rm"));
    };
    let rest = &words.plain[1..];
    match verb {
        "show" => show(words, rest),
        "set" => set(words, rest),
        "rm" => rm(words, rest),
        other => Err(words.wrong(format!(
            "unknown retarget verb \"{other}\"; expected show, set, or rm"
        ))),
    }
}

fn find_object_index(scene: &Value, name: &str) -> Result<usize, Error> {
    let objects = scene["objects"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    if let Some(idx) = objects.iter().position(|o| o["name"].as_str() == Some(name)) {
        return Ok(idx);
    }
    let known: Vec<&str> = objects.iter().filter_map(|o| o["name"].as_str()).collect();
    let near = nearest_names(name, known.iter().copied(), 3);
    let hint = if near.is_empty() {
        "rendom scene show".to_owned()
    } else {
        format!("nearest objects: {}; run rendom scene show", near.join(", "))
    };
    Err(Error::new(
        Failure::NotFound,
        "scene.unknown_name",
        format!("no object \"{name}\""),
        hint,
    ))
}

fn scene_folder(scene_path: &Path) -> &Path {
    scene_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

fn load_object_mesh(scene_path: &Path, object: &Value, obj_name: &str) -> Result<(String, Mesh), Error> {
    let build = &object["build"];
    if build["kind"].as_str() != Some("mesh") {
        return Err(Error::new(
            Failure::Refused,
            "retarget.no_skeleton",
            format!("object \"{obj_name}\" is not a mesh (build.kind is {})", build["kind"]),
            "add a rigged .glb/.gltf mesh with `rendom scene mesh add`",
        ));
    }
    let file = build["file"].as_str().ok_or_else(|| {
        Error::new(
            Failure::Refused,
            "mesh.file",
            format!("mesh object \"{obj_name}\" has no build.file"),
            "check the object's build in scene.json",
        )
    })?;
    let mut bytes = Bytes::read(&scene_folder(scene_path).join(file))?;
    bytes.name = file.to_owned();
    let mesh = Mesh::of(&bytes)?;
    Ok((file.to_owned(), mesh))
}

fn show(words: &Words, rest: &[String]) -> Answer {
    let [obj_name] = rest else {
        return Err(words.wrong("usage: rendom scene retarget show OBJECT [--scene FILE]"));
    };
    let path = words.scene();
    let store = SceneStore::open(path.clone());
    let (rev, scene) = store.load().map_err(of_store)?;
    let idx = find_object_index(&scene, obj_name)?;
    let object = &scene["objects"][idx];
    let (file, mesh) = load_object_mesh(&path, object, obj_name)?;
    let retarget = object["build"].get("retarget").cloned().unwrap_or(Value::Null);
    let (bones, own_clips): (Vec<String>, Vec<String>) = match &mesh.skeleton {
        Some(skel) => (
            skel.bone_names().into_iter().map(str::to_owned).collect(),
            skel.clips.iter().map(|c| c.name.clone()).collect(),
        ),
        None => (Vec::new(), Vec::new()),
    };
    let mut data = json!({
        "object": obj_name,
        "file": file,
        "rev": rev,
        "has_skeleton": mesh.skeleton.is_some(),
        "bones": bones,
        "clips": own_clips,
        "retarget": retarget,
    });
    if mesh.skeleton.is_none() {
        data["note"] = json!("this mesh has no skeleton");
    }
    let next = vec![format!(
        "rendom scene retarget set {obj_name} from=meshes/hero.glb clip=walk --by NAME"
    )];
    Ok((data, next))
}

fn set(words: &Words, rest: &[String]) -> Answer {
    let [obj_name, pairs @ ..] = rest else {
        return Err(words.wrong(
            "usage: rendom scene retarget set OBJECT from=SRC.glb clip=CLIP [map=MAP.json] --by NAME",
        ));
    };
    if pairs.is_empty() {
        return Err(words.wrong(
            "usage: rendom scene retarget set OBJECT from=SRC.glb clip=CLIP [map=MAP.json] --by NAME",
        ));
    }

    let mut from: Option<String> = None;
    let mut clip: Option<String> = None;
    let mut map_file: Option<String> = None;

    for pair in pairs {
        let Some((k, v)) = pair.split_once('=') else {
            return Err(words.wrong(format!("\"{pair}\" is not KEY=VALUE")));
        };
        match k {
            "from" => from = Some(v.to_owned()),
            "clip" => clip = Some(v.to_owned()),
            "map" => map_file = Some(v.to_owned()),
            _ => {
                return Err(words.wrong(format!(
                    "unknown key \"{k}\"; allowed: from, clip, map"
                )));
            }
        }
    }

    let from_s = from.ok_or_else(|| words.wrong("missing from=SRC.glb"))?;
    let clip_s = clip.ok_or_else(|| words.wrong("missing clip=CLIP"))?;

    let scene_path = words.scene();
    perform("retarget", words, false, |scene| {
        let idx = find_object_index(scene, obj_name)?;
        let (_, tgt_mesh) = load_object_mesh(&scene_path, &scene["objects"][idx], obj_name)?;
        let Some(tgt_skel) = tgt_mesh.skeleton.as_ref() else {
            return Err(Error::new(
                Failure::Refused,
                "retarget.no_skeleton",
                format!("mesh of \"{obj_name}\" has no skeleton"),
                "attach live retarget only to a rigged .glb/.gltf mesh with a skin",
            ));
        };

        let folder = scene_folder(&scene_path);
        let mut src_bytes = Bytes::read(&folder.join(&from_s))?;
        src_bytes.name = from_s.clone();
        let src_mesh = Mesh::of(&src_bytes)?;
        let Some(src_skel) = src_mesh.skeleton.as_ref() else {
            return Err(Error::new(
                Failure::Refused,
                "retarget.no_skeleton",
                format!("source mesh \"{from_s}\" has no skeleton"),
                "set from= to a rigged .glb/.gltf mesh with animation clips",
            ));
        };
        let clip_idx = src_skel.clip_index(&clip_s).ok_or_else(|| {
            let available: Vec<&str> = src_skel.clips.iter().map(|c| c.name.as_str()).collect();
            let near = nearest_names(&clip_s, available.iter().copied(), 3);
            let hint = if near.is_empty() {
                format!("available clips: {}", available.join(", "))
            } else {
                format!("nearest clips: {}", near.join(", "))
            };
            Error::new(
                Failure::NotFound,
                "retarget.unknown_clip",
                format!("source \"{from_s}\" has no clip \"{clip_s}\""),
                hint,
            )
        })?;

        let map = match &map_file {
            Some(mf) => {
                let text = std::fs::read_to_string(folder.join(mf)).map_err(|e| {
                    Error::new(
                        Failure::NotFound,
                        "retarget.invalid",
                        format!("cannot read retarget map \"{mf}\": {e}"),
                        "generate a map with `rendom retarget map SRC.glb TGT.glb --out map.json`",
                    )
                })?;
                RetargetMap::from_json(&text)?
            }
            None => RetargetMap::build(src_skel, tgt_skel, None)?,
        };
        // Validate full session construction (checks all bones exist in both skeletons).
        let _ = RetargetSession::with_target_triangles(
            src_skel.clone(), tgt_skel.clone(), &map, clip_idx, &tgt_mesh.triangles,
        )?;

        let mut entry = Map::new();
        entry.insert("from".into(), json!(from_s));
        entry.insert("clip".into(), json!(clip_s));
        if let Some(mf) = &map_file {
            entry.insert("map".into(), json!(mf));
        }

        let mut after = scene.clone();
        let build = after["objects"][idx]["build"]
            .as_object_mut()
            .expect("validated mesh build is an object");
        build.insert("retarget".into(), Value::Object(entry));

        let mut more = Map::new();
        more.insert(
            "retarget".into(),
            json!({
                "object": obj_name,
                "from": from_s,
                "clip": clip_s,
                "map": map_file,
                "chains": map.chains.len(),
                "unmapped_source": map.unmapped_source,
                "unmapped_target": map.unmapped_target,
            }),
        );
        Ok(Made {
            ops: sections(scene, &after),
            of_present: true,
            more,
        })
    })
}

fn rm(words: &Words, rest: &[String]) -> Answer {
    let [obj_name] = rest else {
        return Err(words.wrong("usage: rendom scene retarget rm OBJECT --by NAME [--scene FILE]"));
    };
    perform("retarget", words, false, |scene| {
        let idx = find_object_index(scene, obj_name)?;
        let mut after = scene.clone();
        let build = after["objects"][idx]["build"]
            .as_object_mut()
            .ok_or_else(|| {
                Error::new(
                    Failure::NotFound,
                    "scene.unknown_name",
                    format!("object \"{obj_name}\" has no live retarget"),
                    format!("rendom scene retarget show {obj_name}"),
                )
            })?;
        if build.remove("retarget").is_none() {
            return Err(Error::new(
                Failure::NotFound,
                "scene.unknown_name",
                format!("object \"{obj_name}\" has no live retarget"),
                format!("rendom scene retarget show {obj_name}"),
            ));
        }
        let mut more = Map::new();
        more.insert("removed".into(), json!({"object": obj_name}));
        Ok(Made {
            ops: sections(scene, &after),
            of_present: true,
            more,
        })
    })
}
