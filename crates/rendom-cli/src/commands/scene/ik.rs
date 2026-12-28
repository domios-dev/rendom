//! `rendom scene ik show|add|pin|rm`: inspect skeleton bones, manage declarative `build.ik`
//! constraints, and spline-keyframe `<object>.ik.<name>.{x,y,z,weight,pole.x,pole.y,pole.z}` tracks.

use super::change::{Made, perform, sections, value_of};
use crate::commands::moment;
use crate::commands::words::{Words, of_store};
use rendom_core::{Error, Failure, Name, Strikes, When};
use rendom_layout::nearest_names;
use rendom_mesh::{Bytes, IkConstraint, IkKind, Mesh};
use rendom_store::SceneStore;
use serde_json::{Map, Value, json};
use std::path::Path;

type Answer = Result<(Value, Vec<String>), Error>;

pub fn run(words: &Words) -> Answer {
    let Some(verb) = words.plain.first().map(String::as_str) else {
        return Err(words.wrong("give a verb: show, add, pin, rm, link, or unlink"));
    };
    let rest = &words.plain[1..];
    match verb {
        "show" => show(words, rest),
        "add" => add(words, rest),
        "pin" => pin(words, rest),
        "rm" => rm(words, rest),
        "link" => link(words, rest),
        "unlink" => unlink(words, rest),
        other => Err(words.wrong(format!("unknown ik verb \"{other}\"; expected show, add, pin, rm, link, or unlink"))),
    }
}

pub(super) fn find_object_index(scene: &Value, name: &str) -> Result<usize, Error> {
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

pub(super) fn load_object_mesh(scene_path: &Path, object: &Value, obj_name: &str) -> Result<(String, Mesh), Error> {
    let build = &object["build"];
    if build["kind"].as_str() != Some("mesh") {
        return Err(Error::new(
            Failure::Refused,
            "ik.no_skeleton",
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
    let folder = scene_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut bytes = Bytes::read(&folder.join(file))?;
    bytes.name = file.to_owned();
    let mesh = Mesh::of(&bytes)?;
    Ok((file.to_owned(), mesh))
}

fn parse_vec3(words: &Words, key: &str, text: &str) -> Result<[f32; 3], Error> {
    let val = value_of(key, text)?;
    let arr = val
        .as_array()
        .filter(|a| a.len() == 3)
        .ok_or_else(|| words.wrong(format!("{key}={text}: expected [x,y,z]")))?;
    let mut out = [0.0f32; 3];
    for (i, v) in arr.iter().enumerate() {
        let f = v
            .as_f64()
            .filter(|x| x.is_finite())
            .ok_or_else(|| words.wrong(format!("{key}={text}: expected finite numbers")))?;
        out[i] = f as f32;
    }
    Ok(out)
}

fn parse_f32_range(words: &Words, key: &str, text: &str, lo: f32, hi: f32) -> Result<f32, Error> {
    let v: f32 = text
        .parse()
        .ok()
        .filter(|x: &f32| x.is_finite() && (lo..=hi).contains(x))
        .ok_or_else(|| words.wrong(format!("{key}={text}: expected a number in {lo}..={hi}")))?;
    Ok(v)
}

fn vec3_json(v: [f32; 3]) -> Value {
    let r = |x: f32| (f64::from(x) * 1e6).round() / 1e6;
    json!([r(v[0]), r(v[1]), r(v[2])])
}

fn show(words: &Words, rest: &[String]) -> Answer {
    let [obj_name] = rest else {
        return Err(words.wrong("usage: rendom scene ik show OBJECT [--scene FILE]"));
    };
    let path = words.scene();
    let store = SceneStore::open(path.clone());
    let (rev, scene) = store.load().map_err(of_store)?;
    let idx = find_object_index(&scene, obj_name)?;
    let object = &scene["objects"][idx];
    let (file, mesh) = load_object_mesh(&path, object, obj_name)?;
    let ik = object["build"]["ik"].as_array().cloned().unwrap_or_default();
    let prefix = format!("{obj_name}.ik.");
    let tracks: Map<String, Value> = scene["tracks"]
        .as_object()
        .map(|map| {
            map.iter()
                .filter(|(k, _)| k.starts_with(&prefix))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect()
        })
        .unwrap_or_default();
    let (bones, clips): (Vec<String>, Vec<String>) = match &mesh.skeleton {
        Some(skel) => (
            skel.bone_names().into_iter().map(str::to_owned).collect(),
            skel.clips.iter().map(|c| c.name.clone()).collect(),
        ),
        None => (Vec::new(), Vec::new()),
    };
    let links: Vec<Value> = scene["links"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter(|item| {
                    item["a"].as_str() == Some(obj_name) || item["b"].as_str() == Some(obj_name)
                })
                .cloned()
                .collect()
        })
        .unwrap_or_default();
    let mut data = json!({
        "object": obj_name,
        "file": file,
        "rev": rev,
        "has_skeleton": mesh.skeleton.is_some(),
        "bones": bones,
        "clips": clips,
        "ik": ik,
        "links": links,
        "tracks": tracks,
    });
    if mesh.skeleton.is_none() {
        data["note"] = json!("this mesh has no skeleton");
    }
    let next = vec![format!(
        "rendom scene ik add {obj_name} NAME kind=two_bone bone=BONE target=[0,0,0] --by NAME"
    )];
    Ok((data, next))
}

fn add(words: &Words, rest: &[String]) -> Answer {
    let [obj_name, ik_name, pairs @ ..] = rest else {
        return Err(words.wrong(
            "usage: rendom scene ik add OBJECT NAME kind=two_bone|fabrik|look_at bone=BONE target=[x,y,z] [...] --by NAME",
        ));
    };
    if Name::new(ik_name).is_err() || ik_name.contains('.') || ik_name.contains('/') {
        return Err(words.wrong(format!(
            "invalid IK name \"{ik_name}\": use lowercase letters, digits, and _ without dots or slashes"
        )));
    }
    let mut kind_str: Option<&str> = None;
    let mut bone: Option<String> = None;
    let mut root: Option<String> = None;
    let mut target: Option<[f32; 3]> = None;
    let mut pole: Option<[f32; 3]> = None;
    let mut space = "world";
    let mut weight = 1.0f32;
    let mut max_angle: Option<f32> = None;
    let mut aim_axis: Option<[f32; 3]> = None;

    for pair in pairs {
        let Some((k, v)) = pair.split_once('=') else {
            return Err(words.wrong(format!("\"{pair}\" is not KEY=VALUE")));
        };
        match k {
            "kind" => match v {
                "two_bone" | "fabrik" | "look_at" => kind_str = Some(v),
                _ => return Err(words.wrong(format!("kind={v}: expected two_bone, fabrik, or look_at"))),
            },
            "bone" => bone = Some(v.to_owned()),
            "root" => root = Some(v.to_owned()),
            "target" => target = Some(parse_vec3(words, "target", v)?),
            "pole" => pole = Some(parse_vec3(words, "pole", v)?),
            "space" => match v {
                "world" | "local" => space = v,
                _ => return Err(words.wrong(format!("space={v}: expected world or local"))),
            },
            "weight" => weight = parse_f32_range(words, "weight", v, 0.0, 1.0)?,
            "max_angle" => max_angle = Some(parse_f32_range(words, "max_angle", v, 0.0, 180.0)?),
            "aim_axis" => {
                let ax = parse_vec3(words, "aim_axis", v)?;
                if ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2] <= 1e-12 {
                    return Err(words.wrong("aim_axis must be non-zero"));
                }
                aim_axis = Some(ax);
            }
            _ => {
                return Err(words.wrong(format!(
                    "unknown key \"{k}\"; allowed: kind, bone, root, target, pole, space, weight, max_angle, aim_axis"
                )));
            }
        }
    }

    let kind_s = kind_str.ok_or_else(|| words.wrong("missing kind=two_bone|fabrik|look_at"))?;
    let bone_s = bone.ok_or_else(|| words.wrong("missing bone=<BONE>"))?;
    let target_v = target.ok_or_else(|| words.wrong("missing target=[x,y,z]"))?;

    let mut constraint = match kind_s {
        "two_bone" => IkConstraint::two_bone(&bone_s, target_v),
        "fabrik" => IkConstraint::fabrik(&bone_s, target_v),
        "look_at" => IkConstraint::look_at(&bone_s, target_v),
        _ => unreachable!(),
    };
    constraint.root = root.clone();
    constraint.pole = pole;
    constraint.weight = weight;
    if let Some(a) = max_angle {
        constraint.max_angle_deg = a;
    }
    if let Some(ax) = aim_axis {
        constraint.aim_axis = ax;
    }

    let mut entry = Map::new();
    entry.insert("name".into(), json!(ik_name));
    entry.insert("kind".into(), json!(kind_s));
    entry.insert("bone".into(), json!(bone_s));
    if let Some(r) = &root {
        entry.insert("root".into(), json!(r));
    }
    entry.insert("target".into(), vec3_json(target_v));
    if let Some(p) = pole {
        entry.insert("pole".into(), vec3_json(p));
    }
    if space != "world" {
        entry.insert("space".into(), json!(space));
    }
    if (weight - 1.0).abs() > 1e-6 {
        entry.insert("weight".into(), json!(weight));
    }
    if let Some(a) = max_angle {
        entry.insert("max_angle".into(), json!(a));
    }
    if let Some(ax) = aim_axis {
        entry.insert("aim_axis".into(), vec3_json(ax));
    }
    let entry_val = Value::Object(entry);
    let scene_path = words.scene();

    perform("ik", words, false, |scene| {
        let idx = find_object_index(scene, obj_name)?;
        let (_, mesh) = load_object_mesh(&scene_path, &scene["objects"][idx], obj_name)?;
        let Some(skel) = mesh.skeleton.as_ref() else {
            return Err(Error::new(
                Failure::Refused,
                "ik.no_skeleton",
                format!("mesh of \"{obj_name}\" has no skeleton"),
                "attach IK only to a rigged .glb/.gltf mesh with a skin",
            ));
        };
        let resolved = skel.resolve_ik(&constraint)?;
        let chain_names: Vec<&str> = resolved
            .chain
            .iter()
            .map(|&n| skel.nodes[n as usize].name.as_str())
            .collect();
        let mut after = scene.clone();
        let build = after["objects"][idx]["build"]
            .as_object_mut()
            .expect("validated mesh build is an object");
        let list = build
            .entry("ik")
            .or_insert_with(|| Value::Array(Vec::new()))
            .as_array_mut()
            .ok_or_else(|| {
                Error::new(
                    Failure::Refused,
                    "scene.invalid_value",
                    format!("build.ik on \"{obj_name}\" is not an array"),
                    "repair build.ik in scene.json",
                )
            })?;
        let replaced = if let Some(pos) = list.iter().position(|item| item["name"].as_str() == Some(ik_name)) {
            list[pos] = entry_val.clone();
            true
        } else {
            list.push(entry_val.clone());
            false
        };
        let mut more = Map::new();
        more.insert(
            "ik".into(),
            json!({
                "object": obj_name,
                "name": ik_name,
                "kind": match resolved.kind {
                    IkKind::TwoBone => "two_bone",
                    IkKind::Fabrik => "fabrik",
                    IkKind::LookAt => "look_at",
                },
                "chain": chain_names,
                "replaced": replaced,
            }),
        );
        Ok(Made {
            ops: sections(scene, &after),
            of_present: true,
            more,
        })
    })
}

fn parse_key_tick(key: &Value, strikes: &Strikes) -> Result<i64, Error> {
    let at_val = &key["at"];
    let when: When = serde_json::from_value(at_val.clone()).map_err(|e| {
        Error::new(
            Failure::Refused,
            "clock.bad_time",
            format!("invalid track key time {at_val}: {e}"),
            "check existing track keys in scene.json",
        )
    })?;
    Ok(when.resolve(strikes)?.0)
}

fn upsert_track_key(
    tracks: &mut Map<String, Value>,
    track_name: &str,
    at_json: &Value,
    at_tick: i64,
    value: f32,
    ease: &str,
    strikes: &Strikes,
) -> Result<(), Error> {
    let mut keys = tracks
        .get(track_name)
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let rounded = (f64::from(value) * 1e6).round() / 1e6;
    let new_key = json!({"at": at_json, "value": rounded, "ease": ease});
    let mut replaced = false;
    for existing in &mut keys {
        if parse_key_tick(existing, strikes)? == at_tick {
            *existing = new_key.clone();
            replaced = true;
            break;
        }
    }
    if !replaced {
        keys.push(new_key);
    }
    let mut keyed: Vec<(i64, Value)> = Vec::with_capacity(keys.len());
    for k in keys {
        let t = parse_key_tick(&k, strikes)?;
        keyed.push((t, k));
    }
    keyed.sort_by_key(|(t, _)| *t);
    tracks.insert(
        track_name.to_owned(),
        Value::Array(keyed.into_iter().map(|(_, v)| v).collect()),
    );
    Ok(())
}

fn pin(words: &Words, rest: &[String]) -> Answer {
    let [obj_name, ik_name, pairs @ ..] = rest else {
        return Err(words.wrong(
            "usage: rendom scene ik pin OBJECT NAME at=TIME [target=[x,y,z]] [weight=0..1] [pole=[x,y,z]] [ease=spline|smooth|line|in|out|hold] --by NAME",
        ));
    };
    let mut at_str: Option<&str> = None;
    let mut target: Option<[f32; 3]> = None;
    let mut weight: Option<f32> = None;
    let mut pole: Option<[f32; 3]> = None;
    let mut ease = "spline";

    for pair in pairs {
        let Some((k, v)) = pair.split_once('=') else {
            return Err(words.wrong(format!("\"{pair}\" is not KEY=VALUE")));
        };
        match k {
            "at" => at_str = Some(v),
            "target" => target = Some(parse_vec3(words, "target", v)?),
            "weight" => weight = Some(parse_f32_range(words, "weight", v, 0.0, 1.0)?),
            "pole" => pole = Some(parse_vec3(words, "pole", v)?),
            "ease" => match v {
                "spline" | "smooth" | "line" | "in" | "out" | "hold" => ease = v,
                _ => return Err(words.wrong(format!("ease={v}: expected spline, smooth, line, in, out, or hold"))),
            },
            _ => {
                return Err(words.wrong(format!(
                    "unknown key \"{k}\"; allowed: at, target, weight, pole, ease"
                )));
            }
        }
    }

    let at_raw = at_str.ok_or_else(|| words.wrong("missing at=TIME (e.g. at=24f, at=1.5, or at=step.1+0.1)"))?;
    if target.is_none() && weight.is_none() && pole.is_none() {
        return Err(words.wrong("give at least one of target=[x,y,z], weight=<0..1>, or pole=[x,y,z]"));
    }

    let time = words.time()?;
    let strikes = time.as_ref().map(|t| t.strikes.clone()).unwrap_or_default();
    let when = moment(at_raw, time.as_ref())?;
    let at_tick = when.resolve(&strikes)?.0;
    let at_json = serde_json::to_value(&when).map_err(|e| words.wrong(format!("at={at_raw}: {e}")))?;

    perform("ik", words, false, |scene| {
        let idx = find_object_index(scene, obj_name)?;
        let ik_list = scene["objects"][idx]["build"]["ik"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        if !ik_list.iter().any(|item| item["name"].as_str() == Some(ik_name)) {
            let known: Vec<&str> = ik_list.iter().filter_map(|i| i["name"].as_str()).collect();
            return Err(Error::new(
                Failure::NotFound,
                "scene.unknown_name",
                format!(
                    "object \"{obj_name}\" has no IK constraint \"{ik_name}\"; known: {}",
                    if known.is_empty() { "(none)".to_owned() } else { known.join(", ") }
                ),
                format!("add it first: rendom scene ik add {obj_name} {ik_name} kind=two_bone bone=BONE target=[0,0,0] --by NAME"),
            ));
        }

        let mut after = scene.clone();
        let tracks = after
            .as_object_mut()
            .expect("scene root is object")
            .entry("tracks")
            .or_insert_with(|| Value::Object(Map::new()))
            .as_object_mut()
            .expect("tracks is object");
        let prefix = format!("{obj_name}.ik.{ik_name}");
        let mut updated = Vec::new();
        if let Some([x, y, z]) = target {
            for (axis, val) in [("x", x), ("y", y), ("z", z)] {
                let tname = format!("{prefix}.{axis}");
                upsert_track_key(tracks, &tname, &at_json, at_tick, val, ease, &strikes)?;
                updated.push(tname);
            }
        }
        if let Some(w) = weight {
            let tname = format!("{prefix}.weight");
            upsert_track_key(tracks, &tname, &at_json, at_tick, w, ease, &strikes)?;
            updated.push(tname);
        }
        if let Some([px, py, pz]) = pole {
            for (axis, val) in [("pole.x", px), ("pole.y", py), ("pole.z", pz)] {
                let tname = format!("{prefix}.{axis}");
                upsert_track_key(tracks, &tname, &at_json, at_tick, val, ease, &strikes)?;
                updated.push(tname);
            }
        }
        let mut more = Map::new();
        more.insert(
            "pinned".into(),
            json!({
                "object": obj_name,
                "name": ik_name,
                "at": at_json,
                "tick": at_tick,
                "ease": ease,
                "tracks": updated,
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
    let [obj_name, ik_name] = rest else {
        return Err(words.wrong("usage: rendom scene ik rm OBJECT NAME --by NAME [--scene FILE]"));
    };
    perform("ik", words, false, |scene| {
        let idx = find_object_index(scene, obj_name)?;
        let mut after = scene.clone();
        let build = after["objects"][idx]["build"]
            .as_object_mut()
            .ok_or_else(|| {
                Error::new(
                    Failure::NotFound,
                    "scene.unknown_name",
                    format!("object \"{obj_name}\" has no IK constraints"),
                    format!("rendom scene ik show {obj_name}"),
                )
            })?;
        let existed = if let Some(list) = build.get_mut("ik").and_then(Value::as_array_mut) {
            let before = list.len();
            list.retain(|item| item["name"].as_str() != Some(ik_name));
            let removed = list.len() < before;
            if list.is_empty() {
                build.remove("ik");
            }
            removed
        } else {
            false
        };
        if !existed {
            let known: Vec<&str> = scene["objects"][idx]["build"]["ik"]
                .as_array()
                .map(|a| a.iter().filter_map(|i| i["name"].as_str()).collect())
                .unwrap_or_default();
            return Err(Error::new(
                Failure::NotFound,
                "scene.unknown_name",
                format!(
                    "object \"{obj_name}\" has no IK constraint \"{ik_name}\"; known: {}",
                    if known.is_empty() { "(none)".to_owned() } else { known.join(", ") }
                ),
                format!("rendom scene ik show {obj_name}"),
            ));
        }
        let prefix = format!("{obj_name}.ik.{ik_name}.");
        let mut removed_tracks = Vec::new();
        if let Some(tracks) = after.get_mut("tracks").and_then(Value::as_object_mut) {
            let keys: Vec<String> = tracks
                .keys()
                .filter(|k| k.starts_with(&prefix))
                .cloned()
                .collect();
            for k in keys {
                tracks.remove(&k);
                removed_tracks.push(k);
            }
        }
        let mut more = Map::new();
        more.insert(
            "removed".into(),
            json!({
                "object": obj_name,
                "name": ik_name,
                "tracks": removed_tracks,
            }),
        );
        Ok(Made {
            ops: sections(scene, &after),
            of_present: true,
            more,
        })
    })
}

fn parse_endpoint<'a>(words: &Words, key: &str, text: &'a str) -> Result<(&'a str, &'a str), Error> {
    let Some((obj, bone)) = text.split_once(':') else {
        return Err(words.wrong(format!("{key}={text}: expected OBJECT:BONE (e.g. woman:hand_L)")));
    };
    if obj.is_empty() || bone.is_empty() {
        return Err(words.wrong(format!("{key}={text}: expected OBJECT:BONE")));
    }
    Ok((obj, bone))
}

fn link(words: &Words, rest: &[String]) -> Answer {
    let [link_name, pairs @ ..] = rest else {
        return Err(words.wrong(
            "usage: rendom scene ik link NAME a=OBJ_A:BONE_A b=OBJ_B:BONE_B [from=TIME] [to=TIME] [fade=SEC] [bias=0..1] [pull=0..1] [weight=0..1] --by NAME",
        ));
    };
    if Name::new(link_name).is_err() || link_name.contains('.') || link_name.contains('/') {
        return Err(words.wrong(format!(
            "invalid link name \"{link_name}\": use lowercase letters, digits, and _ without dots or slashes"
        )));
    }
    let mut a_ep: Option<(String, String)> = None;
    let mut b_ep: Option<(String, String)> = None;
    let mut from_raw: Option<&str> = None;
    let mut to_raw: Option<&str> = None;
    let mut fade = 0.15_f32;
    let mut bias = 0.5_f32;
    let mut pull = 0.75_f32;
    let mut weight = 1.0_f32;

    for pair in pairs {
        let Some((k, v)) = pair.split_once('=') else {
            return Err(words.wrong(format!("\"{pair}\" is not KEY=VALUE")));
        };
        match k {
            "a" => {
                let (o, b) = parse_endpoint(words, "a", v)?;
                a_ep = Some((o.to_owned(), b.to_owned()));
            }
            "b" => {
                let (o, b) = parse_endpoint(words, "b", v)?;
                b_ep = Some((o.to_owned(), b.to_owned()));
            }
            "from" => from_raw = Some(v),
            "to" => to_raw = Some(v),
            "fade" => fade = parse_f32_range(words, "fade", v, 0.0, 10.0)?,
            "bias" => bias = parse_f32_range(words, "bias", v, 0.0, 1.0)?,
            "pull" => pull = parse_f32_range(words, "pull", v, 0.0, 1.0)?,
            "weight" => weight = parse_f32_range(words, "weight", v, 0.0, 1.0)?,
            _ => {
                return Err(words.wrong(format!(
                    "unknown key \"{k}\"; allowed: a, b, from, to, fade, bias, pull, weight"
                )));
            }
        }
    }

    let (obj_a, bone_a) = a_ep.ok_or_else(|| words.wrong("missing a=OBJ_A:BONE_A"))?;
    let (obj_b, bone_b) = b_ep.ok_or_else(|| words.wrong("missing b=OBJ_B:BONE_B"))?;
    if obj_a == obj_b {
        return Err(words.wrong("a and b must name two different objects"));
    }

    let time = words.time()?;
    let from_json = match from_raw {
        Some(raw) => Some(
            serde_json::to_value(moment(raw, time.as_ref())?)
                .map_err(|e| words.wrong(format!("from={raw}: {e}")))?,
        ),
        None => None,
    };
    let to_json = match to_raw {
        Some(raw) => Some(
            serde_json::to_value(moment(raw, time.as_ref())?)
                .map_err(|e| words.wrong(format!("to={raw}: {e}")))?,
        ),
        None => None,
    };

    let mut entry = Map::new();
    entry.insert("name".into(), json!(link_name));
    entry.insert("a".into(), json!(obj_a));
    entry.insert("bone_a".into(), json!(bone_a));
    entry.insert("b".into(), json!(obj_b));
    entry.insert("bone_b".into(), json!(bone_b));
    if let Some(f) = from_json {
        entry.insert("from".into(), f);
    }
    if let Some(t) = to_json {
        entry.insert("to".into(), t);
    }
    entry.insert("fade".into(), json!(fade));
    entry.insert("bias".into(), json!(bias));
    entry.insert("pull".into(), json!(pull));
    if (weight - 1.0).abs() > 1e-6 {
        entry.insert("weight".into(), json!(weight));
    }
    let entry_val = Value::Object(entry);
    let scene_path = words.scene();

    perform("ik", words, false, |scene| {
        for (obj, bone) in [(&obj_a, &bone_a), (&obj_b, &bone_b)] {
            let idx = find_object_index(scene, obj)?;
            let (_, mesh) = load_object_mesh(&scene_path, &scene["objects"][idx], obj)?;
            let Some(skel) = mesh.skeleton.as_ref() else {
                return Err(Error::new(
                    Failure::Refused,
                    "ik.no_skeleton",
                    format!("mesh of \"{obj}\" has no skeleton"),
                    "link only rigged .glb/.gltf meshes with skins",
                ));
            };
            skel.resolve_hand_link(bone)?;
        }
        let mut after = scene.clone();
        let list = after
            .as_object_mut()
            .expect("scene is object")
            .entry("links")
            .or_insert_with(|| Value::Array(Vec::new()))
            .as_array_mut()
            .ok_or_else(|| {
                Error::new(
                    Failure::Refused,
                    "scene.invalid_value",
                    "scene.links is not an array",
                    "repair links in scene.json",
                )
            })?;
        let replaced = if let Some(pos) = list.iter().position(|item| item["name"].as_str() == Some(link_name)) {
            list[pos] = entry_val.clone();
            true
        } else {
            list.push(entry_val.clone());
            false
        };
        let mut more = Map::new();
        more.insert("link".into(), json!({"name": link_name, "replaced": replaced, "entry": entry_val}));
        Ok(Made {
            ops: sections(scene, &after),
            of_present: true,
            more,
        })
    })
}

fn unlink(words: &Words, rest: &[String]) -> Answer {
    let [link_name] = rest else {
        return Err(words.wrong("usage: rendom scene ik unlink NAME --by NAME [--scene FILE]"));
    };
    perform("ik", words, false, |scene| {
        let mut after = scene.clone();
        let root = after.as_object_mut().expect("scene is object");
        let existed = if let Some(list) = root.get_mut("links").and_then(Value::as_array_mut) {
            let before = list.len();
            list.retain(|item| item["name"].as_str() != Some(link_name));
            let removed = list.len() < before;
            if list.is_empty() {
                root.remove("links");
            }
            removed
        } else {
            false
        };
        if !existed {
            return Err(Error::new(
                Failure::NotFound,
                "scene.unknown_name",
                format!("no rig link \"{link_name}\" in scene"),
                "inspect rig links with `rendom scene ik show OBJ`",
            ));
        }
        let mut more = Map::new();
        more.insert("removed".into(), json!({"name": link_name}));
        Ok(Made {
            ops: sections(scene, &after),
            of_present: true,
            more,
        })
    })
}
