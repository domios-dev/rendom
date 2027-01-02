//! `rendom scene check`, `show` and `find`: they ask and change nothing.

use crate::commands::words::{Words, file, of_store, tidy};
use crate::commands::{moment, read_scene_revision};
use crate::load::Laid;
use rendom_core::{Error, Failure, FilmTime, FrameRate, Name, Tick};
use rendom_layout::{
    FindQuery, NearFilter, ObjectSummary, find_in_layout, nearest_names, object_world_box,
    project_boxes_camera, summarize, world_box_aabb,
};
use rendom_scene::{Build, Film, WorldBox, state_at};
use rendom_store::SceneStore;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};

type Answer = Result<(Value, Vec<String>), Error>;

/// Longer lists than this are counted in an answer, not written out.
const LONGEST_LIST: usize = 24;

pub fn check(words: &Words) -> Answer {
    words.exactly::<0>("no words but flags")?;
    let path = words.scene();
    let wants_edges = words.has("--edges")
        || words.has("--old-shape")
        || words.has("--range")
        || words.has("--every")
        || words.has("--out");
    let time = match words.time()? {
        Some(t) => Some(t),
        None => match crate::commands::discover_time_beside(&path) {
            Some(tf) => Some(crate::commands::load_time(Some(&path), Some(&tf), words.usage)?.time),
            None => None,
        },
    };
    let strikes = time.as_ref().map(|time| time.strikes.clone()).unwrap_or_default();

    if wants_edges {
        // Old reshaped scenes may carry legacy layout overlaps/floating field boxes; render and
        // check their newly exposed edges without being blocked by static layout errors.
        let loaded = crate::load::scene(&path, || Ok(strikes.clone()))?;
        let laid = Laid::read(&path, &strikes).ok();
        let (edges_json, edge_warnings, edge_next) =
            super::edges::run_edge_check(words, &path, &loaded.scene, laid.as_ref(), time.as_ref())?;
        let data = json!({
            "scene": file(&path),
            "rev": read_scene_revision(&path),
            "objects": loaded.scene.objects.len(),
            "failed": 0,
            "warnings": edge_warnings,
            "edges": edges_json,
            "time": match time {
                Some(_) => "read",
                None => "there is no clock.json beside the scene: rendom clock set end 65",
            },
        });
        let next = if edge_next.is_empty() {
            vec!["rendom scene show".into(), "rendom probe".into()]
        } else {
            edge_next
        };
        return Ok((data, next));
    }

    let laid = Laid::read(&path, &strikes)?;
    let report = laid.check();
    let mut errors = report.errors;
    errors.extend(laid.old.iter().map(|job| job.why.clone()));
    if let Some(time) = &time {
        errors.extend(laid.solved.scene.check_awaiting_acts(time));
    }
    let folder = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(std::path::Path::new("."));
    let timeless = FilmTime { rate: FrameRate::new(24, 1)?, end: Tick(0), strikes: Default::default() };
    let film = Film {
        scene: &laid.solved.scene,
        folder,
        time: time.as_ref().unwrap_or(&timeless),
        rows: None,
    };
    errors.extend(film.scene.objects.iter().filter_map(|object| {
        if object.hidden || !matches!(object.build, Build::Water { .. }) {
            return None;
        }
        rendom_water::Water::validate(film, &object.name).err()
    }));
    let field_warning = crate::commands::speed::solid_field_warning(&laid.solved.scene, &path);
    if let Some(error) = Error::all(errors) {
        if let Some(warning) = field_warning {
            crate::commands::log("scene", format!("{} {}", warning.message, warning.next));
        }
        return Err(error);
    }
    let warnings: Vec<Value> = report
        .warnings
        .into_iter()
        .chain(crate::commands::form::camera_bake_warnings(
            &laid.solved.scene,
            &strikes,
            folder,
            &path,
        ))
        .chain(super::hold::check_holds(&laid.solved.scene, &strikes, folder))
        .chain(field_warning)
        .map(|w| json!(w))
        .collect();
    let data = json!({
        "scene": file(&path),
        "rev": read_scene_revision(&path),
        "objects": laid.solved.scene.objects.len(),
        "failed": 0,
        "warnings": warnings,
        "time": match time {
            Some(_) => "read",
            None => "there is no clock.json beside the scene: rendom clock set end 65",
        },
    });
    Ok((data, vec!["rendom scene show".into(), "rendom probe".into()]))
}

/// The box around several boxes: its middle and size.
pub fn around(boxes: &[WorldBox]) -> Option<([f64; 3], [f64; 3])> {
    let (mut low, mut high) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for one in boxes {
        let (from, to) = world_box_aabb(one);
        for axis in 0..3 {
            low[axis] = low[axis].min(from[axis]);
            high[axis] = high[axis].max(to[axis]);
        }
    }
    let axes = [0, 1, 2];
    low[0].is_finite().then(|| {
        (axes.map(|i| 0.5 * (low[i] + high[i])), axes.map(|i| high[i] - low[i]))
    })
}

/// An entry of the scene text by its name.
fn entry<'a>(scene: &'a Value, list: &str, name: &str) -> Option<&'a Value> {
    let list = scene.get(list)?.as_array()?;
    list.iter().find(|entry| entry["name"] == name)
}

fn names<'a>(scene: &'a Value, list: &str) -> Vec<&'a str> {
    let list = scene.get(list).and_then(Value::as_array);
    list.into_iter().flatten().filter_map(|entry| entry["name"].as_str()).collect()
}

/// The names under `parts`, `looks` or `tracks`.
fn keys<'a>(scene: &'a Value, map: &str) -> Vec<&'a str> {
    let map = scene.get(map).and_then(Value::as_object);
    map.into_iter().flat_map(|map| map.keys().map(String::as_str)).collect()
}

/// A piece of the scene text for reading: tables of stones are only counted.
pub fn short(value: &Value) -> Value {
    match value {
        Value::Array(list) if list.len() > LONGEST_LIST => {
            Value::from(format!("({} values)", list.len()))
        }
        Value::Array(list) => list.iter().map(short).collect(),
        Value::Object(map) => map.iter().map(|(k, v)| (k.clone(), short(v))).collect(),
        Value::Number(_) => tidy(value.clone()),
        value => value.clone(),
    }
}

/// A line of an object for people: the picture has names for its four numbers, and what stands
/// still does not say so.
fn plainly(mut line: Value) -> Value {
    if let Some([x0, y0, x1, y1]) = line["screen"].as_array().map(Vec::as_slice) {
        line["screen"] = json!({"x0": x0, "y0": y0, "x1": x1, "y1": y1});
    }
    if let Some(line) = line.as_object_mut() {
        line.retain(|key, value| !value.is_null() && !(key == "moves" && *value == json!([])));
    }
    line
}

/// Everything of the scene that says it uses this part or look.
fn used_by(scene: &Value, key: &str, name: &str) -> Vec<String> {
    let objects = scene.get("objects").and_then(Value::as_array);
    let uses = objects.into_iter().flatten().filter(|object| object[key] == name);
    uses.filter_map(|object| object["name"].as_str().map(str::to_owned)).collect()
}

/// One line for each object of the text. What a part or a repeat makes is one thing here.
fn lines(laid: &Laid, all: &[ObjectSummary], at: Option<rendom_core::Tick>) -> Vec<Value> {
    let mut groups: Vec<(&str, Vec<&ObjectSummary>)> = Vec::new();
    for one in all {
        let owner = laid.owner(one.name.as_str());
        match groups.last_mut().filter(|(name, _)| *name == owner) {
            Some((_, members)) => members.push(one),
            None => groups.push((owner, vec![one])),
        }
    }
    let scene = &laid.solved.scene;
    let tick = at.or_else(|| scene.shots.first()?.from.resolve(&laid.strikes).ok());
    let camera = tick.and_then(|tick| state_at(scene, &laid.strikes, tick).ok());
    let line = |(owner, members): &(&str, Vec<&ObjectSummary>)| {
        if *owner == members[0].name.as_str() {
            return plainly(json!(members[0]));
        }
        let boxes: Vec<WorldBox> = members
            .iter()
            .filter_map(|one| scene.object(one.name.as_str()).map(object_world_box))
            .collect();
        let (middle, size) = around(&boxes).unwrap_or_default();
        let scale = f64::from(members[0].real[0] / members[0].size[0]);
        let written = entry(&laid.written, "objects", owner).unwrap_or(&Value::Null);
        let mut line = json!({
            "name": owner, "class": written["class"], "at": middle, "size": size,
            "real": size.map(|metres| metres * scale), "on": written["on"], "moves": [],
        });
        let aspect = scene.frame[0] as f32 / scene.frame[1] as f32;
        let seen = camera.as_ref().and_then(|at| project_boxes_camera(&boxes, &at.camera, aspect));
        if let Some(seen) = seen {
            line["screen"] = json!(seen.to_array().map(|x| (x * 10.0).round() / 10.0));
        }
        let made = laid.unfolded.made.values();
        let copies = made.filter(|m| m.object == *owner).filter_map(|m| m.copy).max();
        if let Some(copies) = copies {
            line["copies"] = json!(copies);
        }
        if !written["part"].is_null() {
            line["part"] = written["part"].clone();
        }
        plainly(line)
    };
    groups.iter().map(line).collect()
}

pub fn show(words: &Words) -> Answer {
    if words.plain.len() > 1 {
        return Err(words.wrong("one name at a time, or none for the whole scene"));
    }
    let path = words.scene();
    let time = words.time()?;
    let strikes = time.as_ref().map(|time| time.strikes.clone()).unwrap_or_default();
    let laid = Laid::read(&path, &strikes)?;
    let at = match words.get("--at") {
        None => None,
        Some(at) => Some(moment(at, time.as_ref())?.resolve(&strikes)?),
    };
    let rev = read_scene_revision(&path);
    let summary = summarize(&laid.solved, &strikes, at, None)?;
    let scene = &laid.written;
    let mut warnings = summary.warnings;
    warnings.extend(laid.check().warnings.into_iter().filter(|one| one.code == "look.not_described"));

    if let Some(name) = words.plain.first() {
        return show_one(&laid, &path, name, rev, &summary.objects, at);
    }

    let objects = match words.has("--full") {
        true => summary.objects.iter().map(|one| plainly(json!(one))).collect(),
        false => lines(&laid, &summary.objects, at),
    };
    let groups = scene.get("groups").and_then(Value::as_array).into_iter().flatten();
    let groups: Map<String, Value> = groups
        .filter_map(|g| Some((g["name"].as_str()?.to_owned(), g["members"].clone())))
        .collect();
    let parts: Map<String, Value> = keys(scene, "parts")
        .into_iter()
        .map(|part| (part.to_owned(), json!({"used_by": used_by(scene, "part", part)})))
        .collect();
    let shots = laid.solved.scene.shots.iter().map(|shot| {
        json!({"name": shot.name, "from": shot.from, "to": shot.to, "camera_keys": shot.camera.len()})
    });
    let mut data = json!({
        "scene": file(&path),
        "rev": rev,
        "objects": objects,
        "groups": groups,
        "parts": parts,
        "looks": keys(scene, "looks"),
        "speed": scene.get("speed").filter(|word| word.is_string()).cloned().unwrap_or_else(|| json!("as the finish says")),
        "piece_values": piece_values(&laid.solved.scene, &|_| true),
        "looks_not_described": laid.undescribed_looks().into_keys().collect::<Vec<_>>(),
        "shots": shots.collect::<Vec<_>>(),
        "warnings": warnings,
        "tables_old": laid.old.iter().map(|job| job.objects.clone()).collect::<Vec<_>>(),
    });
    let store = SceneStore::open(&path);
    if store.history_dir().is_dir() {
        let held = store.locks().map_err(of_store)?;
        data["held"] = json!(held.iter().map(|lock| {
            json!({"what": lock.target, "by": lock.held_by, "why": lock.why})
        }).collect::<Vec<_>>());
    }
    let first = names(scene, "objects").last().map(|name| format!("rendom scene show {name}"));
    Ok((tidy(data), first.into_iter().collect()))
}

/// What a look of the film can ask of the pieces of these objects, with the function it writes for it.
fn piece_values(scene: &rendom_scene::Scene, of: &dyn Fn(&str) -> bool) -> Map<String, Value> {
    let mut all = Map::new();
    for object in scene.objects.iter().filter(|object| of(object.name.as_str())) {
        let values: Vec<String> = rendom_render::values::of_object(scene, object)
            .iter()
            .map(|(name, kind)| {
                format!("{} piece_{}(hit)", rendom_render::values::slang(*kind), rendom_render::values::word(name))
            })
            .collect();
        if !values.is_empty() {
            all.insert(object.name.to_string(), json!(values));
        }
    }
    all
}

fn show_one(
    laid: &Laid,
    scene_path: &std::path::Path,
    name: &str,
    rev: u64,
    all: &[ObjectSummary],
    at: Option<rendom_core::Tick>,
) -> Answer {
    let scene = &laid.written;
    let own = |of: &dyn Fn(&str) -> bool| -> Vec<ObjectSummary> {
        all.iter().filter(|one| of(one.name.as_str())).cloned().collect()
    };
    let mut next = vec![format!("rendom probe {name}")];
    let data = if let Some(written) = entry(scene, "objects", name) {
        let own = own(&|one| laid.owner(one) == name);
        let mut data = json!({"objects": lines(laid, &own, at), "written": short(written)});
        if !laid.unfolded.members(name).is_empty() {
            data["members"] = own.iter().map(|one| plainly(json!(one))).collect();
        }
        if let Some(part) = written["part"].as_str() {
            data["knobs"] = short(&scene["parts"][part]["with"]);
            next.push(format!("rendom scene show {part}"));
        }
        let values = piece_values(&laid.solved.scene, &|one| laid.owner(one) == name);
        if !values.is_empty() {
            data["piece_values"] = json!(values);
        }
        let target_names = vec![name.to_owned()];
        let tints = crate::commands::knobs::detect_table_tints(
            &laid.solved.scene,
            scene_path,
            Some(&target_names),
            None,
        );
        if let Some(tint) = tints.first() {
            data["table_colour_tint"] = tint.to_json();
            next.push(tint.clear_command.clone());
        }
        data
    } else if let Some(written) = entry(scene, "groups", name) {
        let members = laid.solved.group_members.iter().find(|(group, _)| group.as_str() == name);
        let members: BTreeSet<&str> =
            members.into_iter().flat_map(|(_, m)| m).map(Name::as_str).collect();
        let own = own(&|one| members.contains(one));
        json!({"objects": lines(laid, &own, at), "written": short(written)})
    } else if laid.unfolded.made.contains_key(name) {
        let own = own(&|one| one == name || one.starts_with(&format!("{name}_")));
        let owner = laid.owner(name);
        next.push(format!("rendom scene show {owner}"));
        json!({"objects": own.iter().map(|one| plainly(json!(one))).collect::<Vec<_>>(), "member_of": owner})
    } else if let Some(written) = entry(scene, "shots", name) {
        next = vec![format!("rendom camera solve {name}"), format!("rendom probe --shot {name}")];
        json!({"written": short(written)})
    } else if let Some((list, key)) = [("parts", "part"), ("looks", "look"), ("tracks", "")]
        .into_iter()
        .find(|(list, _)| scene.get(list).is_some_and(|list| list.get(name).is_some()))
    {
        let uses = used_by(scene, key, name);
        next = uses.iter().take(1).map(|user| format!("rendom scene show {user}")).collect();
        let mut entry = json!({"under": list, "written": short(&scene[list][name]), "used_by": uses});
        if list == "looks"
            && let Some((kind, values)) = crate::commands::knobs::effective_look_values(scene, name)
        {
            entry["kind"] = json!(kind);
            entry["values"] = values;
            let tints = crate::commands::knobs::detect_table_tints(
                &laid.solved.scene,
                scene_path,
                None,
                Some(name),
            );
            if !tints.is_empty() {
                entry["table_colour_tints"] =
                    Value::Array(tints.iter().map(|t| t.to_json()).collect());
                for t in &tints {
                    next.push(t.clear_command.clone());
                }
            }
        }
        entry
    } else {
        let mut known: Vec<&str> = laid.unfolded.made.keys().map(String::as_str).collect();
        ["objects", "groups", "shots"].iter().for_each(|list| known.extend(names(scene, list)));
        ["parts", "looks", "tracks"].iter().for_each(|map| known.extend(keys(scene, map)));
        return Err(Error::new(
            Failure::NotFound,
            "scene.unknown_name",
            format!("nothing is called \"{name}\"; nearest: {}", nearest_names(name, known, 5).join(", ")),
            "rendom scene show lists all names",
        ));
    };
    let mut data = tidy(data);
    data["name"] = json!(name);
    data["rev"] = json!(rev);
    Ok((data, next))
}

pub fn find(words: &Words) -> Answer {
    words.exactly::<0>("no words but flags")?;
    let time = words.time()?;
    let strikes = time.as_ref().map(|time| time.strikes.clone()).unwrap_or_default();
    let at = match words.get("--at") {
        None => None,
        Some(at) => Some(moment(at, time.as_ref())?),
    };
    if words.has("--in-frame") && at.is_none() {
        return Err(words.wrong("--in-frame needs a time: --at T"));
    }
    if words.has("--near") != words.has("--within") {
        return Err(words.wrong("--near NAME and --within METRES belong together"));
    }
    let name = |flag: &str| words.get(flag).map(Name::new).transpose();
    let near = match (name("--near")?, words.number("--within")?) {
        (Some(of), Some(within_m)) => Some(NearFilter { of, within_m, at: at.clone() }),
        _ => None,
    };
    let query = FindQuery {
        class: words.get("--class").map(str::to_owned),
        group: name("--group")?,
        look: name("--look")?,
        near,
        in_frame_at: at.filter(|_| words.has("--in-frame")),
    };
    if query == FindQuery::default() {
        return Err(words.wrong("give at least one condition"));
    }
    let laid = Laid::read(&words.scene(), &strikes)?;
    let found = find_in_layout(&laid.solved, &strikes, &query)?;
    let mut objects: BTreeMap<&str, usize> = BTreeMap::new();
    for name in &found.names {
        *objects.entry(laid.owner(name.as_str())).or_default() += 1;
    }
    let next = objects.keys().next().map(|name| format!("rendom scene show {name}"));
    let next = next.unwrap_or_else(|| "rendom scene show".into());
    let data = json!({
        "names": found.names,
        "objects": objects.keys().collect::<Vec<_>>(),
        "left_after": found.trace.iter().map(|(what, left)| json!({"condition": what, "left": left})).collect::<Vec<_>>(),
        "emptied_by": found.emptied_by,
        "known_only_on_the_card": found.known_only_on_the_card,
    });
    Ok((data, vec![next]))
}
