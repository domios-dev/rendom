use super::change::{Made, keys_and_values, perform, sections};
use super::ik::{find_object_index, load_object_mesh};
use crate::commands::words::{Words, of_store};
use rendom_core::{Error, Name};
use rendom_scene::cloth::{ClothChain, ClothKind, ClothSetup};
use rendom_scene::wind::Wind;
use rendom_store::SceneStore;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn run(words: &Words) -> Result<(Value, Vec<String>), Error> {
    let [verb, object, args @ ..] = words.plain.as_slice() else {
        return Err(words.wrong("expected cloth show, add, set, setup, dress, or rm followed by OBJECT"));
    };
    let path = words.scene();
    if verb == "show" && args.is_empty() {
        let (rev, scene) = SceneStore::open(path.clone()).load().map_err(of_store)?;
        let idx = find_object_index(&scene, object)?;
        let (_, mesh) = load_object_mesh(&path, &scene["objects"][idx], object)?;
        let skeleton = mesh
            .skeleton
            .as_ref()
            .ok_or_else(|| words.wrong("cloth needs a skinned mesh"))?;
        let bones = skeleton.bone_names();
        let build = &scene["objects"][idx]["build"];
        return Ok((
            json!({"rev": rev, "object": object, "cloth": read(words, build)?,
            "setup": build["cloth_setup"], "bones": bones, "proposed": proposals(&bones)}),
            Vec::new(),
        ));
    }
    perform("cloth", words, true, |scene| {
        let i = find_object_index(scene, object)?;
        let (_, mesh) = load_object_mesh(&path, &scene["objects"][i], object)?;
        let skeleton = mesh
            .skeleton
            .as_ref()
            .ok_or_else(|| words.wrong("cloth needs a skinned mesh"))?;
        let bones = skeleton.bone_names();
        let mut new = scene.clone();
        let mut current = read(words, &new["objects"][i]["build"])?;
        let mut found = Vec::new();
        let mut extra = Map::new();
        match (verb.as_str(), args) {
            ("add", []) if words.has("--auto") => {
                found = proposals(&bones);
                add_missing(&mut current, &found);
            }
            ("add", [name, pairs @ ..]) if !words.has("--auto") => {
                if current.iter().any(|c| c.name.as_str() == name) {
                    return Err(words.wrong(format!("cloth chain {name:?} already exists")));
                }
                current.push(update(words, object, json!({"name": name}), pairs)?);
            }
            ("set", [name, pairs @ ..]) if !pairs.is_empty() => {
                let i = index(words, name, &current)?;
                current[i] = update(words, object, json!(current[i]), pairs)?;
            }
            ("setup", pairs) if !pairs.is_empty() => {
                let mut setup_val = new["objects"][i]["build"]
                    .get("cloth_setup")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                let mut changes = keys_and_values(object, pairs)?;
                changes.remove("name");
                if let Some(Value::String(list)) = changes.get("touch") {
                    let names: Vec<Value> = list
                        .split(',')
                        .map(|s| s.trim())
                        .filter(|s| !s.is_empty())
                        .map(Value::from)
                        .collect();
                    changes.insert("touch".into(), Value::Array(names));
                }
                setup_val
                    .as_object_mut()
                    .ok_or_else(|| words.wrong("cloth_setup must be an object"))?
                    .extend(changes);
                let parsed: ClothSetup = serde_json::from_value(setup_val)
                    .map_err(|e| words.wrong(e.to_string()))?;
                new["objects"][i]["build"]["cloth_setup"] = json!(parsed);
                extra.insert("setup".into(), json!(parsed));
            }
            ("dress", pairs) => {
                found = proposals(&bones);
                add_missing(&mut current, &found);
                let dress = apply_dress(words, object, skeleton, &mut new, i, &mut current, pairs)?;
                extra.extend(dress);
            }
            ("rm", [name]) => {
                let i = index(words, name, &current)?;
                current.remove(i);
            }
            _ => return Err(words.wrong("expected cloth add OBJECT NAME bones=ROOT,TIP kind=... or add OBJECT --auto, set OBJECT NAME KEY=VALUE, setup OBJECT KEY=VALUE, dress OBJECT [KEY=VALUE...], or rm OBJECT NAME")),
        }
        for chain in &current {
            for b in &chain.bones {
                if b.trim().is_empty() {
                    return Err(words.wrong("empty bone name in bones list, expected bones=ROOT,TIP"));
                }
                if !bones.contains(&b.as_str()) {
                    return Err(words.wrong(format!("unknown bone {b:?} on {object}")));
                }
            }
        }
        let build = &mut new["objects"][i]["build"];
        if current.is_empty() {
            build.as_object_mut().expect("mesh build").remove("cloth");
        } else {
            build["cloth"] = json!(current);
        }
        let mut more = Map::new();
        more.insert("cloth".into(), json!(current));
        more.insert("proposed".into(), json!(found));
        for (k, v) in extra {
            more.insert(k, v);
        }
        Ok(Made {
            ops: sections(scene, &new),
            of_present: true,
            more,
        })
    })
}

fn add_missing(current: &mut Vec<ClothChain>, found: &[ClothChain]) {
    let mut used: BTreeSet<_> = current
        .iter()
        .flat_map(|x| x.bones.iter().cloned())
        .collect();
    for chain in found {
        if current.iter().all(|c| c.name != chain.name)
            && chain.bones.iter().all(|b| !used.contains(b))
        {
            used.extend(chain.bones.iter().cloned());
            current.push(chain.clone());
        }
    }
}

fn parse_f32_arg(words: &Words, key: &str, val: &Value) -> Result<f32, Error> {
    if let Some(n) = val.as_f64() {
        let f = n as f32;
        if f.is_finite() {
            return Ok(f);
        }
    }
    if let Some(s) = val.as_str() {
        let trimmed = s.trim().trim_end_matches('s');
        if let Ok(f) = trimmed.parse::<f32>()
            && f.is_finite()
        {
            return Ok(f);
        }
    }
    Err(words.wrong(format!("{key} expects a finite number")))
}

fn apply_dress(
    words: &Words,
    object: &str,
    skeleton: &rendom_mesh::Skeleton,
    scene: &mut Value,
    obj_index: usize,
    current: &mut [ClothChain],
    pairs: &[String],
) -> Result<Map<String, Value>, Error> {
    let mut changes = keys_and_values(object, pairs)?;
    changes.remove("name");
    const ALLOWED: &[&str] = &[
        "clip",
        "pose",
        "wind",
        "direction",
        "stream",
        "coat_width",
        "lag",
        "max_bend",
        "preroll",
        "touch",
        "hang",
    ];
    for key in changes.keys() {
        if !ALLOWED.contains(&key.as_str()) {
            return Err(words.wrong(format!(
                "unknown dress key {key:?}; expected clip, pose, wind, direction, stream, coat_width, lag, max_bend, preroll, touch, or hang"
            )));
        }
    }
    let direction = changes
        .get("direction")
        .map(|v| parse_f32_arg(words, "direction", v))
        .transpose()?;
    let stream = changes
        .get("stream")
        .map(|v| parse_f32_arg(words, "stream", v))
        .transpose()?;
    let coat_width = changes
        .get("coat_width")
        .map(|v| parse_f32_arg(words, "coat_width", v))
        .transpose()?;
    let lag_step = changes
        .get("lag")
        .map(|v| parse_f32_arg(words, "lag", v))
        .transpose()?
        .unwrap_or(1.0);
    let max_bend = changes
        .get("max_bend")
        .map(|v| parse_f32_arg(words, "max_bend", v))
        .transpose()?;
    let preroll = changes
        .get("preroll")
        .map(|v| parse_f32_arg(words, "preroll", v))
        .transpose()?;

    // Update scene wind if wind= or direction= was given, or if scene has no wind yet.
    let existing_wind: Option<Wind> =
        serde_json::from_value(scene["wind"].clone()).unwrap_or(None);
    let mut wind_settings = existing_wind
        .as_ref()
        .map(Wind::settings)
        .unwrap_or_else(|| rendom_scene::wind::Preset::Breeze.settings());
    let mut wind_changed = existing_wind.is_none();
    if let Some(wval) = changes.get("wind") {
        wind_changed = true;
        if let Some(preset_name) = wval.as_str() {
            let preset: Wind = serde_json::from_value(json!(preset_name))
                .map_err(|e| words.wrong(format!("invalid wind preset {preset_name:?}: {e}")))?;
            let old_dir = wind_settings.direction;
            wind_settings = preset.settings();
            if direction.is_none() && existing_wind.is_some() {
                wind_settings.direction = old_dir;
            }
        } else {
            wind_settings.speed = parse_f32_arg(words, "wind", wval)?;
        }
    }
    if let Some(dir) = direction {
        wind_settings.direction = dir;
        wind_changed = true;
    }
    if wind_changed {
        wind_settings.validate().map_err(|e| words.wrong(e))?;
        scene["wind"] = json!(Wind::Defined(wind_settings.clone()));
    }

    // Configure scarf tails (with staggered lag and minimum streaming) and coat chains.
    let mut scarf_idx = 0usize;
    let mut has_coat = false;
    for chain in current.iter_mut() {
        match chain.kind {
            ClothKind::LightScarf => {
                let sv = stream.unwrap_or(2.2);
                chain.stream = Some(sv);
                if let Some(dir) = direction {
                    chain.stream_direction = Some(dir);
                }
                chain.max_bend = max_bend.or_else(|| (sv > 0.0).then_some(28.0));
                chain.lag = Some((lag_step * scarf_idx as f32).clamp(0.0, 4.0));
                if chain.weight.is_none() {
                    chain.weight = Some(0.19);
                }
                if chain.drag.is_none() {
                    chain.drag = Some(0.92);
                }
                if chain.damping.is_none() {
                    chain.damping = Some(2.1);
                }
                scarf_idx += 1;
            }
            ClothKind::HeavyWool => {
                has_coat = true;
                if chain.weight.is_none() {
                    chain.weight = Some(0.95);
                }
                if chain.drag.is_none() {
                    chain.drag = Some(0.65);
                }
                if chain.damping.is_none() {
                    chain.damping = Some(3.0);
                }
                if chain.stiffness.is_none() {
                    chain.stiffness = Some(5.0);
                }
                if chain.friction.is_none() {
                    chain.friction = Some(0.04);
                }
            }
        }
    }

    // Configure build.cloth_setup.coat_width (and preroll if requested).
    let mut setup: ClothSetup = scene["objects"][obj_index]["build"]
        .get("cloth_setup")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|e| words.wrong(e.to_string()))?
        .unwrap_or_default();
    if let Some(cw) = coat_width {
        setup.coat_width = Some(cw);
    } else if has_coat && setup.coat_width.is_none() {
        setup.coat_width = Some(0.95);
    }
    if let Some(pre) = preroll {
        setup.preroll = pre;
    }
    if let Some(tval) = changes.get("touch") {
        let names: Vec<String> = if let Some(s) = tval.as_str() {
            s.split(',')
                .map(|x| x.trim().to_owned())
                .filter(|x| !x.is_empty())
                .collect()
        } else if let Some(arr) = tval.as_array() {
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| s.trim().to_owned()))
                .filter(|s| !s.is_empty())
                .collect()
        } else {
            return Err(words.wrong("touch expects object name(s), e.g. touch=chair"));
        };
        setup.touch = names
            .into_iter()
            .map(|n| Name::new(&n).map_err(|e| words.wrong(e.to_string())))
            .collect::<Result<Vec<_>, _>>()?;
    }
    scene["objects"][obj_index]["build"]["cloth_setup"] = json!(setup);

    // Optional clip and pose tracks.
    let mut out = Map::new();
    out.insert("setup".into(), json!(setup));
    out.insert("wind".into(), scene["wind"].clone());
    let mut selected_clip: Option<usize> = None;
    if let Some(clip_val) = changes.get("clip") {
        let clip_idx = if let Some(n) = clip_val.as_u64() {
            let idx = n as usize;
            if idx >= skeleton.clips.len() {
                return Err(words.wrong(format!(
                    "clip index {idx} out of range ({} clips on {object})",
                    skeleton.clips.len()
                )));
            }
            idx
        } else if let Some(name) = clip_val.as_str() {
            if let Ok(idx) = name.parse::<usize>() {
                if idx >= skeleton.clips.len() {
                    return Err(words.wrong(format!(
                        "clip index {idx} out of range ({} clips on {object})",
                        skeleton.clips.len()
                    )));
                }
                idx
            } else {
                skeleton.clip_index(name).ok_or_else(|| {
                    let names: Vec<_> = skeleton.clips.iter().map(|c| c.name.as_str()).collect();
                    words.wrong(format!("unknown clip {name:?} on {object}; available: {names:?}"))
                })?
            }
        } else {
            return Err(words.wrong("clip expects a clip name or index"));
        };
        selected_clip = Some(clip_idx);
        let tracks = scene
            .as_object_mut()
            .expect("scene object")
            .entry("tracks")
            .or_insert_with(|| json!({}));
        tracks
            .as_object_mut()
            .ok_or_else(|| words.wrong("scene tracks must be an object"))?
            .insert(
                format!("{object}.clip"),
                json!([{"at": 0, "value": clip_idx, "ease": "hold"}]),
            );
        out.insert(
            "clip".into(),
            json!({"index": clip_idx, "name": skeleton.clips[clip_idx].name}),
        );
    }
    if let Some(hang_val) = changes.get("hang") {
        let spec = hang_val
            .as_str()
            .ok_or_else(|| words.wrong("hang expects FROM:JOINT (e.g. hand_R:lantern) or none"))?
            .trim();
        let build_obj = scene["objects"][obj_index]["build"]
            .as_object_mut()
            .ok_or_else(|| words.wrong("mesh build must be an object"))?;
        if spec.eq_ignore_ascii_case("none") || spec.eq_ignore_ascii_case("off") {
            build_obj.remove("hang");
        } else {
            let Some((from_joint, prop_joint)) = spec.split_once(':') else {
                return Err(words.wrong("hang expects FROM:JOINT (e.g. hand_R:lantern) or none"));
            };
            let hang_json = json!({
                "from": from_joint.trim(),
                "at": [0.0, 0.0, -0.09],
                "joint": prop_joint.trim()
            });
            build_obj.insert("hang".into(), hang_json.clone());
            out.insert("hang".into(), hang_json);
        }
    } else if let Some(clip_idx) = selected_clip {
        // Auto-wire a carried lantern/lamp prop when the selected clip (e.g. from retarget joints)
        // does not animate that prop joint itself.
        let bone_names = skeleton.bone_names();
        let prop_joint = bone_names
            .iter()
            .copied()
            .find(|n| n.ends_with("lantern") || n.ends_with("lamp"));
        let hand_joint = bone_names.iter().copied().find(|n| *n == "hand_R");
        if let (Some(from_j), Some(prop_j)) = (hand_joint, prop_joint) {
            let clip_animates_prop = skeleton.clips.get(clip_idx).is_some_and(|c| {
                c.channels.iter().any(|ch| {
                    skeleton
                        .nodes
                        .get(ch.node as usize)
                        .is_some_and(|n| n.name == prop_j)
                })
            });
            let build_obj = scene["objects"][obj_index]["build"]
                .as_object_mut()
                .ok_or_else(|| words.wrong("mesh build must be an object"))?;
            if !clip_animates_prop && !build_obj.contains_key("hang") {
                let hang_json = json!({
                    "from": from_j,
                    "at": [0.0, 0.0, -0.09],
                    "joint": prop_j
                });
                build_obj.insert("hang".into(), hang_json.clone());
                out.insert("hang".into(), hang_json);
            }
        }
    }
    if let Some(pose_val) = changes.get("pose") {
        let seconds = parse_f32_arg(words, "pose", pose_val)?;
        if seconds < 0.0 {
            return Err(words.wrong("pose time in seconds must be >= 0"));
        }
        let tracks = scene
            .as_object_mut()
            .expect("scene object")
            .entry("tracks")
            .or_insert_with(|| json!({}));
        tracks
            .as_object_mut()
            .ok_or_else(|| words.wrong("scene tracks must be an object"))?
            .insert(
                format!("{object}.time"),
                json!([{"at": 0, "value": seconds, "ease": "hold"}]),
            );
        out.insert("pose".into(), json!(seconds));
    }
    Ok(out)
}

fn read(words: &Words, build: &Value) -> Result<Vec<ClothChain>, Error> {
    build.get("cloth").map_or(Ok(Vec::new()), |cloth| {
        serde_json::from_value(cloth.clone()).map_err(|e| words.wrong(e.to_string()))
    })
}

fn index(words: &Words, name: &str, chains: &[ClothChain]) -> Result<usize, Error> {
    chains
        .iter()
        .position(|c| c.name.as_str() == name)
        .ok_or_else(|| words.wrong(format!("unknown cloth chain {name:?}")))
}

fn update(
    words: &Words,
    object: &str,
    mut chain: Value,
    pairs: &[String],
) -> Result<ClothChain, Error> {
    let mut changes = keys_and_values(object, pairs)?;
    if let Some(Value::String(list)) = changes.get("bones") {
        let names = list.split(',').map(|name| Value::from(name.trim())).collect();
        changes.insert("bones".into(), Value::Array(names));
    }
    changes.remove("name");
    if pairs.iter().any(|pair| pair.starts_with("name=")) {
        return Err(words.wrong("give the cloth chain name as a positional argument"));
    }
    chain
        .as_object_mut()
        .expect("chain is an object")
        .extend(changes);
    serde_json::from_value(chain).map_err(|e| words.wrong(e.to_string()))
}

fn proposals(bones: &[&str]) -> Vec<ClothChain> {
    let chain = |name: &str, bones: Vec<String>, kind| {
        Some(ClothChain {
            name: Name::new(name).ok()?,
            bones,
            kind,
            weight: None,
            width: None,
            drag: None,
            damping: None,
            stiffness: None,
            friction: None,
            stream: None,
            stream_direction: None,
            lag: None,
            max_bend: None,
        })
    };
    let mut tails = BTreeMap::<&str, Vec<(u32, &str)>>::new();
    for &bone in bones {
        if bone.starts_with("scarf_") {
            let base = bone.trim_end_matches(|c: char| c.is_ascii_digit());
            if let Ok(number) = bone[base.len()..].parse() {
                tails.entry(base).or_default().push((number, bone));
            }
        }
    }
    let mut result: Vec<_> = tails
        .into_iter()
        .filter_map(|(name, mut links)| {
            links.sort_unstable();
            (links.len() > 1)
                .then(|| {
                    chain(
                        name,
                        links.into_iter().map(|(_, b)| b.into()).collect(),
                        ClothKind::LightScarf,
                    )
                })
                .flatten()
        })
        .collect();
    for &hem in bones {
        if let Some(stem) = hem.strip_prefix("sk_").and_then(|b| b.strip_suffix("_hem")) {
            let upper = match stem {
                "back_l" | "back_L" => "sk_back_up".to_owned(),
                "back_r" | "back_R" => "tail_0".to_owned(),
                _ => format!("sk_{stem}_up"),
            };
            if let Some(&actual) = bones.iter().find(|b| b.eq_ignore_ascii_case(&upper)) {
                result.extend(chain(
                    &format!("coat_{}", stem.to_ascii_lowercase()),
                    vec![actual.into(), hem.into()],
                    ClothKind::HeavyWool,
                ));
            }
        } else if let Some(stem) = hem
            .strip_prefix("coat_")
            .and_then(|b| b.strip_suffix("_hem"))
        {
            let upper = format!("coat_{stem}_up");
            let middle = format!("coat_{stem}_mid");
            if let Some(&up) = bones.iter().find(|b| b.eq_ignore_ascii_case(&upper)) {
                let mut links = vec![up.into()];
                if let Some(&mid) = bones.iter().find(|b| b.eq_ignore_ascii_case(&middle)) {
                    links.push(mid.into());
                }
                links.push(hem.into());
                result.extend(chain(
                    &format!("coat_{}", stem.to_ascii_lowercase()),
                    links,
                    ClothKind::HeavyWool,
                ));
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_uses_numeric_scarf_order_and_coat_pairs() {
        let bones = [
            "scarf_a10",
            "sk_back_R_hem",
            "scarf_a1",
            "tail_0",
            "scarf_a2",
            "scarf_collar",
            "coat_front_L_up",
            "coat_front_L_mid",
            "coat_front_L_hem",
        ];
        let found = proposals(&bones);
        assert_eq!(found[0].bones, ["scarf_a1", "scarf_a2", "scarf_a10"]);
        assert_eq!(found[1].bones, ["tail_0", "sk_back_R_hem"]);
        assert_eq!(found[2].name.as_str(), "coat_front_l");
        assert_eq!(
            found[2].bones,
            ["coat_front_L_up", "coat_front_L_mid", "coat_front_L_hem"]
        );
    }
}
