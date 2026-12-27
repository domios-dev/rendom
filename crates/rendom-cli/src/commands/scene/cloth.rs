use super::change::{Made, keys_and_values, perform, sections};
use super::ik::{find_object_index, load_object_mesh};
use crate::commands::words::{Words, of_store};
use rendom_core::{Error, Name};
use rendom_scene::cloth::{ClothChain, ClothKind};
use rendom_store::SceneStore;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn run(words: &Words) -> Result<(Value, Vec<String>), Error> {
    let [verb, object, args @ ..] = words.plain.as_slice() else {
        return Err(words.wrong("expected cloth show, add, set, or rm followed by OBJECT"));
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
        let build = &mut new["objects"][i]["build"];
        let mut current = read(words, build)?;
        let mut found = Vec::new();
        match (verb.as_str(), args) {
            ("add", []) if words.has("--auto") => {
                found = proposals(&bones);
                let mut used: BTreeSet<_> = current.iter().flat_map(|x| x.bones.iter().cloned()).collect();
                for chain in &found {
                    if current.iter().all(|c| c.name != chain.name) && chain.bones.iter().all(|b| !used.contains(b)) {
                        used.extend(chain.bones.iter().cloned());
                        current.push(chain.clone());
                    }
                }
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
            ("rm", [name]) => {
                let i = index(words, name, &current)?;
                current.remove(i);
            }
            _ => return Err(words.wrong("expected cloth add OBJECT NAME bones=ROOT,TIP kind=... or add OBJECT --auto, set OBJECT NAME KEY=VALUE, or rm OBJECT NAME")),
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
        if current.is_empty() {
            build.as_object_mut().expect("mesh build").remove("cloth");
        } else {
            build["cloth"] = json!(current);
        }
        Ok(Made {
            ops: sections(scene, &new),
            of_present: true,
            more: [
                ("cloth".into(), json!(current)),
                ("proposed".into(), json!(found)),
            ]
            .into_iter()
            .collect(),
        })
    })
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
        ];
        let found = proposals(&bones);
        assert_eq!(found[0].bones, ["scarf_a1", "scarf_a2", "scarf_a10"]);
        assert_eq!(found[1].bones, ["tail_0", "sk_back_R_hem"]);
    }
}
