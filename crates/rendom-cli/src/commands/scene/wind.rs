use super::change::{Made, keys_and_values, perform};
use crate::commands::words::{Words, of_store};
use rendom_core::Error;
use rendom_scene::wind::{Key, Wind};
use rendom_store::{SceneOp, SceneStore};
use serde_json::{Value, json};

pub(super) fn run(words: &Words) -> Result<(Value, Vec<String>), Error> {
    let Some((verb, args)) = words.plain.split_first() else {
        return Err(words.wrong("expected wind show, set, key, or rm"));
    };
    if verb == "show" && args.is_empty() {
        let (rev, scene) = SceneStore::open(words.scene()).load().map_err(of_store)?;
        let wind = read(words, &scene)?;
        return Ok((
            json!({"rev": rev, "wind": wind, "settings": wind.map(|w| w.settings())}),
            Vec::new(),
        ));
    }
    perform("wind", words, true, |scene| {
        let current = read(words, scene)?;
        let wind =
            match (verb.as_str(), args) {
                ("rm", []) => None,
                ("set", [preset, rest @ ..]) if !preset.contains('=') => {
                    let preset: Wind = serde_json::from_value(json!(preset))
                        .map_err(|e| words.wrong(e.to_string()))?;
                    Some(if rest.is_empty() {
                        preset
                    } else {
                        set(words, Some(preset), rest)?
                    })
                }
                ("set", [_, ..]) => Some(set(words, current, args)?),
                ("key", [_, ..]) => {
                    let mut settings = current.map_or_else(Default::default, |w| w.settings());
                    let mut changes = keys_and_values("wind", args)?;
                    changes.remove("name");
                    let key: Key = serde_json::from_value(json!(changes))
                        .map_err(|e| words.wrong(e.to_string()))?;
                    match settings
                        .keys
                        .binary_search_by(|old| old.at.total_cmp(&key.at))
                    {
                        Ok(i) => {
                            let old = &mut settings.keys[i];
                            old.speed = key.speed.or(old.speed);
                            old.direction = key.direction.or(old.direction);
                            old.gust_strength = key.gust_strength.or(old.gust_strength);
                        }
                        Err(i) => settings.keys.insert(i, key),
                    }
                    Some(Wind::Defined(settings))
                }
                _ => return Err(words.wrong(
                    "expected wind show, set PRESET or KEY=VALUE, key at=SECONDS KEY=VALUE, or rm",
                )),
            };
        if let Some(wind) = wind.as_ref() {
            wind.settings().validate().map_err(|e| words.wrong(e))?;
        }
        let value = json!(wind);
        Ok(Made {
            ops: vec![SceneOp::Set {
                path: "wind".into(),
                value: value.clone(),
            }],
            of_present: true,
            more: [("wind".into(), value)].into_iter().collect(),
        })
    })
}

fn read(words: &Words, scene: &Value) -> Result<Option<Wind>, Error> {
    serde_json::from_value(scene["wind"].clone()).map_err(|e| words.wrong(e.to_string()))
}

fn set(words: &Words, current: Option<Wind>, args: &[String]) -> Result<Wind, Error> {
    let mut value = json!(current.map_or_else(Default::default, |w| w.settings()));
    let mut changes = keys_and_values("wind", args)?;
    changes.remove("name");
    value
        .as_object_mut()
        .expect("wind settings are an object")
        .extend(changes);
    serde_json::from_value(value).map_err(|e| words.wrong(e.to_string()))
}
