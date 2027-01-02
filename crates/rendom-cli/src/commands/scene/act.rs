//! SceneStore edits for authored acts.

use super::change::{Made, keys_and_values, perform};
use super::{BASE_REV, BY, DRY_RUN, EXPECT_REV};
use crate::commands::probe::{SCENE, TIME};
use crate::commands::words::{Words, of_store};
use crate::table::{Action, Command, ErrorDoc, Example};
use rendom_core::{Envelope, Error, Failure};
use rendom_scene::Act;
use rendom_store::{SceneOp, SceneStore};
use serde_json::{Value, json};

type Answer = Result<(Value, Vec<String>), Error>;

const NEXT: &str = "rendom act show";
const CHANGE_ARGS: &[crate::table::Arg] = &[BY, SCENE, TIME, DRY_RUN, BASE_REV, EXPECT_REV];
const READ_ARGS: &[crate::table::Arg] = &[SCENE];

const CHANGE_ERRORS: &[ErrorDoc] = &[
    ErrorDoc { code: "cli.usage", failure: Failure::Usage, when: "A deed or its arguments are missing or invalid." },
    ErrorDoc { code: "act.unknown", failure: Failure::NotFound, when: "No act has the requested name." },
    ErrorDoc { code: "act.circle", failure: Failure::Refused, when: "An act depends on its own answer through another act or key." },
    ErrorDoc { code: "perform.two_writers", failure: Failure::Refused, when: "Two declarations lead the same layer at the same tick." },
];

pub const COMMANDS: &[Command] = &[
    Command {
        path: &["scene", "act", "add"],
        topic: "acts",
        summary: "Give a thing an act and a start time.",
        usage: "rendom scene act add NAME THING stand|walk_to|float_on [TARGET] from=TIME [KEY=VALUE...] --by NAME [--dry-run]",
        args: CHANGE_ARGS,
        needs_gpu: false,
        example: Example {
            command: "rendom scene act add to_lamp box walk_to lamp from=0 stop=0.9 --by anna",
            needs_gpu: false,
            expect: "one scene revision",
        },
        errors: CHANGE_ERRORS,
        next: NEXT,
        run: Action::Json(add),
    },
    Command {
        path: &["scene", "act", "set"],
        topic: "acts",
        summary: "Change fields of an authored act.",
        usage: "rendom scene act set NAME KEY=VALUE... --by NAME [--dry-run]",
        args: CHANGE_ARGS,
        needs_gpu: false,
        example: Example {
            command: "rendom scene act set to_lamp pace=1.2 --by anna",
            needs_gpu: false,
            expect: "the new pace",
        },
        errors: CHANGE_ERRORS,
        next: NEXT,
        run: Action::Json(set),
    },
    Command {
        path: &["scene", "act", "rm"],
        topic: "acts",
        summary: "Remove an authored act.",
        usage: "rendom scene act rm NAME --by NAME [--dry-run]",
        args: CHANGE_ARGS,
        needs_gpu: false,
        example: Example {
            command: "rendom scene act rm to_lamp --by anna --dry-run",
            needs_gpu: false,
            expect: "a proposed removal",
        },
        errors: CHANGE_ERRORS,
        next: NEXT,
        run: Action::Json(rm),
    },
    Command {
        path: &["scene", "act", "list"],
        topic: "acts",
        summary: "Read the authored acts in this scene.",
        usage: "rendom scene act list [--scene FILE]",
        args: READ_ARGS,
        needs_gpu: false,
        example: Example {
            command: "rendom scene act list",
            needs_gpu: false,
            expect: "the authored list",
        },
        errors: &[ErrorDoc { code: "scene.missing", failure: Failure::NotFound, when: "The scene file is missing." }],
        next: NEXT,
        run: Action::Json(list),
    },
];

fn add(rest: &[String]) -> Envelope {
    run(&COMMANDS[0], rest, change)
}
fn set(rest: &[String]) -> Envelope {
    run(&COMMANDS[1], rest, change)
}
fn rm(rest: &[String]) -> Envelope {
    run(&COMMANDS[2], rest, change)
}
fn list(rest: &[String]) -> Envelope {
    run(&COMMANDS[3], rest, |_, words| {
        words.exactly::<0>("no positional words")?;
        let (rev, scene) = SceneStore::open(words.scene()).load().map_err(of_store)?;
        Ok((
            json!({ "rev": rev, "acts": scene["acts"].as_array().cloned().unwrap_or_default() }),
            vec![NEXT.into()],
        ))
    })
}

fn run(command: &Command, rest: &[String], handle: impl Fn(&str, &Words) -> Answer) -> Envelope {
    Envelope {
        command: command.name(),
        result: Words::read(command, rest).and_then(|words| handle(command.path[2], &words)),
    }
}

fn change(verb: &str, words: &Words) -> Answer {
    let path = words.scene();
    let time = words.time()?.ok_or_else(|| {
        Error::new(
            Failure::NotFound,
            "clock.missing",
            "an act needs the film clock",
            "rendom clock set end 8 --by NAME",
        )
    })?;
    perform(&format!("act {verb}"), words, true, |scene| {
        let mut acts = scene["acts"].as_array().cloned().unwrap_or_default();
        let find = |name| {
            acts.iter()
                .position(|entry| entry["name"].as_str() == Some(name))
                .ok_or_else(|| {
                    Error::new(
                        Failure::NotFound,
                        "act.unknown",
                        format!("no act named {name}"),
                        "rendom scene act list",
                    )
                })
        };
        match (verb, words.plain.as_slice()) {
            ("add", [name, who, deed, rest @ ..]) => {
                if find(name.as_str()).is_ok() {
                    return Err(Error::new(
                        Failure::Conflict,
                        "act.exists",
                        format!("act {name} exists"),
                        format!("rendom scene act set {name} KEY=VALUE --by NAME"),
                    ));
                }
                let (goal, pairs) = if let Some((goal, pairs)) = rest.split_first()
                    && !goal.contains('=')
                {
                    (Some(goal), pairs)
                } else {
                    (None, rest)
                };
                let mut value = keys_and_values(name, pairs)?;
                value.insert("who".into(), json!(who));
                value.insert("do".into(), json!(deed));
                if let Some(goal) = goal {
                    let key = match deed.as_str() {
                        "walk_to" => "to",
                        "float_on" => "water",
                        "stand" | "look_at" => "at",
                        "play" => "clip",
                        _ => {
                            return Err(
                                words.wrong("this deed does not take a positional destination")
                            );
                        }
                    };
                    if value.contains_key(key) {
                        return Err(words.wrong(format!("{key} was given twice")));
                    }
                    let goal = if key == "clip" { json!(goal) } else {
                        serde_json::from_str::<Value>(goal).unwrap_or_else(|_| json!(goal))
                    };
                    value.insert(key.into(), goal);
                }
                acts.push(checked(Value::Object(value), words)?);
            }
            ("set", [name, pairs @ ..]) if !pairs.is_empty() => {
                let index = find(name.as_str())?;
                let mut new = acts[index].clone();
                let mut changes = keys_and_values(name, pairs)?;
                changes.remove("name");
                let fields = new.as_object_mut().expect("act entries have fields");
                for (key, value) in changes {
                    if value.is_null() {
                        fields.remove(&key);
                    } else {
                        fields.insert(key, value);
                    }
                }
                acts[index] = checked(new, words)?;
            }
            ("rm", [name]) => {
                let index = find(name.as_str())?;
                acts.remove(index);
            }
            _ => return Err(words.wrong("give the act name and fields as in the usage")),
        }
        let value = Value::Array(acts);
        let mut candidate = scene.clone();
        candidate["acts"] = value.clone();
        let loaded = crate::load::scene_from_value(&candidate, &path, || Ok(time.strikes.clone()))?;
        let folder = path
            .parent()
            .filter(|folder| !folder.as_os_str().is_empty())
            .unwrap_or_else(|| std::path::Path::new("."));
        crate::load::snapshot(&loaded.scene, &time, folder, None)?;
        Ok(Made {
            ops: vec![SceneOp::Set {
                path: "acts".into(),
                value,
            }],
            of_present: true,
            ..Default::default()
        })
    })
}

fn checked(value: Value, words: &Words) -> Result<Value, Error> {
    let act: Act = serde_json::from_value(value.clone()).map_err(|why| words.wrong(why.to_string()))?;
    if let Some(knobs) = act.deed.walk_knobs() {
        knobs.check()?;
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_act_parses_and_checks_all_walk_knobs() {
        let words = Words::read(&COMMANDS[0], &[]).unwrap();
        let pairs = [
            "from=0".to_string(),
            "stop=0.9".to_string(),
            "pace=1.2".to_string(),
            "stride=0.55".to_string(),
            "cadence=2.0".to_string(),
            "crouch=0.01".to_string(),
            "turn_rate=25".to_string(),
            "body_lead=20".to_string(),
            "reaim_limit=0.55".to_string(),
            "toe_clearance=0.012".to_string(),
        ];
        let mut map = keys_and_values("to_lamp", &pairs).unwrap();
        map.insert("who".into(), json!("box"));
        map.insert("do".into(), json!("walk_to"));
        map.insert("to".into(), json!("lamp"));
        let ok = checked(Value::Object(map), &words).unwrap();
        let act: Act = serde_json::from_value(ok).unwrap();
        let knobs = act.deed.walk_knobs().unwrap();
        assert_eq!(knobs.stride, Some(0.55));
        assert_eq!(knobs.cadence, Some(2.0));
        assert_eq!(knobs.crouch, Some(0.01));
        assert_eq!(knobs.turn_rate, 25.0);
        assert_eq!(knobs.body_lead, 20.0);
        assert_eq!(knobs.reaim_limit, 0.55);
        assert_eq!(knobs.toe_clearance, 0.012);

        let bad_pairs = ["from=0".to_string(), "turn_rate=120".to_string()];
        let mut bad = keys_and_values("bad", &bad_pairs).unwrap();
        bad.insert("who".into(), json!("box"));
        bad.insert("do".into(), json!("walk_to"));
        bad.insert("to".into(), json!("lamp"));
        assert_eq!(checked(Value::Object(bad), &words).unwrap_err().code, "act.bad_walk");
    }
}
