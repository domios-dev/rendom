use super::change::{Made, perform};
use super::{BASE_REV, BY, DRY_RUN, EXPECT_REV};
use crate::commands::probe::{SCENE, TIME};
use crate::commands::words::{Words, of_store};
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::{Envelope, Error, Failure, Name};
use rendom_scene::{Script, ScriptFile};
use rendom_store::{SceneOp, SceneStore};
use serde_json::{Value, json};

const NEXT: &str = "rendom guide film-scripts";
const CHANGE_ARGS: &[Arg] = &[BY, SCENE, TIME, DRY_RUN, BASE_REV, EXPECT_REV];
const ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "script.exists",
        failure: Failure::Conflict,
        when: "The script name is already in the scene.",
    },
    ErrorDoc {
        code: "script.unknown_name",
        failure: Failure::NotFound,
        when: "The scene has no script with that name.",
    },
    ErrorDoc {
        code: "script.compile",
        failure: Failure::Refused,
        when: "A film script has a syntax error.",
    },
];

pub const COMMANDS: &[Command] = &[
    Command {
        path: &["scene", "script", "add"],
        topic: "film-scripts",
        summary: "Direct this film with a Luau file.",
        usage: "rendom scene script add NAME FILE [--api NUMBER] --by NAME [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            BY,
            super::super::script::API,
            SCENE,
            TIME,
            DRY_RUN,
            BASE_REV,
            EXPECT_REV,
        ],
        needs_gpu: false,
        example: Example {
            command: "rendom scene script add night arrival.luau --by anna",
            needs_gpu: false,
            expect: "one scene revision with the script appended",
        },
        errors: ERRORS,
        next: NEXT,
        run: Action::Json(|rest| invoke(&COMMANDS[0], rest, change)),
    },
    Command {
        path: &["scene", "script", "rm"],
        topic: "film-scripts",
        summary: "Remove a film script from the scene.",
        usage: "rendom scene script rm NAME --by NAME [--dry-run] [--scene FILE] [--time FILE]",
        args: CHANGE_ARGS,
        needs_gpu: false,
        example: Example {
            command: "rendom scene script rm night --by anna --dry-run",
            needs_gpu: false,
            expect: "a proposed scene revision",
        },
        errors: ERRORS,
        next: NEXT,
        run: Action::Json(|rest| invoke(&COMMANDS[1], rest, change)),
    },
    Command {
        path: &["scene", "script", "list"],
        topic: "film-scripts",
        summary: "List the film scripts in the order they run.",
        usage: "rendom scene script list [--scene FILE]",
        args: &[SCENE],
        needs_gpu: false,
        example: Example {
            command: "rendom scene script list",
            needs_gpu: false,
            expect: "the ordered script list",
        },
        errors: &[ErrorDoc {
            code: "scene.missing",
            failure: Failure::NotFound,
            when: "The scene file is missing.",
        }],
        next: NEXT,
        run: Action::Json(|rest| invoke(&COMMANDS[2], rest, list)),
    },
];

type Answer = Result<(Value, Vec<String>), Error>;

fn invoke(command: &Command, rest: &[String], run: impl Fn(&str, &Words) -> Answer) -> Envelope {
    Envelope {
        command: command.name(),
        result: Words::read(command, rest).and_then(|words| run(command.path[2], &words)),
    }
}

fn list(_: &str, words: &Words) -> Answer {
    words.exactly::<0>("no positional words")?;
    let (rev, scene) = SceneStore::open(words.scene()).load().map_err(of_store)?;
    let scripts = scene["scripts"].as_array().cloned().unwrap_or_default();
    Ok((json!({ "rev": rev, "scripts": scripts }), vec![NEXT.into()]))
}

fn change(verb: &str, words: &Words) -> Answer {
    let path = words.scene();
    let time = words.time()?.ok_or_else(|| {
        Error::new(
            Failure::NotFound,
            "clock.missing",
            "film scripts need the film clock",
            "rendom clock set end 10 --by NAME",
        )
    })?;
    perform(&format!("script {verb}"), words, true, |scene| {
        let mut scripts: Vec<Script> = match scene.get("scripts") {
            Some(scripts) => serde_json::from_value(scripts.clone())
                .map_err(|error| words.wrong(error.to_string()))?,
            None => Vec::new(),
        };
        match verb {
            "add" => {
                let [name, file] = words.exactly("the script name and file")?;
                let name = Name::new(name)?;
                if scripts.iter().any(|entry| entry.label() == name.as_str()) {
                    return Err(Error::new(
                        Failure::Conflict,
                        "script.exists",
                        format!("a script named {name} is already in the scene"),
                        "rendom scene script list",
                    ));
                }
                let api = words.number("--api")?.unwrap_or(1);
                scripts.push(Script::Named(ScriptFile {
                    name,
                    file: file.into(),
                    api,
                }));
            }
            _ => {
                let [name] = words.exactly("the script name")?;
                let index = scripts
                    .iter()
                    .position(|entry| entry.label() == name)
                    .ok_or_else(|| {
                        Error::new(
                            Failure::NotFound,
                            "script.unknown_name",
                            format!("no film script named {name}"),
                            "rendom scene script list",
                        )
                    })?;
                scripts.remove(index);
            }
        }
        let value = json!(scripts);
        let mut candidate = scene.clone();
        candidate["scripts"] = value.clone();
        let loaded = crate::load::scene_from_value(&candidate, &path, || Ok(time.strikes.clone()))?;
        let folder = path
            .parent()
            .filter(|folder| !folder.as_os_str().is_empty())
            .unwrap_or_else(|| std::path::Path::new("."));
        crate::load::snapshot(&loaded.scene, &time, folder, None)?;
        Ok(Made {
            ops: vec![SceneOp::Set {
                path: "scripts".into(),
                value,
            }],
            of_present: true,
            ..Default::default()
        })
    })
}
