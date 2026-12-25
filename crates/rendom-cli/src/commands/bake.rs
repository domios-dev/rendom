//! `rendom bake`: calculates the simulations of a scene once and stores them beside it.

use crate::commands::draw::{film_time, open_gpu};
use crate::commands::log;
use crate::commands::probe::{SCENE, TIME};
use crate::commands::words::{Words, file, tidy};
use crate::load;
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::{Envelope, Error, Failure, Name};
use rendom_layout::{nearest_names, object_world_box};
use rendom_render::Film;
use rendom_scene::{Build, Object, Scene};
use rendom_sim::stored::{FOLDER, home};
use rendom_sim::{Distances, Simulation, bake, estimate, simulations};
use serde_json::{Value, json};
use std::path::Path;

type Answer = Result<(Value, Vec<String>), Error>;

pub const COMMANDS: &[Command] = &[Command {
    path: &["bake"],
    topic: "simulate",
    summary: "Calculate falling, colliding pieces once and store them; frames only read the result.",
    usage: "rendom bake [NAME] [--dry-run] [--scene FILE] [--time FILE]",
    args: &[
        Arg {
            name: "<name>",
            value: "",
            required: false,
            unit: "name of a node `simulate`",
            default: "all simulations of the scene",
            about: "Bake only this one.",
        },
        Arg {
            name: "--dry-run",
            value: "",
            required: false,
            unit: "switch",
            default: "off",
            about: "Say what is up to date, how long the rest takes and how large it gets; write nothing.",
        },
        SCENE,
        TIME,
    ],
    example: Example {
        command: "rendom bake --dry-run",
        needs_gpu: false,
        expect: "For each simulation up_to_date, pieces, seconds of film, work_seconds and bytes; after a bake also calculated, kept, rests, moving (stones that did not come to rest), lost and the tables of hits.",
    },
    errors: &[
        ErrorDoc {
            code: "scene.missing",
            failure: Failure::NotFound,
            when: "There is no such scene file.",
        },
        ErrorDoc {
            code: "bake.unknown_name",
            failure: Failure::NotFound,
            when: "No simulation of the scene has this name; the answer gives the nearest.",
        },
        ErrorDoc {
            code: "bake.knobs_differ",
            failure: Failure::Refused,
            when: "Objects that fall together were given different values.",
        },
        ErrorDoc {
            code: "bake.film_operator",
            failure: Failure::Refused,
            when: "An operator of the film moves the pieces before they come loose.",
        },
        ErrorDoc {
            code: "bake.nothing_there",
            failure: Failure::Refused,
            when: "No piece exists at the moment it begins.",
        },
        ErrorDoc {
            code: "cache.write",
            failure: Failure::Engine,
            when: "The result cannot be written; the seconds before it are kept.",
        },
    ],
    next: "Look at it: `rendom frame --at STRIKE+0.5`. Interrupted? The same command goes on where it was.",
    // only a film with a distance field asks the card, and then once
    needs_gpu: true,
    run: Action::Json(run),
}];

fn run(rest: &[String]) -> Envelope {
    let command = &COMMANDS[0];
    match Words::read(command, rest) {
        Ok(words) => words.envelope(command.name(), answer(&words)),
        Err(error) => Envelope {
            command: command.name(),
            result: Err(error),
        },
    }
}

fn answer(words: &Words) -> Answer {
    if words.plain.len() > 1 {
        return Err(words.wrong("give one name, or none for all"));
    }
    let path = words.scene();
    let strikes = words.strikes()?;
    let loaded = load::scene(&path, || Ok(strikes.clone()))?;
    let scene = &loaded.scene;
    let named = words.get("--time").map(Path::new);
    let time = film_time(&path, named, words.usage, scene)?;
    let folder = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    if let Some(error) = Error::all(scene.check_time(&time)) {
        return Err(error);
    }
    let all = simulations(scene, &time.strikes)?;
    let only = words
        .plain
        .first()
        .map(|name| pick(name, &all))
        .transpose()?;
    if all.is_empty() {
        let next = "rendom scene motion add TARGET simulate at=STRIKE --by NAME".into();
        return Ok((
            json!({"simulations": [], "note": "nothing in this scene is simulated"}),
            vec![next],
        ));
    }
    let behind: Vec<Value> = all
        .iter()
        .filter(|one| only.as_ref().is_none_or(|only| one.name == *only))
        .map(|one| left_behind(scene, one))
        .collect();
    let dry = words.has("--dry-run");
    let done: Vec<Value> = if dry {
        let said = estimate(scene, &time, folder)?.into_iter();
        said.filter(|one| only.as_ref().is_none_or(|only| one.name == *only))
            .map(|one| json!(one))
            .collect()
    } else {
        let film = Film {
            scene,
            time: &time,
            folder,
        };
        let mut field = |tick| {
            let gpu = open_gpu()?;
            Ok(Box::new(rendom_render::field::Field::new(&gpu, film, tick)?) as Box<dyn Distances>)
        };
        let mut tell = |text| log("bake", text);
        bake(scene, &time, folder, only.as_ref(), &mut field, &mut tell)?
            .iter()
            .map(|one| json!(one))
            .collect()
    };
    let mut longer_next: Vec<String> = Vec::new();
    let nothing = done.iter().all(|one| one["up_to_date"] == true);
    let list: Vec<Value> = done
        .into_iter()
        .zip(behind)
        .map(|(mut one, behind)| {
            let name: Name = serde_json::from_value(one["name"].clone()).expect("a name");
            one["folder"] = file(&home(folder, &name));
            one["left_standing"] = behind;
            let moving = one["moving"].as_u64().unwrap_or(0);
            if moving > 0 {
                let (pieces, seconds) = (&one["pieces"], one["seconds"].as_f64().unwrap_or(0.0));
                one["note"] = json!(format!(
                    "{moving} of {pieces} stones still move after {seconds} s and stop there at once. \
                     Give it more seconds, or end the shot before; more grip or less burst brings them to rest sooner"
                ));
                let longer = (1.5 * seconds).ceil().min(LONGEST_KNOB);
                let own = all.iter().find(|own| own.name == name).filter(|_| longer > seconds);
                for object in own.iter().flat_map(|own| &own.objects) {
                    longer_next.push(format!("rendom scene motion set {}.{name}.seconds {longer} --by NAME", object.name));
                }
            }
            one
        })
        .collect();
    let mut data = json!({"dry_run": dry, "nothing_to_do": nothing, "simulations": list});
    if nothing {
        data["note"] = json!(format!(
            "every result in {FOLDER}/ still belongs to the scene; nothing was calculated"
        ));
    }
    let next = match dry && !nothing {
        true => vec![words.again("bake", "--dry-run")],
        false => {
            let at = all
                .first()
                .map(|one| one.fall.at.seconds() + 0.5)
                .unwrap_or(0.0);
            [format!("rendom frame --at {at:.2}")]
                .into_iter()
                .chain(longer_next)
                .collect()
        }
    };
    Ok((tidy(data), next))
}

/// What the knob `seconds` allows.
const LONGEST_KNOB: f64 = 60.0;

fn pick(name: &str, all: &[Simulation]) -> Result<Name, Error> {
    if let Some(one) = all.iter().find(|one| one.name.as_str() == name) {
        return Ok(one.name.clone());
    }
    let near = nearest_names(name, all.iter().map(|one| one.name.as_str()), 4);
    Err(Error::new(
        Failure::NotFound,
        "bake.unknown_name",
        format!("no simulation \"{name}\" in the scene"),
        format!("its simulations: {}", near.join(", ")),
    ))
}

/// Things that stand on or in the falling ones and take no part: panes, doors, lamps. They stay in the air.
pub(super) fn left_behind(scene: &Scene, simulation: &Simulation) -> Value {
    let space = |object: &Object| {
        let corners = object_world_box(object).corners();
        let of = |i: usize, pick: fn(f32, f32) -> f32| {
            corners.iter().map(|c| c[i]).reduce(pick).unwrap_or(0.0)
        };
        [
            std::array::from_fn::<f32, 3, _>(|i| of(i, f32::min)),
            std::array::from_fn::<f32, 3, _>(|i| of(i, f32::max)),
        ]
    };
    let falling: Vec<_> = simulation
        .objects
        .iter()
        .map(|object| space(object))
        .collect();
    // touching is enough: a lantern stands on its wall
    let near = 0.05;
    let met = |[low, high]: [[f32; 3]; 2]| {
        falling
            .iter()
            .any(|[a, b]| (0..3).all(|i| low[i] <= b[i] + near && high[i] >= a[i] - near))
    };
    let own = |object: &Object| simulation.objects.iter().any(|one| one.name == object.name);
    let solid =
        |object: &&Object| matches!(object.build, Build::Solid { .. } | Build::Pieces { .. });
    // what the falling ones stand on is no child of theirs
    let foot = falling
        .iter()
        .map(|[low, _]| low[2])
        .fold(f32::INFINITY, f32::min);
    let things: Vec<&str> = scene
        .objects
        .iter()
        .filter(solid)
        .filter(|object| !own(object) && met(space(object)) && space(object)[1][2] > foot + near)
        .map(|object| object.name.as_str())
        .collect();
    let lamps = scene.looks.iter().filter(|(_, look)| {
        let place = Name::new("place")
            .ok()
            .and_then(|name| look.values.get(&name)?.first_chunk::<3>().copied());
        look.kind.as_str().starts_with("light.") && place.is_some_and(|place| met([place, place]))
    });
    let lamps: Vec<&str> = lamps.map(|(name, _)| name.as_str()).collect();
    if things.is_empty() && lamps.is_empty() {
        return Value::Null;
    }
    let mut note = Vec::new();
    if !things.is_empty() {
        note.push(format!(
            "{} stay where they are while the pieces around them fall; let them fall too: \
             rendom scene motion add {} simulate --name {} at=... with the same values",
            things.join(", "),
            things[0],
            simulation.name
        ));
    }
    if !lamps.is_empty() {
        note.push(format!(
            "the lamps {} hang where they are and follow nothing; put them out at this moment with a track \
             ({}.strength), or use a pane, which is a piece, falls and shines",
            lamps.join(", "),
            lamps[0]
        ));
    }
    json!({"objects": things, "lamps": lamps, "note": note.join(". ")})
}
