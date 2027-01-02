//! `rendom probe`, `rendom pick` and `rendom camera solve`: what is where, in numbers.

use crate::commands::words::{Words, tidy};
use crate::commands::{log, moment};
use crate::load::{self, Laid, wishes};
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::math::{Vec3, add, dot, scale, sub};
use rendom_core::{Envelope, Error, Failure, FilmTime, FrameRate, Name, Strikes, Tick};
use rendom_gpu::{Device, DeviceOptions};
use rendom_layout::{
    InFrame, ObjectProbe, ScreenBox, default_probe_targets, nearest_names, object_world_box,
    probe_film_range, probe_film_shot, probe_layout_state,
};
use rendom_render::{Film, Quality, Renderer};
use rendom_scene::{CameraKey, FrameState, Scene};
use rendom_sheet::canvas::{Canvas, image_to_srgb_rgb8_bytes};
use rendom_solid::{Capsule, What};
#[cfg(test)]
use rendom_solid::Solid;
use rendom_water::Water;
use serde_json::{Value, json};
use std::path::Path;

type Answer = Result<(Value, Vec<String>), Error>;

pub const SCENE: Arg = Arg {
    name: "--scene",
    value: "FILE",
    required: false,
    unit: "path",
    default: "scene.json in this folder",
    about: "The scene file.",
};

pub const TIME: Arg = Arg {
    name: "--time",
    value: "FILE",
    required: false,
    unit: "path",
    default: "clock.json beside the scene, else time.json there",
    about: "Times of the film, if they lie elsewhere.",
};

const AT: Arg = Arg {
    name: "--at",
    value: "T",
    required: false,
    unit: "frame (20f), seconds (1.5), or strike (box.hit+0.2)",
    default: "none",
    about: "One moment.",
};

const SOLID_UNKNOWN: ErrorDoc = ErrorDoc {
    code: "solid.unknown",
    failure: Failure::NotFound,
    when: "No object or group has the given name.",
};
const SOLID_CANNOT: ErrorDoc = ErrorDoc {
    code: "solid.cannot",
    failure: Failure::Refused,
    when: "A named object's rigid surface is unavailable.",
};

const UNKNOWN_NAME: ErrorDoc = ErrorDoc {
    code: "scene.unknown_name",
    failure: Failure::NotFound,
    when: "Nothing in the scene has this name; the answer gives the nearest names.",
};

const NO_SCENE: ErrorDoc = ErrorDoc {
    code: "scene.missing",
    failure: Failure::NotFound,
    when: "There is no such scene file.",
};

const UNKNOWN_STRIKE: ErrorDoc = ErrorDoc {
    code: "clock.unknown_strike",
    failure: Failure::NotFound,
    when: "The time file has no strike of this name.",
};

const OUTSIDE: ErrorDoc = ErrorDoc {
    code: "clock.outside",
    failure: Failure::NotFound,
    when: "No shot runs at this moment, or it lies outside the film.",
};

pub const COMMANDS: &[Command] = &[
    Command {
        path: &["probe"],
        topic: "changing",
        summary: "Inspect objects in the picture, find ground, test a sight line or sweep a body.",
        usage: "rendom probe [NAME...] [--at T | --range A..B | --shot NAME | --xy X,Y] [--scene FILE] [--time FILE]\nrendom probe [NAME] (--below X,Y,Z [--most M] | --between A B | --sweep A B --radius R --height H) [--at T] [--out PNG] [--scene FILE] [--time FILE]\nrendom probe POOL --at T --place X,Y [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "[name...]",
                value: "",
                required: false,
                unit: "objects, groups, copies (tower/3)",
                default: "every person, and what the cameras want",
                about: "What to ask about.",
            },
            AT,
            Arg {
                name: "--place",
                value: "X,Y",
                required: false,
                unit: "metres",
                default: "none",
                about: "Ask a pool for its height, normal and depth at a world point.",
            },
            Arg {
                name: "--range",
                value: "A..B",
                required: false,
                unit: "two moments",
                default: "none",
                about: "Every frame between them; the answer is the worst one.",
            },
            Arg {
                name: "--shot",
                value: "NAME",
                required: false,
                unit: "name of a shot",
                default: "every shot",
                about: "Every frame of one shot; the answer is the worst one.",
            },
            Arg {
                name: "--xy",
                value: "X,Y",
                required: false,
                unit: "metres: X,Y or [X,Y]",
                default: "none",
                about: "Ask the highest surface height in metres at world (X, Y) on the named object(s) or whole scene.",
            },
            Arg {
                name: "--below",
                value: "X,Y,Z",
                required: false,
                unit: "metres",
                default: "none",
                about: "Find an upward-facing surface below a world point.",
            },
            Arg {
                name: "--most",
                value: "M",
                required: false,
                unit: "metres",
                default: "1000",
                about: "Maximum depth for --below.",
            },
            Arg {
                name: "--between",
                value: "A B",
                required: false,
                unit: "two X,Y,Z world points in metres",
                default: "none",
                about: "Find the first solid surface along the segment.",
            },
            Arg {
                name: "--sweep",
                value: "A B",
                required: false,
                unit: "two X,Y,Z world points in metres",
                default: "none",
                about: "Sweep an upright capsule with its feet on the segment. Alpha-cut triangles act as whole faces.",
            },
            Arg {
                name: "--radius",
                value: "R",
                required: false,
                unit: "metres",
                default: "required with --sweep",
                about: "Radius of each cap and the cylinder between them.",
            },
            Arg {
                name: "--height",
                value: "H",
                required: false,
                unit: "metres",
                default: "required with --sweep",
                about: "Full height including both caps.",
            },
            Arg {
                name: "--out",
                value: "PNG",
                required: false,
                unit: "path",
                default: "none",
                about: "Draw the query points over a picture of the scene. Uses the graphics card.",
            },
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom probe still_box --at 1.5",
            needs_gpu: false,
            expect: "For each name in_frame (yes, part, no), screen box in points, stands_on, gap_m, size_m. Over several frames also bad_frames and the first and last of them.",
        },
        errors: &[
            UNKNOWN_NAME, UNKNOWN_STRIKE, OUTSIDE, NO_SCENE, SOLID_UNKNOWN, SOLID_CANNOT,
            ErrorDoc {
                code: "water.rules",
                failure: Failure::Refused,
                when: "A pool requires film.rules set to 2.",
            },
            ErrorDoc {
                code: "water.too_fine",
                failure: Failure::Refused,
                when: "A pool needs more than 512 cells on an axis. The answer gives the spacing that fits.",
            },
            ErrorDoc {
                code: "water.overlap",
                failure: Failure::Refused,
                when: "Two pool footprints overlap.",
            },
            ErrorDoc {
                code: "water.bed_moves",
                failure: Failure::Refused,
                when: "The named bed moves during the film.",
            },
        ],
        next: "If something is outside, the answer names the change that brings it back.",
        needs_gpu: false,
        run: Action::Json(|rest| run(0, rest, probe)),
    },
    Command {
        path: &["pick"],
        topic: "changing",
        summary: "What is at this point of the picture: object, stone, look, distance.",
        usage: "rendom pick --at T --screen X Y [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                required: true,
                default: "none (required)",
                ..AT
            },
            Arg {
                name: "--screen",
                value: "X Y",
                required: true,
                unit: "points: 0 0 is the upper left corner, 100 100 the lower right one",
                default: "none (required)",
                about: "The point of the picture.",
            },
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom pick --at 1.5 --screen 50 60",
            needs_gpu: true,
            expect: "data.object, data.stone, data.look and data.distance_m; object is null where nothing is.",
        },
        errors: &[
            UNKNOWN_STRIKE,
            OUTSIDE,
            NO_SCENE,
            ErrorDoc {
                code: "table.stale",
                failure: Failure::Refused,
                when: "The stones of an object are out of date; the answer names the command that makes them.",
            },
        ],
        next: "Look at the object it names: rendom scene show NAME.",
        needs_gpu: true,
        run: Action::Json(|rest| run(1, rest, pick)),
    },
    Command {
        path: &["camera", "solve"],
        topic: "camera",
        summary: "Where the wishes of a shot put the camera; changes nothing.",
        usage: "rendom camera solve [SHOT] [--at T] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "[shot]",
                value: "",
                required: false,
                unit: "name of a shot",
                default: "the first shot",
                about: "The shot.",
            },
            Arg {
                default: "the first key of the shot",
                about: "The camera at this moment, also between two keys.",
                ..AT
            },
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom camera solve near",
            needs_gpu: false,
            expect: "data.pos, data.target, data.vfov, and data.wishes with asked and got for each wish.",
        },
        errors: &[
            UNKNOWN_NAME,
            NO_SCENE,
            ErrorDoc {
                code: "camera.no_answer",
                failure: Failure::Refused,
                when: "The wishes cannot be met, or one is written wrongly; the answer names it.",
            },
            ErrorDoc {
                code: "camera.too_many",
                failure: Failure::Refused,
                when: "More than three wishes, or wishes about two things.",
            },
            ErrorDoc {
                code: "place.circle",
                failure: Failure::Refused,
                when: "The camera wants a thing that is itself placed by the screen.",
            },
            OUTSIDE,
        ],
        next: "Ask what is in the picture: rendom probe --shot SHOT.",
        needs_gpu: false,
        run: Action::Json(|rest| run(2, rest, solve)),
    },
];

fn run(index: usize, rest: &[String], work: fn(&Words) -> Answer) -> Envelope {
    let command = &COMMANDS[index];
    match Words::read(command, rest) {
        Ok(words) => words.envelope(command.name(), work(&words)),
        Err(error) => Envelope {
            command: command.name(),
            result: Err(error),
        },
    }
}

/// The times of the film; without a time file 24 frames per second up to the end of the last shot.
fn film_time(words: &Words, scene: &Scene) -> Result<FilmTime, Error> {
    if let Some(time) = words.time()? {
        return Ok(time);
    }
    let strikes = Strikes::default();
    let mut end = Tick(0);
    for shot in &scene.shots {
        end = end.max(shot.to.resolve(&strikes)?);
    }
    Ok(FilmTime {
        rate: FrameRate::new(24, 1)?,
        end,
        strikes,
    })
}

/// A probe with what was counted over several frames.
type Probed = (Name, ObjectProbe, Value);

fn parse_xy(words: &Words, flag: &str, text: &str) -> Result<[f64; 2], Error> {
    let trimmed = text.trim().trim_start_matches('[').trim_end_matches(']');
    let parts: Vec<&str> = if trimmed.contains(',') {
        trimmed.split(',').map(str::trim).collect()
    } else {
        trimmed.split_whitespace().collect()
    };
    if parts.len() != 2 {
        return Err(words.wrong(format!("{flag} {text} is not X,Y (for example {flag} 12,42)")));
    }
    let x: f64 = parts[0]
        .parse()
        .ok()
        .filter(|v: &f64| v.is_finite())
        .ok_or_else(|| words.wrong(format!("{flag} {text}: \"{}\" is not a finite number", parts[0])))?;
    let y: f64 = parts[1]
        .parse()
        .ok()
        .filter(|v: &f64| v.is_finite())
        .ok_or_else(|| words.wrong(format!("{flag} {text}: \"{}\" is not a finite number", parts[1])))?;
    Ok([x, y])
}

fn probe_xy(words: &Words, xy_text: &str) -> Answer {
    if ["--at", "--range", "--shot"].iter().any(|flag| words.has(flag)) {
        return Err(words.wrong("--xy cannot be combined with --at, --range or --shot"));
    }
    let [x, y] = parse_xy(words, "--xy", xy_text)?;
    let laid = Laid::read(&words.scene(), &words.strikes()?)?;
    let scene = &laid.solved.scene;
    let known: Vec<&str> = scene
        .objects
        .iter()
        .map(|o| o.name.as_str())
        .chain(scene.groups.iter().map(|g| g.name.as_str()))
        .collect();

    let query_entity = |name: &str| -> Result<(Option<f64>, f64, bool), Error> {
        if let Some(obj) = scene.object(name) {
            return Ok(laid.surfaces.query_object(obj, x, y));
        }
        if let Some((_, members)) = laid
            .solved
            .group_members
            .iter()
            .find(|(g, _)| g.as_str() == name)
        {
            let mut best_h: Option<f64> = None;
            let mut best_top = f64::NEG_INFINITY;
            let mut any_surface = false;
            for m in members {
                if let Some(obj) = scene.object(m.as_str()) {
                    let (h, top, is_surf) = laid.surfaces.query_object(obj, x, y);
                    best_top = best_top.max(top);
                    any_surface |= is_surf;
                    if let Some(h) = h {
                        best_h = Some(best_h.map_or(h, |b| b.max(h)));
                    }
                }
            }
            return Ok((best_h, best_top, any_surface));
        }
        let near = nearest_names(name, known.iter().copied(), 5);
        Err(Error::new(
            Failure::NotFound,
            "scene.unknown_name",
            format!("no object or group \"{name}\"; nearest: {}", near.join(", ")),
            "rendom scene show",
        ))
    };

    if words.plain.len() == 1 {
        let name = &words.plain[0];
        let (height, box_top, is_surface) = query_entity(name)?;
        let mut data = json!({
            "x": x,
            "y": y,
            "surface": name,
            "height_m": height,
            "box_top_m": box_top,
            "on_surface": height.is_some(),
            "from_mesh": is_surface,
        });
        if height.is_none() {
            data["note"] = json!(format!("({x}, {y}) is outside the surface footprint of \"{name}\""));
        }
        let next = vec![format!(
            "rendom scene add OBJECT on={name} at=[{x},{y}] --by NAME"
        )];
        return Ok((tidy(data), next));
    }

    let targets: Vec<String> = if words.plain.is_empty() {
        scene
            .objects
            .iter()
            .filter(|o| {
                o.class != "air"
                    && !matches!(
                        o.build,
                        rendom_scene::Build::Volume { .. } | rendom_scene::Build::Points { .. }
                    )
            })
            .map(|o| o.name.to_string())
            .collect()
    } else {
        words.plain.clone()
    };

    let mut per_surface = serde_json::Map::new();
    let mut highest: Option<(String, f64)> = None;
    for name in &targets {
        let (height, box_top, is_surface) = query_entity(name)?;
        if let Some(h) = height
            && highest.as_ref().is_none_or(|(_, bh)| h > *bh)
        {
            highest = Some((name.clone(), h));
        }
        if !words.plain.is_empty() || height.is_some() {
            per_surface.insert(
                name.clone(),
                json!({
                    "height_m": height,
                    "box_top_m": box_top,
                    "on_surface": height.is_some(),
                    "from_mesh": is_surface,
                }),
            );
        }
    }
    let data = json!({
        "x": x,
        "y": y,
        "height_m": highest.as_ref().map(|(_, h)| *h),
        "surface": highest.as_ref().map(|(s, _)| s.as_str()),
        "surfaces": per_surface,
    });
    let next = match highest {
        Some((ref surf, _)) => vec![format!(
            "rendom scene add OBJECT on={surf} at=[{x},{y}] --by NAME"
        )],
        None => vec!["rendom scene show".to_owned()],
    };
    Ok((tidy(data), next))
}

fn probe(words: &Words) -> Answer {
    let solid_flags = ["--below", "--between", "--sweep", "--most", "--radius", "--height", "--out"];
    if let Some(place) = words.get("--place") {
        if solid_flags.iter().chain(&["--xy", "--range", "--shot"]).any(|flag| words.has(flag)) {
            return Err(words.wrong("--place requires a single pool query"));
        }
        return probe_water(words, place);
    }
    if solid_flags.iter().any(|flag| words.has(flag)) {
        return probe_solid(words);
    }
    if let Some(xy) = words.get("--xy") {
        return probe_xy(words, xy);
    }
    let given = ["--at", "--range", "--shot"].iter().filter(|flag| words.has(flag)).count();
    if given > 1 {
        return Err(words.wrong("take one of --at, --range and --shot"));
    }
    let laid = Laid::read(&words.scene(), &words.strikes()?)?;
    let time = film_time(words, &laid.solved.scene)?;
    let solved = &laid.solved;
    let scene_path = words.scene();
    let folder = scene_path.parent().filter(|path| !path.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let snapshot = load::snapshot(&solved.scene, &time, folder, Some(&scene_path))?;
    let film = snapshot.film();
    let surfaces = Some(&laid.surfaces as &dyn rendom_layout::SurfaceSampler);
    let mut names: Vec<&str> = words.plain.iter().map(String::as_str).collect();
    if names.is_empty() && default_probe_targets(solved).is_empty() {
        // Nobody is there and no camera wants anything: then every thing but the ground.
        let things = solved.scene.objects.iter().filter(|object| object.class != "stage");
        for object in things {
            let owner = laid.owner(object.name.as_str());
            if !names.contains(&owner) {
                names.push(owner);
            }
        }
    }
    let counted = |found: std::collections::BTreeMap<Name, rendom_layout::RangeProbe>,
                   shot: Option<&str>|
     -> Vec<Probed> {
        let one = |(name, range): (Name, rendom_layout::RangeProbe)| {
            let mut counts = json!({
                "bad_frames": range.bad_frames,
                "total_frames": range.total_frames,
                "first_bad_frame": range.first_bad_frame,
                "last_bad_frame": range.last_bad_frame,
            });
            if let Some(shot) = shot {
                counts["shot"] = json!(shot);
            }
            (name, range.worst, counts)
        };
        found.into_iter().map(one).collect()
    };
    let mut found: Vec<Probed> = Vec::new();
    if let Some(at) = words.get("--at") {
        let when = moment(at, Some(&time))?;
        let state = film.state_at(when.resolve(&film.time.strikes)?)?;
        let probed = probe_layout_state(solved, &state, at, Some(time.rate), &names, surfaces)?;
        found.extend(probed.into_iter().map(|(name, probe)| (name, probe, json!({}))));
    } else if let Some(range) = words.get("--range") {
        let (from, to) = range
            .split_once("..")
            .ok_or_else(|| words.wrong(format!("--range {range} is not A..B")))?;
        let [from, to] = [moment(from, Some(&time))?, moment(to, Some(&time))?];
        found = counted(
            probe_film_range(film, Some(solved), from.resolve(&film.time.strikes)?,
                to.resolve(&film.time.strikes)?, &names, surfaces)?,
            None,
        );
    } else {
        let shots = match words.get("--shot") {
            Some(shot) => vec![shot],
            None => solved.scene.shots.iter().map(|shot| shot.name.as_str()).collect(),
        };
        for shot in shots {
            for one in counted(
                probe_film_shot(film, Some(solved), shot, &names, surfaces)?,
                Some(shot),
            ) {
                let worse = |old: &Probed| one.1.inside_share < old.1.inside_share;
                match found.iter_mut().find(|(name, ..)| *name == one.0) {
                    Some(old) if worse(old) => *old = one,
                    Some(_) => {}
                    None => found.push(one),
                }
            }
        }
    }

    let mut data = json!({});
    let mut next = Vec::new();
    for (name, mut probe, counts) in found {
        let landing = landing(&laid, film, &name, &mut probe)?;
        probe.next = repairs(&laid, &scene_path, &name, &probe, film);
        next.extend(probe.next.clone());
        let mut one = tidy(json!(probe));
        if let (Some(one), Some(counts)) = (one.as_object_mut(), counts.as_object()) {
            one.extend(counts.clone());
            // What only a picture could tell, and what there is nothing to say about.
            let empty = |key: &str, value: &Value| match key {
                "next" | "covered" | "contrast" | "null_because" => true,
                "first_bad_frame" | "last_bad_frame" => value.is_null(),
                "maybe_covered_by" => *value == json!([]),
                _ => false,
            };
            one.retain(|key, value| !empty(key, value));
            if let Some(&sink) = solved.sink.get(&name)
                && sink > 0.0
            {
                one.insert("sink_m".into(), tidy(json!(sink)));
            }
            let is_person = solved.scene.object(name.as_str()).is_some_and(|object| object.class == "person");
            let why = match (&words.plain[..], is_person, solved.wanted_subjects.contains(&name)) {
                ([_, ..], ..) => "you named it",
                (_, true, _) => "a person is always asked for; name others: rendom probe NAME",
                (_, _, true) => "the camera of a shot wishes it; name others: rendom probe NAME",
                _ => "there is no person and no wish, so all but the ground is asked for",
            };
            one.insert("why".into(), json!(why));
            if let Some(landing) = landing {
                one.insert("flies".into(), json!(landing));
            }
            let frames = counts.get("total_frames").unwrap_or(&Value::Null);
            let moment = match (counts.get("shot").and_then(Value::as_str), words.get("--range")) {
                (Some(shot), _) => format!("the worst of the {frames} frames of shot {shot}"),
                (_, Some(range)) => format!("the worst of the {frames} frames of {range}"),
                _ => "the time you gave".to_owned(),
            };
            one.insert("why_this_frame".into(), json!(moment));
        }
        data[name.as_str()] = one;
    }
    next.dedup();
    if next.is_empty() {
        let middle = data.as_object().and_then(|all| all.values().next()?["tick"].as_i64());
        let frame = middle.map_or(0, |tick| time.rate.tick_to_frame(Tick(tick)));
        next.push(format!("rendom frame --at {frame}f"));
    }
    Ok((data, next))
}

fn probe_water(words: &Words, place: &str) -> Answer {
    let [pool] = words.exactly::<1>("one pool name")?;
    let pool = Name::new(pool)?;
    let at = words.get("--at").ok_or_else(|| words.wrong("--place needs --at T"))?;
    let place = parse_xy(words, "--place", place)?.map(|axis| axis as f32);
    if !place.into_iter().all(f32::is_finite) {
        return Err(words.wrong("--place is outside the range of world coordinates"));
    }
    let path = words.scene();
    let loaded = load::scene(&path, || words.strikes())?;
    let time = film_time(words, &loaded.scene)?;
    let folder = path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let snapshot = load::snapshot(&loaded.scene, &time, folder, Some(&path))?;
    let film = snapshot.film();
    let tick = moment(at, Some(film.time))?.resolve(&film.time.strikes)?;
    let water = Water::prepare(film, &pool)?;
    let surface = water.at(place, tick).map(|surface| {
        json!({
            "height_m": surface.height, "normal": surface.up, "depth_m": surface.depth,
            "velocity_m_s": surface.velocity,
        })
    });
    Ok((json!({"pool": pool, "tick": tick.0, "place_m": place, "surface": surface}), Vec::new()))
}

/// A thing that flies, or whose support does, stands on nothing yet. Its contact is judged where both have landed: at
/// the next such frame, else at the last one before. Says so, or that there is none in the film.
fn landing(laid: &Laid, film: Film<'_>, name: &Name, probe: &mut ObjectProbe) -> Result<Option<String>, Error> {
    let solved = &laid.solved;
    let time = film.time;
    let obj_sink = solved.sink.get(name).copied().unwrap_or(0.0);
    let Some(support) = probe
        .stands_on
        .clone()
        .filter(|_| probe.gap_m.is_some_and(|gap| (gap + obj_sink).abs() > 0.011))
    else {
        return Ok(None);
    };
    let of = |name: &Name| solved.group_members.get(name).cloned().unwrap_or_else(|| vec![name.clone()]);
    // What the support of a declared `on` is follows from the scene; what lies nearest below follows from the flight.
    let mut own = of(name);
    own.extend(of(&support));
    let own: Vec<_> = solved.scene.objects.iter().filter(|object| own.contains(&object.name)).collect();
    let flying = |tick: Tick| -> Result<bool, Error> {
        let state = film.state_at(tick)?;
        Ok(own.iter().any(|object| {
            let now = state.object(object.name.as_str()).and_then(|state| state.space().ok());
            let rest = object_world_box(object);
            now.is_none_or(|now| (0..3).any(|i| (now.middle[i] - rest.middle[i]).abs() > 1e-4 || (now.size[i] - rest.size[i]).abs() > 1e-4))
        }))
    };
    if !flying(probe.tick)? {
        return Ok(None);
    }
    let here = time.rate.tick_to_frame(probe.tick);
    let end = time.rate.tick_to_frame(time.end);
    let mut landed = None;
    for frame in (here + 1..end).chain((0..here).rev()) {
        // Between two shots nobody asks.
        if matches!(flying(time.rate.frame_to_tick(frame)), Ok(false)) {
            landed = Some(frame);
            break;
        }
    }
    let Some(frame) = landed else {
        probe.gap_m = None;
        return Ok(Some(format!("at frame {here} it or {support} is in the air, and in no frame of the film both rest, so nobody can say how it stands")));
    };
    let state = film.state_at(time.rate.frame_to_tick(frame))?;
    let surfaces = Some(&laid.surfaces as &dyn rendom_layout::SurfaceSampler);
    let there = probe_layout_state(
        solved,
        &state,
        &format!("{:.3}s", state.tick.seconds()),
        Some(time.rate),
        &[name.as_str()],
        surfaces,
    )?;
    let there = there.into_values().next();
    probe.stands_on = there.as_ref().and_then(|there| there.stands_on.clone());
    probe.gap_m = there.and_then(|there| there.gap_m);
    Ok(Some(format!("at frame {here} it or {support} is in the air; stands_on and gap_m are those of frame {frame}, where both rest")))
}

/// The commands that bring a thing back into the picture or onto its ground. They change the
/// object of the text, not one member of it.
fn repairs(laid: &Laid, scene_file: &Path, name: &Name, probe: &ObjectProbe, film: Film<'_>) -> Vec<String> {
    let time = film.time;
    let owner = laid.owner(name.as_str());
    let written = |list: &str| -> Value {
        let list = laid.written.get(list).and_then(Value::as_array);
        list.into_iter().flatten().find(|one| one["name"] == owner).cloned().unwrap_or_default()
    };
    let (object, is_group) = (written("objects"), !written("groups").is_null());
    let mut next = Vec::new();
    let screen = probe.screen.filter(|_| matches!(probe.in_frame, InFrame::Part | InFrame::No));
    let state = film.state_at(probe.tick).ok();
    if let Some(screen) = screen {
        let camera = state.as_ref().and_then(|state| camera_for(laid, scene_file, name, screen, probe, state, time));
        let wide = screen.width();
        // A little room to the edge of the picture.
        let wanted = screen.mid_x().clamp((wide / 2.0 + 5.0).min(50.0), (95.0 - wide / 2.0).max(50.0));
        let aside = wanted - screen.mid_x();
        if let Some(camera) = camera {
            next.push(camera);
        } else if aside.abs() > 1e-6 && !object["screen"].is_null() {
            next.push(format!("rendom scene set {owner}.screen.x {:.0} --dry-run", wanted));
        } else if let Some(state) = state.as_ref().filter(|_| aside.abs() > 1e-6) {
            let [across, down] = laid.solved.scene.frame.map(f64::from);
            let half = f64::from(state.camera.vfov).to_radians() * 0.5;
            let metres = aside / 100.0 * 2.0 * probe.depth_m * half.tan() * across / down;
            // The picture's right in the world.
            let right = state.camera.axes()[0];
            let [x, y] = [right[0], right[1]].map(|way| (f64::from(way) * metres * 10.0).round() / 10.0);
            let has = |key: &str| object.get(key).is_some();
            let numbered = has("at") || ((has("left_of") || has("right_of")) && y == 0.0);
            if [x, y] == [0.0, 0.0] {
                // Less than anybody would see.
            } else if numbered || is_group {
                next.push(format!("rendom scene move {owner} {x} {y} 0 --dry-run"));
            } else {
                let old = |axis: usize| object["aside"].get(axis).and_then(Value::as_f64).unwrap_or(0.0);
                let [x, y] = [x + old(0), y + old(1)].map(|metres| (metres * 10.0).round() / 10.0);
                next.push(format!("rendom scene set {owner}.aside [{x},{y}] --dry-run"));
            }
        }
        if next.is_empty()
            && let Some(state) = &state
        {
            next.push(format!("rendom camera solve {}", state.shot));
        }
    } else if probe.in_frame == InFrame::No {
        if let Some(state) = state {
            next.push(format!("rendom camera solve {}", state.shot));
        }
    } else if probe.in_frame == InFrame::Unknown {
        next.push(format!("rendom frame --at {}f", time.rate.tick_to_frame(probe.tick)));
    }
    let obj_sink = laid.solved.sink.get(name).copied().unwrap_or(0.0);
    if let Some(gap) = probe.gap_m.filter(|gap| (gap + obj_sink).abs() > 0.011) {
        if object.get("on").is_some() {
            next.push(format!("rendom scene set {owner}.lift 0 --dry-run"));
        } else if object.get("at").is_some() {
            next.push(format!("rendom scene move {owner} 0 0 {} --dry-run", tidy(json!(-gap))));
        }
    }
    next
}

/// The camera is changed, not the thing, if a wish holds the thing where it is in the picture, if
/// it is too large for the picture, or if it is cut above or below.
fn camera_for(
    laid: &Laid,
    scene_file: &Path,
    name: &Name,
    screen: ScreenBox,
    probe: &ObjectProbe,
    state: &FrameState,
    time: &FilmTime,
) -> Option<String> {
    let shot = laid.solved.scene.shots.iter().find(|shot| shot.name == state.shot)?;
    let at_or_before = |key: &&CameraKey| key.at.resolve(&time.strikes).is_ok_and(|at| at <= probe.tick);
    let key = shot.camera.iter().take_while(at_or_before).count().saturating_sub(1);
    let all = wishes(&laid.written);
    let mut of_shot = all.iter().filter(|wish| wish.shot == state.shot.as_str() && wish.key == key);
    let owner = laid.owner(name.as_str());
    if let Some(wish) = of_shot.clone().find(|wish| wish.thing == owner || wish.thing == name.as_str()) {
        return Some(match laid.height_that_fits(scene_file, wish, probe.tick) {
            Some(height) if height < wish.height => format!("rendom scene set {} {height} --dry-run", wish.path),
            _ => format!("rendom scene set {} 50 --dry-run", wish.path.replace(".height", ".x")),
        });
    }
    let (wide, high) = (screen.width(), screen.height());
    let up_or_down = screen.y0 < 0.0 || screen.y1 > 100.0;
    if wide <= 95.0 && high <= 95.0 && !up_or_down {
        return None;
    }
    if of_shot.next().is_some() {
        // The camera follows another thing: smaller there means more round it.
        let wish = all.iter().find(|wish| wish.shot == state.shot.as_str() && wish.key == key)?;
        let times = (90.0 / wide.max(high)).min(0.9);
        return Some(format!("rendom scene set {} {:.0} --dry-run", wish.path, (wish.height * times).max(1.0)));
    }
    let written = laid.written["shots"].as_array()?.iter().find(|one| one["name"] == state.shot.as_str())?;
    let step = if written["camera"].is_array() { format!(".{key}") } else { String::new() };
    let camera = &shot.camera.get(key)?.camera;
    let round = |x: f64| (x * 10.0).round() / 10.0;
    if wide > 95.0 || high > 95.0 {
        // So far back on its own line that nine tenths of the picture hold it.
        let times = wide.max(high) / 90.0;
        let back = |i: usize| {
            let (from, to) = (f64::from(camera.target[i]), f64::from(camera.pos[i]));
            round(from + (to - from) * times)
        };
        return Some(format!(
            "rendom scene set {}.camera{step}.pos [{},{},{}] --dry-run",
            state.shot, back(0), back(1), back(2)
        ));
    }
    let off = screen.mid_y() - screen.mid_y().clamp(high / 2.0 + 5.0, 95.0 - high / 2.0);
    let far = (0..3).map(|i| f64::from(camera.target[i] - camera.pos[i]).powi(2)).sum::<f64>().sqrt();
    let metres = off / 100.0 * 2.0 * far * (f64::from(camera.vfov).to_radians() * 0.5).tan();
    let z = round(f64::from(camera.target[2]) - metres);
    Some(format!("rendom scene set {}.camera{step}.target.z {z} --dry-run", state.shot))
}

/// What of the wished things the edge of the picture cuts off, and the height that would fit.
fn cut_off(laid: &Laid, scene_file: &Path, shot: &rendom_scene::Shot, at: Option<Tick>) -> Result<(Vec<Value>, Vec<String>), Error> {
    let (mut cut, mut next) = (Vec::new(), Vec::new());
    for wish in wishes(&laid.written).iter().filter(|wish| wish.shot == shot.name.as_str()) {
        let Some(key) = shot.camera.get(wish.key) else {
            continue;
        };
        let tick = key.at.resolve(&laid.strikes)?;
        if at.is_some_and(|at| at != tick) {
            continue;
        }
        let Some(screen) = laid.on_screen(&wish.thing, tick) else {
            continue;
        };
        let edges = [("left", screen.x0 < 0.0), ("right", screen.x1 > 100.0), ("top", screen.y0 < 0.0), ("bottom", screen.y1 > 100.0)];
        let sides: Vec<&str> = edges.iter().filter(|(_, cut)| *cut).map(|(side, _)| *side).collect();
        if sides.is_empty() {
            continue;
        }
        let fits = laid.height_that_fits(scene_file, wish, tick);
        cut.push(json!({"thing": wish.thing, "at": key.at, "sides": sides, "screen": screen, "height": wish.height, "height_that_fits": fits}));
        next.extend(fits.map(|height| format!("rendom scene set {} {height} --dry-run", wish.path)));
    }
    Ok((cut, next))
}

fn solve(words: &Words) -> Answer {
    if words.plain.len() > 1 {
        return Err(words.wrong("one shot at a time"));
    }
    let path = words.scene();
    let laid = Laid::read(&path, &words.strikes()?)?;
    let authored_time = film_time(words, &laid.solved.scene)?;
    let snapshot = if words.has("--at") && load::needs_performance(&laid.solved.scene) {
        let folder = path.parent().filter(|path| !path.as_os_str().is_empty()).unwrap_or(Path::new("."));
        Some(load::snapshot(&laid.solved.scene, &authored_time, folder, Some(&path))?)
    } else {
        None
    };
    let time = snapshot.as_ref().map_or(&authored_time, |snapshot| snapshot.film().time);
    let shots = &laid.solved.scene.shots;
    let named = words.plain.first();
    let shot = match named {
        Some(name) => shots.iter().find(|shot| shot.name.as_str() == name),
        None => shots.first(),
    };
    let shot = shot.ok_or_else(|| {
        let known = shots.iter().map(|shot| shot.name.as_str());
        let near = nearest_names(named.map_or("", String::as_str), known, 5).join(", ");
        Error::new(
            Failure::NotFound,
            "scene.unknown_name",
            format!("no shot \"{}\"; nearest: {near}", named.map_or("", String::as_str)),
            "rendom scene show",
        )
    })?;
    let reports = laid.solved.camera_reports.get(&shot.name).cloned().unwrap_or_default();
    let mut data = match words.get("--at") {
        None => json!(reports.first()),
        Some(at) => {
            let tick = moment(at, Some(time))?.resolve(&time.strikes)?;
            let state = if let Some(snapshot) = &snapshot {
                snapshot.film().state_at(tick)?
            } else {
                rendom_scene::state_at(&laid.solved.scene, &time.strikes, tick)?
            };
            if state.shot != shot.name {
                return Err(Error::new(
                    Failure::NotFound,
                    "clock.outside",
                    format!("{at} lies in shot \"{}\", not in \"{}\"", state.shot, shot.name),
                    format!("rendom camera solve {} --at {at}", state.shot),
                ));
            }
            let mut wishes = json!([]);
            for (key, report) in shot.camera.iter().zip(&reports) {
                if key.at.resolve(&time.strikes)? == tick {
                    wishes = json!(report.wishes);
                }
            }
            let camera = state.camera;
            json!({"pos": camera.pos, "target": camera.target, "vfov": camera.vfov, "shift": camera.shift, "wishes": wishes})
        }
    };
    if reports.len() > 1 && !words.has("--at") {
        let keys = shot.camera.iter().zip(&reports);
        data["keys"] = keys
            .map(|(key, report)| json!({"at": key.at, "pos": report.pos, "target": report.target, "wishes": report.wishes}))
            .collect();
    }
    data["shot"] = json!(shot.name);
    let at = words.get("--at").map(|at| moment(at, Some(time))?.resolve(&time.strikes)).transpose()?;
    let (cut, mut next) = cut_off(&laid, &path, shot, at)?;
    if !cut.is_empty() {
        data["cut_by_the_edge"] = json!(cut);
        data["note"] = json!("all wishes are met, and still the picture does not show the whole of it");
    }
    next.push(format!("rendom probe --shot {}", shot.name));
    Ok((tidy(data), next))
}

fn probe_solid(words: &Words) -> Answer {
    let queries = ["--below", "--between", "--sweep"];
    let mut given = queries.into_iter().filter(|flag| words.has(flag));
    let query = given
        .next()
        .ok_or_else(|| words.wrong("give --below, --between or --sweep"))?;
    if given.next().is_some()
        || ["--xy", "--range", "--shot"]
            .into_iter()
            .any(|flag| words.has(flag))
    {
        return Err(words.wrong("use one solid query at a single moment"));
    }
    if words.plain.len() > 1 {
        return Err(words.wrong("give at most one name for a solid query"));
    }
    if (query != "--below" && words.has("--most"))
        || (query != "--sweep" && (words.has("--radius") || words.has("--height")))
    {
        return Err(
            words.wrong("--most goes with --below, and --radius and --height go with --sweep")
        );
    }

    let point = |text: &str| -> Result<Vec3, Error> {
        let values = text.split(',').map(str::trim).map(str::parse::<f32>);
        let values = values.collect::<Result<Vec<_>, _>>().unwrap_or_default();
        match values.as_slice() {
            &[x, y, z] if [x, y, z].into_iter().all(f32::is_finite) => Ok([x, y, z]),
            _ => Err(words.wrong(format!("give world coordinates as X,Y,Z, got \"{text}\""))),
        }
    };
    let value = words.get(query).expect("a selected query has its value");
    let (from, to, most) = if query == "--below" {
        let from = point(value)?;
        let most = words.number::<f32>("--most")?.unwrap_or(1000.0);
        (from, sub(from, [0.0, 0.0, most]), most)
    } else {
        let (from, to) = value.split_once(' ').expect("two points from Words");
        (point(from)?, point(to)?, 0.0)
    };
    let body = if query == "--sweep" {
        let radius = words
            .number("--radius")?
            .ok_or_else(|| words.wrong("--sweep needs --radius R"))?;
        let height = words
            .number("--height")?
            .ok_or_else(|| words.wrong("--sweep needs --height H"))?;
        Some(Capsule { radius, height })
    } else {
        None
    };

    let name = words
        .plain
        .first()
        .map(|name| Name::new(name))
        .transpose()?;
    let what = match &name {
        Some(name) => What::Only(name),
        None if query == "--below" => What::Ground,
        None => What::Walls,
    };
    let path = words.scene();
    let loaded = load::scene(&path, || words.strikes())?;
    let time = film_time(words, &loaded.scene)?;
    let folder = path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let (snapshot, solid) = load::with_solid(&loaded.scene, &time, folder, Some(&path))?;
    let film = snapshot.film();
    let time = film.time;
    let tick = match words.get("--at") {
        Some(at) => moment(at, Some(time))?.resolve(&time.strikes)?,
        None => film
            .scene
            .shots
            .first()
            .map(|shot| shot.from.resolve(&time.strikes))
            .transpose()?
            .unwrap_or(Tick(0)),
    };
    let state = film.state_at(tick)?;
    let here = solid.at(film, &state)?;
    let mut share = None;
    let touch = match body {
        Some(body) => here.sweep(body, from, to, what)?.map(|hit| {
            share = Some(hit.share);
            hit.touch
        }),
        None if query == "--below" => here.below(from, most, what)?,
        None => here.between(from, to, what)?,
    };
    let contact = touch.as_ref().map(|touch| {
        let name = state.objects.iter().find(|object| object.id == touch.thing).map(|object| &object.name);
        json!({"thing": name, "id": touch.thing.0, "place_m": touch.place, "normal": touch.up, "look": touch.look,
            "distance_m": touch.distance_m, "share": touch.share})
    });
    let left_out: Vec<_> = here.left_out().collect();
    let mut answer = json!({
        "query": &query[2..], "tick": tick.0, "shot": state.shot, "from_m": from, "to_m": to,
        "hit": contact, "left_out": left_out,
    });
    let reached = share.map_or(to, |part| add(from, scale(sub(to, from), part)));
    if let Some(body) = body {
        answer["share"] = json!(share.unwrap_or(1.0));
        answer["reached_m"] = json!(reached);
        answer["radius_m"] = json!(body.radius);
        answer["height_m"] = json!(body.height);
    }
    if let Some(out) = words.get("--out") {
        let file = Path::new(out);
        if !file
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("png"))
        {
            return Err(words.wrong("--out needs a .png file"));
        }
        let tip = touch
            .as_ref()
            .map(|hit| (hit.place, add(hit.place, scale(hit.up, 0.25))));
        let destination = if query == "--below" {
            tip.map_or(to, |(place, _)| place)
        } else {
            to
        };
        let marks = [
            Some(from),
            Some(destination),
            share.map(|_| reached),
            tip.map(|(place, _)| place),
            tip.map(|(_, normal)| normal),
        ];
        answer["picture"] = solid_picture(file, film, &state, marks)?;
    }
    Ok((tidy(answer), Vec::new()))
}

fn solid_picture(
    file: &Path,
    film: Film<'_>,
    state: &FrameState,
    marks: [Option<Vec3>; 5],
) -> Result<Value, Error> {
    let failed = |message: String| {
        Error::new(
            Failure::Engine,
            "solid.picture",
            message,
            "check the picture path and the graphics card",
        )
    };
    // Keep the film clock where it has a frame at this tick. For an in-between tick,
    // a one-tick frame opens exactly when the query was taken.
    let at = film.time.rate.tick_to_frame(state.tick);
    let aligned = film.time.rate.frame_to_tick(at) == state.tick;
    let time = FilmTime {
        rate: if aligned {
            film.time.rate
        } else {
            FrameRate::new(rendom_core::TICKS_PER_SECOND as u32, 1)?
        },
        ..film.time.clone()
    };
    let frame = u32::try_from(time.rate.tick_to_frame(state.tick))
        .map_err(|error| failed(error.to_string()))?;
    let film = Film {
        time: &time,
        ..film
    };
    let quality = Quality {
        size: size_of(film.scene.frame),
        samples: 1,
        ..Quality::named(Quality::CLAY)?
    };
    let gpu = Device::new(DeviceOptions::default()).map_err(rendom_render::error::of_card)?;
    let mut renderer = Renderer::new(&gpu, film, &quality)?;
    let started = renderer.start(frame)?;
    let drawn = renderer.finish(started)?;
    let (width, height, rgb) = image_to_srgb_rgb8_bytes(&drawn.picture)?;
    let mut canvas = Canvas::new(width, height, [0; 3])?;
    canvas.blit_rgb8_resized(&rgb, width, height, 0, 0, width, height);

    let project = |place| {
        let (uv, _) = state.camera.screen(place, width as f32 / height as f32)?;
        uv.into_iter().all(|v| (0.0..1.0).contains(&v)).then(|| {
            [
                (uv[0] * width as f32) as i32,
                (uv[1] * height as f32) as i32,
            ]
        })
    };
    let px = marks.map(|mark| mark.and_then(project));
    let way = [101, 218, 254];
    let hit = [255, 158, 53];
    let stop = [255, 235, 103];
    for (a, b, colour) in [(0, 1, way), (3, 4, hit)] {
        if let (Some([x, y]), Some([u, v])) = (px[a], px[b]) {
            canvas.draw_line(x, y, u, v, colour);
        }
    }
    for (index, colour) in [way, way, stop, hit].into_iter().enumerate() {
        if let Some([x, y]) = px[index] {
            canvas.stroke_rect_inside(x - 5, y - 5, 11, 11, 2, [10, 14, 21]);
            canvas.stroke_rect_inside(x - 4, y - 4, 9, 9, 2, colour);
        }
    }
    let image = canvas.into_image()?;
    rendom_output::write_png(file, &image, rendom_output::PngWriteOptions::default())
        .map_err(|error| failed(error.to_string()))?;
    Ok(json!({
        "file": crate::commands::words::file(file), "size": [width, height],
        "pixels": {"from": px[0], "to": px[1], "reached": px[2], "contact": px[3], "normal_tip": px[4]},
    }))
}

/// The largest picture of this shape with whole pixels, not higher than a draft.
pub(super) fn size_of(frame: [u32; 2]) -> [u32; 2] {
    let (mut a, mut b) = (frame[0].max(1), frame[1].max(1));
    while b > 0 {
        (a, b) = (b, a % b);
    }
    let [across, down] = [frame[0] / a, frame[1] / a];
    let times = (960 / across.max(down).max(1)).max(1);
    [across * times, down * times]
}

/// The resolved geometry ID at a render pixel, including the part ID for a repeated mesh.
pub(super) fn pick_id(frame: &rendom_image::Frame, index: usize) -> Result<[u32; 2], Error> {
    frame.layer("ids")
        .and_then(|layer| layer.image().pixels().as_u32())
        .and_then(|ids| ids.get(2 * index..2 * index + 2)?.first_chunk().copied())
        .ok_or_else(|| Error::new(
            Failure::Engine,
            "render.no_layer",
            "the frame has no object IDs at that point",
            "this is a fault of the engine, not of the scene",
        ))
}

fn pick(words: &Words) -> Answer {
    words.exactly::<0>("no words but flags")?;
    let point = words.get("--screen").ok_or_else(|| words.wrong("--screen X Y is missing"))?;
    let at = words.get("--at").ok_or_else(|| words.wrong("--at T is missing"))?;
    let numbers: Vec<f64> = point.split(' ').filter_map(|word| word.parse().ok()).collect();
    let [x, y] = numbers[..] else {
        return Err(words.wrong(format!("--screen {point} is not two numbers")));
    };
    if ![x, y].iter().all(|v| (0.0..=100.0).contains(v)) {
        return Err(words.wrong(format!("--screen {point} is outside the picture, 0 to 100")));
    }
    let path = words.scene();
    let laid = Laid::read(&path, &words.strikes()?)?;
    let time = film_time(words, &laid.solved.scene)?;
    let loaded = load::scene(&path, || Ok(time.strikes.clone()))?;
    let scene = &loaded.scene;
    let tick = moment(at, Some(&time))?.resolve(&time.strikes)?;
    let frame = u32::try_from(time.rate.tick_to_frame(tick)).unwrap_or(u32::MAX);

    let quality = Quality {
        size: size_of(scene.frame),
        samples: 1,
        ..Quality::named(Quality::DEFAULT)?
    };
    let gpu = Device::new(DeviceOptions::default()).map_err(rendom_render::error::of_card)?;
    let folder = path.parent().unwrap_or(Path::new("."));
    let snapshot = crate::load::snapshot(scene, &time, folder, Some(&path))?;
    let film = snapshot.film();
    let mut renderer = Renderer::new(&gpu, film, &quality)?;
    let started = renderer.start(frame)?;
    let drawn = renderer.finish(started)?;
    log("pick", format!("frame {frame}, one sample, {:.1} ms on the card", drawn.report.gpu_ms));

    let [width, height] = quality.size;
    let cell = |share: f64, count: u32| ((share / 100.0 * f64::from(count)) as u32).min(count - 1);
    let [across, down] = [cell(x, width), cell(y, height)];
    let index = (down * width + across) as usize;
    let layer = |name: &str| {
        drawn.frame.layer(name).map(|layer| layer.image()).ok_or_else(|| {
            Error::new(Failure::Engine, "render.no_layer", format!("the frame has no layer {name}"), "this is a fault of the engine, not of the scene")
        })
    };
    let [object, stone] = pick_id(&drawn.frame, index)?;
    let depths = layer("depth")?.pixels().as_f32();
    let Some(depth) = depths.and_then(|depths| depths.get(index).copied()) else {
        return Err(Error::new(
            Failure::Engine,
            "render.no_layer",
            "the depth layer has another form",
            "this is a fault of the engine, not of the scene",
        ));
    };

    let mut data = json!({
        "at": at, "frame": frame, "screen": [x, y], "pixel": [across, down],
        "object": null, "stone": null, "look": null, "distance_m": null,
    });
    let Some(object) = scene.objects.iter().find(|one| one.id().0 == object && object != 0) else {
        data["what"] = json!("nothing is there: the ray meets no object, only sky or air");
        return Ok((data, vec!["rendom probe".into()]));
    };
    let state = film.state_at(time.rate.frame_to_tick(i64::from(frame)))?;
    let place = [across, down].map(|cell| cell as f32 + 0.5);
    let place = [place[0] / width as f32, place[1] / height as f32];
    let way = state.camera.direction(place, width as f32 / height as f32);
    let distance = depth / dot(way, state.camera.axes()[1]);

    let name = object.name.as_str();
    let owner = laid.owner(name);
    data["object"] = json!(owner);
    data["look"] = json!(object.look);
    data["distance_m"] = json!((f64::from(distance) * 1e3).round() / 1e3);
    if stone != rendom_core::hit::Hit::NO_PIECE {
        data["stone"] = json!(stone);
    }
    if owner != name {
        data["member"] = json!(name);
    }
    // What can be changed is the object of the text: one of its knobs, or its look.
    let objects = laid.written["objects"].as_array();
    let written = objects.into_iter().flatten().find(|one| one["name"] == owner);
    let written = written.unwrap_or(&Value::Null);
    let part = written["part"].as_str().unwrap_or_default();
    let knobs = laid.written["parts"][part]["with"].as_object();
    let change = match knobs.and_then(|knobs| knobs.iter().next()) {
        Some((knob, form)) => {
            let now = written["with"].get(knob).unwrap_or(&form["default"]);
            let now = now.as_str().map_or_else(|| now.to_string(), str::to_owned);
            format!("rendom scene set {owner}.with.{knob} {now} --dry-run")
        }
        None => format!("rendom scene set {owner}.look {} --dry-run", object.look),
    };
    Ok((data, vec![format!("rendom scene show {owner}"), change]))
}

#[cfg(test)]
mod solid_probe_tests {
    use super::*;
    use rendom_core::math::UPRIGHT;
    use rendom_core::{Column, Table};
    use rendom_scene::{Build, Performance, Performed, Scene, SceneId, Snapshot};
    use std::collections::BTreeMap;
    use std::io::Write;
    use std::sync::Arc;

    #[test]
    fn solid_probe_uses_the_named_commands() {
        let scene =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../rendom-solid/tests/fixtures/scene.json");
        let probe = |arguments: &[&str]| {
            let mut args = vec![
                "--scene".to_owned(),
                scene.to_string_lossy().into_owned(),
                "--at".to_owned(),
                "0".to_owned(),
            ];
            args.extend(arguments.iter().map(|value| (*value).to_owned()));
            let words = Words::read(&COMMANDS[0], &args).unwrap();
            super::probe(&words).map(|(data, _)| data)
        };
        let below = probe(&["--below", "-2.2,-1.7,2"]).unwrap();
        assert_eq!(below["hit"]["thing"], "slope");
        let wall = probe(&["--between", "1,-1,1", "1,1,1"]).unwrap();
        assert_eq!(wall["hit"]["thing"], "door");
        let clear = probe(&[
            "--sweep", "0,-1,0", "0,1,0", "--radius", ".3", "--height", "1.8",
        ])
        .unwrap();
        assert_eq!(clear["share"], 1.0);
        let blocked = probe(&[
            "--sweep", "0,-1,0", "0,1,0", "--radius", ".31", "--height", "1.8",
        ])
        .unwrap();
        assert_eq!(blocked["hit"]["thing"], "door");
        assert_eq!(
            probe(&["missing", "--below", "0,0,2"]).unwrap_err().code,
            "solid.unknown"
        );
    }

    #[test]
    #[ignore = "uses the card to compare 10,000 current geometry-pass rays"]
    fn solid_matches_current_geometry_pass() -> Result<(), Box<dyn std::error::Error>> {
        let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../rendom-solid/tests/fixtures");
        let mut scene = Scene::load_file(folder.join("scene.json"))?;
        scene
            .objects
            .retain(|object| matches!(object.build, Build::Mesh { .. }));
        let gone = scene
            .objects
            .iter_mut()
            .find(|object| object.name.as_str() == "gone")
            .unwrap();
        gone.at = [0.85, -2.0, 0.5];
        let gone_name = gone.name.clone();
        let gone_place = gone.at;
        let time = FilmTime {
            rate: FrameRate::new(24, 1)?,
            end: Tick(96_000),
            strikes: Strikes::default(),
        };
        let shots = scene
            .shots
            .iter()
            .enumerate()
            .map(|(index, shot)| {
                let from = Tick(index as i64 * 48_000);
                let end = from + Tick(48_000);
                let size = if index == 0 { [1.0; 3] } else { [0.0; 3] };
                let table = Table::default()
                    .with("place", Column::Vec3(vec![gone_place; 121]))
                    .with("turn", Column::Turn(vec![UPRIGHT; 121]))
                    .with("scale", Column::Vec3(vec![size; 121]));
                let window = Performed::new(
                    from,
                    end - Tick(1),
                    Some(end),
                    BTreeMap::from([(gone_name.clone(), table)]),
                    BTreeMap::new(),
                    Table::default(),
                    from,
                );
                (shot.name.clone(), Arc::new(window))
            })
            .collect();
        let of = SceneId::of(0, &scene, &time);
        let snapshot = Snapshot::unperformed(scene, time, &folder, 0)?
            .with_rows(Arc::new(Performance { of, shots }))?;
        let film = snapshot.film();
        let solid = Solid::prepare(&snapshot)?;
        assert!(solid.left_out().is_empty());
        let quality = Quality {
            size: [100, 50],
            samples: 1,
            ..Quality::named(Quality::CLAY)?
        };
        let gpu = Device::new(DeviceOptions::default())?;
        let mut renderer = Renderer::new(&gpu, film, &quality)?;
        let mut csv = std::env::var_os("RENDOM_SOLID_RAYS_CSV")
            .map(std::fs::File::create)
            .transpose()?
            .map(std::io::BufWriter::new);
        if let Some(csv) = &mut csv {
            writeln!(
                csv,
                "frame,x,y,cpu_id,gpu_id,cpu_depth_m,gpu_depth_m,error_m"
            )?;
        }
        let (mut count, mut id_errors, mut worst) = (0, 0, 0.0_f32);
        let mut hits = [BTreeMap::<u32, usize>::new(), BTreeMap::new()];
        for (index, frame) in [0_u32, 24].into_iter().enumerate() {
            let state = film.state_at(film.time.rate.frame_to_tick(i64::from(frame)))?;
            let here = solid.at(film, &state)?;
            let started = renderer.start(frame)?;
            let drawn = renderer.finish(started)?;
            let ids = drawn
                .frame
                .layer("ids")
                .unwrap()
                .image()
                .pixels()
                .as_u32()
                .unwrap();
            let depths = drawn
                .frame
                .layer("depth")
                .unwrap()
                .image()
                .pixels()
                .as_f32()
                .unwrap();
            let forward = state.camera.axes()[1];
            for y in 0..50 {
                for x in 0..100 {
                    // Sample zero in clay_rays.slang. Clay uses geometry's current ray pass.
                    let uv = [(x as f32 + 0.375) / 100.0, (y as f32 + 0.125) / 50.0];
                    let way = state.camera.direction(uv, 2.0);
                    let from = state.camera.pos;
                    let cpu = here.between(from, add(from, scale(way, 100.0)), What::Walls)?;
                    let (cpu_id, cpu_depth) = cpu.map_or((0, 0.0), |hit| {
                        (hit.thing.0, dot(sub(hit.place, from), forward))
                    });
                    let pixel = y * 100 + x;
                    let gpu_id = ids[2 * pixel];
                    let gpu_depth = depths[pixel];
                    let error = (cpu_depth - gpu_depth).abs() / dot(way, forward);
                    worst = worst.max(error);
                    id_errors += usize::from(cpu_id != gpu_id);
                    *hits[index].entry(gpu_id).or_default() += 1;
                    count += 1;
                    if let Some(csv) = &mut csv {
                        writeln!(
                            csv,
                            "{frame},{x},{y},{cpu_id},{gpu_id},{cpu_depth},{gpu_depth},{error}"
                        )?;
                    }
                }
            }
        }
        if let Some(csv) = &mut csv {
            csv.flush()?;
        }
        println!("{count} rays, {id_errors} ID differences, worst {worst:.7} m, hits {hits:?}");
        assert_eq!(count, 10_000);
        for name in ["door", "turning", "screen", "gone"] {
            assert!(
                hits[0].contains_key(&Name::new(name)?.object_id().0),
                "fixture misses {name}"
            );
        }
        assert!(!hits[1].contains_key(&gone_name.object_id().0));
        assert_eq!(id_errors, 0);
        assert!(worst <= 0.001);
        Ok(())
    }
}
