//! Authored sound edits and the shared resolution of film cues to sample positions.

use super::change::{Made, perform};
use super::{BASE_REV, BY, DRY_RUN, EXPECT_REV};
use crate::commands::of_output;
use crate::commands::probe::{SCENE, TIME};
use crate::commands::words::{Words, of_store};
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::{Digest, Envelope, Error, Failure, Setting, Tick};
use rendom_output::{OutputError, OutputErrorCode, write_atomically};
use rendom_scene::{
    Bus, Ease, Room, SOUND_KNOBS, Snapshot, Sound, SoundSettings, SoundStart, Track,
};
use rendom_sound::Sample;
use rendom_sound::film::{self, Clip, Mix, RATE, Read};
use rendom_sound::place::{FilePicker, InScene, Placement, Settings as PlaceSettings};
use rendom_sound::room::RoomSpec;
use rendom_store::{SceneOp, SceneStore};
use serde::Serialize;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read as _, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

type Answer = Result<(Value, Vec<String>), Error>;
const NEXT: &str = "rendom guide sound";
const CHANGE: &[Arg] = &[BY, SCENE, TIME, DRY_RUN, BASE_REV, EXPECT_REV];
const SETTINGS_ARGS: &[Arg] = &[
    Arg {
        required: false,
        default: "required when changing values",
        ..BY
    },
    SCENE,
    TIME,
    DRY_RUN,
    BASE_REV,
    EXPECT_REV,
];
const OUT: Arg = Arg {
    name: "--out",
    value: "WAV",
    required: true,
    unit: "path",
    default: "none (required)",
    about: "Write 48 kHz stereo float WAV.",
};

const ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "cli.usage",
        failure: Failure::Usage,
        when: "A cue or field is missing or invalid.",
    },
    ErrorDoc {
        code: "sound.no_file",
        failure: Failure::NotFound,
        when: "A cue's WAV or FLAC file is missing.",
    },
    ErrorDoc {
        code: "sound.unknown_bus",
        failure: Failure::NotFound,
        when: "A named bus does not exist.",
    },
    ErrorDoc {
        code: "sound.decode",
        failure: Failure::Refused,
        when: "A recording could not be decoded.",
    },
];

macro_rules! command {
    ($path:expr, $summary:literal, $usage:literal, $args:expr, $example:literal, $expect:literal, $run:ident) => {
        Command {
            path: $path,
            topic: "sound",
            summary: $summary,
            usage: $usage,
            args: $args,
            needs_gpu: false,
            example: Example {
                command: $example,
                needs_gpu: false,
                expect: $expect,
            },
            errors: ERRORS,
            next: NEXT,
            run: Action::Json($run),
        }
    };
}

pub const COMMANDS: &[Command] = &[
    command!(
        &["scene", "sound", "add"],
        "Add a recording to the film.",
        "rendom scene sound add NAME WAV[,FLAC...] [KEY=VALUE...] --by NAME [--dry-run]",
        CHANGE,
        "rendom scene sound add theme theme.flac bus=music fade=2,3 --by demo",
        "one revision",
        add
    ),
    command!(
        &["scene", "sound", "set"],
        "Change fields of a sound cue.",
        "rendom scene sound set NAME KEY=VALUE... --by NAME [--dry-run]",
        CHANGE,
        "rendom scene sound set theme gain=-6 --by demo",
        "one revision",
        set
    ),
    command!(
        &["scene", "sound", "rm"],
        "Remove a sound cue.",
        "rendom scene sound rm NAME --by NAME [--dry-run]",
        CHANGE,
        "rendom scene sound rm theme --by demo --dry-run",
        "a proposed removal",
        rm
    ),
    command!(
        &["scene", "sound", "list"],
        "List authored cues, buses, rooms and settings.",
        "rendom scene sound list [--scene FILE]",
        &[SCENE],
        "rendom scene sound list",
        "the authored cues and settings",
        list
    ),
    command!(
        &["scene", "sound", "settings"],
        "List or change acoustic placement settings.",
        "rendom scene sound settings [KEY=VALUE...] [--by NAME] [--dry-run]",
        SETTINGS_ARGS,
        "rendom scene sound settings wall_gain_db=-14 wall_cutoff_hz=600 --by demo",
        "one revision",
        sound_settings
    ),
    command!(
        &["scene", "bus", "set"],
        "Add or change a sound bus.",
        "rendom scene bus set NAME KEY=VALUE... --by NAME [--dry-run]",
        CHANGE,
        "rendom scene bus set music gain=-4 under=voice,-8 --by demo",
        "one revision",
        bus
    ),
    command!(
        &["scene", "room", "set"],
        "Add or change a reverberant room.",
        "rendom scene room set NAME inside=BOX decay=S wet=SHARE --by NAME [--dry-run]",
        CHANGE,
        "rendom scene room set hall inside=still_box decay=1.2 wet=0.35 --by demo",
        "one revision",
        room_set
    ),
    command!(
        &["scene", "room", "rm"],
        "Remove a reverberant room.",
        "rendom scene room rm NAME --by NAME [--dry-run]",
        CHANGE,
        "rendom scene room rm hall --by demo --dry-run",
        "a proposed removal",
        room_rm
    ),
    command!(
        &["sound", "check"],
        "Resolve the cues and measure the mix.",
        "rendom sound check [--scene FILE] [--time FILE]",
        &[SCENE, TIME],
        "rendom sound check",
        "loudness, true peak and cue starts",
        check
    ),
    command!(
        &["sound", "mix"],
        "Write the film mix as a float WAV.",
        "rendom sound mix --out FILE [--scene FILE] [--time FILE]",
        &[SCENE, TIME, OUT],
        "rendom sound mix --out out/mix.wav",
        "the stereo mix",
        mix
    ),
];

fn run(command: &Command, rest: &[String], handle: impl FnOnce(&Words) -> Answer) -> Envelope {
    Envelope {
        command: command.name(),
        result: Words::read(command, rest).and_then(|words| handle(&words)),
    }
}

fn add(rest: &[String]) -> Envelope {
    run(&COMMANDS[0], rest, |words| change(words, "sound add"))
}

fn set(rest: &[String]) -> Envelope {
    run(&COMMANDS[1], rest, |words| change(words, "sound set"))
}

fn rm(rest: &[String]) -> Envelope {
    run(&COMMANDS[2], rest, |words| change(words, "sound rm"))
}

fn sound_settings(rest: &[String]) -> Envelope {
    run(&COMMANDS[4], rest, |words| {
        if words.plain.is_empty() {
            let (rev, scene) = SceneStore::open(words.scene()).load().map_err(of_store)?;
            let current = read_sound_settings(words, &scene)?;
            return Ok((
                json!({
                    "rev": rev,
                    "sound": (!current.is_empty()).then_some(current),
                    "settings": settings_rows(&current),
                }),
                vec![NEXT.into()],
            ));
        }
        let changes = fields(words, &words.plain)?;
        perform("sound settings", words, true, |scene| {
            let mut item = scene["sound"]
                .as_object()
                .cloned()
                .unwrap_or_default();
            for (key, value) in &changes {
                if value.is_null() {
                    item.remove(key);
                } else {
                    item.insert(key.clone(), value.clone());
                }
            }
            let updated: SoundSettings = serde_json::from_value(Value::Object(item))
                .map_err(|why| words.wrong(why.to_string()))?;
            updated.validate()?;
            let ops = if updated.is_empty() {
                vec![SceneOp::Unset {
                    path: "sound".into(),
                }]
            } else {
                vec![SceneOp::Set {
                    path: "sound".into(),
                    value: json!(updated),
                }]
            };
            Ok(Made {
                ops,
                of_present: true,
                more: [("settings".into(), json!(settings_rows(&updated)))]
                    .into_iter()
                    .collect(),
                ..Default::default()
            })
        })
    })
}

fn bus(rest: &[String]) -> Envelope {
    run(&COMMANDS[5], rest, |words| change(words, "bus set"))
}

fn room_set(rest: &[String]) -> Envelope {
    run(&COMMANDS[6], rest, |words| change(words, "room set"))
}

fn room_rm(rest: &[String]) -> Envelope {
    run(&COMMANDS[7], rest, |words| change(words, "room rm"))
}

fn list(rest: &[String]) -> Envelope {
    run(&COMMANDS[3], rest, |words| {
        words.exactly::<0>("no positional words")?;
        let (rev, scene) = SceneStore::open(words.scene()).load().map_err(of_store)?;
        let current = read_sound_settings(words, &scene)?;
        Ok((
            json!({
                "rev": rev,
                "sounds": rows(&scene, "sounds"),
                "buses": rows(&scene, "buses"),
                "rooms": rows(&scene, "rooms"),
                "settings": settings_rows(&current),
            }),
            vec![NEXT.into()],
        ))
    })
}

fn check(rest: &[String]) -> Envelope {
    run(&COMMANDS[8], rest, |words| {
        words.exactly::<0>("no positional words")?;
        let timed = words.get("--time").map(Path::new);
        let (snapshot, _, _) = crate::load::preview_file(&words.scene(), timed, words.usage)?;
        let prepared = prepare(&snapshot, &words.scene())?;
        let meter = prepared.mix.measure().map_err(mix_error)?;
        let omitted = prepared.mix.omitted();
        let mut warnings = prepared.warnings;
        if !omitted.is_empty() {
            warnings.push(json!({
                "code": "sound.too_many",
                "omitted": omitted,
                "message": format!("More than {} placed sounds played at once; omitted softest: {}", prepared.mix.settings().max_voices as usize, omitted.join(", ")),
            }));
        }
        if meter.limited {
            warnings.push(json!({"code": "sound.clips", "message": "The true-peak limiter reduced the mix; lower a cue or bus gain."}));
        }
        Ok((
            json!({
                "starts": prepared.starts, "warnings": warnings,
                "omitted": omitted,
                "loudness_lufs": meter.whole.is_finite().then_some(meter.whole),
                "true_peak_dbtp": meter.true_peak.is_finite().then_some(meter.true_peak),
            }),
            vec![NEXT.into()],
        ))
    })
}

fn mix(rest: &[String]) -> Envelope {
    run(&COMMANDS[9], rest, |words| {
        words.exactly::<0>("no positional words")?;
        let out = Path::new(
            words
                .get("--out")
                .ok_or_else(|| words.wrong("give --out FILE"))?,
        );
        if !out
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("wav"))
        {
            return Err(words.wrong("--out must end in .wav"));
        }
        let timed = words.get("--time").map(Path::new);
        let (snapshot, _, _) = crate::load::preview_file(&words.scene(), timed, words.usage)?;
        let prepared = prepare(&snapshot, &words.scene())?;
        if let Ok(target) = out.canonicalize()
            && prepared
                .assets
                .keys()
                .any(|file| file.canonicalize().ok().as_ref() == Some(&target))
        {
            return Err(words.wrong("choose an output that is separate from the source recordings"));
        }
        let count = snapshot.film().time.end.0;
        write_wav(&prepared.mix, 0, count, out)?;
        Ok((
            json!({"out": out, "samples": count, "rate": RATE, "warnings": prepared.warnings}),
            vec![NEXT.into()],
        ))
    })
}

fn rows<'a>(scene: &'a Value, collection: &str) -> &'a [Value] {
    scene[collection].as_array().map_or(&[], Vec::as_slice)
}

fn read_sound_settings(words: &Words, scene: &Value) -> Result<SoundSettings, Error> {
    if scene["sound"].is_null() {
        return Ok(SoundSettings::default());
    }
    serde_json::from_value(scene["sound"].clone()).map_err(|why| words.wrong(why.to_string()))
}

fn settings_rows(settings: &SoundSettings) -> Vec<Value> {
    SOUND_KNOBS
        .iter()
        .map(|knob| {
            let name = knob.name.as_ref();
            let default = match knob.default {
                Some(Setting::Number(v)) => v,
                _ => unreachable!("sound knobs are numeric"),
            };
            let range = match knob.range {
                rendom_core::Range::Numbers([min, max]) => json!([min, max]),
                _ => Value::Null,
            };
            json!({
                "name": name,
                "value": settings.value(name).unwrap_or(default),
                "default": default,
                "unit": knob.unit,
                "range": range,
                "about": knob.see,
            })
        })
        .collect()
}

fn change(words: &Words, verb: &str) -> Answer {
    let (collection, name, changes, remove, adding) = match (verb, words.plain.as_slice()) {
        ("sound add", [name, files, pairs @ ..]) => {
            let mut fields = fields(words, pairs)?;
            if fields.insert("files".into(), files_value(files)).is_some() {
                return Err(words.wrong("files was given twice"));
            }
            ("sounds", name, fields, false, true)
        }
        ("sound set", [name, pairs @ ..]) if !pairs.is_empty() => {
            ("sounds", name, fields(words, pairs)?, false, false)
        }
        ("sound rm", [name]) => ("sounds", name, Map::new(), true, false),
        ("bus set", [name, pairs @ ..]) if !pairs.is_empty() => {
            ("buses", name, fields(words, pairs)?, false, false)
        }
        ("room set", [name, pairs @ ..]) if !pairs.is_empty() => {
            ("rooms", name, fields(words, pairs)?, false, false)
        }
        ("room rm", [name]) => ("rooms", name, Map::new(), true, false),
        _ => return Err(words.wrong("give the name and fields as in the usage")),
    };
    perform(verb, words, true, |scene| {
        let existing = rows(scene, collection)
            .iter()
            .find(|row| row["name"].as_str() == Some(name));
        let missing = || {
            let what = if collection == "rooms" { "room" } else { "cue" };
            Error::new(
                Failure::NotFound,
                "sound.unknown",
                format!("no {what} named {name}"),
                NEXT,
            )
        };
        if remove {
            existing.ok_or_else(missing)?;
            return Ok(Made {
                ops: vec![SceneOp::Rm { name: name.clone() }],
                of_present: true,
                ..Default::default()
            });
        }
        if adding && existing.is_some() {
            return Err(Error::new(
                Failure::Conflict,
                "sound.exists",
                format!("cue {name} already exists"),
                NEXT,
            ));
        }
        if !adding && collection == "sounds" && existing.is_none() {
            return Err(missing());
        }
        let mut item = existing
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_else(|| Map::from_iter([("name".to_owned(), json!(name))]));
        for (key, value) in &changes {
            if value.is_null() {
                item.remove(key);
            } else {
                item.insert(key.clone(), value.clone());
            }
        }
        let item = Value::Object(item);
        let mut buses: Vec<Bus> = serde_json::from_value(json!(rows(scene, "buses")))
            .map_err(|why| words.wrong(why.to_string()))?;
        if collection == "buses" {
            let bus = serde_json::from_value::<Bus>(item.clone())
                .map_err(|why| words.wrong(why.to_string()))?;
            buses.retain(|bus| bus.name.as_str() != name);
            buses.push(bus);
        } else if collection == "rooms" {
            let room = serde_json::from_value::<Room>(item.clone())
                .map_err(|why| words.wrong(why.to_string()))?;
            if !room.decay.is_finite() || !(0.05..=20.0).contains(&room.decay) {
                return Err(Error::new(
                    Failure::Refused,
                    "sound.bad_room",
                    format!("room {} decay {} must lie in 0.05..=20 s", room.name, room.decay),
                    NEXT,
                ));
            }
            if !room.wet.is_finite() || !(0.0..=1.0).contains(&room.wet) {
                return Err(Error::new(
                    Failure::Refused,
                    "sound.bad_room",
                    format!("room {} wet {} must lie in 0..=1", room.name, room.wet),
                    NEXT,
                ));
            }
        } else {
            if !item["from"].is_null() && !item["on"].is_null() {
                return Err(Error::new(
                    Failure::Refused,
                    "sound.two_starts",
                    format!("sound {name} has both from and on"),
                    "choose one start trigger",
                ));
            }
            let cue = serde_json::from_value::<Sound>(item.clone())
                .map_err(|why| words.wrong(why.to_string()))?;
            check_cue(&cue)?;
            let (bus, _) = cue.routing();
            if !["voice", "effects", "world", "music"].contains(&bus)
                && !buses.iter().any(|candidate| candidate.name.as_str() == bus)
            {
                return Err(Error::new(
                    Failure::NotFound,
                    "sound.unknown_bus",
                    bus,
                    NEXT,
                ));
            }
        }
        Mix::prepare(None, Vec::new(), resolved_buses(&buses)).map_err(mix_error)?;
        let ops = if existing.is_some() {
            changes
                .iter()
                .map(|(key, value)| {
                    let path = format!("{name}.{key}");
                    if value.is_null() {
                        SceneOp::Unset { path }
                    } else {
                        SceneOp::Set {
                            path,
                            value: value.clone(),
                        }
                    }
                })
                .collect()
        } else {
            vec![SceneOp::Add {
                collection: collection.into(),
                item,
            }]
        };
        Ok(Made {
            ops,
            of_present: true,
            ..Default::default()
        })
    })
}

fn files_value(text: &str) -> Value {
    json!(text.split(',').map(str::trim).collect::<Vec<_>>())
}

fn fields(words: &Words, pairs: &[String]) -> Result<Map<String, Value>, Error> {
    let mut fields = Map::new();
    for pair in pairs {
        let (key, text) = pair
            .split_once('=')
            .ok_or_else(|| words.wrong("write each field as KEY=VALUE"))?;
        if key == "name" {
            return Err(words.wrong("use rendom scene rename to change the name"));
        }
        let value = match (key, text) {
            (_, "null") => Value::Null,
            ("files", text) if !text.starts_with('[') => files_value(text),
            ("fade" | "trim", text) if !text.starts_with('[') => {
                let parse = |s: &str| {
                    s.parse::<f32>()
                        .map_err(|_| words.wrong(format!("invalid {key}: {text}")))
                };
                let (a, b) = text
                    .split_once(',')
                    .ok_or_else(|| words.wrong(format!("give {key}=START,END")))?;
                json!([parse(a)?, parse(b)?])
            }
            ("under", text) if !text.starts_with('{') => {
                let (bus, gain) = text
                    .split_once(',')
                    .ok_or_else(|| words.wrong("give under=BUS,DB"))?;
                let gain = gain
                    .parse::<f32>()
                    .map_err(|_| words.wrong("under needs a gain in dB"))?;
                json!({"bus": bus, "gain": gain})
            }
            _ => serde_json::from_str(text).unwrap_or_else(|_| json!(text)),
        };
        if fields.insert(key.into(), value).is_some() {
            return Err(words.wrong(format!("{key} was given twice")));
        }
    }
    Ok(fields)
}

fn resolved_buses(buses: &[Bus]) -> Vec<film::Bus> {
    buses
        .iter()
        .map(|bus| film::Bus {
            name: bus.name.to_string(),
            into: bus.into.as_ref().map(ToString::to_string),
            gain: bus.gain.unwrap_or(0.0),
            under: bus
                .under
                .as_ref()
                .map(|under| film::Under {
                    bus: under.bus.to_string(),
                    gain: under.gain,
                })
                .or_else(|| {
                    (bus.name.as_str() == "music").then(|| film::Under {
                        bus: "voice".into(),
                        gain: -8.0,
                    })
                }),
        })
        .collect()
}

fn mix_error(why: film::Error) -> Error {
    let kind = if matches!(why.code, "sound.unknown_bus" | "sound.no_place") {
        Failure::NotFound
    } else {
        Failure::Refused
    };
    Error::new(kind, why.code, why.message, NEXT)
}

fn check_cue(cue: &Sound) -> Result<(), Error> {
    cue.start()?;
    if cue.files.is_empty() {
        return Err(Error::new(
            Failure::NotFound,
            "sound.no_file",
            format!("{} names no recordings", cue.name),
            NEXT,
        ));
    }
    for file in &cue.files {
        if let Some(fault) = rendom_scene::path_fault(file) {
            return Err(Error::new(
                Failure::Refused,
                "scene.path",
                format!("sound path {file:?} {fault}"),
                NEXT,
            ));
        }
    }
    let valid_seconds = |seconds: f32| seconds.is_finite() && seconds >= 0.0;
    if cue
        .trim
        .is_some_and(|[a, b]| !valid_seconds(a) || !valid_seconds(b) || a >= b)
        || cue
            .fade
            .is_some_and(|pair| !pair.into_iter().all(valid_seconds))
    {
        return Err(Error::new(
            Failure::Refused,
            "sound.bad_trim",
            format!("{} has invalid trim or fades", cue.name),
            NEXT,
        ));
    }
    if cue
        .gain
        .is_some_and(|gain| !(-160.0..=60.0).contains(&gain))
        || cue.pan.is_some_and(|pan| !(-1.0..=1.0).contains(&pan))
    {
        return Err(Error::new(
            Failure::Refused,
            "sound.bad_gain",
            format!("{} has invalid gain or pan", cue.name),
            NEXT,
        ));
    }
    if cue.at.is_none() && (cue.near.is_some() || cue.far.is_some() || cue.in_scene.is_some()) {
        return Err(Error::new(
            Failure::Refused,
            "sound.no_place",
            format!("{} sets near, far or in_scene without at", cue.name),
            NEXT,
        ));
    }
    if let Some(in_scene) = &cue.in_scene
        && in_scene
            .keys
            .iter()
            .any(|key| !key.value.is_finite() || !(0.0..=1.0).contains(&key.value))
    {
        return Err(Error::new(
            Failure::Refused,
            "sound.bad_in_scene",
            format!("{} in_scene values must lie in 0..=1", cue.name),
            NEXT,
        ));
    }
    if cue.near.is_some() || cue.far.is_some() {
        let near = cue.near.unwrap_or(1.0);
        let far = cue.far.unwrap_or(20.0);
        if !near.is_finite() || !far.is_finite() || near <= 0.0 || far <= near {
            return Err(Error::new(
                Failure::Refused,
                "sound.bad_range",
                format!("{} has invalid listening range near={near}, far={far}", cue.name),
                NEXT,
            ));
        }
    }
    Ok(())
}

#[derive(Serialize)]
struct Start<'a> {
    cue: &'a str,
    file: &'a str,
    tick: i64,
    seconds: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    place: Option<[f32; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    strength: Option<f32>,
}

const SOURCE_LIMIT: u64 = 256_000_000;

#[derive(Clone)]
struct CuePlace {
    cue: String,
    file: String,
    scene: String,
    line: u32,
}

impl CuePlace {
    fn error(&self, failure: Failure, code: &str, message: impl AsRef<str>) -> Error {
        Error::new(
            failure,
            code,
            format!("{} · {}: {}", self.cue, self.file, message.as_ref()),
            NEXT,
        )
        .at(&self.scene, self.line)
    }
}

#[derive(Clone)]
pub(crate) struct Asset {
    stamp: (std::time::SystemTime, u64),
    key: (Digest, String),
    place: CuePlace,
    samples: Arc<[Sample]>,
}

fn stamp(path: &Path) -> Option<(std::time::SystemTime, u64)> {
    let metadata = path.metadata().ok()?;
    metadata
        .is_file()
        .then(|| Some((metadata.modified().ok()?, metadata.len())))?
}

pub(crate) type Assets = BTreeMap<PathBuf, Asset>;

pub(crate) struct Prepared<'a> {
    pub mix: Mix,
    pub assets: Assets,
    starts: Vec<Start<'a>>,
    warnings: Vec<Value>,
}

pub(crate) fn prepare<'s>(
    snapshot: &'s Snapshot,
    scene_path: &Path,
) -> Result<Prepared<'s>, Error> {
    prepare_with(snapshot, scene_path, None, || true)
}

pub(crate) fn prepare_with<'s>(
    snapshot: &'s Snapshot,
    scene_path: &Path,
    previous: Option<&Assets>,
    mut running: impl FnMut() -> bool,
) -> Result<Prepared<'s>, Error> {
    let film = snapshot.film();
    let end = film.time.end.0;
    let scene_name = scene_path
        .file_name()
        .unwrap_or(scene_path.as_os_str())
        .to_string_lossy();
    let lines = std::fs::read_to_string(scene_path)
        .ok()
        .map_or_else(Vec::new, |text| Sound::authored_lines(&text));
    let position = |index: usize, cue: &Sound, file: &str| CuePlace {
        cue: cue.name.to_string(),
        file: file.into(),
        scene: scene_name.to_string(),
        line: lines.get(index).copied().unwrap_or(1),
    };
    let mut assets = BTreeMap::new();
    let mut inputs = BTreeSet::new();
    let mut by_digest = BTreeMap::new();
    if let Some(previous) = previous {
        by_digest.extend(previous.values().map(|asset| (&asset.key, &asset.samples)));
    }
    let mut decoded: BTreeMap<(Digest, String), Arc<[Sample]>> = BTreeMap::new();
    let mut remaining = rendom_sound::DECODED_LIMIT / std::mem::size_of::<Sample>();
    let mut errors = Vec::new();
    for (index, cue) in film.scene.sounds.iter().enumerate() {
        check_cue(cue)
            .map_err(|why| why.at(scene_name.as_ref(), lines.get(index).copied().unwrap_or(1)))?;
        for file in &cue.files {
            let path = film.folder.join(file);
            if !inputs.insert(path.clone()) {
                continue;
            }
            let place = position(index, cue, file);
            let Some(before) = stamp(&path) else {
                errors.push(place.error(
                    Failure::NotFound,
                    "sound.no_file",
                    "recording was not found",
                ));
                continue;
            };
            let format = path
                .extension()
                .and_then(|ext| ext.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase();
            if !matches!(format.as_str(), "wav" | "flac") {
                errors.push(place.error(Failure::Refused, "sound.decode", "expected WAV or FLAC"));
                continue;
            }
            let digest = {
                if before.1 > SOURCE_LIMIT {
                    return Err(place.error(
                        Failure::Refused,
                        "sound.source_limit",
                        "source exceeds 256 MB",
                    ));
                }
                let mut bytes = Vec::new();
                let input = std::fs::File::open(&path).map_err(|_| {
                    place.error(
                        Failure::Refused,
                        "sound.decode",
                        "recording could not be opened",
                    )
                })?;
                input
                    .take(SOURCE_LIMIT + 1)
                    .read_to_end(&mut bytes)
                    .map_err(|_| {
                        place.error(
                            Failure::Refused,
                            "sound.decode",
                            "recording could not be read",
                        )
                    })?;
                if bytes.len() as u64 > SOURCE_LIMIT {
                    return Err(place.error(
                        Failure::Refused,
                        "sound.source_limit",
                        "source exceeds 256 MB",
                    ));
                }
                Digest::of(&bytes)
            };
            let key = (digest, format);
            let samples = if let Some(samples) = decoded.get(&key) {
                Arc::clone(samples)
            } else {
                let samples = if let Some(&samples) = by_digest.get(&key) {
                    Arc::clone(samples)
                } else {
                    match rendom_sound::decode_bounded(&path, remaining, &mut running) {
                        Ok(samples) => samples.into(),
                        Err(why) => {
                            errors.push(place.error(Failure::Refused, "sound.decode", why));
                            continue;
                        }
                    }
                };
                remaining = remaining.checked_sub(samples.len()).ok_or_else(|| {
                    place.error(
                        Failure::Refused,
                        "sound.decoded_limit",
                        "decoded audio exceeds the 512 MB mix limit",
                    )
                })?;
                decoded.insert(key.clone(), Arc::clone(&samples));
                samples
            };
            if !running() {
                return Err(place.error(
                    Failure::Refused,
                    "sound.cancelled",
                    "sound preparation stopped",
                ));
            }
            assets.insert(
                path,
                Asset {
                    stamp: before,
                    key,
                    place,
                    samples,
                },
            );
        }
    }
    check_assets(&assets)?;
    if let Some(error) = Error::all(errors) {
        return Err(error);
    }

    struct Trigger {
        tick: Tick,
        strength: f32,
        place: Option<Placement>,
        report_place: Option<[f32; 3]>,
        report_strength: Option<f32>,
    }

    let mut clips = Vec::new();
    let mut starts = Vec::new();
    let mut warnings = Vec::new();
    for (cue_index, cue) in film.scene.sounds.iter().enumerate() {
        let settings = cue.filled()?;
        let in_scene = in_scene_keys(cue.in_scene.as_ref(), snapshot)?;
        let triggers = match settings.start {
            SoundStart::From(when) => vec![Trigger {
                tick: when.resolve(&film.time.strikes)?,
                strength: 1.0,
                place: cue.at.as_ref().map(|at| {
                    Placement::object(at.clone(), settings.near, settings.far)
                        .with_in_scene(in_scene.clone())
                }),
                report_place: None,
                report_strength: None,
            }],
            SoundStart::On(event_name) => {
                let events = snapshot.events(event_name.as_str())?;
                if events.is_empty() {
                    let place = position(cue_index, cue, &cue.files[0]);
                    warnings.push(json!({
                        "code": "sound.no_event", "cue": cue.name, "event": event_name,
                        "file": place.file, "line": place.line,
                        "message": "No occurrences of this event in the film",
                    }));
                }
                events
                    .into_iter()
                    .map(|event| {
                        let is_step = event.what.as_str() == "step";
                        let at_foot = is_step
                            && cue.at.as_ref().is_some_and(|target| *target == event.who);
                        let place = cue.at.as_ref().map(|target| {
                            if at_foot {
                                Placement::point(event.place, settings.near, settings.far)
                                    .with_in_scene(in_scene.clone())
                            } else {
                                Placement::object(target.clone(), settings.near, settings.far)
                                    .with_in_scene(in_scene.clone())
                            }
                        });
                        Trigger {
                            tick: event.tick,
                            strength: event.strength,
                            place,
                            report_place: at_foot.then_some(event.place),
                            report_strength: (is_step || event.strength != 1.0)
                                .then_some(event.strength),
                        }
                    })
                    .collect()
            }
        };
        let gain_keys = gain_keys(cue.gain_keys.as_ref(), snapshot)?;
        let seconds = |value| Tick::from_seconds(f64::from(value)).0 as usize;
        let mut seen = BTreeSet::new();
        let files: Vec<_> = cue
            .files
            .iter()
            .filter(|file| seen.insert(file.as_str()))
            .collect();
        let excerpt = settings.trim.map(|[a, b]| seconds(a)..seconds(b));
        if let Some(trim) = &excerpt {
            for file in &files {
                if trim.is_empty() || trim.end > assets[&film.folder.join(file)].samples.len() {
                    return Err(position(cue_index, cue, file).error(
                        Failure::Refused,
                        "sound.bad_trim",
                        "trim is empty or outside the recording",
                    ));
                }
            }
        }
        let mut picker = FilePicker::new(film.scene.seed, cue.name.object_id().0, files.len());
        for trigger in triggers {
            let file = files[picker.next_index()].as_str();
            let mut clip = Clip::new(
                Arc::clone(&assets[&film.folder.join(file)].samples),
                trigger.tick.0,
                settings.bus,
            );
            clip.name = cue.name.to_string();
            if let Some(trim) = &excerpt {
                clip.trim = trim.clone();
            }
            clip.fades = settings.fade.map(seconds);
            clip.gain = settings.gain;
            clip.gain_keys = gain_keys.clone();
            clip.pan = settings.pan;
            clip.looped = settings.looped;
            clip.strength = trigger.strength;
            clip.place = trigger.place;
            if trigger.tick.0 >= end
                || (!clip.looped && trigger.tick.0.saturating_add(clip.trim.len() as i64) > end)
            {
                warnings.push(
                    json!({"code":"sound.past_end", "cue": cue.name, "tick": trigger.tick.0}),
                );
            }
            starts.push(Start {
                cue: cue.name.as_str(),
                file,
                tick: trigger.tick.0,
                seconds: trigger.tick.seconds(),
                place: trigger.report_place,
                strength: trigger.report_strength,
            });
            clips.push(clip);
        }
    }
    starts.sort_by_key(|start| start.tick);
    let placed = clips.iter().any(|clip| clip.place.is_some());
    let solid = if placed {
        Some(Arc::new(rendom_solid::Solid::prepare(snapshot)?))
    } else {
        None
    };
    let rooms: Vec<RoomSpec> = if placed {
        film.scene
            .rooms
            .iter()
            .map(|room| RoomSpec {
                name: room.name.to_string(),
                inside: room.inside.clone(),
                decay: room.decay,
                wet: room.wet,
            })
            .collect()
    } else {
        Vec::new()
    };
    let place_settings = PlaceSettings::from_scene(film.scene.sound.as_ref())?;
    let mix = Mix::prepare_in(
        Some(end),
        clips,
        resolved_buses(&film.scene.buses),
        placed.then(|| snapshot.clone()),
        solid,
        rooms,
        place_settings,
    )
    .map_err(mix_error)?;
    Ok(Prepared {
        mix,
        starts,
        assets,
        warnings,
    })
}

pub(crate) fn check_assets(assets: &Assets) -> Result<(), Error> {
    if let Some((_, asset)) = assets
        .iter()
        .find(|(path, asset)| stamp(path) != Some(asset.stamp))
    {
        return Err(asset.place.error(
            Failure::Refused,
            "sound.changed_file",
            "changed while preparing the scene",
        ));
    }
    Ok(())
}

fn gain_keys(track: Option<&Track>, snapshot: &Snapshot) -> Result<film::Gain, Error> {
    let Some(track) = track else {
        return Ok(film::Gain::default());
    };
    let mut keys = Vec::with_capacity(track.keys.len());
    let steps = track.keys.first().is_some_and(|key| key.ease == Ease::Hold);
    for (index, key) in track.keys.iter().enumerate() {
        if index + 1 < track.keys.len() && key.ease != if steps { Ease::Hold } else { Ease::Line } {
            return Err(Error::new(
                Failure::Refused,
                "sound.bad_gain",
                "Use linear gain keys or hold on every gain segment",
                NEXT,
            ));
        }
        keys.push((key.at.resolve(&snapshot.film().time.strikes)?.0, key.value));
    }
    Ok(film::Gain { keys, steps })
}

fn in_scene_keys(track: Option<&Track>, snapshot: &Snapshot) -> Result<InScene, Error> {
    let Some(track) = track else {
        return Ok(InScene::default());
    };
    let mut keys = Vec::with_capacity(track.keys.len());
    let steps = track.keys.first().is_some_and(|key| key.ease == Ease::Hold);
    for (index, key) in track.keys.iter().enumerate() {
        if index + 1 < track.keys.len() && key.ease != if steps { Ease::Hold } else { Ease::Line } {
            return Err(Error::new(
                Failure::Refused,
                "sound.bad_in_scene",
                "Use linear in_scene keys or hold on every segment",
                NEXT,
            ));
        }
        if !key.value.is_finite() || !(0.0..=1.0).contains(&key.value) {
            return Err(Error::new(
                Failure::Refused,
                "sound.bad_in_scene",
                "in_scene track values must lie in 0..=1",
                NEXT,
            ));
        }
        keys.push((key.at.resolve(&snapshot.film().time.strikes)?.0, key.value));
    }
    Ok(InScene { keys, steps })
}

/// A short-lived WAV for the video writer. It stays available until the mux
/// finishes, including on Windows, where an open file can prevent replacement.
pub(crate) struct VideoTrack {
    _folder: tempfile::TempDir,
    pub path: PathBuf,
}

pub(crate) fn video_track(
    snapshot: &Snapshot,
    scene_path: &Path,
    start: u32,
    stop: u32,
) -> Result<Option<VideoTrack>, Error> {
    if snapshot.film().scene.sounds.is_empty() {
        return Ok(None);
    }
    let prepared = prepare(snapshot, scene_path)?;
    let rate = snapshot.film().time.rate;
    let from = rate.frame_to_tick(i64::from(start)).0;
    let count = rate.frame_to_tick(i64::from(stop - start)).0;
    let folder = tempfile::Builder::new()
        .prefix("rendom-mix-")
        .tempdir()
        .map_err(|why| Error::new(Failure::Refused, "sound.temp", why.to_string(), NEXT))?;
    let path = folder.path().join("mix.wav");
    write_wav(&prepared.mix, from, count, &path)?;
    Ok(Some(VideoTrack {
        _folder: folder,
        path,
    }))
}

/// Write exactly the requested film slice. A frame range may extend past the
/// film clock by a fraction of a frame, in which case its audio ends in silence.
pub(crate) fn write_wav(mix: &Mix, from: i64, count: i64, path: &Path) -> Result<(), Error> {
    let bytes = count
        .checked_mul(8)
        .and_then(|n| u32::try_from(n).ok())
        .filter(|&n| n <= u32::MAX - 48)
        .ok_or_else(|| {
            Error::new(
                Failure::Refused,
                "sound.wav_size",
                "The requested mix exceeds the WAV size limit",
                NEXT,
            )
        })?;
    write_atomically(path, true, |file| {
        let output_error = |why| OutputError::from_io(why, path, "write mix samples");
        let mut file = std::io::BufWriter::new(file);
        file.write_all(b"RIFF").map_err(output_error)?;
        file.write_all(&(bytes + 48).to_le_bytes())
            .map_err(output_error)?;
        file.write_all(b"WAVEfmt \x10\0\0\0\x03\0\x02\0")
            .map_err(output_error)?;
        file.write_all(&(RATE as u32).to_le_bytes())
            .map_err(output_error)?;
        file.write_all(&(RATE as u32 * 8).to_le_bytes())
            .map_err(output_error)?;
        file.write_all(b"\x08\0\x20\0fact\x04\0\0\0")
            .map_err(output_error)?;
        file.write_all(&(count as u32).to_le_bytes())
            .map_err(output_error)?;
        file.write_all(b"data").map_err(output_error)?;
        file.write_all(&bytes.to_le_bytes()).map_err(output_error)?;
        let mut samples = vec![[0.0; 2]; RATE];
        let mut raw = vec![0; RATE * 8];
        let mut written = 0;
        while written < count {
            let take = (count - written).min(RATE as i64) as usize;
            let failure = |why: String| {
                OutputError::new(
                    OutputErrorCode::OutputEncodeFailed,
                    why,
                    NEXT,
                    Some(path.into()),
                )
            };
            let length = match mix
                .read(from + written, &mut samples[..take])
                .map_err(|why| failure(why.to_string()))?
            {
                Read::Samples(length) => length,
                Read::Over => 0,
                Read::Pending => return Err(failure("mix is being read concurrently".into())),
            };
            samples[length..take].fill([0.0; 2]);
            for (bytes, sample) in raw.chunks_exact_mut(8).zip(&samples[..take]) {
                bytes[..4].copy_from_slice(&sample[0].to_le_bytes());
                bytes[4..].copy_from_slice(&sample[1].to_le_bytes());
            }
            file.write_all(&raw[..take * 8]).map_err(output_error)?;
            written += take as i64;
        }
        file.flush().map_err(output_error)
    })
    .map_err(of_output)
}
