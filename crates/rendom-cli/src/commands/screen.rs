//! `rendom screen THING FILE...`: puts a picture, a folder of frames or a video on the front of a thing.
//!
//! A video is unpacked once, by ffmpeg, into a folder `pictures/NAME.DIGEST` beside the scene; the digest is that of
//! the file, so the same video is never unpacked twice and another one never takes its place.

use crate::commands::scene::{BASE_REV, BY, DRY_RUN, EXPECT_REV, checked};
use crate::commands::probe::{SCENE, TIME};
use crate::commands::words::{Words, of_store};
use crate::commands::shown;
use crate::load::Laid;
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::{Digest, Envelope, Error, Failure, When};
use rendom_look::SCREEN;
use rendom_render::pictures::{LIST, LIST_SCHEMA, List};
use rendom_scene::{Build, Fit, Look, Picture};
use rendom_store::SceneOp;
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};
use std::process::Command as Program;

const USAGE: &str = "rendom screen THING FILE [FILE...] [start=T[,T...]] [fit=fill|whole] [speed=1] [end=hold|loop|black] \
                     [bright=1] [gloss=0.15] [rate=24] [--add] --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]";

const ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "scene.unknown_name",
        failure: Failure::NotFound,
        when: "No object has this name.",
    },
    ErrorDoc {
        code: "picture.missing",
        failure: Failure::NotFound,
        when: "The file or a frame of the folder is not there.",
    },
    ErrorDoc {
        code: "picture.unreadable",
        failure: Failure::Refused,
        when: "The file is no picture or video, or the frames of a folder differ in size.",
    },
    ErrorDoc {
        code: "picture.no_ffmpeg",
        failure: Failure::Engine,
        when: "A video is to be unpacked and ffmpeg or ffprobe cannot be started.",
    },
];

pub const COMMANDS: &[Command] = &[Command {
    path: &["screen"],
    topic: "screens",
    summary: "A picture or video on the front of a thing.",
    usage: USAGE,
    args: &[
        Arg {
            name: "<thing>",
            value: "",
            required: true,
            unit: "object name",
            default: "none (required)",
            about: "A box, a plane or a thing of pieces. The picture lies on its front, the side towards the camera of a thing that is not turned (-y).",
        },
        Arg {
            name: "<file>",
            value: "",
            required: true,
            unit: "path: a PNG, a folder of numbered PNGs, or a video",
            default: "none (required)",
            about: "Several follow each other with a hard cut. They are copied or unpacked into pictures/ beside the scene.",
        },
        Arg {
            name: "[key=value]",
            value: "",
            required: false,
            unit: "start (strike or seconds, one for each file: 1.5,hit), fit, speed, end, bright, gloss, rate (of a folder)",
            default: "start of the film, fill, 1, hold, 1, 0.15, 24",
            about: "A file without a start of its own begins where the one before it ends.",
        },
        Arg {
            name: "--add",
            value: "",
            required: false,
            unit: "switch",
            default: "off",
            about: "Keep what the screen shows already and put these behind it. Without it they take its place.",
        },
        BY,
        BASE_REV,
        EXPECT_REV,
        DRY_RUN,
        SCENE,
        TIME,
    ],
    example: Example {
        command: "rendom screen still_box still.png fit=whole --by anna --dry-run",
        needs_gpu: false,
        expect: "data.look, data.pictures with frames, seconds, from and to, cut (percent cut off) and data.warnings.",
    },
    errors: ERRORS,
    next: "Draw a frame while it runs: rendom frame --at 1.0; brightness: rendom scene set looks.NAME.values.bright 1.5.",
    needs_gpu: false,
    run: Action::Json(run),
}];

type Answer = Result<(Value, Vec<String>), Error>;

fn run(rest: &[String]) -> Envelope {
    match Words::read(&COMMANDS[0], rest) {
        Ok(words) => words.envelope("screen".into(), put(&words)),
        Err(error) => Envelope {
            command: "screen".into(),
            result: Err(error),
        },
    }
}

fn unreadable(what: String, next: &str) -> Error {
    Error::new(Failure::Refused, "picture.unreadable", what, next)
}

/// A file on its way into the folder `pictures`.
struct Taken {
    /// As the scene names it.
    source: String,
    list: List,
    /// It was made now.
    new: bool,
}

/// Width and height out of the head of a PNG.
fn size_of(path: &Path) -> Result<[u32; 2], Error> {
    use std::io::Read;
    let mut head = [0u8; 24];
    let read = std::fs::File::open(path).and_then(|mut file| file.read_exact(&mut head));
    if read.is_err() || head[..8] != *b"\x89PNG\r\n\x1a\n" {
        return Err(unreadable(
            format!("{} is no PNG", shown(path)),
            "save it as PNG with 8 bits; a video may be mp4, mov, mkv or webm",
        ));
    }
    let number = |at: usize| u32::from_be_bytes([head[at], head[at + 1], head[at + 2], head[at + 3]]);
    Ok([number(16), number(20)])
}

/// The name of a file as a part of a path in a scene.
fn plain_name(path: &Path) -> String {
    let stem = path.file_stem().unwrap_or_default().to_string_lossy().to_lowercase();
    let word = |c: char| if c.is_ascii_alphanumeric() { c } else { '_' };
    let name: String = stem.chars().map(word).take(40).collect();
    match name.trim_matches('_') {
        "" => "picture".into(),
        name => name.into(),
    }
}

fn failed(what: &str, path: &Path, error: std::io::Error) -> Error {
    let what = format!("cannot {what} {}: {error}", shown(path));
    Error::new(Failure::Engine, "picture.io", what, "check the disk and the path, and run it again")
}

/// The PNGs of a folder in the order of their numbers.
fn numbered(folder: &Path) -> Result<Vec<PathBuf>, Error> {
    let entries = std::fs::read_dir(folder).map_err(|e| failed("read", folder, e))?;
    let png = |path: &PathBuf| path.extension().is_some_and(|e| e.eq_ignore_ascii_case("png"));
    let mut all: Vec<(u64, PathBuf)> = Vec::new();
    for path in entries.filter_map(|entry| Some(entry.ok()?.path())).filter(png) {
        let stem = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        let digits = stem.len() - stem.trim_end_matches(|c: char| c.is_ascii_digit()).len();
        let number = stem[stem.len() - digits..].parse().map_err(|_| {
            unreadable(
                format!("{} has no number at the end of its name", shown(&path)),
                "name the frames 0001.png, 0002.png and so on, and leave other PNGs out of the folder",
            )
        })?;
        all.push((number, path));
    }
    all.sort();
    if all.is_empty() {
        return Err(unreadable(format!("{} holds no PNG", shown(folder)), "name a folder with 0001.png, 0002.png and so on"));
    }
    if let Some(gap) = all.windows(2).find(|pair| pair[1].0 != pair[0].0 + 1) {
        let what = format!("after {} comes {}", shown(&gap[0].1), shown(&gap[1].1));
        return Err(Error::new(Failure::NotFound, "picture.missing", what, "number the frames without a gap"));
    }
    Ok(all.into_iter().map(|(_, path)| path).collect())
}

/// Makes a folder under another name first, so that nobody ever finds half of one.
fn make(target: &Path, fill: impl FnOnce(&Path) -> Result<List, Error>) -> Result<List, Error> {
    let name = target.file_name().unwrap_or_default().to_string_lossy().into_owned();
    let part = target.with_file_name(format!("{name}.part{}", std::process::id()));
    std::fs::create_dir_all(&part).map_err(|e| failed("make", &part, e))?;
    let done = fill(&part).and_then(|list| {
        let text = serde_json::to_string_pretty(&list).expect("plain data");
        std::fs::write(part.join(LIST), text + "\n").map_err(|e| failed("write", &part, e))?;
        std::fs::rename(&part, target).map_err(|e| failed("make", target, e))?;
        Ok(list)
    });
    if done.is_err() {
        // only this command writes into it
        std::fs::remove_dir_all(&part).ok();
    }
    done
}

fn known(target: &Path) -> Option<List> {
    let list: List = serde_json::from_str(&std::fs::read_to_string(target.join(LIST)).ok()?).ok()?;
    let there = |frame: &u32| target.join(List::file(*frame)).is_file();
    (list.schema == LIST_SCHEMA && (0..list.count).all(|frame| there(&frame))).then_some(list)
}

/// Brings one file into the folder `pictures` beside the scene, or finds it there.
fn take(path: &Path, folder: &Path, rate: Option<[u32; 2]>, dry_run: bool) -> Result<Taken, Error> {
    let gone = || {
        let what = format!("there is no \"{}\"", shown(path));
        Error::new(Failure::NotFound, "picture.missing", what, "name a PNG, a folder of numbered PNGs, or a video")
    };
    if !path.exists() {
        return Err(gone());
    }
    let one = |size| List {
        schema: LIST_SCHEMA.into(),
        rate: [1, 1],
        size,
        count: 1,
    };
    let digest_of = |path: &Path| -> Result<Digest, Error> {
        Ok(Digest::of(&std::fs::read(path).map_err(|e| failed("read", path, e))?))
    };
    let named = |digest: Digest| format!("pictures/{}.{}", plain_name(path), &digest.to_string()[..8]);

    if path.is_dir() {
        // one that this command has made before is taken as it lies, if the scene can name it
        if let (Some(list), Ok(inside)) = (known(path), relative(path, folder)) {
            return Ok(Taken { source: inside, list, new: false });
        }
        let files = numbered(path)?;
        let size = size_of(&files[0])?;
        let mut parts = Vec::new();
        for file in &files {
            let own = size_of(file)?;
            if own != size {
                return Err(unreadable(
                    format!("{} is {}x{}, the first one {}x{}", shown(file), own[0], own[1], size[0], size[1]),
                    "give all frames one size",
                ));
            }
            parts.push(digest_of(file)?);
        }
        let list = List {
            rate: rate.unwrap_or([24, 1]),
            count: files.len() as u32,
            ..one(size)
        };
        let of = parts.iter().map(|digest| ("frame", digest.0.as_slice()));
        let rate = format!("{:?}", list.rate);
        let source = named(Digest::of_parts(of.chain([("rate", rate.as_bytes())])));
        let target = folder.join(&source);
        if let Some(list) = known(&target) {
            return Ok(Taken { source, list, new: false });
        }
        if !dry_run {
            make(&target, |part| {
                for (n, file) in (0..).zip(&files) {
                    std::fs::copy(file, part.join(List::file(n))).map_err(|e| failed("copy", file, e))?;
                }
                Ok(list.clone())
            })?;
        }
        return Ok(Taken { source, list, new: true });
    }

    let digest = digest_of(path)?;
    if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("png")) {
        let list = one(size_of(path)?);
        let source = format!("{}.png", named(digest));
        let target = folder.join(&source);
        let new = !target.is_file();
        if new && !dry_run {
            let into = target.parent().unwrap_or(folder);
            std::fs::create_dir_all(into).map_err(|e| failed("make", into, e))?;
            std::fs::copy(path, &target).map_err(|e| failed("copy", path, e))?;
        }
        return Ok(Taken { source, list, new });
    }
    let source = named(digest);
    let target = folder.join(&source);
    if let Some(list) = known(&target) {
        return Ok(Taken { source, list, new: false });
    }
    let video = probe(path)?;
    let list = match dry_run {
        true => video.list,
        false => make(&target, |part| unpack(path, &video, part))?,
    };
    Ok(Taken { source, list, new: true })
}

/// How a scene in `folder` names this path.
fn relative(path: &Path, folder: &Path) -> Result<String, ()> {
    let whole = |path: &Path| std::fs::canonicalize(path).map_err(drop);
    let inside = whole(path)?;
    let inside = inside.strip_prefix(whole(folder)?).map_err(drop)?;
    Ok(inside.to_string_lossy().replace('\\', "/"))
}

struct Video {
    list: List,
    /// The matrix its colours are written with.
    colours: &'static str,
}

fn tool(program: &mut Program, what: &str, path: &Path) -> Result<Vec<u8>, Error> {
    let done = program.stdin(std::process::Stdio::null()).output().map_err(|e| {
        let what = format!("{} cannot be started: {e}", program.get_program().to_string_lossy());
        Error::new(Failure::Engine, "picture.no_ffmpeg", what, "install ffmpeg and put it on PATH; rendom doctor checks it")
    })?;
    if !done.status.success() {
        let text = String::from_utf8_lossy(&done.stderr);
        let last = text.lines().last().unwrap_or("no word why").to_owned();
        return Err(unreadable(
            format!("{} cannot be {what}: {last}", shown(path)),
            "name a video that ffmpeg reads, a PNG, or a folder of numbered PNGs",
        ));
    }
    Ok(done.stdout)
}

fn probe(path: &Path) -> Result<Video, Error> {
    let mut program = Program::new("ffprobe");
    program.args(["-v", "error", "-select_streams", "v:0", "-of", "json", "-show_entries"]);
    program.arg("stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,duration,color_space:format=duration");
    let told = tool(program.arg(path), "read", path)?;
    let told: Value = serde_json::from_slice(&told).unwrap_or_default();
    let stream = &told["streams"][0];
    let ratio = |key: &str| -> Option<[u32; 2]> {
        let (a, b) = stream[key].as_str()?.split_once('/')?;
        let rate = [a.parse().ok()?, b.parse().ok()?];
        (!rate.contains(&0)).then_some(rate)
    };
    let side = |key: &str| stream[key].as_u64().map(|side| side as u32).filter(|side| *side > 0);
    let (Some(width), Some(height), Some(rate)) =
        (side("width"), side("height"), ratio("avg_frame_rate").or_else(|| ratio("r_frame_rate")))
    else {
        return Err(unreadable(format!("{} holds no video", shown(path)), "name a video, a PNG, or a folder of numbered PNGs"));
    };
    let count = stream["nb_frames"].as_str().and_then(|n| n.parse().ok()).unwrap_or_else(|| {
        let long = [&stream["duration"], &told["format"]["duration"]];
        let long = long.iter().find_map(|v| v.as_str()?.parse::<f64>().ok()).unwrap_or(0.0);
        (long * f64::from(rate[0]) / f64::from(rate[1])).round() as u32
    });
    // Many videos do not say it. Then large ones are written as for HD, small ones as for old television.
    let colours = match stream["color_space"].as_str() {
        Some("smpte170m" | "bt470bg") => "bt601",
        Some(space) if space.starts_with("bt2020") => "bt2020",
        Some("bt709") => "bt709",
        _ if height.max(width) >= 1280 => "bt709",
        _ => "bt601",
    };
    let list = List {
        schema: LIST_SCHEMA.into(),
        rate,
        size: [width, height],
        count,
    };
    Ok(Video { list, colours })
}

fn unpack(path: &Path, video: &Video, into: &Path) -> Result<List, Error> {
    let [rate, seconds] = video.list.rate;
    let mut program = Program::new("ffmpeg");
    program.args(["-v", "error", "-nostdin", "-i"]).arg(path);
    program.args(["-map", "0:v:0", "-fps_mode", "cfr", "-r", &format!("{rate}/{seconds}")]);
    let scale = format!("scale=in_color_matrix={}:flags=lanczos+accurate_rnd+full_chroma_int", video.colours);
    program.args(["-vf", &scale, "-pix_fmt", "rgb24", "-compression_level", "3", "-start_number", "1"]);
    tool(program.arg(into.join("%06d.png")), "unpacked", path)?;
    let count = (0..).take_while(|n| into.join(List::file(*n)).is_file()).count() as u32;
    if count == 0 {
        return Err(unreadable(format!("{} holds no frame", shown(path)), "name another video"));
    }
    Ok(List {
        count,
        // a video that is turned comes out with its sides changed
        size: size_of(&into.join(List::file(0)))?,
        ..video.list.clone()
    })
}

fn rate_of(text: &str) -> Option<[u32; 2]> {
    let rate = match text.split_once('/') {
        Some((a, b)) => [a.parse().ok()?, b.parse().ok()?],
        None => match text.parse::<f64>().ok()? {
            // the three rates of television
            r if (r - 23.976).abs() < 0.002 => [24000, 1001],
            r if (r - 29.97).abs() < 0.002 => [30000, 1001],
            r if (r - 59.94).abs() < 0.002 => [60000, 1001],
            r if r.fract() == 0.0 && r > 0.0 => [r as u32, 1],
            _ => return None,
        },
    };
    (!rate.contains(&0)).then_some(rate)
}

fn round(x: f64, by: f64) -> f64 {
    (x * by).round() / by
}

fn put(words: &Words) -> Answer {
    let (given, plain): (Vec<&String>, Vec<&String>) = words.plain.iter().partition(|word| {
        let key = word.split_once('=').map(|(key, _)| key);
        key.is_some_and(|key| !key.is_empty() && key.chars().all(|c| c.is_ascii_lowercase()))
    });
    let [thing, files @ ..] = &plain[..] else {
        return Err(words.wrong("give the name of the thing and a picture or video"));
    };
    if files.is_empty() {
        return Err(words.wrong(format!("give the picture or video for \"{thing}\"")));
    }
    let mut keys: Map<String, Value> = Map::new();
    let (mut starts, mut rate, mut values) = (Vec::new(), None, Map::new());
    for word in given {
        let (key, value) = word.split_once('=').unwrap_or_default();
        let number = || value.parse::<f64>().map_err(|_| words.wrong(format!("{key}={value} is no number")));
        match key {
            "start" => starts = value.split(',').map(str::to_owned).collect(),
            "fit" | "end" => drop(keys.insert(key.into(), json!(value))),
            "speed" => drop(keys.insert(key.into(), json!(number()?))),
            "rate" => {
                rate = Some(rate_of(value).ok_or_else(|| words.wrong(format!("rate={value} is no rate: 24, 25, 23.976 or 24000/1001")))?);
            }
            "bright" | "gloss" => drop(values.insert(key.into(), json!(number()?))),
            _ => {
                return Err(words.wrong(format!(
                    "unknown key \"{key}\"; known: start, fit, speed, end, bright, gloss, rate"
                )));
            }
        }
    }
    if starts.len() > files.len() {
        return Err(words.wrong(format!("{} starts for {} files", starts.len(), files.len())));
    }

    let scene = words.scene();
    let folder = match scene.parent() {
        Some(folder) if !folder.as_os_str().is_empty() => folder.to_owned(),
        _ => PathBuf::from("."),
    };
    let time = words.time()?;
    let strikes = time.as_ref().map(|time| time.strikes.clone()).unwrap_or_default();
    let laid = Laid::read(&scene, &strikes)?;
    let store = words.store(scene.clone())?;
    let (rev, written) = store.load().map_err(of_store)?;
    let options = words.options()?;
    // before anything is copied
    if let Some(wanted) = options.expect_rev.filter(|wanted| *wanted != rev) {
        let what = format!("the scene is at revision {rev}, not {wanted}");
        return Err(Error::new(Failure::Conflict, "scene.rev_conflict", what, "rendom scene show"));
    }
    let solved = &laid.solved.scene;
    let Some(object) = solved.object(thing) else {
        let near = rendom_layout::nearest_names(thing, solved.objects.iter().map(|o| o.name.as_str()), 4);
        let what = format!("no object \"{thing}\"; nearest: {}", near.join(", "));
        return Err(Error::new(Failure::NotFound, "scene.unknown_name", what, "rendom scene show"));
    };
    if matches!(object.build, Build::Points { .. }) {
        let what = format!("\"{thing}\" is made of points, which have no face");
        return Err(Error::new(Failure::Refused, "scene.invalid_value", what, "name a box, a plane or a thing of pieces"));
    }

    // its own screen is changed; one that other things show as well stays as it is
    let own = &object.look;
    let before = solved.looks.get(own).filter(|look| look.kind.as_str() == SCREEN);
    let alone = solved.objects.iter().filter(|other| other.look == *own).count() == 1;
    let name = match before {
        Some(_) if alone => own.to_string(),
        _ => format!("{}_screen", thing.replace(['/', '.'], "_")),
    };
    let mut old: &[Picture] = before.filter(|_| words.has("--add")).map_or(&[], |look| &look.picture);

    let dry_run = words.has("--dry-run");
    let (mut new, mut lists) = (Vec::new(), Vec::new());
    for file in files {
        let taken = take(Path::new(file.as_str()), &folder, rate, dry_run)?;
        lists.push(taken.list.clone());
        new.push(taken);
    }
    let speed = keys.get("speed").and_then(Value::as_f64).unwrap_or(1.0);
    let lasts = |list: &List, speed: f64| -> Option<f64> {
        let long = f64::from(list.count) * f64::from(list.rate[1]) / f64::from(list.rate[0]) / speed;
        (list.count > 1 && speed > 0.0).then_some(long)
    };
    let when = |text: &str| -> Result<When, Error> {
        match text.parse::<f64>() {
            Ok(seconds) => Ok(When::tick(rendom_core::Tick::from_seconds(seconds))),
            Err(_) => When::parse(text),
        }
    };
    let mut pictures: Vec<Picture> = old.to_vec();
    let mut follow: Option<(When, f64)> = None;
    if words.has("--add") && let Some(last) = old.last() {
        let list = known(&folder.join(&last.source));
        let start = last.start.clone().unwrap_or(When::tick(rendom_core::Tick(0)));
        follow = list.and_then(|list| lasts(&list, last.speed.into())).map(|long| (start, long));
    }
    for (n, taken) in new.iter().enumerate() {
        let mut one = keys.clone();
        one.insert("source".into(), json!(taken.source));
        let start = match (starts.get(n), &follow) {
            (Some(text), _) => Some(when(text)?),
            (None, Some((before, long))) => Some(When {
                strike: before.strike.clone(),
                plus: before.plus + rendom_core::Tick::from_seconds(*long),
            }),
            (None, None) if n + old.len() == 0 => None,
            (None, None) => {
                return Err(words.wrong(format!(
                    "\"{}\" needs a start of its own: the one before it is a still picture and has no end",
                    files[n]
                )));
            }
        };
        if let Some(start) = &start {
            start.resolve(&strikes)?;
            one.insert("start".into(), serde_json::to_value(start).expect("plain data"));
        }
        let picture: Picture = serde_json::from_value(Value::Object(one)).map_err(|e| words.wrong(e.to_string()))?;
        let begins = start.unwrap_or(When::tick(rendom_core::Tick(0)));
        follow = lasts(&taken.list, speed).map(|long| (begins, long));
        pictures.push(picture);
    }
    // the same said twice changes nothing
    if old.ends_with(&pictures[old.len()..]) {
        pictures.truncate(old.len());
        old = &old[..old.len() - new.len()];
    }

    // the text of the look, with what it said before
    let mut look = match written["looks"].get(&name) {
        Some(Value::Object(look)) => look.clone(),
        _ => Map::new(),
    };
    look.insert("kind".into(), json!(SCREEN));
    let mut text = look.get("values").and_then(Value::as_object).cloned().unwrap_or_default();
    text.extend(values);
    look.insert("values".into(), Value::Object(text));
    let whole: Look = serde_json::from_value(json!({"kind": SCREEN, "picture": pictures})).expect("it was read from this");
    look.insert("picture".into(), serde_json::to_value(whole).expect("plain data")["picture"].clone());

    let (mut told, mut warnings) = (Vec::new(), Vec::new());
    let (wide, high) = match object.build {
        Build::Plane => (object.size[0], object.size[1]),
        _ => (object.size[0], object.size[2]),
    };
    if !matches!(object.build, Build::Plane) && object.size[0] < object.size[1] {
        warnings.push(format!(
            "the front of \"{thing}\" is its narrow side, {wide} m wide and {} m deep: make width and depth change places and turn it with yaw",
            object.size[1]
        ));
    }
    let end = time.as_ref().map(|time| time.end.seconds());
    let begins = |picture: &Picture| -> Result<f64, Error> {
        Ok(picture.start.as_ref().map(|start| start.resolve(&strikes)).transpose()?.map_or(0.0, |tick| tick.seconds()))
    };
    for (n, taken) in new.iter().enumerate() {
        let picture = &pictures[old.len() + n];
        let from = begins(picture)?;
        let next = pictures.iter().map(&begins).collect::<Result<Vec<_>, _>>()?;
        let next = next.into_iter().filter(|start| *start > from).chain(end).fold(f64::INFINITY, f64::min);
        let long = lasts(&taken.list, picture.speed.into());
        let runs = long.map_or(next, |long| next.min(from + long));
        let [w, h] = taken.list.size.map(f64::from);
        let (face, shape) = (f64::from(wide) / f64::from(high), w / h);
        // the share of the picture that is cut off, or of the face that stays dark
        let off = round(100.0 * (1.0 - (face / shape).min(shape / face)), 10.0);
        let what = match picture.fit {
            Fit::Fill => "cut",
            Fit::Whole => "dark",
        };
        if off > 0.5 {
            let (this, other) = match picture.fit {
                Fit::Fill => (format!("{off} % of \"{}\" is cut off", files[n]), "fit=whole shows all of it"),
                Fit::Whole => (format!("{off} % of the face beside \"{}\" stays dark", files[n]), "fit=fill fills it"),
            };
            warnings.push(format!(
                "{this}: it is {w:.0}x{h:.0} and the face {wide} x {high} m; {other}, and a face of {} x {high} m fits",
                round(f64::from(high) * shape, 1000.0)
            ));
        }
        if let Some(long) = long && from + long > next + 1e-6 {
            warnings.push(format!("\"{}\" lasts {} s, but only {} s of it are seen", files[n], round(long, 1000.0), round((next - from).max(0.0), 1000.0)));
        }
        let mut one = json!({
            "source": taken.source, "frames": taken.list.count, "size": taken.list.size, "new": taken.new,
            "from": round(from, 1e4), "to": if next.is_finite() { json!(round(next, 1e4)) } else { Value::Null },
        });
        if let Some(long) = long {
            one["rate"] = json!(taken.list.rate);
            one["seconds"] = json!(round(long, 1e4));
            one["runs_to"] = json!(round(runs, 1e4));
        }
        one[what] = json!(off);
        told.push(one);
    }

    let mut ops = vec![SceneOp::Set {
        path: format!("looks.{name}"),
        value: Value::Object(look),
    }];
    if object.look.as_str() != name {
        ops.push(SceneOp::Set {
            path: format!("{thing}.look"),
            value: json!(name),
        });
    }
    let noop = ops.len() == 1 && matches!(&ops[0], SceneOp::Set { value, .. } if written["looks"].get(&name) == Some(value));
    let mut data = json!({"dry_run": dry_run, "noop": noop, "object": thing, "look": name, "pictures": told, "warnings": warnings, "rev": rev});
    if !dry_run && !noop {
        let op = crate::commands::scene::logged("screen", words);
        data["rev"] = json!(checked(&store, &scene, &strikes, &ops, &op, &options)?);
    }
    let first = begins(&pictures[old.len()])?;
    let mut next = vec![format!("rendom frame --at {}", round(first + 0.5, 1000.0))];
    if dry_run {
        next = vec![words.again("screen", "--dry-run")];
    }
    Ok((data, next))
}

