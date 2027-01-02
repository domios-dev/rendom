//! `rendom bake form`: a distance function becomes triangles in a file, once.

use crate::commands::draw::{film_time, open_gpu, resolve_frame};
use crate::commands::probe::{SCENE, TIME};
use crate::commands::words::{Words, tidy};
use crate::commands::{log, shown};
use crate::load;
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::math::{Vec3, add, scale, sub};
use rendom_core::{Digest, Envelope, Error, Failure, Name, Strikes, TICKS_PER_SECOND, Tick};
use rendom_form::{Baked, Extras, Forms, Mesh, Options, Said, View, bake_all, nearest_of, write_glb};
use rendom_kit::Shape;
use rendom_layout::nearest_names;
use rendom_render::field::{Field, Moment, Paint};
use rendom_render::{Film, shaders::files_now};
use rendom_scene::{Build, OBJECT_RELATION_KEYS, Object, Scene, WorldBox, state_at};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub(crate) mod rigid;
pub(crate) mod scene_bake;

type Answer = Result<(Value, Vec<String>), Error>;

/// The way of baking. Another number makes every file on disk out of date.
const WAY: u32 = 10;

pub const COMMANDS: &[Command] = &[Command {
    path: &["bake", "form"],
    topic: "shapes",
    summary: "Turn a distance form into triangles, once.",
    usage: "rendom bake form NAME [--cell M] [--fine M] [--for FILE] [--keep M] [--turn DEGREES] [--at T | --frames A..B] [--function FILE] [--box X,Y,Z,X,Y,Z] [--colour] [--pattern] [--out FILE] [--again] [--scene FILE] [--time FILE]",
    args: &[
        Arg {
            name: "<name>",
            value: "",
            required: true,
            unit: "object, named shape with --box, or function with --function",
            default: "none (required)",
            about: "Named-shape or film.distance object; shapes like `rock` also work without a scene.",
        },
        Arg {
            name: "--cell",
            value: "M",
            required: false,
            unit: "metres",
            default: "longest side / 200",
            about: "Cell size; thinner detail may be lost (reported in answer).",
        },
        Arg {
            name: "--fine",
            value: "M",
            required: false,
            unit: "metres",
            default: "--cell / 4",
            about: "Refined cell size for thin walls or edges exceeding --keep (equal to --cell disables).",
        },
        Arg {
            name: "--for",
            value: "SCENE",
            required: false,
            unit: "a scene file",
            default: "none",
            about: "Size cells by this scene's camera path (half a pixel at nearest distance, 4x coarser outside the frame); --cell sets the finest floor (default 0.004 m).",
        },
        Arg {
            name: "--keep",
            value: "M",
            required: false,
            unit: "metres",
            default: "--cell / 10",
            about: "Max surface shift when simplifying triangles (0 keeps all).",
        },
        Arg {
            name: "--turn",
            value: "DEGREES",
            required: false,
            unit: "degrees",
            default: "4",
            about: "Max normal turn when simplifying (lower for crisp specular bands).",
        },
        Arg {
            name: "--at",
            value: "T",
            required: false,
            unit: "frame (20f), seconds (1.5), or strike (box.hit+0.2)",
            default: "0f",
            about: "Moment to sample a moving form.",
        },
        Arg {
            name: "--frames",
            value: "A..B",
            required: false,
            unit: "frame range",
            default: "none",
            about: "Bake one mesh per frame in range into one file.",
        },
        Arg {
            name: "--function",
            value: "FILE",
            required: false,
            unit: "Slang file",
            default: "none",
            about: "Bake `float NAME(float3 place)` in metres; needs --box.",
        },
        Arg {
            name: "--box",
            value: "X,Y,Z,X,Y,Z",
            required: false,
            unit: "metres: min corner, max corner",
            default: "object box",
            about: "Bounding box to sample.",
        },
        Arg {
            name: "--colour",
            value: "",
            required: false,
            unit: "switch",
            default: "off",
            about: "Bake vertex colour from film.surface (film.distance parts only).",
        },
        Arg {
            name: "--pattern",
            value: "",
            required: false,
            unit: "switch",
            default: "off",
            about: "Store pattern_point from film.distance as _RENDOM_PATTERN (VEC3), splitting vertices across jumps; only for a part of film.distance.",
        },
        Arg {
            name: "--out",
            value: "FILE",
            required: false,
            unit: "a .glb file",
            default: "meshes/NAME.glb beside the scene",
            about: "Where the triangles go.",
        },
        Arg {
            name: "--again",
            value: "",
            required: false,
            unit: "switch",
            default: "off",
            about: "Bake also when the file is up to date.",
        },
        SCENE,
        TIME,
    ],
    example: Example {
        command: "rendom bake form rock --box -1,-1,0,1,1,2 --cell 0.05 --out rock.glb",
        needs_gpu: false,
        expect: "data.file, digest, triangles, size, at, error in mm (largest, mean, missed, lost), and normals_degrees.",
    },
    errors: &[
        ErrorDoc {
            code: "scene.missing",
            failure: Failure::NotFound,
            when: "Scene file not found.",
        },
        ErrorDoc {
            code: "scene.unknown_name",
            failure: Failure::NotFound,
            when: "Unknown object name (suggests nearest).",
        },
        ErrorDoc {
            code: "form.no_function",
            failure: Failure::Refused,
            when: "Object is not a distance form.",
        },
        ErrorDoc {
            code: "form.too_fine",
            failure: Failure::Refused,
            when: "Cell size too small for memory.",
        },
        ErrorDoc {
            code: "form.nothing",
            failure: Failure::Refused,
            when: "No surface found in box at this moment.",
        },
    ],
    next: "Put it into the scene in place of the function: data.build, data.size and data.at.",
    needs_gpu: true,
    run: Action::Json(run),
}, scene_bake::COMMAND];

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

fn refused(code: &str, message: String, next: &str) -> Error {
    Error::new(Failure::Refused, code, message, next)
}

/// What is baked.
enum What<'a> {
    /// A named shape in its own box.
    Shape(&'a Object),
    /// The part of the film's distance function that belongs to an object.
    Part(&'a Object),
    /// A function that takes a place and gives metres.
    Function(PathBuf),
}

/// A file that is gone when it is no longer needed.
struct Written(PathBuf);

impl Drop for Written {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn moments(words: &Words, time: &rendom_core::FilmTime) -> Result<Vec<Tick>, Error> {
    if let Some(range) = words.get("--frames") {
        if words.has("--at") {
            return Err(words.wrong("give --at for one moment or --frames for many"));
        }
        let ends = range.split_once("..").and_then(|(a, b)| {
            let frame = |text: &str| text.trim().trim_end_matches('f').parse::<i64>().ok();
            Some((frame(a)?, frame(b)?))
        });
        let (first, last) = ends.filter(|(a, b)| a <= b).ok_or_else(|| words.wrong(format!("--frames {range} is not A..B")))?;
        return Ok((first..=last).map(|frame| time.rate.frame_to_tick(frame)).collect());
    }
    let frame = words.get("--at").map_or(Ok(0), |at| resolve_frame(at, time))?;
    Ok(vec![time.rate.frame_to_tick(i64::from(frame))])
}

fn space_of(words: &Words) -> Result<Option<[Vec3; 2]>, Error> {
    let Some(text) = words.get("--box") else {
        return Ok(None);
    };
    let numbers: Vec<f32> = text.split(',').filter_map(|part| part.trim().parse().ok()).collect();
    match numbers[..] {
        [a, b, c, d, e, f] => Ok(Some([[a, b, c], [d, e, f]])),
        _ => Err(words.wrong(format!("--box {text} is not six numbers with commas"))),
    }
}

/// The text of a film's distance file that holds one function and nothing else.
fn alone(text: &str) -> Result<Written, Error> {
    let name = format!("rendom_form_{}_{}.slang", std::process::id(), Digest::of(text.as_bytes()).to_string().split_at(12).0);
    let path = std::env::temp_dir().join(name);
    std::fs::write(&path, text).map_err(|error| {
        Error::new(Failure::Engine, "form.write", format!("{} cannot be written: {error}", path.display()), "look at the room on the disk")
    })?;
    Ok(Written(path))
}

fn slang_path(path: &Path) -> String {
    let path = std::path::absolute(path).unwrap_or_else(|_| path.into());
    path.to_string_lossy().replace('\\', "/")
}

const ONLY: &str = "FieldPoint film_distance(float3 place, FilmMoment moment)\n{ FieldPoint found; found.object = 1; found.pattern_point = place; found.distance = ";

fn shape_source(shape: &Shape, file: &Path, values: &[f32], size: Vec3, seed: u32) -> String {
    let sets: String = shape.values.iter().zip(values).map(|(knob, value)| format!(" my.{} = {value:?};", knob.name)).collect();
    let [x, y, z] = size;
    format!(
        "import film;\n{}#include \"{}\"\nfloat asked(float3 place) {{ {} my; my.size = float3({x:?}, {y:?}, {z:?}); my.seed = {seed}u;{sets} return {}(place, my); }}\n{ONLY}asked(place); return found; }}\n",
        shape.slang_struct(), slang_path(file), shape.slang_type(), shape.name
    )
}

/// The scene a function of its own is asked in, when there is none.
fn no_scene() -> Scene {
    let text = json!({"schema": "rendom.scene/1", "name": "form", "frame": [1080, 1920], "seed": 1, "objects": [], "looks": {},
        "shots": [{"name": "s1", "from": 0, "to": 3600, "camera": [{"at": 0, "pos": [0, -5, 0], "target": [0, 0, 0], "vfov": 30}]}]});
    Scene::read("form.json", &text.to_string()).expect("a scene of our own")
}

/// Who answers for the function.
enum Of<'a> {
    Card(&'a mut Field, Vec<Moment>, Option<&'a mut Paint>),
    /// Shape and values at each moment.
    Processor(&'a Object, u32, Vec<(Shape, Vec<f32>)>),
}

/// The function at all its moments.
struct Moments<'a> {
    film: Film<'a>,
    ticks: &'a [Tick],
    /// The number of the object that is baked.
    id: u32,
    cell: f32,
    of: Of<'a>,
    /// The brightest light the shader gives off by itself.
    glow: f32,
}

impl Forms for Moments<'_> {
    fn ask(&mut self, questions: &[(usize, &[Vec3])]) -> Result<Vec<Vec<Said>>, Error> {
        match &mut self.of {
            Of::Card(card, moments, _) => {
                let questions: Vec<_> = questions.iter().map(|(moment, places)| (&moments[*moment], *places)).collect();
                card.ask_at(&questions, |distance, object| Said { distance, ours: object == self.id })
            }
            Of::Processor(object, seed, shapes) => {
                let one = |(moment, places): &(usize, &[Vec3])| {
                    let (shape, values) = &shapes[*moment];
                    let far = |place: &Vec3| shape.distance(*place, object.size, *seed, values).unwrap_or(f32::MAX);
                    rendom_form::in_parallel(places, |place| Said { distance: far(place), ours: true })
                };
                Ok(questions.iter().map(one).collect())
            }
        }
    }

    fn paint(&mut self, moment: usize, places: &[(Vec3, Vec3)]) -> Result<Vec<Vec3>, Error> {
        let Of::Card(_, _, Some(paint)) = &mut self.of else {
            unreachable!("asked only with a shader");
        };
        let found = paint.ask(self.film, self.ticks[moment], places, self.cell)?;
        self.glow = found.iter().flat_map(|one| one.glow).fold(self.glow, f32::max);
        Ok(found.into_iter().map(|one| one.colour.map(|c| if c.is_finite() { c.max(0.0) } else { 0.0 })).collect())
    }

    fn pattern(&mut self, moment: usize, places: &[Vec3]) -> Result<Vec<Vec3>, Error> {
        let Of::Card(card, moments, _) = &mut self.of else {
            unreachable!("asked only for a part of film.distance");
        };
        card.pattern_at(&moments[moment], places)
    }

    fn pattern_many(&mut self, questions: &[(usize, &[Vec3])]) -> Result<Vec<Vec<Vec3>>, Error> {
        let Of::Card(card, moments, _) = &mut self.of else {
            unreachable!("asked only for a part of film.distance");
        };
        let qs: Vec<_> = questions.iter().map(|(moment, places)| (&moments[*moment], *places)).collect();
        card.pattern_at_many(&qs)
    }
}

/// A scene with one named shape of the engine in this box, for who has none yet.
fn shape_alone(name: &str, space: [Vec3; 2]) -> Option<Scene> {
    let shape = Shape::find(name)?;
    let mut text = serde_json::to_value(no_scene()).ok()?;
    text["objects"] = json!([{"name": shape.name, "class": "free", "size": sub(space[1], space[0]), "size_reason": "asked",
        "at": scale(add(space[0], space[1]), 0.5), "look": "plain", "build": {"kind": "field", "shape": name}}]);
    text["looks"] = json!({"plain": {"kind": "material.plain"}});
    Scene::read("form.json", &text.to_string()).ok()
}

fn answer(words: &Words) -> Answer {
    let [name] = words.exactly("the name of a form")?;
    let path = words.scene();
    let function = words.get("--function").map(PathBuf::from);
    let mut given = space_of(words)?;
    let shape = given.filter(|_| function.is_none()).and_then(|space| shape_alone(name, space));
    let loaded = match (function.is_some() || shape.is_some()) && !path.exists() {
        true => None,
        false => {
            let strikes = words.strikes()?;
            Some(load::scene(&path, || Ok(strikes.clone()))?)
        }
    };
    let empty = no_scene();
    let mut scene = loaded.as_ref().map_or(&empty, |loaded| &loaded.scene);
    // an object of the scene goes before a shape that is called the same
    if let Some(shape) = shape.as_ref().filter(|_| !scene.objects.iter().any(|object| object.name.as_str() == name)) {
        (scene, given) = (shape, None);
    }
    let named = words.get("--time").map(Path::new);
    let time = film_time(&path, named, words.usage, scene)?;
    let folder = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let snapshot = crate::load::snapshot(scene, &time, folder, None)?;
    let film = snapshot.film();
    let what = match function {
        Some(file) if !file.is_file() => {
            return Err(Error::new(Failure::NotFound, "form.no_file", format!("{} is not there", shown(&file)), "name a Slang file with the function"));
        }
        Some(file) => What::Function(file),
        None => {
            let object = scene.objects.iter().find(|object| object.name.as_str() == name).ok_or_else(|| {
                let known = scene.objects.iter().map(|object| object.name.as_str());
                let near = nearest_names(name, known, 3).join(", ");
                Error::new(Failure::NotFound, "scene.unknown_name", format!("no object \"{name}\""), format!("nearest names: {near}"))
            })?;
            match &object.build {
                Build::Field { shape: Some(_), .. } => What::Shape(object),
                Build::Field { shape: None, .. } => What::Part(object),
                _ => {
                    return Err(refused(
                        "form.no_function",
                        format!("\"{name}\" is no distance form"),
                        "bake an object of \"build\": {\"kind\": \"field\"}; everything else is triangles or boxes already",
                    ));
                }
            }
        }
    };
    let ticks = moments(words, &time)?;
    let states: Vec<BTreeMap<Name, f32>> = ticks
        .iter()
        .map(|tick| Ok(state_at(scene, &time.strikes, *tick)?.values))
        .collect::<Result<_, Error>>()?;
    // where to look, at each moment
    let spaces: Vec<[Vec3; 2]> = ticks
        .iter()
        .map(|tick| match (&what, given) {
            (_, Some(space)) => Ok(space),
            (What::Shape(object), None) => Ok([object.size.map(|x| -0.5 * x), object.size.map(|x| 0.5 * x)]),
            (What::Part(object), None) => {
                let state = state_at(scene, &time.strikes, *tick)?;
                let own = state.objects.iter().find(|own| own.name == object.name).expect("the state holds every object");
                let corners = own.space()?.corners();
                let of = |pick: fn(f32, f32) -> f32| std::array::from_fn(|i| corners.iter().map(|c| c[i]).reduce(pick).unwrap_or(0.0));
                Ok([of(f32::min), of(f32::max)])
            }
            (What::Function(_), None) => Err(words.wrong("--function needs --box: where to look")),
        })
        .collect::<Result<_, Error>>()?;
    let longest = spaces.iter().map(|[low, high]| (0..3).map(|i| high[i] - low[i]).fold(0.0, f32::max)).fold(0.0, f32::max);
    let for_path = words.get("--for").map(PathBuf::from);
    let for_loaded = match &for_path {
        Some(fp) if *fp != path => {
            // Load OTHER_SCENE using its own clock/time.json (or empty strikes when absent), never `--scene`'s strikes.
            let l = load::scene(fp, || {
                let has_time = fp.with_file_name("clock.json").exists() || fp.with_file_name("time.json").exists();
                if has_time {
                    Ok(crate::commands::load_time(Some(fp), None, words.usage)?.time.strikes)
                } else {
                    Ok(Strikes::default())
                }
            })?;
            let t = film_time(fp, None, words.usage, &l.scene)?;
            Some((l, t))
        }
        _ => None,
    };
    let (views, cam_height, cam_scene_label) = match &for_path {
        Some(fp) => {
            let (cam_scene, cam_strikes) = match &for_loaded {
                Some((l, t)) => (&l.scene, &t.strikes),
                None => (scene, &time.strikes),
            };
            let need_states = matches!(&what, What::Shape(obj) if cam_scene.objects.iter().any(|o| o.name == obj.name && has_motion(o)));
            let (sampled, height, _) = sample_scene_views(cam_scene, cam_strikes, need_states);
            if sampled.is_empty() {
                return Err(refused(
                    "form.no_camera",
                    format!("{} has no valid camera views for --for", shown(fp)),
                    "add a shot with camera keys to that scene, or pass --cell M instead",
                ));
            }
            // For a named shape (`What::Shape`), the SDF is evaluated in object-local space `[-size/2, +size/2]`:
            // transform every world-space camera view into object-local coordinates at that tick (so both offset
            // shapes and moving shapes entering the picture are sized by their nearest in-frame moment).
            let raw_views: Vec<View> = match &what {
                What::Shape(obj) => {
                    let obj_idx = cam_scene.objects.iter().position(|o| o.name == obj.name);
                    sampled
                        .into_iter()
                        .map(|(_, view, st)| {
                            let (at, turn) = obj_idx
                                .and_then(|idx| st.and_then(|s| s.objects.get(idx).and_then(|o| o.space().ok())))
                                .map(|wb| (wb.middle, wb.turn))
                                .unwrap_or_else(|| (obj.at, obj.turn()));
                            view.in_local(at, turn)
                        })
                        .collect()
                }
                _ => sampled.into_iter().map(|(_, v, _)| v).collect(),
            };
            (dedup_views(raw_views), Some(height), Some(shown(fp)))
        }
        None => (Vec::new(), None, None),
    };
    let adaptive = !views.is_empty();
    let min_cell = words.number("--cell")?.unwrap_or(if adaptive { 0.004 } else { longest / 200.0 });
    let max_cell = 2.048;
    // In --for mode, never use a cell floor or simplification tolerance finer than the smallest camera-requested cell
    // anywhere in the box: distant forms keep their pixel-sized cell and keep = 0.1 * cell (0.05 px) instead of 0.4 mm.
    let cell = if adaptive {
        spaces
            .iter()
            .map(|[low, high]| rendom_form::want_of(&views, *low, *high, min_cell, max_cell))
            .fold(max_cell, f32::min)
            .max(min_cell)
    } else {
        min_cell
    };
    let options = Options {
        cell,
        fine: if adaptive { cell } else { words.number("--fine")?.unwrap_or(0.25 * cell) },
        max_cell,
        views,
        keep: words.number("--keep")?.unwrap_or(0.1 * cell),
        turn: words.number("--turn")?.unwrap_or(4.0),
        // many frames of one form share the work of the measure
        probes: (80_000 / ticks.len()).clamp(10_000, 40_000),
    };
    let out = words.get("--out").map_or_else(|| folder.join("meshes").join(format!("{name}.glb")), PathBuf::from);

    // everything the triangles follow from, but the files of the function
    let object = match &what {
        What::Shape(object) => json!([object.build, object.size]),
        What::Part(object) => json!([object.name]),
        What::Function(file) => json!([slang_path(file), name]),
    };
    let coloured = words.has("--colour");
    let patterned = words.has("--pattern");
    let view_stamp: Vec<[f32; 9]> = options
        .views
        .iter()
        .map(|v| [v.pos[0], v.pos[1], v.pos[2], v.forward[0], v.forward[1], v.forward[2], v.tan_half_x, v.tan_half_y, v.pixel_at_one])
        .collect();
    let follows = json!([WAY, coloured, patterned, object, spaces, [options.cell, options.fine, options.max_cell, options.keep, options.turn], view_stamp, ticks.iter().map(|t| t.0).collect::<Vec<_>>(), states]);
    let stamp = |files: &[(String, Digest)]| {
        let files: Vec<_> = files.iter().filter(|(name, _)| !name.contains("rendom_form_")).collect();
        Digest::of(json!([follows, files]).to_string().as_bytes()).to_string()
    };
    if !words.has("--again")
        && let Some(old) = extras_of(&out)
    {
        let names = old["files"].as_array().into_iter().flatten().filter_map(|name| name.as_str().map(String::from));
        if old["stamp"] == json!(stamp(&files_now(folder, names))) {
            let mut data = json!({"up_to_date": true, "file": shown(&out)});
            for key in ["digest", "triangles", "size", "at", "error_mm", "normals_degrees", "build", "camera"] {
                if let Some(val) = old.get(key) {
                    data[key] = val.clone();
                }
            }
            data["digest"] = json!(digest_of(&out)?);
            data["build"] = build_of(&out, folder)?;
            return Ok((tidy(data), vec![words.again("bake form", "--again") + " --again"]));
        }
    }

    let start = Instant::now();
    let mut written = None;
    let mut card = None;
    // one for the whole command, and none for what the processor can do
    let device = std::cell::OnceCell::new();
    let gpu = || -> Result<&rendom_gpu::Device, Error> {
        if device.get().is_none() {
            let _ = device.set(open_gpu()?);
        }
        Ok(device.get().expect("just opened"))
    };
    if patterned && !matches!(&what, What::Part(_)) {
        return Err(refused(
            "form.no_pattern",
            format!("\"{name}\" is not part of film.distance and has no pattern_point to bake"),
            "leave out --pattern; meshes without it already get pattern_point from their box",
        ));
    }
    let open = |file: Option<&Path>| -> Result<Field, Error> {
        match file {
            None if patterned => Field::new_with_pattern(gpu()?, film, ticks[0]),
            None => Field::new(gpu()?, film, ticks[0]),
            Some(file) => Field::of_file(gpu()?, film, file, ticks[0]),
        }
    };
    match &what {
        What::Part(_) => card = Some(open(None)?),
        What::Function(file) => {
            let text = format!("import film;\n#include \"{}\"\n{ONLY}{name}(place); return found; }}\n", slang_path(file));
            card = Some(open(Some(&written.insert(alone(&text)?).0))?);
        }
        What::Shape(object) => {
            let (shape, _) = scene.shape_of(object, &states[0])?.expect("it names a shape");
            if let Some(file) = &shape.file {
                if !shape.layers.is_empty() || ticks.len() > 1 {
                    return Err(refused(
                        "form.no_function",
                        format!("the shape \"{}\" of the film reads a layer, or is asked at many moments", shape.name),
                        "bake it at one moment and without layers, or write it as a function: --function FILE",
                    ));
                }
                let (_, values) = scene.shape_of(object, &states[0])?.expect("it names a shape");
                let text = shape_source(&shape, &folder.join(file), &values, object.size, seed_of(object)?);
                card = Some(open(Some(&written.insert(alone(&text)?).0))?);
            }
        }
    }
    let mut paint = match &what {
        What::Part(object) if coloured => Paint::new(gpu()?, film, object)?,
        _ => None,
    };
    if coloured && paint.is_none() {
        return Err(refused(
            "form.no_colour",
            format!("\"{name}\" has no surface shader that could be asked for colours"),
            "leave out --colour; the look of the object gives the colour of a mesh as well",
        ));
    }
    let compiled = start.elapsed().as_secs_f64();
    if card.is_some() {
        log("form", format!("the function is on the card after {compiled:.1} s"));
    }
    let id = match &what {
        What::Part(object) => object.id().0,
        _ => 1,
    };
    // two cores for each moment when there are many: eight in all
    rendom_form::hold_to_cores(8);
    let mut moments = Moments { film, ticks: &ticks, id, cell: options.cell, glow: 0.0, of: match (card.as_mut(), &what) {
        (Some(card), _) => {
            let moments = ticks.iter().map(|tick| card.moment_at(film, *tick)).collect::<Result<_, Error>>()?;
            Of::Card(card, moments, paint.as_mut())
        }
        (None, What::Shape(object)) => {
            let shapes = states.iter().map(|values| Ok(scene.shape_of(object, values)?.expect("it names a shape")));
            Of::Processor(object, seed_of(object)?, shapes.collect::<Result<_, Error>>()?)
        }
        _ => unreachable!("only a shape of the engine is asked without the card"),
    } };
    let mut tell = |moment: usize, text: &str| match ticks.len() {
        1 => log("form", text.to_owned()),
        // of many moments only the last step of each
        _ if text.contains("joined") => log("form", format!("frame {}: {text}", time.rate.tick_to_frame(ticks[moment]))),
        _ => {}
    };
    let all: Vec<Baked> = bake_all(&mut moments, coloured, patterned, &spaces, &options, &mut tell)?;
    let glows = moments.glow;
    let files = card.as_ref().map(|card| rendom_sim::Distances::files(card)).unwrap_or_default();
    drop(written);

    // around the middle of all meshes, so that the numbers in the file are small
    let whole = all.iter().map(|one| one.mesh.space()).fold([[f32::MAX; 3], [f32::MIN; 3]], |[low, high], [a, b]| {
        [std::array::from_fn(|i| low[i].min(a[i])), std::array::from_fn(|i| high[i].max(b[i]))]
    });
    let middle = scale(add(whole[0], whole[1]), 0.5);
    let size = sub(whole[1], whole[0]);
    let worst = |of: fn(&rendom_form::Measured) -> f32| all.iter().map(|one| of(&one.error)).fold(0.0, f32::max);
    let mm = |metres: f32| (f64::from(metres) * 1e6).round() / 1e3;
    let error = json!({"largest": mm(worst(|e| e.largest)), "mean": mm(worst(|e| e.mean)), "99_percent_below": mm(worst(|e| e.most)),
        "missed": mm(worst(|e| e.missed)), "lost_percent": (f64::from(worst(|e| e.lost)) * 1e4).round() / 1e2});
    // what no distance shows
    let turned = json!({"99_percent_below": (f64::from(worst(|e| e.turned)) * 1e2).round() / 1e2, "over_percent": (f64::from(worst(|e| e.bent)) * 1e4).round() / 1e2,
        "over": options.turn});
    let lost = worst(|e| e.lost);
    let triangles: Vec<usize> = all.iter().map(|one| one.mesh.corners.len()).collect();
    let open: usize = all.iter().map(|one| one.mesh.open_edges()).sum();
    let (before, asked) = (all.iter().map(|one| one.before).sum::<usize>(), all.iter().map(|one| one.asked).sum::<u64>());
    let meshes: Vec<Mesh> = all
        .into_iter()
        .map(|one| {
            let mut mesh = one.mesh;
            mesh.places.iter_mut().for_each(|place| *place = sub(*place, middle));
            mesh
        })
        .collect();
    let near = |v: Vec3| v.map(|x| (f64::from(x) * 1e4).round() / 1e4);
    // where the middle of the mesh belongs: a shape is told in its own box, a part of the film in the world
    let at = match &what {
        What::Shape(object) => add(object.at, rendom_core::math::rotate(object.turn(), middle)),
        _ => middle,
    };
    let count = if triangles.len() == 1 { json!(triangles[0]) } else { json!(triangles) };
    let names: Vec<&String> = files.iter().map(|(name, _)| name).filter(|name| !name.contains("rendom_form_")).collect();
    let mut extras = Extras::new();
    for (key, value) in [
        ("form", json!(name)),
        ("cell", json!(options.cell)),
        ("stamp", json!(stamp(&files))),
        ("files", json!(names)),
        ("error_mm", error.clone()),
        ("normals_degrees", turned.clone()),
        ("triangles", count.clone()),
        ("size", json!(near(size))),
        ("at", json!(near(at))),
        ("box", json!([sub(whole[0], middle), sub(whole[1], middle)])),
    ] {
        extras.insert(key.into(), value);
    }
    // a form baked once stands at all times
    if ticks.len() > 1 {
        extras.insert("ticks".into(), json!(ticks.iter().map(|tick| tick.0).collect::<Vec<_>>()));
    }
    let camera_meta = cam_scene_label.as_ref().map(|label| {
        // Size & distance by the nearest in-frustum moment if ever in frame, else overall nearest.
        let in_frame: Vec<View> = options.views.iter().copied().filter(|v| v.in_frustum(whole[0], whole[1])).collect();
        let near_m = if !in_frame.is_empty() {
            nearest_of(&in_frame, whole[0], whole[1])
        } else {
            nearest_of(&options.views, whole[0], whole[1])
        };
        // Unclamped camera target cell size (metres) so camera_bake_warnings compares apples-to-apples even when --cell sets a coarser floor.
        let want_cell = rendom_form::want_of(&options.views, whole[0], whole[1], 1e-6, 1e6);
        json!({
            "scene": label,
            "height": cam_height.unwrap_or(scene.frame[1].max(1)),
            "nearest_m": (f64::from(near_m) * 1e3).round() / 1e3,
            "want_cell": (f64::from(want_cell) * 1e6).round() / 1e6,
            "cell_min": options.cell,
            "cell_max": options.max_cell,
        })
    });
    if let Some(meta) = &camera_meta {
        extras.insert("camera".into(), meta.clone());
    }
    let bytes = write_glb(name, &meshes, &extras);
    write(&out, &bytes)?;
    let mut data = json!({
        "file": shown(&out), "digest": Digest::of(&bytes).to_string(), "bytes": bytes.len(),
        "triangles": count, "before": before, "closed": open == 0, "open_edges": open,
        "cell": options.cell, "error_mm": error, "normals_degrees": turned, "size": near(size), "at": near(at), "build": build_of(&out, folder)?,
        "asked": asked, "function_seconds": (compiled * 100.0).round() / 100.0, "seconds": (start.elapsed().as_secs_f64() * 100.0).round() / 100.0,
    });
    if let Some(meta) = camera_meta {
        data["camera"] = meta;
    }
    if coloured {
        data["colours"] = json!("COLOR_0, linear: the colour that light falls on");
        if glows > 0.0 {
            data["glow"] = json!(glows);
            data["note"] = json!("the shader also paints light of its own (glow), which lamps and camera change; it is not in the file");
        }
    }
    if patterned {
        data["pattern"] = json!("_RENDOM_PATTERN, VEC3: pattern_point from film.distance");
    }
    if ticks.len() > 1 {
        data["frames"] = json!(ticks.len());
    }
    let costs = [card.as_ref().map(|card| card.cost), paint.as_ref().map(|paint| paint.cost)];
    if card.is_some() {
        let (mut seconds, mut waited, mut submissions, mut longest) = (0.0, 0.0, 0, 0.0f64);
        for cost in costs.iter().flatten() {
            seconds += cost.card;
            waited += cost.seconds;
            submissions += cost.submissions;
            longest = longest.max(cost.longest);
        }
        data["card"] = json!({"seconds": (seconds * 100.0).round() / 100.0, "with_waiting": (waited * 100.0).round() / 100.0, "submissions": submissions, "longest_ms": (longest * 1e3).round()});
    }
    // the words that put it into the scene
    let file = out.strip_prefix(folder).unwrap_or(&out);
    let words_of = |v: Vec3| near(v).map(|x| x.to_string()).join(",");
    let there = scene.objects.iter().any(|object| object.name.as_str() == name) && loaded.as_ref().is_some_and(|l| std::ptr::eq(scene, &l.scene));
    let mut next = vec![match there {
        // in place of the function: beside it both would stand in one another
        true => {
            // the place is given in numbers now, so the words that gave it before go away
            let text = std::fs::read(&path).ok().and_then(|text| serde_json::from_slice::<Value>(&text).ok()).unwrap_or_default();
            let own = text["objects"].as_array().into_iter().flatten().find(|object| object["name"] == name);
            let gone = OBJECT_RELATION_KEYS.iter().filter(|key| own.is_some_and(|own| own.get(key).is_some()));
            let gone: String = gone.map(|key| format!(" {name}.{key} null")).collect();
            format!("rendom scene set {name}.build '{}' {name}.size [{}] {name}.at [{}]{gone} --by NAME", build_of(&out, folder)?, words_of(size), words_of(at))
        }
        false => format!("rendom scene mesh add {name} {} height={} at=[{}] --by NAME", shown(file), near(size)[2], words_of(at)),
    }];
    if lost > 0.01 {
        let mut again = format!("rendom bake form {name} --cell {}", 0.5 * options.cell);
        for (flag, value) in words.given().filter(|(flag, _)| *flag != "--cell") {
            again += &format!(" {flag}{}{value}", if value.is_empty() { "" } else { " " });
        }
        next.push(again);
    }
    Ok((tidy(data), next))
}

fn seed_of(object: &Object) -> Result<u32, Error> {
    let (table, _) = object.pieces().expect("a named shape is one piece");
    Ok(table.pieces(object.id())?[0].seed)
}

fn write(path: &Path, bytes: &[u8]) -> Result<(), Error> {
    let wrong = |error: std::io::Error| {
        Error::new(Failure::Engine, "form.write", format!("{} cannot be written: {error}", shown(path)), "look at the folder and the room on the disk")
    };
    if let Some(folder) = path.parent().filter(|folder| !folder.as_os_str().is_empty()) {
        std::fs::create_dir_all(folder).map_err(wrong)?;
    }
    let part = path.with_extension(format!("part{}", std::process::id()));
    std::fs::write(&part, bytes).map_err(wrong)?;
    rendom_files::replace(&part, path).map_err(wrong)
}

fn digest_of(path: &Path) -> Result<String, Error> {
    let bytes = std::fs::read(path)
        .map_err(|error| Error::new(Failure::NotFound, "form.no_file", format!("{} cannot be read: {error}", shown(path)), "bake it again: --again"))?;
    Ok(Digest::of(&bytes).to_string())
}

/// The `build` of an object that is made of this file.
fn build_of(path: &Path, folder: &Path) -> Result<Value, Error> {
    let file = path.strip_prefix(folder).unwrap_or(path);
    let mut build = json!({"kind": "mesh", "file": shown(file), "digest": digest_of(path)?});
    if let Some(ticks) = extras_of(path).and_then(|own| own.get("ticks").cloned()) {
        build["ticks"] = ticks;
    }
    Ok(build)
}

fn has_motion(object: &Object) -> bool {
    match &object.build {
        Build::Solid { operators, .. }
        | Build::Pieces { operators, .. }
        | Build::Copies { operators, .. }
        | Build::Points { operators, .. }
        | Build::Letters { operators, .. }
        | Build::Mesh { operators, .. }
        | Build::Field { operators, .. } => !operators.nodes.is_empty(),
        Build::Plane | Build::Volume { .. } | Build::Water { .. } => false,
    }
}

/// Samples camera views across every shot of `scene` at the scene's own vertical resolution, calling `state_at`
/// at most once per tick (and never for still shots when `need_states` is false). Returns `(samples, height, state_calls)`.
fn sample_scene_views(
    scene: &Scene,
    strikes: &Strikes,
    need_states: bool,
) -> (Vec<(Tick, View, Option<rendom_scene::FrameState>)>, u32, usize) {
    let height = scene.frame[1].max(1);
    let aspect = scene.frame[0] as f32 / height as f32;
    let mut out: Vec<(Tick, View, Option<rendom_scene::FrameState>)> = Vec::new();
    let mut seen_ticks: std::collections::HashSet<i64> = std::collections::HashSet::new();
    let mut state_calls = 0usize;
    let to_view = |cam: &rendom_core::Camera| View::new(cam.pos, cam.target, cam.vfov, aspect, cam.shift, height);
    let step_ticks = TICKS_PER_SECOND / 4; // every 0.25 s
    // Evaluate a lightweight Scene without tracks/models/looks/groups: `camera_bake_warnings` only
    // reads camera + object transforms, never track values (avoiding cloning/evaluating 10k+ tracks).
    let light_scene = Scene {
        schema: scene.schema.clone(),
        name: scene.name.clone(),
        frame: scene.frame,
        seed: scene.seed,
        speed: scene.speed,
        wind: None,
        film: Default::default(),
        objects: if need_states { scene.objects.clone() } else { Vec::new() },
        models: BTreeMap::new(),
        groups: Vec::new(),
        looks: BTreeMap::new(),
        tracks: BTreeMap::new(),
        links: Vec::new(),
        light_zones: Vec::new(),
        acts: Vec::new(),
        scripts: Vec::new(),
        sound: None,
        sounds: Vec::new(),
        buses: Vec::new(),
        rooms: Vec::new(),
        shots: scene.shots.clone(),
    };
    let cam_only = Some(light_scene);
    for shot in &scene.shots {
        let still_cam = shot.camera.len() == 1
            || shot.camera.windows(2).all(|w| w[0].camera == w[1].camera);
        if still_cam && !need_states {
            if let Some(key) = shot.camera.first() {
                let tick = key.at.resolve(strikes).unwrap_or(Tick(0));
                if let Some(v) = to_view(&key.camera) {
                    out.push((tick, v, None));
                }
            }
            continue;
        }
        let mut ticks_to_eval: Vec<Tick> = Vec::new();
        for key in &shot.camera {
            if let Ok(t) = key.at.resolve(strikes)
                && seen_ticks.insert(t.0)
            {
                ticks_to_eval.push(t);
            }
        }
        if let (Ok(from), Ok(to)) = (shot.from.resolve(strikes), shot.to.resolve(strikes))
            && to > from
        {
            let stride = step_ticks.max((to.0 - from.0) / 400).max(1);
            let mut t = from.0;
            while t < to.0 {
                if seen_ticks.insert(t) {
                    ticks_to_eval.push(Tick(t));
                }
                t += stride;
            }
            if seen_ticks.insert(to.0 - 1) {
                ticks_to_eval.push(Tick(to.0 - 1));
            }
        }
        for tick in ticks_to_eval {
            state_calls += 1;
            let eval_scene = cam_only.as_ref().unwrap_or(scene);
            if let Ok(st) = state_at(eval_scene, strikes, tick)
                && let Some(v) = to_view(&st.camera)
            {
                out.push((tick, v, need_states.then_some(st)));
            }
        }
    }
    (out, height, state_calls)
}

/// Deduplicates camera views by pose, field of view, and lens shift.
fn dedup_views(views: impl IntoIterator<Item = View>) -> Vec<View> {
    let mut unique: Vec<View> = Vec::new();
    for v in views {
        let same = unique.iter().any(|old| {
            let dp = sub(old.pos, v.pos);
            rendom_core::math::dot(dp, dp) < 1e-4
                && rendom_core::math::dot(old.forward, v.forward) > 0.9999
                && (old.tan_half_y - v.tan_half_y).abs() < 1e-4
                && (old.shift[0] - v.shift[0]).abs() < 1e-4
                && (old.shift[1] - v.shift[1]).abs() < 1e-4
        });
        if !same {
            unique.push(v);
        }
    }
    unique
}

fn aabb_of(wb: &WorldBox) -> [Vec3; 2] {
    let corners = wb.corners();
    let low: Vec3 = std::array::from_fn(|i| corners.iter().map(|c| c[i]).fold(f32::MAX, f32::min));
    let high: Vec3 = std::array::from_fn(|i| corners.iter().map(|c| c[i]).fold(f32::MIN, f32::max));
    [low, high]
}

/// What the asked quality leaves out of the picture, said aloud: air volumes outside the fast way, distance forms in it.
pub(crate) fn left_out_warning(scene: &Scene, way: rendom_render::Way) -> Option<Error> {
    let shown = |wanted: fn(&Build) -> bool| -> Vec<&str> {
        let seen = scene.objects.iter().filter(|o| !o.hidden && wanted(&o.build));
        seen.map(|o| o.name.as_str()).collect()
    };
    let (names, what, next) = match way {
        rendom_render::Way::Full => (
            shown(|b| matches!(b, Build::Volume { .. })),
            "air volumes",
            "draw with --quality fast, or use a look air.fog, which every quality draws",
        ),
        rendom_render::Way::Fast => (
            shown(|b| matches!(b, Build::Field { .. })),
            "distance forms",
            "bake them to models: rendom bake scene, or rendom bake form NAME",
        ),
        _ => return None,
    };
    if names.is_empty() {
        return None;
    }
    let more = if names.len() > 6 { format!(" and {} more", names.len() - 6) } else { String::new() };
    let list = names[..names.len().min(6)].join(", ");
    Some(Error::new(
        Failure::Refused,
        "render.left_out",
        format!("this quality does not draw {what}: {list}{more}"),
        next,
    ))
}

/// Call counts recorded by [`camera_bake_warnings_with_stats`] for deterministic CPU tests.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CameraCheckStats {
    pub state_calls: usize,
    pub unique_views: usize,
    pub group_checks: usize,
    pub copy_checks: usize,
}

/// Non-blocking warnings for meshes baked with `--for` (direct objects and model meshes placed via `copies`)
/// whose required cell size in the present scene (accounting for distance, vfov, frame height, frustum entry,
/// and animated motion) has dropped below half of what they were baked for.
pub(crate) fn camera_bake_warnings(scene: &Scene, strikes: &Strikes, folder: &Path, scene_path: &Path) -> Vec<Error> {
    camera_bake_warnings_with_stats(scene, strikes, folder, scene_path).0
}

pub(crate) fn camera_bake_warnings_with_stats(
    scene: &Scene,
    strikes: &Strikes,
    folder: &Path,
    scene_path: &Path,
) -> (Vec<Error>, CameraCheckStats) {
    let mut stats = CameraCheckStats::default();
    // Fast skip when no object or model carries a mesh
    let has_mesh = scene.objects.iter().any(|o| matches!(o.build, Build::Mesh { .. }))
        || scene.models.values().flatten().any(|o| matches!(o.build, Build::Mesh { .. }));
    if !has_mesh {
        return (Vec::new(), stats);
    }

    type CamMeta = (String, f64, Option<f64>);
    let mut cam_cache: std::collections::HashMap<&str, Option<CamMeta>> = std::collections::HashMap::new();
    let mut load_cam = |file: &str| -> Option<CamMeta> {
        if let Some(cached) = cam_cache.get(file) {
            return cached.clone();
        }
        let parsed = (|| -> Option<CamMeta> {
            let extras = extras_of(&folder.join(file))?;
            let cam = extras.get("camera")?;
            let baked_near = cam.get("nearest_m").and_then(Value::as_f64)?;
            let baked_want = cam.get("want_cell").and_then(Value::as_f64).filter(|&w| w > 0.0);
            if baked_want.is_none() && !(baked_near > 0.0) {
                return None;
            }
            let baked_scene = cam.get("scene").and_then(Value::as_str).unwrap_or("scene.json").to_owned();
            Some((baked_scene, baked_near, baked_want))
        })();
        // leak-free: key lives inside `scene` which outlives this function
        let key: &str = scene
            .objects
            .iter()
            .chain(scene.models.values().flatten())
            .find_map(|o| match &o.build {
                Build::Mesh { file: f, .. } if f.as_str() == file => Some(f.as_str()),
                _ => None,
            })
            .unwrap_or("");
        if !key.is_empty() {
            cam_cache.insert(key, parsed.clone());
        }
        parsed
    };

    struct CopyGroup<'a> {
        outer_box: [Vec3; 2],
        copies_obj: &'a Object,
        body: &'a Object,
        variants: Vec<u32>,
    }

    struct Target<'a> {
        name: String,
        baked_scene: String,
        baked_near: f64,
        baked_want: Option<f64>,
        object_idx: Option<(usize, bool)>,
        copy_groups: Vec<CopyGroup<'a>>,
    }

    let mut targets: Vec<Target> = Vec::new();
    let mut any_moving_direct = false;

    for (idx, object) in scene.objects.iter().enumerate() {
        if let Build::Mesh { file, .. } = &object.build
            && let Some((baked_scene, baked_near, baked_want)) = load_cam(file)
        {
            let moving = has_motion(object);
            any_moving_direct |= moving;
            targets.push(Target {
                name: object.name.as_str().to_owned(),
                baked_scene,
                baked_near,
                baked_want,
                object_idx: Some((idx, moving)),
                copy_groups: Vec::new(),
            });
        }
    }

    // Collect model meshes instantiated through Build::Copies (only if the .glb carries extras.camera!).
    // Precompute only a cheap outer AABB per copy group; individual copies are inspected only when the
    // group's nearest point asks for finer cells than baked.
    for (model_name, bodies) in &scene.models {
        for body in bodies {
            let Build::Mesh { file, .. } = &body.build else { continue };
            let Some((baked_scene, baked_near, baked_want)) = load_cam(file) else { continue };
            let mut copy_groups = Vec::new();
            let body_reach = {
                let b_len = rendom_core::math::dot(body.at, body.at).sqrt();
                let h_len = 0.5 * rendom_core::math::dot(body.size, body.size).sqrt();
                b_len + h_len
            };
            for copies_obj in &scene.objects {
                let Build::Copies { of, table, .. } = &copies_obj.build else { continue };
                let variants: Vec<u32> = of
                    .iter()
                    .enumerate()
                    .filter(|(_, m)| *m == model_name)
                    .map(|(i, _)| i as u32)
                    .collect();
                if variants.is_empty() {
                    continue;
                }
                let Some(places) = table.vec3s("rest_place") else { continue };
                let var_col = table.u32s("variant");
                let scale_col = table.f32s("scale");
                let (mut raw_lo, mut raw_hi, mut max_sc, mut count) = ([f32::MAX; 3], [f32::MIN; 3], 0.0f32, 0usize);
                for (row, &p) in places.iter().enumerate() {
                    let var = var_col.and_then(|c| c.get(row).copied()).unwrap_or(0);
                    if !variants.contains(&var) {
                        continue;
                    }
                    count += 1;
                    let sc = scale_col.and_then(|c| c.get(row).copied()).unwrap_or(1.0).abs();
                    max_sc = max_sc.max(sc);
                    for i in 0..3 {
                        raw_lo[i] = raw_lo[i].min(p[i]);
                        raw_hi[i] = raw_hi[i].max(p[i]);
                    }
                }
                if count == 0 {
                    continue;
                }
                let pad = max_sc * body_reach;
                let local_mid = scale(add(raw_lo, raw_hi), 0.5);
                let local_size = std::array::from_fn(|i| (raw_hi[i] - raw_lo[i]) + 2.0 * pad);
                let obj_turn = copies_obj.turn();
                let world_mid = add(copies_obj.at, rendom_core::math::rotate(obj_turn, local_mid));
                let outer_box = aabb_of(&WorldBox { middle: world_mid, turn: obj_turn, size: local_size });
                copy_groups.push(CopyGroup { outer_box, copies_obj, body, variants });
            }
            if !copy_groups.is_empty() {
                targets.push(Target {
                    name: body.name.as_str().to_owned(),
                    baked_scene,
                    baked_near,
                    baked_want,
                    object_idx: None,
                    copy_groups,
                });
            }
        }
    }

    // Normal case (no mesh has extras.camera): return at once with zero state/view/copy work.
    if targets.is_empty() {
        return (Vec::new(), stats);
    }

    let (sampled, _, state_calls) = sample_scene_views(scene, strikes, any_moving_direct);
    stats.state_calls = state_calls;
    if sampled.is_empty() {
        return (Vec::new(), stats);
    }
    let unique_views = dedup_views(sampled.iter().map(|(_, v, _)| *v));
    stats.unique_views = unique_views.len();

    let present = shown(scene_path);
    let mut warnings = Vec::new();

    for target in targets {
        let mut best_want = f32::MAX;
        let mut best_near = f32::MAX;
        let limit_want = target.baked_want.map(|bw| (0.5 * bw) as f32);
        let limit_near = (0.5 * target.baked_near) as f32;

        match target.object_idx {
            Some((idx, true)) => {
                for (_, view, st) in &sampled {
                    let wb = st
                        .as_ref()
                        .and_then(|s| s.objects.get(idx))
                        .and_then(|o| o.space().ok())
                        .unwrap_or_else(|| {
                            let o = &scene.objects[idx];
                            WorldBox { middle: o.at, turn: o.turn(), size: o.size }
                        });
                    let [low, high] = aabb_of(&wb);
                    let w = view.want(low, high, 1e-6, 1e6);
                    if w < best_want {
                        best_want = w;
                        best_near = view.nearest_distance(low, high);
                    }
                }
            }
            Some((idx, false)) => {
                let o = &scene.objects[idx];
                let [low, high] = aabb_of(&WorldBox { middle: o.at, turn: o.turn(), size: o.size });
                for view in &unique_views {
                    let w = view.want(low, high, 1e-6, 1e6);
                    if w < best_want {
                        best_want = w;
                        best_near = view.nearest_distance(low, high);
                    }
                }
            }
            None => {
                for group in &target.copy_groups {
                    // Check the whole group's outer box first; inspect individual copies only for views
                    // where the group's nearest point actually asks for finer cells than baked.
                    let hot_views: Vec<&View> = unique_views
                        .iter()
                        .filter(|view| {
                            stats.group_checks += 1;
                            let gw = view.want(group.outer_box[0], group.outer_box[1], 1e-6, 1e6);
                            let gn = view.nearest_distance(group.outer_box[0], group.outer_box[1]);
                            match limit_want {
                                Some(lw) => gw < lw,
                                None => gn < limit_near,
                            }
                        })
                        .collect();
                    if hot_views.is_empty() {
                        continue;
                    }
                    let Build::Copies { table, .. } = &group.copies_obj.build else { continue };
                    let Some(places) = table.vec3s("rest_place") else { continue };
                    let turns = table.turns("rest_turn");
                    let var_col = table.u32s("variant");
                    let scale_col = table.f32s("scale");
                    let obj_turn = group.copies_obj.turn();
                    for (row, &rest_place) in places.iter().enumerate() {
                        let var = var_col.and_then(|c| c.get(row).copied()).unwrap_or(0);
                        if !group.variants.contains(&var) {
                            continue;
                        }
                        let rest_turn = turns.and_then(|c| c.get(row).copied()).unwrap_or([0.0, 0.0, 0.0, 1.0]);
                        let sc = scale_col.and_then(|c| c.get(row).copied()).unwrap_or(1.0);
                        let copy_pos = add(group.copies_obj.at, rendom_core::math::rotate(obj_turn, rest_place));
                        let copy_turn = rendom_core::math::turn_after(obj_turn, rest_turn);
                        let body_mid = add(copy_pos, rendom_core::math::rotate(copy_turn, scale(group.body.at, sc)));
                        let body_turn = rendom_core::math::turn_after(copy_turn, group.body.turn());
                        let [low, high] = aabb_of(&WorldBox { middle: body_mid, turn: body_turn, size: scale(group.body.size, sc) });
                        for view in &hot_views {
                            stats.copy_checks += 1;
                            let w = view.want(low, high, 1e-6, 1e6);
                            if w < best_want {
                                best_want = w;
                                best_near = view.nearest_distance(low, high);
                            }
                        }
                    }
                }
            }
        }
        let too_coarse = match limit_want {
            Some(lw) => best_want < lw,
            None => best_near < limit_near,
        };
        if too_coarse {
            warnings.push(Error::new(
                Failure::Refused,
                "mesh.camera",
                format!(
                    "\"{}\" was baked for another camera ({}, nearest {:.2} m, now {:.2} m; cell {:.1} mm needed)",
                    target.name,
                    target.baked_scene,
                    target.baked_near,
                    best_near,
                    f64::from(best_want) * 1e3,
                ),
                format!("rendom bake form {} --for {present} --again", target.name),
            ));
        }
    }
    (warnings, stats)
}

/// What an earlier bake wrote about itself (cached by path + mtime + file length across redraws).
pub(crate) fn extras_of(path: &Path) -> Option<Value> {
    use std::collections::HashMap;
    use std::io::Read;
    use std::sync::{Mutex, OnceLock};
    use std::time::SystemTime;

    type Stamp = (SystemTime, u64);
    static EXTRAS_CACHE: OnceLock<Mutex<HashMap<PathBuf, (Stamp, Option<Value>)>>> = OnceLock::new();

    let stamp = std::fs::metadata(path)
        .ok()
        .and_then(|m| Some((m.modified().ok()?, m.len())));
    let key = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    if let Some(now_stamp) = stamp {
        let cache = EXTRAS_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((saved, val)) = guard.get(&key)
            && *saved == now_stamp
        {
            return val.clone();
        }
    }
    let parsed = (|| -> Option<Value> {
        let mut file = std::fs::File::open(path).ok()?;
        let mut head = [0; 20];
        file.read_exact(&mut head).ok()?;
        let long = u32::from_le_bytes(head[12..16].try_into().ok()?) as usize;
        if &head[..4] != b"glTF" || long > 64 << 20 {
            return None;
        }
        let mut text = vec![0; long];
        file.read_exact(&mut text).ok()?;
        let text: Value = serde_json::from_slice(&text).ok()?;
        text.pointer("/asset/extras/rendom").cloned()
    })();
    if let Some(now_stamp) = stamp {
        let cache = EXTRAS_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() >= 256 {
            guard.clear();
        }
        guard.insert(key, (now_stamp, parsed.clone()));
    }
    parsed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_glb(with_camera: Option<Value>) -> Vec<u8> {
        let mut extras = Extras::new();
        if let Some(cam) = with_camera {
            extras.insert("camera".into(), cam);
        }
        let mut mesh = Mesh::default();
        mesh.places = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        mesh.normals = vec![[0.0, 0.0, 1.0]; 3];
        mesh.corners = vec![[0, 1, 2]];
        write_glb("m", &[mesh], &extras)
    }

    #[test]
    fn camera_bake_warnings_call_counts_for_ten_thousand_copies() {
        let dir = tempfile::tempdir().unwrap();
        let plain_bytes = tiny_glb(None);
        let plain_digest = Digest::of(&plain_bytes).to_string();
        std::fs::write(dir.path().join("plain.glb"), &plain_bytes).unwrap();

        let baked_bytes = tiny_glb(Some(json!({
            "scene": "old.json", "height": 1080, "nearest_m": 20.0, "want_cell": 0.008, "cell_min": 0.004, "cell_max": 2.048
        })));
        let baked_digest = Digest::of(&baked_bytes).to_string();
        std::fs::write(dir.path().join("baked.glb"), &baked_bytes).unwrap();

        // Build 10,000 copies placed around y = 30..40 m
        let ids: Vec<u32> = (1..=10_000).collect();
        let places: Vec<[f32; 3]> = (0..10_000)
            .map(|i| [(i % 100) as f32 * 0.2 - 10.0, 30.0 + (i / 100) as f32 * 0.1, 0.0])
            .collect();
        let make_scene = |file: &str, digest: &str, moving_cam: bool, copy_y: f32| {
            let shots: Vec<Value> = (0..5)
                .map(|s| {
                    let from = s * 2;
                    let to = from + 2;
                    let cam = if moving_cam {
                        json!([
                            {"at": from, "pos": [0.0, s as f32 * 0.5, 1.0], "target": [0.0, 30.0, 1.0], "vfov": 45},
                            {"at": to,   "pos": [0.5, s as f32 * 0.5 + 0.5, 1.0], "target": [0.0, 30.0, 1.0], "vfov": 45}
                        ])
                    } else {
                        json!([{"at": from, "pos": [0.0, 0.0, 1.0], "target": [0.0, 30.0, 1.0], "vfov": 45}])
                    };
                    json!({"name": format!("s{s}"), "from": from, "to": to, "camera": cam})
                })
                .collect();
            let v = json!({
                "schema": "rendom.scene/1", "name": "perf", "frame": [1920, 1080], "seed": 1,
                "looks": {"plain": {"kind": "material.plain"}},
                "models": {"m": [{"name": "m", "class": "free", "size": [1, 1, 1], "size_reason": "t",
                    "at": [0, 0, 0], "look": "plain", "build": {"kind": "mesh", "file": file, "digest": digest}}]},
                "objects": [{"name": "field", "class": "free", "size": [20, 20, 2], "size_reason": "t",
                    "at": [0.0, copy_y, 1.0], "look": "plain",
                    "build": {"kind": "copies", "of": ["m"], "table": {"id": {"u32": ids}, "rest_place": {"vec3": places}}}}],
                "shots": shots,
            });
            Scene::read("scene.json", &v.to_string()).unwrap()
        };
        let strikes = Strikes::default();
        let scene_path = dir.path().join("scene.json");

        // (a) No extras.camera on any mesh -> returns at once with zero state/view/copy work
        let s_plain = make_scene("plain.glb", &plain_digest, true, 0.0);
        let (w_plain, st_plain) = camera_bake_warnings_with_stats(&s_plain, &strikes, dir.path(), &scene_path);
        assert!(w_plain.is_empty());
        assert_eq!(st_plain, CameraCheckStats { state_calls: 0, unique_views: 0, group_checks: 0, copy_checks: 0 });

        // (b) 10,000 copies + still camera across 5 shots -> ONE deduplicated view, ZERO state_at, ZERO per-copy checks
        let s_still = make_scene("baked.glb", &baked_digest, false, 0.0);
        let (w_still, st_still) = camera_bake_warnings_with_stats(&s_still, &strikes, dir.path(), &scene_path);
        assert!(w_still.is_empty());
        assert_eq!(st_still.state_calls, 0);
        assert_eq!(st_still.unique_views, 1);
        assert_eq!(st_still.group_checks, 1);
        assert_eq!(st_still.copy_checks, 0);

        // (c) 10,000 copies + moving camera across 5 shots (copies at y=30..40 m, baked for 20 m):
        //     one state_at per tick (not two), group box rejects all 10,000 copies -> copy_checks == 0
        let s_move = make_scene("baked.glb", &baked_digest, true, 0.0);
        let t0 = Instant::now();
        let (w_move, st_move) = camera_bake_warnings_with_stats(&s_move, &strikes, dir.path(), &scene_path);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!("10k copies moving 5 shots (far): {st_move:?} in {ms:.2} ms");
        assert!(w_move.is_empty());
        assert!(st_move.state_calls <= 55, "expected <=1 state_at per tick: {st_move:?}");
        assert_eq!(st_move.group_checks, st_move.unique_views);
        assert_eq!(st_move.copy_checks, 0, "outer group box must reject all 10k copies");

        // (d) 10,000 copies moved close (y = 5..15 m, closer than half of 20 m) -> group triggers single-copy check & warns
        let s_close = make_scene("baked.glb", &baked_digest, false, -25.0);
        let (w_close, st_close) = camera_bake_warnings_with_stats(&s_close, &strikes, dir.path(), &scene_path);
        assert_eq!(w_close.len(), 1);
        assert_eq!(w_close[0].code, "mesh.camera");
        assert!(st_close.copy_checks == 10_000, "expected 10k copy checks for 1 hot view, got {st_close:?}");
    }
}
