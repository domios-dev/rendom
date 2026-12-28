use super::{
    Answer, aabb_of, alone, dedup_views, digest_of, files_now, refused, sample_scene_views, seed_of, shape_source,
    write,
};
use crate::commands::draw::{film_time, open_gpu, resolve_frame};
use crate::commands::probe::{SCENE, TIME};
use crate::commands::words::{Words, quoted};
use crate::commands::{log, shown};
use crate::load;
use crate::table::{Action, Arg, Command, Example};
use rendom_core::math::{Vec3, dot, scale, sub};
use rendom_core::{Digest, Envelope, Error, FilmTime, Name, Tick};
use rendom_form::{Baked, Extras, GlbWriter, Mesh, Options, Said, View, bake_with};
use rendom_render::field::{Field, Moment};
use rendom_render::{Film, Quality, Renderer};
use rendom_scene::{Build, Object, Scene, state_at};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub(super) const COMMAND: Command = Command {
    path: &["bake", "scene"],
    topic: "shapes",
    summary: "Bake solid distance forms to models in a new scene.",
    usage: "rendom bake scene [--for-size WIDTHxHEIGHT] [--cell M] [--detail NAME=M] [--still NAMES] [--leave NAME=REASON] [--measure FRAME] [--scene FILE] [--time FILE]",
    args: &[
        Arg {
            name: "--for-size",
            value: "WIDTHxHEIGHT",
            required: false,
            unit: "pixels",
            default: "the scene's frame",
            about: "Size the bake and the new scene for this picture.",
        },
        Arg {
            name: "--cell",
            value: "M",
            required: false,
            unit: "metres",
            default: "0.004",
            about: "Smallest camera-adaptive cell. The measured loss is included in the answer.",
        },
        Arg {
            name: "--detail",
            value: "NAME=M",
            required: false,
            unit: "comma-separated minima in metres",
            default: "the scene minimum",
            about: "Set a different cell minimum on a particular form, such as a lantern frame or a distant stair.",
        },
        Arg {
            name: "--still",
            value: "NAMES",
            required: false,
            unit: "comma-separated names",
            default: "named shapes with constant shape values",
            about: "Bake these film.distance parts at the first shot frame. Use when their geometry and pattern stay fixed in world space.",
        },
        Arg {
            name: "--leave",
            value: "NAME=REASON",
            required: false,
            unit: "semicolon-separated entries",
            default: "none",
            about: "Keep things such as smoke or water as distance fields, and report why.",
        },
        Arg {
            name: "--measure",
            value: "FRAME",
            required: false,
            unit: "frame or seconds",
            default: "off",
            about: "Alternate source and baked Look and Fast on the current GPU. Report GPU and wall times.",
        },
        SCENE,
        TIME,
    ],
    example: Example {
        command: "rendom bake scene --for-size 3840x2160",
        needs_gpu: false,
        expect: "A new scene beside the source, with mesh sizes, geometric error and remaining distance forms.",
    },
    errors: &[],
    next: "Open the new scene with rendom frame or rendom play.",
    needs_gpu: true,
    run: Action::Json(run),
};

fn run(rest: &[String]) -> Envelope {
    match Words::read(&COMMAND, rest) {
        Ok(words) => words.envelope(COMMAND.name(), answer(&words)),
        Err(error) => Envelope {
            command: COMMAND.name(),
            result: Err(error),
        },
    }
}

type Space = [Vec3; 2];
const WAY: u32 = 5;

fn output_paths(source: &Path) -> Result<(PathBuf, String), Error> {
    let name = source.file_name().and_then(|name| name.to_str()).ok_or_else(|| {
        refused(
            "form.scene_path",
            format!("{} has no UTF-8 file name", shown(source)),
            "give the source scene with --scene FILE",
        )
    })?;
    let stem = name
        .strip_suffix(".scene.json")
        .or_else(|| name.strip_suffix(".json"))
        .unwrap_or(name);
    Ok((
        source.with_file_name(format!("{stem}.baked.scene.json")),
        format!("{stem}.baked"),
    ))
}

fn picture_size(words: &Words, original: [u32; 2]) -> Result<[u32; 2], Error> {
    let Some(text) = words.get("--for-size") else {
        return Ok(original);
    };
    let size = text
        .split_once('x')
        .and_then(|(w, h)| Some([w.parse().ok()?, h.parse().ok()?]));
    size.filter(|[w, h]| *w > 0 && *h > 0)
        .ok_or_else(|| words.wrong("--for-size needs positive WIDTHxHEIGHT in pixels"))
}

fn film_ticks(scene: &Scene, time: &FilmTime) -> Result<Vec<Tick>, Error> {
    let mut frames = BTreeSet::new();
    for shot in &scene.shots {
        let start = shot.from.resolve(&time.strikes)?.max(Tick(0));
        let end = shot.to.resolve(&time.strikes)?.min(time.end);
        frames.extend(time.rate.tick_to_frame(start)..time.rate.tick_to_frame(end));
    }
    if frames.is_empty() {
        return Err(refused(
            "form.no_frames",
            "the scene has no whole film frames in its shots".into(),
            "give the scene a shot within its film time",
        ));
    }
    Ok(frames.into_iter().map(|frame| time.rate.frame_to_tick(frame)).collect())
}

fn view_stamp(views: &[View]) -> Vec<Value> {
    views
        .iter()
        .map(|v| {
            json!([
                v.pos,
                v.forward,
                v.right,
                v.up,
                v.shift,
                v.tan_half_x,
                v.tan_half_y,
                v.pixel_at_one
            ])
        })
        .collect()
}

fn options(space: Space, views: Vec<View>, cell_min: f32) -> Options {
    let [low, high] = space;
    let max_cell = 2.048f32.max(cell_min);
    let cell = rendom_form::want_of(&views, low, high, cell_min, max_cell);
    Options {
        cell,
        fine: cell,
        max_cell,
        views,
        probes: 10_000,
        ..Options::new(cell)
    }
}

fn stamp(input: &Value, files: &[(String, Digest)]) -> Value {
    json!(Digest::of(json!([WAY, input, files]).to_string().as_bytes()))
}

struct Part<'a> {
    object: &'a Object,
    path: PathBuf,
    origin: Vec3,
    space: Space,
    options: Options,
    first_only: bool,
    auto_cell: bool,
    coarsened: bool,
    input: Value,
    measurements: Vec<Value>,
    ticks: Vec<Tick>,
    writer: Option<GlbWriter<File>>,
    last: Option<Digest>,
    triangles: Vec<usize>,
    seconds: f64,
}

impl Part<'_> {
    fn cached(&self, folder: &Path) -> Result<Option<Value>, Error> {
        let Some(old) = std::fs::read(&self.path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        else {
            return Ok(None);
        };
        let files = old["files"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|file| file.as_str().map(str::to_owned));
        if old["stamp"] != stamp(&self.input, &files_now(folder, files)) {
            return Ok(None);
        }
        let mut data = old["result"].clone();
        let Some((file, digest)) = data["build"]["file"].as_str().zip(data["build"]["digest"].as_str()) else {
            return Ok(None);
        };
        let on_disk = folder.join(file);
        if digest_of(&on_disk).as_deref().ok() != Some(digest) {
            return Ok(None);
        }
        data["up_to_date"] = json!(true);
        data["seconds"] = json!(0);
        Ok(Some(data))
    }

    fn keep(&mut self, tick: Tick, mut baked: Baked) -> Result<(), Error> {
        let [low, high] = baked.mesh.space();
        let distance = |v: &&View| v.nearest_distance(low, high);
        let nearest = self
            .options
            .views
            .iter()
            .filter(|v| v.in_frustum(low, high))
            .min_by(|a, b| distance(a).total_cmp(&distance(b)))
            .or_else(|| {
                self.options
                    .views
                    .iter()
                    .min_by(|a, b| distance(a).total_cmp(&distance(b)))
            });
        let pixel = nearest.and_then(|v| {
            let closest = std::array::from_fn(|i| if v.forward[i] < 0.0 { high[i] } else { low[i] });
            let depth = dot(sub(closest, v.pos), v.forward);
            (depth > 0.0).then_some(depth * v.pixel_at_one)
        });
        let error = baked.error.largest.max(baked.error.missed);
        self.measurements.push(json!({
            "tick": tick,
            "triangles": baked.mesh.corners.len(),
            "largest_error_px": pixel.map(|p| error / p),
            "largest_error_mm": 1e3 * error,
            "missed_mm": 1e3 * baked.error.missed,
            "lost_fraction": baked.error.lost,
            "asked": baked.asked,
        }));
        baked.mesh.places.iter_mut().for_each(|p| *p = sub(*p, self.origin));
        self.push(tick, &baked.mesh)
    }

    fn keep_empty(&mut self, tick: Tick) -> Result<(), Error> {
        self.measurements
            .push(json!({"tick": tick, "triangles": 0, "reason": "no surface sampled in the field box"}));
        self.push(tick, &Mesh::default())
    }

    fn spool_error(&self, error: std::io::Error) -> Error {
        refused(
            "form.mesh_write",
            format!("{}: {error}", self.object.name),
            "check disk space or bake a shorter shot",
        )
    }

    fn push(&mut self, tick: Tick, mesh: &Mesh) -> Result<(), Error> {
        let digest = mesh.stored_digest();
        if self.last == Some(digest) {
            return Ok(());
        }
        if self.writer.is_none() {
            let folder = self.path.parent().expect("a mesh asset folder");
            std::fs::create_dir_all(folder).map_err(|e| self.spool_error(e))?;
            let spool = tempfile::tempfile_in(folder).map_err(|e| self.spool_error(e))?;
            self.writer = Some(GlbWriter::new(spool));
        }
        self.writer
            .as_mut()
            .expect("a mesh writer")
            .push(mesh)
            .map_err(|e| self.spool_error(e))?;
        self.ticks.push(tick);
        self.triangles.push(mesh.corners.len());
        self.last = Some(digest);
        Ok(())
    }

    fn finish(mut self, folder: &Path, files: &[(String, Digest)]) -> Result<Value, Error> {
        let [low, high] = self.space.map(|p| sub(p, self.origin));
        let present = || self.measurements.iter().filter(|m| m["triangles"] != 0);
        let largest_error_px = present().all(|m| m["largest_error_px"].is_number()).then(|| {
            present()
                .filter_map(|m| m["largest_error_px"].as_f64())
                .fold(0.0, f64::max)
        });
        let lost = present()
            .filter_map(|m| m["lost_fraction"].as_f64())
            .fold(0.0, f64::max);
        let count = if self.triangles.len() == 1 {
            json!(self.triangles[0])
        } else {
            json!(self.triangles)
        };
        let mut extra = Extras::from_iter([("box".into(), json!([low, high]))]);
        if self.ticks.len() > 1 {
            extra.insert("ticks".into(), json!(self.ticks));
        }
        let start = Instant::now();
        let asset_folder = self.path.parent().expect("a mesh asset folder");
        let mut output = tempfile::NamedTempFile::new_in(asset_folder).map_err(|e| self.spool_error(e))?;
        let bytes = self
            .writer
            .take()
            .expect("at least one sampled moment")
            .finish("surface", &extra, output.as_file_mut())
            .map_err(|e| self.spool_error(e))?;
        let digest = digest_of(output.path())?;
        let file = asset_folder.join(format!("{digest}.glb"));
        if digest_of(&file).as_deref().ok() != Some(digest.as_str()) {
            output.persist(&file).map_err(|e| self.spool_error(e.error))?;
        }
        let rel = file.strip_prefix(folder).unwrap_or(&file);
        let mut build = json!({"kind": "mesh", "file": shown(rel), "digest": digest});
        if self.ticks.len() > 1 {
            build["ticks"] = json!(self.ticks);
        }
        let mut result = json!({
            "name": self.object.name,
            "triangles": count,
            "largest_error_px": largest_error_px,
            "lost_fraction": lost,
            "samples": self.measurements,
            "mesh_moments": self.ticks.len(),
            "cell_min_m": self.options.cell,
            "coarsened_to_fit": self.coarsened,
            "size": sub(high, low),
            "build": build,
            "bytes": bytes,
            "seconds": self.seconds + start.elapsed().as_secs_f64(),
            "up_to_date": false,
        });
        if self.ticks.len() > 1 && self.ticks.len() == self.measurements.len() {
            result["note"] = json!(format!(
                "This form changes at every sampled frame and uses {bytes} bytes. Bones would be smaller for a rigged form."
            ));
        }
        let manifest = json!({
            "stamp": stamp(&self.input, files),
            "files": files.iter().map(|(name, _)| name).collect::<Vec<_>>(),
            "result": result,
        });
        write(&self.path, &serde_json::to_vec(&manifest).expect("a JSON value"))?;
        Ok(result)
    }
}

/// One compiled film field and a shared set of spatial probes for the parts at this frame.
struct FieldFrame<'a> {
    field: &'a mut Field,
    moment: Moment,
    points: HashMap<[u32; 3], (f32, u32)>,
    asked: usize,
}

impl FieldFrame<'_> {
    fn ask(&mut self, places: &[Vec3], id: u32) -> Result<Vec<Said>, Error> {
        // Bound memory independently of the size and number of the contours.
        const KEEP: usize = 1 << 20;
        let mut missing = Vec::new();
        let samples: Vec<_> = places
            .iter()
            .map(|p| {
                self.points.get(&p.map(f32::to_bits)).copied().ok_or_else(|| {
                    missing.push(*p);
                    missing.len() - 1
                })
            })
            .collect();
        self.asked += missing.len();
        let answers = if missing.is_empty() {
            Vec::new()
        } else {
            self.field.ask_at(&[(&self.moment, &missing)], |d, o| (d, o))?.remove(0)
        };
        for (&p, &answer) in missing
            .iter()
            .zip(&answers)
            .take(KEEP.saturating_sub(self.points.len()))
        {
            self.points.insert(p.map(f32::to_bits), answer);
        }
        Ok(samples
            .into_iter()
            .map(|sample| {
                let (distance, object) = sample.unwrap_or_else(|i| answers[i]);
                Said {
                    distance,
                    ours: object == id,
                }
            })
            .collect())
    }

    fn bake(&mut self, part: &Part<'_>) -> Result<Baked, Error> {
        use std::cell::RefCell;
        let shared = RefCell::new(self);
        let id = part.object.id().0;
        let mut ask = |p: &[Vec3]| shared.borrow_mut().ask(p, id);
        let mut pattern = |p: &[Vec3]| {
            let mut frame = shared.borrow_mut();
            let FieldFrame { field, moment, .. } = &mut **frame;
            field.pattern_at(moment, p)
        };
        bake_with(
            &mut ask,
            None,
            Some(&mut pattern),
            part.space,
            &part.options,
            &mut |_| {},
        )
    }
}

fn leave(left: &mut Vec<Value>, name: &Name, reason: &str) {
    left.push(json!({"name": name, "reason": reason}));
}

fn empty(e: &Error) -> bool {
    e.code == "form.nothing"
}

fn answer(words: &Words) -> Answer {
    let [] = words.exactly("no positional words")?;
    let source = words.scene();
    let (output, asset_folder) = output_paths(&source)?;
    let folder = source
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let loaded = load::scene(&source, || words.strikes())?;
    let scene = &loaded.scene;
    if scene.film.distance.is_some() {
        let dependent: Vec<_> = scene
            .looks
            .iter()
            .filter_map(|(name, look)| {
                let file = look.surface.as_ref()?;
                rendom_render::names::surface_reads_distance(&folder.join(file), folder)
                    .then(|| format!("{name} ({file})"))
            })
            .collect();
        if !dependent.is_empty() {
            return Err(refused(
                "form.surface_needs_distance",
                format!(
                    "these surface shaders refer to the shared distance field: {}",
                    dependent.join(", ")
                ),
                "use surfaces that can shade the baked meshes before baking the scene",
            ));
        }
    }
    let time = film_time(&source, words.get("--time").map(Path::new), words.usage, scene)?;
    if let Some(error) = Error::all(scene.check_time(&time)) {
        return Err(error);
    }
    let frame = picture_size(words, scene.frame)?;
    let cell_min = words.number::<f32>("--cell")?.unwrap_or(0.004);
    if !cell_min.is_finite() || cell_min <= 0.0 {
        return Err(words.wrong("--cell needs a positive finite length"));
    }
    let mut details = BTreeMap::new();
    for entry in words.get("--detail").into_iter().flat_map(|text| text.split(',')) {
        let pair = entry
            .split_once('=')
            .and_then(|(name, cell)| Some((name.trim(), cell.trim().parse::<f32>().ok()?)));
        let (name, cell) = pair
            .filter(|(name, cell)| !name.is_empty() && cell.is_finite() && *cell > 0.0)
            .ok_or_else(|| words.wrong("--detail needs NAME=M entries with positive finite lengths"))?;
        if details.insert(name, cell).is_some() {
            return Err(words.wrong(format!("{name} is given twice in --detail")));
        }
    }
    let mut sized = scene.clone();
    sized.frame = frame;
    let mut still: BTreeSet<&str> = words
        .get("--still")
        .into_iter()
        .flat_map(|text| text.split(','))
        .map(str::trim)
        .collect();
    let mut left = Vec::new();
    let mut leave_by_name = BTreeMap::new();
    for entry in words.get("--leave").into_iter().flat_map(|text| text.split(';')) {
        let (name, reason) = entry
            .split_once('=')
            .filter(|(name, reason)| !name.trim().is_empty() && !reason.trim().is_empty())
            .ok_or_else(|| words.wrong("--leave takes NAME=REASON entries"))?;
        if leave_by_name.insert(name.trim(), reason.trim()).is_some() {
            return Err(words.wrong(format!("{name} is given twice in --leave")));
        }
    }

    let mut baked = BTreeMap::new();
    let mut local = Vec::new();
    let mut shared = Vec::new();
    let mut omitted_shared = 0;
    let mut asked = 0;
    let field_count = scene.objects.iter().filter(|o| o.is_film_field()).count();
    let field_inputs = (field_count > 0).then(|| {
        json!([
            scene.film.distance,
            scene.tracks,
            scene.looks,
            scene.seed,
            scene.objects.iter().map(|o| &o.name).collect::<Vec<_>>(),
            time.rate,
            time.strikes
        ])
    });
    if scene.objects.iter().any(|o| matches!(o.build, Build::Field { .. })) {
        let ticks = film_ticks(scene, &time)?;
        let (views, _, _) = sample_scene_views(&sized, &time.strikes, true);
        let world_views = dedup_views(views.iter().map(|(_, view, _)| *view));
        if world_views.is_empty() {
            return Err(refused(
                "form.no_camera",
                "there is no camera to size the bake".into(),
                "add a camera to a shot",
            ));
        }
        rendom_form::hold_to_cores(8);
        for (index, object) in scene.objects.iter().enumerate() {
            let Build::Field { shape, .. } = &object.build else {
                continue;
            };
            let name = object.name.as_str();
            let first_only = still.remove(name);
            let absolute = shape.is_none();
            if first_only && !absolute {
                return Err(words.wrong(format!(
                    "{name} is a named shape, whose shape tracks determine when to bake it"
                )));
            }
            if let Some(reason) = leave_by_name.remove(name) {
                if first_only {
                    return Err(words.wrong(format!("{name} is in both --leave and --still")));
                }
                leave(&mut left, &object.name, reason);
                omitted_shared += usize::from(absolute);
                continue;
            }

            let (origin, space, eyes) = if absolute {
                (
                    object.at,
                    aabb_of(&rendom_layout::object_world_box(object)),
                    world_views.clone(),
                )
            } else {
                let half = scale(object.size, 0.5);
                let eyes = dedup_views(views.iter().map(|(_, view, state)| {
                    let posed = state
                        .as_ref()
                        .and_then(|s| s.objects.get(index))
                        .and_then(|o| o.space().ok());
                    let (at, turn) = posed.map_or((object.at, object.turn()), |b| (b.middle, b.turn));
                    view.in_local(at, turn)
                }));
                ([0.0; 3], [scale(half, -1.0), half], eyes)
            };
            let detail = details.remove(name);
            let options = options(space, eyes, detail.unwrap_or(cell_min));
            let path = folder.join("meshes").join(&asset_folder).join(format!("{name}.json"));
            let input = json!([
                object,
                frame,
                ticks,
                first_only,
                view_stamp(&options.views),
                absolute.then_some(&field_inputs),
                options.cell,
                options.max_cell
            ]);
            let part = Part {
                object,
                path,
                origin,
                space,
                options,
                first_only,
                auto_cell: detail.is_none() && !words.has("--cell"),
                coarsened: false,
                input,
                seconds: 0.0,
                measurements: Vec::new(),
                ticks: Vec::new(),
                writer: None,
                last: None,
                triangles: Vec::new(),
            };
            if absolute {
                if let Some(value) = part.cached(folder)? {
                    baked.insert(object.name.clone(), value);
                } else {
                    shared.push(part);
                }
            } else {
                local.push(part);
            }
        }
        if let Some(name) = still
            .first()
            .copied()
            .or_else(|| leave_by_name.first_key_value().map(|(name, _)| *name))
            .or_else(|| details.first_key_value().map(|(name, _)| *name))
        {
            return Err(words.wrong(format!("{name} is no field object")));
        }
        for part in local {
            let name = part.object.name.clone();
            match bake_local(part, scene, &time, &ticks, folder)? {
                Ok(data) => {
                    baked.insert(name, data);
                }
                Err(reason) => leave(&mut left, &name, &reason),
            }
        }
        if !shared.is_empty() {
            asked = bake_shared(
                &mut baked,
                shared,
                Film {
                    scene,
                    time: &time,
                    folder,
                },
                &ticks,
            )?;
        }
    }
    if let Some(name) = still
        .first()
        .copied()
        .or_else(|| leave_by_name.first_key_value().map(|(name, _)| *name))
        .or_else(|| details.first_key_value().map(|(name, _)| *name))
    {
        return Err(words.wrong(format!("{name} is no field object")));
    }
    for object in scene.model_objects().filter(|o| matches!(o.build, Build::Field { .. })) {
        omitted_shared += usize::from(object.is_film_field());
        leave(
            &mut left,
            &object.name,
            "distance shapes nested in copy models need camera views for their instances",
        );
    }

    let text = std::fs::read_to_string(&source).map_err(|e| {
        refused(
            "form.scene_json",
            format!("{}: {e}", shown(&source)),
            "give a readable JSON scene",
        )
    })?;
    let original: Value = serde_json::from_str(text.trim_start_matches('\u{feff}')).map_err(|e| {
        refused(
            "form.scene_json",
            format!("{}: {e}", shown(&source)),
            "give a JSON scene",
        )
    })?;
    let mut next = if rendom_parts::is_written(&original) || load::has_presets(&original) {
        json!(scene)
    } else {
        original
    };
    next["frame"] = json!(frame);
    if omitted_shared == 0 && let Some(film) = next.get_mut("film").and_then(Value::as_object_mut) {
        film.remove("distance");
    }
    for object in next["objects"].as_array_mut().into_iter().flatten() {
        let Some(name) = object["name"].as_str().and_then(|name| Name::new(name).ok()) else {
            continue;
        };
        let Some(data) = baked.get(&name) else {
            continue;
        };
        let mut build = data["build"].clone();
        for key in ["extra", "operators"] {
            if let Some(value) = object["build"].get(key) {
                build[key] = value.clone();
            }
        }
        if scene.object(name.as_str()).is_some_and(Object::is_film_field) {
            object["yaw"] = json!(0.0);
            object["size"] = data["size"].clone();
        }
        object["build"] = build;
    }
    let loaded_baked = load::scene_from_value(&next, &output, || Ok(time.strikes.clone()))?;
    if let Some(error) = Error::all(loaded_baked.scene.check_time(&time)) {
        return Err(error);
    }
    write(&output, &serde_json::to_vec_pretty(&next).expect("a JSON value"))?;
    let measured = words
        .get("--measure")
        .map(|at| {
            let frame_number = resolve_frame(at, &time)?;
            measure(
                Film {
                    scene: &sized,
                    time: &time,
                    folder,
                },
                Film {
                    scene: &loaded_baked.scene,
                    time: &time,
                    folder,
                },
                frame_number,
            )
        })
        .transpose()?;
    let answer = json!({
        "scene": shown(&output), "frame": frame, "forms": baked.into_values().collect::<Vec<_>>(),
        "left_live": left, "shared_field_points_sampled": asked, "timing": measured,
    });
    let first = scene
        .shots
        .first()
        .map_or(Ok(Tick(0)), |shot| shot.from.resolve(&time.strikes))?;
    let show = format!(
        "rendom frame --scene {} --at {}f",
        quoted(&shown(&output)),
        time.rate.tick_to_frame(first)
    );
    Ok((answer, vec![show]))
}

fn bake_local(
    mut part: Part<'_>,
    scene: &Scene,
    time: &FilmTime,
    ticks: &[Tick],
    folder: &Path,
) -> Result<Result<Value, String>, Error> {
    let object = part.object;
    let name = object.name.as_str();
    let Some((shape, default)) = scene.shape_of(object, &BTreeMap::new())? else {
        return Ok(Err("the named shape is missing".into()));
    };
    if !shape.layers.is_empty() {
        return Ok(Err(
            "the named shape uses data layers that the standalone baker cannot sample".into(),
        ));
    }
    let changes = shape.values.iter().any(|knob| {
        scene
            .tracks
            .keys()
            .any(|n| n.as_str() == format!("{name}.{}", knob.name))
    });
    let seed = seed_of(object)?;
    let settings = if changes {
        ticks
            .iter()
            .map(|tick| {
                let values = state_at(scene, &time.strikes, *tick)?.values;
                Ok(scene.shape_of(object, &values)?.expect("the shape was just read").1)
            })
            .collect::<Result<Vec<_>, Error>>()?
    } else {
        vec![default]
    };
    part.input = json!([part.input, seed, settings]);
    if let Some(cached) = part.cached(folder)? {
        return Ok(Ok(cached));
    }
    let gpu = shape.file.as_ref().map(|_| open_gpu()).transpose()?;
    let mut files = BTreeMap::new();
    let mut previous = None;
    for (&tick, values) in ticks.iter().zip(&settings) {
        if previous == Some(values) {
            continue;
        }
        previous = Some(values);
        let start = Instant::now();
        let baked = if let (Some(file), Some(gpu)) = (&shape.file, &gpu) {
            let source = alone(&shape_source(&shape, &folder.join(file), values, object.size, seed))?;
            let mut field = Field::of_file(gpu, Film { scene, time, folder }, &source.0, tick)?;
            let mut form = |places: &[Vec3]| {
                Ok(field
                    .ask(places)?
                    .into_iter()
                    .map(|(distance, _)| Said { distance, ours: true })
                    .collect())
            };
            let baked = bake_with(&mut form, None, None, part.space, &part.options, &mut |_| {});
            files.extend(
                rendom_sim::Distances::files(&field)
                    .into_iter()
                    .filter(|(name, _)| !name.contains("rendom_form_")),
            );
            baked
        } else {
            let mut form = |places: &[Vec3]| {
                Ok(rendom_form::in_parallel(places, |p| Said {
                    distance: shape.distance(*p, object.size, seed, values).unwrap_or(f32::MAX),
                    ours: true,
                }))
            };
            bake_with(&mut form, None, None, part.space, &part.options, &mut |_| {})
        };
        match baked {
            Ok(mesh) => part.keep(tick, mesh)?,
            Err(e) if empty(&e) => part.keep_empty(tick)?,
            Err(e) => return Err(e),
        }
        part.seconds += start.elapsed().as_secs_f64();
    }
    part.finish(folder, &files.into_iter().collect::<Vec<_>>()).map(Ok)
}

fn bake_shared(
    baked: &mut BTreeMap<Name, Value>,
    mut parts: Vec<Part<'_>>,
    film: Film<'_>,
    ticks: &[Tick],
) -> Result<usize, Error> {
    let gpu = open_gpu()?;
    let mut field = Field::new_with_pattern(&gpu, film, ticks[0])?;
    let mut asked = 0;
    for (index, &tick) in ticks.iter().enumerate() {
        let moment = field.moment_at(film, tick)?;
        let mut at = FieldFrame {
            field: &mut field,
            moment,
            points: HashMap::new(),
            asked: 0,
        };
        for part in &mut parts {
            if index > 0 && part.first_only {
                continue;
            }
            let start = Instant::now();
            let mut answer = at.bake(part);
            if index == 0 && part.auto_cell && answer.as_ref().is_err_and(|e| e.code == "form.too_fine") {
                // A broad declared box can touch the camera even when its visible form is far away.
                // Use the screen size at the middle for the recovery floor and report the resulting error.
                let [low, high] = part.space;
                let middle = scale(rendom_core::math::add(low, high), 0.5);
                let floor = part.options.cell;
                let centre = rendom_form::want_of(&part.options.views, middle, middle, floor, part.options.max_cell);
                let coarser = (2.0 * centre).max(2.0 * floor);
                part.options.cell = coarser;
                part.options.fine = coarser;
                part.options.keep = 0.1 * coarser;
                part.options.max_cell = part.options.max_cell.max(coarser);
                part.coarsened = true;
                log(
                    "bake",
                    format!(
                        "{} reached the cell limit. Sampling with a {coarser:.4} m minimum.",
                        part.object.name
                    ),
                );
                answer = at.bake(part);
            }
            match answer {
                Ok(mesh) => part.keep(tick, mesh)?,
                Err(e) if empty(&e) => part.keep_empty(tick)?,
                Err(mut e) => {
                    e.message = format!(
                        "{} at {}f: {}",
                        part.object.name,
                        film.time.rate.tick_to_frame(tick),
                        e.message
                    );
                    return Err(e);
                }
            }
            part.seconds += start.elapsed().as_secs_f64();
        }
        asked += at.asked;
        if index == 0 || index % 20 == 19 {
            log(
                "bake",
                format!("shared field: sampled frame {}", film.time.rate.tick_to_frame(tick)),
            );
        }
        if parts.iter().all(|p| p.first_only) {
            break;
        }
    }
    let files = rendom_sim::Distances::files(&field);
    for part in parts {
        baked.insert(part.object.name.clone(), part.finish(film.folder, &files)?);
    }
    Ok(asked)
}

fn measure(source: Film<'_>, baked: Film<'_>, frame: u32) -> Result<Value, Error> {
    let gpu = open_gpu()?;
    let mut out = BTreeMap::new();
    let mut field_limit = None;
    for name in ["look", "fast"] {
        let mut quality = Quality::named(name)?.for_frame(source.scene.frame);
        quality.samples = 4;
        let intervals = load::frame_tick_intervals(source.scene, source.time, [frame]);
        let mut old = rendom_render::with_moment_ticks(&intervals, || Renderer::new(&gpu, source, &quality))?;
        let mut new = rendom_render::with_moment_ticks(&intervals, || Renderer::new(&gpu, baked, &quality))?;
        let mut gpu_ms = [Vec::new(), Vec::new()];
        let mut wall_ms = [Vec::new(), Vec::new()];
        for pass in 0..22 {
            for (i, renderer) in [(0, &mut old), (1, &mut new)] {
                let start = Instant::now();
                let started = renderer.start(frame)?;
                let result = renderer.finish(started)?;
                if name == "look" && i == 0 && field_limit.is_none() {
                    field_limit = result.rays.field_limit.map(|hit| {
                        json!({
                            "warning": "Live shows a surface here where the field is outside (march step limit).",
                            "frame": frame, "tick": hit.tick, "place_m": hit.place,
                            "object": source.scene.objects.iter().find(|o| o.id().0 == hit.object).map(|o| &o.name),
                            "distance_m": hit.distance_m,
                        })
                    });
                }
                if pass >= 2 {
                    gpu_ms[i].push(f64::from(result.report.gpu_ms));
                    wall_ms[i].push(start.elapsed().as_secs_f64() * 1e3);
                }
            }
        }
        let stats = |times: &mut Vec<f64>| {
            times.sort_by(f64::total_cmp);
            json!({"median": (times[9]+times[10])*0.5, "p95": times[18]})
        };
        out.insert(
            name,
            json!({"before": {"gpu_ms":stats(&mut gpu_ms[0]),"wall_ms":stats(&mut wall_ms[0])},
            "after": {"gpu_ms":stats(&mut gpu_ms[1]),"wall_ms":stats(&mut wall_ms[1])}}),
        );
    }
    Ok(json!({"frame": frame, "samples": 4, "repeats": 20, "qualities": out, "field_step_limit": field_limit}))
}
