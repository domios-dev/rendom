use super::rigid::{self, CoarseMoment, DetectedMotion, apply_rigid_inv};
use super::{
    Answer, aabb_of, alone, dedup_views, digest_of, files_now, refused, sample_scene_views, seed_of, shape_source,
    write,
};
use crate::commands::draw::{film_time, open_gpu, resolve_frame};
use crate::commands::probe::{SCENE, TIME};
use crate::commands::words::{Words, quoted};
use crate::commands::{log, shown};
use crate::load;
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::math::{Turn, Vec3, dot, rotate_back, scale, sub};
use rendom_core::{Digest, Envelope, Error, Failure, FilmTime, Name, Strikes, TICKS_PER_SECOND, Tick};
use rendom_form::{Baked, Extras, GlbWriter, Mesh, Options, Said, View, bake_with, write_rigid_glb};
use rendom_render::field::{Field, Moment};
use rendom_render::{Film, Quality, Renderer};
use rendom_scene::{Build, Object, Scene, state_at};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::time::{Duration, Instant};

/// Programmatic configuration for baking all solid distance forms in a scene.
///
/// Exposed so callers such as `rendom scene faster` and the play-window background runner can
/// invoke scene baking directly without spawning a subprocess.
#[derive(Debug, Clone)]
pub struct SceneBakeOptions {
    pub source: PathBuf,
    pub output: Option<PathBuf>,
    pub asset_folder: Option<String>,
    pub time_path: Option<PathBuf>,
    pub for_size: Option<[u32; 2]>,
    pub cell: Option<f32>,
    pub details: BTreeMap<String, f32>,
    pub still: BTreeSet<String>,
    pub leave: BTreeMap<String, String>,
    pub measure: Option<String>,
    pub cores: Option<usize>,
}

impl SceneBakeOptions {
    pub fn for_scene(source: PathBuf) -> Self {
        Self {
            source,
            output: None,
            asset_folder: None,
            time_path: None,
            for_size: None,
            cell: None,
            details: BTreeMap::new(),
            still: BTreeSet::new(),
            leave: BTreeMap::new(),
            measure: None,
            cores: None,
        }
    }
}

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
        command: "rendom bake scene --for-size 640x360 --cell 0.08",
        needs_gpu: true,
        expect: "A new scene beside the source, with mesh sizes, geometric error and remaining distance forms.",
    },
    errors: &[
        ErrorDoc {
            code: "scene.missing",
            failure: Failure::NotFound,
            when: "Scene file not found.",
        },
        ErrorDoc {
            code: "form.too_fine",
            failure: Failure::Refused,
            when: "Cell size too small for memory.",
        },
    ],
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
const WAY: u32 = 6;
const CKPT_MAGIC: &[u8; 4] = b"RMOM";
const CKPT_VERSION: u32 = 1;
const GPU_PATIENCE: Duration = Duration::from_millis(3);

/// Worker threads for parallel moment baking (leave 4 cores free for the system and card).
pub(crate) fn worker_cores() -> usize {
    std::thread::available_parallelism()
        .map_or(4, usize::from)
        .saturating_sub(4)
        .max(1)
}

static ACTIVE_BAKE_JOBS: Mutex<Option<(PathBuf, BTreeSet<String>, u64)>> = Mutex::new(None);

struct BakeJobsGuard;

impl BakeJobsGuard {
    fn enter(scene_path: &Path) -> Self {
        let dir = rendom_jobs::scene_jobs_dir(scene_path);
        if let Ok(mut g) = ACTIVE_BAKE_JOBS.lock() {
            *g = Some((dir, BTreeSet::new(), rendom_jobs::now_unix_ms()));
        }
        Self
    }
}

impl Drop for BakeJobsGuard {
    fn drop(&mut self) {
        if let Ok(mut g) = ACTIVE_BAKE_JOBS.lock()
            && let Some((dir, ids, _)) = g.take()
        {
            for id in ids {
                rendom_jobs::remove_external_job_file(&dir, &id);
            }
        }
    }
}

/// Evaluates camera views for each film tick so moving forms can size each moment to the camera
/// that actually sees that frame (instead of the closest camera position anywhere in the whole film).
fn views_for_ticks(scene: &Scene, strikes: &Strikes, ticks: &[Tick]) -> Vec<Vec<View>> {
    let [w, h] = scene.frame;
    if w == 0 || h == 0 {
        return vec![Vec::new(); ticks.len()];
    }
    let aspect = w as f32 / h as f32;
    let light = Scene {
        objects: Vec::new(),
        groups: Vec::new(),
        models: BTreeMap::new(),
        ..scene.clone()
    };
    let single: Vec<Option<View>> = ticks
        .iter()
        .map(|&tick| {
            let st = state_at(&light, strikes, tick).ok()?;
            View::new(st.camera.pos, st.camera.target, st.camera.vfov, aspect, st.camera.shift, h)
        })
        .collect();
    (0..ticks.len())
        .map(|i| {
            let mut v = Vec::with_capacity(2);
            if let Some(a) = single[i] {
                v.push(a);
            }
            if let Some(b) = single.get(i + 1).copied().flatten()
                && !v.contains(&b)
            {
                v.push(b);
            }
            v
        })
        .collect()
}

fn emit_progress(
    form: &str,
    done: usize,
    total: usize,
    frame: i64,
    started: Instant,
    newly_done: usize,
    remaining_to_bake: usize,
    resumed: bool,
) {
    let seconds_left = if newly_done > 0 {
        let left = remaining_to_bake.saturating_sub(newly_done);
        started.elapsed().as_secs_f64() / newly_done as f64 * left as f64
    } else {
        0.0
    };
    let rounded = (seconds_left * 10.0).round() / 10.0;
    if let Ok(mut g) = ACTIVE_BAKE_JOBS.lock()
        && let Some((dir, ids, started_ms)) = g.as_mut()
    {
        let id = format!("bake:{form}");
        ids.insert(id.clone());
        let mut entry = rendom_jobs::JobEntry::new_local(
            id,
            form,
            Some(form.to_string()),
            if total > 1 {
                rendom_jobs::JobKind::MovingFormBake
            } else {
                rendom_jobs::JobKind::FormBake
            },
            rendom_jobs::JobStage::Full,
            total as u64,
        );
        entry.state = rendom_jobs::JobState::Running;
        entry.done = done as u64;
        entry.started_at_ms = *started_ms;
        entry.seconds_left = (newly_done > 0 && seconds_left > 0.0).then_some(rounded);
        entry.detail = Some(format!(
            "frame {frame}{}",
            if resumed { " (resumed)" } else { "" }
        ));
        let _ = rendom_jobs::write_external_job_file(dir, &entry);
    }
    log(
        "bake",
        format!(
            "{form}: moment {done}/{total} (frame {frame}, {rounded:.1}s left{})",
            if resumed { ", resumed" } else { "" }
        ),
    );
    eprintln!(
        "{}",
        json!({
            "event": "bake.progress",
            "form": form,
            "moment": done,
            "total": total,
            "frame": frame,
            "seconds_left": rounded,
            "resumed": resumed,
        })
    );
}

struct SavedMoment {
    tick: Tick,
    measurement: Value,
    seconds: f64,
    mesh: Mesh,
}

fn measure_moment(options: &Options, baked: &Baked, tick: Tick) -> Value {
    let [low, high] = baked.mesh.space();
    let distance = |v: &&View| v.nearest_distance(low, high);
    let nearest = options
        .views
        .iter()
        .filter(|v| v.in_frustum(low, high))
        .min_by(|a, b| distance(a).total_cmp(&distance(b)))
        .or_else(|| options.views.iter().min_by(|a, b| distance(a).total_cmp(&distance(b))));
    let pixel = nearest.and_then(|v| {
        let closest = std::array::from_fn(|i| if v.forward[i] < 0.0 { high[i] } else { low[i] });
        let depth = dot(sub(closest, v.pos), v.forward);
        (depth > 0.0).then_some(depth * v.pixel_at_one)
    });
    let error = baked.error.largest.max(baked.error.missed);
    json!({
        "tick": tick,
        "triangles": baked.mesh.corners.len(),
        "largest_error_px": pixel.map(|p| error / p),
        "largest_error_mm": 1e3 * error,
        "missed_mm": 1e3 * baked.error.missed,
        "lost_fraction": baked.error.lost,
        "asked": baked.asked,
    })
}

fn saved_from_baked(options: &Options, origin: Vec3, tick: Tick, mut baked: Baked, seconds: f64) -> SavedMoment {
    let measurement = measure_moment(options, &baked, tick);
    baked.mesh.places.iter_mut().for_each(|p| *p = sub(*p, origin));
    SavedMoment {
        tick,
        measurement,
        seconds,
        mesh: baked.mesh,
    }
}

fn saved_empty(tick: Tick, seconds: f64) -> SavedMoment {
    SavedMoment {
        tick,
        measurement: json!({"tick": tick, "triangles": 0, "reason": "no surface sampled in the field box"}),
        seconds,
        mesh: Mesh::default(),
    }
}

fn ckpt_dir(part_path: &Path, stamp_value: &Value) -> PathBuf {
    let key = stamp_value.as_str().unwrap_or("0");
    let short = &key[..key.len().min(16)];
    let stem = part_path.file_stem().and_then(|s| s.to_str()).unwrap_or("form");
    part_path
        .parent()
        .unwrap_or(Path::new("."))
        .join(format!("{stem}.moments"))
        .join(short)
}

fn ckpt_path(dir: &Path, index: usize) -> PathBuf {
    dir.join(format!("m_{index:05}.ckpt"))
}

fn write_ckpt(dir: &Path, index: usize, saved: &SavedMoment) -> Result<(), Error> {
    std::fs::create_dir_all(dir).map_err(|e| {
        refused(
            "form.ckpt_write",
            format!("{}: {e}", shown(dir)),
            "check disk space in the scene folder",
        )
    })?;
    let empty = saved.mesh.corners.is_empty();
    let meta = serde_json::to_vec(&json!({
        "tick": saved.tick.0,
        "measurement": saved.measurement,
        "seconds": saved.seconds,
        "empty": empty,
    }))
    .expect("checkpoint metadata JSON");
    let mut tmp = tempfile::NamedTempFile::new_in(dir).map_err(|e| {
        refused(
            "form.ckpt_write",
            format!("{}: {e}", shown(dir)),
            "check disk space in the scene folder",
        )
    })?;
    let write_all = |f: &mut File| -> std::io::Result<()> {
        f.write_all(CKPT_MAGIC)?;
        f.write_all(&CKPT_VERSION.to_le_bytes())?;
        f.write_all(&(meta.len() as u32).to_le_bytes())?;
        f.write_all(&meta)?;
        if !empty {
            let n_verts = saved.mesh.places.len() as u32;
            let n_tris = saved.mesh.corners.len() as u32;
            let flags = u8::from(!saved.mesh.colours.is_empty()) | (u8::from(!saved.mesh.patterns.is_empty()) << 1);
            f.write_all(&n_verts.to_le_bytes())?;
            f.write_all(&n_tris.to_le_bytes())?;
            f.write_all(&[flags])?;
            for v in &saved.mesh.places {
                for x in v {
                    f.write_all(&x.to_le_bytes())?;
                }
            }
            for v in &saved.mesh.normals {
                for x in v {
                    f.write_all(&x.to_le_bytes())?;
                }
            }
            if !saved.mesh.colours.is_empty() {
                for v in &saved.mesh.colours {
                    for x in v {
                        f.write_all(&x.to_le_bytes())?;
                    }
                }
            }
            if !saved.mesh.patterns.is_empty() {
                for v in &saved.mesh.patterns {
                    for x in v {
                        f.write_all(&x.to_le_bytes())?;
                    }
                }
            }
            for tri in &saved.mesh.corners {
                for c in tri {
                    f.write_all(&c.to_le_bytes())?;
                }
            }
        }
        f.flush()
    };
    write_all(tmp.as_file_mut()).map_err(|e| {
        refused(
            "form.ckpt_write",
            format!("{}: {e}", shown(&ckpt_path(dir, index))),
            "check disk space in the scene folder",
        )
    })?;
    tmp.persist(ckpt_path(dir, index)).map_err(|e| {
        refused(
            "form.ckpt_write",
            format!("{}: {}", shown(&ckpt_path(dir, index)), e.error),
            "check disk space in the scene folder",
        )
    })?;
    Ok(())
}

fn read_vec3s(r: &mut impl Read, count: usize) -> Option<Vec<Vec3>> {
    let mut bytes = vec![0u8; count.checked_mul(12)?];
    r.read_exact(&mut bytes).ok()?;
    Some(
        bytes
            .chunks_exact(12)
            .map(|c| {
                [
                    f32::from_le_bytes(c[0..4].try_into().unwrap()),
                    f32::from_le_bytes(c[4..8].try_into().unwrap()),
                    f32::from_le_bytes(c[8..12].try_into().unwrap()),
                ]
            })
            .collect(),
    )
}

fn read_ckpt(dir: &Path, index: usize) -> Option<SavedMoment> {
    let mut f = File::open(ckpt_path(dir, index)).ok()?;
    let mut head = [0u8; 12];
    f.read_exact(&mut head).ok()?;
    if &head[0..4] != CKPT_MAGIC || u32::from_le_bytes(head[4..8].try_into().ok()?) != CKPT_VERSION {
        return None;
    }
    let meta_len = u32::from_le_bytes(head[8..12].try_into().ok()?) as usize;
    let mut meta_bytes = vec![0u8; meta_len];
    f.read_exact(&mut meta_bytes).ok()?;
    let meta: Value = serde_json::from_slice(&meta_bytes).ok()?;
    let tick = Tick(meta["tick"].as_i64()?);
    let measurement = meta["measurement"].clone();
    let seconds = meta["seconds"].as_f64()?;
    let empty = meta["empty"].as_bool()?;
    let mesh = if empty {
        Mesh::default()
    } else {
        let mut counts = [0u8; 9];
        f.read_exact(&mut counts).ok()?;
        let n_verts = u32::from_le_bytes(counts[0..4].try_into().ok()?) as usize;
        let n_tris = u32::from_le_bytes(counts[4..8].try_into().ok()?) as usize;
        let flags = counts[8];
        let places = read_vec3s(&mut f, n_verts)?;
        let normals = read_vec3s(&mut f, n_verts)?;
        let colours = if flags & 1 != 0 {
            read_vec3s(&mut f, n_verts)?
        } else {
            Vec::new()
        };
        let patterns = if flags & 2 != 0 {
            read_vec3s(&mut f, n_verts)?
        } else {
            Vec::new()
        };
        let mut tri_bytes = vec![0u8; n_tris.checked_mul(12)?];
        f.read_exact(&mut tri_bytes).ok()?;
        let corners = tri_bytes
            .chunks_exact(12)
            .map(|c| {
                [
                    u32::from_le_bytes(c[0..4].try_into().unwrap()),
                    u32::from_le_bytes(c[4..8].try_into().unwrap()),
                    u32::from_le_bytes(c[8..12].try_into().unwrap()),
                ]
            })
            .collect();
        let mut mesh = Mesh::default();
        mesh.places = places;
        mesh.normals = normals;
        mesh.colours = colours;
        mesh.patterns = patterns;
        mesh.corners = corners;
        mesh
    };
    Some(SavedMoment {
        tick,
        measurement,
        seconds,
        mesh,
    })
}

fn write_tuned_options(dir: &Path, options: &Options, coarsened: bool) {
    if std::fs::create_dir_all(dir).is_ok() {
        let _ = write(
            &dir.join("options.json"),
            &serde_json::to_vec(&json!({
                "cell": options.cell,
                "fine": options.fine,
                "keep": options.keep,
                "max_cell": options.max_cell,
                "coarsened": coarsened,
            }))
            .unwrap_or_default(),
        );
    }
}

fn read_tuned_options(dir: &Path, options: &mut Options, coarsened: &mut bool) {
    let Some(bytes) = std::fs::read(dir.join("options.json")).ok() else {
        return;
    };
    let Ok(val) = serde_json::from_slice::<Value>(&bytes) else {
        return;
    };
    if let (Some(cell), Some(fine), Some(keep), Some(max_cell)) = (
        val["cell"].as_f64(),
        val["fine"].as_f64(),
        val["keep"].as_f64(),
        val["max_cell"].as_f64(),
    ) {
        options.cell = cell as f32;
        options.fine = fine as f32;
        options.keep = keep as f32;
        options.max_cell = max_cell as f32;
        *coarsened = val["coarsened"].as_bool().unwrap_or(false);
    }
}

fn cleanup_ckpt_dir(dir: &Path) {
    let _ = std::fs::remove_dir_all(dir);
    if let Some(parent) = dir.parent() {
        let _ = std::fs::remove_dir(parent);
    }
}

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
    cell_floor: f32,
    first_only: bool,
    auto_cell: bool,
    coarsened: bool,
    rigid: Option<(Vec3, Vec<(Vec3, Turn)>, f32, Mesh)>,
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

    fn finish_rigid(
        self,
        folder: &Path,
        files: &[(String, Digest)],
        all_ticks: &[Tick],
        pivot: Vec3,
        poses: &[(Vec3, Turn)],
        max_error_m: f32,
        mesh: &Mesh,
    ) -> Result<Value, Error> {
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
        let extra = Extras::from_iter([("box".into(), json!([low, high]))]);
        let times_s: Vec<f32> = all_ticks
            .iter()
            .map(|t| t.0 as f32 / TICKS_PER_SECOND as f32)
            .collect();
        let pivot_local = sub(pivot, self.origin);
        let start = Instant::now();
        let asset_folder = self.path.parent().expect("a mesh asset folder");
        std::fs::create_dir_all(asset_folder).map_err(|e| self.spool_error(e))?;
        let mut output = tempfile::NamedTempFile::new_in(asset_folder).map_err(|e| self.spool_error(e))?;
        let bytes = write_rigid_glb(
            self.object.name.as_str(),
            mesh,
            pivot_local,
            &times_s,
            poses,
            &extra,
            output.as_file_mut(),
        )
        .map_err(|e| self.spool_error(e))?;
        let digest = digest_of(output.path())?;
        let file = asset_folder.join(format!("{digest}.glb"));
        if digest_of(&file).as_deref().ok() != Some(digest.as_str()) {
            output.persist(&file).map_err(|e| self.spool_error(e.error))?;
        }
        let rel = file.strip_prefix(folder).unwrap_or(&file);
        let build = json!({"kind": "mesh", "file": shown(rel), "digest": digest});
        let result = json!({
            "name": self.object.name,
            "triangles": mesh.corners.len(),
            "largest_error_px": largest_error_px,
            "lost_fraction": lost,
            "samples": self.measurements,
            "mesh_moments": 1,
            "rigid_motion": true,
            "rigid_frames": all_ticks.len(),
            "rigid_max_error_mm": (f64::from(max_error_m) * 1e6).round() / 1e3,
            "cell_min_m": self.options.cell,
            "coarsened_to_fit": self.coarsened,
            "size": sub(high, low),
            "build": build,
            "bytes": bytes,
            "seconds": self.seconds + start.elapsed().as_secs_f64(),
            "up_to_date": false,
        });
        let manifest = json!({
            "stamp": stamp(&self.input, files),
            "files": files.iter().map(|(name, _)| name).collect::<Vec<_>>(),
            "result": result,
        });
        write(&self.path, &serde_json::to_vec(&manifest).expect("a JSON value"))?;
        Ok(result)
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

    fn bake(&mut self, part: &Part<'_>, space: Space, options: &Options) -> Result<Baked, Error> {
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
            space,
            options,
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
    let for_size = words
        .get("--for-size")
        .map(|_| picture_size(words, [1, 1]))
        .transpose()?;
    let cell = words.number::<f32>("--cell")?;
    if let Some(c) = cell
        && (!c.is_finite() || c <= 0.0)
    {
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
        if details.insert(name.to_owned(), cell).is_some() {
            return Err(words.wrong(format!("{name} is given twice in --detail")));
        }
    }
    let still: BTreeSet<String> = words
        .get("--still")
        .into_iter()
        .flat_map(|text| text.split(','))
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .collect();
    let mut leave = BTreeMap::new();
    for entry in words.get("--leave").into_iter().flat_map(|text| text.split(';')) {
        let (name, reason) = entry
            .split_once('=')
            .filter(|(name, reason)| !name.trim().is_empty() && !reason.trim().is_empty())
            .ok_or_else(|| words.wrong("--leave takes NAME=REASON entries"))?;
        if leave.insert(name.trim().to_owned(), reason.trim().to_owned()).is_some() {
            return Err(words.wrong(format!("{name} is given twice in --leave")));
        }
    }
    let opts = SceneBakeOptions {
        source,
        output: None,
        asset_folder: None,
        time_path: words.get("--time").map(PathBuf::from),
        for_size,
        cell,
        details,
        still,
        leave,
        measure: words.get("--measure").map(str::to_owned),
        cores: None,
    };
    run_scene_bake(&opts)
}

/// Runs `bake scene` programmatically and writes the baked scene file.
pub fn run_scene_bake(opts: &SceneBakeOptions) -> Answer {
    let source = opts.source.clone();
    let _jobs_guard = BakeJobsGuard::enter(&source);
    let (default_output, default_asset_folder) = output_paths(&source)?;
    let output = opts.output.clone().unwrap_or(default_output);
    let asset_folder = opts.asset_folder.clone().unwrap_or(default_asset_folder);
    let folder = source
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let loaded = load::scene(&source, || {
        let has_time = opts.time_path.is_some()
            || source.with_file_name("clock.json").exists()
            || source.with_file_name("time.json").exists();
        if has_time {
            Ok(crate::commands::load_time(Some(&source), opts.time_path.as_deref(), COMMAND.usage)?
                .time
                .strikes)
        } else {
            Ok(Strikes::default())
        }
    })?;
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
    let time = film_time(&source, opts.time_path.as_deref(), COMMAND.usage, scene)?;
    if let Some(error) = Error::all(scene.check_time(&time)) {
        return Err(error);
    }
    let frame = opts.for_size.unwrap_or(scene.frame);
    let cell_min = opts.cell.unwrap_or(0.004);
    if !cell_min.is_finite() || cell_min <= 0.0 {
        return Err(crate::commands::usage_error(
            "--cell needs a positive finite length",
            COMMAND.usage,
        ));
    }
    let mut details = opts.details.clone();
    let mut sized = scene.clone();
    sized.frame = frame;
    let mut still = opts.still.clone();
    let mut left = Vec::new();
    let mut leave_by_name = opts.leave.clone();
    let cores = opts.cores.unwrap_or_else(worker_cores).max(1);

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
        rendom_form::hold_to_cores(cores);
        let per_tick_views = views_for_ticks(&sized, &time.strikes, &ticks);
        for (index, object) in scene.objects.iter().enumerate() {
            let Build::Field { shape, .. } = &object.build else {
                continue;
            };
            let name = object.name.as_str();
            let first_only = still.remove(name);
            let absolute = shape.is_none();
            if first_only && !absolute {
                return Err(crate::commands::usage_error(
                    format!("{name} is a named shape, whose shape tracks determine when to bake it"),
                    COMMAND.usage,
                ));
            }
            if let Some(reason) = leave_by_name.remove(name) {
                if first_only {
                    return Err(crate::commands::usage_error(
                        format!("{name} is in both --leave and --still"),
                        COMMAND.usage,
                    ));
                }
                leave(&mut left, &object.name, &reason);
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
            let cell_floor = detail.unwrap_or(cell_min);
            let options = options(space, eyes, cell_floor);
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
                cell_floor,
                first_only,
                auto_cell: detail.is_none() && opts.cell.is_none(),
                coarsened: false,
                rigid: None,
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
            .map(String::as_str)
            .or_else(|| leave_by_name.first_key_value().map(|(name, _)| name.as_str()))
            .or_else(|| details.first_key_value().map(|(name, _)| name.as_str()))
        {
            return Err(crate::commands::usage_error(
                format!("{name} is no field object"),
                COMMAND.usage,
            ));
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
                    rows: None,
                },
                &ticks,
                &world_views,
                &per_tick_views,
                cores,
            )?;
        }
    }
    if let Some(name) = still
        .first()
        .map(String::as_str)
        .or_else(|| leave_by_name.first_key_value().map(|(name, _)| name.as_str()))
        .or_else(|| details.first_key_value().map(|(name, _)| name.as_str()))
    {
        return Err(crate::commands::usage_error(
            format!("{name} is no field object"),
            COMMAND.usage,
        ));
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
    let measured = opts
        .measure
        .as_deref()
        .map(|at| {
            let frame_number = resolve_frame(at, &time)?;
            measure(
                Film {
                    scene: &sized,
                    time: &time,
                    folder,
                    rows: None,
                },
                Film {
                    scene: &loaded_baked.scene,
                    time: &time,
                    folder,
                    rows: None,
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
    let mut steps: Vec<(usize, Tick, Vec<f32>)> = Vec::new();
    let mut previous = None;
    for (idx, (&tick, values)) in ticks.iter().zip(&settings).enumerate() {
        if previous.as_ref() == Some(values) {
            continue;
        }
        previous = Some(values.clone());
        steps.push((idx, tick, values.clone()));
    }
    let total = steps.len();
    let initial_files: Vec<(String, Digest)> = shape
        .file
        .as_ref()
        .map(|f| files_now(folder, [f.clone()]))
        .unwrap_or_default();
    let dir = ckpt_dir(&part.path, &stamp(&part.input, &initial_files));
    let started = Instant::now();
    let mut pending = Vec::new();
    let mut resumed_count = 0usize;
    for (step_idx, &(_, tick, _)) in steps.iter().enumerate() {
        if read_ckpt(&dir, step_idx).is_some() {
            resumed_count += 1;
            emit_progress(
                name,
                resumed_count,
                total,
                time.rate.tick_to_frame(tick),
                started,
                0,
                total.saturating_sub(resumed_count),
                true,
            );
        } else {
            pending.push(step_idx);
        }
    }
    let remaining = pending.len();
    let mut files: BTreeMap<String, Digest> = initial_files.into_iter().collect();
    if !pending.is_empty() {
        let done_count = AtomicUsize::new(resumed_count);
        let newly_done = AtomicUsize::new(0);
        let next = AtomicUsize::new(0);
        let progress_lock = Mutex::new(());
        let first_err: Mutex<Option<Error>> = Mutex::new(None);
        if let Some(file) = &shape.file {
            // Only acquire GPU when the shape actually requires a GPU shader.
            let gpu = open_gpu()?;
            let mut fields = Vec::with_capacity(pending.len());
            let mut sources = Vec::new();
            for &step_idx in &pending {
                let (_, tick, ref values) = steps[step_idx];
                let source = alone(&shape_source(&shape, &folder.join(file), values, object.size, seed))?;
                let field = Field::of_file(&gpu, Film { scene, time, folder, rows: None }, &source.0, tick)?;
                files.extend(
                    rendom_sim::Distances::files(&field)
                        .into_iter()
                        .filter(|(n, _)| !n.contains("rendom_form_")),
                );
                fields.push((step_idx, field));
                sources.push(source);
            }
            let _keep_sources = sources;
            enum LocalWord {
                Ask { who: usize, slot: usize, places: Vec<Vec3> },
                Done { step_idx: usize, res: Result<(), Error> },
            }
            let (to, words) = channel::<LocalWord>();
            let workers = worker_cores().min(pending.len());
            std::thread::scope(|scope| {
                let mut replies: Vec<Sender<Vec<Said>>> = Vec::with_capacity(workers);
                for who in 0..workers {
                    let (r_tx, r_rx) = channel::<Vec<Said>>();
                    replies.push(r_tx);
                    let to = to.clone();
                    let next = &next;
                    let pending = &pending;
                    let steps = &steps;
                    let dir = &dir;
                    let options = &part.options;
                    let space = part.space;
                    let origin = part.origin;
                    scope.spawn(move || {
                        loop {
                            let slot = next.fetch_add(1, Ordering::Relaxed);
                            if slot >= pending.len() {
                                break;
                            }
                            let step_idx = pending[slot];
                            let tick = steps[step_idx].1;
                            let t0 = Instant::now();
                            let mut form = |places: &[Vec3]| {
                                to.send(LocalWord::Ask {
                                    who,
                                    slot,
                                    places: places.to_vec(),
                                })
                                .map_err(|_| {
                                    Error::new(
                                        Failure::Engine,
                                        "form.stopped",
                                        "another moment stopped",
                                        "see the earlier error",
                                    )
                                })?;
                                r_rx.recv().map_err(|_| {
                                    Error::new(
                                        Failure::Engine,
                                        "form.stopped",
                                        "another moment stopped",
                                        "see the earlier error",
                                    )
                                })
                            };
                            let baked = bake_with(&mut form, None, None, space, options, &mut |_| {});
                            let elapsed = t0.elapsed().as_secs_f64();
                            let saved = match baked {
                                Ok(b) => Ok(saved_from_baked(options, origin, tick, b, elapsed)),
                                Err(e) if empty(&e) => Ok(saved_empty(tick, elapsed)),
                                Err(e) => Err(e),
                            };
                            let res = saved.and_then(|s| write_ckpt(dir, step_idx, &s));
                            let failed = res.is_err();
                            let _ = to.send(LocalWord::Done { step_idx, res });
                            if failed {
                                break;
                            }
                        }
                    });
                }
                drop(to);
                let mut finished = 0usize;
                while finished < pending.len() {
                    let Ok(word) = words.recv() else { break };
                    match word {
                        LocalWord::Ask { who, slot, places } => {
                            let res = fields[slot].1.ask(&places).map(|v| {
                                v.into_iter()
                                    .map(|(distance, _)| Said { distance, ours: true })
                                    .collect()
                            });
                            match res {
                                Ok(said) => {
                                    let _ = replies[who].send(said);
                                }
                                Err(e) => {
                                    let mut g = first_err.lock().unwrap();
                                    if g.is_none() {
                                        *g = Some(e);
                                    }
                                    break;
                                }
                            }
                        }
                        LocalWord::Done { step_idx, res } => {
                            finished += 1;
                            if let Err(e) = res {
                                let mut g = first_err.lock().unwrap();
                                if g.is_none() {
                                    *g = Some(e);
                                }
                                break;
                            }
                            let d = done_count.fetch_add(1, Ordering::Relaxed) + 1;
                            let n = newly_done.fetch_add(1, Ordering::Relaxed) + 1;
                            emit_progress(
                                name,
                                d,
                                total,
                                time.rate.tick_to_frame(steps[step_idx].1),
                                started,
                                n,
                                remaining,
                                false,
                            );
                        }
                    }
                }
            });
            drop(fields);
            drop(gpu);
        } else {
            // Pure CPU named shape: run moments in parallel across worker_cores() with no GPU.
            let workers = worker_cores().min(pending.len());
            std::thread::scope(|scope| {
                for _ in 0..workers {
                    let next = &next;
                    let pending = &pending;
                    let steps = &steps;
                    let dir = &dir;
                    let options = &part.options;
                    let space = part.space;
                    let origin = part.origin;
                    let shape = &shape;
                    let done_count = &done_count;
                    let newly_done = &newly_done;
                    let progress_lock = &progress_lock;
                    let first_err = &first_err;
                    scope.spawn(move || {
                        loop {
                            if first_err.lock().unwrap().is_some() {
                                break;
                            }
                            let slot = next.fetch_add(1, Ordering::Relaxed);
                            if slot >= pending.len() {
                                break;
                            }
                            let step_idx = pending[slot];
                            let (_, tick, ref values) = steps[step_idx];
                            let t0 = Instant::now();
                            let mut form = |places: &[Vec3]| {
                                Ok(places
                                    .iter()
                                    .map(|p| Said {
                                        distance: shape.distance(*p, object.size, seed, values).unwrap_or(f32::MAX),
                                        ours: true,
                                    })
                                    .collect())
                            };
                            let baked = bake_with(&mut form, None, None, space, options, &mut |_| {});
                            let elapsed = t0.elapsed().as_secs_f64();
                            let saved = match baked {
                                Ok(b) => Ok(saved_from_baked(options, origin, tick, b, elapsed)),
                                Err(e) if empty(&e) => Ok(saved_empty(tick, elapsed)),
                                Err(e) => Err(e),
                            };
                            match saved.and_then(|s| write_ckpt(dir, step_idx, &s)) {
                                Ok(()) => {
                                    let _guard = progress_lock.lock().unwrap();
                                    let d = done_count.fetch_add(1, Ordering::Relaxed) + 1;
                                    let n = newly_done.fetch_add(1, Ordering::Relaxed) + 1;
                                    emit_progress(
                                        name,
                                        d,
                                        total,
                                        time.rate.tick_to_frame(tick),
                                        started,
                                        n,
                                        remaining,
                                        false,
                                    );
                                }
                                Err(e) => {
                                    let mut g = first_err.lock().unwrap();
                                    if g.is_none() {
                                        *g = Some(e);
                                    }
                                    break;
                                }
                            }
                        }
                    });
                }
            });
        }
        if let Some(err) = first_err.into_inner().unwrap() {
            return Err(err);
        }
    }
    for step_idx in 0..total {
        let saved = read_ckpt(&dir, step_idx).ok_or_else(|| {
            refused(
                "form.ckpt_missing",
                format!("{name}: missing checkpoint for moment {step_idx}"),
                "rerun rendom bake scene",
            )
        })?;
        part.seconds += saved.seconds;
        part.measurements.push(saved.measurement);
        part.push(saved.tick, &saved.mesh)?;
    }
    let result = part.finish(folder, &files.into_iter().collect::<Vec<_>>())?;
    cleanup_ckpt_dir(&dir);
    Ok(Ok(result))
}

fn bake_shared(
    baked: &mut BTreeMap<Name, Value>,
    mut parts: Vec<Part<'_>>,
    film: Film<'_>,
    ticks: &[Tick],
    world_views: &[View],
    per_tick_views: &[Vec<View>],
    cores: usize,
) -> Result<usize, Error> {
    let gpu = open_gpu()?;
    let mut field = Field::new_with_pattern(&gpu, film, ticks[0])?;
    let files = rendom_sim::Distances::files(&field);
    let dirs: Vec<PathBuf> = parts
        .iter()
        .map(|p| ckpt_dir(&p.path, &stamp(&p.input, &files)))
        .collect();
    for (part, dir) in parts.iter_mut().zip(&dirs) {
        read_tuned_options(dir, &mut part.options, &mut part.coarsened);
    }

    let mut totals: Vec<usize> = parts
        .iter()
        .map(|p| if p.first_only { 1 } else { ticks.len() })
        .collect();
    let started = Instant::now();
    let mut done_counts = vec![0usize; parts.len()];
    let mut newly_counts = vec![0usize; parts.len()];
    let mut missing_by_part: Vec<Vec<usize>> = vec![Vec::new(); parts.len()];
    for (pi, part) in parts.iter().enumerate() {
        let total = totals[pi];
        for ti in 0..total {
            if read_ckpt(&dirs[pi], ti).is_some() {
                done_counts[pi] += 1;
                emit_progress(
                    part.object.name.as_str(),
                    done_counts[pi],
                    total,
                    film.time.rate.tick_to_frame(ticks[ti]),
                    started,
                    0,
                    total.saturating_sub(done_counts[pi]),
                    true,
                );
            } else {
                missing_by_part[pi].push(ti);
            }
        }
    }
    let mut remaining_by_part: Vec<usize> = missing_by_part.iter().map(Vec::len).collect();
    let mut asked = 0usize;

    // 0. Coarse per-moment moving-box scan for all moving parts (batched in one GPU call).
    let moving_indices: Vec<usize> = (0..parts.len())
        .filter(|&pi| !parts[pi].first_only && ticks.len() > 1)
        .collect();
    let mut all_moments: Vec<Moment> = Vec::new();
    let mut coarse_by_part: Vec<Option<Vec<CoarseMoment>>> = vec![None; parts.len()];
    if !moving_indices.is_empty() {
        let scan_t0 = Instant::now();
        all_moments = ticks
            .iter()
            .map(|&tick| field.moment_at(film, tick))
            .collect::<Result<Vec<_>, _>>()?;
        let specs: Vec<(u32, Space)> = moving_indices
            .iter()
            .map(|&pi| (parts[pi].object.id().0, parts[pi].space))
            .collect();
        let (scanned, scan_asked) = rigid::coarse_moving_boxes(&mut field, &all_moments, &specs)?;
        asked += scan_asked;
        for (pi, moments_coarse) in moving_indices.iter().copied().zip(scanned) {
            coarse_by_part[pi] = Some(moments_coarse);
        }
        log(
            "bake",
            format!(
                "coarse moving-box scan for {} moving form(s) x {} moments done in {:.2}s ({scan_asked} pts)",
                moving_indices.len(),
                ticks.len(),
                scan_t0.elapsed().as_secs_f64()
            ),
        );
    }

    // Helper: build moment-specific Space & Options using the tight moving box and per-moment camera view.
    let moment_box_and_opts = |part: &Part<'_>, coarse: Option<&[CoarseMoment]>, ti: usize| -> (Option<Space>, Options) {
        let is_moving = !part.first_only && ticks.len() > 1;
        let tight_space = if is_moving {
            match coarse.and_then(|c| c.get(ti)) {
                Some(cm) => cm.space,
                None => Some(part.space),
            }
        } else {
            Some(part.space)
        };
        let Some(space) = tight_space else {
            return (None, part.options.clone());
        };
        if !is_moving {
            return (Some(space), part.options.clone());
        }
        let views = per_tick_views
            .get(ti)
            .filter(|v| !v.is_empty())
            .cloned()
            .unwrap_or_else(|| world_views.to_vec());
        let fine_ratio = (part.options.fine / part.options.cell.max(1e-6)).clamp(0.25, 1.0);
        let floor = if part.coarsened {
            part.options.cell
        } else {
            part.cell_floor
        };
        let cell = rendom_form::want_of(&views, space[0], space[1], floor, part.options.max_cell);
        let fine = if fine_ratio < 0.95 {
            (cell * fine_ratio).max(0.002)
        } else {
            cell
        };
        let opts = Options {
            cell,
            fine,
            keep: 0.1 * cell,
            views,
            ..part.options.clone()
        };
        (Some(space), opts)
    };

    // 1. Frame 0 sequentially for auto-tuning, single-frame parts, and static/rigid detection.
    let need_frame0: Vec<usize> = (0..parts.len())
        .filter(|&pi| {
            missing_by_part[pi].first().copied() == Some(0)
                && (parts[pi].auto_cell || parts[pi].first_only || !parts[pi].first_only && ticks.len() > 1)
        })
        .collect();
    let mut frame0_saved: HashMap<usize, SavedMoment> = HashMap::new();
    if !need_frame0.is_empty() {
        let moment0 = all_moments
            .first()
            .cloned()
            .map(Ok)
            .unwrap_or_else(|| field.moment_at(film, ticks[0]))?;
        let mut at = FieldFrame {
            field: &mut field,
            moment: moment0,
            points: HashMap::new(),
            asked: 0,
        };
        for pi in need_frame0 {
            let (space0_opt, mut opts0) = moment_box_and_opts(&parts[pi], coarse_by_part[pi].as_deref(), 0);
            let part = &mut parts[pi];
            let start = Instant::now();
            let saved = match space0_opt {
                None => saved_empty(ticks[0], 0.0),
                Some(space0) => {
                    let mut answer = at.bake(part, space0, &opts0);
                    if part.auto_cell && answer.as_ref().is_err_and(|e| e.code == "form.too_fine") {
                        let [low, high] = space0;
                        let middle = scale(rendom_core::math::add(low, high), 0.5);
                        let floor = opts0.cell;
                        let centre = rendom_form::want_of(&opts0.views, middle, middle, floor, opts0.max_cell);
                        let coarser = (2.0 * centre).max(2.0 * floor);
                        opts0.cell = coarser;
                        opts0.fine = coarser;
                        opts0.keep = 0.1 * coarser;
                        opts0.max_cell = opts0.max_cell.max(coarser);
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
                        answer = at.bake(part, space0, &opts0);
                    }
                    // Thin-only local refinement: shrink `fine` ONLY (keeping `cell` and `keep` at half-pixel
                    // so normal thick surfaces stay compact and fast instead of subdividing everywhere).
                    if part.auto_cell && !part.coarsened {
                        for step in 0..2 {
                            let Some(lost) = answer.as_ref().ok().map(|b| b.error.lost) else {
                                break;
                            };
                            if lost <= 0.005 || opts0.fine <= 0.002 {
                                break;
                            }
                            let finer = (0.5 * opts0.fine).max(0.002);
                            let saved_opts = opts0.clone();
                            opts0.fine = finer;
                            part.options.fine = (part.options.cell * (finer / opts0.cell.max(1e-6))).max(0.002);
                            log(
                                "bake",
                                format!(
                                    "{} lost {:.2}% thin surface. Refining thin places only to {finer:.4} m (cell stays {:.4} m).",
                                    part.object.name,
                                    lost * 100.0,
                                    opts0.cell,
                                ),
                            );
                            match at.bake(part, space0, &opts0) {
                                Ok(refined) => {
                                    // If thin-only refinement still left >2% lost on the final step, also tighten cell.
                                    let still_lost = refined.error.lost;
                                    answer = Ok(refined);
                                    if step == 1 && still_lost > 0.02 && opts0.cell > 0.003 {
                                        let tighter = (0.5 * opts0.cell).max(0.003);
                                        opts0.cell = tighter;
                                        opts0.keep = 0.1 * tighter;
                                        part.options.cell = tighter;
                                        part.options.keep = 0.1 * tighter;
                                        if let Ok(r2) = at.bake(part, space0, &opts0) {
                                            answer = Ok(r2);
                                        }
                                    }
                                }
                                Err(e) if e.code == "form.too_fine" => {
                                    opts0 = saved_opts;
                                    part.options.fine = part.options.cell;
                                    break;
                                }
                                Err(e) => return Err(e),
                            }
                        }
                    }
                    write_tuned_options(&dirs[pi], &part.options, part.coarsened);
                    let elapsed = start.elapsed().as_secs_f64();
                    match answer {
                        Ok(mesh) => saved_from_baked(&opts0, part.origin, ticks[0], mesh, elapsed),
                        Err(e) if empty(&e) => saved_empty(ticks[0], elapsed),
                        Err(mut e) => {
                            e.message = format!(
                                "{} at {}f: {}",
                                part.object.name,
                                film.time.rate.tick_to_frame(ticks[0]),
                                e.message
                            );
                            return Err(e);
                        }
                    }
                }
            };
            write_ckpt(&dirs[pi], 0, &saved)?;
            missing_by_part[pi].retain(|&ti| ti != 0);
            done_counts[pi] += 1;
            newly_counts[pi] += 1;
            emit_progress(
                part.object.name.as_str(),
                done_counts[pi],
                totals[pi],
                film.time.rate.tick_to_frame(ticks[0]),
                started,
                newly_counts[pi],
                remaining_by_part[pi],
                false,
            );
            frame0_saved.insert(pi, saved);
        }
        asked += at.asked;
    }

    // 1b. Detect STATIC or RIGID motion on moving parts so they bake ONCE instead of per moment!
    for &pi in &moving_indices {
        let Some(coarse) = coarse_by_part[pi].as_deref() else { continue };
        let Some(saved0) = frame0_saved.get(&pi).or_else(|| None) else { continue };
        if saved0.mesh.corners.is_empty() {
            // If all moments are empty in coarse scan, mark all empty immediately!
            if coarse.iter().all(|c| c.space.is_none()) {
                parts[pi].first_only = true;
                totals[pi] = 1;
                missing_by_part[pi].clear();
                remaining_by_part[pi] = 0;
            }
            continue;
        }
        let id = parts[pi].object.id().0;
        let origin = parts[pi].origin;
        let cell0 = parts[pi].options.cell;
        let (detected, det_asked) = rigid::detect_static_or_rigid(
            &mut field,
            &all_moments,
            coarse,
            id,
            &saved0.mesh,
            origin,
            cell0,
        )?;
        asked += det_asked;
        match detected {
            DetectedMotion::Static => {
                log(
                    "bake",
                    format!(
                        "{}: detected static across all {} moments -> baked ONCE",
                        parts[pi].object.name,
                        ticks.len()
                    ),
                );
                // Re-bake moment 0 once against all world_views if camera approaches closer later in the shot.
                let space0 = coarse[0].space.unwrap_or(parts[pi].space);
                let all_cell = rendom_form::want_of(
                    world_views,
                    space0[0],
                    space0[1],
                    parts[pi].cell_floor,
                    parts[pi].options.max_cell,
                );
                let cell_at_0 = rendom_form::want_of(
                    per_tick_views.first().map_or(world_views, Vec::as_slice),
                    space0[0],
                    space0[1],
                    parts[pi].cell_floor,
                    parts[pi].options.max_cell,
                );
                if all_cell < cell_at_0 * 0.85 {
                    let mut at = FieldFrame {
                        field: &mut field,
                        moment: all_moments[0].clone(),
                        points: HashMap::new(),
                        asked: 0,
                    };
                    let fine_ratio = (parts[pi].options.fine / parts[pi].options.cell.max(1e-6)).clamp(0.25, 1.0);
                    let opts_all = Options {
                        cell: all_cell,
                        fine: (all_cell * fine_ratio).max(0.002),
                        keep: 0.1 * all_cell,
                        views: world_views.to_vec(),
                        ..parts[pi].options.clone()
                    };
                    let t0 = Instant::now();
                    if let Ok(b) = at.bake(&parts[pi], space0, &opts_all) {
                        let s = saved_from_baked(&opts_all, origin, ticks[0], b, t0.elapsed().as_secs_f64());
                        write_ckpt(&dirs[pi], 0, &s)?;
                    }
                    asked += at.asked;
                }
                parts[pi].first_only = true;
                totals[pi] = 1;
                missing_by_part[pi].clear();
                remaining_by_part[pi] = 0;
            }
            DetectedMotion::Rigid {
                pivot,
                poses,
                max_error_m,
            } => {
                log(
                    "bake",
                    format!(
                        "{}: detected rigid motion across {} moments (max err {:.2} mm) -> baking ONCE as 1-bone rigid GLB",
                        parts[pi].object.name,
                        ticks.len(),
                        max_error_m * 1e3
                    ),
                );
                // Transform all per-frame camera views into moment 0's local pose so the single mesh
                // has full resolution at the rigid form's closest approach anywhere in the shot.
                let mut inv_views: Vec<View> = Vec::new();
                for (ti, &(tk, qk)) in poses.iter().enumerate() {
                    let vs = per_tick_views.get(ti).map_or(world_views, Vec::as_slice);
                    for &v in vs {
                        inv_views.push(View {
                            pos: apply_rigid_inv(v.pos, pivot, tk, qk),
                            forward: rotate_back(qk, v.forward),
                            right: rotate_back(qk, v.right),
                            up: rotate_back(qk, v.up),
                            ..v
                        });
                    }
                }
                let inv_views = dedup_views(inv_views);
                let space0 = coarse[0].space.unwrap_or(parts[pi].space);
                let want_all = rendom_form::want_of(
                    &inv_views,
                    space0[0],
                    space0[1],
                    parts[pi].cell_floor,
                    parts[pi].options.max_cell,
                );
                let cell_at_0 = rendom_form::want_of(
                    per_tick_views.first().map_or(world_views, Vec::as_slice),
                    space0[0],
                    space0[1],
                    parts[pi].cell_floor,
                    parts[pi].options.max_cell,
                );
                let final_saved = if want_all < cell_at_0 * 0.85 {
                    let mut at = FieldFrame {
                        field: &mut field,
                        moment: all_moments[0].clone(),
                        points: HashMap::new(),
                        asked: 0,
                    };
                    let fine_ratio = (parts[pi].options.fine / parts[pi].options.cell.max(1e-6)).clamp(0.25, 1.0);
                    let opts_all = Options {
                        cell: want_all,
                        fine: (want_all * fine_ratio).max(0.002),
                        keep: 0.1 * want_all,
                        views: inv_views,
                        ..parts[pi].options.clone()
                    };
                    let t0 = Instant::now();
                    let res = at.bake(&parts[pi], space0, &opts_all)?;
                    asked += at.asked;
                    saved_from_baked(&opts_all, origin, ticks[0], res, t0.elapsed().as_secs_f64())
                } else {
                    read_ckpt(&dirs[pi], 0).expect("moment 0 checkpoint written")
                };
                parts[pi].seconds += final_saved.seconds;
                parts[pi].measurements.push(final_saved.measurement);
                parts[pi].rigid = Some((pivot, poses, max_error_m, final_saved.mesh));
                parts[pi].first_only = true;
                totals[pi] = 1;
                missing_by_part[pi].clear();
                remaining_by_part[pi] = 0;
            }
            DetectedMotion::Deforming => {
                // Immediately checkpoint any empty moments found by the coarse scan so workers skip them.
                let mut kept = Vec::new();
                for &ti in &missing_by_part[pi] {
                    if coarse.get(ti).is_some_and(|c| c.space.is_none()) {
                        write_ckpt(&dirs[pi], ti, &saved_empty(ticks[ti], 0.0))?;
                        done_counts[pi] += 1;
                        newly_counts[pi] += 1;
                    } else {
                        kept.push(ti);
                    }
                }
                missing_by_part[pi] = kept;
                remaining_by_part[pi] = missing_by_part[pi].len();
            }
        }
    }

    // 2. Remaining moments in parallel across `cores` threads (leave 4 cores free),
    //    coalescing BOTH distance AND pattern GPU queries onto the single card coordinator thread.
    let mut by_tick: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (pi, missing) in missing_by_part.iter().enumerate() {
        for &ti in missing {
            by_tick.entry(ti).or_default().push(pi);
        }
    }
    let tick_jobs: Vec<(usize, Vec<usize>)> = by_tick.into_iter().collect();
    if !tick_jobs.is_empty() {
        let mut moments: HashMap<usize, Moment> = HashMap::with_capacity(tick_jobs.len());
        for &(ti, _) in &tick_jobs {
            if let Some(m) = all_moments.get(ti) {
                moments.insert(ti, m.clone());
            } else {
                moments.insert(ti, field.moment_at(film, ticks[ti])?);
            }
        }

        enum SharedWord {
            Ask { who: usize, ti: usize, places: Vec<Vec3> },
            Pattern { who: usize, ti: usize, places: Vec<Vec3> },
            StepDone { pi: usize, ti: usize, asked: usize },
            TickDone { who: usize },
            Failed { error: Error },
        }
        enum SharedReply {
            Distance(Vec<(f32, u32)>),
            Pattern(Vec<Vec3>),
        }

        struct WorkerFrame<'a> {
            who: usize,
            ti: usize,
            to: &'a Sender<SharedWord>,
            from: &'a Receiver<SharedReply>,
            points: HashMap<[u32; 3], (f32, u32)>,
            asked: usize,
        }

        impl WorkerFrame<'_> {
            fn ask(&mut self, places: &[Vec3], id: u32) -> Result<Vec<Said>, Error> {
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
                    self.to
                        .send(SharedWord::Ask {
                            who: self.who,
                            ti: self.ti,
                            places: missing.clone(),
                        })
                        .map_err(|_| stopped_error())?;
                    match self.from.recv() {
                        Ok(SharedReply::Distance(v)) => v,
                        _ => return Err(stopped_error()),
                    }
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

            fn pattern(&mut self, places: &[Vec3]) -> Result<Vec<Vec3>, Error> {
                if places.is_empty() {
                    return Ok(Vec::new());
                }
                self.to
                    .send(SharedWord::Pattern {
                        who: self.who,
                        ti: self.ti,
                        places: places.to_vec(),
                    })
                    .map_err(|_| stopped_error())?;
                match self.from.recv() {
                    Ok(SharedReply::Pattern(v)) => Ok(v),
                    _ => Err(stopped_error()),
                }
            }
        }

        fn stopped_error() -> Error {
            Error::new(
                Failure::Engine,
                "form.stopped",
                "another moment of this scene could not be baked",
                "look at the error of that one",
            )
        }

        let workers = cores.min(tick_jobs.len()).max(1);
        let next = AtomicUsize::new(0);
        let mut wrong: Option<Error> = None;

        // Precompute per-(ti, pi) tight space and moment-sized Options so workers stay zero-lock.
        let job_specs: Vec<(usize, Vec<(usize, u32, String, Option<Space>, Vec3, Options, PathBuf)>)> = tick_jobs
            .iter()
            .map(|(ti, pis)| {
                let items = pis
                    .iter()
                    .map(|&pi| {
                        let (space_opt, opts_ti) = moment_box_and_opts(&parts[pi], coarse_by_part[pi].as_deref(), *ti);
                        (
                            pi,
                            parts[pi].object.id().0,
                            parts[pi].object.name.as_str().to_owned(),
                            space_opt,
                            parts[pi].origin,
                            opts_ti,
                            dirs[pi].clone(),
                        )
                    })
                    .collect();
                (*ti, items)
            })
            .collect();

        std::thread::scope(|scope| {
            let (to, words) = channel::<SharedWord>();
            let mut replies: Vec<Option<Sender<SharedReply>>> = Vec::with_capacity(workers);
            for who in 0..workers {
                let (r_tx, r_rx) = channel::<SharedReply>();
                replies.push(Some(r_tx));
                let to = to.clone();
                let next = &next;
                let job_specs = &job_specs;
                let ticks = ticks;
                let rate = film.time.rate;
                scope.spawn(move || {
                    loop {
                        let slot = next.fetch_add(1, Ordering::Relaxed);
                        let Some((ti, items)) = job_specs.get(slot) else {
                            break;
                        };
                        let ti = *ti;
                        let tick = ticks[ti];
                        let mut wf = WorkerFrame {
                            who,
                            ti,
                            to: &to,
                            from: &r_rx,
                            points: HashMap::new(),
                            asked: 0,
                        };
                        let mut failed = false;
                        for (pi, id, name, space_opt, origin, options, dir) in items {
                            let before_asked = wf.asked;
                            let start = Instant::now();
                            let saved = match space_opt {
                                None => Ok(saved_empty(tick, 0.0)),
                                Some(space) => {
                                    let baked = {
                                        use std::cell::RefCell;
                                        let shared = RefCell::new(&mut wf);
                                        let mut ask = |p: &[Vec3]| shared.borrow_mut().ask(p, *id);
                                        let mut pat = |p: &[Vec3]| shared.borrow_mut().pattern(p);
                                        bake_with(&mut ask, None, Some(&mut pat), *space, options, &mut |_| {})
                                    };
                                    let elapsed = start.elapsed().as_secs_f64();
                                    match baked {
                                        Ok(b) => Ok(saved_from_baked(options, *origin, tick, b, elapsed)),
                                        Err(e) if empty(&e) => Ok(saved_empty(tick, elapsed)),
                                        Err(mut e) => {
                                            if e.code != "form.stopped" {
                                                e.message = format!("{name} at {}f: {}", rate.tick_to_frame(tick), e.message);
                                            }
                                            Err(e)
                                        }
                                    }
                                }
                            };
                            match saved.and_then(|s| write_ckpt(dir, ti, &s)) {
                                Ok(()) => {
                                    let _ = to.send(SharedWord::StepDone {
                                        pi: *pi,
                                        ti,
                                        asked: wf.asked - before_asked,
                                    });
                                }
                                Err(e) => {
                                    if e.code != "form.stopped" {
                                        let _ = to.send(SharedWord::Failed { error: e });
                                    }
                                    failed = true;
                                    break;
                                }
                            }
                        }
                        if failed {
                            break;
                        }
                    }
                    let _ = to.send(SharedWord::TickDone { who });
                });
            }
            drop(to);

            let mut waiting: Vec<(usize, usize, Vec<Vec3>)> = Vec::new();
            let mut waiting_pat: Vec<(usize, usize, Vec<Vec3>)> = Vec::new();
            let mut active = workers;
            while active > 0 {
                let queued = waiting.len() + waiting_pat.len();
                let word = if queued == 0 {
                    words.recv().map_err(RecvTimeoutError::from)
                } else if queued >= active {
                    Err(RecvTimeoutError::Timeout)
                } else {
                    words.recv_timeout(GPU_PATIENCE)
                };
                let flush = match word {
                    Ok(SharedWord::Ask { who, ti, places }) => {
                        waiting.push((who, ti, places));
                        waiting.len() + waiting_pat.len() >= active
                    }
                    Ok(SharedWord::Pattern { who, ti, places }) => {
                        waiting_pat.push((who, ti, places));
                        waiting.len() + waiting_pat.len() >= active
                    }
                    Ok(SharedWord::StepDone { pi, ti, asked: n }) => {
                        asked += n;
                        done_counts[pi] += 1;
                        newly_counts[pi] += 1;
                        emit_progress(
                            parts[pi].object.name.as_str(),
                            done_counts[pi],
                            totals[pi],
                            film.time.rate.tick_to_frame(ticks[ti]),
                            started,
                            newly_counts[pi],
                            remaining_by_part[pi],
                            false,
                        );
                        false
                    }
                    Ok(SharedWord::TickDone { who }) => {
                        replies[who] = None;
                        active = active.saturating_sub(1);
                        let q = waiting.len() + waiting_pat.len();
                        q > 0 && q >= active
                    }
                    Ok(SharedWord::Failed { error }) => {
                        wrong.get_or_insert(error);
                        replies.iter_mut().for_each(|r| *r = None);
                        false
                    }
                    Err(RecvTimeoutError::Timeout) => true,
                    Err(RecvTimeoutError::Disconnected) => break,
                };
                if flush && !waiting.is_empty() {
                    let batch = std::mem::take(&mut waiting);
                    let questions: Vec<(&Moment, &[Vec3])> = batch
                        .iter()
                        .map(|(_, ti, places)| (&moments[ti], places.as_slice()))
                        .collect();
                    match field.ask_at(&questions, |d, o| (d, o)) {
                        Ok(answers) => {
                            for ((who, _, _), ans) in batch.into_iter().zip(answers) {
                                if let Some(tx) = &replies[who] {
                                    let _ = tx.send(SharedReply::Distance(ans));
                                }
                            }
                        }
                        Err(e) => {
                            wrong.get_or_insert(e);
                            replies.iter_mut().for_each(|r| *r = None);
                        }
                    }
                }
                if flush && wrong.is_none() && !waiting_pat.is_empty() {
                    let batch = std::mem::take(&mut waiting_pat);
                    let questions: Vec<(&Moment, &[Vec3])> = batch
                        .iter()
                        .map(|(_, ti, places)| (&moments[ti], places.as_slice()))
                        .collect();
                    match field.pattern_at_many(&questions) {
                        Ok(answers) => {
                            for ((who, _, _), ans) in batch.into_iter().zip(answers) {
                                if let Some(tx) = &replies[who] {
                                    let _ = tx.send(SharedReply::Pattern(ans));
                                }
                            }
                        }
                        Err(e) => {
                            wrong.get_or_insert(e);
                            replies.iter_mut().for_each(|r| *r = None);
                        }
                    }
                }
            }
        });
        if let Some(error) = wrong {
            return Err(error);
        }
    }

    // Release the card before streaming checkpoints into final GLBs.
    drop(field);
    drop(gpu);

    for ((mut part, dir), total) in parts.into_iter().zip(dirs).zip(totals) {
        let name = part.object.name.clone();
        if let Some((pivot, poses, max_err, mesh)) = part.rigid.take() {
            baked.insert(
                name,
                part.finish_rigid(film.folder, &files, ticks, pivot, &poses, max_err, &mesh)?,
            );
            cleanup_ckpt_dir(&dir);
            continue;
        }
        for ti in 0..total {
            let saved = read_ckpt(&dir, ti).ok_or_else(|| {
                refused(
                    "form.ckpt_missing",
                    format!("{}: missing checkpoint for moment {ti}", part.object.name),
                    "rerun rendom bake scene",
                )
            })?;
            part.seconds += saved.seconds;
            part.measurements.push(saved.measurement);
            part.push(saved.tick, &saved.mesh)?;
        }
        baked.insert(name, part.finish(film.folder, &files)?);
        cleanup_ckpt_dir(&dir);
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
