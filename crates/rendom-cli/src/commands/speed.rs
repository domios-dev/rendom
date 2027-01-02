//! `rendom speed`: where the time of a film goes, and which one change gains most.
//!
//! Nothing is guessed. Every change it knows is made on a copy in memory, and a few frames are drawn old, new, old,
//! new in turn. Whether the picture changes is measured as well, against the noise it has anyway.

use crate::commands::draw::{film_time, open_gpu, resolve_quality};
use crate::commands::probe::{SCENE, TIME};
use crate::commands::words::Words;
use crate::commands::render::samples_words;
use crate::commands::{log, shown, total_frames};
use crate::load;
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::{Envelope, Error, Failure, FilmTime, Name};
use rendom_gpu::Device;
use rendom_look::speed::{focus_off, idle};
use rendom_render::{Drawn, Quality, Renderer, Way};
use rendom_scene::{Build, Scene, Speed};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;

type Answer = Result<(Value, Vec<String>), Error>;

/// Frames looked at in a rough draft, to find those that stand for the film.
const PROBES: u32 = 12;
/// Frames on which each change is tried.
const TRIED: usize = 3;
/// Frames on which `--budget` checks time and grain, spread evenly without asking a clock.
const BUDGET_FRAMES: usize = 4;
/// So often old and new are drawn in turn, after one of each that does not count.
const TURNS: usize = 3;
/// So many changes are measured so; which ones, a short trial of all on one frame says.
const FINALISTS: usize = 4;
/// A card on which even the two shortest times of a frame differ by more than this share is busy with something else.
const QUIET: f64 = 0.03;
/// Less is no gain worth a change.
const WORTH: f64 = 0.03;
/// Below a tenth of the picture, a distance function costs next to nothing and stays silent.
const FIELD_WORTH: f64 = 0.10;
/// Side of the squares in which two pictures are compared, in pixels of a picture 1080 wide.
const SQUARE: usize = 24;
/// From this difference on, of 255, a square that has no noise is seen to be another one; one of four times the side from
/// half of it on.
const SEEN: f32 = 2.0;
/// A difference counts only from so many times the noise at its place on.
const BEYOND: f32 = 4.0;
/// So many times the samples have the pictures that are compared.
const FINER: u32 = 4;
/// Side of the patches in which grain is judged, in pixels of a picture 1080 wide: as large as a face on which one sees it.
const PATCH: usize = 96;
/// Grain up to here is not seen, root of the mean square in the worst patch, of 255. Judged at 1080 x 1920: 2.0 and 3.2
/// looked like many samples, 7.3 was plain grain in a soft shadow.
const GRAIN: f32 = 3.5;

pub const COMMANDS: &[Command] = &[Command {
    path: &["speed"],
    topic: "speed",
    summary: "Where frame time goes and what gains most (tries on a copy; leaves scene.json untouched).",
    usage: "rendom speed [--dry-run] [--budget TIME] [--quality draft|look|final|fast] [--scene FILE] [--time FILE]",
    args: &[
        Arg {
            name: "--dry-run",
            value: "",
            required: false,
            unit: "switch",
            default: "off",
            about: "Only list what would be tried; draws nothing.",
        },
        Arg {
            name: "--budget",
            value: "TIME",
            required: false,
            unit: "0.5s or 500ms per GPU frame",
            default: "none",
            about: "Find fixed clip samples fitting TIME without visible grain; leaves scene.json untouched and prints the exact render command.",
        },
        Arg {
            name: "--quality",
            value: "NAME",
            required: false,
            unit: "draft, look or final",
            default: Quality::FILM,
            about: "Quality to measure. Fast reports camera occlusion. The default final can take a few minutes.",
        },
        SCENE,
        TIME,
    ],
    example: Example {
        command: "rendom speed --dry-run",
        needs_gpu: false,
        expect: "data.would_try (change, command, trade-off). Without --dry-run: leaves scene.json untouched (tries changes on a copy), returns data.says (<=5 lines) and data.tried (every individually measured change).",
    },
    errors: &[
        ErrorDoc {
            code: "scene.missing",
            failure: Failure::NotFound,
            when: "Scene file not found.",
        },
        ErrorDoc {
            code: "quality.unknown",
            failure: Failure::Usage,
            when: "Quality is not draft, look, or final.",
        },
        ErrorDoc {
            code: "speed.budget",
            failure: Failure::Refused,
            when: "Unreachable without visible grain; answer names the reachable time.",
        },
        ErrorDoc {
            code: "speed.busy",
            failure: Failure::Conflict,
            when: "GPU busy with other work; retry when free.",
        },
    ],
    next: "Run the command in the last line, then ask again.",
    needs_gpu: true,
    run: Action::Json(run),
}];

fn run(rest: &[String]) -> Envelope {
    let command = &COMMANDS[0];
    match Words::read(command, rest) {
        Ok(words) => words.envelope(command.name(), answer(&words)),
        Err(error) => Envelope { command: command.name(), result: Err(error) },
    }
}

/// One change that somebody who makes a film can make.
struct Change {
    what: String,
    /// What makes it.
    command: String,
    /// What one gives away by it.
    loses: &'static str,
    scene: Scene,
}

impl Change {
    /// It changes how the picture is calculated, not what it shows: so it is asked which one is nearer to the truth.
    fn is_the_word(&self, old: &Scene) -> bool {
        self.scene.speed != old.speed
    }
}

fn name(text: &str) -> Name {
    Name::new(text).expect("a name of this file")
}

/// Every change this command knows for the scene. `written`: names of the objects that stand in the scene file
/// themselves and are not made from a part. `scene_flag`: ` --scene FILE` when the caller named one.
fn changes(scene: &Scene, written: &[&str], scene_flag: &str) -> Vec<Change> {
    let mut all = Vec::new();
    let mut add = |what: String, command: String, loses, change: &dyn Fn(&mut Scene)| {
        let mut other = scene.clone();
        change(&mut other);
        if other != *scene {
            all.push(Change {
                what,
                command: format!("rendom scene set {command}{scene_flag}"),
                loses,
                scene: other,
            });
        }
    };
    if scene.speed != Some(Speed::Auto) {
        add("speed auto".into(), "speed auto".into(), "nothing it should", &|s| s.speed = Some(Speed::Auto));
    }
    let moved = |track: String| scene.tracks.keys().any(|t| t.as_str() == track);
    // a value that a track moves is not turned off by setting it
    let mut value = |look: &Name, key: &'static str, what: String, loses| {
        if !moved(format!("{look}.{key}")) {
            add(what, format!("looks.{look}.values.{key} 0"), loses, &|s| {
                if let Some(look) = s.looks.get_mut(look) {
                    look.values.insert(name(key), vec![0.0]);
                }
            });
        }
    };
    let own = |look: &rendom_scene::Look, key: &str, without: f32| {
        look.values.iter().find(|v| v.0.as_str() == key).and_then(|v| v.1.first().copied()).unwrap_or(without)
    };
    for (look_name, look) in &scene.looks {
        match look.kind.as_str() {
            "light.small" | "light.spot" | "light.rim" if own(look, "strength", 1.0) > 0.0 => {
                value(look_name, "strength", format!("the light {look_name} off"), "its light");
                if look.kind.as_str() == "light.spot" && own(look, "beam", 1.0) > 0.0 {
                    value(look_name, "beam", format!("no beam of {look_name} in the fog"), "the beam");
                }
            }
            "air.fog" => {
                if own(look, "shafts", 0.0) > 0.0 {
                    value(look_name, "shafts", "no dark shafts in the fog".into(), "the shafts");
                }
                if own(look, "bands", 0.0) > 0.0 {
                    value(look_name, "bands", "no banks of fog high up".into(), "the banks");
                }
            }
            _ => {}
        }
    }
    let object = |object_name: &Name, change: fn(&mut rendom_scene::Object)| {
        let object_name = object_name.clone();
        move |s: &mut Scene| s.objects.iter_mut().filter(|o| o.name == object_name).for_each(change)
    };
    let here = scene.objects.iter().filter(|o| o.casts && written.contains(&o.name.as_str()));
    let rows = |o: &rendom_scene::Object| match &o.build {
        Build::Pieces { .. } => o.pieces().map_or(0, |(table, _)| table.rows()),
        _ => 0,
    };
    let is_pane = |o: &rendom_scene::Object| {
        scene.looks.get(&o.look).is_some_and(|look| look.kind.as_str() == "material.pane")
    };
    let mut tables: Vec<_> = here.clone().filter(|o| !is_pane(o)).map(|o| (rows(o), o)).filter(|o| o.0 >= 500).collect();
    tables.sort_by_key(|(rows, _)| std::cmp::Reverse(*rows));
    let quiet: fn(&mut rendom_scene::Object) = |o| o.casts = false;
    for o in here.filter(|o| is_pane(o)) {
        let what = format!("the windows {} glow but light nothing", o.name);
        add(what, format!("{}.casts false", o.name), "their light on what is near", &object(&o.name, quiet));
    }
    for (rows, o) in tables.into_iter().take(3) {
        let what = format!("no shadow from the {rows} pieces of {}", o.name);
        add(what, format!("{}.casts false", o.name), "its shadow", &object(&o.name, quiet));
    }
    let finish = scene.looks.iter().find(|l| l.1.kind.as_str() == "picture.finish");
    let bounces = finish.map_or(2.0, |(_, look)| own(look, "bounces", 2.0));
    if let Some((look_name, _)) = finish
        && bounces >= 2.0
    {
        let less = bounces - 1.0;
        let what = format!("one bounce of light less, {less} and not {bounces}");
        add(what, format!("looks.{look_name}.values.bounces {less}"), "some light in deep corners", &|s| {
            if let Some(look) = s.looks.get_mut(look_name) {
                look.values.insert(name("bounces"), vec![less]);
            }
        });
    }
    all
}

/// The passes of a frame in words.
fn part_of(pass: &str) -> &'static str {
    match pass {
        "ask" | "shadow" | "lamps" => "shadows and lamps",
        "camera" | "trace" | "unlit" | "place" | "build" | "move" | "fill" | "lean"
        | "read stored" | "place landed" | "build landed" | "place unlit" | "build unlit" => "finding what is seen",
        "air" | "shade" | "picture.fog" => "fog",
        "light" | "join" | "recall" | "bake.start" | "bake.sum" => "light on things",
        _ if pass.starts_with("surface.") => "surfaces",
        _ => "finishing the picture",
    }
}

/// Shares of the time by what it is spent on, the largest first.
fn shares(passes: &BTreeMap<String, f64>) -> Vec<(&'static str, f64)> {
    let all: f64 = passes.values().sum();
    let mut parts: BTreeMap<&'static str, f64> = BTreeMap::new();
    for (pass, ms) in passes {
        *parts.entry(part_of(pass)).or_default() += ms / all.max(1e-9);
    }
    let mut parts: Vec<_> = parts.into_iter().collect();
    parts.sort_by(|a, b| b.1.total_cmp(&a.1));
    parts
}

/// The frames that the shots of the scene cover. The time file may belong to a longer film.
fn covered(scene: &Scene, time: &FilmTime) -> Result<Vec<u32>, Error> {
    let total = total_frames(time)?;
    let mut frames = Vec::new();
    for shot in &scene.shots {
        let [from, to] = [&shot.from, &shot.to].map(|when| when.resolve(&time.strikes));
        let (from, to) = (from?, to?);
        let inside = |frame: &u32| {
            let tick = time.rate.frame_to_tick(i64::from(*frame));
            tick >= from && tick < to
        };
        let near = |tick| u32::try_from(time.rate.tick_to_frame(tick)).unwrap_or(0);
        frames.extend((near(from)..=near(to)).filter(inside).filter(|frame| *frame < total));
    }
    frames.sort_unstable();
    frames.dedup();
    if frames.is_empty() {
        return Err(Error::new(
            Failure::Refused,
            "clock.empty",
            "no shot of the scene covers a frame of the film",
            "rendom scene show names the shots, rendom clock show the length of the film",
        ));
    }
    Ok(frames)
}

/// `count` frames spread evenly over `covered`, chosen without a clock.
fn spread_frames(covered: &[u32], count: usize) -> Vec<u32> {
    let count = count.min(covered.len());
    let mut frames: Vec<u32> = (0..count)
        .map(|i| covered[(2 * i + 1) * covered.len() / (2 * count)])
        .collect();
    frames.sort_unstable();
    frames.dedup();
    frames
}

/// Frames that stand for all: of the probes sorted by their time, the middle one of each part of equal size.
fn stand_for_all(mut probes: Vec<(u32, f64)>, count: usize) -> Vec<u32> {
    probes.sort_by(|a, b| a.1.total_cmp(&b.1));
    let count = count.min(probes.len());
    let mut frames: Vec<u32> = (0..count).map(|i| probes[(2 * i + 1) * probes.len() / (2 * count)].0).collect();
    frames.sort_unstable();
    frames.dedup();
    frames
}

/// The two shortest of these times.
fn two_shortest(times: &[f64]) -> [f64; 2] {
    let mut times = times.to_vec();
    times.sort_by(f64::total_cmp);
    [times.first(), times.get(1).or(times.first())].map(|t| t.copied().unwrap_or(0.0))
}

fn shortest(times: &[f64]) -> f64 {
    two_shortest(times).iter().sum::<f64>() / 2.0
}

/// By what share the two shortest times differ.
fn apart_in_time(times: &[f64]) -> f64 {
    let [a, b] = two_shortest(times);
    (b - a) / a.max(1e-9)
}

/// A finished picture as means of squares, 0 to 255: single grains vanish in them, things do not.
struct Squares {
    across: usize,
    /// Red, green and blue of each square, row by row.
    means: Vec<[f32; 3]>,
}

/// A finished picture, 0 to 1, and its squares.
struct Picture {
    pixels: Vec<f32>,
    squares: Squares,
}

impl Picture {
    fn of(drawn: &Drawn) -> Self {
        let pixels = drawn.picture.pixels().as_f32().unwrap_or_default().to_vec();
        Self { pixels, squares: Squares::of(drawn) }
    }

    /// The patch where it differs most from the truth: by how much, of 255, and where, as shares of width and height.
    fn grain(&self, truth: &Self, [width, height]: [usize; 2]) -> (f32, [f32; 2]) {
        let channels = (self.pixels.len() / (width * height).max(1)).max(1);
        let side = (PATCH * width / 1080).clamp(1, width.min(height).max(1));
        let (across, down) = (width / side, height / side);
        let mut sums = vec![0.0f64; across * down];
        for (i, (a, b)) in self.pixels.iter().zip(&truth.pixels).enumerate() {
            let (x, y) = (i / channels % width / side, i / channels / width / side);
            if x < across && y < down {
                sums[y * across + x] += f64::from(a - b).powi(2);
            }
        }
        let worst = sums.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap_or((0, &0.0));
        let at = [(worst.0 % across) as f32 + 0.5, (worst.0 / across) as f32 + 0.5];
        let mean = worst.1 / (channels * side * side) as f64;
        (255.0 * mean.sqrt() as f32, [at[0] / across as f32, at[1] / down as f32])
    }

    /// Root of the mean square of the differences, of 255: what the eye takes for noise and error together.
    fn error(&self, truth: &Self) -> f32 {
        let sum: f64 = self.pixels.iter().zip(&truth.pixels).map(|(a, b)| f64::from(a - b).powi(2)).sum();
        255.0 * (sum / self.pixels.len().max(1) as f64).sqrt() as f32
    }
}

/// The place where two pictures differ most, against what noise alone does there.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Apart {
    /// Of 255.
    by: f32,
    noise: f32,
    /// Shares of width and height.
    at: [f32; 2],
    seen: bool,
}

impl Squares {
    fn of(drawn: &Drawn) -> Self {
        let size = drawn.picture.size();
        let (width, height) = (size.width as usize, size.height as usize);
        let side = (SQUARE * width / 1080).max(4);
        let (across, down) = (width / side, height / side);
        let mut means = vec![[0.0f32; 3]; across * down];
        if let Some(pixels) = drawn.picture.pixels().as_f32() {
            let channels = pixels.len() / (width * height).max(1);
            for y in 0..down * side {
                for x in 0..across * side {
                    let from = channels * (y * width + x);
                    let to = &mut means[y / side * across + x / side];
                    (0..3).for_each(|c| to[c] += pixels[from + c] * 255.0 / (side * side) as f32);
                }
            }
        }
        Self { across, means }
    }

    /// The same with four by four squares made one.
    fn larger(&self) -> Self {
        let (across, down) = (self.across / 4, self.means.len() / self.across.max(1) / 4);
        let mean = |i: usize| {
            let (x, y) = (i % across, i / across);
            let inside = (0..16).map(|k| self.means[(4 * y + k / 4) * self.across + 4 * x + k % 4]);
            inside.fold([0.0; 3], |sum, one| [0, 1, 2].map(|c| sum[c] + one[c] / 16.0))
        };
        Self { across, means: (0..across * down).map(mean).collect() }
    }

    /// For each square how far it lies from another picture: the most of the three colours.
    fn differences(&self, other: &Self) -> Vec<f32> {
        let most = |(a, b): (&[f32; 3], &[f32; 3])| (0..3).map(|c| (a[c] - b[c]).abs()).fold(0.0, f32::max);
        self.means.iter().zip(&other.means).map(most).collect()
    }

    /// Where `new` differs most from this picture. `noise` is a picture of the same with another number of samples; what
    /// it differs by, times `share`, is what the noise of two such pictures does, judged by the squares around each.
    fn apart(&self, new: &Self, noise: &Self, share: f32) -> Apart {
        let one = |old: &Self, new: &Self, noise: &Self, least: f32| {
            let (off, grain) = (old.differences(new), old.differences(noise));
            let (across, down) = (old.across as isize, (off.len() / old.across.max(1)) as isize);
            let around = |i: usize| {
                let (x, y) = (i as isize % across, i as isize / across);
                let near = (-2..=2).flat_map(|v| (-2..=2).map(move |u| (x + u, y + v)));
                let near = near.filter(|(x, y)| (0..across).contains(x) && (0..down).contains(y));
                let squares: Vec<f32> = near.map(|(x, y)| grain[(y * across + x) as usize].powi(2)).collect();
                share * (squares.iter().sum::<f32>() / squares.len() as f32).sqrt()
            };
            let all = off.iter().enumerate().map(|(i, by)| {
                let (noise, (x, y)) = (around(i), (i as isize % across, i as isize / across));
                let at = [(x as f32 + 0.5) / across as f32, (y as f32 + 0.5) / down as f32];
                (by / least.max(BEYOND * noise), Apart { by: *by, noise, at, seen: *by > least.max(BEYOND * noise) })
            });
            all.max_by(|a, b| a.0.total_cmp(&b.0)).unwrap_or_default()
        };
        let small = one(self, new, noise, SEEN);
        let large = one(&self.larger(), &new.larger(), &noise.larger(), 0.5 * SEEN);
        if large.0 > small.0 { large.1 } else { small.1 }
    }
}

/// Draws one frame by itself, as it is in the middle of a film: what a bake or the memory of the frame before saves is
/// saved here as well.
fn draw(renderer: &mut Renderer, frame: u32) -> Result<Drawn, Error> {
    let started = renderer.start(frame)?;
    renderer.finish(started)
}

/// What trying a change has brought.
struct Trial {
    /// Milliseconds a frame, before and after, over the tried frames.
    old: f64,
    new: f64,
    /// The largest share by which the old times of a frame differ among themselves.
    unrest: f64,
}

impl Trial {
    fn gain(&self) -> f64 {
        (self.old - self.new) / self.old.max(1e-9)
    }
}

/// What all trials have in common.
#[derive(Clone, Copy)]
struct Bench<'a> {
    gpu: &'a Device,
    time: &'a FilmTime,
    folder: &'a Path,
    quality: &'a Quality,
    frames: &'a [u32],
}

impl<'a> Bench<'a> {
    fn snapshot(&self, scene: &Scene) -> Result<rendom_scene::Snapshot, Error> {
        crate::load::snapshot(scene, self.time, self.folder, None)
    }

    fn renderer<'s>(&'s self, snapshot: &'s rendom_scene::Snapshot) -> Result<Renderer<'s>, Error> {
        let film = snapshot.film();
        let mut renderer = Renderer::new(self.gpu, film, self.quality)?;
        // two films side by side on one card; the memory of still light is no change that is tried here
        renderer.remember(0);
        Ok(renderer)
    }

    fn try_out(&self, old: &'a Scene, new: &'a Scene, turns: usize) -> Result<Trial, Error> {
        let (old, new) = (self.snapshot(old)?, self.snapshot(new)?);
        let (mut before, mut after) = (self.renderer(&old)?, self.renderer(&new)?);
        let mut trial = Trial { old: 0.0, new: 0.0, unrest: 0.0 };
        for frame in self.frames {
            draw(&mut before, *frame)?;
            draw(&mut after, *frame)?;
            let (mut olds, mut news) = (Vec::new(), Vec::new());
            // somebody else on the card makes single times longer, never shorter: when the two shortest agree, they count
            let mut unrest = f64::INFINITY;
            while olds.len() < turns || (unrest > QUIET && turns > 1 && olds.len() < 3 * turns) {
                olds.push(draw(&mut before, *frame)?.report.gpu_ms);
                news.push(draw(&mut after, *frame)?.report.gpu_ms);
                unrest = apart_in_time(&olds).max(apart_in_time(&news));
            }
            trial.unrest = trial.unrest.max(unrest);
            trial.old += shortest(&olds) / self.frames.len() as f64;
            trial.new += shortest(&news) / self.frames.len() as f64;
        }
        Ok(trial)
    }

    fn pictures(&self, scene: &'a Scene) -> Result<Vec<Picture>, Error> {
        let snapshot = self.snapshot(scene)?;
        let mut renderer = self.renderer(&snapshot)?;
        self.frames.iter().map(|frame| Ok(Picture::of(&draw(&mut renderer, *frame)?))).collect()
    }
}

/// How long the dearest of the frames takes with so many samples.
struct Cost {
    ms: f64,
    unrest: f64,
}

impl<'a> Bench<'a> {
    fn cost(&self, scene: &'a Scene) -> Result<Cost, Error> {
        let snapshot = self.snapshot(scene)?;
        let mut renderer = self.renderer(&snapshot)?;
        let mut cost = Cost { ms: 0.0, unrest: 0.0 };
        for frame in self.frames {
            draw(&mut renderer, *frame)?;
            let mut times = Vec::new();
            while times.len() < TURNS || (apart_in_time(&times) > QUIET && times.len() < 3 * TURNS) {
                times.push(draw(&mut renderer, *frame)?.report.gpu_ms);
            }
            cost.ms = cost.ms.max(shortest(&times));
            cost.unrest = cost.unrest.max(apart_in_time(&times));
        }
        Ok(cost)
    }
}

/// `0.5s` or `500ms`, in milliseconds.
fn fast_speed(bench: Bench<'_>, scene: &Scene) -> Result<Value, Error> {
    let snapshot = bench.snapshot(scene)?;
    let mut renderer = bench.renderer(&snapshot)?;
    let mut frames = Vec::new();
    for &frame in bench.frames {
        renderer.set_hidden_counts(false);
        draw(&mut renderer, frame)?;
        let mut probes = Vec::new();
        for _ in 0..TURNS {
            let drawn = draw(&mut renderer, frame)?;
            let readback: f64 = drawn.report.passes.iter()
                .filter(|pass| pass.name == "read back").map(|pass| pass.ms).sum();
            probes.push(drawn.report.gpu_ms - readback);
        }
        // Collect the counters in a separate frame so atomic updates and readback
        // do not enter any reported pass times.
        renderer.set_hidden_counts(true);
        draw(&mut renderer, frame)?;
        let counts = renderer.fast_hidden_counts().unwrap_or_default();
        frames.push(json!({"frame": frame, "gpu_ms": shortest(&probes), "hidden": counts}));
    }
    Ok(json!({
        "quality": "fast",
        "says": ["Camera occlusion counts for the sampled Fast frames"],
        "frames": frames,
    }))
}

fn budget_of(text: &str, usage: &str) -> Result<f64, Error> {
    let read = |number: &str, scale: f64| number.trim().parse::<f64>().ok().map(|n| n * scale);
    let ms = match text.strip_suffix("ms") {
        Some(number) => read(number, 1.0),
        None => text.strip_suffix('s').and_then(|number| read(number, 1000.0)),
    };
    ms.filter(|ms| ms.is_finite() && *ms > 0.0).ok_or_else(|| {
        Error::new(Failure::Usage, "cli.usage", format!("--budget \"{text}\" is no time for a frame"), format!("write 0.5s or 500ms: {usage}"))
    })
}

/// The samples to try next so that grain falls to what is not seen: it falls with the root of their number.
fn enough(samples: u32, grain: f32) -> u32 {
    let needed = (f64::from(samples) * f64::from(grain / GRAIN).powi(2)).ceil();
    (needed as u32).max(samples + 1)
}

/// The samples that fit into the time, from two costs: a part of a frame costs the same with any number.
fn fitting(budget: f64, few: (u32, f64), many: (u32, f64)) -> u32 {
    let each = (many.1 - few.1) / f64::from(many.0 - few.0).max(1.0);
    let fixed = many.1 - each * f64::from(many.0);
    let fit = ((budget - fixed) / each.max(1e-9)).floor();
    fit.clamp(1.0, f64::from(many.0 - 1)) as u32
}

fn sample_words(samples: u32) -> String {
    if samples == 1 { "1 sample".into() } else { format!("{samples} samples") }
}

fn told_seconds(ms: f64) -> String {
    format!("{:.2} s", ms / 1000.0)
}

/// The refusal error when a frame time budget cannot be met without visible grain.
#[allow(clippy::too_many_arguments)]
fn budget_refused(
    budget: f64,
    now: f64,
    ms: f64,
    samples: u32,
    full: u32,
    first: (f32, [f32; 2]),
    enough_samples: u32,
    seen: (f32, [f32; 2]),
    lowest: f64,
    render_cmd: String,
) -> Error {
    let why = match ms > budget {
        true => format!("even 1 sample takes {}", told_seconds(ms)),
        false => format!(
            "{} would fit, with grain of {:.1} of 255 at {}, and from {GRAIN} on one sees it",
            sample_words(samples),
            first.0,
            place(first.1)
        ),
    };
    let reach = match (enough_samples == full, seen.0 > GRAIN) {
        (true, true) => format!(
            "nothing can be lowered unseen ({} already have grain {:.1} of 255 at {}): {} stays",
            sample_words(full),
            seen.0,
            place(seen.1),
            told_seconds(now)
        ),
        (true, false) => format!("nothing can be lowered unseen: {} stays", told_seconds(now)),
        (false, _) => format!(
            "{} can be reached, with {} and not {full}",
            told_seconds(lowest),
            sample_words(enough_samples)
        ),
    };
    Error::new(
        Failure::Refused,
        "speed.budget",
        format!("{} for a frame cannot be kept: {why}; {reach}", told_seconds(budget)),
        format!("{render_cmd}; rendom speed without --budget names what else takes the time"),
    )
}

/// Finds the samples for a time. The times are of the dearest frame, so all others take less.
fn keep_to(budget: f64, bench: Bench, scene: &Scene, named: &str, words: &Words) -> Answer {
    let full = bench.quality.samples;
    let with = |samples: u32| Quality { samples, ..bench.quality.clone() };
    let busy = |unrest: f64| {
        let message = format!("the card is busy: even its two shortest times for a frame lie {} apart", percent(unrest));
        Error::new(Failure::Conflict, "speed.busy", message, "ask again when nobody else draws")
    };
    let cost = |samples: u32| -> Result<f64, Error> {
        let cost = Bench { quality: &with(samples), ..bench }.cost(scene)?;
        log("speed", format!("{}: {:.0} ms for the dearest frame", sample_words(samples), cost.ms));
        if cost.unrest > QUIET { Err(busy(cost.unrest)) } else { Ok(cost.ms) }
    };
    let clock = words.get("--time").map_or(String::new(), |time| format!(" --time {}", shown(Path::new(time))));
    let render = |samples: u32| {
        format!("rendom render {named} --scene {}{clock}{}", shown(&words.scene()), samples_words(named, samples))
    };
    let now = cost(full)?;
    if now <= budget || full < 2 {
        let says = vec![format!(
            "the dearest frame takes {} at {named}, inside {} already; nothing is lowered",
            told_seconds(now),
            told_seconds(budget)
        )];
        return Ok((json!({"says": says, "quality": named, "samples": full, "ms_before": now, "ms_after": now, "frames_tried": bench.frames}), vec![render(full)]));
    }
    let truth = Bench { quality: &with(FINER * full), ..bench }.pictures(scene)?;
    let grain = |samples: u32| -> Result<(f32, [f32; 2]), Error> {
        let pictures = Bench { quality: &with(samples), ..bench }.pictures(scene)?;
        let each = pictures.iter().zip(&truth).map(|(one, truth)| one.grain(truth, bench.quality.size.map(|n| n as usize)));
        let worst = each.max_by(|a, b| a.0.total_cmp(&b.0)).unwrap_or_default();
        log("speed", format!("{}: grain {:.1} of 255 at {}", sample_words(samples), worst.0, place(worst.1)));
        Ok(worst)
    };
    let few = (full / 4).max(1);
    let few = (few, cost(few)?);
    let mut samples = fitting(budget, few, (full, now));
    let mut ms = cost(samples)?;
    while ms > budget && samples > 1 {
        samples -= (samples / 10).max(1);
        ms = cost(samples)?;
    }
    let first = grain(samples)?;
    if ms <= budget && first.0 <= GRAIN {
        let says = vec![
            format!(
                "{} for the dearest frame and not {}: {} and not {full}, nothing else is lowered",
                told_seconds(ms),
                told_seconds(now),
                sample_words(samples)
            ),
            format!("one does not see it: grain {:.1} of 255 at the worst place, {}; from {GRAIN} on one would", first.0, place(first.1)),
            format!("do it: {}", render(samples)),
        ];
        let data = json!({"says": says, "quality": named, "samples": samples, "samples_before": full, "ms_before": now, "ms_after": ms,
            "grain_of_255": first.0, "at": place(first.1), "frames_tried": bench.frames});
        return Ok((data, vec![render(samples)]));
    }
    // the fewest samples without grain one sees, and their time
    let (mut enough_samples, mut seen) = (samples, first);
    while seen.0 > GRAIN && enough_samples < full {
        enough_samples = enough(enough_samples, seen.0).min(full);
        seen = grain(enough_samples)?;
    }
    let lowest = if enough_samples == full {
        now
    } else if enough_samples == samples {
        ms
    } else {
        cost(enough_samples)?
    };
    Err(budget_refused(budget, now, ms, samples, full, first, enough_samples, seen, lowest, render(enough_samples)))
}

/// Human-readable summary of a picture difference for stderr progress logs.
fn format_apart(apart: Apart) -> String {
    format!(
        "diff {:.2}/255, noise {:.2}/255 at {}, seen={}",
        apart.by,
        apart.noise,
        place(apart.at),
        apart.seen
    )
}

/// Rough wall-time estimate (ms) for `rendom speed` given an estimated single-frame GPU time at target quality.
fn estimate_speed_ms(frame_ms: f64, frames: usize, change_count: usize, has_field: bool) -> f64 {
    let finalists = FINALISTS.min(change_count);
    let draws = (4 + FINER as usize) * frames
        + 4 * change_count
        + 2 * frames * (1 + TURNS) * finalists
        + FINER as usize * frames * finalists
        + usize::from(has_field) * 2 * frames * (1 + TURNS);
    frame_ms.max(0.0) * draws as f64
}

/// Hours, minutes or seconds, whatever one says.
fn long(ms: f64) -> String {
    let s = ms / 1000.0;
    match s {
        s if s >= 5400.0 => format!("{:.1} h", s / 3600.0),
        s if s >= 90.0 => format!("{:.0} min", s / 60.0),
        s => format!("{s:.0} s"),
    }
}

/// What the picture has to do with a change that does it no harm.
fn unharmed(errors: Option<[f32; 2]>) -> String {
    match errors {
        Some([old, new]) => format!("the picture comes nearer to the truth, error {new:.1} and not {old:.1} of 255"),
        None => "one does not see it".into(),
    }
}

/// A place in the picture in words.
fn place(at: [f32; 2]) -> String {
    format!("{:.0} % across, {:.0} % down", 100.0 * at[0], 100.0 * at[1])
}

fn percent(share: f64) -> String {
    format!("{:.0} %", 100.0 * share)
}

fn answer(words: &Words) -> Answer {
    words.exactly::<0>("no words but flags")?;
    let path = words.scene();
    let strikes = words.strikes()?;
    let loaded = load::scene(&path, || Ok(strikes.clone()))?;
    let scene = &loaded.scene;
    let time = film_time(&path, words.get("--time").map(Path::new), words.usage, scene)?;
    if let Some(error) = Error::all(scene.check_time(&time)) {
        return Err(error);
    }
    let named = words.get("--quality").unwrap_or(Quality::FILM);
    let quality = resolve_quality(Some(named), None)?;
    if !matches!(quality.way, Way::Full | Way::Fast) {
        return Err(Error::new(
            Failure::Usage,
            "quality.unknown",
            format!("\"{named}\" has no light that could be made quicker"),
            "ask for the quality the film is finished in; --quality may be left out for that",
        ));
    }
    let budget = words.get("--budget").map(|text| budget_of(text, words.usage)).transpose()?;
    if quality.way == Way::Fast {
        if budget.is_some() {
            return Err(Error::new(
                Failure::Usage, "cli.usage", "Fast uses a fixed sample count",
                "omit --budget to measure Fast camera occlusion",
            ));
        }
        let frames = spread_frames(&covered(scene, &time)?, TRIED);
        if words.has("--dry-run") {
            return Ok((json!({"quality": named, "dry_run": true, "frames_tried": frames}), vec![]));
        }
        let folder = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let gpu = open_gpu()?;
        let quality = quality.for_frame(scene.frame);
        let bench = Bench { gpu: &gpu, time: &time, folder, quality: &quality, frames: &frames };
        return Ok((fast_speed(bench, scene)?, vec![]));
    }
    let laid = load::Laid::read(&path, &strikes)?;
    let written: Vec<&str> =
        laid.written["objects"].as_array().into_iter().flatten().filter_map(|o| o["name"].as_str()).collect();
    let scene_flag = words
        .get("--scene")
        .map_or(String::new(), |file| format!(" --scene {}", shown(Path::new(file))));
    let changes = changes(scene, &written, &scene_flag);
    let folder = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let covered = covered(scene, &time)?;
    let idle = idle(scene);
    let kept_off = covered.iter().find_map(|frame| {
        let tick = time.rate.frame_to_tick(i64::from(*frame));
        let state = rendom_scene::state_at(scene, &time.strikes, tick).ok()?;
        focus_off(scene, &time.strikes, folder, &state, true)
    });
    let style = if !idle.is_empty() {
        Some(format!(
            "the style of this film needs all pixels drawn alike: {} do nothing here",
            idle.join(" and ")
        ))
    } else {
        kept_off.map(str::to_owned)
    };
    let total = covered.len() as u32;
    if words.has("--dry-run") {
        if let Some(budget) = budget {
            let frames = spread_frames(&covered, BUDGET_FRAMES);
            let data = json!({
                "dry_run": true,
                "budget_ms": budget,
                "frames_would_try": frames,
                "quality": named,
                "samples_before": quality.samples,
            });
            return Ok((data, vec![words.again("speed", "--dry-run")]));
        }
        let list: Vec<Value> = changes
            .iter()
            .map(|c| json!({"change": c.what, "command": c.command, "loses": c.loses}))
            .collect();
        let measured = 2 * TRIED * (1 + TURNS) * FINALISTS.min(changes.len());
        let field_draws = usize::from(without_the_field_plain(scene).is_some()) * 2 * TRIED * (1 + TURNS);
        let pictures = PROBES.min(total) as usize
            + (4 + FINER as usize) * TRIED
            + 4 * changes.len()
            + measured
            + field_draws
            + FINER as usize * TRIED * FINALISTS.min(changes.len());
        let mut data = json!({"dry_run": true, "would_try": list, "pictures": pictures, "quality": named});
        if let Some(style) = style {
            data["note"] = json!(style);
        }
        return Ok((data, vec![words.again("speed", "--dry-run")]));
    }

    let gpu = open_gpu()?;
    if let Some(budget) = budget {
        // fixed spread across the clip, chosen without a clock so repeated runs judge the same frames
        let frames = spread_frames(&covered, BUDGET_FRAMES);
        log("speed", format!("frames {frames:?} stand for {total} (fixed spread)"));
        let bench = Bench { gpu: &gpu, time: &time, folder, quality: &quality, frames: &frames };
        return keep_to(budget, bench, scene, named, words);
    }

    // a rough look at the whole film
    let rough = resolve_quality(Some(Quality::DEFAULT), Some(8))?;
    let spread = spread_frames(&covered, PROBES as usize);
    let bench = Bench { gpu: &gpu, time: &time, folder, quality: &rough, frames: &spread };
    let snapshot = bench.snapshot(scene)?;
    let mut probe = bench.renderer(&snapshot)?;
    draw(&mut probe, spread[0])?;
    let mut probes = Vec::new();
    for frame in &spread {
        probes.push((*frame, draw(&mut probe, *frame)?.report.gpu_ms));
    }
    drop(probe);
    let frames = stand_for_all(probes.clone(), TRIED);
    let chosen_rough = frames
        .iter()
        .map(|f| probes.iter().find(|p| p.0 == *f).map_or(0.0, |p| p.1))
        .sum::<f64>()
        / frames.len().max(1) as f64;
    let rough_px = f64::from(rough.size[0]) * f64::from(rough.size[1]);
    let target_px = f64::from(quality.size[0]) * f64::from(quality.size[1]);
    let est_frame_ms = chosen_rough
        * (target_px / rough_px.max(1.0))
        * (f64::from(quality.samples) / f64::from(rough.samples.max(1)));
    let est_ms = estimate_speed_ms(est_frame_ms, frames.len(), changes.len(), without_the_field_plain(scene).is_some());
    log(
        "speed",
        format!(
            "frames {frames:?} stand for {total}; {} changes to try (est. ~{})",
            changes.len(),
            long(est_ms)
        ),
    );

    // the film as it is: its passes, and how much its noise alone moves the picture
    let bench = Bench { gpu: &gpu, time: &time, folder, quality: &quality, frames: &frames };
    let (mut passes, mut now, mut grain) = (BTreeMap::<String, f64>::new(), 0.0, Vec::new());
    {
        let mut plain = bench.renderer(&snapshot)?;
        for frame in &frames {
            grain.push(Picture::of(&draw(&mut plain, *frame)?));
            let again = [draw(&mut plain, *frame)?, draw(&mut plain, *frame)?, draw(&mut plain, *frame)?];
            let times = again.each_ref().map(|d| d.report.gpu_ms);
            now += shortest(&times) / frames.len() as f64;
            let calm = again.iter().min_by(|a, b| a.report.gpu_ms.total_cmp(&b.report.gpu_ms));
            for pass in calm.iter().flat_map(|d| &d.report.passes) {
                *passes.entry(pass.name.clone()).or_default() += pass.ms / frames.len() as f64;
            }
        }
    }
    let fine = Quality { samples: FINER * quality.samples, ..quality.clone() };
    let finer = Bench { quality: &fine, ..bench };
    let old_pictures = finer.pictures(scene)?;
    // A quarter of the fine samples are the coarse ones. From that follows how far two fine pictures lie apart by noise.
    let share = (2.0 / (FINER as f32 - 1.0)).sqrt();
    // all of them once on the middle frame, then the best ones properly
    let middle = frames.len() / 2;
    let short = Bench { frames: &frames[middle..=middle], ..bench };
    let mut brief = Vec::new();
    for change in &changes {
        let trial = short.try_out(scene, &change.scene, 1)?;
        log("speed", format!("{}: about {} less", change.what, percent(trial.gain())));
        brief.push((change, trial));
    }
    brief.sort_by(|a, b| b.1.gain().total_cmp(&a.1.gain()));
    let left: Vec<Value> = brief
        .iter()
        .skip(FINALISTS)
        .map(|(c, t)| json!({"change": c.what, "command": c.command, "about_gain_share": t.gain()}))
        .collect();
    let mut tried = Vec::new();
    for (change, _) in brief.iter().take(FINALISTS) {
        let trial = bench.try_out(scene, &change.scene, TURNS)?;
        let mut errors = None;
        let new_pictures = if change.is_the_word(scene) {
            // the fine picture without the word stands for the truth
            let new = bench.pictures(&change.scene)?;
            let mean = |of: &[Picture]| {
                let all = of.iter().zip(&old_pictures).map(|(one, truth)| one.error(truth));
                all.sum::<f32>() / of.len().max(1) as f32
            };
            errors = Some([mean(&grain), mean(&new)]);
            new
        } else {
            finer.pictures(&change.scene)?
        };
        let each = old_pictures.iter().zip(&new_pictures).zip(&grain);
        let each = each.map(|((old, new), grain)| old.squares.apart(&new.squares, &grain.squares, share));
        let apart = each.max_by(|a, b| {
            (a.seen, a.by - a.noise).partial_cmp(&(b.seen, b.by - b.noise)).unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut apart = apart.unwrap_or_default();
        if let Some([old, new]) = errors {
            apart.seen = new > old;
        }
        log("speed", format!("{}: {} less, {}", change.what, percent(trial.gain()), format_apart(apart)));
        tried.push((*change, trial, apart, errors));
    }
    let field = without_the_field(scene, &time, folder);
    let field = field.as_ref().map(|without| bench.try_out(scene, without, TURNS)).transpose()?;
    if let Some(trial) = &field {
        log("speed", format!("without the distance function: {} less", percent(trial.gain())));
    }
    let unrest = tried.iter().map(|t| &t.1).chain(&field).map(|t| t.unrest).fold(0.0, f64::max);
    let quiet = unrest <= QUIET;
    tried.sort_by(|a, b| b.1.gain().total_cmp(&a.1.gain()));

    let of_probe = |frame: &u32| probes.iter().find(|p| p.0 == *frame).map_or(0.0, |p| p.1);
    let mean = probes.iter().map(|p| p.1).sum::<f64>() / probes.len() as f64;
    let chosen = frames.iter().map(of_probe).sum::<f64>() / frames.len() as f64;
    let a_frame = now * mean / chosen.max(1e-9);
    let (says, next) = summarize_speed(
        a_frame,
        named,
        total,
        &passes,
        &tried,
        changes.len(),
        field.as_ref(),
        quiet,
        unrest,
        style.as_deref(),
    );
    let list: Vec<Value> = tried
        .iter()
        .map(|(change, trial, apart, errors)| {
            let mut one = json!({"change": change.what, "command": change.command, "loses": change.loses,
                "ms_before": trial.old, "ms_after": trial.new, "gain_share": trial.gain(),
                "seen": apart.seen, "largest_difference_of_255": apart.by, "noise_there_of_255": apart.noise, "at": place(apart.at)});
            if let Some([old, new]) = errors {
                one["error_before_of_255"] = json!(old);
                one["error_after_of_255"] = json!(new);
            }
            one
        })
        .collect();
    let mut data = json!({
        "says": says, "quality": named, "frames_tried": frames, "ms_a_frame": a_frame, "quiet": quiet,
        "unrest_share": unrest, "passes_ms": passes, "tried": list, "tried_in_short": left,
    });
    if let Some(style) = style {
        data["note"] = json!(style);
    }
    if let Some(trial) = &field {
        data["distance_function"] = json!({"ms_with": trial.old, "ms_without": trial.new, "gain_share_at_most": trial.gain()});
    }
    Ok((data, next))
}

/// Builds the at-most-five-line summary and next command for `rendom speed`.
#[allow(clippy::too_many_arguments)]
fn summarize_speed(
    a_frame: f64,
    named: &str,
    total: u32,
    passes: &BTreeMap<String, f64>,
    tried: &[(&Change, Trial, Apart, Option<[f32; 2]>)],
    change_count: usize,
    field: Option<&Trial>,
    quiet: bool,
    unrest: f64,
    style: Option<&str>,
) -> (Vec<String>, Vec<String>) {
    let spent: Vec<String> = shares(passes).iter().map(|(part, share)| format!("{part} {}", percent(*share))).collect();
    let about = |t: &(&Change, Trial, Apart, Option<[f32; 2]>)| {
        format!("{}, {:.0} ms ({}) less", t.0.what, t.1.old - t.1.new, percent(t.1.gain()))
    };
    let unseen = tried.iter().find(|t| !t.2.seen && t.1.gain() >= WORTH);
    let most = tried.iter().find(|t| t.1.gain() >= WORTH);
    let mut says = vec![
        format!("{a_frame:.0} ms a frame at {named}, {total} frames: {} on the card", long(a_frame * f64::from(total))),
        spent.join(", "),
    ];
    let mut next = Vec::new();
    // it says so only where it costs at least a tenth of the picture and nothing else it knows gains more
    let most_gain = most.map_or(WORTH, |t| t.1.gain());
    let field_first = field.filter(|t| quiet && t.gain() >= FIELD_WORTH && t.gain() > most_gain);
    if let Some(t) = field_first {
        says.push(field_words(t));
    }
    let do_cmd = |command: &str| format!("{command} --by NAME");
    if quiet && field_first.is_some() && most.is_some_and(|t| t.2.seen) {
        // the line for what one sees gives way to the one above
        if let Some(t) = unseen {
            let cmd = do_cmd(&t.0.command);
            says.push(format!("gains most without harm: {}; {}", about(t), unharmed(t.3)));
            says.push(format!("do it: {cmd}"));
            next.push(cmd);
        }
    } else if quiet {
        says.push(match most {
            Some(t) if t.2.seen => format!("gains most: {}; side by side one sees it, most at {}", about(t), place(t.2.at)),
            Some(t) => format!("gains most: {}; {}", about(t), unharmed(t.3)),
            None if change_count == 0 => "no change it knows applies to this scene".into(),
            None => format!("none of the {change_count} changes it knows gains {} or more", percent(WORTH)),
        });
        if most.is_some_and(|t| t.2.seen) {
            says.push(match unseen {
                Some(t) => format!("gains most without harm: {}; {}", about(t), unharmed(t.3)),
                None => "nothing else it knows gains time without being seen".into(),
            });
        }
        if let Some(t) = unseen {
            let cmd = do_cmd(&t.0.command);
            next.push(cmd.clone());
            says.push(format!("do it: {cmd}"));
        } else if let Some(t) = most {
            says.push(format!("if you can do without it: {}", do_cmd(&t.0.command)));
        }
    } else {
        says.push(format!("the card is busy: even its two shortest times for a frame lie {} apart. No promise is made; ask again when it is free", percent(unrest)));
    }
    if let Some(style) = style
        && says.len() < 5
    {
        says.push(style.to_owned());
    }
    (says, next)
}

/// Does any operator in the scene ask the film's own distance field (e.g. `follow`/`attract` on `film`)?
fn asks_film_field(scene: &Scene) -> bool {
    let known = rendom_motion::evaluate::known_operators();
    scene.objects.iter().any(|object| {
        let nodes = match &object.build {
            Build::Solid { operators, .. }
            | Build::Pieces { operators, .. }
            | Build::Points { operators, .. }
            | Build::Letters { operators, .. }
            | Build::Mesh { operators, .. }
            | Build::Copies { operators, .. }
            | Build::Field { operators, .. } => &operators.nodes[..],
            Build::Plane | Build::Volume { .. } | Build::Water { .. } => &[],
        };
        nodes.iter().any(|node| known.iter().any(|op| op.name == node.operator && op.asks_field(node)))
    })
}

/// The scene without the distance function of the film, when no motion operator requires it.
fn without_the_field_plain(scene: &Scene) -> Option<Scene> {
    scene.film.distance.as_ref()?;
    if asks_film_field(scene) {
        return None;
    }
    let mut without = scene.clone();
    without.film.distance = None;
    Some(without)
}

/// The scene without the distance function of the film. Its things are not there then, so this says what they cost at
/// most, and is no change to make. Skipped when an operator or a stored simulation bake depends on `film.distance`.
fn without_the_field(scene: &Scene, time: &FilmTime, folder: &Path) -> Option<Scene> {
    let without = without_the_field_plain(scene)?;
    if rendom_sim::open(&without, time, folder).is_err() {
        return None;
    }
    Some(without)
}

/// A diagnostic shared by scene check and rendering.
pub(crate) fn solid_field_warning(scene: &Scene, scene_path: &Path) -> Option<Error> {
    let names = scene.objects.iter().chain(scene.model_objects())
        .filter(|o| matches!(o.build, Build::Field { .. }))
        .map(|o| o.name.as_str())
        .collect::<std::collections::BTreeSet<_>>();
    if names.is_empty() {
        return None;
    }
    let scene_flag = if scene_path == Path::new("scene.json") {
        String::new()
    } else {
        format!(" --scene {}", crate::commands::words::quoted(&shown(scene_path)))
    };
    Some(Error::new(
        Failure::Refused,
        "scene.solid_distance",
        format!("Solid distance forms: {}.", names.into_iter().collect::<Vec<_>>().join(", ")),
        format!("rendom bake scene{scene_flag}"),
    ))
}

/// One line with the names and the measured upper bound when trace and shadow were timed.
pub(crate) fn field_note(
    scene: &Scene,
    scene_path: &Path,
    trace_shadow_ms: f64,
    total_gpu_ms: f64,
    frame_count: u64,
) -> Option<String> {
    let warning = solid_field_warning(scene, scene_path)?;
    let timing = if total_gpu_ms > 0.0 && trace_shadow_ms > 0.0 {
        let share = percent((trace_shadow_ms / total_gpu_ms).clamp(0.0, 1.0));
        let ms_text = if frame_count > 1 {
            let frames = frame_count as f64;
            format!("{:.0} of {:.0} ms a frame in trace and shadow", trace_shadow_ms / frames, total_gpu_ms / frames)
        } else {
            format!("{trace_shadow_ms:.0} of {total_gpu_ms:.0} ms in trace and shadow")
        };
        format!(" At most {share} of card time ({ms_text}).")
    } else {
        String::new()
    };
    Some(format!("{}{timing} {}", warning.message, warning.next))
}

fn field_words(trial: &Trial) -> String {
    format!(
        "distance function takes at most {:.0} ms ({}) ({:.0} ms with it, {:.0} ms without); \
         bake solid forms to models (rendom bake scene), keep only what is faster or flows",
        trial.old - trial.new,
        percent(trial.gain()),
        trial.old,
        trial.new,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scene(more: Value) -> Scene {
        let mut scene = json!({"schema": "rendom.scene/1", "name": "t", "frame": [9, 16], "seed": 1, "shots": [],
            "objects": [{"name": "window", "class": "window", "size": [1, 1, 1], "at": [0, 0, 0], "look": "pane"}],
            "looks": {"pane": {"kind": "material.pane"}, "lamp": {"kind": "light.small"},
                "off": {"kind": "light.spot", "values": {"strength": 0}},
                "fog": {"kind": "air.fog", "values": {"shafts": 2}}, "end": {"kind": "picture.finish"}}});
        for (key, value) in more.as_object().unwrap() {
            scene[key] = value.clone();
        }
        serde_json::from_value(scene).unwrap()
    }

    #[test]
    fn it_knows_what_can_be_changed_and_leaves_out_what_would_change_nothing() {
        let commands = |scene: &Scene, written: &[&str]| -> Vec<String> {
            changes(scene, written, "").iter().map(|c| c.command.replace("rendom scene set ", "")).collect()
        };
        let all = commands(&scene(json!({})), &["window"]);
        let expected = ["speed auto", "looks.fog.values.shafts 0", "looks.lamp.values.strength 0", "window.casts false", "looks.end.values.bounces 1"];
        assert_eq!(all, expected);
        // a track would win over the value, a made object has no name in the file, and the word is there already
        let track = json!({"lamp.strength": [{"at": 0, "value": 1}]});
        let less = commands(&scene(json!({"speed": "auto", "tracks": track})), &[]);
        assert_eq!(less, ["looks.fog.values.shafts 0", "looks.end.values.bounces 1"]);
    }

    #[test]
    fn a_budget_reads_times_and_finds_samples() {
        assert_eq!(budget_of("0.5s", "").unwrap(), 500.0);
        assert_eq!(budget_of("250ms", "").unwrap(), 250.0);
        for wrong in ["0.5", "s", "-1s", "0ms", "half"] {
            assert_eq!(budget_of(wrong, "").unwrap_err().code, "cli.usage", "{wrong}");
        }
        // 100 ms stay, 25 more for each sample
        assert_eq!(fitting(500.0, (8, 300.0), (32, 900.0)), 16);
        assert_eq!(fitting(50.0, (8, 300.0), (32, 900.0)), 1);
        assert_eq!(fitting(899.0, (8, 300.0), (32, 900.0)), 31);
        // twice the grain that may be needs four times the samples
        assert_eq!(enough(8, 2.0 * GRAIN), 32);
        assert_eq!(enough(8, 1.001 * GRAIN), 9);
    }

    #[test]
    fn grain_is_judged_at_the_worst_place_and_not_in_the_mean() {
        let picture = |f: &dyn Fn(usize, usize) -> f32| Picture {
            pixels: (0..216 * 384 * 3).map(|i| f(i / 3 % 216, i / 3 / 216)).collect(),
            squares: Squares { across: 1, means: vec![] },
        };
        // a tenth of the size of a final: patches of 19 pixels
        let truth = picture(&|_, _| 0.5);
        let grain = |x: usize, y: usize, of: f32| if (x + y) % 2 == 0 { of / 255.0 } else { -of / 255.0 };
        let corner = picture(&|x, y| 0.5 + if x < 19 && y < 19 { grain(x, y, 7.0) } else { 0.0 });
        let (worst, at) = corner.grain(&truth, [216, 384]);
        assert!((worst - 7.0).abs() < 0.01 && at[0] < 0.1 && at[1] < 0.1, "{worst} {at:?}");
        assert!(corner.error(&truth) < 0.5 && worst > GRAIN, "the mean would have let it pass");
        assert_eq!(truth.grain(&truth, [216, 384]).0, 0.0);
    }

    #[test]
    fn frames_stand_for_dear_and_cheap_ones() {
        let probes = (0..12).map(|i| (i * 10, f64::from((i * 5) % 12))).collect();
        assert_eq!(stand_for_all(probes, 3).len(), 3);
        assert_eq!(stand_for_all(vec![(7, 1.0)], 3), [7]);
        let sorted: Vec<(u32, f64)> = (0..12).map(|i| (i, f64::from(i))).collect();
        assert_eq!(stand_for_all(sorted, 3), [2, 6, 10]);
    }

    #[test]
    fn a_single_disturbance_does_not_count_and_a_busy_card_does() {
        assert!(apart_in_time(&[100.0, 617.0, 101.0]) < QUIET);
        assert_eq!(shortest(&[100.0, 617.0, 102.0]), 101.0);
        assert!(apart_in_time(&[100.0, 120.0, 131.0]) > QUIET);
    }

    #[test]
    fn shares_are_of_the_whole_and_unknown_passes_are_not_lost() {
        let passes = [("trace", 30.0), ("shadow", 50.0), ("ask", 10.0), ("a new pass", 10.0)];
        let all = shares(&passes.map(|(name, ms)| (name.to_owned(), ms)).into());
        assert_eq!(all[0].0, "shadows and lamps");
        assert!((all[0].1 - 0.6).abs() < 1e-9 && (all.iter().map(|p| p.1).sum::<f64>() - 1.0).abs() < 1e-9);
        assert_eq!(all.last().unwrap().0, "finishing the picture");
        assert_eq!(part_of("unlit"), "finding what is seen");
        assert_eq!(part_of("lean"), "finding what is seen");
        assert_eq!(part_of("read stored"), "finding what is seen");
        assert_eq!(part_of("picture.fog"), "fog");
        assert_eq!(part_of("recall"), "light on things");
    }

    #[test]
    fn budget_frames_are_spread_without_a_clock() {
        let covered: Vec<u32> = (0..283).collect();
        let a = spread_frames(&covered, BUDGET_FRAMES);
        let b = spread_frames(&covered, BUDGET_FRAMES);
        assert_eq!(a, b);
        assert_eq!(a, [35, 106, 176, 247]);
        assert_eq!(spread_frames(&[5], BUDGET_FRAMES), [5]);
        assert_eq!(spread_frames(&[10, 20], BUDGET_FRAMES), [10, 20]);
    }

    #[test]
    fn budget_refusal_explains_existing_grain_and_reachable_time() {
        let over = budget_refused(
            560.0, 1130.0, 529.0, 11, 32, (9.5, [0.77, 0.62]),
            32, (4.2, [0.77, 0.62]), 1130.0, "rendom render final".into(),
        );
        assert_eq!(over.code, "speed.budget");
        assert!(over.message.contains("32 samples already have grain 4.2"), "{}", over.message);
        assert!(over.message.contains("1.13 s stays"), "{}", over.message);

        let reachable = budget_refused(
            400.0, 1000.0, 390.0, 10, 32, (4.8, [0.5, 0.5]),
            18, (3.1, [0.5, 0.5]), 610.0, "rendom render final --samples 18".into(),
        );
        assert!(reachable.message.contains("0.61 s can be reached, with 18 samples and not 32"), "{}", reachable.message);

        let floor = budget_refused(
            100.0, 1000.0, 150.0, 1, 32, (2.0, [0.5, 0.5]),
            1, (2.0, [0.5, 0.5]), 150.0, "rendom render final --samples 1".into(),
        );
        assert!(floor.message.contains("even 1 sample takes 0.15 s"), "{}", floor.message);
        assert!(floor.message.contains("with 1 sample and not 32"), "{}", floor.message);
    }

    #[test]
    fn without_the_field_skips_scenes_whose_operators_ask_the_film_field() {
        let plain = scene(json!({"film": {"distance": "field.slang"}}));
        assert!(without_the_field_plain(&plain).is_some());
        let with_follow = scene(json!({
            "film": {"distance": "field.slang"},
            "objects": [{
                "name": "box", "class": "block", "size": [1, 1, 1], "at": [0, 0, 0], "look": "pane",
                "build": {"kind": "solid", "operators": [{"name": "slide", "operator": "follow", "set": {"at": 0, "lasts": 1, "shape": "film"}}]}
            }]
        }));
        assert!(without_the_field_plain(&with_follow).is_none());
        let with_attract = scene(json!({
            "film": {"distance": "field.slang"},
            "objects": [{
                "name": "box", "class": "block", "size": [1, 1, 1], "at": [0, 0, 0], "look": "pane",
                "build": {"kind": "solid", "operators": [{"name": "pull", "operator": "attract", "set": {"at": 0, "to": "film"}}]}
            }]
        }));
        assert!(without_the_field_plain(&with_attract).is_none());
        let with_ball = scene(json!({
            "film": {"distance": "field.slang"},
            "objects": [{
                "name": "box", "class": "block", "size": [1, 1, 1], "at": [0, 0, 0], "look": "pane",
                "build": {"kind": "solid", "operators": [{"name": "slide", "operator": "follow", "set": {"at": 0, "lasts": 1, "shape": "ball"}}]}
            }]
        }));
        assert!(without_the_field_plain(&with_ball).is_some());
    }

    #[test]
    fn speed_summary_stays_within_five_lines_in_every_branch() {
        let dummy = scene(json!({}));
        let c_seen = Change { what: "fog off".into(), command: "rendom scene set a 0".into(), loses: "fog", scene: dummy.clone() };
        let c_unseen = Change { what: "speed auto".into(), command: "rendom scene set speed auto".into(), loses: "none", scene: dummy };
        let passes: BTreeMap<String, f64> = [("trace".into(), 60.0), ("shadow".into(), 40.0)].into();
        let big_field = Trial { old: 1000.0, new: 100.0, unrest: 0.01 };
        let t_seen = Trial { old: 1000.0, new: 600.0, unrest: 0.01 };
        let t_unseen = Trial { old: 1000.0, new: 800.0, unrest: 0.01 };
        let seen_apart = Apart { by: 10.0, noise: 1.0, at: [0.5, 0.5], seen: true };
        let unseen_apart = Apart { by: 0.5, noise: 1.0, at: [0.5, 0.5], seen: false };

        let cases: Vec<(Vec<(&Change, Trial, Apart, Option<[f32; 2]>)>, usize, Option<&Trial>, bool, Option<&str>)> = vec![
            // field largest + seen + unseen
            (vec![(&c_seen, Trial { old: 1000.0, new: 600.0, unrest: 0.01 }, seen_apart, None), (&c_unseen, Trial { old: 1000.0, new: 800.0, unrest: 0.01 }, unseen_apart, Some([4.0, 3.0]))], 2, Some(&big_field), true, Some("style note")),
            // field largest + unseen only
            (vec![(&c_unseen, Trial { old: 1000.0, new: 800.0, unrest: 0.01 }, unseen_apart, None)], 1, Some(&big_field), true, Some("style note")),
            // field largest + no changes
            (vec![], 0, Some(&big_field), true, Some("style note")),
            // no field + seen + unseen
            (vec![(&c_seen, t_seen, seen_apart, None), (&c_unseen, t_unseen, unseen_apart, None)], 2, None, true, Some("style note")),
            // no field + seen only
            (vec![(&c_seen, Trial { old: 1000.0, new: 600.0, unrest: 0.01 }, seen_apart, None)], 1, None, true, Some("style note")),
            // busy card
            (vec![(&c_unseen, Trial { old: 1000.0, new: 800.0, unrest: 0.1 }, unseen_apart, None)], 1, Some(&big_field), false, Some("style note")),
        ];
        for (idx, (tried, count, field, quiet, style)) in cases.iter().enumerate() {
            let (says, _) = summarize_speed(1000.0, Quality::FILM, 100, &passes, tried, *count, *field, *quiet, 0.05, *style);
            assert!((3..=5).contains(&says.len()), "case {idx} had {} lines: {says:?}", says.len());
            if *quiet && field.is_some() {
                assert!(says[2].contains("distance function"), "case {idx}: {says:?}");
            }
            if *count == 0 && *quiet {
                assert!(says.iter().any(|l| l.contains("no change it knows applies")), "case {idx}: {says:?}");
            }
        }
    }

    #[test]
    fn field_note_names_forms_even_when_their_time_is_unknown() {
        let with_dist = scene(json!({
            "film": {"distance": "field.slang"},
            "objects": [{"name": "statue", "class": "free", "size": [1, 1, 2], "at": [0, 0, 1], "look": "pane", "build": {"kind": "field"}}]
        }));
        let with_named_field = scene(json!({
            "objects": [{"name": "rock", "class": "free", "size": [1, 1, 1], "at": [0, 0, 0.5], "look": "pane", "build": {"kind": "field", "shape": "rock"}}]
        }));
        let plain_solid = scene(json!({}));

        assert!(field_note(&plain_solid, Path::new("scene.json"), 800.0, 1000.0, 1).is_none());
        let untimed = field_note(&with_dist, Path::new("scene.json"), 0.0, 0.0, 0).unwrap();
        assert_eq!(untimed, "Solid distance forms: statue. rendom bake scene");
        let single = field_note(&with_dist, Path::new("scene.json"), 780.0, 1000.0, 1).unwrap();
        assert!(!single.contains('\n'));
        assert!(single.contains("At most 78 %"), "{single}");
        assert!(single.contains("780 of 1000 ms in trace and shadow"), "{single}");
        let many = field_note(&with_named_field, Path::new("shots/a.scene.json"), 1500.0, 2000.0, 3).unwrap();
        assert!(many.contains("rock"), "{many}");
        assert!(many.contains("500 of 667 ms a frame in trace and shadow"), "{many}");
        assert!(many.ends_with("rendom bake scene --scene shots/a.scene.json"), "{many}");

        // `rendom speed` also stays silent about the distance function when it costs under a tenth of the picture
        let small_field = Trial { old: 1000.0, new: 920.0, unrest: 0.01 };
        let passes: BTreeMap<String, f64> = [("trace".into(), 60.0), ("shadow".into(), 40.0)].into();
        let (says, _) = summarize_speed(1000.0, Quality::NAMES[4], 100, &passes, &[], 0, Some(&small_field), true, 0.01, None);
        assert!(!says.iter().any(|l| l.contains("distance function")), "{says:?}");
        let big_field = Trial { old: 1000.0, new: 200.0, unrest: 0.01 };
        let (says_big, _) = summarize_speed(1000.0, Quality::NAMES[4], 100, &passes, &[], 0, Some(&big_field), true, 0.01, None);
        assert!(says_big[2].contains("1000 ms with it, 200 ms without"), "{says_big:?}");
    }

    #[test]
    fn a_difference_is_seen_where_it_is_beyond_the_noise_of_its_place() {
        let picture = |f: &dyn Fn(usize, usize) -> f32| Squares {
            across: 16,
            means: (0..16 * 16).map(|i| [f(i % 16, i / 16); 3]).collect(),
        };
        let flicker = |x: usize, y: usize| if (x + y) % 2 == 0 { 1.0 } else { -1.0 };
        // much noise in the upper half, none below
        let noise = picture(&|x, y| if y < 8 { 3.0 * flicker(x, y) } else { 0.0 });
        let old = picture(&|_, _| 0.0);
        let one = |at: (usize, usize), by: f32| {
            old.apart(&picture(&|x, y| if (x, y) == at { by } else { 0.0 }), &noise, 1.0)
        };
        assert!(!one((5, 3), 10.0).seen, "three of noise hide it");
        assert!(one((5, 3), 13.0).seen);
        let below = one((5, 13), 3.0);
        assert!(below.seen && below.at == [5.5 / 16.0, 13.5 / 16.0], "{below:?}");
        // too little for one square, but not for a large face
        assert!(!one((5, 13), 1.5).seen);
        assert!(old.apart(&picture(&|_, y| if y >= 12 { 1.5 } else { 0.0 }), &noise, 1.0).seen);
        assert!(!old.apart(&old, &noise, 1.0).seen);
    }

    #[test]
    fn stderr_progress_and_duration_estimate_are_human_readable() {
        let line = format_apart(Apart { by: 1.0106993, noise: 0.14630212, at: [0.48, 0.93], seen: false });
        assert!(!line.contains("Apart"), "{line}");
        assert_eq!(line, "diff 1.01/255, noise 0.15/255 at 48 % across, 93 % down, seen=false");
        let est = estimate_speed_ms(1000.0, 3, 6, false);
        assert!(est > 150_000.0 && est < 250_000.0, "est={est}");
        assert!(estimate_speed_ms(1000.0, 3, 6, true) > est);
    }
}
