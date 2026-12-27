//! `rendom play`: live window playback of one shot in film time, with no files written.
//!
//! Opens the GPU and compiles shaders once, plays at the film's frame rate (e.g. 24 fps),
//! drops frames whenever drawing is slower than film time and reports how many were dropped,
//! supports Space (pause/play), Left/Right (frame step), S/1-9 (jump to strike), and reloads
//! automatically when the scene, clock, tables, models or shaders are saved.

use crate::commands::draw::resolve_quality;
use crate::commands::watch::{Files, PAUSE, SETTLE};
use crate::commands::{LoadedTime, load_time, log, shown, total_frames, usage_error};
use crate::load::{self, Loaded};
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use minifb::{Key, KeyRepeat, ScaleMode, Window, WindowOptions};
use rendom_core::{Envelope, Error, Failure, FilmTime};
use rendom_gpu::{Device, DeviceOptions, Swapchain};
use rendom_render::{Experience, Film, PictureOut, Quality, Renderer};
use rendom_scene::Scene;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Default samples per pixel for interactive window playback.
const DEFAULT_SAMPLES: u32 = 2;
/// How often to check files for saves during playback or pause.
const SAVE_POLL: Duration = Duration::from_millis(50);
/// Short sleep granularity while waiting for the next frame's presentation deadline or input.
const WAIT_STEP: Duration = Duration::from_millis(2);

pub const COMMANDS: &[Command] = &[Command {
    path: &["play"],
    topic: "looking",
    summary: "Play a shot in film time.",
    usage: "rendom play [--shot NAME] [--scene FILE] [--time FILE] [--quality NAME] [--samples N] [--seconds S] [--once] [--uncapped] [--json]",
    args: &[
        Arg {
            name: "--shot",
            value: "NAME",
            required: false,
            unit: "shot name",
            default: "first shot of the scene",
            about: "Shot to play; must match a shot in scene.json.",
        },
        Arg {
            name: "--scene",
            value: "FILE",
            required: false,
            unit: "path",
            default: "scene.json in this folder",
            about: "Scene JSON file. Followed for live reload together with its clock, tables, models and shaders.",
        },
        Arg {
            name: "--time",
            value: "FILE",
            required: false,
            unit: "path",
            default: "clock.json beside --scene, else time.json there",
            about: "Times of the film: frame rate, end tick and strikes.",
        },
        Arg {
            name: "--quality",
            value: "NAME",
            required: false,
            unit: "quality preset name",
            default: Quality::DEFAULT,
            about: "Render quality preset (determines resolution and way; --samples overrides samples per pixel).",
        },
        Arg {
            name: "--samples",
            value: "N",
            required: false,
            unit: "count (>= 1)",
            default: "2",
            about: "Samples per pixel for playback; fewer samples draw faster.",
        },
        Arg {
            name: "--seconds",
            value: "S",
            required: false,
            unit: "seconds (> 0)",
            default: "until window closes",
            about: "Play for this many seconds of film time (looping the shot if shorter), then close and report counts.",
        },
        Arg {
            name: "--once",
            value: "",
            required: false,
            unit: "switch",
            default: "off (loops)",
            about: "Play the shot once from start to end in film time, then close and report counts.",
        },
        Arg {
            name: "--uncapped",
            value: "",
            required: false,
            unit: "switch",
            default: "off (film fps)",
            about: "Present frames as fast as the GPU renders without film-rate pacing (IMMEDIATE/MAILBOX).",
        },
        Arg {
            name: "--json",
            value: "",
            required: false,
            unit: "switch",
            default: "always on",
            about: "Accepted for consistency; always prints one JSON envelope when the window closes.",
        },
    ],
    example: Example {
        command: "rendom play --shot main --samples 2 --seconds 0.5",
        needs_gpu: true,
        expect: "Opens a window, plays the shot in film time with no files written, and prints JSON with shown, dropped, film_fps, shown_fps, and wall_ms.",
    },
    errors: &[
        ErrorDoc {
            code: "cli.usage",
            failure: Failure::Usage,
            when: "Unknown or duplicate flag, or invalid --samples / --seconds value.",
        },
        ErrorDoc {
            code: "cli.no_file",
            failure: Failure::NotFound,
            when: "The --time file does not exist or cannot be read.",
        },
        ErrorDoc {
            code: "scene.missing",
            failure: Failure::NotFound,
            when: "The --scene file does not exist.",
        },
        ErrorDoc {
            code: "scene.unknown_shot",
            failure: Failure::NotFound,
            when: "The --shot name is not defined in scene.json.",
        },
        ErrorDoc {
            code: "quality.unknown",
            failure: Failure::Usage,
            when: "The --quality name is not a known preset.",
        },
        ErrorDoc {
            code: "shader.compile",
            failure: Failure::Engine,
            when: "A film shader failed to compile on initial startup.",
        },
        ErrorDoc {
            code: "play.window",
            failure: Failure::Engine,
            when: "The playback window could not be opened.",
        },
    ],
    next: "Edit and save the scene while playing, or render final frames with rendom render final.",
    needs_gpu: true,
    run: Action::Json(run),
}];

static PLAY_STOP: AtomicBool = AtomicBool::new(false);

struct PlayStopGuard;

impl PlayStopGuard {
    fn install() -> Self {
        PLAY_STOP.store(false, Ordering::Release);
        #[cfg(windows)]
        {
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn SetConsoleCtrlHandler(
                    handler: Option<unsafe extern "system" fn(u32) -> i32>,
                    add: i32,
                ) -> i32;
            }
            unsafe {
                SetConsoleCtrlHandler(Some(play_ctrl_handler), 1);
            }
        }
        Self
    }
}

impl Drop for PlayStopGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn SetConsoleCtrlHandler(
                    handler: Option<unsafe extern "system" fn(u32) -> i32>,
                    add: i32,
                ) -> i32;
            }
            unsafe {
                SetConsoleCtrlHandler(Some(play_ctrl_handler), 0);
            }
        }
        PLAY_STOP.store(false, Ordering::Release);
    }
}

#[cfg(windows)]
unsafe extern "system" fn play_ctrl_handler(_ctrl_type: u32) -> i32 {
    if PLAY_STOP.swap(true, Ordering::AcqRel) {
        0
    } else {
        1
    }
}

fn play_stop_requested() -> bool {
    PLAY_STOP.load(Ordering::Acquire)
}

struct Asked {
    shot: Option<String>,
    scene: PathBuf,
    time: Option<PathBuf>,
    quality: String,
    samples: u32,
    seconds: Option<f64>,
    once: bool,
    uncapped: bool,
}

impl Asked {
    fn read(words: &[String]) -> Result<Self, Error> {
        let usage = COMMANDS[0].usage;
        let mut shot: Option<String> = None;
        let mut scene: Option<String> = None;
        let mut time: Option<String> = None;
        let mut quality: Option<String> = None;
        let mut samples_str: Option<String> = None;
        let mut seconds_str: Option<String> = None;
        let mut once = false;
        let mut uncapped = false;

        let mut iter = words.iter();
        while let Some(word) = iter.next() {
            match word.as_str() {
                "--json" => continue,
                "--once" => {
                    once = true;
                    continue;
                }
                "--uncapped" => {
                    uncapped = true;
                    continue;
                }
                _ => {}
            }
            let slot = match word.as_str() {
                "--shot" => &mut shot,
                "--scene" => &mut scene,
                "--time" => &mut time,
                "--quality" => &mut quality,
                "--samples" => &mut samples_str,
                "--seconds" => &mut seconds_str,
                _ => return Err(usage_error(format!("unknown flag \"{word}\""), usage)),
            };
            let value = iter
                .next()
                .filter(|v| !v.starts_with("--"))
                .ok_or_else(|| usage_error(format!("{word} requires a value"), usage))?;
            if slot.replace(value.clone()).is_some() {
                return Err(usage_error(format!("{word} was given twice"), usage));
            }
        }

        let samples = match samples_str {
            None => DEFAULT_SAMPLES,
            Some(raw) => raw
                .parse::<u32>()
                .ok()
                .filter(|&n| n >= 1)
                .ok_or_else(|| {
                    usage_error(format!("--samples \"{raw}\" must be an integer >= 1"), usage)
                })?,
        };

        let seconds = match seconds_str {
            None => None,
            Some(raw) => Some(
                raw.parse::<f64>()
                    .ok()
                    .filter(|&s| s.is_finite() && s > 0.0)
                    .ok_or_else(|| {
                        usage_error(format!("--seconds \"{raw}\" must be a number > 0"), usage)
                    })?,
            ),
        };

        Ok(Self {
            shot,
            scene: PathBuf::from(scene.unwrap_or_else(|| "scene.json".to_owned())),
            time: time.map(PathBuf::from),
            quality: quality.unwrap_or_else(|| Quality::DEFAULT.to_owned()),
            samples,
            seconds,
            once,
            uncapped,
        })
    }
}

/// Resolved shot span and strikes inside it.
#[derive(Debug, Clone)]
struct ShotSpan {
    name: String,
    start_frame: u32,
    end_frame: u32,
    fps: f64,
    strikes: Vec<(String, u32)>,
}

impl ShotSpan {
    fn len(&self) -> u32 {
        self.end_frame - self.start_frame
    }

    fn strike_at(&self, frame: u32) -> Option<&str> {
        self.strikes
            .iter()
            .find(|(_, f)| *f == frame)
            .map(|(name, _)| name.as_str())
    }

    fn next_strike(&self, current_frame: u32) -> Option<(String, u32)> {
        if self.strikes.is_empty() {
            return None;
        }
        self.strikes
            .iter()
            .find(|(_, f)| *f > current_frame)
            .or_else(|| self.strikes.first())
            .cloned()
    }

    fn prev_strike(&self, current_frame: u32) -> Option<(String, u32)> {
        if self.strikes.is_empty() {
            return None;
        }
        self.strikes
            .iter()
            .rev()
            .find(|(_, f)| *f < current_frame)
            .or_else(|| self.strikes.last())
            .cloned()
    }
}

/// Resolves `--shot` (or the first shot) to its frame range and ordered strikes.
fn resolve_shot(scene: &Scene, time: &FilmTime, wanted: Option<&str>) -> Result<ShotSpan, Error> {
    if scene.shots.is_empty() {
        return Err(Error::new(
            Failure::NotFound,
            "scene.unknown_shot",
            "scene has no shots",
            "add a shot to scene.json before playing",
        ));
    }
    let shot = match wanted {
        Some(name) => scene
            .shots
            .iter()
            .find(|s| s.name.as_str() == name)
            .ok_or_else(|| {
                let known: Vec<&str> = scene.shots.iter().map(|s| s.name.as_str()).collect();
                Error::new(
                    Failure::NotFound,
                    "scene.unknown_shot",
                    format!("no shot \"{name}\"; known: {}", known.join(", ")),
                    "pass one of the shot names with --shot NAME",
                )
            })?,
        None => &scene.shots[0],
    };
    let total = total_frames(time)?;
    let from_tick = shot.from.resolve(&time.strikes)?;
    let to_tick = shot.to.resolve(&time.strikes)?.min(time.end);
    let start_raw = time.rate.tick_to_frame(from_tick).max(0);
    let end_raw = time.rate.tick_to_frame(to_tick).min(i64::from(total));
    if start_raw >= end_raw {
        return Err(Error::new(
            Failure::Refused,
            "clock.empty",
            format!(
                "shot \"{}\" resolves to an empty frame range ({start_raw}..{end_raw})",
                shot.name
            ),
            "check shot from/to and film end time",
        ));
    }
    let start_frame = start_raw as u32;
    let end_frame = end_raw as u32;
    let (num, den) = time.rate.parts();
    let fps = f64::from(num) / f64::from(den);

    let mut strikes: Vec<(String, u32)> = time
        .strikes
        .0
        .iter()
        .filter_map(|(name, tick)| {
            let f = time.rate.tick_to_frame(*tick);
            if f >= i64::from(start_frame) && f < i64::from(end_frame) {
                Some((name.to_string(), f as u32))
            } else {
                None
            }
        })
        .collect();
    strikes.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

    Ok(ShotSpan {
        name: shot.name.to_string(),
        start_frame,
        end_frame,
        fps,
        strikes,
    })
}

/// Pure film-time playback clock with strict real-time pacing and explicit frame-drop accounting.
///
/// Guarantees that playback never runs slower than film time: whenever drawing takes longer than
/// one frame interval (`1 / fps`), intermediate film slots are skipped and counted in `dropped`.
#[derive(Debug, Clone)]
pub(crate) struct PlayClock {
    start_frame: u32,
    shot_len: u32,
    fps: f64,
    looping: bool,
    limit: Option<Duration>,
    paused: bool,
    play_start: Instant,
    anchor_wall: Instant,
    anchor_slot: u64,
    last_shown_slot: Option<u64>,
    current_frame: u32,
    shown: u64,
    dropped: u64,
}

/// What the playback loop should do next according to the film-time clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NextAction {
    /// Draw and present `frame` for `slot` at (or after) `present_at`.
    Draw {
        slot: u64,
        frame: u32,
        present_at: Instant,
        skipped_before: u64,
    },
    /// Wait until `until` (end of the final frame's display interval or time limit), then stop.
    FinishAt(Instant),
    /// Playback has reached the end of the shot (`--once`) or time limit (`--seconds`).
    Done,
}

impl PlayClock {
    pub(crate) fn new(
        start_frame: u32,
        shot_len: u32,
        fps: f64,
        looping: bool,
        limit: Option<Duration>,
        now: Instant,
    ) -> Self {
        Self {
            start_frame,
            shot_len: shot_len.max(1),
            fps,
            looping,
            limit,
            paused: false,
            play_start: now,
            anchor_wall: now,
            anchor_slot: 0,
            last_shown_slot: None,
            current_frame: start_frame,
            shown: 0,
            dropped: 0,
        }
    }

    pub(crate) fn update_span(&mut self, start_frame: u32, shot_len: u32, fps: f64, now: Instant) {
        self.start_frame = start_frame;
        self.shot_len = shot_len.max(1);
        self.fps = fps;
        let offset = self
            .current_frame
            .saturating_sub(self.start_frame)
            .min(self.shot_len - 1);
        self.current_frame = self.start_frame + offset;
        if !self.paused {
            self.anchor_wall = now;
            self.anchor_slot = u64::from(offset);
            self.last_shown_slot = Some(self.anchor_slot);
        }
    }

    /// Wall-clock time when `slot` begins displaying.
    pub(crate) fn wall_of_slot(&self, slot: u64) -> Instant {
        let delta = slot.saturating_sub(self.anchor_slot) as f64 / self.fps;
        self.anchor_wall + Duration::from_secs_f64(delta)
    }

    /// Film slot that should be on screen at `now`.
    pub(crate) fn slot_at(&self, now: Instant) -> u64 {
        let elapsed = now.saturating_duration_since(self.anchor_wall).as_secs_f64();
        self.anchor_slot + (elapsed * self.fps).floor() as u64
    }

    /// Records the initial warm frame (slot 0) right when it appears on screen, anchoring film time.
    pub(crate) fn mark_first_shown(&mut self, now: Instant) {
        self.play_start = now;
        self.anchor_wall = now;
        self.anchor_slot = 0;
        self.last_shown_slot = Some(0);
        self.current_frame = self.start_frame;
        self.shown = 1;
        self.dropped = 0;
    }

    /// Records that `slot` (`frame`) was just presented to the window, crediting any skipped slots.
    pub(crate) fn record_shown(&mut self, slot: u64, frame: u32) -> u64 {
        let skipped = match self.last_shown_slot {
            Some(prev) if slot > prev + 1 => slot - prev - 1,
            _ => 0,
        };
        self.dropped += skipped;
        self.last_shown_slot = Some(slot);
        self.current_frame = frame;
        self.shown += 1;
        skipped
    }

    /// Decides which film slot to draw next (or whether playback has reached its end).
    pub(crate) fn next_action(&mut self, now: Instant) -> NextAction {
        if let Some(limit) = self.limit {
            let end_wall = self.play_start + limit;
            if now >= end_wall {
                self.account_tail_drops(end_wall);
                return NextAction::Done;
            }
        }
        let now_slot = self.slot_at(now);
        let target_slot = match self.last_shown_slot {
            None => 0,
            Some(prev) => now_slot.max(prev + 1),
        };
        if !self.looping && target_slot >= u64::from(self.shot_len) {
            let shot_end_wall = self.wall_of_slot(u64::from(self.shot_len));
            if now < shot_end_wall {
                return NextAction::FinishAt(shot_end_wall);
            }
            self.account_tail_drops(shot_end_wall);
            return NextAction::Done;
        }
        let present_at = self.wall_of_slot(target_slot);
        if let Some(limit) = self.limit {
            let end_wall = self.play_start + limit;
            if present_at >= end_wall {
                return NextAction::FinishAt(end_wall);
            }
        }
        let skipped_before = match self.last_shown_slot {
            Some(prev) if target_slot > prev + 1 => target_slot - prev - 1,
            _ => 0,
        };
        let frame = self.start_frame + (target_slot % u64::from(self.shot_len)) as u32;
        NextAction::Draw {
            slot: target_slot,
            frame,
            present_at,
            skipped_before,
        }
    }

    /// Credits any film slots missed between the last shown frame and the exact playback end.
    pub(crate) fn account_tail_drops(&mut self, end_wall: Instant) {
        let Some(prev) = self.last_shown_slot else {
            return;
        };
        let mut end_slot = self.slot_at(end_wall);
        if !self.looping {
            end_slot = end_slot.min(u64::from(self.shot_len));
        }
        if end_slot > prev + 1 {
            self.dropped += end_slot - prev - 1;
            self.last_shown_slot = Some(end_slot - 1);
        }
    }

    pub(crate) fn toggle_pause(&mut self, now: Instant) -> bool {
        self.paused = !self.paused;
        if !self.paused {
            let offset = self.current_frame.saturating_sub(self.start_frame);
            self.anchor_wall = now;
            self.anchor_slot = u64::from(offset);
            self.last_shown_slot = Some(self.anchor_slot);
        }
        self.paused
    }

    pub(crate) fn step(&mut self, delta: i32) -> u32 {
        self.paused = true;
        let offset = self.current_frame.saturating_sub(self.start_frame) as i64;
        let len = i64::from(self.shot_len);
        let next = (offset + i64::from(delta)).rem_euclid(len) as u32;
        self.current_frame = self.start_frame + next;
        self.current_frame
    }

    pub(crate) fn seek(&mut self, frame: u32, now: Instant) -> u32 {
        let clamped = frame
            .max(self.start_frame)
            .min(self.start_frame + self.shot_len - 1);
        self.current_frame = clamped;
        if !self.paused {
            let offset = clamped - self.start_frame;
            self.anchor_wall = now;
            self.anchor_slot = u64::from(offset);
            self.last_shown_slot = Some(self.anchor_slot);
        }
        clamped
    }

    pub(crate) fn is_paused(&self) -> bool {
        self.paused
    }

    pub(crate) fn current_frame(&self) -> u32 {
        self.current_frame
    }

    pub(crate) fn shown(&self) -> u64 {
        self.shown
    }

    pub(crate) fn dropped(&self) -> u64 {
        self.dropped
    }

    pub(crate) fn elapsed(&self, now: Instant) -> Duration {
        now.saturating_duration_since(self.play_start)
    }
}

/// Chooses an initial window size that preserves aspect ratio and fits comfortably on screen.
fn initial_window_size([w, h]: [u32; 2]) -> (usize, usize) {
    let max_h = 960u32;
    let max_w = 1280u32;
    if h <= max_h && w <= max_w {
        return (w as usize, h as usize);
    }
    let scale = (max_h as f64 / h as f64).min(max_w as f64 / w as f64);
    (
        ((w as f64 * scale).round() as usize).max(1),
        ((h as f64 * scale).round() as usize).max(1),
    )
}

fn format_title(
    span: &ShotSpan,
    frame: u32,
    paused: bool,
    dropped: u64,
    error: Option<&str>,
) -> String {
    let secs = f64::from(frame) / span.fps;
    let strike = span
        .strike_at(frame)
        .map(|s| format!(" [{s}]"))
        .unwrap_or_default();
    let state = if let Some(err) = error {
        format!("ERROR: {err}")
    } else if paused {
        "PAUSED".to_owned()
    } else if dropped > 0 {
        format!("SLOW: dropped {dropped}")
    } else {
        format!("{:.1} fps", span.fps)
    };
    format!("RENDOM play - {} | f{frame:05} ({secs:.2}s){strike} | {state}", span.name)
}

/// What a live session holds across reloads on the same GPU device.
struct LiveScene {
    loaded: Loaded,
    time: LoadedTime,
    span: ShotSpan,
    shaders: Vec<PathBuf>,
}

fn load_live(asked: &Asked, base_quality: &Quality) -> Result<(LiveScene, Quality), Error> {
    let usage = COMMANDS[0].usage;
    let read_time = || load_time(Some(&asked.scene), asked.time.as_deref(), usage);
    let loaded = load::scene(&asked.scene, || Ok(read_time()?.time.strikes))?;
    let time = read_time()?;
    let quality = base_quality.clone().for_frame(loaded.scene.frame);
    if let Some(err) = Error::all(loaded.scene.check_time(&time.time)) {
        return Err(err);
    }
    if let Some(err) = Error::all(quality.check(&loaded.scene)) {
        return Err(err);
    }
    let span = resolve_shot(&loaded.scene, &time.time, asked.shot.as_deref())?;
    Ok((
        LiveScene {
            loaded,
            time,
            span,
            shaders: Vec::new(),
        },
        quality,
    ))
}

fn open_renderer<'a>(
    gpu: &Device,
    scene: &'a Scene,
    time: &'a FilmTime,
    folder: &'a Path,
    quality: &'a Quality,
    experience: Option<Experience>,
) -> Result<(Renderer<'a>, Vec<PathBuf>), Error> {
    let film = Film {
        scene,
        time,
        folder,
    };
    let mut renderer = Renderer::new(gpu, film, quality)?;
    if let Some(exp) = experience {
        renderer.know(exp);
    }
    renderer.set_picture_out(PictureOut::GpuImage)?;
    let own = renderer
        .shaders()
        .iter()
        .filter_map(|(path, _)| path.strip_prefix("film/"))
        .map(|path| folder.join(path))
        .collect();
    Ok((renderer, own))
}

#[derive(Debug, Default)]
struct InputEvents {
    quit: bool,
    toggle_pause: bool,
    step: i32,
    next_strike: bool,
    prev_strike: bool,
    strike_index: Option<usize>,
    home: bool,
}

fn poll_input(window: &Window) -> InputEvents {
    let mut ev = InputEvents::default();
    if !window.is_open() || window.is_key_pressed(Key::Escape, KeyRepeat::No) || play_stop_requested() {
        ev.quit = true;
        return ev;
    }
    if window.is_key_pressed(Key::Space, KeyRepeat::No) {
        ev.toggle_pause = true;
    }
    if window.is_key_pressed(Key::Left, KeyRepeat::Yes) {
        ev.step -= 1;
    }
    if window.is_key_pressed(Key::Right, KeyRepeat::Yes) {
        ev.step += 1;
    }
    if window.is_key_pressed(Key::PageDown, KeyRepeat::No)
        || window.is_key_pressed(Key::Tab, KeyRepeat::No)
    {
        ev.next_strike = true;
    }
    if window.is_key_pressed(Key::PageUp, KeyRepeat::No)
        || window.is_key_pressed(Key::P, KeyRepeat::No)
    {
        ev.prev_strike = true;
    }
    if window.is_key_pressed(Key::S, KeyRepeat::No) {
        if window.is_key_down(Key::LeftShift) || window.is_key_down(Key::RightShift) {
            ev.prev_strike = true;
        } else {
            ev.next_strike = true;
        }
    }
    if window.is_key_pressed(Key::Home, KeyRepeat::No)
        || window.is_key_pressed(Key::R, KeyRepeat::No)
    {
        ev.home = true;
    }
    let digits = [
        Key::Key1,
        Key::Key2,
        Key::Key3,
        Key::Key4,
        Key::Key5,
        Key::Key6,
        Key::Key7,
        Key::Key8,
        Key::Key9,
    ];
    for (idx, key) in digits.into_iter().enumerate() {
        if window.is_key_pressed(key, KeyRepeat::No) {
            ev.strike_index = Some(idx);
            break;
        }
    }
    ev
}

fn apply_input(
    ev: &InputEvents,
    clock: &mut PlayClock,
    span: &ShotSpan,
    now: Instant,
) -> Option<u32> {
    if ev.toggle_pause {
        let paused = clock.toggle_pause(now);
        log(
            "play",
            format!(
                "{} at frame {}",
                if paused { "paused" } else { "resumed" },
                clock.current_frame()
            ),
        );
        return Some(clock.current_frame());
    }
    if ev.step != 0 {
        let f = clock.step(ev.step);
        return Some(f);
    }
    if ev.home {
        return Some(clock.seek(span.start_frame, now));
    }
    if let Some(idx) = ev.strike_index
        && let Some((name, f)) = span.strikes.get(idx)
    {
        log("play", format!("jump to strike \"{name}\" (frame {f})"));
        return Some(clock.seek(*f, now));
    }
    if ev.next_strike
        && let Some((name, f)) = span.next_strike(clock.current_frame())
    {
        log("play", format!("jump to strike \"{name}\" (frame {f})"));
        return Some(clock.seek(f, now));
    }
    if ev.prev_strike
        && let Some((name, f)) = span.prev_strike(clock.current_frame())
    {
        log("play", format!("jump to strike \"{name}\" (frame {f})"));
        return Some(clock.seek(f, now));
    }
    None
}

fn run(words: &[String]) -> Envelope {
    Envelope {
        command: "play".into(),
        result: Asked::read(words).and_then(execute),
    }
}

fn execute(asked: Asked) -> Result<(Value, Vec<String>), Error> {
    let _stop = PlayStopGuard::install();
    rendom_scene::keep_tables();

    let base_quality = resolve_quality(Some(&asked.quality), Some(asked.samples))?;
    let (mut live, quality) = load_live(&asked, &base_quality)?;
    let gpu = Device::new(DeviceOptions {
        present: true,
        ..Default::default()
    })
    .map_err(rendom_render::error::of_card)?;
    let card_info = gpu.info().clone();
    log("gpu", format!("{}, driver {}", card_info.name, card_info.driver));

    let [buf_w, buf_h] = quality.size;
    let (win_w, win_h) = initial_window_size(quality.size);
    let mut window = Window::new(
        &format_title(&live.span, live.span.start_frame, false, 0, None),
        win_w,
        win_h,
        WindowOptions {
            resize: true,
            scale_mode: ScaleMode::AspectRatioStretch,
            ..WindowOptions::default()
        },
    )
    .map_err(|err| {
        Error::new(
            Failure::Engine,
            "play.window",
            format!("could not open playback window: {err}"),
            "run in an interactive desktop session",
        )
    })?;
    window.set_target_fps(0);
    let (actual_w, actual_h) = window.get_size();
    let mut swapchain = gpu
        .swapchain(&window, actual_w as u32, actual_h as u32, asked.uncapped)
        .map_err(rendom_render::error::of_card)?;
    let present_mode_name = swapchain.present_mode_name();

    let folder = asked
        .scene
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
        .to_path_buf();

    let mut experience: Option<Experience> = None;
    let mut last_image: Option<rendom_gpu::Image> = None;
    let mut last_win_size = (actual_w, actual_h);
    let mut reloads: u64 = 0;
    let mut reload_errors: u64 = 0;
    let mut last_error: Option<String> = None;
    let mut total_draw_ms: f64 = 0.0;
    let mut total_gpu_ms: f64 = 0.0;
    let mut total_present_ms: f64 = 0.0;
    let mut present_count: u64 = 0;
    let mut first_frame_ms: f64 = 0.0;
    let mut last_drop_log = Instant::now();
    let mut last_drop_logged: u64 = 0;
    let mut last_title_update = Instant::now();
    let mut uncapped_slot: u64 = 0;

    let mut clock = PlayClock::new(
        live.span.start_frame,
        live.span.len(),
        live.span.fps,
        !asked.once,
        asked.seconds.map(Duration::from_secs_f64),
        Instant::now(),
    );
    let mut initialized = false;

    log(
        "play",
        format!(
            "shot \"{}\" (frames {}..{}, {:.2} fps, {}x{}, {} samples, swapchain {}{}) | Space pause, Left/Right step, S/1-9 strike, Esc quit",
            live.span.name,
            live.span.start_frame,
            live.span.end_frame,
            live.span.fps,
            buf_w,
            buf_h,
            quality.samples,
            present_mode_name,
            if asked.uncapped { ", uncapped" } else { "" },
        ),
    );
    if !live.span.strikes.is_empty() {
        let names: Vec<String> = live
            .span
            .strikes
            .iter()
            .enumerate()
            .map(|(i, (n, f))| format!("{}:{n}({f}f)", i + 1))
            .collect();
        log("play", format!("strikes: {}", names.join(", ")));
    }

    'session: loop {
        let (mut renderer, own_shaders) = open_renderer(
            &gpu,
            &live.loaded.scene,
            &live.time.time,
            &folder,
            &quality,
            experience.take(),
        )?;
        live.shaders = own_shaders;
        let mut files = Files::for_film(&asked.scene, asked.time.as_deref(), &live.shaders);
        let mut last_poll = Instant::now();

        let present_gpu = |swapchain: &mut Swapchain,
                           window: &mut Window,
                           image: &rendom_gpu::Image,
                           title: Option<&str>,
                           last_win_size: &mut (usize, usize)|
         -> Result<f64, Error> {
            if let Some(t) = title {
                window.set_title(t);
            }
            let (w, h) = window.get_size();
            *last_win_size = (w, h);
            let tp = Instant::now();
            swapchain
                .present(image, (w as u32, h as u32))
                .map_err(rendom_render::error::of_card)?;
            let present_ms = tp.elapsed().as_secs_f64() * 1e3;
            window.update();
            Ok(present_ms)
        };

        let draw_and_present = |renderer: &mut Renderer,
                                frame: u32,
                                swapchain: &mut Swapchain,
                                window: &mut Window,
                                title: Option<&str>,
                                last_image: &mut Option<rendom_gpu::Image>,
                                last_win_size: &mut (usize, usize)|
         -> Result<(f64, f64, f64), Error> {
            let t0 = Instant::now();
            let started = renderer.start(frame)?;
            let (gpu_img, report) = renderer.finish_gpu_image(started)?;
            let gpu_ms = report.gpu_ms;
            let draw_ms = t0.elapsed().as_secs_f64() * 1e3;
            let present_ms = present_gpu(swapchain, window, &gpu_img, title, last_win_size)?;
            *last_image = Some(gpu_img);
            Ok((draw_ms, gpu_ms, present_ms))
        };

        if !initialized {
            let f0 = live.span.start_frame;
            let title = format_title(&live.span, f0, false, 0, last_error.as_deref());
            let (draw_ms, gpu_ms, present_ms) = draw_and_present(
                &mut renderer,
                f0,
                &mut swapchain,
                &mut window,
                Some(&title),
                &mut last_image,
                &mut last_win_size,
            )?;
            first_frame_ms = draw_ms;
            total_draw_ms += draw_ms;
            total_gpu_ms += gpu_ms;
            total_present_ms += present_ms;
            present_count += 1;
            clock.mark_first_shown(Instant::now());
            uncapped_slot = 1;
            last_title_update = Instant::now();
            initialized = true;
            log(
                "play",
                format!(
                    "first frame {f0} in {draw_ms:.1} ms (gpu {gpu_ms:.1} ms, present {present_ms:.2} ms)"
                ),
            );
        } else {
            // Immediately redraw the current frame after a live reload.
            let f = clock.current_frame();
            let title = format_title(&live.span, f, clock.is_paused(), clock.dropped(), last_error.as_deref());
            let (draw_ms, gpu_ms, present_ms) = draw_and_present(
                &mut renderer,
                f,
                &mut swapchain,
                &mut window,
                Some(&title),
                &mut last_image,
                &mut last_win_size,
            )?;
            total_draw_ms += draw_ms;
            total_gpu_ms += gpu_ms;
            total_present_ms += present_ms;
            present_count += 1;
        }

        let check_reload = |files: &mut Files,
                            last_poll: &mut Instant,
                            window: &mut Window,
                            clock: &PlayClock,
                            last_error: &mut Option<String>,
                            reload_errors: &mut u64|
         -> Option<LiveScene> {
            if last_poll.elapsed() < SAVE_POLL {
                return None;
            }
            *last_poll = Instant::now();
            let changed = files.changed();
            if changed.is_empty() {
                return None;
            }
            let names: Vec<String> = changed.iter().map(|(p, _)| shown(p)).collect();
            let attempt = || load_live(&asked, &base_quality).map(|(new_live, _)| new_live);
            match attempt() {
                Ok(new_live) => {
                    *last_error = None;
                    log("play", format!("reloading after save: {}", names.join(", ")));
                    Some(new_live)
                }
                Err(err) => {
                    // Editor may still be writing; wait SETTLE before reporting.
                    let begun = Instant::now();
                    while begun.elapsed() < SETTLE {
                        std::thread::sleep(PAUSE);
                        if !files.changed().is_empty() {
                            if let Ok(new_live) = attempt() {
                                *last_error = None;
                                log("play", format!("reloading after save: {}", names.join(", ")));
                                return Some(new_live);
                            }
                        }
                    }
                    *reload_errors += 1;
                    *last_error = Some(err.code.clone());
                    log("play", format!("save error [{}]: {}", err.code, err.message));
                    let title = format_title(&live.span, clock.current_frame(), clock.is_paused(), clock.dropped(), last_error.as_deref());
                    window.set_title(&title);
                    // Update file snapshot so we don't spam the same broken save repeatedly.
                    *files = Files::for_film(&asked.scene, asked.time.as_deref(), &live.shaders);
                    None
                }
            }
        };

        loop {
            let ev = poll_input(&window);
            if ev.quit {
                break 'session;
            }
            if let Some(new_live) = check_reload(
                &mut files,
                &mut last_poll,
                &mut window,
                &clock,
                &mut last_error,
                &mut reload_errors,
            ) {
                experience = Some(renderer.experience());
                drop(renderer);
                clock.update_span(
                    new_live.span.start_frame,
                    new_live.span.len(),
                    new_live.span.fps,
                    Instant::now(),
                );
                live = new_live;
                reloads += 1;
                continue 'session;
            }
            if let Some(seek_frame) = apply_input(&ev, &mut clock, &live.span, Instant::now()) {
                let title = format_title(
                    &live.span,
                    seek_frame,
                    clock.is_paused(),
                    clock.dropped(),
                    last_error.as_deref(),
                );
                let (draw_ms, gpu_ms, present_ms) = draw_and_present(
                    &mut renderer,
                    seek_frame,
                    &mut swapchain,
                    &mut window,
                    Some(&title),
                    &mut last_image,
                    &mut last_win_size,
                )?;
                total_draw_ms += draw_ms;
                total_gpu_ms += gpu_ms;
                total_present_ms += present_ms;
                present_count += 1;
                continue;
            }

            if clock.is_paused() {
                window.update();
                let sz = window.get_size();
                if sz != last_win_size && sz.0 > 0 && sz.1 > 0 {
                    if let Some(img) = last_image.as_ref() {
                        let _ = present_gpu(&mut swapchain, &mut window, img, None, &mut last_win_size)?;
                    }
                }
                std::thread::sleep(WAIT_STEP);
                continue;
            }

            if asked.uncapped {
                if let Some(secs) = asked.seconds
                    && clock.elapsed(Instant::now()) >= Duration::from_secs_f64(secs)
                {
                    break 'session;
                }
                if asked.once && uncapped_slot >= u64::from(live.span.len()) {
                    break 'session;
                }
                let frame =
                    live.span.start_frame + (uncapped_slot % u64::from(live.span.len())) as u32;
                let title = if last_title_update.elapsed() >= Duration::from_millis(100) {
                    last_title_update = Instant::now();
                    Some(format_title(
                        &live.span,
                        frame,
                        false,
                        0,
                        last_error.as_deref(),
                    ))
                } else {
                    None
                };
                let (draw_ms, gpu_ms, present_ms) = draw_and_present(
                    &mut renderer,
                    frame,
                    &mut swapchain,
                    &mut window,
                    title.as_deref(),
                    &mut last_image,
                    &mut last_win_size,
                )?;
                clock.record_shown(uncapped_slot, frame);
                uncapped_slot += 1;
                total_draw_ms += draw_ms;
                total_gpu_ms += gpu_ms;
                total_present_ms += present_ms;
                present_count += 1;
                continue;
            }

            match clock.next_action(Instant::now()) {
                NextAction::Done => break 'session,
                NextAction::FinishAt(until) => {
                    while Instant::now() < until {
                        window.update();
                        let ev = poll_input(&window);
                        if ev.quit {
                            break 'session;
                        }
                        if let Some(new_live) = check_reload(
                            &mut files,
                            &mut last_poll,
                            &mut window,
                            &clock,
                            &mut last_error,
                            &mut reload_errors,
                        ) {
                            experience = Some(renderer.experience());
                            drop(renderer);
                            clock.update_span(
                                new_live.span.start_frame,
                                new_live.span.len(),
                                new_live.span.fps,
                                Instant::now(),
                            );
                            live = new_live;
                            reloads += 1;
                            continue 'session;
                        }
                        let rem = until.saturating_duration_since(Instant::now());
                        std::thread::sleep(rem.min(WAIT_STEP));
                    }
                    clock.account_tail_drops(until);
                    break 'session;
                }
                NextAction::Draw {
                    slot,
                    frame,
                    present_at,
                    skipped_before,
                } => {
                    let t0 = Instant::now();
                    let started = renderer.start(frame)?;
                    let (gpu_img, report) = renderer.finish_gpu_image(started)?;
                    let gpu_ms = report.gpu_ms;
                    let draw_ms = t0.elapsed().as_secs_f64() * 1e3;
                    total_draw_ms += draw_ms;
                    total_gpu_ms += gpu_ms;

                    // Wait until this frame's exact film-time presentation moment if we finished early.
                    while Instant::now() < present_at {
                        window.update();
                        let ev = poll_input(&window);
                        if ev.quit {
                            break 'session;
                        }
                        if let Some(seek_frame) =
                            apply_input(&ev, &mut clock, &live.span, Instant::now())
                        {
                            let title = format_title(
                                &live.span,
                                seek_frame,
                                clock.is_paused(),
                                clock.dropped(),
                                last_error.as_deref(),
                            );
                            let (dms, gms, pms) = draw_and_present(
                                &mut renderer,
                                seek_frame,
                                &mut swapchain,
                                &mut window,
                                Some(&title),
                                &mut last_image,
                                &mut last_win_size,
                            )?;
                            total_draw_ms += dms;
                            total_gpu_ms += gms;
                            total_present_ms += pms;
                            present_count += 1;
                            break;
                        }
                        let rem = present_at.saturating_duration_since(Instant::now());
                        std::thread::sleep(rem.min(WAIT_STEP));
                    }
                    if clock.is_paused() {
                        continue;
                    }
                    let _ = skipped_before;
                    let newly_dropped = clock.record_shown(slot, frame);
                    let dropped = clock.dropped();
                    let title = format_title(
                        &live.span,
                        frame,
                        clock.is_paused(),
                        dropped,
                        last_error.as_deref(),
                    );
                    let present_ms = present_gpu(
                        &mut swapchain,
                        &mut window,
                        &gpu_img,
                        Some(&title),
                        &mut last_win_size,
                    )?;
                    last_image = Some(gpu_img);
                    total_present_ms += present_ms;
                    present_count += 1;
                    if newly_dropped > 0
                        && (last_drop_log.elapsed() >= Duration::from_secs(1)
                            || last_drop_logged == 0)
                    {
                        let delta = dropped - last_drop_logged;
                        log(
                            "play",
                            format!(
                                "dropped {delta} frame(s) (total dropped: {dropped}, draw {draw_ms:.1} ms > {:.1} ms budget)",
                                1e3 / live.span.fps
                            ),
                        );
                        last_drop_log = Instant::now();
                        last_drop_logged = dropped;
                    }
                }
            }
        }
    }

    drop(last_image);
    drop(swapchain);
    drop(window);
    gpu.check().map_err(rendom_render::error::of_card)?;
    let wall_s = clock.elapsed(Instant::now()).as_secs_f64();
    let shown_count = clock.shown();
    let dropped_count = clock.dropped();
    let shown_fps = if wall_s > 0.0 {
        shown_count as f64 / wall_s
    } else {
        0.0
    };
    let effective_fps = if wall_s > 0.0 {
        (shown_count + dropped_count) as f64 / wall_s
    } else {
        0.0
    };
    let avg_draw_ms = if shown_count > 0 {
        total_draw_ms / shown_count as f64
    } else {
        0.0
    };
    let avg_gpu_ms = if shown_count > 0 {
        total_gpu_ms / shown_count as f64
    } else {
        0.0
    };
    let avg_present_ms = if present_count > 0 {
        total_present_ms / present_count as f64
    } else {
        0.0
    };
    log(
        "play",
        format!(
            "done: shown {shown_count}, dropped {dropped_count} in {wall_s:.2} s (shown {shown_fps:.2} fps, film {:.2} fps, avg draw {avg_draw_ms:.2} ms, avg present {avg_present_ms:.2} ms, reloads {reloads})",
            live.span.fps
        ),
    );

    let data = json!({
        "shot": live.span.name,
        "scene": shown(&asked.scene),
        "time": shown(&live.time.path),
        "quality": asked.quality,
        "size": quality.size,
        "samples": quality.samples,
        "range": [live.span.start_frame, live.span.end_frame],
        "film_fps": live.span.fps,
        "uncapped": asked.uncapped,
        "swapchain": true,
        "present_mode": present_mode_name,
        "shown": shown_count,
        "dropped": dropped_count,
        "shown_fps": shown_fps,
        "effective_fps": effective_fps,
        "wall_ms": wall_s * 1e3,
        "first_frame_ms": first_frame_ms,
        "avg_draw_ms": avg_draw_ms,
        "avg_gpu_ms": avg_gpu_ms,
        "avg_present_ms": avg_present_ms,
        "reloads": reloads,
        "reload_errors": reload_errors,
        "card": {"name": card_info.name, "driver": card_info.driver},
    });
    Ok((data, vec![]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_scene_plays_24_fps_over_10_seconds_with_zero_drops() {
        let start = Instant::now();
        let mut clock = PlayClock::new(0, 48, 24.0, true, Some(Duration::from_secs(10)), start);
        clock.mark_first_shown(start);
        let mut now = start;
        let draw_time = Duration::from_millis(12);
        loop {
            match clock.next_action(now) {
                NextAction::Done => break,
                NextAction::FinishAt(until) => {
                    now = until;
                    clock.account_tail_drops(until);
                    break;
                }
                NextAction::Draw {
                    slot,
                    frame,
                    present_at,
                    ..
                } => {
                    now += draw_time;
                    if now < present_at {
                        now = present_at;
                    }
                    clock.record_shown(slot, frame);
                }
            }
        }
        assert_eq!(clock.dropped(), 0);
        assert_eq!(clock.shown(), 240);
        assert!((clock.elapsed(now).as_secs_f64() - 10.0).abs() < 1e-6);
    }

    #[test]
    fn slow_scene_drops_frames_counts_them_and_ends_at_film_time() {
        let start = Instant::now();
        // 2-second shot (48 frames at 24 fps), played once, where each draw takes 125 ms (8 fps).
        let mut clock = PlayClock::new(0, 48, 24.0, false, None, start);
        clock.mark_first_shown(start);
        let mut now = start;
        let draw_time = Duration::from_millis(125);
        loop {
            match clock.next_action(now) {
                NextAction::Done => break,
                NextAction::FinishAt(until) => {
                    now = until;
                    clock.account_tail_drops(until);
                    break;
                }
                NextAction::Draw {
                    slot,
                    frame,
                    present_at,
                    ..
                } => {
                    now += draw_time;
                    if now < present_at {
                        now = present_at;
                    }
                    clock.record_shown(slot, frame);
                }
            }
        }
        assert!(clock.dropped() > 20, "expected drops on slow scene, got {}", clock.dropped());
        assert_eq!(clock.shown() + clock.dropped(), 48);
        let wall = clock.elapsed(now).as_secs_f64();
        assert!(
            (1.95..=2.20).contains(&wall),
            "slow shot must end near 2.0 s film time, ended at {wall:.3} s"
        );
    }

    #[test]
    fn pause_step_and_strike_jump_work() {
        let start = Instant::now();
        let mut clock = PlayClock::new(10, 48, 24.0, true, None, start);
        clock.mark_first_shown(start);
        assert_eq!(clock.current_frame(), 10);
        assert!(clock.toggle_pause(start));
        assert_eq!(clock.step(1), 11);
        assert_eq!(clock.step(-2), 57); // wraps around 10..58
        assert_eq!(clock.seek(30, start), 30);
        assert!(!clock.toggle_pause(start));
        let span = ShotSpan {
            name: "s".into(),
            start_frame: 10,
            end_frame: 58,
            fps: 24.0,
            strikes: vec![("a".into(), 20), ("b".into(), 40)],
        };
        assert_eq!(span.next_strike(10), Some(("a".into(), 20)));
        assert_eq!(span.next_strike(20), Some(("b".into(), 40)));
        assert_eq!(span.next_strike(40), Some(("a".into(), 20)));
        assert_eq!(span.prev_strike(30), Some(("a".into(), 20)));
        assert_eq!(span.prev_strike(15), Some(("b".into(), 40)));
    }
}
