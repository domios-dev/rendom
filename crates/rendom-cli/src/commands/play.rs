//! `rendom play`: scrub and play a live scene in film time.

mod background;
mod camera;
mod control;
mod edit;
mod frame_store;
mod gizmo;
mod icons;
mod jobs_feed;
mod jobs_ui;
mod panels;
pub(in crate::commands) mod path;
mod player;
mod prefetch;
mod present;
mod range;
mod style;
mod timeline;
mod together;
mod track;
mod window;

use crate::commands::draw::{resolve_frame, resolve_quality};
use crate::commands::{LoadedTime, load_time, log, shown, total_frames, usage_error};
use crate::load::{self, Loaded};
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::{Envelope, Error, Failure, FilmTime};
use rendom_render::Quality;
use rendom_scene::Scene;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Default samples per pixel for interactive window playback.
const DEFAULT_SAMPLES: u32 = 2;
/// Short sleep granularity while waiting for the next frame's presentation deadline or input.
const FAST_NEEDS_MODELS: &str = "Fast needs models: this scene has fluid shapes";
const WAIT_STEP: Duration = Duration::from_millis(2);

pub const COMMANDS: &[Command] = &[Command {
    path: &["play"],
    topic: "play",
    summary: "Play and scrub a scene in film time.",
    usage: "rendom play [--shot NAME] [--at MOMENT] [--paused] [--sound FILE] [--port PORT] [--tell JSON] [--scene FILE] [--time FILE] [--quality NAME] [--samples N] [--seconds S] [--once] [--uncapped] [--json]\nrendom play state|show|picture [--port PORT]",
    args: &[
        Arg {
            name: "--shot",
            value: "NAME",
            required: false,
            unit: "shot name",
            default: "all shots of the scene",
            about: "Limit playback to this shot.",
        },
        Arg {
            name: "--at",
            value: "MOMENT",
            required: false,
            unit: "film seconds or frame",
            default: "start of the range",
            about: "Start at an absolute film moment, for example 12.5s or 300f.",
        },
        Arg {
            name: "--sound",
            value: "FILE",
            required: false,
            unit: "path",
            default: "film.sound",
            about: "Play the sound JSON with this scene.",
        },
        Arg {
            name: "--paused",
            value: "",
            required: false,
            unit: "switch",
            default: "playing",
            about: "Open the window paused.",
        },
        Arg {
            name: "--port",
            value: "PORT",
            required: false,
            unit: "loopback TCP port",
            default: "47841",
            about: "Control port for this window. Use a different port for another window.",
        },
        Arg {
            name: "--tell",
            value: "JSON",
            required: false,
            unit: "one JSON object",
            default: "open a window",
            about: "Send the actions of play show as JSON to the running window. Send {} to ask where it is.",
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
            default: Quality::FAST,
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
        expect: "Opens a window, plays the shot in film time and prints JSON with shown, dropped, film_fps, shown_fps, and wall_ms.",
    },
    errors: &[
        ErrorDoc {
            code: "play.control",
            failure: Failure::NotFound,
            when: "There is no control window on the requested port, or the port is occupied.",
        },
        ErrorDoc {
            code: "cli.usage",
            failure: Failure::Usage,
            when: "Unknown or duplicate flag, or invalid argument or control request.",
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
    next: "Space plays or pauses; arrows stop and step; C switches camera; F focuses; F11 fills the screen; Ctrl+S saves a revision into the scene as owner; Ctrl+Z/Ctrl+Shift+Z undo/redo this session. Use rendom play state, show or picture, and rendom guide play for examples.",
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
    sound: Option<PathBuf>,
    time: Option<PathBuf>,
    quality: String,
    quality_explicit: bool,
    samples: u32,
    samples_explicit: bool,
    seconds: Option<f64>,
    once: bool,
    uncapped: bool,
    at: Option<String>,
    paused: bool,
    port: u16,
    tell: Option<String>,
}

impl Asked {
    fn read(words: &[String]) -> Result<Self, Error> {
        let usage = COMMANDS[0].usage;
        let mut shot: Option<String> = None;
        let mut sound = None;
        let mut scene: Option<String> = None;
        let mut time: Option<String> = None;
        let mut quality: Option<String> = None;
        let mut samples_str: Option<String> = None;
        let mut seconds_str: Option<String> = None;
        let mut once = false;
        let mut uncapped = false;
        let mut at = None;
        let mut paused = false;
        let mut port = None;
        let mut tell = None;

        let mut iter = words.iter();
        while let Some(word) = iter.next() {
            match word.as_str() {
                "--json" => continue,
                "--paused" if !paused => {
                    paused = true;
                    continue;
                }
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
                "--at" => &mut at,
                "--port" => &mut port,
                "--tell" => &mut tell,
                "--shot" => &mut shot,
                "--sound" => &mut sound,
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

        let samples = match samples_str.as_deref() {
            None => DEFAULT_SAMPLES,
            Some(raw) => raw.parse::<u32>().ok().filter(|&n| n >= 1).ok_or_else(|| {
                usage_error(
                    format!("--samples \"{raw}\" must be an integer >= 1"),
                    usage,
                )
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

        let port_number = match port.as_deref() {
            None => control::DEFAULT_PORT,
            Some(raw) => raw
                .parse::<u16>()
                .ok()
                .filter(|n| *n > 0)
                .ok_or_else(|| usage_error("--port needs a number from 1 to 65535", usage))?,
        };
        if tell.is_some()
            && (shot.is_some()
                || sound.is_some()
                || scene.is_some()
                || time.is_some()
                || quality.is_some()
                || samples_str.is_some()
                || seconds.is_some()
                || once
                || uncapped
                || paused
                || at.is_some())
        {
            return Err(usage_error("--tell takes only --port and --json", usage));
        }
        Ok(Self {
            shot,
            sound: sound.map(PathBuf::from),
            scene: PathBuf::from(scene.unwrap_or_else(|| "scene.json".to_owned())),
            time: time.map(PathBuf::from),
            quality_explicit: quality.is_some(),
            quality: quality.unwrap_or_else(|| Quality::FAST.to_owned()),
            samples,
            samples_explicit: samples_str.is_some(),
            seconds,
            once,
            uncapped,
            at,
            paused,
            port: port_number,
            tell,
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
    cuts: Vec<Cut>,
}

#[derive(Clone, Debug)]
struct Cut {
    name: String,
    first: u32,
    end: u32,
}

impl ShotSpan {
    fn len(&self) -> u32 {
        self.end_frame - self.start_frame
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

/// Resolves the selected cut, or spans all cuts in film order.
fn resolve_shot(scene: &Scene, time: &FilmTime, wanted: Option<&str>) -> Result<ShotSpan, Error> {
    let labels: Vec<_> = scene.shots.iter().map(|shot| shot.name.as_str()).collect();
    if labels.is_empty() || wanted.is_some_and(|name| !labels.contains(&name)) {
        return Err(Error::new(
            Failure::NotFound,
            "scene.unknown_shot",
            format!(
                "no shot \"{}\"; known: {}",
                wanted.unwrap_or_default(),
                labels.join(", ")
            ),
            "pass one of the shot names with --shot NAME",
        ));
    }
    let total = i64::from(total_frames(time)?);
    let at_or_after = |tick| time.rate.tick_to_frame(tick).clamp(0, total) as u32;
    let mut cuts = Vec::new();
    for shot in &scene.shots {
        if wanted.is_some_and(|name| name != shot.name.as_str()) {
            continue;
        }
        let first = at_or_after(shot.from.resolve(&time.strikes)?);
        let end = at_or_after(shot.to.resolve(&time.strikes)?.min(time.end));
        if first < end {
            cuts.push(Cut {
                name: shot.name.to_string(),
                first,
                end,
            });
        }
    }
    let (Some(first), Some(last)) = (cuts.first(), cuts.last()) else {
        return Err(Error::new(
            Failure::Refused,
            "clock.empty",
            "no playable frames",
            "check shot from/to and film end time",
        ));
    };
    let start_frame = first.first;
    let end_frame = last.end;
    let name = if cuts.len() == 1 {
        first.name.clone()
    } else {
        scene.name.to_string()
    };
    let (num, den) = time.rate.parts();
    let mut strikes: Vec<_> = time
        .strikes
        .0
        .iter()
        .filter_map(|(name, tick)| {
            let frame = u32::try_from(time.rate.tick_to_frame(*tick)).ok()?;
            (start_frame..end_frame)
                .contains(&frame)
                .then(|| (name.to_string(), frame))
        })
        .collect();
    strikes.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    Ok(ShotSpan {
        name,
        start_frame,
        end_frame,
        fps: f64::from(num) / f64::from(den),
        strikes,
        cuts,
    })
}

impl ShotSpan {
    fn cut_at(&self, frame: u32) -> Option<&Cut> {
        self.cuts
            .iter()
            .find(|cut| (cut.first..cut.end).contains(&frame))
    }

    fn playable(&self, frame: u32, forward: bool) -> u32 {
        if self.cut_at(frame).is_some() {
            return frame;
        }
        let next = self
            .cuts
            .iter()
            .find(|cut| cut.first > frame)
            .map(|cut| cut.first);
        let prev = self
            .cuts
            .iter()
            .rev()
            .find(|cut| cut.end <= frame)
            .map(|cut| cut.end - 1);
        let (first, second) = if forward { (next, prev) } else { (prev, next) };
        first.or(second).unwrap_or(frame)
    }
}

fn resolve_moment(at: &str, time: &FilmTime) -> Result<u32, Error> {
    resolve_frame(at.strip_suffix('s').unwrap_or(at), time)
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
    in_point: Option<u32>,
    out_point: Option<u32>,
    play_start: Instant,
    anchor_wall: Instant,
    transport_epoch: Instant,
    speed: f64,
    monitor: Option<(f32, bool)>,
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
            in_point: None,
            out_point: None,
            play_start: now,
            anchor_wall: now,
            transport_epoch: now,
            speed: 1.,
            monitor: None,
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
        let range = self.full_range();
        let clamp = |frame: u32| frame.clamp(range.0, range.1);
        self.in_point = self.in_point.map(clamp);
        self.out_point = self.out_point.map(clamp);
        self.current_frame = clamp(self.current_frame);
        self.reanchor(now);
    }

    fn full_range(&self) -> (u32, u32) {
        (self.start_frame, self.start_frame + self.shot_len - 1)
    }

    fn range(&self) -> (u32, u32) {
        let (first, last) = self.full_range();
        (
            self.in_point.unwrap_or(first),
            self.out_point.unwrap_or(last),
        )
    }

    fn has_loop(&self) -> bool {
        self.in_point.is_some() || self.out_point.is_some()
    }

    fn reanchor(&mut self, now: Instant) {
        let (first, last) = self.range();
        let frame = self.current_frame;
        self.transport_epoch = now;
        self.anchor_wall = now;
        self.anchor_slot = u64::from(if (first..=last).contains(&frame) {
            frame - first
        } else {
            0
        });
        self.last_shown_slot = (first..=last).contains(&frame).then_some(self.anchor_slot);
    }

    fn set_paused(&mut self, paused: bool, now: Instant) {
        if self.paused != paused {
            self.paused = paused;
            self.reanchor(now);
        }
    }

    fn set_loop(&mut self, first: Option<u32>, last: Option<u32>, now: Instant) {
        let range = self.full_range();
        let clamp = |frame: u32| frame.clamp(range.0, range.1);
        self.in_point = first.map(clamp);
        self.out_point = last.map(clamp);
        self.reanchor(now);
    }

    fn playback_len(&self) -> u64 {
        let (first, last) = self.range();
        u64::from(last - first) + 1
    }

    fn frame_for_slot(&self, slot: u64) -> u32 {
        self.range().0 + (slot % self.playback_len()) as u32
    }

    /// Wall-clock time when `slot` begins displaying.
    pub(crate) fn wall_of_slot(&self, slot: u64) -> Instant {
        let delta = slot.saturating_sub(self.anchor_slot) as f64 / (self.fps * self.speed);
        self.anchor_wall + Duration::from_secs_f64(delta)
    }

    /// Film slot that should be on screen at `now`.
    pub(crate) fn slot_at(&self, now: Instant) -> u64 {
        let elapsed = now
            .saturating_duration_since(self.anchor_wall)
            .as_secs_f64();
        self.anchor_slot + (elapsed * self.fps * self.speed).floor() as u64
    }

    /// Records the initial warm frame (slot 0) right when it appears on screen, anchoring film time.
    pub(crate) fn mark_first_shown(&mut self, now: Instant) {
        self.play_start = now;
        self.reanchor(now);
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
        if !self.looping && target_slot >= self.playback_len() {
            let shot_end_wall = self.wall_of_slot(self.playback_len());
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
        let frame = self.frame_for_slot(target_slot);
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
            end_slot = end_slot.min(self.playback_len());
        }
        if end_slot > prev + 1 {
            self.dropped += end_slot - prev - 1;
            self.last_shown_slot = Some(end_slot - 1);
        }
    }

    pub(crate) fn toggle_pause(&mut self, now: Instant) -> bool {
        self.set_paused(!self.paused, now);
        self.paused
    }

    fn step_from(&mut self, displayed_frame: u32, delta: i32, now: Instant) -> u32 {
        self.set_paused(true, now);
        let (first, last) = self.full_range();
        displayed_frame
            .saturating_add_signed(delta)
            .clamp(first, last)
    }

    pub(crate) fn seek(&mut self, frame: u32, now: Instant) -> u32 {
        let clamped = frame
            .max(self.start_frame)
            .min(self.start_frame + self.shot_len - 1);
        self.current_frame = clamped;
        self.reanchor(now);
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

/// Fits the film and the transport row inside the initial window.
fn initial_window_size([w, h]: [u32; 2]) -> (usize, usize) {
    let (screen_w, screen_h, dpi) = window::screen();
    let row = (timeline::ROW_HEIGHT * dpi).round() as usize;
    let limit_w = (screen_w * 7 / 10).min(1280);
    let limit_h = (screen_h * 7 / 10).saturating_sub(row).max(1);
    let scale = (limit_h as f64 / f64::from(h)).min(limit_w as f64 / f64::from(w));
    (
        ((f64::from(w) * scale).round() as usize).max(1),
        ((f64::from(h) * scale).round() as usize).max(1) + row,
    )
}

#[derive(Clone)]
struct Selection {
    quality: String,
    size: Option<[u32; 2]>,
    paused: bool,
    view: rendom_render::View,
    edits: edit::Commands,
    live_edits: std::sync::Arc<rendom_store::LiveEdits>,
    /// Pre-overlaid JSON snapshot produced off the window thread so drag/edit reloads do not
    /// re-read and re-parse multi-megabyte scene files from disk.
    overlaid_json: Option<std::sync::Arc<serde_json::Value>>,
    required_edit: Option<String>,
    pose_preview: bool,
}

struct LiveScene {
    loaded: Loaded,
    time: LoadedTime,
    span: ShotSpan,
    quality: Quality,
    quality_name: String,
    has_distance: bool,
    missing_edits: Vec<String>,
    legacy_edits_note: Option<String>,
    camera_slots: together::ShotCameraSlots,
}

fn load_live(asked: &Asked, selection: &Selection) -> Result<LiveScene, Error> {
    let usage = COMMANDS[0].usage;
    let read_time = || load_time(Some(&asked.scene), asked.time.as_deref(), usage);
    let mut time = None;
    let strikes = || {
        let loaded = read_time()?;
        let strikes = loaded.time.strikes.clone();
        time = Some(loaded);
        Ok(strikes)
    };
    let (loaded, missing_edits, legacy_edits_note, camera_slots) =
        if let Some(source) = selection.overlaid_json.as_deref() {
            let slots = together::ShotCameraSlots::from_value(source);
            (
                load::scene_from_value(source, &asked.scene, strikes)?,
                Vec::new(),
                selection
                    .live_edits
                    .legacy_notice
                    .as_ref()
                    .map(|n| n.message.clone()),
                slots,
            )
        } else if !selection.live_edits.steps.is_empty() || selection.live_edits.dirty() {
            let outcome = together::overlay_live_edits(&asked.scene, &selection.live_edits)?;
            if let Some(name) = &selection.required_edit {
                if outcome.missing.contains(name) {
                    return Err(edit::refused(format!(
                        "{name} has no editable authored pose"
                    )));
                }
            }
            let slots = together::ShotCameraSlots::from_value(&outcome.scene);
            (
                load::scene_from_value(&outcome.scene, &asked.scene, strikes)?,
                outcome.missing,
                outcome.legacy_notice.map(|n| n.message),
                slots,
            )
        } else if selection.edits.is_empty() {
            let loaded = load::scene(&asked.scene, strikes)?;
            let slots = std::fs::read_to_string(&asked.scene)
                .ok()
                .and_then(|t| serde_json::from_str::<serde_json::Value>(t.trim_start_matches('\u{feff}')).ok())
                .map(|v| together::ShotCameraSlots::from_value(&v))
                .unwrap_or_default();
            (
                loaded,
                Vec::new(),
                selection
                    .live_edits
                    .legacy_notice
                    .as_ref()
                    .map(|n| n.message.clone()),
                slots,
            )
        } else {
            let (source, missing) = edit::overlay(&asked.scene, &selection.edits)?;
            if let Some(name) = &selection.required_edit {
                if missing.contains(name) {
                    return Err(edit::refused(format!(
                        "{name} has no editable authored pose"
                    )));
                }
            }
            let slots = together::ShotCameraSlots::from_value(&source);
            (
                load::scene_from_value(&source, &asked.scene, strikes)?,
                missing,
                None,
                slots,
            )
        };
    let time = time.map_or_else(read_time, Ok)?;
    let scene = &loaded.scene;
    let has_distance =
        scene.film.distance.is_some() && scene.objects.iter().any(|object| object.is_film_field());
    let playing_final = selection.quality == Quality::FILM && !selection.paused;
    let requested = if selection.pose_preview {
        if has_distance {
            Quality::DEFAULT
        } else {
            Quality::FAST
        }
    } else if playing_final {
        Quality::FAST
    } else {
        &selection.quality
    };
    let fallback = matches!(requested, Quality::FAST | Quality::FAST_HALF) && has_distance;
    let quality_name = if fallback {
        Quality::DEFAULT
    } else {
        requested
    };
    let samples = if selection.pose_preview {
        Some(1)
    } else if asked.samples_explicit {
        Some(asked.samples)
    } else if fallback {
        Some(1)
    } else if quality_name == Quality::FILM {
        None
    } else {
        Some(asked.samples)
    };
    let mut quality = resolve_quality(Some(quality_name), samples)?.for_frame(scene.frame);
    if let Some(size) = selection
        .size
        .filter(|&size| timeline::same_shape(size, scene.frame))
    {
        quality.size = size;
    }
    if selection.pose_preview {
        quality.size = quality.size.map(|side| side.div_ceil(2));
    }
    if let Some(err) = Error::all(loaded.scene.check_time(&time.time))
        .or_else(|| Error::all(quality.check(&loaded.scene)))
    {
        return Err(err);
    }
    let span = resolve_shot(&loaded.scene, &time.time, asked.shot.as_deref())?;
    Ok(LiveScene {
        loaded,
        time,
        span,
        quality,
        quality_name: quality_name.to_owned(),
        has_distance,
        missing_edits,
        legacy_edits_note,
        camera_slots,
    })
}

fn run(words: &[String]) -> Envelope {
    Envelope {
        command: "play".into(),
        result: if words
            .first()
            .is_some_and(|word| matches!(word.as_str(), "show" | "state" | "picture" | "--ask"))
        {
            control::plain(words).map(|data| (data, vec![]))
        } else {
            Asked::read(words).and_then(|asked| {
                if let Some(tell) = &asked.tell {
                    return control::tell(asked.port, tell).map(|data| (data, vec![]));
                }
                player::execute(asked)
            })
        },
    }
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
        assert!(
            clock.dropped() > 20,
            "expected drops on slow scene, got {}",
            clock.dropped()
        );
        assert_eq!(clock.shown() + clock.dropped(), 48);
        let wall = clock.elapsed(now).as_secs_f64();
        assert!(
            (1.95..=2.20).contains(&wall),
            "slow shot must end near 2.0 s film time, ended at {wall:.3} s"
        );
    }

    #[test]
    fn loop_phase_survives_reload_and_clamps_to_new_cut_length() {
        let start = Instant::now();
        let mut clock = PlayClock::new(10, 70, 24.0, true, None, start);
        clock.set_paused(true, start);
        clock.seek(37, start);
        clock.set_loop(Some(25), Some(45), start);
        clock.update_span(20, 20, 24.0, start);
        assert!(clock.is_paused());
        assert_eq!(clock.current_frame(), 37);
        assert_eq!(clock.range(), (25, 39));
        clock.set_paused(false, start);
        let NextAction::Draw { slot, frame, .. } = clock.next_action(start) else {
            panic!("expected the next frame");
        };
        assert_eq!(frame, 38);
        assert_eq!(clock.frame_for_slot(slot + 2), 25);
        clock.update_span(40, 4, 24.0, start);
        assert_eq!((clock.current_frame(), clock.range()), (40, (40, 40)));
    }

    #[test]
    fn pause_step_and_strike_jump_work() {
        let start = Instant::now();
        let mut clock = PlayClock::new(10, 48, 24.0, true, None, start);
        clock.mark_first_shown(start);
        assert_eq!(clock.current_frame(), 10);
        assert!(clock.toggle_pause(start));
        assert_eq!(clock.step_from(10, 1, start), 11);
        assert_eq!(clock.step_from(11, -2, start), 10);
        assert_eq!(clock.seek(30, start), 30);
        assert!(!clock.toggle_pause(start));
        let span = ShotSpan {
            name: "s".into(),
            start_frame: 10,
            end_frame: 58,
            fps: 24.0,
            strikes: vec![("a".into(), 20), ("b".into(), 40)],
            cuts: vec![],
        };
        assert_eq!(span.next_strike(10), Some(("a".into(), 20)));
        assert_eq!(span.next_strike(20), Some(("b".into(), 40)));
        assert_eq!(span.next_strike(40), Some(("a".into(), 20)));
        assert_eq!(span.prev_strike(30), Some(("a".into(), 20)));
        assert_eq!(span.prev_strike(15), Some(("b".into(), 40)));
    }
}
