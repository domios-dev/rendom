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
mod sound;
mod style;
mod timeline;
mod together;
mod track;
mod transport;
mod trace;
mod window;

use crate::commands::draw::{resolve_frame as resolve_moment, resolve_quality};
use crate::commands::{load_time, log, shown, total_frames, usage_error};
use crate::load;
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::{Envelope, Error, Failure, FilmTime};
use rendom_render::Quality;
use rendom_scene::Scene;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use transport::PlayClock;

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
            default: "silent",
            about: "Play this sound file with the scene.",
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
static PLAY_EXIT: AtomicBool = AtomicBool::new(false);

fn begin_play_exit() {
    PLAY_EXIT.store(true, Ordering::Release);
    request_play_stop();
}

fn play_exiting() -> bool {
    PLAY_EXIT.load(Ordering::Acquire)
}

// After all producers and writers have stopped, the process reclaims this state.
fn release_on_exit<T>(value: T) {
    if play_exiting() {
        std::mem::forget(value);
    }
}

fn exit_play(result: Result<(Value, Vec<String>), Error>) -> ! {
    let envelope = Envelope { command: "play".into(), result };
    crate::print_and_exit(&format!("{}\n", envelope.to_json()), envelope.exit_code())
}

struct PlayStopGuard;

impl PlayStopGuard {
    fn install() -> Self {
        PLAY_STOP.store(false, Ordering::Release);
        PLAY_EXIT.store(false, Ordering::Release);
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

fn request_play_stop() {
    PLAY_STOP.store(true, Ordering::Release);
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
    snapshot: rendom_scene::Snapshot,
    made: std::collections::BTreeMap<String, rendom_parts::Origin>,
    time_path: PathBuf,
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
                .and_then(|t| {
                    serde_json::from_str::<serde_json::Value>(t.trim_start_matches('\u{feff}')).ok()
                })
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
    let folder = asked.scene.parent().filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let snapshot = load::snapshot(&loaded.scene, &time.time, folder, Some(&asked.scene))?
        .with_inputs(vec![time.path.clone()]);
    let film = snapshot.film();
    if let Some(err) = Error::all(quality.check(film.scene)) {
        return Err(err);
    }
    let span = resolve_shot(film.scene, film.time, asked.shot.as_deref())?;
    Ok(LiveScene {
        snapshot,
        made: loaded.made,
        time_path: time.path,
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
    fn performed_strikes_and_suffixed_seconds_resolve_as_playback_moments() {
        let time = FilmTime::read(
            "test",
            r#"{"rate":[24,1],"end":240000,"strikes":{"walk.starts":48000,"walk.ends":96000}}"#,
        )
        .unwrap();
        for (text, frame) in [
            ("walk.starts", 24),
            ("walk.ends", 48),
            ("walk.ends+0.25", 54),
            ("1.5s", 36),
            ("+.5s", 12),
            (".5s", 12),
            ("20f", 20),
        ] {
            assert_eq!(resolve_moment(text, &time).unwrap(), frame, "{text}");
        }
    }

    #[test]
    fn strike_jump_wraps() {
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
