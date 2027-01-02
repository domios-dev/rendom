//! `rendom render clay|raw|draft|look|final`: pipelined, crash-safe multi-process sequence rendering.
//!
//! Joins `rendom-render` (simple renderer), `rendom-jobs` (crash-safe multi-process queue),
//! `rendom-check` (in-memory frame check before writing), and `rendom-output` (off-thread
//! atomic `FrameWriter`). Frame N+1 is drawn on the GPU while frame N is read back and written
//! to disk. Each frame's ticket is finished or failed strictly from its per-frame `FrameWriter`
//! completion report, only after its file reaches its final name on disk.

use crate::commands::{
    default_job_dir_for_scene, default_out_dir, format_extension, frame_file_path, log,
    of_job, of_output, parse_range, read_job_manifest, shown, total_frames, usage_error,
};
use crate::commands::draw::resolve_quality;
use crate::commands::drawn::{Drawn, OtherEngine, kept, ranges, verify_existing_frame};
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_check::{IntegrityConfig, check_frame};
use rendom_core::{Envelope, Error, Failure};
use rendom_gpu::{DeviceOptions, Speed};
use rendom_jobs::{
    ClaimStatus, DrawError, FailedFrame, FrameOrder, FrameRecord, FrameSpec, FrameTicket,
    JobConfig, JobMode, JobQueue, JobSpec, Progress, TicketFail, TicketFinish, recorded_frames,
};
use rendom_output::{
    ExrWriteOptions, FrameWriteJob, FrameWriter, FrameWriterConfig, OutputError, OutputTarget,
    PngCompression, PngWriteOptions, VideoPipe, VideoPipeConfig, cleanup_temp_files,
    rescue_finished_videos, write_atomically,
};
use rendom_image::{ColorSpace, Frame, Image, Layer, PixelFormat};
use rendom_render::{
    self as render, FileFormat, Film, PictureOut, Quality, Renderer, Started, for_file,
};
use crate::load::{self, Loaded};
use serde_json::{Value, json};
use std::collections::{BTreeMap, VecDeque};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const GPU_IN_FLIGHT_LIMIT: usize = 2;
/// Frames that may wait for finisher threads before backpressure.
const FINISHERS_MAX_WAITING: usize = 4;

/// Threads that check finished frames and convert them for the file.
/// Measured on 1080x1920: check_frame (~58 ms) + direct 16-bit conversion (~11 ms) = ~69 ms/frame;
/// 4 threads sustain ~58 frames/s so finishers never stall the card.
fn finisher_workers(format: FileFormat) -> usize {
    let want = match format {
        FileFormat::Png16Small => 4,
        FileFormat::Png8Fast | FileFormat::Exr => 2,
    };
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    want.min(cores).max(1)
}

/// Threads that pack and write files atomically.
/// Measured on 1080x1920 12 MB 16-bit PNGs (Fast compression + atomic sync): ~46 ms/frame per thread;
/// 6 threads sustain >40 frames/s end-to-end with check+convert (well above 10 frames/s).
fn writer_workers(format: FileFormat) -> usize {
    let want = match format {
        FileFormat::Png16Small => 6,
        FileFormat::Png8Fast | FileFormat::Exr => 2,
    };
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    want.min(cores).max(1)
}

/// Frames the writer holds at most, those it is writing among them.
fn writer_max_waiting(format: FileFormat) -> usize {
    writer_workers(format) + 2
}

/// Process-wide Ctrl+C stop flag so stopping `render` drains in-flight atomic writes cleanly
/// without leaving processes or temporary/half files behind.
static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);

fn stop_requested() -> bool {
    STOP_REQUESTED.load(Ordering::Acquire)
}

struct StopGuard;

impl StopGuard {
    fn install() -> Self {
        STOP_REQUESTED.store(false, Ordering::Release);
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
                SetConsoleCtrlHandler(Some(windows_ctrl_handler), 1);
            }
        }
        Self
    }
}

impl Drop for StopGuard {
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
                SetConsoleCtrlHandler(Some(windows_ctrl_handler), 0);
            }
        }
        STOP_REQUESTED.store(false, Ordering::Release);
    }
}

#[cfg(windows)]
unsafe extern "system" fn windows_ctrl_handler(_ctrl_type: u32) -> i32 {
    // First Ctrl+C requests a clean stop; a second one falls through to the OS handler.
    if STOP_REQUESTED.swap(true, Ordering::AcqRel) {
        0
    } else {
        1
    }
}

const RENDER_ARGS: &[Arg] = &[
    Arg {
        name: "--scene",
        value: "FILE",
        required: false,
        unit: "path",
        default: "scene.json in this folder",
        about: "Scene JSON file (schema rendom.scene/1).",
    },
    Arg {
        name: "--time",
        value: "FILE",
        required: false,
        unit: "path",
        default: "clock.json beside --scene, else time.json there",
        about: "Times of the film: a clock.json or a plain time file.",
    },
    Arg {
        name: "--range",
        value: "A..B",
        required: false,
        unit: "half-open A..B (e.g. 0f..48f, 0..2, 0..box.hit) or inclusive A..=B",
        default: "full film (0f..end)",
        about: "Frame range to render or resume.",
    },
    Arg {
        name: "--samples",
        value: "N",
        required: false,
        unit: "count (>= 1)",
        default: "from quality",
        about: "Fixed samples per pixel for the whole clip; mismatched existing frames are refused.",
    },
    Arg {
        name: "--out",
        value: "DIR",
        required: false,
        unit: "directory path",
        default: "out/<quality>",
        about: "Output folder for numbered frames (f_NNNNN.png or .exr).",
    },
    Arg {
        name: "--video",
        value: "FILE",
        required: false,
        unit: "path (.mp4, .mov, or .mkv)",
        default: "none (writes numbered frames)",
        about: "Pipe 8-bit GPU frames into ffmpeg with zero temp PNGs and include any scene cues as AAC.",
    },
    Arg {
        name: "--job",
        value: "DIR",
        required: false,
        unit: "directory path",
        default: "<out>/.jobs/<scene>_<hash>",
        about: "Job queue directory shared across resumed or parallel runs.",
    },
    Arg {
        name: "--mode",
        value: "MODE",
        required: false,
        unit: "full or gentle",
        default: "full",
        about: "GPU pacing: full speed or gentle.",
    },
    Arg {
        name: "--memory",
        value: "WHAT",
        required: false,
        unit: "on or off",
        default: "on",
        about: "Reuse static-camera lighting across frames (~1 GB at top quality); identical pixels, off is slower.",
    },
    Arg {
        name: "--order",
        value: "ORDER",
        required: false,
        unit: "sequential or coarse",
        default: "sequential",
        about: "Queue claim order for missing frames.",
    },
    Arg {
        name: "--max-attempts",
        value: "N",
        required: false,
        unit: "count (>= 1)",
        default: "3",
        about: "Max retries per frame before permanent failure.",
    },
    Arg {
        name: "--live-light",
        value: "",
        required: false,
        unit: "switch",
        default: "off",
        about: "Draw with live bounce when baked light zones are stale or missing instead of refusing.",
    },
    Arg {
        name: "--dry-run",
        value: "",
        required: false,
        unit: "switch",
        default: "off",
        about: "Validate and report plan without writing.",
    },
    Arg {
        name: "--json",
        value: "",
        required: false,
        unit: "switch",
        default: "always on",
        about: "Always prints one JSON envelope.",
    },
];

const RENDER_ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "light.stale",
        failure: Failure::Refused,
        when: "One or more authored light zones are stale or missing; bake them first or pass --live-light.",
    },
    ErrorDoc {
        code: "table.stale",
        failure: Failure::Refused,
        when: "Script, parameters or size of an object have changed since its table was made; the answer names the command.",
    },
    ErrorDoc {
        code: "place.twice",
        failure: Failure::Refused,
        when: "Two keys fix one direction of an object; layout errors name file and line.",
    },
    ErrorDoc {
        code: "part.box",
        failure: Failure::Refused,
        when: "The members of a part do not fill the size that the object gives.",
    },
    ErrorDoc {
        code: "cli.usage",
        failure: Failure::Usage,
        when: "Missing --scene, unknown or duplicate flag, invalid --mode/--order/--range/--samples/--max-attempts.",
    },
    ErrorDoc {
        code: "cli.no_file",
        failure: Failure::NotFound,
        when: "The --time file does not exist (exit 3) or cannot be read (exit 5).",
    },
    ErrorDoc {
        code: "scene.missing",
        failure: Failure::NotFound,
        when: "The --scene file does not exist.",
    },
    ErrorDoc {
        code: "clock.outside",
        failure: Failure::NotFound,
        when: "The requested --range lies outside 0f..end.",
    },
    ErrorDoc {
        code: "render.other_samples",
        failure: Failure::Refused,
        when: "The folder holds frames of this clip with another number of samples; the answer says how to go on.",
    },
    ErrorDoc {
        code: "job.concurrent_spec_mismatch",
        failure: Failure::Conflict,
        when: "Another job runs in this --job.",
    },
    ErrorDoc {
        code: "shader.compile",
        failure: Failure::Engine,
        when: "A film Slang shader failed to compile; error carries file and line.",
    },
    ErrorDoc {
        code: "job.frame_failed",
        failure: Failure::Engine,
        when: "A frame failed at every try.",
    },
    ErrorDoc {
        code: "job.frame_stuck",
        failure: Failure::Engine,
        when: "Two workers hang on one frame.",
    },
    ErrorDoc {
        code: "output.io_error",
        failure: Failure::Engine,
        when: "Writing a frame file to disk failed; the frame remains unfinished for resume.",
    },
    ErrorDoc {
        code: "render.stopped",
        failure: Failure::Refused,
        when: "Stopped cleanly on interrupt after draining in-flight atomic writes; resume with the suggested command.",
    },
];

fn run_first(rest: &[String]) -> Envelope {
    run_quality(0, rest)
}

fn run_second(rest: &[String]) -> Envelope {
    run_quality(1, rest)
}

fn run_third(rest: &[String]) -> Envelope {
    run_quality(2, rest)
}

fn run_fourth(rest: &[String]) -> Envelope {
    run_quality(3, rest)
}

fn run_fifth(rest: &[String]) -> Envelope {
    run_quality(4, rest)
}

fn run_fast(rest: &[String]) -> Envelope {
    let cmd = &COMMANDS[5];
    Envelope {
        command: cmd.name(),
        result: Asked::read(rest, Quality::FAST, cmd.usage)
            .and_then(|asked| execute(&asked, Quality::FAST, cmd.usage)),
    }
}

fn run_fast_half(rest: &[String]) -> Envelope {
    let cmd = &COMMANDS[6];
    Envelope {
        command: cmd.name(),
        result: Asked::read(rest, Quality::FAST_HALF, cmd.usage)
            .and_then(|asked| execute(&asked, Quality::FAST_HALF, cmd.usage)),
    }
}

pub const COMMANDS: &[Command] = &[
    Command {
        path: &["render", Quality::NAMES[0]],
        topic: "rendering",
        summary: "Forms in flat colours.",
        usage: "rendom render clay [--scene FILE] [--time FILE] [--range A..B] [--samples N] [--out DIR] [--video FILE] [--job DIR] [--mode full|gentle] [--memory on|off] [--order sequential|coarse] [--max-attempts N] [--live-light] [--dry-run] [--json]",
        args: RENDER_ARGS,
        example: Example {
            command: "rendom render clay --scene scene.json --range 0f..2f --out out/clay",
            needs_gpu: true,
            expect: "JSON envelope with ok=true, data.progress, data.plan, data.gpu_idle_share, and next commands.",
        },
        errors: RENDER_ERRORS,
        next: "Run rendom film check on the output directory, then rendom export clip.",
        needs_gpu: true,
        run: Action::Json(run_first),
    },
    Command {
        path: &["render", Quality::NAMES[1]],
        topic: "rendering",
        summary: "Clay with bands and shadow.",
        usage: "rendom render raw [--scene FILE] [--time FILE] [--range A..B] [--samples N] [--out DIR] [--video FILE] [--job DIR] [--mode full|gentle] [--memory on|off] [--order sequential|coarse] [--max-attempts N] [--live-light] [--dry-run] [--json]",
        args: RENDER_ARGS,
        example: Example {
            command: "rendom render raw --scene scene.json --range 0f..2f --out out/raw",
            needs_gpu: true,
            expect: "JSON envelope with ok=true, data.progress, data.plan, data.gpu_idle_share, and next commands.",
        },
        errors: RENDER_ERRORS,
        next: "Run rendom film check on the output directory, then rendom export clip.",
        needs_gpu: true,
        run: Action::Json(run_second),
    },
    Command {
        path: &["render", Quality::NAMES[2]],
        topic: "rendering",
        summary: "Render or resume a draft.",
        usage: "rendom render draft [--scene FILE] [--time FILE] [--range A..B] [--samples N] [--out DIR] [--video FILE] [--job DIR] [--mode full|gentle] [--memory on|off] [--order sequential|coarse] [--max-attempts N] [--live-light] [--dry-run] [--json]",
        args: RENDER_ARGS,
        example: Example {
            command: "rendom render draft --scene scene.json --range 0f..2f --out out/draft",
            needs_gpu: true,
            expect: "JSON envelope with ok=true, data.progress, data.plan, data.gpu_idle_share, and next commands.",
        },
        errors: RENDER_ERRORS,
        next: "Run rendom film check on the output directory, then rendom export clip.",
        needs_gpu: true,
        run: Action::Json(run_third),
    },
    Command {
        path: &["render", Quality::NAMES[3]],
        topic: "rendering",
        summary: "Look quality.",
        usage: "rendom render look [--scene FILE] [--time FILE] [--range A..B] [--samples N] [--out DIR] [--video FILE] [--job DIR] [--mode full|gentle] [--memory on|off] [--order sequential|coarse] [--max-attempts N] [--live-light] [--dry-run] [--json]",
        args: RENDER_ARGS,
        example: Example {
            command: "rendom render look --scene scene.json --range 0f..1f --out out/look",
            needs_gpu: true,
            expect: "JSON envelope with ok=true, data.progress, data.plan, data.gpu_idle_share, and next commands.",
        },
        errors: RENDER_ERRORS,
        next: "Run rendom film check on the output directory, then rendom export clip.",
        needs_gpu: true,
        run: Action::Json(run_fourth),
    },
    Command {
        path: &["render", Quality::NAMES[4]],
        topic: "rendering",
        summary: "Final quality.",
        usage: "rendom render final [--scene FILE] [--time FILE] [--range A..B] [--samples N] [--out DIR] [--video FILE] [--job DIR] [--mode full|gentle] [--memory on|off] [--order sequential|coarse] [--max-attempts N] [--live-light] [--dry-run] [--json]",
        args: RENDER_ARGS,
        example: Example {
            command: "rendom render final --scene scene.json --range 0f..2f --out out/final",
            needs_gpu: true,
            expect: "JSON envelope with ok=true, data.progress, data.plan, data.gpu_idle_share, and next commands.",
        },
        errors: RENDER_ERRORS,
        next: "Run rendom film check on the output directory, then rendom export clip.",
        needs_gpu: true,
        run: Action::Json(run_fifth),
    },
    Command {
        path: &["render", Quality::FAST],
        topic: "rendering",
        summary: "Fast Vulkan 4x MSAA raster + 1-ray RT stylized render (full resolution).",
        usage: "rendom render fast [--scene FILE] [--time FILE] [--range A..B] [--out DIR] [--video FILE] [--job DIR] [--mode full|gentle] [--order sequential|coarse] [--max-attempts N] [--live-light] [--dry-run] [--json]",
        args: RENDER_ARGS,
        example: Example {
            command: "rendom render fast --scene scene.json --range 0f..2f --out out/fast",
            needs_gpu: true,
            expect: "JSON envelope with ok=true, data.progress, data.plan, data.gpu_idle_share, and next commands.",
        },
        errors: RENDER_ERRORS,
        next: "Run rendom film check on the output directory, then rendom export clip.",
        needs_gpu: true,
        run: Action::Json(run_fast),
    },
    Command {
        path: &["render", Quality::FAST_HALF],
        topic: "rendering",
        summary: "Fast Vulkan 4x MSAA raster + 1-ray RT stylized render (half resolution).",
        usage: "rendom render fast_half [--scene FILE] [--time FILE] [--range A..B] [--out DIR] [--video FILE] [--job DIR] [--mode full|gentle] [--order sequential|coarse] [--max-attempts N] [--live-light] [--dry-run] [--json]",
        args: RENDER_ARGS,
        example: Example {
            command: "rendom render fast_half --scene scene.json --range 0f..2f --out out/fast_half",
            needs_gpu: true,
            expect: "JSON envelope with ok=true, data.progress, data.plan, data.gpu_idle_share, and next commands.",
        },
        errors: RENDER_ERRORS,
        next: "Run rendom film check on the output directory, then rendom export clip.",
        needs_gpu: true,
        run: Action::Json(run_fast_half),
    },
];

fn run_quality(index: usize, rest: &[String]) -> Envelope {
    let quality_name = Quality::NAMES[index];
    let cmd = &COMMANDS[index];
    Envelope {
        command: cmd.name(),
        result: Asked::read(rest, quality_name, cmd.usage)
            .and_then(|asked| execute(&asked, quality_name, cmd.usage)),
    }
}

struct Asked {
    scene: PathBuf,
    time: Option<PathBuf>,
    range: Option<String>,
    samples: Option<u32>,
    out_dir: PathBuf,
    video: Option<PathBuf>,
    job_dir: PathBuf,
    mode: JobMode,
    order: FrameOrder,
    max_attempts: u32,
    memory: bool,
    live_light: bool,
    dry_run: bool,
}

impl Asked {
    fn read(words: &[String], quality_name: &str, usage: &str) -> Result<Self, Error> {
        let mut scene: Option<String> = None;
        let mut time: Option<String> = None;
        let mut range: Option<String> = None;
        let mut out: Option<String> = None;
        let mut video: Option<String> = None;
        let mut job: Option<String> = None;
        let mut mode_str: Option<String> = None;
        let mut order_str: Option<String> = None;
        let mut max_attempts_str: Option<String> = None;
        let mut samples: Option<String> = None;
        let mut memory: Option<String> = None;
        let mut dry_run = false;
        let mut live_light = false;

        let mut iter = words.iter();
        while let Some(word) = iter.next() {
            match word.as_str() {
                "--json" => continue,
                "--dry-run" => {
                    dry_run = true;
                    continue;
                }
                "--live-light" => {
                    live_light = true;
                    continue;
                }
                _ => {}
            }
            let slot = match word.as_str() {
                "--sound" => {
                    return Err(usage_error(
                        "--sound belongs to rendom play; add scene cues and use rendom render fast --video out/clip.mp4 to include them automatically",
                        usage,
                    ));
                }
                "--scene" => &mut scene,
                "--time" => &mut time,
                "--range" => &mut range,
                "--samples" => &mut samples,
                "--out" => &mut out,
                "--video" => &mut video,
                "--job" => &mut job,
                "--mode" => &mut mode_str,
                "--order" => &mut order_str,
                "--max-attempts" => &mut max_attempts_str,
                "--memory" => &mut memory,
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

        let scene = PathBuf::from(scene.unwrap_or_else(|| "scene.json".to_owned()));
        let out_dir = out.map_or_else(|| default_out_dir(quality_name), PathBuf::from);
        let job_dir =
            job.map_or_else(|| default_job_dir_for_scene(&out_dir, &scene), PathBuf::from);

        let mode = match mode_str.as_deref() {
            None | Some("full") => JobMode::Full,
            Some("gentle") => JobMode::Gentle,
            Some(other) => {
                return Err(usage_error(
                    format!("unknown --mode \"{other}\" (expected full or gentle)"),
                    usage,
                ));
            }
        };

        let order = match order_str.as_deref() {
            None | Some("sequential") => FrameOrder::Sequential,
            Some("coarse") => FrameOrder::coarse_to_fine(),
            Some(other) => {
                return Err(usage_error(
                    format!("unknown --order \"{other}\" (expected sequential or coarse)"),
                    usage,
                ));
            }
        };

        let count = |flag: &str, text: Option<String>| {
            let read = |text: String| {
                let number = text.parse::<u32>().ok().filter(|n| *n >= 1);
                number.ok_or_else(|| usage_error(format!("{flag} \"{text}\" must be an integer >= 1"), usage))
            };
            text.map(read).transpose()
        };
        let max_attempts = count("--max-attempts", max_attempts_str)?.unwrap_or(3);
        let samples = count("--samples", samples)?;

        let memory = match memory.as_deref() {
            None | Some("on") => true,
            Some("off") => false,
            Some(other) => {
                return Err(usage_error(
                    format!("unknown --memory \"{other}\" (expected on or off)"),
                    usage,
                ));
            }
        };

        let video = match video {
            None => None,
            Some(raw) => {
                let path = PathBuf::from(&raw);
                let ok_ext = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| {
                        e.eq_ignore_ascii_case("mp4")
                            || e.eq_ignore_ascii_case("mov")
                            || e.eq_ignore_ascii_case("mkv")
                    });
                if !ok_ext {
                    return Err(usage_error(
                        format!("--video \"{raw}\" must end in .mp4, .mov, or .mkv"),
                        usage,
                    ));
                }
                Some(path)
            }
        };

        Ok(Self {
            memory,
            live_light,
            scene,
            time: time.map(PathBuf::from),
            range,
            samples,
            out_dir,
            video,
            job_dir,
            mode,
            order,
            max_attempts,
            dry_run,
        })
    }
}

struct GpuInFlight {
    ticket: FrameTicket,
    started: Started,
    frame: u32,
    gpu_started_at: Instant,
}

enum WriteOutcome {
    Done {
        frame: u32,
        outcome: Result<TicketFinish, rendom_jobs::JobError>,
    },
    Failed {
        frame: u32,
        output_error: OutputError,
        outcome: Result<TicketFail, rendom_jobs::JobError>,
    },
    /// Its pixels are no picture, or cannot stand in the file.
    Refused {
        frame: u32,
        error: Error,
        outcome: Result<TicketFail, rendom_jobs::JobError>,
    },
}

/// A frame that has come from the card and is not checked yet.
struct Finished {
    ticket: FrameTicket,
    drawn: render::Drawn,
    frame: u32,
    gpu_started_at: Instant,
}

/// Checks finished frames, makes them ready for the file and hands them to the writer, beside the thread that feeds the
/// card. Each frame that comes in gives one [`WriteOutcome`], whatever happens to it, and its ticket is only closed when
/// the file has its final name.
struct Finishers {
    to: Option<mpsc::SyncSender<Finished>>,
    threads: Vec<JoinHandle<()>>,
}

impl Finishers {
    fn new(
        workers: usize,
        writer: FrameWriter,
        out_dir: PathBuf,
        format: FileFormat,
        expected: IntegrityConfig,
        playback: Option<super::cache::writer::Publisher>,
        outcomes: mpsc::Sender<WriteOutcome>,
        finish_us: Arc<AtomicU64>,
        write_us: Arc<AtomicU64>,
    ) -> Result<Self, Error> {
        let (to, from) = mpsc::sync_channel::<Finished>(FINISHERS_MAX_WAITING);
        let from = Arc::new(Mutex::new(from));
        // the last thread that ends closes the writer, and that waits for its files
        let writer = Arc::new(writer);
        let mut threads = Vec::new();
        for number in 0..workers {
            let (from, writer, out_dir) = (from.clone(), writer.clone(), out_dir.clone());
            let outcomes = outcomes.clone();
            let playback = playback.clone();
            let finish_us = finish_us.clone();
            let write_us = write_us.clone();
            let work = move || {
                loop {
                    let next = from.lock().unwrap_or_else(|broken| broken.into_inner()).recv();
                    let Ok(done) = next else { break };
                    let (ticket, frame) = (done.ticket, done.frame);
                    let t0 = Instant::now();
                    let make = || ready_for_file(&done.drawn, format, expected);
                    let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(make));
                    let ready = made.unwrap_or_else(|_| {
                        Err(Error::new(
                            Failure::Engine,
                            "render.finish_failed",
                            format!("frame {frame} could not be checked or made ready for its file"),
                            "run the command again; if it comes back, report it",
                        ))
                    });
                    finish_us.fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                    drop(done.drawn);
                    match ready {
                        Ok(ready) => {
                            if let Some(playback) = &playback {
                                playback.film_png(ticket.identity(), &ready);
                            }
                            hand_to_writer(
                                &writer,
                                &out_dir,
                                format,
                                ready,
                                ticket,
                                frame,
                                done.gpu_started_at,
                                &outcomes,
                                write_us.clone(),
                            );
                        }
                        Err(error) => {
                            let outcome = ticket.fail(DrawError::with_details(&error.code, &error.message, &error.next));
                            let _ = outcomes.send(WriteOutcome::Refused { frame, error, outcome });
                        }
                    }
                }
            };
            let thread = std::thread::Builder::new().name(format!("rendom-finish-{number}")).spawn(work);
            threads.push(thread.map_err(|error| {
                let message = format!("no thread could be started: {error}");
                Error::new(Failure::Engine, "render.finish_failed", message, "end other programs, then try again")
            })?);
        }
        Ok(Self { to: Some(to), threads })
    }

    /// Hands a frame over; waits while too many are held, so that memory stays bounded.
    fn take(&self, done: Finished) {
        let to = self.to.as_ref().expect("open until it is dropped");
        // the threads end only after this end is closed
        to.send(done).unwrap_or_else(|_| panic!("the threads that finish frames are gone"));
    }
}

impl Drop for Finishers {
    fn drop(&mut self) {
        self.to.take();
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

/// Checks the pixels (only here a value that is no number can still be seen) and puts them into the form of the file.
/// For PNG formats, converts `drawn.picture` directly into a color-only [`Frame`] (bit-identical to [`for_file`],
/// avoiding redundant intermediate float copies and unused `ids`/`depth` layer clones).
fn ready_for_file(drawn: &render::Drawn, format: FileFormat, expected: IntegrityConfig) -> Result<Frame, Error> {
    let check = check_frame(&drawn.frame, expected);
    let findings = check.findings.iter();
    let findings = findings.map(|f| Error::new(Failure::Refused, &f.code, &f.message, &f.next_step));
    if !check.passed()
        && let Some(error) = Error::all(findings.collect())
    {
        return Err(error);
    }
    if drawn.picture.format() == PixelFormat::Rgb32F
        && drawn.picture.color_space() == ColorSpace::Srgb
        && let Some(src) = drawn.picture.pixels().as_f32()
    {
        let converted = match format {
            FileFormat::Png16Small => {
                let mut out = Vec::with_capacity(src.len());
                for &x in src {
                    out.push((x.clamp(0.0, 1.0) * 65535.0).round() as u16);
                }
                Some(
                    Image::from_u16(drawn.picture.size(), PixelFormat::Rgb16, ColorSpace::Srgb, out)
                        .map_err(rendom_render::error::of_image)?,
                )
            }
            FileFormat::Png8Fast => {
                let mut out = Vec::with_capacity(src.len());
                for &x in src {
                    out.push((x.clamp(0.0, 1.0) * 255.0).round() as u8);
                }
                Some(
                    Image::from_u8(drawn.picture.size(), PixelFormat::Rgb8, ColorSpace::Srgb, out)
                        .map_err(rendom_render::error::of_image)?,
                )
            }
            FileFormat::Exr => None,
        };
        if let Some(image) = converted {
            let mut ready = Frame::new(drawn.frame.size(), drawn.frame.metadata().clone());
            ready
                .add_layer(Layer::color(image).map_err(rendom_render::error::of_image)?)
                .map_err(rendom_render::error::of_image)?;
            return Ok(ready);
        }
    }
    for_file(drawn, format)
}

/// Gives a frame to the writer. Its ticket is finished or failed in the writer's own thread, right after the file has
/// its final name; a frame that the writer does not take fails here.
#[allow(clippy::too_many_arguments)]
fn hand_to_writer(
    writer: &FrameWriter,
    out_dir: &Path,
    format: FileFormat,
    ready: Frame,
    ticket: FrameTicket,
    frame: u32,
    started_at: Instant,
    outcomes: &mpsc::Sender<WriteOutcome>,
    write_us: Arc<AtomicU64>,
) {
    let submitted_at = Instant::now();
    let target = build_output_target(frame_file_path(out_dir, frame, format), format);
    let write_job = FrameWriteJob {
        frame: ready,
        targets: vec![target],
    };
    let ticket = Arc::new(Mutex::new(Some(ticket)));
    let failed = move |ticket: FrameTicket, output_error: &OutputError| {
        let error = DrawError::with_details(
            output_error.code.as_str(),
            &output_error.message,
            &output_error.next_step,
        );
        WriteOutcome::Failed {
            frame,
            output_error: output_error.clone(),
            outcome: ticket.fail(error),
        }
    };
    let (of_writer, tell) = (ticket.clone(), outcomes.clone());
    let done = move |frame: u32, result: &Result<(), OutputError>| {
        write_us.fetch_add(submitted_at.elapsed().as_micros() as u64, Ordering::Relaxed);
        let Some(ticket) = of_writer.lock().unwrap().take() else {
            return;
        };
        let _ = tell.send(match result {
            Ok(()) => WriteOutcome::Done {
                frame,
                outcome: ticket.finish_with_duration(started_at.elapsed()),
            },
            Err(error) => failed(ticket, error),
        });
    };
    if let Err(error) = writer.submit_with_callback(write_job, done)
        && let Some(ticket) = ticket.lock().unwrap().take()
    {
        let _ = outcomes.send(failed(ticket, &error));
    }
}

fn tell_fast_limits(data: &mut Value, scene: &rendom_scene::Scene, quality: &Quality) {
    if quality.way != render::Way::Fast {
        return;
    }
    let sharp_mirrors = scene.film.rules == Some(2);
    let mut limits = vec![
        "Fast samples the camera and solid geometry at shutter open. Moving grains can still streak.",
        if sharp_mirrors {
            "Fast traces one reflected segment and approximates the light of rough reflections. Clear screens transmit straight through. Use Final for surface depth of field and multiple light bounces."
        } else {
            "Fast uses local highlights, one approximate diffuse bounce, and one reflected ray on water. It omits transmission, surface depth of field, and multi-bounce lighting."
        },
    ];
    if scene
        .objects
        .iter()
        .any(|o| matches!(o.build, rendom_scene::Build::Points { .. }))
    {
        limits.push("Grains appear directly and are absent from water, mirrors, and glass.");
    }
    if rendom_look::has_shafts(scene, None) {
        limits.push("Fast can show bands in high-contrast fog beams and mottling on foreground silhouettes. Use Final for those shots.");
    }
    let fields = scene
        .objects
        .iter()
        .filter(|o| o.is_film_field())
        .map(|o| o.name.as_str())
        .collect::<Vec<_>>();
    let boxed = scene
        .objects
        .iter()
        .filter(|o| {
            matches!(
                o.build,
                rendom_scene::Build::Field { shape: Some(_), .. }
                    | rendom_scene::Build::Letters { .. }
            ) || !o.shapes().1.is_empty()
        })
        .map(|o| o.name.as_str())
        .collect::<Vec<_>>();
    let copies = scene
        .objects
        .iter()
        .filter(|o| {
            let rendom_scene::Build::Copies { of, hang: None, .. } = &o.build else {
                return false;
            };
            !of.iter().all(|name| {
                scene.models.get(name).is_some_and(|parts| {
                    parts
                        .first()
                        .is_some_and(|p| matches!(p.build, rendom_scene::Build::Mesh { .. }))
                })
            })
        })
        .map(|o| o.name.as_str())
        .collect::<Vec<_>>();
    let mirror_only = scene
        .objects
        .iter()
        .filter(|o| o.seen == rendom_scene::Seen::Mirror)
        .map(|o| o.name.as_str())
        .collect::<Vec<_>>();
    let mut limits: Vec<String> = limits.into_iter().map(str::to_owned).collect();
    if !fields.is_empty() {
        limits.push(format!(
            "Fast DOES NOT DRAW these distance fields, they are missing in the picture. Bake each once with `rendom bake form NAME`. {}",
            fields.join(", ")
        ));
    }
    if !boxed.is_empty() {
        limits.push(format!(
            "Fast shows bounds where these shapes have no raster mesh. {}",
            boxed.join(", ")
        ));
    }
    if !copies.is_empty() {
        limits.push(format!(
            "Fast draws bounds for copied models. {}",
            copies.join(", ")
        ));
    }
    if !mirror_only.is_empty() {
        let reflectors = if sharp_mirrors { "Fast reflections" } else { "Water reflections" };
        limits.push(format!(
            "{reflectors} can show these mirror-only objects. {}",
            mirror_only.join(", ")
        ));
    }
    for limit in &limits {
        log("render", limit);
    }
    data["fast_limits"] = json!(limits);
}

fn execute(asked: &Asked, quality_name: &str, usage: &str) -> Result<(Value, Vec<String>), Error> {
    let wall_start = Instant::now();
    let load = if asked.dry_run { load::preview_file } else { load::snapshot_file };
    let (snapshot, loaded, loaded_time) = load(&asked.scene, asked.time.as_deref(), usage)?;
    let film = snapshot.film();
    let Film { scene, time, folder, .. } = film;
    let quality = resolve_quality(Some(quality_name), asked.samples)?.for_frame(scene.frame);
    if let Some(err) = Error::all(quality.check(scene)) {
        return Err(err);
    }
    if matches!(quality.way, rendom_render::Way::Fast)
        && !scene.light_zones.is_empty()
        && !asked.live_light
        && !asked.dry_run
    {
        let stale: Vec<String> = rendom_render::check_film_light_zones(film)
            .into_iter()
            .filter(|z| z.state != rendom_render::ZoneState::Fresh)
            .map(|z| format!("{} ({:?})", z.name, z.state).to_lowercase())
            .collect();
        if !stale.is_empty() {
            return Err(Error::new(
                Failure::Refused,
                "light.stale",
                format!("baked light zones are not up to date: {}", stale.join(", ")),
                format!(
                    "bake first: rendom bake light --scene {}; or draw with live bounce: pass --live-light",
                    shown(&asked.scene)
                ),
            ));
        }
    }
    has_these_samples(asked, quality_name, &quality)?;

    let (start_frame, end_frame) = match asked.range.as_deref() {
        Some(spec) => parse_range(spec, time, usage)?,
        None => (0, total_frames(time)?),
    };
    let frame_count = end_frame - start_frame;

    if let Some(video_path) = asked.video.as_deref() {
        return execute_video_pipe(
            asked,
            video_path,
            &loaded,
            &snapshot,
            quality_name,
            &quality,
            &loaded_time,
            start_frame,
            end_frame,
            wall_start,
        );
    }

    if asked.dry_run {
        return dry_run_answer(
            film,
            asked,
            &loaded,
            quality_name,
            &quality,
            &loaded_time,
            start_frame,
            end_frame,
        );
    }

    // What a killed process left: a whole film gets a normal name, unfinished files go. Files of
    // live peers are not touched.
    for film in rescue_finished_videos(&asked.out_dir).map_err(of_output)? {
        log("output", format!("a stopped export left a whole film; kept as {}", shown(&film)));
    }
    let cleaned_temps = cleanup_temp_files(&asked.out_dir).map_err(of_output)?;
    if cleaned_temps > 0 {
        log(
            "output",
            format!("removed {cleaned_temps} dead-process temp file(s)"),
        );
    }

    let speed = match asked.mode {
        JobMode::Full => Speed::Full,
        JobMode::Gentle => Speed::Gentle,
    };
    let gpu = rendom_render::open_device(DeviceOptions {
        speed,
        ..Default::default()
    })?;
    let card_info = gpu.info().clone();
    log(
        "gpu",
        format!(
            "{}, driver {}, mode {}",
            card_info.name,
            card_info.driver,
            mode_label(asked.mode)
        ),
    );

    let intervals = load::frame_tick_intervals(scene, time, start_frame..end_frame);
    let mut renderer = render::with_moment_ticks(&intervals, || Renderer::new(&gpu, film, &quality))?;
    for note in renderer.notes() {
        log("bake", note);
    }
    for warning in renderer.warnings() {
        let place = warning
            .place
            .as_ref()
            .map(|p| format!("{}:{}: ", p.file, p.line))
            .unwrap_or_default();
        log("shader", format!("warning: {place}{}", warning.message));
    }
    let mut camera_warnings = crate::commands::form::camera_bake_warnings(scene, &time.strikes, folder, &asked.scene);
    camera_warnings.extend(crate::commands::form::left_out_warning(scene, quality.way));
    for warning in &camera_warnings {
        log("mesh", format!("warning: {} ({})", warning.message, warning.next));
    }
    if !asked.memory {
        renderer.remember(0);
    }
    let shaders = renderer.shaders().to_vec();
    log("shader", format!("{}, from {} files", crate::still::cost_of(renderer.costs()), shaders.len()));

    let identities = super::drawn::film_identities(film, &shaders, renderer.caches(), &renderer.pictures(), &quality, start_frame..end_frame)?;
    let frame_specs = (start_frame..end_frame).zip(identities);
    let frame_specs = frame_specs.map(|(frame, own)| FrameSpec::new(frame, kept(&own))).collect();

    let finishers_count = finisher_workers(quality.file);
    let writers_count = writer_workers(quality.file);
    let job_spec = JobSpec::new(frame_specs).with_config(JobConfig {
        mode: asked.mode,
        order: asked.order.clone(),
        max_attempts: asked.max_attempts,
        max_in_flight_per_worker: GPU_IN_FLIGHT_LIMIT
            + finishers_count
            + FINISHERS_MAX_WAITING
            + writer_max_waiting(quality.file),
        ..JobConfig::default()
    });

    // read before the first new frame takes the place of an old one
    let records = recorded_frames(&asked.job_dir).map_err(of_job)?;
    let out_dir_for_verify = asked.out_dir.clone();
    let file_format = quality.file;
    let queue = JobQueue::open_with_verify(&asked.job_dir, job_spec, move |rec: &FrameRecord| {
        verify_existing_frame(&out_dir_for_verify, rec.frame, file_format)
    })
    .map_err(of_job)?;

    write_job_manifest(
        asked,
        quality_name,
        &quality,
        &loaded_time,
        start_frame,
        end_frame,
        snapshot.revision(),
        &shaders,
    )?;

    let plan = queue.plan().clone();
    log("jobs", &plan.summary_message);
    let other_engine = OtherEngine::among(&plan.out_of_date, &records);
    if !other_engine.frames.is_empty() {
        log("jobs", other_engine.words());
    }

    if plan.nothing_to_draw {
        let progress = queue.progress().map_err(of_job)?;
        let message = format!(
            "All {} frames are already up to date; nothing to draw.",
            plan.up_to_date
        );
        log("cli", &message);
        let next = next_commands(asked, quality_name, start_frame, end_frame);
        let mut data = json!({
            "dry_run": false,
            "scene": shown(&asked.scene),
            "time": shown(&loaded_time.path),
            "time_from_default": loaded_time.defaulted,
            "time_note": loaded_time.source_note(),
            "quality": quality_name,
            "mode": mode_label(asked.mode),
            "out_dir": shown(&asked.out_dir),
            "job_dir": shown(&asked.job_dir),
            "range": [start_frame, end_frame],
            "frame_count": frame_count,
            "size": quality.size,
            "samples": quality.samples,
            "format": format_extension(quality.file),
            "nothing_to_draw": true,
            "status_message": message,
            "drawn_by_this_worker": 0,
            "plan": plan_json(&plan),
            "progress": progress_json(&progress),
            "gpu_ms": 0.0,
            "gpu_idle_ms": 0.0,
            "loop_wall_ms": 0.0,
            "gpu_idle_share": 0.0,
            "wall_ms": wall_start.elapsed().as_secs_f64() * 1e3,
            "passes": [],
            "card": {"name": card_info.name, "driver": card_info.driver},
        });
        loaded.tell(&mut data);
        tell_fast_limits(&mut data, scene, &quality);
        if !camera_warnings.is_empty() {
            data["warnings"] = json!(camera_warnings);
        }
        return Ok((data, next));
    }

    let _stop_guard = StopGuard::install();
    let writer = FrameWriter::new(FrameWriterConfig {
        workers: writers_count,
        max_waiting_frames: writer_max_waiting(quality.file),
    })
    .map_err(of_output)?;

    let (outcome_tx, outcome_rx) = mpsc::channel::<WriteOutcome>();
    let finish_cpu_us = Arc::new(AtomicU64::new(0));
    let write_queue_us = Arc::new(AtomicU64::new(0));
    let mut gpu_queue: VecDeque<GpuInFlight> = VecDeque::with_capacity(GPU_IN_FLIGHT_LIMIT);
    let mut pending_writes: usize = 0;
    let mut drawn_by_this_worker: u64 = 0;
    let mut late_ignored: u64 = 0;
    let mut total_gpu_ms: f64 = 0.0;
    let mut first_frame_info: Option<(u32, f64, f64)> = None;
    let mut first_frame_finished_at: Option<Instant> = None;
    let mut gpu_finish_wall_ms: f64 = 0.0;
    let mut gpu_start_wall_ms: f64 = 0.0;
    let mut finisher_send_wall_ms: f64 = 0.0;
    // frames that read something from the memory, the samples they read, and the most bytes it took
    let mut remembered: (u64, u64, u64) = (0, 0, 0);
    // why the other frames read nothing or not all, and the least room on the card
    let mut forgotten: BTreeMap<&str, u64> = BTreeMap::new();
    let mut least_room = u64::MAX;
    let mut pass_totals: BTreeMap<String, (f64, u64)> = BTreeMap::new();
    let mut focus_off: Option<&'static str> = None;
    let mut first_gpu_start: Option<Instant> = None;
    let mut last_gpu_finish: Option<Instant> = None;
    let mut queue_commit_error: Option<Error> = None;
    let mut stopped_by_signal = false;

    let drain_outcomes = |rx: &mpsc::Receiver<WriteOutcome>,
                              pending: &mut usize,
                              drawn: &mut u64,
                              late: &mut u64,
                              commit_err: &mut Option<Error>| {
        while let Ok(ev) = rx.try_recv() {
            *pending = pending.saturating_sub(1);
            handle_write_outcome(ev, drawn, late, commit_err);
        }
    };

    let expected_integrity = IntegrityConfig {
        expected_size: Some(
            rendom_image::Extent2D::new(quality.size[0], quality.size[1])
                .map_err(rendom_render::error::of_image)?,
        ),
        ..Default::default()
    };

    let playback = if quality_name == Quality::FILM
        && quality.file == FileFormat::Png16Small
        && std::env::var_os("RENDOM_SHADERS").is_none()
    {
        let settings = super::cache::settings::Settings::read().unwrap_or_default();
        super::cache::settings::disk_for_scene(settings.disk(), &asked.scene)
            .and_then(|(disk, scene)| super::cache::writer::Writer::start(disk, scene, 0))
    } else {
        None
    };
    let finishers = Finishers::new(
        finishers_count,
        writer,
        asked.out_dir.clone(),
        quality.file,
        expected_integrity,
        playback.as_ref().map(super::cache::writer::Writer::publisher),
        outcome_tx,
        finish_cpu_us.clone(),
        write_queue_us.clone(),
    )?;

    // Main zero-sleep overlapped loop:
    // - Up to GPU_IN_FLIGHT_LIMIT (2) frames submitted to Renderer simultaneously.
    // - Completed GPU frames go to Finishers, which check them and hand them to FrameWriter.
    // - FrameTicket is finished or failed inside FrameWriter's per-frame callback ONLY after
    //   the frame file reaches its final path on disk (or fails).
    loop {
        drain_outcomes(
            &outcome_rx,
            &mut pending_writes,
            &mut drawn_by_this_worker,
            &mut late_ignored,
            &mut queue_commit_error,
        );
        if queue_commit_error.is_some() {
            break;
        }
        if stop_requested() {
            stopped_by_signal = true;
            // Release any queued GPU tickets cleanly; in-flight writes finish in `drop(finishers)`.
            gpu_queue.clear();
            break;
        }

        // Fill GPU pipeline up to GPU_IN_FLIGHT_LIMIT without blocking if work is already in flight.
        let mut queue_status = None;
        while gpu_queue.len() < GPU_IN_FLIGHT_LIMIT && !stop_requested() {
            match queue.try_claim().map_err(of_job)? {
                ClaimStatus::Claimed(ticket) => {
                    let frame = ticket.frame();
                    let gpu_started_at = Instant::now();
                    if first_gpu_start.is_none() {
                        first_gpu_start = Some(gpu_started_at);
                    }
                    let t_start = Instant::now();
                    match renderer.start(frame) {
                        Ok(started) => {
                            gpu_start_wall_ms += t_start.elapsed().as_secs_f64() * 1e3;
                            gpu_queue.push_back(GpuInFlight {
                                ticket,
                                started,
                                frame,
                                gpu_started_at,
                            });
                        }
                        Err(err) => {
                            fail_ticket_from_error(ticket, &err)?;
                        }
                    }
                }
                status => {
                    queue_status = Some(status);
                    break;
                }
            }
        }

        // Finish the oldest GPU frame while the newer frame (if any) executes on the GPU.
        if let Some(in_flight) = gpu_queue.pop_front() {
            let t_fin = Instant::now();
            match renderer.finish(in_flight.started) {
                Ok(drawn) => {
                    let finished_at = Instant::now();
                    gpu_finish_wall_ms += finished_at.duration_since(t_fin).as_secs_f64() * 1e3;
                    last_gpu_finish = Some(finished_at);
                    total_gpu_ms += drawn.report.gpu_ms;
                    if first_frame_info.is_none() {
                        first_frame_info = Some((
                            in_flight.frame,
                            drawn.report.gpu_ms,
                            finished_at.duration_since(in_flight.gpu_started_at).as_secs_f64() * 1e3,
                        ));
                        first_frame_finished_at = Some(finished_at);
                    }
                    remembered.0 += u64::from(drawn.remembered.read > 0);
                    remembered.1 += u64::from(drawn.remembered.read);
                    remembered.2 = remembered.2.max(drawn.remembered.bytes);
                    least_room = least_room.min(drawn.remembered.room);
                    if !drawn.remembered.why.is_empty() {
                        *forgotten.entry(drawn.remembered.why).or_default() += 1;
                    }
                    if focus_off.is_none() {
                        focus_off = drawn.focus_off;
                    }
                    for p in &drawn.report.passes {
                        let entry = pass_totals.entry(p.name.clone()).or_insert((0.0, 0));
                        entry.0 += p.ms;
                        entry.1 += u64::from(p.runs);
                    }

                    // Checked, converted and written beside this thread, which goes on feeding the card.
                    pending_writes += 1;
                    let t_send = Instant::now();
                    finishers.take(Finished {
                        ticket: in_flight.ticket,
                        drawn,
                        frame: in_flight.frame,
                        gpu_started_at: in_flight.gpu_started_at,
                    });
                    finisher_send_wall_ms += t_send.elapsed().as_secs_f64() * 1e3;
                }
                Err(err) => {
                    last_gpu_finish = Some(Instant::now());
                    fail_ticket_from_error(in_flight.ticket, &err)?;
                }
            }
            continue;
        }

        // GPU queue is empty. Decide whether to wait for our own writes, wait for peers, or exit.
        if pending_writes > 0 {
            // Event-driven block until one background FrameWriter callback commits its ticket.
            match outcome_rx.recv() {
                Ok(ev) => {
                    pending_writes = pending_writes.saturating_sub(1);
                    handle_write_outcome(
                        ev,
                        &mut drawn_by_this_worker,
                        &mut late_ignored,
                        &mut queue_commit_error,
                    );
                    if queue_commit_error.is_some() {
                        break;
                    }
                    continue;
                }
                Err(_) => break,
            }
        }

        match queue_status {
            Some(ClaimStatus::Finished) | Some(ClaimStatus::Stopped) => break,
            Some(ClaimStatus::Waiting {
                peer_in_flight, ..
            }) if peer_in_flight > 0 => {
                // OS-event wait (zero fixed sleep) until a peer finishes, crashes, or hangs.
                match queue.claim().map_err(of_job)? {
                    ClaimStatus::Claimed(ticket) => {
                        let frame = ticket.frame();
                        let gpu_started_at = Instant::now();
                        if first_gpu_start.is_none() {
                            first_gpu_start = Some(gpu_started_at);
                        }
                        match renderer.start(frame) {
                            Ok(started) => {
                                gpu_queue.push_back(GpuInFlight {
                                    ticket,
                                    started,
                                    frame,
                                    gpu_started_at,
                                });
                            }
                            Err(err) => {
                                fail_ticket_from_error(ticket, &err)?;
                            }
                        }
                    }
                    ClaimStatus::Finished | ClaimStatus::Stopped => break,
                    ClaimStatus::AtCapacity { .. } | ClaimStatus::Waiting { .. } => {}
                }
            }
            Some(ClaimStatus::Waiting { .. }) | Some(ClaimStatus::AtCapacity { .. }) | None => {
                // Re-check queue state cleanly before exiting.
                match queue.try_claim().map_err(of_job)? {
                    ClaimStatus::Claimed(ticket) => {
                        let frame = ticket.frame();
                        let gpu_started_at = Instant::now();
                        if first_gpu_start.is_none() {
                            first_gpu_start = Some(gpu_started_at);
                        }
                        match renderer.start(frame) {
                            Ok(started) => {
                                gpu_queue.push_back(GpuInFlight {
                                    ticket,
                                    started,
                                    frame,
                                    gpu_started_at,
                                });
                            }
                            Err(err) => {
                                fail_ticket_from_error(ticket, &err)?;
                            }
                        }
                    }
                    ClaimStatus::Finished | ClaimStatus::Stopped => break,
                    ClaimStatus::Waiting {
                        peer_in_flight: 0,
                        own_in_flight: 0,
                    } => break,
                    _ => {}
                }
            }
            Some(ClaimStatus::Claimed(_)) => unreachable!(),
        }
    }

    // Wait for all remaining background writes to complete and drain outcomes.
    drop(finishers);
    while let Ok(ev) = outcome_rx.recv() {
        pending_writes = pending_writes.saturating_sub(1);
        handle_write_outcome(
            ev,
            &mut drawn_by_this_worker,
            &mut late_ignored,
            &mut queue_commit_error,
        );
    }
    let all_files_done = Instant::now();
    if let Some(playback) = playback {
        playback.finish();
    }

    if stopped_by_signal {
        let _ = cleanup_temp_files(&asked.out_dir);
        let resume_cmd = resume_command_line(asked, quality_name, start_frame, end_frame);
        return Err(Error::new(
            Failure::Refused,
            "render.stopped",
            format!("render stopped cleanly after committing {drawn_by_this_worker} frame(s)"),
            format!("resume with: {resume_cmd}"),
        ));
    }

    if let Some(err) = queue_commit_error {
        return Err(err);
    }

    let progress = queue.progress().map_err(of_job)?;
    let failed_frames = queue.failed_frames().map_err(of_job)?;
    let loop_wall_ms = match (first_gpu_start, last_gpu_finish) {
        (Some(start), Some(end)) if end >= start => (end - start).as_secs_f64() * 1e3,
        _ => 0.0,
    };
    let files_wall_ms = first_gpu_start
        .map_or(0.0, |start| all_files_done.saturating_duration_since(start).as_secs_f64() * 1e3);
    let write_drain_ms = last_gpu_finish
        .map_or(0.0, |end| all_files_done.saturating_duration_since(end).as_secs_f64() * 1e3);
    let gpu_idle_ms = (loop_wall_ms - total_gpu_ms).max(0.0);
    let gpu_idle_share = if loop_wall_ms > 0.0 {
        (gpu_idle_ms / loop_wall_ms).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let steady = first_frame_info.and_then(|(first_f, first_gpu_ms, first_wall_ms)| {
        let count = drawn_by_this_worker.saturating_sub(1);
        let steady_gpu_ms = (total_gpu_ms - first_gpu_ms).max(0.0);
        let steady_files_ms = first_frame_finished_at
            .map_or(0.0, |t| all_files_done.saturating_duration_since(t).as_secs_f64() * 1e3);
        let gpu_per = if count > 0 { steady_gpu_ms / count as f64 } else { 0.0 };
        let files_per = if count > 0 { steady_files_ms / count as f64 } else { 0.0 };
        let overhead_pct = if gpu_per > 0.0 {
            (files_per - gpu_per) / gpu_per * 100.0
        } else {
            0.0
        };
        Some(json!({
            "first_frame": {
                "frame": first_f,
                "gpu_ms": first_gpu_ms,
                "wall_ms": first_wall_ms,
            },
            "steady_frames": count,
            "steady_gpu_ms_per_frame": gpu_per,
            "steady_files_ms_per_frame": files_per,
            "overhead_pct": overhead_pct,
            "files_wall_ms": files_wall_ms,
            "write_drain_ms": write_drain_ms,
            "gpu_start_ms": gpu_start_wall_ms,
            "gpu_finish_ms": gpu_finish_wall_ms,
            "finisher_send_ms": finisher_send_wall_ms,
            "check_convert_cpu_ms": finish_cpu_us.load(Ordering::Relaxed) as f64 / 1e3,
            "write_wall_sum_ms": write_queue_us.load(Ordering::Relaxed) as f64 / 1e3,
            "finisher_workers": finishers_count,
            "writer_workers": writers_count,
        }))
    });

    if !failed_frames.is_empty() {
        let resume_cmd = resume_command_line(asked, quality_name, start_frame, end_frame);
        let errors: Vec<Error> = failed_frames
            .iter()
            .map(|f| failed_frame_to_error(f, &resume_cmd))
            .collect();
        return Err(Error::all(errors).expect("non-empty failed_frames"));
    }

    let trace_shadow_ms: f64 = pass_totals
        .iter()
        .filter(|(name, _)| matches!(name.as_str(), "trace" | "shadow"))
        .map(|(_, (ms, _))| *ms)
        .sum();
    let passes: Vec<Value> = pass_totals
        .into_iter()
        .map(|(name, (ms, runs))| json!({ "name": name, "ms": ms, "runs": runs }))
        .collect();

    let mut status_message = format!(
        "Finished {}/{} frames (this worker drew {}, {} of them with remembered light, {:.1} frames/h, GPU idle {:.1}%).",
        progress.done,
        progress.total,
        drawn_by_this_worker,
        remembered.0,
        progress.frames_per_hour,
        gpu_idle_share * 100.0,
    );
    if !other_engine.frames.is_empty() {
        status_message += &format!(
            " {} of the frames were drawn anew because another version of the engine had drawn them.",
            other_engine.frames.len()
        );
    }
    log("cli", &status_message);

    let next = next_commands(asked, quality_name, start_frame, end_frame);
    let mut data = json!({
        "dry_run": false,
        "scene": shown(&asked.scene),
        "time": shown(&loaded_time.path),
        "time_from_default": loaded_time.defaulted,
        "time_note": loaded_time.source_note(),
        "quality": quality_name,
        "mode": mode_label(asked.mode),
        "out_dir": shown(&asked.out_dir),
        "job_dir": shown(&asked.job_dir),
        "range": [start_frame, end_frame],
        "frame_count": frame_count,
        "size": quality.size,
        "samples": quality.samples,
        "format": format_extension(quality.file),
        "nothing_to_draw": false,
        "status_message": status_message,
        "drawn_by_this_worker": drawn_by_this_worker,
        "late_results_ignored": late_ignored,
        "by_another_engine": other_engine.json(),
        "plan": plan_json(&plan),
        "progress": progress_json(&progress),
        "remembered": {"frames": remembered.0, "samples": remembered.1, "bytes": remembered.2,
            "others": forgotten, "least_room": if least_room == u64::MAX { 0 } else { least_room }},
        "gpu_ms": total_gpu_ms,
        "gpu_idle_ms": gpu_idle_ms,
        "loop_wall_ms": loop_wall_ms,
        "files_wall_ms": files_wall_ms,
        "write_drain_ms": write_drain_ms,
        "gpu_idle_share": gpu_idle_share,
        "pipeline": steady,
        "wall_ms": wall_start.elapsed().as_secs_f64() * 1e3,
        "passes": passes,
        "card": {"name": card_info.name, "driver": card_info.driver},
    });
    loaded.tell(&mut data);
    tell_fast_limits(&mut data, scene, &quality);
    if !camera_warnings.is_empty() {
        data["warnings"] = json!(camera_warnings);
    }
    if let Some(reason) = focus_off {
        log("speed", reason.to_owned());
        data["focus_off"] = json!(reason);
    }
    if let Some(note) = crate::commands::speed::field_note(
            scene,
            &asked.scene,
            trace_shadow_ms,
            total_gpu_ms,
            drawn_by_this_worker,
        )
    {
        log("speed", note.clone());
        data["note"] = json!(note);
    }
    Ok((data, next))
}

/// Direct GPU 8-bit `Rgba8` readback -> async NVENC/libx264 `VideoPipe` streaming with 0 temp PNGs.
#[allow(clippy::too_many_arguments)]
fn execute_video_pipe(
    asked: &Asked,
    video_path: &Path,
    loaded: &Loaded,
    snapshot: &rendom_scene::Snapshot,
    quality_name: &str,
    quality: &Quality,
    loaded_time: &crate::commands::LoadedTime,
    start_frame: u32,
    end_frame: u32,
    wall_start: Instant,
) -> Result<(Value, Vec<String>), Error> {
    let film = snapshot.film();
    let Film { scene, time, folder, .. } = film;
    let frame_count = end_frame - start_frame;
    let [width, height] = quality.size;

    if asked.dry_run {
        let mut data = json!({
            "dry_run": true,
            "scene": shown(&asked.scene),
            "time": shown(&loaded_time.path),
            "time_from_default": loaded_time.defaulted,
            "time_note": loaded_time.source_note(),
            "quality": quality_name,
            "mode": mode_label(asked.mode),
            "video": shown(video_path),
            "sound": !scene.sounds.is_empty(),
            "range": [start_frame, end_frame],
            "frame_count": frame_count,
            "size": quality.size,
            "samples": quality.samples,
            "status_message": format!("Would stream {frame_count} frames directly to {}.", shown(video_path)),
        });
        loaded.tell(&mut data);
        tell_fast_limits(&mut data, scene, quality);
        return Ok((data, vec![]));
    }

    let audio = super::scene::sound::video_track(snapshot, &asked.scene, start_frame, end_frame)?;
    let speed = match asked.mode {
        JobMode::Full => Speed::Full,
        JobMode::Gentle => Speed::Gentle,
    };
    let gpu = rendom_render::open_device(DeviceOptions {
        speed,
        ..Default::default()
    })?;
    let card_info = gpu.info().clone();
    log(
        "gpu",
        format!(
            "{}, driver {}, mode {}",
            card_info.name,
            card_info.driver,
            mode_label(asked.mode)
        ),
    );

    let intervals = load::frame_tick_intervals(scene, time, start_frame..end_frame);
    let mut renderer = render::with_moment_ticks(&intervals, || Renderer::new(&gpu, film, quality))?;
    for note in renderer.notes() {
        log("bake", note);
    }
    for warning in renderer.warnings() {
        let place = warning
            .place
            .as_ref()
            .map(|p| format!("{}:{}: ", p.file, p.line))
            .unwrap_or_default();
        log("shader", format!("warning: {place}{}", warning.message));
    }
    let mut camera_warnings =
        crate::commands::form::camera_bake_warnings(scene, &time.strikes, folder, &asked.scene);
    camera_warnings.extend(crate::commands::form::left_out_warning(scene, quality.way));
    for warning in &camera_warnings {
        log("mesh", format!("warning: {} ({})", warning.message, warning.next));
    }
    if !asked.memory {
        renderer.remember(0);
    }
    renderer.set_picture_out(PictureOut::Rgba8)?;
    let shaders = renderer.shaders().to_vec();
    log(
        "shader",
        format!(
            "{}, from {} files",
            crate::still::cost_of(renderer.costs()),
            shaders.len()
        ),
    );

    let pipe_cfg = VideoPipeConfig::h264_bt709(width, height, time.rate.parts())
        .with_expected_frames(frame_count as usize);
    let mut pipe = VideoPipe::start_with_audio(
        video_path, pipe_cfg, audio.as_ref().map(|track| track.path.as_path()),
    ).map_err(of_output)?;
    log(
        "video",
        format!(
            "streaming {}x{} ({frame_count} frames) to {} via {}",
            width,
            height,
            shown(video_path),
            pipe.encoder_name()
        ),
    );

    let _stop_guard = StopGuard::install();
    let mut gpu_queue: VecDeque<(u32, Started, Instant)> = VecDeque::with_capacity(GPU_IN_FLIGHT_LIMIT);
    let mut next_frame = start_frame;
    let mut drawn_count: u64 = 0;
    let mut total_gpu_ms: f64 = 0.0;
    let mut gpu_start_wall_ms: f64 = 0.0;
    let mut gpu_finish_wall_ms: f64 = 0.0;
    let mut pipe_push_wall_ms: f64 = 0.0;
    let mut first_gpu_start: Option<Instant> = None;
    let mut first_frame_info: Option<(u32, f64, f64)> = None;
    let mut first_frame_finished_at: Option<Instant> = None;
    let mut last_gpu_finish: Option<Instant> = None;
    let mut pass_totals: BTreeMap<String, (f64, u64)> = BTreeMap::new();
    let mut stopped_by_signal = false;

    loop {
        if stop_requested() {
            stopped_by_signal = true;
            gpu_queue.clear();
            break;
        }

        while gpu_queue.len() < GPU_IN_FLIGHT_LIMIT && next_frame < end_frame && !stop_requested() {
            let f = next_frame;
            next_frame += 1;
            let t_start = Instant::now();
            if first_gpu_start.is_none() {
                first_gpu_start = Some(t_start);
            }
            let started = renderer.start(f)?;
            gpu_start_wall_ms += t_start.elapsed().as_secs_f64() * 1e3;
            gpu_queue.push_back((f, started, t_start));
        }

        let Some((frame, started, gpu_started_at)) = gpu_queue.pop_front() else {
            break;
        };

        let mut buf = pipe.take_buffer();
        let t_fin = Instant::now();
        let report = renderer.finish_rgba8(started, &mut buf)?;
        let finished_at = Instant::now();
        gpu_finish_wall_ms += finished_at.duration_since(t_fin).as_secs_f64() * 1e3;
        last_gpu_finish = Some(finished_at);
        total_gpu_ms += report.gpu_ms;
        if first_frame_info.is_none() {
            first_frame_info = Some((
                frame,
                report.gpu_ms,
                finished_at.duration_since(gpu_started_at).as_secs_f64() * 1e3,
            ));
            first_frame_finished_at = Some(finished_at);
        }
        for p in &report.passes {
            let entry = pass_totals.entry(p.name.clone()).or_insert((0.0, 0));
            entry.0 += p.ms;
            entry.1 += u64::from(p.runs);
        }

        let t_push = Instant::now();
        pipe.push_raw_owned(buf).map_err(of_output)?;
        pipe_push_wall_ms += t_push.elapsed().as_secs_f64() * 1e3;
        drawn_count += 1;
    }

    if stopped_by_signal {
        drop(pipe);
        return Err(Error::new(
            Failure::Refused,
            "render.stopped",
            format!("video render stopped cleanly after {drawn_count} frame(s)"),
            "re-run the render --video command",
        ));
    }

    let summary = pipe.finish().map_err(of_output)?;
    let all_done = Instant::now();
    gpu.check().map_err(rendom_render::error::of_card)?;

    let loop_wall_ms = match (first_gpu_start, last_gpu_finish) {
        (Some(s), Some(e)) if e >= s => (e - s).as_secs_f64() * 1e3,
        _ => 0.0,
    };
    let total_encode_wall_ms = first_gpu_start
        .map_or(0.0, |s| all_done.saturating_duration_since(s).as_secs_f64() * 1e3);
    let gpu_idle_ms = (loop_wall_ms - total_gpu_ms).max(0.0);
    let gpu_idle_share = if loop_wall_ms > 0.0 {
        (gpu_idle_ms / loop_wall_ms).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let steady = first_frame_info.map(|(first_f, first_gpu_ms, first_wall_ms)| {
        let count = drawn_count.saturating_sub(1);
        let steady_gpu_ms = (total_gpu_ms - first_gpu_ms).max(0.0);
        let steady_loop_ms = first_frame_finished_at
            .zip(last_gpu_finish)
            .map_or(0.0, |(a, b)| b.saturating_duration_since(a).as_secs_f64() * 1e3);
        let steady_total_ms = first_frame_finished_at
            .map_or(0.0, |a| all_done.saturating_duration_since(a).as_secs_f64() * 1e3);
        let gpu_per = if count > 0 { steady_gpu_ms / count as f64 } else { 0.0 };
        let loop_per = if count > 0 { steady_loop_ms / count as f64 } else { 0.0 };
        let total_per = if count > 0 { steady_total_ms / count as f64 } else { 0.0 };
        let overhead_ms = (loop_per - gpu_per).max(0.0);
        let pipe_push_per = if drawn_count > 0 {
            pipe_push_wall_ms / drawn_count as f64
        } else {
            0.0
        };
        let pipe_write_per = if summary.frames_written > 0 {
            summary.write_ms / summary.frames_written as f64
        } else {
            0.0
        };
        json!({
            "first_frame": {
                "frame": first_f,
                "gpu_ms": first_gpu_ms,
                "wall_ms": first_wall_ms,
            },
            "steady_frames": count,
            "steady_gpu_ms_per_frame": gpu_per,
            "steady_loop_ms_per_frame": loop_per,
            "steady_total_ms_per_frame": total_per,
            "steady_overhead_ms_per_frame": overhead_ms,
            "gpu_start_ms": gpu_start_wall_ms,
            "gpu_finish_ms": gpu_finish_wall_ms,
            "pipe_push_ms_per_frame": pipe_push_per,
            "pipe_write_ms_per_frame": pipe_write_per,
            "pipe_drain_ms": summary.drain_ms,
        })
    });

    let trace_shadow_ms = ["trace", "shadow"].into_iter()
        .filter_map(|name| pass_totals.get(name).map(|&(ms, _)| ms)).sum();
    let passes: Vec<Value> = pass_totals
        .into_iter()
        .map(|(name, (ms, runs))| json!({ "name": name, "ms": ms, "runs": runs }))
        .collect();
    let status_message = format!(
        "Streamed {}/{} frames to {} via {} in {:.2} s (GPU {:.1} ms, drain {:.1} ms, 0 temp PNGs).",
        summary.frames_written,
        frame_count,
        shown(&summary.output_path),
        summary.encoder_name,
        total_encode_wall_ms / 1e3,
        total_gpu_ms,
        summary.drain_ms,
    );
    log("cli", &status_message);

    let mut data = json!({
        "dry_run": false,
        "scene": shown(&asked.scene),
        "time": shown(&loaded_time.path),
        "time_from_default": loaded_time.defaulted,
        "time_note": loaded_time.source_note(),
        "quality": quality_name,
        "mode": mode_label(asked.mode),
        "video": shown(&summary.output_path),
        "sound": audio.is_some(),
        "encoder": summary.encoder_name,
        "hardware_accelerated": summary.hardware_accelerated,
        "range": [start_frame, end_frame],
        "frame_count": frame_count,
        "frames_written": summary.frames_written,
        "size": quality.size,
        "samples": quality.samples,
        "status_message": status_message,
        "gpu_ms": total_gpu_ms,
        "gpu_idle_ms": gpu_idle_ms,
        "loop_wall_ms": loop_wall_ms,
        "total_encode_wall_ms": total_encode_wall_ms,
        "pipe_drain_ms": summary.drain_ms,
        "gpu_idle_share": gpu_idle_share,
        "pipeline": steady,
        "wall_ms": wall_start.elapsed().as_secs_f64() * 1e3,
        "passes": passes,
        "card": {"name": card_info.name, "driver": card_info.driver},
    });
    loaded.tell(&mut data);
    tell_fast_limits(&mut data, scene, quality);
    if !camera_warnings.is_empty() {
        data["warnings"] = json!(camera_warnings);
    }
    if let Some(note) = crate::commands::speed::field_note(&loaded.scene, &asked.scene, trace_shadow_ms, total_gpu_ms, drawn_count) {
        log("speed", &note);
        data["note"] = json!(note);
    }
    Ok((data, vec![]))
}

fn handle_write_outcome(
    ev: WriteOutcome,
    drawn: &mut u64,
    late: &mut u64,
    commit_err: &mut Option<Error>,
) {
    match ev {
        WriteOutcome::Done { frame, outcome } => match outcome {
            Ok(TicketFinish::Committed { progress }) => {
                *drawn += 1;
                let eta = match progress.time_left_secs {
                    Some(secs) => format!("{secs:.1}s left"),
                    None => "estimating".to_owned(),
                };
                log(
                    "render",
                    format!(
                        "frame {frame:05} done ({}/{}, {:.0} frames/h, {eta})",
                        progress.done, progress.total, progress.frames_per_hour
                    ),
                );
            }
            Ok(TicketFinish::LateIgnored) => {
                *late += 1;
                log("jobs", format!("frame {frame:05} late result ignored"));
            }
            Err(err) => {
                if commit_err.is_none() {
                    *commit_err = Some(of_job(err));
                }
            }
        },
        WriteOutcome::Refused { frame, error, outcome } => match outcome {
            Ok(TicketFail::LateIgnored) => *late += 1,
            Ok(_) => log("check", format!("frame {frame:05} is refused [{}]: {}", error.code, error.message)),
            Err(err) => {
                if commit_err.is_none() {
                    *commit_err = Some(of_job(err));
                }
            }
        },
        WriteOutcome::Failed {
            frame,
            output_error,
            outcome,
        } => match outcome {
            Ok(TicketFail::WillRetry {
                attempt,
                max_attempts,
            }) => {
                log(
                    "output",
                    format!(
                        "frame {frame:05} write failed (attempt {attempt}/{max_attempts}): {}",
                        output_error.message
                    ),
                );
            }
            Ok(TicketFail::PermanentlyFailed(failed)) => {
                log(
                    "output",
                    format!(
                        "frame {frame:05} failed after {} attempts [{}]: {}",
                        failed.attempts, failed.code, failed.message
                    ),
                );
            }
            Ok(TicketFail::LateIgnored) => {
                *late += 1;
            }
            Err(err) => {
                if commit_err.is_none() {
                    *commit_err = Some(of_job(err));
                }
            }
        },
    }
}

fn fail_ticket_from_error(ticket: FrameTicket, err: &Error) -> Result<(), Error> {
    let draw_err = DrawError::with_details(&err.code, &err.message, &err.next);
    ticket.fail(draw_err).map_err(of_job)?;
    Ok(())
}

fn failed_frame_to_error(failed: &FailedFrame, resume_cmd: &str) -> Error {
    Error::new(
        Failure::Engine,
        &failed.code,
        format!(
            "frame {} failed after {} attempt(s): {}",
            failed.frame, failed.attempts, failed.message
        ),
        format!("{} Then resume with: {resume_cmd}", failed.next_step),
    )
}

fn build_output_target(path: PathBuf, format: FileFormat) -> OutputTarget {
    match format {
        // Both are packed the fast way. The small way takes a thread twelve times as long for a picture of 1080x1920 and
        // saves a tenth of the file; the pixels are the same. It is said here and not in the quality, because whoever
        // looks for finished frames asks for their pixels: those of the small way stay good, and a film may have both.
        FileFormat::Png8Fast | FileFormat::Png16Small => OutputTarget::Png {
            path,
            layer_name: None,
            options: PngWriteOptions {
                compression: PngCompression::Fast,
                ..Default::default()
            },
        },
        FileFormat::Exr => OutputTarget::Exr {
            path,
            options: ExrWriteOptions::default(),
        },
    }
}

/// A clip has the same grain from its first frame to its last. So a folder that holds frames of it with another number of
/// samples takes no more of this number.
fn has_these_samples(asked: &Asked, quality_name: &str, quality: &Quality) -> Result<(), Error> {
    // another quality has another size: all its frames are drawn anew
    let begun = read_job_manifest(&asked.job_dir).filter(|m| m["quality"] == quality_name);
    let Some(begun) = begun.and_then(|m| m["samples"].as_u64()) else {
        return Ok(());
    };
    if begun == u64::from(quality.samples) {
        return Ok(());
    }
    let there = |frame: &u32| frame_file_path(&asked.out_dir, *frame, quality.file).is_file();
    let drawn = recorded_frames(&asked.job_dir).map_err(of_job)?.keys().filter(|frame| there(frame)).count();
    if drawn == 0 {
        return Ok(());
    }
    let go_on = u32::try_from(begun).map_or(String::new(), |begun| samples_words(quality_name, begun));
    let go_on = if go_on.is_empty() { "without --samples".into() } else { format!("with{go_on}") };
    Err(Error::new(
        Failure::Refused,
        "render.other_samples",
        format!(
            "{} holds {drawn} frames of this clip with {begun} samples, and {} are asked for: the grain would change inside it",
            shown(&asked.out_dir),
            quality.samples
        ),
        format!("go on {go_on}, or give the clip with {} samples a folder of its own: --out", quality.samples),
    ))
}

/// ` --samples N`, and nothing if the quality has as many itself.
pub(crate) fn samples_words(quality_name: &str, samples: u32) -> String {
    match Quality::named(quality_name) {
        Ok(quality) if quality.samples == samples => String::new(),
        _ => format!(" --samples {samples}"),
    }
}

/// Pure read-only dry run: validates everything and reports what would happen without creating
/// any directories, files, or caches.
fn dry_run_answer(
    film: Film<'_>,
    asked: &Asked,
    loaded: &Loaded,
    quality_name: &str,
    quality: &Quality,
    loaded_time: &crate::commands::LoadedTime,
    start_frame: u32,
    end_frame: u32,
) -> Result<(Value, Vec<String>), Error> {
    let drawn = Drawn::look(
        film,
        quality,
        start_frame..end_frame,
        &asked.out_dir,
        &asked.job_dir,
    )?;
    let nothing = drawn.to_draw() == 0;
    let resume_cmd = resume_command_line(asked, quality_name, start_frame, end_frame);
    let mut data = json!({
        "dry_run": true,
        "scene": shown(&asked.scene),
        "time": shown(&loaded_time.path),
        "time_from_default": loaded_time.defaulted,
        "time_note": loaded_time.source_note(),
        "quality": quality_name,
        "mode": mode_label(asked.mode),
        "out_dir": shown(&asked.out_dir),
        "job_dir": shown(&asked.job_dir),
        "range": [start_frame, end_frame],
        "frame_count": end_frame - start_frame,
        "nothing_to_draw": nothing,
        "status_message": match nothing {
            true => "All frames are up to date; nothing to draw.".to_owned(),
            false => format!("{} would be drawn: {}.", drawn.to_draw(), drawn.words()),
        },
        "frames": drawn.json(),
        "size": quality.size,
        "samples": quality.samples,
        "format": format_extension(quality.file),
    });
    loaded.tell(&mut data);
    tell_fast_limits(&mut data, &loaded.scene, quality);
    let next = match nothing {
        true => next_commands(asked, quality_name, start_frame, end_frame),
        false => vec![resume_cmd],
    };
    Ok((data, next))
}

fn write_job_manifest(
    asked: &Asked,
    quality_name: &str,
    quality: &Quality,
    loaded_time: &crate::commands::LoadedTime,
    start_frame: u32,
    end_frame: u32,
    scene_revision: u64,
    shaders: &[(String, rendom_core::Digest)],
) -> Result<(), Error> {
    let manifest_path = asked.job_dir.join("job.json");
    let manifest = json!({
        "schema": "rendom.job/1",
        "scene": shown(&asked.scene),
        "time": shown(&loaded_time.path),
        "time_from_default": loaded_time.defaulted,
        "time_digest": crate::commands::time_digest(&loaded_time.time),
        "scene_revision": scene_revision,
        "clock_revision": loaded_time.clock_revision,
        "quality": quality_name,
        "mode": mode_label(asked.mode),
        "out_dir": shown(&asked.out_dir),
        "job_dir": shown(&asked.job_dir),
        "range": [start_frame, end_frame],
        "frame_count": end_frame - start_frame,
        "size": quality.size,
        "samples": quality.samples,
        "format": format_extension(quality.file),
        "rate": [loaded_time.time.rate.parts().0, loaded_time.time.rate.parts().1],
        "folder": std::env::current_dir().map(|folder| shown(&folder)).unwrap_or_default(),
        "engine": rendom_render::ENGINE,
        "shaders": shaders.iter().map(|(file, _)| file).collect::<Vec<_>>(),
    });
    let mut bytes = serde_json::to_vec_pretty(&manifest).expect("manifest json serializes");
    bytes.push(b'\n');
    // Skip rewrite if already byte-identical (avoids unnecessary rename contention across peers).
    if let Ok(existing) = std::fs::read(&manifest_path)
        && existing == bytes
    {
        return Ok(());
    }
    write_atomically(&manifest_path, false, |file| {
        file.write_all(&bytes)
            .map_err(|e| OutputError::from_io(e, &manifest_path, "write job.json"))
    })
    .map_err(of_output)
}

fn mode_label(mode: JobMode) -> &'static str {
    match mode {
        JobMode::Full => "full",
        JobMode::Gentle => "gentle",
    }
}

fn plan_json(plan: &rendom_jobs::JobPlan) -> Value {
    json!({
        "total": plan.total,
        "up_to_date": plan.up_to_date,
        "missing_count": plan.missing.len(),
        "missing_ranges": ordered_ranges(&plan.missing),
        "out_of_date_count": plan.out_of_date.len(),
        "out_of_date_ranges": ordered_ranges(&plan.out_of_date),
        "corrupt_records": plan.corrupt_records.len(),
        "missing_outputs": plan.missing_outputs.len(),
        "nothing_to_draw": plan.nothing_to_draw,
        "summary": plan.summary_message,
    })
}

/// The plan lists frames in the order in which they are drawn.
fn ordered_ranges(frames: &[u32]) -> Vec<String> {
    let mut frames = frames.to_vec();
    frames.sort_unstable();
    ranges(&frames)
}

fn progress_json(progress: &Progress) -> Value {
    json!({
        "total": progress.total,
        "done": progress.done,
        "open": progress.open,
        "in_flight": progress.in_flight,
        "failed": progress.failed,
        "frames_per_hour": progress.frames_per_hour,
        "time_left_secs": progress.time_left_secs,
    })
}

fn resume_command_line(
    asked: &Asked,
    quality_name: &str,
    start_frame: u32,
    end_frame: u32,
) -> String {
    let mut parts = vec![
        format!("rendom render {quality_name}"),
        format!("--scene {}", shown(&asked.scene)),
    ];
    if let Some(time) = &asked.time {
        parts.push(format!("--time {}", shown(time)));
    }
    parts.push(format!("--range {start_frame}f..{end_frame}f"));
    if let Some(samples) = asked.samples {
        parts.push(format!("--samples {samples}"));
    }
    parts.push(format!("--out {}", shown(&asked.out_dir)));
    if asked.job_dir != default_job_dir_for_scene(&asked.out_dir, &asked.scene) {
        parts.push(format!("--job {}", shown(&asked.job_dir)));
    }
    if asked.mode == JobMode::Gentle {
        parts.push("--mode gentle".to_owned());
    }
    if !asked.memory {
        parts.push("--memory off".to_owned());
    }
    parts.join(" ")
}

fn next_commands(
    asked: &Asked,
    quality_name: &str,
    start_frame: u32,
    end_frame: u32,
) -> Vec<String> {
    let time_flag = asked
        .time
        .as_ref()
        .map(|p| format!(" --time {}", shown(p)))
        .unwrap_or_default();
    let check_cmd = format!(
        "rendom film check --scene {}{} --dir {} --range {}f..{}f",
        shown(&asked.scene),
        time_flag,
        shown(&asked.out_dir),
        start_frame,
        end_frame
    );
    let export_cmd = format!(
        "rendom export clip --scene {}{} --dir {} --quality {} --range {}f..{}f",
        shown(&asked.scene),
        time_flag,
        shown(&asked.out_dir),
        quality_name,
        start_frame,
        end_frame
    );
    vec![check_cmd, export_cmd]
}

// Keep Duration imported cleanly if needed in future timing diagnostics.
const _: Option<Duration> = None;

#[cfg(test)]
mod tests {
    use super::*;
    use rendom_image::{Extent2D, FrameMetadata};

    #[test]
    fn ready_for_file_matches_for_file_bit_for_bit_for_png_formats() {
        let size = Extent2D::new(8, 6).unwrap();
        let n = (size.width * size.height) as usize;
        let mut color = Vec::with_capacity(n * 3);
        let mut picture = Vec::with_capacity(n * 3);
        for i in 0..n {
            let v = i as f32 / n as f32;
            color.extend_from_slice(&[v * v, v * 0.5, 1.0 - v]);
            picture.extend_from_slice(&[v, (v * 1.1).min(1.0), (1.0 - v * 0.8).max(0.0)]);
        }
        let colour_img = Image::from_f32(size, PixelFormat::Rgb32F, ColorSpace::LinearSrgb, color).unwrap();
        let picture_img = Image::from_f32(size, PixelFormat::Rgb32F, ColorSpace::Srgb, picture).unwrap();
        let frame = Frame::from_color(FrameMetadata::new(3), colour_img).unwrap();
        let drawn = render::Drawn {
            frame,
            picture: picture_img,
            report: rendom_graph::Report {
                frame: "t".into(),
                passes: vec![],
                gpu_ms: 0.0,
                span_ms: 0.0,
                wall_ms: 0.0,
                submissions: 0,
                longest_submission_ms: 0.0,
                stops: 0,
                skipped: vec![],
            },
            rays: Default::default(),
            remembered: Default::default(),
            focus_off: None,
        };
        let expected = IntegrityConfig {
            expected_size: Some(size),
            ..Default::default()
        };
        for fmt in [FileFormat::Png8Fast, FileFormat::Png16Small] {
            let fast = ready_for_file(&drawn, fmt, expected).unwrap();
            let orig = for_file(&drawn, fmt).unwrap();
            assert_eq!(
                fast.color().unwrap().image(),
                orig.color().unwrap().image(),
                "format {fmt:?} differed"
            );
        }
    }
}
