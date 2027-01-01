//! Warm in-process renderer and background frame uploader for `rendom farm`.
//!
//! Keeps `Device`, `Cache`, `Renderer` (including compiled shaders, compacted BLASes,
//! meshes, pictures, and static-camera light memory), finisher pool, and `FrameWriter`
//! resident across consecutive blocks of a film so per-block startup overhead drops to ~0 s.
//! Finished PNG/EXR files stream to the farm store on background upload threads while the
//! GPU immediately renders subsequent frames and blocks.

use super::store::{FarmStore, sha256_file_hex};
use super::types::{DoneManifest, JobSlip, OutputFileEntry};
use crate::commands::{format_extension, frame_file_path, load_time, log, of_output};
use crate::commands::draw::resolve_quality;
use crate::load;
use rendom_check::{IntegrityConfig, check_frame};
use rendom_core::{Error, Failure};
use rendom_gpu::{Device, DeviceOptions, Speed};
use rendom_image::{ColorSpace, Extent2D, Frame, Image, Layer, PixelFormat};
use rendom_output::{
    ExrWriteOptions, FrameWriteJob, FrameWriter, FrameWriterConfig, OutputError, OutputTarget,
    PngCompression, PngWriteOptions,
};
use rendom_render::{self as render, Cache, FileFormat, Film, Quality, Renderer, Started, for_file};
use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::Instant;

const GPU_IN_FLIGHT_LIMIT: usize = 2;

/// Persistent GPU + shader/mesh/BLAS cache held across all warm jobs in a process.
pub struct WarmEngine {
    pub gpu: Option<Device>,
    pub cache: Cache,
}

impl Default for WarmEngine {
    fn default() -> Self {
        Self {
            gpu: None,
            cache: Cache::new(),
        }
    }
}

impl WarmEngine {
    pub fn device(&mut self) -> Result<Device, Error> {
        if let Some(gpu) = &self.gpu {
            return Ok(gpu.clone());
        }
        let gpu = Device::new(DeviceOptions {
            speed: Speed::Full,
            ..Default::default()
        })
        .map_err(rendom_render::error::of_card)?;
        let info = gpu.info();
        log("farm", format!("warm gpu ready: {}, driver {}", info.name, info.driver));
        self.gpu = Some(gpu.clone());
        Ok(gpu)
    }

    #[allow(dead_code)]
    pub fn clear_gpu(&mut self) {
        self.gpu = None;
        self.cache.clear();
    }
}

/// Identity of a warm `Renderer` session: consecutive blocks matching this key reuse the
/// exact live `Renderer` (including static-camera light memory) with zero reload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionKey {
    pub scene_sha: String,
    pub time_sha: String,
    pub quality: String,
    pub samples: Option<u32>,
    pub memory: bool,
}

/// Summary of one rendered block of frames.
#[derive(Debug, Clone)]
pub struct BlockDrawSummary {
    pub frames_drawn: u64,
    pub gpu_ms: f64,
    pub draw_wall_s: f64,
    pub stopped_early: bool,
    pub written_files: Vec<PathBuf>,
}

/// Live warm rendering session that keeps `Renderer` alive across consecutive blocks of
/// the same `(scene, time, quality, samples, memory)` and calls `next_block` right inside
/// the same stack frame so `Renderer<'a>` stays hot without unsafe self-references.
pub fn run_warm_chain<FNext, FDone>(
    engine: &mut WarmEngine,
    scene_path: &Path,
    time_path: Option<&Path>,
    quality_name: &str,
    samples: Option<u32>,
    memory: bool,
    first_frames: Vec<u32>,
    first_out_dir: PathBuf,
    stop_flag: &Arc<AtomicBool>,
    frames_done_counter: &Arc<AtomicU64>,
    mut on_block_finished: FDone,
    mut next_block: FNext,
) -> Result<(), Error>
where
    FDone: FnMut(BlockDrawSummary) -> Result<(), Error>,
    FNext: FnMut() -> Option<(Vec<u32>, PathBuf)>,
{
    let usage = "rendom farm";
    let read_time = || load_time(Some(scene_path), time_path, usage);
    let loaded = load::scene(scene_path, || Ok(read_time()?.time.strikes))?;
    let loaded_time = read_time()?;
    if let Some(err) = Error::all(loaded.scene.check_time(&loaded_time.time)) {
        return Err(err);
    }
    let quality = resolve_quality(Some(quality_name), samples)?.for_frame(loaded.scene.frame);
    if let Some(err) = Error::all(quality.check(&loaded.scene)) {
        return Err(err);
    }

    let gpu = engine.device()?;
    let folder = scene_path.parent().unwrap_or(Path::new("."));
    let film = Film {
        scene: &loaded.scene,
        time: &loaded_time.time,
        folder,
        rows: None,
    };

    // Load all animated mesh ticks covering the full film once so consecutive blocks reuse them.
    let total_f = crate::commands::total_frames(&loaded_time.time).unwrap_or(1).max(1);
    let intervals = load::frame_tick_intervals(&loaded.scene, &loaded_time.time, 0..total_f);
    let mut renderer = render::with_moment_ticks(&intervals, || {
        Renderer::new_with_cache(&gpu, film, &quality, &mut engine.cache)
    })?;
    let gpu_total_mb = super::guard::query_gpu().vram_total_mb;
    let pixels = u64::from(quality.size[0]) * u64::from(quality.size[1]);
    // Keep <= 12 GB cards comfortably under the 80 % VRAM cap on 4K frames without changing pixels.
    let low_vram_4k = gpu_total_mb > 0 && gpu_total_mb <= 13_500 && pixels >= 3840 * 2160;
    let in_flight_limit = if low_vram_4k { 1 } else { GPU_IN_FLIGHT_LIMIT };
    if !memory || low_vram_4k {
        renderer.remember(0);
    }

    let expected_integrity = IntegrityConfig {
        expected_size: Some(
            Extent2D::new(quality.size[0], quality.size[1])
                .map_err(rendom_render::error::of_image)?,
        ),
        ..Default::default()
    };

    let writers_count = match quality.file {
        FileFormat::Png16Small => 6,
        FileFormat::Png8Fast | FileFormat::Exr => 2,
    }
    .min(std::thread::available_parallelism().map_or(1, |n| n.get()))
    .max(1);

    let finishers_count = match quality.file {
        FileFormat::Png16Small => 4,
        FileFormat::Png8Fast | FileFormat::Exr => 2,
    }
    .min(std::thread::available_parallelism().map_or(1, |n| n.get()))
    .max(1);

    let mut cur_frames = first_frames;
    let mut cur_out_dir = first_out_dir;

    let run_result = loop {
        fs::create_dir_all(&cur_out_dir).map_err(|e| {
            Error::new(
                Failure::Engine,
                "farm.io",
                format!("cannot create {}: {e}", cur_out_dir.display()),
                "check output folder permissions",
            )
        })?;
        let summary = draw_block_with_renderer(
            &mut renderer,
            &cur_frames,
            &cur_out_dir,
            quality.file,
            expected_integrity,
            in_flight_limit,
            finishers_count,
            writers_count,
            stop_flag,
            frames_done_counter,
        );
        match summary {
            Ok(sum) => {
                let stopped = sum.stopped_early;
                if let Err(e) = on_block_finished(sum) {
                    break Err(e);
                }
                if stopped || stop_flag.load(Ordering::Acquire) {
                    break Ok(());
                }
                match next_block() {
                    Some((nf, nd)) => {
                        cur_frames = nf;
                        cur_out_dir = nd;
                    }
                    None => break Ok(()),
                }
            }
            Err(e) => break Err(e),
        }
    };

    renderer.recycle(&gpu, &mut engine.cache);
    run_result
}

struct InFlightGpu {
    frame: u32,
    started: Started,
}

enum WriteEv {
    Ok(PathBuf),
    Err(Error),
}

#[allow(clippy::too_many_arguments)]
fn draw_block_with_renderer(
    renderer: &mut Renderer<'_>,
    frames: &[u32],
    out_dir: &Path,
    format: FileFormat,
    expected: IntegrityConfig,
    in_flight_limit: usize,
    finishers_count: usize,
    writers_count: usize,
    stop_flag: &Arc<AtomicBool>,
    frames_done_counter: &Arc<AtomicU64>,
) -> Result<BlockDrawSummary, Error> {
    let t0 = Instant::now();
    let writer = Arc::new(
        FrameWriter::new(FrameWriterConfig {
            workers: writers_count,
            max_waiting_frames: writers_count + 2,
        })
        .map_err(of_output)?,
    );

    let (fin_tx, fin_rx) = mpsc::sync_channel::<(u32, render::Drawn)>(4);
    let fin_rx = Arc::new(Mutex::new(fin_rx));
    let (ev_tx, ev_rx) = mpsc::channel::<WriteEv>();

    let mut fin_threads: Vec<JoinHandle<()>> = Vec::with_capacity(finishers_count);
    for idx in 0..finishers_count {
        let rx = fin_rx.clone();
        let wr = writer.clone();
        let tx = ev_tx.clone();
        let odir = out_dir.to_path_buf();
        let counter = frames_done_counter.clone();
        let h = std::thread::Builder::new()
            .name(format!("farm-fin-{idx}"))
            .spawn(move || {
                loop {
                    let next = rx.lock().unwrap_or_else(|p| p.into_inner()).recv();
                    let Ok((frame, drawn)) = next else { break };
                    match convert_ready(&drawn, format, expected) {
                        Ok(ready) => {
                            drop(drawn);
                            let path = frame_file_path(&odir, frame, format);
                            let target = build_target(path.clone(), format);
                            let job = FrameWriteJob {
                                frame: ready,
                                targets: vec![target],
                            };
                            let tx2 = tx.clone();
                            let p2 = path.clone();
                            let c2 = counter.clone();
                            let cb = move |_f: u32, res: &Result<(), OutputError>| match res {
                                Ok(()) => {
                                    c2.fetch_add(1, Ordering::Relaxed);
                                    let _ = tx2.send(WriteEv::Ok(p2.clone()));
                                }
                                Err(e) => {
                                    let _ = tx2.send(WriteEv::Err(of_output(e.clone())));
                                }
                            };
                            if let Err(e) = wr.submit_with_callback(job, cb) {
                                let _ = tx.send(WriteEv::Err(of_output(e)));
                            }
                        }
                        Err(e) => {
                            let _ = tx.send(WriteEv::Err(e));
                        }
                    }
                }
            })
            .map_err(|e| {
                Error::new(
                    Failure::Engine,
                    "farm.thread",
                    format!("failed starting finisher thread: {e}"),
                    "retry",
                )
            })?;
        fin_threads.push(h);
    }

    let mut gpu_q: VecDeque<InFlightGpu> = VecDeque::with_capacity(in_flight_limit);
    let mut next_idx = 0usize;
    let mut gpu_ms = 0.0f64;
    let mut stopped_early = false;
    let mut first_err: Option<Error> = None;

    while next_idx < frames.len() || !gpu_q.is_empty() {
        while gpu_q.len() < in_flight_limit && next_idx < frames.len() {
            if stop_flag.load(Ordering::Acquire) {
                stopped_early = true;
                break;
            }
            let f = frames[next_idx];
            next_idx += 1;
            match renderer.start(f) {
                Ok(started) => gpu_q.push_back(InFlightGpu { frame: f, started }),
                Err(e) => {
                    first_err = Some(e);
                    break;
                }
            }
        }
        if first_err.is_some() {
            break;
        }
        if let Some(inflight) = gpu_q.pop_front() {
            match renderer.finish(inflight.started) {
                Ok(drawn) => {
                    gpu_ms += drawn.report.gpu_ms;
                    if fin_tx.send((inflight.frame, drawn)).is_err() {
                        break;
                    }
                }
                Err(e) => {
                    first_err = Some(e);
                    break;
                }
            }
        } else {
            break;
        }
    }

    // Drain finishers and atomic PNG writers cleanly (every started frame reaches disk safely).
    drop(fin_tx);
    for h in fin_threads {
        let _ = h.join();
    }
    drop(writer);
    drop(ev_tx);

    let mut written_files = Vec::new();
    while let Ok(ev) = ev_rx.recv() {
        match ev {
            WriteEv::Ok(p) => written_files.push(p),
            WriteEv::Err(e) if first_err.is_none() => first_err = Some(e),
            WriteEv::Err(_) => {}
        }
    }
    written_files.sort();

    if let Some(e) = first_err {
        return Err(e);
    }

    Ok(BlockDrawSummary {
        frames_drawn: written_files.len() as u64,
        gpu_ms,
        draw_wall_s: (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0,
        stopped_early,
        written_files,
    })
}

fn convert_ready(
    drawn: &render::Drawn,
    format: FileFormat,
    expected: IntegrityConfig,
) -> Result<Frame, Error> {
    let check = check_frame(&drawn.frame, expected);
    if !check.passed() {
        let errs: Vec<Error> = check
            .findings
            .iter()
            .map(|f| Error::new(Failure::Refused, &f.code, &f.message, &f.next_step))
            .collect();
        if let Some(e) = Error::all(errs) {
            return Err(e);
        }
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

fn build_target(path: PathBuf, format: FileFormat) -> OutputTarget {
    match format {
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

// ============================================================================
// Background block uploader ("frames go home while the next ones are drawn")
// ============================================================================

pub struct UploadBlockTask {
    pub job_id: String,
    pub slip_key: String,
    pub machine: String,
    pub out_dir: PathBuf,
    pub retained_root: PathBuf,
    pub work_dir_to_remove: Option<PathBuf>,
    pub files: Vec<PathBuf>,
    pub draw_wall_s: f64,
    pub gpu_ms: f64,
    pub warm_reused: bool,
    pub new_files: usize,
    pub status: String,
    pub reason: String,
    pub on_complete: Box<dyn FnOnce(u64) + Send>,
}

/// Runs finished-block uploads and `done/<job_id>.json` commits on a background thread
/// so the warm GPU renderer starts the next block immediately with zero upload stall.
pub struct BackgroundUploader {
    tx: Option<mpsc::Sender<UploadBlockTask>>,
    handle: Option<JoinHandle<()>>,
}

impl BackgroundUploader {
    pub fn start(store: Arc<dyn FarmStore>) -> Self {
        let (tx, rx) = mpsc::channel::<UploadBlockTask>();
        let handle = std::thread::Builder::new()
            .name("farm-uploader".into())
            .spawn(move || {
                while let Ok(task) = rx.recv() {
                    process_upload_task(&store, task);
                }
            })
            .expect("spawn farm-uploader");
        Self {
            tx: Some(tx),
            handle: Some(handle),
        }
    }

    pub fn submit(&self, task: UploadBlockTask) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(task);
        }
    }

    pub fn flush(mut self) {
        self.tx.take();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn upload_files_parallel(
    store: &Arc<dyn FarmStore>,
    job_id: &str,
    out_dir: &Path,
    files: &[PathBuf],
) -> Result<Vec<OutputFileEntry>, Error> {
    if files.is_empty() {
        return Ok(Vec::new());
    }
    let workers = files.len().min(4);
    let queue = Arc::new(Mutex::new(VecDeque::from(files.to_vec())));
    let results = Arc::new(Mutex::new(Vec::<OutputFileEntry>::with_capacity(files.len())));
    let first_err = Arc::new(Mutex::new(None::<Error>));

    std::thread::scope(|s| {
        for _ in 0..workers {
            let q = queue.clone();
            let res = results.clone();
            let err = first_err.clone();
            let st = store.clone();
            s.spawn(move || {
                loop {
                    if err.lock().unwrap().is_some() {
                        break;
                    }
                    let next = q.lock().unwrap().pop_front();
                    let Some(path) = next else { break };
                    let rel = path
                        .strip_prefix(out_dir)
                        .unwrap_or(&path)
                        .to_string_lossy()
                        .replace('\\', "/");
                    let size = match fs::metadata(&path) {
                        Ok(m) => m.len(),
                        Err(e) => {
                            *err.lock().unwrap() = Some(Error::new(
                                Failure::Engine,
                                "farm.io",
                                format!("stat {}: {e}", path.display()),
                                "retry",
                            ));
                            break;
                        }
                    };
                    let sha = match sha256_file_hex(&path) {
                        Ok(h) => h,
                        Err(e) => {
                            *err.lock().unwrap() = Some(e);
                            break;
                        }
                    };
                    let key = format!("out/{job_id}/{rel}");
                    if let Err(e) = st.put_file(&key, &path) {
                        *err.lock().unwrap() = Some(e);
                        break;
                    }
                    res.lock().unwrap().push(OutputFileEntry { rel, key, size, sha256: sha });
                }
            });
        }
    });

    if let Some(e) = first_err.lock().unwrap().take() {
        return Err(e);
    }
    let mut list = Arc::try_unwrap(results).unwrap().into_inner().unwrap();
    list.sort_by(|a, b| a.rel.cmp(&b.rel));
    Ok(list)
}

/// Check if a slip can execute directly inside the warm in-process renderer.
pub fn is_warm_render_slip(slip: &JobSlip, self_exe_sha: &str) -> bool {
    if slip.exe_sha256 != self_exe_sha {
        return false;
    }
    if slip.scene.is_none() || slip.quality.is_none() || slip.frames.is_empty() {
        return false;
    }
    let cmd = slip.args.first().map(String::as_str).unwrap_or("");
    matches!(cmd, "render" | "frame") && !slip.args.iter().any(|a| a == "--video" || a == "--linear" || a == "--dry-run")
}

pub fn format_ext_for_quality(quality_name: &str) -> &'static str {
    Quality::named(quality_name)
        .map(|q| format_extension(q.file))
        .unwrap_or("png")
}

/// Uploads finished outputs, commits `done/<job_id>.json`, and ONLY deletes the durable slip
/// and local outputs once both uploads and the completion manifest succeed.
fn process_upload_task(store: &Arc<dyn FarmStore>, task: UploadBlockTask) {
    let up_t0 = Instant::now();
    let mut uploaded = upload_files_parallel(store, &task.job_id, &task.out_dir, &task.files);
    if uploaded.is_err() {
        std::thread::sleep(std::time::Duration::from_millis(1500));
        uploaded = upload_files_parallel(store, &task.job_id, &task.out_dir, &task.files);
    }
    let upload_s = (up_t0.elapsed().as_secs_f64() * 100.0).round() / 100.0;
    let upload_ok = uploaded.is_ok();
    let (status, reason, entries) = match uploaded {
        Ok(list) => (task.status.clone(), task.reason.clone(), list),
        Err(e) => ("failed".into(), format!("upload: {}", e.message), Vec::new()),
    };
    let n_sent = entries.len() as u64;
    let exit_code = if upload_ok && status == "done" { 0 } else { 1 };
    let done = DoneManifest {
        job_id: task.job_id.clone(),
        machine: task.machine.clone(),
        status,
        reason,
        exit_code,
        wall_s: task.draw_wall_s,
        gpu_ms: (task.gpu_ms * 100.0).round() / 100.0,
        upload_s,
        warm_reused: task.warm_reused,
        new_files: task.new_files,
        files: entries,
        stdout_tail: String::new(),
        stderr_tail: String::new(),
    };
    let done_key = format!("done/{}.json", task.job_id);
    let mut manifest_ok = serde_json::to_vec(&done)
        .ok()
        .is_some_and(|body| store.put_bytes(&done_key, &body).is_ok());
    if !manifest_ok
        && let Ok(body) = serde_json::to_vec(&done)
    {
        std::thread::sleep(std::time::Duration::from_millis(1500));
        manifest_ok = store.put_bytes(&done_key, &body).is_ok();
    }

    if upload_ok && manifest_ok {
        let _ = store.delete(&task.slip_key);
        let _ = store.delete(&format!("cancel/{}.json", task.job_id));
        let _ = store.delete(&format!("progress/{}.json", task.job_id));
        for p in &task.files {
            let _ = fs::remove_file(p);
        }
        let _ = fs::remove_dir_all(&task.out_dir);
        if let Some(wd) = &task.work_dir_to_remove {
            let _ = fs::remove_dir_all(wd);
        }
    } else {
        match retain_failed_outputs(&task.retained_root, &task.job_id, &task.out_dir) {
            Ok(kept) => {
                if manifest_ok {
                    let _ = store.delete(&task.slip_key);
                    log(
                        "farm",
                        format!(
                            "retained unpublished outputs in {} after upload failure for {}",
                            kept.display(),
                            task.job_id
                        ),
                    );
                } else {
                    log(
                        "farm",
                        format!(
                            "retained slip {} and unpublished outputs in {} after store write failure",
                            task.slip_key,
                            kept.display()
                        ),
                    );
                }
            }
            Err(why) => {
                log(
                    "farm",
                    format!(
                        "retention failed for {} ({why}); preserving slip {} and {}",
                        task.job_id,
                        task.slip_key,
                        task.out_dir.display()
                    ),
                );
            }
        }
    }
    (task.on_complete)(if upload_ok && manifest_ok { n_sent } else { 0 });
}

/// Moves unpublished outputs out of `work/` into a unique `<farm_root>/retained/<job_id>_<seq>`
/// directory so repeat failures never erase earlier attempts, and propagates any copy error.
fn retain_failed_outputs(
    retained_root: &Path,
    job_id: &str,
    out_dir: &Path,
) -> Result<PathBuf, String> {
    fs::create_dir_all(retained_root).map_err(|e| format!("mkdir retained root: {e}"))?;
    let mut seq = 1u64;
    let dst = loop {
        let cand = retained_root.join(format!("{job_id}_attempt_{seq:03}"));
        if !cand.exists() {
            break cand;
        }
        seq += 1;
    };
    if fs::rename(out_dir, &dst).is_ok() {
        return Ok(dst);
    }
    copy_dir_recursive(out_dir, &dst)?;
    Ok(dst)
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| format!("mkdir {}: {e}", dst.display()))?;
    let rd = fs::read_dir(src).map_err(|e| format!("read {}: {e}", src.display()))?;
    for entry in rd {
        let entry = entry.map_err(|e| format!("dir entry: {e}"))?;
        let p = entry.path();
        let target = dst.join(entry.file_name());
        if p.is_dir() {
            copy_dir_recursive(&p, &target)?;
        } else if p.is_file() {
            fs::copy(&p, &target).map_err(|e| format!("copy {}: {e}", p.display()))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::farm::store::StoreObject;

    struct FailingStore {
        fail_out: bool,
        fail_done: bool,
        written: Mutex<std::collections::BTreeMap<String, Vec<u8>>>,
        deleted: Mutex<Vec<String>>,
    }

    impl FarmStore for FailingStore {
        fn kind(&self) -> &'static str {
            "mock"
        }
        fn put_bytes(&self, key: &str, data: &[u8]) -> Result<(), Error> {
            if self.fail_done && key.starts_with("done/") {
                return Err(Error::new(Failure::Engine, "farm.store_io", "simulated done error", "retry"));
            }
            self.written.lock().unwrap().insert(key.to_owned(), data.to_vec());
            Ok(())
        }
        fn put_file(&self, key: &str, _src: &Path) -> Result<(), Error> {
            if self.fail_out && key.starts_with("out/") {
                return Err(Error::new(Failure::Engine, "farm.store_io", "simulated out error", "retry"));
            }
            self.written.lock().unwrap().insert(key.to_owned(), Vec::new());
            Ok(())
        }
        fn get_bytes(&self, _key: &str) -> Result<Option<Vec<u8>>, Error> {
            Ok(None)
        }
        fn get_file(&self, _key: &str, _dst: &Path) -> Result<bool, Error> {
            Ok(false)
        }
        fn head_size(&self, _key: &str) -> Result<Option<u64>, Error> {
            Ok(None)
        }
        fn delete(&self, key: &str) -> Result<(), Error> {
            self.deleted.lock().unwrap().push(key.to_owned());
            Ok(())
        }
        fn list_prefix(&self, _prefix: &str) -> Result<Vec<StoreObject>, Error> {
            Ok(Vec::new())
        }
    }

    #[test]
    fn failed_upload_reports_nonzero_exit_and_survives_restart_cleanup() {
        let td = tempfile::tempdir().unwrap();
        let root = td.path().join("farm");
        let work = root.join("work");
        let retained = root.join("retained");
        let out_dir = work.join("out_job_err");
        fs::create_dir_all(&out_dir).unwrap();
        let frame = out_dir.join("f_00000.png");
        fs::write(&frame, b"pngbytes").unwrap();

        let store = Arc::new(FailingStore {
            fail_out: true,
            fail_done: false,
            written: Mutex::new(Default::default()),
            deleted: Mutex::new(Vec::new()),
        });
        let store_dyn: Arc<dyn FarmStore> = store.clone();
        process_upload_task(
            &store_dyn,
            UploadBlockTask {
                job_id: "job_err".into(),
                slip_key: "jobs/a/slip.json".into(),
                machine: "a".into(),
                out_dir: out_dir.clone(),
                retained_root: retained.clone(),
                work_dir_to_remove: None,
                files: vec![frame],
                draw_wall_s: 1.0,
                gpu_ms: 50.0,
                warm_reused: true,
                new_files: 0,
                status: "done".into(),
                reason: String::new(),
                on_complete: Box::new(|_| {}),
            },
        );
        // Simulate stop + restart startup cleanup of work/: retained outputs MUST survive
        // and stay accounted inside farm root disk usage.
        crate::commands::farm::node::cleanup_work_on_startup(&root);
        let kept_frame = retained.join("job_err_attempt_001").join("f_00000.png");
        assert!(kept_frame.is_file(), "retained frame must survive node restart");
        assert!(
            crate::commands::farm::guard::dir_size_bytes(&root) >= 8,
            "retained frame must count toward farm root disk accounting"
        );
        let raw = store.written.lock().unwrap().get("done/job_err.json").unwrap().clone();
        let done: DoneManifest = serde_json::from_slice(&raw).unwrap();
        assert_eq!(done.status, "failed");
        assert_ne!(done.exit_code, 0);
    }

    #[test]
    fn failed_manifest_preserves_both_slip_and_outputs() {
        let td = tempfile::tempdir().unwrap();
        let root = td.path().join("farm");
        let out_dir = root.join("work").join("out_job_down");
        let retained = root.join("retained");
        fs::create_dir_all(&out_dir).unwrap();
        let frame = out_dir.join("f_00000.png");
        fs::write(&frame, b"pngbytes").unwrap();

        let store = Arc::new(FailingStore {
            fail_out: false,
            fail_done: true,
            written: Mutex::new(Default::default()),
            deleted: Mutex::new(Vec::new()),
        });
        let store_dyn: Arc<dyn FarmStore> = store.clone();
        process_upload_task(
            &store_dyn,
            UploadBlockTask {
                job_id: "job_down".into(),
                slip_key: "jobs/a/slip.json".into(),
                machine: "a".into(),
                out_dir: out_dir.clone(),
                retained_root: retained.clone(),
                work_dir_to_remove: None,
                files: vec![frame],
                draw_wall_s: 1.0,
                gpu_ms: 50.0,
                warm_reused: true,
                new_files: 0,
                status: "done".into(),
                reason: String::new(),
                on_complete: Box::new(|_| {}),
            },
        );
        crate::commands::farm::node::cleanup_work_on_startup(&root);
        assert!(
            retained.join("job_down_attempt_001").join("f_00000.png").is_file(),
            "retained frame must survive manifest failure and restart"
        );
        assert!(
            store.deleted.lock().unwrap().is_empty(),
            "slip must NOT be deleted when done manifest could not be written"
        );
    }

    #[test]
    fn repeat_failure_with_fewer_frames_preserves_earlier_recovery_copy() {
        let td = tempfile::tempdir().unwrap();
        let root = td.path().join("farm");
        let retained = root.join("retained");
        let store = Arc::new(FailingStore {
            fail_out: false,
            fail_done: true,
            written: Mutex::new(Default::default()),
            deleted: Mutex::new(Vec::new()),
        });
        let store_dyn: Arc<dyn FarmStore> = store.clone();

        // Attempt 1: 2 frames fail manifest write
        let out1 = root.join("work").join("out_job_rep");
        fs::create_dir_all(&out1).unwrap();
        let f0 = out1.join("f_00000.png");
        let f1 = out1.join("f_00001.png");
        fs::write(&f0, b"frame0_v1").unwrap();
        fs::write(&f1, b"frame1_v1").unwrap();
        process_upload_task(
            &store_dyn,
            UploadBlockTask {
                job_id: "job_rep".into(),
                slip_key: "jobs/a/slip.json".into(),
                machine: "a".into(),
                out_dir: out1,
                retained_root: retained.clone(),
                work_dir_to_remove: None,
                files: vec![f0, f1],
                draw_wall_s: 1.0,
                gpu_ms: 50.0,
                warm_reused: true,
                new_files: 0,
                status: "done".into(),
                reason: String::new(),
                on_complete: Box::new(|_| {}),
            },
        );

        // Attempt 2: only 1 frame fails again for the exact same job_id
        let out2 = root.join("work").join("out_job_rep");
        fs::create_dir_all(&out2).unwrap();
        let f0_b = out2.join("f_00000.png");
        fs::write(&f0_b, b"frame0_v2").unwrap();
        process_upload_task(
            &store_dyn,
            UploadBlockTask {
                job_id: "job_rep".into(),
                slip_key: "jobs/a/slip.json".into(),
                machine: "a".into(),
                out_dir: out2,
                retained_root: retained.clone(),
                work_dir_to_remove: None,
                files: vec![f0_b],
                draw_wall_s: 1.0,
                gpu_ms: 50.0,
                warm_reused: true,
                new_files: 0,
                status: "done".into(),
                reason: String::new(),
                on_complete: Box::new(|_| {}),
            },
        );

        crate::commands::farm::node::cleanup_work_on_startup(&root);
        // Earlier attempt's BOTH frames AND second attempt's frame MUST all survive!
        assert_eq!(
            fs::read(retained.join("job_rep_attempt_001/f_00000.png")).unwrap(),
            b"frame0_v1"
        );
        assert_eq!(
            fs::read(retained.join("job_rep_attempt_001/f_00001.png")).unwrap(),
            b"frame1_v1"
        );
        assert_eq!(
            fs::read(retained.join("job_rep_attempt_002/f_00000.png")).unwrap(),
            b"frame0_v2"
        );
    }
}
