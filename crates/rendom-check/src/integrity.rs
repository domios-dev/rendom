use crate::{CheckFinding, CheckResult, FrameStatsConfig, Verdict, compute_frame_stats};
use rendom_image::{Extent2D, Frame, Image};
use rendom_output::{is_temp_file_name, read_exr, read_png};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Configuration for frame integrity checks (missing, empty, unreadable, wrong size, single-colour, NaN/Inf).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IntegrityConfig {
    /// Expected pixel dimensions; if `Some`, any other size fails with `FRAME_WRONG_SIZE`.
    pub expected_size: Option<Extent2D>,
    /// Minimum required channel standard deviation in `[0.0, 1.0]` sRGB scale.
    /// Defaults to `2.0 / 255.0` (matching the original `std > 2` in 0..255 scale).
    pub min_stddev: f64,
}

impl Default for IntegrityConfig {
    fn default() -> Self {
        Self {
            expected_size: None,
            min_stddev: 2.0 / 255.0,
        }
    }
}

/// Metrics captured by [`check_frame_file`], [`check_frame_image`], and [`check_frame`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrameIntegrityMetrics {
    pub path: Option<String>,
    pub exists: bool,
    pub file_bytes: Option<u64>,
    pub decoded: bool,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub nan_count: usize,
    pub inf_count: usize,
    pub max_channel_stddev: Option<f64>,
    pub luma_stddev: Option<f64>,
    pub mean_brightness: Option<f64>,
}

/// Checks an in-memory [`Image`] for wrong size, NaN/Inf samples, and single-colour output.
pub fn check_frame_image(
    image: &Image,
    frame_index: Option<u32>,
    tick: Option<i64>,
    config: IntegrityConfig,
) -> CheckResult<FrameIntegrityMetrics> {
    let mut findings = Vec::new();
    let (nan_count, inf_count) = image.count_non_finite();

    if let Some(expected) = config.expected_size {
        if image.size() != expected {
            findings.push(CheckFinding {
                check: "frame_integrity".to_string(),
                code: "check.frame_wrong_size".to_string(),
                frame_index,
                tick,
                message: format!("frame size is {}, expected {}", image.size(), expected),
                next_step: "Re-render the frame at the expected resolution.".to_string(),
                measured: Some(image.width() as f64),
                limit: Some(expected.width as f64),
            });
        }
    }

    if nan_count > 0 || inf_count > 0 {
        findings.push(CheckFinding {
            check: "frame_integrity".to_string(),
            code: "check.frame_nan_or_inf".to_string(),
            frame_index,
            tick,
            message: format!(
                "frame contains non-finite values: {nan_count} NaN, {inf_count} Inf"
            ),
            next_step: "Inspect shader/raymarch math for division by zero or invalid sqrt/pow and re-render.".to_string(),
            measured: Some((nan_count + inf_count) as f64),
            limit: Some(0.0),
        });
    }

    let (max_channel_stddev, luma_stddev, mean_brightness) =
        match compute_frame_stats(image, FrameStatsConfig::default()) {
            Ok(stats) => {
                if stats.max_channel_stddev < config.min_stddev {
                    let near_black_hint = if stats.max_luma > 0.0 && stats.max_luma != stats.min_luma {
                        "This frame has non-zero pixel contrast (max_luma > 0 and min_luma != max_luma), so it may be an intentionally near-black shot rather than an empty/blank render; compare max_luma against 0.0 or lower min_stddev if intended."
                    } else {
                        "All pixels are identical (min_luma == max_luma), indicating a completely flat or blank render rather than a subtle near-black shot."
                    };
                    findings.push(CheckFinding {
                        check: "frame_integrity".to_string(),
                        code: "check.frame_single_color".to_string(),
                        frame_index,
                        tick,
                        message: format!(
                            "frame appears single-colour/flat: max channel stddev {:.6} < limit {:.6} (mean={:.5}, min_luma={:.5}, max_luma={:.5}). {near_black_hint}",
                            stats.max_channel_stddev,
                            config.min_stddev,
                            stats.mean_brightness,
                            stats.min_luma,
                            stats.max_luma,
                        ),
                        next_step: "Check camera placement, shader output, and render context; if this is an intentional near-black frame (max_luma > 0), confirm visually or lower IntegrityConfig::min_stddev.".to_string(),
                        measured: Some(stats.max_channel_stddev),
                        limit: Some(config.min_stddev),
                    });
                }
                (
                    Some(stats.max_channel_stddev),
                    Some(stats.luma_stddev),
                    Some(stats.mean_brightness),
                )
            }
            Err(_) => (None, None, None),
        };

    let verdict = if findings.is_empty() {
        Verdict::Pass
    } else {
        Verdict::Fail
    };

    CheckResult {
        check: "frame_integrity".to_string(),
        verdict,
        metrics: FrameIntegrityMetrics {
            path: None,
            exists: true,
            file_bytes: None,
            decoded: true,
            width: Some(image.width()),
            height: Some(image.height()),
            nan_count,
            inf_count,
            max_channel_stddev,
            luma_stddev,
            mean_brightness,
        },
        findings,
    }
}

/// Checks all layers of an in-memory [`Frame`] for wrong size, NaN/Inf in ANY layer, and single-colour beauty.
pub fn check_frame(
    frame: &Frame,
    config: IntegrityConfig,
) -> CheckResult<FrameIntegrityMetrics> {
    let frame_index = Some(frame.metadata().frame_index);
    let tick = frame.metadata().tick;

    if frame.layers().is_empty() {
        return CheckResult {
            check: "frame_integrity".to_string(),
            verdict: Verdict::Fail,
            metrics: FrameIntegrityMetrics {
                path: None,
                exists: true,
                file_bytes: None,
                decoded: true,
                width: Some(frame.size().width),
                height: Some(frame.size().height),
                nan_count: 0,
                inf_count: 0,
                max_channel_stddev: None,
                luma_stddev: None,
                mean_brightness: None,
            },
            findings: vec![CheckFinding {
                check: "frame_integrity".to_string(),
                code: "check.frame_empty".to_string(),
                frame_index,
                tick,
                message: "frame contains zero layers".to_string(),
                next_step: "Attach at least one layer (such as Layer::color) before checking the frame.".to_string(),
                measured: Some(0.0),
                limit: Some(1.0),
            }],
        };
    }

    let color_ptr = frame.color().map(|c| std::ptr::from_ref(c.image()));
    let mut aux_nan = 0usize;
    let mut aux_inf = 0usize;
    for layer in frame.layers() {
        if color_ptr.is_some_and(|p| std::ptr::eq(p, layer.image())) {
            continue;
        }
        let (n, i) = layer.image().count_non_finite();
        aux_nan += n;
        aux_inf += i;
    }

    let mut res = if let Some(color) = frame.color() {
        check_frame_image(color.image(), frame_index, tick, config)
    } else {
        let mut findings = Vec::new();
        if let Some(expected) = config.expected_size {
            if frame.size() != expected {
                findings.push(CheckFinding {
                    check: "frame_integrity".to_string(),
                    code: "check.frame_wrong_size".to_string(),
                    frame_index,
                    tick,
                    message: format!("frame size is {}, expected {}", frame.size(), expected),
                    next_step: "Re-render the frame at the expected resolution.".to_string(),
                    measured: Some(frame.size().width as f64),
                    limit: Some(expected.width as f64),
                });
            }
        }
        CheckResult {
            check: "frame_integrity".to_string(),
            verdict: if findings.is_empty() {
                Verdict::Pass
            } else {
                Verdict::Fail
            },
            metrics: FrameIntegrityMetrics {
                path: None,
                exists: true,
                file_bytes: None,
                decoded: true,
                width: Some(frame.size().width),
                height: Some(frame.size().height),
                nan_count: 0,
                inf_count: 0,
                max_channel_stddev: None,
                luma_stddev: None,
                mean_brightness: None,
            },
            findings,
        }
    };

    let total_nan = res.metrics.nan_count + aux_nan;
    let total_inf = res.metrics.inf_count + aux_inf;

    // Include non-finite values found in auxiliary layers (depth, normals, motion, mask).
    if total_nan > res.metrics.nan_count || total_inf > res.metrics.inf_count {
        res.metrics.nan_count = total_nan;
        res.metrics.inf_count = total_inf;
        if !res.findings.iter().any(|f| f.code == "check.frame_nan_or_inf") {
            res.findings.push(CheckFinding {
                check: "frame_integrity".to_string(),
                code: "check.frame_nan_or_inf".to_string(),
                frame_index,
                tick,
                message: format!(
                    "frame layers contain non-finite values: {total_nan} NaN, {total_inf} Inf"
                ),
                next_step: "Inspect auxiliary layer shaders (depth/normals/motion) for NaN/Inf and re-render.".to_string(),
                measured: Some((total_nan + total_inf) as f64),
                limit: Some(0.0),
            });
            res.verdict = Verdict::Fail;
        }
    }

    res
}

/// Checks a frame file on disk (PNG or EXR) for missing, empty, unreadable, wrong size, NaN/Inf, and single-colour defects.
pub fn check_frame_file(
    path: &Path,
    frame_index: Option<u32>,
    tick: Option<i64>,
    config: IntegrityConfig,
) -> CheckResult<FrameIntegrityMetrics> {
    let path_str = Some(path.display().to_string());

    let meta = match fs::metadata(path) {
        Ok(m) => m,
        Err(_) => {
            return CheckResult {
                check: "frame_integrity".to_string(),
                verdict: Verdict::Fail,
                metrics: FrameIntegrityMetrics {
                    path: path_str,
                    exists: false,
                    file_bytes: None,
                    decoded: false,
                    width: None,
                    height: None,
                    nan_count: 0,
                    inf_count: 0,
                    max_channel_stddev: None,
                    luma_stddev: None,
                    mean_brightness: None,
                },
                findings: vec![CheckFinding {
                    check: "frame_integrity".to_string(),
                    code: "check.frame_missing".to_string(),
                    frame_index,
                    tick,
                    message: format!("frame file '{}' does not exist", path.display()),
                    next_step: "Render the missing frame and re-run the check.".to_string(),
                    measured: Some(0.0),
                    limit: Some(1.0),
                }],
            };
        }
    };

    let file_bytes = meta.len();
    if file_bytes == 0 {
        return CheckResult {
            check: "frame_integrity".to_string(),
            verdict: Verdict::Fail,
            metrics: FrameIntegrityMetrics {
                path: path_str,
                exists: true,
                file_bytes: Some(0),
                decoded: false,
                width: None,
                height: None,
                nan_count: 0,
                inf_count: 0,
                max_channel_stddev: None,
                luma_stddev: None,
                mean_brightness: None,
            },
            findings: vec![CheckFinding {
                check: "frame_integrity".to_string(),
                code: "check.frame_empty".to_string(),
                frame_index,
                tick,
                message: format!("frame file '{}' is empty (0 bytes)", path.display()),
                next_step: "Delete the 0-byte file and re-render through atomic output.".to_string(),
                measured: Some(0.0),
                limit: Some(1.0),
            }],
        };
    }

    let is_exr = detect_is_exr(path);
    let mut res = if is_exr {
        match read_exr(path) {
            Ok(mut frame) => {
                if let Some(idx) = frame_index {
                    frame.metadata_mut().frame_index = idx;
                }
                if tick.is_some() {
                    frame.metadata_mut().tick = tick;
                }
                check_frame(&frame, config)
            }
            Err(err) => unreadable_result(path_str.clone(), file_bytes, frame_index, tick, &err.message),
        }
    } else {
        match read_png(path) {
            Ok(img) => check_frame_image(&img, frame_index, tick, config),
            Err(err) => unreadable_result(path_str.clone(), file_bytes, frame_index, tick, &err.message),
        }
    };

    res.metrics.path = path_str;
    res.metrics.file_bytes = Some(file_bytes);
    res
}

fn unreadable_result(
    path: Option<String>,
    file_bytes: u64,
    frame_index: Option<u32>,
    tick: Option<i64>,
    reason: &str,
) -> CheckResult<FrameIntegrityMetrics> {
    CheckResult {
        check: "frame_integrity".to_string(),
        verdict: Verdict::Fail,
        metrics: FrameIntegrityMetrics {
            path,
            exists: true,
            file_bytes: Some(file_bytes),
            decoded: false,
            width: None,
            height: None,
            nan_count: 0,
            inf_count: 0,
            max_channel_stddev: None,
            luma_stddev: None,
            mean_brightness: None,
        },
        findings: vec![CheckFinding {
            check: "frame_integrity".to_string(),
            code: "check.frame_unreadable".to_string(),
            frame_index,
            tick,
            message: format!("frame file is unreadable/corrupted: {reason}"),
            next_step: "Delete the damaged frame file and re-render it atomically.".to_string(),
            measured: None,
            limit: None,
        }],
    }
}

fn detect_is_exr(path: &Path) -> bool {
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        if ext.eq_ignore_ascii_case("exr") {
            return true;
        }
        if ext.eq_ignore_ascii_case("png") {
            return false;
        }
    }
    if let Ok(mut f) = File::open(path) {
        let mut magic = [0u8; 4];
        if f.read_exact(&mut magic).is_ok() {
            return magic == [0x76, 0x2f, 0x31, 0x01];
        }
    }
    false
}

/// Summary metrics for [`check_sequence_integrity`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SequenceIntegrityMetrics {
    pub frames_expected: usize,
    pub frames_passed: usize,
    pub frames_failed: usize,
    pub leftover_temp_files: usize,
    pub per_frame: Vec<FrameIntegrityMetrics>,
}

/// Checks an ordered list of `(frame_index, tick, path)` entries across at most half of the
/// processor threads and scans `dir` for leftover temp files, returning metrics and findings
/// strictly in the order of `frames`.
pub fn check_sequence_integrity(
    dir: &Path,
    frames: &[(u32, i64, std::path::PathBuf)],
    config: IntegrityConfig,
) -> CheckResult<SequenceIntegrityMetrics> {
    let mut leftover_temp_files = 0usize;
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            if let Some(name) = entry.file_name().to_str()
                && (is_temp_file_name(name) || name.starts_with("_tmp"))
            {
                leftover_temp_files += 1;
            }
        }
    }

    if frames.is_empty() {
        return CheckResult {
            check: "sequence_integrity".to_string(),
            verdict: Verdict::Fail,
            metrics: SequenceIntegrityMetrics {
                frames_expected: 0,
                frames_passed: 0,
                frames_failed: 0,
                leftover_temp_files,
                per_frame: Vec::new(),
            },
            findings: vec![CheckFinding {
                check: "sequence_integrity".to_string(),
                code: "check.empty_sequence".to_string(),
                frame_index: None,
                tick: None,
                message: "no frames supplied to sequence integrity check".to_string(),
                next_step: "Provide at least one frame to check_sequence_integrity.".to_string(),
                measured: Some(0.0),
                limit: Some(1.0),
            }],
        };
    }

    let hw_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2);
    let max_workers = (hw_threads / 2).max(1);
    let worker_count = frames.len().min(max_workers).max(1);

    let mut ordered: Vec<Option<CheckResult<FrameIntegrityMetrics>>> =
        (0..frames.len()).map(|_| None).collect();

    if worker_count <= 1 {
        for (slot, (idx, tick, path)) in ordered.iter_mut().zip(frames.iter()) {
            *slot = Some(check_frame_file(path, Some(*idx), Some(*tick), config));
        }
    } else {
        let next_idx = AtomicUsize::new(0);
        let worker_batches: Vec<Vec<(usize, CheckResult<FrameIntegrityMetrics>)>> =
            std::thread::scope(|scope| {
                let handles: Vec<_> = (0..worker_count)
                    .map(|_| {
                        scope.spawn(|| {
                            let mut local = Vec::new();
                            loop {
                                let i = next_idx.fetch_add(1, Ordering::Relaxed);
                                if i >= frames.len() {
                                    break;
                                }
                                let (idx, tick, path) = &frames[i];
                                let r = check_frame_file(path, Some(*idx), Some(*tick), config);
                                local.push((i, r));
                            }
                            local
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
        for batch in worker_batches {
            for (i, r) in batch {
                ordered[i] = Some(r);
            }
        }
    }

    let mut findings = Vec::new();
    let mut per_frame = Vec::with_capacity(frames.len());
    let mut passed = 0usize;
    let mut failed = 0usize;

    for r in ordered.into_iter().flatten() {
        if r.passed() {
            passed += 1;
        } else {
            failed += 1;
            findings.extend(r.findings);
        }
        per_frame.push(r.metrics);
    }

    let verdict = if findings.is_empty() {
        Verdict::Pass
    } else {
        Verdict::Fail
    };

    CheckResult {
        check: "sequence_integrity".to_string(),
        verdict,
        metrics: SequenceIntegrityMetrics {
            frames_expected: frames.len(),
            frames_passed: passed,
            frames_failed: failed,
            leftover_temp_files,
            per_frame,
        },
        findings,
    }
}
