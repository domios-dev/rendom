use crate::atomic::move_to_new_name;
use crate::{OutputError, OutputErrorCode, temp_path_for};
use crossbeam_channel::{Receiver, Sender, bounded};
use rendom_image::{ColorSpace, Image, PixelBuffer, PixelFormat};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::Instant;

/// Video codec supported through `ffmpeg`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoCodec {
    /// H.264 / AVC (`libx264`).
    H264,
    /// H.265 / HEVC (`libx265`).
    H265,
    /// Apple ProRes 422 HQ (`prores_ks`).
    ProRes422Hq,
}

impl Default for VideoCodec {
    fn default() -> Self {
        Self::H264
    }
}

/// Explicit container/bitstream colour metadata tags passed to `ffmpeg`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoColorTags {
    pub color_primaries: String,
    pub color_trc: String,
    pub colorspace: String,
    pub color_range: String,
}

impl VideoColorTags {
    /// Standard BT.709 / sRGB-compatible SDR video tags (YouTube, Instagram, TikTok, X).
    pub fn bt709() -> Self {
        Self {
            color_primaries: "bt709".to_string(),
            color_trc: "bt709".to_string(),
            colorspace: "bt709".to_string(),
            color_range: "tv".to_string(),
        }
    }
}

impl Default for VideoColorTags {
    fn default() -> Self {
        Self::bt709()
    }
}

/// Configuration for `ffmpeg` video encoding.
///
/// Frame rate is stored as an exact `(numerator, denominator)` fraction matching
/// `rendom_image::FrameMetadata::frame_rate` (e.g. `(24, 1)` or `(24000, 1001)`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoConfig {
    pub width: u32,
    pub height: u32,
    pub frame_rate: (u32, u32),
    pub codec: VideoCodec,
    pub crf: u8,
    pub pixel_format: String,
    pub color_tags: VideoColorTags,
    pub ffmpeg_bin: PathBuf,
    /// Optional exact number of frames the video must receive/encode.
    #[serde(default)]
    pub expected_frames: Option<usize>,
}

impl VideoConfig {
    /// Creates an H.264 BT.709 `yuv420p` configuration for `width x height` at `frame_rate`.
    pub fn h264_bt709(width: u32, height: u32, frame_rate: (u32, u32)) -> Self {
        Self {
            width,
            height,
            frame_rate,
            codec: VideoCodec::H264,
            crf: 18,
            pixel_format: "yuv420p".to_string(),
            color_tags: VideoColorTags::bt709(),
            ffmpeg_bin: PathBuf::from("ffmpeg"),
            expected_frames: None,
        }
    }

    /// Tells the encoder the exact number of frames it must get; fewer or more fails before replacing
    /// the destination film.
    pub fn with_expected_frames(mut self, count: usize) -> Self {
        self.expected_frames = Some(count);
        self
    }

    /// Encode checked PNG frames and attach an exact-length PCM WAV.
    pub fn encode_png_sequence_with_audio(
        self,
        input_pattern: &Path,
        start_number: u32,
        output_path: &Path,
        audio: Option<&Path>,
    ) -> Result<VideoEncodeSummary, OutputError> {
        encode_png_sequence_with_audio(input_pattern, start_number, output_path, self, audio)
    }

    fn frame_rate_arg(&self) -> String {
        let (num, den) = self.frame_rate;
        if den == 1 {
            num.to_string()
        } else {
            format!("{num}/{den}")
        }
    }

    fn validate(&self, output_path: &Path) -> Result<(), OutputError> {
        if self.width == 0 || self.height == 0 {
            return Err(OutputError::new(
                OutputErrorCode::OutputInvalidImage,
                format!("video dimensions must be non-zero, got {}x{}", self.width, self.height),
                "Provide non-zero width and height in VideoConfig.",
                Some(output_path.to_path_buf()),
            ));
        }
        if self.frame_rate.0 == 0 || self.frame_rate.1 == 0 {
            return Err(OutputError::new(
                OutputErrorCode::OutputInvalidImage,
                format!(
                    "video frame_rate fraction must have non-zero numerator and denominator, got {:?}",
                    self.frame_rate
                ),
                "Set VideoConfig::frame_rate to a valid fraction such as (24, 1).",
                Some(output_path.to_path_buf()),
            ));
        }
        if self.pixel_format == "yuv420p" && (self.width % 2 != 0 || self.height % 2 != 0) {
            return Err(OutputError::new(
                OutputErrorCode::OutputInvalidImage,
                format!(
                    "yuv420p requires even dimensions, got {}x{}",
                    self.width, self.height
                ),
                "Use even width and height or select yuv444p.",
                Some(output_path.to_path_buf()),
            ));
        }
        if self.expected_frames == Some(0) {
            return Err(OutputError::new(
                OutputErrorCode::OutputInvalidImage,
                "video expected_frames must be at least 1, got 0",
                "Set VideoConfig::expected_frames to a positive frame count or None.",
                Some(output_path.to_path_buf()),
            ));
        }
        Ok(())
    }

    fn push_codec_and_color_args(&self, cmd: &mut Command, output_path: &Path) {
        let matrix = &self.color_tags.colorspace;
        let range_arg = match self.color_tags.color_range.as_str() {
            "pc" | "full" | "jpeg" => "full",
            _ => "tv",
        };
        cmd.args([
            "-vf",
            &format!(
                "scale=out_color_matrix={matrix}:out_range={range_arg},setparams=colorspace={matrix}:color_primaries={}:color_trc={}:range={range_arg}",
                self.color_tags.color_primaries,
                self.color_tags.color_trc,
            ),
        ]);

        match self.codec {
            VideoCodec::H264 => {
                cmd.args([
                    "-c:v",
                    "libx264",
                    "-crf",
                    &self.crf.to_string(),
                    "-preset",
                    "medium",
                    "-pix_fmt",
                    &self.pixel_format,
                ]);
            }
            VideoCodec::H265 => {
                cmd.args([
                    "-c:v",
                    "libx265",
                    "-crf",
                    &self.crf.to_string(),
                    "-preset",
                    "medium",
                    "-pix_fmt",
                    &self.pixel_format,
                ]);
            }
            VideoCodec::ProRes422Hq => {
                cmd.args([
                    "-c:v",
                    "prores_ks",
                    "-profile:v",
                    "3",
                    "-pix_fmt",
                    "yuv422p10le",
                ]);
            }
        }

        cmd.args([
            "-colorspace",
            &self.color_tags.colorspace,
            "-color_primaries",
            &self.color_tags.color_primaries,
            "-color_trc",
            &self.color_tags.color_trc,
            "-color_range",
            &self.color_tags.color_range,
        ]);

        if output_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("mp4") || ext.eq_ignore_ascii_case("mov"))
        {
            cmd.args(["-movflags", "+faststart"]);
        }
    }
}

/// Summary returned after successfully encoding a video file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoEncodeSummary {
    pub output_path: PathBuf,
    pub frames_written: usize,
}

/// Streaming video encoder piping raw frames straight into `ffmpeg` and committing atomically.
pub struct VideoEncoder {
    config: VideoConfig,
    final_path: PathBuf,
    tmp_path: PathBuf,
    audio: Option<PathBuf>,
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    frames_written: usize,
}

impl VideoEncoder {
    /// Spawns `ffmpeg` writing to a temporary file in the same directory as `output_path`.
    pub fn start(
        output_path: impl AsRef<Path>,
        config: VideoConfig,
    ) -> Result<Self, OutputError> {
        Self::start_with_audio(output_path, config, None)
    }

    /// Start a video whose finished picture will be muxed with a 48 kHz WAV.
    /// The caller retains the WAV until finish.
    pub fn start_with_audio(
        output_path: impl AsRef<Path>,
        config: VideoConfig,
        audio: Option<&Path>,
    ) -> Result<Self, OutputError> {
        let final_path = output_path.as_ref().to_path_buf();
        config.validate(&final_path)?;

        let tmp_path = temp_path_for(&final_path)?;
        let parent = tmp_path.parent().unwrap_or_else(|| Path::new("."));
        if !parent.as_os_str().is_empty() && !parent.exists() {
            fs::create_dir_all(parent)
                .map_err(|e| OutputError::from_io(e, parent, "create video output directory"))?;
        }

        let rate = config.frame_rate_arg();
        let mut cmd = Command::new(&config.ffmpeg_bin);
        cmd.args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s:v",
            &format!("{}x{}", config.width, config.height),
            "-r",
            &rate,
            "-i",
            "pipe:0",
        ]);
        config.push_codec_and_color_args(&mut cmd, &final_path);
        cmd.arg(&tmp_path);
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        let mut child = cmd
            .spawn()
            .map_err(|e| map_spawn_error(e, &config.ffmpeg_bin, &final_path))?;
        let stdin = child.stdin.take();

        Ok(Self {
            config,
            final_path,
            tmp_path,
            audio: audio.map(Path::to_owned),
            child: Some(child),
            stdin,
            frames_written: 0,
        })
    }

    /// Pipes one [`Image`] frame to `ffmpeg`.
    ///
    /// Accepts any colour image of matching size; `Rgb8` sRGB is written directly, and other colour
    /// formats are converted to sRGB `Rgb8`.
    pub fn write_frame(&mut self, image: &Image) -> Result<(), OutputError> {
        if image.width() != self.config.width || image.height() != self.config.height {
            return Err(OutputError::new(
                OutputErrorCode::OutputInvalidImage,
                format!(
                    "video frame size {} does not match VideoConfig {}x{}",
                    image.size(),
                    self.config.width,
                    self.config.height
                ),
                "Render or resize every frame to match VideoConfig dimensions.",
                Some(self.final_path.clone()),
            ));
        }

        let rgb8 = if image.format() == PixelFormat::Rgb8 && image.color_space() == ColorSpace::Srgb
        {
            None
        } else {
            Some(image.to_srgb_rgb8()?)
        };

        let bytes: &[u8] = match &rgb8 {
            Some(converted) => match converted.pixels() {
                PixelBuffer::U8(v) => v,
                _ => unreachable!(),
            },
            None => match image.pixels() {
                PixelBuffer::U8(v) => v,
                _ => unreachable!(),
            },
        };

        let stdin = self.stdin.as_mut().ok_or_else(|| {
            OutputError::new(
                OutputErrorCode::OutputWriterClosed,
                "cannot write frame after VideoEncoder stdin was closed",
                "Create a new VideoEncoder before writing more frames.",
                Some(self.final_path.clone()),
            )
        })?;

        stdin.write_all(bytes).map_err(|e| {
            OutputError::new(
                OutputErrorCode::OutputFfmpegFailed,
                format!("failed to pipe frame {} to ffmpeg: {e}", self.frames_written),
                "Inspect ffmpeg stderr and verify codec/size/color settings.",
                Some(self.final_path.clone()),
            )
        })?;

        self.frames_written += 1;
        Ok(())
    }

    /// Closes the pipe, waits for `ffmpeg` to finish encoding, and atomically renames the temp video
    /// into its final path.
    pub fn finish(mut self) -> Result<VideoEncodeSummary, OutputError> {
        if self.frames_written == 0 {
            self.abort_cleanup();
            return Err(OutputError::new(
                OutputErrorCode::OutputInvalidImage,
                "cannot finish video with zero frames written",
                "Call VideoEncoder::write_frame at least once before finish().",
                Some(self.final_path.clone()),
            ));
        }
        if let Some(expected) = self.config.expected_frames
            && self.frames_written != expected
        {
            let got = self.frames_written;
            self.abort_cleanup();
            return Err(OutputError::new(
                OutputErrorCode::OutputInvalidImage,
                format!(
                    "video '{}' expected {} frames, but received {} (missing frame {})",
                    self.final_path.display(),
                    expected,
                    got,
                    got
                ),
                "Supply every expected frame before calling VideoEncoder::finish().",
                Some(self.final_path.clone()),
            ));
        }

        drop(self.stdin.take());
        let child = self.child.take().ok_or_else(|| {
            OutputError::new(
                OutputErrorCode::OutputWriterClosed,
                "ffmpeg child process already finished",
                "Call VideoEncoder::finish() only once.",
                Some(self.final_path.clone()),
            )
        })?;

        let output = child.wait_with_output().map_err(|e| {
            let _ = fs::remove_file(&self.tmp_path);
            OutputError::from_io(e, &self.final_path, "wait for ffmpeg process")
        })?;

        if !output.status.success() {
            let _ = fs::remove_file(&self.tmp_path);
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            return Err(OutputError::new(
                OutputErrorCode::OutputFfmpegFailed,
                format!(
                    "ffmpeg exited with status {} while encoding '{}': {stderr}",
                    output.status,
                    self.final_path.display()
                ),
                "Check ffmpeg installation, codec parameters, and disk space, then retry.",
                Some(self.final_path.clone()),
            ));
        }

        finish_video(&self.tmp_path, &self.final_path, &self.config.ffmpeg_bin, self.audio.as_deref())?;

        Ok(VideoEncodeSummary {
            output_path: self.final_path.clone(),
            frames_written: self.frames_written,
        })
    }

    fn abort_cleanup(&mut self) {
        drop(self.stdin.take());
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        let _ = fs::remove_file(&self.tmp_path);
    }
}

impl Drop for VideoEncoder {
    fn drop(&mut self) {
        if self.child.is_some() {
            self.abort_cleanup();
        }
    }
}

/// Encodes an existing numbered PNG sequence (e.g. `dir/f_%05d.png`) into a video file atomically.
///
/// Verifies there are no missing frames (gaps) in the sequence and that each has the size of `config`, matches [`VideoConfig::expected_frames`]
/// when set, probes the newly encoded temporary video BEFORE replacing `output_path`, and keeps the
/// newly encoded film as `<name>.new.<ext>` if another program holds `output_path`.
pub fn encode_png_sequence_to_video(
    input_pattern: &Path,
    start_number: u32,
    output_path: &Path,
    config: VideoConfig,
) -> Result<VideoEncodeSummary, OutputError> {
    encode_png_sequence_with_audio(input_pattern, start_number, output_path, config, None)
}

fn encode_png_sequence_with_audio(
    input_pattern: &Path,
    start_number: u32,
    output_path: &Path,
    config: VideoConfig,
    audio: Option<&Path>,
) -> Result<VideoEncodeSummary, OutputError> {
    config.validate(output_path)?;

    let parsed_pattern = parse_sequence_pattern(input_pattern);
    let expected_count = verify_sequence_files(
        input_pattern,
        parsed_pattern.as_ref(),
        start_number,
        config.expected_frames,
    )?;
    if let (Some(pattern), Some(count)) = (&parsed_pattern, expected_count) {
        verify_frame_sizes(pattern, start_number, count, &config)?;
    }

    let tmp_path = temp_path_for(output_path)?;
    let parent = tmp_path.parent().unwrap_or_else(|| Path::new("."));
    if !parent.as_os_str().is_empty() && !parent.exists() {
        fs::create_dir_all(parent)
            .map_err(|e| OutputError::from_io(e, parent, "create video output directory"))?;
    }

    let rate = config.frame_rate_arg();
    let mut cmd = Command::new(&config.ffmpeg_bin);
    cmd.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-framerate",
        &rate,
        "-start_number",
        &start_number.to_string(),
        "-i",
    ]);
    cmd.arg(input_pattern);
    if let Some(exact) = config.expected_frames {
        cmd.args(["-frames:v", &exact.to_string()]);
    }
    config.push_codec_and_color_args(&mut cmd, output_path);
    cmd.arg(&tmp_path);

    let output = cmd
        .output()
        .map_err(|e| map_spawn_error(e, &config.ffmpeg_bin, output_path))?;

    if !output.status.success() {
        let _ = fs::remove_file(&tmp_path);
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(OutputError::new(
            OutputErrorCode::OutputFfmpegFailed,
            format!(
                "ffmpeg exited with status {} while encoding sequence '{}': {stderr}",
                output.status,
                input_pattern.display()
            ),
            "Verify the PNG sequence pattern, start_number, and frame files exist, then retry.",
            Some(output_path.to_path_buf()),
        ));
    }

    // Probe the newly encoded temp file BEFORE touching any existing output_path.
    let probed = match probe_video(&tmp_path, None) {
        Ok(p) => p,
        // The probe has read the film and found it bad.
        Err(err)
            if matches!(
                err.code,
                OutputErrorCode::OutputFfmpegFailed | OutputErrorCode::OutputDecodeFailed
            ) =>
        {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }
        // The probe did not run, which says nothing against the film.
        Err(err) => return Err(keep_finished_video(&tmp_path, output_path, err)),
    };

    if let Some(expected) = expected_count
        && probed.frame_count != expected as u64
    {
        let _ = fs::remove_file(&tmp_path);
        let missing_frame = start_number as u64 + probed.frame_count;
        let missing_detail = parsed_pattern
            .as_ref()
            .and_then(|p| u32::try_from(missing_frame).ok().map(|n| p.path_for(n)))
            .map(|p| format!(" ('{}')", p.display()))
            .unwrap_or_default();
        return Err(OutputError::new(
            OutputErrorCode::OutputInvalidImage,
            format!(
                "encoded {} frames from '{}', expected {} (missing or unreadable frame {missing_frame}{missing_detail})",
                probed.frame_count,
                input_pattern.display(),
                expected
            ),
            "Render the missing frame(s) and re-run video encoding; the previous film was kept unchanged.",
            Some(output_path.to_path_buf()),
        ));
    }

    finish_video(&tmp_path, output_path, &config.ffmpeg_bin, audio)?;

    Ok(VideoEncodeSummary {
        output_path: output_path.to_path_buf(),
        frames_written: probed.frame_count as usize,
    })
}

/// Attach an exact-length PCM WAV to an already encoded temporary video. Keep
/// the picture bitstream and publish only once both streams are ready.
fn finish_video(
    tmp_path: &Path,
    final_path: &Path,
    ffmpeg_bin: &Path,
    audio: Option<&Path>,
) -> Result<(), OutputError> {
    let Some(audio) = audio else {
        return replace_finished_video(tmp_path, final_path);
    };
    let muxed = temp_path_for(final_path).inspect_err(|_| {
        let _ = fs::remove_file(tmp_path);
    })?;
    let mut command = Command::new(ffmpeg_bin);
    command.args(["-nostdin", "-v", "error", "-xerror", "-y", "-i"])
        .arg(tmp_path)
        .arg("-i")
        .arg(audio)
        .args(["-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
            "-ar", "48000", "-ac", "2", "-b:a", "256k"]);
    if is_quicktime(final_path) {
        command.args(["-movie_timescale", "48000", "-movflags", "+faststart"]);
    }
    let output = command.arg(&muxed).output();
    let _ = fs::remove_file(tmp_path);
    let output = output.map_err(|error| {
        let _ = fs::remove_file(&muxed);
        map_spawn_error(error, ffmpeg_bin, final_path)
    })?;
    if !output.status.success() {
        let _ = fs::remove_file(&muxed);
        return Err(OutputError::new(
            OutputErrorCode::OutputFfmpegFailed,
            format!("AAC mux failed: {}", String::from_utf8_lossy(&output.stderr).trim()),
            "Check the sound mix and FFmpeg installation, then retry.",
            Some(final_path.to_owned()),
        ));
    }
    replace_finished_video(&muxed, final_path)
}

fn is_quicktime(path: &Path) -> bool {
    path.extension().and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("mp4") || ext.eq_ignore_ascii_case("mov"))
}

/// Moves a finished temporary video into `final_path` using [`rendom_files::replace`].
/// If another program holds `final_path`, keeps the film under a normal name of its own.
fn replace_finished_video(tmp_path: &Path, final_path: &Path) -> Result<(), OutputError> {
    if let Err(err) = rendom_files::replace(tmp_path, final_path) {
        let mapped = OutputError::from_io(err, final_path, "atomic rename of encoded video");
        return Err(keep_finished_video(tmp_path, final_path, mapped));
    }
    Ok(())
}

/// Gives a finished film that could not get `final_path` a name that no cleaning touches, such as
/// `clip.new.mp4`, and adds that name to the error.
fn keep_finished_video(tmp_path: &Path, final_path: &Path, why: OutputError) -> OutputError {
    let kept = move_to_new_name(tmp_path, final_path).unwrap_or_else(|_| tmp_path.to_path_buf());
    OutputError::new(
        why.code,
        format!(
            "{}; the new film is finished and was kept at '{}'",
            why.message,
            kept.display()
        ),
        if why.code == OutputErrorCode::OutputFfmpegNotFound {
            format!("{} The film at '{}' is not checked.", why.next_step, kept.display())
        } else {
            format!(
                "Use '{}', or close the program that holds '{}' and repeat the same command.",
                kept.display(),
                final_path.display()
            )
        },
        Some(kept),
    )
}

struct SequencePattern {
    dir: PathBuf,
    prefix: String,
    width: usize,
    zero_pad: bool,
    suffix: String,
}

impl SequencePattern {
    fn path_for(&self, frame: u32) -> PathBuf {
        let num = if self.width > 0 && self.zero_pad {
            format!("{:0width$}", frame, width = self.width)
        } else if self.width > 0 {
            format!("{:width$}", frame, width = self.width)
        } else {
            frame.to_string()
        };
        self.dir.join(format!("{}{}{}", self.prefix, num, self.suffix))
    }

    fn parse_frame_number(&self, file_name: &str) -> Option<u32> {
        let rest = file_name.strip_prefix(&self.prefix)?;
        let num_str = rest.strip_suffix(&self.suffix)?;
        if num_str.is_empty() || !num_str.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        if self.zero_pad && self.width > 0 && num_str.len() < self.width {
            return None;
        }
        num_str.parse::<u32>().ok()
    }
}

fn parse_sequence_pattern(input_pattern: &Path) -> Option<SequencePattern> {
    let file_name = input_pattern.file_name()?.to_str()?;
    let bytes = file_name.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'%' {
                i += 2;
                continue;
            }
            let prefix = file_name[..i].replace("%%", "%");
            let mut j = i + 1;
            let zero_pad = j < bytes.len() && bytes[j] == b'0';
            if zero_pad {
                j += 1;
            }
            let width_start = j;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'd' {
                let width = if j > width_start {
                    file_name[width_start..j].parse::<usize>().ok()?
                } else {
                    0
                };
                let suffix = file_name[j + 1..].replace("%%", "%");
                let dir = input_pattern
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or_else(|| Path::new("."))
                    .to_path_buf();
                return Some(SequencePattern {
                    dir,
                    prefix,
                    width,
                    zero_pad,
                    suffix,
                });
            }
        }
        i += 1;
    }
    None
}

fn verify_sequence_files(
    input_pattern: &Path,
    pattern: Option<&SequencePattern>,
    start_number: u32,
    expected_frames: Option<usize>,
) -> Result<Option<usize>, OutputError> {
    let Some(pat) = pattern else {
        return Ok(expected_frames);
    };

    if let Some(expected) = expected_frames {
        for offset in 0..expected {
            let frame_num = start_number.checked_add(offset as u32).ok_or_else(|| {
                OutputError::new(
                    OutputErrorCode::OutputInvalidImage,
                    format!("frame index overflow starting at {start_number} with {expected} frames"),
                    "Use a smaller start_number or expected_frames.",
                    Some(input_pattern.to_path_buf()),
                )
            })?;
            let path = pat.path_for(frame_num);
            match fs::metadata(&path) {
                Ok(meta) if meta.is_file() && meta.len() > 0 => {}
                _ => {
                    return Err(OutputError::new(
                        OutputErrorCode::OutputInvalidImage,
                        format!(
                            "PNG sequence '{}' is missing frame {} ('{}') of {} expected frames ({}..{})",
                            input_pattern.display(),
                            frame_num,
                            path.display(),
                            expected,
                            start_number,
                            start_number as u64 + expected as u64
                        ),
                        "Render the missing frame before encoding; the previous film was kept unchanged.",
                        Some(path),
                    ));
                }
            }
        }
        return Ok(Some(expected));
    }

    // No explicit expected_frames: scan the directory so a gap between start_number and the highest
    // numbered frame on disk still fails instead of silently truncating the video.
    let entries = fs::read_dir(&pat.dir)
        .map_err(|e| OutputError::from_io(e, &pat.dir, "read PNG sequence directory"))?;
    let mut present = std::collections::BTreeSet::new();
    for entry in entries.flatten() {
        if let Some(name) = entry.file_name().to_str()
            && let Some(num) = pat.parse_frame_number(name)
            && num >= start_number
            && entry.metadata().is_ok_and(|m| m.is_file() && m.len() > 0)
        {
            present.insert(num);
        }
    }

    let Some(&max_frame) = present.iter().next_back() else {
        let first_path = pat.path_for(start_number);
        return Err(OutputError::new(
            OutputErrorCode::OutputInvalidImage,
            format!(
                "PNG sequence '{}' has no frames starting at frame {} ('{}')",
                input_pattern.display(),
                start_number,
                first_path.display()
            ),
            "Verify the PNG sequence path and start_number, then retry.",
            Some(first_path),
        ));
    };

    for frame_num in start_number..=max_frame {
        if !present.contains(&frame_num) {
            let missing_path = pat.path_for(frame_num);
            return Err(OutputError::new(
                OutputErrorCode::OutputInvalidImage,
                format!(
                    "PNG sequence '{}' has a gap: missing frame {} ('{}') in range {}..={}",
                    input_pattern.display(),
                    frame_num,
                    missing_path.display(),
                    start_number,
                    max_frame
                ),
                "Render the missing frame(s) or set VideoConfig::expected_frames; the previous film was kept unchanged.",
                Some(missing_path),
            ));
        }
    }

    Ok(Some((max_frame - start_number + 1) as usize))
}

/// Width and height of a PNG or EXR file. Reads only its head.
pub fn frame_file_size(path: &Path) -> Result<(u32, u32), OutputError> {
    let bad = |why: String| {
        OutputError::new(
            OutputErrorCode::OutputDecodeFailed,
            format!("'{}' is not a readable picture: {why}", path.display()),
            "Render this frame again.",
            Some(path.to_path_buf()),
        )
    };
    if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("exr")) {
        let meta = exr::meta::MetaData::read_from_file(path, false).map_err(|e| bad(e.to_string()))?;
        let size = meta.headers.first().ok_or_else(|| bad("it has no layer".to_string()))?.layer_size;
        return Ok((size.width() as u32, size.height() as u32));
    }
    let file = fs::File::open(path).map_err(|e| OutputError::from_io(e, path, "open frame"))?;
    let reader = png::Decoder::new(std::io::BufReader::new(file))
        .read_info()
        .map_err(|e| bad(e.to_string()))?;
    Ok(reader.info().size())
}

/// Refuses a sequence with a frame of another size, which `ffmpeg` would silently scale.
/// Reads only the head of each PNG.
fn verify_frame_sizes(
    pattern: &SequencePattern,
    start_number: u32,
    count: usize,
    config: &VideoConfig,
) -> Result<(), OutputError> {
    for frame in (start_number..).take(count) {
        let path = pattern.path_for(frame);
        if !path.extension().is_some_and(|e| e.eq_ignore_ascii_case("png")) {
            return Ok(());
        }
        let refuse = |what: String| {
            OutputError::new(
                OutputErrorCode::OutputInvalidImage,
                format!("frame {frame} ('{}') {what}", path.display()),
                "Render this frame again at the size of the others, then repeat; nothing was encoded and the previous film was kept unchanged.",
                Some(path.clone()),
            )
        };
        let (width, height) =
            frame_file_size(&path).map_err(|e| refuse(format!("cannot be read: {}", e.message)))?;
        if (width, height) != (config.width, config.height) {
            return Err(refuse(format!(
                "is {width}x{height}, the film is {}x{}",
                config.width, config.height
            )));
        }
    }
    Ok(())
}

/// Probed metadata of an encoded video stream reported by `ffprobe`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VideoProbe {
    pub width: u32,
    pub height: u32,
    pub frame_count: u64,
    pub frame_rate: (u32, u32),
    pub fps: f64,
    pub codec_name: String,
    pub pix_fmt: String,
    pub color_space: Option<String>,
    pub color_transfer: Option<String>,
    pub color_primaries: Option<String>,
    pub color_range: Option<String>,
}

/// Runs `ffprobe` on a video file and returns its decoded stream dimensions, frame count, frame rate, and colour tags.
pub fn probe_video(
    video_path: &Path,
    ffprobe_bin: Option<&Path>,
) -> Result<VideoProbe, OutputError> {
    let bin = ffprobe_bin.unwrap_or_else(|| Path::new("ffprobe"));
    let output = Command::new(bin)
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,nb_read_frames,codec_name,pix_fmt,color_space,color_transfer,color_primaries,color_range",
            "-of",
            "json",
        ])
        .arg(video_path)
        .output()
        .map_err(|e| map_spawn_error(e, bin, video_path))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(OutputError::new(
            OutputErrorCode::OutputFfmpegFailed,
            format!("ffprobe failed on '{}': {stderr}", video_path.display()),
            "Verify the video file exists and is readable, and that ffprobe is on PATH.",
            Some(video_path.to_path_buf()),
        ));
    }

    #[derive(Deserialize)]
    struct FfprobeRoot {
        streams: Vec<FfprobeStream>,
    }

    #[derive(Deserialize)]
    struct FfprobeStream {
        width: u32,
        height: u32,
        r_frame_rate: Option<String>,
        avg_frame_rate: Option<String>,
        nb_frames: Option<String>,
        nb_read_frames: Option<String>,
        codec_name: String,
        pix_fmt: String,
        color_space: Option<String>,
        color_transfer: Option<String>,
        color_primaries: Option<String>,
        color_range: Option<String>,
    }

    let parsed: FfprobeRoot = serde_json::from_slice(&output.stdout).map_err(|e| {
        OutputError::new(
            OutputErrorCode::OutputDecodeFailed,
            format!("failed to parse ffprobe JSON for '{}': {e}", video_path.display()),
            "Run ffprobe directly to inspect its output format.",
            Some(video_path.to_path_buf()),
        )
    })?;

    let stream = parsed.streams.into_iter().next().ok_or_else(|| {
        OutputError::new(
            OutputErrorCode::OutputDecodeFailed,
            format!("ffprobe reported no video stream in '{}'", video_path.display()),
            "Ensure the file contains a valid video stream.",
            Some(video_path.to_path_buf()),
        )
    })?;

    let frame_count = stream
        .nb_read_frames
        .as_deref()
        .or(stream.nb_frames.as_deref())
        .and_then(|s| s.parse::<u64>().ok())
        .ok_or_else(|| {
            OutputError::new(
                OutputErrorCode::OutputDecodeFailed,
                format!("ffprobe could not determine frame count for '{}'", video_path.display()),
                "Inspect the video container with ffprobe.",
                Some(video_path.to_path_buf()),
            )
        })?;

    let frame_rate = stream
        .r_frame_rate
        .as_deref()
        .or(stream.avg_frame_rate.as_deref())
        .and_then(parse_fraction)
        .ok_or_else(|| {
            OutputError::new(
                OutputErrorCode::OutputDecodeFailed,
                format!("ffprobe could not determine frame rate for '{}'", video_path.display()),
                "Inspect the video stream frame rate with ffprobe.",
                Some(video_path.to_path_buf()),
            )
        })?;
    let fps = frame_rate.0 as f64 / frame_rate.1 as f64;

    Ok(VideoProbe {
        width: stream.width,
        height: stream.height,
        frame_count,
        frame_rate,
        fps,
        codec_name: stream.codec_name,
        pix_fmt: stream.pix_fmt,
        color_space: stream.color_space,
        color_transfer: stream.color_transfer,
        color_primaries: stream.color_primaries,
        color_range: stream.color_range,
    })
}

fn parse_fraction(s: &str) -> Option<(u32, u32)> {
    if let Some((num, den)) = s.split_once('/') {
        let n: u32 = num.parse().ok()?;
        let d: u32 = den.parse().ok()?;
        if n > 0 && d > 0 { Some((n, d)) } else { None }
    } else {
        let n: u32 = s.parse().ok()?;
        if n > 0 { Some((n, 1)) } else { None }
    }
}

fn map_spawn_error(err: std::io::Error, bin: &Path, target: &Path) -> OutputError {
    if err.kind() == std::io::ErrorKind::NotFound {
        OutputError::new(
            OutputErrorCode::OutputFfmpegNotFound,
            format!("executable '{}' was not found on PATH: {err}", bin.display()),
            "Install ffmpeg 7.1.1+ and ensure ffmpeg/ffprobe are on PATH, or set VideoConfig::ffmpeg_bin.",
            Some(target.to_path_buf()),
        )
    } else {
        OutputError::from_io(err, target, &format!("spawn '{}'", bin.display()))
    }
}

/// Raw pixel layout streamed into [`VideoPipe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RawPixelFormat {
    /// Packed 24-bit sRGB (`R, G, B`, 3 bytes per pixel).
    Rgb24,
    /// Packed 32-bit sRGB (`R, G, B, A`, 4 bytes per pixel — matches GPU `Format::Rgba8` directly).
    Rgba8,
}

impl RawPixelFormat {
    pub fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Rgb24 => 3,
            Self::Rgba8 => 4,
        }
    }

    fn ffmpeg_pix_fmt(self) -> &'static str {
        match self {
            Self::Rgb24 => "rgb24",
            Self::Rgba8 => "rgba",
        }
    }
}

/// Hardware acceleration policy for [`VideoPipe`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HardwareEncoder {
    /// Prefer NVIDIA NVENC (`h264_nvenc` / `hevc_nvenc`) when available, else software (`libx264` / `libx265`).
    #[default]
    Auto,
    /// Require NVIDIA NVENC hardware encoding.
    Nvenc,
    /// Always use software encoding (`libx264` / `libx265`).
    Software,
}

/// Configuration for direct asynchronous raw-frame streaming via [`VideoPipe`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoPipeConfig {
    pub width: u32,
    pub height: u32,
    pub frame_rate: (u32, u32),
    pub input_format: RawPixelFormat,
    pub codec: VideoCodec,
    /// Constant quality level (`-cq` for NVENC, `-crf` for libx264/libx265; default `16`).
    pub cq: u8,
    pub pixel_format: String,
    pub color_tags: VideoColorTags,
    pub ffmpeg_bin: PathBuf,
    pub hardware: HardwareEncoder,
    pub expected_frames: Option<usize>,
    /// Number of raw frames buffered between the render thread and `ffmpeg` stdin.
    pub queue_depth: usize,
}

impl VideoPipeConfig {
    /// High-quality BT.709 `yuv420p` H.264 pipe expecting raw `Rgba8` frames at `-cq 16` with NVENC auto-detect.
    pub fn h264_bt709(width: u32, height: u32, frame_rate: (u32, u32)) -> Self {
        Self {
            width,
            height,
            frame_rate,
            input_format: RawPixelFormat::Rgba8,
            codec: VideoCodec::H264,
            cq: 16,
            pixel_format: "yuv420p".to_string(),
            color_tags: VideoColorTags::bt709(),
            ffmpeg_bin: PathBuf::from("ffmpeg"),
            hardware: HardwareEncoder::Auto,
            expected_frames: None,
            queue_depth: 4,
        }
    }

    pub fn with_input_format(mut self, format: RawPixelFormat) -> Self {
        self.input_format = format;
        self
    }

    pub fn with_cq(mut self, cq: u8) -> Self {
        self.cq = cq;
        self
    }

    pub fn with_hardware(mut self, hardware: HardwareEncoder) -> Self {
        self.hardware = hardware;
        self
    }

    pub fn with_expected_frames(mut self, count: usize) -> Self {
        self.expected_frames = Some(count);
        self
    }

    pub fn frame_bytes(&self) -> usize {
        self.width as usize * self.height as usize * self.input_format.bytes_per_pixel()
    }

    fn frame_rate_arg(&self) -> String {
        let (num, den) = self.frame_rate;
        if den == 1 {
            num.to_string()
        } else {
            format!("{num}/{den}")
        }
    }

    fn validate(&self, output_path: &Path) -> Result<(), OutputError> {
        let proxy = VideoConfig {
            width: self.width,
            height: self.height,
            frame_rate: self.frame_rate,
            codec: self.codec,
            crf: self.cq,
            pixel_format: self.pixel_format.clone(),
            color_tags: self.color_tags.clone(),
            ffmpeg_bin: self.ffmpeg_bin.clone(),
            expected_frames: self.expected_frames,
        };
        proxy.validate(output_path)
    }
}

/// Summary returned when [`VideoPipe::finish`] completes and atomically commits the output video.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VideoPipeSummary {
    pub output_path: PathBuf,
    pub frames_written: usize,
    pub encoder_name: String,
    pub hardware_accelerated: bool,
    pub write_ms: f64,
    pub drain_ms: f64,
}

/// Probes once per process whether `ffmpeg_bin` can encode using NVENC for `codec`.
pub fn detect_nvenc_encoder(ffmpeg_bin: &Path, codec: VideoCodec) -> Option<&'static str> {
    let nvenc_name = match codec {
        VideoCodec::H264 => "h264_nvenc",
        VideoCodec::H265 => "hevc_nvenc",
        VideoCodec::ProRes422Hq => return None,
    };
    static CACHE: OnceLock<Mutex<HashMap<(PathBuf, VideoCodec), bool>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (ffmpeg_bin.to_path_buf(), codec);
    if let Some(&ok) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return ok.then_some(nvenc_name);
    }
    let ok = Command::new(ffmpeg_bin)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=black:s=256x256:d=0.04",
            "-frames:v",
            "1",
            "-c:v",
            nvenc_name,
            "-f",
            "null",
            "-",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key, ok);
    ok.then_some(nvenc_name)
}

fn select_pipe_encoder(config: &VideoPipeConfig) -> (&'static str, bool) {
    // NVENC H.264/HEVC requires minimum frame dimensions (~145x49); fall back cleanly for tiny frames.
    let size_ok_for_nvenc = config.width >= 160 && config.height >= 64;
    match config.codec {
        VideoCodec::ProRes422Hq => ("prores_ks", false),
        VideoCodec::H264 => match config.hardware {
            HardwareEncoder::Software => ("libx264", false),
            HardwareEncoder::Nvenc => ("h264_nvenc", true),
            HardwareEncoder::Auto => {
                if size_ok_for_nvenc
                    && let Some(enc) = detect_nvenc_encoder(&config.ffmpeg_bin, VideoCodec::H264)
                {
                    (enc, true)
                } else {
                    ("libx264", false)
                }
            }
        },
        VideoCodec::H265 => match config.hardware {
            HardwareEncoder::Software => ("libx265", false),
            HardwareEncoder::Nvenc => ("hevc_nvenc", true),
            HardwareEncoder::Auto => {
                if size_ok_for_nvenc
                    && let Some(enc) = detect_nvenc_encoder(&config.ffmpeg_bin, VideoCodec::H265)
                {
                    (enc, true)
                } else {
                    ("libx265", false)
                }
            }
        },
    }
}

struct PipeWorkerResult {
    write_ms: f64,
    drain_ms: f64,
}

/// Asynchronous raw-frame video pipe streaming directly to `ffmpeg` (`h264_nvenc` / `libx264`)
/// with recycled frame buffers and atomic commit on [`VideoPipe::finish`]. Zero temp PNGs are written.
pub struct VideoPipe {
    config: VideoPipeConfig,
    final_path: PathBuf,
    tmp_path: PathBuf,
    audio: Option<PathBuf>,
    encoder_name: String,
    hardware_accelerated: bool,
    frame_bytes: usize,
    frames_pushed: usize,
    tx: Option<Sender<Vec<u8>>>,
    recycle_rx: Receiver<Vec<u8>>,
    abort: Arc<AtomicBool>,
    worker: Option<JoinHandle<Result<PipeWorkerResult, OutputError>>>,
}

impl VideoPipe {
    /// Spawns `ffmpeg` and its background feeder thread, writing to a temp video beside `output_path`.
    pub fn start(
        output_path: impl AsRef<Path>,
        config: VideoPipeConfig,
    ) -> Result<Self, OutputError> {
        Self::start_with_audio(output_path, config, None)
    }

    /// Start a video whose finished picture will be muxed with a 48 kHz WAV.
    /// The caller retains the WAV until finish.
    pub fn start_with_audio(
        output_path: impl AsRef<Path>,
        config: VideoPipeConfig,
        audio: Option<&Path>,
    ) -> Result<Self, OutputError> {
        let final_path = output_path.as_ref().to_path_buf();
        config.validate(&final_path)?;

        let tmp_path = temp_path_for(&final_path)?;
        let parent = tmp_path.parent().unwrap_or_else(|| Path::new("."));
        if !parent.as_os_str().is_empty() && !parent.exists() {
            fs::create_dir_all(parent)
                .map_err(|e| OutputError::from_io(e, parent, "create video output directory"))?;
        }

        let (encoder_name, hardware_accelerated) = select_pipe_encoder(&config);
        let rate = config.frame_rate_arg();
        let matrix = &config.color_tags.colorspace;
        let range_arg = match config.color_tags.color_range.as_str() {
            "pc" | "full" | "jpeg" => "full",
            _ => "tv",
        };
        let vf = format!(
            "scale=out_color_matrix={matrix}:out_range={range_arg}:flags=fast_bilinear,setparams=colorspace={matrix}:color_primaries={}:color_trc={}:range={range_arg}",
            config.color_tags.color_primaries, config.color_tags.color_trc
        );

        let mut cmd = Command::new(&config.ffmpeg_bin);
        cmd.args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            config.input_format.ffmpeg_pix_fmt(),
            "-s:v",
            &format!("{}x{}", config.width, config.height),
            "-r",
            &rate,
            "-i",
            "pipe:0",
            "-vf",
            &vf,
            "-c:v",
            encoder_name,
        ]);

        if hardware_accelerated {
            cmd.args([
                "-preset",
                "p2",
                "-rc",
                "vbr",
                "-cq",
                &config.cq.to_string(),
                "-b:v",
                "0",
                "-pix_fmt",
                &config.pixel_format,
            ]);
        } else if config.codec == VideoCodec::ProRes422Hq {
            cmd.args(["-profile:v", "3", "-pix_fmt", "yuv422p10le"]);
        } else {
            cmd.args([
                "-crf",
                &config.cq.to_string(),
                "-preset",
                "fast",
                "-pix_fmt",
                &config.pixel_format,
            ]);
        }

        cmd.args([
            "-colorspace",
            &config.color_tags.colorspace,
            "-color_primaries",
            &config.color_tags.color_primaries,
            "-color_trc",
            &config.color_tags.color_trc,
            "-color_range",
            &config.color_tags.color_range,
            "-an",
        ]);
        if final_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("mp4") || ext.eq_ignore_ascii_case("mov"))
        {
            cmd.args(["-movflags", "+faststart"]);
        }
        cmd.arg(&tmp_path);
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        let mut child = cmd
            .spawn()
            .map_err(|e| map_spawn_error(e, &config.ffmpeg_bin, &final_path))?;
        let mut stdin = child.stdin.take().ok_or_else(|| {
            let _ = child.kill();
            let _ = child.wait();
            let _ = fs::remove_file(&tmp_path);
            OutputError::new(
                OutputErrorCode::OutputFfmpegFailed,
                "ffmpeg stdin pipe was not opened",
                "Retry encoding or check process limits.",
                Some(final_path.clone()),
            )
        })?;

        let frame_bytes = config.frame_bytes();
        let depth = config.queue_depth.max(2);
        let (tx, rx) = bounded::<Vec<u8>>(depth);
        let (recycle_tx, recycle_rx) = bounded::<Vec<u8>>(depth + 2);
        for _ in 0..depth + 2 {
            let _ = recycle_tx.try_send(Vec::with_capacity(frame_bytes));
        }

        let abort = Arc::new(AtomicBool::new(false));
        let worker_abort = abort.clone();
        let worker_final = final_path.clone();
        let worker_tmp = tmp_path.clone();
        let worker = std::thread::Builder::new()
            .name("rendom-video-pipe".to_string())
            .spawn(move || {
                let mut write_ms = 0.0_f64;
                let mut written = 0usize;
                let mut write_err: Option<OutputError> = None;

                while let Ok(buf) = rx.recv() {
                    if worker_abort.load(Ordering::Acquire) {
                        break;
                    }
                    let t0 = Instant::now();
                    if let Err(e) = stdin.write_all(&buf) {
                        write_err = Some(OutputError::new(
                            OutputErrorCode::OutputFfmpegFailed,
                            format!("failed to pipe frame {written} to ffmpeg: {e}"),
                            "Inspect ffmpeg stderr and verify codec/size/color settings.",
                            Some(worker_final.clone()),
                        ));
                        break;
                    }
                    write_ms += t0.elapsed().as_secs_f64() * 1e3;
                    written += 1;
                    let _ = recycle_tx.try_send(buf);
                }

                let t_drain = Instant::now();
                drop(stdin);
                if worker_abort.load(Ordering::Acquire) {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = fs::remove_file(&worker_tmp);
                    return Ok(PipeWorkerResult {
                        write_ms,
                        drain_ms: t_drain.elapsed().as_secs_f64() * 1e3,
                    });
                }

                let output = child.wait_with_output().map_err(|e| {
                    let _ = fs::remove_file(&worker_tmp);
                    OutputError::from_io(e, &worker_final, "wait for ffmpeg process")
                })?;
                let drain_ms = t_drain.elapsed().as_secs_f64() * 1e3;

                if !output.status.success() {
                    let _ = fs::remove_file(&worker_tmp);
                    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
                    return Err(OutputError::new(
                        OutputErrorCode::OutputFfmpegFailed,
                        format!(
                            "ffmpeg exited with status {} while encoding '{}': {stderr}",
                            output.status,
                            worker_final.display()
                        ),
                        "Check ffmpeg installation, codec parameters, and disk space, then retry.",
                        Some(worker_final),
                    ));
                }

                if let Some(err) = write_err {
                    let _ = fs::remove_file(&worker_tmp);
                    return Err(err);
                }

                Ok(PipeWorkerResult { write_ms, drain_ms })
            })
            .map_err(|e| {
                let _ = fs::remove_file(&tmp_path);
                OutputError::from_io(e, &final_path, "spawn video pipe thread")
            })?;

        Ok(Self {
            config,
            final_path,
            tmp_path,
            audio: audio.map(Path::to_owned),
            encoder_name: encoder_name.to_string(),
            hardware_accelerated,
            frame_bytes,
            frames_pushed: 0,
            tx: Some(tx),
            recycle_rx,
            abort,
            worker: Some(worker),
        })
    }

    /// Name of the active `ffmpeg` video encoder (`h264_nvenc`, `libx264`, etc.).
    pub fn encoder_name(&self) -> &str {
        &self.encoder_name
    }

    /// `true` when hardware NVENC acceleration is active.
    pub fn hardware_accelerated(&self) -> bool {
        self.hardware_accelerated
    }

    /// Exact raw byte length expected per frame.
    pub fn frame_bytes(&self) -> usize {
        self.frame_bytes
    }

    /// Returns a recycled byte buffer sized for one frame (avoids per-frame heap allocation).
    pub fn take_buffer(&self) -> Vec<u8> {
        match self.recycle_rx.try_recv() {
            Ok(mut buf) => {
                buf.clear();
                buf
            }
            Err(_) => Vec::with_capacity(self.frame_bytes),
        }
    }

    /// Enqueues an owned raw frame buffer (exact length `frame_bytes()`) to the background `ffmpeg` thread.
    pub fn push_raw_owned(&mut self, buf: Vec<u8>) -> Result<(), OutputError> {
        if buf.len() != self.frame_bytes {
            return Err(OutputError::new(
                OutputErrorCode::OutputInvalidImage,
                format!(
                    "video pipe frame {} has {} bytes, expected {} ({}x{} {:?})",
                    self.frames_pushed,
                    buf.len(),
                    self.frame_bytes,
                    self.config.width,
                    self.config.height,
                    self.config.input_format
                ),
                "Pass raw frame bytes matching VideoPipeConfig width, height, and input_format.",
                Some(self.final_path.clone()),
            ));
        }
        let tx = self.tx.as_ref().ok_or_else(|| {
            OutputError::new(
                OutputErrorCode::OutputWriterClosed,
                "cannot push frame after VideoPipe was closed",
                "Create a new VideoPipe before writing more frames.",
                Some(self.final_path.clone()),
            )
        })?;
        if tx.send(buf).is_err() {
            // Worker exited early (e.g. ffmpeg failed); join it to surface the exact ffmpeg error.
            self.tx.take();
            if let Some(handle) = self.worker.take()
                && let Ok(Err(err)) = handle.join()
            {
                return Err(err);
            }
            return Err(OutputError::new(
                OutputErrorCode::OutputFfmpegFailed,
                format!(
                    "ffmpeg closed stdin early at frame {}",
                    self.frames_pushed
                ),
                "Inspect ffmpeg stderr and codec configuration.",
                Some(self.final_path.clone()),
            ));
        }
        self.frames_pushed += 1;
        Ok(())
    }

    /// Copies raw frame bytes into a recycled buffer and enqueues them for `ffmpeg`.
    pub fn push_raw(&mut self, bytes: &[u8]) -> Result<(), OutputError> {
        if bytes.len() != self.frame_bytes {
            return Err(OutputError::new(
                OutputErrorCode::OutputInvalidImage,
                format!(
                    "video pipe frame {} has {} bytes, expected {}",
                    self.frames_pushed,
                    bytes.len(),
                    self.frame_bytes
                ),
                "Pass raw frame bytes matching VideoPipeConfig width, height, and input_format.",
                Some(self.final_path.clone()),
            ));
        }
        let mut buf = self.take_buffer();
        buf.extend_from_slice(bytes);
        self.push_raw_owned(buf)
    }

    /// Closes the pipe, waits for `ffmpeg` to flush, and atomically commits the finished video file.
    pub fn finish(mut self) -> Result<VideoPipeSummary, OutputError> {
        if self.frames_pushed == 0 {
            self.abort_cleanup();
            return Err(OutputError::new(
                OutputErrorCode::OutputInvalidImage,
                "cannot finish video with zero frames written",
                "Call VideoPipe::push_raw at least once before finish().",
                Some(self.final_path.clone()),
            ));
        }
        if let Some(expected) = self.config.expected_frames
            && self.frames_pushed != expected
        {
            let got = self.frames_pushed;
            self.abort_cleanup();
            return Err(OutputError::new(
                OutputErrorCode::OutputInvalidImage,
                format!(
                    "video '{}' expected {} frames, but received {} (missing frame {})",
                    self.final_path.display(),
                    expected,
                    got,
                    got
                ),
                "Supply every expected frame before calling VideoPipe::finish().",
                Some(self.final_path.clone()),
            ));
        }

        drop(self.tx.take());
        let handle = self.worker.take().ok_or_else(|| {
            OutputError::new(
                OutputErrorCode::OutputWriterClosed,
                "VideoPipe worker already finished",
                "Call VideoPipe::finish() only once.",
                Some(self.final_path.clone()),
            )
        })?;
        let stats = handle.join().map_err(|_| {
            let _ = fs::remove_file(&self.tmp_path);
            OutputError::new(
                OutputErrorCode::OutputFfmpegFailed,
                "video pipe background thread panicked",
                "Retry encoding.",
                Some(self.final_path.clone()),
            )
        })??;

        finish_video(&self.tmp_path, &self.final_path, &self.config.ffmpeg_bin, self.audio.as_deref())?;

        Ok(VideoPipeSummary {
            output_path: self.final_path.clone(),
            frames_written: self.frames_pushed,
            encoder_name: self.encoder_name.clone(),
            hardware_accelerated: self.hardware_accelerated,
            write_ms: stats.write_ms,
            drain_ms: stats.drain_ms,
        })
    }

    fn abort_cleanup(&mut self) {
        self.abort.store(true, Ordering::Release);
        drop(self.tx.take());
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        let _ = fs::remove_file(&self.tmp_path);
    }
}

impl Drop for VideoPipe {
    fn drop(&mut self) {
        if self.worker.is_some() {
            self.abort_cleanup();
        }
    }
}

/// Sequential raw `rgb24` frame reader backed by `ffmpeg` stdout.
///
/// Decodes exact source frame indices starting at `start_frame`, caching the last decoded frame so
/// frame-rate conversion (e.g. matching a 24 fps video against a 30 fps scene) can reuse or skip
/// frames cleanly in one pass.
pub struct VideoFrameReader {
    path: PathBuf,
    probe: VideoProbe,
    frame_bytes: usize,
    next_index: u64,
    cached_index: Option<u64>,
    cached_rgb: Vec<u8>,
    child: Option<Child>,
    stdout: Option<std::process::ChildStdout>,
}

impl VideoFrameReader {
    /// Opens `video_path` and starts decoding raw `rgb24` frames starting at `start_frame` for
    /// `count` frames (clamped to `probe.frame_count`).
    pub fn open(
        video_path: impl AsRef<Path>,
        start_frame: u64,
        count: Option<u64>,
        ffmpeg_bin: Option<&Path>,
    ) -> Result<Self, OutputError> {
        let path = video_path.as_ref().to_path_buf();
        let probe = probe_video(&path, None)?;
        if probe.frame_count == 0 {
            return Err(OutputError::new(
                OutputErrorCode::OutputInvalidImage,
                format!("video '{}' has 0 frames", path.display()),
                "Provide a non-empty video file.",
                Some(path),
            ));
        }
        let start = start_frame.min(probe.frame_count.saturating_sub(1));
        let remaining = probe.frame_count.saturating_sub(start);
        let decode_count = count.map_or(remaining, |c| c.min(remaining)).max(1);
        let frame_bytes = (probe.width as usize)
            .checked_mul(probe.height as usize)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| {
                OutputError::new(
                    OutputErrorCode::OutputInvalidImage,
                    format!("video dimensions {}x{} overflow buffer size", probe.width, probe.height),
                    "Use a smaller video resolution.",
                    Some(path.clone()),
                )
            })?;

        let bin = ffmpeg_bin.unwrap_or_else(|| Path::new("ffmpeg"));
        let mut cmd = Command::new(bin);
        cmd.args(["-hide_banner", "-loglevel", "error", "-i"]);
        cmd.arg(&path);
        if start > 0 {
            cmd.args([
                "-vf",
                &format!("select=gte(n\\,{start})"),
                "-vsync",
                "0",
            ]);
        }
        cmd.args([
            "-frames:v",
            &decode_count.to_string(),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]);
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd
            .spawn()
            .map_err(|e| map_spawn_error(e, bin, &path))?;
        let stdout = child.stdout.take();

        Ok(Self {
            path,
            probe,
            frame_bytes,
            next_index: start,
            cached_index: None,
            cached_rgb: vec![0u8; frame_bytes],
            child: Some(child),
            stdout,
        })
    }

    pub fn probe(&self) -> &VideoProbe {
        &self.probe
    }

    /// Reads the next sequential raw `rgb24` frame into `self.cached_rgb`.
    /// Returns `Ok(false)` at EOF.
    fn advance_one(&mut self) -> Result<bool, OutputError> {
        use std::io::Read;
        let Some(stdout) = self.stdout.as_mut() else {
            return Ok(false);
        };
        let mut filled = 0usize;
        while filled < self.frame_bytes {
            match stdout.read(&mut self.cached_rgb[filled..]) {
                Ok(0) => {
                    if filled == 0 {
                        return Ok(false);
                    }
                    return Err(OutputError::new(
                        OutputErrorCode::OutputDecodeFailed,
                        format!(
                            "truncated raw frame from '{}' at frame {} ({filled}/{} bytes)",
                            self.path.display(),
                            self.next_index,
                            self.frame_bytes
                        ),
                        "Verify the video file is intact with ffprobe.",
                        Some(self.path.clone()),
                    ));
                }
                Ok(n) => filled += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    return Err(OutputError::from_io(e, &self.path, "read decoded video frame"));
                }
            }
        }
        self.cached_index = Some(self.next_index);
        self.next_index += 1;
        Ok(true)
    }

    /// Returns the raw `rgb24` bytes for `target_index` (monotonically non-decreasing).
    /// Clamps to the last decoded frame if EOF is reached slightly early.
    pub fn frame_at(&mut self, target_index: u64) -> Result<&[u8], OutputError> {
        let clamped = target_index.min(self.probe.frame_count.saturating_sub(1));
        if self.cached_index == Some(clamped) {
            return Ok(&self.cached_rgb);
        }
        if let Some(cur) = self.cached_index
            && clamped < cur
        {
            return Err(OutputError::new(
                OutputErrorCode::OutputDecodeFailed,
                format!(
                    "cannot seek backwards in sequential VideoFrameReader ({clamped} < {cur})"
                ),
                "Request frames in non-decreasing order.",
                Some(self.path.clone()),
            ));
        }
        while self.cached_index.is_none_or(|cur| cur < clamped) {
            if !self.advance_one()? {
                if self.cached_index.is_some() {
                    break;
                }
                return Err(OutputError::new(
                    OutputErrorCode::OutputDecodeFailed,
                    format!(
                        "ffmpeg produced no frames when decoding '{}' at frame {clamped}",
                        self.path.display()
                    ),
                    "Check the video file with ffprobe.",
                    Some(self.path.clone()),
                ));
            }
        }
        Ok(&self.cached_rgb)
    }
}

impl Drop for VideoFrameReader {
    fn drop(&mut self) {
        drop(self.stdout.take());
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}
