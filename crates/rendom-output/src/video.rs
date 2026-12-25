use crate::atomic::move_to_new_name;
use crate::{OutputError, OutputErrorCode, temp_path_for};
use rendom_image::{ColorSpace, Image, PixelBuffer, PixelFormat};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};

/// Video codec supported through `ffmpeg`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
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
                format!(
                    "video dimensions must be non-zero, got {}x{}",
                    self.width, self.height
                ),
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
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    frames_written: usize,
}

impl VideoEncoder {
    /// Spawns `ffmpeg` writing to a temporary file in the same directory as `output_path`.
    pub fn start(output_path: impl AsRef<Path>, config: VideoConfig) -> Result<Self, OutputError> {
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
                format!(
                    "failed to pipe frame {} to ffmpeg: {e}",
                    self.frames_written
                ),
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

        replace_finished_video(&self.tmp_path, &self.final_path)?;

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

    replace_finished_video(&tmp_path, output_path)?;

    Ok(VideoEncodeSummary {
        output_path: output_path.to_path_buf(),
        frames_written: probed.frame_count as usize,
    })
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
            format!(
                "{} The film at '{}' is not checked.",
                why.next_step,
                kept.display()
            )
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
        self.dir
            .join(format!("{}{}{}", self.prefix, num, self.suffix))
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
                    format!(
                        "frame index overflow starting at {start_number} with {expected} frames"
                    ),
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
    if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("exr"))
    {
        let meta =
            exr::meta::MetaData::read_from_file(path, false).map_err(|e| bad(e.to_string()))?;
        let size = meta
            .headers
            .first()
            .ok_or_else(|| bad("it has no layer".to_string()))?
            .layer_size;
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
        if !path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("png"))
        {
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
            format!(
                "failed to parse ffprobe JSON for '{}': {e}",
                video_path.display()
            ),
            "Run ffprobe directly to inspect its output format.",
            Some(video_path.to_path_buf()),
        )
    })?;

    let stream = parsed.streams.into_iter().next().ok_or_else(|| {
        OutputError::new(
            OutputErrorCode::OutputDecodeFailed,
            format!(
                "ffprobe reported no video stream in '{}'",
                video_path.display()
            ),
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
                format!(
                    "ffprobe could not determine frame count for '{}'",
                    video_path.display()
                ),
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
                format!(
                    "ffprobe could not determine frame rate for '{}'",
                    video_path.display()
                ),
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
            format!(
                "executable '{}' was not found on PATH: {err}",
                bin.display()
            ),
            "Install ffmpeg 7.1.1+ and ensure ffmpeg/ffprobe are on PATH, or set VideoConfig::ffmpeg_bin.",
            Some(target.to_path_buf()),
        )
    } else {
        OutputError::from_io(err, target, &format!("spawn '{}'", bin.display()))
    }
}
