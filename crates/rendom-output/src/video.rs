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
        }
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
    pub fn start(
        output_path: impl AsRef<Path>,
        config: VideoConfig,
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

        fs::rename(&self.tmp_path, &self.final_path).map_err(|e| {
            let _ = fs::remove_file(&self.tmp_path);
            OutputError::from_io(e, &self.final_path, "atomic rename of encoded video")
        })?;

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
pub fn encode_png_sequence_to_video(
    input_pattern: &Path,
    start_number: u32,
    output_path: &Path,
    config: VideoConfig,
) -> Result<VideoEncodeSummary, OutputError> {
    config.validate(output_path)?;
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

    fs::rename(&tmp_path, output_path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        OutputError::from_io(e, output_path, "atomic rename of encoded video")
    })?;

    let probed = probe_video(output_path, None)?;
    Ok(VideoEncodeSummary {
        output_path: output_path.to_path_buf(),
        frames_written: probed.frame_count as usize,
    })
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
