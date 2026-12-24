//! `clip.json` sidecar metadata for Video Studio hand-off and `ffprobe` agreement checks
//! (`docs/AGENT_WORKFLOW.md`, section 9).

use crate::io::{map_output_error, write_json_atomic};
use rendom_core::{Error, Failure, FrameRate};
use rendom_output::probe_video;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Render quality level (`docs/AGENT_WORKFLOW.md`, section 10).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClipQuality {
    Draft,
    Look,
    Final,
}

/// Sidecar file `clip.json` written beside an exported video clip for Video Studio.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClipMetadata {
    pub schema: String,
    pub clip_file: String,
    pub scene_revision: u64,
    pub clock_revision: u64,
    pub quality: ClipQuality,
    pub first_frame: u32,
    pub frame_count: u32,
    pub frame_rate: FrameRate,
    pub size: [u32; 2],
}

impl ClipMetadata {
    /// Creates validated clip metadata.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        clip_file: impl Into<String>,
        scene_revision: u64,
        clock_revision: u64,
        quality: ClipQuality,
        first_frame: u32,
        frame_count: u32,
        frame_rate: FrameRate,
        size: [u32; 2],
    ) -> Result<Self, Error> {
        let meta = Self {
            schema: "rendom.clip/1".to_string(),
            clip_file: clip_file.into(),
            scene_revision,
            clock_revision,
            quality,
            first_frame,
            frame_count,
            frame_rate,
            size,
        };
        meta.validate()?;
        Ok(meta)
    }

    /// Validates that frame count, size and clip filename are non-empty / positive.
    pub fn validate(&self) -> Result<(), Error> {
        if self.clip_file.trim().is_empty() {
            return Err(Error::new(
                Failure::Refused,
                "clip.invalid",
                "clip_file must not be empty",
                "provide the filename of the exported video clip",
            ));
        }
        if self.frame_count == 0 {
            return Err(Error::new(
                Failure::Refused,
                "clip.invalid",
                "frame_count must be greater than zero",
                "export at least one frame before writing clip.json",
            ));
        }
        if self.size[0] == 0 || self.size[1] == 0 {
            return Err(Error::new(
                Failure::Refused,
                "clip.invalid",
                format!(
                    "clip size must be non-zero, got {}x{}",
                    self.size[0], self.size[1]
                ),
                "provide positive width and height in pixels",
            ));
        }
        Ok(())
    }

    /// Clip duration in seconds (`frame_count / frame_rate`).
    pub fn duration_seconds(&self) -> f64 {
        let (num, den) = self.frame_rate.parts();
        self.frame_count as f64 * den as f64 / num as f64
    }

    /// Returns the path of `clip.json` beside `clip_path`.
    pub fn sidecar_path(clip_path: &Path) -> PathBuf {
        match clip_path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.join("clip.json"),
            _ => PathBuf::from("clip.json"),
        }
    }

    /// Writes `clip.json` atomically beside `clip_path` and returns the written path.
    pub fn write_beside(&self, clip_path: &Path) -> Result<PathBuf, Error> {
        self.validate()?;
        let sidecar = Self::sidecar_path(clip_path);
        write_json_atomic(self, &sidecar)?;
        Ok(sidecar)
    }

    /// Writes this metadata to an explicit JSON file path atomically.
    pub fn write_to_path(&self, path: &Path) -> Result<(), Error> {
        self.validate()?;
        write_json_atomic(self, path)
    }

    /// Reads and validates a `clip.json` file from disk.
    pub fn read_from_path(path: &Path) -> Result<Self, Error> {
        let text = std::fs::read_to_string(path).map_err(|e| {
            Error::new(
                Failure::NotFound,
                "clip.io",
                format!("cannot read {}: {e}", path.display()),
                "check that clip.json exists at that path",
            )
        })?;
        let meta: Self = serde_json::from_str(&text).map_err(|e| {
            Error::new(
                Failure::Refused,
                "clip.invalid",
                format!("cannot parse {}: {e}", path.display()),
                "regenerate clip.json with rendom export clip",
            )
        })?;
        meta.validate()?;
        Ok(meta)
    }

    /// Probes `clip_path` via `rendom-output::probe_video` (`ffprobe`) and verifies exact
    /// agreement on frame count, frame rate and pixel dimensions.
    pub fn verify_against_clip(&self, clip_path: &Path) -> Result<ProbedClipInfo, Error> {
        self.validate()?;
        let probed = probe_clip(clip_path)?;
        if probed.frame_count != self.frame_count {
            return Err(Error::new(
                Failure::Refused,
                "clip.mismatch",
                format!(
                    "clip.json declares {} frames, but ffprobe counted {} in {}",
                    self.frame_count,
                    probed.frame_count,
                    clip_path.display()
                ),
                "re-export the clip and regenerate clip.json together",
            ));
        }
        if !rates_equal(probed.frame_rate, self.frame_rate) {
            let (a_n, a_d) = self.frame_rate.parts();
            let (b_n, b_d) = probed.frame_rate.parts();
            return Err(Error::new(
                Failure::Refused,
                "clip.mismatch",
                format!(
                    "clip.json declares frame rate {a_n}/{a_d}, but ffprobe reports {b_n}/{b_d} for {}",
                    clip_path.display()
                ),
                "export the clip at a constant frame rate matching clock.json",
            ));
        }
        if probed.size != self.size {
            return Err(Error::new(
                Failure::Refused,
                "clip.mismatch",
                format!(
                    "clip.json declares size {}x{}, but ffprobe reports {}x{} for {}",
                    self.size[0],
                    self.size[1],
                    probed.size[0],
                    probed.size[1],
                    clip_path.display()
                ),
                "re-export the clip and regenerate clip.json together",
            ));
        }
        Ok(probed)
    }
}

/// Video stream properties measured by `ffprobe` (through `rendom-output::probe_video`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProbedClipInfo {
    pub frame_count: u32,
    pub frame_rate: FrameRate,
    pub size: [u32; 2],
}

/// Runs `rendom_output::probe_video` (`ffprobe`) on `clip_path` and returns frame count, reduced
/// rational frame rate and pixel dimensions.
pub fn probe_clip(clip_path: &Path) -> Result<ProbedClipInfo, Error> {
    if !clip_path.exists() {
        return Err(Error::new(
            Failure::NotFound,
            "clip.not_found",
            format!("clip does not exist: {}", clip_path.display()),
            "export the clip before probing it",
        ));
    }
    let probed = probe_video(clip_path, None).map_err(map_output_error)?;
    let frame_count = u32::try_from(probed.frame_count).map_err(|_| {
        Error::new(
            Failure::Engine,
            "clip.probe_failed",
            format!("frame count {} exceeds u32::MAX", probed.frame_count),
            "split the clip into shorter segments",
        )
    })?;
    let (num, den) = probed.frame_rate;
    let g = gcd(num, den);
    let (rn, rd) = match (num.checked_div(g), den.checked_div(g)) {
        (Some(rn), Some(rd)) => (rn, rd),
        _ => (num, den),
    };
    let frame_rate = FrameRate::new(rn, rd)?;

    Ok(ProbedClipInfo {
        frame_count,
        frame_rate,
        size: [probed.width, probed.height],
    })
}

fn rates_equal(a: FrameRate, b: FrameRate) -> bool {
    let (an, ad) = a.parts();
    let (bn, bd) = b.parts();
    (an as u64) * (bd as u64) == (bn as u64) * (ad as u64)
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}
