//! How well a frame is drawn (`docs/AGENT_WORKFLOW.md`, section 10). Everything else is the scene.
//!
//! This is the only file that knows the words clay, raw, draft, look and final.

use rendom_core::{Error, Failure, Name};
use rendom_scene::Scene;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Format and compression of the picture file. Compression never loses anything.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileFormat {
    /// 8 bit PNG, sRGB, packed quickly.
    Png8Fast,
    /// 16 bit PNG, sRGB, packed small.
    Png16Small,
    /// EXR with all layers, colour in half floats, linear.
    Exr,
}

/// How a picture comes about.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Way {
    /// With all light, air and materials of the film.
    #[default]
    Full,
    /// At once, while a scene is built: forms, flat colours and one light. It compiles and bakes nothing of the others.
    Clay,
    /// Clay with the colours of the film: its `bands`, and one key light with shadow.
    Raw,
    /// Hardware Vulkan 1.3 dynamic-rendering 4x MSAA rasterizer + 1-ray RT shadow/bounce stylized path.
    Fast,
}

impl Way {
    fn is_full(&self) -> bool {
        *self == Self::Full
    }
}

/// The six things that may differ between a draft and the final, and no others.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Quality {
    /// Width and height in pixels, in the shape of the scene's frame.
    pub size: [u32; 2],
    /// Samples for each pixel. Each one has its own moment in the shutter and its own place on
    /// the lens, and sample 5 is the same one at any count.
    pub samples: u32,
    /// Passes drawn at half size and brought up again, by name.
    pub half_size: BTreeSet<Name>,
    /// Taking noise out of the finished sum of samples, by the one method the look crate offers.
    pub denoise: bool,
    /// How the file is written.
    pub file: FileFormat,
    /// Who draws it.
    #[serde(default, skip_serializing_if = "Way::is_full")]
    pub way: Way,
}

impl Quality {
    /// The name to take when nobody gives one.
    pub const DEFAULT: &str = "draft";
    /// The quickest: shapes without looks and light.
    pub const CLAY: &str = "clay";
    /// The one a finished film is drawn with.
    pub const FILM: &str = "final";
    /// Hardware 4x MSAA rasterizer + 1-ray RT shadow/bounce fast stylized path (full resolution).
    pub const FAST: &str = "fast";
    /// Hardware 4x MSAA rasterizer + 1-ray RT shadow/bounce fast stylized path (half resolution).
    pub const FAST_HALF: &str = "fast_half";

    /// All names, from the quickest to the best.
    pub const NAMES: [&str; 5] = ["clay", "raw", "draft", "look", "final"];

    /// The named settings of the command line: `clay`, `raw`, `draft`, `look`, `final`, plus `fast` and `fast_half`.
    pub fn named(name: &str) -> Result<Self, Error> {
        let (size, samples, file) = match name {
            "clay" | "raw" => ([540, 960], 4, FileFormat::Png8Fast),
            "draft" => ([540, 960], 32, FileFormat::Png8Fast),
            "look" => ([1080, 1920], 64, FileFormat::Png16Small),
            "final" => ([1080, 1920], 32, FileFormat::Png16Small),
            "fast" => ([1080, 1920], 4, FileFormat::Png8Fast),
            "fast_half" => ([540, 960], 4, FileFormat::Png8Fast),
            _ => {
                return Err(Error::new(
                    Failure::Usage,
                    "quality.unknown",
                    format!("no quality \"{name}\""),
                    format!("use {}, fast, fast_half", Self::NAMES.join(", ")),
                ));
            }
        };
        Ok(Self {
            size,
            samples,
            half_size: BTreeSet::new(),
            denoise: false,
            file,
            way: match name {
                "clay" => Way::Clay,
                "raw" => Way::Raw,
                "fast" | "fast_half" => Way::Fast,
                _ => Way::Full,
            },
        })
    }

    /// Adapts a named preset's pixel dimensions to a scene's `frame` (`[width, height]` ratio or
    /// explicit resolution): preserves the preset's long edge (`960` for half-resolution presets,
    /// `1920` for full) for aspect-only ratios and `<= 1920` frames (`[9, 16]`, `[16, 9]`,
    /// `[1080, 1920]`, `[1920, 1080]`), and honours explicit higher pixel resolutions such as
    /// `[3840, 2160]` (`3840x2160` for full-res presets, `1920x1080` for half-res presets).
    pub fn for_frame(mut self, frame: [u32; 2]) -> Self {
        let [fw, fh] = frame;
        if fw == 0 || fh == 0 {
            return self;
        }
        let preset_long = u64::from(self.size[0].max(self.size[1]));
        let frame_long = u64::from(fw.max(fh));
        let target_long = if frame_long > 1920 {
            if preset_long >= 1920 {
                frame_long
            } else {
                (frame_long * preset_long + 960) / 1920
            }
        } else {
            preset_long
        };
        if u64::from(self.size[0]) * u64::from(fh) == u64::from(self.size[1]) * u64::from(fw)
            && preset_long == target_long
        {
            return self;
        }
        let (mut a, mut b) = (u64::from(fw), u64::from(fh));
        while b != 0 {
            let t = a % b;
            a = b;
            b = t;
        }
        let (rw, rh) = (u64::from(fw) / a, u64::from(fh) / a);
        let r_long = rw.max(rh);
        let k = ((target_long + r_long / 2) / r_long).max(1);
        self.size = [(rw * k) as u32, (rh * k) as u32];
        self
    }

    /// Everything that does not fit the scene.
    pub fn check(&self, scene: &Scene) -> Vec<Error> {
        let mut errors = Vec::new();
        let [width, height] = self.size.map(u64::from);
        let [across, down] = scene.frame.map(u64::from);
        if width == 0 || height == 0 || width * down != height * across {
            errors.push(Error::new(
                Failure::Refused,
                "quality.wrong_shape",
                format!("{width}x{height} has not the shape {across}:{down} of the scene"),
                format!(
                    "use {}x{} or a multiple of the same shape",
                    scene.frame[0], scene.frame[1]
                ),
            ));
        }
        if self.samples == 0 {
            errors.push(Error::new(
                Failure::Refused,
                "quality.no_samples",
                "0 samples give no picture",
                "use 1 or more",
            ));
        }
        errors
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn for_frame_adapts_portrait_and_wide_presets() {
        assert_eq!(Quality::named("final").unwrap().for_frame([1080, 1920]).size, [1080, 1920]);
        assert_eq!(Quality::named("draft").unwrap().for_frame([1080, 1920]).size, [540, 960]);
        assert_eq!(Quality::named("final").unwrap().for_frame([1920, 1080]).size, [1920, 1080]);
        assert_eq!(Quality::named("look").unwrap().for_frame([1920, 1080]).size, [1920, 1080]);
        assert_eq!(Quality::named("draft").unwrap().for_frame([1920, 1080]).size, [960, 540]);
        assert_eq!(Quality::named("clay").unwrap().for_frame([1920, 1080]).size, [960, 540]);
        // Aspect-only ratios keep 1920 / 960 long edges.
        assert_eq!(Quality::named("fast").unwrap().for_frame([9, 16]).size, [1080, 1920]);
        assert_eq!(Quality::named("fast").unwrap().for_frame([16, 9]).size, [1920, 1080]);
        assert_eq!(Quality::named("fast_half").unwrap().for_frame([16, 9]).size, [960, 540]);
        // Explicit 4K pixel frames honour native 4K for full-res presets and 1080p for half-res presets.
        assert_eq!(Quality::named("fast").unwrap().for_frame([3840, 2160]).size, [3840, 2160]);
        assert_eq!(Quality::named("final").unwrap().for_frame([3840, 2160]).size, [3840, 2160]);
        assert_eq!(Quality::named("look").unwrap().for_frame([3840, 2160]).size, [3840, 2160]);
        assert_eq!(Quality::named("fast_half").unwrap().for_frame([3840, 2160]).size, [1920, 1080]);
        assert_eq!(Quality::named("draft").unwrap().for_frame([3840, 2160]).size, [1920, 1080]);
        assert_eq!(Quality::named("fast").unwrap().for_frame([2160, 3840]).size, [2160, 3840]);
        assert_eq!(Quality::named("fast_half").unwrap().for_frame([2160, 3840]).size, [1080, 1920]);
    }
}
