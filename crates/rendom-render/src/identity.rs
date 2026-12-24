//! How a finished frame is recognised, so that only missing and outdated ones are drawn.

use crate::quality::Quality;
use rendom_core::{Digest, FilmTime};
use rendom_scene::Scene;

/// Everything a finished frame depends on.
#[derive(Debug, Clone, Copy)]
pub struct FrameInputs<'a> {
    /// Number of the frame.
    pub frame: u32,
    /// The whole scene.
    pub scene: &'a Scene,
    /// Frame rate and strikes. The length of the film does not count.
    pub time: &'a FilmTime,
    /// Content of every Slang file that was compiled, of the film and of the engine, sorted by
    /// path. From `rendom_shader`.
    pub shaders: &'a [(String, Digest)],
    /// How well it is drawn.
    pub quality: &'a Quality,
    /// Identity of every baked cache that is read, in the order of the scene.
    pub caches: &'a [Digest],
    /// Version and commit of the engine.
    pub engine: &'a str,
    /// The way ray structures are built and traced: `instances, rebuild, query`. Another way
    /// changes some pixels (`docs/measurements.md`, question 8).
    pub tracing: &'a str,
}

impl FrameInputs<'_> {
    /// The identity. `rendom-jobs` gets its 32 bytes.
    ///
    /// Driver and card are not in it: they may change pixels too, and are written beside the
    /// frame, but a new driver does not make a film outdated.
    pub fn identity(&self) -> Digest {
        Digest::of_parts([
            ("frame", self.frame.to_le_bytes().as_slice()),
            ("scene", &json(self.scene)),
            ("rate", &json(&self.time.rate)),
            ("strikes", &json(&self.time.strikes)),
            ("shaders", &json(&self.shaders)),
            ("quality", &json(self.quality)),
            ("caches", &json(&self.caches)),
            ("engine", self.engine.as_bytes()),
            ("tracing", self.tracing.as_bytes()),
        ])
    }
}

/// Plain data as JSON; its maps have a fixed order.
fn json(value: &impl serde::Serialize) -> Vec<u8> {
    serde_json::to_vec(value).expect("plain data can always be written")
}
