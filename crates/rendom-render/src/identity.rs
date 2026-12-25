//! How a finished frame is recognised, so that only missing and outdated ones are drawn.

use crate::pictures::Pictures;
use crate::quality::Quality;
use rendom_core::{Digest, FilmTime};
use rendom_scene::Scene;
use rendom_sim::Bake;

/// Version of the engine and of its source, for [`FrameInputs::engine`]: `0.1.0 5f1c0b7a9d3e2468`.
/// It follows from the source files alone, never from the bytes of a program, so two machines or
/// two builds of one source find each other's frames good.
pub const ENGINE: &str = concat!(env!("CARGO_PKG_VERSION"), " ", env!("RENDOM_SOURCE"));

/// Everything a finished frame depends on.
#[derive(Clone, Copy)]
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
    /// Every stored simulation, from [`rendom_sim::Baked::bakes`]. A frame before it begins does not use it.
    pub caches: &'a [Bake],
    /// The pictures the scene takes out of files, from [`Pictures::open`]. Of these only what a frame shows counts, and
    /// so only [`FrameInputs::identities`] reads them.
    pub pictures: &'a Pictures,
    /// The version of the engine's source: [`ENGINE`].
    pub engine: &'a str,
    /// The way ray structures are built and traced: `instances, rebuild, query`. Another way
    /// changes some pixels (`docs/measurements.md`, question 8).
    pub tracing: &'a str,
}

/// Everything the frames of a film have in common, read once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FilmIdentity(Digest);

impl FilmIdentity {
    /// The identity of one frame, the same as [`FrameInputs::identity`].
    pub fn frame(&self, number: u32) -> Digest {
        Digest::of_parts([
            ("frame", number.to_le_bytes().as_slice()),
            ("film", &self.0.0),
        ])
    }
}

impl FrameInputs<'_> {
    /// The coarse identity, with the whole scene and all strikes in it. `rendom-jobs` gets that of
    /// [`FrameInputs::identities`], in which only what a frame uses counts. For all frames of a film take
    /// [`FrameInputs::film`] once: reading a large scene takes much longer than all the rest.
    ///
    /// Driver and card are not in it: they may change pixels too, and are written beside the
    /// frame, but a new driver does not make a film outdated.
    pub fn identity(&self) -> Digest {
        self.film().frame(self.frame)
    }

    /// The part of the identity that all frames share. The number of the frame plays no part.
    pub fn film(&self) -> FilmIdentity {
        FilmIdentity(Digest::of_parts([
            ("scene", json(self.scene).as_slice()),
            ("rate", &json(&self.time.rate)),
            ("strikes", &json(&self.time.strikes)),
            ("shaders", &json(&self.shaders)),
            ("quality", &json(self.quality)),
            ("caches", format!("{:?}", self.caches).as_bytes()),
            ("engine", self.engine.as_bytes()),
            ("tracing", self.tracing.as_bytes()),
        ]))
    }
}

/// Plain data as JSON; its maps have a fixed order.
pub(crate) fn json(value: &impl serde::Serialize) -> Vec<u8> {
    serde_json::to_vec(value).expect("plain data can always be written")
}
