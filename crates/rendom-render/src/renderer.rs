//! Chooses who draws: the whole way with light and air, or clay, which shows a scene at once.

use crate::cache::{Cache, CacheStats};
use crate::clay::{self, Clay};
use crate::fast::{self, Fast, FastLodStats, light_grid::ZoneStatus};
use crate::frame::{Drawn, Full, FullStarted};
use crate::pack_out::PictureOut;
use crate::parts::{Film, Parts, World};
use crate::pictures::Pictures;
use crate::quality::{Quality, Way};
use crate::View;
use crate::shaders::{Cost, Shaders};
use rendom_core::{Digest, Error};
use rendom_gpu::{Device, Kernel};
use rendom_graph::Runner;
use rendom_sim::Bake;
use std::sync::Arc;
use std::time::Duration;

/// Draws the frames of one film in one quality.
pub struct Renderer<'a>(Own<'a>);

enum Own<'a> {
    Full(Box<Full<'a>>),
    Clay(Box<Clay<'a>>),
    Fast(Box<Fast<'a>>),
}

/// What stays of a renderer: the kernels of its film, and what its passes have cost.
pub struct Experience {
    costs: rendom_graph::Experience,
    _kernels: Vec<Kernel>,
}

/// A frame the card is working on.
pub struct Started(OwnStarted);

enum OwnStarted {
    Full(Box<FullStarted>),
    Clay(Box<clay::Started>),
    Fast(Box<fast::Started>),
}

impl<'a> Renderer<'a> {
    /// Compiles the shaders this quality needs, and no others, and uploads the pieces.
    pub fn new(gpu: &Device, film: Film<'a>, quality: &'a Quality) -> Result<Self, Error> {
        match crate::plan::select(gpu, quality.way)? {
            Way::Full => Ok(Self(Own::Full(Box::new(Full::with(gpu, film, quality, Parts::simple)?)))),
            Way::Clay | Way::Raw => Ok(Self(Own::Clay(Box::new(Clay::new(gpu, film, quality)?)))),
            Way::Fast => Ok(Self(Own::Fast(Box::new(Fast::new(gpu, film, quality)?)))),
        }
    }

    /// As [`Renderer::new`], reusing resident GPU meshes, static BLASes, compiled shaders,
    /// decoded pictures, and runner buffers from `cache` across scene edits.
    pub fn new_with_cache(
        gpu: &Device,
        film: Film<'a>,
        quality: &'a Quality,
        cache: &mut Cache,
    ) -> Result<Self, Error> {
        match crate::plan::select(gpu, quality.way)? {
            Way::Full => Ok(Self(Own::Full(Box::new(Full::with_cache(
                gpu,
                film,
                quality,
                Some(cache),
                Parts::simple_with_cache,
            )?)))),
            Way::Clay | Way::Raw => Ok(Self(Own::Clay(Box::new(Clay::new_with_cache(
                gpu,
                film,
                quality,
                Some(cache),
            )?)))),
            Way::Fast => Ok(Self(Own::Fast(Box::new(Fast::new_with_cache(
                gpu,
                film,
                quality,
                Some(cache),
            )?)))),
        }
    }

    /// Changes the view used by subsequent frames on this open scene.
    ///
    /// Previously started frames finish with the view they began with.
    pub fn set_view(&mut self, view: View) -> Result<(), Error> {
        match &mut self.0 {
            Own::Fast(own) => own.set_view(view),
            Own::Full(own) => own.set_view(view),
            _ if view == View::Film => Ok(()),
            _ => Err(view.unavailable()),
        }
    }

    /// Captures exact unlit surface albedo (`shown.surface.colour`, linear in `frame` colour layer)
    /// without altering the public [`View`] set.
    pub fn set_albedo_view(&mut self, on: bool) -> Result<(), Error> {
        match &mut self.0 {
            Own::Fast(own) => own.set_albedo_view(on),
            Own::Full(own) => own.set_albedo_view(on),
            _ if !on => Ok(()),
            _ => Err(View::Normals.unavailable()),
        }
    }

    /// Bakes all authored [`rendom_scene::LightZone`] caches (or one named zone) on the GPU for `Way::Fast`
    /// and persists them atomically as `.rlight` files beside the scene.
    pub fn bake_light_zones(
        &mut self,
        frame: u32,
        zone_filter: Option<&str>,
    ) -> Result<Vec<ZoneStatus>, Error> {
        match &mut self.0 {
            Own::Fast(own) => own.bake_light_zones(frame, zone_filter),
            _ => Ok(Vec::new()),
        }
    }

    /// Returns reusable runner buffers back to `cache` after finishing frames.
    pub fn recycle(&mut self, gpu: &Device, cache: &mut Cache) {
        match &mut self.0 {
            Own::Full(own) => own.recycle(gpu, cache),
            Own::Clay(own) => own.recycle(gpu, cache),
            Own::Fast(own) => own.recycle(gpu, cache),
        }
    }

    /// Drops cached CPU meshes and GPU geometry/skins not referenced by this renderer,
    /// freeing memory held for meshes replaced or removed across live reloads while keeping
    /// all meshes still used by this renderer resident.
    pub fn retain_in_cache(&self, cache: &mut Cache) {
        match &self.0 {
            Own::Full(own) => own.retain_in_cache(cache),
            Own::Clay(own) => own.retain_in_cache(cache),
            Own::Fast(own) => own.retain_in_cache(cache),
        }
    }

    /// Resident cache hit/miss counts for this renderer (including picture cache counts after frames run).
    pub fn cache_stats(&self) -> CacheStats {
        match &self.0 {
            Own::Full(own) => own.cache_stats(),
            Own::Clay(own) => own.cache_stats(),
            Own::Fast(own) => own.cache_stats(),
        }
    }

    /// The whole way with other parts.
    pub fn with(
        gpu: &Device,
        film: Film<'a>,
        quality: &'a Quality,
        parts: impl FnOnce(&mut Shaders, &World, Film<'a>) -> Result<Parts<'a>, Error>,
    ) -> Result<Self, Error> {
        crate::plan::select(gpu, Way::Full)?;
        Ok(Self(Own::Full(Box::new(Full::with(gpu, film, quality, parts)?))))
    }

    fn learned(&mut self) -> (&mut Runner, &[Kernel]) {
        match &mut self.0 {
            Own::Full(own) => own.learned(),
            Own::Clay(own) => own.learned(),
            Own::Fast(own) => own.learned(),
        }
    }

    /// For the renderer that comes after this one.
    pub fn experience(&mut self) -> Experience {
        let (runner, kernels) = self.learned();
        Experience { costs: runner.experience(), _kernels: kernels.to_vec() }
    }

    /// Keeps interactive frame submits short so viewport work can use the card between them.
    pub fn set_live_pace(&mut self) {
        let runner = self.learned().0;
        runner.set_pace(rendom_graph::Pace { target_ms: 4.0, depth: 1, share: 1.0, frames: 1 });
    }

    /// Takes over what the renderer before this one has learned. No picture changes by it, only the time. Whoever holds the
    /// experience until then spares the new renderer the making of all shaders that have stayed the same.
    pub fn know(&mut self, experience: Experience) {
        self.learned().0.know(experience.costs);
    }

    /// Path and content of every shader file in use, for [`crate::FrameInputs::shaders`].
    pub fn shaders(&self) -> &[(String, Digest)] {
        match &self.0 {
            Own::Full(own) => own.shaders(),
            Own::Clay(own) => own.shaders(),
            Own::Fast(own) => own.shaders(),
        }
    }

    /// What each shader has cost at the start, and how long all of them took together, side by side.
    pub fn costs(&self) -> (&[Cost], Duration) {
        match &self.0 {
            Own::Full(own) => own.costs(),
            Own::Clay(own) => own.costs(),
            Own::Fast(own) => own.costs(),
        }
    }

    /// Shader warnings the author should see (such as an unset `static` array).
    pub fn warnings(&self) -> &[rendom_shader::Diagnostic] {
        match &self.0 {
            Own::Full(own) => own.warnings(),
            Own::Clay(own) => own.warnings(),
            Own::Fast(own) => own.warnings(),
        }
    }

    /// The stored simulations in use, for [`crate::FrameInputs::caches`].
    pub fn caches(&self) -> &[Bake] {
        match &self.0 {
            Own::Full(own) => own.caches(),
            Own::Clay(own) => own.caches(),
            Own::Fast(own) => own.caches(),
        }
    }

    /// What the picture shows otherwise than the scene wants it, one line each: only clay does that, all others refuse.
    pub fn notes(&self) -> &[String] {
        match &self.0 {
            Own::Full(_) | Own::Fast(_) => &[],
            Own::Clay(own) => own.notes(),
        }
    }

    /// The pictures of the film, for [`crate::FrameInputs::pictures`].
    pub fn pictures(&self) -> Arc<Pictures> {
        match &self.0 {
            Own::Full(own) => own.pictures(),
            Own::Clay(own) => own.pictures(),
            Own::Fast(own) => own.pictures(),
        }
    }

    /// Keeps the light of resting things for at most so many samples: 0 turns the memory off, `u32::MAX` keeps what
    /// the card has room for, as from the beginning. No picture changes by it, only the time. Clay has no light to keep.
    pub fn remember(&mut self, samples: u32) {
        if let Own::Full(own) = &mut self.0 {
            own.remember(samples);
        }
    }

    /// Reuses state, movement and ray structure across samples when the shutter is closed (`true` by default).
    /// Turning it off restores per-sample evaluation for comparison; no pixel changes by it.
    pub fn share_closed_shutter(&mut self, on: bool) {
        if let Own::Full(own) = &mut self.0 {
            own.share_closed_shutter(on);
        }
    }

    /// Reads back only the finished sRGB picture when `true`, skipping linear/ids/depth readbacks.
    /// Intended for window playback where only `Drawn::picture` is shown.
    pub fn set_picture_only(&mut self, on: bool) {
        match &mut self.0 {
            Own::Full(own) => own.set_picture_only(on),
            Own::Clay(own) => own.set_picture_only(on),
            Own::Fast(own) => own.set_picture_only(on),
        }
    }

    /// Configures GPU-side 8-bit packing (`Rgba8` readback for `--video` or zero-readback `GpuImage` for swapchain `play`).
    pub fn set_picture_out(&mut self, mode: PictureOut) -> Result<(), Error> {
        match &mut self.0 {
            Own::Full(own) => own.set_picture_out(mode),
            Own::Clay(own) => own.set_picture_out(mode),
            Own::Fast(own) => own.set_picture_out(mode),
        }
    }

    /// Enables or disables Cluster-LOD meshlet rasterization on `Way::Fast` (for A/B pixel parity
    /// and timing comparisons; defaults to `true` unless `RENDOM_FAST_LOD=0`).
    pub fn set_meshlet_lod(&mut self, on: bool) {
        if let Own::Fast(own) = &mut self.0 {
            own.set_meshlet_lod(on);
        }
    }

    /// Enables camera-occlusion counters on finished Fast frames.
    pub fn set_hidden_counts(&mut self, on: bool) {
        if let Own::Fast(own) = &mut self.0 {
            own.set_hidden_counts(on);
        }
    }

    /// Camera draw work rejected in the most recently finished Fast frame.
    pub fn fast_hidden_counts(&self) -> Option<crate::HiddenCounts> {
        match &self.0 {
            Own::Fast(own) => Some(own.hidden_counts()),
            Own::Full(_) | Own::Clay(_) => None,
        }
    }

    /// Cluster-LOD selection and triangle-reduction diagnostics from the most recent `Way::Fast` frame.
    pub fn fast_lod_stats(&self) -> Option<FastLodStats> {
        match &self.0 {
            Own::Fast(own) => Some(own.lod_stats()),
            Own::Full(_) | Own::Clay(_) => None,
        }
    }

    /// Sets the number of initial samples per pixel before adaptive stopping (at least 2).
    pub fn set_focus_first(&mut self, first: u32) {
        if let Own::Full(own) = &mut self.0 {
            own.set_focus_first(first);
        }
    }

    /// What the bake takes on the card, in bytes.
    pub fn baked_bytes(&self) -> u64 {
        match &self.0 {
            Own::Full(own) => own.baked_bytes(),
            Own::Clay(_) | Own::Fast(_) => 0,
        }
    }

    /// Hands a frame to the card and returns. The next one may be started before this one is
    /// finished.
    pub fn start(&mut self, frame: u32) -> Result<Started, Error> {
        Ok(Started(match &mut self.0 {
            Own::Full(own) => OwnStarted::Full(Box::new(own.start(frame)?)),
            Own::Clay(own) => OwnStarted::Clay(Box::new(own.start(frame)?)),
            Own::Fast(own) => OwnStarted::Fast(Box::new(own.start(frame)?)),
        }))
    }

    /// Draws a full-quality frame with intermediate GPU pictures, using the same sample sums
    /// as the normal frame path. The observer returns false to cancel the remaining work.
    pub fn start_progressive(
        &mut self,
        frame: u32,
        mut observe: impl FnMut(Option<(u32, rendom_gpu::Image)>) -> bool,
    ) -> Result<Started, Error> {
        match &mut self.0 {
            Own::Full(own) => Ok(Started(OwnStarted::Full(Box::new(
                own.start_progressive(frame, &mut observe)?,
            )))),
            _ => self.start(frame),
        }
    }

    /// Waits for a frame rendered with [`PictureOut::GpuImage`]; zero GPU->CPU pixel readback.
    pub fn finish_gpu_image(
        &mut self,
        started: Started,
    ) -> Result<(rendom_gpu::Image, rendom_graph::Report), Error> {
        match (&mut self.0, started.0) {
            (Own::Full(own), OwnStarted::Full(started)) => own.finish_gpu_image(*started),
            (Own::Clay(own), OwnStarted::Clay(started)) => own.finish_gpu_image(*started),
            (Own::Fast(own), OwnStarted::Fast(started)) => own.finish_gpu_image(*started),
            _ => panic!("this frame was started by another renderer"),
        }
    }

    /// Waits for a frame rendered with [`PictureOut::Rgba8`] and copies the 8-bit RGBA bytes into `out`.
    pub fn finish_rgba8(
        &mut self,
        started: Started,
        out: &mut Vec<u8>,
    ) -> Result<rendom_graph::Report, Error> {
        match (&mut self.0, started.0) {
            (Own::Full(own), OwnStarted::Full(started)) => own.finish_rgba8(*started, out),
            (Own::Clay(own), OwnStarted::Clay(started)) => own.finish_rgba8(*started, out),
            (Own::Fast(own), OwnStarted::Fast(started)) => own.finish_rgba8(*started, out),
            _ => panic!("this frame was started by another renderer"),
        }
    }

    /// Waits for a frame. An error means there is no picture.
    pub fn finish(&mut self, started: Started) -> Result<Drawn, Error> {
        match (&mut self.0, started.0) {
            (Own::Full(own), OwnStarted::Full(started)) => own.finish(*started),
            (Own::Clay(own), OwnStarted::Clay(started)) => own.finish(*started),
            (Own::Fast(own), OwnStarted::Fast(started)) => own.finish(*started),
            _ => panic!("this frame was started by another renderer"),
        }
    }
}
