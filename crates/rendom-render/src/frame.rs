//! Puts the passes of a frame together (`docs/ARCHITECTURE.md`, section 8).

use crate::bake::Baker;
use crate::cache::{Cache, CacheStats};
use crate::error::{of_card, of_image, refused};
use crate::memory::{Keeper, Plan, Remembered, Taken};
use crate::pack_out::{PackOutput, PackedTarget, PictureOut, copy_rgba8_readback, take_gpu_image};
use crate::parts::{Asked, Film, Moment, Parts, Pieces, World, card_tick};
use crate::pictures::Pictures;
use crate::points::{self, Drawing, Points};
use crate::quality::{FileFormat, Quality};
use crate::shaders::{Cost, Shaders};
use crate::values::{COPY_ROWS, Values, buffer_name};
use crate::views::{Samples, Views};
use crate::View;
use rendom_core::math::Vec3;
use rendom_core::time::sample_tick;
use rendom_core::{Digest, Error, Failure, FilmTime, PieceNow, Tick};
use rendom_gpu::{Device, Kernel};
use rendom_graph::{BufferId, Finished, Graph as Passes, Readback, Report, Runner};
use rendom_image::{ColorSpace, Frame, FrameMetadata, Image, ImageDescriptor, Layer, PixelFormat};
use rendom_look::{Sums, styles::Kept};
use rendom_scene::FrameState;
use rendom_sim::Bake;
use std::time::Duration;
use std::sync::Arc;

/// `Params` in `layers.slang`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
pub(crate) struct LayerParams {
    pos: Vec3,
    pixels: u32,
    forward: Vec3,
}

impl LayerParams {
    pub(crate) fn new(moment: &Moment) -> Self {
        Self {
            pos: moment.camera().pos,
            pixels: moment.pixels(),
            forward: moment.camera().axes()[1],
        }
    }
}

/// Draws the frames of one film with all light and air ([`crate::quality::Way::Full`]).
pub(crate) struct Full<'a> {
    film: Film<'a>,
    quality: &'a Quality,
    runner: Runner,
    world: World,
    values: Values,
    parts: Parts<'a>,
    points: Option<Points>,
    layers: Kernel,
    shaders: Vec<(String, Digest)>,
    costs: Vec<Cost>,
    warnings: Vec<rendom_shader::Diagnostic>,
    kernels: Vec<Kernel>,
    waited: Duration,
    caches: Vec<Bake>,
    pictures: Arc<Pictures>,
    /// The frame begun before this one: the next one is as far away again.
    last_frame: Option<u32>,
    keeper: Keeper,
    baker: Baker,
    /// When the shutter is closed, evaluate state, movement and ray structure once per frame.
    share_closed: bool,
    /// Read back only the finished sRGB picture (for live window playback); skips linear/ids/depth readback.
    picture_only: bool,
    /// Optional GPU 8-bit packer for swapchain blit or NVENC video pipe.
    pack_out: PackOutput,
    /// Resident cache counters recorded when opening this renderer.
    open_stats: CacheStats,
    view: View,
    albedo_view: bool,
    views: Option<Views>,
}

/// A frame the card is working on.
pub(crate) struct FullStarted {
    frame: rendom_graph::Frame,
    metadata: FrameMetadata,
    layers: Layers,
    asked: Option<rendom_geometry::Now>,
    remembered: Remembered,
    taken: Taken,
    focus_off: Option<&'static str>,
}

/// What comes back from the card of one frame.
pub(crate) struct Layers {
    pub colour: Option<Readback>,
    pub picture: PackedTarget,
    pub ids: Option<Readback>,
    pub depth: Option<Readback>,
}

/// A finished frame.
pub struct Drawn {
    /// The layers `color` (32 bit, linear), `ids` and `depth`; [`crate::for_file`] makes them
    /// ready for a file.
    pub frame: Frame,
    /// The finished picture after tone curve, bloom and grain: sRGB, 0 to 1, 32 bit.
    pub picture: Image,
    /// Time of each pass on the card.
    pub report: Report,
    /// How many rays were traced, and how many marches ran out of steps.
    pub rays: rendom_geometry::Counts,
    /// What was read from the memory instead of being calculated.
    pub remembered: Remembered,
    /// If `focus` was requested but disabled by a style or kept light, why.
    pub focus_off: Option<&'static str>,
}

impl<'a> Full<'a> {
    /// Compiles all shaders and uploads the pieces.
    pub fn with(
        gpu: &Device,
        film: Film<'a>,
        quality: &'a Quality,
        parts: impl FnOnce(&mut Shaders, &World, Film<'a>) -> Result<Parts<'a>, Error>,
    ) -> Result<Self, Error> {
        Self::with_cache(gpu, film, quality, None, |shaders, world, film, _| parts(shaders, world, film))
    }

    /// As [`Full::with`], reusing unchanged GPU meshes, BLASes, shaders, pictures, and runner buffers from `cache`.
    pub fn with_cache(
        gpu: &Device,
        film: Film<'a>,
        quality: &'a Quality,
        mut cache: Option<&mut Cache>,
        parts: impl FnOnce(&mut Shaders, &World, Film<'a>, Option<&mut Cache>) -> Result<Parts<'a>, Error>,
    ) -> Result<Self, Error> {
        let _names_guard = crate::names::SceneNamesGuard::begin(film.scene);
        let mut errors = quality.check(film.scene);
        errors.extend(not_there_yet(quality));
        errors.extend(points::check(film.scene));
        if let Some(error) = Error::all(errors) {
            return Err(error);
        }
        let pic_cache = cache.as_deref().map(|c| c.pictures.clone());
        let shader_cache = cache.as_deref().map(|c| c.shaders.clone());
        let pictures = Arc::new(Pictures::open_with_cache(film.scene, film.folder, pic_cache)?);
        let mut shaders = Shaders::with_cache(gpu, film.folder, shader_cache);
        // refuses a missing or outdated bake, so nobody draws a wrong pile
        let baked = rendom_sim::open(film.scene, film.time, film.folder)?;
        let mut world = World::for_film(&shaders, film)?;
        world.attach(film.scene, &baked);
        let mut parts = parts(&mut shaders, &world, film, cache.as_deref_mut())?;
        if quality.half_size.iter().any(|n| n.as_str() == "air") {
            parts.look.set_half_air(true);
        }
        for gi in parts.geometry.skinned_groups() {
            if let Some(group) = world.groups.get_mut(gi) {
                group.skinned = true;
            }
        }
        let keeper = Keeper::new(gpu, film, &world)?;
        world.at_hand = Vec::new();
        let points = Points::new(&mut shaders, film)?;
        let layers = shaders.kernel(&shaders.engine("layers.slang"))?;
        let values = Values::new(gpu, film, &world, &parts.look.piece_values())?;
        let waited = shaders.wait()?;
        let costs = shaders.costs();
        let shaders_cached = shaders.cached_hits();
        let shaders_compiled = costs.iter().filter(|c| !c.compiled || !c.kept).count();
        let open_stats = CacheStats {
            shaders_cached,
            shaders_compiled,
            ..parts.geometry.cache_stats()
        };
        let runner = cache
            .and_then(|c| c.runner.take())
            .unwrap_or_else(|| Runner::new(gpu));
        Ok(Self {
            keeper,
            baker: Baker::new(gpu),
            values,
            film,
            quality,
            runner,
            world,
            parts,
            points,
            layers,
            shaders: shaders.files(),
            costs,
            warnings: shaders.warnings().to_vec(),
            kernels: shaders.kernels(),
            waited,
            caches: baked.bakes().to_vec(),
            pictures,
            last_frame: None,
            share_closed: true,
            picture_only: false,
            pack_out: PackOutput::new(gpu).with_16_bit_image(quality.file == FileFormat::Png16Small),
            view: View::Film,
            albedo_view: false,
            views: None,
            open_stats,
        })
    }

    pub(crate) fn learned(&mut self) -> (&mut Runner, &[Kernel]) {
        (&mut self.runner, &self.kernels)
    }

    pub(crate) fn recycle(&mut self, gpu: &Device, cache: &mut Cache) {
        let old = std::mem::replace(&mut self.runner, Runner::new(gpu));
        cache.runner = Some(old);
    }

    pub(crate) fn retain_in_cache(&self, cache: &mut Cache) {
        self.parts.geometry.retain_in_cache(cache);
    }

    pub(crate) fn cache_stats(&self) -> CacheStats {
        let (pictures_cached, pictures_loaded) = self.pictures.cache_counts();
        CacheStats {
            pictures_cached,
            pictures_loaded,
            ..self.open_stats
        }
    }

    /// Path and content of every shader file in use, for [`crate::FrameInputs::shaders`].
    pub fn shaders(&self) -> &[(String, Digest)] {
        &self.shaders
    }

    /// What each shader has cost at the start, and how long all of them took together, side by side.
    pub fn costs(&self) -> (&[Cost], Duration) {
        (&self.costs, self.waited)
    }

    /// Shader warnings the author should see (such as an unset `static` array).
    pub fn warnings(&self) -> &[rendom_shader::Diagnostic] {
        &self.warnings
    }

    /// The stored simulations in use, for [`crate::FrameInputs::caches`].
    pub fn caches(&self) -> &[Bake] {
        &self.caches
    }

    /// The pictures of the film, for [`crate::FrameInputs::pictures`].
    pub fn pictures(&self) -> Arc<Pictures> {
        self.pictures.clone()
    }

    /// Keeps the light of resting things for at most so many samples: 0 turns the memory off, `u32::MAX` keeps what
    /// the card has room for, as from the beginning. No picture changes by it, only the time.
    pub fn remember(&mut self, samples: u32) {
        self.keeper.keep(samples);
    }

    /// Reuses state, movement and ray structure across samples when the shutter is closed (`true` by default).
    /// Turning it off restores per-sample evaluation for comparison; no pixel changes by it.
    pub fn share_closed_shutter(&mut self, on: bool) {
        self.share_closed = on;
    }

    /// Reads back only the finished sRGB picture when `true`, skipping linear/ids/depth readbacks.
    /// Intended for window playback where only `Drawn::picture` is shown.
    pub fn set_picture_only(&mut self, on: bool) {
        self.picture_only = on;
    }

    /// Configures GPU-side 8-bit packing (`Rgba8` readback or zero-readback `GpuImage`).
    pub fn set_picture_out(&mut self, mode: PictureOut) -> Result<(), Error> {
        self.pack_out.set_mode(mode, self.quality.size)?;
        if mode != PictureOut::Default {
            self.picture_only = true;
        }
        Ok(())
    }

    /// Sets the number of initial samples per pixel before adaptive stopping (at least 2).
    pub fn set_focus_first(&mut self, first: u32) {
        self.parts.look.set_focus_first(first);
    }

    /// What the bake takes on the card, in bytes.
    pub fn baked_bytes(&self) -> u64 {
        self.baker.bytes()
    }

    pub(crate) fn set_view(&mut self, view: View) -> Result<(), Error> {
        if matches!(view, View::Hidden | View::Mirrors) {
            return Err(view.unavailable());
        }
        if matches!(view, View::Clay | View::Depth | View::Normals | View::Wire)
            && self.views.is_none()
        {
            self.views = Some(Views::new(self.pack_out.gpu(), self.film, &self.world, false)?);
        }
        let gpu = self.pack_out.gpu();
        let folder = self.film.folder;
        if view == View::Wire {
            self.parts.geometry.prepare_wire(&mut Shaders::new(gpu, folder))?;
        }
        self.parts.look.set_light_view(view == View::Light, &mut |sources| {
            Shaders::new(gpu, folder).kernels_of(sources)
        })?;
        self.view = view;
        self.albedo_view = false;
        Ok(())
    }

    pub(crate) fn set_albedo_view(&mut self, on: bool) -> Result<(), Error> {
        if on && self.views.is_none() {
            self.views = Some(Views::new(self.pack_out.gpu(), self.film, &self.world, false)?);
        }
        self.albedo_view = on;
        Ok(())
    }

    fn begin_view(&mut self, frame: u32, open: Tick, state: &FrameState) -> Result<FullStarted, Error> {
        let size = self.quality.size;
        let moment = Moment {
            film: self.film,
            state,
            tick: card_tick(open)?,
            frame,
            sample: 0,
            size,
        };
        let mut passes = Passes::new(format!("view frame {frame}"));
        let rest = passes.buffer(&self.world.rest);
        self.parts.geometry.begin(&mut passes, self.film, open, open)?;
        let pieces = self.prepare(&mut passes, rest, &moment)?;
        let views = self.views.as_ref().expect("ray view kernels initialized");
        let rays = views.camera_rays(&mut passes, &moment);
        let (hits, wire) = if self.view == View::Wire {
            self.parts.geometry.trace_wire(&mut passes, rays, &moment)
        } else {
            (self.parts.geometry.trace(&mut passes, rays, &moment, false), None)
        };
        let normals = if self.view == View::Normals || self.albedo_view {
            let (dots, shown) = self.pictures.dots(self.film.scene, &self.film.time.strikes, open)?;
            let texels = (!dots.is_empty()).then(|| {
                let all: Vec<u32> = dots.iter().flat_map(|d| &d.texels).copied().collect();
                let texels = passes.temp_buffer("pictures", 4 * all.len() as u64);
                passes.upload(texels, &all);
                texels
            });
            let at = rendom_look::Moment {
                hanging_lights: self.parts.geometry.hanging_lights(),
                state,
                tick: moment.tick,
                frame,
                sample: 0,
                size,
                pieces: &pieces,
                pictures: rendom_look::Pictures { texels, shown: &shown },
            };
            let geometry = Asked::new(&*self.parts.geometry, &moment);
            let surface = self.parts.look.view_surfaces(&mut passes, &at, &geometry, rest, rays, hits)?;
            Some([surface, surface])
        } else {
            None
        };
        let view_code = if self.albedo_view {
            crate::views::VIEW_ALBEDO_CODE
        } else {
            self.view as u32
        };
        let (picture, colour) = views.record(
            &mut passes,
            view_code,
            size,
            moment.camera(),
            Samples {
                hits,
                edges: None,
                normals,
                wire,
            },
            !self.picture_only,
        );
        let (ids, depth) = if self.picture_only {
            (None, None)
        } else {
            let (ids, depth) = self.layers(&mut passes, hits, &moment);
            (Some(ids), Some(depth))
        };
        let colour = (!self.picture_only).then(|| passes.read_back(colour));
        let asked = self.parts.geometry.end(&mut passes);
        let picture = self.pack_out.emit(&mut passes, picture, size)?;
        let mut metadata = FrameMetadata::new(frame);
        metadata.tick = Some(open.0);
        metadata.frame_rate = Some(self.film.time.rate.parts());
        metadata.seed = Some(self.film.scene.seed);
        metadata.samples = Some(1);
        metadata.shot = Some(state.shot.to_string());
        Ok(FullStarted {
            frame: self.runner.start(passes).map_err(of_card)?,
            layers: Layers { picture, colour, ids, depth },
            metadata,
            asked,
            remembered: Remembered::default(),
            taken: Taken::default(),
            focus_off: None,
        })
    }

    /// Hands a frame to the card and returns. The next one may be started before this one is
    /// finished.
    pub fn start(&mut self, frame: u32) -> Result<FullStarted, Error> {
        let started = self.begin(frame, None);
        let Err(error) = &started else {
            return started;
        };
        // part of its passes may be on the card already, so what is kept is no longer known
        self.keeper.release();
        self.baker.forget();
        if error.code != "gpu.out_of_memory" {
            return started;
        }
        // the memory may have taken the room; without it the frame is as good, only slower
        self.keeper.keep(0);
        self.begin(frame, None)
    }

    pub(crate) fn start_progressive(
        &mut self,
        frame: u32,
        observe: &mut dyn FnMut(Option<(u32, rendom_gpu::Image)>) -> bool,
    ) -> Result<FullStarted, Error> {
        let result = self.begin(frame, Some(observe));
        if result.is_err() {
            self.keeper.release();
            self.baker.forget();
        }
        result
    }

    fn begin(
        &mut self,
        frame: u32,
        mut observe: Option<&mut dyn FnMut(Option<(u32, rendom_gpu::Image)>) -> bool>,
    ) -> Result<FullStarted, Error> {
        let cancelled = || Error::new(
            rendom_core::Failure::Refused, "render.cancelled",
            "the preview was cancelled", "draw another frame",
        );
        let Film { scene, time, .. } = self.film;
        let open = time.rate.frame_to_tick(i64::from(frame));
        if open >= time.end {
            return Err(outside(frame, open, time));
        }
        let first = self.film.state_at(open)?;
        if self.albedo_view || !matches!(self.view, View::Film | View::Light) {
            return self.begin_view(frame, open, &first);
        }
        // A cut closes the shutter, so that no frame holds two cameras.
        let length = time.rate.shutter(i64::from(frame), first.shutter);
        let length = length.min(first.shot_end - open).max(Tick(0));
        let closed = self.share_closed && length == Tick(0);

        let mut passes = Passes::new(format!("frame {frame}"));
        let rest = passes.buffer(&self.world.rest);
        let Quality { size, samples, .. } = *self.quality;
        let sums = self.parts.look.sums(&mut passes, size, samples, &first)?;
        let rounds = sums.rounds();
        let last = self.parts.last.as_ref();
        let kept = last.map(|last| last.keep(&mut passes, self.quality.size));
        let mut layers = None;
        let close = open + length;
        let mut drawing = match &self.points {
            Some(points) => {
                let shutter = (open, length);
                Some(points.begin(
                    &mut passes,
                    &self.parts.look,
                    &first,
                    shutter,
                    closed,
                    rounds,
                    size,
                )?)
            }
            None => None,
        };
        self.parts
            .geometry
            .begin(&mut passes, self.film, open, close)?;
        let open_ticks;
        let open_states;
        let (ticks, states): (&[Tick], &[FrameState]) = if closed {
            (std::slice::from_ref(&open), std::slice::from_ref(&first))
        } else {
            open_ticks = sample_ticks(open, length, rounds);
            open_states = open_ticks
                .iter()
                .map(|tick| self.film.state_at(*tick))
                .collect::<Result<Vec<_>, _>>()?;
            (&open_ticks, &open_states)
        };
        let strikes = &time.strikes;
        let contents = self.pictures.all(scene, strikes, open)?;
        let (dots, shown) = self.pictures.dots(scene, strikes, open)?;
        // whoever draws one frame does not get here twice, so nothing is read for a frame that never comes
        if let Some(step) = self.last_frame.replace(frame).and_then(|last| frame.checked_sub(last))
            && step > 0
        {
            self.pictures.ahead(scene, time, frame, step);
        }
        let texels = (!dots.is_empty()).then(|| {
            // one at least, or there would be no picture
            let all: Vec<u32> = dots.iter().flat_map(|dots| &dots.texels).copied().collect();
            let texels = passes.temp_buffer("pictures", 4 * all.len() as u64);
            passes.upload(texels, &all);
            texels
        });
        let pictures = rendom_look::Pictures {
            texels,
            shown: &shown,
        };
        let stand = contents.is_none() || self.pictures.stand(scene, time, frame)?;
        let bake = self.baker.plan(
            &self.parts.look,
            self.film,
            &self.world,
            self.keeper.rest(),
            &self.shaders,
            frame,
            ticks,
            states,
            stand,
            contents,
        )?;
        let mut plan = self.keeper.plan(
            &self.parts.look,
            self.film,
            &self.world,
            self.quality,
            &self.shaders,
            rounds,
            ticks,
            states,
            bake,
            contents,
        )?;
        let prepared = if closed {
            let moment = Moment {
                film: self.film,
                state: &first,
                tick: card_tick(open)?,
                frame,
                sample: 0,
                size: self.quality.size,
            };
            Some(self.prepare(&mut passes, rest, &moment)?)
        } else {
            None
        };
        let fog_wind = self.parts.look.fog_grid(&mut passes, &first, open)?;
        let mut previews = Vec::new();
        for sample in 0..rounds {
            if observe.as_mut().is_some_and(|observe| !observe(None)) {
                return Err(cancelled());
            }
            let (tick, state) = if closed {
                (open, &first)
            } else {
                (ticks[sample as usize], &states[sample as usize])
            };
            let moment = Moment {
                film: self.film,
                state,
                tick: card_tick(tick)?,
                frame,
                sample,
                size: self.quality.size,
            };
            let hits = self.sample(
                &mut passes,
                rest,
                sums,
                kept,
                &moment,
                pictures,
                &mut plan,
                &mut drawing,
                prepared.as_deref(),
                fog_wind,
            )?;
            if sample == 0 && !self.picture_only {
                layers = Some(self.layers(&mut passes, hits, &moment));
            }
            if observe.is_some() && sample + 1 < rounds {
                let taken = sample + 1;
                // The samples are accumulated once. Show early progress more often.
                let picture = if taken.is_power_of_two() || taken % 8 == 0 {
                    let preview = self.parts.look.preview(&mut passes, sums, &first, size, taken, frame)?;
                    Some((taken, self.pack_out.preview(&mut passes, preview.picture, size)?))
                } else {
                    None
                };
                previews.push(picture);
                passes.checkpoint();
            }
        }
        let (ids, depth) = match layers {
            Some((ids, depth)) => (Some(ids), Some(depth)),
            None if self.picture_only => (None, None),
            None => panic!("Quality::check asks for one sample at least"),
        };
        let asked = self.parts.geometry.end(&mut passes);
        if let (Some(points), Some(drawing)) = (&self.points, &drawing) {
            points.end(&mut passes, drawing, sums, size);
        }
        let finished = self
            .parts
            .look
            .finish(&mut passes, sums, &first, size, rounds, frame)?;
        // what a style holds on twos is taken from the last even frame, but never from before a cut
        let even = time.rate.frame_to_tick(i64::from(frame & !1));
        let held = match self.film.state_at(even) {
            Ok(state) if state.shot == first.shot => state,
            Ok(_) => first.clone(),
            // the scene of one beat begins with this frame; before it there is no shot
            Err(error) if error.code == "clock.outside" => first.clone(),
            Err(error) => return Err(error),
        };
        let finished = match (&self.parts.last, kept) {
            (Some(last), Some(kept)) => last.finish(
                &mut passes,
                finished,
                kept,
                rest,
                &first,
                &held,
                size,
                rounds,
                frame,
            )?,
            _ => finished,
        };
        let colour = (!self.picture_only).then(|| passes.read_back(finished.linear));
        let picture = self.pack_out.emit(&mut passes, finished.picture, size)?;
        let mut metadata = FrameMetadata::new(frame);
        metadata.tick = Some(open.0);
        metadata.frame_rate = Some(time.rate.parts());
        metadata.seed = Some(scene.seed);
        metadata.samples = Some(self.quality.samples);
        metadata.shot = Some(first.shot.to_string());
        let frame = if let Some(observe) = observe {
            self.runner.start_with_checkpoints(passes, |index| observe(previews[index].take()))
                .map_err(of_card)?
                .ok_or_else(cancelled)?
        } else {
            self.runner.start(passes).map_err(of_card)?
        };
        Ok(FullStarted {
            frame,
            taken: self.keeper.started(&plan),
            remembered: plan.done,
            metadata,
            layers: Layers { colour, picture, ids, depth },
            asked,
            focus_off: sums.focus_off(),
        })
    }

    /// Moves the pieces and builds the ray structures for one moment.
    fn prepare(
        &mut self,
        passes: &mut Passes,
        rest: BufferId,
        moment: &Moment,
    ) -> Result<Vec<(String, BufferId)>, Error> {
        let Parts {
            movers, geometry, ..
        } = &mut self.parts;
        let rows = self.world.rows;
        let now = passes.temp_buffer("pieces now", size_of::<PieceNow>() as u64 * u64::from(rows));
        passes.fill(now, 0);
        let values = self.values.bind(passes);
        let pieces = Pieces {
            rest,
            now,
            rows,
            values: &values,
        };
        for mover in movers {
            mover.record(passes, pieces, moment)?;
        }
        geometry.build(passes, pieces, moment)?;
        Ok(values
            .iter()
            .map(|value| (buffer_name(&value.name), value.buffer))
            .chain(
                self.values
                    .copy_rows(passes)
                    .map(|rows| (COPY_ROWS.to_owned(), rows)),
            )
            .collect())
    }

    /// The passes of one sample, added to the sum. Gives the hits of the camera's rays.
    #[allow(clippy::too_many_arguments)]
    fn sample(
        &mut self,
        passes: &mut Passes,
        rest: BufferId,
        sums: Sums,
        kept: Option<Kept>,
        moment: &Moment,
        pictures: rendom_look::Pictures,
        plan: &mut Plan,
        drawing: &mut Option<Drawing>,
        prepared: Option<&[(String, BufferId)]>,
        fog_wind: Option<rendom_motion::card_air::FogGrid>,
    ) -> Result<BufferId, Error> {
        let taken = self.runner.temporary_bytes();
        let (sample, pixels) = (moment.sample as usize, moment.pixels());
        let memory = if self.view == View::Light {
            rendom_look::Memory::Off
        } else {
            self.keeper.sample(passes, plan, sample, pixels, taken)
        };
        let own_now;
        let own = match prepared {
            Some(own) => own,
            None => {
                own_now = self.prepare(passes, rest, moment)?;
                &own_now
            }
        };
        let Parts {
            geometry,
            look,
            last,
            ..
        } = &mut self.parts;
        let hanging_lights = geometry.hanging_lights().cloned();
        let at = rendom_look::Moment {
            hanging_lights: hanging_lights.as_ref(),
            pieces: own,
            pictures,
            state: moment.state,
            tick: moment.tick,
            frame: moment.frame,
            sample: moment.sample,
            size: moment.size,
        };
        let bound = plan.bake.map(|bake| (bake, self.baker.bind(passes)));
        if let Some((bake, bound)) = &bound
            && bake.make
            && moment.sample == 0
        {
            geometry.only_landed(true);
            let size = rendom_look::bake_size(bound.cells.count);
            let cells_moment = Moment { size, ..*moment };
            let cells = Asked::new(&**geometry, &cells_moment);
            passes.fill(bound.baked.light, 0);
            let mut state = moment.state.clone();
            let layers: &[f32] = if bound.baked.dawn {
                &[0.0, 1.0]
            } else {
                &[0.0]
            };
            for (layer, dawn) in (0..).zip(layers) {
                if let Some(track) = look.dawn_track() {
                    state.values.insert(track, *dawn);
                }
                let at = rendom_look::Moment {
                    state: &state,
                    size,
                    ..at
                };
                let first = layer * bound.cells.count;
                look.bake(
                    passes,
                    &at,
                    rest,
                    &cells,
                    bound.cells,
                    first,
                    bound.baked.light,
                )?;
            }
            geometry.only_landed(false);
        }
        let catch = match (&self.points, &*drawing) {
            (Some(points), Some(drawing)) => points.catch(drawing, moment.sample),
            _ => None,
        };
        let asked = Asked {
            catch: catch.as_ref(),
            ..Asked::new(&**geometry, moment)
        };
        let baked = bound.map(|(_, bound)| bound.baked);
        let seen = look.sample_with_fog(passes, &at, rest, sums, &asked, memory, baked, fog_wind)?;
        look.add(passes, &seen, sums, &at)?;
        if let (Some(points), Some(drawing), Some(catch)) = (&self.points, drawing, catch) {
            points.draw(passes, drawing, moment, &**geometry, &seen, memory, catch)?;
        }
        if let (Some(last), Some(kept)) = (last, kept) {
            last.gather(passes, &at, &seen, rest, kept);
        }
        Ok(seen.hits)
    }

    fn layers(&self, passes: &mut Passes, hits: BufferId, moment: &Moment) -> (Readback, Readback) {
        let pixels = moment.pixels();
        let ids = passes.temp_buffer("ids", 8 * u64::from(pixels));
        let depth = passes.temp_buffer("depth", 4 * u64::from(pixels));
        let params = LayerParams::new(moment);
        passes
            .pass("layers", &self.layers)
            .constants("params", &params)
            .read("hits", hits)
            .write("ids", ids)
            .write("depth", depth)
            .threads([pixels, 1, 1]);
        (passes.read_back(ids), passes.read_back(depth))
    }

    /// Waits for a frame rendered with [`PictureOut::GpuImage`]; zero GPU->CPU pixel readback.
    pub fn finish_gpu_image(&mut self, started: FullStarted) -> Result<(rendom_gpu::Image, Report), Error> {
        let taken = started.taken;
        let res = (|| {
            let done = self.runner.finish(started.frame).map_err(of_card)?;
            if let Some(asked) = started.asked {
                let _ = self.parts.geometry.finish(&done, asked)?;
            }
            Ok((take_gpu_image(started.layers.picture)?, done.report))
        })();
        if res.is_err() {
            self.keeper.forget();
            self.baker.forget();
        }
        let out = res?;
        self.keeper.check(taken)?;
        Ok(out)
    }

    /// Waits for a frame rendered with [`PictureOut::Rgba8`] and copies the 8-bit RGBA bytes into `out`.
    pub fn finish_rgba8(&mut self, started: FullStarted, out: &mut Vec<u8>) -> Result<Report, Error> {
        let taken = started.taken;
        let size = self.quality.size;
        let res = (|| {
            let done = self.runner.finish(started.frame).map_err(of_card)?;
            if let Some(asked) = started.asked {
                let _ = self.parts.geometry.finish(&done, asked)?;
            }
            copy_rgba8_readback(&done, started.layers.picture, size, out)?;
            Ok(done.report)
        })();
        if res.is_err() {
            self.keeper.forget();
            self.baker.forget();
        }
        let report = res?;
        self.keeper.check(taken)?;
        Ok(report)
    }

    /// Waits for a frame. An error means there is no picture.
    pub fn finish(&mut self, started: FullStarted) -> Result<Drawn, Error> {
        let taken = started.taken;
        let drawn = self.finished(started);
        if drawn.is_err() {
            self.keeper.forget();
            self.baker.forget();
        }
        // a failure of its own says more than that of the frame before it
        let drawn = drawn?;
        self.keeper.check(taken)?;
        Ok(drawn)
    }

    fn finished(&mut self, started: FullStarted) -> Result<Drawn, Error> {
        let done = self.runner.finish(started.frame).map_err(of_card)?;
        let rays = match started.asked {
            Some(asked) => self.parts.geometry.finish(&done, asked)?,
            None => rendom_geometry::Counts::default(),
        };
        let (frame, picture) = pack(&done, started.layers, started.metadata, self.quality.size)?;
        Ok(Drawn {
            frame,
            picture,
            report: done.report,
            remembered: started.remembered,
            rays,
            focus_off: started.focus_off,
        })
    }
}

/// A frame after the end of the film.
pub(crate) fn outside(frame: u32, open: Tick, time: &FilmTime) -> Error {
    Error::new(
        Failure::NotFound,
        "clock.outside",
        format!("frame {frame} begins at tick {}, the film ends at {}", open.0, time.end.0),
        format!("the last frame is {}", time.rate.tick_to_frame(time.end) - 1),
    )
}

/// Copies little-endian bytes from a readback buffer into a `Vec<T>`, bit-identical to `from_le_bytes`.
fn copy_le_pod<T: bytemuck::Pod>(bytes: &[u8]) -> Vec<T> {
    #[cfg(target_endian = "little")]
    {
        let count = bytes.len() / size_of::<T>();
        let mut out = vec![T::zeroed(); count];
        bytemuck::cast_slice_mut::<T, u8>(&mut out).copy_from_slice(bytes);
        out
    }
    #[cfg(not(target_endian = "little"))]
    {
        bytes
            .chunks_exact(size_of::<T>())
            .map(bytemuck::pod_read_unaligned)
            .collect()
    }
}

/// Unpacks one readback buffer into an [`Image`].
fn unpack_image(
    done: &Finished,
    back: Readback,
    size: [u32; 2],
    format: PixelFormat,
    space: ColorSpace,
) -> Result<Image, Error> {
    let [width, height] = size;
    let form = ImageDescriptor::new(width, height, format, space).map_err(of_image)?;
    let bytes = done.bytes(back).map_err(of_card)?;
    // Buffers are rounded up to 16 bytes.
    let used = width as usize * height as usize * format.bytes_per_pixel();
    let slice = &bytes[..used];
    let extent = form.size;
    match format {
        PixelFormat::Rgb32F | PixelFormat::R32F => {
            Image::from_f32(extent, format, space, copy_le_pod::<f32>(slice)).map_err(of_image)
        }
        PixelFormat::Rg32U => {
            Image::from_u32(extent, format, space, copy_le_pod::<u32>(slice)).map_err(of_image)
        }
        _ => Image::from_le_bytes(form, slice).map_err(of_image),
    }
}

/// The layers of a frame and its finished picture, out of what the card has written.
pub(crate) fn pack(
    done: &Finished,
    layers: Layers,
    metadata: FrameMetadata,
    size: [u32; 2],
) -> Result<(Frame, Image), Error> {
    let picture_rb = match layers.picture {
        PackedTarget::Default(rb) => rb,
        _ => {
            return Err(Error::new(
                Failure::Usage,
                "render.picture_out",
                "Renderer::finish requires PictureOut::Default",
                "call finish_gpu_image or finish_rgba8 when PictureOut is GpuImage or Rgba8",
            ));
        }
    };
    if let (Some(colour_rb), Some(ids_rb), Some(depth_rb)) =
        (layers.colour, layers.ids, layers.depth)
    {
        let ((colour, picture), (ids, depth)) = rayon::join(
            || {
                rayon::join(
                    || unpack_image(done, colour_rb, size, PixelFormat::Rgb32F, ColorSpace::LinearSrgb),
                    || unpack_image(done, picture_rb, size, PixelFormat::Rgb32F, ColorSpace::Srgb),
                )
            },
            || {
                rayon::join(
                    || unpack_image(done, ids_rb, size, PixelFormat::Rg32U, ColorSpace::Data),
                    || unpack_image(done, depth_rb, size, PixelFormat::R32F, ColorSpace::Data),
                )
            },
        );
        let (colour, picture, ids, depth) = (colour?, picture?, ids?, depth?);
        let frame = Frame::from_color(metadata, colour)
            .and_then(|frame| frame.with_layer(Layer::ids("ids", ids)?))
            .and_then(|frame| frame.with_layer(Layer::depth(depth)?))
            .map_err(of_image)?;
        return Ok((frame, picture));
    }
    let picture = unpack_image(done, picture_rb, size, PixelFormat::Rgb32F, ColorSpace::Srgb)?;
    let extent = rendom_image::Extent2D::new(size[0], size[1]).map_err(of_image)?;
    let frame = Frame::new(extent, metadata);
    Ok((frame, picture))
}

/// Everything the scene or the quality asks for and nobody can do yet. It is refused, because a
/// picture without it would be wrong and look right.
fn not_there_yet(quality: &Quality) -> Vec<Error> {
    let mut errors = Vec::new();
    let mut missing = |there: bool, what: &str, next: &str| {
        if there {
            errors.push(refused(
                "render.not_there_yet",
                format!("{what} cannot be drawn yet"),
                next,
            ));
        }
    };
    let unsupported_half = quality.half_size.iter().any(|n| n.as_str() != "air");
    missing(
        unsupported_half,
        "passes at half size",
        "only \"air\" is supported in half_size; leave others out",
    );
    missing(quality.denoise, "denoising", "set denoise to false");
    errors
}

/// Sample ticks across a shutter of `length` starting at `open`.
fn sample_ticks(open: Tick, length: Tick, rounds: u32) -> Vec<Tick> {
    (0..rounds)
        .map(|sample| sample_tick(open, length, sample))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closed_shutter_collapses_all_samples_to_open_tick() {
        let open = Tick(48_000);
        for rounds in [1, 2, 8, 16, 32] {
            let ticks = sample_ticks(open, Tick(0), rounds);
            assert!(ticks.iter().all(|&t| t == open), "rounds={rounds}: {ticks:?}");
        }
        let open_shutter = sample_ticks(open, Tick(1_000), 8);
        assert_eq!(open_shutter[0], open);
        assert!(open_shutter.iter().any(|&t| t > open), "{open_shutter:?}");
    }
}
