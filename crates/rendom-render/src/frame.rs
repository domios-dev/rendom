//! Puts the passes of a frame together (`docs/ARCHITECTURE.md`, section 8).

use crate::error::{of_card, of_image, refused};
use crate::parts::{Film, Moment, Parts, Pieces, Seen, World, card_tick};
use crate::points;
use crate::quality::Quality;
use crate::shaders::Shaders;
use rendom_core::math::Vec3;
use rendom_core::time::sample_tick;
use rendom_core::{Digest, Error, Failure, PieceNow, Tick};
use rendom_gpu::{Device, Kernel};
use rendom_graph::{BufferId, Graph as Passes, Readback, Report, Runner};
use rendom_image::{ColorSpace, Frame, FrameMetadata, Image, ImageDescriptor, Layer, PixelFormat};
use rendom_scene::state_at;

/// `Params` in `layers.slang`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct LayerParams {
    pos: Vec3,
    pixels: u32,
    forward: Vec3,
}

/// Draws the frames of one film in one quality.
pub struct Renderer<'a> {
    film: Film<'a>,
    quality: &'a Quality,
    runner: Runner,
    world: World,
    parts: Parts,
    sum: Kernel,
    layers: Kernel,
    shaders: Vec<(String, Digest)>,
}

/// A frame the card is working on.
pub struct Started {
    frame: rendom_graph::Frame,
    metadata: FrameMetadata,
    colour: Readback,
    ids: Readback,
    depth: Readback,
    asked: Option<rendom_geometry::Now>,
}

/// A finished frame.
pub struct Drawn {
    /// The layers `color` (32 bit, linear), `ids` and `depth`; [`crate::for_file`] makes them
    /// ready for a file.
    pub frame: Frame,
    /// Time of each pass on the card.
    pub report: Report,
    /// How many rays were traced, and how many marches ran out of steps.
    pub rays: rendom_geometry::Counts,
}

impl<'a> Renderer<'a> {
    /// Compiles all shaders and uploads the pieces.
    pub fn new(gpu: &Device, film: Film<'a>, quality: &'a Quality) -> Result<Self, Error> {
        Self::with(gpu, film, quality, Parts::simple)
    }

    /// The same with other parts.
    pub fn with(
        gpu: &Device,
        film: Film<'a>,
        quality: &'a Quality,
        parts: impl FnOnce(&mut Shaders, &World, Film) -> Result<Parts, Error>,
    ) -> Result<Self, Error> {
        let mut errors = quality.check(film.scene);
        errors.extend(not_there_yet(film, quality));
        errors.extend(points::check(film.scene));
        if let Some(error) = Error::all(errors) {
            return Err(error);
        }
        let mut shaders = Shaders::new(gpu, film.folder);
        let world = World::new(&shaders, film.scene)?;
        let parts = parts(&mut shaders, &world, film)?;
        Ok(Self {
            film,
            quality,
            runner: Runner::new(gpu),
            world,
            parts,
            sum: shaders.kernel(&shaders.engine("sum.slang"))?,
            layers: shaders.kernel(&shaders.engine("layers.slang"))?,
            shaders: shaders.files(),
        })
    }

    /// Path and content of every shader file in use, for [`crate::FrameInputs::shaders`].
    pub fn shaders(&self) -> &[(String, Digest)] {
        &self.shaders
    }

    /// Hands a frame to the card and returns. The next one may be started before this one is
    /// finished.
    pub fn start(&mut self, frame: u32) -> Result<Started, Error> {
        let Film { scene, time, .. } = self.film;
        let open = time.rate.frame_to_tick(i64::from(frame));
        if open >= time.end {
            return Err(Error::new(
                Failure::NotFound,
                "clock.outside",
                format!(
                    "frame {frame} begins at tick {}, the film ends at {}",
                    open.0, time.end.0
                ),
                format!(
                    "the last frame is {}",
                    time.rate.tick_to_frame(time.end) - 1
                ),
            ));
        }
        let first = state_at(scene, &time.strikes, open)?;
        // A cut closes the shutter, so that no frame holds two cameras.
        let length = time.rate.shutter(i64::from(frame), first.shutter);
        let length = length.min(first.shot_end - open).max(Tick(0));

        let mut passes = Passes::new(format!("frame {frame}"));
        let rest = passes.buffer(&self.world.rest);
        let pixels = self.quality.size[0] * self.quality.size[1];
        let sum = passes.temp_buffer("sum", 12 * u64::from(pixels));
        let mut layers = None;
        let close = open + length;
        self.parts
            .geometry
            .begin(&mut passes, self.film, open, close)?;
        for sample in 0..self.quality.samples {
            let tick = sample_tick(open, length, sample);
            let state = state_at(scene, &time.strikes, tick)?;
            let moment = Moment {
                film: self.film,
                state: &state,
                tick: card_tick(tick)?,
                frame,
                sample,
                size: self.quality.size,
            };
            let hits = self.sample(&mut passes, rest, sum, &moment)?;
            if sample == 0 {
                layers = Some(self.layers(&mut passes, hits, &moment));
            }
        }
        let (ids, depth) = layers.expect("Quality::check asks for one sample at least");
        let asked = self.parts.geometry.end(&mut passes);
        let colour = passes.read_back(sum);
        let mut metadata = FrameMetadata::new(frame);
        metadata.tick = Some(open.0);
        metadata.frame_rate = Some(time.rate.parts());
        metadata.seed = Some(scene.seed);
        metadata.samples = Some(self.quality.samples);
        metadata.shot = Some(first.shot.to_string());
        Ok(Started {
            frame: self.runner.start(passes).map_err(of_card)?,
            metadata,
            colour,
            ids,
            depth,
            asked,
        })
    }

    /// The passes of one sample, added to the sum. Gives the hits of the camera's rays.
    fn sample(
        &mut self,
        passes: &mut Passes,
        rest: BufferId,
        sum: BufferId,
        moment: &Moment,
    ) -> Result<BufferId, Error> {
        let Parts {
            movers,
            geometry,
            look,
        } = &mut self.parts;
        let rows = self.world.rows;
        let now = passes.temp_buffer("pieces now", size_of::<PieceNow>() as u64 * u64::from(rows));
        passes.fill(now, 0);
        let pieces = Pieces { rest, now, rows };
        for mover in movers {
            mover.record(passes, pieces, moment)?;
        }
        geometry.build(passes, pieces, moment)?;
        let pixels = moment.pixels();
        let rays = look.camera(passes, moment);
        let hits = geometry.trace(passes, rays, pixels, moment);
        let surfaces = look.surfaces(passes, rays, hits, moment);
        let (asked, count) = look.ask(passes, rays, hits, moment);
        let free = geometry.shadow(passes, asked, count, moment);
        let seen = Seen {
            rays,
            hits,
            surfaces,
        };
        let light = look.light(passes, seen, free, moment);
        let pass = passes
            .pass("sum", &self.sum)
            .constants("params", &[pixels, moment.sample, self.quality.samples])
            .read("light", light);
        let pass = if moment.sample == 0 {
            pass.write("sum", sum)
        } else {
            pass.update("sum", sum)
        };
        pass.threads([pixels, 1, 1]);
        Ok(hits)
    }

    fn layers(&self, passes: &mut Passes, hits: BufferId, moment: &Moment) -> (Readback, Readback) {
        let pixels = moment.pixels();
        let ids = passes.temp_buffer("ids", 8 * u64::from(pixels));
        let depth = passes.temp_buffer("depth", 4 * u64::from(pixels));
        let params = LayerParams {
            pos: moment.camera().pos,
            pixels,
            forward: moment.camera().axes()[1],
        };
        passes
            .pass("layers", &self.layers)
            .constants("params", &params)
            .read("hits", hits)
            .write("ids", ids)
            .write("depth", depth)
            .threads([pixels, 1, 1]);
        (passes.read_back(ids), passes.read_back(depth))
    }

    /// Waits for a frame. An error means there is no picture.
    pub fn finish(&mut self, started: Started) -> Result<Drawn, Error> {
        let done = self.runner.finish(started.frame).map_err(of_card)?;
        let rays = match started.asked {
            Some(asked) => self.parts.geometry.finish(&done, asked)?,
            None => rendom_geometry::Counts::default(),
        };
        let [width, height] = self.quality.size;
        let image = |back: Readback, format: PixelFormat, space: ColorSpace| {
            let form = ImageDescriptor::new(width, height, format, space).map_err(of_image)?;
            let bytes = done.bytes(back).map_err(of_card)?;
            // Buffers are rounded up to 16 bytes.
            let used = width as usize * height as usize * format.bytes_per_pixel();
            Image::from_le_bytes(form, &bytes[..used]).map_err(of_image)
        };
        let colour = image(started.colour, PixelFormat::Rgb32F, ColorSpace::LinearSrgb)?;
        let ids = image(started.ids, PixelFormat::Rg32U, ColorSpace::Data)?;
        let depth = image(started.depth, PixelFormat::R32F, ColorSpace::Data)?;
        let frame = Frame::from_color(started.metadata, colour)
            .and_then(|frame| frame.with_layer(Layer::ids("ids", ids)?))
            .and_then(|frame| frame.with_layer(Layer::depth(depth)?))
            .map_err(of_image)?;
        Ok(Drawn {
            frame,
            report: done.report,
            rays,
        })
    }
}

/// Everything the scene or the quality asks for and nobody can do yet. It is refused, because a
/// picture without it would be wrong and look right.
fn not_there_yet(film: Film, quality: &Quality) -> Vec<Error> {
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
    let own = &film.scene.film;
    missing(own.air.is_some(), "the film's own air", "remove film.air");
    missing(
        !quality.half_size.is_empty(),
        "passes at half size",
        "leave half_size empty",
    );
    missing(quality.denoise, "denoising", "set denoise to false");
    errors
}
