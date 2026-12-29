//! Clay: a scene as it stands, at once. **Red line: nothing here waits for anything heavy.**
//!
//! It has the movement and the ray structures of the whole way and none of its light: one sample in time, the first hit,
//! a flat colour, one light. Its shaders are the engine's own and the same for every film, so they are compiled once on a
//! machine. Raw is the same with the colour bands of the film and the shadow of its key light. Only a distance function of the film brings a shader of its own, in which it stands once (`clay_field.slang`).

use crate::cache::{Cache, CacheStats};
use crate::error::of_card;
use crate::frame::{Drawn, LayerParams, Layers, outside, pack};
use crate::memory::Remembered;
use crate::pack_out::{PackOutput, PictureOut, copy_rgba8_readback, take_gpu_image};
use crate::parts::{Film, Geometry as _, Moment, Mover, Pieces, World, card_tick};
use crate::pictures::Pictures;
use crate::points::{self, Clouds};
use crate::quality::{Quality, Way};
use crate::names::names;
use crate::shaders::{Cost, Shaders};
use crate::simple::geometry::{Geometry, field_box, field_ids, upload};
use crate::simple::mover;
use crate::values::Values;
use rendom_core::math::{Vec3, add, dot, normalize, scale};
use rendom_core::{Digest, Error, PieceNow};
use rendom_geometry::{Field, Now, with_field};
use rendom_gpu::{Device, Kernel};
use rendom_graph::{BufferId, Graph as Passes, Runner};
use rendom_image::FrameMetadata;
use rendom_scene::state_at;
use rendom_sim::Bake;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

/// Rays end here, in metres.
const FARTHEST: f32 = 1e6;
/// Bytes of a `Ray`.
const RAY_BYTES: u64 = 32;
/// Most questions to the film's distance function along one ray, those for the normal among them.
const STEPS: u32 = 200;
/// Places in a pixel that `clay_rays.slang` knows.
const PLACES: u32 = 4;

/// `Params` in `clay_rays.slang`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct RayParams {
    eye: Vec3,
    sample: u32,
    right: Vec3,
    unused: u32,
    middle: Vec3,
    farthest: f32,
    up: Vec3,
    unused2: u32,
    size: [u32; 2],
}

/// `Params` in `clay_field.slang`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct FieldParams {
    size: [u32; 2],
    tick: i32,
    frame: u32,
    low: Vec3,
    steps: u32,
    high: Vec3,
    unused: u32,
}

/// `Params` in `clay.slang`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct ShadeParams {
    light: Vec3,
    colours: u32,
    forward: Vec3,
    sample: u32,
    size: [u32; 2],
    samples: u32,
    pixel: f32,
}

/// `Params` in `clay_points.slang`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct PointParams {
    eye: Vec3,
    first: u32,
    right: Vec3,
    count: u32,
    forward: Vec3,
    grown: f32,
    up: Vec3,
    pixel: f32,
    colour: Vec3,
    unused: u32,
    aside: [f32; 2],
    size: [u32; 2],
}

/// `Params` in `clay_sun.slang`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct SunParams {
    light: Vec3,
    pixels: u32,
}

/// `Colour` in `clay.slang`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct Colour {
    object: u32,
    colour: Vec3,
    shines: f32,
    /// Its place among the bands, or [`NO_BANDS`].
    bands: u32,
}

const NO_BANDS: u32 = u32::MAX;

/// Draws a film in clay.
pub(crate) struct Clay<'a> {
    film: Film<'a>,
    quality: &'a Quality,
    runner: Runner,
    world: World,
    values: Values,
    movers: Vec<Box<dyn Mover>>,
    geometry: Geometry,
    points: Option<(Clouds, Kernel)>,
    rays: Kernel,
    field: Option<Kernel>,
    /// The values behind the names of the film's field.
    numbers: Option<rendom_look::Numbers>,
    shade: Kernel,
    layers: Kernel,
    sun: Option<[Kernel; 2]>,
    colours: Vec<Colour>,
    /// Colours with the light at which they begin, eight for each look that has them, and never none.
    bands: Vec<f32>,
    shaders: Vec<(String, Digest)>,
    costs: Vec<Cost>,
    warnings: Vec<rendom_shader::Diagnostic>,
    kernels: Vec<Kernel>,
    waited: Duration,
    caches: Vec<Bake>,
    notes: Vec<String>,
    pictures: Arc<Pictures>,
    picture_only: bool,
    pack_out: PackOutput,
    open_stats: CacheStats,
}

/// A frame of clay the card is working on.
pub(crate) struct Started {
    frame: rendom_graph::Frame,
    metadata: FrameMetadata,
    layers: Layers,
    asked: Option<Now>,
}

/// The flat colour of every object, by its number, and the bands they name.
fn colours(film: Film) -> (Vec<Colour>, Vec<f32>) {
    let scene = film.scene;
    let mut bands = Vec::new();
    let mut place = BTreeMap::new();
    for (name, look) in &scene.looks {
        if let Some(own) = look.bands() {
            place.insert(name, (bands.len() / own.len()) as u32);
            bands.extend(own);
        }
    }
    if bands.is_empty() {
        bands.push(0.0);
    }
    let all = scene.objects.iter().chain(scene.model_objects());
    let all = all.map(|object| {
        let id = object.id().0;
        let flat = scene.looks.get(&object.look).and_then(rendom_look::flat_colour);
        let (colour, shines) = flat.unwrap_or_else(|| (grey(id), false));
        let shines = f32::from(u8::from(shines));
        let bands = place.get(&object.look).copied().unwrap_or(NO_BANDS);
        (id, Colour { object: id, colour, shines, bands })
    });
    (all.collect::<BTreeMap<_, _>>().into_values().collect(), bands)
}

/// A light grey with a breath of colour, so that two things whose look says no colour can be told apart.
fn grey(id: u32) -> Vec3 {
    let mix = id.wrapping_mul(2_654_435_769);
    let turn = (mix >> 16) as f32 / 65536.0 * std::f32::consts::TAU;
    let tone = 0.30 + 0.25 * (mix & 0xff) as f32 / 255.0;
    std::array::from_fn(|i| tone * (1.0 + 0.14 * (turn + i as f32 * 2.0944).cos()))
}

impl<'a> Clay<'a> {
    pub(crate) fn new(gpu: &Device, film: Film<'a>, quality: &'a Quality) -> Result<Self, Error> {
        Self::new_with_cache(gpu, film, quality, None)
    }

    pub(crate) fn new_with_cache(
        gpu: &Device,
        film: Film<'a>,
        quality: &'a Quality,
        mut cache: Option<&mut Cache>,
    ) -> Result<Self, Error> {
        let mut errors = quality.check(film.scene);
        errors.extend(points::check(film.scene));
        if let Some(error) = Error::all(errors) {
            return Err(error);
        }
        let scene = film.scene;
        let pic_cache = cache.as_deref().map(|c| c.pictures.clone());
        let shader_cache = cache.as_deref().map(|c| c.shaders.clone());
        let pictures = Arc::new(Pictures::open_with_cache(scene, film.folder, pic_cache)?);
        let mut shaders = Shaders::with_cache(gpu, film.folder, shader_cache);
        let baked = rendom_sim::open_as_it_is(scene, film.time, film.folder)?;
        let mut world = World::new(&shaders, scene)?;
        world.attach(scene, &baked);
        let mut numbers = None;
        let live_objects = field_ids(scene);
        let field = match &scene.film.distance {
            _ if live_objects.is_empty() => None,
            None => None,
            Some(file) => {
                let path = shaders.film_file(file)?;
                let names = names(scene, None, &path, film.folder)?;
                numbers = Some(names.numbers);
                let field = Field {
                    files: vec![("names.slang".into(), names.text.to_string())],
                    live_objects: Some(live_objects),
                    ..Field::new(path)
                };
                let source = with_field(shaders.engine("clay_field.slang"), Some(&field));
                Some(shaders.kernel(&source.map_err(of_card)?)?)
            }
        };
        let points = match Clouds::new(&mut shaders, film)? {
            None => None,
            Some(clouds) => Some((clouds, shaders.kernel(&shaders.engine("clay_points.slang"))?)),
        };
        let movers = mover::movers(&mut shaders, &world, film)?;
        let geometry = Geometry::bare_with_cache(&mut shaders, &world, film, cache.as_deref_mut())?;
        world.at_hand = Vec::new();
        let raw = quality.way == Way::Raw;
        let rays = shaders.kernel(&shaders.engine("clay_rays.slang"))?;
        let shade = shaders.kernel(&shaders.engine("clay.slang").define("RAW", u32::from(raw)))?;
        let layers = shaders.kernel(&shaders.engine("layers.slang"))?;
        let sun = match raw {
            false => None,
            true => {
                let mut half = |ask| shaders.kernel(&shaders.engine("clay_sun.slang").define("ASK", ask));
                Some([half(1)?, half(0)?])
            }
        };
        let (colours, bands) = colours(film);
        let waited = shaders.wait()?;
        let costs = shaders.costs();
        let shaders_cached = shaders.cached_hits();
        let shaders_compiled = costs.iter().filter(|c| !c.compiled || !c.kept).count();
        let geom_stats = geometry.load_stats();
        let open_stats = CacheStats {
            shaders_cached,
            shaders_compiled,
            meshes_cached: geom_stats.meshes_cached,
            meshes_loaded: geom_stats.meshes_loaded,
            blas_cached: geom_stats.blas_cached,
            blas_built: geom_stats.blas_built,
            meshes_bundle_hit: geom_stats.meshes_bundle_hit,
            skins_cached: geom_stats.skins_cached,
            pictures_cached: 0,
            pictures_loaded: 0,
        };
        let runner = cache
            .and_then(|c| c.runner.take())
            .unwrap_or_else(|| Runner::new(gpu));
        Ok(Self {
            film,
            quality,
            runner,
            values: Values::new(gpu, film, &world, &BTreeSet::new())?,
            movers,
            geometry,
            points,
            rays,
            field,
            numbers,
            shade,
            layers,
            sun,
            colours,
            bands,
            shaders: shaders.files(),
            costs,
            warnings: shaders.warnings().to_vec(),
            kernels: shaders.kernels(),
            waited,
            caches: baked.bakes().to_vec(),
            notes: baked.notes().to_vec(),
            pictures,
            world,
            picture_only: false,
            pack_out: PackOutput::new(gpu),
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
        self.geometry.retain_in_cache(cache);
    }

    pub(crate) fn cache_stats(&self) -> CacheStats {
        let (pictures_cached, pictures_loaded) = self.pictures.cache_counts();
        CacheStats {
            pictures_cached,
            pictures_loaded,
            ..self.open_stats
        }
    }

    pub(crate) fn shaders(&self) -> &[(String, Digest)] {
        &self.shaders
    }

    pub(crate) fn costs(&self) -> (&[Cost], Duration) {
        (&self.costs, self.waited)
    }

    pub(crate) fn warnings(&self) -> &[rendom_shader::Diagnostic] {
        &self.warnings
    }

    pub(crate) fn caches(&self) -> &[Bake] {
        &self.caches
    }

    pub(crate) fn notes(&self) -> &[String] {
        &self.notes
    }

    pub(crate) fn pictures(&self) -> Arc<Pictures> {
        self.pictures.clone()
    }

    pub(crate) fn set_picture_only(&mut self, on: bool) {
        self.picture_only = on;
    }

    pub(crate) fn set_picture_out(&mut self, mode: PictureOut) -> Result<(), Error> {
        self.pack_out.set_mode(mode, self.quality.size)?;
        if mode != PictureOut::Default {
            self.picture_only = true;
        }
        Ok(())
    }

    pub(crate) fn start(&mut self, frame: u32) -> Result<Started, Error> {
        let Film { scene, time, .. } = self.film;
        let open = time.rate.frame_to_tick(i64::from(frame));
        if open >= time.end {
            return Err(outside(frame, open, time));
        }
        let state = state_at(scene, &time.strikes, open)?;
        let Quality { size, samples, .. } = *self.quality;
        let mut passes = Passes::new(format!("frame {frame}"));
        let moment = Moment {
            film: self.film,
            state: &state,
            tick: card_tick(open)?,
            frame,
            sample: 0,
            size,
        };
        let pixels = u64::from(moment.pixels());

        let rows = self.world.rows;
        let values_now = self.values.bind(&mut passes);
        let now = passes.temp_buffer("pieces now", size_of::<PieceNow>() as u64 * u64::from(rows));
        passes.fill(now, 0);
        let pieces = Pieces {
            rest: passes.buffer(&self.world.rest),
            now,
            rows,
            values: &values_now,
        };
        for mover in &self.movers {
            mover.record(&mut passes, pieces, &moment)?;
        }
        self.geometry.begin(&mut passes, self.film, open, open)?;
        self.geometry.build(&mut passes, pieces, &moment)?;

        let camera = moment.camera();
        let [right, forward, up] = camera.axes();
        let [wide, middle, high] = camera.frame(size[0] as f32 / size[1] as f32);
        let mut light = normalize(add(add(scale(forward, -0.62), scale(right, -0.45)), scale(up, 0.65)));
        if self.sun.is_some()
            && let Some(key) = rendom_look::key_way(scene, &state)?
        {
            light = key;
        }
        // a distance function that reads no track has no place for them
        let reads = self.field.as_ref().filter(|kernel| kernel.layout().param("film_values").is_some());
        let numbers = reads.and(self.numbers.as_ref());
        let film_values = numbers.map(|numbers| upload(&mut passes, "values", &numbers(&state, None)));
        let colours = upload(&mut passes, "colours", &self.colours);
        let bands = self.sun.as_ref().map(|_| upload(&mut passes, "bands", &self.bands));
        let sum = passes.temp_buffer("sum", 12 * pixels);
        let picture = passes.temp_buffer("picture", 12 * pixels);
        let ids = passes.temp_buffer("ids", 8 * pixels);
        let depth = passes.temp_buffer("depth", 4 * pixels);
        let dots = passes.temp_buffer("dots", 12 * pixels);
        for whole in [sum, picture, dots] {
            passes.fill(whole, 0);
        }
        let samples = samples.min(PLACES);
        for sample in 0..samples {
            let rays = passes.temp_buffer("rays", RAY_BYTES * pixels);
            let params = RayParams {
                eye: camera.pos,
                sample,
                right: wide,
                unused: 0,
                middle,
                farthest: FARTHEST,
                up: high,
                unused2: 0,
                size,
            };
            passes
                .pass("rays", &self.rays)
                .constants("params", &params)
                .write("rays", rays)
                .threads([size[0], size[1], 1]);
            let hits = self.geometry.trace(&mut passes, rays, &moment, false);
            let march = |passes: &mut Passes, rays: BufferId, hits: BufferId| -> Result<(), Error> {
                let Some(kernel) = &self.field else { return Ok(()) };
                let [low, high] = field_box(scene, &state)?;
                let params = FieldParams {
                    size,
                    tick: moment.tick,
                    frame,
                    low,
                    steps: STEPS,
                    high,
                    unused: 0,
                };
                let mut pass = passes
                    .pass("field", kernel)
                    .constants("params", &params)
                    .read("rays", rays)
                    .update("hits", hits);
                if let Some(film_values) = film_values {
                    pass = pass.read("film_values", film_values);
                }
                pass.threads([size[0], size[1], 1]);
                Ok(())
            };
            march(&mut passes, rays, hits)?;
            // what stands between a hit and the key light: `HIT_BYTES` for each ray, met or not, as from the camera
            let shade = match &self.sun {
                None => None,
                Some([ask, answer]) => {
                    let params = SunParams { light, pixels: moment.pixels() };
                    let threads = [moment.pixels(), 1, 1];
                    let ways = passes.temp_buffer("ways to the light", RAY_BYTES * pixels);
                    passes
                        .pass("ask light", ask)
                        .constants("params", &params)
                        .read("hits", hits)
                        .write("rays", ways)
                        .threads(threads);
                    let free = self.geometry.shadow(&mut passes, ways, moment.pixels(), &moment);
                    let before = passes.temp_buffer("before the light", rendom_geometry::HIT_BYTES * pixels);
                    passes
                        .pass("answer light", answer)
                        .constants("params", &params)
                        .read("asked", ways)
                        .read("free", free)
                        .write("before", before)
                        .threads(threads);
                    march(&mut passes, ways, before)?;
                    Some(before)
                }
            };
            if sample == 0 && !self.picture_only {
                let params = LayerParams::new(&moment);
                passes
                    .pass("layers", &self.layers)
                    .constants("params", &params)
                    .read("hits", hits)
                    .write("ids", ids)
                    .write("depth", depth)
                    .threads([moment.pixels(), 1, 1]);
            }
            if let (Some((clouds, kernel)), 0) = (&self.points, sample) {
                let now = clouds.at(&mut passes, self.film, open)?;
                let rest = clouds.rest(&mut passes);
                for cloud in &clouds.all {
                    let look = rendom_look::dust_of(scene, &cloud.look, &state)?;
                    let Some(look) = look else { continue };
                    let params = PointParams {
                        eye: camera.pos,
                        first: cloud.first,
                        right: wide,
                        count: cloud.mover.rows(),
                        forward,
                        grown: look.size,
                        up: high,
                        pixel: camera.pixel_size(1.0, size[1]),
                        colour: scale(look.colour, 0.5 * look.bright + look.glow),
                        unused: 0,
                        aside: [wide, high].map(|way| dot(middle, way) / dot(way, way)),
                        size,
                    };
                    passes
                        .pass("points", kernel)
                        .constants("params", &params)
                        .read("rest", rest)
                        .read("now", now)
                        .read("hits", hits)
                        .update("dots", dots)
                        .threads([params.count, 1, 1]);
                }
            }
            let params = ShadeParams {
                light,
                colours: self.colours.len() as u32,
                forward,
                sample,
                size,
                samples,
                pixel: camera.pixel_size(1.0, size[1]),
            };
            let mut pass = passes
                .pass("shade", &self.shade)
                .constants("params", &params)
                .read("rays", rays)
                .read("hits", hits)
                .read("colours", colours)
                .read("dots", dots)
                .update("sum", sum)
                .update("picture", picture);
            if let (Some(bands), Some(shade)) = (bands, shade) {
                pass = pass.read("bands", bands).read("before_light", shade);
            }
            pass.threads([size[0], size[1], 1]);
        }
        let asked = self.geometry.end(&mut passes);
        let layers = Layers {
            colour: (!self.picture_only).then(|| passes.read_back(sum)),
            picture: self.pack_out.emit(&mut passes, picture, size)?,
            ids: (!self.picture_only).then(|| passes.read_back(ids)),
            depth: (!self.picture_only).then(|| passes.read_back(depth)),
        };
        let mut metadata = FrameMetadata::new(frame);
        metadata.tick = Some(open.0);
        metadata.frame_rate = Some(time.rate.parts());
        metadata.seed = Some(scene.seed);
        metadata.samples = Some(samples);
        metadata.shot = Some(state.shot.to_string());
        Ok(Started {
            frame: self.runner.start(passes).map_err(of_card)?,
            metadata,
            layers,
            asked,
        })
    }

    pub(crate) fn finish_gpu_image(
        &mut self,
        started: Started,
    ) -> Result<(rendom_gpu::Image, rendom_graph::Report), Error> {
        let done = self.runner.finish(started.frame).map_err(of_card)?;
        if let Some(asked) = started.asked {
            let _ = self.geometry.finish(&done, asked)?;
        }
        Ok((take_gpu_image(started.layers.picture)?, done.report))
    }

    pub(crate) fn finish_rgba8(
        &mut self,
        started: Started,
        out: &mut Vec<u8>,
    ) -> Result<rendom_graph::Report, Error> {
        let done = self.runner.finish(started.frame).map_err(of_card)?;
        if let Some(asked) = started.asked {
            let _ = self.geometry.finish(&done, asked)?;
        }
        copy_rgba8_readback(&done, started.layers.picture, self.quality.size, out)?;
        Ok(done.report)
    }

    pub(crate) fn finish(&mut self, started: Started) -> Result<Drawn, Error> {
        let done = self.runner.finish(started.frame).map_err(of_card)?;
        let rays = match started.asked {
            Some(asked) => self.geometry.finish(&done, asked)?,
            None => rendom_geometry::Counts::default(),
        };
        let (frame, picture) = pack(&done, started.layers, started.metadata, self.quality.size)?;
        Ok(Drawn {
            frame,
            picture,
            report: done.report,
            rays,
            remembered: Remembered::default(),
            focus_off: None,
        })
    }
}
