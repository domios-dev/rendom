//! Points as lit grains in the air: dust, snow, sparks, spray, embers.
//!
//! The grains of a frame are lit once ([`Dust::light`]): by the lamps, the sky and the fog of the scene, with one
//! shadow ray each, which the caller lets the geometry answer. Then they are drawn into the first [`samples`] samples
//! of the frame against what these see ([`Dust::draw`]), each as a soft disc or as a stroke along its way to the next
//! sample, and last their mean is added to the light of the frame ([`Dust::add`]).
//!
//! - **Steady.** The light of a grain is shared out so that the shares of its pixels are one together, wherever it lies
//!   between them, and it asks the same lamp in every frame. So a resting grain does not flash while the camera moves.
//! - **Order.** Light is summed in whole numbers, so the order in which the card finishes its threads changes no bit.
//!   Grains only add light and are not sorted.
//! - **Water.** A second pass draws them through a level mirror; [`Mirror`] keeps, between two reflections, which place
//!   of this image each pixel of the water sees. In glass and in bent mirrors grains are missing.
//! - This crate does not know how points move, nor what a scene is: it gets buffers and numbers.

use bytemuck::NoUninit;
use rendom_core::math::Vec3;
use rendom_core::{Camera, Error, PointNow, Ray};
use rendom_gpu::{Filter, Kernel};
use rendom_graph::{BufferId, Graph, Id, ImageId, PassBuilder};
use rendom_shader::ShaderSource;

/// The folder with this crate's shaders.
/// `rendom_shader` knows this name; the files lie in the program.
pub const SLANG_FOLDER: &str = "<rendom>/dust";

/// Bytes of `Grain` and `Mirrored` in slang/.
const GRAIN: u64 = 32;
const MIRRORED: u64 = 16;
/// Shadow rays in a row of the "picture" they are asked in.
const ROW: u32 = 2048;

/// How many samples of a frame draw grains: the first 8, or 4, 2, 1 of a rougher one. Their moments divide the open
/// shutter evenly, so the strokes between them join without a gap; and every pixel has a ray in each of them.
pub fn samples(rounds: u32) -> u32 {
    if rounds < 8 {
        1 << rounds.max(1).ilog2()
    } else {
        8
    }
}

/// How the grains of one object look at a moment, and where they lie. The same fields as in slang/grain.slang.
#[repr(C)]
#[derive(Clone, Copy, Debug, NoUninit)]
pub struct Values {
    /// Linear, multiplies the colour of each grain.
    pub colour: Vec3,
    /// Its square multiplies the light it throws back.
    pub bright: f32,
    /// Multiplies the radius.
    pub size: f32,
    /// Its square is the light of its own.
    pub glow: f32,
    /// How much of the disc is its soft edge, 0 to 1.
    pub soft: f32,
    /// Length of its stroke, against the way it goes while the shutter is open.
    pub streak: f32,
    /// How much more light goes on than back, -1 to 1.
    pub forward: f32,
    /// Nearer than this, in metres, grains fade out.
    pub near: f32,
    /// Share of it that water shows.
    pub mirror: f32,
    /// Its first row in the joined buffers.
    pub first: u32,
    /// Number of grains.
    pub count: u32,
    /// 0: a grain that shrinks gets smaller, 1: it stays as wide as at rest and gets fainter.
    pub thin: f32,
    /// Projected radius in pixels at which the grain has faded away.
    pub screen_radius: f32,
    pub padding: u32,
}

/// `View` in slang/grain.slang.
#[repr(C)]
#[derive(Clone, Copy, NoUninit)]
struct View {
    eye: Vec3,
    lens: f32,
    right: Vec3,
    focus: f32,
    middle: Vec3,
    pixel: f32,
    up: Vec3,
    unused: u32,
}

impl View {
    fn new(camera: &Camera, size: [u32; 2]) -> Self {
        let [right, middle, up] = camera.frame(size[0] as f32 / size[1] as f32);
        Self {
            eye: camera.pos,
            lens: 0.5 * camera.aperture,
            right,
            focus: camera.focus,
            middle,
            pixel: camera.pixel_size(1.0, size[1]),
            up,
            unused: 0,
        }
    }
}

/// The lamps and the air of a sample, as `rendom-look` has made them. `frame` is its `LookFrame`.
#[derive(Clone, Copy)]
pub struct Lights<F> {
    pub frame: F,
    pub stage: BufferId,
    pub fog_wind: Option<(ImageId, [[f32; 4]; 3])>,
    pub spots: BufferId,
    pub lamps: BufferId,
    pub briefs: BufferId,
    pub clusters: BufferId,
}

/// Level water in which grains are seen.
#[derive(Clone, Copy, Debug)]
pub struct Water {
    /// The object, as in a `Hit`.
    pub object: u32,
    /// Its height.
    pub level: f32,
    /// The middle of the grains that are always there: how far away most of them are.
    pub middle: Vec3,
}

/// What the light passes know between two reflections; `rendom-look` hands it out.
#[derive(Clone, Copy)]
pub struct Between<F> {
    /// As in [`Lights`].
    pub frame: F,
    /// Hits of the camera's rays.
    pub hits: BufferId,
    /// Hits of the rays that go on from there.
    pub next: BufferId,
    /// These rays.
    pub rays: BufferId,
    /// `Path` of the look.
    pub paths: BufferId,
    /// Fog before the first hit.
    pub veil: BufferId,
}

/// Which place of the mirror image each pixel of the water sees in one sample.
#[derive(Clone, Copy)]
pub struct Mirror(BufferId);

/// The question that the geometry answers for all grains, and their light until then.
#[derive(Clone, Copy)]
pub struct Asked {
    /// One `Ray` for each place of the picture `size`; a grain has that of its row, the others have length 0.
    pub rays: BufferId,
    /// Shape of this picture.
    pub size: [u32; 2],
    grains: BufferId,
}

/// The lit grains of a frame.
#[derive(Clone, Copy)]
pub struct Lit {
    grains: BufferId,
    free: BufferId,
    rest: BufferId,
}

/// A sum over the samples of a frame.
#[derive(Clone, Copy)]
struct Sum {
    low: BufferId,
    high: BufferId,
}

/// The dust of a frame: seen directly, and in the water if there is any.
#[derive(Clone, Copy)]
pub struct Sums {
    direct: Sum,
    water: Option<Sum>,
}

impl Sums {
    /// Empty ones.
    pub fn new(g: &mut Graph, size: [u32; 2], water: bool) -> Self {
        Self {
            direct: Sum::new(g, size),
            water: water.then(|| Sum::new(g, size)),
        }
    }
}

/// One sample.
#[derive(Clone, Copy)]
pub struct Sample<'a, F> {
    /// As in [`Lights`].
    pub frame: F,
    /// The camera at its moment, and where the stroke ends.
    pub cameras: [&'a Camera; 2],
    /// `PointNow` of all rows at both.
    pub points: [BufferId; 2],
    /// Both moments as shares of the open shutter.
    pub shutter: [f32; 2],
    /// Hits of the camera's rays.
    pub hits: BufferId,
    /// The memory of the look, if this sample reads from it: such pixels have no hit.
    pub memory: Option<BufferId>,
    /// The water and what its pixels see.
    pub water: Option<(Water, Mirror)>,
}

#[repr(C)]
#[derive(Clone, Copy, NoUninit)]
struct LitParams {
    values: Values,
    water: f32,
    has_water: u32,
}

#[repr(C)]
#[derive(Clone, Copy, NoUninit)]
struct SplatParams {
    open: View,
    close: View,
    values: Values,
    size: [u32; 2],
    begins: f32,
    ends: f32,
    water: f32,
}

#[repr(C)]
#[derive(Clone, Copy, NoUninit)]
struct KeepParams {
    view: View,
    size: [u32; 2],
    object: u32,
    water: f32,
    middle: Vec3,
}

#[repr(C)]
#[derive(Clone, Copy, NoUninit)]
struct Whole {
    size: [u32; 2],
    share: f32,
}

/// Direct grain lighting and drawing against Fast's resolved visibility.
pub struct RasterDust {
    lit: Kernel,
    splat: Kernel,
}

/// The resolved front surface and the additional surfaces at mixed-coverage pixels.
pub struct RasterDepth {
    pub hits: BufferId,
    pub edge_hits: BufferId,
    pub msaa_meta: BufferId,
}

/// The shaders.
pub struct Dust {
    lit: Kernel,
    depth: Kernel,
    keep: Kernel,
    /// Seen directly, and in the water.
    splat: [Kernel; 2],
    water: Kernel,
    /// Into the light, and into that which came by way of a mirror.
    total: [Kernel; 2],
}

/// Binds what the shader uses; the compiler drops the rest.
struct Bind<'g, 'k> {
    pass: PassBuilder<'g>,
    kernel: &'k Kernel,
}

impl<'g, 'k> Bind<'g, 'k> {
    fn fog_wind(mut self, grid: Option<(ImageId, [[f32; 4]; 3])>) -> Self {
        if let Some((image, words)) = grid.filter(|_| self.kernel.layout().param("fogMotion").is_some()) {
            self.pass = self.pass.constants("fogWindMap", &words)
                .read("fogMotion", image).sampler("fogMotionSampler", Filter::Linear);
        }
        self
    }
    #[track_caller]
    fn new(g: &'g mut Graph, name: &str, kernel: &'k Kernel) -> Self {
        let pass = g.pass(name, kernel);
        Self { pass, kernel }
    }
    fn wants(&self, name: &str) -> bool {
        self.kernel.layout().param(name).is_some()
    }
    fn constants<T: NoUninit>(mut self, name: &str, value: &T) -> Self {
        if self.wants(name) {
            self.pass = self.pass.constants(name, value);
        }
        self
    }
    fn read(mut self, name: &str, id: impl Into<Id>) -> Self {
        if self.wants(name) {
            self.pass = self.pass.read(name, id);
        }
        self
    }
    fn write(mut self, name: &str, id: impl Into<Id>) -> Self {
        self.pass = self.pass.write(name, id);
        self
    }
    fn update(mut self, name: &str, id: impl Into<Id>) -> Self {
        self.pass = self.pass.update(name, id);
        self
    }
    fn threads(self, size: [u32; 2]) {
        self.pass.threads([size[0], size[1], 1]);
    }
}

impl Sum {
    /// An empty one.
    fn new(g: &mut Graph, size: [u32; 2]) -> Self {
        let bytes = 12 * u64::from(size[0]) * u64::from(size[1]);
        let sum = Self {
            low: g.temp_buffer("sum of dust", bytes),
            high: g.temp_buffer("sum of dust, above", bytes),
        };
        g.fill(sum.low, 0);
        g.fill(sum.high, 0);
        sum
    }
}

fn source(file: &str, look: impl Fn(ShaderSource) -> ShaderSource) -> ShaderSource {
    let source = ShaderSource::file(format!("{SLANG_FOLDER}/{file}.slang"));
    look(source.include_dir(SLANG_FOLDER))
}

impl RasterDust {
    /// Compiles just the kernels used by the raster path.
    pub fn new(
        look: impl Fn(ShaderSource) -> ShaderSource,
        mut compile: impl FnMut(&ShaderSource) -> Result<Kernel, Error>,
    ) -> Result<Self, Error> {
        Ok(Self {
            lit: compile(&source("lit", &look))?,
            splat: compile(&source("splat", look).define("RASTER_DEPTH", 1))?,
        })
    }

    /// Asks one shadow ray per lit grain.
    pub fn light<F: NoUninit>(
        &self,
        g: &mut Graph,
        lights: &Lights<F>,
        objects: &[Values],
        rest: BufferId,
        now: BufferId,
        rows: u32,
    ) -> Asked {
        light(&self.lit, g, lights, objects, rest, now, rows, None)
    }

    /// Draws the grains and returns the two integer words of the RGB sum for the composite.
    pub fn draw<F>(
        &self,
        g: &mut Graph,
        sample: &Sample<F>,
        objects: &[Values],
        lit: Lit,
        size: [u32; 2],
        depth: &RasterDepth,
    ) -> [BufferId; 2] {
        let sum = Sum::new(g, size);
        splat(
            g,
            sample,
            objects,
            lit,
            sum,
            size,
            &self.splat,
            "dust.draw",
            &[
                ("depth_hits", depth.hits),
                ("depth_edges", depth.edge_hits),
                ("depth_meta", depth.msaa_meta),
            ],
        );
        [sum.low, sum.high]
    }
}

impl Dust {
    /// Compiles the shaders. `look` adds to a source what the shaders of `rendom-look` need to be included.
    pub fn new(
        look: impl Fn(ShaderSource) -> ShaderSource,
        mut compile: impl FnMut(&ShaderSource) -> Result<Kernel, Error>,
    ) -> Result<Self, Error> {
        let source = |file| source(file, &look);
        Ok(Self {
            lit: compile(&source("lit"))?,
            depth: compile(&source("depth"))?,
            keep: compile(&source("keep"))?,
            splat: [
                compile(&source("splat").define("MIRROR", 0))?,
                compile(&source("splat").define("MIRROR", 1))?,
            ],
            water: compile(&source("water"))?,
            total: [
                compile(&source("total").define("PARTLY", 0))?,
                compile(&source("total").define("PARTLY", 1))?,
            ],
        })
    }

    /// The light of all grains at the opening of the shutter, and the shadow ray of each. `rest` and `now` hold
    /// `PointRest` and `PointNow` of all `rows`.
    #[allow(clippy::too_many_arguments)]
    pub fn light<F: NoUninit>(
        &self,
        g: &mut Graph,
        lights: &Lights<F>,
        objects: &[Values],
        rest: BufferId,
        now: BufferId,
        rows: u32,
        water: Option<Water>,
    ) -> Asked {
        light(&self.lit, g, lights, objects, rest, now, rows, water)
    }

    /// Joins the question with its answer: one `uint` for each ray, 1 free. `rest` holds the grains at rest.
    pub fn lit(asked: Asked, free: BufferId, rest: BufferId) -> Lit {
        Lit {
            grains: asked.grains,
            free,
            rest,
        }
    }

    /// Keeps what the pixels of the water see, before the next reflection writes over it.
    pub fn keep<F: NoUninit>(
        &self,
        g: &mut Graph,
        between: &Between<F>,
        water: &Water,
        camera: &Camera,
        size: [u32; 2],
    ) -> Mirror {
        let bytes = MIRRORED * u64::from(size[0]) * u64::from(size[1]);
        let kept = g.temp_buffer("what water sees", bytes);
        let params = KeepParams {
            view: View::new(camera, size),
            size,
            object: water.object,
            water: water.level,
            middle: water.middle,
        };
        Bind::new(g, "dust.keep", &self.keep)
            .constants("frame", &between.frame)
            .constants("keep", &params)
            .read("hits", between.hits)
            .read("next", between.next)
            .read("rays", between.rays)
            .read("paths", between.paths)
            .read("veil", between.veil)
            .write("kept", kept)
            .threads(size);
        Mirror(kept)
    }

    /// Draws all grains into one sample.
    pub fn draw<F: NoUninit>(
        &self,
        g: &mut Graph,
        sample: &Sample<F>,
        objects: &[Values],
        lit: Lit,
        sums: Sums,
        size: [u32; 2],
    ) {
        let depth = g.temp_buffer("depth for dust", 4 * u64::from(size[0]) * u64::from(size[1]));
        Bind::new(g, "dust.depth", &self.depth)
            .constants("frame", &sample.frame)
            .constants(
                "depths",
                &[size[0], size[1], u32::from(sample.memory.is_some())],
            )
            .read("hits", sample.hits)
            // it has to be there; without a memory nobody reads it
            .read("memory", sample.memory.unwrap_or(sample.hits))
            .write("depth", depth)
            .threads(size);
        splat(
            g,
            sample,
            objects,
            lit,
            sums.direct,
            size,
            &self.splat[0],
            "dust.draw",
            &[("depth", depth)],
        );
        let (Some((water, Mirror(kept))), Some(sum)) = (sample.water, sums.water) else {
            return;
        };
        let camera = sample.cameras[0];
        if camera.pos[2] <= water.level {
            return;
        }
        let image = Sum::new(g, size);
        splat(
            g,
            sample,
            objects,
            lit,
            image,
            size,
            &self.splat[1],
            "dust.draw in water",
            &[("kept", kept)],
        );
        Bind::new(g, "dust.water", &self.water)
            .constants("whole", &Whole { size, share: 1.0 })
            .read("kept", kept)
            .read("image_low", image.low)
            .read("image_high", image.high)
            .update("low", sum.low)
            .update("high", sum.high)
            .threads(size);
    }

    /// Adds the mean of so many `samples` to `light`, the sum over `rounds` rounds: `float3` for each pixel. `mirrored`:
    /// the part of it that came by way of a mirror, `float4`, if somebody asks for it.
    #[allow(clippy::too_many_arguments)]
    pub fn add(
        &self,
        g: &mut Graph,
        sums: Sums,
        samples: u32,
        light: BufferId,
        mirrored: Option<BufferId>,
        rounds: u32,
        size: [u32; 2],
    ) {
        let share = rounds as f32 / samples as f32;
        let mut add = |from: Sum, kernel: &Kernel, to: BufferId| {
            Bind::new(g, "dust.add", kernel)
                .constants("whole", &Whole { size, share })
                .read("low", from.low)
                .read("high", from.high)
                .update("sum", to)
                .threads(size);
        };
        add(sums.direct, &self.total[0], light);
        if let Some(water) = sums.water {
            add(water, &self.total[0], light);
            if let Some(mirrored) = mirrored {
                add(water, &self.total[1], mirrored);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn light<F: NoUninit>(
    kernel: &Kernel,
    g: &mut Graph,
    lights: &Lights<F>,
    objects: &[Values],
    rest: BufferId,
    now: BufferId,
    rows: u32,
    water: Option<Water>,
) -> Asked {
    let size = [ROW, rows.div_ceil(ROW).max(1)];
    let places = u64::from(size[0]) * u64::from(size[1]);
    let rays = g.temp_buffer("rays of grains", size_of::<Ray>() as u64 * places);
    let grains = g.temp_buffer("light of grains", GRAIN * u64::from(rows));
    g.fill(rays, 0);
    g.fill(grains, 0);
    for values in objects.iter().filter(|o| o.count > 0) {
        let params = LitParams {
            values: *values,
            water: water.map_or(0.0, |w| w.level),
            has_water: u32::from(water.is_some()),
        };
        Bind::new(g, "dust.light", kernel)
            .constants("frame", &lights.frame)
            .fog_wind(lights.fog_wind)
            .constants("lit", &params)
            .read("stage", lights.stage)
            .read("spots", lights.spots)
            .read("lamps", lights.lamps)
            .read("briefs", lights.briefs)
            .read("clusters", lights.clusters)
            .read("rest", rest)
            .read("now", now)
            .update("asked", rays)
            .update("grains", grains)
            .threads([values.count, 1]);
    }
    Asked { rays, size, grains }
}

#[allow(clippy::too_many_arguments)]
fn splat<F>(
    g: &mut Graph,
    sample: &Sample<F>,
    objects: &[Values],
    lit: Lit,
    sum: Sum,
    size: [u32; 2],
    kernel: &Kernel,
    name: &str,
    depth: &[(&str, BufferId)],
) {
    let [open, close] = sample.cameras.map(|camera| View::new(camera, size));
    let [begins, ends] = sample.shutter;
    for values in objects.iter().filter(|o| o.count > 0) {
        let params = SplatParams {
            open,
            close,
            values: *values,
            size,
            begins,
            ends,
            water: sample.water.map_or(0.0, |(water, _)| water.level),
        };
        let mut pass = Bind::new(g, name, kernel)
            .constants("splat", &params)
            .read("before", sample.points[0]);
        pass = pass
            .read("after", sample.points[1])
            .read("grains", lit.grains)
            .read("free", lit.free)
            .read("rest", lit.rest);
        for &(binding, buffer) in depth {
            pass = pass.read(binding, buffer);
        }
        pass.update("low", sum.low)
            .update("high", sum.high)
            .threads([values.count, 1]);
    }
}

/// Bytes of the state of a grain at one moment.
pub const NOW_BYTES: u64 = size_of::<PointNow>() as u64;
