//! The passes of the look, in the order of `docs/ARCHITECTURE.md`, section 8.

use crate::SLANG_FOLDER;
use crate::clusters::{Cluster, clusters};
use crate::kinds::{self, Block, LookStage, Own};
use crate::screen::{Pictures, Screen, screens};
use crate::ground::{ground_of, GroundCarrier};
use bytemuck::{NoUninit, Pod, Zeroable};
use rendom_core::math::{Turn, Vec3, add, dot, mix, rotate};
use rendom_core::{
    Error, Failure, Name, PieceNow, PieceRest, Ray, Strikes, TICKS_PER_SECOND, Tick,
};
use rendom_gpu::{Buffer, Format, ImageDesc, Kernel};
use rendom_graph::{BufferId, Graph, Id, ImageId, PassBuilder};
use rendom_motion::card_air::{FogAir, FogGrid};
use rendom_scene::{FrameState, Look as SceneLook, Object, Scene};
use rendom_shader::ShaderSource;
use rendom_shading::params;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The module `names` for one shader file, and for one look the places of its values. The last path is the folder of the
/// film.
pub type Names = fn(&Scene, Option<&SceneLook>, &Path, &Path) -> Result<Module, Error>;
/// The numbers of `film_values` at one moment, never none.
pub type Numbers = Arc<dyn Fn(&FrameState, Option<&SceneLook>) -> Vec<f32> + Send + Sync>;

/// What [`Names`] writes for a file: both parts belong together, because the text holds the places of the numbers.
#[derive(Clone)]
pub struct Module {
    /// The text of `names.slang` (shared via `Arc<str>` so cached modules avoid megabyte string clones).
    pub text: Arc<str>,
    /// Fills the buffer behind it.
    pub numbers: Numbers,
}

/// Makes the kernels of these shaders, in their order; the caller keeps what is compiled already.
pub type Compile<'c> = &'c mut dyn FnMut(&[ShaderSource]) -> Result<Vec<Kernel>, Error>;

/// What the look needs to know of a film.
#[derive(Clone, Copy)]
pub struct Film<'a> {
    /// The scene; its `looks` are the values.
    pub scene: &'a Scene,
    /// When things happen, for panes that move.
    pub strikes: &'a Strikes,
    /// The folder of the scene file; the film's shaders are named relative to it.
    pub folder: &'a Path,
    /// Writes the module `names`.
    pub names: Names,
    /// Ready film when built by the renderer.
    pub resolved: Option<rendom_scene::Film<'a>>,
}

/// Who answers rays. The buffers hold the records of `rendom-core`.
pub trait Rays {
    /// One `Hit` for each `Ray` of a picture, row by row. `mirror`: the rays come from a mirror,
    /// not from the camera, and so they meet other objects (`"seen"` in the scene).
    fn trace(&self, g: &mut Graph, rays: BufferId, size: [u32; 2], mirror: bool) -> BufferId;
    /// One `u32` for each of `count` rays: 1 free, 0 blocked. A ray of length 0 is free.
    fn shadow(&self, g: &mut Graph, rays: BufferId, count: u32) -> BufferId;
    /// The same question, but only pieces that light does not notice stand in the way (`"casts": false` in the scene).
    fn unlit(&self, g: &mut Graph, rays: BufferId, count: u32) -> BufferId;
    /// Which triangle of a mesh each of these hits lies on, for a film that [`asks_for_skins`].
    fn skins(&self, _hits: BufferId) -> Option<BufferId> {
        None
    }
    /// The buffers of rendom-core's mesh.slang at this moment, with `mesh_triangles` and `mesh_corners`.
    fn meshes(&self) -> Vec<(&'static str, BufferId)> {
        Vec::new()
    }
    /// Called when the first reflection has been traced and before it is lit: whoever draws something else into mirrors
    /// takes here what the later passes write over.
    fn between(&self, _: &mut Graph, _: Between) {}
}

/// What is known between the light of the first hits and that of the first reflection.
#[derive(Clone, Copy)]
pub struct Between {
    /// The constants of all passes.
    pub frame: LookFrame,
    /// Hits of the camera's rays.
    pub hits: BufferId,
    /// Hits of the rays that go on from there.
    pub next: BufferId,
    /// These rays; length 0: the path has ended.
    pub rays: BufferId,
    /// `Path` in slang/look.slang.
    pub paths: BufferId,
    /// The fog before the first hits, if it is not in the paths: `w` is the share it lets through.
    pub veil: BufferId,
}

/// The lamps, the sky and the fog of a sample, for others that are lit by them, such as dust. The records are those of
/// slang/look.slang.
#[derive(Clone, Copy)]
pub struct Lights {
    /// The constants of all passes.
    pub frame: LookFrame,
    /// `LookStage`.
    pub stage: BufferId,
    /// World-space wind displacement shared by the fog and the grains it dims.
    pub fog_wind: Option<FogGrid>,
    /// `Spot`.
    pub spots: BufferId,
    /// `Lamp`.
    pub lamps: BufferId,
    /// `Brief`.
    pub briefs: BufferId,
    /// `Cluster`.
    pub clusters: BufferId,
}

/// Lets a shader of another crate include the files of slang/.
pub fn with_library(mut source: ShaderSource) -> ShaderSource {
    source = source
        .include_dir(rendom_core::SLANG_FOLDER)
        .include_dir(SLANG_FOLDER)
        .with_file("look_params.slang", own_params());
    for (name, text) in rendom_shading::slang_files() {
        source = source.with_file(name, text);
    }
    source
}

/// The text of the structs `Own` and `LookStage`.
fn own_params() -> String {
    let own = params::slang_file::<Own>("LOOK_OWN");
    // both sets are made of the same structs, so the second gives only its own
    let stage = params::slang_file::<LookStage>("LOOK_STAGE");
    let stage = stage
        .split("struct LookStage")
        .nth(1)
        .map(|body| format!("struct LookStage{}", body.replace("#endif", "")))
        .unwrap_or_default();
    own.replace("#endif", &format!("{stage}\n#endif"))
}

/// One sample of a frame.
#[derive(Clone, Copy)]
pub struct Moment<'a> {
    /// Camera and tracks at this very tick.
    pub state: &'a FrameState,
    /// World-space positions supplied by hanging prop geometry.
    pub hanging_lights: Option<&'a BTreeMap<Name, Vec3>>,
    /// The tick as the card counts.
    pub tick: i32,
    /// Number of the frame.
    pub frame: u32,
    /// Number of the sample.
    pub sample: u32,
    /// Width and height of the picture in pixels.
    pub size: [u32; 2],
    /// Values of the film for single pieces at this moment, one for each row, under the names of their buffers in the
    /// module `names`. Those of [`Look::piece_values`] have to be there; others do no harm.
    pub pieces: &'a [(String, BufferId)],
    /// The pictures that screens show in this frame.
    pub pictures: Pictures<'a>,
}

/// Bytes a memory takes for each pixel of one sample: `Remembered` in slang/look.slang.
pub const MEMORY_BYTES: u64 = 16;

/// What a sample does with the light of a frame before it. The picture is the same to the bit in all three cases.
/// Whoever says `Read` has proof that nothing the light depends on has changed since `Store`.
#[derive(Clone, Copy, Debug, Default)]
pub enum Memory {
    /// Everything is calculated and nothing kept.
    #[default]
    Off,
    /// Everything is calculated; what does not run with the time is kept here.
    Store(BufferId),
    /// Only the rest is calculated; a pixel whose tile took no sample so far is filled in. [`Seen::hits`] and
    /// [`Seen::share`] then hold the rest alone.
    Read(BufferId),
}

/// What a sample leaves behind.
#[derive(Clone, Copy)]
pub struct Seen {
    /// Its light: `float3` for each pixel, linear.
    pub light: BufferId,
    /// How much light arrives at what the camera sees, `float` for each pixel: see [`Finished::share`].
    pub share: BufferId,
    /// The hits of the camera's rays, for the layers and for dust.
    pub hits: BufferId,
    /// What has lit it.
    pub lights: Lights,
    /// What the fog did before these hits; only when the film has a last pass of its own.
    pub(crate) fog: Option<BufferId>,
    pub(crate) shown: BufferId,
    pub(crate) named: BufferId,
    pub(crate) objects: u32,
    bounced: BufferId,
    dull: BufferId,
    front: BufferId,
    hidden: BufferId,
    shone: BufferId,
}

/// The finished frame.
#[derive(Clone, Copy)]
pub struct Finished {
    /// The mean of all samples: `float3` for each pixel, linear, before tone curve and grain.
    pub linear: BufferId,
    /// The picture: `float3` for each pixel, 0 to 1, as sRGB numbers of a PNG.
    pub picture: BufferId,
    /// The share of light at what the camera sees, `float` for each pixel, 0 to 1, without the colour of
    /// the thing: 1 is as bright as the strongest lamp makes a face turned to it, 0 is deep shadow or sky.
    /// For a last pass that draws hard shapes, halftone or outlines over the same scene.
    pub share: BufferId,
}

/// The sums over the samples of a frame, filled by [`Look::add`].
#[derive(Clone, Copy)]
pub struct Sums {
    /// Of the light, for others that add to it, such as dust: `float3` for each pixel.
    pub light: BufferId,
    share: BufferId,
    moments: BufferId,
    /// In the place of sums that this frame does not need.
    nobody: [BufferId; 3],
    rounds: u32,
    /// Where the samples after the first ones go; none: every pixel has one in each round.
    plan: Option<Plan>,
    soft: Option<Soft>,
    calm: Option<Calm>,
    /// The sum for slang/shade.slang, when the fog has shafts.
    shafts: Option<[BufferId; 2]>,
    /// If `focus` was asked for but disabled by a style or kept light, why.
    focus_off: Option<&'static str>,
}

/// The sum for slang/calm.slang.
#[derive(Clone, Copy)]
struct Calm {
    share: f32,
    mirrored: BufferId,
}

/// Sums for slang/soften.slang.
#[derive(Clone, Copy)]
struct Soft {
    share: f32,
    bounced: BufferId,
    tint: BufferId,
    place: BufferId,
    normal: BufferId,
}

#[derive(Clone, Copy)]
struct Plan {
    tile: [u32; 2],
    first: u32,
    base_extra: u32,
    max_extra: u32,
    focus: f32,
    starts: BufferId,
    marks: BufferId,
}

impl Sums {
    /// Empty sums for a picture of this size and so many samples, all pixels alike. See [`Look::sums`].
    pub fn new(g: &mut Graph, size: [u32; 2], samples: u32) -> Self {
        let pixels = u64::from(size[0] * size[1]);
        Self {
            light: g.temp_buffer("sum", 12 * pixels),
            share: g.temp_buffer("sum of shares", 4 * pixels),
            moments: g.temp_buffer("moments", 8 * pixels),
            nobody: [0, 1, 2].map(|_| g.temp_buffer("nothing", 16)),
            rounds: samples,
            plan: None,
            soft: None,
            calm: None,
            shafts: None,
            focus_off: None,
        }
    }

    /// The part of [`Sums::light`] that came by way of a mirror, `float4` for each pixel, if [`Look::finish`] is to
    /// spread its single bright dots. Whoever adds such light adds it here as well.
    pub fn mirrored(&self) -> Option<BufferId> {
        self.calm.map(|calm| calm.mirrored)
    }

    /// How many rounds of [`Look::sample`] and [`Look::add`] the frame takes, and the `samples` for [`Look::finish`].
    pub fn rounds(&self) -> u32 {
        self.rounds
    }

    /// If `focus` was requested by the scene or `speed auto` but turned off (by a style or kept light), why.
    pub fn focus_off(&self) -> Option<&'static str> {
        self.focus_off
    }
}

/// The same fields as `LookFrame` in slang/look.slang.
#[repr(C)]
#[derive(Clone, Copy, NoUninit)]
pub struct LookFrame {
    eye: Vec3,
    lens: f32,
    right: Vec3,
    focus: f32,
    middle: Vec3,
    pixel: f32,
    up: Vec3,
    sample: u32,
    size: [u32; 2],
    seed: [u32; 2],
    tick: i32,
    frame: u32,
    time: f32,
    bounce: u32,
    bounces: u32,
    pub objects: u32,
    lamps: u32,
    spots: u32,
    places: u32,
    place_key: u32,
    place_rim: u32,
    place_lamp: u32,
    place_spot: u32,
    place_beam: u32,
    strongest: f32,
    kept_frame: u32,
    kept_time: f32,
    kept_tick: i32,
    memory: u32,
    clusters: u32,
    baked: u32,
    dawn: f32,
    keeps_water: u32,
    splits: u32,
    unlit: u32,
    covers: u32,
    tile_x: u32,
    tile_y: u32,
    softens: u32,
    calms: u32,
    place_shaft: u32,
    shapes: u32,
    shafts: u32,
    half_air: u32,
}

/// Samples for each cell of a bake.
pub const BAKE_SAMPLES: u32 = 32;
/// Size of a pixel one metre away, for the paths of a bake: that of a common lens. A camera has no say in a bake.
const BAKE_PIXEL: f32 = 4e-4;
/// Cells in a row of the "picture" they are calculated in.
const BAKE_ROW: u32 = 2048;

/// Width and height of a picture that has a place for so many cells.
pub fn bake_size(cells: u32) -> [u32; 2] {
    [BAKE_ROW, cells.div_ceil(BAKE_ROW).max(1)]
}

/// The cells of a bake: the numbers of [`first_cells`](crate::first_cells) on the card.
#[derive(Clone, Copy, Debug)]
pub struct BakedCells {
    /// One `u32` for each row of pieces, and one more.
    pub first: BufferId,
    /// Rows of pieces.
    pub rows: u32,
    /// All cells.
    pub count: u32,
}

/// Light that [`Look::bake`] has made, for [`Look::sample_with`].
#[derive(Clone, Copy, Debug)]
pub struct Baked {
    /// As in [`BakedCells`].
    pub first: BufferId,
    /// `float3` for each cell, and behind them, if `dawn` is true, for each cell once more.
    pub light: BufferId,
    /// Number of cells.
    pub cells: u32,
    /// The first half was made at dawn 0 and the second at dawn 1.
    pub dawn: bool,
}

/// The buffers along the paths of one sample.
#[derive(Clone, Copy)]
struct Walk {
    rays: BufferId,
    paths: BufferId,
    light: BufferId,
    share: BufferId,
    veil: BufferId,
    rest: BufferId,
    known: BufferId,
    bare: BufferId,
    slots: BufferId,
    bounced: BufferId,
    dull: BufferId,
    front: BufferId,
    hidden: BufferId,
    shone: BufferId,
    bake_first: BufferId,
    baked: BufferId,
    lamps: BufferId,
    briefs: BufferId,
    clusters: BufferId,
}

/// What the paths of a sample have met.
struct Met {
    /// For the first rays and for each reflection.
    hits: Vec<BufferId>,
    /// Primary hit surfaces (bounce 0).
    shown: BufferId,
    /// The answers of the first shadow rays.
    free: BufferId,
    fog: Option<BufferId>,
}

const NONE: u32 = u32::MAX;
/// A lamp is a cell of this screen: the same bit in slang/lamps.slang.
const OF_SCREEN: u32 = 1 << 31;
/// Patterns fade where they are finer than a pixel of a picture with so many rows, also when a smaller one is drawn.
/// Otherwise a preview shows other ripples and other splits than the final, and no number of samples repairs that.
pub const DETAIL_ROWS: u32 = 1920;
/// Bytes of `Shown`, `Path`, `Pick`, `Lamp` and `Brief` in slang/look.slang; a test compares them.
const SHOWN: u64 = 56;
const PATH: u64 = 32;
const PICK: u64 = 8;
const LAMP: u64 = 64;
const BRIEF: u64 = 32;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Named {
    object: u32,
    family: u32,
    slot: u32,
    snow: f32,
    unlit: u32,
    /// The first of its parts, counted from 1.
    parts: u32,
    mesh: u32,
}

/// The colours of the files of triangles, as `mesh_skin.slang` reads them.
#[derive(Clone, Default)]
pub struct MeshSkins {
    /// By the names the shaders have for them.
    pub buffers: Vec<(&'static str, Buffer)>,
    /// For each object with parts that have a look of their own: the look of every part, `None`: that of the object.
    pub parts: BTreeMap<Name, Vec<Option<Name>>>,
    /// True when at least one mesh material carries a screen-projected `paint_picture` overpaint layer.
    pub has_overpaint: bool,
}

/// Does anything in this scene look as the parts of its mesh say, or may a function of the film ask what they say? Then the geometry has to tell which triangle was met.
pub fn asks_for_skins(scene: &Scene) -> bool {
    let kind = |name: &Name| scene.looks.get(name).map(|look| look.kind.as_str());
    let asks = |o: &Object| {
        let parts = matches!(&o.build, rendom_scene::Build::Mesh { parts, .. } if !parts.is_empty());
        let mesh = matches!(&o.build, rendom_scene::Build::Mesh { .. });
        parts || mesh && [Some(rendom_scene::OWN_COLOURS), Some("material.film")].contains(&kind(&o.look))
    };
    scene.objects.iter().chain(scene.model_objects()).any(asks)
}

/// A lamp before its brightness is known: `LampAt` in slang/lamps.slang.
#[repr(C)]
#[derive(Clone, Copy, NoUninit)]
struct LampAt {
    place: Vec3,
    seed: u32,
    turn: Turn,
    size: Vec3,
    pane: u32,
    colour: Vec3,
    index: u32,
    radius: f32,
    cast: f32,
    soft_radius: f32,
    carrier: u32,
}

#[repr(C)]
#[derive(Clone, Copy, NoUninit)]
struct Finish {
    size: [u32; 2],
    small: [u32; 2],
    frame: u32,
    share: f32,
    way: u32,
}

/// `Plan` in slang/plan.slang.
#[repr(C)]
#[derive(Clone, Copy, NoUninit)]
struct PlanStep {
    size: [u32; 2],
    tile: [u32; 2],
    first: u32,
    rounds: u32,
    round: u32,
    base_extra: u32,
    max_extra: u32,
    focus: f32,
}

/// `Add` in slang/add.slang.
#[repr(C)]
#[derive(Clone, Copy, NoUninit)]
struct Adding {
    size: [u32; 2],
    tile: [u32; 2],
    sample: u32,
    samples: u32,
    first: u32,
    softens: f32,
    calms: u32,
    shafts: u32,
}

/// The passes of slang/plan.slang, in their order; the last one runs in every round.
const PLAN_PARTS: [&str; 6] = [
    "NOISE", "AROUND", "ROWS", "BEFORE", "STARTS", "SLOTS",
];

fn tiles(size: [u32; 2], tile: [u32; 2]) -> u64 {
    u64::from(size[0] / tile[0] * (size[1] / tile[1]))
}

impl Plan {
    fn step(&self, size: [u32; 2], samples: u32, round: u32) -> PlanStep {
        PlanStep {
            size,
            tile: self.tile,
            first: self.first,
            rounds: samples - self.first,
            round,
            base_extra: self.base_extra,
            max_extra: self.max_extra,
            focus: self.focus,
        }
    }
}

/// `Soften` in slang/soften.slang.
#[repr(C)]
#[derive(Clone, Copy, NoUninit)]
struct Soften {
    size: [u32; 2],
    far: u32,
    pixel: f32,
    eye: Vec3,
    share: f32,
}

/// `Calm` in slang/calm.slang.
#[repr(C)]
#[derive(Clone, Copy, NoUninit)]
struct Calming {
    size: [u32; 2],
    share: f32,
    samples: u32,
    pixel: f32,
}

/// The passes of slang/calm.slang.
const CALM_PARTS: [&str; 5] = ["SPREAD", "EVEN", "OVER", "ROW", "END"];

/// `Shade` in slang/shade.slang.
#[repr(C)]
#[derive(Clone, Copy, NoUninit)]
struct Shading {
    size: [u32; 2],
    far: u32,
    samples: u32,
    strong: f32,
}

/// The passes of slang/soften.slang.
const SOFTEN_PARTS: [&str; 4] = ["START", "STEP", "END", "DESPECKLE"];

/// So many samples every pixel takes before the plan decides which tiles may stop.
pub const FIRST: u32 = 2;
/// Scenes with dust clouds draw up to 8 point strokes against pixel-order camera hits, so their plan starts after 8.
const FIRST_POINTS: u32 = 8;

/// Tiles of 4 x 4 pixels (or 8 where needed); none for a size that fits neither.
fn tile_of(size: [u32; 2]) -> Option<[u32; 2]> {
    let side = |n: u32| [4, 8].into_iter().find(|t| n.is_multiple_of(*t));
    Some([side(size[0])?, side(size[1])?])
}

/// The families of materials that share a pass. The number is that in slang/look.slang.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Family {
    Plain,
    Stone,
    Water,
    Pane,
    Metal,
    Screen,
    /// The colours of a file of triangles.
    Mesh,
    /// A look of the film with its own shader: place in the list of these looks.
    Film(u32),
}

impl Family {
    fn number(self) -> u32 {
        match self {
            Family::Plain => 0,
            Family::Stone => 1,
            Family::Water => 2,
            Family::Pane => 3,
            Family::Metal => 4,
            Family::Screen => 1000,
            Family::Mesh => 1001,
            Family::Film(i) => 5 + i,
        }
    }
    /// Which part of slang/surface.slang is compiled for it.
    fn part(self) -> u32 {
        match self {
            Family::Film(_) => 5,
            Family::Screen => 6,
            Family::Mesh => 7,
            _ => self.number(),
        }
    }
    fn pass(self) -> &'static str {
        match self {
            Family::Plain => "surface.plain",
            Family::Stone => "surface.stone",
            Family::Water => "surface.water",
            Family::Pane => "surface.pane",
            Family::Metal => "surface.metal",
            Family::Screen => "surface.screen",
            Family::Mesh => "surface.mesh",
            Family::Film(_) => "surface.film",
        }
    }
}

fn family(kind: &str) -> Option<Family> {
    Some(match kind {
        "material.plain" => Family::Plain,
        "material.slate" | "material.honey" | "material.rock" => Family::Stone,
        "material.water" => Family::Water,
        "material.pane" => Family::Pane,
        "material.metal" => Family::Metal,
        kinds::SCREEN => Family::Screen,
        rendom_scene::OWN_COLOURS => Family::Mesh,
        _ => return None,
    })
}

/// Pieces of one object made of a `material.pane`.
struct Panes<'a> {
    object: &'a Object,
    look: Name,
    rest: Vec<PieceRest>,
    moves: bool,
}

struct OurKernels<K = Kernel> {
    camera: K,
    lamps: K,
    clusters: K,
    ask: K,
    air: K,
    air_half: K,
    air_up: K,
    /// Keeps the fog for a last pass of the film.
    fog: Option<K>,
    /// Plain light pass, and bounce-0 light with fused depth-aware half-res air upsampling.
    light: [K; 2],
    /// Without and with keeping the light.
    join: [K; 2],
    bake_start: K,
    bake_sum: K,
    recall: K,
    cover: [K; 2],
    /// Plain, marked first rounds, or planned later rounds; without or with the sums for smoothing.
    add: [[K; 2]; 3],
    divide: K,
    /// In the order of [`SOFTEN_PARTS`].
    soften: Vec<K>,
    /// In the order of [`CALM_PARTS`].
    calm: Vec<K>,
    /// Its end and its steps.
    shade: [K; 2],
    /// In the order of [`PLAN_PARTS`].
    plan: Vec<K>,
    small: K,
    blur: K,
    last: K,
    combine_glow: K,
    last_combined: K,
}

impl<K> OurKernels<K> {
    /// Every one of them in a fixed order; `add` makes something of its source.
    fn list(
        source: &dyn Fn(&str) -> ShaderSource,
        shines: u32,
        air: &ShaderSource,
        light: &ShaderSource,
        picture: bool,
        add: &mut dyn FnMut(ShaderSource) -> K,
    ) -> Self {
        let finish = |part: &str| {
            let mut s = source("finish");
            for p in ["DIVIDE", "SMALL", "BLUR", "LAST", "COMBINE_GLOW", "LAST_COMBINED"] {
                s = s.define(p, u32::from(p == part));
            }
            s
        };
        let mut adding = |planned: u32, marks: u32, softens: u32| {
            let s = source("add").define("PLANNED", planned).define("MARKS", marks);
            add(s.define("SOFTENS", softens))
        };
        let adds = [
            [adding(0, 0, 0), adding(0, 0, 1)],
            [adding(0, 1, 0), adding(0, 1, 1)],
            [adding(1, 0, 0), adding(1, 0, 1)],
        ];
        OurKernels {
            camera: add(source("camera")),
            lamps: add(source("lamps").define("CLUSTERS", 0).define("SCREENS", shines)),
            clusters: add(source("lamps").define("CLUSTERS", 1)),
            ask: add(source("ask")),
            air: add(air.clone().define("AIR_MODE", 0)),
            air_half: add(air.clone().define("AIR_MODE", 1)),
            air_up: add(air.clone().define("AIR_MODE", 2)),
            fog: picture.then(|| add(source("styles/air"))),
            light: [
                add(light.clone().define("FUSE_AIR_UP", 0)),
                add(light.clone().define("FUSE_AIR_UP", 1)),
            ],
            join: [
                add(source("join").define("KEEP", 0)),
                add(source("join").define("KEEP", 1)),
            ],
            bake_start: add(source("bake_start")),
            bake_sum: add(source("bake_sum")),
            recall: add(source("recall")),
            cover: [
                add(source("cover").define("PART", 0)),
                add(source("cover").define("PART", 1)),
            ],
            add: adds,
            soften: SOFTEN_PARTS
                .iter()
                .map(|part| {
                    let parts = SOFTEN_PARTS.iter();
                    add(parts.fold(source("soften"), |s, p| s.define(p, u32::from(p == part))))
                })
                .collect(),
            calm: CALM_PARTS
                .iter()
                .map(|part| {
                    let parts = CALM_PARTS.iter();
                    add(parts.fold(source("calm"), |s, p| s.define(p, u32::from(p == part))))
                })
                .collect(),
            shade: [
                add(source("shade").define("STEP", 0)),
                add(source("shade").define("STEP", 1)),
            ],
            plan: PLAN_PARTS
                .iter()
                .map(|part| {
                    let parts = PLAN_PARTS.iter();
                    add(parts.fold(source("plan"), |s, p| s.define(p, u32::from(p == part))))
                })
                .collect(),
            divide: add(finish("DIVIDE")),
            small: add(finish("SMALL")),
            blur: add(finish("BLUR")),
            last: add(finish("LAST")),
            combine_glow: add(finish("COMBINE_GLOW")),
            last_combined: add(finish("LAST_COMBINED")),
        }
    }

    fn map<U>(self, mut f: impl FnMut(K) -> U) -> OurKernels<U> {
        let [[a00, a01], [a10, a11], [a20, a21]] = self.add;
        let [l0, l1] = self.light;
        let [j0, j1] = self.join;
        let [c0, c1] = self.cover;
        let [s0, s1] = self.shade;
        OurKernels {
            camera: f(self.camera),
            lamps: f(self.lamps),
            clusters: f(self.clusters),
            ask: f(self.ask),
            air: f(self.air),
            air_half: f(self.air_half),
            air_up: f(self.air_up),
            fog: self.fog.map(&mut f),
            light: [f(l0), f(l1)],
            join: [f(j0), f(j1)],
            bake_start: f(self.bake_start),
            bake_sum: f(self.bake_sum),
            recall: f(self.recall),
            cover: [f(c0), f(c1)],
            add: [[f(a00), f(a01)], [f(a10), f(a11)], [f(a20), f(a21)]],
            soften: self.soften.into_iter().map(&mut f).collect(),
            calm: self.calm.into_iter().map(&mut f).collect(),
            shade: [f(s0), f(s1)],
            plan: self.plan.into_iter().map(&mut f).collect(),
            divide: f(self.divide),
            small: f(self.small),
            blur: f(self.blur),
            last: f(self.last),
            combine_glow: f(self.combine_glow),
            last_combined: f(self.last_combined),
        }
    }
}

struct FastOurKernels<K = Kernel> {
    lamps: K,
    clusters: K,
    small: K,
    blur: K,
    combine_glow: K,
    last_combined: K,
}

impl<K> FastOurKernels<K> {
    fn list(
        source: &dyn Fn(&str) -> ShaderSource,
        shines: u32,
        add: &mut dyn FnMut(ShaderSource) -> K,
    ) -> Self {
        let finish = |part: &str| {
            let mut s = source("finish");
            for p in ["DIVIDE", "SMALL", "BLUR", "LAST", "COMBINE_GLOW", "LAST_COMBINED"] {
                s = s.define(p, u32::from(p == part));
            }
            s
        };
        FastOurKernels {
            lamps: add(source("lamps").define("CLUSTERS", 0).define("SCREENS", shines)),
            clusters: add(source("lamps").define("CLUSTERS", 1)),
            small: add(finish("SMALL")),
            blur: add(finish("BLUR")),
            combine_glow: add(finish("COMBINE_GLOW")),
            last_combined: add(finish("LAST_COMBINED")),
        }
    }

    fn map<U>(self, mut f: impl FnMut(K) -> U) -> FastOurKernels<U> {
        FastOurKernels {
            lamps: f(self.lamps),
            clusters: f(self.clusters),
            small: f(self.small),
            blur: f(self.blur),
            combine_glow: f(self.combine_glow),
            last_combined: f(self.last_combined),
        }
    }
}

enum LookKernels {
    Full(Box<OurKernels>),
    Fast(FastOurKernels),
}

impl LookKernels {
    fn full(&self) -> &OurKernels {
        match self {
            LookKernels::Full(ours) => ours,
            LookKernels::Fast(_) => panic!("Way::Full pass called on Look::new_fast"),
        }
    }
    fn lamps(&self) -> &Kernel {
        match self {
            LookKernels::Full(o) => &o.lamps,
            LookKernels::Fast(f) => &f.lamps,
        }
    }
    fn clusters(&self) -> &Kernel {
        match self {
            LookKernels::Full(o) => &o.clusters,
            LookKernels::Fast(f) => &f.clusters,
        }
    }
    fn small(&self) -> &Kernel {
        match self {
            LookKernels::Full(o) => &o.small,
            LookKernels::Fast(f) => &f.small,
        }
    }
    fn blur(&self) -> &Kernel {
        match self {
            LookKernels::Full(o) => &o.blur,
            LookKernels::Fast(f) => &f.blur,
        }
    }
    fn combine_glow(&self) -> &Kernel {
        match self {
            LookKernels::Full(o) => &o.combine_glow,
            LookKernels::Fast(f) => &f.combine_glow,
        }
    }
    fn last_combined(&self) -> &Kernel {
        match self {
            LookKernels::Full(o) => &o.last_combined,
            LookKernels::Fast(f) => &f.last_combined,
        }
    }
}

/// The look of a film: its shaders, and what they need.
pub struct Look<'a> {
    film: Film<'a>,
    ours: LookKernels,
    surfaces: Vec<(Family, Option<Kernel>)>,
    light_source: Option<ShaderSource>,
    neutral_light: Option<[Kernel; 2]>,
    light_view: bool,
    /// Each material look with its family.
    families: BTreeMap<Name, Family>,
    film_looks: Vec<Name>,
    /// The numbers behind the names of each shader of the film; the key counts `film_looks`.
    film_numbers: BTreeMap<u32, Numbers>,
    air_numbers: Option<Numbers>,
    light_numbers: Option<Numbers>,
    panes: Vec<Panes<'a>>,
    screens: Vec<Screen>,
    faces: crate::shapes::Faces,
    /// No shader of the film asks for the time.
    timeless: bool,
    /// Whether any object in the scene is a cloud of points (which splats against pixel-order camera hits).
    has_points: bool,
    /// First-sample count before the adaptive plan runs (default [`FIRST`]).
    first: u32,
    /// Forces half-resolution depth-aware bilateral air.fog when requested via Quality::half_size (never in exact mode).
    half_air_override: bool,
    fog_wind: Option<(FogAir, Kernel, GroundCarrier<'a>)>,
    copies: Option<Buffer>,
    meshes: MeshSkins,
}

pub(crate) fn is_fog(kind: &str) -> bool {
    matches!(kind, "air.fog" | "air.cold_fog")
}

pub fn uses_fog_grid(scene: &Scene) -> bool {
    inherits_fog_wind(scene)
        || (scene.wind.is_some() && scene.objects.iter().any(|o| !o.hidden && o.is_volume()))
        || (scene.film.fog_ground.is_some() && scene.looks.values().any(|look| is_fog(look.kind.as_str())))
        || uses_cold_fog(scene)
}

/// True when the scene opts into the unified volumetric froxel / cloud pipeline.
/// Existing scenes without `Build::Volume` objects or `fog.froxel > 0` return `false`
/// and stay bit-for-bit identical on the legacy path.
pub fn uses_volumetric_air(scene: &Scene) -> bool {
    if scene.objects.iter().any(|o| !o.hidden && o.is_volume()) {
        return true;
    }
    scene.looks.iter().any(|(name, look)| {
        is_fog(look.kind.as_str())
            && (look
                .values
                .iter()
                .any(|(k, v)| k.as_str() == "froxel" && v.iter().any(|x| *x > 0.5))
                || scene.tracks.keys().any(|t| t.as_str() == format!("{name}.froxel")))
    })
}

fn uses_cold_fog(scene: &Scene) -> bool {
    scene
        .looks
        .values()
        .rev()
        .find(|look| is_fog(look.kind.as_str()))
        .is_some_and(|look| look.kind.as_str() == "air.cold_fog")
}

/// May things throw shafts through the fog in this film? The scene says so, not the moment, so that all samples of a
/// frame agree.
pub fn has_shafts(scene: &Scene) -> bool {
    let fog = scene.looks.iter().find(|l| is_fog(l.1.kind.as_str()));
    fog.is_some_and(|(name, look)| {
        let value = look.values.iter().find(|v| v.0.as_str() == "shafts");
        let track = format!("{name}.shafts");
        value.is_some_and(|v| v.1.iter().any(|v| *v > 0.0))
            || scene.tracks.keys().any(|t| t.as_str() == track)
    })
}

/// An explicit fog drift or direction is an override of the scene field.
pub fn inherits_fog_wind(scene: &Scene) -> bool {
    scene.wind.is_some() && scene.looks.iter().rev()
        .find(|(_, look)| is_fog(look.kind.as_str()))
        .is_some_and(|(name, look)| {
            let speed = format!("{name}.drift");
            let way = format!("{name}.drift_way");
            !look.values.keys().any(|key| matches!(key.as_str(), "drift" | "drift_way"))
                && !scene.tracks.keys().any(|key| key.as_str() == speed || key.as_str() == way)
        })
}

/// Does no shader or distance function of the film ask for the time?
pub(crate) fn is_timeless_scene(scene: &Scene, folder: &Path) -> bool {
    if scene.objects.iter().any(|object| object.hanging_lights().next().is_some()) {
        return false;
    }
    let films = &scene.film;
    if films.distance.is_some() {
        return false;
    }
    let used = |name: &Name| {
        let mut all = scene.objects.iter().chain(scene.model_objects());
        all.any(|o| o.looks().any(|look| look == name))
    };
    let looks = scene.looks.iter().filter(|(name, _)| used(name)).map(|(_, look)| look);
    let mut theirs = looks
        .filter_map(|look| look.surface.as_ref())
        .chain(&films.air)
        .chain(&films.light);
    theirs.all(|file| std::fs::read_to_string(folder.join(file)).is_ok_and(|t| is_timeless(&t)))
}
fn is_timeless(text: &str) -> bool {
    let ours = |line: &str| {
        let what = line
            .trim_start_matches("#include")
            .trim_start_matches("import");
        let what = what.trim().trim_matches([';', '"', '<', '>', ' ']);
        what.starts_with("rendom/") || ["film", "hit", "piece", "names", "random"].contains(&what)
    };
    let mut lines = text.lines().map(str::trim_start);
    let from_ours = lines.all(|line| {
        let takes = line.starts_with("#include") || line.starts_with("import");
        !takes || ours(line.split("//").next().unwrap_or(line))
    });
    let word = |c: char| c.is_alphanumeric() || c == '_';
    let count = |name: &str| text.split(|c| !word(c)).filter(|w| *w == name).count();
    from_ours && count("moment") <= 1 && count("FilmMoment") <= 1
}

pub(crate) fn include(text: &Path) -> String {
    let path = std::path::absolute(text).unwrap_or_else(|_| text.into());
    format!(
        "#include \"{}\"\n",
        path.to_string_lossy().replace('\\', "/")
    )
}

/// Binds what the shader really uses; the compiler drops the rest.
pub(crate) struct Bind<'g, 'k> {
    pass: PassBuilder<'g>,
    kernel: &'k Kernel,
}

impl<'g, 'k> Bind<'g, 'k> {
    pub(crate) fn new(g: &'g mut Graph, name: &str, kernel: &'k Kernel) -> Self {
        Bind {
            pass: g.pass(name, kernel),
            kernel,
        }
    }
    fn wants(&self, name: &str) -> bool {
        self.kernel.layout().param(name).is_some()
    }
    pub(crate) fn constants<T: NoUninit>(mut self, name: &str, value: &T) -> Self {
        if self.wants(name) {
            self.pass = self.pass.constants(name, value);
        }
        self
    }
    pub(crate) fn read(mut self, name: &str, id: impl Into<Id>) -> Self {
        if self.wants(name) {
            self.pass = self.pass.read(name, id);
        }
        self
    }
    fn fog_wind(mut self, grid: Option<FogGrid>) -> Self {
        if let Some(grid) = grid.filter(|_| self.wants("fogMotion")) {
            self.pass = grid.bind(self.pass);
        }
        self
    }
    pub(crate) fn write(mut self, name: &str, id: impl Into<Id>) -> Self {
        self.pass = self.pass.write(name, id);
        self
    }
    pub(crate) fn write_if(mut self, name: &str, id: impl Into<Id>) -> Self {
        if self.wants(name) {
            self.pass = self.pass.write(name, id);
        }
        self
    }
    pub(crate) fn update(mut self, name: &str, id: impl Into<Id>) -> Self {
        if self.wants(name) {
            self.pass = self.pass.update(name, id);
        }
        self
    }
    pub(crate) fn sampler(mut self, name: &str, f: rendom_gpu::Filter) -> Self {
        if self.wants(name) {
            self.pass = self.pass.sampler(name, f);
        }
        self
    }
    pub(crate) fn threads(self, size: [u32; 2]) {
        self.pass.threads([size[0], size[1], 1]);
    }
}

/// The values of all looks at one moment, in the buffers of the frame.
struct Buffers {
    stage: BufferId,
    fog_wind: Option<FogGrid>,
    named: BufferId,
    part_named: BufferId,
    mesh_looks: BufferId,
    slots: BTreeMap<u32, BufferId>,
    casts: BufferId,
    screens: BufferId,
    texels: BufferId,
    spots: BufferId,
    film: BTreeMap<u32, BufferId>,
    film_air: BufferId,
    film_light: BufferId,
    shape_rows: BufferId,
    shape_faces: BufferId,
    places: Vec<LampAt>,
    lamp_looks: Vec<Name>,
    clusters: Vec<Cluster>,
    objects: u32,
    spot_count: u32,
    brightest_spot: f32,
    set: LookStage,
}

impl Buffers {
    fn foggy(&self) -> bool {
        let fog = &self.set.fog;
        fog.haze > 0.0 || fog.dense > 0.0 || fog.bands > 0.0
    }
}

pub(crate) fn list<T: NoUninit + Zeroable>(g: &mut Graph, name: &str, data: &[T]) -> BufferId {
    // a buffer cannot be empty
    let nothing = [T::zeroed()];
    let data = if data.is_empty() { &nothing } else { data };
    let id = g.temp_buffer(name, size_of_val(data) as u64);
    g.upload(id, data);
    id
}

impl<'a> Look<'a> {
    /// Everything that is wrong with the looks of a scene; asks no card.
    pub fn check(scene: &Scene) -> Vec<Error> {
        kinds::check(scene)
    }

    fn base_template() -> &'static ShaderSource {
        static BASE_TEMPLATE: std::sync::OnceLock<ShaderSource> = std::sync::OnceLock::new();
        BASE_TEMPLATE.get_or_init(|| {
            let mut s = ShaderSource::file(format!("{SLANG_FOLDER}/surface.slang"))
                .include_dir(rendom_core::SLANG_FOLDER)
                .include_dir(SLANG_FOLDER)
                .with_file("look_params.slang", own_params());
            for (name, text) in rendom_shading::slang_files() {
                s = s.with_file(name, text);
            }
            s
        })
    }

    /// Shader sources needed by [`Look::new_fast`], so callers can pre-compile them in one parallel wave.
    pub fn fast_required_sources(film: Film<'a>) -> Result<Vec<ShaderSource>, Error> {
        if let Some(error) = Error::all(kinds::check(film.scene)) {
            return Err(error);
        }
        let template = Self::base_template();
        let source = |file: &str| template.clone().with_path(format!("{SLANG_FOLDER}/{file}.slang"));
        let screens = screens(film.scene, film.strikes)?;
        let shines = u32::from(screens.iter().any(|screen| !screen.cells.is_empty()));
        let mut sources = Vec::with_capacity(7);
        let _ = FastOurKernels::list(&source, shines, &mut |s| {
            sources.push(s);
        });
        if uses_fog_grid(film.scene) {
            sources.push(FogAir::source());
        }
        Ok(sources)
    }

    /// Checks the looks and compiles only the small subset of shaders needed by `Way::Fast`
    /// (`lamps`, `clusters`, 4 combined-bloom/finish passes, and optional `fog_wind`), skipping
    /// ~45 `Way::Full` path-tracing kernels (`surface`, `air`, `light`, `add`, `soften`, `calm`, `plan`, ...).
    pub fn new_fast(film: Film<'a>, compile: Compile) -> Result<Self, Error> {
        Self::build(film, true, compile)
    }

    /// Checks the looks and compiles the shaders they need, the film's own among them.
    pub fn new(film: Film<'a>, compile: Compile) -> Result<Self, Error> {
        Self::build(film, false, compile)
    }

    fn build(film: Film<'a>, fast_only: bool, compile: Compile) -> Result<Self, Error> {
        if let Some(error) = Error::all(kinds::check(film.scene)) {
            return Err(error);
        }
        let template = Self::base_template();
        let copy_bits = film.scene.copy_bits();
        let inherit_fog = uses_fog_grid(film.scene);
        // Only pass COPY_BITS to files that transitively include `rest.slang` (`surface`, `light`).
        let source = |file: &str| {
            let mut s = template
                .clone()
                .with_path(format!("{SLANG_FOLDER}/{file}.slang"));
            if inherit_fog && file == "air" {
                s = s.define("FOG_WIND", 1);
            }
            if copy_bits != 0 && matches!(file, "surface" | "light") {
                s = s.define("COPY_BITS", copy_bits);
            }
            s
        };
        let resolve_film = |file: &str, look| -> Result<(PathBuf, Module), Error> {
            let path: PathBuf = film.folder.join(file);
            if !path.is_file() {
                return Err(Error::new(
                    Failure::NotFound,
                    "look.no_shader",
                    format!(
                        "the scene names \"{file}\", but {} is not there",
                        path.display()
                    ),
                    "write the file, or correct its name; it is relative to the scene file",
                ));
            }
            let names = (film.names)(film.scene, look, &path, film.folder)?;
            Ok((path, names))
        };
        let theirs = |source: ShaderSource, name: &str, file: &str, look| {
            let (path, names) = resolve_film(file, look)?;
            let source = source
                .with_file(name, include(&path))
                .with_file("names.slang", names.text)
                .include_dir(path.parent().unwrap_or(film.folder));
            Ok((source, names.numbers))
        };

        let mut families = BTreeMap::new();
        let mut film_looks = Vec::new();
        for (name, look) in &film.scene.looks {
            if let Some(f) = family(look.kind.as_str()) {
                families.insert(name.clone(), f);
            } else if look.surface.is_some() {
                families.insert(name.clone(), Family::Film(film_looks.len() as u32));
                film_looks.push(name.clone());
            }
        }
        // each hit belongs to one family; the first pass stands for the buffer being written
        let mut used: Vec<Family> = vec![Family::Plain];
        used.extend(
            film.scene
                .objects
                .iter()
                .chain(film.scene.model_objects())
                .flat_map(|o| o.looks())
                .filter_map(|look| families.get(look)),
        );
        used.sort();
        used.dedup();
        let faces = crate::shapes::faces(film.scene)?;
        let shapes = u32::from(!faces.all.is_empty());
        let skins = asks_for_skins(film.scene);
        let screens = screens(film.scene, film.strikes)?;
        let shines = u32::from(screens.iter().any(|screen| !screen.cells.is_empty()));
        let films = &film.scene.film;

        let mut sources = Vec::new();
        let mut film_numbers = BTreeMap::new();
        let (ours, surfaces, light_source, air_numbers, light_numbers, fog_wind) = if fast_only {
            for &f in &used {
                if let Family::Film(i) = f {
                    let look = &film.scene.looks[&film_looks[i as usize]];
                    let file = look.surface.as_deref().unwrap_or_default();
                    let (_, names) = resolve_film(file, Some(look))?;
                    film_numbers.insert(i, names.numbers);
                }
            }
            let air_numbers = films
                .air
                .as_deref()
                .map(|file| resolve_film(file, None).map(|(_, n)| n.numbers))
                .transpose()?;
            let light_numbers = films
                .light
                .as_deref()
                .map(|file| resolve_film(file, None).map(|(_, n)| n.numbers))
                .transpose()?;
            let fast_indices = FastOurKernels::list(&source, shines, &mut |s| {
                let idx = sources.len();
                sources.push(s);
                idx
            });
            let fog_index = inherit_fog.then(|| {
                let i = sources.len();
                sources.push(FogAir::source());
                i
            });
            let made = compile(&sources)?;
            let fog_wind = if let Some(i) = fog_index {
                use rendom_motion::wind::{Field, Settings};
                let field = if inherits_fog_wind(film.scene) {
                    match film.resolved {
                        Some(resolved) => resolved.wind_field(),
                        None => rendom_scene::wind_field(film.scene, film.strikes),
                    }?.expect("scene wind")
                } else {
                    Field::new(Settings::default()).expect("still air")
                };
                let (ground, carrier) = ground_of(film.scene, film.folder)?;
                Some((FogAir::with_field(field, ground), made[i].clone(), carrier))
            } else {
                None
            };
            let surfaces = used.into_iter().map(|f| (f, None)).collect();
            let ours = LookKernels::Fast(fast_indices.map(|i| made[i].clone()));
            (ours, surfaces, None, air_numbers, light_numbers, fog_wind)
        } else {
            let mut surface_list = Vec::new();
            for f in used {
                let mut s = source("surface")
                    .define("FAMILY", f.part())
                    .define("SHAPES", shapes);
                if !matches!(f, Family::Film(_)) {
                    s = s.define("FAMILY_NUMBER", format!("{}u", f.number()));
                }
                if skins {
                    s = s.define("MESHES", 1);
                }
                if let Family::Film(i) = f {
                    let look = &film.scene.looks[&film_looks[i as usize]];
                    let file = look.surface.as_deref().unwrap_or_default();
                    let (own, numbers) = theirs(s, "film_surface.slang", file, Some(look))?;
                    s = own;
                    film_numbers.insert(i, numbers);
                }
                surface_list.push(f);
                sources.push(s);
            }
            let with = |file: &str, name: &str, define: &str, own: &Option<String>| {
                let s = source(file).define(define, u32::from(own.is_some()));
                match own {
                    Some(path) => theirs(s, name, path, None).map(|(s, numbers)| (s, Some(numbers))),
                    None => Ok((s, None)),
                }
            };
            let (air, air_numbers) = with("air", "film_air.slang", "FILM_AIR", &films.air)?;
            let air = air
                .define("SHAFTS", u32::from(has_shafts(film.scene)))
                .define("SCREENS", shines);
            let (light, light_numbers) = with("light", "film_light.slang", "FILM_LIGHT", &films.light)?;
            let light = light
                .define("SHAPES", shapes)
                .define("SHAFTS", u32::from(has_shafts(film.scene)));
            // First the list, so that they are compiled beside each other; then map each index to its compiled kernel.
            let our_indices = OurKernels::list(
                &source,
                shines,
                &air,
                &light,
                films.picture.is_some(),
                &mut |s| {
                    let idx = sources.len();
                    sources.push(s);
                    idx
                },
            );
            let fog_index = inherit_fog.then(|| {
                let i = sources.len();
                sources.push(FogAir::source());
                i
            });
            let made = compile(&sources)?;
            let fog_wind = if let Some(i) = fog_index {
                use rendom_motion::wind::{Field, Settings};
                let field = if inherits_fog_wind(film.scene) {
                    match film.resolved {
                        Some(resolved) => resolved.wind_field(),
                        None => rendom_scene::wind_field(film.scene, film.strikes),
                    }?.expect("scene wind")
                } else {
                    Field::new(Settings::default()).expect("still air")
                };
                let (ground, carrier) = ground_of(film.scene, film.folder)?;
                Some((FogAir::with_field(field, ground), made[i].clone(), carrier))
            } else {
                None
            };
            let surfaces = surface_list
                .into_iter()
                .enumerate()
                .map(|(i, f)| (f, Some(made[i].clone())))
                .collect();
            let ours = LookKernels::Full(Box::new(our_indices.map(|i| made[i].clone())));
            (ours, surfaces, Some(light), air_numbers, light_numbers, fog_wind)
        };
        let mut panes = Vec::new();
        for object in film.scene.by_name() {
            if families.get(&object.look) != Some(&Family::Pane) {
                continue;
            }
            if let Some((table, graph)) = object.pieces() {
                panes.push(Panes {
                    object,
                    look: object.look.clone(),
                    rest: table.pieces(object.id())?,
                    moves: *graph != Default::default(),
                });
            }
        }
        let timeless = is_timeless_scene(film.scene, film.folder);
        let has_points = film
            .scene
            .objects
            .iter()
            .any(|o| matches!(o.build, rendom_scene::Build::Points { .. }));
        Ok(Self {
            film,
            ours,
            surfaces,
            light_source,
            neutral_light: None,
            light_view: false,
            families,
            film_looks,
            film_numbers,
            air_numbers,
            light_numbers,
            panes,
            screens,
            faces,
            timeless,
            has_points,
            first: FIRST,
            half_air_override: false,
            fog_wind,
            copies: None,
            meshes: MeshSkins::default(),
        })
    }

    /// The values of a `material.dust` at one moment, `None` for a look of another kind.
    pub fn dust(&self, name: &Name, state: &FrameState) -> Result<Option<kinds::Dust>, Error> {
        kinds::dust_of(self.film.scene, name, state)
    }

    /// Sets the number of initial samples per pixel before adaptive stopping (at least 2).
    pub fn set_focus_first(&mut self, first: u32) {
        self.first = first.max(2);
    }

    /// Switches the camera receiver to matte grey. Paths in the light bake keep their film materials.
    pub fn set_light_view(&mut self, on: bool, compile: Compile) -> Result<(), Error> {
        if on && self.neutral_light.is_none() {
            let source = self
                .light_source
                .as_ref()
                .expect("Way::Full light_source")
                .clone()
                .define("LIGHT_VIEW", 1);
            let mut kernels = compile(&[
                source.clone().define("FUSE_AIR_UP", 0),
                source.define("FUSE_AIR_UP", 1),
            ])?.into_iter();
            self.neutral_light = Some([
                kernels.next().expect("neutral light"),
                kernels.next().expect("neutral light with air"),
            ]);
        }
        self.light_view = on;
        Ok(())
    }

    /// Requests half-resolution depth-aware bilateral `air.fog` + shafts (ignored under `speed: exact`).
    pub fn set_half_air(&mut self, on: bool) {
        self.half_air_override = on;
    }

    /// If `focus` was asked for (by the scene or `speed auto`) but is disabled at this state, returns why.
    pub fn focus_off(&self, state: &FrameState) -> Option<&'static str> {
        let wanted = self.finish_values(state).is_ok_and(|v| v.1.focus > 0.0);
        if !wanted {
            return None;
        }
        if self.screen_rim() {
            return Some("focus is off: a screen-space rim needs neighboring pixels from the same sample");
        }
        if self.film.scene.film.picture.is_some() {
            return Some("focus is off: the style of this film (film.picture) needs all pixels drawn alike");
        }
        if self.repeats(state) {
            return Some("focus is off: light is kept between frames (still is on, the camera rests, and no shader asks for the time)");
        }
        None
    }

    /// Does the light of resting things repeat from frame to frame at this moment? It does while the camera rests, that
    /// is between two equal keys, after a key that holds, and outside the first and last key, when no shader of the film
    /// asks for the time. Then the noise on such things stands still as well. It follows from the keys and the moment
    /// alone, so a frame drawn by itself has the same. The value `still` of the finish turns it off.
    pub fn repeats(&self, state: &FrameState) -> bool {
        let wanted = self.finish_values(state).is_ok_and(|v| v.1.still >= 0.5);
        if !wanted || !self.timeless || self.screen_rim() {
            return false;
        }
        rendom_scene::camera_rests(self.film.scene, self.film.strikes, state)
    }

    fn screen_rim(&self) -> bool {
        let scene = self.film.scene;
        scene.looks.iter().any(|(name, look)| {
            look.kind.as_str() == "light.rim"
                && (look.values.iter().any(|(key, value)| {
                    key.as_str() == "screen_width" && value.first().is_some_and(|&width| width > 0.0)
                }) || Name::new(&format!("{name}.screen_width")).ok().is_some_and(|key| {
                    scene.tracks.get(&key).is_some_and(|track| track.keys.iter().any(|key| key.value > 0.0))
                }))
        })
    }

    /// The buffers with values of single pieces that the looks of the film read, by name. The caller gives them in
    /// [`Moment::pieces`].
    pub fn piece_values(&self) -> std::collections::BTreeSet<String> {
        let films = self.surfaces.iter();
        let films = films.filter_map(|(family, kernel)| {
            matches!(family, Family::Film(_)).then_some(kernel.as_ref()?)
        });
        let params = films.flat_map(|kernel| &kernel.layout().params);
        let names = params.map(|param| param.name.clone());
        names
            .filter(|name| name.starts_with("piece_values_"))
            .collect()
    }

    /// A film with copies: what is known of each, the buffer `copy_rest` of `rest.slang` (`Geometry::copies`).
    pub fn with_copies(mut self, copies: Option<Buffer>) -> Self {
        self.copies = copies;
        self
    }

    /// Takes over a changed scene. When `compile` keeps its kernels, other values cost next to nothing.
    pub fn update(&mut self, film: Film<'a>, compile: Compile) -> Result<(), Error> {
        let half_air = self.half_air_override;
        *self = match &self.ours {
            LookKernels::Full(_) => Self::new(film, compile)?,
            LookKernels::Fast(_) => Self::new_fast(film, compile)?,
        };
        self.half_air_override = half_air;
        Ok(())
    }

    /// What the files of its meshes say of their colours, for a film that [`asks_for_skins`].
    pub fn with_meshes(mut self, meshes: MeshSkins) -> Self {
        self.meshes = meshes;
        self
    }

    fn blocks(&self, state: &FrameState) -> Result<BTreeMap<&'a Name, Block>, Error> {
        let aimed = crate::aim::aimed(self.film.scene, state)?;
        let looks = self.film.scene.looks.iter();
        looks
            .map(|(name, look)| {
                let mut block = kinds::block(name, look, &state.values)?;
                if let Some(aimed) = aimed.get(name) {
                    crate::aim::place(look.kind.as_str(), aimed, &mut block);
                }
                Ok((name, block))
            })
            .collect()
    }

    /// Records the fog displacement once at the opening of the frame. All
    /// shutter samples and the grain lighting can reuse the resulting image.
    pub fn fog_grid(&self, g: &mut Graph, state: &FrameState, tick: Tick) -> Result<Option<FogGrid>, Error> {
        let Some((air, kernel, carrier)) = &self.fog_wind else { return Ok(None) };
        let blocks = self.blocks(state)?;
        let fog = blocks
            .iter()
            .rev()
            .find(|(name, _)| is_fog(self.film.scene.looks[**name].kind.as_str()))
            .map(|(_, b)| b.own.fog)
            .unwrap_or_else(|| kinds::Own::default().fog);
        Ok(Some(air.record(g, kernel, tick, state.camera.target, fog.floor, fog.height, fog.patch_size, carrier.offset(state)?)))
    }

    fn values(&self, g: &mut Graph, m: &Moment, fog_wind: Option<FogGrid>) -> Result<Buffers, Error> {
        let blocks = self.blocks(m.state)?;
        let scene = self.film.scene;
        let mut set = LookStage {
            sampling: self.finish_values(m.state)?.1,
            ..Default::default()
        };
        (set.key.strength, set.rim.strength) = (0.0, 0.0);
        (set.fog.haze, set.fog.dense, set.fog.bands) = (0.0, 0.0, 0.0);
        let (mut spots, mut plains, mut stones, mut mesh_looks) = (vec![], vec![], vec![], vec![]);
        let (mut waters, mut pane_values, mut metals, mut casts) = (vec![], vec![], vec![], vec![]);
        let mut slots: BTreeMap<&Name, u32> = BTreeMap::new();
        let mut snow: BTreeMap<&Name, f32> = BTreeMap::new();
        let mut places = Vec::new();
        let mut lamp_looks: Vec<Name> = Vec::new();
        let mut lights = 2;
        for (name, block) in &blocks {
            let (own, shading) = (&block.own, &block.shading);
            macro_rules! slot {
                ($list:ident, $value:expr) => {{
                    slots.insert(*name, $list.len() as u32);
                    $list.push($value);
                }};
            }
            let own_snow = match scene.looks[*name].kind.as_str() {
                "material.slate" => own.slate.snow,
                "material.honey" => own.honey.snow,
                "material.rock" => own.rock.snow,
                "material.metal" => own.metal.snow,
                "material.plain" => own.plain.snow,
                rendom_scene::OWN_COLOURS => own.mesh.snow,
                _ => 0.0,
            };
            snow.insert(*name, own_snow);
            match scene.looks[*name].kind.as_str() {
                "material.slate" => slot!(stones, shading.slate),
                "material.honey" => slot!(stones, shading.honey),
                "material.rock" => slot!(stones, shading.rock),
                "material.water" => slot!(waters, shading.water),
                "material.metal" => slot!(metals, shading.metal),
                "material.plain" => slot!(plains, own.plain),
                rendom_scene::OWN_COLOURS => slot!(mesh_looks, own.mesh),
                "material.pane" => {
                    casts.push(own.pane);
                    slot!(pane_values, shading.pane);
                }
                "light.key" => set.key = own.key,
                "light.rim" => set.rim = own.rim,
                "light.sky" => set.sky = own.sky,
                "light.moon" => set.moon = own.moon,
                "air.fog" | "air.cold_fog" => set.fog = own.fog,
                "light.spot" => {
                    spots.push(own.spot);
                    lights += 1;
                }
                _ => {}
            }
        }
        for (name, block) in &blocks {
            if scene.looks[*name].kind.as_str() == "light.small" {
                let s = block.own.small;
                let carried = m.hanging_lights.and_then(|lights| lights.get(*name)).copied();
                let carrier = carried
                    .and_then(|_| {
                        scene.objects.iter().find(|object| {
                            matches!(&object.build, rendom_scene::Build::Mesh { hang: Some(hang), .. }
                                if hang.light.as_ref().is_some_and(|light| &light.look == *name))
                        })
                    })
                    .map_or(0, |object| object.id().0);
                places.push(LampAt {
                    place: carried.unwrap_or(s.place),
                    seed: 0,
                    turn: [0.0, 0.0, 0.0, 1.0],
                    size: [0.0; 3],
                    pane: NONE,
                    colour: s.colour.map(|c| c * s.strength),
                    index: lights,
                    radius: s.size,
                    cast: 1.0,
                    soft_radius: carried.map_or(0.0, |_| s.size),
                    carrier,
                });
                lamp_looks.push((*name).clone());
                lights += 1;
            }
        }
        for panes in &self.panes {
            let block = &blocks[&panes.look];
            let cast = block.own.pane.cast;
            if cast <= 0.0 || block.shading.pane.glow <= 0.0 {
                continue;
            }
            let object = panes.object;
            // what only a mirror shows is not there, so it gives no light either, and nor does what light passes by
            if object.seen == rendom_scene::Seen::Mirror || !object.casts {
                continue;
            }
            let now: Option<Vec<PieceNow>> = if panes.moves {
                object.pieces_at(self.film.strikes, Tick(m.tick.into()))?
            } else {
                None
            };
            for (row, rest) in panes.rest.iter().enumerate() {
                let now = now
                    .as_ref()
                    .map_or_else(|| rest.resting(row as u32), |now| now[row]);
                if now.size.contains(&0.0) {
                    continue;
                }
                places.push(LampAt {
                    place: rest.middle(&now),
                    seed: rest.seed,
                    turn: now.turn,
                    size: now.size,
                    pane: slots[&panes.look],
                    colour: rest.colour,
                    index: lights + row as u32,
                    radius: 0.0,
                    cast,
                    soft_radius: 0.0,
                    carrier: 0,
                });
                lamp_looks.push(panes.look.clone());
            }
            lights += panes.rest.len() as u32;
        }
        for (number, screen) in self.screens.iter().enumerate() {
            let block = &blocks[&screen.look];
            let own = &block.own.screen;
            let dark = !m.pictures.shown.iter().any(|(look, _)| *look == screen.look);
            if dark || own.cast <= 0.0 || own.bright <= 0.0 || screen.cells.is_empty() {
                continue;
            }
            let now = match scene.object(screen.object.as_str()) {
                Some(object) if screen.moves => object.pieces_at(self.film.strikes, Tick(m.tick.into()))?,
                _ => None,
            };
            for cell in &screen.cells {
                let rest = &screen.rest[cell.row];
                let row = cell.row as u32;
                let now = now.as_ref().map_or_else(|| rest.resting(row), |now| now[cell.row]);
                if now.size.contains(&0.0) {
                    continue;
                }
                // a piece that grows shows more and more of its picture; its lamps grow with it
                let grown: Vec3 = std::array::from_fn(|i| now.size[i] / rest.full_size[i]);
                let shifted = if own.clear > 0.0 && !screen.lies {
                    add(cell.own, rotate(cell.turn, [0.0, 0.5 * screen.size[1], 0.0]))
                } else {
                    cell.own
                };
                let own = std::array::from_fn(|i| shifted[i] * grown[i]);
                let share = cell.share * dot(rest.colour, [0.2126, 0.7152, 0.0722]);
                places.push(LampAt {
                    place: add(rest.middle(&now), rotate(now.turn, own)),
                    seed: 0,
                    turn: crate::screen::product(now.turn, cell.turn),
                    size: [cell.size[0], 0.0, cell.size[1]],
                    pane: OF_SCREEN | number as u32,
                    colour: [cell.at[0], cell.at[1], 0.0],
                    index: lights,
                    radius: 0.0,
                    cast: share * grown[0].min(1.0) * grown[2].min(1.0),
                    soft_radius: 0.0,
                    carrier: 0,
                });
                lights += 1;
            }
        }
        let clusters = clusters(&mut places, |l| {
            let corner = l.size.iter().map(|s| s * s).sum::<f32>().sqrt();
            (l.place, l.radius.max(0.5 * corner))
        });
        // night and dawn are two sets of colours; everything after this knows only one
        // squared, so that light seems to rise evenly
        let dawn = set.sky.dawn * set.sky.dawn;
        let sky = &mut set.sky;
        let toward = |night: &mut Vec3, day: Vec3| *night = mix(*night, day, dawn);
        toward(&mut sky.low, sky.dawn_low);
        toward(&mut sky.high, sky.dawn_high);
        toward(&mut sky.glow, sky.dawn_glow);
        toward(&mut sky.fill, sky.dawn_fill);
        toward(&mut set.fog.colour, set.fog.dawn_colour);
        let post = self.finish_values(m.state)?.0;
        let shown = self.screens.iter().map(|screen| {
            let pictures = m.pictures.shown.iter();
            let picture = pictures.clone().find(|(look, _)| *look == screen.look);
            screen.at(&blocks[&screen.look].own.screen, &post, picture.map(|(_, at)| *at))
        });
        let shown: Vec<_> = shown.collect();
        // a body in a copy that light does not notice runs with the time like any such thing
        let small = |o: &Object| !o.casts && matches!(o.build, rendom_scene::Build::Copies { .. });
        let unlit_copies = scene.objects.iter().any(small);
        let mut part_named: Vec<Named> = Vec::new();
        let mut parts: BTreeMap<&Name, u32> = BTreeMap::new();
        for object in scene.objects.iter().chain(scene.model_objects()) {
            let Some(own) = self.meshes.parts.get(&object.name) else {
                continue;
            };
            parts.insert(&object.name, part_named.len() as u32 + 1);
            for part in own {
                let look = part.as_ref().unwrap_or(&object.look);
                part_named.push(Named {
                    object: object.id().0,
                    family: self.families.get(look).map_or(NONE, |family| family.number()),
                    slot: slots.get(look).copied().unwrap_or(0),
                    snow: snow.get(look).copied().unwrap_or(0.0),
                    unlit: u32::from(!object.casts || unlit_copies),
                    parts: 0,
                    mesh: 1,
                });
            }
        }
        let mut named: Vec<Named> = scene
            .objects
            .iter()
            .map(|o| (o, !o.casts && o.pieces().is_some()))
            .chain(scene.model_objects().map(|o| (o, unlit_copies)))
            .filter_map(|(o, unlit)| {
                Some(Named {
                    object: o.id().0,
                    family: self.families.get(&o.look)?.number(),
                    // each thing has a screen of its own size, so they are counted by things
                    slot: match self.screens.iter().position(|s| s.object == o.name) {
                        Some(screen) => screen as u32,
                        None => slots.get(&o.look).copied().unwrap_or(0),
                    },
                    snow: snow.get(&o.look).copied().unwrap_or(0.0),
                    unlit: u32::from(unlit),
                    parts: parts.get(&o.name).copied().unwrap_or(0),
                    mesh: u32::from(matches!(&o.build, rendom_scene::Build::Mesh { .. })),
                })
            })
            .collect();
        named.sort_by_key(|n| n.object);
        let film_looks = self.film_looks.iter().map(|name| &scene.looks[name]);
        // each shader has its own places; a look that nothing is made of has no shader
        let film: BTreeMap<u32, BufferId> = (0..)
            .zip(film_looks)
            .filter_map(|(i, look)| {
                let numbers = self.film_numbers.get(&i)?;
                Some((i, list(g, "film values", &numbers(m.state, Some(look)))))
            })
            .collect();
        let mut of = |numbers: &Option<Numbers>| {
            let own = numbers.as_ref().map(|numbers| numbers(m.state, None));
            list(g, "film values", &own.unwrap_or_else(|| vec![0.0]))
        };
        let (film_air, film_light) = (of(&self.air_numbers), of(&self.light_numbers));
        Ok(Buffers {
            fog_wind,
            stage: list(g, "stage", &[set]),
            objects: named.len() as u32,
            named: list(g, "named", &named),
            part_named: list(g, "named parts", &part_named),
            mesh_looks: list(g, "looks of meshes", &mesh_looks),
            slots: BTreeMap::from([
                (0, list(g, "plains", &plains)),
                (1, list(g, "stones", &stones)),
                (2, list(g, "waters", &waters)),
                (3, list(g, "panes", &pane_values)),
                (4, list(g, "metals", &metals)),
            ]),
            casts: list(g, "casts", &casts),
            screens: list(g, "screens", &shown),
            texels: m.pictures.texels.unwrap_or_else(|| list(g, "no pictures", &[0u32])),
            spots: list(g, "spots", &spots),
            film,
            film_air,
            film_light,
            shape_rows: list(g, "faces of rows", &self.faces.rows),
            shape_faces: list(g, "faces", &self.faces.all),
            places,
            lamp_looks,
            clusters,
            spot_count: spots.len() as u32,
            brightest_spot: spots
                .iter()
                .map(|s| s.strength * dot(s.colour, [0.2126, 0.7152, 0.0722]))
                .fold(0.0, f32::max),
            set,
        })
    }

    /// The passes of one sample. `rest` holds the `PieceRest` of all rows; the geometry must stand at the same moment.
    pub fn sample(
        &self,
        g: &mut Graph,
        m: &Moment,
        rest: BufferId,
        sums: Sums,
        geometry: &impl Rays,
    ) -> Result<Seen, Error> {
        self.sample_with(g, m, rest, sums, geometry, Memory::Off, None)
    }

    /// The same with a memory, only where [`Look::repeats`] says so; elsewhere it must be `Off`. `baked` comes from
    /// [`Look::bake`] for the pieces and lights of this moment.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_with(
        &self,
        g: &mut Graph,
        m: &Moment,
        rest: BufferId,
        sums: Sums,
        geometry: &impl Rays,
        memory: Memory,
        baked: Option<Baked>,
    ) -> Result<Seen, Error> {
        let fog_wind = self.fog_grid(g, m.state, Tick(i64::from(m.tick)))?;
        self.sample_with_fog(g, m, rest, sums, geometry, memory, baked, fog_wind)
    }

    /// Uses an already recorded frame's fog, identically in all samples.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_with_fog(
        &self, g: &mut Graph, m: &Moment, rest: BufferId, sums: Sums,
        geometry: &impl Rays, memory: Memory, baked: Option<Baked>, fog_wind: Option<FogGrid>,
    ) -> Result<Seen, Error> {
        let repeats = self.repeats(m.state);
        assert!(
            repeats || matches!(memory, Memory::Off),
            "a memory in a shot whose light does not repeat"
        );
        let v = self.values(g, m, fog_wind)?;
        let mut frame = self.frame_of(&v, m, repeats);
        frame.memory = match memory {
            Memory::Off => 0,
            Memory::Store(_) => 1,
            Memory::Read(_) => 2,
        };
        if let Some(baked) = &baked {
            frame.baked = baked.cells;
            // `values` mixes night and dawn by the square
            let dawn = v.set.sky.dawn;
            frame.dawn = if baked.dawn { dawn * dawn } else { 0.0 };
        }
        let known = match memory {
            Memory::Read(kept) => Some(kept),
            _ => None,
        };
        let small = |o: &Object| !o.casts && o.pieces().is_some();
        let covers = known.is_some() && self.film.scene.objects.iter().any(small);
        frame.covers = u32::from(covers);
        frame.softens = u32::from(sums.soft.is_some());
        frame.calms = u32::from(sums.calm.is_some());
        let mut w = self.walk(g, &v, &frame, rest, known, baked);
        if let Some(plan) = sums.plan
            && m.sample >= plan.first
        {
            [frame.tile_x, frame.tile_y] = plan.tile;
            w.slots = g.temp_buffer("tiles of this round", 8 * tiles(m.size, plan.tile));
            Bind::new(g, "plan", &self.ours.full().plan[5])
                .constants("plan", &plan.step(m.size, sums.rounds, m.sample - plan.first))
                .read("starts", plan.starts)
                .write("slots", w.slots)
                .threads([0, 1].map(|i| m.size[i] / plan.tile[i]));
        }
        Bind::new(g, "camera", &self.ours.full().camera)
            .constants("frame", &frame)
            .read("slots", w.slots)
            .read("memory", w.known)
            .write("rays", w.rays)
            .write("paths", w.paths)
            .write("light", w.light)
            .write("share", w.share)
            .write("veil", w.veil)
            .write("bounced", w.bounced)
            .write("dull", w.dull)
            .write("front", w.front)
            .write("hidden_light", w.hidden)
            .write("shone_light", w.shone)
            .threads(m.size);
        if covers {
            // does something that no kept light knows of stand before what is kept?
            let pixels = m.size[0] * m.size[1];
            let bytes = size_of::<Ray>() as u64 * u64::from(pixels);
            let ways = g.temp_buffer("ways to the known", bytes);
            Bind::new(g, "cover", &self.ours.full().cover[0])
                .constants("frame", &frame)
                .read("memory", w.known)
                .read("rays", w.rays)
                .write("ways", ways)
                .threads(m.size);
            w.bare = geometry.unlit(g, ways, pixels);
            Bind::new(g, "cover", &self.ours.full().cover[1])
                .constants("frame", &frame)
                .read("bare", w.bare)
                .update("rays", w.rays)
                .threads(m.size);
        }
        let met = self.follow(g, &v, &mut frame, &w, geometry, m.pieces, None, self.light_view);

        let keeps = !matches!(memory, Memory::Off);
        let join = Bind::new(g, "join", &self.ours.full().join[usize::from(keeps)])
            .constants("frame", &frame)
            .read("slots", w.slots)
            .read("veil", w.veil)
            .read("hits", met.hits[0])
            .read("free", met.free)
            .read("paths", w.paths)
            .read("named", v.named)
            .read("bare", w.bare)
            .update("front", w.front)
            .update("light", w.light);
        match memory {
            Memory::Off => join,
            Memory::Store(kept) => join.write("memory", kept),
            Memory::Read(kept) => join.update("memory", kept),
        }
        .threads(m.size);
        Ok(Seen {
            light: w.light,
            share: w.share,
            hits: met.hits[0],
            lights: Lights {
                fog_wind,
                frame,
                stage: v.stage,
                spots: v.spots,
                lamps: w.lamps,
                briefs: w.briefs,
                clusters: w.clusters,
            },
            fog: met.fog,
            shown: met.shown,
            named: v.named,
            objects: frame.objects,
            bounced: w.bounced,
            dull: w.dull,
            front: w.front,
            hidden: w.hidden,
            shone: w.shone,
        })
    }

    /// Is light baked at this moment? Only when [`wants_bake`] says so, and not where the film has a light or a field of
    /// its own, or a shader that asks for the time.
    pub fn bakes(&self, state: &FrameState) -> bool {
        let scene = self.film.scene;
        wants_bake(scene, state) && self.timeless && scene.film.light.is_none()
    }

    /// See [`dawn_track`].
    pub fn dawn_track(&self) -> Option<Name> {
        dawn_track(self.film.scene)
    }

    /// Calculates the light in all cells ([`first_cells`](crate::first_cells)) and writes it into `into`, `float3` for
    /// each cell, from cell `first_cell` on. The geometry must show nothing but pieces that rest, and answer for a
    /// picture of the size of `m`, which has room for all cells ([`bake_size`]). It depends on the scene, on `m.state`
    /// without its camera, and on nothing else.
    #[allow(clippy::too_many_arguments)]
    pub fn bake(
        &self,
        g: &mut Graph,
        m: &Moment,
        rest: BufferId,
        geometry: &impl Rays,
        cells: BakedCells,
        first_cell: u32,
        into: BufferId,
    ) -> Result<(), Error> {
        let sum = g.temp_buffer("sum of cells", 16 * u64::from(m.size[0] * m.size[1]));
        let v = self.values(g, m, None)?;
        for sample in 0..BAKE_SAMPLES {
            let m = Moment { sample, ..*m };
            let mut frame = self.frame_of(&v, &m, true);
            frame.bounces = 1;
            frame.pixel = BAKE_PIXEL;
            let mut w = self.walk(g, &v, &frame, rest, None, None);
            w.bake_first = cells.first;
            let pixels = u64::from(m.size[0] * m.size[1]);
            let hits = g.temp_buffer("cell hits", size_of::<rendom_core::Hit>() as u64 * pixels);
            let shown = g.temp_buffer("shown", SHOWN * pixels);
            Bind::new(g, "bake.start", &self.ours.full().bake_start)
                .constants("frame", &frame)
                .constants("cells", &[cells.count, cells.rows])
                .read("bake_first", cells.first)
                .read("rest", rest)
                .write("hits", hits)
                .write("shown", shown)
                .write("rays", w.rays)
                .write("paths", w.paths)
                .write("light", w.light)
                .write("share", w.share)
                .write("veil", w.veil)
                .threads(m.size);
            let met = self.follow(
                g,
                &v,
                &mut frame,
                &w,
                geometry,
                m.pieces,
                Some([hits, shown]),
                false,
            );
            let pass = Bind::new(g, "bake.sum", &self.ours.full().bake_sum)
                .constants("frame", &frame)
                .constants("cells", &[cells.count, first_cell, BAKE_SAMPLES])
                .read("light", w.light)
                .read("next", met.hits[1]);
            match sample {
                0 => pass.write("sum", sum),
                _ => pass.update("sum", sum),
            }
            .update("baked", into)
            .threads(m.size);
        }
        Ok(())
    }

    /// What is the same for all passes of a sample.
    fn frame_of(&self, v: &Buffers, m: &Moment, repeats: bool) -> LookFrame {
        let [width, height] = m.size;
        let camera = &m.state.camera;
        let [right, middle, up] = camera.frame(width as f32 / height as f32);

        // a place in the list of shadow rays only for lights that are on
        let mut places = 0;
        let mut place = |on: bool| {
            let at = if on { places } else { NONE };
            places += u32::from(on);
            at
        };
        let foggy = v.foggy();
        let place_key = place(v.set.key.strength > 0.0);
        let place_rim = place(v.set.rim.strength > 0.0);
        let place_lamp = place(!v.places.is_empty());
        let place_spot = place(v.spot_count > 0);
        let place_beam = place(v.spot_count > 0 && foggy);

        let far = [v.set.key.strength, v.set.rim.strength, v.set.moon.bright];
        let place_shaft = place(foggy && v.set.fog.shafts > 0.0 && far.iter().any(|s| *s > 0.0));
        let places = places.max(1);

        let bright = |colour: Vec3, strength: f32| strength * dot(colour, [0.2126, 0.7152, 0.0722]);
        let far = [v.set.key, v.set.rim].map(|l| bright(l.colour, l.strength));
        let strongest = far
            .into_iter()
            .chain([v.brightest_spot])
            .fold(0.0, f32::max);
        // only small lamps: a face half a metre from an ordinary window counts as fully lit
        let strongest = if strongest > 0.0 { strongest } else { 1.0 };
        let seed = self.film.scene.seed;
        let time = (f64::from(m.tick) / TICKS_PER_SECOND as f64) as f32;
        let half_air = self.film.scene.speed != Some(rendom_scene::Speed::Exact)
            && (v.set.sampling.half_air >= 0.5 || self.half_air_override)
            && (v.foggy() || self.film.scene.film.air.is_some())
            && width >= 4
            && height >= 4;
        LookFrame {
            eye: camera.pos,
            lens: 0.5 * camera.aperture,
            right,
            focus: camera.focus,
            middle,
            pixel: camera.pixel_size(1.0, height.max(DETAIL_ROWS)),
            up,
            sample: m.sample,
            size: m.size,
            seed: [seed as u32, (seed >> 32) as u32],
            tick: m.tick,
            frame: m.frame,
            time,
            bounce: 0,
            bounces: v.set.sampling.bounces.round() as u32,
            objects: v.objects,
            lamps: v.places.len() as u32,
            spots: v.spot_count,
            places,
            place_key,
            place_rim,
            place_lamp,
            place_spot,
            place_beam,
            strongest,
            kept_frame: if repeats { 0 } else { m.frame },
            kept_time: if repeats { 0.0 } else { time },
            kept_tick: if repeats { 0 } else { m.tick },
            memory: 0,
            clusters: v.clusters.len() as u32,
            baked: 0,
            dawn: 0.0,
            keeps_water: u32::from(self.film.scene.film.light.is_none()),
            splits: u32::from(repeats),
            unlit: u32::from(self.film.scene.objects.iter().any(|o| !o.casts)),
            covers: 0,
            tile_x: 0,
            tile_y: 0,
            softens: 0,
            calms: 0,
            place_shaft,
            shapes: u32::from(!self.faces.rows.is_empty()),
            shafts: u32::from(has_shafts(self.film.scene)),
            half_air: u32::from(half_air),
        }
    }

    /// The buffers of the paths of one sample, and its lamps.
    fn walk(
        &self,
        g: &mut Graph,
        v: &Buffers,
        frame: &LookFrame,
        rest: BufferId,
        known: Option<BufferId>,
        baked: Option<Baked>,
    ) -> Walk {
        // a buffer has to be there; nobody reads it
        let nothing = list(g, "nothing", &[0u32; 4]);
        let count = v.places.len().max(1) as u64;
        let lamps = g.temp_buffer("lamps", LAMP * count);
        let briefs = g.temp_buffer("briefs of lamps", BRIEF * count);
        let clusters = g.temp_buffer(
            "clusters of lamps",
            size_of::<Cluster>() as u64 * v.clusters.len().max(1) as u64,
        );
        if v.places.is_empty() {
            g.fill(lamps, 0);
            g.fill(briefs, 0);
            g.fill(clusters, 0);
        } else {
            let at = list_lamps(g, &v.places);
            let balls = list(g, "cluster places", &v.clusters);
            Bind::new(g, "lamps", self.ours.lamps())
                .constants("frame", frame)
                .read("places", at)
                .read("panes", v.slots[&3])
                .read("screens", v.screens)
                .read("texels", v.texels)
                .write("lamps", lamps)
                .write("briefs", briefs)
                .threads([frame.lamps, 1]);
            Bind::new(g, "lamps", self.ours.clusters())
                .constants("frame", frame)
                .read("cluster_places", balls)
                .read("briefs", briefs)
                .write("clusters", clusters)
                .threads([frame.clusters, 1]);
        }

        let pixels = u64::from(frame.size[0] * frame.size[1]);
        let [bounced, dull, front, hidden, shone] = [
            ("dull light", 12, frame.softens),
            ("dull faces", 16, frame.softens),
            ("light before mirrors", 16, frame.calms),
            ("light missing in fog", 16, frame.shafts),
            ("light in fog", 4, frame.shafts),
        ]
        .map(|(name, bytes, used)| {
            if used != 0 {
                return g.temp_buffer(name, bytes * pixels);
            }
            // it has to be there; nobody uses it
            let small = g.temp_buffer(name, 16);
            g.fill(small, 0);
            small
        });
        let mut per_pixel = |name: &str, bytes: u64| g.temp_buffer(name, bytes * pixels);
        Walk {
            rays: per_pixel("rays", size_of::<Ray>() as u64),
            paths: per_pixel("paths", PATH),
            light: per_pixel("light", 12),
            share: per_pixel("share", 4),
            veil: per_pixel("veil", 16),
            rest,
            known: known.unwrap_or(nothing),
            bare: nothing,
            slots: nothing,
            bounced,
            dull,
            front,
            hidden,
            shone,
            bake_first: baked.map_or(nothing, |baked| baked.first),
            baked: baked.map_or(nothing, |baked| baked.light),
            lamps,
            briefs,
            clusters,
        }
    }

    /// Evaluates the first-hit material relief for a world-normal preview.
    pub fn view_surfaces(
        &self, g: &mut Graph, m: &Moment, geometry: &impl Rays,
        rest: BufferId, rays: BufferId, hits: BufferId,
    ) -> Result<BufferId, Error> {
        let v = self.values(g, m, None)?;
        let frame = self.frame_of(&v, m, false);
        let pixels = u64::from(m.size[0]) * u64::from(m.size[1]);
        let shown = g.temp_buffer("view surfaces", SHOWN * pixels);
        g.fill(shown, 0);
        let paths = g.temp_buffer("view camera paths", PATH * pixels);
        g.fill(paths, 0);
        let copies = self.copies.as_ref().map_or(rest, |copies| g.buffer(copies));
        // A view evaluates every primary ray with no adaptive slots.
        let mut meshes = geometry.meshes();
        meshes.extend(self.meshes.buffers.iter().map(|(name, buffer)| (*name, g.buffer(buffer))));
        self.materials(
            g, &v, &frame, geometry.skins(hits), &meshes, m.pieces,
            rest, copies, rays, hits, paths, paths, shown,
        );
        Ok(shown)
    }

    #[allow(clippy::too_many_arguments)]
    fn materials(
        &self, g: &mut Graph, v: &Buffers, frame: &LookFrame, skins: Option<BufferId>,
        meshes: &[(&str, BufferId)], pieces: &[(String, BufferId)],
        rest: BufferId, copies: BufferId, rays: BufferId,
        hits: BufferId, paths: BufferId, slots: BufferId, shown: BufferId,
    ) {
        let size = frame.size;
        for (family, kernel) in &self.surfaces {
            let kernel = kernel.as_ref().expect("Way::Full surface kernel");
            let values = match family {
                Family::Film(i) => v.film[i],
                // these shaders read none
                _ => v.film_light,
            };
            let mut pass = Bind::new(g, family.pass(), kernel)
                .constants("frame", frame)
                .read("slots", slots)
                .read("hits", hits)
                .read("rays", rays)
                .read("named", v.named)
                .read("paths", paths)
                .read("rest", rest)
                .read("copy_rest", copies)
                .read("shape_rows", v.shape_rows)
                .read("shape_faces", v.shape_faces)
                .read("casts", v.casts)
                .read("screens", v.screens)
                .read("texels", v.texels)
                .read("part_named", v.part_named)
                .read("mesh_looks", v.mesh_looks)
                .read("film_values", values);
            if let Some(skins) = skins {
                pass = pass.read("skins", skins);
                for (name, buffer) in meshes {
                    pass = pass.read(name, *buffer);
                }
            }
            for (number, name) in ["plains", "stones", "waters", "panes", "metals"]
                .iter()
                .enumerate()
            {
                pass = pass.read(name, v.slots[&(number as u32)]);
            }
            if let Family::Film(_) = family {
                pass = pass.constants("film_pass", &family.number());
                for (name, values) in pieces {
                    pass = pass.read(name, *values);
                }
            }
            if *family == Family::Plain {
                pass.write("shown", shown)
            } else {
                pass.update("shown", shown)
            }
            .threads(size);
        }

    }

    /// Follows the paths from their first rays to their end. `start`: hits and surfaces of these rays, if somebody
    /// else has made them; then there is no fog before them either.
    #[allow(clippy::too_many_arguments)]
    fn follow(
        &self,
        g: &mut Graph,
        v: &Buffers,
        frame: &mut LookFrame,
        w: &Walk,
        geometry: &impl Rays,
        pieces: &[(String, BufferId)],
        start: Option<[BufferId; 2]>,
        light_view: bool,
    ) -> Met {
        let Walk {
            rays,
            paths,
            light,
            share,
            veil,
            rest,
            known,
            bare,
            slots,
            bounced,
            dull,
            front,
            hidden,
            shone,
            bake_first,
            baked,
            lamps,
            briefs,
            clusters,
        } = *w;
        // without copies no kernel asks for it
        let copies = self.copies.as_ref().map_or(rest, |copies| g.buffer(copies));
        let mut meshes = geometry.meshes();
        meshes.extend(self.meshes.buffers.iter().map(|(name, buffer)| (*name, g.buffer(buffer))));
        let (size, places) = (frame.size, frame.places);
        let pixels = size[0] * size[1];
        let per_pixel =
            |g: &mut Graph, name: &str, bytes: u64| g.temp_buffer(name, bytes * u64::from(pixels));
        let air = v.foggy() || self.film.scene.film.air.is_some();
        let (mut all_hits, mut first_shown, mut fog, mut first_free) = (Vec::new(), None, None, None);
        for bounce in 0..=frame.bounces {
            frame.bounce = bounce;
            let frame = &*frame;
            let made = start.filter(|_| bounce == 0);
            let hits = match made {
                Some([hits, _]) => hits,
                None => geometry.trace(g, rays, size, bounce > 0),
            };
            all_hits.push(hits);
            if bounce == 1 && start.is_none() {
                let between = Between {
                    frame: *frame,
                    hits: all_hits[0],
                    next: hits,
                    rays,
                    paths,
                    veil,
                };
                geometry.between(g, between);
            }
            let ours = self.ours.full();
            if bounce == 0 && made.is_none() && frame.splits != 0 {
                Bind::new(g, "recall", &ours.recall)
                    .constants("frame", frame)
                    .read("named", v.named)
                    .read("memory", known)
                    .read("bare", bare)
                    .update("rays", rays)
                    .update("hits", hits)
                    .threads(size);
            }

            let shown = made.map_or_else(|| per_pixel(g, "shown", SHOWN), |[_, shown]| shown);
            if bounce == 0 {
                first_shown = Some(shown);
            }
            if made.is_none() {
                self.materials(
                    g, v, frame, geometry.skins(hits), &meshes, pieces,
                    rest, copies, rays, hits, paths, slots, shown,
                );
            }

            let asked = per_pixel(g, "asked", size_of::<Ray>() as u64 * u64::from(places));
            let picks = per_pixel(g, "picks", PICK);
            Bind::new(g, "ask", &ours.ask)
                .constants("frame", frame)
                .read("slots", slots)
                .read("bake_first", bake_first)
                .read("memory", known)
                .read("bare", bare)
                .read("hits", hits)
                .read("rays", rays)
                .read("stage", v.stage)
                .read("lamps", lamps)
                .read("briefs", briefs)
                .read("clusters", clusters)
                .read("spots", v.spots)
                .read("paths", paths)
                .write("asked", asked)
                .write("picks", picks)
                .threads(size);
            let free = geometry.shadow(g, asked, pixels * places);
            first_free.get_or_insert(free);
            let mut fused_air = None;
            if air && made.is_none() {
                if bounce == 0 && frame.half_air != 0 {
                    let half = [size[0].div_ceil(2), size[1].div_ceil(2)];
                    let hpix = u64::from(half[0] * half[1]);
                    let half_veil = g.temp_buffer("air half veil", 16 * hpix);
                    let half_depth = g.temp_buffer("air half depth", 4 * hpix);
                    let (half_hidden, half_shone) = if frame.shafts != 0 {
                        (
                            g.temp_buffer("air half hidden", 16 * hpix),
                            g.temp_buffer("air half shone", 4 * hpix),
                        )
                    } else {
                        (hidden, shone)
                    };
                    Bind::new(g, "air", &ours.air_half)
                        .constants("frame", frame)
                        .fog_wind(v.fog_wind)
                        .read("slots", slots)
                        .read("hits", hits)
                        .read("rays", rays)
                        .read("stage", v.stage)
                        .read("lamps", lamps)
                        .read("briefs", briefs)
                        .read("clusters", clusters)
                        .read("spots", v.spots)
                        .read("free", free)
                        .read("film_values", v.film_air)
                        .read("memory", known)
                        .read("bare", bare)
                        .read("paths", paths)
                        .write("half_veil", half_veil)
                        .write("half_depth", half_depth)
                        .write_if("half_hidden", half_hidden)
                        .write_if("half_shone", half_shone)
                        .threads(half);
                    if frame.splits == 0 && ours.fog.is_none() {
                        fused_air = Some([half_veil, half_depth, half_hidden, half_shone]);
                    } else {
                        Bind::new(g, "air", &ours.air_up)
                            .constants("frame", frame)
                            .read("slots", slots)
                            .read("hits", hits)
                            .read("rays", rays)
                            .read("stage", v.stage)
                            .read("memory", known)
                            .read("bare", bare)
                            .read("half_veil", half_veil)
                            .read("half_depth", half_depth)
                            .read("half_hidden", half_hidden)
                            .read("half_shone", half_shone)
                            .update("paths", paths)
                            .update("light", light)
                            .update("veil", veil)
                            .update("hidden_light", hidden)
                            .update("shone_light", shone)
                            .update("bounced", bounced)
                            .read("dull", dull)
                            .threads(size);
                    }
                } else {
                    Bind::new(g, "air", &ours.air)
                        .constants("frame", frame)
                        .fog_wind(v.fog_wind)
                        .read("slots", slots)
                        .read("hits", hits)
                        .read("rays", rays)
                        .read("stage", v.stage)
                        .read("lamps", lamps)
                        .read("briefs", briefs)
                        .read("clusters", clusters)
                        .read("spots", v.spots)
                        .read("free", free)
                        .read("film_values", v.film_air)
                        .read("memory", known)
                        .read("bare", bare)
                        .update("paths", paths)
                        .update("light", light)
                        .update("veil", veil)
                        .update("hidden_light", hidden)
                        .update("shone_light", shone)
                        .update("bounced", bounced)
                        .read("dull", dull)
                        .threads(size);
                }
            }
            if let (0, None, Some(kernel)) = (bounce, made, &ours.fog) {
                let kept = per_pixel(g, "fog", crate::styles::FOG);
                Bind::new(g, "picture.fog", kernel)
                    .constants("frame", frame)
                    .read("paths", paths)
                    .read("light", light)
                    .read("veil", veil)
                    .write("fog", kept)
                    .threads(size);
                fog = Some(kept);
            }
            let light_kernels = if light_view && bounce == 0 {
                self.neutral_light.as_ref().expect("neutral light view kernels")
            } else {
                &ours.light
            };
            let light_kernel = &light_kernels[usize::from(fused_air.is_some())];
            let mut light_pass = Bind::new(g, "light", light_kernel)
                .constants("frame", frame)
                .read("slots", slots)
                .read("bake_first", bake_first)
                .read("baked", baked)
                .read("rest", rest)
                .read("copy_rest", copies)
                .read("shape_rows", v.shape_rows)
                .read("shape_faces", v.shape_faces)
                .read("hits", hits)
                .read("named", v.named)
                .read("shown", shown)
                .read("stage", v.stage)
                .read("lamps", lamps)
                .read("spots", v.spots)
                .read("asked", asked)
                .read("free", free)
                .read("picks", picks)
                .read("film_values", v.film_light)
                .update("rays", rays)
                .update("paths", paths)
                .update("light", light)
                .update("share", share)
                .update("bounced", bounced)
                .update("dull", dull)
                .update("front", front);
            if let Some([half_veil, half_depth, half_hidden, half_shone]) = fused_air {
                light_pass = light_pass
                    .read("half_veil", half_veil)
                    .read("half_depth", half_depth)
                    .read("half_hidden", half_hidden)
                    .read("half_shone", half_shone)
                    .update("hidden_light", hidden)
                    .update("shone_light", shone);
            }
            light_pass.threads(size);
        }
        Met {
            hits: all_hits,
            shown: first_shown.expect("bounce 0"),
            free: first_free.expect("a path has at least one thing to meet"),
            fog,
        }
    }

    fn finish_values(
        &self,
        state: &FrameState,
    ) -> Result<(rendom_shading::Post, kinds::Sampling), Error> {
        finish_values(self.film.scene, state)
    }

    /// How strong the shafts are at this moment.
    fn shafts_at(&self, state: &FrameState) -> Result<f32, Error> {
        let looks = &self.film.scene.looks;
        let fog = looks.iter().find(|l| is_fog(l.1.kind.as_str()));
        let block = fog.map(|(name, look)| kinds::block(name, look, &state.values));
        Ok(block.transpose()?.map_or(0.0, |b| b.own.fog.shafts))
    }

    /// Empty sums for a picture. The value `focus` of the finish sends the samples after the first ones to where the
    /// noise is. Then a round is not one sample of each pixel, so two things keep all pixels alike: light that may be
    /// kept for each sample ([`Look::repeats`]), and a last pass of the film, which counts the things in each pixel. `state` is that at the
    /// frame's own tick. `samples` says how good the picture is to be; a planned frame reaches that in fewer rounds,
    /// so ask [`Sums::rounds`] how many to draw.
    pub fn sums(
        &self,
        g: &mut Graph,
        size: [u32; 2],
        samples: u32,
        state: &FrameState,
    ) -> Result<Sums, Error> {
        let sampling = self.finish_values(state)?.1;
        let mut sums = Sums::new(g, size, samples);
        sums.focus_off = self.focus_off(state);
        // Upper cap on rounds; calm tiles stop after `first` samples so frames with flat tones end early.
        let first = if self.has_points { FIRST_POINTS } else { self.first };
        let share = if sampling.soften >= 0.5 { 9 } else { 11 };
        let rounds = (samples * share).div_ceil(16).min(samples);
        let alike = self.repeats(state) || self.film.scene.film.picture.is_some();
        if let Some(tile) = tile_of(size)
            && !alike
            && !self.screen_rim()
            && sampling.focus > 0.0
            && rounds > first
            && samples > first
        {
            let pixels = u64::from(size[0] * size[1]);
            let base_extra = samples - first;
            let max_extra = ((samples * 3) / 2).saturating_sub(first).max(base_extra);
            sums.rounds = rounds;
            sums.plan = Some(Plan {
                tile,
                first,
                base_extra,
                max_extra,
                focus: sampling.focus,
                starts: g.temp_buffer("first samples of tiles", 4 * (tiles(size, tile) + 1)),
                marks: g.temp_buffer("marks of pixels", 16 * pixels),
            });
        }
        if !alike && sampling.soften > 0.0 {
            let pixels = u64::from(size[0] * size[1]);
            sums.soft = Some(Soft {
                share: sampling.soften,
                bounced: g.temp_buffer("sum of dull light", 12 * pixels),
                tint: g.temp_buffer("sum of colours", 16 * pixels),
                place: g.temp_buffer("sum of places", 12 * pixels),
                normal: g.temp_buffer("sum of normals", 12 * pixels),
            });
        }
        if has_shafts(self.film.scene) {
            let pixels = u64::from(size[0] * size[1]);
            sums.shafts = Some([
                g.temp_buffer("sum of missing light", 16 * pixels),
                g.temp_buffer("sum of light in fog", 4 * pixels),
            ]);
        }
        if sampling.calm_water > 0.0 {
            sums.calm = Some(Calm {
                share: sampling.calm_water,
                mirrored: g.temp_buffer("sum of mirrored light", 16 * u64::from(size[0] * size[1])),
            });
        }
        Ok(sums)
    }

    /// Adds a round to the sums of the frame. Rounds in the order 0, 1, 2 ...
    pub fn add(&self, g: &mut Graph, seen: &Seen, sums: Sums, m: &Moment) -> Result<(), Error> {
        let planned = sums.plan.filter(|p| m.sample >= p.first);
        let marked = sums.plan.filter(|p| m.sample < p.first);
        let mode = if planned.is_some() {
            2
        } else if marked.is_some() {
            1
        } else {
            0
        };
        let add = Adding {
            size: m.size,
            tile: sums.plan.map_or([1, 1], |p| p.tile),
            sample: m.sample,
            samples: sums.rounds,
            first: sums.plan.map_or(FIRST, |p| p.first),
            softens: sums.soft.map_or(0.0, |s| s.share),
            calms: u32::from(sums.calm.is_some()),
            shafts: u32::from(sums.shafts.is_some()),
        };
        let kernel = &self.ours.full().add[mode][usize::from(sums.soft.is_some())];
        let mut pass = Bind::new(g, "add", kernel)
            .constants("add", &add)
            .read("light", seen.light)
            .read("share", seen.share);
        pass = if m.sample == 0 {
            pass.write("sum", sums.light)
                .write("share_sum", sums.share)
                .write("moments", sums.moments)
        } else {
            pass.update("sum", sums.light)
                .update("share_sum", sums.share)
        };
        pass = match planned {
            Some(plan) => pass.read("starts", plan.starts).update("moments", sums.moments),
            None if m.sample > 0 => pass.update("moments", sums.moments),
            None => pass,
        };
        if let Some(plan) = marked {
            pass = match m.sample {
                0 => pass.write("marks", plan.marks),
                _ => pass.update("marks", plan.marks),
            };
        }
        // a buffer has to be there; nobody reads it without `calms`
        pass = pass.read("front", seen.front);
        pass = match (sums.calm, m.sample) {
            (Some(calm), 0) => pass.write("mirrored", calm.mirrored),
            (Some(calm), _) => pass.update("mirrored", calm.mirrored),
            (None, 0) => pass.write("mirrored", sums.nobody[0]),
            (None, _) => pass.update("mirrored", sums.nobody[0]),
        };
        pass = pass
            .read("hidden_light", seen.hidden)
            .read("shone_light", seen.shone);
        let [hidden, shone] = sums.shafts.unwrap_or([sums.nobody[1], sums.nobody[2]]);
        pass = match m.sample {
            0 => pass.write("hidden_sum", hidden).write("shone_sum", shone),
            _ => pass.update("hidden_sum", hidden).update("shone_sum", shone),
        };
        if marked.is_some() || sums.soft.is_some() {
            pass = pass.read("hits", seen.hits);
        }
        if let Some(soft) = sums.soft {
            pass = pass
                .read("bounced", seen.bounced)
                .read("dull", seen.dull);
            for (name, id) in [
                ("bounced_sum", soft.bounced),
                ("tint", soft.tint),
                ("place_sum", soft.place),
                ("normal_sum", soft.normal),
            ] {
                pass = match m.sample {
                    0 => pass.write(name, id),
                    _ => pass.update(name, id),
                };
            }
        }
        pass.threads(m.size);
        match sums.plan {
            Some(plan) if m.sample + 1 == plan.first => self.plan(g, sums, plan, m),
            _ => Ok(()),
        }
    }

    /// Decides after the first rounds where all others go: slang/plan.slang.
    fn plan(&self, g: &mut Graph, sums: Sums, plan: Plan, m: &Moment) -> Result<(), Error> {
        let step = plan.step(m.size, sums.rounds, 0);
        let [wide, high] = [0, 1].map(|i| m.size[i] / plan.tile[i]);
        let count = tiles(m.size, plan.tile);
        let post = list(g, "post", &[self.finish_values(m.state)?.0]);
        let noise = g.temp_buffer("noise of tiles", 4 * count);
        let wanted = g.temp_buffer("wishes of tiles", 4 * count);
        let rows = g.temp_buffer("wishes of rows", 4 * u64::from(high));
        let rows_before = g.temp_buffer("wishes before rows", 4 * u64::from(high + 1));
        fn pass<'g, 'k>(g: &'g mut Graph, kernel: &'k Kernel, step: &PlanStep) -> Bind<'g, 'k> {
            Bind::new(g, "plan", kernel).constants("plan", step)
        }
        let parts = &self.ours.full().plan;
        pass(g, &parts[0], &step)
            .read("moments", sums.moments)
            .read("sum", sums.light)
            .read("share_sum", sums.share)
            .read("marks", plan.marks)
            .read("post", post)
            .write("noise", noise)
            .threads([wide, high]);
        pass(g, &parts[1], &step)
            .read("noise", noise)
            .write("wanted", wanted)
            .threads([wide, high]);
        pass(g, &parts[2], &step)
            .read("wanted", wanted)
            .write("rows", rows)
            .threads([high, 1]);
        pass(g, &parts[3], &step)
            .read("rows", rows)
            .write("rows_before", rows_before)
            .threads([1, 1]);
        pass(g, &parts[4], &step)
            .read("wanted", wanted)
            .read("rows_before", rows_before)
            .write("starts", plan.starts)
            .threads([high, 1]);
        Ok(())
    }

    /// Smooths the light that matte faces get from all around: see slang/soften.slang.
    fn soften(
        &self,
        g: &mut Graph,
        light: BufferId,
        moments: BufferId,
        soft: Soft,
        state: &FrameState,
        size: [u32; 2],
    ) {
        let step = |far| Soften {
            size,
            far,
            pixel: state.camera.pixel_size(1.0, size[1]),
            eye: state.camera.pos,
            share: soft.share,
        };
        let soften = &self.ours.full().soften;
        let bytes = 16 * u64::from(size[0] * size[1]);
        let mut from = g.temp_buffer("smoothed", bytes);
        Bind::new(g, "soften", &soften[0])
            .constants("soften", &step(1))
            .read("bounced", soft.bounced)
            .read("tint", soft.tint)
            .write("result", from)
            .threads(size);
        for far in [1, 2, 4] {
            let to = g.temp_buffer("smoothed", bytes);
            Bind::new(g, "soften", &soften[1])
                .constants("soften", &step(far))
                .read("tint", soft.tint)
                .read("place_sum", soft.place)
                .read("normal_sum", soft.normal)
                .read("from", from)
                .write("result", to)
                .threads(size);
            from = to;
        }
        let softened = g.temp_buffer("softened sum", 12 * u64::from(size[0] * size[1]));
        Bind::new(g, "soften", &soften[2])
            .constants("soften", &step(1))
            .read("bounced", soft.bounced)
            .read("tint", soft.tint)
            .read("from", from)
            .read("src", light)
            .write("dst", softened)
            .threads(size);
        // Two lightweight 3x3 same-surface despeckle passes (coarse stride 2 then fine stride 1):
        // breaks up 1-3 px firefly/stipple clumps with zero blur on flat edges, 90-deg corners,
        // thin poles, silhouettes, water/mirrors or emissive surfaces.
        let cleaned = g.temp_buffer("despeckled sum", 12 * u64::from(size[0] * size[1]));
        Bind::new(g, "soften", &soften[3])
            .constants("soften", &step(2))
            .read("tint", soft.tint)
            .read("place_sum", soft.place)
            .read("normal_sum", soft.normal)
            .read("moments", moments)
            .read("src", softened)
            .write("sum", cleaned)
            .threads(size);
        Bind::new(g, "soften", &soften[3])
            .constants("soften", &step(1))
            .read("tint", soft.tint)
            .read("place_sum", soft.place)
            .read("normal_sum", soft.normal)
            .read("moments", moments)
            .read("src", cleaned)
            .write("sum", light)
            .threads(size);
    }

    /// Finishes an intermediate picture without changing the light sum used by later samples.
    pub fn preview(
        &self,
        g: &mut Graph,
        mut sums: Sums,
        state: &FrameState,
        size: [u32; 2],
        samples: u32,
        frame: u32,
    ) -> Result<Finished, Error> {
        let copy = g.temp_buffer("preview light sum", 12 * u64::from(size[0] * size[1]));
        g.copy(sums.light, copy);
        sums.light = copy;
        self.finish(g, sums, state, size, samples, frame)
    }

    /// From the sum of `samples` samples to the picture. `state` is that at the frame's own tick.
    #[allow(clippy::too_many_arguments)]
    pub fn finish(
        &self,
        g: &mut Graph,
        sums: Sums,
        state: &FrameState,
        size: [u32; 2],
        samples: u32,
        frame: u32,
    ) -> Result<Finished, Error> {
        if let Some(soft) = sums.soft {
            self.soften(g, sums.light, sums.moments, soft, state, size);
        }
        let ours = self.ours.full();
        if let Some([hidden, shone]) = sums.shafts {
            let strong = self.shafts_at(state)?;
            let step = |far| Shading {
                size,
                far,
                samples,
                strong,
            };
            let mut from = hidden;
            for far in [1, 2, 4, 8, 16] {
                let to = g.temp_buffer("missing light", 16 * u64::from(size[0] * size[1]));
                Bind::new(g, "shade", &ours.shade[1])
                    .constants("shade", &step(far))
                    .read("from", from)
                    .write("result", to)
                    .threads(size);
                from = to;
            }
            Bind::new(g, "shade", &ours.shade[0])
                .constants("shade", &step(1))
                .read("from", from)
                .read("shone", shone)
                .update("sum", sums.light)
                .threads(size);
        }
        if let Some(calm) = sums.calm {
            let picture = |g: &mut Graph, name| g.temp_buffer(name, 16 * u64::from(size[0] * size[1]));
            // Up to 1 only the dots that stand alone, as in all films made before the streaks were evened out: their
            // pictures must stay the same to the last bit. What is above 1 is the share of the evened streaks.
            let part = |share: f32| Calming {
                size,
                share: share.clamp(0.0, 1.0),
                samples,
                pixel: state.camera.pixel_size(1.0, size[1]),
            };
            let (step, streaks) = (part(calm.share), part(calm.share - 1.0));
            let mut even = calm.mirrored;
            if streaks.share > 0.0 {
                let gives = picture(g, "light of rough mirrors");
                even = picture(g, "the same, even");
                Bind::new(g, "calm", &ours.calm[0])
                    .constants("calm", &streaks)
                    .read("mirrored", calm.mirrored)
                    .write("gives", gives)
                    .threads(size);
                Bind::new(g, "calm", &ours.calm[1])
                    .constants("calm", &streaks)
                    .read("mirrored", calm.mirrored)
                    .read("gives", gives)
                    .write("even", even)
                    .update("sum", sums.light)
                    .threads(size);
            }
            let [given, thin, row] = ["light of dots, near", "light of dots, far", "its rows"].map(|name| picture(g, name));
            Bind::new(g, "calm", &ours.calm[2])
                .constants("calm", &step)
                .read("mirrored", even)
                .write("given", given)
                .write("thin", thin)
                .threads(size);
            Bind::new(g, "calm", &ours.calm[3])
                .constants("calm", &step)
                .read("mirrored", even)
                .read("thin", thin)
                .write("row", row)
                .threads(size);
            Bind::new(g, "calm", &ours.calm[4])
                .constants("calm", &step)
                .read("mirrored", even)
                .read("given", given)
                .read("thin", thin)
                .read("row", row)
                .update("sum", sums.light)
                .threads(size);
        }
        let post = self.finish_values(state)?.0;
        // the glow is made in a picture of 480 rows at every size, so it is the same at every size
        let rows = 480.min(size[1]);
        let small = [
            ((size[0] * rows) as f32 / size[1] as f32).round().max(1.0) as u32,
            rows,
        ];
        let f = Finish {
            size,
            small,
            frame,
            share: 1.0 / samples as f32,
            way: 0,
        };
        let post = list(g, "post", &[post]);
        let whole = ImageDesc::new(size[0], size[1], Format::Rgba32Float);
        let tiny = ImageDesc::new(small[0], small[1], Format::Rgba32Float);
        let picture = g.temp_image("mean", whole);
        let share = g.temp_buffer("share", 4 * u64::from(size[0] * size[1]));
        let linear = g.temp_buffer("linear", 12 * u64::from(size[0] * size[1]));
        Bind::new(g, "divide", &ours.divide)
            .constants("finish", &f)
            .read("sum", sums.light)
            .read("share_sum", sums.share)
            .write("share", share)
            .write("result", picture)
            .write("linear", linear)
            .threads(size);
        let start = g.temp_image("small", tiny);
        Bind::new(g, "bloom", &ours.small)
            .constants("finish", &f)
            .read("picture", picture)
            .write("result", start)
            .threads(small);
        let mut glows = Vec::new();
        for ring in 0..3 {
            let (half, full) = (g.temp_image("blur", tiny), g.temp_image("glow", tiny));
            for (way, from, to) in [(0, start, half), (1, half, full)] {
                let f = Finish {
                    way: ring * 2 + way,
                    ..f
                };
                Bind::new(g, "bloom", &ours.blur)
                    .constants("finish", &f)
                    .read("post", post)
                    .read("picture", from)
                    .write("result", to)
                    .threads(small);
            }
            glows.push(full);
        }
        let out = g.temp_buffer("picture", 12 * u64::from(size[0] * size[1]));
        Bind::new(g, "finish", &ours.last)
            .constants("finish", &f)
            .read("post", post)
            .read("picture", picture)
            .read("glow0", glows[0])
            .read("glow1", glows[1])
            .read("glow2", glows[2])
            .write("result", out)
            .threads(size);
        Ok(Finished {
            linear,
            picture: out,
            share,
        })
    }

    /// Packed copy rows are available only when geometry uploaded a copy table.
    pub fn fast_copy_bits(&self) -> u32 {
        self.copies.as_ref().map_or(0, |_| self.film.scene.copy_bits())
    }

    /// Shader sources for the fast rasterizer's tile-masked primary (`EDGE_PASS=0`) and compact edge (`EDGE_PASS=1`)
    /// surface passes, one entry per active material family in this scene.
    pub fn fast_surface_sources(&self, template: ShaderSource) -> Result<Vec<FastSurfaceSpec>, Error> {
        let copy_bits = self.fast_copy_bits();
        let shapes = u32::from(!self.faces.all.is_empty());
        let skins = asks_for_skins(self.film.scene);
        let mut base = with_library(template);
        if copy_bits != 0 {
            base = base.define("COPY_BITS", copy_bits);
        }
        let mut out = Vec::with_capacity(self.surfaces.len());
        for &(f, _) in &self.surfaces {
            let mut s = base
                .clone()
                .define("FAMILY", f.part())
                .define("SHAPES", shapes);
            if !matches!(f, Family::Film(_)) {
                s = s.define("FAMILY_NUMBER", format!("{}u", f.number()));
            }
            if skins {
                s = s.define("MESHES", 1);
            }
            if f == Family::Mesh && self.meshes.has_overpaint {
                s = s.define("HAS_OVERPAINT", 1);
                if self.film.scene.film.picture.is_some() {
                    s = s.define("STYLE_OVERPAINT", 1);
                }
            }
            let film_index = if let Family::Film(i) = f {
                let look = &self.film.scene.looks[&self.film_looks[i as usize]];
                let file = look.surface.as_deref().unwrap_or_default();
                let path = self.film.folder.join(file);
                if !path.is_file() {
                    return Err(Error::new(
                        Failure::NotFound,
                        "look.no_shader",
                        format!("the scene names \"{file}\", but {} is not there", path.display()),
                        "write the file, or correct its name; it is relative to the scene file",
                    ));
                }
                let names = (self.film.names)(self.film.scene, Some(look), &path, self.film.folder)?;
                s = s
                    .with_file("film_surface.slang", include(&path))
                    .with_file("names.slang", names.text)
                    .include_dir(path.parent().unwrap_or(self.film.folder));
                Some(i)
            } else {
                None
            };
            out.push(FastSurfaceSpec {
                family: f.number(),
                pass: f.pass(),
                is_plain: f == Family::Plain,
                is_mesh: f == Family::Mesh,
                film_index,
                primary: s.clone().define("EDGE_PASS", 0),
                edge: s.define("EDGE_PASS", 1),
            });
        }
        Ok(out)
    }

    /// Adds the look shader library and optional `FOG_WIND` define (without unrelated `shade.slang` defines).
    pub fn fast_air_source(&self, template: ShaderSource) -> ShaderSource {
        let mut s = with_library(template);
        if self.fog_wind.is_some() {
            s = s.define("FOG_WIND", 1);
        }
        s
    }

    /// Shader source for `fast/shafts.slang` march pass (`SHAFT_FILTER=0`): attaches only defines read by `shafts.slang`.
    pub fn fast_shaft_source(&self, template: ShaderSource) -> Result<ShaderSource, Error> {
        let scene = self.film.scene;
        let copy_bits = self.fast_copy_bits();
        let mut s = self
            .fast_air_source(template)
            .define("FILM_AIR", u32::from(scene.film.air.is_some()));
        if copy_bits != 0 {
            s = s.define("COPY_BITS", copy_bits);
        }
        if let Some(file) = &scene.film.air {
            let path = self.film.folder.join(file);
            if !path.is_file() {
                return Err(Error::new(
                    Failure::NotFound,
                    "look.no_shader",
                    format!("the scene names \"{file}\", but {} is not there", path.display()),
                    "write the file, or correct its name; it is relative to the scene file",
                ));
            }
            let names = (self.film.names)(scene, None, &path, self.film.folder)?;
            s = s
                .with_file("film_air.slang", include(&path))
                .with_file("names.slang", names.text)
                .include_dir(path.parent().unwrap_or(self.film.folder));
        }
        Ok(s)
    }

    /// Shader sources for the fast rasterizer's fused shade+RT shadow+fog passes (`[primary, edge]`).
    pub fn fast_shade_sources(&self, template: ShaderSource) -> Result<[ShaderSource; 2], Error> {
        let scene = self.film.scene;
        let copy_bits = self.fast_copy_bits();
        let shapes = u32::from(!self.faces.all.is_empty());
        let reflected_layer_fog = scene.looks.iter().any(|(name, look)| {
            if look.kind.as_str() != "air.fog" {
                return false;
            }
            let dense = look.values.iter().find(|(key, _)| key.as_str() == "dense");
            let track = format!("{name}.dense");
            dense.is_none_or(|(_, value)| value[0] > 0.0)
                || scene.tracks.keys().any(|key| key.as_str() == track)
        });
        let mut s = with_library(template)
            .define("SHAFTS", u32::from(has_shafts(scene)))
            .define("SHAPES", shapes)
            .define("REFLECTED_LAYER_FOG", u32::from(reflected_layer_fog))
            .define("FILM_LIGHT", u32::from(scene.film.light.is_some()))
            .define("FILM_AIR", u32::from(scene.film.air.is_some()));
        if self.fog_wind.is_some() {
            s = s.define("FOG_WIND", 1);
        }
        if copy_bits != 0 {
            s = s.define("COPY_BITS", copy_bits);
        }
        let mut names_text: Option<Arc<str>> = None;
        if let Some(file) = &scene.film.light {
            let path = self.film.folder.join(file);
            if !path.is_file() {
                return Err(Error::new(
                    Failure::NotFound,
                    "look.no_shader",
                    format!("the scene names \"{file}\", but {} is not there", path.display()),
                    "write the file, or correct its name; it is relative to the scene file",
                ));
            }
            let names = (self.film.names)(scene, None, &path, self.film.folder)?;
            names_text = Some(names.text);
            s = s
                .with_file("film_light.slang", include(&path))
                .include_dir(path.parent().unwrap_or(self.film.folder));
        }
        if let Some(file) = &scene.film.air {
            let path = self.film.folder.join(file);
            if !path.is_file() {
                return Err(Error::new(
                    Failure::NotFound,
                    "look.no_shader",
                    format!("the scene names \"{file}\", but {} is not there", path.display()),
                    "write the file, or correct its name; it is relative to the scene file",
                ));
            }
            let names = (self.film.names)(scene, None, &path, self.film.folder)?;
            if names_text.is_none() {
                names_text = Some(names.text);
            }
            s = s
                .with_file("film_air.slang", include(&path))
                .include_dir(path.parent().unwrap_or(self.film.folder));
        }
        if let Some(text) = names_text {
            s = s.with_file("names.slang", text);
        }
        Ok([s.clone().define("EDGE_PASS", 0), s.define("EDGE_PASS", 1)])
    }

    /// Does the active fog look use the terrain layer?
    pub fn fast_cold_fog(&self) -> bool {
        uses_cold_fog(self.film.scene)
    }

    /// Can an active light (or baked light zone) contribute a diffuse bounce in Fast?
    pub fn fast_surface_bounce(&self) -> bool {
        let scene = self.film.scene;
        (!scene.light_zones.is_empty()
            || scene.looks.values().any(|look| {
                matches!(
                    look.kind.as_str(),
                    "light.key" | "light.small" | "light.spot"
                )
            }))
            && scene
                .looks
                .iter()
                .find(|(_, look)| look.kind.as_str() == "picture.finish")
                .is_none_or(|(name, look)| {
                    let bounces = look.values.iter().find(|(key, _)| key.as_str() == "bounces");
                    let track = format!("{name}.bounces");
                    bounces.is_none_or(|(_, value)| value[0] > 0.0)
                        || scene.tracks.keys().any(|key| key.as_str() == track)
                })
    }

    /// Can this scene use the Fast key shaft columns at any moment?
    pub fn fast_key_shafts(&self) -> bool {
        let scene = self.film.scene;
        has_shafts(scene)
            && scene.looks.values().any(|look| look.kind.as_str() == "light.key")
            && scene
                .objects
                .iter()
                .any(|object| object.casts && object.seen != rendom_scene::Seen::Mirror)
    }

    /// Whether any `material.screen` look in the scene uses clear glass (`clear > 0` or tracked).
    pub fn fast_clear_screen(&self) -> bool {
        let scene = self.film.scene;
        scene.looks.iter().any(|(name, look)| {
            look.kind.as_str() == kinds::SCREEN
                && (look
                    .values
                    .iter()
                    .any(|(k, v)| k.as_str() == "clear" && v.iter().any(|x| *x > 0.0))
                    || {
                        let track = format!("{name}.clear");
                        scene.tracks.keys().any(|k| k.as_str() == track)
                    })
        })
    }

    /// Whether this scene can use the fast area visibility pass.
    pub fn fast_soft_shadows(&self) -> bool {
        let scene = self.film.scene;
        scene.looks.iter().any(|(name, look)| match look.kind.as_str() {
            "light.small" => true,
            "light.key" => {
                crate::kinds::block(name, look, &BTreeMap::new())
                    .is_ok_and(|b| b.own.key.size > 1.0)
                    || {
                        let track = format!("{name}.size");
                        scene.tracks.keys().any(|key| key.as_str() == track)
                    }
            }
            _ => false,
        })
    }

    /// Uploads all look/lamp/post buffers and builds the lamp & cluster tables for one fast-rasterized frame.
    pub fn fast_stage(&self, g: &mut Graph, m: &Moment, rest: BufferId) -> Result<FastStage, Error> {
        let fog_wind = self.fog_grid(g, m.state, Tick(i64::from(m.tick)))?;
        let v = self.values(g, m, fog_wind)?;
        let frame = self.frame_of(&v, m, false);
        let count = v.places.len().max(1) as u64;
        let lamps = g.temp_buffer("lamps", LAMP * count);
        let briefs = g.temp_buffer("briefs of lamps", BRIEF * count);
        let clusters = g.temp_buffer(
            "clusters of lamps",
            size_of::<Cluster>() as u64 * v.clusters.len().max(1) as u64,
        );
        if v.places.is_empty() {
            g.fill(lamps, 0);
            g.fill(briefs, 0);
            g.fill(clusters, 0);
        } else {
            let at = list_lamps(g, &v.places);
            let balls = list(g, "cluster places", &v.clusters);
            Bind::new(g, "lamps", self.ours.lamps())
                .constants("frame", &frame)
                .read("places", at)
                .read("panes", v.slots[&3])
                .read("screens", v.screens)
                .read("texels", v.texels)
                .write("lamps", lamps)
                .write("briefs", briefs)
                .threads([frame.lamps, 1]);
            Bind::new(g, "lamps", self.ours.clusters())
                .constants("frame", &frame)
                .read("cluster_places", balls)
                .read("briefs", briefs)
                .write("clusters", clusters)
                .threads([frame.clusters, 1]);
        }
        let post = list(g, "post", &[self.finish_values(m.state)?.0]);
        let copies = self.copies.as_ref().map_or(rest, |c| g.buffer(c));
        let mesh_skin_buffers = self
            .meshes
            .buffers
            .iter()
            .map(|(name, buffer)| (*name, g.buffer(buffer)))
            .collect();
        let foggy = v.foggy() || self.film.scene.film.air.is_some();
        let lit_body = v.set.fog.dense > 0.0
            || v.set.fog.bands > 0.0
            || self.film.scene.film.air.is_some();
        let key_shafts = lit_body
            && v.set.fog.shafts > 0.0
            && v.set.key.strength * v.set.fog.key > 0.0
            && v.set.key.colour.iter().any(|&value| value > 0.0);
        let sky = &v.set.sky;
        let moon = &v.set.moon;
        let key = v.set.key.strength > 0.0 && v.set.key.colour.iter().any(|&value| value > 0.0);
        let has_bounce_light = key || frame.lamps > 0 || frame.spots > 0;
        let has_zones = !self.film.scene.light_zones.is_empty();
        let indirect = (frame.bounces > 0 || sky.fill.into_iter().chain(sky.low).any(|v| v > 1e-5))
            && (has_bounce_light
                || has_zones
                || sky.fill.into_iter().chain(sky.low).chain(sky.high).chain(sky.glow).any(|v| v > 0.0)
                || (moon.bright > 0.0 && moon.halo > 0.0 && moon.colour.iter().any(|&v| v > 0.0)));
        // Rank emitters independently of the camera and receiver so a moving
        // light does not switch between soft and hard shadows across a surface.
        let mut soft_shadows = [NONE; 2];
        let mut strength = [0.0; 2];
        let luma = [0.2126, 0.7152, 0.0722];
        if key && v.set.key.size > 1.0 {
            soft_shadows[0] = NONE - 1;
            strength[0] = f32::INFINITY;
        }
        // Dense lamp arrays already choose a single caster per receiver.
        // Keep that policy for those arrays, where global ranking would also
        // change which lights cast a shadow.
        if frame.lamps <= 8 {
            // Compare fill lamps at one metre with the full strength of an
            // unpooled key. A weak accent need not consume a visibility slot.
            let minimum = if v.set.key.pool >= 1_000_000.0 {
                0.1 * v.set.key.strength * dot(v.set.key.colour, luma)
            } else {
                0.0
            };
            for (i, lamp) in v.places.iter().enumerate() {
                if lamp.pane != NONE || lamp.radius <= 0.001 {
                    continue;
                }
                let power = dot(lamp.colour, luma);
                if power <= minimum {
                    continue;
                }
                let brighter = |slot: usize| {
                    power > strength[slot]
                        || (power == strength[slot]
                            && v.places.get(soft_shadows[slot] as usize).is_some_and(|other| lamp.index < other.index))
                };
                if brighter(0) {
                    soft_shadows[1] = soft_shadows[0];
                    strength[1] = strength[0];
                    soft_shadows[0] = i as u32;
                    strength[0] = power;
                } else if brighter(1) {
                    soft_shadows[1] = i as u32;
                    strength[1] = power;
                }
            }
        }
        Ok(FastStage {
            frame,
            fog_wind,
            stage: v.stage,
            named: v.named,
            part_named: v.part_named,
            mesh_looks: v.mesh_looks,
            slots: [v.slots[&0], v.slots[&1], v.slots[&2], v.slots[&3], v.slots[&4]],
            casts: v.casts,
            screens: v.screens,
            texels: v.texels,
            spots: v.spots,
            film: v.film,
            film_air: v.film_air,
            film_light: v.film_light,
            shape_rows: v.shape_rows,
            shape_faces: v.shape_faces,
            lamps,
            briefs,
            clusters,
            post,
            copies,
            mesh_skin_buffers,
            foggy,
            key_shafts,
            cold_fog: v.set.fog.cold > 0.0 && v.set.fog.dense > 0.0,
            indirect,
            soft_shadows,
            shadow_carriers: soft_shadows.map(|i| v.places.get(i as usize).map_or(0, |l| l.carrier)),
            bounce_objects: if frame.bounces > 0 && (has_bounce_light || has_zones) {
                frame.objects
            } else {
                0
            },
            lamp_looks: v.lamp_looks,
        })
    }

    /// Runs the 3-ring bloom pyramid on `mean` (`Rgba32Float`), returning the three glow images and their resolution.
    pub fn fast_bloom(
        &self,
        g: &mut Graph,
        mean: ImageId,
        post: BufferId,
        size: [u32; 2],
        frame: u32,
    ) -> ([ImageId; 3], [u32; 2]) {
        let rows = 480.min(size[1]);
        let small = [
            ((size[0] * rows) as f32 / size[1] as f32).round().max(1.0) as u32,
            rows,
        ];
        let f = Finish {
            size,
            small,
            frame,
            share: 1.0,
            way: 0,
        };
        let tiny = ImageDesc::new(small[0], small[1], Format::Rgba32Float);
        let start = g.temp_image("small", tiny);
        Bind::new(g, "bloom", self.ours.small())
            .constants("finish", &f)
            .read("picture", mean)
            .write("result", start)
            .threads(small);
        let mut glows = Vec::with_capacity(3);
        for ring in 0..3 {
            let (half, full) = (g.temp_image("blur", tiny), g.temp_image("glow", tiny));
            for (way, from, to) in [(0, start, half), (1, half, full)] {
                let f = Finish {
                    way: ring * 2 + way,
                    ..f
                };
                Bind::new(g, "bloom", self.ours.blur())
                    .constants("finish", &f)
                    .read("post", post)
                    .read("picture", from)
                    .write("result", to)
                    .threads(small);
            }
            glows.push(full);
        }
        ([glows[0], glows[1], glows[2]], small)
    }

    /// Runs the 3-ring bloom pyramid in `Rgba16Float` and merges all 3 weighted rings into one
    /// `Rgba16Float` image at `small` resolution so full-resolution finish does a single hardware bilinear sample.
    pub fn fast_bloom_combined(
        &self,
        g: &mut Graph,
        mean: ImageId,
        post: BufferId,
        size: [u32; 2],
        frame: u32,
    ) -> (ImageId, [u32; 2]) {
        let rows = 480.min(size[1]);
        let small = [
            ((size[0] * rows) as f32 / size[1] as f32).round().max(1.0) as u32,
            rows,
        ];
        let f = Finish {
            size,
            small,
            frame,
            share: 1.0,
            way: 0,
        };
        let tiny = ImageDesc::new(small[0], small[1], Format::Rgba16Float);
        let start = g.temp_image("small", tiny);
        Bind::new(g, "bloom", self.ours.small())
            .constants("finish", &f)
            .read("picture", mean)
            .write("result", start)
            .threads(small);
        let mut glows = Vec::with_capacity(3);
        for ring in 0..3 {
            let (half, full) = (g.temp_image("blur", tiny), g.temp_image("glow", tiny));
            for (way, from, to) in [(0, start, half), (1, half, full)] {
                let f = Finish {
                    way: ring * 2 + way,
                    ..f
                };
                Bind::new(g, "bloom", self.ours.blur())
                    .constants("finish", &f)
                    .read("post", post)
                    .read("picture", from)
                    .write("result", to)
                    .threads(small);
            }
            glows.push(full);
        }
        let combined = g.temp_image("glow combined", tiny);
        Bind::new(g, "bloom", self.ours.combine_glow())
            .constants("finish", &f)
            .read("post", post)
            .read("glow0", glows[0])
            .read("glow1", glows[1])
            .read("glow2", glows[2])
            .write("result", combined)
            .threads(small);
        (combined, small)
    }

    /// Runs the engine's float3 sRGB finish pass using a pre-combined bloom image + hardware linear sampler.
    #[allow(clippy::too_many_arguments)]
    pub fn fast_finish_rgb32f_combined(
        &self,
        g: &mut Graph,
        mean: ImageId,
        glow: ImageId,
        post: BufferId,
        size: [u32; 2],
        small: [u32; 2],
        frame: u32,
    ) -> BufferId {
        let f = Finish {
            size,
            small,
            frame,
            share: 1.0,
            way: 0,
        };
        let out = g.temp_buffer("picture", 12 * u64::from(size[0] * size[1]));
        Bind::new(g, "finish", self.ours.last_combined())
            .constants("finish", &f)
            .read("post", post)
            .read("picture", mean)
            .read("glow", glow)
            .sampler("linear_sampler", rendom_gpu::Filter::Linear)
            .write("result", out)
            .threads(size);
        out
    }

    /// Runs the engine's float3 sRGB finish pass (`bloom + tone_curve + grain`) for 16-bit PNG / EXR output.
    #[allow(clippy::too_many_arguments)]
    pub fn fast_finish_rgb32f(
        &self,
        g: &mut Graph,
        mean: ImageId,
        glows: [ImageId; 3],
        post: BufferId,
        size: [u32; 2],
        small: [u32; 2],
        frame: u32,
    ) -> BufferId {
        let f = Finish {
            size,
            small,
            frame,
            share: 1.0,
            way: 0,
        };
        let out = g.temp_buffer("picture", 12 * u64::from(size[0] * size[1]));
        Bind::new(g, "finish", &self.ours.full().last)
            .constants("finish", &f)
            .read("post", post)
            .read("picture", mean)
            .read("glow0", glows[0])
            .read("glow1", glows[1])
            .read("glow2", glows[2])
            .write("result", out)
            .threads(size);
        out
    }
}

/// One active material family for the fast rasterizer's surface evaluation passes.
pub struct FastSurfaceSpec {
    /// Family number (`Family::number()`).
    pub family: u32,
    /// Pass name for GPU profiling.
    pub pass: &'static str,
    /// True for `Family::Plain`, which is the first surface pass (writes `shown`).
    pub is_plain: bool,
    /// True for `Family::Mesh` (`FAMILY == 7`).
    pub is_mesh: bool,
    /// Index into `FastStage::film` when this family is a `material.film` look.
    pub film_index: Option<u32>,
    /// Tile-masked primary surface shader (`EDGE_PASS=0`).
    pub primary: ShaderSource,
    /// Compact edge surface shader (`EDGE_PASS=1`).
    pub edge: ShaderSource,
}

/// All per-frame look buffers needed by the fast rasterizer + RT shadow/bounce path.
pub struct FastStage {
    pub frame: LookFrame,
    pub fog_wind: Option<FogGrid>,
    pub stage: BufferId,
    pub named: BufferId,
    pub part_named: BufferId,
    pub mesh_looks: BufferId,
    pub slots: [BufferId; 5],
    pub casts: BufferId,
    pub screens: BufferId,
    pub texels: BufferId,
    pub spots: BufferId,
    pub film: BTreeMap<u32, BufferId>,
    pub film_air: BufferId,
    pub film_light: BufferId,
    pub shape_rows: BufferId,
    pub shape_faces: BufferId,
    pub lamps: BufferId,
    pub briefs: BufferId,
    pub clusters: BufferId,
    pub post: BufferId,
    pub copies: BufferId,
    pub mesh_skin_buffers: Vec<(&'static str, BufferId)>,
    pub foggy: bool,
    pub key_shafts: bool,
    pub cold_fog: bool,
    pub indirect: bool,
    /// Two emitters for the fast visibility grid. MAX is empty, MAX-1 is the key.
    pub soft_shadows: [u32; 2],
    pub shadow_carriers: [u32; 2],
    pub bounce_objects: u32,
    /// Look name corresponding to each entry in `lamps` (`0..frame.lamps`), for `LightMode` filtering.
    pub lamp_looks: Vec<Name>,
}

pub(crate) fn finish_values(
    scene: &Scene,
    state: &FrameState,
) -> Result<(rendom_shading::Post, kinds::Sampling), Error> {
    let mut looks = scene.looks.iter();
    let found = looks.find(|l| l.1.kind.as_str() == "picture.finish");
    // A colour that has paled comes back by no light, so a film that shows pictures keeps bright colours as they are,
    // on the screen and in its mirror image, unless its finish says otherwise.
    let shows = |o: &Object| {
        let look = scene.looks.get(&o.look);
        look.is_some_and(|look| look.kind.as_str() == kinds::SCREEN)
    };
    let keeps = scene.objects.iter().chain(scene.model_objects()).any(shows);
    let settle = |mut post: rendom_shading::Post| {
        let free = |value: &str| keeps && !crate::speed::named(scene, value);
        if free("fade_colour") {
            post.fade_colour = 0.0;
        }
        if free("saturation") {
            post.saturation = 1.0;
        }
        post
    };
    let Some((name, look)) = found else {
        let mut sampling = Own::default().finish;
        crate::speed::settle(scene, &mut sampling);
        return Ok((settle(rendom_shading::Look::default().post), sampling));
    };
    let mut block = kinds::block(name, look, &state.values)?;
    crate::speed::settle(scene, &mut block.own.finish);
    Ok((settle(block.shading.post), block.own.finish))
}

/// Does the value `bake` of the finish ask for baked light at this moment?
pub fn wants_bake(scene: &Scene, state: &FrameState) -> bool {
    finish_values(scene, state).is_ok_and(|v| v.1.bake >= 0.5)
}

/// The name of the track that moves the light from night to dawn. All other lights must stand still for a bake,
/// this one need not: everything between two skies is a mix of both.
pub fn dawn_track(scene: &Scene) -> Option<Name> {
    let mut looks = scene.looks.iter();
    let (name, _) = looks.find(|(_, look)| look.kind.as_str() == "light.sky")?;
    let track = Name::new(&format!("{name}.dawn")).ok()?;
    scene.tracks.contains_key(&track).then_some(track)
}

fn list_lamps(g: &mut Graph, places: &[LampAt]) -> BufferId {
    let id = g.temp_buffer("lamp places", size_of_val(places) as u64);
    g.upload(id, places);
    id
}
