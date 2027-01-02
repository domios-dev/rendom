//! The passes that build the ray structures and answer rays.

use crate::bodies::Bodies;
use crate::cache::GeometryCache;
use crate::copies::{self, Copies};
pub use crate::copies::CopyRowInfo;
use crate::foliage::{FoliageActorParams, FoliageWindFrame, FoliageWindSource, FoliageWindState};
use crate::meshes::{self, Meshes};
use crate::world::{CAMERA, Field, LIGHT, MIRROR, SHADOW, Seen, World, refused};
use crate::forms::with_forms;
use crate::{Plane, SLANG_FOLDER};
use bytemuck::{Pod, Zeroable};
use rendom_core::math::Vec3;
use rendom_core::{Digest, Hit, PieceNow, PieceRest, Ray, Tick};
use rendom_gpu::{Accel, Buffer, Device, InstanceShapes, Kernel, Memory, Result, ShapeRef, ShapeTable};
use rendom_graph::{AccelId, BufferId, Finished, Graph, Kernels, Readback};
use rendom_shader::ShaderSource;
use rendom_shading::Stone;
use serde::Serialize;
use std::path::Path;
use std::sync::Arc;

/// Bytes of a [`Ray`] on the card.
pub const RAY_BYTES: u64 = size_of::<Ray>() as u64;
/// Bytes of a [`Hit`] on the card.
pub const HIT_BYTES: u64 = size_of::<Hit>() as u64;
/// Bytes of a [`PieceNow`] on the card.
pub const PIECE_BYTES: u64 = size_of::<PieceNow>() as u64;
/// A box for [`Moment::field`] when nobody knows where the field ends. Slower than a true one.
pub const EVERYWHERE: [Vec3; 2] = [[-1e5; 3], [1e5; 3]];
/// The buffer a film's field may read, by the module `names` of the renderer.
pub(crate) const VALUES: &str = "film_values";
/// The length of a row of shadow rays: the card takes at most 65,535 groups in one direction.

/// Static Cluster-LOD meshlet metadata for one mesh draw, referencing GPU-resident buffers in [`RasterData::lod_meshlets`].
#[derive(Clone, Debug)]
pub struct RasterMeshletData {
    pub hierarchy: Arc<rendom_mesh::MeshletHierarchy>,
    /// Per-meshlet starting triangle offset relative to `lod_tri_base`.
    pub meshlet_first_tri: Arc<[u32]>,
    /// Per-meshlet triangle count (`<= 64`).
    pub meshlet_tri_counts: Arc<[u32]>,
    /// Base triangle offset in GPU-resident `lod_triangles`.
    pub lod_tri_base: u32,
    /// Base meshlet index in GPU-resident `lod_meshlet_first_tri` / `lod_meshlet_parts`.
    pub lod_meshlet_base: u32,
}

/// Draw metadata for one mesh piece row (static, rigid-moving, or GPU-skinned).
#[derive(Clone, Debug)]
pub struct RasterMeshDraw {
    pub row: u32,
    pub first_triangle: u32,
    /// Number of opaque triangles (`0..solid_count`). Triangles `solid_count..triangle_count` require alpha-mask testing.
    pub solid_count: u32,
    pub triangle_count: u32,
    pub first_corner: u32,
    /// `true` when this row is guaranteed static at rest (`PieceRest`) for the current frame
    /// (not driven by operators, simulation, or skeletal skinning).
    pub is_static: bool,
    /// Cached Cluster-LOD metadata for heavy static meshes (`>= 16,384` tris) whose triangles live GPU-resident in VRAM.
    pub meshlets: Option<RasterMeshletData>,
}

/// One hardware-instanced mesh draw batch for `Build::Copies` referencing a `Build::Mesh` model.
#[derive(Clone, PartialEq, Eq)]
pub struct RasterInstancedMeshDraw {
    pub first_triangle: u32,
    /// Number of opaque triangles (`0..solid_count`). Triangles `solid_count..triangle_count` require alpha-mask testing.
    pub solid_count: u32,
    pub triangle_count: u32,
    pub first_corner: u32,
    pub rows: Vec<u32>,
}

/// Zero-copy view of the current sample's GPU geometry buffers and TLASes for hardware rasterization
/// and inline hardware RT ray-query shading.
#[derive(Clone)]
pub struct RasterData {
    pub rest: BufferId,
    pub now: BufferId,
    pub planes: BufferId,
    pub plane_count: u32,
    pub flying: AccelId,
    pub landed: AccelId,
    pub unlit: AccelId,
    pub has_flying: bool,
    pub has_landed: bool,
    pub has_unlit: bool,
    pub meshes: Option<[BufferId; 6]>,
    pub cuts: Option<[BufferId; 4]>,
    pub patterns: Option<[BufferId; 2]>,
    /// GPU-resident static Cluster-LOD buffers `(lod_triangles, lod_meshlet_first_tri, Option<lod_meshlet_parts>)`.
    pub lod_meshlets: Option<(BufferId, BufferId, Option<BufferId>)>,
    pub mesh_draws: Vec<RasterMeshDraw>,
    pub instanced_mesh_draws: Arc<[RasterInstancedMeshDraw]>,
    /// The batch row arrays in order, packed in a persistent buffer when available.
    pub instanced_mesh_rows: Option<BufferId>,
    pub box_rows: Vec<u32>,
}

type MeshDrawKey = (u32, u32, u32, u32);

#[derive(Default)]
struct PreparedRasterRange {
    mesh_rows: Vec<u32>,
    box_rows: Vec<u32>,
    batches: Vec<RasterInstancedMeshDraw>,
    prototypes: std::collections::HashMap<u32, Option<MeshDrawKey>>,
}

/// Prepared raster rows for one scene. Active range order is part of the cache key.
#[derive(Default)]
pub struct RasterGatherCache {
    skip_ranges: Vec<(u32, u32)>,
    order: Vec<[u32; 2]>,
    ranges: std::collections::HashMap<[u32; 2], PreparedRasterRange>,
    batches: Arc<[RasterInstancedMeshDraw]>,
    resident_rows: Option<Buffer>,
    resident_submitted: bool,
}

impl RasterGatherCache {
    /// Marks the current copy rows ready after the graph that writes them has been submitted.
    pub fn submitted(&mut self) {
        self.resident_submitted = self.resident_rows.as_ref().is_some_and(Buffer::is_filled);
    }
}

/// The time of one sample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Moment {
    /// From `sample_tick`.
    pub tick: Tick,
    /// Number of the frame.
    pub frame: u32,
    /// Two corners of a box, along the world's axes, that holds the whole field at this moment.
    /// What sticks out of it is cut off.
    pub field: [Vec3; 2],
    /// Size of a pixel one metre in front of the camera: `Camera::pixel_size(1.0, height)`. It
    /// decides how far away stones still carry their relief. 0: everywhere, which is slow.
    pub pixel: f32,
    /// The buffer `film_values`, if the field asks for one.
    pub values: Option<BufferId>,
    /// The lean of each copy at this moment, a `float3` for each row of the world. `None`: that of its table.
    pub lean: Option<BufferId>,
}

/// Makes kernels of shaders: [`Kernels`], or what a renderer has of its own.
pub trait Compile {
    /// The last good version, if this source has been compiled before.
    fn kernel(&mut self, source: &ShaderSource) -> Result<Kernel>;

    /// All of these will be asked for next: whoever can compiles them beside each other. Mistakes come with
    /// [`Compile::kernel`].
    fn ahead(&mut self, _sources: &[&ShaderSource]) {}
}

impl Compile for Kernels {
    fn kernel(&mut self, source: &ShaderSource) -> Result<Kernel> {
        let id = self.add(source.clone())?;
        Ok(self.get(id).clone())
    }
}

/// What a frame has asked, and how the marches ended.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct Counts {
    /// Rays of all trace and shadow passes; places without a ray are not counted.
    pub rays: u64,
    /// Rays that came into the box of the field and marched.
    pub marched: u64,
    /// Marches that had no steps left. Their hit is a guess.
    pub ran_out: u64,
    /// Rays with numbers no ray can have. They met nothing; somebody wrote them wrongly.
    pub refused: u64,
    /// Rays that went along the relief of a stone.
    pub carved: u64,
    /// Those of them that had no steps left.
    pub carved_ran_out: u64,
    /// One camera hit reported by the marcher while still outside the field.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub field_limit: Option<FieldLimitHit>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct FieldLimitHit {
    pub object: u32,
    pub tick: i32,
    pub place: Vec3,
    pub distance_m: f32,
}

impl Counts {
    /// The share of the marched rays that ran out of steps, 0 to 1.
    pub fn ran_out_share(&self) -> f64 {
        self.ran_out as f64 / self.marched.max(1) as f64
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct Range {
    pub start: u32,
    pub first_row: u32,
    pub rows: u32,
    pub object: u32,
    pub seen: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InstanceParams {
    shape: ShapeRef,
    count: u32,
    range_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WorldParams {
    size: [u32; 2],
    tick: i32,
    frame: u32,
    field_low: Vec3,
    steps: u32,
    field_high: Vec3,
    planes: u32,
    has_flying: u32,
    has_landed: u32,
    rays: u32,
    pixel: f32,
    seen: u32,
    seen_dull: u32,
    has_unlit: u32,
    only_unlit: u32,
    each: u32,
    widest: f32,
    has_boxes: u32,
    goes_on: u32,
    first_body: u32,
}

/// Everything rays can meet, on the card.
///
/// Graphs have to be started in the order in which [`Geometry::frame`] was called for them;
/// [`Geometry::finish`] notices when they were not.
pub struct Geometry {
    gpu: Device,
    sources: [ShaderSource; 7],
    /// Bits of a body in the row of a hit in a copy, 0 without copies.
    copy_bits: u32,
    kernels: FrameKernels,
    shape: ShapeRef,
    empty: Accel,
    rest: Buffer,
    /// Depth of the relief and the stone of each object.
    relief: [Buffer; 2],
    stones: Vec<Option<Stone>>,
    planes: Buffer,
    plane_count: u32,
    /// First row and number of rows of each object.
    objects: Vec<[u32; 2]>,
    /// The bits of their rays.
    seen: Vec<u32>,
    /// Does light notice them?
    casts: Vec<bool>,
    /// Is this object a skinned mesh (never placed in the static `landed` TLAS)?
    skinned: Vec<bool>,
    has_field: bool,
    flying: Option<Accel>,
    landed: Landed,
    /// What light does not notice, landed or not. In a structure of its own, because the order in which a structure
    /// is built decides which of two stones that share a face is met: snow may have no say in that.
    unlit: Option<Accel>,
    /// The bodies that are no boxes, if there are any.
    bodies: Option<Bodies>,
    /// Models and their copies, if there are any.
    copies: Option<Copies>,
    /// Meshes of triangles, if there are any.
    meshes: Option<Arc<Meshes>>,
    /// Does a look ask which triangle was met?
    skins: bool,
    /// What an instance may point to: the unit box and every model.
    shapes: InstanceShapes,
    steps: u32,
    /// Whether this geometry was opened for `Way::Fast` (skipping ray-traced `trace`/`layers`/`mask`, and `shadow` unless points need it).
    fast_only: bool,
    fast_need_shadow: bool,
    /// When `true` (`Way::Fast` without water reflections), `unlit` TLAS is never traced so skip allocating it.
    skip_unlit: bool,
}

/// The second structure, and what is known of its content.
struct Landed {
    accel: Option<Accel>,
    rows: Vec<u32>,
    /// A new number for each other content. The card writes it beside the structure.
    version: u32,
    /// A finished frame has shown that this version was really built.
    sure: bool,
    /// Holds the version that was built last on the card.
    stamp: Buffer,
}

/// The kernels of one frame, so that a reload cannot change it under way.
#[derive(Clone)]
pub(crate) struct FrameKernels {
    flying: Kernel,
    landed: Kernel,
    trace: Option<Kernel>,
    wire: Option<Kernel>,
    shadow: Option<Kernel>,
    pub layers: Option<Kernel>,
    pub mask: Option<Kernel>,
    /// Only for a film with copies.
    lean: Option<Kernel>,
    /// Only for a film with skinned meshes.
    skin: Option<Kernel>,
    /// Only for a film with wind-mapped foliage meshes.
    foliage: Option<Kernel>,
    water: Option<Kernel>,
}

/// The geometry of one frame, while its graph is written. First [`Now::sample`] for a moment,
/// then the questions about that moment, then the next moment; [`Now::end`] after the last.
#[must_use = "end() and Geometry::finish() belong to every frame"]
pub struct Now {
    pub(crate) kernels: FrameKernels,
    pub(crate) graph_rest: BufferId,
    /// First row and number of rows of each object.
    pub(crate) objects: Vec<[u32; 2]>,
    /// Number of rows at rest from the top of each object (excluding skinned actors, independent of `casts`).
    static_rows: Vec<u32>,
    pub(crate) landed_ranges: Vec<Range>,
    pub(crate) unused_now: Buffer,
    pub(crate) now: Option<BufferId>,
    shape: ShapeRef,
    shape_table: BufferId,
    flying: AccelId,
    landed: AccelId,
    unlit: AccelId,
    unlit_ranges: Vec<Range>,
    relief: [BufferId; 2],
    /// `shape_of` and the other three, as in shape.slang.
    bodies: Option<([BufferId; 4], f32, bool)>,
    /// `letters` and `letter_grid`, as in letters.slang.
    words: Option<[BufferId; 2]>,
    /// `form_rest` and the other three, as in forms.slang.
    forms: Option<[BufferId; 4]>,
    /// `mesh_of` and the others, as in meshes::NAMES.
    meshes: Option<[BufferId; 6]>,
    /// What pictures cut out of them, as in world.slang.
    cuts: Option<[BufferId; 4]>,
    /// Baked `pattern_point` of meshes that carry `_RENDOM_PATTERN`.
    patterns: Option<[BufferId; 2]>,
    /// GPU-resident static Cluster-LOD buffers `(lod_triangles, lod_meshlet_first_tri, Option<lod_meshlet_parts>)`.
    lod_meshlets: Option<(BufferId, BufferId, Option<BufferId>)>,
    skins: bool,
    /// The forms of those that change with time, and any skinned mesh actors.
    forms_of: Option<Arc<Meshes>>,
    /// Bone matrices uploaded for the next sample's skinned meshes, if supplied by the caller.
    skin_bones: Option<BufferId>,
    /// Wind state & brush obstacles for the next sample's foliage actors, if supplied by the caller.
    foliage_wind: Option<(FoliageWindState, BufferId, BufferId)>,
    /// `copy_rest` and the other two, and the row of the first body.
    pub(crate) copies: Option<([BufferId; 3], u32)>,
    /// `copy_rest` with the lean of the tables; the first of `copies` is that of the moment.
    copy_rest: Option<BufferId>,
    /// CPU copy of each piece row's copy info (`first == u32::MAX` when not a copy).
    copies_row_info: Option<Arc<Vec<CopyRowInfo>>>,
    planes: BufferId,
    plane_count: u32,
    counts: BufferId,
    stamp: BufferId,
    flying_ranges: Vec<Range>,
    version: u32,
    steps: u32,
    only_landed: bool,
    fast_mode: bool,
    fast_reflections: bool,
    pub(crate) moment: Option<Moment>,
    read: Option<[Readback; 2]>,
}

/// Camera axes and pixel width for the mesh-edge query.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
pub struct WireCamera {
    pub right: [f32; 3],
    pub pixel: f32,
    pub forward: [f32; 3],
    pub unused: f32,
    pub up: [f32; 3],
    pub unused2: f32,
}

fn total(ranges: &[Range]) -> u32 {
    ranges.iter().map(|r| r.rows).sum()
}

/// The ranges that are not empty, counted on.
fn ranges(rows: impl Iterator<Item = (u32, u32, u32)>) -> Vec<Range> {
    let mut start = 0;
    let mut out = Vec::new();
    for (object, first_row, rows) in rows.filter(|r| r.2 > 0) {
        out.push(Range {
            start,
            first_row,
            rows,
            object,
            seen: Seen::Both.bits(true),
        });
        start += rows;
    }
    out
}

/// For each object the greatest depth of its relief, 0 without any, and its stone.
fn relief(gpu: &Device, stones: &[Option<Stone>]) -> Result<[Buffer; 2]> {
    let depth = |stone: &Option<Stone>| {
        stone.map_or(0.0, |s| {
            // as `stone_reach` in stone.slang
            let reach = s.hew_depth * 1.2 + s.layer_depth * 0.67 + s.grain_depth * 0.8;
            let chips = if s.chip_share > 0.0 {
                s.chip_depth
            } else {
                0.0
            };
            reach.max(chips).max(s.bevel)
        })
    };
    // a buffer cannot be empty
    let mut depths: Vec<f32> = stones.iter().map(depth).collect();
    depths.resize(depths.len().max(1), 0.0);
    let plain = Stone::zeroed();
    let mut stones: Vec<Stone> = stones.iter().map(|s| s.unwrap_or(plain)).collect();
    stones.resize(stones.len().max(1), plain);
    Ok([
        gpu.upload("depth of the relief", &depths)?,
        gpu.upload("stones", &stones)?,
    ])
}

/// The first `counts` rows of each object.
pub(crate) fn top_ranges(objects: &[[u32; 2]], counts: &[usize]) -> Result<Vec<Range>> {
    if counts.len() != objects.len() {
        return refused(
            "geometry.landed",
            format!(
                "landed rows for {} objects, the world has {}",
                counts.len(),
                objects.len()
            ),
            "Give one number for each object with pieces, in the order of the world.",
        );
    }
    let pairs = || objects.iter().zip(counts).enumerate();
    if let Some((i, ([_, rows], n))) = pairs().find(|(_, ([_, rows], n))| **n > *rows as usize) {
        return refused(
            "geometry.landed",
            format!("{n} rows of object {i} are said to have landed, it has {rows}"),
            "Use rendom_motion::Motion::landed with the table of the same object.",
        );
    }
    Ok(ranges(
        pairs().map(|(i, ([first, _], n))| (i as u32, *first, *n as u32)),
    ))
}

fn full(path: &Path) -> Result<String> {
    let path = std::path::absolute(path).unwrap_or_else(|_| path.into());
    if !path.is_file() {
        return refused(
            "geometry.no_field",
            format!("the distance field {} is not there", path.display()),
            "Correct \"film\": {\"distance\": ...} in the scene.",
        );
    }
    Ok(path.to_string_lossy().replace('\\', "/"))
}

/// The film's file as a module of its own, so that its helpers cannot collide with ours.
///
/// Then `import film_field;` gives `fieldAt(place, moment)`. Without a field, `FIELD` is 0.
pub fn with_field(source: ShaderSource, field: Option<&Field>) -> Result<ShaderSource> {
    let mut source = source.include_dir(rendom_core::SLANG_FOLDER);
    for (name, text) in rendom_shading::slang_files() {
        source = source.with_file(name, text);
    }
    let Some(field) = field else {
        return Ok(source.define("FIELD", 0));
    };
    let file = full(&field.file)?;
    let mask = field.live_objects.as_ref().map_or_else(String::new, |ids| {
        let accepted = ids.iter().map(|id| format!("p.object == {id}u")).collect::<Vec<_>>().join(" || ");
        let accepted = if accepted.is_empty() { "false" } else { &accepted };
        // Keep a conservative positive step when the closest label is masked.
        format!("if (!({accepted})) {{ p.object = 0u; p.distance = abs(p.distance); }}")
    });
    let text = format!(
        "module film_field;\nimport film;\n#include \"{file}\"\n\
         public FieldPoint fieldAt(float3 place, FilmMoment moment) {{ FieldPoint p = film_distance(place, moment); {mask} return p; }}\n"
    );
    let folder = Path::new(&file).parent().unwrap_or(Path::new("."));
    let mut source = source
        .define("FIELD", 1)
        .define("FIELD_MASK", u32::from(field.live_objects.is_some()))
        .with_file("film_field.slang", text)
        .include_dir(folder);
    for folder in &field.folders {
        source = source.include_dir(folder);
    }
    for (name, text) in &field.files {
        source = source.with_file(name, text.as_str());
    }
    Ok(source)
}

fn with_skins(trace: ShaderSource, skins: bool) -> ShaderSource {
    match skins {
        false => trace,
        true => trace.define("SKINS", 1),
    }
}

fn with_patterns(trace: ShaderSource, patterns: bool) -> ShaderSource {
    match patterns {
        false => trace,
        true => trace.define("PATTERNS", 1),
    }
}

/// The passes of a film that has these things. `meshes`: are there some, and do pictures cut something out of them?
///
/// `bits`: those of a body in the row of a hit in a copy, 0 without copies.
fn sources(field: Option<&Field>, shapes: bool, words: bool, meshes: Option<bool>, patterns: bool, skins: bool, bits: u32) -> Result<[ShaderSource; 7]> {
    let source = |name: &str| ShaderSource::file(format!("{SLANG_FOLDER}/{name}.slang"));
    let plain = |name: &str| source(name).include_dir(rendom_core::SLANG_FOLDER);
    let with_copy_bits = |s: ShaderSource| match bits {
        0 => s,
        bits => s.define("COPY_BITS", bits),
    };
    let with_world_defines = |mut s: ShaderSource| {
        s = s.define("SHAPES", u32::from(shapes));
        if words {
            s = s.define("LETTERS", 1);
        }
        match meshes {
            None => {}
            Some(false) => s = s.define("MESHES", 1),
            Some(true) => s = s.define("MESHES", 1).define("CUTS", 1),
        }
        with_copy_bits(s)
    };
    let inst = |landed: u32| {
        let mut s = plain("instances")
            .define("LANDED", landed)
            .define("SHAPES", u32::from(shapes));
        if meshes.is_some() {
            s = s.define("MESHES", 1);
        }
        with_copy_bits(s)
    };
    let trace = with_field(source("trace"), field)?;
    let trace = with_skins(trace, meshes.is_some() && skins);
    let trace = with_patterns(trace, meshes.is_some() && patterns);
    let trace = with_world_defines(trace);
    let shadow = with_world_defines(with_field(source("shadow"), field)?);
    let layers = with_copy_bits(with_field(source("layers"), field)?);
    let mask = with_copy_bits(plain("mask"));
    let lean = with_copy_bits(plain("lean"));
    Ok([inst(0), inst(1), trace, shadow, layers, mask, lean])
}

fn skin_source() -> ShaderSource {
    ShaderSource::file(format!("{SLANG_FOLDER}/skin.slang")).include_dir(rendom_core::SLANG_FOLDER)
}

fn foliage_source() -> ShaderSource {
    ShaderSource::file(format!("{SLANG_FOLDER}/foliage_wind.slang")).include_dir(rendom_core::SLANG_FOLDER)
}

impl FrameKernels {
    #[allow(clippy::too_many_arguments)]
    fn new(
        sources: &[ShaderSource; 7],
        copies: bool,
        skinned: bool,
        foliage: bool,
        water: bool,
        fast_only: bool,
        fast_need_shadow: bool,
        compile: &mut dyn Compile,
    ) -> Result<Self> {
        let [flying, landed, trace, shadow, layers, mask, lean] = sources;
        let skin_src = skinned.then(skin_source);
        let fol_src = foliage.then(foliage_source);
        let water_src = water.then(crate::water::source);
        let need_trace = !fast_only;
        let need_shadow = !fast_only || fast_need_shadow;
        let need_layers = !fast_only;
        let need_mask = !fast_only;

        let mut batch: Vec<&ShaderSource> = Vec::with_capacity(10);
        if need_trace {
            batch.push(trace);
        }
        if need_shadow {
            batch.push(shadow);
        }
        if need_layers {
            batch.push(layers);
        }
        batch.push(flying);
        batch.push(landed);
        if need_mask {
            batch.push(mask);
        }
        if copies {
            batch.push(lean);
        }
        if let Some(ref s) = skin_src {
            batch.push(s);
        }
        if let Some(ref s) = fol_src {
            batch.push(s);
        }
        if let Some(ref s) = water_src {
            batch.push(s);
        }
        compile.ahead(&batch);

        Ok(Self {
            flying: compile.kernel(flying)?,
            landed: compile.kernel(landed)?,
            trace: need_trace.then(|| compile.kernel(trace)).transpose()?,
            wire: None,
            shadow: need_shadow.then(|| compile.kernel(shadow)).transpose()?,
            layers: need_layers.then(|| compile.kernel(layers)).transpose()?,
            mask: need_mask.then(|| compile.kernel(mask)).transpose()?,
            lean: copies.then(|| compile.kernel(lean)).transpose()?,
            skin: skin_src.as_ref().map(|s| compile.kernel(s)).transpose()?,
            foliage: fol_src.as_ref().map(|s| compile.kernel(s)).transpose()?,
            water: water_src.as_ref().map(|s| compile.kernel(s)).transpose()?,
        })
    }
}

impl Geometry {
    /// Compiles the same first-hit query with an additional mesh edge coverage output.
    pub fn prepare_wire(&mut self, compile: &mut dyn Compile) -> Result<()> {
        if self.kernels.wire.is_none() {
            let [_, _, trace, ..] = &self.sources;
            self.kernels.wire = Some(compile.kernel(&trace.clone().define("WIRE_VIEW", 1))?);
        }
        Ok(())
    }

    /// Brings a world to the card and compiles the shaders, the film's field among them.
    pub fn new(gpu: &Device, compile: &mut dyn Compile, world: &World) -> Result<Self> {
        Self::new_with_cache(gpu, compile, world, None)
    }

    /// Brings a world to the card, reusing resident GPU mesh buffers, compacted static BLASes,
    /// and constant base acceleration structures from `cache` when unchanged.
    pub fn new_with_cache(
        gpu: &Device,
        compile: &mut dyn Compile,
        world: &World,
        cache: Option<&mut GeometryCache>,
    ) -> Result<Self> {
        Self::new_with_pools(gpu, compile, world, &[], false, false, cache)
    }

    /// Brings a world to the card for `Way::Fast`, skipping ray-traced `trace`, `layers`, `mask`
    /// (and `shadow` when `need_shadow` is false) so cold startup compiles only TLAS-building kernels.
    pub fn new_fast_with_cache(
        gpu: &Device,
        compile: &mut dyn Compile,
        world: &World,
        need_shadow: bool,
        cache: Option<&mut GeometryCache>,
    ) -> Result<Self> {
        Self::new_with_pools(gpu, compile, world, &[], true, need_shadow, cache)
    }

    /// Brings a world and its displaced pool meshes to the card.
    pub fn new_with_pools(
        gpu: &Device,
        compile: &mut dyn Compile,
        world: &World,
        pools: &[crate::water::Pool],
        fast_only: bool,
        fast_need_shadow: bool,
        mut cache: Option<&mut GeometryCache>,
    ) -> Result<Self> {
        world.check()?;
        let bodies = Bodies::new(gpu, world)?;
        let meshes = Meshes::new_cached(gpu, world, pools, cache.as_deref_mut())?;
        let mut shapes = meshes.as_ref().map_or_else(ShapeTable::default, |m| m.shapes.clone());
        let copies = Copies::new(gpu, world, meshes.as_deref(), &mut shapes)?;
        let bits = copies.as_ref().map_or(0, |c| c.bits);
        let words = bodies.as_ref().is_some_and(|bodies| bodies.words.is_some());
        let patterns = meshes.as_ref().is_some_and(|m| m.patterns().is_some());
        let mut sources = sources(world.field.as_ref(), bodies.is_some(), words, meshes.as_ref().map(|m| m.cuts().is_some()), patterns, world.skins, bits)?;
        if !pools.is_empty() {
            for source in &mut sources {
                *source = source.clone().define("POOL_MESHES", 1u32);
            }
        }
        if bodies.as_ref().is_some_and(|bodies| bodies.forms.is_some()) {
            for source in &mut sources[2..4] {
                *source = with_forms(source.clone(), &world.forms)?;
            }
        }
        let skinned = meshes.as_ref().is_some_and(|m| m.has_skinned());
        let foliage = meshes.as_ref().is_some_and(|m| m.has_foliage());
        let water = !pools.is_empty();
        let kernels = FrameKernels::new(&sources, bits > 0, skinned, foliage, water, fast_only, fast_need_shadow, compile)?;

        let mut rest: Vec<PieceRest> = Vec::new();
        let mut objects = Vec::new();
        let mut rows = 0;
        for pieces in &world.pieces {
            objects.push([rows, pieces.rest.len() as u32]);
            rows += pieces.rest.len() as u32;
            if world.joined.is_none() {
                rest.extend_from_slice(pieces.rest);
            }
        }
        if world.joined.is_none() {
            rest.extend(copies::bodies(world));
        }
        let of_models = world.models.iter().flat_map(|model| &model.pieces);
        let stones = world.pieces.iter().chain(of_models).map(|p| p.stone);
        let stones: Vec<Option<Stone>> = stones.collect();
        let mut planes = world.planes.clone();
        // a buffer cannot be empty; nobody reads these
        rest.resize(rest.len().max(1), PieceRest::zeroed());
        planes.resize(planes.len().max(1), Plane::zeroed());

        let (shape, empty) = if let Some(c) = cache.as_deref_mut()
            && let (Some(shape), Some(empty)) = (&c.unit_box, &c.empty)
        {
            (shape.clone(), empty.clone())
        } else {
            let shape = gpu.unit_box()?;
            let empty = gpu.empty_scene_accel()?;
            if let Some(c) = cache.as_deref_mut() {
                c.unit_box = Some(shape.clone());
                c.empty = Some(empty.clone());
            }
            (shape, empty)
        };
        let shape = shapes.push(shape);
        Ok(Self {
            sources,
            copy_bits: bits,
            kernels,
            shape,
            empty,
            rest: match &world.joined {
                Some(joined) => joined.clone(),
                None => gpu.upload("pieces at rest", &rest)?,
            },
            relief: relief(gpu, &stones)?,
            stones,
            planes: gpu.upload("planes", &planes)?,
            plane_count: world.planes.len() as u32,
            objects,
            seen: world.pieces.iter().map(|p| p.seen.bits(p.casts)).collect(),
            casts: world.pieces.iter().map(|p| p.casts).collect(),
            skinned: world
                .pieces
                .iter()
                .map(|p| p.shapes.mesh.is_some_and(|m| m.skeleton.is_some() || m.foliage.is_some())
                    || pools.iter().any(|pool| p.shapes.mesh_key == Some(pool.mesh)))
                .collect(),
            has_field: world.field.is_some(),
            flying: None,
            unlit: None,
            bodies,
            copies,
            skins: world.skins && meshes.is_some(),
            meshes,
            shapes: gpu.upload_shapes(shapes)?,
            landed: Landed {
                accel: None,
                rows: Vec::new(),
                version: 0,
                sure: false,
                stamp: gpu.buffer("landed version", 16, Memory::Device)?,
            },
            steps: 256,
            fast_only,
            fast_need_shadow,
            skip_unlit: false,
            gpu: gpu.clone(),
        })
    }

    /// Skips allocating the unused `unlit` TLAS in `Way::Fast` when no water reflections trace it.
    pub fn set_skip_unlit(&mut self, skip: bool) {
        self.skip_unlit = skip;
    }

    /// Takes the newest good kernels, after `Kernels::reload`. Frames under way keep theirs.
    pub fn reload(&mut self, compile: &mut dyn Compile) -> Result<()> {
        let skinned = self.meshes.as_ref().is_some_and(|m| m.has_skinned());
        let foliage = self.meshes.as_ref().is_some_and(|m| m.has_foliage());
        let water = self.meshes.as_ref().is_some_and(|m| !m.water.is_empty());
        self.kernels = FrameKernels::new(
            &self.sources,
            self.copy_bits > 0,
            skinned,
            foliage,
            water,
            self.fast_only,
            self.fast_need_shadow,
            compile,
        )?;
        Ok(())
    }

    /// The rows of all objects together: the length of the buffer of [`PieceNow`].
    pub fn rows(&self) -> u32 {
        self.objects.iter().map(|[_, rows]| rows).sum()
    }

    /// Where the rows of an object begin in the buffer of [`PieceNow`].
    pub fn first_row(&self, object: usize) -> Option<u32> {
        self.objects.get(object).map(|o| o[0])
    }

    /// The records at rest of all rows, for the passes that move the pieces.
    pub fn rest(&self) -> &Buffer {
        &self.rest
    }

    /// Other values for the stone of an object, from the next frame on. Nothing is compiled.
    pub fn set_stone(&mut self, object: usize, stone: Option<Stone>) -> Result<()> {
        let Some(place) = self.stones.get_mut(object) else {
            return refused(
                "geometry.no_object",
                format!("there is no object {object} with pieces"),
                "Count the objects in the order of World::pieces.",
            );
        };
        *place = stone;
        self.relief = relief(&self.gpu, &self.stones)?;
        Ok(())
    }

    /// Does the film have a distance field?
    pub fn has_field(&self) -> bool {
        self.has_field
    }

    /// The most steps of a march, 256 when nobody changes it. It changes the picture.
    pub fn set_steps(&mut self, steps: u32) {
        self.steps = steps.max(1);
    }

    /// Memory of the shapes, in bytes: a number for each piece, the planes and edges of each different body, and the
    /// layers of letters.
    pub fn shape_bytes(&self) -> u64 {
        let words = self.bodies.iter().flat_map(|b| &b.words);
        let words = words.flat_map(|w| &w.buffers);
        let buffers = self.bodies.iter().flat_map(|b| &b.buffers).chain(words);
        buffers.map(Buffer::size).sum()
    }

    /// Memory of the models and of what is known of each copy, in bytes, without the records at rest.
    pub fn copies_bytes(&self) -> u64 {
        self.copies.as_ref().map_or(0, Copies::bytes)
    }

    /// Static per-row copy transform info (`first == u32::MAX` when not a copy).
    pub fn copy_row_info(&self) -> Option<&[CopyRowInfo]> {
        self.copies.as_ref().map(|c| c.row_info.as_slice())
    }

    /// Static mesh triangle range `(first_triangle, solid_count, triangle_count, first_corner)` for a mesh row at rest.
    pub fn mesh_draw_for_row(&self, row: u32) -> Option<(u32, u32, u32, u32)> {
        self.meshes.as_ref()?.draw_for_row(row, Tick(0))
    }

    /// For passes that read hits through `rest.slang`: the value of `COPY_BITS` they are compiled with, and the buffer
    /// `copy_rest`. `None`: the film has no copies.
    pub fn copies(&self) -> Option<(u32, &Buffer)> {
        self.copies.as_ref().map(|c| (c.bits, &c.buffers[0]))
    }

    /// Memory of all meshes with their ray structures, in bytes.
    pub fn mesh_bytes(&self) -> u64 {
        self.meshes.as_ref().map_or(0, |m| m.bytes())
    }

    /// The number of a mesh of the world in the buffers `meshes` and `mesh_of`, counted from 0.
    pub fn mesh_number(&self, mesh: &rendom_mesh::Mesh) -> Option<usize> {
        self.meshes.as_ref()?.number(mesh)
    }

    /// Comparison-only mesh identities in buffer order (one per static unique mesh, one per skinned actor).
    pub fn mesh_entries(&self) -> Vec<*const rendom_mesh::Mesh> {
        self.meshes.as_ref().map_or_else(Vec::new, |m| {
            m.entries().iter().copied().map(std::ptr::without_provenance).collect()
        })
    }

    /// Content digests of each mesh entry in buffer order, when provided via `Shapes::mesh_key`.
    pub fn mesh_entry_keys(&self) -> Vec<Option<Digest>> {
        self.meshes.as_ref().map_or_else(Vec::new, |m| m.entry_keys().to_vec())
    }

    /// Are any meshes present in this geometry?
    pub fn has_meshes(&self) -> bool {
        self.meshes.is_some()
    }

    pub fn has_pool_meshes(&self) -> bool {
        self.meshes.as_ref().is_some_and(|meshes| !meshes.water.is_empty())
    }

    /// Do any meshes carry `alphaMode: MASK` cut-out textures?
    pub fn has_cuts(&self) -> bool {
        self.meshes.as_ref().is_some_and(|m| m.cuts().is_some())
    }

    /// Do any meshes in this geometry carry baked rest pattern coordinates?
    pub fn has_mesh_patterns(&self) -> bool {
        self.meshes.as_ref().is_some_and(|m| m.patterns().is_some())
    }

    /// Are any static meshes equipped with GPU-resident Cluster-LOD meshlet index buffers?
    pub fn has_lod_meshlets(&self) -> bool {
        self.meshes.as_ref().is_some_and(|m| m.lod_gpu().is_some())
    }

    /// Do any GPU-resident Cluster-LOD static meshes carry multiple parts (`part_index != 0`)?
    pub fn has_lod_parts(&self) -> bool {
        self.meshes
            .as_ref()
            .and_then(|m| m.lod_gpu())
            .is_some_and(|l| l.meshlet_parts.is_some())
    }

    /// Are any meshes of the world driven by a skeleton?
    pub fn has_skinned_meshes(&self) -> bool {
        self.meshes.as_ref().is_some_and(|m| m.has_skinned())
    }

    /// Are any standalone meshes driven by foliage wind?
    pub fn has_foliage_meshes(&self) -> bool {
        self.meshes.as_ref().is_some_and(|m| m.has_foliage())
    }

    /// Different bodies on the card. Equal shapes are stored once.
    pub fn shape_count(&self) -> usize {
        self.bodies.as_ref().map_or(0, |b| b.count)
    }

    /// How many values the named shapes of all objects have together.
    pub fn form_count(&self) -> usize {
        let bodies = self.bodies.as_ref();
        bodies.and_then(|b| b.forms.as_ref()).map_or(0, |f| f.values)
    }

    /// Memory of the ray structures with their scratch room, in bytes.
    pub fn structure_bytes(&self) -> u64 {
        let accels = [&self.flying, &self.landed.accel, &self.unlit];
        accels.into_iter().flatten().map(Accel::bytes).sum()
    }

    /// Begins a frame. A mesh whose form still changes after this frame opens has not landed, however still it stands.
    /// `landed` has for each object the number of rows, from the top, that rest
    /// while the shutter is open (`rendom_motion::Motion::landed`).
    pub fn frame(&mut self, g: &mut Graph, landed: &[usize]) -> Result<Now> {
        top_ranges(&self.objects, landed)?;
        let static_rows: Vec<u32> = landed
            .iter()
            .zip(&self.skinned)
            .map(|(&n, &skinned)| if skinned { 0 } else { n as u32 })
            .collect();
        // none of those that light does not notice, nor any skinned mesh, counts as landed
        let landed = effective_landed(landed, &self.casts, &self.skinned);
        let mut down = top_ranges(&self.objects, &landed)?;
        let above = |lit: bool| {
            let objects = self.objects.iter().zip(&landed).enumerate();
            let objects = objects.filter(|(i, _)| self.casts[*i] == lit);
            ranges(
                objects
                    .map(|(i, ([first, rows], n))| (i as u32, first + *n as u32, rows - *n as u32)),
            )
        };
        let (mut up, mut unlit) = (above(true), above(false));
        for range in down.iter_mut().chain(&mut up).chain(&mut unlit) {
            range.seen = self.seen[range.object as usize];
        }
        let all = self.rows();
        let kernels = self.kernels.clone();

        let flying = match total(&up) {
            0 => self.empty.clone(),
            n => {
                room(
                    &self.gpu,
                    &self.shapes,
                    "flying pieces",
                    &mut self.flying,
                    n,
                    all,
                )?
                .0
            }
        };
        let alone = if self.skip_unlit {
            self.empty.clone()
        } else {
            match total(&unlit) {
                0 => self.empty.clone(),
                n => {
                    room(
                        &self.gpu,
                        &self.shapes,
                        "unlit pieces",
                        &mut self.unlit,
                        n,
                        all,
                    )?
                    .0
                }
            }
        };
        let graph_rest = g.buffer(&self.rest);
        let bodies = self.bodies.as_ref();
        let bodies = bodies.map(|b| (b.buffers.each_ref().map(|b| g.buffer(b)), b.widest, b.boxes));
        let shape_of = bodies.map(|(buffers, ..)| buffers[0]);
        let words = self.bodies.as_ref().and_then(|b| b.words.as_ref());
        let words = words.map(|w| w.buffers.each_ref().map(|b| g.buffer(b)));
        let forms = self.bodies.as_ref().and_then(|b| b.forms.as_ref());
        let forms = forms.map(|f| f.buffers.each_ref().map(|b| g.buffer(b)));
        let meshes = self.meshes.as_ref();
        let meshes = meshes.map(|m| m.buffers.each_ref().map(|b| g.buffer(b)));
        let copies = self.copies.as_ref();
        let copies = copies.map(|c| (c.buffers.each_ref().map(|b| g.buffer(b)), c.first_body));
        let shape_table = g.buffer(self.shapes.buffer());
        let stamp = g.buffer(&self.landed.stamp);
        let rows: Vec<u32> = landed.iter().map(|n| *n as u32).collect();
        let l = &mut self.landed;
        if l.rows != rows || l.version == 0 {
            l.rows = rows;
            l.version += 1;
            l.sure = false;
        }
        let landed = match total(&down) {
            0 => self.empty.clone(),
            n => {
                let (accel, new) = room(
                    &self.gpu,
                    &self.shapes,
                    "landed pieces",
                    &mut l.accel,
                    n,
                    all,
                )?;
                l.sure &= !new;
                accel
            }
        };
        let landed = g.accel(&landed);
        if !l.sure {
            if total(&down) > 0 {
                let build = Build {
                    kernel: &kernels.landed,
                    names: ["place landed", "build landed"],
                    ranges: &down,
                    shape: self.shape,
                    shape_table,
                    shape_of,
                    meshes,
                    copies,
                };
                build.add(g, graph_rest, None, landed);
            }
            g.fill(stamp, l.version);
        }
        let counts = g.temp_buffer("ray counts", 80);
        g.fill(counts, 0);
        Ok(Now {
            kernels,
            graph_rest,
            objects: self.objects.clone(),
            static_rows,
            landed_ranges: down,
            unused_now: self.rest.clone(),
            now: None,
            shape: self.shape,
            shape_table,
            flying: g.accel(&flying),
            unlit: g.accel(&alone),
            unlit_ranges: unlit,
            landed,
            relief: [0, 1].map(|i| g.buffer(&self.relief[i])),
            bodies,
            words,
            forms,
            meshes,
            cuts: self.meshes.as_ref().and_then(|m| Some(m.cuts()?.each_ref().map(|b| g.buffer(b)))),
            patterns: self.meshes.as_ref().and_then(|m| Some(m.patterns()?.each_ref().map(|b| g.buffer(b)))),
            lod_meshlets: self.meshes.as_ref().and_then(|m| {
                let lod = m.lod_gpu()?;
                Some((
                    g.buffer(&lod.triangles),
                    g.buffer(&lod.meshlet_first_tri),
                    lod.meshlet_parts.as_ref().map(|b| g.buffer(b)),
                ))
            }),
            skins: self.skins,
            forms_of: self.meshes.clone(),
            skin_bones: None,
            foliage_wind: None,
            copies,
            copy_rest: copies.map(|(buffers, _)| buffers[0]),
            copies_row_info: self.copies.as_ref().map(|c| Arc::clone(&c.row_info)),
            planes: g.buffer(&self.planes),
            plane_count: self.plane_count,
            counts,
            stamp,
            flying_ranges: up,
            version: l.version,
            steps: self.steps,
            only_landed: false,
            fast_mode: false,
            fast_reflections: false,
            moment: None,
            read: None,
        })
    }

    /// What a finished frame has counted. Call it for every frame: it also proves that the
    /// landed pieces were those of this frame, and until then they are built again each time.
    pub fn finish(&mut self, done: &Finished, now: Now) -> Result<Counts> {
        let Some([counts, stamp]) = now.read else {
            return refused(
                "geometry.not_ended",
                format!("{}: Now::end was not called", done.report.frame),
                "Call end after the last pass of the frame that asks the geometry.",
            );
        };
        let version = done.values::<u32>(stamp)?[0];
        if version != now.version {
            self.landed.sure = false;
            return refused(
                "geometry.wrong_order",
                format!(
                    "{}: the landed pieces were those of another frame",
                    done.report.frame
                ),
                "Start graphs in the order in which Geometry::frame was called; draw this frame again.",
            );
        }
        if now.version == self.landed.version {
            self.landed.sure = true;
        }
        let words = done.values::<u64>(counts)?;
        let hit: &[u32] = bytemuck::cast_slice(&words[6..]);
        Ok(Counts {
            rays: words[0],
            marched: words[1],
            ran_out: words[2],
            refused: words[3],
            carved: words[4],
            carved_ran_out: words[5],
            field_limit: (hit[0] != 0).then(|| FieldLimitHit {
                object: hit[1],
                tick: hit[2] as i32,
                place: [hit[3], hit[4], hit[5]].map(f32::from_bits),
                distance_m: f32::from_bits(hit[6]),
            }),
        })
    }
}

/// A structure with room for `need` instances: the old one if it fits, neither too small nor
/// much too large. True: it is new and empty.
fn room(
    gpu: &Device,
    shapes: &InstanceShapes,
    name: &str,
    old: &mut Option<Accel>,
    need: u32,
    all: u32,
) -> Result<(Accel, bool)> {
    if let Some(old) = old
        && old.capacity() >= need
        && old.capacity() / 4 <= need.max(4096)
    {
        return Ok((old.clone(), false));
    }
    let most = (need.next_multiple_of(4096) + need / 4).min(all).max(need);
    let new = gpu.scene_accel(name, most, shapes)?;
    *old = Some(new.clone());
    Ok((new, true))
}

/// Writes instances for some ranges of rows and builds a structure of them.
struct Build<'a> {
    kernel: &'a Kernel,
    names: [&'a str; 2],
    ranges: &'a [Range],
    shape: ShapeRef,
    shape_table: BufferId,
    shape_of: Option<BufferId>,
    meshes: Option<[BufferId; 6]>,
    copies: Option<([BufferId; 3], u32)>,
}

impl Build<'_> {
    fn add(&self, g: &mut Graph, rest: BufferId, now: Option<BufferId>, into: AccelId) {
        let count = total(self.ranges);
        let list = g.temp_buffer("ranges of rows", size_of_val(self.ranges) as u64);
        g.upload(list, self.ranges);
        let instances = g.temp_instances("instances", count);
        let params = InstanceParams {
            shape: self.shape,
            count,
            range_count: self.ranges.len() as u32,
        };
        let mut pass = g
            .pass(self.names[0], self.kernel)
            .constants("params", &params)
            .read("rest", rest)
            .read("ranges", list)
            .read("shape_table", self.shape_table)
            .write("instances", instances);
        if let Some(now) = now {
            pass = pass.read("now", now);
        }
        if let Some(shape_of) = self.shape_of {
            pass = pass.read("shape_of", shape_of);
        }
        if let Some([of, meshes, ..]) = self.meshes {
            pass = pass.read(meshes::NAMES[0], of).read(meshes::NAMES[1], meshes);
        }
        if let Some(([copy_rest, models, _], _)) = self.copies {
            pass = pass
                .read("copy_rest", copy_rest)
                .read("copy_models", models);
        }
        pass.threads([count, 1, 1]);
        g.build_scene(self.names[1], into, instances, count);
    }
}

impl Now {
    /// Goes to the moment of a sample. `places` holds a [`PieceNow`] for each row of the world
    /// at that moment; landed rows are not read and may hold anything. It may only be left out
    /// when all pieces have landed and light notices all of them ([`Pieces::casts`](crate::Pieces::casts)).
    pub fn sample(
        &mut self,
        g: &mut Graph,
        places: Option<BufferId>,
        moment: Moment,
    ) -> Result<()> {
        let flying = total(&self.flying_ranges) + total(&self.unlit_ranges);
        if flying > 0 && places.is_none() {
            return refused(
                "geometry.no_places",
                format!("{flying} pieces have not landed, but nobody says where they are"),
                "Give the buffer of PieceNow that the operators wrote.",
            );
        }
        if i32::try_from(moment.tick.0).is_err() {
            return refused(
                "geometry.tick",
                format!("tick {} is more than twelve hours away", moment.tick.0),
                "Give the tick from sample_tick.",
            );
        }
        let [low, high] = moment.field;
        if !(0..3).all(|i| low[i] <= high[i] && low[i].is_finite() && high[i].is_finite()) {
            return refused(
                "geometry.field_box",
                format!("{low:?} to {high:?} is no box for the field"),
                "Give the lowest corner first, or EVERYWHERE.",
            );
        }
        if !(moment.pixel >= 0.0 && moment.pixel.is_finite()) {
            return refused(
                "geometry.pixel",
                format!("a pixel cannot be {} m large", moment.pixel),
                "Give Camera::pixel_size(1.0, height), or 0 for relief everywhere.",
            );
        }
        if let (Some(lean), Some(kernel), Some((buffers, _))) =
            (moment.lean, &self.kernels.lean, &mut self.copies)
        {
            let count: u32 = self.objects.iter().map(|[_, rows]| rows).sum();
            let now = g.temp_buffer("copies now", copies::BYTES * u64::from(count));
            g.pass("lean", kernel)
                .constants("params", &count)
                .read("copy_rest", self.copy_rest.expect("there are copies"))
                .read("rest", self.graph_rest)
                .read("lean", lean)
                .write("copies_now", now)
                .threads([count, 1, 1]);
            buffers[0] = now;
        }
        if let (Some(meshes_arc), Some(skin_kernel), Some(mesh_bufs)) =
            (&self.forms_of, &self.kernels.skin, &self.meshes)
            && let Some(skinning) = &meshes_arc.skinning
        {
            let bones_buf = match self.skin_bones.take() {
                Some(buf) => buf,
                None => {
                    let bones = skinning.default_bones(moment.tick);
                    let buf = g.temp_buffer("skinned mesh bones", size_of_val(bones.as_slice()) as u64);
                    g.upload(buf, &bones);
                    buf
                }
            };
            let rest_bufs = skinning.rest_buffers.each_ref().map(|b| g.buffer(b));
            for actor in &skinning.actors {
                let blas_corners = g.buffer(&actor.blas_corners);
                let blas = g.accel(&actor.blas);
                let params = meshes::SkinParams {
                    middle: actor.middle,
                    count: actor.corner_count,
                    size: actor.size,
                    first_rest: actor.first_rest,
                    first_out: actor.first_out,
                    first_bone: actor.first_bone,
                    skin_mode: u32::from(actor.skeleton.skin_mode == rendom_mesh::SkinMode::Dual),
                    _pad: 0,
                };
                g.pass("skin mesh", skin_kernel)
                    .constants("params", &params)
                    .read("rest_places", rest_bufs[0])
                    .read("rest_normals", rest_bufs[1])
                    .read("skin_weights", rest_bufs[2])
                    .read("bones", bones_buf)
                    .write("blas_corners", blas_corners)
                    .update("mesh_corners", mesh_bufs[3])
                    .update("mesh_normals", mesh_bufs[4])
                    .threads([actor.corner_count, 1, 1]);
                if self.fast_mode {
                    g.refit_mesh("refit skinned mesh", blas);
                } else {
                    g.build_mesh("build skinned mesh", blas);
                }
            }
        }
        if let (Some(meshes_arc), Some(fol_kernel), Some(mesh_bufs)) =
            (&self.forms_of, &self.kernels.foliage, &self.meshes)
            && let Some(foliage) = &meshes_arc.foliage
            && let Some((wind_state, sources_buf, obstacles_buf)) = self.foliage_wind.take()
        {
            let rest_bufs = foliage.rest_buffers.each_ref().map(|b| g.buffer(b));
            for actor in &foliage.actors {
                let blas_corners = g.buffer(&actor.blas_corners);
                let blas = g.accel(&actor.blas);
                let params = FoliageActorParams {
                    middle: actor.middle,
                    count: actor.corner_count,
                    size: actor.size,
                    first_rest: actor.first_rest,
                    world_origin: actor.world_origin,
                    first_out: actor.first_out,
                    world_turn: actor.world_turn,
                    world_scale: actor.world_scale,
                    first_branch: actor.first_branch,
                    species: actor.species,
                    root_pivot: actor.root_pivot,
                    branch_count: actor.branch_count,
                    seed: actor.seed,
                    kind_brushes: actor.kind_brushes,
                    gust_boost: 0.0,
                    _pad: 0,
                };
                g.pass("foliage wind", fol_kernel)
                    .constants("params", &params)
                    .constants("wind_state", &wind_state)
                    .read("rest_places", rest_bufs[0])
                    .read("rest_normals", rest_bufs[1])
                    .read("wind_corners", rest_bufs[2])
                    .read("wind_branches", rest_bufs[3])
                    .read("wind_sources", sources_buf)
                    .read("brush_obstacles", obstacles_buf)
                    .write("blas_corners", blas_corners)
                    .update("mesh_corners", mesh_bufs[3])
                    .update("mesh_normals", mesh_bufs[4])
                    .threads([actor.corner_count, 1, 1]);
                if self.fast_mode {
                    g.refit_mesh("refit foliage mesh", blas);
                } else {
                    g.build_mesh("build foliage mesh", blas);
                }
            }
        }
        if let (Some(meshes), Some(kernel), Some(buffers)) =
            (&self.forms_of, &self.kernels.water, &self.meshes)
        {
            for pool in &meshes.water {
                pool.record(g, kernel, moment.tick, buffers[3], buffers[4]);
            }
        }
        if let (Some(now), Some(buffers)) = (self.forms_of.as_ref().and_then(|m| m.at(moment.tick)), &mut self.meshes) {
            let list = g.temp_buffer("meshes now", now.len() as u64);
            g.upload(list, &now);
            buffers[1] = list;
        }
        let both = [
            (["place", "build"], &self.flying_ranges, self.flying),
            (
                ["place unlit", "build unlit"],
                &self.unlit_ranges,
                self.unlit,
            ),
        ];
        for (idx, (names, ranges, into)) in both.into_iter().enumerate() {
            if ranges.is_empty() || (self.fast_mode && !self.fast_reflections && idx == 1) {
                continue;
            }
            let build = Build {
                kernel: &self.kernels.flying,
                names,
                ranges,
                shape: self.shape,
                shape_table: self.shape_table,
                shape_of: self.bodies.map(|(buffers, ..)| buffers[0]),
                meshes: self.meshes,
                copies: self.copies,
            };
            build.add(g, self.graph_rest, places, into);
        }
        self.now = places;
        self.moment = Some(moment);
        Ok(())
    }

    /// From now on the named shapes have these values: a number for each value of each object, in the order of the world,
    /// as in [`Form::values`](crate::Form::values). Nothing is compiled. Without a named shape nobody reads them.
    pub fn form_values(&mut self, values: BufferId) {
        if let Some([_, own, ..]) = &mut self.forms {
            *own = values;
        }
    }

    /// Uploads foliage wind state, sources, and character brush obstacles for the next [`Now::sample`].
    pub fn foliage_wind(&mut self, g: &mut Graph, frame: &FoliageWindFrame) {
        if self.forms_of.as_ref().and_then(|m| m.foliage.as_ref()).is_none() {
            return;
        }
        let sources: &[FoliageWindSource] = if frame.sources.is_empty() {
            &[FoliageWindSource::default()]
        } else {
            &frame.sources
        };
        let obstacles: &[rendom_mesh::BrushObstacle] = if frame.obstacles.is_empty() {
            &[rendom_mesh::BrushObstacle::default()]
        } else {
            &frame.obstacles
        };
        let src_buf = g.temp_buffer("foliage wind sources", size_of_val(sources) as u64);
        g.upload(src_buf, sources);
        let obs_buf = g.temp_buffer("foliage brush obstacles", size_of_val(obstacles) as u64);
        g.upload(obs_buf, obstacles);
        self.foliage_wind = Some((frame.state, src_buf, obs_buf));
    }

    /// Uploads concatenated bone matrices (`rendom_mesh::BoneMatrix`) for all skinned actors for the next [`Now::sample`].
    pub fn skin_bones(&mut self, g: &mut Graph, bones: &[rendom_mesh::BoneMatrix]) -> Result<()> {
        let expected = self
            .forms_of
            .as_ref()
            .and_then(|m| m.skinning.as_ref())
            .map_or(0, |s| s.total_bones as usize);
        check_skin_bones(expected, bones.len())?;
        if !bones.is_empty() {
            let buf = g.temp_buffer("skinned mesh bones", size_of_val(bones) as u64);
            g.upload(buf, bones);
            self.skin_bones = Some(buf);
        }
        Ok(())
    }

    /// Returns the `blas_corners` buffer for skinned actor `index`, if present (for tests comparing GPU vs CPU corners).
    pub fn skinned_corners_buffer(&self, index: usize) -> Option<Buffer> {
        let skinning = self.forms_of.as_ref()?.skinning.as_ref()?;
        skinning.actors.get(index).map(|a| a.blas_corners.clone())
    }

    /// Enables fast-rasterizer acceleration mode (in-place skinned BLAS refit and skipping unused unlit TLAS).
    pub fn set_fast_mode(&mut self, on: bool, reflections: bool) {
        self.fast_mode = on;
        self.fast_reflections = reflections;
    }

    /// From now on rays meet only what has landed, planes and the field, until this is taken back. For light that is
    /// calculated once and used while other things fly.
    pub fn only_landed(&mut self, on: bool) {
        self.only_landed = on;
    }

    /// The buffers of rendom-core's mesh.slang at this moment, and `mesh_triangles` and `mesh_corners`, by the names the
    /// shaders have for them. Empty: the film has no meshes.
    pub fn mesh_buffers(&self) -> Vec<(&'static str, BufferId)> {
        let own = self.meshes.iter().flatten();
        meshes::NAMES.into_iter().zip(own.copied()).take(4).collect()
    }

    /// Zero-copy view of the current sample's GPU buffers, TLASes, and per-row draw lists
    /// for Vulkan 1.3 dynamic-rendering hardware rasterization + inline `VK_KHR_ray_query`.
    pub fn raster_data(&self, g: &mut Graph) -> RasterData {
        self.raster_data_skip(g, &[])
    }

    /// As [`Now::raster_data`], omitting whole row ranges owned by a dedicated instanced pass
    /// (e.g. `FastInstances` / `FastFoliage` drawing copies directly from GPU instance buffers).
    pub fn raster_data_skip(&self, g: &mut Graph, skip_ranges: &[(u32, u32)]) -> RasterData {
        self.raster_data_using(g, skip_ranges, &mut RasterGatherCache::default(), None)
            .expect("transient raster gather does not allocate resident buffers")
    }

    /// Retains instanced copy rows until their range membership, order or model draw changes.
    pub fn raster_data_cached(
        &self,
        g: &mut Graph,
        skip_ranges: &[(u32, u32)],
        cache: &mut RasterGatherCache,
        gpu: &Device,
    ) -> Result<RasterData> {
        self.raster_data_using(g, skip_ranges, cache, Some(gpu))
    }

    fn raster_data_using(
        &self,
        g: &mut Graph,
        skip_ranges: &[(u32, u32)],
        cache: &mut RasterGatherCache,
        gpu: Option<&Device>,
    ) -> Result<RasterData> {
        let moment = self.moment.expect("Now::sample comes before raster_data");
        let now = self.now.unwrap_or_else(|| g.buffer(&self.unused_now));
        if cache.skip_ranges.as_slice() != skip_ranges {
            *cache = RasterGatherCache {
                skip_ranges: skip_ranges.to_vec(),
                ..Default::default()
            };
        }
        let mut mesh_draws = Vec::new();
        let mut box_rows = Vec::new();
        let mut order = Vec::new();
        let mut changed = false;

        for range in self.landed_ranges.iter().chain(&self.flying_ranges).chain(&self.unlit_ranges) {
            if (range.seen & CAMERA) == 0 {
                continue;
            }
            let span = [range.first_row, range.first_row + range.rows];
            if skip_ranges.iter().any(|&(first, end)| span[0] >= first && span[1] <= end) {
                continue;
            }
            order.push(span);
            let plan = cache.ranges.entry(span).or_insert_with(|| {
                changed = true;
                self.prepare_raster_range(span, skip_ranges, moment.tick)
            });
            if plan.prototypes.iter().any(|(&row, &draw)| self.raster_draw_key(row, moment.tick) != draw) {
                *plan = self.prepare_raster_range(span, skip_ranges, moment.tick);
                changed = true;
            }

            let obj_idx = range.object as usize;
            let obj_first = self.objects.get(obj_idx).map_or(range.first_row, |o| o[0]);
            let obj_static = self.static_rows.get(obj_idx).copied().unwrap_or(0);
            for &row in &plan.mesh_rows {
                if let Some((first_triangle, solid_count, triangle_count, first_corner)) =
                    self.raster_draw_key(row, moment.tick)
                {
                    let is_static = row.saturating_sub(obj_first) < obj_static;
                    let meshlets = if is_static && solid_count == triangle_count {
                        self.forms_of
                            .as_ref()
                            .and_then(|m| m.meshlet_entry_for_row(row))
                            .map(|e| RasterMeshletData {
                                hierarchy: e.hierarchy,
                                meshlet_first_tri: e.meshlet_first_tri,
                                meshlet_tri_counts: e.meshlet_tri_counts,
                                lod_tri_base: e.lod_tri_base,
                                lod_meshlet_base: e.lod_meshlet_base,
                            })
                    } else {
                        None
                    };
                    mesh_draws.push(RasterMeshDraw {
                        row,
                        first_triangle,
                        solid_count,
                        triangle_count,
                        first_corner,
                        is_static,
                        meshlets,
                    });
                }
            }
            box_rows.extend_from_slice(&plan.box_rows);
        }

        if changed || order != cache.order {
            cache.order = order;
            let live: std::collections::HashSet<_> = cache.order.iter().copied().collect();
            cache.ranges.retain(|span, _| live.contains(span));
            let mut batches: Vec<RasterInstancedMeshDraw> = Vec::new();
            let mut by_key = std::collections::HashMap::new();
            for span in &cache.order {
                for batch in &cache.ranges[span].batches {
                    let key = (batch.first_triangle, batch.solid_count, batch.triangle_count, batch.first_corner);
                    let index = *by_key.entry(key).or_insert_with(|| {
                        let index = batches.len();
                        batches.push(RasterInstancedMeshDraw {
                            first_triangle: batch.first_triangle,
                            solid_count: batch.solid_count,
                            triangle_count: batch.triangle_count,
                            first_corner: batch.first_corner,
                            rows: Vec::new(),
                        });
                        index
                    });
                    batches[index].rows.extend_from_slice(&batch.rows);
                }
            }
            if batches.as_slice() != cache.batches.as_ref() {
                cache.batches = batches.into();
                cache.resident_rows = None;
                cache.resident_submitted = false;
            }
        }

        let instanced_mesh_rows = if let Some(gpu) = gpu.filter(|_| !cache.batches.is_empty()) {
            if cache.resident_rows.is_none() {
                let count: usize = cache.batches.iter().map(|batch| batch.rows.len()).sum();
                cache.resident_rows = Some(gpu.buffer("copy mesh rows", 4 * count as u64, rendom_gpu::Memory::Device)?);
            }
            let buffer = cache.resident_rows.as_ref().expect("copy rows allocated");
            let id = g.buffer(buffer);
            // A graph built for a frame that failed or was dropped cannot establish the payload.
            if !cache.resident_submitted {
                let rows: Vec<_> = cache.batches.iter().flat_map(|batch| batch.rows.iter().copied()).collect();
                g.upload(id, &rows);
            }
            Some(id)
        } else {
            None
        };
        Ok(RasterData {
            rest: self.graph_rest,
            now,
            planes: self.planes,
            plane_count: self.plane_count,
            flying: self.flying,
            landed: self.landed,
            unlit: self.unlit,
            has_flying: !self.only_landed && !self.flying_ranges.is_empty(),
            has_landed: !self.landed_ranges.is_empty(),
            has_unlit: !self.only_landed && !self.unlit_ranges.is_empty(),
            meshes: self.meshes,
            cuts: self.cuts,
            patterns: self.patterns,
            lod_meshlets: self.lod_meshlets,
            mesh_draws,
            instanced_mesh_draws: cache.batches.clone(),
            instanced_mesh_rows,
            box_rows,
        })
    }

    fn raster_draw_key(&self, row: u32, tick: Tick) -> Option<MeshDrawKey> {
        self.forms_of.as_ref()?.draw_for_row(row, tick)
    }

    fn prepare_raster_range(&self, [first, end]: [u32; 2], skip_ranges: &[(u32, u32)], tick: Tick) -> PreparedRasterRange {
        let mut prepared = PreparedRasterRange::default();
        let mut groups = std::collections::HashMap::new();
        let copies = self.copies_row_info.as_deref();
        for row in first..end {
            if skip_ranges.iter().any(|&(start, end)| row >= start && row < end) {
                continue;
            }
            if self.raster_draw_key(row, tick).is_some() {
                prepared.mesh_rows.push(row);
                continue;
            }
            let copied = copies.and_then(|rows| rows.get(row as usize))
                .filter(|info| info.first != u32::MAX)
                .and_then(|info| *prepared.prototypes.entry(info.first)
                    .or_insert_with(|| self.raster_draw_key(info.first, tick)));
            if let Some((first_triangle, solid_count, triangle_count, first_corner)) = copied {
                let index = *groups.entry((first_triangle, solid_count, triangle_count, first_corner))
                    .or_insert_with(|| {
                        let index = prepared.batches.len();
                        prepared.batches.push(RasterInstancedMeshDraw {
                            first_triangle,
                            solid_count,
                            triangle_count,
                            first_corner,
                            rows: Vec::new(),
                        });
                        index
                    });
                prepared.batches[index].rows.push(row);
            } else {
                prepared.box_rows.push(row);
            }
        }
        prepared
    }


    /// Gives a buffer with a `uint2` for each ray if [`World::skins`] asks for it: the triangle of the mesh that was met,
    /// and in 16 bits each the shares of its second and third corner. Where no mesh was met it holds anything.
    ///
    /// Turns a picture of [`Ray`]s, row by row, into [`Hit`]s. `mirror`: these rays come from a
    /// mirror and not from the camera, so they meet other objects ([`Seen`]). Of these, a ray whose `travelled` has
    /// the sign of a negative number comes from a dull surface: it looks for light, and what light does not notice is
    /// not there for it ([`Pieces::casts`](crate::Pieces::casts)).
    #[track_caller]
    pub fn trace(
        &self,
        g: &mut Graph,
        rays: BufferId,
        hits: BufferId,
        size: [u32; 2],
        mirror: bool,
    ) -> Option<BufferId> {
        self.trace_from(g, None, rays, hits, size, mirror)
    }

    /// As [`Now::trace`] for rays that go on where `before`, the hits of an earlier trace, were met: through the
    /// surface, or back from it. Such a ray starts at `Hit::place` itself and not beside it. The body it comes into
    /// can only be left, and the one it has left is not met again, so no border is lost or told twice, however thin the
    /// body is there. This holds for pieces with a shape; a box one looks into gets the box as its shape.
    #[track_caller]
    pub fn trace_on(
        &self,
        g: &mut Graph,
        before: BufferId,
        rays: BufferId,
        hits: BufferId,
        size: [u32; 2],
        mirror: bool,
    ) -> Option<BufferId> {
        self.trace_from(g, Some(before), rays, hits, size, mirror)
    }

    /// Traces camera rays and writes analytic coverage of each visible mesh triangle's edges.
    pub fn trace_wire(
        &self, g: &mut Graph, rays: BufferId, hits: BufferId, size: [u32; 2], camera: &WireCamera,
    ) -> BufferId {
        let count = size[0] * size[1];
        let wire = g.temp_buffer("wire coverage", u64::from(count) * 4);
        self.trace_from_with_wire(g, None, rays, hits, size, false, Some((camera, wire)));
        wire
    }

    #[track_caller]
    fn trace_from(
        &self,
        g: &mut Graph,
        before: Option<BufferId>,
        rays: BufferId,
        hits: BufferId,
        size: [u32; 2],
        mirror: bool,
    ) -> Option<BufferId> {
        self.trace_from_with_wire(g, before, rays, hits, size, mirror, None)
    }

    #[track_caller]
    #[allow(clippy::too_many_arguments)]
    fn trace_from_with_wire(
        &self, g: &mut Graph, before: Option<BufferId>, rays: BufferId, hits: BufferId,
        size: [u32; 2], mirror: bool, wire: Option<(&WireCamera, BufferId)>,
    ) -> Option<BufferId> {
        let kernel = match wire {
            Some(_) => self.kernels.wire.as_ref().expect("prepared wire kernel"),
            None => self.kernels.trace.as_ref().expect("full geometry trace kernel"),
        };
        let seen = if mirror { MIRROR } else { CAMERA };
        let count = size[0] * size[1];
        // without a hit before, any buffer will do: nobody reads it
        let known = self.bodies.map(|_| before.unwrap_or(self.planes));
        let goes_on = before.is_some();
        let skins = self.skins.then(|| g.temp_buffer("skins", 8 * u64::from(count)));
        let mut pass = self.ask(g, "trace", kernel, rays, size, count, seen, false, goes_on);
        if let Some(skins) = skins {
            pass = pass.write("skins", skins);
        }
        if let Some(patterns) = self.patterns {
            for (name, buffer) in meshes::PATTERN_NAMES.into_iter().zip(patterns) {
                pass = pass.read(name, buffer);
            }
        }
        if let Some(known) = known {
            pass = pass.read("before", known);
        }
        if let Some((camera, coverage)) = wire {
            pass = pass.write("wire_coverage", coverage);
            if self.meshes.is_some() {
                pass = pass.constants("wire_camera", camera);
            }
        }
        pass.write("hits", hits).threads([size[0], size[1], 1]);
        skins
    }

    /// Answers a list of [`Ray`]s with one `u32` each: 1 the way is free, 0 it is not.
    /// A ray of length 0 gets 1.
    ///
    /// The list has `each` rays for every pixel of a picture of this `size`, those of one pixel
    /// together. That decides only in which order the card works, never an answer; any other list
    /// is a picture of one row with one ray for each pixel.
    #[track_caller]
    pub fn shadow(&self, g: &mut Graph, rays: BufferId, free: BufferId, size: [u32; 2], each: u32) {
        let threads = [size[0], size[1] * each, 1];
        let count = size[0] * size[1] * each;
        let kernel = self.kernels.shadow.as_ref().expect("geometry shadow kernel").clone();
        self.ask(
            g, "shadow", &kernel, rays, size, count, SHADOW, false, false,
        )
        .write("free", free)
        .threads(threads);
    }

    /// As [`Now::shadow`], but only pieces that light does not notice stand in the way: is there one between the camera
    /// and what it saw before? Their boxes count, without the relief, so the answer may be a wrong no, but never a wrong yes.
    #[track_caller]
    pub fn unlit(&self, g: &mut Graph, rays: BufferId, free: BufferId, size: [u32; 2], each: u32) {
        let threads = [size[0], size[1] * each, 1];
        let count = size[0] * size[1] * each;
        let kernel = self.kernels.shadow.as_ref().expect("geometry shadow kernel").clone();
        self.ask(g, "unlit", &kernel, rays, size, count, CAMERA, true, false)
            .write("free", free)
            .threads(threads);
    }

    #[allow(clippy::too_many_arguments)]
    #[track_caller]
    fn ask<'g>(
        &self,
        g: &'g mut Graph,
        name: &str,
        kernel: &Kernel,
        rays: BufferId,
        size: [u32; 2],
        count: u32,
        seen: u32,
        only_unlit: bool,
        goes_on: bool,
    ) -> rendom_graph::PassBuilder<'g> {
        let moment = self.moment.expect("Now::sample comes before the questions");
        let now = self.now.unwrap_or_else(|| g.buffer(&self.unused_now));
        let params = WorldParams {
            size,
            tick: moment.tick.0 as i32,
            frame: moment.frame,
            field_low: moment.field[0],
            steps: self.steps,
            field_high: moment.field[1],
            planes: self.plane_count,
            has_flying: u32::from(!self.only_landed && !self.flying_ranges.is_empty()),
            has_landed: u32::from(!self.landed_ranges.is_empty()),
            rays: count,
            pixel: moment.pixel,
            seen,
            seen_dull: LIGHT,
            // no light asks for them, and the pass `unlit` asks for nothing else
            has_unlit: u32::from(
                seen != SHADOW && !self.only_landed && !self.unlit_ranges.is_empty(),
            ),
            only_unlit: u32::from(only_unlit),
            each: count / (size[0] * size[1]).max(1),
            widest: self.bodies.map_or(0.0, |(_, widest, _)| widest),
            has_boxes: u32::from(self.bodies.is_none_or(|(.., boxes)| boxes)),
            goes_on: u32::from(goes_on),
            first_body: self.copies.map_or(0, |(_, first)| first),
        };
        let mut pass = g.pass(name, kernel);
        if let Some((buffers, ..)) = self.bodies {
            for (name, buffer) in crate::bodies::NAMES.into_iter().zip(buffers) {
                pass = pass.read(name, buffer);
            }
        }
        if let Some(forms) = self.forms {
            for (name, buffer) in crate::forms::NAMES.into_iter().zip(forms) {
                pass = pass.read(name, buffer);
            }
        }
        if let Some(meshes) = self.meshes {
            for (name, buffer) in meshes::NAMES.into_iter().zip(meshes) {
                pass = pass.read(name, buffer);
            }
        }
        if let Some(cuts) = self.cuts {
            for (name, buffer) in meshes::CUT_NAMES.into_iter().zip(cuts) {
                pass = pass.read(name, buffer);
            }
        }
        if let Some(words) = self.words {
            for (name, buffer) in crate::letters::NAMES.into_iter().zip(words) {
                pass = pass.read(name, buffer);
            }
        }
        if let Some(([copy_rest, _, objects], _)) = self.copies {
            pass = pass
                .read("copy_rest", copy_rest)
                .read("body_objects", objects);
        }
        let pass = match moment.values {
            Some(values) if kernel.layout().param(VALUES).is_some() => pass.read(VALUES, values),
            _ => pass,
        };
        pass.constants("params", &params)
            .read("flying", self.flying)
            .read("landed", self.landed)
            // Shadow rays never enter it, and the fast mode does not even build it.
            .read("unlit", if seen == SHADOW { self.flying } else { self.unlit })
            .read("rest", self.graph_rest)
            .read("now", now)
            .read("depths", self.relief[0])
            .read("stones", self.relief[1])
            .read("planes", self.planes)
            .read("rays", rays)
            .update("counts", self.counts)
    }

    /// Ends the frame, after its last question.
    pub fn end(&mut self, g: &mut Graph) {
        self.read = Some([g.read_back(self.counts), g.read_back(self.stamp)]);
    }
}

/// Enforces `landed = 0` for unlit objects and skinned meshes so a deforming BLAS never sits in the static `landed` TLAS.
fn effective_landed(landed: &[usize], casts: &[bool], skinned: &[bool]) -> Vec<usize> {
    landed
        .iter()
        .zip(casts)
        .zip(skinned)
        .map(|((&n, &casts), &skinned)| if casts && !skinned { n } else { 0 })
        .collect()
}

/// Validates that the caller supplied exactly one [`rendom_mesh::BoneMatrix`] per joint across all skinned actors.
fn check_skin_bones(expected: usize, got: usize) -> Result<()> {
    if got != expected {
        return refused(
            "geometry.skin_bones",
            format!("got {got} bone matrices for skinned meshes, expected {expected}"),
            "Pass concatenated bone matrices for every skinned actor in world order.",
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_landed_zeroes_skinned_and_unlit_objects() {
        assert_eq!(
            effective_landed(&[10, 5, 1, 3], &[true, false, true, true], &[false, false, true, false]),
            vec![10, 0, 0, 3]
        );
    }

    #[test]
    fn skin_bones_rejects_wrong_bone_count() {
        assert!(check_skin_bones(0, 0).is_ok());
        assert!(check_skin_bones(36, 36).is_ok());
        let short = check_skin_bones(36, 12).unwrap_err();
        assert_eq!(short.code, "geometry.skin_bones");
        let extra = check_skin_bones(36, 37).unwrap_err();
        assert_eq!(extra.code, "geometry.skin_bones");
    }

    /// A film has shapes, words and copies in any company. No card is needed to see that each compiles.
    #[test]
    fn every_company_of_things_compiles() {
        let compiler = rendom_shader::Compiler::new();
        let company = [(false, false), (true, false), (true, true)];
        for ((shapes, words), meshes) in company.into_iter().flat_map(|c| [None, Some(false), Some(true)].map(|m| (c, m))) {
            for bits in [0, 7] {
                let all = sources(None, shapes, words, meshes, false, meshes.is_some(), bits).unwrap();
                // the last one is only for copies
                for source in &all[..if bits > 0 { 7 } else { 6 }] {
                    if let Err(error) = compiler.compile(source) {
                        panic!("shapes {shapes}, words {words}, meshes {meshes:?}, copies {bits}: {error}");
                    }
                }
                if meshes.is_some() {
                    let with_pat = sources(None, shapes, words, meshes, true, true, bits).unwrap();
                    if let Err(error) = compiler.compile(&with_pat[2]) {
                        panic!("shapes {shapes}, words {words}, meshes {meshes:?}, patterns true, copies {bits}: {error}");
                    }
                }
            }
        }
        if let Err(error) = compiler.compile(&skin_source()) {
            panic!("skin.slang: {error}");
        }
    }
}
