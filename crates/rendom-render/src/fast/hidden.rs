//! A private depth attachment for opaque occluders in the current picture.

use super::Bind;
use super::surfaces::{DrawPush, KIND_MESH, LodDrawPush, RasterCam};
use crate::{error::of_card, shaders::Shaders};
use rendom_core::math::rotate;
use rendom_core::{Error, PieceRest};
use rendom_geometry::RasterData;
use rendom_gpu::{CompareOp, Format, GraphicsPipeline, GraphicsPipelineDesc, ImageDesc, Kernel};
use rendom_graph::{BufferId, DrawBuilder, Finished, Graph, ImageId, Readback};
use rendom_mesh::DrawIndexedIndirectCommand;
use rendom_shader::{Shader, ShaderSource, Stage};

const MOST_OCCLUDERS: usize = 20;
const DEPTH_TRIANGLE_BUDGET: usize = 180_000;
pub(super) const MAX_MESH_TESTS: usize = 65_535;
const MIN_OCCLUDER_AREA: f32 = 0.035;

/// The four counters precede a tile mask showing where decisions were made.
const COUNTER_WORDS: u64 = 4;
const MASK_SIZE: [u32; 2] = [64, 36];

pub(super) struct Hidden {
    mesh: GraphicsPipeline,
    lod: GraphicsPipeline,
    base: Kernel,
    level: Kernel,
    meshes: QueryKernels,
    view: Kernel,
}

pub(super) struct QueryKernels {
    query: Kernel,
    diagnostic: Kernel,
}

impl QueryKernels {
    pub(super) fn compile(shaders: &mut Shaders, source: ShaderSource) -> Result<Self, Error> {
        Ok(Self {
            query: shaders.kernel(&source)?,
            diagnostic: shaders.kernel(&source.define("HIDDEN_DIAGNOSTICS", 1))?,
        })
    }

    pub(super) fn new(query: Kernel, diagnostic: Kernel) -> Self {
        Self { query, diagnostic }
    }

    pub(super) fn for_frame(&self, pyramid: &HiddenPyramid) -> &Kernel {
        if pyramid.diagnostics.is_some() {
            &self.diagnostic
        } else {
            &self.query
        }
    }
}

#[derive(Clone, Copy, Default, serde::Serialize)]
pub struct HiddenCounts {
    pub mesh_draws: u32,
    pub copy_cells: u32,
    pub copies: u32,
    pub foliage: u32,
}

impl HiddenCounts {
    pub(super) fn read(finished: &Finished, tickets: Option<Readback>) -> Result<Self, Error> {
        let Some(ticket) = tickets else {
            return Ok(Self::default());
        };
        let values = finished.values::<u32>(ticket).map_err(of_card)?;
        Ok(Self {
            mesh_draws: values[0],
            copy_cells: values[1],
            copies: values[2],
            foliage: values[3],
        })
    }
}

/// A coarse amount of camera work. It only decides whether the pass is worth recording.
#[derive(Clone, Copy)]
pub(super) struct Work {
    pub center: [f32; 3],
    pub radius: f32,
    pub count: usize,
}

impl Work {
    pub(super) fn from_bounds(low: [f32; 3], high: [f32; 3], count: usize) -> Self {
        let half: [f32; 3] = std::array::from_fn(|i| (high[i] - low[i]) * 0.5);
        let center = std::array::from_fn(|i| (high[i] + low[i]) * 0.5);
        let radius = rendom_core::math::dot(half, half).sqrt();
        Self {
            center,
            radius,
            count,
        }
    }

    fn behind(self, camera: &RasterCam, occluders: &[&Occluder]) -> bool {
        let relative = std::array::from_fn(|axis| self.center[axis] - camera.eye[axis]);
        let depth = rendom_core::math::dot(relative, camera.forward);
        if depth <= camera.z_near {
            return false;
        }
        let project = |axis, shift, inv_half| {
            (rendom_core::math::dot(relative, axis) / depth - shift) * inv_half
        };
        let center = [
            project(camera.right, camera.shift_x, camera.inv_half_x),
            project(camera.up, camera.shift_y, camera.inv_half_y),
        ];
        let reach = self.radius / (depth - self.radius).max(camera.z_near);
        let radius = [reach * camera.inv_half_x, reach * camera.inv_half_y];
        occluders.iter().any(|wall| {
            depth > wall.back
                && (0..2).all(|axis| {
                    center[axis] + radius[axis] >= wall.low[axis]
                        && center[axis] - radius[axis] <= wall.high[axis]
                })
        })
    }
}

/// Grid cells bound how many static foliage placements the CPU has to examine each frame.
pub(super) fn group_positions(positions: impl IntoIterator<Item = [f32; 3]>) -> Vec<Work> {
    let mut groups = std::collections::BTreeMap::new();
    for center in positions {
        let tile = center.map(|point| (point / 48.0).floor() as i32);
        let (low, high, count) = groups.entry(tile).or_insert((center, center, 0));
        for axis in 0..3 {
            low[axis] = low[axis].min(center[axis]);
            high[axis] = high[axis].max(center[axis]);
        }
        *count += 1;
    }
    groups
        .into_values()
        .map(|(low, high, count)| Work::from_bounds(low, high, count))
        .collect()
}

fn enough_work(
    work: impl IntoIterator<Item = Work>,
    threshold: usize,
    camera: &RasterCam,
    walls: &[&Occluder],
) -> bool {
    let mut total = 0;
    for work in work {
        if work.behind(camera, walls) {
            total += work.count;
            if total >= threshold {
                return true;
            }
        }
    }
    false
}

/// Choose a bounded amount of opaque geometry, and skip recording when it cannot hide enough work.
pub(super) fn choose_occluders(
    occluders: &mut [Occluder],
    camera: &RasterCam,
    meshes: impl Iterator<Item = Work>,
    copies: &[Work],
    foliage: &[Work],
) -> Vec<usize> {
    occluders.sort_unstable_by(|a, b| b.area.total_cmp(&a.area));
    let mut budget = DEPTH_TRIANGLE_BUDGET;
    let selected: Vec<_> = occluders
        .iter()
        .take(MOST_OCCLUDERS)
        .filter(|wall| {
            if wall.triangles > budget {
                return false;
            }
            budget -= wall.triangles;
            true
        })
        .collect();
    if selected.is_empty()
        || !(enough_work(copies.iter().chain(foliage).copied(), 96, camera, &selected)
            || enough_work(meshes, 150_000, camera, &selected))
    {
        return Vec::new();
    }
    let mut draws: Vec<_> = selected.into_iter().map(|wall| wall.mesh_index).collect();
    draws.sort_unstable();
    draws
}

/// Named inputs from the visibility recorder. The indirect commands retain their draw order.
pub(super) struct Inputs<'a> {
    pub raster: &'a RasterData,
    pub camera: &'a RasterCam,
    pub size: [u32; 2],
    pub indirect: Option<(BufferId, BufferId)>,
    pub occluders: &'a [DepthDraw],
    pub tests: &'a [MeshTest],
    pub diagnostics: bool,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
pub(super) struct MeshTest {
    pub(super) row: u32,
    pub(super) first_command: u32,
    pub(super) command_count: u32,
    pub(super) pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
pub(super) struct HiddenCamera {
    eye: [f32; 3],
    near_z: f32,
    forward: [f32; 3],
    inv_half_x: f32,
    right: [f32; 3],
    inv_half_y: f32,
    up: [f32; 3],
    shift_x: f32,
    shift_y: f32,
    size: [u32; 2],
    levels: u32,
    offsets: [[u32; 4]; 4],
}

#[derive(Clone, Copy)]
pub(super) struct HiddenPyramid {
    camera: HiddenCamera,
    depth: BufferId,
    diagnostics: Option<BufferId>,
}

impl HiddenPyramid {
    pub(super) fn bind<'g, 'k>(&self, pass: Bind<'g, 'k>) -> Bind<'g, 'k> {
        let pass = pass
            .constants("hidden_camera", &self.camera)
            .read("hidden_depth", self.depth);
        if let Some(diagnostics) = self.diagnostics {
            pass.update("hidden_diagnostics", diagnostics)
        } else {
            pass
        }
    }

    pub(super) fn read_back(&self, passes: &mut Graph) -> Option<Readback> {
        self.diagnostics.map(|buffer| passes.read_back(buffer))
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct ReduceBase {
    size: [u32; 2],
    tiles_x: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct ReduceLevel {
    src_size: [u32; 2],
    dst_size: [u32; 2],
    src_offset: u32,
    dst_offset: u32,
    pad: [u32; 2],
}

pub(super) fn enabled() -> bool {
    std::env::var("RENDOM_HIDDEN").as_deref() != Ok("off")
}

#[derive(Clone, Copy)]
pub(super) enum DepthDraw {
    Mesh {
        row: u32,
        first_triangle: u32,
        triangle_count: u32,
        first_corner: u32,
    },
    Lod {
        first_draw: u32,
        draw_count: u32,
    },
}

pub(super) struct Occluder {
    area: f32,
    low: [f32; 2],
    high: [f32; 2],
    back: f32,
    triangles: usize,
    mesh_index: usize,
}

impl Occluder {
    pub(super) fn new(
        cam: &RasterCam,
        rest: &PieceRest,
        triangles: usize,
        mesh_index: usize,
    ) -> Option<Self> {
        if triangles == 0 || triangles > DEPTH_TRIANGLE_BUDGET {
            return None;
        }
        let half = rest.full_size.map(|n| n * 0.5);
        let radius = rendom_core::math::dot(half, half).sqrt();
        let rel = std::array::from_fn(|axis| rest.rest_place[axis] - cam.eye[axis]);
        let depth = rendom_core::math::dot(rel, cam.forward);
        if depth + radius <= cam.z_near {
            return None;
        }
        if depth > radius {
            // Inside the viewport, |view_axis / z| is bounded by the shifted frustum edge.
            let reach = |shift: f32, scale: f32| 2.0 * radius * (scale * (1.0 + shift.abs()) + 1.0)
                / (depth - radius);
            if reach(cam.shift_x, cam.inv_half_x) * reach(cam.shift_y, cam.inv_half_y) < MIN_OCCLUDER_AREA {
                return None;
            }
        }
        let mut low = [f32::INFINITY; 2];
        let mut high = [f32::NEG_INFINITY; 2];
        let mut back = f32::NEG_INFINITY;
        for x in [-0.5, 0.5] {
            for y in [-0.5, 0.5] {
                for z in [-0.5, 0.5] {
                    let local = [
                        x * rest.full_size[0],
                        y * rest.full_size[1],
                        z * rest.full_size[2],
                    ];
                    let offset = rotate(rest.rest_turn, local);
                    let relative = std::array::from_fn(|axis| {
                        rest.rest_place[axis] + offset[axis] - cam.eye[axis]
                    });
                    let depth = rendom_core::math::dot(relative, cam.forward);
                    if depth <= cam.z_near {
                        return None;
                    }
                    back = back.max(depth);
                    let screen = [
                        (rendom_core::math::dot(relative, cam.right) / depth - cam.shift_x)
                            * cam.inv_half_x,
                        (rendom_core::math::dot(relative, cam.up) / depth - cam.shift_y)
                            * cam.inv_half_y,
                    ];
                    for axis in 0..2 {
                        low[axis] = low[axis].min(screen[axis]);
                        high[axis] = high[axis].max(screen[axis]);
                    }
                }
            }
        }
        let width = high[0].min(1.0) - low[0].max(-1.0);
        let height = high[1].min(1.0) - low[1].max(-1.0);
        let area = width * height;
        (width > 0.0 && height > 0.0 && area >= MIN_OCCLUDER_AREA).then_some(Self {
            area,
            low,
            high,
            back,
            triangles,
            mesh_index,
        })
    }
}

impl Hidden {
    pub(super) fn compile(
        shaders: &mut Shaders,
        mesh: &Shader,
        lod: &Shader,
    ) -> Result<Self, Error> {
        let source = shaders
            .engine("fast/hidden.slang")
            .entry("depth_only")
            .stage(Stage::Fragment);
        let fragment = shaders.compile(&source)?;
        let make = |name, vertex| {
            shaders
                .gpu()
                .graphics_pipeline(&GraphicsPipelineDesc {
                    name,
                    vertex,
                    fragment: &fragment,
                    color_formats: &[],
                    depth_format: Some(Format::Depth32Float),
                    samples: 4,
                    cull_back: false,
                    depth_test: true,
                    depth_write: true,
                    depth_compare: CompareOp::GreaterOrEqual,
                    blend: Default::default(),
                })
                .map_err(of_card)
        };
        let mesh = make("fast.hidden.mesh", mesh)?;
        let lod = make("fast.hidden.lod", lod)?;
        let source = shaders
            .engine("fast/hidden.slang")
            .include_dir(rendom_core::SLANG_FOLDER);
        let base = shaders.kernel(
            &source
                .clone()
                .define("HIDDEN_REDUCE_BASE", 1)
                .entry("reduce_base"),
        )?;
        let level = shaders.kernel(
            &source
                .clone()
                .define("HIDDEN_REDUCE_LEVEL", 1)
                .entry("reduce_level"),
        )?;
        let meshes = QueryKernels::compile(
            shaders,
            source
                .clone()
                .define("HIDDEN_QUERY", 1)
                .define("HIDDEN_MESHES", 1)
                .entry("cull_meshes"),
        )?;
        let view = shaders.kernel(&source.define("HIDDEN_VIEW", 1).entry("show_hidden"))?;
        Ok(Self {
            mesh,
            lod,
            base,
            level,
            meshes,
            view,
        })
    }

    pub(super) fn record(&self, passes: &mut Graph, inputs: Inputs<'_>) -> Option<HiddenPyramid> {
        let Inputs {
            raster,
            camera,
            size,
            indirect,
            occluders,
            tests,
            diagnostics,
        } = inputs;
        let depth = self.record_depth(passes, raster, camera, size, indirect, occluders)?;
        let diagnostics = diagnostics.then(|| {
            let tiles = u64::from(MASK_SIZE[0] * MASK_SIZE[1]);
            let metrics = passes.temp_buffer("occlusion diagnostics", (COUNTER_WORDS + tiles) * 4);
            passes.fill(metrics, 0);
            metrics
        });
        let pyramid = self.pyramid(passes, depth, camera, size, diagnostics);
        if let Some((commands, _)) = indirect {
            self.cull_meshes(passes, raster, &pyramid, commands, tests);
        }
        Some(pyramid)
    }

    pub(super) fn show(
        &self,
        passes: &mut Graph,
        pyramid: &HiddenPyramid,
        picture: BufferId,
        colour: BufferId,
    ) {
        let Some(diagnostics) = pyramid.diagnostics else {
            return;
        };
        let size = pyramid.camera.size;
        Bind::new(passes, "hidden view", &self.view)
            .constants("view_size", &size)
            .read("view_diagnostics", diagnostics)
            .update("picture", picture)
            .update("colour", colour)
            .threads(size);
    }

    fn cull_meshes(
        &self,
        passes: &mut Graph,
        raster: &RasterData,
        pyramid: &HiddenPyramid,
        commands: BufferId,
        mesh_tests: &[MeshTest],
    ) {
        // Vulkan guarantees 65,535 groups on X. Untested commands retain their draw counts.
        let mesh_tests = &mesh_tests[..mesh_tests.len().min(MAX_MESH_TESTS)];
        if mesh_tests.is_empty() {
            return;
        }
        let buffer = passes.temp_buffer("occlusion mesh tests", size_of_val(mesh_tests) as u64);
        passes.upload(buffer, mesh_tests);
        let pass = Bind::new(
            passes,
            "occlusion mesh counts",
            self.meshes.for_frame(pyramid),
        );
        pyramid
            .bind(pass)
            .read("mesh_tests", buffer)
            .read("rest", raster.rest)
            .read("now", raster.now)
            .update("commands", commands)
            .threads([mesh_tests.len() as u32 * 64, 1]);
    }

    fn pyramid(
        &self,
        passes: &mut Graph,
        source: ImageId,
        cam: &RasterCam,
        size: [u32; 2],
        diagnostics: Option<BufferId>,
    ) -> HiddenPyramid {
        let mut dims = [size.map(|n| n.div_ceil(8)); 16];
        let mut offsets = [[0u32; 4]; 4];
        let mut levels = 1;
        let mut words = dims[0][0] * dims[0][1];
        while dims[levels - 1] != [1, 1] {
            let next = dims[levels - 1].map(|n| n.div_ceil(2));
            dims[levels] = next;
            offsets[levels / 4][levels % 4] = words;
            words += next[0] * next[1];
            levels += 1;
        }
        let depth = passes.temp_buffer("occlusion pyramid", u64::from(words) * 4);
        let params = ReduceBase {
            size,
            tiles_x: dims[0][0],
            pad: 0,
        };
        Bind::new(passes, "occlusion pyramid base", &self.base)
            .constants("reduce", &params)
            .read("occluder_depth", source)
            .write("pyramid", depth)
            .threads(size);
        for i in 1..levels {
            let offset = |index: usize| offsets[index / 4][index % 4];
            let params = ReduceLevel {
                src_size: dims[i - 1],
                dst_size: dims[i],
                src_offset: offset(i - 1),
                dst_offset: offset(i),
                pad: [0; 2],
            };
            Bind::new(passes, "occlusion pyramid levels", &self.level)
                .constants("reduce", &params)
                .update("pyramid", depth)
                .threads(dims[i]);
        }
        HiddenPyramid {
            depth,
            diagnostics,
            camera: HiddenCamera {
                eye: cam.eye,
                near_z: cam.z_near,
                forward: cam.forward,
                inv_half_x: cam.inv_half_x,
                right: cam.right,
                inv_half_y: cam.inv_half_y,
                up: cam.up,
                shift_x: cam.shift_x,
                shift_y: cam.shift_y,
                size,
                levels: levels as u32,
                offsets,
            },
        }
    }

    fn record_depth(
        &self,
        passes: &mut Graph,
        raster: &RasterData,
        cam: &RasterCam,
        size: [u32; 2],
        indirect: Option<(BufferId, BufferId)>,
        candidates: &[DepthDraw],
    ) -> Option<ImageId> {
        let meshes = raster.meshes?;
        let depth = passes.temp_image(
            "occluder depth",
            ImageDesc::msaa(size[0], size[1], Format::Depth32Float, 4),
        );
        let mut pass = passes
            .render_pass("occluder depth", size[0], size[1])
            .depth_clear(depth, 0.0);
        for &candidate in candidates {
            pass = match candidate {
                DepthDraw::Mesh {
                    row,
                    first_triangle,
                    triangle_count,
                    first_corner,
                } => {
                    let push = DrawPush {
                        row,
                        first_corner,
                        kind: KIND_MESH,
                        first_tri: 0,
                    };
                    let draw = DrawBuilder::new(&self.mesh)
                        .constants("cam", cam)
                        .constants("draw", &push)
                        .read("rest", raster.rest)
                        .read("now", raster.now)
                        .read("mesh_corners", meshes[3]);
                    pass.draw_indexed(
                        draw,
                        meshes[2],
                        first_triangle * 3,
                        triangle_count * 3,
                        0,
                        1,
                        0,
                    )
                }
                DepthDraw::Lod {
                    first_draw,
                    draw_count,
                } => {
                    let (indices, _, _) = raster
                        .lod_meshlets
                        .expect("occluder uses selected LOD meshlets");
                    let (commands, metadata) =
                        indirect.expect("occluder uses recorded indirect draws");
                    let push = LodDrawPush {
                        base_draw: first_draw,
                    };
                    let draw = DrawBuilder::new(&self.lod)
                        .constants("cam", cam)
                        .constants("lod_base", &push)
                        .read("rest", raster.rest)
                        .read("now", raster.now)
                        .read("mesh_corners", meshes[3])
                        .read("lod_draws", metadata);
                    let stride = size_of::<DrawIndexedIndirectCommand>() as u32;
                    pass.draw_indexed_indirect(
                        draw,
                        indices,
                        commands,
                        u64::from(first_draw) * u64::from(stride),
                        draw_count,
                        stride,
                    )
                }
            };
        }
        pass.finish();
        Some(depth)
    }
}
