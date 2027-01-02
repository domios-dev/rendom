//! A private depth attachment for opaque occluders in the current picture.

use super::Bind;
use super::surfaces::{DrawPush, KIND_MESH, LodDrawPush, RasterCam};
use crate::{error::of_card, shaders::Shaders};
use rendom_core::math::rotate;
use rendom_core::{Error, PieceRest};
use rendom_geometry::RasterData;
use rendom_gpu::{CompareOp, Format, GraphicsPipeline, GraphicsPipelineDesc, ImageDesc, Kernel};
use rendom_graph::{BufferId, DrawBuilder, Graph, ImageId};
use rendom_mesh::DrawIndexedIndirectCommand;
use rendom_shader::{Shader, Stage};

const MOST_OCCLUDERS: usize = 6;

pub(super) struct Hidden {
    mesh: GraphicsPipeline,
    lod: GraphicsPipeline,
    kernels: Option<HiddenKernels>,
}

struct HiddenKernels {
    base: Kernel,
    level: Kernel,
    meshes: Kernel,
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
    pub(super) camera: HiddenCamera,
    pub(super) depth: BufferId,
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

pub(super) fn tests_enabled() -> bool {
    std::env::var("RENDOM_HIDDEN").as_deref() == Ok("on")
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
    draw: DepthDraw,
}

impl Occluder {
    pub(super) fn new(cam: &RasterCam, rest: &PieceRest, draw: DepthDraw) -> Option<Self> {
        let mut low = [f32::INFINITY; 2];
        let mut high = [f32::NEG_INFINITY; 2];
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
        (width > 0.0 && height > 0.0 && area >= 0.16).then_some(Self { area, draw })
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
        let kernels = if tests_enabled() {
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
                    .define("HIDDEN_REDUCE_LEVEL", 1)
                    .entry("reduce_level"),
            )?;
            let meshes = shaders.kernel(
                &shaders
                    .engine("fast/hidden.slang")
                    .include_dir(rendom_core::SLANG_FOLDER)
                    .define("HIDDEN_QUERY", 1)
                    .define("HIDDEN_MESHES", 1)
                    .entry("cull_meshes"),
            )?;
            Some(HiddenKernels {
                base,
                level,
                meshes,
            })
        } else {
            None
        };
        Ok(Self { mesh, lod, kernels })
    }

    pub(super) fn tests_meshes(&self) -> bool {
        self.kernels.is_some()
    }

    pub(super) fn cull_meshes(
        &self,
        passes: &mut Graph,
        raster: &RasterData,
        pyramid: &HiddenPyramid,
        commands: BufferId,
        mesh_tests: &[MeshTest],
    ) {
        if mesh_tests.is_empty() {
            return;
        }
        let kernels = self
            .kernels
            .as_ref()
            .expect("a recorded pyramid has culling kernels");
        let buffer = passes.temp_buffer("occlusion mesh tests", size_of_val(mesh_tests) as u64);
        passes.upload(buffer, mesh_tests);
        Bind::new(passes, "occlusion mesh counts", &kernels.meshes)
            .constants("hidden_camera", &pyramid.camera)
            .read("hidden_depth", pyramid.depth)
            .read("mesh_tests", buffer)
            .read("rest", raster.rest)
            .read("now", raster.now)
            .update("commands", commands)
            .threads([mesh_tests.len() as u32 * 64, 1]);
    }

    pub(super) fn pyramid(
        &self,
        passes: &mut Graph,
        source: ImageId,
        cam: &RasterCam,
        size: [u32; 2],
    ) -> Option<HiddenPyramid> {
        let kernels = self.kernels.as_ref()?;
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
        Bind::new(passes, "occlusion pyramid base", &kernels.base)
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
            Bind::new(passes, "occlusion pyramid levels", &kernels.level)
                .constants("reduce", &params)
                .update("pyramid", depth)
                .threads(dims[i]);
        }
        Some(HiddenPyramid {
            depth,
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
        })
    }

    pub(super) fn record(
        &self,
        passes: &mut Graph,
        raster: &RasterData,
        cam: &RasterCam,
        size: [u32; 2],
        indirect: Option<(BufferId, BufferId)>,
        candidates: &mut [Occluder],
    ) -> Option<ImageId> {
        let meshes = raster.meshes?;
        if candidates.is_empty() {
            return None;
        }
        candidates.sort_unstable_by(|a, b| b.area.total_cmp(&a.area));
        let depth = passes.temp_image(
            "occluder depth",
            ImageDesc::msaa(size[0], size[1], Format::Depth32Float, 4),
        );
        let mut pass = passes
            .render_pass("occluder depth", size[0], size[1])
            .depth_clear(depth, 0.0);
        for candidate in candidates.iter().take(MOST_OCCLUDERS) {
            pass = match candidate.draw {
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
