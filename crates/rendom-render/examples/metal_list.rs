//! Inventory the Slang requests made by a normal Fast frame on the reference backend.
//! Usage: metal_list OUTPUT SCENE.json [SCENE.json ...]
//!        metal_list --rays OUTPUT
//! Set RENDOM_METAL_FRAME to the frame number when a fixture needs a later pose.
//! RENDOM_METAL_BUNDLED_SHADE can point at an alternate shade.slang for an argument-buffer trial.

use rayon::prelude::*;
use rendom_core::FilmTime;
use rendom_gpu::{Device, DeviceOptions};
use rendom_render::shaders::{ShaderRequest, capture_sources};
use rendom_render::{Film, PictureOut, Quality, Renderer};
use rendom_scene::Scene;
use rendom_shader::{Error, ParamKind, Shader, Target};
use serde::Serialize;
use std::collections::BTreeSet;
use std::error::Error as StdError;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

const HEADER: &str =
    "Only Slang has read these shaders. Apple’s Metal compiler and device were not used.";

#[derive(Serialize)]
struct Slots {
    buffers: usize,
    textures: usize,
    samplers: usize,
    highest_buffer: Option<u32>,
}

impl Slots {
    fn emitted(text: &str) -> Self {
        let slots = |kind: &str| {
            text.split(&format!("[[{kind}("))
                .skip(1)
                .filter_map(|attr| attr.split_once(')')?.0.trim().parse::<u32>().ok())
                .collect::<BTreeSet<_>>()
        };
        let buffers = slots("buffer");
        Self {
            buffers: buffers.len(),
            textures: slots("texture").len(),
            samplers: slots("sampler").len(),
            highest_buffer: buffers.last().copied(),
        }
    }

    fn vulkan(shader: &Shader) -> Self {
        let mut slots = Self {
            buffers: 0,
            textures: 0,
            samplers: 0,
            highest_buffer: None,
        };
        for param in &shader.layout.params {
            match param.kind {
                ParamKind::Buffer { .. }
                | ParamKind::Accel
                | ParamKind::Constants { .. }
                | ParamKind::Push { .. } => slots.buffers += 1,
                ParamKind::Texture | ParamKind::Image => slots.textures += 1,
                ParamKind::Sampler => slots.samplers += 1,
            }
        }
        slots.buffers += usize::from(shader.tables.is_some());
        slots
    }
}

#[derive(Serialize)]
struct Row {
    id: String,
    shader: String,
    source: String,
    defines: Vec<(String, String)>,
    film_includes: Vec<String>,
    metal: Option<Slots>,
    vulkan: Option<Slots>,
    vulkan_request: String,
    vulkan_hash: Option<String>,
    metal_error: Option<Error>,
    vulkan_error: Option<Error>,
}

fn shader_row(
    output: &Path,
    id: String,
    request: &ShaderRequest,
    bundled: Option<&str>,
) -> std::io::Result<Row> {
    let ShaderRequest { compiler, source } = request;
    let reference = compiler.compile(source);
    let compiler_metal = compiler.clone().target(Target::Metal).cache_dir(None);
    let result = compiler_metal.compile(source);
    let metal = match &result {
        Ok(shader) => {
            let text = shader.metal_source().expect("Metal target emits source");
            fs::write(output.join(format!("{id}.metal")), text)?;
            fs::write(
                output.join(format!("{id}.metal.json")),
                shader
                    .metal_reflection()
                    .expect("Metal target reflects its layout"),
            )?;
            Some(Slots::emitted(text))
        }
        Err(error) => {
            let mut diagnostic = error.to_string();
            for detail in &error.diagnostics {
                writeln!(
                    diagnostic,
                    "\n{} {} {:?} {}",
                    detail.severity, detail.code, detail.place, detail.message
                )
                .unwrap();
            }
            fs::write(output.join(format!("{id}.err.txt")), diagnostic)?;
            None
        }
    };
    if let Ok(shader) = &reference {
        fs::write(
            output.join(format!("{id}.vulkan.json")),
            serde_json::to_vec_pretty(&shader.layout)?,
        )?;
    }
    if let Some(bundled) = bundled
        && source.name() == "shade.slang:main"
        && metal
            .as_ref()
            .and_then(|slots| slots.highest_buffer)
            .is_some_and(|slot| slot >= 31)
    {
        match compiler_metal.compile(&source.clone().with_text(bundled)) {
            Ok(shader) => {
                let text = shader.metal_source().unwrap();
                fs::write(output.join(format!("{id}.bundled.metal")), text)?;
                fs::write(
                    output.join(format!("{id}.bundled.json")),
                    shader.metal_reflection().unwrap(),
                )?;
                fs::write(
                    output.join(format!("{id}.bundled-slots.json")),
                    serde_json::to_vec_pretty(&Slots::emitted(text))?,
                )?;
            }
            Err(error) => {
                fs::write(
                    output.join(format!("{id}.bundled-error.json")),
                    serde_json::to_vec_pretty(&error)?,
                )?;
            }
        }
    }
    Ok(Row {
        id,
        shader: source.name(),
        source: source.path().into(),
        defines: source.definitions().to_vec(),
        film_includes: source.included().map(str::to_owned).collect(),
        metal,
        vulkan: reference.as_ref().ok().map(Slots::vulkan),
        vulkan_request: compiler.request_key(source),
        vulkan_hash: reference.as_ref().ok().map(|shader| shader.hash.clone()),
        metal_error: result.err(),
        vulkan_error: reference.err(),
    })
}

fn failure(error: &Error) -> String {
    let mut message = match &error.place {
        Some(place) => format!(
            "{}:{}:{} {}",
            place.file, place.line, place.column, error.message
        ),
        None => error.message.clone(),
    };
    if let Some((note, place)) = error.diagnostics.iter().find_map(|note| {
        note.message
            .starts_with("see using of")
            .then_some((note, note.place.as_ref()?))
    }) {
        write!(
            message,
            " — {}:{}:{} {}",
            place.file, place.line, place.column, note.message
        )
        .unwrap();
    }
    message
}

fn cell(text: &str) -> String {
    text.replace('|', "&#124;").replace(['\n', '\r'], " ")
}

fn append_rows(page: &mut String, rows: &[Row]) {
    page.push_str(
        "| Shader | Defines | Slang result | Buffers | Textures | Samplers | Count source |\n",
    );
    page.push_str("|---|---|---|---:|---:|---:|---|\n");
    for row in rows {
        let defines = row
            .defines
            .iter()
            .map(|(key, value)| format!("{key}={value}"))
            .collect::<Vec<_>>()
            .join(", ");
        let status = row
            .metal_error
            .as_ref()
            .map_or_else(|| "goes".into(), failure);
        let counts = match (&row.metal, &row.vulkan) {
            (Some(slots), _) => {
                let limit = if slots.highest_buffer.is_some_and(|slot| slot >= 31) {
                    "Metal, buffer index ≥ 31"
                } else {
                    "Metal"
                };
                format!(
                    "{} | {} | {} | {limit}",
                    slots.buffers, slots.textures, slots.samplers
                )
            }
            (None, Some(slots)) => format!(
                "{} | {} | {} | Vulkan declarations",
                slots.buffers, slots.textures, slots.samplers
            ),
            (None, None) => "— | — | — | Unavailable".into(),
        };
        writeln!(
            page,
            "| `{}` {} | {} | {} | {} |",
            row.id,
            cell(&row.shader),
            cell(&defines),
            cell(&status),
            counts
        )
        .unwrap();
    }
}

fn capture_film(
    gpu: &Device,
    path: &Path,
    frame: u32,
) -> Result<(Result<(), rendom_core::Error>, Vec<ShaderRequest>), Box<dyn StdError>> {
    let scene = Scene::load_file(path)?;
    let clock = path.with_file_name("time.json");
    let time = FilmTime::read(&clock.to_string_lossy(), &fs::read_to_string(&clock)?)?;
    let folder = path.parent().unwrap_or_else(|| Path::new("."));
    let film = Film {
        scene: &scene,
        time: &time,
        folder,
        rows: None,
    };
    let mut quality = Quality::named("fast").expect("Fast quality");
    quality.size = [192, 108];
    let quality = quality.for_frame(scene.frame);
    Ok(capture_sources(|| {
        let mut renderer = Renderer::new(gpu, film, &quality)?;
        renderer.set_picture_out(PictureOut::Rgba8)?;
        renderer.set_picture_out(PictureOut::GpuImage)?;
        renderer.set_picture_out(PictureOut::Default)?;
        let started = renderer.start(frame)?;
        renderer.finish(started)?;
        Ok(())
    }))
}

fn main() -> Result<(), Box<dyn StdError>> {
    let mut args = std::env::args_os().skip(1);
    let first = args.next().ok_or("metal_list OUTPUT SCENE.json ...")?;
    if first == "--rays" {
        let output = args
            .next()
            .map(PathBuf::from)
            .ok_or("metal_list --rays OUTPUT")?;
        return ray_witness::run(&output);
    }
    let output = PathBuf::from(first);
    let paths = args.map(PathBuf::from).collect::<Vec<_>>();
    if paths.is_empty() {
        return Err("supply one or more scene paths".into());
    }
    fs::create_dir_all(&output)?;
    let frame = std::env::var("RENDOM_METAL_FRAME").map_or(Ok(0), |value| value.parse())?;
    let bundled = std::env::var_os("RENDOM_METAL_BUNDLED_SHADE")
        .map(fs::read_to_string)
        .transpose()?;
    let start = Instant::now();
    let gpu = Device::new(DeviceOptions::default())?;
    let mut page = format!(
        "{HEADER}\n\nVulkan frame preparation supplies the real Fast requests. Each Metal compile starts uncached. \
         Resource counts for emitted shaders are distinct argument indices in the MSL signature. \
         Counts for failed shaders describe the fallback Vulkan declarations.\n\n"
    );
    let mut requests = 0;
    let mut failures = 0;
    let mut scene_failures = 0;
    for (scene_no, path) in paths.iter().enumerate() {
        let section = format!("scene-{:02}", scene_no + 1);
        writeln!(
            page,
            "## {section}\n\n{} at frame {frame}\n",
            path.display()
        )
        .unwrap();
        let (opened, sources) = match capture_film(&gpu, path, frame) {
            Ok(capture) => capture,
            Err(error) => {
                writeln!(page, "Scene capture failed. {error}\n").unwrap();
                scene_failures += 1;
                continue;
            }
        };
        if let Err(error) = opened {
            writeln!(page, "Scene capture stopped early. {error}\n").unwrap();
            scene_failures += 1;
        }
        let rows: Vec<_> = sources
            .par_iter()
            .enumerate()
            .map(|(i, request)| {
                shader_row(
                    &output,
                    format!("{section}-{:03}", i + 1),
                    request,
                    bundled.as_deref(),
                )
            })
            .collect::<Result<_, _>>()?;
        requests += rows.len();
        failures += rows.iter().filter(|row| row.metal_error.is_some()).count();
        append_rows(&mut page, &rows);
        page.push('\n');
        fs::write(
            output.join(format!("{section}.json")),
            serde_json::to_vec_pretty(&rows)?,
        )?;
        fs::write(output.join("metal-list.md"), &page)?;
        eprintln!(
            "{section} {} requests, {:.1} seconds elapsed",
            rows.len(),
            start.elapsed().as_secs_f64()
        );
    }
    writeln!(
        page, "{failures} Slang failures in {requests} requests across {} scenes. {scene_failures} incomplete scene captures. Elapsed {:.1} seconds.",
        paths.len(), start.elapsed().as_secs_f64()
    ).unwrap();
    fs::write(output.join("metal-list.md"), page)?;
    if scene_failures > 0 {
        return Err(format!("{scene_failures} incomplete scene captures").into());
    }
    Ok(())
}

mod ray_witness {
    use super::*;
    use bytemuck::{Pod, Zeroable};
    use rendom_core::PieceRest;
    use rendom_gpu::{Buffer, Kernel, Memory, Mesh, ShapeRef, ShapeTable};
    use rendom_graph::{BufferId, Graph, Runner};
    use rendom_shader::{Compiler, ShaderSource};

    const COUNT: usize = 10_000;
    const PLACE: &str = r#"
#include "rendom/accel.slang"
struct Params { ShapeRef shape; float3 place; uint row; };
RENDOM_PUSH_CONSTANT ConstantBuffer<Params> params;
RWStructuredBuffer<RayInstance> instances;
[numthreads(1,1,1)] void main() {
    place_instance(instances, 0, float3(1,0,0), float3(0,1,0), float3(0,0,1),
        params.place, params.shape, params.row, 64, params.row + 17, InstanceOpacity::FromShape);
}
"#;
    const TRACE: &str = r#"
import piece;
struct ProbeFrame { float3 eye; float pixel; };
ConstantBuffer<ProbeFrame> frame;
#include "fast_shadows.slang"
struct ProbeRay { float3 origin; float tmax; float3 direction; uint pad; };
StructuredBuffer<ProbeRay> rays;
RWStructuredBuffer<uint4> answers;

uint3 identity(RaytracingAccelerationStructure scene, ProbeRay ray) {
    RayDesc desc = {ray.origin, 0.0, ray.direction, ray.tmax};
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, SHADOW_MASK, desc);
    while (q.Proceed()) {
        if (q.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
        if (cutThereRay(q.CandidateInstanceID(), q.CandidatePrimitiveIndex(),
                q.CandidateGeometryIndex(), q.CandidateTriangleBarycentrics(),
                ray.origin, ray.direction, q.CandidateTriangleRayT(), frame.pixel))
            q.CommitNonOpaqueTriangleHit();
    }
    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return uint3(0xffffffffu);
    return uint3(q.CommittedInstanceID(), q.CommittedGeometryIndex(), q.CommittedPrimitiveIndex());
}

[numthreads(64,1,1)] void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= 10000) return;
    ProbeRay ray = rays[id.x];
    uint open = uint(traceShadow(ray.origin, ray.direction, ray.tmax));
    uint3 hit = identity(flying, ray);
    if (hit.x == 0xffffffffu) hit = identity(landed, ray);
    answers[id.x] = uint4(open, hit);
}
"#;

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct Placement {
        shape: ShapeRef,
        place: [f32; 3],
        row: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable, Serialize)]
    struct Ray {
        origin: [f32; 3],
        tmax: f32,
        direction: [f32; 3],
        pad: u32,
    }

    fn import<T: bytemuck::NoUninit>(
        gpu: &Device,
        graph: &mut Graph,
        name: &str,
        data: &[T],
    ) -> Result<BufferId, Error> {
        Ok(graph.buffer(&gpu.upload(name, data)?))
    }

    fn place(
        graph: &mut Graph,
        kernel: &Kernel,
        table: &Buffer,
        instances: &Buffer,
        params: Placement,
    ) -> BufferId {
        let table = graph.buffer(table);
        let instances = graph.buffer(instances);
        graph
            .pass("place probe instance", kernel)
            .constants("params", &params)
            .read("shape_table", table)
            .write("instances", instances)
            .threads([1, 1, 1]);
        instances
    }

    pub(super) fn run(output: &Path) -> Result<(), Box<dyn StdError>> {
        fs::create_dir_all(output)?;
        fs::write(output.join("place.slang"), PLACE)?;
        fs::write(output.join("trace.slang"), TRACE)?;
        let gpu = Device::new(DeviceOptions::default())?;
        let compiler = Compiler::new()
            .include_dir(rendom_core::SLANG_FOLDER)
            .include_dir("<rendom>/render/fast");
        let place_source = ShaderSource::text("metal_ray_place.slang", PLACE);
        let trace_source = ShaderSource::text("metal_ray_trace.slang", TRACE).define("CUTS", 1);
        let skin_source = ShaderSource::file("<rendom>/geometry/skin.slang");
        let place_kernel = gpu.kernel(&compiler.compile(&place_source)?)?;
        let trace_kernel = gpu.kernel(&compiler.compile(&trace_source)?)?;
        let skin_kernel = gpu.kernel(&compiler.compile(&skin_source)?)?;
        for (name, source) in [
            ("place", place_source),
            ("trace", trace_source),
            ("skin", skin_source),
        ] {
            let shader = compiler.clone().target(Target::Metal).compile(&source)?;
            fs::write(
                output.join(format!("{name}.metal")),
                shader.metal_source().unwrap(),
            )?;
            fs::write(
                output.join(format!("{name}.metal.json")),
                shader.metal_reflection().unwrap(),
            )?;
        }

        let triangle = [[-1.0f32, -1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, 1.0, 0.0]];
        let leaf_corners = [
            [-1.0f32, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            triangle[0],
            triangle[1],
            triangle[2],
        ];
        let leaf_data = gpu.upload("leaf and receiver corners", &leaf_corners)?;
        let leaf_indices = gpu.upload("leaf and receiver indices", &[0u32, 1, 2, 3, 4, 5])?;
        let leaf = gpu.mesh_accel(
            "leaf and receiver",
            Mesh {
                corners: leaf_data.clone(),
                corner_count: 6,
                indices: leaf_indices,
                triangles: 1,
                asked: 1,
            },
        )?;
        let body_corners = gpu.buffer("posed body corners", 36, Memory::Device)?;
        let body_indices = gpu.upload("body indices", &[0u32, 1, 2])?;
        let body = gpu.dynamic_mesh_accel(
            "skinned body",
            Mesh {
                corners: body_corners.clone(),
                corner_count: 3,
                indices: body_indices,
                triangles: 1,
                asked: 0,
            },
        )?;
        let landed_shapes = gpu.upload_shapes(ShapeTable::from_shapes(vec![leaf.clone()]))?;
        let flying_shapes = gpu.upload_shapes(ShapeTable::from_shapes(vec![body.clone()]))?;
        let landed = gpu.scene_accel("landed", 1, &landed_shapes)?;
        let flying = gpu.scene_accel("flying", 1, &flying_shapes)?;
        let landed_instance = gpu.instance_buffer("landed placement", 1)?;
        let flying_instance = gpu.instance_buffer("flying placement", 1)?;

        let rays: Vec<_> = (0..COUNT)
            .map(|i| {
                let (x, tmax) = [
                    (-0.65, 2.5),
                    (0.4, 2.5),
                    (-0.65, 4.0),
                    (3.0, 3.0),
                    (5.0, 3.0),
                ][i % 5];
                let jitter = ((i / 5 % 41) as f32 - 20.0) * 0.001;
                Ray {
                    origin: [x + jitter, -0.75, 2.0],
                    tmax,
                    direction: [0.0, 0.0, -1.0],
                    pad: 0,
                }
            })
            .collect();
        let rays_buffer = gpu.upload("probe rays", &rays)?;
        let mut runner = Runner::new(&gpu);
        let mut all = Vec::new();
        let flags = [1u32, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let frame = [0.0f32, 0.0, 2.0, 0.001];
        let solid = 1u32;
        let dots: Vec<u32> = (0..64)
            .map(|i| if i % 4 >= 2 { u32::MAX } else { 0 })
            .collect();

        for (pose, shift) in [0.0f32, 2.0, 2.0].into_iter().enumerate() {
            let mut graph = Graph::new("reference Fast shadow rays");
            let leaf_id = graph.accel(&leaf);
            let body_id = graph.accel(&body);
            let landed_id = graph.accel(&landed);
            let flying_id = graph.accel(&flying);
            let inputs = graph.buffer(&rays_buffer);
            let corners = graph.buffer(&leaf_data);
            let posed = graph.buffer(&body_corners);
            let rest_places = import(&gpu, &mut graph, "bind pose corners", &triangle)?;
            let rest_normals = import(
                &gpu,
                &mut graph,
                "bind pose normals",
                &[[0.0f32, 0.0, 1.0]; 3],
            )?;
            let weights = import(
                &gpu,
                &mut graph,
                "one-bone weights",
                &[[0u32, 0, 0, 0, 1.0f32.to_bits(), 0, 0, 0]; 3],
            )?;
            let bones = import(
                &gpu,
                &mut graph,
                "pose bone",
                &[[1.0, 0.0, 0.0, shift, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]],
            )?;
            let skin_params = [
                0u32,
                0,
                0,
                3,
                2.0f32.to_bits(),
                2.0f32.to_bits(),
                2.0f32.to_bits(),
                0,
                0,
                0,
                0,
                0,
            ];
            let skin_places = graph.temp_buffer("render posed corners", 36);
            let skin_normals = graph.temp_buffer("render posed normals", 12);
            graph
                .pass("real skin shader", &skin_kernel)
                .constants("params", &skin_params)
                .read("rest_places", rest_places)
                .read("rest_normals", rest_normals)
                .read("skin_weights", weights)
                .read("bones", bones)
                .write("blas_corners", posed)
                .write("mesh_corners", skin_places)
                .write("mesh_normals", skin_normals)
                .threads([3, 1, 1]);
            if pose == 0 {
                graph.build_mesh("build leaf and receiver", leaf_id);
                let record = place(
                    &mut graph,
                    &place_kernel,
                    landed_shapes.buffer(),
                    &landed_instance,
                    Placement {
                        shape: ShapeRef::in_table(0),
                        place: [0.0; 3],
                        row: 0,
                    },
                );
                graph.build_scene("build landed", landed_id, record, 1);
            }
            if pose == 1 {
                graph.refit_mesh("refit posed body", body_id);
            } else {
                graph.build_mesh("build posed body", body_id);
            }
            let record = place(
                &mut graph,
                &place_kernel,
                flying_shapes.buffer(),
                &flying_instance,
                Placement {
                    shape: ShapeRef::in_table(0),
                    place: [3.0, 0.0, -0.5],
                    row: 1,
                },
            );
            graph.build_scene("build flying", flying_id, record, 1);

            let plane = graph.temp_buffer("inactive plane", 48);
            graph.fill(plane, 0);
            let rest = import(
                &gpu,
                &mut graph,
                "pieces",
                &[PieceRest {
                    full_size: [2.0; 3],
                    ..PieceRest::zeroed()
                }; 2],
            )?;
            let mesh_of = import(&gpu, &mut graph, "mesh index by row", &[1u32, 0])?;
            let meshes = import(
                &gpu,
                &mut graph,
                "mesh record",
                &[[0u32, 0, 0, 0, 0, 0, 0, 0, solid, 1]],
            )?;
            let cut_meshes = import(
                &gpu,
                &mut graph,
                "cut mesh",
                &[[0u32, 0, 0, 1, u32::MAX, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]],
            )?;
            let cut_parts = import(&gpu, &mut graph, "cut part", &[[0u32, 0, 1, 16, 16, 10]])?;
            let cut_uv = import(
                &gpu,
                &mut graph,
                "leaf UVs",
                &[
                    [0.0f32, 0.0],
                    [0.0, 0.0],
                    [0.0, 0.0],
                    [0.0, 0.0],
                    [1.0, 0.0],
                    [0.0, 1.0],
                ],
            )?;
            let cut_dots = import(&gpu, &mut graph, "leaf alpha dots", &dots)?;
            let cut_triangles = import(
                &gpu,
                &mut graph,
                "leaf triangles",
                &[[0u32, 1, 2], [3, 4, 5]],
            )?;
            let answers = graph.temp_buffer("probe answers", (COUNT * 16) as u64);
            graph
                .pass("Fast traceShadow and hit witnesses", &trace_kernel)
                .constants("frame", &frame)
                .constants("sparams", &flags)
                .read("landed", landed_id)
                .read("flying", flying_id)
                .read("planes", plane)
                .read("rays", inputs)
                .read("rest", rest)
                .read("mesh_of", mesh_of)
                .read("meshes", meshes)
                .read("cut_meshes", cut_meshes)
                .read("cut_parts", cut_parts)
                .read("cut_uv", cut_uv)
                .read("cut_dots", cut_dots)
                .read("cut_triangles", cut_triangles)
                .read("cut_corners", corners)
                .write("answers", answers)
                .threads([COUNT as u32, 1, 1]);
            let readback = graph.read_back(answers);
            let pending = runner.start(graph)?;
            let answers = runner.finish(pending)?.values::<[u32; 4]>(readback)?;
            assert_eq!(answers.len(), COUNT);
            let miss = [1, u32::MAX, u32::MAX, u32::MAX];
            let body = [0, 1, 0, 0];
            let expected = [
                miss,
                [0, 0, 1, 0],
                [0, 0, 0, 0],
                if pose == 0 { body } else { miss },
                if pose == 0 { miss } else { body },
            ];
            for (i, answer) in answers.iter().enumerate() {
                assert_eq!(
                    *answer,
                    expected[i % expected.len()],
                    "pose {pose}, ray {i}"
                );
            }
            all.push(answers);
        }
        assert_eq!(all[1], all[2], "refit differs from rebuild");
        fs::write(output.join("rays.json"), serde_json::to_vec(&rays)?)?;
        fs::write(
            output.join("geometry.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "leaf_and_receiver": {
                    "corners": leaf_corners,
                    "indices": [0,1,2,3,4,5],
                    "uv": [[0,0],[0,0],[0,0],[0,0],[1,0],[0,1]],
                    "opaque_triangles": 1,
                    "candidate_triangles": 1,
                    "mask_size": [16,16],
                    "mask_u32": dots,
                    "instance_row": 0,
                    "instance_place": [0,0,0],
                },
                "skinned_body": {
                    "bind_corners": triangle,
                    "indices": [0,1,2],
                    "bounds_size": [2,2,2],
                    "bone_translation_x": [0,2,2],
                    "instance_row": 1,
                    "instance_place": [3,0,-0.5],
                },
                "ray_mask": 64,
                "frame_eye": [0,0,2],
                "frame_pixel": 0.001,
                "CUTS": 1,
            }))?,
        )?;
        fs::write(
            output.join("answers.json"),
            serde_json::to_vec(&serde_json::json!({
                "columns": ["visible", "row", "geometry", "primitive"],
                "initial": all[0], "refit": all[1], "rebuild": all[2],
            }))?,
        )?;
        println!("{COUNT} Fast rays matched expected answers at both poses and after rebuild");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rendom_shader::{Compiler, ShaderSource};

    #[test]
    fn a_planted_metal_fault_remains_in_the_inventory() {
        let output = tempfile::tempdir().unwrap();
        let request = ShaderRequest {
            compiler: Compiler::new().cache_dir(None),
            source: ShaderSource::text(
                "metal-planted.slang",
                "float4 vertex(uint n : SV_DrawIndex) : SV_Position { return float4(n, 0, 0, 1); }",
            )
            .entry("vertex")
            .stage(rendom_shader::Stage::Vertex),
        };
        let row = shader_row(output.path(), "fault".into(), &request, None).unwrap();
        let mut page = String::new();
        append_rows(&mut page, &[row]);
        assert!(
            page.contains("metal-planted.slang:1:") && page.contains("E40006"),
            "{page}"
        );
        assert!(output.path().join("fault.err.txt").is_file());
    }
}
