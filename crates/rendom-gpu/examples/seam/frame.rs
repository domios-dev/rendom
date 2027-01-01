//! Frame sequences shared by the fake and the validating Vulkan example.

use rendom_gpu::backend::{Backend, Command, Input, Screen, Thing, Use};
use rendom_gpu::{
    BlendMode, CompareOp, Error, Format, GraphicsPipelineDesc, ImageDesc, Memory, Result, Ticket,
};
use rendom_shader::{Compiler, ShaderSource, Stage};
use std::time::{Duration, Instant};

pub const SIZE: [u32; 2] = [16, 16];
const PLACE: &str = r#"
#include "rendom/accel.slang"
struct Params { ShapeRef shape; };
RENDOM_PUSH_CONSTANT ConstantBuffer<Params> params;
RWStructuredBuffer<RayInstance> instances;
[numthreads(1,1,1)]
void main() {
    place_instance(instances, 0, float3(1,0,0), float3(0,1,0), float3(0,0,1),
                   0, params.shape, 0, 255, 0, InstanceOpacity::Opaque);
}
"#;
const TRACE: &str = r#"
RaytracingAccelerationStructure scene;
RWStructuredBuffer<uint> hits;
[numthreads(1,1,1)]
void main() {
    RayDesc ray = { float3(0,0,1), 0.0, float3(0,0,-1), 2.0 };
    RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
    query.TraceRayInline(scene, RAY_FLAG_NONE, 255, ray);
    while (query.Proceed()) {}
    hits[0] = query.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? 1 : 0;
}
"#;
const VERTEX: &str = r#"
float4 main(uint id : SV_VertexID) : SV_Position {
    float2 xy = float2(id == 1 ? 3.0 : -1.0, id == 2 ? 3.0 : -1.0);
    return float4(xy, 0.0, 1.0);
}
"#;
const FRAGMENT: &str = r#"
StructuredBuffer<uint> hits;
float4 main() : SV_Target {
    return hits[0] == 1 ? float4(0,1,0,1) : float4(1,0,0,1);
}
"#;

pub fn frame<B: Backend>(
    backend: &B,
    mut screen: Option<&mut B::Screen>,
    progress: impl Fn(&B, Ticket),
    pixels_match: impl Fn(&[u8]),
) -> Result<()> {
    let compiler = Compiler::new().target(backend.target());
    let place = compiler.compile(&ShaderSource::text("seam_place.slang", PLACE))?;
    let trace = compiler.compile(&ShaderSource::text("seam_trace.slang", TRACE))?;
    let vertex =
        compiler.compile(&ShaderSource::text("seam_vertex.slang", VERTEX).stage(Stage::Vertex))?;
    let fragment = compiler
        .compile(&ShaderSource::text("seam_pixel.slang", FRAGMENT).stage(Stage::Fragment))?;
    let place = backend.make(Thing::Kernel(&place))?;
    let trace = backend.make(Thing::Kernel(&trace))?;
    let pipeline = backend.make(Thing::Pipeline(&GraphicsPipelineDesc {
        name: "draw the result of the ray",
        vertex: &vertex,
        fragment: &fragment,
        color_formats: &[Format::Rgba8],
        depth_format: None,
        samples: 1,
        cull_back: false,
        depth_test: false,
        depth_write: false,
        depth_compare: CompareOp::Always,
        blend: BlendMode::None,
    }))?;

    let place_params = backend.slot(&place, "params")?;
    let place_table = backend.slot(&place, "shape_table")?;
    let place_instances = backend.slot(&place, "instances")?;
    let trace_scene = backend.slot(&trace, "scene")?;
    let trace_hits = backend.slot(&trace, "hits")?;
    let draw_hits = backend.slot(&pipeline, "hits")?;

    let positions = [[-1.0f32, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]];
    let triangles = [0u32, 1, 2];
    let buffer = |name, size, memory| backend.make(Thing::Buffer { name, size, memory });
    let corners = buffer(
        "triangle corners",
        size_of_val(&positions) as u64,
        Memory::Device,
    )?;
    let indices = buffer(
        "triangle indices",
        size_of_val(&triangles) as u64,
        Memory::Device,
    )?;
    let hits = buffer("ray answer", 4, Memory::Device)?;
    let desc = ImageDesc::new(SIZE[0], SIZE[1], Format::Rgba8);
    let readings = [
        buffer("readback after wait", desc.bytes(), Memory::Readback)?,
        buffer("readback after poll", desc.bytes(), Memory::Readback)?,
    ];
    let color = backend.make(Thing::Image {
        name: "seam picture",
        desc,
    })?;
    let instances = backend.make(Thing::Instances {
        name: "one instance",
        count: 1,
    })?;
    let shapes = [backend.make(Thing::Mesh {
        name: "one triangle",
        corners: &corners,
        corner_count: 3,
        indices: &indices,
        triangles: 1,
    })?];
    let (table, references) = backend.shapes(&shapes)?;
    assert!(
        backend
            .make(Thing::Scene {
                name: "unrelated buffer",
                count: 2,
                shapes: &corners,
            })
            .is_err()
    );
    let scene = backend.make(Thing::Scene {
        name: "one shape",
        count: 2,
        shapes: &table,
    })?;
    let before_draw = backend.done()?;
    let mut list = backend.begin()?;
    macro_rules! record {
        ($command:expr) => {
            backend.record(&mut list, $command)
        };
    }
    record!(Command::Stamp)?;
    record!(Command::Upload {
        to: &corners,
        offset: 0,
        bytes: bytemuck::cast_slice(&positions)
    })?;
    record!(Command::Upload {
        to: &indices,
        offset: 0,
        bytes: bytemuck::cast_slice(&triangles)
    })?;
    for on in [&corners, &indices] {
        record!(Command::Wait {
            on,
            from: Use::Upload,
            to: Use::BuildInput
        })?;
    }
    record!(Command::Build {
        to: &shapes[0],
        instances: None
    })?;
    record!(Command::Wait {
        on: &shapes[0],
        from: Use::BuildOutput,
        to: Use::BuildInput
    })?;
    record!(Command::Wait {
        on: &table,
        from: Use::Upload,
        to: Use::ShaderRead
    })?;
    record!(Command::Dispatch {
        kernel: &place,
        inputs: &[
            (
                place_params,
                Input::Constants(bytemuck::bytes_of(&references[0]))
            ),
            (place_table, Input::Resource(&table)),
            (place_instances, Input::Resource(&instances)),
        ],
        groups: [1; 3],
    })?;
    record!(Command::Wait {
        on: &instances,
        from: Use::ShaderWrite,
        to: Use::BuildInput
    })?;
    assert!(
        record!(Command::Build {
            to: &scene,
            instances: Some((&instances, 2))
        })
        .is_err()
    );
    record!(Command::Build {
        to: &scene,
        instances: Some((&instances, 1))
    })?;
    record!(Command::Wait {
        on: &scene,
        from: Use::BuildOutput,
        to: Use::ShaderRead
    })?;
    record!(Command::Dispatch {
        kernel: &trace,
        inputs: &[
            (trace_scene, Input::Resource(&scene)),
            (trace_hits, Input::Resource(&hits))
        ],
        groups: [1; 3],
    })?;
    record!(Command::Wait {
        on: &hits,
        from: Use::ShaderWrite,
        to: Use::ShaderRead
    })?;
    let raster_inputs = [(draw_hits, Input::Resource(&hits))];
    let draw = || Command::Draw {
        pipeline: &pipeline,
        inputs: &raster_inputs,
        color: &color,
        size: SIZE,
        vertices: 3,
    };
    record!(draw())?;
    record!(Command::Stamp)?;
    let first = backend.submit(list)?;
    let drawn = backend.ticket(&first);
    for raw in [corners, indices, instances, table, scene, place, trace]
        .into_iter()
        .chain(shapes)
    {
        backend.free(raw);
    }

    if let Some(window) = screen.as_mut() {
        let size = (SIZE[0], SIZE[1]);
        let lend = |screen: &mut B::Screen| {
            screen.lend(size)?.ok_or_else(|| {
                Error::new(
                    "seam.window",
                    "The window lent no image",
                    "Open a visible window.",
                )
            })
        };
        // A dropped loan returns to the same window. A ticket from before the draw cannot show it.
        drop(lend(window)?);
        let stale = lend(window)?;
        assert!(window.show(stale, &color, before_draw).is_err());
        let next = lend(window)?;
        assert!(window.show(next, &color, drawn)?);
    }
    progress(backend, drawn);

    let copy = |list: &mut B::Encoder, to: &B::Raw| {
        backend.record(
            list,
            Command::Wait {
                on: &color,
                from: Use::Color,
                to: Use::CopyFrom,
            },
        )?;
        backend.record(list, Command::CopyToBuffer { from: &color, to })
    };
    for (index, pixels) in readings.into_iter().enumerate() {
        // Put it back in the raster layout before recording a copy that will never run.
        let mut raster = backend.begin()?;
        backend.record(
            &mut raster,
            Command::Wait {
                on: &color,
                from: Use::Color,
                to: Use::Color,
            },
        )?;
        backend.record(&mut raster, draw())?;
        let redraw = backend.submit(raster)?;
        progress(backend, backend.ticket(&redraw));
        drop(redraw);

        let mut discarded = backend.begin()?;
        copy(&mut discarded, &pixels)?;
        if index == 1 {
            assert!(
                backend
                    .record(
                        &mut discarded,
                        Command::CopyToBuffer {
                            from: &color,
                            to: &color,
                        }
                    )
                    .is_err()
            );
        }
        drop(discarded);

        let mut readback = backend.begin()?;
        copy(&mut readback, &pixels)?;
        let receipt = backend.submit(readback)?;
        let ticket = backend.ticket(&receipt);
        drop(receipt);
        progress(backend, ticket);
        if index == 0 {
            backend.wait(ticket, Duration::from_secs(5))?;
        } else {
            let start = Instant::now();
            while !backend.done()?.includes(ticket) {
                assert!(
                    start.elapsed() < Duration::from_secs(5),
                    "the readback did not complete"
                );
                std::thread::yield_now();
            }
        }
        {
            let bytes = backend.read(&pixels)?;
            assert_eq!(bytes.len(), desc.bytes() as usize);
            pixels_match(&bytes);
        }
        backend.free(pixels);
    }
    assert_eq!(
        backend
            .answers(&first)?
            .expect("finished ticket")
            .stamps
            .len(),
        2
    );
    Ok(())
}
