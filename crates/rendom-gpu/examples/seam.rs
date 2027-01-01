//! A small frame through the graphics backend.
//!
//! `cargo run -p rendom-gpu --example seam -- --show` also lends and returns a window image.

use raw_window_handle::HasWindowHandle;
use rendom_gpu::backend::{Backend, Command, Input, Screen, Thing, Use};
use rendom_gpu::{
    BlendMode, CompareOp, Device, DeviceOptions, Error, Format, GraphicsPipelineDesc, ImageDesc,
    Memory, Result,
};
use rendom_shader::{Compiler, ShaderSource, Stage};
use std::time::Duration;

const SIZE: [u32; 2] = [16, 16];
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

fn frame<B: Backend>(backend: &B, window: Option<&dyn HasWindowHandle>) -> Result<()> {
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
    let pixels = buffer("pixels", desc.bytes(), Memory::Readback)?;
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
    let scene = backend.make(Thing::Scene {
        name: "one shape",
        count: 1,
        shapes: &shapes,
    })?;
    let (table, references) = backend.shapes(&shapes)?;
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
    record!(Command::Draw {
        pipeline: &pipeline,
        inputs: &[(draw_hits, Input::Resource(&hits))],
        color: &color,
        size: SIZE,
        vertices: 3
    })?;
    record!(Command::Wait {
        on: &color,
        from: Use::Color,
        to: Use::CopyFrom
    })?;
    record!(Command::CopyToBuffer {
        from: &color,
        to: &pixels
    })?;
    record!(Command::Stamp)?;

    let work = backend.submit(list)?;
    let ticket = backend.ticket(&work);
    for raw in [
        corners, indices, hits, instances, table, scene, place, trace, pipeline,
    ]
    .into_iter()
    .chain(shapes)
    {
        backend.free(raw);
    }
    if let Some(window) = window {
        let size = (SIZE[0], SIZE[1]);
        let mut screen = backend.screen(window, size)?;
        let loan = screen.lend(size)?.ok_or_else(|| {
            Error::new(
                "seam.window",
                "The window lent no image",
                "Open a visible window.",
            )
        })?;
        if !screen.show(loan, &color, ticket)? {
            return Err(Error::new(
                "seam.window",
                "The window did not show the image",
                "Keep the window visible during the check.",
            ));
        }
        println!("Window returned its loan after ticket {}", ticket.number());
    }
    backend.wait(ticket, Duration::from_secs(5))?;
    assert!(backend.done()?.includes(ticket));
    assert_eq!(
        backend
            .answers(&work)?
            .expect("finished ticket")
            .stamps
            .len(),
        2
    );
    {
        let bytes = backend.read(&pixels)?;
        assert_eq!(bytes.len(), desc.bytes() as usize);
        assert!(bytes.chunks_exact(4).all(|pixel| pixel == [0, 255, 0, 255]));
    }
    backend.free(pixels);
    println!(
        "{} green pixels in the rasterized ray result",
        SIZE[0] * SIZE[1]
    );
    Ok(())
}

fn main() -> Result<()> {
    let show = std::env::args().any(|arg| arg == "--show");
    let gpu = Device::new(DeviceOptions {
        present: show,
        ..DeviceOptions::default()
    })?;
    #[cfg(windows)]
    let window = if show {
        Some(win::Window::open()?)
    } else {
        None
    };
    #[cfg(windows)]
    frame(&gpu, window.as_ref().map(|w| w as &dyn HasWindowHandle))?;
    #[cfg(not(windows))]
    frame(&gpu, None)?;
    gpu.check()
}

#[cfg(windows)]
mod win {
    use super::*;
    use raw_window_handle::{HandleError, RawWindowHandle, Win32WindowHandle, WindowHandle};
    use std::{num::NonZeroIsize, ptr};

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleW(name: *const u16) -> isize;
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn CreateWindowExW(
            ex_style: u32,
            class: *const u16,
            title: *const u16,
            style: u32,
            x: i32,
            y: i32,
            width: i32,
            height: i32,
            parent: isize,
            menu: isize,
            instance: isize,
            parameter: *const (),
        ) -> isize;
        fn DestroyWindow(window: isize) -> i32;
    }

    pub struct Window {
        handle: NonZeroIsize,
        instance: NonZeroIsize,
    }

    impl Window {
        pub fn open() -> Result<Self> {
            let class = "STATIC\0".encode_utf16().collect::<Vec<_>>();
            let title = "RENDOM graphics seam\0".encode_utf16().collect::<Vec<_>>();
            let instance = NonZeroIsize::new(unsafe { GetModuleHandleW(ptr::null()) })
                .expect("the running program has a module handle");
            let window = unsafe {
                CreateWindowExW(
                    0,
                    class.as_ptr(),
                    title.as_ptr(),
                    0x10cf0000,
                    100,
                    100,
                    160,
                    160,
                    0,
                    0,
                    instance.get(),
                    ptr::null(),
                )
            };
            let handle = NonZeroIsize::new(window).ok_or_else(|| {
                Error::new(
                    "seam.window",
                    std::io::Error::last_os_error().to_string(),
                    "Run the example on the Windows desktop.",
                )
            })?;
            Ok(Self { handle, instance })
        }
    }

    impl HasWindowHandle for Window {
        fn window_handle(&self) -> std::result::Result<WindowHandle<'_>, HandleError> {
            let mut handle = Win32WindowHandle::new(self.handle);
            handle.hinstance = Some(self.instance);
            let raw = RawWindowHandle::Win32(handle);
            // SAFETY: this window stays open until the owner is dropped.
            Ok(unsafe { WindowHandle::borrow_raw(raw) })
        }
    }

    impl Drop for Window {
        fn drop(&mut self) {
            unsafe { DestroyWindow(self.handle.get()) };
        }
    }
}
