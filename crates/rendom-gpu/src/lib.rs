//! Vulkan device, memory, submission, acceleration structures and GPU timing.
//!
//! This crate knows buffers, images, ray structures, kernels and lists of commands. It knows nothing of scenes. A
//! renderer normally declares passes with `rendom-graph` and only makes its lasting things here:
//!
//! ```no_run
//! use rendom_gpu::*;
//! use rendom_shader::{Compiler, ShaderSource};
//! let gpu = Device::new(DeviceOptions::default())?;                  // one per process
//! let kernel = gpu.kernel(&Compiler::new().compile(&ShaderSource::file("trace.slang"))?)?;
//! let shape = gpu.unit_box()?;                                       // the shape of all pieces
//! let shapes = gpu.upload_shapes(ShapeTable::from_shapes(vec![shape]))?;
//! let scene = gpu.scene_accel("pieces", 100_000, &shapes)?;          // room for them, built in the frame
//! let table = gpu.upload("table", &[1.0f32, 2.0])?;
//! # Ok::<(), Error>(())
//! ```
//!
//! - **Barriers** come from what each command touches ([`Commands`]); nobody writes one.
//! - **Lifetime.** Handles are cheap clones. A thing goes when its last handle and the last submission using it are
//!   gone. Nothing on the card outlives the [`Device`].
//! - **Memory.** No call reads or writes outside a buffer, and main memory the card may still use is closed from here
//!   (`gpu.buffer_busy`). What a shader does with its own indices and addresses is not checked.
//! - **Failure.** A call that fails changes nothing. Every call returns [`Error`] with code, message and next step.
//!   After a lost device every further call fails with `gpu.device_lost`; drop everything and open a new device.
//!   Waiting never lasts for ever.
//! - **Settings.** `RENDOM_VALIDATION=1` turns the validation layer on; [`Device::check`] then fails if it complained.
mod accel;
pub mod backend;
mod commands;
mod device;
mod graphics;
mod kernel;
mod memory;
mod swapchain;
mod ticket;

#[cfg(test)]
extern crate self as rendom_gpu;

pub use accel::{Accel, InstanceShapes, Mesh, ShapeRef, ShapeTable, UNIT_BOX_SIDES};
pub use commands::{Binding, Commands, Filter, Submission};
pub use device::{Device, DeviceInfo, DeviceOptions, Fault, Speed};
pub use graphics::{
    BlendMode, ClearColor, ColorAttachment, CompareOp, DepthAttachment, DrawGeometry,
    GraphicsPipeline, GraphicsPipelineDesc,
};
pub use kernel::Kernel;
pub use memory::{Buffer, BufferRequest, Bytes, Format, Image, ImageDesc, ImageUsage, Memory};
pub use rendom_shader::{Error, Place, Result};
pub use swapchain::{LentImage, Overlay, PresentOutcome, Swapchain, Viewport};
pub use ticket::{Answers, Ticket, TicketQueue};
