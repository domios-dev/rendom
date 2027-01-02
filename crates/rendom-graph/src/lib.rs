//! Passes with declared inputs and outputs, barriers and temporary images.
//!
//! ```no_run
//! use rendom_gpu::*;
//! use rendom_graph::{Graph, Runner};
//! # fn frame(gpu: &Device, move_boxes: &Kernel, trace: &Kernel, scene: &Accel, params: &[u32; 4]) -> Result<()> {
//! let mut runner = Runner::new(gpu);
//! let mut g = Graph::new("frame 12");
//! let instances = g.temp_instances("instances", 1000);
//! let picture = g.temp_image("picture", ImageDesc::new(1080, 1920, Format::Rgba32Float));
//! let scene = g.accel(scene);
//! g.pass("move", move_boxes).constants("params", params).write("instances", instances).threads([1000, 1, 1]);
//! g.build_scene("build", scene, instances, 1000);
//! g.pass("trace", trace).constants("params", params).read("scene", scene).write("picture", picture).threads([1080, 1920, 1]);
//! let pixels = g.read_back(picture);
//! let frame = runner.start(g)?;          // returns at once: prepare the next frame
//! let done = runner.finish(frame)?;      // an error here means there is no picture
//! println!("{:?} {}", done.values::<[f32; 4]>(pixels)?[0], done.report.gpu_ms);
//! # Ok(()) }
//! ```
//!
//! - **Order.** Passes run in the order they are declared, so sums over samples are always added in the same order.
//! - **Full and gentle** run the same passes. Long passes are cut into bands of thread groups; the shader sees the
//!   thread numbers of the whole and cannot tell. So the picture is the same.
//! - **Time.** Every frame carries the time of each pass on the card ([`Report`]).
//! - **Empty frames.** Reading what nobody wrote is an error, and pixels exist only in a [`Finished`] frame, which the
//!   card has signed with the number of the frame after copying them.
//! - **Reload.** [`Kernels`] keeps the last good version of every shader and follows the files.
mod costs;
mod dependencies;
mod graph;
mod kernels;
#[cfg(feature = "graph-proof")]
pub mod proof;
mod runner;
pub mod start_trace;

pub use graph::{
    AccelId, BufferId, DrawBuilder, Graph, Id, ImageId, PassBuilder, Readback, RenderPassBuilder,
};
pub use kernels::{KernelId, Kernels, Reload};
pub use runner::{Experience, Finished, Frame, Pace, PassTime, Report, Runner};
