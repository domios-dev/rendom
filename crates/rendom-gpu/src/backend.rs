//! A graphics device, the commands recorded for it, and the window images it lends.
//!
//! The next part of the seam adds depth and sample counts, several color targets, indirect
//! draws and dispatches, and copies of resource parts. These fit in attachment descriptions,
//! draw and dispatch arguments, and copy regions.

use crate::{Answers, Filter, GraphicsPipelineDesc, ImageDesc, Memory, Result, ShapeRef, Ticket};
use raw_window_handle::HasWindowHandle;
use rendom_shader::{Shader, Target};
use std::ops::Deref;
use std::time::Duration;

#[cfg(test)]
mod tests;
mod vulkan;

pub use vulkan::Raw;

/// Records commands in order and gives each submission a ticket and its own answers.
///
/// The backend may be shared across threads. Begin, record, and submit may run on any
/// thread, with exclusive access to the encoder. On one queue, record and submit each list
/// before recording the next one. An encoder can move between threads if its type is `Send`.
/// Polling and waiting may happen from other threads. Record a wait from the last writer
/// to each dependent use, and from every intervening reader to the next writer. These
/// dependencies also apply across submissions.
///
/// Keep caller handles through submission. After submitting, callers may free or drop their
/// handles and the submitted-work receipt immediately. The backend retains the resources
/// used by the submission until its ticket is complete. Free takes the caller's handle at
/// once and does not wait. Dropping the device or a screen can wait for outstanding work
/// before destroying its queue or window resources.
pub trait Backend: Send + Sync {
    type Raw;
    type Encoder;
    type Submitted;
    type Readback: Deref<Target = [u8]>;
    type Screen: Screen<Raw = Self::Raw>;

    fn target(&self) -> Target;
    fn make(&self, thing: Thing<'_, Self::Raw>) -> Result<Self::Raw>;
    /// Resolves an input while preparing the caller's bindings. Resolve again for a new layout.
    fn slot(&self, program: &Self::Raw, name: &str) -> Result<Slot>;
    fn shapes(&self, shapes: &[Self::Raw]) -> Result<(Self::Raw, Vec<ShapeRef>)>;
    fn free(&self, raw: Self::Raw);
    fn begin(&self) -> Result<Self::Encoder>;
    fn record(&self, encoder: &mut Self::Encoder, command: Command<'_, Self::Raw>) -> Result<()>;
    fn submit(&self, encoder: Self::Encoder) -> Result<Self::Submitted>;
    fn ticket(&self, submitted: &Self::Submitted) -> Ticket;
    /// Polls the completed prefix of the queue without waiting.
    fn done(&self) -> Result<Ticket>;
    fn wait(&self, ticket: Ticket, most: Duration) -> Result<()>;
    fn answers<'a>(&self, submitted: &'a Self::Submitted) -> Result<Option<&'a Answers>>;
    fn read(&self, buffer: &Self::Raw) -> Result<Self::Readback>;
    fn screen(&self, window: &dyn HasWindowHandle, size: (u32, u32)) -> Result<Self::Screen>;
}

/// Create, lend, resize, show, and drop a screen on the thread that owns its window.
pub trait Screen {
    type Raw;
    type Loan;

    fn lend(&mut self, size: (u32, u32)) -> Result<Option<Self::Loan>>;
    /// Returns the loan by presenting the rendered source after its ticket.
    fn show(&mut self, loan: Self::Loan, src: &Self::Raw, after: Ticket) -> Result<bool>;
    fn resize(&mut self, size: (u32, u32)) -> Result<bool>;
}

pub enum Thing<'a, R> {
    Buffer {
        name: &'a str,
        size: u64,
        memory: Memory,
    },
    Instances {
        name: &'a str,
        count: u32,
    },
    Image {
        name: &'a str,
        desc: ImageDesc,
    },
    Mesh {
        name: &'a str,
        corners: &'a R,
        corner_count: u32,
        indices: &'a R,
        triangles: u32,
    },
    Scene {
        name: &'a str,
        count: u32,
        /// The same table bound when the instances are placed.
        shapes: &'a R,
    },
    Kernel(&'a Shader),
    Pipeline(&'a GraphicsPipelineDesc<'a>),
}

pub enum Input<'a, R> {
    Resource(&'a R),
    Constants(&'a [u8]),
    Sampler(Filter),
}

/// One input position in the layout that issued it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slot(usize);

impl Slot {
    /// Assigns a slot when making a backend's argument layout.
    pub fn from_index(index: usize) -> Self {
        Self(index)
    }

    pub fn index(self) -> usize {
        self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Use {
    Upload,
    BuildInput,
    BuildOutput,
    ShaderRead,
    ShaderWrite,
    Color,
    CopyFrom,
    CopyTo,
}

pub enum Command<'a, R> {
    Upload {
        to: &'a R,
        offset: u64,
        bytes: &'a [u8],
    },
    Build {
        to: &'a R,
        instances: Option<(&'a R, u32)>,
    },
    Dispatch {
        kernel: &'a R,
        inputs: &'a [(Slot, Input<'a, R>)],
        groups: [u32; 3],
    },
    Draw {
        pipeline: &'a R,
        inputs: &'a [(Slot, Input<'a, R>)],
        color: &'a R,
        size: [u32; 2],
        vertices: u32,
    },
    CopyToBuffer {
        from: &'a R,
        to: &'a R,
    },
    Wait {
        on: &'a R,
        from: Use,
        to: Use,
    },
    Stamp,
}
