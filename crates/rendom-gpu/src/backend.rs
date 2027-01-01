//! A graphics device, the commands recorded for it, and the window images it lends.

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
pub trait Backend: Send + Sync {
    type Raw;
    type Encoder;
    type Submitted;
    type Readback: Deref<Target = [u8]>;
    type Screen: Screen<Raw = Self::Raw>;

    fn target(&self) -> Target;
    fn make(&self, thing: Thing<'_, Self::Raw>) -> Result<Self::Raw>;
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
        shapes: &'a [R],
    },
    Kernel(&'a Shader),
    Pipeline(&'a GraphicsPipelineDesc<'a>),
}

pub enum Input<'a, R> {
    Resource(&'a R),
    Constants(&'a [u8]),
    Sampler(Filter),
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
        inputs: &'a [(&'a str, Input<'a, R>)],
        groups: [u32; 3],
    },
    Draw {
        pipeline: &'a R,
        inputs: &'a [(&'a str, Input<'a, R>)],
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
