//! A graphics device, the commands recorded for it, and the window images it lends.

use crate::{
    Answers, BufferRequest, ColorAttachment, DepthAttachment, DrawGeometry, Filter,
    GraphicsPipelineDesc, ImageDesc, Memory, Overlay, Result, ShapeRef, Speed, Ticket, Viewport,
};
use raw_window_handle::HasWindowHandle;
use rendom_shader::{Shader, Target};
use std::ops::Deref;
use std::sync::Arc;
use std::time::Duration;

#[cfg(any(test, feature = "graph-proof"))]
mod tests;
#[cfg(feature = "graph-proof")]
pub use tests::Fake;
mod vulkan;

pub use vulkan::Raw;
pub(crate) use vulkan::{Dispatch, dispatch_named};

/// How inline ray queries are executed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rays {
    None,
    Software,
    Hardware,
}

/// Features available to the render planner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Abilities {
    pub rays: Rays,
}

impl Abilities {
    /// Every current drawing way uses inline ray queries.
    pub fn require_inline_rays(self) -> Result<()> {
        if self.rays == Rays::None {
            return Err(crate::Error::new(
                "gpu.cannot",
                "This renderer requires inline ray queries for every drawing way",
                "Use a graphics device and backend that support inline ray queries, then draw again.",
            ));
        }
        Ok(())
    }
}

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
    fn abilities(&self) -> Abilities;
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

/// Allocation and timing operations used by the pass scheduler.
pub trait GraphBackend: Backend<Raw: Clone> + Clone {
    type AllocationLife;

    fn begin_graph(&self) -> Result<Self::Encoder> {
        self.begin()
    }

    fn speed(&self) -> Speed;
    fn has_validation(&self) -> bool;
    fn check(&self) -> Result<()>;
    fn tick_ms(&self) -> f64;
    fn has_stamps(&self, encoder: &Self::Encoder, count: u32) -> bool;
    fn wait_answers<'a>(&self, submitted: &'a Self::Submitted, what: &str) -> Result<&'a Answers>;
    fn name<'a>(&self, resource: &'a Self::Raw) -> &'a str;
    fn allocation(&self, resource: &Self::Raw) -> Allocation;
    fn filled(&self, resource: &Self::Raw) -> bool;
    fn forget_content(&self, resource: &Self::Raw);
    fn is_shared(&self, resource: &Self::Raw) -> bool;
    fn reuse_buffer(&self, resource: &Self::Raw, request: BufferRequest) -> bool;
    /// An allocation identity. It may be reused after its last handle is dropped.
    fn identity(resource: &Self::Raw) -> usize;
    /// A token that checks allocation lifetime without retaining the resource.
    fn allocation_life(&self, resource: &Self::Raw) -> Self::AllocationLife;
    fn allocation_alive(&self, life: &Self::AllocationLife) -> bool;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Allocation {
    Buffer(u64),
    Image(ImageDesc),
    Acceleration,
    Other,
}

/// Create, lend, resize, show, and drop a screen on the thread that owns its window.
pub trait Screen {
    type Raw;
    type Loan;

    fn lend(&mut self, size: (u32, u32)) -> Result<Option<Self::Loan>>;
    /// Returns the loan by presenting the rendered source after its ticket.
    fn show(&mut self, loan: Self::Loan, src: &Self::Raw, after: Ticket) -> Result<bool> {
        self.show_view(loan, Presentation::new(src), after)
    }
    fn show_view(
        &mut self,
        loan: Self::Loan,
        picture: Presentation<'_, Self::Raw>,
        after: Ticket,
    ) -> Result<bool>;
    fn resize(&mut self, size: (u32, u32)) -> Result<bool>;
}

pub struct Presentation<'a, R> {
    pub source: &'a R,
    pub overlays: &'a [Overlay<'a, R>],
    pub viewport: Viewport,
    pub bottom_space: u32,
    pub background: [u8; 3],
}

impl<'a, R> Presentation<'a, R> {
    pub fn new(source: &'a R) -> Self {
        Self {
            source,
            overlays: &[],
            viewport: Viewport::Fit,
            bottom_space: 0,
            background: [0; 3],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshBuild {
    Static,
    Refittable,
    Compactable,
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
        masked_triangles: u32,
        build: MeshBuild,
    },
    PackedMesh {
        name: &'a str,
        bytes: u64,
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
    /// A writable shader resource whose previous contents are also read.
    Update(&'a R),
    Constants(ConstantBytes<'a>),
    Sampler(Filter),
}

/// Constant data can borrow small arguments or retain a shared block without copying its bytes.
pub enum ConstantBytes<'a> {
    Borrowed(&'a [u8]),
    Shared(&'a Arc<[u8]>),
}

impl Deref for ConstantBytes<'_> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Borrowed(bytes) => bytes,
            Self::Shared(bytes) => bytes,
        }
    }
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
    Depth,
    Index,
    Indirect,
    CopyFrom,
    CopyTo,
    /// A storage binding read and written in one command.
    ShaderUpdate,
    /// An attachment loaded before rendering.
    ColorLoad,
    DepthLoad,
    /// An acceleration structure read and written by an in-place refit.
    BuildUpdate,
}

impl Use {
    pub fn reads_before_write(self) -> bool {
        matches!(self, Self::ShaderUpdate | Self::ColorLoad | Self::DepthLoad | Self::BuildUpdate)
    }
}

/// Byte ranges for buffer-to-buffer copies. Image copies use complete images.
#[derive(Clone, Copy, Debug, Default)]
pub enum CopyRegion {
    #[default]
    Whole,
    Bytes {
        source: u64,
        destination: u64,
        size: u64,
    },
}

pub struct Draw<'a, R> {
    pub pipeline: &'a R,
    pub inputs: &'a [(Slot, Input<'a, R>)],
    pub geometry: DrawGeometry<&'a R>,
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
    Refit {
        mesh: &'a R,
    },
    AskPackedSizes {
        meshes: &'a [R],
    },
    Pack {
        from: &'a R,
        to: &'a R,
    },
    Dispatch {
        kernel: &'a R,
        inputs: &'a [(Slot, Input<'a, R>)],
        from: [u32; 3],
        groups: [u32; 3],
    },
    DispatchIndirect {
        kernel: &'a R,
        inputs: &'a [(Slot, Input<'a, R>)],
        arguments: &'a R,
        offset: u64,
    },
    Render {
        size: [u32; 2],
        colors: &'a [ColorAttachment<&'a R>],
        depth: Option<&'a DepthAttachment<&'a R>>,
        draws: &'a [Draw<'a, R>],
    },
    Fill {
        to: &'a R,
        value: u32,
    },
    Clear {
        to: &'a R,
        color: [f32; 4],
    },
    Mark {
        to: &'a R,
        offset: u64,
        value: u64,
    },
    Copy {
        from: &'a R,
        to: &'a R,
        region: CopyRegion,
    },
    Wait {
        on: &'a R,
        from: Use,
        to: Use,
    },
    Stamp,
}
