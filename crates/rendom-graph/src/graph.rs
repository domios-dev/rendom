use rendom_gpu::{
    Accel, Buffer, ClearColor, Device, DrawGeometry, Error, Filter, GraphicsPipeline, Image, ImageDesc, Kernel,
    Result,
};
use rendom_gpu::backend::{Backend, CopyRegion, GraphBackend, Slot, Use as GpuUse};
use rendom_shader::ParamKind;
use std::panic::Location;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

/// A buffer inside one [`Graph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferId(pub(crate) Id);
/// An image inside one [`Graph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageId(pub(crate) Id);
/// A ray structure inside one [`Graph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AccelId(pub(crate) Id);

/// Anything a pass can read or write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Id {
    pub(crate) graph: u32,
    pub(crate) index: u32,
}
impl From<BufferId> for Id {
    fn from(i: BufferId) -> Id {
        i.0
    }
}
impl From<ImageId> for Id {
    fn from(i: ImageId) -> Id {
        i.0
    }
}
impl From<AccelId> for Id {
    fn from(i: AccelId) -> Id {
        i.0
    }
}

/// Something that comes back to main memory when the frame is finished.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Readback {
    pub(crate) graph: u32,
    pub(crate) index: u32,
}

pub(crate) type NativeResource = <Device as Backend>::Raw;

#[cfg_attr(feature = "graph-proof", derive(Clone))]
pub(crate) enum Resource<R> {
    TempBuffer { name: String, size: BufferSize },
    TempImage { name: String, desc: ImageDesc },
    Imported(R),
}

#[derive(Clone, Copy)]
pub(crate) enum BufferSize {
    Bytes(u64),
    Instances(u32),
}

impl<R: Clone> Resource<R> {
    pub fn name<'a>(&'a self, gpu: &'a impl GraphBackend<Raw = R>) -> &'a str {
        match self {
            Resource::TempBuffer { name, .. } | Resource::TempImage { name, .. } => name,
            Resource::Imported(handle) => gpu.name(handle),
        }
    }
    pub fn is_temporary(&self) -> bool {
        matches!(
            self,
            Resource::TempBuffer { .. } | Resource::TempImage { .. }
        )
    }
    fn is_filled(&self, gpu: &impl GraphBackend<Raw = R>) -> bool {
        match self {
            Resource::TempBuffer { .. } | Resource::TempImage { .. } => false,
            Resource::Imported(handle) => gpu.filled(handle),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Use {
    Read,
    Write,
    Update,
}

pub(crate) type Access = (Id, Use, GpuUse);

#[cfg_attr(feature = "graph-proof", derive(Clone))]
pub(crate) enum Input {
    Resource(Id),
    Update(Id),
    Constants(Arc<[u8]>),
    Sampler(Filter),
}

#[cfg_attr(feature = "graph-proof", derive(Clone))]
pub(crate) struct RenderColor {
    pub image: Id,
    pub clear: Option<ClearColor>,
    pub store: bool,
}

#[cfg_attr(feature = "graph-proof", derive(Clone))]
pub(crate) struct RenderDepth {
    pub image: Id,
    pub clear: Option<f32>,
    pub store: bool,
}

pub(crate) type RenderGeometry = DrawGeometry<Id>;

#[cfg_attr(feature = "graph-proof", derive(Clone))]
pub(crate) struct RenderDraw<R> {
    pub pipeline: R,
    pub inputs: Vec<(Slot, Input)>,
    pub geometry: RenderGeometry,
}

#[cfg_attr(feature = "graph-proof", derive(Clone))]
pub(crate) enum Work<R> {
    Dispatch {
        kernel: R,
        key: String,
        inputs: Vec<(Slot, Input)>,
        groups: [u32; 3],
        whole: bool,
    },
    DispatchIndirect {
        kernel: R,
        inputs: Vec<(Slot, Input)>,
        indirect_buffer: Id,
        offset: u64,
    },
    Render {
        width: u32,
        height: u32,
        colors: Vec<RenderColor>,
        depth: Option<RenderDepth>,
        draws: Vec<RenderDraw<R>>,
    },
    Build {
        accel: Id,
        instances: Option<(Id, u32)>,
    },
    Refit {
        accel: Id,
    },
    Fill {
        buffer: Id,
        value: u32,
    },
    Clear {
        image: Id,
        colour: [f32; 4],
    },
    Upload {
        buffer: Id,
        bytes: Arc<[u8]>,
    },
    Copy {
        from: Id,
        to: Id,
        region: CopyRegion,
    },
    ReadBack {
        from: Id,
        index: u32,
    },
}

#[cfg_attr(feature = "graph-proof", derive(Clone))]
pub(crate) struct Pass<R> {
    pub name: String,
    pub work: Work<R>,
    pub uses: Vec<Access>,
    pub place: &'static Location<'static>,
}

/// The work of one frame: passes in the order they are to be done, each with what it reads and writes.
///
/// Mistakes in the declaration are kept and reported by [`crate::Runner::start`], with the line of Rust that made them.
pub type Graph = GraphData<NativeResource>;

#[cfg_attr(feature = "graph-proof", derive(Clone))]
pub struct GraphData<R> {
    pub(crate) name: String,
    pub(crate) id: u32,
    pub(crate) resources: Vec<Resource<R>>,
    pub(crate) passes: Vec<Pass<R>>,
    pub(crate) readbacks: u32,
    pub(crate) checkpoints: Vec<usize>,
    pub(crate) error: Option<Error>,
}

/// Fills in one compute pass. Finish it with [`PassBuilder::threads`].
#[must_use = "a pass without .threads(...) does nothing"]
pub struct PassBuilder<'g> {
    graph: &'g mut Graph,
    name: String,
    kernel: Kernel,
    inputs: Vec<(String, Input)>,
    uses: Vec<Access>,
    whole: bool,
    place: &'static Location<'static>,
}

/// Builds one Vulkan 1.3 dynamic rendering graphics pass. Finish it with [`RenderPassBuilder::finish`].
#[must_use = "a render pass without .finish() does nothing"]
pub struct RenderPassBuilder<'g> {
    graph: &'g mut Graph,
    name: String,
    width: u32,
    height: u32,
    colors: Vec<RenderColor>,
    depth: Option<RenderDepth>,
    draws: Vec<RenderDraw<NativeResource>>,
    uses: Vec<Access>,
    place: &'static Location<'static>,
}

/// One draw call being assembled for a [`RenderPassBuilder`].
pub struct DrawBuilder {
    pipeline: GraphicsPipeline,
    inputs: Vec<(String, Input)>,
    reads: Vec<Id>,
}

impl DrawBuilder {
    pub fn new(pipeline: &GraphicsPipeline) -> Self {
        Self {
            pipeline: pipeline.clone(),
            inputs: Vec::new(),
            reads: Vec::new(),
        }
    }

    pub fn read(mut self, param: &str, id: impl Into<Id>) -> Self {
        let id = id.into();
        self.inputs.push((param.into(), Input::Resource(id)));
        self.reads.push(id);
        self
    }

    pub fn constants<T: bytemuck::NoUninit>(mut self, param: &str, value: &T) -> Self {
        self.inputs.push((
            param.into(),
            Input::Constants(bytemuck::bytes_of(value).into()),
        ));
        self
    }

    pub fn sampler(mut self, param: &str, filter: Filter) -> Self {
        self.inputs
            .push((param.into(), Input::Sampler(filter)));
        self
    }
}

impl<'g> RenderPassBuilder<'g> {
    fn add_use(&mut self, id: Id, u: Use, stage: GpuUse) {
        if let Some(existing) = self.uses.iter_mut().find(|(o, _, access)| *o == id && *access == stage) {
            if u != Use::Read {
                existing.1 = u;
            }
        } else {
            self.uses.push((id, u, stage));
        }
    }

    pub fn color_clear(mut self, image: ImageId, clear: ClearColor) -> Self {
        self.colors.push(RenderColor {
            image: image.0,
            clear: Some(clear),
            store: true,
        });
        self.add_use(image.0, Use::Write, GpuUse::Color);
        self
    }

    pub fn color_load(mut self, image: ImageId) -> Self {
        self.colors.push(RenderColor {
            image: image.0,
            clear: None,
            store: true,
        });
        self.add_use(image.0, Use::Update, GpuUse::ColorLoad);
        self
    }

    pub fn depth_clear(mut self, image: ImageId, clear: f32) -> Self {
        self.depth = Some(RenderDepth {
            image: image.0,
            clear: Some(clear),
            store: true,
        });
        self.add_use(image.0, Use::Write, GpuUse::Depth);
        self
    }

    pub fn depth_load(mut self, image: ImageId) -> Self {
        self.depth = Some(RenderDepth {
            image: image.0,
            clear: None,
            store: true,
        });
        self.add_use(image.0, Use::Update, GpuUse::DepthLoad);
        self
    }

    /// Clears a transient depth attachment and discards it at the end of the render pass
    /// (`VK_ATTACHMENT_STORE_OP_DONT_CARE`), saving 4x MSAA depth-store bandwidth when unread.
    pub fn depth_clear_discard(mut self, image: ImageId, clear: f32) -> Self {
        self.depth = Some(RenderDepth {
            image: image.0,
            clear: Some(clear),
            store: false,
        });
        self.add_use(image.0, Use::Write, GpuUse::Depth);
        self
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_indexed(
        mut self,
        draw: DrawBuilder,
        index_buffer: BufferId,
        index_offset: u32,
        index_count: u32,
        vertex_offset: i32,
        instance_count: u32,
        first_instance: u32,
    ) -> Self {
        for id in draw.reads {
            self.add_use(id, Use::Read, GpuUse::ShaderRead);
        }
        self.add_use(index_buffer.0, Use::Read, GpuUse::Index);
        let pipeline = NativeResource::from(&draw.pipeline);
        let inputs = resolve_inputs(&pipeline, draw.inputs);
        self.draws.push(RenderDraw {
            pipeline,
            inputs,
            geometry: RenderGeometry::Indexed {
                index_buffer: index_buffer.0,
                index_offset,
                index_count,
                vertex_offset,
                instance_count,
                first_instance,
            },
        });
        self
    }

    pub fn draw_indexed_indirect(
        mut self,
        draw: DrawBuilder,
        index_buffer: BufferId,
        indirect_buffer: BufferId,
        offset: u64,
        draw_count: u32,
        stride: u32,
    ) -> Self {
        for id in draw.reads {
            self.add_use(id, Use::Read, GpuUse::ShaderRead);
        }
        self.add_use(index_buffer.0, Use::Read, GpuUse::Index);
        self.add_use(indirect_buffer.0, Use::Read, GpuUse::Indirect);
        let pipeline = NativeResource::from(&draw.pipeline);
        let inputs = resolve_inputs(&pipeline, draw.inputs);
        self.draws.push(RenderDraw {
            pipeline,
            inputs,
            geometry: RenderGeometry::IndexedIndirect {
                index_buffer: index_buffer.0,
                indirect_buffer: indirect_buffer.0,
                offset,
                draw_count,
                stride,
            },
        });
        self
    }

    pub fn draw_indirect(
        mut self,
        draw: DrawBuilder,
        indirect_buffer: BufferId,
        offset: u64,
        draw_count: u32,
        stride: u32,
    ) -> Self {
        for id in draw.reads {
            self.add_use(id, Use::Read, GpuUse::ShaderRead);
        }
        self.add_use(indirect_buffer.0, Use::Read, GpuUse::Indirect);
        let pipeline = NativeResource::from(&draw.pipeline);
        let inputs = resolve_inputs(&pipeline, draw.inputs);
        self.draws.push(RenderDraw {
            pipeline,
            inputs,
            geometry: RenderGeometry::Indirect {
                indirect_buffer: indirect_buffer.0,
                offset,
                draw_count,
                stride,
            },
        });
        self
    }

    pub fn draw_direct(
        mut self,
        draw: DrawBuilder,
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) -> Self {
        for id in draw.reads {
            self.add_use(id, Use::Read, GpuUse::ShaderRead);
        }
        let pipeline = NativeResource::from(&draw.pipeline);
        let inputs = resolve_inputs(&pipeline, draw.inputs);
        self.draws.push(RenderDraw {
            pipeline,
            inputs,
            geometry: RenderGeometry::Direct {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            },
        });
        self
    }

    pub fn finish(self) {
        self.graph.push(
            &self.name,
            Work::Render {
                width: self.width,
                height: self.height,
                colors: self.colors,
                depth: self.depth,
                draws: self.draws,
            },
            self.uses,
            self.place,
        );
    }
}

impl Graph {
    /// `name` appears in the report and in errors: "frame 120".
    pub fn new(name: impl Into<String>) -> Graph {
        static NEXT: AtomicU32 = AtomicU32::new(1);
        Graph {
            name: name.into(),
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            resources: vec![],
            passes: vec![],
            readbacks: 0,
            checkpoints: Vec::new(),
            error: None,
        }
    }

    /// A boundary where an incremental draw can observe completed work or stop.
    pub fn checkpoint(&mut self) {
        if let Some(last) = self.passes.len().checked_sub(1) {
            self.checkpoints.push(last);
        }
    }

    fn add(&mut self, r: Resource<NativeResource>) -> Id {
        self.resources.push(r);
        Id {
            graph: self.id,
            index: self.resources.len() as u32 - 1,
        }
    }

    /// The same lasting thing twice is one thing.
    fn known(&self, same: impl Fn(&Resource<NativeResource>) -> bool) -> Option<Id> {
        self.resources.iter().position(same).map(|i| Id {
            graph: self.id,
            index: i as u32,
        })
    }

    /// A buffer that lives only inside this frame. Its room is used again by others when nobody needs it any more.
    pub fn temp_buffer(&mut self, name: &str, size: u64) -> BufferId {
        BufferId(
            self.add(Resource::TempBuffer {
                name: name.into(),
                // too large for that is too large for the card, which says so when the frame starts
                size: BufferSize::Bytes(size
                    .max(16)
                    .checked_next_multiple_of(16)
                    .unwrap_or(u64::MAX)),
            }),
        )
    }
    /// A temporary buffer for the device's ray instance records.
    pub fn temp_instances(&mut self, name: &str, count: u32) -> BufferId {
        BufferId(self.add(Resource::TempBuffer {
            name: name.into(),
            size: BufferSize::Instances(count),
        }))
    }
    /// An image that lives only inside this frame.
    pub fn temp_image(&mut self, name: &str, desc: ImageDesc) -> ImageId {
        ImageId(self.add(Resource::TempImage {
            name: name.into(),
            desc,
        }))
    }
    /// A buffer that stays from frame to frame.
    pub fn buffer(&mut self, b: &Buffer) -> BufferId {
        BufferId(self.import(NativeResource::from(b)))
    }
    /// An image that stays from frame to frame, such as a sum over samples.
    pub fn image(&mut self, i: &Image) -> ImageId {
        ImageId(self.import(NativeResource::from(i)))
    }
    /// A ray structure, made with `Device::scene_accel` or `Device::mesh_accel`.
    pub fn accel(&mut self, a: &Accel) -> AccelId {
        AccelId(self.import(NativeResource::from(a)))
    }

    /// A Vulkan 1.3 dynamic rendering graphics pass.
    #[track_caller]
    pub fn render_pass<'g>(
        &'g mut self,
        name: &str,
        width: u32,
        height: u32,
    ) -> RenderPassBuilder<'g> {
        RenderPassBuilder {
            graph: self,
            name: name.into(),
            width,
            height,
            colors: vec![],
            depth: None,
            draws: vec![],
            uses: vec![],
            place: Location::caller(),
        }
    }

    fn import(&mut self, handle: NativeResource) -> Id {
        let key = Device::identity(&handle);
        self.known(|r| matches!(r, Resource::Imported(raw) if Device::identity(raw) == key))
            .unwrap_or_else(|| self.add(Resource::Imported(handle)))
    }

    /// A compute pass. The inputs are given by their names in the shader.
    #[track_caller]
    pub fn pass<'g>(&'g mut self, name: &str, kernel: &Kernel) -> PassBuilder<'g> {
        PassBuilder {
            graph: self,
            name: name.into(),
            kernel: kernel.clone(),
            inputs: vec![],
            uses: vec![],
            whole: false,
            place: Location::caller(),
        }
    }

    /// Builds the scene structure from `count` target instance records in a buffer.
    #[track_caller]
    pub fn build_scene(&mut self, name: &str, accel: AccelId, instances: BufferId, count: u32) {
        let mut uses = self.build_uses(accel, Use::Write);
        uses.push((instances.0, Use::Read, GpuUse::BuildInput));
        self.push(
            name,
            Work::Build {
                accel: accel.0,
                instances: Some((instances.0, count)),
            },
            uses,
            Location::caller(),
        );
    }
    /// Builds a mesh structure again, after its corners have changed.
    #[track_caller]
    pub fn build_mesh(&mut self, name: &str, accel: AccelId) {
        let uses = self.build_uses(accel, Use::Write);
        self.push(
            name,
            Work::Build {
                accel: accel.0,
                instances: None,
            },
            uses,
            Location::caller(),
        );
    }
    /// Refits a dynamic mesh structure in-place after its corners moved with unchanged topology.
    #[track_caller]
    pub fn refit_mesh(&mut self, name: &str, accel: AccelId) {
        let uses = self.build_uses(accel, Use::Update);
        self.push(
            name,
            Work::Refit { accel: accel.0 },
            uses,
            Location::caller(),
        );
    }
    fn build_uses(&mut self, accel: AccelId, access: Use) -> Vec<Access> {
        let stage = if access == Use::Update { GpuUse::BuildUpdate } else { GpuUse::BuildOutput };
        let mut uses = vec![(accel.0, access, stage)];
        if accel.0.graph == self.id {
            if let Resource::Imported(handle) = &self.resources[accel.0.index as usize] {
                let handle = handle.clone();
                for input in handle.build_inputs() {
                    let id = self.import(input);
                    if !uses.iter().any(|(existing, _, _)| *existing == id) {
                        uses.push((id, Use::Read, GpuUse::BuildInput));
                    }
                }
            }
        }
        uses
    }

    /// Fills a buffer with one 32 bit pattern.
    #[track_caller]
    pub fn fill(&mut self, buffer: BufferId, value: u32) {
        self.push(
            "fill",
            Work::Fill {
                buffer: buffer.0,
                value,
            },
            vec![(buffer.0, Use::Write, GpuUse::CopyTo)],
            Location::caller(),
        );
    }
    /// Fills an image with one colour.
    #[track_caller]
    pub fn clear(&mut self, image: ImageId, colour: [f32; 4]) {
        self.push(
            "clear",
            Work::Clear {
                image: image.0,
                colour,
            },
            vec![(image.0, Use::Write, GpuUse::CopyTo)],
            Location::caller(),
        );
    }
    /// Bytes from here to the start of a buffer, as part of the frame: tables that change every frame.
    #[track_caller]
    pub fn upload<T: bytemuck::NoUninit>(&mut self, buffer: BufferId, data: &[T]) {
        let _phase = crate::start_trace::scope(crate::start_trace::Phase::Upload);
        let bytes: Arc<[u8]> = bytemuck::cast_slice::<T, u8>(data).into();
        self.push(
            "upload",
            Work::Upload {
                buffer: buffer.0,
                bytes,
            },
            vec![(buffer.0, Use::Write, GpuUse::Upload)],
            Location::caller(),
        );
    }
    /// Copies buffer to buffer, image to buffer, or buffer to image.
    #[track_caller]
    pub fn copy(&mut self, from: impl Into<Id>, to: impl Into<Id>) {
        self.copy_region(from.into(), to.into(), CopyRegion::Whole, Location::caller());
    }

    /// Copies the first `bytes` from staging into the destination buffer.
    /// The copied prefix is the new payload. A zero-byte copy declares no work.
    #[track_caller]
    pub fn copy_buffer_prefix(&mut self, from: BufferId, to: BufferId, bytes: u64) {
        if bytes != 0 {
            self.copy_region(
                from.0,
                to.0,
                CopyRegion::Bytes { source: 0, destination: 0, size: bytes },
                Location::caller(),
            );
        }
    }

    fn copy_region(
        &mut self,
        from: Id,
        to: Id,
        region: CopyRegion,
        place: &'static Location<'static>,
    ) {
        self.push(
            "copy",
            Work::Copy { from, to, region },
            vec![(from, Use::Read, GpuUse::CopyFrom), (to, Use::Write, GpuUse::CopyTo)],
            place,
        );
    }

    /// Asks for a buffer or an image in main memory. The bytes are in the finished frame, and only there.
    #[track_caller]
    pub fn read_back(&mut self, from: impl Into<Id>) -> Readback {
        let (from, index) = (from.into(), self.readbacks);
        self.readbacks += 1;
        self.push(
            "read back",
            Work::ReadBack { from, index },
            vec![(from, Use::Read, GpuUse::CopyFrom)],
            Location::caller(),
        );
        Readback {
            graph: self.id,
            index,
        }
    }

    fn push(
        &mut self,
        name: &str,
        work: Work<NativeResource>,
        mut uses: Vec<Access>,
        place: &'static Location<'static>,
    ) {
        // A ray query can read any child of a bound scene. Include those
        // allocations for liveness and dependencies, even without a direct binding.
        for at in 0..uses.len() {
            let (id, _, stage) = uses[at];
            if stage != GpuUse::ShaderRead || id.graph != self.id {
                continue;
            }
            if let Resource::Imported(handle) = &self.resources[id.index as usize] {
                for child in handle.trace_inputs() {
                    let id = self.import(child);
                    let read = (id, Use::Read, GpuUse::ShaderRead);
                    if !uses.contains(&read) {
                        uses.push(read);
                    }
                }
            }
        }
        self.passes.push(Pass {
            name: name.into(),
            work,
            uses,
            place,
        });
    }

    fn fail(&mut self, e: Error, place: &Location<'_>) {
        self.error.get_or_insert(e.at(place));
    }

}

impl<R: Clone> GraphData<R> {
    /// Finds mistakes and passes nobody needs. Returns for each pass whether it is needed.
    pub(crate) fn check(&mut self, gpu: &impl GraphBackend<Raw = R>) -> Result<Vec<bool>> {
        if let Some(e) = self.error.take() {
            return Err(e);
        }
        for p in &self.passes {
            for (i, (id, u, _)) in p.uses.iter().enumerate() {
                if id.graph != self.id {
                    return Err(Error::new("graph.foreign_id", format!("Pass '{}' uses something that belongs to another graph", p.name), "Temporary things live in one graph. Declare it again, or make a lasting buffer or image with the device.").at(p.place));
                }
                let r = &self.resources[id.index as usize];
                if p.uses[..i]
                    .iter()
                    .any(|(o, w, _)| o == id && (*w != Use::Read || *u != Use::Read))
                {
                    return Err(Error::new("graph.alias", format!("Pass '{}' uses '{}' under two names and writes it", p.name, r.name(gpu)), "Bind it once with .update(...), or write into another image and swap them.").at(p.place));
                }
            }
        }
        // from the end: a pass counts if somebody after it needs its result, or if the result stays
        let mut needed = vec![false; self.resources.len()];
        let mut live = vec![false; self.passes.len()];
        for (i, p) in self.passes.iter().enumerate().rev() {
            let writes = |id: &Id| {
                needed[id.index as usize] || !self.resources[id.index as usize].is_temporary()
            };
            live[i] = matches!(p.work, Work::ReadBack { .. })
                || p.uses.iter().any(|(id, u, _)| *u != Use::Read && writes(id));
            if live[i] {
                for (id, u, _) in &p.uses {
                    needed[id.index as usize] = *u != Use::Write;
                }
            }
        }
        // from the start: nobody reads what was never written
        let mut filled: Vec<bool> = self.resources.iter().map(|r| r.is_filled(gpu)).collect();
        for (p, _) in self.passes.iter().zip(&live).filter(|(_, l)| **l) {
            for (id, u, _) in &p.uses {
                let i = id.index as usize;
                if *u != Use::Write && !filled[i] {
                    let r = &self.resources[i];
                    return Err(Error::new("graph.read_before_write", format!("Pass '{}' reads '{}', but nothing has been written there", p.name, r.name(gpu)), format!("Add a pass before it that writes '{}', or clear it first. The frame was not drawn.", r.name(gpu))).at(p.place));
                }
                filled[i] = true;
            }
        }
        if !live.contains(&true) {
            return Err(Error::new(
                "graph.empty",
                format!("'{}' has no pass with a lasting result", self.name),
                "Ask for a result with read_back, or write into a lasting buffer or image.",
            ));
        }
        Ok(live)
    }
}

impl<'g> PassBuilder<'g> {
    fn bind(mut self, param: &str, id: Id, u: Use) -> Self {
        let (input, stage) = match u {
            Use::Read => (Input::Resource(id), GpuUse::ShaderRead),
            Use::Write => (Input::Resource(id), GpuUse::ShaderWrite),
            Use::Update => (Input::Update(id), GpuUse::ShaderUpdate),
        };
        self.inputs.push((param.into(), input));
        self.uses.push((id, u, stage));
        self
    }

    /// The pass only reads it.
    pub fn read(self, param: &str, id: impl Into<Id>) -> Self {
        self.bind(param, id.into(), Use::Read)
    }
    /// The pass writes all of it and does not care what was there before.
    pub fn write(self, param: &str, id: impl Into<Id>) -> Self {
        self.bind(param, id.into(), Use::Write)
    }
    /// The pass changes it, or writes only parts: what was there before counts.
    pub fn update(self, param: &str, id: impl Into<Id>) -> Self {
        self.bind(param, id.into(), Use::Update)
    }
    /// A `ConstantBuffer<T>`, push constant or not. The Rust struct is `#[repr(C)]` with the same fields.
    pub fn constants<T: bytemuck::NoUninit>(mut self, param: &str, value: &T) -> Self {
        self.inputs.push((
            param.into(),
            Input::Constants(bytemuck::bytes_of(value).into()),
        ));
        self
    }
    /// A `SamplerState`.
    pub fn sampler(mut self, param: &str, f: Filter) -> Self {
        self.inputs
            .push((param.into(), Input::Sampler(f)));
        self
    }
    /// Never cut this pass into parts. Only for shaders whose threads talk across groups; such a pass must be short,
    /// or the desktop stutters.
    pub fn whole(mut self) -> Self {
        self.whole = true;
        self
    }

    fn validate_bindings(&mut self) {
        let mut wrong = |code, m: String, next: String| {
            self.graph
                .fail(Error::new(code, format!("Pass '{}': {m}", self.name), next), self.place)
        };
        let mut n = self.uses.iter();
        for (param, input) in &self.inputs {
            let used = if matches!(input, Input::Resource(_) | Input::Update(_)) {
                n.next().map(|u| u.1)
            } else {
                None
            };
            let Some(p) = self.kernel.layout().param(param) else {
                let names: Vec<_> = self
                    .kernel
                    .layout()
                    .params
                    .iter()
                    .map(|p| p.name.as_str())
                    .collect();
                wrong(
                    "graph.binding",
                    format!("{} has no input '{param}'", self.kernel.name()),
                    format!("Its inputs are: {}.", names.join(", ")),
                );
                continue;
            };
            let writable = matches!(
                p.kind,
                ParamKind::Buffer { writable: true, .. } | ParamKind::Image
            );
            match used {
                Some(Use::Read) if writable => wrong(
                    "graph.access",
                    format!("'{param}' is declared as read, but the shader may write it"),
                    format!(
                        "Make '{param}' a StructuredBuffer or Texture2D in the shader, or declare it with .update(...)."
                    ),
                ),
                Some(Use::Write | Use::Update) if !writable => wrong(
                    "graph.access",
                    format!("'{param}' is declared as written, but the shader can only read it"),
                    format!(
                        "Make '{param}' a RWStructuredBuffer or RWTexture2D in the shader, or declare it with .read(...)."
                    ),
                ),
                _ => {}
            }
        }
        for (param, input) in &self.inputs {
            let size = match self.kernel.layout().param(param).map(|p| p.kind) {
                Some(ParamKind::Push { size } | ParamKind::Constants { size }) => size as usize,
                _ => continue,
            };
            if let Input::Constants(b) = input
                && b.len() != size
            {
                wrong(
                    "graph.constants_size",
                    format!(
                        "{} wants {size} bytes for '{param}' and got {}",
                        self.kernel.name(),
                        b.len()
                    ),
                    "Give the Rust struct #[repr(C)] and the same fields in the same order as the Slang struct.".into(),
                );
            }
        }
        for p in &self.kernel.layout().params {
            if !self.inputs.iter().any(|(n, _)| *n == p.name) {
                wrong(
                    "graph.binding",
                    format!(
                        "{} wants '{}' ({:?}) and got nothing",
                        self.kernel.name(),
                        p.name,
                        p.kind
                    ),
                    format!(
                        "Add .read, .write, .update, .constants or .sampler for '{}'.",
                        p.name
                    ),
                );
            }
        }
    }

    /// How many threads to run, normally the size of the image; ends the declaration. Rounded up to whole groups, so
    /// the shader must check that it is inside.
    pub fn threads(mut self, threads: [u32; 3]) {
        if threads.contains(&0) {
            self.graph.fail(
                Error::new(
                    "graph.no_threads",
                    format!("Pass '{}': it would run {threads:?} threads, that is nothing", self.name),
                    "Leave the pass out when there is nothing to do.",
                ),
                self.place,
            );
        }
        self.validate_bindings();
        let PassBuilder {
            graph,
            name,
            kernel,
            inputs,
            uses,
            whole,
            place,
        } = self;
        let t = kernel.layout().threads;
        let program = NativeResource::from(&kernel);
        let inputs = resolve_inputs(&program, inputs);
        let key = format!("{name} {}", kernel.hash());
        let groups = [0, 1, 2].map(|i| threads[i].div_ceil(t[i]));
        graph.push(
            &name,
            Work::Dispatch {
                kernel: program,
                key,
                inputs,
                groups,
                whole,
            },
            uses,
            place,
        );
    }

    /// Dispatches the compute kernel using `[x, y, z]` group counts stored in `indirect_buffer` at byte `offset`.
    pub fn dispatch_indirect(mut self, indirect_buffer: BufferId, offset: u64) {
        self.validate_bindings();
        self.uses.push((indirect_buffer.0, Use::Read, GpuUse::Indirect));
        let PassBuilder {
            graph,
            name,
            kernel,
            inputs,
            uses,
            place,
            ..
        } = self;
        graph.push(
            &name,
            Work::DispatchIndirect {
                inputs: resolve_inputs(&NativeResource::from(&kernel), inputs),
                kernel: NativeResource::from(&kernel),
                indirect_buffer: indirect_buffer.0,
                offset,
            },
            uses,
            place,
        );
    }
}

fn resolve_inputs(program: &NativeResource, inputs: Vec<(String, Input)>) -> Vec<(Slot, Input)> {
    let mut resolved = Vec::with_capacity(inputs.len());
    for (name, value) in inputs {
        if let Ok(slot) = program.slot(&name) {
            if !resolved.iter().any(|(slot_, _)| *slot_ == slot) {
                resolved.push((slot, value));
            }
        }
    }
    resolved
}
