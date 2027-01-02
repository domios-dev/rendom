use super::{
    Abilities, Allocation, Backend, Command, ConstantBytes, CopyRegion, GraphBackend, Input,
    MeshBuild, Presentation, Screen, Slot, Thing, Use,
};
use crate::accel::Kind;
use crate::{
    Accel, Answers, Binding, Buffer, BufferRequest, Bytes, ColorAttachment, Commands,
    DepthAttachment, Device, Error, GraphicsPipeline, Image, ImageUsage, InstanceShapes, Kernel,
    LentImage, Mesh, Overlay, Result, ShapeRef, ShapeTable, Speed, Submission, Swapchain, Ticket,
};
use ash::vk;
use raw_window_handle::HasWindowHandle;
use rendom_shader::{Layout, ParamKind, Target};
use std::ops::Range;
use std::sync::{Arc, Weak};
use std::time::Duration;

/// An opaque resource held by the commands that use it until their ticket completes.
#[derive(Clone)]
pub struct Raw(pub(super) Resource);

impl From<&Buffer> for Raw {
    fn from(buffer: &Buffer) -> Self {
        Self(match buffer.0.instances {
            Some(count) => Resource::Instances(buffer.clone(), count),
            None => Resource::Buffer(buffer.clone()),
        })
    }
}

impl From<&Image> for Raw {
    fn from(image: &Image) -> Self {
        Self(Resource::Image(image.clone()))
    }
}

impl From<&Accel> for Raw {
    fn from(accel: &Accel) -> Self {
        Self(Resource::Accel(accel.clone()))
    }
}

impl From<&Kernel> for Raw {
    fn from(kernel: &Kernel) -> Self {
        Self(Resource::Kernel(kernel.clone()))
    }
}

impl From<&GraphicsPipeline> for Raw {
    fn from(pipeline: &GraphicsPipeline) -> Self {
        Self(Resource::Pipeline(pipeline.clone()))
    }
}

#[derive(Clone)]
pub(super) enum Resource {
    Buffer(Buffer),
    Instances(Buffer, u32),
    ShapeTable(Arc<InstanceShapes>),
    Image(Image),
    Accel(Accel),
    Kernel(Kernel),
    Pipeline(GraphicsPipeline),
}

impl Raw {
    /// Child shapes read by a shader when this is an instance scene.
    pub fn trace_inputs(&self) -> impl Iterator<Item = Raw> + use<> {
        let scene = match &self.0 {
            Resource::Accel(accel) if matches!(accel.0.kind, Kind::Instances { .. }) =>
                Some(accel.clone()),
            _ => None,
        };
        let mut next = 0;
        std::iter::from_fn(move || {
            let Kind::Instances { shapes, .. } = &scene.as_ref()?.0.kind else { return None };
            let child = shapes.get(next)?;
            next += 1;
            Some(Raw::from(child))
        })
    }

    /// Resources read by a build in addition to its explicit instance input.
    pub fn build_inputs(&self) -> impl Iterator<Item = Raw> + '_ {
        let (mesh, shapes) = match &self.0 {
            Resource::Accel(accel) => match &accel.0.kind {
                Kind::Mesh(mesh) | Kind::DynamicMesh(mesh) | Kind::Packing(mesh) =>
                    (Some(mesh), &[][..]),
                Kind::Instances { shapes, .. } => (None, shapes.as_slice()),
                Kind::Packed => (None, &[][..]),
            },
            _ => (None, &[][..]),
        };
        mesh.into_iter()
            .flat_map(|mesh| [Raw::from(&mesh.corners), Raw::from(&mesh.indices)])
            .chain(shapes.iter().map(Raw::from))
    }

    /// Resolve a named input while building a pass declaration.
    pub fn slot(&self, name: &str) -> Result<Slot> {
        let (program, layout) = match &self.0 {
            Resource::Kernel(kernel) => (kernel.name(), kernel.layout()),
            Resource::Pipeline(pipeline) => (pipeline.name(), pipeline.layout()),
            _ => return Err(Raw::wrong("a compute kernel or graphics pipeline")),
        };
        layout.params.iter().position(|p| p.name == name)
            .map(Slot::from_index)
            .ok_or_else(|| {
                Error::new(
                    "gpu.binding",
                    format!("{program} has no input '{name}'"),
                    "Use a name in the program's layout.",
                )
            })
    }

    fn wrong(wanted: &str) -> Error {
        Error::new(
            "gpu.resource_kind",
            format!("This command needs {wanted}"),
            "Give the command the matching resource.",
        )
    }

    fn buffer(&self) -> Result<&Buffer> {
        match &self.0 {
            Resource::Buffer(buffer) | Resource::Instances(buffer, _) => Ok(buffer),
            _ => Err(Self::wrong("a buffer")),
        }
    }

    fn image(&self) -> Result<&Image> {
        if let Resource::Image(image) = &self.0 {
            Ok(image)
        } else {
            Err(Self::wrong("an image"))
        }
    }

    fn accel(&self) -> Result<&Accel> {
        if let Resource::Accel(accel) = &self.0 {
            Ok(accel)
        } else {
            Err(Self::wrong("a ray structure"))
        }
    }

    fn kernel(&self) -> Result<&Kernel> {
        if let Resource::Kernel(kernel) = &self.0 {
            Ok(kernel)
        } else {
            Err(Self::wrong("a compute kernel"))
        }
    }
}

fn bind(
    bindings: &mut Vec<Option<Binding>>,
    inputs: &[(Slot, Input<'_, Raw>)],
    layout: &Layout,
) -> Result<Range<usize>> {
    let start = bindings.len();
    let end = start + layout.params.len();
    bindings.resize_with(end, || None);
    for (slot, input) in inputs {
        let destination = bindings[start..end]
            .get_mut(slot.index())
            .filter(|entry| entry.is_none())
            .ok_or_else(|| {
                Error::new(
                    "gpu.binding",
                    format!("Slot {} is invalid or repeated", slot.index()),
                    "Resolve slots from the program being recorded and assign each once.",
                )
            })?;
        *destination = Some(match input {
            Input::Resource(raw) | Input::Update(raw) => match &raw.0 {
                Resource::Buffer(buffer) => Binding::Buffer(buffer.clone()),
                Resource::Instances(buffer, _) => Binding::Buffer(buffer.clone()),
                Resource::ShapeTable(table)
                    if matches!(
                        layout.params[slot.index()].kind,
                        ParamKind::Buffer {
                            writable: false,
                            ..
                        }
                    ) =>
                {
                    Binding::Buffer(table.buffer().clone())
                }
                Resource::Image(image) => {
                    use ParamKind::{Image, Texture};
                    match layout.params[slot.index()].kind {
                        Image => image.require_usage(ImageUsage::STORAGE)?,
                        Texture => image.require_usage(ImageUsage::SAMPLED)?,
                        _ => {}
                    }
                    Binding::Image(image.clone())
                }
                Resource::Accel(accel) => Binding::Accel(accel.clone()),
                _ => return Err(Raw::wrong("a shader input")),
            },
            Input::Constants(ConstantBytes::Borrowed(bytes)) => {
                Binding::Constants(Arc::from(*bytes))
            }
            Input::Constants(ConstantBytes::Shared(bytes)) => Binding::Constants(Arc::clone(bytes)),
            Input::Sampler(filter) => Binding::Sampler(*filter),
        });
    }
    Ok(start..end)
}

fn with_bindings(
    encoder: &mut Commands,
    encode: impl FnOnce(&mut Commands, &mut Vec<Option<Binding>>) -> Result<()>,
) -> Result<()> {
    let mut bindings = std::mem::take(&mut encoder.bindings);
    let result = encode(encoder, &mut bindings);
    bindings.clear();
    encoder.bindings = bindings;
    result
}

pub(crate) enum Dispatch<'a> {
    Direct { from: [u32; 3], groups: [u32; 3] },
    Indirect { buffer: &'a Buffer, offset: u64 },
}

pub(crate) fn dispatch_named(
    encoder: &mut Commands,
    kernel: &Kernel,
    bindings: &[(&str, Binding)],
    dispatch: Dispatch<'_>,
) -> Result<()> {
    let layout = kernel.layout();
    if let Some((name, _)) = bindings
        .iter()
        .find(|(name, _)| layout.param(name).is_none())
    {
        let names: Vec<_> = layout
            .params
            .iter()
            .map(|param| param.name.as_str())
            .collect();
        return Err(Error::new(
            "gpu.binding",
            format!("{} has no input '{name}'", kernel.name()),
            format!("Its inputs are: {}.", names.join(", ")),
        ));
    }
    let resources: Vec<_> = layout
        .params
        .iter()
        .enumerate()
        .filter_map(|(index, param)| {
            let (_, binding) = bindings.iter().find(|(name, _)| *name == param.name)?;
            let raw = match binding {
                Binding::Buffer(buffer) => Some(Raw::from(buffer)),
                Binding::Image(image) => Some(Raw::from(image)),
                Binding::Accel(accel) => Some(Raw::from(accel)),
                Binding::Constants(_) | Binding::Sampler(_) => None,
            };
            Some((Slot::from_index(index), raw, binding))
        })
        .collect();
    let inputs: Vec<_> = resources
        .iter()
        .map(|(slot, raw, binding)| {
            let input = match binding {
                Binding::Constants(bytes) => Input::Constants(ConstantBytes::Shared(bytes)),
                Binding::Sampler(filter) => Input::Sampler(*filter),
                _ => Input::Resource(raw.as_ref().unwrap()),
            };
            (*slot, input)
        })
        .collect();
    let kernel = &Raw::from(kernel);
    match dispatch {
        Dispatch::Direct { from, groups } => encoder.record(Command::Dispatch {
            kernel,
            inputs: &inputs,
            from,
            groups,
        }),
        Dispatch::Indirect { buffer, offset } => encoder.record(Command::DispatchIndirect {
            kernel,
            inputs: &inputs,
            arguments: &Raw::from(buffer),
            offset,
        }),
    }
}

impl Backend for Device {
    type Raw = Raw;
    type Encoder = Commands;
    type Submitted = Arc<Submission>;
    type Readback = Bytes;
    type Screen = Swapchain;

    fn target(&self) -> Target {
        Device::target(self)
    }

    fn abilities(&self) -> Abilities {
        self.0.core.abilities
    }

    fn make(&self, thing: Thing<'_, Raw>) -> Result<Raw> {
        Ok(Raw(match thing {
            Thing::Buffer { name, size, memory } => {
                Resource::Buffer(self.buffer(name, size, memory)?)
            }
            Thing::Instances { name, count } => {
                Resource::Instances(self.instance_buffer(name, count)?, count)
            }
            Thing::Image { name, desc } => Resource::Image(self.image(name, desc)?),
            Thing::Mesh {
                name,
                corners,
                corner_count,
                indices,
                triangles,
                masked_triangles,
                build,
            } => {
                let mesh = Mesh {
                    corners: corners.buffer()?.clone(),
                    corner_count,
                    indices: indices.buffer()?.clone(),
                    triangles,
                    asked: masked_triangles,
                };
                Resource::Accel(match build {
                    MeshBuild::Static => self.mesh_accel(name, mesh)?,
                    MeshBuild::Refittable => self.dynamic_mesh_accel(name, mesh)?,
                    MeshBuild::Compactable => self.compactable_mesh(name, mesh)?,
                })
            }
            Thing::PackedMesh { name, bytes } => Resource::Accel(self.packed_mesh(name, bytes)?),
            Thing::Scene {
                name,
                count,
                shapes,
            } => {
                let Resource::ShapeTable(shapes) = &shapes.0 else {
                    return Err(Raw::wrong("an ordered shape table"));
                };
                Resource::Accel(self.scene_accel(name, count, shapes)?)
            }
            Thing::Kernel(shader) => Resource::Kernel(self.kernel(shader)?),
            Thing::Pipeline(desc) => Resource::Pipeline(self.graphics_pipeline(desc)?),
        }))
    }

    fn slot(&self, program: &Raw, name: &str) -> Result<Slot> {
        program.slot(name)
    }

    fn shapes(&self, shapes: &[Raw]) -> Result<(Raw, Vec<ShapeRef>)> {
        let table = ShapeTable::from_shapes(
            shapes
                .iter()
                .map(|raw| raw.accel().cloned())
                .collect::<Result<_>>()?,
        );
        let references = (0..shapes.len()).map(|i| table.reference(i)).collect();
        Ok((
            Raw(Resource::ShapeTable(Arc::new(self.upload_shapes(table)?))),
            references,
        ))
    }

    fn free(&self, raw: Raw) {
        drop(raw);
    }

    fn begin(&self) -> Result<Commands> {
        self.commands()
    }

    fn record(&self, encoder: &mut Commands, command: Command<'_, Raw>) -> Result<()> {
        match command {
            Command::Upload { to, offset, bytes } => {
                encoder.encode_upload(to.buffer()?, offset, bytes)
            }
            Command::Build { to, instances } => {
                let instances = instances
                    .map(|(raw, count)| match &raw.0 {
                        Resource::Instances(buffer, capacity) if count <= *capacity => {
                            Ok((buffer, count))
                        }
                        Resource::Instances(_, _) => Err(Error::new(
                            "gpu.accel_build",
                            "The instance count exceeds the buffer's capacity",
                            "Allocate space for every instance.",
                        )),
                        _ => Err(Raw::wrong("an instance buffer")),
                    })
                    .transpose()?;
                encoder.encode_build(to.accel()?, instances)
            }
            Command::Refit { mesh } => {
                let mesh = mesh.accel()?;
                if !matches!(mesh.0.kind, Kind::DynamicMesh(_)) {
                    return Err(Raw::wrong("a refittable mesh"));
                }
                encoder.encode_refit(mesh)
            }
            Command::AskPackedSizes { meshes } => {
                let meshes = meshes
                    .iter()
                    .map(|mesh| mesh.accel().cloned())
                    .collect::<Result<Vec<_>>>()?;
                if meshes
                    .iter()
                    .any(|mesh| !matches!(mesh.0.kind, Kind::Packing(_)))
                {
                    return Err(Raw::wrong("a compactable mesh"));
                }
                encoder.packed_sizes(&meshes)
            }
            Command::Pack { from, to } => {
                let (from, to) = (from.accel()?, to.accel()?);
                if !matches!(from.0.kind, Kind::Packing(_)) || !matches!(to.0.kind, Kind::Packed) {
                    return Err(Raw::wrong("a compactable source and packed destination"));
                }
                encoder.pack(from, to);
                Ok(())
            }
            Command::Dispatch {
                kernel,
                inputs,
                from,
                groups,
            } => with_bindings(encoder, |encoder, scratch| {
                let kernel = kernel.kernel()?;
                let bindings = bind(scratch, inputs, kernel.layout())?;
                encoder.encode_dispatch_with(kernel, &scratch[bindings], from, groups)
            }),
            Command::DispatchIndirect {
                kernel,
                inputs,
                arguments,
                offset,
            } => with_bindings(encoder, |encoder, scratch| {
                let kernel = kernel.kernel()?;
                let bindings = bind(scratch, inputs, kernel.layout())?;
                encoder.encode_dispatch_indirect_with(
                    kernel,
                    &scratch[bindings],
                    arguments.buffer()?,
                    offset,
                )
            }),
            Command::Render {
                size,
                colors,
                depth,
                draws,
            } => with_bindings(encoder, |encoder, scratch| {
                let colors = colors
                    .iter()
                    .map(|color| {
                        let image = color.image.image()?;
                        image.require_usage(ImageUsage::ATTACHMENT)?;
                        if image.desc().format.is_depth() {
                            return Err(Raw::wrong("a color attachment"));
                        }
                        Ok(ColorAttachment {
                            image: image.clone(),
                            clear: color.clear,
                            store: color.store,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                let depth = depth
                    .map(|depth| {
                        let image = depth.image.image()?;
                        image.require_usage(ImageUsage::ATTACHMENT)?;
                        if !image.desc().format.is_depth() {
                            return Err(Raw::wrong("a depth attachment"));
                        }
                        Ok(DepthAttachment {
                            image: image.clone(),
                            clear: depth.clear,
                            store: depth.store,
                        })
                    })
                    .transpose()?;
                let draws = draws
                    .iter()
                    .map(|draw| {
                        let Resource::Pipeline(pipeline) = &draw.pipeline.0 else {
                            return Err(Raw::wrong("a graphics pipeline"));
                        };
                        let bindings = bind(scratch, draw.inputs, pipeline.layout())?;
                        let geometry = draw.geometry.try_map(|raw| raw.buffer().cloned())?;
                        Ok((pipeline, bindings, geometry))
                    })
                    .collect::<Result<Vec<_>>>()?;
                encoder.render_with(
                    size[0],
                    size[1],
                    &colors,
                    depth.as_ref(),
                    draws.iter().map(|(pipeline, bindings, geometry)| {
                        (*pipeline, &scratch[bindings.clone()], geometry)
                    }),
                )
            }),
            Command::Fill { to, value } => encoder.encode_fill(to.buffer()?, value),
            Command::Clear { to, color } => {
                let image = to.image()?;
                image.require_usage(ImageUsage::COPY_TO)?;
                if !image.desc().can_clear_color() {
                    return Err(Raw::wrong("a single-sampled color image"));
                }
                encoder.encode_clear(image, color);
                Ok(())
            }
            Command::Mark { to, offset, value } => encoder.encode_mark(to.buffer()?, offset, value),
            Command::Copy { from, to, region } => match region {
                CopyRegion::Whole => {
                    if let Resource::Image(image) = &from.0 {
                        image.require_usage(ImageUsage::COPY_FROM)?;
                    }
                    if let Resource::Image(image) = &to.0 {
                        image.require_usage(ImageUsage::COPY_TO)?;
                    }
                    match (&from.0, &to.0) {
                        (Resource::Image(from), Resource::Image(to)) => {
                            encoder.encode_blit_image(from, to)
                        }
                        (Resource::Image(from), _) => {
                            encoder.encode_copy_image_to_buffer(from, to.buffer()?)
                        }
                        (_, Resource::Image(to)) => {
                            encoder.encode_copy_buffer_to_image(from.buffer()?, to)
                        }
                        _ => encoder.encode_copy_buffer(from.buffer()?, to.buffer()?),
                    }
                }
                CopyRegion::Bytes {
                    source,
                    destination,
                    size,
                } => encoder.encode_copy_buffer_range(
                    from.buffer()?,
                    source,
                    to.buffer()?,
                    destination,
                    size,
                ),
            },
            Command::Wait { on, from, to } => {
                if matches!(on.0, Resource::Kernel(_) | Resource::Pipeline(_)) {
                    return Err(Raw::wrong("a resource that can be read or written"));
                }
                if encoder.graph_dependencies {
                    // Every graph use also goes through the native access tracker.
                    // Its narrower stage masks and image layouts implement this dependency.
                    return Ok(());
                }
                let (src_stage, src_access) = from.vk();
                let (dst_stage, dst_access) = to.vk();
                encoder.add_wait((src_stage, src_access, dst_stage, dst_access));
                Ok(())
            }
            Command::Stamp => encoder.encode_stamp().map(|_| ()),
        }
    }

    fn submit(&self, encoder: Commands) -> Result<Arc<Submission>> {
        Device::submit(self, encoder)
    }
    fn ticket(&self, submitted: &Arc<Submission>) -> Ticket {
        submitted.ticket()
    }
    fn done(&self) -> Result<Ticket> {
        Device::done(self)
    }
    fn wait(&self, ticket: Ticket, most: Duration) -> Result<()> {
        self.wait_ticket(ticket, most)
    }
    fn answers<'a>(&self, submitted: &'a Arc<Submission>) -> Result<Option<&'a Answers>> {
        Device::answers(self, submitted)
    }
    fn read(&self, buffer: &Raw) -> Result<Bytes> {
        // The submission may have finished even if its receipt was dropped.
        self.collect();
        buffer.buffer()?.read()
    }
    fn screen(&self, window: &dyn HasWindowHandle, size: (u32, u32)) -> Result<Swapchain> {
        self.swapchain(window, size.0, size.1, false)
    }
}

pub struct AllocationLife(Life);

enum Life {
    Buffer(Weak<crate::memory::BufferInner>),
    Image(Weak<crate::memory::ImageInner>),
    Acceleration(Weak<crate::accel::AccelInner>),
    Other,
}

impl GraphBackend for Device {
    type AllocationLife = AllocationLife;

    fn begin_graph(&self) -> Result<Commands> {
        let mut commands = self.begin()?;
        commands.graph_dependencies = true;
        Ok(commands)
    }

    fn speed(&self) -> Speed { Device::speed(self) }

    fn has_validation(&self) -> bool { Device::has_validation(self) }

    fn check(&self) -> Result<()> { Device::check(self) }

    fn tick_ms(&self) -> f64 { Device::tick_ms(self) }

    fn has_stamps(&self, encoder: &Commands, count: u32) -> bool {
        encoder.has_stamps(count)
    }

    fn wait_answers<'a>(&self, submitted: &'a Arc<Submission>, what: &str) -> Result<&'a Answers> {
        Device::wait_answers(self, submitted, what)
    }

    fn name<'a>(&self, resource: &'a Raw) -> &'a str {
        match &resource.0 {
            Resource::Buffer(b) | Resource::Instances(b, _) => b.name(),
            Resource::ShapeTable(table) => table.buffer().name(),
            Resource::Image(i) => i.name(),
            Resource::Accel(a) => a.name(),
            Resource::Kernel(k) => k.name(),
            Resource::Pipeline(p) => p.name(),
        }
    }

    fn allocation(&self, resource: &Raw) -> Allocation {
        match &resource.0 {
            Resource::Buffer(b) | Resource::Instances(b, _) => Allocation::Buffer(b.size()),
            Resource::Image(i) => Allocation::Image(i.desc()),
            Resource::Accel(_) => Allocation::Acceleration,
            _ => Allocation::Other,
        }
    }

    fn filled(&self, resource: &Raw) -> bool {
        match &resource.0 {
            Resource::Buffer(b) | Resource::Instances(b, _) => b.is_filled(),
            Resource::Image(i) => i.is_filled(),
            Resource::Accel(a) => a.is_filled(),
            _ => false,
        }
    }

    fn forget_content(&self, resource: &Raw) {
        match &resource.0 {
            Resource::Buffer(b) | Resource::Instances(b, _) => b.forget(),
            Resource::Image(i) => i.forget(),
            _ => {}
        }
    }

    fn is_shared(&self, resource: &Raw) -> bool {
        resource.buffer().is_ok_and(Buffer::is_shared)
    }

    fn reuse_buffer(&self, resource: &Raw, request: BufferRequest) -> bool {
        resource.buffer().is_ok_and(|buffer| self.can_reuse_buffer(buffer, request))
    }

    fn identity(resource: &Raw) -> usize {
        match &resource.0 {
            Resource::Buffer(b) | Resource::Instances(b, _) => Arc::as_ptr(&b.0) as usize,
            Resource::ShapeTable(table) => Arc::as_ptr(&table.buffer().0) as usize,
            Resource::Image(i) => Arc::as_ptr(&i.0) as usize,
            Resource::Accel(a) => Arc::as_ptr(&a.0) as usize,
            Resource::Kernel(k) => Arc::as_ptr(&k.0) as usize,
            Resource::Pipeline(p) => Arc::as_ptr(&p.0) as usize,
        }
    }

    fn allocation_life(&self, resource: &Raw) -> AllocationLife {
        AllocationLife(match &resource.0 {
            Resource::Buffer(b) | Resource::Instances(b, _) => Life::Buffer(Arc::downgrade(&b.0)),
            Resource::ShapeTable(table) => Life::Buffer(Arc::downgrade(&table.buffer().0)),
            Resource::Image(i) => Life::Image(Arc::downgrade(&i.0)),
            Resource::Accel(a) => Life::Acceleration(Arc::downgrade(&a.0)),
            _ => Life::Other,
        })
    }

    fn allocation_alive(&self, life: &AllocationLife) -> bool {
        match &life.0 {
            Life::Buffer(b) => b.strong_count() != 0,
            Life::Image(i) => i.strong_count() != 0,
            Life::Acceleration(a) => a.strong_count() != 0,
            Life::Other => false,
        }
    }
}

impl Use {
    fn vk(self) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        match self {
            Self::Upload => (S::ALL_TRANSFER | S::HOST, A::TRANSFER_WRITE | A::HOST_WRITE),
            Self::BuildInput => (
                S::ACCELERATION_STRUCTURE_BUILD_KHR,
                A::SHADER_READ | A::ACCELERATION_STRUCTURE_READ_KHR,
            ),
            Self::BuildOutput => (
                S::ACCELERATION_STRUCTURE_BUILD_KHR,
                A::ACCELERATION_STRUCTURE_WRITE_KHR,
            ),
            Self::BuildUpdate => (
                S::ACCELERATION_STRUCTURE_BUILD_KHR,
                A::ACCELERATION_STRUCTURE_READ_KHR | A::ACCELERATION_STRUCTURE_WRITE_KHR,
            ),
            Self::ShaderRead => (
                S::COMPUTE_SHADER | S::ALL_GRAPHICS,
                A::SHADER_READ | A::ACCELERATION_STRUCTURE_READ_KHR,
            ),
            Self::ShaderWrite => (S::COMPUTE_SHADER | S::ALL_GRAPHICS, A::SHADER_WRITE),
            Self::ShaderUpdate => (
                S::COMPUTE_SHADER | S::ALL_GRAPHICS,
                A::SHADER_READ | A::SHADER_WRITE,
            ),
            Self::Color => (S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_WRITE),
            Self::ColorLoad => (
                S::COLOR_ATTACHMENT_OUTPUT,
                A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
            ),
            Self::Depth | Self::DepthLoad => (
                S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
                A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
            ),
            Self::Index => (S::INDEX_INPUT, A::INDEX_READ),
            Self::Indirect => (S::DRAW_INDIRECT, A::INDIRECT_COMMAND_READ),
            Self::CopyFrom => (S::ALL_TRANSFER, A::TRANSFER_READ),
            Self::CopyTo => (S::ALL_TRANSFER, A::TRANSFER_WRITE),
        }
    }
}

impl Screen for Swapchain {
    type Raw = Raw;
    type Loan = LentImage;

    fn lend(&mut self, size: (u32, u32)) -> Result<Option<LentImage>> {
        Swapchain::lend(self, size)
    }
    fn show_view(
        &mut self,
        loan: LentImage,
        picture: Presentation<'_, Raw>,
        after: Ticket,
    ) -> Result<bool> {
        let overlays = picture
            .overlays
            .iter()
            .map(|overlay| {
                Ok(Overlay {
                    image: overlay.image.image()?,
                    at: overlay.at,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        self.encode_show(
            loan,
            picture.source.image()?,
            &overlays,
            picture.viewport,
            picture.bottom_space,
            picture.background,
            Some(after),
            None::<(bool, fn() -> Option<(std::time::Instant, ())>)>,
        )
        .map(|outcome| matches!(outcome, crate::PresentOutcome::Submitted(_)))
    }
    fn resize(&mut self, size: (u32, u32)) -> Result<bool> {
        Swapchain::resize(self, size.0, size.1)
    }
}
