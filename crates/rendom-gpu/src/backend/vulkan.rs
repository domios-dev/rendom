use super::{Backend, Command, Input, Screen, Slot, Thing, Use};
use crate::commands::BindingValues;
use crate::{
    Accel, Answers, Binding, Buffer, Bytes, ClearColor, ColorAttachment, Commands, Device,
    DrawGeometry, Error, GraphicsPipeline, Image, InstanceShapes, Kernel, LentImage, Mesh, Result,
    ShapeRef, ShapeTable, Submission, Swapchain, Ticket,
};
use ash::vk;
use raw_window_handle::HasWindowHandle;
use rendom_shader::{Layout, ParamKind, Target};
use std::sync::Arc;
use std::time::Duration;

/// An opaque resource held by the commands that use it until their ticket completes.
pub struct Raw(Resource);

enum Resource {
    Buffer(Buffer),
    Instances(Buffer, u32),
    ShapeTable(InstanceShapes),
    Image(Image),
    Accel(Accel),
    Kernel(Kernel),
    Pipeline(GraphicsPipeline),
}

impl Raw {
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
}

fn bind(inputs: &[(Slot, Input<'_, Raw>)], layout: &Layout) -> Result<Vec<Option<Binding>>> {
    let mut bindings = vec![None; layout.params.len()];
    for (slot, input) in inputs {
        let destination = bindings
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
            Input::Resource(raw) => match &raw.0 {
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
                Resource::Image(image) => Binding::Image(image.clone()),
                Resource::Accel(accel) => Binding::Accel(accel.clone()),
                _ => return Err(Raw::wrong("a shader input")),
            },
            Input::Constants(bytes) => Binding::Constants(Arc::from(*bytes)),
            Input::Sampler(filter) => Binding::Sampler(*filter),
        });
    }
    Ok(bindings)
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
            } => Resource::Accel(self.mesh_accel(
                name,
                Mesh {
                    corners: corners.buffer()?.clone(),
                    corner_count,
                    indices: indices.buffer()?.clone(),
                    triangles,
                    asked: 0,
                },
            )?),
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
        let (program, layout) = match &program.0 {
            Resource::Kernel(kernel) => (kernel.name(), kernel.layout()),
            Resource::Pipeline(pipeline) => (pipeline.name(), pipeline.layout()),
            _ => return Err(Raw::wrong("a compute kernel or graphics pipeline")),
        };
        layout
            .params
            .iter()
            .position(|p| p.name == name)
            .map(Slot::from_index)
            .ok_or_else(|| {
                Error::new(
                    "gpu.binding",
                    format!("{program} has no input '{name}'"),
                    "Use a name in the program's layout.",
                )
            })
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
            Raw(Resource::ShapeTable(self.upload_shapes(table)?)),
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
            Command::Upload { to, offset, bytes } => encoder.upload(to.buffer()?, offset, bytes),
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
                encoder.build(to.accel()?, instances)
            }
            Command::Dispatch {
                kernel,
                inputs,
                groups,
            } => {
                let Resource::Kernel(kernel) = &kernel.0 else {
                    return Err(Raw::wrong("a compute kernel"));
                };
                let bindings = bind(inputs, kernel.layout())?;
                encoder.dispatch_with(kernel, BindingValues::Slots(&bindings), [0; 3], groups)
            }
            Command::Draw {
                pipeline,
                inputs,
                color,
                size,
                vertices,
            } => {
                let Resource::Pipeline(pipeline) = &pipeline.0 else {
                    return Err(Raw::wrong("a graphics pipeline"));
                };
                let bindings = bind(inputs, pipeline.layout())?;
                let geometry = DrawGeometry::Direct {
                    vertex_count: vertices,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                };
                let color = ColorAttachment {
                    image: color.image()?.clone(),
                    clear: Some(ClearColor::Float([0.0; 4])),
                    store: true,
                };
                encoder.render_with(
                    size[0],
                    size[1],
                    &[color],
                    None,
                    std::iter::once((pipeline, BindingValues::Slots(&bindings), &geometry)),
                )
            }
            Command::CopyToBuffer { from, to } => match &from.0 {
                Resource::Buffer(from) | Resource::Instances(from, _) => {
                    encoder.copy_buffer(from, to.buffer()?)
                }
                Resource::Image(from) => encoder.copy_image_to_buffer(from, to.buffer()?),
                _ => Err(Raw::wrong("a copy source")),
            },
            Command::Wait { on, from, to } => {
                if matches!(on.0, Resource::Kernel(_) | Resource::Pipeline(_)) {
                    return Err(Raw::wrong("a resource that can be read or written"));
                }
                let (src_stage, src_access) = from.vk();
                let (dst_stage, dst_access) = to.vk();
                let barriers = [vk::MemoryBarrier2::default()
                    .src_stage_mask(src_stage)
                    .src_access_mask(src_access)
                    .dst_stage_mask(dst_stage)
                    .dst_access_mask(dst_access)];
                encoder.flush();
                unsafe {
                    encoder.core.dev.cmd_pipeline_barrier2(
                        encoder.cb,
                        &vk::DependencyInfo::default().memory_barriers(&barriers),
                    );
                }
                Ok(())
            }
            Command::Stamp => encoder.stamp().map(|_| ()),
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
            Self::ShaderRead => (
                S::COMPUTE_SHADER | S::ALL_GRAPHICS,
                A::SHADER_READ | A::ACCELERATION_STRUCTURE_READ_KHR,
            ),
            Self::ShaderWrite => (S::COMPUTE_SHADER | S::ALL_GRAPHICS, A::SHADER_WRITE),
            Self::Color => (S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_WRITE),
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
    fn show(&mut self, loan: LentImage, src: &Raw, after: Ticket) -> Result<bool> {
        Swapchain::show(self, loan, src.image()?, after)
    }
    fn resize(&mut self, size: (u32, u32)) -> Result<bool> {
        Swapchain::resize(self, size.0, size.1)
    }
}
