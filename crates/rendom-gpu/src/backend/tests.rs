use super::*;
use crate::{Error, ImageUsage, TicketQueue, device::lock};
use rendom_shader::{Param, ParamKind};
use std::collections::BTreeSet;
use std::ops::Range;
use std::sync::{Arc, Mutex, Weak};

#[cfg(feature = "graph-proof")]
use crate::{BufferRequest, Device};
#[cfg(feature = "graph-proof")]
use std::collections::HashMap;

#[cfg(test)]
#[path = "../../examples/seam/frame.rs"]
mod frame;

const FAKE_PACKED_BYTES: u64 = 256;

#[derive(Clone)]
enum Kind {
    Buffer(Memory, usize),
    Image(ImageDesc),
    Instances(u32),
    ShapeTable(Vec<usize>),
    Mesh([(usize, u64); 2], MeshBuild),
    PackedMesh(u64),
    Scene(Vec<usize>, u32),
    Kernel(Vec<Param>),
    Pipeline(Vec<Param>),
    Freed,
}

#[derive(Clone)]
struct Resource {
    kind: Kind,
    name: String,
    alive: bool,
    writer: Option<Use>,
    permit: Vec<Use>,
    readers: Vec<(Use, Vec<Use>)>,
    written_at: Option<Ticket>,
    last_use: Option<Ticket>,
    initialized: Vec<Range<u64>>,
    filled: bool,
    marks: Vec<(u64, u64)>,
}

impl Resource {
    fn reclaim(&mut self, done: Ticket) {
        if !self.alive && self.last_use.is_none_or(|ticket| done.includes(ticket)) {
            self.kind = Kind::Freed;
        }
    }

    fn supports(&self, usage: Use) -> bool {
        match (&self.kind, usage) {
            (Kind::Buffer(Memory::Readback, _), Use::CopyTo) => true,
            (
                Kind::Buffer(Memory::Device | Memory::Upload, _),
                Use::Upload
                | Use::BuildInput
                | Use::ShaderRead
                | Use::ShaderWrite
                | Use::ShaderUpdate
                | Use::Index
                | Use::Indirect
                | Use::CopyFrom
                | Use::CopyTo,
            ) => true,
            (Kind::Image(desc), Use::Color | Use::ColorLoad) => {
                !desc.format.is_depth() && desc.usage().contains(ImageUsage::ATTACHMENT)
            }
            (Kind::Image(desc), Use::Depth | Use::DepthLoad) => {
                desc.format.is_depth() && desc.usage().contains(ImageUsage::ATTACHMENT)
            }
            (Kind::Image(desc), Use::ShaderRead) => desc.usage().contains(ImageUsage::SAMPLED),
            (Kind::Image(desc), Use::ShaderWrite | Use::ShaderUpdate) => desc.usage().contains(ImageUsage::STORAGE),
            (Kind::Image(desc), Use::CopyFrom) => desc.usage().contains(ImageUsage::COPY_FROM),
            (Kind::Image(desc), Use::CopyTo) => desc.usage().contains(ImageUsage::COPY_TO),
            (
                Kind::Mesh(..) | Kind::PackedMesh(_) | Kind::Scene(..),
                Use::BuildInput | Use::BuildOutput | Use::BuildUpdate | Use::ShaderRead,
            ) => true,
            (
                Kind::Instances(_),
                Use::BuildInput
                | Use::ShaderRead
                | Use::ShaderWrite
                | Use::ShaderUpdate
                | Use::CopyFrom
                | Use::CopyTo
                | Use::Upload,
            ) => true,
            (Kind::ShapeTable(_), Use::ShaderRead) => true,
            _ => false,
        }
    }
    fn byte_len(&self) -> Option<u64> {
        match &self.kind {
            Kind::Buffer(_, size) => Some(*size as u64),
            Kind::Instances(count) => Some(u64::from(*count) * 64),
            Kind::ShapeTable(shapes) => Some((shapes.len() as u64 + 1) * 8),
            _ => None,
        }
    }

    fn fill(&mut self, range: Range<u64>) {
        self.initialized.push(range);
        self.initialized.sort_unstable_by_key(|r| r.start);
        let mut merged: Vec<Range<u64>> = Vec::new();
        for r in self.initialized.drain(..) {
            if let Some(last) = merged.last_mut()
                && r.start <= last.end
            {
                last.end = last.end.max(r.end);
            } else {
                merged.push(r);
            }
        }
        self.initialized = merged;
    }
}

#[derive(Default)]
struct State {
    resources: Vec<Resource>,
    submitted: u64,
    done: u64,
    ready: BTreeSet<u64>,
}

#[derive(Clone)]
pub struct Fake {
    queue: Arc<TicketQueue>,
    state: Arc<Mutex<State>>,
    graph_replay: bool,
}

pub enum Action {
    Live(usize),
    RequireBuilt(usize),
    PackedSize(usize),
    Read(usize, Use, Option<Range<u64>>),
    Write(usize, Use, Option<Range<u64>>),
    Wait(usize, Use, Use),
    Mark(usize, u64, u64),
    Stamp,
}

pub struct FakeScreen {
    queue: Arc<TicketQueue>,
    state: Arc<Mutex<State>>,
    loan: Option<Weak<()>>,
}

pub struct FakeLoan(Arc<()>);

impl Default for Fake {
    fn default() -> Self {
        Self {
            queue: Arc::new(TicketQueue::new().expect("a fake queue number")),
            state: Arc::default(),
            graph_replay: false,
        }
    }
}

#[cfg(feature = "graph-proof")]
impl Fake {
    pub fn for_graph() -> Self {
        Self { graph_replay: true, ..Self::default() }
    }

    /// Import the prepared resource's kind, layout and initialized extent.
    /// GPU contents and the history of the preparation queue are outside the replay.
    pub fn import(
        &self,
        gpu: &Device,
        raw: &Raw,
        imports: &mut HashMap<usize, usize>,
    ) -> usize {
        use super::vulkan::Resource as Native;
        use crate::accel::Kind as Ray;
        let key = Device::identity(raw);
        if let Some(&known) = imports.get(&key) {
            return known;
        }
        let kind = match &raw.0 {
            Native::Buffer(b) => Kind::Buffer(b.memory(), b.size() as usize),
            Native::Instances(_, count) => Kind::Instances(*count),
            Native::Image(image) => Kind::Image(image.desc()),
            Native::Kernel(kernel) => Kind::Kernel(kernel.layout().params.clone()),
            Native::Pipeline(pipeline) => Kind::Pipeline(pipeline.layout().params.clone()),
            Native::ShapeTable(table) => Kind::Buffer(Memory::Device, table.buffer().size() as usize),
            Native::Accel(accel) => match &accel.0.kind {
                Ray::Packed => Kind::PackedMesh(accel.bytes()),
                Ray::Instances { most, shapes } => Kind::Scene(
                    shapes.iter().map(|shape| self.import(gpu, &Raw::from(shape), imports)).collect(),
                    *most,
                ),
                Ray::Mesh(mesh) | Ray::DynamicMesh(mesh) | Ray::Packing(mesh) => {
                    let build = match &accel.0.kind {
                        Ray::DynamicMesh(_) => MeshBuild::Refittable,
                        Ray::Packing(_) => MeshBuild::Compactable,
                        _ => MeshBuild::Static,
                    };
                    Kind::Mesh([
                        (self.import(gpu, &Raw::from(&mesh.corners), imports), u64::from(mesh.corner_count) * 12),
                        (self.import(gpu, &Raw::from(&mesh.indices), imports),
                            (u64::from(mesh.triangles) + u64::from(mesh.asked)) * 12),
                    ], build)
                }
            },
        };
        let id = self.make_resource(kind, None);
        let mut state = lock(&self.state);
        let resource = &mut state.resources[id];
        resource.name = gpu.name(raw).to_owned();
        if gpu.filled(raw) {
            resource.filled = true;
            if let Some(bytes) = resource.byte_len() {
                resource.fill(0..bytes);
            }
        }
        imports.insert(key, id);
        id
    }
}

#[cfg(feature = "graph-proof")]
impl GraphBackend for Fake {
    type AllocationLife = usize;

    fn speed(&self) -> Speed { Speed::Full }

    fn has_validation(&self) -> bool { false }

    fn check(&self) -> Result<()> { Ok(()) }

    fn tick_ms(&self) -> f64 { 0.001 }

    fn has_stamps(&self, _: &Vec<Action>, _: u32) -> bool { true }

    fn wait_answers<'a>(&self, submitted: &'a (Ticket, Answers), _: &str) -> Result<&'a Answers> {
        self.complete(submitted.0);
        Ok(&submitted.1)
    }

    fn name<'a>(&self, _: &'a usize) -> &'a str { "fake allocation" }

    fn allocation(&self, raw: &usize) -> Allocation {
        let state = lock(&self.state);
        let Ok(resource) = resource(&state.resources, *raw) else { return Allocation::Other };
        match resource.kind {
            Kind::Image(desc) => Allocation::Image(desc),
            Kind::Mesh(..) | Kind::PackedMesh(_) | Kind::Scene(..) => Allocation::Acceleration,
            _ => resource.byte_len().map_or(Allocation::Other, Allocation::Buffer),
        }
    }

    fn filled(&self, raw: &usize) -> bool {
        resource(&lock(&self.state).resources, *raw).is_ok_and(|r| r.filled)
    }

    fn forget_content(&self, _: &usize) {
        // The graph tracks initial contents per logical temporary. The fake
        // applies physical writes at submit, including earlier uses in this list.
    }

    fn is_shared(&self, raw: &usize) -> bool {
        let state = lock(&self.state);
        resource(&state.resources, *raw).is_ok_and(|r| {
            r.last_use.is_some_and(|ticket| !self.queue.at(state.done).includes(ticket))
        })
    }

    fn reuse_buffer(&self, raw: &usize, request: BufferRequest) -> bool {
        let state = lock(&self.state);
        let Ok(resource) = resource(&state.resources, *raw) else { return false };
        match (&resource.kind, request) {
            (Kind::Buffer(Memory::Device, n), BufferRequest::Bytes(bytes)) => *n as u64 == bytes,
            (Kind::Instances(n), BufferRequest::Instances(count)) => *n == count,
            _ => false,
        }
    }

    fn identity(raw: &usize) -> usize { *raw }

    fn allocation_life(&self, raw: &usize) -> usize { *raw }

    fn allocation_alive(&self, raw: &usize) -> bool {
        resource(&lock(&self.state).resources, *raw).is_ok()
    }
}

fn fault(code: &'static str) -> Error {
    Error::new(
        code,
        "The fake refused this resource operation",
        "Check the resources and their order.",
    )
}

fn hazard(code: &'static str, resource: &Resource, detail: impl std::fmt::Display) -> Error {
    Error::new(
        code,
        format!("'{}': {detail}", resource.name),
        "Check the declared resource ranges, uses, and waits.",
    )
}

fn resource(resources: &[Resource], raw: usize) -> Result<&Resource> {
    resources
        .get(raw)
        .filter(|r| r.alive)
        .ok_or_else(|| fault("fake.freed"))
}

fn shader_actions(
    actions: &mut Vec<Action>,
    params: &[Param],
    inputs: &[(Slot, Input<'_, usize>)],
    resources: &[Resource],
) -> Result<()> {
    let mut supplied = vec![false; params.len()];
    for (slot, input) in inputs {
        let index = slot.index();
        let kind = params.get(index).ok_or_else(|| fault("fake.binding"))?.kind;
        if std::mem::replace(&mut supplied[index], true) {
            return Err(fault("fake.binding"));
        }
        match (kind, input) {
            (ParamKind::Buffer { writable, .. }, Input::Resource(id) | Input::Update(id)) => {
                let r = resource(resources, **id)?;
                let update = matches!(input, Input::Update(_));
                if update && !writable {
                    return Err(fault("fake.wrong_use"));
                }
                if !matches!(r.kind, Kind::Buffer(..) | Kind::Instances(_))
                    && (writable || !matches!(r.kind, Kind::ShapeTable(_)))
                {
                    return Err(fault("fake.wrong_use"));
                }
                actions.push(if writable {
                    Action::Write(**id, if update { Use::ShaderUpdate } else { Use::ShaderWrite }, None)
                } else {
                    Action::Read(**id, Use::ShaderRead, None)
                });
            }
            (ParamKind::Image | ParamKind::Texture, Input::Resource(id) | Input::Update(id)) => {
                let update = matches!(input, Input::Update(_));
                if update && kind != ParamKind::Image {
                    return Err(fault("fake.wrong_use"));
                }
                if !matches!(resource(resources, **id)?.kind, Kind::Image(_)) {
                    return Err(fault("fake.wrong_use"));
                }
                actions.push(if kind == ParamKind::Image {
                    Action::Write(**id, if update { Use::ShaderUpdate } else { Use::ShaderWrite }, None)
                } else {
                    Action::Read(**id, Use::ShaderRead, None)
                });
            }
            (ParamKind::Accel, Input::Resource(id)) => {
                let r = resource(resources, **id)?;
                if !matches!(
                    r.kind,
                    Kind::Mesh(..) | Kind::PackedMesh(_) | Kind::Scene(..)
                ) {
                    return Err(fault("fake.wrong_use"));
                }
                actions.push(Action::Read(**id, Use::ShaderRead, None));
                if let Kind::Scene(children, _) = &r.kind {
                    actions.extend(children.iter().map(|&child| Action::Read(child, Use::ShaderRead, None)));
                }
            }
            (ParamKind::Constants { size } | ParamKind::Push { size }, Input::Constants(bytes))
                if bytes.len() == size as usize => {}
            (ParamKind::Sampler, Input::Sampler(_)) => {}
            _ => return Err(fault("fake.wrong_use")),
        }
    }
    if supplied.iter().any(|&bound| !bound) {
        return Err(fault("fake.binding"));
    }
    Ok(())
}

impl Fake {
    fn make_resource(&self, kind: Kind, writer: Option<Use>) -> usize {
        let mut state = lock(&self.state);
        let raw = state.resources.len();
        let mut resource = Resource {
            kind,
            name: format!("allocation {raw}"),
            alive: true,
            writer,
            permit: vec![],
            readers: vec![],
            written_at: None,
            last_use: None,
            initialized: vec![],
            filled: writer.is_some(),
            marks: vec![],
        };
        if let Some(size) = resource.byte_len().filter(|_| writer.is_some()) {
            resource.fill(0..size);
        }
        state.resources.push(resource);
        raw
    }

    fn complete(&self, ticket: Ticket) {
        let mut state = lock(&self.state);
        assert!(self.queue.at(state.submitted).includes(ticket));
        if ticket.number() > state.done {
            state.ready.insert(ticket.number());
        }
        while let Some(next) = state.done.checked_add(1) {
            if !state.ready.remove(&next) {
                break;
            }
            state.done = next;
        }
        let done = self.queue.at(state.done);
        for resource in &mut state.resources {
            resource.reclaim(done);
        }
    }

    fn window(&self) -> FakeScreen {
        FakeScreen {
            queue: self.queue.clone(),
            state: self.state.clone(),
            loan: None,
        }
    }
}

impl Backend for Fake {
    type Raw = usize;
    type Encoder = Vec<Action>;
    type Submitted = (Ticket, Answers);
    type Readback = Vec<u8>;
    type Screen = FakeScreen;

    fn target(&self) -> Target {
        Target::default()
    }

    fn abilities(&self) -> Abilities {
        Abilities {
            rays: Rays::Software,
        }
    }

    fn make(&self, thing: Thing<'_, usize>) -> Result<usize> {
        let kind = match thing {
            Thing::Buffer { size, memory, .. } => Kind::Buffer(memory, size as usize),
            Thing::Instances { count, .. } => Kind::Instances(count),
            Thing::Image { desc, .. } => Kind::Image(desc),
            Thing::Mesh {
                corners,
                corner_count,
                indices,
                triangles,
                masked_triangles,
                build,
                ..
            } => Kind::Mesh(
                [
                    (*corners, u64::from(corner_count) * 12),
                    (
                        *indices,
                        (u64::from(triangles) + u64::from(masked_triangles)) * 12,
                    ),
                ],
                build,
            ),
            Thing::PackedMesh { bytes, .. } => Kind::PackedMesh(bytes),
            Thing::Scene { shapes, count, .. } => {
                let state = lock(&self.state);
                let Kind::ShapeTable(ordered) = &resource(&state.resources, *shapes)?.kind else {
                    return Err(fault("fake.wrong_use"));
                };
                Kind::Scene(ordered.clone(), count)
            }
            Thing::Kernel(shader) => Kind::Kernel(shader.layout.params.clone()),
            Thing::Pipeline(desc) => Kind::Pipeline(
                crate::graphics::merge_layouts(
                    desc.name,
                    &desc.vertex.layout,
                    &desc.fragment.layout,
                )?
                .0
                .params,
            ),
        };
        Ok(self.make_resource(kind, None))
    }

    fn slot(&self, program: &usize, name: &str) -> Result<Slot> {
        let state = lock(&self.state);
        let params = match &resource(&state.resources, *program)?.kind {
            Kind::Kernel(params) | Kind::Pipeline(params) => params,
            _ => return Err(fault("fake.wrong_use")),
        };
        params
            .iter()
            .position(|p| p.name == name)
            .map(Slot::from_index)
            .ok_or_else(|| fault("fake.binding"))
    }

    fn shapes(&self, shapes: &[usize]) -> Result<(usize, Vec<ShapeRef>)> {
        let state = lock(&self.state);
        for &shape in shapes {
            if !matches!(
                resource(&state.resources, shape)?.kind,
                Kind::Mesh(..) | Kind::PackedMesh(_)
            ) {
                return Err(fault("fake.wrong_use"));
            }
        }
        drop(state);
        let raw = self.make_resource(Kind::ShapeTable(shapes.to_vec()), Some(Use::Upload));
        Ok((raw, (0..shapes.len()).map(ShapeRef::in_table).collect()))
    }

    fn free(&self, raw: usize) {
        let mut state = lock(&self.state);
        let done = self.queue.at(state.done);
        let resource = &mut state.resources[raw];
        assert!(resource.alive);
        resource.alive = false;
        resource.reclaim(done);
    }

    fn begin(&self) -> Result<Vec<Action>> {
        Ok(vec![])
    }

    fn record(&self, actions: &mut Vec<Action>, command: Command<'_, usize>) -> Result<()> {
        let state = lock(&self.state);
        let get = |id| resource(&state.resources, id);
        let mut recorded = Vec::new();
        match command {
            Command::Upload { to, offset, bytes } => {
                let target = get(*to)?;
                let end = offset
                    .checked_add(bytes.len() as u64)
                    .ok_or_else(|| fault("fake.range"))?;
                if !matches!(target.kind, Kind::Buffer(..) | Kind::Instances(_)) {
                    return Err(fault("fake.wrong_use"));
                }
                if !offset.is_multiple_of(4) || end > target.byte_len().unwrap() {
                    return Err(fault("fake.range"));
                }
                if !bytes.is_empty() {
                    recorded.push(Action::Write(*to, Use::Upload, Some(offset..end)));
                }
            }
            Command::Build { to, instances } => {
                match (&get(*to)?.kind, instances) {
                    (Kind::Mesh(inputs, _), None) => recorded.extend(
                        inputs
                            .iter()
                            .map(|&(id, bytes)| Action::Read(id, Use::BuildInput, Some(0..bytes))),
                    ),
                    (Kind::Scene(shapes, scene_capacity), Some((instances, count))) => {
                        let Kind::Instances(buffer_capacity) = get(*instances)?.kind else {
                            return Err(fault("fake.wrong_use"));
                        };
                        if count > buffer_capacity || count > *scene_capacity {
                            return Err(fault("fake.instance_count"));
                        }
                        recorded.extend(
                            shapes
                                .iter()
                                .copied()
                                .map(|id| Action::Read(id, Use::BuildInput, None)),
                        );
                        recorded.push(Action::Read(
                            *instances,
                            Use::BuildInput,
                            Some(0..u64::from(count) * 64),
                        ));
                    }
                    _ => return Err(fault("fake.wrong_use")),
                }
                recorded.push(Action::Write(*to, Use::BuildOutput, None));
            }
            Command::Refit { mesh } => {
                let Kind::Mesh(inputs, MeshBuild::Refittable) = &get(*mesh)?.kind else {
                    return Err(fault("fake.wrong_use"));
                };
                recorded.push(Action::RequireBuilt(*mesh));
                recorded.extend(
                    inputs
                        .iter()
                        .map(|&(id, bytes)| Action::Read(id, Use::BuildInput, Some(0..bytes))),
                );
                recorded.push(Action::Write(*mesh, Use::BuildUpdate, None));
            }
            Command::AskPackedSizes { meshes } => {
                for &mesh in meshes {
                    if !matches!(get(mesh)?.kind, Kind::Mesh(_, MeshBuild::Compactable)) {
                        return Err(fault("fake.wrong_use"));
                    }
                    recorded.push(Action::Read(mesh, Use::BuildInput, None));
                    recorded.push(Action::PackedSize(mesh));
                }
            }
            Command::Pack { from, to } => {
                if !matches!(get(*from)?.kind, Kind::Mesh(_, MeshBuild::Compactable))
                    || !matches!(get(*to)?.kind, Kind::PackedMesh(bytes) if bytes >= FAKE_PACKED_BYTES)
                {
                    return Err(fault("fake.wrong_use"));
                }
                recorded.push(Action::Read(*from, Use::BuildInput, None));
                recorded.push(Action::Write(*to, Use::BuildOutput, None));
            }
            Command::Dispatch { kernel, inputs, .. }
            | Command::DispatchIndirect { kernel, inputs, .. } => {
                let Kind::Kernel(uses) = &get(*kernel)?.kind else {
                    return Err(fault("fake.wrong_use"));
                };
                if let Command::DispatchIndirect {
                    arguments, offset, ..
                } = command
                {
                    let end = offset.checked_add(12).ok_or_else(|| fault("fake.range"))?;
                    if !offset.is_multiple_of(4)
                        || get(*arguments)?.byte_len().is_none_or(|bytes| bytes < end)
                    {
                        return Err(fault("fake.range"));
                    }
                    recorded.push(Action::Read(*arguments, Use::Indirect, Some(offset..end)));
                }
                recorded.push(Action::Live(*kernel));
                shader_actions(&mut recorded, uses, inputs, &state.resources)?;
            }
            Command::Render {
                size,
                colors,
                depth,
                draws,
            } => {
                if size.contains(&0) {
                    return Ok(());
                }
                for draw in draws {
                    let Kind::Pipeline(uses) = &get(*draw.pipeline)?.kind else {
                        return Err(fault("fake.wrong_use"));
                    };
                    recorded.push(Action::Live(*draw.pipeline));
                    shader_actions(&mut recorded, uses, draw.inputs, &state.resources)?;
                    let indirect_end = |offset: u64, count: u32, stride: u32, bytes: u64| {
                        offset
                            .checked_add(u64::from(count.saturating_sub(1)) * u64::from(stride))
                            .and_then(|end| end.checked_add(bytes))
                            .ok_or_else(|| fault("fake.range"))
                    };
                    match draw.geometry {
                        DrawGeometry::Indexed {
                            index_buffer,
                            index_offset,
                            index_count,
                            ..
                        } => {
                            let start = u64::from(index_offset) * 4;
                            recorded.push(Action::Read(
                                *index_buffer,
                                Use::Index,
                                Some(start..start + u64::from(index_count) * 4),
                            ));
                        }
                        DrawGeometry::IndexedIndirect {
                            index_buffer,
                            indirect_buffer,
                            offset,
                            draw_count,
                            stride,
                        } if draw_count != 0 => {
                            recorded.push(Action::Read(*index_buffer, Use::Index, None));
                            let end = indirect_end(offset, draw_count, stride, 20)?;
                            recorded.push(Action::Read(
                                *indirect_buffer,
                                Use::Indirect,
                                Some(offset..end),
                            ));
                        }
                        DrawGeometry::Indirect {
                            indirect_buffer,
                            offset,
                            draw_count,
                            stride,
                        } if draw_count != 0 => {
                            let end = indirect_end(offset, draw_count, stride, 16)?;
                            recorded.push(Action::Read(
                                *indirect_buffer,
                                Use::Indirect,
                                Some(offset..end),
                            ));
                        }
                        _ => {}
                    }
                }
                for (id, use_) in colors
                    .iter()
                    .map(|att| (*att.image, if att.clear.is_some() { Use::Color } else { Use::ColorLoad }))
                    .chain(depth.map(|att| (*att.image, if att.clear.is_some() { Use::Depth } else { Use::DepthLoad })))
                {
                    if !matches!(get(id)?.kind, Kind::Image(desc) if desc.format.is_depth() == matches!(use_, Use::Depth | Use::DepthLoad)
                        && size[0] <= desc.width && size[1] <= desc.height)
                    {
                        return Err(fault("fake.wrong_use"));
                    }
                    recorded.push(Action::Write(id, use_, None));
                }
            }
            Command::Fill { to, .. } => {
                if get(*to)?.byte_len().is_none() {
                    return Err(fault("fake.wrong_use"));
                }
                recorded.push(Action::Write(*to, Use::CopyTo, None));
            }
            Command::Clear { to, .. } => {
                if !matches!(get(*to)?.kind, Kind::Image(desc) if desc.can_clear_color())
                {
                    return Err(fault("fake.wrong_use"));
                }
                recorded.push(Action::Write(*to, Use::CopyTo, None));
            }
            Command::Mark { to, offset, value } => {
                let end = offset.checked_add(8).ok_or_else(|| fault("fake.range"))?;
                let capacity = get(*to)?
                    .byte_len()
                    .ok_or_else(|| fault("fake.wrong_use"))?;
                if !offset.is_multiple_of(4) || end > capacity {
                    return Err(fault("fake.range"));
                }
                recorded.push(Action::Mark(*to, offset, value));
            }
            Command::Copy { from, to, region } => {
                if from == to {
                    return Err(fault("fake.wrong_use"));
                }
                let target = get(*to)?;
                let source = get(*from)?;
                let size_of = |r: &Resource| match r.kind {
                    Kind::Image(desc) => Ok(desc.bytes()),
                    Kind::Buffer(..) | Kind::Instances(_) => Ok(r.byte_len().unwrap()),
                    _ => Err(fault("fake.wrong_use")),
                };
                let src_bytes = size_of(source)?;
                let dst_bytes = size_of(target)?;
                let (src, dst) = match region {
                    CopyRegion::Whole => match (&source.kind, &target.kind) {
                        (Kind::Image(_), Kind::Image(_)) => (None, None),
                        (Kind::Image(_), _) if src_bytes <= dst_bytes => (None, Some(0..src_bytes)),
                        (_, Kind::Image(_)) if dst_bytes <= src_bytes => (Some(0..dst_bytes), None),
                        (Kind::Image(_), _) | (_, Kind::Image(_)) => {
                            return Err(fault("fake.range"));
                        }
                        _ => {
                            let size = src_bytes.min(dst_bytes);
                            (Some(0..size), Some(0..size))
                        }
                    },
                    CopyRegion::Bytes {
                        source: src,
                        destination: dst,
                        size,
                    } => {
                        if matches!(source.kind, Kind::Image(_))
                            || matches!(target.kind, Kind::Image(_))
                        {
                            return Err(fault("fake.wrong_use"));
                        }
                        let end = |at: u64, capacity| {
                            at.checked_add(size)
                                .filter(|end| *end <= capacity)
                                .ok_or_else(|| fault("fake.range"))
                        };
                        let src_end = end(src, src_bytes)?;
                        let dst_end = end(dst, dst_bytes)?;
                        if size == 0 {
                            return Ok(());
                        }
                        (Some(src..src_end), Some(dst..dst_end))
                    }
                };
                recorded.push(Action::Read(*from, Use::CopyFrom, src));
                recorded.push(Action::Write(*to, Use::CopyTo, dst));
            }
            Command::Wait { on, from, to } => recorded.push(Action::Wait(*on, from, to)),
            Command::Stamp => recorded.push(Action::Stamp),
        }
        actions.extend(recorded);
        Ok(())
    }

    fn submit(&self, actions: Vec<Action>) -> Result<Self::Submitted> {
        let mut state = lock(&self.state);
        let ticket = self.queue.at(crate::ticket::next_number(state.submitted)?);
        let mut resources = state.resources.clone();
        let mut answers = Answers::default();
        for action in actions {
            let mut mark = None;
            let (id, usage, write, read_range, written_range) = match action {
                Action::Live(id) => {
                    resource(&resources, id)?;
                    resources[id].last_use = Some(ticket);
                    continue;
                }
                Action::RequireBuilt(id) => {
                    let r = resource(&resources, id)?;
                    if !r.filled || !matches!(r.writer, None | Some(Use::BuildOutput | Use::BuildUpdate)) {
                        return Err(hazard("fake.unfilled", r, "refit needs a built structure"));
                    }
                    continue;
                }
                Action::PackedSize(id) => {
                    resource(&resources, id)?;
                    answers.packed_sizes.push(FAKE_PACKED_BYTES);
                    continue;
                }
                Action::Read(id, usage, bytes) => (id, usage, false, bytes, None),
                Action::Write(id, usage, range) => (id, usage, true, None, range),
                Action::Mark(id, offset, value) => {
                    mark = Some((offset, value));
                    (id, Use::CopyTo, true, None, Some(offset..offset + 8))
                }
                Action::Wait(id, from, to) => {
                    let r = resource(&resources, id)?;
                    if r.writer.is_none() && r.readers.is_empty() {
                        return Err(hazard("fake.unfilled", r, format!("wait {from:?} to {to:?} has no prior access")));
                    }
                    if !r.supports(to)
                        || (r.writer != Some(from)
                            && !r.readers.iter().any(|(use_, _)| *use_ == from))
                    {
                        return Err(fault("fake.wrong_use"));
                    }
                    let r = &mut resources[id];
                    r.last_use = Some(ticket);
                    if r.writer == Some(from) {
                        r.permit.push(to);
                    }
                    for (use_, permit) in &mut r.readers {
                        if *use_ == from {
                            permit.push(to);
                        }
                    }
                    continue;
                }
                Action::Stamp => {
                    answers.stamps.push(answers.stamps.len() as u64);
                    continue;
                }
            };
            let r = resource(&resources, id)?;
            if !r.supports(usage) {
                return Err(fault("fake.wrong_use"));
            }
            if !write || usage.reads_before_write() {
                if self.graph_replay && matches!(usage, Use::ShaderRead | Use::ShaderUpdate) && read_range.is_none() {
                    // This graph declares the resource but the shader selects its
                    // actual elements. The allocated tail may be padding or spare capacity.
                    if !r.filled {
                        return Err(hazard("fake.unfilled", r, "shader read has no initialized input"));
                    }
                } else if let Some(bytes) = r.byte_len() {
                    let needed = read_range.unwrap_or(0..bytes);
                    if !needed.is_empty()
                        && !r
                            .initialized
                            .iter()
                            .any(|range| range.start <= needed.start && range.end >= needed.end)
                    {
                        return Err(hazard("fake.unfilled", r, format!("{usage:?} reads {needed:?}, initialized {:?}", r.initialized)));
                    }
                } else if !r.filled {
                    return Err(hazard("fake.unfilled", r, format!("{usage:?} needs an initialized image or structure")));
                }
            }
            if (r.writer.is_some() && !r.permit.contains(&usage))
                || (write && r.readers.iter().any(|(_, permit)| !permit.contains(&usage)))
            {
                return Err(hazard("fake.missing_wait", r, format!("{usage:?} is missing a wait from {:?} or one of {:?}", r.writer, r.readers)));
            }
            let r = &mut resources[id];
            r.last_use = Some(ticket);
            if write {
                if let Some(range) = written_range.or_else(|| r.byte_len().map(|size| 0..size)) {
                    r.marks.retain(|(offset, _)| range.end <= *offset || range.start >= *offset + 8);
                    r.fill(range);
                }
                r.marks.extend(mark);
                r.filled = true;
                r.writer = Some(usage);
                r.permit.clear();
                r.readers.clear();
                r.written_at = Some(ticket);
            } else if let Some((_, permit)) = r.readers.iter_mut().find(|(use_, _)| *use_ == usage)
            {
                // A wait recorded before this read cannot cover it.
                permit.clear();
            } else {
                r.readers.push((usage, vec![]));
            }
        }
        state.resources = resources;
        state.submitted = ticket.number();
        Ok((ticket, answers))
    }

    fn ticket(&self, submitted: &Self::Submitted) -> Ticket {
        submitted.0
    }
    fn done(&self) -> Result<Ticket> {
        Ok(self.queue.at(lock(&self.state).done))
    }

    fn wait(&self, ticket: Ticket, _: Duration) -> Result<()> {
        if self.done()?.includes(ticket) {
            Ok(())
        } else {
            Err(fault("fake.in_flight"))
        }
    }

    fn answers<'a>(&self, submitted: &'a Self::Submitted) -> Result<Option<&'a Answers>> {
        Ok(self.done()?.includes(submitted.0).then_some(&submitted.1))
    }

    fn read(&self, raw: &usize) -> Result<Vec<u8>> {
        let state = lock(&self.state);
        let r = resource(&state.resources, *raw)?;
        let Kind::Buffer(Memory::Readback, bytes) = r.kind else {
            return Err(fault("fake.wrong_use"));
        };
        let ticket = r.written_at.ok_or_else(|| hazard("fake.unfilled", r, "readback was never written"))?;
        if !self.queue.at(state.done).includes(ticket) {
            return Err(fault("fake.in_flight"));
        }
        let prefix = r.initialized.first().filter(|range| range.start == 0);
        let complete = prefix.is_some_and(|range| range.end as usize >= bytes);
        if !complete {
            // A graph readback copies its payload and stamps a frame number.
            // Alignment before that stamp and spare bytes after it are outside the payload.
            let stamped_payload = self.graph_replay && prefix.is_some_and(|range| {
                r.marks.iter().any(|&(offset, _)| range.end.next_multiple_of(16) >= offset)
            });
            if !stamped_payload {
                return Err(hazard("fake.unfilled", r, format!("readback needs {bytes} bytes, initialized {:?}", r.initialized)));
            }
        }
        let mut contents = vec![0; bytes];
        for &(offset, value) in &r.marks {
            contents[offset as usize..][..8].copy_from_slice(&value.to_le_bytes());
        }
        Ok(contents)
    }

    fn screen(&self, _: &dyn HasWindowHandle, _: (u32, u32)) -> Result<FakeScreen> {
        Ok(self.window())
    }
}

impl Screen for FakeScreen {
    type Raw = usize;
    type Loan = FakeLoan;

    fn lend(&mut self, size: (u32, u32)) -> Result<Option<FakeLoan>> {
        if size.0 == 0
            || size.1 == 0
            || self
                .loan
                .as_ref()
                .is_some_and(|loan| loan.strong_count() != 0)
        {
            return Ok(None);
        }
        let lease = Arc::new(());
        self.loan = Some(Arc::downgrade(&lease));
        Ok(Some(FakeLoan(lease)))
    }

    fn show_view(
        &mut self,
        loan: FakeLoan,
        picture: Presentation<'_, usize>,
        after: Ticket,
    ) -> Result<bool> {
        if !self
            .loan
            .as_ref()
            .is_some_and(|held| held.as_ptr() == Arc::as_ptr(&loan.0))
        {
            return Err(fault("fake.image_loan"));
        }
        let state = lock(&self.state);
        if !self.queue.at(state.submitted).includes(after) {
            return Err(fault("fake.missing_wait"));
        }
        for image in std::iter::once(picture.source)
            .chain(picture.overlays.iter().map(|overlay| overlay.image))
        {
            let r = resource(&state.resources, *image)?;
            if !matches!(r.kind, Kind::Image(_)) {
                return Err(fault("fake.wrong_use"));
            }
            let written = r.written_at.ok_or_else(|| fault("fake.unfilled"))?;
            if !after.includes(written) {
                return Err(fault("fake.missing_wait"));
            }
        }
        self.loan = None;
        Ok(true)
    }

    fn resize(&mut self, size: (u32, u32)) -> Result<bool> {
        if size.0 == 0 || size.1 == 0 {
            return Ok(false);
        }
        self.loan = None;
        Ok(true)
    }
}

#[test]
fn frame_sequences_run_without_a_card() -> Result<()> {
    let fake = Fake::default();
    frame::frame(
        &fake,
        Some(&mut fake.window()),
        |backend, ticket| {
            for number in backend.done().unwrap().number() + 1..=ticket.number() {
                backend.complete(backend.queue.at(number));
            }
        },
        |_| {},
    )
}

#[test]
fn reflected_kinds_and_initialized_ranges_are_checked() -> Result<()> {
    let fake = Fake::default();
    let from = fake.make(Thing::Buffer {
        name: "source",
        size: 16,
        memory: Memory::Device,
    })?;
    let to = fake.make(Thing::Buffer {
        name: "readback",
        size: 16,
        memory: Memory::Readback,
    })?;
    let mut list = fake.begin()?;
    fake.record(
        &mut list,
        Command::Upload {
            to: &from,
            offset: 0,
            bytes: &[],
        },
    )?;
    fake.record(
        &mut list,
        Command::Wait {
            on: &from,
            from: Use::Upload,
            to: Use::CopyFrom,
        },
    )?;
    fake.record(
        &mut list,
        Command::Copy {
            region: CopyRegion::Whole,
            from: &from,
            to: &to,
        },
    )?;
    assert_eq!(fake.submit(list).unwrap_err().code, "fake.unfilled");

    let slice = fake.make(Thing::Buffer {
        name: "initialized slice",
        size: 12,
        memory: Memory::Readback,
    })?;
    let copy_slice = |source| Command::Copy {
        from: &from,
        to: &slice,
        region: CopyRegion::Bytes {
            source,
            destination: 0,
            size: 12,
        },
    };
    let prepare_slice = || {
        let mut list = fake.begin()?;
        fake.record(
            &mut list,
            Command::Upload {
                to: &from,
                offset: 4,
                bytes: &[0; 12],
            },
        )?;
        fake.record(
            &mut list,
            Command::Wait {
                on: &from,
                from: Use::Upload,
                to: Use::CopyFrom,
            },
        )?;
        Ok::<_, Error>(list)
    };
    let mut list = prepare_slice()?;
    fake.record(&mut list, copy_slice(0))?;
    assert_eq!(fake.submit(list).unwrap_err().code, "fake.unfilled");
    let mut list = prepare_slice()?;
    fake.record(&mut list, copy_slice(4))?;
    let submitted = fake.submit(list)?;
    fake.complete(fake.ticket(&submitted));
    assert_eq!(fake.read(&slice)?.len(), 12);
    // Future uploads must wait for the copy that read the same source.
    let mut list = fake.begin()?;
    fake.record(
        &mut list,
        Command::Wait {
            on: &from,
            from: Use::Upload,
            to: Use::Upload,
        },
    )?;
    fake.record(
        &mut list,
        Command::Wait {
            on: &from,
            from: Use::CopyFrom,
            to: Use::Upload,
        },
    )?;
    fake.record(
        &mut list,
        Command::Upload {
            to: &from,
            offset: 0,
            bytes: &[0; 16],
        },
    )?;
    fake.record(
        &mut list,
        Command::Wait {
            on: &from,
            from: Use::Upload,
            to: Use::ShaderRead,
        },
    )?;
    let kernel = fake.make_resource(
        Kind::Kernel(vec![Param {
            name: "scene".into(),
            set: 0,
            binding: 0,
            kind: ParamKind::Accel,
            fields: vec![],
        }]),
        None,
    );
    let slot = fake.slot(&kernel, "scene")?;
    let error = fake
        .record(
            &mut list,
            Command::Dispatch {
                kernel: &kernel,
                inputs: &[(slot, Input::Resource(&from))],
                from: [0; 3],
                groups: [1; 3],
            },
        )
        .unwrap_err();
    assert_eq!(error.code, "fake.wrong_use");
    fake.submit(list)?;
    Ok(())
}

#[test]
fn an_in_flight_reader_needs_its_own_wait_before_overwrite() -> Result<()> {
    let fake = Fake::default();
    let source = fake.make_resource(Kind::Buffer(Memory::Device, 4), None);
    let answer = fake.make_resource(Kind::Buffer(Memory::Readback, 4), None);
    let submit = |commands: Vec<Command<'_, usize>>| {
        let mut list = fake.begin()?;
        for command in commands {
            fake.record(&mut list, command)?;
        }
        fake.submit(list)
    };
    let upload = || Command::Upload {
        to: &source,
        offset: 0,
        bytes: &[0; 4],
    };
    let wait = |from, to| Command::Wait {
        on: &source,
        from,
        to,
    };
    let writer = submit(vec![upload()])?.0;
    let reader = submit(vec![
        wait(Use::Upload, Use::CopyFrom),
        Command::Copy {
            region: CopyRegion::Whole,
            from: &source,
            to: &answer,
        },
    ])?
    .0;
    assert!(!fake.done()?.includes(writer));
    assert_eq!(
        submit(vec![wait(Use::Upload, Use::Upload), upload()])
            .unwrap_err()
            .code,
        "fake.missing_wait"
    );
    let overwrite = submit(vec![
        wait(Use::Upload, Use::Upload),
        wait(Use::CopyFrom, Use::Upload),
        upload(),
    ])?
    .0;
    assert_eq!(overwrite.number(), reader.number() + 1);
    assert!(!fake.done()?.includes(reader));
    Ok(())
}

#[test]
fn tracing_a_scene_must_wait_before_refitting_its_mesh() -> Result<()> {
    let fake = Fake::default();
    let corners = fake.make_resource(Kind::Buffer(Memory::Device, 36), None);
    let indices = fake.make_resource(Kind::Buffer(Memory::Device, 12), None);
    let instances = fake.make_resource(Kind::Instances(1), None);
    let mesh = fake.make_resource(Kind::Mesh([(corners, 36), (indices, 12)], MeshBuild::Refittable), None);
    let scene = fake.make_resource(Kind::Scene(vec![mesh], 1), None);
    let trace = fake.make_resource(Kind::Kernel(vec![Param {
        name: "scene".into(),
        set: 0,
        binding: 0,
        kind: ParamKind::Accel,
        fields: vec![],
    }]), None);
    let slot = fake.slot(&trace, "scene")?;
    let mut list = fake.begin()?;
    for (to, bytes) in [(&corners, 36), (&indices, 12), (&instances, 64)] {
        fake.record(&mut list, Command::Upload { to, offset: 0, bytes: &[0; 64][..bytes] })?;
        fake.record(&mut list, Command::Wait { on: to, from: Use::Upload, to: Use::BuildInput })?;
    }
    fake.record(&mut list, Command::Build { to: &mesh, instances: None })?;
    fake.record(&mut list, Command::Wait { on: &mesh, from: Use::BuildOutput, to: Use::BuildInput })?;
    fake.record(&mut list, Command::Build { to: &scene, instances: Some((&instances, 1)) })?;
    for on in [&scene, &mesh] {
        fake.record(&mut list, Command::Wait { on, from: Use::BuildOutput, to: Use::ShaderRead })?;
    }
    fake.record(&mut list, Command::Dispatch {
        kernel: &trace,
        inputs: &[(slot, Input::Resource(&scene))],
        from: [0; 3],
        groups: [1; 3],
    })?;
    fake.submit(list)?;

    let refit = |wait_for_trace| {
        let mut list = fake.begin()?;
        for from in [Use::BuildOutput, Use::BuildInput] {
            fake.record(&mut list, Command::Wait { on: &mesh, from, to: Use::BuildUpdate })?;
        }
        if wait_for_trace {
            fake.record(&mut list, Command::Wait { on: &mesh, from: Use::ShaderRead, to: Use::BuildUpdate })?;
        }
        fake.record(&mut list, Command::Refit { mesh: &mesh })?;
        fake.submit(list)
    };
    assert_eq!(refit(false).unwrap_err().code, "fake.missing_wait");
    refit(true)?;
    Ok(())
}

#[test]
fn an_atomic_add_needs_read_visibility_from_the_counter_fill() -> Result<()> {
    let fake = Fake::default();
    let counter = fake.make(Thing::Buffer { name: "counter", size: 4, memory: Memory::Device })?;
    let shader = rendom_shader::Compiler::new().target(fake.target()).compile(
        &rendom_shader::ShaderSource::text("atomic_add.slang", r#"
RWStructuredBuffer<uint> counter;
[numthreads(1,1,1)]
void main() { InterlockedAdd(counter[0], 1); }
"#),
    )?;
    let atomic_add = fake.make(Thing::Kernel(&shader))?;
    let slot = fake.slot(&atomic_add, "counter")?;
    let run = |to| {
        let mut list = fake.begin()?;
        fake.record(&mut list, Command::Fill { to: &counter, value: 0 })?;
        fake.record(&mut list, Command::Wait { on: &counter, from: Use::CopyTo, to })?;
        fake.record(&mut list, Command::Dispatch {
            kernel: &atomic_add,
            inputs: &[(slot, Input::Update(&counter))],
            from: [0; 3],
            groups: [1; 3],
        })?;
        fake.submit(list)
    };
    assert_eq!(run(Use::ShaderWrite).unwrap_err().code, "fake.missing_wait");
    run(Use::ShaderUpdate)?;
    Ok(())
}

#[test]
fn done_waits_for_the_prefix_even_when_the_later_ticket_is_ready() -> Result<()> {
    let fake = Fake::default();
    let first = fake.submit(fake.begin()?)?;
    let mut list = fake.begin()?;
    fake.record(&mut list, Command::Stamp)?;
    let second = fake.submit(list)?;
    fake.complete(second.0);
    assert_eq!(fake.done()?.number(), 0);
    assert!(fake.answers(&second)?.is_none());
    fake.complete(first.0);
    assert!(fake.done()?.includes(second.0));
    assert_eq!(fake.answers(&second)?.unwrap().stamps, [0]);
    Ok(())
}

#[test]
fn resolve_names_once_and_record_inputs_by_slot() -> Result<()> {
    let fake = Fake::default();
    let kernel = fake.make_resource(
        Kind::Kernel(vec![
            Param {
                name: "params".into(),
                set: 0,
                binding: 0,
                kind: ParamKind::Push { size: 4 },
                fields: vec![],
            },
            Param {
                name: "out".into(),
                set: 0,
                binding: 1,
                kind: ParamKind::Buffer {
                    writable: true,
                    stride: 4,
                },
                fields: vec![],
            },
        ]),
        None,
    );
    let out = fake.make(Thing::Buffer {
        name: "out",
        size: 4,
        memory: Memory::Device,
    })?;
    assert_eq!(
        fake.slot(&kernel, "unknown").unwrap_err().code,
        "fake.binding"
    );
    let params = fake.slot(&kernel, "params")?;
    let output = fake.slot(&kernel, "out")?;
    let mut list = fake.begin()?;
    fake.record(
        &mut list,
        Command::Dispatch {
            kernel: &kernel,
            inputs: &[
                (output, Input::Resource(&out)),
                (params, Input::Constants(ConstantBytes::Borrowed(&[0; 4]))),
            ],
            from: [0; 3],
            groups: [1; 3],
        },
    )?;
    fake.submit(list)?;
    Ok(())
}

#[test]
fn the_fake_rejects_all_five_planted_faults() -> Result<()> {
    let fake = Fake::default();
    let from = fake.make(Thing::Buffer {
        name: "source",
        size: 4,
        memory: Memory::Device,
    })?;
    let to = fake.make(Thing::Buffer {
        name: "answer",
        size: 4,
        memory: Memory::Readback,
    })?;
    let image = fake.make(Thing::Image {
        name: "picture",
        desc: ImageDesc::new(1, 1, crate::Format::Rgba8),
    })?;
    let upload = |to| Command::Upload {
        to,
        offset: 0,
        bytes: &[0; 4],
    };
    let copy = || Command::Copy {
        region: CopyRegion::Whole,
        from: &from,
        to: &to,
    };
    let run = |commands: Vec<Command<'_, usize>>| {
        let mut list = fake.begin()?;
        for command in commands {
            fake.record(&mut list, command)?;
        }
        fake.submit(list)
    };
    assert_eq!(run(vec![copy()]).unwrap_err().code, "fake.unfilled");
    assert_eq!(
        run(vec![upload(&from), copy()]).unwrap_err().code,
        "fake.missing_wait"
    );
    assert_eq!(
        run(vec![upload(&image)]).unwrap_err().code,
        "fake.wrong_use"
    );
    let done = run(vec![
        upload(&from),
        Command::Wait {
            on: &from,
            from: Use::Upload,
            to: Use::CopyFrom,
        },
        copy(),
    ])?;
    assert_eq!(fake.read(&to).unwrap_err().code, "fake.in_flight");
    fake.free(from);
    assert!(!matches!(
        lock(&fake.state).resources[from].kind,
        Kind::Freed
    ));
    assert_eq!(run(vec![copy()]).unwrap_err().code, "fake.freed");
    fake.complete(done.0);
    assert!(matches!(
        lock(&fake.state).resources[from].kind,
        Kind::Freed
    ));
    assert_eq!(fake.read(&to)?.len(), 4);

    let pipeline = fake.make_resource(Kind::Pipeline(vec![]), None);
    let geometry = DrawGeometry::Direct {
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    };
    let draws = [Draw {
        pipeline: &pipeline,
        inputs: &[],
        geometry,
    }];
    let colors = [ColorAttachment {
        image: &image,
        clear: Some(crate::ClearColor::Float([0.0; 4])),
        store: true,
    }];
    let drawn = run(vec![Command::Render {
        size: [1, 1],
        colors: &colors,
        depth: None,
        draws: &draws,
    }])?;
    let mut screen = fake.window();
    let other_loan = fake.window().lend((1, 1))?.unwrap();
    let loan = screen.lend((1, 1))?.unwrap();
    assert_eq!(
        screen.show(other_loan, &image, drawn.0).unwrap_err().code,
        "fake.image_loan"
    );
    assert!(screen.show(loan, &image, drawn.0)?);
    assert!(screen.lend((1, 1))?.is_some());
    Ok(())
}
