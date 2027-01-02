use super::*;
use crate::{Error, TicketQueue, device::lock};
use rendom_shader::{Param, ParamKind};
use std::collections::BTreeSet;
use std::ops::Range;
use std::sync::{Arc, Mutex, Weak};

#[path = "../../examples/seam/frame.rs"]
mod frame;

#[derive(Clone)]
enum Kind {
    Buffer(Memory, usize),
    Image(ImageDesc),
    Instances(u32),
    ShapeTable(Vec<usize>),
    Mesh([(usize, u64); 2]),
    Scene(Vec<usize>, u32),
    Kernel(Vec<Param>),
    Pipeline(Vec<Param>),
    Freed,
}

#[derive(Clone)]
struct Resource {
    kind: Kind,
    alive: bool,
    writer: Option<Use>,
    permit: Vec<Use>,
    readers: Vec<(Use, Vec<Use>)>,
    written_at: Option<Ticket>,
    last_use: Option<Ticket>,
    initialized: Vec<Range<u64>>,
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
                | Use::CopyFrom
                | Use::CopyTo,
            ) => true,
            (Kind::Image(_), Use::Color | Use::ShaderRead | Use::ShaderWrite | Use::CopyFrom) => {
                true
            }
            (
                Kind::Mesh(_) | Kind::Scene(..),
                Use::BuildInput | Use::BuildOutput | Use::ShaderRead,
            ) => true,
            (
                Kind::Instances(_),
                Use::BuildInput
                | Use::ShaderRead
                | Use::ShaderWrite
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

struct Fake {
    queue: Arc<TicketQueue>,
    state: Arc<Mutex<State>>,
}

enum Action {
    Live(usize),
    Read(usize, Use, Option<u64>),
    Write(usize, Use, Option<Range<u64>>),
    Wait(usize, Use, Use),
    Stamp,
}

struct FakeScreen {
    queue: Arc<TicketQueue>,
    state: Arc<Mutex<State>>,
    loan: Option<Weak<()>>,
}

struct FakeLoan(Arc<()>);

impl Default for Fake {
    fn default() -> Self {
        Self {
            queue: Arc::new(TicketQueue::new().expect("a fake queue number")),
            state: Arc::default(),
        }
    }
}

fn fault(code: &'static str) -> Error {
    Error::new(
        code,
        "The fake refused this resource operation",
        "Check the resources and their order.",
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
            (ParamKind::Buffer { writable, .. }, Input::Resource(id)) => {
                let r = resource(resources, **id)?;
                if !matches!(r.kind, Kind::Buffer(..) | Kind::Instances(_))
                    && (writable || !matches!(r.kind, Kind::ShapeTable(_)))
                {
                    return Err(fault("fake.wrong_use"));
                }
                actions.push(if writable {
                    Action::Write(**id, Use::ShaderWrite, None)
                } else {
                    Action::Read(**id, Use::ShaderRead, None)
                });
            }
            (ParamKind::Image | ParamKind::Texture, Input::Resource(id)) => {
                if !matches!(resource(resources, **id)?.kind, Kind::Image(_)) {
                    return Err(fault("fake.wrong_use"));
                }
                actions.push(if kind == ParamKind::Image {
                    Action::Write(**id, Use::ShaderWrite, None)
                } else {
                    Action::Read(**id, Use::ShaderRead, None)
                });
            }
            (ParamKind::Accel, Input::Resource(id)) => {
                if !matches!(
                    resource(resources, **id)?.kind,
                    Kind::Mesh(_) | Kind::Scene(..)
                ) {
                    return Err(fault("fake.wrong_use"));
                }
                actions.push(Action::Read(**id, Use::ShaderRead, None));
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
            alive: true,
            writer,
            permit: vec![],
            readers: vec![],
            written_at: None,
            last_use: None,
            initialized: vec![],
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
                ..
            } => Kind::Mesh([
                (*corners, u64::from(corner_count) * 12),
                (*indices, u64::from(triangles) * 12),
            ]),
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
            if !matches!(resource(&state.resources, shape)?.kind, Kind::Mesh(_)) {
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
                    (Kind::Mesh(inputs), None) => recorded.extend(
                        inputs
                            .iter()
                            .map(|&(id, bytes)| Action::Read(id, Use::BuildInput, Some(bytes))),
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
                            Some(u64::from(count) * 64),
                        ));
                    }
                    _ => return Err(fault("fake.wrong_use")),
                }
                recorded.push(Action::Write(*to, Use::BuildOutput, None));
            }
            Command::Dispatch { kernel, inputs, .. } => {
                let Kind::Kernel(uses) = &get(*kernel)?.kind else {
                    return Err(fault("fake.wrong_use"));
                };
                recorded.push(Action::Live(*kernel));
                shader_actions(&mut recorded, uses, inputs, &state.resources)?;
            }
            Command::Draw {
                pipeline,
                inputs,
                color,
                ..
            } => {
                let Kind::Pipeline(uses) = &get(*pipeline)?.kind else {
                    return Err(fault("fake.wrong_use"));
                };
                recorded.push(Action::Live(*pipeline));
                shader_actions(&mut recorded, uses, inputs, &state.resources)?;
                recorded.push(Action::Write(*color, Use::Color, None));
            }
            Command::CopyToBuffer { from, to } => {
                if from == to {
                    return Err(fault("fake.wrong_use"));
                }
                let target = get(*to)?;
                if !matches!(target.kind, Kind::Buffer(..) | Kind::Instances(_)) {
                    return Err(fault("fake.wrong_use"));
                }
                let target_bytes = target.byte_len().unwrap();
                let source = get(*from)?;
                let copy_bytes = match source.kind {
                    Kind::Image(desc) if desc.bytes() <= target_bytes => desc.bytes(),
                    Kind::Image(_) => return Err(fault("fake.range")),
                    Kind::Buffer(..) | Kind::Instances(_) => {
                        source.byte_len().unwrap().min(target_bytes)
                    }
                    _ => return Err(fault("fake.wrong_use")),
                };
                recorded.push(Action::Read(*from, Use::CopyFrom, Some(copy_bytes)));
                recorded.push(Action::Write(*to, Use::CopyTo, Some(0..copy_bytes)));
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
            let (id, usage, write, read_bytes, written_range) = match action {
                Action::Live(id) => {
                    resource(&resources, id)?;
                    resources[id].last_use = Some(ticket);
                    continue;
                }
                Action::Read(id, usage, bytes) => (id, usage, false, bytes, None),
                Action::Write(id, usage, range) => (id, usage, true, None, range),
                Action::Wait(id, from, to) => {
                    let r = resource(&resources, id)?;
                    if r.writer.is_none() {
                        return Err(fault("fake.unfilled"));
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
            if !write {
                if let Some(bytes) = r.byte_len() {
                    let end = read_bytes.unwrap_or(bytes);
                    if end > 0
                        && !r
                            .initialized
                            .iter()
                            .any(|range| range.start == 0 && range.end >= end)
                    {
                        return Err(fault("fake.unfilled"));
                    }
                } else if r.writer.is_none() {
                    return Err(fault("fake.unfilled"));
                }
            }
            if (r.writer.is_some() && !r.permit.contains(&usage))
                || (write && r.readers.iter().any(|(_, permit)| !permit.contains(&usage)))
            {
                return Err(fault("fake.missing_wait"));
            }
            let r = &mut resources[id];
            r.last_use = Some(ticket);
            if write {
                if let Some(range) = written_range.or_else(|| r.byte_len().map(|size| 0..size)) {
                    r.fill(range);
                }
                r.writer = Some(usage);
                r.permit.clear();
                r.readers.clear();
                r.written_at = Some(ticket);
            } else if let Some((_, permit)) = r.readers.iter_mut().find(|(use_, _)| *use_ == usage) {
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
        let ticket = r.written_at.ok_or_else(|| fault("fake.unfilled"))?;
        if !self.queue.at(state.done).includes(ticket) {
            return Err(fault("fake.in_flight"));
        }
        if !r
            .initialized
            .iter()
            .any(|range| range.start == 0 && range.end as usize >= bytes)
        {
            return Err(fault("fake.unfilled"));
        }
        Ok(vec![0; bytes])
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

    fn show(&mut self, loan: FakeLoan, src: &usize, after: Ticket) -> Result<bool> {
        if !self
            .loan
            .as_ref()
            .is_some_and(|held| held.as_ptr() == Arc::as_ptr(&loan.0))
        {
            return Err(fault("fake.image_loan"));
        }
        let state = lock(&self.state);
        let r = resource(&state.resources, *src)?;
        if !matches!(r.kind, Kind::Image(_)) {
            return Err(fault("fake.wrong_use"));
        }
        let written = r.written_at.ok_or_else(|| fault("fake.unfilled"))?;
        if !self.queue.at(state.submitted).includes(after) || !after.includes(written) {
            return Err(fault("fake.missing_wait"));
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
        Command::CopyToBuffer {
            from: &from,
            to: &to,
        },
    )?;
    assert_eq!(fake.submit(list).unwrap_err().code, "fake.unfilled");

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
    fake.record(
        &mut list,
        Command::CopyToBuffer {
            from: &from,
            to: &to,
        },
    )?;
    assert_eq!(fake.submit(list).unwrap_err().code, "fake.unfilled");

    let mut list = fake.begin()?;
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
        Command::CopyToBuffer {
            from: &source,
            to: &answer,
        },
    ])?.0;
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
    ])?.0;
    assert_eq!(overwrite.number(), reader.number() + 1);
    assert!(!fake.done()?.includes(reader));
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
                (params, Input::Constants(&[0; 4])),
            ],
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
    let copy = || Command::CopyToBuffer {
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
    let drawn = run(vec![Command::Draw {
        pipeline: &pipeline,
        inputs: &[],
        color: &image,
        size: [1, 1],
        vertices: 3,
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
