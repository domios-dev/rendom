use super::*;
use crate::{Error, TicketQueue, device::lock};
use rendom_shader::{Param, ParamKind};
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Clone)]
enum Kind {
    Buffer(Memory, usize),
    Image,
    Mesh([usize; 2]),
    Scene(Vec<usize>),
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
    written_at: Option<Ticket>,
    last_use: Option<Ticket>,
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
            (Kind::Image, Use::Color | Use::ShaderRead | Use::ShaderWrite | Use::CopyFrom) => true,
            (
                Kind::Mesh(_) | Kind::Scene(_),
                Use::BuildInput | Use::BuildOutput | Use::ShaderRead,
            ) => true,
            _ => false,
        }
    }
}

#[derive(Default)]
struct State {
    resources: Vec<Resource>,
    submitted: u64,
    done: u64,
    ready: BTreeSet<u64>,
}

#[derive(Default)]
struct Fake {
    queue: Arc<TicketQueue>,
    state: Arc<Mutex<State>>,
}

enum Action {
    Live(usize),
    Read(usize, Use),
    Write(usize, Use),
    Wait(usize, Use, Use),
    Stamp,
}

struct FakeScreen {
    queue: Arc<TicketQueue>,
    state: Arc<Mutex<State>>,
    next: u64,
    identity: u64,
    loan: Option<FakeLoan>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct FakeLoan(u64, u64);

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
) -> Result<()> {
    let mut supplied = vec![false; params.len()];
    for (slot, input) in inputs {
        let index = slot.index();
        let kind = params.get(index).ok_or_else(|| fault("fake.binding"))?.kind;
        if std::mem::replace(&mut supplied[index], true) {
            return Err(fault("fake.binding"));
        }
        match (kind, input) {
            (ParamKind::Buffer { writable: true, .. } | ParamKind::Image, Input::Resource(id)) => {
                actions.push(Action::Write(**id, Use::ShaderWrite));
            }
            (
                ParamKind::Buffer {
                    writable: false, ..
                }
                | ParamKind::Texture
                | ParamKind::Accel,
                Input::Resource(id),
            ) => {
                actions.push(Action::Read(**id, Use::ShaderRead));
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
        state.resources.push(Resource {
            kind,
            alive: true,
            writer,
            permit: vec![],
            written_at: None,
            last_use: None,
        });
        raw
    }

    fn complete(&self, ticket: Ticket) {
        let mut state = lock(&self.state);
        assert!(self.queue.at(state.submitted).includes(ticket));
        if ticket.number() > state.done {
            state.ready.insert(ticket.number());
        }
        loop {
            let next = state.done + 1;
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
        static NEXT_SCREEN: AtomicU64 = AtomicU64::new(1);
        FakeScreen {
            queue: self.queue.clone(),
            state: self.state.clone(),
            identity: NEXT_SCREEN.fetch_add(1, Ordering::Relaxed),
            next: 0,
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
            Thing::Instances { count, .. } => Kind::Buffer(Memory::Device, count as usize),
            Thing::Image { .. } => Kind::Image,
            Thing::Mesh {
                corners, indices, ..
            } => Kind::Mesh([*corners, *indices]),
            Thing::Scene { shapes, .. } => Kind::Scene(shapes.to_vec()),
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
        let raw = self.make_resource(
            Kind::Buffer(Memory::Device, shapes.len()),
            Some(Use::Upload),
        );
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
        match command {
            Command::Upload { to, .. } => actions.push(Action::Write(*to, Use::Upload)),
            Command::Build { to, instances } => {
                let inputs = match (&get(*to)?.kind, instances) {
                    (Kind::Mesh(inputs), None) => inputs.to_vec(),
                    (Kind::Scene(shapes), Some((instances, _))) => {
                        shapes.iter().copied().chain([*instances]).collect()
                    }
                    _ => return Err(fault("fake.wrong_use")),
                };
                actions.extend(
                    inputs
                        .into_iter()
                        .map(|id| Action::Read(id, Use::BuildInput)),
                );
                actions.push(Action::Write(*to, Use::BuildOutput));
            }
            Command::Dispatch { kernel, inputs, .. } => {
                let Kind::Kernel(uses) = &get(*kernel)?.kind else {
                    return Err(fault("fake.wrong_use"));
                };
                actions.push(Action::Live(*kernel));
                shader_actions(actions, uses, inputs)?;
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
                actions.push(Action::Live(*pipeline));
                shader_actions(actions, uses, inputs)?;
                actions.push(Action::Write(*color, Use::Color));
            }
            Command::CopyToBuffer { from, to } => {
                actions.push(Action::Read(*from, Use::CopyFrom));
                actions.push(Action::Write(*to, Use::CopyTo));
            }
            Command::Wait { on, from, to } => actions.push(Action::Wait(*on, from, to)),
            Command::Stamp => actions.push(Action::Stamp),
        }
        Ok(())
    }

    fn submit(&self, actions: Vec<Action>) -> Result<Self::Submitted> {
        let mut state = lock(&self.state);
        let ticket = self.queue.at(state.submitted + 1);
        let mut resources = state.resources.clone();
        let mut answers = Answers::default();
        for action in actions {
            let (id, usage, write) = match action {
                Action::Live(id) => {
                    resource(&resources, id)?;
                    resources[id].last_use = Some(ticket);
                    continue;
                }
                Action::Read(id, usage) => (id, usage, false),
                Action::Write(id, usage) => (id, usage, true),
                Action::Wait(id, from, to) => {
                    let r = resource(&resources, id)?;
                    if !r.supports(to) || r.writer != Some(from) {
                        return Err(fault("fake.wrong_use"));
                    }
                    resources[id].last_use = Some(ticket);
                    resources[id].permit.push(to);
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
            if !write && r.writer.is_none() {
                return Err(fault("fake.unfilled"));
            }
            if r.writer.is_some() && !r.permit.contains(&usage) {
                return Err(fault("fake.missing_wait"));
            }
            let r = &mut resources[id];
            r.last_use = Some(ticket);
            if write {
                r.writer = Some(usage);
                r.permit.clear();
                r.written_at = Some(ticket);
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
        if size.0 == 0 || size.1 == 0 || self.loan.is_some() {
            return Ok(None);
        }
        self.next += 1;
        self.loan = Some(FakeLoan(self.identity, self.next));
        Ok(self.loan)
    }

    fn show(&mut self, loan: FakeLoan, src: &usize, after: Ticket) -> Result<bool> {
        if self.loan != Some(loan) {
            return Err(fault("fake.image_loan"));
        }
        let state = lock(&self.state);
        let r = resource(&state.resources, *src)?;
        if !matches!(r.kind, Kind::Image) {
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
        self.loan = None;
        Ok(size.0 != 0 && size.1 != 0)
    }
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
    assert_eq!(
        screen.show(loan, &image, drawn.0).unwrap_err().code,
        "fake.image_loan"
    );
    Ok(())
}
