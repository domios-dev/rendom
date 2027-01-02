use crate::costs::{Costs, Size, plan};
use crate::graph::{BufferSize, Graph, Id, Input, Readback, RenderGeometry, Resource, Work};
use rendom_gpu::backend::{Backend, Command, ConstantBytes, CopyRegion, Draw, Input as BackendInput, Raw, Slot};
use rendom_gpu::{
    Binding, Buffer, BufferRequest, Bytes, ColorAttachment, Commands, DepthAttachment, Device,
    DrawGeometry, Error, Image, Memory, Result, Speed, Submission,
};
use serde::Serialize;
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// How work is cut and paced. The picture never depends on it.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Pace {
    /// How long one submission should take on the card.
    pub target_ms: f64,
    /// How many submissions may wait on the card.
    pub depth: usize,
    /// The largest share of the card's time to use, 0 to 1.
    pub share: f64,
    /// How many frames may be under way before `start` waits.
    pub frames: usize,
}

impl From<Speed> for Pace {
    fn from(s: Speed) -> Pace {
        match s {
            // far below the 2 s after which Windows takes the card away
            Speed::Full => Pace {
                target_ms: 200.0,
                depth: 4,
                share: 1.0,
                frames: 2,
            },
            // 4 ms: measured by the probes, single submissions become up to three times as long as planned
            Speed::Gentle => Pace {
                target_ms: 4.0,
                depth: 2,
                share: 0.85,
                frames: 2,
            },
        }
    }
}

/// The time of all passes of one name in a frame.
#[derive(Clone, Debug, Serialize)]
pub struct PassTime {
    pub name: String,
    pub ms: f64,
    /// How often the pass was declared, for instance once for each time sample.
    pub runs: u32,
    /// Into how many parts these were cut.
    pub parts: u32,
}

/// What a finished frame has cost.
#[derive(Clone, Debug, Serialize)]
pub struct Report {
    pub frame: String,
    /// The passes in the order of their first run.
    pub passes: Vec<PassTime>,
    /// The time the card worked for this frame.
    pub gpu_ms: f64,
    /// From the first to the last moment on the card's clock, pauses included.
    pub span_ms: f64,
    /// From `start` to the end on the clock of this machine.
    pub wall_ms: f64,
    pub submissions: u32,
    pub longest_submission_ms: f64,
    /// How often the runner waited until the card was empty, to see what a pass costs that it knows nothing of. Only
    /// the first frames with a new pass should do that.
    pub stops: u32,
    /// Passes left out because nobody needed their result.
    pub skipped: Vec<String>,
}

/// A frame that has reached its end without an error. Only from here pixels can be had.
pub struct Finished {
    pub report: Report,
    graph: u32,
    /// The memory of each readback, and how many bytes of it were asked for.
    readbacks: Vec<(Bytes, usize)>,
}

/// A frame that is being drawn.
#[must_use = "only Runner::finish says whether the frame is good"]
pub struct Frame {
    graph: u32,
    serial: u64,
    record: Arc<Mutex<Record>>,
}

struct Record {
    /// Why this frame has no picture.
    failed: Option<Error>,
    report: Report,
    start: Instant,
    ticks: Option<(u64, u64)>,
    left: usize,
    /// Exact sizes; the number of the frame lies behind, at [`mark_at`].
    readbacks: Vec<(Buffer, u64)>,
    slots: Vec<usize>,
}

/// One piece of a pass inside a submission.
struct Part {
    pass: usize,
    key: String,
    size: Size,
    /// Which of its slices.
    slices: Range<usize>,
}

struct Flight {
    submission: Arc<Submission>,
    parts: Vec<Part>,
    planned: f64,
    record: Arc<Mutex<Record>>,
    what: String,
}

/// What passes have cost, see [`Runner::experience`].
#[derive(Clone)]
pub struct Experience(Costs);

/// Draws graphs on the card, one after the other.
pub struct Runner {
    gpu: Device,
    pace: Pace,
    costs: Costs,
    flying: VecDeque<Flight>,
    buffers: Vec<(Buffer, u64)>,
    images: Vec<(Image, u64)>,
    readbacks: Vec<(Buffer, u64)>,
    serial: u64,
    /// When the next submission may start without passing the share.
    free_at: Instant,
}

/// What a resource of the graph is on the card.
#[derive(Clone)]
enum Real {
    None,
    Buffer(Buffer),
    Image(Image),
    Accel(rendom_gpu::Accel),
}

enum Bound<'a> {
    Resource(Raw),
    Constants(&'a Arc<[u8]>),
    Sampler(rendom_gpu::Filter),
}

impl Bound<'_> {
    fn input(&self) -> BackendInput<'_, Raw> {
        match self {
            Self::Resource(resource) => BackendInput::Resource(resource),
            Self::Constants(bytes) => BackendInput::Constants(ConstantBytes::Shared(bytes)),
            Self::Sampler(filter) => BackendInput::Sampler(*filter),
        }
    }
}

/// Frames after which unused room is given back.
const FORGET: u64 = 8;

impl Runner {
    /// Full speed or gentle, as the device was opened.
    pub fn new(gpu: &Device) -> Runner {
        Runner {
            gpu: gpu.clone(),
            pace: gpu.speed().into(),
            costs: Costs::default(),
            flying: VecDeque::new(),
            buffers: vec![],
            images: vec![],
            readbacks: vec![],
            serial: 0,
            free_at: Instant::now(),
        }
    }

    pub fn pace(&self) -> Pace {
        self.pace
    }

    fn bind<'a>(
        &self,
        g: &Graph,
        layout: &rendom_shader::Layout,
        inputs: &'a [(String, Input)],
        real: &[Real],
    ) -> Result<Vec<(Slot, Bound<'a>)>> {
        layout.params.iter().enumerate().filter_map(|(index, param)| {
            inputs.iter().find(|(name, _)| *name == param.name)
                .map(|(_, input)| (Slot::from_index(index), input))
        }).map(|(slot, input)| {
            let value = match input {
                Input::Value(Binding::Buffer(b)) => Bound::Resource(Raw::from(b)),
                Input::Value(Binding::Image(i)) => Bound::Resource(Raw::from(i)),
                Input::Value(Binding::Accel(a)) => Bound::Resource(Raw::from(a)),
                Input::Value(Binding::Constants(bytes)) => Bound::Constants(bytes),
                Input::Value(Binding::Sampler(filter)) => Bound::Sampler(*filter),
                Input::Resource(id) => Bound::Resource(match &real[id.index as usize] {
                    Real::Buffer(b) => Raw::from(b),
                    Real::Image(i) => Raw::from(i),
                    Real::Accel(a) => Raw::from(a),
                    Real::None => return Err(kind_error(g, *id)),
                }),
            };
            Ok((slot, value))
        }).collect()
    }
    /// Another way of cutting, from the next frame on.
    pub fn set_pace(&mut self, p: Pace) {
        self.pace = p;
    }

    /// Room on the card that temporary things share.
    pub fn temporary_bytes(&self) -> u64 {
        let buffers: u64 = self.buffers.iter().map(|b| b.0.size()).sum();
        let images: u64 = self.images.iter().map(|i| i.0.desc().bytes()).sum();
        buffers + images
    }

    /// For how many passes and sizes the runner remembers what they cost. Stays small however long it runs.
    pub fn known(&self) -> usize {
        self.costs.len()
    }

    /// What this runner has learned, for the runner of another film or of the same one after a change.
    pub fn experience(&self) -> Experience {
        Experience(self.costs.clone())
    }

    /// Takes over what another one has learned. Without it each pass goes to the card alone the first time, and waits
    /// there behind the work of everybody else.
    pub fn know(&mut self, experience: Experience) {
        self.costs = experience.0.for_another();
    }

    /// Draws a frame and waits for it.
    pub fn run(&mut self, g: Graph) -> Result<Finished> {
        let f = self.start(g)?;
        self.finish(f)
    }

    /// Hands a frame to the card. Returns when everything is handed over, not when it is drawn: prepare or start the
    /// next frame meanwhile, and [`Runner::finish`] this one when it is wanted.
    pub fn start(&mut self, g: Graph) -> Result<Frame> {
        Ok(self
            .start_with_checkpoints(g, |_| true)?
            .expect("no checkpoint cancelled"))
    }

    /// Sends the graph in pieces and calls `observe` after the card completes each checkpoint.
    /// Returning false from the observer discards the remaining work.
    pub fn start_with_checkpoints(
        &mut self,
        mut g: Graph,
        mut observe: impl FnMut(usize) -> bool,
    ) -> Result<Option<Frame>> {
        let _phase = crate::start_trace::scope(crate::start_trace::Phase::Recording);
        let start = Instant::now();
        let live = g.check().map_err(|mut e| {
            e.message = format!("{}: {}", g.name, e.message);
            e
        })?;
        self.collect(false)?;
        while self.frames_under_way() >= self.pace.frames.max(1) {
            self.settle()?;
        }
        self.serial += 1;
        self.buffers.retain(|(_, used)| self.serial - used < FORGET);
        self.images.retain(|(_, used)| self.serial - used < FORGET);
        self.readbacks
            .retain(|(b, used)| b.is_shared() || self.serial - used < FORGET);

        let mut report = Report {
            frame: g.name.clone(),
            passes: vec![],
            gpu_ms: 0.0,
            span_ms: 0.0,
            wall_ms: 0.0,
            submissions: 0,
            longest_submission_ms: 0.0,
            stops: 0,
            skipped: vec![],
        };
        let mut slots = vec![];
        for (p, l) in g.passes.iter().zip(&live) {
            if !l {
                report.skipped.push(p.name.clone());
                slots.push(usize::MAX);
                continue;
            }
            let i = report
                .passes
                .iter()
                .position(|t| t.name == p.name)
                .unwrap_or_else(|| {
                    report.passes.push(PassTime {
                        name: p.name.clone(),
                        ms: 0.0,
                        runs: 0,
                        parts: 0,
                    });
                    report.passes.len() - 1
                });
            report.passes[i].runs += 1;
            slots.push(i);
        }
        let record = Arc::new(Mutex::new(Record {
            failed: None,
            report,
            start,
            ticks: None,
            left: 0,
            readbacks: vec![],
            slots,
        }));
        let mut list = List {
            commands: None,
            parts: vec![],
            planned: 0.0,
        };
        let done = self.record(&g, &live, &record, &mut list, &mut observe);
        // also after an error: what was recorded must reach the card, later work counts on it
        let sent = self.send(&mut list, &record);
        let complete = done
            .and_then(|complete| sent.map(|()| complete))
            .map_err(|mut e| {
                e.message = format!("{}: {}", g.name, e.message);
                e
            })?;
        Ok(complete.then_some(Frame {
            graph: g.id,
            serial: self.serial,
            record,
        }))
    }

    fn frames_under_way(&self) -> usize {
        let mut n = 0;
        let mut last: Option<&Arc<Mutex<Record>>> = None;
        for f in &self.flying {
            if !last.is_some_and(|l| Arc::ptr_eq(l, &f.record)) {
                n += 1;
            }
            last = Some(&f.record);
        }
        n
    }

    /// Is the frame drawn, so that [`Runner::finish`] will not wait?
    pub fn is_ready(&mut self, f: &Frame) -> Result<bool> {
        self.collect(false)?;
        Ok(lock(&f.record).left == 0)
    }

    /// Waits for a frame. An error means there is no picture: a lost device, a broken rule, a copy that never arrived.
    pub fn finish(&mut self, f: Frame) -> Result<Finished> {
        loop {
            let (left, failed) = {
                let r = lock(&f.record);
                (r.left, r.failed.clone())
            };
            if let Some(e) = failed {
                return Err(e);
            }
            if left == 0 {
                break;
            }
            self.settle()?;
        }
        self.gpu.check()?;
        let r = &mut *lock(&f.record);
        let mut readbacks = vec![];
        for (b, size) in std::mem::take(&mut r.readbacks) {
            // the card writes the number of the frame behind the pixels, after them
            let bytes = self.gpu.read(&Raw::from(&b))?;
            if bytes[mark_at(size) as usize..][..8] != f.serial.to_le_bytes() {
                return Err(Error::new(
                    "gpu.frame_incomplete",
                    format!(
                        "{}: the pixels in '{}' are not those of this frame",
                        r.report.frame,
                        b.name()
                    ),
                    "Draw the frame again. If it happens twice, run with RENDOM_VALIDATION=1 and report it: this must never happen.",
                ));
            }
            readbacks.push((bytes, size as usize));
        }
        if let Some((a, b)) = r.ticks {
            r.report.span_ms = (b - a) as f64 * self.gpu.tick_ms();
        }
        Ok(Finished {
            report: r.report.clone(),
            graph: f.graph,
            readbacks,
        })
    }

    /// Takes in what the card has finished; waits for everything when `all`.
    fn collect(&mut self, all: bool) -> Result<()> {
        while let Some(f) = self.flying.front() {
            if !all && !self.gpu.is_done(&f.submission)? {
                break;
            }
            self.settle()?;
        }
        Ok(())
    }

    /// Waits for the oldest submission, books its time and learns from it.
    fn settle(&mut self) -> Result<()> {
        let Some(f) = self.flying.pop_front() else {
            return Ok(());
        };
        let ticks = {
            let _phase = crate::start_trace::scope(crate::start_trace::Phase::CardWait);
            self.gpu.wait(&f.submission, &f.what)
        }.inspect_err(|e| {
            lock(&f.record).failed = Some(e.clone());
        })?;
        let ms = |a: u64, b: u64| b.saturating_sub(a) as f64 * self.gpu.tick_ms();
        let (first, last) = (ticks[0], ticks[ticks.len() - 1]);
        let r = &mut *lock(&f.record);
        let whole = ms(first, last);
        for (i, p) in f.parts.iter().enumerate() {
            let t = ms(ticks[i], ticks[i + 1]);
            let pass = &mut r.report.passes[r.slots[p.pass]];
            pass.ms += t;
            pass.parts += 1;
            self.costs.learn(&p.key, p.size, p.slices.clone(), t);
        }
        r.report.gpu_ms += whole;
        r.report.submissions += 1;
        r.report.longest_submission_ms = r.report.longest_submission_ms.max(whole);
        r.ticks = Some((r.ticks.map_or(first, |t| t.0), last));
        r.left -= 1;
        r.report.wall_ms = r.start.elapsed().as_secs_f64() * 1e3;
        // the plan may have been wrong: pay the difference
        self.free_at += Duration::from_secs_f64(
            (whole - f.planned).max(0.0) * 1e-3 / self.pace.share.clamp(0.01, 1.0),
        );
        Ok(())
    }

    fn send(&mut self, list: &mut List, record: &Arc<Mutex<Record>>) -> Result<()> {
        let Some(c) = list.commands.take() else {
            return Ok(());
        };
        while self.flying.len() >= self.pace.depth.max(1) {
            self.settle()?;
        }
        let share = self.pace.share.clamp(0.01, 1.0);
        if share < 1.0 {
            let _phase = crate::start_trace::scope(crate::start_trace::Phase::Pace);
            // work already on the card may run on, so start a little before the time
            let ahead = Duration::from_secs_f64(self.pace.target_ms * 1e-3);
            std::thread::sleep(
                self.free_at
                    .saturating_duration_since(Instant::now() + ahead),
            );
        }
        self.free_at =
            self.free_at.max(Instant::now()) + Duration::from_secs_f64(list.planned * 1e-3 / share);
        let r = lock(record);
        let names: Vec<&str> = list
            .parts
            .iter()
            .map(|p| r.report.passes[r.slots[p.pass]].name.as_str())
            .collect();
        let mut names: Vec<&str> = names.into_iter().take(6).collect();
        names.dedup();
        let what = format!("draw '{}' ({})", r.report.frame, names.join(", "));
        drop(r);
        let submission = {
            let _phase = crate::start_trace::scope(crate::start_trace::Phase::Submit);
            Backend::submit(&self.gpu, c)?
        };
        lock(record).left += 1;
        self.flying.push_back(Flight {
            submission,
            parts: std::mem::take(&mut list.parts),
            planned: std::mem::take(&mut list.planned),
            record: record.clone(),
            what,
        });
        Ok(())
    }

    fn record(
        &mut self,
        g: &Graph,
        live: &[bool],
        record: &Arc<Mutex<Record>>,
        list: &mut List,
        observe: &mut impl FnMut(usize) -> bool,
    ) -> Result<bool> {
        // which pass touches a temporary thing first and last
        let mut span: Vec<Option<(usize, usize)>> = vec![None; g.resources.len()];
        for (i, p) in g.passes.iter().enumerate().filter(|(i, _)| live[*i]) {
            for (id, _) in &p.uses {
                let s = &mut span[id.index as usize];
                *s = Some((s.map_or(i, |s| s.0), i));
            }
        }
        let mut real: Vec<Real> = g
            .resources
            .iter()
            .map(|r| match r {
                Resource::Buffer(b) => Real::Buffer(b.clone()),
                Resource::Image(i) => Real::Image(i.clone()),
                Resource::Accel(a) => Real::Accel(a.clone()),
                _ => Real::None,
            })
            .collect();
        let (mut free_buffers, mut free_images): (Vec<Buffer>, Vec<Image>) = (
            self.buffers.iter().map(|b| b.0.clone()).collect(),
            self.images.iter().map(|i| i.0.clone()).collect(),
        );

        let mut checkpoints = g.checkpoints.iter().enumerate().peekable();
        for (i, p) in g.passes.iter().enumerate() {
            if live[i] {
                // an error of the card itself has no line; everything else belongs to the pass
                let here = |e: Error| {
                    if e.code == "gpu.device_lost" {
                        e
                    } else {
                        e.at(p.place)
                    }
                };
                for (id, _) in &p.uses {
                    let at = id.index as usize;
                    if span[at].is_some_and(|s| s.0 == i) {
                        match &g.resources[at] {
                            Resource::TempBuffer { name, size } => {
                                real[at] = Real::Buffer(
                                    self.temp_buffer(&mut free_buffers, name, *size)
                                        .map_err(here)?,
                                )
                            }
                            Resource::TempImage { name, desc } => {
                                real[at] = Real::Image(
                                    self.temp_image(&mut free_images, name, *desc)
                                        .map_err(here)?,
                                )
                            }
                            _ => {}
                        }
                    }
                }
                if self.gpu.has_validation() {
                    self.spoil(g, i, &span, &real, list)?;
                }
                self.pass(g, i, &real, record, list).map_err(here)?;
                for (id, _) in &p.uses {
                    let at = id.index as usize;
                    if g.resources[at].is_temporary() && span[at].is_some_and(|s| s.1 == i) {
                        match std::mem::replace(&mut real[at], Real::None) {
                            Real::Buffer(b) => free_buffers.push(b),
                            Real::Image(i) => free_images.push(i),
                            _ => {}
                        }
                    }
                }
            }
            while let Some(&(checkpoint, &pass)) = checkpoints.peek() {
                if pass != i {
                    break;
                }
                checkpoints.next();
                self.send(list, record)?;
                loop {
                    let (left, failed) = {
                        let current = lock(record);
                        (current.left, current.failed.clone())
                    };
                    if let Some(error) = failed {
                        return Err(error);
                    }
                    if left == 0 {
                        break;
                    }
                    self.settle()?;
                }
                if !observe(checkpoint) {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// Room of a temporary thing is shared: the barriers know who used it last, also over the border of frames.
    fn temp_buffer(&mut self, free: &mut Vec<Buffer>, name: &str, size: BufferSize) -> Result<Buffer> {
        let request = match size {
            BufferSize::Bytes(bytes) => BufferRequest::Bytes(bytes),
            BufferSize::Instances(count) => BufferRequest::Instances(count),
        };
        let b = match free.iter().position(|b| self.gpu.can_reuse_buffer(b, request)) {
            Some(i) => free.swap_remove(i),
            None => {
                let b = match size {
                    BufferSize::Bytes(bytes) => self.gpu.buffer(name, bytes, Memory::Device)?,
                    BufferSize::Instances(count) => self.gpu.instance_buffer(name, count)?,
                };
                self.buffers.push((b.clone(), 0));
                b
            }
        };
        self.buffers
            .iter_mut()
            .filter(|(o, _)| o.is(&b))
            .for_each(|o| o.1 = self.serial);
        b.forget();
        Ok(b)
    }
    fn temp_image(
        &mut self,
        free: &mut Vec<Image>,
        name: &str,
        desc: rendom_gpu::ImageDesc,
    ) -> Result<Image> {
        let i = match free.iter().position(|i| i.desc() == desc) {
            Some(i) => free.swap_remove(i),
            None => {
                let i = self.gpu.image(name, desc)?;
                self.images.push((i.clone(), 0));
                i
            }
        };
        self.images
            .iter_mut()
            .filter(|(o, _)| o.is(&i))
            .for_each(|o| o.1 = self.serial);
        i.forget();
        Ok(i)
    }

    /// Under validation, temporary things start as not-a-number: a pass that says `write` but leaves pixels out shows
    /// up at once, instead of now and then showing what another pass left there.
    fn spoil(
        &mut self,
        g: &Graph,
        pass: usize,
        span: &[Option<(usize, usize)>],
        real: &[Real],
        list: &mut List,
    ) -> Result<()> {
        for (id, _) in &g.passes[pass].uses {
            let at = id.index as usize;
            if !g.resources[at].is_temporary() || span[at].is_none_or(|s| s.0 != pass) {
                continue;
            }
            let c = list.open(&self.gpu)?;
            match &real[at] {
                Real::Buffer(b) => self.gpu.record(c, Command::Fill {
                    to: &Raw::from(b), value: f32::NAN.to_bits(),
                })?,
                Real::Image(i) if i.desc().samples <= 1 && !i.desc().format.is_depth() =>
                    self.gpu.record(c, Command::Clear { to: &Raw::from(i), color: [f32::NAN; 4] })?,
                _ => {}
            }
        }
        Ok(())
    }

    /// Puts one pass into the lists, cut where the target is reached.
    fn pass(
        &mut self,
        g: &Graph,
        index: usize,
        real: &[Real],
        record: &Arc<Mutex<Record>>,
        list: &mut List,
    ) -> Result<()> {
        let p = &g.passes[index];
        let (key, size) = match &p.work {
            Work::Dispatch {
                kernel,
                groups,
                whole,
                ..
            } => (
                format!("{} {}", p.name, kernel.hash()),
                Size {
                    groups: *groups,
                    whole: *whole,
                },
            ),
            _ => (
                p.name.clone(),
                Size {
                    groups: [1; 3],
                    whole: true,
                },
            ),
        };
        let (axis, units, slices) = (size.axis(), size.units(), size.slices());
        let edge = |s: usize| (s as u64 * units as u64 / slices as u64) as u32;
        let mut at = 0;
        while at < slices {
            if list.commands.as_ref().is_some_and(|c| !c.has_stamps(2)) {
                self.send(list, record)?;
            }
            let (count, ms, sure) = plan(
                &self.costs.of(&key, size),
                at,
                self.pace.target_ms - list.planned,
                list.planned == 0.0,
            );
            if count == 0 {
                self.send(list, record)?;
                continue;
            }
            let c = list.open(&self.gpu)?;
            match &p.work {
                Work::Dispatch {
                    kernel,
                    inputs,
                    groups,
                    whole,
                } => {
                    let bound = self.bind(g, kernel.layout(), inputs, real)?;
                    let kernel = Raw::from(kernel);
                    let inputs: Vec<_> = bound.iter().map(|(slot, value)| (*slot, value.input())).collect();
                    let (mut from, mut n) = ([0; 3], *groups);
                    if !whole {
                        from[axis] = edge(at);
                        n[axis] = edge(at + count) - edge(at);
                    }
                    self.gpu.record(c, Command::Dispatch { kernel: &kernel, inputs: &inputs, from, groups: n })?;
                }
                work => self.simple(g, work, real, record, c)?,
            }
            self.gpu.record(c, Command::Stamp)?;
            list.parts.push(Part {
                pass: index,
                key: key.clone(),
                size,
                slices: at..at + count,
            });
            list.planned += ms;
            at += count;
            if !sure {
                // nothing is known of this pass: look at the first bit before handing out more
                self.send(list, record)?;
                self.collect(true)?;
                lock(record).report.stops += 1;
            }
        }
        Ok(())
    }

    fn simple(
        &mut self,
        g: &Graph,
        work: &Work,
        real: &[Real],
        record: &Arc<Mutex<Record>>,
        c: &mut Commands,
    ) -> Result<()> {
        let buffer = |id: Id| {
            if let Real::Buffer(b) = &real[id.index as usize] {
                Ok(b)
            } else {
                Err(kind_error(g, id))
            }
        };
        match work {
            Work::Dispatch { .. } => {}
            Work::DispatchIndirect {
                kernel,
                inputs,
                indirect_buffer,
                offset,
            } => {
                let bound = self.bind(g, kernel.layout(), inputs, real)?;
                let kernel = Raw::from(kernel);
                let inputs: Vec<_> = bound.iter().map(|(slot, value)| (*slot, value.input())).collect();
                self.gpu.record(c, Command::DispatchIndirect {
                    kernel: &kernel, inputs: &inputs, arguments: &Raw::from(buffer(*indirect_buffer)?), offset: *offset,
                })?;
            }
            Work::Render {
                width,
                height,
                colors,
                depth,
                draws,
            } => {
                let image = |id: Id| {
                    if let Real::Image(i) = &real[id.index as usize] {
                        Ok(Raw::from(i))
                    } else {
                        Err(kind_error(g, id))
                    }
                };
                let color_images = colors.iter().map(|c| image(c.image)).collect::<Result<Vec<_>>>()?;
                let color_atts: Vec<_> = colors.iter().zip(&color_images).map(|(c, image)| {
                    ColorAttachment { image, clear: c.clear, store: c.store }
                }).collect();
                let depth_image = depth.as_ref().map(|d| image(d.image)).transpose()?;
                let depth_att = depth.as_ref().zip(depth_image.as_ref()).map(|(d, image)| {
                    DepthAttachment { image, clear: d.clear, store: d.store }
                });
                let prepared = draws.iter().map(|d| {
                        let pipeline = Raw::from(&d.pipeline);
                        let bound = self.bind(g, d.pipeline.layout(), &d.inputs, real)?;
                        let geometry = match &d.geometry {
                            RenderGeometry::Indexed {
                                index_buffer,
                                index_offset,
                                index_count,
                                vertex_offset,
                                instance_count,
                                first_instance,
                            } => DrawGeometry::Indexed {
                                index_buffer: Raw::from(buffer(*index_buffer)?),
                                index_offset: *index_offset,
                                index_count: *index_count,
                                vertex_offset: *vertex_offset,
                                instance_count: *instance_count,
                                first_instance: *first_instance,
                            },
                            RenderGeometry::IndexedIndirect {
                                index_buffer,
                                indirect_buffer,
                                offset,
                                draw_count,
                                stride,
                            } => DrawGeometry::IndexedIndirect {
                                index_buffer: Raw::from(buffer(*index_buffer)?),
                                indirect_buffer: Raw::from(buffer(*indirect_buffer)?),
                                offset: *offset,
                                draw_count: *draw_count,
                                stride: *stride,
                            },
                            RenderGeometry::Indirect {
                                indirect_buffer,
                                offset,
                                draw_count,
                                stride,
                            } => DrawGeometry::Indirect {
                                indirect_buffer: Raw::from(buffer(*indirect_buffer)?),
                                offset: *offset,
                                draw_count: *draw_count,
                                stride: *stride,
                            },
                            RenderGeometry::Direct {
                                vertex_count,
                                instance_count,
                                first_vertex,
                                first_instance,
                            } => DrawGeometry::Direct {
                                vertex_count: *vertex_count,
                                instance_count: *instance_count,
                                first_vertex: *first_vertex,
                                first_instance: *first_instance,
                            },
                        };
                        Ok((pipeline, bound, geometry))
                }).collect::<Result<Vec<_>>>()?;
                let inputs: Vec<Vec<_>> = prepared.iter().map(|(_, bound, _)| {
                    bound.iter().map(|(slot, value)| (*slot, value.input())).collect()
                }).collect();
                let draws: Vec<_> = prepared.iter().zip(&inputs).map(|((pipeline, _, geometry), inputs)| {
                    Draw { pipeline, inputs, geometry }
                }).collect();
                self.gpu.record(c, Command::Render {
                    size: [*width, *height], colors: &color_atts, depth: depth_att.as_ref(), draws: &draws,
                })?;
            }
            Work::Build { accel, instances } => {
                let Real::Accel(a) = &real[accel.index as usize] else {
                    return Err(kind_error(g, *accel));
                };
                let instances = instances
                    .map(|(b, n)| buffer(b).map(|b| (Raw::from(b), n)))
                    .transpose()?;
                self.gpu.record(c, Command::Build {
                    to: &Raw::from(a),
                    instances: instances.as_ref().map(|(buffer, count)| (buffer, *count)),
                })?;
            }
            Work::Refit { accel } => {
                let Real::Accel(a) = &real[accel.index as usize] else {
                    return Err(kind_error(g, *accel));
                };
                self.gpu.record(c, Command::Refit { mesh: &Raw::from(a) })?;
            }
            Work::Fill { buffer: b, value } => self.gpu.record(c, Command::Fill {
                to: &Raw::from(buffer(*b)?), value: *value,
            })?,
            Work::Clear { image, colour } => {
                let Real::Image(i) = &real[image.index as usize] else {
                    return Err(kind_error(g, *image));
                };
                self.gpu.record(c, Command::Clear { to: &Raw::from(i), color: *colour })?;
            }
            Work::Upload { buffer: b, bytes } => {
                let _phase = crate::start_trace::scope(crate::start_trace::Phase::Upload);
                self.gpu.record(c, Command::Upload {
                    to: &Raw::from(buffer(*b)?), offset: 0, bytes,
                })?;
            }
            Work::Copy { from, to } => {
                let pair = match (&real[from.index as usize], &real[to.index as usize]) {
                    (Real::Buffer(a), Real::Buffer(b)) => (Raw::from(a), Raw::from(b)),
                    (Real::Image(a), Real::Buffer(b)) => (Raw::from(a), Raw::from(b)),
                    (Real::Buffer(a), Real::Image(b)) => (Raw::from(a), Raw::from(b)),
                    _ => return Err(kind_error(g, *to)),
                };
                self.gpu.record(c, Command::Copy {
                    from: &pair.0, to: &pair.1, region: CopyRegion::Whole,
                })?;
            }
            Work::ReadBack { from, index } => {
                let (source, size) = match &real[from.index as usize] {
                    Real::Buffer(b) => (Raw::from(b), b.size()),
                    Real::Image(i) => (Raw::from(i), i.desc().bytes()),
                    _ => return Err(kind_error(g, *from)),
                };
                let name = g.resources[from.index as usize].name();
                let to = self.readback(name, mark_at(size) + 16)?;
                let raw_to = Raw::from(&to);
                self.gpu.record(c, Command::Copy {
                    from: &source, to: &raw_to, region: CopyRegion::Whole,
                })?;
                self.gpu.record(c, Command::Mark {
                    to: &raw_to, offset: mark_at(size), value: self.serial,
                })?;
                let r = &mut lock(record).readbacks;
                debug_assert_eq!(r.len(), *index as usize);
                r.push((to, size));
            }
        }
        Ok(())
    }

    /// A readback buffer nobody holds any more, or a new one.
    fn readback(&mut self, name: &str, size: u64) -> Result<Buffer> {
        let serial = self.serial;
        if let Some((b, used)) = self
            .readbacks
            .iter_mut()
            .find(|(b, _)| b.size() == size && !b.is_shared())
        {
            *used = serial;
            return Ok(b.clone());
        }
        let b = self
            .gpu
            .buffer(&format!("{name} (read back)"), size, Memory::Readback)?;
        self.readbacks.push((b.clone(), serial));
        Ok(b)
    }
}

impl Finished {
    /// The bytes of one readback. An image has exactly its own ([`rendom_gpu::ImageDesc::bytes`]), row by row from the
    /// top; a buffer has all of its size, which is rounded up to 16.
    pub fn bytes(&self, r: Readback) -> Result<&[u8]> {
        match self.readbacks.get(r.index as usize) {
            Some((b, size)) if r.graph == self.graph => Ok(&b[..*size]),
            _ => Err(Error::new(
                "graph.foreign_id",
                format!("'{}' did not read this back", self.report.frame),
                "Ask with the Readback you got from the same graph.",
            )),
        }
    }

    /// The same as numbers, for instance `[f32; 4]` for `Rgba32Float`.
    pub fn values<T: bytemuck::AnyBitPattern>(&self, r: Readback) -> Result<Vec<T>> {
        let bytes = self.bytes(r)?;
        Ok(bytes
            .chunks_exact(size_of::<T>())
            .map(bytemuck::pod_read_unaligned)
            .collect())
    }
}

/// Where the number of the frame lies in a readback of `size` bytes: behind them, where a mark may lie.
fn mark_at(size: u64) -> u64 {
    size.next_multiple_of(16)
}

/// Commands being filled.
struct List {
    commands: Option<Commands>,
    parts: Vec<Part>,
    planned: f64,
}

impl List {
    fn open(&mut self, gpu: &Device) -> Result<&mut Commands> {
        if self.commands.is_none() {
            let c = self.commands.insert(gpu.begin()?);
            gpu.record(c, Command::Stamp)?;
        }
        Ok(self.commands.as_mut().expect("just opened"))
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn kind_error(g: &Graph, id: Id) -> Error {
    Error::new(
        "graph.kind",
        format!(
            "'{}' is of the wrong kind for this pass",
            g.resources[id.index as usize].name()
        ),
        "Buffers copy to buffers and images, images to buffers; only buffers and images can be read back.",
    )
}
