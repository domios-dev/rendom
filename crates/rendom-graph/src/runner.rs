use crate::costs::{Costs, Size, plan};
use crate::dependencies::History;
use crate::graph::{BufferSize, GraphData, Id, Input, NativeResource, Readback, Resource, Use, Work};
use rendom_gpu::backend::{
    Allocation, Backend, Command, ConstantBytes, CopyRegion, Draw, GraphBackend,
    Input as BackendInput, Slot, Thing, Use as GpuUse,
};
use rendom_gpu::{
    BufferRequest, ColorAttachment, DepthAttachment, Device, Error, Memory, Result, Speed,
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
pub type Finished = FinishedFrame<<Device as Backend>::Readback>;

pub struct FinishedFrame<T> {
    pub report: Report,
    graph: u32,
    /// The memory of each readback, and how many bytes of it were asked for.
    readbacks: Vec<(T, usize)>,
}

/// A frame that is being drawn.
pub type Frame = PendingFrame<NativeResource>;

#[must_use = "only Runner::finish says whether the frame is good"]
pub struct PendingFrame<R> {
    graph: u32,
    serial: u64,
    record: Arc<Mutex<Record<R>>>,
}

struct Record<R> {
    /// Why this frame has no picture.
    failed: Option<Error>,
    report: Report,
    start: Instant,
    ticks: Option<(u64, u64)>,
    left: usize,
    /// Exact sizes; the number of the frame lies behind, at [`mark_at`].
    /// The frame holds a lease even if the backend's handle is a plain ID.
    readbacks: Vec<(Arc<R>, u64)>,
    slots: Vec<usize>,
}

#[cfg(all(test, feature = "graph-proof"))]
mod tests {
    use super::*;
    use crate::graph::{Pass, Resource};
    use rendom_gpu::backend::Fake;
    use std::panic::Location;

    #[test]
    fn equal_sized_readbacks_keep_distinct_leases_in_one_frame() -> Result<()> {
        let fake = Fake::for_graph();
        let mut graph = crate::Graph::new("two readbacks");
        let first = graph.temp_buffer("first", 16);
        let second = graph.temp_buffer("second", 16);
        graph.fill(first, 1);
        graph.fill(second, 2);
        graph.read_back(first);
        graph.read_back(second);
        let graph = GraphData {
            id: graph.id,
            name: graph.name,
            resources: graph.resources.into_iter().map(|resource| match resource {
                Resource::TempBuffer { name, size } => Resource::TempBuffer { name, size },
                _ => unreachable!("only temporary buffers"),
            }).collect(),
            passes: graph.passes.into_iter().map(|pass| Pass {
                name: pass.name,
                work: match pass.work {
                    Work::Fill { buffer, value } => Work::Fill { buffer, value },
                    Work::ReadBack { from, index } => Work::ReadBack { from, index },
                    _ => unreachable!("only fills and readbacks"),
                },
                uses: pass.uses,
                scene_reads: pass.scene_reads,
                place: Location::caller(),
            }).collect(),
            readbacks: graph.readbacks,
            checkpoints: Vec::new(),
            error: None,
            imports: Default::default(),
            scene_dependencies: Default::default(),
        };
        let mut runner = BackendRunner::new(&fake);
        let frame = runner.start_graph(graph)?;
        {
            let record = lock(&frame.record);
            assert_ne!(record.readbacks[0].0, record.readbacks[1].0);
        }
        runner.finish(frame)?;
        Ok(())
    }
}

/// One piece of a pass inside a submission.
struct Part {
    pass: usize,
    key: String,
    size: Size,
    /// Which of its slices.
    slices: Range<usize>,
}

struct Flight<B: GraphBackend> {
    submission: B::Submitted,
    parts: Vec<Part>,
    planned: f64,
    record: Arc<Mutex<Record<B::Raw>>>,
    what: String,
}

/// What passes have cost, see [`Runner::experience`].
#[derive(Clone)]
pub struct Experience(Costs);

/// Draws graphs on the card, one after the other.
pub type Runner = BackendRunner<Device>;

impl Runner {
    /// Hands a frame to the card without waiting for its completion.
    pub fn start(&mut self, g: crate::Graph) -> Result<Frame> {
        #[cfg(feature = "graph-proof")]
        crate::proof::observe(&self.gpu, &g);
        self.start_graph(g)
    }
}

pub struct BackendRunner<B: GraphBackend> {
    gpu: B,
    pace: Pace,
    costs: Costs,
    history: History<B>,
    flying: VecDeque<Flight<B>>,
    buffers: Vec<(B::Raw, u64)>,
    images: Vec<(B::Raw, u64)>,
    readbacks: Vec<(Arc<B::Raw>, u64)>,
    serial: u64,
    /// When the next submission may start without passing the share.
    free_at: Instant,
}

/// Frames after which unused room is given back.
const FORGET: u64 = 8;

impl<B: GraphBackend> BackendRunner<B> {
    /// Full speed or gentle, as the device was opened.
    pub fn new(gpu: &B) -> Self {
        Self {
            gpu: gpu.clone(),
            pace: gpu.speed().into(),
            costs: Costs::default(),
            history: History::new(),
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

    /// Another way of cutting, from the next frame on.
    pub fn set_pace(&mut self, p: Pace) {
        self.pace = p;
    }

    /// Room on the card that temporary things share.
    pub fn temporary_bytes(&self) -> u64 {
        self.buffers.iter().chain(&self.images)
            .map(|(raw, _)| match self.gpu.allocation(raw) {
                Allocation::Buffer(size) => size,
                Allocation::Image(desc) => desc.bytes(),
                _ => 0,
            })
            .sum()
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
    pub fn run(&mut self, g: GraphData<B::Raw>) -> Result<FinishedFrame<B::Readback>> {
        let f = self.start_graph(g)?;
        self.finish(f)
    }

    /// Hands a frame to the card. Returns when everything is handed over, not when it is drawn: prepare or start the
    /// next frame meanwhile, and [`Runner::finish`] this one when it is wanted.
    fn start_graph(&mut self, g: GraphData<B::Raw>) -> Result<PendingFrame<B::Raw>> {
        Ok(self
            .start_with_checkpoints(g, |_| true)?
            .expect("no checkpoint cancelled"))
    }

    /// Sends the graph in pieces and calls `observe` after the card completes each checkpoint.
    /// Returning false from the observer discards the remaining work.
    pub fn start_with_checkpoints(
        &mut self,
        mut g: GraphData<B::Raw>,
        mut observe: impl FnMut(usize) -> bool,
    ) -> Result<Option<PendingFrame<B::Raw>>> {
        let _phase = crate::start_trace::scope(crate::start_trace::Phase::Recording);
        let start = Instant::now();
        let live = g.check(&self.gpu).map_err(|mut e| {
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
            .retain(|(b, used)| Arc::strong_count(b) > 1 || self.gpu.is_shared(b) || self.serial - used < FORGET);
        self.history.collect(&self.gpu);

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
        Ok(complete.then_some(PendingFrame {
            graph: g.id,
            serial: self.serial,
            record,
        }))
    }

    fn frames_under_way(&self) -> usize {
        let mut n = 0;
        let mut last: Option<&Arc<Mutex<Record<B::Raw>>>> = None;
        for f in &self.flying {
            if !last.is_some_and(|l| Arc::ptr_eq(l, &f.record)) {
                n += 1;
            }
            last = Some(&f.record);
        }
        n
    }

    /// Is the frame drawn, so that [`Runner::finish`] will not wait?
    pub fn is_ready(&mut self, f: &PendingFrame<B::Raw>) -> Result<bool> {
        self.collect(false)?;
        Ok(lock(&f.record).left == 0)
    }

    /// Waits for a frame. An error means there is no picture: a lost device, a broken rule, a copy that never arrived.
    pub fn finish(&mut self, f: PendingFrame<B::Raw>) -> Result<FinishedFrame<B::Readback>> {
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
            let bytes = self.gpu.read(&b)?;
            if bytes[mark_at(size) as usize..][..8] != f.serial.to_le_bytes() {
                return Err(Error::new(
                    "gpu.frame_incomplete",
                    format!(
                        "{}: the pixels in '{}' are not those of this frame",
                        r.report.frame,
                        self.gpu.name(&b)
                    ),
                    "Draw the frame again. If it happens twice, run with RENDOM_VALIDATION=1 and report it: this must never happen.",
                ));
            }
            readbacks.push((bytes, size as usize));
        }
        if let Some((a, b)) = r.ticks {
            r.report.span_ms = (b - a) as f64 * self.gpu.tick_ms();
        }
        Ok(FinishedFrame {
            report: r.report.clone(),
            graph: f.graph,
            readbacks,
        })
    }

    /// Takes in what the card has finished; waits for everything when `all`.
    fn collect(&mut self, all: bool) -> Result<()> {
        while let Some(f) = self.flying.front() {
            if !all && !self.gpu.done()?.includes(self.gpu.ticket(&f.submission)) {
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
            self.gpu.wait_answers(&f.submission, &f.what).map(|a| &a.stamps)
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

    fn send(&mut self, list: &mut List<B::Encoder>, record: &Arc<Mutex<Record<B::Raw>>>) -> Result<()> {
        let Some(c) = list.commands.take() else {
            return Ok(());
        };
        let submitted = self.send_list(c, list, record);
        self.history.submitted(submitted.is_ok());
        submitted
    }

    fn send_list(
        &mut self,
        c: B::Encoder,
        list: &mut List<B::Encoder>,
        record: &Arc<Mutex<Record<B::Raw>>>,
    ) -> Result<()> {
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
        g: &GraphData<B::Raw>,
        live: &[bool],
        record: &Arc<Mutex<Record<B::Raw>>>,
        list: &mut List<B::Encoder>,
        observe: &mut impl FnMut(usize) -> bool,
    ) -> Result<bool> {
        // which pass touches a temporary thing first and last
        let mut span: Vec<Option<(usize, usize)>> = vec![None; g.resources.len()];
        for (i, p) in g.passes.iter().enumerate().filter(|(i, _)| live[*i]) {
            for (id, _, _) in &p.uses {
                let s = &mut span[id.index as usize];
                *s = Some((s.map_or(i, |s| s.0), i));
            }
        }
        let mut real: Vec<_> = g.resources.iter().map(|resource| match resource {
            Resource::Imported(handle) => Some(handle.clone()),
            _ => None,
        }).collect();
        let mut allocations: Vec<_> = real.iter().map(|handle| {
            handle.as_ref().map_or(usize::MAX, |raw| self.history.locate(&self.gpu, raw))
        }).collect();
        let mut free_buffers: Vec<_> = self.buffers.iter().map(|b| b.0.clone()).collect();
        let mut free_images: Vec<_> = self.images.iter().map(|i| i.0.clone()).collect();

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
                for (id, _, _) in &p.uses {
                    let at = id.index as usize;
                    if real[at].is_none() && span[at].is_some_and(|s| s.0 == i) {
                        match &g.resources[at] {
                            Resource::TempBuffer { name, size } => {
                                real[at] = Some(
                                    self.temp_buffer(&mut free_buffers, name, *size)
                                        .map_err(here)?,
                                )
                            }
                            Resource::TempImage { name, desc } => {
                                real[at] = Some(
                                    self.temp_image(&mut free_images, name, *desc)
                                        .map_err(here)?,
                                )
                            }
                            _ => {}
                        }
                        if allocations[at] == usize::MAX {
                            if let Some(raw) = &real[at] {
                                allocations[at] = self.history.locate(&self.gpu, raw);
                            }
                        }
                    }
                }
                if self.gpu.has_validation() {
                    self.spoil(g, i, &span, &real, &allocations, list)?;
                }
                self.pass(g, i, &real, &allocations, record, list).map_err(here)?;
                for (id, _, _) in &p.uses {
                    let at = id.index as usize;
                    if g.resources[at].is_temporary() && span[at].is_some_and(|s| s.1 == i) {
                        let Some(handle) = real[at].take() else { continue };
                        match g.resources[at] {
                            Resource::TempBuffer { .. } => free_buffers.push(handle),
                            Resource::TempImage { .. } => free_images.push(handle),
                            _ => unreachable!("only temporaries enter the pool"),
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
    fn temp_buffer(&mut self, free: &mut Vec<B::Raw>, name: &str, size: BufferSize) -> Result<B::Raw> {
        let request = match size {
            BufferSize::Bytes(bytes) => BufferRequest::Bytes(bytes),
            BufferSize::Instances(count) => BufferRequest::Instances(count),
        };
        let b = match free.iter().position(|b| self.gpu.reuse_buffer(b, request)) {
            Some(i) => free.swap_remove(i),
            None => {
                let b = match size {
                    BufferSize::Bytes(size) => self.gpu.make(Thing::Buffer { name, size, memory: Memory::Device })?,
                    BufferSize::Instances(count) => self.gpu.make(Thing::Instances { name, count })?,
                };
                self.buffers.push((b.clone(), 0));
                b
            }
        };
        self.buffers
            .iter_mut()
            .filter(|(o, _)| B::identity(o) == B::identity(&b))
            .for_each(|o| o.1 = self.serial);
        self.gpu.forget_content(&b);
        Ok(b)
    }
    fn temp_image(
        &mut self,
        free: &mut Vec<B::Raw>,
        name: &str,
        desc: rendom_gpu::ImageDesc,
    ) -> Result<B::Raw> {
        let i = match free.iter().position(|i| self.gpu.allocation(i) == Allocation::Image(desc)) {
            Some(i) => free.swap_remove(i),
            None => {
                let i = self.gpu.make(Thing::Image { name, desc })?;
                self.images.push((i.clone(), 0));
                i
            }
        };
        self.images
            .iter_mut()
            .filter(|(o, _)| B::identity(o) == B::identity(&i))
            .for_each(|o| o.1 = self.serial);
        self.gpu.forget_content(&i);
        Ok(i)
    }

    /// Under validation, temporary things start as not-a-number: a pass that says `write` but leaves pixels out shows
    /// up at once, instead of now and then showing what another pass left there.
    fn spoil(
        &mut self,
        g: &GraphData<B::Raw>,
        pass: usize,
        span: &[Option<(usize, usize)>],
        real: &[Option<B::Raw>],
        allocations: &[usize],
        list: &mut List<B::Encoder>,
    ) -> Result<()> {
        for (id, _, _) in &g.passes[pass].uses {
            let at = id.index as usize;
            if !g.resources[at].is_temporary() || span[at].is_none_or(|s| s.0 != pass) {
                continue;
            }
            let handle = real[at].as_ref().expect("allocated temporary");
            let command = match self.gpu.allocation(handle) {
                Allocation::Buffer(_) => Command::Fill {
                    to: handle, value: f32::NAN.to_bits(),
                },
                Allocation::Image(desc) if desc.can_clear_color() => Command::Clear {
                    to: handle, color: [f32::NAN; 4],
                },
                _ => continue,
            };
            let c = list.open(&self.gpu)?;
            self.history.before(&self.gpu, c, allocations[at], handle, GpuUse::CopyTo, true)?;
            self.gpu.record(c, command)?;
            self.history.after(allocations[at], GpuUse::CopyTo, true);
        }
        Ok(())
    }

    /// Puts one pass into the lists, cut where the target is reached.
    fn pass(
        &mut self,
        g: &GraphData<B::Raw>,
        index: usize,
        real: &[Option<B::Raw>],
        allocations: &[usize],
        record: &Arc<Mutex<Record<B::Raw>>>,
        list: &mut List<B::Encoder>,
    ) -> Result<()> {
        let p = &g.passes[index];
        let (key, size) = match &p.work {
            Work::Dispatch {
                key,
                groups,
                whole,
                ..
            } => (
                key.clone(),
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
        let mut inputs = Vec::new();
        if let Work::Dispatch { inputs: declared, .. } = &p.work {
            bind(declared, real, &mut inputs, &self.gpu, g)?;
        }
        let mut at = 0;
        while at < slices {
            if list.commands.as_ref().is_some_and(|c| !self.gpu.has_stamps(c, 2)) {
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
            for &(id, access, stage) in p.accesses() {
                self.history.before(
                    &self.gpu, c, allocations[id.index as usize],
                    raw(real, id, &self.gpu, g)?, stage, access != Use::Read,
                )?;
            }
            match &p.work {
                Work::Dispatch {
                    kernel,
                    groups,
                    whole,
                    ..
                } => {
                    let (mut from, mut n) = ([0; 3], *groups);
                    if !whole {
                        from[axis] = edge(at);
                        n[axis] = edge(at + count) - edge(at);
                    }
                    self.gpu.record(c, Command::Dispatch { kernel, inputs: &inputs, from, groups: n })?;
                }
                work => self.simple(g, work, real, allocations, record, c)?,
            }
            for &(id, access, stage) in p.accesses() {
                self.history.after(allocations[id.index as usize], stage, access != Use::Read);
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
        g: &GraphData<B::Raw>,
        work: &Work<B::Raw>,
        real: &[Option<B::Raw>],
        allocations: &[usize],
        record: &Arc<Mutex<Record<B::Raw>>>,
        c: &mut B::Encoder,
    ) -> Result<()> {
        let find = |id: Id| raw(real, id, &self.gpu, g);
        let buffer = |id: Id| {
            let resource = find(id)?;
            match self.gpu.allocation(resource) {
                Allocation::Buffer(_) => Ok(resource),
                _ => Err(kind_error(&self.gpu, g, id)),
            }
        };
        match work {
            Work::Dispatch { .. } => unreachable!("direct dispatch is sliced separately"),
            Work::DispatchIndirect { kernel, inputs, indirect_buffer, offset } => {
                let mut bound = Vec::with_capacity(inputs.len());
                bind(inputs, real, &mut bound, &self.gpu, g)?;
                self.gpu.record(c, Command::DispatchIndirect {
                    kernel, inputs: &bound, arguments: buffer(*indirect_buffer)?, offset: *offset,
                })?;
            }
            Work::Render { width, height, colors, depth, draws } => {
                let colors = colors.iter().map(|color| Ok(ColorAttachment {
                    image: find(color.image)?, clear: color.clear, store: color.store,
                })).collect::<Result<Vec<_>>>()?;
                let depth = depth.as_ref().map(|depth| Ok(DepthAttachment {
                    image: find(depth.image)?, clear: depth.clear, store: depth.store,
                })).transpose()?;
                let mut bound = Vec::with_capacity(draws.iter().map(|draw| draw.inputs.len()).sum());
                for draw in draws {
                    bind(&draw.inputs, real, &mut bound, &self.gpu, g)?;
                }
                let mut remaining = bound.as_slice();
                let draws = draws.iter().map(|draw| {
                    let (inputs, rest) = remaining.split_at(draw.inputs.len());
                    remaining = rest;
                    Ok(Draw {
                        pipeline: &draw.pipeline,
                        inputs,
                        geometry: draw.geometry.try_map(|id| buffer(*id))?,
                    })
                }).collect::<Result<Vec<_>>>()?;
                self.gpu.record(c, Command::Render {
                    size: [*width, *height], colors: &colors, depth: depth.as_ref(), draws: &draws,
                })?;
            }
            Work::Build { accel, instances } => self.gpu.record(c, Command::Build {
                to: find(*accel)?,
                instances: instances.map(|(id, count)| Ok((buffer(id)?, count))).transpose()?,
            })?,
            Work::Refit { accel } => self.gpu.record(c, Command::Refit { mesh: find(*accel)? })?,
            Work::Fill { buffer: id, value } => self.gpu.record(c, Command::Fill {
                to: buffer(*id)?, value: *value,
            })?,
            Work::Clear { image, colour } => self.gpu.record(c, Command::Clear {
                to: find(*image)?, color: *colour,
            })?,
            Work::Upload { buffer: id, bytes } => {
                let _phase = crate::start_trace::scope(crate::start_trace::Phase::Upload);
                self.gpu.record(c, Command::Upload {
                    to: buffer(*id)?, offset: 0, bytes,
                })?;
            }
            Work::Copy { from, to, region } => {
                let src = find(*from)?;
                let dst = find(*to)?;
                match (self.gpu.allocation(src), self.gpu.allocation(dst)) {
                    (Allocation::Buffer(_), Allocation::Buffer(_) | Allocation::Image(_))
                    | (Allocation::Image(_), Allocation::Buffer(_)) => {}
                    _ => return Err(kind_error(&self.gpu, g, *to)),
                }
                self.gpu.record(c, Command::Copy {
                    from: src, to: dst, region: *region,
                })?;
            }
            Work::ReadBack { from, index } => {
                let source = find(*from)?;
                let size = match self.gpu.allocation(source) {
                    Allocation::Buffer(bytes) => bytes,
                    Allocation::Image(desc) => desc.bytes(),
                    _ => return Err(kind_error(&self.gpu, g, *from)),
                };
                let name = g.resources[from.index as usize].name(&self.gpu).to_owned();
                let to = self.readback(&name, mark_at(size) + 16)?;
                let allocation = self.history.locate(&self.gpu, &to);
                self.history.before(&self.gpu, c, allocation, &to, GpuUse::CopyTo, true)?;
                self.gpu.record(c, Command::Copy {
                    from: source, to: &to, region: CopyRegion::Whole,
                })?;
                self.history.after(allocations[from.index as usize], GpuUse::CopyFrom, false);
                self.history.after(allocation, GpuUse::CopyTo, true);
                self.history.before(&self.gpu, c, allocation, &to, GpuUse::CopyTo, true)?;
                self.gpu.record(c, Command::Mark {
                    to: &to, offset: mark_at(size), value: self.serial,
                })?;
                let r = &mut lock(record).readbacks;
                debug_assert_eq!(r.len(), *index as usize);
                r.push((to, size));
            }
        }
        Ok(())
    }

    /// A readback buffer nobody holds any more, or a new one.
    fn readback(&mut self, name: &str, size: u64) -> Result<Arc<B::Raw>> {
        let serial = self.serial;
        if let Some((b, used)) = self
            .readbacks
            .iter_mut()
            .find(|(b, _)| Arc::strong_count(b) == 1
                && self.gpu.allocation(b) == Allocation::Buffer(size) && !self.gpu.is_shared(b))
        {
            *used = serial;
            return Ok(b.clone());
        }
        let b = Arc::new(self.gpu.make(Thing::Buffer {
            name: &format!("{name} (read back)"),
            size,
            memory: Memory::Readback,
        })?);
        self.readbacks.push((b.clone(), serial));
        Ok(b)
    }
}

impl<Backing: std::ops::Deref<Target = [u8]>> FinishedFrame<Backing> {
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
struct List<E> {
    commands: Option<E>,
    parts: Vec<Part>,
    planned: f64,
}

impl<E> List<E> {
    fn open(&mut self, gpu: &impl GraphBackend<Encoder = E>) -> Result<&mut E> {
        if self.commands.is_none() {
            let c = self.commands.insert(gpu.begin_graph()?);
            gpu.record(c, Command::Stamp)?;
        }
        Ok(self.commands.as_mut().expect("just opened"))
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn raw<'a, B: GraphBackend>(
    real: &'a [Option<B::Raw>], id: Id, gpu: &B, graph: &GraphData<B::Raw>,
) -> Result<&'a B::Raw> {
    real[id.index as usize].as_ref().ok_or_else(|| kind_error(gpu, graph, id))
}

fn bind<'a, B: GraphBackend>(
    declared: &'a [(Slot, Input)],
    real: &'a [Option<B::Raw>],
    bound: &mut Vec<(Slot, BackendInput<'a, B::Raw>)>,
    gpu: &B,
    graph: &GraphData<B::Raw>,
) -> Result<()> {
    for (slot, input) in declared {
        let input = match input {
            Input::Resource(id) => BackendInput::Resource(raw(real, *id, gpu, graph)?),
            Input::Update(id) => BackendInput::Update(raw(real, *id, gpu, graph)?),
            Input::Constants(bytes) => BackendInput::Constants(ConstantBytes::Shared(bytes)),
            Input::Sampler(filter) => BackendInput::Sampler(*filter),
        };
        bound.push((*slot, input));
    }
    Ok(())
}

fn kind_error<B: GraphBackend>(gpu: &B, g: &GraphData<B::Raw>, id: Id) -> Error {
    Error::new(
        "graph.kind",
        format!(
            "'{}' is of the wrong kind for this pass",
            g.resources[id.index as usize].name(gpu)
        ),
        "Buffers copy to buffers and images, images to buffers; only buffers and images can be read back.",
    )
}
