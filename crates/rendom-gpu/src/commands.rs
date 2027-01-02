use crate::accel::{AccelInner, Kind};
use crate::device::{Core, Fault, Shared, lock};
use crate::backend::{Backend, Command, CopyRegion, Raw};
use crate::graphics::GraphicsPipelineInner;
use crate::kernel::{KernelInner, descriptor};
use crate::memory::{BufferInner, ImageInner, Memory, Touched, Use, WHOLE};
use crate::{Accel, Answers, Buffer, Device, Error, Image, Kernel, Result, Ticket};
use ash::vk;
use rendom_shader::ParamKind;
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::atomic::Ordering::SeqCst;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::Duration;

/// How a `SamplerState` reads a texture. Outside the picture the edge goes on unless wrapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    Nearest,
    Linear,
    LinearWrap,
}

impl Filter {
    pub(crate) fn index(self) -> usize {
        match self {
            Filter::Nearest => 0,
            Filter::Linear => 1,
            Filter::LinearWrap => 2,
        }
    }
}

/// What is handed to one name of a shader.
#[derive(Clone)]
pub enum Binding {
    Buffer(Buffer),
    Image(Image),
    Accel(Accel),
    Sampler(Filter),
    /// The bytes of a `ConstantBuffer`, as push constant or not: the shader decides.
    Constants(Arc<[u8]>),
}

type S = vk::PipelineStageFlags2;
type A = vk::AccessFlags2;

const QUERIES: u32 = 2048;
const ARENA: u64 = 256 << 10;

/// Maximum number of idle command lists pooled on [`Device`].
const MAX_FREE_COMMANDS: usize = 8;

/// What a list uses, kept until the card has finished it.
pub(crate) enum Held {
    Buffer(Use),
    Accel(Arc<AccelInner>),
    Kernel(#[expect(dead_code, reason = "only kept alive")] Arc<KernelInner>),
    GraphicsPipeline(#[expect(dead_code, reason = "only kept alive")] Arc<GraphicsPipelineInner>),
}

struct ImageUse {
    image: Arc<ImageInner>,
    before: Touched,
    after: Touched,
    wrote: bool,
}

/// A list of work for the card. Whatever a command touches is waited for as needed: nobody writes a barrier.
/// The order of the commands is the order of the work. A command that fails leaves the list as it was. Submit lists in
/// the order in which they were filled; one that is dropped instead takes back what it was going to do.
pub struct Commands {
    pub(crate) core: Arc<Core>,
    device: Weak<Shared>,
    pool: vk::CommandPool,
    pub(crate) cb: vk::CommandBuffer,
    queries: vk::QueryPool,
    packed: Vec<PackedSizes>,
    stamps: u32,
    descriptors: Vec<vk::DescriptorPool>,
    used_pools: usize,
    arena: Vec<BufferInner>,
    arena_at: (usize, u64),
    pub(crate) keep: Vec<Held>,
    pub(crate) bindings: Vec<Option<Binding>>,
    waits: Vec<crate::memory::Barrier>,
    images: Vec<vk::ImageMemoryBarrier2<'static>>,
    image_uses: HashMap<vk::Image, ImageUse>,
}

/// A pending question stored with the submission that asks it.
struct PackedSizes {
    core: Arc<Core>,
    pool: vk::QueryPool,
    count: u32,
}

impl PackedSizes {
    pub fn read(&self) -> Result<Vec<u64>> {
        let mut sizes = vec![0u64; self.count as usize];
        let flags = vk::QueryResultFlags::TYPE_64;
        unsafe { self.core.dev.get_query_pool_results(self.pool, 0, &mut sizes, flags) }
            .map_err(|r| self.core.error("say how large ray structures are", r))?;
        Ok(sizes)
    }
}

impl Drop for PackedSizes {
    fn drop(&mut self) {
        unsafe { self.core.dev.destroy_query_pool(self.pool, None) };
    }
}

/// Work that was handed to the card.
pub struct Submission {
    ticket: Ticket,
    commands: Mutex<Option<Commands>>,
    answers: OnceLock<Result<Answers>>,
}

impl Device {
    /// A new, empty list.
    pub fn commands(&self) -> Result<Commands> {
        self.0.core.alive()?;
        self.collect();
        let c = lock(&self.0.free).pop();
        let mut c = match c {
            Some(c) => c,
            None => Commands::new(self)?,
        };
        c.begin()?;
        Ok(c)
    }

    /// Hands the list to the card and returns at once.
    pub fn submit(&self, mut c: Commands) -> Result<Arc<Submission>> {
        let core = &self.0.core;
        core.alive()?;
        if !Arc::ptr_eq(core, &c.core) {
            return Err(Error::new("gpu.commands", "The list belongs to another device", "Submit it to its original device."));
        }
        c.touch_host();
        if core.fault(Fault::BreakRule) {
            let b = core.buffer("broken rule", 16, Memory::Device)?;
            unsafe {
                core.dev
                    .cmd_update_buffer(c.cb, b.buf, 2, &0u64.to_le_bytes())
            };
            c.arena.push(b);
        }
        unsafe {
            core.dev
                .end_command_buffer(c.cb)
                .map_err(|r| core.error("close a list of commands", r))?;
            if core.fault(Fault::LoseDeviceAtSubmit) {
                return Err(core.error("start work", vk::Result::ERROR_DEVICE_LOST));
            }
            let queue = lock(&core.queue);
            core.alive()?;
            let committed = core.committed.load(SeqCst);
            let value = crate::ticket::next_number(committed)?;
            for use_ in c.image_uses.values() {
                if !lock(&use_.image.touched).same_image_use(use_.before) {
                    return Err(Error::new(
                        "gpu.image_order",
                        format!("'{}' changed while this list was recorded", use_.image.name),
                        "Record and submit lists that share an image in queue order.",
                    ));
                }
            }
            let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(c.cb)];
            let signal = [vk::SemaphoreSubmitInfo::default()
                .semaphore(core.timeline)
                .value(value)
                .stage_mask(S::ALL_COMMANDS)];
            let info = [vk::SubmitInfo2::default()
                .command_buffer_infos(&cbs)
                .signal_semaphore_infos(&signal)];
            core.issuing.store(value, SeqCst);
            core.dev
                .queue_submit2(*queue, &info, vk::Fence::null())
                .map_err(|r| {
                    core.issuing.store(committed, SeqCst);
                    core.error("start work", r)
                })?;
            for use_ in c.image_uses.values_mut() {
                let mut state = lock(&use_.image.touched);
                if use_.wrote {
                    use_.after.last_image_write = value;
                } else {
                    use_.after.filled = state.filled;
                }
                *state = use_.after;
            }
            let s = Arc::new(Submission {
                ticket: core.tickets.at(value),
                commands: Mutex::new(Some(c)),
                answers: OnceLock::new(),
            });
            lock(&self.0.flying).push(s.clone());
            core.committed.store(value, SeqCst);
            drop(queue);
            Ok(s)
        }
    }

    /// Milliseconds of one tick of the card's clock.
    pub fn tick_ms(&self) -> f64 {
        self.0.core.tick_ms
    }

    /// Waits for the work and gives the readings of the card's clock, one for each [`Commands::stamp`].
    pub fn wait(&self, s: &Submission, what: &str) -> Result<Vec<u64>> {
        Ok(self.wait_answers(s, what)?.stamps.clone())
    }

    pub fn wait_answers<'a>(&self, s: &'a Submission, what: &str) -> Result<&'a Answers> {
        let core = &self.0.core;
        if !core.tickets.at(u64::MAX).includes(s.ticket()) {
            return Err(Error::new("gpu.ticket", "The ticket belongs to another device", "Ask the device that submitted the work."));
        }
        if s.answers.get().is_none() {
            core.wait(s.value(), what)?;
            let answers = self.ready_answers(s);
            // Monotonic timeline semaphore: any earlier submission (e.g. async uploads) is now done too.
            self.collect();
            return answers;
        }
        self.ready_answers(s)
    }

    /// The last completed ticket, including every earlier one. This only polls the queue.
    pub fn done(&self) -> Result<Ticket> {
        let core = &self.0.core;
        Ok(core.tickets.at(core.done()?))
    }

    /// Waits at most the given time for an issued ticket.
    pub fn wait_ticket(&self, ticket: Ticket, most: Duration) -> Result<()> {
        let core = &self.0.core;
        if !core.tickets.at(core.committed.load(SeqCst)).includes(ticket) {
            return Err(Error::new("gpu.ticket", "The device did not issue this ticket", "Use a ticket from a submitted list."));
        }
        core.alive()?;
        if core.fault(Fault::LoseDeviceAtWait) {
            return Err(core.error("wait for a ticket", vk::Result::ERROR_DEVICE_LOST));
        }
        if self.done()?.includes(ticket) {
            self.collect();
            return Ok(());
        }
        let (semaphores, values) = ([core.timeline], [ticket.number()]);
        let wait = vk::SemaphoreWaitInfo::default().semaphores(&semaphores).values(&values);
        let nanos = u64::try_from(most.as_nanos()).unwrap_or(u64::MAX);
        match unsafe { core.dev.wait_semaphores(&wait, nanos) } {
            Ok(()) if self.done()?.includes(ticket) => { self.collect(); Ok(()) },
            Ok(()) | Err(vk::Result::TIMEOUT) => Err(Error::new(
                "gpu.timeout", "The ticket is still in flight", "Check completion again before reading its answers.",
            )),
            Err(error) => Err(core.error("wait for a ticket", error)),
        }
    }

    /// Answers are available once the submission's ticket has been covered by [`Device::done`].
    pub fn answers<'a>(&self, s: &'a Submission) -> Result<Option<&'a Answers>> {
        if self.is_done(s)? {
            self.ready_answers(s).map(Some)
        } else {
            Ok(None)
        }
    }

    fn ready_answers<'a>(&self, s: &'a Submission) -> Result<&'a Answers> {
        if s.answers.get().is_none() {
            if let Some(c) = s.finish(&self.0.core) {
                self.recycle_commands(c);
            }
        }
        s.answers
            .get()
            .ok_or_else(|| self.0.core.error("read the submission's answers", vk::Result::NOT_READY))?
            .as_ref()
            .map_err(Clone::clone)
    }

    pub(crate) fn recycle_commands(&self, c: Commands) {
        let mut free = lock(&self.0.free);
        if free.len() < MAX_FREE_COMMANDS {
            free.push(c);
        }
    }

    /// Has the card finished it?
    pub fn is_done(&self, s: &Submission) -> Result<bool> {
        Ok(self.done()?.includes(s.ticket()))
    }
}

impl Submission {
    pub fn ticket(&self) -> Ticket {
        self.ticket
    }

    pub(crate) fn value(&self) -> u64 {
        self.ticket.number()
    }

    /// Only after the card has finished: reads the clock and gives the list back for new work.
    pub(crate) fn finish(&self, core: &Core) -> Option<Commands> {
        let mut guard = lock(&self.commands);
        let mut c = guard.take()?;
        let mut ticks = vec![0u64; c.stamps as usize];
        let r = if ticks.is_empty() {
            Ok(())
        } else {
            unsafe {
                core.dev.get_query_pool_results(
                    c.queries,
                    0,
                    &mut ticks,
                    vk::QueryResultFlags::TYPE_64,
                )
            }
        };
        // first of all: whoever sees the readings may read and write the buffers at once
        c.keep.clear();
        c.image_uses.clear();
        // Release oversized or burst upload arena buffers once the submission has completed.
        c.arena.retain(|b| b.size <= ARENA);
        c.arena.truncate(1);
        // no WAIT flag: a missing reading means the work did not run to its end
        let answers = r.map_err(|r| core.error("report its clock", r)).and_then(|_| {
            let mut packed_sizes = Vec::new();
            for question in c.packed.drain(..) {
                packed_sizes.extend(question.read()?);
            }
            Ok(Answers { stamps: ticks, packed_sizes })
        });
        c.packed.clear();
        self.answers.set(answers).ok();
        Some(c)
    }
}

impl Commands {
    fn new(device: &Device) -> Result<Commands> {
        let core = &device.0.core;
        let err = |r| core.error("prepare a list of commands", r);
        unsafe {
            let pool = core
                .dev
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(core.family)
                        .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                    None,
                )
                .map_err(err)?;
            let mut c = Commands {
                core: core.clone(),
                device: Arc::downgrade(&device.0),
                pool,
                cb: vk::CommandBuffer::null(),
                queries: vk::QueryPool::null(),
                packed: vec![],
                stamps: 0,
                descriptors: vec![],
                used_pools: 0,
                arena: vec![],
                arena_at: (0, 0),
                keep: vec![],
                bindings: vec![],
                waits: vec![],
                images: vec![],
                image_uses: HashMap::new(),
            };
            c.cb = core
                .dev
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .map_err(err)?[0];
            c.queries = core
                .dev
                .create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(QUERIES),
                    None,
                )
                .map_err(err)?;
            Ok(c)
        }
    }

    fn begin(&mut self) -> Result<()> {
        let core = self.core.clone();
        let err = |r| core.error("begin a list of commands", r);
        unsafe {
            core.dev
                .reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty())
                .map_err(err)?;
            for p in &self.descriptors {
                core.dev
                    .reset_descriptor_pool(*p, vk::DescriptorPoolResetFlags::empty())
                    .map_err(err)?;
            }
            core.dev.reset_query_pool(self.queries, 0, QUERIES);
            core.dev
                .begin_command_buffer(
                    self.cb,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(err)?;
        }
        (self.stamps, self.used_pools, self.arena_at) = (0, 0, (0, 0));
        Ok(())
    }

    /// Keeps the buffer until the list is finished. The one thing about a buffer that can fail, so commands do it for
    /// all their buffers before they change anything.
    pub(crate) fn hold(&mut self, b: &Buffer, write: bool) -> Result<()> {
        self.keep.push(Held::Buffer(Use::new(b, write)?));
        Ok(())
    }

    fn touch(&mut self, t: &Mutex<Touched>, stage: S, access: A, write: bool) {
        self.waits.extend(lock(t).touch(stage, access, write));
    }
    pub(crate) fn touch_buffer(&mut self, b: &Buffer, stage: S, access: A, write: bool) {
        self.touch(&b.0.touched, stage, access, write);
    }
    pub(crate) fn touch_image_layout(
        &mut self,
        i: &Image,
        stage: S,
        access: A,
        write: bool,
        new_layout: vk::ImageLayout,
    ) {
        let use_ = self.image_uses.entry(i.0.image).or_insert_with(|| {
            let before = *lock(&i.0.touched);
            ImageUse { image: i.0.clone(), before, after: before, wrote: false }
        });
        let (wait, barrier) = use_.after.image_access(&i.0, stage, access, write, new_layout);
        self.waits.extend(wait);
        self.images.extend(barrier);
        use_.wrote |= write;
    }
    fn touch_image(&mut self, i: &Image, stage: S, access: A, write: bool) {
        self.touch_image_layout(i, stage, access, write, vk::ImageLayout::GENERAL);
    }
    pub(crate) fn touch_accel(&mut self, a: &Accel, stage: S, access: A, write: bool) {
        self.touch(&a.0.touched, stage, access, write);
        if let Kind::Instances { shapes, .. } = &a.0.kind {
            for s in shapes {
                self.touch(
                    &s.0.touched,
                    stage,
                    A::ACCELERATION_STRUCTURE_READ_KHR,
                    false,
                );
            }
        }
        self.keep.push(Held::Accel(a.0.clone()));
    }

    pub(crate) fn flush(&mut self) {
        if self.waits.is_empty() && self.images.is_empty() {
            return;
        }
        let mut m = vk::MemoryBarrier2::default();
        for (a, b, c, d) in self.waits.drain(..) {
            m.src_stage_mask |= a;
            m.src_access_mask |= b;
            m.dst_stage_mask |= c;
            m.dst_access_mask |= d;
        }
        let m: &[_] = if m.src_stage_mask.is_empty() {
            &[]
        } else {
            &[m]
        };
        let info = vk::DependencyInfo::default()
            .memory_barriers(m)
            .image_memory_barriers(&self.images);
        unsafe { self.core.dev.cmd_pipeline_barrier2(self.cb, &info) };
        self.images.clear();
    }

    /// Before the end of a list: what was copied or written by a shader to main memory becomes visible there. Waiting
    /// for the semaphore alone does not promise that.
    fn touch_host(&mut self) {
        let m = [host_barrier()];
        unsafe {
            self.core
                .dev
                .cmd_pipeline_barrier2(self.cb, &vk::DependencyInfo::default().memory_barriers(&m))
        };
    }

    /// Room for `n` more clock readings.
    pub fn has_stamps(&self, n: u32) -> bool {
        self.stamps + n <= QUERIES
    }

    pub(crate) fn record(&mut self, command: Command<'_, Raw>) -> Result<()> {
        let device = self.device.upgrade().map(Device).ok_or_else(|| {
            Error::new("gpu.commands", "The recording device was closed", "Open a device and begin a new command list.")
        })?;
        device.record(self, command)
    }

    pub fn stamp(&mut self) -> Result<u32> {
        let index = self.stamps;
        self.record(Command::Stamp)?;
        Ok(index)
    }

    pub fn upload(&mut self, to: &Buffer, offset: u64, bytes: &[u8]) -> Result<()> {
        self.record(Command::Upload { to: &Raw::from(to), offset, bytes })
    }

    pub fn fill(&mut self, to: &Buffer, value: u32) -> Result<()> {
        self.record(Command::Fill { to: &Raw::from(to), value })
    }

    pub fn mark(&mut self, to: &Buffer, offset: u64, value: u64) -> Result<()> {
        self.record(Command::Mark { to: &Raw::from(to), offset, value })
    }

    pub fn copy_buffer(&mut self, from: &Buffer, to: &Buffer) -> Result<()> {
        self.record(Command::Copy { from: &Raw::from(from), to: &Raw::from(to), region: CopyRegion::Whole })
    }

    pub fn copy_buffer_range(&mut self, from: &Buffer, src_offset: u64, to: &Buffer, dst_offset: u64, size: u64) -> Result<()> {
        self.record(Command::Copy {
            from: &Raw::from(from), to: &Raw::from(to),
            region: CopyRegion::Bytes { source: src_offset, destination: dst_offset, size },
        })
    }

    pub fn copy_image_to_buffer(&mut self, from: &Image, to: &Buffer) -> Result<()> {
        self.record(Command::Copy { from: &Raw::from(from), to: &Raw::from(to), region: CopyRegion::Whole })
    }

    pub fn copy_buffer_to_image(&mut self, from: &Buffer, to: &Image) -> Result<()> {
        self.record(Command::Copy { from: &Raw::from(from), to: &Raw::from(to), region: CopyRegion::Whole })
    }

    pub fn blit_image(&mut self, from: &Image, to: &Image) -> Result<()> {
        self.record(Command::Copy { from: &Raw::from(from), to: &Raw::from(to), region: CopyRegion::Whole })
    }

    pub fn build(&mut self, to: &Accel, instances: Option<(&Buffer, u32)>) -> Result<()> {
        let instances = instances.map(|(buffer, count)| (Raw::from(buffer), count));
        self.record(Command::Build {
            to: &Raw::from(to), instances: instances.as_ref().map(|(buffer, count)| (buffer, *count)),
        })
    }

    /// Reads the card's clock when everything before has finished. Returns the number of the reading.
    pub(crate) fn encode_stamp(&mut self) -> Result<u32> {
        if !self.has_stamps(1) {
            return Err(Error::new(
                "gpu.too_many_stamps",
                format!("One submission has more than {QUERIES} clock readings"),
                "Split the work into several submissions.",
            ));
        }
        unsafe {
            self.core
                .dev
                .cmd_write_timestamp2(self.cb, S::ALL_COMMANDS, self.queries, self.stamps)
        };
        self.stamps += 1;
        Ok(self.stamps - 1)
    }

    /// Room in main memory that lives until this list is finished.
    pub(crate) fn arena(&mut self, bytes: &[u8]) -> Result<(vk::Buffer, u64)> {
        let len = bytes.len() as u64;
        loop {
            let (i, at) = self.arena_at;
            match self.arena.get(i) {
                Some(b) if at + len <= b.size => {
                    // SAFETY: mapped, inside the buffer, and the card reads it only after the submission.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            bytes.as_ptr(),
                            b.ptr.add(at as usize),
                            bytes.len(),
                        )
                    };
                    self.arena_at.1 = (at + len).next_multiple_of(256);
                    return Ok((b.buf, at));
                }
                Some(_) => self.arena_at = (i + 1, 0),
                None => {
                    self.arena
                        .push(self.core.buffer("arena", len.max(ARENA), Memory::Upload)?)
                }
            }
        }
    }

    /// Copies bytes from here into a buffer on the card.
    pub(crate) fn encode_upload(&mut self, to: &Buffer, offset: u64, bytes: &[u8]) -> Result<()> {
        if !to.holds(offset, bytes.len() as u64) || !offset.is_multiple_of(4) {
            return Err(Error::new(
                "gpu.buffer_write",
                format!(
                    "Cannot write {} bytes at {offset} into '{}' of {} bytes",
                    bytes.len(),
                    to.name(),
                    to.size()
                ),
                "Make the buffer larger; offsets are multiples of 4.",
            ));
        }
        if bytes.is_empty() {
            return Ok(());
        }
        let (src, at) = if bytes.len() as u64 > 32 * ARENA {
            // a very large one (> 8 MiB) gets its own room, which goes when the work is done
            let b = Buffer(Arc::new(self.core.buffer(
                &format!("{} (upload)", to.name()),
                bytes.len() as u64,
                Memory::Upload,
            )?));
            b.write(0, bytes)?;
            self.hold(&b, false)?;
            (b.0.buf, 0)
        } else {
            self.arena(bytes)?
        };
        self.hold(to, true)?;
        self.touch_buffer(to, S::ALL_TRANSFER, A::TRANSFER_WRITE, true);
        self.flush();
        unsafe {
            self.core.dev.cmd_copy_buffer(
                self.cb,
                src,
                to.0.buf,
                &[vk::BufferCopy::default()
                    .src_offset(at)
                    .dst_offset(offset)
                    .size(bytes.len() as u64)],
            )
        };
        Ok(())
    }

    /// Fills a buffer with one 32 bit pattern.
    pub(crate) fn encode_fill(&mut self, b: &Buffer, value: u32) -> Result<()> {
        self.hold(b, true)?;
        self.touch_buffer(b, S::ALL_TRANSFER, A::TRANSFER_WRITE, true);
        self.flush();
        unsafe {
            self.core
                .dev
                .cmd_fill_buffer(self.cb, b.0.buf, 0, vk::WHOLE_SIZE, value)
        };
        Ok(())
    }

    /// Writes a number into a buffer after everything before: proof that the card came this far.
    pub(crate) fn encode_mark(&mut self, b: &Buffer, offset: u64, value: u64) -> Result<()> {
        if !b.holds(offset, 8) || !offset.is_multiple_of(4) {
            return Err(Error::new(
                "gpu.buffer_write",
                format!(
                    "Cannot write a mark of 8 bytes at {offset} into '{}' of {} bytes",
                    b.name(),
                    b.size()
                ),
                "Make the buffer larger; offsets are multiples of 4.",
            ));
        }
        self.hold(b, true)?;
        self.touch_buffer(b, S::ALL_TRANSFER, A::TRANSFER_WRITE, true);
        self.flush();
        unsafe {
            self.core
                .dev
                .cmd_update_buffer(self.cb, b.0.buf, offset, &value.to_le_bytes())
        };
        Ok(())
    }

    /// Fills an image with one colour.
    pub(crate) fn encode_clear(&mut self, i: &Image, colour: [f32; 4]) {
        self.touch_image(i, S::ALL_TRANSFER, A::TRANSFER_WRITE, true);
        self.flush();
        let value = if i.desc().format.is_uint() {
            vk::ClearColorValue {
                uint32: colour.map(|c| c as u32),
            }
        } else {
            vk::ClearColorValue { float32: colour }
        };
        unsafe {
            self.core.dev.cmd_clear_color_image(
                self.cb,
                i.0.image,
                vk::ImageLayout::GENERAL,
                &value,
                &[WHOLE],
            )
        };
    }

    /// Copies the first bytes that fit into both.
    pub(crate) fn encode_copy_buffer(&mut self, from: &Buffer, to: &Buffer) -> Result<()> {
        self.encode_copy_buffer_range(from, 0, to, 0, from.size().min(to.size()))
    }

    /// Copies `size` bytes from `from[src_offset..]` into `to[dst_offset..]`.
    pub(crate) fn encode_copy_buffer_range(
        &mut self,
        from: &Buffer,
        src_offset: u64,
        to: &Buffer,
        dst_offset: u64,
        size: u64,
    ) -> Result<()> {
        if Arc::ptr_eq(&from.0, &to.0) {
            return Err(Error::new(
                "gpu.copy_self",
                format!("'{}' would be copied onto itself", from.name()),
                "Copy into another buffer.",
            ));
        }
        if !from.holds(src_offset, size) || !to.holds(dst_offset, size) {
            return Err(Error::new(
                "gpu.buffer_size",
                format!(
                    "Cannot copy {size} bytes from '{}'@{src_offset} ({} B) to '{}'@{dst_offset} ({} B)",
                    from.name(),
                    from.size(),
                    to.name(),
                    to.size(),
                ),
                "Make both buffers large enough for the copied byte range.",
            ));
        }
        if size == 0 {
            return Ok(());
        }
        self.hold(from, false)?;
        self.hold(to, true)?;
        self.touch_buffer(from, S::ALL_TRANSFER, A::TRANSFER_READ, false);
        self.touch_buffer(to, S::ALL_TRANSFER, A::TRANSFER_WRITE, true);
        self.flush();
        unsafe {
            self.core.dev.cmd_copy_buffer(
                self.cb,
                from.0.buf,
                to.0.buf,
                &[vk::BufferCopy::default()
                    .src_offset(src_offset)
                    .dst_offset(dst_offset)
                    .size(size)],
            )
        };
        Ok(())
    }

    fn whole_image(i: &Image) -> [vk::BufferImageCopy; 1] {
        let d = i.desc();
        [vk::BufferImageCopy::default()
            .image_extent(vk::Extent3D {
                width: d.width,
                height: d.height,
                depth: d.depth.max(1),
            })
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })]
    }

    fn fits(i: &Image, b: &Buffer) -> Result<()> {
        if b.size() >= i.desc().bytes() {
            Ok(())
        } else {
            Err(Error::new(
                "gpu.buffer_size",
                format!(
                    "'{}' has {} bytes, the image '{}' needs {}",
                    b.name(),
                    b.size(),
                    i.name(),
                    i.desc().bytes()
                ),
                "Make the buffer as large as ImageDesc::bytes().",
            ))
        }
    }

    /// The pixels, row by row from the top, without gaps.
    pub(crate) fn encode_copy_image_to_buffer(&mut self, from: &Image, to: &Buffer) -> Result<()> {
        Self::fits(from, to)?;
        self.hold(to, true)?;
        self.touch_image(from, S::ALL_TRANSFER, A::TRANSFER_READ, false);
        self.touch_buffer(to, S::ALL_TRANSFER, A::TRANSFER_WRITE, true);
        self.flush();
        unsafe {
            self.core.dev.cmd_copy_image_to_buffer(
                self.cb,
                from.0.image,
                vk::ImageLayout::GENERAL,
                to.0.buf,
                &Self::whole_image(from),
            )
        };
        Ok(())
    }

    pub(crate) fn encode_copy_buffer_to_image(&mut self, from: &Buffer, to: &Image) -> Result<()> {
        Self::fits(to, from)?;
        self.hold(from, false)?;
        self.touch_buffer(from, S::ALL_TRANSFER, A::TRANSFER_READ, false);
        self.touch_image(to, S::ALL_TRANSFER, A::TRANSFER_WRITE, true);
        self.flush();
        unsafe {
            self.core.dev.cmd_copy_buffer_to_image(
                self.cb,
                from.0.buf,
                to.0.image,
                vk::ImageLayout::GENERAL,
                &Self::whole_image(to),
            )
        };
        Ok(())
    }

    /// Scales or converts one colour image into another on the card, using the same linear blit as the swapchain.
    pub(crate) fn encode_blit_image(&mut self, from: &Image, to: &Image) -> Result<()> {
        if from.is(to) {
            return Err(Error::new("gpu.copy_self", format!("'{}' would be copied onto itself", from.name()), "Blit into another image."));
        }
        let src = from.desc();
        let dst = to.desc();
        if src.format.is_depth() || dst.format.is_depth()
            || src.format.is_uint() != dst.format.is_uint()
            || src.samples > 1 || dst.samples > 1
            || src.is_3d() || dst.is_3d()
        {
            return Err(Error::new(
                "gpu.blit",
                format!(
                    "Cannot blit '{}' ({:?}, {}x) into '{}' ({:?}, {}x)",
                    from.name(),
                    src.format,
                    src.samples,
                    to.name(),
                    dst.format,
                    dst.samples,
                ),
                "Blit single-sampled two-dimensional colour images. Use integer formats on both ends when blitting integer values.",
            ));
        }
        self.touch_image(from, S::BLIT, A::TRANSFER_READ, false);
        self.touch_image(to, S::BLIT, A::TRANSFER_WRITE, true);
        self.flush();
        let subresource = vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        let region = [vk::ImageBlit {
            src_subresource: subresource,
            src_offsets: [
                vk::Offset3D { x: 0, y: 0, z: 0 },
                vk::Offset3D {
                    x: src.width as i32,
                    y: src.height as i32,
                    z: 1,
                },
            ],
            dst_subresource: subresource,
            dst_offsets: [
                vk::Offset3D { x: 0, y: 0, z: 0 },
                vk::Offset3D {
                    x: dst.width as i32,
                    y: dst.height as i32,
                    z: 1,
                },
            ],
        }];
        let filter = if src.format.is_uint() || (src.width == dst.width && src.height == dst.height) {
            vk::Filter::NEAREST
        } else {
            vk::Filter::LINEAR
        };
        unsafe {
            self.core.dev.cmd_blit_image(
                self.cb,
                from.0.image,
                vk::ImageLayout::GENERAL,
                to.0.image,
                vk::ImageLayout::GENERAL,
                &region,
                filter,
            )
        };
        Ok(())
    }

    /// Builds a ray structure: a mesh without `instances`, a scene from a buffer of instance records and their number.
    pub(crate) fn encode_build(&mut self, a: &Accel, instances: Option<(&Buffer, u32)>) -> Result<()> {
        self.build_inner(a, instances, false)
    }

    /// Updates (refits) a dynamic mesh ray structure in-place after its vertices moved with unchanged topology.
    pub(crate) fn encode_refit(&mut self, a: &Accel) -> Result<()> {
        self.build_inner(a, None, true)
    }

    fn build_inner(&mut self, a: &Accel, instances: Option<(&Buffer, u32)>, update: bool) -> Result<()> {
        let wrong = |m: String, next: &str| Err(Error::new("gpu.accel_build", m, next));
        let build = S::ACCELERATION_STRUCTURE_BUILD_KHR;
        let (input, count) = match (&a.0.kind, instances) {
            (Kind::Mesh(m) | Kind::DynamicMesh(m) | Kind::Packing(m), None) => {
                self.hold(&m.corners, false)?;
                self.hold(&m.indices, false)?;
                self.touch_buffer(&m.corners, build, A::SHADER_READ, false);
                self.touch_buffer(&m.indices, build, A::SHADER_READ, false);
                (0, m.triangles)
            }
            (Kind::Instances { most, shapes }, Some((b, n))) => {
                let stride = crate::accel::INSTANCE_RECORD_SIZE;
                if n > *most || b.size() < u64::from(n) * stride {
                    return wrong(
                        format!(
                            "'{}' holds at most {most} instances and '{}' has room for {}, but {n} are wanted",
                            a.name(),
                            b.name(),
                            b.size() / stride
                        ),
                        "Make the structure and the buffer for the largest number of pieces.",
                    );
                }
                self.hold(b, false)?;
                self.touch_buffer(b, build, A::SHADER_READ, false);
                for s in shapes {
                    self.touch(
                        &s.0.touched,
                        build,
                        A::ACCELERATION_STRUCTURE_READ_KHR,
                        false,
                    );
                }
                (b.address(), n)
            }
            (Kind::Packed, _) => {
                return wrong(
                    format!("'{}' is packed, and what it was made of is gone", a.name()),
                    "Use it as it is; another mesh is another structure.",
                );
            }
            (Kind::Mesh(_) | Kind::DynamicMesh(_) | Kind::Packing(_), Some(_)) => {
                return wrong(
                    format!("'{}' is a mesh, but instances were given", a.name()),
                    "Build it without instances.",
                );
            }
            (Kind::Instances { .. }, None) => {
                return wrong(
                    format!("'{}' needs instances", a.name()),
                    "Give the buffer of instances and their number.",
                );
            }
        };
        // the scratch room is used by one build at a time, so it shares the state of the structure
        self.touch(
            &a.0.touched,
            build,
            A::ACCELERATION_STRUCTURE_WRITE_KHR | A::ACCELERATION_STRUCTURE_READ_KHR,
            true,
        );
        self.keep.push(Held::Accel(a.0.clone()));
        self.flush();
        let (g, ranges): (Vec<_>, Vec<_>) = a
            .0
            .kind
            .parts(input, count)
            .into_iter()
            .map(|(part, count)| {
                let range = vk::AccelerationStructureBuildRangeInfoKHR::default();
                (part, range.primitive_count(count))
            })
            .unzip();
        let scratch = a.0.scratch.as_ref().expect("only a packed one has none").addr;
        let scratch = scratch.next_multiple_of(self.core.scratch_align);
        let mut info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(a.0.kind.ty())
            .flags(a.0.kind.flags())
            .mode(if update {
                vk::BuildAccelerationStructureModeKHR::UPDATE
            } else {
                vk::BuildAccelerationStructureModeKHR::BUILD
            })
            .geometries(&g)
            .dst_acceleration_structure(a.0.handle)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch,
            });
        if update {
            info = info.src_acceleration_structure(a.0.handle);
        }
        unsafe {
            self.core.accel.cmd_build_acceleration_structures(
                self.cb,
                &[info],
                &[&ranges[..]],
            )
        };
        Ok(())
    }

    /// Asks how large structures are without gaps, after they were built in this list.
    pub(crate) fn packed_sizes(&mut self, of: &[Accel]) -> Result<()> {
        if of.is_empty() {
            return Ok(());
        }
        let kind = vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
        let core = self.core.clone();
        let count = of.len() as u32;
        let handles: Vec<_> = of.iter().map(|accel| accel.0.handle).collect();
        let info = vk::QueryPoolCreateInfo::default().query_type(kind).query_count(count);
        let pool = unsafe { core.dev.create_query_pool(&info, None) }
            .map_err(|r| core.error("prepare a question about ray structures", r))?;
        self.packed.push(PackedSizes { core: core.clone(), pool, count });
        for accel in of {
            self.keep.push(Held::Accel(accel.0.clone()));
            self.touch(
                &accel.0.touched,
                S::ACCELERATION_STRUCTURE_BUILD_KHR,
                A::ACCELERATION_STRUCTURE_READ_KHR,
                false,
            );
        }
        self.flush();
        unsafe {
            core.dev.reset_query_pool(pool, 0, count);
            core.accel.cmd_write_acceleration_structures_properties(self.cb, &handles, kind, pool, 0);
        }
        Ok(())
    }

    /// Writes a structure into a smaller one without its gaps.
    pub(crate) fn pack(&mut self, from: &Accel, to: &Accel) {
        let build = S::ACCELERATION_STRUCTURE_BUILD_KHR;
        self.touch(&from.0.touched, build, A::ACCELERATION_STRUCTURE_READ_KHR, false);
        self.touch(&to.0.touched, build, A::ACCELERATION_STRUCTURE_WRITE_KHR, true);
        self.keep.extend([Held::Accel(from.0.clone()), Held::Accel(to.0.clone())]);
        self.flush();
        let info = vk::CopyAccelerationStructureInfoKHR::default()
            .src(from.0.handle)
            .dst(to.0.handle)
            .mode(vk::CopyAccelerationStructureModeKHR::COMPACT);
        unsafe { self.core.accel.cmd_copy_acceleration_structure(self.cb, &info) };
    }

    pub(crate) fn descriptor_set(&mut self, layout: vk::DescriptorSetLayout) -> Result<vk::DescriptorSet> {
        use vk::DescriptorType as D;
        let core = self.core.clone();
        let err = |r| core.error("make room for the inputs of a pass", r);
        loop {
            if let Some(p) = self.descriptors.get(self.used_pools) {
                let ls = [layout];
                match unsafe {
                    core.dev.allocate_descriptor_sets(
                        &vk::DescriptorSetAllocateInfo::default()
                            .descriptor_pool(*p)
                            .set_layouts(&ls),
                    )
                } {
                    Ok(s) => return Ok(s[0]),
                    Err(
                        vk::Result::ERROR_OUT_OF_POOL_MEMORY | vk::Result::ERROR_FRAGMENTED_POOL,
                    ) => self.used_pools += 1,
                    Err(r) => return Err(err(r)),
                }
            } else {
                let sizes = [
                    (D::STORAGE_BUFFER, 1024),
                    (D::UNIFORM_BUFFER, 256),
                    (D::STORAGE_IMAGE, 512),
                    (D::SAMPLED_IMAGE, 512),
                    (D::SAMPLER, 256),
                    (D::ACCELERATION_STRUCTURE_KHR, 256),
                ]
                .map(|(ty, descriptor_count)| vk::DescriptorPoolSize {
                    ty,
                    descriptor_count,
                });
                self.descriptors.push(
                    unsafe {
                        core.dev.create_descriptor_pool(
                            &vk::DescriptorPoolCreateInfo::default()
                                .max_sets(256)
                                .pool_sizes(&sizes),
                            None,
                        )
                    }
                    .map_err(err)?,
                );
            }
        }
    }

    /// Runs a kernel over the groups `from .. from + count`. The thread numbers in the shader are those of the whole,
    /// so a pass can be cut into several calls without the shader knowing.
    pub fn dispatch(
        &mut self,
        k: &Kernel,
        bindings: &[(&str, Binding)],
        from: [u32; 3],
        count: [u32; 3],
    ) -> Result<()> {
        crate::backend::dispatch_named(self, k, bindings, crate::backend::Dispatch::Direct { from, groups: count })
    }

    pub(crate) fn encode_dispatch_with(
        &mut self,
        k: &Kernel,
        bindings: &[Option<Binding>],
        from: [u32; 3],
        count: [u32; 3],
    ) -> Result<()> {
        let max = self.core.limits.max_compute_work_group_count;
        if (0..3).any(|i| from[i] as u64 + count[i] as u64 > max[i] as u64) {
            return Err(Error::new(
                "gpu.dispatch_size",
                format!(
                    "{} would run {count:?} groups; the card takes at most {max:?}",
                    k.name()
                ),
                "Spread the threads over two axes, or use larger groups in [numthreads].",
            ));
        }
        if count.contains(&0) {
            return Ok(());
        }
        let (pipe, sets) = self.prepare_compute(k, bindings, None)?;
        let core = self.core.clone();
        unsafe {
            let point = vk::PipelineBindPoint::COMPUTE;
            core.dev.cmd_bind_pipeline(self.cb, point, pipe);
            if !sets.is_empty() {
                core.dev
                    .cmd_bind_descriptor_sets(self.cb, point, k.0.pipe_layout, 0, &sets, &[]);
            }
            core.dev.cmd_dispatch_base(
                self.cb, from[0], from[1], from[2], count[0], count[1], count[2],
            );
        }
        Ok(())
    }

    /// Runs a compute kernel whose `[x, y, z]` workgroup counts live in `indirect_buffer` at byte `offset`
    /// (`VkDispatchIndirectCommand`, 12 bytes, 4-byte aligned).
    pub fn dispatch_indirect(
        &mut self,
        k: &Kernel,
        bindings: &[(&str, Binding)],
        indirect_buffer: &Buffer,
        offset: u64,
    ) -> Result<()> {
        crate::backend::dispatch_named(self, k, bindings, crate::backend::Dispatch::Indirect { buffer: indirect_buffer, offset })
    }

    pub(crate) fn encode_dispatch_indirect_with(
        &mut self,
        k: &Kernel,
        bindings: &[Option<Binding>],
        indirect_buffer: &Buffer,
        offset: u64,
    ) -> Result<()> {
        if !offset.is_multiple_of(4) || !indirect_buffer.holds(offset, 12) {
            return Err(Error::new(
                "gpu.buffer_size",
                format!(
                    "Indirect dispatch at {offset} does not fit in '{}' ({} bytes)",
                    indirect_buffer.name(),
                    indirect_buffer.size()
                ),
                "Use a 4-byte aligned offset and an indirect buffer of at least 12 bytes.",
            ));
        }
        let (pipe, sets) = self.prepare_compute(k, bindings, Some(indirect_buffer))?;
        let core = self.core.clone();
        unsafe {
            let point = vk::PipelineBindPoint::COMPUTE;
            core.dev.cmd_bind_pipeline(self.cb, point, pipe);
            if !sets.is_empty() {
                core.dev
                    .cmd_bind_descriptor_sets(self.cb, point, k.0.pipe_layout, 0, &sets, &[]);
            }
            core.dev
                .cmd_dispatch_indirect(self.cb, indirect_buffer.0.buf, offset);
        }
        Ok(())
    }

    fn prepare_compute(
        &mut self,
        k: &Kernel,
        bindings: &[Option<Binding>],
        indirect_buffer: Option<&Buffer>,
    ) -> Result<(vk::Pipeline, Vec<vk::DescriptorSet>)> {
        // First everything that can fail, then everything that changes what later commands count on.
        let mut matched = vec![];
        for (index, p) in k.layout().params.iter().enumerate() {
            let missing = |has: &str| {
                Error::new(
                    "gpu.binding",
                    format!("{} wants '{}' ({:?}) and {has}", k.name(), p.name, p.kind),
                    format!("Give it a value under the name '{}'.", p.name),
                )
            };
            let given = bindings
                .get(index).and_then(Option::as_ref)
                .ok_or_else(|| missing("got nothing"))?;
            match (p.kind, given) {
                (
                    ParamKind::Push { size } | ParamKind::Constants { size },
                    Binding::Constants(bytes),
                ) => {
                    if bytes.len() != size as usize {
                        return Err(Error::new(
                            "gpu.constants_size",
                            format!(
                                "{} wants {size} bytes for '{}' and got {}",
                                k.name(),
                                p.name,
                                bytes.len()
                            ),
                            "Give the Rust struct #[repr(C)] and the same fields in the same order as the Slang struct.",
                        ));
                    }
                }
                (ParamKind::Buffer { .. }, Binding::Buffer(_))
                | (ParamKind::Image | ParamKind::Texture, Binding::Image(_))
                | (ParamKind::Sampler, Binding::Sampler(_))
                | (ParamKind::Accel, Binding::Accel(_)) => {}
                _ => return Err(missing("got something of another kind")),
            }
            matched.push((p, given));
        }
        let sets =
            k.0.sets
                .iter()
                .map(|l| self.descriptor_set(*l))
                .collect::<Result<Vec<_>>>()?;
        let mut room = vec![];
        for (p, given) in &matched {
            match (p.kind, given) {
                (ParamKind::Constants { .. }, Binding::Constants(bytes)) => {
                    room.push(self.arena(bytes)?)
                }
                (ParamKind::Buffer { writable, .. }, Binding::Buffer(b)) => {
                    self.hold(b, writable)?
                }
                _ => {}
            }
        }
        if let Some((.., tables)) = &k.0.tables {
            self.hold(tables, false)?;
        }
        if let Some(ind) = indirect_buffer {
            self.hold(ind, false)?;
        }

        let stage = S::COMPUTE_SHADER;
        let core = self.core.clone();
        let mut room = room.into_iter();
        for (p, given) in matched {
            let write = vk::WriteDescriptorSet::default()
                .dst_binding(p.binding)
                .descriptor_count(1);
            let write = match (descriptor(p.kind), sets.get(p.set as usize)) {
                (Some(t), Some(s)) => write.dst_set(*s).descriptor_type(t),
                _ => write,
            };
            let done =
                |w: vk::WriteDescriptorSet| unsafe { core.dev.update_descriptor_sets(&[w], &[]) };
            match (p.kind, given) {
                (ParamKind::Push { .. }, Binding::Constants(bytes)) => {
                    // the driver takes whole 4 bytes only
                    let mut bytes = Cow::Borrowed(&bytes[..]);
                    if !bytes.len().is_multiple_of(4) {
                        let whole = bytes.len().next_multiple_of(4);
                        bytes.to_mut().resize(whole, 0);
                    }
                    unsafe {
                        core.dev.cmd_push_constants(
                            self.cb,
                            k.0.pipe_layout,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            &bytes,
                        )
                    };
                }
                (ParamKind::Constants { size }, Binding::Constants(_)) => {
                    let (buffer, offset) = room.next().expect("made above");
                    done(write.buffer_info(&[vk::DescriptorBufferInfo {
                        buffer,
                        offset,
                        range: size as u64,
                    }]));
                }
                (ParamKind::Buffer { writable, .. }, Binding::Buffer(b)) => {
                    let access = if writable {
                        A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE
                    } else {
                        A::SHADER_STORAGE_READ
                    };
                    self.touch_buffer(b, stage, access, writable);
                    done(write.buffer_info(&[vk::DescriptorBufferInfo {
                        buffer: b.0.buf,
                        offset: 0,
                        range: vk::WHOLE_SIZE,
                    }]));
                }
                (ParamKind::Image | ParamKind::Texture, Binding::Image(i)) => {
                    let storage = p.kind == ParamKind::Image;
                    let layout = if !storage && (i.desc().samples > 1 || i.desc().format.is_depth()) {
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                    } else {
                        vk::ImageLayout::GENERAL
                    };
                    self.touch_image_layout(
                        i,
                        stage,
                        if storage {
                            A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE
                        } else {
                            A::SHADER_SAMPLED_READ
                        },
                        storage,
                        layout,
                    );
                    done(write.image_info(&[vk::DescriptorImageInfo {
                        sampler: vk::Sampler::null(),
                        image_view: i.0.view,
                        image_layout: layout,
                    }]));
                }
                (ParamKind::Sampler, Binding::Sampler(f)) => {
                    done(write.image_info(&[vk::DescriptorImageInfo {
                        sampler: core.samplers[f.index()],
                        ..Default::default()
                    }]))
                }
                (ParamKind::Accel, Binding::Accel(a)) => {
                    self.touch_accel(a, stage, A::ACCELERATION_STRUCTURE_READ_KHR, false);
                    let h = [a.0.handle];
                    let mut n = vk::WriteDescriptorSetAccelerationStructureKHR::default()
                        .acceleration_structures(&h);
                    done(write.push_next(&mut n));
                }
                _ => unreachable!("the kinds were compared above"),
            }
        }
        if let Some((set, binding, tables)) = &k.0.tables {
            self.touch_buffer(tables, stage, A::SHADER_STORAGE_READ, false);
            let info = [vk::DescriptorBufferInfo { buffer: tables.0.buf, offset: 0, range: vk::WHOLE_SIZE }];
            let write = vk::WriteDescriptorSet::default()
                .dst_set(sets[*set as usize])
                .dst_binding(*binding)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&info);
            unsafe { core.dev.update_descriptor_sets(&[write], &[]) };
        }
        if let Some(ind) = indirect_buffer {
            self.touch_buffer(ind, S::DRAW_INDIRECT, A::INDIRECT_COMMAND_READ, false);
        }
        let pipe = k.0.pipe()?;
        self.keep.push(Held::Kernel(k.0.clone()));
        self.flush();
        Ok((pipe, sets))
    }
}

fn host_barrier() -> vk::MemoryBarrier2<'static> {
    vk::MemoryBarrier2::default()
        .src_stage_mask(S::ALL_TRANSFER | S::COMPUTE_SHADER)
        .src_access_mask(A::TRANSFER_WRITE | A::SHADER_STORAGE_WRITE)
        .dst_stage_mask(S::HOST)
        .dst_access_mask(A::HOST_READ)
}

impl Drop for Commands {
    fn drop(&mut self) {
        // Things are still held only when the list never ran, or when the card was lost: nobody may count on it.
        for h in &self.keep {
            match h {
                Held::Buffer(u) => lock(&u.buffer.touched).doubt(),
                Held::Accel(a) => {
                    lock(&a.touched).doubt();
                    if let Kind::Instances { shapes, .. } = &a.kind {
                        shapes.iter().for_each(|s| lock(&s.0.touched).doubt());
                    }
                }
                Held::Kernel(_) | Held::GraphicsPipeline(_) => {}
            }
        }
        unsafe {
            for p in &self.descriptors {
                self.core.dev.destroy_descriptor_pool(*p, None);
            }
            self.core.dev.destroy_query_pool(self.queries, None);
            self.core.dev.destroy_command_pool(self.pool, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transfer_clear_checks_default_and_explicit_image_intent() -> Result<()> {
        let _device = lock(&crate::device::TEST_DEVICE);
        let gpu = Device::new(crate::DeviceOptions {
            validation: true,
            ..crate::DeviceOptions::default()
        })?;
        use crate::{Format, ImageDesc, ImageUsage};
        let depth = ImageDesc::new(1, 1, Format::Depth32Float);
        let error = gpu.image("transfer depth", ImageDesc {
            usage: Some(ImageUsage::COPY_TO),
            ..depth
        }).err().unwrap();
        assert_eq!(error.code, "gpu.image_usage");

        let mut commands = gpu.commands()?;
        let color = ImageDesc::new(1, 1, Format::Rgba8);
        for desc in [depth, ImageDesc::msaa(1, 1, Format::Rgba8, 4), ImageDesc {
            usage: Some(ImageUsage::STORAGE),
            ..color
        }] {
            let image = gpu.image("no transfer clear", desc)?;
            let error = commands.record(Command::Clear {
                to: &Raw::from(&image),
                color: [0.0; 4],
            }).unwrap_err();
            assert_eq!(error.code, "gpu.image_usage");
        }
        let image = gpu.image("transfer color", color)?;
        commands.record(Command::Clear { to: &Raw::from(&image), color: [0.0; 4] })?;
        let submitted = gpu.submit(commands)?;
        gpu.wait_ticket(submitted.ticket(), std::time::Duration::from_secs(5))?;
        gpu.check()
    }

    #[test]
    fn a_rejected_interleaved_list_publishes_neither_images_nor_a_ticket() -> Result<()> {
        let _device = lock(&crate::device::TEST_DEVICE);
        let gpu = Device::new(crate::DeviceOptions {
            validation: true,
            ..crate::DeviceOptions::default()
        })?;
        let desc = crate::ImageDesc::new(1, 1, crate::Format::Rgba8);
        let a = gpu.image("image A", desc)?;
        let b = gpu.image("image B", desc)?;
        let mut stale = gpu.commands()?;
        stale.record(Command::Clear { to: &Raw::from(&a), color: [1.0; 4] })?;
        stale.record(Command::Clear { to: &Raw::from(&b), color: [1.0; 4] })?;
        stale.record(Command::Clear { to: &Raw::from(&a), color: [0.0; 4] })?;

        // Change B's committed state after recording it. A must stay untouched even
        // if submit checks A before it discovers that B's recorded state is stale.
        let mut intervening = gpu.commands()?;
        intervening.record(Command::Clear { to: &Raw::from(&b), color: [0.0; 4] })?;
        let before = gpu.submit(intervening)?.ticket();
        gpu.wait_ticket(before, std::time::Duration::from_secs(5))?;
        let a_before = *lock(&a.0.touched);
        let b_before = *lock(&b.0.touched);
        assert_eq!(a_before.layout, vk::ImageLayout::UNDEFINED);
        assert_eq!(b_before.layout, vk::ImageLayout::GENERAL);
        assert_eq!(gpu.submit(stale).err().unwrap().code, "gpu.image_order");
        assert!(lock(&a.0.touched).same_image_use(a_before));
        assert!(lock(&b.0.touched).same_image_use(b_before));
        assert_eq!(gpu.done()?, before);
        assert_eq!(
            gpu.submit(gpu.commands()?)?.ticket().number(),
            before.number() + 1
        );
        gpu.check()
    }

    /// The specification asks for it (7.9, host access); the validation layer does not look for it, and the RTX 4090
    /// works without it as well, so only the barrier itself can be tested.
    #[test]
    fn every_way_of_writing_main_memory_is_made_visible_there() {
        let b = host_barrier();
        assert!(b.dst_stage_mask.contains(S::HOST) && b.dst_access_mask.contains(A::HOST_READ));
        for (stage, access) in [
            (S::ALL_TRANSFER, A::TRANSFER_WRITE),
            (S::COMPUTE_SHADER, A::SHADER_STORAGE_WRITE),
        ] {
            assert!(b.src_stage_mask.contains(stage) && b.src_access_mask.contains(access));
        }
    }
}
