use crate::device::{Core, lock};
use crate::{Buffer, Device, Error, Result};
use ash::vk;
use rendom_shader::{Layout, ParamKind, Shader, hash, write_atomic};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Weak, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// A shader made ready for the card.
#[derive(Clone)]
pub struct Kernel(pub(crate) Arc<KernelInner>);

pub(crate) struct KernelInner {
    core: Arc<Core>,
    pub name: String,
    pub layout: Layout,
    pub hash: String,
    pub sets: Vec<vk::DescriptorSetLayout>,
    /// Large constants of the shader: set, binding and the buffer they lie in.
    pub tables: Option<(u32, u32, Buffer)>,
    pub pipe_layout: vk::PipelineLayout,
    made: OnceLock<Made>,
    thread: Mutex<Option<JoinHandle<Made>>>,
}

/// A pipeline of the driver.
#[derive(Clone, Copy)]
struct Made {
    pipe: std::result::Result<vk::Pipeline, vk::Result>,
    from_cache: bool,
    time: Duration,
}

/// What the driver needs for it, also on another thread.
struct Work {
    core: Arc<Core>,
    layout: vk::PipelineLayout,
    spirv: Arc<[u32]>,
    entry: std::ffi::CString,
    file: Option<PathBuf>,
    old: Vec<u8>,
    start: Instant,
}

/// So many shaders at once in the driver: the few large ones of a film beside each other, and cores left for others.
const AT_ONCE: usize = 6;
static FREE: (Mutex<usize>, Condvar) = (Mutex::new(AT_ONCE), Condvar::new());

struct Turn;

impl Turn {
    fn new() -> Self {
        let mut free = lock(&FREE.0);
        while *free == 0 {
            free = FREE.1.wait(free).unwrap_or_else(|e| e.into_inner());
        }
        *free -= 1;
        Self
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        *lock(&FREE.0) += 1;
        FREE.1.notify_one();
    }
}

impl Work {
    /// # Safety
    /// The layout is alive and fits the shader.
    unsafe fn pipeline(self) -> Made {
        let mut from_cache = false;
        let dev = &self.core.dev;
        let mut make = || unsafe {
            let info = vk::PipelineCacheCreateInfo::default().initial_data(&self.old);
            let cache = dev.create_pipeline_cache(&info, None)?;
            let module = dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&self.spirv), None);
            let made = module.and_then(|m| {
                let mut whole = vk::PipelineCreationFeedback::default();
                let mut stage = [vk::PipelineCreationFeedback::default()];
                let mut feedback = vk::PipelineCreationFeedbackCreateInfo::default()
                    .pipeline_creation_feedback(&mut whole)
                    .pipeline_stage_creation_feedbacks(&mut stage);
                let entry = vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(m)
                    .name(&self.entry);
                // DISPATCH_BASE: a pass can be cut into parts that keep the thread numbers of the whole
                let ci = vk::ComputePipelineCreateInfo::default()
                    .layout(self.layout)
                    .stage(entry)
                    .flags(vk::PipelineCreateFlags::DISPATCH_BASE)
                    .push_next(&mut feedback);
                let made = dev.create_compute_pipelines(cache, &[ci], None).map(|p| p[0]).map_err(|(_, r)| r);
                dev.destroy_shader_module(m, None);
                from_cache = whole
                    .flags
                    .contains(vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT);
                made
            });
            let data = dev.get_pipeline_cache_data(cache);
            dev.destroy_pipeline_cache(cache, None);
            let made = made?;
            // A cache that cannot be written only costs time at the next start; the kernel is good.
            if let (Some(f), Ok(d)) = (&self.file, data)
                && d != self.old
            {
                let digest = hash([&d[..]]);
                write_atomic(f, &[digest.as_bytes(), &d].concat()).ok();
            }
            Ok(made)
        };
        let pipe = make();
        Made { pipe, from_cache, time: self.start.elapsed() }
    }
}

pub(crate) fn descriptor(kind: ParamKind) -> Option<vk::DescriptorType> {
    Some(match kind {
        ParamKind::Push { .. } => return None,
        ParamKind::Constants { .. } => vk::DescriptorType::UNIFORM_BUFFER,
        ParamKind::Buffer { .. } => vk::DescriptorType::STORAGE_BUFFER,
        ParamKind::Image => vk::DescriptorType::STORAGE_IMAGE,
        ParamKind::Texture => vk::DescriptorType::SAMPLED_IMAGE,
        ParamKind::Sampler => vk::DescriptorType::SAMPLER,
        ParamKind::Accel => vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
    })
}

/// Programs before this one kept the bare bytes as `.bin`. Another name keeps the two from spoiling each other's files.
///
/// What the driver gave us for a pipeline, if the file still holds just that: a digest stands in front. The driver may
/// trust these bytes, so it never sees damaged ones; whether they are from it, it finds out itself.
fn kept(file: &Path) -> Option<Vec<u8>> {
    let bytes = std::fs::read(file).ok()?;
    let (digest, data) = bytes.split_at_checked(DIGEST)?;
    (hash([data]).as_bytes() == digest).then(|| data.to_vec())
}

/// Letters of a digest.
const DIGEST: usize = 64;

impl Device {
    /// Hands the shader to the driver. The result is kept on disk under the hash of the SPIR-V and the version of the
    /// driver: a new process has it in about a millisecond. While somebody holds the kernel of the same shader, that one
    /// is given again.
    pub fn kernel(&self, s: &Shader) -> Result<Kernel> {
        self.make(s, false)
    }

    /// The same without waiting for the driver, which works on several shaders at once. The first use waits, and tells
    /// what went wrong; so does [`Kernel::wait`].
    pub fn kernel_ahead(&self, s: &Shader) -> Result<Kernel> {
        self.make(s, true)
    }

    fn make(&self, s: &Shader, later: bool) -> Result<Kernel> {
        let core = &self.0.core;
        core.alive()?;
        let words = self.shader_words(s)?;
        let same = |k: &Kernel| k.0.name == s.name && k.0.layout == s.layout && k.0.made.get().is_none_or(|made| made.pipe.is_ok());
        let held = lock(&self.0.kernels).get(&s.hash).and_then(Weak::upgrade).map(Kernel);
        if let Some(kernel) = held.filter(same) {
            if !later {
                kernel.wait()?;
            }
            return Ok(kernel);
        }
        let start = Instant::now();
        let most = core.limits.max_push_constants_size;
        for p in &s.layout.params {
            if let ParamKind::Push { size } = p.kind
                && size > most
            {
                return Err(Error::new(
                    "gpu.constants_size",
                    format!(
                        "'{}' of {} is a push constant of {size} bytes; the card takes at most {most}",
                        p.name, s.name
                    ),
                    "Leave out RENDOM_PUSH_CONSTANT: a plain ConstantBuffer may be larger.",
                ));
            }
        }
        let what = format!("make a pipeline of {}", s.name);
        let err = |r| core.error(&what, r);
        let file = core
            .options
            .cache
            .as_ref()
            .map(|d| d.join(&core.pipeline_key).join(format!("{}.pipe", s.hash)));
        let old = file.as_deref().and_then(kept).unwrap_or_default();
        let tables = match &s.tables {
            Some(t) => Some((t.set, t.binding, self.upload(&format!("tables of {}", s.name), &t.words)?)),
            None => None,
        };
        unsafe {
            let mut k = KernelInner {
                core: core.clone(),
                name: s.name.clone(),
                layout: s.layout.clone(),
                hash: s.hash.clone(),
                sets: vec![],
                tables,
                pipe_layout: vk::PipelineLayout::null(),
                made: OnceLock::new(),
                thread: Mutex::new(None),
            };
            let given = s.layout.params.iter().filter_map(|p| Some((p.set, p.binding, descriptor(p.kind)?)));
            let own = k.tables.iter().map(|(set, binding, _)| (*set, *binding, vk::DescriptorType::STORAGE_BUFFER));
            let all: Vec<_> = given.chain(own).collect();
            for set in 0..all.iter().map(|(set, ..)| set + 1).max().unwrap_or(0) {
                let b: Vec<_> = all
                    .iter()
                    .filter(|(of, ..)| *of == set)
                    .map(|(_, binding, kind)| {
                        vk::DescriptorSetLayoutBinding::default()
                            .binding(*binding)
                            .descriptor_type(*kind)
                            .descriptor_count(1)
                            .stage_flags(vk::ShaderStageFlags::COMPUTE)
                    })
                    .collect();
                k.sets.push(
                    core.dev
                        .create_descriptor_set_layout(
                            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&b),
                            None,
                        )
                        .map_err(err)?,
                );
            }
            let push: Vec<_> = s
                .layout
                .params
                .iter()
                .filter_map(|p| {
                    if let ParamKind::Push { size } = p.kind {
                        Some(
                            vk::PushConstantRange::default()
                                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                                .size(size.next_multiple_of(4)),
                        )
                    } else {
                        None
                    }
                })
                .collect();
            k.pipe_layout = core
                .dev
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&k.sets)
                        .push_constant_ranges(&push),
                    None,
                )
                .map_err(err)?;

            let work = Work {
                core: core.clone(),
                layout: k.pipe_layout,
                spirv: words.into(),
                entry: std::ffi::CString::new(s.entry.as_str()).unwrap_or_default(),
                file,
                old,
                start,
            };
            if later {
                let run = move || {
                    let _turn = Turn::new();
                    // SAFETY: the kernel lets go of its layout only after this thread has ended.
                    work.pipeline()
                };
                let thread = std::thread::Builder::new().name("driver".into()).spawn(run);
                k.thread = Mutex::new(Some(thread.map_err(|_| err(vk::Result::ERROR_OUT_OF_HOST_MEMORY))?));
            } else {
                k.made.set(work.pipeline()).ok();
            }
            let k = Kernel(Arc::new(k));
            let mut held = lock(&self.0.kernels);
            held.retain(|_, kernel| kernel.strong_count() > 0);
            held.insert(s.hash.clone(), Arc::downgrade(&k.0));
            drop(held);
            if !later {
                k.wait()?;
            }
            Ok(k)
        }
    }
}

impl Kernel {
    pub fn name(&self) -> &str {
        &self.0.name
    }
    pub fn layout(&self) -> &Layout {
        &self.0.layout
    }
    /// Hash of the SPIR-V: the same shader has the same hash in every process.
    pub fn hash(&self) -> &str {
        &self.0.hash
    }
    /// Until the driver is done.
    pub fn wait(&self) -> Result<()> {
        self.0.pipe().map(|_| ())
    }
    /// Did the driver take it from our file? Waits for it.
    pub fn from_cache(&self) -> bool {
        self.0.made().from_cache
    }
    /// How long the driver took, the time it had no core for this one included. Waits for it.
    pub fn time(&self) -> Duration {
        self.0.made().time
    }
}

impl KernelInner {
    fn made(&self) -> Made {
        *self.made.get_or_init(|| {
            let thread = lock(&self.thread).take();
            let made = thread.and_then(|thread| thread.join().ok());
            made.unwrap_or(Made { pipe: Err(vk::Result::ERROR_UNKNOWN), from_cache: false, time: Duration::ZERO })
        })
    }

    pub fn pipe(&self) -> Result<vk::Pipeline> {
        let what = || format!("make a pipeline of {}", self.name);
        self.made().pipe.map_err(|r| self.core.error(&what(), r))
    }
}

impl Drop for KernelInner {
    fn drop(&mut self) {
        let pipe = self.made().pipe.unwrap_or_default();
        unsafe {
            self.core.dev.destroy_pipeline(pipe, None);
            self.core
                .dev
                .destroy_pipeline_layout(self.pipe_layout, None);
            for s in &self.sets {
                self.core.dev.destroy_descriptor_set_layout(*s, None);
            }
        }
    }
}
