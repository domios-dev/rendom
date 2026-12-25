use crate::device::Core;
use crate::{Device, Error, Result};
use ash::vk;
use rendom_shader::{Layout, ParamKind, Shader, hash, write_atomic};
use std::path::Path;
use std::sync::Arc;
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
    pub pipe_layout: vk::PipelineLayout,
    pub pipe: vk::Pipeline,
    from_cache: bool,
    time: Duration,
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
    /// driver: a new process has it in about a millisecond.
    pub fn kernel(&self, s: &Shader) -> Result<Kernel> {
        let core = &self.0.core;
        core.alive()?;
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
                    "Leave out [[vk::push_constant]]: a plain ConstantBuffer may be larger.",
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
        unsafe {
            let mut k = KernelInner {
                core: core.clone(),
                name: s.name.clone(),
                layout: s.layout.clone(),
                hash: s.hash.clone(),
                sets: vec![],
                pipe_layout: vk::PipelineLayout::null(),
                pipe: vk::Pipeline::null(),
                from_cache: false,
                time: Duration::ZERO,
            };
            for set in 0..s
                .layout
                .params
                .iter()
                .filter(|p| descriptor(p.kind).is_some())
                .map(|p| p.set + 1)
                .max()
                .unwrap_or(0)
            {
                let b: Vec<_> = s
                    .layout
                    .params
                    .iter()
                    .filter(|p| p.set == set)
                    .filter_map(|p| {
                        Some(
                            vk::DescriptorSetLayoutBinding::default()
                                .binding(p.binding)
                                .descriptor_type(descriptor(p.kind)?)
                                .descriptor_count(1)
                                .stage_flags(vk::ShaderStageFlags::COMPUTE),
                        )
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

            let cache = core
                .dev
                .create_pipeline_cache(
                    &vk::PipelineCacheCreateInfo::default().initial_data(&old),
                    None,
                )
                .map_err(err)?;
            let module = core
                .dev
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&s.spirv), None);
            let made = module.and_then(|m| {
                let mut whole = vk::PipelineCreationFeedback::default();
                let mut stage = [vk::PipelineCreationFeedback::default()];
                let mut feedback = vk::PipelineCreationFeedbackCreateInfo::default()
                    .pipeline_creation_feedback(&mut whole)
                    .pipeline_stage_creation_feedbacks(&mut stage);
                let entry = vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(m)
                    .name(c"main");
                let name = std::ffi::CString::new(s.entry.as_str()).unwrap_or_default();
                // DISPATCH_BASE: a pass can be cut into parts that keep the thread numbers of the whole
                let ci = vk::ComputePipelineCreateInfo::default()
                    .layout(k.pipe_layout)
                    .stage(entry.name(&name))
                    .flags(vk::PipelineCreateFlags::DISPATCH_BASE)
                    .push_next(&mut feedback);
                let r = core
                    .dev
                    .create_compute_pipelines(cache, &[ci], None)
                    .map(|p| p[0])
                    .map_err(|(_, r)| r);
                core.dev.destroy_shader_module(m, None);
                k.from_cache = whole
                    .flags
                    .contains(vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT);
                r
            });
            let data = core.dev.get_pipeline_cache_data(cache);
            core.dev.destroy_pipeline_cache(cache, None);
            k.pipe = made.map_err(err)?;
            // A cache that cannot be written only costs time at the next start; the kernel is good.
            if let (Some(f), Ok(d)) = (file, data)
                && d != old
            {
                let digest = hash([&d[..]]);
                write_atomic(&f, &[digest.as_bytes(), &d].concat()).ok();
            }
            k.time = start.elapsed();
            Ok(Kernel(Arc::new(k)))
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
    /// Did the driver take it from our file?
    pub fn from_cache(&self) -> bool {
        self.0.from_cache
    }
    /// How long the driver took.
    pub fn time(&self) -> Duration {
        self.0.time
    }
}

impl Drop for KernelInner {
    fn drop(&mut self) {
        unsafe {
            self.core.dev.destroy_pipeline(self.pipe, None);
            self.core
                .dev
                .destroy_pipeline_layout(self.pipe_layout, None);
            for s in &self.sets {
                self.core.dev.destroy_descriptor_set_layout(*s, None);
            }
        }
    }
}
