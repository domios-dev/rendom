//! Vulkan 1.3 dynamic rendering graphics pipelines and raster draw passes.
//!
//! Isolated from compute passes in `commands.rs`: uses core Vulkan 1.3 `vkCmdBeginRendering`
//! with hardware 4x MSAA color/depth attachments and vertex-pulling indexed/instanced draws.

use crate::commands::Held;
use crate::device::Core;
use crate::kernel::descriptor;
use crate::{Binding, Buffer, Commands, Device, Error, Format, Image, Result};
use ash::vk;
use rendom_shader::{Layout, Param, ParamKind, Shader, hash, write_atomic};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::ffi::CString;
use std::path::Path;
use std::sync::Arc;

type S = vk::PipelineStageFlags2;
type A = vk::AccessFlags2;

/// Depth comparison operator for a graphics pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompareOp {
    Less,
    LessOrEqual,
    Greater,
    GreaterOrEqual,
    Always,
}

impl CompareOp {
    fn vk(self) -> vk::CompareOp {
        match self {
            CompareOp::Less => vk::CompareOp::LESS,
            CompareOp::LessOrEqual => vk::CompareOp::LESS_OR_EQUAL,
            CompareOp::Greater => vk::CompareOp::GREATER,
            CompareOp::GreaterOrEqual => vk::CompareOp::GREATER_OR_EQUAL,
            CompareOp::Always => vk::CompareOp::ALWAYS,
        }
    }
}

/// Blending mode for a graphics pipeline's colour attachments.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BlendMode {
    /// No blending (overwrite attachment).
    #[default]
    None,
    /// Premultiplied alpha blending: `out = src + (1 - src.a) * dst`.
    Premultiplied,
}

/// Description of a dynamic-rendering graphics pipeline (vertex-pulling, triangle list).
pub struct GraphicsPipelineDesc<'a> {
    pub name: &'a str,
    pub vertex: &'a Shader,
    pub fragment: &'a Shader,
    pub color_formats: &'a [Format],
    pub depth_format: Option<Format>,
    pub samples: u32,
    pub cull_back: bool,
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_compare: CompareOp,
    pub blend: BlendMode,
}

/// A compiled Vulkan 1.3 dynamic rendering graphics pipeline.
#[derive(Clone)]
pub struct GraphicsPipeline(pub(crate) Arc<GraphicsPipelineInner>);

pub(crate) struct GraphicsPipelineInner {
    core: Arc<Core>,
    pub name: String,
    pub layout: Layout,
    pub hash: String,
    pub sets: Vec<vk::DescriptorSetLayout>,
    pub pipe_layout: vk::PipelineLayout,
    pub pipe: vk::Pipeline,
    pub _push_size: u32,
}

impl GraphicsPipeline {
    pub fn name(&self) -> &str {
        &self.0.name
    }
    pub fn layout(&self) -> &Layout {
        &self.0.layout
    }
    pub fn hash(&self) -> &str {
        &self.0.hash
    }
}

impl Drop for GraphicsPipelineInner {
    fn drop(&mut self) {
        unsafe {
            self.core.dev.destroy_pipeline(self.pipe, None);
            self.core.dev.destroy_pipeline_layout(self.pipe_layout, None);
            for s in &self.sets {
                self.core.dev.destroy_descriptor_set_layout(*s, None);
            }
        }
    }
}

/// Clear colour for a dynamic rendering colour attachment.
#[derive(Clone, Copy, Debug)]
pub enum ClearColor {
    Float([f32; 4]),
    Uint([u32; 4]),
}

impl ClearColor {
    fn vk(self) -> vk::ClearColorValue {
        match self {
            ClearColor::Float(float32) => vk::ClearColorValue { float32 },
            ClearColor::Uint(uint32) => vk::ClearColorValue { uint32 },
        }
    }
}

/// One colour attachment of a dynamic rendering pass.
#[derive(Clone)]
pub struct ColorAttachment<I = Image> {
    pub image: I,
    pub clear: Option<ClearColor>,
    pub store: bool,
}

/// Depth attachment of a dynamic rendering pass.
#[derive(Clone)]
pub struct DepthAttachment<I = Image> {
    pub image: I,
    pub clear: Option<f32>,
    pub store: bool,
}

/// Indexed, indirect, or non-indexed draw geometry inside a dynamic rendering pass.
#[derive(Clone)]
pub enum DrawGeometry<B = Buffer> {
    Indexed {
        index_buffer: B,
        index_offset: u32,
        index_count: u32,
        vertex_offset: i32,
        instance_count: u32,
        first_instance: u32,
    },
    IndexedIndirect {
        index_buffer: B,
        indirect_buffer: B,
        offset: u64,
        draw_count: u32,
        stride: u32,
    },
    Indirect {
        indirect_buffer: B,
        offset: u64,
        draw_count: u32,
        stride: u32,
    },
    Direct {
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    },
}

impl<B> DrawGeometry<B> {
    pub(crate) fn try_map<T>(&self, mut map: impl FnMut(&B) -> Result<T>) -> Result<DrawGeometry<T>> {
        Ok(match *self {
            Self::Indexed { ref index_buffer, index_offset, index_count, vertex_offset, instance_count, first_instance } =>
                DrawGeometry::Indexed { index_buffer: map(index_buffer)?, index_offset, index_count, vertex_offset, instance_count, first_instance },
            Self::IndexedIndirect { ref index_buffer, ref indirect_buffer, offset, draw_count, stride } =>
                DrawGeometry::IndexedIndirect { index_buffer: map(index_buffer)?, indirect_buffer: map(indirect_buffer)?, offset, draw_count, stride },
            Self::Indirect { ref indirect_buffer, offset, draw_count, stride } =>
                DrawGeometry::Indirect { indirect_buffer: map(indirect_buffer)?, offset, draw_count, stride },
            Self::Direct { vertex_count, instance_count, first_vertex, first_instance } =>
                DrawGeometry::Direct { vertex_count, instance_count, first_vertex, first_instance },
        })
    }
}

const DIGEST: usize = 64;

fn kept(file: &Path) -> Option<Vec<u8>> {
    let bytes = std::fs::read(file).ok()?;
    let (digest, data) = bytes.split_at_checked(DIGEST)?;
    (hash([data]).as_bytes() == digest).then(|| data.to_vec())
}

fn sample_count_flag(samples: u32, name: &str) -> Result<vk::SampleCountFlags> {
    match samples {
        0 | 1 => Ok(vk::SampleCountFlags::TYPE_1),
        2 => Ok(vk::SampleCountFlags::TYPE_2),
        4 => Ok(vk::SampleCountFlags::TYPE_4),
        8 => Ok(vk::SampleCountFlags::TYPE_8),
        n => Err(Error::new(
            "gpu.pipeline_samples",
            format!("Pipeline '{name}' asked for {n} MSAA samples"),
            "Use 1, 2, 4 or 8 samples.",
        )),
    }
}

/// Merges parameter layouts from vertex and fragment shaders, validating matching bindings.
pub(crate) fn merge_layouts(name: &str, vertex: &Layout, fragment: &Layout) -> Result<(Layout, u32)> {
    let mut params: Vec<Param> = Vec::new();
    let mut push_size = 0u32;
    for p in vertex.params.iter().chain(&fragment.params) {
        if let ParamKind::Push { size } = p.kind {
            push_size = push_size.max(size);
        }
        if let Some(existing) = params.iter().find(|e| e.name == p.name) {
            if existing.set != p.set || existing.binding != p.binding || existing.kind != p.kind {
                return Err(Error::new(
                    "gpu.graphics_layout",
                    format!(
                        "Pipeline '{name}' has conflicting binding for '{}' between vertex and fragment stages",
                        p.name
                    ),
                    "Declare shared parameters with identical types and bindings in both stages.",
                ));
            }
            continue;
        }
        params.push(p.clone());
    }
    Ok((
        Layout {
            threads: [1, 1, 1],
            params,
        },
        push_size,
    ))
}

impl Device {
    /// Creates a Vulkan 1.3 dynamic rendering graphics pipeline.
    pub fn graphics_pipeline(&self, desc: &GraphicsPipelineDesc<'_>) -> Result<GraphicsPipeline> {
        let core = &self.0.core;
        core.alive()?;
        let vertex = self.shader_words(desc.vertex)?;
        let fragment = self.shader_words(desc.fragment)?;
        let samples = sample_count_flag(desc.samples, desc.name)?;
        let (layout, push_size) = merge_layouts(desc.name, &desc.vertex.layout, &desc.fragment.layout)?;
        let most = core.limits.max_push_constants_size;
        if push_size > most {
            return Err(Error::new(
                "gpu.constants_size",
                format!(
                    "Pipeline '{}' has push constants of {push_size} bytes; the card takes at most {most}",
                    desc.name
                ),
                "Use a ConstantBuffer instead of push constants.",
            ));
        }
        let what = format!("make graphics pipeline '{}'", desc.name);
        let err = |r| core.error(&what, r);

        let mut key_parts: Vec<u8> = Vec::new();
        key_parts.extend_from_slice(b"gfx-v1:");
        key_parts.extend_from_slice(desc.vertex.hash.as_bytes());
        key_parts.push(b':');
        key_parts.extend_from_slice(desc.fragment.hash.as_bytes());
        for f in desc.color_formats {
            key_parts.extend_from_slice(&f.vk().as_raw().to_le_bytes());
        }
        key_parts.extend_from_slice(&desc.depth_format.map_or(0i32, |f| f.vk().as_raw()).to_le_bytes());
        key_parts.push(desc.samples as u8);
        key_parts.push(u8::from(desc.cull_back));
        key_parts.push(u8::from(desc.depth_test));
        key_parts.push(u8::from(desc.depth_write));
        key_parts.push(desc.depth_compare as u8);
        key_parts.push(desc.blend as u8);
        let pipe_hash = hash([&key_parts[..]]);
        let cache_file = core
            .options
            .cache
            .as_ref()
            .map(|d| d.join(&core.pipeline_key).join(format!("{pipe_hash}.gpipe")));
        let old_cache = cache_file.as_deref().and_then(kept).unwrap_or_default();

        let vs_entry = CString::new(desc.vertex.entry.as_str()).unwrap_or_default();
        let fs_entry = CString::new(desc.fragment.entry.as_str()).unwrap_or_default();

        unsafe {
            // Group descriptor bindings by (set, binding) -> type.
            let mut by_set: BTreeMap<u32, BTreeMap<u32, vk::DescriptorType>> = BTreeMap::new();
            for p in &layout.params {
                if let Some(ty) = descriptor(p.kind) {
                    by_set.entry(p.set).or_default().insert(p.binding, ty);
                }
            }
            let set_count = by_set.keys().next_back().map_or(0, |k| k + 1);
            let mut sets = Vec::with_capacity(set_count as usize);
            let stage_flags = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
            for set in 0..set_count {
                let bindings: Vec<_> = by_set
                    .get(&set)
                    .into_iter()
                    .flatten()
                    .map(|(&binding, &ty)| {
                        vk::DescriptorSetLayoutBinding::default()
                            .binding(binding)
                            .descriptor_type(ty)
                            .descriptor_count(1)
                            .stage_flags(stage_flags)
                    })
                    .collect();
                sets.push(
                    core.dev
                        .create_descriptor_set_layout(
                            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                            None,
                        )
                        .map_err(err)?,
                );
            }
            let push_ranges: Vec<_> = if push_size > 0 {
                vec![
                    vk::PushConstantRange::default()
                        .stage_flags(stage_flags)
                        .offset(0)
                        .size(push_size.next_multiple_of(4)),
                ]
            } else {
                Vec::new()
            };
            let pipe_layout = core
                .dev
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&sets)
                        .push_constant_ranges(&push_ranges),
                    None,
                )
                .map_err(|r| {
                    for s in &sets {
                        core.dev.destroy_descriptor_set_layout(*s, None);
                    }
                    err(r)
                })?;

            let make_module = |spirv: &[u32]| {
                core.dev
                    .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(spirv), None)
                    .map_err(err)
            };
            let vs_mod = match make_module(vertex) {
                Ok(m) => m,
                Err(e) => {
                    core.dev.destroy_pipeline_layout(pipe_layout, None);
                    for s in &sets {
                        core.dev.destroy_descriptor_set_layout(*s, None);
                    }
                    return Err(e);
                }
            };
            let fs_mod = match make_module(fragment) {
                Ok(m) => m,
                Err(e) => {
                    core.dev.destroy_shader_module(vs_mod, None);
                    core.dev.destroy_pipeline_layout(pipe_layout, None);
                    for s in &sets {
                        core.dev.destroy_descriptor_set_layout(*s, None);
                    }
                    return Err(e);
                }
            };

            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(vs_mod)
                    .name(&vs_entry),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(fs_mod)
                    .name(&fs_entry),
            ];
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
            let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport_state = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(if desc.cull_back {
                    vk::CullModeFlags::BACK
                } else {
                    vk::CullModeFlags::NONE
                })
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                .line_width(1.0);
            let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(samples)
                .sample_shading_enable(false);
            let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(desc.depth_test)
                .depth_write_enable(desc.depth_write)
                .depth_compare_op(desc.depth_compare.vk());
            let blend_attachments: Vec<_> = desc
                .color_formats
                .iter()
                .map(|_| match desc.blend {
                    BlendMode::None => vk::PipelineColorBlendAttachmentState::default()
                        .color_write_mask(vk::ColorComponentFlags::RGBA)
                        .blend_enable(false),
                    BlendMode::Premultiplied => vk::PipelineColorBlendAttachmentState::default()
                        .color_write_mask(vk::ColorComponentFlags::RGBA)
                        .blend_enable(true)
                        .src_color_blend_factor(vk::BlendFactor::ONE)
                        .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                        .color_blend_op(vk::BlendOp::ADD)
                        .src_alpha_blend_factor(vk::BlendFactor::ONE)
                        .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                        .alpha_blend_op(vk::BlendOp::ADD),
                })
                .collect();
            let color_blending = vk::PipelineColorBlendStateCreateInfo::default()
                .attachments(&blend_attachments);
            let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dynamic_state =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

            let vk_color_formats: Vec<_> = desc.color_formats.iter().map(|f| f.vk()).collect();
            let mut rendering = vk::PipelineRenderingCreateInfo::default()
                .color_attachment_formats(&vk_color_formats);
            if let Some(df) = desc.depth_format {
                rendering = rendering.depth_attachment_format(df.vk());
            }

            let cache = core
                .dev
                .create_pipeline_cache(
                    &vk::PipelineCacheCreateInfo::default().initial_data(&old_cache),
                    None,
                )
                .ok();
            let ci = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly)
                .viewport_state(&viewport_state)
                .rasterization_state(&rasterizer)
                .multisample_state(&multisampling)
                .depth_stencil_state(&depth_stencil)
                .color_blend_state(&color_blending)
                .dynamic_state(&dynamic_state)
                .layout(pipe_layout)
                .push_next(&mut rendering);

            let created = core
                .dev
                .create_graphics_pipelines(cache.unwrap_or(vk::PipelineCache::null()), &[ci], None)
                .map(|p| p[0])
                .map_err(|(_, r)| err(r));

            core.dev.destroy_shader_module(fs_mod, None);
            core.dev.destroy_shader_module(vs_mod, None);
            if let Some(c) = cache {
                if created.is_ok()
                    && let (Some(f), Ok(d)) = (&cache_file, core.dev.get_pipeline_cache_data(c))
                    && d != old_cache
                {
                    let digest = hash([&d[..]]);
                    write_atomic(f, &[digest.as_bytes(), &d].concat()).ok();
                }
                core.dev.destroy_pipeline_cache(c, None);
            }

            let pipe = match created {
                Ok(p) => p,
                Err(e) => {
                    core.dev.destroy_pipeline_layout(pipe_layout, None);
                    for s in &sets {
                        core.dev.destroy_descriptor_set_layout(*s, None);
                    }
                    return Err(e);
                }
            };

            Ok(GraphicsPipeline(Arc::new(GraphicsPipelineInner {
                core: core.clone(),
                name: desc.name.into(),
                layout,
                hash: pipe_hash,
                sets,
                pipe_layout,
                pipe,
                _push_size: push_size,
            })))
        }
    }
}

struct PreparedDraw {
    pipeline: GraphicsPipeline,
    sets: Vec<vk::DescriptorSet>,
    push: Option<Arc<[u8]>>,
    geometry: DrawGeometry,
}

impl Commands {
    pub(crate) fn render_with<'a>(
        &mut self,
        width: u32,
        height: u32,
        colors: &[ColorAttachment],
        depth: Option<&DepthAttachment>,
        draws: impl ExactSizeIterator<Item = (&'a GraphicsPipeline, &'a [Option<Binding>], &'a DrawGeometry)>,
    ) -> Result<()> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        let core = self.core.clone();
        let gfx_stages = S::VERTEX_SHADER | S::FRAGMENT_SHADER;
        let mut prepared = Vec::with_capacity(draws.len());
        let mut input_images = Vec::new();
        let mut matched = Vec::new();

        // Phase 1: validate, hold, allocate descriptors, update descriptors, and record barriers BEFORE begin_rendering.
        for (pipeline, bindings, geometry) in draws {
            let p_inner = &pipeline.0;
            matched.clear();
            matched.reserve(p_inner.layout.params.len());
            for (index, param) in p_inner.layout.params.iter().enumerate() {
                let missing = |has: &str| {
                    Error::new(
                        "gpu.binding",
                        format!("{} wants '{}' ({:?}) and {has}", p_inner.name, param.name, param.kind),
                        format!("Give it a value under the name '{}'.", param.name),
                    )
                };
                let given = bindings
                    .get(index).and_then(Option::as_ref)
                    .ok_or_else(|| missing("got nothing"))?;
                match (param.kind, given) {
                    (ParamKind::Push { size } | ParamKind::Constants { size }, Binding::Constants(bytes)) => {
                        if bytes.len() != size as usize {
                            return Err(Error::new(
                                "gpu.constants_size",
                                format!(
                                    "{} wants {size} bytes for '{}' and got {}",
                                    p_inner.name,
                                    param.name,
                                    bytes.len()
                                ),
                                "Match the Rust #[repr(C)] struct to the Slang ConstantBuffer.",
                            ));
                        }
                    }
                    (ParamKind::Buffer { .. }, Binding::Buffer(_))
                    | (ParamKind::Image | ParamKind::Texture, Binding::Image(_))
                    | (ParamKind::Sampler, Binding::Sampler(_))
                    | (ParamKind::Accel, Binding::Accel(_)) => {}
                    _ => return Err(missing("got something of another kind")),
                }
                matched.push((param, given));
            }
            let sets = p_inner
                .sets
                .iter()
                .map(|l| self.descriptor_set(*l))
                .collect::<Result<Vec<_>>>()?;

            let mut push: Option<Arc<[u8]>> = None;
            for (param, given) in &matched {
                let write = vk::WriteDescriptorSet::default()
                    .dst_binding(param.binding)
                    .descriptor_count(1);
                let write = match (descriptor(param.kind), sets.get(param.set as usize)) {
                    (Some(t), Some(s)) => write.dst_set(*s).descriptor_type(t),
                    _ => write,
                };
                let done = |w: vk::WriteDescriptorSet| unsafe {
                    core.dev.update_descriptor_sets(&[w], &[]);
                };
                match (param.kind, given) {
                    (ParamKind::Push { .. }, Binding::Constants(bytes)) => {
                        push = Some(bytes.clone());
                    }
                    (ParamKind::Constants { size }, Binding::Constants(bytes)) => {
                        let (buffer, offset) = self.arena(bytes)?;
                        done(write.buffer_info(&[vk::DescriptorBufferInfo {
                            buffer,
                            offset,
                            range: size as u64,
                        }]));
                    }
                    (ParamKind::Buffer { writable, .. }, Binding::Buffer(b)) => {
                        self.hold(b, writable)?;
                        let access = if writable {
                            A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE
                        } else {
                            A::SHADER_STORAGE_READ
                        };
                        self.touch_buffer(b, gfx_stages, access, writable);
                        done(write.buffer_info(&[vk::DescriptorBufferInfo {
                            buffer: b.0.buf,
                            offset: 0,
                            range: vk::WHOLE_SIZE,
                        }]));
                    }
                    (ParamKind::Image | ParamKind::Texture, Binding::Image(img)) => {
                        let storage = param.kind == ParamKind::Image;
                        let layout = if !storage && (img.desc().samples > 1 || img.desc().format.is_depth()) {
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                        } else {
                            vk::ImageLayout::GENERAL
                        };
                        input_images.push((
                            img,
                            gfx_stages,
                            if storage {
                                A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE
                            } else {
                                A::SHADER_SAMPLED_READ
                            },
                            storage,
                            layout,
                        ));
                        done(write.image_info(&[vk::DescriptorImageInfo {
                            sampler: vk::Sampler::null(),
                            image_view: img.0.view,
                            image_layout: layout,
                        }]));
                    }
                    (ParamKind::Sampler, Binding::Sampler(f)) => {
                        done(write.image_info(&[vk::DescriptorImageInfo {
                            sampler: core.samplers[f.index()],
                            ..Default::default()
                        }]));
                    }
                    (ParamKind::Accel, Binding::Accel(a)) => {
                        self.touch_accel(a, gfx_stages, A::ACCELERATION_STRUCTURE_READ_KHR, false);
                        let h = [a.0.handle];
                        let mut n = vk::WriteDescriptorSetAccelerationStructureKHR::default()
                            .acceleration_structures(&h);
                        done(write.push_next(&mut n));
                    }
                    _ => unreachable!(),
                }
            }
            match geometry {
                DrawGeometry::Indexed { index_buffer, .. } => {
                    self.hold(index_buffer, false)?;
                    self.touch_buffer(index_buffer, S::INDEX_INPUT, A::INDEX_READ, false);
                }
                DrawGeometry::IndexedIndirect {
                    index_buffer,
                    indirect_buffer,
                    offset,
                    draw_count,
                    stride,
                } => {
                    if *draw_count > 0 {
                        let cmd_size = size_of::<vk::DrawIndexedIndirectCommand>() as u64;
                        let need = if *draw_count == 1 {
                            cmd_size
                        } else {
                            u64::from(*stride) * u64::from(*draw_count - 1) + cmd_size
                        };
                        if !offset.is_multiple_of(4)
                            || (*draw_count > 1 && (!stride.is_multiple_of(4) || u64::from(*stride) < cmd_size))
                            || !indirect_buffer.holds(*offset, need)
                        {
                            return Err(Error::new(
                                "gpu.buffer_size",
                                format!(
                                    "Indexed indirect draw ({draw_count} cmds, stride {stride}) at {offset} does not fit in '{}' ({} bytes)",
                                    indirect_buffer.name(),
                                    indirect_buffer.size()
                                ),
                                "Use a 4-byte aligned offset, stride >= 20, and an indirect buffer large enough for draw_count commands.",
                            ));
                        }
                    }
                    self.hold(index_buffer, false)?;
                    self.hold(indirect_buffer, false)?;
                    self.touch_buffer(index_buffer, S::INDEX_INPUT, A::INDEX_READ, false);
                    self.touch_buffer(
                        indirect_buffer,
                        S::DRAW_INDIRECT,
                        A::INDIRECT_COMMAND_READ,
                        false,
                    );
                }
                DrawGeometry::Indirect {
                    indirect_buffer,
                    offset,
                    draw_count,
                    stride,
                } => {
                    if *draw_count > 0 {
                        let cmd_size = size_of::<vk::DrawIndirectCommand>() as u64;
                        let need = if *draw_count == 1 {
                            cmd_size
                        } else {
                            u64::from(*stride) * u64::from(*draw_count - 1) + cmd_size
                        };
                        if !offset.is_multiple_of(4)
                            || (*draw_count > 1 && (!stride.is_multiple_of(4) || u64::from(*stride) < cmd_size))
                            || !indirect_buffer.holds(*offset, need)
                        {
                            return Err(Error::new(
                                "gpu.buffer_size",
                                format!(
                                    "Indirect draw ({draw_count} cmds, stride {stride}) at {offset} does not fit in '{}' ({} bytes)",
                                    indirect_buffer.name(),
                                    indirect_buffer.size()
                                ),
                                "Use a 4-byte aligned offset, stride >= 16, and an indirect buffer large enough for draw_count commands.",
                            ));
                        }
                    }
                    self.hold(indirect_buffer, false)?;
                    self.touch_buffer(
                        indirect_buffer,
                        S::DRAW_INDIRECT,
                        A::INDIRECT_COMMAND_READ,
                        false,
                    );
                }
                DrawGeometry::Direct { .. } => {}
            }
            self.keep.push(Held::GraphicsPipeline(pipeline.0.clone()));
            prepared.push(PreparedDraw {
                pipeline: pipeline.clone(),
                sets,
                push,
                geometry: geometry.clone(),
            });
        }

        for (image, stage, access, write, layout) in input_images {
            self.touch_image_layout(image, stage, access, write, layout);
        }
        // Transition attachments into optimal render-target layouts.
        for att in colors {
            let access = if att.clear.is_some() {
                A::COLOR_ATTACHMENT_WRITE
            } else {
                A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE
            };
            self.touch_image_layout(
                &att.image,
                S::COLOR_ATTACHMENT_OUTPUT,
                access,
                true,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            );
        }
        if let Some(d) = depth {
            self.touch_image_layout(
                &d.image,
                S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
                A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
                true,
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            );
        }

        self.flush();

        // Phase 2: record dynamic rendering commands.
        let color_infos: Vec<_> = colors
            .iter()
            .map(|c| {
                let mut info = vk::RenderingAttachmentInfo::default()
                    .image_view(c.image.0.view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(if c.clear.is_some() {
                        vk::AttachmentLoadOp::CLEAR
                    } else {
                        vk::AttachmentLoadOp::LOAD
                    })
                    .store_op(if c.store {
                        vk::AttachmentStoreOp::STORE
                    } else {
                        vk::AttachmentStoreOp::DONT_CARE
                    });
                if let Some(clear) = c.clear {
                    info = info.clear_value(vk::ClearValue { color: clear.vk() });
                }
                info
            })
            .collect();

        let depth_info = depth.map(|d| {
            let mut info = vk::RenderingAttachmentInfo::default()
                .image_view(d.image.0.view)
                .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .load_op(if d.clear.is_some() {
                    vk::AttachmentLoadOp::CLEAR
                } else {
                    vk::AttachmentLoadOp::LOAD
                })
                .store_op(if d.store {
                    vk::AttachmentStoreOp::STORE
                } else {
                    vk::AttachmentStoreOp::DONT_CARE
                });
            if let Some(clear) = d.clear {
                info = info.clear_value(vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: clear,
                        stencil: 0,
                    },
                });
            }
            info
        });

        let area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D { width, height },
        };
        let mut render_info = vk::RenderingInfo::default()
            .render_area(area)
            .layer_count(1)
            .color_attachments(&color_infos);
        if let Some(di) = &depth_info {
            render_info = render_info.depth_attachment(di);
        }

        let viewport = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: width as f32,
            height: height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let scissor = [area];

        unsafe {
            core.dev.cmd_begin_rendering(self.cb, &render_info);
            core.dev.cmd_set_viewport(self.cb, 0, &viewport);
            core.dev.cmd_set_scissor(self.cb, 0, &scissor);

            let mut bound_pipe = vk::Pipeline::null();
            let mut bound_index = vk::Buffer::null();
            for item in &prepared {
                let p = &item.pipeline.0;
                if p.pipe != bound_pipe {
                    core.dev
                        .cmd_bind_pipeline(self.cb, vk::PipelineBindPoint::GRAPHICS, p.pipe);
                    bound_pipe = p.pipe;
                }
                if !item.sets.is_empty() {
                    core.dev.cmd_bind_descriptor_sets(
                        self.cb,
                        vk::PipelineBindPoint::GRAPHICS,
                        p.pipe_layout,
                        0,
                        &item.sets,
                        &[],
                    );
                }
                if let Some(bytes) = &item.push {
                    let mut raw = Cow::Borrowed(&bytes[..]);
                    if !raw.len().is_multiple_of(4) {
                        let whole = raw.len().next_multiple_of(4);
                        raw.to_mut().resize(whole, 0);
                    }
                    core.dev.cmd_push_constants(
                        self.cb,
                        p.pipe_layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0,
                        &raw,
                    );
                }
                match &item.geometry {
                    DrawGeometry::Indexed {
                        index_buffer,
                        index_offset,
                        index_count,
                        vertex_offset,
                        instance_count,
                        first_instance,
                    } => {
                        if *index_count == 0 || *instance_count == 0 {
                            continue;
                        }
                        if index_buffer.0.buf != bound_index {
                            core.dev.cmd_bind_index_buffer(
                                self.cb,
                                index_buffer.0.buf,
                                0,
                                vk::IndexType::UINT32,
                            );
                            bound_index = index_buffer.0.buf;
                        }
                        core.dev.cmd_draw_indexed(
                            self.cb,
                            *index_count,
                            *instance_count,
                            *index_offset,
                            *vertex_offset,
                            *first_instance,
                        );
                    }
                    DrawGeometry::IndexedIndirect {
                        index_buffer,
                        indirect_buffer,
                        offset,
                        draw_count,
                        stride,
                    } => {
                        if *draw_count == 0 {
                            continue;
                        }
                        if index_buffer.0.buf != bound_index {
                            core.dev.cmd_bind_index_buffer(
                                self.cb,
                                index_buffer.0.buf,
                                0,
                                vk::IndexType::UINT32,
                            );
                            bound_index = index_buffer.0.buf;
                        }
                        core.dev.cmd_draw_indexed_indirect(
                            self.cb,
                            indirect_buffer.0.buf,
                            *offset,
                            *draw_count,
                            *stride,
                        );
                    }
                    DrawGeometry::Indirect {
                        indirect_buffer,
                        offset,
                        draw_count,
                        stride,
                    } => {
                        if *draw_count == 0 {
                            continue;
                        }
                        core.dev.cmd_draw_indirect(
                            self.cb,
                            indirect_buffer.0.buf,
                            *offset,
                            *draw_count,
                            *stride,
                        );
                    }
                    DrawGeometry::Direct {
                        vertex_count,
                        instance_count,
                        first_vertex,
                        first_instance,
                    } => {
                        if *vertex_count == 0 || *instance_count == 0 {
                            continue;
                        }
                        core.dev.cmd_draw(
                            self.cb,
                            *vertex_count,
                            *instance_count,
                            *first_vertex,
                            *first_instance,
                        );
                    }
                }
            }
            core.dev.cmd_end_rendering(self.cb);
        }
        Ok(())
    }
}
