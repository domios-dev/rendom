//! Just enough raw Vulkan for the probes.
use anyhow::{Context as _, Result, bail};
use ash::{ext, khr, vk};
use std::ffi::{CStr, c_void};
use std::sync::atomic::{AtomicU32, Ordering};

pub static COMPLAINTS: AtomicU32 = AtomicU32::new(0);

#[derive(Clone, Copy, PartialEq, Debug, clap::ValueEnum)]
pub enum QueueKind { Graphics, Compute }
#[derive(Clone, Copy, PartialEq, Debug, clap::ValueEnum)]
pub enum Priority { Default, Low, High }

pub struct Vk {
    pub _entry: ash::Entry,
    pub instance: ash::Instance,
    pub gpu: vk::PhysicalDevice,
    pub dev: ash::Device,
    pub queue: vk::Queue,
    pub family: u32,
    pub pool: vk::CommandPool,
    pub accel: khr::acceleration_structure::Device,
    pub rt: khr::ray_tracing_pipeline::Device,
    pub mem: vk::PhysicalDeviceMemoryProperties,
    pub sbt: (u64, u64, u64), // handle size, handle alignment, base alignment
}

pub struct Buf { pub buf: vk::Buffer, pub mem: vk::DeviceMemory, pub size: u64, pub addr: u64, pub ptr: *mut u8 }
pub struct Accel { pub handle: vk::AccelerationStructureKHR, pub buf: Buf, pub scratch: Buf, pub addr: u64, pub size: u64, pub scratch_size: u64 }

unsafe extern "system" fn say(sev: vk::DebugUtilsMessageSeverityFlagsEXT, _t: vk::DebugUtilsMessageTypeFlagsEXT, d: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>, _u: *mut c_void) -> vk::Bool32 {
    let text = unsafe { CStr::from_ptr((*d).p_message) }.to_string_lossy();
    if !text.contains("Loader Message") && !sev.is_empty() {
        COMPLAINTS.fetch_add(1, Ordering::Relaxed);
        eprintln!("VALIDATION {sev:?}: {text}");
    }
    vk::FALSE
}

/// Only this process: no implicit layers of other programs, and our own validation layer.
pub fn environment(validate: bool) {
    unsafe {
        std::env::set_var("VK_LOADER_LAYERS_DISABLE", "~implicit~");
        if validate {
            std::env::set_var("VK_ADD_LAYER_PATH", format!("{}/vulkan-1.4.370.0/Bin", crate::shader::TOOLS));
            std::env::set_var("VK_VALIDATION_VALIDATE_SYNC", "1");
        }
    }
}

impl Vk {
    pub fn new(validate: bool, qk: QueueKind, prio: Priority, reorder: bool) -> Result<Vk> {
        unsafe {
            let entry = ash::Entry::load()?;
            let layers: Vec<_> = validate.then_some(c"VK_LAYER_KHRONOS_validation".as_ptr()).into_iter().collect();
            let exts = [ext::debug_utils::NAME.as_ptr()];
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
            let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app).enabled_layer_names(&layers).enabled_extension_names(&exts), None).context("instance (validation layer found?)")?;
            if validate {
                let ci = vk::DebugUtilsMessengerCreateInfoEXT::default()
                    .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING)
                    .message_type(vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION | vk::DebugUtilsMessageTypeFlagsEXT::GENERAL)
                    .pfn_user_callback(Some(say));
                ext::debug_utils::Instance::new(&entry, &instance).create_debug_utils_messenger(&ci, None)?;
            }
            let gpu = *instance.enumerate_physical_devices()?.iter()
                .find(|g| instance.get_physical_device_properties(**g).device_type == vk::PhysicalDeviceType::DISCRETE_GPU).context("no discrete GPU")?;
            let family = instance.get_physical_device_queue_family_properties(gpu).iter().position(|f| {
                let g = f.queue_flags.contains(vk::QueueFlags::GRAPHICS);
                f.queue_flags.contains(vk::QueueFlags::COMPUTE) && g == (qk == QueueKind::Graphics)
            }).context("no queue family")? as u32;

            let mut names = vec![khr::acceleration_structure::NAME, khr::deferred_host_operations::NAME, khr::ray_query::NAME, khr::ray_tracing_pipeline::NAME, khr::global_priority::NAME];
            if reorder { names.push(c"VK_EXT_ray_tracing_invocation_reorder"); }
            let names: Vec<_> = names.iter().map(|n| n.as_ptr()).collect();
            let mut gp = vk::DeviceQueueGlobalPriorityCreateInfoKHR::default().global_priority(match prio {
                Priority::Low => vk::QueueGlobalPriorityKHR::LOW, Priority::High => vk::QueueGlobalPriorityKHR::HIGH, _ => vk::QueueGlobalPriorityKHR::MEDIUM });
            let one = [1.0f32];
            let mut q = vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&one);
            if prio != Priority::Default { q = q.push_next(&mut gp); }
            let q = [q];
            let mut f11 = vk::PhysicalDeviceVulkan11Features::default().variable_pointers(true).variable_pointers_storage_buffer(true);
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true).host_query_reset(true).timeline_semaphore(true).scalar_block_layout(true).vulkan_memory_model(true).vulkan_memory_model_device_scope(true);
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default().synchronization2(true).maintenance4(true).pipeline_creation_cache_control(true);
            let mut fa = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default().acceleration_structure(true);
            let mut fq = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
            let mut fr = vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default().ray_tracing_pipeline(true);
            // VkPhysicalDeviceRayTracingInvocationReorderFeaturesEXT: newer than this ash, same shape as the NV struct
            let mut fs = vk::PhysicalDeviceRayTracingInvocationReorderFeaturesNV::default().ray_tracing_invocation_reorder(true);
            fs.s_type = vk::StructureType::from_raw(1000581000);
            let mut f2 = vk::PhysicalDeviceFeatures2::default().features(vk::PhysicalDeviceFeatures::default().shader_int64(true));
            let mut ci = vk::DeviceCreateInfo::default().queue_create_infos(&q).enabled_extension_names(&names)
                .push_next(&mut f2).push_next(&mut f11).push_next(&mut f12).push_next(&mut f13).push_next(&mut fa).push_next(&mut fq).push_next(&mut fr);
            if reorder { ci = ci.push_next(&mut fs); }
            let dev = instance.create_device(gpu, &ci, None).context("device")?;
            let mut rp = vk::PhysicalDeviceRayTracingPipelinePropertiesKHR::default();
            instance.get_physical_device_properties2(gpu, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut rp));
            let sbt = (rp.shader_group_handle_size as u64, rp.shader_group_handle_alignment as u64, rp.shader_group_base_alignment as u64);
            Ok(Vk {
                queue: dev.get_device_queue(family, 0), family,
                pool: dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)?,
                accel: khr::acceleration_structure::Device::new(&instance, &dev),
                rt: khr::ray_tracing_pipeline::Device::new(&instance, &dev),
                mem: instance.get_physical_device_memory_properties(gpu),
                _entry: entry, instance, gpu, dev, sbt,
            })
        }
    }

    pub fn buffer(&self, size: u64, host: bool) -> Result<Buf> {
        use vk::BufferUsageFlags as U;
        unsafe {
            let size = size.max(256);
            let usage = U::STORAGE_BUFFER | U::TRANSFER_SRC | U::TRANSFER_DST | U::SHADER_DEVICE_ADDRESS | U::INDEX_BUFFER
                | U::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR | U::ACCELERATION_STRUCTURE_STORAGE_KHR | U::SHADER_BINDING_TABLE_KHR;
            let buf = self.dev.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None)?;
            let req = self.dev.get_buffer_memory_requirements(buf);
            use vk::MemoryPropertyFlags as M;
            let want = if host { M::HOST_VISIBLE | M::HOST_COHERENT | M::HOST_CACHED } else { M::DEVICE_LOCAL };
            let ty = (0..self.mem.memory_type_count).find(|i| req.memory_type_bits >> i & 1 == 1 && self.mem.memory_types[*i as usize].property_flags.contains(want)).context("memory type")?;
            let mut fl = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mem = self.dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty).push_next(&mut fl), None)?;
            self.dev.bind_buffer_memory(buf, mem, 0)?;
            let ptr = if host { self.dev.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? as *mut u8 } else { std::ptr::null_mut() };
            let addr = self.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf));
            Ok(Buf { buf, mem, size, addr, ptr })
        }
    }
    pub fn host_buffer<T: bytemuck::Pod>(&self, data: &[T]) -> Result<Buf> {
        let b = self.buffer(size_of_val(data) as u64, true)?;
        let raw: &[u8] = bytemuck::cast_slice(data);
        unsafe { std::ptr::copy_nonoverlapping(raw.as_ptr(), b.ptr, raw.len()) };
        Ok(b)
    }
    pub fn free(&self, b: &Buf) { unsafe { self.dev.destroy_buffer(b.buf, None); self.dev.free_memory(b.mem, None); } }

    pub fn cmd(&self) -> Result<vk::CommandBuffer> {
        unsafe { Ok(self.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1))?[0]) }
    }
    pub fn begin(&self, c: vk::CommandBuffer) -> Result<()> { unsafe { Ok(self.dev.begin_command_buffer(c, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?) } }
    pub fn fence(&self) -> Result<vk::Fence> { unsafe { Ok(self.dev.create_fence(&vk::FenceCreateInfo::default(), None)?) } }
    pub fn submit(&self, c: vk::CommandBuffer, f: vk::Fence) -> Result<()> {
        let cs = [c];
        unsafe { Ok(self.dev.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cs)], f)?) }
    }
    pub fn wait(&self, f: vk::Fence) -> Result<()> {
        unsafe {
            self.dev.wait_for_fences(&[f], true, 10_000_000_000).context("the GPU did not finish within 10 s, or the device was lost")?;
            Ok(self.dev.reset_fences(&[f])?)
        }
    }
    pub fn once(&self, f: impl FnOnce(vk::CommandBuffer) -> Result<()>) -> Result<()> {
        let c = self.cmd()?; let fence = self.fence()?;
        self.begin(c)?; f(c)?;
        unsafe {
            self.dev.end_command_buffer(c)?;
            self.submit(c, fence)?; self.wait(fence)?;
            self.dev.destroy_fence(fence, None);
            self.dev.free_command_buffers(self.pool, &[c]);
        }
        Ok(())
    }
    /// Everything before is finished and visible to everything after.
    pub fn barrier(&self, c: vk::CommandBuffer) {
        use vk::{AccessFlags as A, PipelineStageFlags as S};
        let m = [vk::MemoryBarrier::default().src_access_mask(A::MEMORY_WRITE).dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)];
        unsafe { self.dev.cmd_pipeline_barrier(c, S::ALL_COMMANDS, S::ALL_COMMANDS, vk::DependencyFlags::empty(), &m, &[], &[]) }
    }

    pub fn accel(&self, ty: vk::AccelerationStructureTypeKHR, geo: &[vk::AccelerationStructureGeometryKHR], count: u32, flags: vk::BuildAccelerationStructureFlagsKHR) -> Result<Accel> {
        unsafe {
            let info = vk::AccelerationStructureBuildGeometryInfoKHR::default().ty(ty).flags(flags).mode(vk::BuildAccelerationStructureModeKHR::BUILD).geometries(geo);
            let mut s = vk::AccelerationStructureBuildSizesInfoKHR::default();
            self.accel.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &info, &[count], &mut s);
            let buf = self.buffer(s.acceleration_structure_size, false)?;
            let scratch_size = s.build_scratch_size.max(s.update_scratch_size);
            let scratch = self.buffer(scratch_size + 256, false)?;
            let handle = self.accel.create_acceleration_structure(&vk::AccelerationStructureCreateInfoKHR::default().buffer(buf.buf).size(s.acceleration_structure_size).ty(ty), None)?;
            let addr = self.accel.get_acceleration_structure_device_address(&vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(handle));
            Ok(Accel { handle, buf, scratch, addr, size: s.acceleration_structure_size, scratch_size })
        }
    }
    pub fn build(&self, c: vk::CommandBuffer, a: &Accel, ty: vk::AccelerationStructureTypeKHR, geo: &[vk::AccelerationStructureGeometryKHR], count: u32, flags: vk::BuildAccelerationStructureFlagsKHR, update: bool) {
        use vk::BuildAccelerationStructureModeKHR as M;
        let info = vk::AccelerationStructureBuildGeometryInfoKHR::default().ty(ty).flags(flags).geometries(geo)
            .mode(if update { M::UPDATE } else { M::BUILD })
            .src_acceleration_structure(if update { a.handle } else { vk::AccelerationStructureKHR::null() })
            .dst_acceleration_structure(a.handle)
            .scratch_data(vk::DeviceOrHostAddressKHR { device_address: (a.scratch.addr + 255) & !255 });
        let r = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(count)];
        unsafe { self.accel.cmd_build_acceleration_structures(c, &[info], &[&r]) }
    }

    pub fn module(&self, spv: &[u32]) -> Result<vk::ShaderModule> { unsafe { Ok(self.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(spv), None)?) } }
    pub fn layout(&self, kinds: &[vk::DescriptorType]) -> Result<(vk::DescriptorSetLayout, vk::PipelineLayout)> {
        use vk::ShaderStageFlags as S;
        let st = S::COMPUTE | S::RAYGEN_KHR | S::CLOSEST_HIT_KHR | S::MISS_KHR;
        let b: Vec<_> = kinds.iter().enumerate().map(|(i, k)| vk::DescriptorSetLayoutBinding::default().binding(i as u32).descriptor_type(*k).descriptor_count(1).stage_flags(st)).collect();
        unsafe {
            let set = self.dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&b), None)?;
            let (sets, pc) = ([set], [vk::PushConstantRange::default().stage_flags(st).size(48)]);
            Ok((set, self.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&pc), None)?))
        }
    }
    pub fn compute(&self, m: vk::ShaderModule, l: vk::PipelineLayout, cache: vk::PipelineCache) -> Result<vk::Pipeline> {
        let ci = vk::ComputePipelineCreateInfo::default().layout(l).stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main"));
        unsafe { Ok(self.dev.create_compute_pipelines(cache, &[ci], None).map_err(|e| e.1)?[0]) }
    }
    pub fn set(&self, l: vk::DescriptorSetLayout, items: &[Item]) -> Result<vk::DescriptorSet> {
        use vk::DescriptorType as D;
        unsafe {
            let sizes = [vk::DescriptorPoolSize { ty: D::STORAGE_BUFFER, descriptor_count: 16 }, vk::DescriptorPoolSize { ty: D::ACCELERATION_STRUCTURE_KHR, descriptor_count: 4 }];
            let pool = self.dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None)?;
            let ls = [l];
            let set = self.dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&ls))?[0];
            for (i, it) in items.iter().enumerate() {
                let w = vk::WriteDescriptorSet::default().dst_set(set).dst_binding(i as u32).descriptor_count(1);
                match it {
                    Item::Buf(b, off) => {
                        let info = [vk::DescriptorBufferInfo { buffer: b.buf, offset: *off, range: vk::WHOLE_SIZE }];
                        self.dev.update_descriptor_sets(&[w.descriptor_type(D::STORAGE_BUFFER).buffer_info(&info)], &[]);
                    }
                    Item::Accel(a) => {
                        let h = [a.handle];
                        let mut n = vk::WriteDescriptorSetAccelerationStructureKHR::default().acceleration_structures(&h);
                        self.dev.update_descriptor_sets(&[w.descriptor_type(D::ACCELERATION_STRUCTURE_KHR).push_next(&mut n)], &[]);
                    }
                }
            }
            Ok(set)
        }
    }
    pub fn read(&self, b: &Buf) -> Result<Vec<u8>> {
        let h = self.buffer(b.size, true)?;
        self.once(|c| { unsafe { self.barrier(c); self.dev.cmd_copy_buffer(c, b.buf, h.buf, &[vk::BufferCopy::default().size(b.size)]); self.barrier(c); } Ok(()) })?;
        let v = unsafe { std::slice::from_raw_parts(h.ptr, b.size as usize) }.to_vec();
        self.free(&h);
        if v.iter().all(|x| *x == 0) { bail!("the picture is empty") }
        Ok(v)
    }
}
pub enum Item<'a> { Buf(&'a Buf, u64), Accel(&'a Accel) }
