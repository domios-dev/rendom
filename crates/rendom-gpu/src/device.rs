use crate::backend::{Abilities, Rays};
use crate::commands::{Commands, Submission};
use crate::kernel::KernelInner;
use crate::memory::{Buffer, Memory};
use crate::{Error, Result};
use ash::{ext, khr, vk};
use rendom_shader::{default_cache_dir, tools_dir};
use serde::Serialize;
use std::collections::HashMap;
use std::ffi::{CStr, c_void};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, Mutex, MutexGuard, Weak};

/// How the card is shared with everybody else.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Speed {
    /// Everything for this process.
    #[default]
    Full,
    /// Short submissions, low priority, pauses: the desktop stays usable. The picture is the same.
    Gentle,
}

#[derive(Clone, Debug)]
pub struct DeviceOptions {
    /// Sets the priority of the queue; it cannot change while the device lives.
    pub speed: Speed,
    /// Runs with the Khronos validation layer, synchronisation checks included. Slow; for tests.
    pub validation: bool,
    /// Where compiled pipelines are kept; None keeps none.
    pub cache: Option<PathBuf>,
    /// Enables Vulkan surface and swapchain extensions for window presentation (`rendom play`).
    /// Headless devices keep this `false`.
    pub present: bool,
}

impl Default for DeviceOptions {
    /// Full speed; validation when `RENDOM_VALIDATION=1`; headless (`present: false`).
    fn default() -> Self {
        DeviceOptions {
            speed: Speed::Full,
            validation: std::env::var("RENDOM_VALIDATION").is_ok_and(|v| v != "0"),
            cache: Some(default_cache_dir().join("pipelines")),
            present: false,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct DeviceInfo {
    pub name: String,
    pub driver: String,
    pub vulkan: String,
    pub memory_bytes: u64,
}

/// A failure made on purpose, to test what happens then.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// The driver reports a lost device at the next submission.
    LoseDeviceAtSubmit,
    /// The driver reports a lost device the next time a result is waited for.
    LoseDeviceAtWait,
    /// The driver reports a lost device while draining a screen for resize.
    LoseDeviceAtResize,
    /// A replacement screen cannot allocate its second presentation semaphore.
    RefuseSwapchainAfterSemaphore,
    /// The driver refuses the next allocation.
    RefuseAllocation,
    /// The next submission holds a command that breaks a rule of Vulkan, for the validation layer to find.
    BreakRule,
}

/// The one device of this process. Clones are the same device.
#[derive(Clone)]
pub struct Device(pub(crate) Arc<Shared>);

/// What only the device itself holds. Resources hold [`Core`]; so nothing on the card outlives its device.
pub(crate) struct Shared {
    pub core: Arc<Core>,
    pub flying: Mutex<Vec<Arc<Submission>>>,
    pub free: Mutex<Vec<Commands>>,
    /// Those somebody holds, by the hash of their SPIR-V.
    pub kernels: Mutex<HashMap<String, Weak<KernelInner>>>,
}

pub(crate) struct Core {
    pub dev: ash::Device,
    pub accel: khr::acceleration_structure::Device,
    pub gpu: vk::PhysicalDevice,
    pub instance: ash::Instance,
    pub entry: ash::Entry,
    _undo: Undo,
    pub queue: Mutex<vk::Queue>,
    pub family: u32,
    pub timeline: vk::Semaphore,
    pub tickets: crate::TicketQueue,
    pub committed: AtomicU64,
    pub issuing: AtomicU64,
    pub memory: vk::PhysicalDeviceMemoryProperties,
    pub limits: vk::PhysicalDeviceLimits,
    pub max_buffer: u64,
    pub scratch_align: u64,
    pub pipeline_key: String,
    pub tick_ms: f64,
    pub options: DeviceOptions,
    pub info: DeviceInfo,
    pub(crate) abilities: Abilities,
    pub samplers: [vk::Sampler; 3],
    lost: AtomicBool,
    fault: Mutex<Option<Fault>>,
}

static TAKEN: AtomicBool = AtomicBool::new(false);
static COMPLAINTS: Mutex<Vec<String>> = Mutex::new(Vec::new());
#[cfg(test)]
pub(crate) static TEST_DEVICE: Mutex<()> = Mutex::new(());

pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn committed_under_queue(queue: &Mutex<vk::Queue>, committed: &AtomicU64) -> u64 {
    let _queue = lock(queue);
    committed.load(SeqCst)
}

unsafe extern "system" fn complain(
    _: vk::DebugUtilsMessageSeverityFlagsEXT,
    kind: vk::DebugUtilsMessageTypeFlagsEXT,
    d: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _: *mut c_void,
) -> vk::Bool32 {
    // Vulkan allows a message without a text
    // SAFETY: the layer hands over valid data or null, and a text that ends with a zero or null.
    let text = unsafe { d.as_ref() }.filter(|d| !d.p_message.is_null());
    let text = text.map_or("(a message without a text)".into(), |d| {
        unsafe { CStr::from_ptr(d.p_message) }
            .to_string_lossy()
            .into_owned()
    });
    if kind.contains(vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION) {
        lock(&COMPLAINTS).push(text);
    }
    vk::FALSE
}

/// How to take back what was made: the last thing first. Runs when opening the card fails half way, and at the end of
/// [`Core`].
#[derive(Default)]
struct Undo(Vec<Box<dyn FnOnce() + Send + Sync>>);

impl Undo {
    /// `step` names what was just made, for the test that lets each step fail.
    fn push(
        &mut self,
        step: &str,
        f: impl FnOnce() + Send + Sync + 'static,
    ) -> std::result::Result<(), vk::Result> {
        self.0.push(Box::new(f));
        #[cfg(test)]
        if *lock(&tests::BREAK_AFTER) == step {
            return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
        }
        let _ = step;
        Ok(())
    }
}

impl Drop for Undo {
    fn drop(&mut self) {
        while let Some(f) = self.0.pop() {
            f();
        }
    }
}

impl Device {
    /// The layout and binary format used by this device's shaders.
    pub fn target(&self) -> rendom_shader::Target {
        rendom_shader::Target::Vulkan
    }

    pub(crate) fn shader_words<'a>(&self, shader: &'a rendom_shader::Shader) -> Result<&'a [u32]> {
        let binary = shader.binary(self.target())?;
        bytemuck::try_cast_slice(binary).map_err(|_| Error::new(
            "gpu.shader_binary",
            format!("The binary of '{}' is not a slice of aligned words", shader.name),
            "Recompile the shader for this device.",
        ))
    }

    /// Opens the graphics card. There is one device per process: a second call while the first device lives is refused.
    pub fn new(options: DeviceOptions) -> Result<Device> {
        Self::new_with_plan(options, |_| Ok(()))
    }

    /// Runs the caller's plan against the physical device before creating a logical device.
    pub fn new_with_plan(
        options: DeviceOptions,
        plan: impl FnOnce(Abilities) -> Result<()>,
    ) -> Result<Device> {
        Self::open_with_probe(options, plan, std::convert::identity)
    }

    fn open_with_probe(
        options: DeviceOptions,
        plan: impl FnOnce(Abilities) -> Result<()>,
        probe_ray_query: impl FnOnce(bool) -> bool,
    ) -> Result<Device> {
        if TAKEN.swap(true, SeqCst) {
            return Err(Error::new(
                "gpu.device_exists",
                "This process has a device already",
                "Clone the Device you have. After a lost device drop everything made from it first: buffers, images, kernels, runners.",
            ));
        }
        Ok(Device(Arc::new(Shared {
            core: Arc::new(Core::open(options, plan, probe_ray_query)?),
            flying: Mutex::default(),
            free: Mutex::default(),
            kernels: Mutex::default(),
        })))
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.0.core.info
    }

    pub fn speed(&self) -> Speed {
        self.0.core.options.speed
    }

    pub fn has_validation(&self) -> bool {
        self.0.core.options.validation
    }

    /// What the validation layer has said so far. Always empty without validation.
    pub fn complaints(&self) -> Vec<String> {
        lock(&COMPLAINTS).clone()
    }

    /// Fails when the device is lost or the validation layer has complained.
    pub fn check(&self) -> Result<()> {
        self.0.core.alive()?;
        match lock(&COMPLAINTS).as_slice() {
            [] => Ok(()),
            all => Err(Error::new(
                "gpu.validation",
                format!(
                    "The validation layer complained {} times. First: {}",
                    all.len(),
                    all[0]
                ),
                "This is a mistake in the engine or in the declaration of a pass, even if the picture looks right. Correct it before trusting any frame.",
            )),
        }
    }

    /// Makes one failure happen, for tests.
    pub fn inject(&self, f: Fault) {
        *lock(&self.0.core.fault) = Some(f);
    }

    /// Bytes this process uses on the card, and how many the system would let it use without pushing others out.
    pub fn memory_use(&self) -> (u64, u64) {
        self.0.core.budget()
    }

    /// Waits until the card has done everything handed to it.
    pub fn wait_idle(&self) -> Result<()> {
        let core = &self.0.core;
        let last = committed_under_queue(&core.queue, &core.committed);
        self.0.core.wait(last, "everything submitted")?;
        self.collect();
        Ok(())
    }

    /// Wait for all rendering and presentation without collecting resources on process exit.
    pub fn wait_for_exit(&self) -> Result<()> {
        let core = &self.0.core;
        let queue = lock(&core.queue);
        unsafe { core.dev.queue_wait_idle(*queue) }.map_err(|error| core.error("finish playback", error))
    }

    /// Bytes to a new buffer on the card. Returns at once; passes that read the buffer wait on the card.
    pub fn upload<T: bytemuck::NoUninit>(&self, name: &str, data: &[T]) -> Result<Buffer> {
        let target = self.buffer(name, size_of_val(data) as u64, Memory::Device)?;
        let mut c = self.commands()?;
        c.upload(&target, 0, bytemuck::cast_slice(data))?;
        self.submit(c)?;
        Ok(target)
    }

    /// Releases resources held by submissions the card has already finished.
    pub fn collect_completed(&self) {
        self.collect();
    }

    /// Frees what finished submissions held.
    pub(crate) fn collect(&self) {
        let Ok(done) = self.0.core.done() else { return };
        let mut flying = lock(&self.0.flying);
        flying.retain(|s| {
            if s.value() > done {
                return true;
            }
            if let Some(c) = s.finish(&self.0.core) {
                self.recycle_commands(c);
            }
            false
        });
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        let _queue = lock(&self.core.queue);
        unsafe { self.core.dev.device_wait_idle().ok() };
    }
}

impl Core {
    /// Only after `TAKEN` was set; whatever happens, it is given back in the end.
    fn open(
        options: DeviceOptions,
        plan: impl FnOnce(Abilities) -> Result<()>,
        probe_ray_query: impl FnOnce(bool) -> bool,
    ) -> Result<Core> {
        let mut undo = Undo::default();
        undo.push("claim", || TAKEN.store(false, SeqCst)).ok();
        let bad = |what: &str, r: vk::Result| {
            Error::new(
                "gpu.unsupported",
                format!("Cannot {what}: {r}"),
                "RENDOM needs a card with hardware ray queries and Vulkan 1.3. Update the graphics driver and look at `vulkaninfo`.",
            )
        };
        let sdk = tools_dir().join("vulkan-1.4.370.0").join("Bin");
        // SAFETY: on Windows changing the environment is safe from any thread. Only this process is touched.
        unsafe {
            // overlays and recorders of other programs would slip into our device
            if std::env::var_os("VK_LOADER_LAYERS_DISABLE").is_none() {
                std::env::set_var("VK_LOADER_LAYERS_DISABLE", "~implicit~");
            }
            if options.validation {
                std::env::set_var("VK_ADD_LAYER_PATH", &sdk);
            }
        }
        lock(&COMPLAINTS).clear();
        unsafe {
            let entry = ash::Entry::load().map_err(|e| {
                Error::new(
                    "gpu.unsupported",
                    format!("Vulkan does not load: {e}"),
                    "Install the graphics driver.",
                )
            })?;
            // the library must stay loaded until everything else is gone
            let library = entry.clone();
            undo.push("library", move || drop(library))
                .map_err(|r| bad("load Vulkan", r))?;
            let app = vk::ApplicationInfo::default()
                .application_name(c"rendom")
                .api_version(vk::API_VERSION_1_3);
            let mut info = vk::InstanceCreateInfo::default().application_info(&app);
            let layers = [c"VK_LAYER_KHRONOS_validation".as_ptr()];
            let mut instance_exts: Vec<*const std::ffi::c_char> = Vec::new();
            if options.validation {
                instance_exts.push(ext::debug_utils::NAME.as_ptr());
            }
            if options.present {
                instance_exts.push(khr::surface::NAME.as_ptr());
                #[cfg(windows)]
                instance_exts.push(khr::win32_surface::NAME.as_ptr());
            }
            let on = [vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION];
            let mut features =
                vk::ValidationFeaturesEXT::default().enabled_validation_features(&on);
            if options.validation {
                info = info
                    .enabled_layer_names(&layers)
                    .push_next(&mut features);
            }
            if !instance_exts.is_empty() {
                info = info.enabled_extension_names(&instance_exts);
            }
            let instance = entry.create_instance(&info, None).map_err(|r| {
                if r == vk::Result::ERROR_LAYER_NOT_PRESENT {
                    Error::new("tools.missing", format!("The validation layer is not in {}", sdk.display()), "Install the Vulkan SDK 1.4.370.0 there, set RENDOM_TOOLS to the folder that holds it, or run without validation.")
                } else {
                    bad("start Vulkan", r)
                }
            })?;
            let i = instance.clone();
            undo.push("instance", move || i.destroy_instance(None))
                .map_err(|r| bad("start Vulkan", r))?;
            if options.validation {
                let ci = vk::DebugUtilsMessengerCreateInfoEXT::default()
                    .message_severity(
                        vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                            | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
                    )
                    .message_type(
                        vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                            | vk::DebugUtilsMessageTypeFlagsEXT::GENERAL,
                    )
                    .pfn_user_callback(Some(complain));
                let d = ext::debug_utils::Instance::new(&entry, &instance);
                let m = d
                    .create_debug_utils_messenger(&ci, None)
                    .map_err(|r| bad("listen to the validation layer", r))?;
                undo.push("messenger", move || {
                    d.destroy_debug_utils_messenger(m, None)
                })
                .map_err(|r| bad("listen to the validation layer", r))?;
            }

            let cards = instance
                .enumerate_physical_devices()
                .map_err(|r| bad("list the graphics cards", r))?;
            let gpu = cards
                .iter()
                .copied()
                .find(|g| {
                    instance.get_physical_device_properties(*g).device_type
                        == vk::PhysicalDeviceType::DISCRETE_GPU
                })
                .or_else(|| cards.first().copied())
                .ok_or_else(|| {
                    bad(
                        "find a graphics card",
                        vk::Result::ERROR_INITIALIZATION_FAILED,
                    )
                })?;
            let extensions = instance
                .enumerate_device_extension_properties(gpu)
                .map_err(|r| bad("read the device extensions", r))?;
            let has_ray_extensions = [
                khr::acceleration_structure::NAME,
                khr::deferred_host_operations::NAME,
                khr::ray_query::NAME,
            ].iter().all(|wanted| {
                extensions.iter().any(|extension| extension.extension_name_as_c_str().ok() == Some(*wanted))
            });
            let mut available12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut available13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut available_accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
            let mut available_ray = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
            instance.get_physical_device_features2(
                gpu,
                &mut vk::PhysicalDeviceFeatures2::default()
                    .push_next(&mut available12)
                    .push_next(&mut available13)
                    .push_next(&mut available_accel)
                    .push_next(&mut available_ray),
            );
            let has_ray_query = probe_ray_query(available_ray.ray_query == vk::TRUE);
            let rays = if has_ray_extensions
                && available12.buffer_device_address == vk::TRUE
                && available_accel.acceleration_structure == vk::TRUE
                && has_ray_query
            {
                if instance.get_physical_device_properties(gpu).device_type == vk::PhysicalDeviceType::CPU {
                    Rays::Software
                } else {
                    Rays::Hardware
                }
            } else {
                Rays::None
            };
            let abilities = Abilities { rays };
            plan(abilities)?;
            abilities.require_inline_rays()?;

            // every shader asks for this; without it a broken pixel could look sound
            let mut floats = vk::PhysicalDeviceFloatControlsProperties::default();
            instance.get_physical_device_properties2(
                gpu,
                &mut vk::PhysicalDeviceProperties2::default().push_next(&mut floats),
            );
            if floats.shader_signed_zero_inf_nan_preserve_float32 == vk::FALSE
                || floats.shader_signed_zero_inf_nan_preserve_float16 == vk::FALSE
            {
                return Err(bad(
                    "keep infinities and NaN in shaders",
                    vk::Result::ERROR_FEATURE_NOT_PRESENT,
                ));
            }
            let family = instance
                .get_physical_device_queue_family_properties(gpu)
                .iter()
                .position(|f| {
                    f.queue_flags
                        .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
                })
                .ok_or_else(|| bad("find a queue", vk::Result::ERROR_INITIALIZATION_FAILED))?
                as u32;

            let mut names = vec![
                khr::acceleration_structure::NAME.as_ptr(),
                khr::deferred_host_operations::NAME.as_ptr(),
                khr::ray_query::NAME.as_ptr(),
                khr::global_priority::NAME.as_ptr(),
                ext::memory_budget::NAME.as_ptr(),
            ];
            if options.present {
                names.push(khr::swapchain::NAME.as_ptr());
            }
            // Measured by the probes: the graphics queue at low priority is what others on the card notice least.
            let mut priority = vk::DeviceQueueGlobalPriorityCreateInfoKHR::default()
                .global_priority(match options.speed {
                    Speed::Full => vk::QueueGlobalPriorityKHR::MEDIUM,
                    Speed::Gentle => vk::QueueGlobalPriorityKHR::LOW,
                });
            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&[1.0])
                .push_next(&mut priority)];
            let mut f11 = vk::PhysicalDeviceVulkan11Features::default()
                .variable_pointers(true)
                .variable_pointers_storage_buffer(true)
                .storage_push_constant16(true)
                .storage_buffer16_bit_access(true)
                .shader_draw_parameters(true);
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
                .buffer_device_address(true)
                .host_query_reset(true)
                .timeline_semaphore(true)
                .scalar_block_layout(true)
                .vulkan_memory_model(true)
                .vulkan_memory_model_device_scope(true)
                .shader_float16(true)
                .shader_int8(true)
                .storage_push_constant8(true)
                .storage_buffer8_bit_access(true);
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
                .synchronization2(true)
                .maintenance4(true)
                .dynamic_rendering(true)
                .shader_demote_to_helper_invocation(true);
            if available13.shader_demote_to_helper_invocation == vk::FALSE {
                return Err(Error::new(
                    "gpu.cannot",
                    "This device cannot demote fragments to helper invocations as required by the raster shaders",
                    "Use a graphics device and driver that support shader demotion.",
                ));
            }
            let mut fa = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
                .acceleration_structure(true);
            let mut fq = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
            let mut f2 = vk::PhysicalDeviceFeatures2::default().features(
                vk::PhysicalDeviceFeatures::default()
                    .multi_draw_indirect(true)
                    .draw_indirect_first_instance(true)
                    .shader_int64(true)
                    .shader_int16(true)
                    .geometry_shader(true)
                    .shader_storage_image_read_without_format(true)
                    .shader_storage_image_write_without_format(true),
            );
            let ci = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .enabled_extension_names(&names)
                .push_next(&mut f2)
                .push_next(&mut f11)
                .push_next(&mut f12)
                .push_next(&mut f13)
                .push_next(&mut fa)
                .push_next(&mut fq);
            let dev = instance
                .create_device(gpu, &ci, None)
                .map_err(|r| bad("open the graphics card", r))?;
            let d = dev.clone();
            undo.push("device", move || d.destroy_device(None))
                .map_err(|r| bad("open the graphics card", r))?;

            let mut driver = vk::PhysicalDeviceDriverProperties::default();
            let mut m4 = vk::PhysicalDeviceMaintenance4Properties::default();
            let mut ap = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default()
                .push_next(&mut driver)
                .push_next(&mut m4)
                .push_next(&mut ap);
            instance.get_physical_device_properties2(gpu, &mut p2);
            let p = p2.properties;
            let text =
                |s: &[std::ffi::c_char]| CStr::from_ptr(s.as_ptr()).to_string_lossy().into_owned();
            let memory = instance.get_physical_device_memory_properties(gpu);
            let v = p.api_version;
            let info = DeviceInfo {
                name: text(&p.device_name),
                driver: text(&driver.driver_info),
                vulkan: format!(
                    "{}.{}.{}",
                    vk::api_version_major(v),
                    vk::api_version_minor(v),
                    vk::api_version_patch(v)
                ),
                memory_bytes: memory
                    .memory_heaps
                    .iter()
                    .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
                    .map(|h| h.size)
                    .max()
                    .unwrap_or(0),
            };
            let mut kind =
                vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
            let timeline = dev
                .create_semaphore(
                    &vk::SemaphoreCreateInfo::default().push_next(&mut kind),
                    None,
                )
                .map_err(|r| bad("make a semaphore", r))?;
            let d = dev.clone();
            undo.push("semaphore", move || d.destroy_semaphore(timeline, None))
                .map_err(|r| bad("make a semaphore", r))?;
            let mut sampler = |step: &str, f: vk::Filter, addr: vk::SamplerAddressMode| {
                let s = dev
                    .create_sampler(
                        &vk::SamplerCreateInfo::default()
                            .mag_filter(f)
                            .min_filter(f)
                            .address_mode_u(addr)
                            .address_mode_v(addr)
                            .address_mode_w(addr),
                        None,
                    )
                    .map_err(|r| bad("make a sampler", r))?;
                let d = dev.clone();
                undo.push(step, move || d.destroy_sampler(s, None))
                    .map_err(|r| bad("make a sampler", r))?;
                Ok(s)
            };
            let samplers = [
                sampler("sampler", vk::Filter::NEAREST, vk::SamplerAddressMode::CLAMP_TO_EDGE)?,
                sampler("sampler_linear", vk::Filter::LINEAR, vk::SamplerAddressMode::CLAMP_TO_EDGE)?,
                sampler("samplers", vk::Filter::LINEAR, vk::SamplerAddressMode::REPEAT)?,
            ];
            Ok(Core {
                accel: khr::acceleration_structure::Device::new(&instance, &dev),
                queue: Mutex::new(dev.get_device_queue(family, 0)),
                family,
                gpu,
                _undo: undo,
                timeline,
                tickets: crate::TicketQueue::new()?,
                memory,
                options,
                info,
                abilities,
                committed: AtomicU64::new(0),
                issuing: AtomicU64::new(0),
                limits: p.limits,
                max_buffer: m4.max_buffer_size,
                scratch_align: ap.min_acceleration_structure_scratch_offset_alignment as u64,
                pipeline_key: p
                    .pipeline_cache_uuid
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>()
                    + &format!("-{:x}", p.driver_version),
                tick_ms: p.limits.timestamp_period as f64 * 1e-6,
                samplers,
                lost: AtomicBool::new(false),
                fault: Mutex::default(),
                dev,
                instance,
                entry,
            })
        }
    }

    pub fn alive(&self) -> Result<()> {
        if self.lost.load(SeqCst) {
            Err(self.lost_error("The graphics card was lost earlier"))
        } else {
            Ok(())
        }
    }

    fn lost_error(&self, what: &str) -> Error {
        self.lost.store(true, SeqCst);
        Error::new(
            "gpu.device_lost",
            format!("{what}. No frame that was under way is usable"),
            "Drop everything made from this device, or end the process; then open a new device and draw the frame again. If it comes back at the same pass, look there for a loop without an end; if it comes back anywhere, use gentle mode and look at `nvidia-smi`.",
        )
    }

    /// The driver's answer as an error. `what` completes "The graphics card failed to ...".
    pub fn error(&self, what: &str, r: vk::Result) -> Error {
        match r {
            vk::Result::ERROR_DEVICE_LOST => self.lost_error(&format!(
                "The graphics card was lost while it should {what}"
            )),
            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY => {
                self.full(what, 0)
            }
            r => Error::new(
                "gpu.call",
                format!("The graphics card failed to {what}: {r}"),
                "Run again with RENDOM_VALIDATION=1; the validation layer says which rule was broken.",
            ),
        }
    }

    pub fn full(&self, what: &str, wanted: u64) -> Error {
        let (used, budget) = self.budget();
        let mb = |b: u64| b.div_ceil(1 << 20);
        let size = if wanted > 0 {
            format!(" of {} MB", mb(wanted))
        } else {
            String::new()
        };
        Error::new(
            "gpu.out_of_memory",
            format!(
                "The graphics card has no room to {what}{size}: this process uses {} MB of the {} MB it may have",
                mb(used),
                mb(budget)
            ),
            "Use a smaller frame, fewer pieces or fewer layers, or close other programs that hold memory on the card (`nvidia-smi` lists them).",
        )
    }

    pub fn budget(&self) -> (u64, u64) {
        let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        unsafe {
            self.instance.get_physical_device_memory_properties2(
                self.gpu,
                &mut vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b),
            )
        };
        let heap = (0..self.memory.memory_heap_count as usize)
            .filter(|i| {
                self.memory.memory_heaps[*i]
                    .flags
                    .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
            })
            .max_by_key(|i| self.memory.memory_heaps[*i].size)
            .unwrap_or(0);
        (b.heap_usage[heap], b.heap_budget[heap])
    }

    pub fn fault(&self, f: Fault) -> bool {
        let mut g = lock(&self.fault);
        let hit = *g == Some(f);
        if hit {
            *g = None;
        }
        hit
    }

    /// The last submission that has ended.
    pub fn done(&self) -> Result<u64> {
        self.alive()?;
        let v = unsafe { self.dev.get_semaphore_counter_value(self.timeline) }
            .map_err(|r| self.error("report its progress", r))?;
        // A lost device may count all submissions as done.
        if v > self.issuing.load(SeqCst) {
            Err(self.lost_error(
                "The graphics card was lost: it reports work that was never handed out",
            ))
        } else {
            Ok(v.min(self.committed.load(SeqCst)))
        }
    }

    /// Waits for a submission. Never for ever: Windows ends work on the card after a few seconds, so after 30 s
    /// without any progress nothing will come any more.
    pub fn wait(&self, value: u64, what: &str) -> Result<()> {
        self.alive()?;
        if self.fault(Fault::LoseDeviceAtWait) {
            return Err(self.error(what, vk::Result::ERROR_DEVICE_LOST));
        }
        let (s, v) = ([self.timeline], [value]);
        let info = vk::SemaphoreWaitInfo::default().semaphores(&s).values(&v);
        let mut before = self.done()?;
        while before < value {
            match unsafe { self.dev.wait_semaphores(&info, 30_000_000_000) } {
                Ok(()) => {}
                Err(vk::Result::TIMEOUT) if self.done()? > before => {}
                Err(vk::Result::TIMEOUT) => {
                    return Err(self.lost_error(&format!(
                        "The graphics card made no progress for 30 s while it should {what}"
                    )));
                }
                Err(r) => return Err(self.error(what, r)),
            }
            before = self.done()?;
        }
        Ok(())
    }
}

impl Drop for Core {
    fn drop(&mut self) {
        // then `_undo` takes everything back
        unsafe { self.dev.device_wait_idle().ok() };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn committed_snapshot_holds_queue_until_submission_is_published() {
        let queue = Mutex::new(vk::Queue::null());
        let committed = AtomicU64::new(0);
        std::thread::scope(|scope| {
            let guard = lock(&queue);
            let (starting, started) = std::sync::mpsc::channel();
            let (finished, result) = std::sync::mpsc::channel();
            let queue = &queue;
            let committed = &committed;
            scope.spawn(move || {
                starting.send(()).unwrap();
                finished.send(committed_under_queue(queue, committed)).unwrap();
            });
            started.recv().unwrap();
            let early = result.recv_timeout(std::time::Duration::from_millis(100));
            committed.store(3, SeqCst);
            drop(guard);
            assert!(matches!(early, Err(std::sync::mpsc::RecvTimeoutError::Timeout)));
            assert_eq!(result.recv().unwrap(), 3);
        });
    }

    /// The step of [`Core::open`] after which it fails.
    pub static BREAK_AFTER: Mutex<&str> = Mutex::new("");

    #[test]
    fn opening_without_ray_queries_reaches_the_plan_before_device_creation() {
        let _device = lock(&TEST_DEVICE);
        *lock(&BREAK_AFTER) = "device";
        let mut planned = false;
        let opened = Device::open_with_probe(
            DeviceOptions::default(),
            |abilities| {
                planned = true;
                assert_eq!(abilities.rays, Rays::None);
                abilities.require_inline_rays()
            },
            |_| false,
        );
        *lock(&BREAK_AFTER) = "";
        assert!(planned);
        let error = opened.err().expect("a device without rays must be refused");
        assert_eq!(error.code, "gpu.cannot");
        assert!(error.next_step.contains("inline ray queries"));
        assert!(!TAKEN.load(SeqCst));
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn GetProcessHandleCount(process: isize, count: *mut u32) -> i32;
    }
    /// Files, events and threads this process holds; a leaked device keeps many.
    fn handles() -> u32 {
        let mut n = 0;
        assert!(unsafe { GetProcessHandleCount(GetCurrentProcess(), &mut n) } != 0);
        n
    }

    #[test]
    fn a_failed_opening_leaves_nothing_behind() {
        let _device = lock(&TEST_DEVICE);
        let options = || DeviceOptions {
            validation: true,
            cache: None,
            ..Default::default()
        };
        let round = |after: &'static str| {
            *lock(&BREAK_AFTER) = after;
            let r = Device::new(options());
            assert_eq!(r.is_err(), !after.is_empty(), "after '{after}'");
            drop(r);
            // the layer names what still lives when a device is destroyed
            assert_eq!(*lock(&COMPLAINTS), [""; 0], "after '{after}'");
        };
        let steps = [
            "library",
            "instance",
            "messenger",
            "device",
            "semaphore",
            "sampler",
            "samplers",
            "",
        ];
        steps.iter().for_each(|s| round(s)); // the driver keeps a few things from the first time
        let cost = |after: &'static str| {
            let before = handles();
            (0..4).for_each(|_| round(after));
            handles().saturating_sub(before)
        };
        // The driver itself keeps about 5 for each device that was opened and closed properly.
        let proper = cost("");
        for s in steps {
            let failed = cost(s);
            assert!(
                failed <= proper + 8,
                "4 failures after '{s}' keep {failed} handles, 4 proper ends {proper}"
            );
        }
    }

    #[test]
    fn a_message_without_a_text_does_no_harm() {
        let say = |d: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>| unsafe {
            complain(
                vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
                vk::DebugUtilsMessageTypeFlagsEXT::GENERAL,
                d,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(say(std::ptr::null()), vk::FALSE);
        assert_eq!(say(&Default::default()), vk::FALSE);
    }
}
