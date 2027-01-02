use crate::device::{Core, Fault, lock};
use crate::{Device, Error, Result};
use ash::vk;
use std::sync::{Arc, Mutex};

/// Where a buffer lies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Memory {
    /// On the card: fast for shaders, not reachable from here.
    Device,
    /// In main memory, for writing from here ([`Buffer::write`]).
    Upload,
    /// In main memory, for reading here ([`Buffer::read`]).
    Readback,
}

/// A temporary allocation request whose representation is chosen by the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferRequest {
    Bytes(u64),
    Instances(u32),
}

/// The format of an image. Colours are linear unless the name says otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Format {
    Rgba32Float,
    Rgba16Float,
    Rgba16Unorm,
    Rgba8,
    Rg32Float,
    Rg16Float,
    R32Float,
    R16Float,
    R32Uint,
    Rg32Uint,
    R8,
    Depth32Float,
}

impl Format {
    pub fn bytes(self) -> u64 {
        match self {
            Format::Rgba32Float => 16,
            Format::Rgba16Float | Format::Rgba16Unorm | Format::Rg32Float | Format::Rg32Uint => 8,
            Format::Rgba8
            | Format::Rg16Float
            | Format::R32Float
            | Format::R32Uint
            | Format::Depth32Float => 4,
            Format::R16Float => 2,
            Format::R8 => 1,
        }
    }
    pub fn is_depth(self) -> bool {
        self == Format::Depth32Float
    }
    pub(crate) fn is_uint(self) -> bool {
        matches!(self, Self::R32Uint | Self::Rg32Uint)
    }
    pub(crate) fn aspect(self) -> vk::ImageAspectFlags {
        if self.is_depth() {
            vk::ImageAspectFlags::DEPTH
        } else {
            vk::ImageAspectFlags::COLOR
        }
    }
    pub(crate) fn vk(self) -> vk::Format {
        match self {
            Format::Rgba32Float => vk::Format::R32G32B32A32_SFLOAT,
            Format::Rgba16Float => vk::Format::R16G16B16A16_SFLOAT,
            Format::Rgba16Unorm => vk::Format::R16G16B16A16_UNORM,
            Format::Rgba8 => vk::Format::R8G8B8A8_UNORM,
            Format::Rg32Float => vk::Format::R32G32_SFLOAT,
            Format::Rg16Float => vk::Format::R16G16_SFLOAT,
            Format::R32Float => vk::Format::R32_SFLOAT,
            Format::R16Float => vk::Format::R16_SFLOAT,
            Format::R32Uint => vk::Format::R32_UINT,
            Format::Rg32Uint => vk::Format::R32G32_UINT,
            Format::R8 => vk::Format::R8_UNORM,
            Format::Depth32Float => vk::Format::D32_SFLOAT,
        }
    }
}

/// The uses requested when allocating an image.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageUsage(u8);

impl ImageUsage {
    pub const SAMPLED: Self = Self(1);
    pub const STORAGE: Self = Self(2);
    pub const COPY_FROM: Self = Self(4);
    pub const COPY_TO: Self = Self(8);
    pub const ATTACHMENT: Self = Self(16);

    pub fn contains(self, usage: Self) -> bool {
        self.0 & usage.0 == usage.0
    }
}

impl std::ops::BitOr for ImageUsage {
    type Output = Self;

    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageDesc {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub format: Format,
    pub samples: u32,
    /// Defaults to the supported uses for the format, shape and sample count.
    pub usage: Option<ImageUsage>,
}

impl ImageDesc {
    pub fn new(width: u32, height: u32, format: Format) -> Self {
        ImageDesc {
            width,
            height,
            depth: 1,
            format,
            samples: 1,
            usage: None,
        }
    }
    pub fn volume(width: u32, height: u32, depth: u32, format: Format) -> Self {
        ImageDesc {
            width,
            height,
            depth,
            format,
            samples: 1,
            usage: None,
        }
    }
    pub fn msaa(width: u32, height: u32, format: Format, samples: u32) -> Self {
        ImageDesc {
            width,
            height,
            depth: 1,
            format,
            samples: samples.max(1),
            usage: None,
        }
    }
    pub fn usage(self) -> ImageUsage {
        self.usage.unwrap_or_else(|| self.supported_usage())
    }

    fn supported_usage(self) -> ImageUsage {
        use ImageUsage as U;
        if self.format.is_depth() || self.samples > 1 {
            U::ATTACHMENT | U::SAMPLED
        } else {
            let uses = U::STORAGE | U::SAMPLED | U::COPY_FROM | U::COPY_TO;
            if self.is_3d() { uses } else { uses | U::ATTACHMENT }
        }
    }

    /// A transfer clear of a single-sampled color image.
    pub fn can_clear_color(self) -> bool {
        !self.format.is_depth() && self.samples <= 1 && self.usage().contains(ImageUsage::COPY_TO)
    }

    pub(crate) fn require_blit_to(self, name: &str, to: Self, destination: &str) -> Result<()> {
        if self.format.is_depth() || to.format.is_depth()
            || self.format.is_uint() != to.format.is_uint()
            || self.samples > 1 || to.samples > 1
            || self.is_3d() || to.is_3d()
        {
            return Err(Error::new(
                "gpu.blit",
                format!(
                    "Cannot blit '{name}' ({:?}, {}x) into '{destination}' ({:?}, {}x)",
                    self.format, self.samples, to.format, to.samples,
                ),
                "Blit single-sampled two-dimensional colour images. Use integer formats on both ends when blitting integer values.",
            ));
        }
        Ok(())
    }

    pub fn is_3d(&self) -> bool {
        self.depth > 1
    }
    pub fn bytes(&self) -> u64 {
        self.width as u64
            * self.height as u64
            * self.depth.max(1) as u64
            * self.format.bytes()
            * self.samples.max(1) as u64
    }
}

/// Who touched a resource last, in the order of recording. Barriers follow from it.
#[derive(Clone, Copy, Default)]
pub(crate) struct Touched {
    pub write: (vk::PipelineStageFlags2, vk::AccessFlags2),
    /// Stages and accesses that have seen the last write.
    pub read: (vk::PipelineStageFlags2, vk::AccessFlags2),
    /// Current Vulkan image layout (`UNDEFINED` before first transition).
    pub layout: vk::ImageLayout,
    /// The last submitted ticket that wrote an image.
    pub last_image_write: u64,
    /// Something was written into it since it was made or taken for a new frame.
    pub filled: bool,
    /// How many unfinished lists use the buffer, how many of them write it, and how many [`Bytes`] are open here.
    used: u32,
    written: u32,
    open: u32,
}

pub(crate) type Barrier = (
    vk::PipelineStageFlags2,
    vk::AccessFlags2,
    vk::PipelineStageFlags2,
    vk::AccessFlags2,
);

impl Touched {
    pub(crate) fn same_image_use(self, other: Self) -> bool {
        self.layout == other.layout && self.write == other.write && self.read == other.read
            && self.last_image_write == other.last_image_write
    }

    pub(crate) fn image_access(
        &mut self,
        image: &ImageInner,
        stage: vk::PipelineStageFlags2,
        access: vk::AccessFlags2,
        write: bool,
        layout: vk::ImageLayout,
    ) -> (Option<Barrier>, Option<vk::ImageMemoryBarrier2<'static>>) {
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        if self.layout == layout {
            return (self.touch(stage, access, write), None);
        }
        let (src_stage, src_access) = if self.layout == vk::ImageLayout::UNDEFINED {
            (S::NONE, A::NONE)
        } else {
            (self.write.0 | self.read.0, self.write.1)
        };
        let barrier = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(stage)
            .dst_access_mask(access)
            .old_layout(self.layout)
            .new_layout(layout)
            .image(image.image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: image.desc.format.aspect(),
                ..WHOLE
            })
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
        self.layout = layout;
        if write {
            self.write = (stage, access & WRITES);
            self.read = Default::default();
            self.filled = true;
        } else {
            self.write = (stage, A::NONE);
            self.read = (stage, access);
        }
        (None, Some(barrier))
    }

    /// What must be waited for before this use.
    pub fn touch(
        &mut self,
        stage: vk::PipelineStageFlags2,
        access: vk::AccessFlags2,
        write: bool,
    ) -> Option<Barrier> {
        if write {
            let src = (self.write.0 | self.read.0, self.write.1);
            self.write = (stage, access & WRITES);
            self.read = Default::default();
            self.filled = true;
            (!src.0.is_empty()).then_some((src.0, src.1, stage, access))
        } else {
            let seen = self.read.0.contains(stage) && self.read.1.contains(access);
            self.read = (self.read.0 | stage, self.read.1 | access);
            (!seen && !self.write.0.is_empty()).then_some((
                self.write.0,
                self.write.1,
                stage,
                access,
            ))
        }
    }
}

impl Touched {
    /// A list that counted here never ran: whoever comes next waits for everything before it.
    pub fn doubt(&mut self) {
        self.write = (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_WRITE,
        );
        self.read = Default::default();
    }
}

/// An unfinished list uses the buffer. While this lives the memory stays, and nobody here touches it in a way that
/// clashes with the card.
pub(crate) struct Use {
    pub buffer: Arc<BufferInner>,
    write: bool,
}

impl Use {
    pub fn new(b: &Buffer, write: bool) -> Result<Use> {
        let mut t = lock(&b.0.touched);
        if write && t.open > 0 {
            return Err(Error::new(
                "gpu.buffer_busy",
                format!(
                    "The card would write into '{}' while it is read here",
                    b.0.name
                ),
                "Drop what Buffer::read gave before the buffer is written again, or use another buffer.",
            ));
        }
        t.used += 1;
        t.written += write as u32;
        Ok(Use {
            buffer: b.0.clone(),
            write,
        })
    }
}

impl Drop for Use {
    fn drop(&mut self) {
        let mut t = lock(&self.buffer.touched);
        t.used -= 1;
        t.written -= self.write as u32;
    }
}

/// The bytes of a readback buffer. While it lives the card is not allowed to write there.
pub struct Bytes(Buffer);

impl std::ops::Deref for Bytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        let b = &self.0.0;
        // SAFETY: mapped for the whole size, for as long as the buffer lives. Nobody writes: `Buffer::read` saw no
        // unfinished list that does, `Use::new` lets none begin, and `Buffer::write` takes no readback buffer.
        unsafe { std::slice::from_raw_parts(b.ptr, b.size as usize) }
    }
}

impl Drop for Bytes {
    fn drop(&mut self) {
        lock(&self.0.0.touched).open -= 1;
    }
}

pub(crate) const WRITES: vk::AccessFlags2 = vk::AccessFlags2::from_raw(
    vk::AccessFlags2::SHADER_STORAGE_WRITE.as_raw()
        | vk::AccessFlags2::TRANSFER_WRITE.as_raw()
        | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR.as_raw()
        | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE.as_raw()
        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw(),
);

/// Bytes on the card or in main memory. Clones are the same buffer; it goes when the last clone and the last
/// submission that uses it are gone.
#[derive(Clone)]
pub struct Buffer(pub(crate) Arc<BufferInner>);

pub(crate) struct BufferInner {
    core: Arc<Core>,
    pub name: String,
    pub buf: vk::Buffer,
    mem: vk::DeviceMemory,
    pub size: u64,
    pub addr: u64,
    pub ptr: *mut u8,
    kind: Memory,
    pub(crate) instances: Option<u32>,
    pub touched: Mutex<Touched>,
}
// SAFETY: `ptr` is mapped memory that lives as long as the buffer. A shared buffer is written through it only in
// Buffer::write, under the lock of `touched`, and read only through Bytes; the room of a list belongs to that list.
unsafe impl Send for BufferInner {}
unsafe impl Sync for BufferInner {}

/// A picture on the card.
#[derive(Clone)]
pub struct Image(pub(crate) Arc<ImageInner>);

pub(crate) struct ImageInner {
    core: Arc<Core>,
    pub name: String,
    pub image: vk::Image,
    pub view: vk::ImageView,
    mem: vk::DeviceMemory,
    pub desc: ImageDesc,
    pub touched: Mutex<Touched>,
}

impl Core {
    fn allocate(
        &self,
        what: &str,
        req: vk::MemoryRequirements,
        want: &[vk::MemoryPropertyFlags],
        address: bool,
    ) -> Result<vk::DeviceMemory> {
        let local = want[0].contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
        // Beyond the budget Windows moves memory of everybody to and fro: the desktop crawls. So refuse early.
        if local {
            let (used, budget) = self.budget();
            if used + req.size > budget {
                return Err(self.full(&format!("hold {what}"), req.size));
            }
        }
        let ty = want
            .iter()
            .find_map(|w| {
                (0..self.memory.memory_type_count).find(|i| {
                    req.memory_type_bits >> i & 1 == 1
                        && self.memory.memory_types[*i as usize]
                            .property_flags
                            .contains(*w)
                })
            })
            .ok_or_else(|| {
                self.error(
                    &format!("find memory for {what}"),
                    vk::Result::ERROR_FEATURE_NOT_PRESENT,
                )
            })?;
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(ty);
        if address {
            info = info.push_next(&mut flags);
        }
        let r = if self.fault(Fault::RefuseAllocation) {
            Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
        } else {
            unsafe { self.dev.allocate_memory(&info, None) }
        };
        r.map_err(|r| match r {
            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY => {
                self.full(&format!("hold {what}"), req.size)
            }
            r => self.error(&format!("hold {what}"), r),
        })
    }
}

impl Device {
    /// Tests whether a device-local allocation can be used for a new temporary resource.
    pub fn can_reuse_buffer(&self, buffer: &Buffer, request: BufferRequest) -> bool {
        Arc::ptr_eq(&self.0.core, &buffer.0.core)
            && buffer.0.kind == Memory::Device
            && match request {
                BufferRequest::Bytes(bytes) => buffer.0.instances.is_none() && buffer.size() == bytes,
                BufferRequest::Instances(count) => buffer.0.instances == Some(count),
            }
    }

    /// New buffer. The bytes are undefined until something writes them.
    pub fn buffer(&self, name: &str, size: u64, memory: Memory) -> Result<Buffer> {
        self.0
            .core
            .buffer(name, size, memory)
            .map(|b| Buffer(Arc::new(b)))
    }

    /// New image. The pixels are undefined until something writes them.
    pub fn image(&self, name: &str, desc: ImageDesc) -> Result<Image> {
        self.0.core.image(name, desc).map(|i| Image(Arc::new(i)))
    }
}

impl Core {
    pub fn buffer(self: &Arc<Core>, name: &str, size: u64, kind: Memory) -> Result<BufferInner> {
        use vk::BufferUsageFlags as U;
        use vk::MemoryPropertyFlags as M;
        self.alive()?;
        // sizes are kept to whole 16 bytes, so that clearing and copying never meet a loose end
        let size = size
            .max(16)
            .checked_next_multiple_of(16)
            .filter(|s| *s <= self.max_buffer)
            .ok_or_else(|| self.full(&format!("hold the buffer '{name}'"), size))?;
        let mut usage = U::STORAGE_BUFFER
            | U::UNIFORM_BUFFER
            | U::TRANSFER_SRC
            | U::TRANSFER_DST
            | U::SHADER_DEVICE_ADDRESS
            | U::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        if kind == Memory::Device {
            usage |= U::ACCELERATION_STRUCTURE_STORAGE_KHR
                | U::VERTEX_BUFFER
                | U::INDEX_BUFFER
                | U::INDIRECT_BUFFER;
        }
        let want: &[M] = match kind {
            Memory::Device => &[M::DEVICE_LOCAL],
            Memory::Upload => &[M::from_raw(
                M::HOST_VISIBLE.as_raw() | M::HOST_COHERENT.as_raw(),
            )],
            Memory::Readback => &[
                M::from_raw(
                    M::HOST_VISIBLE.as_raw() | M::HOST_COHERENT.as_raw() | M::HOST_CACHED.as_raw(),
                ),
                M::from_raw(M::HOST_VISIBLE.as_raw() | M::HOST_COHERENT.as_raw()),
            ],
        };
        let what = format!("make the buffer '{name}'");
        unsafe {
            let buf = self
                .dev
                .create_buffer(
                    &vk::BufferCreateInfo::default().size(size).usage(usage),
                    None,
                )
                .map_err(|r| self.error(&what, r))?;
            // from here on dropping `b` cleans up, whatever fails
            let mut b = BufferInner {
                core: self.clone(),
                name: name.into(),
                buf,
                mem: vk::DeviceMemory::null(),
                size,
                addr: 0,
                ptr: std::ptr::null_mut(),
                kind,
                instances: None,
                touched: Mutex::default(),
            };
            b.mem = self.allocate(
                &format!("the buffer '{name}'"),
                self.dev.get_buffer_memory_requirements(buf),
                want,
                true,
            )?;
            self.dev
                .bind_buffer_memory(buf, b.mem, 0)
                .map_err(|r| self.error(&what, r))?;
            if kind != Memory::Device {
                b.ptr = self
                    .dev
                    .map_memory(b.mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                    .map_err(|r| self.error(&what, r))?
                    .cast();
            }
            b.addr = self
                .dev
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf));
            Ok(b)
        }
    }

    fn image(self: &Arc<Core>, name: &str, desc: ImageDesc) -> Result<ImageInner> {
        use vk::ImageUsageFlags as U;
        self.alive()?;
        let is_3d = desc.depth > 1;
        let max = if is_3d {
            self.limits.max_image_dimension3_d
        } else {
            self.limits.max_image_dimension2_d
        };
        if desc.width == 0
            || desc.height == 0
            || desc.depth == 0
            || desc.width > max
            || desc.height > max
            || desc.depth > max
        {
            return Err(Error::new(
                "gpu.image_size",
                format!(
                    "The image '{name}' would be {} x {} x {} pixels",
                    desc.width, desc.height, desc.depth
                ),
                format!("Each side must be 1 to {max} pixels."),
            ));
        }
        let sample_flag = match desc.samples {
            0 | 1 => vk::SampleCountFlags::TYPE_1,
            2 => vk::SampleCountFlags::TYPE_2,
            4 => vk::SampleCountFlags::TYPE_4,
            8 => vk::SampleCountFlags::TYPE_8,
            n => {
                return Err(Error::new(
                    "gpu.image_samples",
                    format!("The image '{name}' asked for {n} samples"),
                    "Use 1, 2, 4 or 8 samples.",
                ));
            }
        };
        let intent = desc.usage();
        if !desc.supported_usage().contains(intent) || (is_3d && (desc.format.is_depth() || desc.samples > 1)) {
            return Err(Error::new(
                "gpu.image_usage",
                format!("The format, dimensions and samples of '{name}' do not support the requested uses"),
                "Choose uses that fit the format and sample count. Use two-dimensional depth and multisampled images.",
            ));
        }
        let attachment = if desc.format.is_depth() { U::DEPTH_STENCIL_ATTACHMENT } else { U::COLOR_ATTACHMENT };
        let usage = [
            (ImageUsage::SAMPLED, U::SAMPLED),
            (ImageUsage::STORAGE, U::STORAGE),
            (ImageUsage::COPY_FROM, U::TRANSFER_SRC),
            (ImageUsage::COPY_TO, U::TRANSFER_DST),
            (ImageUsage::ATTACHMENT, attachment),
        ].into_iter().filter(|(wanted, _)| intent.contains(*wanted))
            .fold(U::empty(), |usage, (_, flag)| usage | flag);
        let range = vk::ImageSubresourceRange {
            aspect_mask: desc.format.aspect(),
            ..WHOLE
        };
        let what = format!("make the image '{name}'");
        unsafe {
            let ci = vk::ImageCreateInfo::default()
                .image_type(if is_3d {
                    vk::ImageType::TYPE_3D
                } else {
                    vk::ImageType::TYPE_2D
                })
                .format(desc.format.vk())
                .extent(vk::Extent3D {
                    width: desc.width,
                    height: desc.height,
                    depth: desc.depth,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(sample_flag)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(usage);
            let image = self
                .dev
                .create_image(&ci, None)
                .map_err(|r| self.error(&what, r))?;
            let mut i = ImageInner {
                core: self.clone(),
                name: name.into(),
                image,
                view: vk::ImageView::null(),
                mem: vk::DeviceMemory::null(),
                desc,
                touched: Mutex::default(),
            };
            i.mem = self.allocate(
                &format!("the image '{name}'"),
                self.dev.get_image_memory_requirements(image),
                &[vk::MemoryPropertyFlags::DEVICE_LOCAL],
                false,
            )?;
            self.dev
                .bind_image_memory(image, i.mem, 0)
                .map_err(|r| self.error(&what, r))?;
            if usage.intersects(U::SAMPLED | U::STORAGE | attachment) {
                i.view = self
                .dev
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(if is_3d {
                            vk::ImageViewType::TYPE_3D
                        } else {
                            vk::ImageViewType::TYPE_2D
                        })
                        .format(desc.format.vk())
                        .subresource_range(range),
                    None,
                )
                    .map_err(|r| self.error(&what, r))?;
            }
            Ok(i)
        }
    }
}

pub(crate) const WHOLE: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
};

impl Buffer {
    #[cfg(feature = "graph-proof")]
    pub(crate) fn memory(&self) -> Memory {
        self.0.kind
    }

    pub fn name(&self) -> &str {
        &self.0.name
    }
    /// In bytes; at least what was asked for, rounded up to 16.
    pub fn size(&self) -> u64 {
        self.0.size
    }
    /// The address for shaders that follow pointers.
    /// Whether both handles refer to the same buffer.
    pub fn is(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    pub(crate) fn address(&self) -> u64 {
        self.0.addr
    }

    /// Does anybody else hold it: another handle, or work on the card?
    pub fn is_shared(&self) -> bool {
        Arc::strong_count(&self.0) > 1
    }

    /// Do `len` bytes from `offset` on lie inside?
    pub(crate) fn holds(&self, offset: u64, len: u64) -> bool {
        offset
            .checked_add(len)
            .is_some_and(|end| end <= self.0.size)
    }

    /// Writes into an upload buffer, from `offset` bytes on. Refused while an unfinished list uses the buffer.
    pub fn write<T: bytemuck::NoUninit>(&self, offset: u64, data: &[T]) -> Result<()> {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        if self.0.kind != Memory::Upload || !self.holds(offset, bytes.len() as u64) {
            return Err(Error::new(
                "gpu.buffer_write",
                format!(
                    "Cannot write {} bytes at {offset} into '{}' ({} bytes, {:?})",
                    bytes.len(),
                    self.0.name,
                    self.0.size,
                    self.0.kind
                ),
                "Use a buffer with Memory::Upload that is large enough, or Device::upload for a buffer on the card.",
            ));
        }
        // held to the end: two threads may write at once
        let mut t = lock(&self.0.touched);
        if t.used > 0 {
            return Err(self.busy());
        }
        // SAFETY: mapped, the range was checked, the card is done with it, and the lock keeps other threads out.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.0.ptr.add(offset as usize),
                bytes.len(),
            )
        };
        t.filled = true;
        Ok(())
    }

    fn busy(&self) -> Error {
        Error::new(
            "gpu.buffer_busy",
            format!("The card may still be working with '{}'", self.0.name),
            "Submit the list of commands that uses it and wait for it with Device::wait, or use another buffer.",
        )
    }

    /// The bytes of a readback buffer. Refused until the submission that fills it was waited for; the pass list does
    /// that for you.
    pub fn read(&self) -> Result<Bytes> {
        self.0.core.alive()?;
        if self.0.kind != Memory::Readback {
            return Err(Error::new(
                "gpu.buffer_read",
                format!("'{}' cannot be read here ({:?})", self.0.name, self.0.kind),
                "Copy it into a buffer with Memory::Readback.",
            ));
        }
        let mut t = lock(&self.0.touched);
        if t.written > 0 {
            return Err(self.busy());
        }
        t.open += 1;
        Ok(Bytes(self.clone()))
    }

    /// Has anything been written into it yet?
    pub fn is_filled(&self) -> bool {
        lock(&self.0.touched).filled
    }
    /// Forget the content: what is read next must be written first.
    pub fn forget(&self) {
        lock(&self.0.touched).filled = false;
    }
}

impl Image {
    pub(crate) fn require_usage(&self, usage: ImageUsage) -> Result<()> {
        if !self.desc().usage().contains(usage) {
            return Err(Error::new(
                "gpu.image_usage",
                format!("The image '{}' was not allocated for this use", self.name()),
                "Declare all uses in the image description before allocating it.",
            ));
        }
        Ok(())
    }

    /// Are both handles of the same image?
    pub fn is(&self, other: &Image) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
    /// Whether a presenter, readback or queued GPU operation still holds the image.
    pub fn is_shared(&self) -> bool {
        Arc::strong_count(&self.0) > 1
    }
    pub fn name(&self) -> &str {
        &self.0.name
    }
    pub fn desc(&self) -> ImageDesc {
        self.0.desc
    }
    /// Has anything been written into it yet?
    pub fn is_filled(&self) -> bool {
        lock(&self.0.touched).filled
    }
    /// Forget the content: what is read next must be written first.
    pub fn forget(&self) {
        lock(&self.0.touched).filled = false;
    }
}

impl Drop for BufferInner {
    fn drop(&mut self) {
        unsafe {
            self.core.dev.destroy_buffer(self.buf, None);
            self.core.dev.free_memory(self.mem, None);
        }
    }
}

impl Drop for ImageInner {
    fn drop(&mut self) {
        unsafe {
            self.core.dev.destroy_image_view(self.view, None);
            self.core.dev.destroy_image(self.image, None);
            self.core.dev.free_memory(self.mem, None);
        }
    }
}
