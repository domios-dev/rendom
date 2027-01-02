//! Native Vulkan swapchain presentation (`VK_KHR_surface` + `VK_KHR_win32_surface` + `VK_KHR_swapchain`).
//!
//! Blits a GPU [`Image`] directly onto a swapchain image with zero GPU->CPU pixel readback,
//! using triple buffering, per-swapchain-image present semaphores, and automatic resize recreation.

use crate::device::{Core, lock};
use crate::backend::{Presentation, Raw, Screen};
use crate::memory::WHOLE;
use crate::{Device, Error, Fault, Format, Image, ImageDesc, ImageUsage, Result, Ticket};
use ash::{khr, vk};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Weak};
use std::time::Instant;

type S = vk::PipelineStageFlags2;
type A = vk::AccessFlags2;

/// Number of frames allowed in flight for swapchain presentation (triple buffering).
const MAX_FRAMES: usize = 3;

/// Per-frame-in-flight command recording and acquire synchronization.
struct FrameSync {
    pool: vk::CommandPool,
    cb: vk::CommandBuffer,
    image_available: vk::Semaphore,
    in_flight: vk::Fence,
    /// Keeps the presented GPU image alive until `in_flight` completes on the card.
    kept_src: Option<Image>,
    kept_overlays: Vec<Image>,
}

/// One image lent by a window. Showing it returns it to that window.
pub struct LentImage(Arc<()>);

struct Loan {
    token: Weak<()>,
    index: u32,
    suboptimal: bool,
    size: (u32, u32),
}

/// Native Vulkan swapchain attached to a window handle.
///
/// Must be dropped before the underlying OS window is destroyed.
pub struct Swapchain {
    core: Arc<Core>,
    surface_loader: khr::surface::Instance,
    swapchain_loader: khr::swapchain::Device,
    surface: vk::SurfaceKHR,
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    format: vk::SurfaceFormatKHR,
    present_mode: vk::PresentModeKHR,
    extent: vk::Extent2D,
    uncapped: bool,
    frames: Vec<FrameSync>,
    frame_slot: usize,
    /// Indexed by acquired `image_index` so no present semaphore is reused while still queued.
    render_finished: Vec<vk::Semaphore>,
    loan: Option<Loan>,
    abandoned_image: bool,
}

/// Outcome of an age-checked swapchain update.
pub enum PresentOutcome {
    Hidden,
    Refused,
    Submitted(Instant),
}

/// How the picture is placed within the client area.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum Viewport {
    #[default]
    Fit,
    /// One output pixel per image pixel, with an offset from the centred picture.
    Pixels { pan: (i32, i32) },
}

/// An opaque, unscaled UI image drawn at client pixel coordinates.
pub struct Overlay<'a, I = Image> {
    pub image: &'a I,
    pub at: (u32, u32),
}

impl Device {
    /// Creates a Vulkan swapchain attached to `window`.
    ///
    /// Requires [`crate::DeviceOptions::present`] to be `true` when opening the [`Device`].
    /// When `uncapped` is `true`, prefers `IMMEDIATE` then `MAILBOX` then `FIFO`; otherwise `FIFO`.
    pub fn swapchain(
        &self,
        window: &(impl HasWindowHandle + ?Sized),
        width: u32,
        height: u32,
        uncapped: bool,
    ) -> Result<Swapchain> {
        let core = &self.0.core;
        core.alive()?;
        if !core.options.present {
            return Err(Error::new(
                "gpu.present_disabled",
                "This device was opened headless without window presentation",
                "Open Device with DeviceOptions { present: true, ..Default::default() }.",
            ));
        }

        let handle = window.window_handle().map_err(|e| {
            Error::new(
                "gpu.surface",
                format!("Could not read native window handle: {e}"),
                "Open a visible desktop window before creating a swapchain.",
            )
        })?;

        let surface = create_surface(core, handle.as_raw())?;
        let surface_loader = khr::surface::Instance::new(&core.entry, &core.instance);
        let swapchain_loader = khr::swapchain::Device::new(&core.instance, &core.dev);

        let supported = unsafe {
            surface_loader.get_physical_device_surface_support(core.gpu, core.family, surface)
        }
        .map_err(|r| {
            unsafe { surface_loader.destroy_surface(surface, None) };
            core.error("check window presentation support", r)
        })?;
        if !supported {
            unsafe { surface_loader.destroy_surface(surface, None) };
            return Err(Error::new(
                "gpu.unsupported",
                "The graphics queue cannot present to this window surface",
                "Update the graphics driver or run on the display GPU.",
            ));
        }

        let mut sc = Swapchain {
            core: core.clone(),
            surface_loader,
            swapchain_loader,
            surface,
            swapchain: vk::SwapchainKHR::null(),
            images: Vec::new(),
            format: vk::SurfaceFormatKHR::default(),
            present_mode: vk::PresentModeKHR::FIFO,
            extent: vk::Extent2D {
                width: 0,
                height: 0,
            },
            uncapped,
            frames: Vec::with_capacity(MAX_FRAMES),
            frame_slot: 0,
            render_finished: Vec::new(),
            loan: None,
            abandoned_image: false,
        };

        for _ in 0..MAX_FRAMES {
            sc.frames.push(create_frame_sync(core)?);
        }
        sc.recreate(width, height)?;
        Ok(sc)
    }
}

#[cfg(windows)]
fn create_surface(core: &Core, raw: RawWindowHandle) -> Result<vk::SurfaceKHR> {
    let RawWindowHandle::Win32(win32) = raw else {
        return Err(Error::new(
            "gpu.surface",
            "Expected a Win32 window handle on Windows",
            "Pass a Win32 window implementing HasWindowHandle.",
        ));
    };
    let hinstance = win32
        .hinstance
        .map(|h| h.get() as vk::HINSTANCE)
        .unwrap_or(0);
    let hwnd = win32.hwnd.get() as vk::HWND;
    let info = vk::Win32SurfaceCreateInfoKHR::default()
        .hinstance(hinstance)
        .hwnd(hwnd);
    let loader = khr::win32_surface::Instance::new(&core.entry, &core.instance);
    unsafe { loader.create_win32_surface(&info, None) }
        .map_err(|r| core.error("create a Win32 Vulkan surface", r))
}

#[cfg(not(windows))]
fn create_surface(_core: &Core, _raw: RawWindowHandle) -> Result<vk::SurfaceKHR> {
    Err(Error::new(
        "gpu.unsupported",
        "Native Vulkan swapchain is currently wired for Win32 surfaces",
        "Run on Windows or add the platform surface extension.",
    ))
}

fn create_frame_sync(core: &Core) -> Result<FrameSync> {
    let err = |what: &str, r: vk::Result| core.error(what, r);
    unsafe {
        let pool = core
            .dev
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(core.family)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                None,
            )
            .map_err(|r| err("create swapchain command pool", r))?;
        let cb = match core.dev.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        ) {
            Ok(cbs) => cbs[0],
            Err(r) => {
                core.dev.destroy_command_pool(pool, None);
                return Err(err("allocate swapchain command buffer", r));
            }
        };
        let image_available = match core
            .dev
            .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
        {
            Ok(s) => s,
            Err(r) => {
                core.dev.destroy_command_pool(pool, None);
                return Err(err("create swapchain acquire semaphore", r));
            }
        };
        let in_flight = match core.dev.create_fence(
            &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
            None,
        ) {
            Ok(f) => f,
            Err(r) => {
                core.dev.destroy_semaphore(image_available, None);
                core.dev.destroy_command_pool(pool, None);
                return Err(err("create swapchain frame fence", r));
            }
        };
        Ok(FrameSync {
            pool,
            cb,
            image_available,
            in_flight,
            kept_src: None,
            kept_overlays: Vec::new(),
        })
    }
}

impl Swapchain {
    /// Current swapchain image dimensions `(width, height)`.
    pub fn extent(&self) -> (u32, u32) {
        (self.extent.width, self.extent.height)
    }

    /// Number of swapchain images (typically 3 for triple buffering).
    pub fn image_count(&self) -> usize {
        self.images.len()
    }

    /// Human-readable name of the active Vulkan present mode.
    pub fn present_mode_name(&self) -> &'static str {
        match self.present_mode {
            vk::PresentModeKHR::IMMEDIATE => "immediate",
            vk::PresentModeKHR::MAILBOX => "mailbox",
            vk::PresentModeKHR::FIFO => "fifo",
            vk::PresentModeKHR::FIFO_RELAXED => "fifo_relaxed",
            _ => "other",
        }
    }

    /// Recreates the swapchain for `(width, height)`. Returns `Ok(false)` if minimized (0x0).
    pub fn resize(&mut self, width: u32, height: u32) -> Result<bool> {
        self.recreate(width, height)
    }

    fn release_loan(&mut self) -> Result<()> {
        if self.loan.is_none() {
            return Ok(());
        }
        let core = &self.core;
        let available = self.frames[self.frame_slot].image_available;
        let wait = [vk::SemaphoreSubmitInfo::default()
            .semaphore(available)
            .stage_mask(S::ALL_COMMANDS)];
        let submit = [vk::SubmitInfo2::default().wait_semaphore_infos(&wait)];
        let queue = lock(&core.queue);
        unsafe { core.dev.queue_submit2(*queue, &submit, vk::Fence::null()) }
            .map_err(|r| core.error("return the window's loan", r))?;
        self.loan = None;
        Ok(())
    }

    fn recreate(&mut self, width: u32, height: u32) -> Result<bool> {
        let core = self.core.clone();
        core.alive()?;
        if width == 0 || height == 0 {
            return Ok(false);
        }

        let caps = unsafe {
            self.surface_loader
                .get_physical_device_surface_capabilities(core.gpu, self.surface)
        }
        .map_err(|r| core.error("query window surface capabilities", r))?;

        let extent = choose_extent(&caps, width, height);
        if extent.width == 0 || extent.height == 0 {
            return Ok(false);
        }

        let formats = unsafe {
            self.surface_loader
                .get_physical_device_surface_formats(core.gpu, self.surface)
        }
        .map_err(|r| core.error("query window surface formats", r))?;
        let format = choose_format(&formats).ok_or_else(|| {
            Error::new(
                "gpu.surface",
                "Window surface reported no supported colour format",
                "Ensure the window is open on an active display.",
            )
        })?;

        let modes = unsafe {
            self.surface_loader
                .get_physical_device_surface_present_modes(core.gpu, self.surface)
        }
        .map_err(|r| core.error("query window present modes", r))?;
        let present_mode = choose_present_mode(&modes, self.uncapped);

        let desired = caps.min_image_count.max(MAX_FRAMES as u32);
        let image_count = if caps.max_image_count > 0 {
            desired.min(caps.max_image_count)
        } else {
            desired
        };

        let mut usage = vk::ImageUsageFlags::TRANSFER_DST;
        if caps
            .supported_usage_flags
            .contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        {
            usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
        }
        if !caps
            .supported_usage_flags
            .contains(vk::ImageUsageFlags::TRANSFER_DST)
        {
            return Err(Error::new(
                "gpu.unsupported",
                "Swapchain surface does not support TRANSFER_DST blits",
                "Update the graphics driver.",
            ));
        }

        let composite_alpha = choose_composite_alpha(caps.supported_composite_alpha);
        let pre_transform = if caps
            .supported_transforms
            .contains(vk::SurfaceTransformFlagsKHR::IDENTITY)
        {
            vk::SurfaceTransformFlagsKHR::IDENTITY
        } else {
            caps.current_transform
        };

        // Consume an unreturned acquire semaphore before reusing its frame slot.
        self.release_loan()?;
        // Wait for all in-flight swapchain work before retiring the old swapchain and semaphores.
        {
            let _queue = lock(&core.queue);
            core.alive()?;
            if core.fault(Fault::LoseDeviceAtResize) {
                return Err(core.error("drain the window for resize", vk::Result::ERROR_DEVICE_LOST));
            }
            unsafe { core.dev.device_wait_idle() }
                .map_err(|r| core.error("drain the window for resize", r))?;
        }
        for f in &mut self.frames {
            f.kept_src = None;
            f.kept_overlays.clear();
        }

        let old = self.swapchain;
        let ci = vk::SwapchainCreateInfoKHR::default()
            .surface(self.surface)
            .min_image_count(image_count)
            .image_format(format.format)
            .image_color_space(format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(pre_transform)
            .composite_alpha(composite_alpha)
            .present_mode(present_mode)
            .clipped(true)
            .old_swapchain(old);

        let replacement = unsafe { self.swapchain_loader.create_swapchain(&ci, None) }
            .map_err(|r| core.error("create Vulkan swapchain", r));
        // Passing old_swapchain retires it, even when replacement creation fails.
        self.clear_drawables();
        self.swapchain = replacement?;
        if let Err(error) = self.populate_drawables() {
            self.clear_drawables();
            return Err(error);
        }
        self.format = format;
        self.present_mode = present_mode;
        self.extent = extent;
        self.abandoned_image = false;
        Ok(true)
    }

    fn populate_drawables(&mut self) -> Result<()> {
        let core = &self.core;
        self.images = unsafe { self.swapchain_loader.get_swapchain_images(self.swapchain) }
            .map_err(|r| core.error("list swapchain images", r))?;
        for index in 0..self.images.len() {
            if index != 0 && core.fault(Fault::RefuseSwapchainAfterSemaphore) {
                return Err(core.error("create swapchain present semaphore", vk::Result::ERROR_OUT_OF_HOST_MEMORY));
            }
            let semaphore = unsafe { core.dev.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }
                .map_err(|r| core.error("create swapchain present semaphore", r))?;
            self.render_finished.push(semaphore);
        }
        Ok(())
    }

    fn clear_drawables(&mut self) {
        self.images.clear();
        self.extent = vk::Extent2D::default();
        unsafe {
            for semaphore in self.render_finished.drain(..) {
                self.core.dev.destroy_semaphore(semaphore, None);
            }
            let swapchain = std::mem::replace(&mut self.swapchain, vk::SwapchainKHR::null());
            if swapchain != vk::SwapchainKHR::null() {
                self.swapchain_loader.destroy_swapchain(swapchain, None);
            }
        }
    }
    /// Blits `src` directly onto the next swapchain image and presents it on the GPU with zero
    /// GPU->CPU readback. Preserves aspect ratio with black letterbox bars when needed.
    ///
    /// Returns `Ok(true)` if a frame was presented, or `Ok(false)` if the window is minimized.
    pub fn present(&mut self, src: &Image, window_size: (u32, u32)) -> Result<bool> {
        self.present_view(src, window_size, &[], Viewport::Fit, 0)
    }

    /// Presents a film picture at the selected scale and draws the UI panels above it.
    pub fn present_view(
        &mut self,
        src: &Image,
        window_size: (u32, u32),
        overlays: &[Overlay<'_>],
        viewport: Viewport,
        bottom_space: u32,
    ) -> Result<bool> {
        self.present_view_with_background(
            src,
            window_size,
            overlays,
            viewport,
            bottom_space,
            [0; 3],
        )
    }

    /// Presents with the specified sRGB colour in unused client space.
    pub fn present_view_with_background(
        &mut self,
        src: &Image,
        window_size: (u32, u32),
        overlays: &[Overlay<'_>],
        viewport: Viewport,
        bottom_space: u32,
        background: [u8; 3],
    ) -> Result<bool> {
        let Some(image) = self.lend(window_size)? else {
            return Ok(false);
        };
        let source = Raw::from(src);
        let images: Vec<_> = overlays.iter().map(|overlay| Raw::from(overlay.image)).collect();
        let overlays: Vec<_> = overlays.iter().zip(&images)
            .map(|(overlay, image)| Overlay { image, at: overlay.at }).collect();
        let after = self.core.tickets.at(self.core.committed.load(Ordering::SeqCst));
        Screen::show_view(self, image, Presentation {
            source: &source, overlays: &overlays, viewport, bottom_space, background,
        }, after)
    }

    /// Ask the caller to accept the picture just before handing it to the display.
    /// Keep the returned guard through the handoff so its state cannot change.
    pub fn present_if_current<G>(
        &mut self,
        src: &Image,
        window_size: (u32, u32),
        viewport: Viewport,
        bottom_space: u32,
        background: [u8; 3],
        wait_for_blit: bool,
        accept: impl FnOnce() -> Option<(Instant, G)>,
    ) -> Result<PresentOutcome> {
        let Some(image) = self.lend(window_size)? else {
            return Ok(PresentOutcome::Hidden);
        };
        self.encode_show(image, src, &[], viewport, bottom_space, background, None, Some((wait_for_blit, accept)))

    }

    /// Borrows the next drawable image. A minimized window or an outstanding loan has no image to lend.
    pub fn lend(&mut self, window_size: (u32, u32)) -> Result<Option<LentImage>> {
        let core = self.core.clone();
        core.alive()?;
        if window_size.0 == 0 || window_size.1 == 0 {
            return Ok(None);
        }
        if self.swapchain == vk::SwapchainKHR::null()
            || self.abandoned_image
            || self.extent.width != window_size.0
            || self.extent.height != window_size.1
        {
            if !self.recreate(window_size.0, window_size.1)? {
                return Ok(None);
            }
        }

        let token = Arc::new(());
        if let Some(loan) = &mut self.loan {
            if loan.token.strong_count() != 0 {
                return Ok(None);
            }
            // A dropped loan can be lent again without acquiring another image.
            loan.token = Arc::downgrade(&token);
            return Ok(Some(LentImage(token)));
        }

        let slot = self.frame_slot;
        let fence = self.frames[slot].in_flight;
        unsafe {
            core.dev
                .wait_for_fences(&[fence], true, 30_000_000_000)
                .map_err(|r| core.error("wait for swapchain frame slot", r))?;
        }
        // Previous blit in this slot has finished on the card; release its image handle.
        self.frames[slot].kept_src = None;
        self.frames[slot].kept_overlays.clear();

        let image_available = self.frames[slot].image_available;
        let (image_index, acquire_suboptimal) = match unsafe {
            self.swapchain_loader.acquire_next_image(
                self.swapchain,
                30_000_000_000,
                image_available,
                vk::Fence::null(),
            )
        } {
            Ok(pair) => pair,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                if !self.recreate(window_size.0, window_size.1)? {
                    return Ok(None);
                }
                match unsafe {
                    self.swapchain_loader.acquire_next_image(
                        self.swapchain,
                        30_000_000_000,
                        image_available,
                        vk::Fence::null(),
                    )
                } {
                    Ok(pair) => pair,
                    Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => return Ok(None),
                    Err(r) => return Err(core.error("acquire swapchain image", r)),
                }
            }
            Err(r) => return Err(core.error("acquire swapchain image", r)),
        };

        self.loan = Some(Loan {
            token: Arc::downgrade(&token),
            index: image_index,
            suboptimal: acquire_suboptimal,
            size: window_size,
        });
        Ok(Some(LentImage(token)))
    }

    /// Returns a borrowed image to the window with the contents of `src`, after issued work.
    pub fn show(&mut self, image: LentImage, src: &Image, after: Ticket) -> Result<bool> {
        Screen::show(self, image, &Raw::from(src), after)
    }

    pub(crate) fn encode_show<G>(

        &mut self,
        image: LentImage,
        src: &Image,
        overlays: &[Overlay<'_>],
        viewport: Viewport,
        bottom_space: u32,
        background: [u8; 3],
        after: Option<Ticket>,
        check: Option<(bool, impl FnOnce() -> Option<(Instant, G)>)>,
    ) -> Result<PresentOutcome> {

        let core = self.core.clone();
        core.alive()?;
        src.require_usage(ImageUsage::COPY_FROM)?;
        for overlay in overlays {
            overlay.image.require_usage(ImageUsage::COPY_FROM)?;
        }
        validate_present_formats(
            (src.name(), src.desc()),
            overlays.iter().map(|overlay| (overlay.image.name(), overlay.image.desc())),
        )?;
        let loan = self.loan.as_ref().filter(|loan| {
            loan.token.as_ptr() == Arc::as_ptr(&image.0)
        }).ok_or_else(|| Error::new("gpu.image_loan", "The window did not lend this image", "Borrow a new image from this window."))?;
        let (image_index, acquire_suboptimal, window_size) = (loan.index, loan.suboptimal, loan.size);
        let slot = self.frame_slot;
        let fence = self.frames[slot].in_flight;
        let image_available = self.frames[slot].image_available;
        let swap_img = self.images[image_index as usize];
        let render_done = self.render_finished[image_index as usize];
        let src_desc = src.desc();
        let picture_height = self.extent.height.saturating_sub(bottom_space).max(1);
        let (src_x, src_y, dst_x, dst_y, exact_1to1) = match viewport {
            Viewport::Fit => {
                let (x0, y0, x1, y1) = fit_aspect(
                    src_desc.width,
                    src_desc.height,
                    self.extent.width,
                    picture_height,
                );
                (
                    [0, src_desc.width as i32],
                    [0, src_desc.height as i32],
                    [x0, x1],
                    [y0, y1],
                    x1 - x0 == src_desc.width as i32 && y1 - y0 == src_desc.height as i32,
                )
            }
            Viewport::Pixels { pan } => {
                let (src_x, dst_x) = pixel_axis(src_desc.width, self.extent.width, pan.0);
                let (src_y, dst_y) = pixel_axis(src_desc.height, picture_height, pan.1);
                (src_x, src_y, dst_x, dst_y, true)
            }
        };
        let need_clear =
            dst_x != [0, self.extent.width as i32] || dst_y != [0, self.extent.height as i32];

        let mut queue = lock(&core.queue);
        core.alive()?;
        let committed = core.tickets.at(core.committed.load(Ordering::SeqCst));
        let after = after.unwrap_or(committed);
        if !committed.includes(after) || std::iter::once(src).chain(overlays.iter().map(|overlay| overlay.image)).any(|image| {
            let source = lock(&image.0.touched);
            let written = core.tickets.at(source.last_image_write);
            !source.filled || !after.includes(written)
        }) {
            return Err(Error::new("gpu.ticket", "The ticket does not cover every displayed image's last write",
                "Give the window a ticket that covers the picture and all overlays."));
        }
        let mut sources: Vec<(&Image, crate::memory::Touched)> = Vec::new();
        let pool = self.frames[slot].pool;
        let cb = self.frames[slot].cb;
        unsafe {
            core.dev
                .reset_command_pool(pool, vk::CommandPoolResetFlags::empty())
                .map_err(|r| core.error("reset swapchain command pool", r))?;
            core.dev
                .begin_command_buffer(
                    cb,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|r| core.error("begin swapchain command buffer", r))?;

            // Synchronize with whatever last wrote `src` on the shared queue and record our BLIT read
            // so future frames reusing `src` automatically emit a WAR barrier before overwriting it.
            let mut mem_barriers = Vec::with_capacity(1);
            let mut img_barriers = Vec::with_capacity(2);
            for src in std::iter::once(src).chain(overlays.iter().map(|overlay| overlay.image)) {
                if sources.iter().any(|(image, _)| image.is(src)) {
                    continue;
                }
                let mut t = *lock(&src.0.touched);
                let (wait, barrier) = t.image_access(&src.0, S::BLIT, A::TRANSFER_READ, false, vk::ImageLayout::GENERAL);
                sources.push((src, t));
                img_barriers.extend(barrier);
                if let Some((src_s, src_a, dst_s, dst_a)) = wait {
                    mem_barriers.push(vk::MemoryBarrier2::default()
                        .src_stage_mask(src_s)
                        .src_access_mask(src_a)
                        .dst_stage_mask(dst_s)
                        .dst_access_mask(dst_a));
                }
            }

            // Transition swapchain image UNDEFINED -> TRANSFER_DST_OPTIMAL after acquire semaphore.
            img_barriers.push(
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(S::ALL_TRANSFER)
                    .src_access_mask(A::NONE)
                    .dst_stage_mask(if need_clear { S::CLEAR } else { S::BLIT })
                    .dst_access_mask(A::TRANSFER_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .image(swap_img)
                    .subresource_range(WHOLE)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED),
            );
            core.dev.cmd_pipeline_barrier2(
                cb,
                &vk::DependencyInfo::default()
                    .memory_barriers(&mem_barriers)
                    .image_memory_barriers(&img_barriers),
            );

            if need_clear {
                let [r, g, b] = background.map(|channel| f32::from(channel) / 255.0);
                let background = vk::ClearColorValue {
                    float32: [r, g, b, 1.0],
                };
                core.dev.cmd_clear_color_image(
                    cb,
                    swap_img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &background,
                    &[WHOLE],
                );
                let clear_to_blit = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(S::CLEAR)
                    .src_access_mask(A::TRANSFER_WRITE)
                    .dst_stage_mask(S::BLIT)
                    .dst_access_mask(A::TRANSFER_WRITE)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .image(swap_img)
                    .subresource_range(WHOLE)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)];
                core.dev.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().image_memory_barriers(&clear_to_blit),
                );
            }

            let subresource = vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            };
            let region = [vk::ImageBlit {
                src_subresource: subresource,
                src_offsets: [
                    vk::Offset3D {
                        x: src_x[0],
                        y: src_y[0],
                        z: 0,
                    },
                    vk::Offset3D {
                        x: src_x[1],
                        y: src_y[1],
                        z: 1,
                    },
                ],
                dst_subresource: subresource,
                dst_offsets: [
                    vk::Offset3D {
                        x: dst_x[0],
                        y: dst_y[0],
                        z: 0,
                    },
                    vk::Offset3D {
                        x: dst_x[1],
                        y: dst_y[1],
                        z: 1,
                    },
                ],
            }];
            let filter = if exact_1to1 {
                vk::Filter::NEAREST
            } else {
                vk::Filter::LINEAR
            };
            core.dev.cmd_blit_image(
                cb,
                src.0.image,
                vk::ImageLayout::GENERAL,
                swap_img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &region,
                filter,
            );

            for overlay in overlays {
                let (x, y) = overlay.at;
                let desc = overlay.image.desc();
                let width = desc.width.min(self.extent.width.saturating_sub(x));
                let height = desc.height.min(self.extent.height.saturating_sub(y));
                if width == 0 || height == 0 {
                    continue;
                }
                let barrier = [vk::MemoryBarrier2::default()
                    .src_stage_mask(S::BLIT)
                    .src_access_mask(A::TRANSFER_WRITE)
                    .dst_stage_mask(S::BLIT)
                    .dst_access_mask(A::TRANSFER_WRITE)];
                core.dev.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().memory_barriers(&barrier),
                );
                let region = [vk::ImageBlit {
                    src_subresource: subresource,
                    src_offsets: [
                        vk::Offset3D::default(),
                        vk::Offset3D {
                            x: width as i32,
                            y: height as i32,
                            z: 1,
                        },
                    ],
                    dst_subresource: subresource,
                    dst_offsets: [
                        vk::Offset3D {
                            x: x as i32,
                            y: y as i32,
                            z: 0,
                        },
                        vk::Offset3D {
                            x: (x + width) as i32,
                            y: (y + height) as i32,
                            z: 1,
                        },
                    ],
                }];
                core.dev.cmd_blit_image(
                    cb,
                    overlay.image.0.image,
                    vk::ImageLayout::GENERAL,
                    swap_img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &region,
                    vk::Filter::NEAREST,
                );
            }

            // Transition swapchain image TRANSFER_DST_OPTIMAL -> PRESENT_SRC_KHR.
            let to_present = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(S::BLIT)
                .src_access_mask(A::TRANSFER_WRITE)
                .dst_stage_mask(S::ALL_TRANSFER)
                .dst_access_mask(A::NONE)
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                .image(swap_img)
                .subresource_range(WHOLE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)];
            core.dev.cmd_pipeline_barrier2(
                cb,
                &vk::DependencyInfo::default().image_memory_barriers(&to_present),
            );

            core.dev
                .end_command_buffer(cb)
                .map_err(|r| core.error("end swapchain command buffer", r))?;
        }

        let checked = check.is_some();
        let (submitted_at, present_res) = unsafe {
            let wait = [vk::SemaphoreSubmitInfo::default()
                .semaphore(image_available)
                .stage_mask(S::ALL_TRANSFER)];
            let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(cb)];
            let signal = [vk::SemaphoreSubmitInfo::default()
                .semaphore(render_done)
                .stage_mask(S::ALL_COMMANDS)];
            let submit = [vk::SubmitInfo2::default()
                .wait_semaphore_infos(&wait)
                .command_buffer_infos(&cbs)
                .signal_semaphore_infos(&signal)];
            core.dev
                .reset_fences(&[fence])
                .map_err(|r| core.error("reset swapchain frame fence", r))?;
            core.dev
                .queue_submit2(*queue, &submit, fence)
                .map_err(|r| core.error("submit swapchain blit", r))?;

            for (image, state) in sources {
                *lock(&image.0.touched) = state;
            }
            self.frames[slot].kept_src = Some(src.clone());
            self.frames[slot].kept_overlays.extend(overlays.iter().map(|overlay| overlay.image.clone()));
            // The successful submission consumed this loan's acquire semaphore.
            self.loan = None;
            self.frame_slot = (self.frame_slot + 1) % MAX_FRAMES;

            let (submitted_at, guard) = if let Some((wait_for_blit, accept)) = check {
                if wait_for_blit {
                    drop(queue);
                    core.dev.wait_for_fences(&[fence], true, 30_000_000_000)
                        .map_err(|r| core.error("wait for the timed swapchain blit", r))?;
                    queue = lock(&core.queue);
                    core.alive()?;
                }
                let Some((at, guard)) = accept() else {
                    // This image is still acquired. Retire its swapchain on the next lend.
                    self.abandoned_image = true;
                    return Ok(PresentOutcome::Refused);
                };
                (at, Some(guard))
            } else {
                (Instant::now(), None)
            };
            let wait_present = [render_done];
            let swapchains = [self.swapchain];
            let indices = [image_index];
            let present_info = vk::PresentInfoKHR::default()
                .wait_semaphores(&wait_present)
                .swapchains(&swapchains)
                .image_indices(&indices);
            let result = self.swapchain_loader.queue_present(*queue, &present_info);
            drop(guard);
            (submitted_at, result)
        };

        drop(queue);

        match present_res {
            Ok(false) if !acquire_suboptimal => Ok(PresentOutcome::Submitted(submitted_at)),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) if checked => {
                self.abandoned_image = true;
                Ok(PresentOutcome::Hidden)
            }
            Ok(_) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                let _ = self.recreate(window_size.0, window_size.1)?;
                Ok(PresentOutcome::Submitted(submitted_at))
            }
            Err(r) => Err(core.error("present swapchain image", r)),
        }
    }
}

impl Drop for Swapchain {
    fn drop(&mut self) {
        let _ = self.release_loan();
        unsafe {
            {
                let _queue = lock(&self.core.queue);
                let _ = self.core.dev.device_wait_idle();
            }
            for f in &mut self.frames {
                f.kept_src = None;
                f.kept_overlays.clear();
            }
            for sem in self.render_finished.drain(..) {
                self.core.dev.destroy_semaphore(sem, None);
            }
            for f in self.frames.drain(..) {
                self.core.dev.destroy_fence(f.in_flight, None);
                self.core.dev.destroy_semaphore(f.image_available, None);
                self.core.dev.destroy_command_pool(f.pool, None);
            }
            if self.swapchain != vk::SwapchainKHR::null() {
                self.swapchain_loader
                    .destroy_swapchain(self.swapchain, None);
            }
            if self.surface != vk::SurfaceKHR::null() {
                self.surface_loader.destroy_surface(self.surface, None);
            }
        }
    }
}

fn choose_extent(caps: &vk::SurfaceCapabilitiesKHR, width: u32, height: u32) -> vk::Extent2D {
    if caps.current_extent.width != u32::MAX {
        caps.current_extent
    } else {
        vk::Extent2D {
            width: width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
            height: height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
        }
    }
}

fn validate_present_formats<'a>(
    source: (&'a str, ImageDesc),
    overlays: impl IntoIterator<Item = (&'a str, ImageDesc)>,
) -> Result<()> {
    // Surface formats accepted by choose_format are single-sampled non-integer colour.
    let window = ImageDesc::new(1, 1, Format::Rgba8);
    for (name, desc) in std::iter::once(source).chain(overlays) {
        desc.require_blit_to(name, window, "window")?;
    }
    Ok(())
}

/// Prefer UNORM sRGB-nonlinear so already-sRGB `R8G8B8A8_UNORM` images blit without double gamma.
fn choose_format(formats: &[vk::SurfaceFormatKHR]) -> Option<vk::SurfaceFormatKHR> {
    let preferred = [
        (
            vk::Format::B8G8R8A8_UNORM,
            vk::ColorSpaceKHR::SRGB_NONLINEAR,
        ),
        (
            vk::Format::R8G8B8A8_UNORM,
            vk::ColorSpaceKHR::SRGB_NONLINEAR,
        ),
    ];
    for (fmt, space) in preferred {
        if let Some(found) = formats
            .iter()
            .find(|f| f.format == fmt && f.color_space == space)
        {
            return Some(*found);
        }
    }
    // The encoder blits non-integer colour and clears the window with float values.
    formats.iter().copied().find(|format| matches!(
        format.format,
        vk::Format::B8G8R8A8_UNORM | vk::Format::R8G8B8A8_UNORM
            | vk::Format::B8G8R8A8_SRGB | vk::Format::R8G8B8A8_SRGB
            | vk::Format::A8B8G8R8_UNORM_PACK32 | vk::Format::A8B8G8R8_SRGB_PACK32
            | vk::Format::A2B10G10R10_UNORM_PACK32 | vk::Format::A2R10G10B10_UNORM_PACK32
            | vk::Format::R16G16B16A16_UNORM | vk::Format::R16G16B16A16_SFLOAT
    ))
}

fn choose_present_mode(modes: &[vk::PresentModeKHR], uncapped: bool) -> vk::PresentModeKHR {
    if uncapped {
        for wanted in [vk::PresentModeKHR::IMMEDIATE, vk::PresentModeKHR::MAILBOX] {
            if modes.contains(&wanted) {
                return wanted;
            }
        }
    }
    vk::PresentModeKHR::FIFO
}

fn choose_composite_alpha(supported: vk::CompositeAlphaFlagsKHR) -> vk::CompositeAlphaFlagsKHR {
    for flag in [
        vk::CompositeAlphaFlagsKHR::OPAQUE,
        vk::CompositeAlphaFlagsKHR::INHERIT,
        vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
        vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
    ] {
        if supported.contains(flag) {
            return flag;
        }
    }
    vk::CompositeAlphaFlagsKHR::OPAQUE
}

fn pixel_axis(source: u32, client: u32, pan: i32) -> ([i32; 2], [i32; 2]) {
    let source = source as i32;
    let client = client as i32;
    if source <= client {
        let start = (client - source) / 2;
        ([0, source], [start, start + source])
    } else {
        let crop = ((source - client) / 2)
            .saturating_sub(pan)
            .clamp(0, source - client);
        ([crop, crop + client], [0, client])
    }
}

/// Computes centered aspect-ratio-preserving blit destination bounds inside `(dst_w, dst_h)`.
pub(crate) fn fit_aspect(src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> (i32, i32, i32, i32) {
    let src_aspect = src_w as f64 / src_h.max(1) as f64;
    let dst_aspect = dst_w as f64 / dst_h.max(1) as f64;
    let (w, h) = if (src_aspect - dst_aspect).abs() < 1e-4 {
        (dst_w as i32, dst_h as i32)
    } else if src_aspect > dst_aspect {
        let h = ((dst_w as f64 / src_aspect).round() as i32).clamp(1, dst_h as i32);
        (dst_w as i32, h)
    } else {
        let w = ((dst_h as f64 * src_aspect).round() as i32).clamp(1, dst_w as i32);
        (w, dst_h as i32)
    };
    let x0 = (dst_w as i32 - w) / 2;
    let y0 = (dst_h as i32 - h) / 2;
    (x0, y0, x0 + w, y0 + h)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presentation_refuses_integer_sources_and_overlays() {
        let color = ImageDesc::new(1, 1, Format::Rgba8);
        let integer = ImageDesc::new(1, 1, Format::R32Uint);
        for (src, overlay, refused) in [
            (integer, color, "source"),
            (color, integer, "overlay"),
        ] {
            let error = validate_present_formats(("source", src), [("overlay", overlay)])
                .unwrap_err();
            assert_eq!(error.code, "gpu.blit");
            assert!(error.message.contains(refused));
        }
        validate_present_formats(("source", color), [("overlay", color)]).unwrap();
        let integer_window = vk::SurfaceFormatKHR::default().format(vk::Format::R32_UINT);
        let fallback_window = vk::SurfaceFormatKHR::default().format(vk::Format::B8G8R8A8_SRGB);
        assert!(choose_format(&[integer_window]).is_none());
        assert_eq!(
            choose_format(&[integer_window, fallback_window]).unwrap().format,
            fallback_window.format,
        );
    }

    #[test]
    fn fit_aspect_preserves_ratio_and_centers() {
        assert_eq!(fit_aspect(1920, 1080, 1280, 720), (0, 0, 1280, 720));
        // Wide 16:9 inside square 1000x1000 -> 1000x563 centered vertically
        let (x0, y0, x1, y1) = fit_aspect(1920, 1080, 1000, 1000);
        assert_eq!((x0, x1), (0, 1000));
        assert!(y0 > 200 && y1 < 800 && (y1 - y0 - 563).abs() <= 1);
        // Portrait 9:16 inside 16:9 -> centered horizontally
        let (x0, y0, x1, y1) = fit_aspect(1080, 1920, 1600, 900);
        assert_eq!((y0, y1), (0, 900));
        assert!(x0 > 500 && x1 < 1100 && (x1 - x0 - 506).abs() <= 1);
    }

    #[test]
    fn present_mode_selection_respects_uncapped_flag() {
        let all = [
            vk::PresentModeKHR::FIFO,
            vk::PresentModeKHR::MAILBOX,
            vk::PresentModeKHR::IMMEDIATE,
        ];
        assert_eq!(choose_present_mode(&all, false), vk::PresentModeKHR::FIFO);
        assert_eq!(
            choose_present_mode(&all, true),
            vk::PresentModeKHR::IMMEDIATE
        );
        let no_imm = [vk::PresentModeKHR::FIFO, vk::PresentModeKHR::MAILBOX];
        assert_eq!(
            choose_present_mode(&no_imm, true),
            vk::PresentModeKHR::MAILBOX
        );
    }
}
