//! Optional GPU-side 8-bit sRGB picture packing for zero-readback Vulkan swapchain presentation
//! (`PictureOut::GpuImage`) and fast 8-bit direct NVENC video piping (`PictureOut::Rgba8`).

use crate::error::of_card;
use rendom_core::{Error, Failure};
use rendom_gpu::{Device, Format, Image, ImageDesc, Kernel};
use rendom_graph::{BufferId, Finished, Graph as Passes, Readback};
use rendom_shader::{Compiler, ShaderSource};

const PACK_SHADER: &str = "<rendom>/render/pack_rgba8.slang";
const IMAGE_RING_LEN: usize = 3;

/// How the finished sRGB picture leaves the graphics card.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PictureOut {
    /// Standard full readback (all layers, or `Rgb32F` picture when `picture_only` is enabled).
    #[default]
    Default,
    /// Pack sRGB to 8-bit `Rgba8` on the GPU and read back only 4 bytes/pixel (for `--video`).
    Rgba8,
    /// Pack sRGB to a persistent GPU image at the picture's display precision with zero GPU->CPU readback (for `rendom play`).
    GpuImage,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct PackParams {
    size: [u32; 2],
}

/// Per-frame output handle recorded into the pass graph.
pub(crate) enum PackedTarget {
    Default(Readback),
    Rgba8(Readback),
    GpuImage(Image),
}

/// Lazily compiled GPU packer and swapchain-source image ring.
pub(crate) struct PackOutput {
    gpu: Device,
    mode: PictureOut,
    image_format: Format,
    to_image: Option<Kernel>,
    to_u8: Option<Kernel>,
    ring: Vec<Image>,
    ring_size: [u32; 2],
    ring_next: usize,
}

impl PackOutput {
    pub fn new(gpu: &Device) -> Self {
        Self {
            gpu: gpu.clone(),
            mode: PictureOut::Default,
            image_format: Format::Rgba8,
            to_image: None,
            to_u8: None,
            ring: Vec::new(),
            ring_size: [0, 0],
            ring_next: 0,
        }
    }

    pub fn with_16_bit_image(mut self, enabled: bool) -> Self {
        if enabled {
            self.image_format = Format::Rgba16Unorm;
        }
        self
    }

    pub fn gpu(&self) -> &Device {
        &self.gpu
    }

    pub fn mode(&self) -> PictureOut {
        self.mode
    }

    pub fn set_mode(&mut self, mode: PictureOut, size: [u32; 2]) -> Result<(), Error> {
        match mode {
            PictureOut::Default => {}
            PictureOut::Rgba8 => {
                if self.to_u8.is_none() {
                    let shader = Compiler::new()
                        .compile(&ShaderSource::file(PACK_SHADER).define("TO_IMAGE", 0))
                        .map_err(of_card)?;
                    self.to_u8 = Some(self.gpu.kernel(&shader).map_err(of_card)?);
                }
            }
            PictureOut::GpuImage => {
                if self.to_image.is_none() {
                    let precision = if self.image_format == Format::Rgba16Unorm {
                        2
                    } else {
                        1
                    };
                    let shader = Compiler::new()
                        .compile(&ShaderSource::file(PACK_SHADER).define("TO_IMAGE", precision))
                        .map_err(of_card)?;
                    self.to_image = Some(self.gpu.kernel(&shader).map_err(of_card)?);
                }
                self.ensure_ring(size)?;
            }
        }
        self.mode = mode;
        Ok(())
    }

    fn ensure_ring(&mut self, size: [u32; 2]) -> Result<(), Error> {
        if self.ring.len() == IMAGE_RING_LEN && self.ring_size == size {
            return Ok(());
        }
        self.ring.clear();
        let desc = ImageDesc::new(size[0], size[1], self.image_format);
        for i in 0..IMAGE_RING_LEN {
            let img = self
                .gpu
                .image(&format!("play_picture_{i}"), desc)
                .map_err(of_card)?;
            self.ring.push(img);
        }
        self.ring_size = size;
        self.ring_next = 0;
        Ok(())
    }

    /// A distinct checkpoint image keeps the graph from discarding its write as overwritten.
    pub fn preview(
        &self,
        passes: &mut Passes,
        picture: BufferId,
        size: [u32; 2],
    ) -> Result<Image, Error> {
        let kernel = self.to_image.as_ref().ok_or_else(|| {
            Error::new(
                Failure::Usage,
                "render.picture_out",
                "progressive preview needs GPU image output",
                "set PictureOut::GpuImage before drawing",
            )
        })?;
        let image = self
            .gpu
            .image(
                "progressive picture",
                ImageDesc::new(size[0], size[1], self.image_format),
            )
            .map_err(of_card)?;
        Self::pack_image(passes, kernel, picture, &image, size);
        Ok(image)
    }

    fn pack_image(
        passes: &mut Passes,
        kernel: &Kernel,
        picture: BufferId,
        image: &Image,
        size: [u32; 2],
    ) {
        let dst = passes.image(image);
        passes
            .pass("pack_rgba8", kernel)
            .constants("params", &PackParams { size })
            .read("picture", picture)
            .write("out_image", dst)
            .threads([size[0], size[1], 1]);
    }

    /// Packs an RGB32F picture buffer straight to 8-bit `Rgba8` on the GPU and returns its readback.
    pub fn emit_u8(
        &mut self,
        passes: &mut Passes,
        picture: BufferId,
        size: [u32; 2],
    ) -> Result<Readback, Error> {
        if self.to_u8.is_none() {
            let shader = Compiler::new()
                .compile(&ShaderSource::file(PACK_SHADER).define("TO_IMAGE", 0))
                .map_err(of_card)?;
            self.to_u8 = Some(self.gpu.kernel(&shader).map_err(of_card)?);
        }
        let kernel = self.to_u8.as_ref().expect("pack_rgba8 u8 kernel compiled");
        let pixels = u64::from(size[0]) * u64::from(size[1]);
        let out_u8 = passes.temp_buffer("picture_rgba8", 4 * pixels);
        let params = PackParams { size };
        passes
            .pass("pack_rgba8", kernel)
            .constants("params", &params)
            .read("picture", picture)
            .write("out_u8", out_u8)
            .threads([size[0], size[1], 1]);
        Ok(passes.read_back(out_u8))
    }

    /// Appends the configured picture output operation to `passes`.
    pub fn emit(
        &mut self,
        passes: &mut Passes,
        picture: BufferId,
        size: [u32; 2],
    ) -> Result<PackedTarget, Error> {
        match self.mode {
            PictureOut::Default => Ok(PackedTarget::Default(passes.read_back(picture))),
            PictureOut::Rgba8 => {
                let kernel = self.to_u8.as_ref().expect("pack_rgba8 u8 kernel compiled");
                let pixels = u64::from(size[0]) * u64::from(size[1]);
                let out_u8 = passes.temp_buffer("picture_rgba8", 4 * pixels);
                let params = PackParams { size };
                passes
                    .pass("pack_rgba8", kernel)
                    .constants("params", &params)
                    .read("picture", picture)
                    .write("out_u8", out_u8)
                    .threads([size[0], size[1], 1]);
                Ok(PackedTarget::Rgba8(passes.read_back(out_u8)))
            }
            PictureOut::GpuImage => {
                self.ensure_ring(size)?;
                let kernel = self
                    .to_image
                    .as_ref()
                    .expect("pack_rgba8 image kernel compiled");
                let len = self.ring.len();
                let ready = (0..len)
                    .map(|offset| (self.ring_next + offset) % len)
                    .find(|&index| !self.ring[index].is_shared());
                let img = if let Some(index) = ready {
                    self.ring_next = (index + 1) % len;
                    self.ring[index].clone()
                } else {
                    self.gpu
                        .image(
                            "play_picture_in_flight",
                            ImageDesc::new(size[0], size[1], self.image_format),
                        )
                        .map_err(of_card)?
                };
                Self::pack_image(passes, kernel, picture, &img, size);
                Ok(PackedTarget::GpuImage(img))
            }
        }
    }
}

pub(crate) fn copy_rgba8_readback(
    done: &Finished,
    target: PackedTarget,
    size: [u32; 2],
    out: &mut Vec<u8>,
) -> Result<(), Error> {
    let PackedTarget::Rgba8(rb) = target else {
        return Err(Error::new(
            Failure::Usage,
            "render.picture_out",
            "finish_rgba8 requires set_picture_out(PictureOut::Rgba8) before start()",
            "call renderer.set_picture_out(PictureOut::Rgba8) before starting frames",
        ));
    };
    let bytes = done.bytes(rb).map_err(of_card)?;
    let used = size[0] as usize * size[1] as usize * 4;
    out.clear();
    out.extend_from_slice(&bytes[..used]);
    Ok(())
}

pub(crate) fn take_gpu_image(target: PackedTarget) -> Result<Image, Error> {
    let PackedTarget::GpuImage(img) = target else {
        return Err(Error::new(
            Failure::Usage,
            "render.picture_out",
            "finish_gpu_image requires set_picture_out(PictureOut::GpuImage) before start()",
            "call renderer.set_picture_out(PictureOut::GpuImage) before starting frames",
        ));
    };
    Ok(img)
}
