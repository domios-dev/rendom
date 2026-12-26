use crate::{
    ColorSpace, Extent2D, ImageDescriptor, ImageError, PixelFormat, SampleType, linear_to_srgb,
    rec709_to_linear, srgb_to_linear,
};
use half::f16;

/// Strongly typed, tightly-packed, top-to-bottom row-major pixel storage.
#[derive(Debug, Clone, PartialEq)]
pub enum PixelBuffer {
    U8(Vec<u8>),
    U16(Vec<u16>),
    U32(Vec<u32>),
    F16(Vec<f16>),
    F32(Vec<f32>),
}

impl PixelBuffer {
    /// Creates a zero-initialized buffer of `sample_count` samples.
    pub fn zeros(sample_type: SampleType, sample_count: usize) -> Self {
        match sample_type {
            SampleType::U8 => Self::U8(vec![0; sample_count]),
            SampleType::U16 => Self::U16(vec![0; sample_count]),
            SampleType::U32 => Self::U32(vec![0; sample_count]),
            SampleType::F16 => Self::F16(vec![f16::ZERO; sample_count]),
            SampleType::F32 => Self::F32(vec![0.0; sample_count]),
        }
    }

    /// Scalar sample type stored in this buffer.
    pub const fn sample_type(&self) -> SampleType {
        match self {
            Self::U8(_) => SampleType::U8,
            Self::U16(_) => SampleType::U16,
            Self::U32(_) => SampleType::U32,
            Self::F16(_) => SampleType::F16,
            Self::F32(_) => SampleType::F32,
        }
    }

    /// Number of scalar channel samples in this buffer.
    pub fn len_samples(&self) -> usize {
        match self {
            Self::U8(v) => v.len(),
            Self::U16(v) => v.len(),
            Self::U32(v) => v.len(),
            Self::F16(v) => v.len(),
            Self::F32(v) => v.len(),
        }
    }

    /// Returns `true` if the buffer contains zero samples.
    pub fn is_empty(&self) -> bool {
        self.len_samples() == 0
    }

    /// Tightly-packed byte size of the buffer.
    pub fn byte_len(&self) -> usize {
        self.len_samples() * self.sample_type().bytes_per_sample()
    }

    pub fn as_u8(&self) -> Option<&[u8]> {
        match self {
            Self::U8(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_u16(&self) -> Option<&[u16]> {
        match self {
            Self::U16(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<&[u32]> {
        match self {
            Self::U32(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_f16(&self) -> Option<&[f16]> {
        match self {
            Self::F16(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<&[f32]> {
        match self {
            Self::F32(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_u8_mut(&mut self) -> Option<&mut [u8]> {
        match self {
            Self::U8(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_u16_mut(&mut self) -> Option<&mut [u16]> {
        match self {
            Self::U16(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_u32_mut(&mut self) -> Option<&mut [u32]> {
        match self {
            Self::U32(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_f16_mut(&mut self) -> Option<&mut [f16]> {
        match self {
            Self::F16(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_f32_mut(&mut self) -> Option<&mut [f32]> {
        match self {
            Self::F32(v) => Some(v),
            _ => None,
        }
    }

    /// Decodes a tightly-packed little-endian byte slice (such as a GPU readback buffer).
    pub fn from_le_bytes(descriptor: ImageDescriptor, bytes: &[u8]) -> Result<Self, ImageError> {
        let expected = descriptor.checked_byte_len()?;
        if bytes.len() != expected {
            return Err(ImageError::InvalidByteLength {
                size: descriptor.size,
                format: descriptor.format,
                expected,
                actual: bytes.len(),
            });
        }
        let buf = match descriptor.format.sample_type() {
            SampleType::U8 => Self::U8(bytes.to_vec()),
            SampleType::U16 => {
                let mut out = Vec::with_capacity(bytes.len() / 2);
                for chunk in bytes.chunks_exact(2) {
                    out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
                }
                Self::U16(out)
            }
            SampleType::U32 => {
                let mut out = Vec::with_capacity(bytes.len() / 4);
                for chunk in bytes.chunks_exact(4) {
                    out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                Self::U32(out)
            }
            SampleType::F16 => {
                let mut out = Vec::with_capacity(bytes.len() / 2);
                for chunk in bytes.chunks_exact(2) {
                    out.push(f16::from_le_bytes([chunk[0], chunk[1]]));
                }
                Self::F16(out)
            }
            SampleType::F32 => {
                let mut out = Vec::with_capacity(bytes.len() / 4);
                for chunk in bytes.chunks_exact(4) {
                    out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                Self::F32(out)
            }
        };
        Ok(buf)
    }

    /// Encodes the buffer into tightly-packed little-endian bytes.
    pub fn to_le_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.byte_len());
        match self {
            Self::U8(v) => out.extend_from_slice(v),
            Self::U16(v) => {
                for &x in v {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
            Self::U32(v) => {
                for &x in v {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
            Self::F16(v) => {
                for &x in v {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
            Self::F32(v) => {
                for &x in v {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
        out
    }

    /// Counts non-finite (`NaN` and `±Inf`) samples in floating-point buffers.
    pub fn count_non_finite(&self) -> (usize, usize) {
        let mut nan_count = 0usize;
        let mut inf_count = 0usize;
        match self {
            Self::F16(v) => {
                for &x in v {
                    if x.is_nan() {
                        nan_count += 1;
                    } else if x.is_infinite() {
                        inf_count += 1;
                    }
                }
            }
            Self::F32(v) => {
                let count_slice = |slice: &[f32]| -> (usize, usize) {
                    let mut n = 0usize;
                    let mut i = 0usize;
                    for &x in slice {
                        let bits = x.to_bits();
                        if (bits & 0x7f80_0000) == 0x7f80_0000 {
                            if (bits & 0x007f_ffff) != 0 {
                                n += 1;
                            } else {
                                i += 1;
                            }
                        }
                    }
                    (n, i)
                };
                if v.len() >= 1_000_000 {
                    let threads = std::thread::available_parallelism()
                        .map_or(1, |n| n.get())
                        .clamp(1, 8);
                    let chunk = v.len().div_ceil(threads);
                    std::thread::scope(|scope| {
                        let handles: Vec<_> = v
                            .chunks(chunk)
                            .map(|part| scope.spawn(move || count_slice(part)))
                            .collect();
                        for h in handles {
                            let (n, i) = h.join().expect("non-finite check worker panicked");
                            nan_count += n;
                            inf_count += i;
                        }
                    });
                } else {
                    (nan_count, inf_count) = count_slice(v);
                }
            }
            Self::U8(_) | Self::U16(_) | Self::U32(_) => {}
        }
        (nan_count, inf_count)
    }
}

/// A validated 2D image with explicit size, pixel format, colour space, and tightly-packed pixels.
#[derive(Debug, Clone, PartialEq)]
pub struct Image {
    descriptor: ImageDescriptor,
    pixels: PixelBuffer,
}

impl Image {
    /// Constructs an image after validating that `pixels` matches `descriptor`.
    pub fn new(descriptor: ImageDescriptor, pixels: PixelBuffer) -> Result<Self, ImageError> {
        if descriptor.size.width == 0 || descriptor.size.height == 0 {
            return Err(ImageError::ZeroDimension {
                width: descriptor.size.width,
                height: descriptor.size.height,
            });
        }
        let expected_type = descriptor.format.sample_type();
        let actual_type = pixels.sample_type();
        if expected_type != actual_type {
            return Err(ImageError::SampleTypeMismatch {
                format: descriptor.format,
                expected: expected_type,
                actual: actual_type,
            });
        }
        let expected_samples = descriptor.checked_sample_count()?;
        let actual_samples = pixels.len_samples();
        if actual_samples != expected_samples {
            return Err(ImageError::BufferLengthMismatch {
                size: descriptor.size,
                format: descriptor.format,
                expected: expected_samples,
                actual: actual_samples,
            });
        }
        Ok(Self { descriptor, pixels })
    }

    /// Creates a zero-filled image with the given descriptor.
    pub fn zeros(descriptor: ImageDescriptor) -> Result<Self, ImageError> {
        let sample_count = descriptor.checked_sample_count()?;
        let pixels = PixelBuffer::zeros(descriptor.format.sample_type(), sample_count);
        Self::new(descriptor, pixels)
    }

    /// Creates an image from a `Vec<u8>` buffer.
    pub fn from_u8(
        size: Extent2D,
        format: PixelFormat,
        color_space: ColorSpace,
        data: Vec<u8>,
    ) -> Result<Self, ImageError> {
        let descriptor = ImageDescriptor::from_extent(size, format, color_space)?;
        Self::new(descriptor, PixelBuffer::U8(data))
    }

    /// Creates an image from a `Vec<u16>` buffer.
    pub fn from_u16(
        size: Extent2D,
        format: PixelFormat,
        color_space: ColorSpace,
        data: Vec<u16>,
    ) -> Result<Self, ImageError> {
        let descriptor = ImageDescriptor::from_extent(size, format, color_space)?;
        Self::new(descriptor, PixelBuffer::U16(data))
    }

    /// Creates an image from a `Vec<u32>` buffer.
    pub fn from_u32(
        size: Extent2D,
        format: PixelFormat,
        color_space: ColorSpace,
        data: Vec<u32>,
    ) -> Result<Self, ImageError> {
        let descriptor = ImageDescriptor::from_extent(size, format, color_space)?;
        Self::new(descriptor, PixelBuffer::U32(data))
    }

    /// Creates an image from a `Vec<f16>` buffer.
    pub fn from_f16(
        size: Extent2D,
        format: PixelFormat,
        color_space: ColorSpace,
        data: Vec<f16>,
    ) -> Result<Self, ImageError> {
        let descriptor = ImageDescriptor::from_extent(size, format, color_space)?;
        Self::new(descriptor, PixelBuffer::F16(data))
    }

    /// Creates an image from a `Vec<f32>` buffer.
    pub fn from_f32(
        size: Extent2D,
        format: PixelFormat,
        color_space: ColorSpace,
        data: Vec<f32>,
    ) -> Result<Self, ImageError> {
        let descriptor = ImageDescriptor::from_extent(size, format, color_space)?;
        Self::new(descriptor, PixelBuffer::F32(data))
    }

    /// Creates an image from tightly-packed little-endian bytes (e.g. GPU staging buffer).
    pub fn from_le_bytes(descriptor: ImageDescriptor, bytes: &[u8]) -> Result<Self, ImageError> {
        let pixels = PixelBuffer::from_le_bytes(descriptor, bytes)?;
        Self::new(descriptor, pixels)
    }

    pub const fn descriptor(&self) -> ImageDescriptor {
        self.descriptor
    }

    pub const fn size(&self) -> Extent2D {
        self.descriptor.size
    }

    pub const fn width(&self) -> u32 {
        self.descriptor.size.width
    }

    pub const fn height(&self) -> u32 {
        self.descriptor.size.height
    }

    pub const fn format(&self) -> PixelFormat {
        self.descriptor.format
    }

    pub const fn color_space(&self) -> ColorSpace {
        self.descriptor.color_space
    }

    pub const fn pixels(&self) -> &PixelBuffer {
        &self.pixels
    }

    pub fn pixels_mut(&mut self) -> &mut PixelBuffer {
        &mut self.pixels
    }

    /// Consumes the image and returns its underlying pixel buffer.
    pub fn into_pixels(self) -> PixelBuffer {
        self.pixels
    }

    /// Tightly-packed pixel memory footprint in bytes.
    pub fn byte_len(&self) -> usize {
        self.pixels.byte_len()
    }

    /// Counts `(nan_count, inf_count)` across all samples in this image.
    pub fn count_non_finite(&self) -> (usize, usize) {
        self.pixels.count_non_finite()
    }

    /// Converts a colour image (RGB or RGBA) to normalized display-sRGB `[r, g, b]` floats.
    ///
    /// - `Srgb`: normalized directly (`u8 / 255.0`, `u16 / 65535.0`, or float as-is).
    /// - `LinearSrgb` / `LinearRec2020`: applies the sRGB transfer function to clamped `[0, ∞)` values (preserving non-finite values so checks can detect them).
    /// - `Rec709`: converts BT.709 OETF -> linear -> sRGB.
    /// - `Data`: returns `UnsupportedConversion`.
    pub fn to_srgb_rgb_f32(&self) -> Result<Vec<[f32; 3]>, ImageError> {
        if self.color_space().is_data() {
            return Err(ImageError::UnsupportedConversion {
                reason: "cannot convert ColorSpace::Data image to sRGB colour".to_string(),
            });
        }
        let ch = self.format().channels();
        if ch < 3 {
            return Err(ImageError::UnsupportedConversion {
                reason: format!(
                    "expected 3 or 4 channels for RGB conversion, got {:?}",
                    self.format()
                ),
            });
        }
        let n_pixels = self.size().checked_pixel_count().unwrap();
        let mut out = Vec::with_capacity(n_pixels);

        let map_channel = |v: f32| -> f32 {
            match self.color_space() {
                ColorSpace::Srgb => v,
                ColorSpace::LinearSrgb | ColorSpace::LinearRec2020 => linear_to_srgb(v),
                ColorSpace::Rec709 => linear_to_srgb(rec709_to_linear(v)),
                ColorSpace::Data => v,
            }
        };

        match &self.pixels {
            PixelBuffer::U8(buf) => {
                for px in buf.chunks_exact(ch) {
                    out.push([
                        map_channel(px[0] as f32 / 255.0),
                        map_channel(px[1] as f32 / 255.0),
                        map_channel(px[2] as f32 / 255.0),
                    ]);
                }
            }
            PixelBuffer::U16(buf) => {
                for px in buf.chunks_exact(ch) {
                    out.push([
                        map_channel(px[0] as f32 / 65535.0),
                        map_channel(px[1] as f32 / 65535.0),
                        map_channel(px[2] as f32 / 65535.0),
                    ]);
                }
            }
            PixelBuffer::F16(buf) => {
                for px in buf.chunks_exact(ch) {
                    out.push([
                        map_channel(px[0].to_f32()),
                        map_channel(px[1].to_f32()),
                        map_channel(px[2].to_f32()),
                    ]);
                }
            }
            PixelBuffer::F32(buf) => {
                for px in buf.chunks_exact(ch) {
                    out.push([map_channel(px[0]), map_channel(px[1]), map_channel(px[2])]);
                }
            }
            PixelBuffer::U32(_) => {
                return Err(ImageError::UnsupportedConversion {
                    reason: "cannot convert u32 integer image to sRGB colour".to_string(),
                });
            }
        }
        Ok(out)
    }

    /// Converts a colour image (RGB or RGBA) to linear-light `[r, g, b]` floats.
    pub fn to_linear_rgb_f32(&self) -> Result<Vec<[f32; 3]>, ImageError> {
        if self.color_space().is_data() {
            return Err(ImageError::UnsupportedConversion {
                reason: "cannot convert ColorSpace::Data image to linear RGB colour".to_string(),
            });
        }
        let ch = self.format().channels();
        if ch < 3 {
            return Err(ImageError::UnsupportedConversion {
                reason: format!(
                    "expected 3 or 4 channels for RGB conversion, got {:?}",
                    self.format()
                ),
            });
        }
        let n_pixels = self.size().checked_pixel_count().unwrap();
        let mut out = Vec::with_capacity(n_pixels);

        let map_channel = |v: f32| -> f32 {
            match self.color_space() {
                ColorSpace::LinearSrgb | ColorSpace::LinearRec2020 => v,
                ColorSpace::Srgb => srgb_to_linear(v),
                ColorSpace::Rec709 => rec709_to_linear(v),
                ColorSpace::Data => v,
            }
        };

        match &self.pixels {
            PixelBuffer::U8(buf) => {
                for px in buf.chunks_exact(ch) {
                    out.push([
                        map_channel(px[0] as f32 / 255.0),
                        map_channel(px[1] as f32 / 255.0),
                        map_channel(px[2] as f32 / 255.0),
                    ]);
                }
            }
            PixelBuffer::U16(buf) => {
                for px in buf.chunks_exact(ch) {
                    out.push([
                        map_channel(px[0] as f32 / 65535.0),
                        map_channel(px[1] as f32 / 65535.0),
                        map_channel(px[2] as f32 / 65535.0),
                    ]);
                }
            }
            PixelBuffer::F16(buf) => {
                for px in buf.chunks_exact(ch) {
                    out.push([
                        map_channel(px[0].to_f32()),
                        map_channel(px[1].to_f32()),
                        map_channel(px[2].to_f32()),
                    ]);
                }
            }
            PixelBuffer::F32(buf) => {
                for px in buf.chunks_exact(ch) {
                    out.push([map_channel(px[0]), map_channel(px[1]), map_channel(px[2])]);
                }
            }
            PixelBuffer::U32(_) => {
                return Err(ImageError::UnsupportedConversion {
                    reason: "cannot convert u32 integer image to linear RGB colour".to_string(),
                });
            }
        }
        Ok(out)
    }

    /// Converts a colour image to an 8-bit sRGB `Rgb8` image (clamping `[0.0, 1.0]`).
    pub fn to_srgb_rgb8(&self) -> Result<Image, ImageError> {
        if self.format() == PixelFormat::Rgb8 && self.color_space() == ColorSpace::Srgb {
            return Ok(self.clone());
        }
        let rgb = self.to_srgb_rgb_f32()?;
        let mut out = Vec::with_capacity(rgb.len() * 3);
        for [r, g, b] in rgb {
            out.push((r.clamp(0.0, 1.0) * 255.0).round() as u8);
            out.push((g.clamp(0.0, 1.0) * 255.0).round() as u8);
            out.push((b.clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        Image::from_u8(self.size(), PixelFormat::Rgb8, ColorSpace::Srgb, out)
    }
}
