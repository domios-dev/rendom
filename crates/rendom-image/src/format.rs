use crate::ImageError;
use serde::{Deserialize, Serialize};
use std::fmt;

/// Non-zero 2D image dimensions in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Extent2D {
    pub width: u32,
    pub height: u32,
}

impl Extent2D {
    /// Creates a validated non-zero extent.
    pub fn new(width: u32, height: u32) -> Result<Self, ImageError> {
        if width == 0 || height == 0 {
            return Err(ImageError::ZeroDimension { width, height });
        }
        Ok(Self { width, height })
    }

    /// Total pixel count, checked against `usize` overflow.
    pub fn checked_pixel_count(self) -> Option<usize> {
        usize::try_from(self.width)
            .ok()?
            .checked_mul(usize::try_from(self.height).ok()?)
    }

    /// Total pixel count as `u64`.
    pub const fn pixel_count_u64(self) -> u64 {
        self.width as u64 * self.height as u64
    }

    /// Width divided by height.
    pub fn aspect_ratio(self) -> f64 {
        self.width as f64 / self.height as f64
    }
}

impl fmt::Display for Extent2D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}x{}", self.width, self.height)
    }
}

/// Scalar numeric representation of a single channel sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SampleType {
    /// 8-bit unsigned normalized integer (`0..=255`).
    U8,
    /// 16-bit unsigned normalized integer (`0..=65535`).
    U16,
    /// 32-bit unsigned integer (used for object/material IDs).
    U32,
    /// IEEE 754 binary16 half-precision floating point.
    F16,
    /// IEEE 754 binary32 single-precision floating point.
    F32,
}

impl SampleType {
    /// Size of one sample in bytes.
    pub const fn bytes_per_sample(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::U16 | Self::F16 => 2,
            Self::U32 | Self::F32 => 4,
        }
    }

    /// Returns `true` for `F16` and `F32`.
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F16 | Self::F32)
    }

    /// Returns `true` for `U8`, `U16`, and `U32`.
    pub const fn is_integer(self) -> bool {
        !self.is_float()
    }
}

/// Number of channels and scalar sample type for every pixel in an image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PixelFormat {
    R8,
    Rg8,
    Rgb8,
    Rgba8,
    R16,
    Rgb16,
    Rgba16,
    R32U,
    Rg32U,
    R16F,
    Rg16F,
    Rgb16F,
    Rgba16F,
    R32F,
    Rg32F,
    Rgb32F,
    Rgba32F,
}

impl PixelFormat {
    /// Number of interleaved channels per pixel (1, 2, 3, or 4).
    pub const fn channels(self) -> usize {
        match self {
            Self::R8 | Self::R16 | Self::R32U | Self::R16F | Self::R32F => 1,
            Self::Rg8 | Self::Rg32U | Self::Rg16F | Self::Rg32F => 2,
            Self::Rgb8 | Self::Rgb16 | Self::Rgb16F | Self::Rgb32F => 3,
            Self::Rgba8 | Self::Rgba16 | Self::Rgba16F | Self::Rgba32F => 4,
        }
    }

    /// Underlying scalar type of each channel.
    pub const fn sample_type(self) -> SampleType {
        match self {
            Self::R8 | Self::Rg8 | Self::Rgb8 | Self::Rgba8 => SampleType::U8,
            Self::R16 | Self::Rgb16 | Self::Rgba16 => SampleType::U16,
            Self::R32U | Self::Rg32U => SampleType::U32,
            Self::R16F | Self::Rg16F | Self::Rgb16F | Self::Rgba16F => SampleType::F16,
            Self::R32F | Self::Rg32F | Self::Rgb32F | Self::Rgba32F => SampleType::F32,
        }
    }

    /// Size of one sample in bytes.
    pub const fn bytes_per_sample(self) -> usize {
        self.sample_type().bytes_per_sample()
    }

    /// Size of one pixel in bytes.
    pub const fn bytes_per_pixel(self) -> usize {
        self.channels() * self.bytes_per_sample()
    }

    /// Returns `true` if channels store floating-point values.
    pub const fn is_float(self) -> bool {
        self.sample_type().is_float()
    }

    /// Canonical channel suffixes for this format when used as a given layer kind.
    pub const fn channel_names(self, kind: LayerKind) -> &'static [&'static str] {
        match (kind, self.channels()) {
            (LayerKind::Color, 3) => &["R", "G", "B"],
            (LayerKind::Color, 4) => &["R", "G", "B", "A"],
            (LayerKind::Depth, 1) => &["Z"],
            (LayerKind::Normals, 3) => &["X", "Y", "Z"],
            (LayerKind::Motion, 2) => &["X", "Y"],
            (LayerKind::Motion, 3) => &["X", "Y", "Z"],
            (LayerKind::Mask, 1) => &["A"],
            (LayerKind::Ids, 1) => &["ID"],
            (LayerKind::Ids, 2) => &["ID", "SUB_ID"],
            (_, 1) => &["R"],
            (_, 2) => &["R", "G"],
            (_, 3) => &["R", "G", "B"],
            (_, _) => &["R", "G", "B", "A"],
        }
    }
}

/// Colour space and transfer function of an image.
///
/// Every image states its colour space explicitly; non-colour data layers
/// (depth, normals, motion, masks, ids) always use [`ColorSpace::Data`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorSpace {
    /// Scene-referred linear light with Rec.709 / sRGB primaries (standard for HDR EXR).
    LinearSrgb,
    /// Display-referred sRGB transfer with Rec.709 / sRGB primaries (standard for PNG).
    Srgb,
    /// Display-referred BT.709 transfer and primaries (standard for SDR video).
    Rec709,
    /// Scene-referred linear light with Rec.2020 wide-gamut primaries.
    LinearRec2020,
    /// Non-colour data: depth, normals, motion vectors, masks, or integer IDs.
    Data,
}

impl ColorSpace {
    /// Returns `true` if this represents colour values rather than auxiliary data.
    pub const fn is_color(self) -> bool {
        !matches!(self, Self::Data)
    }

    /// Returns `true` if this is a linear-light colour space.
    pub const fn is_linear(self) -> bool {
        matches!(self, Self::LinearSrgb | Self::LinearRec2020)
    }

    /// Returns `true` if this represents non-colour data.
    pub const fn is_data(self) -> bool {
        matches!(self, Self::Data)
    }
}

/// Semantic role of a layer in a rendered frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerKind {
    /// Beauty / final colour image (RGB or RGBA).
    Color,
    /// Camera-space or linear depth distance (1-channel float).
    Depth,
    /// Surface normal vectors (3-channel float).
    Normals,
    /// Motion / velocity vectors (2-channel or 3-channel float).
    Motion,
    /// Coverage / matte / alpha mask (1-channel float or normalized int).
    Mask,
    /// Object / piece / material integer identifiers (1-channel or 2-channel `u32`).
    Ids,
}

impl LayerKind {
    /// Canonical default layer name for this kind.
    pub const fn default_name(self) -> &'static str {
        match self {
            Self::Color => "color",
            Self::Depth => "depth",
            Self::Normals => "normals",
            Self::Motion => "motion",
            Self::Mask => "mask",
            Self::Ids => "ids",
        }
    }

    /// Validates that a pixel format and colour space are appropriate for this layer kind.
    pub fn validate(self, format: PixelFormat, color_space: ColorSpace) -> Result<(), ImageError> {
        let format_ok = match self {
            Self::Color => matches!(
                format,
                PixelFormat::Rgb8
                    | PixelFormat::Rgba8
                    | PixelFormat::Rgb16
                    | PixelFormat::Rgba16
                    | PixelFormat::Rgb16F
                    | PixelFormat::Rgba16F
                    | PixelFormat::Rgb32F
                    | PixelFormat::Rgba32F
            ),
            Self::Depth => matches!(format, PixelFormat::R16F | PixelFormat::R32F),
            Self::Normals => matches!(format, PixelFormat::Rgb16F | PixelFormat::Rgb32F),
            Self::Motion => matches!(
                format,
                PixelFormat::Rg16F | PixelFormat::Rg32F | PixelFormat::Rgb16F | PixelFormat::Rgb32F
            ),
            Self::Mask => matches!(
                format,
                PixelFormat::R8 | PixelFormat::R16 | PixelFormat::R16F | PixelFormat::R32F
            ),
            Self::Ids => matches!(format, PixelFormat::R32U | PixelFormat::Rg32U),
        };
        if !format_ok {
            return Err(ImageError::IncompatibleLayerFormat { kind: self, format });
        }

        let space_ok = match self {
            Self::Color => color_space.is_color(),
            Self::Depth | Self::Normals | Self::Motion | Self::Mask | Self::Ids => {
                color_space.is_data()
            }
        };
        if !space_ok {
            return Err(ImageError::InvalidColorSpaceForLayer {
                kind: self,
                color_space,
            });
        }
        Ok(())
    }
}

/// Complete, self-describing metadata for a 2D image buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ImageDescriptor {
    pub size: Extent2D,
    pub format: PixelFormat,
    pub color_space: ColorSpace,
}

impl ImageDescriptor {
    /// Creates a validated descriptor, checking non-zero dimensions and memory size overflow.
    pub fn new(
        width: u32,
        height: u32,
        format: PixelFormat,
        color_space: ColorSpace,
    ) -> Result<Self, ImageError> {
        let size = Extent2D::new(width, height)?;
        let desc = Self {
            size,
            format,
            color_space,
        };
        let _ = desc.checked_byte_len()?;
        Ok(desc)
    }

    /// Creates a validated descriptor from an existing [`Extent2D`].
    pub fn from_extent(
        size: Extent2D,
        format: PixelFormat,
        color_space: ColorSpace,
    ) -> Result<Self, ImageError> {
        Self::new(size.width, size.height, format, color_space)
    }

    /// Total number of scalar channel samples (`width * height * channels`), checked.
    pub fn checked_sample_count(self) -> Result<usize, ImageError> {
        self.size
            .checked_pixel_count()
            .and_then(|px| px.checked_mul(self.format.channels()))
            .ok_or(ImageError::SizeOverflow {
                width: self.size.width,
                height: self.size.height,
                format: self.format,
            })
    }

    /// Total tightly-packed buffer size in bytes, checked.
    pub fn checked_byte_len(self) -> Result<usize, ImageError> {
        self.checked_sample_count()?
            .checked_mul(self.format.bytes_per_sample())
            .ok_or(ImageError::SizeOverflow {
                width: self.size.width,
                height: self.size.height,
                format: self.format,
            })
    }

    /// Total number of scalar channel samples.
    pub fn sample_count(self) -> usize {
        self.checked_sample_count()
            .expect("validated ImageDescriptor cannot overflow sample_count")
    }

    /// Total tightly-packed buffer size in bytes.
    pub fn byte_len(self) -> usize {
        self.checked_byte_len()
            .expect("validated ImageDescriptor cannot overflow byte_len")
    }

    /// Tightly-packed row stride in bytes.
    pub fn row_stride_bytes(self) -> usize {
        self.size.width as usize * self.format.bytes_per_pixel()
    }
}

/// Converts a single sRGB channel in `[0.0, 1.0]` to linear light (IEC 61966-2-1).
#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    if !c.is_finite() {
        return c;
    }
    let sign = c.signum();
    let a = c.abs();
    let lin = if a <= 0.04045 {
        a / 12.92
    } else {
        ((a + 0.055) / 1.055).powf(2.4)
    };
    sign * lin
}

/// Converts a single linear-light channel to sRGB (IEC 61966-2-1).
#[inline]
pub fn linear_to_srgb(c: f32) -> f32 {
    if !c.is_finite() {
        return c;
    }
    let sign = c.signum();
    let a = c.abs();
    let s = if a <= 0.0031308 {
        a * 12.92
    } else {
        1.055 * a.powf(1.0 / 2.4) - 0.055
    };
    sign * s
}

/// Converts a single Rec.709-encoded channel in `[0.0, 1.0]` to linear light (ITU-R BT.709).
#[inline]
pub fn rec709_to_linear(c: f32) -> f32 {
    if !c.is_finite() {
        return c;
    }
    let sign = c.signum();
    let a = c.abs();
    let lin = if a < 0.081 {
        a / 4.5
    } else {
        ((a + 0.099) / 1.099).powf(1.0 / 0.45)
    };
    sign * lin
}

/// Converts a single linear-light channel to Rec.709 OETF (ITU-R BT.709).
#[inline]
pub fn linear_to_rec709(c: f32) -> f32 {
    if !c.is_finite() {
        return c;
    }
    let sign = c.signum();
    let a = c.abs();
    let enc = if a < 0.018 {
        4.5 * a
    } else {
        1.099 * a.powf(0.45) - 0.099
    };
    sign * enc
}
