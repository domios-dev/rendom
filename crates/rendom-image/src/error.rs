use crate::{ColorSpace, Extent2D, LayerKind, PixelFormat, SampleType};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Error returned when constructing or converting images, layers, or frames.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum ImageError {
    /// Image width or height was zero.
    #[error("image dimensions must be non-zero, got {width}x{height}")]
    ZeroDimension { width: u32, height: u32 },

    /// Pixel count or byte count overflowed `usize`.
    #[error("image dimensions {width}x{height} with format {format:?} overflow addressable memory")]
    SizeOverflow {
        width: u32,
        height: u32,
        format: PixelFormat,
    },

    /// Buffer sample type did not match the descriptor's pixel format.
    #[error(
        "pixel buffer sample type {actual:?} does not match format {format:?} (expected {expected:?})"
    )]
    SampleTypeMismatch {
        format: PixelFormat,
        expected: SampleType,
        actual: SampleType,
    },

    /// Buffer length did not match `width * height * channels`.
    #[error("pixel buffer has {actual} samples, expected {expected} for {size} {format:?}")]
    BufferLengthMismatch {
        size: Extent2D,
        format: PixelFormat,
        expected: usize,
        actual: usize,
    },

    /// Raw byte length did not match the descriptor's byte size.
    #[error("raw byte buffer has {actual} bytes, expected {expected} for {size} {format:?}")]
    InvalidByteLength {
        size: Extent2D,
        format: PixelFormat,
        expected: usize,
        actual: usize,
    },

    /// Layer pixel format is not valid for the declared [`LayerKind`].
    #[error("pixel format {format:?} is not valid for layer kind {kind:?}")]
    IncompatibleLayerFormat {
        kind: LayerKind,
        format: PixelFormat,
    },

    /// Layer colour space is not valid for the declared [`LayerKind`].
    #[error("colour space {color_space:?} is not valid for layer kind {kind:?}")]
    InvalidColorSpaceForLayer {
        kind: LayerKind,
        color_space: ColorSpace,
    },

    /// Layer dimensions did not match the owning frame's dimensions.
    #[error("layer '{name}' has size {actual}, expected frame size {expected}")]
    LayerSizeMismatch {
        name: String,
        expected: Extent2D,
        actual: Extent2D,
    },

    /// Two layers in the same frame shared the same name.
    #[error("frame already contains a layer named '{name}'")]
    DuplicateLayerName { name: String },

    /// Layer name was empty or whitespace-only.
    #[error("layer name must not be empty")]
    EmptyLayerName,

    /// Requested pixel conversion is not supported for the source format or colour space.
    #[error("unsupported image conversion: {reason}")]
    UnsupportedConversion { reason: String },
}

impl ImageError {
    /// Stable machine-readable error code (lower case with a dot).
    pub fn code(&self) -> &'static str {
        match self {
            Self::ZeroDimension { .. } => "image.zero_dimension",
            Self::SizeOverflow { .. } => "image.size_overflow",
            Self::SampleTypeMismatch { .. } => "image.sample_type_mismatch",
            Self::BufferLengthMismatch { .. } => "image.buffer_length_mismatch",
            Self::InvalidByteLength { .. } => "image.invalid_byte_length",
            Self::IncompatibleLayerFormat { .. } => "image.incompatible_layer_format",
            Self::InvalidColorSpaceForLayer { .. } => "image.invalid_color_space_for_layer",
            Self::LayerSizeMismatch { .. } => "image.layer_size_mismatch",
            Self::DuplicateLayerName { .. } => "image.duplicate_layer_name",
            Self::EmptyLayerName => "image.empty_layer_name",
            Self::UnsupportedConversion { .. } => "image.unsupported_conversion",
        }
    }

    /// Actionable next step for fixing the error.
    pub fn next_step(&self) -> &'static str {
        match self {
            Self::ZeroDimension { .. } => "Provide non-zero width and height values.",
            Self::SizeOverflow { .. } => {
                "Reduce image dimensions so total buffer size fits in memory."
            }
            Self::SampleTypeMismatch { .. } => {
                "Supply a PixelBuffer matching the descriptor's PixelFormat::sample_type()."
            }
            Self::BufferLengthMismatch { .. } => {
                "Ensure buffer length equals width * height * format.channels()."
            }
            Self::InvalidByteLength { .. } => {
                "Ensure byte slice length equals descriptor.byte_len()."
            }
            Self::IncompatibleLayerFormat { .. } => {
                "Choose a PixelFormat allowed by LayerKind (e.g. R32F for depth, Rgb32F for normals, R32U for ids)."
            }
            Self::InvalidColorSpaceForLayer { .. } => {
                "Use a colour space (e.g. LinearSrgb or Srgb) for Color layers and ColorSpace::Data for non-colour layers."
            }
            Self::LayerSizeMismatch { .. } => {
                "Resize or render all layers of a Frame to the same Extent2D."
            }
            Self::DuplicateLayerName { .. } => {
                "Assign a unique name to each layer in a Frame (e.g. 'mask.glass', 'mask.stone')."
            }
            Self::EmptyLayerName => "Provide a non-empty layer name.",
            Self::UnsupportedConversion { .. } => {
                "Convert from a colour image (RGB/RGBA) or extract raw channels directly."
            }
        }
    }
}
