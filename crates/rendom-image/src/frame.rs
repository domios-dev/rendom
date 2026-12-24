use crate::{Extent2D, Image, ImageError, LayerKind};
use serde::{Deserialize, Serialize};

/// Engine clock resolution: 48,000 whole ticks per second.
pub const TICKS_PER_SECOND: i64 = 48_000;

/// Per-frame timing and provenance metadata carried alongside pixel layers.
///
/// Time in RENDOM is counted in whole ticks ([`TICKS_PER_SECOND`] = 48,000 per second),
/// and frame rate is stored as an exact `(numerator, denominator)` fraction (e.g. `(24, 1)`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameMetadata {
    /// Global frame number in the sequence (e.g. `0`, `1`, `2`, ...).
    pub frame_index: u32,
    /// Film time in whole ticks (48,000 ticks per second), when known.
    pub tick: Option<i64>,
    /// Sequence frame rate as `(numerator, denominator)` (e.g. `(24, 1)`), when known.
    pub frame_rate: Option<(u32, u32)>,
    /// Deterministic render seed, when known.
    pub seed: Option<u64>,
    /// Sample count used to produce this frame, when known.
    pub samples: Option<u32>,
    /// Optional shot identifier.
    pub shot: Option<String>,
}

impl FrameMetadata {
    /// Creates metadata for `frame_index` with all optional fields unset.
    pub const fn new(frame_index: u32) -> Self {
        Self {
            frame_index,
            tick: None,
            frame_rate: None,
            seed: None,
            samples: None,
            shot: None,
        }
    }

    /// Creates metadata for `frame_index` at an exact `(num, den)` frame rate,
    /// rounding the tick UP so that every tick belongs to the first frame at or after it:
    /// `tick = ceil(frame_index * TICKS_PER_SECOND * den / num)` (or `None` if `num == 0 || den == 0`).
    pub const fn at_frame_rate(frame_index: u32, num: u32, den: u32) -> Self {
        let tick = if num > 0 && den > 0 {
            let numerator = frame_index as i128 * TICKS_PER_SECOND as i128 * den as i128;
            let n = num as i128;
            Some(((numerator + n - 1) / n) as i64)
        } else {
            None
        };
        let frame_rate = if num > 0 && den > 0 {
            Some((num, den))
        } else {
            None
        };
        Self {
            frame_index,
            tick,
            frame_rate,
            seed: None,
            samples: None,
            shot: None,
        }
    }

    /// Returns the tick timestamp converted to floating-point seconds, if `tick` is set.
    pub fn tick_seconds(&self) -> Option<f64> {
        self.tick.map(|t| t as f64 / TICKS_PER_SECOND as f64)
    }

    /// Returns the duration of one frame in whole ticks (rounded up) for `frame_rate`, if valid.
    pub const fn ticks_per_frame(&self) -> Option<i64> {
        match self.frame_rate {
            Some((num, den)) if num > 0 && den > 0 => {
                let numerator = TICKS_PER_SECOND as i128 * den as i128;
                let n = num as i128;
                Some(((numerator + n - 1) / n) as i64)
            }
            _ => None,
        }
    }
}

/// A single named semantic layer (colour, depth, normals, motion, mask, or ids).
#[derive(Debug, Clone, PartialEq)]
pub struct Layer {
    name: String,
    kind: LayerKind,
    image: Image,
}

impl Layer {
    /// Constructs a validated layer, checking name, format, and colour space against `kind`.
    pub fn new(
        name: impl Into<String>,
        kind: LayerKind,
        image: Image,
    ) -> Result<Self, ImageError> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(ImageError::EmptyLayerName);
        }
        kind.validate(image.format(), image.color_space())?;
        Ok(Self { name, kind, image })
    }

    /// Convenience constructor for the primary `"color"` layer.
    pub fn color(image: Image) -> Result<Self, ImageError> {
        Self::new(LayerKind::Color.default_name(), LayerKind::Color, image)
    }

    /// Convenience constructor for the `"depth"` layer.
    pub fn depth(image: Image) -> Result<Self, ImageError> {
        Self::new(LayerKind::Depth.default_name(), LayerKind::Depth, image)
    }

    /// Convenience constructor for the `"normals"` layer.
    pub fn normals(image: Image) -> Result<Self, ImageError> {
        Self::new(LayerKind::Normals.default_name(), LayerKind::Normals, image)
    }

    /// Convenience constructor for the `"motion"` layer.
    pub fn motion(image: Image) -> Result<Self, ImageError> {
        Self::new(LayerKind::Motion.default_name(), LayerKind::Motion, image)
    }

    /// Convenience constructor for a mask layer (default name `"mask"` or custom e.g. `"mask.glass"`).
    pub fn mask(name: impl Into<String>, image: Image) -> Result<Self, ImageError> {
        Self::new(name, LayerKind::Mask, image)
    }

    /// Convenience constructor for an IDs layer (default name `"ids"` or custom e.g. `"ids.piece"`).
    pub fn ids(name: impl Into<String>, image: Image) -> Result<Self, ImageError> {
        Self::new(name, LayerKind::Ids, image)
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub const fn kind(&self) -> LayerKind {
        self.kind
    }

    pub const fn image(&self) -> &Image {
        &self.image
    }

    pub fn image_mut(&mut self) -> &mut Image {
        &mut self.image
    }

    pub fn into_image(self) -> Image {
        self.image
    }
}

/// A rendered frame carrying one or more co-registered layers of identical dimensions.
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    size: Extent2D,
    metadata: FrameMetadata,
    layers: Vec<Layer>,
}

impl Frame {
    /// Creates an empty frame of the given size and metadata.
    pub fn new(size: Extent2D, metadata: FrameMetadata) -> Self {
        Self {
            size,
            metadata,
            layers: Vec::new(),
        }
    }

    /// Creates a frame initialized with a primary colour layer.
    pub fn from_color(metadata: FrameMetadata, color: Image) -> Result<Self, ImageError> {
        let size = color.size();
        let mut frame = Self::new(size, metadata);
        frame.add_layer(Layer::color(color)?)?;
        Ok(frame)
    }

    /// Adds a layer, enforcing matching dimensions and unique layer names.
    pub fn add_layer(&mut self, layer: Layer) -> Result<(), ImageError> {
        if layer.image().size() != self.size {
            return Err(ImageError::LayerSizeMismatch {
                name: layer.name().to_string(),
                expected: self.size,
                actual: layer.image().size(),
            });
        }
        if self.layers.iter().any(|l| l.name() == layer.name()) {
            return Err(ImageError::DuplicateLayerName {
                name: layer.name().to_string(),
            });
        }
        self.layers.push(layer);
        Ok(())
    }

    /// Builder-style variant of [`Frame::add_layer`].
    pub fn with_layer(mut self, layer: Layer) -> Result<Self, ImageError> {
        self.add_layer(layer)?;
        Ok(self)
    }

    pub const fn size(&self) -> Extent2D {
        self.size
    }

    pub const fn metadata(&self) -> &FrameMetadata {
        &self.metadata
    }

    pub fn metadata_mut(&mut self) -> &mut FrameMetadata {
        &mut self.metadata
    }

    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }

    /// Looks up a layer by exact name.
    pub fn layer(&self, name: &str) -> Option<&Layer> {
        self.layers.iter().find(|l| l.name() == name)
    }

    /// Returns the primary colour layer (`"color"` if present, otherwise the first `LayerKind::Color`).
    pub fn color(&self) -> Option<&Layer> {
        self.layer(LayerKind::Color.default_name())
            .or_else(|| self.layers.iter().find(|l| l.kind() == LayerKind::Color))
    }

    /// Iterates over all layers matching `kind`.
    pub fn layers_of_kind(&self, kind: LayerKind) -> impl Iterator<Item = &Layer> {
        self.layers.iter().filter(move |l| l.kind() == kind)
    }

    /// Total pixel memory footprint across all layers in bytes.
    pub fn byte_len(&self) -> usize {
        self.layers.iter().map(|l| l.image().byte_len()).sum()
    }
}
