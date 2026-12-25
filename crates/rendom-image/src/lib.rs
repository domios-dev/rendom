//! Plain image and layer types shared by output, checks, and future render passes.
//!
//! Every [`Image`] explicitly declares its [`Extent2D`] size, [`PixelFormat`] number format,
//! and [`ColorSpace`]. Multi-layer [`Frame`] values hold co-registered [`Layer`] buffers
//! (colour, depth, normals, motion, masks, and integer IDs) with no GPU, scene, or I/O dependencies.

mod error;
mod format;
mod frame;
mod image;

pub use error::ImageError;
pub use format::{
    ColorSpace, Extent2D, ImageDescriptor, LayerKind, PixelFormat, SampleType, linear_to_rec709,
    linear_to_srgb, rec709_to_linear, srgb_to_linear,
};
pub use frame::{Frame, FrameMetadata, Layer, TICKS_PER_SECOND};
pub use half::f16;
pub use image::{Image, PixelBuffer};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_dimensions_and_buffer_lengths() {
        assert!(matches!(
            Extent2D::new(0, 10),
            Err(ImageError::ZeroDimension {
                width: 0,
                height: 10
            })
        ));

        let size = Extent2D::new(4, 3).unwrap();
        let err =
            Image::from_u8(size, PixelFormat::Rgb8, ColorSpace::Srgb, vec![0; 10]).unwrap_err();
        assert_eq!(err.code(), "image.buffer_length_mismatch");

        let img = Image::from_u8(
            size,
            PixelFormat::Rgb8,
            ColorSpace::Srgb,
            vec![128; 4 * 3 * 3],
        )
        .unwrap();
        assert_eq!(img.width(), 4);
        assert_eq!(img.height(), 3);
        assert_eq!(img.byte_len(), 36);
    }

    #[test]
    fn enforces_layer_format_and_color_space_rules() {
        let size = Extent2D::new(2, 2).unwrap();

        let bad_depth = Image::from_f32(
            size,
            PixelFormat::R32F,
            ColorSpace::LinearSrgb,
            vec![1.0; 4],
        )
        .unwrap();
        assert!(matches!(
            Layer::depth(bad_depth),
            Err(ImageError::InvalidColorSpaceForLayer { .. })
        ));

        let bad_color =
            Image::from_u8(size, PixelFormat::Rgb8, ColorSpace::Data, vec![0; 12]).unwrap();
        assert!(matches!(
            Layer::color(bad_color),
            Err(ImageError::InvalidColorSpaceForLayer { .. })
        ));

        let bad_ids =
            Image::from_f32(size, PixelFormat::R32F, ColorSpace::Data, vec![0.0; 4]).unwrap();
        assert!(matches!(
            Layer::ids("ids", bad_ids),
            Err(ImageError::IncompatibleLayerFormat { .. })
        ));
    }

    #[test]
    fn frame_holds_all_six_layer_kinds_with_matching_size() {
        let size = Extent2D::new(4, 2).unwrap();
        let px = 8usize;

        let color = Image::from_f16(
            size,
            PixelFormat::Rgba16F,
            ColorSpace::LinearSrgb,
            vec![f16::from_f32(0.5); px * 4],
        )
        .unwrap();
        let depth =
            Image::from_f32(size, PixelFormat::R32F, ColorSpace::Data, vec![10.0; px]).unwrap();
        let normals = Image::from_f32(
            size,
            PixelFormat::Rgb32F,
            ColorSpace::Data,
            vec![0.0; px * 3],
        )
        .unwrap();
        let motion = Image::from_f32(
            size,
            PixelFormat::Rg32F,
            ColorSpace::Data,
            vec![0.25; px * 2],
        )
        .unwrap();
        let mask =
            Image::from_f32(size, PixelFormat::R32F, ColorSpace::Data, vec![1.0; px]).unwrap();
        let ids = Image::from_u32(size, PixelFormat::R32U, ColorSpace::Data, vec![42; px]).unwrap();

        let frame = Frame::from_color(FrameMetadata::at_frame_rate(7, 24, 1), color)
            .unwrap()
            .with_layer(Layer::depth(depth).unwrap())
            .unwrap()
            .with_layer(Layer::normals(normals).unwrap())
            .unwrap()
            .with_layer(Layer::motion(motion).unwrap())
            .unwrap()
            .with_layer(Layer::mask("mask.glass", mask).unwrap())
            .unwrap()
            .with_layer(Layer::ids("ids.piece", ids).unwrap())
            .unwrap();

        assert_eq!(frame.metadata().tick, Some(14_000));
        assert_eq!(frame.metadata().frame_rate, Some((24, 1)));
        assert_eq!(frame.metadata().ticks_per_frame(), Some(2_000));

        assert_eq!(frame.layers().len(), 6);
        assert!(frame.color().is_some());
        assert_eq!(frame.layers_of_kind(LayerKind::Mask).count(), 1);
        assert_eq!(frame.layer("ids.piece").unwrap().kind(), LayerKind::Ids);

        // Reject mismatched layer size
        let small = Image::from_f32(
            Extent2D::new(2, 2).unwrap(),
            PixelFormat::R32F,
            ColorSpace::Data,
            vec![0.0; 4],
        )
        .unwrap();
        assert!(matches!(
            frame
                .clone()
                .with_layer(Layer::mask("mask.small", small).unwrap()),
            Err(ImageError::LayerSizeMismatch { .. })
        ));

        // Reject duplicate layer name
        let dup =
            Image::from_f32(size, PixelFormat::R32F, ColorSpace::Data, vec![0.5; px]).unwrap();
        assert!(matches!(
            frame.with_layer(Layer::mask("mask.glass", dup).unwrap()),
            Err(ImageError::DuplicateLayerName { .. })
        ));
    }

    #[test]
    fn le_bytes_round_trip_and_srgb_transfer_round_trip() {
        let desc = ImageDescriptor::new(2, 2, PixelFormat::Rgb32F, ColorSpace::LinearSrgb).unwrap();
        let data: Vec<f32> = (0..12).map(|i| i as f32 * 0.1).collect();
        let img = Image::from_f32(desc.size, desc.format, desc.color_space, data).unwrap();
        let bytes = img.pixels().to_le_bytes();
        let decoded = Image::from_le_bytes(desc, &bytes).unwrap();
        assert_eq!(img, decoded);

        for i in 0..=100 {
            let v = i as f32 / 100.0;
            let round = srgb_to_linear(linear_to_srgb(v));
            assert!(
                (round - v).abs() < 1e-5,
                "srgb round trip failed at {v}: {round}"
            );
            let r709 = rec709_to_linear(linear_to_rec709(v));
            assert!(
                (r709 - v).abs() < 1e-4,
                "rec709 round trip failed at {v}: {r709}"
            );
        }
    }

    #[test]
    fn frame_metadata_at_frame_rate_rounds_tick_up() {
        // Exact integer divisors: 24, 25, 30, 60 fps
        assert_eq!(FrameMetadata::at_frame_rate(0, 24, 1).tick, Some(0));
        assert_eq!(FrameMetadata::at_frame_rate(1, 24, 1).tick, Some(2_000));
        assert_eq!(FrameMetadata::at_frame_rate(1, 25, 1).tick, Some(1_920));
        assert_eq!(FrameMetadata::at_frame_rate(1, 30, 1).tick, Some(1_600));
        assert_eq!(FrameMetadata::at_frame_rate(1, 60, 1).tick, Some(800));

        // Fractional broadcast rates round up (ceil)
        assert_eq!(
            FrameMetadata::at_frame_rate(1, 24_000, 1_001).tick,
            Some(2_002)
        );
        assert_eq!(
            FrameMetadata::at_frame_rate(1, 30_000, 1_001).tick,
            Some(1_602)
        );
        assert_eq!(FrameMetadata::at_frame_rate(0, 30_000, 1_001).tick, Some(0));
    }
}
