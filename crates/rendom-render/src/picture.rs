//! From a drawn frame to what a file holds.

use crate::Drawn;
use crate::error::of_image;
use crate::quality::FileFormat;
use rayon::prelude::*;
use rendom_core::Error;
use rendom_image::{ColorSpace, Frame, Image, PixelFormat, f16};

/// The frame with its colour in the numbers of the file: the finished picture with 8 or 16 bits for
/// a PNG, the light before tone curve and grain as half floats for an EXR. The other layers stay as they are.
///
/// Check a frame before this step: whole numbers cannot say that a value was no number.
pub fn for_file(drawn: &Drawn, file: FileFormat) -> Result<Frame, Error> {
    let frame = &drawn.frame;
    let convert = |colour: &Image| match file {
        FileFormat::Png8Fast => drawn.picture.to_srgb_rgb8(),
        FileFormat::Png16Small => {
            let whole = |x: f32| (x.clamp(0.0, 1.0) * 65535.0).round() as u16;
            let values: Vec<u16> = if drawn.picture.color_space() == ColorSpace::Srgb
                && drawn.picture.format() == PixelFormat::Rgb32F
                && let Some(raw) = drawn.picture.pixels().as_f32()
            {
                raw.par_iter().map(|&x| whole(x)).collect()
            } else {
                let values = drawn.picture.to_srgb_rgb_f32()?;
                values.iter().flatten().map(|&x| whole(x)).collect()
            };
            Image::from_u16(colour.size(), PixelFormat::Rgb16, ColorSpace::Srgb, values)
        }
        FileFormat::Exr => {
            let values = colour.to_linear_rgb_f32()?;
            let values = values.iter().flatten().map(|x| f16::from_f32(*x)).collect();
            let space = ColorSpace::LinearSrgb;
            Image::from_f16(colour.size(), PixelFormat::Rgb16F, space, values)
        }
    };
    let mut ready = Frame::new(frame.size(), frame.metadata().clone());
    let colour = frame.color().map(|layer| layer.name().to_owned());
    for layer in frame.layers() {
        let layer = if Some(layer.name()) == colour.as_deref() {
            convert(layer.image()).and_then(rendom_image::Layer::color)
        } else {
            Ok(layer.clone())
        };
        layer
            .and_then(|layer| ready.add_layer(layer))
            .map_err(of_image)?;
    }
    Ok(ready)
}
