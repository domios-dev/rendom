//! Pictures of a mesh, decoded.

use crate::file::{Bytes, Whole};
use crate::refused;
use rendom_core::Error;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

/// Four bytes for each cell, row by row from the top.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Picture {
    pub name: String,
    pub size: [u32; 2],
    pub pixels: Vec<u8>,
}

/// More cells than this no picture may have: 16k by 16k.
const MOST: u64 = 1 << 28;

impl Picture {
    /// Decode a PNG or JPEG byte slice into RGBA8 pixels.
    pub fn decode(name: impl Into<String>, data: &[u8]) -> Result<Self, Error> {
        let name = name.into();
        let wrong = |what: String| {
            refused(
                "mesh.picture",
                format!("picture \"{name}\": {what}"),
                "supply a valid PNG or JPEG picture",
            )
        };
        let (size, pixels) = if data.starts_with(b"\x89PNG") {
            png(data).map_err(|error| wrong(error.to_string()))?
        } else if data.starts_with(&[0xff, 0xd8]) {
            jpeg(data).map_err(wrong)?
        } else {
            return Err(wrong("it is neither PNG nor JPEG".into()));
        };
        Ok(Self { name, size, pixels })
    }
}

pub(crate) fn picture(bytes: &Bytes, whole: &Whole, image: &gltf::image::Image) -> Result<Picture, Error> {
    let number = image.index();
    let (data, name) = match image.source() {
        gltf::image::Source::View { view, .. } => {
            let data = &whole.buffers[view.buffer().index()][view.offset()..view.offset() + view.length()];
            (data.to_vec(), image.name().map_or_else(|| format!("picture_{number}"), str::to_owned))
        }
        gltf::image::Source::Uri { uri, .. } => {
            let own = if uri.starts_with("data:") { image.name().unwrap_or("picture") } else { uri };
            (bytes.named(uri)?, own.to_owned())
        }
    };
    let wrong = |what: String| {
        refused(
            "mesh.picture",
            format!("picture \"{name}\" of \"{}\": {what}", bytes.name),
            "export it with PNG or JPEG pictures",
        )
    };
    let (size, pixels) = if data.starts_with(b"\x89PNG") {
        png(&data).map_err(|error| wrong(error.to_string()))?
    } else if data.starts_with(&[0xff, 0xd8]) {
        jpeg(&data).map_err(wrong)?
    } else {
        return Err(wrong("it is neither PNG nor JPEG".into()));
    };
    Ok(Picture { name, size, pixels })
}

fn png(data: &[u8]) -> Result<([u32; 2], Vec<u8>), png::DecodingError> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(data));
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info()?;
    let size = [reader.info().width, reader.info().height];
    let mut own = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut own)?;
    own.truncate(info.buffer_size());
    let pixels = match info.color_type {
        png::ColorType::Rgba => own,
        png::ColorType::Rgb => own.chunks_exact(3).flat_map(|c| [c[0], c[1], c[2], 255]).collect(),
        png::ColorType::Grayscale => own.iter().flat_map(|g| [*g, *g, *g, 255]).collect(),
        png::ColorType::GrayscaleAlpha => own.chunks_exact(2).flat_map(|c| [c[0], c[0], c[0], c[1]]).collect(),
        png::ColorType::Indexed => unreachable!("the decoder was asked for colours"),
    };
    Ok((size, pixels))
}

fn jpeg(data: &[u8]) -> Result<([u32; 2], Vec<u8>), String> {
    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGBA);
    let mut decoder = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(data), options);
    decoder.decode_headers().map_err(|error| error.to_string())?;
    let info = decoder.info().ok_or("it has no size")?;
    let size = [u32::from(info.width), u32::from(info.height)];
    if u64::from(size[0]) * u64::from(size[1]) > MOST {
        return Err(format!("{size:?} cells are too many"));
    }
    let pixels = decoder.decode().map_err(|error| error.to_string())?;
    if pixels.len() != size[0] as usize * size[1] as usize * 4 {
        return Err("it is cut off".into());
    }
    Ok((size, pixels))
}
