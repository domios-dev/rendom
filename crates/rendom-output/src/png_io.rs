use crate::{OutputError, OutputErrorCode, write_atomically};
use rendom_image::{ColorSpace, Extent2D, Image, PixelBuffer, PixelFormat};
use std::io::{BufWriter, Read, Write};
use std::path::Path;

/// PNG zlib compression preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PngCompression {
    /// Fastest encoding with slightly larger files (recommended for sequences).
    Fast,
    /// Balanced speed and file size.
    Default,
    /// Smallest files, slowest encoding.
    Best,
}

impl Default for PngCompression {
    fn default() -> Self {
        Self::Fast
    }
}

/// Options controlling PNG output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PngWriteOptions {
    pub compression: PngCompression,
    /// If `true`, calls `sync_all()` on the temporary file before atomic rename.
    pub sync_to_disk: bool,
}

impl Default for PngWriteOptions {
    fn default() -> Self {
        Self {
            compression: PngCompression::Fast,
            sync_to_disk: true,
        }
    }
}

/// Encodes an 8-bit or 16-bit [`Image`] into PNG bytes written to `writer`.
pub fn encode_png_to_writer<W: Write>(
    writer: W,
    image: &Image,
    options: PngWriteOptions,
    path_for_error: Option<&Path>,
) -> Result<(), OutputError> {
    let (color_type, bit_depth) = match image.format() {
        PixelFormat::R8 => (png::ColorType::Grayscale, png::BitDepth::Eight),
        PixelFormat::Rg8 => (png::ColorType::GrayscaleAlpha, png::BitDepth::Eight),
        PixelFormat::Rgb8 => (png::ColorType::Rgb, png::BitDepth::Eight),
        PixelFormat::Rgba8 => (png::ColorType::Rgba, png::BitDepth::Eight),
        PixelFormat::R16 => (png::ColorType::Grayscale, png::BitDepth::Sixteen),
        PixelFormat::Rgb16 => (png::ColorType::Rgb, png::BitDepth::Sixteen),
        PixelFormat::Rgba16 => (png::ColorType::Rgba, png::BitDepth::Sixteen),
        other => {
            return Err(OutputError::new(
                OutputErrorCode::OutputUnsupportedFormat,
                format!("PNG output does not support pixel format {other:?}"),
                "Convert floating-point images to Rgb8/Rgb16 (e.g. Image::to_srgb_rgb8) or write them as EXR.",
                path_for_error.map(Path::to_path_buf),
            ));
        }
    };

    let mut encoder = png::Encoder::new(writer, image.width(), image.height());
    encoder.set_color(color_type);
    encoder.set_depth(bit_depth);
    encoder.set_compression(match options.compression {
        PngCompression::Fast => png::Compression::Fast,
        PngCompression::Default => png::Compression::Default,
        PngCompression::Best => png::Compression::Best,
    });
    if options.compression == PngCompression::Fast {
        // 16-bit fast PNGs skip scanline filtering/unfiltering (low bytes are nearly incompressible,
        // so NoFilter saves ~40% encode+decode CPU time while keeping 100% lossless bit-identical pixels).
        // 8-bit PNGs keep Sub filter for compact guide/draft sizes.
        encoder.set_filter(match bit_depth {
            png::BitDepth::Sixteen => png::FilterType::NoFilter,
            _ => png::FilterType::Sub,
        });
    }
    if matches!(image.color_space(), ColorSpace::Srgb | ColorSpace::Rec709) {
        encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    }

    let mut png_writer = encoder.write_header().map_err(|e| map_png_encode_error(e, path_for_error))?;

    match image.pixels() {
        PixelBuffer::U8(data) => {
            png_writer
                .write_image_data(data)
                .map_err(|e| map_png_encode_error(e, path_for_error))?;
        }
        PixelBuffer::U16(data) => {
            let mut be_bytes = vec![0u8; data.len() * 2];
            if data.len() >= 250_000 {
                let threads = std::thread::available_parallelism()
                    .map_or(1, |n| n.get())
                    .clamp(1, 8);
                let chunk_samples = data.len().div_ceil(threads);
                std::thread::scope(|scope| {
                    for (src, dst) in data.chunks(chunk_samples).zip(be_bytes.chunks_mut(chunk_samples * 2)) {
                        scope.spawn(move || {
                            for (&sample, pair) in src.iter().zip(dst.chunks_exact_mut(2)) {
                                let b = sample.to_be_bytes();
                                pair[0] = b[0];
                                pair[1] = b[1];
                            }
                        });
                    }
                });
            } else {
                for (&sample, pair) in data.iter().zip(be_bytes.chunks_exact_mut(2)) {
                    let b = sample.to_be_bytes();
                    pair[0] = b[0];
                    pair[1] = b[1];
                }
            }
            png_writer
                .write_image_data(&be_bytes)
                .map_err(|e| map_png_encode_error(e, path_for_error))?;
        }
        _ => {
            return Err(OutputError::new(
                OutputErrorCode::OutputUnsupportedFormat,
                format!("PNG output requires U8 or U16 pixels, got {:?}", image.format()),
                "Use an 8-bit or 16-bit integer image for PNG, or write EXR for float/u32 data.",
                path_for_error.map(Path::to_path_buf),
            ));
        }
    }

    png_writer
        .finish()
        .map_err(|e| map_png_encode_error(e, path_for_error))?;
    Ok(())
}

/// Atomically writes an 8-bit or 16-bit [`Image`] as a PNG file.
pub fn write_png(
    path: &Path,
    image: &Image,
    options: PngWriteOptions,
) -> Result<(), OutputError> {
    write_atomically(path, options.sync_to_disk, |file| {
        let mut buf = BufWriter::with_capacity(256 * 1024, file);
        encode_png_to_writer(&mut buf, image, options, Some(path))?;
        buf.flush()
            .map_err(|e| OutputError::from_io(e, path, "flush PNG buffer"))?;
        Ok(())
    })
}

/// Reads an 8-bit or 16-bit PNG file from disk into an [`Image`] with exact pixel values.
pub fn read_png(path: &Path) -> Result<Image, OutputError> {
    let bytes = std::fs::read(path).map_err(|e| OutputError::from_io(e, path, "read PNG file"))?;
    read_png_from_reader(std::io::Cursor::new(bytes), Some(path))
}

/// Reads a PNG from any `Read` stream into an [`Image`].
pub fn read_png_from_reader<R: Read>(
    reader: R,
    path_for_error: Option<&Path>,
) -> Result<Image, OutputError> {
    let mut decoder = png::Decoder::new(reader);
    // Keep 16-bit values intact; expand palette/sub-8-bit images to 8-bit RGB/Grayscale.
    decoder.set_transformations(png::Transformations::EXPAND);

    let mut png_reader = decoder
        .read_info()
        .map_err(|e| map_png_decode_error(e, path_for_error))?;
    let mut buf = vec![0u8; png_reader.output_buffer_size()];
    let info = png_reader
        .next_frame(&mut buf)
        .map_err(|e| map_png_decode_error(e, path_for_error))?;
    let bytes = &buf[..info.buffer_size()];

    let size = Extent2D::new(info.width, info.height)?;

    let (format, color_space) = match (info.color_type, info.bit_depth) {
        (png::ColorType::Grayscale, png::BitDepth::Eight) => (PixelFormat::R8, ColorSpace::Data),
        (png::ColorType::GrayscaleAlpha, png::BitDepth::Eight) => {
            (PixelFormat::Rg8, ColorSpace::Data)
        }
        (png::ColorType::Rgb, png::BitDepth::Eight) => (PixelFormat::Rgb8, ColorSpace::Srgb),
        (png::ColorType::Rgba, png::BitDepth::Eight) => (PixelFormat::Rgba8, ColorSpace::Srgb),
        (png::ColorType::Grayscale, png::BitDepth::Sixteen) => (PixelFormat::R16, ColorSpace::Data),
        (png::ColorType::Rgb, png::BitDepth::Sixteen) => (PixelFormat::Rgb16, ColorSpace::Srgb),
        (png::ColorType::Rgba, png::BitDepth::Sixteen) => (PixelFormat::Rgba16, ColorSpace::Srgb),
        (ct, bd) => {
            return Err(OutputError::new(
                OutputErrorCode::OutputUnsupportedFormat,
                format!("unsupported decoded PNG format: color={ct:?}, bit_depth={bd:?}"),
                "Convert the PNG to 8-bit or 16-bit Grayscale, RGB, or RGBA.",
                path_for_error.map(Path::to_path_buf),
            ));
        }
    };

    match info.bit_depth {
        png::BitDepth::Eight => Image::from_u8(size, format, color_space, bytes.to_vec())
            .map_err(OutputError::from),
        png::BitDepth::Sixteen => {
            if bytes.len() % 2 != 0 {
                return Err(OutputError::new(
                    OutputErrorCode::OutputDecodeFailed,
                    "16-bit PNG decoded to an odd number of bytes",
                    "Re-render or replace the corrupted PNG file.",
                    path_for_error.map(Path::to_path_buf),
                ));
            }
            let sample_count = bytes.len() / 2;
            let mut out = vec![0u16; sample_count];
            if sample_count >= 250_000 {
                let threads = std::thread::available_parallelism()
                    .map_or(1, |n| n.get())
                    .clamp(1, 8);
                let chunk_samples = sample_count.div_ceil(threads);
                std::thread::scope(|scope| {
                    for (src, dst) in bytes
                        .chunks(chunk_samples * 2)
                        .zip(out.chunks_mut(chunk_samples))
                    {
                        scope.spawn(move || {
                            for (pair, slot) in src.chunks_exact(2).zip(dst.iter_mut()) {
                                *slot = u16::from_be_bytes([pair[0], pair[1]]);
                            }
                        });
                    }
                });
            } else {
                for (pair, slot) in bytes.chunks_exact(2).zip(out.iter_mut()) {
                    *slot = u16::from_be_bytes([pair[0], pair[1]]);
                }
            }
            Image::from_u16(size, format, color_space, out).map_err(OutputError::from)
        }
        _ => unreachable!("handled above"),
    }
}

fn map_png_encode_error(err: png::EncodingError, path: Option<&Path>) -> OutputError {
    match err {
        png::EncodingError::IoError(io_err) => OutputError::from_io(
            io_err,
            path.unwrap_or_else(|| Path::new("<memory>")),
            "write PNG data",
        ),
        other => OutputError::new(
            OutputErrorCode::OutputEncodeFailed,
            format!("PNG encoding failed: {other}"),
            "Check image dimensions, pixel format, and buffer length, then retry.",
            path.map(Path::to_path_buf),
        ),
    }
}

fn map_png_decode_error(err: png::DecodingError, path: Option<&Path>) -> OutputError {
    let label = path
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "<stream>".to_string());
    OutputError::new(
        OutputErrorCode::OutputDecodeFailed,
        format!("failed to decode PNG '{label}': {err}"),
        "Inspect or re-render the PNG frame; the file may be truncated or corrupted.",
        path.map(Path::to_path_buf),
    )
}
