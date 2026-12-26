use crate::{OutputError, OutputErrorCode, write_atomically};
use exr::prelude::*;
use std::result::Result;
use rendom_image::{
    ColorSpace, Extent2D, Frame, FrameMetadata, Image, Layer, LayerKind, PixelBuffer, PixelFormat,
    SampleType, f16,
};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Cursor, Read, Seek, Write};
use std::path::Path;

/// Lossless OpenEXR compression mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExrCompression {
    Uncompressed,
    Rle,
    Zip1,
    Zip16,
    Piz,
}

impl Default for ExrCompression {
    fn default() -> Self {
        Self::Zip16
    }
}

impl ExrCompression {
    fn to_exr(self) -> Compression {
        match self {
            Self::Uncompressed => Compression::Uncompressed,
            Self::Rle => Compression::RLE,
            Self::Zip1 => Compression::ZIP1,
            Self::Zip16 => Compression::ZIP16,
            Self::Piz => Compression::PIZ,
        }
    }
}

/// Options controlling EXR output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExrWriteOptions {
    pub compression: ExrCompression,
    /// If `true`, writes layers in parallel using `exr`'s thread pool.
    pub parallel: bool,
    /// If `true`, calls `sync_all()` on the temporary file before atomic rename.
    pub sync_to_disk: bool,
}

impl Default for ExrWriteOptions {
    fn default() -> Self {
        Self {
            compression: ExrCompression::Zip16,
            parallel: true,
            sync_to_disk: true,
        }
    }
}

const ATTR_LAYER_KIND: &str = "rendom.layer_kind";
const ATTR_COLOR_SPACE: &str = "rendom.color_space";
const ATTR_PIXEL_FORMAT: &str = "rendom.pixel_format";
const ATTR_FRAME_INDEX: &str = "rendom.frame_index";
const ATTR_TICK: &str = "rendom.tick";
const ATTR_FRAME_RATE_NUM: &str = "rendom.frame_rate_num";
const ATTR_FRAME_RATE_DEN: &str = "rendom.frame_rate_den";
const ATTR_SEED: &str = "rendom.seed";
const ATTR_SAMPLES: &str = "rendom.samples";
const ATTR_SHOT: &str = "rendom.shot";

/// Atomically writes a [`Frame`] (one or more layers: colour, depth, normals, motion, masks, ids)
/// as a multi-part OpenEXR file.
///
/// The primary `"color"` layer (if present) is placed first (EXR part 0) with standard `R, G, B[, A]`
/// channels so external viewers and `ffmpeg` decode it directly. All additional layers are stored
/// as subsequent EXR parts with their exact names, channel names, and lossless sample types (`f16`, `f32`, `u32`).
pub fn write_exr(
    path: &Path,
    frame: &Frame,
    options: ExrWriteOptions,
) -> Result<(), OutputError> {
    write_atomically(path, options.sync_to_disk, |file| {
        let mut buf = BufWriter::with_capacity(512 * 1024, file);
        encode_exr_to_writer(&mut buf, frame, options, Some(path))?;
        buf.flush()
            .map_err(|e| OutputError::from_io(e, path, "flush EXR buffer"))?;
        Ok(())
    })
}

/// Atomically writes a single [`Image`] as a 1-part EXR file.
pub fn write_exr_image(
    path: &Path,
    name: &str,
    kind: LayerKind,
    image: &Image,
    options: ExrWriteOptions,
) -> Result<(), OutputError> {
    let mut frame = Frame::new(image.size(), FrameMetadata::new(0));
    frame.add_layer(Layer::new(name, kind, image.clone())?)?;
    write_exr(path, &frame, options)
}

/// Encodes a [`Frame`] into an OpenEXR stream. The same frame gives the same bytes.
pub fn encode_exr_to_writer<W: Write + Seek>(
    mut writer: W,
    frame: &Frame,
    options: ExrWriteOptions,
    path_for_error: Option<&Path>,
) -> Result<(), OutputError> {
    if frame.layers().is_empty() {
        return Err(OutputError::new(
            OutputErrorCode::OutputInvalidImage,
            "cannot write EXR from a Frame with zero layers",
            "Add at least one Layer (e.g. Layer::color) to the Frame before writing EXR.",
            path_for_error.map(Path::to_path_buf),
        ));
    }

    let size = frame.size();
    let resolution = Vec2(size.width as usize, size.height as usize);

    // Put primary color layer first (Part 0) so standard viewers / ffmpeg default to beauty.
    let mut ordered_layers: Vec<&Layer> = Vec::with_capacity(frame.layers().len());
    if let Some(color) = frame.color() {
        ordered_layers.push(color);
    }
    for layer in frame.layers() {
        if ordered_layers
            .first()
            .is_some_and(|first| std::ptr::eq(*first, layer))
        {
            continue;
        }
        ordered_layers.push(layer);
    }

    let mut exr_layers = SmallVec::with_capacity(ordered_layers.len());
    for (idx, layer) in ordered_layers.iter().enumerate() {
        let mut exr_layer = build_exr_layer(
            layer,
            resolution,
            options.compression,
            path_for_error,
        )?;
        if idx == 0 {
            insert_frame_metadata_attrs(&mut exr_layer.attributes.other, frame.metadata());
        }
        exr_layers.push(exr_layer);
    }

    let image_attrs = ImageAttributes::new(IntegerBounds::from_dimensions(resolution));

    let exr_image = exr::image::Image::from_layers(image_attrs, exr_layers);
    let mut file = Cursor::new(Vec::new());
    let write_res = if options.parallel {
        exr_image.write().to_buffered(&mut file)
    } else {
        exr_image.write().non_parallel().to_buffered(&mut file)
    };
    let mut file = file.into_inner();
    write_res
        .and_then(|()| sort_own_entries(&mut file).ok_or_else(|| exr::error::Error::Invalid("the header just written cannot be read".into())))
        .and_then(|()| writer.write_all(&file).map_err(exr::error::Error::from))
        .map_err(|e| map_exr_write_error(e, path_for_error))
}

/// Puts the `rendom.` entries of every header in the order of their names. `exr` keeps them in a map whose order is another
/// one each time. They only change places among themselves, so nothing behind them moves. `None`: this is no OpenEXR file.
fn sort_own_entries(file: &mut [u8]) -> Option<()> {
    const MANY_PARTS: u32 = 0x1000;
    let four = |file: &[u8], at: usize| Some(u32::from_le_bytes(file.get(at..at + 4)?.try_into().ok()?));
    let text = |file: &[u8], at: usize| file.get(at..)?.iter().position(|byte| *byte == 0).map(|len| at + len + 1);
    let many = four(file, 4)? & MANY_PARTS != 0;
    let mut at = 8;
    // a header ends with an empty name; behind the last of many stands another one
    while *file.get(at)? != 0 {
        let mut own: Vec<Vec<u8>> = Vec::new();
        let mut from = at;
        loop {
            let ends = *file.get(at)? == 0;
            let is_own = file[at..].starts_with(b"rendom.");
            if !is_own && !own.is_empty() {
                own.sort();
                file[from..at].copy_from_slice(&own.concat());
                own.clear();
            }
            if ends {
                break;
            }
            // name, kind, length of the value, value
            let value = text(file, text(file, at)?)?;
            let next = value + 4 + four(file, value)? as usize;
            let entry = file.get(at..next)?;
            if is_own {
                if own.is_empty() {
                    from = at;
                }
                own.push(entry.to_vec());
            }
            at = next;
        }
        at += 1;
        if !many {
            break;
        }
    }
    Some(())
}

fn build_exr_layer(
    layer: &Layer,
    resolution: Vec2<usize>,
    compression: ExrCompression,
    path_for_error: Option<&Path>,
) -> Result<exr::image::Layer<AnyChannels<FlatSamples>>, OutputError> {
    let img = layer.image();
    let format = img.format();
    let ch_names = format.channel_names(layer.kind());
    let ch_count = format.channels();
    let px_count = img.size().checked_pixel_count().unwrap();

    let mut channels: SmallVec<[AnyChannel<FlatSamples>; 4]> =
        SmallVec::with_capacity(ch_count);

    for c in 0..ch_count {
        let samples = match img.pixels() {
            PixelBuffer::F16(buf) => {
                let mut plane = Vec::with_capacity(px_count);
                for i in 0..px_count {
                    plane.push(buf[i * ch_count + c]);
                }
                FlatSamples::F16(plane)
            }
            PixelBuffer::F32(buf) => {
                let mut plane = Vec::with_capacity(px_count);
                for i in 0..px_count {
                    plane.push(buf[i * ch_count + c]);
                }
                FlatSamples::F32(plane)
            }
            PixelBuffer::U32(buf) => {
                let mut plane = Vec::with_capacity(px_count);
                for i in 0..px_count {
                    plane.push(buf[i * ch_count + c]);
                }
                FlatSamples::U32(plane)
            }
            PixelBuffer::U8(buf) => {
                let mut plane = Vec::with_capacity(px_count);
                for i in 0..px_count {
                    plane.push(buf[i * ch_count + c] as f32 / 255.0);
                }
                FlatSamples::F32(plane)
            }
            PixelBuffer::U16(buf) => {
                let mut plane = Vec::with_capacity(px_count);
                for i in 0..px_count {
                    plane.push(buf[i * ch_count + c] as f32 / 65535.0);
                }
                FlatSamples::F32(plane)
            }
        };

        let is_linear = img.color_space().is_linear() || img.color_space().is_data();
        let ch_name = Text::new_or_none(ch_names[c]).ok_or_else(|| {
            OutputError::new(
                OutputErrorCode::OutputInvalidImage,
                format!("invalid EXR channel name '{}'", ch_names[c]),
                "Use ASCII channel names under 255 bytes.",
                path_for_error.map(Path::to_path_buf),
            )
        })?;
        channels.push(AnyChannel {
            name: ch_name,
            sample_data: samples,
            quantize_linearly: is_linear,
            sampling: Vec2(1, 1),
        });
    }

    let encoding = Encoding {
        compression: compression.to_exr(),
        blocks: Blocks::ScanLines,
        line_order: LineOrder::Increasing,
    };

    let layer_name = Text::new_or_none(layer.name()).ok_or_else(|| {
        OutputError::new(
            OutputErrorCode::OutputInvalidImage,
            format!("invalid EXR layer name '{}'", layer.name()),
            "Use ASCII layer names under 255 bytes.",
            path_for_error.map(Path::to_path_buf),
        )
    })?;

    let mut attrs = LayerAttributes::named(layer_name);
    attrs.other.insert(
        Text::new_or_panic(ATTR_LAYER_KIND),
        AttributeValue::Text(Text::new_or_panic(layer_kind_to_str(layer.kind()))),
    );
    attrs.other.insert(
        Text::new_or_panic(ATTR_COLOR_SPACE),
        AttributeValue::Text(Text::new_or_panic(color_space_to_str(img.color_space()))),
    );
    attrs.other.insert(
        Text::new_or_panic(ATTR_PIXEL_FORMAT),
        AttributeValue::Text(Text::new_or_panic(pixel_format_to_str(format))),
    );

    Ok(exr::image::Layer::new(
        resolution,
        attrs,
        encoding,
        AnyChannels::sort(channels),
    ))
}

/// Reads an OpenEXR file (single-part or multi-part) into a [`Frame`].
pub fn read_exr(path: &Path) -> Result<Frame, OutputError> {
    let file = File::open(path).map_err(|e| OutputError::from_io(e, path, "open EXR file"))?;
    read_exr_from_reader(BufReader::new(file), Some(path))
}

/// Reads an OpenEXR stream into a [`Frame`].
pub fn read_exr_from_reader<R: Read + Seek>(
    reader: R,
    path_for_error: Option<&Path>,
) -> Result<Frame, OutputError> {
    let exr_img = exr::prelude::read()
        .no_deep_data()
        .largest_resolution_level()
        .all_channels()
        .all_layers()
        .all_attributes()
        .from_buffered(reader)
        .map_err(|e| map_exr_read_error(e, path_for_error))?;

    if exr_img.layer_data.is_empty() {
        return Err(OutputError::new(
            OutputErrorCode::OutputDecodeFailed,
            "EXR file contains zero layers",
            "Re-render or replace the empty EXR file.",
            path_for_error.map(Path::to_path_buf),
        ));
    }

    let first_size = exr_img.layer_data[0].size;
    let frame_size = Extent2D::new(first_size.x() as u32, first_size.y() as u32)?;

    let mut metadata = FrameMetadata::new(0);
    // In multi-part EXR files, `exr` stores custom header attributes on LayerAttributes.other;
    // read from part 0 first and fall back to ImageAttributes.other.
    read_frame_metadata_attrs(&exr_img.attributes.other, &mut metadata);
    if let Some(first_layer) = exr_img.layer_data.first() {
        read_frame_metadata_attrs(&first_layer.attributes.other, &mut metadata);
    }

    let mut frame = Frame::new(frame_size, metadata);

    for (idx, exr_layer) in exr_img.layer_data.iter().enumerate() {
        let layer_size = Extent2D::new(exr_layer.size.x() as u32, exr_layer.size.y() as u32)?;
        let layer_name = exr_layer
            .attributes
            .layer_name
            .as_ref()
            .map(|t| t.to_string())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| {
                if idx == 0 {
                    "color".to_string()
                } else {
                    format!("layer_{idx}")
                }
            });

        let kind = read_attr_text(&exr_layer.attributes.other, ATTR_LAYER_KIND)
            .and_then(|s| layer_kind_from_str(&s))
            .unwrap_or_else(|| infer_layer_kind(&layer_name, &exr_layer.channel_data.list));

        let color_space = read_attr_text(&exr_layer.attributes.other, ATTR_COLOR_SPACE)
            .and_then(|s| color_space_from_str(&s))
            .unwrap_or_else(|| {
                if kind == LayerKind::Color {
                    ColorSpace::LinearSrgb
                } else {
                    ColorSpace::Data
                }
            });

        let channels_by_name: HashMap<String, &AnyChannel<FlatSamples>> = exr_layer
            .channel_data
            .list
            .iter()
            .map(|ch| (ch.name.to_string(), ch))
            .collect();

        let ch_count = exr_layer.channel_data.list.len();
        let sample_type = detect_sample_type(&exr_layer.channel_data.list);
        let declared_format = read_attr_text(&exr_layer.attributes.other, ATTR_PIXEL_FORMAT)
            .and_then(|s| pixel_format_from_str(&s));

        let format = declared_format
            .filter(|f| f.channels() == ch_count && f.sample_type() == sample_type)
            .or_else(|| pixel_format_for(ch_count, sample_type))
            .ok_or_else(|| {
                OutputError::new(
                    OutputErrorCode::OutputUnsupportedFormat,
                    format!(
                        "EXR layer '{layer_name}' has unsupported channel count {ch_count} / sample type {sample_type:?}"
                    ),
                    "Ensure EXR layers have 1-4 channels of F16, F32, or U32 samples.",
                    path_for_error.map(Path::to_path_buf),
                )
            })?;

        let canonical_names = format.channel_names(kind);
        let ordered_channels: Vec<&AnyChannel<FlatSamples>> =
            if canonical_names.iter().all(|n| channels_by_name.contains_key(*n)) {
                canonical_names
                    .iter()
                    .map(|n| *channels_by_name.get(*n).unwrap())
                    .collect()
            } else {
                exr_layer.channel_data.list.iter().collect()
            };

        let px_count = layer_size.checked_pixel_count().unwrap();
        let image = interleave_channels(
            layer_size,
            format,
            color_space,
            &ordered_channels,
            px_count,
            path_for_error,
        )?;

        let layer = Layer::new(layer_name, kind, image)?;
        frame.add_layer(layer)?;
    }

    Ok(frame)
}

fn interleave_channels(
    size: Extent2D,
    format: PixelFormat,
    color_space: ColorSpace,
    channels: &[&AnyChannel<FlatSamples>],
    px_count: usize,
    path_for_error: Option<&Path>,
) -> Result<Image, OutputError> {
    let ch_count = channels.len();
    match format.sample_type() {
        SampleType::F16 => {
            let mut out = vec![f16::ZERO; px_count * ch_count];
            for (c, ch) in channels.iter().enumerate() {
                match &ch.sample_data {
                    FlatSamples::F16(v) => {
                        for i in 0..px_count {
                            out[i * ch_count + c] = v[i];
                        }
                    }
                    FlatSamples::F32(v) => {
                        for i in 0..px_count {
                            out[i * ch_count + c] = f16::from_f32(v[i]);
                        }
                    }
                    FlatSamples::U32(v) => {
                        for i in 0..px_count {
                            out[i * ch_count + c] = f16::from_f32(v[i] as f32);
                        }
                    }
                }
            }
            Image::from_f16(size, format, color_space, out).map_err(OutputError::from)
        }
        SampleType::F32 => {
            let mut out = vec![0.0f32; px_count * ch_count];
            for (c, ch) in channels.iter().enumerate() {
                match &ch.sample_data {
                    FlatSamples::F32(v) => {
                        for i in 0..px_count {
                            out[i * ch_count + c] = v[i];
                        }
                    }
                    FlatSamples::F16(v) => {
                        for i in 0..px_count {
                            out[i * ch_count + c] = v[i].to_f32();
                        }
                    }
                    FlatSamples::U32(v) => {
                        for i in 0..px_count {
                            out[i * ch_count + c] = v[i] as f32;
                        }
                    }
                }
            }
            Image::from_f32(size, format, color_space, out).map_err(OutputError::from)
        }
        SampleType::U32 => {
            let mut out = vec![0u32; px_count * ch_count];
            for (c, ch) in channels.iter().enumerate() {
                match &ch.sample_data {
                    FlatSamples::U32(v) => {
                        for i in 0..px_count {
                            out[i * ch_count + c] = v[i];
                        }
                    }
                    other => {
                        return Err(OutputError::new(
                            OutputErrorCode::OutputDecodeFailed,
                            format!(
                                "expected U32 EXR channel samples for {:?}, found {:?}",
                                format,
                                flat_sample_type_name(other)
                            ),
                            "Check the EXR layer's channel sample types.",
                            path_for_error.map(Path::to_path_buf),
                        ));
                    }
                }
            }
            Image::from_u32(size, format, color_space, out).map_err(OutputError::from)
        }
        SampleType::U8 | SampleType::U16 => Err(OutputError::new(
            OutputErrorCode::OutputUnsupportedFormat,
            format!("EXR does not natively store {format:?}"),
            "Use F16, F32, or U32 for EXR layers.",
            path_for_error.map(Path::to_path_buf),
        )),
    }
}

fn flat_sample_type_name(samples: &FlatSamples) -> &'static str {
    match samples {
        FlatSamples::F16(_) => "F16",
        FlatSamples::F32(_) => "F32",
        FlatSamples::U32(_) => "U32",
    }
}

fn detect_sample_type(channels: &[AnyChannel<FlatSamples>]) -> SampleType {
    if channels
        .iter()
        .all(|c| matches!(c.sample_data, FlatSamples::U32(_)))
    {
        return SampleType::U32;
    }
    if channels
        .iter()
        .all(|c| matches!(c.sample_data, FlatSamples::F16(_)))
    {
        return SampleType::F16;
    }
    SampleType::F32
}

fn pixel_format_for(channels: usize, sample_type: SampleType) -> Option<PixelFormat> {
    match (channels, sample_type) {
        (1, SampleType::F16) => Some(PixelFormat::R16F),
        (2, SampleType::F16) => Some(PixelFormat::Rg16F),
        (3, SampleType::F16) => Some(PixelFormat::Rgb16F),
        (4, SampleType::F16) => Some(PixelFormat::Rgba16F),
        (1, SampleType::F32) => Some(PixelFormat::R32F),
        (2, SampleType::F32) => Some(PixelFormat::Rg32F),
        (3, SampleType::F32) => Some(PixelFormat::Rgb32F),
        (4, SampleType::F32) => Some(PixelFormat::Rgba32F),
        (1, SampleType::U32) => Some(PixelFormat::R32U),
        (2, SampleType::U32) => Some(PixelFormat::Rg32U),
        _ => None,
    }
}

fn infer_layer_kind(name: &str, channels: &[AnyChannel<FlatSamples>]) -> LayerKind {
    let lower = name.to_ascii_lowercase();
    if lower.contains("depth") || lower == "z" {
        LayerKind::Depth
    } else if lower.contains("normal") {
        LayerKind::Normals
    } else if lower.contains("motion") || lower.contains("vel") {
        LayerKind::Motion
    } else if lower.contains("mask") || lower.contains("matte") {
        LayerKind::Mask
    } else if lower.contains("id")
        || channels
            .iter()
            .all(|c| matches!(c.sample_data, FlatSamples::U32(_)))
    {
        LayerKind::Ids
    } else {
        LayerKind::Color
    }
}

fn insert_frame_metadata_attrs(
    map: &mut HashMap<Text, AttributeValue>,
    meta: &FrameMetadata,
) {
    map.insert(
        Text::new_or_panic(ATTR_FRAME_INDEX),
        AttributeValue::I32(meta.frame_index as i32),
    );
    if let Some(tick) = meta.tick {
        map.insert(
            Text::new_or_panic(ATTR_TICK),
            AttributeValue::Text(Text::new_or_panic(tick.to_string())),
        );
    }
    if let Some((num, den)) = meta.frame_rate {
        map.insert(
            Text::new_or_panic(ATTR_FRAME_RATE_NUM),
            AttributeValue::I32(num as i32),
        );
        map.insert(
            Text::new_or_panic(ATTR_FRAME_RATE_DEN),
            AttributeValue::I32(den as i32),
        );
    }
    if let Some(seed) = meta.seed {
        map.insert(
            Text::new_or_panic(ATTR_SEED),
            AttributeValue::Text(Text::new_or_panic(seed.to_string())),
        );
    }
    if let Some(samples) = meta.samples {
        map.insert(
            Text::new_or_panic(ATTR_SAMPLES),
            AttributeValue::I32(samples as i32),
        );
    }
    if let Some(shot) = &meta.shot {
        if let Some(text) = Text::new_or_none(shot.clone()) {
            map.insert(Text::new_or_panic(ATTR_SHOT), AttributeValue::Text(text));
        }
    }
}

fn read_frame_metadata_attrs(
    attrs: &HashMap<Text, AttributeValue>,
    metadata: &mut FrameMetadata,
) {
    if let Some(&AttributeValue::I32(idx)) = attrs.get(&Text::new_or_panic(ATTR_FRAME_INDEX)) {
        metadata.frame_index = idx.max(0) as u32;
    }
    if let Some(AttributeValue::Text(s)) = attrs.get(&Text::new_or_panic(ATTR_TICK)) {
        if let Ok(tick) = s.to_string().parse::<i64>() {
            metadata.tick = Some(tick);
        }
    }
    if let (Some(&AttributeValue::I32(num)), Some(&AttributeValue::I32(den))) = (
        attrs.get(&Text::new_or_panic(ATTR_FRAME_RATE_NUM)),
        attrs.get(&Text::new_or_panic(ATTR_FRAME_RATE_DEN)),
    ) {
        if num > 0 && den > 0 {
            metadata.frame_rate = Some((num as u32, den as u32));
        }
    }
    if let Some(AttributeValue::Text(s)) = attrs.get(&Text::new_or_panic(ATTR_SEED)) {
        if let Ok(seed) = s.to_string().parse::<u64>() {
            metadata.seed = Some(seed);
        }
    }
    if let Some(&AttributeValue::I32(n)) = attrs.get(&Text::new_or_panic(ATTR_SAMPLES)) {
        metadata.samples = Some(n.max(0) as u32);
    }
    if let Some(AttributeValue::Text(s)) = attrs.get(&Text::new_or_panic(ATTR_SHOT)) {
        metadata.shot = Some(s.to_string());
    }
}

fn read_attr_text(map: &HashMap<Text, AttributeValue>, key: &str) -> Option<String> {
    match map.get(&Text::new_or_panic(key))? {
        AttributeValue::Text(t) => Some(t.to_string()),
        _ => None,
    }
}

fn layer_kind_to_str(kind: LayerKind) -> &'static str {
    match kind {
        LayerKind::Color => "color",
        LayerKind::Depth => "depth",
        LayerKind::Normals => "normals",
        LayerKind::Motion => "motion",
        LayerKind::Mask => "mask",
        LayerKind::Ids => "ids",
    }
}

fn layer_kind_from_str(s: &str) -> Option<LayerKind> {
    match s {
        "color" => Some(LayerKind::Color),
        "depth" => Some(LayerKind::Depth),
        "normals" => Some(LayerKind::Normals),
        "motion" => Some(LayerKind::Motion),
        "mask" => Some(LayerKind::Mask),
        "ids" => Some(LayerKind::Ids),
        _ => None,
    }
}

fn color_space_to_str(cs: ColorSpace) -> &'static str {
    match cs {
        ColorSpace::LinearSrgb => "linear_srgb",
        ColorSpace::Srgb => "srgb",
        ColorSpace::Rec709 => "rec709",
        ColorSpace::LinearRec2020 => "linear_rec2020",
        ColorSpace::Data => "data",
    }
}

fn color_space_from_str(s: &str) -> Option<ColorSpace> {
    match s {
        "linear_srgb" => Some(ColorSpace::LinearSrgb),
        "srgb" => Some(ColorSpace::Srgb),
        "rec709" => Some(ColorSpace::Rec709),
        "linear_rec2020" => Some(ColorSpace::LinearRec2020),
        "data" => Some(ColorSpace::Data),
        _ => None,
    }
}

fn pixel_format_to_str(pf: PixelFormat) -> &'static str {
    match pf {
        PixelFormat::R8 => "r8",
        PixelFormat::Rg8 => "rg8",
        PixelFormat::Rgb8 => "rgb8",
        PixelFormat::Rgba8 => "rgba8",
        PixelFormat::R16 => "r16",
        PixelFormat::Rgb16 => "rgb16",
        PixelFormat::Rgba16 => "rgba16",
        PixelFormat::R32U => "r32u",
        PixelFormat::Rg32U => "rg32u",
        PixelFormat::R16F => "r16f",
        PixelFormat::Rg16F => "rg16f",
        PixelFormat::Rgb16F => "rgb16f",
        PixelFormat::Rgba16F => "rgba16f",
        PixelFormat::R32F => "r32f",
        PixelFormat::Rg32F => "rg32f",
        PixelFormat::Rgb32F => "rgb32f",
        PixelFormat::Rgba32F => "rgba32f",
    }
}

fn pixel_format_from_str(s: &str) -> Option<PixelFormat> {
    match s {
        "r8" => Some(PixelFormat::R8),
        "rg8" => Some(PixelFormat::Rg8),
        "rgb8" => Some(PixelFormat::Rgb8),
        "rgba8" => Some(PixelFormat::Rgba8),
        "r16" => Some(PixelFormat::R16),
        "rgb16" => Some(PixelFormat::Rgb16),
        "rgba16" => Some(PixelFormat::Rgba16),
        "r32u" => Some(PixelFormat::R32U),
        "rg32u" => Some(PixelFormat::Rg32U),
        "r16f" => Some(PixelFormat::R16F),
        "rg16f" => Some(PixelFormat::Rg16F),
        "rgb16f" => Some(PixelFormat::Rgb16F),
        "rgba16f" => Some(PixelFormat::Rgba16F),
        "r32f" => Some(PixelFormat::R32F),
        "rg32f" => Some(PixelFormat::Rg32F),
        "rgb32f" => Some(PixelFormat::Rgb32F),
        "rgba32f" => Some(PixelFormat::Rgba32F),
        _ => None,
    }
}

fn map_exr_write_error(err: exr::error::Error, path: Option<&Path>) -> OutputError {
    match err {
        exr::error::Error::Io(io_err) => OutputError::from_io(
            io_err,
            path.unwrap_or_else(|| Path::new("<memory>")),
            "write EXR data",
        ),
        other => OutputError::new(
            OutputErrorCode::OutputEncodeFailed,
            format!("EXR encoding failed: {other}"),
            "Check layer names, dimensions, and sample formats, then retry.",
            path.map(Path::to_path_buf),
        ),
    }
}

fn map_exr_read_error(err: exr::error::Error, path: Option<&Path>) -> OutputError {
    let label = path
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "<stream>".to_string());
    OutputError::new(
        OutputErrorCode::OutputDecodeFailed,
        format!("failed to decode EXR '{label}': {err}"),
        "Inspect or re-render the EXR frame; the file may be truncated or corrupted.",
        path.map(Path::to_path_buf),
    )
}
