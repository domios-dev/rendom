//! Binary column table format (`.rtab`, schema `rendom.table/2`).
//!
//! Layout, modelled after `rendom-cache`:
//!
//! | Bytes | Content |
//! |---|---|
//! | `0..8` | [`TABLE_MAGIC`] (`b"RNDMTABL"`) |
//! | `8..16` | header length, `u64` little-endian |
//! | `16..48` | SHA-256 of the header bytes |
//! | `48..48+len` | UTF-8 JSON [`TableHeader`] |
//! | `..data_start` | `0x00` padding to a 16-byte boundary |
//! | `data_start..` | little-endian column arrays at 16-byte-aligned offsets |
//! | after them | the shapes, if the table has any, see [`TableShapes`] |
//!
//! Every numeric value is stored in little-endian byte order without gaps inside a column:
//! `u32`/`i32`/`f32` = 4 bytes, `vec3` = 12 bytes, `vec4`/`turn` = 16 bytes.
//! A damaged, truncated, or trailing-garbage file is refused completely before returning any data.

use crate::scene::{TableFile, TableMaker};
use rendom_core::{Column, Digest, Error, Failure, Kind, Name, Shape, Table, Whole};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// First 8 bytes of every binary table file.
pub const TABLE_MAGIC: &[u8; 8] = b"RNDMTABL";
/// Schema string stored inside a binary `.rtab` header.
pub const TABLE_BIN_SCHEMA: &str = "rendom.table/2";
/// Canonical file extension for binary tables.
pub const TABLE_EXT: &str = "rtab";
/// Byte offset where the JSON header begins.
pub const TABLE_HEADER_START: usize = 48;
/// Alignment in bytes for the data section and every column within it.
pub const TABLE_ALIGN: usize = 16;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Name, type, offset and SHA-256 of one column inside an `.rtab` file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TableColumnInfo {
    /// Attribute name.
    pub name: Name,
    /// Value type (`u32`, `i32`, `f32`, `vec3`, `vec4`, `turn`).
    pub kind: Kind,
    /// Byte offset from `data_start`, 16-byte aligned.
    pub offset: u64,
    /// SHA-256 of this column's exact payload bytes.
    pub sha256: Digest,
}

/// JSON header of a binary `.rtab` table file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TableHeader {
    /// [`TABLE_BIN_SCHEMA`].
    pub schema: String,
    /// Provenance of the generated table.
    pub maker: TableMaker,
    /// Number of rows shared by every column.
    pub rows: u64,
    /// Columns stored in the payload section.
    pub columns: Vec<TableColumnInfo>,
    /// The shapes behind the last column. A table without shapes has not even this key, so its file is as ever.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shapes: Option<TableShapes>,
}

/// Where the shapes lie. First 12 words of 32 bits for each: number of faces; one bit for each face that is a cut; 0, or
/// one more than the number of the whole; its place and size; bevel, depth and share of the chips, each no number if the
/// stone of the look says it. Then all faces, four numbers each.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TableShapes {
    /// How many.
    pub count: u64,
    /// Faces of all together.
    pub faces: u64,
    /// Byte offset from `data_start`, 16-byte aligned.
    pub offset: u64,
    /// SHA-256 of these bytes.
    pub sha256: Digest,
    /// Their names, one for each; empty if none has one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub names: Vec<String>,
}

/// Words of a shape before its faces.
const SHAPE_WORDS: usize = 12;

impl TableShapes {
    fn bytes(&self) -> Option<u64> {
        let heads = self.count.checked_mul(4 * SHAPE_WORDS as u64)?;
        heads.checked_add(self.faces.checked_mul(16)?)
    }
}

fn write_shapes(shapes: &[Shape], data: &mut Vec<u8>) -> Result<(), Error> {
    for shape in shapes {
        let mut cut = 0_u32;
        for face in &shape.cut {
            cut |= 1_u32.checked_shl(*face).ok_or_else(|| {
                Error::new(
                    Failure::Refused,
                    "shape.cut",
                    format!("`cut` names face {face}, a shape has at most 32"),
                    "count the faces from 0, in the order of `faces`",
                )
            })?;
        }
        let of = shape.of;
        let mut words = vec![shape.faces.len() as u32, cut, of.map_or(0, |of| of.shape + 1)];
        let place = of.map_or([0.0; 6], |of| {
            let ([a, b, c], [d, e, f]) = (of.place, of.size);
            [a, b, c, d, e, f]
        });
        let edges = [shape.bevel, shape.chip_depth, shape.chip_share].map(|x| x.unwrap_or(f32::NAN));
        words.extend(place.iter().chain(&edges).map(|x| x.to_bits()));
        data.extend(words.iter().flat_map(|word| word.to_le_bytes()));
    }
    let faces = shapes.iter().flat_map(|shape| shape.faces.iter().flatten());
    data.extend(faces.flat_map(|x| x.to_le_bytes()));
    Ok(())
}

/// `None`: the numbers of faces do not add up, or the names do not.
fn read_shapes(info: &TableShapes, bytes: &[u8]) -> Option<Vec<Shape>> {
    let words = |bytes: &[u8]| -> Vec<u32> {
        let four = |b: &[u8]| u32::from_le_bytes(b.try_into().expect("4 bytes"));
        bytes.chunks(4).map(four).collect()
    };
    let (heads, faces) = bytes.split_at(4 * SHAPE_WORDS * info.count as usize);
    let mut faces = faces.chunks(16).map(|face| {
        let face = words(face);
        std::array::from_fn(|i| f32::from_bits(face[i]))
    });
    if !(info.names.is_empty() || info.names.len() as u64 == info.count) {
        return None;
    }
    let mut shapes = Vec::with_capacity(info.count as usize);
    for (n, head) in heads.chunks(4 * SHAPE_WORDS).enumerate() {
        let head = words(head);
        let number = |i: usize| f32::from_bits(head[i]);
        let own: Vec<[f32; 4]> = faces.by_ref().take(head[0] as usize).collect();
        if own.len() != head[0] as usize {
            return None;
        }
        let given = |i: usize| Some(number(i)).filter(|x| !x.is_nan());
        shapes.push(Shape {
            name: info.names.get(n).cloned().unwrap_or_default(),
            faces: own,
            bevel: given(9),
            chip_depth: given(10),
            chip_share: given(11),
            cut: (0..32).filter(|face| head[1] >> face & 1 == 1).collect(),
            of: head[2].checked_sub(1).map(|shape| Whole {
                shape,
                place: std::array::from_fn(|i| number(3 + i)),
                size: std::array::from_fn(|i| number(6 + i)),
            }),
        });
    }
    faces.next().is_none().then_some(shapes)
}

fn align16(n: usize) -> Option<usize> {
    n.checked_add(TABLE_ALIGN - 1).map(|v| v & !(TABLE_ALIGN - 1))
}

fn align16_u64(n: u64) -> Option<u64> {
    n.checked_add((TABLE_ALIGN - 1) as u64)
        .map(|v| v & !((TABLE_ALIGN - 1) as u64))
}

fn damaged(file: &str, what: impl std::fmt::Display) -> Error {
    Error::new(
        Failure::Refused,
        "table.damaged",
        format!("table file \"{file}\" is damaged: {what}"),
        "regenerate the table file or convert it again with `rendom table convert`",
    )
    .at(file, 1)
}

/// Returns whether `file` / `bytes` should be decoded as binary `.rtab` rather than JSON.
pub(crate) fn is_rtab(file: &str, bytes: &[u8]) -> bool {
    bytes.starts_with(TABLE_MAGIC) || file.to_ascii_lowercase().ends_with(".rtab")
}

/// Encodes a [`TableFile`] into canonical `.rtab` binary bytes (`rendom.table/2`).
pub fn encode_rtab(table: &TableFile) -> Result<Vec<u8>, Error> {
    if table.maker.script.trim().is_empty() {
        return Err(Error::new(
            Failure::Refused,
            "table.maker",
            "table maker \"script\" is empty",
            "record the script that generated this table under \"maker\"",
        ));
    }
    let rows = table.columns.rows();
    for (name, col) in &table.columns.columns {
        if col.rows() != rows {
            return Err(Error::new(
                Failure::Refused,
                "attribute.length",
                format!("\"{name}\" has {} rows, others have {rows}", col.rows()),
                "give every attribute one value for each element",
            ));
        }
    }

    let raw_total: usize = table
        .columns
        .columns
        .values()
        .map(|c| c.bytes().len() + TABLE_ALIGN)
        .sum();
    let mut data = Vec::with_capacity(raw_total);
    let mut columns = Vec::with_capacity(table.columns.columns.len());

    for (name, col) in &table.columns.columns {
        let aligned = align16(data.len()).ok_or_else(|| {
            Error::new(
                Failure::Engine,
                "table.overflow",
                "table binary size overflows address space",
                "split the table into smaller objects",
            )
        })?;
        data.resize(aligned, 0);
        let offset = data.len() as u64;
        let col_start = data.len();
        write_column_le(col, &mut data);
        let sha256 = Digest::of(&data[col_start..]);
        columns.push(TableColumnInfo {
            name: name.clone(),
            kind: col.kind(),
            offset,
            sha256,
        });
    }

    let shapes = match table.shapes.is_empty() {
        true => None,
        false => {
            data.resize(data.len().next_multiple_of(TABLE_ALIGN), 0);
            let start = data.len();
            write_shapes(&table.shapes, &mut data)?;
            let named = table.shapes.iter().any(|shape| !shape.name.is_empty());
            let names = table.shapes.iter().filter(|_| named).map(|shape| shape.name.clone());
            Some(TableShapes {
                count: table.shapes.len() as u64,
                faces: table.shapes.iter().map(|shape| shape.faces.len() as u64).sum(),
                offset: start as u64,
                sha256: Digest::of(&data[start..]),
                names: names.collect(),
            })
        }
    };

    let header = TableHeader {
        schema: TABLE_BIN_SCHEMA.to_owned(),
        maker: table.maker.clone(),
        rows: rows as u64,
        columns,
        shapes,
    };
    let hdr_bytes = serde_json::to_vec(&header).map_err(|e| {
        Error::new(
            Failure::Engine,
            "table.encode",
            format!("cannot encode table header: {e}"),
            "check table maker metadata",
        )
    })?;
    let hdr_digest = Digest::of(&hdr_bytes);
    let data_start = align16(TABLE_HEADER_START + hdr_bytes.len()).ok_or_else(|| {
        Error::new(
            Failure::Engine,
            "table.overflow",
            "table header size overflows address space",
            "shorten table maker parameters",
        )
    })?;

    let mut out = Vec::with_capacity(data_start + data.len());
    out.extend_from_slice(TABLE_MAGIC);
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hdr_digest.0);
    out.extend_from_slice(&hdr_bytes);
    out.resize(data_start, 0);
    out.extend_from_slice(&data);
    Ok(out)
}

/// Validates and decodes only the header of a binary `.rtab` buffer (including exact length and
/// alignment checks on the full buffer, without hashing or unpacking column payloads).
pub fn decode_rtab_header(file: &str, bytes: &[u8]) -> Result<(TableHeader, usize), Error> {
    if bytes.len() < TABLE_HEADER_START {
        return Err(damaged(
            file,
            format!(
                "file is shortened ({} bytes; minimum header is {TABLE_HEADER_START})",
                bytes.len()
            ),
        ));
    }
    if &bytes[..8] != TABLE_MAGIC {
        return Err(damaged(file, "wrong file magic (expected RNDMTABL)"));
    }
    let hdr_len_u64 = u64::from_le_bytes(bytes[8..16].try_into().expect("8 bytes"));
    let hdr_len = usize::try_from(hdr_len_u64)
        .ok()
        .filter(|&l| l > 0)
        .ok_or_else(|| damaged(file, "invalid header length"))?;
    let hdr_end = TABLE_HEADER_START
        .checked_add(hdr_len)
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| damaged(file, "header ends before its declared length"))?;
    let hdr_bytes = &bytes[TABLE_HEADER_START..hdr_end];
    if Digest::of(hdr_bytes).0 != bytes[16..48] {
        return Err(damaged(file, "header does not fit its SHA-256 digest"));
    }

    // Header digest matches, so an unreadable or differently versioned header is a schema mismatch.
    let header = serde_json::from_slice::<TableHeader>(hdr_bytes)
        .ok()
        .filter(|h| h.schema == TABLE_BIN_SCHEMA)
        .ok_or_else(|| {
            Error::new(
                Failure::Refused,
                "table.schema",
                format!("table schema is not \"{TABLE_BIN_SCHEMA}\""),
                "regenerate or convert the table with this version of rendom",
            )
            .at(file, 1)
        })?;

    if header.maker.script.trim().is_empty() {
        return Err(Error::new(
            Failure::Refused,
            "table.maker",
            "table maker \"script\" is empty",
            "record the script that generated this table under \"maker\"",
        )
        .at(file, 1));
    }

    let data_start = align16(hdr_end)
        .filter(|&start| start <= bytes.len())
        .ok_or_else(|| damaged(file, "file ends inside header padding"))?;
    if bytes[hdr_end..data_start].iter().any(|&b| b != 0) {
        return Err(damaged(file, "header padding contains non-zero bytes"));
    }

    let mut seen = BTreeSet::new();
    let mut cursor: u64 = 0;
    let payload_len = (bytes.len() - data_start) as u64;
    for col in &header.columns {
        if !seen.insert(&col.name) {
            return Err(damaged(
                file,
                format!("column \"{}\" appears twice", col.name),
            ));
        }
        if col.offset % (TABLE_ALIGN as u64) != 0 {
            return Err(damaged(
                file,
                format!("column \"{}\" offset {} is not 16-byte aligned", col.name, col.offset),
            ));
        }
        let expected_offset = align16_u64(cursor)
            .ok_or_else(|| damaged(file, "column offset overflow"))?;
        if col.offset != expected_offset {
            return Err(damaged(
                file,
                format!(
                    "column \"{}\" offset {} does not match expected {expected_offset}",
                    col.name, col.offset
                ),
            ));
        }
        let col_bytes = header
            .rows
            .checked_mul(col.kind.bytes() as u64)
            .ok_or_else(|| damaged(file, "row count overflows byte length"))?;
        let col_end = col
            .offset
            .checked_add(col_bytes)
            .ok_or_else(|| damaged(file, "column end overflows"))?;
        if col_end > payload_len {
            return Err(damaged(
                file,
                format!(
                    "file ends early inside column \"{}\" (needs {} bytes, have {})",
                    col.name,
                    data_start as u64 + col_end,
                    bytes.len()
                ),
            ));
        }
        let pad_start = data_start + cursor as usize;
        let pad_end = data_start + col.offset as usize;
        if bytes[pad_start..pad_end].iter().any(|&b| b != 0) {
            return Err(damaged(
                file,
                format!("padding before column \"{}\" contains non-zero bytes", col.name),
            ));
        }
        cursor = col_end;
    }

    if let Some(shapes) = &header.shapes {
        let end = shapes.bytes().and_then(|bytes| shapes.offset.checked_add(bytes));
        if align16_u64(cursor) != Some(shapes.offset) || end.is_none_or(|end| end > payload_len) {
            return Err(damaged(file, "the shapes lie outside the file or in a column"));
        }
        let gap = data_start + cursor as usize..data_start + shapes.offset as usize;
        if bytes[gap].iter().any(|&b| b != 0) {
            return Err(damaged(file, "padding before the shapes contains non-zero bytes"));
        }
        cursor = end.expect("it was there");
    }

    if cursor != payload_len {
        return Err(damaged(
            file,
            format!(
                "file length is {} bytes, expected {}",
                bytes.len(),
                data_start as u64 + cursor
            ),
        ));
    }

    Ok((header, data_start))
}

/// Validates every header field, alignment, padding, length, and per-column SHA-256, then decodes
/// a binary `.rtab` buffer into a [`TableFile`]. Never returns partial data on failure.
pub fn decode_rtab(file: &str, bytes: &[u8]) -> Result<TableFile, Error> {
    let (header, data_start) = decode_rtab_header(file, bytes)?;
    let data = &bytes[data_start..];
    let mut table = Table::default();
    for col in &header.columns {
        let start = col.offset as usize;
        let len = (header.rows as usize) * col.kind.bytes();
        let slice = &data[start..start + len];
        if Digest::of(slice) != col.sha256 {
            return Err(damaged(
                file,
                format!("column \"{}\" does not fit its SHA-256 digest", col.name),
            ));
        }
        let decoded = read_column_le(col.kind, slice).ok_or_else(|| {
            damaged(
                file,
                format!("column \"{}\" byte length does not fit {:?}", col.name, col.kind),
            )
        })?;
        table.columns.insert(col.name.clone(), decoded);
    }
    let shapes = match &header.shapes {
        None => Vec::new(),
        Some(info) => {
            let own = &data[info.offset as usize..];
            if Digest::of(own) != info.sha256 {
                return Err(damaged(file, "the shapes do not fit their SHA-256 digest"));
            }
            read_shapes(info, own).ok_or_else(|| damaged(file, "the shapes and their faces do not add up"))?
        }
    };
    Ok(TableFile {
        schema: header.schema,
        maker: header.maker,
        columns: table,
        shapes,
    })
}

/// Encodes `table` as `.rtab`, writes it atomically to `path`, and returns the file SHA-256 digest.
pub fn write_rtab_file(table: &TableFile, path: &Path) -> Result<Digest, Error> {
    let bytes = encode_rtab(table)?;
    let digest = Digest::of(&bytes);
    write_atomic(path, &bytes)?;
    Ok(digest)
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), Error> {
    let label = path.to_string_lossy().replace('\\', "/");
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| {
            Error::new(
                Failure::Engine,
                "table.write",
                format!("cannot create folder for \"{label}\": {e}"),
                "check folder permissions and disk space",
            )
        })?;
    }
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("table.rtab");
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_file_name(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));

    let write_res = (|| -> std::io::Result<()> {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(Error::new(
            Failure::Engine,
            "table.write",
            format!("cannot write \"{label}\": {e}"),
            "check folder permissions and free disk space",
        ));
    }

    if let Err(e) = rename_patient(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(Error::new(
            Failure::Engine,
            "table.write",
            format!("cannot place \"{label}\": {e}"),
            "close any program holding the file and retry",
        ));
    }
    Ok(())
}

/// Renames `from` onto `to`, retrying briefly on Windows sharing violations.
fn rename_patient(from: &Path, to: &Path) -> std::io::Result<()> {
    let end = Instant::now() + Duration::from_secs(2);
    let mut pause = Duration::from_millis(1);
    loop {
        let last = Instant::now() >= end;
        match std::fs::rename(from, to) {
            Err(err)
                if !last
                    && cfg!(windows)
                    && matches!(err.raw_os_error(), Some(5 | 32 | 33))
                    && !to.is_dir() =>
            {
                std::thread::sleep(pause.min(end.saturating_duration_since(Instant::now())));
                pause = (pause * 2).min(Duration::from_millis(50));
            }
            done => return done,
        }
    }
}

#[cfg(target_endian = "little")]
fn write_column_le(col: &Column, out: &mut Vec<u8>) {
    out.extend_from_slice(col.bytes());
}

#[cfg(not(target_endian = "little"))]
fn write_column_le(col: &Column, out: &mut Vec<u8>) {
    match col {
        Column::U32(v) => v.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
        Column::I32(v) => v.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
        Column::F32(v) => v.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
        Column::Vec3(v) => v
            .iter()
            .flatten()
            .for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
        Column::Vec4(v) | Column::Turn(v) => v
            .iter()
            .flatten()
            .for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
    }
}

#[cfg(target_endian = "little")]
fn read_column_le(kind: Kind, bytes: &[u8]) -> Option<Column> {
    Column::from_bytes(kind, bytes)
}

#[cfg(not(target_endian = "little"))]
fn read_column_le(kind: Kind, bytes: &[u8]) -> Option<Column> {
    if bytes.len() % kind.bytes() != 0 {
        return None;
    }
    let f32s = |chunk: &[u8]| f32::from_le_bytes(chunk.try_into().unwrap());
    Some(match kind {
        Kind::U32 => Column::U32(
            bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        ),
        Kind::I32 => Column::I32(
            bytes
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        ),
        Kind::F32 => Column::F32(bytes.chunks_exact(4).map(f32s).collect()),
        Kind::Vec3 => Column::Vec3(
            bytes
                .chunks_exact(12)
                .map(|c| [f32s(&c[0..4]), f32s(&c[4..8]), f32s(&c[8..12])])
                .collect(),
        ),
        Kind::Vec4 => Column::Vec4(
            bytes
                .chunks_exact(16)
                .map(|c| [f32s(&c[0..4]), f32s(&c[4..8]), f32s(&c[8..12]), f32s(&c[12..16])])
                .collect(),
        ),
        Kind::Turn => Column::Turn(
            bytes
                .chunks_exact(16)
                .map(|c| [f32s(&c[0..4]), f32s(&c[4..8]), f32s(&c[8..12]), f32s(&c[12..16])])
                .collect(),
        ),
    })
}
