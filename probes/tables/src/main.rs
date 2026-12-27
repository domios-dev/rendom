use memmap2::Mmap;
use rendom_core::{Column, Digest, FilmTime, Kind, Name, Table};
use rendom_scene::{Scene, TableFile, TableMaker, state_at};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::alloc::{Layout, alloc, dealloc};
#[cfg(any(feature = "fmt-npy", feature = "fmt-arrow", feature = "fmt-gltf"))]
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::Read;
#[cfg(any(feature = "fmt-zstd", feature = "fmt-npy", feature = "fmt-arrow", feature = "fmt-usd"))]
use std::io::Cursor;
#[cfg(feature = "fmt-npy")]
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[cfg(windows)]
use std::os::windows::fs::OpenOptionsExt;

const WARM_ITERS: usize = 20;
const WARM_WARMUP: usize = 3;
const COLD_ITERS: usize = 5;
const WRITE_ITERS: usize = 10;
const EDIT_ITERS: usize = 10;

fn median_p95(mut v: Vec<f64>) -> (f64, f64) {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    let med = if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    };
    let idx = (((n as f64) * 0.95).ceil() as usize).saturating_sub(1).min(n - 1);
    (med, v[idx])
}

/// True unbuffered read bypassing the Windows OS file cache (FILE_FLAG_NO_BUFFERING = 0x20000000).
/// Reads in 4096-byte aligned multiples into a 4096-byte aligned buffer, then truncates to file length.
#[cfg(windows)]
fn read_file_cold(path: &Path) -> Vec<u8> {
    const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
    const ALIGN: usize = 4096;
    let mut f = OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_NO_BUFFERING)
        .open(path)
        .expect("open cold");
    let len = f.metadata().expect("meta").len() as usize;
    let padded = (len + ALIGN - 1) & !(ALIGN - 1);
    let padded = padded.max(ALIGN);
    let layout = Layout::from_size_align(padded, ALIGN).unwrap();
    let ptr = unsafe { alloc(layout) };
    assert!(!ptr.is_null());
    let slice = unsafe { std::slice::from_raw_parts_mut(ptr, padded) };
    let mut got = 0;
    while got < len {
        let n = f.read(&mut slice[got..]).expect("read cold");
        if n == 0 {
            break;
        }
        got += n;
    }
    let out = slice[..len].to_vec();
    unsafe { dealloc(ptr, layout) };
    out
}

#[cfg(not(windows))]
fn read_file_cold(path: &Path) -> Vec<u8> {
    fs::read(path).expect("read")
}

struct LoadedTable {
    name: String,
    json_path: PathBuf,
    tf: TableFile,
}

fn load_beat12_tables(beat_dir: &Path) -> Vec<LoadedTable> {
    let scene_path = beat_dir.join("beat12.scene.json");
    let scene_val: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&scene_path).unwrap()).unwrap();
    let mut out = Vec::new();
    for obj in scene_val["objects"].as_array().unwrap() {
        let b = &obj["build"];
        if let Some(rel) = b.get("table").and_then(|t| t.get("file")).and_then(|s| s.as_str()) {
            let p = beat_dir.join(rel);
            let txt = fs::read_to_string(&p).unwrap();
            let tf: TableFile = serde_json::from_str(&txt).unwrap();
            out.push(LoadedTable {
                name: obj["name"].as_str().unwrap().to_owned(),
                json_path: p,
                tf,
            });
        }
    }
    out
}

fn validate_table(t: &Table) {
    let errs = t.check_pieces();
    assert!(errs.is_empty(), "validation errors: {errs:?}");
}

fn assert_tables_equal(a: &Table, b: &Table, label: &str) {
    assert_eq!(a.columns.len(), b.columns.len(), "{label}: col count");
    for (k, ca) in &a.columns {
        let cb = b.columns.get(k).unwrap_or_else(|| panic!("{label}: missing col {k}"));
        assert_eq!(ca.kind(), cb.kind(), "{label}: kind mismatch on {k}");
        assert_eq!(ca.bytes(), cb.bytes(), "{label}: bit-for-bit mismatch on {k}");
    }
}

fn make_col_edited(tf: &TableFile) -> TableFile {
    let mut tf2 = tf.clone();
    let rows = tf2.columns.rows();
    let new_col: Vec<[f32; 3]> = (0..rows)
        .map(|i| {
            let v = 0.5 + (i % 100) as f32 * 0.005;
            [v, v * 0.9, v * 0.8]
        })
        .collect();
    tf2.columns = tf2.columns.with("colour", Column::Vec3(new_col));
    tf2
}

fn make_rows_edited(tf: &TableFile) -> TableFile {
    let mut tf2 = tf.clone();
    let key = Name::new("rest_place").unwrap();
    if let Some(Column::Vec3(places)) = tf2.columns.columns.get_mut(&key) {
        let n = places.len();
        for k in 0..10.min(n) {
            let idx = (k * (n / 10).max(1)) % n;
            places[idx][2] += 0.25;
        }
    }
    tf2
}

// ============================================================================
// Format 1: JSON (direct serde_json)
// ============================================================================
fn write_json(tf: &TableFile) -> Vec<u8> {
    serde_json::to_vec(tf).unwrap()
}
fn read_json_bytes(bytes: &[u8]) -> TableFile {
    let _d = Digest::of(bytes);
    let tf: TableFile = serde_json::from_slice(bytes).unwrap();
    validate_table(&tf.columns);
    tf
}

// ============================================================================
// Format 2: Plain column file (.rtab, cousin of rendom-cache)
// ============================================================================
const RTAB_MAGIC: &[u8; 8] = b"RNDMTABL";
const RTAB_HEADER_START: usize = 48;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RtabColInfo {
    name: Name,
    kind: Kind,
    offset: u64,
    sha256: Digest,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RtabHeader {
    schema: String,
    maker: TableMaker,
    rows: u64,
    columns: Vec<RtabColInfo>,
    data_sha256: Digest,
}

fn align16(n: usize) -> usize {
    (n + 15) & !15
}

fn write_rtab(tf: &TableFile) -> Vec<u8> {
    let rows = tf.columns.rows() as u64;
    let mut cols_info = Vec::with_capacity(tf.columns.columns.len());
    let mut data = Vec::new();
    for (name, col) in &tf.columns.columns {
        let pad = align16(data.len()) - data.len();
        data.resize(data.len() + pad, 0);
        let offset = data.len() as u64;
        let b = col.bytes();
        let sha256 = Digest::of(b);
        data.extend_from_slice(b);
        cols_info.push(RtabColInfo {
            name: name.clone(),
            kind: col.kind(),
            offset,
            sha256,
        });
    }
    let data_sha256 = Digest::of(&data);
    let hdr = RtabHeader {
        schema: "rendom.table/2".into(),
        maker: tf.maker.clone(),
        rows,
        columns: cols_info,
        data_sha256,
    };
    let hdr_bytes = serde_json::to_vec(&hdr).unwrap();
    let hdr_digest = Digest::of(&hdr_bytes);
    let data_start = align16(RTAB_HEADER_START + hdr_bytes.len());
    let mut out = Vec::with_capacity(data_start + data.len());
    out.extend_from_slice(RTAB_MAGIC);
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hdr_digest.0);
    out.extend_from_slice(&hdr_bytes);
    out.resize(data_start, 0);
    out.extend_from_slice(&data);
    out
}

fn read_rtab_bytes(bytes: &[u8]) -> TableFile {
    assert!(bytes.len() >= RTAB_HEADER_START && &bytes[..8] == RTAB_MAGIC);
    let hdr_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
    let hdr_bytes = &bytes[RTAB_HEADER_START..RTAB_HEADER_START + hdr_len];
    assert_eq!(Digest::of(hdr_bytes).0, bytes[16..48]);
    let hdr: RtabHeader = serde_json::from_slice(hdr_bytes).unwrap();
    let data_start = align16(RTAB_HEADER_START + hdr_len);
    let data = &bytes[data_start..];
    assert_eq!(Digest::of(data), hdr.data_sha256);
    let mut table = Table::default();
    for c in &hdr.columns {
        let len = hdr.rows as usize * c.kind.bytes();
        let start = c.offset as usize;
        let slice = &data[start..start + len];
        let col = Column::from_bytes(c.kind, slice).unwrap();
        table.columns.insert(c.name.clone(), col);
    }
    validate_table(&table);
    TableFile {
        schema: hdr.schema,
        maker: hdr.maker,
        columns: table,
        shapes: Vec::new(),
    }
}

fn read_rtab_mmap_zerocopy(path: &Path, verify_sha: bool) -> (usize, f64) {
    let f = File::open(path).unwrap();
    let mmap = unsafe { Mmap::map(&f).unwrap() };
    let bytes: &[u8] = &mmap;
    assert!(bytes.len() >= RTAB_HEADER_START && &bytes[..8] == RTAB_MAGIC);
    let hdr_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
    let hdr_bytes = &bytes[RTAB_HEADER_START..RTAB_HEADER_START + hdr_len];
    assert_eq!(Digest::of(hdr_bytes).0, bytes[16..48]);
    let hdr: RtabHeader = serde_json::from_slice(hdr_bytes).unwrap();
    let data_start = align16(RTAB_HEADER_START + hdr_len);
    let data = &bytes[data_start..];
    if verify_sha {
        assert_eq!(Digest::of(data), hdr.data_sha256);
    }
    let mut acc = 0.0_f64;
    for c in &hdr.columns {
        let len = hdr.rows as usize * c.kind.bytes();
        let start = c.offset as usize;
        let slice = &data[start..start + len];
        // Zero-copy aligned borrow directly from mmap:
        match c.kind {
            Kind::U32 => {
                let s: &[u32] = bytemuck::cast_slice(slice);
                if let Some(&v) = s.last() { acc += v as f64; }
            }
            Kind::I32 => {
                let s: &[i32] = bytemuck::cast_slice(slice);
                if let Some(&v) = s.last() { acc += v as f64; }
            }
            Kind::F32 => {
                let s: &[f32] = bytemuck::cast_slice(slice);
                if let Some(&v) = s.last() { acc += v as f64; }
            }
            Kind::Vec3 => {
                let s: &[[f32; 3]] = bytemuck::cast_slice(slice);
                if let Some(&v) = s.last() { acc += v[0] as f64; }
            }
            Kind::Vec4 | Kind::Turn => {
                let s: &[[f32; 4]] = bytemuck::cast_slice(slice);
                if let Some(&v) = s.last() { acc += v[3] as f64; }
            }
        }
    }
    (hdr.rows as usize, acc)
}

/// Fast column replacement in .rtab: copies unchanged columns as raw bytes without re-hashing them!
fn rtab_replace_one_col_bytes(bytes: &[u8], col_name: &str, new_col: &Column) -> Vec<u8> {
    let hdr_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
    let hdr_bytes = &bytes[RTAB_HEADER_START..RTAB_HEADER_START + hdr_len];
    let mut hdr: RtabHeader = serde_json::from_slice(hdr_bytes).unwrap();
    let data_start = align16(RTAB_HEADER_START + hdr_len);
    let old_data = &bytes[data_start..];
    let mut new_data = old_data.to_vec();
    for c in &mut hdr.columns {
        if c.name.as_str() == col_name {
            let nb = new_col.bytes();
            let start = c.offset as usize;
            assert_eq!(nb.len(), hdr.rows as usize * c.kind.bytes());
            new_data[start..start + nb.len()].copy_from_slice(nb);
            c.sha256 = Digest::of(nb);
        }
    }
    hdr.data_sha256 = Digest::of(&new_data);
    let new_hdr_bytes = serde_json::to_vec(&hdr).unwrap();
    let new_hdr_digest = Digest::of(&new_hdr_bytes);
    let new_data_start = align16(RTAB_HEADER_START + new_hdr_bytes.len());
    let mut out = Vec::with_capacity(new_data_start + new_data.len());
    out.extend_from_slice(RTAB_MAGIC);
    out.extend_from_slice(&(new_hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&new_hdr_digest.0);
    out.extend_from_slice(&new_hdr_bytes);
    out.resize(new_data_start, 0);
    out.extend_from_slice(&new_data);
    out
}

// ============================================================================
// Format 2b: .rtab + zstd
// ============================================================================
#[cfg(feature = "fmt-zstd")]
fn write_rtab_zstd(tf: &TableFile) -> Vec<u8> {
    let rows = tf.columns.rows() as u64;
    let mut cols_info = Vec::with_capacity(tf.columns.columns.len());
    let mut data = Vec::new();
    for (name, col) in &tf.columns.columns {
        let pad = align16(data.len()) - data.len();
        data.resize(data.len() + pad, 0);
        let offset = data.len() as u64;
        let b = col.bytes();
        let sha256 = Digest::of(b);
        data.extend_from_slice(b);
        cols_info.push(RtabColInfo {
            name: name.clone(),
            kind: col.kind(),
            offset,
            sha256,
        });
    }
    let data_sha256 = Digest::of(&data);
    let comp = zstd::bulk::compress(&data, 3).unwrap();
    let hdr = RtabHeader {
        schema: "rendom.table/2+zstd".into(),
        maker: tf.maker.clone(),
        rows,
        columns: cols_info,
        data_sha256,
    };
    let hdr_bytes = serde_json::to_vec(&hdr).unwrap();
    let hdr_digest = Digest::of(&hdr_bytes);
    let mut out = Vec::with_capacity(RTAB_HEADER_START + hdr_bytes.len() + comp.len());
    out.extend_from_slice(b"RNDMTABZ");
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hdr_digest.0);
    out.extend_from_slice(&hdr_bytes);
    out.extend_from_slice(&comp);
    out
}

#[cfg(feature = "fmt-zstd")]
fn read_rtab_zstd_bytes(bytes: &[u8]) -> TableFile {
    assert!(bytes.len() >= RTAB_HEADER_START && &bytes[..8] == b"RNDMTABZ");
    let hdr_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
    let hdr_bytes = &bytes[RTAB_HEADER_START..RTAB_HEADER_START + hdr_len];
    assert_eq!(Digest::of(hdr_bytes).0, bytes[16..48]);
    let hdr: RtabHeader = serde_json::from_slice(hdr_bytes).unwrap();
    let comp = &bytes[RTAB_HEADER_START + hdr_len..];
    let data = zstd::stream::decode_all(Cursor::new(comp)).unwrap();
    assert_eq!(Digest::of(&data), hdr.data_sha256);
    let mut table = Table::default();
    for c in &hdr.columns {
        let len = hdr.rows as usize * c.kind.bytes();
        let start = c.offset as usize;
        let col = Column::from_bytes(c.kind, &data[start..start + len]).unwrap();
        table.columns.insert(c.name.clone(), col);
    }
    validate_table(&table);
    TableFile {
        schema: hdr.schema,
        maker: hdr.maker,
        columns: table,
        shapes: Vec::new(),
    }
}

// ============================================================================
// Format 3: npy/npz
// ============================================================================
#[cfg(feature = "fmt-npy")]
mod fmt_npy {
    use super::*;
    use npyz::{DType, NpyFile, WriteOptions, WriterBuilder};
    use zip::write::SimpleFileOptions;
    use zip::{CompressionMethod, ZipArchive, ZipWriter};

    #[derive(Serialize, Deserialize)]
    struct NpzMeta {
        schema: String,
        maker: TableMaker,
        kinds: BTreeMap<String, Kind>,
    }

    pub fn write_npz(tf: &TableFile, compress: bool) -> Vec<u8> {
        let mut buf = Cursor::new(Vec::new());
        let mut zw = ZipWriter::new(&mut buf);
        let method = if compress {
            CompressionMethod::Deflated
        } else {
            CompressionMethod::Stored
        };
        let opts = SimpleFileOptions::default().compression_method(method);
        let mut kinds = BTreeMap::new();
        for (name, col) in &tf.columns.columns {
            kinds.insert(name.as_str().to_owned(), col.kind());
        }
        let meta = NpzMeta {
            schema: tf.schema.clone(),
            maker: tf.maker.clone(),
            kinds,
        };
        zw.start_file("meta.json", opts).unwrap();
        zw.write_all(&serde_json::to_vec(&meta).unwrap()).unwrap();

        let rows = tf.columns.rows() as u64;
        for (name, col) in &tf.columns.columns {
            zw.start_file(format!("{name}.npy"), opts).unwrap();
            let mut npy_buf = Vec::new();
            match col {
                Column::U32(v) => {
                    let mut w = WriteOptions::<u32>::new()
                        .default_dtype()
                        .shape(&[rows])
                        .writer(&mut npy_buf)
                        .begin_nd()
                        .unwrap();
                    w.extend(v.iter().copied()).unwrap();
                    w.finish().unwrap();
                }
                Column::I32(v) => {
                    let mut w = WriteOptions::<i32>::new()
                        .default_dtype()
                        .shape(&[rows])
                        .writer(&mut npy_buf)
                        .begin_nd()
                        .unwrap();
                    w.extend(v.iter().copied()).unwrap();
                    w.finish().unwrap();
                }
                Column::F32(v) => {
                    let mut w = WriteOptions::<f32>::new()
                        .default_dtype()
                        .shape(&[rows])
                        .writer(&mut npy_buf)
                        .begin_nd()
                        .unwrap();
                    w.extend(v.iter().copied()).unwrap();
                    w.finish().unwrap();
                }
                Column::Vec3(v) => {
                    let mut w = WriteOptions::<f32>::new()
                        .dtype(DType::Plain("<f4".parse().unwrap()))
                        .shape(&[rows, 3])
                        .writer(&mut npy_buf)
                        .begin_nd()
                        .unwrap();
                    let flat: &[f32] = bytemuck::cast_slice(v);
                    w.extend(flat.iter().copied()).unwrap();
                    w.finish().unwrap();
                }
                Column::Vec4(v) | Column::Turn(v) => {
                    let mut w = WriteOptions::<f32>::new()
                        .dtype(DType::Plain("<f4".parse().unwrap()))
                        .shape(&[rows, 4])
                        .writer(&mut npy_buf)
                        .begin_nd()
                        .unwrap();
                    let flat: &[f32] = bytemuck::cast_slice(v);
                    w.extend(flat.iter().copied()).unwrap();
                    w.finish().unwrap();
                }
            }
            zw.write_all(&npy_buf).unwrap();
        }
        zw.finish().unwrap();
        buf.into_inner()
    }

    pub fn read_npz_bytes(bytes: &[u8]) -> TableFile {
        let _d = Digest::of(bytes);
        let mut za = ZipArchive::new(Cursor::new(bytes)).unwrap();
        let meta: NpzMeta = {
            let mut f = za.by_name("meta.json").unwrap();
            let mut mbytes = Vec::new();
            f.read_to_end(&mut mbytes).unwrap();
            serde_json::from_slice(&mbytes).unwrap()
        };
        let mut table = Table::default();
        for (name, kind) in &meta.kinds {
            let mut f = za.by_name(&format!("{name}.npy")).unwrap();
            let mut entry = Vec::with_capacity(f.size() as usize);
            f.read_to_end(&mut entry).unwrap();
            let npy = NpyFile::new(Cursor::new(&entry)).unwrap();
            let col = match kind {
                Kind::U32 => Column::U32(npy.into_vec::<u32>().unwrap()),
                Kind::I32 => Column::I32(npy.into_vec::<i32>().unwrap()),
                Kind::F32 => Column::F32(npy.into_vec::<f32>().unwrap()),
                Kind::Vec3 => {
                    let v = npy.into_vec::<f32>().unwrap();
                    Column::from_bytes(Kind::Vec3, bytemuck::cast_slice(&v)).unwrap()
                }
                Kind::Vec4 => {
                    let v = npy.into_vec::<f32>().unwrap();
                    Column::from_bytes(Kind::Vec4, bytemuck::cast_slice(&v)).unwrap()
                }
                Kind::Turn => {
                    let v = npy.into_vec::<f32>().unwrap();
                    Column::from_bytes(Kind::Turn, bytemuck::cast_slice(&v)).unwrap()
                }
            };
            table.columns.insert(Name::new(name).unwrap(), col);
        }
        validate_table(&table);
        TableFile {
            schema: meta.schema,
            maker: meta.maker,
            columns: table,
            shapes: Vec::new(),
        }
    }
}

// ============================================================================
// Format 4 & 5: Arrow IPC (Feather v2) & Parquet
// ============================================================================
#[cfg(feature = "fmt-arrow")]
mod fmt_arrow {
    use super::*;
    use arrow_array::{
        Array, ArrayRef, FixedSizeListArray, Float32Array, Int32Array, RecordBatch, UInt32Array,
    };
    use arrow_ipc::reader::FileReader;
    use arrow_ipc::writer::FileWriter;
    use arrow_schema::{DataType, Field, Schema};
    use std::collections::HashMap;
    use std::sync::Arc;

    pub fn to_record_batch(tf: &TableFile) -> RecordBatch {
        let mut fields = Vec::with_capacity(tf.columns.columns.len());
        let mut arrays: Vec<ArrayRef> = Vec::with_capacity(tf.columns.columns.len());
        let mut meta = HashMap::new();
        meta.insert("schema".into(), tf.schema.clone());
        meta.insert("maker".into(), serde_json::to_string(&tf.maker).unwrap());
        let mut kinds = BTreeMap::new();

        for (name, col) in &tf.columns.columns {
            kinds.insert(name.as_str().to_owned(), col.kind());
            match col {
                Column::U32(v) => {
                    fields.push(Field::new(name.as_str(), DataType::UInt32, false));
                    arrays.push(Arc::new(UInt32Array::from(v.clone())));
                }
                Column::I32(v) => {
                    fields.push(Field::new(name.as_str(), DataType::Int32, false));
                    arrays.push(Arc::new(Int32Array::from(v.clone())));
                }
                Column::F32(v) => {
                    fields.push(Field::new(name.as_str(), DataType::Float32, false));
                    arrays.push(Arc::new(Float32Array::from(v.clone())));
                }
                Column::Vec3(v) => {
                    let flat: &[f32] = bytemuck::cast_slice(v);
                    let child = Arc::new(Field::new("item", DataType::Float32, false));
                    fields.push(Field::new(
                        name.as_str(),
                        DataType::FixedSizeList(child.clone(), 3),
                        false,
                    ));
                    let values = Arc::new(Float32Array::from(flat.to_vec()));
                    arrays.push(Arc::new(FixedSizeListArray::new(child, 3, values, None)));
                }
                Column::Vec4(v) | Column::Turn(v) => {
                    let flat: &[f32] = bytemuck::cast_slice(v);
                    let child = Arc::new(Field::new("item", DataType::Float32, false));
                    fields.push(Field::new(
                        name.as_str(),
                        DataType::FixedSizeList(child.clone(), 4),
                        false,
                    ));
                    let values = Arc::new(Float32Array::from(flat.to_vec()));
                    arrays.push(Arc::new(FixedSizeListArray::new(child, 4, values, None)));
                }
            }
        }
        meta.insert("kinds".into(), serde_json::to_string(&kinds).unwrap());
        let schema = Arc::new(Schema::new_with_metadata(fields, meta));
        RecordBatch::try_new(schema, arrays).unwrap()
    }

    pub fn from_record_batch(batch: &RecordBatch) -> TableFile {
        let meta = batch.schema_ref().metadata();
        let schema = meta["schema"].clone();
        let maker: TableMaker = serde_json::from_str(&meta["maker"]).unwrap();
        let kinds: BTreeMap<String, Kind> = serde_json::from_str(&meta["kinds"]).unwrap();
        let mut table = Table::default();
        for (i, field) in batch.schema_ref().fields().iter().enumerate() {
            let name = field.name();
            let kind = kinds[name];
            let arr = batch.column(i);
            let col = match kind {
                Kind::U32 => {
                    let a = arr.as_any().downcast_ref::<UInt32Array>().unwrap();
                    Column::U32(a.values().to_vec())
                }
                Kind::I32 => {
                    let a = arr.as_any().downcast_ref::<Int32Array>().unwrap();
                    Column::I32(a.values().to_vec())
                }
                Kind::F32 => {
                    let a = arr.as_any().downcast_ref::<Float32Array>().unwrap();
                    Column::F32(a.values().to_vec())
                }
                Kind::Vec3 => {
                    let a = arr.as_any().downcast_ref::<FixedSizeListArray>().unwrap();
                    let f = a.values().as_any().downcast_ref::<Float32Array>().unwrap();
                    Column::from_bytes(Kind::Vec3, bytemuck::cast_slice(f.values().as_ref()))
                        .unwrap()
                }
                Kind::Vec4 => {
                    let a = arr.as_any().downcast_ref::<FixedSizeListArray>().unwrap();
                    let f = a.values().as_any().downcast_ref::<Float32Array>().unwrap();
                    Column::from_bytes(Kind::Vec4, bytemuck::cast_slice(f.values().as_ref()))
                        .unwrap()
                }
                Kind::Turn => {
                    let a = arr.as_any().downcast_ref::<FixedSizeListArray>().unwrap();
                    let f = a.values().as_any().downcast_ref::<Float32Array>().unwrap();
                    Column::from_bytes(Kind::Turn, bytemuck::cast_slice(f.values().as_ref()))
                        .unwrap()
                }
            };
            table.columns.insert(Name::new(name).unwrap(), col);
        }
        validate_table(&table);
        TableFile {
            schema,
            maker,
            columns: table,
            shapes: Vec::new(),
        }
    }

    pub fn write_arrow_ipc(tf: &TableFile) -> Vec<u8> {
        let batch = to_record_batch(tf);
        let mut out = Vec::new();
        {
            let mut w = FileWriter::try_new(&mut out, &batch.schema()).unwrap();
            w.write(&batch).unwrap();
            w.finish().unwrap();
        }
        out
    }

    pub fn read_arrow_ipc_bytes(bytes: &[u8]) -> TableFile {
        let _d = Digest::of(bytes);
        let mut reader = FileReader::try_new(Cursor::new(bytes), None).unwrap();
        let batch = reader.next().unwrap().unwrap();
        from_record_batch(&batch)
    }

    /// Zero-copy Arrow IPC read via Buffer wrapping Mmap (no column memcpy).
    pub fn read_arrow_ipc_mmap_zerocopy(path: &Path, verify_sha: bool) -> (usize, f64) {
        let f = File::open(path).unwrap();
        let mmap = unsafe { Mmap::map(&f).unwrap() };
        if verify_sha {
            let _d = Digest::of(&mmap);
        }
        let buf = unsafe {
            arrow_buffer::Buffer::from_custom_allocation(
                std::ptr::NonNull::new(mmap.as_ptr() as *mut u8).unwrap(),
                mmap.len(),
                Arc::new(mmap),
            )
        };
        let mut acc = 0.0_f64;
        let ftr_len = u32::from_le_bytes(buf[buf.len() - 10..buf.len() - 6].try_into().unwrap()) as usize;
        let footer = arrow_ipc::root_as_footer(&buf[buf.len() - 10 - ftr_len..buf.len() - 10]).unwrap();
        let schema = Arc::new(arrow_ipc::convert::try_fb_to_schema(footer.schema().unwrap()).unwrap());
        let dec = arrow_ipc::reader::FileDecoder::new(schema, footer.version());
        let block = footer.recordBatches().unwrap().get(0);
        let start = block.offset() as usize;
        let end = start + block.metaDataLength() as usize + block.bodyLength() as usize;
        let batch = dec.read_record_batch(block, &buf.slice_with_length(start, end - start)).unwrap().unwrap();
        for i in 0..batch.num_columns() {
            let arr = batch.column(i);
            if let Some(a) = arr.as_any().downcast_ref::<UInt32Array>() {
                if !a.is_empty() { acc += a.value(a.len() - 1) as f64; }
            } else if let Some(a) = arr.as_any().downcast_ref::<FixedSizeListArray>() {
                let fa = a.values().as_any().downcast_ref::<Float32Array>().unwrap();
                if !fa.is_empty() { acc += fa.value(fa.len() - 1) as f64; }
            }
        }
        (batch.num_rows(), acc)
    }

    #[cfg(feature = "fmt-parquet")]
    pub fn write_parquet(tf: &TableFile, zstd: bool) -> Vec<u8> {
        use parquet::arrow::ArrowWriter;
        use parquet::basic::{Compression, ZstdLevel};
        use parquet::file::metadata::KeyValue;
        use parquet::file::properties::WriterProperties;

        let batch = to_record_batch(tf);
        let comp = if zstd {
            Compression::ZSTD(ZstdLevel::try_new(3).unwrap())
        } else {
            Compression::SNAPPY
        };
        let kv: Vec<KeyValue> = batch
            .schema_ref()
            .metadata()
            .iter()
            .map(|(k, v)| KeyValue::new(k.clone(), v.clone()))
            .collect();
        let props = WriterProperties::builder()
            .set_compression(comp)
            .set_key_value_metadata(Some(kv))
            .build();
        let mut out = Vec::new();
        {
            let mut w = ArrowWriter::try_new(&mut out, batch.schema(), Some(props)).unwrap();
            w.write(&batch).unwrap();
            w.close().unwrap();
        }
        out
    }

    #[cfg(feature = "fmt-parquet")]
    pub fn read_parquet_bytes(bytes: &[u8]) -> TableFile {
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
        let _d = Digest::of(bytes);
        let builder = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::copy_from_slice(bytes))
            .unwrap();
        let mut meta = HashMap::new();
        if let Some(kvs) = builder.metadata().file_metadata().key_value_metadata() {
            for kv in kvs {
                if let Some(val) = &kv.value {
                    meta.insert(kv.key.clone(), val.clone());
                }
            }
        }
        let num_rows = builder.metadata().file_metadata().num_rows() as usize;
        let mut reader = builder.with_batch_size(num_rows.max(1)).build().unwrap();
        let batch = reader.next().unwrap().unwrap();
        let schema_with_meta = Arc::new(Schema::new_with_metadata(
            batch.schema_ref().fields().clone(),
            meta,
        ));
        let batch = RecordBatch::try_new(schema_with_meta, batch.columns().to_vec()).unwrap();
        from_record_batch(&batch)
    }
}

// ============================================================================
// Format 6: glTF 2.0 accessors (.glb)
// ============================================================================
#[cfg(feature = "fmt-gltf")]
mod fmt_gltf {
    use super::*;
    use gltf::Glb;
    use gltf_json::accessor::{ComponentType, GenericComponentType, Type as AccType};
    use gltf_json::validation::Checked::Valid;
    use gltf_json::validation::USize64;

    #[derive(Serialize, Deserialize)]
    struct GlbExtras {
        schema: String,
        maker: TableMaker,
        kinds: BTreeMap<String, Kind>,
    }

    pub fn write_glb(tf: &TableFile) -> Vec<u8> {
        let mut bin = Vec::new();
        let mut buffer_views = Vec::new();
        let mut accessors = Vec::new();
        let mut kinds = BTreeMap::new();
        let rows = tf.columns.rows();

        for (idx, (name, col)) in tf.columns.columns.iter().enumerate() {
            kinds.insert(name.as_str().to_owned(), col.kind());
            let pad = align16(bin.len()) - bin.len();
            bin.resize(bin.len() + pad, 0);
            let offset = bin.len();
            let b = col.bytes();
            bin.extend_from_slice(b);

            buffer_views.push(gltf_json::buffer::View {
                buffer: gltf_json::Index::new(0),
                byte_length: USize64(b.len() as u64),
                byte_offset: Some(USize64(offset as u64)),
                byte_stride: None,
                name: Some(name.as_str().to_owned()),
                target: None,
                extensions: None,
                extras: Default::default(),
            });

            let (comp_ty, acc_ty) = match col.kind() {
                Kind::U32 => (ComponentType::U32, AccType::Scalar),
                // glTF 2.0 has no I32 accessor component type; store signed ticks as U32 raw bits + tag in extras
                Kind::I32 => (ComponentType::U32, AccType::Scalar),
                Kind::F32 => (ComponentType::F32, AccType::Scalar),
                Kind::Vec3 => (ComponentType::F32, AccType::Vec3),
                Kind::Vec4 | Kind::Turn => (ComponentType::F32, AccType::Vec4),
            };
            accessors.push(gltf_json::Accessor {
                buffer_view: Some(gltf_json::Index::new(idx as u32)),
                byte_offset: Some(USize64(0)),
                count: USize64(rows as u64),
                component_type: Valid(GenericComponentType(comp_ty)),
                extensions: None,
                extras: Default::default(),
                type_: Valid(acc_ty),
                min: None,
                max: None,
                name: Some(name.as_str().to_owned()),
                normalized: false,
                sparse: None,
            });
        }
        let bin_pad = (4 - (bin.len() % 4)) % 4;
        bin.resize(bin.len() + bin_pad, 0);

        let extras_raw = serde_json::value::RawValue::from_string(
            serde_json::to_string(&GlbExtras {
                schema: tf.schema.clone(),
                maker: tf.maker.clone(),
                kinds,
            })
            .unwrap(),
        )
        .unwrap();

        let root = gltf_json::Root {
            asset: gltf_json::Asset {
                version: "2.0".into(),
                generator: Some("rendom".into()),
                extras: Some(extras_raw),
                ..Default::default()
            },
            buffers: vec![gltf_json::Buffer {
                byte_length: USize64(bin.len() as u64),
                name: None,
                uri: None,
                extensions: None,
                extras: Default::default(),
            }],
            buffer_views,
            accessors,
            ..Default::default()
        };
        let mut json_bytes = serde_json::to_vec(&root).unwrap();
        let jpad = (4 - (json_bytes.len() % 4)) % 4;
        json_bytes.resize(json_bytes.len() + jpad, b' ');

        let glb = Glb {
            header: gltf::binary::Header {
                magic: *b"glTF",
                version: 2,
                length: (12 + 8 + json_bytes.len() + 8 + bin.len()) as u32,
            },
            json: std::borrow::Cow::Owned(json_bytes),
            bin: Some(std::borrow::Cow::Owned(bin)),
        };
        glb.to_vec().unwrap()
    }

    pub fn read_glb_bytes(bytes: &[u8]) -> TableFile {
        let _d = Digest::of(bytes);
        let glb = Glb::from_slice(bytes).unwrap();
        let root: gltf_json::Root = serde_json::from_slice(&glb.json).unwrap();
        let extras: GlbExtras =
            serde_json::from_str(root.asset.extras.as_ref().unwrap().get()).unwrap();
        let bin = glb.bin.as_ref().unwrap();
        let mut table = Table::default();
        for acc in &root.accessors {
            let name = acc.name.as_deref().unwrap();
            let kind = extras.kinds[name];
            let bv = &root.buffer_views[acc.buffer_view.unwrap().value()];
            let start = bv.byte_offset.unwrap_or(USize64(0)).0 as usize;
            let len = bv.byte_length.0 as usize;
            let col = Column::from_bytes(kind, &bin[start..start + len]).unwrap();
            table.columns.insert(Name::new(name).unwrap(), col);
        }
        validate_table(&table);
        TableFile {
            schema: extras.schema,
            maker: extras.maker,
            columns: table,
            shapes: Vec::new(),
        }
    }

    pub fn read_glb_mmap_zerocopy(path: &Path, verify_sha: bool) -> (usize, f64) {
        let f = File::open(path).unwrap();
        let mmap = unsafe { Mmap::map(&f).unwrap() };
        if verify_sha {
            let _d = Digest::of(&mmap);
        }
        let glb = Glb::from_slice(&mmap).unwrap();
        let root: gltf_json::Root = serde_json::from_slice(&glb.json).unwrap();
        let extras: GlbExtras =
            serde_json::from_str(root.asset.extras.as_ref().unwrap().get()).unwrap();
        let bin = glb.bin.as_ref().unwrap();
        let mut acc_val = 0.0_f64;
        let rows = root.accessors.first().map_or(0, |a| a.count.0 as usize);
        for acc in &root.accessors {
            let name = acc.name.as_deref().unwrap();
            let kind = extras.kinds[name];
            let bv = &root.buffer_views[acc.buffer_view.unwrap().value()];
            let start = bv.byte_offset.unwrap_or(USize64(0)).0 as usize;
            let len = bv.byte_length.0 as usize;
            let slice = &bin[start..start + len];
            // GLB chunks are 4-byte aligned, valid for bytemuck &[u32]/&[f32]/&[[f32;3]]/&[[f32;4]]
            match kind {
                Kind::U32 => {
                    let s: &[u32] = bytemuck::cast_slice(slice);
                    if let Some(&v) = s.last() { acc_val += v as f64; }
                }
                Kind::I32 => {
                    let s: &[i32] = bytemuck::cast_slice(slice);
                    if let Some(&v) = s.last() { acc_val += v as f64; }
                }
                Kind::F32 => {
                    let s: &[f32] = bytemuck::cast_slice(slice);
                    if let Some(&v) = s.last() { acc_val += v as f64; }
                }
                Kind::Vec3 => {
                    let s: &[[f32; 3]] = bytemuck::cast_slice(slice);
                    if let Some(&v) = s.last() { acc_val += v[0] as f64; }
                }
                Kind::Vec4 | Kind::Turn => {
                    let s: &[[f32; 4]] = bytemuck::cast_slice(slice);
                    if let Some(&v) = s.last() { acc_val += v[3] as f64; }
                }
            }
        }
        (rows, acc_val)
    }
}

// ============================================================================
// Format 7: FlatBuffers (.fb)
// Schema (equivalent .fbs):
//   table Col { name: string; kind: ubyte; data: [ubyte]; }
//   table RTable { schema: string; maker_json: string; rows: uint64; columns: [Col]; }
//   root_type RTable;
// ============================================================================
#[cfg(feature = "fmt-flatbuffers")]
mod fmt_fb {
    use super::*;
    use flatbuffers::{FlatBufferBuilder, ForwardsUOffset, Table as FbTable, Vector, WIPOffset};

    fn kind_to_u8(k: Kind) -> u8 {
        match k {
            Kind::U32 => 0,
            Kind::I32 => 1,
            Kind::F32 => 2,
            Kind::Vec3 => 3,
            Kind::Vec4 => 4,
            Kind::Turn => 5,
        }
    }
    fn u8_to_kind(b: u8) -> Kind {
        match b {
            0 => Kind::U32,
            1 => Kind::I32,
            2 => Kind::F32,
            3 => Kind::Vec3,
            4 => Kind::Vec4,
            5 => Kind::Turn,
            _ => panic!("bad kind {b}"),
        }
    }

    pub fn write_fb(tf: &TableFile) -> Vec<u8> {
        let mut b = FlatBufferBuilder::with_capacity(
            tf.columns.columns.values().map(|c| c.bytes().len()).sum::<usize>() + 4096,
        );
        let mut col_offsets: Vec<WIPOffset<flatbuffers::TableFinishedWIPOffset>> =
            Vec::with_capacity(tf.columns.columns.len());
        for (name, col) in &tf.columns.columns {
            let name_off = b.create_string(name.as_str());
            let raw = col.bytes();
            let data_off = b.create_vector(raw);
            let start = b.start_table();
            b.push_slot_always::<WIPOffset<&str>>(4, name_off);
            b.push_slot::<u8>(6, kind_to_u8(col.kind()), 0);
            b.push_slot_always::<WIPOffset<Vector<'_, u8>>>(8, data_off);
            let col_tbl = b.end_table(start);
            col_offsets.push(col_tbl);
        }
        let cols_vec = b.create_vector(&col_offsets);
        let schema_off = b.create_string(&tf.schema);
        let maker_off = b.create_string(&serde_json::to_string(&tf.maker).unwrap());
        let rows = tf.columns.rows() as u64;

        let root_start = b.start_table();
        b.push_slot_always::<WIPOffset<&str>>(4, schema_off);
        b.push_slot_always::<WIPOffset<&str>>(6, maker_off);
        b.push_slot::<u64>(8, rows, 0);
        b.push_slot_always::<WIPOffset<Vector<'_, ForwardsUOffset<flatbuffers::TableFinishedWIPOffset>>>>(10, cols_vec);
        let root = b.end_table(root_start);
        b.finish(root, Some("RTAB"));
        b.finished_data().to_vec()
    }

    pub fn read_fb_bytes(bytes: &[u8]) -> TableFile {
        let _d = Digest::of(bytes);
        let root = unsafe { flatbuffers::root_unchecked::<FbTable<'_>>(bytes) };
        let schema = unsafe { root.get::<ForwardsUOffset<&str>>(4, None) }
            .unwrap()
            .to_owned();
        let maker_json = unsafe { root.get::<ForwardsUOffset<&str>>(6, None) }.unwrap();
        let maker: TableMaker = serde_json::from_str(maker_json).unwrap();
        let _rows = unsafe { root.get::<u64>(8, Some(0)) }.unwrap();
        let cols = unsafe {
            root.get::<ForwardsUOffset<Vector<'_, ForwardsUOffset<FbTable<'_>>>>>(10, None)
        }
        .unwrap();
        let mut table = Table::default();
        for i in 0..cols.len() {
            let ct = cols.get(i);
            let name = unsafe { ct.get::<ForwardsUOffset<&str>>(4, None) }.unwrap();
            let kind = u8_to_kind(unsafe { ct.get::<u8>(6, Some(0)) }.unwrap());
            let data = unsafe { ct.get::<ForwardsUOffset<Vector<'_, u8>>>(8, None) }.unwrap();
            let col = Column::from_bytes(kind, data.bytes()).unwrap();
            table.columns.insert(Name::new(name).unwrap(), col);
        }
        validate_table(&table);
        TableFile {
            schema,
            maker,
            columns: table,
            shapes: Vec::new(),
        }
    }

    pub fn read_fb_mmap_zerocopy(path: &Path, verify_sha: bool) -> (usize, f64) {
        let f = File::open(path).unwrap();
        let mmap = unsafe { Mmap::map(&f).unwrap() };
        if verify_sha {
            let _d = Digest::of(&mmap);
        }
        let root = unsafe { flatbuffers::root_unchecked::<FbTable<'_>>(&mmap) };
        let rows = unsafe { root.get::<u64>(8, Some(0)) }.unwrap() as usize;
        let cols = unsafe {
            root.get::<ForwardsUOffset<Vector<'_, ForwardsUOffset<FbTable<'_>>>>>(10, None)
        }
        .unwrap();
        let mut acc = 0.0_f64;
        for i in 0..cols.len() {
            let ct = cols.get(i);
            let kind = u8_to_kind(unsafe { ct.get::<u8>(6, Some(0)) }.unwrap());
            let data = unsafe { ct.get::<ForwardsUOffset<Vector<'_, u8>>>(8, None) }
                .unwrap()
                .bytes();
            // Note: ubyte vector in FlatBuffers is only guaranteed 1-byte aligned unless force_align is used,
            // so safe zero-copy reads must check alignment or use unaligned pod read on tail element.
            if !data.is_empty() {
                match kind {
                    Kind::U32 => {
                        let v: u32 = bytemuck::pod_read_unaligned(&data[data.len() - 4..]);
                        acc += v as f64;
                    }
                    Kind::I32 => {
                        let v: i32 = bytemuck::pod_read_unaligned(&data[data.len() - 4..]);
                        acc += v as f64;
                    }
                    Kind::F32 | Kind::Vec3 | Kind::Vec4 | Kind::Turn => {
                        let v: f32 = bytemuck::pod_read_unaligned(&data[data.len() - 4..]);
                        acc += v as f64;
                    }
                }
            }
        }
        (rows, acc)
    }
}

// ============================================================================
// Format 8: OpenUSD Crate (.usdc) via pure-Rust openusd 0.9.0
// ============================================================================
#[cfg(feature = "fmt-usd")]
mod fmt_usd {
    use super::*;
    use openusd::gf::{Quatf, Vec3f, Vec4f};
    use openusd::sdf::{AbstractData, Data, Path as SdfPath, SpecType};
    use openusd::usdc::{CrateData, CrateWriter};
    use openusd::vt::Value;

    pub fn write_usdc(tf: &TableFile) -> Vec<u8> {
        let mut data = Data::new();
        let root = SdfPath::abs_root();
        data.create_spec(root.clone(), SpecType::PseudoRoot);
        let prim = SdfPath::new("/Table").unwrap();
        data.create_spec(prim.clone(), SpecType::Prim);
        data.set_field(&prim, "schema", Value::String(tf.schema.clone()));
        data.set_field(
            &prim,
            "maker",
            Value::String(serde_json::to_string(&tf.maker).unwrap()),
        );
        let col_names: Vec<String> = tf.columns.columns.keys().map(|k| k.as_str().to_owned()).collect();
        data.set_field(&prim, "col_names", Value::StringVec(col_names));

        for (name, col) in &tf.columns.columns {
            let attr = SdfPath::new(&format!("/Table.{name}")).unwrap();
            data.create_spec(attr.clone(), SpecType::Attribute);
            let val = match col {
                Column::U32(v) => Value::UintVec(v.clone()),
                Column::I32(v) => Value::IntVec(v.clone()),
                Column::F32(v) => Value::FloatVec(v.clone()),
                Column::Vec3(v) => {
                    Value::Vec3fVec(v.iter().map(|&p| Vec3f::from(p)).collect())
                }
                Column::Vec4(v) => {
                    Value::Vec4fVec(v.iter().map(|&p| Vec4f::from(p)).collect())
                }
                Column::Turn(v) => Value::QuatfVec(
                    v.iter()
                        .map(|&[x, y, z, w]| Quatf { w, x, y, z })
                        .collect(),
                ),
            };
            data.set_field(&attr, "default", val);
        }

        let mut cursor = Cursor::new(Vec::new());
        CrateWriter::write(&data, &mut cursor).unwrap();
        cursor.into_inner()
    }

    pub fn read_usdc_bytes(bytes: &[u8]) -> TableFile {
        let _d = Digest::of(bytes);
        let cd = CrateData::open(bytes.to_vec(), true).unwrap();
        let prim = SdfPath::new("/Table").unwrap();
        let schema = match cd.field(&prim, "schema").unwrap().as_ref() {
            Value::String(s) => s.clone(),
            _ => panic!("bad schema"),
        };
        let maker: TableMaker = match cd.field(&prim, "maker").unwrap().as_ref() {
            Value::String(s) => serde_json::from_str(s).unwrap(),
            _ => panic!("bad maker"),
        };
        let col_names = match cd.field(&prim, "col_names").unwrap().as_ref() {
            Value::StringVec(v) => v.clone(),
            _ => panic!("bad col_names"),
        };
        let mut table = Table::default();
        for name in &col_names {
            let attr = SdfPath::new(&format!("/Table.{name}")).unwrap();
            let val = cd.field(&attr, "default").unwrap();
            let col = match val.as_ref() {
                Value::UintVec(v) => Column::U32(v.clone()),
                Value::IntVec(v) => Column::I32(v.clone()),
                Value::FloatVec(v) => Column::F32(v.clone()),
                Value::Vec3fVec(v) => {
                    Column::Vec3(v.iter().map(|p| [p.x, p.y, p.z]).collect())
                }
                Value::Vec4fVec(v) => {
                    Column::Vec4(v.iter().map(|p| [p.x, p.y, p.z, p.w]).collect())
                }
                Value::QuatfVec(v) => {
                    Column::Turn(v.iter().map(|q| [q.x, q.y, q.z, q.w]).collect())
                }
                other => panic!("unexpected USD value on {name}: {other:?}"),
            };
            table.columns.insert(Name::new(name).unwrap(), col);
        }
        validate_table(&table);
        TableFile {
            schema,
            maker,
            columns: table,
            shapes: Vec::new(),
        }
    }
}

// ============================================================================
// Scene breakdown (CPU part of `rendom frame` on beat12)
// ============================================================================
fn run_scene_breakdown(beat_dir: &Path) -> serde_json::Value {
    let scene_path = beat_dir.join("beat12.scene.json");
    let time_path = beat_dir.join("time.json");

    // 1. Current Scene::load_file (warm)
    for _ in 0..2 {
        let _ = Scene::load_file(&scene_path).unwrap();
    }
    let mut load_warm = Vec::new();
    let mut loaded_scene = None;
    for _ in 0..10 {
        let t0 = Instant::now();
        let s = Scene::load_file(&scene_path).unwrap();
        load_warm.push(t0.elapsed().as_secs_f64() * 1e3);
        loaded_scene = Some(s);
    }
    let scene = loaded_scene.unwrap();

    // 2. Step-by-step internal breakdown of Scene::load_file on beat12
    let tables = load_beat12_tables(beat_dir);
    let paths: Vec<PathBuf> = tables.iter().map(|t| t.json_path.clone()).collect();

    let mut t_fs_cold = Vec::new();
    for _ in 0..COLD_ITERS {
        let t0 = Instant::now();
        let mut tot = 0usize;
        for p in &paths {
            tot += read_file_cold(p).len();
        }
        std::hint::black_box(tot);
        t_fs_cold.push(t0.elapsed().as_secs_f64() * 1e3);
    }

    let mut raw_texts: Vec<String> = Vec::new();
    let mut t_fs_warm = Vec::new();
    for _ in 0..10 {
        let t0 = Instant::now();
        raw_texts = paths.iter().map(|p| fs::read_to_string(p).unwrap()).collect();
        t_fs_warm.push(t0.elapsed().as_secs_f64() * 1e3);
    }

    let mut t_sha = Vec::new();
    for _ in 0..10 {
        let t0 = Instant::now();
        for txt in &raw_texts {
            std::hint::black_box(Digest::of(txt.as_bytes()));
        }
        t_sha.push(t0.elapsed().as_secs_f64() * 1e3);
    }

    let mut t_serde_direct = Vec::new();
    let mut parsed_tfs = Vec::new();
    for _ in 0..10 {
        let t0 = Instant::now();
        parsed_tfs = raw_texts
            .iter()
            .map(|txt| serde_json::from_str::<TableFile>(txt).unwrap())
            .collect();
        t_serde_direct.push(t0.elapsed().as_secs_f64() * 1e3);
    }

    let mut t_tablefile_read = Vec::new();
    for _ in 0..10 {
        let t0 = Instant::now();
        for (i, txt) in raw_texts.iter().enumerate() {
            std::hint::black_box(TableFile::read(&tables[i].name, txt).unwrap());
        }
        t_tablefile_read.push(t0.elapsed().as_secs_f64() * 1e3);
    }

    let mut t_to_value = Vec::new();
    let mut vals = Vec::new();
    for _ in 0..5 {
        let t0 = Instant::now();
        vals = parsed_tfs
            .iter()
            .map(|tf| serde_json::to_value(&tf.columns).unwrap())
            .collect();
        t_to_value.push(t0.elapsed().as_secs_f64() * 1e3);
    }

    let mut t_from_value = Vec::new();
    for _ in 0..5 {
        let t0 = Instant::now();
        for v in &vals {
            std::hint::black_box(serde_json::from_value::<Table>(v.clone()).unwrap());
        }
        t_from_value.push(t0.elapsed().as_secs_f64() * 1e3);
    }

    let mut t_check = Vec::new();
    for _ in 0..10 {
        let t0 = Instant::now();
        for tf in &parsed_tfs {
            validate_table(&tf.columns);
        }
        t_check.push(t0.elapsed().as_secs_f64() * 1e3);
    }

    // 3. World::new CPU work (object.pieces() + table.pieces(id))
    let mut t_world_cpu = Vec::new();
    for _ in 0..10 {
        let t0 = Instant::now();
        let mut joined = Vec::new();
        for obj in &scene.objects {
            if let Some((table, _graph)) = obj.pieces() {
                joined.extend(table.pieces(obj.id()).unwrap());
            }
        }
        std::hint::black_box(joined.len());
        t_world_cpu.push(t0.elapsed().as_secs_f64() * 1e3);
    }

    // 4. FilmTime + state_at
    let time_txt = fs::read_to_string(&time_path).unwrap();
    let time = FilmTime::read("time.json", &time_txt).unwrap();
    let tick = time.rate.frame_to_tick(1500);
    let mut t_state = Vec::new();
    for _ in 0..10 {
        let t0 = Instant::now();
        let st = state_at(&scene, &time.strikes, tick).unwrap();
        std::hint::black_box(st);
        t_state.push(t0.elapsed().as_secs_f64() * 1e3);
    }

    let (lw_med, lw_p95) = median_p95(load_warm);
    let out = json!({
        "scene_load_file_warm_ms": lw_med,
        "scene_load_file_warm_p95_ms": lw_p95,
        "fs_read_cold_json_ms": median_p95(t_fs_cold).0,
        "fs_read_warm_json_ms": median_p95(t_fs_warm).0,
        "sha256_json_ms": median_p95(t_sha).0,
        "serde_from_str_tables_ms": median_p95(t_serde_direct).0,
        "tablefile_read_with_scan_lines_ms": median_p95(t_tablefile_read).0,
        "to_value_roundtrip_ms": median_p95(t_to_value).0,
        "from_value_roundtrip_ms": median_p95(t_from_value).0,
        "check_pieces_ms": median_p95(t_check).0,
        "world_cpu_transform_pack_ms": median_p95(t_world_cpu).0,
        "state_at_ms": median_p95(t_state).0,
    });
    println!("=== SCENE BREAKDOWN (beat12, 15 tables, 76,051 pieces) ===");
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
    out
}

fn bench_one_format(
    name: &str,
    ext: &str,
    out_dir: &Path,
    tables: &[LoadedTable],
    hills_idx: usize,
    hills_col_edited: &TableFile,
    hills_rows_edited: &TableFile,
    write_fn: impl Fn(&TableFile) -> Vec<u8>,
    read_fn: impl Fn(&[u8]) -> TableFile,
    zerocopy_fn: Option<fn(&Path, bool) -> (usize, f64)>,
    fast_edit_col_fn: Option<fn(&[u8], &str, &Column) -> Vec<u8>>,
) -> serde_json::Value {
    let dir = out_dir.join(name);
    fs::create_dir_all(&dir).unwrap();
    let paths: Vec<PathBuf> = tables
        .iter()
        .map(|t| dir.join(format!("{}.{ext}", t.name)))
        .collect();

    // Write once & verify bit-for-bit roundtrip
    let mut total_size = 0usize;
    for (t, p) in tables.iter().zip(&paths) {
        let bytes = write_fn(&t.tf);
        total_size += bytes.len();
        fs::write(p, &bytes).unwrap();
        let back = read_fn(&bytes);
        assert_tables_equal(&t.tf.columns, &back.columns, &format!("{name}/{}", t.name));
    }

    // Write benchmark (Rust -> disk, including SHA-256 digest of written file)
    let mut write_ms = Vec::new();
    for _ in 0..WRITE_ITERS {
        let t0 = Instant::now();
        for (t, p) in tables.iter().zip(&paths) {
            let bytes = write_fn(&t.tf);
            let _d = Digest::of(&bytes);
            fs::write(p, &bytes).unwrap();
        }
        write_ms.push(t0.elapsed().as_secs_f64() * 1e3);
    }

    // Warm read benchmark (fs::read + parse + digest + check_pieces)
    for _ in 0..WARM_WARMUP {
        for p in &paths {
            let b = fs::read(p).unwrap();
            std::hint::black_box(read_fn(&b));
        }
    }
    let mut read_warm_ms = Vec::new();
    for _ in 0..WARM_ITERS {
        let t0 = Instant::now();
        for p in &paths {
            let b = fs::read(p).unwrap();
            std::hint::black_box(read_fn(&b));
        }
        read_warm_ms.push(t0.elapsed().as_secs_f64() * 1e3);
    }

    // Cold read benchmark (FILE_FLAG_NO_BUFFERING + parse + digest + check_pieces)
    let mut read_cold_ms = Vec::new();
    for _ in 0..COLD_ITERS {
        let t0 = Instant::now();
        for p in &paths {
            let b = read_file_cold(p);
            std::hint::black_box(read_fn(&b));
        }
        read_cold_ms.push(t0.elapsed().as_secs_f64() * 1e3);
    }

    // Zero-copy mmap benchmark (with and without whole-file SHA-256)
    let (zc_sha_med, zc_nosha_med) = if let Some(zc) = zerocopy_fn {
        for _ in 0..WARM_WARMUP {
            for p in &paths {
                std::hint::black_box(zc(p, true));
            }
        }
        let mut v_sha = Vec::new();
        for _ in 0..WARM_ITERS {
            let t0 = Instant::now();
            for p in &paths {
                std::hint::black_box(zc(p, true));
            }
            v_sha.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let mut v_nosha = Vec::new();
        for _ in 0..WARM_ITERS {
            let t0 = Instant::now();
            for p in &paths {
                std::hint::black_box(zc(p, false));
            }
            v_nosha.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        (Some(median_p95(v_sha).0), Some(median_p95(v_nosha).0))
    } else {
        (None, None)
    };

    // Edit benchmarks on hills_rock (24,225 rows):
    // 1) Replace 1 column (colour)
    // 2) Replace 10 rows (rest_place)
    let hills_p = &paths[hills_idx];
    let hills_tmp = dir.join(format!("_edit_tmp.{ext}"));
    let new_colour = hills_col_edited.columns.column("colour").unwrap();

    let mut edit_col_ms = Vec::new();
    for _ in 0..EDIT_ITERS {
        let t0 = Instant::now();
        let raw = fs::read(hills_p).unwrap();
        let out_bytes = if let Some(fast) = fast_edit_col_fn {
            fast(&raw, "colour", new_colour)
        } else {
            let mut tf = read_fn(&raw);
            tf.columns = tf.columns.with("colour", new_colour.clone());
            write_fn(&tf)
        };
        let _d = Digest::of(&out_bytes);
        fs::write(&hills_tmp, &out_bytes).unwrap();
        edit_col_ms.push(t0.elapsed().as_secs_f64() * 1e3);
    }

    let mut edit_rows_ms = Vec::new();
    for _ in 0..EDIT_ITERS {
        let t0 = Instant::now();
        let raw = fs::read(hills_p).unwrap();
        let mut tf = read_fn(&raw);
        let key = Name::new("rest_place").unwrap();
        if let Some(Column::Vec3(places)) = tf.columns.columns.get_mut(&key) {
            let n = places.len();
            for k in 0..10.min(n) {
                let idx = (k * (n / 10).max(1)) % n;
                places[idx][2] += 0.25;
            }
        }
        let out_bytes = write_fn(&tf);
        let _d = Digest::of(&out_bytes);
        fs::write(&hills_tmp, &out_bytes).unwrap();
        edit_rows_ms.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let _ = fs::remove_file(&hills_tmp);

    // Save v0 and v1 of hills_rock for Git diff/pack test
    let git_dir = out_dir.join("git_samples");
    fs::create_dir_all(&git_dir).unwrap();
    fs::write(
        git_dir.join(format!("{name}_v0.{ext}")),
        write_fn(&tables[hills_idx].tf),
    )
    .unwrap();
    fs::write(
        git_dir.join(format!("{name}_v1.{ext}")),
        write_fn(hills_rows_edited),
    )
    .unwrap();

    let (rw_med, rw_p95) = median_p95(read_warm_ms);
    let (rc_med, rc_p95) = median_p95(read_cold_ms);
    let (wr_med, wr_p95) = median_p95(write_ms);
    let (ec_med, _) = median_p95(edit_col_ms);
    let (er_med, _) = median_p95(edit_rows_ms);

    println!(
        "{name:14} size={:9} ({:4.2} MB) | read warm={:6.2} ms (p95 {:6.2}) cold={:6.2} ms | zc={:>6} / {:>6} ms | write={:6.2} ms | edit1col={:5.2} ms edit10rows={:5.2} ms",
        total_size,
        total_size as f64 / 1e6,
        rw_med,
        rw_p95,
        rc_med,
        zc_sha_med.map_or("-".into(), |v| format!("{v:.2}")),
        zc_nosha_med.map_or("-".into(), |v| format!("{v:.2}")),
        wr_med,
        ec_med,
        er_med
    );

    json!({
        "format": name,
        "size_bytes": total_size,
        "read_warm_ms": rw_med,
        "read_warm_p95_ms": rw_p95,
        "read_cold_ms": rc_med,
        "read_cold_p95_ms": rc_p95,
        "read_zerocopy_sha_ms": zc_sha_med,
        "read_zerocopy_nosha_ms": zc_nosha_med,
        "write_rust_ms": wr_med,
        "write_rust_p95_ms": wr_p95,
        "edit_1col_ms": ec_med,
        "edit_10rows_ms": er_med,
    })
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--compare") {
        let json_dir = PathBuf::from(&args[2]);
        let rtab_dir = PathBuf::from(&args[3]);
        let json_scene_p = json_dir.join("beat12.scene.json");
        let rtab_scene_p = rtab_dir.join("beat12.scene.json");
        for _ in 0..3 {
            let _ = Scene::load_file(&json_scene_p).unwrap();
            let _ = Scene::load_file(&rtab_scene_p).unwrap();
        }
        let mut t_json = Vec::new();
        let mut t_rtab = Vec::new();
        let mut s_json = None;
        let mut s_rtab = None;
        for _ in 0..20 {
            let t0 = Instant::now();
            s_json = Some(Scene::load_file(&json_scene_p).unwrap());
            t_json.push(t0.elapsed().as_secs_f64() * 1e3);
            let t1 = Instant::now();
            s_rtab = Some(Scene::load_file(&rtab_scene_p).unwrap());
            t_rtab.push(t1.elapsed().as_secs_f64() * 1e3);
        }
        let sj = s_json.unwrap();
        let sr = s_rtab.unwrap();
        assert_eq!(sj, sr, "Scene loaded from .rtab must equal Scene loaded from .json bit-for-bit");
        let mut pj = Vec::new();
        let mut pr = Vec::new();
        for o in &sj.objects {
            if let Some((t, _)) = o.pieces() { pj.extend(t.pieces(o.id()).unwrap()); }
        }
        for o in &sr.objects {
            if let Some((t, _)) = o.pieces() { pr.extend(t.pieces(o.id()).unwrap()); }
        }
        assert_eq!(pj.len(), pr.len());
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&pj),
            bytemuck::cast_slice::<_, u8>(&pr),
            "PieceRest GPU upload bytes must match bit-for-bit"
        );
        let (jm, jp) = median_p95(t_json);
        let (rm, rp) = median_p95(t_rtab);
        println!(
            "BIT-FOR-BIT EQUAL (76,051 PieceRest = {} bytes)\nScene::load_file JSON (fixed): median={jm:.2} ms (p95 {jp:.2} ms)\nScene::load_file RTAB:         median={rm:.2} ms (p95 {rp:.2} ms)\nSpeedup vs original 1128.9 ms: {:.1}x | vs fixed JSON: {:.1}x",
            bytemuck::cast_slice::<_, u8>(&pj).len(),
            1128.9 / rm,
            jm / rm,
        );
        return;
    }
    let beat_dir = PathBuf::from(
        args.get(1)
            .map(String::as_str)
            .unwrap_or("C:/Developer/art-engine-refs/beat12"),
    );
    let out_dir = PathBuf::from(
        args.get(2)
            .map(String::as_str)
            .unwrap_or("C:/Developer/art-engine-refs/beat12-bench"),
    );
    fs::create_dir_all(&out_dir).unwrap();

    let breakdown = run_scene_breakdown(&beat_dir);
    let tables = load_beat12_tables(&beat_dir);
    let hills_idx = tables
        .iter()
        .position(|t| t.name == "hills_rock")
        .expect("hills_rock");
    let hills_col_edited = make_col_edited(&tables[hills_idx].tf);
    let hills_rows_edited = make_rows_edited(&tables[hills_idx].tf);

    println!("\n=== FORMAT BENCHMARKS (beat12: 15 tables, 76,051 pieces; edit on hills_rock: 24,225 pieces) ===");
    let mut results = Vec::new();

    results.push(bench_one_format(
        "json_direct",
        "json",
        &out_dir,
        &tables,
        hills_idx,
        &hills_col_edited,
        &hills_rows_edited,
        write_json,
        read_json_bytes,
        None,
        None,
    ));

    results.push(bench_one_format(
        "rtab",
        "rtab",
        &out_dir,
        &tables,
        hills_idx,
        &hills_col_edited,
        &hills_rows_edited,
        write_rtab,
        read_rtab_bytes,
        Some(read_rtab_mmap_zerocopy),
        Some(rtab_replace_one_col_bytes),
    ));

    #[cfg(feature = "fmt-zstd")]
    results.push(bench_one_format(
        "rtab_zstd",
        "rtabz",
        &out_dir,
        &tables,
        hills_idx,
        &hills_col_edited,
        &hills_rows_edited,
        write_rtab_zstd,
        read_rtab_zstd_bytes,
        None,
        None,
    ));

    #[cfg(feature = "fmt-npy")]
    {
        results.push(bench_one_format(
            "npz_raw",
            "npz",
            &out_dir,
            &tables,
            hills_idx,
            &hills_col_edited,
            &hills_rows_edited,
            |tf| fmt_npy::write_npz(tf, false),
            fmt_npy::read_npz_bytes,
            None,
            None,
        ));
        results.push(bench_one_format(
            "npz_deflate",
            "npz",
            &out_dir,
            &tables,
            hills_idx,
            &hills_col_edited,
            &hills_rows_edited,
            |tf| fmt_npy::write_npz(tf, true),
            fmt_npy::read_npz_bytes,
            None,
            None,
        ));
    }

    #[cfg(feature = "fmt-arrow")]
    results.push(bench_one_format(
        "arrow_ipc",
        "arrow",
        &out_dir,
        &tables,
        hills_idx,
        &hills_col_edited,
        &hills_rows_edited,
        fmt_arrow::write_arrow_ipc,
        fmt_arrow::read_arrow_ipc_bytes,
        Some(fmt_arrow::read_arrow_ipc_mmap_zerocopy),
        None,
    ));

    #[cfg(feature = "fmt-parquet")]
    {
        results.push(bench_one_format(
            "parquet_zstd",
            "parquet",
            &out_dir,
            &tables,
            hills_idx,
            &hills_col_edited,
            &hills_rows_edited,
            |tf| fmt_arrow::write_parquet(tf, true),
            fmt_arrow::read_parquet_bytes,
            None,
            None,
        ));
        results.push(bench_one_format(
            "parquet_snappy",
            "parquet",
            &out_dir,
            &tables,
            hills_idx,
            &hills_col_edited,
            &hills_rows_edited,
            |tf| fmt_arrow::write_parquet(tf, false),
            fmt_arrow::read_parquet_bytes,
            None,
            None,
        ));
    }

    #[cfg(feature = "fmt-gltf")]
    results.push(bench_one_format(
        "gltf_glb",
        "glb",
        &out_dir,
        &tables,
        hills_idx,
        &hills_col_edited,
        &hills_rows_edited,
        fmt_gltf::write_glb,
        fmt_gltf::read_glb_bytes,
        Some(fmt_gltf::read_glb_mmap_zerocopy),
        None,
    ));

    #[cfg(feature = "fmt-flatbuffers")]
    results.push(bench_one_format(
        "flatbuffers",
        "fb",
        &out_dir,
        &tables,
        hills_idx,
        &hills_col_edited,
        &hills_rows_edited,
        fmt_fb::write_fb,
        fmt_fb::read_fb_bytes,
        Some(fmt_fb::read_fb_mmap_zerocopy),
        None,
    ));

    #[cfg(feature = "fmt-usd")]
    results.push(bench_one_format(
        "openusd_usdc",
        "usdc",
        &out_dir,
        &tables,
        hills_idx,
        &hills_col_edited,
        &hills_rows_edited,
        fmt_usd::write_usdc,
        fmt_usd::read_usdc_bytes,
        None,
        None,
    ));

    let summary = json!({
        "scene_breakdown": breakdown,
        "formats": results,
    });
    fs::write(
        out_dir.join("rust_results.json"),
        serde_json::to_string_pretty(&summary).unwrap(),
    )
    .unwrap();
}

#[cfg(all(test, feature = "fmt-npy"))]
mod tests {
    use super::*;

    /// What goes into the zip archive comes out again, packed or not.
    #[test]
    fn a_table_survives_its_archive() {
        let table = include_bytes!("../../../tests/fixtures/tower/tables/tower_plinth.0020c866.json");
        let table = read_json_bytes(table);
        for packed in [false, true] {
            let back = fmt_npy::read_npz_bytes(&fmt_npy::write_npz(&table, packed));
            assert_eq!(back.columns, table.columns);
        }
    }
}
