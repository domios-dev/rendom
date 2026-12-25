//! A baked motion on disk: any stored frame can be read alone, and is checked when it is read.
//!
//! One file for one object:
//!
//! | Bytes | Content |
//! |---|---|
//! | 0 to 7 | [`MAGIC`] |
//! | 8 to 15 | length of the header, `u64`, little endian like all numbers here |
//! | 16 to 47 | SHA-256 of the header |
//! | from 48 | the [`Header`] as JSON |
//! | after it | the blobs, at the places the header names |
//!
//! A blob holds the columns one after the other, each with one value for each row, without
//! gaps. The rows are the same elements in the same order in every stored frame. Frames that are
//! equal may name the same blob. [`Writer`] writes to another name first and renames the whole file.

mod write;

pub use write::{About, Writer, put};

use rendom_core::math::{Vec3, is_turn, mix, slerp};
use rendom_core::{Column, Digest, Error, Failure, Kind, Name, Table, Tick};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::io::{Read, Seek, SeekFrom};

/// The first bytes of every cache.
pub const MAGIC: &[u8; 8] = b"RNDMBAKE";
/// The schema this version reads.
pub const SCHEMA: &str = "rendom.cache/1";
/// Where the header begins.
pub const HEADER_START: u64 = 48;

/// What the file says about itself.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Header {
    /// [`SCHEMA`].
    pub schema: String,
    /// The object whose elements these are.
    pub object: Name,
    /// Digest of everything the bake was made from. If the scene asks for another one, the
    /// cache is outdated.
    pub source: Digest,
    /// Program and version that made it, for people.
    pub maker: String,
    /// Tick of stored frame 0.
    pub first: Tick,
    /// Ticks from one stored frame to the next, above 0.
    pub step: Tick,
    /// Number of elements.
    pub rows: u64,
    /// Columns that are stored once, `id` among them.
    pub fixed: Vec<ColumnInfo>,
    /// Columns that are stored in every frame.
    pub moving: Vec<ColumnInfo>,
    /// Where the fixed columns lie.
    pub fixed_blob: Blob,
    /// Where each stored frame lies.
    pub frames: Vec<Blob>,
}

/// Name and type of a column.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ColumnInfo {
    /// Name of the attribute.
    pub name: Name,
    /// Its type.
    pub kind: Kind,
}

/// A piece of the file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Blob {
    /// First byte, counted from the end of the header.
    pub offset: u64,
    /// SHA-256 of its bytes. The length follows from rows and columns.
    pub sha256: Digest,
}

/// An open cache.
#[derive(Debug)]
pub struct Reader<R> {
    file: R,
    header: Header,
    identity: Digest,
    blobs_start: u64,
    /// The frames [`Reader::at`] read last, the latest one at the end.
    kept: Vec<(usize, Table)>,
}

/// So many stored frames stay in memory. The samples of one picture go to and fro in the time of
/// its shutter, which touches two frames, or three if one of them lies in it.
const KEPT: usize = 4;

fn damaged(what: impl std::fmt::Display) -> Error {
    Error::new(
        Failure::Engine,
        "cache.damaged",
        format!("the cache is damaged: {what}"),
        "bake the object again",
    )
}

fn read_at(file: &mut (impl Read + Seek), at: u64, length: u64) -> Result<Vec<u8>, Error> {
    let mut bytes = Vec::new();
    file.seek(SeekFrom::Start(at)).map_err(damaged)?;
    file.take(length).read_to_end(&mut bytes).map_err(damaged)?;
    if bytes.len() as u64 != length {
        return Err(damaged("it ends too early"));
    }
    Ok(bytes)
}

impl<R: Read + Seek> Reader<R> {
    /// Reads and checks the header, and nothing else. `source` is the digest of what the scene
    /// wants baked.
    pub fn open(mut file: R, source: Digest) -> Result<Self, Error> {
        let start = read_at(&mut file, 0, HEADER_START)?;
        if &start[..8] != MAGIC {
            return Err(damaged("this is not a cache"));
        }
        let length = u64::from_le_bytes(start[8..16].try_into().expect("8 bytes"));
        let bytes = read_at(&mut file, HEADER_START, length)?;
        let identity = Digest::of(&bytes);
        if identity.0 != start[16..48] {
            return Err(damaged("its header does not fit its digest"));
        }
        // The digest is right, so a header that cannot be read was written by another version.
        let header = serde_json::from_slice::<Header>(&bytes)
            .ok()
            .filter(|header| header.schema == SCHEMA)
            .ok_or_else(|| {
                Error::new(
                    Failure::Refused,
                    "cache.schema",
                    format!("the cache is not \"{SCHEMA}\""),
                    "bake the object again with this version",
                )
            })?;
        if header.source != source {
            return Err(Error::new(
                Failure::Refused,
                "cache.outdated",
                format!(
                    "the cache of \"{}\" was made from other values",
                    header.object
                ),
                "bake the object again",
            ));
        }
        if header.frames.is_empty() || header.step.0 <= 0 {
            return Err(damaged("it holds no frames"));
        }
        let mut names = BTreeSet::new();
        for column in header.fixed.iter().chain(&header.moving) {
            if !names.insert(&column.name) {
                return Err(damaged(format!("it has \"{}\" twice", column.name)));
            }
        }
        Ok(Self {
            file,
            header,
            identity,
            blobs_start: HEADER_START + length,
            kept: Vec::new(),
        })
    }

    /// What the file says about itself.
    pub fn header(&self) -> &Header {
        &self.header
    }

    /// Changes with every byte of the content; goes into the identity of a frame.
    pub fn identity(&self) -> Digest {
        self.identity
    }

    /// The columns that are stored once.
    pub fn fixed(&mut self) -> Result<Table, Error> {
        let (columns, blob) = (self.header.fixed.clone(), self.header.fixed_blob.clone());
        self.table(&columns, &blob, "the fixed columns")
    }

    /// One stored frame. No other frame is read.
    pub fn stored(&mut self, frame: usize) -> Result<Table, Error> {
        let count = self.header.frames.len();
        let blob = self.header.frames.get(frame).cloned().ok_or_else(|| {
            Error::new(
                Failure::NotFound,
                "cache.no_frame",
                format!("no stored frame {frame}; there are {count}"),
                "ask by tick, or bake a longer time",
            )
        })?;
        let columns = self.header.moving.clone();
        self.table(&columns, &blob, &format!("stored frame {frame}"))
    }

    /// The moving columns at a tick, from at most two stored frames. Before the first and after
    /// the last one the motion stands still. Between two, numbers and places go straight, turns
    /// go the shorter way at even speed, whole numbers keep the earlier value. The frames read last
    /// are kept, so that the samples of one picture read each frame once.
    pub fn at(&mut self, tick: Tick) -> Result<Table, Error> {
        let last = self.header.frames.len() - 1;
        // Ticks fill 64 bits, their distance may need more.
        let [tick, first, step] =
            [tick, self.header.first, self.header.step].map(|t| i128::from(t.0));
        let gone = (tick - first).clamp(0, last as i128 * step);
        let frame = (gone / step) as usize;
        let share = (gone % step) as f64 / step as f64;
        let mut table = self.keep(frame)?.clone();
        if share > 0.0 {
            let next = self.keep(frame + 1)?;
            for (name, column) in &mut table.columns {
                blend(column, &next.columns[name], share as f32);
            }
        }
        Ok(table)
    }

    /// A stored frame out of the kept ones, read only if it is not among them.
    fn keep(&mut self, frame: usize) -> Result<&Table, Error> {
        let kept = match self.kept.iter().position(|(own, _)| *own == frame) {
            Some(at) => self.kept.remove(at),
            None => (frame, self.stored(frame)?),
        };
        if self.kept.len() == KEPT {
            self.kept.remove(0);
        }
        self.kept.push(kept);
        Ok(&self.kept[self.kept.len() - 1].1)
    }

    fn table(&mut self, columns: &[ColumnInfo], blob: &Blob, what: &str) -> Result<Table, Error> {
        let length = |column: &ColumnInfo| self.header.rows.checked_mul(column.kind.bytes() as u64);
        let total = columns
            .iter()
            .try_fold(0_u64, |sum, column| sum.checked_add(length(column)?))
            .ok_or_else(|| damaged("its number of rows is impossible"))?;
        let start = self.blobs_start.checked_add(blob.offset);
        let start = start.ok_or_else(|| damaged("a place in it is impossible"))?;
        let bytes = read_at(&mut self.file, start, total)?;
        if Digest::of(&bytes) != blob.sha256 {
            return Err(damaged(format!("{what} do not fit their digest")));
        }
        let mut table = Table::default();
        let mut rest = bytes.as_slice();
        for column in columns {
            let (own, others) = rest.split_at(self.header.rows as usize * column.kind.bytes());
            let values = Column::from_bytes(column.kind, own).expect("the length was calculated");
            if let Column::Turn(turns) = &values
                && !turns.iter().all(|turn| is_turn(*turn))
            {
                return Err(damaged(format!(
                    "\"{}\" in {what} holds a quaternion that is no turn",
                    column.name
                )));
            }
            table.columns.insert(column.name.clone(), values);
            rest = others;
        }
        Ok(table)
    }
}

/// Moves `a` towards `b`.
fn blend(a: &mut Column, b: &Column, share: f32) {
    fn each<T: Copy>(a: &mut [T], b: &[T], mix: impl Fn(T, T) -> T) {
        a.iter_mut().zip(b).for_each(|(a, b)| *a = mix(*a, *b));
    }
    let number = |a: f32, b: f32| a + (b - a) * share;
    match (a, b) {
        (Column::F32(a), Column::F32(b)) => each(a, b, number),
        (Column::Vec3(a), Column::Vec3(b)) => each(a, b, |a: Vec3, b| mix(a, b, share)),
        (Column::Vec4(a), Column::Vec4(b)) => {
            each(a, b, |a, b| std::array::from_fn(|i| number(a[i], b[i])));
        }
        (Column::Turn(a), Column::Turn(b)) => each(a, b, |a, b| slerp(a, b, share)),
        _ => {}
    }
}
