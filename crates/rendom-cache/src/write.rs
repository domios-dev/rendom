//! Writes a cache. The file gets its name only when it is whole.

use crate::{Blob, ColumnInfo, HEADER_START, Header, MAGIC, SCHEMA};
use rendom_core::math::is_turn;
use rendom_core::{Column, Digest, Error, Failure, Name, Table, Tick};
use std::io::Write;
use std::path::Path;

/// What a cache says about itself, besides its columns and frames.
#[derive(Debug, Clone, PartialEq)]
pub struct About {
    /// The object whose elements these are.
    pub object: Name,
    /// Digest of everything the bake was made from.
    pub source: Digest,
    /// Program and version that made it, for people.
    pub maker: String,
    /// Tick of stored frame 0.
    pub first: Tick,
    /// Ticks from one stored frame to the next, above 0.
    pub step: Tick,
}

/// Collects frames and writes them as one file. The same frames give the same bytes. A frame that
/// equals an earlier one takes no room of its own.
#[derive(Debug)]
pub struct Writer {
    header: Header,
    blobs: Vec<u8>,
}

fn refused(code: &str, message: String, next: &str) -> Error {
    Error::new(Failure::Refused, code, message, next)
}

fn columns(table: &Table) -> Vec<ColumnInfo> {
    let info = |(name, column): (&Name, &Column)| ColumnInfo {
        name: name.clone(),
        kind: column.kind(),
    };
    table.columns.iter().map(info).collect()
}

impl Writer {
    /// Begins a cache with the columns that are stored once, `id` among them.
    pub fn new(about: About, fixed: &Table) -> Result<Self, Error> {
        if about.step.0 <= 0 {
            return Err(refused(
                "cache.step",
                format!("the step is {} ticks", about.step.0),
                "give a step above 0",
            ));
        }
        if fixed.u32s("id").is_none() {
            return Err(refused(
                "cache.no_id",
                format!("the cache of \"{}\" has no column \"id\"", about.object),
                "store the id of each element once",
            ));
        }
        let mut writer = Self {
            header: Header {
                schema: SCHEMA.into(),
                object: about.object,
                source: about.source,
                maker: about.maker,
                first: about.first,
                step: about.step,
                rows: fixed.rows() as u64,
                fixed: columns(fixed),
                moving: Vec::new(),
                fixed_blob: Blob {
                    offset: 0,
                    sha256: Digest([0; 32]),
                },
                frames: Vec::new(),
            },
            blobs: Vec::new(),
        };
        writer.header.fixed_blob = writer.blob(fixed)?;
        Ok(writer)
    }

    /// Adds the next frame. All frames have the same columns and rows.
    pub fn frame(&mut self, table: &Table) -> Result<(), Error> {
        let moving = columns(table);
        if self.header.frames.is_empty() {
            let twice = moving.iter().find(|column| {
                let mut fixed = self.header.fixed.iter();
                fixed.any(|other| other.name == column.name)
            });
            if let Some(column) = twice {
                return Err(refused(
                    "cache.column_twice",
                    format!("\"{}\" is stored once and in every frame", column.name),
                    "store it in one of the two places",
                ));
            }
            self.header.moving = moving;
        } else if self.header.moving != moving {
            return Err(refused(
                "cache.other_columns",
                format!("frame {} has other columns", self.header.frames.len()),
                "give every frame the same columns",
            ));
        }
        let blob = self.blob(table)?;
        self.header.frames.push(blob);
        Ok(())
    }

    /// Checks a table and puts its bytes behind the others, unless they are there already.
    fn blob(&mut self, table: &Table) -> Result<Blob, Error> {
        let mut bytes = Vec::new();
        for (name, column) in &table.columns {
            if column.rows() as u64 != self.header.rows {
                return Err(refused(
                    "cache.rows",
                    format!(
                        "\"{name}\" has {} rows, the cache {}",
                        column.rows(),
                        self.header.rows
                    ),
                    "give each element one value",
                ));
            }
            if let Column::Turn(turns) = column
                && !turns.iter().all(|turn| is_turn(*turn))
            {
                return Err(refused(
                    "cache.no_turn",
                    format!("\"{name}\" holds a quaternion that is no turn"),
                    "give turns the length 1",
                ));
            }
            bytes.extend_from_slice(column.bytes());
        }
        let sha256 = Digest::of(&bytes);
        if let Some(same) = self.header.frames.iter().rev().find(|b| b.sha256 == sha256) {
            return Ok(same.clone());
        }
        let offset = self.blobs.len() as u64;
        self.blobs.extend(bytes);
        Ok(Blob { offset, sha256 })
    }

    /// The whole file, and its identity as [`crate::Reader::identity`] gives it.
    pub fn bytes(&self) -> Result<(Vec<u8>, Digest), Error> {
        if self.header.frames.is_empty() {
            return Err(refused(
                "cache.no_frames",
                format!("the cache of \"{}\" holds no frames", self.header.object),
                "store one frame at least",
            ));
        }
        let header = serde_json::to_vec(&self.header).expect("plain data can always be written");
        let identity = Digest::of(&header);
        let mut file = Vec::with_capacity(HEADER_START as usize + header.len() + self.blobs.len());
        file.extend_from_slice(MAGIC);
        file.extend((header.len() as u64).to_le_bytes());
        file.extend(identity.0);
        file.extend(header);
        file.extend_from_slice(&self.blobs);
        Ok((file, identity))
    }

    /// Writes the file and gives its identity. A program that is killed meanwhile leaves the old
    /// file or none, and perhaps one that begins with a dot and that nobody reads.
    pub fn write(&self, path: &Path) -> Result<Digest, Error> {
        let (bytes, identity) = self.bytes()?;
        put(path, &bytes)?;
        Ok(identity)
    }
}

/// Puts a whole file in its place: written under another name, brought to the disk, then renamed.
pub fn put(path: &Path, bytes: &[u8]) -> Result<(), Error> {
    let failed = |error: std::io::Error| {
        Error::new(
            Failure::Engine,
            "cache.write",
            format!(
                "cannot write {}: {error}",
                path.to_string_lossy().replace('\\', "/")
            ),
            "check the folder and the room on the disk, then run the command again",
        )
    };
    let folder = path
        .parent()
        .filter(|folder| !folder.as_os_str().is_empty());
    if let Some(folder) = folder {
        std::fs::create_dir_all(folder).map_err(failed)?;
    }
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let half = path.with_file_name(format!(".{name}.{}.half", std::process::id()));
    let written = std::fs::File::create(&half).and_then(|mut file| {
        file.write_all(bytes)?;
        file.sync_all()
    });
    written
        .and_then(|()| rendom_files::replace(&half, path))
        .map_err(|error| {
            let _ = std::fs::remove_file(&half);
            failed(error)
        })
}
