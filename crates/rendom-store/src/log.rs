//! `log.jsonl`: one line for each revision, only ever appended to.
//!
//! A line counts if it ends and can be read. One that a crash has cut off is skipped; the next
//! line starts behind it. Lines are read from the end, so a long history costs nothing.

use crate::error::StoreError;
use crate::path::FieldChange;
use crate::writers::{KeptRemoved, Superseded, UNNAMED};
use serde::{Deserialize, Serialize};
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::Path;

/// Changes that take more room than this are not written into the log. They stand in the
/// snapshots anyway: revision `rev` against `rev - 1`.
const LONGEST_CHANGES: usize = 64 * 1024;

/// How much is read from the end of the log at first.
const FIRST_READ: u64 = 16 * 1024;

/// A name that was changed: what was `from` is called `to` now.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Renamed {
    pub from: String,
    pub to: String,
}

/// One entry in the revision history log (`log.jsonl`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LogEntry {
    pub rev: u64,
    pub timestamp_utc: String,
    /// Milliseconds since UNIX epoch for sub-second ordering between concurrent authors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp_ms: Option<u64>,
    /// Who made the change.
    #[serde(default = "unnamed")]
    pub by: String,
    /// The revision the change was thought out on, if the writer said so.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_rev: Option<u64>,
    pub op: String,
    pub summary: String,
    pub sha256: String,
    #[serde(default)]
    pub changed: Vec<FieldChange>,
    /// The changes are too long for the log and `changed` is empty here.
    /// [`SceneStore::changes_since`](crate::SceneStore::changes_since) gives them.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub changed_in_snapshots: bool,
    /// Things that got another name, in this order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub renamed: Vec<Renamed>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub undone_to: Option<u64>,
    /// Single revision selectively reverted by [`crate::SceneStore::undo_own`] / `undo_rev`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub undone_rev: Option<u64>,
    /// Earlier authors' values overwritten by this revision.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub superseded: Vec<Superseded>,
    /// Edits kept against entities that were deleted since `base_rev`, so undoing the delete
    /// brings them back at their updated values.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kept_removed: Vec<KeptRemoved>,
}

fn unnamed() -> String {
    UNNAMED.to_string()
}

impl LogEntry {
    /// Takes the changes out if they are the whole scene or very long.
    pub(crate) fn shorten(&mut self) -> Result<(), StoreError> {
        let long = || -> Result<bool, StoreError> {
            let text = serde_json::to_vec(&self.changed)
                .map_err(|e| StoreError::invalid_json("serialize log entry", e))?;
            Ok(text.len() > LONGEST_CHANGES)
        };
        if self.rev == 1 || long()? {
            self.changed.clear();
            self.changed_in_snapshots = true;
        }
        Ok(())
    }
}

/// The last entries, oldest first: at least so many that `enough` is content, or all.
pub(crate) fn tail(
    path: &Path,
    enough: impl Fn(&[LogEntry]) -> bool,
) -> Result<Vec<LogEntry>, StoreError> {
    let failed = |e| StoreError::io("read log", e);
    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(failed(e)),
    };
    let length = file.metadata().map_err(failed)?.len();
    let mut room = FIRST_READ;
    loop {
        // Unless the read starts at the first line, its first piece is the end of a line.
        let start = length.saturating_sub(room);
        file.seek(SeekFrom::Start(start)).map_err(failed)?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).map_err(failed)?;
        let entries: Vec<LogEntry> = bytes
            .split(|b| *b == b'\n')
            .skip(usize::from(start > 0))
            .filter_map(|line| serde_json::from_slice(line).ok())
            .collect();
        if start == 0 || enough(&entries) {
            return Ok(entries);
        }
        room *= 4;
    }
}

/// Puts one line behind the others and waits until it is on the disk.
pub(crate) fn append(path: &Path, entry: &LogEntry) -> Result<(), StoreError> {
    let failed = |e| StoreError::io("append to log", e);
    let mut line = Vec::new();
    let mut file = OpenOptions::new()
        .read(true)
        .append(true)
        .create(true)
        .open(path)
        .map_err(failed)?;
    if file.metadata().map_err(failed)?.len() > 0 {
        let mut last = [0];
        file.seek(SeekFrom::End(-1)).map_err(failed)?;
        file.read_exact(&mut last).map_err(failed)?;
        if last != *b"\n" {
            line.push(b'\n');
        }
    }
    serde_json::to_writer(&mut line, entry)
        .map_err(|e| StoreError::invalid_json("serialize log entry", e))?;
    line.push(b'\n');
    file.write_all(&line).map_err(failed)?;
    file.sync_data().map_err(failed)
}
