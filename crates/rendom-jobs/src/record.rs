//! Append-only CRC32-framed durable record log (`records.log`), failure records (`.fail`),
//! and diagnostic event log (`events.log`).
//!
//! Using a single open append-only `records.log` avoids per-frame NTFS file creation and
//! antivirus rename overhead (keeping queue overhead around ~0.02–0.05 ms/frame), while
//! per-record magic + length + IEEE CRC32 framing guarantees that a record file cut off
//! in the middle is immediately recognised (`job.record_damaged`) and at most the single
//! damaged frame is drawn again.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::crc::crc32;
use crate::sys::write_all;
use crate::types::{CorruptRecord, ErrorCode, FailedFrame, FrameRecord, HangEvent, JobError};

const REC_MAGIC: &[u8; 4] = b"RJR1";
const REC_VERSION: u16 = 1;
const REC_HEADER_LEN: usize = 48;
const REC_MIN_LEN: usize = REC_HEADER_LEN + 4; // header + trailing crc32

const FAIL_MAGIC: &[u8; 4] = b"RJF1";
const FAIL_VERSION: u16 = 1;

const EVENT_MAGIC: &[u8; 4] = b"RJE1";
const EVENT_KIND_HANG: u8 = 1;
const EVENT_KIND_DEAD_RECLAIM: u8 = 2;
const EVENT_KIND_LATE_IGNORED: u8 = 3;
const EVENT_KIND_CORRUPT: u8 = 4;

pub(crate) fn fail_path(failures_dir: &Path, frame: u32) -> PathBuf {
    failures_dir.join(format!("f{frame:08}.fail"))
}

pub(crate) fn fail_temp_path(
    failures_dir: &Path,
    frame: u32,
    worker_id: u64,
    claim_token: u64,
) -> PathBuf {
    failures_dir.join(format!("f{frame:08}.tmp.{worker_id}.{claim_token}"))
}

/// Encode a `FrameRecord` into its self-contained CRC32-protected binary entry.
pub(crate) fn encode_record(rec: &FrameRecord) -> Vec<u8> {
    let id_len = rec.identity.len() as u32;
    let mut buf = Vec::with_capacity(REC_MIN_LEN + rec.identity.len());
    buf.extend_from_slice(REC_MAGIC);
    buf.extend_from_slice(&REC_VERSION.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&rec.frame.to_le_bytes());
    buf.extend_from_slice(&rec.attempt.to_le_bytes());
    buf.extend_from_slice(&(rec.duration.as_nanos() as u64).to_le_bytes());
    buf.extend_from_slice(&rec.finished_unix_ns.to_le_bytes());
    buf.extend_from_slice(&rec.worker_id.to_le_bytes());
    buf.extend_from_slice(&rec.pid.to_le_bytes());
    buf.extend_from_slice(&id_len.to_le_bytes());
    buf.extend_from_slice(&rec.identity);
    let checksum = crc32(&buf);
    buf.extend_from_slice(&checksum.to_le_bytes());
    buf
}

/// Append one encoded record to an already-open `records.log` file handle. If that fails, for
/// example on a full disk, a part that was written is cut off again.
pub(crate) fn append_record_to_file(
    file: &mut File,
    log_path: &Path,
    rec: &FrameRecord,
) -> Result<(), JobError> {
    let buf = encode_record(rec);
    write_all(file, &buf).map_err(|e| {
        if let Ok(scan) = scan_records_log(log_path)
            && scan.needs_truncate
        {
            let _ = truncate_records_log(log_path, scan.valid_end_offset);
        }
        JobError::io(
            "Failed to append frame record to records.log",
            e,
            "Check free disk space and write permissions in the job directory.",
        )
    })
}

/// Result of scanning `records.log`.
pub(crate) struct RecordsLogScan {
    /// Latest valid record per frame number.
    pub(crate) records: HashMap<u32, FrameRecord>,
    /// Any truncated or checksum-damaged entries encountered.
    pub(crate) corrupt: Vec<CorruptRecord>,
    /// If the log has a truncated tail, the byte offset of the last valid entry end.
    pub(crate) valid_end_offset: u64,
    /// True if `records.log` had extra truncated bytes beyond `valid_end_offset`.
    pub(crate) needs_truncate: bool,
}

/// The latest record of every finished frame of a job, by its number. Nothing is written and no
/// lock is taken, so it may be asked while others draw. A folder without a job has none.
pub fn recorded_frames(job_dir: &Path) -> Result<HashMap<u32, FrameRecord>, JobError> {
    scan_records_log(&job_dir.join("records.log")).map(|scan| scan.records)
}

/// Scan and validate all CRC32-framed entries in `records.log`.
///
/// - Valid entries are collected into `records` (latest valid entry per frame wins).
/// - A damaged entry, whole or only a part of one, is reported as `CorruptRecord`
///   (`job.record_damaged`), and reading goes on at the next entry header.
/// - If nothing valid follows the damage, as when the last entry was cut off,
///   `needs_truncate = true` and `valid_end_offset` mark where to cut the file.
pub(crate) fn scan_records_log(log_path: &Path) -> Result<RecordsLogScan, JobError> {
    let bytes = match fs::read(log_path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(RecordsLogScan {
                records: HashMap::new(),
                corrupt: Vec::new(),
                valid_end_offset: 0,
                needs_truncate: false,
            });
        }
        Err(e) => {
            return Err(JobError::io(
                format!("Failed to read record log {}", log_path.display()),
                e,
                "Check file permissions and disk health for the job directory.",
            ));
        }
    };

    let mut records = HashMap::new();
    let mut corrupt = Vec::new();
    let mut pos = 0usize;
    let mut valid_end_offset = 0u64;

    while pos < bytes.len() {
        let remaining = bytes.len() - pos;
        if remaining < REC_MIN_LEN {
            // Try to recover the frame number if at least 12 bytes of the header survived.
            let frame_hint = if remaining >= 12 && &bytes[pos..pos + 4] == REC_MAGIC {
                Some(u32::from_le_bytes(
                    bytes[pos + 8..pos + 12].try_into().unwrap(),
                ))
            } else {
                None
            };
            corrupt.push(CorruptRecord {
                frame: frame_hint,
                path: log_path.to_path_buf(),
                byte_offset: pos as u64,
                code: ErrorCode::RecordDamaged,
                reason: format!(
                    "record entry cut off at byte {pos}: expected at least {REC_MIN_LEN} bytes, found {remaining}"
                ),
            });
            match next_record_start(&bytes, pos + 1) {
                Some(next) => {
                    pos = next;
                    continue;
                }
                None => break,
            }
        }

        if &bytes[pos..pos + 4] != REC_MAGIC {
            corrupt.push(CorruptRecord {
                frame: None,
                path: log_path.to_path_buf(),
                byte_offset: pos as u64,
                code: ErrorCode::RecordDamaged,
                reason: format!("invalid record magic at byte {pos}"),
            });
            match next_record_start(&bytes, pos + 1) {
                Some(next) => {
                    pos = next;
                    continue;
                }
                None => break,
            }
        }

        let version = u16::from_le_bytes([bytes[pos + 4], bytes[pos + 5]]);
        let frame = u32::from_le_bytes(bytes[pos + 8..pos + 12].try_into().unwrap());
        if version != REC_VERSION {
            corrupt.push(CorruptRecord {
                frame: Some(frame),
                path: log_path.to_path_buf(),
                byte_offset: pos as u64,
                code: ErrorCode::RecordDamaged,
                reason: format!("unsupported record version {version} at byte {pos}"),
            });
            match next_record_start(&bytes, pos + 1) {
                Some(next) => {
                    pos = next;
                    continue;
                }
                None => break,
            }
        }

        let attempt = u32::from_le_bytes(bytes[pos + 12..pos + 16].try_into().unwrap());
        let duration_ns = u64::from_le_bytes(bytes[pos + 16..pos + 24].try_into().unwrap());
        let finished_unix_ns = u64::from_le_bytes(bytes[pos + 24..pos + 32].try_into().unwrap());
        let worker_id = u64::from_le_bytes(bytes[pos + 32..pos + 40].try_into().unwrap());
        let pid = u32::from_le_bytes(bytes[pos + 40..pos + 44].try_into().unwrap());
        let identity_len =
            u32::from_le_bytes(bytes[pos + 44..pos + 48].try_into().unwrap()) as usize;

        let Some(payload_end) = pos
            .checked_add(REC_HEADER_LEN)
            .and_then(|v| v.checked_add(identity_len))
        else {
            corrupt.push(CorruptRecord {
                frame: Some(frame),
                path: log_path.to_path_buf(),
                byte_offset: pos as u64,
                code: ErrorCode::RecordDamaged,
                reason: format!("overflowing identity length at byte {pos}"),
            });
            match next_record_start(&bytes, pos + 1) {
                Some(next) => {
                    pos = next;
                    continue;
                }
                None => break,
            }
        };
        let Some(entry_end) = payload_end.checked_add(4) else {
            corrupt.push(CorruptRecord {
                frame: Some(frame),
                path: log_path.to_path_buf(),
                byte_offset: pos as u64,
                code: ErrorCode::RecordDamaged,
                reason: format!("overflowing entry length at byte {pos}"),
            });
            match next_record_start(&bytes, pos + 1) {
                Some(next) => {
                    pos = next;
                    continue;
                }
                None => break,
            }
        };

        if entry_end > bytes.len() {
            corrupt.push(CorruptRecord {
                frame: Some(frame),
                path: log_path.to_path_buf(),
                byte_offset: pos as u64,
                code: ErrorCode::RecordDamaged,
                reason: format!(
                    "record for frame {frame} cut off in the middle at byte {pos}: expected {} bytes, found {}",
                    entry_end - pos,
                    remaining
                ),
            });
            match next_record_start(&bytes, pos + 1) {
                Some(next) => {
                    pos = next;
                    continue;
                }
                None => break,
            }
        }

        let stored_crc = u32::from_le_bytes(bytes[payload_end..entry_end].try_into().unwrap());
        let computed_crc = crc32(&bytes[pos..payload_end]);
        if stored_crc != computed_crc {
            corrupt.push(CorruptRecord {
                frame: Some(frame),
                path: log_path.to_path_buf(),
                byte_offset: pos as u64,
                code: ErrorCode::RecordDamaged,
                reason: format!(
                    "checksum mismatch for frame {frame} at byte {pos} (stored {stored_crc:#010x}, computed {computed_crc:#010x})"
                ),
            });
            match next_record_start(&bytes, pos + 1) {
                Some(next) => {
                    pos = next;
                    continue;
                }
                None => break,
            }
        }

        let rec = FrameRecord {
            frame,
            identity: bytes[pos + REC_HEADER_LEN..payload_end].to_vec(),
            attempt,
            duration: Duration::from_nanos(duration_ns),
            finished_unix_ns,
            worker_id,
            pid,
        };
        records.insert(frame, rec);
        pos = entry_end;
        valid_end_offset = pos as u64;
    }

    Ok(RecordsLogScan {
        records,
        corrupt,
        valid_end_offset,
        needs_truncate: valid_end_offset < bytes.len() as u64,
    })
}

/// Position of the next record header at or after `from`. The length written in a damaged
/// record cannot be trusted, so the search looks for the first eight bytes of a header: magic,
/// version and two zero bytes. Whether a whole record stands there is checked by its CRC.
fn next_record_start(bytes: &[u8], from: usize) -> Option<usize> {
    let mut start = [0u8; 8];
    start[..4].copy_from_slice(REC_MAGIC);
    start[4..6].copy_from_slice(&REC_VERSION.to_le_bytes());
    find(bytes, from, &start)
}

fn find(bytes: &[u8], from: usize, what: &[u8]) -> Option<usize> {
    let rest = bytes.get(from..)?;
    rest.windows(what.len())
        .position(|w| w == what)
        .map(|i| from + i)
}

/// Truncate a damaged tail from `records.log` back to `valid_end_offset`.
pub(crate) fn truncate_records_log(log_path: &Path, valid_end_offset: u64) -> Result<(), JobError> {
    let file = OpenOptions::new().write(true).open(log_path).map_err(|e| {
        JobError::io(
            format!("Failed to open {} for tail recovery", log_path.display()),
            e,
            "Check write permissions in the job directory.",
        )
    })?;
    file.set_len(valid_end_offset).map_err(|e| {
        JobError::io(
            format!("Failed to truncate damaged tail of {}", log_path.display()),
            e,
            "Check write permissions and disk health.",
        )
    })
}

/// Encode a `FailedFrame` record for `failures/f<frame:08>.fail`.
pub(crate) fn encode_failure(fail: &FailedFrame) -> Vec<u8> {
    let code_b = fail.code.as_bytes();
    let msg_b = fail.message.as_bytes();
    let next_b = fail.next_step.as_bytes();
    let mut buf = Vec::with_capacity(28 + code_b.len() + msg_b.len() + next_b.len());
    buf.extend_from_slice(FAIL_MAGIC);
    buf.extend_from_slice(&FAIL_VERSION.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&fail.frame.to_le_bytes());
    buf.extend_from_slice(&fail.attempts.to_le_bytes());
    buf.extend_from_slice(&(code_b.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(msg_b.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(next_b.len() as u32).to_le_bytes());
    buf.extend_from_slice(code_b);
    buf.extend_from_slice(msg_b);
    buf.extend_from_slice(next_b);
    let checksum = crc32(&buf);
    buf.extend_from_slice(&checksum.to_le_bytes());
    buf
}

/// Decode a `FailedFrame` record, returning `None` if truncated or invalid.
pub(crate) fn decode_failure(bytes: &[u8]) -> Option<FailedFrame> {
    if bytes.len() < 32 || &bytes[0..4] != FAIL_MAGIC {
        return None;
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != FAIL_VERSION {
        return None;
    }
    let frame = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
    let attempts = u32::from_le_bytes(bytes[12..16].try_into().ok()?);
    let code_len = u32::from_le_bytes(bytes[16..20].try_into().ok()?) as usize;
    let msg_len = u32::from_le_bytes(bytes[20..24].try_into().ok()?) as usize;
    let next_len = u32::from_le_bytes(bytes[24..28].try_into().ok()?) as usize;

    let payload_end = 28usize
        .checked_add(code_len)?
        .checked_add(msg_len)?
        .checked_add(next_len)?;
    if bytes.len() != payload_end.checked_add(4)? {
        return None;
    }
    let stored_crc = u32::from_le_bytes(bytes[payload_end..payload_end + 4].try_into().ok()?);
    if stored_crc != crc32(&bytes[..payload_end]) {
        return None;
    }

    let mut off = 28;
    let code = std::str::from_utf8(&bytes[off..off + code_len])
        .ok()?
        .to_string();
    off += code_len;
    let message = std::str::from_utf8(&bytes[off..off + msg_len])
        .ok()?
        .to_string();
    off += msg_len;
    let next_step = std::str::from_utf8(&bytes[off..off + next_len])
        .ok()?
        .to_string();

    Some(FailedFrame {
        frame,
        attempts,
        code,
        message,
        next_step,
    })
}

/// Persisted cross-process diagnostic event stored in `events.log`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PersistedEvent {
    Hang(HangEvent),
    DeadReclaim {
        frame: u32,
        dead_worker_id: u64,
        dead_pid: u32,
        detected_at_unix_ns: u64,
    },
    LateIgnored {
        frame: u32,
        worker_id: u64,
        pid: u32,
        detected_at_unix_ns: u64,
    },
    Corrupt(CorruptRecord),
}

pub(crate) fn append_event(events_path: &Path, event: &PersistedEvent) -> Result<(), JobError> {
    let mut payload = Vec::new();
    let kind = match event {
        PersistedEvent::Hang(h) => {
            payload.extend_from_slice(&h.frame.to_le_bytes());
            payload.extend_from_slice(&h.worker_id.to_le_bytes());
            payload.extend_from_slice(&h.pid.to_le_bytes());
            payload.extend_from_slice(&(h.elapsed.as_nanos() as u64).to_le_bytes());
            payload.extend_from_slice(&h.claimed_at_unix_ns.to_le_bytes());
            payload.extend_from_slice(&h.detected_at_unix_ns.to_le_bytes());
            EVENT_KIND_HANG
        }
        PersistedEvent::DeadReclaim {
            frame,
            dead_worker_id,
            dead_pid,
            detected_at_unix_ns,
        } => {
            payload.extend_from_slice(&frame.to_le_bytes());
            payload.extend_from_slice(&dead_worker_id.to_le_bytes());
            payload.extend_from_slice(&dead_pid.to_le_bytes());
            payload.extend_from_slice(&detected_at_unix_ns.to_le_bytes());
            EVENT_KIND_DEAD_RECLAIM
        }
        PersistedEvent::LateIgnored {
            frame,
            worker_id,
            pid,
            detected_at_unix_ns,
        } => {
            payload.extend_from_slice(&frame.to_le_bytes());
            payload.extend_from_slice(&worker_id.to_le_bytes());
            payload.extend_from_slice(&pid.to_le_bytes());
            payload.extend_from_slice(&detected_at_unix_ns.to_le_bytes());
            EVENT_KIND_LATE_IGNORED
        }
        PersistedEvent::Corrupt(c) => {
            let p_str = c.path.to_string_lossy();
            let p_b = p_str.as_bytes();
            let r_b = c.reason.as_bytes();
            let has_frame: u8 = u8::from(c.frame.is_some());
            let frame_val: u32 = c.frame.unwrap_or(0);
            payload.push(has_frame);
            payload.extend_from_slice(&frame_val.to_le_bytes());
            payload.extend_from_slice(&c.byte_offset.to_le_bytes());
            payload.extend_from_slice(&(p_b.len() as u32).to_le_bytes());
            payload.extend_from_slice(&(r_b.len() as u32).to_le_bytes());
            payload.extend_from_slice(p_b);
            payload.extend_from_slice(r_b);
            EVENT_KIND_CORRUPT
        }
    };

    let mut frame_buf = Vec::with_capacity(9 + payload.len() + 4);
    frame_buf.extend_from_slice(EVENT_MAGIC);
    frame_buf.push(kind);
    frame_buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    frame_buf.extend_from_slice(&payload);
    let checksum = crc32(&frame_buf);
    frame_buf.extend_from_slice(&checksum.to_le_bytes());

    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(events_path)
        .map_err(|e| {
            JobError::io(
                format!("Failed to open events log {}", events_path.display()),
                e,
                "Check write permissions for the job directory.",
            )
        })?;
    write_all(&mut file, &frame_buf).map_err(|e| {
        JobError::io(
            format!("Failed to append event to {}", events_path.display()),
            e,
            "Check free disk space and permissions for the job directory.",
        )
    })
}

/// Read all valid CRC32-checked events from `events.log` starting at byte offset `from_offset`.
pub(crate) fn read_events(events_path: &Path, from_offset: usize) -> Vec<PersistedEvent> {
    let Ok(bytes) = fs::read(events_path) else {
        return Vec::new();
    };
    if from_offset >= bytes.len() {
        return Vec::new();
    }

    let mut out = Vec::new();
    let mut pos = from_offset;
    while pos + 13 <= bytes.len() {
        let kind = bytes[pos + 4];
        let len = u32::from_le_bytes(bytes[pos + 5..pos + 9].try_into().unwrap()) as usize;
        let end_payload = (pos + 9).saturating_add(len);
        let end_entry = end_payload.saturating_add(4);
        let valid = &bytes[pos..pos + 4] == EVENT_MAGIC
            && end_entry <= bytes.len()
            && bytes[end_payload..end_entry] == crc32(&bytes[pos..end_payload]).to_le_bytes();
        if !valid {
            // A process died while writing this event; the ones after it are still good.
            match find(&bytes, pos + 1, EVENT_MAGIC) {
                Some(next) => {
                    pos = next;
                    continue;
                }
                None => break,
            }
        }

        let p = &bytes[pos + 9..end_payload];
        match kind {
            EVENT_KIND_HANG if p.len() == 40 => {
                let frame = u32::from_le_bytes(p[0..4].try_into().unwrap());
                let worker_id = u64::from_le_bytes(p[4..12].try_into().unwrap());
                let pid = u32::from_le_bytes(p[12..16].try_into().unwrap());
                let elapsed_ns = u64::from_le_bytes(p[16..24].try_into().unwrap());
                let claimed_at_unix_ns = u64::from_le_bytes(p[24..32].try_into().unwrap());
                let detected_at_unix_ns = u64::from_le_bytes(p[32..40].try_into().unwrap());
                out.push(PersistedEvent::Hang(HangEvent {
                    frame,
                    worker_id,
                    pid,
                    elapsed: Duration::from_nanos(elapsed_ns),
                    claimed_at_unix_ns,
                    detected_at_unix_ns,
                }));
            }
            EVENT_KIND_DEAD_RECLAIM if p.len() == 24 => {
                out.push(PersistedEvent::DeadReclaim {
                    frame: u32::from_le_bytes(p[0..4].try_into().unwrap()),
                    dead_worker_id: u64::from_le_bytes(p[4..12].try_into().unwrap()),
                    dead_pid: u32::from_le_bytes(p[12..16].try_into().unwrap()),
                    detected_at_unix_ns: u64::from_le_bytes(p[16..24].try_into().unwrap()),
                });
            }
            EVENT_KIND_LATE_IGNORED if p.len() == 24 => {
                out.push(PersistedEvent::LateIgnored {
                    frame: u32::from_le_bytes(p[0..4].try_into().unwrap()),
                    worker_id: u64::from_le_bytes(p[4..12].try_into().unwrap()),
                    pid: u32::from_le_bytes(p[12..16].try_into().unwrap()),
                    detected_at_unix_ns: u64::from_le_bytes(p[16..24].try_into().unwrap()),
                });
            }
            EVENT_KIND_CORRUPT if p.len() >= 21 => {
                let has_frame = p[0] != 0;
                let frame_val = u32::from_le_bytes(p[1..5].try_into().unwrap());
                let byte_offset = u64::from_le_bytes(p[5..13].try_into().unwrap());
                let p_len = u32::from_le_bytes(p[13..17].try_into().unwrap()) as usize;
                let r_len = u32::from_le_bytes(p[17..21].try_into().unwrap()) as usize;
                if p.len() == 21 + p_len + r_len
                    && let (Ok(path_s), Ok(reason)) = (
                        std::str::from_utf8(&p[21..21 + p_len]),
                        std::str::from_utf8(&p[21 + p_len..]),
                    )
                {
                    out.push(PersistedEvent::Corrupt(CorruptRecord {
                        frame: if has_frame { Some(frame_val) } else { None },
                        path: PathBuf::from(path_s),
                        byte_offset,
                        code: ErrorCode::RecordDamaged,
                        reason: reason.to_string(),
                    }));
                }
            }
            _ => {}
        }
        pos = end_entry;
    }
    out
}

pub(crate) fn events_file_len(events_path: &Path) -> usize {
    fs::metadata(events_path)
        .map(|m| m.len() as usize)
        .unwrap_or(0)
}
