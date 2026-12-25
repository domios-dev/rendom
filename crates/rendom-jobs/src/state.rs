//! Compact binary coordination state (`queue.state`) with per-header and per-slot CRC32.
//!
//! Each slot is fixed at 80 bytes so claiming, heartbeating, completing, or failing a single
//! frame updates only 80 bytes + 160-byte header under the short `queue.lock`.

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crate::crc::crc32;
use crate::sys::write_all;
use crate::types::{JobError, JobMode};

const STATE_MAGIC: &[u8; 4] = b"RJQ1";
const STATE_VERSION: u16 = 1;
pub(crate) const HEADER_SIZE: usize = 160;
pub(crate) const SLOT_SIZE: usize = 80;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum SlotState {
    Open = 0,
    Claimed = 1,
    Done = 2,
    Failed = 3,
}

impl SlotState {
    fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Open),
            1 => Some(Self::Claimed),
            2 => Some(Self::Done),
            3 => Some(Self::Failed),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct QueueHeader {
    pub(crate) mode: JobMode,
    pub(crate) job_stop_requested: bool,
    pub(crate) num_frames: u32,
    pub(crate) max_attempts: u32,
    pub(crate) hang_timeout_ns: u64,
    pub(crate) spec_hash_lo: u64,
    pub(crate) spec_hash_hi: u64,
    pub(crate) state_gen: u64,
    pub(crate) next_worker_id: u64,
    pub(crate) next_claim_token: u64,
    pub(crate) done_count: u64,
    pub(crate) failed_count: u64,
    pub(crate) in_flight_count: u64,
    pub(crate) session_start_unix_ns: u64,
    pub(crate) session_last_done_unix_ns: u64,
    pub(crate) session_done_count: u64,
    pub(crate) late_results_ignored: u64,
    pub(crate) reclaimed_from_dead: u64,
    pub(crate) hang_events_count: u64,
    pub(crate) next_scan_cursor: u32,
}

impl QueueHeader {
    pub(crate) fn encode(&self) -> [u8; HEADER_SIZE] {
        let mut buf = [0u8; HEADER_SIZE];
        buf[0..4].copy_from_slice(STATE_MAGIC);
        buf[4..6].copy_from_slice(&STATE_VERSION.to_le_bytes());
        buf[6] = self.mode.to_u8();
        buf[7] = u8::from(self.job_stop_requested);
        buf[8..12].copy_from_slice(&self.num_frames.to_le_bytes());
        buf[12..16].copy_from_slice(&self.max_attempts.to_le_bytes());
        buf[16..24].copy_from_slice(&self.hang_timeout_ns.to_le_bytes());
        buf[24..32].copy_from_slice(&self.spec_hash_lo.to_le_bytes());
        buf[32..40].copy_from_slice(&self.spec_hash_hi.to_le_bytes());
        buf[40..48].copy_from_slice(&self.state_gen.to_le_bytes());
        buf[48..56].copy_from_slice(&self.next_worker_id.to_le_bytes());
        buf[56..64].copy_from_slice(&self.next_claim_token.to_le_bytes());
        buf[64..72].copy_from_slice(&self.done_count.to_le_bytes());
        buf[72..80].copy_from_slice(&self.failed_count.to_le_bytes());
        buf[80..88].copy_from_slice(&self.in_flight_count.to_le_bytes());
        buf[88..96].copy_from_slice(&self.session_start_unix_ns.to_le_bytes());
        buf[96..104].copy_from_slice(&self.session_last_done_unix_ns.to_le_bytes());
        buf[104..112].copy_from_slice(&self.session_done_count.to_le_bytes());
        buf[112..120].copy_from_slice(&self.late_results_ignored.to_le_bytes());
        buf[120..128].copy_from_slice(&self.reclaimed_from_dead.to_le_bytes());
        buf[128..136].copy_from_slice(&self.hang_events_count.to_le_bytes());
        buf[136..140].copy_from_slice(&self.next_scan_cursor.to_le_bytes());
        let checksum = crc32(&buf[..HEADER_SIZE - 4]);
        buf[HEADER_SIZE - 4..HEADER_SIZE].copy_from_slice(&checksum.to_le_bytes());
        buf
    }

    pub(crate) fn decode(buf: &[u8]) -> Option<Self> {
        if buf.len() < HEADER_SIZE || &buf[0..4] != STATE_MAGIC {
            return None;
        }
        let version = u16::from_le_bytes([buf[4], buf[5]]);
        if version != STATE_VERSION {
            return None;
        }
        let stored_crc = u32::from_le_bytes(buf[HEADER_SIZE - 4..HEADER_SIZE].try_into().ok()?);
        if stored_crc != crc32(&buf[..HEADER_SIZE - 4]) {
            return None;
        }
        let mode = JobMode::from_u8(buf[6])?;
        Some(Self {
            mode,
            job_stop_requested: buf[7] != 0,
            num_frames: u32::from_le_bytes(buf[8..12].try_into().ok()?),
            max_attempts: u32::from_le_bytes(buf[12..16].try_into().ok()?),
            hang_timeout_ns: u64::from_le_bytes(buf[16..24].try_into().ok()?),
            spec_hash_lo: u64::from_le_bytes(buf[24..32].try_into().ok()?),
            spec_hash_hi: u64::from_le_bytes(buf[32..40].try_into().ok()?),
            state_gen: u64::from_le_bytes(buf[40..48].try_into().ok()?),
            next_worker_id: u64::from_le_bytes(buf[48..56].try_into().ok()?),
            next_claim_token: u64::from_le_bytes(buf[56..64].try_into().ok()?),
            done_count: u64::from_le_bytes(buf[64..72].try_into().ok()?),
            failed_count: u64::from_le_bytes(buf[72..80].try_into().ok()?),
            in_flight_count: u64::from_le_bytes(buf[80..88].try_into().ok()?),
            session_start_unix_ns: u64::from_le_bytes(buf[88..96].try_into().ok()?),
            session_last_done_unix_ns: u64::from_le_bytes(buf[96..104].try_into().ok()?),
            session_done_count: u64::from_le_bytes(buf[104..112].try_into().ok()?),
            late_results_ignored: u64::from_le_bytes(buf[112..120].try_into().ok()?),
            reclaimed_from_dead: u64::from_le_bytes(buf[120..128].try_into().ok()?),
            hang_events_count: u64::from_le_bytes(buf[128..136].try_into().ok()?),
            next_scan_cursor: u32::from_le_bytes(buf[136..140].try_into().ok()?),
        })
    }
}

#[derive(Debug, Clone)]
pub(crate) struct FrameSlot {
    pub(crate) frame: u32,
    pub(crate) state: SlotState,
    /// How often a holder of this frame was reported as hung: after the first time the frame
    /// goes to another worker, after the second it stays where it is until it is given up.
    pub(crate) hangs: u8,
    pub(crate) pid: u32,
    pub(crate) draw_failures: u32,
    pub(crate) claim_token: u64,
    pub(crate) worker_id: u64,
    pub(crate) process_start_time: u64,
    pub(crate) claimed_at_unix_ns: u64,
    pub(crate) last_heartbeat_unix_ns: u64,
    pub(crate) identity_hash: u64,
    pub(crate) duration_ns: u64,
    pub(crate) total_attempts: u32,
}

impl FrameSlot {
    pub(crate) fn new_open(frame: u32, identity_hash: u64) -> Self {
        Self {
            frame,
            state: SlotState::Open,
            hangs: 0,
            pid: 0,
            draw_failures: 0,
            claim_token: 0,
            worker_id: 0,
            process_start_time: 0,
            claimed_at_unix_ns: 0,
            last_heartbeat_unix_ns: 0,
            identity_hash,
            duration_ns: 0,
            total_attempts: 0,
        }
    }

    pub(crate) fn new_done(
        frame: u32,
        identity_hash: u64,
        worker_id: u64,
        pid: u32,
        duration_ns: u64,
        attempt: u32,
    ) -> Self {
        Self {
            frame,
            state: SlotState::Done,
            hangs: 0,
            pid,
            draw_failures: 0,
            claim_token: 0,
            worker_id,
            process_start_time: 0,
            claimed_at_unix_ns: 0,
            last_heartbeat_unix_ns: 0,
            identity_hash,
            duration_ns,
            total_attempts: attempt,
        }
    }

    pub(crate) fn encode(&self) -> [u8; SLOT_SIZE] {
        let mut buf = [0u8; SLOT_SIZE];
        buf[0..4].copy_from_slice(&self.frame.to_le_bytes());
        buf[4] = self.state as u8;
        buf[5] = self.hangs;
        buf[8..12].copy_from_slice(&self.pid.to_le_bytes());
        buf[12..16].copy_from_slice(&self.draw_failures.to_le_bytes());
        buf[16..24].copy_from_slice(&self.claim_token.to_le_bytes());
        buf[24..32].copy_from_slice(&self.worker_id.to_le_bytes());
        buf[32..40].copy_from_slice(&self.process_start_time.to_le_bytes());
        buf[40..48].copy_from_slice(&self.claimed_at_unix_ns.to_le_bytes());
        buf[48..56].copy_from_slice(&self.last_heartbeat_unix_ns.to_le_bytes());
        buf[56..64].copy_from_slice(&self.identity_hash.to_le_bytes());
        buf[64..72].copy_from_slice(&self.duration_ns.to_le_bytes());
        buf[72..76].copy_from_slice(&self.total_attempts.to_le_bytes());
        let checksum = crc32(&buf[..SLOT_SIZE - 4]);
        buf[SLOT_SIZE - 4..SLOT_SIZE].copy_from_slice(&checksum.to_le_bytes());
        buf
    }

    pub(crate) fn decode(buf: &[u8]) -> Option<Self> {
        if buf.len() < SLOT_SIZE {
            return None;
        }
        let stored_crc = u32::from_le_bytes(buf[SLOT_SIZE - 4..SLOT_SIZE].try_into().ok()?);
        if stored_crc != crc32(&buf[..SLOT_SIZE - 4]) {
            return None;
        }
        let state = SlotState::from_u8(buf[4])?;
        Some(Self {
            frame: u32::from_le_bytes(buf[0..4].try_into().ok()?),
            state,
            hangs: buf[5],
            pid: u32::from_le_bytes(buf[8..12].try_into().ok()?),
            draw_failures: u32::from_le_bytes(buf[12..16].try_into().ok()?),
            claim_token: u64::from_le_bytes(buf[16..24].try_into().ok()?),
            worker_id: u64::from_le_bytes(buf[24..32].try_into().ok()?),
            process_start_time: u64::from_le_bytes(buf[32..40].try_into().ok()?),
            claimed_at_unix_ns: u64::from_le_bytes(buf[40..48].try_into().ok()?),
            last_heartbeat_unix_ns: u64::from_le_bytes(buf[48..56].try_into().ok()?),
            identity_hash: u64::from_le_bytes(buf[56..64].try_into().ok()?),
            duration_ns: u64::from_le_bytes(buf[64..72].try_into().ok()?),
            total_attempts: u32::from_le_bytes(buf[72..76].try_into().ok()?),
        })
    }
}

pub(crate) fn slot_offset(slot_index: usize) -> u64 {
    (HEADER_SIZE + slot_index * SLOT_SIZE) as u64
}

/// Write a complete `queue.state` in place (preserving the file inode across open handles).
/// Must be called while holding `queue.lock`. If a crash occurs mid-write, header/slot CRC32
/// detects it on reopen and rebuilds `queue.state` from `records.log`.
pub(crate) fn write_full_state_in_place(
    file: &mut File,
    header: &QueueHeader,
    slots: &[FrameSlot],
) -> Result<(), JobError> {
    let mut buf = Vec::with_capacity(HEADER_SIZE + slots.len() * SLOT_SIZE);
    buf.extend_from_slice(&header.encode());
    for slot in slots {
        buf.extend_from_slice(&slot.encode());
    }
    file.seek(SeekFrom::Start(0)).map_err(|e| {
        JobError::io(
            "Failed to seek queue.state for full write",
            e,
            "Check disk space and write permissions in the job directory.",
        )
    })?;
    write_all(file, &buf).map_err(|e| {
        JobError::io(
            "Failed to write queue.state",
            e,
            "Check disk space and write permissions in the job directory.",
        )
    })?;
    file.set_len(buf.len() as u64).map_err(|e| {
        JobError::io(
            "Failed to set queue.state length",
            e,
            "Check disk space and write permissions in the job directory.",
        )
    })
}

/// Read the header from `queue.state`. Returns `Ok(None)` if absent or corrupt.
pub(crate) fn read_header_only(file: &mut File) -> Result<Option<QueueHeader>, JobError> {
    file.seek(SeekFrom::Start(0)).map_err(|e| {
        JobError::io(
            "Failed to seek queue.state header",
            e,
            "Check disk health and permissions in the job directory.",
        )
    })?;
    let mut buf = [0u8; HEADER_SIZE];
    match file.read_exact(&mut buf) {
        Ok(()) => Ok(QueueHeader::decode(&buf)),
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(None),
        Err(e) => Err(JobError::io(
            "Failed to read queue.state header",
            e,
            "Check disk health and permissions in the job directory.",
        )),
    }
}

/// Read a single slot at `slot_index` from `queue.state`.
pub(crate) fn read_slot(file: &mut File, slot_index: usize) -> Result<Option<FrameSlot>, JobError> {
    file.seek(SeekFrom::Start(slot_offset(slot_index)))
        .map_err(|e| {
            JobError::io(
                "Failed to seek queue.state slot",
                e,
                "Check disk health and permissions in the job directory.",
            )
        })?;
    let mut buf = [0u8; SLOT_SIZE];
    match file.read_exact(&mut buf) {
        Ok(()) => Ok(FrameSlot::decode(&buf)),
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(None),
        Err(e) => Err(JobError::io(
            "Failed to read queue.state slot",
            e,
            "Check disk health and permissions in the job directory.",
        )),
    }
}

pub(crate) type FullState = (QueueHeader, Vec<Option<FrameSlot>>);

/// Number of done, failed and claimed frames, counted from the slots of `queue.state`.
pub(crate) fn count_slots(state: &[u8]) -> (u64, u64, u64) {
    let (mut done, mut failed, mut claimed) = (0, 0, 0);
    for slot in state[HEADER_SIZE..].as_chunks::<SLOT_SIZE>().0 {
        match SlotState::from_u8(slot[4]) {
            Some(SlotState::Done) => done += 1,
            Some(SlotState::Failed) => failed += 1,
            Some(SlotState::Claimed) => claimed += 1,
            Some(SlotState::Open) | None => {}
        }
    }
    (done, failed, claimed)
}

/// Read all bytes of `queue.state`, whatever they hold.
pub(crate) fn read_state_bytes(file: &mut File) -> Result<Vec<u8>, JobError> {
    file.seek(SeekFrom::Start(0)).map_err(|e| {
        JobError::io(
            "Failed to seek queue.state",
            e,
            "Check disk health and permissions in the job directory.",
        )
    })?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).map_err(|e| {
        JobError::io(
            "Failed to read queue.state",
            e,
            "Check disk health and permissions in the job directory.",
        )
    })?;
    Ok(bytes)
}

/// Read raw `queue.state` bytes and decode+validate the header only.
/// Callers can inspect individual slots lazily with [`FrameSlot::decode`] for O(active) CRC work.
pub(crate) fn read_raw_state(file: &mut File) -> Result<Option<(QueueHeader, Vec<u8>)>, JobError> {
    let bytes = read_state_bytes(file)?;
    if bytes.len() < HEADER_SIZE {
        return Ok(None);
    }
    let Some(header) = QueueHeader::decode(&bytes[..HEADER_SIZE]) else {
        return Ok(None);
    };
    let expected_len = HEADER_SIZE + (header.num_frames as usize) * SLOT_SIZE;
    if bytes.len() != expected_len {
        return Ok(None);
    }
    Ok(Some((header, bytes)))
}

/// Read the entire `queue.state` file into `(header, slots)`.
/// Returns `Ok(None)` if the file is missing, truncated, or its header CRC fails.
pub(crate) fn read_full_state(file: &mut File) -> Result<Option<FullState>, JobError> {
    let Some((header, bytes)) = read_raw_state(file)? else {
        return Ok(None);
    };
    let mut slots = Vec::with_capacity(header.num_frames as usize);
    for i in 0..header.num_frames as usize {
        let start = HEADER_SIZE + i * SLOT_SIZE;
        slots.push(FrameSlot::decode(&bytes[start..start + SLOT_SIZE]));
    }
    Ok(Some((header, slots)))
}

/// Write only the 160-byte header in place.
pub(crate) fn write_header(file: &mut File, header: &QueueHeader) -> Result<(), JobError> {
    file.seek(SeekFrom::Start(0)).map_err(|e| {
        JobError::io(
            "Failed to seek queue.state header for write",
            e,
            "Check disk space and permissions in the job directory.",
        )
    })?;
    write_all(file, &header.encode()).map_err(|e| {
        JobError::io(
            "Failed to write queue.state header",
            e,
            "Check disk space and permissions in the job directory.",
        )
    })
}

/// Write a single 80-byte slot in place.
pub(crate) fn write_slot(
    file: &mut File,
    slot_index: usize,
    slot: &FrameSlot,
) -> Result<(), JobError> {
    file.seek(SeekFrom::Start(slot_offset(slot_index)))
        .map_err(|e| {
            JobError::io(
                "Failed to seek queue.state slot for write",
                e,
                "Check disk space and permissions in the job directory.",
            )
        })?;
    write_all(file, &slot.encode()).map_err(|e| {
        JobError::io(
            "Failed to write queue.state slot",
            e,
            "Check disk space and permissions in the job directory.",
        )
    })
}

/// Open or create `queue.state` for random read/write access (never truncating).
pub(crate) fn open_state_rw(state_path: &Path) -> Result<File, JobError> {
    OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(state_path)
        .map_err(|e| {
            JobError::io(
                format!("Failed to open {}", state_path.display()),
                e,
                "Check that the job directory exists and is writable.",
            )
        })
}
