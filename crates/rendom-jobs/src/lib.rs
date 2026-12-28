//! A crash-safe, multi-process frame job queue with pipelined tickets and zero fixed waits.
//!
//! `rendom-jobs` knows only frame numbers, opaque caller-supplied frame identity bytes,
//! a job mode (`Full` or `Gentle`), and a drawing function (or lower-layer [`FrameTicket`]s).
//! Of the other `rendom-*` crates it uses only `rendom-files`; it knows no image, scene, or GPU types.
//!
//! # Two layers
//! - **Pipelined ticket layer** ([`JobQueue::claim`], [`JobQueue::try_claim`], [`FrameTicket`]):
//!   allows one process to hold up to `max_in_flight_per_worker` (default 3) frames under way
//!   at once and send tickets across threads so GPU drawing overlaps readback and disk I/O.
//! - **Simple loop layer** ([`JobQueue::run`], [`JobQueue::run_with_observer`]):
//!   built on top of the ticket layer for straightforward one-frame-at-a-time callers.

mod board;
#[cfg(test)]
mod crash_tests;
mod crc;
mod order;
mod queue;
mod record;
mod state;
mod sys;
mod types;

pub use crate::board::{
    BoardSnapshot, FARM_STATUS_SCHEMA, FarmCard, FarmMachine, FarmStatusSnapshot, FirstAction,
    JOB_ENTRY_SCHEMA, JobBoard, JobEntry, JobKind, JobStage, JobState, JobWhere,
    STALE_FARM_STATUS_MS, STALE_LOCAL_JOB_MS, StopAction, default_farm_status_path, now_unix_ms,
    parse_farm_status_json, remove_external_job_file, scene_jobs_dir, write_external_job_file,
};
pub use crate::record::recorded_frames;
pub use crate::queue::{ClaimStatus, FrameTicket, JobQueue};
pub use crate::types::{
    CorruptRecord, DrawContext, DrawError, ErrorCode, FailedFrame, FrameOrder, FrameRecord,
    FrameSpec, HangEvent, JobConfig, JobError, JobEvent, JobMode, JobPlan, JobSpec, MissingOutput,
    OutputCheck, Progress, QueueTiming, RunReport, StopHandle, TicketFail, TicketFinish,
};
