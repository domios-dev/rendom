//! Automated quality and integrity checks on rendered frames and sequences.
//!
//! Every check returns a [`CheckResult`] carrying numeric metrics, a [`Verdict`],
//! and actionable [`CheckFinding`] diagnostics that serialize cleanly to JSON.

mod brightness;
mod detail;
mod integrity;
mod preview_final;
mod reference;
mod region;
mod report;
mod stats;

pub use brightness::{
    BrightnessJumpConfig, BrightnessJumpMetrics, BrightnessJumpRecord, BrightnessSample,
    check_brightness_jumps, check_images_brightness_jumps,
};
pub use detail::{FineDetailConfig, FineDetailMetrics, check_fine_detail};
pub use integrity::{
    FrameIntegrityMetrics, IntegrityConfig, SequenceIntegrityMetrics, check_frame,
    check_frame_file, check_frame_image, check_sequence_integrity,
};
pub use preview_final::{PreviewFinalConfig, PreviewFinalMetrics, check_preview_vs_final};
pub use reference::{ReferenceDiffConfig, ReferenceDiffMetrics, check_reference_diff};
pub use region::{
    BlockGridFrame, RegionBox, RegionGlitchConfig, RegionGlitchMetrics, RegionGlitchRecord,
    check_region_glitches, check_region_glitches_from_grids, extract_block_grid,
};
pub use report::{CheckFinding, CheckResult, Verdict};
pub use stats::{
    FrameStats, FrameStatsConfig, FrameStatsLimits, check_frame_stats, compute_frame_stats,
};
