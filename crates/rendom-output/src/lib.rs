//! Atomic PNG, multi-layer EXR, and `ffmpeg` video output written off the render thread.
//!
//! Every file is written to a temporary file in the same directory and renamed only after
//! flushing and syncing, so a half-written frame can never appear under a final name.

mod atomic;
mod error;
mod exr_io;
mod png_io;
mod video;
mod writer;

pub use atomic::{
    TEMP_FILE_PREFIX, cleanup_temp_files, is_temp_file_name, rescue_finished_videos, temp_path_for,
    write_atomically,
};
pub use error::{OutputError, OutputErrorCode};
pub use exr_io::{
    ExrCompression, ExrWriteOptions, encode_exr_to_writer, read_exr, read_exr_from_reader,
    write_exr, write_exr_image,
};
pub use png_io::{
    PngCompression, PngWriteOptions, encode_png_to_writer, read_png, read_png_from_reader,
    write_png,
};
pub use video::{
    HardwareEncoder, RawPixelFormat, VideoCodec, VideoColorTags, VideoConfig, VideoEncodeSummary,
    VideoEncoder, VideoFrameReader, VideoPipe, VideoPipeConfig, VideoPipeSummary, VideoProbe,
    detect_nvenc_encoder, encode_png_sequence_to_video, frame_file_size, probe_video,
};
pub use writer::{
    DiskWriteBackend, FrameWriteJob, FrameWriteReceipt, FrameWriter, FrameWriterConfig,
    FrameWriterStats, OutputTarget, WriteBackend,
};
