use rendom_image::ImageError;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::io;
use std::path::PathBuf;

/// Machine-readable error codes for `rendom-output` (lower case with a dot).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OutputErrorCode {
    #[serde(rename = "output.disk_full")]
    OutputDiskFull,
    #[serde(rename = "output.permission_denied")]
    OutputPermissionDenied,
    #[serde(rename = "output.invalid_path")]
    OutputInvalidPath,
    #[serde(rename = "output.invalid_image")]
    OutputInvalidImage,
    #[serde(rename = "output.unsupported_format")]
    OutputUnsupportedFormat,
    #[serde(rename = "output.encode_failed")]
    OutputEncodeFailed,
    #[serde(rename = "output.decode_failed")]
    OutputDecodeFailed,
    #[serde(rename = "output.atomic_commit_failed")]
    OutputAtomicCommitFailed,
    #[serde(rename = "output.ffmpeg_not_found")]
    OutputFfmpegNotFound,
    #[serde(rename = "output.ffmpeg_failed")]
    OutputFfmpegFailed,
    #[serde(rename = "output.writer_closed")]
    OutputWriterClosed,
    #[serde(rename = "output.io_error")]
    OutputIoError,
}

impl OutputErrorCode {
    /// Returns the canonical string code (e.g. `"output.disk_full"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OutputDiskFull => "output.disk_full",
            Self::OutputPermissionDenied => "output.permission_denied",
            Self::OutputInvalidPath => "output.invalid_path",
            Self::OutputInvalidImage => "output.invalid_image",
            Self::OutputUnsupportedFormat => "output.unsupported_format",
            Self::OutputEncodeFailed => "output.encode_failed",
            Self::OutputDecodeFailed => "output.decode_failed",
            Self::OutputAtomicCommitFailed => "output.atomic_commit_failed",
            Self::OutputFfmpegNotFound => "output.ffmpeg_not_found",
            Self::OutputFfmpegFailed => "output.ffmpeg_failed",
            Self::OutputWriterClosed => "output.writer_closed",
            Self::OutputIoError => "output.io_error",
        }
    }
}

/// Structured output error carrying a stable code, human-readable message, and concrete next step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputError {
    pub code: OutputErrorCode,
    pub message: String,
    pub next_step: String,
    pub path: Option<PathBuf>,
}

impl OutputError {
    /// Creates a new structured error.
    pub fn new(
        code: OutputErrorCode,
        message: impl Into<String>,
        next_step: impl Into<String>,
        path: Option<PathBuf>,
    ) -> Self {
        Self {
            code,
            message: message.into(),
            next_step: next_step.into(),
            path,
        }
    }

    /// Maps an `std::io::Error` into an `OutputError` with a specific code and actionable next step.
    pub fn from_io(err: io::Error, path: impl Into<PathBuf>, context: &str) -> Self {
        let path = path.into();
        let raw = err.raw_os_error();
        let is_disk_full =
            err.kind() == io::ErrorKind::StorageFull || matches!(raw, Some(112 | 39 | 28)); // Win ERROR_DISK_FULL(112), ERROR_HANDLE_DISK_FULL(39), POSIX ENOSPC(28)
        let is_perm_denied =
            err.kind() == io::ErrorKind::PermissionDenied || matches!(raw, Some(5 | 32 | 13)); // Win ERROR_ACCESS_DENIED(5), ERROR_SHARING_VIOLATION(32), POSIX EACCES(13)

        if is_disk_full {
            Self::new(
                OutputErrorCode::OutputDiskFull,
                format!(
                    "{context} failed for '{}': disk full ({err})",
                    path.display()
                ),
                "Free disk space (keep at least 35 GB free on C:) or choose an output folder on another drive, then retry.",
                Some(path),
            )
        } else if is_perm_denied {
            Self::new(
                OutputErrorCode::OutputPermissionDenied,
                format!(
                    "{context} failed for '{}': write refused ({err})",
                    path.display()
                ),
                "Check folder permissions, read-only attributes, or processes locking the destination path, then retry.",
                Some(path),
            )
        } else {
            Self::new(
                OutputErrorCode::OutputIoError,
                format!("{context} failed for '{}': {err}", path.display()),
                "Verify the output directory exists, is writable, and has enough free space, then retry.",
                Some(path),
            )
        }
    }
}

impl fmt::Display for OutputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{}] {} (next step: {})",
            self.code.as_str(),
            self.message,
            self.next_step
        )
    }
}

impl std::error::Error for OutputError {}

impl From<ImageError> for OutputError {
    fn from(err: ImageError) -> Self {
        Self::new(
            OutputErrorCode::OutputInvalidImage,
            err.to_string(),
            err.next_step(),
            None,
        )
    }
}
