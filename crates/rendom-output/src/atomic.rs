use crate::{OutputError, OutputErrorCode};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Prefix used for all temporary files created in the destination directory before atomic rename.
pub const TEMP_FILE_PREFIX: &str = "._tmp_rendom_";

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Returns `true` if `file_name` is a temporary file created by `rendom-output`.
pub fn is_temp_file_name(file_name: &str) -> bool {
    file_name.starts_with(TEMP_FILE_PREFIX)
}

/// Builds a unique temporary path in the same directory as `final_path`.
///
/// The temporary filename preserves the original filename (and therefore extension) as a suffix,
/// so tools like `ffmpeg` still infer the container format while the file stays clearly marked temporary.
pub fn temp_path_for(final_path: &Path) -> Result<PathBuf, OutputError> {
    let file_name = final_path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| {
            OutputError::new(
                OutputErrorCode::OutputInvalidPath,
                format!("output path '{}' has no valid file name", final_path.display()),
                "Provide a file path ending in a valid UTF-8 filename (e.g. f_00000.png).",
                Some(final_path.to_path_buf()),
            )
        })?;
    let parent = final_path.parent().unwrap_or_else(|| Path::new("."));
    let parent = if parent.as_os_str().is_empty() {
        Path::new(".")
    } else {
        parent
    };
    let pid = std::process::id();
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    Ok(parent.join(format!("{TEMP_FILE_PREFIX}{pid}_{seq}_{file_name}")))
}

/// Writes a file atomically: creates a temporary file in the same directory, writes, flushes,
/// optionally syncs to disk, closes the handle, and renames it to `final_path`.
///
/// If writing or renaming fails, the temporary file is removed best-effort and `final_path`
/// is never left half-written.
pub fn write_atomically<F>(
    final_path: &Path,
    sync_to_disk: bool,
    write_fn: F,
) -> Result<(), OutputError>
where
    F: FnOnce(&mut File) -> Result<(), OutputError>,
{
    let tmp_path = temp_path_for(final_path)?;
    let parent = tmp_path.parent().unwrap_or_else(|| Path::new("."));

    if !parent.as_os_str().is_empty() && !parent.exists() {
        fs::create_dir_all(parent)
            .map_err(|e| OutputError::from_io(e, parent, "create output directory"))?;
    }

    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_path)
        .map_err(|e| OutputError::from_io(e, &tmp_path, "create temporary file"))?;

    let write_res = (|| -> Result<(), OutputError> {
        write_fn(&mut file)?;
        file.flush()
            .map_err(|e| OutputError::from_io(e, &tmp_path, "flush temporary file"))?;
        if sync_to_disk {
            file.sync_all()
                .map_err(|e| OutputError::from_io(e, &tmp_path, "sync temporary file to disk"))?;
        }
        Ok(())
    })();

    // Close the file handle before renaming or cleaning up (required on Windows).
    drop(file);

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(err) = fs::rename(&tmp_path, final_path) {
        let _ = fs::remove_file(&tmp_path);
        let mapped = OutputError::from_io(err, final_path, "atomic rename into final path");
        return Err(if matches!(
            mapped.code,
            OutputErrorCode::OutputDiskFull | OutputErrorCode::OutputPermissionDenied
        ) {
            mapped
        } else {
            OutputError::new(
                OutputErrorCode::OutputAtomicCommitFailed,
                mapped.message,
                "Ensure the target path is not a directory or locked by another process, then retry.",
                Some(final_path.to_path_buf()),
            )
        });
    }

    Ok(())
}

/// Removes leftover `._tmp_rendom_*` temporary files in `dir` (for example after a hard crash).
/// Returns the number of temporary files removed.
pub fn cleanup_temp_files(dir: &Path) -> Result<usize, OutputError> {
    if !dir.exists() {
        return Ok(0);
    }
    let mut removed = 0usize;
    let entries =
        fs::read_dir(dir).map_err(|e| OutputError::from_io(e, dir, "read directory for cleanup"))?;
    for entry in entries {
        let entry = entry.map_err(|e| OutputError::from_io(e, dir, "iterate directory entry"))?;
        let name = entry.file_name();
        if let Some(s) = name.to_str()
            && is_temp_file_name(s)
            && fs::remove_file(entry.path()).is_ok()
        {
            removed += 1;
        }
    }
    Ok(removed)
}
