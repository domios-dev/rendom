use crate::error::StoreError;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Chunk size used when writing temporary files before atomic rename.
pub const WRITE_CHUNK_BYTES: usize = 64 * 1024;

/// Optional observer called during an atomic write.
///
/// Used in crash-safety tests so a parent process can observe the exact temporary
/// file path while bytes are being written and terminate the writer by PID before
/// the atomic rename occurs.
pub trait AtomicWriteObserver {
    /// Invoked after a chunk has been written and flushed to the temporary file,
    /// before the temporary file is closed and renamed over the target.
    fn on_chunk_written(&self, temp_path: &Path, chunks_written: usize, bytes_written: usize);
}

/// Write `bytes` to `target` atomically:
/// 1. Create a uniquely named temporary file in `target`'s parent directory.
/// 2. Write all bytes in chunks, flush, and `sync_all`.
/// 3. Close the temporary file handle.
/// 4. Atomically rename the temporary file onto `target`.
///
/// On failure, removes the temporary file so no partial file ever appears under `target`.
pub fn atomic_write(target: &Path, bytes: &[u8]) -> Result<(), StoreError> {
    atomic_write_observed(target, bytes, None)
}

/// Same as [`atomic_write`], with an optional [`AtomicWriteObserver`].
pub fn atomic_write_observed(
    target: &Path,
    bytes: &[u8],
    observer: Option<&dyn AtomicWriteObserver>,
) -> Result<(), StoreError> {
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|e| StoreError::io("create parent directory", e))?;

    let file_name = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("scene.json");
    let pid = std::process::id();
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path: PathBuf = parent.join(format!(".{file_name}.tmp.{pid}.{seq}"));

    let write_res = (|| -> Result<(), std::io::Error> {
        let mut file = File::create(&tmp_path)?;
        let mut written = 0usize;
        if bytes.is_empty() {
            file.flush()?;
            if let Some(obs) = observer {
                obs.on_chunk_written(&tmp_path, 0, 0);
            }
        } else {
            for (idx, chunk) in bytes.chunks(WRITE_CHUNK_BYTES).enumerate() {
                file.write_all(chunk)?;
                written += chunk.len();
                if let Some(obs) = observer {
                    file.flush()?;
                    obs.on_chunk_written(&tmp_path, idx + 1, written);
                }
            }
            file.flush()?;
        }
        file.sync_all()?;
        // Drop handle before rename (required on Windows).
        drop(file);
        rename_replacing(&tmp_path, target)?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(StoreError::io(
            &format!("atomic write {}", target.display()),
            err,
        ));
    }

    Ok(())
}

fn rename_replacing(from: &Path, to: &Path) -> Result<(), std::io::Error> {
    let mut attempt = 0u32;
    loop {
        match fs::rename(from, to) {
            Ok(()) => return Ok(()),
            Err(err)
                if cfg!(windows)
                    && err.kind() == std::io::ErrorKind::PermissionDenied
                    && attempt < 5 =>
            {
                attempt += 1;
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Err(err) => return Err(err),
        }
    }
}
