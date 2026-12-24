use crate::error::StoreError;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::path::Path;
use std::time::{Duration, Instant};

/// Default upper bound when waiting for another writer's OS file lock.
pub const DEFAULT_LOCK_TIMEOUT: Duration = Duration::from_secs(10);

/// RAII guard for an operating-system file lock (`std::fs::File::try_lock` / `try_lock_shared`).
///
/// The operating system kernel automatically releases the lock when the guard is dropped
/// or if the owning process terminates abruptly.
pub struct FileLockGuard {
    file: File,
}

impl Drop for FileLockGuard {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

/// Acquire an exclusive OS file lock on `lock_path`, waiting up to `timeout`.
/// Fails with `scene.busy` if the lock cannot be acquired within `timeout`.
pub fn lock_exclusive(
    lock_path: &Path,
    scene_path: &Path,
    timeout: Duration,
) -> Result<FileLockGuard, StoreError> {
    if let Some(parent) = lock_path.parent() {
        fs::create_dir_all(parent).map_err(|e| StoreError::io("create lock directory", e))?;
    }
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(lock_path)
        .map_err(|e| StoreError::io(&format!("open lock file {}", lock_path.display()), e))?;

    acquire_with_timeout(file, true, scene_path, timeout)
}

/// Acquire a shared OS file lock on `lock_path` if the lock file already exists.
/// Does not create any file on disk (preserving read-only and dry-run guarantees).
pub fn lock_shared_if_exists(
    lock_path: &Path,
    scene_path: &Path,
    timeout: Duration,
) -> Result<Option<FileLockGuard>, StoreError> {
    if !lock_path.exists() {
        return Ok(None);
    }
    let file = OpenOptions::new()
        .read(true)
        .open(lock_path)
        .map_err(|e| StoreError::io(&format!("open lock file {}", lock_path.display()), e))?;

    acquire_with_timeout(file, false, scene_path, timeout).map(Some)
}

fn acquire_with_timeout(
    file: File,
    exclusive: bool,
    scene_path: &Path,
    timeout: Duration,
) -> Result<FileLockGuard, StoreError> {
    let deadline = Instant::now() + timeout;
    let mut backoff_ms = 1u64;
    loop {
        let res = if exclusive {
            file.try_lock()
        } else {
            file.try_lock_shared()
        };
        match res {
            Ok(()) => return Ok(FileLockGuard { file }),
            Err(TryLockError::WouldBlock) => {
                let now = Instant::now();
                if now >= deadline {
                    return Err(StoreError::busy(scene_path, timeout));
                }
                let remaining = deadline.saturating_duration_since(now);
                std::thread::sleep(Duration::from_millis(backoff_ms).min(remaining));
                // Who has waited long must not ask less often than who comes back at once.
                backoff_ms = 2;
            }
            Err(TryLockError::Error(err)) => {
                return Err(StoreError::io("acquire scene file lock", err));
            }
        }
    }
}
