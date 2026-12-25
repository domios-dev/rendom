use rendom_core::{Error, Failure};
use std::fs::{self, File, OpenOptions, TryLockError};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Default upper bound when waiting for another writer's OS file lock on `clock.json`.
pub const DEFAULT_LOCK_TIMEOUT: Duration = Duration::from_secs(10);

/// RAII guard for an operating-system file lock on `clock.json`.
///
/// The OS kernel releases the lock automatically if the holding process dies.
pub struct ClockLockGuard {
    file: File,
}

impl Drop for ClockLockGuard {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

/// Companion lock file path beside `clock_path` (e.g. `.clock.json.lock`).
pub fn lock_path_for(clock_path: &Path) -> PathBuf {
    let parent = clock_path.parent().unwrap_or_else(|| Path::new("."));
    let name = clock_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("clock.json");
    parent.join(format!(".{name}.lock"))
}

/// Acquire an exclusive OS file lock for `clock_path`, waiting up to `timeout`.
/// Fails with `clock.busy` if another process still holds the lock after `timeout`.
pub fn lock_exclusive(clock_path: &Path, timeout: Duration) -> Result<ClockLockGuard, Error> {
    let lp = lock_path_for(clock_path);
    if let Some(parent) = lp.parent() {
        fs::create_dir_all(parent).map_err(|e| {
            Error::new(
                Failure::Engine,
                "clock.io",
                format!("cannot create lock directory {}: {e}", parent.display()),
                "check directory permissions and retry",
            )
        })?;
    }
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lp)
        .map_err(|e| {
            Error::new(
                Failure::Engine,
                "clock.io",
                format!("cannot open clock lock file {}: {e}", lp.display()),
                "check directory permissions and retry",
            )
        })?;
    acquire_with_timeout(file, true, clock_path, timeout)
}

/// Acquire a shared OS file lock for `clock_path` if the companion lock file already exists.
/// Never creates any file in read-only directories.
pub fn lock_shared_if_exists(
    clock_path: &Path,
    timeout: Duration,
) -> Result<Option<ClockLockGuard>, Error> {
    let lp = lock_path_for(clock_path);
    if !lp.exists() {
        return Ok(None);
    }
    let file = OpenOptions::new().read(true).open(&lp).map_err(|e| {
        Error::new(
            Failure::Engine,
            "clock.io",
            format!("cannot open clock lock file {}: {e}", lp.display()),
            "check directory permissions and retry",
        )
    })?;
    acquire_with_timeout(file, false, clock_path, timeout).map(Some)
}

fn acquire_with_timeout(
    file: File,
    exclusive: bool,
    clock_path: &Path,
    timeout: Duration,
) -> Result<ClockLockGuard, Error> {
    let deadline = Instant::now() + timeout;
    let mut backoff_ms = 1u64;
    loop {
        let res = if exclusive {
            file.try_lock()
        } else {
            file.try_lock_shared()
        };
        match res {
            Ok(()) => return Ok(ClockLockGuard { file }),
            Err(TryLockError::WouldBlock) => {
                let now = Instant::now();
                if now >= deadline {
                    let waited_ms = timeout.as_millis() as u64;
                    return Err(Error::new(
                        Failure::Conflict,
                        "clock.busy",
                        format!(
                            "clock file {} is locked by another writer (waited {waited_ms} ms)",
                            clock_path.display()
                        ),
                        "wait for the other writer to finish and retry",
                    ));
                }
                let remaining = deadline.saturating_duration_since(now);
                std::thread::sleep(Duration::from_millis(backoff_ms).min(remaining));
                backoff_ms = (backoff_ms * 2).min(16);
            }
            Err(TryLockError::Error(err)) => {
                return Err(Error::new(
                    Failure::Engine,
                    "clock.io",
                    format!(
                        "failed to acquire clock lock for {}: {err}",
                        clock_path.display()
                    ),
                    "check filesystem permissions and retry",
                ));
            }
        }
    }
}
