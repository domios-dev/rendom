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

    let mut open_opts = OpenOptions::new();
    open_opts.write(true).create_new(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // Share read/write but omit FILE_SHARE_DELETE so another process cannot unlink an open temp file.
        open_opts.share_mode(1 | 2);
    }
    let mut file = open_opts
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

    if let Err(err) = rendom_files::replace(&tmp_path, final_path) {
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

/// Parses the owning process ID from a temporary filename formatted as `._tmp_rendom_<pid>_<seq>_<name>`.
fn temp_file_pid(file_name: &str) -> Option<u32> {
    let rest = file_name.strip_prefix(TEMP_FILE_PREFIX)?;
    let pid_str = rest.split('_').next()?;
    pid_str.parse::<u32>().ok()
}

/// Returns `true` if the OS reports that `pid` is still alive (or inaccessible because it exists).
fn is_process_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    if pid == std::process::id() {
        return true;
    }
    #[cfg(windows)]
    {
        is_process_alive_windows(pid)
    }
    #[cfg(unix)]
    {
        is_process_alive_unix(pid)
    }
    #[cfg(not(any(windows, unix)))]
    {
        true
    }
}

#[cfg(windows)]
fn is_process_alive_windows(pid: u32) -> bool {
    use std::ffi::c_void;

    type Handle = *mut c_void;
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const SYNCHRONIZE: u32 = 0x0010_0000;
    const STILL_ACTIVE: u32 = 259;
    const WAIT_TIMEOUT: u32 = 0x0000_0102;
    const ERROR_ACCESS_DENIED: i32 = 5;
    const ERROR_INVALID_PARAMETER: i32 = 87;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn OpenProcess(desired_access: u32, inherit_handle: i32, process_id: u32) -> Handle;
        fn GetExitCodeProcess(process: Handle, exit_code: *mut u32) -> i32;
        fn WaitForSingleObject(handle: Handle, milliseconds: u32) -> u32;
        fn CloseHandle(object: Handle) -> i32;
    }

    let handle = unsafe { OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if !handle.is_null() {
        let wait = unsafe { WaitForSingleObject(handle, 0) };
        let alive = if wait == WAIT_TIMEOUT {
            true
        } else if wait == 0 {
            // WAIT_OBJECT_0: the process object is signaled, meaning the process has exited.
            false
        } else {
            let mut exit_code: u32 = 0;
            let ok = unsafe { GetExitCodeProcess(handle, &mut exit_code) };
            ok != 0 && exit_code == STILL_ACTIVE
        };
        unsafe { CloseHandle(handle) };
        return alive;
    }

    match std::io::Error::last_os_error().raw_os_error() {
        Some(ERROR_INVALID_PARAMETER) => false,
        Some(ERROR_ACCESS_DENIED) => true,
        _ => {
            let qhandle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
            if !qhandle.is_null() {
                let mut exit_code: u32 = 0;
                let ok = unsafe { GetExitCodeProcess(qhandle, &mut exit_code) };
                unsafe { CloseHandle(qhandle) };
                ok != 0 && exit_code == STILL_ACTIVE
            } else {
                matches!(
                    std::io::Error::last_os_error().raw_os_error(),
                    Some(ERROR_ACCESS_DENIED)
                )
            }
        }
    }
}

#[cfg(unix)]
fn is_process_alive_unix(pid: u32) -> bool {
    unsafe extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    let Ok(pid_i32) = i32::try_from(pid) else {
        return false;
    };
    let res = unsafe { kill(pid_i32, 0) };
    if res == 0 {
        return true;
    }
    // EPERM (1) means the process exists even though we cannot signal it; ESRCH means dead.
    std::io::Error::last_os_error().raw_os_error() == Some(1)
}

/// Removes leftover `._tmp_rendom_*` temporary files in `dir` left behind by dead processes
/// (for example after a hard crash). Never removes temporary files belonging to a living process.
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
            && let Some(pid) = temp_file_pid(s)
            && !is_process_alive(pid)
            && fs::remove_file(entry.path()).is_ok()
        {
            removed += 1;
        }
    }
    Ok(removed)
}
