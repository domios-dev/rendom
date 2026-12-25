use crate::{OutputError, OutputErrorCode};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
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
                format!(
                    "output path '{}' has no valid file name",
                    final_path.display()
                ),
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
        return Err(
            if matches!(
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
            },
        );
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

/// Removes the `._tmp_rendom_*` files in `dir` that are surely unfinished: their process is dead
/// (for example after a hard crash), and the file itself is not a whole film.
///
/// A picture or a JSON file counts as finished only when it has its final name, and its writer
/// gives it that name before it tells anybody. A film may take an hour, so its content is asked:
/// see [`rescue_finished_videos`]. A file of another kind proves nothing and stays.
/// Returns the number of temporary files removed.
pub fn cleanup_temp_files(dir: &Path) -> Result<usize, OutputError> {
    let mut removed = 0usize;
    for path in dead_temp_files(dir)? {
        if is_surely_unfinished(&path) && fs::remove_file(&path).is_ok() {
            removed += 1;
        }
    }
    Ok(removed)
}

/// Gives every whole film in `dir` that a dead process left under a temporary name a normal one,
/// such as `clip.new.mp4`, and returns the new paths. A film that another program holds stays as
/// it is; [`cleanup_temp_files`] does not touch it either.
pub fn rescue_finished_videos(dir: &Path) -> Result<Vec<PathBuf>, OutputError> {
    let mut rescued = Vec::new();
    for path in dead_temp_files(dir)? {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        // `<pid>_<seq>_<name>`
        let wanted = name
            .strip_prefix(TEMP_FILE_PREFIX)
            .and_then(|rest| rest.splitn(3, '_').nth(2));
        if let Some(wanted) = wanted
            && is_video_name(&path)
            && matches!(is_whole_video(&path), Ok(true))
            && let Ok(kept) = move_to_new_name(&path, &path.with_file_name(wanted))
        {
            rescued.push(kept);
        }
    }
    Ok(rescued)
}

/// Moves a finished film to a free name beside `final_path`: `clip.new.mp4`, `clip.new2.mp4`, ...
/// Never writes over a file that is there. After an error the film is still at `from`.
pub(crate) fn move_to_new_name(from: &Path, final_path: &Path) -> std::io::Result<PathBuf> {
    let part = |s: Option<&std::ffi::OsStr>| s.unwrap_or_default().to_string_lossy().into_owned();
    let stem = part(final_path.file_stem());
    let extension = part(final_path.extension());
    let mut number = 1u32;
    loop {
        let count = if number == 1 {
            String::new()
        } else {
            number.to_string()
        };
        let kept = final_path.with_file_name(format!("{stem}.new{count}.{extension}"));
        // The empty file takes the name, so that two processes cannot choose the same one.
        match OpenOptions::new().write(true).create_new(true).open(&kept) {
            Ok(empty) => drop(empty),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                number += 1;
                continue;
            }
            Err(e) => return Err(e),
        }
        return match rendom_files::replace(from, &kept) {
            Ok(()) => Ok(kept),
            Err(e) => {
                let _ = fs::remove_file(&kept); // our own empty file
                Err(e)
            }
        };
    }
}

fn has_extension(path: &Path, any_of: &[&str]) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| any_of.iter().any(|known| e.eq_ignore_ascii_case(known)))
}

fn is_video_name(path: &Path) -> bool {
    has_extension(path, &["mp4", "mov"])
}

fn is_surely_unfinished(path: &Path) -> bool {
    if is_video_name(path) {
        // A film that cannot be read has not been proved unfinished.
        return matches!(is_whole_video(path), Ok(false));
    }
    has_extension(path, &["png", "exr", "json"])
}

/// Whether an MP4 or MOV file is whole: its top-level boxes fill the file exactly, with pictures
/// (`mdat`) and the index (`moov`) among them. `ffmpeg` writes the index last of all.
fn is_whole_video(path: &Path) -> std::io::Result<bool> {
    let mut file = File::open(path)?;
    let length = file.metadata()?.len();
    let (mut at, mut pictures, mut index) = (0u64, false, false);
    while at < length {
        if length - at < 8 {
            return Ok(false);
        }
        let mut head = [0u8; 8];
        file.seek(SeekFrom::Start(at))?;
        file.read_exact(&mut head)?;
        let short = u32::from_be_bytes([head[0], head[1], head[2], head[3]]);
        let (size, least) = match short {
            0 => (length - at, 8), // up to the end of the file
            1 if length - at < 16 => return Ok(false),
            1 => {
                let mut long = [0u8; 8];
                file.read_exact(&mut long)?;
                (u64::from_be_bytes(long), 16)
            }
            _ => (u64::from(short), 8),
        };
        if size < least || size > length - at {
            return Ok(false);
        }
        pictures |= &head[4..] == b"mdat";
        index |= &head[4..] == b"moov";
        at += size;
    }
    Ok(pictures && index)
}

/// The temporary files in `dir` whose process is dead.
fn dead_temp_files(dir: &Path) -> Result<Vec<PathBuf>, OutputError> {
    let mut found = Vec::new();
    if !dir.exists() {
        return Ok(found);
    }
    let entries = fs::read_dir(dir)
        .map_err(|e| OutputError::from_io(e, dir, "read directory for cleanup"))?;
    for entry in entries {
        let entry = entry.map_err(|e| OutputError::from_io(e, dir, "iterate directory entry"))?;
        let name = entry.file_name();
        if let Some(s) = name.to_str()
            && is_temp_file_name(s)
            && let Some(pid) = temp_file_pid(s)
            && !is_process_alive(pid)
        {
            found.push(entry.path());
        }
    }
    Ok(found)
}
