//! OS-level process liveness and event-driven cross-process wakeup primitives.
//!
//! On Windows, uses `kernel32.dll` directly for:
//! - Process creation time and liveness checks (`OpenProcess`, `GetExitCodeProcess`, `GetProcessTimes`).
//! - Event-driven idle tail waiting (`CreateEventW`, `SetEvent`, `WaitForMultipleObjects`)
//!   on live peer PIDs, cross-process completion events, local stop events, and exact hang deadlines
//!   with zero fixed polling sleeps.

use std::fs::File;
use std::io::{self, Write};
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::crc::Hasher128;

/// Current wall-clock timestamp in nanoseconds since the Unix epoch.
pub(crate) fn now_unix_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64
}

/// Writes `buf` to a file of the job. All writes of a claim or a finish come through here, so
/// that the crash tests can stop a process before or in the middle of each of them.
pub(crate) fn write_all(file: &mut File, buf: &[u8]) -> io::Result<()> {
    #[cfg(test)]
    crate::crash_tests::before_write(file, buf)?;
    file.write_all(buf)
}

/// Returns a stable creation-time identifier for the current process to prevent PID reuse confusion.
pub(crate) fn current_process_start_time() -> u64 {
    imp::current_process_start_time()
}

/// Check whether `pid` is still alive (and if `expected_start_time != 0`, matches creation time).
pub(crate) fn is_process_alive(pid: u32, expected_start_time: u64) -> bool {
    imp::is_process_alive(pid, expected_start_time)
}

/// Local manual-reset signal used to wake a waiting worker when stop is requested.
pub(crate) struct StopSignal(imp::StopSignal);

impl StopSignal {
    pub(crate) fn new() -> Self {
        Self(imp::StopSignal::new())
    }

    pub(crate) fn signal(&self) {
        self.0.signal();
    }
}

/// Cross-process event keyed to a canonical job directory path.
pub(crate) struct JobNotifyEvent(imp::JobNotifyEvent);

impl JobNotifyEvent {
    pub(crate) fn open_for_dir(dir: &Path) -> Self {
        let canonical = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
        let mut h = Hasher128::new();
        h.write_bytes(canonical.to_string_lossy().as_bytes());
        let (lo, hi) = h.finish();
        let name = format!("Local\\rendom-jobs-{lo:016x}{hi:016x}");
        Self(imp::JobNotifyEvent::open(&name))
    }

    pub(crate) fn notify(&self) {
        self.0.notify();
    }

    /// Wait without any fixed polling sleep until one of:
    /// - `stop` is signaled,
    /// - another process calls `notify()` on this job event,
    /// - any live peer process in `other_pids` exits or crashes, or
    /// - `timeout` elapses (typically the exact time until the earliest `hang_timeout`).
    pub(crate) fn wait_for_change(&self, stop: &StopSignal, other_pids: &[u32], timeout: Duration) {
        self.0.wait_for_change(&stop.0, other_pids, timeout);
    }
}

#[cfg(windows)]
mod imp {
    use std::ffi::c_void;
    use std::ptr::null_mut;
    use std::time::Duration;

    type Handle = *mut c_void;
    type Bool = i32;
    type Dword = u32;
    type Lpcwstr = *const u16;

    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct Filetime {
        dw_low_date_time: Dword,
        dw_high_date_time: Dword,
    }

    impl Filetime {
        fn to_u64(self) -> u64 {
            ((self.dw_high_date_time as u64) << 32) | (self.dw_low_date_time as u64)
        }
    }

    const PROCESS_QUERY_LIMITED_INFORMATION: Dword = 0x1000;
    const SYNCHRONIZE: Dword = 0x0010_0000;
    const STILL_ACTIVE: Dword = 259;
    const ERROR_ACCESS_DENIED: Dword = 5;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> Handle;
        fn OpenProcess(dwDesiredAccess: Dword, bInheritHandle: Bool, dwProcessId: Dword) -> Handle;
        fn GetExitCodeProcess(hProcess: Handle, lpExitCode: *mut Dword) -> Bool;
        fn GetProcessTimes(
            hProcess: Handle,
            lpCreationTime: *mut Filetime,
            lpExitTime: *mut Filetime,
            lpKernelTime: *mut Filetime,
            lpUserTime: *mut Filetime,
        ) -> Bool;
        fn CloseHandle(hObject: Handle) -> Bool;
        fn GetLastError() -> Dword;
        fn CreateEventW(
            lpEventAttributes: *mut c_void,
            bManualReset: Bool,
            bInitialState: Bool,
            lpName: Lpcwstr,
        ) -> Handle;
        fn SetEvent(hEvent: Handle) -> Bool;
        fn WaitForMultipleObjects(
            nCount: Dword,
            lpHandles: *const Handle,
            bWaitAll: Bool,
            dwMilliseconds: Dword,
        ) -> Dword;
    }

    pub(super) fn current_process_start_time() -> u64 {
        let mut creation = Filetime::default();
        let mut exit = Filetime::default();
        let mut kernel = Filetime::default();
        let mut user = Filetime::default();
        // SAFETY: Passing valid pointers to stack-allocated Filetime structs and pseudo-handle.
        let ok = unsafe {
            let h = GetCurrentProcess();
            GetProcessTimes(h, &mut creation, &mut exit, &mut kernel, &mut user)
        };
        if ok != 0 { creation.to_u64() } else { 0 }
    }

    pub(super) fn is_process_alive(pid: u32, expected_start_time: u64) -> bool {
        if pid == 0 {
            return false;
        }
        // SAFETY: Standard Win32 process query calls; handle is always closed before returning.
        unsafe {
            let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if h.is_null() {
                return GetLastError() == ERROR_ACCESS_DENIED;
            }
            let mut exit_code: Dword = 0;
            let exit_ok = GetExitCodeProcess(h, &mut exit_code);
            let alive = exit_ok != 0 && exit_code == STILL_ACTIVE;
            let same_instance = if alive && expected_start_time != 0 {
                let mut creation = Filetime::default();
                let mut exit = Filetime::default();
                let mut kernel = Filetime::default();
                let mut user = Filetime::default();
                if GetProcessTimes(h, &mut creation, &mut exit, &mut kernel, &mut user) != 0 {
                    creation.to_u64() == expected_start_time
                } else {
                    true
                }
            } else {
                true
            };
            CloseHandle(h);
            alive && same_instance
        }
    }

    pub(super) struct StopSignal {
        handle: Handle,
    }

    // SAFETY: Win32 Event HANDLEs are thread-safe kernel objects.
    unsafe impl Send for StopSignal {}
    unsafe impl Sync for StopSignal {}

    impl StopSignal {
        pub(super) fn new() -> Self {
            // Manual-reset unnamed event, initially non-signaled.
            let handle = unsafe { CreateEventW(null_mut(), 1, 0, null_mut()) };
            Self { handle }
        }

        pub(super) fn signal(&self) {
            if !self.handle.is_null() {
                unsafe {
                    SetEvent(self.handle);
                }
            }
        }
    }

    impl Drop for StopSignal {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                unsafe {
                    CloseHandle(self.handle);
                }
            }
        }
    }

    pub(super) struct JobNotifyEvent {
        handle: Handle,
    }

    // SAFETY: Win32 Event HANDLEs are thread-safe kernel objects.
    unsafe impl Send for JobNotifyEvent {}
    unsafe impl Sync for JobNotifyEvent {}

    impl JobNotifyEvent {
        pub(super) fn open(name: &str) -> Self {
            let mut wide: Vec<u16> = name.encode_utf16().collect();
            wide.push(0);
            // Auto-reset named event shared across processes on this machine.
            let handle = unsafe { CreateEventW(null_mut(), 0, 0, wide.as_ptr()) };
            Self { handle }
        }

        pub(super) fn notify(&self) {
            if !self.handle.is_null() {
                unsafe {
                    SetEvent(self.handle);
                }
            }
        }

        pub(super) fn wait_for_change(
            &self,
            stop: &StopSignal,
            other_pids: &[u32],
            timeout: Duration,
        ) {
            if timeout.is_zero() {
                return;
            }
            let my_pid = std::process::id();
            let mut handles: Vec<Handle> = Vec::with_capacity(2 + other_pids.len().min(60));
            let mut owned_pid_handles: Vec<Handle> = Vec::with_capacity(other_pids.len().min(60));

            if !stop.handle.is_null() {
                handles.push(stop.handle);
            }
            if !self.handle.is_null() {
                handles.push(self.handle);
            }

            let mut seen_pids: Vec<u32> = Vec::new();
            for &pid in other_pids {
                if pid == 0 || pid == my_pid || seen_pids.contains(&pid) {
                    continue;
                }
                if owned_pid_handles.len() >= 60 {
                    break;
                }
                seen_pids.push(pid);
                unsafe {
                    let h = OpenProcess(SYNCHRONIZE, 0, pid);
                    if h.is_null() {
                        if GetLastError() != ERROR_ACCESS_DENIED {
                            // Peer process is already dead; return immediately to reclaim!
                            for ph in owned_pid_handles {
                                CloseHandle(ph);
                            }
                            return;
                        }
                    } else {
                        owned_pid_handles.push(h);
                        handles.push(h);
                    }
                }
            }

            if handles.is_empty() {
                return;
            }

            let timeout_ms = {
                let ms = timeout.as_millis();
                if ms == 0 {
                    1
                } else {
                    ms.min((u32::MAX - 1) as u128) as Dword
                }
            };

            unsafe {
                WaitForMultipleObjects(handles.len() as Dword, handles.as_ptr(), 0, timeout_ms);
                for ph in owned_pid_handles {
                    CloseHandle(ph);
                }
            }
        }
    }

    impl Drop for JobNotifyEvent {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                unsafe {
                    CloseHandle(self.handle);
                }
            }
        }
    }
}

#[cfg(not(windows))]
mod imp {
    use std::sync::{Condvar, Mutex};
    use std::time::Duration;

    pub(super) fn current_process_start_time() -> u64 {
        0
    }

    pub(super) fn is_process_alive(pid: u32, _expected_start_time: u64) -> bool {
        if pid == 0 {
            return false;
        }
        #[cfg(unix)]
        {
            unsafe extern "C" {
                fn kill(pid: i32, sig: i32) -> i32;
            }
            let rc = unsafe { kill(pid as i32, 0) };
            if rc == 0 {
                return true;
            }
            matches!(std::io::Error::last_os_error().raw_os_error(), Some(1))
        }
        #[cfg(not(unix))]
        {
            true
        }
    }

    pub(super) struct StopSignal {
        mu: Mutex<bool>,
        cv: Condvar,
    }

    impl StopSignal {
        pub(super) fn new() -> Self {
            Self {
                mu: Mutex::new(false),
                cv: Condvar::new(),
            }
        }

        pub(super) fn signal(&self) {
            if let Ok(mut g) = self.mu.lock() {
                *g = true;
                self.cv.notify_all();
            }
        }
    }

    pub(super) struct JobNotifyEvent;

    impl JobNotifyEvent {
        pub(super) fn open(_name: &str) -> Self {
            Self
        }

        pub(super) fn notify(&self) {}

        pub(super) fn wait_for_change(
            &self,
            stop: &StopSignal,
            _other_pids: &[u32],
            timeout: Duration,
        ) {
            if timeout.is_zero() {
                return;
            }
            if let Ok(g) = stop.mu.lock() {
                if !*g {
                    let _ = stop
                        .cv
                        .wait_timeout(g, timeout.min(Duration::from_millis(25)));
                }
            }
        }
    }
}
