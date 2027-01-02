//! The Slang library in this process. It is opened at the first real compile, so a process that finds everything in
//! the cache never pays for it.
use crate::{Error, Result, Target, slang_library, tools_dir};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::Path;
use std::sync::Mutex;

/// Folder name of the release under the tools folder. Part of every cache key.
pub(crate) const RELEASE: &str = env!("RENDOM_SLANG");

#[repr(C)]
struct Request {
    name: *const c_char,
    path: *const c_char,
    text: *const c_char,
    entry: *const c_char,
    dirs: *const *const c_char,
    dir_count: usize,
    defines: *const *const c_char,
    define_count: usize,
    optimize: c_int,
    debug: c_int,
    stage: c_int,
    metal: c_int,
    user: *mut c_void,
    load: unsafe extern "C" fn(*mut c_void, *const c_char, *mut *const c_void, *mut usize) -> c_int,
    emit: unsafe extern "C" fn(*mut c_void, c_int, *const c_void, usize),
}

unsafe extern "C" {
    fn rendom_slang_open(dll: *const u16) -> *mut c_void;
    fn rendom_slang_close(g: *mut c_void);
    fn rendom_slang_version(g: *mut c_void) -> *const c_char;
    fn rendom_slang_compile(g: *mut c_void, r: *const Request) -> c_int;
}

struct Session(*mut c_void);
// SAFETY: Slang's global session may be used from any thread, but only from one at a time: whoever compiles takes it out
// of the list and puts it back.
unsafe impl Send for Session {}
/// Sessions that nobody uses now. As many are opened as compile at once.
static IDLE: Mutex<Vec<Session>> = Mutex::new(Vec::new());

/// A session for one compile.
struct Taken(Option<Session>);

impl Taken {
    fn new() -> Result<Self> {
        let idle = IDLE.lock().unwrap_or_else(|e| e.into_inner()).pop();
        Ok(Self(Some(match idle {
            Some(session) => session,
            None => open(&tools_dir())?,
        })))
    }
}

impl Drop for Taken {
    fn drop(&mut self) {
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        idle.extend(self.0.take());
    }
}

/// Is that what the library of [`RELEASE`] calls itself?
fn is_release(version: &str) -> bool {
    RELEASE.strip_prefix("slang-") == Some(version.strip_prefix('v').unwrap_or(version))
}

fn open(tools: &Path) -> Result<Session> {
    let dll = slang_library(tools);
    let next = format!(
        "Put the folder {RELEASE} beside the program, or set RENDOM_TOOLS to the folder that holds {RELEASE} ({} does not).",
        tools.display()
    );
    if !dll.is_file() {
        return Err(Error::new(
            "tools.missing",
            format!("The shader compiler {} is missing", dll.display()),
            next,
        ));
    }
    // Windows only looks beside the library for its helpers when the path has backslashes.
    let wide: Vec<u16> = std::path::absolute(&dll)
        .unwrap_or(dll.clone())
        .as_os_str()
        .encode_wide()
        .chain([0])
        .collect();
    let g = unsafe { rendom_slang_open(wide.as_ptr()) };
    if g.is_null() {
        return Err(Error::new(
            "tools.broken",
            format!("The shader compiler {} does not load", dll.display()),
            next,
        ));
    }
    let version = unsafe { CStr::from_ptr(rendom_slang_version(g)) }
        .to_string_lossy()
        .into_owned();
    if !is_release(&version) {
        unsafe { rendom_slang_close(g) };
        return Err(Error::new(
            "tools.broken",
            format!("The shader compiler in {RELEASE} says it is version {version}"),
            next,
        ));
    }
    Ok(Session(g))
}

pub(crate) struct Input<'a> {
    pub path: &'a str,
    pub text: &'a str,
    pub entry: &'a str,
    pub dirs: &'a [String],
    pub defines: &'a [(String, String)],
    pub optimize: i32,
    pub debug: i32,
    pub stage: i32,
    pub target: Target,
}

#[derive(Default)]
pub(crate) struct Output {
    pub spirv: Vec<u32>,
    pub metal: String,
    pub diagnostics: String,
    pub reflection: String,
    pub failure: String,
}

struct User<'a> {
    out: Output,
    load: &'a mut dyn FnMut(&str) -> Option<std::sync::Arc<[u8]>>,
    alive: Vec<std::sync::Arc<[u8]>>,
}

unsafe extern "C" fn load(
    user: *mut c_void,
    path: *const c_char,
    data: *mut *const c_void,
    size: *mut usize,
) -> c_int {
    let user = unsafe { &mut *(user as *mut User) };
    let path = unsafe { CStr::from_ptr(path) }.to_string_lossy();
    let Some(bytes) = (user.load)(&path) else {
        return 0;
    };
    unsafe {
        *data = bytes.as_ptr().cast();
        *size = bytes.len();
    }
    user.alive.push(bytes);
    1
}

unsafe extern "C" fn emit(user: *mut c_void, what: c_int, data: *const c_void, size: usize) {
    let out = &mut unsafe { &mut *(user as *mut User) }.out;
    let bytes = if size == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(data as *const u8, size) }
    };
    let text = || {
        String::from_utf8_lossy(bytes)
            .trim_end_matches('\0')
            .to_string()
    };
    match what {
        0 => {
            out.spirv = bytes
                .as_chunks()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect()
        }
        1 => out.diagnostics += &(text() + "\n"),
        2 => out.reflection = text(),
        4 => out.metal = text(),
        _ => out.failure = text(),
    }
}

/// `load` answers with the text of a file, or None when it does not exist.
pub(crate) fn compile(
    i: &Input,
    load_file: &mut dyn FnMut(&str) -> Option<std::sync::Arc<[u8]>>,
) -> Result<(bool, Output)> {
    let c = |s: &str| {
        CString::new(s).map_err(|_| {
            Error::new(
                "shader.source",
                format!("{} holds a zero byte", i.path),
                "Save the shader as plain UTF-8 text.",
            )
        })
    };
    let (path, text, entry) = (c(i.path)?, c(i.text)?, c(i.entry)?);
    let dirs = i.dirs.iter().map(|d| c(d)).collect::<Result<Vec<_>>>()?;
    let defines = i
        .defines
        .iter()
        .flat_map(|(n, v)| [n, v])
        .map(|s| c(s))
        .collect::<Result<Vec<_>>>()?;
    let dir_ptrs: Vec<_> = dirs.iter().map(|s| s.as_ptr()).collect();
    let define_ptrs: Vec<_> = defines.iter().map(|s| s.as_ptr()).collect();
    let mut user = User {
        out: Output::default(),
        load: load_file,
        alive: vec![],
    };

    let session = Taken::new()?;
    let request = Request {
        name: c"shader".as_ptr(),
        path: path.as_ptr(),
        text: text.as_ptr(),
        entry: entry.as_ptr(),
        dirs: dir_ptrs.as_ptr(),
        dir_count: dir_ptrs.len(),
        defines: define_ptrs.as_ptr(),
        define_count: i.defines.len(),
        optimize: i.optimize,
        debug: i.debug,
        stage: i.stage,
        metal: c_int::from(i.target == Target::Metal),
        user: (&raw mut user).cast(),
        load,
        emit,
    };
    let ok = unsafe { rendom_slang_compile(session.0.as_ref().expect("taken above").0, &request) };
    Ok((ok != 0, user.out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    unsafe extern "system" {
        fn GetModuleHandleW(name: *const u16) -> *mut c_void;
    }
    fn is_loaded(dll: &Path) -> bool {
        let wide: Vec<u16> = dll.as_os_str().encode_wide().chain([0]).collect();
        !unsafe { GetModuleHandleW(wide.as_ptr()) }.is_null()
    }

    #[test]
    fn only_the_right_release_is_taken() {
        let right = RELEASE.trim_start_matches("slang-");
        assert!(is_release(right) && is_release(&format!("v{right}")));
        for wrong in ["", "v", "2", "v2", "24.2", "v24.2", "026.24.2", "unknown"] {
            assert!(!is_release(wrong), "'{wrong}'");
        }
    }

    #[test]
    fn a_library_that_is_not_slang_is_let_go() {
        let tools = std::env::temp_dir().join(format!("rendom-not-slang-{}", std::process::id()));
        let dll = tools.join(RELEASE).join("bin").join("slang-compiler.dll");
        std::fs::create_dir_all(dll.parent().unwrap()).unwrap();
        std::fs::copy("C:/Windows/System32/version.dll", &dll).unwrap();
        // the bridge knows one library at a time
        let _alone = alone();
        close_all();
        assert_eq!(open(&tools).err().unwrap().code, "tools.broken");
        assert!(!is_loaded(&dll), "the library stays loaded");
        std::fs::remove_dir_all(&tools).unwrap(); // Windows refuses this for a loaded library
    }

    /// These tests open and close what all share.
    fn alone() -> std::sync::MutexGuard<'static, ()> {
        static ONE: Mutex<()> = Mutex::new(());
        ONE.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn close_all() {
        for session in std::mem::take(&mut *IDLE.lock().unwrap_or_else(|e| e.into_inner())) {
            unsafe { rendom_slang_close(session.0) };
        }
    }

    /// Hands out a file that is too large for any memory.
    unsafe extern "C" fn endless(
        _: *mut c_void,
        _: *const c_char,
        data: *mut *const c_void,
        size: *mut usize,
    ) -> c_int {
        unsafe {
            *data = c"x".as_ptr().cast();
            *size = usize::MAX - 64;
        }
        1
    }

    #[test]
    fn an_exception_in_c_plus_plus_ends_as_a_failure() {
        let mut none = |_: &str| None::<Arc<[u8]>>;
        let mut user = User {
            out: Output::default(),
            load: &mut none,
            alive: vec![],
        };
        let _alone = alone();
        let session = Taken::new().unwrap();
        let mut request = Request {
            name: c"shader".as_ptr(),
            path: c"C:/none/main.slang".as_ptr(),
            text: c"#include \"other.slang\"\n[shader(\"compute\")] [numthreads(1,1,1)] void main() {}"
                .as_ptr(),
            entry: c"main".as_ptr(),
            dirs: std::ptr::null(),
            dir_count: 0,
            defines: std::ptr::null(),
            define_count: 0,
            optimize: 1,
            debug: 0,
            stage: 0,
            metal: 0,
            user: (&raw mut user).cast(),
            load: endless,
            emit,
        };
        let g = session.0.as_ref().unwrap().0;
        assert_eq!(unsafe { rendom_slang_compile(g, &request) }, 0);
        assert_eq!(user.out.failure, "read the source");

        // and the session is as good as before
        request.text = c"[shader(\"compute\")] [numthreads(1,1,1)] void main() {}".as_ptr();
        assert_eq!(unsafe { rendom_slang_compile(g, &request) }, 1);
        assert!(!user.out.spirv.is_empty());

        // an exception in the bridge itself: so many defines fit nowhere
        request.define_count = usize::MAX / 2;
        assert_eq!(unsafe { rendom_slang_compile(g, &request) }, 0);
        assert!(
            user.out.failure.contains("exception"),
            "{}",
            user.out.failure
        );
    }

    #[test]
    fn a_closed_library_can_be_opened_again() {
        let _alone = alone();
        for _ in 0..3 {
            close_all();
            // two at once, as when two shaders compile beside each other
            drop([Taken::new().unwrap(), Taken::new().unwrap()]);
        }
    }
}
