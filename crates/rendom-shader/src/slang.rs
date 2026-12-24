//! The Slang library in this process. It is opened at the first real compile, so a process that finds everything in
//! the cache never pays for it.
use crate::{Error, Result, tools_dir};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::os::windows::ffi::OsStrExt;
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
    user: *mut c_void,
    load: unsafe extern "C" fn(*mut c_void, *const c_char, *mut *const c_void, *mut usize) -> c_int,
    emit: unsafe extern "C" fn(*mut c_void, c_int, *const c_void, usize),
}

unsafe extern "C" {
    fn rendom_slang_open(dll: *const u16) -> *mut c_void;
    fn rendom_slang_version(g: *mut c_void) -> *const c_char;
    fn rendom_slang_compile(g: *mut c_void, r: *const Request) -> c_int;
}

struct Session(*mut c_void);
// SAFETY: Slang's global session may be used from any thread, but only from one at a time: it lives behind a mutex.
unsafe impl Send for Session {}
static SESSION: Mutex<Option<Session>> = Mutex::new(None);

fn open() -> Result<Session> {
    let tools = tools_dir();
    let dll = tools.join(RELEASE).join("bin").join("slang-compiler.dll");
    let next = format!(
        "Unpack {RELEASE} into {}, or set RENDOM_TOOLS to the folder that holds {RELEASE}.",
        tools.display()
    );
    if !dll.is_file() {
        return Err(Error::new(
            "TOOLS_MISSING",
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
            "TOOLS_BROKEN",
            format!("The shader compiler {} does not load", dll.display()),
            next,
        ));
    }
    let version = unsafe { CStr::from_ptr(rendom_slang_version(g)) }
        .to_string_lossy()
        .into_owned();
    if !RELEASE.ends_with(version.trim_start_matches('v')) {
        return Err(Error::new(
            "TOOLS_BROKEN",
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
}

#[derive(Default)]
pub(crate) struct Output {
    pub spirv: Vec<u32>,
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
                "SHADER_SOURCE",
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

    let mut session = SESSION.lock().unwrap_or_else(|e| e.into_inner());
    if session.is_none() {
        *session = Some(open()?);
    }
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
        user: (&raw mut user).cast(),
        load,
        emit,
    };
    let ok = unsafe { rendom_slang_compile(session.as_ref().unwrap().0, &request) };
    Ok((ok != 0, user.out))
}
