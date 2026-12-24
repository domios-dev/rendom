//! Slang and shaderc in this process (see shim.cpp).
use anyhow::{Result, bail};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;
use std::ptr::null;

pub const TOOLS: &str = env!("ART_TOOLS");
pub const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/shaders");

#[repr(C)]
struct Out { data: *mut u8, size: usize, text: *mut c_char }
unsafe extern "C" {
    fn out_free(o: Out);
    fn slang_open(dll: *const c_char) -> *mut c_void;
    fn slang_build(g: *mut c_void, dir: *const c_char, module: *const c_char, names: *const *const c_char, values: *const *const c_char, n: c_int, opt: c_int, save: *const c_char) -> Out;
    fn shaderc_open(dll: *const c_char) -> *mut c_void;
    fn shaderc_build(c: *mut c_void, dir: *const c_char, file: *const c_char, names: *const *const c_char, values: *const *const c_char, n: c_int, opt: c_int) -> Out;
}

fn finish(o: Out) -> Result<Vec<u32>> {
    let text = unsafe { CStr::from_ptr(o.text) }.to_string_lossy().into_owned();
    let spv = (!o.data.is_null()).then(|| unsafe { std::slice::from_raw_parts(o.data, o.size) }.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect());
    unsafe { out_free(o) };
    match spv { Some(s) => Ok(s), None => bail!("{text}") }
}

pub struct Macros { _keep: Vec<CString>, names: Vec<*const c_char>, values: Vec<*const c_char> }
impl Macros {
    pub fn new(d: &[&str]) -> Self {
        let (mut keep, mut names, mut values) = (vec![], vec![], vec![]);
        for x in d {
            let (k, v) = x.split_once('=').unwrap_or((x, "1"));
            for (s, l) in [(k, &mut names), (v, &mut values)] {
                let c = CString::new(s).unwrap();
                l.push(c.as_ptr());
                keep.push(c);
            }
        }
        Macros { _keep: keep, names, values }
    }
}
fn c(s: &str) -> CString { CString::new(s).unwrap() }

pub struct Slang(*mut c_void);
impl Slang {
    pub fn open() -> Result<Self> {
        let p = unsafe { slang_open(c(&format!("{TOOLS}/slang-2026.24.2/bin/slang-compiler.dll").replace('/', "\\")).as_ptr()) };
        if p.is_null() { bail!("cannot load Slang from {TOOLS}/slang-2026.24.2; set ART_TOOLS and rebuild") }
        Ok(Slang(p))
    }
    pub fn build(&self, dir: &str, module: &str, defines: &[&str], opt: i32, save: Option<&Path>) -> Result<Vec<u32>> {
        let m = Macros::new(defines);
        let save = save.map(|p| c(p.to_str().unwrap()));
        finish(unsafe { slang_build(self.0, c(dir).as_ptr(), c(module).as_ptr(), m.names.as_ptr(), m.values.as_ptr(), m.names.len() as i32, opt, save.as_ref().map_or(null(), |s| s.as_ptr())) })
    }
}
pub struct Shaderc(*mut c_void);
impl Shaderc {
    pub fn open() -> Result<Self> {
        let p = unsafe { shaderc_open(c(&format!("{TOOLS}/vulkan-1.4.370.0/Bin/shaderc_shared.dll").replace('/', "\\")).as_ptr()) };
        if p.is_null() { bail!("cannot load shaderc from {TOOLS}/vulkan-1.4.370.0") }
        Ok(Shaderc(p))
    }
    pub fn build(&self, dir: &str, file: &str, defines: &[&str], opt: i32) -> Result<Vec<u32>> {
        let m = Macros::new(defines);
        finish(unsafe { shaderc_build(self.0, c(dir).as_ptr(), c(file).as_ptr(), m.names.as_ptr(), m.values.as_ptr(), m.names.len() as i32, opt) })
    }
}
