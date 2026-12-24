//! Slang compiling, cache on disk, reload, and errors with file and line.
//!
//! ```no_run
//! use rendom_shader::{Compiler, ShaderSource};
//! let compiler = Compiler::new();
//! let shader = compiler.compile(&ShaderSource::file("shaders/trace.slang").define("SHADOWS", 1))?;
//! println!("{} words, {:?}", shader.spirv.len(), shader.layout.params);
//! # Ok::<(), rendom_shader::Error>(())
//! ```
//!
//! - **Settings.** `RENDOM_TOOLS` is the folder that holds the Slang release; `RENDOM_CACHE` is the folder of the
//!   caches. Both have defaults ([`tools_dir`], [`default_cache_dir`]).
//! - **Errors** ([`Error`]) carry a code, a message, the next step, and the author's file and line, through includes
//!   and generated text as well. They can be written as JSON.
//! - **Memory layout.** Structures lie in memory as in C (scalar layout), so a `#[repr(C)]` Rust struct of the same
//!   fields fits.
//! - **Numbers.** Infinities and NaN are kept: the driver may not calculate as if they never occurred, so a broken pixel
//!   reaches the check of the frame.
//! - **Images** have no format in the shader; the engine decides it.
mod cache;
mod compiler;
mod error;
mod layout;
mod slang;
mod spirv;
mod watch;

pub use cache::write_atomic;
pub use compiler::{Compiler, Optimize, Shader, ShaderSource, line_mark};
pub use error::{Diagnostic, Error, Place, Result};
pub use layout::{Field, Layout, Param, ParamKind};
pub use watch::Watched;

use std::path::PathBuf;

/// The folder with Slang and the Vulkan SDK: `RENDOM_TOOLS`, or what it was when the program was built.
pub fn tools_dir() -> PathBuf {
    std::env::var_os("RENDOM_TOOLS")
        .map_or_else(|| env!("RENDOM_BUILD_TOOLS").into(), PathBuf::from)
}

/// The folder of all caches: `RENDOM_CACHE`, or `rendom/cache` in the user's local application data.
pub fn default_cache_dir() -> PathBuf {
    std::env::var_os("RENDOM_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::var_os("LOCALAPPDATA")
                .map_or_else(std::env::temp_dir, PathBuf::from)
                .join("rendom")
                .join("cache")
        })
}
