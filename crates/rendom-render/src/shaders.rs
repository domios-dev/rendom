//! Compiles the shaders of a film: the engine's passes, with the film's own functions in them,
//! and the module `names` ([`crate::names`]).

use crate::cache::{CachedShader, ShaderCache};
use crate::error::of_card;
use rendom_core::{Digest, Error, Failure};
use rendom_gpu::{Device, Kernel};
use rendom_shader::{Compiler, Diagnostic, Shader, ShaderSource, engine_name, engine_path, read_file};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const ENGINE: &str = "<rendom>/render";

thread_local! {
    static SOURCE_CAPTURE: RefCell<Option<Vec<ShaderRequest>>> = const { RefCell::new(None) };
}

/// A shader request as assembled by the renderer, with its original include paths.
pub struct ShaderRequest {
    pub compiler: Compiler,
    pub source: ShaderSource,
}

/// Observe the shader sources requested on this thread while opening or drawing a film.
pub fn capture_sources<T>(run: impl FnOnce() -> T) -> (T, Vec<ShaderRequest>) {
    struct Capture;
    impl Drop for Capture {
        fn drop(&mut self) {
            SOURCE_CAPTURE.with(|capture| capture.replace(None));
        }
    }
    SOURCE_CAPTURE.with(|capture| {
        assert!(capture.borrow().is_none(), "shader source captures cannot be nested");
        capture.replace(Some(Vec::new()));
    });
    let _capture = Capture;
    let result = run();
    let requests = SOURCE_CAPTURE.with(|capture| capture.take().unwrap());
    (result, requests)
}

pub(crate) fn record_source(compiler: &Compiler, source: &ShaderSource) {
    SOURCE_CAPTURE.with(|capture| {
        if let Some(requests) = &mut *capture.borrow_mut()
            && !requests.iter().any(|request| {
                request.source == *source
                    && request.compiler.request_key(source) == compiler.request_key(source)
            })
        {
            requests.push(ShaderRequest {
                compiler: compiler.clone(),
                source: source.clone(),
            });
        }
    });
}

/// Makes kernels and remembers every file they were made of.
pub struct Shaders {
    gpu: Device,
    compiler: Compiler,
    folder: PathBuf,
    files: BTreeMap<String, Digest>,
    /// `(name, compile_duration, compiled_from_cache, kept_in_memory_override, kernel)`.
    made: Vec<(String, Duration, bool, bool, Kernel)>,
    /// What each of them was made of, indexed O(1) by `ShaderSource`.
    source_index: HashMap<ShaderSource, usize>,
    /// Compiled beside each other and not asked for yet.
    ready: Vec<(ShaderSource, rendom_shader::Result<Shader>)>,
    /// Warnings raised by the shader compiler or engine checks, deduplicated.
    warnings: Vec<Diagnostic>,
    /// Optional persistent in-memory shader kernel cache shared across scene edits.
    cache: Option<Arc<Mutex<ShaderCache>>>,
    /// Per-open memo of external `.slang` file digests so each film shader file is read at most once.
    digest_memo: HashMap<PathBuf, Option<Digest>>,
    cached_hits: usize,
    start: Instant,
}

/// Compilers beside each other; each has a session of Slang of its own.
const MOST_AT_ONCE: usize = 32;

/// What a shader has cost at the start of a film.
#[derive(Debug, Clone)]
pub struct Cost {
    /// File and entry point.
    pub name: String,
    /// Hash of the compiled SPIR-V pipeline (`Kernel::hash`).
    pub hash: String,
    /// From Slang to SPIR-V, or out of the cache on disk.
    pub compile: Duration,
    /// It was in that cache.
    pub compiled: bool,
    /// From SPIR-V to a pipeline of the driver.
    pub pipeline: Duration,
    /// The driver took it from our file.
    pub kept: bool,
}

impl Shaders {
    /// `folder` holds the scene file; the film's own files are named relative to it.
    pub fn new(gpu: &Device, folder: &Path) -> Self {
        Self::with_cache(gpu, folder, None)
    }

    /// As [`Shaders::new`], reusing unchanged compiled kernels from `cache` across scene edits.
    pub(crate) fn with_cache(
        gpu: &Device,
        folder: &Path,
        cache: Option<Arc<Mutex<ShaderCache>>>,
    ) -> Self {
        let base = if folder.as_os_str().is_empty() {
            Path::new(".")
        } else {
            folder
        };
        let folder = std::path::absolute(base).unwrap_or_else(|_| base.into());
        // If `RENDOM_SHADERS` points to a developer source tree, bypass the in-memory cache so
        // edits to engine shaders are always picked up immediately.
        let use_cache = std::env::var_os(rendom_shader::SWITCH)
            .is_none_or(|v| v.is_empty());
        Self {
            gpu: gpu.clone(),
            compiler: Compiler::new()
                .include_dir(rendom_core::SLANG_FOLDER)
                .include_dir(rendom_motion::SLANG_FOLDER)
                .include_dir(&folder),
            folder,
            files: BTreeMap::new(),
            made: Vec::new(),
            source_index: HashMap::new(),
            ready: Vec::new(),
            warnings: Vec::new(),
            cache: use_cache.then_some(cache).flatten(),
            digest_memo: HashMap::new(),
            cached_hits: 0,
            start: Instant::now(),
        }
    }

    /// Number of unique shader kernels served from the resident in-memory cache without compilation.
    pub(crate) fn cached_hits(&self) -> usize {
        self.cached_hits
    }

    fn digest_external(&mut self, path: &Path) -> Option<Digest> {
        if let Some(digest) = self.digest_memo.get(path) {
            return *digest;
        }
        let digest = read_file(path).map(|bytes| Digest::of(&bytes));
        self.digest_memo.insert(path.to_path_buf(), digest);
        digest
    }

    fn try_cached(&mut self, source: &ShaderSource) -> Option<Kernel> {
        let cache = self.cache.clone()?;
        let snapshot = {
            let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            let e = guard.entries.get(source)?;
            (e.kernel.clone(), e.name.clone(), e.files.clone(), e.warnings.clone())
        };
        let (kernel, name, files, warnings) = snapshot;
        for (_, disk_path, saved_digest) in &files {
            if let Some(path) = disk_path {
                let now = self.digest_external(path);
                if now != Some(*saved_digest) {
                    // External shader file changed or vanished: invalidate this entry cleanly.
                    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
                    guard.entries.remove(source);
                    return None;
                }
            }
        }
        for (short, _, digest) in files {
            self.files.insert(short, digest);
        }
        for warning in warnings {
            if warning.code == "shader.unset_static" && !self.warnings.contains(&warning) {
                self.warnings.push(warning);
            }
        }
        let idx = self.made.len();
        self.source_index.insert(source.clone(), idx);
        self.made.push((name, Duration::ZERO, true, true, kernel.clone()));
        self.cached_hits += 1;
        Some(kernel)
    }

    fn is_fresh_in_cache(&mut self, source: &ShaderSource) -> bool {
        let Some(cache) = self.cache.clone() else {
            return false;
        };
        let files = {
            let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            let Some(e) = guard.entries.get(source) else {
                return false;
            };
            e.files.clone()
        };
        for (_, disk_path, saved_digest) in &files {
            if let Some(path) = disk_path {
                if self.digest_external(path) != Some(*saved_digest) {
                    return false;
                }
            }
        }
        true
    }

    /// The card.
    pub fn gpu(&self) -> &Device {
        &self.gpu
    }

    /// One of the simple passes in `rendom-render/slang/`.
    pub fn engine(&self, file: &str) -> ShaderSource {
        ShaderSource::file(format!("{ENGINE}/{file}"))
    }

    /// Puts a file of the film where a pass says `#include "<name>"`. The file keeps its own
    /// place, so errors name it, and what it includes is found beside it.
    pub fn with_film(
        &self,
        source: ShaderSource,
        name: &str,
        file: &str,
    ) -> Result<ShaderSource, Error> {
        let path = self.film_file(file)?;
        let path = path.to_string_lossy().replace('\\', "/");
        Ok(source.with_file(name, format!("#include \"{path}\"\n")))
    }

    /// Where a file would lie that the scene names.
    pub fn film_path(&self, file: &str) -> PathBuf {
        self.folder.join(file)
    }

    /// Where a file lies that the scene names.
    pub fn film_file(&self, file: &str) -> Result<PathBuf, Error> {
        let path = self.folder.join(file);
        if !path.is_file() {
            return Err(Error::new(
                Failure::NotFound,
                "render.no_shader",
                format!(
                    "the scene names \"{file}\", but {} is not there",
                    path.display()
                ),
                "write the file, or correct its name in the scene; it is relative to the scene file",
            ));
        }
        Ok(path)
    }

    /// Compiles a shader source (compute, vertex, or fragment) to SPIR-V and records its files.
    pub fn compile(&mut self, source: &ShaderSource) -> Result<Shader, Error> {
        record_source(&self.compiler, source);
        let ready = self.ready.iter().position(|ready| ready.0 == *source);
        let shader = match ready {
            Some(i) => self.ready.swap_remove(i).1,
            None => self.compiler.compile(source),
        }
        .map_err(of_card)?;
        for path in &shader.files {
            let bytes = read_file(path).ok_or_else(|| {
                let message = format!("{} cannot be read", path.display());
                Error::new(Failure::Engine, "render.no_shader", message, "try again")
            })?;
            let short = self.short(path);
            let digest = Digest::of(&bytes);
            self.files.insert(short, digest);
        }
        Ok(shader)
    }

    /// Compiles and hands the shader to the driver.
    pub fn kernel(&mut self, source: &ShaderSource) -> Result<Kernel, Error> {
        record_source(&self.compiler, source);
        if let Some(&i) = self.source_index.get(source) {
            return Ok(self.made[i].4.clone());
        }
        if let Some(kernel) = self.try_cached(source) {
            return Ok(kernel);
        }
        let ready = self.ready.iter().position(|ready| ready.0 == *source);
        let shader = match ready {
            Some(i) => self.ready.swap_remove(i).1,
            None => self.compiler.compile(source),
        };
        let shader = shader.map_err(|error| {
            let mut error = of_card(error);
            let missing_include = error.message.contains("include file not found")
                || error.message.contains("E15300");
            // The engine's own passes compile, so a mistake there is a film function that is
            // missing or has another signature. The author must not repair the engine.
            let place = error.place.as_ref();
            let ours = |name: String| {
                let owner = name.split('/').next();
                matches!(owner, Some("render" | "geometry" | "look" | "dust"))
            };
            if missing_include {
                error.next = "check the #include path; shader includes resolve relative to the \
                              shader file and the scene folder"
                    .into();
            } else if error.message.contains("piece_") {
                error.next = "`piece_heat(hit)` reads the column or written value `heat` of the pieces; `rendom scene show` lists what each object has, and two objects must not give one name two types"
                    .into();
            } else if place
                .and_then(|place| engine_name(&place.file))
                .is_some_and(ours)
            {
                error.next = "write the film's function with its name and signature as shown in \
                              `rendom guide shaders` (film.slang)"
                    .into();
            }
            error
        })?;
        let mut cached_files = Vec::with_capacity(shader.files.len());
        for path in &shader.files {
            let bytes = read_file(path).ok_or_else(|| {
                let message = format!("{} cannot be read", path.display());
                Error::new(Failure::Engine, "render.no_shader", message, "try again")
            })?;
            let short = self.short(path);
            let digest = Digest::of(&bytes);
            self.files.insert(short.clone(), digest);
            if engine_name(path).is_some() {
                cached_files.push((short, None, digest));
            } else {
                self.digest_memo.insert(path.clone(), Some(digest));
                cached_files.push((short, Some(path.clone()), digest));
            }
        }
        let mut shader_warnings = Vec::new();
        for warning in &shader.warnings {
            if warning.code == "shader.unset_static" {
                shader_warnings.push(warning.clone());
                if !self.warnings.contains(warning) {
                    self.warnings.push(warning.clone());
                }
            }
        }
        let kernel = self.gpu.kernel_ahead(&shader).map_err(of_card)?;
        let idx = self.made.len();
        self.source_index.insert(source.clone(), idx);
        // a pass of the engine stands there once for each look of the film; its file tells them apart
        let theirs = source.included().find_map(|path| Some(path.rsplit_once('/')?.1));
        let name = theirs.map_or(shader.name.clone(), |theirs| format!("{} of {theirs}", shader.name));
        self.made.push((name.clone(), shader.time, shader.from_cache, false, kernel.clone()));
        if let Some(cache) = &self.cache {
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            guard.entries.insert(
                source.clone(),
                CachedShader {
                    kernel: kernel.clone(),
                    name,
                    files: cached_files,
                    warnings: shader_warnings,
                },
            );
        }
        Ok(kernel)
    }

    /// Compiles these beside each other; [`Shaders::kernel`] takes them from here, and tells what is wrong with one.
    pub fn ahead(&mut self, sources: &[&ShaderSource]) {
        let mut asked: Vec<&ShaderSource> = Vec::new();
        for source in sources {
            record_source(&self.compiler, source);
            let known = self.source_index.contains_key(*source)
                || self.ready.iter().any(|ready| ready.0 == **source)
                || self.is_fresh_in_cache(source);
            if !known && !asked.contains(source) {
                asked.push(source);
            }
        }
        if asked.is_empty() {
            return;
        }
        let next = AtomicUsize::new(0);
        let progress = Mutex::new(CompileProgress::new(
            asked.len(),
            PROGRESS_INTERVAL,
            Instant::now(),
        ));
        let one = || {
            let mut own = Vec::new();
            while let Some(source) = asked.get(next.fetch_add(1, Ordering::Relaxed)) {
                let compiled = self.compiler.compile(source);
                let from_cache = matches!(&compiled, Ok(shader) if shader.from_cache);
                if let Ok(mut guard) = progress.lock() {
                    guard.record(from_cache, Instant::now(), std::io::stderr().lock());
                }
                own.push(((*source).clone(), compiled));
            }
            own
        };
        let threads = std::env::var("RENDOM_SHADER_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |all| all.get()));
        let threads = threads.clamp(1, MOST_AT_ONCE).min(asked.len());
        let ready: Vec<_> = std::thread::scope(|scope| {
            let all: Vec<_> = (0..threads).map(|_| scope.spawn(one)).collect();
            all.into_iter().flat_map(|own| own.join().expect("a compiler does not panic")).collect()
        });
        if let Ok(mut guard) = progress.lock() {
            guard.finish(std::io::stderr().lock());
        }
        self.ready.extend(ready);
    }

    /// Kernels of all of these, in their order.
    pub fn kernels_of(&mut self, sources: &[ShaderSource]) -> Result<Vec<Kernel>, Error> {
        let mut resolved: Vec<Option<Kernel>> = Vec::with_capacity(sources.len());
        let mut missing: Vec<&ShaderSource> = Vec::new();
        for source in sources {
            if let Some(&i) = self.source_index.get(source) {
                resolved.push(Some(self.made[i].4.clone()));
            } else if let Some(kernel) = self.try_cached(source) {
                resolved.push(Some(kernel));
            } else {
                resolved.push(None);
                missing.push(source);
            }
        }
        if !missing.is_empty() {
            self.ahead(&missing);
            for (slot, source) in resolved.iter_mut().zip(sources) {
                if slot.is_none() {
                    *slot = Some(self.kernel(source)?);
                }
            }
        }
        Ok(resolved.into_iter().map(|k| k.expect("every shader resolved")).collect())
    }

    /// Waits until the driver has made them all. How long that took since the beginning.
    pub fn wait(&self) -> Result<Duration, Error> {
        for (.., kernel) in &self.made {
            kernel.wait().map_err(of_card)?;
        }
        Ok(self.start.elapsed())
    }

    /// All kernels so far. While somebody holds them, the next renderer need not make them again.
    pub fn kernels(&self) -> Vec<Kernel> {
        self.made.iter().map(|made| made.4.clone()).collect()
    }

    /// What each shader so far has cost, in the order in which they were asked for.
    /// Waits for the driver.
    pub fn costs(&self) -> Vec<Cost> {
        let cost = |(name, compile, compiled, kept_in_mem, kernel): &(String, Duration, bool, bool, Kernel)| Cost {
            name: name.clone(),
            hash: kernel.hash().to_owned(),
            compile: *compile,
            compiled: *compiled,
            pipeline: if *kept_in_mem { Duration::ZERO } else { kernel.time() },
            kept: *kept_in_mem || kernel.from_cache(),
        };
        self.made.iter().map(cost).collect()
    }

    /// Warnings from compiled shaders that the author should act on (such as an unset `static` array).
    pub fn warnings(&self) -> &[Diagnostic] {
        &self.warnings
    }

    /// Path and content of every file that was compiled, sorted, for
    /// [`crate::FrameInputs::shaders`]. The paths do not depend on where the film lies.
    pub fn files(&self) -> Vec<(String, Digest)> {
        let files = self.files.iter();
        files
            .map(|(path, digest)| (path.clone(), *digest))
            .collect()
    }

    fn short(&self, path: &Path) -> String {
        if let Some(name) = engine_name(path) {
            return name;
        }
        let inside = path.strip_prefix(&self.folder);
        let short = inside.map_or_else(|_| path.into(), |inside| Path::new("film").join(inside));
        short.to_string_lossy().replace('\\', "/")
    }
}

/// Minimum time between progress lines on stderr during a cold shader compile.
const PROGRESS_INTERVAL: Duration = Duration::from_secs(3);

/// Throttled progress reporter for cold shader compilations. Emits nothing when every shader
/// hits the cache (`from_cache == true`) or when a cold batch finishes inside one interval.
struct CompileProgress {
    total: usize,
    done: usize,
    cold: usize,
    last_printed: Instant,
    last_printed_done: usize,
    printed_any: bool,
    interval: Duration,
}

impl CompileProgress {
    fn new(total: usize, interval: Duration, now: Instant) -> Self {
        Self {
            total,
            done: 0,
            cold: 0,
            last_printed: now,
            last_printed_done: 0,
            printed_any: false,
            interval,
        }
    }

    fn record(&mut self, from_cache: bool, now: Instant, mut out: impl std::io::Write) {
        self.done += 1;
        if !from_cache {
            self.cold += 1;
        }
        if self.cold > 0 && now.duration_since(self.last_printed) >= self.interval {
            let _ = writeln!(out, "compiling shaders {}/{}", self.done, self.total);
            self.last_printed = now;
            self.last_printed_done = self.done;
            self.printed_any = true;
        }
    }

    fn finish(&mut self, mut out: impl std::io::Write) {
        if self.printed_any && self.last_printed_done < self.done {
            let _ = writeln!(out, "compiling shaders {}/{}", self.done, self.total);
            self.last_printed_done = self.done;
        }
    }
}

/// The same files with their content of now, without compiling: which files a film takes follows from its scene and
/// from these files. One that is gone is left out. `folder` holds the scene file.
pub fn files_now(folder: &Path, names: impl IntoIterator<Item = String>) -> Vec<(String, Digest)> {
    let now = |name: String| {
        let path = match name.strip_prefix("film/") {
            Some(rest) => folder.join(rest),
            None => engine_path(&name).unwrap_or_else(|| PathBuf::from(&name)),
        };
        let bytes = read_file(std::path::absolute(&path).unwrap_or(path))?;
        Some((name, Digest::of(&bytes)))
    };
    names.into_iter().filter_map(now).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compile_progress_is_silent_when_warm() {
        let start = Instant::now();
        let mut p = CompileProgress::new(97, Duration::from_secs(3), start);
        let mut buf = Vec::new();
        for i in 1..=97 {
            p.record(true, start + Duration::from_secs(i), &mut buf);
        }
        p.finish(&mut buf);
        assert!(buf.is_empty(), "warm cache must print nothing, got {}", String::from_utf8_lossy(&buf));
    }

    #[test]
    fn compile_progress_throttles_cold_updates_and_finishes() {
        let start = Instant::now();
        let mut p = CompileProgress::new(97, Duration::from_secs(3), start);
        let mut buf = Vec::new();
        // Simulate 1 shader every 200 ms -> 97 shaders over 19.4 s (~6 throttled lines + final).
        for i in 1..=97 {
            p.record(false, start + Duration::from_millis(i * 200), &mut buf);
        }
        p.finish(&mut buf);
        let text = String::from_utf8(buf).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert!(!lines.is_empty(), "cold multi-second compile should report progress");
        assert!(lines.len() <= 8, "progress must be throttled, got {lines:?}");
        assert!(lines[0].starts_with("compiling shaders ") && lines[0].ends_with("/97"), "{lines:?}");
        assert_eq!(*lines.last().unwrap(), "compiling shaders 97/97");
    }

    #[test]
    fn compile_progress_stays_silent_for_quick_cold_batch() {
        let start = Instant::now();
        let mut p = CompileProgress::new(4, Duration::from_secs(3), start);
        let mut buf = Vec::new();
        for i in 1..=4 {
            p.record(false, start + Duration::from_millis(i * 200), &mut buf);
        }
        p.finish(&mut buf);
        assert!(buf.is_empty(), "sub-interval compile should stay quiet");
    }
}
