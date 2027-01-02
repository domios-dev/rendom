use crate::cache::{self, Version};
use crate::engine::{self, LIBRARY};
use crate::slang::{self, Input};
use crate::spirv::keep_infinities;
use crate::statics::{find_static, statics_from_zero};
use crate::tables::{Tables, tables_to_buffer};
use crate::{
    Diagnostic, Engine, Error, Layout, Place, Result, Target, default_cache_dir, engine_name, engine_path,
};
use std::collections::{BTreeMap, HashMap};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Generated shader file text with a precomputed 64-bit content hash and `Arc::ptr_eq` fast equality.
#[derive(Clone, Debug)]
struct FileText {
    text: Arc<str>,
    hash: u64,
}

impl FileText {
    fn new(text: Arc<str>) -> Self {
        // Fast 8-byte word hashing over UTF-8 bytes; collisions are resolved by exact PartialEq.
        let bytes = text.as_bytes();
        let mut h: u64 = 0xcbf29ce484222325 ^ (bytes.len() as u64);
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            let w = u64::from_ne_bytes(chunk.try_into().unwrap());
            h = (h ^ w).wrapping_mul(0x517cc1b727220a95);
        }
        for &b in chunks.remainder() {
            h = (h ^ u64::from(b)).wrapping_mul(0x517cc1b727220a95);
        }
        Self { text, hash: h }
    }
}

impl PartialEq for FileText {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.text, &other.text)
            || (self.hash == other.hash && *self.text == *other.text)
    }
}

impl Eq for FileText {}

impl Hash for FileText {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.hash.hash(state);
    }
}

/// How much work Slang puts into the SPIR-V. The driver optimises again in any case.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Optimize {
    None,
    #[default]
    Default,
    High,
}

/// Which pipeline stage a shader entry point targets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Stage {
    #[default]
    Compute,
    Vertex,
    Fragment,
}

/// One shader to be compiled: a file or a generated text, an entry point, stage, and settings.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ShaderSource {
    path: String,
    text: Option<Arc<str>>,
    entry: String,
    stage: Stage,
    defines: Vec<(String, String)>,
    dirs: Vec<String>,
    files: BTreeMap<String, FileText>,
    optimize: Optimize,
    debug: bool,
}

impl ShaderSource {
    /// A shader on disk. Errors name the file by its full path.
    pub fn file(path: impl AsRef<Path>) -> Self {
        Self::make(full(path.as_ref()), None)
    }

    /// A shader made by a program. `name` is what errors call it. To make an error point at the line of the author
    /// instead, write `#line 12 "C:/film/look.slang"` before each part that came from a file ([`line_mark`] does it).
    pub fn text(name: &str, text: impl Into<Arc<str>>) -> Self {
        Self::make(clean(name), Some(text.into()))
    }

    fn make(path: String, text: Option<Arc<str>>) -> Self {
        ShaderSource {
            path,
            text,
            entry: "main".into(),
            stage: Stage::Compute,
            defines: vec![],
            dirs: vec![],
            files: BTreeMap::new(),
            optimize: Optimize::Default,
            debug: false,
        }
    }

    /// The function to run; `main` when not given.
    pub fn entry(mut self, name: &str) -> Self {
        self.entry = name.into();
        self
    }

    /// Which pipeline stage to compile (`Stage::Compute` by default).
    pub fn stage(mut self, stage: Stage) -> Self {
        self.stage = stage;
        self
    }

    pub fn define(mut self, name: &str, value: impl ToString) -> Self {
        self.defines.push((name.into(), value.to_string()));
        self
    }

    /// Another folder for `#include` and `import`, after the folder of the file itself.
    pub fn include_dir(mut self, dir: impl AsRef<Path>) -> Self {
        self.dirs.push(full(dir.as_ref()));
        self
    }

    /// Replaces the shader file path (useful when cloning a pre-populated template with shared library files).
    pub fn with_path(mut self, path: impl AsRef<Path>) -> Self {
        self.path = full(path.as_ref());
        self.text = None;
        self
    }

    /// A generated file that `#include "name"` finds before it looks on disk.
    pub fn with_file(mut self, name: &str, text: impl Into<Arc<str>>) -> Self {
        self.files.insert(clean(name), FileText::new(text.into()));
        self
    }

    pub fn optimize(mut self, o: Optimize) -> Self {
        self.optimize = o;
        self
    }

    /// Keep names and lines in the SPIR-V, for tools such as Nsight or RenderDoc.
    pub fn debug(mut self, on: bool) -> Self {
        self.debug = on;
        self
    }

    /// File name and entry point, for people.
    pub fn name(&self) -> String {
        format!(
            "{}:{}",
            self.path.rsplit('/').next().unwrap_or(&self.path),
            self.entry
        )
    }

    /// The files on the disk that its generated files include: those of a film.
    pub fn included(&self) -> impl Iterator<Item = &str> {
        let lines = self.files.values().flat_map(|ft| ft.text.lines());
        lines.filter_map(|line| line.strip_prefix("#include \"")?.strip_suffix('"'))
    }

    pub fn path(&self) -> &str {
        &self.path
    }
}

/// `#line` for generated code: the next line of the text is line `line` of `file`.
pub fn line_mark(line: u32, file: &str) -> String {
    format!("#line {line} \"{}\"\n", file.replace('\\', "/"))
}

/// A compiled shader, ready to be made into a kernel by `rendom-gpu`.
#[derive(Clone, Debug)]
pub struct Shader {
    /// File and entry point, for people.
    pub name: String,
    pub entry: String,
    pub(crate) spirv: Arc<[u32]>,
    target: Target,
    pub layout: Layout,
    /// Large tables of constants that the kernel brings along; they are no input anybody has to give.
    pub tables: Option<Arc<Tables>>,
    /// SHA-256 of the target binary, the numbers of the tables included.
    pub hash: String,
    /// Every file it was made of: those on disk, and those of the engine ([`crate::engine_name`]).
    /// [`crate::read_file`] gives the text of both.
    pub files: Vec<PathBuf>,
    pub warnings: Vec<Diagnostic>,
    pub from_cache: bool,
    pub time: Duration,
}

/// Compiles Slang to SPIR-V, with a cache on disk.
#[derive(Clone, Debug)]
pub struct Compiler {
    cache: Option<PathBuf>,
    dirs: Vec<String>,
    library: BTreeMap<String, Arc<str>>,
    target: Target,
}

impl Default for Compiler {
    fn default() -> Self {
        Self::new()
    }
}

impl Compiler {
    /// With the cache in the default folder.
    pub fn new() -> Self {
        Compiler {
            cache: Some(default_cache_dir().join("shaders")),
            dirs: vec![],
            library: BTreeMap::new(),
            target: Target::default(),
        }
    }

    /// Compiles for the device's shader target.
    pub fn target(mut self, target: Target) -> Self {
        self.target = target;
        self
    }

    /// Another folder for the cache, or none at all.
    pub fn cache_dir(mut self, dir: Option<PathBuf>) -> Self {
        self.cache = dir;
        self
    }

    /// A folder all shaders may include from.
    pub fn include_dir(mut self, dir: impl AsRef<Path>) -> Self {
        self.dirs.push(full(dir.as_ref()));
        self
    }

    /// A shader file that is part of the program: `#include "rendom/accel.slang"`.
    pub fn library(mut self, name: &str, text: &str) -> Self {
        self.library
            .insert(format!("{LIBRARY}/{name}"), text.into());
        self
    }

    fn load(&self, s: &ShaderSource, path: &str) -> Option<Arc<[u8]>> {
        if let Some(bytes) = path.strip_prefix(LIBRARY)
            .and_then(|path| path.strip_prefix('/'))
            .and_then(|name| self.target.library(name))
        {
            return Some(Arc::from(bytes));
        }
        let bytes = |t: &Arc<str>| Arc::from(t.as_bytes());
        if let Some(t) = s.text.as_ref().filter(|_| path == s.path) {
            return Some(bytes(t));
        }
        if let Some(t) = self.library.get(path) {
            return Some(bytes(t));
        }
        // generated files are found by their name in every folder that is searched
        let folder = s.path.rsplit_once('/').map(|(d, _)| d);
        for d in folder
            .into_iter()
            .chain(s.dirs.iter().chain(&self.dirs).map(|d| d.as_str()))
        {
            if let Some(t) = path
                .strip_prefix(d)
                .map(|p| p.trim_start_matches('/'))
                .and_then(|p| Some((p, s.files.get(p)?)))
            {
                return engine::newer(t.0).or(Some(bytes(&t.1.text)));
            }
        }
        if let Some(t) = s.files.get(path) {
            return Some(bytes(&t.text));
        }
        engine::read(path)
    }

    fn request(&self, s: &ShaderSource, places: &Places) -> String {
        // Each film file has records of its own. Else all scenes on this machine would share the few places of one pass
        // of the engine, and push each other out.
        let own: Vec<String> = s
            .files
            .iter()
            .flat_map(|(name, ft)| {
                let included = ft.text.lines().filter_map(|line| line.strip_prefix("#include \"")?.strip_suffix('"'));
                included.map(move |path| format!("{name} {}", places.short(path)))
            })
            .collect();
        let dirs: Vec<String> = s
            .dirs
            .iter()
            .chain(&self.dirs)
            .map(|dir| places.short(dir))
            .collect();
        let dirs = dirs.iter().flat_map(|d| [&b"dir"[..], d.as_bytes()]);
        let defines = s
            .defines
            .iter()
            .flat_map(|(n, v)| [&b"define"[..], n.as_bytes(), v.as_bytes()]);
        let theirs = own.iter().flat_map(|t| [&b"includes"[..], t.as_bytes()]);
        let options = [s.optimize as u8, s.debug as u8];
        let stage_tag: &[u8] = match s.stage {
            Stage::Compute => &[],
            Stage::Vertex => b"stage:vert",
            Stage::Fragment => b"stage:frag",
        };
        let extra = (!stage_tag.is_empty()).then_some(stage_tag);
        cache::hash(
            [
                &b"rendom shader 6"[..],
                slang::RELEASE.as_bytes(),
                s.path.as_bytes(),
                s.entry.as_bytes(),
                &options,
            ]
            .into_iter()
            .chain(self.target.cache_parts())
            .chain([self.target.constants().as_bytes()])
            .chain(dirs)
            .chain(defines)
            .chain(theirs)
            .chain(extra),
        )
    }

    /// Compiles, or takes the result from the cache.
    pub fn compile(&self, s: &ShaderSource) -> Result<Shader> {
        self.attempt(s).1
    }

    /// Also tells which files were looked at, whatever came of it.
    pub(crate) fn attempt(&self, s: &ShaderSource) -> (Seen, Result<Shader>) {
        let mut seen: Seen = vec![];
        let r = self.build(s, &mut seen);
        (seen, r)
    }

    fn build(&self, s: &ShaderSource, seen: &mut Seen) -> Result<Shader> {
        let start = Instant::now();
        Engine::now()?;
        let mut known: HashMap<String, Option<Arc<[u8]>>> = HashMap::new();
        let mut read = |path: &str| -> Option<Arc<[u8]>> {
            let path = clean(path);
            known
                .entry(path.clone())
                .or_insert_with(|| self.load(s, &path))
                .clone()
        };
        // names and lines kept in the SPIR-V are those of this film
        let places = match s.debug {
            true => Places(vec![]),
            false => Places::new(s.dirs.iter().chain(&self.dirs)),
        };
        let request = self.request(s, &places);
        // Several processes often start with the same new shader: one compiles it, the others wait and take it.
        let mut turn = None;
        if let Some(dir) = &self.cache {
            for _ in 0..2 {
                if let Some((v, binary)) = cache::find(dir, self.target, &request, |p| read(&places.long(p)).map(digest))
                    && let Some(spirv) = self.target.cached_words(&binary)
                {
                    let v = v.map_paths(|path| places.long(path));
                    seen.clone_from(&v.files);
                    return Ok(Shader::new(self.target, s, spirv, v, true, start, &mut read));
                }
                if turn.is_none() {
                    turn = cache::turn(dir, &request);
                }
            }
        }

        let main = read(&s.path);
        seen.push((s.path.clone(), main.clone().map(digest)));
        let main = main.ok_or_else(|| {
            Error::new(
                "shader.file_missing",
                format!("The shader file {} cannot be read", s.path),
                "Check the path; relative paths start at the working directory of the process.",
            )
        })?;
        let text = String::from_utf8_lossy(&main);
        let mut dirs: Vec<String> = s.dirs.iter().chain(&self.dirs).cloned().collect();
        dirs.push(LIBRARY.into());
        let mut defines = s.defines.clone();
        defines.push(("RENDOM_PUSH_CONSTANT".into(), self.target.constants().into()));
        let input = Input {
            path: &s.path,
            text: &text,
            entry: &s.entry,
            dirs: &dirs,
            defines: &defines,
            optimize: match s.optimize {
                Optimize::None => 0,
                Optimize::Default => 1,
                Optimize::High => 2,
            },
            debug: if s.debug { 2 } else { 0 },
            stage: match s.stage {
                Stage::Compute => 0,
                Stage::Vertex => 1,
                Stage::Fragment => 2,
            },
        };
        let (ok, out) = slang::compile(&input, &mut |path| {
            let bytes = read(path);
            let path = clean(path);
            if !seen.iter().any(|(p, _)| *p == path) {
                seen.push((path, bytes.clone().map(digest)));
            }
            bytes
        })?;
        let diagnostics = diagnostics(&out.diagnostics);
        if !ok {
            return Err(failure(s, &out.failure, &out.diagnostics, diagnostics));
        }
        let layout = Layout::read(&out.reflection, &s.entry, &s.path, s.stage)?;
        let spirv = keep_infinities(&out.spirv).ok_or_else(|| {
            Error::new(
                "shader.spirv",
                format!("Slang wrote SPIR-V for {} that cannot be read", s.path),
                "This is a mistake in the engine; report it with the shader.",
            )
        })?;
        let bytes: Vec<u8> = spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
        // Slang remarks that ray queries raise the profile; nobody can do anything about it
        let warnings = diagnostics
            .into_iter()
            .filter(|d| d.code != "E41012")
            .collect();
        let mut version = Version {
            files: seen.clone(),
            binary: cache::hash([&bytes[..]]),
            layout,
            warnings,
        };
        if let Some(dir) = &self.cache
            && let Err(e) = cache::store(
                dir,
                self.target,
                &request,
                &version.clone().map_paths(|path| places.short(path)),
                &bytes,
            )
        {
            version.warnings.push(Diagnostic {
                code: "CACHE".into(),
                severity: "warning".into(),
                message: format!(
                    "The compiled shader could not be kept in {}: {e}",
                    dir.display()
                ),
                place: None,
            });
        }
        drop(turn);
        Ok(Shader::new(self.target, s, spirv, version, false, start, &mut read))
    }

    /// Would a compile now see other text than before?
    pub(crate) fn differs(&self, s: &ShaderSource, seen: &Seen) -> bool {
        seen.iter().any(|(p, h)| self.load(s, p).map(digest) != *h)
    }
}

/// The folders on the disk that are searched, such as that of a film. The cache calls them by their place in the list,
/// so that the passes of the engine are compiled once and not again for every film.
struct Places(Vec<String>);

impl Places {
    fn new<'a>(dirs: impl Iterator<Item = &'a String>) -> Self {
        let mut own: Vec<String> = Vec::new();
        for dir in dirs.filter(|dir| !dir.starts_with(LIBRARY)) {
            if !own.contains(dir) {
                own.push(dir.clone());
            }
        }
        // Where one lies in another, a path has two names, and one of them could be left unchecked in another film.
        // Then all keep their own.
        let inside = |a: &String, b: &String| rest(a, b).is_some();
        if own.iter().any(|a| own.iter().any(|b| a != b && inside(a, b))) {
            own.clear();
        }
        Self(own)
    }

    /// `C:/film/a.slang` as `?0/a.slang`; no file can have such a name.
    fn short(&self, path: &str) -> String {
        let mut all = self.0.iter().enumerate();
        let found = all.find_map(|(i, dir)| Some(format!("?{i}{}", rest(path, dir)?)));
        found.unwrap_or_else(|| path.into())
    }

    fn long(&self, path: &str) -> String {
        let found = path.strip_prefix('?').and_then(|path| {
            let (i, rest) = path.split_at(path.find('/').unwrap_or(path.len()));
            Some(format!("{}{rest}", self.0.get(i.parse::<usize>().ok()?)?))
        });
        found.unwrap_or_else(|| path.into())
    }
}

/// What comes behind a folder in a path: nothing, or `/a.slang`.
fn rest<'a>(path: &'a str, dir: &str) -> Option<&'a str> {
    let rest = path.strip_prefix(dir)?;
    (rest.is_empty() || rest.starts_with('/')).then_some(rest)
}

/// Files and the hashes of their text, the ones looked for in vain included.
pub(crate) type Seen = Vec<(String, Option<String>)>;

fn digest(b: Arc<[u8]>) -> String {
    cache::hash([&b[..]])
}

impl Shader {
    /// The program for this target, ready to hand to its graphics backend.
    pub fn binary(&self, target: Target) -> Result<&[u8]> {
        if self.target != target {
            return Err(Error::new(
                "shader.target",
                format!("{} was compiled for {:?}, not {target:?}", self.name, self.target),
                "Compile the shader for the device's target.",
            ));
        }
        // SAFETY: every byte of a u32 is initialized and the slice retains the words' lifetime.
        Ok(unsafe {
            std::slice::from_raw_parts(self.spirv.as_ptr().cast(), size_of_val(self.spirv.as_ref()))
        })
    }

    fn new(
        target: Target,
        s: &ShaderSource,
        spirv: Vec<u32>,
        v: Version,
        from_cache: bool,
        start: Instant,
        mut read: impl FnMut(&str) -> Option<Arc<[u8]>>,
    ) -> Shader {
        // The files and the hash on the disk are those of the program as Slang wrote it, so the numbers of a table count,
        // and what was kept before these steps existed is still good.
        let (spirv, hash, unset) = match statics_from_zero(&spirv) {
            Some(found) => match found.words {
                Some(spirv) => {
                    let bytes: Vec<u8> = spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
                    (spirv, cache::hash([&bytes[..]]), found.unset)
                }
                None => (spirv, v.binary, found.unset),
            },
            None => (spirv, v.binary, vec![]),
        };
        let (spirv, tables, hash) = match tables_to_buffer(&spirv, &v.layout) {
            Some((spirv, tables)) => (spirv, Some(Arc::new(tables)), cache::hash([hash.as_bytes(), b"tables 1"])),
            None => (spirv, None, hash),
        };
        let mut warnings: Vec<Diagnostic> = v.warnings.into_iter().map(open_place).collect();
        for name in unset {
            let place = find_static(&name, &v.files, &mut read);
            warnings.push(open_place(Diagnostic {
                code: "shader.unset_static".into(),
                severity: "warning".into(),
                message: format!("static `{name}` may be read before it is set; give it a first value"),
                place,
            }));
        }
        Shader {
            name: s.name(),
            entry: s.entry.clone(),
            spirv: spirv.into(),
            target,
            layout: v.layout,
            tables,
            hash,
            files: v
                .files
                .iter()
                .filter(|(_, h)| h.is_some())
                .filter_map(|(p, _)| file_of(s, p))
                .collect(),
            warnings,
            from_cache,
            time: start.elapsed(),
        }
    }
}

/// The file behind a path that was looked at; None for a generated text. What another crate of the engine hands over
/// as text, `rendom/shading/stone.slang`, is found in every folder, but it is one file.
fn file_of(s: &ShaderSource, path: &str) -> Option<PathBuf> {
    let mut handed = s.files.keys().filter(|name| name.starts_with("rendom/"));
    if let Some(name) = handed.find(|name| path.strip_suffix(*name).is_some_and(|p| p.ends_with('/'))) {
        return engine_path(name);
    }
    match engine_name(path) {
        Some(name) => engine_path(&name),
        None => Some(PathBuf::from(path)).filter(|path| path.is_file()),
    }
}

/// The remark with a place that a person can open.
fn open_place(mut d: Diagnostic) -> Diagnostic {
    if let Some(p) = &mut d.place {
        p.file = engine::shown(std::mem::take(&mut p.file));
    }
    d
}

/// Slang's lines for programs: code, severity, file, line, column, end line, end column, text; parted by tabs.
fn diagnostics(text: &str) -> Vec<Diagnostic> {
    let mut all: Vec<Diagnostic> = vec![];
    for l in text.lines() {
        let f: Vec<&str> = l.splitn(8, '\t').collect();
        let [code, severity, file, line, column, _, _, message] = f[..] else {
            continue;
        };
        let place = (!file.is_empty()).then(|| Place {
            file: clean(file),
            line: line.parse().unwrap_or(0),
            column: column.parse().unwrap_or(0),
        });
        if severity == "span" {
            // more about the remark before: the exact name, the expected type
            if let Some(d) = all.last_mut()
                && !message.is_empty()
                && !d.message.contains(message)
            {
                d.message = format!("{}: {}", d.message, message);
            }
            continue;
        }
        let severity = if severity.contains("error") {
            "error"
        } else {
            severity
        };
        all.push(Diagnostic {
            code: code.into(),
            severity: severity.into(),
            message: message.into(),
            place,
        });
    }
    all
}

fn failure(s: &ShaderSource, step: &str, raw: &str, diagnostics: Vec<Diagnostic>) -> Error {
    let diagnostics: Vec<_> = diagnostics.into_iter().map(open_place).collect();
    let errors: Vec<_> = diagnostics
        .iter()
        .filter(|d| d.severity == "error")
        .collect();
    let first = errors
        .iter()
        .find(|d| d.place.as_ref().is_some_and(|p| p.line > 0))
        .or(errors.first());
    let (message, place) = match first {
        Some(d) => (format!("{} ({})", d.message, d.code), d.place.clone()),
        None => (
            format!("Slang could not {step} of {}: {}", s.path, raw.trim()),
            None,
        ),
    };
    let next_step = match &place {
        Some(p) => format!("Correct line {} of {} and save it.", p.line, p.file),
        None if step == "find the entry point" => format!(
            "Write [shader(\"compute\")] [numthreads(8, 8, 1)] void {}(...) in {}.",
            s.entry, s.path
        ),
        None => "Read the message; it is all the compiler said.".into(),
    };
    Error {
        code: "shader.compile",
        message,
        next_step,
        place,
        diagnostics,
    }
}

fn full(p: &Path) -> String {
    clean(&std::path::absolute(p).unwrap_or(p.into()).to_string_lossy())
}

/// Forward slashes, without `.` and `..`. A file of the engine lies in no folder of the disk, whatever stands before.
pub(crate) fn clean(path: &str) -> String {
    let mut path = path.replace('\\', "/");
    if let Some(at) = path.rfind(LIBRARY) {
        path.drain(..at);
    }
    let mut out: Vec<&str> = vec![];
    for part in path.split('/') {
        match part {
            "." => {}
            ".." if out.last().is_some_and(|l| !l.is_empty() && *l != "..") => {
                out.pop();
            }
            p => out.push(p),
        }
    }
    out.join("/")
}
