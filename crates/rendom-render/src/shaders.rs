//! Compiles the shaders of a film: the engine's passes, with the film's own functions in them,
//! and the module `names`.

use crate::error::{of_card, refused};
use crate::values::{buffer_name, known, slang, word};
use rendom_core::{Digest, Error, Failure, Name};
use rendom_gpu::{Device, Kernel};
use rendom_scene::{FrameState, Look, MOST_BANDS, Scene};
use rendom_shader::{Compiler, ShaderSource, engine_name, engine_path, read_file};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const ENGINE: &str = "<rendom>/render";

/// Makes kernels and remembers every file they were made of.
pub struct Shaders {
    gpu: Device,
    compiler: Compiler,
    folder: PathBuf,
    files: BTreeMap<String, Digest>,
    made: Vec<(String, Duration, bool, Kernel)>,
    start: Instant,
}

/// What a shader has cost at the start of a film.
#[derive(Debug, Clone)]
pub struct Cost {
    /// File and entry point.
    pub name: String,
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
        let base = if folder.as_os_str().is_empty() {
            Path::new(".")
        } else {
            folder
        };
        let folder = std::path::absolute(base).unwrap_or_else(|_| base.into());
        Self {
            gpu: gpu.clone(),
            compiler: Compiler::new()
                .include_dir(rendom_core::SLANG_FOLDER)
                .include_dir(rendom_motion::SLANG_FOLDER)
                .include_dir(&folder),
            folder,
            files: BTreeMap::new(),
            made: Vec::new(),
            start: Instant::now(),
        }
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

    /// Compiles and hands the shader to the driver.
    pub fn kernel(&mut self, source: &ShaderSource) -> Result<Kernel, Error> {
        let shader = self.compiler.compile(source).map_err(|error| {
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
        for path in &shader.files {
            let bytes = read_file(path).ok_or_else(|| {
                let message = format!("{} cannot be read", path.display());
                Error::new(Failure::Engine, "render.no_shader", message, "try again")
            })?;
            self.files.insert(self.short(path), Digest::of(&bytes));
        }
        let kernel = self.gpu.kernel_ahead(&shader).map_err(of_card)?;
        self.made.push((shader.name, shader.time, shader.from_cache, kernel.clone()));
        Ok(kernel)
    }

    /// Compiles these beside each other into the cache on disk, where [`Shaders::kernel`] finds them. It also tells what
    /// is wrong with one.
    pub fn ahead(&self, sources: &[&ShaderSource]) {
        std::thread::scope(|scope| {
            for source in sources {
                scope.spawn(|| self.compiler.compile(source).ok());
            }
        });
    }

    /// Waits until the driver has made them all. How long that took since the beginning.
    pub fn wait(&self) -> Result<Duration, Error> {
        for (.., kernel) in &self.made {
            kernel.wait().map_err(of_card)?;
        }
        Ok(self.start.elapsed())
    }

    /// What each shader so far has cost, in the order in which they were asked for.
    /// Waits for the driver.
    pub fn costs(&self) -> Vec<Cost> {
        let cost = |(name, compile, compiled, kernel): &(String, Duration, bool, Kernel)| Cost {
            name: name.clone(),
            compile: *compile,
            compiled: *compiled,
            pipeline: kernel.time(),
            kept: kernel.from_cache(),
        };
        self.made.iter().map(cost).collect()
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

/// Text of the module `names`: ids of the objects, and places in the buffer `film_values`. The
/// values of `look` are there only in the pass of this look, and so are the functions for the values of its pieces:
/// `piece_heat(hit)`.
pub fn names(scene: &Scene, look: Option<&Look>) -> Result<String, Error> {
    let mut lines = BTreeMap::new();
    let mut add = |prefix: &str, name: &Name, value: String| {
        let word = format!("{prefix}_{}", name.in_shader());
        match lines.insert(word.clone(), value) {
            None => Ok(()),
            Some(_) => Err(refused(
                "render.name_twice",
                format!("two names become {word} in shaders"),
                "rename one of them; a dot and an underscore look the same there",
            )),
        }
    };
    for object in &scene.objects {
        add("OBJECT", &object.name, format!("{:#010x}", object.id().0))?;
    }
    let mut place = 0;
    for name in scene.tracks.keys() {
        add("VALUE", name, place.to_string())?;
        place += 1;
    }
    for (name, numbers) in look.iter().flat_map(|look| &look.values) {
        add("LOOK", name, place.to_string())?;
        place += numbers.len();
    }
    let mut text = String::from("module names;\n");
    let mut own = BTreeMap::new();
    // the last pass of a film asks for names as well, but it has no hit
    if look.is_some_and(|look| look.surface.is_some()) {
        for (name, kind) in known(scene) {
            if let Some(other) = own.insert(word(&name), (name.clone(), kind)) {
                return Err(refused(
                    "render.name_twice",
                    format!(
                        "\"{}\" and \"{name}\" of the pieces become one name in shaders",
                        other.0
                    ),
                    "rename one of the two columns; a dot and an underscore look the same there",
                ));
            }
        }
    }
    if !own.is_empty() {
        text += "import hit;\n";
    }
    // the value of a body in a copy is that of the copy
    let row = match scene.copy_bits() {
        0 => "hit.row".to_owned(),
        // passes without such functions do not get the table either
        _ if own.is_empty() => String::new(),
        bits => {
            let rows = crate::values::COPY_ROWS;
            text += &format!("public StructuredBuffer<uint> {rows};\n");
            format!("hit.row >> 31 != 0 ? {rows}[(hit.row & 0x7fffffffu) >> {bits}] : hit.row")
        }
    };
    for (short, (name, kind)) in own {
        let (kind, buffer) = (slang(kind), buffer_name(&name));
        text += &format!(
            "public StructuredBuffer<{kind}> {buffer};\npublic {kind} piece_{short}(Hit hit)\n\
             {{ if (hit.row == NO_PIECE) return {kind}(0); return {buffer}[{row}]; }}\n"
        );
    }
    for (word, value) in lines {
        text += &format!("public static const uint {word} = {value};\n");
    }
    text += "public StructuredBuffer<float> film_values;\n\
             public float filmValue(uint place) { return film_values[place]; }\n\
             public float3 filmValue3(uint place)\n\
             { return float3(film_values[place], film_values[place + 1], film_values[place + 2]); }\n";
    if look.is_some_and(|look| look.bands().is_some()) {
        text += &format!(
            "public float3 filmBand(float light)\n{{ uint at = LOOK_BANDS; for (uint i = 1; i < {MOST_BANDS}; i++) \
             if (light >= film_values[LOOK_BANDS + 4 * i + 3]) at = LOOK_BANDS + 4 * i; return filmValue3(at); }}\n"
        );
    }
    Ok(text)
}

/// The numbers behind [`names`] at one moment, never none.
pub fn values(state: &FrameState, look: Option<&Look>) -> Vec<f32> {
    let tracks = state.values.values().copied();
    let own = look.iter().flat_map(|look| look.values.values().flatten());
    let mut all: Vec<f32> = tracks.chain(own.copied()).collect();
    if all.is_empty() {
        all.push(0.0);
    }
    all
}
