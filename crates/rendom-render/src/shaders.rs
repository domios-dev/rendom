//! Compiles the shaders of a film: the engine's passes, with the film's own functions in them,
//! and the module `names`.

use crate::error::{of_card, refused};
use rendom_core::{Digest, Error, Failure, Name};
use rendom_gpu::{Device, Kernel};
use rendom_scene::{FrameState, Look, Scene};
use rendom_shader::{Compiler, ShaderSource};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const ENGINE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/slang");

/// Makes kernels and remembers every file they were made of.
pub struct Shaders {
    gpu: Device,
    compiler: Compiler,
    folder: PathBuf,
    files: BTreeMap<String, Digest>,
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
            let ours = [
                ENGINE,
                rendom_geometry::SLANG_FOLDER,
                rendom_look::SLANG_FOLDER,
            ]
            .map(|f| f.replace('\\', "/"));
            if missing_include {
                error.next = "check the #include path; shader includes resolve relative to the \
                              shader file and the scene folder"
                    .into();
            } else if place
                .is_some_and(|place| ours.iter().any(|folder| place.file.starts_with(folder)))
            {
                error.next = "write the film's function with its name and signature as shown in \
                              `rendom guide shaders` (film.slang)"
                    .into();
            }
            error
        })?;
        for path in &shader.files {
            let bytes = std::fs::read(path).map_err(|error| {
                let message = format!("{} cannot be read: {error}", path.display());
                Error::new(Failure::Engine, "render.no_shader", message, "try again")
            })?;
            self.files.insert(self.short(path), Digest::of(&bytes));
        }
        self.gpu.kernel(&shader).map_err(of_card)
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
        let roots = roots(&self.folder);
        let inside = roots.iter().find_map(|(root, name)| {
            let root = std::path::absolute(root).ok()?;
            Some(Path::new(name).join(path.strip_prefix(root).ok()?))
        });
        let short = inside.unwrap_or_else(|| path.into());
        short.to_string_lossy().replace('\\', "/")
    }
}

/// The folders of shader files, and how [`Shaders::files`] calls them.
fn roots(folder: &Path) -> [(&Path, &'static str); 6] {
    [
        (folder, "film"),
        (Path::new(ENGINE), "render"),
        (Path::new(rendom_look::SLANG_FOLDER), "look"),
        (Path::new(rendom_core::SLANG_FOLDER), "core"),
        (Path::new(rendom_motion::SLANG_FOLDER), "motion"),
        (Path::new(rendom_geometry::SLANG_FOLDER), "geometry"),
    ]
}

/// The same files with their content of now, without compiling: which files a film takes follows from its scene and
/// from these files. One that is gone is left out. `folder` holds the scene file.
pub fn files_now(folder: &Path, names: impl IntoIterator<Item = String>) -> Vec<(String, Digest)> {
    let now = |name: String| {
        let (root, rest) = name.split_once('/')?;
        let known = roots(folder).into_iter().find(|(_, short)| *short == root);
        let path = known.map_or_else(|| PathBuf::from(&name), |(root, _)| root.join(rest));
        let bytes = std::fs::read(path).ok()?;
        Some((name, Digest::of(&bytes)))
    };
    names.into_iter().filter_map(now).collect()
}

/// Text of the module `names`: ids of the objects, and places in the buffer `film_values`. The
/// values of `look` are there only in the pass of this look.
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
    for (word, value) in lines {
        text += &format!("public static const uint {word} = {value};\n");
    }
    text += "public StructuredBuffer<float> film_values;\n\
             public float filmValue(uint place) { return film_values[place]; }\n\
             public float3 filmValue3(uint place)\n\
             { return float3(film_values[place], film_values[place + 1], film_values[place + 2]); }\n";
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
