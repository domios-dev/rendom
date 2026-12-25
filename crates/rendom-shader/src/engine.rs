//! The engine's own shader files. They lie in the program, so it needs no source folder.
//!
//! Every file has a name that no disk knows: `<rendom>/look/surface.slang`. The first word after `<rendom>` is the
//! crate, `rendom-look`; what lies there under `slang/rendom/` keeps its own name, `<rendom>/rendom/accel.slang`.
//! Search paths, errors, caches and the identity of a frame use these names, wherever the text comes from.
//!
//! A developer sets [`SWITCH`] to a working tree of RENDOM. Then the text is read from that tree at every compile, and
//! nothing of it from the program.
use crate::compiler::clean;
use crate::{Error, Result};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The environment variable that names a working tree of RENDOM, to try changed shaders without a new build.
pub const SWITCH: &str = "RENDOM_SHADERS";

/// The folder all engine files seem to lie in. Windows allows no such name on disk.
pub(crate) const LIBRARY: &str = "<rendom>";

/// Name below [`LIBRARY`], and text. Written by `build.rs`, sorted by name.
static FILES: &[(&str, &str)] = include!(concat!(env!("OUT_DIR"), "/engine_files.rs"));

/// Where the text of the engine's shaders comes from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Engine {
    /// Out of the program.
    Program,
    /// Out of the working tree that [`SWITCH`] names.
    Tree(PathBuf),
}

impl Engine {
    /// What holds now. A switch that names no working tree is an error: silently taking the text of the program
    /// would show a developer the old picture.
    pub fn now() -> Result<Engine> {
        let Some(tree) = tree() else {
            return Ok(Engine::Program);
        };
        if tree.join("crates/rendom-core/slang").is_dir() {
            return Ok(Engine::Tree(tree));
        }
        Err(Error::new(
            "shader.no_tree",
            format!(
                "{SWITCH} is {}, which is no working tree of RENDOM",
                tree.display()
            ),
            format!(
                "Set {SWITCH} to the folder that holds crates/, or remove it to use the shaders in the program."
            ),
        ))
    }
}

fn tree() -> Option<PathBuf> {
    let tree = std::env::var_os(SWITCH).filter(|v| !v.is_empty())?;
    Some(std::path::absolute(&tree).unwrap_or(tree.into()))
}

/// Number of shader files in the program.
pub fn engine_files() -> usize {
    FILES.len()
}

/// The place in a working tree of a name such as `look/surface.slang`.
fn in_tree(tree: &Path, name: &str) -> Option<PathBuf> {
    let (owner, rest) = name.split_once('/')?;
    Some(match owner {
        "rendom" if rest.starts_with("shading/") => {
            tree.join("crates/rendom-shading/slang").join(name)
        }
        "rendom" => tree.join("crates/rendom-shader/slang").join(name),
        _ => tree.join(format!("crates/rendom-{owner}/slang")).join(rest),
    })
}

/// The place on disk of a clean path; None for an engine file that lies in the program.
pub(crate) fn on_disk(path: &str) -> Option<PathBuf> {
    match name_of(path) {
        None => Some(path.into()),
        Some(name) => in_tree(&tree()?, name),
    }
}

fn name_of(path: &str) -> Option<&str> {
    path.strip_prefix(LIBRARY)?.strip_prefix('/')
}

/// The text of a clean path, of the engine or on disk.
pub(crate) fn read(path: &str) -> Option<Arc<[u8]>> {
    if let Some(file) = on_disk(path) {
        return std::fs::read(file).ok().map(Arc::from);
    }
    let name = name_of(path)?;
    let at = FILES.binary_search_by(|(n, _)| (*n).cmp(name)).ok()?;
    Some(FILES[at].1.as_bytes().into())
}

/// The text in the working tree of a file that another crate hands over as text of the program, if [`SWITCH`] is set.
pub(crate) fn newer(name: &str) -> Option<Arc<[u8]>> {
    let file = in_tree(&tree()?, name.starts_with("rendom/").then_some(name)?)?;
    std::fs::read(file).ok().map(Arc::from)
}

/// The path as a person can open it: in the working tree when [`SWITCH`] is set.
pub(crate) fn shown(path: String) -> String {
    match on_disk(&path) {
        Some(file) => clean(&file.to_string_lossy()),
        None => path,
    }
}

/// The name of an engine file, `look/surface.slang`, from its path or from the place of an error. None for every
/// other file. The name is the same whether the text lies in the program or in a working tree.
pub fn engine_name(path: impl AsRef<Path>) -> Option<String> {
    let path = clean(&path.as_ref().to_string_lossy());
    if let Some(name) = name_of(&path) {
        return Some(name.into());
    }
    let tree = clean(&tree()?.to_string_lossy());
    let inside = path.strip_prefix(&tree)?.strip_prefix("/crates/rendom-")?;
    let (owner, rest) = inside.split_once("/slang/")?;
    Some(match rest.starts_with("rendom/") {
        true => rest.into(),
        false => format!("{owner}/{rest}"),
    })
}

/// The path of the engine file with this name; None when the engine has no such file.
pub fn engine_path(name: &str) -> Option<PathBuf> {
    let path = format!("{LIBRARY}/{}", clean(name));
    let there = match on_disk(&path) {
        Some(file) => file.is_file(),
        None => read(&path).is_some(),
    };
    there.then(|| path.into())
}

/// The bytes of a file as the compiler sees them: of the engine, or on disk.
pub fn read_file(path: impl AsRef<Path>) -> Option<Arc<[u8]>> {
    read(&clean(&path.as_ref().to_string_lossy()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_program_holds_every_shader_file_of_the_engine() {
        let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let mut count = 0;
        for entry in std::fs::read_dir(&crates).unwrap() {
            let entry = entry.unwrap();
            let owner = entry.file_name().to_string_lossy().replace("rendom-", "");
            let mut open = vec![entry.path().join("slang")];
            while let Some(folder) = open.pop() {
                for file in std::fs::read_dir(&folder).into_iter().flatten() {
                    let file = file.unwrap().path();
                    if file.is_dir() {
                        open.push(file);
                        continue;
                    }
                    let inside = file.strip_prefix(entry.path().join("slang")).unwrap();
                    let inside = inside.to_string_lossy().replace('\\', "/");
                    let name = match inside.starts_with("rendom/") {
                        true => inside,
                        false => format!("{owner}/{inside}"),
                    };
                    let held = FILES.iter().find(|(n, _)| *n == name);
                    let (_, text) = held.unwrap_or_else(|| {
                        panic!("{name} is not in the program: add its crate to build.rs")
                    });
                    assert_eq!(text.as_bytes(), std::fs::read(&file).unwrap(), "{name}");
                    assert_eq!(
                        in_tree(&crates.join(".."), &name)
                            .unwrap()
                            .canonicalize()
                            .unwrap(),
                        file.canonicalize().unwrap()
                    );
                    count += 1;
                }
            }
        }
        assert_eq!(count, FILES.len());
        assert!(FILES.is_sorted());
    }
}
