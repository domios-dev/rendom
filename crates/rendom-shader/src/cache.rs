//! Compiled shaders on disk. One small record per request lists the last few versions of the source: for each the
//! files it was made of, with their hashes, and the name of the target binary. Files that were looked for and not found are
//! listed too: when one appears, it would be found first, so the record no longer holds.
use crate::{Diagnostic, Layout, Target};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};

/// Films share these records, so there is room for some.
const VERSIONS: usize = 64;

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Version {
    pub files: Vec<(String, Option<String>)>,
    #[serde(alias = "spirv")]
    pub binary: String,
    pub layout: Layout,
    pub warnings: Vec<Diagnostic>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reflection: Option<String>,
}

impl Version {
    /// The same with other names for its files.
    pub fn map_paths(mut self, to: impl Fn(&str) -> String) -> Self {
        for (path, _) in &mut self.files {
            *path = to(path);
        }
        for place in self.warnings.iter_mut().filter_map(|w| w.place.as_mut()) {
            place.file = to(&place.file);
        }
        self
    }
}

/// SHA-256 of several parts, in hexadecimal digits. The length of each part counts.
pub fn hash<'a>(parts: impl IntoIterator<Item = &'a [u8]>) -> String {
    let mut h = Sha256::new();
    for p in parts {
        h.update((p.len() as u64).to_le_bytes());
        h.update(p);
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// Writes beside the target and renames: another process sees the old file or the new one, never half of one.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    static N: AtomicU32 = AtomicU32::new(0);
    std::fs::create_dir_all(path.parent().unwrap_or(Path::new(".")))?;
    let temp = path.with_extension(format!(
        "tmp-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&temp, bytes)?;
    std::fs::rename(&temp, path).inspect_err(|_| {
        std::fs::remove_file(&temp).ok();
    })
}

/// The right to compile this request, until it is dropped. It ends with the process, however that ends. `None`: the folder
/// cannot be written, and then nobody has to wait.
pub(crate) fn turn(dir: &Path, request: &str) -> Option<std::fs::File> {
    let dir = dir.join("turns");
    std::fs::create_dir_all(&dir).ok()?;
    // so many files at most; two requests that share one only wait for each other
    let file = std::fs::File::create(dir.join(request.get(..3)?)).ok()?;
    file.lock().ok()?;
    Some(file)
}

fn versions(dir: &Path, request: &str) -> Vec<Version> {
    std::fs::read(dir.join(format!("{request}.json")))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}

pub(crate) fn find(
    dir: &Path,
    target: Target,
    request: &str,
    mut hash_of: impl FnMut(&str) -> Option<String>,
) -> Option<(Version, Vec<u8>)> {
    let v = versions(dir, request)
        .into_iter()
        .find(|v| v.files.iter().all(|(path, h)| hash_of(path) == *h))?;
    let bytes = std::fs::read(dir.join(format!("{}.{}", v.binary, target.binary_extension()))).ok()?;
    // a damaged file is as good as none
    (hash([&bytes[..]]) == v.binary).then_some((v, bytes))
}

pub(crate) fn store(
    dir: &Path,
    target: Target,
    request: &str,
    version: &Version,
    binary: &[u8],
) -> std::io::Result<()> {
    write_atomic(&dir.join(format!("{}.{}", version.binary, target.binary_extension())), binary)?;
    let mut all = versions(dir, request);
    all.retain(|v| v.files != version.files);
    all.insert(0, version.clone());
    all.truncate(VERSIONS);
    write_atomic(
        &dir.join(format!("{request}.json")),
        &serde_json::to_vec(&all).map_err(std::io::Error::other)?,
    )
}
