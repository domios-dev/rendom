//! Resident GPU cache for geometry structures across scene edits.
//!
//! Keeps the constant unit box / empty scene acceleration structures, per-mesh compacted static
//! BLASes (keyed by mesh content digest and moment ticks), and assembled [`Meshes`] GPU buffer
//! bundles alive on the same [`rendom_gpu::Device`] so editing camera, lights, tracks, poses,
//! transforms, or look values does zero mesh uploads and zero static BLAS rebuilds.

use crate::meshes::Meshes;
use bincode::Options;
use rayon::prelude::*;
use rendom_core::{Digest, Tick};
use rendom_gpu::{Accel, Buffer};
use rendom_mesh::{Mesh, MeshletConfig, MeshletHierarchy, MeshletVertex};
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

/// Cached Cluster-LOD meshlet hierarchy and its GPU-resident flat triangle index buffer in VRAM,
/// shared across all instances of one static mesh.
#[derive(Clone)]
pub(crate) struct CachedMeshlets {
    pub hierarchy: Arc<MeshletHierarchy>,
    /// Per-meshlet starting triangle offset into `gpu_triangles`.
    pub meshlet_first_tri: Arc<[u32]>,
    /// Per-meshlet triangle count (`<= 64`).
    pub meshlet_tri_counts: Arc<[u32]>,
    /// Per-meshlet `Mesh::parts` index (empty when `!multi_part`).
    pub meshlet_parts: Arc<[u32]>,
    /// Flat `[u32; 3]` original corner indices for all meshlets across all LOD levels (`Memory::Device`).
    pub gpu_triangles: Buffer,
    /// Total flat triangles in `gpu_triangles`.
    pub total_triangles: u32,
    /// `true` if any meshlet has `part_index != 0`.
    pub multi_part: bool,
}

/// Maximum number of unique static mesh BLAS entries kept resident before oldest-eviction.
const MAX_STATIC_BLAS: usize = 128;
/// Maximum number of unique static meshlet hierarchies kept resident before oldest-eviction.
const MAX_MESHLET_HIERARCHIES: usize = 64;
/// Maximum number of assembled `Meshes` GPU bundles kept resident (e.g. clay + final, or A/B scenes).
const MAX_MESHES_BUNDLES: usize = 4;
// Bump when the clusterizer, its settings, or the on-disk layout change.
const MESHLET_PREPARATION_VERSION: u32 = 1;
const DEFAULT_MESHLET_CACHE_BYTES: u64 = 2_000_000_000;

fn meshlet_codec() -> impl Options + Copy {
    bincode::DefaultOptions::new().with_fixint_encoding()
}

/// Load a checksummed CPU-side preparation under the same disk budget as meshlets.
pub fn load_prepared<T: serde::de::DeserializeOwned>(
    family: &str,
    directory: &Path,
    key: Digest,
) -> Option<T> {
    let limit = preparation_budget(family);
    let path = directory.join(format!("{key}.bin"));
    let size = fs::metadata(&path).ok()?.len();
    if limit == 0 || size > limit {
        return None;
    }
    let bytes = fs::read(path).ok()?;
    let (saved, data) = bytes.split_at_checked(key.0.len())?;
    (preparation_checksum(key, data).0 == saved).then_some(())?;
    meshlet_codec().with_limit(data.len() as u64).deserialize(data).ok()
}

/// Save a CPU-side preparation with the meshlet lock, eviction and atomic-write rules.
pub fn save_prepared<T: serde::Serialize>(
    family: &str,
    directory: &Path,
    key: Digest,
    value: &T,
) {
    let limit = preparation_budget(family);
    if limit == 0 {
        return;
    }
    let path = directory.join(format!("{key}.bin"));
    let mut bytes = vec![0; key.0.len()];
    if meshlet_codec().serialize_into(&mut bytes, value).is_ok() {
        let sum = preparation_checksum(key, &bytes[key.0.len()..]);
        bytes[..key.0.len()].copy_from_slice(&sum.0);
        let _ = store_meshlets(directory, &path, &bytes, limit);
    }
}

fn preparation_checksum(key: Digest, data: &[u8]) -> Digest {
    Digest::of_parts([("key", key.0.as_slice()), ("data", data)])
}

fn preparation_budget(family: &str) -> u64 {
    std::env::var(format!("RENDOM_{family}_CACHE_BYTES"))
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(DEFAULT_MESHLET_CACHE_BYTES)
}

fn build_meshlets(mesh: &Mesh) -> MeshletHierarchy {
    MeshletHierarchy::build(mesh, MeshletConfig::default())
}

/// Key identifying the geometry of the mesh moments loaded for this request.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct MeshFormsKey {
    pub digest: Digest,
    pub ticks: Vec<Tick>,
}

/// Load CPU meshlet data from the shared cache, or build it
/// from the already-verified source mesh. No GPU handles go on disk.
pub(crate) fn prepare_meshlets(
    mesh: &Mesh,
    forms: Option<&MeshFormsKey>,
    directory: Option<&Path>,
) -> MeshletHierarchy {
    let (Some(forms), Some(directory)) = (forms, directory) else {
        return build_meshlets(mesh);
    };
    // A one-frame render can load a single moment of a baked sequence.
    // Its hierarchy depends on which moment was loaded.
    let ticks: Vec<_> = forms.ticks.iter().flat_map(|tick| tick.0.to_le_bytes()).collect();
    let version = MESHLET_PREPARATION_VERSION.to_le_bytes();
    let key = Digest::of_parts([
        ("preparation", version.as_slice()),
        ("meshopt", rendom_mesh::meshlet::MESHOPT_VERSION.as_bytes()),
        ("mesh", forms.digest.0.as_slice()),
        ("ticks", ticks.as_slice()),
    ]);
    if let Some(mut hierarchy) = load_prepared::<MeshletHierarchy>("MESHLET", directory, key)
        && hierarchy.bounds == mesh.bounds
    {
        hierarchy.buffers.vertices = mesh.corners.par_iter().map(MeshletVertex::from).collect();
        return hierarchy;
    }

    let hierarchy = build_meshlets(mesh);
    save_prepared("MESHLET", directory, key, &hierarchy);
    hierarchy
}

#[cfg(test)]
mod tests {
    use super::*;
    use rendom_mesh::Corner;
    use std::time::Duration;

    #[test]
    fn prepared_meshlet_format_matches_its_version() {
        let width = 17u32;
        let corners = (0..width * width)
            .map(|i| Corner {
                place: [(i % width) as f32, (i / width) as f32, 0.0],
                normal: [0.0, 0.0, 1.0],
                ..Corner::default()
            })
            .collect();
        let triangles = (0..width - 1)
            .flat_map(|y| (0..width - 1).flat_map(move |x| {
                let i = y * width + x;
                [[i, i + 1, i + width], [i + 1, i + width + 1, i + width]]
            }))
            .collect();
        let mesh = Mesh {
            corners,
            triangles,
            parts: Vec::new(),
            materials: Vec::new(),
            pictures: Vec::new(),
            bounds: [[0.0; 3], [16.0, 16.0, 0.0]],
            moments: Vec::new(),
            patterns: Vec::new(),
            skeleton: None,
            foliage: None,
            ignored: Vec::new(),
        };
        let mut hierarchy = build_meshlets(&mesh);
        assert!(hierarchy.levels.len() > 1);
        hierarchy.build_seconds = 0.0;
        let bytes = meshlet_codec().serialize(&hierarchy).unwrap();
        let signature = Digest::of(&bytes).to_string();
        assert_eq!(
            (MESHLET_PREPARATION_VERSION, signature.as_str()),
            (1, "ec40db63f0995a8e4f286688b7ac18818eb9c70150e20ea464bdab48105bb17e"),
            "If the meshlet result or file format intentionally changed, bump the preparation version and record its new fingerprint."
        );
    }

    #[test]
    fn disk_budget_removes_oldest_entries_including_legacy_entries() {
        let dir = tempfile::tempdir().unwrap();
        let legacy = dir.path().join("a".repeat(64));
        fs::create_dir(&legacy).unwrap();
        let oldest = legacy.join(format!("{}.bin", "b".repeat(64)));
        let newest = dir.path().join(format!("{}.bin", "c".repeat(64)));
        let incoming = dir.path().join(format!("{}.bin", "d".repeat(64)));
        let other = dir.path().join("other.bin");
        for (i, path) in [&oldest, &newest, &other].into_iter().enumerate() {
            fs::write(path, [0; 8]).unwrap();
            fs::OpenOptions::new().write(true).open(path)
                .unwrap()
                .set_modified(SystemTime::UNIX_EPOCH + Duration::from_secs(i as u64))
                .unwrap();
        }
        store_meshlets(dir.path(), &incoming, &[1; 8], 16).unwrap();
        assert!(!oldest.exists());
        assert!(newest.exists() && other.exists());
        assert_eq!(fs::read(&incoming).unwrap(), [1; 8]);
    }
}

fn cache_digest_name(name: &str) -> bool {
    name.len() == 64 && name.bytes().all(|c| c.is_ascii_hexdigit())
}

fn cache_entries(directory: &Path) -> io::Result<Vec<(SystemTime, PathBuf, u64)>> {
    let mut entries = Vec::new();
    let mut folders = vec![directory.to_path_buf()];
    // Include files written in the earlier engine-versioned layout.
    for entry in fs::read_dir(directory)?.flatten() {
        if entry.file_type().is_ok_and(|kind| kind.is_dir())
            && entry.file_name().to_str().is_some_and(cache_digest_name)
        {
            folders.push(entry.path());
        }
    }
    for folder in folders {
        for entry in fs::read_dir(folder)?.flatten() {
            let path = entry.path();
            if entry.file_type().is_ok_and(|kind| kind.is_file())
                && path.extension().is_some_and(|ext| ext == "bin")
                && path.file_stem().and_then(|stem| stem.to_str()).is_some_and(cache_digest_name)
                && let Ok(meta) = entry.metadata()
            {
                entries.push((meta.modified().unwrap_or(SystemTime::UNIX_EPOCH), path, meta.len()));
            }
        }
    }
    Ok(entries)
}

fn store_meshlets(directory: &Path, path: &Path, bytes: &[u8], limit: u64) -> io::Result<()> {
    fs::create_dir_all(directory)?;
    let lock = fs::OpenOptions::new().create(true).truncate(false)
        .read(true).write(true).open(directory.join("writes.lock"))?;
    lock.lock()?;
    let incoming = bytes.len() as u64;
    let mut entries = cache_entries(directory)?;
    if incoming <= limit {
        entries.retain(|(_, file, _)| file != path);
    }
    let mut size = entries.iter().map(|(_, _, bytes)| *bytes).sum::<u64>();
    let available = if incoming <= limit { limit - incoming } else { limit };
    entries.sort_unstable();
    for (_, file, bytes) in entries {
        if size <= available {
            break;
        }
        match fs::remove_file(file) {
            Ok(()) => size -= bytes,
            Err(error) if error.kind() == io::ErrorKind::NotFound => size -= bytes,
            Err(_) => {}
        }
    }
    if incoming <= limit && size <= available {
        rendom_shader::write_atomic(path, bytes)?;
    }
    Ok(())
}

/// Key identifying an assembled [`Meshes`] GPU buffer + BLAS bundle across all objects and models.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct MeshesLayoutKey {
    /// For each piece group (world pieces followed by model pieces):
    /// `(row_count, Option<(mesh_digest, moment_ticks, colour_variant_key)>)`.
    pub groups: Vec<(usize, Option<(Digest, Vec<Tick>, u64)>)>,
    /// Whether static heavy meshes in this bundle carry cached Cluster-LOD [`MeshletHierarchy`]s.
    pub meshlets: bool,
}

/// Cache reuse statistics recorded by the most recent [`crate::Geometry::new_with_cache`] call.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GeometryCacheStats {
    /// Static compacted BLASes reused from VRAM without rebuilding.
    pub blas_reused: usize,
    /// Static compacted BLASes built and compacted anew on the GPU.
    pub blas_built: usize,
    /// Whether the entire assembled GPU [`Meshes`] buffer + BLAS bundle was reused without upload.
    pub meshes_bundle_hit: bool,
    /// Static Cluster-LOD [`MeshletHierarchy`] instances reused from memory without rebuilding.
    pub meshlets_reused: usize,
    /// Static Cluster-LOD [`MeshletHierarchy`] instances built anew.
    pub meshlets_built: usize,
}

/// Resident GPU cache for `rendom-geometry` on one [`rendom_gpu::Device`].
#[derive(Default)]
pub struct GeometryCache {
    pub(crate) unit_box: Option<Accel>,
    pub(crate) empty: Option<Accel>,
    static_blas: HashMap<MeshFormsKey, Vec<Accel>>,
    static_order: Vec<MeshFormsKey>,
    meshlets: HashMap<MeshFormsKey, Arc<CachedMeshlets>>,
    meshlet_order: Vec<MeshFormsKey>,
    meshes_bundles: Vec<(MeshesLayoutKey, Arc<Meshes>)>,
    pub(crate) last_stats: GeometryCacheStats,
}

impl GeometryCache {
    /// Creates an empty resident geometry cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Statistics from the most recent [`crate::Geometry::new_with_cache`] call.
    pub fn last_stats(&self) -> GeometryCacheStats {
        self.last_stats
    }

    /// Entry counts `(static_blas, meshlets, meshes_bundles)` currently resident in the cache.
    pub fn counts(&self) -> (usize, usize, usize) {
        (
            self.static_blas.len(),
            self.meshlets.len(),
            self.meshes_bundles.len(),
        )
    }

    /// Keeps only cached static BLASes, meshlet hierarchies, and assembled mesh bundles matching
    /// `keep_digests`, releasing GPU memory held for meshes replaced or removed by a live reload.
    pub fn retain_meshes(&mut self, keep_digests: &BTreeSet<Digest>) {
        self.static_blas.retain(|k, _| keep_digests.contains(&k.digest));
        self.static_order.retain(|k| keep_digests.contains(&k.digest));
        self.meshlets.retain(|k, _| keep_digests.contains(&k.digest));
        self.meshlet_order.retain(|k| keep_digests.contains(&k.digest));
        self.meshes_bundles.retain(|(k, _)| {
            let mut seen = BTreeSet::new();
            for (_, mesh) in &k.groups {
                if let Some((digest, _, _)) = mesh {
                    if !keep_digests.contains(digest) {
                        return false;
                    }
                    seen.insert(*digest);
                }
            }
            !seen.is_empty() && seen.len() == keep_digests.len()
        });
    }

    /// Drops any cached static BLASes, meshlet hierarchies, and assembled mesh bundles referencing `digest`.
    pub fn invalidate_mesh(&mut self, digest: Digest) {
        self.static_blas.retain(|k, _| k.digest != digest);
        self.static_order.retain(|k| k.digest != digest);
        self.meshlets.retain(|key, _| key.digest != digest);
        self.meshlet_order.retain(|key| key.digest != digest);
        self.meshes_bundles
            .retain(|(k, _)| !k.groups.iter().any(|(_, m)| m.as_ref().is_some_and(|(d, _, _)| *d == digest)));
    }

    /// Drops all cached GPU resources.
    pub fn clear(&mut self) {
        self.unit_box = None;
        self.empty = None;
        self.static_blas.clear();
        self.static_order.clear();
        self.meshlets.clear();
        self.meshlet_order.clear();
        self.meshes_bundles.clear();
        self.last_stats = GeometryCacheStats::default();
    }

    pub(crate) fn get_meshlets(&self, key: &MeshFormsKey) -> Option<Arc<CachedMeshlets>> {
        self.meshlets.get(key).cloned()
    }

    pub(crate) fn insert_meshlets(&mut self, key: MeshFormsKey, meshlets: Arc<CachedMeshlets>) {
        if self.meshlets.contains_key(&key) {
            self.meshlets.insert(key, meshlets);
            return;
        }
        while self.meshlet_order.len() >= MAX_MESHLET_HIERARCHIES {
            let evicted = self.meshlet_order.remove(0);
            self.meshlets.remove(&evicted);
        }
        self.meshlet_order.push(key.clone());
        self.meshlets.insert(key, meshlets);
    }

    pub(crate) fn get_static_blas(&self, key: &MeshFormsKey) -> Option<&[Accel]> {
        self.static_blas.get(key).map(Vec::as_slice)
    }

    pub(crate) fn insert_static_blas(&mut self, key: MeshFormsKey, shapes: Vec<Accel>) {
        if self.static_blas.contains_key(&key) {
            self.static_blas.insert(key, shapes);
            return;
        }
        while self.static_order.len() >= MAX_STATIC_BLAS {
            let evicted = self.static_order.remove(0);
            self.static_blas.remove(&evicted);
        }
        self.static_order.push(key.clone());
        self.static_blas.insert(key, shapes);
    }

    pub(crate) fn get_meshes_bundle(&mut self, key: &MeshesLayoutKey) -> Option<Arc<Meshes>> {
        let pos = self
            .meshes_bundles
            .iter()
            .position(|(k, _)| k == key)
            .or_else(|| {
                (!key.meshlets).then(|| {
                    self.meshes_bundles
                        .iter()
                        .position(|(k, _)| k.meshlets && k.groups == key.groups)
                })?
            })?;
        let entry = self.meshes_bundles.remove(pos);
        let arc = entry.1.clone();
        self.meshes_bundles.push(entry);
        Some(arc)
    }

    pub(crate) fn insert_meshes_bundle(&mut self, key: MeshesLayoutKey, meshes: Arc<Meshes>) {
        if let Some(pos) = self.meshes_bundles.iter().position(|(k, _)| k == &key) {
            self.meshes_bundles.remove(pos);
        }
        while self.meshes_bundles.len() >= MAX_MESHES_BUNDLES {
            self.meshes_bundles.remove(0);
        }
        self.meshes_bundles.push((key, meshes));
    }
}
