//! Resident cache of GPU meshes/BLASes, compiled shaders, mesh skins, decoded pictures, and the
//! graph runner across scene edits on a single [`rendom_gpu::Device`].

use crate::pictures::Dots;
use rendom_core::Digest;
use rendom_geometry::GeometryCache;
use rendom_gpu::{Buffer, Kernel};
use rendom_graph::Runner;
use rendom_mesh::Mesh;
use rendom_shader::{Diagnostic, ShaderSource};
use serde::Serialize;
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

/// File size and modification time used to detect changed assets on disk without re-hashing.
pub(crate) type FileStamp = (SystemTime, u64);

/// Maximum number of cached decoded pictures kept in memory.
const MAX_PICTURES: usize = 64;
/// Maximum number of cached `MeshSkins` GPU buffer sets kept resident.
const MAX_SKINS: usize = 4;
/// Maximum number of cached CPU meshes kept resident.
const MAX_MESHES: usize = 128;

/// Returns `(mtime, len)` for `path`, or `None` if it cannot be stat'd.
pub(crate) fn file_stamp(path: &Path) -> Option<FileStamp> {
    let meta = std::fs::metadata(path).ok()?;
    Some((meta.modified().ok()?, meta.len()))
}

/// Normalizes a filesystem path into a canonical cache key (case-insensitive on Windows).
pub(crate) fn canonical_key(path: &Path) -> PathBuf {
    let abs = std::fs::canonicalize(path)
        .or_else(|_| std::path::absolute(path))
        .unwrap_or_else(|_| path.to_path_buf());
    #[cfg(windows)]
    {
        PathBuf::from(abs.to_string_lossy().replace('\\', "/").to_ascii_lowercase())
    }
    #[cfg(not(windows))]
    {
        abs
    }
}

/// Cached CPU-parsed mesh for one `.glb` file on disk.
pub(crate) struct CachedMesh {
    pub stamp: FileStamp,
    pub digest: Digest,
    pub mesh: Arc<Mesh>,
    /// Optional copy with `colour_corners` applied for clay/raw modes (never mutates `mesh`).
    pub clay_mesh: Option<Arc<Mesh>>,
}

/// Cached compiled shader kernel and its dependency file digests.
pub(crate) struct CachedShader {
    pub kernel: Kernel,
    pub name: String,
    /// `(short_name, external_disk_path_if_any, digest)`.
    pub files: Vec<(String, Option<PathBuf>, Digest)>,
    pub warnings: Vec<Diagnostic>,
}

/// Thread-safe cache of compiled shader kernels across redraws.
#[derive(Default)]
pub(crate) struct ShaderCache {
    pub entries: HashMap<ShaderSource, CachedShader>,
}

/// Thread-safe cache of decoded pictures (`Dots`) and file digests across redraws.
#[derive(Default)]
pub(crate) struct PictureCache {
    entries: Mutex<PictureCacheInner>,
    hits: AtomicUsize,
    misses: AtomicUsize,
}

#[derive(Default)]
struct PictureCacheInner {
    map: HashMap<PathBuf, (FileStamp, Digest, Arc<Dots>)>,
    order: Vec<PathBuf>,
}

impl PictureCache {
    pub(crate) fn reset_counts(&self) {
        self.hits.store(0, Ordering::Relaxed);
        self.misses.store(0, Ordering::Relaxed);
    }

    pub(crate) fn counts(&self) -> (usize, usize) {
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
        )
    }

    pub(crate) fn get_digest(&self, path: &Path) -> Option<Digest> {
        let stamp = file_stamp(path)?;
        let key = canonical_key(path);
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let (saved, digest, _) = guard.map.get(&key)?;
        (*saved == stamp).then_some(*digest)
    }

    pub(crate) fn get_dots(&self, path: &Path) -> Option<(Digest, Arc<Dots>)> {
        let stamp = file_stamp(path)?;
        let key = canonical_key(path);
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let (saved, digest, dots) = guard.map.get(&key)?;
        if *saved == stamp {
            self.hits.fetch_add(1, Ordering::Relaxed);
            Some((*digest, dots.clone()))
        } else {
            None
        }
    }

    pub(crate) fn insert(&self, path: &Path, stamp: FileStamp, digest: Digest, dots: Arc<Dots>) {
        self.misses.fetch_add(1, Ordering::Relaxed);
        let key = canonical_key(path);
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if guard.map.contains_key(&key) {
            guard.map.insert(key, (stamp, digest, dots));
            return;
        }
        while guard.order.len() >= MAX_PICTURES {
            let evicted = guard.order.remove(0);
            guard.map.remove(&evicted);
        }
        guard.order.push(key.clone());
        guard.map.insert(key, (stamp, digest, dots));
    }

    pub(crate) fn clear(&self) {
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.map.clear();
        guard.order.clear();
        self.reset_counts();
    }
}

/// Cache hit/miss statistics for one [`crate::Renderer`] open + frame draw.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct CacheStats {
    /// Shader kernels reused from the in-memory cache without invoking Slang or Vulkan pipeline creation.
    pub shaders_cached: usize,
    /// Shader kernels compiled or built anew.
    pub shaders_compiled: usize,
    /// `.glb` meshes reused from memory without reading or parsing disk files.
    pub meshes_cached: usize,
    /// `.glb` meshes read and parsed from disk.
    pub meshes_loaded: usize,
    /// Static compacted BLASes reused in VRAM.
    pub blas_cached: usize,
    /// Static compacted BLASes built and compacted anew on the GPU.
    pub blas_built: usize,
    /// Whether the entire GPU mesh buffer + BLAS bundle was reused without upload.
    pub meshes_bundle_hit: bool,
    /// Whether `mesh_skins` GPU buffers (materials/UV/textures) were reused without upload.
    pub skins_cached: bool,
    /// Decoded picture files reused from memory.
    pub pictures_cached: usize,
    /// Picture files read and decoded from disk.
    pub pictures_loaded: usize,
}

/// Entry counts currently held in [`Cache`] for meshes and mesh-derived GPU structures.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct MeshCacheCounts {
    /// CPU-parsed `.glb` meshes retained in memory.
    pub meshes: usize,
    /// Static compacted BLAS sets retained in VRAM.
    pub static_blas: usize,
    /// Cluster-LOD meshlet hierarchies + GPU triangle buffers retained in VRAM.
    pub meshlets: usize,
    /// Assembled GPU `Meshes` buffer bundles retained in VRAM.
    pub meshes_bundles: usize,
    /// Assembled GPU `mesh_skins` buffer sets retained in VRAM.
    pub mesh_skins: usize,
}

/// Resident asset and GPU resource cache shared across scene edits on one [`rendom_gpu::Device`].
///
/// Pass to [`crate::Renderer::new_with_cache`] and call [`crate::Renderer::recycle`] when done
/// with a renderer so temporary graph buffers and readback staging memory also stay warm.
#[derive(Default)]
pub struct Cache {
    pub(crate) cloth: crate::simple::cloth::Histories,
    pub(crate) geometry: GeometryCache,
    pub(crate) meshes: HashMap<PathBuf, CachedMesh>,
    pub(crate) mesh_order: Vec<PathBuf>,
    pub(crate) mesh_skins: Vec<((Vec<Digest>, bool), Vec<(&'static str, Buffer)>)>,
    pub(crate) shaders: Arc<Mutex<ShaderCache>>,
    pub(crate) pictures: Arc<PictureCache>,
    pub(crate) runner: Option<Runner>,
}

impl Cache {
    /// Creates an empty resident cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Current resident entry counts for meshes and mesh-derived GPU structures.
    pub fn mesh_cache_counts(&self) -> MeshCacheCounts {
        let (static_blas, meshlets, meshes_bundles) = self.geometry.counts();
        MeshCacheCounts {
            meshes: self.meshes.len(),
            static_blas,
            meshlets,
            meshes_bundles,
            mesh_skins: self.mesh_skins.len(),
        }
    }

    /// Retains only cached CPU meshes in `cpu_digests` and GPU geometry/skins matching
    /// `gpu_digests`, releasing replaced or removed meshes after a live reload.
    pub fn retain_meshes(&mut self, cpu_digests: &BTreeSet<Digest>, gpu_digests: &BTreeSet<Digest>) {
        self.meshes.retain(|_, entry| cpu_digests.contains(&entry.digest));
        self.mesh_order.retain(|key| self.meshes.contains_key(key));
        self.geometry.retain_meshes(gpu_digests);
        self.mesh_skins.retain(|((digests, _), _)| {
            let mut seen = BTreeSet::new();
            for digest in digests {
                if !gpu_digests.contains(digest) {
                    return false;
                }
                seen.insert(*digest);
            }
            !seen.is_empty() && seen.len() == gpu_digests.len()
        });
    }

    /// Drops all cached GPU and CPU assets (e.g. after `gpu.device_lost`).
    pub fn clear(&mut self) {
        self.geometry.clear();
        self.cloth = Default::default();
        self.meshes.clear();
        self.mesh_order.clear();
        self.mesh_skins.clear();
        self.shaders.lock().unwrap_or_else(|e| e.into_inner()).entries.clear();
        self.pictures.clear();
        self.runner = None;
    }

    pub(crate) fn insert_mesh(&mut self, key: PathBuf, entry: CachedMesh) {
        if let Some(old) = self.meshes.insert(key.clone(), entry) {
            if !self.meshes.values().any(|m| m.digest == old.digest) {
                self.geometry.invalidate_mesh(old.digest);
                self.mesh_skins.retain(|((digests, _), _)| !digests.contains(&old.digest));
            }
            return;
        }
        while self.mesh_order.len() >= MAX_MESHES {
            let evicted_key = self.mesh_order.remove(0);
            if let Some(old) = self.meshes.remove(&evicted_key)
                && !self.meshes.values().any(|m| m.digest == old.digest)
            {
                self.geometry.invalidate_mesh(old.digest);
                self.mesh_skins.retain(|((digests, _), _)| !digests.contains(&old.digest));
            }
        }
        self.mesh_order.push(key);
    }

    pub(crate) fn get_skins(&mut self, key: &(Vec<Digest>, bool)) -> Option<Vec<(&'static str, Buffer)>> {
        let pos = self.mesh_skins.iter().position(|(k, _)| k == key)?;
        let entry = self.mesh_skins.remove(pos);
        let buffers = entry.1.clone();
        self.mesh_skins.push(entry);
        Some(buffers)
    }

    pub(crate) fn insert_skins(&mut self, key: (Vec<Digest>, bool), buffers: Vec<(&'static str, Buffer)>) {
        if let Some(pos) = self.mesh_skins.iter().position(|(k, _)| k == &key) {
            self.mesh_skins.remove(pos);
        }
        while self.mesh_skins.len() >= MAX_SKINS {
            self.mesh_skins.remove(0);
        }
        self.mesh_skins.push((key, buffers));
    }
}
