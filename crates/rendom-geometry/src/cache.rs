//! Resident GPU cache for geometry structures across scene edits.
//!
//! Keeps the constant unit box / empty scene acceleration structures, per-mesh compacted static
//! BLASes (keyed by mesh content digest and moment ticks), and assembled [`Meshes`] GPU buffer
//! bundles alive on the same [`rendom_gpu::Device`] so editing camera, lights, tracks, poses,
//! transforms, or look values does zero mesh uploads and zero static BLAS rebuilds.

use crate::meshes::Meshes;
use rendom_core::{Digest, Tick};
use rendom_gpu::{Accel, Buffer};
use rendom_mesh::MeshletHierarchy;
use std::collections::HashMap;
use std::sync::Arc;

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

/// Key identifying one static mesh's compacted bottom-level acceleration structures.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct StaticBlasKey {
    pub digest: Digest,
    pub ticks: Vec<Tick>,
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
    static_blas: HashMap<StaticBlasKey, Vec<Accel>>,
    static_order: Vec<StaticBlasKey>,
    meshlets: HashMap<Digest, Arc<CachedMeshlets>>,
    meshlet_order: Vec<Digest>,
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

    /// Drops any cached static BLASes, meshlet hierarchies, and assembled mesh bundles referencing `digest`.
    pub fn invalidate_mesh(&mut self, digest: Digest) {
        self.static_blas.retain(|k, _| k.digest != digest);
        self.static_order.retain(|k| k.digest != digest);
        self.meshlets.remove(&digest);
        self.meshlet_order.retain(|d| *d != digest);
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

    pub(crate) fn get_meshlets(&self, digest: &Digest) -> Option<Arc<CachedMeshlets>> {
        self.meshlets.get(digest).cloned()
    }

    pub(crate) fn insert_meshlets(&mut self, digest: Digest, meshlets: Arc<CachedMeshlets>) {
        if self.meshlets.contains_key(&digest) {
            self.meshlets.insert(digest, meshlets);
            return;
        }
        while self.meshlet_order.len() >= MAX_MESHLET_HIERARCHIES {
            let evicted = self.meshlet_order.remove(0);
            self.meshlets.remove(&evicted);
        }
        self.meshlet_order.push(digest);
        self.meshlets.insert(digest, meshlets);
    }

    pub(crate) fn get_static_blas(&self, key: &StaticBlasKey) -> Option<&[Accel]> {
        self.static_blas.get(key).map(Vec::as_slice)
    }

    pub(crate) fn insert_static_blas(&mut self, key: StaticBlasKey, shapes: Vec<Accel>) {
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
        let pos = self.meshes_bundles.iter().position(|(k, _)| k == key)?;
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
