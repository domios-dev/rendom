//! Mesh and copies surface sampler for `on=<mesh>`, `on=<copies>`, `check`, and `rendom probe --xy`.
//!
//! Decodes `.glb`/`.gltf` files through `rendom-mesh` with process-wide caching and a 2D XY grid
//! per mesh so vertical elevation queries at `(x, y)` take microseconds even on dense terrains.

use rendom_core::math::{
    Turn, UPRIGHT, Vec3, add, cross, dot, rotate, rotate_back, scale, sub, turn_after,
};
use rendom_core::{Digest, Name};
use rendom_layout::{SurfaceSampler, SurfaceTarget, object_world_box, world_box_aabb};
use rendom_mesh::{Mesh, mesh_to_world_point, safe_mesh_size, world_to_mesh_point};
use rendom_scene::{Build, Object};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

struct CachedMesh {
    corners: Vec<Vec3>,
    triangles: Vec<[u32; 3]>,
    middle: Vec3,
    safe_size: Vec3,
    bounds: [Vec3; 2],
    grid_nx: usize,
    grid_ny: usize,
    inv_cell: [f64; 2],
    cells: Vec<Vec<u32>>,
}

impl CachedMesh {
    fn from_mesh(mesh: &Mesh) -> Self {
        let [first, count, _] = mesh.forms()[0];
        let start = first as usize;
        let end = (start + count as usize).min(mesh.triangles.len());
        let corners: Vec<Vec3> = mesh.corners.iter().map(|c| c.place).collect();
        let triangles: Vec<[u32; 3]> = mesh.triangles[start..end].to_vec();
        let middle = mesh.middle();
        let safe_size = safe_mesh_size(mesh.size());
        let bounds = mesh.bounds;

        let span_x = f64::from(bounds[1][0] - bounds[0][0]).max(1e-6);
        let span_y = f64::from(bounds[1][1] - bounds[0][1]).max(1e-6);
        let side = ((triangles.len() as f64).sqrt().ceil() as usize).clamp(4, 128);
        let grid_nx = side;
        let grid_ny = side;
        let inv_cell = [grid_nx as f64 / span_x, grid_ny as f64 / span_y];
        let mut cells = vec![Vec::new(); grid_nx * grid_ny];
        let min_x = f64::from(bounds[0][0]);
        let min_y = f64::from(bounds[0][1]);

        for (ti, &[i0, i1, i2]) in triangles.iter().enumerate() {
            let Some(&p0) = corners.get(i0 as usize) else {
                continue;
            };
            let Some(&p1) = corners.get(i1 as usize) else {
                continue;
            };
            let Some(&p2) = corners.get(i2 as usize) else {
                continue;
            };
            let tmin_x = f64::from(p0[0].min(p1[0]).min(p2[0]));
            let tmax_x = f64::from(p0[0].max(p1[0]).max(p2[0]));
            let tmin_y = f64::from(p0[1].min(p1[1]).min(p2[1]));
            let tmax_y = f64::from(p0[1].max(p1[1]).max(p2[1]));
            let x0 = (((tmin_x - min_x) * inv_cell[0]).floor() as isize).clamp(0, grid_nx as isize - 1) as usize;
            let x1 = (((tmax_x - min_x) * inv_cell[0]).floor() as isize).clamp(0, grid_nx as isize - 1) as usize;
            let y0 = (((tmin_y - min_y) * inv_cell[1]).floor() as isize).clamp(0, grid_ny as isize - 1) as usize;
            let y1 = (((tmax_y - min_y) * inv_cell[1]).floor() as isize).clamp(0, grid_ny as isize - 1) as usize;
            for gy in y0..=y1 {
                let row = gy * grid_nx;
                for gx in x0..=x1 {
                    cells[row + gx].push(ti as u32);
                }
            }
        }

        Self {
            corners,
            triangles,
            middle,
            safe_size,
            bounds,
            grid_nx,
            grid_ny,
            inv_cell,
            cells,
        }
    }

    /// Highest world-Z intersection of a vertical line at `(x, y)` with this mesh placed at
    /// `(centre, size, turn)`.
    fn height_at(&self, centre: [f64; 3], size: [f64; 3], turn: Turn, x: f64, y: f64) -> Option<f64> {
        if self.triangles.is_empty() || size.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            return None;
        }
        let up = rotate(turn, [0.0, 0.0, 1.0]);
        if up[2] > 1.0 - 1e-6 {
            // Fast path: upright or yaw-only turn keeps vertical rays strictly along local Z.
            let dx = (x - centre[0]) as f32;
            let dy = (y - centre[1]) as f32;
            let rel = rotate_back(turn, [dx, dy, 0.0]);
            let lx = f64::from(self.middle[0]) + f64::from(rel[0]) * (f64::from(self.safe_size[0]) / size[0]);
            let ly = f64::from(self.middle[1]) + f64::from(rel[1]) * (f64::from(self.safe_size[1]) / size[1]);
            let min_x = f64::from(self.bounds[0][0]);
            let max_x = f64::from(self.bounds[1][0]);
            let min_y = f64::from(self.bounds[0][1]);
            let max_y = f64::from(self.bounds[1][1]);
            let eps_xy = 1e-5 * (max_x - min_x).max(max_y - min_y).max(1.0);
            if lx < min_x - eps_xy || lx > max_x + eps_xy || ly < min_y - eps_xy || ly > max_y + eps_xy {
                return None;
            }
            let gx = (((lx - min_x) * self.inv_cell[0]).floor() as isize)
                .clamp(0, self.grid_nx as isize - 1) as usize;
            let gy = (((ly - min_y) * self.inv_cell[1]).floor() as isize)
                .clamp(0, self.grid_ny as isize - 1) as usize;
            let mut best_lz: Option<f64> = None;
            for &ti in &self.cells[gy * self.grid_nx + gx] {
                let [i0, i1, i2] = self.triangles[ti as usize];
                let a = self.corners[i0 as usize];
                let b = self.corners[i1 as usize];
                let c = self.corners[i2 as usize];
                if let Some(lz) = triangle_z_at_xy(a, b, c, lx, ly) {
                    best_lz = Some(best_lz.map_or(lz, |prev| prev.max(lz)));
                }
            }
            return best_lz.map(|lz| {
                centre[2] + (lz - f64::from(self.middle[2])) * (size[2] / f64::from(self.safe_size[2]))
            });
        }

        // General tilted mesh path: transform a vertical downward ray into mesh-local space.
        let actor_mid = [centre[0] as f32, centre[1] as f32, centre[2] as f32];
        let actor_size = [size[0] as f32, size[1] as f32, size[2] as f32];
        let reach = size[0].hypot(size[1]).hypot(size[2]) + 1.0;
        let w_orig = [x as f32, y as f32, (centre[2] + reach) as f32];
        let w_next = [x as f32, y as f32, (centre[2] + reach - 1.0) as f32];
        let l_orig = world_to_mesh_point(w_orig, actor_mid, turn, actor_size, self.middle, self.safe_size);
        let l_next = world_to_mesh_point(w_next, actor_mid, turn, actor_size, self.middle, self.safe_size);
        let l_dir = sub(l_next, l_orig);

        let mut best_wz: Option<f64> = None;
        for &[i0, i1, i2] in &self.triangles {
            let a = self.corners[i0 as usize];
            let b = self.corners[i1 as usize];
            let c = self.corners[i2 as usize];
            if let Some(t) = ray_triangle_hit(l_orig, l_dir, a, b, c) {
                let hit_local = add(l_orig, scale(l_dir, t));
                let hit_world =
                    mesh_to_world_point(hit_local, actor_mid, turn, actor_size, self.middle, self.safe_size);
                let wz = f64::from(hit_world[2]);
                best_wz = Some(best_wz.map_or(wz, |prev| prev.max(wz)));
            }
        }
        best_wz
    }
}

/// 2D barycentric Z interpolation inside triangle `(a, b, c)` at `(x, y)` in f64.
fn triangle_z_at_xy(a: Vec3, b: Vec3, c: Vec3, x: f64, y: f64) -> Option<f64> {
    let (ax, ay, az) = (f64::from(a[0]), f64::from(a[1]), f64::from(a[2]));
    let (bx, by, bz) = (f64::from(b[0]), f64::from(b[1]), f64::from(b[2]));
    let (cx, cy, cz) = (f64::from(c[0]), f64::from(c[1]), f64::from(c[2]));
    let denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
    if denom.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / denom;
    let w0 = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) * inv;
    let w1 = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) * inv;
    let w2 = 1.0 - w0 - w1;
    const EPS: f64 = -1e-6;
    if w0 >= EPS && w1 >= EPS && w2 >= EPS {
        Some(w0 * az + w1 * bz + w2 * cz)
    } else {
        None
    }
}

/// Möller–Trumbore ray-triangle intersection (two-sided, arbitrary `t`).
fn ray_triangle_hit(orig: Vec3, dir: Vec3, v0: Vec3, v1: Vec3, v2: Vec3) -> Option<f32> {
    let e1 = sub(v1, v0);
    let e2 = sub(v2, v0);
    let p = cross(dir, e2);
    let det = dot(e1, p);
    if det.abs() < 1e-10 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = sub(orig, v0);
    let u = dot(tvec, p) * inv_det;
    if !(-1e-5..=1.0 + 1e-5).contains(&u) {
        return None;
    }
    let q = cross(tvec, e1);
    let v = dot(dir, q) * inv_det;
    if v < -1e-5 || u + v > 1.0 + 1e-5 {
        return None;
    }
    Some(dot(e2, q) * inv_det)
}

/// Highest world-Z of an oriented box at `(x, y)` (for non-mesh parts inside `Build::Copies`).
fn box_height_at(centre: [f64; 3], size: [f64; 3], turn: Turn, x: f64, y: f64) -> Option<f64> {
    if size.iter().any(|&v| !v.is_finite() || v <= 0.0) {
        return None;
    }
    let hx = 0.5 * size[0];
    let hy = 0.5 * size[1];
    let hz = 0.5 * size[2];
    let up = rotate(turn, [0.0, 0.0, 1.0]);
    if up[2] > 1.0 - 1e-6 {
        let rel = rotate_back(turn, [(x - centre[0]) as f32, (y - centre[1]) as f32, 0.0]);
        if f64::from(rel[0]).abs() <= hx + 1e-6 && f64::from(rel[1]).abs() <= hy + 1e-6 {
            return Some(centre[2] + hz);
        }
        return None;
    }
    // General tilted box: slab test on local ray.
    let reach = size[0].hypot(size[1]).hypot(size[2]) + 1.0;
    let o_world = [
        (x - centre[0]) as f32,
        (y - centre[1]) as f32,
        reach as f32,
    ];
    let l_orig = rotate_back(turn, o_world);
    let l_dir = rotate_back(turn, [0.0, 0.0, -1.0]);
    let half = [hx as f32, hy as f32, hz as f32];
    let mut tmin = f32::NEG_INFINITY;
    let mut tmax = f32::INFINITY;
    for a in 0..3 {
        if l_dir[a].abs() < 1e-8 {
            if l_orig[a].abs() > half[a] + 1e-5 {
                return None;
            }
        } else {
            let inv = 1.0 / l_dir[a];
            let mut t0 = (-half[a] - l_orig[a]) * inv;
            let mut t1 = (half[a] - l_orig[a]) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmin > tmax + 1e-5 {
                return None;
            }
        }
    }
    let hit_local = add(l_orig, scale(l_dir, tmin));
    let hit_world = rotate(turn, hit_local);
    Some(centre[2] + f64::from(hit_world[2]))
}

#[derive(Clone, Hash, PartialEq, Eq)]
struct CacheKey {
    path: PathBuf,
    digest: Option<Digest>,
    len: u64,
    mtime_nanos: u128,
}

/// Maximum number of decoded surface meshes kept in the process-wide layout sampler cache.
const MAX_SURFACE_MESHES: usize = 16;

fn mesh_cache() -> &'static Mutex<HashMap<CacheKey, (u64, Arc<CachedMesh>)>> {
    static CACHE: OnceLock<Mutex<HashMap<CacheKey, (u64, Arc<CachedMesh>)>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn load_cached_mesh(path: &Path, digest: Option<Digest>) -> Option<Arc<CachedMesh>> {
    static TOUCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let meta = std::fs::metadata(path).ok()?;
    let mtime_nanos = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    let key = CacheKey {
        path: path.to_path_buf(),
        digest,
        len: meta.len(),
        mtime_nanos,
    };
    if let Ok(mut guard) = mesh_cache().lock()
        && let Some((stamp, found)) = guard.get_mut(&key)
    {
        *stamp = TOUCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return Some(found.clone());
    }
    let mesh = Mesh::read(path).ok()?;
    let cached = Arc::new(CachedMesh::from_mesh(&mesh));
    if let Ok(mut guard) = mesh_cache().lock() {
        // Evict stale versions of the same file path first.
        guard.retain(|k, _| k == &key || k.path != key.path);
        while guard.len() >= MAX_SURFACE_MESHES {
            let Some(oldest) = guard
                .iter()
                .min_by_key(|(_, (stamp, _))| *stamp)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            guard.remove(&oldest);
        }
        let stamp = TOUCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        guard.insert(key, (stamp, cached.clone()));
    }
    Some(cached)
}

/// Samples mesh and copies surfaces for a scene in `folder`.
#[derive(Clone)]
pub struct MeshSurfaceSampler {
    folder: PathBuf,
    models: BTreeMap<Name, Vec<Object>>,
}

impl MeshSurfaceSampler {
    pub fn new(folder: impl AsRef<Path>, models: BTreeMap<Name, Vec<Object>>) -> Self {
        Self {
            folder: folder.as_ref().to_path_buf(),
            models,
        }
    }

    /// Reads `models` from a written/unfolded scene JSON so solving has access to copy models before
    /// `SolvedLayout` exists.
    pub fn from_scene_value(folder: impl AsRef<Path>, scene: &serde_json::Value) -> Self {
        let models = scene
            .get("models")
            .and_then(|v| serde_json::from_value::<BTreeMap<Name, Vec<Object>>>(v.clone()).ok())
            .unwrap_or_default();
        Self::new(folder, models)
    }

    fn mesh_height(
        &self,
        file: &str,
        digest: Option<Digest>,
        centre: [f64; 3],
        size: [f64; 3],
        turn: Turn,
        x: f64,
        y: f64,
    ) -> Option<f64> {
        let path = self.folder.join(file);
        let mesh = load_cached_mesh(&path, digest)?;
        mesh.height_at(centre, size, turn, x, y)
    }

    fn copies_height(
        &self,
        of: &[Name],
        table: &rendom_core::Table,
        centre: [f64; 3],
        turn: Turn,
        x: f64,
        y: f64,
    ) -> Option<f64> {
        let rows = table.rows();
        if rows == 0 || of.is_empty() {
            return None;
        }
        let places = table.vec3s("rest_place")?;
        let turns = table.turns("rest_turn");
        let scales = table.f32s("scale");
        let variants = table.u32s("variant");
        let mut best: Option<f64> = None;

        for r in 0..rows {
            let var_idx = variants.map_or(0, |v| v[r] as usize);
            let Some(model_name) = of.get(var_idx) else {
                continue;
            };
            let Some(parts) = self.models.get(model_name) else {
                continue;
            };
            let copy_scale = f64::from(scales.map_or(1.0, |s| s[r]));
            if !copy_scale.is_finite() || copy_scale <= 0.0 {
                continue;
            }
            let local_place = places[r];
            let rotated_place = rotate(turn, local_place);
            let copy_origin = [
                centre[0] + f64::from(rotated_place[0]),
                centre[1] + f64::from(rotated_place[1]),
                centre[2] + f64::from(rotated_place[2]),
            ];
            let row_turn = turns.map_or(UPRIGHT, |t| t[r]);
            let copy_turn = turn_after(turn, row_turn);

            for part in parts {
                let scaled_at = [
                    (f64::from(part.at[0]) * copy_scale) as f32,
                    (f64::from(part.at[1]) * copy_scale) as f32,
                    (f64::from(part.at[2]) * copy_scale) as f32,
                ];
                let world_off = rotate(copy_turn, scaled_at);
                let part_centre = [
                    copy_origin[0] + f64::from(world_off[0]),
                    copy_origin[1] + f64::from(world_off[1]),
                    copy_origin[2] + f64::from(world_off[2]),
                ];
                let part_size = part.body().map(|v| f64::from(v) * copy_scale);
                let part_turn = turn_after(copy_turn, part.turn());
                // Fast bounding-sphere XY rejection per copy part.
                let radius = 0.5 * part_size[0].hypot(part_size[1]).hypot(part_size[2]) + 1e-4;
                if (x - part_centre[0]).abs() > radius || (y - part_centre[1]).abs() > radius {
                    continue;
                }
                let hit = match &part.build {
                    Build::Mesh { file, digest, .. } => {
                        self.mesh_height(file, Some(*digest), part_centre, part_size, part_turn, x, y)
                    }
                    _ => box_height_at(part_centre, part_size, part_turn, x, y),
                };
                if let Some(z) = hit {
                    best = Some(best.map_or(z, |prev| prev.max(z)));
                }
            }
        }
        best
    }

    /// Queries the surface height of `object` at `(x, y)` (returns `(height_m, box_top_m, is_surface)`).
    pub fn query_object(&self, object: &Object, x: f64, y: f64) -> (Option<f64>, f64, bool) {
        let wb = object_world_box(object);
        let (lo, hi) = world_box_aabb(&wb);
        let box_top = hi[2];
        let target = SurfaceTarget::from_object(object);
        if self.is_surface(&target) {
            (self.height_at(&target, x, y), box_top, true)
        } else {
            let hit = box_height_at(
                object.at.map(f64::from),
                object.body().map(f64::from),
                object.turn(),
                x,
                y,
            )
            .or_else(|| {
                ((lo[0] - 1e-6..=hi[0] + 1e-6).contains(&x)
                    && (lo[1] - 1e-6..=hi[1] + 1e-6).contains(&y))
                .then_some(box_top)
            });
            (hit, box_top, false)
        }
    }
}

impl SurfaceSampler for MeshSurfaceSampler {
    fn is_surface(&self, target: &SurfaceTarget<'_>) -> bool {
        match target.build {
            Build::Mesh { file, .. } => self.folder.join(file).is_file(),
            Build::Copies { of, table, hang: None, .. } => {
                table.rows() > 0 && of.iter().any(|name| self.models.contains_key(name))
            }
            _ => false,
        }
    }

    fn height_at(&self, target: &SurfaceTarget<'_>, x: f64, y: f64) -> Option<f64> {
        match target.build {
            Build::Mesh { file, digest, .. } => {
                self.mesh_height(file, Some(*digest), target.centre, target.size, target.turn, x, y)
            }
            Build::Copies { of, table, hang: None, .. } => {
                self.copies_height(of, table, target.centre, target.turn, x, y)
            }
            _ => None,
        }
    }
}
