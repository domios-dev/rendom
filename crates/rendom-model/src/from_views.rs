//! Reconstruct closed, star-free static models from calibrated turnaround views:
//!   (a) smoothed visual hull via 2D silhouette signed distance fields + Surface Nets
//!   (b) silhouette-fitted skeleton volume body (`*.body.json` format)

use crate::check::shape;
use crate::even::{EvenOptions, even};
use crate::views_in::{ViewsInManifest, read_rgba_png, signed_distance_2d};
use crate::{refused, save};
use parry3d::math::Vector;
use parry3d::query::{PointQuery, PointQueryWithLocation};
use parry3d::shape::TriMesh;
use rayon::prelude::*;
use rendom_core::Error;
use rendom_core::math::{Vec3, add, cross, dot, normalize, scale, sub};
use rendom_mesh::{Corner, Material, Mesh, Part};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FromViewsMethod {
    Hull,
    Skeleton,
}

#[derive(Clone, Debug)]
pub struct FromViewsOptions {
    pub method: FromViewsMethod,
    pub resolution: usize,
    pub smooth_passes: u32,
    pub target_triangles: usize,
    pub symmetric: bool,
    pub roundness_m: f32,
    pub three_quarter_slack_m: f32,
}

impl Default for FromViewsOptions {
    fn default() -> Self {
        Self {
            method: FromViewsMethod::Hull,
            resolution: 128,
            smooth_passes: 8,
            target_triangles: 12_000,
            symmetric: true,
            roundness_m: 0.012,
            three_quarter_slack_m: 0.012,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct FromViewsReport {
    pub method: FromViewsMethod,
    pub grid: [usize; 3],
    pub voxel_mm: f32,
    pub raw_triangles: usize,
    pub output_triangles: usize,
    pub closed: bool,
    pub view_ious: Vec<(String, f32)>,
    pub mean_iou: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BodySpec {
    pub name: String,
    #[serde(default)]
    pub symmetry: Option<String>,
    #[serde(default)]
    pub cell_m: Option<f32>,
    #[serde(default)]
    pub ground_z: Option<f32>,
    #[serde(default)]
    pub ground_bevel_m: Option<f32>,
    pub joints: Vec<BodyJoint>,
    #[serde(default)]
    pub volumes: Vec<BodyVolume>,
    #[serde(default)]
    pub parts: Vec<serde_json::Value>,
    #[serde(default)]
    pub eyes: Vec<serde_json::Value>,
    #[serde(default)]
    pub whiskers: Vec<serde_json::Value>,
    #[serde(default)]
    pub coat: Option<serde_json::Value>,
    #[serde(default)]
    pub motions: Vec<serde_json::Value>,
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BodyJoint {
    pub name: String,
    pub parent: Option<String>,
    pub at: Vec3,
    pub radius: f32,
    #[serde(default)]
    pub parent_radius: Option<f32>,
    #[serde(default)]
    pub aspect: Option<[f32; 2]>,
    #[serde(default)]
    pub smooth_m: Option<f32>,
    #[serde(default)]
    pub density: Option<f32>,
    #[serde(default = "default_true")]
    pub capsule: bool,
    #[serde(default)]
    pub mirror: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BodyVolume {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub bone: Option<String>,
    #[serde(default)]
    pub from: Option<String>,
    #[serde(default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub at: Option<Vec3>,
    #[serde(default)]
    pub offset: Option<Vec3>,
    #[serde(default)]
    pub to: Option<serde_json::Value>,
    #[serde(default)]
    pub to_offset: Option<Vec3>,
    #[serde(default)]
    pub size: Option<Vec3>,
    #[serde(default)]
    pub radius_a: Option<f32>,
    #[serde(default)]
    pub radius_b: Option<f32>,
    #[serde(default)]
    pub rotate_deg: Option<Vec3>,
    #[serde(default)]
    pub smooth_m: Option<f32>,
    #[serde(default)]
    pub mirror: bool,
    #[serde(default)]
    pub fur_only: bool,
}

struct LoadedView {
    name: String,
    right: Vec3,
    down: Vec3,
    centre: Vec3,
    mpp: f32,
    size: usize,
    mask: Vec<bool>,
    sdf_m: Vec<f32>,
}

impl LoadedView {
    fn project(&self, p: Vec3) -> (f32, f32) {
        let d = sub(p, self.centre);
        let half = self.size as f32 * 0.5;
        let x = dot(d, self.right) / self.mpp + half - 0.5;
        let y = dot(d, self.down) / self.mpp + half - 0.5;
        (x, y)
    }

    fn sample_sdf_m(&self, p: Vec3) -> f32 {
        let (x, y) = self.project(p);
        let s = self.size as f32;
        if x < 0.0 || y < 0.0 || x > s - 1.0 || y > s - 1.0 {
            let cx = x.clamp(0.0, s - 1.0);
            let cy = y.clamp(0.0, s - 1.0);
            let outside = (x - cx).hypot(y - cy) * self.mpp;
            let edge = self.sdf_m[cy as usize * self.size + cx as usize];
            return edge.max(0.0) + outside;
        }
        let x0 = x.floor() as usize;
        let y0 = y.floor() as usize;
        let x1 = (x0 + 1).min(self.size - 1);
        let y1 = (y0 + 1).min(self.size - 1);
        let fx = x - x0 as f32;
        let fy = y - y0 as f32;
        let a = self.sdf_m[y0 * self.size + x0] * (1.0 - fx)
            + self.sdf_m[y0 * self.size + x1] * fx;
        let b = self.sdf_m[y1 * self.size + x0] * (1.0 - fx)
            + self.sdf_m[y1 * self.size + x1] * fx;
        a * (1.0 - fy) + b * fy
    }
}

fn load_views(dir: &Path) -> Result<(ViewsInManifest, Vec<LoadedView>), Error> {
    let manifest_path = dir.join("views-in.json");
    let bytes = std::fs::read(&manifest_path).map_err(|e| {
        refused(
            format!("{}: {e}", manifest_path.display()),
            "run rendom model views-in first",
        )
    })?;
    let manifest: ViewsInManifest = serde_json::from_slice(&bytes).map_err(|e| {
        refused(
            format!("invalid views-in.json: {e}"),
            "regenerate views-in.json with rendom model views-in",
        )
    })?;
    let mut loaded = Vec::with_capacity(manifest.views.len());
    for v in &manifest.views {
        let mask_img = read_rgba_png(&dir.join(&v.mask))?;
        let size = v.size as usize;
        if mask_img.width as usize != size || mask_img.height as usize != size {
            return Err(refused(
                format!("mask {} size mismatch", v.mask),
                "regenerate calibrated views with rendom model views-in",
            ));
        }
        let mask: Vec<bool> = mask_img
            .pixels
            .chunks_exact(4)
            .map(|p| p[0] >= 128 && p[3] >= 128)
            .collect();
        let sdf_px = signed_distance_2d(&mask, size, size);
        let sdf_m: Vec<f32> = sdf_px.into_iter().map(|d| d * v.metres_per_pixel).collect();
        loaded.push(LoadedView {
            name: v.name.clone(),
            right: v.right,
            down: v.down,
            centre: v.centre_m,
            mpp: v.metres_per_pixel,
            size,
            mask,
            sdf_m,
        });
    }
    Ok((manifest, loaded))
}

fn smax(a: f32, b: f32, k: f32) -> f32 {
    if k <= 1e-6 {
        return a.max(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.max(b) + h * h * k * 0.25
}

fn smin(a: f32, b: f32, k: f32) -> f32 {
    -smax(-a, -b, k)
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

struct VoxelGrid {
    dims: [usize; 3],
    origin: Vec3,
    step: f32,
    values: Vec<f32>,
}

impl VoxelGrid {
    fn new(bounds: [Vec3; 2], resolution: usize) -> Self {
        let size = std::array::from_fn::<_, 3, _>(|i| (bounds[1][i] - bounds[0][i]).max(1e-4));
        let max_span = size.into_iter().fold(0.0_f32, f32::max);
        let pad = 0.08 * max_span;
        let step = (max_span + 2.0 * pad) / resolution.max(24) as f32;
        let dims = std::array::from_fn(|i| {
            (((size[i] + 2.0 * pad) / step).ceil() as usize + 6).max(12)
        });
        let origin = std::array::from_fn(|i| {
            let mid = 0.5 * (bounds[0][i] + bounds[1][i]);
            mid - 0.5 * (dims[i] - 1) as f32 * step
        });
        Self {
            dims,
            origin,
            step,
            values: vec![1.0; dims[0] * dims[1] * dims[2]],
        }
    }

    #[inline]
    fn idx(&self, x: usize, y: usize, z: usize) -> usize {
        (z * self.dims[1] + y) * self.dims[0] + x
    }

    #[inline]
    fn pos(&self, x: usize, y: usize, z: usize) -> Vec3 {
        [
            self.origin[0] + x as f32 * self.step,
            self.origin[1] + y as f32 * self.step,
            self.origin[2] + z as f32 * self.step,
        ]
    }

    fn enforce_positive_border(&mut self) {
        let [nx, ny, nz] = self.dims;
        let margin = 2.0 * self.step;
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    if x < 2 || x + 2 >= nx || y < 2 || y + 2 >= ny || z < 2 || z + 2 >= nz {
                        let i = self.idx(x, y, z);
                        self.values[i] = self.values[i].max(margin);
                    }
                }
            }
        }
    }

    /// Resolve 2x2 diagonal sign checkerboards that would cause non-manifold edges
    /// in Surface Nets, guaranteeing a strictly 2-manifold closed output mesh.
    fn resolve_checkerboards(&mut self) {
        let [nx, ny, nz] = self.dims;
        let eps = 0.15 * self.step;
        for _pass in 0..24 {
            let mut fixed = 0usize;
            // Check 2x2 squares in XY, XZ, YZ planes.
            for z in 1..nz - 1 {
                for y in 1..ny - 2 {
                    for x in 1..nx - 2 {
                        let idx = [
                            self.idx(x, y, z),
                            self.idx(x + 1, y, z),
                            self.idx(x, y + 1, z),
                            self.idx(x + 1, y + 1, z),
                        ];
                        let s: [bool; 4] = idx.map(|i| self.values[i] <= 0.0);
                        if (s[0] && s[3] && !s[1] && !s[2]) || (!s[0] && !s[3] && s[1] && s[2]) {
                            let target = if s[0] { idx[1] } else { idx[0] };
                            self.values[target] = -eps;
                            fixed += 1;
                        }
                    }
                }
            }
            for z in 1..nz - 2 {
                for y in 1..ny - 1 {
                    for x in 1..nx - 2 {
                        let idx = [
                            self.idx(x, y, z),
                            self.idx(x + 1, y, z),
                            self.idx(x, y, z + 1),
                            self.idx(x + 1, y, z + 1),
                        ];
                        let s: [bool; 4] = idx.map(|i| self.values[i] <= 0.0);
                        if (s[0] && s[3] && !s[1] && !s[2]) || (!s[0] && !s[3] && s[1] && s[2]) {
                            let target = if s[0] { idx[1] } else { idx[0] };
                            self.values[target] = -eps;
                            fixed += 1;
                        }
                    }
                }
            }
            for z in 1..nz - 2 {
                for y in 1..ny - 2 {
                    for x in 1..nx - 1 {
                        let idx = [
                            self.idx(x, y, z),
                            self.idx(x, y + 1, z),
                            self.idx(x, y, z + 1),
                            self.idx(x, y + 1, z + 1),
                        ];
                        let s: [bool; 4] = idx.map(|i| self.values[i] <= 0.0);
                        if (s[0] && s[3] && !s[1] && !s[2]) || (!s[0] && !s[3] && s[1] && s[2]) {
                            let target = if s[0] { idx[1] } else { idx[0] };
                            self.values[target] = -eps;
                            fixed += 1;
                        }
                    }
                }
            }
            if fixed == 0 {
                break;
            }
        }
        self.enforce_positive_border();
    }

    fn gaussian_smooth(&mut self, passes: u32) {
        let [nx, ny, nz] = self.dims;
        let mut tmp = vec![0.0_f32; self.values.len()];
        for _ in 0..passes {
            // X pass [0.25, 0.5, 0.25]
            for z in 1..nz - 1 {
                for y in 1..ny - 1 {
                    let row = (z * ny + y) * nx;
                    for x in 1..nx - 1 {
                        tmp[row + x] = 0.25 * self.values[row + x - 1]
                            + 0.5 * self.values[row + x]
                            + 0.25 * self.values[row + x + 1];
                    }
                }
            }
            // Y pass
            for z in 1..nz - 1 {
                for y in 1..ny - 1 {
                    for x in 1..nx - 1 {
                        let i = self.idx(x, y, z);
                        self.values[i] = 0.25 * tmp[i - nx] + 0.5 * tmp[i] + 0.25 * tmp[i + nx];
                    }
                }
            }
            // Z pass
            let plane = nx * ny;
            for z in 1..nz - 1 {
                for y in 1..ny - 1 {
                    for x in 1..nx - 1 {
                        let i = self.idx(x, y, z);
                        tmp[i] = 0.25 * self.values[i - plane]
                            + 0.5 * self.values[i]
                            + 0.25 * self.values[i + plane];
                    }
                }
            }
            for z in 1..nz - 1 {
                for y in 1..ny - 1 {
                    for x in 1..nx - 1 {
                        let i = self.idx(x, y, z);
                        self.values[i] = tmp[i];
                    }
                }
            }
            self.enforce_positive_border();
        }
    }
}

/// Extract a closed, outward-oriented triangle mesh via Surface Nets.
fn surface_nets(grid: &VoxelGrid) -> Mesh {
    let [nx, ny, nz] = grid.dims;
    let cx_n = nx - 1;
    let cy_n = ny - 1;
    let cz_n = nz - 1;
    let mut cell_vert = vec![u32::MAX; cx_n * cy_n * cz_n];
    let mut positions: Vec<Vec3> = Vec::new();

    const CORNERS: [[usize; 3]; 8] = [
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [1, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
    ];
    const EDGES: [[usize; 2]; 12] = [
        [0, 1],
        [2, 3],
        [4, 5],
        [6, 7],
        [0, 2],
        [1, 3],
        [4, 6],
        [5, 7],
        [0, 4],
        [1, 5],
        [2, 6],
        [3, 7],
    ];

    for z in 0..cz_n {
        for y in 0..cy_n {
            for x in 0..cx_n {
                let mut vals = [0.0_f32; 8];
                let mut mask = 0u8;
                for (k, [dx, dy, dz]) in CORNERS.iter().enumerate() {
                    let v = grid.values[grid.idx(x + dx, y + dy, z + dz)];
                    vals[k] = v;
                    if v <= 0.0 {
                        mask |= 1 << k;
                    }
                }
                if mask == 0 || mask == 0xFF {
                    continue;
                }
                let mut sum = [0.0_f32; 3];
                let mut count = 0.0_f32;
                for [a, b] in EDGES {
                    let va = vals[a];
                    let vb = vals[b];
                    if (va <= 0.0) != (vb <= 0.0) {
                        let t = (va / (va - vb)).clamp(0.05, 0.95);
                        let ca = CORNERS[a];
                        let cb = CORNERS[b];
                        sum[0] += ca[0] as f32 + t * (cb[0] as f32 - ca[0] as f32);
                        sum[1] += ca[1] as f32 + t * (cb[1] as f32 - ca[1] as f32);
                        sum[2] += ca[2] as f32 + t * (cb[2] as f32 - ca[2] as f32);
                        count += 1.0;
                    }
                }
                let local = if count > 0.0 {
                    [
                        (sum[0] / count).clamp(0.05, 0.95),
                        (sum[1] / count).clamp(0.05, 0.95),
                        (sum[2] / count).clamp(0.05, 0.95),
                    ]
                } else {
                    [0.5, 0.5, 0.5]
                };
                let p = [
                    grid.origin[0] + (x as f32 + local[0]) * grid.step,
                    grid.origin[1] + (y as f32 + local[1]) * grid.step,
                    grid.origin[2] + (z as f32 + local[2]) * grid.step,
                ];
                let id = positions.len() as u32;
                positions.push(p);
                cell_vert[(z * cy_n + y) * cx_n + x] = id;
            }
        }
    }

    let c_at = |x: usize, y: usize, z: usize| cell_vert[(z * cy_n + y) * cx_n + x];
    let mut triangles: Vec<[u32; 3]> = Vec::new();
    let mut deg = vec![0u16; positions.len()];
    let mut emit_quad = |a: u32, b: u32, c: u32, d: u32| {
        if a == u32::MAX || b == u32::MAX || c == u32::MAX || d == u32::MAX {
            return;
        }
        let max_ac = deg[a as usize].max(deg[c as usize]);
        let max_bd = deg[b as usize].max(deg[d as usize]);
        let dac = sub(positions[a as usize], positions[c as usize]);
        let dbd = sub(positions[b as usize], positions[d as usize]);
        let use_ac = if max_ac != max_bd {
            max_ac < max_bd
        } else {
            dot(dac, dac) <= dot(dbd, dbd)
        };
        if use_ac {
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
            deg[a as usize] += 1;
            deg[c as usize] += 1;
        } else {
            triangles.push([a, b, d]);
            triangles.push([b, c, d]);
            deg[b as usize] += 1;
            deg[d as usize] += 1;
        }
    };

    // X-directed grid edges: (x,y,z) -> (x+1,y,z)
    for z in 1..nz - 1 {
        for y in 1..ny - 1 {
            for x in 0..nx - 1 {
                let s0 = grid.values[grid.idx(x, y, z)] <= 0.0;
                let s1 = grid.values[grid.idx(x + 1, y, z)] <= 0.0;
                if s0 != s1 {
                    let c00 = c_at(x, y - 1, z - 1);
                    let c10 = c_at(x, y, z - 1);
                    let c11 = c_at(x, y, z);
                    let c01 = c_at(x, y - 1, z);
                    if s0 {
                        emit_quad(c00, c10, c11, c01);
                    } else {
                        emit_quad(c00, c01, c11, c10);
                    }
                }
            }
        }
    }
    // Y-directed grid edges: (x,y,z) -> (x,y+1,z)
    for z in 1..nz - 1 {
        for y in 0..ny - 1 {
            for x in 1..nx - 1 {
                let s0 = grid.values[grid.idx(x, y, z)] <= 0.0;
                let s1 = grid.values[grid.idx(x, y + 1, z)] <= 0.0;
                if s0 != s1 {
                    let c00 = c_at(x - 1, y, z - 1);
                    let c01 = c_at(x - 1, y, z);
                    let c11 = c_at(x, y, z);
                    let c10 = c_at(x, y, z - 1);
                    if s0 {
                        emit_quad(c00, c01, c11, c10);
                    } else {
                        emit_quad(c00, c10, c11, c01);
                    }
                }
            }
        }
    }
    // Z-directed grid edges: (x,y,z) -> (x,y,z+1)
    for z in 0..nz - 1 {
        for y in 1..ny - 1 {
            for x in 1..nx - 1 {
                let s0 = grid.values[grid.idx(x, y, z)] <= 0.0;
                let s1 = grid.values[grid.idx(x, y, z + 1)] <= 0.0;
                if s0 != s1 {
                    let c00 = c_at(x - 1, y - 1, z);
                    let c10 = c_at(x, y - 1, z);
                    let c11 = c_at(x, y, z);
                    let c01 = c_at(x - 1, y, z);
                    if s0 {
                        emit_quad(c00, c10, c11, c01);
                    } else {
                        emit_quad(c00, c01, c11, c10);
                    }
                }
            }
        }
    }

    build_clean_mesh(positions, triangles)
}

/// Keep largest connected component, split any pinched non-manifold vertices,
/// compute smooth normals and exact bounds.
pub(crate) fn build_clean_mesh(mut positions: Vec<Vec3>, mut triangles: Vec<[u32; 3]>) -> Mesh {
    // 1. Keep only the largest connected component (drops isolated voxel specks).
    if !triangles.is_empty() {
        let mut edge_faces: HashMap<[u32; 2], Vec<usize>> = HashMap::new();
        for (fi, t) in triangles.iter().enumerate() {
            for [a, b] in [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]] {
                edge_faces.entry([a.min(b), a.max(b)]).or_default().push(fi);
            }
        }
        let mut comp = vec![usize::MAX; triangles.len()];
        let mut comp_sizes = Vec::new();
        let mut q = VecDeque::new();
        for start in 0..triangles.len() {
            if comp[start] != usize::MAX {
                continue;
            }
            let cid = comp_sizes.len();
            let mut count = 0usize;
            comp[start] = cid;
            q.push_back(start);
            while let Some(f) = q.pop_front() {
                count += 1;
                let t = triangles[f];
                for [a, b] in [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]] {
                    if let Some(adj) = edge_faces.get(&[a.min(b), a.max(b)]) {
                        for &nf in adj {
                            if comp[nf] == usize::MAX {
                                comp[nf] = cid;
                                q.push_back(nf);
                            }
                        }
                    }
                }
            }
            comp_sizes.push(count);
        }
        if let Some((best_id, _)) = comp_sizes.iter().enumerate().max_by_key(|&(_, s)| s) {
            let mut keep = Vec::with_capacity(comp_sizes[best_id]);
            for (fi, t) in triangles.into_iter().enumerate() {
                if comp[fi] == best_id {
                    keep.push(t);
                }
            }
            triangles = keep;
        }
    }

    // 2. Resolve any pinched (multi-fan) vertices so the surface is strictly 2-manifold.
    //    Iterate up to 4 passes and nudge each extra fan slightly toward its own
    //    fan centroid (with a distinct per-fan scale) so two split fans can never
    //    collide onto the same f32::to_bits() coordinate.
    for _split_pass in 0..4 {
        let mut incident: Vec<Vec<usize>> = vec![Vec::new(); positions.len()];
        for (fi, t) in triangles.iter().enumerate() {
            for &v in t {
                incident[v as usize].push(fi);
            }
        }
        let orig_v_count = positions.len();
        let mut splits = 0usize;
        for v in 0..orig_v_count {
            let faces = &incident[v];
            if faces.len() < 4 {
                continue;
            }
            // Group incident faces by shared edge around v.
            let mut visited = vec![false; faces.len()];
            let mut fans: Vec<Vec<usize>> = Vec::new();
            for start in 0..faces.len() {
                if visited[start] {
                    continue;
                }
                let mut fan = Vec::new();
                let mut q = VecDeque::new();
                visited[start] = true;
                q.push_back(start);
                while let Some(i) = q.pop_front() {
                    let f = faces[i];
                    fan.push(f);
                    let tf = triangles[f];
                    for j in 0..faces.len() {
                        if visited[j] {
                            continue;
                        }
                        let tg = triangles[faces[j]];
                        let shared = tf.iter().filter(|x| tg.contains(x)).count();
                        if shared >= 2 {
                            visited[j] = true;
                            q.push_back(j);
                        }
                    }
                }
                fans.push(fan);
            }
            if fans.len() > 1 {
                let p0 = positions[v];
                for (fan_idx, fan) in fans.iter().enumerate().skip(1) {
                    let mut ctr = [0.0_f32; 3];
                    let mut cnt = 0.0_f32;
                    for &f in fan {
                        for &w in &triangles[f] {
                            if w != v as u32 {
                                ctr = add(ctr, positions[w as usize]);
                                cnt += 1.0;
                            }
                        }
                    }
                    let toward = if cnt > 0.0 {
                        sub(scale(ctr, 1.0 / cnt), p0)
                    } else {
                        [0.0, 0.0, 1.0]
                    };
                    let tlen = dot(toward, toward).sqrt();
                    let dir = if tlen > 1e-12 {
                        scale(toward, 1.0 / tlen)
                    } else {
                        let a = fan_idx as f32 * 1.618034;
                        normalize([a.cos(), a.sin(), 0.5])
                    };
                    // Move 0.05..0.15 mm toward the fan's own interior (capped at 10% of fan edge).
                    let step = (tlen * 0.08).clamp(4e-5, 1.8e-4)
                        * (1.0 + 0.37 * (fan_idx as f32 - 1.0));
                    let new_v = positions.len() as u32;
                    positions.push(add(p0, scale(dir, step)));
                    for &f in fan {
                        for slot in &mut triangles[f] {
                            if *slot == v as u32 {
                                *slot = new_v;
                            }
                        }
                    }
                    splits += 1;
                }
            }
        }
        if splits == 0 {
            break;
        }
    }

    // 3. Compact used vertices.
    let mut remap = vec![u32::MAX; positions.len()];
    let mut compact_pos = Vec::new();
    for t in &mut triangles {
        for slot in t {
            let old = *slot as usize;
            if remap[old] == u32::MAX {
                remap[old] = compact_pos.len() as u32;
                compact_pos.push(positions[old]);
            }
            *slot = remap[old];
        }
    }
    mesh_from_pos_tris(compact_pos, triangles)
}

pub(crate) fn mesh_from_pos_tris(positions: Vec<Vec3>, triangles: Vec<[u32; 3]>) -> Mesh {
    let mut normals = vec![[0.0_f32; 3]; positions.len()];
    for t in &triangles {
        let [a, b, c] = t.map(|i| positions[i as usize]);
        let n = cross(sub(b, a), sub(c, a));
        for &i in t {
            normals[i as usize] = add(normals[i as usize], n);
        }
    }
    let mut low = [f32::INFINITY; 3];
    let mut high = [f32::NEG_INFINITY; 3];
    let corners: Vec<Corner> = positions
        .into_iter()
        .zip(normals)
        .map(|(p, n)| {
            for k in 0..3 {
                low[k] = low[k].min(p[k]);
                high[k] = high[k].max(p[k]);
            }
            let unit = if dot(n, n) > 1e-20 {
                normalize(n)
            } else {
                [0.0, 0.0, 1.0]
            };
            Corner {
                place: p,
                normal: unit,
                uv: [0.0, 0.0],
                colour: [1.0; 4],
            }
        })
        .collect();
    let count = triangles.len() as u32;
    Mesh {
        corners,
        triangles,
        parts: vec![Part {
            node: "surface".into(),
            material: 0,
            first: 0,
            count,
            cut: false,
        }],
        materials: vec![Material {
            name: "surface".into(),
            ..Material::default()
        }],
        pictures: Vec::new(),
        bounds: if count > 0 { [low, high] } else { [[0.0; 3]; 2] },
        moments: Vec::new(),
        patterns: Vec::new(),
        skeleton: None,
        foliage: None,
        ignored: Vec::new(),
    }
}

/// Volume-preserving Taubin smoothing (alternating shrink/inflate Laplacian passes).
pub(crate) fn taubin_smooth(mesh: &Mesh, passes: u32, lambda: f32, mu: f32) -> Mesh {
    if passes == 0 || mesh.triangles.is_empty() {
        return mesh.clone();
    }
    let n = mesh.corners.len();
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
    for t in &mesh.triangles {
        for [a, b] in [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]] {
            adj[a as usize].push(b);
            adj[b as usize].push(a);
        }
    }
    for list in &mut adj {
        list.sort_unstable();
        list.dedup();
    }
    let mut pos: Vec<Vec3> = mesh.corners.iter().map(|c| c.place).collect();
    let mut next = pos.clone();
    let step = |cur: &[Vec3], dst: &mut [Vec3], weight: f32| {
        for i in 0..n {
            let nbrs = &adj[i];
            if nbrs.is_empty() {
                dst[i] = cur[i];
                continue;
            }
            let mut avg = [0.0_f32; 3];
            for &j in nbrs {
                avg = add(avg, cur[j as usize]);
            }
            let inv = 1.0 / nbrs.len() as f32;
            let lap = sub(scale(avg, inv), cur[i]);
            dst[i] = add(cur[i], scale(lap, weight));
        }
    };
    for _ in 0..passes {
        step(&pos, &mut next, lambda);
        step(&next, &mut pos, mu);
    }
    mesh_from_pos_tris(pos, mesh.triangles.clone())
}

fn measure_mesh_view_ious(mesh: &Mesh, views: &[LoadedView]) -> Vec<(String, f32)> {
    use crate::view::{View, raster_view};
    let mut out = Vec::with_capacity(views.len());
    for v in views {
        let cam = View {
            axes: [
                v.right,
                v.down,
                normalize(cross(v.right, scale(v.down, -1.0))),
            ],
            middle: v.centre,
            step: v.mpp,
            size: v.size as u32,
        };
        let samples = raster_view(mesh, cam);
        let mut inter = 0usize;
        let mut uni = 0usize;
        for (s, &target) in samples.iter().zip(&v.mask) {
            let hit = s.face != u32::MAX;
            inter += usize::from(hit && target);
            uni += usize::from(hit || target);
        }
        let iou = if uni == 0 {
            1.0
        } else {
            inter as f32 / uni as f32
        };
        out.push((v.name.clone(), iou));
    }
    out
}

fn remesh_to_target(mesh: &Mesh, target_triangles: usize) -> Mesh {
    if target_triangles == 0 || mesh.triangles.is_empty() {
        return mesh.clone();
    }
    // If Surface Nets already landed close to target (within 18%), keep it directly:
    // Surface Nets meshes have 0 stars and 100% triangles >= 15 deg.
    let cur = mesh.triangles.len();
    if cur >= (target_triangles * 82) / 100 && cur <= (target_triangles * 118) / 100 {
        return mesh.clone();
    }
    let span = mesh.size().into_iter().fold(0.0_f32, f32::max);
    let error_mm = (span * 20.0).clamp(4.0, 25.0);
    let opts = EvenOptions {
        triangles: target_triangles,
        error_mm,
        passes: 8,
        adaptive: true,
        feature_angle_degrees: 55.0,
    };
    match even(mesh, opts, None) {
        Ok((remeshed, _)) if shape(&remeshed).closed => taubin_smooth(&remeshed, 2, 0.35, -0.37),
        _ => mesh.clone(),
    }
}

/// Evaluate SDF on an adaptive grid resolution so Surface Nets lands right near
/// `target_triangles` with zero stars and guaranteed closed manifold topology.
fn extract_clean_surface(
    bounds: [Vec3; 2],
    initial_res: usize,
    target_triangles: usize,
    smooth_sdf: u32,
    smooth_mesh: u32,
    eval: &(impl Fn(Vec3) -> f32 + Sync),
) -> (Mesh, [usize; 3], f32, usize) {
    let run_grid = |res: usize| {
        let mut grid = VoxelGrid::new(bounds, res);
        let [nx, ny, nz] = grid.dims;
        grid.values = (0..nz)
            .into_par_iter()
            .flat_map_iter(|z| {
                let mut slice = Vec::with_capacity(nx * ny);
                for y in 0..ny {
                    for x in 0..nx {
                        slice.push(eval(grid.pos(x, y, z)));
                    }
                }
                slice
            })
            .collect();
        grid.enforce_positive_border();
        if smooth_sdf > 0 {
            grid.gaussian_smooth(smooth_sdf);
        }
        grid.resolve_checkerboards();
        let raw = surface_nets(&grid);
        (raw, grid.dims, grid.step)
    };

    let (raw, dims, step) = run_grid(initial_res);
    let raw_triangles = raw.triangles.len();
    // If target_triangles is set and Surface Nets overshot or undershot significantly,
    // re-extract once at the exact predicted resolution so Surface Nets hits ~target_triangles
    // directly with 0 stars and 100% well-shaped triangles!
    let (chosen, final_dims, final_step) = if target_triangles >= 800 && raw_triangles > 0 {
        let ratio = (target_triangles as f32 / raw_triangles as f32).sqrt();
        if !(0.88..=1.14).contains(&ratio) {
            let adapted = ((initial_res as f32 * ratio).round() as usize).clamp(32, 180);
            let (m2, d2, s2) = run_grid(adapted);
            if shape(&m2).closed {
                (m2, d2, s2)
            } else {
                (raw, dims, step)
            }
        } else {
            (raw, dims, step)
        }
    } else {
        (raw, dims, step)
    };
    let smoothed = taubin_smooth(&chosen, smooth_mesh, 0.50, -0.53);
    let final_mesh = if target_triangles > 0 && shape(&smoothed).closed {
        remesh_to_target(&smoothed, target_triangles)
    } else {
        smoothed
    };
    (final_mesh, final_dims, final_step, raw_triangles)
}

/// Method (a): Smooth Visual Hull from calibrated silhouette views.
pub fn from_views_hull(
    views_dir: &Path,
    options: &FromViewsOptions,
) -> Result<(Mesh, FromViewsReport), Error> {
    let (manifest, views) = load_views(views_dir)?;
    if views.is_empty() {
        return Err(refused(
            "views-in.json contains no views",
            "run rendom model views-in first",
        ));
    }
    let front = views.iter().find(|v| v.name == "front");
    let back = views.iter().find(|v| v.name == "back");
    let right = views.iter().find(|v| v.name == "right");
    let left = views.iter().find(|v| v.name == "left");
    let top = views.iter().find(|v| v.name == "top");

    let y_span = (manifest.bounds_m[1][1] - manifest.bounds_m[0][1]).max(1e-4);
    let k = options.roundness_m;
    let symmetric = options.symmetric;

    let eval_point = |p: Vec3| -> f32 {
        // Front/Back X-Z silhouette (smoothly blended front-to-back along Y so
        // front view shapes head/chest/front legs and back view shapes rump/hind legs/tail).
        let d_xz = match (front, back) {
            (Some(f), Some(b)) => {
                let df = f.sample_sdf_m(p);
                let db = b.sample_sdf_m(p);
                let t = smoothstep(-0.18 * y_span, 0.18 * y_span, p[1] - manifest.centre_m[1]);
                df * (1.0 - t) + db * t
            }
            (Some(f), None) => f.sample_sdf_m(p),
            (None, Some(b)) => b.sample_sdf_m(p),
            (None, None) => -1.0,
        };
        // Side Y-Z silhouette.
        let d_yz = match (right, left) {
            (Some(r), Some(l)) => {
                let t = smoothstep(-0.05, 0.05, p[0]);
                l.sample_sdf_m(p) * (1.0 - t) + r.sample_sdf_m(p) * t
            }
            (Some(r), None) => r.sample_sdf_m(p),
            (None, Some(l)) => l.sample_sdf_m(p),
            (None, None) => -1.0,
        };
        let mut d = smax(d_xz, d_yz, k);
        if let Some(t) = top {
            let dt = t.sample_sdf_m(p);
            // Apply top silhouette on the upper torso/head/tail, relaxing gently near
            // ground level (legs/paws) so narrow top-down rump/tail never trims hind legs.
            let z_fade = smoothstep(0.32 * manifest.height_m, 0.58 * manifest.height_m, p[2]);
            let d_top_eff = dt - 0.055 * (1.0 - z_fade);
            d = smax(d, d_top_eff, k * 0.85);
        }
        // Flatten base cleanly onto Z = 0.
        d = smax(d, -p[2], 0.003);
        d
    };

    let eval_sym = |p: Vec3| -> f32 {
        if symmetric {
            0.5 * (eval_point(p) + eval_point([-p[0], p[1], p[2]]))
        } else {
            eval_point(p)
        }
    };

    let (final_mesh, grid_dims, voxel_step, raw_triangles) = extract_clean_surface(
        manifest.bounds_m,
        options.resolution,
        options.target_triangles,
        2,
        options.smooth_passes,
        &eval_sym,
    );
    let check_report = shape(&final_mesh);
    let view_ious = measure_mesh_view_ious(&final_mesh, &views);
    let mean_iou =
        view_ious.iter().map(|(_, v)| *v).sum::<f32>() / view_ious.len().max(1) as f32;

    Ok((
        final_mesh,
        FromViewsReport {
            method: FromViewsMethod::Hull,
            grid: grid_dims,
            voxel_mm: voxel_step * 1000.0,
            raw_triangles,
            output_triangles: check_report.triangles,
            closed: check_report.closed,
            view_ious,
            mean_iou,
        },
    ))
}

#[derive(Clone, Copy)]
struct CapsuleSeg {
    a: Vec3,
    b: Vec3,
    ra: f32,
    rb: f32,
    smooth: f32,
    ellipsoid_size: Option<Vec3>,
    subtract: bool,
}

fn sd_segment_prim(p: Vec3, s: CapsuleSeg) -> f32 {
    if let Some(rad) = s.ellipsoid_size {
        let d = sub(p, s.a);
        let rx = rad[0].max(0.003);
        let ry = rad[1].max(0.003);
        let rz = rad[2].max(0.003);
        let k0 = ((d[0] / rx).powi(2) + (d[1] / ry).powi(2) + (d[2] / rz).powi(2)).sqrt();
        if k0 < 1e-6 {
            return -rx.min(ry).min(rz);
        }
        let k1 = ((d[0] / (rx * rx)).powi(2)
            + (d[1] / (ry * ry)).powi(2)
            + (d[2] / (rz * rz)).powi(2))
        .sqrt();
        return k0 * (k0 - 1.0) / k1.max(1e-6);
    }
    let ba = sub(s.b, s.a);
    let pa = sub(p, s.a);
    let len2 = dot(ba, ba);
    if len2 <= 1e-10 {
        return dot(pa, pa).sqrt() - s.ra.max(s.rb);
    }
    let h = (dot(pa, ba) / len2).clamp(0.0, 1.0);
    let closest = add(s.a, scale(ba, h));
    let d = sub(p, closest);
    let r = s.ra + (s.rb - s.ra) * h;
    dot(d, d).sqrt() - r
}

fn expand_skeleton_capsules(spec: &BodySpec) -> Vec<CapsuleSeg> {
    let mut joint_map: HashMap<String, (Vec3, f32)> = HashMap::new();
    for j in &spec.joints {
        if j.mirror {
            joint_map.insert(format!("{}_L", j.name), (j.at, j.radius));
            joint_map.insert(
                format!("{}_R", j.name),
                ([-j.at[0], j.at[1], j.at[2]], j.radius),
            );
        } else {
            joint_map.insert(j.name.clone(), (j.at, j.radius));
        }
    }

    let mut segs = Vec::new();
    // 1. Implicit bone capsules from joints with `capsule: true` and `radius > 0`.
    for j in &spec.joints {
        if !j.capsule || j.radius <= 0.0 {
            continue;
        }
        let smooth = j.smooth_m.unwrap_or_else(|| {
            if j.name.contains("ear") || j.name.contains("paw") {
                0.008
            } else if j.name.contains("tail") {
                0.012
            } else {
                0.018
            }
        });
        let Some(parent_name) = &j.parent else {
            segs.push(CapsuleSeg {
                a: j.at,
                b: j.at,
                ra: j.radius.max(0.004),
                rb: j.radius.max(0.004),
                smooth,
                ellipsoid_size: None,
                subtract: false,
            });
            continue;
        };
        if j.mirror {
            for (suf, sign) in [("_L", 1.0_f32), ("_R", -1.0_f32)] {
                let child_at = [j.at[0] * sign, j.at[1], j.at[2]];
                let p_key = format!("{parent_name}{suf}");
                let &(par_at, par_r) = joint_map
                    .get(&p_key)
                    .or_else(|| joint_map.get(parent_name))
                    .unwrap_or(&(child_at, j.radius));
                let ra = j.parent_radius.unwrap_or(par_r).max(0.004);
                segs.push(CapsuleSeg {
                    a: par_at,
                    b: child_at,
                    ra,
                    rb: j.radius.max(0.004),
                    smooth,
                    ellipsoid_size: None,
                    subtract: false,
                });
            }
        } else {
            let &(par_at, par_r) = joint_map
                .get(parent_name)
                .unwrap_or(&(j.at, j.radius));
            let ra = j.parent_radius.unwrap_or(par_r).max(0.004);
            segs.push(CapsuleSeg {
                a: par_at,
                b: j.at,
                ra,
                rb: j.radius.max(0.004),
                smooth,
                ellipsoid_size: None,
                subtract: false,
            });
        }
    }

    // 2. Explicit extra volumes (`body.json` volumes array: ellipsoid, capsule, cone).
    for v in &spec.volumes {
        if v.fur_only {
            continue;
        }
        let subtract = v.mode.as_deref() == Some("subtract");
        let kind = v.kind.as_deref().unwrap_or("capsule");
        let suffixes: &[(&str, f32)] = if v.mirror {
            &[("_L", 1.0), ("_R", -1.0)]
        } else {
            &[("", 1.0)]
        };
        for &(suf, sign) in suffixes {
            let owner = v
                .bone
                .as_deref()
                .or(v.from.as_deref())
                .unwrap_or("");
            let owner_key = format!("{owner}{suf}");
            let owner_joint = joint_map
                .get(&owner_key)
                .or_else(|| joint_map.get(owner))
                .copied();
            let pa = if let Some(at) = v.at {
                [at[0] * sign, at[1], at[2]]
            } else if let Some((jat, _)) = owner_joint {
                if let Some(off) = v.offset {
                    [jat[0] + off[0] * sign, jat[1] + off[1], jat[2] + off[2]]
                } else {
                    jat
                }
            } else {
                continue;
            };
            let ra0 = owner_joint.map_or(0.02, |(_, r)| r);
            if kind == "ellipsoid" || kind == "rounded_box" {
                let sz = v.size.unwrap_or([ra0, ra0, ra0]);
                let avg_r = (sz[0] + sz[1] + sz[2]) / 3.0;
                segs.push(CapsuleSeg {
                    a: pa,
                    b: pa,
                    ra: avg_r.max(0.004),
                    rb: avg_r.max(0.004),
                    smooth: v.smooth_m.unwrap_or(0.018),
                    ellipsoid_size: Some(sz),
                    subtract,
                });
            } else {
                let pb = match &v.to {
                    Some(serde_json::Value::Array(arr)) if arr.len() == 3 => [
                        arr[0].as_f64().unwrap_or(0.0) as f32 * sign,
                        arr[1].as_f64().unwrap_or(0.0) as f32,
                        arr[2].as_f64().unwrap_or(0.0) as f32,
                    ],
                    Some(serde_json::Value::String(to_name)) => {
                        let to_key = format!("{to_name}{suf}");
                        joint_map
                            .get(&to_key)
                            .or_else(|| joint_map.get(to_name))
                            .map_or(pa, |&(p, _)| p)
                    }
                    _ => {
                        if let Some(toff) = v.to_offset {
                            let base = owner_joint.map_or(pa, |(p, _)| p);
                            [base[0] + toff[0] * sign, base[1] + toff[1], base[2] + toff[2]]
                        } else {
                            pa
                        }
                    }
                };
                segs.push(CapsuleSeg {
                    a: pa,
                    b: pb,
                    ra: v.radius_a.unwrap_or(ra0).max(0.004),
                    rb: v.radius_b.unwrap_or(ra0).max(0.004),
                    smooth: v.smooth_m.unwrap_or(0.018),
                    ellipsoid_size: None,
                    subtract,
                });
            }
        }
    }
    segs
}

/// Evaluate how well a `BodySpec`'s capsules match calibrated silhouettes (higher = better).
fn score_skeleton_against_views(
    spec: &BodySpec,
    seed: &BodySpec,
    views: &[LoadedView],
) -> f32 {
    let segs = expand_skeleton_capsules(spec);
    if segs.is_empty() {
        return -1e6;
    }
    // Fast 2D projected capsule raster IoU at 1/4 resolution across orthogonal views.
    let mut total_iou = 0.0_f32;
    let mut weight_sum = 0.0_f32;
    for v in views {
        let w = match v.name.as_str() {
            "right" | "left" => 2.0,
            "front" | "back" => 1.5,
            "top" => 1.2,
            _ => 0.4,
        };
        let stride = (v.size / 96).max(1);
        let sw = v.size / stride;
        let mut inter = 0usize;
        let mut uni = 0usize;
        // Pre-project segment endpoints and pixel radii into this orthographic view.
        let proj_segs: Vec<([f32; 2], [f32; 2], f32, f32)> = segs
            .iter()
            .map(|s| {
                let (ax, ay) = v.project(s.a);
                let (bx, by) = v.project(s.b);
                ([ax, ay], [bx, by], s.ra / v.mpp, s.rb / v.mpp)
            })
            .collect();
        for sy in 0..sw {
            let py = (sy * stride + stride / 2) as f32;
            let row = (sy * stride + stride / 2) * v.size;
            for sx in 0..sw {
                let px = (sx * stride + stride / 2) as f32;
                let target = v.mask[row + sx * stride + stride / 2];
                let mut inside = false;
                for &(a, b, ra, rb) in &proj_segs {
                    let bax = b[0] - a[0];
                    let bay = b[1] - a[1];
                    let len2 = bax * bax + bay * bay;
                    let t = if len2 <= 1e-6 {
                        0.0
                    } else {
                        (((px - a[0]) * bax + (py - a[1]) * bay) / len2).clamp(0.0, 1.0)
                    };
                    let dx = px - (a[0] + t * bax);
                    let dy = py - (a[1] + t * bay);
                    let r = ra + (rb - ra) * t;
                    if dx * dx + dy * dy <= r * r {
                        inside = true;
                        break;
                    }
                }
                inter += usize::from(inside && target);
                uni += usize::from(inside || target);
            }
        }
        let iou = if uni == 0 {
            0.0
        } else {
            inter as f32 / uni as f32
        };
        total_iou += w * iou;
        weight_sum += w;
    }
    // Gentle regularization toward seed proportions so limbs stay anatomically ordered.
    let mut reg = 0.0_f32;
    for (j, s) in spec.joints.iter().zip(&seed.joints) {
        let dp = sub(j.at, s.at);
        let dr = j.radius - s.radius;
        reg += 0.35 * dot(dp, dp) + 1.5 * dr * dr;
    }
    total_iou / weight_sum.max(1e-6) - reg
}

/// Optimize a `BodySpec` skeleton to fit the calibrated silhouette views.
pub fn fit_skeleton_to_views(
    seed: &BodySpec,
    views_dir: &Path,
) -> Result<(BodySpec, f32), Error> {
    let (_, views) = load_views(views_dir)?;
    let mut best = seed.clone();
    let mut best_score = score_skeleton_against_views(&best, seed, &views);

    for step in [0.020_f32, 0.010, 0.005] {
        for j_idx in 0..best.joints.len() {
            let mirrored = best.joints[j_idx].mirror;
            let is_paw = best.joints[j_idx].name.contains("paw");
            // Optimize Y, Z, and (if mirrored) X, plus radius.
            let axes: &[usize] = if mirrored { &[0, 1, 2] } else { &[1, 2] };
            for &axis in axes {
                if is_paw && axis == 2 {
                    continue;
                }
                for dir in [-1.0_f32, 1.0] {
                    let mut cand = best.clone();
                    cand.joints[j_idx].at[axis] += dir * step;
                    if mirrored && axis == 0 {
                        cand.joints[j_idx].at[0] = cand.joints[j_idx].at[0].max(0.012);
                    }
                    if axis == 2 {
                        cand.joints[j_idx].at[2] =
                            cand.joints[j_idx].at[2].max(cand.joints[j_idx].radius);
                    }
                    let sc = score_skeleton_against_views(&cand, seed, &views);
                    if sc > best_score + 1e-5 {
                        best = cand;
                        best_score = sc;
                    }
                }
            }
            for dir in [-1.0_f32, 1.0] {
                let mut cand = best.clone();
                let min_r = if best.joints[j_idx].name.contains("ear") {
                    0.006
                } else {
                    0.012
                };
                cand.joints[j_idx].radius =
                    (cand.joints[j_idx].radius + dir * step * 0.5).clamp(min_r, 0.14);
                if is_paw {
                    cand.joints[j_idx].at[2] = cand.joints[j_idx].radius;
                }
                let sc = score_skeleton_against_views(&cand, seed, &views);
                if sc > best_score + 1e-5 {
                    best = cand;
                    best_score = sc;
                }
            }
        }
    }
    Ok((best, best_score))
}

/// Method (b): Fit skeleton volumes (`*.body.json`) to turnaround silhouettes and
/// extract a closed, star-free surface.
pub fn from_views_skeleton(
    views_dir: &Path,
    skeleton_path: &Path,
    options: &FromViewsOptions,
    body_out: Option<&Path>,
) -> Result<(Mesh, FromViewsReport, BodySpec), Error> {
    let (manifest, views) = load_views(views_dir)?;
    let bytes = std::fs::read(skeleton_path).map_err(|e| {
        refused(
            format!("{}: {e}", skeleton_path.display()),
            "supply a valid *.body.json skeleton file",
        )
    })?;
    let seed: BodySpec = serde_json::from_slice(&bytes).map_err(|e| {
        refused(
            format!("invalid body.json: {e}"),
            "check the *.body.json schema",
        )
    })?;
    let (fitted, _) = fit_skeleton_to_views(&seed, views_dir)?;
    if let Some(path) = body_out {
        let json = serde_json::to_vec_pretty(&fitted).map_err(|e| {
            refused(
                format!("could not serialize fitted body.json: {e}"),
                "check the body spec",
            )
        })?;
        save(path, &json)?;
    }

    let segs = expand_skeleton_capsules(&fitted);
    if segs.is_empty() {
        return Err(refused(
            "skeleton contains no volumes",
            "add joints or volumes to *.body.json",
        ));
    }
    // Compute combined bounds of views and skeleton.
    let mut bounds = manifest.bounds_m;
    for s in &segs {
        for (p, r) in [(s.a, s.ra), (s.b, s.rb)] {
            for k in 0..3 {
                bounds[0][k] = bounds[0][k].min(p[k] - r);
                bounds[1][k] = bounds[1][k].max(p[k] + r);
            }
        }
    }
    let gz = fitted.ground_z.unwrap_or(0.0);
    let gbev = fitted.ground_bevel_m.unwrap_or(0.004);
    let eval_skel = |p: Vec3| -> f32 {
        let mut d = f32::INFINITY;
        for s in &segs {
            let ds = sd_segment_prim(p, *s);
            if s.subtract {
                if !d.is_infinite() {
                    d = smax(d, -ds, s.smooth);
                }
            } else {
                d = if d.is_infinite() {
                    ds
                } else {
                    smin(d, ds, s.smooth)
                };
            }
        }
        smax(d, gz - p[2], gbev)
    };
    let (final_mesh, grid_dims, voxel_step, raw_triangles) = extract_clean_surface(
        bounds,
        options.resolution,
        options.target_triangles,
        1,
        options.smooth_passes.min(6),
        &eval_skel,
    );
    let check_report = shape(&final_mesh);
    let view_ious = measure_mesh_view_ious(&final_mesh, &views);
    let mean_iou =
        view_ious.iter().map(|(_, v)| *v).sum::<f32>() / view_ious.len().max(1) as f32;

    Ok((
        final_mesh,
        FromViewsReport {
            method: FromViewsMethod::Skeleton,
            grid: grid_dims,
            voxel_mm: voxel_step * 1000.0,
            raw_triangles,
            output_triangles: check_report.triangles,
            closed: check_report.closed,
            view_ious,
            mean_iou,
        },
        fitted,
    ))
}

#[derive(Clone, Debug, Serialize)]
pub struct CleanHeavyReport {
    pub method: String,
    pub input_triangles: usize,
    pub output_triangles: usize,
    pub grid: [usize; 3],
    pub voxel_mm: f32,
    pub closed: bool,
    pub max_error_mm: f32,
    pub mean_error_mm: f32,
}

/// Keep the largest edge-connected component of `triangles`. Returns `(kept, total_before)`.
fn keep_largest_component(triangles: Vec<[u32; 3]>) -> (Vec<[u32; 3]>, usize) {
    let total = triangles.len();
    if total == 0 {
        return (triangles, 0);
    }
    let mut edge_faces: HashMap<[u32; 2], Vec<usize>> = HashMap::with_capacity(total * 3 / 2);
    for (fi, t) in triangles.iter().enumerate() {
        for [a, b] in [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]] {
            edge_faces.entry([a.min(b), a.max(b)]).or_default().push(fi);
        }
    }
    let mut comp = vec![usize::MAX; total];
    let mut comp_sizes = Vec::new();
    let mut q = VecDeque::new();
    for start in 0..total {
        if comp[start] != usize::MAX {
            continue;
        }
        let cid = comp_sizes.len();
        let mut count = 0usize;
        comp[start] = cid;
        q.push_back(start);
        while let Some(f) = q.pop_front() {
            count += 1;
            let t = triangles[f];
            for [a, b] in [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]] {
                if let Some(adj) = edge_faces.get(&[a.min(b), a.max(b)]) {
                    for &nf in adj {
                        if comp[nf] == usize::MAX {
                            comp[nf] = cid;
                            q.push_back(nf);
                        }
                    }
                }
            }
        }
        comp_sizes.push(count);
    }
    let Some((best_id, &best_sz)) = comp_sizes.iter().enumerate().max_by_key(|&(_, s)| s) else {
        return (Vec::new(), total);
    };
    if best_sz == total {
        return (triangles, total);
    }
    let mut keep = Vec::with_capacity(best_sz);
    for (fi, t) in triangles.into_iter().enumerate() {
        if comp[fi] == best_id {
            keep.push(t);
        }
    }
    (keep, total)
}

/// Remove dangling flap triangles (triangles with >= 2 boundary edges) until stable.
fn strip_dangling_flaps(triangles: &mut Vec<[u32; 3]>) {
    for _ in 0..8 {
        let mut counts: HashMap<[u32; 2], u32> = HashMap::with_capacity(triangles.len() * 3 / 2);
        for t in triangles.iter() {
            for [a, b] in [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]] {
                *counts.entry([a.min(b), a.max(b)]).or_insert(0) += 1;
            }
        }
        let before = triangles.len();
        triangles.retain(|t| {
            let bnd = [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]]
                .into_iter()
                .filter(|&[a, b]| counts.get(&[a.min(b), a.max(b)]).copied().unwrap_or(0) == 1)
                .count();
            bnd < 2
        });
        if triangles.len() == before {
            break;
        }
    }
}

/// Way A: Direct raw surface repair without voxelizing.
/// Welds coincident vertices, drops tiny loose specks, prunes local non-manifold fins,
/// enforces consistent outward winding, fills small boundary holes locally via
/// edge-safe ear clipping, and splits pinched vertices. Returns `None` only if the
/// source has large open borders or multiple large disconnected shells.
fn repair_direct(src: &Mesh) -> Option<Mesh> {
    if src.triangles.len() < 12 {
        return None;
    }
    let span = src.size().into_iter().fold(0.0_f32, f32::max).max(1e-4);
    let weld_eps = f64::from((1e-5 * span).max(1e-6));

    // 1. Weld coincident vertices by quantized position.
    let mut grid_map: HashMap<[i64; 3], u32> = HashMap::with_capacity(src.corners.len());
    let mut sum_pos: Vec<[f64; 3]> = Vec::with_capacity(src.corners.len());
    let mut sum_cnt: Vec<u32> = Vec::with_capacity(src.corners.len());
    let mut remap = Vec::with_capacity(src.corners.len());
    for c in &src.corners {
        let key = [
            (f64::from(c.place[0]) / weld_eps).round() as i64,
            (f64::from(c.place[1]) / weld_eps).round() as i64,
            (f64::from(c.place[2]) / weld_eps).round() as i64,
        ];
        let id = *grid_map.entry(key).or_insert_with(|| {
            let next = sum_pos.len() as u32;
            sum_pos.push([0.0; 3]);
            sum_cnt.push(0);
            next
        });
        for k in 0..3 {
            sum_pos[id as usize][k] += f64::from(c.place[k]);
        }
        sum_cnt[id as usize] += 1;
        remap.push(id);
    }
    let mut positions: Vec<Vec3> = sum_pos
        .into_iter()
        .zip(sum_cnt)
        .map(|(s, n)| {
            let inv = 1.0 / f64::from(n.max(1));
            [(s[0] * inv) as f32, (s[1] * inv) as f32, (s[2] * inv) as f32]
        })
        .collect();

    // 2. Remap triangles, drop degenerates & exact duplicates.
    let mut seen_tris: HashSet<[u32; 3]> = HashSet::with_capacity(src.triangles.len());
    let mut triangles: Vec<[u32; 3]> = Vec::with_capacity(src.triangles.len());
    for t in &src.triangles {
        let [a, b, c] = [remap[t[0] as usize], remap[t[1] as usize], remap[t[2] as usize]];
        if a == b || b == c || c == a {
            continue;
        }
        let n = cross(
            sub(positions[b as usize], positions[a as usize]),
            sub(positions[c as usize], positions[a as usize]),
        );
        if dot(n, n) <= 1e-22 {
            continue;
        }
        let mut sorted = [a, b, c];
        sorted.sort_unstable();
        if seen_tris.insert(sorted) {
            triangles.push([a, b, c]);
        }
    }

    // 3. Drop tiny loose specks; fall back to voxel if multiple large components exist.
    let (kept, total_valid) = keep_largest_component(triangles);
    if kept.len() < 12 || kept.len() * 100 < total_valid * 92 {
        return None;
    }
    triangles = kept;

    // 4. Iteratively prune local non-manifold fins, fix winding, and fill small holes.
    for _outer in 0..3 {
        // 4a. Prune non-manifold edges locally (keep the 2 best manifold-connected faces).
        for _nm_pass in 0..6 {
            let mut edge_faces: HashMap<[u32; 2], Vec<(usize, bool)>> =
                HashMap::with_capacity(triangles.len() * 3 / 2);
            for (fi, t) in triangles.iter().enumerate() {
                for [a, b] in [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]] {
                    let key = [a.min(b), a.max(b)];
                    edge_faces.entry(key).or_default().push((fi, a < b));
                }
            }
            let has_nm = edge_faces.values().any(|v| v.len() > 2);
            if !has_nm {
                break;
            }
            let mut face_score: Vec<(i32, f32)> = Vec::with_capacity(triangles.len());
            for t in &triangles {
                let mut m_cnt = 0i32;
                let mut b_cnt = 0i32;
                for [a, b] in [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]] {
                    let cnt = edge_faces[&[a.min(b), a.max(b)]].len();
                    if cnt == 2 {
                        m_cnt += 1;
                    } else if cnt == 1 {
                        b_cnt += 1;
                    }
                }
                let n = cross(
                    sub(positions[t[1] as usize], positions[t[0] as usize]),
                    sub(positions[t[2] as usize], positions[t[0] as usize]),
                );
                face_score.push((m_cnt * 4 - b_cnt * 2, dot(n, n)));
            }
            let mut drop = vec![false; triangles.len()];
            for faces in edge_faces.values() {
                if faces.len() <= 2 {
                    continue;
                }
                let best_fwd = faces
                    .iter()
                    .filter(|&&(_, d)| d)
                    .max_by(|&&(fa, _), &&(fb, _)| {
                        face_score[fa]
                            .0
                            .cmp(&face_score[fb].0)
                            .then_with(|| face_score[fa].1.total_cmp(&face_score[fb].1))
                    })
                    .map(|&(f, _)| f);
                let best_bwd = faces
                    .iter()
                    .filter(|&&(_, d)| !d)
                    .max_by(|&&(fa, _), &&(fb, _)| {
                        face_score[fa]
                            .0
                            .cmp(&face_score[fb].0)
                            .then_with(|| face_score[fa].1.total_cmp(&face_score[fb].1))
                    })
                    .map(|&(f, _)| f);
                let (k0, k1) = match (best_fwd, best_bwd) {
                    (Some(a), Some(b)) => (a, b),
                    _ => {
                        let mut sorted: Vec<usize> = faces.iter().map(|&(f, _)| f).collect();
                        sorted.sort_by(|&fa, &fb| {
                            face_score[fb]
                                .0
                                .cmp(&face_score[fa].0)
                                .then_with(|| face_score[fb].1.total_cmp(&face_score[fa].1))
                        });
                        (sorted[0], sorted[1])
                    }
                };
                for &(f, _) in faces {
                    if f != k0 && f != k1 {
                        drop[f] = true;
                    }
                }
            }
            let mut next = Vec::with_capacity(triangles.len());
            for (fi, t) in triangles.into_iter().enumerate() {
                if !drop[fi] {
                    next.push(t);
                }
            }
            strip_dangling_flaps(&mut next);
            triangles = keep_largest_component(next).0;
            if triangles.len() < 12 {
                return None;
            }
        }

        // 4b. Consistent outward winding across interior edges.
        let mut edge_faces: HashMap<[u32; 2], Vec<(usize, u32, u32)>> =
            HashMap::with_capacity(triangles.len() * 3 / 2);
        for (fi, t) in triangles.iter().enumerate() {
            for [a, b] in [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]] {
                edge_faces
                    .entry([a.min(b), a.max(b)])
                    .or_default()
                    .push((fi, a, b));
            }
        }
        if edge_faces.values().any(|v| v.len() > 2) {
            return None;
        }
        let mut visited = vec![false; triangles.len()];
        let mut flipped = vec![false; triangles.len()];
        let mut conflicts = Vec::new();
        let mut q = VecDeque::new();
        visited[0] = true;
        q.push_back(0usize);
        while let Some(f) = q.pop_front() {
            let t = triangles[f];
            let edges_f = if flipped[f] {
                [[t[0], t[2]], [t[2], t[1]], [t[1], t[0]]]
            } else {
                [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]]
            };
            for [a, b] in edges_f {
                let key = [a.min(b), a.max(b)];
                if let Some(list) = edge_faces.get(&key)
                    && list.len() == 2
                {
                    let &(nf, na, nb) = if list[0].0 == f { &list[1] } else { &list[0] };
                    let nf_same_dir = if flipped[nf] { nb == a && na == b } else { na == a && nb == b };
                    if !visited[nf] {
                        visited[nf] = true;
                        flipped[nf] = nf_same_dir;
                        q.push_back(nf);
                    } else if nf_same_dir {
                        conflicts.push(nf);
                    }
                }
            }
        }
        for (fi, &fl) in flipped.iter().enumerate() {
            if fl {
                triangles[fi].swap(1, 2);
            }
        }
        if !conflicts.is_empty() {
            if conflicts.len() > 60 {
                return None;
            }
            let bad: HashSet<usize> = conflicts.into_iter().collect();
            let mut next = Vec::with_capacity(triangles.len());
            for (fi, t) in triangles.into_iter().enumerate() {
                if !bad.contains(&fi) {
                    next.push(t);
                }
            }
            strip_dangling_flaps(&mut next);
            triangles = keep_largest_component(next).0;
            continue;
        }

        // Orient outward by signed volume.
        let mut vol6 = 0.0_f64;
        for t in &triangles {
            let a = positions[t[0] as usize];
            let b = positions[t[1] as usize];
            let c = positions[t[2] as usize];
            let cr = cross(b, c);
            vol6 += f64::from(a[0]) * f64::from(cr[0])
                + f64::from(a[1]) * f64::from(cr[1])
                + f64::from(a[2]) * f64::from(cr[2]);
        }
        if vol6 < 0.0 {
            for t in &mut triangles {
                t.swap(1, 2);
            }
        }

        // 4c. Trace and fill small boundary loops locally via edge-safe ear clipping.
        let mut existing_edges: HashSet<[u32; 2]> =
            HashSet::with_capacity(triangles.len() * 3 / 2);
        let mut bnd_count: HashMap<[u32; 2], (u32, u32, u32)> = HashMap::new();
        for t in &triangles {
            for [a, b] in [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]] {
                let key = [a.min(b), a.max(b)];
                existing_edges.insert(key);
                let entry = bnd_count.entry(key).or_insert((0, a, b));
                entry.0 += 1;
            }
        }
        let mut outgoing: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut bnd_total = 0usize;
        for &(cnt, a, b) in bnd_count.values() {
            if cnt == 1 {
                // Hole cap traverses (b -> a) so winding matches the adjacent face (a -> b).
                outgoing.entry(b).or_default().push(a);
                bnd_total += 1;
            }
        }
        if bnd_total == 0 {
            break;
        }
        // Decompose balanced boundary graph into strictly simple cycles via Hierholzer
        // stack (keeping the repeated cycle vertex on top so pinched figure-8 holes never
        // orphan an edge).
        let mut loops: Vec<Vec<u32>> = Vec::new();
        let start_keys: Vec<u32> = outgoing.keys().copied().collect();
        for start in start_keys {
            while outgoing.get(&start).is_some_and(|v| !v.is_empty()) {
                let mut stack = vec![start];
                let mut pos_in_stack: HashMap<u32, usize> = HashMap::new();
                pos_in_stack.insert(start, 0);
                while let Some(&u) = stack.last() {
                    if let Some(v) = outgoing.get_mut(&u).and_then(Vec::pop) {
                        if let Some(&idx) = pos_in_stack.get(&v) {
                            let cyc: Vec<u32> = stack[idx..].to_vec();
                            for &w in &stack[idx + 1..] {
                                pos_in_stack.remove(&w);
                            }
                            stack.truncate(idx + 1);
                            loops.push(cyc);
                        } else {
                            pos_in_stack.insert(v, stack.len());
                            stack.push(v);
                        }
                    } else {
                        let w = stack.pop().unwrap();
                        pos_in_stack.remove(&w);
                        if !stack.is_empty() {
                            return None;
                        }
                    }
                }
            }
        }
        for cyc in &loops {
            if cyc.len() < 3 || cyc.len() > 24 {
                return None;
            }
            if cyc.len() > 6 {
                let mut hlo = [f32::INFINITY; 3];
                let mut hhi = [f32::NEG_INFINITY; 3];
                for &v in cyc {
                    let p = positions[v as usize];
                    for k in 0..3 {
                        hlo[k] = hlo[k].min(p[k]);
                        hhi[k] = hhi[k].max(p[k]);
                    }
                }
                let hd = sub(hhi, hlo);
                if dot(hd, hd).sqrt() > 0.05 * span {
                    return None;
                }
            }
        }
        for mut rem in loops {
            if rem.len() == 3 {
                triangles.push([rem[0], rem[1], rem[2]]);
                continue;
            }
            // Newell loop normal for consistent ear selection.
            let mut ln = [0.0_f32; 3];
            for i in 0..rem.len() {
                let p0 = positions[rem[i] as usize];
                let p1 = positions[rem[(i + 1) % rem.len()] as usize];
                ln[0] += (p0[1] - p1[1]) * (p0[2] + p1[2]);
                ln[1] += (p0[2] - p1[2]) * (p0[0] + p1[0]);
                ln[2] += (p0[0] - p1[0]) * (p0[1] + p1[1]);
            }
            let mut used_fan = false;
            while rem.len() > 3 {
                let m = rem.len();
                let mut best_aligned: Option<(usize, f32)> = None;
                let mut best_any: Option<(usize, f32)> = None;
                for i in 0..m {
                    let prev = rem[(i + m - 1) % m];
                    let curr = rem[i];
                    let next = rem[(i + 1) % m];
                    if prev == next {
                        continue;
                    }
                    let diag = [prev.min(next), prev.max(next)];
                    if existing_edges.contains(&diag) {
                        continue;
                    }
                    let pa = positions[prev as usize];
                    let pb = positions[curr as usize];
                    let pc = positions[next as usize];
                    let en = cross(sub(pb, pa), sub(pc, pa));
                    let area2 = dot(en, en);
                    if area2 <= 1e-22 {
                        continue;
                    }
                    let d1 = sub(pb, pa);
                    let d2 = sub(pc, pb);
                    let d3 = sub(pa, pc);
                    let perim = dot(d1, d1).sqrt() + dot(d2, d2).sqrt() + dot(d3, d3).sqrt();
                    if dot(en, ln) >= 0.0 {
                        if best_aligned.is_none_or(|(_, bp)| perim < bp) {
                            best_aligned = Some((i, perim));
                        }
                    } else if best_any.is_none_or(|(_, bp)| perim < bp) {
                        best_any = Some((i, perim));
                    }
                }
                if let Some((idx, _)) = best_aligned.or(best_any) {
                    let prev = rem[(idx + m - 1) % m];
                    let curr = rem[idx];
                    let next = rem[(idx + 1) % m];
                    triangles.push([prev, curr, next]);
                    existing_edges.insert([prev.min(next), prev.max(next)]);
                    rem.remove(idx);
                } else {
                    // Fallback: add one centroid vertex to guarantee zero edge collisions.
                    let mut ctr = [0.0_f32; 3];
                    for &v in &rem {
                        ctr = add(ctr, positions[v as usize]);
                    }
                    ctr = scale(ctr, 1.0 / rem.len() as f32);
                    let cid = positions.len() as u32;
                    positions.push(ctr);
                    for i in 0..rem.len() {
                        let a = rem[i];
                        let b = rem[(i + 1) % rem.len()];
                        triangles.push([a, b, cid]);
                        existing_edges.insert([a.min(cid), a.max(cid)]);
                    }
                    used_fan = true;
                    break;
                }
            }
            if !used_fan && rem.len() == 3 {
                triangles.push([rem[0], rem[1], rem[2]]);
            }
        }
    }

    // Ensure no collinear hole-cap triangle leaves a zero-area degenerate face.
    for t in &triangles {
        let [a, b, c] = t.map(|i| positions[i as usize]);
        let n = cross(sub(b, a), sub(c, a));
        if dot(n, n) == 0.0 {
            let e = sub(c, a);
            let el = dot(e, e).sqrt();
            let axis = if el > 1e-12 {
                let u = scale(e, 1.0 / el);
                let ref_v = if u[2].abs() < 0.8 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
                normalize(cross(u, ref_v))
            } else {
                [0.0, 0.0, 1.0]
            };
            positions[t[1] as usize] = add(positions[t[1] as usize], scale(axis, 3e-5));
        }
    }

    let repaired = build_clean_mesh(positions, triangles);
    let st = shape(&repaired);
    if st.closed
        && st.boundary_edges == 0
        && st.non_manifold_edges == 0
        && st.non_manifold_vertices == 0
        && st.turned_edges == 0
    {
        Some(repaired)
    } else {
        None
    }
}

/// One progressive QEM simplification stage on a repaired raw surface using
/// vertex normals + sharp-crease weights so overhang rims, scrolls, leaf caps,
/// and rock ledges keep their original crisp edges while calm faces thin.
/// `lock_mode`: 0 = none, 1 = lock vertices inside `refine_boxes`, 2 = lock vertices outside `refine_boxes`.
fn simplify_direct_stage(
    input: &Mesh,
    target_triangles: usize,
    refine_boxes: &[[Vec3; 2]],
    lock_mode: u8,
) -> Option<Mesh> {
    use meshopt::{SimplifyOptions, VertexDataAdapter};

    let original = shape(input);
    if original.triangles <= target_triangles {
        return Some(input.clone());
    }
    let places: Vec<Vec3> = input.corners.iter().map(|c| c.place).collect();
    let in_focus = |p: Vec3| {
        refine_boxes.iter().any(|[lo, hi]| {
            p[0] >= lo[0]
                && p[0] <= hi[0]
                && p[1] >= lo[1]
                && p[1] <= hi[1]
                && p[2] >= lo[2]
                && p[2] <= hi[2]
        })
    };

    // Detect sharp-bend / overhang-rim crease vertices (dihedral > 36 deg) directly on the surface.
    let mut edge_nrm: HashMap<[u32; 2], Vec<Vec3>> = HashMap::with_capacity(input.triangles.len() * 3 / 2);
    for t in &input.triangles {
        let [a, b, c] = t.map(|i| places[i as usize]);
        let n = cross(sub(b, a), sub(c, a));
        let len = dot(n, n).sqrt();
        if len <= 1e-12 {
            continue;
        }
        let un = scale(n, 1.0 / len);
        for [u, v] in [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]] {
            edge_nrm.entry([u.min(v), u.max(v)]).or_default().push(un);
        }
    }
    let mut crease_w = vec![0.0_f32; places.len()];
    for ([u, v], fns) in &edge_nrm {
        if fns.len() == 2 && dot(fns[0], fns[1]) < 0.809 {
            crease_w[*u as usize] = 1.0;
            crease_w[*v as usize] = 1.0;
        }
    }

    let mut attrs = Vec::with_capacity(places.len() * 4);
    for (i, c) in input.corners.iter().enumerate() {
        attrs.extend_from_slice(&[c.normal[0], c.normal[1], c.normal[2], crease_w[i]]);
    }
    let adapter = VertexDataAdapter::new(bytemuck::cast_slice(&places), 12, 0).ok()?;
    let longest = original.size_m.into_iter().fold(0.0_f32, f32::max).max(1e-4);
    let source: Vec<u32> = input.triangles.as_flattened().to_vec();
    let target_indices = target_triangles.max(100) * 3;
    let attr_weights = [
        0.040 * longest,
        0.040 * longest,
        0.040 * longest,
        0.045 * longest,
    ];
    let mut locks: Vec<bool> = match lock_mode {
        1 => places.iter().map(|&p| in_focus(p)).collect(),
        2 => places.iter().map(|&p| !in_focus(p)).collect(),
        _ => vec![false; places.len()],
    };
    let base_locks = locks.clone();

    // Mark vertices on clean, non-crevice surfaces (where all incident input faces
    // agree with the vertex normal) so we catch & lock any NEWLY flipped triangles
    // without stalling on pre-existing micro-crevice inversions in the raw input.
    let mut clean_vert = vec![true; places.len()];
    for t in &input.triangles {
        let [a, b, c] = t.map(|i| places[i as usize]);
        let n = cross(sub(b, a), sub(c, a));
        let nl = dot(n, n).sqrt();
        if nl <= 1e-12 {
            for &vi in t {
                clean_vert[vi as usize] = false;
            }
            continue;
        }
        let un = scale(n, 1.0 / nl);
        for &vi in t {
            if dot(un, input.corners[vi as usize].normal) < 0.25 {
                clean_vert[vi as usize] = false;
            }
        }
    }

    for attempt in 0..8 {
        if attempt == 4 {
            // Fresh retry with Regularize enabled for high-genus micro-handles (e.g. raw rock).
            locks.copy_from_slice(&base_locks);
        }
        // Prefer pure QEM (no Regularize) on attempts 0..4 for smooth curved scrolls
        // and leaves; add Regularize only on attempts 4..8 to untangle high-genus
        // micro-handles (such as raw geological rocks) without stalling simplification.
        let err_frac = match attempt {
            0..=2 => 0.020_f32,
            3..=4 => 0.045,
            _ => 0.080,
        };
        let opts = if attempt < 4 {
            SimplifyOptions::ErrorAbsolute
                | SimplifyOptions::LockBorder
                | SimplifyOptions::PreserveFolds
        } else {
            SimplifyOptions::ErrorAbsolute
                | SimplifyOptions::LockBorder
                | SimplifyOptions::PreserveFolds
                | SimplifyOptions::Regularize
        };
        let mut out_err = 0.0_f32;
        let result = meshopt::simplify_with_attributes_and_locks(
            &source,
            &adapter,
            &attrs,
            &attr_weights,
            16,
            &locks,
            target_indices,
            longest * err_frac,
            opts,
            Some(&mut out_err),
        );
        if result.len() < 12 {
            continue;
        }
        let mut edge_normals: HashMap<[u32; 2], Vec<Vec3>> = HashMap::new();
        let mut clean_tris = Vec::with_capacity(result.len() / 3);
        let mut bad_verts = Vec::new();
        let mut new_flipped_faces = 0usize;
        for tri in result.chunks_exact(3) {
            if tri[0] == tri[1] || tri[1] == tri[2] || tri[2] == tri[0] {
                bad_verts.extend_from_slice(tri);
                continue;
            }
            let [a, b, c] = [
                places[tri[0] as usize],
                places[tri[1] as usize],
                places[tri[2] as usize],
            ];
            let n = cross(sub(b, a), sub(c, a));
            let n2 = dot(n, n);
            if n2 <= 1e-22 {
                bad_verts.extend_from_slice(tri);
                continue;
            }
            let unit_n = scale(n, 1.0 / n2.sqrt());
            // Catch newly flipped faces on clean (non-crevice) regions!
            if clean_vert[tri[0] as usize]
                && clean_vert[tri[1] as usize]
                && clean_vert[tri[2] as usize]
            {
                let in_n = add(
                    add(
                        input.corners[tri[0] as usize].normal,
                        input.corners[tri[1] as usize].normal,
                    ),
                    input.corners[tri[2] as usize].normal,
                );
                let in_n2 = dot(in_n, in_n);
                if in_n2 > 1e-6 && dot(unit_n, scale(in_n, 1.0 / in_n2.sqrt())) < -0.20 {
                    new_flipped_faces += 1;
                    bad_verts.extend_from_slice(tri);
                }
            }
            for [u, v] in [[tri[0], tri[1]], [tri[1], tri[2]], [tri[2], tri[0]]] {
                edge_normals
                    .entry([u.min(v), u.max(v)])
                    .or_default()
                    .push(unit_n);
            }
            clean_tris.push([tri[0], tri[1], tri[2]]);
        }
        let mut topology_bad = false;
        let mut hairpin_edges = 0usize;
        for ([u, v], fns) in &edge_normals {
            if fns.len() != 2 {
                topology_bad = true;
                bad_verts.push(*u);
                bad_verts.push(*v);
            } else if dot(fns[0], fns[1]) < -0.92 {
                hairpin_edges += 1;
                if attempt < 3 {
                    bad_verts.push(*u);
                    bad_verts.push(*v);
                }
            }
        }
        let max_allowed_flips = if attempt >= 6 {
            (clean_tris.len() / 250).max(6)
        } else if attempt >= 4 {
            (clean_tris.len() / 500).max(4)
        } else if attempt >= 2 {
            (clean_tris.len() / 1500).max(2)
        } else {
            0
        };
        if !topology_bad
            && new_flipped_faces <= max_allowed_flips
            && (hairpin_edges == 0 || attempt >= 3)
            && !clean_tris.is_empty()
        {
            let candidate = build_clean_mesh(places.clone(), clean_tris);
            let st = shape(&candidate);
            if st.closed
                && st.boundary_edges == 0
                && st.non_manifold_edges == 0
                && st.non_manifold_vertices == 0
                && st.degenerate_faces == 0
            {
                return Some(candidate);
            }
        }
        let mut newly_locked = 0usize;
        let mut bad_set = HashSet::with_capacity(bad_verts.len());
        for v in bad_verts {
            bad_set.insert(v);
            if !locks[v as usize] {
                locks[v as usize] = true;
                newly_locked += 1;
            }
        }
        for tri in &input.triangles {
            if tri.iter().any(|v| bad_set.contains(v)) {
                for &v in tri {
                    if !locks[v as usize] {
                        locks[v as usize] = true;
                        newly_locked += 1;
                    }
                }
            }
        }
        if newly_locked == 0 && attempt >= 6 {
            break;
        }
    }
    None
}

/// Progressively simplify a repaired raw mesh down to `target_triangles` while
/// preserving crisp overhang rims, sharp bends, and optional `refine_boxes`.
fn simplify_direct_raw(
    repaired: &Mesh,
    target_triangles: usize,
    refine_boxes: &[[Vec3; 2]],
) -> Option<Mesh> {
    if target_triangles == 0 || repaired.triangles.len() <= target_triangles {
        return Some(repaired.clone());
    }
    let mut cur = repaired.clone();
    if refine_boxes.is_empty() {
        for _stage in 0..12 {
            if cur.triangles.len() <= target_triangles * 103 / 100 {
                break;
            }
            let stage_target = (cur.triangles.len() * 48 / 100).max(target_triangles);
            let next = simplify_direct_stage(&cur, stage_target, &[], 0).or_else(|| {
                let gentle = (cur.triangles.len() * 75 / 100).max(target_triangles);
                if gentle > stage_target {
                    simplify_direct_stage(&cur, gentle, &[], 0)
                } else {
                    None
                }
            });
            let Some(next) = next else {
                break;
            };
            if next.triangles.len() >= cur.triangles.len() {
                break;
            }
            cur = next;
        }
    } else {
        let in_focus = |p: Vec3| {
            refine_boxes.iter().any(|[lo, hi]| {
                p[0] >= lo[0]
                    && p[0] <= hi[0]
                    && p[1] >= lo[1]
                    && p[1] <= hi[1]
                    && p[2] >= lo[2]
                    && p[2] <= hi[2]
            })
        };
        let focus_tris = cur
            .triangles
            .iter()
            .filter(|t| {
                t.iter()
                    .any(|&i| in_focus(cur.corners[i as usize].place))
            })
            .count();
        // Pass 1: Lock refine_boxes and thin the outside region down first so the
        // focus region keeps maximum smooth detail (e.g. cat ears keep 100% raw outline!).
        let outside_budget = if focus_tris <= target_triangles * 65 / 100 {
            target_triangles.saturating_sub(focus_tris).max(target_triangles / 4)
        } else {
            (target_triangles * 35 / 100).max(200)
        };
        let pass1_target = focus_tris + outside_budget;
        for _stage in 0..12 {
            if cur.triangles.len() <= pass1_target * 103 / 100 {
                break;
            }
            let stage_target = (cur.triangles.len() * 48 / 100).max(pass1_target);
            let next = simplify_direct_stage(&cur, stage_target, refine_boxes, 1).or_else(|| {
                let gentle = (cur.triangles.len() * 75 / 100).max(pass1_target);
                if gentle > stage_target {
                    simplify_direct_stage(&cur, gentle, refine_boxes, 1)
                } else {
                    None
                }
            });
            let Some(next) = next else {
                break;
            };
            if next.triangles.len() >= cur.triangles.len() {
                break;
            }
            cur = next;
        }
        // Pass 2: Only if focus_tris alone was large enough that total still exceeds
        // target_triangles, lock the thinned outside and trim inside to exact target_triangles.
        for _stage in 0..8 {
            if cur.triangles.len() <= target_triangles * 103 / 100 {
                break;
            }
            let stage_target = (cur.triangles.len() * 48 / 100).max(target_triangles);
            let next = simplify_direct_stage(&cur, stage_target, refine_boxes, 2).or_else(|| {
                let gentle = (cur.triangles.len() * 75 / 100).max(target_triangles);
                if gentle > stage_target {
                    simplify_direct_stage(&cur, gentle, refine_boxes, 2)
                } else {
                    None
                }
            });
            let Some(next) = next else {
                break;
            };
            if next.triangles.len() >= cur.triangles.len() {
                break;
            }
            cur = next;
        }
    }
    // Eliminate high-valence stars across smooth/calm surfaces while protecting
    // >56-degree sharp overhang rims and architectural creases (min dot = 0.56).
    let pos: Vec<Vec3> = cur.corners.iter().map(|c| c.place).collect();
    let mut tris = cur.triangles.clone();
    reduce_high_valence_stars(&pos, &mut tris, 0.56);
    let polished = mesh_from_pos_tris(pos, tris);
    let st = shape(&polished);
    if st.closed
        && st.boundary_edges == 0
        && st.non_manifold_edges == 0
        && st.non_manifold_vertices == 0
    {
        Some(polished)
    } else {
        Some(cur)
    }
}

/// Re-surface a messy or non-manifold heavy mesh into a strictly closed,
/// manifold, star-free surface near `target_triangles`, then project vertices
/// back onto the heavy source surface for sub-millimetre fidelity.
pub fn clean_heavy(
    heavy: &Mesh,
    target_triangles: usize,
    initial_resolution: usize,
    height_m: Option<f32>,
) -> Result<(Mesh, CleanHeavyReport), Error> {
    clean_heavy_refined(heavy, target_triangles, initial_resolution, height_m, &[])
}

/// Like [`clean_heavy`], plus optional 3D bounding boxes (`[lo, hi]` in metres,
/// post-scaling) where triangles receive watertight 1-to-4 local subdivision
/// (with 1-to-2 / 1-to-3 transition faces on borders) before projecting back
/// onto the heavy surface so high-detail features (head, ears, paws) stay sharp.
pub fn clean_heavy_refined(
    heavy: &Mesh,
    target_triangles: usize,
    initial_resolution: usize,
    height_m: Option<f32>,
    refine_boxes: &[[Vec3; 2]],
) -> Result<(Mesh, CleanHeavyReport), Error> {
    let mut src = heavy.clone();
    if let Some(target_h) = height_m {
        if !target_h.is_finite() || target_h <= 0.0 {
            return Err(refused("height_m must be positive", "pass a positive --height-m"));
        }
        let sz = src.size();
        let cur_h = sz[2].max(1e-6);
        let s = target_h / cur_h;
        let mid = src.middle();
        let z_min = src.bounds[0][2];
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for c in &mut src.corners {
            c.place = [
                (c.place[0] - mid[0]) * s,
                (c.place[1] - mid[1]) * s,
                (c.place[2] - z_min) * s,
            ];
            for k in 0..3 {
                lo[k] = lo[k].min(c.place[k]);
                hi[k] = hi[k].max(c.place[k]);
            }
        }
        src.bounds = [lo, hi];
    }

    let tree = TriMesh::new(
        src.corners
            .iter()
            .map(|c| Vector::from_array(c.place))
            .collect(),
        src.triangles.clone(),
    )
    .map_err(|e| refused(format!("could not index heavy mesh: {e}"), "check the heavy GLB"))?;

    // Way A (direct): weld, drop loose specks, prune local non-manifold fins, fill only
    // small holes locally, and simplify the repaired raw surface directly with normal +
    // sharp-bend QEM (zero voxel shell -> zero saw-tooth overhangs).
    // When explicit `--refine-box` local 1-to-4 subdivision is requested (e.g. smooth
    // deformable living skin with extra ear/head detail), use the watertight voxel
    // shell + conforming 1-to-4 subdivision path below.
    if refine_boxes.is_empty()
        && let Some(repaired) = repair_direct(&src)
    {
        let direct_mesh = if target_triangles >= 400 && repaired.triangles.len() > target_triangles {
            simplify_direct_raw(&repaired, target_triangles, refine_boxes).unwrap_or(repaired)
        } else if !refine_boxes.is_empty() && target_triangles >= 400 {
            let (pos, mut tris) = subdivide_in_boxes(
                repaired.corners.iter().map(|c| c.place).collect(),
                &repaired.triangles,
                refine_boxes,
            );
            reduce_high_valence_stars(&pos, &mut tris, 0.82);
            mesh_from_pos_tris(pos, tris)
        } else {
            repaired
        };
        let chk = shape(&direct_mesh);
        if chk.closed
            && chk.boundary_edges == 0
            && chk.non_manifold_edges == 0
            && chk.non_manifold_vertices == 0
        {
            let errs: Vec<f32> = direct_mesh
                .corners
                .par_iter()
                .map(|c| {
                    let p = Vector::from_array(c.place);
                    p.distance(tree.project_local_point(p, false).point) * 1000.0
                })
                .collect();
            let max_error_mm = errs.iter().copied().fold(0.0_f32, f32::max);
            let mean_error_mm = errs.iter().sum::<f32>() / errs.len().max(1) as f32;
            return Ok((
                direct_mesh,
                CleanHeavyReport {
                    method: "direct".into(),
                    input_triangles: heavy.triangles.len(),
                    output_triangles: chk.triangles,
                    grid: [0, 0, 0],
                    voxel_mm: 0.0,
                    closed: chk.closed,
                    max_error_mm,
                    mean_error_mm,
                },
            ));
        }
    }

    // Fallback (only for genuinely open shells or multi-component unions): closed voxel shell.
    let build_from_grid = |res: usize| -> (Mesh, [usize; 3], f32) {
        let mut grid = VoxelGrid::new(src.bounds, res);
        let [nx, ny, nz] = grid.dims;
        let shell_r = 0.65 * grid.step;
        // 1. Exact unsigned distance on all voxels (immune to flipped faces or non-manifold edges).
        let unsigned: Vec<f32> = (0..nz)
            .into_par_iter()
            .flat_map_iter(|z| {
                let mut slice = Vec::with_capacity(nx * ny);
                for y in 0..ny {
                    for x in 0..nx {
                        let p = Vector::from_array(grid.pos(x, y, z));
                        let proj = tree.project_local_point(p, false);
                        slice.push(p.distance(proj.point));
                    }
                }
                slice
            })
            .collect();
        // 2. Flood-fill exterior from grid borders through all non-shell voxels.
        let total = nx * ny * nz;
        let mut outside = vec![false; total];
        let mut q = VecDeque::new();
        let mut try_seed = |x: usize, y: usize, z: usize| {
            let i = (z * ny + y) * nx + x;
            if !outside[i] && unsigned[i] > shell_r {
                outside[i] = true;
                q.push_back((x, y, z));
            }
        };
        for z in 0..nz {
            for y in 0..ny {
                try_seed(0, y, z);
                try_seed(nx - 1, y, z);
            }
            for x in 0..nx {
                try_seed(x, 0, z);
                try_seed(x, ny - 1, z);
            }
        }
        for y in 0..ny {
            for x in 0..nx {
                try_seed(x, y, 0);
                try_seed(x, y, nz - 1);
            }
        }
        while let Some((x, y, z)) = q.pop_front() {
            for (nx_, ny_, nz_) in [
                (x.wrapping_sub(1), y, z),
                (x + 1, y, z),
                (x, y.wrapping_sub(1), z),
                (x, y + 1, z),
                (x, y, z.wrapping_sub(1)),
                (x, y, z + 1),
            ] {
                if nx_ < nx && ny_ < ny && nz_ < nz {
                    let ni = (nz_ * ny + ny_) * nx + nx_;
                    if !outside[ni] && unsigned[ni] > shell_r {
                        outside[ni] = true;
                        q.push_back((nx_, ny_, nz_));
                    }
                }
            }
        }
        // 3. Continuous signed distance (offset outward by shell_r so even thin ears/leaves stay closed).
        grid.values = unsigned
            .iter()
            .zip(&outside)
            .map(|(&d, &out)| {
                if out {
                    d - shell_r
                } else if d <= shell_r {
                    d - shell_r
                } else {
                    -d - shell_r
                }
            })
            .collect();
        grid.enforce_positive_border();
        grid.gaussian_smooth(1);
        grid.resolve_checkerboards();
        let mut raw = surface_nets(&grid);
        for _retry in 0..2 {
            let st = shape(&raw);
            if st.closed && st.non_manifold_edges == 0 && st.boundary_edges == 0 {
                break;
            }
            grid.gaussian_smooth(1);
            grid.resolve_checkerboards();
            raw = surface_nets(&grid);
        }
        (raw, grid.dims, grid.step)
    };

    let (mut chosen, mut grid_dims, mut voxel_step) = build_from_grid(initial_resolution);
    let mut cur_res = initial_resolution;
    let use_qem_simplify =
        refine_boxes.is_empty() && target_triangles >= 800 && chosen.triangles.len() > target_triangles * 115 / 100;
    if target_triangles >= 800 && !use_qem_simplify {
        for _step in 0..2 {
            let cur_tris = chosen.triangles.len();
            if cur_tris == 0 {
                break;
            }
            let ratio = (target_triangles as f32 / cur_tris as f32).sqrt();
            if (0.86..=1.14).contains(&ratio) {
                break;
            }
            let adapted = ((cur_res as f32 * ratio).round() as usize).clamp(36, 260);
            if adapted == cur_res {
                break;
            }
            let (m2, d2, s2) = build_from_grid(adapted);
            if shape(&m2).closed {
                chosen = m2;
                grid_dims = d2;
                voxel_step = s2;
                cur_res = adapted;
            } else {
                break;
            }
        }
    }

    // Optional watertight local subdivision inside refine_boxes (2x edge density, 0 T-junctions).
    let (mut pos, mut tris) = if refine_boxes.is_empty() {
        (
            chosen.corners.iter().map(|c| c.place).collect::<Vec<Vec3>>(),
            chosen.triangles.clone(),
        )
    } else {
        subdivide_in_boxes(
            chosen.corners.iter().map(|c| c.place).collect(),
            &chosen.triangles,
            refine_boxes,
        )
    };
    if !refine_boxes.is_empty() {
        reduce_high_valence_stars(&pos, &mut tris, 0.35);
    }

    // Project vertices cleanly back onto the exact heavy TriMesh surface,
    // checking normal agreement so vertices never leap sideways across undercut gaps
    // (preventing saw-tooth zigzags on carved scrolls/leaves) and clamping moves cleanly.
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); pos.len()];
    for t in &tris {
        for [a, b] in [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]] {
            adj[a as usize].push(b);
            adj[b as usize].push(a);
        }
    }
    for list in &mut adj {
        list.sort_unstable();
        list.dedup();
    }
    let max_snap = 0.65 * voxel_step;
    for pass in 0..4 {
        // Recompute vertex normals for normal-consistent projection.
        let mut v_nrm = vec![[0.0_f32; 3]; pos.len()];
        for t in &tris {
            let [a, b, c] = t.map(|i| pos[i as usize]);
            let fnrm = cross(sub(b, a), sub(c, a));
            for &i in t {
                v_nrm[i as usize] = add(v_nrm[i as usize], fnrm);
            }
        }
        pos.par_iter_mut().enumerate().for_each(|(vi, p)| {
            let v = Vector::from_array(*p);
            let (proj, (face, loc)) = tree.project_local_point_and_get_location(v, false);
            let sn = v_nrm[vi];
            if dot(sn, sn) > 1e-18 {
                let sn_u = normalize(sn);
                let hc = src.triangles[face as usize].map(|i| src.corners[i as usize]);
                let w = loc.barycentric_coordinates().unwrap_or([1.0, 0.0, 0.0]);
                let hn = std::array::from_fn::<_, 3, _>(|k| {
                    hc[0].normal[k] * w[0] + hc[1].normal[k] * w[1] + hc[2].normal[k] * w[2]
                });
                if dot(hn, hn) > 1e-12 && dot(normalize(hn), sn_u) < -0.10 {
                    return;
                }
            }
            let delta = sub(proj.point.to_array(), *p);
            let len = dot(delta, delta).sqrt();
            if len > 1e-6 {
                let step_len = len.min(max_snap);
                *p = add(*p, scale(delta, step_len / len));
            }
        });
        if pass < 3 {
            let prev = pos.clone();
            for i in 0..pos.len() {
                let nbrs = &adj[i];
                if nbrs.is_empty() {
                    continue;
                }
                let mut avg = [0.0_f32; 3];
                for &j in nbrs {
                    avg = add(avg, prev[j as usize]);
                }
                let lap = sub(scale(avg, 1.0 / nbrs.len() as f32), prev[i]);
                pos[i] = add(prev[i], scale(lap, 0.20));
            }
        }
    }
    let clean_raw = mesh_from_pos_tris(pos, tris);
    let smoothed = taubin_smooth(&clean_raw, 1, 0.18, -0.19);
    let clean = if use_qem_simplify {
        simplify_direct_raw(&smoothed, target_triangles, refine_boxes).unwrap_or(smoothed)
    } else {
        smoothed
    };

    let errs: Vec<f32> = clean
        .corners
        .par_iter()
        .map(|c| {
            let p = Vector::from_array(c.place);
            p.distance(tree.project_local_point(p, false).point) * 1000.0
        })
        .collect();
    let max_error_mm = errs.iter().copied().fold(0.0_f32, f32::max);
    let mean_error_mm = errs.iter().sum::<f32>() / errs.len().max(1) as f32;
    let chk = shape(&clean);

    Ok((
        clean,
        CleanHeavyReport {
            method: "voxel".into(),
            input_triangles: heavy.triangles.len(),
            output_triangles: chk.triangles,
            grid: grid_dims,
            voxel_mm: voxel_step * 1000.0,
            closed: chk.closed,
            max_error_mm,
            mean_error_mm,
        },
    ))
}

/// Watertight 1-to-4 local triangle subdivision inside `boxes` with exact 1-to-2
/// and 1-to-3 conforming border transitions (zero T-junctions, preserves 2-manifold).
fn subdivide_in_boxes(
    mut pos: Vec<Vec3>,
    triangles: &[[u32; 3]],
    boxes: &[[Vec3; 2]],
) -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let in_any = |p: Vec3| {
        boxes.iter().any(|[lo, hi]| {
            p[0] >= lo[0]
                && p[0] <= hi[0]
                && p[1] >= lo[1]
                && p[1] <= hi[1]
                && p[2] >= lo[2]
                && p[2] <= hi[2]
        })
    };
    let mut edge_mid: HashMap<[u32; 2], u32> = HashMap::new();
    for &[a, b, c] in triangles {
        let cent = scale(add(add(pos[a as usize], pos[b as usize]), pos[c as usize]), 1.0 / 3.0);
        if in_any(cent) || in_any(pos[a as usize]) || in_any(pos[b as usize]) || in_any(pos[c as usize]) {
            for [u, v] in [[a, b], [b, c], [c, a]] {
                let key = [u.min(v), u.max(v)];
                edge_mid.entry(key).or_insert_with(|| {
                    let mid = scale(add(pos[u as usize], pos[v as usize]), 0.5);
                    let id = pos.len() as u32;
                    pos.push(mid);
                    id
                });
            }
        }
    }
    if edge_mid.is_empty() {
        return (pos, triangles.to_vec());
    }
    let get_mid = |u: u32, v: u32| edge_mid.get(&[u.min(v), u.max(v)]).copied();
    let mut out = Vec::with_capacity(triangles.len() + edge_mid.len() * 2);
    for &[a, b, c] in triangles {
        let m0 = get_mid(a, b);
        let m1 = get_mid(b, c);
        let m2 = get_mid(c, a);
        match (m0, m1, m2) {
            (None, None, None) => out.push([a, b, c]),
            (Some(mab), Some(mbc), Some(mca)) => {
                out.push([a, mab, mca]);
                out.push([mab, b, mbc]);
                out.push([mca, mbc, c]);
                out.push([mab, mbc, mca]);
            }
            (Some(m), None, None) => {
                out.push([a, m, c]);
                out.push([m, b, c]);
            }
            (None, Some(m), None) => {
                out.push([b, m, a]);
                out.push([m, c, a]);
            }
            (None, None, Some(m)) => {
                out.push([c, m, b]);
                out.push([m, a, b]);
            }
            // Two split edges: rotate so the unsplit edge is (q1, q2), split apex + shorter quad diag.
            (Some(m01), None, Some(m20)) => emit_two_split(&pos, &mut out, a, b, c, m01, m20),
            (Some(m01), Some(m12), None) => emit_two_split(&pos, &mut out, b, c, a, m12, m01),
            (None, Some(m12), Some(m20)) => emit_two_split(&pos, &mut out, c, a, b, m20, m12),
        }
    }
    (pos, out)
}

fn emit_two_split(
    pos: &[Vec3],
    out: &mut Vec<[u32; 3]>,
    apex: u32,
    v1: u32,
    v2: u32,
    m_apex_v1: u32,
    m_v2_apex: u32,
) {
    out.push([apex, m_apex_v1, m_v2_apex]);
    let d1 = sub(pos[m_apex_v1 as usize], pos[v2 as usize]);
    let d2 = sub(pos[v1 as usize], pos[m_v2_apex as usize]);
    if dot(d1, d1) <= dot(d2, d2) {
        out.push([m_apex_v1, v1, v2]);
        out.push([m_apex_v1, v2, m_v2_apex]);
    } else {
        out.push([m_apex_v1, v1, m_v2_apex]);
        out.push([v1, v2, m_v2_apex]);
    }
}

/// Flip interior diagonals adjacent to high-valence (> 8) transition vertices so
/// local refine-box borders stay star-free while preserving closed 2-manifold topology.
fn reduce_high_valence_stars(pos: &[Vec3], tris: &mut [[u32; 3]], min_normal_dot: f32) {
    for _pass in 0..4 {
        let mut deg = vec![0usize; pos.len()];
        let mut edge_map: HashMap<[u32; 2], Vec<usize>> = HashMap::new();
        for (fi, t) in tris.iter().enumerate() {
            for &v in t {
                deg[v as usize] += 1;
            }
            for [a, b] in [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]] {
                edge_map.entry([a.min(b), a.max(b)]).or_default().push(fi);
            }
        }
        let mut flipped = 0usize;
        let mut touched = vec![false; tris.len()];
        for (&[u, v], faces) in &edge_map {
            if faces.len() != 2 || deg[u as usize] <= 8 && deg[v as usize] <= 8 {
                continue;
            }
            let (f0, f1) = (faces[0], faces[1]);
            if touched[f0] || touched[f1] {
                continue;
            }
            let t0 = tris[f0];
            let t1 = tris[f1];
            // Find oriented edge (a -> b) in t0 and opposite vertices c0, c1.
            let Some((a, b, c0)) = (0..3).find_map(|k| {
                let x = t0[k];
                let y = t0[(k + 1) % 3];
                let z = t0[(k + 2) % 3];
                ((x == u && y == v) || (x == v && y == u)).then_some((x, y, z))
            }) else {
                continue;
            };
            let Some(&c1) = t1.iter().find(|&&w| w != a && w != b) else {
                continue;
            };
            if c0 == c1 || edge_map.contains_key(&[c0.min(c1), c0.max(c1)]) {
                continue;
            }
            let before_max = deg[a as usize].max(deg[b as usize]);
            let after_max = (deg[c0 as usize] + 1).max(deg[c1 as usize] + 1);
            if after_max >= before_max {
                continue;
            }
            // Check geometric fold safety (flipped face normals must agree with original normals).
            let n0 = cross(sub(pos[b as usize], pos[a as usize]), sub(pos[c0 as usize], pos[a as usize]));
            let n1 = cross(sub(pos[a as usize], pos[b as usize]), sub(pos[c1 as usize], pos[b as usize]));
            let nf0 = cross(sub(pos[c1 as usize], pos[a as usize]), sub(pos[c0 as usize], pos[a as usize]));
            let nf1 = cross(sub(pos[b as usize], pos[c1 as usize]), sub(pos[c0 as usize], pos[c1 as usize]));
            if dot(nf0, nf0) < 1e-18 || dot(nf1, nf1) < 1e-18 {
                continue;
            }
            if dot(normalize(nf0), normalize(n0)) < min_normal_dot
                || dot(normalize(nf1), normalize(n1)) < min_normal_dot
            {
                continue;
            }
            tris[f0] = [a, c1, c0];
            tris[f1] = [c1, b, c0];
            deg[a as usize] -= 1;
            deg[b as usize] -= 1;
            deg[c0 as usize] += 1;
            deg[c1 as usize] += 1;
            touched[f0] = true;
            touched[f1] = true;
            flipped += 1;
        }
        if flipped == 0 {
            break;
        }
    }
}
