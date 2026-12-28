//! General panelled spherical polyhedron primitive (`Primitive::Ball`) with domed panels,
//! rounded sunk seams, even zero-star triangulation, per-panel planar UV islands,
//! two-material panel assignment, and analytical leather/stitch map baking.

use crate::maps::{EMPTY, add_picture, atlas_texels, byte, corners, encode, gutter, normal, place, tangent};
use crate::{png, refused, save};
use rayon::prelude::*;
use rendom_core::Error;
use rendom_core::math::{Vec3, add, cross, dot, normalize, scale, sub};
use rendom_mesh::{Material, Mesh};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f32::consts::{FRAC_PI_2, PI};
use std::fmt::Write as _;
use std::path::Path;

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BallPolyhedron {
    /// Classic 32-panel football (12 pentagons, 20 hexagons).
    #[default]
    TruncatedIcosahedron,
    /// 6 square panels.
    Cube,
    /// 12 pentagonal panels.
    Dodecahedron,
    /// Subdivided icosahedron (20 * frequency^2 triangular panels).
    Geodesic,
}

/// Parameters controlling panelled ball generation.
#[derive(Clone, Copy, Debug)]
pub struct BallParams {
    pub radius_m: f32,
    pub polyhedron: BallPolyhedron,
    pub subdivisions: u32,
    pub seam_width_mm: f32,
    pub seam_depth_mm: f32,
    pub dome_mm: f32,
    pub frequency: u32,
    pub primary_material: u32,
    pub alt_material: Option<u32>,
}

/// Output of `build_ball`: welded positions, edge weights, triangles, and per-panel UV charts
/// tagged with their material ID.
pub(crate) struct BuiltBall {
    pub positions: Vec<Vec3>,
    pub edge_weight: Vec<f32>,
    pub tris: Vec<[u32; 3]>,
    pub charts: Vec<(Option<u32>, Vec<[(u32, [f32; 2]); 3]>)>,
}

struct PolyFace {
    verts: Vec<usize>,
    is_alt: bool,
}

struct Polyhedron {
    /// Unit-sphere vertices.
    verts: Vec<Vec3>,
    /// CCW faces viewed from outside.
    faces: Vec<PolyFace>,
}

fn unit(v: Vec3) -> Vec3 {
    let l = dot(v, v).sqrt();
    if l > 1e-12 {
        scale(v, 1.0 / l)
    } else {
        [0.0, 0.0, 1.0]
    }
}

fn vlen(v: Vec3) -> f32 {
    dot(v, v).sqrt()
}

/// Build unit-sphere regular icosahedron (12 vertices, 20 CCW triangular faces).
fn make_icosahedron() -> (Vec<Vec3>, Vec<[usize; 3]>) {
    let phi = 0.5 * (1.0 + 5.0_f32.sqrt());
    let raw: [Vec3; 12] = [
        [0.0, -1.0, -phi],
        [0.0, -1.0, phi],
        [0.0, 1.0, -phi],
        [0.0, 1.0, phi],
        [-1.0, -phi, 0.0],
        [-1.0, phi, 0.0],
        [1.0, -phi, 0.0],
        [1.0, phi, 0.0],
        [-phi, 0.0, -1.0],
        [phi, 0.0, -1.0],
        [-phi, 0.0, 1.0],
        [phi, 0.0, 1.0],
    ];
    let verts: Vec<Vec3> = raw.into_iter().map(unit).collect();
    // Exact edge length of unit icosahedron is 2 / sqrt(phi * sqrt(5)) ≈ 1.0514622.
    let edge_tol = 1.15;
    let mut faces = Vec::with_capacity(20);
    for i in 0..12 {
        for j in (i + 1)..12 {
            if vlen(sub(verts[i], verts[j])) > edge_tol {
                continue;
            }
            for k in (j + 1)..12 {
                if vlen(sub(verts[i], verts[k])) <= edge_tol
                    && vlen(sub(verts[j], verts[k])) <= edge_tol
                {
                    let c = add(add(verts[i], verts[j]), verts[k]);
                    let n = cross(sub(verts[j], verts[i]), sub(verts[k], verts[i]));
                    if dot(n, c) >= 0.0 {
                        faces.push([i, j, k]);
                    } else {
                        faces.push([i, k, j]);
                    }
                }
            }
        }
    }
    debug_assert_eq!(faces.len(), 20);
    (verts, faces)
}

fn sort_ccw_around(axis: Vec3, items: &mut [(usize, Vec3)]) {
    let up = unit(axis);
    let ref_v = if up[2].abs() < 0.85 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let tx = unit(cross(ref_v, up));
    let ty = cross(up, tx);
    items.sort_by(|a, b| {
        let ang_a = dot(a.1, ty).atan2(dot(a.1, tx));
        let ang_b = dot(b.1, ty).atan2(dot(b.1, tx));
        ang_a.total_cmp(&ang_b)
    });
}

fn build_polyhedron(kind: BallPolyhedron, frequency: u32) -> Polyhedron {
    match kind {
        BallPolyhedron::Cube => {
            let s = 1.0 / 3.0_f32.sqrt();
            let verts = vec![
                [-s, -s, -s], // 0
                [s, -s, -s],  // 1
                [s, s, -s],   // 2
                [-s, s, -s],  // 3
                [-s, -s, s],  // 4
                [s, -s, s],   // 5
                [s, s, s],    // 6
                [-s, s, s],   // 7
            ];
            let face_idx = [
                (vec![4, 5, 6, 7], false), // +Z
                (vec![0, 3, 2, 1], false), // -Z
                (vec![1, 2, 6, 5], true),  // +X
                (vec![0, 4, 7, 3], true),  // -X
                (vec![3, 7, 6, 2], false), // +Y
                (vec![0, 1, 5, 4], false), // -Y
            ];
            let faces = face_idx
                .into_iter()
                .map(|(verts, is_alt)| PolyFace { verts, is_alt })
                .collect();
            Polyhedron { verts, faces }
        }
        BallPolyhedron::Dodecahedron => {
            let (ico_v, ico_f) = make_icosahedron();
            let verts: Vec<Vec3> = ico_f
                .iter()
                .map(|&[a, b, c]| unit(add(add(ico_v[a], ico_v[b]), ico_v[c])))
                .collect();
            let mut faces = Vec::with_capacity(12);
            for (vi, &axis) in ico_v.iter().enumerate() {
                let mut ring: Vec<(usize, Vec3)> = ico_f
                    .iter()
                    .enumerate()
                    .filter(|(_, f)| f.contains(&vi))
                    .map(|(fi, _)| (fi, verts[fi]))
                    .collect();
                sort_ccw_around(axis, &mut ring);
                faces.push(PolyFace {
                    verts: ring.into_iter().map(|(fi, _)| fi).collect(),
                    is_alt: vi % 2 == 1,
                });
            }
            Polyhedron { verts, faces }
        }
        BallPolyhedron::TruncatedIcosahedron => {
            let (ico_v, ico_f) = make_icosahedron();
            let mut verts: Vec<Vec3> = Vec::with_capacity(60);
            let mut half_edge: HashMap<(usize, usize), usize> = HashMap::with_capacity(60);
            let mut get_he = |u: usize, v: usize| -> usize {
                *half_edge.entry((u, v)).or_insert_with(|| {
                    let id = verts.len();
                    verts.push(unit(add(scale(ico_v[u], 2.0 / 3.0), scale(ico_v[v], 1.0 / 3.0))));
                    id
                })
            };
            // Populate all 60 half-edges from the 20 icosahedron faces.
            let mut faces = Vec::with_capacity(32);
            // 20 hexagons (white / primary material).
            for &[a, b, c] in &ico_f {
                let hex = vec![
                    get_he(a, b),
                    get_he(b, a),
                    get_he(b, c),
                    get_he(c, b),
                    get_he(c, a),
                    get_he(a, c),
                ];
                faces.push(PolyFace {
                    verts: hex,
                    is_alt: false,
                });
            }
            // 12 pentagons (black / alt material).
            for (u, &axis) in ico_v.iter().enumerate() {
                let mut ring: Vec<(usize, Vec3)> = half_edge
                    .iter()
                    .filter(|&(&(hu, _), _)| hu == u)
                    .map(|(_, &vid)| (vid, verts[vid]))
                    .collect();
                sort_ccw_around(axis, &mut ring);
                faces.push(PolyFace {
                    verts: ring.into_iter().map(|(vid, _)| vid).collect(),
                    is_alt: true,
                });
            }
            Polyhedron { verts, faces }
        }
        BallPolyhedron::Geodesic => {
            let f = frequency.clamp(1, 5) as usize;
            let (ico_v, ico_f) = make_icosahedron();
            let mut verts: Vec<Vec3> = Vec::new();
            let mut vmap: HashMap<[i32; 3], usize> = HashMap::new();
            let mut intern = |p: Vec3| -> usize {
                let u = unit(p);
                let key = u.map(|c| (c * 100_000.0).round() as i32);
                *vmap.entry(key).or_insert_with(|| {
                    let id = verts.len();
                    verts.push(u);
                    id
                })
            };
            let mut faces = Vec::with_capacity(20 * f * f);
            for &[ia, ib, ic] in &ico_f {
                let va = ico_v[ia];
                let vb = ico_v[ib];
                let vc = ico_v[ic];
                let mut grid: Vec<Vec<usize>> = Vec::with_capacity(f + 1);
                for row in 0..=f {
                    let mut r = Vec::with_capacity(f - row + 1);
                    for col in 0..=(f - row) {
                        let w_c = row as f32 / f as f32;
                        let w_b = col as f32 / f as f32;
                        let w_a = 1.0 - w_b - w_c;
                        let p = add(add(scale(va, w_a), scale(vb, w_b)), scale(vc, w_c));
                        r.push(intern(p));
                    }
                    grid.push(r);
                }
                for row in 0..f {
                    let cols = f - row;
                    for col in 0..cols {
                        let a = grid[row][col];
                        let b = grid[row][col + 1];
                        let c = grid[row + 1][col];
                        faces.push(PolyFace {
                            verts: vec![a, b, c],
                            is_alt: false,
                        });
                        if col + 1 < cols {
                            let d = grid[row + 1][col + 1];
                            faces.push(PolyFace {
                                verts: vec![b, d, c],
                                is_alt: true,
                            });
                        }
                    }
                }
            }
            Polyhedron { verts, faces }
        }
    }
}

/// Precomputed spherical panel geometry for exact boundary distance evaluation.
struct PanelGeometry {
    center: Vec3,
    /// Inward-pointing unit normals of each great-circle boundary edge.
    edge_normals: Vec<Vec3>,
    /// Start/end unit vectors of each boundary edge (for stitch spacing along the seam).
    edge_ends: Vec<(Vec3, Vec3)>,
    /// Smooth-min distance at the panel center (metres).
    center_d: f32,
    is_alt: bool,
}

impl PanelGeometry {
    fn from_face(poly: &Polyhedron, face: &PolyFace, radius_m: f32) -> Self {
        let mut sum = [0.0; 3];
        for &vi in &face.verts {
            sum = add(sum, poly.verts[vi]);
        }
        let center = unit(sum);
        let k = face.verts.len();
        let mut edge_normals = Vec::with_capacity(k);
        let mut edge_ends = Vec::with_capacity(k);
        for i in 0..k {
            let a = poly.verts[face.verts[i]];
            let b = poly.verts[face.verts[(i + 1) % k]];
            let n = unit(cross(a, b));
            edge_normals.push(n);
            edge_ends.push((a, b));
        }
        let mut pg = Self {
            center,
            edge_normals,
            edge_ends,
            center_d: 1.0,
            is_alt: face.is_alt,
        };
        pg.center_d = pg.smooth_edge_distance(center, radius_m).max(1e-5);
        pg
    }

    /// Signed minimum dot product with all inward edge normals (positive strictly inside panel,
    /// negative outside). Used for exact panel ownership even when panels have unequal radii
    /// (e.g. pentagons vs hexagons on a truncated icosahedron).
    fn min_signed_edge_dot(&self, dir: Vec3) -> f32 {
        self.edge_normals
            .iter()
            .map(|&n| dot(dir, n))
            .fold(f32::INFINITY, f32::min)
    }

    /// Exact smooth spherical distance (metres) from unit direction `dir` to the panel seam.
    /// Zero along every edge and corner, smooth near corners.
    fn smooth_edge_distance(&self, dir: Vec3, radius_m: f32) -> f32 {
        const P: f32 = 6.0;
        let mut inv_sum = 0.0_f32;
        for &n in &self.edge_normals {
            let d = radius_m * dot(dir, n).clamp(0.0, 1.0).asin();
            if d <= 1e-6 {
                return 0.0;
            }
            inv_sum += d.powf(-P);
        }
        inv_sum.powf(-1.0 / P)
    }

    /// Distance to nearest edge and arc length along that edge (both in metres).
    fn nearest_edge_coords(&self, dir: Vec3, radius_m: f32) -> (f32, f32, f32) {
        let mut best_d = f32::INFINITY;
        let mut best_s = 0.0_f32;
        let mut best_len = 0.0_f32;
        for (i, &n) in self.edge_normals.iter().enumerate() {
            let d = radius_m * dot(dir, n).clamp(0.0, 1.0).asin();
            if d < best_d {
                best_d = d;
                let (a, b) = self.edge_ends[i];
                // Project dir onto the great-circle plane of (a, b).
                let proj = unit(sub(dir, scale(n, dot(dir, n))));
                let edge_dir = unit(sub(b, scale(a, dot(a, b))));
                let ang = dot(proj, edge_dir).atan2(dot(proj, a)).max(0.0);
                let total_ang = dot(a, b).clamp(-1.0, 1.0).acos();
                best_s = radius_m * ang.min(total_ang);
                best_len = radius_m * total_ang;
            }
        }
        (best_d, best_s, best_len)
    }
}

/// Radial height profile at unit direction `dir` inside `panel`.
/// Keeps the outer dome peak right at `params.radius_m`.
fn panel_radius(dir: Vec3, panel: &PanelGeometry, params: &BallParams) -> (f32, f32) {
    let r_outer = params.radius_m;
    let dome_m = (params.dome_mm.max(0.0) * 0.001).min(r_outer * 0.12);
    let depth_m = (params.seam_depth_mm.max(0.0) * 0.001).min(r_outer * 0.08);
    let width_m = (params.seam_width_mm.max(0.5) * 0.001).min(panel.center_d * 0.85);

    let d = panel.smooth_edge_distance(dir, r_outer);
    let u = (d / width_m.max(1e-5)).clamp(0.0, 1.0);
    // Smooth quarter-sine roll-over lip into the sunk seam: zero slope at u=1, gentle controlled slope at u=0.
    let seam_drop = depth_m * (1.0 - (u * FRAC_PI_2).sin());

    // Smoothstep dome puff: zero slope at seam (s=0) AND zero slope at center (s=1).
    let s = (d / panel.center_d).clamp(0.0, 1.0);
    let dome_lift = dome_m * s * s * (3.0 - 2.0 * s);

    let r_base = r_outer - dome_m;
    let radius = (r_base + dome_lift - seam_drop).max(r_outer * 0.5);
    let ew = if u < 0.85 { 0.85 * (1.0 - u) } else { 0.0 };
    (radius, ew)
}

/// Graded 1D station positions `0 = t[0] < ... < t[m] = 1` that concentrate slight resolution
/// near the rounded seam lip while keeping aspect ratios <= 2.0 (all triangle angles > 20 deg).
fn quad_stations(m: usize) -> Vec<f32> {
    match m {
        1 => vec![0.0, 1.0],
        2 => vec![0.0, 0.56, 1.0],
        3 => vec![0.0, 0.37, 0.72, 1.0],
        4 => vec![0.0, 0.28, 0.56, 0.81, 1.0],
        5 => vec![0.0, 0.24, 0.48, 0.70, 0.87, 1.0],
        _ => (0..=m)
            .map(|i| {
                let x = i as f32 / m as f32;
                // Mild non-linear grading toward 1.0 while keeping min/max step ratio < 2.0.
                1.0 - (1.0 - x).powf(1.22)
            })
            .collect(),
    }
}

/// Build the complete closed, star-free panelled ball mesh.
pub(crate) fn build_ball(params: &BallParams) -> Result<BuiltBall, Error> {
    if !params.radius_m.is_finite() || params.radius_m <= 1e-4 {
        return Err(refused(
            "ball primitive needs a positive finite radius_m",
            "give radius_m in metres > 0 (e.g. 0.11 for a 22 cm football)",
        ));
    }
    let m = params.subdivisions.clamp(1, 8) as usize;
    let ts = quad_stations(m);
    let poly = build_polyhedron(params.polyhedron, params.frequency);
    let panels: Vec<PanelGeometry> = poly
        .faces
        .iter()
        .map(|f| PanelGeometry::from_face(&poly, f, params.radius_m))
        .collect();

    // Canonical vertex interning ensures exact watertight welding across every shared seam edge
    // and polyhedron vertex.
    let mut positions: Vec<Vec3> = Vec::new();
    let mut edge_weight: Vec<f32> = Vec::new();
    let mut seam_vert_map: HashMap<([i32; 3], bool), u32> = HashMap::new();

    let mut add_vert = |p: Vec3, ew: f32, on_seam: bool| -> u32 {
        if on_seam {
            let key = (p.map(|v| (v * 200_000.0).round() as i32), true);
            *seam_vert_map.entry(key).or_insert_with(|| {
                let id = positions.len() as u32;
                positions.push(p);
                edge_weight.push(ew);
                id
            })
        } else {
            let id = positions.len() as u32;
            positions.push(p);
            edge_weight.push(ew);
            id
        }
    };

    let mut tris: Vec<[u32; 3]> = Vec::new();
    let mut charts: Vec<(Option<u32>, Vec<[(u32, [f32; 2]); 3]>)> =
        Vec::with_capacity(poly.faces.len());
    let mut panel_meta: Vec<(Vec3, Vec3, Vec<[u32; 3]>)> = Vec::with_capacity(poly.faces.len());

    for (fi, face) in poly.faces.iter().enumerate() {
        let pg = &panels[fi];
        let k = face.verts.len();
        let center_dir = pg.center;

        // Tangent plane basis for distortion-free planar UV island per panel.
        let v0 = poly.verts[face.verts[0]];
        let tx = unit(sub(v0, scale(center_dir, dot(v0, center_dir))));
        let ty = cross(center_dir, tx);

        // Edge midpoints on the unit sphere (identical on both adjacent panels!).
        let mid_dirs: Vec<Vec3> = (0..k)
            .map(|i| {
                let a = poly.verts[face.verts[i]];
                let b = poly.verts[face.verts[(i + 1) % k]];
                unit(add(a, b))
            })
            .collect();

        // Build per-sector `(m+1) x (m+1)` grids, sharing center and spoke vertices within this panel
        // and sharing seam vertices globally across panels via `seam_vert_map`.
        let (c_rad, c_ew) = panel_radius(center_dir, pg, params);
        let center_id = add_vert(scale(center_dir, c_rad), c_ew, false);

        // Pre-allocate spoke vertices `(center -> mid_dirs[i])` for `s = 1..=m`.
        let mut spokes: Vec<Vec<u32>> = Vec::with_capacity(k);
        for i in 0..k {
            let mut sp = Vec::with_capacity(m + 1);
            sp.push(center_id);
            for si in 1..=m {
                let t = ts[si];
                let dir = unit(add(scale(center_dir, 1.0 - t), scale(mid_dirs[i], t)));
                let (rad, ew) = panel_radius(dir, pg, params);
                sp.push(add_vert(scale(dir, rad), ew, si == m));
            }
            spokes.push(sp);
        }

        let mat_id = if pg.is_alt {
            params.alt_material.or(Some(params.primary_material))
        } else {
            Some(params.primary_material)
        };
        let mut panel_tris: Vec<[u32; 3]> = Vec::with_capacity(k * m * m * 2);

        // Sector `s` corresponds to macro-quad `(C, mid_prev, corner_s, mid_curr)`
        // where `corner_s = face.verts[s]`, `mid_prev = mid[(s+k-1)%k]`, `mid_curr = mid[s]`.
        for s in 0..k {
            let prev_edge = (s + k - 1) % k;
            let curr_edge = s;
            let corner_dir = poly.verts[face.verts[s]];
            let m_prev = mid_dirs[prev_edge];
            let m_curr = mid_dirs[curr_edge];

            // Build `(m+1) x (m+1)` index grid for this sector.
            // `u` goes from C (0) to m_prev (m); `v` goes from C (0) to m_curr (m).
            let mut grid = vec![vec![0u32; m + 1]; m + 1];
            for iu in 0..=m {
                grid[iu][0] = spokes[prev_edge][iu];
            }
            for iv in 0..=m {
                grid[0][iv] = spokes[curr_edge][iv];
            }
            for iu in 1..=m {
                let u = ts[iu];
                for iv in 1..=m {
                    let v = ts[iv];
                    let p00 = scale(center_dir, (1.0 - u) * (1.0 - v));
                    let p10 = scale(m_prev, u * (1.0 - v));
                    let p01 = scale(m_curr, (1.0 - u) * v);
                    let p11 = scale(corner_dir, u * v);
                    let dir = unit(add(add(p00, p10), add(p01, p11)));
                    let (rad, ew) = panel_radius(dir, pg, params);
                    let on_seam = iu == m || iv == m;
                    grid[iu][iv] = add_vert(scale(dir, rad), ew, on_seam);
                }
            }

            // Emit two triangles per quad with diagonal rule keeping max vertex degree <= 7 everywhere!
            // Outward orientation check: at (0,0), u goes toward m_prev, v goes toward m_curr.
            // Because face verts are CCW: m_prev -> corner_s -> m_curr is CCW,
            // so (m_prev - C) x (m_curr - C) points OUTWARD (+center_dir).
            for iu in 0..m {
                for iv in 0..m {
                    let a = grid[iu][iv];
                    let b = grid[iu + 1][iv];
                    let c = grid[iu + 1][iv + 1];
                    let d = grid[iu][iv + 1];
                    let use_anti = (iu == 0 && iv == 0)
                        || (iu + 1 == m
                            && iv + 1 == m
                            && matches!(params.polyhedron, BallPolyhedron::Geodesic));
                    let (t1, t2) = if use_anti {
                        ([a, b, d], [b, c, d])
                    } else {
                        ([a, b, c], [a, c, d])
                    };
                    panel_tris.push(t1);
                    panel_tris.push(t2);
                }
            }
        }

        tris.extend_from_slice(&panel_tris);
        charts.push((mat_id, Vec::new()));
        // Defer UV projection until after `add_vert` drops its borrow on `positions`.
        panel_meta.push((tx, ty, panel_tris));
    }
    drop(add_vert);

    for ((_, chart_tris), (tx, ty, panel_tris)) in charts.iter_mut().zip(panel_meta) {
        chart_tris.reserve(panel_tris.len());
        for tri in panel_tris {
            chart_tris.push(tri.map(|vid| {
                let p = positions[vid as usize];
                (vid, [dot(p, tx), dot(p, ty)])
            }));
        }
    }

    Ok(BuiltBall {
        positions,
        edge_weight,
        tris,
        charts,
    })
}

/// Emit a Slang distance expression for a `Primitive::Ball` inside `parts_slang`.
pub(crate) fn ball_slang_expr(s: &mut String, params: &BallParams) {
    let r = params.radius_m;
    let depth = params.seam_depth_mm.max(0.0) * 0.001;
    let dome = params.dome_mm.max(0.0) * 0.001;
    writeln!(
        s,
        "      float dp = length(q) - {:.6} + {:.6} * 0.25 * (sin(q.x * 78.0) * sin(q.y * 78.0) * sin(q.z * 78.0));",
        r - 0.3 * dome,
        depth.max(0.0005)
    )
    .ok();
}

// ---------------------------------------------------------------------------
// Analytical pebbled leather + saddle-stitch map baking for Ball models
// ---------------------------------------------------------------------------

fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

fn cell_point(ix: i32, iy: i32, iz: i32, seed: u32) -> [f32; 3] {
    let h0 = hash_u32(
        (ix as u32).wrapping_mul(73856093)
            ^ (iy as u32).wrapping_mul(19349663)
            ^ (iz as u32).wrapping_mul(83492791)
            ^ seed,
    );
    let h1 = hash_u32(h0 ^ 0x9e37_79b9);
    let h2 = hash_u32(h1 ^ 0x85eb_ca6b);
    [
        ix as f32 + 0.12 + 0.76 * ((h0 & 0xFFFF) as f32 / 65535.0),
        iy as f32 + 0.12 + 0.76 * ((h1 & 0xFFFF) as f32 / 65535.0),
        iz as f32 + 0.12 + 0.76 * ((h2 & 0xFFFF) as f32 / 65535.0),
    ]
}

/// 3D Worley cellular pebble height in `[0, 1]` (domed rounded pebbles separated by fine creases).
fn worley_pebble(p: Vec3, scale_inv_m: f32, seed: u32) -> f32 {
    let q = [p[0] * scale_inv_m, p[1] * scale_inv_m, p[2] * scale_inv_m];
    let ix = q[0].floor() as i32;
    let iy = q[1].floor() as i32;
    let iz = q[2].floor() as i32;
    let mut f1 = f32::INFINITY;
    let mut f2 = f32::INFINITY;
    for dx in -1..=1 {
        for dy in -1..=1 {
            for dz in -1..=1 {
                let c = cell_point(ix + dx, iy + dy, iz + dz, seed);
                let d2 = (q[0] - c[0]).powi(2) + (q[1] - c[1]).powi(2) + (q[2] - c[2]).powi(2);
                if d2 < f1 {
                    f2 = f1;
                    f1 = d2;
                } else if d2 < f2 {
                    f2 = d2;
                }
            }
        }
    }
    let edge = (f2.sqrt() - f1.sqrt()).clamp(0.0, 1.0);
    // Gentle domed fine-leather pebble crown (soft transitions, no harsh crumb pits).
    let t = (edge / 0.42).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[allow(dead_code)]
fn smooth_hide_tone(p: Vec3) -> f32 {
    let a = (p[0] * 31.0 + p[1] * 23.0).sin() * (p[2] * 29.0 - p[0] * 17.0).cos();
    let b = (p[0] * 67.0 - p[2] * 53.0).sin() * (p[1] * 71.0).cos();
    0.5 + 0.35 * a + 0.15 * b
}

fn inv_rotate_xyz(p: Vec3, deg: Vec3) -> Vec3 {
    // Exact inverse of `rotate_xyz` (which applies Rx, then Ry, then Rz):
    // apply Rz(-rz), then Ry(-ry), then Rx(-rx).
    let [rx, ry, rz] = deg.map(|a| (-a).to_radians());
    let (sz, cz) = rz.sin_cos();
    let (sy, cy) = ry.sin_cos();
    let (sx, cx) = rx.sin_cos();
    let [x, y, z] = p;
    let (x1, y1) = (x * cz - y * sz, x * sz + y * cz);
    let (x2, z2) = (x1 * cy + z * sy, -x1 * sy + z * cy);
    [x2, y1 * cx - z2 * sx, y1 * sx + z2 * cx]
}

/// Bake 2D texture maps (colour, tangent-space normal, roughness, ambient occlusion) onto a
/// panelled `Ball` mesh with authentic pebbled leather grain and recessed seam stitching.
/// Writes `colour.png`, `normal.png`, `roughness.png`, `ao.png` into `maps_dir` and embeds
/// them in the returned `Mesh` while keeping all existing material slots.
pub fn bake_ball_leather_maps(
    mesh: &Mesh,
    params: &BallParams,
    center_m: Vec3,
    rotate_deg: Vec3,
    size: u32,
    padding: u32,
    maps_dir: &Path,
) -> Result<Mesh, Error> {
    let texels = atlas_texels(mesh, size)?;
    let poly = build_polyhedron(params.polyhedron, params.frequency);
    let panels: Vec<PanelGeometry> = poly
        .faces
        .iter()
        .map(|f| PanelGeometry::from_face(&poly, f, params.radius_m))
        .collect();

    // Precompute face material index for each triangle.
    let mut face_mat = vec![0usize; mesh.triangles.len()];
    for part in &mesh.parts {
        let start = part.first as usize;
        let end = (start + part.count as usize).min(face_mat.len());
        if start < end {
            face_mat[start..end].fill(part.material as usize);
        }
    }

    // Evaluate micro-relief height (metres) at any 3D point on the ball surface.
    let eval_detail = |world_p: Vec3, panel_idx: usize| -> (f32, f32, f32, f32) {
        let local = inv_rotate_xyz(sub(world_p, center_m), rotate_deg);
        let dir = unit(local);
        let pg = &panels[panel_idx];
        let d_smooth = pg.smooth_edge_distance(dir, params.radius_m);
        let (d_edge, s_edge, _) = pg.nearest_edge_coords(dir, params.radius_m);

        // 1. Fine, shallow two-scale pebbled leather grain (~0.9 mm micro-pebbles, ~1/3 height so
        // raking light reads as supple satin match-ball leather rather than coarse crumbs).
        let coarse = worley_pebble(local, 1080.0, 17);
        let fine = worley_pebble(local, 2350.0, 91);
        let grain_fade = 0.25 + 0.75 * (d_smooth / 0.0008).clamp(0.0, 1.0);
        let pebble = (0.70 * coarse + 0.30 * fine) * grain_fade;
        let grain_h = 0.000050 * pebble;

        // 2. Thin dark seam groove with short, fine stitches (~3 mm pitch, ~0.5 mm thick) tucked
        // strictly inside the groove floor (no ribs across the bevel slope).
        let pitch = 0.0030_f32;
        let phase = (s_edge / pitch).fract();
        let stitch_pulse = ((phase * 2.0 * PI).cos().max(0.0)).powf(3.0);
        let in_groove = (1.0 - (d_edge / 0.00055).clamp(0.0, 1.0)).powi(2);
        let thread_dash = stitch_pulse * in_groove;
        let thread_h = 0.00014 * thread_dash;

        // Crisp narrow inner V-groove micro-trough right at the seam bottom (d_smooth < 0.85 mm).
        let groove_u = (d_smooth / 0.00085).clamp(0.0, 1.0);
        let micro_trough = -0.00042 * (1.0 - groove_u) * (1.0 - groove_u);

        let total_h = grain_h + thread_h + micro_trough;
        // Tight dark groove occlusion concentrated right at the seam bottom (<= 1.8 mm).
        let seam_ao = 0.14 + 0.86 * (d_smooth / 0.0018).clamp(0.0, 1.0).powf(0.50);
        let grain_ao = 0.94 + 0.06 * pebble;
        let ao = (seam_ao * grain_ao).clamp(0.12, 1.0);

        (total_h, pebble, thread_dash, ao)
    };

    // Match each triangle's centroid to its exact owning panel via signed spherical edge distance
    // (never center dot product, which misassigns outer hexagon borders to smaller pentagons!).
    let tri_panel: Vec<usize> = mesh
        .triangles
        .par_iter()
        .map(|t| {
            let c = scale(
                add(
                    add(mesh.corners[t[0] as usize].place, mesh.corners[t[1] as usize].place),
                    mesh.corners[t[2] as usize].place,
                ),
                1.0 / 3.0,
            );
            let dir = unit(inv_rotate_xyz(sub(c, center_m), rotate_deg));
            panels
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| {
                    a.min_signed_edge_dot(dir)
                        .total_cmp(&b.min_signed_edge_dot(dir))
                })
                .map(|(i, _)| i)
                .unwrap_or(0)
        })
        .collect();

    let eps = 0.00028_f32; // 0.28 mm finite-difference step for supple leather & seam normals

    let baked: Vec<Option<[[u8; 4]; 4]>> = texels
        .par_iter()
        .map(|texel| {
            if texel.face == EMPTY {
                return None;
            }
            let face = texel.face;
            let c3 = corners(mesh, face);
            let p = place(c3, texel.weight);
            let n = normal(c3, texel.weight);
            let (t, b) = tangent(c3, n);
            let pid = tri_panel[face as usize];
            let mat = &mesh.materials[face_mat[face as usize]];

            let (h0, _pebble, thread_dash, ao) = eval_detail(p, pid);
            let (ht, _, _, _) = eval_detail(add(p, scale(t, eps)), pid);
            let (hb, _, _, _) = eval_detail(add(p, scale(b, eps)), pid);

            let dh_dt = (ht - h0) / eps;
            let dh_db = (hb - h0) / eps;
            // Perturbed surface normal in world space: N' = normalize(N - dh/dt * T - dh/db * B).
            let high_n = normalize(sub(sub(n, scale(t, dh_dt)), scale(b, dh_db)));
            let enc_n = [
                byte(0.5 * (dot(t, high_n) + 1.0)),
                byte(0.5 * (dot(b, high_n) + 1.0)),
                byte(0.5 * (dot(n, high_n) + 1.0)),
                255,
            ];

            // Albedo stays smooth across each panel (with dark groove occlusion & fine stitches
            // in the crease) while pebbled leather relief lives in the normal map — visually
            // cleaner and keeps GLB textures compact (< 4 MB near, < 1 MB far).
            let base = [mat.colour[0], mat.colour[1], mat.colour[2]];
            let seam_tint = 0.20 + 0.80 * ao;
            let mut rgb = [
                base[0] * seam_tint,
                base[1] * seam_tint,
                base[2] * seam_tint,
            ];
            if thread_dash > 0.04 {
                let thread_col = [0.025, 0.024, 0.022];
                let w = (thread_dash * 0.85).clamp(0.0, 0.88);
                for k in 0..3 {
                    rgb[k] = rgb[k] * (1.0 - w) + thread_col[k] * w;
                }
            }
            let q4 = |v: u8| v & 0xFC;
            let col_px = [q4(encode(rgb[0])), q4(encode(rgb[1])), q4(encode(rgb[2])), 255];

            // Smooth satin leather roughness on panels, rougher inside sunk seams.
            let base_rough = mat.rough.clamp(0.25, 0.85);
            let rough = (base_rough + 0.30 * (1.0 - ao)).clamp(0.28, 0.92);
            let rough_px = [255, q4(byte(rough)), byte(mat.metal), 255];
            let ao_b = q4(byte(ao));
            let ao_px = [ao_b, ao_b, ao_b, 255];

            // Gently quantize normal map LSB (1/255 = <0.4 deg, imperceptible, cuts PNG bytes ~35%).
            let enc_nq = [enc_n[0] & 0xFE, enc_n[1] & 0xFE, enc_n[2] & 0xFE, 255];
            Some([col_px, enc_nq, rough_px, ao_px])
        })
        .collect();

    let owners = gutter(baked.iter().map(Option::is_some), size, padding);
    let mut out = mesh.clone();
    out.pictures.clear();
    for corner in &mut out.corners {
        corner.colour = [1.0; 4];
    }

    // Write all 4 diagnostic PNGs to disk; embed colour, normal, and roughness in the GLB
    // (the engine traces its own occlusion, keeping the GLB compact under 4 MB).
    let names = ["colour", "normal", "roughness", "ao"];
    let mut paints = Vec::with_capacity(3);
    for (ch, name) in names.iter().enumerate() {
        let pixels: Vec<u8> = owners
            .iter()
            .flat_map(|&i| {
                baked
                    .get(i as usize)
                    .and_then(|s| *s)
                    .map_or([0; 4], |s| s[ch])
            })
            .collect();
        save(
            &maps_dir.join(format!("{name}.png")),
            &png([size; 2], &pixels)?,
        )?;
        if ch < 3 {
            paints.push(add_picture(&mut out, name, size, pixels));
        }
    }

    for mat in &mut out.materials {
        let orig_name = std::mem::take(&mut mat.name);
        *mat = Material {
            name: orig_name,
            colour: [1.0, 1.0, 1.0, 1.0],
            rough: 1.0,
            metal: 1.0,
            colour_picture: Some(paints[0]),
            normal_picture: Some((paints[1], 1.0)),
            rough_picture: Some(paints[2]),
            occlusion_picture: None,
            ..Material::default()
        };
    }

    Ok(out)
}
