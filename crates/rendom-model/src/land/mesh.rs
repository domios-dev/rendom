//! Restricted-quadtree crack-free adaptive terrain mesh generator (100 m to 40 km).
//!
//! - Leaf tiles are regular `N x N` grids (`N` even, default `16`).
//! - Adjacent tiles differ by at most 1 subdivision level (2:1 balance).
//! - Any edge shared with a coarser neighbour (including double-transition corners) is
//!   stitched with exact 45°-45°-90° right triangles: zero T-junctions, zero cracks, zero
//!   slivers, and zero star vertices (max interior valence <= 8, boundary transitions <= 6).
//! - Vertices are keyed by exact integer grid coordinates `(gx, gy)` at the finest virtual
//!   resolution and evaluated directly from the shared [`DualHeightField`] (positions and
//!   world-gradient normals), guaranteeing bit-identical positions and seamless shading
//!   across every tile and ring boundary.

use crate::land::dream::bend_vertex_upward;
use crate::land::height::{DualHeightField, hash2, hex_cell, smoothstep};
use crate::land::overhang::bake_overhang_layer;
use crate::land::spec::{GravityMode, LandSpec, LayerSpec, RingConfig};
use rendom_core::Error;
use rendom_core::math::Vec3;
use rendom_mesh::{Corner, Part};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

/// One leaf tile in the restricted quadtree.
#[derive(Debug, Clone, Copy)]
pub struct LeafTile {
    /// Subdivision depth (`0` = root covering entire world).
    pub depth: u32,
    /// Integer tile coordinate `(tx, ty)` in `[0, 2^depth)`.
    pub tx: u32,
    pub ty: u32,
    /// Assigned concentric ring index (`0` = innermost).
    pub ring: usize,
    /// World `[min_x, min_y, max_x, max_y]`.
    pub bounds: [f32; 4],
}

/// Summary of the generated terrain mesh topology.
#[derive(Debug, Clone)]
pub struct MeshBuild {
    pub corners: Vec<Corner>,
    pub triangles: Vec<[u32; 3]>,
    pub parts: Vec<Part>,
    /// Exact `[min_x, min_y, max_x, max_y]` UV footprint of each ring part.
    pub ring_uv_bounds: Vec<[f32; 4]>,
    pub ring_indices: Vec<usize>,
    pub has_basalt_columns: bool,
    pub has_overhangs: bool,
    pub overhang_count: usize,
    pub overhang_max_error: f32,
    pub terrain_tri_end: usize,
    pub world_bend: Option<([f32; 2], f32)>,
    pub tile_count: usize,
    pub min_depth: u32,
    pub max_depth: u32,
    pub min_cell_m: f32,
    pub max_cell_m: f32,
    pub column_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct QuadKey {
    depth: u32,
    tx: u32,
    ty: u32,
}

impl QuadKey {
    fn bounds(self, world: [f32; 4]) -> [f32; 4] {
        let n = (1u32 << self.depth) as f32;
        let wx = world[2] - world[0];
        let wy = world[3] - world[1];
        let x0 = world[0] + (self.tx as f32 / n) * wx;
        let x1 = world[0] + ((self.tx + 1) as f32 / n) * wx;
        let y0 = world[1] + (self.ty as f32 / n) * wy;
        let y1 = world[1] + ((self.ty + 1) as f32 / n) * wy;
        [x0, y0, x1, y1]
    }
}

/// Computes maximum curvature / height error across a tile by comparing interpolated diagonals
/// against actual heightfield samples (detects dune crests, ridges, cliffs, and distant skylines).
fn tile_ridge_error(hf: &DualHeightField, b: [f32; 4]) -> f32 {
    let xm = 0.5 * (b[0] + b[2]);
    let ym = 0.5 * (b[1] + b[3]);
    let z00 = hf.height_at(b[0], b[1]);
    let z10 = hf.height_at(b[2], b[1]);
    let z01 = hf.height_at(b[0], b[3]);
    let z11 = hf.height_at(b[2], b[3]);
    let zc = hf.height_at(xm, ym);
    let mut err = (zc - 0.25 * (z00 + z10 + z01 + z11)).abs();

    // Sample 3x3 interior probes to catch narrow crests and steep slip faces.
    let probes = [0.25f32, 0.5, 0.75];
    for &py in &probes {
        let y = b[1] + py * (b[3] - b[1]);
        for &px in &probes {
            let x = b[0] + px * (b[2] - b[0]);
            let interp = (z00 * (1.0 - px) + z10 * px) * (1.0 - py)
                + (z01 * (1.0 - px) + z11 * px) * py;
            err = err.max((hf.height_at(x, y) - interp).abs());
        }
    }
    err
}

/// Computes target cell size (metres) for a tile based on distance to focus zones,
/// flatten pads, paths, and ridge curvature.
fn desired_cell_size(spec: &LandSpec, hf: &DualHeightField, b: [f32; 4]) -> f32 {
    let cx = 0.5 * (b[0] + b[2]);
    let cy = 0.5 * (b[1] + b[3]);
    let tile_half = 0.5 * ((b[2] - b[0]).max(b[3] - b[1]));

    // Distance to nearest focus zone (or origin if no focus specified).
    let mut target = spec.lod.max_cell;
    let mut nearest_focus_dist = f32::INFINITY;
    if spec.focus.is_empty() {
        let d = (((cx - spec.origin[0]).powi(2) + (cy - spec.origin[1]).powi(2)).sqrt()
            - tile_half)
            .max(0.0);
        nearest_focus_dist = d;
        target = target.min(spec.lod.min_cell + d * spec.lod.distance_ratio);
    } else {
        for f in &spec.focus {
            let d_center = ((cx - f.at[0]).powi(2) + (cy - f.at[1]).powi(2)).sqrt();
            let d = (d_center - f.radius - tile_half).max(0.0);
            nearest_focus_dist = nearest_focus_dist.min(d);
            let t = f.cell.max(spec.lod.min_cell) + d * spec.lod.distance_ratio;
            target = target.min(t);
        }
    }

    // Refine around flatten pads, paths, and basalt zones so sharp architectural/road features hold.
    for layer in &spec.layers {
        match layer {
            LayerSpec::Flatten {
                at, size, falloff, ..
            } => {
                let reach = 0.5 * size[0].max(size[1]) + *falloff + tile_half;
                let d = ((cx - at[0]).powi(2) + (cy - at[1]).powi(2)).sqrt();
                if d < reach {
                    target = target.min((spec.lod.min_cell * 2.0).max(1.0));
                }
            }
            LayerSpec::Path {
                points,
                width,
                falloff,
                ..
            } => {
                let reach = 0.5 * *width + *falloff + tile_half;
                for p in points {
                    let d = ((cx - p[0]).powi(2) + (cy - p[1]).powi(2)).sqrt();
                    if d < reach {
                        target = target.min((spec.lod.min_cell * 2.0).max(1.0));
                        break;
                    }
                }
            }
            LayerSpec::Basalt {
                at,
                radius,
                falloff,
                ..
            } => {
                let reach = *radius + *falloff + tile_half;
                let d = ((cx - at[0]).powi(2) + (cy - at[1]).powi(2)).sqrt();
                if d < reach {
                    target = target.min(spec.lod.min_cell * 1.5);
                }
            }
            LayerSpec::Skyline { points, width, .. } => {
                let reach = *width + tile_half;
                for p in points {
                    let d = ((cx - p[0]).powi(2) + (cy - p[1]).powi(2)).sqrt();
                    if d < reach {
                        target = target.min((spec.lod.min_cell * 1.5).max(1.0));
                        break;
                    }
                }
            }
            LayerSpec::Overhang { at, scale, .. } => {
                let reach = *scale * 1.6 + tile_half;
                let d = ((cx - at[0]).powi(2) + (cy - at[1]).powi(2)).sqrt();
                if d < reach {
                    target = target.min((spec.lod.min_cell * 1.5).max(1.0));
                }
            }
            LayerSpec::Ridges { crests, river, .. } => {
                // Distance-scaled refinement along drawn ridge crests and river banks:
                // detail stays only as fine as the distance from focus asks!
                let dist_cell =
                    spec.lod.min_cell + nearest_focus_dist.max(0.0) * spec.lod.distance_ratio * 0.45;
                let crest_reach = tile_half + dist_cell * 6.0;
                'crest_loop: for c in crests {
                    for p in &c.points {
                        if ((cx - p[0]).powi(2) + (cy - p[1]).powi(2)).sqrt() < crest_reach {
                            target = target.min(dist_cell.max(spec.lod.min_cell));
                            break 'crest_loop;
                        }
                    }
                }
                if let Some(r) = river {
                    let r_reach = 0.5 * r.width.max(r.far_width.unwrap_or(r.width)) + r.bank + tile_half;
                    for p in &r.points {
                        if ((cx - p[0]).powi(2) + (cy - p[1]).powi(2)).sqrt() < r_reach {
                            target = target.min((dist_cell * 1.15).max(spec.lod.min_cell));
                            break;
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // Screen-space-scaled ridge / skyline curvature refinement: sharp crests near the camera
    // and tall mountain peaks on the horizon tighten target cell while distant flats stay coarse.
    let err = tile_ridge_error(hf, b);
    let dist_scale = 1.0 + nearest_focus_dist.max(0.0) * 0.004;
    let thresh = spec.lod.ridge_threshold.max(0.05) * dist_scale;
    if err > thresh {
        let factor = (thresh / err).clamp(0.28, 1.0);
        target *= factor;
    }

    target.clamp(spec.lod.min_cell, spec.lod.max_cell)
}

/// Builds a 2:1 balanced restricted quadtree of leaf tiles over the world bounds.
fn build_balanced_quadtree(
    spec: &LandSpec,
    hf: &DualHeightField,
    rings: &[RingConfig],
) -> Vec<LeafTile> {
    let world = spec.world_bounds();
    let tile_cells = spec.lod.tile_cells as f32;
    let max_world_side = (world[2] - world[0]).max(world[3] - world[1]);
    let min_cell = spec.lod.min_cell.max(0.05);
    let max_depth = ((max_world_side / (tile_cells * min_cell))
        .log2()
        .ceil()
        .max(0.0) as u32)
        .min(11);
    let max_tiles = ((spec.lod.max_triangles as usize)
        / (2 * spec.lod.tile_cells as usize * spec.lod.tile_cells as usize))
        .max(4);

    // Deterministic ordered set of active leaves.
    let mut leaves: BTreeSet<QuadKey> = BTreeSet::new();
    let root = QuadKey {
        depth: 0,
        tx: 0,
        ty: 0,
    };
    leaves.insert(root);

    // Priority refinement loop: split tiles whose current cell exceeds desired_cell_size,
    // prioritizing largest overshoot first (with deterministic QuadKey tie-breaking).
    loop {
        let mut candidates: Vec<(f32, QuadKey)> = Vec::new();
        for &key in &leaves {
            if key.depth >= max_depth {
                continue;
            }
            let b = key.bounds(world);
            let cur_cell = ((b[2] - b[0]).max(b[3] - b[1])) / tile_cells;
            let want = desired_cell_size(spec, hf, b);
            if cur_cell > want * 1.18 {
                candidates.push((cur_cell / want.max(1e-4), key));
            }
        }
        if candidates.is_empty() || leaves.len() >= max_tiles {
            break;
        }
        candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let budget = (max_tiles.saturating_sub(leaves.len())) / 4 + 1;
        let to_split = candidates.len().min(budget.max(1));
        let mut split_any = false;
        for &(_, key) in &candidates[..to_split] {
            if leaves.len() + 3 > max_tiles && key.depth > 1 {
                break;
            }
            if leaves.remove(&key) {
                split_any = true;
                for dy in 0..2 {
                    for dx in 0..2 {
                        leaves.insert(QuadKey {
                            depth: key.depth + 1,
                            tx: key.tx * 2 + dx,
                            ty: key.ty * 2 + dy,
                        });
                    }
                }
            }
        }
        if !split_any {
            break;
        }
    }

    // Enforce strict 2:1 balance across all 4 cardinal neighbours.
    // A tile at depth `d` cannot share an edge with a leaf at depth `<= d - 2`.
    let mut queue: VecDeque<QuadKey> = leaves.iter().copied().collect();
    while let Some(key) = queue.pop_front() {
        if !leaves.contains(&key) || key.depth < 2 {
            continue;
        }
        let n = 1u32 << key.depth;
        let dirs: [(i32, i32); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
        for (dx, dy) in dirs {
            let nx = key.tx as i32 + dx;
            let ny = key.ty as i32 + dy;
            if nx < 0 || ny < 0 || nx >= n as i32 || ny >= n as i32 {
                continue;
            }
            // Walk up from depth-2 to 0 to see if an ancestor leaf covers the neighbour.
            let mut ancestor_d = key.depth - 2;
            loop {
                let shift = key.depth - ancestor_d;
                let anc = QuadKey {
                    depth: ancestor_d,
                    tx: (nx as u32) >> shift,
                    ty: (ny as u32) >> shift,
                };
                if leaves.remove(&anc) {
                    for cdy in 0..2 {
                        for cdx in 0..2 {
                            let child = QuadKey {
                                depth: anc.depth + 1,
                                tx: anc.tx * 2 + cdx,
                                ty: anc.ty * 2 + cdy,
                            };
                            leaves.insert(child);
                            queue.push_back(child);
                        }
                    }
                    // Re-check `key` in case `anc` was >= 3 levels coarser.
                    queue.push_back(key);
                    break;
                }
                if ancestor_d == 0 {
                    break;
                }
                ancestor_d -= 1;
            }
        }
    }

    // Assign each leaf deterministically to the innermost concentric ring covering its centre.
    let focus = spec.primary_focus();
    let mut result: Vec<LeafTile> = leaves
        .iter()
        .map(|&key| {
            let b = key.bounds(world);
            let cx = 0.5 * (b[0] + b[2]);
            let cy = 0.5 * (b[1] + b[3]);
            let cheb = (cx - focus[0]).abs().max((cy - focus[1]).abs());
            let ring = rings
                .iter()
                .position(|r| cheb <= r.radius)
                .unwrap_or(rings.len().saturating_sub(1));
            LeafTile {
                depth: key.depth,
                tx: key.tx,
                ty: key.ty,
                ring,
                bounds: b,
            }
        })
        .collect();
    result.sort_by_key(|t| (t.ring, t.depth, t.ty, t.tx));
    result
}

/// Checks whether the neighbour on side `(dx, dy)` of `tile` is strictly coarser (`depth - 1`).
fn neighbor_is_coarser(
    tile: &LeafTile,
    dx: i32,
    dy: i32,
    leaf_set: &HashMap<QuadKey, ()>,
) -> bool {
    if tile.depth == 0 {
        return false;
    }
    let n = 1i32 << tile.depth;
    let nx = tile.tx as i32 + dx;
    let ny = tile.ty as i32 + dy;
    if nx < 0 || ny < 0 || nx >= n || ny >= n {
        return false;
    }
    let parent_key = QuadKey {
        depth: tile.depth - 1,
        tx: (nx as u32) >> 1,
        ty: (ny as u32) >> 1,
    };
    leaf_set.contains_key(&parent_key)
}

/// Projects `(x0, y0)` directly onto the nearest drawn `LayerSpec::Ridges` crest segment if within
/// `max_shift` (strictly `< 0.45 * cell` so neighboring grid vertices never cross or fold!).
/// Guarantees a continuous row of vertices lying ON every drawn crest line (zero stair-step teeth!).
fn snap_to_drawn_crest(crest_segs: &[[f32; 4]], x0: f32, y0: f32, max_shift: f32) -> Option<[f32; 2]> {
    if crest_segs.is_empty() || max_shift < 0.05 {
        return None;
    }
    let max_d2 = max_shift * max_shift;
    let mut best_d2 = max_d2;
    let mut best_pt = [x0, y0];
    let mut found = false;
    for &[ax, ay, bx, by] in crest_segs {
        // Fast AABB reject per segment.
        let lo_x = ax.min(bx) - max_shift;
        let hi_x = ax.max(bx) + max_shift;
        if x0 < lo_x || x0 > hi_x {
            continue;
        }
        let lo_y = ay.min(by) - max_shift;
        let hi_y = ay.max(by) + max_shift;
        if y0 < lo_y || y0 > hi_y {
            continue;
        }
        let dx = bx - ax;
        let dy = by - ay;
        let len2 = dx * dx + dy * dy;
        let t = if len2 > 1e-8 {
            (((x0 - ax) * dx + (y0 - ay) * dy) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let qx = ax + dx * t;
        let qy = ay + dy * t;
        let rx = x0 - qx;
        let ry = y0 - qy;
        let d2 = rx * rx + ry * ry;
        if d2 < best_d2 {
            best_d2 = d2;
            best_pt = [qx, qy];
            found = true;
        }
    }
    found.then_some(best_pt)
}

/// Snaps a grid vertex `(x, y)` cleanly onto a nearby sharp ridge/crest line (up to `0.34 * cell_m`)
/// so triangle edges run directly along dune crests and mountain arêtes instead of stair-stepping.
///
/// Pure function of `(x, y, max_shift)` so any shared vertex `(gx, gy)` across tiles or rings
/// receives the exact same snapped world position (zero cracks, zero folded quads).
fn snap_to_ridge(hf: &DualHeightField, x0: f32, y0: f32, max_shift: f32) -> [f32; 2] {
    if max_shift < 0.05 {
        return [x0, y0];
    }
    let mut x = x0;
    let mut y = y0;
    let step = (max_shift * 0.65).max(0.2);

    // Check whether a convex ridge/crest passes through the local neighbourhood:
    // test 4 directional cross-sections (X, Y, +45°, -45°). A true crest has strong
    // negative second derivative (peak higher than both flanks) along the across-crest axis.
    const DIRS: [[f32; 2]; 4] = [
        [1.0, 0.0],
        [0.0, 1.0],
        [0.707_106_8, 0.707_106_8],
        [-0.707_106_8, 0.707_106_8],
    ];
    for _ in 0..3 {
        let zc = hf.height_at(x, y);
        let mut best_curv = 0.0f32;
        let mut best_dir = [0.0f32, 0.0f32];
        let mut best_shift = 0.0f32;
        for d in &DIRS {
            let zp = hf.height_at(x + d[0] * step, y + d[1] * step);
            let zm = hf.height_at(x - d[0] * step, y - d[1] * step);
            // Convex ridge curvature: negative second difference (zc > avg(zp, zm))
            // OR strong asymmetric slope jump (stoss vs 33° slip face at a dune crest!).
            let curv = 2.0 * zc - (zp + zm);
            // Also check offset half-step peaks so vertices slightly off the crest get pulled right onto it!
            let zph = hf.height_at(x + d[0] * (0.5 * step), y + d[1] * (0.5 * step));
            let zmh = hf.height_at(x - d[0] * (0.5 * step), y - d[1] * (0.5 * step));
            let curv_p = 2.0 * zph - (zp + zc);
            let curv_m = 2.0 * zmh - (zc + zm);
            let peak_c = curv.max(curv_p).max(curv_m);
            if peak_c > best_curv {
                best_curv = peak_c;
                best_dir = *d;
                // Parabolic vertex of the 3-point curve through (-step, zm), (0, zc), (+step, zp)
                // or step toward the sharper half-step crest.
                if curv_p > curv && curv_p >= curv_m {
                    best_shift = 0.45 * step;
                } else if curv_m > curv && curv_m > curv_p {
                    best_shift = -0.45 * step;
                } else if curv > 1e-5 {
                    let denom = 2.0 * curv;
                    best_shift = ((zp - zm) / denom).clamp(-0.6, 0.6) * step;
                } else {
                    best_shift = 0.0;
                }
            }
        }
        // Only snap when a real ridge/crest curvature is present (leaves flat plains untouched!).
        if best_curv < 0.025 * step {
            break;
        }
        let nx = (x + best_dir[0] * best_shift).clamp(x0 - max_shift, x0 + max_shift);
        let ny = (y + best_dir[1] * best_shift).clamp(y0 - max_shift, y0 + max_shift);
        x = nx;
        y = ny;
    }
    [x, y]
}

/// Evaluates 3D normal-direction rock cliff displacement (strata ledges + vertical fracture cracks)
/// for steep slopes (`> min_slope_degrees`). Pure function of `(place, normal)` so shared vertices
/// across tiles/rings receive identical 3D positions (zero cracks!).
fn rock_cliff_offset(
    spec: &LandSpec,
    place: Vec3,
    normal: Vec3,
    local_cell: f32,
) -> Vec3 {
    use crate::land::height::{multi_noise, perlin2};
    use crate::land::spec::NoiseMode;

    let slope_deg = normal[2].clamp(0.0, 1.0).acos().to_degrees();
    let mut disp = 0.0f32;
    for (idx, layer) in spec.layers.iter().enumerate() {
        if let LayerSpec::RockCliff {
            min_slope_degrees,
            amplitude,
            strata_scale,
            crack_scale,
            min_height,
            seed_offset,
            fracture_joints,
        } = layer
        {
            if let Some(mh) = min_height
                && place[2] < *mh - 30.0
            {
                continue;
            }
            let h_gate = min_height.map_or(1.0, |mh| smoothstep(mh - 30.0, mh + 60.0, place[2]));
            let s_gate = smoothstep(*min_slope_degrees - 6.0, *min_slope_degrees + 12.0, slope_deg);
            let w = h_gate * s_gate;
            if w <= 1e-4 {
                continue;
            }
            let s = spec
                .seed
                .wrapping_add((idx as u32).wrapping_mul(7919))
                .wrapping_add(*seed_offset);
            let st_s = strata_scale.max(2.0);
            let cr_s = crack_scale.max(2.0);
            if *fracture_joints {
                // Architectural vertical-joint block fracture step:
                // uneven-width flat vertical rock columns, sharp bevelled vertical joints,
                // horizontal stepped cliff shelves, and chipped silhouette breaks (zero potatoes!).
                let col_u = (place[0] * 0.92 + place[1] * 0.39) / cr_s;
                let col_w = col_u + perlin2(col_u * 0.45, place[1] / (cr_s * 3.0), s + 13) * 0.48;
                let ci = col_w.floor() as i32;
                let cf = col_w - col_w.floor();
                let blk_depth = (hash2(ci, 17, s + 29) - 0.48) * 1.45;
                let joint_edge = cf.min(1.0 - cf);
                let v_crack = 1.0 - smoothstep(0.0, 0.11, joint_edge);
                let z_band = (place[2] + hash2(ci, 41, s + 53) * st_s * 0.85) / st_s;
                let zi = z_band.floor() as i32;
                let zf = z_band - z_band.floor();
                let h_step = (hash2(ci, zi, s + 71) - 0.5) * 0.85;
                let h_crack = 1.0 - smoothstep(0.0, 0.12, zf.min(1.0 - zf));
                let safe_amp = amplitude.min(local_cell * 2.2);
                disp += w * safe_amp * (0.68 * blk_depth + 0.42 * h_step - 0.72 * v_crack - 0.45 * h_crack);
                continue;
            }
            // Continuous rock strata bands running 150-400 m across the massif along one common
            // geological bedding dip (~10 deg E-W dip, gentle regional warp — never single bumps!).
            let dip = 0.14 * place[0] - 0.06 * place[1];
            let warp = perlin2(place[0] / (st_s * 14.0), place[1] / (st_s * 14.0), s + 11) * st_s * 0.65;
            let z_st = (place[2] + dip + warp) / st_s;
            let frac = z_st - z_st.floor();
            // Crisp stepped bedding ledge: flat top shelf + undercut shadow groove.
            let ledge = smoothstep(0.10, 0.24, frac) - smoothstep(0.74, 0.88, frac);
            let strata = 2.0 * ledge - 1.0;

            // Long continuous sub-vertical fracture fissures / dihedrals running 100-300 m down
            // the cliff face (anisotropically stretched vertically along Z so joints stay continuous!).
            let joint_n = multi_noise(
                place[0] * 1.0 + place[2] * 0.16,
                place[1] * 1.0 - place[2] * 0.10,
                NoiseMode::Ridged,
                4,
                cr_s * 1.6,
                0.52,
                2.05,
                cr_s * 0.18,
                cr_s * 2.8,
                s + 37,
            );
            let fissure = 1.0 - smoothstep(0.0, 0.20, joint_n);
            // Clamp displacement to local cell safety margin so triangles never self-fold.
            let safe_amp = amplitude.min(local_cell * 1.35);
            disp += w * safe_amp * (0.62 * strata + 0.28 * (joint_n - 0.48) - 0.58 * fissure);
        }
    }
    if disp.abs() < 1e-4 {
        return [0.0, 0.0, 0.0];
    }
    // Displace strictly along the horizontal-biased 3D surface normal so cliffs actually overhang/jut!
    let n_horiz_len = (normal[0] * normal[0] + normal[1] * normal[1]).sqrt().max(1e-4);
    let nx = normal[0] / n_horiz_len;
    let ny = normal[1] / n_horiz_len;
    [
        (0.75 * normal[0] + 0.25 * nx) * disp,
        (0.75 * normal[1] + 0.25 * ny) * disp,
        0.55 * normal[2] * disp,
    ]
}

/// Builds the complete crack-free adaptive terrain mesh (plus optional bevelled hexagonal
/// basalt columns and SDF-baked 3D overhangs if requested by layers).
pub fn build_terrain_mesh(
    spec: &LandSpec,
    hf: &DualHeightField,
    rings: &[RingConfig],
) -> MeshBuild {
    build_terrain_mesh_result(spec, hf, rings).expect("terrain mesh build")
}

/// Fallible variant returning any `rendom-form` SDF overhang baking error cleanly.
pub fn build_terrain_mesh_result(
    spec: &LandSpec,
    hf: &DualHeightField,
    rings: &[RingConfig],
) -> Result<MeshBuild, Error> {
    let world_bend: Option<([f32; 2], f32)> = spec.layers.iter().rev().find_map(|l| {
        if let LayerSpec::Gravity {
            mode: GravityMode::UpwardBend,
            center,
            bend_curvature,
            ..
        } = l
            && bend_curvature.abs() > 1e-7
        {
            Some((*center, *bend_curvature))
        } else {
            None
        }
    });
    let tiles = build_balanced_quadtree(spec, hf, rings);
    let leaf_set: HashMap<QuadKey, ()> = tiles
        .iter()
        .map(|t| {
            (
                QuadKey {
                    depth: t.depth,
                    tx: t.tx,
                    ty: t.ty,
                },
                (),
            )
        })
        .collect();

    let n_cells = spec.lod.tile_cells as usize;
    let max_depth = tiles.iter().map(|t| t.depth).max().unwrap_or(0);
    let min_depth = tiles.iter().map(|t| t.depth).min().unwrap_or(0);
    let world = spec.world_bounds();
    let world_w = world[2] - world[0];
    let world_h = world[3] - world[1];
    // Finest integer vertex grid resolution across the entire world:
    let max_grid_steps: u64 = (1u64 << max_depth) * (n_cells as u64);

    // Precompute the minimum cell size incident to every vertex `(gx, gy)` and mark
    // ring-boundary / world-border vertices that stay un-snapped so seams across parts
    // and outer borders remain strictly collinear and crack-free.
    let mut min_cell_at: HashMap<(u64, u64), f32> = HashMap::new();
    let mut ring_mask_at: HashMap<(u64, u64), u64> = HashMap::new();
    for tile in &tiles {
        let step: u64 = 1u64 << (max_depth - tile.depth);
        let base_gx = (tile.tx as u64) * (n_cells as u64) * step;
        let base_gy = (tile.ty as u64) * (n_cells as u64) * step;
        let cell_m = ((tile.bounds[2] - tile.bounds[0]).min(tile.bounds[3] - tile.bounds[1]))
            / n_cells as f32;
        let rbit = 1u64 << (tile.ring.min(62));
        for iy in 0..=n_cells {
            let gy = base_gy + (iy as u64) * step;
            for ix in 0..=n_cells {
                let gx = base_gx + (ix as u64) * step;
                min_cell_at
                    .entry((gx, gy))
                    .and_modify(|c| *c = c.min(cell_m))
                    .or_insert(cell_m);
                *ring_mask_at.entry((gx, gy)).or_insert(0) |= rbit;
            }
        }
    }

    // Group tiles by ring so each ring becomes one clean Part with its own high-res UV map.
    let mut ring_tiles: BTreeMap<usize, Vec<&LeafTile>> = BTreeMap::new();
    for tile in &tiles {
        ring_tiles.entry(tile.ring).or_default().push(tile);
    }

    let mut corners: Vec<Corner> = Vec::new();
    let mut triangles: Vec<[u32; 3]> = Vec::new();
    let mut parts: Vec<Part> = Vec::new();
    let mut ring_uv_bounds: Vec<[f32; 4]> = Vec::new();
    let mut ring_indices: Vec<usize> = Vec::new();
    let drawn_crest_segs = crate::land::ridges::collect_crest_segments(spec);
    let has_drawn_ridges = !drawn_crest_segs.is_empty();

    for (ring_idx, rtiles) in ring_tiles {
        let mut rbounds = [f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
        for t in &rtiles {
            rbounds[0] = rbounds[0].min(t.bounds[0]);
            rbounds[1] = rbounds[1].min(t.bounds[1]);
            rbounds[2] = rbounds[2].max(t.bounds[2]);
            rbounds[3] = rbounds[3].max(t.bounds[3]);
        }
        let uv_w = (rbounds[2] - rbounds[0]).max(1e-3);
        let uv_h = (rbounds[3] - rbounds[1]).max(1e-3);

        // Weld vertices within this ring by exact global integer grid key `(gx, gy)`.
        let mut vert_map: HashMap<(u64, u64), u32> = HashMap::new();
        let first_tri = triangles.len() as u32;

        #[allow(clippy::too_many_arguments)]
        fn get_or_insert_vert(
            gx: u64,
            gy: u64,
            world: [f32; 4],
            world_w: f32,
            world_h: f32,
            max_grid_steps: u64,
            rbounds: [f32; 4],
            uv_w: f32,
            uv_h: f32,
            spec: &LandSpec,
            hf: &DualHeightField,
<<<<<<< HEAD
            world_bend: Option<([f32; 2], f32)>,
=======
            drawn_crest_segs: &[[f32; 4]],
            has_drawn_ridges: bool,
>>>>>>> main
            min_cell_at: &HashMap<(u64, u64), f32>,
            ring_mask_at: &HashMap<(u64, u64), u64>,
            vert_map: &mut HashMap<(u64, u64), u32>,
            corners: &mut Vec<Corner>,
        ) -> u32 {
            if let Some(&idx) = vert_map.get(&(gx, gy)) {
                return idx;
            }
            let x_raw = world[0] + (gx as f64 / max_grid_steps as f64) as f32 * world_w;
            let y_raw = world[1] + (gy as f64 / max_grid_steps as f64) as f32 * world_h;
            let on_world_edge = gx == 0 || gy == 0 || gx == max_grid_steps || gy == max_grid_steps;
            let on_ring_seam = ring_mask_at
                .get(&(gx, gy))
                .is_some_and(|m| m.count_ones() > 1);
            let local_cell = min_cell_at.get(&(gx, gy)).copied().unwrap_or(1.0);
            // When `LayerSpec::Ridges` crests are present, project vertices directly ONTO the exact
            // drawn crest polyline (`<= 0.46 * local_cell`, leaving `snap_to_ridge` off so adjacent
            // vertices can NEVER cross — 0 flipped triangles, continuous vertex row ON every crest!).
            let [x, y] = if on_world_edge || on_ring_seam {
                [x_raw, y_raw]
            } else if has_drawn_ridges {
                snap_to_drawn_crest(drawn_crest_segs, x_raw, y_raw, (0.46 * local_cell).min(12.0))
                    .unwrap_or([x_raw, y_raw])
            } else {
                snap_to_ridge(hf, x_raw, y_raw, (0.34 * local_cell).min(12.0))
            };
            let z = hf.height_at(x, y);
            let eps_scale = if has_drawn_ridges { 0.24 } else { 0.45 };
            let eps = (eps_scale * local_cell).min(hf.sample_eps(x, y)).max(0.20);
            let normal = hf.normal_at(x, y, eps);
            let mut place = [x, y, z];
            let mut normal = normal;
            if !on_world_edge {
                let off = rock_cliff_offset(spec, place, normal, local_cell);
                place[0] += off[0];
                place[1] += off[1];
                place[2] += off[2];
            }
            if let Some((bend_center, bend_k)) = world_bend {
                let (bp, bn) = bend_vertex_upward(place, normal, bend_center, bend_k);
                place = bp;
                normal = bn;
            }
            let u = ((x - rbounds[0]) / uv_w).clamp(0.0, 1.0);
            // glTF UV (0,0) is upper-left (+Y north in world space).
            let v = (1.0 - (y - rbounds[1]) / uv_h).clamp(0.0, 1.0);
            let idx = corners.len() as u32;
            corners.push(Corner {
                place,
                normal,
                uv: [u, v],
                colour: [1.0, 1.0, 1.0, 1.0],
            });
            vert_map.insert((gx, gy), idx);
            idx
        }

        for tile in rtiles {
            let coarse_left = neighbor_is_coarser(tile, -1, 0, &leaf_set);
            let coarse_right = neighbor_is_coarser(tile, 1, 0, &leaf_set);
            let coarse_bottom = neighbor_is_coarser(tile, 0, -1, &leaf_set);
            let coarse_top = neighbor_is_coarser(tile, 0, 1, &leaf_set);

            let step: u64 = 1u64 << (max_depth - tile.depth);
            let base_gx = (tile.tx as u64) * (n_cells as u64) * step;
            let base_gy = (tile.ty as u64) * (n_cells as u64) * step;

            macro_rules! vid {
                ($ix:expr, $iy:expr) => {
                    get_or_insert_vert(
                        base_gx + (($ix) as u64) * step,
                        base_gy + (($iy) as u64) * step,
                        world,
                        world_w,
                        world_h,
                        max_grid_steps,
                        rbounds,
                        uv_w,
                        uv_h,
                        spec,
                        hf,
<<<<<<< HEAD
                        world_bend,
=======
                        &drawn_crest_segs,
                        has_drawn_ridges,
>>>>>>> main
                        &min_cell_at,
                        &ring_mask_at,
                        &mut vert_map,
                        &mut corners,
                    )
                };
            }

            // Determine interior regular-grid range [x_lo..x_hi] x [y_lo..y_hi].
            // Any edge adjoining a coarser tile reserves its 1-cell border strip for exact
            // 45-45-90 2:1 transition triangles (eliminating every T-junction and crack!).
            let x_lo = usize::from(coarse_left);
            let x_hi = n_cells - usize::from(coarse_right);
            let y_lo = usize::from(coarse_bottom);
            let y_hi = n_cells - usize::from(coarse_top);

            // 1. Interior regular cells: choose the crest/ridge-aligned diagonal that minimizes
            // heightfield approximation error at the quad midpoint (zero sawtooth crests!).
            for iy in y_lo..y_hi {
                for ix in x_lo..x_hi {
                    let a = vid!(ix, iy);
                    let b = vid!(ix + 1, iy);
                    let c = vid!(ix + 1, iy + 1);
                    let d = vid!(ix, iy + 1);
                    let pa = corners[a as usize].place;
                    let pb = corners[b as usize].place;
                    let pc = corners[c as usize].place;
                    let pd = corners[d as usize].place;
                    let mx = 0.25 * (pa[0] + pb[0] + pc[0] + pd[0]);
                    let my = 0.25 * (pa[1] + pb[1] + pc[1] + pd[1]);
                    let z_mid = hf.height_at(mx, my);
                    let err_ac = (0.5 * (pa[2] + pc[2]) - z_mid).abs();
                    let err_bd = (0.5 * (pb[2] + pd[2]) - z_mid).abs();
                    let use_ac = if (err_ac - err_bd).abs() > 1e-3 {
                        err_ac < err_bd
                    } else {
                        (ix + iy) % 2 == 0
                    };
                    if use_ac {
                        triangles.push([a, b, c]);
                        triangles.push([a, c, d]);
                    } else {
                        triangles.push([a, b, d]);
                        triangles.push([b, c, d]);
                    }
                }
            }

            // 2. Bottom 2:1 transition strip (`iy = 0`, coarser neighbour at `-Y`).
            if coarse_bottom {
                let mut ix = 0;
                while ix < n_cells {
                    let p0 = vid!(ix, 0);
                    let p2 = vid!(ix + 2, 0);
                    let q1 = vid!(ix + 1, 1);
                    triangles.push([p0, p2, q1]);
                    if ix > 0 || !coarse_left {
                        let q0 = vid!(ix, 1);
                        triangles.push([p0, q1, q0]);
                    }
                    if ix + 2 < n_cells || !coarse_right {
                        let q2 = vid!(ix + 2, 1);
                        triangles.push([p2, q2, q1]);
                    }
                    ix += 2;
                }
            }

            // 3. Top 2:1 transition strip (`iy = n_cells - 1`, coarser neighbour at `+Y`).
            if coarse_top {
                let mut ix = 0;
                while ix < n_cells {
                    let p0 = vid!(ix, n_cells);
                    let p2 = vid!(ix + 2, n_cells);
                    let q1 = vid!(ix + 1, n_cells - 1);
                    triangles.push([p2, p0, q1]);
                    if ix > 0 || !coarse_left {
                        let q0 = vid!(ix, n_cells - 1);
                        triangles.push([p0, q0, q1]);
                    }
                    if ix + 2 < n_cells || !coarse_right {
                        let q2 = vid!(ix + 2, n_cells - 1);
                        triangles.push([p2, q1, q2]);
                    }
                    ix += 2;
                }
            }

            // 4. Left 2:1 transition strip (`ix = 0`, coarser neighbour at `-X`).
            if coarse_left {
                let mut iy = 0;
                while iy < n_cells {
                    let p0 = vid!(0, iy);
                    let p2 = vid!(0, iy + 2);
                    let q1 = vid!(1, iy + 1);
                    triangles.push([p2, p0, q1]);
                    if iy > 0 || !coarse_bottom {
                        let q0 = vid!(1, iy);
                        triangles.push([p0, q0, q1]);
                    }
                    if iy + 2 < n_cells || !coarse_top {
                        let q2 = vid!(1, iy + 2);
                        triangles.push([p2, q1, q2]);
                    }
                    iy += 2;
                }
            }

            // 5. Right 2:1 transition strip (`ix = n_cells - 1`, coarser neighbour at `+X`).
            if coarse_right {
                let mut iy = 0;
                while iy < n_cells {
                    let p0 = vid!(n_cells, iy);
                    let p2 = vid!(n_cells, iy + 2);
                    let q1 = vid!(n_cells - 1, iy + 1);
                    triangles.push([p0, p2, q1]);
                    if iy > 0 || !coarse_bottom {
                        let q0 = vid!(n_cells - 1, iy);
                        triangles.push([p0, q1, q0]);
                    }
                    if iy + 2 < n_cells || !coarse_top {
                        let q2 = vid!(n_cells - 1, iy + 2);
                        triangles.push([p2, q2, q1]);
                    }
                    iy += 2;
                }
            }
        }

        let count = triangles.len() as u32 - first_tri;
        if count > 0 {
            // If RockCliff normal displacement ran, recompute crisp area-weighted vertex normals
            // on displaced cliff vertices so 3D strata ledges & rock facets catch crisp raking light!
            let has_cliff = spec.layers.iter().any(|l| matches!(l, LayerSpec::RockCliff { .. }));
            if has_cliff {
                let mut accum: HashMap<u32, Vec3> = HashMap::new();
                for &[a, b, c] in &triangles[first_tri as usize..] {
                    let pa = corners[a as usize].place;
                    let pb = corners[b as usize].place;
                    let pc = corners[c as usize].place;
                    let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
                    let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
                    let fn_v = [
                        e1[1] * e2[2] - e1[2] * e2[1],
                        e1[2] * e2[0] - e1[0] * e2[2],
                        e1[0] * e2[1] - e1[1] * e2[0],
                    ];
                    for vi in [a, b, c] {
                        accum
                            .entry(vi)
                            .and_modify(|n| {
                                n[0] += fn_v[0];
                                n[1] += fn_v[1];
                                n[2] += fn_v[2];
                            })
                            .or_insert(fn_v);
                    }
                }
                for (vi, n) in accum {
                    let c = &mut corners[vi as usize];
                    let slope_deg = c.normal[2].clamp(0.0, 1.0).acos().to_degrees();
                    let blend = smoothstep(32.0, 44.0, slope_deg);
                    if blend > 0.01 {
                        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                        if len > 1e-6 {
                            let rn = [n[0] / len, n[1] / len, n[2] / len];
                            let mx = c.normal[0] * (1.0 - blend) + rn[0] * blend;
                            let my = c.normal[1] * (1.0 - blend) + rn[1] * blend;
                            let mz = c.normal[2] * (1.0 - blend) + rn[2] * blend;
                            let ml = (mx * mx + my * my + mz * mz).sqrt().max(1e-6);
                            c.normal = [mx / ml, my / ml, mz / ml];
                        }
                    }
                }
            }
            let mat_idx = parts.len() as u32;
            parts.push(Part {
                node: rings[ring_idx].name.clone(),
                material: mat_idx,
                first: first_tri,
                count,
                cut: false,
            });
            ring_uv_bounds.push(rbounds);
            ring_indices.push(ring_idx);
        }
    }

    // Record end of terrain surface triangles before optional basalt/overhang overlays.
    let terrain_tri_end = triangles.len();

    // Optional bevelled star-free hexagonal basalt column prisms (third procedural showpiece).
    let mut column_count = 0usize;
    let mut has_basalt_columns = false;
    let basalt_first_tri = triangles.len() as u32;
    for (layer_idx, layer) in spec.layers.iter().enumerate() {
        if let LayerSpec::Basalt {
            cell_size,
            height,
            step,
            bevel,
            at,
            radius,
            falloff,
            add_columns: true,
        } = layer
        {
            let layer_seed = spec.seed.wrapping_add((layer_idx as u32).wrapping_mul(9973));
            column_count += emit_basalt_columns(
                hf,
                *cell_size,
                *height,
                *step,
                *bevel,
                *at,
                *radius,
                *falloff,
                layer_seed,
                &mut corners,
                &mut triangles,
            );
        }
    }
    let basalt_tri_count = triangles.len() as u32 - basalt_first_tri;
    if basalt_tri_count > 0 {
        has_basalt_columns = true;
        let mat_idx = parts.len() as u32;
        parts.push(Part {
            node: "basalt_columns".to_owned(),
            material: mat_idx,
            first: basalt_first_tri,
            count: basalt_tri_count,
            cut: false,
        });
    }

    // Optional 3D overhanging rock formations baked via `rendom-form` dual contouring.
    let mut overhang_count = 0usize;
    let mut overhang_max_error = 0.0f32;
    let mut has_overhangs = false;
    let overhang_first_tri = triangles.len() as u32;
    for (layer_idx, layer) in spec.layers.iter().enumerate() {
        if let LayerSpec::Overhang {
            form,
            at,
            elevation,
            scale,
            count,
            yaw_degrees,
            cell,
            seed_offset,
            ..
        } = layer
        {
            let layer_seed = spec
                .seed
                .wrapping_add((layer_idx as u32).wrapping_mul(9973))
                .wrapping_add(*seed_offset);
            let baked = bake_overhang_layer(
                hf,
                *form,
                *at,
                *elevation,
                *scale,
                *count,
                *yaw_degrees,
                *cell,
                layer_seed,
            )?;
            let base_v = corners.len() as u32;
            if let Some((bend_center, bend_k)) = world_bend {
                for mut c in baked.corners {
                    let (bp, bn) = bend_vertex_upward(c.place, c.normal, bend_center, bend_k);
                    c.place = bp;
                    c.normal = bn;
                    corners.push(c);
                }
            } else {
                corners.extend(baked.corners);
            }
            for [a, b, c] in baked.triangles {
                triangles.push([base_v + a, base_v + b, base_v + c]);
            }
            overhang_count += baked.formations;
            overhang_max_error = overhang_max_error.max(baked.max_sdf_error);
        }
    }
    let overhang_tri_count = triangles.len() as u32 - overhang_first_tri;
    if overhang_tri_count > 0 {
        has_overhangs = true;
        let mat_idx = parts.len() as u32;
        parts.push(Part {
            node: "overhang_rock".to_owned(),
            material: mat_idx,
            first: overhang_first_tri,
            count: overhang_tri_count,
            cut: false,
        });
    }

    let min_cell_m =
        (world_w.max(world_h)) / (((1u64 << max_depth) * n_cells as u64).max(1) as f32);
    let max_cell_m =
        (world_w.max(world_h)) / (((1u64 << min_depth) * n_cells as u64).max(1) as f32);

    Ok(MeshBuild {
        corners,
        triangles,
        parts,
        ring_uv_bounds,
        ring_indices,
        has_basalt_columns,
        has_overhangs,
        overhang_count,
        overhang_max_error,
        terrain_tri_end,
        world_bend,
        tile_count: tiles.len(),
        min_depth,
        max_depth,
        min_cell_m,
        max_cell_m,
        column_count,
    })
}

/// Emits crisp, bevelled, star-free hexagonal basalt prisms seated into the terrain:
/// clustered cathedral organ-pipe groups with strong height variation, varied pillar widths,
/// cleaved/tilted fractured caps, and fallen broken basalt columns lying at the amphitheatre foot.
#[allow(clippy::too_many_arguments)]
fn emit_basalt_columns(
    hf: &DualHeightField,
    cell_size: f32,
    height: f32,
    step: f32,
    bevel: f32,
    at: [f32; 2],
    radius: f32,
    falloff: f32,
    seed: u32,
    corners: &mut Vec<Corner>,
    triangles: &mut Vec<[u32; 3]>,
) -> usize {
    use crate::land::height::{hash2, perlin2};

    let s = cell_size.max(0.4);
    let max_q = ((radius + falloff) / (s * 1.4)).ceil() as i32;
    let mut emitted = 0usize;

    // Precompute 6 pointy-top hex unit directions.
    let hex_dirs: [[f32; 2]; 6] = std::array::from_fn(|k| {
        let a = (k as f32 * 60.0 + 30.0).to_radians();
        [a.cos(), a.sin()]
    });

    // Helper: emit one bevelled star-free hex prism given centre, orientation frame, radius, height, bevel, cap slope, colours.
    #[allow(clippy::too_many_arguments)]
    let emit_prism = |base_pos: Vec3,
                      ax_x: Vec3,
                      ax_y: Vec3,
                      ax_z: Vec3,
                      r_out: f32,
                      bev: f32,
                      len: f32,
                      cap_slope: [f32; 2],
                      col_top: [f32; 4],
                      col_side: [f32; 4],
                      corners: &mut Vec<Corner>,
                      triangles: &mut Vec<[u32; 3]>| {
        let r_in = (r_out - bev).max(0.18 * r_out);
        let to_world = |lx: f32, ly: f32, lz: f32| -> Vec3 {
            [
                base_pos[0] + ax_x[0] * lx + ax_y[0] * ly + ax_z[0] * lz,
                base_pos[1] + ax_x[1] * lx + ax_y[1] * ly + ax_z[1] * lz,
                base_pos[2] + ax_x[2] * lx + ax_y[2] * ly + ax_z[2] * lz,
            ]
        };
        let dir_world = |lx: f32, ly: f32, lz: f32| -> Vec3 {
            let v = [
                ax_x[0] * lx + ax_y[0] * ly + ax_z[0] * lz,
                ax_x[1] * lx + ax_y[1] * ly + ax_z[1] * lz,
                ax_x[2] * lx + ax_y[2] * ly + ax_z[2] * lz,
            ];
            let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
            [v[0] / l, v[1] / l, v[2] / l]
        };
        let top_z_at = |lx: f32, ly: f32| -> f32 { len + cap_slope[0] * lx + cap_slope[1] * ly };
        let cap_n = dir_world(-cap_slope[0], -cap_slope[1], 1.0);

        // Star-free 4-triangle top cap: map UVs into upper half of basalt atlas (v in [0.04, 0.44])
        // with per-column UV jitter so yellow-olive coastal lichen varies naturally across every cap!
        let cap_u0 = 0.25 + 0.48 * (base_pos[0] * 0.071).sin().abs();
        let cap_v0 = 0.24;
        let cap_base = corners.len() as u32;
        for k in 0..6 {
            let lx = hex_dirs[k][0] * r_in;
            let ly = hex_dirs[k][1] * r_in;
            corners.push(Corner {
                place: to_world(lx, ly, top_z_at(lx, ly)),
                normal: cap_n,
                uv: [
                    (cap_u0 + 0.18 * hex_dirs[k][0]).clamp(0.02, 0.98),
                    (cap_v0 + 0.18 * hex_dirs[k][1]).clamp(0.02, 0.46),
                ],
                colour: col_top,
            });
        }
        triangles.push([cap_base, cap_base + 1, cap_base + 2]);
        triangles.push([cap_base, cap_base + 2, cap_base + 5]);
        triangles.push([cap_base + 2, cap_base + 3, cap_base + 5]);
        triangles.push([cap_base + 3, cap_base + 4, cap_base + 5]);

        // Chamfered 45° bevel ring + 6 flat prism walls (with horizontal cooling cracks + wet waterline).
        let top_world_z = base_pos[2] + ax_z[2] * len;
        let bot_world_z = base_pos[2];
        // Map wall bottom into glossy wet splash zone (v=0.98) whenever the base touches/approaches water (z <= 2.2 m).
        let v_bot = if bot_world_z <= 2.2 && top_world_z > -0.5 {
            0.98
        } else {
            0.82
        };
        let v_top = if top_world_z <= 1.8 { 0.87 } else { 0.51 };
        for k in 0..6 {
            let k1 = (k + 1) % 6;
            let lx0_i = hex_dirs[k][0] * r_in;
            let ly0_i = hex_dirs[k][1] * r_in;
            let lx1_i = hex_dirs[k1][0] * r_in;
            let ly1_i = hex_dirs[k1][1] * r_in;
            let lx0_o = hex_dirs[k][0] * r_out;
            let ly0_o = hex_dirs[k][1] * r_out;
            let lx1_o = hex_dirs[k1][0] * r_out;
            let ly1_o = hex_dirs[k1][1] * r_out;

            let p0_in = to_world(lx0_i, ly0_i, top_z_at(lx0_i, ly0_i));
            let p1_in = to_world(lx1_i, ly1_i, top_z_at(lx1_i, ly1_i));
            let p0_out = to_world(lx0_o, ly0_o, top_z_at(lx0_o, ly0_o) - bev);
            let p1_out = to_world(lx1_o, ly1_o, top_z_at(lx1_o, ly1_o) - bev);
            let p0_bot = to_world(lx0_o, ly0_o, 0.0);
            let p1_bot = to_world(lx1_o, ly1_o, 0.0);

            let fn_xy = [
                0.5 * (hex_dirs[k][0] + hex_dirs[k1][0]),
                0.5 * (hex_dirs[k][1] + hex_dirs[k1][1]),
            ];
            let fn_len = (fn_xy[0] * fn_xy[0] + fn_xy[1] * fn_xy[1]).sqrt().max(1e-6);
            let nx = fn_xy[0] / fn_len;
            let ny = fn_xy[1] / fn_len;
            let bn = dir_world(nx * 0.707_106_8, ny * 0.707_106_8, 0.707_106_8);
            let sn = dir_world(nx, ny, 0.0);

            let u0 = (k as f32) / 6.0;
            let u1 = ((k + 1) as f32) / 6.0;
            let b0 = corners.len() as u32;
            corners.push(Corner { place: p0_in, normal: bn, uv: [u0, 0.44], colour: col_top });
            corners.push(Corner { place: p1_in, normal: bn, uv: [u1, 0.44], colour: col_top });
            corners.push(Corner { place: p1_out, normal: bn, uv: [u1, 0.47], colour: col_top });
            corners.push(Corner { place: p0_out, normal: bn, uv: [u0, 0.47], colour: col_top });
            triangles.push([b0, b0 + 3, b0 + 2]);
            triangles.push([b0, b0 + 2, b0 + 1]);

            let s0 = corners.len() as u32;
            corners.push(Corner { place: p0_out, normal: sn, uv: [u0, v_top], colour: col_side });
            corners.push(Corner { place: p1_out, normal: sn, uv: [u1, v_top], colour: col_side });
            corners.push(Corner { place: p1_bot, normal: sn, uv: [u1, v_bot], colour: col_side });
            corners.push(Corner { place: p0_bot, normal: sn, uv: [u0, v_bot], colour: col_side });
            triangles.push([s0, s0 + 3, s0 + 2]);
            triangles.push([s0, s0 + 2, s0 + 1]);
        }
    };

    for rr in -max_q..=max_q {
        for rq in -max_q..=max_q {
            let lx_base = s * 3.0f32.sqrt() * (rq as f32 + 0.5 * rr as f32);
            let ly_base = s * 1.5 * rr as f32;
            let dist = (lx_base * lx_base + ly_base * ly_base).sqrt();
            if dist > radius * 0.96 {
                continue;
            }
            // Subtle organic jitter + varied column girth so widths aren't mechanically uniform.
            let h1 = hash2(rq, rr, seed + 17);
            let h2 = hash2(rq, rr, seed + 53);
            let h3 = hash2(rq, rr, seed + 97);
            let h4 = hash2(rq, rr, seed + 151);
            let jitter_x = (h1 - 0.5) * s * 0.16;
            let jitter_y = (h2 - 0.5) * s * 0.16;
            let lx = lx_base + jitter_x;
            let ly = ly_base + jitter_y;
            let wx = at[0] + lx;
            let wy = at[1] + ly;

            let (_, _, cell_h) = hex_cell(lx, ly, s, seed);
            let ground_z = hf.height_at(wx, wy);

            // Clustered cathedral organ-pipe height groups with dramatic tall spire clusters!
            let group_n = 0.5 + 0.5 * perlin2(lx / (radius * 0.32), ly / (radius * 0.32), seed + 211);
            let spire_boost = smoothstep(0.62, 0.88, group_n) * 0.85;
            let group_tier = (group_n * 3.2).floor() / 3.2;
            let back_rise = smoothstep(-0.65, 0.85, ly / radius.max(1.0));
            let env = 1.0 - smoothstep(radius * 0.62, radius, dist);

            // Leave a few eroded pockets / amphitheatre cove steps low in front (-Y).
            let cove_cut = smoothstep(-0.85, -0.15, ly / radius.max(1.0));
            let cluster_h = height
                * (0.10 + 0.62 * back_rise * cove_cut + (0.68 * group_tier * group_n + spire_boost))
                + (cell_h - 0.5) * step * 3.0;
            let top_raw = ground_z + (cluster_h * env).max(0.25);
            let top_z = (top_raw / step.max(0.2)).round() * step.max(0.2) + (cell_h - 0.5) * 0.25;
            let bot_z = ground_z - (height * 0.42).max(4.0);
            let col_len = top_z - bot_z;
            if col_len <= bevel * 3.0 {
                continue;
            }

            // Wider variation in pillar girth: 0.72..1.18 * cell_size (taller spires slightly bolder).
            let r_outer = s * (0.72 + 0.36 * h3 + 0.14 * spire_boost);
            let bev = bevel.clamp(0.03, r_outer * 0.26);

            // Broken angled fracture caps on ~28% of columns; subtle geological tilt (2-6 deg) on ~20%.
            let cap_slope = if h4 > 0.72 {
                let ang = h1 * std::f32::consts::TAU;
                let tilt_tan = (10.0 + 18.0 * h2).to_radians().tan();
                [ang.cos() * tilt_tan, ang.sin() * tilt_tan]
            } else {
                [0.0, 0.0]
            };

            let (ax_x, ax_y, ax_z) = if h3 > 0.80 && dist > radius * 0.25 {
                let tilt_rad = (2.5 + 4.5 * h4).to_radians();
                let dir_len = dist.max(1e-3);
                // Tilt slightly outward/toward the cove (-Y / outward radial).
                let tx = (lx / dir_len) * 0.5;
                let ty = -0.866;
                let tl = (tx * tx + ty * ty).sqrt();
                let ux = tx / tl;
                let uy = ty / tl;
                let st = tilt_rad.sin();
                let ct = tilt_rad.cos();
                let az = [ux * st, uy * st, ct];
                let ax = [1.0 - az[0] * az[0], -az[0] * az[1], -az[0] * az[2]];
                let axl = (ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]).sqrt().max(1e-6);
                let ax = [ax[0] / axl, ax[1] / axl, ax[2] / axl];
                let ay = [
                    az[1] * ax[2] - az[2] * ax[1],
                    az[2] * ax[0] - az[0] * ax[2],
                    az[0] * ax[1] - az[1] * ax[0],
                ];
                (ax, ay, az)
            } else {
                ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
            };

            let shade = 0.65 + 0.50 * cell_h;
            let moss = if top_z < height * 0.55 && cell_h > 0.65 { 0.10 } else { 0.0 };
            let col_top = [shade * 0.92, shade * (0.95 + moss), shade * 1.0, 1.0];
            let col_side = [shade * 0.72, shade * 0.75, shade * 0.80, 1.0];

            emit_prism(
                [wx, wy, bot_z],
                ax_x,
                ax_y,
                ax_z,
                r_outer,
                bev,
                col_len,
                cap_slope,
                col_top,
                col_side,
                corners,
                triangles,
            );
            emitted += 1;
        }
    }

    // Emit 4 fallen, broken hexagonal basalt pillars lying dramatically at the foreground foot (-Y cove).
    let fallen_specs: [(f32, f32, f32, f32, f32); 4] = [
        (-0.26, -0.78, 22.0, 3.6, 1.05),
        (0.14, -0.84, -34.0, 4.4, 0.95),
        (-0.08, -0.92, 68.0, 3.1, 0.88),
        (0.32, -0.70, -12.0, 4.0, 1.10),
    ];
    for (idx, &(fx_f, fy_f, yaw_deg, len_mult, rad_mult)) in fallen_specs.iter().enumerate() {
        let wx = at[0] + fx_f * radius;
        let wy = at[1] + fy_f * radius;
        let r_f = s * rad_mult;
        let len_f = s * len_mult;
        let gz = hf.height_at(wx, wy);
        let yrad = yaw_deg.to_radians();
        let pitch = (4.0 + idx as f32 * 3.0).to_radians();
        // Column axis `az` lies nearly horizontal along yaw_deg (fallen on its side!).
        let az = [yrad.cos() * pitch.cos(), yrad.sin() * pitch.cos(), pitch.sin()];
        let ax = [-yrad.sin(), yrad.cos(), 0.0];
        let ay = [
            az[1] * ax[2] - az[2] * ax[1],
            az[2] * ax[0] - az[0] * ax[2],
            az[0] * ax[1] - az[1] * ax[0],
        ];
        emit_prism(
            [wx - 0.5 * len_f * az[0], wy - 0.5 * len_f * az[1], gz + r_f * 0.55],
            ax,
            ay,
            az,
            r_f,
            bevel.clamp(0.04, r_f * 0.22),
            len_f,
            [0.24, -0.10],
            [0.82, 0.85, 0.88, 1.0],
            [0.64, 0.67, 0.72, 1.0],
            corners,
            triangles,
        );
        emitted += 1;
    }

    emitted
}

/// Topological integrity report for a terrain mesh (cracks, T-junctions, star fans).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TerrainIntegrity {
    /// Number of interior unmatched half-edges (must be `0` for a crack-free surface).
    pub interior_cracks: usize,
    /// Number of vertices with valence `> 10` (stars, must be `0`).
    pub star_vertices: usize,
    /// Maximum vertex valence across the terrain surface.
    pub max_valence: usize,
}

/// Verifies that the terrain mesh (ignoring optional basalt column / overhang overlays) has zero cracks
/// between tiles/rings and zero star vertices.
pub fn verify_terrain_integrity(
    corners: &[Corner],
    triangles: &[[u32; 3]],
    world_bounds: [f32; 4],
) -> TerrainIntegrity {
    verify_terrain_integrity_with_bend(corners, triangles, world_bounds, None)
}

/// Same as [`verify_terrain_integrity`], accounting for an optional upward world bend on the far border.
pub fn verify_terrain_integrity_with_bend(
    corners: &[Corner],
    triangles: &[[u32; 3]],
    world_bounds: [f32; 4],
    world_bend: Option<([f32; 2], f32)>,
) -> TerrainIntegrity {
    // Quantize positions to 0.1 mm to weld across ring part boundaries identically.
    let quant = |p: Vec3| -> (i64, i64, i64) {
        (
            (p[0] as f64 * 10_000.0).round() as i64,
            (p[1] as f64 * 10_000.0).round() as i64,
            (p[2] as f64 * 10_000.0).round() as i64,
        )
    };
    let mut pos_to_id: HashMap<(i64, i64, i64), u32> = HashMap::new();
    let mut id_to_pos: Vec<Vec3> = Vec::new();
    let mut remap = |idx: u32| -> u32 {
        let p = corners[idx as usize].place;
        let q = quant(p);
        *pos_to_id.entry(q).or_insert_with(|| {
            let id = id_to_pos.len() as u32;
            id_to_pos.push(p);
            id
        })
    };

    let mut edge_counts: HashMap<(u32, u32), usize> = HashMap::new();
    let mut valence: HashMap<u32, usize> = HashMap::new();
    for &[a, b, c] in triangles {
        let va = remap(a);
        let vb = remap(b);
        let vc = remap(c);
        for &(u, v) in &[(va, vb), (vb, vc), (vc, va)] {
            let key = if u < v { (u, v) } else { (v, u) };
            *edge_counts.entry(key).or_insert(0) += 1;
        }
        *valence.entry(va).or_insert(0) += 1;
        *valence.entry(vb).or_insert(0) += 1;
        *valence.entry(vc).or_insert(0) += 1;
    }

    let eps = 0.05 * ((world_bounds[2] - world_bounds[0]).max(world_bounds[3] - world_bounds[1]) / 1000.0).max(0.01);
    let on_outer_border = |p: Vec3| -> bool {
        if (p[0] - world_bounds[0]).abs() <= eps
            || (p[0] - world_bounds[2]).abs() <= eps
            || (p[1] - world_bounds[1]).abs() <= eps
            || (p[1] - world_bounds[3]).abs() <= eps
        {
            return true;
        }
        if let Some((bend_center, bend_k)) = world_bend {
            let k = bend_k.abs();
            let d_far = world_bounds[3] - bend_center[1];
            if d_far > 0.0 && k > 1e-7 {
                // On the bent cylinder, the far border `y = world_bounds[3]` lies at angle `theta_far`.
                let ramp = smoothstep(0.0, 45.0, d_far);
                let theta_far = (d_far * k * (0.2 + 0.8 * ramp)).min(1.42);
                let r = 1.0 / k;
                let dy = p[1] - bend_center[1];
                let dz = r - p[2];
                let theta_p = dy.atan2(dz);
                if (theta_p - theta_far).abs() <= 0.015 {
                    return true;
                }
            }
        }
        false
    };

    let mut interior_cracks = 0usize;
    for (&(u, v), &count) in &edge_counts {
        if count == 1 {
            let pu = id_to_pos[u as usize];
            let pv = id_to_pos[v as usize];
            if !(on_outer_border(pu) && on_outer_border(pv)) {
                interior_cracks += 1;
            }
        }
    }

    let mut max_valence = 0usize;
    let mut star_vertices = 0usize;
    for &v in valence.values() {
        max_valence = max_valence.max(v);
        if v > 10 {
            star_vertices += 1;
        }
    }

    TerrainIntegrity {
        interior_cracks,
        star_vertices,
        max_valence,
    }
}
