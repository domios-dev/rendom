//! Camera-adaptive coarse-to-fine 2:1 balanced octree dual contouring.
//!
//! Cells are sized to roughly half a pixel at their nearest distance to the camera path (and 4x coarser outside
//! all camera frustums so off-screen objects still cast sharp shadows). Flat areas stop at 8x their target cell
//! size after a two-stage on-plane check (4x4 probes at ~1 px spacing, then 8x8 probes at ~0.5 px spacing),
//! while joints, creases, and curved features subdivide down to the target cell size.

use crate::contour::{
    Cell, Crossing, Surface, ask_chunked, inside, meet, onto, sharpen, slopes, too_many, unit, weld,
};
use crate::{Form, Said};
use rayon::prelude::*;
use rendom_core::Error;
use rendom_core::Failure;
use rendom_core::math::{Vec3, add, cross, dot, scale, sub};
use std::collections::{HashMap, HashSet};

/// Hard ceiling on active surface leaves (~400 B/leaf peak -> <= 2.4 GB RAM).
pub(crate) const MOST_LEAVES: usize = 6_000_000;

/// One camera viewpoint used to size octree cells by projected pixel size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct View {
    pub pos: Vec3,
    pub forward: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub tan_half_x: f32,
    pub tan_half_y: f32,
    pub shift: [f32; 2],
    /// World metres per vertical pixel at 1 m distance (`2 * tan(vfov / 2) / height_px`).
    pub pixel_at_one: f32,
}

impl View {
    /// Builds a camera view from position, target, vertical field of view in degrees, width/height aspect,
    /// lens shift, and vertical resolution in pixels. Returns `None` if `pos == target` or `height_px == 0`.
    pub fn new(pos: Vec3, target: Vec3, vfov_deg: f32, aspect: f32, shift: [f32; 2], height_px: u32) -> Option<Self> {
        if height_px == 0 || !vfov_deg.is_finite() || vfov_deg <= 0.0 || vfov_deg >= 180.0 || aspect <= 0.0 {
            return None;
        }
        let fwd = unit(sub(target, pos));
        if fwd == [0.0; 3] {
            return None;
        }
        let world_up = if fwd[2].abs() < 0.999 { [0.0, 0.0, 1.0] } else { [0.0, 1.0, 0.0] };
        let right = unit(cross(fwd, world_up));
        let up = cross(right, fwd);
        let tan_half_y = (0.5 * vfov_deg.to_radians()).tan();
        let tan_half_x = tan_half_y * aspect;
        let pixel_at_one = 2.0 * tan_half_y / height_px as f32;
        Some(Self { pos, forward: fwd, right, up, tan_half_x, tan_half_y, shift, pixel_at_one })
    }

    /// Expresses this world-space view in the local space of an object placed at `at` with orientation `turn`.
    pub fn in_local(&self, at: Vec3, turn: rendom_core::math::Turn) -> Self {
        use rendom_core::math::rotate_back;
        Self {
            pos: rotate_back(turn, sub(self.pos, at)),
            forward: rotate_back(turn, self.forward),
            right: rotate_back(turn, self.right),
            up: rotate_back(turn, self.up),
            ..*self
        }
    }

    /// Euclidean distance from the camera to the nearest point of the axis-aligned box `[low, high]`.
    pub fn nearest_distance(&self, low: Vec3, high: Vec3) -> f32 {
        let clamped: Vec3 = std::array::from_fn(|i| self.pos[i].clamp(low[i], high[i]));
        let d = sub(clamped, self.pos);
        dot(d, d).sqrt()
    }

    /// True when the axis-aligned box `[low, high]` overlaps this view's frustum (conservative bounding sphere test).
    pub fn in_frustum(&self, low: Vec3, high: Vec3) -> bool {
        let mid = scale(add(low, high), 0.5);
        let half = sub(high, mid);
        let rad = dot(half, half).sqrt();
        let v = sub(mid, self.pos);
        let z = dot(v, self.forward);
        if z + rad <= 0.0 {
            return false;
        }
        let zc = z.max(0.1);
        let x = dot(v, self.right);
        let y = dot(v, self.up);
        let rx = rad * (1.0 + self.tan_half_x * self.tan_half_x).sqrt();
        let ry = rad * (1.0 + self.tan_half_y * self.tan_half_y).sqrt();
        (x - self.shift[0] * 2.0 * zc * self.tan_half_x).abs() <= zc * self.tan_half_x + rx
            && (y - self.shift[1] * 2.0 * zc * self.tan_half_y).abs() <= zc * self.tan_half_y + ry
    }

    /// Desired cell size in metres for the axis-aligned box `[low, high]`:
    /// half a pixel at nearest distance inside the frustum, and 4x coarser outside (for shadows).
    pub fn want(&self, low: Vec3, high: Vec3, min_cell: f32, max_cell: f32) -> f32 {
        let dist = self.nearest_distance(low, high);
        let half_px = 0.5 * dist * self.pixel_at_one;
        let target = if self.in_frustum(low, high) { half_px } else { 4.0 * half_px };
        target.clamp(min_cell, max_cell)
    }
}

/// Minimum desired cell size across all camera views.
pub fn want_of(views: &[View], low: Vec3, high: Vec3, min_cell: f32, max_cell: f32) -> f32 {
    views.iter().fold(max_cell, |best, v| best.min(v.want(low, high, min_cell, max_cell))).clamp(min_cell, max_cell)
}

/// Nearest distance from any camera view to the box `[low, high]`.
pub fn nearest_of(views: &[View], low: Vec3, high: Vec3) -> f32 {
    views.iter().fold(f32::MAX, |best, v| best.min(v.nearest_distance(low, high)))
}

#[derive(Debug, Clone, Copy)]
struct Leaf {
    size: i32,
    mask: u8,
}

type Which = (Cell, i32);

struct OctGrid {
    origin: Vec3,
    h: f32,
    max_steps: i32,
    limit: Cell,
}

impl OctGrid {
    fn place(&self, at: Cell) -> Vec3 {
        std::array::from_fn(|i| self.origin[i] + at[i] as f32 * self.h)
    }

    fn in_bounds(&self, at: Cell) -> bool {
        (0..3).all(|i| at[i] >= 0 && at[i] < self.limit[i])
    }
}

fn corner_of(low: Cell, size: i32, k: usize) -> Cell {
    [low[0] + size * (k as i32 & 1), low[1] + size * ((k as i32 >> 1) & 1), low[2] + size * ((k as i32 >> 2) & 1)]
}

fn mask_bit(mask: u8, local: [i32; 3]) -> bool {
    let k = (local[0] & 1) | ((local[1] & 1) << 1) | ((local[2] & 1) << 2);
    (mask >> k) & 1 != 0
}

/// Finds the leaf covering cell coordinate `at` (in finest `h` units).
fn lookup(leaves: &HashMap<Cell, Leaf>, max_steps: i32, at: Cell) -> Option<Which> {
    let mut s = 1;
    while s <= max_steps {
        let key = at.map(|x| x.div_euclid(s) * s);
        if let Some(leaf) = leaves.get(&key)
            && leaf.size == s
        {
            return Some((key, s));
        }
        s <<= 1;
    }
    None
}

/// Fits a linear field `d(p) = d_mid + dot(g, p - mid)` to the 8 corners of a cube.
/// Returns `Some((p0, unit_normal, grad_len))` if all 8 corners belong to `ours`, the gradient is non-degenerate,
/// and the corner residuals fit within `tol_frac * want * grad_len`.
fn linear_plane(c_low: Vec3, wide: f32, corners: &[Said; 8], want: f32) -> Option<(Vec3, Vec3, f32)> {
    if !corners.iter().all(|s| s.ours) {
        return None;
    }
    let d: [f32; 8] = corners.map(|s| s.distance);
    let gx = 0.25 * ((d[1] - d[0]) + (d[3] - d[2]) + (d[5] - d[4]) + (d[7] - d[6])) / wide;
    let gy = 0.25 * ((d[2] - d[0]) + (d[3] - d[1]) + (d[6] - d[4]) + (d[7] - d[5])) / wide;
    let gz = 0.25 * ((d[4] - d[0]) + (d[5] - d[1]) + (d[6] - d[2]) + (d[7] - d[3])) / wide;
    let g = [gx, gy, gz];
    let glen = dot(g, g).sqrt();
    if glen < 0.35 || glen > 3.0 {
        return None;
    }
    let d_mid = d.iter().sum::<f32>() * 0.125;
    let half = 0.5 * wide;
    let tol = 0.15 * want * glen;
    for (k, &dk) in d.iter().enumerate() {
        let off = [
            if k & 1 != 0 { half } else { -half },
            if k & 2 != 0 { half } else { -half },
            if k & 4 != 0 { half } else { -half },
        ];
        if (dk - (d_mid + dot(g, off))).abs() > tol {
            return None;
        }
    }
    let mid = add(c_low, [half; 3]);
    let n = scale(g, 1.0 / glen);
    let p0 = sub(mid, scale(n, d_mid / glen));
    Some((p0, n, glen))
}

/// Generates `grid_n x grid_n` probe points on the plane `(p0, n)` strictly inside `[c_low, c_low + wide]`,
/// projected along the dominant axis of `n` so spacing is uniform (`<= wide / grid_n` per coordinate).
fn plane_probes(c_low: Vec3, wide: f32, p0: Vec3, n: Vec3, grid_n: usize, out: &mut Vec<Vec3>) -> usize {
    let ax = if n[0].abs() >= n[1].abs() && n[0].abs() >= n[2].abs() {
        0
    } else if n[1].abs() >= n[2].abs() {
        1
    } else {
        2
    };
    let (u, v) = ((ax + 1) % 3, (ax + 2) % 3);
    let before = out.len();
    let inv = wide / grid_n as f32;
    let na = n[ax];
    for i in 0..grid_n {
        let pu = c_low[u] + (i as f32 + 0.5) * inv;
        let du = pu - p0[u];
        for j in 0..grid_n {
            let pv = c_low[v] + (j as f32 + 0.5) * inv;
            let dv = pv - p0[v];
            let pa = p0[ax] - (n[u] * du + n[v] * dv) / na;
            if pa >= c_low[ax] && pa <= c_low[ax] + wide {
                let mut p = [0.0; 3];
                p[ax] = pa;
                p[u] = pu;
                p[v] = pv;
                out.push(p);
            }
        }
    }
    out.len() - before
}

/// Evaluates the 8 corners of `cells` at `size`, deduplicating shared corners across the batch.
fn eval_level_corners(
    form: &mut dyn Form,
    grid: &OctGrid,
    cells: &[Cell],
    size: i32,
) -> Result<HashMap<Cell, Said>, Error> {
    let mut keys: Vec<Cell> = Vec::with_capacity(cells.len() * 8);
    for &low in cells {
        for k in 0..8 {
            keys.push(corner_of(low, size, k));
        }
    }
    keys.par_sort_unstable();
    keys.dedup();
    let places: Vec<Vec3> = keys.par_iter().map(|&c| grid.place(c)).collect();
    let said = ask_chunked(form, &places)?;
    let mut map = HashMap::with_capacity(keys.len());
    for (c, s) in keys.into_iter().zip(said) {
        map.insert(c, s);
    }
    Ok(map)
}

/// Evaluates the 8 corners of mixed-size cells (used during closure & 2:1 balancing).
fn eval_mixed_corners(form: &mut dyn Form, grid: &OctGrid, cells: &[(Cell, i32)]) -> Result<HashMap<Cell, Said>, Error> {
    let mut keys: Vec<Cell> = Vec::with_capacity(cells.len() * 8);
    for &(low, size) in cells {
        for k in 0..8 {
            keys.push(corner_of(low, size, k));
        }
    }
    keys.par_sort_unstable();
    keys.dedup();
    let places: Vec<Vec3> = keys.par_iter().map(|&c| grid.place(c)).collect();
    let said = ask_chunked(form, &places)?;
    let mut map = HashMap::with_capacity(keys.len());
    for (c, s) in keys.into_iter().zip(said) {
        map.insert(c, s);
    }
    Ok(map)
}

fn children_of(low: Cell, half: i32, grid: &OctGrid) -> impl Iterator<Item = Cell> + '_ {
    (0..8).filter_map(move |k| {
        let c = [low[0] + half * (k & 1), low[1] + half * ((k >> 1) & 1), low[2] + half * ((k >> 2) & 1)];
        grid.in_bounds(c).then_some(c)
    })
}

/// The 12 edges of a cube `(low, size)`: `(start_corner, axis, bit_lo, bit_hi)`.
fn cube_edges(low: Cell, size: i32) -> [(Cell, usize, u8, u8); 12] {
    let mut out = [([0; 3], 0usize, 0u8, 0u8); 12];
    let mut idx = 0;
    for axis in 0..3 {
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        for du in 0..2 {
            for dv in 0..2 {
                let mut local = [0i32; 3];
                local[u] = du;
                local[v] = dv;
                let b0 = (local[0] | (local[1] << 1) | (local[2] << 2)) as u8;
                let mut hi = local;
                hi[axis] = 1;
                let b1 = (hi[0] | (hi[1] << 1) | (hi[2] << 2)) as u8;
                let c = std::array::from_fn(|i| low[i] + local[i] * size);
                out[idx] = (c, axis, b0, b1);
                idx += 1;
            }
        }
    }
    out
}

/// The 4 incident cells around edge `(corner, axis)`, against the clock when looking along `+axis`.
fn around_edge(leaves: &HashMap<Cell, Leaf>, max_steps: i32, corner: Cell, axis: usize) -> Option<[Which; 4]> {
    let mut out = [([0; 3], 0); 4];
    for (i, (du, dv)) in [(0, 0), (1, 0), (1, 1), (0, 1)].into_iter().enumerate() {
        let mut at = corner;
        at[(axis + 1) % 3] -= du;
        at[(axis + 2) % 3] -= dv;
        out[i] = lookup(leaves, max_steps, at)?;
    }
    Some(out)
}

/// Checks if an edge `(corner, axis, size)` is minimal: none of its incident leaves along its span is strictly finer.
fn is_minimal_edge(leaves: &HashMap<Cell, Leaf>, max_steps: i32, corner: Cell, axis: usize, size: i32) -> bool {
    let check_at = |at_axis: Cell| {
        for (du, dv) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
            let mut at = at_axis;
            at[(axis + 1) % 3] -= du;
            at[(axis + 2) % 3] -= dv;
            if let Some((_, s)) = lookup(leaves, max_steps, at)
                && s < size
            {
                return false;
            }
        }
        true
    };
    if !check_at(corner) {
        return false;
    }
    if size > 1 {
        let mut mid = corner;
        mid[axis] += size / 2;
        if !check_at(mid) {
            return false;
        }
    }
    true
}

/// True when any existing leaf of size `<= max_leaf` inside `(sub, s)` touches the face/edge of `(low, size)`
/// in direction `d` (used for the reverse direction of 18-neighbor 2:1 balance).
fn has_touching_leaf(
    leaves: &HashMap<Cell, Leaf>,
    split_nodes: &HashSet<(Cell, i32)>,
    sub: Cell,
    s: i32,
    max_leaf: i32,
    d: [i32; 3],
) -> bool {
    if !split_nodes.contains(&(sub, s)) {
        return false;
    }
    let half = s / 2;
    let hi = [half];
    let lo = [0];
    let both = [0, half];
    let ranges: [&[i32]; 3] = std::array::from_fn(|i| match d[i] {
        -1 => &hi[..], // child touching low[i] from below sits in the upper half of sub
        1 => &lo[..],  // child touching low[i] + size from above sits in the lower half of sub
        _ => &both[..],
    });
    for &ox in ranges[0] {
        for &oy in ranges[1] {
            for &oz in ranges[2] {
                let child = [sub[0] + ox, sub[1] + oy, sub[2] + oz];
                if half <= max_leaf && leaves.contains_key(&child) {
                    return true;
                }
                if half > 1 && split_nodes.contains(&(child, half))
                    && has_touching_leaf(leaves, split_nodes, child, half, max_leaf, d)
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Enforces closure around every crossing edge, two-way 18-neighbor 2:1 balance, and simple transitions across `2s`-to-`s` faces.
fn balance_and_close(
    form: &mut dyn Form,
    grid: &OctGrid,
    leaves: &mut HashMap<Cell, Leaf>,
    split_nodes: &mut HashSet<(Cell, i32)>,
) -> Result<(), Error> {
    // 18 face + edge neighbor offsets (1 or 2 non-zero coords in {-1, 0, 1})
    let dirs18: Vec<[i32; 3]> = (-1..=1)
        .flat_map(|x| (-1..=1).flat_map(move |y| (-1..=1).map(move |z| [x, y, z])))
        .filter(|d| {
            let nz = d.iter().filter(|&&v| v != 0).count();
            nz == 1 || nz == 2
        })
        .collect();

    let mut work: Vec<Cell> = leaves.keys().copied().collect();
    while !work.is_empty() {
        let mut to_split: HashSet<Cell> = HashSet::new();
        // Map requested (cell, size) -> crossing leaves that requested it, so skipped coarser requests re-queue them.
        let mut to_add: HashMap<(Cell, i32), Vec<Cell>> = HashMap::new();

        for low in &work {
            let Some(&leaf) = leaves.get(low) else { continue };
            let size = leaf.size;
            let crosses = leaf.mask != 0 && leaf.mask != 0xFF;

            // 1. Two-way 18-neighbor 2:1 balance:
            //    (a) any coarser neighbor with nb_size > 2 * size must split;
            //    (b) if any existing finer neighbor has nb_size <= size / 4, `low` itself must split.
            for &d in &dirs18 {
                let sample: Cell = std::array::from_fn(|i| match d[i] {
                    -1 => low[i] - 1,
                    1 => low[i] + size,
                    _ => low[i],
                });
                if let Some((nb_low, nb_size)) = lookup(leaves, grid.max_steps, sample)
                    && nb_size > 2 * size
                {
                    to_split.insert(nb_low);
                }
                if size >= 4 {
                    let adj: Cell = std::array::from_fn(|i| low[i] + d[i] * size);
                    if grid.in_bounds(adj) && has_touching_leaf(leaves, split_nodes, adj, size, size / 4, d) {
                        to_split.insert(*low);
                    }
                }
            }

            if !crosses {
                continue;
            }

            // 2. Every crossing edge must have all 4 incident cells present along BOTH halves of the edge,
            //    and any 2*size neighbor touching a crossing edge must have a simple sign change on that coarse edge.
            for (ec, axis, b0, b1) in cube_edges(*low, size) {
                if ((leaf.mask >> b0) & 1) == ((leaf.mask >> b1) & 1) {
                    continue;
                }
                let halves: &[i32] = if size > 1 { &[0, size / 2] } else { &[0] };
                for &half_off in halves {
                    let mut ec_at = ec;
                    ec_at[axis] += half_off;
                    for (du, dv) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
                        let mut at = ec_at;
                        at[(axis + 1) % 3] -= du;
                        at[(axis + 2) % 3] -= dv;
                        if let Some((nb_low, nb_size)) = lookup(leaves, grid.max_steps, at) {
                            if nb_size > 2 * size {
                                to_split.insert(nb_low);
                            } else if nb_size == 2 * size {
                                let nb = leaves[&nb_low];
                                if nb.mask == 0 || nb.mask == 0xFF {
                                    to_split.insert(nb_low);
                                } else {
                                    let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                                    let on_u = ec[u] == nb_low[u] || ec[u] == nb_low[u] + nb_size;
                                    let on_v = ec[v] == nb_low[v] || ec[v] == nb_low[v] + nb_size;
                                    if on_u && on_v {
                                        let mut lo_l = [0i32; 3];
                                        lo_l[u] = i32::from(ec[u] != nb_low[u]);
                                        lo_l[v] = i32::from(ec[v] != nb_low[v]);
                                        let mut hi_l = lo_l;
                                        hi_l[axis] = 1;
                                        if mask_bit(nb.mask, lo_l) == mask_bit(nb.mask, hi_l) {
                                            to_split.insert(nb_low);
                                        }
                                    }
                                }
                            }
                        } else if grid.in_bounds(at) {
                            let mut s = size;
                            let mut aligned = at.map(|x| x.div_euclid(s) * s);
                            while s > 1 && split_nodes.contains(&(aligned, s)) {
                                s /= 2;
                                aligned = at.map(|x| x.div_euclid(s) * s);
                            }
                            if grid.in_bounds(aligned) {
                                to_add.entry((aligned, s)).or_default().push(*low);
                            }
                        }
                    }
                }
            }
        }

        if to_split.is_empty() && to_add.is_empty() {
            break;
        }

        let mut created: Vec<(Cell, i32)> = Vec::with_capacity(to_split.len() * 8 + to_add.len());
        for nb_low in &to_split {
            if let Some(nb) = leaves.remove(nb_low) {
                split_nodes.insert((*nb_low, nb.size));
                let half = nb.size / 2;
                for c in children_of(*nb_low, half, grid) {
                    created.push((c, half));
                }
            }
        }
        // Sort finest-first and mark ancestors of every added leaf in split_nodes so no coarser entry in this
        // batch (or any later batch) can ever overlap it. If a coarser entry is skipped because a finer sibling
        // split it, re-queue its requesting leaf(s) so they request the finer covering cell on the next iteration.
        let mut added: Vec<((Cell, i32), Vec<Cell>)> = to_add.into_iter().collect();
        added.sort_unstable_by_key(|&((_, s), _)| s);
        let mut requeue: HashSet<Cell> = HashSet::new();
        for ((c, s), reqs) in added {
            if !split_nodes.contains(&(c, s)) && lookup(leaves, grid.max_steps, c).is_none() {
                let mut ps = s * 2;
                while ps <= grid.max_steps {
                    split_nodes.insert((c.map(|x| x.div_euclid(ps) * ps), ps));
                    ps *= 2;
                }
                created.push((c, s));
            } else {
                for r in reqs {
                    if leaves.contains_key(&r) {
                        requeue.insert(r);
                    }
                }
            }
        }

        let corners = eval_mixed_corners(form, grid, &created)?;
        let mut next_work = Vec::with_capacity(created.len() + requeue.len());
        for (low, size) in created {
            let mut mask = 0u8;
            for k in 0..8 {
                if inside(corners[&corner_of(low, size, k)]) {
                    mask |= 1 << k;
                }
            }
            leaves.insert(low, Leaf { size, mask });
            next_work.push(low);
        }
        next_work.extend(requeue);
        if leaves.len() > MOST_LEAVES {
            return Err(too_many(grid.h, false));
        }
        work = next_work;
    }

    Ok(())
}

/// Settles crossing places and normals for mixed-size edges (each edge has its own length `lens[i] * h`).
fn settle_adaptive(
    form: &mut dyn Form,
    grid: &OctGrid,
    mut all: Vec<Crossing>,
    lens: &[i32],
) -> Result<Vec<Crossing>, Error> {
    let mut ways: Vec<[f32; 2]> = all.iter().map(|c| if c.leaves { [0.0, 1.0] } else { [1.0, 0.0] }).collect();
    let along = |c: &Crossing, len: i32, t: f32| {
        let mut place = grid.place(c.corner);
        place[c.axis] += t * (len as f32 * grid.h);
        place
    };
    let mut last = Vec::new();
    for _ in 0..11 {
        let middles: Vec<Vec3> = all
            .par_iter()
            .zip(&ways)
            .zip(lens)
            .map(|((c, way), &len)| along(c, len, 0.5 * (way[0] + way[1])))
            .collect();
        last = ask_chunked(form, &middles)?;
        for (way, said) in ways.iter_mut().zip(&last) {
            way[usize::from(!inside(*said))] = 0.5 * (way[0] + way[1]);
        }
    }
    for (((c, way), said), &len) in all.iter_mut().zip(&ways).zip(&last).zip(lens) {
        c.place = along(c, len, 0.5 * (way[0] + way[1]));
        c.cut = said.distance < -0.01 * (len as f32 * grid.h);
    }

    // Group slopes by edge length (at most ~10 distinct power-of-2 sizes) so each crossing uses its local step
    let mut by_len: HashMap<i32, Vec<usize>> = HashMap::new();
    for (i, &len) in lens.iter().enumerate() {
        by_len.entry(len).or_default().push(i);
    }
    for (&len, idxs) in &by_len {
        let places: Vec<Vec3> = idxs.iter().map(|&i| all[i].place).collect();
        let sl = slopes(form, &places, 0.02 * (len as f32 * grid.h))?;
        for (&i, s) in idxs.iter().zip(sl) {
            all[i].normal = unit(s);
        }
    }

    // Cut crossings: recover normal by sampling 26 directions around each cut crossing
    let cut: Vec<usize> = (0..all.len()).filter(|&i| all[i].cut || all[i].normal == [0.0; 3]).collect();
    if !cut.is_empty() {
        let around: Vec<Vec3> = (0..27)
            .map(|n| [n % 3 - 1, n / 3 % 3 - 1, n / 9 - 1].map(|i| i as f32))
            .filter(|to| *to != [0.0; 3])
            .map(unit)
            .collect();
        let places: Vec<Vec3> = cut
            .iter()
            .flat_map(|&i| {
                let p = all[i].place;
                let r = 0.4 * (lens[i] as f32 * grid.h);
                around.iter().map(move |to| add(p, scale(*to, r)))
            })
            .collect();
        let said = ask_chunked(form, &places)?;
        for (&i, said) in cut.iter().zip(said.chunks(around.len())) {
            let out = said.iter().zip(&around).filter(|(said, _)| !inside(**said));
            all[i].normal = unit(out.fold([0.0; 3], |sum, (_, to)| add(sum, *to)));
        }
    }
    Ok(all)
}

/// Partitions the crossings of a cell `(low, size)` into connected surface pieces, walking every face at the
/// resolution of the finer neighbor (either `size` or `size / 2` under 18-neighbor 2:1 balance).
fn pieces_adaptive(
    leaves: &HashMap<Cell, Leaf>,
    max_steps: i32,
    (low, size): Which,
    own: &[u32],
    edges: &HashMap<(Cell, usize), u32>,
    crossings: &[Crossing],
) -> Vec<usize> {
    let mut of: Vec<usize> = (0..own.len()).collect();
    let mut round: Vec<(u32, bool)> = Vec::new();
    for axis in 0..3 {
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        for side in [0, size] {
            let half = (size / 2).max(1);
            let mut square = size;
            for du in [0, half] {
                for dv in [0, half] {
                    let mut beyond = low;
                    beyond[axis] += if side == 0 { -1 } else { size };
                    beyond[u] += du;
                    beyond[v] += dv;
                    if let Some((_, s)) = lookup(leaves, max_steps, beyond) {
                        square = square.min(s);
                    }
                }
            }
            let step = (square / 2).max(1);
            let mut first = low;
            first[axis] += side;
            let count = size / square;
            for n in 0..(count * count) {
                let mut from = first;
                from[u] += (n % count) * square;
                from[v] += (n / count) * square;
                round.clear();
                let mut walk = |along: usize, across: usize, off: i32, forth: bool| {
                    let mut start = from;
                    start[across] += off;
                    let steps = square / step;
                    for s_i in 0..steps {
                        let k = if forth { s_i * step } else { square - (s_i + 1) * step };
                        let mut at = start;
                        at[along] += k;
                        if let Some(&one) = edges.get(&(at, along)) {
                            round.push((one, crossings[one as usize].leaves != forth));
                        }
                    }
                };
                walk(u, v, 0, true);
                walk(v, u, square, true);
                walk(u, v, square, false);
                walk(v, u, 0, false);
                for i in 0..round.len() {
                    let next = round[(i + 1) % round.len()];
                    if round[i].1 && !next.1 {
                        let place = |one: u32| {
                            own.iter().position(|x| *x == one).unwrap_or_else(|| {
                                let c = &crossings[one as usize];
                                let ar = around_edge(leaves, max_steps, c.corner, c.axis);
                                panic!(
                                    "crossing {one} ({:?} ax={}) not in cell ({low:?}, {size}) face ax={axis} side={side} sq={square}; around={ar:?}",
                                    c.corner, c.axis
                                );
                            })
                        };
                        let (a, b) = (of[place(round[i].0)], of[place(next.0)]);
                        of.iter_mut().filter(|x| **x == a.max(b)).for_each(|x| *x = a.min(b));
                    }
                }
            }
        }
    }
    of
}

/// Camera-adaptive coarse-to-fine octree dual contouring.
///
/// Normal thick crossing cells stop at `want_of(views, .., min_cell, max_cell)`.
/// When `fine_cell < min_cell`, thin sheets/strands that hide between a cell's 8 corners (`faint`)
/// refine locally down to `fine_cell` (quantized to a power-of-2 fraction of `min_cell`, down to `1/4`).
pub(crate) fn contour_adaptive(
    form: &mut dyn Form,
    space: [Vec3; 2],
    views: &[View],
    min_cell: f32,
    fine_cell: f32,
    max_cell: f32,
    tell: &mut dyn FnMut(&str),
) -> Result<Surface, Error> {
    let refused = |code: &str, message: String, next: &str| Err(Error::new(Failure::Refused, code, message, next));
    let [low, high] = space;
    let good = (0..3).all(|i| low[i].is_finite() && high[i].is_finite() && high[i] > low[i])
        && min_cell.is_finite()
        && min_cell > 0.0;
    if !good {
        return refused("form.space", format!("a form cannot be baked in the box {low:?} to {high:?} with cells of {min_cell} m"), "give a box with room and a cell above 0");
    }
    let fine_ratio = if fine_cell.is_finite() && fine_cell > 0.0 && fine_cell < min_cell {
        let shift = (min_cell / fine_cell).log2().round().clamp(0.0, 2.0) as u32;
        1i32 << shift
    } else {
        1i32
    };
    let h = min_cell / fine_ratio as f32;
    let longest = (0..3).map(|i| high[i] - low[i]).fold(0.0f32, f32::max);
    let cap_max = max_cell.min((longest * 0.5).max(2.0 * min_cell)).max(min_cell);
    let max_level = ((cap_max / h).log2().floor() as i32).clamp(0, 12) as u32;
    let max_steps = 1i32 << max_level;
    let wide_max = max_steps as f32 * h;
    let origin: Vec3 = std::array::from_fn(|i| low[i] - 1.37 * min_cell);
    let top_count: Cell = std::array::from_fn(|i| ((high[i] - origin[i]) / wide_max).ceil() as i32 + 1);
    let grid = OctGrid {
        origin,
        h,
        max_steps,
        limit: top_count.map(|n| n * max_steps),
    };
    if grid.limit.iter().any(|&n| n <= 0 || n > 10_000_000) {
        return refused("form.too_fine", format!("{:?} cells of {h} m are more than a bake can take", grid.limit), "take a larger --cell, or a smaller --box");
    }

    // 1. Seed coarsest active cells
    let mut active: Vec<Cell> = Vec::with_capacity((top_count[0] * top_count[1] * top_count[2]) as usize);
    for x in 0..top_count[0] {
        for y in 0..top_count[1] {
            for z in 0..top_count[2] {
                active.push([x * max_steps, y * max_steps, z * max_steps]);
            }
        }
    }

    let mut leaves: HashMap<Cell, Leaf> = HashMap::new();
    let mut split_nodes: HashSet<(Cell, i32)> = HashSet::new();
    let mut near_middles: Vec<Vec3> = Vec::new();
    let mut size = max_steps;
    let mut flat_stopped = 0usize;
    // Empty-space pruning reach multiplier: 1.3 for unit SDFs (|grad d| <= 1), widened up to 3.0 only when
    // coarse-level center differences observe |d(b) - d(a)| / wide > 1.1 (matching linear_plane's 3.0 bound).
    let mut grad_bound = 1.3f32;

    // 2. Top-down coarse-to-fine subdivision with two-stage (4x4 -> 8x8) flatness early-stop
    loop {
        if active.is_empty() {
            break;
        }
        let wide = size as f32 * grid.h;
        // 2a. Empty-space pruning via cell centers
        let centers: Vec<Vec3> = active.par_iter().map(|&c| add(grid.place(c), [0.5 * wide; 3])).collect();
        let said = ask_chunked(form, &centers)?;
        if grad_bound < 3.0 && active.len() > 1 && active.len() <= 65_536 {
            let map: HashMap<Cell, f32> = active.iter().copied().zip(said.iter().map(|s| s.distance)).collect();
            let mut max_slope = 0.0f32;
            for (&c, &d0) in &map {
                if !d0.is_finite() {
                    continue;
                }
                for axis in 0..3 {
                    let mut nb = c;
                    nb[axis] += size;
                    if let Some(&d1) = map.get(&nb)
                        && d1.is_finite()
                    {
                        max_slope = max_slope.max((d1 - d0).abs() / wide);
                    }
                }
            }
            if max_slope > 1.1 {
                grad_bound = grad_bound.max((1.3 * max_slope).min(3.0));
            }
        }
        let reach_mult = if active.len() == 1 { 3.0 } else { grad_bound };
        let reach = reach_mult * 0.8661 * wide;
        let surviving: Vec<(Cell, Said)> = active
            .into_iter()
            .zip(said)
            .filter(|(_, s)| s.distance.abs() <= reach)
            .collect();

        let half = size / 2;
        let mut next_active: Vec<Cell> = Vec::new();
        let mut eval_cells: Vec<(Cell, Said, f32, bool)> = Vec::new();
        let mut coarse_other: Vec<Cell> = Vec::new();

        for (low, center_said) in surviving {
            let c_low = grid.place(low);
            let c_high = add(c_low, [wide; 3]);
            let w = want_of(views, c_low, c_high, min_cell, wide_max);
            if size > 1 && wide > 8.0 * w {
                if !center_said.ours && wide <= 32.0 * w {
                    // On a shared field, verify whether another object owns all 8 corners too before
                    // subdividing foreign surfaces (such as a coat or stair) down to 3 mm cells.
                    coarse_other.push(low);
                } else {
                    split_nodes.insert((low, size));
                    next_active.extend(children_of(low, half, &grid));
                }
            } else {
                let stop_here = size == 1 || wide <= w;
                eval_cells.push((low, center_said, w, stop_here));
            }
        }

        if !coarse_other.is_empty() {
            let other_corners = eval_level_corners(form, &grid, &coarse_other, size)?;
            for low in coarse_other {
                let any_ours = (0..8).any(|k| other_corners[&corner_of(low, size, k)].ours);
                if any_ours {
                    split_nodes.insert((low, size));
                    next_active.extend(children_of(low, half, &grid));
                }
            }
        }

        if !eval_cells.is_empty() {
            let only_cells: Vec<Cell> = eval_cells.iter().map(|&(c, _, _, _)| c).collect();
            let corner_map = eval_level_corners(form, &grid, &only_cells, size)?;

            // Stage-1 flatness candidates: (low, mask, want, p0, n, glen)
            struct Cand {
                low: Cell,
                mask: u8,
                want: f32,
                p0: Vec3,
                n: Vec3,
                glen: f32,
            }
            let mut stage1: Vec<Cand> = Vec::new();

            for &(low, center_said, w, stop_here) in &eval_cells {
                let cs: [Said; 8] = std::array::from_fn(|k| corner_map[&corner_of(low, size, k)]);
                let mut mask = 0u8;
                for (k, &s) in cs.iter().enumerate() {
                    if inside(s) {
                        mask |= 1 << k;
                    }
                }
                let crosses = mask != 0 && mask != 0xFF;
                // A thin sheet/groove hiding between the 8 corners brings the cell center close to 0 or flips its sign
                // (empty cells sitting beside a flat face have |d_center| >= 0.5 * wide and never trigger this).
                let faint = !crosses
                    && center_said.ours
                    && (inside(center_said) != (mask != 0) || center_said.distance.abs() < 0.35 * wide);
                if !crosses && !faint {
                    continue;
                }
                if stop_here {
                    if crosses {
                        near_middles.push(add(grid.place(low), [0.5 * wide; 3]));
                        leaves.insert(low, Leaf { size, mask });
                    } else if faint && size > 1 {
                        split_nodes.insert((low, size));
                        next_active.extend(children_of(low, half, &grid));
                    }
                } else if faint {
                    split_nodes.insert((low, size));
                    next_active.extend(children_of(low, half, &grid));
                } else {
                    // Crossing cell in (want ..= 8*want]: check 8-corner linear plane fit
                    let c_low = grid.place(low);
                    if let Some((p0, n, glen)) = linear_plane(c_low, wide, &cs, w) {
                        stage1.push(Cand { low, mask, want: w, p0, n, glen });
                    } else {
                        split_nodes.insert((low, size));
                        next_active.extend(children_of(low, half, &grid));
                    }
                }
            }
            drop(corner_map);

            // Stage 1: 4x4 on-plane probes (~1 px spacing)
            let mut stage2: Vec<Cand> = Vec::new();
            if !stage1.is_empty() {
                let mut probes: Vec<Vec3> = Vec::with_capacity(stage1.len() * 16);
                let mut counts: Vec<usize> = Vec::with_capacity(stage1.len());
                for c in &stage1 {
                    let n = plane_probes(grid.place(c.low), wide, c.p0, c.n, 4, &mut probes);
                    counts.push(n);
                }
                let p_said = ask_chunked(form, &probes)?;
                let mut offset = 0;
                for (c, cnt) in stage1.into_iter().zip(counts) {
                    let slice = &p_said[offset..offset + cnt];
                    offset += cnt;
                    let tol = 0.15 * c.want * c.glen;
                    let flat = cnt > 0 && slice.iter().all(|s| s.ours && s.distance.abs() <= tol);
                    if flat {
                        stage2.push(c);
                    } else {
                        split_nodes.insert((c.low, size));
                        next_active.extend(children_of(c.low, half, &grid));
                    }
                }
            }

            // Stage 2: 8x8 on-plane probes (~0.5 px spacing), ONLY for cells that passed Stage 1
            if !stage2.is_empty() {
                let mut probes: Vec<Vec3> = Vec::with_capacity(stage2.len() * 64);
                let mut counts: Vec<usize> = Vec::with_capacity(stage2.len());
                for c in &stage2 {
                    let n = plane_probes(grid.place(c.low), wide, c.p0, c.n, 8, &mut probes);
                    counts.push(n);
                }
                let p_said = ask_chunked(form, &probes)?;
                let mut offset = 0;
                for (c, cnt) in stage2.into_iter().zip(counts) {
                    let slice = &p_said[offset..offset + cnt];
                    offset += cnt;
                    let tol = 0.15 * c.want * c.glen;
                    let flat = cnt > 0 && slice.iter().all(|s| s.ours && s.distance.abs() <= tol);
                    if flat {
                        flat_stopped += 1;
                        near_middles.push(add(grid.place(c.low), [0.5 * wide; 3]));
                        leaves.insert(c.low, Leaf { size, mask: c.mask });
                    } else {
                        split_nodes.insert((c.low, size));
                        next_active.extend(children_of(c.low, half, &grid));
                    }
                }
            }
        }

        if leaves.len() + next_active.len() > MOST_LEAVES {
            tell(&format!("octree cap hit at size={size}: leaves={} next_active={}", leaves.len(), next_active.len()));
            return Err(too_many(min_cell, false));
        }
        if size == 1 {
            break;
        }
        size = half;
        active = next_active;
    }

    if leaves.is_empty() {
        let next = "is it the right thing, moment and box? A form thinner than a cell is not seen";
        return Err(Error::new(Failure::Refused, "form.nothing", "the function has no surface in this box", next));
    }

    // 3. Closure + 18-neighbor 2:1 balance + simple-transition enforcement
    balance_and_close(form, &grid, &mut leaves, &mut split_nodes)?;

    // 4. Extract minimal crossing edges
    let mut leaf_keys: Vec<Cell> = leaves.keys().copied().collect();
    leaf_keys.par_sort_unstable();
    let mut raw_edges: Vec<(Cell, usize, i32, bool)> = leaf_keys
        .par_iter()
        .flat_map_iter(|&low| {
            let leaf = leaves[&low];
            let mut found = Vec::new();
            if leaf.mask == 0 || leaf.mask == 0xFF {
                return found;
            }
            for (ec, axis, b0, b1) in cube_edges(low, leaf.size) {
                let in0 = (leaf.mask >> b0) & 1 != 0;
                let in1 = (leaf.mask >> b1) & 1 != 0;
                if in0 != in1 && is_minimal_edge(&leaves, grid.max_steps, ec, axis, leaf.size) {
                    found.push((ec, axis, leaf.size, in0));
                }
            }
            found
        })
        .collect();
    raw_edges.par_sort_unstable_by_key(|&(c, ax, _, _)| (c, ax));
    raw_edges.dedup_by_key(|&mut (c, ax, _, _)| (c, ax));

    if raw_edges.is_empty() {
        let next = "is it the right thing, moment and box? A form thinner than a cell is not seen";
        return Err(Error::new(Failure::Refused, "form.nothing", "the function has no surface in this box", next));
    }

    let lens: Vec<i32> = raw_edges.iter().map(|&(_, _, len, _)| len).collect();
    let crossings: Vec<Crossing> = raw_edges
        .into_iter()
        .map(|(corner, axis, _, leaves)| Crossing { corner, axis, leaves, place: [0.0; 3], normal: [0.0; 3], cut: false })
        .collect();
    let crossings = settle_adaptive(form, &grid, crossings, &lens)?;
    tell(&format!(
        "{} crossings across {} adaptive leaves ({flat_stopped} flat-stopped)",
        crossings.len(),
        leaves.len()
    ));

    // 5. Group minimal crossings per incident leaf cell and solve QEF per surface piece
    let edge_map: HashMap<(Cell, usize), u32> = crossings.iter().enumerate().map(|(i, c)| ((c.corner, c.axis), i as u32)).collect();
    let mut of_cells: Vec<(Which, u32)> = crossings
        .par_iter()
        .enumerate()
        .flat_map_iter(|(i, c)| {
            around_edge(&leaves, grid.max_steps, c.corner, c.axis)
                .into_iter()
                .flatten()
                .map(move |cell| (cell, i as u32))
        })
        .collect();
    of_cells.par_sort_unstable();
    of_cells.dedup();
    let of_cells: Vec<&[(Which, u32)]> = of_cells.chunk_by(|a, b| a.0 == b.0).collect();

    struct Corner {
        place: Vec3,
        cut: bool,
        smooth: bool,
        normal: Vec3,
    }
    type CellPieces = (Vec<(u32, u32)>, Vec<Corner>);
    let made: Vec<CellPieces> = of_cells
        .par_iter()
        .map(|own| {
            let (low, size) = own[0].0;
            let own_ids: Vec<u32> = own.iter().map(|&(_, id)| id).collect();
            let of = pieces_adaptive(&leaves, grid.max_steps, (low, size), &own_ids, &edge_map, &crossings);
            let mut names = of.clone();
            names.sort_unstable();
            names.dedup();
            let corners: Vec<Corner> = names
                .iter()
                .map(|name| {
                    let own_c: Vec<&Crossing> = own_ids.iter().zip(&of).filter(|(_, o)| *o == name).map(|(&id, _)| &crossings[id as usize]).collect();
                    let planes: Vec<(Vec3, Vec3)> = own_c.iter().map(|c| (c.place, c.normal)).collect();
                    let cut = own_c.iter().any(|c| c.cut);
                    let bend = planes.iter().flat_map(|a| planes.iter().map(move |b| dot(a.1, b.1))).fold(1.0, f32::min);
                    let normal = unit(planes.iter().fold([0.0; 3], |sum, (_, n)| add(sum, *n)));
                    let place = meet(&planes, grid.place(low), size as f32 * grid.h);
                    Corner { place, cut, smooth: !cut && bend > 0.9, normal }
                })
                .collect();
            let name_idx = |o: &usize| names.iter().position(|n| n == o).expect("piece name exists") as u32;
            (own_ids.iter().copied().zip(of.iter().map(name_idx)).collect(), corners)
        })
        .collect();

    let mut first = Vec::with_capacity(made.len());
    let mut surface = Surface { fine: grid.h, ..Surface::default() };
    let mut smooth = Vec::new();
    let mut v_normals = Vec::new();
    let mut sizes = Vec::new();
    let mut size_steps = Vec::new();
    for ((_, corners), own) in made.iter().zip(&of_cells) {
        first.push(surface.places.len() as u32);
        let step_sz = own[0].0.1;
        let cell_m = step_sz as f32 * grid.h;
        for corner in corners {
            if corner.smooth {
                smooth.push(surface.places.len());
            }
            surface.places.push(corner.place);
            surface.cut.push(corner.cut);
            v_normals.push(corner.normal);
            sizes.push(cell_m);
            size_steps.push(step_sz);
        }
    }

    // Pull smooth vertices onto the exact surface, grouped by cell size
    let mut smooth_by_step: HashMap<i32, Vec<usize>> = HashMap::new();
    for &i in &smooth {
        smooth_by_step.entry(size_steps[i]).or_default().push(i);
    }
    for (&step_sz, idxs) in &smooth_by_step {
        let cell_m = step_sz as f32 * grid.h;
        let mut places: Vec<Vec3> = idxs.iter().map(|&i| surface.places[i]).collect();
        onto(form, &mut places, cell_m, 0.5 * cell_m, 2)?;
        for (&i, place) in idxs.iter().zip(places) {
            surface.places[i] = place;
        }
    }

    let index: HashMap<Which, usize> = of_cells.iter().enumerate().map(|(i, own)| (own[0].0, i)).collect();
    let quads: Vec<[u32; 4]> = crossings
        .par_iter()
        .enumerate()
        .map(|(n, c)| {
            let corner = |cell: Which| {
                let i = index[&cell];
                let own = made[i].0.iter().find(|(one, _)| *one == n as u32);
                first[i] + own.expect("incident cell owns crossing").1
            };
            let [upper, left, lower, right] = around_edge(&leaves, grid.max_steps, c.corner, c.axis)
                .expect("crossing edge has 4 balanced incident leaves")
                .map(corner);
            if c.leaves { [lower, right, upper, left] } else { [lower, left, upper, right] }
        })
        .collect();

    // Sharpen vertices sitting on or adjacent to sharp edges, grouped by cell size
    let bent: Vec<usize> = {
        let mut is_bent = vec![true; surface.places.len()];
        smooth.iter().for_each(|&i| is_bent[i] = false);
        for q in &quads {
            let far = |a: usize, b: usize| dot(v_normals[q[a] as usize], v_normals[q[b] as usize]) < 0.9;
            if far(0, 1) || far(1, 2) || far(2, 3) || far(3, 0) || far(0, 2) || far(1, 3) {
                q.iter().for_each(|&i| is_bent[i as usize] = true);
            }
        }
        (0..is_bent.len()).filter(|&i| is_bent[i] && !surface.cut[i]).collect()
    };
    let mut sharp = vec![false; surface.places.len()];
    let mut bent_by_step: HashMap<i32, Vec<usize>> = HashMap::new();
    for &i in &bent {
        bent_by_step.entry(size_steps[i]).or_default().push(i);
    }
    for (&step_sz, idxs) in &bent_by_step {
        let cell_m = step_sz as f32 * grid.h;
        let mut places: Vec<Vec3> = idxs.iter().map(|&i| surface.places[i]).collect();
        let on_edge = sharpen(form, &mut places, cell_m)?;
        for (&i, (place, s)) in idxs.iter().zip(places.into_iter().zip(on_edge)) {
            surface.places[i] = place;
            sharp[i] = s;
        }
    }

    // Fold each quad along the diagonal whose midpoint lies closer to the zero level set
    let middle = |a: u32, b: u32| scale(add(surface.places[a as usize], surface.places[b as usize]), 0.5);
    let middles: Vec<Vec3> = quads.iter().flat_map(|q| [middle(q[0], q[2]), middle(q[1], q[3])]).collect();
    let said = ask_chunked(form, &middles)?;
    let mut ways: Vec<Vec3> = Vec::with_capacity(quads.len() * 2);
    for (((q, crossing), said), &len) in quads.iter().zip(&crossings).zip(said.chunks(2)).zip(&lens) {
        let [a, b, c, d] = *q;
        let cell_m = len as f32 * grid.h;
        let [one, other] = [said[0], said[1]].map(|s| s.distance.abs());
        let long = |x: u32, y: u32| {
            let way = sub(surface.places[x as usize], surface.places[y as usize]);
            dot(way, way)
        };
        let near = (one - other).abs() < 1e-3 * cell_m;
        let by_first = if near { long(a, c) <= long(b, d) } else { one < other };
        let faces = |x: u32, y: u32, z: u32| {
            let [px, py, pz] = [x, y, z].map(|i| surface.places[i as usize]);
            let n = cross(sub(py, px), sub(pz, px));
            crossing.cut || dot(n, crossing.normal) >= -0.5 * dot(n, n).sqrt()
        };
        let (first_ok, second_ok) = (faces(a, b, c) && faces(a, c, d), faces(a, b, d) && faces(b, c, d));
        let by_first = if first_ok == second_ok { by_first } else { first_ok };
        let tris = if by_first { [[a, b, c], [a, c, d]] } else { [[a, b, d], [b, c, d]] };
        let way = if crossing.cut { [0.0; 3] } else { crossing.normal };
        for tri in tris {
            if tri[0] != tri[1] && tri[1] != tri[2] && tri[2] != tri[0] {
                surface.corners.push(tri);
                ways.push(way);
            }
        }
    }

    weld(&mut surface, &mut ways, &sharp, &sizes, 0.05);
    surface.sizes = sizes;
    surface.found = crossings.iter().filter(|c| !c.cut).map(|c| c.place).collect();
    surface.near = near_middles;
    Ok(surface)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// High 1 reproduction: when a finer `to_add` entry marks a coarser `to_add` entry in `split_nodes`,
    /// the coarser requester must be re-queued so its crossing edge is never left missing an incident leaf.
    #[test]
    fn balance_requeues_when_coarser_add_is_skipped() {
        let grid = OctGrid { origin: [0.0, 0.0, 0.0], h: 1.0, max_steps: 8, limit: [16, 16, 16] };
        // Inside only near corners (4,0,0) and (8,0,0):
        // - A = ([0,0,0], 4) has corner (4,0,0) inside (bit 1) -> crossing edge on x=4 -> requests ([4,0,0], 4).
        // - F = ([8,0,0], 2) has corner (8,0,0) inside (bit 0) -> crossing edge on x=8 -> requests ([6,0,0], 2).
        // - ([6,0,0], 2) marks ([4,0,0], 4) in split_nodes and only crosses on x=8, never adding ([4,0,0], 2)!
        let mut form = |places: &[Vec3]| -> Result<Vec<Said>, Error> {
            Ok(places
                .iter()
                .map(|p| {
                    let near_a = (p[0] - 4.0).abs() < 0.5 && p[1] < 0.5 && p[2] < 0.5;
                    let near_f = (p[0] - 8.0).abs() < 0.5 && p[1] < 0.5 && p[2] < 0.5;
                    Said { distance: if near_a || near_f { -1.0 } else { 1.0 }, ours: true }
                })
                .collect())
        };
        let mut leaves: HashMap<Cell, Leaf> = HashMap::new();
        let mut split_nodes: HashSet<(Cell, i32)> = HashSet::new();
        split_nodes.insert(([0, 0, 0], 8));
        split_nodes.insert(([8, 0, 0], 8));
        split_nodes.insert(([8, 0, 0], 4));
        // A = ([0,0,0], 4): bit 1 = corner (4,0,0) inside
        leaves.insert([0, 0, 0], Leaf { size: 4, mask: 1 << 1 });
        // F = ([8,0,0], 2): bit 0 = corner (8,0,0) inside
        leaves.insert([8, 0, 0], Leaf { size: 2, mask: 1 << 0 });

        balance_and_close(&mut form, &grid, &mut leaves, &mut split_nodes).unwrap();

        // Every crossing edge of every leaf must have all 4 incident leaves present in `leaves`
        for (&low, &leaf) in &leaves {
            if leaf.mask == 0 || leaf.mask == 0xFF {
                continue;
            }
            for (ec, axis, b0, b1) in cube_edges(low, leaf.size) {
                if ((leaf.mask >> b0) & 1) == ((leaf.mask >> b1) & 1) {
                    continue;
                }
                if !is_minimal_edge(&leaves, grid.max_steps, ec, axis, leaf.size) {
                    continue;
                }
                for (du, dv) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
                    let mut at = ec;
                    at[(axis + 1) % 3] -= du;
                    at[(axis + 2) % 3] -= dv;
                    if grid.in_bounds(at) {
                        assert!(
                            lookup(&leaves, grid.max_steps, at).is_some(),
                            "unclosed minimal crossing edge {ec:?} axis={axis} size={} missing incident cell at {at:?}",
                            leaf.size
                        );
                    }
                }
            }
        }
    }

    /// High 2 reproduction: two-way 2:1 balance must prevent a newly added coarse leaf N (size 4)
    /// from sitting adjacent to an already-existing fine leaf F (size 1) with a 4:1 jump.
    #[test]
    fn balance_enforces_two_to_one_in_both_directions() {
        let grid = OctGrid { origin: [0.0, 0.0, 0.0], h: 1.0, max_steps: 8, limit: [16, 16, 16] };
        let mut form = |places: &[Vec3]| -> Result<Vec<Said>, Error> {
            Ok(places
                .iter()
                .map(|p| {
                    let near_a = (p[0] - 4.0).abs() < 0.5 && p[1] < 0.5 && p[2] < 0.5;
                    Said { distance: if near_a { -1.0 } else { 1.0 }, ours: true }
                })
                .collect())
        };
        let mut leaves: HashMap<Cell, Leaf> = HashMap::new();
        let mut split_nodes: HashSet<(Cell, i32)> = HashSet::new();
        split_nodes.insert(([0, 0, 0], 8));
        split_nodes.insert(([8, 0, 0], 8));
        split_nodes.insert(([8, 0, 0], 4));
        split_nodes.insert(([8, 2, 2], 2));
        // A = ([0,0,0], 4) has corner (4,0,0) inside -> crossing edge on x=4 -> adds N = ([4,0,0], 4) in iter 0
        leaves.insert([0, 0, 0], Leaf { size: 4, mask: 1 << 1 });
        // F = ([8,2,2], 1) is an already-existing size-1 leaf touching N's x=8 face (not at low[1..2])
        leaves.insert([8, 2, 2], Leaf { size: 1, mask: 0 });

        balance_and_close(&mut form, &grid, &mut leaves, &mut split_nodes).unwrap();

        // Check 2:1 balance between F = [8,2,2] and whatever leaf sits across x=8 at [7,2,2]
        let f_size = leaves[&[8, 2, 2]].size;
        let (nb_low, nb_size) = lookup(&leaves, grid.max_steps, [7, 2, 2]).expect("neighbor across x=8 exists");
        assert!(
            nb_size <= 2 * f_size && f_size <= 2 * nb_size,
            "4:1 jump left between F([8,2,2], size={f_size}) and {nb_low:?} (size={nb_size})"
        );
    }

    /// High 4 reproduction: non-unit SDF with |grad d| = 2.5 (within linear_plane's 3.0 bound)
    /// must not be pruned as empty space during top-down octree subdivision.
    #[test]
    fn non_unit_sdf_is_not_pruned_as_empty() {
        // Small sphere (radius 0.05 m) near the corner of a coarse 0.512 m cell with |grad d| = 2.5:
        // origin = -0.8 - 2*0.016 = -0.832; coarse cell [0,0,0] spans [-0.832, -0.320], center (-0.576, -0.576, -0.576).
        // Sphere at (-0.37, -0.37, -0.37) is 0.357 m from cell center -> |d(center)| = 2.5 * (0.357 - 0.05) = 0.767 > 1.3*0.8661*0.512 = 0.576!
        let center = [-0.37f32, -0.37, -0.37];
        let mut form = move |places: &[Vec3]| -> Result<Vec<Said>, Error> {
            Ok(places
                .iter()
                .map(|p| {
                    let d = sub(*p, center);
                    Said { distance: 2.5 * (dot(d, d).sqrt() - 0.05), ours: true }
                })
                .collect())
        };
        let view = View::new([0.0, -3.0, 0.0], center, 45.0, 1.0, [0.0, 0.0], 1080).unwrap();
        let mut quiet = |_: &str| {};
        let surf = contour_adaptive(&mut form, [[-0.8, -0.8, -0.8], [0.8, 0.8, 0.8]], &[view], 0.016, 0.016, 0.512, &mut quiet)
            .expect("non-unit SDF sphere must not be pruned as empty");
        assert!(!surf.corners.is_empty(), "sphere was pruned");
    }

    /// Adaptive pruning reach stays at 1.3 for unit SDFs, visiting the same tight cell count as before 6ff0217.
    #[test]
    fn unit_sdf_keeps_tight_pruning_cell_count() {
        let mut asked = 0usize;
        let mut form = |places: &[Vec3]| -> Result<Vec<Said>, Error> {
            asked += places.len();
            Ok(places
                .iter()
                .map(|p| Said { distance: (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - 0.12, ours: true })
                .collect())
        };
        let view = View::new([0.0, -4.0, 0.0], [0.0, 0.0, 0.0], 45.0, 1.0, [0.0, 0.0], 1080).unwrap();
        let mut quiet = |_: &str| {};
        let surf = contour_adaptive(&mut form, [[-0.8, -0.8, -0.8], [0.8, 0.8, 0.8]], &[view], 0.016, 0.016, 0.512, &mut quiet).unwrap();
        assert!(!surf.corners.is_empty());
        // With tight 1.3 reach on this small sphere, asked stays far below 3.0 reach (which asks > 2x as many cells).
        println!("unit sphere tight pruning asked={asked} tris={}", surf.corners.len());
        assert!(asked < 55_000, "unit SDF paid non-unit pruning cost: asked={asked}");
    }
}
