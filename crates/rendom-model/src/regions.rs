use crate::check::topology;
use crate::structured::{PatchKind, decompose};
use crate::view::{View, raster_view};
use crate::{png, refused, save};
use rendom_core::math::{Vec3, add, cross, dot, scale, sub};
use rendom_core::{Digest, Error};
use rendom_mesh::Mesh;
use serde::Serialize;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::path::Path;

const FREEFORM_CAP: usize = 16;

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RegionKind {
    Flat,
    Strip,
    Free,
}

#[derive(Serialize)]
pub struct Region {
    pub id: u32,
    pub name: String,
    pub kind: RegionKind,
    pub centre_m: Vec3,
    pub size_m: Vec3,
    pub triangles: usize,
    pub normal: Vec3,
}

#[derive(Serialize)]
pub struct Border {
    pub pair: [u32; 2],
    pub links: Vec<[Vec3; 2]>,
}

#[derive(Serialize)]
pub struct Regions {
    pub source_digest: Digest,
    pub face_region: Vec<u32>,
    pub regions: Vec<Region>,
    pub borders: Vec<Border>,
}

/// Report the semantic regions of a surface in original triangle order.
/// Boards and faceted stone use plane/strip/corner decomposition; organic
/// free-form shapes cut along curvature creases and valleys, merge small
/// patches into neighbours up to 16 regions, and number `r1..rN` by size.
/// IDs depend on the input geometry and fitting error, so persist both with edits.
pub fn regions(mesh: &Mesh, error_mm: f32) -> Result<Regions, Error> {
    if !error_mm.is_finite() || error_mm <= 0.0 {
        return Err(refused(
            "a fitted region needs a positive plane error",
            "pass --error MM",
        ));
    }
    let decomp = decompose(mesh, error_mm);
    let total_tris = mesh.triangles.len().max(1);
    let flat_tris: usize = decomp
        .patches
        .iter()
        .filter(|p| matches!(p.kind, PatchKind::Flat { .. }))
        .map(|p| p.faces.len())
        .sum();

    let mut grouped: Vec<(RegionKind, Vec3, Vec<usize>)> = if flat_tris * 4 >= total_tris {
        let mut raw: Vec<(RegionKind, Vec3, Vec<usize>)> = decomp
            .patches
            .into_iter()
            .map(|p| {
                let kind = match p.kind {
                    PatchKind::Flat { .. } => RegionKind::Flat,
                    PatchKind::Strip { .. } => RegionKind::Strip,
                    PatchKind::Corner | PatchKind::Free => RegionKind::Free,
                };
                (kind, p.normal, p.faces)
            })
            .collect();
        if raw.len() > FREEFORM_CAP {
            raw = merge_grouped_to_cap(mesh, raw, FREEFORM_CAP);
        }
        raw
    } else {
        freeform_regions(mesh, FREEFORM_CAP)
    };

    // Order largest-first and number 1-based (`r1..rN`).
    grouped.sort_by(|a, b| b.2.len().cmp(&a.2.len()));

    let edges = topology(mesh);
    let mut ids = vec![0u32; mesh.triangles.len()];
    let mut regions = Vec::with_capacity(grouped.len());
    for (idx, (kind, normal, faces)) in grouped.into_iter().enumerate() {
        let id = (idx + 1) as u32;
        let mut low = [f32::INFINITY; 3];
        let mut high = [f32::NEG_INFINITY; 3];
        for &face in &faces {
            ids[face] = id;
            for i in mesh.triangles[face] {
                let p = mesh.corners[i as usize].place;
                for j in 0..3 {
                    low[j] = low[j].min(p[j]);
                    high[j] = high[j].max(p[j]);
                }
            }
        }
        regions.push(Region {
            id,
            name: format!("r{id}"),
            kind,
            centre_m: std::array::from_fn(|i| 0.5 * (low[i] + high[i])),
            size_m: sub(high, low),
            triangles: faces.len(),
            normal,
        });
    }
    let mut curves = BTreeMap::<[u32; 2], Vec<[Vec3; 2]>>::new();
    let mut edges: Vec<_> = edges.into_iter().collect();
    edges.sort_unstable_by_key(|e| e.0);
    for (_, edge) in edges {
        let [a, b] = edge.faces.as_slice() else {
            continue;
        };
        let [a, b] = [ids[*a], ids[*b]];
        if a != b {
            curves
                .entry([a.min(b), a.max(b)])
                .or_default()
                .push(edge.endpoints);
        }
    }
    let borders = curves
        .into_iter()
        .map(|(pair, links)| Border { pair, links })
        .collect();
    Ok(Regions {
        source_digest: region_digest(mesh),
        face_region: ids,
        regions,
        borders,
    })
}

#[derive(Clone, Copy)]
struct BasinItem {
    height: f32,
    face: usize,
}
impl PartialEq for BasinItem {
    fn eq(&self, other: &Self) -> bool {
        self.height.to_bits() == other.height.to_bits() && self.face == other.face
    }
}
impl Eq for BasinItem {}
impl PartialOrd for BasinItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for BasinItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .height
            .total_cmp(&self.height)
            .then_with(|| other.face.cmp(&self.face))
    }
}

#[derive(Clone, Copy)]
struct MergeItem {
    cost: f32,
    a: usize,
    b: usize,
}
impl PartialEq for MergeItem {
    fn eq(&self, other: &Self) -> bool {
        self.cost.to_bits() == other.cost.to_bits() && self.a == other.a && self.b == other.b
    }
}
impl Eq for MergeItem {}
impl PartialOrd for MergeItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MergeItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.a.cmp(&self.a))
            .then_with(|| other.b.cmp(&self.b))
    }
}

fn unit(v: Vec3) -> Vec3 {
    let l = dot(v, v).sqrt();
    if l > 1e-12 {
        scale(v, 1.0 / l)
    } else {
        [0.0; 3]
    }
}

/// Merge an over-segmented faceted region list down to at most `cap` regions
/// by collapsing smallest / most-coplanar adjacent neighbours first.
fn merge_grouped_to_cap(
    mesh: &Mesh,
    mut grouped: Vec<(RegionKind, Vec3, Vec<usize>)>,
    cap: usize,
) -> Vec<(RegionKind, Vec3, Vec<usize>)> {
    let n = mesh.triangles.len();
    let m = grouped.len();
    if m <= cap || n == 0 {
        return grouped;
    }
    let mut label = vec![0usize; n];
    let mut reg_faces: Vec<Vec<usize>> = Vec::with_capacity(m);
    let mut reg_kind: Vec<RegionKind> = Vec::with_capacity(m);
    let mut reg_nsum: Vec<Vec3> = vec![[0.0; 3]; m];
    let mut reg_area: Vec<f32> = vec![0.0; m];
    let mut total_area = 0.0_f32;
    for (r, (kind, _, faces)) in grouped.drain(..).enumerate() {
        reg_kind.push(kind);
        for &fi in &faces {
            label[fi] = r;
            let [a, b, c] = mesh.triangles[fi].map(|i| mesh.corners[i as usize].place);
            let cr = cross(sub(b, a), sub(c, a));
            let area = 0.5 * dot(cr, cr).sqrt();
            reg_nsum[r] = add(reg_nsum[r], scale(unit(cr), area));
            reg_area[r] += area;
            total_area += area;
        }
        reg_faces.push(faces);
    }
    let total_area = total_area.max(1e-12);

    let mut adj: Vec<HashMap<usize, usize>> = vec![HashMap::new(); m];
    for edge in topology(mesh).values() {
        let [f1, f2] = edge.faces.as_slice() else {
            continue;
        };
        let (l1, l2) = (label[*f1], label[*f2]);
        if l1 != l2 {
            *adj[l1].entry(l2).or_default() += 1;
            *adj[l2].entry(l1).or_default() += 1;
        }
    }

    let mut parent: Vec<usize> = (0..m).collect();
    let mut alive = vec![true; m];
    let mut alive_count = m;
    let cost_of = |a: usize, b: usize, nsum: &[Vec3], area: &[f32]| -> f32 {
        let ndiff = 1.0 - dot(unit(nsum[a]), unit(nsum[b])).clamp(-1.0, 1.0);
        let min_frac = (area[a].min(area[b]) / total_area).max(1e-6);
        (0.15 + ndiff) * min_frac.powf(0.45)
    };
    let mut heap = BinaryHeap::new();
    for a in 0..m {
        for &b in adj[a].keys() {
            if a < b {
                heap.push(MergeItem {
                    cost: cost_of(a, b, &reg_nsum, &reg_area),
                    a,
                    b,
                });
            }
        }
    }
    let find = |parent: &mut [usize], mut x: usize| -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    };
    while alive_count > cap {
        let Some(item) = heap.pop() else {
            break;
        };
        let mut ra = find(&mut parent, item.a);
        let mut rb = find(&mut parent, item.b);
        if ra == rb || !alive[ra] || !alive[rb] || !adj[ra].contains_key(&rb) {
            continue;
        }
        let cur = cost_of(ra, rb, &reg_nsum, &reg_area);
        if (cur - item.cost).abs() > 1e-5 {
            heap.push(MergeItem {
                cost: cur,
                a: ra.min(rb),
                b: ra.max(rb),
            });
            continue;
        }
        if reg_faces[ra].len() < reg_faces[rb].len() {
            std::mem::swap(&mut ra, &mut rb);
        }
        parent[rb] = ra;
        alive[rb] = false;
        alive_count -= 1;
        let moved = std::mem::take(&mut reg_faces[rb]);
        reg_faces[ra].extend(moved);
        reg_nsum[ra] = add(reg_nsum[ra], reg_nsum[rb]);
        reg_area[ra] += reg_area[rb];
        adj[ra].remove(&rb);
        let rb_nbs: Vec<(usize, usize)> = adj[rb].drain().collect();
        for (nb, cnt) in rb_nbs {
            adj[nb].remove(&rb);
            if nb == ra || !alive[nb] {
                continue;
            }
            *adj[ra].entry(nb).or_default() += cnt;
            *adj[nb].entry(ra).or_default() += cnt;
            heap.push(MergeItem {
                cost: cost_of(ra, nb, &reg_nsum, &reg_area),
                a: ra.min(nb),
                b: ra.max(nb),
            });
        }
    }
    // Absorb tiny disconnected noise islands (< 16 tris) or excess disconnected components
    // into their nearest remaining region by centroid so r1..r16 stay meaningful.
    let mut alive_ids: Vec<usize> = (0..m).filter(|&r| alive[r]).collect();
    if alive_ids.len() > 1 {
        let centroid = |faces: &[usize]| -> Vec3 {
            let mut sum = [0.0_f32; 3];
            for &fi in faces {
                let [a, b, c] = mesh.triangles[fi].map(|i| mesh.corners[i as usize].place);
                sum = add(sum, scale(add(add(a, b), c), 1.0 / 3.0));
            }
            scale(sum, 1.0 / faces.len().max(1) as f32)
        };
        let mut cents: Vec<Vec3> = vec![[0.0; 3]; m];
        for &r in &alive_ids {
            cents[r] = centroid(&reg_faces[r]);
        }
        loop {
            alive_ids.retain(|&r| alive[r]);
            if alive_ids.len() <= 1 {
                break;
            }
            let &smallest = alive_ids
                .iter()
                .min_by_key(|&&r| reg_faces[r].len())
                .unwrap();
            let tiny_isolated = reg_faces[smallest].len() < 16 && adj[smallest].is_empty();
            if alive_ids.len() <= cap && !tiny_isolated {
                break;
            }
            let Some(&nearest) = alive_ids
                .iter()
                .filter(|&&r| r != smallest)
                .min_by(|&&a, &&b| {
                    let da = {
                        let d = sub(cents[a], cents[smallest]);
                        dot(d, d)
                    };
                    let db = {
                        let d = sub(cents[b], cents[smallest]);
                        dot(d, d)
                    };
                    da.total_cmp(&db)
                })
            else {
                break;
            };
            alive[smallest] = false;
            let moved = std::mem::take(&mut reg_faces[smallest]);
            reg_faces[nearest].extend(moved);
            reg_nsum[nearest] = add(reg_nsum[nearest], reg_nsum[smallest]);
            reg_area[nearest] += reg_area[smallest];
        }
    }
    (0..m)
        .filter(|&r| alive[r])
        .map(|r| {
            (
                reg_kind[r],
                unit(reg_nsum[r]),
                std::mem::take(&mut reg_faces[r]),
            )
        })
        .collect()
}

/// Segment an organic/free-form surface by watershed on curvature creases and
/// concave valleys, then merge smallest / weakest-crease neighbours until at
/// most `cap` usable regions remain.
fn freeform_regions(mesh: &Mesh, cap: usize) -> Vec<(RegionKind, Vec3, Vec<usize>)> {
    let n = mesh.triangles.len();
    if n == 0 {
        return Vec::new();
    }
    let mut fnorm = Vec::with_capacity(n);
    let mut farea = Vec::with_capacity(n);
    let mut fcen = Vec::with_capacity(n);
    for t in &mesh.triangles {
        let [a, b, c] = t.map(|i| mesh.corners[i as usize].place);
        let cr = cross(sub(b, a), sub(c, a));
        let mag = dot(cr, cr).sqrt();
        fnorm.push(if mag > 1e-12 {
            scale(cr, 1.0 / mag)
        } else {
            [0.0; 3]
        });
        farea.push(0.5 * mag);
        fcen.push(scale(add(a, add(b, c)), 1.0 / 3.0));
    }

    let mut nbrs: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n];
    let mut edge_weights: Vec<(usize, usize, f32)> = Vec::new();
    for edge in topology(mesh).values() {
        let [f1, f2] = edge.faces.as_slice() else {
            continue;
        };
        let [f1, f2] = [*f1, *f2];
        let ang = dot(fnorm[f1], fnorm[f2]).clamp(-1.0, 1.0).acos();
        // Weight concave valleys higher so cavities (eye sockets, mouth, folds) cut cleanly.
        let concave = dot(fnorm[f1], sub(fcen[f2], fcen[f1])) > 0.0;
        let w = ang * if concave { 1.8 } else { 1.0 };
        nbrs[f1].push((f2, w));
        nbrs[f2].push((f1, w));
        edge_weights.push((f1.min(f2), f1.max(f2), w));
    }
    for list in &mut nbrs {
        list.sort_unstable_by_key(|&(nb, _)| nb);
    }

    // Per-face crease/valley height, lightly smoothed so noisy triangles don't shatter basins.
    let mut height: Vec<f32> = (0..n)
        .map(|i| nbrs[i].iter().map(|&(_, w)| w).fold(0.0_f32, f32::max))
        .collect();
    for _ in 0..3 {
        let prev = height.clone();
        for i in 0..n {
            if nbrs[i].is_empty() {
                continue;
            }
            let avg = nbrs[i].iter().map(|&(nb, _)| prev[nb]).sum::<f32>() / nbrs[i].len() as f32;
            height[i] = 0.5 * prev[i] + 0.5 * avg;
        }
    }

    // Watershed priority-flood from local minima of crease/valley height.
    let mut label = vec![usize::MAX; n];
    let mut pq = BinaryHeap::new();
    let mut basins = 0usize;
    for i in 0..n {
        if nbrs[i]
            .iter()
            .all(|&(nb, _)| height[i] <= height[nb] + 1e-7)
        {
            label[i] = basins;
            basins += 1;
            pq.push(BasinItem {
                height: height[i],
                face: i,
            });
        }
    }
    if basins == 0 {
        label[0] = 0;
        basins = 1;
        pq.push(BasinItem {
            height: height[0],
            face: 0,
        });
    }
    while let Some(item) = pq.pop() {
        let lbl = label[item.face];
        for &(nb, _) in &nbrs[item.face] {
            if label[nb] == usize::MAX {
                label[nb] = lbl;
                pq.push(BasinItem {
                    height: item.height.max(height[nb]),
                    face: nb,
                });
            }
        }
    }
    // Catch any disconnected faces.
    for i in 0..n {
        if label[i] == usize::MAX {
            label[i] = basins;
            basins += 1;
        }
    }

    // Build region adjacency graph and merge weakest-border / smallest pairs until <= cap.
    let mut reg_faces: Vec<Vec<usize>> = vec![Vec::new(); basins];
    let mut reg_nsum: Vec<Vec3> = vec![[0.0; 3]; basins];
    let mut reg_area: Vec<f32> = vec![0.0; basins];
    let mut total_area = 0.0_f32;
    for i in 0..n {
        let r = label[i];
        reg_faces[r].push(i);
        reg_nsum[r] = add(reg_nsum[r], scale(fnorm[i], farea[i]));
        reg_area[r] += farea[i];
        total_area += farea[i];
    }
    let total_area = total_area.max(1e-12);

    let mut adj: Vec<HashMap<usize, (f32, usize)>> = vec![HashMap::new(); basins];
    for &(f1, f2, w) in &edge_weights {
        let l1 = label[f1];
        let l2 = label[f2];
        if l1 != l2 {
            let e1 = adj[l1].entry(l2).or_default();
            e1.0 += w;
            e1.1 += 1;
            let e2 = adj[l2].entry(l1).or_default();
            e2.0 += w;
            e2.1 += 1;
        }
    }

    let mut parent: Vec<usize> = (0..basins).collect();
    let mut alive = vec![false; basins];
    let mut alive_count = 0usize;
    for r in 0..basins {
        if !reg_faces[r].is_empty() {
            alive[r] = true;
            alive_count += 1;
        }
    }

    let pair_cost = |a: usize,
                     b: usize,
                     adj: &[HashMap<usize, (f32, usize)>],
                     nsum: &[Vec3],
                     area: &[f32]|
     -> f32 {
        let &(sw, cnt) = &adj[a][&b];
        let avg_w = sw / cnt.max(1) as f32;
        let ndiff = 1.0 - dot(unit(nsum[a]), unit(nsum[b])).clamp(-1.0, 1.0);
        let min_frac = (area[a].min(area[b]) / total_area).max(1e-6);
        (avg_w + 0.6 * ndiff) * min_frac.powf(0.35)
    };

    let mut heap = BinaryHeap::new();
    for a in 0..basins {
        if !alive[a] {
            continue;
        }
        for &b in adj[a].keys() {
            if a < b && alive[b] {
                heap.push(MergeItem {
                    cost: pair_cost(a, b, &adj, &reg_nsum, &reg_area),
                    a,
                    b,
                });
            }
        }
    }

    let find = |parent: &mut [usize], mut x: usize| -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    };

    while alive_count > cap {
        let Some(item) = heap.pop() else {
            break;
        };
        let mut ra = find(&mut parent, item.a);
        let mut rb = find(&mut parent, item.b);
        if ra == rb || !alive[ra] || !alive[rb] || !adj[ra].contains_key(&rb) {
            continue;
        }
        let cur = pair_cost(ra, rb, &adj, &reg_nsum, &reg_area);
        if (cur - item.cost).abs() > 1e-5 {
            heap.push(MergeItem {
                cost: cur,
                a: ra.min(rb),
                b: ra.max(rb),
            });
            continue;
        }
        if reg_faces[ra].len() < reg_faces[rb].len() {
            std::mem::swap(&mut ra, &mut rb);
        }
        parent[rb] = ra;
        alive[rb] = false;
        alive_count -= 1;
        let moved = std::mem::take(&mut reg_faces[rb]);
        reg_faces[ra].extend(moved);
        reg_nsum[ra] = add(reg_nsum[ra], reg_nsum[rb]);
        reg_area[ra] += reg_area[rb];
        adj[ra].remove(&rb);
        let rb_nbs: Vec<(usize, (f32, usize))> = adj[rb].drain().collect();
        for (nb, (sw, cnt)) in rb_nbs {
            adj[nb].remove(&rb);
            if nb == ra || !alive[nb] {
                continue;
            }
            let e1 = adj[ra].entry(nb).or_default();
            e1.0 += sw;
            e1.1 += cnt;
            let e2 = adj[nb].entry(ra).or_default();
            e2.0 += sw;
            e2.1 += cnt;
            let c = pair_cost(ra, nb, &adj, &reg_nsum, &reg_area);
            heap.push(MergeItem {
                cost: c,
                a: ra.min(nb),
                b: ra.max(nb),
            });
        }
    }

    (0..basins)
        .filter(|&r| alive[r])
        .map(|r| {
            (
                RegionKind::Free,
                unit(reg_nsum[r]),
                std::mem::take(&mut reg_faces[r]),
            )
        })
        .collect()
}

pub fn region_picture(mesh: &Mesh, model: &Regions, path: &Path) -> Result<(), Error> {
    if model.source_digest != region_digest(mesh) || model.face_region.len() != mesh.triangles.len()
    {
        return Err(refused(
            "region indices do not match this mesh",
            "fit regions on the matching source mesh",
        ));
    }
    let size = 512;
    let axes = [
        [0.8660254, 0.5, 0.0],
        [0.12940952, -0.22414386, -0.9659258],
        [0.4829629, -0.8365163, 0.25881904],
    ];
    let view = View::new(mesh, axes, size);
    let visible = raster_view(mesh, view);
    let mut labels = BTreeMap::<u32, (usize, usize, usize)>::new();
    let mut pixels = Vec::with_capacity((size * size) as usize);
    for (i, sample) in visible.iter().enumerate() {
        let colour = if sample.face == u32::MAX {
            [24, 30, 36, 255]
        } else {
            let id = model.face_region[sample.face as usize];
            let (n, x, y) = labels.entry(id).or_default();
            *n += 1;
            *x += i % size as usize;
            *y += i / size as usize;
            let tag = id.wrapping_mul(0x9E37_79B9).wrapping_add(0x7365_8AC3);
            let c = |shift: u32| (82_u32 + ((tag >> shift) & 127)) as u8;
            let neighbours = [
                i.checked_sub(1),
                Some(i + 1),
                i.checked_sub(size as usize),
                Some(i + size as usize),
            ];
            let border = neighbours
                .into_iter()
                .flatten()
                .filter_map(|j| visible.get(j))
                .any(|s| s.face == u32::MAX || model.face_region[s.face as usize] != id);
            if border {
                [42, 50, 59, 255]
            } else {
                [c(0), c(8), c(16), 255]
            }
        };
        pixels.push(colour);
    }
    let mut labels: Vec<_> = labels.into_iter().filter(|(_, r)| r.0 >= 140).collect();
    labels.sort_by_key(|(_, r)| std::cmp::Reverse(r.0));
    let mut occupied = vec![false; (size * size) as usize];
    for (id, (n, x, y)) in labels {
        let [x, y] = [x / n, y / n];
        if x < 16 || y < 8 || x + 16 >= size as usize || y + 8 >= size as usize {
            continue;
        }
        let sample = visible[y * size as usize + x];
        if sample.face == u32::MAX || model.face_region[sample.face as usize] != id {
            continue;
        }
        let label = format!("r{id}");
        let width = label.len() * 8 + 6;
        let start = x.saturating_sub(width / 2);
        if start + width >= size as usize
            || (y - 7..=y + 7).any(|line| {
                occupied[line * size as usize + start..line * size as usize + start + width]
                    .iter()
                    .any(|&v| v)
            })
        {
            continue;
        }
        for line in y - 7..=y + 7 {
            let offset = line * size as usize + start;
            pixels[offset..offset + width].fill([25, 30, 36, 255]);
            occupied[offset..offset + width].fill(true);
        }
        for (i, digit) in label.bytes().enumerate() {
            let mask = GLYPHS[if digit == b'r' {
                10
            } else {
                (digit - b'0') as usize
            }];
            for dy in 0..5 {
                for dx in 0..3 {
                    if mask & (1 << ((4 - dy) * 3 + 2 - dx)) == 0 {
                        continue;
                    }
                    for yy in 0..2 {
                        for xx in 0..2 {
                            let at = (y - 5 + 2 * dy + yy) * size as usize
                                + start
                                + 3
                                + i * 8
                                + 2 * dx
                                + xx;
                            pixels[at] = [255, 250, 231, 255];
                        }
                    }
                }
            }
        }
    }
    save(path, &png([size; 2], pixels.as_flattened())?)
}

const GLYPHS: [u16; 11] = [
    0b111_101_101_101_111,
    0b010_110_010_010_111,
    0b111_001_111_100_111,
    0b111_001_111_001_111,
    0b101_101_111_001_001,
    0b111_100_111_001_111,
    0b111_100_111_101_111,
    0b111_001_010_010_010,
    0b111_101_111_101_111,
    0b111_101_111_001_111,
    0b000_110_101_100_100,
];

pub(crate) fn region_digest(mesh: &Mesh) -> Digest {
    let places: Vec<_> = mesh
        .corners
        .iter()
        .map(|corner| [corner.place, corner.normal])
        .collect();
    Digest::of_parts([
        (
            "places and normals",
            bytemuck::cast_slice(places.as_slice()),
        ),
        ("triangles", bytemuck::cast_slice(mesh.triangles.as_slice())),
    ])
}
