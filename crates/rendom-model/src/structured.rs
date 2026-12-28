//! Structured region-complex remeshing: decompose a closed surface into flat
//! planes, rounded bevel strips and corner patches, resample shared border
//! curves to equal steps, build bevel strips as clean quad grids, corners as
//! clean patches, and flat faces without stars or slivers.

use crate::check::shape;
use crate::planar::{distance, make_tree};
use parry3d::math::Vector;
use parry3d::query::PointQuery;
use parry3d::shape::TriMesh;
use rendom_core::Error;
use rendom_core::math::{Vec3, add, cross, dot, scale, sub};
use rendom_mesh::{Corner, Mesh};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet, VecDeque};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PatchKind {
    Flat { plane: usize },
    Strip { flats: [usize; 2] },
    Corner,
    Free,
}

pub(crate) struct Plane {
    pub(crate) axis: Vec3,
    pub(crate) offset: f32,
}

pub(crate) struct Patch {
    pub(crate) kind: PatchKind,
    pub(crate) faces: Vec<usize>,
    pub(crate) normal: Vec3,
}

pub(crate) struct Decomposition {
    pub(crate) positions: Vec<Vec3>,
    pub(crate) wtris: Vec<[u32; 3]>,
    pub(crate) he_face: HashMap<(u32, u32), usize>,
    pub(crate) planes: Vec<Plane>,
    pub(crate) face_region: Vec<usize>,
    pub(crate) patches: Vec<Patch>,
    pub(crate) med_edge: f32,
}

pub(crate) struct StructuredReport {
    pub(crate) flat_regions: usize,
    pub(crate) bevel_strips: usize,
    pub(crate) corner_patches: usize,
    pub(crate) border_curves: usize,
    pub(crate) sampled_error_mm: f32,
}

pub(crate) enum StructuredOutcome {
    Done(Mesh, StructuredReport),
    Skipped(String),
}

#[derive(Clone, Copy)]
struct HeapItem {
    dist: f32,
    face: usize,
    flat: usize,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits()
            && self.face == other.face
            && self.flat == other.flat
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| self.face.cmp(&other.face))
            .then_with(|| self.flat.cmp(&other.flat))
    }
}

fn pkey(p: Vec3) -> [u32; 3] {
    p.map(|v| if v == 0.0 { 0 } else { v.to_bits() })
}

fn vlen(v: Vec3) -> f32 {
    dot(v, v).sqrt()
}

fn vdist(a: Vec3, b: Vec3) -> f32 {
    vlen(sub(a, b))
}

fn unit(v: Vec3) -> Vec3 {
    let l = vlen(v);
    if l > 1e-12 {
        scale(v, 1.0 / l)
    } else {
        [0.0; 3]
    }
}

fn lerp3(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    add(scale(a, 1.0 - t), scale(b, t))
}

fn snap_axis(axis: Vec3) -> Vec3 {
    if let Some(i) = (0..3).find(|&k| axis[k].abs() > 0.9995) {
        std::array::from_fn(|j| if j == i { axis[i].signum() } else { 0.0 })
    } else {
        axis
    }
}

/// Decompose a welded triangle mesh into clean flat planes, 4-sided bevel
/// strips between flat pairs, corner patches, and remaining free curved zones.
pub(crate) fn decompose(input: &Mesh, error_mm: f32) -> Decomposition {
    let tolerance = (error_mm * 0.001).max(0.0005);
    let mut weld = HashMap::new();
    let mut positions = Vec::new();
    let canonical: Vec<u32> = input
        .corners
        .iter()
        .map(|c| {
            *weld.entry(pkey(c.place)).or_insert_with(|| {
                let id = positions.len() as u32;
                positions.push(c.place);
                id
            })
        })
        .collect();
    let wtris: Vec<[u32; 3]> = input
        .triangles
        .iter()
        .map(|t| t.map(|i| canonical[i as usize]))
        .collect();

    let mut he_face = HashMap::with_capacity(wtris.len() * 3);
    let mut edges: HashMap<[u32; 2], Vec<usize>> = HashMap::with_capacity(wtris.len() * 2);
    for (fi, &[a, b, c]) in wtris.iter().enumerate() {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            he_face.insert((u, v), fi);
            edges.entry([u.min(v), u.max(v)]).or_default().push(fi);
        }
    }
    let mut nbrs = vec![Vec::new(); wtris.len()];
    let mut elens = Vec::with_capacity(edges.len());
    for (&[u, v], fs) in &edges {
        elens.push(vdist(positions[u as usize], positions[v as usize]));
        if let [a, b] = fs.as_slice() {
            nbrs[*a].push(*b);
            nbrs[*b].push(*a);
        }
    }
    for n in &mut nbrs {
        n.sort_unstable();
    }
    elens.sort_unstable_by(|a, b| a.total_cmp(b));
    let med_edge = elens.get(elens.len() / 2).copied().unwrap_or(0.01);

    let mut fnorm = Vec::with_capacity(wtris.len());
    let mut farea = Vec::with_capacity(wtris.len());
    let mut fcen = Vec::with_capacity(wtris.len());
    for &[a, b, c] in &wtris {
        let [pa, pb, pc] = [a, b, c].map(|i| positions[i as usize]);
        let cr = cross(sub(pb, pa), sub(pc, pa));
        let mag = vlen(cr);
        fnorm.push(if mag > 1e-12 {
            scale(cr, 1.0 / mag)
        } else {
            [0.0; 3]
        });
        farea.push(0.5 * mag);
        fcen.push(scale(add(pa, add(pb, pc)), 1.0 / 3.0));
    }

    let total_area: f32 = farea.iter().sum::<f32>().max(1e-12);

    // First test strict raw geometric flatness (exact on smooth surfaces like
    // milled/rounded wood). Only fall back to edge-aware normal smoothing when
    // high-frequency surface grain (like rough stone) tilts individual faces.
    let raw_flat: Vec<bool> = (0..wtris.len())
        .map(|fi| {
            farea[fi] > 1e-12
                && !nbrs[fi].is_empty()
                && nbrs[fi].iter().all(|&nb| dot(fnorm[fi], fnorm[nb]) > 0.996)
        })
        .collect();
    let raw_flat_area: f32 = raw_flat
        .iter()
        .enumerate()
        .filter_map(|(i, &ok)| ok.then_some(farea[i]))
        .sum();
    let noisy_surface = raw_flat_area < 0.25 * total_area;
    let (snorm, locally_flat) = if noisy_surface {
        let mut s = fnorm.clone();
        for _ in 0..2 {
            let prev = s.clone();
            for fi in 0..wtris.len() {
                let mut sum = scale(prev[fi], farea[fi]);
                for &nb in &nbrs[fi] {
                    if dot(prev[fi], prev[nb]) > 0.94 {
                        sum = add(sum, scale(prev[nb], farea[nb]));
                    }
                }
                s[fi] = unit(sum);
            }
        }
        let lf: Vec<bool> = (0..wtris.len())
            .map(|fi| {
                farea[fi] > 1e-12
                    && !nbrs[fi].is_empty()
                    && nbrs[fi].iter().all(|&nb| dot(s[fi], s[nb]) > 0.992)
            })
            .collect();
        (s, lf)
    } else {
        (fnorm.clone(), raw_flat)
    };

    let mut order: Vec<usize> = (0..wtris.len()).filter(|&fi| locally_flat[fi]).collect();
    order.sort_unstable_by(|&a, &b| farea[b].total_cmp(&farea[a]).then(a.cmp(&b)));

    // Cluster dominant normal modes strictly from locally-flat faces so
    // bevel facets cannot form bogus tilted plane modes.
    let mut dirs: Vec<(Vec3, f32)> = Vec::new();
    for &fi in &order {
        let n = snorm[fi];
        let a = farea[fi];
        let best = dirs
            .iter()
            .enumerate()
            .map(|(idx, (sv, _))| (idx, dot(n, unit(*sv))))
            .filter(|&(_, c)| c > 0.997)
            .max_by(|x, y| x.1.total_cmp(&y.1));
        if let Some((idx, _)) = best {
            dirs[idx].0 = add(dirs[idx].0, scale(n, a));
            dirs[idx].1 += a;
        } else if dirs.len() < 128 {
            dirs.push((scale(n, a), a));
        }
    }
    let modes: Vec<Vec3> = dirs
        .into_iter()
        .filter(|(_, sup)| *sup >= total_area * 0.002)
        .map(|(sv, _)| snap_axis(unit(sv)))
        .collect();

    // Vote plane offsets per mode using a tight geometric tolerance so
    // plane detection stays crisp regardless of the final error budget.
    let plane_tol = (0.35 * tolerance).clamp(0.0014, 0.0018);
    let mut raw_planes: Vec<(Vec3, f32, f32)> = Vec::new();
    for axis in modes {
        let mut offs: Vec<(f32, f32)> = order
            .iter()
            .copied()
            .filter(|&fi| dot(snorm[fi], axis) > 0.996)
            .map(|fi| (dot(axis, fcen[fi]), farea[fi]))
            .collect();
        offs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut i = 0;
        while i < offs.len() {
            let j = i + offs[i..].partition_point(|&(d, _)| d <= offs[i].0 + plane_tol);
            let sup: f32 = offs[i..j].iter().map(|&(_, a)| a).sum();
            if sup >= total_area * 0.0004 {
                let off = offs[i..j].iter().map(|&(d, a)| d * a).sum::<f32>() / sup;
                raw_planes.push((axis, off, sup));
            }
            i = j;
        }
    }

    let dist_lim = (0.35 * tolerance).clamp(0.0014, 0.0018);
    let mut fplane: Vec<Option<usize>> = vec![None; wtris.len()];
    for (fi, &t) in wtris.iter().enumerate() {
        let mut best: Option<(f32, usize)> = None;
        for (pi, &(axis, off, _)) in raw_planes.iter().enumerate() {
            let sf = dot(snorm[fi], axis);
            let gf = dot(fnorm[fi], axis);
            if sf > 0.986 && gf > 0.955 {
                let dmax = t
                    .iter()
                    .map(|&v| (dot(axis, positions[v as usize]) - off).abs())
                    .fold(0.0_f32, f32::max);
                if dmax <= dist_lim {
                    let score = dmax / plane_tol + 5.0 * (1.0 - sf);
                    if best.is_none_or(|(bs, _)| score < bs) {
                        best = Some((score, pi));
                    }
                }
            }
        }
        fplane[fi] = best.map(|(_, pi)| pi);
    }

    // Remove 1-triangle sawtooth teeth along flat borders.
    for _ in 0..3 {
        let prev = fplane.clone();
        for fi in 0..wtris.len() {
            if nbrs[fi].len() < 2 {
                continue;
            }
            let mut counts: BTreeMap<Option<usize>, usize> = BTreeMap::new();
            for &nb in &nbrs[fi] {
                *counts.entry(prev[nb]).or_default() += 1;
            }
            let Some((top, c)) = counts.into_iter().max_by_key(|&(_, c)| c) else {
                continue;
            };
            if c >= 2 && top != prev[fi] {
                match top {
                    None => fplane[fi] = None,
                    Some(pi) => {
                        let (axis, off, _) = raw_planes[pi];
                        let dmax = wtris[fi]
                            .iter()
                            .map(|&v| (dot(axis, positions[v as usize]) - off).abs())
                            .fold(0.0_f32, f32::max);
                        if dmax <= dist_lim * 1.35 && dot(fnorm[fi], axis) > 0.94 {
                            fplane[fi] = Some(pi);
                        }
                    }
                }
            }
        }
    }

    // Connected components of flat faces.
    let mut flat_id: Vec<Option<usize>> = vec![None; wtris.len()];
    let mut planes = Vec::new();
    let mut flat_faces: Vec<Vec<usize>> = Vec::new();
    for seed in 0..wtris.len() {
        let Some(pi) = fplane[seed] else {
            continue;
        };
        if flat_id[seed].is_some() {
            continue;
        }
        let fid = flat_faces.len();
        let mut q = VecDeque::from([seed]);
        let mut comp = Vec::new();
        flat_id[seed] = Some(fid);
        while let Some(u) = q.pop_front() {
            comp.push(u);
            for &nb in &nbrs[u] {
                if fplane[nb] == Some(pi) && flat_id[nb].is_none() {
                    flat_id[nb] = Some(fid);
                    q.push_back(nb);
                }
            }
        }
        if comp.len() >= 6 {
            // Refit exact plane from this component's faces.
            let nsum = comp
                .iter()
                .fold([0.0; 3], |acc, &f| add(acc, scale(fnorm[f], farea[f])));
            let axis = snap_axis(if vlen(nsum) > 1e-12 {
                unit(nsum)
            } else {
                raw_planes[pi].0
            });
            let sup: f32 = comp.iter().map(|&f| farea[f]).sum::<f32>().max(1e-12);
            let offset = comp
                .iter()
                .map(|&f| dot(axis, fcen[f]) * farea[f])
                .sum::<f32>()
                / sup;
            planes.push(Plane { axis, offset });
            flat_faces.push(comp);
        } else {
            for u in comp {
                flat_id[u] = None;
            }
        }
    }

    // Multi-source Dijkstra on non-flat faces to find up to 4 nearest flat regions.
    let mut dist_map: Vec<Vec<(usize, f32)>> = vec![Vec::new(); wtris.len()];
    let mut pq = BinaryHeap::new();
    for fi in 0..wtris.len() {
        if let Some(fid) = flat_id[fi] {
            for &nb in &nbrs[fi] {
                if flat_id[nb].is_none() {
                    let d = vdist(fcen[fi], fcen[nb]);
                    if update_nearest(&mut dist_map[nb], fid, d) {
                        pq.push(HeapItem {
                            dist: d,
                            face: nb,
                            flat: fid,
                        });
                    }
                }
            }
        }
    }
    while let Some(item) = pq.pop() {
        let current = dist_map[item.face]
            .iter()
            .find(|&&(f, _)| f == item.flat)
            .map_or(f32::INFINITY, |&(_, d)| d);
        if item.dist > current + 1e-9 {
            continue;
        }
        for &nb in &nbrs[item.face] {
            if flat_id[nb].is_some() {
                continue;
            }
            let nd = item.dist + vdist(fcen[item.face], fcen[nb]);
            if update_nearest(&mut dist_map[nb], item.flat, nd) {
                pq.push(HeapItem {
                    dist: nd,
                    face: nb,
                    flat: item.flat,
                });
            }
        }
    }

    let bbox_diag = vlen(input.size());
    let max_strip_arc = (0.14 * bbox_diag).max(0.08);
    let corner_margin = (0.9 * med_edge).max(0.008);

    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    enum NfTag {
        Strip(usize, usize),
        Corner,
        Free,
    }

    let mut nftag = vec![NfTag::Free; wtris.len()];
    for fi in 0..wtris.len() {
        if flat_id[fi].is_some() {
            continue;
        }
        let items = &mut dist_map[fi];
        items.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        if items.len() < 2 {
            nftag[fi] = NfTag::Free;
            continue;
        }
        let (f1, d1) = items[0];
        let (f2, d2) = items[1];
        if d1 + d2 > max_strip_arc {
            nftag[fi] = NfTag::Free;
            continue;
        }
        let n1 = planes[f1].axis;
        let n2 = planes[f2].axis;
        if dot(n1, n2).abs() > 0.96 {
            nftag[fi] = NfTag::Corner;
            continue;
        }
        let e = unit(cross(n1, n2));
        let tilted = dot(fnorm[fi], e).abs() > 0.25;
        let near_third = items.get(2).is_some_and(|&(_, d3)| d3 < d2 + corner_margin);
        nftag[fi] = if tilted || near_third {
            NfTag::Corner
        } else {
            NfTag::Strip(f1.min(f2), f1.max(f2))
        };
    }

    // Smooth non-flat strip/corner tags to make end-cap cuts clean.
    for _ in 0..3 {
        let prev = nftag.clone();
        for fi in 0..wtris.len() {
            if flat_id[fi].is_some() {
                continue;
            }
            let mut counts: BTreeMap<NfTag, usize> = BTreeMap::new();
            for &nb in &nbrs[fi] {
                if flat_id[nb].is_none() {
                    *counts.entry(prev[nb]).or_default() += 1;
                }
            }
            if let Some((top, c)) = counts.into_iter().max_by_key(|&(_, c)| c)
                && c >= 2
            {
                nftag[fi] = top;
            }
        }
    }

    // Assemble regions: flats first, then validated 4-sided strips, then corners/free.
    let mut face_region = vec![usize::MAX; wtris.len()];
    let mut patches = Vec::new();
    for (fid, comp) in flat_faces.into_iter().enumerate() {
        let rid = patches.len();
        for &f in &comp {
            face_region[f] = rid;
        }
        patches.push(Patch {
            kind: PatchKind::Flat { plane: fid },
            faces: comp,
            normal: planes[fid].axis,
        });
    }

    let mut seen: Vec<bool> = flat_id.iter().map(Option::is_some).collect();
    for seed in 0..wtris.len() {
        if seen[seed] {
            continue;
        }
        let NfTag::Strip(a, b) = nftag[seed] else {
            continue;
        };
        let mut q = VecDeque::from([seed]);
        let mut comp = Vec::new();
        seen[seed] = true;
        while let Some(u) = q.pop_front() {
            comp.push(u);
            for &nb in &nbrs[u] {
                if !seen[nb] && nftag[nb] == NfTag::Strip(a, b) {
                    seen[nb] = true;
                    q.push_back(nb);
                }
            }
        }
        let valid = comp.len() >= 8
            && is_clean_four_sided_strip(&comp, a, b, &wtris, &he_face, &face_region);
        if valid {
            let rid = patches.len();
            for &f in &comp {
                face_region[f] = rid;
            }
            let avg = unit(
                comp.iter()
                    .fold([0.0; 3], |s, &f| add(s, scale(fnorm[f], farea[f]))),
            );
            patches.push(Patch {
                kind: PatchKind::Strip { flats: [a, b] },
                faces: comp,
                normal: avg,
            });
        } else {
            for f in comp {
                nftag[f] = NfTag::Corner;
                seen[f] = false;
            }
        }
    }

    // Remaining unassigned non-flat components -> Corner or Free.
    let corner_area_limit = 0.02 * bbox_diag * bbox_diag;
    let mut tiny_corners = Vec::new();
    for seed in 0..wtris.len() {
        if face_region[seed] != usize::MAX {
            continue;
        }
        let rid = patches.len();
        let mut q = VecDeque::from([seed]);
        let mut comp = Vec::new();
        face_region[seed] = rid;
        let mut area = 0.0_f32;
        let mut nsum = [0.0; 3];
        let mut free_votes = 0;
        while let Some(u) = q.pop_front() {
            comp.push(u);
            area += farea[u];
            nsum = add(nsum, scale(fnorm[u], farea[u]));
            if nftag[u] == NfTag::Free {
                free_votes += 1;
            }
            for &nb in &nbrs[u] {
                if face_region[nb] == usize::MAX {
                    face_region[nb] = rid;
                    q.push_back(nb);
                }
            }
        }
        let (euler, loops, pinched) = region_topology(&comp, &wtris);
        let is_corner = euler == 1
            && loops == 1
            && pinched == 0
            && area <= corner_area_limit
            && free_votes * 2 < comp.len();
        if comp.len() <= 2 {
            tiny_corners.push(rid);
        }
        patches.push(Patch {
            kind: if is_corner {
                PatchKind::Corner
            } else {
                PatchKind::Free
            },
            faces: comp,
            normal: unit(nsum),
        });
    }

    // Absorb 1-2 triangle microscopic corner slivers into an adjacent Flat or
    // Corner region when doing so keeps the target region pinch-free.
    for rid in tiny_corners {
        let faces = patches[rid].faces.clone();
        let mut adj_counts: BTreeMap<usize, usize> = BTreeMap::new();
        for &f in &faces {
            for &nb in &nbrs[f] {
                let nr = face_region[nb];
                if nr != rid && !matches!(patches[nr].kind, PatchKind::Strip { .. }) {
                    *adj_counts.entry(nr).or_default() += 1;
                }
            }
        }
        if let Some((target, _)) = adj_counts.into_iter().max_by_key(|&(_, c)| c) {
            let mut merged = patches[target].faces.clone();
            merged.extend(&faces);
            let (_, _, pinched) = region_topology(&merged, &wtris);
            if pinched == 0 {
                for &f in &faces {
                    face_region[f] = target;
                }
                patches[target].faces = merged;
                patches[rid].faces.clear();
            }
        }
    }
    if patches.iter().any(|p| p.faces.is_empty()) {
        let mut remap = vec![usize::MAX; patches.len()];
        let mut compact = Vec::with_capacity(patches.len());
        for (old_id, patch) in patches.into_iter().enumerate() {
            if patch.faces.is_empty() {
                continue;
            }
            let new_id = compact.len();
            remap[old_id] = new_id;
            compact.push(patch);
        }
        for p in &mut compact {
            if let PatchKind::Strip { flats: [a, b] } = &mut p.kind {
                *a = remap[*a];
                *b = remap[*b];
            }
        }
        for r in &mut face_region {
            *r = remap[*r];
        }
        patches = compact;
    }

    Decomposition {
        positions,
        wtris,
        he_face,
        planes,
        face_region,
        patches,
        med_edge,
    }
}

fn update_nearest(list: &mut Vec<(usize, f32)>, flat: usize, dist: f32) -> bool {
    if let Some(entry) = list.iter_mut().find(|(f, _)| *f == flat) {
        if dist < entry.1 {
            entry.1 = dist;
            return true;
        }
        return false;
    }
    if list.len() < 4 {
        list.push((flat, dist));
        return true;
    }
    if let Some((idx, &(_, worst))) = list
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.1.total_cmp(&b.1.1))
        && dist < worst
    {
        list[idx] = (flat, dist);
        return true;
    }
    false
}

fn region_topology(comp: &[usize], wtris: &[[u32; 3]]) -> (isize, usize, usize) {
    let mut bedges: HashSet<(u32, u32)> = HashSet::new();
    let mut verts = HashSet::new();
    let mut uedges = HashSet::new();
    for &fi in comp {
        let [a, b, c] = wtris[fi];
        verts.extend([a, b, c]);
        for (u, v) in [(a, b), (b, c), (c, a)] {
            uedges.insert([u.min(v), u.max(v)]);
            if !bedges.remove(&(v, u)) {
                bedges.insert((u, v));
            }
        }
    }
    let mut out: HashMap<u32, Vec<u32>> = HashMap::new();
    for &(u, v) in &bedges {
        out.entry(u).or_default().push(v);
    }
    let pinched = out.values().filter(|vs| vs.len() > 1).count();
    let mut visited = HashSet::new();
    let mut loops = 0;
    for &(u, v) in &bedges {
        if visited.contains(&(u, v)) {
            continue;
        }
        loops += 1;
        let mut cur = (u, v);
        while visited.insert(cur) {
            let Some(nxts) = out.get(&cur.1) else {
                break;
            };
            let next = nxts
                .iter()
                .copied()
                .find(|&w| !visited.contains(&(cur.1, w)))
                .unwrap_or(nxts[0]);
            cur = (cur.1, next);
        }
    }
    let euler = verts.len() as isize - uedges.len() as isize + comp.len() as isize;
    (euler, loops, pinched)
}

fn is_clean_four_sided_strip(
    comp: &[usize],
    flat_a: usize,
    flat_b: usize,
    wtris: &[[u32; 3]],
    he_face: &HashMap<(u32, u32), usize>,
    face_region: &[usize],
) -> bool {
    let (euler, loops, pinched) = region_topology(comp, wtris);
    if euler != 1 || loops != 1 || pinched != 0 {
        return false;
    }
    let mut bedges: HashMap<(u32, u32), usize> = HashMap::new();
    for &fi in comp {
        let [x, y, z] = wtris[fi];
        for (u, v) in [(x, y), (y, z), (z, x)] {
            if bedges.remove(&(v, u)).is_none() {
                let Some(&opp) = he_face.get(&(v, u)) else {
                    return false;
                };
                bedges.insert((u, v), face_region[opp]);
            }
        }
    }
    let mut next_of: HashMap<u32, (u32, usize)> = HashMap::with_capacity(bedges.len());
    for ((u, v), nr) in bedges {
        if next_of.insert(u, (v, nr)).is_some() {
            return false;
        }
    }
    let Some(&start) = next_of.keys().next() else {
        return false;
    };
    let mut labels = Vec::with_capacity(next_of.len());
    let mut cur = start;
    loop {
        let Some(&(v, nr)) = next_of.get(&cur) else {
            return false;
        };
        let tag = if nr == flat_a {
            0u8
        } else if nr == flat_b {
            1u8
        } else {
            2u8
        };
        labels.push(tag);
        cur = v;
        if cur == start {
            break;
        }
        if labels.len() > next_of.len() + 1 {
            return false;
        }
    }
    let mut runs: Vec<u8> = Vec::new();
    for tag in labels {
        if runs.last() != Some(&tag) {
            runs.push(tag);
        }
    }
    if runs.len() > 1 && runs.first() == runs.last() {
        runs.pop();
    }
    matches!(
        runs.as_slice(),
        [0, 2, 1, 2] | [1, 2, 0, 2] | [2, 0, 2, 1] | [2, 1, 2, 0]
    )
}

struct Curve {
    verts: Vec<u32>,
    left: usize,
    right: usize,
    closed: bool,
}

struct StripSides {
    rail_a: Vec<(usize, bool)>,
    cap_1: Vec<(usize, bool)>,
    rail_b: Vec<(usize, bool)>,
    cap_0: Vec<(usize, bool)>,
}

/// Remesh a closed mesh using its structured flat/strip/corner region complex.
/// Returns `StructuredOutcome::Skipped(why)` when the mesh has no structured
/// flat+strip decomposition so callers can fall back cleanly.
pub(crate) fn remesh_structured(input: &Mesh, error_mm: f32) -> Result<StructuredOutcome, Error> {
    let before = shape(input);
    if !before.closed
        || input.parts.len() != 1
        || !input.pictures.is_empty()
        || !input.patterns.is_empty()
        || input.corners.iter().any(|c| c.colour != [1.0; 4])
    {
        return Ok(StructuredOutcome::Skipped(
            "input is not a single closed unpainted surface".into(),
        ));
    }

    let decomp = decompose(input, error_mm);
    let flat_count = decomp
        .patches
        .iter()
        .filter(|p| matches!(p.kind, PatchKind::Flat { .. }))
        .count();
    let strip_count = decomp
        .patches
        .iter()
        .filter(|p| matches!(p.kind, PatchKind::Strip { .. }))
        .count();
    let free_count = decomp
        .patches
        .iter()
        .filter(|p| matches!(p.kind, PatchKind::Free))
        .count();
    if flat_count < 4 || strip_count == 0 {
        return Ok(StructuredOutcome::Skipped(format!(
            "found {flat_count} flat regions and {strip_count} bevel strips"
        )));
    }
    if free_count > 0 {
        return Ok(StructuredOutcome::Skipped(format!(
            "found {free_count} large freeform curved regions alongside {flat_count} flats and {strip_count} strips"
        )));
    }

    // Every region must have pinch-free boundary loops.
    for (rid, patch) in decomp.patches.iter().enumerate() {
        let (_, loops, pinched) = region_topology(&patch.faces, &decomp.wtris);
        if pinched > 0 || loops == 0 {
            return Ok(StructuredOutcome::Skipped(format!(
                "region r{rid} ({:?}) had {loops} loops and {pinched} pinched vertices",
                patch.kind
            )));
        }
    }

    let tolerance = error_mm * 0.001;

    // 1. Collect all directed border half-edges (u -> v) where left != right.
    let mut border_he: HashMap<(u32, u32), (usize, usize)> = HashMap::new();
    let mut bdeg = vec![0usize; decomp.positions.len()];
    let mut reg_out: Vec<HashMap<u32, u32>> = vec![HashMap::new(); decomp.patches.len()];
    for (&(u, v), &fl) in &decomp.he_face {
        let Some(&fr) = decomp.he_face.get(&(v, u)) else {
            return Ok(StructuredOutcome::Skipped(
                "missing opposite half-edge on border".into(),
            ));
        };
        let rl = decomp.face_region[fl];
        let rr = decomp.face_region[fr];
        if rl != rr {
            border_he.insert((u, v), (rl, rr));
            if u < v {
                bdeg[u as usize] += 1;
                bdeg[v as usize] += 1;
            }
            if reg_out[rl].insert(u, v).is_some() {
                return Ok(StructuredOutcome::Skipped(format!(
                    "region r{rl} had a branching border vertex"
                )));
            }
        }
    }

    let mut is_junction: Vec<bool> = bdeg.iter().map(|&d| d != 0 && d != 2).collect();

    // Mark the 4 corner vertices of every Strip as junctions so every rail and
    // end-cap is cleanly split into border curves.
    for (rid, patch) in decomp.patches.iter().enumerate() {
        let PatchKind::Strip { flats: [a, b] } = patch.kind else {
            continue;
        };
        let out = &reg_out[rid];
        let Some(&start) = out.keys().next() else {
            return Ok(StructuredOutcome::Skipped(format!(
                "strip r{rid} had no border edges"
            )));
        };
        let mut loop_edges = Vec::with_capacity(out.len());
        let mut cur = start;
        loop {
            let nxt = out[&cur];
            let (_, opp) = border_he[&(cur, nxt)];
            let tag = if opp == a {
                0u8
            } else if opp == b {
                1u8
            } else {
                2u8
            };
            loop_edges.push((cur, tag));
            cur = nxt;
            if cur == start {
                break;
            }
        }
        let n = loop_edges.len();
        for i in 0..n {
            if loop_edges[i].1 != loop_edges[(i + n - 1) % n].1 {
                is_junction[loop_edges[i].0 as usize] = true;
            }
        }
    }

    // 2. Trace all canonical Border Curves (each undirected border edge once).
    let mut curves: Vec<Curve> = Vec::new();
    let mut he_curve: HashMap<(u32, u32), (usize, bool)> = HashMap::new();
    let mut sorted_he: Vec<((u32, u32), (usize, usize))> =
        border_he.iter().map(|(&k, &v)| (k, v)).collect();
    sorted_he.sort_unstable_by_key(|&(k, _)| k);

    // First trace open curves starting at junctions.
    for &((u, v), (rl, rr)) in &sorted_he {
        if !is_junction[u as usize] || he_curve.contains_key(&(u, v)) {
            continue;
        }
        let cid = curves.len();
        let mut verts = vec![u, v];
        let mut cur_u = u;
        let mut cur_v = v;
        loop {
            he_curve.insert((cur_u, cur_v), (cid, false));
            he_curve.insert((cur_v, cur_u), (cid, true));
            if is_junction[cur_v as usize] {
                break;
            }
            let nxt = reg_out[rl][&cur_v];
            verts.push(nxt);
            cur_u = cur_v;
            cur_v = nxt;
        }
        curves.push(Curve {
            verts,
            left: rl,
            right: rr,
            closed: false,
        });
    }
    // Then trace any junction-free closed loops (e.g. a hole on a flat face).
    for &((u, v), (rl, rr)) in &sorted_he {
        if he_curve.contains_key(&(u, v)) {
            continue;
        }
        let cid = curves.len();
        let mut verts = vec![u];
        let mut cur_u = u;
        let mut cur_v = v;
        loop {
            he_curve.insert((cur_u, cur_v), (cid, false));
            he_curve.insert((cur_v, cur_u), (cid, true));
            verts.push(cur_v);
            if cur_v == u {
                break;
            }
            let nxt = reg_out[rl][&cur_v];
            cur_u = cur_v;
            cur_v = nxt;
        }
        curves.push(Curve {
            verts,
            left: rl,
            right: rr,
            closed: true,
        });
    }

    // 3. Extract each region's ordered boundary loops as sequences of (curve_id, rev).
    let mut region_loops: Vec<Vec<Vec<(usize, bool)>>> = vec![Vec::new(); decomp.patches.len()];
    for (rid, out) in reg_out.iter().enumerate() {
        let mut visited = HashSet::new();
        let mut keys: Vec<u32> = out.keys().copied().collect();
        keys.sort_unstable();
        for start in keys {
            if visited.contains(&start) {
                continue;
            }
            let mut loop_curves: Vec<(usize, bool)> = Vec::new();
            let mut cur = start;
            loop {
                visited.insert(cur);
                let nxt = out[&cur];
                let entry = he_curve[&(cur, nxt)];
                if loop_curves.last() != Some(&entry) {
                    loop_curves.push(entry);
                }
                cur = nxt;
                if cur == start {
                    break;
                }
            }
            if loop_curves.len() > 1 && loop_curves.first() == loop_curves.last() {
                loop_curves.pop();
            }
            region_loops[rid].push(loop_curves);
        }
    }

    // 4. Refine junction positions gently onto adjacent flat planes (within 0.4 * tol).
    let mut jpos = decomp.positions.clone();
    let mut vert_flats: Vec<Vec<usize>> = vec![Vec::new(); decomp.positions.len()];
    for (rid, patch) in decomp.patches.iter().enumerate() {
        if let PatchKind::Flat { .. } = patch.kind {
            let mut seen_v = HashSet::new();
            for &fi in &patch.faces {
                for v in decomp.wtris[fi] {
                    if is_junction[v as usize] && seen_v.insert(v) {
                        vert_flats[v as usize].push(rid);
                    }
                }
            }
        }
    }
    for v in 0..decomp.positions.len() {
        if !is_junction[v] || vert_flats[v].is_empty() {
            continue;
        }
        let orig = decomp.positions[v];
        let mut p = orig;
        for _ in 0..4 {
            for &rid in &vert_flats[v] {
                if let PatchKind::Flat { plane } = decomp.patches[rid].kind {
                    let pl = &decomp.planes[plane];
                    let err = dot(pl.axis, p) - pl.offset;
                    p = sub(p, scale(pl.axis, err));
                }
            }
        }
        if vdist(p, orig) <= (0.35 * tolerance).min(0.0020) {
            jpos[v] = p;
        }
    }

    // Build small per-region source TriMeshes for accurate local surface projection.
    let mut region_trees: Vec<Option<TriMesh>> = Vec::with_capacity(decomp.patches.len());
    for patch in &decomp.patches {
        if matches!(patch.kind, PatchKind::Flat { .. }) {
            region_trees.push(None);
        } else {
            region_trees.push(build_patch_tree(
                &patch.faces,
                &decomp.wtris,
                &decomp.positions,
            ));
        }
    }
    let full_tree = make_tree(input)?;

    // 5. Smooth & straighten border polylines (removing marching-cubes sawtooth).
    let mut curve_pts: Vec<Vec<Vec3>> = Vec::with_capacity(curves.len());
    for curve in &curves {
        let mut pts: Vec<Vec3> = curve.verts.iter().map(|&v| jpos[v as usize]).collect();
        let kl = decomp.patches[curve.left].kind;
        let kr = decomp.patches[curve.right].kind;
        let flat_plane = match (kl, kr) {
            (PatchKind::Flat { plane }, _) | (_, PatchKind::Flat { plane }) => Some(plane),
            _ => None,
        };
        let two_flats = match (kl, kr) {
            (PatchKind::Flat { plane: pa }, PatchKind::Flat { plane: pb }) => Some((pa, pb)),
            _ => None,
        };
        let is_strip_rail = matches!(
            (kl, kr),
            (PatchKind::Flat { .. }, PatchKind::Strip { .. })
                | (PatchKind::Strip { .. }, PatchKind::Flat { .. })
        );

        let straight_lim = (0.55 * decomp.med_edge).min(0.45 * tolerance);
        if let Some((pa, pb)) = two_flats {
            // Project onto intersection of two planes when straight.
            let pla = &decomp.planes[pa];
            let plb = &decomp.planes[pb];
            let mid_len = pts.len().saturating_sub(2);
            for p in pts.iter_mut().skip(1).take(mid_len) {
                let orig = *p;
                let mut q = orig;
                for _ in 0..4 {
                    q = sub(q, scale(pla.axis, dot(pla.axis, q) - pla.offset));
                    q = sub(q, scale(plb.axis, dot(plb.axis, q) - plb.offset));
                }
                if vdist(q, orig) <= straight_lim {
                    *p = q;
                }
            }
            if !try_straighten(&mut pts, curve.closed, straight_lim) {
                smooth_polyline(
                    &mut pts,
                    curve.closed,
                    8,
                    None,
                    Some(&full_tree),
                    0.35 * tolerance,
                );
            }
        } else if is_strip_rail {
            if let Some(pi) = flat_plane {
                let pl = &decomp.planes[pi];
                for p in &mut pts {
                    *p = sub(*p, scale(pl.axis, dot(pl.axis, *p) - pl.offset));
                }
                if !try_straighten(&mut pts, curve.closed, straight_lim) {
                    smooth_polyline(&mut pts, curve.closed, 12, Some(pl), None, 0.35 * tolerance);
                }
            }
        } else if let Some(pi) = flat_plane {
            let pl = &decomp.planes[pi];
            for p in &mut pts {
                *p = sub(*p, scale(pl.axis, dot(pl.axis, *p) - pl.offset));
            }
            if !try_straighten(&mut pts, curve.closed, straight_lim * 0.75) {
                smooth_polyline(&mut pts, curve.closed, 8, Some(pl), None, 0.35 * tolerance);
            }
        } else {
            let tree = region_trees[curve.left]
                .as_ref()
                .or(region_trees[curve.right].as_ref())
                .unwrap_or(&full_tree);
            smooth_polyline(
                &mut pts,
                curve.closed,
                6,
                None,
                Some(tree),
                0.35 * tolerance,
            );
        }
        curve_pts.push(pts);
    }

    let curve_len: Vec<f32> = curve_pts.iter().map(|pts| polyline_length(pts)).collect();

    // 6. Parse each Strip's 4 sides and choose synchronized step counts!
    let mut strip_sides: HashMap<usize, StripSides> = HashMap::new();
    let mut strip_widths: Vec<f32> = Vec::new();
    for (rid, patch) in decomp.patches.iter().enumerate() {
        let PatchKind::Strip { flats: [a, b] } = patch.kind else {
            continue;
        };
        let Some(sides) = extract_strip_sides(&region_loops[rid][0], &curves, a, b) else {
            return Ok(StructuredOutcome::Skipped(format!(
                "strip r{rid} did not split into 2 rails and 2 caps"
            )));
        };
        let w0: f32 = sides.cap_0.iter().map(|&(cid, _)| curve_len[cid]).sum();
        let w1: f32 = sides.cap_1.iter().map(|&(cid, _)| curve_len[cid]).sum();
        strip_widths.push(0.5 * (w0 + w1));
        strip_sides.insert(rid, sides);
    }
    strip_widths.sort_unstable_by(|a, b| a.total_cmp(b));
    let med_width = strip_widths
        .get(strip_widths.len() / 2)
        .copied()
        .unwrap_or(0.02);

    // Choose default bevel cross-section segments M and longitudinal step length
    // so bevel quads keep aspect ratio <= ~2.8 (minimum triangle angle >= 19°!).
    let mut steps: Vec<Option<usize>> = vec![None; curves.len()];
    let mut strip_m: HashMap<usize, usize> = HashMap::new();
    let mut strip_n: HashMap<usize, usize> = HashMap::new();

    // First assign strip end-cap step counts M.
    for (rid, sides) in &strip_sides {
        let PatchKind::Strip { flats: [a, b] } = decomp.patches[*rid].kind else {
            continue;
        };
        let w0: f32 = sides.cap_0.iter().map(|&(cid, _)| curve_len[cid]).sum();
        let w1: f32 = sides.cap_1.iter().map(|&(cid, _)| curve_len[cid]).sum();
        let w = 0.5 * (w0 + w1);
        let na = decomp.patches[a].normal;
        let nb = decomp.patches[b].normal;
        let theta = dot(na, nb).clamp(-1.0, 1.0).acos().max(0.25);
        let radius = w / theta;
        let mut m = 1usize;
        while m < 4 && radius * (1.0 - (theta / (2.0 * m as f32)).cos()) > 0.4 * tolerance {
            m += 1;
        }
        // Keep rounded bevels visibly smooth (at least 2 quads across when wide enough).
        if w >= 0.012 && theta >= 0.9 && error_mm <= 12.0 {
            m = m.max(2);
        }
        let cap_min = sides.cap_0.len().max(sides.cap_1.len());
        m = m.max(cap_min).min(4);
        strip_m.insert(*rid, m);

        for cap in [&sides.cap_0, &sides.cap_1] {
            if cap.len() <= m {
                distribute_steps(cap, m, &curve_len, &mut steps);
            } else {
                for &(cid, _) in cap {
                    steps[cid] = Some(1);
                }
            }
        }
    }

    // Now assign synchronized longitudinal step counts N for both rails of every Strip.
    let default_w_step = (med_width / 2.0).max(0.008);
    let max_long_step = (3.1 * default_w_step).clamp(0.028, 0.060);
    for (rid, sides) in &strip_sides {
        let m = strip_m[rid];
        let w0: f32 = sides.cap_0.iter().map(|&(cid, _)| curve_len[cid]).sum();
        let w1: f32 = sides.cap_1.iter().map(|&(cid, _)| curve_len[cid]).sum();
        let quad_w = (0.5 * (w0 + w1) / m as f32).max(0.006);
        let step_len = (3.1 * quad_w).clamp(0.024, max_long_step);
        let la: f32 = sides.rail_a.iter().map(|&(cid, _)| curve_len[cid]).sum();
        let lb: f32 = sides.rail_b.iter().map(|&(cid, _)| curve_len[cid]).sum();
        let min_n = sides.rail_a.len().max(sides.rail_b.len());
        let n = ((0.5 * (la + lb) / step_len).round() as usize)
            .max(min_n)
            .max(1);
        strip_n.insert(*rid, n);
        distribute_steps(&sides.rail_a, n, &curve_len, &mut steps);
        distribute_steps(&sides.rail_b, n, &curve_len, &mut steps);
    }

    // Assign step counts for any remaining curves (Flat-Flat seams, Corner-Flat edges, loops),
    // ensuring genuinely curved arcs and L-bends (measured on the smoothed curve,
    // not raw voxel sawtooth) get enough equal steps to stay within the error budget.
    let curve_dev_lim = (0.32 * tolerance).max(0.0012);
    for cid in 0..curves.len() {
        let mut n = steps[cid]
            .unwrap_or_else(|| ((curve_len[cid] / max_long_step).round() as usize).max(1));
        if curves[cid].closed {
            n = n.max(6);
        }
        let is_strip_curve = strip_sides.values().any(|s| {
            s.rail_a.iter().any(|&(c, _)| c == cid)
                || s.rail_b.iter().any(|&(c, _)| c == cid)
                || s.cap_0.iter().any(|&(c, _)| c == cid)
                || s.cap_1.iter().any(|&(c, _)| c == cid)
        });
        if !is_strip_curve {
            while n < 16
                && polyline_max_deviation(
                    &curve_pts[cid],
                    &sample_polyline_equal(&curve_pts[cid], n, curves[cid].closed),
                ) > curve_dev_lim
            {
                n += 1;
            }
        }
        steps[cid] = Some(n);
    }

    // Also refine any genuinely curved Strip rails (e.g. arched window bevels) synchronously.
    for sides in strip_sides.values() {
        let mut need = 0usize;
        for chain in [&sides.rail_a, &sides.rail_b] {
            for &(cid, _) in chain {
                let mut n = steps[cid].unwrap_or(1);
                while n < 16
                    && polyline_max_deviation(
                        &curve_pts[cid],
                        &sample_polyline_equal(&curve_pts[cid], n, curves[cid].closed),
                    ) > curve_dev_lim
                {
                    n += 1;
                }
                if n > steps[cid].unwrap_or(1) {
                    steps[cid] = Some(n);
                }
            }
            let total: usize = chain.iter().map(|&(cid, _)| steps[cid].unwrap_or(1)).sum();
            need = need.max(total);
        }
        distribute_steps(&sides.rail_a, need, &curve_len, &mut steps);
        distribute_steps(&sides.rail_b, need, &curve_len, &mut steps);
    }

    // Guarantee every region boundary loop has at least 3 resampled edges
    // (never collapsing a 2-curve lens into a degenerate 2-vertex digon).
    let mut curve_strip_rail: HashMap<usize, usize> = HashMap::new();
    for (&rid, sides) in &strip_sides {
        for &(cid, _) in sides.rail_a.iter().chain(&sides.rail_b) {
            curve_strip_rail.insert(cid, rid);
        }
    }
    for _ in 0..4 {
        let mut changed = false;
        for loops in &region_loops {
            for chain in loops {
                let total: usize = chain.iter().map(|&(cid, _)| steps[cid].unwrap_or(1)).sum();
                if total < 3 {
                    // Prefer bumping a non-strip curve, otherwise bump the longest curve and sync its strip.
                    let pick = chain
                        .iter()
                        .copied()
                        .filter(|&(cid, _)| !curve_strip_rail.contains_key(&cid))
                        .max_by(|a, b| curve_len[a.0].total_cmp(&curve_len[b.0]))
                        .or_else(|| {
                            chain
                                .iter()
                                .copied()
                                .max_by(|a, b| curve_len[a.0].total_cmp(&curve_len[b.0]))
                        });
                    if let Some((cid, _)) = pick {
                        let need = 3 - total;
                        let next = steps[cid].unwrap_or(1) + need;
                        steps[cid] = Some(next);
                        if let Some(&srid) = curve_strip_rail.get(&cid) {
                            let sides = &strip_sides[&srid];
                            let na: usize = sides
                                .rail_a
                                .iter()
                                .map(|&(c, _)| steps[c].unwrap_or(1))
                                .sum();
                            let nb: usize = sides
                                .rail_b
                                .iter()
                                .map(|&(c, _)| steps[c].unwrap_or(1))
                                .sum();
                            let target = na.max(nb);
                            distribute_steps(&sides.rail_a, target, &curve_len, &mut steps);
                            distribute_steps(&sides.rail_b, target, &curve_len, &mut steps);
                        }
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    // 7. Allocate global vertices for all junctions and resampled curve interiors!
    let mut out_pos: Vec<Vec3> = Vec::new();
    let mut global_junction: HashMap<u32, u32> = HashMap::new();
    for (v, &is_j) in is_junction.iter().enumerate() {
        if is_j {
            let gid = out_pos.len() as u32;
            out_pos.push(jpos[v]);
            global_junction.insert(v as u32, gid);
        }
    }

    let mut curve_gverts: Vec<Vec<u32>> = Vec::with_capacity(curves.len());
    for (cid, curve) in curves.iter().enumerate() {
        let n = steps[cid].unwrap_or(1);
        let sampled = sample_polyline_equal(&curve_pts[cid], n, curve.closed);
        let mut gverts = Vec::with_capacity(n + 1);
        if curve.closed {
            for &p in sampled.iter().take(n) {
                let gid = out_pos.len() as u32;
                out_pos.push(p);
                gverts.push(gid);
            }
            gverts.push(gverts[0]);
        } else {
            let start_g = global_junction[&curve.verts[0]];
            let end_g = global_junction[curve.verts.last().expect("non-empty curve")];
            gverts.push(start_g);
            for &p in sampled.iter().skip(1).take(n.saturating_sub(1)) {
                let gid = out_pos.len() as u32;
                out_pos.push(p);
                gverts.push(gid);
            }
            gverts.push(end_g);
        }
        curve_gverts.push(gverts);
    }

    // 8. Mesh EVERY region cleanly inside its exact resampled boundary loops!
    let mut out_tris: Vec<[u32; 3]> = Vec::new();
    let mut used_edges: HashSet<[u32; 2]> = HashSet::new();
    for gv in &curve_gverts {
        for w in gv.windows(2) {
            used_edges.insert([w[0].min(w[1]), w[0].max(w[1])]);
        }
    }
    let mut flat_regions = 0;
    let mut bevel_strips = 0;
    let mut corner_patches = 0;

    for (rid, patch) in decomp.patches.iter().enumerate() {
        let before_tris = out_tris.len();
        match patch.kind {
            PatchKind::Strip { flats: [a, b] } => {
                let sides = &strip_sides[&rid];
                let rail_a = concat_chain(&sides.rail_a, &curve_gverts);
                let cap_1 = concat_chain(&sides.cap_1, &curve_gverts);
                let mut rail_b = concat_chain(&sides.rail_b, &curve_gverts);
                rail_b.reverse();
                let mut cap_0 = concat_chain(&sides.cap_0, &curve_gverts);
                cap_0.reverse();

                let tree = region_trees[rid].as_ref().unwrap_or(&full_tree);
                if rail_a.len() == rail_b.len()
                    && cap_0.len() == cap_1.len()
                    && rail_a.len() >= 2
                    && cap_0.len() >= 2
                    && rail_a[0] == cap_0[0]
                    && rail_b[0] == *cap_0.last().unwrap()
                    && *rail_a.last().unwrap() == cap_1[0]
                    && *rail_b.last().unwrap() == *cap_1.last().unwrap()
                {
                    let na = decomp.patches[a].normal;
                    let nb = decomp.patches[b].normal;
                    mesh_strip_quad_grid(
                        &rail_a,
                        &rail_b,
                        &cap_0,
                        &cap_1,
                        na,
                        nb,
                        tree,
                        &mut out_pos,
                        &mut out_tris,
                    );
                    bevel_strips += 1;
                } else {
                    // Fallback: triangulate strip boundary loop cleanly on local tangent plane.
                    let loops = build_region_boundary_loops(&region_loops[rid], &curve_gverts);
                    let Some(tris) = mesh_curved_patch(
                        &loops,
                        patch.normal,
                        max_long_step,
                        tree,
                        &used_edges,
                        &mut out_pos,
                    ) else {
                        return Ok(StructuredOutcome::Skipped(format!(
                            "strip fallback triangulation failed on r{rid}"
                        )));
                    };
                    out_tris.extend(tris);
                    bevel_strips += 1;
                }
            }
            PatchKind::Flat { plane } => {
                let loops = build_region_boundary_loops(&region_loops[rid], &curve_gverts);
                let pl = &decomp.planes[plane];
                let Some(tris) = mesh_flat_patch(&loops, pl, max_long_step, &mut out_pos) else {
                    return Ok(StructuredOutcome::Skipped(format!(
                        "flat triangulation failed on r{rid}"
                    )));
                };
                out_tris.extend(tris);
                flat_regions += 1;
            }
            PatchKind::Corner | PatchKind::Free => {
                let loops = build_region_boundary_loops(&region_loops[rid], &curve_gverts);
                let tree = region_trees[rid].as_ref().unwrap_or(&full_tree);
                let Some(tris) = mesh_curved_patch(
                    &loops,
                    patch.normal,
                    max_long_step,
                    tree,
                    &used_edges,
                    &mut out_pos,
                ) else {
                    return Ok(StructuredOutcome::Skipped(format!(
                        "corner patch triangulation failed on r{rid}"
                    )));
                };
                out_tris.extend(tris);
                corner_patches += 1;
            }
        }
        for &[x, y, z] in &out_tris[before_tris..] {
            used_edges.insert([x.min(y), x.max(y)]);
            used_edges.insert([y.min(z), y.max(z)]);
            used_edges.insert([z.min(x), z.max(x)]);
        }
    }

    // 9. Post-process: equalize high-valence stars and fix narrow angles
    // without crossing sharp creases or exceeding the surface budget.
    let mut locked_edges: HashSet<[u32; 2]> = HashSet::new();
    for gv in &curve_gverts {
        for w in gv.windows(2) {
            locked_edges.insert([w[0].min(w[1]), w[0].max(w[1])]);
        }
    }
    optimize_valence_and_angles(
        &out_pos,
        &mut out_tris,
        &locked_edges,
        &full_tree,
        tolerance,
    );

    // 10. Build final Mesh with crisp shading normals (smooth across bevels, sharp across creases).
    let mesh = build_shaded_mesh(input, &out_pos, &out_tris);
    let after = shape(&mesh);
    if !after.closed
        || after.components != before.components
        || after.euler_characteristic != before.euler_characteristic
        || after.non_manifold_edges > 0
        || after.non_manifold_vertices > 0
        || after.turned_edges > 0
        || after.degenerate_faces > 0
    {
        return Ok(StructuredOutcome::Skipped(format!(
            "structured mesh topology mismatch (closed={}, comp={}, euler={}, bdry={}, nm_e={}, nm_v={}, turned={}, degen={})",
            after.closed,
            after.components,
            after.euler_characteristic,
            after.boundary_edges,
            after.non_manifold_edges,
            after.non_manifold_vertices,
            after.turned_edges,
            after.degenerate_faces,
        )));
    }

    let other = make_tree(&mesh)?;
    let sampled = distance(&mesh, &full_tree).max(distance(input, &other));
    if sampled > tolerance {
        return Ok(StructuredOutcome::Skipped(format!(
            "structured mesh sampled {:.2} mm > {:.2} mm budget",
            sampled * 1000.0,
            error_mm
        )));
    }

    Ok(StructuredOutcome::Done(
        mesh,
        StructuredReport {
            flat_regions,
            bevel_strips,
            corner_patches,
            border_curves: curves.len(),
            sampled_error_mm: sampled * 1000.0,
        },
    ))
}

fn build_patch_tree(faces: &[usize], wtris: &[[u32; 3]], positions: &[Vec3]) -> Option<TriMesh> {
    let mut local_map = HashMap::new();
    let mut pts = Vec::new();
    let mut tris = Vec::with_capacity(faces.len());
    for &fi in faces {
        let t = wtris[fi].map(|v| {
            *local_map.entry(v).or_insert_with(|| {
                let id = pts.len() as u32;
                pts.push(Vector::from_array(positions[v as usize]));
                id
            })
        });
        tris.push(t);
    }
    TriMesh::new(pts, tris).ok()
}

fn try_straighten(pts: &mut [Vec3], closed: bool, max_dev: f32) -> bool {
    if closed || pts.len() <= 2 {
        return false;
    }
    let a = pts[0];
    let b = *pts.last().unwrap();
    let ab = sub(b, a);
    let len2 = dot(ab, ab);
    if len2 < 1e-12 {
        return false;
    }
    let max_d = pts[1..pts.len() - 1]
        .iter()
        .map(|&p| {
            let t = (dot(sub(p, a), ab) / len2).clamp(0.0, 1.0);
            vdist(p, add(a, scale(ab, t)))
        })
        .fold(0.0_f32, f32::max);
    if max_d > max_dev {
        return false;
    }
    let n = pts.len() - 1;
    for p in pts.iter_mut().skip(1).take(n - 1) {
        let t = (dot(sub(*p, a), ab) / len2).clamp(0.0, 1.0);
        *p = add(a, scale(ab, t));
    }
    true
}

fn smooth_polyline(
    pts: &mut [Vec3],
    closed: bool,
    passes: usize,
    plane: Option<&Plane>,
    tree: Option<&TriMesh>,
    max_shift: f32,
) {
    let orig = pts.to_vec();
    let n = pts.len();
    if n < 3 {
        return;
    }
    for _ in 0..passes {
        let prev = pts.to_vec();
        let range = if closed { 0..n - 1 } else { 1..n - 1 };
        for i in range {
            let p_prev = if i == 0 { prev[n - 2] } else { prev[i - 1] };
            let p_next = if i + 1 >= n { prev[1] } else { prev[i + 1] };
            let mid = scale(add(p_prev, p_next), 0.5);
            let mut cand = lerp3(prev[i], mid, 0.5);
            if let Some(pl) = plane {
                cand = sub(cand, scale(pl.axis, dot(pl.axis, cand) - pl.offset));
            } else if let Some(tr) = tree {
                cand = tr
                    .project_local_point(Vector::from_array(cand), false)
                    .point
                    .to_array();
            }
            if vdist(cand, orig[i]) <= max_shift {
                pts[i] = cand;
            }
        }
        if closed {
            pts[n - 1] = pts[0];
        }
    }
}

fn polyline_length(pts: &[Vec3]) -> f32 {
    pts.windows(2).map(|w| vdist(w[0], w[1])).sum()
}

fn polyline_max_deviation(orig: &[Vec3], approx: &[Vec3]) -> f32 {
    if approx.len() < 2 {
        return 0.0;
    }
    orig.iter()
        .map(|&p| {
            approx
                .windows(2)
                .map(|w| {
                    let ab = sub(w[1], w[0]);
                    let l2 = dot(ab, ab);
                    if l2 < 1e-12 {
                        vdist(p, w[0])
                    } else {
                        let t = (dot(sub(p, w[0]), ab) / l2).clamp(0.0, 1.0);
                        vdist(p, add(w[0], scale(ab, t)))
                    }
                })
                .fold(f32::INFINITY, f32::min)
        })
        .fold(0.0_f32, f32::max)
}

fn sample_polyline_equal(pts: &[Vec3], steps: usize, closed: bool) -> Vec<Vec3> {
    let steps = steps.max(1);
    let mut cum = Vec::with_capacity(pts.len());
    cum.push(0.0_f32);
    for w in pts.windows(2) {
        cum.push(cum.last().unwrap() + vdist(w[0], w[1]));
    }
    let total = *cum.last().unwrap_or(&0.0);
    let mut out = Vec::with_capacity(steps + 1);
    for k in 0..=steps {
        if k == 0 {
            out.push(pts[0]);
            continue;
        }
        if k == steps {
            out.push(if closed { pts[0] } else { *pts.last().unwrap() });
            continue;
        }
        let target = total * (k as f32 / steps as f32);
        let idx = cum.partition_point(|&d| d < target).saturating_sub(1);
        let seg = (cum[idx + 1] - cum[idx]).max(1e-12);
        let t = ((target - cum[idx]) / seg).clamp(0.0, 1.0);
        out.push(lerp3(pts[idx], pts[idx + 1], t));
    }
    out
}

fn extract_strip_sides(
    loop_curves: &[(usize, bool)],
    curves: &[Curve],
    flat_a: usize,
    flat_b: usize,
) -> Option<StripSides> {
    let mut tagged: Vec<(u8, (usize, bool))> = Vec::with_capacity(loop_curves.len());
    for &(cid, rev) in loop_curves {
        let opp = if rev {
            curves[cid].left
        } else {
            curves[cid].right
        };
        let tag = if opp == flat_a {
            0u8
        } else if opp == flat_b {
            1u8
        } else {
            2u8
        };
        tagged.push((tag, (cid, rev)));
    }
    // Rotate so index 0 is the start of the flat_a (tag 0) run.
    let n = tagged.len();
    let start = (0..n).find(|&i| tagged[i].0 == 0 && tagged[(i + n - 1) % n].0 != 0)?;
    tagged.rotate_left(start);

    let mut groups: Vec<(u8, Vec<(usize, bool)>)> = Vec::new();
    for (tag, item) in tagged {
        if let Some(last) = groups.last_mut()
            && last.0 == tag
        {
            last.1.push(item);
        } else {
            groups.push((tag, vec![item]));
        }
    }
    if groups.len() != 4
        || groups[0].0 != 0
        || groups[1].0 != 2
        || groups[2].0 != 1
        || groups[3].0 != 2
    {
        return None;
    }
    Some(StripSides {
        rail_a: groups[0].1.clone(),
        cap_1: groups[1].1.clone(),
        rail_b: groups[2].1.clone(),
        cap_0: groups[3].1.clone(),
    })
}

fn distribute_steps(
    chain: &[(usize, bool)],
    total: usize,
    curve_len: &[f32],
    steps: &mut [Option<usize>],
) {
    if chain.len() == 1 {
        let cid = chain[0].0;
        let current = steps[cid].unwrap_or(total);
        steps[cid] = Some(current.max(total));
        return;
    }
    let len_sum: f32 = chain
        .iter()
        .map(|&(cid, _)| curve_len[cid])
        .sum::<f32>()
        .max(1e-9);
    let mut alloc: Vec<usize> = chain
        .iter()
        .map(|&(cid, _)| ((curve_len[cid] / len_sum * total as f32).round() as usize).max(1))
        .collect();
    while alloc.iter().sum::<usize>() > total {
        if let Some((i, _)) = alloc
            .iter()
            .enumerate()
            .filter(|&(_, &c)| c > 1)
            .max_by_key(|&(_, &c)| c)
        {
            alloc[i] -= 1;
        } else {
            break;
        }
    }
    while alloc.iter().sum::<usize>() < total {
        if let Some((i, _)) = chain
            .iter()
            .enumerate()
            .max_by(|a, b| curve_len[a.1.0].total_cmp(&curve_len[b.1.0]))
        {
            alloc[i] += 1;
        } else {
            break;
        }
    }
    for (&(cid, _), &n) in chain.iter().zip(&alloc) {
        steps[cid] = Some(steps[cid].map_or(n, |cur| cur.max(n)));
    }
}

fn concat_chain(chain: &[(usize, bool)], curve_gverts: &[Vec<u32>]) -> Vec<u32> {
    let mut out = Vec::new();
    for &(cid, rev) in chain {
        let gv = &curve_gverts[cid];
        if rev {
            if out.is_empty() {
                out.extend(gv.iter().rev().copied());
            } else {
                out.extend(gv.iter().rev().skip(1).copied());
            }
        } else if out.is_empty() {
            out.extend(gv.iter().copied());
        } else {
            out.extend(gv.iter().skip(1).copied());
        }
    }
    out
}

fn build_region_boundary_loops(
    region_loop_curves: &[Vec<(usize, bool)>],
    curve_gverts: &[Vec<u32>],
) -> Vec<Vec<u32>> {
    region_loop_curves
        .iter()
        .map(|chain| {
            let mut ring = concat_chain(chain, curve_gverts);
            if ring.len() > 1 && ring.first() == ring.last() {
                ring.pop();
            }
            ring
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn mesh_strip_quad_grid(
    rail_a: &[u32],
    rail_b: &[u32],
    cap_0: &[u32],
    cap_1: &[u32],
    na: Vec3,
    nb: Vec3,
    tree: &TriMesh,
    out_pos: &mut Vec<Vec3>,
    out_tris: &mut Vec<[u32; 3]>,
) {
    let n = rail_a.len() - 1;
    let m = cap_0.len() - 1;
    let mut grid = vec![vec![0u32; m + 1]; n + 1];
    for k in 0..=n {
        grid[k][0] = rail_a[k];
        grid[k][m] = rail_b[k];
    }
    for j in 0..=m {
        grid[0][j] = cap_0[j];
        grid[n][j] = cap_1[j];
    }

    // Coons patch initial positions + local surface projection onto strip triangles.
    let bisector = unit(add(na, nb));
    let mut interior = vec![vec![[0.0; 3]; m + 1]; n + 1];
    for k in 0..=n {
        interior[k][0] = out_pos[grid[k][0] as usize];
        interior[k][m] = out_pos[grid[k][m] as usize];
    }
    for j in 0..=m {
        interior[0][j] = out_pos[grid[0][j] as usize];
        interior[n][j] = out_pos[grid[n][j] as usize];
    }
    for k in 1..n {
        let s = k as f32 / n as f32;
        let a_k = interior[k][0];
        let b_k = interior[k][m];
        let chord = vdist(a_k, b_k);
        for j in 1..m {
            let t = j as f32 / m as f32;
            // Coons bilinear + cap bulge interpolation, nudged slightly outward along bisector.
            let p_rail = lerp3(a_k, b_k, t);
            let p_cap = lerp3(interior[0][j], interior[n][j], s);
            let p_lin = lerp3(
                lerp3(interior[0][0], interior[0][m], t),
                lerp3(interior[n][0], interior[n][m], t),
                s,
            );
            let guess = add(
                sub(add(p_rail, p_cap), p_lin),
                scale(bisector, 0.02 * chord),
            );
            interior[k][j] = tree
                .project_local_point(Vector::from_array(guess), false)
                .point
                .to_array();
        }
    }
    // Equalize cross-section arc spacing across each slice k so every quad
    // across a 2-quad or 3-quad bevel has matching width and angle >= 15 deg.
    if m >= 2 {
        for k in 1..n {
            let slice = interior[k].clone();
            let equalized = sample_polyline_equal(&slice, m, false);
            for j in 1..m {
                interior[k][j] = tree
                    .project_local_point(Vector::from_array(equalized[j]), false)
                    .point
                    .to_array();
            }
        }
    }
    // 2 light longitudinal smoothing passes projected onto the strip surface.
    for _ in 0..2 {
        let prev = interior.clone();
        for j in 1..m {
            for k in 1..n {
                let mid = scale(add(prev[k - 1][j], prev[k + 1][j]), 0.5);
                let cand = lerp3(prev[k][j], mid, 0.4);
                interior[k][j] = tree
                    .project_local_point(Vector::from_array(cand), false)
                    .point
                    .to_array();
            }
        }
    }
    for k in 1..n {
        for j in 1..m {
            let p = safe_interior_point(
                interior[k][j],
                lerp3(interior[k][0], interior[k][m], j as f32 / m as f32),
                &[
                    interior[k][0],
                    interior[k][m],
                    interior[k - 1][j],
                    interior[k + 1][j],
                ],
            );
            let gid = out_pos.len() as u32;
            out_pos.push(p);
            grid[k][j] = gid;
        }
    }

    // Emit N x M quads split along the better-angle diagonal.
    for k in 0..n {
        for j in 0..m {
            let a = grid[k][j];
            let b = grid[k + 1][j];
            let c = grid[k + 1][j + 1];
            let d = grid[k][j + 1];
            let min_ac = tri_min_angle3(out_pos, [a, b, c]).min(tri_min_angle3(out_pos, [a, c, d]));
            let min_bd = tri_min_angle3(out_pos, [a, b, d]).min(tri_min_angle3(out_pos, [b, c, d]));
            if min_ac >= min_bd {
                out_tris.push([a, b, c]);
                out_tris.push([a, c, d]);
            } else {
                out_tris.push([a, b, d]);
                out_tris.push([b, c, d]);
            }
        }
    }
}

fn tri_min_angle3(pos: &[Vec3], [a, b, c]: [u32; 3]) -> f32 {
    let p = [a, b, c].map(|i| pos[i as usize]);
    let cr = cross(sub(p[1], p[0]), sub(p[2], p[0]));
    let area = vlen(cr);
    if area <= 1e-16 {
        return 0.0;
    }
    (0..3)
        .map(|i| area.atan2(dot(sub(p[(i + 1) % 3], p[i]), sub(p[(i + 2) % 3], p[i]))))
        .fold(std::f32::consts::PI, f32::min)
}

fn frame_aligned(normal: Vec3, loops: &[Vec<u32>], out_pos: &[Vec3]) -> (Vec3, Vec3) {
    // Align X axis with the longest boundary edge projected onto the plane
    // so rectangular faces produce clean aligned interior grids.
    let mut best_dir = None;
    let mut best_len = 0.0_f32;
    for ring in loops {
        for i in 0..ring.len() {
            let a = out_pos[ring[i] as usize];
            let b = out_pos[ring[(i + 1) % ring.len()] as usize];
            let d = sub(b, a);
            let proj = sub(d, scale(normal, dot(d, normal)));
            let l = vlen(proj);
            if l > best_len {
                best_len = l;
                best_dir = Some(scale(proj, 1.0 / l));
            }
        }
    }
    let right = best_dir.unwrap_or_else(|| {
        unit(cross(
            if normal[2].abs() < 0.8 {
                [0.0, 0.0, 1.0]
            } else {
                [1.0, 0.0, 0.0]
            },
            normal,
        ))
    });
    let up = unit(cross(normal, right));
    (right, up)
}

fn mesh_flat_patch(
    loops: &[Vec<u32>],
    plane: &Plane,
    step_hint: f32,
    out_pos: &mut Vec<Vec3>,
) -> Option<Vec<[u32; 3]>> {
    let (right, up) = frame_aligned(plane.axis, loops, out_pos);
    let origin = scale(plane.axis, plane.offset);
    let project = |p: Vec3| -> [f64; 2] {
        let d = sub(p, origin);
        [f64::from(dot(d, right)), f64::from(dot(d, up))]
    };
    let (pts2, tris2, gids) = triangulate_2d_quality(loops, out_pos, project, step_hint, true)?;
    let num_bound = gids.len();
    let mut all_gids = gids;
    for &[x, y] in &pts2[num_bound..] {
        let gid = out_pos.len() as u32;
        out_pos.push(add(
            origin,
            add(scale(right, x as f32), scale(up, y as f32)),
        ));
        all_gids.push(gid);
    }
    Some(
        tris2
            .into_iter()
            .map(|[a, b, c]| [all_gids[a], all_gids[b], all_gids[c]])
            .collect(),
    )
}

fn mesh_curved_patch(
    loops: &[Vec<u32>],
    normal: Vec3,
    step_hint: f32,
    tree: &TriMesh,
    used_edges: &HashSet<[u32; 2]>,
    out_pos: &mut Vec<Vec3>,
) -> Option<Vec<[u32; 3]>> {
    let bound_pts: Vec<Vec3> = loops
        .iter()
        .flatten()
        .map(|&g| out_pos[g as usize])
        .collect();
    if loops.len() == 1 && loops[0].len() == 3 {
        let r = &loops[0];
        let tri = [r[0], r[1], r[2]];
        if tri_min_angle3(out_pos, tri) > 1e-4 {
            return Some(vec![tri]);
        }
        let mid = scale(
            add(
                out_pos[r[0] as usize],
                add(out_pos[r[1] as usize], out_pos[r[2] as usize]),
            ),
            1.0 / 3.0,
        );
        let proj = safe_interior_point(
            tree.project_local_point(Vector::from_array(mid), false)
                .point
                .to_array(),
            mid,
            &bound_pts,
        );
        let cid = out_pos.len() as u32;
        out_pos.push(proj);
        return Some(vec![
            [cid, r[0], r[1]],
            [cid, r[1], r[2]],
            [cid, r[2], r[0]],
        ]);
    }
    let origin = {
        let mut sum = [0.0; 3];
        let mut count = 0;
        for ring in loops {
            for &g in ring {
                sum = add(sum, out_pos[g as usize]);
                count += 1;
            }
        }
        scale(sum, 1.0 / count.max(1) as f32)
    };
    let normal = if vlen(normal) > 1e-6 {
        unit(normal)
    } else {
        // Fallback Newell normal from boundary loop.
        let r = &loops[0];
        let mut n = [0.0; 3];
        for i in 0..r.len() {
            let a = sub(out_pos[r[i] as usize], origin);
            let b = sub(out_pos[r[(i + 1) % r.len()] as usize], origin);
            n = add(n, cross(a, b));
        }
        unit(n)
    };
    let (right, up) = frame_aligned(normal, loops, out_pos);
    let project = |p: Vec3| -> [f64; 2] {
        let d = sub(p, origin);
        [f64::from(dot(d, right)), f64::from(dot(d, up))]
    };

    // Fast, clean center-vertex fan for small convex corners (e.g. 6-vertex 3-way
    // rounded box corners -> 6 equilateral triangles, center valence 6, 0 stars!).
    if loops.len() == 1 && (4..=8).contains(&loops[0].len()) {
        let r = &loops[0];
        let p2: Vec<[f64; 2]> = r.iter().map(|&g| project(out_pos[g as usize])).collect();
        let c2 = [
            p2.iter().map(|p| p[0]).sum::<f64>() / p2.len() as f64,
            p2.iter().map(|p| p[1]).sum::<f64>() / p2.len() as f64,
        ];
        if (0..p2.len()).all(|i| orient2d(c2, p2[i], p2[(i + 1) % p2.len()]) > 1e-10) {
            let center_proj = safe_interior_point(
                tree.project_local_point(Vector::from_array(origin), false)
                    .point
                    .to_array(),
                origin,
                &bound_pts,
            );
            let cid = out_pos.len() as u32;
            out_pos.push(center_proj);
            let tris: Vec<[u32; 3]> = (0..r.len())
                .map(|i| [cid, r[i], r[(i + 1) % r.len()]])
                .collect();
            if tris.iter().all(|&t| tri_min_angle3(out_pos, t) > 0.12) {
                return Some(tris);
            }
            out_pos.pop();
        }
    }

    if let Some((pts2, tris2, gids)) =
        triangulate_2d_quality(loops, out_pos, project, step_hint, false)
    {
        let num_bound = gids.len();
        let mut all_gids = gids;
        let mut interior_gids = Vec::new();
        for &[x, y] in &pts2[num_bound..] {
            let flat_p = add(origin, add(scale(right, x as f32), scale(up, y as f32)));
            let proj = safe_interior_point(
                tree.project_local_point(Vector::from_array(flat_p), false)
                    .point
                    .to_array(),
                flat_p,
                &bound_pts,
            );
            let gid = out_pos.len() as u32;
            out_pos.push(proj);
            all_gids.push(gid);
            interior_gids.push(gid);
        }
        let tris: Vec<[u32; 3]> = tris2
            .into_iter()
            .map(|[a, b, c]| [all_gids[a], all_gids[b], all_gids[c]])
            .collect();

        // 3 passes of 3D tangential smoothing on interior vertices, projected onto local surface.
        if !interior_gids.is_empty() {
            smooth_interior_3d(&interior_gids, &tris, tree, &bound_pts, out_pos, 3);
        }
        return Some(tris);
    }

    // Fallback for strongly curved or saddle-shaped single-loop corner patches
    // whose boundary folds under a single tangent-plane projection: solve the
    // minimum-weight 3D polygon triangulation directly on the 3D loop (Liepa DP),
    // then subdivide long interior edges onto the local surface.
    if loops.len() == 1 && loops[0].len() >= 3 {
        let mut tris = triangulate_3d_loop(&loops[0], normal, used_edges, out_pos);
        refine_3d_patch(&loops[0], &mut tris, step_hint, tree, &bound_pts, out_pos);
        return Some(tris);
    }
    None
}

fn safe_interior_point(proj: Vec3, fallback: Vec3, boundary: &[Vec3]) -> Vec3 {
    if boundary.iter().any(|&b| vdist(proj, b) < 2e-4) {
        let mid = lerp3(fallback, proj, 0.35);
        if boundary.iter().any(|&b| vdist(mid, b) < 2e-4) {
            fallback
        } else {
            mid
        }
    } else {
        proj
    }
}

fn smooth_interior_3d(
    interior_gids: &[u32],
    tris: &[[u32; 3]],
    tree: &TriMesh,
    bound_pts: &[Vec3],
    out_pos: &mut [Vec3],
    passes: usize,
) {
    let mut adj: HashMap<u32, Vec<u32>> = HashMap::new();
    for &[a, b, c] in tris {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            adj.entry(u).or_default().push(v);
            adj.entry(v).or_default().push(u);
        }
    }
    for _ in 0..passes {
        let snapshot: Vec<(u32, Vec3)> = interior_gids
            .iter()
            .map(|&g| (g, out_pos[g as usize]))
            .collect();
        for &(g, old_p) in &snapshot {
            let Some(nbs) = adj.get(&g) else {
                continue;
            };
            let avg = scale(
                nbs.iter()
                    .fold([0.0; 3], |s, &nb| add(s, out_pos[nb as usize])),
                1.0 / nbs.len() as f32,
            );
            let cand = lerp3(old_p, avg, 0.45);
            let proj = tree
                .project_local_point(Vector::from_array(cand), false)
                .point
                .to_array();
            out_pos[g as usize] = safe_interior_point(proj, old_p, bound_pts);
        }
    }
}

fn triangulate_3d_loop(
    ring: &[u32],
    hint_normal: Vec3,
    used_edges: &HashSet<[u32; 2]>,
    out_pos: &[Vec3],
) -> Vec<[u32; 3]> {
    let n = ring.len();
    if n == 3 {
        return vec![[ring[0], ring[1], ring[2]]];
    }
    let mut dp = vec![vec![0.0_f64; n]; n];
    let mut split = vec![vec![0usize; n]; n];
    for span in 2..n {
        for i in 0..n - span {
            let j = i + span;
            let mut best_cost = f64::INFINITY;
            let mut best_k = i + 1;
            let pi = out_pos[ring[i] as usize];
            let pj = out_pos[ring[j] as usize];
            let chord_taken =
                span < n - 1 && used_edges.contains(&[ring[i].min(ring[j]), ring[i].max(ring[j])]);
            let chord_pen = if chord_taken { 1e6 } else { 1.0 };
            for k in i + 1..j {
                let pk = out_pos[ring[k] as usize];
                let cr = cross(sub(pk, pi), sub(pj, pi));
                let area2 = f64::from(vlen(cr));
                let ang = f64::from(tri_min_angle3(out_pos, [ring[i], ring[k], ring[j]]));
                let shape_pen = if ang > 0.05 { 1.0 / ang.sin() } else { 50.0 };
                let flip_pen = if vlen(hint_normal) > 0.5 && dot(cr, hint_normal) < 0.0 {
                    4.0
                } else {
                    1.0
                };
                let tri_cost = (area2.max(1e-10)) * shape_pen * flip_pen * chord_pen;
                let total = dp[i][k] + dp[k][j] + tri_cost;
                if total < best_cost {
                    best_cost = total;
                    best_k = k;
                }
            }
            dp[i][j] = best_cost;
            split[i][j] = best_k;
        }
    }
    let mut tris = Vec::with_capacity(n - 2);
    let mut stack = vec![(0usize, n - 1)];
    while let Some((i, j)) = stack.pop() {
        if j <= i + 1 {
            continue;
        }
        let k = split[i][j];
        tris.push([ring[i], ring[k], ring[j]]);
        stack.push((i, k));
        stack.push((k, j));
    }
    tris
}

fn refine_3d_patch(
    ring: &[u32],
    tris: &mut Vec<[u32; 3]>,
    step_hint: f32,
    tree: &TriMesh,
    bound_pts: &[Vec3],
    out_pos: &mut Vec<Vec3>,
) {
    let mut boundary_edges: HashSet<[u32; 2]> = HashSet::with_capacity(ring.len());
    for i in 0..ring.len() {
        let a = ring[i];
        let b = ring[(i + 1) % ring.len()];
        boundary_edges.insert([a.min(b), a.max(b)]);
    }
    let mut interior = Vec::new();
    for _ in 0..8 {
        let mut best: Option<(f32, [u32; 2], (usize, usize), (usize, usize))> = None;
        let mut emap: HashMap<[u32; 2], Vec<(usize, usize)>> = HashMap::new();
        for (ti, t) in tris.iter().enumerate() {
            for k in 0..3 {
                let u = t[k];
                let v = t[(k + 1) % 3];
                emap.entry([u.min(v), u.max(v)]).or_default().push((ti, k));
            }
        }
        for (key, list) in emap {
            if boundary_edges.contains(&key) {
                continue;
            }
            let &[(t1, k1), (t2, k2)] = list.as_slice() else {
                continue;
            };
            let len = vdist(out_pos[key[0] as usize], out_pos[key[1] as usize]);
            let mid = lerp3(out_pos[key[0] as usize], out_pos[key[1] as usize], 0.5);
            let proj = tree
                .project_local_point(Vector::from_array(mid), false)
                .point
                .to_array();
            let err = vdist(mid, proj);
            if (len > step_hint * 1.15 || err > 0.0012)
                && best.is_none_or(|b| (len + 4.0 * err) > b.0)
            {
                best = Some((len + 4.0 * err, key, (t1, k1), (t2, k2)));
            }
        }
        let Some((_, key, (t1, k1), (t2, k2))) = best else {
            break;
        };
        let f1 = tris[t1];
        let f2 = tris[t2];
        let u = f1[k1];
        let v = f1[(k1 + 1) % 3];
        let c = f1[(k1 + 2) % 3];
        if f2[k2] != v || f2[(k2 + 1) % 3] != u {
            break;
        }
        let d = f2[(k2 + 2) % 3];
        let mid = lerp3(out_pos[key[0] as usize], out_pos[key[1] as usize], 0.5);
        let proj = safe_interior_point(
            tree.project_local_point(Vector::from_array(mid), false)
                .point
                .to_array(),
            mid,
            bound_pts,
        );
        let pid = out_pos.len() as u32;
        out_pos.push(proj);
        interior.push(pid);
        tris[t1] = [u, pid, c];
        tris[t2] = [v, pid, d];
        tris.push([pid, v, c]);
        tris.push([pid, u, d]);
    }
    if !interior.is_empty() {
        smooth_interior_3d(&interior, tris, tree, bound_pts, out_pos, 3);
    }
}

fn orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn dist2d(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn point_seg_dist2d(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let ab = [b[0] - a[0], b[1] - a[1]];
    let l2 = ab[0] * ab[0] + ab[1] * ab[1];
    if l2 <= 1e-18 {
        return dist2d(p, a);
    }
    let t = (((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / l2).clamp(0.0, 1.0);
    dist2d(p, [a[0] + t * ab[0], a[1] + t * ab[1]])
}

fn tri_min_angle2d(pts: &[[f64; 2]], [a, b, c]: [usize; 3]) -> f64 {
    let p = [pts[a], pts[b], pts[c]];
    let area2 = orient2d(p[0], p[1], p[2]);
    if area2 <= 1e-18 {
        return 0.0;
    }
    let mut best = std::f64::consts::PI;
    for i in 0..3 {
        let u = [p[(i + 1) % 3][0] - p[i][0], p[(i + 1) % 3][1] - p[i][1]];
        let v = [p[(i + 2) % 3][0] - p[i][0], p[(i + 2) % 3][1] - p[i][1]];
        let ang = area2.atan2(u[0] * v[0] + u[1] * v[1]);
        best = best.min(ang);
    }
    best
}

fn triangulate_2d_quality(
    loops: &[Vec<u32>],
    out_pos: &[Vec3],
    project: impl Fn(Vec3) -> [f64; 2],
    step_hint: f32,
    use_aligned_ticks: bool,
) -> Option<(Vec<[f64; 2]>, Vec<[usize; 3]>, Vec<u32>)> {
    if loops.is_empty() {
        return None;
    }
    let mut loop_data: Vec<(f64, Vec<u32>, Vec<[f64; 2]>)> = Vec::with_capacity(loops.len());
    for ring in loops {
        if ring.len() < 3 {
            return None;
        }
        let coords: Vec<[f64; 2]> = ring.iter().map(|&g| project(out_pos[g as usize])).collect();
        let area2: f64 = coords
            .iter()
            .zip(coords.iter().cycle().skip(1))
            .map(|(a, b)| a[0] * b[1] - a[1] * b[0])
            .sum();
        loop_data.push((area2, ring.clone(), coords));
    }
    loop_data.sort_unstable_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
    if loop_data[0].0 <= 1e-12 || loop_data[1..].iter().any(|l| l.0 >= -1e-12) {
        return None;
    }

    let mut flat_coords = Vec::new();
    let mut pts: Vec<[f64; 2]> = Vec::new();
    let mut gids: Vec<u32> = Vec::new();
    let mut holes = Vec::new();
    let mut ring_indices: Vec<Vec<usize>> = Vec::new();
    let mut constrained: HashSet<[usize; 2]> = HashSet::new();
    let mut boundary_segs: Vec<([f64; 2], [f64; 2])> = Vec::new();
    let mut boundary_elens: Vec<f64> = Vec::new();

    for (_, ring, coords) in loop_data {
        let base = pts.len();
        if base > 0 {
            holes.push(base);
        }
        let n = ring.len();
        let mut ridx = Vec::with_capacity(n);
        for i in 0..n {
            let idx = base + i;
            ridx.push(idx);
            gids.push(ring[i]);
            pts.push(coords[i]);
            flat_coords.extend(coords[i]);
        }
        for i in 0..n {
            let a = ridx[i];
            let b = ridx[(i + 1) % n];
            constrained.insert([a.min(b), a.max(b)]);
            boundary_segs.push((pts[a], pts[b]));
            boundary_elens.push(dist2d(pts[a], pts[b]));
        }
        ring_indices.push(ridx);
    }
    let num_boundary = pts.len();

    let recipe = earcutr::earcut(&flat_coords, &holes, 2).ok()?;
    let mut tris: Vec<[usize; 3]> = recipe
        .chunks_exact(3)
        .map(|t| {
            let [a, b, c] = [t[0], t[1], t[2]];
            if orient2d(pts[a], pts[b], pts[c]) < 0.0 {
                [a, c, b]
            } else {
                [a, b, c]
            }
        })
        .collect();

    // Restore any collinear boundary vertices that earcutr omitted.
    let used: HashSet<usize> = tris.iter().flatten().copied().collect();
    for ring in &ring_indices {
        let start = ring.iter().position(|v| used.contains(v))?;
        let mut chain = vec![ring[start]];
        for &v in ring.iter().cycle().skip(start + 1).take(ring.len()) {
            chain.push(v);
            if !used.contains(&v) {
                continue;
            }
            if chain.len() > 2 {
                let a = chain[0];
                let b = v;
                let (tidx, eidx) = tris.iter().enumerate().find_map(|(j, t)| {
                    (0..3)
                        .find(|&k| t[k] == a && t[(k + 1) % 3] == b)
                        .map(|k| (j, k))
                })?;
                let opp = tris.swap_remove(tidx)[(eidx + 2) % 3];
                tris.extend(chain.windows(2).map(|w| [w[0], w[1], opp]));
            }
            chain.clear();
            chain.push(v);
        }
    }

    // Verify all directed boundary edges exist.
    let mut dir_edges: HashSet<(usize, usize)> = HashSet::with_capacity(tris.len() * 3);
    for &[a, b, c] in &tris {
        dir_edges.extend([(a, b), (b, c), (c, a)]);
    }
    for ring in &ring_indices {
        for i in 0..ring.len() {
            if !dir_edges.contains(&(ring[i], ring[(i + 1) % ring.len()])) {
                return None;
            }
        }
    }

    // Generate interior Steiner grid points to eliminate long spans, slivers and stars.
    boundary_elens.sort_unstable_by(|a, b| a.total_cmp(b));
    let med_b = boundary_elens
        .get(boundary_elens.len() / 2)
        .copied()
        .unwrap_or(f64::from(step_hint));
    let h_grid = if use_aligned_ticks {
        (med_b * 1.35)
            .clamp(f64::from(step_hint) * 0.9, f64::from(step_hint) * 1.9)
            .max(0.006)
    } else {
        med_b
            .clamp(f64::from(step_hint) * 0.55, f64::from(step_hint) * 1.45)
            .max(0.004)
    };

    let (mut min_x, mut max_x, mut min_y, mut max_y) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    for &[x, y] in &pts {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }

    let xs = build_grid_ticks(&pts, 0, min_x, max_x, h_grid, use_aligned_ticks);
    let ys = build_grid_ticks(&pts, 1, min_y, max_y, h_grid, use_aligned_ticks);
    let min_b_dist = 0.45 * h_grid;
    let min_p_dist = 0.48 * h_grid;

    let mut candidates = Vec::new();
    for &x in &xs {
        for &y in &ys {
            let p = [x, y];
            if boundary_segs
                .iter()
                .any(|&(a, b)| point_seg_dist2d(p, a, b) < min_b_dist)
            {
                continue;
            }
            candidates.push(p);
        }
    }

    // First run Lawson flips on the initial triangulation before inserting points.
    lawson_flip_all(&pts, &mut tris, &constrained);

    for p in candidates {
        if pts.iter().any(|&q| dist2d(p, q) < min_p_dist) {
            continue;
        }
        if insert_interior_point(p, &mut pts, &mut tris, &constrained) {
            lawson_flip_all(&pts, &mut tris, &constrained);
        }
    }

    // Smooth interior vertices and maintain Delaunay angles.
    for _ in 0..6 {
        smooth_interior_2d(&mut pts, &tris, num_boundary);
        lawson_flip_all(&pts, &mut tris, &constrained);
    }

    // Targeted sliver/star refinement: insert circumcenters of any remaining <15° triangles
    // if safely inside the polygon and not crowding existing points.
    for _ in 0..16 {
        let worst = tris
            .iter()
            .enumerate()
            .map(|(i, &t)| (i, tri_min_angle2d(&pts, t)))
            .min_by(|a, b| a.1.total_cmp(&b.1));
        let Some((ti, ang)) = worst else {
            break;
        };
        if ang >= 0.28 {
            // >= 16 degrees
            break;
        }
        let [a, b, c] = tris[ti];
        let cc = circumcenter2d(pts[a], pts[b], pts[c]).unwrap_or([
            (pts[a][0] + pts[b][0] + pts[c][0]) / 3.0,
            (pts[a][1] + pts[b][1] + pts[c][1]) / 3.0,
        ]);
        if boundary_segs
            .iter()
            .any(|&(s, e)| point_seg_dist2d(cc, s, e) < 0.35 * h_grid)
            || pts.iter().any(|&q| dist2d(cc, q) < 0.35 * h_grid)
        {
            break;
        }
        if !insert_interior_point(cc, &mut pts, &mut tris, &constrained) {
            break;
        }
        lawson_flip_all(&pts, &mut tris, &constrained);
        smooth_interior_2d(&mut pts, &tris, num_boundary);
        lawson_flip_all(&pts, &mut tris, &constrained);
    }

    Some((pts, tris, gids))
}

fn build_grid_ticks(
    pts: &[[f64; 2]],
    axis: usize,
    lo: f64,
    hi: f64,
    h: f64,
    use_aligned_ticks: bool,
) -> Vec<f64> {
    if hi - lo < 1.2 * h {
        return Vec::new();
    }
    if !use_aligned_ticks {
        let count = ((hi - lo) / h).round().max(2.0) as usize;
        return (1..count)
            .map(|i| lo + (hi - lo) * (i as f64 / count as f64))
            .collect();
    }
    // Cluster boundary coordinates along this axis so rectangular flat faces
    // align their interior grid points directly with the equal-step borders.
    let mut vals: Vec<f64> = pts.iter().map(|p| p[axis]).collect();
    vals.sort_unstable_by(|a, b| a.total_cmp(b));
    let mut clusters: Vec<f64> = Vec::new();
    let mut i = 0;
    while i < vals.len() {
        let mut j = i + 1;
        while j < vals.len() && vals[j] - vals[i] <= 0.35 * h {
            j += 1;
        }
        let avg = vals[i..j].iter().sum::<f64>() / (j - i) as f64;
        clusters.push(avg);
        i = j;
    }
    let mut ticks = Vec::new();
    for w in clusters.windows(2) {
        let span = w[1] - w[0];
        if span > 1.45 * h {
            let sub_n = (span / h).round().max(2.0) as usize;
            for k in 1..sub_n {
                ticks.push(w[0] + span * (k as f64 / sub_n as f64));
            }
        }
        if w[1] > lo + 0.45 * h && w[1] < hi - 0.45 * h {
            ticks.push(w[1]);
        }
    }
    ticks.sort_unstable_by(|a, b| a.total_cmp(b));
    ticks
}

fn insert_interior_point(
    p: [f64; 2],
    pts: &mut Vec<[f64; 2]>,
    tris: &mut Vec<[usize; 3]>,
    constrained: &HashSet<[usize; 2]>,
) -> bool {
    let eps = 1e-11;
    for ti in 0..tris.len() {
        let [a, b, c] = tris[ti];
        let o0 = orient2d(pts[a], pts[b], p);
        let o1 = orient2d(pts[b], pts[c], p);
        let o2 = orient2d(pts[c], pts[a], p);
        if o0 > eps && o1 > eps && o2 > eps {
            let pid = pts.len();
            pts.push(p);
            tris[ti] = [a, b, pid];
            tris.push([b, c, pid]);
            tris.push([c, a, pid]);
            return true;
        }
        // Check if point sits directly on an unconstrained interior edge.
        if o0 >= -eps && o1 >= -eps && o2 >= -eps {
            let edge_pair = if o0.abs() <= eps {
                Some((a, b, c))
            } else if o1.abs() <= eps {
                Some((b, c, a))
            } else if o2.abs() <= eps {
                Some((c, a, b))
            } else {
                None
            };
            if let Some((u, v, opp1)) = edge_pair {
                if constrained.contains(&[u.min(v), u.max(v)]) {
                    return false;
                }
                if let Some((tj, opp2)) = tris.iter().enumerate().find_map(|(j, t)| {
                    (j != ti)
                        .then(|| {
                            (0..3)
                                .find(|&k| t[k] == v && t[(k + 1) % 3] == u)
                                .map(|k| (j, t[(k + 2) % 3]))
                        })
                        .flatten()
                }) {
                    let pid = pts.len();
                    pts.push(p);
                    tris[ti] = [u, pid, opp1];
                    tris[tj] = [v, pid, opp2];
                    tris.push([pid, v, opp1]);
                    tris.push([pid, u, opp2]);
                    return true;
                }
            }
        }
    }
    false
}

fn lawson_flip_all(pts: &[[f64; 2]], tris: &mut [[usize; 3]], constrained: &HashSet<[usize; 2]>) {
    let eps = 1e-12;
    for _ in 0..24 {
        let mut edge_map: HashMap<[usize; 2], Vec<(usize, usize)>> =
            HashMap::with_capacity(tris.len() * 2);
        for (ti, t) in tris.iter().enumerate() {
            for k in 0..3 {
                let u = t[k];
                let v = t[(k + 1) % 3];
                edge_map
                    .entry([u.min(v), u.max(v)])
                    .or_default()
                    .push((ti, k));
            }
        }
        let mut flipped_tri = vec![false; tris.len()];
        let mut flips = 0;
        let mut keys: Vec<[usize; 2]> = edge_map.keys().copied().collect();
        keys.sort_unstable();
        for key in keys {
            if constrained.contains(&key) {
                continue;
            }
            let Some(list) = edge_map.get(&key) else {
                continue;
            };
            let &[(t1, k1), (t2, k2)] = list.as_slice() else {
                continue;
            };
            if flipped_tri[t1] || flipped_tri[t2] {
                continue;
            }
            let f1 = tris[t1];
            let f2 = tris[t2];
            let u = f1[k1];
            let v = f1[(k1 + 1) % 3];
            let c = f1[(k1 + 2) % 3];
            if f2[k2] != v || f2[(k2 + 1) % 3] != u {
                continue;
            }
            let d = f2[(k2 + 2) % 3];
            if c == d || edge_map.contains_key(&[c.min(d), c.max(d)]) {
                continue;
            }
            // Strict quad convexity check.
            if orient2d(pts[c], pts[d], pts[v]) <= eps || orient2d(pts[d], pts[c], pts[u]) <= eps {
                continue;
            }
            let before = tri_min_angle2d(pts, f1).min(tri_min_angle2d(pts, f2));
            let n1 = [c, d, v];
            let n2 = [d, c, u];
            let after = tri_min_angle2d(pts, n1).min(tri_min_angle2d(pts, n2));
            if after > before + 1e-4 {
                tris[t1] = n1;
                tris[t2] = n2;
                flipped_tri[t1] = true;
                flipped_tri[t2] = true;
                flips += 1;
            }
        }
        if flips == 0 {
            break;
        }
    }
}

fn smooth_interior_2d(pts: &mut [[f64; 2]], tris: &[[usize; 3]], num_boundary: usize) {
    if pts.len() <= num_boundary {
        return;
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); pts.len()];
    let mut inc: Vec<Vec<usize>> = vec![Vec::new(); pts.len()];
    for (ti, &[a, b, c]) in tris.iter().enumerate() {
        for &(u, v) in &[(a, b), (b, c), (c, a)] {
            adj[u].push(v);
            adj[v].push(u);
        }
        inc[a].push(ti);
        inc[b].push(ti);
        inc[c].push(ti);
    }
    for v in num_boundary..pts.len() {
        adj[v].sort_unstable();
        adj[v].dedup();
        if adj[v].is_empty() {
            continue;
        }
        let n = adj[v].len() as f64;
        let avg = [
            adj[v].iter().map(|&u| pts[u][0]).sum::<f64>() / n,
            adj[v].iter().map(|&u| pts[u][1]).sum::<f64>() / n,
        ];
        let old = pts[v];
        let cand = [0.5 * old[0] + 0.5 * avg[0], 0.5 * old[1] + 0.5 * avg[1]];
        pts[v] = cand;
        let ok = inc[v]
            .iter()
            .all(|&ti| orient2d(pts[tris[ti][0]], pts[tris[ti][1]], pts[tris[ti][2]]) > 1e-11);
        if !ok {
            pts[v] = old;
        }
    }
}

fn circumcenter2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> Option<[f64; 2]> {
    let d = 2.0 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]));
    if d.abs() < 1e-14 {
        return None;
    }
    let a2 = a[0] * a[0] + a[1] * a[1];
    let b2 = b[0] * b[0] + b[1] * b[1];
    let c2 = c[0] * c[0] + c[1] * c[1];
    Some([
        (a2 * (b[1] - c[1]) + b2 * (c[1] - a[1]) + c2 * (a[1] - b[1])) / d,
        (a2 * (c[0] - b[0]) + b2 * (a[0] - c[0]) + c2 * (b[0] - a[0])) / d,
    ])
}

fn optimize_valence_and_angles(
    positions: &[Vec3],
    tris: &mut [[u32; 3]],
    locked_edges: &HashSet<[u32; 2]>,
    tree: &TriMesh,
    tolerance: f32,
) {
    // Pass 0: eliminate any zero-area collinear triangle [u, v, c] by flipping
    // its longest edge (u, v) into its neighbour [v, u, d], splitting [v, u, d]
    // cleanly through c without moving any vertex or changing topology.
    for _ in 0..4 {
        let mut emap: HashMap<[u32; 2], Vec<(usize, usize)>> =
            HashMap::with_capacity(tris.len() * 2);
        for (ti, t) in tris.iter().enumerate() {
            for k in 0..3 {
                let u = t[k];
                let v = t[(k + 1) % 3];
                emap.entry([u.min(v), u.max(v)]).or_default().push((ti, k));
            }
        }
        let mut used = vec![false; tris.len()];
        let mut inserted: HashSet<[u32; 2]> = HashSet::new();
        let mut fixed = 0;
        for ti in 0..tris.len() {
            if used[ti] {
                continue;
            }
            let f1 = tris[ti];
            let p = f1.map(|i| positions[i as usize]);
            if vlen(cross(sub(p[1], p[0]), sub(p[2], p[0]))) > 1e-10 {
                continue;
            }
            // Pick the longest edge of the collinear triangle.
            let k1 = (0..3)
                .max_by(|&i, &j| {
                    vdist(p[i], p[(i + 1) % 3]).total_cmp(&vdist(p[j], p[(j + 1) % 3]))
                })
                .unwrap_or(0);
            let u = f1[k1];
            let v = f1[(k1 + 1) % 3];
            let c = f1[(k1 + 2) % 3];
            let key = [u.min(v), u.max(v)];
            let Some(list) = emap.get(&key) else {
                continue;
            };
            let Some(&(t2, k2)) = list.iter().find(|&&(j, _)| j != ti) else {
                continue;
            };
            if used[t2] {
                continue;
            }
            let f2 = tris[t2];
            if f2[k2] != v || f2[(k2 + 1) % 3] != u {
                continue;
            }
            let d = f2[(k2 + 2) % 3];
            let diag = [c.min(d), c.max(d)];
            if c == d || emap.contains_key(&diag) || inserted.contains(&diag) {
                continue;
            }
            let nf1 = [c, d, v];
            let nf2 = [d, c, u];
            let a1 = vlen(cross(
                sub(positions[d as usize], positions[c as usize]),
                sub(positions[v as usize], positions[c as usize]),
            ));
            let a2 = vlen(cross(
                sub(positions[c as usize], positions[d as usize]),
                sub(positions[u as usize], positions[d as usize]),
            ));
            if a1 > 1e-10 && a2 > 1e-10 {
                tris[ti] = nf1;
                tris[t2] = nf2;
                used[ti] = true;
                used[t2] = true;
                inserted.insert(diag);
                fixed += 1;
            }
        }
        if fixed == 0 {
            break;
        }
    }

    let max_dev = (0.3 * tolerance).max(0.0005);
    for _ in 0..8 {
        let mut deg = vec![0i32; positions.len()];
        let mut emap: HashMap<[u32; 2], Vec<(usize, usize)>> =
            HashMap::with_capacity(tris.len() * 2);
        for (ti, t) in tris.iter().enumerate() {
            for k in 0..3 {
                let u = t[k];
                let v = t[(k + 1) % 3];
                let key = [u.min(v), u.max(v)];
                let entry = emap.entry(key).or_default();
                if entry.is_empty() {
                    deg[u as usize] += 1;
                    deg[v as usize] += 1;
                }
                entry.push((ti, k));
            }
        }
        let mut keys: Vec<[u32; 2]> = emap.keys().copied().collect();
        keys.sort_unstable();
        let mut used = vec![false; tris.len()];
        let mut inserted: HashSet<[u32; 2]> = HashSet::new();
        let mut flips = 0;

        for key in keys {
            let Some(list) = emap.get(&key) else {
                continue;
            };
            let &[(t1, k1), (t2, k2)] = list.as_slice() else {
                continue;
            };
            if used[t1] || used[t2] {
                continue;
            }
            let f1 = tris[t1];
            let f2 = tris[t2];
            let u = f1[k1];
            let v = f1[(k1 + 1) % 3];
            let c = f1[(k1 + 2) % 3];
            if f2[k2] != v || f2[(k2 + 1) % 3] != u {
                continue;
            }
            let d = f2[(k2 + 2) % 3];
            let new_diag = [c.min(d), c.max(d)];
            if c == d || emap.contains_key(&new_diag) || inserted.contains(&new_diag) {
                continue;
            }

            let [pu, pv, pc, pd] = [u, v, c, d].map(|i| positions[i as usize]);
            let n1_raw = cross(sub(pv, pu), sub(pc, pu));
            let n2_raw = cross(sub(pu, pv), sub(pd, pv));
            let a1 = vlen(n1_raw);
            let a2 = vlen(n2_raw);
            if a1 < 1e-16 || a2 < 1e-16 {
                continue;
            }
            let n1 = scale(n1_raw, 1.0 / a1);
            let n2 = scale(n2_raw, 1.0 / a2);
            let flat_cos = dot(n1, n2);

            let is_locked = locked_edges.contains(&key);
            // Allow flipping locked edges ONLY if nearly coplanar (flat >= 0.992)
            // AND directly fixing a star (deg > 8) or severe sliver (< 8 deg).
            let du = deg[u as usize];
            let dv = deg[v as usize];
            let dc = deg[c as usize];
            let dd = deg[d as usize];
            let has_star = du > 8 || dv > 8;
            let ang_before = tri_min_angle3(positions, f1).min(tri_min_angle3(positions, f2));
            let is_sliver = ang_before < 12.0_f32.to_radians();

            if is_locked && !(flat_cos > 0.992 && (has_star || ang_before < 8.0_f32.to_radians())) {
                continue;
            }
            if flat_cos < 0.965 {
                continue;
            }

            let nf1 = [c, d, v];
            let nf2 = [d, c, u];
            let nn1_raw = cross(sub(pd, pc), sub(pv, pc));
            let nn2_raw = cross(sub(pc, pd), sub(pu, pd));
            let na1 = vlen(nn1_raw);
            let na2 = vlen(nn2_raw);
            if na1 < 1e-16 || na2 < 1e-16 {
                continue;
            }
            let nn1 = scale(nn1_raw, 1.0 / na1);
            let nn2 = scale(nn2_raw, 1.0 / na2);
            if dot(nn1, n1) < 0.95 || dot(nn2, n2) < 0.95 {
                continue;
            }
            let ang_after = tri_min_angle3(positions, nf1).min(tri_min_angle3(positions, nf2));

            let before_val_cost =
                (du - 6).pow(2) + (dv - 6).pow(2) + (dc - 6).pow(2) + (dd - 6).pow(2);
            let after_val_cost =
                (du - 7).pow(2) + (dv - 7).pow(2) + (dc - 5).pow(2) + (dd - 5).pow(2);
            let improves_star = has_star
                && (dc + 1) <= 8
                && (dd + 1) <= 8
                && after_val_cost < before_val_cost
                && ang_after >= ang_before.min(14.0_f32.to_radians());
            let improves_sliver =
                is_sliver && ang_after > ang_before + 0.03 && (dc + 1) <= 8 && (dd + 1) <= 8;

            if !improves_star && !improves_sliver {
                continue;
            }

            // Ensure the new diagonal stays within surface error budget.
            let mid = lerp3(pc, pd, 0.5);
            let d_mid = tree.distance_to_local_point(Vector::from_array(mid), false);
            if d_mid > max_dev {
                continue;
            }

            tris[t1] = nf1;
            tris[t2] = nf2;
            used[t1] = true;
            used[t2] = true;
            inserted.insert(new_diag);
            deg[u as usize] -= 1;
            deg[v as usize] -= 1;
            deg[c as usize] += 1;
            deg[d as usize] += 1;
            flips += 1;
        }
        if flips == 0 {
            break;
        }
    }
}

fn build_shaded_mesh(template: &Mesh, positions: &[Vec3], triangles: &[[u32; 3]]) -> Mesh {
    let fnorm: Vec<Vec3> = triangles
        .iter()
        .map(|&[a, b, c]| {
            let [pa, pb, pc] = [a, b, c].map(|i| positions[i as usize]);
            cross(sub(pb, pa), sub(pc, pa))
        })
        .collect();
    let funit: Vec<Vec3> = fnorm.iter().map(|&n| unit(n)).collect();

    let mut incident: Vec<Vec<usize>> = vec![Vec::new(); positions.len()];
    for (fi, &t) in triangles.iter().enumerate() {
        for v in t {
            incident[v as usize].push(fi);
        }
    }

    // Split vertex normals across creases > 42 degrees so flat faces stay crisp
    // while bevel strips and rounded corners shade smoothly.
    let crease_cos = 42.0_f32.to_radians().cos();
    let mut corners = Vec::with_capacity(positions.len());
    let mut corner_of: HashMap<(u32, usize), u32> = HashMap::with_capacity(triangles.len() * 3);
    for (v, faces) in incident.iter().enumerate() {
        let mut group = vec![usize::MAX; faces.len()];
        for seed in 0..faces.len() {
            if group[seed] != usize::MAX {
                continue;
            }
            let mut q = vec![seed];
            group[seed] = seed;
            let mut nsum = [0.0; 3];
            let mut members = Vec::new();
            while let Some(i) = q.pop() {
                let fi = faces[i];
                members.push(fi);
                nsum = add(nsum, fnorm[fi]);
                for (j, &fj) in faces.iter().enumerate() {
                    if group[j] == usize::MAX && dot(funit[fi], funit[fj]) >= crease_cos {
                        group[j] = seed;
                        q.push(j);
                    }
                }
            }
            let cid = corners.len() as u32;
            corners.push(Corner {
                place: positions[v],
                normal: unit(nsum),
                ..Corner::default()
            });
            for fi in members {
                corner_of.insert((v as u32, fi), cid);
            }
        }
    }

    let shaded_tris: Vec<[u32; 3]> = triangles
        .iter()
        .enumerate()
        .map(|(fi, &t)| t.map(|v| corner_of[&(v, fi)]))
        .collect();
    let mut mesh = template.clone();
    mesh.corners = corners;
    mesh.triangles = shaded_tris;
    mesh.parts[0].first = 0;
    mesh.parts[0].count = mesh.triangles.len() as u32;
    mesh
}
