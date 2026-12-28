//! Detect inter-part surface conflicts on multi-part meshes:
//! 1. Same-facing coplanar faces of two different parts overlapping in area (z-fighting).
//! 2. A bevelled part sticking out through another part by less than its bevel width
//!    (bevel-bleed / broken corner).

use crate::check::all_parts_closed;
use rendom_core::math::{Vec3, add, cross, dot, scale, sub};
use rendom_mesh::Mesh;
use serde::Serialize;
use std::collections::{BTreeMap, HashSet};

const PLANE_TOL_M: f32 = 0.00055; // ~0.5 mm plane separation tolerance
const NORMAL_DOT_MIN: f32 = 0.998; // ~3.6 degrees same-facing parallel planes
const MIN_CLUSTER_AREA_M2: f32 = 1.0e-6; // 0.01 cm2 (1 mm2)

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FightKind {
    Coplanar,
    ShallowPoke,
}

#[derive(Clone, Debug, Serialize)]
pub struct FaceFight {
    pub kind: FightKind,
    pub part_a: String,
    pub part_b: String,
    pub at_m: Vec3,
    pub area_cm2: f32,
    pub normal: Vec3,
    pub gap_mm: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub overhang_mm: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bevel_mm: Option<f32>,
    pub cure: String,
}

#[derive(Clone)]
struct TriInfo {
    face: usize,
    verts: [Vec3; 3],
    normal: Vec3,
    lo: Vec3,
    hi: Vec3,
}

struct PartInfo {
    name: String,
    lo: Vec3,
    hi: Vec3,
    tris: Vec<TriInfo>,
    /// Estimated bevel width (metres) along each of the 6 cardinal directions:
    /// `[+X, -X, +Y, -Y, +Z, -Z]`.
    bevel_m: [Option<f32>; 6],
}

const CARDINAL_DIRS: [(usize, f32, &str, &str); 6] = [
    (0, 1.0, "+X", "-X"),
    (0, -1.0, "-X", "+X"),
    (1, 1.0, "+Y", "-Y"),
    (1, -1.0, "-Y", "+Y"),
    (2, 1.0, "+Z", "-Z"),
    (2, -1.0, "-Z", "+Z"),
];

fn axis_name(k: usize) -> &'static str {
    match k {
        0 => "X",
        1 => "Y",
        _ => "Z",
    }
}

fn aabb_overlap(a_lo: Vec3, a_hi: Vec3, b_lo: Vec3, b_hi: Vec3, pad: f32) -> bool {
    (0..3).all(|k| a_lo[k] - pad <= b_hi[k] && b_lo[k] - pad <= a_hi[k])
}

fn build_parts_info(mesh: &Mesh) -> Vec<PartInfo> {
    let mut parts = Vec::with_capacity(mesh.parts.len());
    for (idx, part) in mesh.parts.iter().enumerate() {
        let start = part.first as usize;
        let end = (start + part.count as usize).min(mesh.triangles.len());
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        let mut tris = Vec::with_capacity(end.saturating_sub(start));
        for fi in start..end {
            let verts = mesh.triangles[fi].map(|i| mesh.corners[i as usize].place);
            let flat = cross(sub(verts[1], verts[0]), sub(verts[2], verts[0]));
            let twice_area = dot(flat, flat).sqrt();
            if twice_area <= 1.0e-10 {
                continue;
            }
            let normal = scale(flat, 1.0 / twice_area);
            let mut tlo = [f32::INFINITY; 3];
            let mut thi = [f32::NEG_INFINITY; 3];
            for p in verts {
                for k in 0..3 {
                    tlo[k] = tlo[k].min(p[k]);
                    thi[k] = thi[k].max(p[k]);
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
            tris.push(TriInfo {
                face: fi,
                verts,
                normal,
                lo: tlo,
                hi: thi,
            });
        }
        let bevel_m = if lo[0].is_finite() {
            estimate_cardinal_bevels(&tris, lo, hi)
        } else {
            [None; 6]
        };
        let name = if part.node.trim().is_empty() {
            format!("part_{idx}")
        } else {
            part.node.clone()
        };
        parts.push(PartInfo {
            name,
            lo,
            hi,
            tris,
            bevel_m,
        });
    }
    parts
}

/// Measure each part's bevel inset along `±X, ±Y, ±Z` directly from its orthogonal flat caps.
fn estimate_cardinal_bevels(tris: &[TriInfo], lo: Vec3, hi: Vec3) -> [Option<f32>; 6] {
    let mut out = [None; 6];
    // Collect vertices belonging to each extremal flat cardinal face.
    let mut cap_verts: [Vec<Vec3>; 6] = std::array::from_fn(|_| Vec::new());
    for tri in tris {
        let centroid = scale(add(tri.verts[0], add(tri.verts[1], tri.verts[2])), 1.0 / 3.0);
        for (di, &(k, s, _, _)) in CARDINAL_DIRS.iter().enumerate() {
            if tri.normal[k] * s < 0.995 {
                continue;
            }
            let ext = if s > 0.0 { hi[k] } else { lo[k] };
            if (centroid[k] - ext).abs() <= 0.0006 {
                cap_verts[di].extend_from_slice(&tri.verts);
            }
        }
    }
    for (di, &(k, s, _, _)) in CARDINAL_DIRS.iter().enumerate() {
        let ext = if s > 0.0 { hi[k] } else { lo[k] };
        let span = hi[k] - lo[k];
        if span <= 0.004 {
            continue;
        }
        let mut max_orth_reach = f32::NEG_INFINITY;
        for (odi, &(ok, _, _, _)) in CARDINAL_DIRS.iter().enumerate() {
            if ok == k || cap_verts[odi].is_empty() {
                continue;
            }
            for &v in &cap_verts[odi] {
                max_orth_reach = max_orth_reach.max(v[k] * s);
            }
        }
        if max_orth_reach.is_finite() {
            let inset = (ext * s) - max_orth_reach;
            if inset >= 0.002 && inset <= 0.40 * span {
                out[di] = Some(inset);
            }
        }
    }
    out
}

fn plane_basis(normal: Vec3) -> (Vec3, Vec3) {
    let helper = if normal[0].abs() < 0.8 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let u_raw = cross(helper, normal);
    let u_len = dot(u_raw, u_raw).sqrt().max(1.0e-12);
    let u = scale(u_raw, 1.0 / u_len);
    let v = cross(normal, u);
    (u, v)
}

fn cross2(a: [f32; 2], b: [f32; 2]) -> f32 {
    a[0] * b[1] - a[1] * b[0]
}

fn sub2(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

/// Sutherland-Hodgman clip of 2D triangle `subject` against CCW 2D triangle `clip`.
fn clip_tri_2d(subject: [[f32; 2]; 3], mut clip: [[f32; 2]; 3]) -> Vec<[f32; 2]> {
    if cross2(sub2(clip[1], clip[0]), sub2(clip[2], clip[0])) < 0.0 {
        clip.swap(1, 2);
    }
    let mut poly: Vec<[f32; 2]> = subject.into();
    for i in 0..3 {
        let a = clip[i];
        let b = clip[(i + 1) % 3];
        let edge = sub2(b, a);
        let input = std::mem::take(&mut poly);
        if input.is_empty() {
            break;
        }
        let mut prev = *input.last().unwrap();
        let mut prev_in = cross2(edge, sub2(prev, a)) >= -1.0e-9;
        for curr in input {
            let curr_in = cross2(edge, sub2(curr, a)) >= -1.0e-9;
            if curr_in != prev_in {
                let d_prev = cross2(edge, sub2(prev, a));
                let d_curr = cross2(edge, sub2(curr, a));
                let denom = d_prev - d_curr;
                if denom.abs() > 1.0e-12 {
                    let t = (d_prev / denom).clamp(0.0, 1.0);
                    poly.push([prev[0] + t * (curr[0] - prev[0]), prev[1] + t * (curr[1] - prev[1])]);
                }
            }
            if curr_in {
                poly.push(curr);
            }
            prev = curr;
            prev_in = curr_in;
        }
    }
    poly
}

fn poly_area_and_centroid(poly: &[[f32; 2]]) -> (f32, [f32; 2]) {
    if poly.len() < 3 {
        return (0.0, [0.0, 0.0]);
    }
    let mut twice_area = 0.0_f32;
    let mut cx = 0.0_f32;
    let mut cy = 0.0_f32;
    for i in 0..poly.len() {
        let p = poly[i];
        let q = poly[(i + 1) % poly.len()];
        let c = cross2(p, q);
        twice_area += c;
        cx += (p[0] + q[0]) * c;
        cy += (p[1] + q[1]) * c;
    }
    let area = 0.5 * twice_area.abs();
    if area <= 1.0e-12 {
        return (0.0, [0.0, 0.0]);
    }
    let inv = 1.0 / (3.0 * twice_area);
    (area, [cx * inv, cy * inv])
}

/// Exact coplanar overlap between same-facing triangles `ta` and `tb`.
/// Returns `Some((area_m2, midpoint_3d, gap_m))` if they lie in the same plane within `PLANE_TOL_M`
/// and overlap in positive area.
fn coplanar_overlap(ta: &TriInfo, tb: &TriInfo) -> Option<(f32, Vec3, f32)> {
    let ndot = dot(ta.normal, tb.normal);
    if ndot < NORMAL_DOT_MIN {
        return None;
    }
    // Quick plane check at tb's vertices before projecting.
    let origin = ta.verts[0];
    let mut min_d = f32::INFINITY;
    let mut max_d = f32::NEG_INFINITY;
    for p in tb.verts {
        let d = dot(sub(p, origin), ta.normal);
        min_d = min_d.min(d);
        max_d = max_d.max(d);
    }
    if min_d > PLANE_TOL_M || max_d < -PLANE_TOL_M {
        return None;
    }

    let (u, v) = plane_basis(ta.normal);
    let project = |p: Vec3| -> [f32; 2] {
        let rel = sub(p, origin);
        [dot(rel, u), dot(rel, v)]
    };
    let a2 = ta.verts.map(project);
    let b2 = tb.verts.map(project);
    let poly = clip_tri_2d(b2, a2);
    let (area, centroid2) = poly_area_and_centroid(&poly);
    if area < 1.0e-8 {
        return None;
    }

    // Check exact perpendicular plane distance at every vertex of the overlap polygon.
    let q0 = tb.verts[0];
    let mut max_gap = 0.0_f32;
    for &p2 in &poly {
        let on_a = add(origin, add(scale(u, p2[0]), scale(v, p2[1])));
        let gap = (dot(sub(q0, on_a), tb.normal) / ndot).abs();
        max_gap = max_gap.max(gap);
        if max_gap > PLANE_TOL_M {
            return None;
        }
    }
    let on_a_c = add(origin, add(scale(u, centroid2[0]), scale(v, centroid2[1])));
    let t_c = dot(sub(q0, on_a_c), tb.normal) / ndot;
    let mid = add(on_a_c, scale(ta.normal, 0.5 * t_c));
    Some((area, mid, t_c.abs()))
}

fn dominant_cardinal(n: Vec3) -> (usize, f32, &'static str, &'static str) {
    let mut best = 0;
    let mut best_abs = n[0].abs();
    for k in 1..3 {
        if n[k].abs() > best_abs {
            best = k;
            best_abs = n[k].abs();
        }
    }
    let di = best * 2 + usize::from(n[best] < 0.0);
    CARDINAL_DIRS[di]
}

fn coplanar_cure(a: &PartInfo, b: &PartInfo, normal: Vec3, at_m: Vec3) -> String {
    let (k, _, _, neg_dir) = dominant_cardinal(normal);
    let di = k * 2 + usize::from(normal[k] < 0.0);
    let bevel_mm = a.bevel_m[di]
        .into_iter()
        .chain(b.bevel_m[di])
        .fold(0.0_f32, f32::max)
        * 1000.0;
    let step_mm = if bevel_mm >= 2.0 {
        (bevel_mm + 2.0).ceil()
    } else {
        4.0
    };
    // Also measure the smallest transverse AABB overlap so we can offer a clean shorten cure.
    let mut best_trans: Option<(usize, f32)> = None;
    for m in 0..3 {
        if m == k {
            continue;
        }
        let ov = (a.hi[m].min(b.hi[m]) - a.lo[m].max(b.lo[m])) * 1000.0;
        if ov >= 1.0 && best_trans.is_none_or(|(_, prev)| ov < prev) {
            best_trans = Some((m, ov));
        }
    }
    if let Some((m, ov_mm)) = best_trans {
        format!(
            "move {} {} by {:.0} mm, or shorten {} along {} by {:.0} mm so faces stop sharing {}={:.3}",
            b.name,
            neg_dir,
            step_mm,
            b.name,
            axis_name(m),
            ov_mm.ceil(),
            axis_name(k),
            at_m[k]
        )
    } else {
        format!(
            "move {} {} by {:.0} mm so faces stop sharing {}={:.3}",
            b.name,
            neg_dir,
            step_mm,
            axis_name(k),
            at_m[k]
        )
    }
}

/// Detect all coplanar fighting faces and shallow bevel protrusions across parts in `mesh`.
pub fn face_fights(mesh: &Mesh) -> Vec<FaceFight> {
    if mesh.parts.len() <= 1 {
        return Vec::new();
    }
    let parts = build_parts_info(mesh);
    let mut fights = Vec::new();
    let mut coplanar_dirs = HashSet::<(usize, usize, usize)>::new();

    // 1. Coplanar overlapping faces between distinct parts whose boxes touch.
    for pi in 0..parts.len() {
        let pa = &parts[pi];
        if pa.tris.is_empty() {
            continue;
        }
        for pj in (pi + 1)..parts.len() {
            let pb = &parts[pj];
            if pb.tris.is_empty() || !aabb_overlap(pa.lo, pa.hi, pb.lo, pb.hi, PLANE_TOL_M) {
                continue;
            }
            struct Cluster {
                area: f32,
                pos_sum: Vec3,
                gap_sum: f32,
                normal_sum: Vec3,
            }
            let mut clusters = BTreeMap::<[i32; 3], Cluster>::new();
            for ta in &pa.tris {
                if !aabb_overlap(ta.lo, ta.hi, pb.lo, pb.hi, PLANE_TOL_M) {
                    continue;
                }
                for tb in &pb.tris {
                    if !aabb_overlap(ta.lo, ta.hi, tb.lo, tb.hi, PLANE_TOL_M) {
                        continue;
                    }
                    if let Some((area, mid, gap_m)) = coplanar_overlap(ta, tb) {
                        let key = ta.normal.map(|v| (v * 20.0).round() as i32);
                        let entry = clusters.entry(key).or_insert(Cluster {
                            area: 0.0,
                            pos_sum: [0.0; 3],
                            gap_sum: 0.0,
                            normal_sum: [0.0; 3],
                        });
                        entry.area += area;
                        entry.pos_sum = add(entry.pos_sum, scale(mid, area));
                        entry.gap_sum += gap_m * 1000.0 * area;
                        entry.normal_sum = add(entry.normal_sum, scale(ta.normal, area));
                    }
                }
            }
            for c in clusters.into_values() {
                if c.area < MIN_CLUSTER_AREA_M2 {
                    continue;
                }
                let at_m = scale(c.pos_sum, 1.0 / c.area);
                let nlen = dot(c.normal_sum, c.normal_sum).sqrt().max(1.0e-12);
                let normal = scale(c.normal_sum, 1.0 / nlen);
                let (k, s, _, _) = dominant_cardinal(normal);
                let di = k * 2 + usize::from(s < 0.0);
                coplanar_dirs.insert((pi, pj, di));
                coplanar_dirs.insert((pj, pi, di));
                let cure = coplanar_cure(pa, pb, normal, at_m);
                fights.push(FaceFight {
                    kind: FightKind::Coplanar,
                    part_a: pa.name.clone(),
                    part_b: pb.name.clone(),
                    at_m,
                    area_cm2: c.area * 10_000.0,
                    normal,
                    gap_mm: c.gap_sum / c.area,
                    overhang_mm: None,
                    bevel_mm: None,
                    cure,
                });
            }
        }
    }

    // 2. Shallow bevel protrusion: a bevelled closed part sticking out through another part
    //    by less than its own bevel width (broken corner / bevel bleed).
    if all_parts_closed(mesh) {
        for pi in 0..parts.len() {
            let pa = &parts[pi];
            if pa.tris.is_empty() {
                continue;
            }
            for pj in (pi + 1)..parts.len() {
                let pb = &parts[pj];
                if pb.tris.is_empty() {
                    continue;
                }
                // Must genuinely interpenetrate (> 2 mm on all 3 axes), not merely sit flush.
                let vol_overlap = (0..3)
                    .all(|k| pa.hi[k].min(pb.hi[k]) - pa.lo[k].max(pb.lo[k]) > 0.002);
                if !vol_overlap {
                    continue;
                }
                // Check both directions: B sticking out through A, and A sticking out through B.
                for (host_i, poke_i) in [(pi, pj), (pj, pi)] {
                    let host = &parts[host_i];
                    let poke = &parts[poke_i];
                    check_shallow_poke(
                        host_i,
                        poke_i,
                        host,
                        poke,
                        &coplanar_dirs,
                        &mut fights,
                    );
                }
            }
        }
    }

    fights.sort_unstable_by(|a, b| {
        (a.kind != FightKind::Coplanar)
            .cmp(&(b.kind != FightKind::Coplanar))
            .then_with(|| b.area_cm2.total_cmp(&a.area_cm2))
            .then_with(|| a.part_a.cmp(&b.part_a))
            .then_with(|| a.part_b.cmp(&b.part_b))
    });
    fights
}

fn check_shallow_poke(
    host_i: usize,
    poke_i: usize,
    host: &PartInfo,
    poke: &PartInfo,
    coplanar_dirs: &HashSet<(usize, usize, usize)>,
    fights: &mut Vec<FaceFight>,
) {
    for (di, &(k, s, _, neg_dir)) in CARDINAL_DIRS.iter().enumerate() {
        if coplanar_dirs.contains(&(host_i, poke_i, di)) {
            continue;
        }
        let Some(bevel_m) = poke.bevel_m[di] else {
            continue;
        };
        let ext_poke = if s > 0.0 { poke.hi[k] } else { -poke.lo[k] };
        let ext_host = if s > 0.0 { host.hi[k] } else { -host.lo[k] };
        let overhang_m = ext_poke - ext_host;
        // Must poke out past host by > 0.5 mm and <= bevel width (+0.5 mm tolerance).
        if overhang_m <= PLANE_TOL_M || overhang_m > bevel_m + PLANE_TOL_M {
            continue;
        }
        // Verify that poke's protruding geometry actually overlaps host's boundary geometry
        // on both axes perpendicular to `k`.
        let u = (k + 1) % 3;
        let v = (k + 2) % 3;
        let mut p_lo = [f32::INFINITY; 2];
        let mut p_hi = [f32::NEG_INFINITY; 2];
        for tri in &poke.tris {
            let max_s = tri.verts.iter().map(|p| p[k] * s).fold(f32::NEG_INFINITY, f32::max);
            if max_s > ext_host + PLANE_TOL_M {
                p_lo[0] = p_lo[0].min(tri.lo[u]);
                p_lo[1] = p_lo[1].min(tri.lo[v]);
                p_hi[0] = p_hi[0].max(tri.hi[u]);
                p_hi[1] = p_hi[1].max(tri.hi[v]);
            }
        }
        let mut h_lo = [f32::INFINITY; 2];
        let mut h_hi = [f32::NEG_INFINITY; 2];
        for tri in &host.tris {
            let max_s = tri.verts.iter().map(|p| p[k] * s).fold(f32::NEG_INFINITY, f32::max);
            if max_s >= ext_host - bevel_m - 0.004 {
                h_lo[0] = h_lo[0].min(tri.lo[u]);
                h_lo[1] = h_lo[1].min(tri.lo[v]);
                h_hi[0] = h_hi[0].max(tri.hi[u]);
                h_hi[1] = h_hi[1].max(tri.hi[v]);
            }
        }
        if !p_lo[0].is_finite() || !h_lo[0].is_finite() {
            continue;
        }
        let ov_u = p_hi[0].min(h_hi[0]) - p_lo[0].max(h_lo[0]);
        let ov_v = p_hi[1].min(h_hi[1]) - p_lo[1].max(h_lo[1]);
        if ov_u < 0.002 || ov_v < 0.002 {
            continue;
        }
        let mut at_m = [0.0_f32; 3];
        at_m[k] = ext_host * s;
        at_m[u] = 0.5 * (p_lo[0].max(h_lo[0]) + p_hi[0].min(h_hi[0]));
        at_m[v] = 0.5 * (p_lo[1].max(h_lo[1]) + p_hi[1].min(h_hi[1]));
        let mut normal = [0.0_f32; 3];
        normal[k] = s;
        let overhang_mm = overhang_m * 1000.0;
        let bevel_mm = bevel_m * 1000.0;
        let area_cm2 = (ov_u * ov_v) * 10_000.0;
        let pull_mm = (overhang_mm + 2.0).ceil();
        let grow_mm = (bevel_mm - overhang_mm + 4.0).ceil().max(2.0);
        let cure = if overhang_mm >= 8.0 {
            let shrink_bevel = (overhang_mm - 4.0).floor().max(3.0);
            format!(
                "resize {} along {} by +{:.0} mm, or reduce {} bevel to {:.0} mm (or move {} {} by {:.0} mm)",
                poke.name,
                axis_name(k),
                grow_mm * 2.0,
                poke.name,
                shrink_bevel,
                poke.name,
                neg_dir,
                pull_mm
            )
        } else {
            format!(
                "move {} {} by {:.0} mm, or resize {} along {} by +{:.0} mm",
                poke.name,
                neg_dir,
                pull_mm,
                poke.name,
                axis_name(k),
                grow_mm * 2.0
            )
        };
        fights.push(FaceFight {
            kind: FightKind::ShallowPoke,
            part_a: poke.name.clone(),
            part_b: host.name.clone(),
            at_m,
            area_cm2,
            normal,
            gap_mm: overhang_mm,
            overhang_mm: Some(overhang_mm),
            bevel_mm: Some(bevel_mm),
            cure,
        });
    }
}

/// Return a per-face mask marking triangles involved in any coplanar fight.
pub(crate) fn fighting_face_mask(mesh: &Mesh, fights: &[FaceFight]) -> Vec<bool> {
    let mut mask = vec![false; mesh.triangles.len()];
    if fights.is_empty() || mesh.parts.len() <= 1 {
        return mask;
    }
    let parts = build_parts_info(mesh);
    let mut by_name = HashSet::<(&str, &str)>::new();
    for f in fights {
        if f.kind == FightKind::Coplanar {
            by_name.insert((f.part_a.as_str(), f.part_b.as_str()));
            by_name.insert((f.part_b.as_str(), f.part_a.as_str()));
        }
    }
    if by_name.is_empty() {
        return mask;
    }
    for pi in 0..parts.len() {
        for pj in (pi + 1)..parts.len() {
            let pa = &parts[pi];
            let pb = &parts[pj];
            if !by_name.contains(&(pa.name.as_str(), pb.name.as_str())) {
                continue;
            }
            for ta in &pa.tris {
                if !aabb_overlap(ta.lo, ta.hi, pb.lo, pb.hi, PLANE_TOL_M) {
                    continue;
                }
                for tb in &pb.tris {
                    if !aabb_overlap(ta.lo, ta.hi, tb.lo, tb.hi, PLANE_TOL_M) {
                        continue;
                    }
                    if coplanar_overlap(ta, tb).is_some() {
                        mask[ta.face] = true;
                        mask[tb.face] = true;
                    }
                }
            }
        }
    }
    mask
}
