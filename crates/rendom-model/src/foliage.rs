//! Build plant wind maps (from bones or centre-line wood skeletonization + leaf attachment)
//! and multi-level foliage LODs (middle merged clusters, prefiltered anisotropic voxels,
//! and octahedral impostors) from any near plant `.glb`.

use rayon::prelude::*;
use rendom_core::math::{Vec3, add, cross, dot, normalize, scale, sub};
use rendom_mesh::foliage::{
    Foliage, FoliageSpecies, FoliageVoxel, ImpostorLod, MiddleLod, PlantKind, VoxelLod,
    WindBranch, WindCorner, WindRole, bake_from_skeleton, fold_oct_i8, hash_unit,
    measure_storm_distortion, quant_u8,
};
use rendom_mesh::{Beyond, Corner, Material, Mesh, Part, Picture};
use serde::Serialize;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, VecDeque};

/// Options controlling `rendom model foliage`.
#[derive(Debug, Clone)]
pub struct FoliageOptions {
    pub kind: PlantKind,
    pub wood: String,
    pub stiffness: f32,
    /// Per-level stiffness multiplier for the trunk (`level 0`, default `1.0`).
    pub trunk_stiffness: f32,
    /// Per-level stiffness multiplier for primary boughs (`level 1`, default `1.0`).
    pub bough_stiffness: f32,
    /// Per-level stiffness multiplier for twigs & shoots (`level >= 2`, default `1.0`).
    pub twig_stiffness: f32,
    pub damping: f32,
    pub flutter_hz: f32,
    pub tear_speed: f32,
    pub pale_underside: f32,
    /// Force rebuilding the wind map even if `_RENDOM_WIND*` is already present.
    pub rebuild_wind: bool,
    /// Build area-preserving middle cluster LOD.
    pub build_middle: bool,
    /// Middle LOD target fraction of triangles (`0.1..0.8`, default `0.30`).
    pub middle_ratio: f32,
    /// Build prefiltered anisotropic voxel LOD.
    pub build_voxels: bool,
    /// Fine voxel grid resolution per longest axis (`8..=48`, default `24`).
    pub voxel_grid: u32,
    /// Also build octahedral impostor atlas for side-by-side comparison.
    pub build_impostor: bool,
    /// Octahedral grid side (`4..=12`, default `8` -> 8x8 views).
    pub impostor_grid: u32,
    /// Pixel resolution per impostor view tile (`32..=256`, default `64`).
    pub impostor_tile: u32,
}

impl Default for FoliageOptions {
    fn default() -> Self {
        Self {
            kind: PlantKind::Tree,
            wood: "generic".to_owned(),
            stiffness: 1.0,
            trunk_stiffness: 1.0,
            bough_stiffness: 1.0,
            twig_stiffness: 1.0,
            damping: 0.35,
            flutter_hz: 5.5,
            tear_speed: 22.0,
            pale_underside: 0.35,
            rebuild_wind: false,
            build_middle: true,
            middle_ratio: 0.30,
            build_voxels: true,
            voxel_grid: 24,
            build_impostor: false,
            impostor_grid: 8,
            impostor_tile: 64,
        }
    }
}

/// Summary report emitted by [`build_foliage`].
#[derive(Debug, Clone, Serialize)]
pub struct FoliageReport {
    pub kind: String,
    pub wood: String,
    pub wind_source: String,
    pub branches: usize,
    pub branches_by_level: [usize; 4],
    pub wood_triangles: usize,
    pub foliage_triangles: usize,
    pub near_triangles: usize,
    pub middle_triangles: usize,
    pub middle_area_ratio: f32,
    pub voxel_dims: [u32; 3],
    pub voxel_count: usize,
    pub coarse_voxel_count: usize,
    pub voxel_area_ratio: f32,
    pub voxel_bytes: usize,
    pub impostor_bytes: usize,
    /// 99th-percentile triangle edge-length change (%) in a 26 m/s storm (limit <= 5%).
    pub storm_edge_p99_pct: f32,
    /// Worst-case triangle edge-length change (%) in a 26 m/s storm (limit <= 5%).
    pub storm_edge_max_pct: f32,
    /// 99th-percentile triangle area change (%) in a 26 m/s storm (limit <= 5%).
    pub storm_area_p99_pct: f32,
    /// Worst-case triangle area change (%) in a 26 m/s storm (limit <= 5%).
    pub storm_area_max_pct: f32,
    /// 99th-percentile attachment drift (mm) between card/twig foot and parent branch point.
    pub storm_attach_p99_mm: f32,
    /// Worst-case attachment drift (mm) between any card/twig foot and parent branch point (limit <= 5 mm).
    pub storm_attach_max_mm: f32,
    /// True when edge/area distortion <= 5% AND worst card-foot attachment drift <= 5 mm.
    pub storm_stretch_ok: bool,
}

/// Builds (or preserves) the wind map and generates requested Middle / Voxel / Impostor LODs,
/// attaching the completed [`Foliage`] payload to a cloned [`Mesh`].
pub fn build_foliage(mesh: &Mesh, opts: &FoliageOptions) -> (Mesh, FoliageReport) {
    let mut out = mesh.clone();

    // Classify wood vs foliage materials.
    let mut wood_mats = Vec::new();
    let mut foliage_mats = Vec::new();
    for (mi, mat) in out.materials.iter().enumerate() {
        let m_idx = mi as u32;
        let lname = mat.name.to_ascii_lowercase();
        let is_foliage = mat.cut.is_some()
            || lname.contains("leaf")
            || lname.contains("leaves")
            || lname.contains("twig")
            || lname.contains("needle")
            || lname.contains("frond")
            || lname.contains("foliage")
            || lname.contains("grass")
            || lname.contains("fern")
            || lname.contains("lichen")
            || lname.contains("moss");
        if is_foliage {
            foliage_mats.push(m_idx);
        } else {
            wood_mats.push(m_idx);
        }
    }
    if foliage_mats.is_empty() && opts.kind != PlantKind::Tree {
        foliage_mats = (0..out.materials.len() as u32).collect();
        wood_mats.clear();
    }

    let species = FoliageSpecies {
        kind: opts.kind,
        wood: opts.wood.clone(),
        stiffness: opts.stiffness.clamp(0.05, 5.0),
        damping: opts.damping.clamp(0.05, 1.0),
        flutter_hz: opts.flutter_hz.clamp(0.5, 25.0),
        tear_speed: opts.tear_speed.max(0.0),
        pale_underside: opts.pale_underside.clamp(0.0, 1.0),
        wood_materials: wood_mats.clone(),
        foliage_materials: foliage_mats.clone(),
    };

    let (mut foliage, wind_source) = if !opts.rebuild_wind && out.foliage.is_some() {
        let mut f = out.foliage.clone().unwrap();
        if f.species.wood == "generic" && opts.wood != "generic" {
            f.species.wood = opts.wood.clone();
        }
        (f, "preserved".to_owned())
    } else if let Some(skel) = &out.skeleton {
        (
            bake_from_skeleton(&out, skel, None, species.clone()),
            "baked_from_skeleton".to_owned(),
        )
    } else {
        let f = extract_wind_from_mesh(&out, &species);
        (f, "centre_lines".to_owned())
    };

    // Enforce rigid twig/leaf cards: every vertex of a connected foliage card island shares the
    // exact same stem foot pivot, branch_id, branch_along, and phase so cards NEVER stretch/shear!
    enforce_rigid_foliage_cards(&out, &mut foliage);

    // Calibrate each branch's effective radius from actual wood-vertex perpendicular extent so the
    // physical wood-fiber strain cap keeps every curved bough & collar triangle strictly under 5%.
    for (ci, wc) in foliage.corners.iter().enumerate() {
        if ci >= out.corners.len() || wc.level >= 3 || wc.leaf_flutter > 0.01 {
            continue;
        }
        let bi = usize::from(wc.branch_id);
        if bi < foliage.branches.len() {
            let br = foliage.branches[bi];
            let (axis, br_len) = br.axis_and_length();
            if br_len > 1e-4 {
                let rel = sub(out.corners[ci].place, br.pivot);
                let s = dot(rel, axis).clamp(0.0, br_len);
                let perp = sub(rel, scale(axis, s));
                let r_perp = dot(perp, perp).sqrt();
                if r_perp > foliage.branches[bi].radius {
                    foliage.branches[bi].radius = r_perp;
                }
            }
        }
    }

    // Apply per-level trunk / bough / twig stiffness tuning knobs cleanly.
    for br in &mut foliage.branches {
        let mul = match br.level {
            0 => opts.trunk_stiffness,
            1 => opts.bough_stiffness,
            _ => opts.twig_stiffness,
        };
        br.stiffness = (br.stiffness * mul.clamp(0.1, 5.0)).clamp(0.05, 1.0);
    }

    // Count wood vs foliage triangles.
    let mut wood_tris = 0usize;
    let mut foliage_tris = 0usize;
    for part in &out.parts {
        if is_part_foliage(part, &out.materials, &foliage.species.foliage_materials) {
            foliage_tris += part.count as usize;
        } else {
            wood_tris += part.count as usize;
        }
    }

    // Build Middle LOD (area-preserving merged twig clusters + simplified bark).
    if opts.build_middle {
        foliage.middle = Some(build_middle_lod(
            &out,
            &foliage,
            opts.middle_ratio.clamp(0.10, 0.85),
        ));
    }

    // Build Far Prefiltered Anisotropic Voxel Clusters.
    if opts.build_voxels {
        foliage.voxels = Some(build_voxel_lod(
            &out,
            &foliage,
            opts.voxel_grid.clamp(8, 48),
        ));
    }

    // Build Far Octahedral Impostor Atlas (optional or for comparison).
    if opts.build_impostor {
        foliage.impostor = Some(build_impostor_lod(
            &out,
            opts.impostor_grid.clamp(4, 12),
            opts.impostor_tile.clamp(32, 256),
            true,
        ));
    }

    let mut by_level = [0usize; 4];
    for b in &foliage.branches {
        by_level[(b.level as usize).min(3)] += 1;
    }

    let middle_triangles = foliage.middle.as_ref().map_or(0, |m| m.triangles.len());
    let middle_area_ratio = foliage.middle.as_ref().map_or(1.0, |m| m.area_ratio);
    let voxel_dims = foliage.voxels.as_ref().map_or([0; 3], |v| v.dims);
    let voxel_count = foliage.voxels.as_ref().map_or(0, |v| v.voxels.len());
    let coarse_voxel_count = foliage.voxels.as_ref().map_or(0, |v| v.coarse_voxels.len());
    let voxel_area_ratio = foliage.voxels.as_ref().map_or(1.0, |v| v.area_ratio);
    let voxel_bytes = foliage.voxels.as_ref().map_or(0, |v| {
        (v.voxels.len() + v.coarse_voxels.len()) * std::mem::size_of::<FoliageVoxel>()
    });
    let impostor_bytes = foliage
        .impostor
        .as_ref()
        .map_or(0, |im| im.albedo_alpha.len() + im.normal_depth.len());
    let kind_str = foliage.species.kind.as_str().to_owned();
    let wood_str = foliage.species.wood.clone();

    out.foliage = Some(foliage);
    let storm = measure_storm_distortion(&out);

    let report = FoliageReport {
        kind: kind_str,
        wood: wood_str,
        wind_source,
        branches: out.foliage.as_ref().map_or(0, |f| f.branches.len()),
        branches_by_level: by_level,
        wood_triangles: wood_tris,
        foliage_triangles: foliage_tris,
        near_triangles: out.triangles.len(),
        middle_triangles,
        middle_area_ratio,
        voxel_dims,
        voxel_count,
        coarse_voxel_count,
        voxel_area_ratio,
        voxel_bytes,
        impostor_bytes,
        storm_edge_p99_pct: storm.edge_p99_pct,
        storm_edge_max_pct: storm.edge_max_pct,
        storm_area_p99_pct: storm.area_p99_pct,
        storm_area_max_pct: storm.area_max_pct,
        storm_attach_p99_mm: storm.attach_p99_mm,
        storm_attach_max_mm: storm.attach_max_mm,
        storm_stretch_ok: storm.passed_5pct,
    };

    (out, report)
}

/// Ensures every connected foliage twig/leaf card island moves as ONE stiff piece turned at its
/// stem foot: unifies `branch_id`, `branch_along`, `phase`, `trunk_flex`, `stiffness`, and
/// `pivot = stem_foot_pos` across all vertices of each foliage card island (zero texture stretching!).
fn enforce_rigid_foliage_cards(mesh: &Mesh, foliage: &mut Foliage) {
    let n = mesh.corners.len();
    if n == 0 || foliage.corners.len() != n {
        return;
    }
    // For grass/fern tufts rooted at ground: give each connected blade/frond island its own
    // WindBranch along its actual 3D root->tip axis (zero cross-root or wide-frond stretching in storm!).
    if foliage.species.kind.brushes() {
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for &[a, b, c] in &mesh.triangles {
            let (ia, ib, ic) = (a as usize, b as usize, c as usize);
            if ia < n && ib < n && ic < n {
                adj[ia].push(ib);
                adj[ia].push(ic);
                adj[ib].push(ia);
                adj[ib].push(ic);
                adj[ic].push(ia);
                adj[ic].push(ib);
            }
        }
        let mut vis = vec![false; n];
        let mut q = VecDeque::new();
        let mut blade = Vec::new();
        foliage.branches.clear();
        let mut blade_id = 0u32;
        for s in 0..n {
            if vis[s] {
                continue;
            }
            vis[s] = true;
            q.push_back(s);
            blade.clear();
            while let Some(u) = q.pop_front() {
                blade.push(u);
                for &v in &adj[u] {
                    if !vis[v] {
                        vis[v] = true;
                        q.push_back(v);
                    }
                }
            }
            blade_id += 1;
            let z_lo = blade
                .iter()
                .map(|&i| mesh.corners[i].place[2])
                .fold(f32::INFINITY, f32::min);
            let z_hi = blade
                .iter()
                .map(|&i| mesh.corners[i].place[2])
                .fold(f32::NEG_INFINITY, f32::max);
            let blade_h = (z_hi - z_lo).max(0.05);
            let mut r_sum = [0.0f32; 3];
            let mut r_cnt = 0usize;
            for &i in &blade {
                if mesh.corners[i].place[2] <= z_lo + 0.04 * blade_h + 0.015 {
                    r_sum = add(r_sum, mesh.corners[i].place);
                    r_cnt += 1;
                }
            }
            let blade_root = if r_cnt > 0 {
                scale(r_sum, 1.0 / r_cnt as f32)
            } else {
                mesh.corners[blade[0]].place
            };
            // True 3D blade/frond tip = vertex farthest from blade_root!
            let mut tip_pos = blade_root;
            let mut max_d2 = 0.0f32;
            for &i in &blade {
                let d = sub(mesh.corners[i].place, blade_root);
                let d2 = dot(d, d);
                if d2 > max_d2 {
                    max_d2 = d2;
                    tip_pos = mesh.corners[i].place;
                }
            }
            let blade_len = max_d2.sqrt().max(0.05);
            let axis = scale(sub(tip_pos, blade_root), 1.0 / blade_len);
            let mut r_max = 0.015f32;
            for &i in &blade {
                let rel = sub(mesh.corners[i].place, blade_root);
                let proj = dot(rel, axis).clamp(0.0, blade_len);
                let perp = sub(rel, scale(axis, proj));
                r_max = r_max.max(dot(perp, perp).sqrt());
            }
            let b_phase = hash_unit(blade_id.wrapping_mul(0x9e37_79b9));
            let bi = if foliage.branches.len() < 512 {
                let idx = foliage.branches.len();
                foliage.branches.push(WindBranch {
                    parent: -1,
                    level: 1,
                    role: WindRole::Sways,
                    pivot: blade_root,
                    tip: tip_pos,
                    radius: r_max,
                    stiffness: 0.45,
                    damping: foliage.species.damping,
                    phase: b_phase,
                    drag: 1.0,
                });
                idx as u16
            } else {
                rendom_mesh::NO_BRANCH
            };
            for &i in &blade {
                let rel = sub(mesh.corners[i].place, blade_root);
                let along = (dot(rel, axis) / blade_len).clamp(0.0, 1.0);
                let wc = &mut foliage.corners[i];
                wc.branch_id = bi;
                wc.level = 1;
                wc.leaf_flutter = 0.0;
                wc.branch_along = along;
                wc.trunk_flex = along;
                wc.phase = b_phase;
                wc.pivot = blade_root;
            }
        }
        return;
    }
    let mut is_fol = vec![false; n];
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for part in &mesh.parts {
        if !is_part_foliage(part, &mesh.materials, &foliage.species.foliage_materials) {
            continue;
        }
        let start = part.first as usize;
        let end = (part.first + part.count) as usize;
        for &[a, b, c] in &mesh.triangles[start..end.min(mesh.triangles.len())] {
            let (ia, ib, ic) = (a as usize, b as usize, c as usize);
            if ia >= n || ib >= n || ic >= n {
                continue;
            }
            is_fol[ia] = true;
            is_fol[ib] = true;
            is_fol[ic] = true;
            adj[ia].push(ib);
            adj[ia].push(ic);
            adj[ib].push(ia);
            adj[ib].push(ic);
            adj[ic].push(ia);
            adj[ic].push(ib);
        }
    }

    let trunk_xy = [
        0.5 * (mesh.bounds[0][0] + mesh.bounds[1][0]),
        0.5 * (mesh.bounds[0][1] + mesh.bounds[1][1]),
    ];
    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    let mut island = Vec::new();
    let mut island_id = 0u32;

    for start in 0..n {
        if !is_fol[start] || visited[start] {
            continue;
        }
        visited[start] = true;
        queue.push_back(start);
        island.clear();
        while let Some(u) = queue.pop_front() {
            island.push(u);
            for &v in &adj[u] {
                if !visited[v] && is_fol[v] {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }
        island_id += 1;
        if island.is_empty() {
            continue;
        }

        // Find the stem-foot vertex of this twig/leaf card (lowest leaf_flutter, tie-break closest to parent pivot / trunk).
        let mut foot_idx = island[0];
        let mut best_score = f32::INFINITY;
        for &vi in &island {
            let wc = foliage.corners[vi];
            let p = mesh.corners[vi].place;
            let ref_pt = if usize::from(wc.branch_id) < foliage.branches.len() {
                foliage.branches[usize::from(wc.branch_id)].pivot
            } else {
                [trunk_xy[0], trunk_xy[1], p[2]]
            };
            let d = sub(p, ref_pt);
            let dist = dot(d, d).sqrt();
            let score = wc.leaf_flutter * 10.0 + dist;
            if score < best_score {
                best_score = score;
                foot_idx = vi;
            }
        }

        let foot_pos = mesh.corners[foot_idx].place;
        let foot_wc = foliage.corners[foot_idx];
        // Compute true geometric attachment position along the parent branch (never 0.0 at a trunk apex!).
        let geom_along = if usize::from(foot_wc.branch_id) < foliage.branches.len() {
            let br = foliage.branches[usize::from(foot_wc.branch_id)];
            let (axis, br_len) = br.axis_and_length();
            if br_len > 0.05 {
                (dot(sub(foot_pos, br.pivot), axis) / br_len).clamp(0.0, 1.0)
            } else {
                foot_wc.branch_along.clamp(0.0, 1.0)
            }
        } else {
            foot_wc.branch_along.clamp(0.0, 1.0)
        };
        let card_phase = if foot_wc.phase > 1e-4 {
            foot_wc.phase
        } else {
            hash_unit(island_id.wrapping_mul(0x9e37_79b9))
        };
        let mut max_span = 1e-4f32;
        for &vi in &island {
            let d = sub(mesh.corners[vi].place, foot_pos);
            max_span = max_span.max(dot(d, d).sqrt());
        }
        for &vi in &island {
            let d = sub(mesh.corners[vi].place, foot_pos);
            let flutter = (dot(d, d).sqrt() / max_span).clamp(0.0, 1.0);
            foliage.corners[vi] = WindCorner {
                branch_id: foot_wc.branch_id,
                level: 3,
                role: foot_wc.role,
                branch_along: geom_along,
                stiffness: foot_wc.stiffness,
                leaf_flutter: flutter,
                phase: card_phase,
                trunk_flex: foot_wc.trunk_flex,
                pivot: foot_pos,
            };
        }
    }
}

fn is_part_foliage(part: &Part, materials: &[Material], foliage_mats: &[u32]) -> bool {
    part.cut
        || foliage_mats.contains(&part.material)
        || materials
            .get(part.material as usize)
            .is_some_and(|m| m.cut.is_some())
}

fn quant_pos(p: Vec3) -> [i32; 3] {
    [
        (p[0] * 1000.0).round() as i32,
        (p[1] * 1000.0).round() as i32,
        (p[2] * 1000.0).round() as i32,
    ]
}

/// Extracts a hierarchical wind map from an unrigged plant mesh via Reeb-graph centre-line
/// skeletonization of the wood geometry and connected-island stalk attachment for foliage cards.
fn extract_wind_from_mesh(mesh: &Mesh, species: &FoliageSpecies) -> Foliage {
    let n_corners = mesh.corners.len();
    let mut corner_is_wood = vec![false; n_corners];
    let mut corner_is_foliage = vec![false; n_corners];
    let mut wood_tris = Vec::new();
    let mut foliage_tris = Vec::new();

    for part in &mesh.parts {
        let is_fol = is_part_foliage(part, &mesh.materials, &species.foliage_materials);
        let start = part.first as usize;
        let end = (start + part.count as usize).min(mesh.triangles.len());
        for &tri in &mesh.triangles[start..end] {
            if is_fol {
                foliage_tris.push(tri);
                for ci in tri {
                    corner_is_foliage[ci as usize] = true;
                }
            } else {
                wood_tris.push(tri);
                for ci in tri {
                    corner_is_wood[ci as usize] = true;
                }
            }
        }
    }

    let z_min = mesh.bounds[0][2];
    let z_max = mesh.bounds[1][2];
    let z_span = (z_max - z_min).max(1e-3);
    let root_center = [
        0.5 * (mesh.bounds[0][0] + mesh.bounds[1][0]),
        0.5 * (mesh.bounds[0][1] + mesh.bounds[1][1]),
        z_min,
    ];

    // Special path for grass / fern / moss / hanging lichen with no distinct wood trunk.
    if wood_tris.is_empty() || matches!(species.kind, PlantKind::Grass | PlantKind::Fern | PlantKind::Moss | PlantKind::Lichen) {
        return extract_low_plant_wind(mesh, species, root_center, z_min, z_max, z_span);
    }

    // 1. Weld wood corners by 1 mm position key so UV seams don't split the wood graph.
    let mut pos_to_u: HashMap<[i32; 3], usize> = HashMap::new();
    let mut corner_to_u: Vec<Option<usize>> = vec![None; n_corners];
    let mut u_pos: Vec<Vec3> = Vec::new();
    for (ci, c) in mesh.corners.iter().enumerate() {
        if !corner_is_wood[ci] {
            continue;
        }
        let k = quant_pos(c.place);
        let u = *pos_to_u.entry(k).or_insert_with(|| {
            let id = u_pos.len();
            u_pos.push(c.place);
            id
        });
        corner_to_u[ci] = Some(u);
    }
    let nu = u_pos.len();
    let mut adj: Vec<Vec<(usize, f32)>> = vec![Vec::new(); nu];
    for tri in &wood_tris {
        let [Some(a), Some(b), Some(c)] = tri.map(|i| corner_to_u[i as usize]) else {
            continue;
        };
        for (p, q) in [(a, b), (b, c), (c, a)] {
            if p != q {
                let d = sub(u_pos[p], u_pos[q]);
                let len = dot(d, d).sqrt().max(1e-4);
                adj[p].push((q, len));
                adj[q].push((p, len));
            }
        }
    }

    // 2. Dijkstra geodesic distance from wood base (lowest 4% of wood height).
    let wood_z_min = u_pos.iter().map(|p| p[2]).fold(f32::INFINITY, f32::min);
    let wood_z_max = u_pos.iter().map(|p| p[2]).fold(f32::NEG_INFINITY, f32::max);
    let wood_h = (wood_z_max - wood_z_min).max(1e-3);
    let root_thresh = wood_z_min + 0.04 * wood_h;

    #[derive(Clone, Copy)]
    struct State {
        dist: f32,
        node: usize,
    }
    impl Eq for State {}
    impl PartialEq for State {
        fn eq(&self, other: &Self) -> bool {
            self.dist.to_bits() == other.dist.to_bits() && self.node == other.node
        }
    }
    impl Ord for State {
        fn cmp(&self, other: &Self) -> Ordering {
            other.dist.total_cmp(&self.dist).then_with(|| self.node.cmp(&other.node))
        }
    }
    impl PartialOrd for State {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }

    let mut dist = vec![f32::INFINITY; nu];
    let mut heap = BinaryHeap::new();
    let mut base_sum = [0.0f32; 3];
    let mut base_cnt = 0usize;
    for (u, &p) in u_pos.iter().enumerate() {
        if p[2] <= root_thresh {
            dist[u] = 0.0;
            heap.push(State { dist: 0.0, node: u });
            base_sum = add(base_sum, p);
            base_cnt += 1;
        }
    }
    let trunk_base = if base_cnt > 0 {
        scale(base_sum, 1.0 / base_cnt as f32)
    } else {
        root_center
    };
    while let Some(State { dist: d, node: u }) = heap.pop() {
        if d > dist[u] {
            continue;
        }
        for &(v, w) in &adj[u] {
            let nd = d + w;
            if nd < dist[v] {
                dist[v] = nd;
                heap.push(State { dist: nd, node: v });
            }
        }
    }
    // Fill any disconnected wood islands using Euclidean distance to trunk_base.
    let mut d_max = 0.0f32;
    for u in 0..nu {
        if !dist[u].is_finite() {
            let d = sub(u_pos[u], trunk_base);
            dist[u] = dot(d, d).sqrt();
        }
        d_max = d_max.max(dist[u]);
    }
    let d_max = d_max.max(1e-3);

    // 3. Reeb-graph slicing: split geodesic distance into bands and find connected components per band.
    const NUM_BANDS: usize = 16;
    let band_of: Vec<usize> = dist
        .iter()
        .map(|&d| ((d / d_max) * (NUM_BANDS as f32 - 0.001)).floor() as usize)
        .collect();

    struct SliceNode {
        band: usize,
        center: Vec3,
        radius: f32,
        verts: Vec<usize>,
        parent: Option<usize>,
        children: Vec<usize>,
    }

    let mut nodes: Vec<SliceNode> = Vec::new();
    let mut vert_node: Vec<usize> = vec![usize::MAX; nu];

    for b in 0..NUM_BANDS {
        let mut band_verts: Vec<usize> = (0..nu).filter(|&u| band_of[u] == b).collect();
        if band_verts.is_empty() {
            continue;
        }
        // BFS connected components inside band b (also bridge 1-hop through band b-1/b+1? Keep strict band connectivity first).
        let mut visited = vec![false; band_verts.len()];
        let mut local_idx = HashMap::with_capacity(band_verts.len());
        for (li, &u) in band_verts.iter().enumerate() {
            local_idx.insert(u, li);
        }
        for start_li in 0..band_verts.len() {
            if visited[start_li] {
                continue;
            }
            let mut comp = Vec::new();
            let mut q = VecDeque::new();
            visited[start_li] = true;
            q.push_back(band_verts[start_li]);
            while let Some(u) = q.pop_front() {
                comp.push(u);
                for &(nb, _) in &adj[u] {
                    if let Some(&nli) = local_idx.get(&nb)
                        && !visited[nli]
                    {
                        visited[nli] = true;
                        q.push_back(nb);
                    }
                }
            }
            let mut sum = [0.0f32; 3];
            for &u in &comp {
                sum = add(sum, u_pos[u]);
            }
            let center = scale(sum, 1.0 / comp.len() as f32);
            let mut radii: Vec<f32> = comp
                .iter()
                .map(|&u| {
                    let d = sub(u_pos[u], center);
                    dot(d, d).sqrt()
                })
                .collect();
            radii.sort_unstable_by(f32::total_cmp);
            let radius = radii.get(radii.len() / 2).copied().unwrap_or(0.05).max(0.008);
            let nid = nodes.len();
            for &u in &comp {
                vert_node[u] = nid;
            }
            nodes.push(SliceNode {
                band: b,
                center,
                radius,
                verts: comp,
                parent: None,
                children: Vec::new(),
            });
        }
        band_verts.clear();
    }

    // Link each slice node in band b > 0 to its parent node in an earlier band (preferring direct graph edges, else nearest).
    for nid in 0..nodes.len() {
        let b = nodes[nid].band;
        if b == 0 {
            continue;
        }
        let mut vote: HashMap<usize, usize> = HashMap::new();
        for &u in &nodes[nid].verts {
            for &(nb, _) in &adj[u] {
                let pn = vert_node[nb];
                if pn < nodes.len() && nodes[pn].band < b {
                    *vote.entry(pn).or_default() += 1;
                }
            }
        }
        let parent = if let Some((&best, _)) = vote.iter().max_by_key(|&(_, cnt)| cnt) {
            Some(best)
        } else {
            // Fallback: spatially closest node in an earlier band.
            let c = nodes[nid].center;
            (0..nid)
                .filter(|&pn| nodes[pn].band < b)
                .min_by(|&a, &b_idx| {
                    let da = sub(nodes[a].center, c);
                    let db = sub(nodes[b_idx].center, c);
                    dot(da, da).total_cmp(&dot(db, db))
                })
        };
        if let Some(p) = parent {
            nodes[nid].parent = Some(p);
            nodes[p].children.push(nid);
        }
    }

    // Ensure a single root trunk node (attach any orphan band-0 components to the largest band-0 node).
    let root_node = (0..nodes.len())
        .filter(|&i| nodes[i].parent.is_none())
        .max_by_key(|&i| nodes[i].verts.len())
        .unwrap_or(0);
    for i in 0..nodes.len() {
        if i != root_node && nodes[i].parent.is_none() {
            nodes[i].parent = Some(root_node);
            nodes[root_node].children.push(i);
        }
    }

    // Compute subtree vertex weight so at every fork the thickest continuation keeps the parent's level
    // and smaller side shoots increment level (0 trunk -> 1 bough -> 2 twig).
    let mut subtree_size = vec![0usize; nodes.len()];
    for i in (0..nodes.len()).rev() {
        let mut s = nodes[i].verts.len();
        for &ch in &nodes[i].children {
            s += subtree_size[ch];
        }
        subtree_size[i] = s;
    }

    // Collapse unbranched chains of SliceNodes into clean WindBranches (max ~256 branches).
    let root_radius = nodes.get(root_node).map_or(0.18, |n| n.radius).max(0.02);
    let mut branches: Vec<WindBranch> = Vec::new();
    let mut node_to_branch: Vec<usize> = vec![0; nodes.len()];

    // Walk top-down from root_node in topological order so parent branch index < child branch index.
    struct PendingBranch {
        start_node: usize,
        parent_branch: i32,
        level: u8,
        pivot: Vec3,
    }
    let mut queue = VecDeque::new();
    queue.push_back(PendingBranch {
        start_node: root_node,
        parent_branch: -1,
        level: 0,
        pivot: trunk_base,
    });

    while let Some(pb) = queue.pop_front() {
        let mut chain = vec![pb.start_node];
        let mut cur = pb.start_node;
        let mut side_spawns = Vec::new();

        loop {
            let children = &nodes[cur].children;
            if children.is_empty() {
                break;
            }
            // Pick thickest child to continue this branch; side children fork off.
            let best = *children
                .iter()
                .max_by_key(|&&ch| subtree_size[ch])
                .unwrap();
            for &ch in children {
                if ch != best {
                    let next_lvl = (pb.level + 1).min(2);
                    side_spawns.push((ch, next_lvl, nodes[cur].center));
                }
            }
            chain.push(best);
            cur = best;
        }

        let bi = branches.len();
        for &sn in &chain {
            node_to_branch[sn] = bi;
        }
        let tip = nodes[*chain.last().unwrap()].center;
        let avg_radius = chain.iter().map(|&sn| nodes[sn].radius).sum::<f32>() / chain.len() as f32;
        let murray = (avg_radius / root_radius).clamp(0.08, 1.4).powf(2.2).clamp(0.08, 1.0);
        let level_stiff = match pb.level {
            0 => (0.65 + 0.35 * murray).clamp(0.65, 1.0),
            1 => (0.30 + 0.45 * murray).clamp(0.25, 0.78),
            _ => (0.10 + 0.30 * murray).clamp(0.08, 0.45),
        };
        let branch_vec = sub(tip, pb.pivot);
        let role = if pb.level >= 2 && branch_vec[2] < -0.35 * dot(branch_vec, branch_vec).sqrt() {
            WindRole::Hangs
        } else {
            WindRole::Sways
        };
        branches.push(WindBranch {
            parent: pb.parent_branch,
            level: pb.level,
            role,
            pivot: pb.pivot,
            tip,
            radius: avg_radius,
            stiffness: level_stiff,
            damping: species.damping,
            phase: hash_unit(bi as u32 ^ 0x45D9_F3B1),
            drag: match pb.level {
                0 => 0.85,
                1 => 1.15,
                _ => 1.35,
            },
        });

        // Cap total branch table cleanly at 512 entries, and reject tiny Z-band slivers
        // (tilted tube underside vertices with < 8 vertices or < 2.5*radius reach) into the parent branch!
        for (ch, lvl, fork_pivot) in side_spawns {
            let mut sub_nodes = Vec::new();
            let mut stack = vec![ch];
            let mut max_reach = 0.0f32;
            while let Some(s) = stack.pop() {
                sub_nodes.push(s);
                let d = sub(nodes[s].center, fork_pivot);
                max_reach = max_reach.max(dot(d, d).sqrt());
                stack.extend_from_slice(&nodes[s].children);
            }
            let min_reach = (nodes[ch].radius * 2.5).max(0.25);
            if subtree_size[ch] >= 8
                && sub_nodes.len() >= 2
                && max_reach >= min_reach
                && branches.len() + queue.len() < 512
            {
                queue.push_back(PendingBranch {
                    start_node: ch,
                    parent_branch: bi as i32,
                    level: lvl,
                    pivot: fork_pivot,
                });
            } else {
                for s in sub_nodes {
                    node_to_branch[s] = bi;
                }
            }
        }
    }

    if branches.is_empty() {
        branches.push(WindBranch {
            parent: -1,
            level: 0,
            role: WindRole::Sways,
            pivot: trunk_base,
            tip: [trunk_base[0], trunk_base[1], z_max],
            radius: 0.15,
            stiffness: 0.9,
            damping: species.damping,
            phase: 0.0,
            drag: 1.0,
        });
    }

    // 3b. Weld manifold branch collars & collapse any wood mesh fusion loops between non-parent/child branches
    // so NO wood triangle ever straddles disconnected sibling branches or jumps at a branch collar!
    let mut vert_branch: Vec<usize> = (0..nu)
        .map(|u| {
            let sn = vert_node[u];
            if sn < node_to_branch.len() { node_to_branch[sn] } else { 0 }
        })
        .collect();
    let is_ancestor = |branches: &[WindBranch], anc: usize, mut cur: usize| -> bool {
        let mut hops = 0;
        while hops < 32 {
            if cur == anc {
                return true;
            }
            let p = branches[cur].parent;
            if p < 0 || (p as usize) >= branches.len() {
                break;
            }
            cur = p as usize;
            hops += 1;
        }
        false
    };
    let find_lca = |branches: &[WindBranch], mut a: usize, mut b: usize| -> usize {
        let mut seen = Vec::new();
        for _ in 0..32 {
            seen.push(a);
            if branches[a].parent < 0 {
                break;
            }
            a = branches[a].parent as usize;
        }
        for _ in 0..32 {
            if seen.contains(&b) {
                return b;
            }
            if branches[b].parent < 0 {
                break;
            }
            b = branches[b].parent as usize;
        }
        0
    };
    // Any wood triangle connecting two branches that are NOT direct parent-child (or even a fused collar)
    // collapses the deeper branch vertices to their lowest common ancestor, then anchors every remaining
    // child branch's pivot right at its actual collar centroid so s_eval == 0 at the collar.
    for _pass in 0..3 {
        let mut changed = false;
        for u in 0..nu {
            let bu = vert_branch[u];
            for &(v, _) in &adj[u] {
                let bv = vert_branch[v];
                if bu == bv {
                    continue;
                }
                let direct_pc = branches[bu].parent == bv as i32 || branches[bv].parent == bu as i32;
                if !direct_pc {
                    let target = if is_ancestor(&branches, bu, bv) {
                        bu
                    } else if is_ancestor(&branches, bv, bu) {
                        bv
                    } else {
                        find_lca(&branches, bu, bv)
                    };
                    if bu != target {
                        vert_branch[u] = target;
                        changed = true;
                    }
                    if bv != target {
                        vert_branch[v] = target;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    // Anchor each child branch's pivot cleanly at its exact collar boundary with its parent!
    for bi in 1..branches.len() {
        let parent = branches[bi].parent;
        if parent < 0 {
            continue;
        }
        let parent_u = parent as usize;
        let mut collar_sum = [0.0f32; 3];
        let mut collar_n = 0usize;
        for u in 0..nu {
            if vert_branch[u] != bi {
                continue;
            }
            if adj[u].iter().any(|&(nb, _)| vert_branch[nb] == parent_u) {
                collar_sum = add(collar_sum, u_pos[u]);
                collar_n += 1;
            }
        }
        if collar_n > 0 {
            let collar_c = scale(collar_sum, 1.0 / collar_n as f32);
            let old_tip = branches[bi].tip;
            let d = sub(old_tip, collar_c);
            if dot(d, d) > 1e-4 {
                branches[bi].pivot = collar_c;
            }
        }
    }

    // 4. Populate wood corners from their assigned WindBranch.
    let mut wind_corners = vec![WindCorner::default(); n_corners];
    for (ci, c) in mesh.corners.iter().enumerate() {
        if let Some(u) = corner_to_u[ci] {
            let bi = vert_branch[u];
            let br = branches[bi];
            let (axis, len) = br.axis_and_length();
            let rel = sub(c.place, br.pivot);
            let along = if len > 1e-4 {
                (dot(rel, axis) / len).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let trunk_flex = ((c.place[2] - z_min) / z_span).clamp(0.0, 1.0);
            wind_corners[ci] = WindCorner {
                branch_id: bi as u16,
                level: br.level,
                role: br.role,
                branch_along: along,
                stiffness: br.stiffness,
                leaf_flutter: 0.0,
                phase: br.phase,
                trunk_flex,
                pivot: br.pivot,
            };
        }
    }

    // 5. Group foliage triangles into connected leaf/twig islands and attach each island
    //    to its nearest wood branch segment, ramping leaf_flutter from stalk (0) to outer blade tip (1).
    let mut fol_adj: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut fol_corners_set = Vec::new();
    for &[a, b, c] in &foliage_tris {
        fol_adj.entry(a).or_default().extend([b, c]);
        fol_adj.entry(b).or_default().extend([a, c]);
        fol_adj.entry(c).or_default().extend([a, b]);
        fol_corners_set.extend([a, b, c]);
    }
    fol_corners_set.sort_unstable();
    fol_corners_set.dedup();

    let mut fol_visited = vec![false; n_corners];
    let mut island_idx = 0u32;
    for &start_ci in &fol_corners_set {
        if fol_visited[start_ci as usize] {
            continue;
        }
        let mut island = Vec::new();
        let mut q = VecDeque::new();
        fol_visited[start_ci as usize] = true;
        q.push_back(start_ci);
        while let Some(ci) = q.pop_front() {
            island.push(ci);
            if let Some(nbs) = fol_adj.get(&ci) {
                for &nb in nbs {
                    if !fol_visited[nb as usize] {
                        fol_visited[nb as usize] = true;
                        q.push_back(nb);
                    }
                }
            }
        }

        // Find the island corner closest to ANY wood branch segment -> that is the twig/petiole attachment!
        let mut best_bi = 0usize;
        let mut best_along = 1.0f32;
        let mut best_dist2 = f32::INFINITY;
        let mut stalk_pivot = mesh.corners[island[0] as usize].place;

        for &ci in &island {
            let p = mesh.corners[ci as usize].place;
            for (bi, br) in branches.iter().enumerate() {
                let (t, d2) = point_segment_t_dist2(p, br.pivot, br.tip);
                // Mild preference for distal branches (level >= 1) over trunk root.
                let score = d2 * if br.level == 0 && branches.len() > 1 { 1.35 } else { 1.0 };
                if score < best_dist2 {
                    best_dist2 = score;
                    best_bi = bi;
                    best_along = t;
                    stalk_pivot = p;
                }
            }
        }

        // Compute max radius of this leaf/twig card from its stalk pivot so leaf_flutter spans [0, 1].
        let mut max_r = 0.02f32;
        for &ci in &island {
            let d = sub(mesh.corners[ci as usize].place, stalk_pivot);
            max_r = max_r.max(dot(d, d).sqrt());
        }

        let br = branches[best_bi];
        let island_phase = (br.phase + hash_unit(island_idx ^ 0x9E37_79B9) * 0.65).rem_euclid(1.0);
        let attach_z = br.pivot[2] + (br.tip[2] - br.pivot[2]) * best_along;
        let trunk_flex = ((attach_z - z_min) / z_span).clamp(0.0, 1.0);

        for &ci in &island {
            let p = mesh.corners[ci as usize].place;
            let d = sub(p, stalk_pivot);
            let r = dot(d, d).sqrt();
            // Smooth ramp: 0.0 at petiole/stalk, rising cleanly to 1.0 at outer leaf edges.
            let flutter = (r / max_r).clamp(0.0, 1.0).powf(0.85);
            let corner_phase = (island_phase + hash_unit(ci ^ 0x7FEB_352D) * 0.12).rem_euclid(1.0);
            wind_corners[ci as usize] = WindCorner {
                branch_id: best_bi as u16,
                level: 3,
                role: br.role,
                branch_along: best_along,
                stiffness: (br.stiffness * 0.65).clamp(0.05, 0.8),
                leaf_flutter: flutter,
                phase: corner_phase,
                trunk_flex,
                pivot: stalk_pivot,
            };
        }
        island_idx += 1;
    }

    Foliage {
        species: species.clone(),
        branches,
        corners: wind_corners,
        middle: None,
        voxels: None,
        impostor: None,
    }
}

/// Wind map extraction for low/non-woody plants: grass, fern, moss, hanging lichen.
fn extract_low_plant_wind(
    mesh: &Mesh,
    species: &FoliageSpecies,
    root_center: Vec3,
    z_min: f32,
    z_max: f32,
    z_span: f32,
) -> Foliage {
    let hangs = matches!(species.kind, PlantKind::Lichen | PlantKind::Moss);
    let role = if hangs { WindRole::Hangs } else { WindRole::Sways };
    let anchor_z = if hangs { z_max } else { z_min };
    let tip_z = if hangs { z_min } else { z_max };

    // Group connected islands (individual grass blades / fern fronds / lichen strands).
    let n = mesh.corners.len();
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
    for &[a, b, c] in &mesh.triangles {
        adj[a as usize].extend([b, c]);
        adj[b as usize].extend([a, c]);
        adj[c as usize].extend([a, b]);
    }
    let mut visited = vec![false; n];
    let mut branches = Vec::new();
    let mut wind_corners = vec![WindCorner::default(); n];

    for start in 0..n {
        if visited[start] {
            continue;
        }
        let mut island = Vec::new();
        let mut q = VecDeque::new();
        visited[start] = true;
        q.push_back(start as u32);
        while let Some(ci) = q.pop_front() {
            island.push(ci);
            for &nb in &adj[ci as usize] {
                if !visited[nb as usize] {
                    visited[nb as usize] = true;
                    q.push_back(nb);
                }
            }
        }
        // Find base/attachment corner and distal tip of this blade/frond.
        let (mut base_p, mut tip_p) = (mesh.corners[island[0] as usize].place, mesh.corners[island[0] as usize].place);
        for &ci in &island {
            let p = mesh.corners[ci as usize].place;
            if hangs {
                if p[2] > base_p[2] { base_p = p; }
                if p[2] < tip_p[2] { tip_p = p; }
            } else {
                if p[2] < base_p[2] { base_p = p; }
                if p[2] > tip_p[2] { tip_p = p; }
            }
        }
        let bi = branches.len();
        let phase = hash_unit(bi as u32 ^ 0x517C_C1B7);
        let stiff = match species.kind {
            PlantKind::Grass => 0.22,
            PlantKind::Fern => 0.30,
            PlantKind::Moss | PlantKind::Lichen => 0.14,
            _ => 0.35,
        };
        if branches.len() < 256 {
            branches.push(WindBranch {
                parent: -1,
                level: 0,
                role,
                pivot: base_p,
                tip: tip_p,
                radius: 0.015,
                stiffness: stiff,
                damping: species.damping,
                phase,
                drag: 1.2,
            });
        }
        let assigned_bi = bi.min(branches.len().saturating_sub(1));
        let br = branches[assigned_bi];
        let (axis, len) = br.axis_and_length();
        let len = len.max(0.05);
        for &ci in &island {
            let p = mesh.corners[ci as usize].place;
            let rel = sub(p, br.pivot);
            let along = (dot(rel, axis) / len).clamp(0.0, 1.0);
            let h_flex = ((p[2] - anchor_z).abs() / z_span).clamp(0.0, 1.0);
            wind_corners[ci as usize] = WindCorner {
                branch_id: assigned_bi as u16,
                level: if along > 0.55 { 3 } else { 0 },
                role,
                branch_along: along,
                stiffness: stiff,
                leaf_flutter: (along * along).clamp(0.0, 1.0),
                phase,
                trunk_flex: h_flex,
                pivot: br.pivot,
            };
        }
    }

    if branches.is_empty() {
        branches.push(WindBranch {
            parent: -1,
            level: 0,
            role,
            pivot: [root_center[0], root_center[1], anchor_z],
            tip: [root_center[0], root_center[1], tip_z],
            radius: 0.02,
            stiffness: 0.25,
            damping: species.damping,
            phase: 0.0,
            drag: 1.0,
        });
    }

    Foliage {
        species: species.clone(),
        branches,
        corners: wind_corners,
        middle: None,
        voxels: None,
        impostor: None,
    }
}

fn point_segment_t_dist2(p: Vec3, a: Vec3, b: Vec3) -> (f32, f32) {
    let ab = sub(b, a);
    let len2 = dot(ab, ab);
    if len2 < 1e-10 {
        let d = sub(p, a);
        return (0.0, dot(d, d));
    }
    let t = (dot(sub(p, a), ab) / len2).clamp(0.0, 1.0);
    let q = add(a, scale(ab, t));
    let d = sub(p, q);
    (t, dot(d, d))
}

/// Evaluates alpha coverage and linear colour of a material at `uv`.
fn sample_material_linear(
    mesh: &Mesh,
    material_idx: u32,
    uv: [f32; 2],
    vertex_colour: [f32; 4],
) -> ([f32; 3], f32, f32) {
    let Some(mat) = mesh.materials.get(material_idx as usize) else {
        return ([vertex_colour[0], vertex_colour[1], vertex_colour[2]], 1.0, 0.7);
    };
    let mut rgb = [
        mat.colour[0] * vertex_colour[0],
        mat.colour[1] * vertex_colour[1],
        mat.colour[2] * vertex_colour[2],
    ];
    let mut alpha = mat.colour[3] * vertex_colour[3];
    if let Some(paint) = mat.colour_picture
        && let Some(pic) = mesh.pictures.get(paint.picture as usize)
    {
        let px = sample_picture_rgba(pic, paint.beyond, uv);
        rgb[0] *= srgb_to_linear(px[0]);
        rgb[1] *= srgb_to_linear(px[1]);
        rgb[2] *= srgb_to_linear(px[2]);
        alpha *= px[3];
    }
    (rgb, alpha, mat.rough)
}

fn sample_picture_rgba(pic: &Picture, beyond: [Beyond; 2], uv: [f32; 2]) -> [f32; 4] {
    let w = pic.size[0].max(1) as i64;
    let h = pic.size[1].max(1) as i64;
    let wrap = |coord: f32, size: i64, mode: Beyond| -> usize {
        let i = (coord * size as f32).floor() as i64;
        let clamped = match mode {
            Beyond::Repeat => i.rem_euclid(size),
            Beyond::Hold => i.clamp(0, size - 1),
            Beyond::Mirror => {
                let m = i.rem_euclid(2 * size);
                if m < size { m } else { 2 * size - 1 - m }
            }
        };
        clamped as usize
    };
    let x = wrap(uv[0], w, beyond[0]);
    let y = wrap(uv[1], h, beyond[1]);
    let idx = (y * w as usize + x) * 4;
    if idx + 3 < pic.pixels.len() {
        [
            pic.pixels[idx] as f32 / 255.0,
            pic.pixels[idx + 1] as f32 / 255.0,
            pic.pixels[idx + 2] as f32 / 255.0,
            pic.pixels[idx + 3] as f32 / 255.0,
        ]
    } else {
        [1.0; 4]
    }
}

#[inline]
fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb_u8(c: f32) -> u8 {
    let c = c.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Estimates average alpha coverage factor of a `MASK` triangle via 7-point stratified barycentric sampling.
fn triangle_alpha_coverage(mesh: &Mesh, tri: [u32; 3], material_idx: u32) -> f32 {
    let Some(mat) = mesh.materials.get(material_idx as usize) else {
        return 1.0;
    };
    let Some(cutoff) = mat.cut else {
        return 1.0;
    };
    const BARY: [[f32; 3]; 7] = [
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        [0.65, 0.175, 0.175],
        [0.175, 0.65, 0.175],
        [0.175, 0.175, 0.65],
        [0.45, 0.45, 0.10],
        [0.45, 0.10, 0.45],
        [0.10, 0.45, 0.45],
    ];
    let uvs = tri.map(|i| mesh.corners[i as usize].uv);
    let cols = tri.map(|i| mesh.corners[i as usize].colour);
    let mut hits = 0.0f32;
    for b in BARY {
        let uv = [
            b[0] * uvs[0][0] + b[1] * uvs[1][0] + b[2] * uvs[2][0],
            b[0] * uvs[0][1] + b[1] * uvs[1][1] + b[2] * uvs[2][1],
        ];
        let col = std::array::from_fn(|k| b[0] * cols[0][k] + b[1] * cols[1][k] + b[2] * cols[2][k]);
        let (_, alpha, _) = sample_material_linear(mesh, material_idx, uv, col);
        if alpha >= cutoff {
            hits += 1.0;
        }
    }
    hits / BARY.len() as f32
}

/// Computes total effective alpha-weighted surface area of a mesh's parts.
pub fn effective_surface_area(
    corners: &[Corner],
    triangles: &[[u32; 3]],
    parts: &[Part],
    source_mesh: &Mesh,
) -> f32 {
    let mut total = 0.0f32;
    for part in parts {
        let start = part.first as usize;
        let end = (start + part.count as usize).min(triangles.len());
        let mat_cut = source_mesh
            .materials
            .get(part.material as usize)
            .and_then(|m| m.cut);
        for &tri in &triangles[start..end] {
            let [a, b, c] = tri.map(|i| corners[i as usize].place);
            let area = 0.5 * dot(cross(sub(b, a), sub(c, a)), cross(sub(b, a), sub(c, a))).sqrt();
            if area <= 1e-10 {
                continue;
            }
            let cov = if mat_cut.is_some() {
                // Sample with source_mesh textures using the part's corners.
                let mut hits = 0.0f32;
                let uvs = tri.map(|i| corners[i as usize].uv);
                let cols = tri.map(|i| corners[i as usize].colour);
                let cut = mat_cut.unwrap();
                for (u, v) in [(0.333f32, 0.333f32), (0.6, 0.2), (0.2, 0.6), (0.2, 0.2)] {
                    let w = 1.0 - u - v;
                    let uv = [
                        w * uvs[0][0] + u * uvs[1][0] + v * uvs[2][0],
                        w * uvs[0][1] + u * uvs[1][1] + v * uvs[2][1],
                    ];
                    let col = std::array::from_fn(|k| w * cols[0][k] + u * cols[1][k] + v * cols[2][k]);
                    let (_, alpha, _) = sample_material_linear(source_mesh, part.material, uv, col);
                    if alpha >= cut {
                        hits += 1.0;
                    }
                }
                hits / 4.0
            } else {
                1.0
            };
            total += area * cov;
        }
    }
    total
}

/// Builds an area-preserving Middle LOD:
/// - Wood parts are simplified via `meshopt::simplify` keeping trunk/bough silhouette.
/// - Foliage parts keep the largest, highest-coverage twig cards (~`ratio` of cards) and gently
///   expand each kept card around its centroid so total alpha-weighted crown area stays ~1.0x
///   (zero thinning out, zero darkening!).
fn build_middle_lod(mesh: &Mesh, foliage: &Foliage, ratio: f32) -> MiddleLod {
    let mut out_corners: Vec<Corner> = Vec::new();
    let mut out_wind: Vec<WindCorner> = Vec::new();
    let mut out_tris: Vec<[u32; 3]> = Vec::new();
    let mut out_parts: Vec<Part> = Vec::new();

    for part in &mesh.parts {
        if part.count == 0 {
            continue;
        }
        let start = part.first as usize;
        let end = (start + part.count as usize).min(mesh.triangles.len());
        let part_tris = &mesh.triangles[start..end];
        let is_fol = is_part_foliage(part, &mesh.materials, &foliage.species.foliage_materials);
        let first_out_tri = out_tris.len() as u32;

        if !is_fol {
            // Wood simplification with meshopt (preserving silhouette).
            let mut local_map: HashMap<u32, u32> = HashMap::new();
            let mut local_orig: Vec<u32> = Vec::new();
            let mut local_indices: Vec<u32> = Vec::with_capacity(part_tris.len() * 3);
            for &tri in part_tris {
                for ci in tri {
                    let li = *local_map.entry(ci).or_insert_with(|| {
                        let id = local_orig.len() as u32;
                        local_orig.push(ci);
                        id
                    });
                    local_indices.push(li);
                }
            }
            let positions: Vec<[f32; 3]> = local_orig
                .iter()
                .map(|&ci| mesh.corners[ci as usize].place)
                .collect();
            let adapter = meshopt::VertexDataAdapter::new(
                bytemuck::cast_slice(&positions),
                12,
                0,
            )
            .expect("valid f32x3 positions");
            let target_indices = (((local_indices.len() as f32 * ratio.max(0.25)) as usize) / 3 * 3)
                .max(12)
                .min(local_indices.len());
            let simplified = if local_indices.len() > 12 && target_indices < local_indices.len() {
                meshopt::simplify(
                    &local_indices,
                    &adapter,
                    target_indices,
                    0.08,
                    meshopt::SimplifyOptions::LockBorder,
                    None,
                )
            } else {
                Vec::new()
            };
            let chosen = if simplified.len() >= 3 { &simplified } else { &local_indices };
            let mut remap: HashMap<u32, u32> = HashMap::new();
            for chunk in chosen.chunks_exact(3) {
                let tri = std::array::from_fn(|k| {
                    let orig = local_orig[chunk[k] as usize];
                    *remap.entry(orig).or_insert_with(|| {
                        let id = out_corners.len() as u32;
                        out_corners.push(mesh.corners[orig as usize]);
                        out_wind.push(foliage.corners.get(orig as usize).copied().unwrap_or_default());
                        id
                    })
                });
                out_tris.push(tri);
            }
        } else {
            // Foliage: cluster connected twig cards, keep highest-area/coverage cards to hit ~ratio,
            // and scale each kept card smoothly around its centroid to preserve exact total projected area!
            let mut card_adj: HashMap<u32, Vec<usize>> = HashMap::new();
            for (ti, &tri) in part_tris.iter().enumerate() {
                for ci in tri {
                    card_adj.entry(ci).or_default().push(ti);
                }
            }
            let mut tri_vis = vec![false; part_tris.len()];
            struct CardCluster {
                tris: Vec<usize>,
                eff_area: f32,
                center: Vec3,
                priority: f32,
            }
            let mut cards: Vec<CardCluster> = Vec::new();
            for ti in 0..part_tris.len() {
                if tri_vis[ti] {
                    continue;
                }
                let mut stack = vec![ti];
                tri_vis[ti] = true;
                let mut tris = Vec::new();
                while let Some(cur) = stack.pop() {
                    tris.push(cur);
                    for ci in part_tris[cur] {
                        if let Some(nbs) = card_adj.get(&ci) {
                            for &nb in nbs {
                                if !tri_vis[nb] {
                                    tri_vis[nb] = true;
                                    stack.push(nb);
                                }
                            }
                        }
                    }
                }
                let mut area_sum = 0.0f32;
                let mut eff_sum = 0.0f32;
                let mut c_sum = [0.0f32; 3];
                for &t_idx in &tris {
                    let tri = part_tris[t_idx];
                    let [a, b, c] = tri.map(|i| mesh.corners[i as usize].place);
                    let cr = cross(sub(b, a), sub(c, a));
                    let a_tri = 0.5 * dot(cr, cr).sqrt();
                    let cov = triangle_alpha_coverage(mesh, tri, part.material);
                    let mid = scale(add(add(a, b), c), 1.0 / 3.0);
                    area_sum += a_tri;
                    eff_sum += a_tri * cov;
                    c_sum = add(c_sum, scale(mid, a_tri));
                }
                if area_sum > 1e-8 {
                    let center = scale(c_sum, 1.0 / area_sum);
                    // Blue-noise-like deterministic priority weighted by effective area and outer crown visibility.
                    let jitter = 0.65 + 0.7 * hash_unit(cards.len() as u32 ^ part.material.wrapping_mul(2654435761));
                    cards.push(CardCluster {
                        tris,
                        eff_area: eff_sum.max(area_sum * 0.15),
                        center,
                        priority: eff_sum * jitter,
                    });
                }
            }
            let total_eff: f32 = cards.iter().map(|c| c.eff_area).sum();
            let keep_count = ((cards.len() as f32 * ratio).ceil() as usize).clamp(1, cards.len().max(1));
            cards.sort_by(|a, b| b.priority.total_cmp(&a.priority));
            cards.truncate(keep_count);
            let kept_eff: f32 = cards.iter().map(|c| c.eff_area).sum();
            // Linear scale factor around each kept card's centroid to conserve exact projected crown area!
            let expand = if kept_eff > 1e-8 {
                (total_eff / kept_eff).sqrt().clamp(1.0, 1.75)
            } else {
                1.0
            };

            // From the middle step onward, the shading unit is the BOUGH: blend each foliage
            // corner's normal 80% toward its parent bough's smooth outward/upward dome normal so
            // stands of 100+ spruces read as calm velvety boughs instead of glittering twig cards!
            let crown_mid = [
                0.5 * (mesh.bounds[0][0] + mesh.bounds[1][0]),
                0.5 * (mesh.bounds[0][1] + mesh.bounds[1][1]),
                mesh.bounds[0][2] + 0.58 * (mesh.bounds[1][2] - mesh.bounds[0][2]),
            ];
            for card in cards {
                let mut local_remap: HashMap<u32, u32> = HashMap::new();
                for t_idx in card.tris {
                    let tri = part_tris[t_idx];
                    let mapped = std::array::from_fn(|k| {
                        let ci = tri[k];
                        *local_remap.entry(ci).or_insert_with(|| {
                            let mut c = mesh.corners[ci as usize];
                            // Scale around card centroid so coverage stays constant without shifting crown bounds.
                            c.place = add(card.center, scale(sub(c.place, card.center), expand));
                            let wc = foliage.corners.get(ci as usize).copied().unwrap_or_default();
                            let bough_ref = foliage
                                .branches
                                .get(usize::from(wc.branch_id))
                                .filter(|b| b.level >= 1)
                                .map_or(crown_mid, |b| scale(add(b.pivot, b.tip), 0.5));
                            let out_v = sub(c.place, bough_ref);
                            let dome_n = normalize([out_v[0], out_v[1], out_v[2] * 0.65 + 0.55]);
                            c.normal = normalize(add(scale(c.normal, 0.20), scale(dome_n, 0.80)));
                            let id = out_corners.len() as u32;
                            out_corners.push(c);
                            out_wind.push(wc);
                            id
                        })
                    });
                    out_tris.push(mapped);
                }
            }
        }

        let count = out_tris.len() as u32 - first_out_tri;
        if count > 0 {
            out_parts.push(Part {
                node: part.node.clone(),
                material: part.material,
                first: first_out_tri,
                count,
                cut: part.cut,
            });
        }
    }

    let near_area = effective_surface_area(&mesh.corners, &mesh.triangles, &mesh.parts, mesh);
    let mid_area = effective_surface_area(&out_corners, &out_tris, &out_parts, mesh);
    let area_ratio = if near_area > 1e-6 { mid_area / near_area } else { 1.0 };

    MiddleLod {
        corners: out_corners,
        triangles: out_tris,
        parts: out_parts,
        wind: out_wind,
        area_ratio,
    }
}

/// Builds a prefiltered anisotropic SGGX-style micro-voxel grid (`VoxelLod`) + half-res coarse mip.
///
/// Evaluates actual `MASK` cutout textures so silhouettes remain airy (zero blocky card cubes!),
/// computes 3-axis Beer-Lambert directional coverage, mean normal + SGGX normal spread,
/// sub-cell centroid offsets, interior crown AO, wind bindings, and calibrates `radius_scale`
/// against 6-direction orthographic silhouette coverage of the near model.
fn build_voxel_lod(mesh: &Mesh, foliage: &Foliage, max_dim: u32) -> VoxelLod {
    let lo = mesh.bounds[0];
    let hi = mesh.bounds[1];
    let size: Vec3 = std::array::from_fn(|a| (hi[a] - lo[a]).max(1e-3));
    let longest = size[0].max(size[1]).max(size[2]);
    let cell_size = longest / max_dim.max(4) as f32;
    let dims: [u32; 3] = std::array::from_fn(|a| ((size[a] / cell_size).ceil() as u32).clamp(2, max_dim));
    let cell_step: Vec3 = std::array::from_fn(|a| size[a] / dims[a] as f32);
    let face_area = [
        cell_step[1] * cell_step[2],
        cell_step[0] * cell_step[2],
        cell_step[0] * cell_step[1],
    ];

    #[derive(Default, Clone)]
    struct Accum {
        weight: f32,
        leaf_weight: f32,
        proj_area: [f32; 3],
        albedo: [f32; 3],
        rough: f32,
        normal_sum: [f32; 3],
        pos_sum: [f32; 3],
        trunk_flex: f32,
        branch_flex: f32,
        phase_sin: f32,
        phase_cos: f32,
    }

    let total_cells = (dims[0] * dims[1] * dims[2]) as usize;
    let mut grid: Vec<Accum> = vec![Accum::default(); total_cells];

    // Stratified sampling of every triangle (wood + alpha-tested MASK leaves).
    let sample_step = (cell_size * 0.35).max(0.015);
    for part in &mesh.parts {
        let is_fol = is_part_foliage(part, &mesh.materials, &foliage.species.foliage_materials);
        let cutoff = mesh
            .materials
            .get(part.material as usize)
            .and_then(|m| m.cut);
        let start = part.first as usize;
        let end = (start + part.count as usize).min(mesh.triangles.len());
        for &tri in &mesh.triangles[start..end] {
            let c0 = mesh.corners[tri[0] as usize];
            let c1 = mesh.corners[tri[1] as usize];
            let c2 = mesh.corners[tri[2] as usize];
            let w0 = foliage.corners.get(tri[0] as usize).copied().unwrap_or_default();
            let w1 = foliage.corners.get(tri[1] as usize).copied().unwrap_or_default();
            let w2 = foliage.corners.get(tri[2] as usize).copied().unwrap_or_default();

            let e1 = sub(c1.place, c0.place);
            let e2 = sub(c2.place, c0.place);
            let cr = cross(e1, e2);
            let area = 0.5 * dot(cr, cr).sqrt();
            if area <= 1e-10 {
                continue;
            }
            let face_n = scale(cr, 0.5 / area);
            let n_sub = ((area.sqrt() / sample_step).ceil() as usize).clamp(1, 10);
            let inv_n = 1.0 / n_sub as f32;
            let sample_area = area / (n_sub * n_sub) as f32;

            for iu in 0..n_sub {
                for iv in 0..(n_sub - iu) {
                    // Two sub-triangles per grid cell for uniform stratification.
                    let subs = if iu + iv + 1 < n_sub { 2 } else { 1 };
                    for sub_k in 0..subs {
                        let (u, v) = if sub_k == 0 {
                            ((iu as f32 + 1.0 / 3.0) * inv_n, (iv as f32 + 1.0 / 3.0) * inv_n)
                        } else {
                            ((iu as f32 + 2.0 / 3.0) * inv_n, (iv as f32 + 2.0 / 3.0) * inv_n)
                        };
                        let w = (1.0 - u - v).max(0.0);
                        let uv = [
                            w * c0.uv[0] + u * c1.uv[0] + v * c2.uv[0],
                            w * c0.uv[1] + u * c1.uv[1] + v * c2.uv[1],
                        ];
                        let vcol = std::array::from_fn(|k| {
                            w * c0.colour[k] + u * c1.colour[k] + v * c2.colour[k]
                        });
                        let (rgb, alpha, rough) =
                            sample_material_linear(mesh, part.material, uv, vcol);
                        if let Some(cut) = cutoff
                            && alpha < cut
                        {
                            continue;
                        }
                        let p: Vec3 = std::array::from_fn(|k| {
                            w * c0.place[k] + u * c1.place[k] + v * c2.place[k]
                        });
                        let mut n = std::array::from_fn(|k| {
                            w * c0.normal[k] + u * c1.normal[k] + v * c2.normal[k]
                        });
                        let nlen = dot(n, n).sqrt();
                        n = if nlen > 1e-6 { scale(n, 1.0 / nlen) } else { face_n };

                        let cx = (((p[0] - lo[0]) / cell_step[0]).floor() as i32)
                            .clamp(0, dims[0] as i32 - 1) as u32;
                        let cy = (((p[1] - lo[1]) / cell_step[1]).floor() as i32)
                            .clamp(0, dims[1] as i32 - 1) as u32;
                        let cz = (((p[2] - lo[2]) / cell_step[2]).floor() as i32)
                            .clamp(0, dims[2] as i32 - 1) as u32;
                        let idx = ((cz * dims[1] + cy) * dims[0] + cx) as usize;
                        let cell = &mut grid[idx];
                        cell.weight += sample_area;
                        if is_fol {
                            cell.leaf_weight += sample_area;
                        }
                        cell.proj_area[0] += sample_area * n[0].abs().max(0.18);
                        cell.proj_area[1] += sample_area * n[1].abs().max(0.18);
                        cell.proj_area[2] += sample_area * n[2].abs().max(0.18);
                        cell.albedo[0] += rgb[0] * sample_area;
                        cell.albedo[1] += rgb[1] * sample_area;
                        cell.albedo[2] += rgb[2] * sample_area;
                        cell.rough += rough * sample_area;
                        cell.normal_sum[0] += n[0] * sample_area;
                        cell.normal_sum[1] += n[1] * sample_area;
                        cell.normal_sum[2] += n[2] * sample_area;
                        cell.pos_sum[0] += p[0] * sample_area;
                        cell.pos_sum[1] += p[1] * sample_area;
                        cell.pos_sum[2] += p[2] * sample_area;
                        let tf = w * w0.trunk_flex + u * w1.trunk_flex + v * w2.trunk_flex;
                        let bf = w * w0.branch_along + u * w1.branch_along + v * w2.branch_along;
                        let ph = (w * w0.phase + u * w1.phase + v * w2.phase) * std::f32::consts::TAU;
                        cell.trunk_flex += tf * sample_area;
                        cell.branch_flex += bf * sample_area;
                        cell.phase_sin += ph.sin() * sample_area;
                        cell.phase_cos += ph.cos() * sample_area;
                    }
                }
            }
        }
    }

    // Build occupancy density field for fast interior crown AO.
    let density: Vec<f32> = grid
        .iter()
        .map(|c| {
            if c.weight <= 1e-8 {
                0.0
            } else {
                let avg_sigma = (1.0 - (-c.proj_area[0] / face_area[0]).exp()
                    + 1.0 - (-c.proj_area[1] / face_area[1]).exp()
                    + 1.0 - (-c.proj_area[2] / face_area[2]).exp())
                    / 3.0;
                avg_sigma.clamp(0.0, 1.0)
            }
        })
        .collect();

    let crown_mid = scale(add(lo, hi), 0.5);
    let mut voxels: Vec<FoliageVoxel> = Vec::new();
    for cz in 0..dims[2] {
        for cy in 0..dims[1] {
            for cx in 0..dims[0] {
                let idx = ((cz * dims[1] + cy) * dims[0] + cx) as usize;
                let cell = &grid[idx];
                if cell.weight <= 1e-7 {
                    continue;
                }
                let inv_w = 1.0 / cell.weight;
                let sx = (1.0 - (-cell.proj_area[0] / face_area[0]).exp()).clamp(0.02, 1.0);
                let sy = (1.0 - (-cell.proj_area[1] / face_area[1]).exp()).clamp(0.02, 1.0);
                let sz = (1.0 - (-cell.proj_area[2] / face_area[2]).exp()).clamp(0.02, 1.0);
                // Drop ultra-sparse dust cells (< 3% coverage on all axes).
                if sx.max(sy).max(sz) < 0.03 {
                    continue;
                }
                let leaf_share = (cell.leaf_weight * inv_w).clamp(0.0, 1.0);
                let kind_bits = if leaf_share < 0.15 {
                    0u32
                } else if leaf_share > 0.85 {
                    1u32
                } else {
                    2u32
                };
                let albedo = [
                    (cell.albedo[0] * inv_w).clamp(0.0, 1.0),
                    (cell.albedo[1] * inv_w).clamp(0.0, 1.0),
                    (cell.albedo[2] * inv_w).clamp(0.0, 1.0),
                ];
                let rough = (cell.rough * inv_w).clamp(0.05, 1.0);
                let centroid = scale(cell.pos_sum, inv_w);
                let cell_center = [
                    lo[0] + (cx as f32 + 0.5) * cell_step[0],
                    lo[1] + (cy as f32 + 0.5) * cell_step[1],
                    lo[2] + (cz as f32 + 0.5) * cell_step[2],
                ];
                let sub_off: [i8; 4] = [
                    (((centroid[0] - cell_center[0]) / (0.5 * cell_step[0])).clamp(-1.0, 1.0) * 127.0).round() as i8,
                    (((centroid[1] - cell_center[1]) / (0.5 * cell_step[1])).clamp(-1.0, 1.0) * 127.0).round() as i8,
                    (((centroid[2] - cell_center[2]) / (0.5 * cell_step[2])).clamp(-1.0, 1.0) * 127.0).round() as i8,
                    0,
                ];

                // SGGX-style normal: blend surface mean normal with outward crown normal for leafy cells
                // (two-sided leaves cancel opposite normals, leaving pure outward canopy lighting!).
                let raw_n = scale(cell.normal_sum, inv_w);
                let raw_len = dot(raw_n, raw_n).sqrt();
                let outward = normalize(sub(centroid, crown_mid));
                let mean_n = if raw_len > 0.15 {
                    normalize(add(scale(raw_n, 1.0), scale(outward, 0.35 * leaf_share)))
                } else {
                    outward
                };
                let spread = (1.0 - raw_len.clamp(0.0, 1.0)).max(0.35 * leaf_share).clamp(0.0, 1.0);
                let oct = fold_oct_i8(mean_n);
                let trans = (leaf_share * 0.55).clamp(0.0, 1.0);

                // Compute interior crown ambient occlusion via 6-axis + 8-diagonal short marches.
                let ao = compute_voxel_ao(&density, dims, [cx, cy, cz]);

                let tf = (cell.trunk_flex * inv_w).clamp(0.0, 1.0);
                let bf = (cell.branch_flex * inv_w).clamp(0.0, 1.0);
                let ph = cell.phase_sin.atan2(cell.phase_cos).rem_euclid(std::f32::consts::TAU)
                    / std::f32::consts::TAU;

                let albedo_rough = u32::from(quant_u8(albedo[0].sqrt()))
                    | (u32::from(quant_u8(albedo[1].sqrt())) << 8)
                    | (u32::from(quant_u8(albedo[2].sqrt())) << 16)
                    | (u32::from(quant_u8(rough)) << 24);
                let coverage_xyz_leaf = u32::from(quant_u8(sx))
                    | (u32::from(quant_u8(sy)) << 8)
                    | (u32::from(quant_u8(sz)) << 16)
                    | (u32::from(quant_u8(leaf_share)) << 24);
                let normal_spread = u32::from(oct[0] as u8)
                    | (u32::from(oct[1] as u8) << 8)
                    | (u32::from(quant_u8(spread)) << 16)
                    | (u32::from(quant_u8(trans)) << 24);
                let wind_meta = u32::from(quant_u8(tf))
                    | (u32::from(quant_u8(bf)) << 8)
                    | (u32::from(quant_u8(ph)) << 16)
                    | (kind_bits << 24);

                voxels.push(FoliageVoxel {
                    cell_packed: FoliageVoxel::pack_cell(cx, cy, cz, kind_bits),
                    coverage_xyz_leaf,
                    albedo_rough,
                    normal_spread,
                    wind_meta,
                    subcell_offset: sub_off,
                    radius_scale: 0.72,
                    ao,
                });
            }
        }
    }

    // Calibrate voxel projected silhouette area against the near mesh across X, Y, Z projections!
    let near_proj = measure_orthographic_coverage_mesh(mesh, 48);
    let mut best_scale = 0.72f32;
    let mut area_ratio = 1.0f32;
    if near_proj > 1e-5 && !voxels.is_empty() {
        let mut lo_s = 0.40f32;
        let mut hi_s = 1.35f32;
        for _ in 0..8 {
            let mid = 0.5 * (lo_s + hi_s);
            let v_proj = measure_orthographic_coverage_voxels(&voxels, mesh.bounds, dims, mid, 48);
            if v_proj < near_proj {
                lo_s = mid;
            } else {
                hi_s = mid;
            }
            best_scale = mid;
            area_ratio = v_proj / near_proj;
        }
        for v in &mut voxels {
            v.radius_scale = best_scale;
        }
    }

    // Build half-resolution coarse mip by 2x2x2 energy-conserving prefiltering.
    let coarse_dims = dims.map(|d| d.div_ceil(2).max(1));
    let coarse_voxels = downsample_voxels(&voxels, dims, coarse_dims);

    VoxelLod {
        bounds: mesh.bounds,
        dims,
        voxels,
        coarse_dims,
        coarse_voxels,
        area_ratio,
    }
}

fn compute_voxel_ao(density: &[f32], dims: [u32; 3], c: [u32; 3]) -> f32 {
    const DIRS: [[i32; 3]; 14] = [
        [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
        [1, 1, 1], [-1, 1, 1], [1, -1, 1], [-1, -1, 1],
        [1, 1, -1], [-1, 1, -1], [1, -1, -1], [-1, -1, -1],
    ];
    let mut open = 0.0f32;
    for d in DIRS {
        let mut trans = 1.0f32;
        for step in 1..=3 {
            let nx = c[0] as i32 + d[0] * step;
            let ny = c[1] as i32 + d[1] * step;
            let nz = c[2] as i32 + d[2] * step;
            if nx < 0 || ny < 0 || nz < 0 || nx >= dims[0] as i32 || ny >= dims[1] as i32 || nz >= dims[2] as i32 {
                break;
            }
            let idx = ((nz as u32 * dims[1] + ny as u32) * dims[0] + nx as u32) as usize;
            trans *= 1.0 - 0.55 * density[idx];
        }
        // Weight skyward rays slightly higher so canopy tops stay bright and undersides stay rich.
        let sky_w = if d[2] > 0 { 1.35 } else if d[2] < 0 { 0.65 } else { 1.0 };
        open += trans * sky_w;
    }
    (open / 14.0).clamp(0.18, 1.0)
}

fn downsample_voxels(fine: &[FoliageVoxel], fine_dims: [u32; 3], coarse_dims: [u32; 3]) -> Vec<FoliageVoxel> {
    let mut buckets: HashMap<[u32; 3], Vec<&FoliageVoxel>> = HashMap::new();
    for v in fine {
        let c = v.cell_coords();
        let k = [
            (c[0] / 2).min(coarse_dims[0] - 1),
            (c[1] / 2).min(coarse_dims[1] - 1),
            (c[2] / 2).min(coarse_dims[2] - 1),
        ];
        buckets.entry(k).or_default().push(v);
    }
    let _ = fine_dims;
    let mut out = Vec::with_capacity(buckets.len());
    for ([cx, cy, cz], group) in buckets {
        let n = group.len() as f32;
        let (mut sx, mut sy, mut sz, mut leaf) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut alb, mut rough, mut nrm, mut spread, mut trans, mut ao) =
            ([0.0f32; 3], 0.0f32, [0.0f32; 3], 0.0f32, 0.0f32, 0.0f32);
        let (mut tf, mut bf, mut ph_s, mut ph_c, mut r_scale) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for v in &group {
            let (cov, l) = v.coverage();
            let (a, r) = v.albedo_and_roughness();
            let (nv, sp, tr) = v.normal_and_spread();
            // Energy-conserving coverage blend across 2x2x2 sub-voxels (average 4 front faces).
            sx += cov[0];
            sy += cov[1];
            sz += cov[2];
            leaf += l;
            for k in 0..3 {
                alb[k] += a[k];
                nrm[k] += nv[k];
            }
            rough += r;
            spread += sp;
            trans += tr;
            ao += v.ao;
            tf += (v.wind_meta & 0xFF) as f32 / 255.0;
            bf += ((v.wind_meta >> 8) & 0xFF) as f32 / 255.0;
            let ph = ((v.wind_meta >> 16) & 0xFF) as f32 / 255.0 * std::f32::consts::TAU;
            ph_s += ph.sin();
            ph_c += ph.cos();
            r_scale += v.radius_scale;
        }
        // Optical density over a 2x2 front cross-section: 1 - (1 - avg)^2 clamped cleanly.
        let combine = |sum: f32| (1.0 - (1.0 - (sum / 4.0).clamp(0.0, 0.99)).powi(2)).clamp(0.04, 1.0);
        let sx = combine(sx);
        let sy = combine(sy);
        let sz = combine(sz);
        let leaf = (leaf / n).clamp(0.0, 1.0);
        let kind_bits = if leaf < 0.15 { 0 } else if leaf > 0.85 { 1 } else { 2 };
        let mean_n = normalize(nrm);
        let oct = fold_oct_i8(mean_n);
        let ph = ph_s.atan2(ph_c).rem_euclid(std::f32::consts::TAU) / std::f32::consts::TAU;
        out.push(FoliageVoxel {
            cell_packed: FoliageVoxel::pack_cell(cx, cy, cz, kind_bits),
            coverage_xyz_leaf: u32::from(quant_u8(sx))
                | (u32::from(quant_u8(sy)) << 8)
                | (u32::from(quant_u8(sz)) << 16)
                | (u32::from(quant_u8(leaf)) << 24),
            albedo_rough: u32::from(quant_u8((alb[0] / n).clamp(0.0, 1.0).sqrt()))
                | (u32::from(quant_u8((alb[1] / n).clamp(0.0, 1.0).sqrt())) << 8)
                | (u32::from(quant_u8((alb[2] / n).clamp(0.0, 1.0).sqrt())) << 16)
                | (u32::from(quant_u8(rough / n)) << 24),
            normal_spread: u32::from(oct[0] as u8)
                | (u32::from(oct[1] as u8) << 8)
                | (u32::from(quant_u8((spread / n).max(0.25))) << 16)
                | (u32::from(quant_u8(trans / n)) << 24),
            wind_meta: u32::from(quant_u8(tf / n))
                | (u32::from(quant_u8(bf / n)) << 8)
                | (u32::from(quant_u8(ph)) << 16)
                | (kind_bits << 24),
            subcell_offset: [0; 4],
            radius_scale: r_scale / n,
            ao: (ao / n).clamp(0.18, 1.0),
        });
    }
    out.sort_by_key(|v| v.cell_packed);
    out
}

/// Measures average orthographic silhouette coverage (fraction of bounding square covered) across
/// X, Y, and Z views for the near mesh (evaluating `MASK` alpha cutouts!).
pub fn measure_orthographic_coverage_mesh(mesh: &Mesh, res: usize) -> f32 {
    let lo = mesh.bounds[0];
    let hi = mesh.bounds[1];
    let mid = scale(add(lo, hi), 0.5);
    let span = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(hi[2] - lo[2]).max(1e-3);
    let half = 0.5 * span;

    let mut total_cov = 0.0f32;
    for axis in 0..3 {
        let (ax_u, ax_v) = match axis {
            0 => (1, 2),
            1 => (0, 2),
            _ => (0, 1),
        };
        let mut hit = vec![false; res * res];
        for part in &mesh.parts {
            let cut = mesh.materials.get(part.material as usize).and_then(|m| m.cut);
            let start = part.first as usize;
            let end = (start + part.count as usize).min(mesh.triangles.len());
            for &tri in &mesh.triangles[start..end] {
                let cs = tri.map(|i| mesh.corners[i as usize]);
                let p2: [[f32; 2]; 3] = cs.map(|c| {
                    [
                        ((c.place[ax_u] - mid[ax_u]) / half * 0.5 + 0.5) * res as f32,
                        ((c.place[ax_v] - mid[ax_v]) / half * 0.5 + 0.5) * res as f32,
                    ]
                });
                let min_x = p2[0][0].min(p2[1][0]).min(p2[2][0]).floor().max(0.0) as usize;
                let max_x = p2[0][0].max(p2[1][0]).max(p2[2][0]).ceil().min(res as f32 - 1.0) as usize;
                let min_y = p2[0][1].min(p2[1][1]).min(p2[2][1]).floor().max(0.0) as usize;
                let max_y = p2[0][1].max(p2[1][1]).max(p2[2][1]).ceil().min(res as f32 - 1.0) as usize;
                let denom = (p2[1][1] - p2[2][1]) * (p2[0][0] - p2[2][0])
                    + (p2[2][0] - p2[1][0]) * (p2[0][1] - p2[2][1]);
                if denom.abs() < 1e-8 {
                    continue;
                }
                let inv_d = 1.0 / denom;
                for y in min_y..=max_y {
                    for x in min_x..=max_x {
                        let px = x as f32 + 0.5;
                        let py = y as f32 + 0.5;
                        let b0 = ((p2[1][1] - p2[2][1]) * (px - p2[2][0])
                            + (p2[2][0] - p2[1][0]) * (py - p2[2][1]))
                            * inv_d;
                        let b1 = ((p2[2][1] - p2[0][1]) * (px - p2[2][0])
                            + (p2[0][0] - p2[2][0]) * (py - p2[2][1]))
                            * inv_d;
                        let b2 = 1.0 - b0 - b1;
                        if b0 < 0.0 || b1 < 0.0 || b2 < 0.0 {
                            continue;
                        }
                        if hit[y * res + x] {
                            continue;
                        }
                        if let Some(cutoff) = cut {
                            let uv = [
                                b0 * cs[0].uv[0] + b1 * cs[1].uv[0] + b2 * cs[2].uv[0],
                                b0 * cs[0].uv[1] + b1 * cs[1].uv[1] + b2 * cs[2].uv[1],
                            ];
                            let col = std::array::from_fn(|k| {
                                b0 * cs[0].colour[k] + b1 * cs[1].colour[k] + b2 * cs[2].colour[k]
                            });
                            let (_, alpha, _) = sample_material_linear(mesh, part.material, uv, col);
                            if alpha < cutoff {
                                continue;
                            }
                        }
                        hit[y * res + x] = true;
                    }
                }
            }
        }
        let covered = hit.iter().filter(|&&h| h).count() as f32;
        total_cov += covered / (res * res) as f32;
    }
    total_cov / 3.0
}

/// Measures average orthographic silhouette coverage of the voxel cloud across X, Y, Z views.
pub fn measure_orthographic_coverage_voxels(
    voxels: &[FoliageVoxel],
    bounds: [Vec3; 2],
    dims: [u32; 3],
    radius_scale: f32,
    res: usize,
) -> f32 {
    let lo = bounds[0];
    let hi = bounds[1];
    let mid = scale(add(lo, hi), 0.5);
    let span = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(hi[2] - lo[2]).max(1e-3);
    let half = 0.5 * span;
    let step: Vec3 = std::array::from_fn(|a| (hi[a] - lo[a]).max(1e-3) / dims[a].max(1) as f32);
    let voxel_r = step[0].max(step[1]).max(step[2]) * radius_scale;

    let mut total_cov = 0.0f32;
    for axis in 0..3 {
        let (ax_u, ax_v) = match axis {
            0 => (1, 2),
            1 => (0, 2),
            _ => (0, 1),
        };
        let mut trans = vec![1.0f32; res * res];
        for v in voxels {
            let p = v.local_center(bounds, dims);
            let (cov, _) = v.coverage();
            let sigma = cov[axis];
            let cx = ((p[ax_u] - mid[ax_u]) / half * 0.5 + 0.5) * res as f32;
            let cy = ((p[ax_v] - mid[ax_v]) / half * 0.5 + 0.5) * res as f32;
            let r_px = (voxel_r / span) * res as f32;
            let min_x = (cx - r_px).floor().max(0.0) as usize;
            let max_x = (cx + r_px).ceil().min(res as f32 - 1.0) as usize;
            let min_y = (cy - r_px).floor().max(0.0) as usize;
            let max_y = (cy + r_px).ceil().min(res as f32 - 1.0) as usize;
            let r2 = (r_px * r_px).max(0.25);
            for y in min_y..=max_y {
                for x in min_x..=max_x {
                    let dx = x as f32 + 0.5 - cx;
                    let dy = y as f32 + 0.5 - cy;
                    let d2 = dx * dx + dy * dy;
                    if d2 <= r2 {
                        let falloff = (1.0 - d2 / r2).sqrt();
                        let alpha = (sigma * falloff * 1.15).clamp(0.0, 1.0);
                        trans[y * res + x] *= 1.0 - alpha;
                    }
                }
            }
        }
        let covered: f32 = trans.iter().map(|&t| 1.0 - t).sum();
        total_cov += covered / (res * res) as f32;
    }
    total_cov / 3.0
}

/// Maps octahedral grid UV in `[-1, 1]^2` to a unit view direction (upper hemisphere if `hemisphere == true`).
pub fn oct_to_dir(u: f32, v: f32, hemisphere: bool) -> Vec3 {
    if hemisphere {
        // Hemi-octahedral mapping (Cigolle et al. 2014) — wastes zero texels on under-ground views.
        let x = 0.5 * (u + v);
        let y = 0.5 * (u - v);
        let z = (1.0 - x.abs() - y.abs()).max(0.0);
        normalize([x, y, z])
    } else {
        let mut x = u;
        let mut y = v;
        let z = 1.0 - x.abs() - y.abs();
        if z < 0.0 {
            let ox = x;
            x = (1.0 - y.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
            y = (1.0 - ox.abs()) * if y >= 0.0 { 1.0 } else { -1.0 };
        }
        normalize([x, y, z])
    }
}

/// Software-rasterizes an `N x N` octahedral impostor atlas (sRGB albedo + coverage alpha,
/// world-space normal + normalized depth) for apples-to-apples comparison against [`VoxelLod`].
fn build_impostor_lod(mesh: &Mesh, grid: u32, tile_size: u32, hemisphere: bool) -> ImpostorLod {
    let center = scale(add(mesh.bounds[0], mesh.bounds[1]), 0.5);
    let mut radius = 0.0f32;
    for c in &mesh.corners {
        let d = sub(c.place, center);
        radius = radius.max(dot(d, d).sqrt());
    }
    radius = radius.max(1e-3);

    let atlas_side = (grid * tile_size) as usize;
    let tiles: Vec<(u32, u32)> = (0..grid)
        .flat_map(|gy| (0..grid).map(move |gx| (gx, gy)))
        .collect();

    let rendered: Vec<(u32, u32, Vec<u8>, Vec<u8>)> = tiles
        .into_par_iter()
        .map(|(gx, gy)| {
            let u = if grid > 1 { gx as f32 / (grid - 1) as f32 * 2.0 - 1.0 } else { 0.0 };
            let v = if grid > 1 { gy as f32 / (grid - 1) as f32 * 2.0 - 1.0 } else { 0.0 };
            let dir = oct_to_dir(u, v, hemisphere);
            let up_hint = if dir[2].abs() < 0.99 { [0.0, 0.0, 1.0] } else { [0.0, 1.0, 0.0] };
            let right = normalize(cross(up_hint, dir));
            let up = cross(dir, right);

            let ts = tile_size as usize;
            let mut depth = vec![f32::NEG_INFINITY; ts * ts];
            let mut aa = vec![0u8; ts * ts * 4];
            let mut nd = vec![0u8; ts * ts * 4];

            for part in &mesh.parts {
                let cut = mesh.materials.get(part.material as usize).and_then(|m| m.cut);
                let start = part.first as usize;
                let end = (start + part.count as usize).min(mesh.triangles.len());
                for &tri in &mesh.triangles[start..end] {
                    let cs = tri.map(|i| mesh.corners[i as usize]);
                    let proj: [[f32; 3]; 3] = cs.map(|c| {
                        let rel = sub(c.place, center);
                        [
                            (dot(rel, right) / radius * 0.5 + 0.5) * ts as f32,
                            (0.5 - dot(rel, up) / radius * 0.5) * ts as f32,
                            dot(rel, dir) / radius,
                        ]
                    });
                    let min_x = proj[0][0].min(proj[1][0]).min(proj[2][0]).floor().max(0.0) as usize;
                    let max_x = proj[0][0].max(proj[1][0]).max(proj[2][0]).ceil().min(ts as f32 - 1.0) as usize;
                    let min_y = proj[0][1].min(proj[1][1]).min(proj[2][1]).floor().max(0.0) as usize;
                    let max_y = proj[0][1].max(proj[1][1]).max(proj[2][1]).ceil().min(ts as f32 - 1.0) as usize;
                    let denom = (proj[1][1] - proj[2][1]) * (proj[0][0] - proj[2][0])
                        + (proj[2][0] - proj[1][0]) * (proj[0][1] - proj[2][1]);
                    if denom.abs() < 1e-8 {
                        continue;
                    }
                    let inv_d = 1.0 / denom;
                    for y in min_y..=max_y {
                        for x in min_x..=max_x {
                            let px = x as f32 + 0.5;
                            let py = y as f32 + 0.5;
                            let b0 = ((proj[1][1] - proj[2][1]) * (px - proj[2][0])
                                + (proj[2][0] - proj[1][0]) * (py - proj[2][1]))
                                * inv_d;
                            let b1 = ((proj[2][1] - proj[0][1]) * (px - proj[2][0])
                                + (proj[0][0] - proj[2][0]) * (py - proj[2][1]))
                                * inv_d;
                            let b2 = 1.0 - b0 - b1;
                            if b0 < 0.0 || b1 < 0.0 || b2 < 0.0 {
                                continue;
                            }
                            let z = b0 * proj[0][2] + b1 * proj[1][2] + b2 * proj[2][2];
                            let idx = y * ts + x;
                            if z <= depth[idx] {
                                continue;
                            }
                            let uv = [
                                b0 * cs[0].uv[0] + b1 * cs[1].uv[0] + b2 * cs[2].uv[0],
                                b0 * cs[0].uv[1] + b1 * cs[1].uv[1] + b2 * cs[2].uv[1],
                            ];
                            let vcol = std::array::from_fn(|k| {
                                b0 * cs[0].colour[k] + b1 * cs[1].colour[k] + b2 * cs[2].colour[k]
                            });
                            let (rgb, alpha, _) = sample_material_linear(mesh, part.material, uv, vcol);
                            if let Some(cutoff) = cut
                                && alpha < cutoff
                            {
                                continue;
                            }
                            depth[idx] = z;
                            let mut n = normalize(std::array::from_fn(|k| {
                                b0 * cs[0].normal[k] + b1 * cs[1].normal[k] + b2 * cs[2].normal[k]
                            }));
                            if dot(n, dir) < 0.0 {
                                n = scale(n, -1.0);
                            }
                            let o = idx * 4;
                            aa[o] = linear_to_srgb_u8(rgb[0]);
                            aa[o + 1] = linear_to_srgb_u8(rgb[1]);
                            aa[o + 2] = linear_to_srgb_u8(rgb[2]);
                            aa[o + 3] = 255;
                            nd[o] = quant_u8(n[0] * 0.5 + 0.5);
                            nd[o + 1] = quant_u8(n[1] * 0.5 + 0.5);
                            nd[o + 2] = quant_u8(n[2] * 0.5 + 0.5);
                            nd[o + 3] = quant_u8(z * 0.5 + 0.5);
                        }
                    }
                }
            }
            (gx, gy, aa, nd)
        })
        .collect();

    let mut albedo_alpha = vec![0u8; atlas_side * atlas_side * 4];
    let mut normal_depth = vec![0u8; atlas_side * atlas_side * 4];
    let ts = tile_size as usize;
    for (gx, gy, aa, nd) in rendered {
        let ox = gx as usize * ts;
        let oy = gy as usize * ts;
        for y in 0..ts {
            let dst_row = ((oy + y) * atlas_side + ox) * 4;
            let src_row = y * ts * 4;
            albedo_alpha[dst_row..dst_row + ts * 4].copy_from_slice(&aa[src_row..src_row + ts * 4]);
            normal_depth[dst_row..dst_row + ts * 4].copy_from_slice(&nd[src_row..src_row + ts * 4]);
        }
    }

    ImpostorLod {
        grid,
        tile_size,
        center,
        radius,
        hemisphere,
        albedo_alpha,
        normal_depth,
    }
}
