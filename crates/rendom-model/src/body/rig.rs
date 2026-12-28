//! Skeleton construction, anatomical SDF-guided skinning weights, separate star-free
//! anatomical parts (eyeballs with slit-pupil UV, closed curved whiskers), and bend tests.

use super::sdf::BodyField;
use super::spec::{ResolvedBody, ResolvedEye, ResolvedWhisker};
use rendom_core::math::{Turn, Vec3, add, cross, dot, normalize, scale, sub};
use rendom_mesh::{
    BoneNode, Corner, Joint, Material, Mesh, Part, Skeleton, SkinMode, SkinWeight,
};
use std::collections::HashMap;

fn pos_key(p: Vec3) -> [u32; 3] {
    p.map(|v| if v == 0.0 { 0 } else { v.to_bits() })
}

/// Build the rest-pose [`Skeleton`] (identity joint rotations, exact inverse bind matrices)
/// and compute clean, normalized (`sum == 1.0`) anatomical skinning weights for every corner.
///
/// Corners sharing the same 3D position (e.g. along UV seams) receive bit-identical weights
/// so seams never split during animation.
pub fn attach_skeleton(
    mesh: &mut Mesh,
    body: &ResolvedBody,
    field: &BodyField,
    rigid_part_bones: &[(usize, usize)], // (part_index, bone_index)
) {
    let n_joints = body.joints.len();
    let mut nodes = Vec::with_capacity(n_joints);
    let mut joints = Vec::with_capacity(n_joints);

    for (i, j) in body.joints.iter().enumerate() {
        let translation = match j.parent {
            Some(p) => sub(j.at, body.joints[p].at),
            None => j.at,
        };
        nodes.push(BoneNode {
            name: j.name.clone(),
            parent: j.parent.map(|p| p as u32),
            translation,
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
            matrix: None,
        });
        joints.push(Joint {
            name: j.name.clone(),
            node: i as u32,
            inverse_bind: [
                [1.0, 0.0, 0.0, -j.at[0]],
                [0.0, 1.0, 0.0, -j.at[1]],
                [0.0, 0.0, 1.0, -j.at[2]],
            ],
        });
    }

    // Identify which corners belong to rigid parts (eyes, whiskers) vs the deformable skin.
    let mut rigid_corner_bone: Vec<Option<usize>> = vec![None; mesh.corners.len()];
    for &(part_idx, bone_idx) in rigid_part_bones {
        if let Some(part) = mesh.parts.get(part_idx) {
            let start = part.first as usize;
            let end = (start + part.count as usize).min(mesh.triangles.len());
            for tri in &mesh.triangles[start..end] {
                for &ci in tri {
                    rigid_corner_bone[ci as usize] = Some(bone_idx);
                }
            }
        }
    }

    // Weld deformable skin corners by exact 3D position so UV seam duplicates share one graph node.
    let mut key_to_unique: HashMap<[u32; 3], usize> = HashMap::new();
    let mut corner_to_unique: Vec<Option<usize>> = vec![None; mesh.corners.len()];
    let mut unique_pos: Vec<Vec3> = Vec::new();
    for (ci, c) in mesh.corners.iter().enumerate() {
        if rigid_corner_bone[ci].is_some() {
            continue;
        }
        let k = pos_key(c.place);
        let u = *key_to_unique.entry(k).or_insert_with(|| {
            let id = unique_pos.len();
            unique_pos.push(c.place);
            id
        });
        corner_to_unique[ci] = Some(u);
    }

    let nu = unique_pos.len();
    // Build adjacency list on welded skin vertices for geodesic Laplacian smoothing.
    let mut adj: Vec<Vec<(usize, f32)>> = vec![Vec::new(); nu];
    for tri in &mesh.triangles {
        let u: [Option<usize>; 3] = tri.map(|i| corner_to_unique[i as usize]);
        let [Some(a), Some(b), Some(c)] = u else {
            continue;
        };
        for (p, q) in [(a, b), (b, c), (c, a)] {
            if p != q {
                let d = sub(unique_pos[p], unique_pos[q]);
                let w = 1.0 / dot(d, d).sqrt().max(1e-4);
                adj[p].push((q, w));
                adj[q].push((p, w));
            }
        }
    }

    // Precompute bone segments (parent.at -> joint.at) and child list for distance fallback.
    let mut bone_segments: Vec<(Vec3, Vec3, f32, i8)> = Vec::with_capacity(n_joints);
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n_joints];
    for (i, j) in body.joints.iter().enumerate() {
        if let Some(p) = j.parent {
            children[p].push(i);
        }
    }
    for (i, j) in body.joints.iter().enumerate() {
        // Bone i controls the segment from j.at to the mean of its children (or j.at if leaf).
        let end = if children[i].is_empty() {
            j.at
        } else {
            let mut sum = [0.0f32; 3];
            for &ch in &children[i] {
                sum = add(sum, body.joints[ch].at);
            }
            scale(sum, 1.0 / children[i].len() as f32)
        };
        let falloff = j.radius.max(0.018);
        bone_segments.push((j.at, end, falloff, j.side));
    }

    // Step 1: Initial anatomical weights from per-bone sub-SDF + segment distance tie-breaker.
    // A vertex on the left elbow has d_sdf[elbow_L] ~= 0 while d_sdf[chest] > 0 -> zero cross-bleed!
    use rayon::prelude::*;
    let mut weights_dense: Vec<Vec<f32>> = unique_pos
        .par_iter()
        .map(|&p| {
            let sdf_dists = field.eval_per_bone(p);
            let mut scores = vec![0.0f32; n_joints];
            let mut min_eff = f32::MAX;
            let mut eff_dists = vec![f32::MAX; n_joints];
            for bi in 0..n_joints {
                let (seg_a, seg_b, falloff, side) = bone_segments[bi];
                // Hard midline guard: left bones do not grab vertices clearly on the right side.
                if (side > 0 && p[0] < -0.008) || (side < 0 && p[0] > 0.008) {
                    continue;
                }
                let seg_d = point_segment_dist(p, seg_a, seg_b);
                let sdf_d = sdf_dists[bi];
                let eff = if sdf_d < 1e10 {
                    // Combine exact volume ownership (negative/zero inside bone's own volumes) with bone axis proximity.
                    sdf_d.max(0.0) + 0.35 * seg_d
                } else {
                    // Leaf or helper bone with no own additive primitive: use segment distance with slight penalty.
                    seg_d + 0.012
                };
                // Normalize by local bone scale so tiny ear/paw bones compete fairly with large torso bones.
                let scaled = eff / falloff.max(0.015);
                eff_dists[bi] = scaled;
                if scaled < min_eff {
                    min_eff = scaled;
                }
            }
            let mut total = 0.0f32;
            for bi in 0..n_joints {
                if eff_dists[bi] < 1e10 {
                    let delta = (eff_dists[bi] - min_eff).max(0.0);
                    let w = (-delta * 3.8).exp();
                    if w > 1e-4 {
                        scores[bi] = w;
                        total += w;
                    }
                }
            }
            if total > 1e-12 {
                for s in &mut scores {
                    *s /= total;
                }
            } else {
                scores[0] = 1.0;
            }
            scores
        })
        .collect();

    // Step 2: Geodesic Laplacian smoothing along connected skin edges ONLY.
    // Smooths joint creases naturally without ever leaking across 3D air gaps (inner thighs, armpits).
    let mut next_dense = weights_dense.clone();
    for _iter in 0..8 {
        for vi in 0..nu {
            if adj[vi].is_empty() {
                continue;
            }
            let mut w_sum = 0.0f32;
            for &(_, ew) in &adj[vi] {
                w_sum += ew;
            }
            if w_sum <= 1e-12 {
                continue;
            }
            let blend = 0.45f32;
            let row = &mut next_dense[vi];
            for bi in 0..n_joints {
                let mut nb = 0.0f32;
                for &(ni, ew) in &adj[vi] {
                    nb += weights_dense[ni][bi] * ew;
                }
                row[bi] = weights_dense[vi][bi] * (1.0 - blend) + (nb / w_sum) * blend;
            }
            // Enforce strict symmetry side guard after smoothing.
            let x = unique_pos[vi][0];
            if x > 0.008 {
                for bi in 0..n_joints {
                    if body.joints[bi].side < 0 {
                        row[bi] = 0.0;
                    }
                }
            } else if x < -0.008 {
                for bi in 0..n_joints {
                    if body.joints[bi].side > 0 {
                        row[bi] = 0.0;
                    }
                }
            }
        }
        std::mem::swap(&mut weights_dense, &mut next_dense);
    }

    // Step 3: Top-4 pruning & exact normalization per unique skin vertex.
    let unique_skin: Vec<SkinWeight> = weights_dense
        .iter()
        .map(|row| top4_normalized(row))
        .collect();

    // Assemble per-corner weights & rest pose matching `mesh.corners`.
    let mut weights = Vec::with_capacity(mesh.corners.len());
    let mut rest_places = Vec::with_capacity(mesh.corners.len());
    let mut rest_normals = Vec::with_capacity(mesh.corners.len());
    for (ci, c) in mesh.corners.iter().enumerate() {
        rest_places.push(c.place);
        rest_normals.push(c.normal);
        if let Some(bone) = rigid_corner_bone[ci] {
            weights.push(SkinWeight {
                joints: [bone as u16, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
        } else if let Some(u) = corner_to_unique[ci] {
            weights.push(unique_skin[u]);
        } else {
            weights.push(SkinWeight {
                joints: [0, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
        }
    }

    mesh.skeleton = Some(Skeleton {
        nodes,
        joints,
        rest_places,
        rest_normals,
        weights,
        clips: Vec::new(),
        skin_mode: SkinMode::Dual,
    });
}

fn top4_normalized(row: &[f32]) -> SkinWeight {
    let mut pairs: Vec<(usize, f32)> = row
        .iter()
        .enumerate()
        .filter(|&(_, &w)| w > 1e-6 && w.is_finite())
        .map(|(i, &w)| (i, w))
        .collect();
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    pairs.truncate(4);
    let sum: f32 = pairs.iter().map(|(_, w)| *w).sum();
    if pairs.is_empty() || sum <= 1e-12 {
        return SkinWeight {
            joints: [0, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        };
    }
    let mut joints = [0u16; 4];
    let mut weights = [0.0f32; 4];
    for (k, &(ji, w)) in pairs.iter().enumerate() {
        joints[k] = ji as u16;
        weights[k] = w / sum;
    }
    // Guarantee exact floating-point sum == 1.0 on largest influence.
    let actual: f32 = weights.iter().sum();
    weights[0] += 1.0 - actual;
    SkinWeight { joints, weights }
}

fn point_segment_dist(p: Vec3, a: Vec3, b: Vec3) -> f32 {
    let ab = sub(b, a);
    let len2 = dot(ab, ab);
    if len2 < 1e-12 {
        let d = sub(p, a);
        return dot(d, d).sqrt();
    }
    let t = (dot(sub(p, a), ab) / len2).clamp(0.0, 1.0);
    let q = [a[0] + ab[0] * t, a[1] + ab[1] * t, a[2] + ab[2] * t];
    let d = sub(p, q);
    dot(d, d).sqrt()
}

/// Append star-free separate anatomical parts (quad-sphere eyeballs, optional concentric almond
/// eyelid rings, and closed curved whiskers) to `mesh` and return `(part_index, bone_index)` pairs
/// so [`attach_skeleton`] binds them rigidly.
pub fn append_anatomical_parts(mesh: &mut Mesh, body: &ResolvedBody) -> Vec<(usize, usize)> {
    append_anatomical_parts_ex(mesh, body, true)
}

/// Same as [`append_anatomical_parts`], with explicit control over whether synthetic eyelid rings
/// are appended (set `include_lids = false` when inserting glossy eyeballs into an external mesh
/// that already has sculpted & painted eyelids).
pub fn append_anatomical_parts_ex(
    mesh: &mut Mesh,
    body: &ResolvedBody,
    include_lids: bool,
) -> Vec<(usize, usize)> {
    let mut bindings = Vec::new();
    if !body.eyes.is_empty() {
        let eye_mat = mesh.materials.len() as u32;
        mesh.materials.push(Material {
            name: "eye".into(),
            colour: [1.0, 1.0, 1.0, 1.0],
            rough: 0.06,
            metal: 0.0,
            ..Material::default()
        });
        let lid_mat = if include_lids {
            let m = mesh.materials.len() as u32;
            mesh.materials.push(Material {
                name: "eyelid".into(),
                colour: [0.38, 0.28, 0.20, 1.0],
                rough: 0.84,
                metal: 0.0,
                ..Material::default()
            });
            Some(m)
        } else {
            None
        };
        for eye in &body.eyes {
            let part_idx = append_quad_sphere_eye(mesh, eye, eye_mat);
            bindings.push((part_idx, eye.bone));
            if let Some(lm) = lid_mat {
                let lid_idx = append_almond_eyelid_ring(mesh, eye, lm);
                bindings.push((lid_idx, eye.bone));
            }
        }
    }
    if !body.whiskers.is_empty() {
        let whisker_mat = mesh.materials.len() as u32;
        mesh.materials.push(Material {
            name: "whisker".into(),
            colour: [0.92, 0.90, 0.86, 1.0],
            rough: 0.35,
            metal: 0.0,
            ..Material::default()
        });
        for w in &body.whiskers {
            let part_idx = append_closed_whisker(mesh, w, whisker_mat);
            bindings.push((part_idx, w.bone));
        }
    }
    // Recompute mesh bounds.
    mesh.bounds = mesh.corners.iter().fold(
        [[f32::INFINITY; 3], [f32::NEG_INFINITY; 3]],
        |[lo, hi], c| {
            [
                std::array::from_fn(|i| lo[i].min(c.place[i])),
                std::array::from_fn(|i| hi[i].max(c.place[i])),
            ]
        },
    );
    bindings
}

/// Build a closed, star-free cube-sphere eyeball (max vertex degree = 6, zero polar stars!)
/// with frontal planar-azimuthal UVs aligned to `eye.aim` so iris + vertical slit pupil map cleanly.
fn append_quad_sphere_eye(mesh: &mut Mesh, eye: &ResolvedEye, material: u32) -> usize {
    let n: usize = 5; // 6 * 5 * 5 * 2 = 300 tris per eye, smooth silhouette & zero stars
    let forward = normalize(eye.aim);
    let right = normalize(cross(forward, [0.0, 0.0, 1.0]));
    let up = cross(right, forward);

    let first_tri = mesh.triangles.len() as u32;
    let base_corner = mesh.corners.len() as u32;

    // Generate 6 cube faces with welded shared edges so the eyeball is strictly closed manifold.
    let mut pos_map: HashMap<[i32; 3], u32> = HashMap::new();
    let faces: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),   // +Z (forward)
        ([0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]), // -Z (back)
        ([1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]),  // +X
        ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),  // -X
        ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]),  // +Y
        ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),  // -Y
    ];

    let mut local_tris = Vec::with_capacity(6 * n * n * 2);
    for (fnorm, fu, fv) in faces {
        let mut grid = vec![vec![0u32; n + 1]; n + 1];
        for j in 0..=n {
            for i in 0..=n {
                let s = -1.0 + 2.0 * (i as f32 / n as f32);
                let t = -1.0 + 2.0 * (j as f32 / n as f32);
                let cx = fnorm[0] + fu[0] * s + fv[0] * t;
                let cy = fnorm[1] + fu[1] * s + fv[1] * t;
                let cz = fnorm[2] + fu[2] * s + fv[2] * t;
                let key = [
                    (cx * 1000.0).round() as i32,
                    (cy * 1000.0).round() as i32,
                    (cz * 1000.0).round() as i32,
                ];
                let idx = *pos_map.entry(key).or_insert_with(|| {
                    let dir_local = normalize([cx, cy, cz]);
                    // Map local (x=right, y=up, z=forward) to world space.
                    let world_n = normalize(add(
                        add(scale(right, dir_local[0]), scale(up, dir_local[1])),
                        scale(forward, dir_local[2]),
                    ));
                    let place = add(eye.at, scale(world_n, eye.radius));
                    // Frontal dome UV: forward pole at (0.5, 0.5), back hemisphere clamped to outer rim.
                    let u = (0.5 + 0.48 * dir_local[0]).clamp(0.01, 0.99);
                    let v = (0.5 - 0.48 * dir_local[1]).clamp(0.01, 0.99);
                    let uv = if dir_local[2] >= 0.0 {
                        [u, v]
                    } else {
                        // Back of eyeball maps to sclera edge (0.04, 0.04).
                        [0.04, 0.04]
                    };
                    let id = mesh.corners.len() as u32;
                    mesh.corners.push(Corner {
                        place,
                        normal: world_n,
                        uv,
                        colour: [1.0; 4],
                    });
                    id
                });
                grid[j][i] = idx;
            }
        }
        for j in 0..n {
            for i in 0..n {
                let a = grid[j][i];
                let b = grid[j][i + 1];
                let c = grid[j + 1][i + 1];
                let d = grid[j + 1][i];
                // Ensure outward winding relative to eye center.
                let pa = mesh.corners[a as usize].place;
                let pb = mesh.corners[b as usize].place;
                let pc = mesh.corners[c as usize].place;
                let face_n = cross(sub(pb, pa), sub(pc, pa));
                let out_v = sub(pa, eye.at);
                if dot(face_n, out_v) >= 0.0 {
                    local_tris.push([a, b, c]);
                    local_tris.push([a, c, d]);
                } else {
                    local_tris.push([a, c, b]);
                    local_tris.push([a, d, c]);
                }
            }
        }
    }
    let _ = base_corner;
    let count = local_tris.len() as u32;
    mesh.triangles.extend(local_tris);
    let part_idx = mesh.parts.len();
    mesh.parts.push(Part {
        node: eye.name.clone(),
        material,
        first: first_tri,
        count,
        cut: false,
    });
    part_idx
}

/// Build a closed, star-free concentric multi-loop almond eyelid ring wrapping cleanly around `eye`
/// (24 angular segments x 6 closed toroidal cross-section loops = 288 tris, degree == 6 everywhere,
/// ZERO stars, clean concentric edge flow round the eye!).
fn append_almond_eyelid_ring(mesh: &mut Mesh, eye: &ResolvedEye, material: u32) -> usize {
    let segs_u: usize = 24;
    let segs_v: usize = 6; // closed loop around the lid rim cross-section -> concentric edge rings!
    let forward = normalize(eye.aim);
    let right = normalize(cross(forward, [0.0, 0.0, 1.0]));
    let up = cross(right, forward);
    // Flip horizontal slant smoothly between left (+X) and right (-X) eye so outer corner lifts gently!
    let side_sign = if eye.at[0] >= 0.0 { 1.0f32 } else { -1.0f32 };

    let first_tri = mesh.triangles.len() as u32;
    let mut grid = vec![vec![0u32; segs_v]; segs_u];

    let r_eye = eye.radius;
    // Cross-section profile of the eyelid cuff `(radial_offset_from_aperture, axial_offset_along_eye_normal)`.
    // Low-profile slim lash margin hugging the eyeball tightly, with a smooth outer skirt that tucks
    // cleanly *into* the surrounding head skin so there is zero gap and zero dark trench.
    let profile: [(f32, f32); 6] = [
        (-0.0005, 0.0001), // inner lash edge kissing the eyeball tightly
        (0.0005, 0.0010),  // slim lash-line rim (1.0 mm proud of cornea, never bulky goggles)
        (0.0020, 0.0009),  // soft rounded outer lid fold
        (0.0044, -0.0005), // broad outer skirt tucking seamlessly INTO head skin
        (0.0034, -0.0022), // buried back seal inside head skin
        (0.0002, -0.0020), // inner seal behind lash rim
    ];

    for iu in 0..segs_u {
        let theta = 2.0 * std::f32::consts::PI * (iu as f32 / segs_u as f32);
        let (st, ct) = theta.sin_cos();
        // Poised feline almond contour: upper lid rests gently lower across the top of the iris
        // with a natural upward outer-canthus cat-eye slant.
        let tilt = 0.20 * side_sign * ct;
        let upper = st.max(0.0);
        let ax_x = ct * 0.85;
        let ax_y = if st >= 0.0 {
            st * 0.50 + tilt - 0.05
        } else {
            st * 0.58 + tilt - 0.02
        };
        // Project aperture point onto sphere of radius `r_eye`.
        let r2 = (ax_x * ax_x + ax_y * ax_y).min(0.88);
        let ax_z = (1.0 - r2).sqrt();
        let surf_dir = normalize(add(
            add(scale(right, ax_x), scale(up, ax_y)),
            scale(forward, ax_z),
        ));
        // Outward tangent on eyeball surface perpendicular to the almond rim.
        let radial_flat = add(scale(right, ax_x), scale(up, ax_y));
        let radial = normalize(sub(radial_flat, scale(surf_dir, dot(radial_flat, surf_dir))));
        // Slightly fuller upper lid for natural shadow & feline expression.
        let thick_scale = 1.0 + 0.24 * upper;

        for iv in 0..segs_v {
            let (dr, dz) = profile[iv];
            let p_base = add(eye.at, scale(surf_dir, r_eye + dz * thick_scale));
            let place = add(p_base, scale(radial, dr * thick_scale));

            // Pure outward cross-section normal around the closed torus profile -> 0 turned faces!
            let c_mid = add(
                add(eye.at, scale(surf_dir, r_eye - 0.0005 * thick_scale)),
                scale(radial, 0.0018 * thick_scale),
            );
            let n_torus = normalize(sub(place, c_mid));
            let n = if iv == 2 {
                normalize(add(scale(n_torus, 0.72), scale(surf_dir, 0.28)))
            } else {
                n_torus
            };
            // UV: u = angle around eye, v = 0 at inner lash line -> 1 at outer skin skirt.
            let v_uv = match iv {
                0 => 0.0,
                1 => 0.16,
                2 => 0.52,
                _ => 1.0,
            };
            let uv = [iu as f32 / segs_u as f32, v_uv];
            let id = mesh.corners.len() as u32;
            mesh.corners.push(Corner {
                place,
                normal: n,
                uv,
                colour: [1.0; 4],
            });
            grid[iu][iv] = id;
        }
    }

    let mut tris = Vec::with_capacity(segs_u * segs_v * 2);
    for iu in 0..segs_u {
        let iun = (iu + 1) % segs_u;
        for iv in 0..segs_v {
            let ivn = (iv + 1) % segs_v;
            let a = grid[iu][iv];
            let b = grid[iun][iv];
            let c = grid[iun][ivn];
            let d = grid[iu][ivn];
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        }
    }
    // Verify outward winding on first triangle against its vertex normals.
    let [pa, pb, pc] = tris[0].map(|i| mesh.corners[i as usize].place);
    let n_sum = add(
        mesh.corners[tris[0][0] as usize].normal,
        add(
            mesh.corners[tris[0][1] as usize].normal,
            mesh.corners[tris[0][2] as usize].normal,
        ),
    );
    if dot(cross(sub(pb, pa), sub(pc, pa)), n_sum) < 0.0 {
        for t in &mut tris {
            t.swap(1, 2);
        }
    }

    let count = tris.len() as u32;
    mesh.triangles.extend(tris);
    let part_idx = mesh.parts.len();
    mesh.parts.push(Part {
        node: format!("{}_lid", eye.name),
        material,
        first: first_tri,
        count,
        cut: false,
    });
    part_idx
}

/// Build a closed, star-free 4-sided curved whisker filament (degree <= 6 everywhere, closed endcaps).
fn append_closed_whisker(mesh: &mut Mesh, w: &ResolvedWhisker, material: u32) -> usize {
    let segs: usize = 5;
    let sides: usize = 4;
    let first_tri = mesh.triangles.len() as u32;
    let mut rings: Vec<[u32; 4]> = Vec::with_capacity(segs + 1);
    let dir = sub(w.tip, w.root);
    let tangent0 = normalize(dir);
    let hint = if tangent0[2].abs() < 0.85 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let bx = normalize(cross(tangent0, hint));
    let by = cross(tangent0, bx);

    for s in 0..=segs {
        let t = s as f32 / segs as f32;
        let center = [
            w.root[0] + dir[0] * t,
            w.root[1] + dir[1] * t,
            w.root[2] + dir[2] * t - w.droop * t * t,
        ];
        let r = w.radius_base * (1.0 - t) + w.radius_tip * t;
        let mut ring = [0u32; 4];
        for k in 0..sides {
            let ang = (k as f32 + 0.5) * std::f32::consts::FRAC_PI_2;
            let (sn, cs) = ang.sin_cos();
            let n = normalize(add(scale(bx, cs), scale(by, sn)));
            let place = add(center, scale(n, r));
            let id = mesh.corners.len() as u32;
            mesh.corners.push(Corner {
                place,
                normal: n,
                uv: [t, k as f32 / 4.0],
                colour: [1.0; 4],
            });
            ring[k] = id;
        }
        rings.push(ring);
    }

    let mut tris = Vec::with_capacity(segs * 8 + 4);
    for s in 0..segs {
        let r0 = rings[s];
        let r1 = rings[s + 1];
        for k in 0..sides {
            let kn = (k + 1) % sides;
            tris.push([r0[k], r0[kn], r1[kn]]);
            tris.push([r0[k], r1[kn], r1[k]]);
        }
    }
    // Ensure outward winding on tube faces by checking first ring face, then cap cleanly.
    let c0 = add(w.root, scale(dir, 0.1));
    let [a, b, c] = tris[0].map(|i| mesh.corners[i as usize].place);
    let flipped = dot(cross(sub(b, a), sub(c, a)), sub(a, c0)) < 0.0;
    if flipped {
        for tri in &mut tris {
            tri.swap(1, 2);
        }
    }
    // Closed quad caps with outward-facing normals (dedicated corners at same 3D pos -> closed manifold, 0 turned faces, 0 stars!).
    let make_cap_ring = |mesh: &mut Mesh, ring: [u32; 4], cap_normal: Vec3| -> [u32; 4] {
        ring.map(|ci| {
            let mut c = mesh.corners[ci as usize];
            c.normal = cap_normal;
            let id = mesh.corners.len() as u32;
            mesh.corners.push(c);
            id
        })
    };
    let r0 = make_cap_ring(mesh, rings[0], scale(tangent0, -1.0));
    let mut cap0 = [[r0[0], r0[2], r0[1]], [r0[0], r0[3], r0[2]]];
    {
        let [pa, pb, pc] = cap0[0].map(|i| mesh.corners[i as usize].place);
        if dot(cross(sub(pb, pa), sub(pc, pa)), scale(tangent0, -1.0)) < 0.0 {
            for t in &mut cap0 {
                t.swap(1, 2);
            }
        }
    }
    let rl = make_cap_ring(mesh, rings[segs], tangent0);
    let mut cap1 = [[rl[0], rl[1], rl[2]], [rl[0], rl[2], rl[3]]];
    {
        let [pa, pb, pc] = cap1[0].map(|i| mesh.corners[i as usize].place);
        if dot(cross(sub(pb, pa), sub(pc, pa)), tangent0) < 0.0 {
            for t in &mut cap1 {
                t.swap(1, 2);
            }
        }
    }
    tris.extend(cap0);
    tris.extend(cap1);

    let count = tris.len() as u32;
    mesh.triangles.extend(tris);
    let part_idx = mesh.parts.len();
    mesh.parts.push(Part {
        node: w.name.clone(),
        material,
        first: first_tri,
        count,
        cut: false,
    });
    part_idx
}

/// Quaternion from axis (need not be unit) and angle in radians.
pub fn quat_axis_angle(axis: Vec3, radians: f32) -> Turn {
    let len = dot(axis, axis).sqrt();
    if len < 1e-12 || radians.abs() < 1e-12 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let (s, c) = (0.5 * radians).sin_cos();
    [axis[0] / len * s, axis[1] / len * s, axis[2] / len * s, c]
}

/// Hamilton product of two unit quaternions `[x, y, z, w]`.
pub fn quat_mul(a: Turn, b: Turn) -> Turn {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

/// Produce a posed copy of `mesh` by overriding local rotations (and optional root translation)
/// on named joints, evaluated through `Skeleton::skin`.
pub fn pose_mesh(
    mesh: &Mesh,
    rotations: &[(&str, Turn)],
    root_shift: Option<Vec3>,
) -> Mesh {
    let Some(skel) = &mesh.skeleton else {
        return mesh.clone();
    };
    let mut posed_skel = skel.clone();
    if let Some(shift) = root_shift
        && let Some(root) = posed_skel.nodes.first_mut()
    {
        root.translation = add(root.translation, shift);
    }
    for &(name, q) in rotations {
        if let Some(node) = posed_skel.nodes.iter_mut().find(|n| n.name == name) {
            node.rotation = quat_mul(node.rotation, q);
        }
    }
    let bones = posed_skel.rest_bones();
    let skinned = posed_skel.skin(&bones);
    let mut out = mesh.clone();
    for (c, (&p, &n)) in out
        .corners
        .iter_mut()
        .zip(skinned.places.iter().zip(&skinned.normals))
    {
        c.place = p;
        c.normal = n;
    }
    out.bounds = out.corners.iter().fold(
        [[f32::INFINITY; 3], [f32::NEG_INFINITY; 3]],
        |[lo, hi], c| {
            [
                std::array::from_fn(|i| lo[i].min(c.place[i])),
                std::array::from_fn(|i| hi[i].max(c.place[i])),
            ]
        },
    );
    out
}
