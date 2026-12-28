//! Integration and verification tests for Cluster-LOD / Meshlet hierarchy in `rendom-mesh`.

use rendom_core::Camera;
use rendom_core::math::{UPRIGHT, Vec3, add, cross, dot, normalize, scale, sub};
use rendom_mesh::{
    MAX_MESHLET_TRIANGLES, MAX_MESHLET_VERTICES, Mesh, MeshTransform, MeshletConfig, MeshletHierarchy,
    Part, SelectOptions, is_meshlet_backfacing,
};

/// Builds a subdivided wavy grid patch as a `Mesh` with `nx * ny * 2` triangles.
fn make_grid_mesh(nx: usize, ny: usize, width: f32, depth: f32, bump: f32) -> Mesh {
    let mut corners = Vec::with_capacity((nx + 1) * (ny + 1));
    for j in 0..=ny {
        for i in 0..=nx {
            let u = i as f32 / nx as f32;
            let v = j as f32 / ny as f32;
            let x = (u - 0.5) * width;
            let y = v * depth;
            let z = (u * std::f32::consts::TAU * 2.0).sin() * (v * std::f32::consts::TAU * 2.0).cos() * bump;
            // Analytical normal for z(x, y)
            let dz_dx = (u * std::f32::consts::TAU * 2.0).cos()
                * (std::f32::consts::TAU * 2.0 / width)
                * (v * std::f32::consts::TAU * 2.0).cos()
                * bump;
            let dz_dy = -(u * std::f32::consts::TAU * 2.0).sin()
                * (v * std::f32::consts::TAU * 2.0).sin()
                * (std::f32::consts::TAU * 2.0 / depth)
                * bump;
            let normal = normalize([-dz_dx, -dz_dy, 1.0]);
            corners.push(rendom_mesh::Corner {
                place: [x, y, z],
                normal,
                uv: [u, v],
                colour: [1.0; 4],
            });
        }
    }

    let stride = (nx + 1) as u32;
    let mut triangles = Vec::with_capacity(nx * ny * 2);
    for j in 0..ny as u32 {
        for i in 0..nx as u32 {
            let a = j * stride + i;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            triangles.push([a, b, d]);
            triangles.push([a, d, c]);
        }
    }

    let bounds = compute_bounds(&corners);
    let count = triangles.len() as u32;
    Mesh {
        corners,
        triangles,
        parts: vec![Part {
            node: "grid".into(),
            material: 0,
            first: 0,
            count,
            cut: false,
        }],
        materials: vec![rendom_mesh::Material::default()],
        pictures: Vec::new(),
        bounds,
        moments: Vec::new(),
        patterns: Vec::new(),
        skeleton: None,
        foliage: None,
        ignored: Vec::new(),
    }
}

/// Builds a closed subdivided stone block with crisp 45-degree chamfered edges and split face normals.
fn make_chamfered_stone_mesh(subdiv: usize, size: f32, chamfer: f32) -> Mesh {
    let mut corners = Vec::new();
    let mut triangles = Vec::new();

    // Helper: push a subdivided quad with a constant sharp normal (separate vertices so chamfers have split normals).
    let mut add_quad = |p00: Vec3, p10: Vec3, p11: Vec3, p01: Vec3, nu: usize, nv: usize| {
        let e1 = sub(p10, p00);
        let e2 = sub(p01, p00);
        let n = normalize(cross(e1, e2));
        let base = corners.len() as u32;
        for j in 0..=nv {
            let v = j as f32 / nv as f32;
            for i in 0..=nu {
                let u = i as f32 / nu as f32;
                let a = add(scale(p00, 1.0 - u), scale(p10, u));
                let b = add(scale(p01, 1.0 - u), scale(p11, u));
                let p = add(scale(a, 1.0 - v), scale(b, v));
                corners.push(rendom_mesh::Corner {
                    place: p,
                    normal: n,
                    uv: [u, v],
                    colour: [1.0; 4],
                });
            }
        }
        let stride = (nu + 1) as u32;
        for j in 0..nv as u32 {
            for i in 0..nu as u32 {
                let a = base + j * stride + i;
                let b = a + 1;
                let c = a + stride;
                let d = c + 1;
                triangles.push([a, b, d]);
                triangles.push([a, d, c]);
            }
        }
    };

    // Octagonal prism (square pillar with 45-degree vertical chamfers on all 4 corners + top/bottom caps).
    let h = size * 0.5;
    let c = chamfer;
    let ring: [[f32; 2]; 8] = [
        [-h + c, -h],
        [h - c, -h],
        [h, -h + c],
        [h, h - c],
        [h - c, h],
        [-h + c, h],
        [-h, h - c],
        [-h, -h + c],
    ];
    let z0 = 0.0;
    let z1 = size * 2.0;

    for e in 0..8 {
        let [x0, y0] = ring[e];
        let [x1, y1] = ring[(e + 1) % 8];
        let is_chamfer = e % 2 == 1;
        let nu = if is_chamfer { (subdiv / 4).max(2) } else { subdiv };
        add_quad([x0, y0, z0], [x1, y1, z0], [x1, y1, z1], [x0, y0, z1], nu, subdiv);
    }

    // Top and bottom caps (fan from centre).
    let mut add_cap = |z: f32, flip: bool| {
        let n = if flip { [0.0, 0.0, -1.0] } else { [0.0, 0.0, 1.0] };
        let center_idx = corners.len() as u32;
        corners.push(rendom_mesh::Corner {
            place: [0.0, 0.0, z],
            normal: n,
            uv: [0.5, 0.5],
            colour: [1.0; 4],
        });
        let ring_base = corners.len() as u32;
        for &[x, y] in &ring {
            corners.push(rendom_mesh::Corner {
                place: [x, y, z],
                normal: n,
                uv: [0.5 + x / size, 0.5 + y / size],
                colour: [1.0; 4],
            });
        }
        for e in 0..8u32 {
            let a = ring_base + e;
            let b = ring_base + ((e + 1) % 8);
            if flip {
                triangles.push([center_idx, b, a]);
            } else {
                triangles.push([center_idx, a, b]);
            }
        }
    };
    add_cap(z1, false);
    add_cap(z0, true);

    let bounds = compute_bounds(&corners);
    let count = triangles.len() as u32;
    Mesh {
        corners,
        triangles,
        parts: vec![Part {
            node: "chamfer_stone".into(),
            material: 0,
            first: 0,
            count,
            cut: false,
        }],
        materials: vec![rendom_mesh::Material::default()],
        pictures: Vec::new(),
        bounds,
        moments: Vec::new(),
        patterns: Vec::new(),
        skeleton: None,
        foliage: None,
        ignored: Vec::new(),
    }
}

/// Builds a closed UV sphere (watertight, all faces pointing strictly outward) for backface cone tests.
fn make_sphere_mesh(lat: usize, lon: usize, radius: f32, center: Vec3) -> Mesh {
    let mut corners = Vec::new();
    let mut triangles = Vec::new();
    for j in 0..=lat {
        let theta = std::f32::consts::PI * j as f32 / lat as f32;
        let (st, ct) = theta.sin_cos();
        for i in 0..=lon {
            let phi = std::f32::consts::TAU * i as f32 / lon as f32;
            let (sp, cp) = phi.sin_cos();
            let dir = [st * cp, st * sp, ct];
            corners.push(rendom_mesh::Corner {
                place: add(center, scale(dir, radius)),
                normal: dir,
                uv: [i as f32 / lon as f32, j as f32 / lat as f32],
                colour: [1.0; 4],
            });
        }
    }
    let stride = (lon + 1) as u32;
    for j in 0..lat as u32 {
        for i in 0..lon as u32 {
            let a = j * stride + i;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            if j > 0 {
                triangles.push([a, c, b]);
            }
            if (j as usize) + 1 < lat {
                triangles.push([b, c, d]);
            }
        }
    }
    let bounds = compute_bounds(&corners);
    let count = triangles.len() as u32;
    Mesh {
        corners,
        triangles,
        parts: vec![Part {
            node: "sphere".into(),
            material: 0,
            first: 0,
            count,
            cut: false,
        }],
        materials: vec![rendom_mesh::Material::default()],
        pictures: Vec::new(),
        bounds,
        moments: Vec::new(),
        patterns: Vec::new(),
        skeleton: None,
        foliage: None,
        ignored: Vec::new(),
    }
}

fn compute_bounds(corners: &[rendom_mesh::Corner]) -> [Vec3; 2] {
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for c in corners {
        for k in 0..3 {
            lo[k] = lo[k].min(c.place[k]);
            hi[k] = hi[k].max(c.place[k]);
        }
    }
    [lo, hi]
}

/// Verifies core structural invariants across every meshlet & group in a hierarchy:
/// - `<= 64` tris / `<= 64` verts per meshlet
/// - 0 NaN/Inf positions and 0 degenerate (zero-area / duplicate-vertex) triangles
/// - Exact bounding sphere containment for every vertex in every meshlet
/// - Monotonic error & sphere containment across parent/refined groups
fn assert_hierarchy_invariants(h: &MeshletHierarchy) {
    assert!(!h.buffers.meshlets.is_empty(), "hierarchy must contain meshlets");
    assert!(!h.levels.is_empty(), "hierarchy must contain LOD levels");

    for (m_idx, m) in h.buffers.meshlets.iter().enumerate() {
        let vcount = m.vertex_count() as usize;
        let tcount = m.triangle_count() as usize;
        assert!((3..=MAX_MESHLET_VERTICES).contains(&vcount), "meshlet {m_idx} vcount={vcount}");
        assert!((1..=MAX_MESHLET_TRIANGLES).contains(&tcount), "meshlet {m_idx} tcount={tcount}");
        assert!(m.center().iter().all(|x| x.is_finite()), "meshlet {m_idx} non-finite center");
        assert!(m.radius().is_finite() && m.radius() > 0.0, "meshlet {m_idx} invalid radius {}", m.radius());
        assert!(m.cone_cutoff().is_finite() && m.cone_cutoff() <= 1.0001);

        let v_start = m.vertex_offset as usize;
        let mverts = &h.buffers.meshlet_vertices[v_start..v_start + vcount];
        let center = m.center();
        let radius = m.radius();

        // Exact bounding sphere containment for every unique vertex in the meshlet.
        for &gv in mverts {
            let p = h.buffers.vertices[gv as usize].place();
            assert!(p.iter().all(|x| x.is_finite()), "meshlet {m_idx} non-finite vertex");
            let d = sub(p, center);
            let dist = dot(d, d).sqrt();
            assert!(
                dist <= radius * (1.0 + 1e-5) + 1e-6,
                "meshlet {m_idx} vertex outside sphere: dist={dist} > radius={radius}"
            );
        }

        // Zero degenerate / NaN triangles.
        let mut tri_seen = 0usize;
        for [a, b, c] in h.meshlet_triangles_iter(m_idx) {
            assert!(a != b && b != c && c != a, "meshlet {m_idx} duplicate vertex index in triangle");
            let pa = h.buffers.vertices[a as usize].place();
            let pb = h.buffers.vertices[b as usize].place();
            let pc = h.buffers.vertices[c as usize].place();
            let area2 = cross(sub(pb, pa), sub(pc, pa));
            let area2_sq = dot(area2, area2);
            assert!(
                area2_sq.is_finite() && area2_sq > 0.0,
                "meshlet {m_idx} degenerate/NaN triangle area2_sq={area2_sq}"
            );
            tri_seen += 1;
        }
        assert_eq!(tri_seen, tcount);

        // Monotonicity with refined group.
        let group = &h.buffers.groups[m.group_index as usize];
        if m.refined_group >= 0 {
            let refined = &h.buffers.groups[m.refined_group as usize];
            assert!(
                group.simplified_error >= refined.simplified_error,
                "non-monotonic error: group {} ({}) < refined {} ({})",
                m.group_index,
                group.simplified_error,
                m.refined_group,
                refined.simplified_error
            );
            let dist = {
                let d = sub(refined.center(), group.center());
                dot(d, d).sqrt()
            };
            assert!(
                dist + refined.radius() <= group.radius() * (1.0 + 1e-4) + 1e-5,
                "non-nested spheres: dist({dist}) + refined_r({}) > group_r({})",
                refined.radius(),
                group.radius()
            );
        }
    }
}

/// Proves zero false backface culls: for every meshlet rejected by `is_meshlet_backfacing`,
/// EVERY single triangle in that meshlet must genuinely face away from `cam_obj`.
fn assert_zero_false_backface_culls(h: &MeshletHierarchy, cam_obj: Vec3) -> usize {
    let mut culled = 0usize;
    for (m_idx, m) in h.buffers.meshlets.iter().enumerate() {
        if is_meshlet_backfacing(m, cam_obj) {
            culled += 1;
            for [a, b, c] in h.meshlet_triangles_iter(m_idx) {
                let pa = h.buffers.vertices[a as usize].place();
                let pb = h.buffers.vertices[b as usize].place();
                let pc = h.buffers.vertices[c as usize].place();
                let n = cross(sub(pb, pa), sub(pc, pa));
                let n_len = dot(n, n).sqrt();
                if n_len <= 1e-12 {
                    continue;
                }
                let n_unit = scale(n, 1.0 / n_len);
                let to_cam = sub(cam_obj, pa);
                let d_cam = dot(to_cam, to_cam).sqrt();
                // Front-facing would have dot(to_cam, n_unit) > 0.
                // Back-facing must satisfy dot(to_cam, n_unit) <= small float tolerance.
                let cos_vis = if d_cam > 1e-9 { dot(to_cam, n_unit) / d_cam } else { 0.0 };
                assert!(
                    cos_vis <= 1e-3,
                    "FALSE BACKFACE CULL in meshlet {m_idx}: visible triangle cos_vis={cos_vis:.5} (cutoff={}, apex={:?}, axis={:?}, cam={cam_obj:?})",
                    m.cone_cutoff(),
                    m.cone_apex(),
                    m.cone_axis()
                );
            }
        }
    }
    culled
}

#[test]
fn multi_part_boundaries_and_material_isolation_are_preserved() {
    let g1 = make_grid_mesh(24, 24, 4.0, 4.0, 0.15);
    let g2 = make_grid_mesh(20, 20, 4.0, 4.0, 0.2);
    let g3 = make_grid_mesh(16, 16, 4.0, 4.0, 0.1);

    let mut corners = Vec::new();
    let mut triangles = Vec::new();
    let mut parts = Vec::new();

    for (idx, (src, offset_x, mat, cut, name)) in [
        (&g1, 0.0f32, 0u32, false, "stone_wall"),
        (&g2, 5.0f32, 1u32, false, "trim"),
        (&g3, 10.0f32, 2u32, true, "leaves"),
    ]
    .into_iter()
    .enumerate()
    {
        let c_base = corners.len() as u32;
        let t_first = triangles.len() as u32;
        for mut c in src.corners.iter().copied() {
            c.place[0] += offset_x;
            corners.push(c);
        }
        for t in &src.triangles {
            triangles.push([t[0] + c_base, t[1] + c_base, t[2] + c_base]);
        }
        parts.push(Part {
            node: name.into(),
            material: mat,
            first: t_first,
            count: src.triangles.len() as u32,
            cut,
        });
        let _ = idx;
    }

    let bounds = compute_bounds(&corners);
    let mesh = Mesh {
        corners,
        triangles,
        parts,
        materials: vec![
            rendom_mesh::Material::default(),
            rendom_mesh::Material::default(),
            rendom_mesh::Material::default(),
        ],
        pictures: Vec::new(),
        bounds,
        moments: Vec::new(),
        patterns: Vec::new(),
        skeleton: None,
        foliage: None,
        ignored: Vec::new(),
    };

    let h = MeshletHierarchy::build(&mesh, MeshletConfig::default());
    assert_hierarchy_invariants(&h);
    assert_eq!(h.parts.len(), 3);
    assert!(h.levels.len() >= 3, "expected multi-level LOD hierarchy, got {}", h.levels.len());

    // Every meshlet's triangles must use vertices belonging exclusively to its own part's X band.
    for (m_idx, m) in h.buffers.meshlets.iter().enumerate() {
        let p = &mesh.parts[m.part_index as usize];
        assert_eq!(m.material_index, p.material);
        assert_eq!(m.is_cut(), p.cut);
        let expected_x_center = (m.part_index as f32) * 5.0;
        for [a, b, c] in h.meshlet_triangles_iter(m_idx) {
            for v in [a, b, c] {
                let x = h.buffers.vertices[v as usize].place()[0];
                assert!(
                    (x - expected_x_center).abs() <= 2.01,
                    "meshlet {m_idx} (part {}) crossed part boundary: x={x}",
                    m.part_index
                );
            }
        }
    }

    // Indirect draw emission groups cleanly by (part, material).
    let cam = Camera {
        pos: [5.0, -10.0, 4.0],
        target: [5.0, 2.0, 0.0],
        vfov: 60.0,
        focus: 10.0,
        aperture: 0.0,
        shift: [0.0, 0.0],
    };
    let sel = h.select_lod_clusters(&cam, 1920, 1080, 0.5);
    let (indices, draws) = h.emit_indirect_draws(&sel.selected_meshlets);
    assert_eq!(indices.len(), sel.active_triangles * 3);
    assert!(!draws.is_empty());
    let draw_idx_sum: u32 = draws.iter().map(|(_, _, d)| d.index_count).sum();
    assert_eq!(draw_idx_sum as usize, indices.len());
}

#[test]
fn backface_cone_culling_has_zero_false_culls_and_culls_back_hemisphere() {
    let sphere = make_sphere_mesh(32, 64, 2.0, [0.0, 0.0, 0.0]);
    let h = MeshletHierarchy::build(&sphere, MeshletConfig::default());
    assert_hierarchy_invariants(&h);

    let mut total_culled = 0usize;
    // Test 26 surrounding viewpoints + close-up viewpoints.
    for dx in [-1.0f32, 0.0, 1.0] {
        for dy in [-1.0f32, 0.0, 1.0] {
            for dz in [-1.0f32, 0.0, 1.0] {
                if dx == 0.0 && dy == 0.0 && dz == 0.0 {
                    continue;
                }
                let dir = normalize([dx, dy, dz]);
                for dist in [2.5f32, 8.0, 50.0] {
                    let cam_pos = scale(dir, dist);
                    total_culled += assert_zero_false_backface_culls(&h, cam_pos);
                }
            }
        }
    }
    assert!(total_culled > 0, "expected backface cone culling to reject back-facing sphere meshlets");

    // Verify BVH selector matches linear reference selector identically with and without culling.
    let cam = Camera {
        pos: [0.0, -12.0, 1.0],
        target: [0.0, 0.0, 0.0],
        vfov: 50.0,
        focus: 12.0,
        aperture: 0.0,
        shift: [0.0, 0.0],
    };
    for &px_err in &[0.0f32, 0.25, 0.5, 2.0, 8.0] {
        let opts = SelectOptions::default();
        let bvh = h.select_lod_clusters_with_transform(&cam, &MeshTransform::IDENTITY, 1920, 1080, px_err, opts);
        let lin = h.select_lod_clusters_linear(&cam, &MeshTransform::IDENTITY, 1920, 1080, px_err, opts);
        assert_eq!(bvh.selected_meshlets, lin.selected_meshlets, "BVH != linear at px_err={px_err}");
        assert_eq!(bvh.active_triangles, lin.active_triangles);
    }
}

#[test]
fn stone_chamfers_stay_sharp_and_reduce_cleanly_at_distance() {
    let stone = make_chamfered_stone_mesh(24, 2.0, 0.15);
    let h = MeshletHierarchy::build(&stone, MeshletConfig::default());
    assert_hierarchy_invariants(&h);
    assert!(h.levels.len() >= 3, "expected multi-level hierarchy on chamfered stone");

    // Close-up camera where the 15 cm chamfer is ~50 pixels wide: every selected chamfer triangle
    // must keep its crisp 45-degree normal (no melted/averaged normals!).
    let close_cam = Camera {
        pos: [0.0, -5.0, 2.0],
        target: [0.0, 0.0, 2.0],
        vfov: 50.0,
        focus: 5.0,
        aperture: 0.0,
        shift: [0.0, 0.0],
    };
    let close_sel = h.select_lod_clusters(&close_cam, 1920, 1080, 0.5);
    assert!(close_sel.active_triangles > 0);

    // Verify every selected triangle's geometric face normal agrees tightly with its vertex normals
    // (a melted chamfer would bridge across 45-deg faces and tilt geometric normal away from vertex normal!).
    let mut chamfer_tris_seen = 0usize;
    let mut max_normal_mismatch_deg = 0.0f32;
    for &m_idx in &close_sel.selected_meshlets {
        for [a, b, c] in h.meshlet_triangles_iter(m_idx as usize) {
            let va = h.buffers.vertices[a as usize];
            let vb = h.buffers.vertices[b as usize];
            let vc = h.buffers.vertices[c as usize];
            let face_n = normalize(cross(sub(vb.place(), va.place()), sub(vc.place(), va.place())));
            for v in [va, vb, vc] {
                let cos_a = dot(face_n, v.normal()).clamp(-1.0, 1.0);
                let deg = cos_a.acos().to_degrees();
                max_normal_mismatch_deg = max_normal_mismatch_deg.max(deg);
                // 45-degree chamfer normals have |nx| ~= 0.707 and |ny| ~= 0.707.
                if v.normal()[0].abs() > 0.5 && v.normal()[1].abs() > 0.5 {
                    chamfer_tris_seen += 1;
                }
            }
        }
    }
    assert!(chamfer_tris_seen > 0, "close-up view must see chamfer triangles");
    assert!(
        max_normal_mismatch_deg < 2.0,
        "chamfer melted! max face-vs-vertex normal mismatch = {max_normal_mismatch_deg:.2} deg"
    );

    // Far camera (120 m away): active triangles must drop dramatically at 0.5 px error.
    let far_cam = Camera {
        pos: [0.0, -120.0, 2.0],
        target: [0.0, 0.0, 2.0],
        vfov: 50.0,
        focus: 120.0,
        aperture: 0.0,
        shift: [0.0, 0.0],
    };
    let far_sel = h.select_lod_clusters(&far_cam, 1920, 1080, 0.5);
    assert!(
        far_sel.active_triangles <= close_sel.active_triangles,
        "far view ({}) should not use more triangles than close view ({})",
        far_sel.active_triangles,
        close_sel.active_triangles
    );
    assert!(
        far_sel.reduction_factor() >= 4.0,
        "expected >=4x reduction at 120 m, got {:.2}x ({} -> {})",
        far_sel.reduction_factor(),
        far_sel.lod0_triangles,
        far_sel.active_triangles
    );
}

#[test]
fn frustum_culling_with_shift_and_transform_has_zero_false_culls() {
    let grid = make_grid_mesh(32, 32, 10.0, 10.0, 0.35);
    let h = MeshletHierarchy::build(&grid, MeshletConfig::default());
    assert_hierarchy_invariants(&h);

    // Camera looking completely away from the grid must cull every meshlet.
    let away_cam = Camera {
        pos: [0.0, -5.0, 2.0],
        target: [0.0, -20.0, 2.0],
        vfov: 50.0,
        focus: 10.0,
        aperture: 0.0,
        shift: [0.0, 0.0],
    };
    let away_sel = h.select_lod_clusters(&away_cam, 1920, 1080, 0.5);
    assert_eq!(away_sel.active_triangles, 0, "mesh entirely behind camera must be frustum-culled");

    // Camera with vertical shift looking across a rotated & translated grid:
    // verify zero false frustum culls (every triangle with any vertex inside screen [0,1]^2 must survive
    // when backface culling is off) AND BVH == linear equivalence.
    let shifted_cam = Camera {
        pos: [0.0, -6.0, 1.5],
        target: [0.0, 4.0, 1.5],
        vfov: 45.0,
        focus: 10.0,
        aperture: 0.0,
        shift: [0.1, 0.2],
    };
    let rot = rendom_core::math::turn_around([0.0, 0.0, 1.0], 0.35);
    let xform = MeshTransform {
        translation: [1.5, 2.0, -0.5],
        rotation: rot,
        scale: [1.2, 0.8, 1.5], // non-uniform scale!
    };
    let no_backface = SelectOptions {
        frustum_cull: true,
        backface_cull: false,
        ..SelectOptions::default()
    };
    let bvh_sel = h.select_lod_clusters_with_transform(&shifted_cam, &xform, 1920, 1080, 0.5, no_backface);
    let lin_sel = h.select_lod_clusters_linear(&shifted_cam, &xform, 1920, 1080, 0.5, no_backface);
    assert_eq!(bvh_sel.selected_meshlets, lin_sel.selected_meshlets);

    let full_cut = h.select_lod_clusters_with_transform(
        &shifted_cam,
        &xform,
        1920,
        1080,
        0.5,
        SelectOptions {
            frustum_cull: false,
            backface_cull: false,
            ..SelectOptions::default()
        },
    );
    let selected_set: std::collections::HashSet<u32> = bvh_sel.selected_meshlets.iter().copied().collect();
    let aspect = 1920.0f32 / 1080.0f32;
    for &m_idx in &full_cut.selected_meshlets {
        if !selected_set.contains(&m_idx) {
            // Meshlet was frustum-culled: verify no vertex lies strictly inside the camera frustum.
            for [a, b, c] in h.meshlet_triangles_iter(m_idx as usize) {
                for v in [a, b, c] {
                    let wp = xform.transform_point(h.buffers.vertices[v as usize].place());
                    if let Some(([sx, sy], depth)) = shifted_cam.screen(wp, aspect) {
                        let inside = depth >= no_backface.near_plane
                            && (0.001..=0.999).contains(&sx)
                            && (0.001..=0.999).contains(&sy);
                        assert!(
                            !inside,
                            "FALSE FRUSTUM CULL on meshlet {m_idx}: vertex at screen=({sx:.4},{sy:.4}) depth={depth:.3}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn degenerate_and_nan_input_triangles_are_filtered_cleanly() {
    let mut mesh = make_grid_mesh(12, 12, 3.0, 3.0, 0.1);
    let valid_tris = mesh.triangles.len();
    // Inject degenerate zero-area, duplicate-index, and NaN triangles.
    let nan_idx = mesh.corners.len() as u32;
    mesh.corners.push(rendom_mesh::Corner {
        place: [f32::NAN, 0.0, 0.0],
        normal: [0.0, 0.0, 1.0],
        uv: [0.0, 0.0],
        colour: [1.0; 4],
    });
    mesh.triangles.push([0, 0, 1]);
    mesh.triangles.push([0, 1, nan_idx]);
    mesh.parts[0].count = mesh.triangles.len() as u32;

    let h = MeshletHierarchy::build(&mesh, MeshletConfig::default());
    assert_eq!(h.lod0_triangles, valid_tris);
    assert_hierarchy_invariants(&h);
}

#[test]
fn real_meshes_far_and_man_walk_v3_meet_reduction_and_soundness_targets() {
    let Some(mesh_dir) = std::env::var_os("RENDOM_BENCH_MESH_DIR") else {
        eprintln!("Skipping external mesh benchmark: set RENDOM_BENCH_MESH_DIR to run");
        return;
    };
    let mesh_dir = std::path::PathBuf::from(mesh_dir);
    let far_path = mesh_dir.join("far.glb");
    let man_path = mesh_dir.join("man_walk_v3.glb");
    if !far_path.is_file() || !man_path.is_file() {
        eprintln!("Skipping external mesh benchmark: reference .glb files not found");
        return;
    }

    // Real 1920x1080 wide camera from opening_20s_wide.scene.json.
    let wide_cam = Camera {
        pos: [0.0, -12.4024, 1.2864],
        target: [0.0, 2.5976, 2.3106],
        vfov: 52.0,
        focus: 15.0,
        aperture: 0.0,
        shift: [0.0, 0.0],
    };

    // 1) far.glb (1.76M triangles)
    let far_mesh = Mesh::read(&far_path).expect("read far.glb");
    eprintln!(
        "[far.glb raw] corners={} tris={} parts={} bounds={:?} size={:?}",
        far_mesh.corners.len(),
        far_mesh.triangles.len(),
        far_mesh.parts.len(),
        far_mesh.bounds,
        far_mesh.size()
    );
    let far_h = MeshletHierarchy::build(&far_mesh, MeshletConfig::default());
    let far_sum = far_h.summary();
    eprintln!(
        "[far.glb] tris={} parts={} levels={} meshlets={} groups={} build={:.3}s vram_meshlet={:.2}MB vram_total={:.2}MB",
        far_sum.lod0_triangles,
        far_sum.parts,
        far_sum.levels,
        far_sum.total_meshlets,
        far_sum.total_groups,
        far_sum.build_seconds,
        far_sum.meshlet_bytes as f64 / 1e6,
        far_sum.total_bytes as f64 / 1e6,
    );
    for lvl in &far_h.levels {
        eprintln!(
            "  LOD {}: meshlets={} tris={} ({:.1}%) err=[{:.5}, {:.5}]m",
            lvl.level,
            lvl.meshlet_count,
            lvl.triangle_count,
            lvl.triangle_ratio * 100.0,
            lvl.min_error,
            lvl.max_error,
        );
    }

    assert_hierarchy_invariants(&far_h);

    // Place far.glb at its exact scene transform from opening_20s_wide.scene.json.
    let far_xform = MeshTransform::fit_box(
        far_mesh.bounds,
        [-0.0061, 90.5414, 6.7817],
        [5.8575, 168.9326, 15.5787],
        UPRIGHT,
    );
    let far_sel_start = std::time::Instant::now();
    let far_sel = far_h.select_lod_clusters_with_transform(
        &wide_cam,
        &far_xform,
        1920,
        1080,
        0.5,
        SelectOptions::default(),
    );
    let far_sel_ms = far_sel_start.elapsed().as_secs_f64() * 1e3;
    let far_lin = far_h.select_lod_clusters_linear(
        &wide_cam,
        &far_xform,
        1920,
        1080,
        0.5,
        SelectOptions::default(),
    );
    assert_eq!(far_sel.selected_meshlets, far_lin.selected_meshlets, "far.glb BVH != linear");

    // Also measure LOD-only reduction (without frustum/backface culling) and full reduction (with culling).
    let far_lod_only = far_h.select_lod_clusters_with_transform(
        &wide_cam,
        &far_xform,
        1920,
        1080,
        0.5,
        SelectOptions {
            frustum_cull: false,
            backface_cull: false,
            ..SelectOptions::default()
        },
    );

    eprintln!(
        "[far.glb 1920x1080 @0.5px] active_tris={} / {} ({:.2}x reduction; LOD-only={:.2}x, frustum_culled={}, backface_culled={}, bvh_visited={}, select={:.3}ms) per_lvl_tris={:?}",
        far_sel.active_triangles,
        far_sel.lod0_triangles,
        far_sel.reduction_factor(),
        far_lod_only.reduction_factor(),
        far_sel.frustum_culled_meshlets,
        far_sel.backface_culled_meshlets,
        far_sel.bvh_nodes_visited,
        far_sel_ms,
        far_sel.per_level_triangles,
    );

    assert!(
        far_sel.reduction_factor() >= 4.0,
        "far.glb active triangle reduction {:.2}x < 4.0x target (active={} / lod0={})",
        far_sel.reduction_factor(),
        far_sel.active_triangles,
        far_sel.lod0_triangles
    );
    assert!(far_sel.active_triangles > 0, "far.glb must have visible triangles in wide camera");

    // Close-up camera 3 m from the front steps of far.glb: LOD 0 must automatically activate nearby
    // while the distant end of the 169 m stair remains simplified.
    let close_far_cam = Camera {
        pos: [0.0, 3.0, 1.5],
        target: [0.0, 20.0, 2.5],
        vfov: 52.0,
        focus: 5.0,
        aperture: 0.0,
        shift: [0.0, 0.0],
    };
    let close_far_sel = far_h.select_lod_clusters_with_transform(
        &close_far_cam,
        &far_xform,
        1920,
        1080,
        0.5,
        SelectOptions::default(),
    );
    assert!(
        close_far_sel.per_level_triangles[0] > 0,
        "close-up view of far.glb must activate LOD 0 near the camera: {:?}",
        close_far_sel.per_level_triangles
    );
    assert!(
        close_far_sel.active_triangles > far_sel.active_triangles,
        "close-up of far.glb ({}) should refine more than wide shot ({})",
        close_far_sel.active_triangles,
        far_sel.active_triangles
    );

    // Verify zero false backface culls on far.glb in object space.
    let far_cam_obj = far_xform.inverse_transform_point(wide_cam.pos).unwrap();
    let far_culled_all = assert_zero_false_backface_culls(&far_h, far_cam_obj);
    eprintln!("[far.glb] verified 0 false culls across {far_culled_all} backface-culled meshlets");

    // 2) man_walk_v3.glb (~285k triangles, multi-part character)
    let man_mesh = Mesh::read(&man_path).expect("read man_walk_v3.glb");
    let man_h = MeshletHierarchy::build(&man_mesh, MeshletConfig::default());
    let man_sum = man_h.summary();
    eprintln!(
        "[man_walk_v3.glb] tris={} parts={} levels={} meshlets={} groups={} build={:.3}s vram_meshlet={:.2}MB",
        man_sum.lod0_triangles,
        man_sum.parts,
        man_sum.levels,
        man_sum.total_meshlets,
        man_sum.total_groups,
        man_sum.build_seconds,
        man_sum.meshlet_bytes as f64 / 1e6,
    );
    assert_hierarchy_invariants(&man_h);

    // Wide shot hero placement (near stair) and 1/18-frame-height distance (~35 m from camera).
    let man_near_xform = MeshTransform::fit_box(
        man_mesh.bounds,
        [-0.12801, -0.1578, 0.90391],
        [1.06166, 0.67068, 1.81348],
        UPRIGHT,
    );
    let man_far_xform = MeshTransform::fit_box(
        man_mesh.bounds,
        [0.0, 22.0, 2.5],
        [1.06166, 0.67068, 1.81348],
        UPRIGHT,
    );
    let man_near = man_h.select_lod_clusters_with_transform(
        &wide_cam,
        &man_near_xform,
        1920,
        1080,
        0.5,
        SelectOptions::default(),
    );
    let man_far = man_h.select_lod_clusters_with_transform(
        &wide_cam,
        &man_far_xform,
        1920,
        1080,
        0.5,
        SelectOptions::default(),
    );
    let man_far_lin = man_h.select_lod_clusters_linear(
        &wide_cam,
        &man_far_xform,
        1920,
        1080,
        0.5,
        SelectOptions::default(),
    );
    assert_eq!(man_far.selected_meshlets, man_far_lin.selected_meshlets, "man_walk_v3.glb BVH != linear");

    eprintln!(
        "[man_walk_v3.glb @0.5px] near(12m)={} tris ({:.2}x) | far(34m, ~1/18 height)={} tris ({:.2}x)",
        man_near.active_triangles,
        man_near.reduction_factor(),
        man_far.active_triangles,
        man_far.reduction_factor(),
    );
    assert!(man_near.active_triangles > 0 && man_far.active_triangles > 0);
    assert!(
        man_far.active_triangles < man_near.active_triangles,
        "man at 34 m ({}) should have fewer active tris than at 12 m ({})",
        man_far.active_triangles,
        man_near.active_triangles
    );
    assert!(
        man_far.reduction_factor() >= 4.0,
        "man_walk_v3.glb at 1/18 frame height reduction {:.2}x < 4.0x",
        man_far.reduction_factor()
    );

    let man_cam_obj = man_far_xform.inverse_transform_point(wide_cam.pos).unwrap();
    let man_culled_all = assert_zero_false_backface_culls(&man_h, man_cam_obj);
    eprintln!("[man_walk_v3.glb] verified 0 false culls across {man_culled_all} backface-culled meshlets");
}

#[test]
fn pattern_seams_and_append_selected_triangles_preserve_original_corners() {
    let mut mesh = make_chamfered_stone_mesh(24, 2.0, 0.15);
    let n_a = mesh.corners.len() as u32;
    let t_a = mesh.triangles.len() as u32;
    let mut patterns: Vec<Vec3> = mesh
        .corners
        .iter()
        .map(|c| [c.place[0], c.place[1], 1.0])
        .collect();

    let mut second = make_chamfered_stone_mesh(24, 2.0, 0.15);
    for c in &mut second.corners {
        c.place[0] += 2.0;
    }
    for c in &second.corners {
        patterns.push([c.place[0], c.place[1], 2.0]);
    }
    mesh.corners.extend(second.corners);
    let t_b_first = mesh.triangles.len() as u32;
    mesh.triangles
        .extend(second.triangles.into_iter().map(|t| [t[0] + n_a, t[1] + n_a, t[2] + n_a]));
    let t_b = mesh.triangles.len() as u32 - t_b_first;
    mesh.parts = vec![
        Part {
            node: "stone_a".into(),
            material: 0,
            first: 0,
            count: t_a,
            cut: false,
        },
        Part {
            node: "stone_b".into(),
            material: 0,
            first: t_b_first,
            count: t_b,
            cut: false,
        },
    ];
    mesh.patterns = patterns;
    mesh.bounds = compute_bounds(&mesh.corners);

    let hier = MeshletHierarchy::build(&mesh, MeshletConfig::default());
    assert_hierarchy_invariants(&hier);

    let cam = Camera {
        pos: [1.0, -30.0, 2.0],
        target: [1.0, 0.0, 2.0],
        vfov: 40.0,
        focus: 30.0,
        aperture: 0.0,
        shift: [0.0, 0.0],
    };
    let sel = hier.select_lod_clusters(&cam, 1920, 1080, 0.5);
    assert!(sel.active_triangles > 0);

    let mut tris = Vec::new();
    let mut parts = Vec::new();
    let added = hier.append_selected_triangles(&sel.selected_meshlets, &mut tris, Some(&mut parts));
    assert_eq!(added, sel.active_triangles);
    assert_eq!(tris.len(), added);
    assert_eq!(parts.len(), added);

    for (&tri, &part) in tris.iter().zip(&parts) {
        let expected_key = if part == 0 { 1.0 } else { 2.0 };
        for v in tri {
            assert!((v as usize) < mesh.corners.len(), "corner index out of bounds: {v}");
            let pat_z = mesh.patterns[v as usize][2];
            assert!(
                (pat_z - expected_key).abs() < 1e-5,
                "part {part} triangle corner {v} leaked _RENDOM_PATTERN z={pat_z}, expected {expected_key}"
            );
        }
    }
}
