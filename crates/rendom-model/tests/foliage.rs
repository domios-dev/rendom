//! Focused tests for `rendom-model::foliage`: centre-line wind extraction, GLB round-trip,
//! area/cover preservation between near, middle clusters, and prefiltered far voxels.

use rendom_mesh::{Corner, Material, Mesh, Part, PlantKind};
use rendom_model::{FoliageOptions, build_foliage, write};

/// Builds a synthetic branching tree (vertical trunk + 4 boughs + 16 leaf cards) for deterministic testing.
fn make_synthetic_tree() -> Mesh {
    let mut corners = Vec::new();
    let mut triangles = Vec::new();

    // Helper: add a 4-sided tapered wood tube from p0 to p1.
    let mut add_tube = |p0: [f32; 3], p1: [f32; 3], r0: f32, r1: f32, segs: usize| {
        let dir = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt().max(1e-4);
        let az = [dir[0] / len, dir[1] / len, dir[2] / len];
        let hint = if az[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
        let ax = [
            az[1] * hint[2] - az[2] * hint[1],
            az[2] * hint[0] - az[0] * hint[2],
            az[0] * hint[1] - az[1] * hint[0],
        ];
        let axl = (ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]).sqrt().max(1e-4);
        let ax = [ax[0] / axl, ax[1] / axl, ax[2] / axl];
        let ay = [
            az[1] * ax[2] - az[2] * ax[1],
            az[2] * ax[0] - az[0] * ax[2],
            az[0] * ax[1] - az[1] * ax[0],
        ];
        let mut rings = Vec::new();
        for s in 0..=segs {
            let t = s as f32 / segs as f32;
            let c = [p0[0] + dir[0] * t, p0[1] + dir[1] * t, p0[2] + dir[2] * t];
            let r = r0 * (1.0 - t) + r1 * t;
            let mut ring = [0u32; 4];
            for k in 0..4 {
                let ang = k as f32 * std::f32::consts::FRAC_PI_2;
                let (sn, cs) = ang.sin_cos();
                let n = [ax[0] * cs + ay[0] * sn, ax[1] * cs + ay[1] * sn, ax[2] * cs + ay[2] * sn];
                let place = [c[0] + n[0] * r, c[1] + n[1] * r, c[2] + n[2] * r];
                let id = corners.len() as u32;
                corners.push(Corner { place, normal: n, uv: [k as f32 * 0.25, t], colour: [1.0; 4] });
                ring[k] = id;
            }
            rings.push(ring);
        }
        for s in 0..segs {
            let r_a = rings[s];
            let r_b = rings[s + 1];
            for k in 0..4 {
                let kn = (k + 1) % 4;
                triangles.push([r_a[k], r_a[kn], r_b[kn]]);
                triangles.push([r_a[k], r_b[kn], r_b[k]]);
            }
        }
    };

    // Trunk + 4 primary boughs.
    add_tube([0.0, 0.0, 0.0], [0.0, 0.0, 2.2], 0.20, 0.12, 8);
    let bough_tips = [
        [1.2, 0.2, 3.0],
        [-1.1, 0.4, 3.1],
        [0.3, 1.2, 2.9],
        [-0.2, -1.2, 3.0],
    ];
    for tip in bough_tips {
        add_tube([0.0, 0.0, 1.8], tip, 0.08, 0.03, 5);
    }
    let wood_tris = triangles.len() as u32;

    // 24 foliage cards clustered around the 4 bough tips.
    for (bi, tip) in bough_tips.iter().enumerate() {
        for li in 0..6 {
            let ang = (bi * 6 + li) as f32 * 1.1;
            let (sn, cs) = ang.sin_cos();
            let off = [cs * 0.35, sn * 0.35, (li as f32 - 2.5) * 0.14];
            let base = [tip[0] + off[0] * 0.4, tip[1] + off[1] * 0.4, tip[2] + off[2] * 0.4];
            let end = [tip[0] + off[0] * 1.4, tip[1] + off[1] * 1.4, tip[2] + off[2] * 1.4 + 0.15];
            let side = [-sn * 0.24, cs * 0.24, 0.06];
            let i0 = corners.len() as u32;
            corners.push(Corner { place: base, normal: [0.0, 0.0, 1.0], uv: [0.0, 0.0], colour: [1.0; 4] });
            corners.push(Corner { place: [base[0] + side[0], base[1] + side[1], base[2] + side[2]], normal: [0.0, 0.0, 1.0], uv: [1.0, 0.0], colour: [1.0; 4] });
            corners.push(Corner { place: [end[0] + side[0], end[1] + side[1], end[2] + side[2]], normal: [0.0, 0.0, 1.0], uv: [1.0, 1.0], colour: [1.0; 4] });
            corners.push(Corner { place: end, normal: [0.0, 0.0, 1.0], uv: [0.0, 1.0], colour: [1.0; 4] });
            triangles.push([i0, i0 + 1, i0 + 2]);
            triangles.push([i0, i0 + 2, i0 + 3]);
        }
    }
    let fol_tris = triangles.len() as u32 - wood_tris;

    let bounds = corners.iter().fold(
        [[f32::INFINITY; 3], [f32::NEG_INFINITY; 3]],
        |[lo, hi], c| {
            [
                std::array::from_fn(|i| lo[i].min(c.place[i])),
                std::array::from_fn(|i| hi[i].max(c.place[i])),
            ]
        },
    );

    Mesh {
        corners,
        triangles,
        parts: vec![
            Part { node: "bark".into(), material: 0, first: 0, count: wood_tris, cut: false },
            Part { node: "leaf_cards".into(), material: 1, first: wood_tris, count: fol_tris, cut: false },
        ],
        materials: vec![
            Material { name: "bark".into(), colour: [0.22, 0.16, 0.11, 1.0], rough: 0.9, ..Material::default() },
            Material { name: "leaves".into(), colour: [0.18, 0.34, 0.14, 1.0], rough: 0.65, cut: Some(0.5), ..Material::default() },
        ],
        pictures: Vec::new(),
        bounds,
        moments: Vec::new(),
        patterns: Vec::new(),
        skeleton: None,
        foliage: None,
        ignored: Vec::new(),
    }
}

#[test]
fn foliage_build_roundtrips_glb_and_keeps_cover_across_levels() {
    let tree = make_synthetic_tree();
    let opts = FoliageOptions {
        kind: PlantKind::Tree,
        wood: "olive".into(),
        build_middle: true,
        middle_ratio: 0.4,
        build_voxels: true,
        voxel_grid: 16,
        build_impostor: true,
        impostor_grid: 4,
        impostor_tile: 32,
        ..FoliageOptions::default()
    };

    let (built, report) = build_foliage(&tree, &opts);
    assert!(report.branches >= 2, "expected trunk + boughs, got {}", report.branches);
    assert!(report.middle_triangles > 0 && report.middle_triangles < report.near_triangles);
    assert!(
        (0.75..=1.25).contains(&report.middle_area_ratio),
        "middle area ratio drifted: {}",
        report.middle_area_ratio
    );
    assert!(report.voxel_count > 10, "expected occupied crown voxels, got {}", report.voxel_count);
    assert!(
        (0.85..=1.15).contains(&report.voxel_area_ratio),
        "voxel silhouette coverage drifted: {}",
        report.voxel_area_ratio
    );
    assert!(
        report.storm_edge_p99_pct <= 5.0
            && report.storm_edge_max_pct <= 5.0
            && report.storm_area_p99_pct <= 5.0
            && report.storm_area_max_pct <= 5.0
            && report.storm_attach_max_mm <= 5.0
            && report.storm_stretch_ok,
        "storm audit failed: edge p99={:.2}% max={:.2}%, area p99={:.2}% max={:.2}%, attach max={:.2}mm",
        report.storm_edge_p99_pct,
        report.storm_edge_max_pct,
        report.storm_area_p99_pct,
        report.storm_area_max_pct,
        report.storm_attach_max_mm,
    );

    // Round-trip through GLB file on disk and verify wind map + branches + LODs survive identically!
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tree_foliage.glb");
    write(&path, &built).unwrap();
    let reloaded = Mesh::read(&path).unwrap();
    let fol = reloaded.foliage.as_ref().expect("foliage metadata survived GLB round-trip");
    assert_eq!(fol.species.wood, "olive");
    assert_eq!(fol.branches.len(), report.branches);
    assert_eq!(fol.corners.len(), reloaded.corners.len());
    assert!(fol.middle.is_some(), "middle LOD survived GLB round-trip");
    assert!(fol.voxels.is_some(), "voxel LOD survived GLB round-trip");
    assert!(fol.impostor.is_some(), "impostor LOD survived GLB round-trip");
    assert_eq!(fol.voxels.as_ref().unwrap().voxels.len(), report.voxel_count);
}
