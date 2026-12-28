use rendom_model::{
    BallParams, BallPolyhedron, HeightImage, ModelMaterialSpec, ModelSpec, PartSpec, Primitive,
    ReliefApplyOptions, ReliefCompressOptions, ReliefModelInput, ReliefSurface, Repeat,
    apply_relief_to_mesh, bake_ball_leather_maps, build_parts, build_relief_mesh, check,
    judge_model, maps, models_to_relief_height, triangle_quality, write,
};

fn football_spec(subdivisions: u32) -> ModelSpec {
    let mut part = PartSpec::board("football", [0.22, 0.22, 0.22]);
    part.primitive = Primitive::Ball {
        radius_m: 0.11,
        polyhedron: BallPolyhedron::TruncatedIcosahedron,
        subdivisions,
        seam_width_mm: 7.0,
        seam_depth_mm: 2.2,
        dome_mm: 3.2,
        frequency: 2,
        alt_material_id: Some(1),
    };
    part.at_m = [0.0, 0.0, 0.11];
    ModelSpec {
        name: format!("football_s{subdivisions}"),
        uv_size: Some(2048),
        uv_texels_per_metre: None,
        grain: Some("leather".into()),
        materials: vec![
            ModelMaterialSpec {
                id: 0,
                name: Some("white_leather".into()),
                colour: [0.76, 0.74, 0.69],
                roughness: 0.44,
                metallic: 0.0,
            },
            ModelMaterialSpec {
                id: 1,
                name: Some("black_leather".into()),
                colour: [0.032, 0.033, 0.036],
                roughness: 0.40,
                metallic: 0.0,
            },
        ],
        parts: vec![part],
    }
}

#[test]
fn football_near_and_far_pass_check_with_zero_stars_zero_razors_and_two_materials() {
    let near_spec = football_spec(5);
    let (near, near_rep) = build_parts(&near_spec).unwrap();
    assert_eq!(near_rep.triangles, 9000);
    assert!(near_rep.triangles <= 12000);
    assert_eq!(near.materials.len(), 2);
    assert_eq!(near.parts.len(), 2);

    let near_check = check(&near, 2048);
    let near_qual = triangle_quality(&near, None).unwrap();
    let near_verdict = judge_model(&near, &near_check, &near_qual, false);
    assert!(near_check.closed, "near football must be closed: {near_check:?}");
    assert_eq!(near_check.boundary_edges, 0);
    assert_eq!(near_check.non_manifold_edges, 0);
    assert_eq!(near_check.non_manifold_vertices, 0);
    assert_eq!(near_check.euler_characteristic, 2);
    assert_eq!(near_check.uv_overlap_pairs, 0);
    assert_eq!(near_check.uv_outside_faces, 0);
    assert_eq!(near_check.hard_edges.razor_m, 0.0, "razor edges: {:?}", near_check.hard_edges);
    assert_eq!(near_qual.stars, 0, "stars: {near_qual:?}");
    assert_eq!(near_qual.sliver_fans, 0, "sliver fans: {near_qual:?}");
    assert!(near_qual.smallest_angle_degrees >= 15.0, "min angle: {}", near_qual.smallest_angle_degrees);
    assert!(near_verdict.accepted, "verdict rejected: {:?}", near_verdict.reasons);
    // Size must be 22 cm diameter (0.22 m).
    for axis in 0..3 {
        assert!((near_check.size_m[axis] - 0.22).abs() < 0.008, "size {:?}", near_check.size_m);
    }

    let far_spec = football_spec(2);
    let (far, far_rep) = build_parts(&far_spec).unwrap();
    assert_eq!(far_rep.triangles, 1440);
    assert!(far_rep.triangles <= 1500);
    let far_check = check(&far, 1024);
    let far_qual = triangle_quality(&far, None).unwrap();
    let far_verdict = judge_model(&far, &far_check, &far_qual, false);
    assert!(far_check.closed);
    assert_eq!(far_check.euler_characteristic, 2);
    assert_eq!(far_check.hard_edges.razor_m, 0.0, "far razors: {:?}", far_check.hard_edges);
    assert_eq!(far_qual.stars, 0);
    assert_eq!(far_qual.sliver_fans, 0);
    assert!(far_verdict.accepted, "far verdict rejected: {:?}", far_verdict.reasons);
}

#[test]
fn ball_supports_cube_dodecahedron_and_geodesic_polyhedra() {
    for (poly, subs, expected_tris) in [
        (BallPolyhedron::Cube, 3, 6 * 4 * 9 * 2),
        (BallPolyhedron::Dodecahedron, 3, 12 * 5 * 9 * 2),
        (BallPolyhedron::Geodesic, 2, 80 * 3 * 4 * 2),
    ] {
        let mut part = PartSpec::board("poly_ball", [0.22; 3]);
        part.primitive = Primitive::Ball {
            radius_m: 0.11,
            polyhedron: poly,
            subdivisions: subs,
            seam_width_mm: 6.0,
            seam_depth_mm: 1.8,
            dome_mm: 2.5,
            frequency: 2,
            alt_material_id: Some(1),
        };
        let spec = ModelSpec {
            name: "poly".into(),
            uv_size: Some(1024),
            uv_texels_per_metre: None,
            grain: None,
            materials: Vec::new(),
            parts: vec![part],
        };
        let (mesh, rep) = build_parts(&spec).unwrap();
        assert_eq!(rep.triangles, expected_tris, "poly {poly:?}");
        let chk = check(&mesh, 1024);
        let qual = triangle_quality(&mesh, None).unwrap();
        assert!(chk.closed, "poly {poly:?} not closed: {chk:?}");
        assert_eq!(chk.euler_characteristic, 2, "poly {poly:?}");
        assert_eq!(chk.uv_overlap_pairs, 0, "poly {poly:?}");
        assert_eq!(chk.hard_edges.razor_m, 0.0, "poly {poly:?} razors: {:?}", chk.hard_edges);
        assert_eq!(qual.stars, 0, "poly {poly:?} stars: {qual:?}");
    }
}

#[test]
fn football_leather_maps_bake_and_transfer_to_far_weight() {
    let dir = tempfile::tempdir().unwrap();
    let near_spec = football_spec(5);
    let (near_raw, _) = build_parts(&near_spec).unwrap();
    let params = BallParams {
        radius_m: 0.11,
        polyhedron: BallPolyhedron::TruncatedIcosahedron,
        subdivisions: 5,
        seam_width_mm: 7.0,
        seam_depth_mm: 2.2,
        dome_mm: 3.2,
        frequency: 2,
        primary_material: 0,
        alt_material: Some(1),
    };
    let near_mapped = bake_ball_leather_maps(
        &near_raw,
        &params,
        [0.0, 0.0, 0.11],
        [0.0, 0.0, 0.0],
        256,
        4,
        &dir.path().join("maps_near"),
    )
    .unwrap();
    assert_eq!(near_mapped.materials.len(), 2);
    assert!(near_mapped.materials[0].normal_picture.is_some());
    assert!(near_mapped.materials[0].colour_picture.is_some());
    assert!(near_mapped.materials[0].rough_picture.is_some());
    write(&dir.path().join("near.glb"), &near_mapped).unwrap();

    let far_spec = football_spec(2);
    let (far_raw, _) = build_parts(&far_spec).unwrap();
    let (far_mapped, map_rep) = maps(
        &near_mapped,
        &far_raw,
        256,
        4,
        &dir.path().join("maps_far"),
    )
    .unwrap();
    assert!(map_rep.covered_texels > 0);
    assert_eq!(far_mapped.materials.len(), 2);
    write(&dir.path().join("far.glb"), &far_mapped).unwrap();
}

#[test]
fn fluted_shaft_acanthus_leaf_and_volute_are_closed_star_free_and_bevelled() {
    let mut shaft = PartSpec::board("shaft", [0.44, 0.44, 2.2]);
    shaft.primitive = Primitive::FlutedShaft {
        bottom_radius_m: 0.22,
        top_radius_m: 0.188,
        height_m: 2.2,
        entasis_mm: 10.0,
        flutes: 24,
        flute_depth_mm: 13.0,
        fillet_share: 0.22,
        end_margin_m: 0.06,
        end_round_m: 0.045,
        samples_per_flute: 6,
        axial_rings: 24,
        chip_seed: 7,
        chip_breaks: 3,
    };
    shaft.bevel_mm = 6.0;

    let mut leaf = PartSpec::board("acanthus", [0.15, 0.15, 0.26]);
    leaf.primitive = Primitive::Leaf {
        height_m: 0.26,
        width_m: 0.145,
        thickness_mm: 20.0,
        curl_deg: 82.0,
        outward_lean_m: 0.055,
        lobes: 7,
        vein_depth_mm: 7.5,
        cup_radius_m: 0.20,
        subdivisions_u: 10,
        subdivisions_v: 14,
        height_png: None,
        normal_png: None,
    };
    leaf.at_m = [0.0, 0.0, 1.3];
    leaf.repeat = Some(Repeat::Ring {
        count: 8,
        radius_m: 0.19,
        start_deg: 0.0,
    });

    let mut volute = PartSpec::board("volute", [0.1, 0.1, 0.2]);
    volute.primitive = Primitive::Volute {
        start_radius_m: 0.024,
        end_radius_m: 0.011,
        stem_height_m: 0.20,
        stem_reach_m: 0.10,
        spiral_radius_m: 0.048,
        scroll_turns: 1.35,
        sides: 8,
        steps: 22,
    };
    volute.at_m = [0.0, 0.0, 1.45];
    volute.repeat = Some(Repeat::Ring {
        count: 4,
        radius_m: 0.17,
        start_deg: 45.0,
    });

    let spec = ModelSpec {
        name: "column_parts".into(),
        uv_size: Some(2048),
        uv_texels_per_metre: None,
        grain: Some("stone".into()),
        materials: Vec::new(),
        parts: vec![shaft, leaf, volute],
    };
    let (mesh, rep) = build_parts(&spec).unwrap();
    assert_eq!(rep.part_count, 1 + 8 + 4);
    let chk = check(&mesh, 2048);
    let qual = triangle_quality(&mesh, None).unwrap();
    let verd = judge_model(&mesh, &chk, &qual, false);
    assert!(chk.closed, "column parts not closed: {chk:?}");
    assert_eq!(chk.uv_overlap_pairs, 0, "uv overlaps: {chk:?} parts={:?}", rep.parts.iter().map(|p| (&p.name, p.triangle_count)).collect::<Vec<_>>());
    assert_eq!(chk.uv_outside_faces, 0);
    assert!(chk.hard_edges.razor_percent < 1.0, "razors: {:?}", chk.hard_edges);
    assert_eq!(qual.stars, 0, "stars: {qual:?}");
    assert_eq!(qual.flat_stars, 0);
    assert!(verd.accepted, "verdict: {:?}", verd.reasons);
}

#[test]
fn relief_pipeline_works_from_3d_models_and_16bit_height_on_plate_cylinder_and_mesh() {
    let dir = tempfile::tempdir().unwrap();

    // Build two simple 3D figure-like models from parts standing in a row.
    let make_fig = |name: &str| {
        let mut torso = PartSpec::board("torso", [0.24, 0.16, 0.50]);
        torso.bevel_mm = 18.0;
        torso.at_m = [0.0, 0.0, 0.55];
        let mut head = PartSpec::board("head", [0.16, 0.16, 0.20]);
        head.primitive = Primitive::Knob {
            radius_m: [0.08, 0.09, 0.10],
            segments: 4,
        };
        head.at_m = [0.0, 0.0, 0.92];
        let spec = ModelSpec {
            name: name.into(),
            uv_size: Some(512),
            uv_texels_per_metre: None,
            grain: None,
            materials: Vec::new(),
            parts: vec![torso, head],
        };
        build_parts(&spec).unwrap().0
    };
    let f1 = make_fig("fig1");
    let f2 = make_fig("fig2");

    // 1. Compress 3D models into a bas-relief height image and round-trip through 16-bit PNG.
    let h_img = models_to_relief_height(
        &[
            ReliefModelInput {
                mesh: f1,
                clip: None,
                time_fraction: 0.0,
                yaw_deg: 10.0,
                scale: 1.0,
                mirror_x: false,
                depth_offset_m: 0.0,
                x_offset_m: 0.0,
                z_offset_m: 0.0,
            },
            ReliefModelInput {
                mesh: f2,
                clip: None,
                time_fraction: 0.0,
                yaw_deg: -12.0,
                scale: 1.0,
                mirror_x: false,
                depth_offset_m: 0.0,
                x_offset_m: 0.0,
                z_offset_m: 0.0,
            },
        ],
        256,
        128,
        0.15,
        &ReliefCompressOptions::default(),
    )
    .unwrap();
    let h_path = dir.path().join("frieze.png");
    h_img.write_png16(&h_path).unwrap();
    let h_loaded = HeightImage::read_png16(&h_path).unwrap();
    assert_eq!((h_loaded.width, h_loaded.height), (256, 128));
    // Clean background plane at corners must be 0; foreground must have substantial height.
    assert_eq!(h_loaded.values[0], 0.0);
    let max_h = h_loaded.values.iter().copied().fold(0.0_f32, f32::max);
    assert!(max_h > 0.8, "max relief height too low: {max_h}");

    let apply = ReliefApplyOptions {
        depth_mm: 16.0,
        displace_share: 0.80,
        macro_blur_px: 2.0,
        map_size: 256,
        ..ReliefApplyOptions::default()
    };

    // 2. Lay onto flat bevelled Plate.
    let plate_surf = ReliefSurface::Plate {
        width_m: 1.0,
        height_m: 0.6,
        thickness_m: 0.08,
        bevel_mm: 8.0,
        subdivisions_x: 48,
        subdivisions_z: 32,
    };
    let (plate_mesh, plate_rep) =
        build_relief_mesh(&h_loaded, &plate_surf, &apply, Some(&dir.path().join("maps_plate")))
            .unwrap();
    assert!(plate_rep.max_displacement_mm > 5.0);
    let p_chk = check(&plate_mesh, 256);
    let p_qual = triangle_quality(&plate_mesh, None).unwrap();
    assert!(p_chk.closed, "plate not closed: {p_chk:?}");
    assert_eq!(p_chk.hard_edges.razor_m, 0.0, "plate razors: {:?}", p_chk.hard_edges);
    assert_eq!(p_qual.stars, 0, "plate stars: {p_qual:?}");
    assert_eq!(p_chk.uv_overlap_pairs, 0);

    // 3. Lay onto 360-degree Cylinder drum.
    let cyl_surf = ReliefSurface::Cylinder {
        bottom_radius_m: 0.22,
        top_radius_m: 0.215,
        height_m: 0.72,
        band_margin_m: 0.045,
        bevel_mm: 6.0,
        subdivisions_u: 64,
        subdivisions_v: 32,
        tile_x: 1,
    };
    let (cyl_mesh, cyl_rep) =
        build_relief_mesh(&h_loaded, &cyl_surf, &apply, Some(&dir.path().join("maps_cyl")))
            .unwrap();
    assert!(cyl_rep.max_displacement_mm > 5.0);
    let c_chk = check(&cyl_mesh, 256);
    let c_qual = triangle_quality(&cyl_mesh, None).unwrap();
    assert!(c_chk.closed, "cyl not closed: {c_chk:?}");
    assert_eq!(c_chk.hard_edges.razor_m, 0.0, "cyl razors: {:?}", c_chk.hard_edges);
    assert_eq!(c_qual.stars, 0, "cyl stars: {c_qual:?}");
    assert_eq!(c_chk.uv_overlap_pairs, 0);

    // 4. Lay onto an arbitrary UV-charted Mesh (subdivided bevelled board).
    let mut target_part = PartSpec::board("slab", [0.8, 0.12, 0.6]);
    target_part.bevel_mm = 10.0;
    target_part.subdivisions = Some([16, 2, 12]);
    let (target_mesh, _) = build_parts(&ModelSpec {
        name: "slab".into(),
        uv_size: Some(256),
        uv_texels_per_metre: None,
        grain: None,
        materials: Vec::new(),
        parts: vec![target_part],
    })
    .unwrap();
    let (mesh_rel, mesh_rep) = apply_relief_to_mesh(&target_mesh, &h_loaded, &apply, None).unwrap();
    assert!(mesh_rep.triangles == target_mesh.triangles.len());
    let m_chk = check(&mesh_rel, 256);
    assert!(m_chk.closed, "mesh relief not closed: {m_chk:?}");
    assert!(mesh_rel.materials[0].normal_picture.is_some());
}

#[test]
fn relief_tilted_disc_and_thin_bar_keep_sub_half_mm_outline_without_shadow_spikes() {
    // Synthetic height image with two silhouette-aliasing stress shapes:
    // 1. A tilted ellipse (disc) rotated 32 deg on the left half.
    // 2. A thin bar rotated -28 deg on the right half.
    let (w, h) = (1024u32, 512u32);
    let mut vals = vec![0.0_f32; (w * h) as usize];
    let plate_w = 1.40_f32;
    let plate_h = 0.70_f32;
    let bevel_m = 0.008_f32;
    let iw = 0.5 * plate_w - bevel_m;
    let ih = 0.5 * plate_h - bevel_m;

    let disc_center = (-0.30_f32, 0.0_f32);
    let (ds, dc) = 32.0_f32.to_radians().sin_cos();
    let (ra, rb) = (0.19_f32, 0.11_f32);

    let bar_center = (0.28_f32, 0.0_f32);
    let (bs, bc) = (-28.0_f32).to_radians().sin_cos();
    let (bar_hl, bar_hw) = (0.22_f32, 0.028_f32);

    let analytic_sdf = |x: f32, z: f32| -> f32 {
        let dx = x - disc_center.0;
        let dz = z - disc_center.1;
        let lx = dx * dc + dz * ds;
        let lz = -dx * ds + dz * dc;
        let k0 = (lx / ra).hypot(lz / rb);
        let k1 = (lx / (ra * ra)).hypot(lz / (rb * rb)).max(1e-6);
        let d_disc = if k0 > 1e-6 { k0 * (k0 - 1.0) / k1 } else { -rb };

        let bx = x - bar_center.0;
        let bz = z - bar_center.1;
        let ux = (bx * bc + bz * bs).abs() - bar_hl;
        let uz = (-bx * bs + bz * bc).abs() - bar_hw;
        let d_bar = ux.max(0.0).hypot(uz.max(0.0)) + ux.max(uz).min(0.0);

        d_disc.min(d_bar)
    };

    let ramp_m = 0.004_f32;
    for y in 0..h {
        let vz = 1.0 - (y as f32 + 0.5) / h as f32;
        let z = -ih + 2.0 * ih * vz;
        for x in 0..w {
            let ux = (x as f32 + 0.5) / w as f32;
            let px = -iw + 2.0 * iw * ux;
            let sd = analytic_sdf(px, z);
            let t = ((-sd) / ramp_m).clamp(0.0, 1.0);
            vals[(y * w + x) as usize] = t * t * (3.0 - 2.0 * t);
        }
    }

    let himg = HeightImage {
        width: w,
        height: h,
        values: vals,
    };
    let surface = ReliefSurface::Plate {
        width_m: plate_w,
        height_m: plate_h,
        thickness_m: 0.08,
        bevel_mm: 8.0,
        subdivisions_x: 112,
        subdivisions_z: 56,
    };
    let opts = ReliefApplyOptions {
        depth_mm: 16.0,
        macro_blur_px: 2.0,
        map_size: 512,
        ..ReliefApplyOptions::default()
    };
    let (mesh, rep) = build_relief_mesh(&himg, &surface, &opts, None).expect("build test plate");
    assert!(rep.max_displacement_mm > 8.0, "disc and bar must displace cleanly");

    let c = check(&mesh, 512);
    let q = triangle_quality(&mesh, None).expect("quality");
    assert!(c.closed, "tilted disc+bar plate must be closed");
    assert_eq!(q.stars, 0, "tilted disc+bar plate must have 0 stars");
    assert_eq!(c.degenerate_faces, 0, "no degenerate faces from vertex snapping");

    let ht = 0.04_f32;
    let iso_sd = -0.195 * ramp_m;
    let mut foot_errors_mm = Vec::new();
    let mut spike_triangles = 0usize;
    let low_sun = rendom_core::math::normalize([-0.92, -0.30, 0.25]);
    for &[a, b, c_idx] in &mesh.triangles {
        let pa = mesh.corners[a as usize].place;
        let pb = mesh.corners[b as usize].place;
        let pc = mesh.corners[c_idx as usize].place;
        if pa[1] > -ht + 0.0005 || pb[1] > -ht + 0.0005 || pc[1] > -ht + 0.0005 {
            continue;
        }
        let da = (-ht - pa[1]) * 1000.0;
        let db = (-ht - pb[1]) * 1000.0;
        let dc_m = (-ht - pc[1]) * 1000.0;
        let n = rendom_core::math::normalize(rendom_core::math::cross(
            rendom_core::math::sub(pb, pa),
            rendom_core::math::sub(pc, pa),
        ));
        assert!(n[1] < -0.15, "no vertical/folded shadow-spike triangles on relief face: {n:?}");
        if rendom_core::math::dot(n, low_sun) < -0.75 {
            spike_triangles += 1;
        }
        for (p_lo, d_lo, d_hi) in [
            (pa, da, db.max(dc_m)),
            (pb, db, da.max(dc_m)),
            (pc, dc_m, da.max(db)),
        ] {
            if d_lo < 0.1 && d_hi > 1.5 {
                let err_mm = (analytic_sdf(p_lo[0], p_lo[2]) - iso_sd).abs() * 1000.0;
                foot_errors_mm.push(err_mm);
            }
        }
    }
    assert!(!foot_errors_mm.is_empty(), "must detect silhouette foot vertices");
    foot_errors_mm.sort_by(|a, b| a.total_cmp(b));
    let median_err = foot_errors_mm[foot_errors_mm.len() / 2];
    assert!(
        median_err < 0.5,
        "silhouette outline median deviation must be < 0.5 mm at 1.4 m plate size, got {median_err:.3} mm"
    );
    assert_eq!(
        spike_triangles, 0,
        "no extreme dark shadow-spike faces at low raking sun"
    );
}
