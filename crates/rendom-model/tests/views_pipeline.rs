use rendom_mesh::{Corner, Material, Mesh, Part};
use rendom_model::{
    BodyJoint, BodySpec, DetailViewInput, FromViewsMethod, FromViewsOptions, RgbaImage,
    ViewMapsOptions, ViewsInOptions, align_view_to_mask, check, check_opened_edges,
    clean_heavy_refined, extract_hf_detail, from_views_hull, from_views_skeleton, judge_model,
    maps, mask_iou, project_views_to_maps, project_views_to_maps_with_details, raking_light_sheet,
    read_rgba_png, read_views_manifest, render_views, render_views_in_box, triangle_quality,
    unwrap, views_in, write,
};
use std::collections::BTreeMap;

fn save_rgba(path: &std::path::Path, w: u32, h: u32, pixels: &[u8]) {
    let mut bytes = Vec::new();
    let mut enc = png::Encoder::new(&mut bytes, w, h);
    enc.set_color(png::ColorType::Rgba);
    let mut writer = enc.write_header().unwrap();
    writer.write_image_data(pixels).unwrap();
    writer.finish().unwrap();
    std::fs::write(path, bytes).unwrap();
}

/// Synthetic 5-view turnaround of a sphere/ellipsoid on #00FF00 ground with
/// two interior muted-green "eyes" on the front view to verify border flood-fill
/// preserves interior green features.
fn make_synthetic_turnaround(path: &std::path::Path) {
    let w = 640u32;
    let h = 160u32;
    let mut px = vec![0u8; (w * h * 4) as usize];
    for p in px.chunks_exact_mut(4) {
        p.copy_from_slice(&[0, 255, 0, 255]);
    }
    // 5 views in a horizontal row: front, side, back, 3/4, top.
    let centers = [
        (64.0_f32, 80.0_f32, 26.0_f32, 42.0_f32),  // front (narrower)
        (192.0, 80.0, 42.0, 42.0),                 // side (longer)
        (320.0, 80.0, 26.0, 42.0),                 // back
        (448.0, 80.0, 35.0, 42.0),                 // front_right
        (576.0, 80.0, 26.0, 42.0),                 // top
    ];
    for (vi, &(cx, cy, rx, ry)) in centers.iter().enumerate() {
        for y in 0..h {
            for x in 0..w {
                let dx = (x as f32 - cx) / rx;
                let dy = (y as f32 - cy) / ry;
                if dx * dx + dy * dy <= 1.0 {
                    let i = 4 * (y * w + x) as usize;
                    let stripe = if ((x + y) / 6) % 2 == 0 { 165 } else { 115 };
                    px[i] = stripe;
                    px[i + 1] = stripe - 20;
                    px[i + 2] = stripe - 40;
                    px[i + 3] = 255;
                }
            }
        }
        // Add muted green "eyes" inside the front view silhouette.
        if vi == 0 {
            for ex in [cx - 8.0, cx + 8.0] {
                for y in 68..76 {
                    for x in (ex as u32 - 3)..=(ex as u32 + 3) {
                        let i = 4 * (y * w + x) as usize;
                        px[i] = 85;
                        px[i + 1] = 155;
                        px[i + 2] = 60;
                        px[i + 3] = 255;
                    }
                }
            }
        }
    }
    save_rgba(path, w, h, &px);
}

#[test]
fn views_in_cuts_five_views_and_preserves_interior_green_eyes() {
    let dir = tempfile::tempdir().unwrap();
    let sheet = dir.path().join("sheet.png");
    make_synthetic_turnaround(&sheet);
    let out = dir.path().join("views_in");
    let opts = ViewsInOptions {
        size: 128,
        height_m: 0.40,
        ..ViewsInOptions::default()
    };
    let manifest = views_in(&sheet, &out, &opts).unwrap();
    assert_eq!(manifest.views.len(), 5);
    assert!(manifest.consistency.standing_height_spread_pct < 2.0);
    assert!(manifest.consistency.front_back_width_diff_pct.unwrap() < 2.0);
    // Front mask must be solid inside (no holes punched out where green eyes sat).
    let front_mask = rendom_model::read_rgba_png(&out.join("front-mask.png")).unwrap();
    let center = front_mask.pixel(64, 60);
    assert_eq!(center[0], 255, "interior of front view must remain solid");
}

#[test]
fn outline_agreement_rejects_below_097_and_repairs_small_shift() {
    let size = 128usize;
    let mut geom_mask = vec![false; size * size];
    let mut shifted_px = vec![0u8; size * size * 4];
    let mut wrong_px = vec![0u8; size * size * 4];
    for y in 0..size {
        for x in 0..size {
            let i = y * size + x;
            let dx = x as f32 - 64.0;
            let dy = y as f32 - 64.0;
            if dx * dx + dy * dy <= 34.0 * 34.0 {
                geom_mask[i] = true;
            }
            // Small 3-pixel shift (fails raw 0.97, repaired by warp).
            let sdx = x as f32 - 67.0;
            let sdy = y as f32 - 66.0;
            if sdx * sdx + sdy * sdy <= 34.0 * 34.0 {
                shifted_px[4 * i..4 * i + 4].copy_from_slice(&[180, 120, 90, 255]);
            }
            // Wildly different narrow rectangle (must stay rejected even with warp).
            if (x as i32 - 64).abs() <= 14 && (y as i32 - 64).abs() <= 45 {
                wrong_px[4 * i..4 * i + 4].copy_from_slice(&[180, 120, 90, 255]);
            }
        }
    }
    let shifted_img = RgbaImage {
        width: size as u32,
        height: size as u32,
        pixels: shifted_px,
    };
    let (_, no_warp) = align_view_to_mask("front", &geom_mask, &shifted_img, 0.97, false, 0.04).unwrap();
    assert!(no_warp.raw_iou < 0.97, "raw shifted IoU was {}", no_warp.raw_iou);
    assert!(!no_warp.accepted);

    let (_, with_warp) = align_view_to_mask("front", &geom_mask, &shifted_img, 0.97, true, 0.05).unwrap();
    assert!(with_warp.warped);
    assert!(
        with_warp.warped_iou >= 0.97,
        "warped IoU {} should recover >= 0.97",
        with_warp.warped_iou
    );
    assert!(with_warp.accepted);

    let wrong_img = RgbaImage {
        width: size as u32,
        height: size as u32,
        pixels: wrong_px,
    };
    let (_, bad) = align_view_to_mask("front", &geom_mask, &wrong_img, 0.97, true, 0.04).unwrap();
    assert!(!bad.accepted, "wrong shape must remain rejected (got IoU {})", bad.warped_iou);
}

#[test]
fn hf_normal_extraction_strips_broad_form_and_keeps_fine_detail() {
    let size = 96usize;
    let mask = vec![true; size * size];
    // Neutral flat grey colour.
    let mut colour = vec![128u8; size * size * 4];
    for p in colour.chunks_exact_mut(4) {
        p[3] = 255;
    }
    // Generated normal map with HUGE broad low-frequency tilt (+0.6 X across whole surface)
    // plus a single sharp 2-pixel fine vertical groove in the middle.
    let mut gen_norm = vec![0u8; size * size * 4];
    for y in 0..size {
        for x in 0..size {
            let i = 4 * (y * size + x);
            let broad_nx = 0.55_f32;
            let fine_nx = if x == 48 { 0.35 } else if x == 49 { -0.35 } else { 0.0 };
            let nx = (broad_nx + fine_nx).clamp(-0.95, 0.95);
            let nz = (1.0 - nx * nx).max(0.05).sqrt();
            gen_norm[i] = ((0.5 * (nx + 1.0)) * 255.0) as u8;
            gen_norm[i + 1] = 128;
            gen_norm[i + 2] = ((0.5 * (nz + 1.0)) * 255.0) as u8;
            gen_norm[i + 3] = 255;
        }
    }
    let (slopes, _) = extract_hf_detail(&colour, Some(&gen_norm), &mask, size, 8, 0.0, 1.0);
    // Away from the fine groove, broad form must be completely stripped (~0).
    let away_abs = slopes[48 * size + 24][0].abs();
    assert!(
        away_abs < 0.02,
        "broad normal tilt leaked through high-pass filter: {away_abs}"
    );
    // Right at the sharp groove, high-frequency signal must remain strong.
    let groove_signal = (slopes[48 * size + 48][0] - slopes[48 * size + 49][0]).abs();
    assert!(
        groove_signal > 0.3,
        "fine normal detail was lost: {groove_signal}"
    );
}

#[test]
fn hull_skeleton_and_multi_view_projection_produce_closed_mapped_model() {
    let dir = tempfile::tempdir().unwrap();
    let sheet = dir.path().join("sheet.png");
    make_synthetic_turnaround(&sheet);
    let vin = dir.path().join("views_in");
    views_in(
        &sheet,
        &vin,
        &ViewsInOptions {
            size: 128,
            height_m: 0.40,
            ..ViewsInOptions::default()
        },
    )
    .unwrap();

    // Method (a): Visual Hull.
    let (hull, hull_rep) = from_views_hull(
        &vin,
        &FromViewsOptions {
            method: FromViewsMethod::Hull,
            resolution: 48,
            smooth_passes: 4,
            target_triangles: 1200,
            ..FromViewsOptions::default()
        },
    )
    .unwrap();
    let hull_chk = check(&hull, 256);
    assert!(hull_chk.closed, "hull mesh must be closed");
    assert_eq!(hull_chk.non_manifold_edges, 0);
    assert_eq!(hull_chk.non_manifold_vertices, 0);
    assert!(hull_rep.mean_iou > 0.80, "hull mean IoU {}", hull_rep.mean_iou);
    let q = triangle_quality(&hull, None).unwrap();
    assert_eq!(q.flat_stars, 0);

    // Method (b): Skeleton fitted to views.
    let seed = BodySpec {
        name: "synthetic".into(),
        symmetry: Some("x".into()),
        cell_m: None,
        ground_z: Some(0.0),
        ground_bevel_m: Some(0.004),
        joints: vec![
            BodyJoint {
                name: "center".into(),
                parent: None,
                at: [0.0, 0.0, 0.20],
                radius: 0.10,
                parent_radius: None,
                aspect: None,
                smooth_m: Some(0.02),
                density: None,
                capsule: true,
                mirror: false,
            },
            BodyJoint {
                name: "front".into(),
                parent: Some("center".into()),
                at: [0.0, -0.09, 0.20],
                radius: 0.09,
                parent_radius: None,
                aspect: None,
                smooth_m: Some(0.02),
                density: None,
                capsule: true,
                mirror: false,
            },
            BodyJoint {
                name: "back".into(),
                parent: Some("center".into()),
                at: [0.0, 0.09, 0.20],
                radius: 0.09,
                parent_radius: None,
                aspect: None,
                smooth_m: Some(0.02),
                density: None,
                capsule: true,
                mirror: false,
            },
        ],
        volumes: Vec::new(),
        parts: Vec::new(),
        eyes: Vec::new(),
        whiskers: Vec::new(),
        coat: None,
        motions: Vec::new(),
    };
    let skel_path = dir.path().join("seed.body.json");
    std::fs::write(&skel_path, serde_json::to_vec_pretty(&seed).unwrap()).unwrap();
    let (skel_mesh, skel_rep, _) = from_views_skeleton(
        &vin,
        &skel_path,
        &FromViewsOptions {
            method: FromViewsMethod::Skeleton,
            resolution: 48,
            smooth_passes: 3,
            target_triangles: 1000,
            ..FromViewsOptions::default()
        },
        Some(&dir.path().join("fitted.body.json")),
    )
    .unwrap();
    assert!(check(&skel_mesh, 256).closed);
    assert!(skel_rep.mean_iou > 0.70, "skeleton mean IoU {}", skel_rep.mean_iou);

    // Unwrap + render 8 clay/depth/normal/mask views + project synthetic painted views -> maps + raking sheet.
    let (uv_mesh, _) = unwrap(&hull, 256, 4, &dir.path().join("layout.png")).unwrap();
    let clay_dir = dir.path().join("clay_views");
    let cam_names = render_views(&uv_mesh, 128, 8, &clay_dir).unwrap();
    assert_eq!(cam_names.len(), 8);
    assert!(clay_dir.join("front-normal.png").exists());
    assert!(clay_dir.join("front-mask.png").exists());
    assert!(clay_dir.join("front_right.png").exists());

    // Use the rendered clay views themselves as perfectly aligned synthetic painted views (IoU = 1.0).
    let mut colour_map = BTreeMap::new();
    let f_path = clay_dir.join("front.png");
    let r_path = clay_dir.join("right.png");
    let b_path = clay_dir.join("back.png");
    let l_path = clay_dir.join("left.png");
    let t_path = clay_dir.join("top.png");
    let fr_path = clay_dir.join("front_right.png");
    colour_map.insert("front".into(), f_path.as_path());
    colour_map.insert("right".into(), r_path.as_path());
    colour_map.insert("back".into(), b_path.as_path());
    colour_map.insert("left".into(), l_path.as_path());
    colour_map.insert("top".into(), t_path.as_path());
    colour_map.insert("front_right".into(), fr_path.as_path());

    let maps_dir = dir.path().join("maps");
    let (mapped, rep) = project_views_to_maps(
        &uv_mesh,
        &colour_map,
        &BTreeMap::new(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        &maps_dir,
        &ViewMapsOptions {
            atlas_size: 256,
            padding: 4,
            min_iou: 0.97,
            allow_warp: true,
            delight: true,
            displace_mm: 1.5,
            ..ViewMapsOptions::default()
        },
    )
    .unwrap();
    assert!(rep.projected_texels > 0);
    assert!(rep.outline_agreements.iter().all(|a| a.accepted && a.raw_iou >= 0.99));
    assert!(check(&mapped, 256).closed);
    assert!(maps_dir.join("ao.png").exists());
    assert!(maps_dir.join("normal.png").exists());
    assert!(maps_dir.join("colour.png").exists());
    assert!(maps_dir.join("roughness.png").exists());
    assert!(maps_dir.join("height.png").exists());
    let glb_out = dir.path().join("mapped.glb");
    write(&glb_out, &mapped).unwrap();
    let raking_out = dir.path().join("raking.png");
    raking_light_sheet(&mapped, "front_right", 128, &raking_out).unwrap();
    assert!(raking_out.exists());

    // Sanity check mask_iou helper directly.
    assert_eq!(mask_iou(&[true, false], &[true, false]), 1.0);
    assert_eq!(mask_iou(&[true, false], &[false, true]), 0.0);
}

fn make_subdivided_sphere(subdivisions: usize, bump_amp: f32) -> Mesh {
    let mut pos: Vec<[f32; 3]> = vec![
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let mut tris: Vec<[u32; 3]> = vec![
        [0, 2, 4],
        [2, 1, 4],
        [1, 3, 4],
        [3, 0, 4],
        [2, 0, 5],
        [1, 2, 5],
        [3, 1, 5],
        [0, 3, 5],
    ];
    for _ in 0..subdivisions {
        let mut mid_map = BTreeMap::<[u32; 2], u32>::new();
        let mut next = Vec::with_capacity(tris.len() * 4);
        let mut get_mid = |a: u32, b: u32, pos: &mut Vec<[f32; 3]>| -> u32 {
            let key = [a.min(b), a.max(b)];
            *mid_map.entry(key).or_insert_with(|| {
                let pa = pos[a as usize];
                let pb = pos[b as usize];
                let m = [pa[0] + pb[0], pa[1] + pb[1], pa[2] + pb[2]];
                let len = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt().max(1e-8);
                let id = pos.len() as u32;
                pos.push([m[0] / len, m[1] / len, m[2] / len]);
                id
            })
        };
        for [a, b, c] in tris {
            let ab = get_mid(a, b, &mut pos);
            let bc = get_mid(b, c, &mut pos);
            let ca = get_mid(c, a, &mut pos);
            next.push([a, ab, ca]);
            next.push([ab, b, bc]);
            next.push([ca, bc, c]);
            next.push([ab, bc, ca]);
        }
        tris = next;
    }
    let radius = 0.22_f32;
    let displaced: Vec<[f32; 3]> = pos
        .into_iter()
        .map(|p| {
            let r = radius
                * (1.0
                    + bump_amp
                        * (p[0] * 11.0).sin()
                        * (p[1] * 13.0).cos()
                        * (p[2] * 9.0).sin());
            [p[0] * r, p[1] * r, p[2] * r + radius * 1.1]
        })
        .collect();
    let mut normals = vec![[0.0_f32; 3]; displaced.len()];
    for &[a, b, c] in &tris {
        let pa = displaced[a as usize];
        let pb = displaced[b as usize];
        let pc = displaced[c as usize];
        let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        let n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        for i in [a, b, c] {
            for k in 0..3 {
                normals[i as usize][k] += n[k];
            }
        }
    }
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    let corners: Vec<Corner> = displaced
        .into_iter()
        .zip(normals)
        .map(|(p, n)| {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-8);
            Corner {
                place: p,
                normal: [n[0] / len, n[1] / len, n[2] / len],
                uv: [0.0, 0.0],
                colour: [1.0; 4],
            }
        })
        .collect();
    let count = tris.len() as u32;
    Mesh {
        corners,
        triangles: tris,
        parts: vec![Part {
            node: "surface".into(),
            material: 0,
            first: 0,
            count,
            cut: false,
        }],
        materials: vec![Material {
            name: "surface".into(),
            ..Material::default()
        }],
        pictures: Vec::new(),
        bounds: [lo, hi],
        moments: Vec::new(),
        patterns: Vec::new(),
        skeleton: None,
        foliage: None,
        ignored: Vec::new(),
    }
}

fn make_thin_box(hx: f32, hy: f32, hz: f32, z_shift: f32) -> Mesh {
    let verts = [
        [-hx, -hy, -hz + z_shift],
        [hx, -hy, -hz + z_shift],
        [hx, hy, -hz + z_shift],
        [-hx, hy, -hz + z_shift],
        [-hx, -hy, hz + z_shift],
        [hx, -hy, hz + z_shift],
        [hx, hy, hz + z_shift],
        [-hx, hy, hz + z_shift],
    ];
    let faces: [([usize; 4], [f32; 3]); 6] = [
        ([4, 5, 6, 7], [0.0, 0.0, 1.0]),
        ([0, 3, 2, 1], [0.0, 0.0, -1.0]),
        ([0, 1, 5, 4], [0.0, -1.0, 0.0]),
        ([2, 3, 7, 6], [0.0, 1.0, 0.0]),
        ([1, 2, 6, 5], [1.0, 0.0, 0.0]),
        ([3, 0, 4, 7], [-1.0, 0.0, 0.0]),
    ];
    let mut corners = Vec::new();
    let mut triangles = Vec::new();
    for (quad, n) in faces {
        let base = corners.len() as u32;
        for idx in quad {
            corners.push(Corner {
                place: verts[idx],
                normal: n,
                uv: [0.0, 0.0],
                colour: [1.0; 4],
            });
        }
        triangles.push([base, base + 1, base + 2]);
        triangles.push([base, base + 2, base + 3]);
    }
    let count = triangles.len() as u32;
    Mesh {
        corners,
        triangles,
        parts: vec![Part {
            node: "slab".into(),
            material: 0,
            first: 0,
            count,
            cut: false,
        }],
        materials: vec![Material {
            name: "slab".into(),
            ..Material::default()
        }],
        pictures: Vec::new(),
        bounds: [[-hx, -hy, -hz + z_shift], [hx, hy, hz + z_shift]],
        moments: Vec::new(),
        patterns: Vec::new(),
        skeleton: None,
        foliage: None,
        ignored: Vec::new(),
    }
}

#[test]
fn unwrap_merges_charts_and_check_refuses_fragmented_uvs() {
    let dir = tempfile::tempdir().unwrap();
    // 8 * 4^4 = 2048 triangles with undulating relief (previously shattered into ~1000 charts).
    let bumpy = make_subdivided_sphere(4, 0.10);
    let (uv_mesh, atlas) = unwrap(&bumpy, 512, 4, &dir.path().join("layout.png")).unwrap();
    let max_charts = (uv_mesh.triangles.len() / 50).max(64);
    assert!(
        atlas.charts <= max_charts as u32,
        "unwrap produced {} charts for {} tris (max {})",
        atlas.charts,
        uv_mesh.triangles.len(),
        max_charts
    );
    let rep = check(&uv_mesh, 512);
    assert!(
        rep.uv_charts <= max_charts,
        "check reported {} charts > {}",
        rep.uv_charts,
        max_charts
    );
    let q = triangle_quality(&uv_mesh, None).unwrap();
    let verdict = judge_model(&uv_mesh, &rep, &q, true);
    assert!(
        !verdict.reasons.iter().any(|r| r.contains("fragmented UV")),
        "angle-merged unwrap should not fail UV chart check: {:?}",
        verdict.reasons
    );

    // Artificially shatter UVs into 1 disconnected UV chart per triangle (> 1 chart / 50 tris).
    let mut shattered = bumpy.clone();
    let mut new_corners = Vec::with_capacity(bumpy.triangles.len() * 3);
    let mut new_tris = Vec::with_capacity(bumpy.triangles.len());
    let grid = 50usize;
    for (ti, &[a, b, c]) in bumpy.triangles.iter().enumerate() {
        let gx = (ti % grid) as f32 / grid as f32;
        let gy = (ti / grid) as f32 / grid as f32;
        let step = 0.7 / grid as f32;
        let base = new_corners.len() as u32;
        let mut ca = bumpy.corners[a as usize];
        let mut cb = bumpy.corners[b as usize];
        let mut cc = bumpy.corners[c as usize];
        ca.uv = [gx + 0.1 * step, gy + 0.1 * step];
        cb.uv = [gx + 0.9 * step, gy + 0.1 * step];
        cc.uv = [gx + 0.1 * step, gy + 0.9 * step];
        new_corners.push(ca);
        new_corners.push(cb);
        new_corners.push(cc);
        new_tris.push([base, base + 1, base + 2]);
    }
    shattered.corners = new_corners;
    shattered.triangles = new_tris;
    let bad_rep = check(&shattered, 512);
    assert_eq!(bad_rep.uv_charts, shattered.triangles.len());
    let bad_q = triangle_quality(&shattered, None).unwrap();
    let bad_verdict = judge_model(&shattered, &bad_rep, &bad_q, false);
    assert!(!bad_verdict.accepted, "fragmented UV unwrap must be refused");
    assert!(
        bad_verdict.reasons.iter().any(|r| r.contains("fragmented UV")),
        "expected UV chart refusal reason, got {:?}",
        bad_verdict.reasons
    );
}

#[test]
fn maps_thin_undercut_shell_has_no_backface_normal_flakes() {
    let dir = tempfile::tempdir().unwrap();
    // Very thin 8mm leaf-like slab; light mesh shifted slightly so naive nearest-point
    // could hit the opposite back-facing wall.
    let heavy = make_thin_box(0.12, 0.12, 0.004, 0.0);
    let light = make_thin_box(0.12, 0.12, 0.0055, 0.001);
    let (light_uv, _) = unwrap(&light, 256, 4, &dir.path().join("slab_uv.png")).unwrap();
    let maps_dir = dir.path().join("slab_maps");
    let (_, report) = maps(&heavy, &light_uv, 256, 4, &maps_dir).unwrap();
    assert!(report.covered_texels > 0);
    let nrm = read_rgba_png(&maps_dir.join("normal.png")).unwrap();
    let mut bad_texels = 0usize;
    for px in nrm.pixels.chunks_exact(4) {
        if px[3] > 0 && px[2] < 160 {
            bad_texels += 1;
        }
    }
    assert_eq!(
        bad_texels, 0,
        "found {bad_texels} inverted/backface normal flakes on thin double-sided shell"
    );
    // Verify maps() NEVER paints hardcoded [204,204,204] studio-grey fallback pixels or pitch-black spots.
    let col = read_rgba_png(&maps_dir.join("colour.png")).unwrap();
    let grey_fallbacks = col
        .pixels
        .chunks_exact(4)
        .filter(|px| px[3] > 0 && px[0] == 204 && px[1] == 204 && px[2] == 204)
        .count();
    assert_eq!(
        grey_fallbacks, 0,
        "maps() emitted {grey_fallbacks} hardcoded grey fallback texels on thin leaf"
    );
    let ao_img = read_rgba_png(&maps_dir.join("ao.png")).unwrap();
    let black_ao = ao_img
        .pixels
        .chunks_exact(4)
        .filter(|px| px[3] > 0 && px[0] == 0 && px[1] == 0 && px[2] == 0)
        .count();
    assert_eq!(
        black_ao, 0,
        "maps() emitted {black_ao} pitch-black AO spots on thin leaf"
    );
    // Verify fallback_texels / neighbour_filled_texels report counts when a mesh sits far from heavy.
    let far_light = make_thin_box(0.12, 0.12, 0.004, 0.08);
    let (far_uv, _) = unwrap(&far_light, 128, 4, &dir.path().join("far_uv.png")).unwrap();
    let far_maps_dir = dir.path().join("far_maps");
    let (_, far_rep) = maps(&heavy, &far_uv, 128, 4, &far_maps_dir).unwrap();
    assert!(
        far_rep.fallback_texels > 0,
        "expected fallback_texels > 0 when cage rays miss heavy mesh"
    );
    let far_col = read_rgba_png(&far_maps_dir.join("colour.png")).unwrap();
    let black_col = far_col
        .pixels
        .chunks_exact(4)
        .filter(|px| px[3] > 0 && px[0] == 0 && px[1] == 0 && px[2] == 0)
        .count();
    assert_eq!(black_col, 0, "missed rays must never write black colour");

    // Verify check_opened_edges passes on closed thin double leaf and FAILS (naming exact 3D place)
    // when a step tears open boundary edges not present in the source.
    let ok_edges = check_opened_edges(&heavy, &light_uv);
    assert_eq!(ok_edges.source_open_edges, 0);
    assert_eq!(ok_edges.candidate_open_edges, 0);
    assert_eq!(ok_edges.opened_count, 0);

    // View-based outline + depth + exposed-backface comparison passes on the intact thin leaf.
    let ok_sil = rendom_model::compare(&heavy, &heavy, None).unwrap();
    assert_eq!(ok_sil.exposed_backface_pct, 0.0);
    assert_eq!(ok_sil.missing_pixels_pct, 0.0);
    assert_eq!(ok_sil.depth_recess_pct, 0.0);
    assert!(ok_sil.silhouette_iou_min > 0.99);

    // Closed leaf with flipped/turned front faces (0 open edges!) must be caught by view comparison.
    let mut flipped = heavy.clone();
    for tri in &mut flipped.triangles {
        let [a, b, c] = tri.map(|i| flipped.corners[i as usize].place);
        let z_avg = (a[2] + b[2] + c[2]) / 3.0;
        if z_avg > 0.001 {
            tri.swap(1, 2);
        }
    }
    let flip_edges = check_opened_edges(&heavy, &flipped);
    assert_eq!(flip_edges.opened_count, 0, "flipped faces still have 0 open edges");
    let flip_sil = rendom_model::compare(&heavy, &flipped, None).unwrap();
    assert!(
        flip_sil.exposed_backface_pct > 50.0,
        "view comparison must catch turned faces on closed thin leaf, got {}%",
        flip_sil.exposed_backface_pct
    );
    assert!(flip_sil.worst_place_m.is_some());

    // Sheet crossing / collapsing behind the source depth must be caught by depth recess check.
    let mut collapsed = make_thin_box(0.12, 0.12, 0.004, -0.025);
    collapsed.bounds = heavy.bounds;
    let col_sil = rendom_model::compare(&heavy, &collapsed, None).unwrap();
    assert!(
        col_sil.depth_recess_pct > 50.0,
        "view depth comparison must catch recessed/collapsed thin leaf, got {}%",
        col_sil.depth_recess_pct
    );
    assert!(col_sil.worst_place_m.is_some());

    let mut torn = light_uv.clone();
    torn.triangles.pop();
    torn.parts[0].count = torn.triangles.len() as u32;
    let opened = check_opened_edges(&heavy, &torn);
    assert!(
        opened.opened_count >= 3,
        "expected >= 3 opened edges on torn thin double leaf, got {}",
        opened.opened_count
    );
    assert!(
        !opened.places_m.is_empty(),
        "check_opened_edges must name the 3D place of opened edges"
    );
}

#[test]
fn living_form_budget_local_refine_and_detail_views_work() {
    let dir = tempfile::tempdir().unwrap();
    // 8 * 4^5 = 8,192 triangles smooth organic form (> 2,000 flat-prop limit, <= 24,000 living limit).
    let organic = make_subdivided_sphere(5, 0.03);
    let (org_uv, _) = unwrap(&organic, 512, 4, &dir.path().join("org_uv.png")).unwrap();
    let org_rep = check(&org_uv, 512);
    let org_q = triangle_quality(&org_uv, None).unwrap();
    let org_verdict = judge_model(&org_uv, &org_rep, &org_q, false);
    assert!(
        org_verdict.accepted,
        "smooth living form at {} tris must be accepted: {:?}",
        org_rep.triangles,
        org_verdict.reasons
    );

    // Local refine box concentrates triangle density inside top half while keeping mesh closed.
    let refine_box = [[-0.25, -0.25, 0.25], [0.25, 0.25, 0.50]];
    let (refined, clean_rep) = clean_heavy_refined(&organic, 2000, 36, None, &[refine_box]).unwrap();
    assert!(clean_rep.closed);
    let rchk = check(&refined, 256);
    assert!(rchk.closed);
    assert_eq!(rchk.non_manifold_edges, 0);
    assert_eq!(rchk.non_manifold_vertices, 0);
    let inside_tris = refined
        .triangles
        .iter()
        .filter(|t| {
            let z = (refined.corners[t[0] as usize].place[2]
                + refined.corners[t[1] as usize].place[2]
                + refined.corners[t[2] as usize].place[2])
                / 3.0;
            z >= 0.25
        })
        .count();
    let outside_tris = refined.triangles.len() - inside_tris;
    assert!(
        inside_tris > outside_tris * 12 / 10,
        "refine box should concentrate triangles inside top half (inside={inside_tris}, outside={outside_tris})"
    );

    // 3-camera crop-box views + manifest + detail projection round-trip.
    let (ref_uv, _) = unwrap(&refined, 256, 4, &dir.path().join("ref_uv.png")).unwrap();
    let body_dir = dir.path().join("body_views");
    render_views(&ref_uv, 128, 6, &body_dir).unwrap();
    let head_dir = dir.path().join("head_views");
    let cams = render_views_in_box(&ref_uv, 256, 3, Some(refine_box), &head_dir).unwrap();
    assert_eq!(cams, vec!["front", "right", "left"]);
    let manifest = read_views_manifest(&head_dir.join("views.json")).unwrap();
    assert_eq!(manifest.len(), 3);

    let mut base_views = BTreeMap::new();
    let bp = [
        ("front", body_dir.join("front.png")),
        ("right", body_dir.join("right.png")),
        ("back", body_dir.join("back.png")),
        ("left", body_dir.join("left.png")),
        ("top", body_dir.join("top.png")),
    ];
    for (k, p) in &bp {
        base_views.insert((*k).to_owned(), p.as_path());
    }
    let hf = head_dir.join("front.png");
    let (c_f, mpp_f) = manifest["front"];
    let details = vec![DetailViewInput {
        name: "front".into(),
        path: hf.as_path(),
        centre_m: c_f,
        metres_per_pixel: mpp_f,
    }];
    let (_, drep) = project_views_to_maps_with_details(
        &ref_uv,
        &base_views,
        &details,
        &BTreeMap::new(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        &dir.path().join("detail_maps"),
        &ViewMapsOptions {
            atlas_size: 256,
            padding: 4,
            min_iou: 0.97,
            allow_warp: true,
            delight: true,
            ..ViewMapsOptions::default()
        },
    )
    .unwrap();
    assert!(drep.outline_agreements.iter().any(|a| a.view == "detail:front" && a.accepted));
}

#[test]
fn direct_clean_rim_zigzag_and_focus_weighted_unwrap_work() {
    use rendom_model::{FocusBox, UnwrapWeights, clean_heavy, compare, unwrap_weighted};
    let dir = tempfile::tempdir().unwrap();

    // 1. Direct raw repair (Way A): dense smooth organic form with a small pinhole,
    //    a non-manifold extra fin triangle, and a loose floating speck -> closes and
    //    simplifies directly WITHOUT voxelizing, keeping rim zigzag ratio near 1.0.
    let mut raw = make_subdivided_sphere(5, 0.05); // 8,192 tris
    let popped = raw.triangles.pop().unwrap(); // opens 3-edge pinhole
    // Add a non-manifold extra fin triangle on an existing edge.
    let fin_v = raw.corners.len() as u32;
    let p0 = raw.corners[popped[0] as usize].place;
    let p1 = raw.corners[popped[1] as usize].place;
    raw.corners.push(Corner {
        place: [(p0[0] + p1[0]) * 0.5 + 0.01, (p0[1] + p1[1]) * 0.5, (p0[2] + p1[2]) * 0.5],
        normal: [1.0, 0.0, 0.0],
        uv: [0.0, 0.0],
        colour: [1.0; 4],
    });
    raw.triangles.push([raw.triangles[0][0], raw.triangles[0][1], fin_v]);
    // Add a loose floating speck triangle.
    let sp = raw.corners.len() as u32;
    for pt in [[0.4, 0.4, 0.4], [0.405, 0.4, 0.4], [0.4, 0.405, 0.4]] {
        raw.corners.push(Corner {
            place: pt,
            normal: [0.0, 0.0, 1.0],
            uv: [0.0, 0.0],
            colour: [1.0; 4],
        });
    }
    raw.triangles.push([sp, sp + 1, sp + 2]);
    raw.parts[0].count = raw.triangles.len() as u32;

    let (cleaned, rep) = clean_heavy(&raw, 2000, 64, None).unwrap();
    assert!(rep.closed);
    assert_eq!(rep.method, "direct", "small pinhole + fin + speck must repair directly without voxel shell");
    let chk = check(&cleaned, 256);
    assert!(chk.closed);
    assert_eq!(chk.boundary_edges, 0);
    assert_eq!(chk.non_manifold_edges, 0);
    assert_eq!(chk.non_manifold_vertices, 0);

    let smooth_ref = make_subdivided_sphere(5, 0.05);
    let sil_clean = compare(&smooth_ref, &cleaned, None).unwrap();
    assert_eq!(sil_clean.rim_views_px.len(), 3);
    assert!(
        sil_clean.rim_zigzag_ratio < 1.35,
        "Way A rim zigzag ratio too high: {:.3} (raw={:.2}, thin={:.2} deg/px)",
        sil_clean.rim_zigzag_ratio,
        sil_clean.rim_raw_turn_deg_per_px,
        sil_clean.rim_thin_turn_deg_per_px
    );

    // Verify rim_zigzag_ratio catches deliberate saw-tooth silhouette roughness!
    let mut jagged = smooth_ref.clone();
    for c in &mut jagged.corners {
        let wave = (c.place[0] * 140.0).sin() * (c.place[1] * 140.0).cos()
            + (c.place[2] * 160.0).sin();
        let j = 0.014 * wave.signum();
        c.place[0] += c.normal[0] * j;
        c.place[1] += c.normal[1] * j;
        c.place[2] += c.normal[2] * j;
    }
    let sil_jag = compare(&smooth_ref, &jagged, None).unwrap();
    assert!(
        sil_jag.rim_zigzag_ratio > sil_clean.rim_zigzag_ratio * 1.25
            && sil_jag.rim_zigzag_ratio > 1.15,
        "rim_zigzag_ratio must catch saw-tooth roughness (jagged={:.3} vs clean={:.3})",
        sil_jag.rim_zigzag_ratio,
        sil_clean.rim_zigzag_ratio
    );

    // 2. Camera-importance weighted unwrap gives focus box >= 1.6x higher texels/metre than rest.
    let sphere = make_subdivided_sphere(4, 0.04);
    let weights = UnwrapWeights {
        focus: vec![FocusBox {
            bounds_m: [[-0.30, -0.30, 0.10], [0.30, 0.30, 0.50]],
            weight: 2.2,
        }],
        downweight_underside: true,
    };
    let (wuv, watlas) =
        unwrap_weighted(&sphere, 512, 4, &dir.path().join("weighted_uv.png"), &weights).unwrap();
    let wchk = check(&wuv, 512);
    assert_eq!(wchk.uv_overlap_pairs, 0);
    assert_eq!(wchk.uv_faces, wchk.triangles);
    let f_tpm = watlas.focus_texels_per_metre.expect("focus_texels_per_metre");
    let r_tpm = watlas.rest_texels_per_metre.expect("rest_texels_per_metre");
    assert!(
        f_tpm > r_tpm * 1.5,
        "focus region should get >= 1.5x more texels/m than rest (got focus={f_tpm:.1}, rest={r_tpm:.1})"
    );
}
