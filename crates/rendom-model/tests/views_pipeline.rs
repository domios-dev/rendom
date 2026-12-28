use rendom_model::{
    BodyJoint, BodySpec, FromViewsMethod, FromViewsOptions, RgbaImage, ViewMapsOptions,
    ViewsInOptions, align_view_to_mask, check, extract_hf_detail, from_views_hull,
    from_views_skeleton, mask_iou, project_views_to_maps, raking_light_sheet, render_views,
    triangle_quality, unwrap, views_in, write,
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
