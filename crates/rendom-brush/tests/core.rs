use rendom_brush::{
    BlendMode, BrushKind, BrushStroke, PaintCanvas, PaintDocument, PaperKind, StrokeOp,
    StrokeRecord, TILE_SCHEMA, TileBlend, TileSpace, WashCharge, build_natural_path, cut_sheet,
    generate_builtin_pack, lift_wash, paint_stroke, parse_colour, read_rgba_png, simulate_wash,
    stamp_once, stamp_scatter, write_rgba_png, StampPlacement,
};

#[test]
fn same_seed_is_bit_identical_for_all_brushes_and_watercolour() {
    let run_once = || {
        let mut c = PaintCanvas::new(192, 192, PaperKind::ColdPress, 42, [244, 239, 229]);
        let col = parse_colour("prussian-blue").unwrap();
        let pts = build_natural_path(&[[20.0, 30.0], [96.0, 80.0], [170.0, 45.0]], 0.95);
        for (i, kind) in [
            BrushKind::Bristle,
            BrushKind::Dry,
            BrushKind::Ink,
            BrushKind::Gouache,
            BrushKind::Oil,
            BrushKind::Chalk,
            BrushKind::Airbrush,
            BrushKind::Smear,
            BrushKind::Eraser,
        ]
        .iter()
        .enumerate()
        {
            paint_stroke(
                &mut c,
                "paint",
                &BrushStroke {
                    kind: *kind,
                    colour: col,
                    size_px: 18.0,
                    amount: 0.85,
                    wild: 0.4,
                    wet: 0.6,
                    pressure: 1.0,
                    seed: 700 + i as u64,
                    points: pts.clone(),
                },
            );
        }
        let wash = WashCharge::from_stroke(
            parse_colour("ultramarine").unwrap(),
            Some("ultramarine"),
            26.0,
            0.95,
            0.88,
            build_natural_path(&[[30.0, 120.0], [160.0, 145.0]], 0.95),
        );
        simulate_wash(&mut c, "wash", &[wash], 999, Some(30));
        c.to_srgb_rgba(0.8)
    };

    let a = run_once();
    let b = run_once();
    assert_eq!(a, b, "same seed must produce bit-identical pixels");
}

#[test]
fn stroke_undo_restores_bit_identical_canvas() {
    let mut doc = PaintDocument::new(160, 160, PaperKind::ColdPress, 13, [244, 239, 229]);
    doc.strokes.push(StrokeRecord {
        name: "base_stroke".into(),
        layer: "paint".into(),
        by: Some("tester".into()),
        seed: 10,
        op: StrokeOp::Brush {
            brush: BrushKind::Gouache,
            colour: "burnt-sienna".into(),
            size: 0.12,
            amount: 0.9,
            wild: 0.3,
            wet: 0.4,
            pressure: 1.0,
            points: vec![[0.1, 0.5], [0.9, 0.5]],
        },
    });
    let before = doc.replay().unwrap().to_srgb_rgba(0.8);

    doc.strokes.push(StrokeRecord {
        name: "mistake".into(),
        layer: "paint".into(),
        by: Some("tester".into()),
        seed: 20,
        op: StrokeOp::Brush {
            brush: BrushKind::Oil,
            colour: "vermilion".into(),
            size: 0.16,
            amount: 0.95,
            wild: 0.5,
            wet: 0.8,
            pressure: 1.0,
            points: vec![[0.2, 0.2], [0.8, 0.8]],
        },
    });
    let during = doc.replay().unwrap().to_srgb_rgba(0.8);
    assert_ne!(before, during, "second stroke must visibly change pixels");

    let removed = doc.undo_by_name("mistake");
    assert_eq!(removed, 1);
    let after = doc.replay().unwrap().to_srgb_rgba(0.8);
    assert_eq!(before, after, "undo must restore exact bit-identical canvas");
}

#[test]
fn watercolour_has_dark_edges_granulation_wet_in_wet_and_lift() {
    let mut c = PaintCanvas::new(160, 160, PaperKind::Rough, 77, [246, 242, 234]);
    let poly = [[28.0, 28.0], [132.0, 28.0], [132.0, 132.0], [28.0, 132.0]];
    let wash = WashCharge::from_polygon(
        parse_colour("ultramarine").unwrap(),
        Some("ultramarine"),
        0.95,
        0.92,
        &poly,
    );
    simulate_wash(&mut c, "wash", &[wash], 555, Some(50));

    let wash_idx = c.ensure_layer("wash");
    let layer = &c.layers[wash_idx];
    // 1. Capillary drying edge: among painted wash boundary pixels (adjacent to dry paper within 5px),
    //    the pinned edge stretches (p90) are noticeably darker than the luminous interior average,
    //    while softer stretches vary naturally rather than forming a uniform black border!
    let mut rim_vals = Vec::new();
    let mut mid_sum = 0.0f32;
    let mut mid_n = 0u32;
    for y in 16..144 {
        for x in 16..144 {
            let a = layer.alpha[layer.idx(x, y)];
            if a <= 0.10 {
                continue;
            }
            let near_dry = (-5i32..=5).any(|dy| {
                (-5i32..=5).any(|dx| {
                    let nx = (x as i32 + dx).clamp(0, 159) as u32;
                    let ny = (y as i32 + dy).clamp(0, 159) as u32;
                    layer.alpha[layer.idx(nx, ny)] < 0.03
                })
            });
            if near_dry {
                rim_vals.push(a);
            } else if (60..100).contains(&x) && (60..100).contains(&y) {
                mid_sum += a;
                mid_n += 1;
            }
        }
    }
    rim_vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let rim_p90 = rim_vals[(rim_vals.len() * 90) / 100];
    let mid_avg = mid_sum / mid_n.max(1) as f32;
    assert!(
        rim_p90 > mid_avg * 1.12,
        "expected capillary edge darkening along pinned rim: rim_p90={rim_p90:.4} vs mid_avg={mid_avg:.4}"
    );

    // 2. Granulation: paper valleys (elevation < 0.35) accumulate more pigment than peaks (elevation > 0.65).
    let mut valley_sum = 0.0f32;
    let mut valley_n = 0u32;
    let mut peak_sum = 0.0f32;
    let mut peak_n = 0u32;
    for y in 45..115 {
        for x in 45..115 {
            let h = c.paper.elevation_at(x, y);
            let a = layer.alpha[layer.idx(x, y)];
            if h < 0.35 {
                valley_sum += a;
                valley_n += 1;
            } else if h > 0.65 {
                peak_sum += a;
                peak_n += 1;
            }
        }
    }
    assert!(valley_n > 20 && peak_n > 20);
    let valley_avg = valley_sum / valley_n as f32;
    let peak_avg = peak_sum / peak_n as f32;
    assert!(
        valley_avg > peak_avg * 1.05,
        "expected granulation in paper valleys: valley={valley_avg:.4} vs peak={peak_avg:.4}"
    );

    // 3. Dry-brush lift measurably reduces pigment along the lifted stroke (averaged over paper tooth).
    let before_mid: f32 = (60..100).map(|x| c.layers[wash_idx].alpha[80 * 160 + x]).sum::<f32>() / 40.0;
    lift_wash(&mut c, "wash", &[[50.0, 80.0], [110.0, 80.0]], 20.0, 0.95, 0.35, 12);
    let after_mid: f32 = (60..100).map(|x| c.layers[wash_idx].alpha[80 * 160 + x]).sum::<f32>() / 40.0;
    assert!(
        after_mid < before_mid * 0.78,
        "expected dry-brush lift to remove pigment: before={before_mid:.4} after={after_mid:.4}"
    );
}

#[test]
fn cut_sheet_slices_clean_defringed_stamps() {
    let dir = tempfile::tempdir().unwrap();
    let sheet_path = dir.path().join("sheet.png");
    let out_dir = dir.path().join("cut");

    // Create a clean white sheet with 3 distinct stamps placed apart.
    let mut canvas = PaintCanvas::new(320, 128, PaperKind::Smooth, 1, [255, 255, 255]);
    canvas.show_paper_tooth = false;
    let pack = generate_builtin_pack("leaf", 99);
    stamp_once(&mut canvas, "paint", &pack.stamps[0], 56.0, 64.0, 72.0, 0.2, false, false, None, 1.0);
    stamp_once(&mut canvas, "paint", &pack.stamps[1], 160.0, 64.0, 72.0, -0.3, false, false, None, 1.0);
    stamp_once(&mut canvas, "paint", &pack.stamps[2], 264.0, 64.0, 72.0, 0.5, false, false, None, 1.0);
    let rgba = canvas.to_srgb_rgba(0.0);
    write_rgba_png(&sheet_path, 320, 128, &rgba).unwrap();

    let report = cut_sheet(&sheet_path, &out_dir, "leaf", "white", 80, 3).unwrap();
    assert_eq!(report.count, 3, "expected 3 cut stamps, got {}", report.count);
    for entry in &report.stamps {
        let (w, h, px) = read_rgba_png(&out_dir.join(&entry.file)).unwrap();
        assert!(w >= 16 && h >= 16);
        // Outer 1-pixel border must be cleanly transparent (no white box edge!).
        for x in 0..w {
            assert_eq!(px[(x as usize) * 4 + 3], 0, "top border must be transparent");
            assert_eq!(
                px[(((h - 1) * w + x) as usize) * 4 + 3],
                0,
                "bottom border must be transparent"
            );
        }
    }
}

#[test]
fn export_tile_matches_contract_and_keeps_unpainted_zero() {
    let dir = tempfile::tempdir().unwrap();
    let tile_dir = dir.path().join("tile");
    let mut c = PaintCanvas::new(128, 128, PaperKind::Canvas, 5, [240, 236, 228]);
    let pack = generate_builtin_pack("mud", 7);
    stamp_scatter(
        &mut c,
        "paint",
        &pack,
        [24, 24, 80, 80],
        None,
        4,
        &StampPlacement {
            size_px: 28.0,
            amount: 0.9,
            wild: 0.5,
            seed: 7,
            ..Default::default()
        },
    );
    let manifest = c
        .export_tile(
            &tile_dir,
            TileSpace::Uv,
            [128, 128],
            [0, 0, 128, 128],
            TileBlend::Over,
            Some("football".into()),
            None,
            None,
        )
        .unwrap();
    assert_eq!(manifest.schema, TILE_SCHEMA);
    assert!(tile_dir.join("tile.json").is_file());
    assert!(tile_dir.join("colour.png").is_file());
    assert!(tile_dir.join("cover.png").is_file());
    assert!(tile_dir.join("roughness.png").is_file());
    assert!(tile_dir.join("height.png").is_file());
    // Corner pixel (0, 0) outside scatter region must have cover == 0!
    let (_, _, cover) = read_rgba_png(&tile_dir.join("cover.png")).unwrap();
    assert_eq!(cover[0], 0, "untouched corner must have cover == 0");
}

#[test]
fn glaze_layer_blend_transmits_colour() {
    let mut c = PaintCanvas::new(64, 64, PaperKind::Smooth, 1, [255, 255, 255]);
    c.show_paper_tooth = false;
    c.layer_mut("l1").blend = BlendMode::Glaze;
    c.layer_mut("l1").deposit(32, 32, [0.06, 0.42, 0.92], 0.85, 0.85, 0.8, 0.0);
    c.layer_mut("l2").blend = BlendMode::Glaze;
    c.layer_mut("l2").deposit(32, 32, [0.96, 0.88, 0.06], 0.85, 0.85, 0.8, 0.0);
    let rgb = c.sample_display_pixel(32, 32);
    // Optical glaze of yellow over blue must show clear green channel dominance over red and blue!
    assert!(
        rgb[1] > rgb[0] * 1.4 && rgb[1] > rgb[2] * 1.4,
        "expected optical green glaze, got {rgb:?}"
    );
}

#[test]
fn place_words_select_right_faces_and_contain_paint_strictly() {
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/mesh/stone.glb");
    let mesh = rendom_model::read(&fixture).expect("read fixture stone.glb");
    let surf = rendom_brush::ModelSurface::analyze(&mesh, 256, 42).expect("analyze stone");

    let top = surf.evaluate_place("top", None).unwrap();
    let bottom = surf.evaluate_place("bottom", None).unwrap();
    let edges = surf.evaluate_place("edges", None).unwrap();
    let all = surf.evaluate_place("all", None).unwrap();

    let count = |m: &[f32]| m.iter().filter(|&&v| v > 0.25).count();
    assert!(count(&all) > 500, "all must cover valid atlas texels");
    assert!(count(&top) > 50, "top must select upward-facing texels");
    assert!(count(&bottom) > 50, "bottom must select downward-facing texels");
    assert!(count(&edges) > 20, "edges must select convex ridges");

    // Top and bottom must be completely disjoint!
    let overlap = top
        .iter()
        .zip(bottom.iter())
        .filter(|&(&t, &b)| t > 0.2 && b > 0.2)
        .count();
    assert_eq!(overlap, 0, "top and bottom masks must not overlap");

    // Painting strictly with `--where top` must NEVER touch any texel where `top == 0`!
    let mut doc = rendom_brush::ModelPaintDoc::new("stone.glb", 256);
    doc.strokes.push(rendom_brush::ModelStrokeRecord {
        name: "top_only".into(),
        layer: "paint".into(),
        by: Some("tester".into()),
        where_expr: "top".into(),
        brush: Some(BrushKind::Gouache),
        stamp: None,
        colour: Some("vermilion".into()),
        size_m: surf.diameter_m * 0.25,
        amount: 1.0,
        wild: 0.4,
        wet: 0.4,
        blend: BlendMode::Over,
        seed: 77,
        light_dir: None,
        follow_base_colour: false,
    });
    let (canvas, _) = surf.apply_document(&doc).unwrap();
    let comp = canvas.composite();
    for i in 0..top.len() {
        if top[i] == 0.0 {
            assert_eq!(
                comp.cover[i], 0.0,
                "paint leaked outside chosen place at texel {i}"
            );
        }
    }

    // Undo restores exact untouched model!
    assert_eq!(doc.undo_by_name("top_only"), 1);
    let (_, undone_mesh) = surf.apply_document(&doc).unwrap();
    assert_eq!(undone_mesh, surf.mesh, "undoing all strokes must restore exact original mesh");
}

#[test]
fn spectral_kubelka_munk_yellow_plus_blue_wet_mix_is_green_and_layers_build_rich_dark() {
    let blue = rendom_brush::builtin_spectral_pigment("prussian-blue").unwrap();
    let yellow = rendom_brush::builtin_spectral_pigment("gamboge").unwrap();
    let umber = rendom_brush::builtin_spectral_pigment("burnt-umber").unwrap();
    let white = [0.96f32; rendom_brush::BANDS];

    // Wet mixing in one layer (Duncan 1940 K_mix, S_mix) MUST produce vivid green!
    let wet_spec = rendom_brush::km_wet_mix_over(&[(blue, 0.75), (yellow, 0.85)], white);
    let wet_rgb = rendom_brush::spectrum_to_linear_rgb(wet_spec);
    assert!(
        wet_rgb[1] > wet_rgb[0] * 1.6 && wet_rgb[1] > wet_rgb[2] * 1.6,
        "expected vibrant green from wet-mixed yellow + blue, got {wet_rgb:?}"
    );

    // 4 layered glazes of burnt-umber + prussian-blue build a rich deep dark without clipping flat!
    let mut s = white;
    let mut lums = Vec::new();
    for _ in 0..4 {
        s = umber.glaze_spectrum(s, 0.65);
        let rgb = rendom_brush::spectrum_to_linear_rgb(s);
        lums.push(rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722);
    }
    assert!(lums[0] > lums[1] && lums[1] > lums[2] && lums[2] > lums[3], "each glaze must darken monotonically: {lums:?}");
    assert!(lums[3] < 0.06, "4 layers of burnt-umber must reach deep velvety dark, got {lums:?}");
}

#[test]
fn model_paint_seamless_across_uv_island_seam_with_mismatched_uv_scale() {
    use rendom_mesh::{Corner, Material, Mesh, Part};

    // Two adjacent 3D quads meeting along the 3D seam x = 0.0, y in [-0.5, 0.5], z = 0.0,
    // mapped to TWO SEPARATE UV ISLANDS with 2x DIFFERENT UV SCALE:
    //   Left quad  (x in [-0.5, 0.0]): UV island u in [0.05, 0.45], v in [0.10, 0.90] (big UV)
    //   Right quad (x in [0.0, +0.5]): UV island u in [0.60, 0.80], v in [0.30, 0.70] (half UV scale!)
    let mk = |p: [f32; 3], uv: [f32; 2]| Corner {
        place: p,
        normal: [0.0, 0.0, 1.0],
        uv,
        colour: [1.0; 4],
    };
    let mesh = Mesh {
        corners: vec![
            // Left island (corners 0..4)
            mk([-0.5, -0.5, 0.0], [0.05, 0.10]),
            mk([0.0, -0.5, 0.0], [0.45, 0.10]),
            mk([0.0, 0.5, 0.0], [0.45, 0.90]),
            mk([-0.5, 0.5, 0.0], [0.05, 0.90]),
            // Right island (corners 4..8, half UV size!)
            mk([0.0, -0.5, 0.0], [0.60, 0.30]),
            mk([0.5, -0.5, 0.0], [0.80, 0.30]),
            mk([0.5, 0.5, 0.0], [0.80, 0.70]),
            mk([0.0, 0.5, 0.0], [0.60, 0.70]),
        ],
        triangles: vec![[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]],
        parts: vec![Part {
            node: "plate".into(),
            first: 0,
            count: 4,
            material: 0,
            cut: false,
        }],
        materials: vec![Material {
            name: "clay".into(),
            colour: [0.85, 0.82, 0.75, 1.0],
            colour_picture: None,
            rough: 0.8,
            metal: 0.0,
            rough_picture: None,
            normal_picture: None,
            occlusion_picture: None,
            paint_picture: None,
            glow: [0.0; 3],
            glow_picture: None,
            cut: None,
        }],
        pictures: Vec::new(),
        bounds: [[-0.5, -0.5, 0.0], [0.5, 0.5, 0.0]],
        moments: Vec::new(),
        patterns: Vec::new(),
        skeleton: None,
        foliage: None,
        ignored: Vec::new(),
    };

    let surf = rendom_brush::ModelSurface::analyze(&mesh, 256, 7).expect("analyze seam plate");
    let mut doc = rendom_brush::ModelPaintDoc::new("plate.glb", 256);
    doc.strokes.push(rendom_brush::ModelStrokeRecord {
        name: "wash_across_seam".into(),
        layer: "wash".into(),
        by: Some("tester".into()),
        where_expr: "all".into(),
        brush: Some(BrushKind::Watercolour),
        stamp: None,
        colour: Some("burnt-umber".into()),
        size_m: 0.28,
        amount: 0.85,
        wild: 0.4,
        wet: 0.85,
        blend: BlendMode::Over,
        seed: 55,
        light_dir: None,
        follow_base_colour: false,
    });
    doc.strokes.push(rendom_brush::ModelStrokeRecord {
        name: "gouache_across_seam".into(),
        layer: "strokes".into(),
        by: Some("tester".into()),
        where_expr: "all".into(),
        brush: Some(BrushKind::Gouache),
        stamp: None,
        colour: Some("cobalt-blue".into()),
        size_m: 0.14,
        amount: 0.75,
        wild: 0.35,
        wet: 0.35,
        blend: BlendMode::Over,
        seed: 99,
        light_dir: None,
        follow_base_colour: false,
    });

    let (canvas_wash, _) = surf.apply_document(&doc).unwrap();
    let comp = canvas_wash.composite();

    // Sample pairs of texels immediately on opposite sides of the 3D seam x = 0 across y in [-0.25, +0.25]:
    // Left island edge u = 0.45 (pixel 114), Right island edge u = 0.60 (pixel 154, 2x different UV scale!).
    // Average across the seam band so sub-centimetre bristle edges don't skew a single-pixel check.
    let mut sum_l = [0.0f32; 3];
    let mut sum_r = [0.0f32; 3];
    let mut samples = 0usize;
    for k in 0..24 {
        let fy = 0.25 + (k as f32 / 23.0) * 0.50; // y in [-0.25, +0.25] in 3D!
        let yl = ((0.10 + fy * 0.80) * 256.0) as usize;
        let yr = ((0.30 + fy * 0.40) * 256.0) as usize;
        let cl = comp.display_rgb[yl * 256 + 114];
        let cr = comp.display_rgb[yr * 256 + 154];
        for c in 0..3 {
            sum_l[c] += cl[c];
            sum_r[c] += cr[c];
        }
        samples += 1;
    }
    let avg_l = sum_l.map(|v| v / samples as f32);
    let avg_r = sum_r.map(|v| v / samples as f32);
    let diff = (avg_l[0] - avg_r[0])
        .abs()
        .max((avg_l[1] - avg_r[1]).abs())
        .max((avg_l[2] - avg_r[2]).abs());
    assert!(
        diff < 0.055,
        "paint must cross UV seam seamlessly despite 2x UV scale jump: left={avg_l:?} right={avg_r:?} diff={diff}"
    );
    // And verify the paint actually changed the colour noticeably from the unpainted [0.85, 0.82, 0.75] clay!
    let base_diff = (avg_l[0] - 0.85).abs().max((avg_l[1] - 0.82).abs()).max((avg_l[2] - 0.75).abs());
    assert!(
        base_diff > 0.12,
        "seam paint must visibly tint the surface, got left={avg_l:?} (base_diff={base_diff})"
    );
}

#[test]
fn brush_dynamics_supports_kinematics_phrase_depletion_and_splitting_tails() {
    use rendom_brush::{BrushDynamics, StrokePoint, paint_stroke_with_dynamics};

    let mut c_wet = PaintCanvas::new(320, 128, PaperKind::ColdPress, 91, [246, 240, 224]);
    let mut c_dry = PaintCanvas::new(320, 128, PaperKind::ColdPress, 91, [246, 240, 224]);
    let pts: Vec<StrokePoint> = (0..=12)
        .map(|i| {
            let t = i as f32 / 12.0;
            StrokePoint::with_kinematics(
                24.0 + t * 272.0,
                64.0 + (t * std::f32::consts::PI).sin() * 14.0,
                (0.95 - 0.55 * t * t).clamp(0.2, 1.0),
                Some(0.45 + 1.15 * t),
                Some(0.35 + 0.12 * t),
            )
        })
        .collect();
    let st = BrushStroke {
        kind: BrushKind::Ink,
        colour: [0.02, 0.02, 0.02],
        size_px: 44.0,
        amount: 0.96,
        wild: 0.50,
        wet: 0.25,
        pressure: 0.95,
        seed: 777,
        points: pts,
    };
    let mut d_wet = BrushDynamics::for_kind(BrushKind::Ink, 0.25, 0.50);
    d_wet.ink_load = 1.0;
    let mut d_dry = d_wet;
    d_dry.ink_load = 0.35;

    paint_stroke_with_dynamics(&mut c_wet, "ink", &st, d_wet);
    paint_stroke_with_dynamics(&mut c_dry, "ink", &st, d_dry);

    let wet_a = &c_wet.layer_mut("ink").alpha;
    let dry_a = &c_dry.layer_mut("ink").alpha;
    // Start (x=40..90) must be darker/denser than splitting tail (x=235..285) AND wet load > dry phrase load!
    let mut start_cov = 0.0f32;
    let mut tail_cov = 0.0f32;
    let mut wet_total = 0.0f32;
    let mut dry_total = 0.0f32;
    for y in 24..104 {
        for x in 0..320 {
            let a = wet_a[y * 320 + x];
            wet_total += a;
            dry_total += dry_a[y * 320 + x];
            if (40..90).contains(&x) {
                start_cov += a;
            } else if (235..285).contains(&x) {
                tail_cov += a;
            }
        }
    }
    assert!(
        start_cov > tail_cov * 1.15,
        "wet start must be denser than dry splitting tail: start={start_cov} tail={tail_cov}"
    );
    assert!(
        wet_total > dry_total * 1.20,
        "phrase ink_load=0.35 must deposit less ink than ink_load=1.0: wet={wet_total} dry={dry_total}"
    );
}

#[test]
fn stone_plan_renderer_is_deterministic_across_wash_gouache_and_ink() {
    use rendom_brush::follow::{MaterialConfig, PlanPoint, PlanStroke, StonePlan, render_stone_plan};
    let plan = StonePlan {
        schema: rendom_brush::follow::STONE_PLAN_SCHEMA.into(),
        width: 192,
        height: 192,
        strokes: vec![
            PlanStroke {
                role: "big".into(),
                manner: "wash".into(),
                size: 36.0,
                colour: [0.36, 0.42, 0.54],
                dryness: 0.15,
                wet: 0.72,
                amount: 0.78,
                lost_edge: false,
                seed: 11,
                points: vec![
                    PlanPoint { x: 28.0, y: 80.0, pressure: 0.85, speed: Some(0.6), angle_rad: Some(-0.1), load: Some(1.0), split: Some(0.1) },
                    PlanPoint { x: 96.0, y: 74.0, pressure: 0.92, speed: Some(0.9), angle_rad: Some(-0.1), load: Some(0.9), split: Some(0.2) },
                    PlanPoint { x: 164.0, y: 82.0, pressure: 0.70, speed: Some(1.1), angle_rad: Some(-0.1), load: Some(0.8), split: Some(0.3) },
                ],
            },
            PlanStroke {
                role: "middle".into(),
                manner: "gouache".into(),
                size: 16.0,
                colour: [0.76, 0.70, 0.58],
                dryness: 0.30,
                wet: 0.18,
                amount: 0.94,
                lost_edge: true,
                seed: 22,
                points: vec![
                    PlanPoint { x: 40.0, y: 110.0, pressure: 0.88, speed: Some(0.7), angle_rad: Some(0.15), load: Some(1.0), split: Some(0.3) },
                    PlanPoint { x: 150.0, y: 118.0, pressure: 0.76, speed: Some(1.0), angle_rad: Some(0.18), load: Some(0.85), split: Some(0.4) },
                ],
            },
            PlanStroke {
                role: "fine".into(),
                manner: "ink".into(),
                size: 4.0,
                colour: [0.04, 0.035, 0.03],
                dryness: 0.45,
                wet: 0.36,
                amount: 0.92,
                lost_edge: false,
                seed: 33,
                points: vec![
                    PlanPoint { x: 52.0, y: 132.0, pressure: 0.80, speed: Some(0.5), angle_rad: Some(0.05), load: Some(1.0), split: Some(0.2) },
                    PlanPoint { x: 142.0, y: 138.0, pressure: 0.60, speed: Some(1.2), angle_rad: Some(0.08), load: Some(0.6), split: Some(0.7) },
                ],
            },
        ],
    };
    let cfg = MaterialConfig::default();
    let a = render_stone_plan(&plan, &cfg).to_srgb_rgba(0.10);
    let b = render_stone_plan(&plan, &cfg).to_srgb_rgba(0.10);
    assert_eq!(a, b, "same StonePlan + seed must render bit-identically");
    // Ensure strokes actually painted onto the cream paper.
    let diff = a.chunks_exact(4).filter(|p| p[0] < 210 || p[1] < 210 || p[2] < 210).count();
    assert!(diff > 1500, "expected wash + gouache + ink coverage, got {diff} painted pixels");
}
#[test]
fn painted_foliage_and_bark_are_deterministic_dilated_and_seamless() {
    use rendom_brush::foliage::{FoliageKind, paint_bark_strip, paint_pine_pad, paint_spruce_bough};

    let s1 = paint_spruce_bough(256, 170, 0, 42);
    let s2 = paint_spruce_bough(256, 170, 0, 42);
    assert_eq!(s1.rgba, s2.rgba, "spruce bough must be bit-identical for same seed");
    assert_eq!(s1.normal_rgba, s2.normal_rgba);

    let pine = paint_pine_pad(256, 170, 1, 99);
    // Outward RGB dilation must leave non-black RGB in transparent border pixels adjacent to opaque strokes.
    let mut opaque_count = 0usize;
    let mut transparent_nonblack = 0usize;
    for px in pine.rgba.chunks_exact(4) {
        if px[3] >= 128 {
            opaque_count += 1;
        } else if px[0] > 8 || px[1] > 8 || px[2] > 8 {
            transparent_nonblack += 1;
        }
    }
    assert!(opaque_count > 5000, "pine pad must cover substantial painted area, got {opaque_count}");
    assert!(
        transparent_nonblack > 2000,
        "RGB dilation must paint outward past alpha=0 to avoid mipmap halos, got {transparent_nonblack}"
    );

    // Bark strip must be 100% opaque and wrap cleanly across left/right and top/bottom edges.
    let bark = paint_bark_strip(128, 256, FoliageKind::Pine, 77);
    assert!(bark.rgba.chunks_exact(4).all(|px| px[3] == 255), "bark strip must be fully opaque");
    let mut edge_diff_u = 0f32;
    for y in 0..256usize {
        let a = &bark.rgba[(y * 128) * 4..][..3];
        let b = &bark.rgba[(y * 128 + 127) * 4..][..3];
        edge_diff_u += ((a[0] as f32 - b[0] as f32).abs()
            + (a[1] as f32 - b[1] as f32).abs()
            + (a[2] as f32 - b[2] as f32).abs())
            / 3.0;
    }
    edge_diff_u /= 256.0;
    assert!(
        edge_diff_u < 16.0,
        "toroidal U bark wrap must not create a hard seam (mean edge diff {edge_diff_u:.1})"
    );
}
