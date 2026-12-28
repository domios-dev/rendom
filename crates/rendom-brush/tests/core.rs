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
    // 1. Dark drying edge: average alpha in rim ring (30..36) > interior center (68..92).
    let mut rim_sum = 0.0f32;
    let mut rim_n = 0u32;
    let mut mid_sum = 0.0f32;
    let mut mid_n = 0u32;
    for y in 30..130 {
        for x in 30..130 {
            let a = layer.alpha[layer.idx(x, y)];
            let near_edge = x <= 35 || x >= 125 || y <= 35 || y >= 125;
            if near_edge {
                rim_sum += a;
                rim_n += 1;
            } else if (65..95).contains(&x) && (65..95).contains(&y) {
                mid_sum += a;
                mid_n += 1;
            }
        }
    }
    let rim_avg = rim_sum / rim_n as f32;
    let mid_avg = mid_sum / mid_n as f32;
    assert!(
        rim_avg > mid_avg * 1.05,
        "expected capillary edge darkening: rim_avg={rim_avg:.4} vs mid_avg={mid_avg:.4}"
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

    // 3. Dry-brush lift measurably reduces pigment along lifted stroke.
    let before_mid = c.layers[wash_idx].alpha[80 * 160 + 80];
    lift_wash(&mut c, "wash", &[[50.0, 80.0], [110.0, 80.0]], 20.0, 0.95, 0.35, 12);
    let after_mid = c.layers[wash_idx].alpha[80 * 160 + 80];
    assert!(
        after_mid < before_mid * 0.75,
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
