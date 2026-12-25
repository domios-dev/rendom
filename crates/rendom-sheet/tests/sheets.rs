use rendom_core::FrameRate;
use rendom_image::{ColorSpace, Extent2D, Frame, FrameMetadata, Image, Layer, PixelFormat};
use rendom_output::{VideoConfig, VideoEncoder, read_png};
use rendom_sheet::{
    COLOR_HAND_BORDER, COLOR_HAND_FILL, COLOR_MODEL_PERSON, COLOR_OBJECT_BORDER, COLOR_OBJECT_FILL,
    COLOR_REAL_PERSON, COLOR_STONE_BORDER, COLOR_STONE_FILL, ClipMetadata, ClipQuality,
    CompareOptions, ContactFrame, ContactSheetOptions, HAND_WIDTH_M, IdLayerMap, PERSON_HEIGHT_M,
    RectPx, Rgb, ScaleSheetInput, ScaleSheetOptions, StoneSpec, StrikeMarker, VariantDiff,
    VariantEntry, VariantSheetOptions, build_contact_sheet, build_scale_sheet, build_strike_sheet,
    build_variant_sheet, compare_frames, compare_images, write_sheet_png,
};
use std::collections::BTreeMap;

/// Scans `rect` inside `image` and returns `(width_px, height_px)` of the tight bounding box of
/// pixels matching `predicate`.
fn measure_pixel_bbox(
    image: &Image,
    rect: RectPx,
    predicate: impl Fn(Rgb) -> bool,
) -> Option<(u32, u32)> {
    let w = image.width();
    let bytes = image.pixels().as_u8().expect("sheet image must be Rgb8");
    let mut min_x = u32::MAX;
    let mut max_x = 0u32;
    let mut min_y = u32::MAX;
    let mut max_y = 0u32;
    let mut found = false;

    for y in rect.y..rect.bottom() {
        for x in rect.x..rect.right() {
            let idx = ((y as usize) * (w as usize) + (x as usize)) * 3;
            let rgb = [bytes[idx], bytes[idx + 1], bytes[idx + 2]];
            if predicate(rgb) {
                found = true;
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
    }

    if found {
        Some((max_x - min_x + 1, max_y - min_y + 1))
    } else {
        None
    }
}

fn is_object_pixel(c: Rgb) -> bool {
    c == COLOR_OBJECT_FILL || c == COLOR_OBJECT_BORDER
}

fn is_stone_pixel(c: Rgb) -> bool {
    c == COLOR_STONE_FILL || c == COLOR_STONE_BORDER
}

fn is_hand_pixel(c: Rgb) -> bool {
    c == COLOR_HAND_FILL || c == COLOR_HAND_BORDER
}

fn make_solid_rgb8(w: u32, h: u32, color: Rgb) -> Image {
    let mut data = vec![0u8; (w as usize) * (h as usize) * 3];
    let (chunks, _) = data.as_chunks_mut::<3>();
    for px in chunks {
        *px = color;
    }
    Image::from_u8(
        Extent2D::new(w, h).unwrap(),
        PixelFormat::Rgb8,
        ColorSpace::Srgb,
        data,
    )
    .unwrap()
}

fn paint_square(img: &mut Image, x0: u32, y0: u32, size: u32, color: Rgb) {
    let w = img.width();
    let buf = img.pixels_mut().as_u8_mut().unwrap();
    for y in y0..(y0 + size) {
        for x in x0..(x0 + size) {
            let idx = ((y as usize) * (w as usize) + (x as usize)) * 3;
            buf[idx..idx + 3].copy_from_slice(&color);
        }
    }
}

#[test]
fn scale_sheet_tower_34m_pixels_agree_within_one_pixel_and_match_json() {
    let input = ScaleSheetInput::single_box("castle_tower", "tower", [8.0, 6.0, 34.0])
        .with_stone(StoneSpec::new(0.8, 0.4, 0.4));
    let res = build_scale_sheet(&input, &ScaleSheetOptions::default()).unwrap();
    let d = &res.data;

    assert!(!d.is_model);
    assert_eq!(d.scale_label, "1:1");
    assert_eq!(d.grid_step_scene_m, 10.0);
    assert_eq!(d.grid_step_real_m, 10.0);
    assert_eq!(d.scene_size_m, [8.0, 6.0, 34.0]);
    assert_eq!(d.real_size_m, [8.0, 6.0, 34.0]);
    assert_eq!(d.persons.len(), 1);
    assert_eq!(d.persons[0].role, "real");
    assert!(d.summary_line.contains("castle_tower"));
    assert!(d.summary_line.contains("tower"));
    assert!(d.summary_line.contains("8-160 m"));
    assert!(d.summary_line.contains("1:1"));
    assert!(d.summary_line.contains("as high as 19.4 persons"));

    let ppm = d.pixels_per_scene_metre;

    // Measure actual rendered pixels in Front, Side and Top views
    let (front_w_px, front_h_px) =
        measure_pixel_bbox(&res.image, d.views.front, is_object_pixel).expect("front box painted");
    let (side_d_px, side_h_px) =
        measure_pixel_bbox(&res.image, d.views.side, is_object_pixel).expect("side box painted");
    let (top_w_px, top_d_px) =
        measure_pixel_bbox(&res.image, d.views.top, is_object_pixel).expect("top box painted");
    let (_, person_h_px) =
        measure_pixel_bbox(&res.image, d.views.front, |c| c == COLOR_REAL_PERSON)
            .expect("real person painted");

    // All three views use one shared scale and agree with written measures within 1 pixel
    assert_eq!(front_w_px, top_w_px);
    assert_eq!(front_h_px, side_h_px);
    assert_eq!(side_d_px, top_d_px);

    assert!(
        (front_w_px as f64 - d.scene_size_m[0] * ppm).abs() <= 1.0,
        "width px {front_w_px} vs expected {}",
        d.scene_size_m[0] * ppm
    );
    assert!(
        (side_d_px as f64 - d.scene_size_m[1] * ppm).abs() <= 1.0,
        "depth px {side_d_px} vs expected {}",
        d.scene_size_m[1] * ppm
    );
    assert!(
        (front_h_px as f64 - d.scene_size_m[2] * ppm).abs() <= 1.0,
        "height px {front_h_px} vs expected {}",
        d.scene_size_m[2] * ppm
    );
    assert!(
        (person_h_px as f64 - PERSON_HEIGHT_M * ppm).abs() <= 1.0,
        "person px {person_h_px} vs expected {}",
        PERSON_HEIGHT_M * ppm
    );

    // JSON holds exact same numbers as rendered pixels
    assert_eq!(d.measured_pixels.width_px, front_w_px);
    assert_eq!(d.measured_pixels.depth_px, side_d_px);
    assert_eq!(d.measured_pixels.height_px, front_h_px);
    assert_eq!(d.measured_pixels.real_person_px, person_h_px);
    assert_eq!(d.measured_pixels.model_person_px, None);

    // Verify stone vs 0.1 m hand width in the stone panel
    let stone_view = d.views.stone.expect("stone view present");
    let stone_meta = d.stone.as_ref().expect("stone JSON present");
    let (stone_w_px, stone_h_px) =
        measure_pixel_bbox(&res.image, stone_view, is_stone_pixel).expect("stone painted");
    let (hand_w_px, _) =
        measure_pixel_bbox(&res.image, stone_view, is_hand_pixel).expect("hand bar painted");
    assert_eq!(stone_w_px, stone_meta.stone_width_px);
    assert_eq!(stone_h_px, stone_meta.stone_height_px);
    assert_eq!(hand_w_px, stone_meta.hand_width_px);
    assert!((stone_w_px as f64 - 0.8 * stone_meta.pixels_per_real_metre).abs() <= 1.0);
    assert!((hand_w_px as f64 - HAND_WIDTH_M * stone_meta.pixels_per_real_metre).abs() <= 1.0);

    // JSON round-trip
    let json = serde_json::to_string(&res.data).unwrap();
    let decoded: rendom_sheet::ScaleSheetData = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, res.data);
}

#[test]
fn scale_sheet_model_7m_at_1_to_24_shows_both_persons_and_exact_pixels() {
    let input = ScaleSheetInput::single_box("west_tower_model", "fantasy_tower", [1.2, 1.5, 7.0])
        .with_scale(24.0)
        .with_stone(StoneSpec::new(0.8 / 24.0, 0.4 / 24.0, 0.4 / 24.0));
    let res = build_scale_sheet(&input, &ScaleSheetOptions::default()).unwrap();
    let d = &res.data;

    assert!(d.is_model);
    assert_eq!(d.scale_label, "1:24");
    assert_eq!(d.grid_step_scene_m, 1.0);
    assert_eq!(d.grid_step_real_m, 24.0);
    assert!((d.real_size_m[0] - 28.8).abs() < 1e-6);
    assert!((d.real_size_m[1] - 36.0).abs() < 1e-6);
    assert!((d.real_size_m[2] - 168.0).abs() < 1e-6);
    assert_eq!(d.persons.len(), 2);
    assert_eq!(d.persons[0].role, "real");
    assert_eq!(d.persons[1].role, "model");
    assert!((d.persons[1].scene_height_m - PERSON_HEIGHT_M / 24.0).abs() < 1e-9);
    assert!(d.summary_line.contains("1:24"));
    assert!(d.summary_line.contains("96.0 model persons"));

    let ppm = d.pixels_per_scene_metre;
    let (front_w_px, front_h_px) =
        measure_pixel_bbox(&res.image, d.views.front, is_object_pixel).unwrap();
    let (side_d_px, side_h_px) =
        measure_pixel_bbox(&res.image, d.views.side, is_object_pixel).unwrap();
    let (top_w_px, top_d_px) =
        measure_pixel_bbox(&res.image, d.views.top, is_object_pixel).unwrap();
    let (_, real_person_px) =
        measure_pixel_bbox(&res.image, d.views.front, |c| c == COLOR_REAL_PERSON)
            .expect("real person painted");
    let (_, model_person_px) =
        measure_pixel_bbox(&res.image, d.views.front, |c| c == COLOR_MODEL_PERSON)
            .expect("model-world person painted");

    assert_eq!(front_w_px, top_w_px);
    assert_eq!(front_h_px, side_h_px);
    assert_eq!(side_d_px, top_d_px);

    assert!((front_w_px as f64 - 1.2 * ppm).abs() <= 1.0);
    assert!((side_d_px as f64 - 1.5 * ppm).abs() <= 1.0);
    assert!((front_h_px as f64 - 7.0 * ppm).abs() <= 1.0);
    assert!((real_person_px as f64 - PERSON_HEIGHT_M * ppm).abs() <= 1.0);
    assert!(
        (model_person_px as f64 - (PERSON_HEIGHT_M / 24.0) * ppm).abs() <= 1.0,
        "model person px {model_person_px} vs expected {}",
        (PERSON_HEIGHT_M / 24.0) * ppm
    );

    assert_eq!(d.measured_pixels.real_person_px, real_person_px);
    assert_eq!(d.measured_pixels.model_person_px, Some(model_person_px));
}

#[test]
fn scale_sheet_rejects_missing_or_zero_size() {
    let bad = ScaleSheetInput::single_box("bad", "tower", [0.0, 4.0, 10.0]);
    let err = build_scale_sheet(&bad, &ScaleSheetOptions::default()).unwrap_err();
    assert_eq!(err.code, "size.missing");
}

#[test]
fn contact_sheet_24_frames_and_strike_sheet_and_too_many() {
    let mut frames = Vec::new();
    for i in 0..24u32 {
        let r = ((i * 10) % 255) as u8;
        let g = (40 + (i * 7) % 180) as u8;
        let b = (180 - (i * 5) % 150) as u8;
        let img = make_solid_rgb8(160, 90, [r, g, b]);
        let strike = match i {
            4 => Some("light.on".to_string()),
            12 => Some("tower.hit".to_string()),
            20 => Some("towers.fall".to_string()),
            _ => None,
        };
        frames.push(ContactFrame::new(img, i, i as f64 / 24.0, strike));
    }

    let opts = ContactSheetOptions {
        title: "CASTLE DRAFT — 24 FRAMES".to_string(),
        columns: 6,
        max_images: 24,
        thumb_width: 220,
        padding: 12,
    };
    let sheet = build_contact_sheet(&frames, &opts).unwrap();
    assert_eq!(sheet.data.tile_count, 24);
    assert_eq!(sheet.data.columns, 6);
    assert_eq!(sheet.data.rows, 4);
    assert_eq!(sheet.data.tiles[4].frame_index, Some(4));
    assert_eq!(sheet.data.tiles[4].strike.as_deref(), Some("light.on"));
    assert_eq!(sheet.data.tiles[12].frame_index, Some(12));
    assert_eq!(sheet.data.tiles[12].strike.as_deref(), Some("tower.hit"));
    assert!((sheet.data.tiles[12].time_seconds.unwrap() - 0.5).abs() < 1e-9);
    assert_eq!(sheet.data.tiles[7].strike, None);

    // Too many frames -> sheet.too_many with the step that fits
    let too_small_opts = ContactSheetOptions {
        max_images: 10,
        ..opts.clone()
    };
    let err = build_contact_sheet(&frames, &too_small_opts).unwrap_err();
    assert_eq!(err.code, "sheet.too_many");
    assert!(
        err.next.contains("step 3"),
        "expected step 3 in next hint, got: {}",
        err.next
    );

    // Strike sheet shows before, at, after for each strike
    let strikes = vec![
        StrikeMarker::new("light.on", 4),
        StrikeMarker::new("tower.hit", 12),
        StrikeMarker::new("towers.fall", 20),
    ];
    let strike_sheet = build_strike_sheet(&frames, &strikes, &opts).unwrap();
    assert_eq!(strike_sheet.data.columns, 3);
    assert_eq!(strike_sheet.data.rows, 3);
    assert_eq!(strike_sheet.data.tile_count, 9);

    let indices: Vec<Option<u32>> = strike_sheet
        .data
        .tiles
        .iter()
        .map(|t| t.frame_index)
        .collect();
    assert_eq!(
        indices,
        vec![
            Some(3),
            Some(4),
            Some(5),
            Some(11),
            Some(12),
            Some(13),
            Some(19),
            Some(20),
            Some(21),
        ]
    );
    let roles: Vec<Option<&str>> = strike_sheet
        .data
        .tiles
        .iter()
        .map(|t| t.role.as_deref())
        .collect();
    assert_eq!(roles[0], Some("BEFORE"));
    assert_eq!(roles[1], Some("AT STRIKE"));
    assert_eq!(roles[2], Some("AFTER"));
    assert_eq!(
        strike_sheet.data.tiles[4].strike.as_deref(),
        Some("tower.hit")
    );
}

#[test]
fn compare_equal_images_and_changed_square_with_id_layer() {
    let img_a = make_solid_rgb8(200, 100, [30, 30, 30]);
    let eq_res = compare_images(&img_a, &img_a, None, &CompareOptions::default()).unwrap();
    assert_eq!(eq_res.data.mean_difference, 0.0);
    assert_eq!(eq_res.data.largest_difference.value, 0.0);
    assert_eq!(eq_res.data.changed_pixels, 0);
    assert_eq!(eq_res.data.changed_region, None);
    assert_eq!(eq_res.data.largest_difference.object, None);

    // Change one exact 20x20 square at (60, 40) from [30, 30, 30] to [180, 180, 180]
    let mut img_b = img_a.clone();
    paint_square(&mut img_b, 60, 40, 20, [180, 180, 180]);

    let mut id_buf = vec![1u32; 200 * 100];
    for y in 40..60 {
        for x in 60..80 {
            id_buf[y * 200 + x] = 7;
        }
    }
    let id_img = Image::from_u32(
        Extent2D::new(200, 100).unwrap(),
        PixelFormat::R32U,
        ColorSpace::Data,
        id_buf,
    )
    .unwrap();

    let mut names = BTreeMap::new();
    names.insert(1, "background".to_string());
    names.insert(7, "person".to_string());

    let frame_a =
        Frame::from_color(FrameMetadata::at_frame_rate(10, 24, 1), img_a.clone()).unwrap();
    let frame_b = Frame::from_color(FrameMetadata::at_frame_rate(10, 24, 1), img_b.clone())
        .unwrap()
        .with_layer(Layer::ids("ids", id_img.clone()).unwrap())
        .unwrap();

    let opts = CompareOptions {
        label_a: "rev 11".to_string(),
        label_b: "rev 12".to_string(),
        at: Some("light.on".to_string()),
        ..CompareOptions::default()
    };
    let cmp = compare_frames(&frame_a, &frame_b, Some(&names), &opts).unwrap();

    let expected_val = 150.0 / 255.0;
    let expected_mean = (expected_val as f64) * (400.0 / 20_000.0);
    assert!((cmp.data.largest_difference.value - expected_val).abs() < 1e-4);
    assert!((cmp.data.mean_difference - expected_mean).abs() < 1e-6);
    assert_eq!(cmp.data.changed_pixels, 400);

    let region = cmp.data.changed_region.expect("changed region present");
    assert_eq!(region.x, 60);
    assert_eq!(region.y, 40);
    assert_eq!(region.width, 20);
    assert_eq!(region.height, 20);

    let peak_px = cmp
        .data
        .largest_difference
        .pixel
        .expect("peak pixel present");
    assert!((60..80).contains(&peak_px[0]));
    assert!((40..60).contains(&peak_px[1]));
    let screen = cmp
        .data
        .largest_difference
        .screen
        .expect("screen pct present");
    assert!((screen[0] - 35.0).abs() <= 1.0, "screen x {screen:?}");
    assert!((screen[1] - 50.0).abs() <= 1.0, "screen y {screen:?}");
    assert_eq!(cmp.data.largest_difference.object_id, Some(7));
    assert_eq!(
        cmp.data.largest_difference.object.as_deref(),
        Some("person")
    );

    // Also test IdLayerMap directly
    let id_map = IdLayerMap::new(id_img, names);
    let cmp2 = compare_images(&img_a, &img_b, Some(&id_map), &opts).unwrap();
    assert_eq!(cmp.image, cmp2.image);
    assert_eq!(cmp.data, cmp2.data);
}

#[test]
fn compare_refuses_different_size_with_compare_size_and_fits_on_request() {
    let big = make_solid_rgb8(240, 120, [40, 50, 60]);
    let small = make_solid_rgb8(120, 60, [40, 50, 60]);

    let err = compare_images(&big, &small, None, &CompareOptions::default()).unwrap_err();
    assert_eq!(err.code, "compare.size");

    let fit_opts = CompareOptions {
        fit_to_smaller: true,
        ..CompareOptions::default()
    };
    let res = compare_images(&big, &small, None, &fit_opts).unwrap();
    assert!(res.data.resized_to_smaller);
    assert_eq!(res.data.compared_size, [120, 60]);
    assert_eq!(res.data.mean_difference, 0.0);
    assert_eq!(res.data.largest_difference.value, 0.0);
}

#[test]
fn variant_sheet_lists_differences_below_each_variant() {
    let base_img = make_solid_rgb8(160, 90, [30, 40, 60]);
    let v1_img = make_solid_rgb8(160, 90, [60, 40, 30]);
    let v2_img = make_solid_rgb8(160, 90, [30, 70, 50]);

    let variants = vec![
        VariantEntry::new("scene", base_img, vec![]),
        VariantEntry::new(
            "person_left",
            v1_img,
            vec![VariantDiff::new("person.screen.x", "82", "72")],
        ),
        VariantEntry::new(
            "warm_fog",
            v2_img,
            vec![
                VariantDiff::new("fog.density", "0.02", "0.05"),
                VariantDiff::new("sun.tint", "cool", "warm"),
            ],
        ),
    ];

    let opts = VariantSheetOptions {
        title: "LIGHTING & FRAMING VARIANTS".to_string(),
        at: Some("light.on".to_string()),
        ..VariantSheetOptions::default()
    };
    let sheet = build_variant_sheet(&variants, &opts).unwrap();
    assert_eq!(sheet.data.variants.len(), 3);
    assert_eq!(sheet.data.variants[1].diffs[0].what, "person.screen.x");
    assert_eq!(sheet.data.variants[2].diffs.len(), 2);
}

#[test]
fn clip_json_agrees_with_ffprobe_on_real_test_clip() {
    let tmp_dir =
        std::env::temp_dir().join(format!("rendom_sheet_clip_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let clip_path = tmp_dir.join("test_clip.mp4");
    let cfg = VideoConfig::h264_bt709(320, 180, (24, 1));
    let mut enc = VideoEncoder::start(&clip_path, cfg).expect("start VideoEncoder");
    for i in 0..24u8 {
        let frame_img = make_solid_rgb8(320, 180, [24 + i * 4, 48, 72]);
        enc.write_frame(&frame_img).unwrap();
    }
    let summary = enc.finish().unwrap();
    assert_eq!(summary.frames_written, 24);

    let rate = FrameRate::new(24, 1).unwrap();
    let meta = ClipMetadata::new(
        "test_clip.mp4",
        12,
        5,
        ClipQuality::Draft,
        0,
        24,
        rate,
        [320, 180],
    )
    .unwrap();

    let sidecar_path = meta.write_beside(&clip_path).unwrap();
    assert_eq!(sidecar_path, tmp_dir.join("clip.json"));

    let reloaded = ClipMetadata::read_from_path(&sidecar_path).unwrap();
    assert_eq!(reloaded, meta);
    assert!((reloaded.duration_seconds() - 1.0).abs() < 1e-9);

    let probed = reloaded.verify_against_clip(&clip_path).unwrap();
    assert_eq!(probed.frame_count, 24);
    assert_eq!(probed.frame_rate, rate);
    assert_eq!(probed.size, [320, 180]);

    // Wrong frame count must be refused with clip.mismatch
    let mut wrong = reloaded.clone();
    wrong.frame_count = 25;
    let mismatch = wrong.verify_against_clip(&clip_path).unwrap_err();
    assert_eq!(mismatch.code, "clip.mismatch");

    // Verify PNG write via rendom-output round-trips pixel-identically
    let png_path = tmp_dir.join("roundtrip.png");
    let small_img = make_solid_rgb8(64, 48, [12, 34, 56]);
    write_sheet_png(&small_img, &png_path).unwrap();
    let decoded_png = read_png(&png_path).unwrap();
    assert_eq!(decoded_png, small_img);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn identical_inputs_produce_byte_identical_sheets_every_run() {
    let scale_in = ScaleSheetInput::single_box("det_tower", "fantasy_tower", [1.2, 1.2, 7.0])
        .with_scale(24.0)
        .with_stone(StoneSpec::new(0.033, 0.017, 0.017));
    let s1 = build_scale_sheet(&scale_in, &ScaleSheetOptions::default()).unwrap();
    let s2 = build_scale_sheet(&scale_in, &ScaleSheetOptions::default()).unwrap();
    assert_eq!(s1.image, s2.image);
    assert_eq!(s1.data, s2.data);

    let frames: Vec<ContactFrame> = (0..6u32)
        .map(|i| {
            ContactFrame::new(
                make_solid_rgb8(96, 54, [20 * i as u8, 60, 120]),
                i,
                i as f64 / 24.0,
                if i == 3 {
                    Some("hit".to_string())
                } else {
                    None
                },
            )
        })
        .collect();
    let c1 = build_contact_sheet(&frames, &ContactSheetOptions::default()).unwrap();
    let c2 = build_contact_sheet(&frames, &ContactSheetOptions::default()).unwrap();
    assert_eq!(c1.image, c2.image);
    assert_eq!(c1.data, c2.data);

    let st1 = build_strike_sheet(
        &frames,
        &[StrikeMarker::new("hit", 3)],
        &ContactSheetOptions::default(),
    )
    .unwrap();
    let st2 = build_strike_sheet(
        &frames,
        &[StrikeMarker::new("hit", 3)],
        &ContactSheetOptions::default(),
    )
    .unwrap();
    assert_eq!(st1.image, st2.image);
    assert_eq!(st1.data, st2.data);

    let mut b = make_solid_rgb8(120, 80, [40, 40, 40]);
    let a = b.clone();
    paint_square(&mut b, 30, 20, 16, [200, 100, 50]);
    let cmp1 = compare_images(&a, &b, None, &CompareOptions::default()).unwrap();
    let cmp2 = compare_images(&a, &b, None, &CompareOptions::default()).unwrap();
    assert_eq!(cmp1.image, cmp2.image);
    assert_eq!(cmp1.data, cmp2.data);

    let vars = vec![
        VariantEntry::new("base", a, vec![]),
        VariantEntry::new("alt", b, vec![VariantDiff::new("light", "0.5", "1.0")]),
    ];
    let v1 = build_variant_sheet(&vars, &VariantSheetOptions::default()).unwrap();
    let v2 = build_variant_sheet(&vars, &VariantSheetOptions::default()).unwrap();
    assert_eq!(v1.image, v2.image);
    assert_eq!(v1.data, v2.data);

    // Variant sheet caps displayed diff lines at 6 per card even with 15 diffs, keeping all 15 in JSON
    let many_diffs: Vec<VariantDiff> = (0..15)
        .map(|i| VariantDiff::new(format!("looks.slate.values.k{i}"), "0", "1"))
        .collect();
    let many_vars = vec![
        VariantEntry::new("base", make_solid_rgb8(160, 120, [20, 20, 20]), vec![]),
        VariantEntry::new("many", make_solid_rgb8(160, 120, [80, 80, 80]), many_diffs),
    ];
    let capped = build_variant_sheet(&many_vars, &VariantSheetOptions::default()).unwrap();
    assert_eq!(capped.data.variants[1].diffs.len(), 15);
    // Card height stays bounded by 6 lines (footer_h = 20 + 6*20 = 140), never ballooning to 15 lines
    assert!(
        capped.data.variants[1].rect.height <= 36 + 315 + 140 + 16,
        "variant card height {} ballooned beyond 6-line cap",
        capped.data.variants[1].rect.height
    );
}

#[test]
fn knob_sheet_renders_low_default_high_and_reports_difference() {
    use rendom_sheet::{KnobSheetOptions, KnobTile, build_knob_sheet};

    let low = make_solid_rgb8(160, 120, [30, 40, 55]);
    let def = make_solid_rgb8(160, 120, [80, 100, 130]);
    let high = make_solid_rgb8(160, 120, [200, 215, 235]);
    let tiles = vec![
        KnobTile::new("LOW", "0 share", low),
        KnobTile::new("DEFAULT", "0.5 share", def),
        KnobTile::new("HIGH", "1 share", high),
    ];
    let opts = KnobSheetOptions {
        target: "slate".into(),
        knob: "wet".into(),
        unit: "share".into(),
        range: "0 to 1 share".into(),
        default_label: "0.5 share".into(),
        see: "how wet the faces are that look up".into(),
        at: Some("0f".into()),
        current: Some("0.7 share".into()),
        range_note: Some("HIGH chosen at 4x default (range goes to 1000)".into()),
        tint_note: None,
        better_view: None,
        tile_width: 240,
        padding: 12,
        ..Default::default()
    };

    let res = build_knob_sheet(&tiles, &opts).expect("knob sheet builds");
    assert_eq!(res.data.schema, "rendom.knob_sheet/1");
    assert_eq!(res.data.tiles.len(), 3);
    assert_eq!(res.data.tiles[0].role, "LOW");
    assert_eq!(res.data.tiles[1].role, "DEFAULT");
    assert_eq!(res.data.tiles[2].role, "HIGH");
    assert!(res.data.mean_low_high_diff > 0.5);
    assert!(res.data.max_low_high_diff > 0.6);
    assert!(!res.data.barely_visible);
    assert!(res.data.better_view.is_none());
    assert!(res.data.range_note.as_deref().unwrap().contains("1000"));

    // Deterministic output across repeated runs
    let res2 = build_knob_sheet(&tiles, &opts).unwrap();
    assert_eq!(res.image, res2.image);

    // Near-zero difference (not just exact zero!) triggers barely_visible and names better_view
    let low_same = make_solid_rgb8(160, 120, [50, 50, 50]);
    let mut high_data = vec![50u8; 160 * 120 * 3];
    high_data[0] = 100;
    high_data[1] = 100;
    high_data[2] = 100; // 1 pixel changed out of 19200 -> mean ~0.00001
    let high_tiny = Image::from_u8(
        Extent2D::new(160, 120).unwrap(),
        PixelFormat::Rgb8,
        ColorSpace::Srgb,
        high_data,
    )
    .unwrap();
    let tiny_tiles = vec![
        KnobTile::new("LOW", "0 share", low_same.clone()),
        KnobTile::new("DEFAULT", "0.5 share", low_same),
        KnobTile::new("HIGH", "1 share", high_tiny).with_note("range -> 1 share"),
    ];
    let tiny_opts = KnobSheetOptions {
        better_view: Some("Better view: shot \"closeup\" at --at 2.5s".into()),
        ..opts.clone()
    };
    let tiny_res = build_knob_sheet(&tiny_tiles, &tiny_opts).expect("near-zero sheet builds");
    assert!(tiny_res.data.max_low_high_diff > 0.1);
    assert!(tiny_res.data.mean_low_high_diff < 0.0005);
    assert!(tiny_res.data.barely_visible);
    assert!(
        tiny_res
            .data
            .better_view
            .as_deref()
            .unwrap()
            .contains("closeup")
    );
    assert!(tiny_res.image.height() > res.image.height());

    // Refuses fewer than 2 tiles
    let err = build_knob_sheet(&tiles[..1], &opts).unwrap_err();
    assert_eq!(err.code, "sheet.empty");

    // Nearly equal pictures across the whole frame (mean ~0.008, ~2/255) MUST be called barely_visible.
    let low_008 = make_solid_rgb8(160, 120, [60, 68, 82]);
    let high_008 = make_solid_rgb8(160, 120, [62, 70, 84]);
    let eq_tiles = vec![
        KnobTile::new("LOW", "0", low_008.clone()),
        KnobTile::new("MID", "0.5", low_008),
        KnobTile::new("HIGH", "1", high_008),
    ];
    let eq_res = build_knob_sheet(&eq_tiles, &opts).expect("0.008 sheet builds");
    assert!(
        (eq_res.data.mean_low_high_diff - 0.0078).abs() < 0.002,
        "mean diff was {}",
        eq_res.data.mean_low_high_diff
    );
    assert!(
        eq_res.data.barely_visible,
        "mean ~0.008 across nearly identical tiles must be barely_visible"
    );

    // Small target object (2% of frame) with strong change (+100/255) judged via IDs layer:
    // whole-frame mean is tiny (~0.008), yet on the thing itself the eye clearly sees the change!
    let w = 100u32;
    let h = 100u32;
    let mut lo_rgb = vec![30u8; (w * h * 3) as usize];
    let mut hi_rgb = vec![30u8; (w * h * 3) as usize];
    let mut ids_u32 = vec![0u32; (w * h * 2) as usize];
    let target_id = 42u32;
    for y in 40..50 {
        for x in 40..60 {
            let idx = (y * w + x) as usize;
            lo_rgb[idx * 3] = 50;
            lo_rgb[idx * 3 + 1] = 60;
            lo_rgb[idx * 3 + 2] = 80;
            hi_rgb[idx * 3] = 160;
            hi_rgb[idx * 3 + 1] = 170;
            hi_rgb[idx * 3 + 2] = 190;
            ids_u32[idx * 2] = target_id;
            ids_u32[idx * 2 + 1] = 1;
        }
    }
    let ext = Extent2D::new(w, h).unwrap();
    let lo_img = Image::from_u8(ext, PixelFormat::Rgb8, ColorSpace::Srgb, lo_rgb).unwrap();
    let hi_img = Image::from_u8(ext, PixelFormat::Rgb8, ColorSpace::Srgb, hi_rgb).unwrap();
    let id_img = Image::from_u32(ext, PixelFormat::Rg32U, ColorSpace::Data, ids_u32).unwrap();
    let small_tiles = vec![
        KnobTile::new("LOW", "0", lo_img.clone()).with_ids(id_img.clone()),
        KnobTile::new("HIGH", "1", hi_img).with_ids(id_img),
    ];
    let small_opts = KnobSheetOptions {
        target_object_ids: vec![target_id],
        ..opts.clone()
    };
    let small_res = build_knob_sheet(&small_tiles, &small_opts).expect("masked sheet builds");
    assert!(
        small_res.data.mean_low_high_diff < 0.01,
        "whole-frame mean should stay tiny: {}",
        small_res.data.mean_low_high_diff
    );
    assert!(
        small_res.data.thing_mean_diff.unwrap() > 0.3,
        "thing mean should be large: {:?}",
        small_res.data.thing_mean_diff
    );
    assert!(
        !small_res.data.barely_visible,
        "clear change on the thing itself must NOT be barely_visible"
    );
}
