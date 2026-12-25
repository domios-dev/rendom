use rendom_core::{Camera, Tick};
use rendom_letters::*;
use std::path::Path;

#[test]
fn bundled_fonts_have_licences_beside_them_and_parse() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for b in BuiltinFont::ALL {
        let info = b.info();
        let font_path = repo_root.join(b.repo_path());
        let licence_path = repo_root.join(b.licence_path());
        assert!(font_path.is_file(), "font missing: {}", font_path.display());
        assert!(
            licence_path.is_file(),
            "licence missing beside font: {}",
            licence_path.display()
        );
        assert_eq!(
            font_path.parent(),
            licence_path.parent(),
            "licence must stand beside font"
        );
        let licence_disk = std::fs::read_to_string(&licence_path).unwrap();
        assert!(
            licence_disk.contains("SIL OPEN FONT LICENSE"),
            "unexpected licence text in {}",
            licence_path.display()
        );
        assert_eq!(info.licence, "SIL Open Font License 1.1");
        assert_eq!(info.licence_file.as_deref(), Some(b.licence_path()));

        let loaded = LoadedFont::builtin(b);
        assert_eq!(loaded.info().digest, b.digest());
    }
}

#[test]
fn english_and_russian_setting_with_kerning_joined_letters_wrapping_alignment_and_missing_char() {
    let written = LoadedFont::builtin(BuiltinFont::Written);
    let plain = LoadedFont::builtin(BuiltinFont::Plain);

    // 1. English line with classic kerning pairs and joined script alternates (Caveat calt/liga).
    let en_written = set_text(
        &written,
        &TextSpec::new("It isn't there at all. Wave To final off.", 1.0),
    )
    .expect("English written text sets cleanly");
    assert!(
        en_written.shaping.kerning_adjustments > 0,
        "expected kerning adjustments on English written line, got {:?}",
        en_written.shaping
    );
    assert!(
        en_written.shaping.joined_substitutions > 0,
        "expected joined-letter substitutions on English written line, got {:?}",
        en_written.shaping
    );

    // 2. Russian line with kerning and contextual/joined forms.
    let ru_written = set_text(
        &written,
        &TextSpec::new("Зимний замок в тишине ночи. Там его нет.", 1.0),
    )
    .expect("Russian written text sets cleanly");
    assert!(
        ru_written.shaping.kerning_adjustments > 0,
        "expected kerning adjustments on Russian written line, got {:?}",
        ru_written.shaping
    );
    assert!(
        ru_written.shaping.joined_substitutions > 0,
        "expected joined-letter substitutions on Russian written line, got {:?}",
        ru_written.shaping
    );

    // Also verify plain font shapes both English (with fi/fl ligatures & AV kerning) and Russian.
    let en_plain = set_text(&plain, &TextSpec::new("AVATAR flight office", 1.0)).unwrap();
    assert!(en_plain.shaping.kerning_adjustments > 0);
    assert!(en_plain.shaping.joined_substitutions > 0);

    let ru_plain = set_text(&plain, &TextSpec::new("ТАЙНА РАДОСТЬ снег и ветер", 1.0)).unwrap();
    assert!(ru_plain.shaping.kerning_adjustments > 0);

    // 3. Line wrapping for a given width + Left / Middle / Right alignment.
    let wrapped = set_text(
        &plain,
        &TextSpec::new("It isn't there at all in the winter sky", 1.0)
            .with_max_width(8.0)
            .with_align(Align::Left),
    )
    .unwrap();
    assert!(wrapped.lines.len() >= 2, "expected wrapped lines");
    for line in &wrapped.lines {
        assert!(
            line.width <= 8.05,
            "wrapped line {:?} width {} exceeded max_width 8.0",
            line.text,
            line.width
        );
    }

    let left = set_text(
        &plain,
        &TextSpec::new("Short\nMuch longer second line", 1.0).with_align(Align::Left),
    )
    .unwrap();
    assert!((left.lines[0].start_x - left.lines[1].start_x).abs() < 1e-4);

    let middle = set_text(
        &plain,
        &TextSpec::new("Short\nMuch longer second line", 1.0).with_align(Align::Middle),
    )
    .unwrap();
    let mid0 = middle.lines[0].start_x + 0.5 * middle.lines[0].width;
    let mid1 = middle.lines[1].start_x + 0.5 * middle.lines[1].width;
    assert!((mid0 - mid1).abs() < 1e-4);

    let right = set_text(
        &plain,
        &TextSpec::new("Short\nMuch longer second line", 1.0).with_align(Align::Right),
    )
    .unwrap();
    let r0 = right.lines[0].start_x + right.lines[0].width;
    let r1 = right.lines[1].start_x + right.lines[1].width;
    assert!((r0 - r1).abs() < 1e-4);

    // 4. Missing character must be refused with its Unicode name and exact position.
    let err = set_text(&written, &TextSpec::new("Hello\nWinter ☃ snow", 1.0))
        .expect_err("missing snowman character must be refused");
    assert_eq!(err.code, "letters.missing_character");
    assert!(
        err.message.contains("SNOWMAN"),
        "missing character error must include Unicode name: {}",
        err.message
    );
    assert!(
        err.message.contains("line 2") && err.message.contains("column 8"),
        "missing character error must include exact position: {}",
        err.message
    );
}

#[test]
fn distance_layer_matches_font_outlines_within_half_pixel_at_1080x1920_corners_included() {
    // Test with sharp-corner geometric/humanist plain font (acute tips A, V, W, M, Z, N, Д, И)
    // drawn as an 800-pixel-wide line inside a 1080x1920 frame.
    let font = LoadedFont::builtin(BuiltinFont::Plain);
    let mut settings = LetteringSettings::default();
    settings.fine.resolution = 260.0;
    let spec = TextSpec::new("AVWMZ ИДК", 1.0).with_settings(settings);
    let layout = set_text(&font, &spec).unwrap();
    let layer = build_distance_layer(&layout).unwrap();
    let oracle = ExactOutlineOracle::new(&layout);

    // Map the line to be exactly 800 pixels wide inside a 1080x1920 frame.
    let frame_w = 1080u32;
    let line_w_m = layout.bounds[2] - layout.bounds[0];
    let px_per_m = 800.0f32 / line_w_m;
    let m_per_px = 1.0 / px_per_m;

    let min_x = layout.bounds[0] - 2.0 * m_per_px;
    let max_x = layout.bounds[2] + 2.0 * m_per_px;
    let min_z = layout.bounds[1] - 2.0 * m_per_px;
    let max_z = layout.bounds[3] + 2.0 * m_per_px;

    let sample_cols = ((max_x - min_x) * px_per_m).ceil() as u32;
    let sample_rows = ((max_z - min_z) * px_per_m).ceil() as u32;
    assert!(sample_cols <= frame_w);

    let mut max_boundary_err_px = 0.0f32;
    let mut mismatch_outside_half_px = 0usize;
    let mut boundary_pixels = 0usize;

    for row in 0..sample_rows {
        let z = max_z - (row as f32 + 0.5) * m_per_px;
        for col in 0..sample_cols {
            let x = min_x + (col as f32 + 0.5) * m_per_px;
            let d_layer = layer.sample_sharp(x, z);
            let d_exact = oracle.signed_distance(x, z);

            // Check every pixel within 1.5 px of the outline (all edges + sharp corners!).
            if d_exact.abs() <= 1.5 * m_per_px || d_layer.abs() <= 1.5 * m_per_px {
                boundary_pixels += 1;
                let err_px = (d_layer - d_exact).abs() * px_per_m;
                if err_px > max_boundary_err_px {
                    max_boundary_err_px = err_px;
                }
            }

            // Whenever the sign disagrees (inside vs outside), the true outline must lie
            // within <= 0.5 screen pixels of this pixel center!
            if (d_layer < 0.0) != (d_exact < 0.0) {
                let err_px = d_exact.abs() * px_per_m;
                if err_px > 0.5 {
                    mismatch_outside_half_px += 1;
                }
            }
        }
    }

    assert!(boundary_pixels > 1000);
    assert_eq!(
        mismatch_outside_half_px, 0,
        "found {mismatch_outside_half_px} pixels differing from font outline by > 0.5 px \
         (max boundary distance error = {max_boundary_err_px:.3} px)"
    );
    assert!(
        max_boundary_err_px <= 0.5,
        "max boundary error {max_boundary_err_px:.3} px exceeded 0.5 px limit (corners included)"
    );
}

#[test]
fn writing_paths_hand_order_and_standalone_frame_determinism() {
    let font = LoadedFont::builtin(BuiltinFont::Written);
    let spec = TextSpec::new("It isn't\nat all.", 1.0);
    let layout = set_text(&font, &spec).unwrap();
    let layer = build_distance_layer(&layout).unwrap();

    let outlines = extract_outlines(&layout);
    let centres = extract_centre_lines(&layout, Some(&layer));

    assert_eq!(outlines.kind, PathKind::Outline);
    assert_eq!(centres.kind, PathKind::CentreLine);
    assert!(outlines.total_length > 0.0);
    assert!(centres.total_length > 0.0);
    assert!(centres.quality.inferred_from_outlines);
    assert!(
        centres.quality.coverage_iou > 0.50,
        "centre-line coverage IoU too low: {:.3}",
        centres.quality.coverage_iou
    );
    assert!(!centres.quality.notes.is_empty());

    // Strokes must be ordered top line (0) before bottom line (1), and left-to-right per line.
    for pair in centres.strokes.windows(2) {
        assert!(
            pair[0].line <= pair[1].line,
            "lines out of top-to-bottom order"
        );
        if pair[0].line == pair[1].line {
            assert!(
                pair[0].glyph <= pair[1].glyph,
                "glyphs out of left-to-right order on line {}",
                pair[0].line
            );
        }
        assert!(
            (pair[0].start_length + pair[0].length - pair[1].start_length).abs() < 1e-4,
            "cumulative start_length must be contiguous"
        );
    }

    // Asking for any single frame of the 48-frame clip alone produces byte-for-byte the same picture.
    let t24 = 24.0 / 47.0;
    let alone = render_writing_frame(&centres, t24, 320, 180).unwrap();
    let mut seq = Vec::new();
    for f in [0usize, 12, 24, 36, 47] {
        seq.push(render_writing_frame(&centres, f as f32 / 47.0, 320, 180).unwrap());
    }
    assert_eq!(
        alone.pixels().to_le_bytes(),
        seq[2].pixels().to_le_bytes(),
        "standalone frame 24 must match sequence frame 24 bit for bit"
    );
    assert_ne!(seq[0].pixels().to_le_bytes(), seq[2].pixels().to_le_bytes());
    assert_ne!(seq[2].pixels().to_le_bytes(), seq[4].pixels().to_le_bytes());
}

#[test]
fn points_are_even_valid_table_files_and_return_to_exact_places() {
    let font = LoadedFont::builtin(BuiltinFont::Written);
    let spec = TextSpec::new("It isn't there", 1.0);
    let layout = set_text(&font, &spec).unwrap();
    let layer = build_distance_layer(&layout).unwrap();

    for placement in [PointPlacement::Interior, PointPlacement::Outline] {
        let tbl_file = generate_points(&layout, &layer, placement).unwrap();
        assert!(tbl_file.columns.check_points().is_empty());

        // Must parse cleanly as an external `rendom.table/1` file in `rendom-scene`!
        let json = String::from_utf8(tbl_file.to_json_bytes()).unwrap();
        let scene_tbl = rendom_scene::TableFile::read("points.json", &json)
            .expect("must conform to rendom.table/1 schema");
        assert_eq!(scene_tbl.columns.rows(), tbl_file.columns.rows());
        assert!(tbl_file.columns.rows() > 80);

        let rest = tbl_file.columns.vec3s("rest_place").unwrap();
        let start = scatter_and_return(&tbl_file.columns, 0.0, 1.5).unwrap();
        let mid = scatter_and_return(&tbl_file.columns, 0.5, 1.5).unwrap();
        let end = scatter_and_return(&tbl_file.columns, 1.0, 1.5).unwrap();

        assert_eq!(start, rest, "t=0 must match rest_place bit for bit");
        assert_eq!(end, rest, "t=1 must return to rest_place bit for bit");

        // At t=0.5 points must actually have fallen apart substantially.
        let mean_disp: f32 = rest
            .iter()
            .zip(mid.iter())
            .map(|(a, b)| {
                let dx = b[0] - a[0];
                let dy = b[1] - a[1];
                let dz = b[2] - a[2];
                (dx * dx + dy * dy + dz * dz).sqrt()
            })
            .sum::<f32>()
            / rest.len() as f32;
        assert!(
            mean_disp > 0.4,
            "expected points to fall apart at t=0.5, mean displacement was {mean_disp}"
        );
    }
}

#[test]
fn framing_warning_catches_cutoff_and_allows_just_inside_edge() {
    let font = LoadedFont::builtin(BuiltinFont::Plain);
    let layout = set_text(&font, &TextSpec::new("Winter Castle", 1.0)).unwrap();
    let frame = [1080u32, 1920u32];
    let aspect = frame[0] as f32 / frame[1] as f32;

    let camera = Camera {
        pos: [0.0, -38.0, 0.0],
        target: [0.0, 0.0, 0.0],
        vfov: 30.0,
        focus: 38.0,
        aperture: 0.0,
        shift: [0.0, 0.0],
    };
    // Visible half-width at y = 0 (distance 38 m): ~5.73 m (full width ~11.45 m > text width ~8.3 m).
    let half_h = 38.0 * (15.0f32.to_radians()).tan();
    let half_w = half_h * aspect;
    let right_ink = layout.bounds[2];

    // 1. Place the word so its right edge lies 0.02 m *inside* the right frame edge.
    let x_inside = half_w - right_ink - 0.02;
    let inside_report = check_framing(
        &layout.words,
        &LetteringPlacement::upright([x_inside, 0.0, 0.0], 0.0, 0.0),
        &camera,
        frame,
        0.0,
        Tick(0),
    );
    assert_eq!(
        inside_report.severity,
        FramingSeverity::Ok,
        "word just inside edge must not be flagged: {:?}",
        inside_report.warnings
    );

    // 2. With 5% safe edge, that same word near the edge triggers OutsideSafeEdge (not OutsideFrame).
    let safe_report = check_framing(
        &layout.words,
        &LetteringPlacement::upright([x_inside, 0.0, 0.0], 0.0, 0.0),
        &camera,
        frame,
        0.05,
        Tick(0),
    );
    assert_eq!(safe_report.severity, FramingSeverity::OutsideSafeEdge);
    assert!(safe_report.warnings.iter().any(|w| w.word == "Castle"));

    // 3. Shift 0.08 m further right so "Castle" is cut off past the right frame edge.
    let x_cutoff = half_w - right_ink + 0.08;
    let cutoff_report = check_framing(
        &layout.words,
        &LetteringPlacement::upright([x_cutoff, 0.0, 0.0], 0.0, 0.0),
        &camera,
        frame,
        0.05,
        Tick(48_000),
    );
    assert!(cutoff_report.has_cutoff());
    assert!(
        cutoff_report
            .warnings
            .iter()
            .any(|w| w.word == "Castle" && w.severity == FramingSeverity::OutsideFrame && w.edges.contains(&FrameEdge::Right)),
        "expected cutoff warning on 'Castle' at right edge: {:?}",
        cutoff_report.warnings
    );
}

#[test]
fn contrast_warning_judges_eight_brightness_and_ground_mixes() {
    let font = LoadedFont::builtin(BuiltinFont::Written);
    let layout = set_text(&font, &TextSpec::new("It isn't there", 1.0)).unwrap();
    let layer = build_distance_layer(&layout).unwrap();
    let cfg = ContrastConfig::default();

    // 8 mixes: (label, letter_srgb, ground_left, ground_right, cloud_patch, expected_too_weak)
    let cases = [
        ("1. bright cream on dark night", [0.96, 0.91, 0.80], [0.06, 0.11, 0.22], [0.08, 0.14, 0.28], false, false),
        ("2. dark ink on bright snow", [0.08, 0.09, 0.13], [0.85, 0.89, 0.95], [0.80, 0.85, 0.92], false, false),
        ("3. warm cream on mid dusk", [0.95, 0.90, 0.78], [0.18, 0.28, 0.44], [0.22, 0.32, 0.48], false, false),
        ("4. crisp light blue on slate", [0.78, 0.84, 0.92], [0.24, 0.29, 0.37], [0.26, 0.31, 0.39], false, false),
        ("5. pale grey on mid sky (weak)", [0.68, 0.73, 0.80], [0.42, 0.48, 0.56], [0.45, 0.51, 0.59], false, true),
        ("6. dim slate on dark navy (weak)", [0.26, 0.31, 0.40], [0.10, 0.14, 0.22], [0.12, 0.16, 0.25], false, true),
        ("7. white on sunlit snow (weak)", [0.97, 0.96, 0.94], [0.84, 0.87, 0.91], [0.88, 0.90, 0.93], false, true),
        ("8. cream crossing bright cloud (weak)", [0.94, 0.90, 0.82], [0.08, 0.14, 0.26], [0.12, 0.19, 0.34], true, true),
    ];

    for (label, letter, gl, gr, cloud, expected_weak) in cases {
        let rendered = render_contrast_panel(&layer, letter, gl, gr, cloud, 360, 140).unwrap();
        let report = check_contrast(&rendered.color, &rendered.mask, cfg).unwrap();
        assert_eq!(
            report.too_weak, expected_weak,
            "panel '{label}' verdict mismatch: {}",
            report.message
        );
    }
}

#[test]
fn deterministic_bake_has_no_font_files_and_matches_byte_for_byte() {
    let dir_a = tempfile::tempdir().unwrap();
    let dir_b = tempfile::tempdir().unwrap();

    let spec = TextSpec::new("It isn't there\nat all.", 1.2);
    let baked_a = bake_all(&FontSource::Builtin(BuiltinFont::Written), &spec, dir_a.path(), "title").unwrap();
    let baked_b = bake_all(&FontSource::Builtin(BuiltinFont::Written), &spec, dir_b.path(), "title").unwrap();

    // Byte-for-byte identical files and identical digests.
    let pairs = [
        (&baked_a.distance_layer, &baked_b.distance_layer),
        (&baked_a.outline_paths, &baked_b.outline_paths),
        (&baked_a.centre_paths, &baked_b.centre_paths),
        (&baked_a.interior_points, &baked_b.interior_points),
        (&baked_a.outline_points, &baked_b.outline_points),
    ];
    for (fa, fb) in pairs {
        assert_eq!(fa.digest, fb.digest);
        assert_eq!(fa.path.file_name(), fb.path.file_name());
        let ba = std::fs::read(&fa.path).unwrap();
        let bb = std::fs::read(&fb.path).unwrap();
        assert_eq!(ba, bb, "files must match byte for byte: {:?}", fa.path);
    }

    // No font file may exist in the output film folder.
    for entry in std::fs::read_dir(dir_a.path()).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().to_lowercase();
        assert!(!name.ends_with(".ttf") && !name.ends_with(".otf"));
    }

    // External font path works and is never copied into the output folder.
    let ext_dir = tempfile::tempdir().unwrap();
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let ext_font = repo_root.join(PLAIN_FONT_PATH);
    let baked_ext = bake_all(&FontSource::Path(ext_font), &spec, ext_dir.path(), "ext").unwrap();
    assert_eq!(baked_ext.font.style, "external");
    for entry in std::fs::read_dir(ext_dir.path()).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().to_lowercase();
        assert!(!name.ends_with(".ttf") && !name.ends_with(".otf"));
    }

    // Everything reloads cleanly from baked files alone without any font.
    let layer = DistanceLayer::load(&baked_a.distance_layer.path, Some(baked_a.distance_layer.digest)).unwrap();
    let paths = PathSet::load(&baked_a.centre_paths.path, Some(baked_a.centre_paths.digest)).unwrap();
    let pts = PointTableFile::load(&baked_a.interior_points.path, Some(baked_a.interior_points.digest)).unwrap();
    let _ = render_glow_sign_scene(&layer, &spec.settings, 180, 320).unwrap();
    let _ = render_writing_frame(&paths, 0.5, 180, 120).unwrap();
    let _ = render_points_frame(&pts.columns, layer.ink_bounds, 0.5, 0.5, 180, 120).unwrap();
}

#[test]
fn knobs_keep_the_knob_rule_with_validation_presets_and_batch_undo() {
    assert!(PRIMARY_KNOBS.len() <= 7);
    assert_eq!(PRIMARY_KNOBS.len(), 7);
    for spec in PRIMARY_KNOBS {
        assert!(!spec.name.is_empty());
        assert!(!spec.unit.is_empty());
        assert!(spec.min < spec.default && spec.default < spec.max);
        assert!(spec.description.ends_with('.'));
        // Primary knob default is the exact midpoint so low -> default -> high are equal steps.
        let mid = 0.5 * (spec.min + spec.max);
        assert!(
            (spec.default - mid).abs() < 1e-4,
            "primary knob {} default {} != midpoint {}",
            spec.name,
            spec.default,
            mid
        );
    }

    let mut s = LetteringSettings::from_preset(Preset::GlowSign);
    assert!(s.check().is_ok());

    // Wrong knob name suggests nearest right one.
    let err_name = s.set("wieght", 0.2).unwrap_err();
    assert_eq!(err_name.code, "letters.invalid_knob");
    assert!(err_name.message.contains("weight"), "{}", err_name.message);

    // Out-of-range value suggests nearest valid bound.
    let err_val = s.set("thickness", 99.0).unwrap_err();
    assert_eq!(err_val.code, "letters.knob_out_of_range");
    assert!(err_val.message.contains("24"), "{}", err_val.message);

    // Batch edit is one revision with one undo; a failing batch changes nothing.
    let mut history = KnobHistory::new(LetteringSettings::default());
    assert_eq!(history.revision(), 0);
    assert!(history.apply_batch(&[("weight", 0.5), ("glow", 99.0)]).is_err());
    assert_eq!(history.revision(), 0);
    assert_eq!(history.current().weight, 0.0);

    history
        .apply_batch(&[("weight", 0.5), ("glow", 1.6), ("bevel", 1.5)])
        .unwrap();
    assert_eq!(history.revision(), 1);
    assert_eq!(history.current().weight, 0.5);
    assert_eq!(history.current().glow, 1.6);
    assert!(history.undo());
    assert_eq!(history.revision(), 0);
    assert_eq!(*history.current(), LetteringSettings::default());
}

#[test]
fn a_layer_holds_its_words_and_the_weight_of_its_strokes() {
    let font = LoadedFont::builtin(BuiltinFont::Plain);
    let mut settings = LetteringSettings::default();
    settings.fine.resolution = 80.0;
    let layer = |weight: f32| {
        let settings = LetteringSettings { weight, ..settings };
        let spec = TextSpec::new("Oak\nДуб", 1.0).with_settings(settings);
        build_distance_layer(&set_text(&font, &spec).unwrap()).unwrap()
    };
    let (thin, thick) = (layer(0.0), layer(1.0));
    let texts: Vec<&str> = thick.words.iter().map(|word| word.text.as_str()).collect();
    assert_eq!(texts, ["Oak", "Дуб"]);
    // a hundredth of the height on each side
    let near = |a: f32, b: f32| (a - b).abs() < 1e-5;
    assert!(near(thin.ink_bounds[2] + 0.01, thick.ink_bounds[2]));
    assert!(near(thin.words[0].bounds[0] - 0.01, thick.words[0].bounds[0]));
    assert!(near(thin.sample_true(0.1, 0.2) - 0.01, thick.sample_true(0.1, 0.2)));

    let bytes = thick.to_bytes();
    assert_eq!(DistanceLayer::from_bytes(&bytes).unwrap(), thick);
    assert_eq!(thick.maker.font, "plain");
    assert_eq!((thick.maker.spec.text.as_str(), thick.maker.spec.settings.weight), ("Oak\nДуб", 1.0));
    for cut in [90, 120, bytes.len() - 1] {
        let error = DistanceLayer::from_bytes(&bytes[..cut]).unwrap_err();
        assert_eq!(error.code, "letters.format");
    }

    let [left, low, right, top] = thick.ink_bounds;
    let (width, height) = (right - left, top - low);
    thick.check_size("title", [2.0 * width, 0.0, 2.0 * height]).unwrap();
    let error = thick.check_size("title", [1.2 * width, 0.0, height]).unwrap_err();
    assert_eq!(error.code, "letters.stretched");
}
