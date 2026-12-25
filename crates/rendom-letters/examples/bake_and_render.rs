//! Bakes `out/letters/baked/` (with ZERO font files in `out/letters/`) and renders all
//! visual proof deliverables into `out/letters/out/` purely from the baked files:
//!
//! - `still_glow_1080x1920.png`         — target two lines standing as a glowing sign in a scene
//! - `still_solid_shadow_1080x1920.png` — target two lines as solid 3D bevelled letters with shadow
//! - `writing_clip.mp4` + `writing_sheet.png` — 48-frame stroke-by-stroke hand-writing clip
//! - `points_return_sheet.png`          — points falling apart and returning bit-for-bit to rest
//! - `knob_sheet.png`                   — all 7 primary knobs at LOW / DEFAULT / HIGH
//! - `contrast_sheet.png`               — 8 brightness & ground mixes judged by `check_contrast`

use rendom_core::Digest;
use rendom_image::{ColorSpace, Image, PixelBuffer, PixelFormat};
use rendom_letters::*;
use rendom_output::{
    PngCompression, PngWriteOptions, VideoConfig, encode_png_sequence_to_video, write_png,
};
use rendom_sheet::{Canvas, font as sheet_font};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FilmManifest {
    schema: String,
    text: String,
    height_m: f32,
    font: FontInfo,
    shaping: ShapingStats,
    centre_quality: PathQuality,
    distance_layer: ManifestFile,
    outline_paths: ManifestFile,
    centre_paths: ManifestFile,
    interior_points: ManifestFile,
    outline_points: ManifestFile,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ManifestFile {
    file: String,
    digest: Digest,
}

fn main() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let film_dir = repo_root.join("out/letters");
    let baked_dir = film_dir.join("baked");
    let out_dir = film_dir.join("out");
    std::fs::create_dir_all(&baked_dir).unwrap();
    std::fs::create_dir_all(&out_dir).unwrap();

    // Remove any stale baked files from prior runs so out/letters/baked/ stays clean.
    for entry in std::fs::read_dir(&baked_dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_file() {
            let _ = std::fs::remove_file(&path);
        }
    }

    // -------------------------------------------------------------------------
    // Phase 1: Bake target two lines ("It isn't there\nat all.") into out/letters/baked/
    // -------------------------------------------------------------------------
    let text = "It isn't there\nat all.";
    let mut bake_settings = LetteringSettings::from_preset(Preset::GlowSign);
    bake_settings.fine.resolution = 100.0;
    bake_settings.fine.padding = 0.28;
    bake_settings.fine.point_spacing = 3.8;
    let spec = TextSpec::new(text, 1.0)
        .with_align(Align::Middle)
        .with_settings(bake_settings);

    let baked = bake_all(
        &FontSource::Builtin(BuiltinFont::Written),
        &spec,
        &baked_dir,
        "title",
    )
    .expect("bake target title");

    // Verify ZERO font files exist anywhere inside out/letters/.
    verify_no_font_files(&film_dir);

    let rel = |p: &Path| -> String {
        p.strip_prefix(&film_dir)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/")
    };

    let manifest = FilmManifest {
        schema: "rendom.letters_manifest/1".to_owned(),
        text: text.to_owned(),
        height_m: spec.height,
        font: baked.font.clone(),
        shaping: baked.shaping,
        centre_quality: baked.centre_quality.clone(),
        distance_layer: ManifestFile {
            file: rel(&baked.distance_layer.path),
            digest: baked.distance_layer.digest,
        },
        outline_paths: ManifestFile {
            file: rel(&baked.outline_paths.path),
            digest: baked.outline_paths.digest,
        },
        centre_paths: ManifestFile {
            file: rel(&baked.centre_paths.path),
            digest: baked.centre_paths.digest,
        },
        interior_points: ManifestFile {
            file: rel(&baked.interior_points.path),
            digest: baked.interior_points.digest,
        },
        outline_points: ManifestFile {
            file: rel(&baked.outline_points.path),
            digest: baked.outline_points.digest,
        },
    };
    let manifest_bytes = serde_json::to_vec_pretty(&manifest).unwrap();
    let manifest_path = baked_dir.join("manifest.json");
    std::fs::write(&manifest_path, &manifest_bytes).unwrap();

    println!(
        "Baked \"{}\" with {} ({}, sha256:{})",
        text.replace('\n', " / "),
        manifest.font.name,
        manifest.font.licence,
        manifest.font.digest
    );
    println!(
        "  shaping: {} glyphs, {} kerning adjustments, {} joined substitutions",
        manifest.shaping.glyph_count,
        manifest.shaping.kerning_adjustments,
        manifest.shaping.joined_substitutions
    );
    println!(
        "  centre lines: IoU={:.1}%, junctions={}, spurs_pruned={}",
        manifest.centre_quality.coverage_iou * 100.0,
        manifest.centre_quality.junctions_resolved,
        manifest.centre_quality.spurs_pruned
    );

    // -------------------------------------------------------------------------
    // Phase 2: Draw stills, 48-frame clip, and points ONLY from baked files (NO FONT!)
    // -------------------------------------------------------------------------
    let loaded_manifest: FilmManifest =
        serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
    let layer = DistanceLayer::load(
        &film_dir.join(&loaded_manifest.distance_layer.file),
        Some(loaded_manifest.distance_layer.digest),
    )
    .expect("load baked distance layer");
    let centres = PathSet::load(
        &film_dir.join(&loaded_manifest.centre_paths.file),
        Some(loaded_manifest.centre_paths.digest),
    )
    .expect("load baked centre paths");
    let interior_pts = PointTableFile::load(
        &film_dir.join(&loaded_manifest.interior_points.file),
        Some(loaded_manifest.interior_points.digest),
    )
    .expect("load baked interior points");

    let png_opts = PngWriteOptions {
        compression: PngCompression::Fast,
        ..Default::default()
    };

    // 1. Glowing sign still (1080x1920)
    let glow_settings = LetteringSettings::from_preset(Preset::GlowSign);
    let glow_still = render_glow_sign_scene(&layer, &glow_settings, 1080, 1920).unwrap();
    let glow_contrast = check_contrast(
        &glow_still.color,
        &glow_still.mask,
        ContrastConfig::default(),
    )
    .unwrap();
    write_png(
        &out_dir.join("still_glow_1080x1920.png"),
        &glow_still.color,
        png_opts,
    )
    .unwrap();
    println!("Wrote still_glow_1080x1920.png ({})", glow_contrast.message);

    // 2. Solid 3D bevelled letters with real raymarched shadow (1080x1920)
    let solid_settings = LetteringSettings::from_preset(Preset::SolidCarved);
    let solid_still = render_solid_shadow_scene(&layer, &solid_settings, 1080, 1920).unwrap();
    let solid_contrast = check_contrast(
        &solid_still.color,
        &solid_still.mask,
        ContrastConfig::default(),
    )
    .unwrap();
    write_png(
        &out_dir.join("still_solid_shadow_1080x1920.png"),
        &solid_still.color,
        png_opts,
    )
    .unwrap();
    println!(
        "Wrote still_solid_shadow_1080x1920.png ({})",
        solid_contrast.message
    );

    // 3. 48-frame stroke-by-stroke writing clip (from baked centre_paths alone!)
    let frames_dir = out_dir.join("writing_frames");
    std::fs::create_dir_all(&frames_dir).unwrap();
    let clip_w = 960u32;
    let clip_h = 540u32;
    let mut sheet_tiles: Vec<(String, Image)> = Vec::new();
    let mut frame24_seq_bytes = Vec::new();

    for f in 0..48u32 {
        let t = f as f32 / 47.0;
        let img = render_writing_frame(&centres, t, clip_w, clip_h).unwrap();
        if f == 24 {
            frame24_seq_bytes = img.pixels().to_le_bytes();
        }
        let path = frames_dir.join(format!("f_{f:05}.png"));
        write_png(&path, &img, png_opts).unwrap();
        if matches!(f, 0 | 6 | 12 | 18 | 24 | 30 | 36 | 42 | 47) {
            sheet_tiles.push((format!("frame {:02} ({:.0}%)", f, t * 100.0), img));
        }
    }

    // Prove standalone frame 24 matches sequence frame 24 bit for bit.
    let frame24_alone = render_writing_frame(&centres, 24.0 / 47.0, clip_w, clip_h).unwrap();
    assert_eq!(
        frame24_alone.pixels().to_le_bytes(),
        frame24_seq_bytes,
        "standalone frame 24 must match sequence frame 24 bit for bit"
    );

    let video_path = out_dir.join("writing_clip.mp4");
    let vcfg = VideoConfig::h264_bt709(clip_w, clip_h, (24, 1)).with_expected_frames(48);
    let seq_pattern = frames_dir.join("f_%05d.png");
    match encode_png_sequence_to_video(&seq_pattern, 0, &video_path, vcfg) {
        Ok(summary) => println!(
            "Wrote writing_clip.mp4 ({} frames -> {})",
            summary.frames_written,
            summary.output_path.display()
        ),
        Err(err) => println!("Note: ffmpeg video encode skipped/failed: {err}"),
    }

    let writing_sheet = compose_grid_sheet(
        "STROKE-BY-STROKE WRITING (48 FRAMES, HAND ORDER, STANDALONE-DETERMINISTIC)",
        &sheet_tiles,
        3,
        380,
        214,
    );
    write_png(&out_dir.join("writing_sheet.png"), &writing_sheet, png_opts).unwrap();
    println!("Wrote writing_sheet.png");

    // 4. Points fall-apart and return sheet (from baked interior_points alone!)
    let mut pt_tiles = Vec::new();
    let rest_places = interior_pts.columns.vec3s("rest_place").unwrap();
    let end_places = scatter_and_return(&interior_pts.columns, 1.0, 2.2).unwrap();
    assert_eq!(
        rest_places,
        end_places.as_slice(),
        "points must return bit-for-bit"
    );
    for (idx, t) in [0.0f32, 0.25, 0.50, 0.75, 1.00].into_iter().enumerate() {
        let img =
            render_points_frame(&interior_pts.columns, layer.ink_bounds, t, 2.2, 480, 270).unwrap();
        let tag = match idx {
            0 => "t=0.00 (rest)",
            2 => "t=0.50 (fallen apart)",
            4 => "t=1.00 (exact return)",
            _ => "",
        };
        let label = if tag.is_empty() {
            format!("t={t:.2}")
        } else {
            tag.to_owned()
        };
        pt_tiles.push((label, img));
    }
    let points_sheet = compose_grid_sheet(
        "POINTS FALL APART AND RETURN TO EXACT REST PLACES (RENDOM.TABLE/1)",
        &pt_tiles,
        5,
        360,
        202,
    );
    write_png(
        &out_dir.join("points_return_sheet.png"),
        &points_sheet,
        png_opts,
    )
    .unwrap();
    println!("Wrote points_return_sheet.png");

    // 5. 7-Knob LOW / DEFAULT / HIGH calibration sheet for Lovelace
    let knob_sheet = build_knob_sheet();
    write_png(&out_dir.join("knob_sheet.png"), &knob_sheet, png_opts).unwrap();
    println!("Wrote knob_sheet.png");

    // 6. 8-Mix Brightness & Ground Contrast calibration sheet for Lovelace
    let contrast_sheet = build_contrast_sheet(&layer);
    write_png(
        &out_dir.join("contrast_sheet.png"),
        &contrast_sheet,
        png_opts,
    )
    .unwrap();
    println!("Wrote contrast_sheet.png");
}

fn verify_no_font_files(dir: &Path) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            verify_no_font_files(&path);
        } else if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            let low = ext.to_ascii_lowercase();
            assert!(
                !matches!(low.as_str(), "ttf" | "otf" | "woff" | "woff2"),
                "font file found inside out/letters/: {}",
                path.display()
            );
        }
    }
}

fn build_knob_sheet() -> Image {
    let written = LoadedFont::builtin(BuiltinFont::Written);
    let plain = LoadedFont::builtin(BuiltinFont::Plain);

    let tile_w = 420u32;
    let tile_h = 190u32;
    let cols = 3u32;
    let rows = PRIMARY_KNOBS.len() as u32;
    let pad = 14u32;
    let header_h = 46u32;
    let label_h = 26u32;
    let left_col_w = 195u32;

    let canvas_w = left_col_w + cols * (tile_w + pad) + pad;
    let canvas_h = header_h + rows * (tile_h + label_h + pad) + pad;
    let mut canvas = Canvas::new(canvas_w, canvas_h, [18, 22, 30]).unwrap();

    sheet_font::draw_text(
        &mut canvas,
        16,
        14,
        "RENDOM-LETTERS: ALL 7 PRIMARY KNOBS AT LOW / DEFAULT / HIGH",
        20.0,
        [235, 232, 222],
        true,
    );

    // Pre-bake base distance layers for knobs that do not change layout (weight, thickness, bevel, glow, halo).
    let mut base_set = LetteringSettings::default();
    base_set.fine.resolution = 150.0;
    let base_written_layout = set_text(
        &written,
        &TextSpec::new("It isn't there\nat all.", 1.0).with_settings(base_set),
    )
    .unwrap();
    let base_written_layer = build_distance_layer(&base_written_layout).unwrap();

    let base_plain_layout = set_text(
        &plain,
        &TextSpec::new("WINTER\nCASTLE", 1.0).with_settings(base_set),
    )
    .unwrap();
    let base_plain_layer = build_distance_layer(&base_plain_layout).unwrap();

    let solid_knob_layout = set_text(
        &plain,
        &TextSpec::new("CASTLE", 1.0).with_settings(base_set),
    )
    .unwrap();
    let solid_knob_layer = build_distance_layer(&solid_knob_layout).unwrap();

    let col_names = ["LOW", "DEFAULT", "HIGH"];

    for (r, spec) in PRIMARY_KNOBS.iter().enumerate() {
        let y0 = header_h + r as u32 * (tile_h + label_h + pad) + pad;

        // Left knob description column.
        sheet_font::draw_text(
            &mut canvas,
            16,
            (y0 + 36) as i32,
            spec.name,
            20.0,
            [248, 226, 178],
            true,
        );
        sheet_font::draw_text(
            &mut canvas,
            16,
            (y0 + 64) as i32,
            &format!("{}..{} {}", spec.min, spec.max, spec.unit),
            14.0,
            [170, 185, 205],
            false,
        );
        sheet_font::draw_text(
            &mut canvas,
            16,
            (y0 + 86) as i32,
            &format!("default: {} {}", spec.default, spec.unit),
            14.0,
            [140, 160, 185],
            false,
        );

        let vals = [spec.min, spec.default, spec.max];
        for (c, &val) in vals.iter().enumerate() {
            let x0 = left_col_w + c as u32 * (tile_w + pad);
            let mut s = base_set;
            s.set(spec.name, val).unwrap();

            let tile_img = match spec.name {
                "weight" => render_flat_sign_tile(&base_plain_layer, &s, tile_w, tile_h),
                "spacing" => {
                    let lay = set_text(&plain, &TextSpec::new("WINTER SKY", 1.0).with_settings(s))
                        .unwrap();
                    let lyr = build_distance_layer(&lay).unwrap();
                    render_flat_sign_tile_fixed_scale(&lyr, &s, 8.6, tile_w, tile_h)
                }
                "line_gap" => {
                    let lay = set_text(
                        &written,
                        &TextSpec::new("It isn't there\nat all.", 1.0).with_settings(s),
                    )
                    .unwrap();
                    let lyr = build_distance_layer(&lay).unwrap();
                    render_flat_sign_tile_fixed_scale(&lyr, &s, 7.6, tile_w, tile_h)
                }
                "thickness" | "bevel" => {
                    let mut s3 = s;
                    if spec.name == "bevel" {
                        s3.thickness = 18.0;
                    }
                    render_solid_shadow_scene(&solid_knob_layer, &s3, tile_w, tile_h)
                        .unwrap()
                        .color
                }
                "glow" | "halo" => {
                    let mut sg = s;
                    if spec.name == "halo" {
                        sg.glow = 1.6;
                    }
                    render_glow_sign_scene(&base_written_layer, &sg, tile_w, tile_h)
                        .unwrap()
                        .color
                }
                _ => unreachable!(),
            };

            blit_rgb8(&mut canvas, &tile_img, x0, y0);
            canvas.stroke_rect_inside(
                x0 as i32,
                y0 as i32,
                tile_w as i32,
                tile_h as i32,
                1,
                [58, 68, 86],
            );

            let lbl = format!(
                "{} = {:.2} {} [{}]",
                spec.name, val, spec.unit, col_names[c]
            );
            sheet_font::draw_text(
                &mut canvas,
                (x0 + 6) as i32,
                (y0 + tile_h + 5) as i32,
                &lbl,
                14.0,
                if c == 1 {
                    [248, 226, 178]
                } else {
                    [200, 210, 224]
                },
                c == 1,
            );
        }
    }

    canvas.into_image().unwrap()
}

fn render_flat_sign_tile(
    layer: &DistanceLayer,
    settings: &LetteringSettings,
    width: u32,
    height: u32,
) -> Image {
    let span_x = (layer.ink_bounds[2] - layer.ink_bounds[0]).max(0.1);
    render_flat_sign_tile_fixed_scale(layer, settings, span_x * 1.25, width, height)
}

fn render_flat_sign_tile_fixed_scale(
    layer: &DistanceLayer,
    settings: &LetteringSettings,
    view_width_m: f32,
    width: u32,
    height: u32,
) -> Image {
    let w = width as usize;
    let h = height as usize;
    let px_per_m = (width as f32 / view_width_m).min(height as f32 / 3.4);
    let weight_off = settings.weight_offset_m(layer.cap_height);
    let aa = 0.7 / px_per_m;
    let mut rgb = vec![0u8; w * h * 3];
    for py in 0..h {
        let wz = (height as f32 * 0.5 - (py as f32 + 0.5)) / px_per_m;
        for px in 0..w {
            let wx = ((px as f32 + 0.5) - width as f32 * 0.5) / px_per_m;
            let d = layer.sample_sharp(wx, wz) - weight_off;
            let t = ((aa - d) / (2.0 * aa)).clamp(0.0, 1.0);
            let cov = t * t * (3.0 - 2.0 * t);
            let bg = [20.0f32, 32.0, 56.0];
            let fg = [244.0f32, 232.0, 206.0];
            let o = (py * w + px) * 3;
            for c in 0..3 {
                rgb[o + c] = (bg[c] * (1.0 - cov) + fg[c] * cov).round() as u8;
            }
        }
    }
    Image::from_u8(
        rendom_image::Extent2D::new(width, height).unwrap(),
        PixelFormat::Rgb8,
        ColorSpace::Srgb,
        rgb,
    )
    .unwrap()
}

fn build_contrast_sheet(layer: &DistanceLayer) -> Image {
    let cfg = ContrastConfig::default();
    let cases = [
        (
            "1. Bright cream / dark night",
            [0.96, 0.91, 0.80],
            [0.06, 0.11, 0.22],
            [0.08, 0.14, 0.28],
            false,
        ),
        (
            "2. Dark ink / bright snow",
            [0.08, 0.09, 0.13],
            [0.85, 0.89, 0.95],
            [0.80, 0.85, 0.92],
            false,
        ),
        (
            "3. Warm cream / mid dusk",
            [0.95, 0.90, 0.78],
            [0.18, 0.28, 0.44],
            [0.22, 0.32, 0.48],
            false,
        ),
        (
            "4. Light silver / slate",
            [0.78, 0.84, 0.92],
            [0.24, 0.29, 0.37],
            [0.26, 0.31, 0.39],
            false,
        ),
        (
            "5. Pale grey / mid sky",
            [0.68, 0.73, 0.80],
            [0.42, 0.48, 0.56],
            [0.45, 0.51, 0.59],
            false,
        ),
        (
            "6. Dim slate / dark navy",
            [0.26, 0.31, 0.40],
            [0.10, 0.14, 0.22],
            [0.12, 0.16, 0.25],
            false,
        ),
        (
            "7. White / sunlit snow",
            [0.97, 0.96, 0.94],
            [0.84, 0.87, 0.91],
            [0.88, 0.90, 0.93],
            false,
        ),
        (
            "8. Cream crossing cloud",
            [0.94, 0.90, 0.82],
            [0.08, 0.14, 0.26],
            [0.12, 0.19, 0.34],
            true,
        ),
    ];

    let tile_w = 420u32;
    let tile_h = 200u32;
    let cols = 4u32;
    let rows = 2u32;
    let pad = 16u32;
    let header_h = 46u32;
    let caption_h = 46u32;

    let cw = cols * tile_w + (cols + 1) * pad;
    let ch = header_h + rows * (tile_h + caption_h) + (rows + 1) * pad;
    let mut canvas = Canvas::new(cw, ch, [18, 22, 30]).unwrap();

    sheet_font::draw_text(
        &mut canvas,
        16,
        14,
        "CONTRAST WARNING CALIBRATION: 8 MIXES OF BRIGHTNESS & GROUND (MIN CR 3.0:1, |dL*| 24, p20 2.2:1)",
        18.0,
        [235, 232, 222],
        true,
    );

    for (i, (title, letter, gl, gr, cloud)) in cases.iter().enumerate() {
        let col = i as u32 % cols;
        let row = i as u32 / cols;
        let x0 = pad + col * (tile_w + pad);
        let y0 = header_h + pad + row * (tile_h + caption_h + pad);

        let panel =
            render_contrast_panel(layer, *letter, *gl, *gr, *cloud, tile_w, tile_h).unwrap();
        let rep = check_contrast(&panel.color, &panel.mask, cfg).unwrap();

        blit_rgb8(&mut canvas, &panel.color, x0, y0);
        let border = if rep.too_weak {
            [220, 72, 64]
        } else {
            [76, 196, 118]
        };
        canvas.stroke_rect_inside(
            x0 as i32,
            y0 as i32,
            tile_w as i32,
            tile_h as i32,
            3,
            border,
        );

        let verdict = if rep.too_weak { "WEAK" } else { "PASS" };
        sheet_font::draw_text(
            &mut canvas,
            (x0 + 4) as i32,
            (y0 + tile_h + 6) as i32,
            &format!("{title}  ->  {verdict}"),
            14.0,
            border,
            true,
        );
        sheet_font::draw_text(
            &mut canvas,
            (x0 + 4) as i32,
            (y0 + tile_h + 25) as i32,
            &format!(
                "CR {:.2}:1  |dL*| {:.1}  local p20 {:.2}:1",
                rep.contrast_ratio, rep.lightness_delta, rep.local_p20_contrast_ratio
            ),
            13.0,
            [190, 200, 214],
            false,
        );
        println!(
            "  Contrast panel {}: {} (CR={:.2}, |dL*|={:.1}, p20={:.2})",
            title, verdict, rep.contrast_ratio, rep.lightness_delta, rep.local_p20_contrast_ratio
        );
    }

    canvas.into_image().unwrap()
}

fn compose_grid_sheet(
    title: &str,
    tiles: &[(String, Image)],
    cols: u32,
    tile_w: u32,
    tile_h: u32,
) -> Image {
    let rows = (tiles.len() as u32).div_ceil(cols);
    let pad = 14u32;
    let header_h = 44u32;
    let label_h = 24u32;
    let cw = cols * tile_w + (cols + 1) * pad;
    let ch = header_h + rows * (tile_h + label_h) + (rows + 1) * pad;
    let mut canvas = Canvas::new(cw, ch, [18, 22, 30]).unwrap();

    sheet_font::draw_text(&mut canvas, 16, 13, title, 18.0, [235, 232, 222], true);

    for (i, (label, img)) in tiles.iter().enumerate() {
        let col = i as u32 % cols;
        let row = i as u32 / cols;
        let x0 = pad + col * (tile_w + pad);
        let y0 = header_h + pad + row * (tile_h + label_h + pad);
        let resized = resize_nearest_bilinear(img, tile_w, tile_h);
        blit_rgb8(&mut canvas, &resized, x0, y0);
        canvas.stroke_rect_inside(
            x0 as i32,
            y0 as i32,
            tile_w as i32,
            tile_h as i32,
            1,
            [60, 72, 90],
        );
        sheet_font::draw_text(
            &mut canvas,
            (x0 + 4) as i32,
            (y0 + tile_h + 4) as i32,
            label,
            14.0,
            [215, 220, 228],
            false,
        );
    }

    canvas.into_image().unwrap()
}

fn blit_rgb8(canvas: &mut Canvas, img: &Image, x0: u32, y0: u32) {
    let PixelBuffer::U8(data) = img.pixels() else {
        panic!("expected Rgb8 image");
    };
    let w = img.width() as usize;
    let h = img.height() as usize;
    for y in 0..h {
        for x in 0..w {
            let o = (y * w + x) * 3;
            canvas.set_pixel(
                (x0 + x as u32) as i32,
                (y0 + y as u32) as i32,
                [data[o], data[o + 1], data[o + 2]],
            );
        }
    }
}

fn resize_nearest_bilinear(img: &Image, dst_w: u32, dst_h: u32) -> Image {
    if img.width() == dst_w && img.height() == dst_h {
        return img.clone();
    }
    let PixelBuffer::U8(src) = img.pixels() else {
        panic!("expected Rgb8 image");
    };
    let sw = img.width() as usize;
    let sh = img.height() as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let mut out = vec![0u8; dw * dh * 3];
    for y in 0..dh {
        let sy = ((y as f32 + 0.5) * sh as f32 / dh as f32 - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = sy - y0 as f32;
        for x in 0..dw {
            let sx = ((x as f32 + 0.5) * sw as f32 / dw as f32 - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let fx = sx - x0 as f32;
            for c in 0..3 {
                let p00 = src[(y0 * sw + x0) * 3 + c] as f32;
                let p10 = src[(y0 * sw + x1) * 3 + c] as f32;
                let p01 = src[(y1 * sw + x0) * 3 + c] as f32;
                let p11 = src[(y1 * sw + x1) * 3 + c] as f32;
                let top = p00 + (p10 - p00) * fx;
                let bot = p01 + (p11 - p01) * fx;
                out[(y * dw + x) * 3 + c] = (top + (bot - top) * fy).round() as u8;
            }
        }
    }
    Image::from_u8(
        rendom_image::Extent2D::new(dst_w, dst_h).unwrap(),
        PixelFormat::Rgb8,
        ColorSpace::Srgb,
        out,
    )
    .unwrap()
}
