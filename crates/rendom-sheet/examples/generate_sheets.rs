//! Generates all example sheets for full-size visual inspection:
//! 1. Scale sheet for a 34 m stone tower (1:1)
//! 2. Scale sheet for a 7 m castle model tower at 1:24 (with both persons and stone inset)
//! 3. 24-frame contact sheet with time, frame and strike badges
//! 4. Strike sheet (before / at / after)
//! 5. Comparison sheet (A, B, amplified diff, changed square, object name from ID layer)
//! 6. Variant sheet (base + 2 variants with differences below)
//!
//! Run with:
//! `cargo run -p rendom-sheet --example generate_sheets -- [output_dir]`

use rendom_image::{ColorSpace, Extent2D, Image, PixelFormat};
use rendom_sheet::{
    CompareOptions, ContactFrame, ContactSheetOptions, IdLayerMap, ScaleSheetInput,
    ScaleSheetOptions, StoneSpec, StrikeMarker, VariantDiff, VariantEntry, VariantSheetOptions,
    build_contact_sheet, build_scale_sheet, build_strike_sheet, build_variant_sheet,
    compare_images, write_json_atomic, write_sheet_png,
};
use std::collections::BTreeMap;
use std::path::PathBuf;

fn render_synthetic_scene(
    w: u32,
    h: u32,
    frame_idx: u32,
    strike_flash: bool,
    shift_x: i32,
) -> Image {
    let mut buf = vec![0u8; (w as usize) * (h as usize) * 3];
    let horizon = (h as f32 * 0.62) as u32;
    let tower_x0 = ((w as i32) * 42 / 100 + shift_x).clamp(10, w as i32 - 30) as u32;
    let tower_x1 = (tower_x0 + w / 7).min(w - 4);
    let tower_y0 = h / 6;

    for y in 0..h {
        let t = y as f32 / h as f32;
        for x in 0..w {
            let mut rgb = if y < horizon {
                // Dark moody night sky gradient
                let glow = if strike_flash { 38.0 } else { 0.0 };
                [
                    (12.0 + 18.0 * t + glow).min(255.0) as u8,
                    (18.0 + 28.0 * t + glow * 0.7).min(255.0) as u8,
                    (32.0 + 46.0 * t + glow * 0.3).min(255.0) as u8,
                ]
            } else {
                // Dark water reflection
                let wt = (y - horizon) as f32 / (h - horizon).max(1) as f32;
                [
                    (10.0 + 12.0 * (1.0 - wt)) as u8,
                    (14.0 + 18.0 * (1.0 - wt)) as u8,
                    (22.0 + 28.0 * (1.0 - wt)) as u8,
                ]
            };

            // Tower silhouette
            if x >= tower_x0 && x < tower_x1 && y >= tower_y0 && y < horizon {
                rgb = [44, 52, 66];
                // Warm lit windows on strike or later frames
                let wx = x - tower_x0;
                let wy = y - tower_y0;
                if frame_idx >= 12
                    && (wx % 12 >= 4 && wx % 12 <= 7)
                    && (wy % 18 >= 5 && wy % 18 <= 11)
                {
                    rgb = [245, 194, 92];
                }
            }

            // Moving stone pulse / beam across frames
            let pulse_x = ((frame_idx * 11) % w.max(1)) as i32;
            if (x as i32 - pulse_x).abs() <= 2 && y < horizon && y > tower_y0 {
                rgb = [
                    rgb[0].saturating_add(70),
                    rgb[1].saturating_add(90),
                    rgb[2].saturating_add(120),
                ];
            }

            let idx = ((y as usize) * (w as usize) + (x as usize)) * 3;
            buf[idx..idx + 3].copy_from_slice(&rgb);
        }
    }

    Image::from_u8(
        Extent2D::new(w, h).unwrap(),
        PixelFormat::Rgb8,
        ColorSpace::Srgb,
        buf,
    )
    .unwrap()
}

fn main() {
    let out_dir = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("target/sheet-examples"));
    std::fs::create_dir_all(&out_dir).expect("create output dir");

    // 1. Scale sheet: 34 m tower (1:1) with stone detail
    let tower_in = ScaleSheetInput::single_box("north_tower", "tower", [8.0, 8.0, 34.0])
        .with_stone(StoneSpec::new(0.8, 0.4, 0.4));
    let tower = build_scale_sheet(&tower_in, &ScaleSheetOptions::default()).unwrap();
    write_sheet_png(&tower.image, &out_dir.join("scale_tower_34m.png")).unwrap();
    write_json_atomic(&tower.data, &out_dir.join("scale_tower_34m.json")).unwrap();

    // 2. Scale sheet: 7 m model tower at 1:24 (real 168 m, both persons + stone detail)
    let model_in =
        ScaleSheetInput::single_box("west_tower_model", "fantasy_tower", [1.2, 1.2, 7.0])
            .with_scale(24.0)
            .with_stone(StoneSpec::new(0.8 / 24.0, 0.4 / 24.0, 0.4 / 24.0));
    let model = build_scale_sheet(&model_in, &ScaleSheetOptions::default()).unwrap();
    write_sheet_png(&model.image, &out_dir.join("scale_model_7m_1_24.png")).unwrap();
    write_json_atomic(&model.data, &out_dir.join("scale_model_7m_1_24.json")).unwrap();

    // 3. Contact sheet of 24 frames (24 fps)
    let mut frames = Vec::new();
    for i in 0..24u32 {
        let strike = match i {
            4 => Some("light.on".to_string()),
            12 => Some("tower.hit".to_string()),
            20 => Some("towers.fall".to_string()),
            _ => None,
        };
        let img = render_synthetic_scene(320, 180, i, strike.is_some(), 0);
        frames.push(ContactFrame::new(img, i, i as f64 / 24.0, strike));
    }
    let contact_opts = ContactSheetOptions {
        title: "CASTLE PROOF — 24 FRAMES (24 fps)".to_string(),
        columns: 6,
        max_images: 48,
        thumb_width: 260,
        padding: 12,
    };
    let contact = build_contact_sheet(&frames, &contact_opts).unwrap();
    write_sheet_png(&contact.image, &out_dir.join("contact_24frames.png")).unwrap();
    write_json_atomic(&contact.data, &out_dir.join("contact_24frames.json")).unwrap();

    // 4. Strike sheet (before / at / after)
    let strikes = vec![
        StrikeMarker::new("light.on", 4),
        StrikeMarker::new("tower.hit", 12),
        StrikeMarker::new("towers.fall", 20),
    ];
    let strike_opts = ContactSheetOptions {
        title: "CASTLE PROOF — STRIKES (BEFORE / AT / AFTER)".to_string(),
        thumb_width: 340,
        ..contact_opts
    };
    let strike_sheet = build_strike_sheet(&frames, &strikes, &strike_opts).unwrap();
    write_sheet_png(&strike_sheet.image, &out_dir.join("strike_sheet.png")).unwrap();
    write_json_atomic(&strike_sheet.data, &out_dir.join("strike_sheet.json")).unwrap();

    // 5. Comparison sheet with a changed square and object ID layer ("person")
    let cmp_a = render_synthetic_scene(320, 180, 12, false, 0);
    let mut cmp_b = cmp_a.clone();
    {
        let buf = cmp_b.pixels_mut().as_u8_mut().unwrap();
        for y in 110..150 {
            for x in 248..276 {
                let idx = (y * 320 + x) * 3;
                buf[idx] = 225;
                buf[idx + 1] = 165;
                buf[idx + 2] = 90;
            }
        }
    }
    let mut ids = vec![1u32; 320 * 180];
    for y in 110..150 {
        for x in 248..276 {
            ids[y * 320 + x] = 7;
        }
    }
    let id_img = Image::from_u32(
        Extent2D::new(320, 180).unwrap(),
        PixelFormat::R32U,
        ColorSpace::Data,
        ids,
    )
    .unwrap();
    let mut names = BTreeMap::new();
    names.insert(1, "water_and_sky".to_string());
    names.insert(7, "person".to_string());
    let cmp_opts = CompareOptions {
        label_a: "rev 11".to_string(),
        label_b: "rev 12".to_string(),
        at: Some("tower.hit".to_string()),
        amplification: 4.0,
        ..CompareOptions::default()
    };
    let cmp = compare_images(
        &cmp_a,
        &cmp_b,
        Some(&IdLayerMap::new(id_img, names)),
        &cmp_opts,
    )
    .unwrap();
    write_sheet_png(&cmp.image, &out_dir.join("compare_changed_square.png")).unwrap();
    write_json_atomic(&cmp.data, &out_dir.join("compare_changed_square.json")).unwrap();

    // 6. Variant sheet side by side with differences below
    let variants = vec![
        VariantEntry::new(
            "scene",
            render_synthetic_scene(320, 180, 12, false, 0),
            vec![],
        ),
        VariantEntry::new(
            "tower_left",
            render_synthetic_scene(320, 180, 12, false, -32),
            vec![VariantDiff::new("castle.x", "42", "32")],
        ),
        VariantEntry::new(
            "bright_strike",
            render_synthetic_scene(320, 180, 12, true, 0),
            vec![
                VariantDiff::new("sky.flash", "0.0", "0.35"),
                VariantDiff::new("windows.emit", "1.0", "2.4"),
            ],
        ),
    ];
    let var_opts = VariantSheetOptions {
        title: "CASTLE VARIANTS".to_string(),
        at: Some("tower.hit".to_string()),
        ..VariantSheetOptions::default()
    };
    let var_sheet = build_variant_sheet(&variants, &var_opts).unwrap();
    write_sheet_png(&var_sheet.image, &out_dir.join("variant_sheet.png")).unwrap();
    write_json_atomic(&var_sheet.data, &out_dir.join("variant_sheet.json")).unwrap();

    println!("Wrote example sheets to {}", out_dir.display());
}
