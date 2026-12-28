//! 4K Brush, Stamp & Wash specimen sheet generator (white cold-press paper and dark ground).
//!
//! Every row demonstrates one medium across four columns:
//! 1. Single expressive stroke (entry, pressure swell, bristle taper tail)
//! 2. Crossed strokes (overlap, glaze transparency, or wet colour pickup)
//! 3. Filled patch (grain breakup, impasto raking relief, or glaze layering)
//! 4. Wet-in-wet / blooms + lifting / stamp scatter

use crate::brush::{BrushKind, BrushStroke, build_natural_path, paint_stroke};
use crate::canvas::{BlendMode, PaintCanvas};
use crate::colour::parse_colour;
use crate::paper::PaperKind;
use crate::stamp::{StampPlacement, generate_builtin_pack, stamp_along_path, stamp_once, stamp_scatter};
use crate::watercolour::{WashCharge, lift_wash, simulate_wash};
use rendom_core::{Error, Failure};
use serde::Serialize;
use std::path::Path;

/// Report written by [`generate_specimen_sheets`].
#[derive(Debug, Clone, Serialize)]
pub struct SheetReport {
    pub width: u32,
    pub height: u32,
    pub white_sheet: String,
    pub dark_sheet: String,
    pub relief_normal: String,
    pub elapsed_ms: u64,
}

/// Generates both 4K specimen sheets (`sheet_white.png`, `sheet_dark.png`) and a relief normal map
/// (`sheet_relief_normal.png`) into `out_dir`.
pub fn generate_specimen_sheets(out_dir: &Path, width: u32, seed: u64) -> Result<SheetReport, Error> {
    let t0 = std::time::Instant::now();
    std::fs::create_dir_all(out_dir).map_err(|e| {
        Error::new(
            Failure::Engine,
            "brush.sheet_dir",
            format!("could not create {}: {e}", out_dir.display()),
            "check output directory permissions",
        )
    })?;

    let w = width.clamp(1024, 4096);
    // 10 rows x 4 columns with generous margins -> ~3:4 or 4:3 portrait-ish gallery sheet.
    let h = ((w as f32 * 0.92).round() as u32).max(960);

    let white_canvas = build_sheet_canvas(w, h, false, seed)?;
    let dark_canvas = build_sheet_canvas(w, h, true, seed ^ 0x55AA_55AA)?;

    let white_path = out_dir.join("sheet_white.png");
    let dark_path = out_dir.join("sheet_dark.png");
    let normal_path = out_dir.join("sheet_relief_normal.png");

    // Raking light 0.85 shows real physical oil impasto & gouache bristle ridges catching light!
    white_canvas.save_png(&white_path, 0.85)?;
    dark_canvas.save_png(&dark_path, 0.85)?;

    let comp = white_canvas.composite();
    let normal_rgba = comp.relief_normal_map_rgba(0.32);
    crate::tile::write_rgba_png(&normal_path, w, h, &normal_rgba)?;

    Ok(SheetReport {
        width: w,
        height: h,
        white_sheet: white_path.display().to_string(),
        dark_sheet: dark_path.display().to_string(),
        relief_normal: normal_path.display().to_string(),
        elapsed_ms: t0.elapsed().as_millis() as u64,
    })
}

fn build_sheet_canvas(width: u32, height: u32, dark: bool, seed: u64) -> Result<PaintCanvas, Error> {
    let bg = if dark { [30, 31, 34] } else { [244, 239, 229] };
    let mut canvas = PaintCanvas::new(width, height, PaperKind::ColdPress, seed, bg);
    canvas.show_paper_tooth = true;

    let wf = width as f32;
    let hf = height as f32;
    let label_col = if dark {
        parse_colour("#d9d2c4")?
    } else {
        parse_colour("#2b2926")?
    };
    let rule_col = if dark {
        parse_colour("#484a50")?
    } else {
        parse_colour("#cfc7b8")?
    };

    let rows: &[(&str, &str)] = &[
        ("BRISTLE", "bristle"),
        ("DRY BRUSH", "dry"),
        ("INK SUMI", "ink"),
        ("GOUACHE", "gouache"),
        ("OIL IMPASTO", "oil"),
        ("CHALK PASTEL", "chalk"),
        ("AIRBRUSH", "airbrush"),
        ("SMEAR + ERASE", "smear"),
        ("WATERCOLOUR", "watercolour"),
        ("STAMPS", "stamps"),
    ];

    let header_h = hf * 0.055;
    let left_margin = wf * 0.125;
    let right_margin = wf * 0.025;
    let bottom_margin = hf * 0.020;
    let grid_w = wf - left_margin - right_margin;
    let grid_h = hf - header_h - bottom_margin;
    let col_w = grid_w / 4.0;
    let row_h = grid_h / rows.len() as f32;

    // Crisp subtle guide rules & column headings on a dedicated "ui" layer.
    canvas.ensure_layer("ui");
    let font_px = ((wf / 4096.0) * 5.0).clamp(2.0, 5.5).round() as u32;
    let headers = [
        "1. SINGLE STROKE",
        "2. CROSS / OVERLAP",
        "3. FILLED PATCH",
        "4. WET-IN-WET / SCATTER",
    ];
    for (c, title) in headers.iter().enumerate() {
        let tx = (left_margin + c as f32 * col_w + col_w * 0.05) as u32;
        let ty = (header_h * 0.34) as u32;
        draw_label(&mut canvas, "ui", tx, ty, title, font_px, label_col);
    }
    let sheet_title = if dark { "DARK GROUND" } else { "WHITE PAPER" };
    draw_label(
        &mut canvas,
        "ui",
        (wf * 0.018) as u32,
        (header_h * 0.34) as u32,
        sheet_title,
        font_px,
        label_col,
    );

    // Draw subtle horizontal dividers between rows.
    for r in 0..=rows.len() {
        let y = (header_h + r as f32 * row_h).round() as u32;
        if y < height {
            for x in (wf * 0.015) as u32..(wf * 0.985) as u32 {
                canvas.layer_mut("ui").deposit(x, y, rule_col, 0.45, 0.45, 0.90, 0.0);
            }
        }
    }

    // Choose luminous, readable pigments suited to white paper vs dark charcoal ground.
    let (c_primary, c_second, c_third, c_ink, c_chalk, c_air) = if dark {
        (
            parse_colour("vermilion")?,
            parse_colour("yellow-ochre")?,
            parse_colour("cerulean")?,
            parse_colour("cream")?,
            parse_colour("chalk")?,
            parse_colour("warm-glow")?,
        )
    } else {
        (
            parse_colour("prussian-blue")?,
            parse_colour("burnt-sienna")?,
            parse_colour("yellow-ochre")?,
            parse_colour("sumi")?,
            parse_colour("ultramarine")?,
            parse_colour("crimson")?,
        )
    };

    for (r_idx, &(label, key)) in rows.iter().enumerate() {
        let y0 = header_h + r_idx as f32 * row_h;
        let y_mid = y0 + row_h * 0.5;
        draw_label(
            &mut canvas,
            "ui",
            (wf * 0.018) as u32,
            (y_mid - font_px as f32 * 3.5).max(0.0) as u32,
            label,
            font_px,
            label_col,
        );

        let r_seed = seed ^ ((r_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let layer_name = format!("row_{key}");
        canvas.ensure_layer(&layer_name);
        if key == "watercolour" && !dark {
            canvas.layer_mut(&layer_name).blend = BlendMode::Glaze;
        }

        let cell = |col: usize| -> (f32, f32, f32, f32) {
            let cx0 = left_margin + col as f32 * col_w + col_w * 0.06;
            let cw = col_w * 0.88;
            let cy0 = y0 + row_h * 0.14;
            let ch = row_h * 0.72;
            (cx0, cy0, cw, ch)
        };

        let stroke_w = (row_h * 0.24).clamp(10.0, 92.0);

        match key {
            "bristle" | "dry" | "ink" | "gouache" | "oil" | "chalk" | "airbrush" => {
                let kind = BrushKind::parse(key).unwrap();
                let (col_a, col_b) = match kind {
                    BrushKind::Ink => (c_ink, if dark { parse_colour("vermilion")? } else { parse_colour("vermilion")? }),
                    BrushKind::Gouache => (if dark { parse_colour("cadmium-yellow")? } else { parse_colour("terracotta")? }, c_third),
                    BrushKind::Oil => (if dark { parse_colour("cadmium-red")? } else { parse_colour("cobalt-blue")? }, parse_colour("yellow-ochre")?),
                    BrushKind::Chalk => (c_chalk, if dark { parse_colour("rose")? } else { parse_colour("burnt-sienna")? }),
                    BrushKind::Airbrush => (c_air, c_third),
                    BrushKind::Dry => (if dark { parse_colour("sand")? } else { parse_colour("burnt-umber")? }, c_primary),
                    _ => (c_primary, c_second),
                };

                // Column 0: Single expressive S-curve stroke with entry, pressure swell, and tapered dry tail.
                {
                    let (x0, y0, cw, ch) = cell(0);
                    let pts = build_natural_path(
                        &[
                            [x0 + cw * 0.04, y0 + ch * 0.72],
                            [x0 + cw * 0.28, y0 + ch * 0.22],
                            [x0 + cw * 0.56, y0 + ch * 0.74],
                            [x0 + cw * 0.84, y0 + ch * 0.30],
                            [x0 + cw * 0.96, y0 + ch * 0.42],
                        ],
                        0.95,
                    );
                    let sz = if kind == BrushKind::Ink { stroke_w * 0.78 } else { stroke_w };
                    paint_stroke(
                        &mut canvas,
                        &layer_name,
                        &BrushStroke {
                            kind,
                            colour: col_a,
                            size_px: sz,
                            amount: 0.92,
                            wild: 0.38,
                            wet: if kind == BrushKind::Dry || kind == BrushKind::Chalk { 0.12 } else { 0.55 },
                            pressure: 1.0,
                            seed: r_seed ^ 11,
                            points: pts,
                        },
                    );
                }

                // Column 1: Crossing X strokes showing overlap, opacity, and wet pickup!
                {
                    let (x0, y0, cw, ch) = cell(1);
                    let p1 = build_natural_path(
                        &[
                            [x0 + cw * 0.10, y0 + ch * 0.14],
                            [x0 + cw * 0.50, y0 + ch * 0.48],
                            [x0 + cw * 0.90, y0 + ch * 0.86],
                        ],
                        0.95,
                    );
                    let p2 = build_natural_path(
                        &[
                            [x0 + cw * 0.10, y0 + ch * 0.86],
                            [x0 + cw * 0.52, y0 + ch * 0.50],
                            [x0 + cw * 0.90, y0 + ch * 0.14],
                        ],
                        0.95,
                    );
                    paint_stroke(
                        &mut canvas,
                        &layer_name,
                        &BrushStroke {
                            kind,
                            colour: col_a,
                            size_px: stroke_w * 0.95,
                            amount: 0.92,
                            wild: 0.32,
                            wet: if kind == BrushKind::Oil { 0.82 } else { 0.55 },
                            pressure: 1.0,
                            seed: r_seed ^ 21,
                            points: p1,
                        },
                    );
                    paint_stroke(
                        &mut canvas,
                        &layer_name,
                        &BrushStroke {
                            kind,
                            colour: col_b,
                            size_px: stroke_w * 0.95,
                            amount: 0.90,
                            wild: 0.35,
                            wet: if kind == BrushKind::Oil { 0.88 } else { 0.58 },
                            pressure: 1.0,
                            seed: r_seed ^ 29,
                            points: p2,
                        },
                    );
                }

                // Column 2: Filled painterly patch (layered overlapping directional passes showing tooth & relief).
                {
                    let (x0, y0, cw, ch) = cell(2);
                    for pass in 0..5 {
                        let frac = pass as f32 / 4.0;
                        let py = y0 + ch * (0.16 + 0.68 * frac);
                        let pts = build_natural_path(
                            &[
                                [x0 + cw * 0.08, py + (pass % 2) as f32 * 4.0 - 2.0],
                                [x0 + cw * 0.50, py - 5.0 + frac * 10.0],
                                [x0 + cw * 0.92, py],
                            ],
                            0.92,
                        );
                        paint_stroke(
                            &mut canvas,
                            &layer_name,
                            &BrushStroke {
                                kind,
                                colour: if pass % 3 == 2 { col_b } else { col_a },
                                size_px: stroke_w * 1.15,
                                amount: 0.86,
                                wild: 0.36,
                                wet: if kind == BrushKind::Oil { 0.75 } else { 0.45 },
                                pressure: 0.95,
                                seed: r_seed ^ (100 + pass as u64 * 17),
                                points: pts,
                            },
                        );
                    }
                }

                // Column 3: Wet-in-wet / heavy-to-light pressure & blending demonstration.
                {
                    let (x0, y0, cw, ch) = cell(3);
                    let wet_a = build_natural_path(
                        &[
                            [x0 + cw * 0.08, y0 + ch * 0.34],
                            [x0 + cw * 0.48, y0 + ch * 0.48],
                            [x0 + cw * 0.92, y0 + ch * 0.36],
                        ],
                        1.0,
                    );
                    let wet_b = build_natural_path(
                        &[
                            [x0 + cw * 0.14, y0 + ch * 0.68],
                            [x0 + cw * 0.52, y0 + ch * 0.44],
                            [x0 + cw * 0.88, y0 + ch * 0.66],
                        ],
                        0.95,
                    );
                    paint_stroke(
                        &mut canvas,
                        &layer_name,
                        &BrushStroke {
                            kind,
                            colour: col_a,
                            size_px: stroke_w * 1.18,
                            amount: 0.90,
                            wild: 0.40,
                            wet: 0.88,
                            pressure: 1.0,
                            seed: r_seed ^ 41,
                            points: wet_a,
                        },
                    );
                    paint_stroke(
                        &mut canvas,
                        &layer_name,
                        &BrushStroke {
                            kind,
                            colour: col_b,
                            size_px: stroke_w * 1.12,
                            amount: 0.88,
                            wild: 0.45,
                            wet: 0.92,
                            pressure: 0.95,
                            seed: r_seed ^ 47,
                            points: wet_b,
                        },
                    );
                    // Pull a wet smear across the join on oil/gouache/bristle to show live wet pickup.
                    if matches!(kind, BrushKind::Oil | BrushKind::Gouache | BrushKind::Bristle) {
                        let mix_pts = build_natural_path(
                            &[
                                [x0 + cw * 0.25, y0 + ch * 0.28],
                                [x0 + cw * 0.52, y0 + ch * 0.52],
                                [x0 + cw * 0.78, y0 + ch * 0.70],
                            ],
                            0.85,
                        );
                        paint_stroke(
                            &mut canvas,
                            &layer_name,
                            &BrushStroke {
                                kind: BrushKind::Smear,
                                colour: col_a,
                                size_px: stroke_w * 0.85,
                                amount: 0.85,
                                wild: 0.3,
                                wet: 0.90,
                                pressure: 0.9,
                                seed: r_seed ^ 53,
                                points: mix_pts,
                            },
                        );
                    }
                }
            }
            "smear" => {
                // Demonstrate smear pickup (cols 0-1) and soft eraser lifting (cols 2-3) on bold swatches!
                let col_l = parse_colour("vermilion")?;
                let col_r = if dark { parse_colour("cerulean")? } else { parse_colour("ultramarine")? };
                for col_i in 0..4 {
                    let (x0, y0, cw, ch) = cell(col_i);
                    if col_i < 2 {
                        // Two broad gouache colour blocks side by side, then smeared across!
                        for pass in 0..3 {
                            let dx_off = (pass as f32 - 1.0) * stroke_w * 0.52;
                            for (side, c) in [(0.26f32, col_l), (0.74f32, col_r)] {
                                let pts = build_natural_path(
                                    &[
                                        [x0 + cw * side + dx_off, y0 + ch * 0.14],
                                        [x0 + cw * side + dx_off, y0 + ch * 0.86],
                                    ],
                                    1.0,
                                );
                                paint_stroke(
                                    &mut canvas,
                                    &layer_name,
                                    &BrushStroke {
                                        kind: BrushKind::Gouache,
                                        colour: c,
                                        size_px: stroke_w * 0.95,
                                        amount: 0.95,
                                        wild: 0.18,
                                        wet: 0.5,
                                        pressure: 1.0,
                                        seed: r_seed ^ (col_i as u64 * 31 + pass as u64 * 7 + (side * 100.0) as u64),
                                        points: pts,
                                    },
                                );
                            }
                        }
                        let s_pts = build_natural_path(
                            &[
                                [x0 + cw * 0.18, y0 + ch * 0.42],
                                [x0 + cw * 0.50, y0 + ch * 0.56],
                                [x0 + cw * 0.86, y0 + ch * 0.44],
                            ],
                            0.98,
                        );
                        paint_stroke(
                            &mut canvas,
                            &layer_name,
                            &BrushStroke {
                                kind: BrushKind::Smear,
                                colour: col_l,
                                size_px: stroke_w * 1.15,
                                amount: 0.96,
                                wild: 0.35,
                                wet: 0.94,
                                pressure: 1.0,
                                seed: r_seed ^ (70 + col_i as u64),
                                points: s_pts,
                            },
                        );
                    } else {
                        // Solid horizontal gouache patch sliced smoothly by soft kneaded eraser!
                        for pass in 0..4 {
                            let py = y0 + ch * (0.20 + 0.20 * pass as f32);
                            let pts = build_natural_path(
                                &[
                                    [x0 + cw * 0.10, py],
                                    [x0 + cw * 0.90, py],
                                ],
                                1.0,
                            );
                            paint_stroke(
                                &mut canvas,
                                &layer_name,
                                &BrushStroke {
                                    kind: BrushKind::Gouache,
                                    colour: if pass < 2 { col_l } else { col_r },
                                    size_px: stroke_w * 1.05,
                                    amount: 0.95,
                                    wild: 0.18,
                                    wet: 0.45,
                                    pressure: 1.0,
                                    seed: r_seed ^ (120 + col_i as u64 * 17 + pass as u64),
                                    points: pts,
                                },
                            );
                        }
                        let e_pts = build_natural_path(
                            &[
                                [x0 + cw * 0.08, y0 + ch * 0.78],
                                [x0 + cw * 0.48, y0 + ch * 0.34],
                                [x0 + cw * 0.90, y0 + ch * 0.68],
                            ],
                            0.98,
                        );
                        paint_stroke(
                            &mut canvas,
                            &layer_name,
                            &BrushStroke {
                                kind: BrushKind::Eraser,
                                colour: [0.0; 3],
                                size_px: stroke_w * 1.05,
                                amount: 0.95,
                                wild: 0.2,
                                wet: 0.0,
                                pressure: 1.0,
                                seed: r_seed ^ (90 + col_i as u64),
                                points: e_pts,
                            },
                        );
                    }
                }
            }
            "watercolour" => {
                // Full Curtis 1997 shallow-water simulation: dark drying edges, granulation, optical glaze, wet-in-wet + bloom + lift!
                let wc_blue = if dark { parse_colour("sky")? } else { parse_colour("ultramarine")? };
                let wc_warm = if dark { parse_colour("warm-glow")? } else { parse_colour("burnt-sienna")? };
                let wc_gold = parse_colour("yellow-ochre")?;

                // Column 0: Single wet wash stroke showing crisp dark drying edge & paper granulation.
                {
                    let (x0, y0, cw, ch) = cell(0);
                    let pts = build_natural_path(
                        &[
                            [x0 + cw * 0.06, y0 + ch * 0.66],
                            [x0 + cw * 0.36, y0 + ch * 0.28],
                            [x0 + cw * 0.68, y0 + ch * 0.68],
                            [x0 + cw * 0.94, y0 + ch * 0.36],
                        ],
                        0.95,
                    );
                    let ch1 = WashCharge::from_stroke(wc_blue, Some("ultramarine"), stroke_w * 1.35, 0.95, 0.88, pts);
                    simulate_wash(&mut canvas, &layer_name, &[ch1], r_seed ^ 101, Some(52));
                }

                // Column 1: Optical Kubelka-Munk glaze cross (dry yellow-ochre glazed over dry ultramarine!).
                {
                    let (x0, y0, cw, ch) = cell(1);
                    let p1 = build_natural_path(
                        &[
                            [x0 + cw * 0.10, y0 + ch * 0.16],
                            [x0 + cw * 0.90, y0 + ch * 0.84],
                        ],
                        0.95,
                    );
                    let p2 = build_natural_path(
                        &[
                            [x0 + cw * 0.10, y0 + ch * 0.84],
                            [x0 + cw * 0.90, y0 + ch * 0.16],
                        ],
                        0.95,
                    );
                    let c1 = WashCharge::from_stroke(wc_blue, Some("ultramarine"), stroke_w * 1.25, 0.90, 0.82, p1);
                    simulate_wash(&mut canvas, &layer_name, &[c1], r_seed ^ 107, Some(48));

                    let glaze_layer = "row_watercolour_glaze";
                    canvas.ensure_layer(glaze_layer);
                    if !dark {
                        canvas.layer_mut(glaze_layer).blend = BlendMode::Glaze;
                    }
                    let c2 = WashCharge::from_stroke(wc_gold, Some("yellow-ochre"), stroke_w * 1.25, 0.92, 0.82, p2);
                    simulate_wash(&mut canvas, glaze_layer, &[c2], r_seed ^ 113, Some(48));
                }

                // Column 2: Luminous graded puddle with cauliflower clean-water back-run + thirsty dry-brush lift!
                {
                    let (x0, y0, cw, ch) = cell(2);
                    let poly = [
                        [x0 + cw * 0.12, y0 + ch * 0.18],
                        [x0 + cw * 0.50, y0 + ch * 0.10],
                        [x0 + cw * 0.88, y0 + ch * 0.18],
                        [x0 + cw * 0.94, y0 + ch * 0.52],
                        [x0 + cw * 0.86, y0 + ch * 0.86],
                        [x0 + cw * 0.48, y0 + ch * 0.92],
                        [x0 + cw * 0.12, y0 + ch * 0.84],
                        [x0 + cw * 0.06, y0 + ch * 0.48],
                    ];
                    let wash = WashCharge::from_polygon(wc_blue, Some("ultramarine"), 0.88, 0.92, &poly);
                    let bloom = WashCharge::bloom(x0 + cw * 0.34, y0 + ch * 0.50, ch * 0.30, 1.45);
                    simulate_wash(&mut canvas, &layer_name, &[wash, bloom], r_seed ^ 127, Some(62));
                    // Dry-brush lift ribbon on right half!
                    lift_wash(
                        &mut canvas,
                        &layer_name,
                        &[
                            [x0 + cw * 0.66, y0 + ch * 0.20],
                            [x0 + cw * 0.78, y0 + ch * 0.80],
                        ],
                        stroke_w * 0.88,
                        0.96,
                        0.28,
                        r_seed ^ 131,
                    );
                }

                // Column 3: Long soft wet-in-wet (ultramarine + burnt sienna overlapping in one wet pool,
                //           showing fibrous wet fingers in the middle and crisp dry borders on the outside!).
                {
                    let (x0, y0, cw, ch) = cell(3);
                    let p_left = build_natural_path(
                        &[
                            [x0 + cw * 0.08, y0 + ch * 0.36],
                            [x0 + cw * 0.34, y0 + ch * 0.48],
                            [x0 + cw * 0.58, y0 + ch * 0.52],
                        ],
                        0.96,
                    );
                    let p_right = build_natural_path(
                        &[
                            [x0 + cw * 0.92, y0 + ch * 0.60],
                            [x0 + cw * 0.66, y0 + ch * 0.50],
                            [x0 + cw * 0.42, y0 + ch * 0.48],
                        ],
                        0.96,
                    );
                    let c_l = WashCharge::from_stroke(wc_blue, Some("ultramarine"), stroke_w * 2.05, 0.80, 0.98, p_left);
                    let c_r = WashCharge::from_stroke(wc_warm, Some("burnt-sienna"), stroke_w * 2.05, 0.80, 0.98, p_right);
                    simulate_wash(&mut canvas, &layer_name, &[c_l, c_r], r_seed ^ 137, Some(108));
                }
            }
            "stamps" => {
                // Show built-in stamps: single cutout, along-path leaves, mud/rust patch, mossy scatter!
                let leaf_pack = generate_builtin_pack("leaf", r_seed ^ 201);
                let moss_pack = generate_builtin_pack("moss", r_seed ^ 202);
                let mud_pack = generate_builtin_pack("mud", r_seed ^ 203);
                let rust_pack = generate_builtin_pack("rust", r_seed ^ 204);

                // Column 0: Single crisp stamps side-by-side (leaf + mud + moss).
                {
                    let (x0, y0, cw, ch) = cell(0);
                    let sz = ch * 0.78;
                    stamp_once(&mut canvas, &layer_name, &leaf_pack.stamps[0], x0 + cw * 0.20, y0 + ch * 0.50, sz, 0.25, false, false, None, 0.96);
                    stamp_once(&mut canvas, &layer_name, &moss_pack.stamps[1], x0 + cw * 0.52, y0 + ch * 0.50, sz, -0.35, false, false, None, 0.96);
                    stamp_once(&mut canvas, &layer_name, &mud_pack.stamps[2], x0 + cw * 0.82, y0 + ch * 0.50, sz, 0.40, false, false, None, 0.96);
                }

                // Column 1: Along-a-line stamp ribbon (fallen leaves following a curved wind line).
                {
                    let (x0, y0, cw, ch) = cell(1);
                    let path = [
                        [x0 + cw * 0.08, y0 + ch * 0.72],
                        [x0 + cw * 0.36, y0 + ch * 0.28],
                        [x0 + cw * 0.68, y0 + ch * 0.66],
                        [x0 + cw * 0.92, y0 + ch * 0.30],
                    ];
                    stamp_along_path(
                        &mut canvas,
                        &layer_name,
                        &leaf_pack,
                        &path,
                        &StampPlacement {
                            tint: None,
                            size_px: ch * 0.42,
                            amount: 0.94,
                            wild: 0.65,
                            spacing: 0.62,
                            seed: r_seed ^ 211,
                            ..Default::default()
                        },
                    );
                }

                // Column 2: Dense organic rust & mud splatter patch.
                {
                    let (x0, y0, cw, ch) = cell(2);
                    let reg = [x0 as u32, y0 as u32, cw as u32, ch as u32];
                    stamp_scatter(
                        &mut canvas,
                        &layer_name,
                        &rust_pack,
                        reg,
                        None,
                        18,
                        &StampPlacement {
                            tint: None,
                            size_px: ch * 0.42,
                            amount: 0.88,
                            wild: 0.75,
                            spacing: 0.48,
                            seed: r_seed ^ 223,
                            ..Default::default()
                        },
                    );
                    stamp_scatter(
                        &mut canvas,
                        &layer_name,
                        &mud_pack,
                        reg,
                        None,
                        10,
                        &StampPlacement {
                            tint: None,
                            size_px: ch * 0.34,
                            amount: 0.85,
                            wild: 0.80,
                            spacing: 0.55,
                            seed: r_seed ^ 227,
                            ..Default::default()
                        },
                    );
                }

                // Column 3: Scattered moss clusters (Poisson spacing, anti-repeat, scale/turn/tint/mirror jitter).
                {
                    let (x0, y0, cw, ch) = cell(3);
                    let reg = [x0 as u32, y0 as u32, cw as u32, ch as u32];
                    stamp_scatter(
                        &mut canvas,
                        &layer_name,
                        &moss_pack,
                        reg,
                        None,
                        22,
                        &StampPlacement {
                            tint: None,
                            size_px: ch * 0.38,
                            amount: 0.92,
                            wild: 0.82,
                            spacing: 0.48,
                            seed: r_seed ^ 239,
                            ..Default::default()
                        },
                    );
                }
            }
            _ => {}
        }
    }

    Ok(canvas)
}

/// Minimal crisp 5x7 uppercase bitmap font for gallery sheet headers and row titles.
fn draw_label(
    canvas: &mut PaintCanvas,
    layer: &str,
    x0: u32,
    y0: u32,
    text: &str,
    scale: u32,
    colour: [f32; 3],
) {
    let s = scale.max(1);
    let mut cx = x0;
    for ch in text.chars() {
        let glyph = glyph_5x7(ch.to_ascii_uppercase());
        for (row, &bits) in glyph.iter().enumerate() {
            for col in 0..5u32 {
                if (bits & (1 << (4 - col))) != 0 {
                    for dy in 0..s {
                        for dx in 0..s {
                            let px = cx + col * s + dx;
                            let py = y0 + row as u32 * s + dy;
                            canvas.layer_mut(layer).deposit(px, py, colour, 0.92, 0.92, 0.90, 0.0);
                        }
                    }
                }
            }
        }
        cx += 6 * s;
    }
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10011, 0b10101, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
        '+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        _ => [0; 7],
    }
}
