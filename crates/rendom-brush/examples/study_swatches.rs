//! Generates Step 2 study proofs:
//! 1. `study_swatches.png` — 5 side-by-side 1:1 420x420 study pairs (left = reference crop, right = rendom-brush swatch)
//! 2. `km_mixing_chart.png` — 6-pigment spectral Kubelka-Munk mixing grid (wet-mix + dry-glaze) + layers 1-4

use rendom_brush::{
    BlendMode, BrushKind, BrushStroke, PaintCanvas, PaperKind, WashCharge, build_natural_path,
    generate_mixing_chart_rgba, lift_wash, paint_stroke, parse_colour, read_rgba_png,
    simulate_wash, write_rgba_png,
};
use std::path::PathBuf;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out_dir = args
        .get(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("out/brush"));
    let crop_dir = out_dir.join("ref/crops");

    // 1. Generate 6-pigment spectral Kubelka-Munk mixing & 1-4 layer chart!
    let mix_rgba = generate_mixing_chart_rgba(2400, 1440, 2026);
    write_rgba_png(&out_dir.join("km_mixing_chart.png"), 2400, 1440, &mix_rgba).expect("write mixing chart");
    println!("wrote km_mixing_chart.png (2400x1440)");

    // 2. Build all 5 420x420 swatches matching the exact 1:1 scale of pd_wash_01 crops!
    let sz = 420u32;
    let s1 = swatch_tooth(sz);
    let s2 = swatch_layered_dark(sz);
    let s3 = swatch_dry_drag(sz);
    let s4 = swatch_scratches(sz);
    let s5 = swatch_horizon_bristles(sz);

    let pairs: &[(&str, Vec<u8>)] = &[
        ("01_tooth.png", s1),
        ("02_layered_dark.png", s2),
        ("03_dry_drag.png", s3),
        ("04_scratches.png", s4),
        ("05_horizon_bristles.png", s5),
    ];

    let gap = 12u32;
    let pad = 16u32;
    let out_w = pad * 2 + sz * 2 + gap;
    let out_h = pad * 2 + sz * 5 + gap * 4;
    let mut sheet = vec![34u8; (out_w * out_h * 4) as usize];
    for p in sheet.chunks_exact_mut(4) {
        p[3] = 255;
    }

    for (row, (crop_file, our_rgba)) in pairs.iter().enumerate() {
        let (cw, ch, ref_rgba) = read_rgba_png(&crop_dir.join(crop_file)).expect("read ref crop");
        assert_eq!((cw, ch), (sz, sz));
        let y_off = pad + row as u32 * (sz + gap);
        let x_ref = pad;
        let x_our = pad + sz + gap;
        for y in 0..sz {
            let si = ((y * sz) as usize) * 4;
            let rb = (sz as usize) * 4;
            let di_ref = (((y_off + y) * out_w + x_ref) as usize) * 4;
            let di_our = (((y_off + y) * out_w + x_our) as usize) * 4;
            sheet[di_ref..di_ref + rb].copy_from_slice(&ref_rgba[si..si + rb]);
            sheet[di_our..di_our + rb].copy_from_slice(&our_rgba[si..si + rb]);
        }
    }

    write_rgba_png(&out_dir.join("study_swatches.png"), out_w, out_h, &sheet).expect("write study_swatches");
    println!("wrote study_swatches.png ({out_w}x{out_h})");
}

fn paper_canvas(sz: u32, seed: u64) -> PaintCanvas {
    let mut c = PaintCanvas::new(sz, sz, PaperKind::Rough, seed, [236, 224, 194]);
    c.show_paper_tooth = true;
    c
}

fn full_bleed(f: f32) -> [[f32; 2]; 4] {
    [[-45.0, -45.0], [f + 45.0, -45.0], [f + 45.0, f + 45.0], [-45.0, f + 45.0]]
}

/// Swatch 1: Warm granular gamboge + yellow-ochre settled into cold-press cotton dimples, graded pale -> rich!
fn swatch_tooth(sz: u32) -> Vec<u8> {
    let mut c = paper_canvas(sz, 101);
    let f = sz as f32;
    let full = full_bleed(f);

    // Pale warm parchment base wash across whole swatch.
    let base = WashCharge::from_polygon(parse_colour("yellow-ochre").unwrap(), Some("yellow-ochre"), 0.28, 0.88, &full);
    simulate_wash(&mut c, "wash_base", &[base], 11, Some(34));

    // Luminous granular yellow-ochre + gamboge pooling stronger toward bottom (with paper peaks catching light!).
    let mid_gold = WashCharge::from_stroke(
        parse_colour("yellow-ochre").unwrap(),
        Some("yellow-ochre"),
        f * 0.92,
        0.78,
        0.92,
        build_natural_path(&[[-30.0, f * 0.68], [f * 0.5, f * 0.72], [f + 30.0, f * 0.66]], 1.0),
    );
    let deep_gold = WashCharge::from_stroke(
        parse_colour("gamboge").unwrap(),
        Some("gamboge"),
        f * 0.80,
        0.86,
        0.92,
        build_natural_path(&[[-30.0, f * 0.92], [f * 0.5, f * 0.94], [f + 30.0, f * 0.90]], 1.0),
    );
    let mineral = WashCharge::from_stroke(
        parse_colour("raw-umber").unwrap(),
        Some("raw-umber"),
        f * 0.90,
        0.30,
        0.86,
        build_natural_path(&[[-30.0, f * 0.78], [f * 0.5, f * 0.82], [f + 30.0, f * 0.76]], 0.95),
    );
    simulate_wash(&mut c, "wash_gold", &[mid_gold, deep_gold, mineral], 19, Some(48));

    // Gentle chalky peak-touch glaze so pale cotton ridges sparkle warmly beside ochre valleys!
    c.layer_mut("dry_speck").blend = BlendMode::Multiply;
    for i in 0..4 {
        let y = f * (0.28 + i as f32 * 0.20);
        paint_stroke(
            &mut c,
            "dry_speck",
            &BrushStroke {
                kind: BrushKind::Dry,
                colour: parse_colour("yellow-ochre").unwrap(),
                size_px: f * 0.26,
                amount: 0.34,
                wild: 0.45,
                wet: 0.08,
                pressure: 0.85,
                seed: 200 + i as u64 * 19,
                points: build_natural_path(&[[-20.0, y], [f * 0.5, y + 6.0], [f + 20.0, y - 4.0]], 0.88),
            },
        );
    }
    c.to_srgb_rgba(0.28)
}

/// Swatch 2: Deep layered warm burnt-umber -> mossy olive-ochre velvety dark built by 3 KM glazes
/// with fine cotton paper peaks softly breathing through (never dead flat black!).
fn swatch_layered_dark(sz: u32) -> Vec<u8> {
    let mut c = paper_canvas(sz, 202);
    let f = sz as f32;
    let full = full_bleed(f);

    // Layer 1: Rich mossy olive + yellow-ochre warm under-wash.
    let under_olive = WashCharge::from_polygon(parse_colour("olive").unwrap(), Some("olive"), 0.78, 0.88, &full);
    let lower_ochre = WashCharge::from_stroke(
        parse_colour("yellow-ochre").unwrap(),
        Some("yellow-ochre"),
        f * 0.88,
        0.88,
        0.90,
        build_natural_path(&[[-30.0, f * 0.88], [f + 30.0, f * 0.92]], 1.0),
    );
    simulate_wash(&mut c, "wash_l1", &[under_olive, lower_ochre], 31, Some(38));

    // Layer 2: Granulating raw-umber + burnt-umber mid-dark body (leaves paper tooth peaks luminous!).
    let dark_a = WashCharge::from_polygon(parse_colour("raw-umber").unwrap(), Some("raw-umber"), 1.05, 0.86, &full);
    let dark_b = WashCharge::from_polygon(parse_colour("burnt-umber").unwrap(), Some("burnt-umber"), 0.88, 0.86, &full);
    simulate_wash(&mut c, "wash_l2", &[dark_a, dark_b], 37, Some(42));

    // Layer 3: Velvety top burnt-umber + subtle indigo in upper half so bottom stays glowing mossy olive!
    let top_dark = WashCharge::from_stroke(
        parse_colour("burnt-umber").unwrap(),
        Some("burnt-umber"),
        f * 0.95,
        1.05,
        0.85,
        build_natural_path(&[[-30.0, f * 0.24], [f * 0.5, f * 0.26], [f + 30.0, f * 0.20]], 1.0),
    );
    let cool_deep = WashCharge::from_stroke(
        parse_colour("indigo").unwrap(),
        Some("indigo"),
        f * 0.85,
        0.52,
        0.88,
        build_natural_path(&[[-30.0, f * 0.16], [f + 30.0, f * 0.20]], 1.0),
    );
    simulate_wash(&mut c, "wash_l3", &[top_dark, cool_deep], 41, Some(42));

    // Whisper of dusty warm-buff chalk grazing ONLY highest paper tooth peaks (mimics light catching rag peaks!).
    c.layer_mut("paper_peaks").opacity = 0.22;
    for i in 0..4 {
        let y = f * (0.14 + i as f32 * 0.24);
        paint_stroke(
            &mut c,
            "paper_peaks",
            &BrushStroke {
                kind: BrushKind::Chalk,
                colour: parse_colour("dust").unwrap(),
                size_px: f * 0.34,
                amount: 0.42,
                wild: 0.55,
                wet: 0.0,
                pressure: 0.55,
                seed: 250 + i as u64 * 23,
                points: build_natural_path(&[[-20.0, y], [f + 20.0, y]], 0.55),
            },
        );
    }
    c.to_srgb_rgba(0.28)
}

/// Swatch 3: Pale parchment sky wash with unmistakable horizontal dry-brush bristle drag over cotton tooth!
fn swatch_dry_drag(sz: u32) -> Vec<u8> {
    let mut c = paper_canvas(sz, 303);
    let f = sz as f32;
    let full = full_bleed(f);

    let sky = WashCharge::from_polygon(parse_colour("raw-umber").unwrap(), Some("raw-umber"), 0.32, 0.88, &full);
    simulate_wash(&mut c, "wash_sky", &[sky], 51, Some(34));

    // Crisp horizontal dry-brush bristle tracks dragged both ways across the rough cotton peaks!
    c.layer_mut("dry_drag").blend = BlendMode::Multiply;
    let drag_cols = [
        parse_colour("raw-umber").unwrap(),
        parse_colour("burnt-umber").unwrap(),
        parse_colour("ochre").unwrap(),
    ];
    for i in 0..22 {
        let y = f * (0.02 + i as f32 * 0.046);
        let pts = if i % 2 == 0 {
            build_natural_path(&[[-30.0, y], [f * 0.50, y + 2.5], [f + 30.0, y - 1.5]], 0.96)
        } else {
            build_natural_path(&[[f + 30.0, y], [f * 0.50, y - 2.5], [-30.0, y + 1.5]], 0.96)
        };
        paint_stroke(
            &mut c,
            "dry_drag",
            &BrushStroke {
                kind: if i % 3 == 0 { BrushKind::Bristle } else { BrushKind::Dry },
                colour: drag_cols[i % drag_cols.len()],
                size_px: f * 0.075,
                amount: 0.72,
                wild: 0.25,
                wet: 0.24,
                pressure: 0.96,
                seed: 600 + i as u64 * 17,
                points: pts,
            },
        );
    }
    c.to_srgb_rgba(0.25)
}

/// Swatch 4: Velvety dark ridge painted WET-INTO-DAMP sky paper + organic tooth-broken diagonal scratches!
fn swatch_scratches(sz: u32) -> Vec<u8> {
    let mut c = paper_canvas(sz, 404);
    let f = sz as f32;
    let full = full_bleed(f);

    // Warm buff-umber sky + under-wash so scratched peaks reveal warm parchment-umber, never harsh white!
    let sky = WashCharge::from_polygon(parse_colour("raw-umber").unwrap(), Some("raw-umber"), 0.42, 0.92, &full);
    simulate_wash(&mut c, "wash_sky", &[sky], 71, Some(36));

    // Paint the dark ridge WET-IN-WET into a full-canvas damp layer so its upper boundary feathers
    // organically 20-35px upward along paper pores (just like `04_scratches.png`, zero pine-tree tips!).
    let damp_sky = WashCharge::from_polygon(parse_colour("raw-umber").unwrap(), Some("raw-umber"), 0.10, 0.98, &full);
    let hill_poly = [[-45.0, f * 0.22], [f + 45.0, f * 0.16], [f + 45.0, f + 45.0], [-45.0, f + 45.0]];
    let dark1 = WashCharge::from_polygon(parse_colour("burnt-umber").unwrap(), Some("burnt-umber"), 1.38, 0.96, &hill_poly);
    let dark2 = WashCharge::from_polygon(parse_colour("indigo").unwrap(), Some("indigo"), 0.42, 0.96, &hill_poly);
    simulate_wash(&mut c, "wash_dark", &[damp_sky, dark1, dark2], 79, Some(88));

    // Delicate, tooth-broken, hand-scraped diagonal scratches lifting pigment off raised paper peaks!
    let scratches: &[&[[f32; 2]]] = &[
        &[[f * 0.13, f * 0.98], [f * 0.21, f * 0.78], [f * 0.29, f * 0.58], [f * 0.35, f * 0.44]],
        &[[f * 0.18, f * 0.99], [f * 0.26, f * 0.80], [f * 0.33, f * 0.64]],
        &[[f * 0.52, f * 0.94], [f * 0.60, f * 0.70], [f * 0.68, f * 0.46], [f * 0.73, f * 0.34]],
        &[[f * 0.59, f * 0.97], [f * 0.69, f * 0.72], [f * 0.78, f * 0.48], [f * 0.86, f * 0.30]],
        &[[f * 0.70, f * 0.98], [f * 0.80, f * 0.74], [f * 0.89, f * 0.50]],
        &[[f * 0.36, f * 0.90], [f * 0.44, f * 0.68]],
    ];
    for (idx, pts) in scratches.iter().enumerate() {
        lift_wash(&mut c, "wash_dark", pts, 7.0 + (idx % 2) as f32 * 2.0, 0.86, 0.38, 900 + idx as u64 * 13);
    }
    c.to_srgb_rgba(0.25)
}

/// Swatch 5: Granular golden-ochre sky meeting a velvety dark ridge WET-INTO-DAMP along a soft feathered horizon!
fn swatch_horizon_bristles(sz: u32) -> Vec<u8> {
    let mut c = paper_canvas(sz, 505);
    let f = sz as f32;
    let full = full_bleed(f);

    // Single shared wet-in-wet pool: luminous golden-ochre top sky, pale mist band, and deep dark umber ridge
    // feathering softly upward into the damp buff mist along cotton-rag pores!
    let mist = WashCharge::from_polygon(parse_colour("raw-umber").unwrap(), Some("raw-umber"), 0.22, 0.98, &full);
    let sky_gold = WashCharge::from_stroke(
        parse_colour("gamboge").unwrap(),
        Some("gamboge"),
        f * 0.72,
        0.96,
        0.96,
        build_natural_path(&[[-30.0, f * 0.14], [f * 0.5, f * 0.16], [f + 30.0, f * 0.12]], 1.0),
    );
    let sky_ochre = WashCharge::from_stroke(
        parse_colour("yellow-ochre").unwrap(),
        Some("yellow-ochre"),
        f * 0.62,
        0.74,
        0.96,
        build_natural_path(&[[-30.0, f * 0.30], [f * 0.5, f * 0.34], [f + 30.0, f * 0.28]], 1.0),
    );
    let ridge_poly = [[-45.0, f * 0.72], [f * 0.5, f * 0.70], [f + 45.0, f * 0.72], [f + 45.0, f + 45.0], [-45.0, f + 45.0]];
    let ridge_a = WashCharge::from_polygon(parse_colour("burnt-umber").unwrap(), Some("burnt-umber"), 1.48, 0.96, &ridge_poly);
    let ridge_b = WashCharge::from_polygon(parse_colour("indigo").unwrap(), Some("indigo"), 0.42, 0.96, &ridge_poly);
    simulate_wash(&mut c, "wash_horizon", &[mist, sky_gold, sky_ochre, ridge_a, ridge_b], 117, Some(96));

    c.to_srgb_rgba(0.25)
}
