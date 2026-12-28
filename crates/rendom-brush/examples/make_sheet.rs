use rendom_brush::{generate_specimen_sheets, read_rgba_png, write_rgba_png};
use std::path::PathBuf;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out = args
        .get(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("B:/rendom-lane-results/brush"));
    let width: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(4096);
    let seed: u64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(2026);
    let report = generate_specimen_sheets(&out, width, seed).expect("generate specimen sheets");

    // Also save 1:1 pixel-scale crops from the 4K white sheet so every bristle, tooth peak, and bloom is inspected at 100%.
    let (w, h, px) = read_rgba_png(&out.join("sheet_white.png")).expect("read white sheet");
    let header_h = (h as f32 * 0.055) as u32;
    let bottom_h = (h as f32 * 0.020) as u32;
    let lm = (w as f32 * 0.125) as u32;
    let rm = (w as f32 * 0.025) as u32;
    let cw = (w - lm - rm) / 4;
    let rh = (h - header_h - bottom_h) / 10;

    let save_crop = |name: &str, c0: u32, r0: u32, cols: u32, rows: u32| {
        let x0 = lm + c0 * cw;
        let y0 = header_h + r0 * rh;
        let sw = (cols * cw).min(w - x0);
        let sh = (rows * rh).min(h - y0);
        let mut buf = vec![0u8; (sw as usize) * (sh as usize) * 4];
        for y in 0..sh {
            let si = (((y0 + y) * w + x0) as usize) * 4;
            let di = ((y * sw) as usize) * 4;
            buf[di..di + (sw as usize) * 4].copy_from_slice(&px[si..si + (sw as usize) * 4]);
        }
        write_rgba_png(&out.join(format!("crop_{name}.png")), sw, sh, &buf).expect("write crop");
    };
    save_crop("dry_ink", 0, 1, 2, 2);
    save_crop("oil_chalk", 0, 4, 2, 2);
    save_crop("watercolour", 0, 8, 4, 1);

    println!("{}", serde_json::to_string_pretty(&report).unwrap());
}
