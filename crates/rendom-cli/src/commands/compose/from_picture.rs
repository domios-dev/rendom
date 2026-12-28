//! `rendom compose from PICTURE`: translates a value painting or reference still into RENDOM
//! camera wishes, 3D skyline ridge polyline, focal anchor, leading path, calm/detail mass zones,
//! and key/sky light parameters.

use crate::commands::compose::metrics::{AnalyzeInput, Thresholds, analyze_frame};
use crate::commands::compose::overlay::render_diagnostic_overlay;
use rendom_core::{Camera, Error, Failure};
use rendom_output::read_png;
use rendom_sheet::canvas::image_to_srgb_rgb8_bytes;
use rendom_sheet::write_sheet_png;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Extracted land & scene composition plan from a 2D value painting.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractedComposition {
    pub schema: String,
    pub source_image: String,
    pub image_size: [u32; 2],
    pub extent_m: f64,
    pub peak_height_m: f64,
    pub horizon_y: f64,
    pub focus_screen: [f64; 2],
    pub focus_box_screen: [f64; 4],
    pub focus_world: [f64; 3],
    pub focus_flag: String,
    pub skyline_screen: Vec<[f64; 2]>,
    pub skyline_world: Vec<[f64; 3]>,
    pub skyline_flag: String,
    pub leading_line_screen: Vec<[f64; 2]>,
    pub leading_line_world: Vec<[f64; 3]>,
    pub leading_line_flag: String,
    pub value_masses: ValueMassSummary,
    pub compose_masks: Vec<ComposeZone>,
    pub camera_plain: Camera,
    pub camera_wishes: Value,
    pub light_key: Value,
    pub light_sky: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValueMassSummary {
    pub dark_share: f64,
    pub mid_share: f64,
    pub light_share: f64,
    pub luma_range: f64,
    pub rest_share: f64,
    pub fulcrum: [f64; 2],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComposeZone {
    pub kind: String,
    pub screen_box: [f64; 4],
    pub world_xy_center: [f64; 2],
    pub world_radius_m: f64,
    pub mean_luma: f64,
}

fn r1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn r2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn r3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

/// Traces the true sky/land silhouette across `samples` columns by walking top-down from the
/// local sky colour at the top strip until colour/value departs cleanly from the sky (catches
/// BOTH dark ridges AND bright sunlit/snowy peaks against any sky gradient!).
fn extract_skyline(rgb: &[f32], w: usize, h: usize, samples: usize) -> (Vec<[f64; 2]>, f64) {
    let top_h = (h * 6 / 100).max(2);
    let max_y = (h * 84 / 100).max(top_h + 2);
    let band_half = (w / (samples * 2)).max(2);
    let run_needed = (h / 45).clamp(3, 8);

    let mut raw_ys = Vec::with_capacity(samples);

    for s in 0..samples {
        let cx = ((s as f64 + 0.5) / samples as f64 * w as f64) as usize;
        let x0 = cx.saturating_sub(band_half);
        let x1 = (cx + band_half + 1).min(w);
        let cnt = (x1 - x0).max(1) as f64;

        // Per-column RGB profile averaged over the narrow column strip
        let mut col_rgb = vec![[0.0f64; 3]; h];
        for y in 0..h {
            let mut acc = [0.0f64; 3];
            for x in x0..x1 {
                let i = (y * w + x) * 3;
                acc[0] += f64::from(rgb[i]);
                acc[1] += f64::from(rgb[i + 1]);
                acc[2] += f64::from(rgb[i + 2]);
            }
            col_rgb[y] = [acc[0] / cnt, acc[1] / cnt, acc[2] / cnt];
        }

        // Local sky reference from top strip (handles horizontal sky gradients cleanly)
        let mut sky_ref = [0.0f64; 3];
        for c in &col_rgb[..top_h] {
            sky_ref[0] += c[0];
            sky_ref[1] += c[1];
            sky_ref[2] += c[2];
        }
        for c in &mut sky_ref {
            *c /= top_h as f64;
        }
        // Adaptive colour-variation scale inside the top sky strip
        let top_var = col_rgb[..top_h]
            .iter()
            .map(|c| {
                let dr = c[0] - sky_ref[0];
                let dg = c[1] - sky_ref[1];
                let db = c[2] - sky_ref[2];
                (dr * dr + dg * dg + db * db).sqrt()
            })
            .sum::<f64>()
            / top_h as f64;

        // Walk downward updating gentle sky gradient while remaining in sky; stop at first sustained departure
        let mut running_sky = sky_ref;
        let depart_thresh = (top_var * 3.5 + 0.075).clamp(0.075, 0.22);
        let mut streak = 0usize;
        let mut found_y: Option<usize> = None;
        let mut best_grad_y = h * 45 / 100;
        let mut best_grad = -1.0f64;

        for y in top_h..max_y {
            let c = col_rgb[y];
            let d_ref = ((c[0] - running_sky[0]).powi(2)
                + (c[1] - running_sky[1]).powi(2)
                + (c[2] - running_sky[2]).powi(2))
            .sqrt();
            // Local step gradient (row y vs row y-3)
            let p = col_rgb[y.saturating_sub(3)];
            let step_d = ((c[0] - p[0]).powi(2) + (c[1] - p[1]).powi(2) + (c[2] - p[2]).powi(2)).sqrt();
            if step_d > best_grad {
                best_grad = step_d;
                best_grad_y = y;
            }
            if d_ref > depart_thresh || step_d > depart_thresh * 0.85 {
                streak += 1;
                if streak >= run_needed {
                    found_y = Some(y + 1 - streak);
                    break;
                }
            } else {
                streak = 0;
                // Slowly track smooth vertical sky gradient toward the horizon
                for ch in 0..3 {
                    running_sky[ch] = 0.94 * running_sky[ch] + 0.06 * c[ch];
                }
            }
        }
        let chosen_y = found_y.unwrap_or(best_grad_y);
        raw_ys.push(chosen_y as f64 / h as f64 * 100.0);
    }

    // 3-tap median + gentle smoothing so silhouette is a clean sculptural ridge curve
    let mut smooth_ys = raw_ys.clone();
    for i in 1..samples.saturating_sub(1) {
        let mut t = [raw_ys[i - 1], raw_ys[i], raw_ys[i + 1]];
        t.sort_by(|a, b| a.total_cmp(b));
        smooth_ys[i] = 0.55 * t[1] + 0.225 * (raw_ys[i - 1] + raw_ys[i + 1]);
    }

    let skyline: Vec<[f64; 2]> = (0..samples)
        .map(|s| {
            let x = (s as f64 + 0.5) / samples as f64 * 100.0;
            [r1(x), r1(smooth_ys[s].clamp(8.0, 86.0))]
        })
        .collect();

    // Horizon baseline = 75th percentile of skyline Y (the valley/horizon level below the peaks)
    let mut ys_sorted = smooth_ys.clone();
    ys_sorted.sort_by(|a, b| a.total_cmp(b));
    let horizon_y = ys_sorted[(ys_sorted.len() * 75 / 100).min(ys_sorted.len() - 1)].clamp(20.0, 78.0);
    (skyline, r1(horizon_y))
}

/// Infers key light direction, colour, and sky palette from the painting's brightness gradients.
fn infer_lighting(
    rgb: &[f32],
    w: usize,
    h: usize,
    horizon_y: f64,
    luma_range: f64,
) -> (Value, Value) {
    let hz_row = ((horizon_y / 100.0) * h as f64).round().clamp(2.0, (h - 2) as f64) as usize;

    // 1. Sky colour sampling (high = top 18%, low = band just above horizon, glow = brightest sky column)
    let high_end = (hz_row * 35 / 100).max(2);
    let low_start = (hz_row * 65 / 100).min(hz_row.saturating_sub(1));
    let avg_rgb = |y0: usize, y1: usize, x0: usize, x1: usize| -> [f64; 3] {
        let mut s = [0.0f64; 3];
        let mut n = 0usize;
        for y in y0..y1 {
            for x in x0..x1 {
                let i = (y * w + x) * 3;
                for c in 0..3 {
                    s[c] += f64::from(rgb[i + c]);
                }
                n += 1;
            }
        }
        let d = n.max(1) as f64;
        [s[0] / d, s[1] / d, s[2] / d]
    };
    let sky_high = avg_rgb(0, high_end, 0, w);
    let sky_low = avg_rgb(low_start, hz_row, 0, w);

    // Find brightest horizontal bin in the sky (sun/glow side!)
    let bins = 12usize;
    let mut best_bin = 6usize;
    let mut best_l = -1.0f64;
    let mut glow_rgb = sky_low;
    for b in 0..bins {
        let x0 = b * w / bins;
        let x1 = ((b + 1) * w / bins).max(x0 + 1).min(w);
        let c = avg_rgb(0, hz_row, x0, x1);
        let l = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        if l > best_l {
            best_l = l;
            best_bin = b;
            glow_rgb = c;
        }
    }
    let sky_side = ((best_bin as f64 + 0.5) / bins as f64 - 0.5) * 2.0; // -1 left .. +1 right

    // Also compare left vs right land luminance to reinforce side lighting direction
    let land_left = avg_rgb(hz_row, h, 0, w / 2);
    let land_right = avg_rgb(hz_row, h, w / 2, w);
    let ll = 0.2126 * land_left[0] + 0.7152 * land_left[1] + 0.0722 * land_left[2];
    let lr = 0.2126 * land_right[0] + 0.7152 * land_right[1] + 0.0722 * land_right[2];
    let land_bias = ((lr - ll) * 3.0).clamp(-1.0, 1.0);

    // Combine sky hotspot and land brightness side -> key azimuth (camera looks toward +Y, X is right)
    let x_sign = (0.65 * sky_side + 0.35 * land_bias).clamp(-0.95, 0.95);
    // High contrast or bright low sky implies low raking sun; gentler contrast implies higher sun
    let sky_low_l = 0.2126 * sky_low[0] + 0.7152 * sky_low[1] + 0.0722 * sky_low[2];
    let sky_high_l = 0.2126 * sky_high[0] + 0.7152 * sky_high[1] + 0.0722 * sky_high[2];
    let low_sun = sky_low_l > sky_high_l * 1.15 || luma_range > 0.55;
    let elev_deg: f64 = if low_sun { 14.0 } else { 28.0 };
    // Backlit when sky near horizon is much brighter than land
    let backlit = sky_low_l > (ll + lr) * 0.5 + 0.22;
    let y_comp: f64 = if backlit { 0.52 } else { -0.38 };

    let el = elev_deg.to_radians();
    let hx = if x_sign.abs() < 0.18 { 0.78 } else { x_sign };
    let hlen = hx.hypot(y_comp).max(1e-6);
    let dir = [
        r3((hx / hlen) * el.cos()),
        r3((y_comp / hlen) * el.cos()),
        r3(el.sin()),
    ];

    // Normalize glow colour into a believable warm/cool sun colour
    let gmax = glow_rgb[0].max(glow_rgb[1]).max(glow_rgb[2]).max(0.05);
    let key_col = [
        r3((glow_rgb[0] / gmax).clamp(0.45, 1.0)),
        r3((glow_rgb[1] / gmax).clamp(0.35, 1.0)),
        r3((glow_rgb[2] / gmax).clamp(0.20, 1.0)),
    ];
    let strength = r2(2.4 + 2.2 * luma_range.clamp(0.2, 0.9));

    let light_key = json!({
        "kind": "light.key",
        "values": {
            "direction": dir,
            "colour": key_col,
            "strength": strength,
            "size": if low_sun { 1.3 } else { 0.9 },
        }
    });
    let srgb_lin = |c: [f64; 3], scale: f64| -> [f64; 3] {
        [
            r3((c[0].powf(2.2) * scale).clamp(0.01, 1.5)),
            r3((c[1].powf(2.2) * scale).clamp(0.01, 1.5)),
            r3((c[2].powf(2.2) * scale).clamp(0.01, 1.5)),
        ]
    };
    let light_sky = json!({
        "kind": "light.sky",
        "values": {
            "low": srgb_lin(sky_low, 0.95),
            "high": srgb_lin(sky_high, 0.80),
            "glow": srgb_lin(glow_rgb, 1.25),
            "glow_way": dir,
            "glow_size": 28.0,
            "fall": 0.42,
            "fill": srgb_lin(sky_high, 0.18),
            "fill_up": 0.72,
        }
    });
    (light_key, light_sky)
}

/// Extracts complete 3D composition wishes, skyline, focus, leading path, zones, and lighting
/// from a 2D value painting PNG.
pub fn extract_from_picture(
    image_path: &Path,
    extent_m: f64,
    peak_height_m: f64,
    vfov_deg: f64,
    overlay_out: Option<&Path>,
) -> Result<ExtractedComposition, Error> {
    let img = read_png(image_path).map_err(|e| {
        Error::new(
            Failure::NotFound,
            "compose.no_image",
            format!("cannot read picture {}: {}", image_path.display(), e.message),
            "pass a readable PNG painting path",
        )
    })?;
    let (w, h, rgb8) = image_to_srgb_rgb8_bytes(&img)?;
    let rgb: Vec<f32> = rgb8.iter().map(|&b| f32::from(b) / 255.0).collect();

    let (skyline_screen, horizon_y) = extract_skyline(&rgb, w as usize, h as usize, 15);

    // Run standard composition analyzer to get 3-grey masses, salient focus, leading lines, rest grid
    let base_report = analyze_frame(&AnalyzeInput {
        width: w,
        height: h,
        rgb: rgb.clone(),
        ids: None,
        depth: None,
        id_to_name: BTreeMap::new(),
        subject_ids: BTreeSet::new(),
        subject_name: Some("focus".into()),
        subject_world_boxes: Vec::new(),
        subject_facing_x: None,
        subject_is_person: false,
        person_ids: BTreeSet::new(),
        stage_ids: BTreeSet::new(),
        camera: None,
        horizon_y: Some(horizon_y),
        wish_ctx: None,
        skyline_screen: skyline_screen.clone(),
        leading_line_screen: Vec::new(),
        focus_point: None,
        thresholds: Thresholds::default(),
    });

    // Primary focus: blend salient box centre with highest skyline peak if peak is prominent
    let peak = skyline_screen
        .iter()
        .copied()
        .min_by(|a, b| a[1].total_cmp(&b[1]))
        .unwrap_or([50.0, horizon_y - 12.0]);
    let sb = base_report.subject_box.unwrap_or([35.0, 28.0, 65.0, 68.0]);
    let peak_relief = (horizon_y - peak[1]).max(0.0);
    let focus_screen = if peak_relief > 8.0 {
        [r1(0.55 * peak[0] + 0.45 * (0.5 * (sb[0] + sb[2]))), r1(0.60 * peak[1] + 0.40 * (0.5 * (sb[1] + sb[3])))]
    } else {
        [r1(0.5 * (sb[0] + sb[2])), r1(0.5 * (sb[1] + sb[3]))]
    };

    // Build a clean 4-point leading path entering from the lower third toward the focus
    let entry_x = if focus_screen[0] < 48.0 {
        (focus_screen[0] + 28.0).clamp(55.0, 84.0)
    } else {
        (focus_screen[0] - 28.0).clamp(16.0, 45.0)
    };
    let leading_line_screen = vec![
        [r1(entry_x), 92.0],
        [r1(0.65 * entry_x + 0.35 * focus_screen[0]), r1(0.65 * 92.0 + 0.35 * horizon_y.max(focus_screen[1]))],
        [r1(0.30 * entry_x + 0.70 * focus_screen[0]), r1(0.30 * 92.0 + 0.70 * horizon_y.max(focus_screen[1]))],
        [focus_screen[0], r1(focus_screen[1].max(horizon_y - 4.0))],
    ];

    // Construct camera matching the painting's horizon_y & aspect ratio
    let aspect = f64::from(w) / f64::from(h.max(1));
    let half_h = (vfov_deg.to_radians() * 0.5).tan();
    let tan_pit = ((horizon_y - 50.0) / 50.0) * half_h;
    let pit = tan_pit.atan();
    let eye_z = (peak_height_m * 0.14).clamp(6.0, 260.0);
    let cam_pos = [0.0f64, -extent_m * 0.35, eye_z];
    let cam_dist = extent_m * 0.65;
    let cam_target = [
        cam_pos[0],
        cam_pos[1] + cam_dist * pit.cos(),
        cam_pos[2] + cam_dist * pit.sin(),
    ];
    let camera_plain = Camera {
        pos: [cam_pos[0] as f32, cam_pos[1] as f32, cam_pos[2] as f32],
        target: [cam_target[0] as f32, cam_target[1] as f32, cam_target[2] as f32],
        vfov: vfov_deg as f32,
        focus: (cam_dist * 0.6) as f32,
        aperture: 0.0,
        shift: [0.0, 0.0],
    };

    // Helper: unproject screen point (x_pts, y_pts) at a given forward distance `d`
    let unproject = |pt: [f64; 2], dist: f64| -> [f64; 3] {
        let dir = camera_plain.direction([(pt[0] / 100.0) as f32, (pt[1] / 100.0) as f32], aspect as f32);
        let fwd = camera_plain.axes()[1];
        let denom = (f64::from(dir[0] * fwd[0] + dir[1] * fwd[1] + dir[2] * fwd[2])).max(0.1);
        let t = dist / denom;
        [
            r1(cam_pos[0] + f64::from(dir[0]) * t),
            r1(cam_pos[1] + f64::from(dir[1]) * t),
            r1(cam_pos[2] + f64::from(dir[2]) * t),
        ]
    };

    // Unproject skyline at `cam_dist`, then normalize elevation to [0 .. peak_height_m]
    let mut skyline_world: Vec<[f64; 3]> = skyline_screen
        .iter()
        .map(|&pt| unproject(pt, cam_dist))
        .collect();
    let min_z = skyline_world.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min);
    let max_z = skyline_world.iter().map(|p| p[2]).fold(f64::NEG_INFINITY, f64::max);
    let span_z = (max_z - min_z).max(1.0);
    for p in &mut skyline_world {
        p[2] = r1(((p[2] - min_z) / span_z) * peak_height_m);
    }

    // Focus world point along the ridge/midground
    let mut focus_world = unproject(focus_screen, cam_dist * 0.85);
    focus_world[2] = r1((focus_world[2] - min_z).max(0.0) / span_z * peak_height_m);
    let focus_radius = r1(extent_m * 0.14);
    let focus_cell = r1((extent_m / 240.0).clamp(2.0, 25.0));
    let focus_flag = format!(
        "--focus {:.1},{:.1},{:.1},{:.1}",
        focus_world[0], focus_world[1], focus_radius, focus_cell
    );

    // Leading line world points stepping from foreground (18% dist) to focus (85% dist)
    let path_dists = [cam_dist * 0.18, cam_dist * 0.36, cam_dist * 0.60, cam_dist * 0.85];
    let leading_line_world: Vec<[f64; 3]> = leading_line_screen
        .iter()
        .zip(path_dists)
        .map(|(&pt, d)| {
            let mut wpt = unproject(pt, d);
            wpt[2] = r1((wpt[2] - min_z).max(0.0) / span_z * peak_height_m * 0.4);
            wpt
        })
        .collect();

    let fmt_poly = |pts: &[[f64; 3]]| -> String {
        pts.iter()
            .map(|p| format!("{:.1},{:.1},{:.1}", p[0], p[1], p[2]))
            .collect::<Vec<_>>()
            .join(";")
    };
    let skyline_flag = format!("--skyline \"{}\"", fmt_poly(&skyline_world));
    let leading_line_flag = format!("--leading-line \"{}\"", fmt_poly(&leading_line_world));

    // Extract calm (rest) and detail zones from the analyzer's rest_grid
    let mut compose_masks = Vec::new();
    let cols = base_report.overlay.rest_grid_cols as usize;
    let rows = base_report.overlay.rest_grid_rows as usize;
    if cols > 0 && rows > 0 {
        let mut calm_pts = Vec::new();
        let mut detail_pts = Vec::new();
        for ry in 0..rows {
            let cy = (ry as f64 + 0.5) / rows as f64 * 100.0;
            if cy < horizon_y {
                continue; // sky is not terrain mask
            }
            for rx in 0..cols {
                let cx = (rx as f64 + 0.5) / cols as f64 * 100.0;
                if base_report.overlay.rest_grid[ry * cols + rx] {
                    calm_pts.push([cx, cy]);
                } else {
                    detail_pts.push([cx, cy]);
                }
            }
        }
        let make_zone = |kind: &str, pts: &[[f64; 2]]| -> Option<ComposeZone> {
            if pts.is_empty() {
                return None;
            }
            let x0 = pts.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
            let y0 = pts.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
            let x1 = pts.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
            let y1 = pts.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
            let mid = [0.5 * (x0 + x1), 0.5 * (y0 + y1)];
            let dist_frac = ((100.0 - mid[1]) / (100.0 - horizon_y).max(10.0)).clamp(0.15, 0.9);
            let wp = unproject(mid, cam_dist * dist_frac);
            let rad = r1(extent_m * 0.08 * ((x1 - x0).hypot(y1 - y0) / 30.0).clamp(0.5, 2.5));
            Some(ComposeZone {
                kind: kind.to_owned(),
                screen_box: [r1(x0), r1(y0), r1(x1), r1(y1)],
                world_xy_center: [wp[0], wp[1]],
                world_radius_m: rad,
                mean_luma: r2(base_report.features.mid_share),
            })
        };
        if let Some(z) = make_zone("calm", &calm_pts) {
            compose_masks.push(z);
        }
        if let Some(z) = make_zone("detail", &detail_pts) {
            compose_masks.push(z);
        }
    }

    let (light_key, light_sky) = infer_lighting(
        &rgb,
        w as usize,
        h as usize,
        horizon_y,
        base_report.features.luma_range,
    );

    let focus_h = (sb[3] - sb[1]).clamp(16.0, 68.0);
    let camera_wishes = json!({
        "eye_z": r1(eye_z),
        "vfov": r1(vfov_deg),
        "round": 0.0,
        "want": {
            "focus": {
                "height": r1(focus_h),
                "x": focus_screen[0],
            },
            "horizon_y": horizon_y,
        }
    });

    // Optional visual verification overlay
    if let Some(ov_path) = overlay_out {
        let mut rep = base_report.clone();
        rep.overlay.skyline_screen = skyline_screen.clone();
        rep.overlay.leading_line_screen = leading_line_screen.clone();
        rep.overlay.horizon_y = Some(horizon_y);
        rep.overlay.subject_box = Some([
            (focus_screen[0] - 8.0).clamp(0.0, 100.0),
            (focus_screen[1] - 8.0).clamp(0.0, 100.0),
            (focus_screen[0] + 8.0).clamp(0.0, 100.0),
            (focus_screen[1] + 8.0).clamp(0.0, 100.0),
        ]);
        let ov_img = render_diagnostic_overlay(&rgb, w, h, &rep)?;
        if let Some(p) = ov_path.parent()
            && !p.as_os_str().is_empty()
        {
            let _ = std::fs::create_dir_all(p);
        }
        write_sheet_png(&ov_img, ov_path)?;
    }

    Ok(ExtractedComposition {
        schema: "rendom.compose_from_picture/1".into(),
        source_image: image_path.to_string_lossy().replace('\\', "/"),
        image_size: [w, h],
        extent_m,
        peak_height_m,
        horizon_y,
        focus_screen,
        focus_box_screen: [r1(sb[0]), r1(sb[1]), r1(sb[2]), r1(sb[3])],
        focus_world,
        focus_flag,
        skyline_screen,
        skyline_world,
        skyline_flag,
        leading_line_screen,
        leading_line_world,
        leading_line_flag,
        value_masses: ValueMassSummary {
            dark_share: r3(base_report.features.dark_share),
            mid_share: r3(base_report.features.mid_share),
            light_share: r3(base_report.features.light_share),
            luma_range: r3(base_report.features.luma_range),
            rest_share: r3(base_report.features.rest_share),
            fulcrum: [r1(base_report.features.balance_x), r1(base_report.features.balance_y)],
        },
        compose_masks,
        camera_plain,
        camera_wishes,
        light_key,
        light_sky,
    })
}
