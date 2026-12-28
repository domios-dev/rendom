//! Physically simulated watercolour engine (Curtis et al., SIGGRAPH 1997, "Computer-Generated Watercolor").
//!
//! Simulates shallow-water flow over a paper height/capacity field inside the wet mask:
//! - Capillary evaporation at pinned wet boundaries drives outward flow -> **dark drying edges**
//! - Paper-valley settling weighted by pigment granulation -> **granulation**
//! - Multi-pigment advection and diffusion in a shared wet puddle -> **wet-in-wet**
//! - Local clean-water pressure injection into semi-dry pigment -> **blooms / backruns**
//! - Optical Kubelka-Munk compositing across dried washes -> **luminous glazes**
//! - Thirsty bristle removal weighted by pigment staining -> **dry-brush lifting**
//!
//! Every step reads from immutable previous buffers and writes deterministically in row order,
//! guaranteeing bit-for-bit identical results for the same seed across CPU thread counts.

use crate::brush::{StrokePoint, build_natural_path};
use crate::canvas::{BlendMode, PaintCanvas};
use crate::colour::{PigmentOptical, lookup_named};
use crate::rng::Rng;
use rayon::prelude::*;

/// One pigment charge deposited into a wet watercolour puddle.
#[derive(Debug, Clone)]
pub struct WashCharge {
    /// Linear Rec.709 pigment colour.
    pub colour: [f32; 3],
    /// Optional named pigment for realistic granulation / staining / opacity lookup.
    pub pigment_name: Option<String>,
    /// Pigment granulation `[0, 1]` (higher settles more strongly into paper valleys).
    pub granulation: f32,
    /// Pigment staining `[0, 1]` (higher resists lifting & stays put).
    pub staining: f32,
    /// Optical opacity `[0.05, 0.95]` for Kubelka-Munk `(K, S)`.
    pub opacity: f32,
    /// Pigment concentration / load `[0, 2]`.
    pub amount: f32,
    /// Wetness `[0, 1]` (higher = longer flow, stronger dark rim, softer wet-in-wet).
    pub wet: f32,
    /// Brush width in pixels.
    pub size_px: f32,
    /// Control points in pixel space (either a stroke or a filled polygon/blob).
    pub points: Vec<StrokePoint>,
    /// If true, fills the interior of `points` as a wash puddle; otherwise paints along the stroke.
    pub fill_polygon: bool,
    /// If true, deposits clean water with zero pigment to create a radial backrun **bloom**!
    pub is_bloom: bool,
}

impl WashCharge {
    pub fn from_stroke(
        colour: [f32; 3],
        pigment_name: Option<&str>,
        size_px: f32,
        amount: f32,
        wet: f32,
        points: Vec<StrokePoint>,
    ) -> Self {
        let named = pigment_name.and_then(lookup_named);
        Self {
            colour,
            pigment_name: pigment_name.map(str::to_owned),
            granulation: named.map_or(0.55, |n| n.granulation),
            staining: named.map_or(0.50, |n| n.staining),
            opacity: named.map_or(0.35, |n| n.opacity),
            amount: amount.clamp(0.02, 2.0),
            wet: wet.clamp(0.05, 1.0),
            size_px: size_px.max(3.0),
            points,
            fill_polygon: false,
            is_bloom: false,
        }
    }

    pub fn from_polygon(
        colour: [f32; 3],
        pigment_name: Option<&str>,
        amount: f32,
        wet: f32,
        poly_pts: &[[f32; 2]],
    ) -> Self {
        let named = pigment_name.and_then(lookup_named);
        let points = poly_pts
            .iter()
            .map(|&[x, y]| StrokePoint { x, y, pressure: 1.0 })
            .collect();
        Self {
            colour,
            pigment_name: pigment_name.map(str::to_owned),
            granulation: named.map_or(0.58, |n| n.granulation),
            staining: named.map_or(0.48, |n| n.staining),
            opacity: named.map_or(0.32, |n| n.opacity),
            amount: amount.clamp(0.02, 2.0),
            wet: wet.clamp(0.05, 1.0),
            size_px: 16.0,
            points,
            fill_polygon: true,
            is_bloom: false,
        }
    }

    /// Creates a clean-water drop that pushes surrounding wet pigment outward into a cauliflower bloom.
    pub fn bloom(x: f32, y: f32, radius_px: f32, strength: f32) -> Self {
        Self {
            colour: [1.0, 1.0, 1.0],
            pigment_name: None,
            granulation: 0.0,
            staining: 0.0,
            opacity: 0.0,
            amount: strength.clamp(0.1, 1.5),
            wet: 1.0,
            size_px: radius_px * 2.0,
            points: vec![StrokePoint { x, y, pressure: 1.0 }],
            fill_polygon: false,
            is_bloom: true,
        }
    }
}

/// Runs a full deterministic Curtis-1997 shallow-water simulation for one or more wet-in-wet `charges`,
/// dries the pigments onto `layer_name` using optical Kubelka-Munk glazing, and updates roughness & cover.
pub fn simulate_wash(
    canvas: &mut PaintCanvas,
    layer_name: &str,
    charges: &[WashCharge],
    seed: u64,
    steps_override: Option<u32>,
) {
    if charges.is_empty() {
        return;
    }

    // 1. Compute tight padded bounding box across all charges in this wet wash.
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut max_rad = 12.0f32;
    let mut avg_wet = 0.0f32;

    for ch in charges {
        let r = ch.size_px * 0.65;
        max_rad = max_rad.max(r);
        avg_wet += ch.wet;
        for pt in &ch.points {
            min_x = min_x.min(pt.x - r);
            min_y = min_y.min(pt.y - r);
            max_x = max_x.max(pt.x + r);
            max_y = max_y.max(pt.y + r);
        }
    }
    avg_wet /= charges.len() as f32;

    if !min_x.is_finite() || !max_x.is_finite() {
        return;
    }

    let pad = (max_rad * 0.45 + 16.0).clamp(16.0, 96.0);
    let bx0 = ((min_x - pad).floor() as i32).clamp(0, canvas.width as i32 - 1) as u32;
    let by0 = ((min_y - pad).floor() as i32).clamp(0, canvas.height as i32 - 1) as u32;
    let bx1 = ((max_x + pad).ceil() as i32).clamp(0, canvas.width as i32 - 1) as u32;
    let by1 = ((max_y + pad).ceil() as i32).clamp(0, canvas.height as i32 - 1) as u32;
    let bw = (bx1 - bx0 + 1) as usize;
    let bh = (by1 - by0 + 1) as usize;
    if bw < 3 || bh < 3 {
        return;
    }

    // Choose simulation grid stride so huge 4K full-canvas washes stay fast while keeping
    // paper-tooth granulation and optical glazing at full native pixel resolution!
    let max_sim_dim = 560usize;
    let stride = ((bw.max(bh) + max_sim_dim - 1) / max_sim_dim).clamp(1, 4);
    let gw = (bw + stride - 1) / stride;
    let gh = (bh + stride - 1) / stride;
    let g_len = gw * gh;

    // 2. Sample local paper height & fluid capacity onto simulation grid.
    let mut h_paper = vec![0.5f32; g_len];
    let mut c_paper = vec![0.5f32; g_len];
    for gy in 0..gh {
        let py = (by0 as usize + gy * stride).min(canvas.height as usize - 1) as u32;
        for gx in 0..gw {
            let px = (bx0 as usize + gx * stride).min(canvas.width as usize - 1) as u32;
            let gi = gy * gw + gx;
            h_paper[gi] = canvas.paper.elevation_at(px, py);
            c_paper[gi] = canvas.paper.capacity_at(px, py);
        }
    }

    // 3. Rasterize initial wet mask `wet_mask`, per-pigment suspended concentration `g_pig`, and bloom pressure spikes.
    let mut wet_mask = vec![0.0f32; g_len];
    let mut pressure = vec![0.0f32; g_len];
    let mut vel_u = vec![0.0f32; g_len];
    let mut vel_v = vec![0.0f32; g_len];

    // Group non-bloom charges as distinct pigment species (so wet-in-wet mixes multiple real pigments!).
    let mut pigment_charges: Vec<&WashCharge> = Vec::new();
    let mut pigment_susp: Vec<Vec<f32>> = Vec::new();
    let mut pigment_dep: Vec<Vec<f32>> = Vec::new();
    let mut bloom_spikes = vec![0.0f32; g_len];

    let mut rng = Rng::new(seed);
    for ch in charges {
        let field = rasterize_charge_field(ch, bx0, by0, gw, gh, stride, &h_paper, &mut rng);
        if ch.is_bloom {
            for i in 0..g_len {
                if field[i] > 0.01 {
                    bloom_spikes[i] += field[i] * ch.amount;
                    wet_mask[i] = wet_mask[i].max((field[i] * 1.1).clamp(0.0, 1.0));
                }
            }
        } else {
            let mut susp = vec![0.0f32; g_len];
            for i in 0..g_len {
                let f = field[i];
                if f > 0.01 {
                    wet_mask[i] = wet_mask[i].max((f * 1.15).clamp(0.0, 1.0));
                    // Initial water pressure slightly higher where brush pressed harder.
                    pressure[i] += f * (0.28 + 0.32 * ch.wet);
                    // Initial pigment load slightly textured by paper capacity.
                    susp[i] = f * ch.amount * (0.78 + 0.34 * c_paper[i]);
                }
            }
            pigment_charges.push(ch);
            pigment_susp.push(susp);
            pigment_dep.push(vec![0.0f32; g_len]);
        }
    }

    if pigment_charges.is_empty() {
        return;
    }

    // 4. Identify capillary evaporation rim: multi-radius blur gives a natural 4-8px drying edge
    //    gradient where surface tension pins water and pulls pigment outward!
    let mut rim_evap = vec![0.0f32; g_len];
    let blurred_narrow = box_blur_2d(&wet_mask, gw, gh, 2);
    let blurred_wide = box_blur_2d(&wet_mask, gw, gh, 5);
    for i in 0..g_len {
        let m = wet_mask[i];
        if m > 0.05 {
            let edge_n = (m - blurred_narrow[i]).clamp(0.0, 1.0);
            let edge_w = (m - blurred_wide[i]).clamp(0.0, 1.0);
            rim_evap[i] = (edge_n * 2.4 + edge_w * 2.2).clamp(0.0, 1.0);
        }
    }

    // 5. Shallow-water fluid simulation + pigment advection + capillary edge darkening + granulation!
    let num_steps = steps_override.unwrap_or_else(|| (40.0 + 40.0 * avg_wet).round() as u32);
    let dt = 0.24f32;
    let viscosity = 0.07f32;
    let drag = 0.08f32;
    let slope_strength = 0.45f32;
    let edge_darken_pull = 0.72 + 0.58 * avg_wet;

    let mut next_u = vec![0.0f32; g_len];
    let mut next_v = vec![0.0f32; g_len];
    let mut next_p = vec![0.0f32; g_len];
    let mut next_s = vec![0.0f32; g_len];

    // Water saturation in paper pores (enables slow capillary backrun expansion into dry fringe).
    let mut saturation: Vec<f32> = wet_mask.iter().map(|&m| m * 0.65).collect();

    for step in 0..num_steps {
        let progress = step as f32 / num_steps.max(1) as f32;
        // Blooms trigger ~35% into drying so pigment has started settling and gets pushed into feathery rings!
        let bloom_active = progress >= 0.30 && progress <= 0.55;

        // 5a. Update velocity `(u, v)` from pressure gradient, paper slope, viscous diffusion & drag.
        next_u
            .par_chunks_mut(gw)
            .zip(next_v.par_chunks_mut(gw))
            .enumerate()
            .for_each(|(y, (nu_row, nv_row))| {
                if y == 0 || y + 1 >= gh {
                    nu_row.fill(0.0);
                    nv_row.fill(0.0);
                    return;
                }
                for x in 1..(gw - 1) {
                    let i = y * gw + x;
                    if wet_mask[i] < 0.08 {
                        nu_row[x] = 0.0;
                        nv_row[x] = 0.0;
                        continue;
                    }
                    let u = vel_u[i];
                    let v = vel_v[i];
                    // Pressure gradient (drives outward flow toward evaporating rim and out from blooms!).
                    let dpdx = 0.5 * (pressure[i + 1] - pressure[i - 1]);
                    let dpdy = 0.5 * (pressure[i + gw] - pressure[i - gw]);
                    // Paper slope pushes water into dimple valleys.
                    let dhdx = 0.5 * (h_paper[i + 1] - h_paper[i - 1]);
                    let dhdy = 0.5 * (h_paper[i + gw] - h_paper[i - gw]);
                    // Laplacian viscosity.
                    let lap_u = vel_u[i - 1] + vel_u[i + 1] + vel_u[i - gw] + vel_u[i + gw] - 4.0 * u;
                    let lap_v = vel_v[i - 1] + vel_v[i + 1] + vel_v[i - gw] + vel_v[i + gw] - 4.0 * v;

                    // Semi-Lagrangian velocity self-advection.
                    let sx = (x as f32 - u * dt).clamp(0.0, (gw - 1) as f32);
                    let sy = (y as f32 - v * dt).clamp(0.0, (gh - 1) as f32);
                    let u_adv = sample_grid_bilinear(&vel_u, gw, gh, sx, sy);
                    let v_adv = sample_grid_bilinear(&vel_v, gw, gh, sx, sy);

                    let mut u_new = u_adv + dt * (viscosity * lap_u - dpdx - slope_strength * dhdx - drag * u);
                    let mut v_new = v_adv + dt * (viscosity * lap_v - dpdy - slope_strength * dhdy - drag * v);

                    // Enforce pinned contact-line boundary condition (no flow out of wet mask).
                    if wet_mask[i + 1] < 0.08 && u_new > 0.0 {
                        u_new *= 0.15;
                    }
                    if wet_mask[i - 1] < 0.08 && u_new < 0.0 {
                        u_new *= 0.15;
                    }
                    if wet_mask[i + gw] < 0.08 && v_new > 0.0 {
                        v_new *= 0.15;
                    }
                    if wet_mask[i - gw] < 0.08 && v_new < 0.0 {
                        v_new *= 0.15;
                    }
                    nu_row[x] = u_new.clamp(-1.8, 1.8);
                    nv_row[x] = v_new.clamp(-1.8, 1.8);
                }
            });
        std::mem::swap(&mut vel_u, &mut next_u);
        std::mem::swap(&mut vel_v, &mut next_v);

        // 5b. Pressure relaxation + boundary evaporation sink (creates dark drying edges!) + bloom pulse.
        next_p.par_chunks_mut(gw).enumerate().for_each(|(y, np_row)| {
            if y == 0 || y + 1 >= gh {
                np_row.fill(0.0);
                return;
            }
            for x in 1..(gw - 1) {
                let i = y * gw + x;
                if wet_mask[i] < 0.08 {
                    np_row[x] = 0.0;
                    continue;
                }
                let div = 0.5 * ((vel_u[i + 1] - vel_u[i - 1]) + (vel_v[i + gw] - vel_v[i - gw]));
                let avg_p = 0.25 * (pressure[i - 1] + pressure[i + 1] + pressure[i - gw] + pressure[i + gw]);
                // Capillary evaporation lowers pressure at the pinned rim -> water + pigment flow outward!
                let rim_sink = rim_evap[i] * edge_darken_pull * (0.35 + 0.65 * progress);
                // Bloom water drop creates outward-pushing positive pressure spike!
                let bloom_push = if bloom_active {
                    bloom_spikes[i] * 1.45
                } else {
                    0.0
                };
                np_row[x] = ((pressure[i] * 0.68 + avg_p * 0.32) - 0.35 * div - 0.18 * rim_sink + 0.32 * bloom_push)
                    .clamp(-1.5, 2.5);
            }
        });
        std::mem::swap(&mut pressure, &mut next_p);

        // 5c. Advect, diffuse, and deposit/granulate each pigment species!
        for p_idx in 0..pigment_charges.len() {
            let ch = pigment_charges[p_idx];
            let gran = ch.granulation;
            let stain = ch.staining;
            let diff_rate = 0.075 * (0.45 + 0.55 * ch.wet);
            let susp = &pigment_susp[p_idx];
            let dep = &mut pigment_dep[p_idx];

            // Semi-Lagrangian advection + wet-in-wet diffusion.
            next_s.par_chunks_mut(gw).enumerate().for_each(|(y, ns_row)| {
                if y == 0 || y + 1 >= gh {
                    ns_row.fill(0.0);
                    return;
                }
                for x in 1..(gw - 1) {
                    let i = y * gw + x;
                    if wet_mask[i] < 0.05 {
                        ns_row[x] = 0.0;
                        continue;
                    }
                    let sx = (x as f32 - vel_u[i] * dt * 1.45).clamp(0.0, (gw - 1) as f32);
                    let sy = (y as f32 - vel_v[i] * dt * 1.45).clamp(0.0, (gh - 1) as f32);
                    let adv = sample_grid_bilinear(susp, gw, gh, sx, sy);
                    // Only diffuse with wet neighbours so pigment stays strictly inside the wet boundary.
                    let mut n_sum = 0.0f32;
                    let mut n_cnt = 0.0f32;
                    for ni in [i - 1, i + 1, i - gw, i + gw] {
                        if wet_mask[ni] >= 0.08 {
                            n_sum += susp[ni];
                            n_cnt += 1.0;
                        }
                    }
                    let diffused = if n_cnt > 0.0 {
                        adv + diff_rate * (n_sum / n_cnt - adv)
                    } else {
                        adv
                    };
                    // Rim pile-up conservation: pigment converging at boundary concentrates slightly!
                    let div = 0.5 * ((vel_u[i + 1] - vel_u[i - 1]) + (vel_v[i + gw] - vel_v[i - gw]));
                    let compress = (1.0 - div * dt * 0.85).clamp(0.75, 1.38);
                    // Bloom clean water dilutes pigment right inside the drop core while pushing it to the ring!
                    let dil = if bloom_active && bloom_spikes[i] > 0.05 {
                        (1.0 - bloom_spikes[i] * 0.14).clamp(0.55, 1.0)
                    } else {
                        1.0
                    };
                    ns_row[x] = (diffused * compress * dil).clamp(0.0, 4.5);
                }
            });
            std::mem::swap(&mut pigment_susp[p_idx], &mut next_s);

            // Pigment transfer between suspended water and paper valleys (Curtis Eq. 11: granulation!).
            let susp_mut = &mut pigment_susp[p_idx];
            susp_mut
                .par_chunks_mut(gw)
                .zip(dep.par_chunks_mut(gw))
                .enumerate()
                .for_each(|(y, (s_row, d_row))| {
                    for x in 0..gw {
                        let i = y * gw + x;
                        if wet_mask[i] < 0.05 {
                            continue;
                        }
                        let valley = 1.0 - h_paper[i];
                        // Settle faster in valleys when granulation is high, and along the drying rim!
                        let deposit_rate = (0.018 + 0.065 * progress)
                            * (1.0 - gran * 0.55 + gran * 1.45 * valley)
                            * (1.0 + rim_evap[i] * 1.15);
                        let delta_down = (s_row[x] * deposit_rate).min(s_row[x]);
                        // High-staining pigments resist re-lifting; peaks erode more easily than valleys.
                        let lift_rate = 0.012 * (1.0 - stain * 0.78) * (0.35 + 0.95 * h_paper[i]) * (1.0 - progress * 0.7);
                        let delta_up = (d_row[x] * lift_rate).min(d_row[x]);
                        s_row[x] = (s_row[x] - delta_down + delta_up).max(0.0);
                        d_row[x] = (d_row[x] + delta_down - delta_up).max(0.0);
                    }
                });
        }

        // 5d. Slow capillary wicking into porous cotton valleys (subtle irregular organic edge).
        if step % 6 == 0 && progress < 0.75 {
            for y in 1..(gh - 1) {
                for x in 1..(gw - 1) {
                    let i = y * gw + x;
                    if wet_mask[i] < 0.08 && c_paper[i] > 0.52 {
                        let max_n = wet_mask[i - 1]
                            .max(wet_mask[i + 1])
                            .max(wet_mask[i - gw])
                            .max(wet_mask[i + gw]);
                        if max_n > 0.55 {
                            saturation[i] = (saturation[i] + 0.08 * c_paper[i] * avg_wet).min(1.0);
                            if saturation[i] > 0.42 {
                                wet_mask[i] = wet_mask[i].max(0.35);
                            }
                        }
                    }
                }
            }
        }
    }

    // 6. Final drying: remaining suspended pigment settles with strong capillary rim concentration
    //    and paper-valley granulation (keeping interior luminous and translucent!).
    for p_idx in 0..pigment_charges.len() {
        let gran = pigment_charges[p_idx].granulation;
        for i in 0..g_len {
            let valley_bias = 1.0 - gran * 0.42 + gran * 0.84 * (1.0 - h_paper[i]);
            let rim_boost = 0.72 + rim_evap[i] * (1.35 + 1.15 * avg_wet);
            pigment_dep[p_idx][i] = (pigment_dep[p_idx][i] + pigment_susp[p_idx][i]) * valley_bias * rim_boost;
        }
    }

    // 7. Composite dried watercolour pigments onto `layer_name` at FULL native canvas resolution
    //    using optical Kubelka-Munk glazing + full-res paper valley granulation!
    let layer_idx = canvas.ensure_layer(layer_name);
    let is_dark_ground = (canvas.background[0] + canvas.background[1] + canvas.background[2]) < 0.45;
    let opticals: Vec<PigmentOptical> = pigment_charges
        .iter()
        .map(|ch| PigmentOptical::from_linear(ch.colour, ch.opacity, ch.granulation, ch.staining))
        .collect();
    let dry_rough = crate::brush::BrushKind::Watercolour.dry_roughness(avg_wet);

    // Pre-read existing optical reflectance on this layer (1.0 = bare paper) so repeated washes glaze!
    let under_rgb: Vec<[f32; 3]> = (0..bh)
        .into_par_iter()
        .flat_map(|ly| {
            let py = by0 + ly as u32;
            (0..bw)
                .map(|lx| {
                    let px = bx0 + lx as u32;
                    let li = (py as usize) * (canvas.width as usize) + (px as usize);
                    let layer = &canvas.layers[layer_idx];
                    if layer.alpha[li] > 0.01 && !is_dark_ground {
                        let a = layer.alpha[li];
                        let c = layer.colour[li];
                        [
                            c[0] * a + (1.0 - a),
                            c[1] * a + (1.0 - a),
                            c[2] * a + (1.0 - a),
                        ]
                    } else {
                        [1.0, 1.0, 1.0]
                    }
                })
                .collect::<Vec<_>>()
        })
        .collect();

    // Evaluate full-resolution glazed pixels in parallel, then write back deterministically.
    let results: Vec<(f32, [f32; 3], f32)> = (0..bh)
        .into_par_iter()
        .flat_map(|ly| {
            let py = by0 + ly as u32;
            let gy_f = (ly as f32) / (stride as f32);
            (0..bw)
                .map(|lx| {
                    let px = bx0 + lx as u32;
                    let gx_f = (lx as f32) / (stride as f32);
                    let m_val = sample_grid_bilinear(&wet_mask, gw, gh, gx_f, gy_f);
                    if m_val < 0.02 {
                        return (0.0, [0.0; 3], 0.0);
                    }
                    let fine_h = canvas.paper.elevation_at(px, py);
                    let fine_valley = 1.0 - fine_h;
                    let rim = sample_grid_bilinear(&rim_evap, gw, gh, gx_f, gy_f);

                    let base = under_rgb[ly * bw + lx];
                    let mut out_rgb = base;
                    let mut total_thick = 0.0f32;
                    let mut weighted_col = [0.0f32; 3];
                    for (p_idx, opt) in opticals.iter().enumerate() {
                        let raw_d = sample_grid_bilinear(&pigment_dep[p_idx], gw, gh, gx_f, gy_f);
                        if raw_d <= 1e-4 {
                            continue;
                        }
                        // Crisp full-resolution cold-press paper granulation right into every dimple!
                        let g = opt.granulation;
                        let gran_mod = (1.0 - g * 0.56 + g * 1.24 * fine_valley).clamp(0.18, 1.95);
                        // Capillary edge darkening: rim carries ~2.2x pigment concentration!
                        let rim_mod = 0.55 + rim * (1.35 + 1.05 * pigment_charges[p_idx].wet);
                        let thick = (raw_d * gran_mod * rim_mod * 0.72).clamp(0.0, 3.2);
                        out_rgb = opt.glaze_over(out_rgb, thick);
                        total_thick += thick;
                        for c in 0..3 {
                            weighted_col[c] += pigment_charges[p_idx].colour[c] * thick;
                        }
                    }
                    if total_thick <= 1e-4 {
                        return (0.0, [0.0; 3], 0.0);
                    }
                    let edge_a = ((m_val - 0.04) / 0.14).clamp(0.0, 1.0);
                    if is_dark_ground {
                        let optical_density = (1.0 - (-total_thick * 0.85).exp()).clamp(0.0, 0.94);
                        let inv = 1.0 / total_thick.max(1e-5);
                        let body = [
                            (weighted_col[0] * inv).clamp(0.0, 1.0),
                            (weighted_col[1] * inv).clamp(0.0, 1.0),
                            (weighted_col[2] * inv).clamp(0.0, 1.0),
                        ];
                        let a = (edge_a * optical_density).clamp(0.0, 0.94);
                        return (a, body, (edge_a * 0.85).max(a));
                    }
                    // Exact zero-clamping Glaze encoding:
                    // `max_abs = max(1 - out_rgb)` guarantees `col = 1 - (1 - out_rgb) / max_abs` lies strictly
                    // inside `[0, 1]`, and `Glaze(paper, col, alpha)` reproduces `paper * out_rgb` EXACTLY!
                    let max_abs = (1.0 - out_rgb[0])
                        .max(1.0 - out_rgb[1])
                        .max(1.0 - out_rgb[2])
                        .clamp(0.0, 0.98);
                    let alpha = (edge_a * max_abs).clamp(0.0, 0.98);
                    if alpha <= 1e-4 || max_abs <= 1e-4 {
                        return (0.0, [0.0; 3], 0.0);
                    }
                    let col = [
                        (1.0 - (1.0 - out_rgb[0]) / max_abs).clamp(0.0, 1.0),
                        (1.0 - (1.0 - out_rgb[1]) / max_abs).clamp(0.0, 1.0),
                        (1.0 - (1.0 - out_rgb[2]) / max_abs).clamp(0.0, 1.0),
                    ];
                    (alpha, col, (edge_a * 0.85).max(alpha))
                })
                .collect::<Vec<_>>()
        })
        .collect();

    // Apply onto layer; set Glaze blend mode if this is a fresh watercolour layer so overlapping layers glaze!
    let layer = &mut canvas.layers[layer_idx];
    if layer.blend == BlendMode::Over && layer.name.contains("wash") {
        layer.blend = BlendMode::Glaze;
    }
    for ly in 0..bh {
        let py = by0 + ly as u32;
        for lx in 0..bw {
            let (alpha, rgb, cov) = results[ly * bw + lx];
            if alpha <= 1e-4 {
                continue;
            }
            let px = bx0 + lx as u32;
            let i = layer.idx(px, py);
            let mask = layer.mask.as_ref().map_or(1.0, |m| m[i]);
            let a = (alpha * mask).clamp(0.0, 1.0);
            let c = (cov * mask).clamp(0.0, 1.0);
            if a <= 1e-5 {
                continue;
            }
            // Write optically glazed colour cleanly.
            layer.colour[i] = rgb;
            layer.alpha[i] = a.max(layer.alpha[i]);
            layer.cover[i] = c.max(layer.cover[i]).max(layer.alpha[i]);
            layer.roughness[i] = dry_rough;
        }
    }
}

/// Simulates dry/damp-brush watercolour **lifting**: a thirsty bristle brush removes settled pigment
/// back toward clean paper along its path, leaving realistic bristle lift lines and slight pushed edges.
pub fn lift_wash(
    canvas: &mut PaintCanvas,
    layer_name: &str,
    pts: &[[f32; 2]],
    size_px: f32,
    amount: f32,
    staining_resistance: f32,
    seed: u64,
) {
    let path = build_natural_path(pts, 0.9);
    if path.is_empty() {
        return;
    }
    let layer_idx = canvas.ensure_layer(layer_name);
    let mut rng = Rng::new(seed);
    let rad = (size_px * 0.5).max(2.0);
    let w = canvas.width as i32;
    let h = canvas.height as i32;
    let lift_eff = (amount * (1.0 - staining_resistance.clamp(0.0, 0.85) * 0.65)).clamp(0.05, 0.95);

    // Dense samples along path.
    for seg in 0..path.len().saturating_sub(1) {
        let a = path[seg];
        let b = path[seg + 1];
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let len = (dx * dx + dy * dy).sqrt();
        let steps = ((len / (rad * 0.25).max(1.0)).ceil() as usize).max(1);
        let (tx, ty) = if len > 1e-4 { (dx / len, dy / len) } else { (1.0, 0.0) };
        let (nx, ny) = (-ty, tx);

        for s in 0..=steps {
            let t = s as f32 / steps as f32;
            let cx = a.x + dx * t;
            let cy = a.y + dy * t;
            let p = a.pressure + (b.pressure - a.pressure) * t;
            let r_here = rad * (0.55 + 0.45 * p);
            let r_ceil = (r_here * 1.25).ceil() as i32;
            let x0 = (cx.round() as i32 - r_ceil).max(0);
            let x1 = (cx.round() as i32 + r_ceil).min(w - 1);
            let y0 = (cy.round() as i32 - r_ceil).max(0);
            let y1 = (cy.round() as i32 + r_ceil).min(h - 1);

            for py in y0..=y1 {
                let ddy = py as f32 - cy;
                for px in x0..=x1 {
                    let ddx = px as f32 - cx;
                    let across = (ddx * nx + ddy * ny) / r_here.max(1.0);
                    let along = (ddx * tx + ddy * ty) / (r_here * 0.8).max(1.0);
                    let r2 = across * across + along * along;
                    if r2 >= 1.25 {
                        continue;
                    }
                    let paper_h = canvas.paper.elevation_at(px as u32, py as u32);
                    // Peaks lift cleanly first; deepest cotton valleys hold a whisper of pigment!
                    let valley_cling = 0.55 + 0.45 * paper_h;
                    let bristle_streak = 0.72 + 0.28 * (across * 14.0 + rng.signed() * 0.2).sin().abs();
                    if r2 < 0.88 {
                        let fall = (1.0 - r2 / 0.88).powf(0.65);
                        let lift = (fall * valley_cling * bristle_streak * lift_eff * 0.28).clamp(0.0, 0.75);
                        canvas.layers[layer_idx].erase(px as u32, py as u32, lift);
                    } else {
                        // Tiny damp rim darkening right beside the lifted path where water pushed pigment slightly.
                        let idx = canvas.layers[layer_idx].idx(px as u32, py as u32);
                        let cur_a = canvas.layers[layer_idx].alpha[idx];
                        if cur_a > 0.05 {
                            canvas.layers[layer_idx].alpha[idx] = (cur_a * 1.015).min(0.96);
                        }
                    }
                }
            }
        }
    }
}

/// Rasterizes a charge (either a stroke path or a filled organic puddle polygon) onto the simulation grid.
fn rasterize_charge_field(
    ch: &WashCharge,
    bx0: u32,
    by0: u32,
    gw: usize,
    gh: usize,
    stride: usize,
    h_paper: &[f32],
    rng: &mut Rng,
) -> Vec<f32> {
    let mut field = vec![0.0f32; gw * gh];
    if ch.points.is_empty() {
        return field;
    }

    let inv_stride = 1.0 / stride as f32;
    let wobble_seed = rng.next_u64();

    if ch.fill_polygon && ch.points.len() >= 3 {
        // Scanline point-in-polygon with organically wobbled wet hand-painted border!
        let poly: Vec<(f32, f32)> = ch
            .points
            .iter()
            .map(|p| ((p.x - bx0 as f32) * inv_stride, (p.y - by0 as f32) * inv_stride))
            .collect();
        let wobble_amp = ((gw.min(gh) as f32) * 0.045).clamp(2.5, 14.0);
        for gy in 0..gh {
            let y = gy as f32 + 0.5;
            for gx in 0..gw {
                let x = gx as f32 + 0.5;
                let wx = x + (crate::rng::fbm_2d(x * 0.045, y * 0.045, 3, wobble_seed) - 0.5) * wobble_amp * 2.0;
                let wy = y + (crate::rng::fbm_2d(x * 0.045 + 11.3, y * 0.045 - 7.1, 3, wobble_seed ^ 0x5555) - 0.5) * wobble_amp * 2.0;
                if point_in_poly(wx, wy, &poly) {
                    let jitter = (crate::rng::fbm_2d(x * 0.08, y * 0.08, 2, wobble_seed) - 0.5) * 0.25;
                    let gi = gy * gw + gx;
                    field[gi] = (0.82 + jitter + 0.18 * (1.0 - h_paper[gi])).clamp(0.25, 1.0);
                }
            }
        }
        return field;
    }

    // Stroke path: Catmull-Rom smooth curve so watercolour strokes bend gracefully with zero sharp corners!
    let rad_grid = (ch.size_px * 0.5 * inv_stride).max(1.5);
    let n = ch.points.len();
    if n == 1 {
        let cx = (ch.points[0].x - bx0 as f32) * inv_stride;
        let cy = (ch.points[0].y - by0 as f32) * inv_stride;
        splat_wet_disc(&mut field, gw, gh, cx, cy, rad_grid, ch.points[0].pressure, h_paper, wobble_seed);
        return field;
    }
    for seg in 0..(n - 1) {
        let p0 = ch.points[seg.saturating_sub(1)];
        let p1 = ch.points[seg];
        let p2 = ch.points[seg + 1];
        let p3 = ch.points[(seg + 2).min(n - 1)];
        let dist = (((p2.x - p1.x).powi(2) + (p2.y - p1.y).powi(2)).sqrt()) * inv_stride;
        let steps = ((dist / (rad_grid * 0.25).max(0.75)).ceil() as usize).max(4);
        for s in 0..=steps {
            let t = s as f32 / steps as f32;
            let t2 = t * t;
            let t3 = t2 * t;
            let cr = |a: f32, b: f32, c: f32, d: f32| {
                0.5 * ((2.0 * b) + (-a + c) * t + (2.0 * a - 5.0 * b + 4.0 * c - d) * t2 + (-a + 3.0 * b - 3.0 * c + d) * t3)
            };
            let cx = (cr(p0.x, p1.x, p2.x, p3.x) - bx0 as f32) * inv_stride;
            let cy = (cr(p0.y, p1.y, p2.y, p3.y) - by0 as f32) * inv_stride;
            let p = cr(p0.pressure, p1.pressure, p2.pressure, p3.pressure).clamp(0.05, 1.0);
            let r = rad_grid * (0.48 + 0.52 * p.powf(0.8));
            splat_wet_disc(&mut field, gw, gh, cx, cy, r, p, h_paper, wobble_seed);
        }
    }
    field
}

fn splat_wet_disc(
    field: &mut [f32],
    gw: usize,
    gh: usize,
    cx: f32,
    cy: f32,
    rad: f32,
    pressure: f32,
    h_paper: &[f32],
    seed: u64,
) {
    let r_ceil = (rad * 1.25).ceil() as i32 + 1;
    let x0 = (cx.floor() as i32 - r_ceil).max(0) as usize;
    let x1 = (cx.ceil() as i32 + r_ceil).min(gw as i32 - 1).max(0) as usize;
    let y0 = (cy.floor() as i32 - r_ceil).max(0) as usize;
    let y1 = (cy.ceil() as i32 + r_ceil).min(gh as i32 - 1).max(0) as usize;
    for y in y0..=y1 {
        let dy = y as f32 - cy;
        for x in x0..=x1 {
            let dx = x as f32 - cx;
            // Subtle irregular brush edge wobble so puddle borders look organic, never a geometric pipe.
            let n = crate::rng::fbm_2d(x as f32 * 0.14, y as f32 * 0.14, 2, seed) - 0.5;
            let eff_r = rad * (1.0 + n * 0.28);
            let d = (dx * dx + dy * dy).sqrt() / eff_r.max(0.75);
            if d >= 1.0 {
                continue;
            }
            let gi = y * gw + x;
            let val = ((1.0 - d * d).powf(0.45) * (0.65 + 0.35 * pressure) * (0.85 + 0.30 * (1.0 - h_paper[gi])))
                .clamp(0.0, 1.0);
            if val > field[gi] {
                field[gi] = val;
            }
        }
    }
}

fn point_in_poly(x: f32, y: f32, poly: &[(f32, f32)]) -> bool {
    let mut inside = false;
    let n = poly.len();
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = poly[i];
        let (xj, yj) = poly[j];
        let intersect = ((yi > y) != (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi + 1e-8) + xi);
        if intersect {
            inside = !inside;
        }
        j = i;
    }
    inside
}

#[inline]
fn sample_grid_bilinear(grid: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
    let cx = x.clamp(0.0, (w - 1) as f32);
    let cy = y.clamp(0.0, (h - 1) as f32);
    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = cx - x0 as f32;
    let fy = cy - y0 as f32;
    let v00 = grid[y0 * w + x0];
    let v10 = grid[y0 * w + x1];
    let v01 = grid[y1 * w + x0];
    let v11 = grid[y1 * w + x1];
    let top = v00 + (v10 - v00) * fx;
    let bot = v01 + (v11 - v01) * fx;
    top + (bot - top) * fy
}

fn box_blur_2d(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    let mut tmp = vec![0.0f32; w * h];
    let mut dst = vec![0.0f32; w * h];
    let r = radius as i32;
    for y in 0..h {
        for x in 0..w {
            let mut sum = 0.0f32;
            let mut cnt = 0.0f32;
            for dx in -r..=r {
                let nx = x as i32 + dx;
                if nx >= 0 && nx < w as i32 {
                    sum += src[y * w + nx as usize];
                    cnt += 1.0;
                }
            }
            tmp[y * w + x] = sum / cnt.max(1.0);
        }
    }
    for y in 0..h {
        for x in 0..w {
            let mut sum = 0.0f32;
            let mut cnt = 0.0f32;
            for dy in -r..=r {
                let ny = y as i32 + dy;
                if ny >= 0 && ny < h as i32 {
                    sum += tmp[ny as usize * w + x];
                    cnt += 1.0;
                }
            }
            dst[y * w + x] = sum / cnt.max(1.0);
        }
    }
    dst
}
