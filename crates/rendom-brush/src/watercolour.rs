//! Physically simulated watercolour engine (Curtis et al., SIGGRAPH 1997, "Computer-Generated Watercolor").
//!
//! Simulates shallow-water flow over a cotton-paper elevation & porosity field:
//! - Variable-width pointed round brush (pointed/blotted entry, pressure belly, pooled bead or dry-break end)
//! - Mixed wet-in-wet fibrous fingering & crisp lost-and-found dry capillary edges in one wash
//! - Paper-height & pigment-load coupled granulation (clean bare paper, rich velvety layered darks)
//! - Organic cauliflower back-runs (viscous fingering when clean water pushes semi-dry pigment)
//! - Kubelka-Munk optical glazing & organic dry-brush / scratch-out lifting (no comb artifacts)
//!
//! Deterministic row-order updates guarantee bit-for-bit identical results for the same seed.

use crate::brush::{StrokePoint, build_natural_path};
use crate::canvas::{BlendMode, PaintCanvas};
use crate::colour::lookup_named;
use crate::pigment::{
    SpectralPigment, km_wet_mix_over, linear_rgb_to_spectrum, resolve_spectral,
    spectrum_to_linear_rgb,
};
use crate::rng::{Rng, fbm_2d};
use rayon::prelude::*;

/// One pigment charge or clean-water bloom deposited into a wet watercolour puddle.
#[derive(Debug, Clone)]
pub struct WashCharge {
    pub colour: [f32; 3],
    pub pigment_name: Option<String>,
    pub granulation: f32,
    pub staining: f32,
    pub opacity: f32,
    pub amount: f32,
    pub wet: f32,
    pub size_px: f32,
    pub points: Vec<StrokePoint>,
    pub fill_polygon: bool,
    pub is_bloom: bool,
    /// Optional explicit plane mask `(width, height, values in [0, 1])` for 3D scene wash planes.
    pub plane_mask: Option<(u32, u32, Vec<f32>)>,
    /// Optional directional wash flow `(vx, vy)` for brush-dragged plane washes.
    pub flow_dir: [f32; 2],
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
            granulation: named.map_or(0.42, |n| n.granulation),
            staining: named.map_or(0.50, |n| n.staining),
            opacity: named.map_or(0.28, |n| n.opacity),
            amount: amount.clamp(0.02, 2.5),
            wet: wet.clamp(0.05, 1.0),
            size_px: size_px.max(3.0),
            points,
            fill_polygon: false,
            is_bloom: false,
            plane_mask: None,
            flow_dir: [0.0, 0.0],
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
            .map(|&[x, y]| StrokePoint::new(x, y, 1.0))
            .collect();
        Self {
            colour,
            pigment_name: pigment_name.map(str::to_owned),
            granulation: named.map_or(0.45, |n| n.granulation),
            staining: named.map_or(0.48, |n| n.staining),
            opacity: named.map_or(0.26, |n| n.opacity),
            amount: amount.clamp(0.02, 2.5),
            wet: wet.clamp(0.05, 1.0),
            size_px: 16.0,
            points,
            fill_polygon: true,
            is_bloom: false,
            plane_mask: None,
            flow_dir: [0.14, 0.22],
        }
    }

    /// Creates a wash charge from an arbitrary 3D/2D plane mask `(width, height, weights in 0..1)`
    /// with directional brush-drag flow `(flow_x, flow_y)`.
    pub fn from_mask(
        colour: [f32; 3],
        pigment_name: Option<&str>,
        amount: f32,
        wet: f32,
        width: u32,
        height: u32,
        mask: Vec<f32>,
        flow_dir: [f32; 2],
    ) -> Self {
        let named = pigment_name.and_then(lookup_named);
        Self {
            colour,
            pigment_name: pigment_name.map(str::to_owned),
            granulation: named.map_or(0.46, |n| n.granulation),
            staining: named.map_or(0.46, |n| n.staining),
            opacity: named.map_or(0.26, |n| n.opacity),
            amount: amount.clamp(0.02, 2.8),
            wet: wet.clamp(0.05, 1.0),
            size_px: 24.0,
            points: Vec::new(),
            fill_polygon: false,
            is_bloom: false,
            plane_mask: Some((width, height, mask)),
            flow_dir,
        }
    }

    /// Overrides pigment granulation `[0, 1]` (set `0.0` for silky non-granulating sumi ink washes).
    pub fn with_granulation(mut self, g: f32) -> Self {
        self.granulation = g.clamp(0.0, 1.0);
        self
    }

    pub fn bloom(x: f32, y: f32, radius_px: f32, strength: f32) -> Self {
        Self {
            colour: [1.0, 1.0, 1.0],
            pigment_name: None,
            granulation: 0.0,
            staining: 0.0,
            opacity: 0.0,
            amount: strength.clamp(0.1, 2.0),
            wet: 1.0,
            size_px: radius_px * 2.0,
            points: vec![StrokePoint::new(x, y, 1.0)],
            fill_polygon: false,
            is_bloom: true,
            plane_mask: None,
            flow_dir: [0.0, 0.0],
        }
    }
}

/// Runs a deterministic Curtis-1997 shallow-water simulation for one or more wet-in-wet `charges`,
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

    // 1. Compute generous padded bounding box so soft washes & glows NEVER clip to a square box!
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut max_rad = 16.0f32;
    let mut avg_wet = 0.0f32;

    for ch in charges {
        let r = ch.size_px * 0.85;
        max_rad = max_rad.max(r);
        avg_wet += ch.wet;
        if let Some((mw, mh, ref mvals)) = ch.plane_mask {
            let mwu = mw as usize;
            let mhu = mh as usize;
            for my in 0..mhu {
                let row = my * mwu;
                for mx in 0..mwu {
                    if mvals[row + mx] > 0.015 {
                        min_x = min_x.min(mx as f32);
                        min_y = min_y.min(my as f32);
                        max_x = max_x.max(mx as f32);
                        max_y = max_y.max(my as f32);
                    }
                }
            }
        }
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

    let pad = (max_rad * 1.10 + 32.0).clamp(28.0, 260.0);
    let bx0 = ((min_x - pad).floor() as i32).clamp(0, canvas.width as i32 - 1) as u32;
    let by0 = ((min_y - pad).floor() as i32).clamp(0, canvas.height as i32 - 1) as u32;
    let bx1 = ((max_x + pad).ceil() as i32).clamp(0, canvas.width as i32 - 1) as u32;
    let by1 = ((max_y + pad).ceil() as i32).clamp(0, canvas.height as i32 - 1) as u32;
    let bw = (bx1 - bx0 + 1) as usize;
    let bh = (by1 - by0 + 1) as usize;
    if bw < 4 || bh < 4 {
        return;
    }

    let max_sim_dim = 500usize;
    let stride = ((bw.max(bh) + max_sim_dim - 1) / max_sim_dim).clamp(1, 4);
    let gw = (bw + stride - 1) / stride;
    let gh = (bh + stride - 1) / stride;
    let g_len = gw * gh;

    // 2. Sample broad paper buckle + local cotton-rag elevation & porosity onto simulation grid.
    let mut h_paper = vec![0.5f32; g_len];
    let mut c_paper = vec![0.5f32; g_len];
    let mut fib_dir = vec![[1.0f32, 0.0]; g_len];
    for gy in 0..gh {
        let py = (by0 as usize + gy * stride).min(canvas.height as usize - 1) as u32;
        for gx in 0..gw {
            let px = (bx0 as usize + gx * stride).min(canvas.width as usize - 1) as u32;
            let gi = gy * gw + gx;
            let buckle = fbm_2d(px as f32 * 0.004, py as f32 * 0.004, 3, seed ^ 0x1A2B);
            let local_h = canvas.paper.elevation_at(px, py);
            h_paper[gi] = (buckle * 0.58 + local_h * 0.42).clamp(0.0, 1.0);
            c_paper[gi] = (0.22 + 0.78 * (1.0 - h_paper[gi])).clamp(0.08, 0.99);
            fib_dir[gi] = canvas.paper.fibre[(py as usize) * (canvas.width as usize) + (px as usize)];
        }
    }

    // 3. Rasterize initial wet mask with organic pointed-brush profile, dry-break tail, & directional flow!
    let mut wet_mask = vec![0.0f32; g_len];
    let mut pressure = vec![0.0f32; g_len];
    let mut vel_u = vec![0.0f32; g_len];
    let mut vel_v = vec![0.0f32; g_len];

    let mut pigment_charges: Vec<&WashCharge> = Vec::new();
    let mut pigment_susp: Vec<Vec<f32>> = Vec::new();
    let mut pigment_dep: Vec<Vec<f32>> = Vec::new();
    let mut bloom_specs: Vec<(f32, f32, f32, f32, u64)> = Vec::new();

    let mut rng = Rng::new(seed);
    let non_bloom_count = charges.iter().filter(|c| !c.is_bloom).count();
    let is_multi_wet = non_bloom_count > 1;

    for ch in charges {
        if ch.is_bloom {
            if let Some(pt) = ch.points.first() {
                let gx = (pt.x - bx0 as f32) / stride as f32;
                let gy = (pt.y - by0 as f32) / stride as f32;
                let gr = (ch.size_px * 0.5 / stride as f32).max(4.0);
                bloom_specs.push((gx, gy, gr, ch.amount, rng.next_u64()));
            }
            continue;
        }
        let (field, u_init, v_init, bead_weight) =
            rasterize_organic_brush(ch, bx0, by0, gw, gh, stride, &h_paper, &mut rng);

        let mut susp = vec![0.0f32; g_len];
        for i in 0..g_len {
            let f = field[i];
            if f > 0.008 {
                wet_mask[i] = wet_mask[i].max((f * 1.12).clamp(0.0, 1.0));
                pressure[i] += f * (0.22 + 0.36 * ch.wet);
                vel_u[i] += u_init[i] * f * (0.48 + 0.45 * ch.wet);
                vel_v[i] += v_init[i] * f * (0.48 + 0.45 * ch.wet);
                let gx = (i % gw) as f32;
                let gy = (i / gw) as f32;
                let drift = 0.70 + 0.50 * fbm_2d(gx * 0.022, gy * 0.022, 3, seed ^ (pigment_charges.len() as u64 * 97));
                susp[i] = f * ch.amount * drift * bead_weight[i];
            }
        }
        pigment_charges.push(ch);
        pigment_susp.push(susp);
        pigment_dep.push(vec![0.0f32; g_len]);
    }

    if pigment_charges.is_empty() {
        return;
    }

    // 4. Crisp capillary evaporation rim directly from local 3x3 wet-to-dry contact gradient
    //    (ZERO box/Gaussian blur anywhere in the watercolour chain!).
    let mut rim_evap = vec![0.0f32; g_len];
    for gy in 0..gh {
        let ym = gy.saturating_sub(1);
        let yp = (gy + 1).min(gh - 1);
        for gx in 0..gw {
            let i = gy * gw + gx;
            let m = wet_mask[i];
            if m > 0.08 {
                let xm = gx.saturating_sub(1);
                let xp = (gx + 1).min(gw - 1);
                let mut min_n = m;
                let mut dry_count = 0.0f32;
                for ny in [ym, gy, yp] {
                    for nx in [xm, gx, xp] {
                        let nm = wet_mask[ny * gw + nx];
                        if nm < min_n {
                            min_n = nm;
                        }
                        if nm < 0.08 {
                            dry_count += 1.0;
                        }
                    }
                }
                let step_drop = (m - min_n).max(0.0);
                // Subtle organic 3-5px capillary evaporation rim ONLY where wet meets truly dry paper
                // (never a harsh 1px black comic-book outline!).
                let xm2 = gx.saturating_sub(2);
                let xp2 = (gx + 2).min(gw - 1);
                let ym2 = gy.saturating_sub(2);
                let yp2 = (gy + 2).min(gh - 1);
                let xm4 = gx.saturating_sub(4);
                let xp4 = (gx + 4).min(gw - 1);
                let ym4 = gy.saturating_sub(4);
                let yp4 = (gy + 4).min(gh - 1);
                let ring2 = wet_mask[gy * gw + xm2]
                    .min(wet_mask[gy * gw + xp2])
                    .min(wet_mask[ym2 * gw + gx])
                    .min(wet_mask[yp2 * gw + gx]);
                let ring4 = wet_mask[gy * gw + xm4]
                    .min(wet_mask[gy * gw + xp4])
                    .min(wet_mask[ym4 * gw + gx])
                    .min(wet_mask[yp4 * gw + gx]);
                let edge_raw = (step_drop * 0.45 + (m - ring2).max(0.0) * 0.55 + (m - ring4).max(0.0) * 0.42
                    + (dry_count / 8.0) * 0.18)
                    .clamp(0.0, 1.0);
                let dryness = fbm_2d(gx as f32 * 0.045 + 5.1, gy as f32 * 0.045 - 3.7, 3, seed ^ 0xE1E1);
                let edge_mod = ((dryness - 0.34) / 0.44).clamp(0.0, 1.0).powf(1.35);
                rim_evap[i] = edge_raw * edge_mod;
            }
        }
    }

    // 5. Shallow-water fluid simulation with unequal-weight pigment transport (heavy mineral settles fast;
    //    light staining pigment runs in irregular capillary fingers into wetter paper — zero Gaussian blur!).
    let base_steps = if is_multi_wet { 46 } else { 32 };
    let num_steps = steps_override
        .unwrap_or_else(|| (base_steps as f32 * (0.70 + 0.45 * avg_wet)).round() as u32)
        .min(64);
    let dt = 0.24f32;
    let viscosity = 0.06f32;
    let drag = 0.075f32;
    let slope_strength = 0.44f32;
    let edge_pull = 0.40 + 0.30 * avg_wet;

    let mut next_u = vec![0.0f32; g_len];
    let mut next_v = vec![0.0f32; g_len];
    let mut next_p = vec![0.0f32; g_len];
    let mut next_s = vec![0.0f32; g_len];

    // Precompute organic cauliflower back-run fields.
    let mut bloom_core = vec![0.0f32; g_len];
    let mut bloom_ridge = vec![0.0f32; g_len];
    for &(bcx, bcy, brad, bstr, bseed) in &bloom_specs {
        for gy in 0..gh {
            let dy = gy as f32 - bcy;
            for gx in 0..gw {
                let dx = gx as f32 - bcx;
                let dist = (dx * dx + dy * dy).sqrt();
                if dist > brad * 2.0 {
                    continue;
                }
                let ang = dy.atan2(dx);
                let n_macro = fbm_2d(gx as f32 * 0.042 + 3.1, gy as f32 * 0.042 - 1.9, 3, bseed);
                let n_micro = fbm_2d(gx as f32 * 0.14 - 7.3, gy as f32 * 0.14 + 4.7, 3, bseed ^ 0x4444);
                let asym = 0.12 * (ang * 2.0 + (bseed % 17) as f32).sin()
                    + 0.08 * (ang * 3.0 - (bseed % 23) as f32).cos();
                let lobe = asym + (n_macro - 0.5) * 0.62 + (n_micro - 0.5) * 0.24 + (c_paper[gy * gw + gx] - 0.5) * 0.18;
                let eff_r = (brad * (0.86 + lobe)).max(2.0);
                let norm_r = dist / eff_r;
                let gi = gy * gw + gx;
                if norm_r < 0.96 {
                    let streak = 0.80 + 0.20 * fbm_2d(gx as f32 * 0.11, gy as f32 * 0.11, 2, bseed ^ 0x1234);
                    let wash_out = ((0.96 - norm_r) / 0.22).clamp(0.0, 1.0) * bstr * streak;
                    bloom_core[gi] = bloom_core[gi].max(wash_out.clamp(0.0, 0.86));
                }
                let ring = (-(norm_r - 0.99).powi(2) / 0.0038).exp() * bstr * 0.72;
                if ring > 0.02 {
                    let feather = 0.40 + 0.60 * fbm_2d(gx as f32 * 0.16, gy as f32 * 0.16, 2, bseed ^ 0x7777);
                    bloom_ridge[gi] = (bloom_ridge[gi] + ring * feather).clamp(0.0, 1.35);
                }
            }
        }
    }

    for step in 0..num_steps {
        let progress = step as f32 / num_steps.max(1) as f32;

        // 5a. Shallow-water velocity update (clamped boundary indexing -> zero edge artifacts!).
        next_u
            .par_chunks_mut(gw)
            .zip(next_v.par_chunks_mut(gw))
            .enumerate()
            .for_each(|(y, (nu_row, nv_row))| {
                let ym = y.saturating_sub(1);
                let yp = (y + 1).min(gh - 1);
                for x in 0..gw {
                    let i = y * gw + x;
                    if wet_mask[i] < 0.06 {
                        nu_row[x] = 0.0;
                        nv_row[x] = 0.0;
                        continue;
                    }
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(gw - 1);
                    let il = y * gw + xm;
                    let ir = y * gw + xp;
                    let iu = ym * gw + x;
                    let id = yp * gw + x;

                    let u = vel_u[i];
                    let v = vel_v[i];
                    let dpdx = 0.5 * (pressure[ir] - pressure[il]);
                    let dpdy = 0.5 * (pressure[id] - pressure[iu]);
                    let dhdx = 0.5 * (h_paper[ir] - h_paper[il]);
                    let dhdy = 0.5 * (h_paper[id] - h_paper[iu]);
                    let lap_u = vel_u[il] + vel_u[ir] + vel_u[iu] + vel_u[id] - 4.0 * u;
                    let lap_v = vel_v[il] + vel_v[ir] + vel_v[iu] + vel_v[id] - 4.0 * v;

                    let sx = (x as f32 - u * dt).clamp(0.0, (gw - 1) as f32);
                    let sy = (y as f32 - v * dt).clamp(0.0, (gh - 1) as f32);
                    let u_adv = sample_grid_bilinear(&vel_u, gw, gh, sx, sy);
                    let v_adv = sample_grid_bilinear(&vel_v, gw, gh, sx, sy);

                    let mut u_new = u_adv + dt * (viscosity * lap_u - dpdx - slope_strength * dhdx - drag * u);
                    let mut v_new = v_adv + dt * (viscosity * lap_v - dpdy - slope_strength * dhdy - drag * v);

                    // Pinned contact-line boundary condition only against interior dry paper (never canvas frame!).
                    if x + 1 < gw && wet_mask[ir] < 0.06 && u_new > 0.0 {
                        u_new *= 0.12;
                    }
                    if x > 0 && wet_mask[il] < 0.06 && u_new < 0.0 {
                        u_new *= 0.12;
                    }
                    if y + 1 < gh && wet_mask[id] < 0.06 && v_new > 0.0 {
                        v_new *= 0.12;
                    }
                    if y > 0 && wet_mask[iu] < 0.06 && v_new < 0.0 {
                        v_new *= 0.12;
                    }
                    nu_row[x] = u_new.clamp(-1.8, 1.8);
                    nv_row[x] = v_new.clamp(-1.8, 1.8);
                }
            });
        std::mem::swap(&mut vel_u, &mut next_u);
        std::mem::swap(&mut vel_v, &mut next_v);

        // 5b. Pressure relaxation + uneven capillary rim sink.
        next_p.par_chunks_mut(gw).enumerate().for_each(|(y, np_row)| {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(gh - 1);
            for x in 0..gw {
                let i = y * gw + x;
                if wet_mask[i] < 0.06 {
                    np_row[x] = 0.0;
                    continue;
                }
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(gw - 1);
                let il = y * gw + xm;
                let ir = y * gw + xp;
                let iu = ym * gw + x;
                let id = yp * gw + x;
                let div = 0.5 * ((vel_u[ir] - vel_u[il]) + (vel_v[id] - vel_v[iu]));
                let avg_p = 0.25 * (pressure[il] + pressure[ir] + pressure[iu] + pressure[id]);
                let rim_sink = rim_evap[i] * edge_pull * (0.25 + 0.75 * progress);
                np_row[x] = ((pressure[i] * 0.65 + avg_p * 0.35) - 0.32 * div - 0.14 * rim_sink).clamp(-1.2, 1.8);
            }
        });
        std::mem::swap(&mut pressure, &mut next_p);

        // 5c. Unequal-weight pigment transport: heavy mineral pigments settle fast in hollows;
        //     light staining pigments flow farther along high-capacity capillary fingers!
        for p_idx in 0..pigment_charges.len() {
            let ch = pigment_charges[p_idx];
            let gran = ch.granulation;
            let stain = ch.staining;
            let mobility = (1.15 - gran * 0.85).clamp(0.22, 1.15);
            let weight = (0.35 + gran * 0.95).clamp(0.35, 1.30);
            let adv_mult = (0.65 + 1.15 * mobility) * (0.45 + 0.55 * ch.wet);
            let diff_rate = (0.14 * mobility * ch.wet).clamp(0.018, 0.14);
            let susp = &pigment_susp[p_idx];
            let dep = &mut pigment_dep[p_idx];

            next_s.par_chunks_mut(gw).enumerate().for_each(|(y, ns_row)| {
                let ym = y.saturating_sub(1);
                let yp = (y + 1).min(gh - 1);
                for x in 0..gw {
                    let i = y * gw + x;
                    if wet_mask[i] < 0.04 {
                        ns_row[x] = 0.0;
                        continue;
                    }
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(gw - 1);
                    let il = y * gw + xm;
                    let ir = y * gw + xp;
                    let iu = ym * gw + x;
                    let id = yp * gw + x;

                    let sx = (x as f32 - vel_u[i] * dt * adv_mult).clamp(0.0, (gw - 1) as f32);
                    let sy = (y as f32 - vel_v[i] * dt * adv_mult).clamp(0.0, (gh - 1) as f32);
                    let adv = sample_grid_bilinear(susp, gw, gh, sx, sy);

                    // Strict capillary-channel fingering: only transport along wet, high-porosity paper valleys
                    // aligned with local cellulose fibres (never uniform Gaussian blur!).
                    let fd = fib_dir[i];
                    let mut n_sum = 0.0f32;
                    let mut n_w = 0.0f32;
                    let neighs = [
                        (il, -1.0f32, 0.0f32, 1.0f32),
                        (ir, 1.0, 0.0, 1.0),
                        (iu, 0.0, -1.0, 1.0),
                        (id, 0.0, 1.0, 1.0),
                        (ym * gw + xm, -0.707, -0.707, 0.50),
                        (ym * gw + xp, 0.707, -0.707, 0.50),
                        (yp * gw + xm, -0.707, 0.707, 0.50),
                        (yp * gw + xp, 0.707, 0.707, 0.50),
                    ];
                    for (ni, dx_n, dy_n, base_w) in neighs {
                        if wet_mask[ni] >= 0.10 {
                            let align = (dx_n * fd[0] + dy_n * fd[1]).abs();
                            let pore = ((c_paper[ni] - 0.25) / 0.75).clamp(0.0, 1.0).powf(1.8);
                            let w_eff = base_w * (0.06 + 1.55 * pore) * (0.35 + 1.15 * align);
                            n_sum += susp[ni] * w_eff;
                            n_w += w_eff;
                        }
                    }
                    let diffused = if n_w > 0.0 {
                        adv + diff_rate * (n_sum / n_w - adv)
                    } else {
                        adv
                    };
                    let div = 0.5 * ((vel_u[ir] - vel_u[il]) + (vel_v[id] - vel_v[iu]));
                    let compress = (1.0 - div * dt * 0.62).clamp(0.80, 1.28);
                    ns_row[x] = (diffused * compress).clamp(0.0, 4.5);
                }
            });
            std::mem::swap(&mut pigment_susp[p_idx], &mut next_s);

            let susp_mut = &mut pigment_susp[p_idx];
            susp_mut
                .par_chunks_mut(gw)
                .zip(dep.par_chunks_mut(gw))
                .enumerate()
                .for_each(|(y, (s_row, d_row))| {
                    for x in 0..gw {
                        let i = y * gw + x;
                        if wet_mask[i] < 0.04 {
                            continue;
                        }
                        let valley = 1.0 - h_paper[i];
                        let deposit_rate = (0.016 + 0.055 * progress)
                            * weight
                            * (0.55 + gran * 1.15 * valley)
                            * (1.0 + rim_evap[i] * 0.75);
                        let delta_down = (s_row[x] * deposit_rate).min(s_row[x]);
                        let lift_rate = 0.012 * mobility * (1.0 - stain * 0.78) * (1.0 - progress * 0.75);
                        let delta_up = (d_row[x] * lift_rate).min(d_row[x]);
                        s_row[x] = (s_row[x] - delta_down + delta_up).max(0.0);
                        d_row[x] = (d_row[x] + delta_down - delta_up).max(0.0);
                    }
                });
        }
    }

    // 6. Final drying: settle remaining pigment, apply cauliflower blooms, and uneven rim boost.
    for p_idx in 0..pigment_charges.len() {
        for i in 0..g_len {
            let mut total = pigment_dep[p_idx][i] + pigment_susp[p_idx][i];
            if bloom_core[i] > 0.01 {
                total *= (1.0 - bloom_core[i] * 0.78).max(0.10);
            }
            if bloom_ridge[i] > 0.01 && wet_mask[i] > 0.06 {
                total *= 1.0 + bloom_ridge[i] * 1.15;
            }
            let rim_boost = 1.0 + rim_evap[i] * (0.28 + 0.34 * avg_wet);
            pigment_dep[p_idx][i] = total * rim_boost;
        }
    }

    // 7. Full-resolution 7-band spectral Kubelka-Munk wet mixing & optical glazing
    //    with paper-height & pigment-load coupled granulation!
    let layer_idx = canvas.ensure_layer(layer_name);
    let is_dark_ground = (canvas.background[0] + canvas.background[1] + canvas.background[2]) < 0.45;
    let spectral_pigs: Vec<SpectralPigment> = pigment_charges
        .iter()
        .map(|ch| {
            resolve_spectral(
                ch.pigment_name.as_deref(),
                ch.colour,
                ch.opacity,
                ch.granulation,
                ch.staining,
            )
        })
        .collect();
    let dry_rough = crate::brush::BrushKind::Watercolour.dry_roughness(avg_wet);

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

    let _ = canvas.width;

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
                    if m_val < 0.015 {
                        return (0.0, [0.0; 3], 0.0);
                    }

                    // Multi-scale real-scan paper tooth: combine fine 1px cotton specks with softer 2-3px
                    // paper-fibre dimples so granulation feels like real cotton rag instead of 1px salt!
                    let h_fine = canvas.paper.elevation_at(px, py);
                    let h_med = 0.25
                        * (canvas.paper.elevation_at(px.saturating_sub(1), py)
                            + canvas.paper.elevation_at((px + 1).min(canvas.width - 1), py)
                            + canvas.paper.elevation_at(px, py.saturating_sub(1))
                            + canvas.paper.elevation_at(px, (py + 1).min(canvas.height - 1)));
                    let paper_h = (h_fine * 0.52 + h_med * 0.48).clamp(0.0, 1.0);
                    let valley = (1.0 - paper_h).clamp(0.0, 1.0);

                    let rim = sample_grid_bilinear(&rim_evap, gw, gh, gx_f, gy_f);

                    // Collect all wet pigments present at this pixel for true Duncan-1940 spectral KM wet mixing!
                    // Keep dark multi-pigment washes softly velvety (low-contrast light+dark specks, NEVER harsh
                    // white salt on black!) while pale luminous washes show crisp warm cotton tooth!
                    let mut pixel_raw_sum = 0.0f32;
                    for p_idx in 0..spectral_pigs.len() {
                        pixel_raw_sum += sample_grid_bilinear(&pigment_dep[p_idx], gw, gh, gx_f, gy_f);
                    }
                    let thin_boost = 1.0 + 0.52 * (-pixel_raw_sum * 1.45).exp();
                    let dark_damp = (0.95 / (1.0 + (pixel_raw_sum - 0.50).max(0.0) * 1.95)).clamp(0.18, 0.95);

                    let mut mix_terms: Vec<(SpectralPigment, f32)> = Vec::with_capacity(spectral_pigs.len());
                    let mut total_thick = 0.0f32;
                    let mut weighted_col = [0.0f32; 3];
                    for (p_idx, &pig) in spectral_pigs.iter().enumerate() {
                        let raw_d = sample_grid_bilinear(&pigment_dep[p_idx], gw, gh, gx_f, gy_f);
                        if raw_d <= 1e-4 {
                            continue;
                        }
                        let ch_wet = pigment_charges[p_idx].wet;
                        let load_coupling = (raw_d / (raw_d + 0.20)).clamp(0.0, 1.0);
                        let g = pig.granulation * load_coupling;
                        // Wetness-driven paper-height selectivity (optical speck mixing!):
                        // - Wet wash (`wet >= 0.65`) pools in cotton hollows (`paper_h < 0.55`), leaving peaks airy.
                        // - Drier broken wash (`wet < 0.55`) skims over cotton peaks (`paper_h > 0.44`), skipping
                        //   deep hollows so earlier layers' hues shine up beside the new layer as fine specks!
                        let dry_skim = ((0.58 - ch_wet) / 0.42).clamp(0.0, 1.0);
                        let wet_pool = ((ch_wet - 0.48) / 0.44).clamp(0.0, 1.0);
                        // Smooth cotton-tooth peak catch so drier layers catch raised 3-5px cotton peaks
                        // while wet hollows keep earlier hues shining through (optical speck mixing!).
                        let peak_catch = if dry_skim > 0.01 {
                            let hit = ((paper_h - (0.30 + 0.20 * dry_skim)) / 0.34).clamp(0.0, 1.0);
                            let smooth_hit = hit * hit * (3.0 - 2.0 * hit);
                            (1.0 - dry_skim * 0.92) + dry_skim * smooth_hit * 1.55
                        } else {
                            1.0
                        };
                        // Tactile cotton-pit pooling ONLY for granulating pigments (non-granulating sumi ink washes
                        // with `granulation <= 0.05` stay silky smooth with crisp pooled edges & zero TV noise!).
                        let paper_bonus = if pig.granulation > 0.05 {
                            if canvas.paper.kind == crate::paper::PaperKind::Rough {
                                0.32 * load_coupling * pig.granulation.min(1.0)
                            } else {
                                0.14 * load_coupling * pig.granulation.min(1.0)
                            }
                        } else {
                            0.0
                        };
                        let eff_gran = (g + paper_bonus).min(1.0);
                        let pit_bias = (0.50 - paper_h) * 2.85;
                        let gran_mod = (1.0 + eff_gran * dark_damp * thin_boost * (0.48 + 0.52 * wet_pool) * pit_bias)
                            .clamp(0.32, 2.55);
                        let rim_mod = 0.90 + rim * (0.24 + 0.24 * ch_wet);
                        let thick = (raw_d * gran_mod * peak_catch * rim_mod * 0.56).clamp(0.0, 4.5);
                        if thick <= 1e-4 {
                            continue;
                        }
                        mix_terms.push((pig, thick));
                        total_thick += thick;
                        for c in 0..3 {
                            weighted_col[c] += pigment_charges[p_idx].colour[c] * thick;
                        }
                    }
                    if total_thick <= 1e-4 {
                        return (0.0, [0.0; 3], 0.0);
                    }
                    let base_spec = linear_rgb_to_spectrum(under_rgb[ly * bw + lx]);
                    let out_spec = km_wet_mix_over(&mix_terms, base_spec);
                    let out_rgb = spectrum_to_linear_rgb(out_spec);
                    // Organic tooth-broken wash border (breaks naturally across cotton specks — zero ink outline!).
                    let soft_width = (0.14 - 0.07 * rim).clamp(0.04, 0.16);
                    let tooth_edge = (valley - 0.5) * 0.16;
                    let edge_a = ((m_val + tooth_edge - 0.06) / soft_width).clamp(0.0, 1.0);
                    let edge_smooth = edge_a * edge_a * (3.0 - 2.0 * edge_a);

                    if is_dark_ground {
                        let optical_density = (1.0 - (-total_thick * 0.80).exp()).clamp(0.0, 0.92);
                        let inv = 1.0 / total_thick.max(1e-5);
                        let body = [
                            (weighted_col[0] * inv).clamp(0.0, 1.0),
                            (weighted_col[1] * inv).clamp(0.0, 1.0),
                            (weighted_col[2] * inv).clamp(0.0, 1.0),
                        ];
                        let a = (edge_smooth * optical_density).clamp(0.0, 0.92);
                        return (a, body, (edge_smooth * 0.85).max(a));
                    }

                    let max_abs = (1.0 - out_rgb[0])
                        .max(1.0 - out_rgb[1])
                        .max(1.0 - out_rgb[2])
                        .clamp(0.0, 0.985);
                    let alpha = (edge_smooth * max_abs).clamp(0.0, 0.985);
                    if alpha <= 1e-4 || max_abs <= 1e-4 {
                        return (0.0, [0.0; 3], 0.0);
                    }
                    let col = [
                        (1.0 - (1.0 - out_rgb[0]) / max_abs).clamp(0.0, 1.0),
                        (1.0 - (1.0 - out_rgb[1]) / max_abs).clamp(0.0, 1.0),
                        (1.0 - (1.0 - out_rgb[2]) / max_abs).clamp(0.0, 1.0),
                    ];
                    (alpha, col, (edge_smooth * 0.85).max(alpha))
                })
                .collect::<Vec<_>>()
        })
        .collect();

    let layer = &mut canvas.layers[layer_idx];
    if layer.blend == BlendMode::Over && !is_dark_ground {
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
            layer.colour[i] = rgb;
            layer.alpha[i] = a.max(layer.alpha[i]);
            layer.cover[i] = c.max(layer.cover[i]).max(layer.alpha[i]);
            layer.roughness[i] = dry_rough;
        }
    }
}

/// Simulates thirsty dry-brush lifting OR fine knife/fingernail scratching out of dark pigment
/// back toward luminous paper (completely organic cotton-tooth variation — zero comb lines!).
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
    let rad = (size_px * 0.5).max(1.2);
    let w = canvas.width as i32;
    let h = canvas.height as i32;
    let lift_eff = (amount * (1.0 - staining_resistance.clamp(0.0, 0.85) * 0.58)).clamp(0.08, 0.98);
    let is_fine_scratch = size_px < 10.0;

    for seg in 0..path.len().saturating_sub(1) {
        let a = path[seg];
        let b = path[seg + 1];
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let len = (dx * dx + dy * dy).sqrt();
        let steps = ((len / (rad * 0.25).max(0.75)).ceil() as usize).max(1);
        let (tx, ty) = if len > 1e-4 { (dx / len, dy / len) } else { (1.0, 0.0) };
        let (nx, ny) = (-ty, tx);

        for s in 0..=steps {
            let t = s as f32 / steps as f32;
            // Subtle organic hand-tremor so fine knife scratches never look like rigid ruler lines!
            let jitter = if is_fine_scratch {
                (fbm_2d(t * 9.0, seg as f32 * 3.7, 2, seed) - 0.5) * 4.5
            } else {
                0.0
            };
            let cx = a.x + dx * t + nx * jitter;
            let cy = a.y + dy * t + ny * jitter;
            let p = a.pressure + (b.pressure - a.pressure) * t;
            let r_here = (rad * (0.45 + 0.55 * p)).max(0.9);
            let r_ceil = (r_here * 1.35).ceil() as i32 + 1;
            let x0 = (cx.round() as i32 - r_ceil).max(0);
            let x1 = (cx.round() as i32 + r_ceil).min(w - 1);
            let y0 = (cy.round() as i32 - r_ceil).max(0);
            let y1 = (cy.round() as i32 + r_ceil).min(h - 1);

            for py in y0..=y1 {
                let ddy = py as f32 - cy;
                for px in x0..=x1 {
                    let ddx = px as f32 - cx;
                    let across = (ddx * nx + ddy * ny) / r_here.max(0.8);
                    let along = (ddx * tx + ddy * ty) / (r_here * 0.85).max(0.8);
                    let r2 = across * across + along * along;
                    if r2 >= 1.30 {
                        continue;
                    }
                    let paper_h = canvas.paper.elevation_at(px as u32, py as u32);
                    // Organic cotton-paper tooth variation instead of periodic sine comb lines!
                    let organic = 0.58 + 0.64 * fbm_2d(px as f32 * 0.09, py as f32 * 0.09, 2, seed);
                    let tooth_lift = if is_fine_scratch {
                        // Knife/nail scratch grazes ONLY raised paper peaks and skips deep dark pits -> natural dashed grain!
                        (((paper_h - 0.34) / 0.42).clamp(0.0, 1.0) * organic).clamp(0.0, 1.0)
                    } else {
                        (0.45 + 0.55 * paper_h) * organic
                    };
                    if r2 < 0.95 && tooth_lift > 0.02 {
                        let fall = (1.0 - r2 / 0.95).powf(if is_fine_scratch { 0.85 } else { 1.15 });
                        let lift = (fall * tooth_lift * lift_eff * if is_fine_scratch { 0.22 } else { 0.28 })
                            .clamp(0.0, 0.72);
                        canvas.layers[layer_idx].erase(px as u32, py as u32, lift);
                    }
                }
            }
        }
    }
}

/// Rasterizes a loaded pointed round watercolour brush:
/// - Pointed or gently blotted entry, organic pressure swell, tapered bead or dry-break end
/// - Organic wet-front contour warped by paper elevation (never a constant-width felt-pen tube!)
fn rasterize_organic_brush(
    ch: &WashCharge,
    bx0: u32,
    by0: u32,
    gw: usize,
    gh: usize,
    stride: usize,
    h_paper: &[f32],
    rng: &mut Rng,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let g_len = gw * gh;
    let mut field = vec![0.0f32; g_len];
    let mut u_init = vec![0.0f32; g_len];
    let mut v_init = vec![0.0f32; g_len];
    let mut bead_w = vec![1.0f32; g_len];

    let inv_stride = 1.0 / stride as f32;
    let wobble_seed = rng.next_u64();

    if let Some((mw, mh, ref mvals)) = ch.plane_mask {
        let mwu = mw as usize;
        let mhu = mh as usize;
        let fx_base = ch.flow_dir[0];
        let fy_base = ch.flow_dir[1];
        for gy in 0..gh {
            let py = by0 as f32 + gy as f32 * stride as f32;
            for gx in 0..gw {
                let px = bx0 as f32 + gx as f32 * stride as f32;
                let gi = gy * gw + gx;
                // Subtle organic wet-edge paper-tooth & fibre warp so plane washes feel hand-brushed!
                let tooth_jit = (h_paper[gi] - 0.5) * (1.8 + 2.4 * ch.wet);
                let wx = (px + (fbm_2d(px * 0.025, py * 0.025, 2, wobble_seed) - 0.5) * 4.5 + tooth_jit)
                    .clamp(0.0, (mwu - 1) as f32);
                let wy = (py + (fbm_2d(px * 0.025 + 11.3, py * 0.025 - 6.7, 2, wobble_seed ^ 0x5555) - 0.5) * 4.5 + tooth_jit)
                    .clamp(0.0, (mhu - 1) as f32);
                let m = sample_grid_bilinear(mvals, mwu, mhu, wx, wy);
                if m > 0.015 {
                    field[gi] = m.clamp(0.0, 1.0);
                    u_init[gi] = fx_base;
                    v_init[gi] = fy_base;
                    // Subtle uneven brush-load pooling along flow direction (more pigment gathered at wash belly/end)
                    let streak = 0.78 + 0.44 * fbm_2d(px * 0.004, py * 0.022, 3, wobble_seed ^ 0x9933);
                    bead_w[gi] = streak;
                }
            }
        }
        return (field, u_init, v_init, bead_w);
    }

    if ch.points.is_empty() {
        return (field, u_init, v_init, bead_w);
    }

    if ch.fill_polygon && ch.points.len() >= 3 {
        let poly: Vec<(f32, f32)> = ch
            .points
            .iter()
            .map(|p| ((p.x - bx0 as f32) * inv_stride, (p.y - by0 as f32) * inv_stride))
            .collect();
        let wobble_amp = ((gw.min(gh) as f32) * 0.012).clamp(1.0, 4.5);
        for gy in 0..gh {
            let y = gy as f32 + 0.5;
            let yn = y / gh.max(1) as f32;
            for gx in 0..gw {
                let x = gx as f32 + 0.5;
                let xn = x / gw.max(1) as f32;
                let gi = gy * gw + gx;
                let tooth_jit = (h_paper[gi] - 0.5) * 2.2;
                let wx = x + (fbm_2d(x * 0.06, y * 0.06, 2, wobble_seed) - 0.5) * wobble_amp * 2.0 + tooth_jit;
                let wy = y + (fbm_2d(x * 0.06 + 13.7, y * 0.06 - 8.3, 2, wobble_seed ^ 0x5555) - 0.5) * wobble_amp * 2.0 + tooth_jit;
                if point_in_poly(wx, wy, &poly) {
                    field[gi] = 0.88;
                    u_init[gi] = 0.14;
                    v_init[gi] = 0.22;
                    bead_w[gi] = 0.62 + 0.58 * (0.45 * xn + 0.55 * yn);
                }
            }
        }
        return (field, u_init, v_init, bead_w);
    }

    let rad_grid = (ch.size_px * 0.52 * inv_stride).max(2.0);
    let n = ch.points.len();
    if n == 1 {
        let cx = (ch.points[0].x - bx0 as f32) * inv_stride;
        let cy = (ch.points[0].y - by0 as f32) * inv_stride;
        splat_pointed_wet(
            &mut field, &mut u_init, &mut v_init, &mut bead_w,
            gw, gh, cx, cy, rad_grid, 1.0, 1.0, 0.0, 1.0, 0.0, h_paper, wobble_seed,
        );
        return (field, u_init, v_init, bead_w);
    }

    let mut samples: Vec<(f32, f32, f32)> = Vec::new();
    for seg in 0..(n - 1) {
        let p0 = ch.points[seg.saturating_sub(1)];
        let p1 = ch.points[seg];
        let p2 = ch.points[seg + 1];
        let p3 = ch.points[(seg + 2).min(n - 1)];
        let dist = (((p2.x - p1.x).powi(2) + (p2.y - p1.y).powi(2)).sqrt()) * inv_stride;
        let steps = ((dist / (rad_grid * 0.20).max(0.75)).ceil() as usize).max(4);
        for s in 0..steps {
            let t = s as f32 / steps as f32;
            let t2 = t * t;
            let t3 = t2 * t;
            let cr = |a: f32, b: f32, c: f32, d: f32| {
                0.5 * ((2.0 * b) + (-a + c) * t + (2.0 * a - 5.0 * b + 4.0 * c - d) * t2 + (-a + 3.0 * b - 3.0 * c + d) * t3)
            };
            let cx = (cr(p0.x, p1.x, p2.x, p3.x) - bx0 as f32) * inv_stride;
            let cy = (cr(p0.y, p1.y, p2.y, p3.y) - by0 as f32) * inv_stride;
            let p = cr(p0.pressure, p1.pressure, p2.pressure, p3.pressure).clamp(0.06, 1.0);
            samples.push((cx, cy, p));
        }
    }
    let last = ch.points[n - 1];
    samples.push((
        (last.x - bx0 as f32) * inv_stride,
        (last.y - by0 as f32) * inv_stride,
        last.pressure.clamp(0.06, 1.0),
    ));

    let total_s = samples.len().max(2) as f32;
    for (idx, &(cx, cy, p)) in samples.iter().enumerate() {
        let prev = samples[idx.saturating_sub(1)];
        let next = samples[(idx + 1).min(samples.len() - 1)];
        let dx = next.0 - prev.0;
        let dy = next.1 - prev.1;
        let dl = (dx * dx + dy * dy).sqrt().max(1e-4);
        let tx = dx / dl;
        let ty = dy / dl;
        let frac = idx as f32 / (total_s - 1.0);

        // Loaded round sable brush profile:
        // Pointed entry (`0.22..0.95`), breathing pressure swell along curves, tapered release or pooled end bead!
        let entry_taper = ((frac / 0.14).clamp(0.0, 1.0)).powf(0.65);
        let exit_taper = (((1.0 - frac) / 0.24).clamp(0.0, 1.0)).powf(0.60);
        let hand_swell = 0.78 + 0.34 * (frac * std::f32::consts::PI * 1.45 + 0.4).sin().abs();
        let width_scale = (0.18 + 0.88 * entry_taper * (0.28 + 0.72 * exit_taper) * hand_swell * p.powf(0.75))
            .clamp(0.16, 1.35);

        // Dry-break skip on the tail of less-wet strokes (like real sable dragging over rough tooth!).
        let dry_break = ((frac - 0.68) / 0.32).clamp(0.0, 1.0) * (1.0 - ch.wet * 0.78);
        // Pigment pools naturally into a soft bead toward the pause/end of wet strokes!
        let end_bead = 0.74 + 0.62 * frac.powf(2.0) * ch.wet;
        let r = rad_grid * width_scale;
        splat_pointed_wet(
            &mut field,
            &mut u_init,
            &mut v_init,
            &mut bead_w,
            gw,
            gh,
            cx,
            cy,
            r,
            p,
            tx,
            ty,
            end_bead,
            dry_break,
            h_paper,
            wobble_seed,
        );
    }

    (field, u_init, v_init, bead_w)
}

#[allow(clippy::too_many_arguments)]
fn splat_pointed_wet(
    field: &mut [f32],
    u_init: &mut [f32],
    v_init: &mut [f32],
    bead_w: &mut [f32],
    gw: usize,
    gh: usize,
    cx: f32,
    cy: f32,
    rad: f32,
    pressure: f32,
    tx: f32,
    ty: f32,
    end_bead: f32,
    dry_break: f32,
    h_paper: &[f32],
    seed: u64,
) {
    let r_ceil = (rad * 1.45).ceil() as i32 + 2;
    let x0 = (cx.floor() as i32 - r_ceil).max(0) as usize;
    let x1 = (cx.ceil() as i32 + r_ceil).min(gw as i32 - 1).max(0) as usize;
    let y0 = (cy.floor() as i32 - r_ceil).max(0) as usize;
    let y1 = (cy.ceil() as i32 + r_ceil).min(gh as i32 - 1).max(0) as usize;
    let nx = -ty;
    let ny = tx;

    for y in y0..=y1 {
        let dy = y as f32 - cy;
        for x in x0..=x1 {
            let dx = x as f32 - cx;
            // Pointed elliptical sable-belly footprint (elongated along stroke, never a uniform felt-pen circle!).
            let along = (dx * tx + dy * ty) / (rad * 1.18).max(0.75);
            let across = (dx * nx + dy * ny) / (rad * 0.88).max(0.75);
            let gi = y * gw + x;
            // Paper elevation & organic fluid-front wobble warp the wet edge naturally!
            let n_edge = (fbm_2d(x as f32 * 0.055, y as f32 * 0.055, 3, seed) - 0.5) * 0.36
                + (0.5 - h_paper[gi]) * 0.24;
            let d = (along * along + across * across).sqrt() / (1.0 + n_edge).max(0.45);
            if d >= 1.0 {
                continue;
            }
            // Dry-break skips valleys on the tail of drier strokes!
            let dry_gate = if dry_break > 0.05 {
                ((h_paper[gi] - dry_break * 0.72) / 0.26).clamp(0.0, 1.0)
            } else {
                1.0
            };
            if dry_gate <= 0.02 {
                continue;
            }
            let val = ((1.0 - d * d).powf(0.45) * (0.68 + 0.32 * pressure) * dry_gate).clamp(0.0, 1.0);
            if val > field[gi] {
                field[gi] = val;
                u_init[gi] = tx;
                v_init[gi] = ty;
                bead_w[gi] = end_bead;
            } else if end_bead > bead_w[gi] && val > 0.30 {
                bead_w[gi] = bead_w[gi] * 0.5 + end_bead * 0.5;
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
