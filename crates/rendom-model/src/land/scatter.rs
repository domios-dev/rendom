//! Mask-driven clumped scatter on a procedural landscape (`Build::Copies` tables).
//!
//! Uses a deterministic Neyman-Scott / Thomas cluster process weighted by terrain masks
//! (slope, height, wetness, wind side) so stones, grass tufts, and dry bushes form natural
//! clumps lying flush on the ground and tilted to the local slope.

use crate::land::height::DualHeightField;
use crate::land::spec::{LandSpec, ScatterSpec};
use rendom_core::math::{Turn, Vec3, cross, dot, normalize, turn_after, turn_around};
use rendom_core::{Column, Error, Table};

/// Deterministic SplitMix64 PRNG for scatter placement.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 32) as u32
    }

    #[inline]
    fn f32(&mut self) -> f32 {
        (self.next_u32() as f32) * (1.0 / 4_294_967_296.0)
    }

    /// Approximate standard normal via Box-Muller.
    #[inline]
    fn gaussian(&mut self) -> [f32; 2] {
        let u1 = self.f32().max(1e-6);
        let u2 = self.f32() * std::f32::consts::TAU;
        let r = (-2.0 * u1.ln()).sqrt();
        [r * u2.cos(), r * u2.sin()]
    }
}

/// Computes a unit quaternion rotating local `+Z` towards `target_normal` by `align` in `[0, 1]`,
/// composed with a random yaw around `+Z`.
fn slope_aligned_turn(normal: Vec3, align: f32, yaw_rad: f32) -> Turn {
    let a = align.clamp(0.0, 1.0);
    let blended = normalize([
        normal[0] * a,
        normal[1] * a,
        normal[2] * a + (1.0 - a),
    ]);
    let up = [0.0f32, 0.0, 1.0];
    let c = dot(up, blended).clamp(-1.0, 1.0);
    let tilt = if c > 0.9999 {
        [0.0, 0.0, 0.0, 1.0]
    } else if c < -0.9999 {
        turn_around([1.0, 0.0, 0.0], std::f32::consts::PI)
    } else {
        let axis = normalize(cross(up, blended));
        turn_around(axis, c.acos())
    };
    let spin = turn_around(up, yaw_rad);
    turn_after(tilt, spin)
}

/// Evaluates whether a world point `(x, y)` passes the scatter layer's mask gates.
fn mask_weight(hf: &DualHeightField, scatter: &ScatterSpec, x: f32, y: f32) -> f32 {
    let eps = hf.sample_eps(x, y);
    let n = hf.normal_at(x, y, eps);
    let slope_deg = n[2].clamp(0.0, 1.0).acos().to_degrees();
    if slope_deg < scatter.slope_range[0] || slope_deg > scatter.slope_range[1] {
        return 0.0;
    }
    let [_, h_m, wet_m, wind_m] = hf.masks_at(x, y, eps);
    if h_m < scatter.height_range[0] || h_m > scatter.height_range[1] {
        return 0.0;
    }
    if wet_m < scatter.wetness_range[0] || wet_m > scatter.wetness_range[1] {
        return 0.0;
    }
    if wind_m < scatter.wind_range[0] || wind_m > scatter.wind_range[1] {
        return 0.0;
    }
    // Soft preference away from hard range boundaries.
    let slope_mid = 0.5 * (scatter.slope_range[0] + scatter.slope_range[1]);
    let slope_half = (0.5 * (scatter.slope_range[1] - scatter.slope_range[0])).max(1.0);
    let s_w = (1.0 - 0.35 * ((slope_deg - slope_mid).abs() / slope_half)).clamp(0.25, 1.0);
    s_w
}

/// Generated scatter table ready to write as `.rtab` for `Build::Copies`.
pub struct ScatterOutput {
    pub name: String,
    pub models: Vec<String>,
    pub table: Table,
    pub count: usize,
    pub clumps_placed: usize,
    pub bounds: [Vec3; 2],
}

/// Generates one clumped, mask-weighted scatter [`Table`] for `Build::Copies`.
pub fn generate_scatter(
    spec: &LandSpec,
    hf: &DualHeightField,
    scatter: &ScatterSpec,
) -> Result<ScatterOutput, Error> {
    let bounds = scatter.bounds.unwrap_or_else(|| spec.world_bounds());
    let bw = (bounds[2] - bounds[0]).max(1.0);
    let bh = (bounds[3] - bounds[1]).max(1.0);
    let mut rng = Rng::new(((spec.seed as u64) << 32) ^ (scatter.seed as u64));

    // 1. Place clump centres in mask-approved locations (Thomas / Neyman-Scott cluster process).
    let mut clump_centres: Vec<[f32; 2]> = Vec::new();
    let want_clumps = scatter.clumps as usize;
    if want_clumps > 0 {
        let max_tries = (want_clumps * 24).max(256);
        for _ in 0..max_tries {
            if clump_centres.len() >= want_clumps {
                break;
            }
            let x = bounds[0] + rng.f32() * bw;
            let y = bounds[1] + rng.f32() * bh;
            let w = mask_weight(hf, scatter, x, y);
            if w > 0.0 && rng.f32() <= w {
                clump_centres.push([x, y]);
            }
        }
    }

    // 2. Spatial hash grid for minimum spacing enforcement.
    let min_sp = scatter.min_spacing.max(0.05);
    let min_sp2 = min_sp * min_sp;
    let inv_cell = 1.0 / min_sp;
    let mut occupied: std::collections::HashMap<(i32, i32), Vec<[f32; 2]>> =
        std::collections::HashMap::new();

    let target = scatter.count as usize;
    let variants = scatter.models.len().max(1) as u32;
    let s_lo = scatter.scale[0].min(scatter.scale[1]).max(0.05);
    let s_hi = scatter.scale[0].max(scatter.scale[1]).max(s_lo);

    let mut ids: Vec<u32> = Vec::with_capacity(target);
    let mut places: Vec<Vec3> = Vec::with_capacity(target);
    let mut variant_col: Vec<u32> = Vec::with_capacity(target);
    let mut scales: Vec<f32> = Vec::with_capacity(target);
    let mut turns: Vec<Turn> = Vec::with_capacity(target);
    let mut seeds: Vec<u32> = Vec::with_capacity(target);
    let mut colours: Vec<Vec3> = Vec::with_capacity(target);

    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];

    let max_attempts = (target * 20).max(500);
    for _ in 0..max_attempts {
        if ids.len() >= target {
            break;
        }
        let (x, y) = if !clump_centres.is_empty() && rng.f32() < 0.88 {
            // 88% inside organic clumps, 12% stray outliers for natural look.
            let c = clump_centres[(rng.next_u32() as usize) % clump_centres.len()];
            let [gx, gy] = rng.gaussian();
            let rad = scatter.clump_radius.max(0.5) * 0.45;
            (
                (c[0] + gx * rad).clamp(bounds[0], bounds[2]),
                (c[1] + gy * rad).clamp(bounds[1], bounds[3]),
            )
        } else {
            (bounds[0] + rng.f32() * bw, bounds[1] + rng.f32() * bh)
        };

        let w = mask_weight(hf, scatter, x, y);
        if w <= 0.0 || rng.f32() > w {
            continue;
        }

        // Minimum spacing check against 3x3 spatial hash neighbourhood.
        let gx = (x * inv_cell).floor() as i32;
        let gy = (y * inv_cell).floor() as i32;
        let mut too_close = false;
        'cell: for dy in -1..=1 {
            for dx in -1..=1 {
                if let Some(list) = occupied.get(&(gx + dx, gy + dy)) {
                    for p in list {
                        let d2 = (x - p[0]).powi(2) + (y - p[1]).powi(2);
                        if d2 < min_sp2 {
                            too_close = true;
                            break 'cell;
                        }
                    }
                }
            }
        }
        if too_close {
            continue;
        }
        occupied.entry((gx, gy)).or_default().push([x, y]);

        let eps = hf.sample_eps(x, y);
        let z = hf.height_at(x, y) - scatter.sink;
        let normal = hf.normal_at(x, y, eps);
        let yaw = rng.f32() * std::f32::consts::TAU;
        let turn = slope_aligned_turn(normal, scatter.align_to_slope, yaw);
        let sc = s_lo + (s_hi - s_lo) * rng.f32().powf(1.3);
        let var = rng.next_u32() % variants;
        let tone = 0.84 + 0.30 * rng.f32();
        let warm = 0.96 + 0.08 * rng.f32();
        let place = [x, y, z];

        for i in 0..3 {
            bmin[i] = bmin[i].min(place[i]);
            bmax[i] = bmax[i].max(place[i]);
        }

        ids.push(ids.len() as u32 + 1);
        places.push(place);
        variant_col.push(var);
        scales.push(sc);
        turns.push(turn);
        seeds.push(rng.next_u32());
        colours.push([tone * warm, tone, tone * (2.0 - warm)]);
    }

    if ids.is_empty() {
        bmin = [bounds[0], bounds[1], 0.0];
        bmax = [bounds[2], bounds[3], 1.0];
    }

    let count = ids.len();
    let table = Table::default()
        .with("id", Column::U32(ids))
        .with("rest_place", Column::Vec3(places))
        .with("variant", Column::U32(variant_col))
        .with("scale", Column::F32(scales))
        .with("rest_turn", Column::Turn(turns))
        .with("seed", Column::U32(seeds))
        .with("colour", Column::Vec3(colours));

    Ok(ScatterOutput {
        name: scatter.name.clone(),
        models: scatter.models.clone(),
        table,
        count,
        clumps_placed: clump_centres.len(),
        bounds: [bmin, bmax],
    })
}
