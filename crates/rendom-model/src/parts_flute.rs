//! Classical fluted column shaft primitive (`Primitive::FlutedShaft`) with entasis
//! (convex swelling), rounded bevelled fillets between flutes, semicircular conch flute
//! terminals at top and bottom, optional worn stone breaks, and zero-star topology.

use crate::refused;
use rendom_core::Error;
use rendom_core::math::Vec3;
use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::fmt::Write as _;

#[derive(Clone, Copy, Debug)]
pub struct FlutedShaftParams {
    pub bottom_radius_m: f32,
    pub top_radius_m: f32,
    pub height_m: f32,
    /// Outward convex entasis swelling peaking near 1/3 height, in millimetres.
    pub entasis_mm: f32,
    /// Number of flutes around the circumference (classical Corinthian/Ionic = 24).
    pub flutes: u32,
    /// Maximum radial depth of each concave flute channel, in millimetres.
    pub flute_depth_mm: f32,
    /// Fraction of each flute period occupied by the flat fillet ridge (0.12..0.38).
    pub fillet_share: f32,
    /// Smooth unfluted collar height at bottom and top before rounded flute ends begin.
    pub end_margin_m: f32,
    /// Axial height over which each flute rounds off into a semicircular conch end.
    pub end_round_m: f32,
    /// Circumferential vertices per flute (6 for near, 3 for far).
    pub samples_per_flute: u32,
    /// Axial divisions along the shaft.
    pub axial_rings: u32,
    /// Rim bevel radius at bottom and top caps in millimetres.
    pub bevel_mm: f32,
    /// Seed for localized worn stone edge breaks / spalls (0 = none).
    pub chip_seed: u32,
    /// Number of localized chipped breaks along flute arrises.
    pub chip_breaks: u32,
}

pub(crate) struct BuiltFluted {
    pub positions: Vec<Vec3>,
    pub edge_weight: Vec<f32>,
    pub tris: Vec<[u32; 3]>,
    pub side_tris: Vec<[(u32, [f32; 2]); 3]>,
    pub bot_ring: Vec<u32>,
    pub bot_uv: Vec<[f32; 2]>,
    pub top_ring: Vec<u32>,
    pub top_uv: Vec<[f32; 2]>,
}

fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

fn rand01(seed: u32, idx: u32) -> f32 {
    (hash_u32(seed.wrapping_mul(0x9e37_79b9) ^ idx.wrapping_mul(0x85eb_ca6b)) & 0xFFFF) as f32
        / 65535.0
}

/// Evaluate shaft outer radius with classical entasis swelling at `t in [0, 1]`.
fn entasis_radius(t: f32, p: &FlutedShaftParams) -> f32 {
    let base = p.bottom_radius_m + (p.top_radius_m - p.bottom_radius_m) * t;
    let entasis_m = p.entasis_mm.max(0.0) * 0.001;
    // Classical Roman entasis peaks around t ≈ 0.35 and vanishes cleanly at both ends.
    let bulge = (PI * t).sin() * (1.0 - 0.38 * t).max(0.0);
    (base + entasis_m * bulge).max(1e-3)
}

/// Build axial Z stations `[z, flute_envelope, rim_inset, edge_weight]` ordered bottom-to-top.
fn build_axial_stations(p: &FlutedShaftParams) -> Vec<(f32, f32, f32, f32)> {
    let h = p.height_m;
    let hz = 0.5 * h;
    let min_r = p.bottom_radius_m.min(p.top_radius_m);
    let b = (p.bevel_mm.max(0.0) * 0.001).min(min_r * 0.25).min(h * 0.05);
    let margin = p.end_margin_m.clamp(b * 1.2, h * 0.22);
    let round_h = p.end_round_m.clamp(0.008, (0.5 * h - margin).max(0.008));

    let mut raw_z: Vec<f32> = Vec::new();
    // Bottom rim bevel (2 steps if bevel > 0).
    if b > 1e-4 {
        raw_z.push(-hz);
        raw_z.push(-hz + b * 0.30);
        raw_z.push(-hz + b);
    } else {
        raw_z.push(-hz);
    }
    // Bottom flute rounded conch transition (3 crisp axial rings for semicircular conch).
    let z_f0 = -hz + margin;
    let z_f1 = z_f0 + round_h;
    if z_f0 > *raw_z.last().unwrap() + 1e-4 {
        raw_z.push(z_f0);
    }
    for k in 1..=3 {
        let s = k as f32 / 3.0;
        raw_z.push(z_f0 + round_h * s);
    }
    // Main fluted shaft interior rings.
    let z_f3 = hz - margin;
    let z_f2 = (z_f3 - round_h).max(z_f1 + 1e-3);
    let mid_rings = p.axial_rings.clamp(4, 64) as usize;
    let interior = mid_rings.saturating_sub(8).max(2);
    for k in 1..interior {
        let s = k as f32 / interior as f32;
        raw_z.push(z_f1 + (z_f2 - z_f1) * s);
    }
    // Top flute rounded conch transition.
    for k in 0..=3 {
        let s = k as f32 / 3.0;
        let z = z_f2 + (z_f3 - z_f2) * s;
        if z > *raw_z.last().unwrap() + 1e-4 {
            raw_z.push(z);
        }
    }
    // Top rim bevel.
    if b > 1e-4 {
        let zt0 = hz - b;
        if zt0 > *raw_z.last().unwrap() + 1e-4 {
            raw_z.push(zt0);
        }
        raw_z.push(hz - b * 0.30);
        raw_z.push(hz);
    } else if hz > *raw_z.last().unwrap() + 1e-4 {
        raw_z.push(hz);
    }

    let mut stations = Vec::with_capacity(raw_z.len());
    for z in raw_z {
        // Flute axial envelope: 0 outside [z_f0, z_f3], smooth semicircular conch ramp inside ends.
        let env = if z <= z_f0 || z >= z_f3 {
            0.0
        } else if z < z_f1 {
            let s = ((z - z_f0) / round_h.max(1e-5)).clamp(0.0, 1.0);
            (1.0 - (1.0 - s) * (1.0 - s)).sqrt()
        } else if z > z_f2 {
            let s = ((z_f3 - z) / round_h.max(1e-5)).clamp(0.0, 1.0);
            (1.0 - (1.0 - s) * (1.0 - s)).sqrt()
        } else {
            1.0
        };
        // Bottom/top rim bevel radial inset.
        let rim_inset = if b > 1e-4 && z < -hz + b {
            let dy = (-hz + b - z).clamp(0.0, b);
            b - (b * b - dy * dy).max(0.0).sqrt()
        } else if b > 1e-4 && z > hz - b {
            let dy = (z - (hz - b)).clamp(0.0, b);
            b - (b * b - dy * dy).max(0.0).sqrt()
        } else {
            0.0
        };
        let near_cap = (z - (-hz)).abs() <= b * 1.1 || (hz - z).abs() <= b * 1.1;
        let ew = if near_cap { 0.85 } else { 0.25 };
        stations.push((z, env, rim_inset, ew));
    }
    stations
}

struct StoneBreak {
    theta: f32,
    z: f32,
    ang_half: f32,
    z_half: f32,
    depth_m: f32,
}

fn make_breaks(p: &FlutedShaftParams) -> Vec<StoneBreak> {
    if p.chip_seed == 0 || p.chip_breaks == 0 {
        return Vec::new();
    }
    let n = p.chip_breaks.min(12);
    let mut breaks = Vec::with_capacity(n as usize);
    for i in 0..n {
        let theta = rand01(p.chip_seed, i * 5 + 1) * TAU;
        let z = (-0.42 + 0.84 * rand01(p.chip_seed, i * 5 + 2)) * p.height_m;
        let ang_half = 0.08 + 0.10 * rand01(p.chip_seed, i * 5 + 3);
        let z_half = 0.045 + 0.075 * rand01(p.chip_seed, i * 5 + 4);
        let depth_m = (0.006 + 0.008 * rand01(p.chip_seed, i * 5 + 5))
            .min(p.bottom_radius_m * 0.08);
        breaks.push(StoneBreak {
            theta,
            z,
            ang_half,
            z_half,
            depth_m,
        });
    }
    breaks
}

pub(crate) fn build_fluted_shaft(p: &FlutedShaftParams) -> Result<BuiltFluted, Error> {
    if p.bottom_radius_m <= 1e-4 || p.top_radius_m <= 1e-4 || p.height_m <= 1e-3 {
        return Err(refused(
            "fluted_shaft needs positive bottom_radius_m, top_radius_m, and height_m",
            "provide shaft dimensions in metres",
        ));
    }
    let flutes = p.flutes.clamp(4, 48) as usize;
    let spf = p.samples_per_flute.clamp(3, 10) as usize;
    let cols = flutes * spf;
    let fillet = p.fillet_share.clamp(0.10, 0.42);
    let depth_m = (p.flute_depth_mm.max(0.0) * 0.001)
        .min(p.bottom_radius_m.min(p.top_radius_m) * 0.14);
    let stations = build_axial_stations(p);
    let breaks = make_breaks(p);
    let hz = 0.5 * p.height_m;

    let mut positions = Vec::with_capacity(stations.len() * cols);
    let mut edge_weight = Vec::with_capacity(stations.len() * cols);
    let mut rings: Vec<Vec<u32>> = Vec::with_capacity(stations.len());
    let mut arc_v = vec![0.0_f32; stations.len()];
    let mut max_r = 0.0_f32;

    for (row, &(z, env, rim_inset, base_ew)) in stations.iter().enumerate() {
        let t = ((z + hz) / p.height_m).clamp(0.0, 1.0);
        let r_nom = entasis_radius(t, p) - rim_inset;
        max_r = max_r.max(r_nom);
        if row > 0 {
            let (pz, _, _, _) = stations[row - 1];
            arc_v[row] = arc_v[row - 1] + (z - pz).abs().max(1e-4);
        }
        let mut ring = Vec::with_capacity(cols);
        for i in 0..cols {
            let theta = TAU * (i as f32 / cols as f32);
            // Local phase in [0, 1] within one flute period: 0 & 1 = fillet center, 0.5 = flute center.
            let phase = (i % spf) as f32 / spf as f32;
            let dist_from_center = (phase - 0.5).abs() * 2.0; // 0 at flute center, 1 at fillet center
            // At rounded flute ends, the flute narrows proportionally to `env` into a semicircular conch.
            let half_flute = (1.0 - fillet) * (0.25 + 0.75 * env);
            let groove = if env > 1e-4 && dist_from_center < half_flute {
                let u = (dist_from_center / half_flute.max(1e-4)).clamp(0.0, 1.0);
                // Smooth rounded-shoulder semicircular channel: cos(pi/2 * u) with softened arris lip.
                let profile = (FRAC_PI_2 * (1.0 - u)).sin().powf(1.15);
                depth_m * env * profile
            } else {
                0.0
            };

            // Localized worn stone breaks/spalls (concentrated softly, never creating razor cliffs).
            let mut chip_in = 0.0_f32;
            for br in &breaks {
                let mut dth = (theta - br.theta).abs();
                if dth > PI {
                    dth = TAU - dth;
                }
                let u = dth / br.ang_half;
                let v = (z - br.z).abs() / br.z_half;
                let q2 = u * u + v * v;
                if q2 < 1.0 {
                    let s = 1.0 - q2;
                    chip_in += br.depth_m * s * s;
                }
            }

            let r = (r_nom - groove - chip_in).max(1e-3);
            let on_fillet = if dist_from_center >= half_flute * 0.85 {
                0.85
            } else {
                0.15
            };
            let id = positions.len() as u32;
            positions.push([r * theta.cos(), r * theta.sin(), z]);
            edge_weight.push(base_ew.max(on_fillet * 0.75));
            ring.push(id);
        }
        rings.push(ring);
    }

    let circum = TAU * max_r.max(1e-3);
    let mut tris = Vec::with_capacity((rings.len() - 1) * cols * 2 + cols * 2);
    let mut side_tris = Vec::with_capacity((rings.len() - 1) * cols * 2);
    for row in 0..rings.len() - 1 {
        let v0 = arc_v[row];
        let v1 = arc_v[row + 1];
        for i in 0..cols {
            let j = (i + 1) % cols;
            let u0 = circum * (i as f32 / cols as f32);
            let u1 = circum * ((i + 1) as f32 / cols as f32);
            let a = rings[row][i];
            let b = rings[row][j];
            let c = rings[row + 1][j];
            let d = rings[row + 1][i];
            tris.push([a, b, c]);
            tris.push([a, c, d]);
            side_tris.push([(a, [u0, v0]), (b, [u1, v0]), (c, [u1, v1])]);
            side_tris.push([(a, [u0, v0]), (c, [u1, v1]), (d, [u0, v1])]);
        }
    }

    let bot_ring = rings[0].clone();
    let bot_uv: Vec<[f32; 2]> = bot_ring
        .iter()
        .map(|&id| [positions[id as usize][0], positions[id as usize][1]])
        .collect();
    let top_ring = rings.last().unwrap().clone();
    let top_uv: Vec<[f32; 2]> = top_ring
        .iter()
        .map(|&id| [positions[id as usize][0], positions[id as usize][1]])
        .collect();

    Ok(BuiltFluted {
        positions,
        edge_weight,
        tris,
        side_tris,
        bot_ring,
        bot_uv,
        top_ring,
        top_uv,
    })
}

pub(crate) fn fluted_slang_expr(s: &mut String, p: &FlutedShaftParams) {
    let avg_r = 0.5 * (p.bottom_radius_m + p.top_radius_m);
    let fl = p.flutes as f32;
    let d = p.flute_depth_mm.max(0.0) * 0.001;
    writeln!(
        s,
        "      float _fa = atan2(q.y, q.x); float _fg = {:.6} * max(0.0, cos(_fa * {:.1})); float dp = _rp_cyl(q, {:.6} - _fg, {:.6}, {:.6});",
        d,
        fl,
        avg_r,
        0.5 * p.height_m,
        p.bevel_mm.max(2.0) * 0.001
    )
    .ok();
}
