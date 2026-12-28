//! Sculpted classical acanthus leaf (`Primitive::Leaf`) and spiral corner volute
//! (`Primitive::Volute`) primitives for Corinthian, Composite, and Ionic capitals.
//! Both produce closed, bevelled, zero-star quad meshes ready for `Repeat::Ring`.

use crate::refused;
use crate::relief::HeightImage;
use rendom_core::Error;
use rendom_core::math::{Vec3, add, cross, dot, scale, sub};
use std::f32::consts::{PI, TAU};
use std::fmt::Write as _;

#[derive(Clone, Copy, Debug)]
pub struct LeafParams {
    pub height_m: f32,
    pub width_m: f32,
    pub thickness_mm: f32,
    /// Overhanging curl angle at the tip in degrees (typically 70..105 for Corinthian acanthus).
    pub curl_deg: f32,
    /// Outward radial flare from base to upper belly before the tip nods down, in metres.
    pub outward_lean_m: f32,
    /// Number of serrated acanthus lobes (typically 5 or 7).
    pub lobes: u32,
    /// Depth of carved midrib and fanning lobe flutes in millimetres.
    pub vein_depth_mm: f32,
    /// Subtle cylindrical cupping radius around the capital bell (0 = flat back).
    pub cup_radius_m: f32,
    pub subdivisions_u: u32,
    pub subdivisions_v: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct VoluteParams {
    /// Starting stalk radius at the base in metres.
    pub start_radius_m: f32,
    /// Ending eye radius at the spiral centre in metres.
    pub end_radius_m: f32,
    /// Height of rising stalk before the scroll curls in metres.
    pub stem_height_m: f32,
    /// Outward radial reach of the scroll from base to corner in metres.
    pub stem_reach_m: f32,
    /// Outer radius of the spiral volute scroll in metres.
    pub spiral_radius_m: f32,
    /// Number of spiral turns (e.g. 1.35 for Corinthian corner volute, 2.0 for Ionic).
    pub scroll_turns: f32,
    /// Cross-section sides (8..16).
    pub sides: u32,
    /// Path samples along stalk + spiral (20..48).
    pub steps: u32,
}

pub(crate) struct BuiltLeaf {
    pub positions: Vec<Vec3>,
    pub edge_weight: Vec<f32>,
    pub tris: Vec<[u32; 3]>,
    pub front_tris: Vec<[(u32, [f32; 2]); 3]>,
    pub back_tris: Vec<[(u32, [f32; 2]); 3]>,
    pub edge_tris: Vec<[(u32, [f32; 2]); 3]>,
}

pub(crate) struct BuiltVolute {
    pub positions: Vec<Vec3>,
    pub edge_weight: Vec<f32>,
    pub tris: Vec<[u32; 3]>,
    pub side_tris: Vec<[(u32, [f32; 2]); 3]>,
    pub start_ring: Vec<u32>,
    pub start_uv: Vec<[f32; 2]>,
    pub end_ring: Vec<u32>,
    pub end_uv: Vec<[f32; 2]>,
}

fn unit(v: Vec3) -> Vec3 {
    let l = dot(v, v).sqrt();
    if l > 1e-12 {
        scale(v, 1.0 / l)
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Evaluate sculpted acanthus leaf half-width envelope at normalized height `v in [0, 1]`.
/// Produces a bold classical Corinthian acanthus silhouette with rounded palmate side lobes
/// separated by deep pinched teardrop sinuses and a tapering overhanging tip lobe.
fn acanthus_half_width(v: f32, half_w: f32, lobes: u32) -> f32 {
    // Broad base hugging the bell, full classical belly, gracefully tapering to a rounded tip.
    let base_env = (0.64 + 0.36 * (PI * v.powf(0.78)).sin()) * (1.0 - 0.62 * v.powf(2.6));
    let side_pairs = (lobes.saturating_sub(1) / 2).clamp(1, 4) as f32;
    let lobe_mask = ((v - 0.08) / 0.14).clamp(0.0, 1.0) * ((0.94 - v) / 0.16).clamp(0.0, 1.0);
    let lobe_phase = (v - 0.09).max(0.0) / 0.82 * side_pairs * TAU;
    // Rounded convex leaflet lobes with distinct classical acanthus sinuses between them.
    let serration =
        1.0 + lobe_mask * (0.21 * lobe_phase.sin() - 0.045 * (2.0 * lobe_phase).cos());
    (half_w * base_env * serration).max(half_w * 0.24)
}

/// Evaluate a point on the leaf's compound S-curve spine (in local X = outward radial, Z = up)
/// together with its outward unit normal along the spine.
fn leaf_spine(v: f32, p: &LeafParams) -> (f32, f32, f32, f32) {
    // Leaf grows upward along +Z, faces outward along +X (so Repeat::Ring faces outward!).
    // Overhanging curl kicks in above v = 0.62, curling outward (+X) and nodding down (-Z).
    let curl_rad = p.curl_deg.clamp(0.0, 145.0).to_radians();
    let lean = p.outward_lean_m;
    let h = p.height_m;

    // Integrate tangent angle along v so the tip curves naturally without pinching.
    let n_steps = 24;
    let dv = v / n_steps as f32;
    let mut x = 0.0_f32;
    let mut z = 0.0_f32;
    let mut ang = 0.0_f32;
    for i in 0..n_steps {
        let s = (i as f32 + 0.5) * dv;
        // Mild S-curve outward flare along the lower belly + bold overhanging curl at the crown.
        let belly = lean * 1.45 * (PI * s).sin();
        let curl_t = ((s - 0.58) / 0.42).clamp(0.0, 1.0);
        ang = (belly / h.max(1e-3)).atan() + curl_rad * curl_t * curl_t * (3.0 - 2.0 * curl_t);
        x += h * dv * ang.sin();
        z += h * dv * ang.cos();
    }
    // Outward normal perpendicular to spine tangent (sin(ang), cos(ang)): (cos(ang), -sin(ang)).
    (x, z, ang.cos(), -ang.sin())
}

/// Build a closed, watertight, bevelled sculpted acanthus leaf with zero stars.
/// Oriented facing `+X` with height along `+Z` (bottom at `z = 0`) and width along `Y`,
/// so `Repeat::Ring { count: 8, radius_m: R }` places a full crown facing radially outward!
/// When `pic_height` is supplied (e.g. integrated from a StableNormal picture of one leaf),
/// both the serrated silhouette outline and the carved rib/midrib relief follow the picture directly.
pub(crate) fn build_leaf(
    p: &LeafParams,
    pic_height: Option<&HeightImage>,
) -> Result<BuiltLeaf, Error> {
    if p.height_m <= 1e-3 || p.width_m <= 1e-3 || p.thickness_mm <= 0.2 {
        return Err(refused(
            "leaf primitive needs positive height_m, width_m, and thickness_mm",
            "provide dimensions in metres and thickness in mm",
        ));
    }
    let nu = p.subdivisions_u.clamp(6, 20) as usize;
    let nv = p.subdivisions_v.clamp(8, 28) as usize;
    let half_w = 0.5 * p.width_m;
    let half_t_max = 0.5 * p.thickness_mm * 0.001;
    let vein_m = (p.vein_depth_mm.max(0.0) * 0.001).min(half_t_max * 1.4);
    let side_pairs = (p.lobes.saturating_sub(1) / 2).clamp(1, 4) as f32;

    // Build a closed, bevelled solid slab mesh with zero razor edges:
    // - Front grid (nu+1) x (nv+1) at +half_t (with carved midrib & fanning lobe flutes)
    // - Back grid  (nu+1) x (nv+1) at -half_t (gently hollowed to hug the capital bell)
    // - Perimeter loop of 2*(nu+nv) vertices bridged by TWO rounded bevel rings
    //   (front_rim -> outer_mid_rim -> back_rim) so every turn across the leaf edge is <= 45 deg!
    let cols = nu + 1;
    let rows = nv + 1;

    let mut positions: Vec<Vec3> = Vec::new();
    let mut edge_weight: Vec<f32> = Vec::new();
    let mut front_grid = vec![vec![0u32; cols]; rows];
    let mut back_grid = vec![vec![0u32; cols]; rows];
    let mut uv_grid = vec![vec![[0.0_f32; 2]; cols]; rows];

    let spines: Vec<(f32, f32, f32, f32)> = (0..=nv)
        .map(|iv| {
            let v = iv as f32 / nv as f32;
            leaf_spine(v, p)
        })
        .collect();

    // Preserve every deep serrated acanthus lobe notch directly, keeping exact affine alignment
    // between 3D lateral position `y` and image column `u_img` so the central midrib NEVER zig-zags!
    let pic_rows: Option<(Vec<(f32, f32)>, f32)> = pic_height.map(|himg| {
        let w = himg.width as usize;
        let h = himg.height as usize;
        let mut raw = Vec::with_capacity(nv + 1);
        let mut max_span = 1e-4_f32;
        let row_span = |py: usize| -> Option<(f32, f32)> {
            let row_off = py * w;
            let mut best: Option<(usize, usize)> = None;
            let mut x = 0usize;
            while x < w {
                if himg.values[row_off + x] > 0.10 {
                    let s = x;
                    while x < w && himg.values[row_off + x] > 0.10 {
                        x += 1;
                    }
                    let e = x - 1;
                    let len = e + 1 - s;
                    if len >= 4 {
                        let covers_mid = s <= w / 2 && e >= w / 2;
                        let better = match best {
                            None => true,
                            Some((bs, be)) => {
                                let b_mid = bs <= w / 2 && be >= w / 2;
                                (covers_mid && !b_mid) || (covers_mid == b_mid && len > (be + 1 - bs))
                            }
                        };
                        if better {
                            best = Some((s, e));
                        }
                    }
                } else {
                    x += 1;
                }
            }
            best.map(|(s, e)| (s as f32 / w.max(1) as f32, (e + 1) as f32 / w.max(1) as f32))
        };
        for iv in 0..=nv {
            let v = iv as f32 / nv as f32;
            let py = (((1.0 - v) * (h.saturating_sub(1) as f32)).round() as usize)
                .min(h.saturating_sub(1));
            let mut picked: Option<(f32, f32)> = None;
            let band = (h / (nv * 3).max(1)).clamp(1, 5);
            for dy in py.saturating_sub(band)..=(py + band).min(h.saturating_sub(1)) {
                if let Some((ul, uh)) = row_span(dy) {
                    picked = match picked {
                        None => Some((ul, uh)),
                        Some((pl, ph)) => {
                            if (uh - ul) < (ph - pl) {
                                Some((ul, uh))
                            } else {
                                Some((pl, ph))
                            }
                        }
                    };
                }
            }
            let (ul, uh) = picked.unwrap_or((0.44, 0.56));
            // Enforce minimum width around the midrib so the tip and base stay cleanly bevelled.
            let mid = 0.5 * (ul + uh);
            let half = (0.5 * (uh - ul)).max(0.06);
            let ul_c = (mid - half).clamp(0.0, 0.94);
            let uh_c = (mid + half).clamp(ul_c + 0.06, 1.0);
            max_span = max_span.max(uh_c - ul_c);
            raw.push((ul_c, uh_c));
        }
        (raw, max_span)
    });
    // Smooth the picture heightfield lightly before coarse vertex displacement so the 3D leaf
    // mesh has silky sweeping ribs with zero diamond faceting (fine veins come from normal map!).
    let pic_h_smooth: Option<HeightImage> = pic_height.map(|himg| {
        let w = himg.width as usize;
        let h = himg.height as usize;
        let rad = ((w.max(h) as f32 / (nv as f32 * 1.4)).round() as i32).clamp(3, 12);
        let mut tmp = vec![0.0_f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut sum = 0.0_f32;
                let mut cnt = 0.0_f32;
                for dx in -rad..=rad {
                    let xx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                    sum += himg.values[y * w + xx];
                    cnt += 1.0;
                }
                tmp[y * w + x] = sum / cnt;
            }
        }
        let mut out = vec![0.0_f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut sum = 0.0_f32;
                let mut cnt = 0.0_f32;
                for dy in -rad..=rad {
                    let yy = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                    sum += tmp[yy * w + x];
                    cnt += 1.0;
                }
                out[y * w + x] = sum / cnt;
            }
        }
        HeightImage {
            width: himg.width,
            height: himg.height,
            values: out,
        }
    });

    // Helper: evaluate base center-surface point and outward surface normal at (iu, iv).
    let mut base_pts = vec![vec![[0.0_f32; 3]; cols]; rows];
    let mut base_nrms = vec![vec![[1.0_f32, 0.0, 0.0]; cols]; rows];
    let mut base_thick = vec![vec![0.0_f32; cols]; rows];

    for iv in 0..=nv {
        let v = iv as f32 / nv as f32;
        let (sx, sz, nx, nz) = spines[iv];
        let (pic_ul, pic_uh, pic_scale, hw) = match &pic_rows {
            Some((rows, max_span)) => {
                let (ul, uh) = rows[iv];
                let scale_m = p.width_m / max_span.max(1e-4);
                (ul, uh, Some(scale_m), 0.5 * (uh - ul) * scale_m)
            }
            None => (0.0, 1.0, None, acanthus_half_width(v, half_w, p.lobes)),
        };
        let tip_thick = 1.0 - 0.35 * v;
        for iu in 0..=nu {
            let t_u = iu as f32 / nu as f32;
            let u = -1.0 + 2.0 * t_u; // -1..+1
            let u_img = pic_ul + (pic_uh - pic_ul) * t_u;
            let y = match pic_scale {
                // Exact affine match between 3D Y and image U so the vertical midrib stays razor-straight!
                Some(scale_m) => (u_img - 0.5) * scale_m,
                None => u * hw,
            };
            uv_grid[iv][iu] = [u_img * p.width_m, v * p.height_m];

            // Smooth gentle parabolic arch at leaf tip and base across all u.
            let arch_dv = 0.012 * u * u * (2.0 * v - 1.0);
            let (sx_c, sz_c, nx_c, nz_c) = if arch_dv.abs() > 1e-4 {
                leaf_spine((v - arch_dv).clamp(0.0, 1.0), p)
            } else {
                (sx, sz, nx, nz)
            };

            let cup_dx = if p.cup_radius_m > 1e-3 {
                let r = p.cup_radius_m.max(hw * 1.25);
                -(r - (r * r - y * y).max(0.0).sqrt())
            } else {
                0.0
            };
            let ny_cup = if p.cup_radius_m > 1e-3 {
                let r = p.cup_radius_m.max(hw * 1.25);
                (y / r).clamp(-0.6, 0.6)
            } else {
                0.0
            };
            let nrm_3 = unit([nx_c, ny_cup, nz_c]);

            // Gentle dome thickness across the leaf interior, keeping a solid carved-stone rim!
            let edge_fade = (1.0 - 0.35 * u * u).max(0.55);
            let ht = (half_t_max * tip_thick * edge_fade).max(0.0025);
            base_pts[iv][iu] = [sx_c + cup_dx, y, sz_c];
            base_nrms[iv][iu] = nrm_3;
            base_thick[iv][iu] = ht;

            // Sculptural front relief: either sampled from picture heightfield or procedural acanthus!
            let rim_mask = ((1.0 - u.abs()) * 2.2).clamp(0.0, 1.0)
                * (v * 4.5).clamp(0.0, 1.0)
                * ((1.0 - v) * 4.5).clamp(0.0, 1.0);
            let au = u.abs();
            let midrib = (-(au / 0.30).powi(2)).exp() * (1.0 - 0.45 * v);
            let front_relief = if let Some(ref himg) = pic_h_smooth {
                let ph = himg.sample_bilinear(u_img, 1.0 - v, false);
                vein_m * rim_mask * (0.95 * ph)
            } else {
                let mid_flute = -0.26 * (-((au - 0.46) / 0.22).powi(2)).exp() * (1.0 - 0.35 * v);
                let fan_coord = au * 1.6 - v * side_pairs * 1.05;
                let ribs = 0.5 * (1.0 + (fan_coord * TAU).cos())
                    * (1.0 - (-(au / 0.32).powi(2)).exp())
                    * (1.0 - 0.25 * v);
                let lobe_phase = (v - 0.09).max(0.0) / 0.82 * side_pairs * TAU;
                let lobe_pillow = 0.35 * (0.5 + 0.5 * lobe_phase.sin()) * au.powf(1.3);
                vein_m * rim_mask * (0.85 * midrib + mid_flute + 0.48 * ribs + lobe_pillow)
            };

            let on_rim = iu == 0 || iu == nu || iv == 0 || iv == nv;
            let ew = if on_rim { 0.85 } else { 0.20 + 0.45 * midrib };

            let fid = positions.len() as u32;
            positions.push(add(base_pts[iv][iu], scale(nrm_3, ht + front_relief)));
            edge_weight.push(ew);
            front_grid[iv][iu] = fid;

            let bid = positions.len() as u32;
            positions.push(sub(base_pts[iv][iu], scale(nrm_3, ht * 0.80)));
            edge_weight.push(if on_rim { 0.80 } else { 0.10 });
            back_grid[iv][iu] = bid;
        }
    }

    // Collect CCW perimeter loop (viewed from front +X: bottom L->R, right B->T, top R->L, left T->B).
    let mut rim_coords: Vec<(usize, usize)> = Vec::with_capacity(2 * (nu + nv));
    for iu in 0..nu {
        rim_coords.push((0, iu));
    }
    for iv in 0..nv {
        rim_coords.push((iv, nu));
    }
    for iu in (1..=nu).rev() {
        rim_coords.push((nv, iu));
    }
    for iv in (1..=nv).rev() {
        rim_coords.push((iv, 0));
    }

    // Create 5 rounded bevel rings around the perimeter between front_rim and back_rim
    // (30 deg per ring) so even concave serrated sinuses stay well below 55 deg (0 razor edges!).
    let n_rim = rim_coords.len();
    const BEVEL_RINGS: usize = 5;
    let mut bevel_rings: Vec<Vec<u32>> = vec![Vec::with_capacity(n_rim); BEVEL_RINGS];

    for k in 0..n_rim {
        let (iv, iu) = rim_coords[k];
        let (piv, piu) = rim_coords[(k + n_rim - 1) % n_rim];
        let (niv, niu) = rim_coords[(k + 1) % n_rim];
        let pt = base_pts[iv][iu];
        let nrm = unit(base_nrms[iv][iu]);
        let tang = unit(sub(base_pts[niv][niu], base_pts[piv][piu]));
        let out_dir = unit(cross(tang, nrm));
        let ht = base_thick[iv][iu];
        let rad = ht * 0.90;
        let mid_c = add(pt, scale(nrm, 0.10 * ht));

        for ri in 0..BEVEL_RINGS {
            let a = PI * ((ri + 1) as f32 / (BEVEL_RINGS + 1) as f32);
            let p_bev = add(
                mid_c,
                add(scale(nrm, rad * a.cos()), scale(out_dir, rad * a.sin())),
            );
            let id = positions.len() as u32;
            positions.push(p_bev);
            edge_weight.push(0.95);
            bevel_rings[ri].push(id);
        }
    }

    let mut tris = Vec::with_capacity(nu * nv * 4 + n_rim * (BEVEL_RINGS + 1) * 2);
    let mut front_tris = Vec::with_capacity(nu * nv * 2);
    let mut back_tris = Vec::with_capacity(nu * nv * 2);
    let mut edge_tris = Vec::with_capacity(n_rim * (BEVEL_RINGS + 1) * 2);

    for iv in 0..nv {
        for iu in 0..nu {
            let uv_a = uv_grid[iv][iu];
            let uv_b = uv_grid[iv][iu + 1];
            let uv_c = uv_grid[iv + 1][iu + 1];
            let uv_d = uv_grid[iv + 1][iu];

            let fa = front_grid[iv][iu];
            let fb = front_grid[iv][iu + 1];
            let fc = front_grid[iv + 1][iu + 1];
            let fd = front_grid[iv + 1][iu];
            tris.push([fa, fb, fc]);
            tris.push([fa, fc, fd]);
            front_tris.push([(fa, uv_a), (fb, uv_b), (fc, uv_c)]);
            front_tris.push([(fa, uv_a), (fc, uv_c), (fd, uv_d)]);

            let ba = back_grid[iv][iu];
            let bb = back_grid[iv][iu + 1];
            let bc = back_grid[iv + 1][iu + 1];
            let bd = back_grid[iv + 1][iu];
            tris.push([ba, bc, bb]);
            tris.push([ba, bd, bc]);
            back_tris.push([(ba, uv_a), (bc, uv_c), (bb, uv_b)]);
            back_tris.push([(ba, uv_a), (bd, uv_d), (bc, uv_c)]);
        }
    }

    // Stitch the rounded bevel bands around the perimeter.
    let front_rim: Vec<u32> = rim_coords.iter().map(|&(iv, iu)| front_grid[iv][iu]).collect();
    let back_rim: Vec<u32> = rim_coords.iter().map(|&(iv, iu)| back_grid[iv][iu]).collect();
    let mut bands: Vec<&[u32]> = Vec::with_capacity(BEVEL_RINGS + 2);
    bands.push(&front_rim);
    for r in &bevel_rings {
        bands.push(r);
    }
    bands.push(&back_rim);

    let mut perim_u = vec![0.0_f32; n_rim + 1];
    for k in 0..n_rim {
        let a = positions[front_rim[k] as usize];
        let b = positions[front_rim[(k + 1) % n_rim] as usize];
        let d = sub(b, a);
        perim_u[k + 1] = perim_u[k] + dot(d, d).sqrt().max(1e-4);
    }
    let band_dv = half_t_max * 0.52;
    for b_idx in 0..(bands.len() - 1) {
        let r0 = bands[b_idx];
        let r1 = bands[b_idx + 1];
        let v0 = b_idx as f32 * band_dv;
        let v1 = v0 + band_dv;
        for k in 0..n_rim {
            let kn = (k + 1) % n_rim;
            let a = r0[k];
            let b = r0[kn];
            let c = r1[kn];
            let d = r1[k];
            tris.push([a, c, b]);
            tris.push([a, d, c]);
            let u0 = perim_u[k];
            let u1 = perim_u[k + 1];
            edge_tris.push([(a, [u0, v0]), (c, [u1, v1]), (b, [u1, v0])]);
            edge_tris.push([(a, [u0, v0]), (d, [u0, v1]), (c, [u1, v1])]);
        }
    }

    Ok(BuiltLeaf {
        positions,
        edge_weight,
        tris,
        front_tris,
        back_tris,
        edge_tris,
    })
}

/// Build a closed, tapering 3D spiral corner volute scroll (`Primitive::Volute`).
/// Starts at `(0, 0, 0)`, rises gracefully along `+Z` and outward along `+X`, then curls
/// into a spiral scroll in the XZ plane!
pub(crate) fn build_volute(p: &VoluteParams) -> Result<BuiltVolute, Error> {
    if p.start_radius_m <= 1e-4 || p.end_radius_m <= 1e-4 || p.spiral_radius_m <= 1e-4 {
        return Err(refused(
            "volute needs positive radii and spiral_radius_m",
            "give start_radius_m, end_radius_m, and spiral_radius_m in metres",
        ));
    }
    let sides = p.sides.clamp(10, 28) as usize;
    let steps = p.steps.clamp(28, 96) as usize;
    let stem_steps = (steps / 3).max(4);
    let scroll_steps = steps - stem_steps;

    // Build centerline path + local radius per station.
    let mut path: Vec<Vec3> = Vec::with_capacity(steps + 1);
    let mut radii: Vec<f32> = Vec::with_capacity(steps + 1);

    // 1. Rising curved stalk from (0, 0, 0) smoothly tangent (+X) into the top of the scroll.
    let scroll_center = [p.stem_reach_m, 0.0, p.stem_height_m - p.spiral_radius_m];
    let scroll_top = [scroll_center[0], 0.0, p.stem_height_m];
    for i in 0..stem_steps {
        let t = i as f32 / stem_steps as f32;
        let x = scroll_top[0] * t;
        let z = scroll_top[2] * (t * std::f32::consts::FRAC_PI_2).sin();
        path.push([x, 0.0, z]);
        let r0 = p.start_radius_m;
        let r1 = (p.start_radius_m * 0.65).min(p.spiral_radius_m * 0.50);
        radii.push((r0 + (r1 - r0) * t).max(1e-3));
    }

    // 2. Archimedean/logarithmic spiral curling inward & downward under the abacus corner.
    let max_ang = p.scroll_turns.clamp(0.5, 3.0) * TAU;
    let r_scroll_start = (p.start_radius_m * 0.65).min(p.spiral_radius_m * 0.50);
    for i in 0..=scroll_steps {
        let t = i as f32 / scroll_steps as f32;
        let ang = max_ang * t;
        let sr = p.spiral_radius_m * (1.0 - 0.72 * t);
        let x = scroll_center[0] + sr * ang.sin();
        let z = scroll_center[2] + sr * ang.cos();
        let y = 0.008 * t;
        path.push([x, y, z]);
        let r = (r_scroll_start + (p.end_radius_m - r_scroll_start) * t).min(sr * 0.50);
        radii.push(r.max(1e-3));
    }

    // Compute parallel-transport frame along the path.
    let n_pts = path.len();
    let mut tangents = Vec::with_capacity(n_pts);
    for i in 0..n_pts {
        let t = if i == 0 {
            unit(sub(path[1], path[0]))
        } else if i + 1 == n_pts {
            unit(sub(path[i], path[i - 1]))
        } else {
            unit(add(
                unit(sub(path[i], path[i - 1])),
                unit(sub(path[i + 1], path[i])),
            ))
        };
        tangents.push(t);
    }

    let mut positions = Vec::with_capacity((n_pts + 2) * sides);
    let mut edge_weight = Vec::with_capacity((n_pts + 2) * sides);
    let mut rings: Vec<Vec<u32>> = Vec::with_capacity(n_pts + 2);
    let mut ring_uvs: Vec<Vec<[f32; 2]>> = Vec::with_capacity(n_pts + 2);
    let mut ring_v: Vec<f32> = Vec::with_capacity(n_pts + 2);

    let mut u_axis = unit(cross([0.0, 1.0, 0.0], tangents[0]));
    if dot(u_axis, u_axis) < 0.5 {
        u_axis = [1.0, 0.0, 0.0];
    }
    let mut cum_v = 0.0_f32;
    let mut prev_c = path[0];

    let mut push_ring = |center: Vec3, u: Vec3, v: Vec3, rad: f32, ew: f32| {
        if !rings.is_empty() {
            let d = sub(center, prev_c);
            cum_v += dot(d, d).sqrt().max(1e-4);
        }
        prev_c = center;
        let mut ring = Vec::with_capacity(sides);
        let mut ruv = Vec::with_capacity(sides);
        for i in 0..sides {
            let ang = TAU * (i as f32 / sides as f32);
            // Slightly elliptical moulded scroll cross-section (proud ribs along the scroll face).
            let cx = rad * 1.15 * ang.cos();
            let cy = rad * 0.90 * ang.sin();
            let off = add(scale(u, cx), scale(v, cy));
            let id = positions.len() as u32;
            positions.push(add(center, off));
            edge_weight.push(ew);
            ring.push(id);
            ruv.push([cx, cy]);
        }
        rings.push(ring);
        ring_uvs.push(ruv);
        ring_v.push(cum_v);
    };

    for i in 0..n_pts {
        let t = tangents[i];
        u_axis = unit(sub(u_axis, scale(t, dot(u_axis, t))));
        let v_axis = unit(cross(t, u_axis));
        let rad = radii[i];
        if i == 0 {
            let b = rad * 0.40;
            push_ring(sub(path[0], scale(t, b)), u_axis, v_axis, (rad * 0.50).max(1e-4), 0.90);
            push_ring(sub(path[0], scale(t, b * 0.45)), u_axis, v_axis, (rad * 0.85).max(1e-4), 0.75);
            push_ring(path[0], u_axis, v_axis, rad, 0.55);
        } else if i + 1 == n_pts {
            // Smooth 4-step bevelled eye dome at the spiral centre (zero sharp corner or flat cap kink).
            let b = rad * 0.55;
            push_ring(path[i], u_axis, v_axis, rad, 0.55);
            push_ring(add(path[i], scale(t, b * 0.30)), u_axis, v_axis, (rad * 0.92).max(1e-4), 0.70);
            push_ring(add(path[i], scale(t, b * 0.65)), u_axis, v_axis, (rad * 0.72).max(1e-4), 0.82);
            push_ring(add(path[i], scale(t, b * 0.92)), u_axis, v_axis, (rad * 0.42).max(1e-4), 0.92);
        } else {
            push_ring(path[i], u_axis, v_axis, rad, 0.30);
        }
    }

    let circum = TAU * p.start_radius_m;
    let mut tris = Vec::with_capacity(rings.len() * sides * 2);
    let mut side_tris = Vec::with_capacity(rings.len() * sides * 2);
    for r in 0..rings.len() - 1 {
        let v0 = ring_v[r];
        let v1 = ring_v[r + 1];
        for i in 0..sides {
            let j = (i + 1) % sides;
            let u0 = circum * (i as f32 / sides as f32);
            let u1 = circum * ((i + 1) as f32 / sides as f32);
            let a = rings[r][i];
            let b = rings[r][j];
            let c = rings[r + 1][j];
            let d = rings[r + 1][i];
            tris.push([a, b, c]);
            tris.push([a, c, d]);
            side_tris.push([(a, [u0, v0]), (b, [u1, v0]), (c, [u1, v1])]);
            side_tris.push([(a, [u0, v0]), (c, [u1, v1]), (d, [u0, v1])]);
        }
    }

    let start_ring = rings[0].clone();
    let start_uv = ring_uvs[0].clone();
    let end_ring = rings.last().unwrap().clone();
    let end_uv = ring_uvs.last().unwrap().clone();

    Ok(BuiltVolute {
        positions,
        edge_weight,
        tris,
        side_tris,
        start_ring,
        start_uv,
        end_ring,
        end_uv,
    })
}

pub(crate) fn leaf_slang_expr(s: &mut String, p: &LeafParams) {
    writeln!(
        s,
        "      float dp = _rp_box(q - float3(0.0, 0.0, {:.6}), float3({:.6}, {:.6}, {:.6}), {:.6});",
        0.5 * p.height_m,
        0.5 * p.thickness_mm * 0.001,
        0.5 * p.width_m,
        0.5 * p.height_m,
        (0.4 * p.thickness_mm * 0.001).max(0.002)
    )
    .ok();
}

pub(crate) fn volute_slang_expr(s: &mut String, p: &VoluteParams) {
    writeln!(
        s,
        "      float dp = _rp_box(q - float3({:.6}, 0.0, {:.6}), float3({:.6}, {:.6}, {:.6}), {:.6});",
        0.5 * p.stem_reach_m,
        0.5 * p.stem_height_m,
        0.5 * (p.stem_reach_m + p.spiral_radius_m),
        p.start_radius_m,
        0.5 * p.stem_height_m,
        p.end_radius_m
    )
    .ok();
}
