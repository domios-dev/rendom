use crate::maps::{
    Baked, EMPTY, Maps, atlas_texels, byte, corners, encode, finish, normal, place, tangent,
};
use crate::refused;
use rendom_core::Error;
use rendom_core::math::{Vec3, add, cross, dot, normalize, scale, sub};
use rendom_mesh::Mesh;
use serde::Serialize;
use std::path::Path;

pub type VectorSampler<'a> = dyn FnMut(&[Vec3]) -> Result<Vec<Vec3>, Error> + 'a;

pub struct Formula<'a> {
    pub distance: &'a mut dyn FnMut(&[Vec3]) -> Result<Vec<f32>, Error>,
    pub colour: Option<&'a mut VectorSampler<'a>>,
    pub pattern: Option<&'a mut VectorSampler<'a>>,
    /// Vector added to mesh coordinates to reach function coordinates.
    pub origin: Vec3,
}

#[derive(Serialize)]
pub struct FormulaMaps {
    pub maps: Maps,
    pub missed_texels: usize,
    pub search_m: f32,
    pub gradient_step_m: f32,
}

struct Spot {
    at: usize,
    base: Vec3,
    normal: Vec3,
    bevel_weight: f32,
    face: u32,
    point: Vec3,
}

const TETRA: [Vec3; 4] = [
    [1.0, -1.0, -1.0],
    [-1.0, -1.0, 1.0],
    [-1.0, 1.0, -1.0],
    [1.0, 1.0, 1.0],
];

fn tetra_grad(d: &[f32], step: f32) -> (f32, Vec3) {
    let center = 0.25 * (d[0] + d[1] + d[2] + d[3]);
    let mut g = [0.0_f32; 3];
    for (k, &v) in TETRA.iter().zip(d) {
        g[0] += k[0] * v;
        g[1] += k[1] * v;
        g[2] += k[2] * v;
    }
    let inv = 0.25 / step.max(1.0e-7);
    (center, [g[0] * inv, g[1] * inv, g[2] * inv])
}

pub fn formula_maps(
    light: &Mesh,
    size: u32,
    padding: u32,
    folder: &Path,
    mut formula: Formula<'_>,
) -> Result<(Mesh, FormulaMaps), Error> {
    let texels = atlas_texels(light, size)?;
    let span = light.size().into_iter().fold(0.0, f32::max);
    let search = (0.025 * span).min(0.035);
    let ao_radius = 0.08 * span;
    let eps = (span / (8.0 * size as f32)).max(1.0e-6);
    // Wider gradient step isolates macro shape orientation from fine surface relief/grain.
    let macro_eps = (0.032 * span).clamp(0.018, 0.045);
    let bounds = [
        light.bounds[0].map(|v| v - search),
        light.bounds[1].map(|v| v + search),
    ];
    let mut baked = vec![None; texels.len()];
    let mut missed = 0;
    for (part, slab) in texels.chunks(32_768).enumerate() {
        let mut spots: Vec<_> = slab
            .iter()
            .enumerate()
            .filter(|(_, t)| t.face != EMPTY)
            .map(|(i, t)| {
                let face = corners(light, t.face);
                let base = add(place(face, t.weight), formula.origin);
                let n = normal(face, t.weight);
                // Detect bevel/curved faces from how much the three corner normals turn across the face.
                let min_tri_ndot = dot(face[0].normal, face[1].normal)
                    .min(dot(face[1].normal, face[2].normal))
                    .min(dot(face[2].normal, face[0].normal));
                let bevel_weight = ((1.0 - min_tri_ndot) / 0.015).clamp(0.0, 1.0);
                Spot {
                    at: part * 32_768 + i,
                    base,
                    normal: n,
                    bevel_weight,
                    face: t.face,
                    point: base,
                }
            })
            .collect();
        if spots.is_empty() {
            continue;
        }
        // Sample initial signed distance at mesh surface to identify texels buried inside part joints.
        let base_pts: Vec<_> = spots.iter().map(|s| s.base).collect();
        let base_dists = ask_distance(formula.distance, &base_pts)?;

        // 3D nearest-point projection onto the SDF zero-level surface via bounded gradient descent
        // (4 tetrahedral samples per step: finds the true nearest surface point around bevels and corners).
        let proj_step = (eps * 2.0).max(2.0e-5);
        for _ in 0..3 {
            let ask: Vec<_> = spots
                .iter()
                .flat_map(|spot| {
                    TETRA.map(|k| add(spot.point, scale(k, proj_step)))
                })
                .collect();
            let distance = ask_distance(formula.distance, &ask)?;
            for (spot, d) in spots.iter_mut().zip(distance.chunks_exact(4)) {
                let (val, grad) = tetra_grad(d, proj_step);
                let g2 = dot(grad, grad);
                if g2 >= 0.0025 {
                    let step = scale(grad, val / g2);
                    let candidate = sub(spot.point, step);
                    let delta = sub(candidate, spot.base);
                    let dist = dot(delta, delta).sqrt();
                    spot.point = if dist > search {
                        add(spot.base, scale(delta, search / dist))
                    } else {
                        candidate
                    };
                }
            }
        }

        let points: Vec<_> = spots.iter().map(|s| s.point).collect();
        let questions: Vec<_> = points
            .iter()
            .flat_map(|&p| {
                let offset = |axis, sign| {
                    let mut q = p;
                    q[axis] += sign * eps;
                    q
                };
                [
                    p,
                    offset(0, -1.0),
                    offset(0, 1.0),
                    offset(1, -1.0),
                    offset(1, 1.0),
                    offset(2, -1.0),
                    offset(2, 1.0),
                ]
            })
            .collect();
        let values = ask_distance(formula.distance, &questions)?;

        // Coarse SDF normal at each nearest point separates macro bevels from fine grain/relief.
        let macro_questions: Vec<_> = points
            .iter()
            .flat_map(|&p| TETRA.map(|k| add(p, scale(k, macro_eps))))
            .collect();
        let macro_values = ask_distance(formula.distance, &macro_questions)?;

        let mut solved_flags = Vec::with_capacity(spots.len());
        let mut fine_aligns = Vec::with_capacity(spots.len());
        let normals: Vec<_> = spots
            .iter()
            .zip(values.chunks_exact(7))
            .zip(macro_values.chunks_exact(4))
            .map(|((spot, d), md)| {
                let g = [d[2] - d[1], d[4] - d[3], d[6] - d[5]];
                let solved = dot(g, g) > 1e-14 && d[0].abs() <= 4.0 * eps;
                solved_flags.push(solved);
                if !solved {
                    missed += 1;
                    fine_aligns.push(0.0_f32);
                    return spot.normal;
                }
                let n_fine = normalize(g);
                let align = dot(n_fine, spot.normal);
                fine_aligns.push(align);

                let (_, mg) = tetra_grad(md, macro_eps);
                let n_macro = if dot(mg, mg) > 1e-12 {
                    normalize(mg)
                } else {
                    n_fine
                };

                // High-frequency fine perturbation (stone grain / micro-relief) in the mesh tangent plane.
                let raw_delta = sub(n_fine, n_macro);
                let mut delta_t = sub(raw_delta, scale(spot.normal, dot(raw_delta, spot.normal)));
                let dlen = dot(delta_t, delta_t).sqrt();
                if dlen > 0.28 {
                    delta_t = scale(delta_t, 0.28 / dlen);
                }

                let proj_vec = sub(spot.point, spot.base);
                let proj_dist = dot(proj_vec, proj_vec).sqrt();
                let detail_w = ((align - 0.50) / 0.25).clamp(0.0, 1.0)
                    * (1.0 - (proj_dist / (0.018 * span).max(0.014))).clamp(0.0, 1.0);
                let n_detail_only = normalize(add(spot.normal, scale(delta_t, detail_w)));

                // On bevels: keep the clean mesh normal and add only the fine formula detail.
                // On flat interiors close to the SDF: blend in the full fine SDF normal smoothly.
                let full_w = (1.0 - spot.bevel_weight)
                    * ((align - 0.88) / 0.08).clamp(0.0, 1.0)
                    * (1.0 - (proj_dist / (0.010 * span).max(0.008))).clamp(0.0, 1.0);
                let mixed = add(scale(n_detail_only, 1.0 - full_w), scale(n_fine, full_w));
                let out_n = if dot(mixed, mixed) > 1e-12 {
                    normalize(mixed)
                } else {
                    spot.normal
                };
                // Guard against normal flipping into the mesh surface (causes black crumbs at joints).
                if dot(out_n, spot.normal) < 0.70 {
                    let t_part = sub(out_n, scale(spot.normal, dot(out_n, spot.normal)));
                    let t_len = dot(t_part, t_part).sqrt();
                    if t_len > 1e-6 {
                        normalize(add(scale(spot.normal, 0.75), scale(t_part, 0.66 / t_len)))
                    } else {
                        spot.normal
                    }
                } else {
                    out_n
                }
            })
            .collect();
        let mut ao = ambient(formula.distance, &points, &normals, ao_radius, eps)?;
        // Prevent pitch-black AO crumbs where a part's seam sits slightly inside another part's SDF.
        for (i, slot) in ao.iter_mut().enumerate() {
            if !solved_flags[i] || fine_aligns[i] < 0.55 || base_dists[i] < -2.0 * eps {
                *slot = (*slot).max(196);
            }
        }
        let colours = vectors(formula.colour.as_deref_mut(), &points)?;
        let patterns = vectors(formula.pattern.as_deref_mut(), &points)?;
        for (i, spot) in spots.iter().enumerate() {
            let d = &values[7 * i..7 * i + 7];
            let solved = solved_flags[i];
            let surface = normals[i];
            let (t, b) = tangent(corners(light, spot.face), spot.normal);
            let projected = if solved { points[i] } else { spot.base };
            let disp = sub(projected, spot.base);
            let signed_height = dot(disp, spot.normal);
            let position = std::array::from_fn(|j| {
                byte(
                    (projected[j] - formula.origin[j] - bounds[0][j])
                        / (bounds[1][j] - bounds[0][j]).max(eps),
                )
            });
            let colour = colours.as_ref().map_or_else(
                || {
                    let face = corners(light, spot.face);
                    std::array::from_fn(|j| dot(face.map(|c| c.colour[j]), texels[spot.at].weight))
                },
                |v| v[i],
            );
            let frame = [dot(t, surface), dot(b, surface), dot(spot.normal, surface)]
                .map(|v| byte(0.5 * (v + 1.0)));
            let gradient = dot(
                [d[2] - d[1], d[4] - d[3], d[6] - d[5]],
                [d[2] - d[1], d[4] - d[3], d[6] - d[5]],
            )
            .sqrt()
                / (2.0 * eps);
            let laplace = (d[1..].iter().sum::<f32>() - 6.0 * d[0]) / (eps * eps);
            let surface_curvature = if solved {
                (laplace / gradient.max(0.05)).clamp(-1.0 / eps, 1.0 / eps)
            } else {
                0.0
            };
            let [r, g, blue] = colour.map(encode);
            let [nx, ny, nz] = frame;
            let [px, py, pz] = position;
            baked[spot.at] = Some(Baked {
                pixels: [
                    [r, g, blue, 255],
                    [nx, ny, nz, 255],
                    [ao[i]; 4],
                    [px, py, pz, 255],
                    [1, 0, 0, 255],
                    [255, 230, 0, 255],
                ],
                distance: if solved { dot(disp, disp).sqrt() } else { 0.0 },
                height: if solved { signed_height } else { 0.0 },
                curvature: surface_curvature,
                pattern: patterns.as_ref().map(|values| values[i]),
            });
            if let Some(sample) = &mut baked[spot.at] {
                sample.pixels[2][3] = 255;
            }
        }
    }
    let covered = baked.iter().flatten().count();
    let (mesh, maps) = finish(
        light, size, padding, folder, &baked, covered, missed, 0, ao_radius, bounds, true,
    )?;
    Ok((
        mesh,
        FormulaMaps {
            maps,
            missed_texels: missed,
            search_m: search,
            gradient_step_m: eps,
        },
    ))
}

/// Project a resampled surface to a signed-distance formula in batches.
pub fn project_formula(
    distance: &mut dyn FnMut(&[Vec3]) -> Result<Vec<f32>, Error>,
    points: &[Vec3],
    normals: &[Vec3],
    origin: Vec3,
    limit: f32,
) -> Result<Vec<Vec3>, Error> {
    let eps = (0.02 * limit).max(1.0e-5);
    let mut height = vec![0.0_f32; points.len()];
    let base: Vec<_> = points.iter().map(|&p| add(p, origin)).collect();
    for _ in 0..5 {
        let q: Vec<_> = base
            .iter()
            .zip(normals)
            .zip(&height)
            .flat_map(|((&p, &n), &h)| [0.0, -eps, eps].map(|d| add(p, scale(n, h + d))))
            .collect();
        if q.is_empty() {
            break;
        }
        let d = ask_distance(distance, &q)?;
        for (h, d) in height.iter_mut().zip(d.chunks_exact(3)) {
            let slope = (d[2] - d[1]) / (2.0 * eps);
            if slope > 0.15 {
                *h = (*h - d[0] / slope).clamp(-limit, limit);
            }
        }
    }
    Ok(points
        .iter()
        .zip(normals)
        .zip(height)
        .map(|((&p, &n), h)| add(p, scale(n, h)))
        .collect())
}

fn vectors(f: Option<&mut VectorSampler<'_>>, points: &[Vec3]) -> Result<Option<Vec<Vec3>>, Error> {
    let Some(f) = f else {
        return Ok(None);
    };
    let values = f(points)?;
    if values.len() != points.len() || values.iter().flatten().any(|v| !v.is_finite()) {
        return Err(refused(
            "a formula sampler returned non-finite values or the wrong number of samples",
            "check the colour and pattern functions",
        ));
    }
    Ok(Some(values))
}

fn ask_distance(
    f: &mut dyn FnMut(&[Vec3]) -> Result<Vec<f32>, Error>,
    points: &[Vec3],
) -> Result<Vec<f32>, Error> {
    let values = f(points)?;
    if values.len() != points.len() || values.iter().any(|v| !v.is_finite()) {
        return Err(refused(
            "the distance formula returned non-finite values or the wrong number of samples",
            "check the distance function",
        ));
    }
    Ok(values)
}

fn ambient(
    field: &mut dyn FnMut(&[Vec3]) -> Result<Vec<f32>, Error>,
    points: &[Vec3],
    normals: &[Vec3],
    radius: f32,
    eps: f32,
) -> Result<Vec<u8>, Error> {
    const RAYS: usize = 6;
    let mut state: Vec<_> = points
        .iter()
        .zip(normals)
        .flat_map(|(&p, &n)| {
            let tangent = normalize(cross(
                if n[2].abs() < 0.85 {
                    [0.0, 0.0, 1.0]
                } else {
                    [1.0, 0.0, 0.0]
                },
                n,
            ));
            let bitangent = cross(n, tangent);
            (0..RAYS).map(move |i| {
                let (s, c) = (i as f32 * 2.3999631).sin_cos();
                let h = (i as f32 + 0.5) / (RAYS as f32);
                let wide = add(scale(tangent, c), scale(bitangent, s));
                let ray = add(scale(wide, h.sqrt()), scale(n, (1.0 - h).sqrt()));
                (add(p, scale(n, 2.0 * eps)), ray, 3.0 * eps, false)
            })
        })
        .collect();
    for _ in 0..5 {
        let rays: Vec<_> = state
            .iter()
            .filter(|s| !s.3 && s.2 < radius)
            .map(|s| add(s.0, scale(s.1, s.2)))
            .collect();
        if rays.is_empty() {
            break;
        }
        let distance = ask_distance(field, &rays)?;
        for (s, clearance) in state
            .iter_mut()
            .filter(|s| !s.3 && s.2 < radius)
            .zip(distance)
        {
            s.3 = clearance < 0.2 * eps;
            s.2 += clearance.max(1.5 * eps);
        }
    }
    Ok(state
        .chunks_exact(RAYS)
        .map(|rays| byte(rays.iter().filter(|s| !s.3).count() as f32 / RAYS as f32))
        .collect())
}
