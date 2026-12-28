use crate::maps::{
    Baked, EMPTY, Maps, atlas_texels, byte, corners, encode, finish, normal, place, tangent,
};
use crate::refused;
use rendom_core::Error;
use rendom_core::math::{Vec3, add, cross, dot, normalize, scale};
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
    face: u32,
    height: f32,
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
    let search = 0.035 * span;
    let ao_radius = 0.08 * span;
    let eps = (span / (8.0 * size as f32)).max(1.0e-6);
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
                Spot {
                    at: part * 32_768 + i,
                    base: add(place(face, t.weight), formula.origin),
                    normal: normal(face, t.weight),
                    face: t.face,
                    height: 0.0,
                }
            })
            .collect();
        if spots.is_empty() {
            continue;
        }
        // Newton projection along the low-poly normal, bounded to avoid crossing nearby walls.
        for _ in 0..5 {
            let ask: Vec<_> = spots
                .iter()
                .flat_map(|spot| {
                    [0.0, -eps, eps]
                        .map(|offset| add(spot.base, scale(spot.normal, spot.height + offset)))
                })
                .collect();
            let distance = ask_distance(formula.distance, &ask)?;
            for (spot, d) in spots.iter_mut().zip(distance.chunks_exact(3)) {
                let slope = (d[2] - d[1]) / (2.0 * eps);
                if slope.abs() >= 0.05 {
                    spot.height = (spot.height - d[0] / slope).clamp(-search, search);
                }
            }
        }
        let points: Vec<_> = spots
            .iter()
            .map(|s| add(s.base, scale(s.normal, s.height)))
            .collect();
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
        let normals: Vec<_> = spots
            .iter()
            .zip(values.chunks_exact(7))
            .map(|(spot, d)| {
                let g = [d[2] - d[1], d[4] - d[3], d[6] - d[5]];
                if dot(g, g) > 1e-14 && d[0].abs() <= 3.0 * eps {
                    normalize(g)
                } else {
                    missed += 1;
                    spot.normal
                }
            })
            .collect();
        let ao = ambient(formula.distance, &points, &normals, ao_radius, eps)?;
        let colours = vectors(formula.colour.as_deref_mut(), &points)?;
        let patterns = vectors(formula.pattern.as_deref_mut(), &points)?;
        for (i, spot) in spots.iter().enumerate() {
            let d = &values[7 * i..7 * i + 7];
            let solved = d[0].abs() <= 3.0 * eps;
            let surface = normals[i];
            let (t, b) = tangent(corners(light, spot.face), spot.normal);
            let projected = if solved { points[i] } else { spot.base };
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
                distance: if solved { spot.height.abs() } else { 0.0 },
                height: if solved { spot.height } else { 0.0 },
                curvature: surface_curvature,
                pattern: patterns.as_ref().map(|values| values[i]),
            });
            if let Some(sample) = &mut baked[spot.at] {
                sample.pixels[2][3] = 255;
            }
        }
    }
    let (mesh, maps) = finish(
        light, size, padding, folder, &baked, ao_radius, bounds, true,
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
