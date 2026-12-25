//! Fewer triangles, and a normal for each side of an edge.

use crate::contour::{Surface, slopes};
use crate::Form;
use meshopt::{SimplifyOptions, VertexDataAdapter};
use rendom_core::Error;
use rendom_core::math::{Vec3, add, cross, dot, scale, sub};
use std::collections::HashMap;

/// Triangles with normals. A corner on an edge stands there once for each side.
#[derive(Debug, Clone, Default)]
pub struct Mesh {
    /// Places of the corners, in metres.
    pub places: Vec<Vec3>,
    /// Outward, one for each corner.
    pub normals: Vec<Vec3>,
    /// Linear light, one for each corner, or none at all.
    pub colours: Vec<Vec3>,
    /// Three corners for each triangle, against the clock seen from outside.
    pub corners: Vec<[u32; 3]>,
    /// For each corner: it closes the thing where another begins, or where its box ends.
    pub(crate) cut: Vec<bool>,
}

impl Mesh {
    /// Lowest and highest corner.
    pub fn space(&self) -> [Vec3; 2] {
        let start = [[f32::MAX; 3], [f32::MIN; 3]];
        self.places.iter().fold(start, |[low, high], place| {
            [std::array::from_fn(|i| low[i].min(place[i])), std::array::from_fn(|i| high[i].max(place[i]))]
        })
    }

    /// Edges that do not go there and back equally often: 0 in a closed surface.
    pub fn open_edges(&self) -> usize {
        let mut known: HashMap<[u32; 3], u32> = HashMap::new();
        let place = |corner: u32, known: &mut HashMap<[u32; 3], u32>| {
            let next = known.len() as u32;
            *known.entry(self.places[corner as usize].map(f32::to_bits)).or_insert(next)
        };
        let mut edges: HashMap<(u32, u32), i32> = HashMap::new();
        for corners in &self.corners {
            let at = corners.map(|corner| place(corner, &mut known));
            for i in 0..3 {
                let (a, b) = (at[i], at[(i + 1) % 3]);
                *edges.entry((a.min(b), a.max(b))).or_default() += if a < b { 1 } else { -1 };
            }
        }
        edges.values().filter(|count| **count != 0).count()
    }
}

/// Takes corners away while the surface moves by no more than `keep` metres, and while a normal turns by no more than some
/// six degrees: on a large triangle a normal that is a little wrong is seen sooner than a place that is.
pub(crate) fn fewer(mesh: &Mesh, keep: f32) -> Mesh {
    if keep <= 0.0 {
        return mesh.clone();
    }
    let indices: Vec<u32> = mesh.corners.as_flattened().to_vec();
    let places = VertexDataAdapter::new(bytemuck::cast_slice(&mesh.places), 12, 0).expect("three floats for each corner");
    // a normal may be six degrees off, a colour a twentieth of the brightest one
    let bright = mesh.colours.as_flattened().iter().copied().fold(1e-6, f32::max);
    let mut weights = vec![10.0 * keep; 3];
    let values: Vec<f32> = match mesh.colours.is_empty() {
        true => mesh.normals.as_flattened().to_vec(),
        false => {
            weights.extend([20.0 * keep / bright; 3]);
            mesh.normals.iter().zip(&mesh.colours).flat_map(|(normal, colour)| normal.iter().chain(colour).copied()).collect()
        }
    };
    let kept = meshopt::simplify_with_attributes_and_locks(
        &indices,
        &places,
        &values,
        &weights,
        4 * weights.len(),
        &vec![false; mesh.places.len()],
        0,
        keep,
        SimplifyOptions::ErrorAbsolute | SimplifyOptions::Permissive,
        None,
    );
    // Each corner of a triangle takes the normal that fits it, out of all that the function has given at this place: the
    // triangles of two sides may have come to share one.
    let key = |place: Vec3| place.map(f32::to_bits);
    let mut given: HashMap<[u32; 3], Vec<u32>> = HashMap::new();
    for (i, place) in mesh.places.iter().enumerate() {
        given.entry(key(*place)).or_default().push(i as u32);
    }
    let mut less = Mesh::default();
    let mut there: HashMap<[u32; 3], Vec<u32>> = HashMap::new();
    let mut faces: Vec<([u32; 3], Vec3)> = kept
        .as_chunks::<3>()
        .0
        .iter()
        .map(|three| {
            let [a, b, c] = three.map(|i| mesh.places[i as usize]);
            (*three, cross(sub(b, a), sub(c, a)))
        })
        .collect();
    // the large ones first, so that a sliver finds the sides that are there
    faces.sort_by(|a, b| dot(b.1, b.1).total_cmp(&dot(a.1, a.1)));
    for (three, normal) in faces {
        let flat = unit(normal);
        less.corners.push(three.map(|old| {
            let place = mesh.places[old as usize];
            let own = there.entry(key(place)).or_default();
            let normal_of = |i: u32| mesh.normals[i as usize];
            let like = |a: &u32, b: &u32| dot(normal_of(*a), flat).total_cmp(&dot(normal_of(*b), flat));
            let from = given[&key(place)].iter().copied().max_by(like).unwrap_or(old);
            let best = normal_of(from);
            // a strip along an edge, thinner than what may move, looks like the side it belongs to
            let best = if dot(best, flat) < 0.5 { flat } else { best };
            let known = own.iter().copied().find(|i| dot(less.normals[*i as usize], best) > 0.999);
            // no larger triangle has this side, so it is none
            let sliver = dot(normal, normal).sqrt() < 1e-3 * keep.max(1e-9);
            let known = known.or_else(|| own.first().copied().filter(|_| sliver));
            known.unwrap_or_else(|| {
                less.places.push(place);
                less.normals.push(best);
                less.colours.extend(mesh.colours.get(from as usize));
                less.cut.push(mesh.cut[old as usize]);
                own.push(less.places.len() as u32 - 1);
                less.places.len() as u32 - 1
            })
        }));
    }
    less
}

fn unit(v: Vec3) -> Vec3 {
    let long = dot(v, v).sqrt();
    if long > 1e-12 { scale(v, 1.0 / long) } else { [0.0; 3] }
}

/// Asks the function for the normals. A little way into each triangle it is known on which side of an edge one stands.
pub(crate) fn with_normals(form: &mut dyn Form, surface: &Surface, cell: f32) -> Result<Mesh, Error> {
    let place = |corner: u32| surface.places[corner as usize];
    let (mut faces, mut areas) = (Vec::new(), Vec::new());
    let mut into = Vec::new();
    for corners in &surface.corners {
        let [a, b, c] = corners.map(place);
        let normal = cross(sub(b, a), sub(c, a));
        faces.push(unit(normal));
        areas.push(0.5 * dot(normal, normal).sqrt());
        let middle = scale(add(a, add(b, c)), 1.0 / 3.0);
        for at in [a, b, c] {
            let way = sub(middle, at);
            let long = dot(way, way).sqrt();
            into.push(add(at, scale(way, (0.2 * cell / long.max(1e-9)).min(0.5))));
        }
    }
    let of_corners = slopes(form, &into, 0.02 * cell)?;
    let of_places = slopes(form, &surface.places, 0.02 * cell)?;
    let mut around: Vec<Vec<(u32, u8)>> = vec![Vec::new(); surface.places.len()];
    for (i, corners) in surface.corners.iter().enumerate() {
        for (k, corner) in corners.iter().enumerate() {
            around[*corner as usize].push((i as u32, k as u8));
        }
    }
    let mut mesh = Mesh { corners: surface.corners.clone(), ..Mesh::default() };
    for (at, own) in around.iter().enumerate() {
        // the function's word counts while it is not against the triangle itself
        let normals: Vec<Vec3> = own
            .iter()
            .map(|(face, k)| {
                let (flat, said) = (faces[*face as usize], unit(of_corners[3 * *face as usize + *k as usize]));
                // that of a sliver is an accident
                let sliver = areas[*face as usize] < 0.01 * cell * cell;
                if surface.cut[at] || (dot(flat, said) < 0.1 && !sliver) { flat } else { said }
            })
            .collect();
        let mut sides: Vec<Vec3> = Vec::new();
        let mut weights: Vec<f32> = Vec::new();
        let mut of = Vec::new();
        for (normal, (face, _)) in normals.iter().zip(own) {
            // 25 degrees
            let near = sides.iter().position(|side| dot(unit(*side), *normal) > 0.906);
            let side = near.unwrap_or_else(|| {
                sides.push([0.0; 3]);
                weights.push(0.0);
                sides.len() - 1
            });
            let weight = areas[*face as usize].min(cell * cell) + 1e-4 * cell * cell;
            sides[side] = add(sides[side], scale(*normal, weight));
            weights[side] += weight;
            of.push(side);
        }
        // a side that only slivers have seen joins the one it is most alike
        let most = weights.iter().copied().fold(0.0, f32::max);
        let light = |side: usize| weights[side] < 0.03 * most;
        let to: Vec<usize> = (0..sides.len())
            .map(|side| {
                let others = (0..sides.len()).filter(|other| !light(*other));
                let like = |other: &usize| dot(unit(sides[*other]), unit(sides[side]));
                if light(side) { others.max_by(|a, b| like(a).total_cmp(&like(b))).unwrap_or(side) } else { side }
            })
            .collect();
        let used: Vec<usize> = (0..sides.len()).filter(|side| to[*side] == *side).collect();
        of.iter_mut().for_each(|side| *side = used.iter().position(|own| *own == to[*side]).unwrap_or(0));
        let mut sides: Vec<Vec3> = used.iter().map(|side| sides[*side]).collect();
        if sides.len() == 1 && !surface.cut[at] {
            let own = unit(of_places[at]);
            if dot(own, unit(sides[0])) > 0.8 {
                sides[0] = own;
            }
        }
        let first = mesh.places.len() as u32;
        for side in sides {
            mesh.places.push(surface.places[at]);
            mesh.normals.push(unit(side));
            mesh.cut.push(surface.cut[at]);
        }
        for ((face, k), side) in own.iter().zip(of) {
            mesh.corners[*face as usize][*k as usize] = first + side as u32;
        }
    }
    Ok(mesh)
}
