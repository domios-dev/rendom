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
    /// For each triangle: it closes the thing where another begins, or where its box ends.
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

/// Takes corners away while the surface moves by no more than `keep` metres.
pub(crate) fn fewer(surface: &Surface, keep: f32) -> Surface {
    let indices: Vec<u32> = surface.corners.as_flattened().to_vec();
    let kept = if keep > 0.0 {
        let bytes = bytemuck::cast_slice(&surface.places);
        let places = VertexDataAdapter::new(bytes, 12, 0).expect("three floats for each corner");
        meshopt::simplify(&indices, &places, 0, keep, SimplifyOptions::ErrorAbsolute, None)
    } else {
        indices
    };
    let mut to = HashMap::new();
    let mut less = Surface::default();
    let mut corner = |old: u32| {
        *to.entry(old).or_insert_with(|| {
            less.places.push(surface.places[old as usize]);
            less.cut.push(surface.cut[old as usize]);
            less.places.len() as u32 - 1
        })
    };
    let corners: Vec<[u32; 3]> = kept.as_chunks::<3>().0.iter().map(|three| three.map(&mut corner)).collect();
    less.corners = corners;
    less
}

fn unit(v: Vec3) -> Vec3 {
    let long = dot(v, v).sqrt();
    if long > 1e-12 { scale(v, 1.0 / long) } else { [0.0; 3] }
}

/// Asks the function for the normals. A little way into each triangle it is known on which side of an edge one stands.
pub(crate) fn with_normals(form: &mut dyn Form, surface: &Surface, cell: f32) -> Result<Mesh, Error> {
    let place = |corner: u32| surface.places[corner as usize];
    let mut faces = Vec::new();
    let mut into = Vec::new();
    for corners in &surface.corners {
        let [a, b, c] = corners.map(place);
        faces.push(unit(cross(sub(b, a), sub(c, a))));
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
    let cut = surface.corners.iter().map(|corners| corners.iter().any(|corner| surface.cut[*corner as usize]));
    let mut mesh = Mesh { corners: surface.corners.clone(), cut: cut.collect(), ..Mesh::default() };
    for (at, own) in around.iter().enumerate() {
        // the function's word counts while it is not against the triangle itself
        let normals: Vec<Vec3> = own
            .iter()
            .map(|(face, k)| {
                let (flat, said) = (faces[*face as usize], unit(of_corners[3 * *face as usize + *k as usize]));
                if surface.cut[at] || dot(flat, said) < 0.5 { flat } else { said }
            })
            .collect();
        let mut sides: Vec<Vec3> = Vec::new();
        let mut of = Vec::new();
        for normal in &normals {
            // 25 degrees
            let near = sides.iter().position(|side| dot(unit(*side), *normal) > 0.906);
            let side = near.unwrap_or_else(|| {
                sides.push([0.0; 3]);
                sides.len() - 1
            });
            sides[side] = add(sides[side], *normal);
            of.push(side);
        }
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
        }
        for ((face, k), side) in own.iter().zip(of) {
            mesh.corners[*face as usize][*k as usize] = first + side as u32;
        }
    }
    Ok(mesh)
}
