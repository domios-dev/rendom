//! Axial contact queries on rigid meshes. The triangles are indexed in
//! object-space columns once per cut, with exact face heights inside each bin.

use rendom_core::math::{Vec3, cross, rotate, rotate_back, sub};
use rendom_mesh::Mesh;
use rendom_scene::WorldBox;

const CELLS: usize = 24;
pub(super) const CLEARANCE: f32 = 0.005;

pub(super) enum Support {
    Box,
    Mesh(Box<[Projection; 3]>),
}

pub(super) struct Projection {
    triangles: Vec<Face>,
    columns: Vec<Vec<usize>>,
    wide: Vec<usize>,
}

struct Face {
    origin: Vec3,
    u: Vec3,
    v: Vec3,
    inverse_area: f32,
}

#[derive(Clone, Copy)]
struct Hit {
    distance: f32,
    outward: f32,
}

fn cell(coordinate: f32) -> usize {
    (((coordinate + 0.5) * CELLS as f32) as usize).min(CELLS - 1)
}

impl Projection {
    fn new(vertices: &[Vec3], indices: &[[u32; 3]], axis: usize) -> Self {
        let horizontal = (axis + 1) % 3;
        let vertical = (axis + 2) % 3;
        let mut triangles = Vec::new();
        let mut columns = vec![Vec::new(); CELLS * CELLS];
        let mut wide = Vec::new();
        for triangle in indices {
            let [a, b, c] = triangle.map(|index| vertices[index as usize]);
            let u = sub(b, a);
            let v = sub(c, a);
            let area = cross(u, v)[axis];
            if area.abs() < 1e-10 {
                continue;
            }
            let index = triangles.len();
            triangles.push(Face {
                origin: a,
                u,
                v,
                inverse_area: area.recip(),
            });
            let span = |i: usize| cell(a[i].min(b[i]).min(c[i]))..=cell(a[i].max(b[i]).max(c[i]));
            let xs = span(horizontal);
            let ys = span(vertical);
            // Large triangles would otherwise be repeated through most bins.
            if (xs.end() - xs.start() + 1) * (ys.end() - ys.start() + 1) > 32 {
                wide.push(index);
            } else {
                for y in ys {
                    for x in xs.clone() {
                        columns[y * CELLS + x].push(index);
                    }
                }
            }
        }
        Self {
            triangles,
            columns,
            wide,
        }
    }

    fn surrounding(&self, point: Vec3, axis: usize, size: f32) -> [Option<Hit>; 2] {
        let x = cell(point[(axis + 1) % 3]);
        let y = cell(point[(axis + 2) % 3]);
        let mut hits: [Option<Hit>; 2] = [None, None];
        for &index in self.columns[y * CELLS + x].iter().chain(&self.wide) {
            let face = &self.triangles[index];
            let delta = sub(point, face.origin);
            let s = cross(delta, face.v)[axis] * face.inverse_area;
            let t = cross(face.u, delta)[axis] * face.inverse_area;
            if s < -1e-6 || t < -1e-6 || s + t > 1.0 + 1e-6 {
                continue;
            }
            let offset = (face.u[axis] * s + face.v[axis] * t - delta[axis]) * size;
            let candidate = Hit {
                distance: offset.abs(),
                outward: face.inverse_area.signum(),
            };
            // At a face, resolve to the air side so adjacent coplanar
            // triangles do not make a point switch sides on successive steps.
            let side = usize::from(if offset.abs() < 1e-7 {
                candidate.outward < 0.0
            } else {
                offset > 0.0
            });
            if hits[side].is_none_or(|hit| candidate.distance < hit.distance) {
                hits[side] = Some(candidate);
            }
        }
        hits
    }
}

impl Support {
    pub(super) fn mesh(mesh: &Mesh) -> Self {
        let middle = mesh.middle();
        let size = rendom_mesh::safe_mesh_size(mesh.size());
        let vertices: Vec<_> = mesh
            .corners
            .iter()
            .map(|corner| {
                std::array::from_fn(|axis| (corner.place[axis] - middle[axis]) / size[axis])
            })
            .collect();
        Self::Mesh(Box::new(std::array::from_fn(|axis| {
            Projection::new(&vertices, &mesh.triangles, axis)
        })))
    }

    pub(super) fn correction(&self, space: &WorldBox, point: Vec3) -> Vec3 {
        self.correction_for(space, point, CLEARANCE)
    }

    pub(super) fn correction_for(&self, space: &WorldBox, point: Vec3, margin: f32) -> Vec3 {
        if space.size.iter().any(|&size| size <= 1e-6) {
            return [0.0; 3];
        }
        let own = rotate_back(space.turn, sub(point, space.middle));
        let margins: Vec3 = std::array::from_fn(|i| space.size[i] * 0.5 + margin - own[i].abs());
        if margins.iter().any(|&margin| margin <= 0.0) {
            return [0.0; 3];
        }
        let correction = match self {
            Self::Box => {
                let axis = (0..3)
                    .rev()
                    .min_by(|&a, &b| margins[a].total_cmp(&margins[b]))
                    .unwrap();
                let mut push = [0.0; 3];
                push[axis] = margins[axis].copysign(own[axis]);
                push
            }
            Self::Mesh(projections) => {
                let site = std::array::from_fn(|i| own[i] / space.size[i]);
                let hits: [[Option<Hit>; 2]; 3] = std::array::from_fn(|axis| {
                    projections[axis].surrounding(site, axis, space.size[axis])
                });
                let enclosed = hits.iter().all(|pair| {
                    matches!(pair, [Some(lo), Some(hi)]
                    if lo.outward < 0.0 && hi.outward > 0.0)
                });
                let mut push = [0.0; 3];
                let mut best = if enclosed { f32::INFINITY } else { margin };
                // On an outside face apply only the contact margin. For
                // points in solid stone, take the shortest axial exit.
                for (axis, pair) in hits.iter().enumerate() {
                    for (side, hit) in pair.iter().enumerate() {
                        let Some(hit) = hit else { continue };
                        let sign = if side == 0 { -1.0 } else { 1.0 };
                        if (hit.outward == sign) == enclosed && hit.distance < best {
                            best = hit.distance;
                            push = [0.0; 3];
                            push[axis] = hit.outward
                                * if enclosed {
                                    hit.distance + margin
                                } else {
                                    margin - hit.distance
                                };
                        }
                    }
                }
                push
            }
        };
        rotate(space.turn, correction)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rendom_core::math::UPRIGHT;
    use rendom_mesh::Corner;

    #[test]
    fn contact_uses_faces_and_leaves_the_space_under_an_overhang_free() {
        let mesh = Mesh {
            corners: [
                [-0.5, -0.5, 0.5],
                [0.5, -0.5, 0.5],
                [-0.5, 0.5, 0.5],
                [-0.5, -0.5, 0.3],
                [0.5, -0.5, 0.3],
                [-0.5, 0.5, 0.3],
            ]
            .map(|place| Corner {
                place,
                ..Corner::default()
            })
            .to_vec(),
            triangles: vec![[0, 1, 2], [3, 5, 4]],
            parts: Vec::new(),
            materials: Vec::new(),
            pictures: Vec::new(),
            bounds: [[-0.5; 3], [0.5; 3]],
            moments: Vec::new(),
            patterns: Vec::new(),
            skeleton: None,
            ignored: Vec::new(),
        };
        let space = WorldBox {
            middle: [2.0, 0.0, 1.0],
            turn: UPRIGHT,
            size: [2.0, 2.0, 1.0],
        };
        let support = Support::mesh(&mesh);
        assert!((support.correction(&space, [2.4, -0.6, 1.502])[2] - 0.003).abs() < 1e-6);
        assert_eq!(support.correction(&space, [2.4, 0.6, 1.502]), [0.0; 3]);
        assert_eq!(support.correction(&space, [2.4, -0.6, 1.1]), [0.0; 3]);
    }
}
