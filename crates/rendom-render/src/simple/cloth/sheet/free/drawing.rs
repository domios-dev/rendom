//! Refine only the surface sent to the renderer. The solver keeps its cage.

use super::{
    BTreeMap, BTreeSet, BoneMatrix, IDENTITY_BONE, Joint, Mesh, Object, SkinWeight, UP, Vec3, add,
    cross, dot, frame_from_axes, invert_rigid, mix, mul_bone, normals, scale, sub, unit,
};
use rendom_mesh::{BoneNode, Corner, Skeleton};

type Stencil = Vec<(usize, f32)>;

#[derive(Clone, Copy)]
struct Vertex {
    joint: usize,
    uv: [f32; 2],
    colour: [f32; 4],
    pattern: Vec3,
}

impl Vertex {
    fn middle(self, other: Self, joint: usize) -> Self {
        Self {
            joint,
            uv: std::array::from_fn(|i| (self.uv[i] + other.uv[i]) * 0.5),
            colour: std::array::from_fn(|i| (self.colour[i] + other.colour[i]) * 0.5),
            pattern: mix(self.pattern, other.pattern, 0.5),
        }
    }
}

struct Topology {
    faces: Vec<[Vertex; 3]>,
    parts: Vec<rendom_mesh::Part>,
    stencils: Vec<Stencil>,
    linear: Vec<Stencil>,
    creases: BTreeSet<[usize; 2]>,
    fixed: BTreeSet<usize>,
}

fn edge(a: usize, b: usize) -> [usize; 2] {
    [a.min(b), a.max(b)]
}

fn at(stencil: &Stencil, points: &[Vec3]) -> Vec3 {
    stencil
        .iter()
        .fold([0.0; 3], |p, &(i, w)| add(p, scale(points[i], w)))
}

fn blend(stencils: &[Stencil], terms: impl IntoIterator<Item = (usize, f32)>) -> Stencil {
    let mut result = BTreeMap::new();
    for (i, w) in terms {
        for &(j, step) in &stencils[i] {
            *result.entry(j).or_insert(0.0) += w * step;
        }
    }
    result.into_iter().collect()
}

impl Topology {
    fn refine(&mut self, rest: &[Vec3]) {
        let mut edges = BTreeMap::<[usize; 2], Vec<usize>>::new();
        let mut neighbours = vec![Vec::new(); self.stencils.len()];
        for [a, b, c] in self.faces.iter().map(|face| face.map(|p| p.joint)) {
            for (p, q, o) in [(a, b, c), (b, c, a), (c, a, b)] {
                if p != q {
                    edges.entry(edge(p, q)).or_default().push(o);
                }
            }
        }
        let rest: Vec<_> = self.stencils.iter().map(|s| at(s, rest)).collect();
        for (&[a, b], side) in &edges {
            neighbours[a].push(b);
            neighbours[b].push(a);
            let crease = match side.as_slice() {
                &[c, d] => {
                    let axis = sub(rest[b], rest[a]);
                    let n = unit(cross(axis, sub(rest[c], rest[a])), UP);
                    let m = unit(cross(sub(rest[d], rest[a]), axis), UP);
                    dot(n, m) < 0.92
                }
                _ => true,
            };
            if crease {
                self.creases.insert([a, b]);
            }
        }
        let mut sharp: BTreeSet<_> = self.creases.iter().flatten().copied().collect();
        sharp.extend(&self.fixed);
        let mut stencils: Vec<_> = neighbours
            .iter()
            .enumerate()
            .map(|(i, near)| {
                if sharp.contains(&i) || near.is_empty() {
                    return self.stencils[i].clone();
                }
                // Conservatively round the cage corners without shrinking its
                // boundary or moving an authored crease or pin.
                blend(
                    &self.stencils,
                    std::iter::once((i, 0.78))
                        .chain(near.iter().map(|&j| (j, 0.22 / near.len() as f32))),
                )
            })
            .collect();
        let mut linear = self.linear.clone();
        let mut creases = BTreeSet::new();
        let mut mids = BTreeMap::new();
        for (&[a, b], side) in &edges {
            let next = stencils.len();
            let stencil = match side.as_slice() {
                &[c, d] if !self.creases.contains(&[a, b]) => {
                    blend(&self.stencils, [(a, 0.40), (b, 0.40), (c, 0.10), (d, 0.10)])
                }
                _ => {
                    creases.extend([edge(a, next), edge(next, b)]);
                    blend(&self.stencils, [(a, 0.5), (b, 0.5)])
                }
            };
            stencils.push(stencil);
            linear.push(blend(&self.linear, [(a, 0.5), (b, 0.5)]));
            mids.insert([a, b], next);
        }
        let mut faces = Vec::with_capacity(self.faces.len() * 4);
        for &[a, b, c] in &self.faces {
            let mid = |p: Vertex, q: Vertex| {
                if p.joint == q.joint {
                    p
                } else {
                    p.middle(q, mids[&edge(p.joint, q.joint)])
                }
            };
            let [u, v, w] = [mid(a, b), mid(b, c), mid(c, a)];
            faces.extend([[a, u, w], [u, b, v], [w, v, c], [u, v, w]]);
        }
        for part in &mut self.parts {
            part.first *= 4;
            part.count *= 4;
        }
        self.faces = faces;
        self.stencils = stencils;
        self.linear = linear;
        self.creases = creases;
    }
}

pub(super) struct Drawing {
    stencils: Vec<Stencil>,
    linear: Vec<Stencil>,
    faces: Vec<[usize; 3]>,
    bind: Vec<(usize, BoneMatrix)>,
}

impl Drawing {
    pub(super) fn new(
        mesh: &Mesh,
        object: &Object,
        rest: &[Vec3],
        ids: &[usize],
        fixed: BTreeSet<usize>,
    ) -> Result<(Self, Mesh), rendom_core::Error> {
        let mut topology = Topology {
            faces: mesh
                .triangles
                .iter()
                .map(|face| {
                    face.map(|n| {
                        let i = n as usize;
                        let corner = mesh.corners[i];
                        Vertex {
                            joint: ids[i],
                            uv: corner.uv,
                            colour: corner.colour,
                            pattern: mesh.patterns.get(i).copied().unwrap_or(corner.place),
                        }
                    })
                })
                .collect(),
            parts: mesh.parts.clone(),
            stencils: (0..rest.len()).map(|i| vec![(i, 1.0)]).collect(),
            linear: (0..rest.len()).map(|i| vec![(i, 1.0)]).collect(),
            creases: BTreeSet::new(),
            fixed,
        };
        topology.refine(rest);
        topology.refine(rest);
        let total = topology.stencils.len();
        if total > usize::from(u16::MAX) {
            return Err(super::error(
                "the refined cloth drawing has too many vertices",
            ));
        }
        let points: Vec<_> = topology.stencils.iter().map(|s| at(s, rest)).collect();
        let faces: Vec<_> = topology
            .faces
            .iter()
            .map(|face| face.map(|p| p.joint))
            .collect();
        let normals = normals(&faces, &points);
        let mut peer: Vec<_> = (0..total).collect();
        for &[a, b, c] in &faces {
            if a != b && b != c && c != a {
                peer[a] = b;
                peer[b] = c;
                peer[c] = a;
            }
        }
        let bind = points
            .iter()
            .zip(&normals)
            .zip(&peer)
            .map(|((&p, &normal), &other)| {
                (
                    other,
                    invert_rigid(&frame_from_axes(p, normal, sub(points[other], p))),
                )
            })
            .collect();
        let mut drawing = mesh.clone();
        drawing.corners.clear();
        drawing.patterns.clear();
        drawing.triangles.clear();
        drawing.parts = topology.parts;
        let size = rendom_mesh::safe_mesh_size(mesh.size());
        let mut weights = Vec::new();
        for part in &mut drawing.parts {
            let first = part.first as usize;
            let last = first + part.count as usize;
            part.first = drawing.triangles.len() as u32;
            for side in [1.0, -1.0] {
                for &face in &topology.faces[first..last] {
                    let mut triangle = face.map(|v| {
                        let normal = scale(normals[v.joint], side);
                        let offset = std::array::from_fn(|axis| {
                            0.0007 * normal[axis] * size[axis] / object.size[axis].max(1e-4)
                        });
                        let out = drawing.corners.len() as u32;
                        drawing.corners.push(Corner {
                            place: add(points[v.joint], offset),
                            normal,
                            uv: v.uv,
                            colour: v.colour,
                        });
                        if !mesh.patterns.is_empty() {
                            drawing.patterns.push(v.pattern);
                        }
                        weights.push(SkinWeight {
                            joints: [v.joint as u16, 0, 0, 0],
                            weights: [1.0, 0.0, 0.0, 0.0],
                        });
                        out
                    });
                    if side < 0.0 {
                        triangle.swap(1, 2);
                    }
                    drawing.triangles.push(triangle);
                }
            }
            part.count *= 2;
        }
        let name = |i| format!("sheet_draw_{i}");
        drawing.skeleton = Some(Skeleton {
            nodes: (0..total)
                .map(|i| BoneNode {
                    name: name(i),
                    parent: None,
                    translation: [0.0; 3],
                    rotation: rendom_core::math::UPRIGHT,
                    scale: [1.0; 3],
                    matrix: None,
                })
                .collect(),
            joints: (0..total)
                .map(|i| Joint {
                    name: name(i),
                    node: i as u32,
                    inverse_bind: IDENTITY_BONE,
                })
                .collect(),
            rest_places: drawing.corners.iter().map(|c| c.place).collect(),
            rest_normals: drawing.corners.iter().map(|c| c.normal).collect(),
            weights,
            clips: Vec::new(),
            skin_mode: Default::default(),
        });
        Ok((
            Self {
                stencils: topology.stencils,
                linear: topology.linear,
                faces,
                bind,
            },
            drawing,
        ))
    }

    pub(super) fn pose(&self, cage: &[Vec3], contact: f32, output: &mut Vec<BoneMatrix>) {
        let points: Vec<_> = match contact {
            0.0 => self.stencils.iter().map(|s| at(s, cage)).collect(),
            1.0 => self.linear.iter().map(|s| at(s, cage)).collect(),
            _ => self
                .stencils
                .iter()
                .zip(&self.linear)
                .map(|(s, l)| mix(at(s, cage), at(l, cage), contact))
                .collect(),
        };
        let normal = normals(&self.faces, &points);
        output.extend(self.bind.iter().enumerate().map(|(i, &(other, inverse))| {
            mul_bone(
                &frame_from_axes(points[i], normal[i], sub(points[other], points[i])),
                &inverse,
            )
        }));
    }
}
