use super::{Surface, What};
use parry3d::bounding_volume::Aabb;
use parry3d::math::Vector;
use parry3d::partitioning::{Bvh, BvhBuildStrategy};
use parry3d::query::Ray;
use rendom_mesh::{Beyond, Mesh};
use rendom_scene::WorldBox;
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::OnceLock;

pub(super) struct Triangles {
    pub tree: Bvh,
    pub corners: Vec<Vector>,
    pub indices: Vec<[u32; 3]>,
    pub parts: Vec<u32>,
    pub names: Vec<[String; 3]>,
    cuts: Vec<Option<usize>>,
    masks: Vec<Option<Mask>>,
    uv: Vec<[f32; 2]>,
    closed: OnceLock<bool>,
}

struct Mask {
    size: [i64; 2],
    beyond: [Beyond; 2],
    dots: Vec<u8>,
}

impl Triangles {
    pub fn new(mesh: Mesh) -> Option<Self> {
        if mesh.skeleton.is_some()
            || mesh.foliage.is_some()
            || !mesh.moments.is_empty()
            || mesh.triangles.is_empty()
        {
            return None;
        }
        let middle = Vector::from_array(mesh.middle());
        let size = Vector::from_array(rendom_mesh::safe_mesh_size(mesh.size()));
        let corners: Vec<_> = mesh
            .corners
            .iter()
            .map(|corner| {
                ((Vector::from_array(corner.place) - middle) / size)
                    .clamp(Vector::splat(-0.5), Vector::splat(0.5))
            })
            .collect();
        let mut parts = vec![0; mesh.triangles.len()];
        for (i, part) in mesh.parts.iter().enumerate() {
            parts[part.first as usize..(part.first + part.count) as usize].fill(i as u32);
        }
        let bounds: Vec<_> = mesh
            .triangles
            .iter()
            .map(|triangle| {
                let [a, b, c] = triangle.map(|index| corners[index as usize]);
                Aabb::new(a.min(b).min(c), a.max(b).max(c))
            })
            .collect();
        let names = mesh.parts.iter().map(|part| mesh.names(part)).collect();
        let cuts: Vec<_> = mesh
            .parts
            .iter()
            .map(|part| part.cut.then_some(part.material as usize))
            .collect();
        let uv = if cuts.iter().any(Option::is_some) {
            mesh.corners.iter().map(|corner| corner.uv).collect()
        } else {
            Vec::new()
        };
        let masks = mesh
            .materials
            .iter()
            .map(|material| {
                let cut = material.cut?.max(1e-3);
                let paint = material.colour_picture?;
                let picture = &mesh.pictures[paint.picture as usize];
                // The card stores normalized coverage in a byte and bilinearly tests against 0.5.
                let dots = picture
                    .pixels
                    .iter()
                    .skip(3)
                    .step_by(4)
                    .map(|&alpha| {
                        let share = f32::from(alpha) / 255.0 * material.colour[3];
                        (share / cut * 127.5).min(255.0).round() as u8
                    })
                    .collect();
                Some(Mask {
                    size: picture.size.map(i64::from),
                    beyond: paint.beyond,
                    dots,
                })
            })
            .collect();
        Some(Self {
            tree: Bvh::from_leaves(BvhBuildStrategy::Binned, &bounds),
            corners,
            indices: mesh.triangles,
            parts,
            names,
            cuts,
            masks,
            uv,
            closed: OnceLock::new(),
        })
    }

    pub fn cut(&self, part: usize) -> bool {
        self.cuts[part].is_some()
    }

    pub fn inside(&self, ray: &Ray) -> Option<(f32, Vector, usize)> {
        if ray.origin.abs().max_element() >= 0.5 || self.cuts.iter().any(Option::is_some) {
            return None;
        }
        let (index, share) = self.tree.cast_ray(ray, f32::MAX, |leaf, limit| {
            let [a, b, c] = self.triangle(leaf as usize);
            let (share, _) = ray_triangle(ray, a, b, c)?;
            (share < limit).then_some(share)
        })?;
        let [a, b, c] = self.triangle(index as usize);
        let normal = (b - a).cross(c - a);
        (share > 0.0
            && normal.dot(ray.dir) > 0.0
            && *self.closed.get_or_init(|| self.closed_shell()))
        .then_some((share, normal, self.parts[index as usize] as usize))
    }

    fn closed_shell(&self) -> bool {
        // Weld matching positions across material and normal seams for the edge test.
        let key = |p: Vector| p.to_array().map(|x| if x == 0.0 { 0 } else { x.to_bits() });
        let mut edges = HashMap::new();
        for index in 0..self.indices.len() {
            let [a, b, c] = self.triangle(index).map(key);
            for (p, q) in [(a, b), (b, c), (c, a)] {
                let (edge, turn) = if p < q { ((p, q), 1_i32) } else { ((q, p), -1) };
                let (uses, net) = edges.entry(edge).or_insert((0_u32, 0_i32));
                *uses += 1;
                *net += turn;
            }
        }
        edges.values().all(|&(uses, net)| uses == 2 && net == 0)
    }

    pub fn triangle(&self, index: usize) -> [Vector; 3] {
        self.indices[index].map(|corner| self.corners[corner as usize])
    }

    pub fn there(&self, triangle: usize, weights: [f32; 3]) -> bool {
        let Some(material) = self.cuts[self.parts[triangle] as usize] else {
            return true;
        };
        let mask = self.masks[material]
            .as_ref()
            .expect("a cut mesh part has a mask");
        let [a, b, c] = self.indices[triangle].map(|corner| self.uv[corner as usize]);
        let at = [0, 1].map(|i| a[i] * weights[0] + b[i] * weights[1] + c[i] * weights[2]);
        mask.there(at)
    }

    pub fn ray(&self, ray: &Ray, most: f32, space: WorldBox, what: What<'_>) -> Option<Surface> {
        let best = Cell::new(None);
        self.tree.cast_ray(ray, most.next_up(), |leaf, limit| {
            let index = leaf as usize;
            let [a, b, c] = self.triangle(index);
            let (share, weights) = ray_triangle(ray, a, b, c)?;
            if share > most || share >= limit || !self.there(index, weights) {
                return None;
            }
            let surface = Surface::new(
                share,
                (b - a).cross(c - a),
                space,
                what,
                Some(self.parts[index] as usize),
            )?;
            best.set(Some(surface));
            Some(share)
        });
        best.into_inner()
    }
}

impl Mask {
    fn there(&self, uv: [f32; 2]) -> bool {
        let at = [0, 1].map(|i| uv[i] * self.size[i] as f32 - 0.5);
        let [x, y] = at.map(|a| a.floor() as i64);
        let [u, v] = at.map(|a| a - a.floor());
        let sample = |x: i64, y: i64| {
            let xy = [x, y];
            let [x, y] = [0, 1].map(|i| {
                let coord = xy[i];
                let size = self.size[i];
                match self.beyond[i] {
                    Beyond::Repeat => coord.rem_euclid(size),
                    Beyond::Hold => coord.clamp(0, size - 1),
                    Beyond::Mirror => {
                        let own = coord.rem_euclid(2 * size);
                        own.min(2 * size - 1 - own)
                    }
                }
            });
            f32::from(self.dots[(y * self.size[0] + x) as usize])
        };
        let top = sample(x, y) * (1.0 - u) + sample(x + 1, y) * u;
        let bottom = sample(x, y + 1) * (1.0 - u) + sample(x + 1, y + 1) * u;
        top * (1.0 - v) + bottom * v >= 127.5
    }
}

fn ray_triangle(ray: &Ray, a: Vector, b: Vector, c: Vector) -> Option<(f32, [f32; 3])> {
    let ab = b - a;
    let ac = c - a;
    let across = ray.dir.cross(ac);
    let det = ab.dot(across);
    if det == 0.0 {
        return None;
    }
    let from = ray.origin - a;
    let up = from.cross(ab);
    let along = from.dot(across) / det;
    let over = ray.dir.dot(up) / det;
    let share = ac.dot(up) / det;
    (along >= 0.0 && over >= 0.0 && along + over <= 1.0 && share >= 0.0)
        .then_some((share, [1.0 - (along + over), along, over]))
}
