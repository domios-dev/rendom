use super::{Enclosure, Surface, What};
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
    winding: OnceLock<Enclosure>,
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
        let flat = mesh.size().contains(&0.0);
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
                loosened(Aabb::new(a.min(b).min(c), a.max(b).max(c)))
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
        let winding = OnceLock::new();
        if cuts.iter().any(Option::is_some) {
            winding.set(Enclosure::Cut).unwrap();
        } else if flat {
            winding.set(Enclosure::Open).unwrap();
        }
        Some(Self {
            tree: Bvh::from_leaves(BvhBuildStrategy::Binned, &bounds),
            corners,
            indices: mesh.triangles,
            parts,
            names,
            cuts,
            masks,
            uv,
            winding,
        })
    }

    pub fn enclosure(&self) -> Enclosure {
        *self.winding.get_or_init(|| self.closed_shell())
    }

    pub fn inside(&self, ray: &Ray) -> Option<(f32, Vector, usize)> {
        if ray.origin.abs().max_element() >= 0.5 {
            return None;
        }
        let direction = self.enclosure().outward()?;
        let projected = ProjectedRay::new(ray);
        let long = lengthened(ray);
        let mut crossings: Vec<_> = self
            .tree
            .leaves(|node| node.cast_ray(&long, f32::MAX) < f32::MAX)
            .filter_map(|leaf| {
                let [a, b, c] = self.triangle(leaf as usize);
                let (share, _) = projected.hit([a, b, c])?;
                let normal = (b - a).cross(c - a) * direction;
                let sign = if ray.dir.dot(normal) > 0.0 { 1 } else { -1 };
                (share > 0.0).then_some((share, normal, self.parts[leaf as usize] as usize, sign))
            })
            .collect();
        crossings.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut winding = 0;
        // Faces sharing an edge can report the same crossing twice. Count each sign
        // once at that distance, and cancel a grazing touch with both signs.
        let mut at = 0;
        while let Some(&(share, _, _, _)) = crossings.get(at) {
            let end = at + crossings[at..].partition_point(|entry| entry.0 <= share.next_up());
            let mut inwards = false;
            let mut outwards = false;
            for entry in &crossings[at..end] {
                inwards |= entry.3 < 0;
                outwards |= entry.3 > 0;
            }
            winding += i32::from(outwards) - i32::from(inwards);
            at = end;
        }
        if winding == 0 {
            return None;
        }
        crossings
            .into_iter()
            .find(|entry| entry.3 > 0)
            .map(|(share, up, part, _)| (share, up, part))
    }

    fn closed_shell(&self) -> Enclosure {
        // Weld matching positions across material and normal seams for the edge test.
        let key = |p: Vector| p.to_array().map(|x| if x == 0.0 { 0 } else { x.to_bits() });
        let mut edges = HashMap::new();
        let mut volume = 0.0_f64;
        for index in 0..self.indices.len() {
            let points = self.triangle(index);
            let [[ax, ay, az], [bx, by, bz], [cx, cy, cz]] =
                points.map(|p| p.to_array().map(f64::from));
            volume +=
                ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx);
            let [a, b, c] = points.map(key);
            for (p, q) in [(a, b), (b, c), (c, a)] {
                let (edge, turn) = if p < q { ((p, q), 1_i32) } else { ((q, p), -1) };
                let (uses, net) = edges.entry(edge).or_insert((0_u32, 0_i32));
                *uses += 1;
                *net += turn;
            }
        }
        if volume != 0.0 && edges.values().all(|&(uses, net)| uses == 2 && net == 0) {
            if volume < 0.0 {
                Enclosure::Reversed
            } else {
                Enclosure::Closed
            }
        } else {
            Enclosure::Open
        }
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
        let projected = ProjectedRay::new(ray);
        cast_tree(&self.tree, ray, most.next_up(), |leaf, limit| {
            let index = leaf as usize;
            let [a, b, c] = self.triangle(index);
            let (share, weights) = projected.hit([a, b, c])?;
            if share > most || share >= limit || !self.there(index, weights) {
                return None;
            }
            let normal = (b - a).cross(c - a);
            let side = self
                .enclosure()
                .outward()
                .unwrap_or_else(|| if normal.dot(ray.dir) > 0.0 { -1.0 } else { 1.0 });
            let surface = Surface::new(
                share,
                normal * side,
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

/// Makes room for the rounding of a slab test, so that a ray along the border of two boxes meets one of them.
pub fn loosened(bounds: Aabb) -> Aabb {
    let far = bounds.mins.abs().max(bounds.maxs.abs());
    let room = Vector::splat(far.max_element() * 1e-6);
    Aabb::new(bounds.mins - room, bounds.maxs + room)
}

const LONG: f32 = (1 << 20) as f32;

/// The tree reads a direction of zero as one over epsilon: a ray straight down, a little inside the border of a box, then
/// counts as beside it, the further away it starts the more. A longer direction moves that error below one rounding step.
fn lengthened(ray: &Ray) -> Ray {
    Ray::new(ray.origin, ray.dir * LONG)
}

/// Asks a tree along a ray, in shares of `ray.dir`.
pub fn cast_tree(tree: &Bvh, ray: &Ray, most: f32, leaf: impl Fn(u32, f32) -> Option<f32>) {
    tree.cast_ray(&lengthened(ray), most / LONG, |index, limit| {
        leaf(index, limit * LONG).map(|share| share / LONG)
    });
}

/// Shear onto the plane perpendicular to the ray's dominant axis. Shared edge
/// tests depend only on the two edge vertices, with reversed order negating them.
struct ProjectedRay {
    origin: [f64; 3],
    axes: [usize; 3],
    shear: [f64; 2],
    inverse: f64,
}

impl ProjectedRay {
    fn new(ray: &Ray) -> Self {
        let dir = ray.dir.to_array().map(f64::from);
        let z = (0..3)
            .max_by(|&a, &b| dir[a].abs().total_cmp(&dir[b].abs()))
            .unwrap();
        let [x, y] = [(z + 1) % 3, (z + 2) % 3];
        let inverse = dir[z].recip();
        Self {
            origin: ray.origin.to_array().map(f64::from),
            axes: [x, y, z],
            shear: [dir[x] * inverse, dir[y] * inverse],
            inverse,
        }
    }

    fn hit(&self, triangle: [Vector; 3]) -> Option<(f32, [f32; 3])> {
        let [i, j, k] = self.axes;
        let project = |p: Vector| {
            let p = p.to_array();
            let z = f64::from(p[k]) - self.origin[k];
            [
                f64::from(p[i]) - self.origin[i] - self.shear[0] * z,
                f64::from(p[j]) - self.origin[j] - self.shear[1] * z,
                z,
            ]
        };
        let [a, b, c] = triangle.map(project);
        let edge = |p: [f64; 3], q: [f64; 3]| p[0] * q[1] - p[1] * q[0];
        let [u, v, w] = [edge(b, c), edge(c, a), edge(a, b)];
        if (u < 0.0 || v < 0.0 || w < 0.0) && (u > 0.0 || v > 0.0 || w > 0.0) {
            return None;
        }
        let area = u + v + w;
        if area == 0.0 {
            return None;
        }
        let share = ((u * a[2] + v * b[2] + w * c[2]) / area) * self.inverse;
        (share >= 0.0).then_some((share as f32, [u, v, w].map(|weight| (weight / area) as f32)))
    }
}
