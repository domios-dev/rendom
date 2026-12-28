//! A refitted tree of the skinned surfaces underneath the sheet.

use super::*;

const CELL: f32 = 0.024;

#[derive(Clone, Copy)]
struct Vertex {
    position: Vec3,
    weights: SkinWeight,
}

pub(super) struct Surface {
    vertices: Vec<Vertex>,
    triangles: Vec<[usize; 3]>,
    mask: Vec<u8>,
    thighs: Vec<Option<usize>>,
    tree: Vec<Node>,
}

#[derive(Clone, Copy)]
struct Bounds {
    lo: Vec3,
    hi: Vec3,
}

impl Bounds {
    const EMPTY: Self = Self {
        lo: [f32::INFINITY; 3],
        hi: [f32::NEG_INFINITY; 3],
    };

    fn point(p: Vec3) -> Self {
        Self { lo: p, hi: p }
    }

    fn extend(self, other: Self) -> Self {
        Self {
            lo: std::array::from_fn(|i| self.lo[i].min(other.lo[i])),
            hi: std::array::from_fn(|i| self.hi[i].max(other.hi[i])),
        }
    }

    fn near(&self, other: Self, margin: f32) -> bool {
        (0..3).all(|i| self.lo[i] <= other.hi[i] + margin && other.lo[i] <= self.hi[i] + margin)
    }
}

enum Node {
    Leaves(std::ops::Range<usize>),
    Branch(usize, usize),
}

pub(super) struct Posed<'a> {
    surface: &'a Surface,
    previous: Vec<Vec3>,
    vertices: Vec<Vec3>,
    bounds: Vec<Bounds>,
    faces: Vec<MovingFace>,
}

#[derive(Clone, Copy)]
pub(super) struct Hit {
    pub(super) face: usize,
    pub(super) push: Vec3,
    pub(super) normal: Vec3,
    pub(super) travel: Vec3,
}

#[derive(Clone, Copy)]
struct MovingFace {
    current: [Vec3; 3],
    prior: [Vec3; 3],
    bounds: Bounds,
    normal: Vec3,
    old_normal: Vec3,
}

impl MovingFace {
    const EMPTY: Self = Self {
        current: [[0.0; 3]; 3],
        prior: [[0.0; 3]; 3],
        bounds: Bounds::EMPTY,
        normal: [0.0; 3],
        old_normal: [0.0; 3],
    };

    fn new(current: [Vec3; 3], prior: [Vec3; 3]) -> Self {
        let normal = |[a, b, c]: [Vec3; 3]| unit(cross(sub(b, a), sub(c, a)), [0.0; 3]);
        let bounds = current
            .into_iter()
            .chain(prior)
            .fold(Bounds::EMPTY, |all, p| all.extend(Bounds::point(p)));
        Self {
            current,
            prior,
            bounds,
            normal: normal(current),
            old_normal: normal(prior),
        }
    }
}

impl Surface {
    pub(super) fn bind(
        mesh: &Mesh,
        garment: &[Option<usize>],
        points: &[Point],
        skirt_facing: &[f32],
        waist: Vec3,
        thigh_joints: &[usize],
    ) -> Self {
        let skel = mesh.skeleton.as_ref().expect("sheet rig");
        let mut vertices = Vec::new();
        let mut faces = Vec::new();
        let mut seen = BTreeSet::new();
        let mut welded = BTreeMap::new();
        for (part, &facing) in mesh.parts.iter().zip(skirt_facing) {
            let mut mask = 3;
            for index in part.first..part.first + part.count {
                for corner in mesh.triangles[index as usize] {
                    if let Some(point) = garment[corner as usize] {
                        // The fixed top of a garment is a sewn boundary.
                        // The upper coat is still a support for the scarf.
                        mask &= if points[point].scarf { !2 } else { !1 };
                    }
                }
            }
            // Different closed shells in the same part may touch, but distinct
            // material parts must never be welded into a single collider.
            welded.clear();
            for index in part.first..part.first + part.count {
                let corners = mesh.triangles[index as usize].map(|i| i as usize);
                if corners.iter().any(|&i| garment[i].is_some()) {
                    continue;
                }
                let mut face_mask = mask;
                if mask & 1 == 0 && facing > 0.0 {
                    // The unsimulated outer belly is a support for the skirt
                    // as well as the scarf. The sewn edge and lining aren't.
                    let [a, b, c] = corners.map(|i| skel.rest_places[i]);
                    let center = sub(scale(add(a, add(b, c)), 1.0 / 3.0), waist);
                    let normal = cross(sub(b, a), sub(c, a));
                    if center[1] > 0.0 && center[2] > 0.0 && normal[1] > 0.0 {
                        face_mask |= 1;
                    }
                }
                let triangle = corners.map(|i| {
                    let p = skel.rest_places[i];
                    let w = skel.weights[i];
                    let key = p.map(|x| (x / CELL).floor() as i32);
                    *welded.entry(key).or_insert_with(|| {
                        let j = vertices.len();
                        vertices.push(Vertex {
                            position: p,
                            weights: w,
                        });
                        j
                    })
                });
                let [a, b, c] = triangle;
                if a == b || a == c || b == c {
                    continue;
                }
                let mut key = triangle;
                key.sort_unstable();
                if seen.insert(key) {
                    faces.push((triangle, face_mask));
                }
            }
        }
        let mut tree = Vec::new();
        if !faces.is_empty() {
            Self::split(&vertices, &mut faces, &mut tree, 0);
        }
        let (triangles, mask): (Vec<_>, Vec<_>) = faces.into_iter().unzip();
        let thighs = triangles
            .iter()
            .map(|triangle| {
                thigh_joints
                    .iter()
                    .map(|&joint| {
                        let share: f32 = triangle
                            .iter()
                            .flat_map(|&i| {
                                let skin = vertices[i].weights;
                                skin.joints
                                    .into_iter()
                                    .zip(skin.weights)
                                    .filter(move |&(id, _)| id as usize == joint)
                                    .map(|(_, weight)| weight)
                            })
                            .sum();
                        (joint, share)
                    })
                    .filter(|&(_, share)| share >= 1.0)
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(joint, _)| joint)
            })
            .collect();

        Self {
            vertices,
            triangles,
            mask,
            thighs,
            tree,
        }
    }

    fn split(
        vertices: &[Vertex],
        tris: &mut [([usize; 3], u8)],
        tree: &mut Vec<Node>,
        start: usize,
    ) -> usize {
        if tris.len() <= 8 {
            let at = tree.len();
            tree.push(Node::Leaves(start..start + tris.len()));
            return at;
        }
        let centroid = |t: &[usize; 3]| {
            scale(
                add(
                    vertices[t[0]].position,
                    add(vertices[t[1]].position, vertices[t[2]].position),
                ),
                1.0 / 3.0,
            )
        };
        let bounds = tris.iter().fold(Bounds::EMPTY, |b, (t, _)| {
            b.extend(Bounds::point(centroid(t)))
        });
        let width = sub(bounds.hi, bounds.lo);
        let axis = (0..3)
            .max_by(|&a, &b| width[a].total_cmp(&width[b]))
            .unwrap();
        let mid = tris.len() / 2;
        tris.select_nth_unstable_by(mid, |(a, _), (b, _)| {
            centroid(a)[axis].total_cmp(&centroid(b)[axis])
        });
        let (left, right) = tris.split_at_mut(mid);
        let a = Self::split(vertices, left, tree, start);
        let b = Self::split(vertices, right, tree, start + mid);
        let at = tree.len();
        tree.push(Node::Branch(a, b));
        at
    }

    pub(super) fn pose(&self, sample: &Sample, mesh: &Mesh) -> Posed<'_> {
        let n = self.vertices.len();
        let mut posed = Posed {
            surface: self,
            vertices: vec![[0.; 3]; n],
            previous: vec![[0.; 3]; n],
            bounds: vec![Bounds::EMPTY; self.tree.len()],
            faces: vec![MovingFace::EMPTY; self.triangles.len()],
        };
        posed.update(sample, mesh);
        posed.previous.copy_from_slice(&posed.vertices);
        posed.refit();
        posed
    }
}

impl Posed<'_> {
    pub(super) fn thigh(&self, face: usize) -> Option<usize> {
        self.surface.thighs[face]
    }

    pub(super) fn update(&mut self, sample: &Sample, mesh: &Mesh) {
        self.previous.copy_from_slice(&self.vertices);
        let space = sample.space;
        let middle = mesh.middle();
        let size = mesh.size();
        self.surface
            .vertices
            .par_iter()
            .zip(&mut self.vertices)
            .with_min_len(256)
            .for_each(|(Vertex { position, weights }, out)| {
                let mut p = [0.; 3];
                let mut total = 0.;
                for (id, w) in weights.joints.into_iter().zip(weights.weights) {
                    if w > 0.0 {
                        p = add(
                            p,
                            scale(transform(&sample.bones[id as usize], *position), w),
                        );
                        total += w;
                    }
                }
                if total == 0.0 {
                    p = *position;
                }
                *out = mesh_to_world_point(p, space.middle, space.turn, space.size, middle, size);
            });
        self.refit();
    }

    fn refit(&mut self) {
        self.surface
            .triangles
            .par_iter()
            .zip(&mut self.faces)
            .with_min_len(256)
            .for_each(|(&vertices, face)| {
                *face = MovingFace::new(
                    vertices.map(|i| self.vertices[i]),
                    vertices.map(|i| self.previous[i]),
                );
            });
        for (node, geometry) in self.surface.tree.iter().enumerate() {
            self.bounds[node] = match geometry {
                Node::Leaves(range) => self.faces[range.clone()]
                    .iter()
                    .fold(Bounds::EMPTY, |b, face| b.extend(face.bounds)),
                Node::Branch(a, b) => self.bounds[*a].extend(self.bounds[*b]),
            }
        }
    }

    pub(super) fn push(&self, before: Vec3, after: Vec3, margin: f32, scarf: bool) -> Option<Hit> {
        let Some(root) = self.bounds.len().checked_sub(1) else {
            return None;
        };
        let span = Bounds::point(before).extend(Bounds::point(after));
        let mut contact = Contact {
            hit: None,
            first: 2.0,
        };
        self.visit(
            root,
            span,
            before,
            after,
            margin,
            if scarf { 2 } else { 1 },
            &mut contact,
        );
        contact.hit
    }

    pub(super) fn follow(
        &self,
        index: usize,
        before: Vec3,
        after: Vec3,
        margin: f32,
    ) -> Option<Hit> {
        let face = &self.faces[index];
        let [a, b, c] = face.prior;
        if face.old_normal == [0.0; 3] || face.normal == [0.0; 3] {
            return None;
        }
        let on = nearest(before, a, b, c, face.old_normal);
        let gap = sub(before, on);
        if dot(gap, gap) > (2.0 * margin).powi(2) {
            return None;
        }
        let travel = carry(face, on)?;
        let now = add(on, travel);
        let delta = sub(after, now);
        let signed = dot(delta, face.normal);
        let lateral = sub(delta, scale(face.normal, signed));
        if signed >= margin || dot(lateral, lateral) > (2.0 * margin).powi(2) {
            return None;
        }
        Some(Hit {
            face: index,
            push: scale(face.normal, margin - signed),
            normal: face.normal,
            travel,
        })
    }

    pub(super) fn shades(&self, point: Vec3, incoming: Vec3) -> bool {
        let Some(root) = self.bounds.len().checked_sub(1) else {
            return false;
        };
        let span = Bounds::point(point).extend(Bounds::point(add(point, scale(incoming, 0.05))));
        let mut first = Some((0.05, false));
        self.exit(root, span, point, incoming, 1, &mut first, true);
        first.is_some_and(|(distance, _)| distance < 0.05)
    }

    /// Catch an enclosed particle after the iterative constraints have
    /// crossed a narrow part of the approximation. Exit along its last
    /// exterior side. Both directions must leave a shell at a front face.
    pub(super) fn recover(&self, point: Vec3, outside: Vec3, margin: f32, scarf: bool) -> Vec3 {
        let Some(root) = self.bounds.len().checked_sub(1) else {
            return [0.0; 3];
        };
        let mask = if scarf { 2 } else { 1 };
        let cast = |direction| {
            let end = add(point, scale(direction, 0.25));
            let span = Bounds::point(point).extend(Bounds::point(end));
            let mut first = None;
            self.exit(root, span, point, direction, mask, &mut first, false);
            first
        };
        let Some((distance, true)) = cast(outside) else {
            return [0.0; 3];
        };
        let across = unit(cross(outside, [0.0, 0.0, 1.0]), [1.0, 0.0, 0.0]);
        for direction in [scale(outside, -1.0), across, scale(across, -1.0)] {
            if !matches!(cast(direction), Some((_, true))) {
                return [0.0; 3];
            }
        }
        scale(outside, distance + margin)
    }

    fn exit(
        &self,
        node: usize,
        span: Bounds,
        origin: Vec3,
        direction: Vec3,
        mask: u8,
        first: &mut Option<(f32, bool)>,
        any: bool,
    ) {
        if !self.bounds[node].near(span, 0.0) {
            return;
        }
        match &self.surface.tree[node] {
            Node::Branch(a, b) => {
                let previous = *first;
                self.exit(*a, span, origin, direction, mask, first, any);
                if !any || *first == previous {
                    self.exit(*b, span, origin, direction, mask, first, any);
                }
            }
            Node::Leaves(range) => {
                for index in range.clone() {
                    if self.surface.mask[index] & mask == 0 {
                        continue;
                    }
                    let face = &self.faces[index];
                    if !face.bounds.near(span, 0.0) {
                        continue;
                    }
                    let normal = face.normal;
                    let facing = dot(direction, normal);
                    if facing.abs() < 1e-6 {
                        continue;
                    }
                    let [a, b, c] = face.current;
                    let t = dot(sub(a, origin), normal) / facing;
                    if !(1e-5..0.25).contains(&t) || first.is_some_and(|(best, _)| t >= best) {
                        continue;
                    }
                    let hit = add(origin, scale(direction, t));
                    if [(a, b), (b, c), (c, a)]
                        .into_iter()
                        .all(|(a, b)| dot(cross(sub(b, a), sub(hit, a)), normal) >= -1e-8)
                    {
                        *first = Some((t, facing > 0.0));
                        if any {
                            return;
                        }
                    }
                }
            }
        }
    }

    fn visit(
        &self,
        node: usize,
        span: Bounds,
        before: Vec3,
        after: Vec3,
        margin: f32,
        mask: u8,
        contact: &mut Contact,
    ) {
        if !self.bounds[node].near(span, margin) {
            return;
        }
        match &self.surface.tree[node] {
            Node::Branch(a, b) => {
                self.visit(*a, span, before, after, margin, mask, contact);
                self.visit(*b, span, before, after, margin, mask, contact);
            }
            Node::Leaves(range) => {
                for index in range.clone() {
                    if self.surface.mask[index] & mask == 0 {
                        continue;
                    }
                    let face = &self.faces[index];
                    let n = face.normal;
                    if n == [0.0; 3] || !face.bounds.near(span, margin) {
                        continue;
                    }
                    let [a, b, c] = face.current;
                    let [old_a, old_b, old_c] = face.prior;
                    // Use the entry barycentrics on the moving triangle
                    // before projecting against its end-of-step surface.
                    let old_normal = if face.old_normal == [0.0; 3] {
                        n
                    } else {
                        face.old_normal
                    };
                    let entry = dot(sub(before, old_a), old_normal);
                    let exit = dot(sub(after, a), n);
                    if entry < -0.003 || exit >= margin {
                        continue;
                    }
                    if entry >= 0. && exit < 0. {
                        let t = entry / (entry - exit);
                        if t < contact.first {
                            let at = mix(before, after, t);
                            let aa = mix(old_a, a, t);
                            let bb = mix(old_b, b, t);
                            let cc = mix(old_c, c, t);
                            let nn = unit(cross(sub(bb, aa), sub(cc, aa)), n);
                            let contact_point = nearest(at, aa, bb, cc, nn);
                            let gap = sub(at, contact_point);
                            if dot(gap, gap) < 1e-8 {
                                contact.first = t;
                                let on = nearest(before, old_a, old_b, old_c, old_normal);
                                let boundary = map_point([aa, bb, cc], [a, b, c], contact_point)
                                    .unwrap_or_else(|| nearest(after, a, b, c, n));
                                contact.hit = Some(Hit {
                                    face: index,
                                    push: sub(add(boundary, scale(n, margin)), after),
                                    normal: n,
                                    travel: carry(face, on).unwrap_or_default(),
                                });
                                continue;
                            }
                        }
                    }
                    if contact.first > 1.0 {
                        let delta = sub(after, nearest(after, a, b, c, n));
                        let distance2 = dot(delta, delta);
                        if distance2 < margin * margin {
                            let distance = distance2.sqrt();
                            let direction = if exit >= 0. { unit(delta, n) } else { n };
                            let depth = if exit >= 0. {
                                margin - distance
                            } else {
                                margin - exit
                            };
                            let push = scale(direction, depth);
                            if contact
                                .hit
                                .is_none_or(|hit| dot(push, push) > dot(hit.push, hit.push))
                            {
                                let on = nearest(before, old_a, old_b, old_c, old_normal);
                                contact.hit = Some(Hit {
                                    face: index,
                                    push,
                                    normal: direction,
                                    travel: carry(face, on).unwrap_or_default(),
                                });
                            }
                        }
                    }
                }
            }
        }
    }
}

struct Contact {
    hit: Option<Hit>,
    first: f32,
}

fn carry(face: &MovingFace, point: Vec3) -> Option<Vec3> {
    map_point(face.prior, face.current, point).map(|p| sub(p, point))
}

fn map_point(from: [Vec3; 3], to: [Vec3; 3], point: Vec3) -> Option<Vec3> {
    let [a, b, c] = from;
    let u = sub(b, a);
    let v = sub(c, a);
    let delta = sub(point, a);
    let [uu, uv, vv] = [dot(u, u), dot(u, v), dot(v, v)];
    let area = uu * vv - uv * uv;
    if area <= 1e-14 {
        return None;
    }
    let s = (vv * dot(delta, u) - uv * dot(delta, v)) / area;
    let t = (uu * dot(delta, v) - uv * dot(delta, u)) / area;
    let [a, b, c] = to;
    Some(add(a, add(scale(sub(b, a), s), scale(sub(c, a), t))))
}

fn mix(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    add(a, scale(sub(b, a), t))
}

pub(super) fn nearest(p: Vec3, a: Vec3, b: Vec3, c: Vec3, normal: Vec3) -> Vec3 {
    let q = sub(p, scale(normal, dot(sub(p, a), normal)));
    let edges = [(a, b), (b, c), (c, a)];
    if edges
        .iter()
        .all(|&(a, b)| dot(cross(sub(b, a), sub(q, a)), normal) >= -1e-8)
    {
        return q;
    }
    edges
        .into_iter()
        .map(|(a, b)| {
            let v = sub(b, a);
            add(
                a,
                scale(v, (dot(sub(p, a), v) / dot(v, v).max(1e-12)).clamp(0., 1.)),
            )
        })
        .min_by(|&a, &b| {
            let a = sub(p, a);
            let b = sub(p, b);
            dot(a, a).total_cmp(&dot(b, b))
        })
        .expect("triangle has edges")
}
