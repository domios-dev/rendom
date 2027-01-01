use super::{Error, Failure, Here, Shape, Surface, Touch, Vec3, What, WorldBox, bad_query};
use parry3d::bounding_volume::Aabb;
use parry3d::math::{Pose, Vector};
use parry3d::query::{Ray, ShapeCastOptions, cast_shapes, contact};
use parry3d::shape::{Capsule as ParryCapsule, Cuboid, Shape as ParryShape, Triangle};
use rendom_core::math::{rotate, rotate_back, sub};

/// An upright capsule. The query points are at its feet; height includes both caps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Capsule {
    pub radius: f32,
    pub height: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Hit {
    /// Share of the segment reached. Zero means the capsule meets the surface at its start.
    pub share: f32,
    pub touch: Touch,
}

struct Cast {
    axis: [Vector; 2],
    way: Vector,
    radius: f32,
}

struct Impact {
    row: usize,
    place: Vector,
    surface: Surface,
}

#[derive(Default)]
struct First {
    hit: Option<Impact>,
    uncertain: Option<(usize, f32)>,
}

impl Here<'_> {
    pub fn sweep(
        &self,
        body: Capsule,
        from: Vec3,
        to: Vec3,
        what: What<'_>,
    ) -> Result<Option<Hit>, Error> {
        let named = self.named(what)?;
        let way = sub(to, from);
        if !body.radius.is_finite()
            || !body.height.is_finite()
            || body.radius <= 0.0
            || body.height < 2.0 * body.radius
            || !from.into_iter().chain(way).all(f32::is_finite)
        {
            return Err(bad_query(
                "give finite points and a positive radius with height at least twice the radius",
            ));
        }
        let cast = Cast {
            axis: [body.radius, body.height - body.radius]
                .map(|z| Vector::from_array(from) + Vector::Z * z),
            way: way.into(),
            radius: body.radius,
        };
        let mut first = First::default();
        if let Some(row) = named {
            self.cast_object(row, &cast, what, &mut first);
        } else {
            'trees: for (tree, rows, rest) in self.trees() {
                for leaf in tree.intersect_aabb(&cast.bounds(Vector::ONE, first.limit())) {
                    let row = rows[leaf as usize];
                    if self.active(row, rest) {
                        self.cast_object(row, &cast, what, &mut first);
                    }
                    if first.limit() == 0.0 {
                        break 'trees;
                    }
                }
            }
        }
        if let Some((row, share)) = first.uncertain
            && first
                .hit
                .as_ref()
                .is_none_or(|hit| share < hit.surface.share)
        {
            let name = &self.solid.objects[row].name;
            return Err(Error::new(
                Failure::Refused,
                "solid.cannot",
                format!(
                    "the capsule meets an alpha-cut edge on \"{name}\" whose clearance is unavailable"
                ),
                format!("rendom scene show {name}"),
            ));
        }
        Ok(first.hit.map(|hit| Hit {
            share: hit.surface.share,
            touch: self.touch(hit.row, hit.place, hit.surface),
        }))
    }

    fn cast_object(&self, row: usize, cast: &Cast, what: What<'_>, first: &mut First) {
        let Some(space) = self.space(row) else {
            return;
        };
        let local = |v| Vector::from_array(rotate_back(space.turn, v));
        let cast = Cast {
            axis: cast.axis.map(|p| local(sub(p.into(), space.middle))),
            way: local(cast.way.into()),
            radius: cast.radius,
        };
        let size = Vector::from_array(space.size);
        let capsule = ParryCapsule::new(cast.axis[0], cast.axis[1], cast.radius);
        match self.solid.objects[row].shape {
            Shape::Box => {
                let half = size * 0.5;
                let [a, b] = cast.axis;
                let low = a.min(b) - cast.radius;
                let high = a.max(b) + cast.radius;
                // The whole capsule stays outside a supporting plane for this entire cast.
                // This includes moving along a floor it only touches at the start.
                if (0..3).any(|axis| {
                    stays_outside(low[axis] - half[axis], cast.way[axis])
                        || stays_outside(-half[axis] - high[axis], -cast.way[axis])
                }) {
                    return;
                }
                let box_shape = Cuboid::new(half);
                if let Some((share, point, normal)) =
                    cast_against(&capsule, cast.way, &box_shape, first.limit())
                {
                    first.keep(row, space, what, share, point, normal, None);
                }
            }
            Shape::Mesh { mesh, .. } => {
                let mesh = &self.solid.meshes[mesh];
                for leaf in mesh.tree.intersect_aabb(&cast.bounds(size, first.limit())) {
                    let index = leaf as usize;
                    let [a, b, c] = mesh.triangle(index).map(|p| p * size);
                    let triangle = Triangle::new(a, b, c);
                    let Some(up) = triangle.normal() else {
                        continue;
                    };
                    let ends = cast.axis.map(|p| up.dot(p - a));
                    let distance = ends[0].min(ends[1]) - cast.radius;
                    let other_side = -ends[0].max(ends[1]) - cast.radius;
                    let along = up.dot(cast.way);
                    if stays_outside(distance, along) || stays_outside(other_side, -along) {
                        continue;
                    }
                    if let Some((share, point, normal)) =
                        cast_against(&capsule, cast.way, &triangle, first.limit())
                    {
                        let part = mesh.parts[index] as usize;
                        if mesh.cut(part) && !mesh.there(index, barycentric(a, b, c, point)) {
                            if first.uncertain.is_none_or(|(_, old)| share < old) {
                                first.uncertain = Some((row, share));
                            }
                        } else {
                            first.keep(row, space, what, share, point, normal, Some(part));
                        }
                    }
                    if first.limit() == 0.0 {
                        return;
                    }
                }
                // A capsule wholly within a closed shell cannot touch a triangle at its start.
                let middle = (cast.axis[0] + cast.axis[1]) * 0.5;
                let local_up = local([0.0, 0.0, 1.0]) / size;
                let ray = Ray::new(middle / size, local_up);
                if let Some((distance, normal, part)) = mesh.inside(&ray) {
                    let point = ray.point_at(distance) * size;
                    first.keep(row, space, what, 0.0, point, normal / size, Some(part));
                }
            }
        }
    }
}

impl Cast {
    fn bounds(&self, size: Vector, through: f32) -> Aabb {
        let [a, b] = self.axis.map(|p| p / size);
        let extent = Vector::splat(self.radius) / size;
        let way = self.way * through / size;
        Aabb::new(
            a.min(b) - extent + way.min(Vector::ZERO),
            a.max(b) + extent + way.max(Vector::ZERO),
        )
    }
}

impl First {
    fn limit(&self) -> f32 {
        self.hit.as_ref().map_or(1.0, |hit| hit.surface.share)
    }

    #[allow(clippy::too_many_arguments)]
    fn keep(
        &mut self,
        row: usize,
        space: WorldBox,
        what: What<'_>,
        share: f32,
        point: Vector,
        normal: Vector,
        part: Option<usize>,
    ) {
        let up = rotate(space.turn, normal.normalize_or_zero().into());
        if (matches!(what, What::Ground) && up[2] <= 0.0)
            || self
                .hit
                .as_ref()
                .is_some_and(|hit| share >= hit.surface.share)
        {
            return;
        }
        let place =
            Vector::from_array(space.middle) + Vector::from_array(rotate(space.turn, point.into()));
        self.hit = Some(Impact {
            row,
            place,
            surface: Surface { share, up, part },
        });
    }
}

fn stays_outside(gap: f32, advance: f32) -> bool {
    gap >= -1.0e-6 && advance >= 0.0
}

fn cast_against(
    capsule: &ParryCapsule,
    way: Vector,
    surface: &dyn ParryShape,
    limit: f32,
) -> Option<(f32, Vector, Vector)> {
    let identity = Pose::identity();
    let options = ShapeCastOptions::with_max_time_of_impact(limit);
    let hit = cast_shapes(
        &identity,
        Vector::ZERO,
        surface,
        &identity,
        way,
        capsule,
        options,
    )
    .expect("a triangle or cuboid supports capsule casting")?;
    if hit.time_of_impact == 0.0 {
        // Numerical contact at the feet must still allow a body to slide along the floor.
        let overlap = contact(&identity, surface, &identity, capsule, 0.0)
            .expect("a triangle or cuboid supports capsule contact");
        if let Some(overlap) = overlap.filter(|touch| touch.dist < -1.0e-5) {
            return Some((0.0, overlap.point1, overlap.normal1));
        }
        if way.dot(hit.normal1) >= -1.0e-5 * way.length() {
            return None;
        }
    }
    Some((hit.time_of_impact, hit.witness1, hit.normal1))
}

fn barycentric(a: Vector, b: Vector, c: Vector, point: Vector) -> [f32; 3] {
    let ab = b - a;
    let ac = c - a;
    let ap = point - a;
    let normal = ab.cross(ac);
    let normal_sq = normal.length_squared();
    let u = ap.cross(ac).dot(normal) / normal_sq;
    let v = ab.cross(ap).dot(normal) / normal_sq;
    [1.0 - u - v, u, v]
}
