use super::{Error, Here, Shape, Surface, Touch, Vec3, What, WorldBox, bad_query, precision};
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
    /// Share reached with clearance before contact. Zero can also mean initial overlap.
    pub share: f32,
    /// The actual contact and its share before clearance is applied.
    pub touch: Touch,
}

struct Cast {
    foot: Vector,
    up: Vector,
    way: Vector,
    radius: f32,
    height: f32,
    tolerance: f32,
}

struct Impact {
    row: usize,
    place: Vector,
    surface: Surface,
}

#[derive(Default)]
struct First {
    hit: Option<Impact>,
}

impl Here<'_> {
    /// Cast an upright capsule. It stops at least a millimetre short along the
    /// contact normal where the path allows. Alpha-cut triangles act as whole
    /// faces in a sweep. Interior overlap is determined for boxes and closed
    /// meshes. An open or alpha-cut mesh supplies surface contacts only.
    pub fn sweep(
        &self,
        body: Capsule,
        from: Vec3,
        to: Vec3,
        what: What<'_>,
    ) -> Result<Option<Hit>, Error> {
        self.cast_capsule(body, from, to, what, None)
    }

    /// Sweeps a capsule against all solid obstacles except the moving actor.
    pub fn sweep_ignoring(
        &self, body: Capsule, from: Vec3, to: Vec3, ignore: rendom_core::ObjectId,
    ) -> Result<Option<Hit>, Error> {
        self.cast_capsule(body, from, to, What::Walls, Some(ignore))
    }

    fn cast_capsule(
        &self, body: Capsule, from: Vec3, to: Vec3, what: What<'_>,
        ignore: Option<rendom_core::ObjectId>,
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
            foot: Vector::from_array(from),
            up: Vector::Z,
            way: way.into(),
            radius: body.radius,
            height: body.height,
            tolerance: precision(from).max(precision(to)),
        };
        let mut first = First::default();
        if let Some(rows) = named {
            for &row in rows {
                self.cast_object(row, &cast, what, &mut first);
            }
        } else {
            'trees: for (tree, rows, rest) in self.trees() {
                for leaf in tree.intersect_aabb(&cast.bounds(Vector::ONE, first.limit())) {
                    let row = rows[leaf as usize];
                    if self.active(row, rest) && Some(self.solid.objects[row].id) != ignore {
                        self.cast_object(row, &cast, what, &mut first);
                    }
                    if first.limit() == 0.0 {
                        break 'trees;
                    }
                }
            }
        }
        Ok(first.hit.map(|hit| {
            let approach = -cast.way.dot(Vector::from_array(hit.surface.up));
            let share = if approach > 0.0 {
                (hit.surface.share - 0.001_f32.max(2.0 * cast.tolerance) / approach).max(0.0)
            } else {
                0.0
            };
            Hit {
                share,
                touch: self.touch(
                    hit.row,
                    hit.place,
                    hit.surface,
                    cast.way.length() * hit.surface.share,
                    hit.surface.share,
                ),
            }
        }))
    }

    fn cast_object(&self, row: usize, cast: &Cast, what: What<'_>, first: &mut First) {
        let Some(space) = self.space(row) else {
            return;
        };
        let local = |v| Vector::from_array(rotate_back(space.turn, v));
        // GJK's absolute tolerances apply in capsule radii, even for centimetre bodies.
        // Subtract the world origin before adding the spine offsets.
        let units = cast.radius;
        let tolerance = cast
            .tolerance
            .max(precision(space.middle))
            .max(precision(space.size));
        let cast = Cast {
            foot: local(sub(cast.foot.into(), space.middle)) / units,
            up: local([0.0, 0.0, 1.0]),
            way: local(cast.way.into()) / units,
            radius: cast.radius / units,
            height: cast.height / units,
            tolerance: (tolerance / units).max(1.0e-5),
        };
        let tolerance = cast.tolerance;
        let size = Vector::from_array(space.size) / units;
        let [a, b] = cast.axis();
        let capsule = ParryCapsule::new(a, b, cast.radius);
        match self.solid.objects[row].shape {
            Shape::Box => {
                let half = size * 0.5;
                let low = a.min(b) - cast.radius;
                let high = a.max(b) + cast.radius;
                // The whole capsule stays outside a supporting plane for this entire cast.
                // This includes moving along a floor it only touches at the start.
                if (0..3).any(|axis| {
                    stays_outside(low[axis] - half[axis], cast.way[axis], tolerance)
                        || stays_outside(-half[axis] - high[axis], -cast.way[axis], tolerance)
                }) {
                    return;
                }
                let box_shape = Cuboid::new(half);
                if let Some((share, point, normal)) =
                    cast_against(&capsule, cast.way, &box_shape, first.limit(), tolerance)
                {
                    first.keep(row, space, what, share, point * units, normal, None);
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
                    let ends = cast.axis().map(|p| up.dot(p - a));
                    let distance = ends[0].min(ends[1]) - cast.radius;
                    let other_side = -ends[0].max(ends[1]) - cast.radius;
                    let along = up.dot(cast.way);
                    if stays_outside(distance, along, tolerance)
                        || stays_outside(other_side, -along, tolerance)
                    {
                        continue;
                    }
                    if let Some((share, point, normal)) =
                        cast_against(&capsule, cast.way, &triangle, first.limit(), tolerance)
                    {
                        let part = mesh.parts[index] as usize;
                        first.keep(row, space, what, share, point * units, normal, Some(part));
                    }
                    if first.limit() == 0.0 {
                        return;
                    }
                }
                // A capsule wholly within a closed shell cannot touch a triangle at its start.
                let middle = (a + b) * 0.5;
                let direction = local([0.239, 0.417, 1.0]) / size;
                let ray = Ray::new(middle / size, direction);
                if let Some((distance, normal, part)) = mesh.inside(&ray) {
                    let point = ray.point_at(distance) * size * units;
                    first.keep(row, space, what, 0.0, point, normal / size, Some(part));
                }
            }
        }
    }
}

impl Cast {
    fn axis(&self) -> [Vector; 2] {
        [self.radius, self.height - self.radius].map(|z| self.foot + self.up * z)
    }

    fn bounds(&self, size: Vector, through: f32) -> Aabb {
        let [a, b] = self.axis().map(|p| p / size);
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

fn stays_outside(gap: f32, advance: f32, tolerance: f32) -> bool {
    gap >= -tolerance && advance >= -tolerance
}

fn cast_against(
    capsule: &ParryCapsule,
    way: Vector,
    surface: &dyn ParryShape,
    limit: f32,
    tolerance: f32,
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
        if let Some(overlap) = overlap.filter(|touch| touch.dist < -tolerance) {
            return Some((0.0, overlap.point1, overlap.normal1));
        }
        if way.dot(hit.normal1) >= -tolerance {
            return None;
        }
    }
    Some((hit.time_of_impact, hit.witness1, hit.normal1))
}
