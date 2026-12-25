//! The physics: rigid pieces in `rapier3d` (Apache-2.0, linked as a library, no code of it is copied),
//! with a contact of our own against the distance field.
//!
//! The same start gives the same bits on every run and with any number of threads
//! (`enhanced-determinism`), and an engine that was saved and brought back goes on to the same bits as
//! one that was never stopped. It has to be saved as a whole ([`World::save`]): set up anew from places
//! and speeds it has forgotten the forces between the stones, and the whole pile shivers.

use crate::grid::Grid;
use crate::plan::{Obstacle, Plan, Start};
use crate::{LONGEST, STEP, STRETCH};
use rapier3d::geometry::{ContactData, ContactManifoldData};
use rapier3d::parry::query::details::{NormalConstraints, ShapeCastOptions};
use rapier3d::parry::query::{
    ClosestPoints, Contact, ContactManifold, ContactManifoldsWorkspace, DefaultQueryDispatcher,
    NonlinearRigidMotion, PersistentQueryDispatcher, QueryDispatcher, ShapeCastHit, ShapeDistance,
    ShapeIntersection, TrackedContact, Unsupported,
};
use rapier3d::parry::shape::{PackedFeatureId, Shape as Solid};
use rapier3d::prelude::{
    ColliderBuilder, NarrowPhase, PhysicsWorld, Pose, RigidBodyBuilder, RigidBodyHandle, Rotation, Vector,
};
use rendom_core::math::{Turn, Vec3};
use rendom_core::{Column, Error, Failure, Shape, TICKS_PER_SECOND, Table};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Steps of the physics between two stored frames.
const FINE: i64 = 2;
/// Slower than this, in metres a second, a piece sticks: it loses speed at every stored frame, as real stones do. The
/// engine lets a heap rest only as a whole, and one stone that rolls would keep the others creeping. A stone in the
/// air gains more than this in one step, so none hangs there.
const STICKS: f32 = 0.08;
/// What is left of its speed then.
const SLOWER: f32 = 0.5;
/// A piece that has moved less than this since it was last stored, in metres, is stored where it was. A pile in which
/// one stone still rolls would tremble by hundredths of a millimetre otherwise.
const HOLD: f32 = 0.000_3;
/// A piece that moves less than this in a second counts as resting, in metres: far less than a pixel in each frame.
const STILL: f32 = 0.01;
/// So far below everything a piece is lost, in metres.
const LOST: f32 = 30.0;
/// Weight of a cubic metre. Only its ratio counts, and all pieces have the same.
const DENSITY: f32 = 2_000.0;

/// How a piece is, besides its place.
const AWAKE: u32 = 0;
const ASLEEP: u32 = 1;
const GONE: u32 = 2;

/// All pieces between two steps.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct State {
    pub place: Vec<Vec3>,
    pub turn: Vec<Turn>,
    how: Vec<u32>,
    /// Places and turns as they were stored last.
    pub shown: (Vec<Vec3>, Vec<Turn>),
    /// 1 for a piece that has hardly moved in the last second.
    pub still: Vec<u32>,
}

impl State {
    pub fn begin(plan: &Plan) -> Self {
        let starts = plan.starts.iter();
        let place: Vec<Vec3> = starts.clone().map(|s| s.place).collect();
        let turn: Vec<Turn> = starts.clone().map(|s| s.turn).collect();
        Self {
            shown: (place.clone(), turn.clone()),
            still: vec![0; place.len()],
            place,
            turn,
            how: starts.map(|s| if s.size[0] > 0.0 { AWAKE } else { GONE }).collect(),
        }
    }

    pub fn table(&self) -> Table {
        Table::default()
            .with("place", Column::Vec3(self.place.clone()))
            .with("turn", Column::Turn(self.turn.clone()))
            .with("how", Column::U32(self.how.clone()))
            .with("still", Column::U32(self.still.clone()))
            .with("shown_place", Column::Vec3(self.shown.0.clone()))
            .with("shown_turn", Column::Turn(self.shown.1.clone()))
    }

    pub fn from_table(table: &Table) -> Option<Self> {
        Some(Self {
            place: table.vec3s("place")?.to_vec(),
            turn: table.turns("turn")?.to_vec(),
            how: table.u32s("how")?.to_vec(),
            still: table.u32s("still")?.to_vec(),
            shown: (table.vec3s("shown_place")?.to_vec(), table.turns("shown_turn")?.to_vec()),
        })
    }

    /// Does nothing move any more, so that nobody sees when it is stopped?
    pub fn rests(&self) -> bool {
        let mut rows = self.how.iter().zip(&self.still);
        rows.all(|(how, still)| *how != AWAKE || *still == 1)
    }

    /// Notes at the end of a second which pieces have hardly moved in it. `before` is what was shown at its
    /// beginning.
    pub fn note_still(&mut self, before: &(Vec<Vec3>, Vec<Turn>), world: &World) {
        for (row, still) in self.still.iter_mut().enumerate() {
            let way = way(self.shown.0[row], self.shown.1[row], before.0[row], before.1[row], world.reach[row]);
            *still = u32::from(way < STILL);
        }
    }

    /// Pieces that fell out of the scene.
    pub fn lost(&self, plan: &Plan) -> usize {
        let rows = self.how.iter().zip(&plan.starts);
        rows.filter(|(how, start)| **how == GONE && start.size[0] > 0.0).count()
    }
}

/// How far the farthest corner of a piece is moved between two places and turns, at most.
fn way(place: Vec3, turn: Turn, other: Vec3, other_turn: Turn, reach: f32) -> f32 {
    let way = (0..3).map(|i| (place[i] - other[i]).powi(2)).sum::<f32>().sqrt();
    let along = (0..4).map(|i| turn[i] * other_turn[i]).sum::<f32>().abs().min(1.0);
    // the sine of half the angle between the two
    way + 2.0 * (1.0 - along * along).max(0.0).sqrt() * reach
}

fn v(a: Vec3) -> Vector {
    Vector::new(a[0], a[1], a[2])
}
fn pose(place: Vec3, turn: Turn) -> Pose {
    Pose::from_parts(v(place), Rotation::from_xyzw(turn[0], turn[1], turn[2], turn[3]).normalize())
}

/// The corners of a convex body, stretched onto a box of this size around `middle`.
fn corners(shape: &Shape, size: Vec3, middle: Vec3) -> Result<Vec<Vector>, Error> {
    let body = shape.body()?;
    let [low, high] = body.bounds;
    let onto = |c: &Vec3| {
        v(std::array::from_fn(|i| {
            middle[i] + ((c[i] - low[i]) / (high[i] - low[i]) - 0.5) * size[i]
        }))
    };
    Ok(body.corners.iter().map(onto).collect())
}

fn collider(shape: Option<&Shape>, size: Vec3, middle: Vec3) -> Result<ColliderBuilder, Error> {
    Ok(match shape {
        Some(shape) => {
            let corners = corners(shape, size, middle)?;
            ColliderBuilder::convex_hull(&corners).ok_or_else(|| {
                Error::new(
                    Failure::Refused,
                    "bake.flat_shape",
                    format!("shape \"{}\" is too flat to be hit", shape.name),
                    "give it more thickness, or simulate its piece as a box",
                )
            })?
        }
        None => ColliderBuilder::cuboid(0.5 * size[0], 0.5 * size[1], 0.5 * size[2]).translation(v(middle)),
    })
}

/// The engine with all it remembers.
#[derive(Serialize, Deserialize)]
pub(crate) struct World {
    physics: PhysicsWorld,
    bodies: Vec<Option<RigidBodyHandle>>,
    floor: f32,
    /// Half the longest way through each piece: how far a turn moves its corners.
    reach: Vec<f32>,
}

impl World {
    /// All pieces where they come loose.
    pub fn new(plan: &Plan, grid: Option<&Arc<Grid>>) -> Result<Self, Error> {
        let mut physics = PhysicsWorld::new();
        physics.gravity = v([0.0, 0.0, -plan.fall.gravity]);
        let set = &mut physics.integration_parameters;
        set.dt = (STEP as f64 / FINE as f64 / TICKS_PER_SECOND as f64) as f32;
        set.length_unit = plan.stone().clamp(0.02, 5.0);
        // Three times as stiff as the engine's own value. With 10,000 stones the deepest overlap falls from 67 to
        // 9 mm and the work stays the same (examples/measure.rs).
        set.contact_softness.natural_frequency = 90.0;
        // the slots of our contacts are kept from step to step; see `Ground::meet`
        set.contact_clustering = false;
        let dressed = |builder: ColliderBuilder| {
            builder.friction(plan.fall.grip).restitution(plan.fall.bounce).density(DENSITY)
        };
        let mut floor = f32::INFINITY;
        if let (Some(grid), Some([low, high])) = (grid, plan.field) {
            physics.narrow_phase = NarrowPhase::with_query_dispatcher(asks(grid));
            // a cylinder stands for the field: nothing else here is one, so `Ground` knows it
            // It lies at the zero of the world, unturned, so its space is that of the grid.
            let far = |i: usize| low[i].abs().max(high[i].abs());
            let builder = ColliderBuilder::cylinder(far(1), far(0).hypot(far(2)));
            physics.insert_collider(dressed(builder), None);
            floor = low[2];
        }
        for Obstacle { middle, turn, size, shape } in &plan.obstacles {
            let builder = collider(shape.as_ref(), *size, [0.0; 3])?.position(pose(*middle, *turn));
            floor = floor.min(middle[2] - size.iter().map(|x| x * x).sum::<f32>().sqrt());
            physics.insert_collider(dressed(builder), None);
        }
        if floor == f32::INFINITY {
            floor = plan.bounds()[0][2];
        }
        let mut bodies = Vec::with_capacity(plan.starts.len());
        let mut reach = Vec::with_capacity(plan.starts.len());
        for start in &plan.starts {
            let Start { size, middle, shape, .. } = start;
            reach.push(0.5 * size.iter().map(|x| x * x).sum::<f32>().sqrt());
            if size[0] <= 0.0 {
                bodies.push(None);
                continue;
            }
            let shape = shape.checked_sub(1).map(|n| &plan.shapes[n as usize]);
            let body = RigidBodyBuilder::dynamic()
                .pose(pose(start.place, start.turn))
                .linvel(v(start.speed))
                .angvel(v(start.spin))
                .angular_damping(0.15);
            let (body, _) = physics.insert(body, dressed(collider(shape, *size, *middle)?));
            bodies.push(Some(body));
        }
        Ok(Self {
            physics,
            bodies,
            floor: floor - LOST,
            reach,
        })
    }

    /// Everything as bytes.
    pub fn save(&self) -> Result<Vec<u8>, Error> {
        bincode::serialize(self).map_err(|error| {
            let text = format!("the state of the physics cannot be saved: {error}");
            Error::new(Failure::Engine, "bake.state", text, "run the command again")
        })
    }

    /// Back from [`World::save`].
    pub fn load(bytes: &[u8], grid: Option<&Arc<Grid>>) -> Option<Self> {
        let mut world: Self = bincode::deserialize(bytes).ok()?;
        if let Some(grid) = grid {
            world.physics.narrow_phase.set_query_dispatcher(asks(grid));
        }
        Some(world)
    }

    /// Threads for [`World::advance`]: half of the machine. More bring little, and on a busy machine all wait for
    /// the slowest. The result does not depend on their number.
    pub fn threads() -> Result<rapier3d::rayon::ThreadPool, Error> {
        let half = std::thread::available_parallelism().map_or(1, |n| n.get().div_ceil(2));
        rapier3d::rayon::ThreadPoolBuilder::new().num_threads(half).build().map_err(|error| {
            let text = format!("no threads for the physics: {error}");
            Error::new(Failure::Engine, "bake.threads", text, "run the command again")
        })
    }

    /// Goes on to the next stored frame.
    pub fn advance(&mut self, state: &mut State) {
        for _ in 0..FINE {
            self.physics.step();
        }
        for (row, slot) in self.bodies.iter_mut().enumerate() {
            let Some(handle) = *slot else { continue };
            let body = &mut self.physics.bodies[handle];
            let (speed, spin) = (body.linvel(), body.angvel());
            if !body.is_sleeping() && speed.length() + spin.length() * self.reach[row] < STICKS {
                body.set_linvel(speed * SLOWER, false);
                body.set_angvel(spin * SLOWER, false);
            }
            let at = body.position();
            state.place[row] = at.translation.to_array();
            state.turn[row] = at.rotation.to_array();
            state.how[row] = if body.is_sleeping() { ASLEEP } else { AWAKE };
            if state.place[row][2] < self.floor {
                state.how[row] = GONE;
                self.physics.remove_body(handle);
                *slot = None;
            }
            let (place, turn) = (&mut state.shown.0[row], &mut state.shown.1[row]);
            if way(state.place[row], state.turn[row], *place, *turn, self.reach[row]) > HOLD {
                (*place, *turn) = (state.place[row], state.turn[row]);
            }
        }
    }
}

/// Who answers what touches what: the field through us, all others through the engine.
fn asks(grid: &Arc<Grid>) -> impl PersistentQueryDispatcher<ContactManifoldData, ContactData> + 'static {
    Ground(grid.clone()).chain(DefaultQueryDispatcher)
}

/// Where the pieces touch the distance field.
struct Ground(Arc<Grid>);

/// Is it the shape that stands for the field?
fn is_ground(shape: &dyn Solid) -> bool {
    shape.as_cylinder().is_some()
}

impl Ground {
    /// Places on the skin of a piece, in its own space, with a number that stays theirs.
    fn spots(&self, piece: &dyn Solid, each: &mut dyn FnMut(Vector, u32)) -> bool {
        if let Some(cuboid) = piece.as_cuboid() {
            let half = cuboid.half_extents;
            let far = 8.0 * self.0.cell();
            let along = [half.x, half.y, half.z].map(|half| ((2.0 * half / far) as u32 + 3).min(7));
            let at = |i: usize, n: u32| [half.x, half.y, half.z][i] * (2.0 * n as f32 / (along[i] - 1) as f32 - 1.0);
            for z in 0..along[2] {
                for y in 0..along[1] {
                    for x in 0..along[0] {
                        let skin = [x, y, z].iter().zip(along).any(|(n, all)| *n == 0 || *n == all - 1);
                        if skin {
                            each(Vector::new(at(0, x), at(1, y), at(2, z)), x + 8 * (y + 8 * z));
                        }
                    }
                }
            }
            return true;
        }
        let Some(body) = piece.as_convex_polyhedron() else {
            return false;
        };
        let points = body.points();
        for (n, point) in points.iter().enumerate() {
            each(*point, n as u32);
        }
        for (n, face) in body.faces().iter().enumerate() {
            let first = face.first_vertex_or_edge as usize;
            let around = &body.vertices_adj_to_face()[first..first + face.num_vertices_or_edges as usize];
            let sum = around.iter().fold(Vector::ZERO, |sum, n| sum + points[*n as usize]);
            each(sum / around.len() as f32, 1_024 + n as u32);
            // each edge belongs to two faces that go along it in opposite ways
            for (a, b) in around.iter().zip(around.iter().cycle().skip(1)).filter(|(a, b)| a < b) {
                each((points[*a as usize] + points[*b as usize]) * 0.5, 2_048 + 256 * a + b);
            }
        }
        true
    }

    /// Contacts of a piece whose space is at `at` in the space of the field. Contacts whose normals agree
    /// stand together in one manifold of at most four.
    ///
    /// A stone on uneven ground touches with many spots, and the engine would keep four of them, each time others:
    /// then the stone creeps for ever. So they are chosen here, and those of the step before are preferred.
    ///
    /// The engine's list of contacts points to a manifold by its number and keeps notes in its `data`, so a
    /// manifold that is not used any more stays, empty. Dropping it stops the program.
    fn meet(
        &self,
        at: &Pose,
        piece: &dyn Solid,
        near: f32,
        flipped: bool,
        manifolds: &mut Vec<ContactManifold<ContactManifoldData, ContactData>>,
    ) -> bool {
        let mut touching: Vec<Touch> = Vec::new();
        let known = self.spots(piece, &mut |own, number| {
            let place = at * own;
            if let Some((distance, out)) = self.0.at(place.to_array())
                && distance <= near
                && out != [0.0; 3]
            {
                touching.push(Touch { own, place, out: v(out), distance, number });
            }
        });
        let old: Vec<TrackedContact<ContactData>> =
            manifolds.iter().flat_map(|m| m.points.iter().copied()).collect();
        let number = |contact: &TrackedContact<ContactData>| if flipped { contact.fid1 } else { contact.fid2 };
        let held: Vec<PackedFeatureId> = old.iter().map(number).collect();
        // a group goes on in its place as long as its normal does
        let mut groups: Vec<(Vector, Vec<Touch>)> = manifolds
            .iter_mut()
            .map(|m| {
                let normal = if flipped { m.local_n2 } else { m.local_n1 };
                let empty = std::mem::take(&mut m.points).is_empty();
                (if empty { Vector::ZERO } else { normal }, Vec::new())
            })
            .collect();
        for touch in touching {
            let same = groups.iter().position(|(normal, _)| normal.dot(touch.out) > SAME_WAY);
            let n = same.or_else(|| groups.iter().position(|(normal, _)| *normal == Vector::ZERO));
            let n = n.unwrap_or_else(|| {
                groups.push((Vector::ZERO, Vec::new()));
                groups.len() - 1
            });
            if groups[n].0 == Vector::ZERO {
                groups[n].0 = touch.out;
            }
            groups[n].1.push(touch);
        }
        manifolds.resize_with(groups.len(), || ContactManifold::with_data(0, 0, ContactManifoldData::default()));
        for (manifold, (_, all)) in manifolds.iter_mut().zip(groups) {
            let kept = four(all, |number| held.contains(&PackedFeatureId::vertex(number)));
            if kept.is_empty() {
                continue;
            }
            let out = kept.iter().fold(Vector::ZERO, |sum, touch| sum + touch.out).normalize();
            let inward = -(at.rotation.inverse() * out);
            (manifold.local_n1, manifold.local_n2) = if flipped { (inward, out) } else { (out, inward) };
            for Touch { own, place, distance, number, .. } in kept {
                let (ground, spot) = (PackedFeatureId::face(0), PackedFeatureId::vertex(number));
                let foot = place - out * distance;
                manifold.points.push(TrackedContact::flipped(foot, own, ground, spot, distance, flipped));
            }
            manifold.match_contacts(&old);
        }
        known
    }
}

/// A spot of a piece at the ground.
#[derive(Clone, Copy)]
struct Touch {
    own: Vector,
    place: Vector,
    out: Vector,
    distance: f32,
    number: u32,
}

/// Normals with a larger cosine between them belong together: 14 degrees.
const SAME_WAY: f32 = 0.97;
/// How much better a new spot has to be than one that was chosen in the step before.
const HELD: f32 = 1.3;

/// At most four spots that hold a piece as all would: the deepest, the one farthest from it, and those that
/// span the largest triangles with these two on either side. `held` says which were chosen before.
fn four(all: Vec<Touch>, held: impl Fn(u32) -> bool) -> Vec<Touch> {
    if all.len() <= 4 {
        return all;
    }
    let deepest = all.iter().map(|t| t.distance).fold(f32::INFINITY, f32::min);
    // one that only comes near counts little
    let worth = |t: &Touch| (if held(t.number) { HELD } else { 1.0 }) / (1.0 + (t.distance - deepest) / 0.001);
    let mut kept: Vec<Touch> = Vec::with_capacity(4);
    for turn in 0..4 {
        let score = |t: &Touch| {
            let way = |n: usize| t.place - kept[n].place;
            worth(t)
                * match turn {
                    0 => 1.0,
                    1 => way(0).length(),
                    2 => way(0).cross(kept[1].place - kept[0].place).length(),
                    // on the other side of the line than the third
                    _ => {
                        let line = kept[1].place - kept[0].place;
                        let third = (kept[2].place - kept[0].place).cross(line);
                        -way(0).cross(line).dot(third) / third.length().max(1e-9)
                    }
                }
        };
        let best = all.iter().map(|t| (score(t), t)).reduce(|a, b| if b.0 > a.0 { b } else { a });
        match best {
            Some((score, touch)) if score > 1e-6 => kept.push(*touch),
            _ => break,
        }
    }
    kept
}

type Answer<T> = Result<T, Unsupported>;

impl PersistentQueryDispatcher<ContactManifoldData, ContactData> for Ground {
    fn contact_manifolds(
        &self,
        second_in_first: &Pose,
        a: &dyn Solid,
        b: &dyn Solid,
        near: f32,
        manifolds: &mut Vec<ContactManifold<ContactManifoldData, ContactData>>,
        _: &mut Option<ContactManifoldsWorkspace>,
    ) -> Answer<()> {
        let met = if is_ground(a) {
            self.meet(second_in_first, b, near, false, manifolds)
        } else if is_ground(b) {
            self.meet(&second_in_first.inverse(), a, near, true, manifolds)
        } else {
            false
        };
        if met { Ok(()) } else { Err(Unsupported) }
    }
    fn contact_manifold_convex_convex(
        &self,
        _: &Pose,
        _: &dyn Solid,
        _: &dyn Solid,
        _: Option<&dyn NormalConstraints>,
        _: Option<&dyn NormalConstraints>,
        _: f32,
        _: &mut ContactManifold<ContactManifoldData, ContactData>,
    ) -> Answer<()> {
        Err(Unsupported)
    }
}

/// Nothing but contacts is asked of the field; all other questions go on to the engine's own answers.
impl QueryDispatcher for Ground {
    fn intersection_test(&self, _: &Pose, _: &dyn Solid, _: &dyn Solid) -> Answer<ShapeIntersection> {
        Err(Unsupported)
    }
    fn distance(&self, _: &Pose, _: &dyn Solid, _: &dyn Solid) -> Answer<ShapeDistance> {
        Err(Unsupported)
    }
    fn contact(&self, _: &Pose, _: &dyn Solid, _: &dyn Solid, _: f32) -> Answer<Option<Contact>> {
        Err(Unsupported)
    }
    fn closest_points(&self, _: &Pose, _: &dyn Solid, _: &dyn Solid, _: f32) -> Answer<ClosestPoints> {
        Err(Unsupported)
    }
    fn cast_shapes(
        &self,
        _: &Pose,
        _: Vector,
        a: &dyn Solid,
        b: &dyn Solid,
        _: ShapeCastOptions,
    ) -> Answer<Option<ShapeCastHit>> {
        if is_ground(a) || is_ground(b) { Ok(None) } else { Err(Unsupported) }
    }
    fn cast_shapes_nonlinear(
        &self,
        _: &NonlinearRigidMotion,
        a: &dyn Solid,
        _: &NonlinearRigidMotion,
        b: &dyn Solid,
        _: f32,
        _: f32,
        _: bool,
    ) -> Answer<Option<ShapeCastHit>> {
        if is_ground(a) || is_ground(b) { Ok(None) } else { Err(Unsupported) }
    }
}

const _: () = assert!(STEP % FINE == 0 && LONGEST % STRETCH == 0);
