//! The physics: rigid pieces in `rapier3d` (Apache-2.0, linked as a library, no code of it is copied),
//! with a contact of our own against the distance field.
//!
//! The same start gives the same bits on every run and with any number of threads
//! (`enhanced-determinism`), and an engine that was saved and brought back goes on to the same bits as
//! one that was never stopped. It has to be saved as a whole ([`World::save`]): set up anew from places
//! and speeds it has forgotten the forces between the stones, and the whole pile shivers.

use crate::grid::Grid;
use crate::mortar::{
    Bond, Joint, Mass, Pair, Prop, WITH_THE_WORST, as_one, balance, bonds, broken, harder, parts,
    pressed, strain,
};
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
    Collider, ColliderBuilder, ColliderHandle, NarrowPhase, PhysicsWorld, Pose, RigidBodyBuilder,
    RigidBodyHandle, RigidBodyType, Rotation, Vector,
};
use rapier3d::rayon::prelude::*;
use rendom_core::math::{Turn, Vec3};
use rendom_core::{Column, Error, Failure, Shape, TICKS_PER_SECOND, Table};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Steps of the physics between two stored frames.
const FINE: i64 = 2;
/// Slower than this, in metres a second, a piece sticks: it loses speed at every stored frame, as real stones do. The
/// engine lets a heap rest only as a whole, and one stone that rolls would keep the others creeping. A stone in the
/// air gains more than this in one step, so none hangs there.
const STICKS: f32 = 0.08;
/// Once fewer than this share of all stones move, what touches another sticks at a higher speed: by so much of
/// [`STICKS`] more in each second, up to so many times. Without it the last few of 10,000 roll on for ever.
const FEW: f32 = 0.05;
const RUBS: f32 = 1.5;
const MOST: f32 = 8.0;
/// What is left of its speed then.
const SLOWER: f32 = 0.5;
/// What has come less far than this since the last stored frame, in metres, loses all its speed. The engine holds
/// it by other stones in each step, and between them it would creep down every slope. What loses its hold falls 3 mm in
/// that time.
const SLIPS: f32 = 0.002;
/// What is pushed gets no faster than it was, and twice what pushed it was, and this, in metres a second: a little more
/// than what it falls in a step. A stone that was squeezed into a heavy lump would be shot out of a quiet heap
/// otherwise.
const FROM_NOTHING: f32 = 0.2;
/// Not so a lump that reaches farther than this many stones: a shaft begins to tip as slowly as that.
const TALL: f32 = 10.0;
/// So many stored frames without a way worth a word, and a piece sleeps.
const SLEEPS: u32 = (STRETCH / STEP) as u32;
/// It wakes when something that touches it is faster than this, in metres a second.
const WAKES: f32 = 0.1;
/// A piece that has moved less than this since it was last stored, in metres, is stored where it was. A pile in which
/// one stone still rolls would tremble by hundredths of a millimetre otherwise.
const HOLD: f32 = 0.000_3;
/// A piece that moves less than this in a second counts as resting, in metres: far less than a pixel in each frame.
const STILL: f32 = 0.01;
/// So far below everything a piece is lost, in metres.
const LOST: f32 = 30.0;
/// Weight of a cubic metre. Only its ratio counts, and all pieces have the same.
const DENSITY: f32 = 2_000.0;
/// Two that meet slower than this, in metres a second, make no hit worth a word.
const HIT: f32 = 1.0;
/// The blow at the beginning takes this long, in seconds: the shorter, the harder it tears. Against harder mortar
/// it is as much harder: `burst` says how large the hole is, `mortar` how large the pieces are.
const BLOW: f32 = 0.0035;
/// Rounds of breaking in the blow, and how far a push goes in each, in stones.
const BLOWN: (usize, usize) = (50, 250);
/// The same for a step.
const STEPPED: (usize, usize) = (3, 60);
/// A stone passes on no more than this share of what all its bonds hold together. A harder hit crushes it, and then all
/// stones of its grain feel the rest of it: so grains break off, and not single stones.
const CRUSHED: f32 = 0.1;
/// How much of what a bond feels is new in each step: a hit takes its time to go through a wall, here about ten steps.
const THROUGH: f32 = 0.15;
/// The same for a resting weight.
const SETTLES: f32 = 0.03;
/// Closer than this, in metres, a stone rests on another.
const TOUCHES: f32 = 0.002;
/// Steps from one look at resting weights to the next.
const WEIGHED: u32 = 4;
/// Rounds in which it is found which props bear and which are only touched.
const LIFTED: usize = 2;
/// A lump whose hits cannot load its weakest bond more than this is not looked at.
const HARMLESS: f32 = 0.2;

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
            how: starts
                .map(|s| if s.size[0] > 0.0 { AWAKE } else { GONE })
                .collect(),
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
            shown: (
                table.vec3s("shown_place")?.to_vec(),
                table.turns("shown_turn")?.to_vec(),
            ),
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
            let way = way(
                self.shown.0[row],
                self.shown.1[row],
                before.0[row],
                before.1[row],
                world.stones[row].reach,
            );
            *still = u32::from(way < STILL);
        }
    }

    /// Pieces that have not come to rest.
    pub fn moving(&self) -> usize {
        self.how
            .iter()
            .zip(&self.still)
            .filter(|(how, still)| **how == AWAKE && **still == 0)
            .count()
    }

    /// Pieces that fell out of the scene.
    pub fn lost(&self, plan: &Plan) -> usize {
        let rows = self.how.iter().zip(&plan.starts);
        rows.filter(|(how, start)| **how == GONE && start.size[0] > 0.0)
            .count()
    }
}

/// How far the farthest corner of a piece is moved between two places and turns, at most.
fn way(place: Vec3, turn: Turn, other: Vec3, other_turn: Turn, reach: f32) -> f32 {
    let way = (0..3)
        .map(|i| (place[i] - other[i]).powi(2))
        .sum::<f32>()
        .sqrt();
    let along = (0..4)
        .map(|i| turn[i] * other_turn[i])
        .sum::<f32>()
        .abs()
        .min(1.0);
    // the sine of half the angle between the two
    way + 2.0 * (1.0 - along * along).max(0.0).sqrt() * reach
}

fn slip(a: &Pose, b: &Pose, reach: f32) -> f32 {
    way(
        a.translation.to_array(),
        a.rotation.to_array(),
        b.translation.to_array(),
        b.rotation.to_array(),
        reach,
    )
}

fn v(a: Vec3) -> Vector {
    Vector::new(a[0], a[1], a[2])
}
pub(crate) fn pose(place: Vec3, turn: Turn) -> Pose {
    Pose::from_parts(
        v(place),
        Rotation::from_xyzw(turn[0], turn[1], turn[2], turn[3]).normalize(),
    )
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
        None => ColliderBuilder::cuboid(0.5 * size[0], 0.5 * size[1], 0.5 * size[2])
            .translation(v(middle)),
    })
}

/// A stone inside the engine.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Stone {
    /// `None`: it is not there, or fell out of the scene.
    solid: Option<ColliderHandle>,
    /// Its lump, and its place in the list of it.
    lump: usize,
    slot: usize,
    /// Its own zero in the space of the body of its lump.
    own: Pose,
    /// The middle of its box from its own zero, if the engine wants it there.
    seat: Vector,
    /// What it breaks off with.
    grain: u32,
    /// Half the longest way through it: how far a turn moves its corners.
    reach: f32,
}

/// Stones that hold together, or one alone.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Lump {
    body: RigidBodyHandle,
    /// Rows, from low to high. Empty: it is gone.
    stones: Vec<u32>,
    bonds: Vec<Bond>,
    /// How far a turn moves its farthest corner.
    reach: f32,
    /// How its stones gave way in the step before: where the next answer is looked for.
    ways: Vec<Pair>,
    /// What its stones feel of the hits of the last steps: force, and torque about the middle of the stone.
    felt: Vec<Pair>,
    /// Force, and torque about the middle of the lump, with which it rests: the mean of about the last third of a second.
    rests: Pair,
    /// Where its body was at the last stored frame.
    last: Pose,
    /// Where it lies, and for how many stored frames it has not come farther than [`STILL`] from there, or was only
    /// shuffled ([`SLIPS`]). After a second it sleeps: it is a part of the ground until something that touches it moves.
    lies: Pose,
    calm: u32,
    sleeps: bool,
}

/// Something fell onto something.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Hit {
    /// The faster one of the two.
    pub stone: u32,
    /// Ticks before the end of this stored frame.
    pub ago: i64,
    pub place: Vec3,
    /// Newton seconds.
    pub strength: f32,
    /// How fast they met, in metres a second.
    pub speed: f32,
}

/// How a body moved before a step.
#[derive(Clone, Copy)]
struct Before {
    middle: Vector,
    speed: Vector,
    spin: Vector,
    asleep: bool,
}

/// What the stones of a lump got in one step, by their place in its list.
#[derive(Default)]
struct Got {
    /// Force and torque about the middle of the stone, times the step, from what fell onto it, or it onto.
    hits: Vec<Pair>,
    /// The same of all it only rests on and all that rests on it, together, about the zero of the world. Which stones
    /// bear it is not asked: the engine holds a wall by a few stones of its foot, others in each step and with a push
    /// that jumps. That is good for its motion, but a tower nobody touched fell to pieces of it.
    weight: Pair,
    /// Where it touches what it rests on. How much each of them bears follows from the net ([`strain`]).
    props: Vec<Prop>,
    /// All that pushed it, resting weight too and whichever way, in newton seconds.
    pushes: Vec<f32>,
}

impl Before {
    fn at(&self, place: Vector) -> Vector {
        self.speed + self.spin.cross(place - self.middle)
    }
}

/// The engine with all it remembers.
#[derive(Serialize, Deserialize)]
pub(crate) struct World {
    physics: PhysicsWorld,
    stones: Vec<Stone>,
    lumps: Vec<Lump>,
    floor: f32,
    /// Steps done.
    steps: u32,
    /// Stored frames since nearly all lay still for the first time.
    quiet: u32,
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
        // 9 mm and the work stays the same (examples/measure_sim.rs).
        set.contact_softness.natural_frequency = 90.0;
        // the slots of our contacts are kept from step to step; see `Ground::meet`
        set.contact_clustering = false;
        let dressed = |builder: ColliderBuilder| {
            builder
                .friction(plan.fall.grip)
                .restitution(plan.fall.bounce)
                .density(DENSITY)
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
        for Obstacle {
            middle,
            turn,
            size,
            shape,
        } in &plan.obstacles
        {
            let builder = collider(shape.as_ref(), *size, [0.0; 3])?.position(pose(*middle, *turn));
            floor = floor.min(middle[2] - size.iter().map(|x| x * x).sum::<f32>().sqrt());
            physics.insert_collider(dressed(builder), None);
        }
        if floor == f32::INFINITY {
            floor = plan.bounds()[0][2];
        }
        let mut world = Self {
            physics,
            stones: Vec::new(),
            lumps: Vec::new(),
            floor: floor - LOST,
            steps: 0,
            quiet: 0,
        };
        let mut solids: Vec<Option<ColliderBuilder>> = Vec::with_capacity(plan.starts.len());
        for Start {
            size,
            middle,
            shape,
            ..
        } in &plan.starts
        {
            let shape = shape.checked_sub(1).map(|n| &plan.shapes[n as usize]);
            let there = size[0] > 0.0;
            solids.push(
                there
                    .then(|| collider(shape, *size, *middle))
                    .transpose()?
                    .map(dressed),
            );
            world.stones.push(Stone {
                solid: None,
                lump: usize::MAX,
                slot: 0,
                own: Pose::IDENTITY,
                // the corners of a shape have it in them
                seat: if shape.is_some() {
                    Vector::ZERO
                } else {
                    v(*middle)
                },
                grain: 0,
                reach: 0.5 * size.iter().map(|x| x * x).sum::<f32>().sqrt(),
            });
        }
        let shapes: Vec<_> = solids
            .iter()
            .zip(&plan.starts)
            .map(|(solid, start)| {
                Some((
                    solid.as_ref()?.shape.clone(),
                    pose(start.place, start.turn) * solid.as_ref()?.position,
                ))
            })
            .collect();
        let grains = plan.grains();
        world
            .stones
            .iter_mut()
            .zip(&grains)
            .for_each(|(stone, grain)| stone.grain = grain[0]);
        let bonds = bonds(plan, &shapes, &grains);
        let (of, count) = parts(
            plan.starts.len(),
            bonds.iter().map(|bond| bond.stones.map(|n| n as usize)),
        );
        let mut lumps: Vec<(Vec<u32>, Vec<Bond>)> = vec![Default::default(); count];
        for (row, lump) in of
            .iter()
            .enumerate()
            .filter(|(row, _)| solids[*row].is_some())
        {
            lumps[*lump].0.push(row as u32);
        }
        for bond in bonds {
            lumps[of[bond.stones[0] as usize]].1.push(bond);
        }
        for (rows, bonds) in lumps.into_iter().filter(|(rows, _)| !rows.is_empty()) {
            world.lump(plan, rows, bonds, &mut solids);
        }
        world.blow(plan);
        Ok(world)
    }

    /// Puts a new lump into the engine.
    fn lump(
        &mut self,
        plan: &Plan,
        rows: Vec<u32>,
        bonds: Vec<Bond>,
        solids: &mut [Option<ColliderBuilder>],
    ) {
        let start = |row: u32| &plan.starts[row as usize];
        let first = start(rows[0]);
        let at = match rows.len() {
            1 => pose(first.place, first.turn),
            count => {
                let middle =
                    rows.iter().map(|row| v(start(*row).place)).sum::<Vector>() / count as f32;
                Pose::from_translation(middle)
            }
        };
        let body = RigidBodyBuilder::dynamic()
            .pose(at)
            .linvel(v(first.speed))
            .angvel(v(first.spin))
            .angular_damping(0.15);
        let body = self.physics.insert_body(body);
        for (slot, row) in rows.iter().enumerate() {
            let own = if rows.len() == 1 {
                Pose::IDENTITY
            } else {
                at.inv_mul(&pose(start(*row).place, start(*row).turn))
            };
            let builder = solids[*row as usize]
                .take()
                .expect("each stone is put in once");
            let builder =
                builder.position(own * Pose::from_translation(self.stones[*row as usize].seat));
            let builder = builder.user_data(u128::from(*row) + 1);
            let solid = self.physics.insert_collider(builder, Some(body));
            let stone = &mut self.stones[*row as usize];
            (stone.solid, stone.lump, stone.slot, stone.own) =
                (Some(solid), self.lumps.len(), slot, own);
        }
        if rows.len() > 1 {
            self.physics.bodies[body]
                .recompute_mass_properties_from_colliders(&self.physics.colliders);
            // stones that hold together move together, nearly: the lump takes the middle of their speeds
            let masses = self.masses(&at, &rows);
            let all: f32 = masses.iter().map(|m| m.mass).sum();
            let middle = masses.iter().map(|m| m.middle * m.mass).sum::<Vector>() / all;
            let share = |value: &dyn Fn(&Start, &Mass) -> Vector| {
                rows.iter()
                    .zip(&masses)
                    .map(|(row, m)| value(start(*row), m) * m.mass)
                    .sum::<Vector>()
                    / all
            };
            let spin = share(&|start, _| v(start.spin));
            let speed = share(&|start, m| v(start.speed) + v(start.spin).cross(middle - m.middle));
            let body = &mut self.physics.bodies[body];
            body.set_linvel(speed, true);
            body.set_angvel(spin, true);
        }
        let mut lump = Lump {
            body,
            stones: rows,
            bonds,
            reach: 0.0,
            ways: Vec::new(),
            felt: Vec::new(),
            rests: [Vector::ZERO; 2],
            last: Pose::IDENTITY,
            lies: Pose::IDENTITY,
            calm: 0,
            sleeps: false,
        };
        lump.reach = self.reach(&lump);
        self.lumps.push(lump);
    }

    fn reach(&self, lump: &Lump) -> f32 {
        if lump.stones.len() == 1 {
            return self.stones[lump.stones[0] as usize].reach;
        }
        let middle = self.physics.bodies[lump.body].local_center_of_mass();
        let of = |row: &u32| {
            let stone = &self.stones[*row as usize];
            (stone.own.translation - middle).length() + stone.reach
        };
        lump.stones.iter().map(of).fold(0.0, f32::max)
    }

    /// The bonds of a lump as they lie now.
    fn joints(&self, lump: &Lump) -> Vec<Joint> {
        let of = |bond: &Bond| {
            let [a, b] = bond.stones.map(|row| &self.stones[row as usize]);
            let at = *self.physics.bodies[lump.body].position() * a.own;
            Joint {
                ends: [a.slot, b.slot],
                spot: at * bond.spot,
                normal: at.rotation * bond.normal,
                area: bond.area,
                pull: bond.pull,
            }
        };
        lump.bonds.iter().map(of).collect()
    }

    /// The blow at the beginning: it tears lumps apart, and then each flies as what hit it says.
    fn blow(&mut self, plan: &Plan) {
        if plan.blow.is_empty() {
            return;
        }
        let mut look: Vec<usize> = (0..self.lumps.len())
            .filter(|n| !self.lumps[*n].bonds.is_empty())
            .collect();
        for _ in 0..BLOWN.0 {
            let old = self.lumps.len();
            let torn: Vec<(usize, Vec<bool>, Vec<Pair>)> = look
                .par_iter()
                .map(|n| {
                    let lump = &self.lumps[*n];
                    let masses =
                        self.masses(self.physics.bodies[lump.body].position(), &lump.stones);
                    let push = |(row, m): (&u32, &Mass)| {
                        plan.blow[*row as usize]
                            .map(Vector::from)
                            .map(|x| x * harder(plan.fall.mortar) / BLOW)
                            .into_iter()
                            .zip([m.mass, m.inertia])
                            .map(|(x, m)| x * m)
                            .collect::<Vec<_>>()
                    };
                    let mut loads: Vec<Pair> = lump
                        .stones
                        .iter()
                        .zip(&masses)
                        .map(push)
                        .map(|x| [x[0], x[1]])
                        .collect();
                    let joints = self.joints(lump);
                    balance(&masses, &mut loads, Vector::ZERO);
                    let mut ways = lump.ways.clone();
                    strain(&masses, &joints, &loads, &[], &mut ways, BLOWN.1);
                    (*n, broken(&masses, &joints, &ways, 0.15), ways)
                })
                .collect();
            look.clear();
            for (n, gone, ways) in torn {
                self.lumps[n].ways = ways;
                if gone.contains(&true) {
                    look.push(n);
                    self.tear(n, &gone, None);
                }
            }
            look.extend(old..self.lumps.len());
            look.retain(|n| !self.lumps[*n].bonds.is_empty());
            if look.is_empty() {
                break;
            }
        }
        for lump in &mut self.lumps {
            lump.ways = Vec::new();
        }
        for n in 0..self.lumps.len() {
            let rows = &self.lumps[n].stones;
            let body = self.lumps[n].body;
            let masses = self.masses(self.physics.bodies[body].position(), rows);
            if let ([row], [_]) = (rows.as_slice(), masses.as_slice()) {
                let [push, twist] = plan.blow[*row as usize].map(Vector::from);
                let body = &mut self.physics.bodies[body];
                body.set_linvel(body.linvel() + push, true);
                body.set_angvel(body.angvel() + twist, true);
                continue;
            }
            for (row, mass) in rows.iter().zip(&masses) {
                let [push, twist] = plan.blow[*row as usize].map(Vector::from);
                let body = &mut self.physics.bodies[body];
                body.apply_impulse_at_point(push * mass.mass, mass.middle, true);
                body.apply_torque_impulse(twist * mass.inertia, true);
            }
        }
    }

    /// Breaks bonds of a lump. Where it falls apart, the largest part stays the body it was, and each other becomes one
    /// of its own. `before` and the push each stone has got since then say how the parts go on; without them they go
    /// on as the lump does.
    fn tear(&mut self, n: usize, gone: &[bool], pushed: Option<(&Before, &[f32])>) {
        let mut lump = std::mem::replace(
            &mut self.lumps[n],
            Lump {
                body: RigidBodyHandle::invalid(),
                stones: Vec::new(),
                bonds: Vec::new(),
                reach: 0.0,
                ways: Vec::new(),
                felt: Vec::new(),
                rests: [Vector::ZERO; 2],
                last: Pose::IDENTITY,
                lies: Pose::IDENTITY,
                calm: 0,
                sleeps: false,
            },
        );
        let mut kept = gone.iter().map(|gone| !gone);
        lump.bonds
            .retain(|_| kept.next().expect("a word for each bond"));
        let slot = |row: u32| self.stones[row as usize].slot;
        let (of, count) = parts(
            lump.stones.len(),
            lump.bonds.iter().map(|bond| bond.stones.map(slot)),
        );
        if count == 1 {
            self.lumps[n] = lump;
            return;
        }
        let (ways, felt) = (
            std::mem::take(&mut lump.ways),
            std::mem::take(&mut lump.felt),
        );
        let mut pieces: Vec<Lump> = (0..count)
            .map(|_| Lump {
                body: lump.body,
                stones: Vec::new(),
                bonds: Vec::new(),
                reach: 0.0,
                ways: Vec::new(),
                felt: Vec::new(),
                rests: [Vector::ZERO; 2],
                last: Pose::IDENTITY,
                lies: Pose::IDENTITY,
                calm: 0,
                sleeps: false,
            })
            .collect();
        for bond in lump.bonds {
            pieces[of[slot(bond.stones[0])]].bonds.push(bond);
        }
        for (slot, (row, part)) in lump.stones.iter().zip(&of).enumerate() {
            pieces[*part].stones.push(*row);
            if let Some(way) = ways.get(slot) {
                pieces[*part].ways.push(*way);
            }
            if let Some(felt) = felt.get(slot) {
                pieces[*part].felt.push(*felt);
            }
        }
        let largest = (0..count)
            .rev()
            .max_by_key(|n| pieces[*n].stones.len())
            .expect("there is one");
        let body = &self.physics.bodies[lump.body];
        let (at, spin) = (*body.position(), body.angvel());
        let now = Before {
            middle: at * body.local_center_of_mass(),
            speed: body.linvel(),
            spin,
            asleep: false,
        };
        for (part, mut piece) in pieces.into_iter().enumerate() {
            let masses = self.masses(&at, &piece.stones);
            let all: f32 = masses.iter().map(|m| m.mass).sum();
            let middle = masses.iter().map(|m| m.middle * m.mass).sum::<Vector>() / all;
            // What was hit itself stops as the lump did. What was only held by the rest goes on as before: the bond
            // that would have stopped it is broken.
            let (mut speed, mut spin) = (now.at(middle), now.spin);
            if let Some((before, push)) = pushed {
                let free = before.at(middle)
                    + self.physics.gravity * self.physics.integration_parameters.dt;
                let got: f32 = piece
                    .stones
                    .iter()
                    .map(|row| push[self.stones[*row as usize].slot])
                    .sum();
                let stopped = (got / (all * (speed - free).length()).max(1e-6)).min(1.0);
                speed = free + (speed - free) * stopped;
                spin = before.spin + (spin - before.spin) * stopped;
            }
            let index = if part == largest { n } else { self.lumps.len() };
            if part != largest {
                let first = &self.stones[piece.stones[0] as usize];
                let turned = if piece.stones.len() == 1 {
                    at * first.own
                } else {
                    Pose::from_translation(middle)
                };
                let builder = RigidBodyBuilder::dynamic()
                    .pose(turned)
                    .angular_damping(0.15);
                piece.body = self.physics.insert_body(builder);
                for row in &piece.stones {
                    let stone = &mut self.stones[*row as usize];
                    let solid = stone.solid.expect("a stone of a lump is there");
                    stone.own = if piece.stones.len() == 1 {
                        Pose::IDENTITY
                    } else {
                        turned.inv_mul(&(at * stone.own))
                    };
                    self.physics.colliders.set_parent(
                        solid,
                        Some(piece.body),
                        &mut self.physics.bodies,
                    );
                    let seat = stone.own * Pose::from_translation(stone.seat);
                    self.physics.colliders[solid].set_position_wrt_parent(seat);
                }
            }
            for (slot, row) in piece.stones.iter().enumerate() {
                let stone = &mut self.stones[*row as usize];
                (stone.lump, stone.slot) = (index, slot);
            }
            let handle = piece.body;
            if part == largest {
                self.lumps[n] = piece;
            } else {
                self.lumps.push(piece);
            }
            let body = &mut self.physics.bodies[handle];
            body.recompute_mass_properties_from_colliders(&self.physics.colliders);
            body.set_linvel(speed, true);
            body.set_angvel(spin, true);
            self.lumps[index].reach = self.reach(&self.lumps[index]);
        }
    }

    /// Stones of a lump as they lie when its body is at `at`.
    fn masses(&self, at: &Pose, rows: &[u32]) -> Vec<Mass> {
        let of = |row: &u32| {
            let stone = &self.stones[*row as usize];
            let own = self.physics.colliders[stone.solid.expect("a stone of a lump is there")]
                .mass_properties();
            let inertia = own.principal_inertia();
            Mass {
                middle: *at * (stone.own * Pose::from_translation(stone.seat) * own.local_com),
                mass: own.mass(),
                inertia: (inertia.x + inertia.y + inertia.z) / 3.0,
            }
        };
        rows.iter().map(of).collect()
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
        rapier3d::rayon::ThreadPoolBuilder::new()
            .num_threads(half)
            .build()
            .map_err(|error| {
                let text = format!("no threads for the physics: {error}");
                Error::new(
                    Failure::Engine,
                    "bake.threads",
                    text,
                    "run the command again",
                )
            })
    }

    /// How each lump moves.
    fn moving(&self) -> Vec<Before> {
        let of = |lump: &Lump| match self.physics.bodies.get(lump.body) {
            Some(body) if !lump.stones.is_empty() => Before {
                middle: body.center_of_mass(),
                speed: body.linvel(),
                spin: body.angvel(),
                asleep: body.is_sleeping() || lump.sleeps,
            },
            _ => Before {
                middle: Vector::ZERO,
                speed: Vector::ZERO,
                spin: Vector::ZERO,
                asleep: true,
            },
        };
        self.lumps.iter().map(of).collect()
    }

    /// One step of the engine, what broke in it, and who hit whom.
    fn step(&mut self, ago: i64, hits: &mut BTreeMap<u32, Hit>, touched: &mut BTreeSet<usize>) {
        let before = self.moving();
        self.physics.step();
        self.steps += 1;
        let weigh = self.steps.is_multiple_of(WEIGHED);
        let bonded = self.lumps.iter().any(|lump| !lump.bonds.is_empty());
        let mut got: Vec<Got> = self
            .lumps
            .iter()
            .map(|lump| match lump.bonds.is_empty() {
                true => Got::default(),
                false => {
                    let count = lump.stones.len();
                    Got {
                        hits: vec![[Vector::ZERO; 2]; count],
                        pushes: vec![0.0; count],
                        ..Got::default()
                    }
                }
            })
            .collect();
        let mut woken: BTreeSet<usize> = BTreeSet::new();
        // how fast what pushed each lump was
        let mut pushers: Vec<Option<f32>> = vec![None; self.lumps.len()];
        for pair in self.physics.contact_pairs() {
            let Some(met) = pair.rigid() else { continue };
            let solids =
                [pair.collider1, pair.collider2].map(|solid| &self.physics.colliders[solid]);
            let rows = solids.map(|solid| (solid.user_data as u32).checked_sub(1));
            let speed = |side: usize, place| {
                rows[side].map_or(Vector::ZERO, |row| {
                    before[self.stones[row as usize].lump].at(place)
                })
            };
            let lumps = rows.map(|row| row.map(|row| self.stones[row as usize].lump));
            for side in [0, 1] {
                let Some(sleeper) = lumps[side].filter(|n| self.lumps[*n].sleeps) else {
                    continue;
                };
                let points = met.manifolds.iter().flat_map(|m| &m.points);
                let mut touching = points.filter(|p| p.dist < TOUCHES || p.data.impulse > 0.0);
                if touching
                    .any(|p| speed(1 - side, *solids[0].position() * p.local_p1).length() > WAKES)
                {
                    woken.insert(sleeper);
                }
            }
            if weigh && bonded {
                let touching = |m: &&ContactManifold<ContactManifoldData, ContactData>| {
                    m.points.iter().any(|p| p.dist < TOUCHES)
                };
                for manifold in met.manifolds.iter().filter(touching) {
                    let near: Vec<Vector> = manifold
                        .points
                        .iter()
                        .filter(|p| p.dist < TOUCHES)
                        .map(|p| p.local_p1)
                        .collect();
                    let spot =
                        *solids[0].position() * (near.iter().sum::<Vector>() / near.len() as f32);
                    for (side, way) in [(0, -1.0), (1, 1.0)] {
                        let Some(stone) = rows[side].map(|row| &self.stones[row as usize]) else {
                            continue;
                        };
                        let edge = 2.0 * stone.reach / 3.0_f32.sqrt();
                        let normal = manifold.data.normal * way;
                        got[stone.lump].props.push(Prop {
                            stone: stone.slot,
                            spot,
                            normal,
                            area: 0.3 * edge * edge,
                        });
                    }
                }
            }
            if met
                .manifolds
                .iter()
                .all(|m| m.points.iter().all(|p| p.data.impulse <= 0.0))
            {
                continue;
            }
            let (mut push, mut meets, mut spot) = (0.0_f32, 0.0_f32, Vector::ZERO);
            let points = || {
                let all = met
                    .manifolds
                    .iter()
                    .flat_map(|m| m.points.iter().map(move |point| (m.data.normal, point)));
                all.filter(|(_, point)| point.data.impulse > 0.0)
            };
            let place = |local: Vector| *solids[0].position() * local;
            for (normal, point) in points() {
                let (place, strength) = (place(point.local_p1), point.data.impulse);
                push += strength;
                spot += place * strength;
                meets = meets.max((speed(0, place) - speed(1, place)).dot(normal));
            }
            for side in [0, 1] {
                if let Some(n) = lumps[side] {
                    let pusher = speed(1 - side, spot / push).length();
                    pushers[n] = Some(pushers[n].map_or(pusher, |known| known.max(pusher)));
                }
            }
            for (side, way) in [(0, -1.0), (1, 1.0)].into_iter().filter(|_| bonded) {
                let Some(stone) = rows[side].map(|row| &self.stones[row as usize]) else {
                    continue;
                };
                let got = &mut got[stone.lump];
                if got.pushes.is_empty() {
                    continue;
                }
                got.pushes[stone.slot] += push;
                if meets < HIT {
                    for (normal, point) in points() {
                        let force = normal * (way * point.data.impulse);
                        got.weight[0] += force;
                        got.weight[1] += place(point.local_p1).cross(force);
                    }
                    continue;
                }
                let load = &mut got.hits[stone.slot];
                let middle = place_of_middle(solids[side]);
                for (normal, point) in points() {
                    let force = normal * (way * point.data.impulse);
                    load[0] += force;
                    load[1] += (place(point.local_p1) - middle).cross(force);
                }
            }
            if meets < HIT {
                continue;
            }
            let place = spot / push;
            let fast = |side: usize| speed(side, place).length();
            let Some(stone) = (if rows[1].is_some() && (rows[0].is_none() || fast(1) > fast(0)) {
                rows[1]
            } else {
                rows[0]
            }) else {
                continue;
            };
            let hit = Hit {
                stone,
                ago,
                place: place.to_array(),
                strength: push,
                speed: meets,
            };
            let known = hits.entry(stone).or_insert(hit);
            if hit.strength > known.strength {
                *known = hit;
            }
        }
        for (n, pusher) in pushers.iter().enumerate() {
            if pusher.is_some() {
                touched.insert(n);
            }
            let Some(pusher) = pusher.filter(|_| !self.lumps[n].sleeps) else {
                continue;
            };
            let reach = self.lumps[n].reach;
            let most = before[n].speed.length()
                + before[n].spin.length() * reach
                + 2.0 * pusher
                + FROM_NOTHING;
            let body = &mut self.physics.bodies[self.lumps[n].body];
            let (speed, spin) = (body.linvel(), body.angvel());
            let now = speed.length() + spin.length() * reach;
            if now > most {
                body.set_linvel(speed * (most / now), false);
                body.set_angvel(spin * (most / now), false);
            }
        }
        for n in woken {
            let lump = &mut self.lumps[n];
            (lump.sleeps, lump.calm) = (false, 0);
            self.physics.bodies[lump.body].set_body_type(RigidBodyType::Dynamic, true);
        }
        if bonded {
            self.crack(&before, got, weigh);
        }
    }

    /// Breaks what the hits of a step were too much for.
    fn crack(&mut self, before: &[Before], got: Vec<Got>, weigh: bool) {
        let dt = self.physics.integration_parameters.dt;
        for (lump, got) in self
            .lumps
            .iter_mut()
            .zip(&got)
            .filter(|(_, got)| !got.pushes.is_empty())
        {
            let middle = self.physics.bodies[lump.body].center_of_mass();
            let weight = [
                got.weight[0] / dt,
                (got.weight[1] - middle.cross(got.weight[0])) / dt,
            ];
            lump.rests = [0, 1].map(|k| lump.rests[k] + (weight[k] - lump.rests[k]) * SETTLES);
            lump.felt.resize(got.hits.len(), [Vector::ZERO; 2]);
            for (mean, new) in lump.felt.iter_mut().zip(&got.hits) {
                *mean = [0, 1].map(|k| mean[k] + (new[k] / dt - mean[k]) * THROUGH);
            }
        }
        let look: Vec<usize> = (0..self.lumps.len())
            .filter(|n| {
                let lump = &self.lumps[*n];
                let weakest = lump
                    .bonds
                    .iter()
                    .map(|bond| bond.pull * bond.area)
                    .fold(f32::INFINITY, f32::min);
                let whirl = DENSITY * (before[*n].spin.length() * lump.reach).powi(2);
                let weak = lump
                    .bonds
                    .iter()
                    .map(|bond| bond.pull)
                    .fold(f32::INFINITY, f32::min);
                let pushed: f32 = lump.felt.iter().map(|load| load[0].length()).sum();
                let heavy = weigh && lump.rests[0].length() > HARMLESS * weakest;
                !lump.bonds.is_empty()
                    && !before[*n].asleep
                    && (heavy || pushed > HARMLESS * weakest || whirl > HARMLESS * weak)
            })
            .collect();
        type Torn = (usize, Vec<bool>, Vec<Pair>);
        let torn: Vec<Torn> = look
            .par_iter()
            .map(|n| {
                let lump = &self.lumps[*n];
                let masses = self.masses(self.physics.bodies[lump.body].position(), &lump.stones);
                let joints = self.joints(lump);
                let hits = &lump.felt;
                let mut ways = lump.ways.clone();
                let mut gone = vec![false; joints.len()];
                let mut props = if weigh {
                    got[*n].props.clone()
                } else {
                    Vec::new()
                };
                for round in 0..STEPPED.0 + LIFTED {
                    // each part that is left is balanced for itself
                    let kept: Vec<usize> = (0..joints.len()).filter(|k| !gone[*k]).collect();
                    let (of, count) = parts(masses.len(), kept.iter().map(|k| joints[*k].ends));
                    let mut holds = vec![0.0; masses.len()];
                    for joint in kept.iter().map(|k| &joints[*k]) {
                        joint
                            .ends
                            .iter()
                            .for_each(|end| holds[*end] += joint.pull * joint.area);
                    }
                    // what a stone cannot pass on alone is felt by its grain
                    let mut loads = vec![[Vector::ZERO; 2]; masses.len()];
                    let mut spread: BTreeMap<(usize, u32), Vec<(usize, Pair)>> = BTreeMap::new();
                    for (slot, row) in lump.stones.iter().enumerate() {
                        let share =
                            (CRUSHED * holds[slot] / hits[slot][0].length().max(1e-6)).min(1.0);
                        loads[slot] = hits[slot].map(|x| x * share);
                        let rest = hits[slot].map(|x| x * (1.0 - share));
                        let grain = self.stones[*row as usize].grain;
                        spread
                            .entry((of[slot], grain))
                            .or_default()
                            .push((slot, rest));
                    }
                    for all in spread
                        .values()
                        .filter(|all| all.iter().any(|(_, load)| load[0] != Vector::ZERO))
                    {
                        let some: Vec<Mass> = all.iter().map(|(slot, _)| masses[*slot]).collect();
                        let sum: f32 = some.iter().map(|m| m.mass).sum();
                        let middle = some.iter().map(|m| m.middle * m.mass).sum::<Vector>() / sum;
                        let force: Vector = all.iter().map(|(_, load)| load[0]).sum();
                        let turn = |(slot, load): &(usize, Pair)| {
                            load[1] + (masses[*slot].middle - middle).cross(load[0])
                        };
                        let torque: Vector = all.iter().map(turn).sum();
                        for ((slot, _), own) in all.iter().zip(as_one(&some, middle, force, torque))
                        {
                            loads[*slot] = [loads[*slot][0] + own[0], loads[*slot][1] + own[1]];
                        }
                    }
                    let mut more = false;
                    let mut all: Vec<(Vec<usize>, Vec<usize>)> = vec![Default::default(); count];
                    let mut place = vec![0; masses.len()];
                    for (slot, part) in of.iter().enumerate() {
                        place[slot] = all[*part].0.len();
                        all[*part].0.push(slot);
                    }
                    kept.iter()
                        .for_each(|k| all[of[joints[*k].ends[0]]].1.push(*k));
                    for (slots, ours) in all.into_iter().filter(|(slots, _)| slots.len() > 1) {
                        let some: Vec<Mass> = slots.iter().map(|slot| masses[*slot]).collect();
                        let mut load: Vec<Pair> = slots.iter().map(|slot| loads[*slot]).collect();
                        let net: Vec<Joint> = ours
                            .iter()
                            .map(|k| Joint {
                                ends: joints[*k].ends.map(|end| place[end]),
                                ..joints[*k]
                            })
                            .collect();
                        balance(&some, &mut load, before[*n].spin);
                        let mut way: Vec<Pair> = slots
                            .iter()
                            .filter_map(|slot| ways.get(*slot).copied())
                            .collect();
                        // Its weight, once: parts that have just come off are weighed when they lie on their own.
                        let weighed = count == 1 && !props.is_empty();
                        if weighed {
                            let sum: f32 = some.iter().map(|m| m.mass).sum();
                            let middle =
                                some.iter().map(|m| m.middle * m.mass).sum::<Vector>() / sum;
                            for (load, own) in load.iter_mut().zip(as_one(
                                &some,
                                middle,
                                lump.rests[0],
                                lump.rests[1],
                            )) {
                                *load = [load[0] - own[0], load[1] - own[1]];
                            }
                        }
                        let on: &[Prop] = if weighed { &props } else { &[] };
                        strain(&some, &net, &load, on, &mut way, STEPPED.1);
                        // what is lifted off a prop does not hang on it
                        let lifted: Vec<bool> = on
                            .iter()
                            .map(|prop| pressed(prop, &some, &way) < 0.0)
                            .collect();
                        if lifted.contains(&true) && round < LIFTED {
                            let mut lifted = lifted.into_iter();
                            props.retain(|_| !lifted.next().expect("a word for each prop"));
                            more = true;
                            slots
                                .iter()
                                .zip(&way)
                                .for_each(|(slot, way)| set(&mut ways, *slot, masses.len(), *way));
                            continue;
                        }
                        slots
                            .iter()
                            .zip(&way)
                            .for_each(|(slot, way)| set(&mut ways, *slot, masses.len(), *way));
                        for (k, now) in ours.iter().zip(broken(&some, &net, &way, WITH_THE_WORST)) {
                            gone[*k] = now;
                            more |= now;
                        }
                    }
                    if !more {
                        break;
                    }
                }
                (*n, gone, ways)
            })
            .collect();
        for (n, gone, ways) in torn {
            self.lumps[n].ways = ways;
            if gone.contains(&true) {
                self.tear(n, &gone, Some((&before[n], &got[n].pushes)));
            }
        }
    }

    /// Goes on to the next stored frame. Gives the hardest hit of each stone in it.
    pub fn advance(&mut self, state: &mut State) -> Vec<Hit> {
        let (mut hits, mut touched) = (BTreeMap::new(), BTreeSet::new());
        for step in 1..=FINE {
            self.step((FINE - step) * STEP / FINE, &mut hits, &mut touched);
        }
        // the last of a heap comes to rest by rubbing: more and more, once nearly all lie still
        let moving = |lump: &&Lump| lump.calm == 0 && !lump.sleeps;
        let moves: usize = self
            .lumps
            .iter()
            .filter(moving)
            .map(|lump| lump.stones.len())
            .sum();
        let all: usize = self.lumps.iter().map(|lump| lump.stones.len()).sum();
        if self.quiet > 0 || (moves as f32) < FEW * all as f32 && self.steps > SLEEPS {
            self.quiet += 1;
        }
        let sticks = STICKS * (1.0 + RUBS * self.quiet as f32 / SLEEPS as f32).min(MOST);
        let tall = TALL * self.physics.integration_parameters.length_unit;
        for n in 0..self.lumps.len() {
            let Lump {
                body: handle,
                reach,
                ..
            } = self.lumps[n];
            if self.lumps[n].stones.is_empty() {
                continue;
            }
            let body = &mut self.physics.bodies[handle];
            let (speed, spin) = (body.linvel(), body.angvel());
            let held = reach < tall && slip(&self.lumps[n].last, body.position(), reach) < SLIPS;
            let slow = speed.length() + spin.length() * reach
                < if touched.contains(&n) { sticks } else { STICKS };
            if !body.is_sleeping() && !self.lumps[n].sleeps && (held || slow) {
                let slower = if held { 0.0 } else { SLOWER };
                body.set_linvel(speed * slower, false);
                body.set_angvel(spin * slower, false);
            }
            let lump = &mut self.lumps[n];
            lump.last = *body.position();
            if held || slip(&lump.lies, &lump.last, reach) < STILL {
                lump.calm += 1;
            } else {
                (lump.lies, lump.calm) = (lump.last, 0);
            }
            if lump.calm >= SLEEPS && !lump.sleeps {
                lump.sleeps = true;
                body.set_body_type(RigidBodyType::Fixed, false);
            }
            let at = *body.position();
            let how = if body.is_sleeping() || self.lumps[n].sleeps {
                ASLEEP
            } else {
                AWAKE
            };
            let gone = body.center_of_mass().z < self.floor;
            for row in self.lumps[n].stones.iter().map(|row| *row as usize) {
                let stone = &mut self.stones[row];
                let at = at * stone.own;
                state.place[row] = at.translation.to_array();
                state.turn[row] = at.rotation.to_array();
                state.how[row] = if gone { GONE } else { how };
                let (place, turn) = (&mut state.shown.0[row], &mut state.shown.1[row]);
                if way(
                    state.place[row],
                    state.turn[row],
                    *place,
                    *turn,
                    stone.reach,
                ) > HOLD
                {
                    (*place, *turn) = (state.place[row], state.turn[row]);
                }
                if gone {
                    stone.solid = None;
                }
            }
            if gone {
                self.physics.remove_body(handle);
                self.lumps[n].stones = Vec::new();
                self.lumps[n].bonds = Vec::new();
            }
        }
        hits.into_values().collect()
    }
}

/// Notes how a stone gives way; `count` is how many there are.
fn set(ways: &mut Vec<Pair>, slot: usize, count: usize, way: Pair) {
    ways.resize(count, [Vector::ZERO; 2]);
    ways[slot] = way;
}

/// The middle of the mass of a piece in the world.
fn place_of_middle(solid: &Collider) -> Vector {
    *solid.position() * solid.mass_properties().local_com
}

/// Who answers what touches what: the field through us, all others through the engine.
fn asks(
    grid: &Arc<Grid>,
) -> impl PersistentQueryDispatcher<ContactManifoldData, ContactData> + 'static {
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
            let at = |i: usize, n: u32| {
                [half.x, half.y, half.z][i] * (2.0 * n as f32 / (along[i] - 1) as f32 - 1.0)
            };
            for z in 0..along[2] {
                for y in 0..along[1] {
                    for x in 0..along[0] {
                        let skin = [x, y, z]
                            .iter()
                            .zip(along)
                            .any(|(n, all)| *n == 0 || *n == all - 1);
                        if skin {
                            each(
                                Vector::new(at(0, x), at(1, y), at(2, z)),
                                x + 8 * (y + 8 * z),
                            );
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
            let around =
                &body.vertices_adj_to_face()[first..first + face.num_vertices_or_edges as usize];
            let sum = around
                .iter()
                .fold(Vector::ZERO, |sum, n| sum + points[*n as usize]);
            each(sum / around.len() as f32, 1_024 + n as u32);
            // each edge belongs to two faces that go along it in opposite ways
            for (a, b) in around
                .iter()
                .zip(around.iter().cycle().skip(1))
                .filter(|(a, b)| a < b)
            {
                each(
                    (points[*a as usize] + points[*b as usize]) * 0.5,
                    2_048 + 256 * a + b,
                );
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
                touching.push(Touch {
                    own,
                    place,
                    out: v(out),
                    distance,
                    number,
                });
            }
        });
        let old: Vec<TrackedContact<ContactData>> = manifolds
            .iter()
            .flat_map(|m| m.points.iter().copied())
            .collect();
        let number = |contact: &TrackedContact<ContactData>| {
            if flipped { contact.fid1 } else { contact.fid2 }
        };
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
            let same = groups
                .iter()
                .position(|(normal, _)| normal.dot(touch.out) > SAME_WAY);
            let n = same.or_else(|| {
                groups
                    .iter()
                    .position(|(normal, _)| *normal == Vector::ZERO)
            });
            let n = n.unwrap_or_else(|| {
                groups.push((Vector::ZERO, Vec::new()));
                groups.len() - 1
            });
            if groups[n].0 == Vector::ZERO {
                groups[n].0 = touch.out;
            }
            groups[n].1.push(touch);
        }
        manifolds.resize_with(groups.len(), || {
            ContactManifold::with_data(0, 0, ContactManifoldData::default())
        });
        for (manifold, (_, all)) in manifolds.iter_mut().zip(groups) {
            let kept = four(all, |number| {
                held.contains(&PackedFeatureId::vertex(number))
            });
            if kept.is_empty() {
                continue;
            }
            let out = kept
                .iter()
                .fold(Vector::ZERO, |sum, touch| sum + touch.out)
                .normalize();
            let inward = -(at.rotation.inverse() * out);
            (manifold.local_n1, manifold.local_n2) = if flipped {
                (inward, out)
            } else {
                (out, inward)
            };
            for Touch {
                own,
                place,
                distance,
                number,
                ..
            } in kept
            {
                let (ground, spot) = (PackedFeatureId::face(0), PackedFeatureId::vertex(number));
                let foot = place - out * distance;
                manifold.points.push(TrackedContact::flipped(
                    foot, own, ground, spot, distance, flipped,
                ));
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
    let worth = |t: &Touch| {
        (if held(t.number) { HELD } else { 1.0 }) / (1.0 + (t.distance - deepest) / 0.001)
    };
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
        let best = all
            .iter()
            .map(|t| (score(t), t))
            .reduce(|a, b| if b.0 > a.0 { b } else { a });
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
    fn intersection_test(
        &self,
        _: &Pose,
        _: &dyn Solid,
        _: &dyn Solid,
    ) -> Answer<ShapeIntersection> {
        Err(Unsupported)
    }
    fn distance(&self, _: &Pose, _: &dyn Solid, _: &dyn Solid) -> Answer<ShapeDistance> {
        Err(Unsupported)
    }
    fn contact(&self, _: &Pose, _: &dyn Solid, _: &dyn Solid, _: f32) -> Answer<Option<Contact>> {
        Err(Unsupported)
    }
    fn closest_points(
        &self,
        _: &Pose,
        _: &dyn Solid,
        _: &dyn Solid,
        _: f32,
    ) -> Answer<ClosestPoints> {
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
        if is_ground(a) || is_ground(b) {
            Ok(None)
        } else {
            Err(Unsupported)
        }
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
        if is_ground(a) || is_ground(b) {
            Ok(None)
        } else {
            Err(Unsupported)
        }
    }
}

const _: () = assert!(STEP % FINE == 0 && LONGEST % STRETCH == 0);
