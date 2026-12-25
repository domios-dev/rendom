//! What is simulated: the start of every piece, what stands in the way, and how they behave.
//!
//! Everything is a value at the moment the simulation begins, and times count from there. So a
//! strike that moves, a camera, a light or a look changes nothing here.

use crate::SOLVER;
use rendom_core::attribute::PIECE_MOVING;
use rendom_core::math::{Turn, Vec3, add, cross, rotate, rotate_back, scale, sub};
use rendom_core::{Digest, Error, Failure, Name, PieceNow, Shape, Strikes, Table, Tick, random};
use rendom_motion::operator::Port;
use rendom_motion::simulate::{self, Fall};
use rendom_motion::{Graph, Operator, pieces_at};
use rendom_scene::{Build, Object, Scene};
use std::collections::BTreeMap;

/// Objects that fall together: their nodes `simulate` have the same name.
#[derive(Debug, Clone)]
pub struct Simulation<'a> {
    /// The name of the nodes.
    pub name: Name,
    /// The objects, in the order of the scene.
    pub objects: Vec<&'a Object>,
    /// How their pieces behave.
    pub fall: Fall,
}

/// A piece when it comes loose.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Start {
    /// Its own zero in the world.
    pub place: Vec3,
    /// Its turn.
    pub turn: Turn,
    /// Metres a second.
    pub speed: Vec3,
    /// Radians a second, around the axes of the world.
    pub spin: Vec3,
    /// Its size at this moment. Zero: it is not there and takes no part.
    pub size: Vec3,
    /// The middle of its box from its own zero, along its own axes.
    pub middle: Vec3,
    /// 0 is a box, else the place in [`Start::shape`]'s list, from 1.
    pub shape: u32,
}

/// Something that stands in the way and never moves.
#[derive(Debug, Clone, PartialEq)]
pub struct Obstacle {
    /// The middle of its box.
    pub middle: Vec3,
    /// Its turn.
    pub turn: Turn,
    /// The full size of its box.
    pub size: Vec3,
    /// A convex body in this box instead of the box.
    pub shape: Option<Shape>,
}

/// All a solver needs, besides the distance field.
#[derive(Debug, Clone)]
pub struct Plan {
    /// The objects with their first row.
    pub objects: Vec<(Name, usize)>,
    /// Column `id` of all pieces, joined.
    pub ids: Vec<u32>,
    /// All pieces, joined.
    pub starts: Vec<Start>,
    /// The shapes of the pieces.
    pub shapes: Vec<Shape>,
    /// What stands in the way.
    pub obstacles: Vec<Obstacle>,
    /// The box in which the distance field counts, if the film has one: where its objects are, and not
    /// farther than the pieces can come.
    pub field: Option<[Vec3; 2]>,
    /// How they behave.
    pub fall: Fall,
    /// The seed of the film, for everything that is uneven.
    pub seed: u64,
    /// What the blow at the beginning adds to the speed and spin of each loose piece. Empty without a blow.
    pub blow: Vec<[Vec3; 2]>,
}

/// How far from its rest a piece may be looked for, in ticks, when its speed is asked.
const NEAR: i64 = 48;
/// Thickness of the ground under a plane, in metres, so that nothing falls through at speed.
const GROUND: f32 = 2.0;
/// Share of the grains that a blow shatters.
const SHATTERED: f32 = 0.35;
/// Water carries no stone.
const WATER: &str = "material.water";

fn refused(code: &str, message: String, next: impl Into<String>) -> Error {
    Error::new(Failure::Refused, code, message, next)
}

/// The number of the grain a place lies in: that of the nearest of points strewn one to a cell.
fn grain(place: Vec3, cell: f32, seed: u32) -> u32 {
    let own = place.map(|x| (x / cell).floor());
    let mut best = (f32::INFINITY, 0);
    for n in 0..27 {
        let at = add(
            own,
            [
                (n % 3) as f32 - 1.0,
                (n / 3 % 3) as f32 - 1.0,
                (n / 9) as f32 - 1.0,
            ],
        );
        let number = at.iter().fold(seed, |all, x| {
            random::of_element(all ^ (*x as i32 as u32), 50)
        });
        let dice = [51, 52, 53].map(|k| random::unit(random::of_element(number, k)));
        let far: f32 = sub(scale(add(at, dice), cell), place)
            .iter()
            .map(|x| x * x)
            .sum();
        if far < best.0 {
            best = (far, number);
        }
    }
    best.1
}

/// The simulations of a scene, in the order of the names of their objects ([`Scene::by_name`]).
pub fn simulations<'a>(scene: &'a Scene, strikes: &Strikes) -> Result<Vec<Simulation<'a>>, Error> {
    let mut all: Vec<Simulation> = Vec::new();
    for object in scene.by_name() {
        let graph = match &object.build {
            Build::Solid { operators, .. } | Build::Pieces { operators, .. } => operators,
            Build::Copies { operators, .. } if simulate::node(operators).is_some() => {
                return Err(refused(
                    "simulate.copies",
                    format!(
                        "\"{}\" holds copies, and copies cannot fall and collide yet",
                        object.name
                    ),
                    "write the pieces that fall as an object of pieces",
                ));
            }
            _ => continue,
        };
        let (Some(node), Some(fall)) = (simulate::node(graph), simulate::fall(graph, strikes)?)
        else {
            continue;
        };
        match all.iter_mut().find(|other| other.name == node.name) {
            None => all.push(Simulation {
                name: node.name.clone(),
                objects: vec![object],
                fall,
            }),
            Some(same) if same.fall == fall => same.objects.push(object),
            Some(same) => {
                return Err(refused(
                    "bake.knobs_differ",
                    format!(
                        "\"{}\" of \"{}\" and of \"{}\" fall together, but their values differ",
                        node.name, same.objects[0].name, object.name
                    ),
                    "give both the same values, or give one node another name; then they do not touch each other",
                ));
            }
        }
    }
    Ok(all)
}

/// The motion of an object up to its simulation. An operator of the film that moves nothing and writes a value, such as
/// heat, does not count here: it goes on while the pieces fall.
fn motion(object: &Object, graph: &Graph, film: &[Operator]) -> Result<Graph, Error> {
    let left = simulate::before(&simulate::moving(graph, film));
    let mut gone = film.iter().filter(|operator| {
        let used = |all: &Graph| all.nodes.iter().any(|node| node.operator == operator.name);
        used(graph) && !used(&left)
    });
    let moving = |port: &&Port| {
        PIECE_MOVING
            .iter()
            .any(|(name, _)| *name == port.name.as_str())
    };
    if let Some((operator, port)) = gone.find_map(|o| Some((o, o.reads.iter().find(moving)?))) {
        return Err(refused(
            "bake.value_reads_place",
            format!(
                "\"{}\" of \"{}\" reads \"{}\" and would not see where the simulation brings the piece",
                operator.name, object.name, port.name
            ),
            "read what the piece has at rest, such as rest_place or a column of the table",
        ));
    }
    Ok(left)
}

/// Pieces of an object at a tick, by its script alone.
fn script(
    object: &Object,
    graph: &Graph,
    strikes: &Strikes,
    tick: Tick,
) -> Result<Vec<PieceNow>, Error> {
    let (table, _) = object.pieces().expect("only pieces are asked");
    pieces_at(&table, object.id(), graph, strikes, tick).map_err(|error| {
        if error.code != "operator.no_cpu_version" {
            return error;
        }
        refused(
            "bake.film_operator",
            format!("\"{}\" is moved by an operator of the film, so nobody knows where its pieces come loose", object.name),
            "move it with operators of the engine; an operator of the film may write values such as heat beside them",
        )
    })
}

fn turn_speed(before: Turn, now: Turn, seconds: f32) -> Vec3 {
    let [ax, ay, az, aw] = now;
    let [bx, by, bz, bw] = [-before[0], -before[1], -before[2], before[3]];
    let way = [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ];
    let along = aw * bw - ax * bx - ay * by - az * bz;
    // for a small turn the vector part is half the angle
    scale(way, 2.0 * along.signum() / seconds)
}

impl Plan {
    /// Looks up everything at the moment the pieces come loose.
    pub fn new(scene: &Scene, strikes: &Strikes, simulation: &Simulation) -> Result<Self, Error> {
        let fall = simulation.fall;
        let mut plan = Self {
            objects: Vec::new(),
            ids: Vec::new(),
            starts: Vec::new(),
            shapes: Vec::new(),
            obstacles: Vec::new(),
            field: None,
            fall,
            seed: scene.seed,
            blow: Vec::new(),
        };
        for object in &simulation.objects {
            plan.add(object, &scene.film.operators, strikes)?;
        }
        if plan.starts.iter().all(|start| start.size[0] <= 0.0) {
            return Err(refused(
                "bake.nothing_there",
                format!(
                    "no piece of \"{}\" is there when it begins",
                    simulation.name
                ),
                "begin later, or correct `birth` and `grow` of the pieces",
            ));
        }
        plan.burst();
        for object in scene.by_name() {
            if !simulation.objects.iter().any(|own| own.name == object.name) {
                plan.stand(scene, object, strikes)?;
            }
        }
        plan.field = plan.field_box(scene);
        Ok(plan)
    }

    fn add(&mut self, object: &Object, film: &[Operator], strikes: &Strikes) -> Result<(), Error> {
        let (table, graph) = object.pieces().expect("a simulation has only pieces");
        let rest = table.pieces(object.id())?;
        let graph = motion(object, graph, film)?;
        let [now, one, two] = [0, NEAR, 2 * NEAR]
            .map(|ticks| script(object, &graph, strikes, Tick(self.fall.at.0 - ticks)));
        let (now, one, two) = (now?, one?, two?);
        let (shape_of, list) = object.shapes();
        let first_shape = self.shapes.len() as u32;
        self.shapes.extend_from_slice(list);
        self.objects.push((object.name.clone(), self.starts.len()));
        let seconds = Tick(NEAR).seconds() as f32;
        for (row, (rest, now)) in rest.iter().zip(&now).enumerate() {
            let there = now.size.iter().all(|size| *size > 0.0);
            let moves =
                there && now.at_rest == 0 && one[row].size[0] > 0.0 && two[row].size[0] > 0.0;
            let (mut speed, mut spin) = ([0.0; 3], [0.0; 3]);
            if moves {
                let (a, b, c) = (now.place, one[row].place, two[row].place);
                speed = std::array::from_fn(|i| {
                    (3.0 * (a[i] - b[i]) - (b[i] - c[i])) / (2.0 * seconds)
                });
                spin = turn_speed(one[row].turn, now.turn, seconds);
            }
            self.ids.push(rest.id);
            self.starts.push(Start {
                place: now.place,
                turn: now.turn,
                speed,
                spin,
                size: if there { now.size } else { [0.0; 3] },
                middle: if there {
                    rotate_back(now.turn, sub(rest.middle(now), now.place))
                } else {
                    [0.0; 3]
                },
                shape: match shape_of.get(row) {
                    None | Some(0) => 0,
                    Some(number) => first_shape + number,
                },
            });
        }
        Ok(())
    }

    /// The small and the large grain of each piece: mortar is weak between them, so a wall breaks into them. The harder
    /// the mortar, the larger what stays together.
    pub(crate) fn grains(&self) -> Vec<[u32; 2]> {
        let [low, high] = self.bounds();
        let wide = (high[0] - low[0]).max(high[1] - low[1]).max(self.stone());
        // about the long side of a stone
        let edge = 2.0 * self.stone();
        let small = (1.0 + 6.0 * self.fall.mortar * self.fall.mortar) * edge;
        let cells = [small, (0.4 * wide).max(2.0 * small)];
        let of = |start: &Start| {
            [0, 1].map(|k| grain(sub(start.place, low), cells[k], self.seed as u32 ^ k as u32))
        };
        self.starts.iter().map(of).collect()
    }

    /// The blow at one side of the foot, `from`. It pushes outward and to that side. What is near
    /// flies, one patch hard and the next hardly; it dies out with distance upward and to the other side. That side of
    /// a tower stays as a hinge, a tenth of its width, and what stands above falls over the gap.
    fn burst(&mut self) {
        let burst = self.fall.burst;
        if burst <= 0.0 {
            return;
        }
        let seed = self.seed as u32;
        let [low, high] = self.bounds();
        let wide = (high[0] - low[0]).max(high[1] - low[1]).max(1e-3);
        let tall = high[2] - low[2];
        let side = self.fall.from.to_radians();
        let (side, middle) = (
            [side.cos(), side.sin()],
            [0.5 * (low[0] + high[0]), 0.5 * (low[1] + high[1])],
        );
        let heart = low[2] + (0.2 * tall).min(0.15 * wide);
        let throw = |place: Vec3, own: f32| {
            let out = [place[0] - middle[0], place[1] - middle[1], place[2] - heart];
            // 0 at the side that is blown, 1 where the blow has lost half of its force: 0.9 of the width away
            let across = out[0] * side[0] + out[1] * side[1];
            let away = ((0.5 - across / wide) / 0.9).hypot((out[2] / (0.45 * wide)).max(0.0));
            // outward and to the side that is blown, so that nothing stays under what shall fall there
            let way = [out[0] + 0.4 * wide * side[0], out[1] + 0.4 * wide * side[1]];
            let far = way[0].hypot(way[1]).max(0.1 * wide);
            let way = [
                way[0] / far,
                way[1] / far,
                0.15 + 0.2 * (out[2] / wide).clamp(-0.5, 0.5),
            ];
            scale(way, burst * own / (1.0 + away.powi(8)))
        };
        // what lies together goes together, one patch hard and the next hardly
        let force = |patch: u32| 0.5 + random::unit(patch);
        let one = |(id, start): (&u32, &Start)| {
            let dice = |n| random::unit(random::of_element(id ^ seed, n));
            let patch = [0, 1, 2]
                .map(|i| ((start.place[i] - middle[i % 2]) / (0.18 * wide)).floor() as i32 as u32);
            let patch = patch
                .iter()
                .fold(seed, |all, n| random::of_element(all ^ n, 45));
            let push = throw(start.place, force(patch) * (0.85 + 0.3 * dice(40)));
            let edge = start.size.iter().copied().fold(0.05, f32::max);
            let twist = [dice(42) - 0.5, dice(43) - 0.5, dice(44) - 0.5];
            let hard = push.iter().map(|x| x * x).sum::<f32>().sqrt();
            [
                push,
                add(
                    scale(cross([0.0, 0.0, 1.0], push), 0.4 / edge),
                    scale(twist, 0.4 * hard / edge),
                ),
            ]
        };
        if self.fall.mortar > 0.0 {
            let grains = self.grains();
            let mut middles: BTreeMap<u32, (Vec3, f32)> = BTreeMap::new();
            for (start, [grain, _]) in self
                .starts
                .iter()
                .zip(&grains)
                .filter(|(start, _)| start.size[0] > 0.0)
            {
                let (sum, count) = middles.entry(*grain).or_default();
                (*sum, *count) = (add(*sum, start.place), *count + 1.0);
            }
            let fly = |((id, start), [grain, _]): ((&u32, &Start), &[u32; 2])| {
                if start.size[0] <= 0.0 || random::unit(random::of_element(*grain, 46)) < SHATTERED
                {
                    return one((id, start));
                }
                let (sum, count) = middles[grain];
                [
                    throw(
                        scale(sum, 1.0 / count),
                        force(random::of_element(*grain, 45)),
                    ),
                    [0.0; 3],
                ]
            };
            self.blow = self
                .ids
                .iter()
                .zip(&self.starts)
                .zip(&grains)
                .map(fly)
                .collect();
            return;
        }
        self.blow = self.ids.iter().zip(&self.starts).map(one).collect();
    }

    /// The lowest and highest place of the pieces.
    pub fn bounds(&self) -> [Vec3; 2] {
        let there = self.starts.iter().filter(|start| start.size[0] > 0.0);
        there.fold(
            [[f32::INFINITY; 3], [f32::NEG_INFINITY; 3]],
            |[low, high], start| {
                [
                    std::array::from_fn(|i| low[i].min(start.place[i])),
                    std::array::from_fn(|i| high[i].max(start.place[i])),
                ]
            },
        )
    }

    /// An object that takes no part stands in the way, if it stands.
    fn stand(&mut self, scene: &Scene, object: &Object, strikes: &Strikes) -> Result<(), Error> {
        let look = scene.looks.get(&object.look);
        if !object.casts || look.is_some_and(|look| look.kind.as_str() == WATER) {
            return Ok(());
        }
        if let Build::Plane = object.build {
            let top = [0.0, 0.0, 0.5 * (object.size[2] - GROUND)];
            self.obstacles.push(Obstacle {
                middle: add(object.at, rotate(object.turn(), top)),
                turn: object.turn(),
                size: [object.size[0], object.size[1], GROUND],
                shape: None,
            });
            return Ok(());
        }
        let Some((table, graph)) = object.pieces() else {
            return Ok(());
        };
        // One that is moved by the film or by another simulation is nobody's ground.
        let graph = simulate::moving(graph, &scene.film.operators);
        let now = match pieces_at(&table, object.id(), &graph, strikes, self.fall.at) {
            Ok(now) => now,
            Err(error)
                if matches!(
                    error.code.as_str(),
                    "operator.no_cpu_version" | "operator.not_baked"
                ) =>
            {
                return Ok(());
            }
            Err(error) => return Err(error),
        };
        let (shape_of, list) = object.shapes();
        for (row, now) in now.iter().enumerate().filter(|(_, now)| now.at_rest == 1) {
            let shape = shape_of.get(row).filter(|number| **number > 0);
            self.obstacles.push(Obstacle {
                middle: now.place,
                turn: now.turn,
                size: now.size,
                shape: shape.map(|number| list[*number as usize - 1].clone()),
            });
        }
        Ok(())
    }

    /// Where the distance field may be met.
    fn field_box(&self, scene: &Scene) -> Option<[Vec3; 2]> {
        scene.film.distance.as_ref()?;
        let fields = scene
            .objects
            .iter()
            .filter(|o| matches!(o.build, Build::Field));
        let mut all = [[f32::INFINITY; 3], [f32::NEG_INFINITY; 3]];
        for object in fields {
            for corner in 0..8 {
                let own = std::array::from_fn(|i| {
                    (if corner >> i & 1 == 1 { 0.5 } else { -0.5 }) * object.size[i]
                });
                let place = add(object.at, rotate(object.turn(), own));
                all[0] = std::array::from_fn(|i| all[0][i].min(place[i]));
                all[1] = std::array::from_fn(|i| all[1][i].max(place[i]));
            }
        }
        let [low, high] = self.bounds();
        let long = |v: &Vec3| v.iter().map(|x| x * x).sum::<f32>().sqrt();
        let fastest = self
            .starts
            .iter()
            .map(|s| long(&s.speed))
            .fold(0.0, f32::max)
            + self
                .blow
                .iter()
                .map(|blow| long(&blow[0]))
                .fold(0.0, f32::max);
        let drop = (high[2] - all[0][2]).max(0.0);
        let air = (2.0 * drop / self.fall.gravity.max(1.0)).sqrt();
        let reach = 5.0 + drop + fastest * air;
        // whole metres, so that a stone moved by a finger does not move the grid
        let near = [
            [
                (low[0] - reach).floor(),
                (low[1] - reach).floor(),
                f32::NEG_INFINITY,
            ],
            [
                (high[0] + reach).ceil(),
                (high[1] + reach).ceil(),
                f32::INFINITY,
            ],
        ];
        let low: Vec3 = std::array::from_fn(|i| all[0][i].max(near[0][i]));
        let high: Vec3 = std::array::from_fn(|i| all[1][i].min(near[1][i]));
        low.iter()
            .zip(&high)
            .all(|(low, high)| low < high)
            .then_some([low, high])
    }

    /// The edge of a middling stone, in metres.
    pub fn stone(&self) -> f32 {
        let there = self.starts.iter().filter(|start| start.size[0] > 0.0);
        let mut edges: Vec<f32> = there
            .map(|start| start.size.iter().copied().fold(f32::INFINITY, f32::min))
            .collect();
        edges.sort_by(f32::total_cmp);
        edges[edges.len() / 2]
    }

    /// Digest of everything the places of the pieces follow from. `field` is that of the sampled
    /// distance field. How long it runs is not in it.
    pub fn source(&self, field: Option<Digest>) -> Digest {
        let Fall {
            bounce,
            grip,
            gravity,
            mortar,
            ..
        } = self.fall;
        let mut pieces: Vec<u8> = Vec::with_capacity(self.starts.len() * 80);
        for (id, start) in self.ids.iter().zip(&self.starts) {
            pieces.extend(id.to_le_bytes());
            pieces.extend(start.shape.to_le_bytes());
            let Start {
                place,
                turn,
                speed,
                spin,
                size,
                middle,
                shape: _,
            } = start;
            for part in [&place[..], turn, speed, spin, size, middle] {
                pieces.extend_from_slice(bytemuck::cast_slice(part));
            }
        }
        let faces = |shape: &Shape| {
            shape
                .faces
                .iter()
                .flatten()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<u8>>()
        };
        let shapes: Vec<Vec<u8>> = self.shapes.iter().map(faces).collect();
        let obstacles = self.obstacles.iter().map(|obstacle| {
            let Obstacle {
                middle,
                turn,
                size,
                shape,
            } = obstacle;
            let own = [&middle[..], turn, size].concat();
            let mut bytes: Vec<u8> = bytemuck::cast_slice(&own).to_vec();
            bytes.extend(shape.iter().flat_map(faces));
            bytes
        });
        let obstacles: Vec<Vec<u8>> = obstacles.collect();
        let objects: Vec<u8> = serde_json::to_vec(&self.objects).expect("plain data");
        let knobs = [bounce, grip, gravity, mortar];
        let field = field.map_or(Vec::new(), |digest| digest.0.to_vec());
        let seed = if mortar > 0.0 {
            self.seed.to_le_bytes()
        } else {
            [0; 8]
        };
        let mut parts = vec![
            ("solver", SOLVER.as_bytes()),
            ("objects", &objects),
            ("pieces", &pieces),
            ("knobs", bytemuck::cast_slice(&knobs)),
            ("field", &field),
            ("blow", bytemuck::cast_slice(&self.blow)),
            // the mortar is uneven after it
            ("seed", &seed),
        ];
        parts.extend(shapes.iter().map(|shape| ("shape", shape.as_slice())));
        parts.extend(
            obstacles
                .iter()
                .map(|obstacle| ("obstacle", obstacle.as_slice())),
        );
        Digest::of_parts(parts)
    }
}

/// Digest of the words of the scene that a simulation is made from. Cheaper than [`Plan::source`], and
/// free of calculated numbers, which another machine may round in another way. The same words give the
/// same simulation; other words may give the same, too.
pub fn words(scene: &Scene, strikes: &Strikes, simulation: &Simulation) -> Digest {
    let mut parts: Vec<(&str, Vec<u8>)> = vec![
        ("solver", SOLVER.into()),
        ("name", simulation.name.as_str().into()),
        ("strikes", json(strikes)),
        ("seed", scene.seed.to_le_bytes().into()),
    ];
    for object in scene.by_name() {
        let look = scene.looks.get(&object.look);
        let water = look.is_some_and(|look| look.kind.as_str() == WATER);
        let place = (
            &object.name,
            object.size,
            object.at,
            object.yaw,
            object.casts,
            water,
        );
        parts.push(("object", json(&place)));
        let (kind, table, graph): (_, Option<&Table>, Option<&Graph>) = match &object.build {
            Build::Solid { extra, operators } => ("solid", Some(extra), Some(operators)),
            Build::Pieces {
                table, operators, ..
            } => ("pieces", Some(table), Some(operators)),
            Build::Copies {
                table, operators, ..
            } => ("copies", Some(table), Some(operators)),
            Build::Points { .. } => ("points", None, None),
            Build::Plane => ("plane", None, None),
            Build::Field => ("field", None, None),
        };
        parts.push(("kind", kind.into()));
        parts.push(("motion", json(&graph)));
        for (name, column) in table.iter().flat_map(|table| &table.columns) {
            parts.push(("column", name.as_str().into()));
            parts.push(("values", column.bytes().into()));
        }
        parts.push(("shapes", json(&object.shapes().1)));
    }
    Digest::of_parts(parts.iter().map(|(name, bytes)| (*name, bytes.as_slice())))
}

fn json(value: &impl serde::Serialize) -> Vec<u8> {
    serde_json::to_vec(value).expect("plain data can always be written")
}
