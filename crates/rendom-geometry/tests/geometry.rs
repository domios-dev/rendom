//! The card against a slow and obvious calculation, small and with the validation layer.
mod plain;

use plain::{Plain, add, cross, dot, length, scale, sub, wide};
use rendom_core::math::{Vec3, normalize, rotate, turn_around};
use rendom_core::random::{of_element, unit};
use rendom_core::time::sample_tick;
use rendom_core::{
    Camera, Column, Hit, Name, ObjectId, PieceNow, PieceRest, Ray, Strikes, Table, Tick, When,
};
use rendom_geometry::*;
use rendom_gpu::{Device, DeviceOptions};
use rendom_graph::{Graph, Kernels, Runner};
use rendom_motion::{Motion, Node, Value, pieces_at};
use rendom_shader::{Compiler, ShaderSource};
use rendom_shading::Look;
use rendom_shading::params::ParamSet;
use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};

static GPU: LazyLock<Device> = LazyLock::new(|| {
    Device::new(DeviceOptions {
        validation: true,
        ..Default::default()
    })
    .unwrap()
});
static ONE: Mutex<()> = Mutex::new(());

const FAR: [Vec3; 2] = [[-20.0; 3], [20.0; 3]];

/// The card with one world on it.
struct Card {
    geometry: Geometry,
    runner: Runner,
    _one: MutexGuard<'static, ()>,
}

fn card(world: &World) -> Card {
    let one = ONE.lock().unwrap_or_else(PoisonError::into_inner);
    let mut kernels = Kernels::new(&GPU, Compiler::new());
    Card {
        geometry: Geometry::new(&GPU, &mut kernels, world).unwrap(),
        runner: Runner::new(&GPU),
        _one: one,
    }
}

fn moment(tick: i64) -> Moment {
    Moment {
        tick: Tick(tick),
        frame: 0,
        field: FAR,
        pixel: 0.001,
        values: None,
        lean: None,
    }
}

fn slate() -> rendom_shading::Stone {
    Look::defaults().slate
}

impl Card {
    /// Hits and shadow answers for some rays at one moment.
    fn ask(
        &mut self,
        landed: &[usize],
        now: &[PieceNow],
        at: Moment,
        rays: &[Ray],
    ) -> (Vec<Hit>, Vec<u32>, Counts) {
        self.ask_as(landed, now, at, rays, [rays.len() as u32, 1], 1)
    }

    /// The same, with the rays as a picture of this size with `each` rays for every pixel.
    fn ask_as(
        &mut self,
        landed: &[usize],
        now: &[PieceNow],
        at: Moment,
        rays: &[Ray],
        size: [u32; 2],
        each: u32,
    ) -> (Vec<Hit>, Vec<u32>, Counts) {
        let mut g = Graph::new(format!("tick {}", at.tick.0));
        let mut frame = self.geometry.frame(&mut g, landed).unwrap();
        let places = (!now.is_empty()).then(|| {
            let places = g.temp_buffer("places", PIECE_BYTES * now.len() as u64);
            g.upload(places, now);
            places
        });
        frame.sample(&mut g, places, at).unwrap();
        let list = g.temp_buffer("rays", RAY_BYTES * rays.len() as u64);
        g.upload(list, rays);
        let hits = g.temp_buffer("hits", HIT_BYTES * rays.len() as u64);
        let picture = if each == 1 { size } else { [rays.len() as u32, 1] };
        frame.trace(&mut g, list, hits, picture, false);
        let free = g.temp_buffer("free", 4 * rays.len() as u64);
        frame.shadow(&mut g, list, free, size, each);
        let (hits, free) = (g.read_back(hits), g.read_back(free));
        frame.end(&mut g);
        let done = self.runner.run(g).unwrap();
        let counts = self.geometry.finish(&done, frame).unwrap();
        let mut hits = done.values::<Hit>(hits).unwrap();
        hits.truncate(rays.len());
        (
            hits,
            done.values(free).unwrap()[..rays.len()].to_vec(),
            counts,
        )
    }
}

/// Numbers from 0 to 1 in a fixed order.
struct Dice(u32);
impl Dice {
    fn roll(&mut self) -> f32 {
        self.0 += 1;
        unit(of_element(77, self.0))
    }
    fn between(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.roll()
    }
    fn place(&mut self, low: Vec3, high: Vec3) -> Vec3 {
        std::array::from_fn(|i| self.between(low[i], high[i]))
    }
    fn way(&mut self) -> Vec3 {
        loop {
            let v = self.place([-1.0; 3], [1.0; 3]);
            let n = v.iter().map(|x| x * x).sum::<f32>();
            if (0.01..1.0).contains(&n) {
                return normalize(v);
            }
        }
    }
    fn turn(&mut self) -> [f32; 4] {
        let axis = self.way();
        turn_around(axis, self.between(-3.1, 3.1))
    }
}

fn ray(from: Vec3, way: Vec3) -> Ray {
    Ray {
        from,
        farthest: 1000.0,
        way,
        travelled: 0.0,
    }
}

fn toward(from: Vec3, to: Vec3) -> Ray {
    ray(from, normalize(rendom_core::math::sub(to, from)))
}

/// Turned boxes between two corners, with ids from 1.
fn boxes(dice: &mut Dice, count: usize, low: Vec3, high: Vec3, object: u32) -> Vec<PieceRest> {
    let mut column = |f: &mut dyn FnMut(&mut Dice) -> Vec3| (0..count).map(|_| f(dice)).collect();
    let places = column(&mut |d| d.place(low, high));
    let sizes = column(&mut |d| d.place([0.15; 3], [1.1; 3]));
    let turns = (0..count).map(|_| dice.turn()).collect();
    Table::default()
        .with("id", Column::U32((1..=count as u32).collect()))
        .with("rest_place", Column::Vec3(places))
        .with("full_size", Column::Vec3(sizes))
        .with("rest_turn", Column::Turn(turns))
        .pieces(ObjectId(object))
        .unwrap()
}

fn resting(rest: &[PieceRest]) -> Vec<PieceNow> {
    (0u32..).zip(rest).map(|(row, r)| r.resting(row)).collect()
}

fn field(name: &str) -> Option<Field> {
    Some(Field::new(format!(
        "{}/tests/fields/{name}.slang",
        env!("CARGO_MANIFEST_DIR")
    )))
}

/// Two hundred turned boxes of two objects, landed and flying, a floor, and three balls as
/// a field: 20,000 rays from everywhere, many of them from inside of something.
#[test]
fn hits_and_shadows_agree_with_the_plain_calculation() {
    compare_with_plain(0.0);
}

/// The same 200 m away from the zero of the world, where floats are coarser.
#[test]
fn hits_and_shadows_agree_far_from_zero() {
    compare_with_plain(200.0);
}

fn compare_with_plain(shift: f32) {
    {
        let mut dice = Dice(0);
        let (low, high) = ([-6.0 + shift, -1.0, 0.0], [6.0 + shift, 9.0, 6.0]);
        let first = boxes(&mut dice, 100, low, high, 11);
        let second = boxes(&mut dice, 100, low, high, 12);
        let floor = Plane::new(
            ObjectId(5),
            [0.0, 0.0, -0.1],
            [0.0, 0.0, 0.0, 1.0],
            [500.0, 500.0, 0.2],
        );
        let mut card = card(&World {
            pieces: vec![
                Pieces {
                    copies: None,
                    rest: &first,
                    stone: None,
                    seen: Seen::Both,
                    casts: true,
                    shapes: Shapes::default(),
                },
                Pieces {
                    copies: None,
                    rest: &second,
                    stone: None,
                    seen: Seen::Both,
                    casts: true,
                    shapes: Shapes::default(),
                },
            ],
            planes: vec![floor],
            field: field("balls"),
            ..World::default()
        });
        // the first of each object have landed, all others are somewhere else at this moment
        let landed = [30, 60];
        let mut now: Vec<PieceNow> = resting(&[first.clone(), second.clone()].concat());
        for (i, now) in now.iter_mut().enumerate() {
            if i % 100 >= landed[i / 100] {
                now.place = dice.place(low, high);
                now.turn = dice.turn();
                now.at_rest = 0;
            }
        }
        let tick = 24_000;
        let world = Plain {
            pieces: (0..200)
                .map(|i| {
                    let list = [&first, &second][i / 100];
                    plain::Solid::new(list[i % 100], now[i])
                })
                .collect(),
            balls: vec![
                (101, [-4.0, 3.0, 2.0], 1.5),
                (
                    102,
                    [f64::from(-2.6f32), 3.0, f64::from(2.8f32)],
                    f64::from(0.7f32),
                ),
                (103, [0.5, 5.0, 1.5], f64::from(0.9f32)),
            ],
            plane: Some((5, 0.0, 250.0)),
        };
        // landed rows must not be looked up in the buffer of the moment
        let mut sent = now.clone();
        for (i, now) in sent.iter_mut().enumerate() {
            if i % 100 < landed[i / 100] {
                *now = PieceNow {
                    place: [f32::NAN; 3],
                    ..*now
                };
            }
        }
        let rays: Vec<Ray> = (0..20_000)
            .map(|_| {
                let from = dice.place(low, high);
                let to = dice.place(low, high);
                let farthest = [1000.0, dice.between(0.5, 6.0)][usize::from(dice.roll() < 0.3)];
                Ray {
                    farthest,
                    ..toward(from, to)
                }
            })
            .collect();
        let (hits, free, counts) = card.ask(&landed, &sent, moment(tick), &rays);
        drop(card);
        assert_eq!((counts.rays, counts.refused), (40_000, 0));

        let (mut worst, mut worst_field, mut touching, mut kinds) = (0.0f64, 0.0f64, 0, [0; 4]);
        for (i, (ray, hit)) in rays.iter().zip(&hits).enumerate() {
            let met = world.meet(ray);
            let answer = |m: Option<plain::Met>| m.map(|m| (m.object, m.piece));
            let ours = (hit.distance >= 0.0).then_some((hit.object, hit.piece));
            // A ray along an edge may go either way, if a ray 0.25 mm beside it does.
            let edge = || {
                let way = wide(ray.way);
                let aside = cross(way, [0.3, 0.5, 0.8]);
                let aside = scale(aside, 1.0 / length(aside));
                let up = cross(way, aside);
                let by = |a: f64, b: f64| {
                    let from = add(wide(ray.from), add(scale(aside, a), scale(up, b)));
                    [-2.5e-4, 0.0, 2.5e-4].map(|c| {
                        let far = f64::from(ray.farthest) + c;
                        world.meet_from(add(from, scale(way, c)), way, far)
                    })
                };
                let e = 2.5e-4;
                [by(e, 0.0), by(-e, 0.0), by(0.0, e), by(0.0, -e)]
                    .into_iter()
                    .flatten()
                    .collect::<Vec<_>>()
            };
            let near = |m: &plain::Met| (m.t - f64::from(hit.distance)).abs();
            match met {
                Some(m) if answer(met) == ours && near(&m) < 0.01 => {
                    // measured across the surface, as the tolerance is meant
                    let across = near(&m) * dot(m.normal, wide(ray.way)).abs();
                    let normal = length(sub(m.normal, wide(hit.normal)));
                    if m.piece == u32::MAX && m.object != 5 {
                        worst_field = worst_field.max(near(&m));
                        assert!(normal < 0.01, "ray {i}: {m:?} {hit:?}");
                    } else {
                        worst = worst.max(across);
                        if normal > 0.01 {
                            touching += 1;
                            assert!(
                                edge()
                                    .iter()
                                    .flatten()
                                    .any(|o| length(sub(o.normal, wide(hit.normal))) < 0.01),
                                "ray {i}: {m:?} {hit:?}"
                            );
                        }
                    }
                    kinds[usize::from(m.piece == u32::MAX) + usize::from(m.object > 100)] += 1;
                }
                _ if answer(met) == ours && met.is_none() => kinds[3] += 1,
                _ => {
                    touching += 1;
                    let others = edge();
                    let same = others
                        .iter()
                        .any(|o| answer(*o) == ours && o.is_none_or(|o| near(&o) < 0.05));
                    assert!(same, "ray {i} {ray:?}: plain {met:?}, card {hit:?}");
                }
            }
            assert!(
                free[i] == u32::from(met.is_none())
                    || edge().iter().any(|o| free[i] == u32::from(o.is_none())),
                "shadow of ray {i} {ray:?}: plain {met:?}, card {}",
                free[i]
            );
        }
        println!(
            "shift {shift}: worst piece {:.4} mm, worst field {:.4} mm, {touching} rays along edges, pieces/floor/field/nothing {kinds:?}",
            worst * 1e3,
            worst_field * 1e3
        );
        assert!(
            worst < 2.5e-4 && worst_field < 1e-3,
            "{worst} {worst_field}"
        );
        assert!(touching < 60, "{touching} of 20000");
        assert!(shift > 0.0 || kinds.iter().all(|n| *n > 500), "{kinds:?}");
    }
}

fn arrival(flight: f64) -> rendom_motion::Graph {
    let name = |text: &str| Name::new(text).unwrap();
    rendom_motion::Graph {
        nodes: vec![Node {
            name: name("fly"),
            operator: name("arrival"),
            inputs: vec![],
            set: [
                (name("land"), Value::Time(When::parse("hit").unwrap())),
                (name("flight"), Value::Number(flight)),
                (name("power"), Value::Number(2.2)),
            ]
            .into(),
        }],
    }
}

fn strikes() -> Strikes {
    Strikes([(Name::new("hit").unwrap(), Tick(48_000))].into())
}

/// The rows that rest from one tick to another.
fn rests(table: &Table, graph: &rendom_motion::Graph, open: i64, close: i64) -> usize {
    let motion = Motion::new(table, graph, &strikes()).unwrap();
    motion.landed(Tick(open), Tick(close))
}

/// Stones side by side that fly in from above, one after the other, `apart` ticks.
fn flock(dice: &mut Dice, count: usize, apart: i32) -> Table {
    let side = (count as f32).sqrt().ceil() as usize;
    let at = |i: usize| [(i % side) as f32 * 0.9 - 3.0, (i / side) as f32 * 0.7, 0.3];
    Table::default()
        .with("id", Column::U32((1..=count as u32).collect()))
        .with("rest_place", Column::Vec3((0..count).map(at).collect()))
        .with(
            "full_size",
            Column::Vec3(
                (0..count)
                    .map(|_| dice.place([0.5, 0.4, 0.3], [0.8, 0.6, 0.6]))
                    .collect(),
            ),
        )
        .with(
            "start_place",
            Column::Vec3(
                (0..count)
                    .map(|_| dice.place([-6.0, -4.0, 2.0], [6.0, 8.0, 7.0]))
                    .collect(),
            ),
        )
        .with(
            "spin",
            Column::Vec3(
                (0..count)
                    .map(|_| dice.place([-3.0; 3], [3.0; 3]))
                    .collect(),
            ),
        )
        .with(
            "lift",
            Column::F32((0..count).map(|_| dice.between(0.0, 1.0)).collect()),
        )
        .with(
            "arrive",
            Column::I32(
                (0..count as i32)
                    .map(|i| (i - count as i32 + 1) * apart)
                    .collect(),
            ),
        )
}

/// For each time sample a piece stands exactly where the motion says; from its strike on it
/// stands still, bit for bit, also when it changes over to the landed ones.
#[test]
fn a_piece_is_where_the_motion_says_and_stops_dead() {
    let mut dice = Dice(1000);
    let table = flock(&mut dice, 9, 700);
    let object = ObjectId(9);
    let rest = table.pieces(object).unwrap();
    let graph = arrival(0.5);
    let mut card = card(&World {
        pieces: vec![Pieces {
            copies: None,
            rest: &rest,
            stone: None,
            seen: Seen::Both,
            casts: true,
            shapes: Shapes::default(),
        }],
        ..World::default()
    });
    // the middle of each side of each piece, looked at straight from outside
    let looks = |now: &[PieceNow]| -> Vec<Ray> {
        let sides = (0..6).map(|i| {
            std::array::from_fn(|a| {
                if a == i / 2 {
                    [-1.0, 1.0][i % 2]
                } else {
                    0.0f32
                }
            })
        });
        let sides: Vec<Vec3> = sides.collect();
        now.iter()
            .zip(&rest)
            .flat_map(|(n, r)| {
                sides
                    .iter()
                    .map(|s| {
                        let out = rotate(n.turn, *s);
                        Ray {
                            farthest: 0.1,
                            ..ray(
                                rendom_core::math::add(
                                    r.spot(n, *s),
                                    rendom_core::math::scale(out, 0.05),
                                ),
                                out.map(|x| -x),
                            )
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    };
    let mut last: Option<Vec<Hit>> = None;
    for tick in [
        30_000, 41_000, 44_123, 46_600, 47_999, 48_000, 48_001, 49_000, 60_000,
    ] {
        let now = pieces_at(&table, object, &graph, &strikes(), Tick(tick)).unwrap();
        let landed = rests(&table, &graph, tick, tick);
        let rays = looks(&now);
        let (hits, ..) = card.ask(&[landed], &now, moment(tick), &rays);
        for (i, hit) in hits.iter().enumerate() {
            let piece = rest[i / 6].id;
            // neighbours may stand in the way; the piece itself must be exactly here
            if hit.piece == piece {
                assert!(
                    (hit.distance - 0.05).abs() < 1e-4,
                    "tick {tick}, piece {piece}: {hit:?}"
                );
            }
        }
        let own = hits
            .iter()
            .enumerate()
            .filter(|(i, h)| h.piece == rest[i / 6].id)
            .count();
        assert!(own >= 40, "tick {tick}: {own}");
        if tick >= 48_000 {
            assert_eq!(landed, 9);
            // the same answers as the frame before: nothing has moved at all
            assert!(last.is_none_or(|l| l == hits), "tick {tick}");
            last = Some(hits);
        } else if tick == 47_999 {
            assert_eq!(landed, 8);
            // the same rays one tick later: the eight that stand do not change
            let still = pieces_at(&table, object, &graph, &strikes(), Tick(48_000)).unwrap();
            let (after, ..) = card.ask(&[9], &still, moment(48_000), &rays);
            assert_eq!(hits[..48], after[..48]);
        }
    }

    // A piece that lands inside the shutter smears before its strike and stands from then on.
    let piece = &rest[8];
    let look = toward(
        [piece.rest_place[0], piece.rest_place[1], 5.0],
        piece.rest_place,
    );
    let place = |card: &mut Card, tick: i64| {
        let now = pieces_at(&table, object, &graph, &strikes(), Tick(tick)).unwrap();
        card.ask(&[8], &now, moment(tick), &[look]).0[0]
    };
    let samples: Vec<(i64, Hit)> = (0..16)
        .map(|i| sample_tick(Tick(47_500), Tick(1000), i).0)
        .map(|tick| (tick, place(&mut card, tick)))
        .collect();
    let still = place(&mut card, 48_000);
    assert!(
        samples
            .iter()
            .filter(|(t, _)| *t >= 48_000)
            .all(|(_, h)| *h == still)
    );
    assert!(
        samples
            .iter()
            .filter(|(t, _)| *t < 48_000)
            .all(|(_, h)| *h != still)
    );
}

/// The same spot of a block gives the same pattern point at rest, in flight and turned. While
/// a block grows, its standing sides keep their values and the moving face shows where it is.
#[test]
fn the_pattern_stays_with_the_block() {
    let mut dice = Dice(5000);
    let count = 60;
    let sizes: Vec<Vec3> = (0..count)
        .map(|_| dice.place([0.1; 3], [2.5, 1.0, 0.8]))
        .collect();
    // some anchors in the middle of the foot, some elsewhere and turned
    let anchors: Vec<Vec3> = sizes
        .iter()
        .enumerate()
        .map(|(i, s)| {
            if i % 2 == 0 {
                [0.0, 0.0, -0.5 * s[2]]
            } else {
                std::array::from_fn(|a| s[a] * dice.between(-0.5, 0.5))
            }
        })
        .collect();
    let table = Table::default()
        .with("id", Column::U32((1..=count as u32).collect()))
        .with(
            "rest_place",
            Column::Vec3(
                (0..count)
                    .map(|i| [4.0 * i as f32 - 120.0, 100.0, 1.0])
                    .collect(),
            ),
        )
        .with("full_size", Column::Vec3(sizes.clone()))
        .with("anchor_place", Column::Vec3(anchors.clone()))
        .with(
            "anchor_turn",
            Column::Turn(
                (0..count)
                    .map(|i| {
                        if i % 2 == 0 {
                            [0.0, 0.0, 0.0, 1.0]
                        } else {
                            dice.turn()
                        }
                    })
                    .collect(),
            ),
        );
    let rest = table.pieces(ObjectId(3)).unwrap();
    let mut card = card(&World {
        pieces: vec![Pieces {
            copies: None,
            rest: &rest,
            stone: None,
            seen: Seen::Both,
            casts: true,
            shapes: Shapes::default(),
        }],
        ..World::default()
    });
    // spots inside the sides, away from the bevels
    let spots: Vec<(usize, usize, Vec3)> = (0..count)
        .flat_map(|i| (0..24).map(move |k| (i, k)))
        .map(|(i, k)| {
            let axis = k % 3;
            let mut spot = dice.place([-0.45; 3], [0.45; 3]);
            spot[axis] = if k % 2 == 0 { 1.0 } else { -1.0 };
            (i, axis, spot)
        })
        .collect();
    let aim = |now: &[PieceNow]| -> Vec<Ray> {
        spots
            .iter()
            .map(|(i, axis, spot)| {
                let mut out = [0.0; 3];
                out[*axis] = spot[*axis];
                let out = rotate(now[*i].turn, out);
                let at = rest[*i].spot(&now[*i], *spot);
                ray(
                    rendom_core::math::add(at, rendom_core::math::scale(out, 0.3)),
                    out.map(|x| -x),
                )
            })
            .collect()
    };
    let still = resting(&rest);
    let mut flying = still.clone();
    let mut turned = still.clone();
    for i in 0..count {
        flying[i].place = [3.0 * i as f32 - 90.0, -40.0, 30.0 + (i % 7) as f32 * 3.0];
        flying[i].turn = dice.turn();
        turned[i].turn = dice.turn();
        flying[i].at_rest = 0;
        turned[i].at_rest = 0;
    }
    let (base, ..) = card.ask(&[count], &[], moment(0), &aim(&still));
    let mut worst = 0.0f64;
    for now in [&still, &flying, &turned] {
        let (hits, ..) = card.ask(&[0], now, moment(0), &aim(now));
        for ((i, _, spot), (a, b)) in spots.iter().zip(base.iter().zip(&hits)) {
            assert_eq!((a.piece, b.piece), (rest[*i].id, rest[*i].id));
            // the turn of the hit leads from the pattern's axes to the world
            let from_anchor = plain::rotate(b.turn, wide(b.pattern_point));
            let own = plain::rotate_back(now[*i].turn, sub(wide(b.place), wide(now[*i].place)));
            let there = plain::rotate(now[*i].turn, sub(own, wide(anchors[*i])));
            assert!(length(sub(from_anchor, there)) < 1e-4, "{b:?}");
            // by hand: metres from the anchor, along its axes
            let own: plain::V = std::array::from_fn(|k| {
                f64::from(spot[k]) * 0.5 * f64::from(sizes[*i][k]) - f64::from(anchors[*i][k])
            });
            let true_point = plain::rotate_back(rest[*i].anchor_turn, own);
            worst = worst.max(length(sub(wide(b.pattern_point), true_point)));
            worst = worst.max(length(sub(wide(b.pattern_point), wide(a.pattern_point))));
        }
    }
    println!("{} spots, worst {:.4} mm", spots.len() * 3, worst * 1e3);
    assert!(worst < 2.5e-4, "{worst}");

    // growing upward from the foot: only blocks whose anchor stands in the foot
    for share in [0.3f32, 0.7, 0.999] {
        let mut now = flying.clone();
        for (now, rest) in now.iter_mut().zip(&rest) {
            now.size[2] = rest.full_size[2] * share;
        }
        let (hits, ..) = card.ask(&[0], &now, moment(0), &aim(&now));
        for ((i, axis, spot), hit) in spots.iter().zip(&hits).filter(|(s, _)| s.0 % 2 == 0) {
            let size = sizes[*i].map(f64::from);
            let true_point = [
                f64::from(spot[0]) * 0.5 * size[0],
                f64::from(spot[1]) * 0.5 * size[1],
                (f64::from(spot[2]) * 0.5 + 0.5) * size[2] * f64::from(share),
            ];
            let miss = length(sub(wide(hit.pattern_point), true_point));
            assert!(
                hit.piece == rest[*i].id && miss < 2.5e-4,
                "{share} {i} {axis}: {hit:?} {true_point:?}"
            );
        }
        // the same place in the world on a standing side: the value of the finished block
        let mut full = now.clone();
        full.iter_mut()
            .zip(&rest)
            .for_each(|(n, r)| n.size = r.full_size);
        let sides: Vec<Ray> = aim(&now)
            .into_iter()
            .zip(&spots)
            .filter(|(_, s)| s.0 % 2 == 0 && s.1 < 2)
            .map(|(r, _)| r)
            .collect();
        let (small, ..) = card.ask(&[0], &now, moment(0), &sides);
        let (large, ..) = card.ask(&[0], &full, moment(0), &sides);
        for (a, b) in small.iter().zip(&large) {
            let moved = length(sub(wide(a.pattern_point), wide(b.pattern_point)));
            assert!(a.piece == b.piece && moved < 2.5e-4, "{a:?} {b:?}");
        }
    }
}

const SIZE: [u32; 2] = [180, 320];

fn camera_rays(camera: &Camera) -> Vec<Ray> {
    let [w, h] = SIZE;
    (0..w * h)
        .map(|i| {
            let at = [(i % w) as f32 + 0.5, (i / w) as f32 + 0.5];
            ray(
                camera.pos,
                camera.direction([at[0] / w as f32, at[1] / h as f32], w as f32 / h as f32),
            )
        })
        .collect()
}

fn camera(pos: Vec3, target: Vec3) -> Camera {
    Camera {
        pos,
        target,
        vfov: 34.0,
        focus: 9.0,
        aperture: 0.0,
        shift: [0.0; 2],
    }
}

/// A frame drawn alone and after its neighbours is the same, while a piece lands in every
/// frame and changes over to the other structure.
#[test]
fn a_frame_does_not_depend_on_its_neighbours() {
    let mut dice = Dice(9000);
    let table = flock(&mut dice, 5000, 100);
    let object = ObjectId(9);
    let rest = table.pieces(object).unwrap();
    let graph = arrival(1.0);
    let world = World {
        pieces: vec![Pieces {
            copies: None,
            rest: &rest,
            stone: Some(slate()),
            seen: Seen::Both,
            casts: true,
            shapes: Shapes::default(),
        }],
        planes: vec![],
        field: field("balls"),
        ..World::default()
    };
    let rays = camera_rays(&camera([0.0, -20.0, 9.0], [0.0, 6.0, 1.0]));
    // the pixels of a frame of 4 samples, and the landed rows
    let draw = |card: &mut Card, frame: i64| {
        let open = -400_000 + frame * 2000;
        let landed = rests(&table, &graph, open, open + 1000);
        let mut g = Graph::new(format!("frame {frame}"));
        let mut now = card.geometry.frame(&mut g, &[landed]).unwrap();
        let list = g.temp_buffer("rays", RAY_BYTES * rays.len() as u64);
        g.upload(list, &rays);
        let mut read = vec![];
        for sample in 0..4 {
            let tick = sample_tick(Tick(open), Tick(1000), sample);
            let places = g.temp_buffer("places", PIECE_BYTES * rest.len() as u64);
            g.upload(
                places,
                &pieces_at(&table, object, &graph, &strikes(), tick).unwrap(),
            );
            now.sample(&mut g, Some(places), moment(tick.0)).unwrap();
            let hits = g.temp_buffer("hits", HIT_BYTES * rays.len() as u64);
            now.trace(&mut g, list, hits, SIZE, false);
            read.push(g.read_back(hits));
        }
        now.end(&mut g);
        let done = card.runner.run(g).unwrap();
        card.geometry.finish(&done, now).unwrap();
        let builds = done
            .report
            .passes
            .iter()
            .filter(|p| p.name == "build landed")
            .count();
        let pixels: Vec<u8> = read
            .iter()
            .flat_map(|r| done.bytes(*r).unwrap().to_vec())
            .collect();
        (landed, builds, pixels)
    };
    let mut together = Vec::new();
    {
        let mut card = card(&world);
        for frame in [0, 1, 2, 3, 4, 60, 4, 4, 100] {
            together.push((frame, draw(&mut card, frame)));
        }
    }
    let landed: Vec<usize> = together.iter().map(|t| t.1.0).collect();
    assert!(landed[..5].is_sorted_by(|a, b| a < b), "{landed:?}");
    let builds: Vec<usize> = together.iter().map(|t| t.1.1).collect();
    // each frame lands something and builds; the second 4 has nothing to do
    assert_eq!(builds, [1, 1, 1, 1, 1, 1, 1, 0, 1]);
    for (frame, (_, _, pixels)) in &together {
        let mut card = card(&world);
        let (_, _, alone) = draw(&mut card, *frame);
        assert!(
            alone == *pixels,
            "frame {frame} depends on what was drawn before"
        );
    }
}

/// Depth, normal, motion and ids against the known places and speeds.
#[test]
fn the_layers_tell_the_truth() {
    let make = |id: u32, places: Vec<Vec3>, group: u32| {
        let n = places.len();
        Table::default()
            .with("id", Column::U32((0..n as u32).map(|i| id + i).collect()))
            .with("rest_place", Column::Vec3(places))
            .with("full_size", Column::Vec3(vec![[0.8; 3]; n]))
            .with("group", Column::U32(vec![group; n]))
            .pieces(ObjectId(id))
            .unwrap()
    };
    let a = make(40, vec![[-1.2, 0.0, 1.0]], 0);
    let b = make(50, vec![[0.2, 0.0, 1.0], [0.2, 0.0, 3.0]], 2);
    let mut card = card(&World {
        pieces: vec![
            Pieces {
                copies: None,
                rest: &a,
                stone: None,
                seen: Seen::Both,
                casts: true,
                shapes: Shapes::default(),
            },
            Pieces {
                copies: None,
                rest: &b,
                stone: None,
                seen: Seen::Both,
                casts: true,
                shapes: Shapes::default(),
            },
        ],
        planes: vec![],
        field: field("balls"),
        ..World::default()
    });
    // the second of b flies: 3 cm to the right, 6 cm down and a turn until the next frame
    let mut now = resting(&[a.clone(), b.clone()].concat());
    now[2].at_rest = 0;
    let mut next = now.clone();
    next[2].place = [0.23, 0.0, 2.94];
    next[2].turn = turn_around([0.0, 1.0, 0.0], 0.05);
    let still = camera([0.0, -9.0, 2.0], [0.0, 0.0, 2.0]);
    let pan = camera([0.1, -9.0, 2.0], [0.4, 0.0, 2.1]);
    let (tick, later) = (0, 2000);
    for (camera, next_camera, falls) in [
        (still, still, false),
        (still, pan, false),
        (still, still, true),
    ] {
        // the first of b rests while the shutter is open, and may have fallen a little after it
        next[1].at_rest = u32::from(!falls);
        next[1].place = if falls {
            [0.2, 0.0, 0.95]
        } else {
            [f32::NAN; 3]
        };
        let rays = camera_rays(&camera);
        let mut g = Graph::new("layers");
        let mut frame = card.geometry.frame(&mut g, &[1, 1]).unwrap();
        let upload = |g: &mut Graph, v: &[PieceNow]| {
            let id = g.temp_buffer("places", 48 * v.len() as u64);
            g.upload(id, v);
            id
        };
        let (places, places_next) = (upload(&mut g, &now), upload(&mut g, &next));
        frame.sample(&mut g, Some(places), moment(tick)).unwrap();
        let list = g.temp_buffer("rays", RAY_BYTES * rays.len() as u64);
        g.upload(list, &rays);
        let hits = g.temp_buffer("hits", HIT_BYTES * rays.len() as u64);
        frame.trace(&mut g, list, hits, SIZE, false);
        let view = View {
            camera,
            next_camera,
            next_tick: Tick(later),
            size: SIZE,
        };
        let layers = frame
            .layers(
                &mut g,
                list,
                hits,
                Some(Next {
                    places: places_next,
                    standing: &[1, usize::from(!falls)],
                }),
                &view,
            )
            .unwrap();
        let share = g.temp_buffer("share", 4 * rays.len() as u64);
        let other = g.temp_buffer("other share", 4 * rays.len() as u64);
        for sample in 0..3 {
            let group = Wanted {
                groups: 2,
                objects: vec![],
            };
            frame.mask(&mut g, &group, hits, share, SIZE, sample, 3);
            let objects = Wanted {
                groups: 0,
                objects: vec![103, 40],
            };
            frame.mask(&mut g, &objects, hits, other, SIZE, sample, 3);
        }
        let read = [
            hits,
            layers.depth,
            layers.normals,
            layers.motion,
            layers.ids,
            share,
            other,
        ]
        .map(|b| g.read_back(b));
        frame.end(&mut g);
        let done = card.runner.run(g).unwrap();
        card.geometry.finish(&done, frame).unwrap();
        let hits = done.values::<Hit>(read[0]).unwrap();
        let depth = done.values::<f32>(read[1]).unwrap();
        let normals = done.values::<Vec3>(read[2]).unwrap();
        let motion = done.values::<[f32; 2]>(read[3]).unwrap();
        let ids = done.values::<[u32; 2]>(read[4]).unwrap();
        let shares = [5, 6].map(|i| done.values::<f32>(read[i]).unwrap());

        let aspect = SIZE[0] as f32 / SIZE[1] as f32;
        let pixel = |camera: &Camera, place: Vec3| {
            let (at, depth) = camera.screen(place, aspect).unwrap();
            ([at[0] * SIZE[0] as f32, at[1] * SIZE[1] as f32], depth)
        };
        let mut seen = std::collections::BTreeMap::new();
        for (i, hit) in hits.iter().enumerate().take(rays.len()) {
            if hit.distance < 0.0 {
                assert_eq!((depth[i], ids[i], normals[i]), (0.0, [0, 0], [0.0; 3]));
                let far = |c: &Camera| pixel(c, rendom_core::math::add(c.pos, rays[i].way)).0;
                let (a, b) = (far(&camera), far(&next_camera));
                assert!(
                    (0..2).all(|k| (motion[i][k] - (b[k] - a[k])).abs() < 0.01),
                    "{:?} {a:?} {b:?}",
                    motion[i]
                );
                continue;
            }
            *seen.entry(hit.object).or_insert(0) += 1;
            let piece = if hit.piece == Hit::NO_PIECE {
                0
            } else {
                hit.piece
            };
            assert_eq!((ids[i], normals[i]), ([hit.object, piece], hit.normal));
            let (here, far) = pixel(&camera, hit.place);
            assert!((depth[i] - far).abs() < 1e-3);
            // where this spot is 2,000 ticks later, by hand
            let place = wide(hit.place);
            let then = match (hit.object, hit.piece) {
                (50, 51) => {
                    let own = sub(place, wide(now[2].place));
                    add(wide(next[2].place), plain::rotate(next[2].turn, own))
                }
                (50, 50) if falls => add(place, [0.0, 0.0, f64::from(0.95f32) - 1.0]),
                // rolls: 1 m and 1 rad each second
                (103, _) => {
                    let part = 2000.0 / 48000.0;
                    let own = sub(place, [0.0, 5.0, 1.5]);
                    let turn = turn_around([0.0, 0.0, 1.0], part as f32);
                    add([part, 5.0, 1.5], plain::rotate(turn, own))
                }
                _ => place,
            };
            let there = pixel(&next_camera, then.map(|x| x as f32)).0;
            if next_camera == camera && then == place {
                assert_eq!(motion[i], [0.0, 0.0], "{hit:?}");
            }
            let far = (0..2)
                .map(|k| (motion[i][k] - (there[k] - here[k])).abs())
                .fold(0.0, f32::max);
            assert!(
                far < 0.01,
                "{hit:?}: {:?}, by hand {here:?} to {there:?}",
                motion[i]
            );
            assert_eq!(shares[0][i], f32::from(u8::from(hit.object == 50)));
            assert_eq!(
                shares[1][i],
                f32::from(u8::from(hit.object == 103 || hit.object == 40))
            );
        }
        println!("pixels of each object {seen:?}");
        assert!(
            [40, 50, 103]
                .iter()
                .all(|o| seen.get(o).is_some_and(|n| *n > 100)),
            "{seen:?}"
        );
    }
}

/// A thread answers many rays, and which ones depends on their neighbours. What a film's function keeps in a `static`
/// may not go from one to the next: every ray gets the same answer in a list that runs the other way.
#[test]
fn a_ray_knows_nothing_of_the_one_before() {
    let mut card = card(&World { field: field("memory"), ..World::default() });
    let mut at = moment(0);
    at.field = [[-1.1; 3], [1.1; 3]];
    let size = [256, 128];
    let mut dice = Dice(0);
    let rays: Vec<Ray> = (0..size[0] * size[1])
        .map(|_| toward([dice.between(-3.0, 3.0), -4.0, dice.between(-3.0, 3.0)], dice.place([-1.2; 3], [1.2; 3])))
        .collect();
    let (hits, free, counts) = card.ask_as(&[], &[], at, &rays, size, 1);
    let turned: Vec<Ray> = rays.iter().rev().copied().collect();
    let (mut again, mut free_again, counts_again) = card.ask_as(&[], &[], at, &turned, size, 1);
    again.reverse();
    free_again.reverse();
    let met: Vec<&Hit> = hits.iter().filter(|h| h.distance >= 0.0).collect();
    assert!(met.len() > 10_000, "{}", met.len());
    let other = hits.iter().zip(&again).filter(|(a, b)| bytemuck::bytes_of(*a) != bytemuck::bytes_of(*b)).count();
    assert_eq!(other, 0, "of {} hits", met.len());
    assert_eq!(free, free_again);
    assert_eq!(counts, counts_again);
    // the ball is asked at the start, after a step and at the hit; both statics count the same calls
    for hit in met {
        let calls = hit.object % 1000;
        assert!((3..300).contains(&calls) && hit.object / 1000 == calls + 7, "{}", hit.object);
    }
}

/// A box as a piece and the same box as a field: the same outline and the same shadow, to
/// within a pixel. Parallel rays show both without any difference of perspective.
#[test]
fn a_box_is_the_same_as_piece_and_as_field() {
    let turn = [0.18257418, 0.36514837, 0.5477226, 0.73029673];
    let middle = [0.0, 0.0, 1.2];
    let table = Table::default()
        .with("id", Column::U32(vec![1]))
        .with("rest_place", Column::Vec3(vec![middle]))
        .with("full_size", Column::Vec3(vec![[1.4, 0.9, 0.6]]))
        .with("rest_turn", Column::Turn(vec![turn]));
    let rest = table.pieces(ObjectId(1)).unwrap();
    let floor = Plane::new(
        ObjectId(5),
        [0.0; 3],
        [0.0, 0.0, 0.0, 1.0],
        [50.0, 50.0, 0.0],
    );
    let (size, wide_m) = (600u32, 4.0f32);
    let step = wide_m / size as f32;
    let way = normalize([0.3, 1.0, -0.8]);
    let right = normalize(rendom_core::math::cross(way, [0.0, 0.0, 1.0]));
    let up = rendom_core::math::cross(right, way);
    let sun = normalize([-0.6, -0.3, 0.7]);
    let rays: Vec<Ray> = (0..size * size)
        .map(|i| {
            let x = ((i % size) as f32 + 0.5 - size as f32 / 2.0) * step;
            let y = (size as f32 / 2.0 - (i / size) as f32 - 0.5) * step;
            let from: Vec3 =
                std::array::from_fn(|k| middle[k] - 6.0 * way[k] + x * right[k] + y * up[k]);
            ray(from, way)
        })
        .collect();
    // 0 nothing or floor in light, 1 floor in shadow, 2 the box
    let look = |as_piece: bool| -> Vec<u8> {
        let pieces = Pieces {
            copies: None,
            rest: &rest,
            stone: None,
            seen: Seen::Both,
            casts: true,
            shapes: Shapes::default(),
        };
        let mut card = card(&World {
            pieces: if as_piece { vec![pieces] } else { vec![] },
            planes: vec![floor],
            field: if as_piece { None } else { field("box") },
            ..World::default()
        });
        let landed: &[usize] = if as_piece { &[1] } else { &[] };
        let (hits, ..) = card.ask(landed, &[], moment(0), &rays);
        let lights: Vec<Ray> = hits
            .iter()
            .map(|h| {
                ray(
                    std::array::from_fn(|k| h.place[k] + 1e-3 * h.normal[k]),
                    sun,
                )
            })
            .collect();
        let (_, free, _) = card.ask(landed, &[], moment(0), &lights);
        hits.iter()
            .zip(free)
            .map(|(h, free)| {
                if h.object == 1 {
                    2
                } else {
                    u8::from(free == 0)
                }
            })
            .collect()
    };
    let (piece, field) = (look(true), look(false));
    let n = size as usize;
    let mut differ = 0;
    for i in (0..n * n).filter(|i| piece[*i] != field[*i]) {
        differ += 1;
        let (x, y) = (i % n, i / n);
        let near = |of: &[u8], what: u8| {
            (y.saturating_sub(1)..(y + 2).min(n))
                .any(|v| (x.saturating_sub(1)..(x + 2).min(n)).any(|u| of[v * n + u] == what))
        };
        assert!(
            near(&field, piece[i]) && near(&piece, field[i]),
            "more than a pixel at {x} {y}"
        );
    }
    let count = |what: u8| piece.iter().filter(|p| **p == what).count();
    println!(
        "box {} pixels, shadow {}, different {differ}",
        count(2),
        count(1)
    );
    assert!(count(2) > 20_000 && count(1) > 5_000 && differ < 100);
}

/// The relief of near stones against a walk in tiny even steps through every box, without any
/// ray structure: the same stone, the same place to a part of a pixel, never outside of its box.
#[test]
fn near_stones_carry_their_relief() {
    let mut dice = Dice(20_000);
    let pixel = 3e-4;
    let mut rest = boxes(&mut dice, 40, [-1.6; 3], [1.6; 3], 1);
    for (i, rest) in rest.iter_mut().enumerate() {
        if i % 2 == 0 {
            rest.anchor_turn = dice.turn();
        }
    }
    let mut now = resting(&rest);
    for now in now.iter_mut().skip(20) {
        now.turn = dice.turn();
        now.size[2] *= 0.8;
        now.at_rest = 0;
    }
    let rays: Vec<Ray> = (0..4096)
        .map(|_| {
            let from = rendom_core::math::scale(dice.way(), 4.0);
            Ray {
                travelled: 3.0,
                ..toward(from, dice.place([-1.2; 3], [1.2; 3]))
            }
        })
        .collect();
    let at = Moment { pixel, ..moment(0) };
    let world = |stone| World {
        pieces: vec![Pieces {
            copies: None,
            rest: &rest,
            stone,
            seen: Seen::Both,
            casts: true,
            shapes: Shapes::default(),
        }],
        ..World::default()
    };
    let (plain, ..) = card(&world(None)).ask(&[20], &now, at, &rays);
    let mut card = card(&world(Some(slate())));
    let (hits, free, counts) = card.ask(&[20], &now, at, &rays);
    assert!(counts.carved_ran_out < 5, "{counts:?}");

    let mut kernels = Kernels::new(&GPU, Compiler::new());
    let mut source = ShaderSource::file(format!("{}/tests/walk.slang", env!("CARGO_MANIFEST_DIR")))
        .include_dir(SLANG_FOLDER)
        .include_dir(rendom_core::SLANG_FOLDER);
    for (name, text) in rendom_shading::slang_files() {
        source = source.with_file(name, text);
    }
    let walk = kernels.add(source).unwrap();
    let mut g = Graph::new("walk");
    let rest_there = g.buffer(card.geometry.rest());
    let places = g.temp_buffer("places", PIECE_BYTES * now.len() as u64);
    g.upload(places, &now);
    let list = g.temp_buffer("rays", RAY_BYTES * rays.len() as u64);
    g.upload(list, &rays);
    let stones = g.temp_buffer("stones", size_of::<rendom_shading::Stone>() as u64);
    g.upload(stones, &[slate()]);
    let found = g.temp_buffer("found", 8 * rays.len() as u64);
    g.pass("walk", kernels.get(walk))
        .constants(
            "params",
            &[rays.len() as f32, now.len() as f32, pixel, 0.03],
        )
        .read("rest", rest_there)
        .read("now", places)
        .read("rays", list)
        .read("stones", stones)
        .write("found", found)
        .threads([rays.len() as u32, 1, 1]);
    let found = g.read_back(found);
    let walked = card
        .runner
        .run(g)
        .unwrap()
        .values::<[f32; 2]>(found)
        .unwrap();

    let (mut worst, mut other, mut deep, mut shown) = (0.0f32, 0, 0.0f32, 0);
    for (i, hit) in hits.iter().enumerate() {
        let [t, row] = walked[i];
        assert_eq!(
            free[i],
            u32::from(hit.distance < 0.0),
            "ray {i}: shadow and hit differ"
        );
        let same = if t < 0.0 {
            hit.distance < 0.0
        } else {
            hit.row == row as u32 && (hit.distance - t).abs() < 0.004
        };
        if !same {
            other += 1; // past a ledge or a thin corner
            continue;
        }
        if t < 0.0 {
            continue;
        }
        worst = worst.max((hit.distance - t).abs());
        assert!(
            hit.distance >= plain[i].distance - 1e-4,
            "ray {i} met stone outside of the box"
        );
        if hit.row == plain[i].row {
            deep = deep.max(hit.distance - plain[i].distance);
            shown += usize::from(hit.distance - plain[i].distance > 0.001);
        }
        let own = rest[hit.row as usize].pattern_point(&now[hit.row as usize], hit.place);
        assert!(length(sub(wide(own), wide(hit.pattern_point))) < 2.5e-4);
        assert!(
            (length(wide(hit.normal)) - 1.0).abs() < 1e-3
                && dot(wide(hit.normal), wide(rays[i].way)) < 0.3,
            "{hit:?}"
        );
    }
    println!(
        "worst {:.2} mm, {other} of {} rays end elsewhere, deepest {:.1} mm, {shown} more than 1 mm deep",
        worst * 1e3,
        hits.len(),
        deep * 1e3
    );
    assert!(other < 15, "{other}");
    assert!(shown > 1000 && deep > 0.01);

    // far away the box is all, and in between the relief comes in without a jump
    let mut last = plain.clone();
    let mut steps = Vec::new();
    let mut changed = false;
    // the rays have gone 4 to 10 m, so the first stones reach a pixel of 3 cm / 4 m
    for pixel in (0..24).map(|i| 0.0079 * 0.95f32.powi(i)) {
        let (hits, ..) = card.ask(&[20], &now, Moment { pixel, ..at }, &rays);
        let far = hits
            .iter()
            .zip(&last)
            .filter(|(a, b)| a.row == b.row && a.distance >= 0.0);
        let mut moved: Vec<f32> = far
            .map(|(a, b)| (a.distance - b.distance).abs() / (pixel * (3.0 + a.distance)))
            .collect();
        moved.sort_by(f32::total_cmp);
        steps.push(moved[moved.len() * 99 / 100]);
        if pixel > 0.03 / 4.0 {
            assert!(hits == plain, "a pixel of {pixel}");
        } else {
            changed |= hits != plain;
        }
        last = hits;
    }
    assert!(changed);
    println!("99 of 100 rays move less than {steps:.2?} pixels from step to step");
    assert!(steps.iter().all(|s| *s < 0.6), "{steps:?}");
}

/// Marches that ran out of steps are counted, and near the surface they do not leave a hole.
#[test]
fn marches_that_run_out_are_counted() {
    let mut card = card(&World {
        field: field("shy"),
        ..World::default()
    });
    let down = ray([0.0, 0.0, 3.0], [0.0, 0.0, -1.0]);
    let (hits, _, counts) = card.ask(&[], &[], moment(0), &[down]);
    assert_eq!((counts.rays, counts.marched, counts.ran_out), (2, 2, 2));
    println!("stopped at {:?}", hits[0]);
    card.geometry.set_steps(5000);
    let (hits, free, counts) = card.ask(&[], &[], moment(0), &[down]);
    assert_eq!((counts.marched, counts.ran_out, free[0]), (2, 0, 0));
    assert!((hits[0].distance - 3.0).abs() < 1e-3, "{:?}", hits[0]);
    // beside the box of the field nothing is marched
    let beside = Moment {
        field: [[-1.0; 3], [1.0; 3]],
        ..moment(0)
    };
    let (_, _, counts) = card.ask(&[], &[], beside, &[ray([5.0, 0.0, 3.0], [0.0, 0.0, -1.0])]);
    assert_eq!(counts.marched, 0);
}

/// The order in which the card works through a list of shadow rays gives no other answers, and
/// every ray gets its own: 13 x 29 pixels with 5 rays each fit into no square of 8 x 8.
#[test]
fn every_shadow_ray_gets_its_own_answer() {
    let mut dice = Dice(77);
    let rest = boxes(&mut dice, 60, [-3.0; 3], [3.0; 3], 1);
    let now = resting(&rest);
    let mut rays: Vec<Ray> = (0..13 * 29 * 5)
        .map(|_| {
            toward(
                dice.place([-5.0; 3], [5.0; 3]),
                dice.place([-3.0; 3], [3.0; 3]),
            )
        })
        .collect();
    rays[7].farthest = 0.0;
    let mut card = card(&World {
        pieces: vec![Pieces {
            copies: None,
            rest: &rest,
            stone: None,
            seen: Seen::Both,
            casts: true,
            shapes: Shapes::default(),
        }],
        ..World::default()
    });
    let (hits, row, _) = card.ask(&[30], &now, moment(0), &rays);
    let (_, picture, counts) = card.ask_as(&[30], &now, moment(0), &rays, [13, 29], 5);
    let blocked = row.iter().filter(|free| **free == 0).count();
    assert!(blocked > 300 && blocked < rays.len() - 300, "{blocked}");
    assert_eq!(row, picture);
    assert_eq!(counts.rays, 2 * (rays.len() as u64 - 1));
    for (hit, free) in hits.iter().zip(&picture) {
        assert_eq!(*free, u32::from(hit.distance < 0.0));
    }
}

/// Two boxes over water, one for the camera and one for the mirror, and a third for both. Each
/// kind of ray meets its own, among landed pieces and among flying ones; so do planes.
#[test]
fn a_mirror_may_show_another_thing_than_the_camera_sees() {
    let make = |id: u32, x: f32| {
        Table::default()
            .with("id", Column::U32(vec![1, 2]))
            .with(
                "rest_place",
                Column::Vec3(vec![[x, 0.0, 2.0], [x, 3.0, 2.0]]),
            )
            .with("full_size", Column::Vec3(vec![[1.0; 3]; 2]))
            .pieces(ObjectId(id))
            .unwrap()
    };
    let (direct, mirror, both) = (make(1, -2.0), make(2, 0.0), make(3, 2.0));
    let flat = |id: u32, x: f32| {
        Plane::new(
            ObjectId(id),
            [x, 10.0, 2.0],
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
        )
    };
    let pieces = |rest, seen| Pieces {
        copies: None,
        rest,
        stone: None,
        seen,
        casts: true,
        shapes: Shapes::default(),
    };
    let mut card = card(&World {
        pieces: vec![
            pieces(&direct[..], Seen::Direct),
            pieces(&mirror[..], Seen::Mirror),
            pieces(&both[..], Seen::Both),
        ],
        planes: vec![
            Plane::new(
                ObjectId(5),
                [0.0; 3],
                [0.0, 0.0, 0.0, 1.0],
                [50.0, 50.0, 0.0],
            ),
            flat(11, -2.0).seen_by(Seen::Direct, true),
            flat(12, 0.0).seen_by(Seen::Mirror, true),
            flat(13, 2.0),
        ],
        ..World::default()
    });
    // the first piece of each object has landed, the second flies; the last three are planes
    let now = resting(&[direct.clone(), mirror.clone(), both.clone()].concat());
    let things: Vec<Vec3> = [0.0, 3.0, 10.0]
        .iter()
        .flat_map(|y| [-2.0, 0.0, 2.0].map(|x| [x, *y, 2.0]))
        .collect();
    let from_above: Vec<Ray> = things
        .iter()
        .map(|p| ray([p[0], p[1], 6.0], [0.0, 0.0, -1.0]))
        .collect();
    let from_water: Vec<Ray> = things
        .iter()
        .map(|p| ray([p[0], p[1], 0.01], [0.0, 0.0, 1.0]))
        .collect();
    let mut look = |rays: &[Ray], mirror: bool| -> (Vec<u32>, Vec<u32>) {
        let mut g = Graph::new("seen");
        let mut frame = card.geometry.frame(&mut g, &[1, 1, 1]).unwrap();
        let places = g.temp_buffer("places", PIECE_BYTES * now.len() as u64);
        g.upload(places, &now);
        frame.sample(&mut g, Some(places), moment(0)).unwrap();
        let list = g.temp_buffer("rays", RAY_BYTES * rays.len() as u64);
        g.upload(list, rays);
        let hits = g.temp_buffer("hits", HIT_BYTES * rays.len() as u64);
        frame.trace(&mut g, list, hits, [rays.len() as u32, 1], mirror);
        let free = g.temp_buffer("free", 4 * rays.len() as u64);
        frame.shadow(&mut g, list, free, [rays.len() as u32, 1], 1);
        let read = [g.read_back(hits), g.read_back(free)];
        frame.end(&mut g);
        let done = card.runner.run(g).unwrap();
        card.geometry.finish(&done, frame).unwrap();
        let hits = done.values::<Hit>(read[0]).unwrap();
        let object = |h: &Hit| if h.distance < 0.0 { 0 } else { h.object };
        let free = done.values::<u32>(read[1]).unwrap();
        (
            hits[..rays.len()].iter().map(object).collect(),
            free[..rays.len()].to_vec(),
        )
    };
    // straight down: what is not seen lets the water through
    assert_eq!(look(&from_above, false).0, [1, 5, 3, 1, 5, 3, 11, 5, 13]);
    assert_eq!(look(&from_above, true).0, [5, 2, 3, 5, 2, 3, 5, 12, 13]);
    // up from the water: the mirror shows its own, and behind the others lies the sky
    assert_eq!(look(&from_water, false).0, [1, 0, 3, 1, 0, 3, 11, 0, 13]);
    assert_eq!(look(&from_water, true).0, [0, 2, 3, 0, 2, 3, 0, 12, 13]);
    // shadows fall from what the camera sees, whoever asks
    for mirror in [false, true] {
        assert_eq!(look(&from_water, mirror).1, [0, 1, 0, 0, 1, 0, 0, 1, 0]);
    }
}

/// `casts` false: camera and mirror see it as before; shadow rays and those of dull surfaces pass, and only the question
/// for such things meets it. Beside it stands the same thing with `casts` true, once at rest and once flying.
#[test]
fn light_passes_by_what_casts_nothing() {
    let make = |id: u32, x: f32| {
        let places = vec![[x, 0.0, 2.0], [x, 3.0, 2.0]];
        let sizes = vec![[1.0; 3]; 2];
        Table::default()
            .with("id", Column::U32(vec![1, 2]))
            .with("rest_place", Column::Vec3(places))
            .with("full_size", Column::Vec3(sizes))
            .pieces(ObjectId(id))
            .unwrap()
    };
    let (plain, unlit) = (make(1, -2.0), make(2, 0.0));
    let piece = |rest, casts| Pieces {
        copies: None,
        rest,
        stone: None,
        seen: Seen::Both,
        casts,
        shapes: Shapes::default(),
    };
    let flat = |id: u32, x: f32, casts| {
        let turn = [0.0, 0.0, 0.0, 1.0];
        Plane::new(ObjectId(id), [x, 10.0, 2.0], turn, [1.0, 1.0, 0.0]).seen_by(Seen::Both, casts)
    };
    let mut card = card(&World {
        pieces: vec![piece(&plain[..], true), piece(&unlit[..], false)],
        planes: vec![flat(11, -2.0, true), flat(12, 0.0, false)],
        ..World::default()
    });
    let now = resting(&[plain.clone(), unlit.clone()].concat());
    let ways = |travelled: f32| -> Vec<Ray> {
        let places = [0.0, 3.0, 10.0].iter();
        let places = places.flat_map(|y| [[-2.0, *y, 6.0], [0.0, *y, 6.0]]);
        let ray = |p: Vec3| Ray {
            travelled,
            ..ray(p, [0.0, 0.0, -1.0])
        };
        places.map(ray).collect()
    };
    let mut g = Graph::new("casts");
    let mut frame = card.geometry.frame(&mut g, &[1, 1]).unwrap();
    let places = g.temp_buffer("places", PIECE_BYTES * now.len() as u64);
    g.upload(places, &now);
    frame.sample(&mut g, Some(places), moment(0)).unwrap();
    let mut read = Vec::new();
    for (mirror, travelled) in [(false, 0.0), (true, 1.0), (true, -1.0)] {
        let list = g.temp_buffer("rays", RAY_BYTES * 6);
        g.upload(list, &ways(travelled));
        let hits = g.temp_buffer("hits", HIT_BYTES * 6);
        frame.trace(&mut g, list, hits, [6, 1], mirror);
        read.push(g.read_back(hits));
    }
    let list = g.temp_buffer("rays", RAY_BYTES * 6);
    g.upload(list, &ways(0.0));
    let [free, bare] = ["free", "bare"].map(|name| g.temp_buffer(name, 4 * 6));
    frame.shadow(&mut g, list, free, [6, 1], 1);
    frame.unlit(&mut g, list, bare, [6, 1], 1);
    let answers = [g.read_back(free), g.read_back(bare)];
    frame.end(&mut g);
    let done = card.runner.run(g).unwrap();
    card.geometry.finish(&done, frame).unwrap();
    let met = read.iter().map(|read| {
        let hits = done.values::<Hit>(*read).unwrap();
        let object = |h: &Hit| if h.distance < 0.0 { 0 } else { h.object };
        hits[..6].iter().map(object).collect::<Vec<u32>>()
    });
    let met: Vec<_> = met.collect();
    assert_eq!(met[0], [1, 2, 1, 2, 11, 12]);
    assert_eq!(met[1], met[0]);
    assert_eq!(met[2], [1, 0, 1, 0, 11, 0]);
    let answers = answers.map(|read| done.values::<u32>(read).unwrap()[..6].to_vec());
    assert_eq!(answers[0], [0, 1, 0, 1, 0, 1]);
    // planes rest, so whoever keeps light knows them
    assert_eq!(answers[1], [1, 0, 1, 0, 1, 1]);
}

/// Flakes in the boxes of stones, before, in and behind their relief: a ray that meets the stone meets it to the last bit
/// as if there were no flakes. Whoever has kept the stone need not know of them.
#[test]
fn a_flake_changes_no_bit_of_the_stone_behind_it() {
    // plates of many heights that overlap and end in one plane at the top, as in a meadow: the ray structure decides
    // which of them is met
    let plate = |i: usize| {
        let (high, wide) = (0.2 + 0.1 * (i % 7) as f32, 0.3 + 0.05 * (i % 5) as f32);
        let at = |by: usize| ((i * by) % 499) as f32 / 499.0 * 2.0 - 1.0;
        ([at(83), at(191), 1.0 - 0.5 * high], [wide, wide, high])
    };
    let (places, sizes) = (0..400).map(plate).unzip();
    let wall = Table::default()
        .with("id", Column::U32((1..=400).collect()))
        .with("seed", Column::U32((1..=400).collect()))
        .with("rest_place", Column::Vec3(places))
        .with("full_size", Column::Vec3(sizes))
        .pieces(ObjectId(1))
        .unwrap();
    let table = |places: Vec<Vec3>, size: f32| {
        let count = places.len();
        Table::default()
            .with("id", Column::U32((1..=count as u32).collect()))
            .with("rest_place", Column::Vec3(places))
            .with("full_size", Column::Vec3(vec![[size; 3]; count]))
            .pieces(ObjectId(2))
            .unwrap()
    };
    let near = |i: usize, by: usize| ((i * by) % 997) as f32 / 997.0 * 2.4 - 1.2;
    let places = (0..900).map(|i| [near(i, 101), near(i, 211), near(i, 331)]);
    let flakes = table(places.collect(), 0.03);
    // so that both worlds have the same rows
    let nowhere = table(vec![[0.0, 0.0, -90.0]; 900], 0.03);
    let rays: Vec<Ray> = (0..6000)
        .map(|i| ray([near(i, 13), near(i, 59), 4.0], [0.0, 0.0, -1.0]))
        .collect();
    let draw = |snow: &[PieceRest], landed: usize| {
        let piece = |rest, stone, casts| Pieces {
            copies: None,
            rest,
            stone,
            seen: Seen::Both,
            casts,
            shapes: Shapes::default(),
        };
        let mut card = card(&World {
            pieces: vec![
                piece(&wall[..], Some(slate()), true),
                piece(snow, None, false),
            ],
            ..World::default()
        });
        let now = resting(&[wall.clone(), snow.to_vec()].concat());
        let mut g = Graph::new("flakes");
        let mut frame = card.geometry.frame(&mut g, &[wall.len(), landed]).unwrap();
        let places = g.temp_buffer("places", PIECE_BYTES * now.len() as u64);
        g.upload(places, &now);
        frame.sample(&mut g, Some(places), moment(0)).unwrap();
        let list = g.temp_buffer("rays", RAY_BYTES * rays.len() as u64);
        g.upload(list, &rays);
        let hits = g.temp_buffer("hits", HIT_BYTES * rays.len() as u64);
        frame.trace(&mut g, list, hits, [rays.len() as u32, 1], false);
        let read = g.read_back(hits);
        frame.end(&mut g);
        let done = card.runner.run(g).unwrap();
        card.geometry.finish(&done, frame).unwrap();
        done.values::<Hit>(read).unwrap()[..rays.len()].to_vec()
    };
    let without = draw(&nowhere, 0);
    for landed in [0, 300, 900] {
        let (mut same, mut covered, mut other) = (0, 0, 0);
        for (with, without) in draw(&flakes, landed).iter().zip(&without) {
            if with.object == 2 && with.distance >= 0.0 {
                covered += 1;
            } else if bytemuck::bytes_of(with) == bytemuck::bytes_of(without) {
                same += u32::from(with.distance >= 0.0);
            } else {
                other += 1;
            }
        }
        assert_eq!(other, 0, "{landed} landed; {same} same, {covered} covered");
        assert!(same > 1000 && covered > 100, "{same} and {covered}");
    }
}

/// What a careless caller may do.
#[test]
fn careless_calls_are_named() {
    let mut dice = Dice(1);
    let rest = boxes(&mut dice, 10, [-3.0; 3], [3.0; 3], 1);
    let pieces = vec![Pieces {
        copies: None,
        rest: &rest,
        stone: Some(slate()),
        seen: Seen::Both,
        casts: true,
        shapes: Shapes::default(),
    }];
    let mut card = card(&World {
        pieces: pieces.clone(),
        ..World::default()
    });
    let code = |r: rendom_gpu::Result<Now>| r.err().unwrap().code;

    let mut g = Graph::new("wrong");
    assert_eq!(code(card.geometry.frame(&mut g, &[])), "geometry.landed");
    assert_eq!(code(card.geometry.frame(&mut g, &[11])), "geometry.landed");
    let mut now = card.geometry.frame(&mut g, &[5]).unwrap();
    assert_eq!(
        now.sample(&mut g, None, moment(0)).unwrap_err().code,
        "geometry.no_places"
    );
    drop((g, now)); // this frame was never drawn, so nothing it planned may be believed

    // rays that are none, and rays that would harm the hardware
    let bad = |from: f32, way: Vec3, farthest: f32| Ray {
        from: [from, 0.0, 0.0],
        way,
        farthest,
        travelled: 0.0,
    };
    let up = [0.0, 0.0, 1.0];
    let rays = [
        bad(0.0, up, 0.0),
        bad(f32::NAN, up, 0.0),
        bad(f32::NAN, up, 5.0),
        bad(0.0, [0.0; 3], 5.0),
        bad(0.0, [f32::INFINITY, 0.0, 0.0], 5.0),
        bad(0.0, up, f32::NAN),
        bad(0.0, up, -1.0),
        bad(0.0, up, f32::INFINITY),
    ];
    let (hits, free, counts) = card.ask(&[10], &[], moment(0), &rays);
    assert_eq!((counts.rays, counts.refused), (2, 10));
    assert!(hits[..7].iter().all(|h| h.distance == -1.0) && free[..7].iter().all(|f| *f == 1));

    // pieces that are not there: not yet born, or grown to nothing
    let mut now = resting(&rest);
    now[0].size = [0.0; 3];
    now[1].size[2] = 0.0;
    let at: Vec<Ray> = rest
        .iter()
        .map(|r| Ray {
            farthest: 0.01,
            ..ray(r.rest_place, up)
        })
        .collect();
    let long: Vec<Ray> = at
        .iter()
        .map(|r| Ray {
            farthest: 50.0,
            ..*r
        })
        .collect();
    let (hits, ..) = card.ask(&[0], &now, moment(0), &long);
    assert!(hits.iter().all(|h| h.piece != 1 && h.piece != 2));

    // two graphs started the other way round: the second one finds the pieces of the first
    let mut graphs = Vec::new();
    for landed in [4, 7] {
        let mut g = Graph::new(format!("{landed} landed"));
        let mut now = card.geometry.frame(&mut g, &[landed]).unwrap();
        now.end(&mut g);
        graphs.push((g, now));
    }
    let (late, late_now) = graphs.pop().unwrap();
    let (early, early_now) = graphs.pop().unwrap();
    let done = card.runner.run(late).unwrap();
    card.geometry.finish(&done, late_now).unwrap();
    let mut g = Graph::new("7 landed again");
    let mut again = card.geometry.frame(&mut g, &[7]).unwrap();
    again.end(&mut g);
    let done = card.runner.run(early).unwrap();
    card.geometry.finish(&done, early_now).unwrap();
    let done = card.runner.run(g).unwrap();
    assert_eq!(
        card.geometry.finish(&done, again).unwrap_err().code,
        "geometry.wrong_order"
    );
    // and the next frame is right again
    let (hits, ..) = card.ask(&[7], &resting(&rest), moment(0), &long);
    drop(card);
    let mut fresh = self::card(&World {
        pieces,
        ..World::default()
    });
    assert_eq!(hits, fresh.ask(&[7], &resting(&rest), moment(0), &long).0);

    let nowhere = World {
        field: Some(Field::new("no/such.slang")),
        ..World::default()
    };
    let mut kernels = Kernels::new(&GPU, Compiler::new());
    assert_eq!(
        Geometry::new(&GPU, &mut kernels, &nowhere)
            .err()
            .unwrap()
            .code,
        "geometry.no_field"
    );
}
