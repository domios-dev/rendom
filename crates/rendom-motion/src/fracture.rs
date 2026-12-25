//! Fracture: cuts pieces into parts that fit together exactly.
//!
//! It creates elements, so it runs once before the film and writes a new table and a list of shapes. Two ways to cut:
//!
//! - [`Way::Blocks`]: flat cuts along the own axes of the piece, each part cut again until it is small enough.
//! - [`Way::Bodies`]: places are strewn in the piece, and each part is all that lies nearer to its place than to any other.
//!   Such parts are convex, with flat faces that lean every way (a Voronoi diagram).
//!
//! **Parts fit because two neighbours are cut by one and the same plane.** Every part is a [`Shape`] with sharp edges, or
//! the seams would show before anything breaks. **The pattern runs on through the cut:** a part keeps seed, colour,
//! pattern offset and anchor of its block, the anchor expressed in its own space.
//!
//! The same values give the same table on any number of threads.

use crate::copy::picked;
use rendom_core::attribute::{Column, Table};
use rendom_core::math::{Vec3, add, rotate, rotate_back, sub};
use rendom_core::shape::{Body, MOST_FACES, Shape};
use rendom_core::{Error, Failure, Knob, Name, ObjectId, PieceRest, random};
use std::borrow::Cow;
use std::collections::BTreeMap;

/// How a piece is cut.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Way {
    /// Into smaller blocks.
    Blocks,
    /// Into convex bodies.
    Bodies,
}

/// What the parts are to be like.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fracture {
    /// How it is cut.
    pub way: Way,
    /// About how large a part is, in metres; with a [`Blow`] so large where it strikes.
    pub grain: f32,
    /// Where it is struck: parts grow outwards from there, and what is out of reach stays whole.
    pub blow: Option<Blow>,
    /// The whole pieces stay in the table, as part 0, for the operator [`crate::shatter`].
    pub keeps_whole: bool,
    /// How much the parts differ in size: 0 little, 1 much.
    pub uneven: f32,
    /// Another number is another chance.
    pub seed: u32,
}

impl Default for Fracture {
    fn default() -> Self {
        Self {
            way: Way::Bodies,
            grain: 0.3,
            blow: None,
            keeps_whole: false,
            uneven: 0.5,
            seed: 1,
        }
    }
}

const WAYS: &[Cow<str>] = &[Cow::Borrowed("bodies"), Cow::Borrowed("blocks")];

/// The knobs of a break and of the blow that throws the parts, for a command. [`Fracture`] and [`Burst`] hold the values.
pub fn knobs() -> Vec<Knob> {
    let far = [-100_000.0, 100_000.0];
    vec![
        Knob::number(
            "grain",
            "m",
            [0.005, 100.0],
            0.15,
            "about how large the parts are where the blow strikes",
        ),
        Knob::number(
            "grows",
            "",
            [1.0, 20.0],
            3.0,
            "1: parts of one size; 3: at the reach of the blow they are three times as large",
        ),
        Knob::word(
            "into",
            WAYS,
            "bodies",
            "bodies: sharp stones that lean every way; blocks: smaller blocks with flat cuts",
        ),
        Knob::three(
            "from",
            "m",
            far,
            [0.0, -1.0, 0.0],
            "where the blow strikes, from the middle of the thing",
        ),
        Knob::number(
            "speed",
            "m/s",
            [0.0, 300.0],
            6.0,
            "how fast the nearest parts fly away from there",
        ),
        Knob::three(
            "along",
            "m/s",
            [-300.0, 300.0],
            [0.0; 3],
            "a second speed that carries them all one way, such as that of a ball",
        ),
        Knob::number(
            "reach",
            "m",
            [0.05, 10_000.0],
            1.5,
            "how far it is felt; stones more than twice as far away stay whole and where they are",
        ),
        Knob::number(
            "tumble",
            "rad/s",
            [0.0, 100.0],
            5.0,
            "how fast the parts turn",
        )
        .fine(),
        Knob::number(
            "uneven",
            "share",
            [0.0, 1.0],
            0.5,
            "0 parts of one size, 1 crumbs beside large ones",
        )
        .fine(),
        Knob::number(
            "runs",
            "m/s",
            [0.1, 10_000.0],
            40.0,
            "how fast the break runs from the blow to the edge",
        )
        .fine(),
        Knob::number(
            "seed",
            "",
            [0.0, 16_777_216.0],
            1.0,
            "another number is another chance",
        )
        .fine(),
    ]
}

/// Where a blow strikes, in the space of the table.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Blow {
    /// The place; it may lie in front of the thing, and what follows is measured from where it meets it.
    pub from: Vec3,
    /// How far it is felt, in metres: twice as far away nothing breaks.
    pub reach: f32,
    /// So many times larger than at the blow the parts are at its reach; 1 is all alike.
    pub grows: f32,
}

impl Blow {
    /// How large parts are at a distance, against those at the blow.
    fn growth(&self, far: f64) -> f64 {
        1.0 + (f64::from(self.grows) - 1.0).max(0.0) * far / f64::from(self.reach)
    }

    /// The nearest place on the box of a piece, and how far it is.
    fn nearest(&self, piece: &PieceRest) -> (Vec3, f32) {
        let own = rotate_back(piece.rest_turn, sub(self.from, piece.rest_place));
        let on: Vec3 = std::array::from_fn(|i| {
            let half = 0.5 * piece.full_size[i];
            own[i].clamp(-half, half)
        });
        let place = add(piece.rest_place, rotate(piece.rest_turn, on));
        (place, crate::field::length(sub(own, on)))
    }

    /// The same blow where it meets the first of these pieces: from there on all is measured.
    pub fn meets(self, pieces: &[PieceRest]) -> Self {
        let all = pieces.iter().map(|piece| self.nearest(piece));
        let first = all.min_by(|a, b| a.1.total_cmp(&b.1));
        Self {
            from: first.map_or(self.from, |(place, _)| place),
            ..self
        }
    }

    /// Does the blow break this piece?
    pub fn strikes(&self, piece: &PieceRest) -> bool {
        self.nearest(piece).1 <= 2.0 * self.reach
    }
}

/// Pieces after the cut.
#[derive(Debug, Clone, PartialEq)]
pub struct Broken {
    /// The new table. Its columns `block`, the id of the piece a part comes from, and `part`, its number in it from 1 on,
    /// are new. A whole piece is part 0.
    pub table: Table,
    /// What its column `shape` counts, from 1 on.
    pub shapes: Vec<Shape>,
}

/// More parts of one piece than this are a mistake.
pub const MOST_PARTS: usize = 4096;
/// More parts than this no film can draw.
const MOST: usize = 1 << 24;

type V = [f64; 3];

fn wide(a: Vec3) -> V {
    a.map(f64::from)
}
fn narrow(a: V) -> Vec3 {
    a.map(|x| x as f32)
}
fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn minus(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn length(a: V) -> f64 {
    dot(a, a).sqrt()
}

/// A plane: a direction out, of length 1, and its distance from the zero.
type Plane = (V, f64);

/// A convex solid: each face with its corners in order.
#[derive(Debug, Clone)]
struct Solid(Vec<(Plane, Vec<V>)>);

impl Solid {
    /// How much room a part of a grain takes: in a plate it is no thicker than the plate.
    fn room(&self) -> impl Fn(f64) -> f64 + use<> {
        let [low, high] = self.bounds();
        let size = minus(high, low);
        move |grain| size.iter().map(|side| side.min(grain)).product()
    }

    fn block(half: V) -> Self {
        let mut faces = Vec::with_capacity(6);
        for axis in 0..3 {
            for side in [-1.0, 1.0] {
                let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                let mut out = [0.0; 3];
                out[axis] = side;
                let ring = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
                let mut corners: Vec<V> = ring
                    .iter()
                    .map(|(a, b)| {
                        let mut p = [0.0; 3];
                        (p[axis], p[u], p[v]) = (side * half[axis], a * half[u], b * half[v]);
                        p
                    })
                    .collect();
                if side < 0.0 {
                    corners.reverse();
                }
                faces.push(((out, half[axis]), corners));
            }
        }
        Self(faces)
    }

    /// The part inside a plane. `None`: nothing worth the name is left.
    fn cut(&self, plane: Plane, tiny: f64) -> Option<Self> {
        let (out, far) = plane;
        let over = |p: &V| dot(out, *p) - far;
        if !self.corners().any(|p| over(p) > tiny) {
            return Some(self.clone());
        }
        let mut faces = Vec::with_capacity(self.0.len() + 1);
        let mut rim: Vec<V> = Vec::new();
        for (own, corners) in &self.0 {
            let mut kept: Vec<V> = Vec::with_capacity(corners.len() + 1);
            for (i, p) in corners.iter().enumerate() {
                let q = &corners[(i + 1) % corners.len()];
                let (a, b) = (over(p), over(q));
                if a <= 0.0 {
                    kept.push(*p);
                }
                if (a <= 0.0) != (b <= 0.0) {
                    // both faces of an edge must find the same place, so go from the same end
                    let (from, to, a, b) = if a <= 0.0 { (p, q, a, b) } else { (q, p, b, a) };
                    let share = a / (a - b);
                    let x = std::array::from_fn(|i| from[i] + (to[i] - from[i]) * share);
                    kept.push(x);
                    rim.push(x);
                }
            }
            kept.dedup_by(|a, b| length(minus(*a, *b)) <= tiny);
            while kept.len() > 1 && length(minus(kept[0], kept[kept.len() - 1])) <= tiny {
                kept.pop();
            }
            if kept.len() >= 3 {
                faces.push((*own, kept));
            }
        }
        // the new face, its corners in order round its middle
        let mut ring: Vec<V> = Vec::with_capacity(rim.len());
        for p in rim {
            if ring.iter().all(|q| length(minus(p, *q)) > tiny) {
                ring.push(p);
            }
        }
        if ring.len() >= 3 {
            let middle: V = std::array::from_fn(|i| {
                ring.iter().map(|p| p[i]).sum::<f64>() / ring.len() as f64
            });
            let first = minus(ring[0], middle);
            let second = cross(out, first);
            let turn = |p: &V| dot(minus(*p, middle), second).atan2(dot(minus(*p, middle), first));
            ring.sort_by(|p, q| turn(p).total_cmp(&turn(q)));
            faces.push((plane, ring));
        }
        (faces.len() >= 4).then_some(Self(faces))
    }

    fn corners(&self) -> impl Iterator<Item = &V> {
        self.0.iter().flat_map(|(_, corners)| corners)
    }

    fn bounds(&self) -> [V; 2] {
        self.corners().fold(
            [[f64::INFINITY; 3], [f64::NEG_INFINITY; 3]],
            |[low, high], p| {
                [
                    std::array::from_fn(|i| low[i].min(p[i])),
                    std::array::from_fn(|i| high[i].max(p[i])),
                ]
            },
        )
    }

    fn volume(&self) -> f64 {
        let to = self.0[0].1[0];
        let faces = self.0.iter();
        let one = |(_, corners): &(Plane, Vec<V>)| {
            let [a, rest @ ..] = &corners[..] else {
                return 0.0;
            };
            let a = minus(*a, to);
            let pairs = rest.windows(2);
            pairs
                .map(|two| dot(a, cross(minus(two[0], to), minus(two[1], to))) / 6.0)
                .sum::<f64>()
        };
        faces.map(one).sum()
    }
}

/// One part in the space of its block: its middle, its full size, and its faces around that middle.
struct Part {
    middle: Vec3,
    size: Vec3,
    form: Form,
}

/// What a part looks like. Each knows which of its faces the break has made: those stay flat, without relief, so that no
/// seam is seen before the parts move.
#[derive(Debug)]
enum Form {
    Body(Shape),
    /// A block of the size of the part; one bit for each fresh face, in the order of [`Solid::block`].
    Block(u32),
}

impl Part {
    /// `skin` holds the planes that are not fresh: the outside of the whole stone.
    fn of(solid: &Solid, skin: &[Plane], tiny: f64) -> Self {
        let [low, high] = solid.bounds();
        // the middle as the card will have it, and the faces around exactly this place
        let middle = narrow(std::array::from_fn(|i| 0.5 * (low[i] + high[i])));
        let faces = solid.0.iter().map(|((out, far), _)| {
            let far = far - dot(*out, wide(middle));
            [out[0] as f32, out[1] as f32, out[2] as f32, far as f32]
        });
        let fresh = |plane: &Plane| !skin.iter().any(|own| same(plane, own, tiny));
        Self {
            middle,
            size: narrow(minus(high, low)),
            form: Form::Body(Shape {
                cut: (0..solid.0.len() as u32).filter(|i| fresh(&solid.0[*i as usize].0)).collect(),
                ..sharp(faces.collect())
            }),
        }
    }
}

/// The same plane, but for rounding.
fn same(a: &Plane, b: &Plane, tiny: f64) -> bool {
    length(minus(a.0, b.0)) < 1e-9 && (a.1 - b.1).abs() <= 2.0 * tiny
}

/// Edges and corners as the cut has made them, whatever stone the look has.
fn sharp(faces: Vec<[f32; 4]>) -> Shape {
    Shape::from_faces(faces).with_edges(0.0, 0.0, 0.0)
}

fn refused(code: &str, message: String, next: &str) -> Error {
    Error::new(Failure::Refused, code, message, next)
}

/// Cuts the pieces of a table for which `which` says so; it gets the id. The others stay as they are.
///
/// `shapes` is the list of the object that the column `shape` counts, `object` the object, from which pieces without a
/// seed have theirs. New ids are the old ones times the largest number of parts, plus the number of the part, so they do
/// not change when another piece is cut otherwise into fewer parts.
///
/// Columns of the block go on in its parts. A place (`start_place`, `swap_place`) is moved by as much as the part lies
/// beside the middle of its block. Cut what stands: under a `spin` each part turns around its own middle, not around
/// that of the block.
pub fn fracture(
    table: &Table,
    shapes: &[Shape],
    object: ObjectId,
    how: &Fracture,
    which: &(dyn Fn(u32) -> bool + Sync),
) -> Result<Broken, Error> {
    let good = how.grain > 0.0 && how.grain.is_finite() && (0.0..=1.0).contains(&how.uneven);
    if !good {
        return Err(refused(
            "fracture.value",
            format!("grain {}, uneven {}", how.grain, how.uneven),
            "give a grain above 0 metres and uneven from 0 to 1",
        ));
    }
    let blocks = table.pieces(object)?;
    let how = &Fracture {
        blow: how.blow.map(|blow| blow.meets(&blocks)),
        ..*how
    };
    let bodies: Vec<Body> = shapes.iter().map(Shape::body).collect::<Result<_, _>>()?;
    let of = table.u32s("shape");
    let one = |row: usize| -> Result<Option<Vec<Part>>, Error> {
        let block = &blocks[row];
        if !which(block.id) || how.blow.is_some_and(|blow| !blow.strikes(block)) {
            return Ok(None);
        }
        let body = match of.map_or(0, |of| of[row]) {
            0 => None,
            n => Some(bodies.get(n as usize - 1).ok_or_else(|| {
                refused(
                    "shape.unknown",
                    format!("row {row} names shape {n}, there are {}", bodies.len()),
                    "give the shapes of the object",
                )
            })?),
        };
        parts(block, body, how).map(Some)
    };
    let cut = on_all_threads(blocks.len(), &one)?;

    let mut rows: Vec<(usize, Option<usize>)> = Vec::new();
    for (row, parts) in cut.iter().enumerate() {
        if parts.is_none() || how.keeps_whole {
            rows.push((row, None));
        }
        rows.extend((0..parts.as_ref().map_or(0, Vec::len)).map(|n| (row, Some(n))));
    }
    // whole pieces first, so that all that rest lie together; but nothing goes before the order of arrival
    let arrive = table.i32s("arrive");
    rows.sort_by_key(|(row, part)| (arrive.map_or(0, |arrive| arrive[*row]), part.is_some()));
    // the whole piece is number 0
    let count = cut.iter().flatten().map(Vec::len).max().unwrap_or(0) as u64 + 1;
    let highest = blocks.iter().map(|block| u64::from(block.id)).max();
    if highest.is_some_and(|id| (id + 1) * count > 1 << 32) {
        return Err(refused(
            "operator.too_many_ids",
            format!("ids up to {} times {count} parts", highest.unwrap_or(0)),
            "number the pieces from 0 without gaps, or cut into larger parts",
        ));
    }
    if rows.len() > MOST {
        return Err(refused(
            "fracture.too_many",
            format!("{} parts, at most {MOST}", rows.len()),
            "give a larger grain, or break fewer pieces",
        ));
    }

    let part = |(row, n): &(usize, Option<usize>)| -> Option<&Part> {
        n.map(|n| &cut[*row].as_ref().expect("it is cut")[n])
    };
    // where the part lies beside the middle of its block, along the block's own axes
    let aside = |at: &(usize, Option<usize>)| part(at).map_or([0.0; 3], |part| part.middle);
    let vec3 = |one: &dyn Fn(&(usize, Option<usize>)) -> Vec3| {
        Column::Vec3(rows.iter().map(one).collect())
    };
    let number =
        |one: &dyn Fn(&(usize, Option<usize>)) -> u32| Column::U32(rows.iter().map(one).collect());

    // the old shapes stay, each new one comes after them; parts that are blocks with the same fresh
    // faces share one
    let mut list = shapes.to_vec();
    let mut cubes: BTreeMap<u32, u32> = BTreeMap::new();
    let mut numbers = Vec::with_capacity(rows.len());
    for at in &rows {
        let n = match part(at) {
            None => of.map_or(0, |of| of[at.0]),
            Some(Part {
                form: Form::Body(shape), ..
            }) => {
                list.push(shape.clone());
                list.len() as u32
            }
            Some(Part {
                form: Form::Block(fresh), ..
            }) => *cubes.entry(*fresh).or_insert_with(|| {
                let faces = Solid::block([0.5; 3]).0.into_iter();
                let faces = faces.map(|((out, far), _)| [out[0] as f32, out[1] as f32, out[2] as f32, far as f32]);
                list.push(Shape {
                    cut: (0..6).filter(|face| fresh >> face & 1 == 1).collect(),
                    ..sharp(faces.collect())
                });
                list.len() as u32
            }),
        };
        numbers.push(n);
    }

    let mut made = Table::default();
    for (name, column) in &table.columns {
        let place = name.as_str().ends_with("_place") && name.as_str() != "anchor_place";
        let turns = match name.as_str() {
            "swap_place" => table.turns("swap_turn"),
            _ => table.turns("rest_turn"),
        };
        let column = match column {
            Column::Vec3(places) if place => vec3(&|at| {
                let turn = turns.map_or(rendom_core::math::UPRIGHT, |turns| turns[at.0]);
                match at.1 {
                    None => places[at.0],
                    Some(_) => add(places[at.0], rotate(turn, aside(at))),
                }
            }),
            column => picked(column, rows.iter().map(|(row, _)| *row)),
        };
        made.columns.insert(name.clone(), column);
    }
    let id = |at: &(usize, Option<usize>)| {
        (u64::from(blocks[at.0].id) * count + at.1.map_or(0, |n| n as u64 + 1)) as u32
    };
    let made = made
        .with("id", number(&id))
        .with("block", number(&|at| blocks[at.0].id))
        .with("part", number(&|at| at.1.map_or(0, |n| n as u32 + 1)))
        .with("full_size", vec3(&|at| part(at).map_or(blocks[at.0].full_size, |part| part.size)))
        // what the table left out hung on the block, so it is written down before it would hang on the part
        .with("seed", number(&|at| blocks[at.0].seed))
        .with("pattern_offset", vec3(&|at| blocks[at.0].pattern_offset))
        .with(
            "anchor_place",
            vec3(&|at| match at.1 {
                None => blocks[at.0].anchor_place,
                Some(_) => sub(blocks[at.0].anchor_place, aside(at)),
            }),
        );
    let made = match numbers.iter().any(|n| *n != 0) {
        true => made.with("shape", Column::U32(numbers)),
        false => made,
    };
    Error::all(made.check_pieces()).map_or(
        Ok(Broken {
            table: made,
            shapes: list,
        }),
        Err,
    )
}

/// One answer for each number, in order, or the first error.
fn on_all_threads<T: Send>(
    count: usize,
    one: &(dyn Fn(usize) -> Result<T, Error> + Sync),
) -> Result<Vec<T>, Error> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let share = count.div_ceil(threads * 4).max(16);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut done: Vec<(usize, Result<Vec<T>, Error>)> = std::thread::scope(|scope| {
        let work = || {
            let mut mine = Vec::new();
            loop {
                let first = next.fetch_add(share, std::sync::atomic::Ordering::Relaxed);
                if first >= count {
                    return mine;
                }
                let rows = first..(first + share).min(count);
                mine.push((first, rows.map(one).collect()));
            }
        };
        let all: Vec<_> = (0..threads).map(|_| scope.spawn(work)).collect();
        all.into_iter()
            .flat_map(|thread| thread.join().expect("a plain calculation"))
            .collect()
    });
    done.sort_by_key(|(first, _)| *first);
    let mut all = Vec::with_capacity(count);
    for (_, part) in done {
        all.extend(part?);
    }
    Ok(all)
}

/// The parts of one piece.
fn parts(block: &PieceRest, body: Option<&Body>, how: &Fracture) -> Result<Vec<Part>, Error> {
    let own = random::of_element(how.seed, block.seed ^ block.id.wrapping_mul(0x9e37_79b9));
    let mut dice = Dice { own, n: 0 };
    let half = wide(block.full_size).map(|x| 0.5 * x);
    let mut whole = Solid::block(half);
    let tiny = 1e-9 * length(half);
    // the outside of the stone; faces that an earlier break has made are none
    let mut skin: Vec<Plane> = match body {
        None => whole.0.iter().map(|(plane, _)| *plane).collect(),
        Some(_) => Vec::new(),
    };
    if let Some(body) = body {
        // as it stands in the box of the piece
        let [low, high] = body.bounds.map(wide);
        for (face, [x, y, z, d]) in body.faces.iter().enumerate() {
            let out = wide([*x, *y, *z]);
            let middle: V = std::array::from_fn(|i| 0.5 * (low[i] + high[i]));
            let stretched: V =
                std::array::from_fn(|i| out[i] * (high[i] - low[i]) / (2.0 * half[i]));
            let long = length(stretched);
            let plane = (
                stretched.map(|x| x / long),
                (f64::from(*d) - dot(out, middle)) / long,
            );
            if body.cut_faces >> face & 1 == 0 {
                skin.push(plane);
            }
            whole = whole.cut(plane, tiny).ok_or_else(|| {
                refused(
                    "shape.no_volume",
                    format!("the shape of piece {} leaves nothing to break", block.id),
                    "check its faces",
                )
            })?;
        }
    }
    // how large a part is at a place of the block, in its own space
    let struck = how.blow.map(|blow| {
        let from = rotate_back(block.rest_turn, sub(blow.from, block.rest_place));
        (blow, wide(from))
    });
    let grain_at = |place: V| {
        let growth = |(blow, from): (Blow, V)| blow.growth(length(minus(place, from)));
        f64::from(how.grain) * struck.map_or(1.0, growth)
    };
    let grain = f64::from(how.grain)
        * how
            .blow
            .map_or(1.0, |blow| blow.growth(blow.nearest(block).1.into()));
    let too_many = |count: f64| {
        Err(refused(
            "fracture.too_many",
            format!("piece {} would have {count:.0} parts or more, at most {MOST_PARTS}", block.id),
            "give a larger grain",
        ))
    };
    match how.way {
        Way::Blocks => {
            let mut boxes = Vec::new();
            // as large as the grain is where the box comes nearest to the blow
            let grain_of = |low: V, high: V| match struck {
                Some((_, from)) => grain_at(std::array::from_fn(|i| from[i].clamp(low[i], high[i]))),
                None => grain,
            };
            halve(half.map(|x| -x), half, &grain_of, f64::from(how.uneven), &mut dice, &mut boxes);
            if boxes.len() > MOST_PARTS {
                return too_many(boxes.len() as f64);
            }
            let one = |(low, high): (V, V)| {
                if body.is_none() {
                    return Some(Part {
                        middle: narrow(std::array::from_fn(|i| 0.5 * (low[i] + high[i]))),
                        size: narrow(minus(high, low)),
                        form: Form::Block((0..3).fold(0, |fresh, axis| {
                            let [below, above] = [low[axis] > -half[axis], high[axis] < half[axis]];
                            fresh | u32::from(below) << (2 * axis) | u32::from(above) << (2 * axis + 1)
                        })),
                    });
                }
                let mut part = whole.clone();
                for axis in 0..3 {
                    let mut out = [0.0; 3];
                    out[axis] = 1.0;
                    part = part.cut((out, high[axis]), tiny)?;
                    out[axis] = -1.0;
                    part = part.cut((out, -low[axis]), tiny)?;
                }
                worth(&part).then(|| Part::of(&part, &skin, tiny))
            };
            Ok(boxes.into_iter().filter_map(one).collect())
        }
        Way::Bodies => {
            // every place asks for its share of a part, smaller parts for more
            let tries = 512;
            let asked: Vec<V> = std::iter::from_fn(|| Some(inside(&whole, &mut dice)))
                .take(tries)
                .collect();
            let room = whole.room();
            let shares = asked.iter().map(|place| 1.0 / room(grain_at(*place)));
            let share = shares.sum::<f64>() / tries as f64;
            let count = (whole.volume() * share).round().max(1.0);
            if count > MOST_PARTS as f64 {
                return too_many(count);
            }
            // A part too thin for a shape would leave a hole, so then the stone is cut anew.
            for _ in 0..20 {
                let places = strewn(
                    &whole,
                    count as usize,
                    f64::from(how.uneven),
                    grain,
                    &grain_at,
                    &mut dice,
                );
                let mut order: Vec<(f64, usize)> = Vec::with_capacity(places.len());
                let mut all = Vec::with_capacity(places.len());
                let mut holes = false;
                for (i, place) in places.iter().enumerate() {
                    order.clear();
                    let others = places.iter().enumerate().filter(|(j, _)| *j != i);
                    order.extend(others.map(|(j, other)| (length(minus(*other, *place)), j)));
                    order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                    let mut part = Some(whole.clone());
                    for (away, j) in &order {
                        let Some(now) = part.as_ref() else { break };
                        let reach = now.corners().map(|p| length(minus(*p, *place)));
                        if *away > 2.0 * reach.fold(0.0, f64::max) {
                            break;
                        }
                        part = now.cut(between(places[i], places[*j], i < *j), tiny);
                    }
                    match part.filter(worth) {
                        Some(part) => few_faces(part, &skin, tiny, &mut all),
                        None => holes = true,
                    }
                }
                if !holes {
                    return Ok(all);
                }
            }
            Err(refused(
                "fracture.thin",
                format!("piece {} falls into parts too thin to draw", block.id),
                "give a larger grain, or another seed",
            ))
        }
    }
}

/// The plane half way between two places, out of the first. Both sides calculate it from the same numbers in the same
/// order, so the two parts end at one plane to the last bit.
fn between(a: V, b: V, first: bool) -> Plane {
    let (from, to) = if first { (a, b) } else { (b, a) };
    let way = minus(to, from);
    let long = length(way);
    let out = way.map(|x| x / long);
    let middle: V = std::array::from_fn(|i| 0.5 * (from[i] + to[i]));
    let far = dot(out, middle);
    match first {
        true => (out, far),
        false => (out.map(|x| -x), -far),
    }
}

/// Thick enough to be a shape. What is thinner is dust: less than a hundred-thousandth of its own cube.
fn worth(part: &Solid) -> bool {
    let [low, high] = part.bounds();
    let longest = minus(high, low).into_iter().fold(0.0, f64::max);
    part.volume() > 2e-5 * longest.powi(3)
}

/// A shape has at most 32 faces, so a part with more is cut once more through its middle.
fn few_faces(part: Solid, skin: &[Plane], tiny: f64, all: &mut Vec<Part>) {
    if part.0.len() <= MOST_FACES {
        all.push(Part::of(&part, skin, tiny));
        return;
    }
    let [low, high] = part.bounds();
    let size = minus(high, low);
    let axis = (0..3).fold(0, |a, b| if size[b] > size[a] { b } else { a });
    let mut out = [0.0; 3];
    out[axis] = 1.0;
    let far = 0.5 * (low[axis] + high[axis]);
    for plane in [(out, far), (out.map(|x| -x), -far)] {
        if let Some(half) = part.cut(plane, tiny) {
            few_faces(half, skin, tiny, all);
        }
    }
}

/// Cuts a block across its longest side until all are about as large as the grain.
fn halve(
    low: V,
    high: V,
    grain: &dyn Fn(V, V) -> f64,
    uneven: f64,
    dice: &mut Dice,
    all: &mut Vec<(V, V)>,
) {
    let size = minus(high, low);
    let axis = (0..3).fold(0, |a, b| if size[b] > size[a] { b } else { a });
    let count = (size[axis] / grain(low, high)).round();
    // one more than allowed is enough to refuse it
    if count < 2.0 || all.len() > MOST_PARTS {
        all.push((low, high));
        return;
    }
    // a whole number of grains on both sides, moved by chance
    let near = (count / 2.0).floor() / count;
    let moved = uneven * 0.6 / count * (2.0 * dice.unit() - 1.0);
    let at = low[axis] + size[axis] * (near + moved);
    let (mut middle_high, mut middle_low) = (high, low);
    middle_high[axis] = at;
    middle_low[axis] = at;
    halve(low, middle_high, grain, uneven, dice, all);
    halve(middle_low, high, grain, uneven, dice, all);
}

/// A place in a solid, every one alike.
fn inside(solid: &Solid, dice: &mut Dice) -> V {
    let [low, high] = solid.bounds();
    let mut place = [0.0; 3];
    for _ in 0..1000 {
        place = std::array::from_fn(|i| low[i] + (high[i] - low[i]) * dice.unit());
        if solid
            .0
            .iter()
            .all(|((out, far), _)| dot(*out, place) < *far)
        {
            return place;
        }
    }
    place
}

/// Places in a solid, more of them where the grain is small; `least` is the smallest there. The more even they are to be,
/// the more tries each one has to lie far from all others, measured in grains.
fn strewn(
    solid: &Solid,
    count: usize,
    uneven: f64,
    least: f64,
    grain_at: &dyn Fn(V) -> f64,
    dice: &mut Dice,
) -> Vec<V> {
    let tries = 1 + ((1.0 - uneven) * 11.0).round() as usize;
    let room = solid.room();
    let mut places: Vec<V> = Vec::with_capacity(count);
    while places.len() < count {
        let mut best: Option<(f64, V)> = None;
        for _ in 0..tries {
            // of large grains fewer are wanted: ask again, but not for ever
            let mut place = inside(solid, dice);
            for _ in 0..200 {
                if dice.unit() <= room(least) / room(grain_at(place)) {
                    break;
                }
                place = inside(solid, dice);
            }
            let away = places.iter().map(|other| {
                let to = minus(*other, place);
                dot(to, to)
            });
            let away = away.fold(f64::INFINITY, f64::min) / grain_at(place).powi(2);
            if best.is_none_or(|(before, _)| away > before) {
                best = Some((away, place));
            }
        }
        places.extend(best.map(|(_, place)| place));
    }
    places
}

/// The random numbers of one piece, one after the other.
struct Dice {
    own: u32,
    n: u32,
}

impl Dice {
    fn unit(&mut self) -> f64 {
        self.n += 1;
        f64::from(random::unit(random::of_element(self.own, self.n)))
    }
}

/// A blow that throws pieces away, as the columns `fall_speed`, `fall_after` and `tumble` for the operator `fall`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Burst {
    /// Where it strikes, in the space of the table.
    pub from: Vec3,
    /// How fast the nearest ones fly off, in metres each second.
    pub speed: f32,
    /// A second speed that all get, such as the way of the blow.
    pub along: Vec3,
    /// From this far on they fly at less than half that speed, in metres.
    pub reach: f32,
    /// How fast the break runs through the thing, in metres each second.
    pub runs: f32,
    /// How fast they turn, in radians each second.
    pub tumble: f32,
    /// Another number is another chance.
    pub seed: u32,
}

/// Fills the three columns from a blow. Every piece gets a speed of its own, up to a third more or less. Pieces more than
/// twice its reach away stay where they are.
///
/// Whole stones among the pieces (`part` 0, from [`Fracture::keeps_whole`]) do not fly. They get the column `break_after`,
/// the moment the break reaches them, and so do all their parts.
pub fn with_burst(table: Table, blow: &Burst) -> Result<Table, Error> {
    if let Some(error) = Error::all(table.check_pieces()) {
        return Err(error);
    }
    let numbers = [blow.speed, blow.reach, blow.runs, blow.tumble];
    if !(numbers.iter().all(|x| x.is_finite()) && blow.reach > 0.0 && blow.runs > 0.0) {
        return Err(refused(
            "fracture.value",
            format!("{blow:?}"),
            "give finite numbers, and reach and runs above 0",
        ));
    }
    let places = table.vec3s("rest_place").unwrap_or_default();
    let ids = table.u32s("id").unwrap_or_default();
    let still = table.pieces(ObjectId::NONE)?;
    let strike = Blow {
        from: blow.from,
        reach: blow.reach,
        grows: 1.0,
    };
    let strike = strike.meets(&still);
    let parts = table.u32s("part");
    let of = table.u32s("block").unwrap_or(ids);
    let whole = |row: usize| parts.is_some_and(|parts| parts[row] == 0);
    let (mut speeds, mut afters, mut tumbles) = (Vec::new(), Vec::new(), Vec::new());
    for (row, (place, id)) in places.iter().zip(ids).enumerate() {
        let own = random::of_element(blow.seed ^ 0xb10b_57a1, *id);
        let unit = |n| 2.0 * random::unit(random::of_element(own, n)) - 1.0;
        let from = sub(*place, blow.from);
        let long = crate::field::length(from);
        let far = crate::field::length(sub(*place, strike.from));
        let near = 1.0 / (1.0 + (far / blow.reach) * (far / blow.reach));
        let out = from.map(|x| x / long.max(1e-3));
        let speed = blow.speed * near * (1.0 + unit(0) / 3.0);
        speeds.push(std::array::from_fn(|i| {
            out[i] * speed + blow.along[i] * near * (1.0 + unit(1) / 3.0) + unit(2 + i as u32) * 0.1 * speed
        }));
        let ticks = f64::from(far / blow.runs) * rendom_core::TICKS_PER_SECOND as f64;
        let stays = whole(row) || parts.is_none() && !strike.strikes(&still[row]);
        afters.push(match stays {
            true => i32::MAX,
            false => ticks.min(f64::from(i32::MAX)) as i32,
        });
        tumbles.push([unit(5), unit(6), unit(7)].map(|x| x * blow.tumble * near));
    }
    // a stone breaks when the first of its parts sets out
    let mut first: BTreeMap<u32, i32> = BTreeMap::new();
    for (block, after) in of.iter().zip(&afters) {
        let known = first.entry(*block).or_insert(i32::MAX);
        *known = (*known).min(*after);
    }
    let breaks = parts.map(|_| of.iter().map(|block| first[block]).collect());
    let name = |name: &str| Name::new(name).expect("a valid name");
    let mut table = table;
    if let Some(breaks) = breaks {
        table.columns.insert(name("break_after"), Column::I32(breaks));
    }
    table.columns.insert(name("fall_speed"), Column::Vec3(speeds));
    table.columns.insert(name("fall_after"), Column::I32(afters));
    table.columns.insert(name("tumble"), Column::Vec3(tumbles));
    Ok(table)
}
