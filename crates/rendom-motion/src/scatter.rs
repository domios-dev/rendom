//! Scatter: points spread evenly on a surface, of a distance field or of pieces.
//!
//! It creates elements, so it runs once before the film and writes a new table. Set things on the points with
//! [`crate::copy_to_points`]: each point has a turn whose Z is the way out of the surface.
//!
//! - **Where a point may lie.** On a field, straight lines are sent through the space at random, from all sides alike.
//!   They cross every square metre of a surface equally often, whatever its form, and each crossing is found to a
//!   millionth of the space. On pieces, places are drawn from their faces by area.
//! - **Which are taken.** One after the other, those that keep a distance to all before them. The distance begins as large
//!   as so many points can have, and shrinks until there are enough.
//!
//! The same seed gives the same table, on any number of threads.

use crate::field::{Field, length};
use rendom_core::math::{Turn, Vec3, add, cross, dot, normalize, rotate, rotate_back, scale, sub};
use rendom_core::shape::{Body, Shape};
use rendom_core::{Column, Error, Failure, Knob, PieceRest, Table, random};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// Somebody who knows how far a surface is. Many places at once, because a graphics card answers that way.
pub trait Distance {
    /// Metres to the surface for each place, never more than the truth, below 0 inside.
    fn distances(&mut self, places: &[Vec3]) -> Result<Vec<f32>, Error>;
}

impl Distance for Field {
    fn distances(&mut self, places: &[Vec3]) -> Result<Vec<f32>, Error> {
        let own: &Self = self;
        Ok(shared(places.len(), |i| own.at(places[i]).1))
    }
}

/// A plain function as a distance field.
pub struct Plain<F>(pub F);

impl<F: Fn(Vec3) -> f32 + Sync> Distance for Plain<F> {
    fn distances(&mut self, places: &[Vec3]) -> Result<Vec<f32>, Error> {
        let own = &self.0;
        Ok(shared(places.len(), |i| own(places[i])))
    }
}

/// How many points there are to be.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Amount {
    /// So many.
    Count(usize),
    /// So many on each square metre.
    Dense(f32),
}

/// What the points are to be like.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scatter {
    /// How many.
    pub amount: Amount,
    /// Radius of a point in metres.
    pub radius: f32,
    /// How much the radii differ: 0 not at all, 1 from nothing to twice as large.
    pub uneven: f32,
    /// Only where the surface looks up at least so much: -1 everywhere, 0 not on what hangs over, 1 only on flat tops.
    pub up: f32,
    /// Only where nothing stands above, as snow and dust fall. For pieces alone; a field does not know what is above it.
    pub open: bool,
    /// Another number is another chance.
    pub seed: u32,
}

impl Default for Scatter {
    fn default() -> Self {
        Self {
            amount: Amount::Count(1000),
            radius: 0.02,
            uneven: 0.0,
            up: -1.0,
            open: false,
            seed: 1,
        }
    }
}

/// The knobs for things that lie on another thing, for a command. [`Scatter`] holds the values.
pub fn knobs() -> Vec<Knob> {
    vec![
        Knob::number(
            "dense",
            "1/m2",
            [0.001, 100_000.0],
            20.0,
            "how many lie on a square metre",
        ),
        Knob::number("grain", "m", [0.001, 20.0], 0.06, "how large one is"),
        Knob::number(
            "uneven",
            "share",
            [0.0, 1.0],
            0.5,
            "0 all of one size, 1 crumbs beside large ones",
        ),
        Knob::number(
            "up",
            "share",
            [-1.0, 1.0],
            0.5,
            "where they lie: 1 only on flat tops, 0.5 also on slopes, 0 on walls, -1 also below",
        ),
        Knob::number(
            "open",
            "0 or 1",
            [0.0, 1.0],
            0.0,
            "1: only under the open sky, as snow falls; 0: under roofs as well",
        ),
        Knob::number(
            "sunk",
            "share",
            [0.0, 1.0],
            0.2,
            "how deep they sit: 0 they lie on it, 1 only their tops look out",
        ),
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

/// More points than this are a mistake.
pub const MOST: usize = 4_000_000;
/// So many places are looked at for each point that is taken.
const CHOICE: usize = 10;

/// A place on a surface and the way out of it.
#[derive(Debug, Clone, Copy)]
struct Spot {
    place: Vec3,
    out: Vec3,
}

fn refused(code: &str, message: String, next: &str) -> Error {
    Error::new(Failure::Refused, code, message, next)
}

/// Calculates one value for each number, on all threads, in order.
fn shared<T: Send>(count: usize, one: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let share = count.div_ceil(threads).max(4096);
    if count <= share {
        return (0..count).map(one).collect();
    }
    std::thread::scope(|scope| {
        let one = &one;
        let parts: Vec<_> = (0..count)
            .step_by(share)
            .map(|first| {
                scope.spawn(move || {
                    (first..(first + share).min(count))
                        .map(one)
                        .collect::<Vec<T>>()
                })
            })
            .collect();
        let parts = parts.into_iter();
        parts
            .flat_map(|part| part.join().expect("a plain calculation"))
            .collect()
    })
}

/// Points on the surface of a distance field inside a box.
pub fn on_field(
    field: &mut dyn Distance,
    low: Vec3,
    high: Vec3,
    how: &Scatter,
) -> Result<Table, Error> {
    let middle = scale(add(low, high), 0.5);
    let round = 0.5 * length(sub(high, low));
    if !(round.is_finite() && (0..3).all(|i| high[i] > low[i])) {
        return Err(refused(
            "scatter.no_space",
            format!("the box from {low:?} to {high:?} holds nothing"),
            "give a box around the surface, low corner first",
        ));
    }
    let wanted = match how.amount {
        Amount::Count(count) => count,
        Amount::Dense(_) => 1000,
    };
    checked(wanted, how)?;
    // a first round tells how large the surface is
    let first = crossings(field, low, high, middle, round, how.seed, 0..20_000)?;
    let whole = std::f64::consts::TAU * f64::from(round).powi(2);
    let area = first.len() as f64 / 20_000.0 * whole;
    let count = match how.amount {
        Amount::Count(count) => count,
        Amount::Dense(dense) => (area * f64::from(dense)).round() as usize,
    };
    checked(count, how)?;
    if first.is_empty() {
        return Err(refused(
            "scatter.no_surface",
            format!("no surface was met between {low:?} and {high:?}"),
            "check that the box holds the surface, and that the field is below 0 inside",
        ));
    }
    let mut places = first;
    let share = places.len() as f64 / 20_000.0;
    let lines = ((count * CHOICE) as f64 / share).ceil().min(4e8) as u32;
    if lines > 20_000 {
        // in rounds, so that a million points take no more room than they need
        let mut from = 20_000;
        while from < lines {
            let to = (from + 4_000_000).min(lines);
            places.extend(crossings(field, low, high, middle, round, how.seed, from..to)?);
            from = to;
        }
    }
    let outs = ways_out(field, &places, round)?;
    let spots = places.into_iter().zip(outs);
    let spots = spots.map(|(place, out)| Spot { place, out });
    let all = lines.max(20_000);
    finish(
        spots.collect(),
        |found| found as f64 / f64::from(all) * whole,
        count,
        how,
    )
}

fn checked(count: usize, how: &Scatter) -> Result<(), Error> {
    if count == 0 || count > MOST {
        return Err(refused(
            "scatter.count",
            format!("{count} points; allowed are 1 to {MOST}"),
            "change the number, or how many lie on a square metre",
        ));
    }
    let good = how.radius > 0.0
        && how.radius.is_finite()
        && (0.0..=1.0).contains(&how.uneven)
        && (-1.0..=1.0).contains(&how.up);
    match good {
        true => Ok(()),
        false => Err(refused(
            "scatter.value",
            format!(
                "radius {}, uneven {}, up {}",
                how.radius, how.uneven, how.up
            ),
            "give a radius above 0, uneven from 0 to 1 and up from -1 to 1",
        )),
    }
}

/// One line through the space and how far it has been followed.
struct Line {
    from: Vec3,
    way: Vec3,
    at: f32,
    before: f32,
    value: f32,
}

/// Where these lines cross the surface, in the order of the lines.
fn crossings(
    field: &mut dyn Distance,
    low: Vec3,
    high: Vec3,
    middle: Vec3,
    round: f32,
    seed: u32,
    lines: std::ops::Range<u32>,
) -> Result<Vec<Vec3>, Error> {
    let first = lines.start;
    let end = 2.0 * round;
    let mut lines: Vec<Line> = shared(lines.len(), |i| {
        let own = random::of_element(seed ^ 0x5ca7_7e12, first + i as u32);
        let unit = |n| random::unit(random::of_element(own, n));
        // any direction alike, and then any place of the disc across it
        let (z, turn) = (2.0 * unit(0) - 1.0, std::f32::consts::TAU * unit(1));
        let flat = (1.0 - z * z).max(0.0).sqrt();
        let way = [flat * turn.cos(), flat * turn.sin(), z];
        let [a, b] = across(way);
        let (far, turn) = (round * unit(2).sqrt(), std::f32::consts::TAU * unit(3));
        let aside = add(scale(a, far * turn.cos()), scale(b, far * turn.sin()));
        Line {
            from: add(add(middle, aside), scale(way, -round)),
            way,
            at: 0.0,
            before: 0.0,
            value: f32::NAN,
        }
    });
    // (line, from, to, value from, value to)
    let mut found: Vec<(u32, [Vec3; 2], [f32; 2])> = Vec::new();
    let mut names: Vec<u32> = (0..lines.len() as u32).collect();
    let least = 2e-4 * round;
    // every line comes to its end: a step is at least a ten-thousandth of it
    while !lines.is_empty() {
        let places: Vec<Vec3> = lines
            .iter()
            .map(|line| add(line.from, scale(line.way, line.at)))
            .collect();
        let values = field.distances(&places)?;
        let mut kept = 0;
        for i in 0..lines.len() {
            let line = &mut lines[i];
            let value = values[i];
            if !value.is_finite() {
                return Err(refused(
                    "scatter.no_distance",
                    format!("the field gives {value} at {:?}", places[i]),
                    "correct the distance function; it must give a number everywhere",
                ));
            }
            if line.value.is_finite() && (value < 0.0) != (line.value < 0.0) {
                let before = add(line.from, scale(line.way, line.before));
                found.push((names[i], [before, places[i]], [line.value, value]));
            }
            (line.before, line.value) = (line.at, value);
            line.at += value.abs().max(least);
            if line.at < end {
                lines.swap(kept, i);
                names.swap(kept, i);
                kept += 1;
            }
        }
        lines.truncate(kept);
        names.truncate(kept);
    }
    // the crossing between the two last places: a straight guess, and halves where that gets stuck
    for turn in 0..24 {
        let guess = |(_, [a, b], [x, y]): &(u32, [Vec3; 2], [f32; 2])| {
            let share = if turn % 3 == 2 { 0.5 } else { x / (x - y) };
            add(*a, scale(sub(*b, *a), share.clamp(0.0, 1.0)))
        };
        let places: Vec<Vec3> = found.iter().map(guess).collect();
        let values = field.distances(&places)?;
        for (i, (_, ends, two)) in found.iter_mut().enumerate() {
            let side = usize::from((values[i] < 0.0) != (two[0] < 0.0));
            (ends[side], two[side]) = (places[i], values[i]);
        }
    }
    let mut found: Vec<(u32, Vec3)> = found
        .into_iter()
        .map(|(line, [a, b], [x, y])| (line, if x.abs() <= y.abs() { a } else { b }))
        .filter(|(_, p)| (0..3).all(|i| (low[i]..=high[i]).contains(&p[i])))
        .collect();
    // of one line they were found one after the other already
    found.sort_by_key(|(line, _)| *line);
    Ok(found.into_iter().map(|(_, place)| place).collect())
}

/// The way out of the surface at each place, of length 1.
fn ways_out(field: &mut dyn Distance, places: &[Vec3], round: f32) -> Result<Vec<Vec3>, Error> {
    const TO: [Vec3; 4] = [
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [1.0, 1.0, 1.0],
    ];
    let mut slopes = vec![[0.0; 3]; places.len()];
    for to in TO {
        let near = scale(to, 1e-3 * round);
        let moved: Vec<Vec3> = places.iter().map(|place| add(*place, near)).collect();
        for (slope, value) in slopes.iter_mut().zip(field.distances(&moved)?) {
            *slope = add(*slope, scale(to, value));
        }
    }
    let unit = |slope: Vec3| match length(slope) > 0.0 {
        true => normalize(slope),
        false => [0.0, 0.0, 1.0],
    };
    Ok(slopes.into_iter().map(unit).collect())
}

/// Two directions across `way`, all three at right angles.
fn across(way: Vec3) -> [Vec3; 2] {
    let other = match way[2].abs() < 0.9 {
        true => [0.0, 0.0, 1.0],
        false => [1.0, 0.0, 0.0],
    };
    let a = normalize(cross(other, way));
    [a, cross(way, a)]
}

/// Points on the pieces of a table, but not where another piece lies on them. `shapes` are those that the column `shape`
/// counts, see `rendom_scene::Object::shapes`; both may be empty. `others` are the boxes of everything else that stands
/// there: no point lies in one of them or, if it is to be [`Scatter::open`], under one.
pub fn on_pieces(
    pieces: &[PieceRest],
    shapes: (&[u32], &[Shape]),
    others: &[PieceRest],
    how: &Scatter,
) -> Result<Table, Error> {
    let bodies: Vec<Body> = shapes
        .1
        .iter()
        .map(Shape::body)
        .collect::<Result<_, _>>()?;
    let body = |row: usize| match shapes.0.get(row).copied().unwrap_or(0) {
        0 => None,
        n => bodies.get(n as usize - 1),
    };
    // every face as triangles: the row, three corners in the world, and the area of all up to it
    let mut skin: Vec<(u32, [Vec3; 3])> = Vec::new();
    let mut sums: Vec<f64> = Vec::new();
    let mut sum = 0.0;
    for (row, piece) in pieces.iter().enumerate() {
        for corners in faces(piece, body(row)) {
            for i in 1..corners.len() - 1 {
                let corners = [corners[0], corners[i], corners[i + 1]];
                let [a, b] = [1, 2].map(|i| sub(corners[i], corners[0]));
                sum += 0.5 * f64::from(length(cross(a, b)));
                skin.push((row as u32, corners));
                sums.push(sum);
            }
        }
    }
    if !(sum > 0.0) {
        return Err(refused(
            "scatter.no_surface",
            "there is no piece to lie on".into(),
            "name an object of pieces, or a solid one",
        ));
    }
    let wanted = match how.amount {
        Amount::Count(count) => count as f64,
        Amount::Dense(dense) => sum * f64::from(dense),
    };
    checked(wanted.ceil() as usize, how)?;
    let all = [pieces, others].concat();
    let near = Near::new(&all, false);
    let over = how.open.then(|| Near::new(&all, true));
    let drawn = ((wanted * CHOICE as f64) as usize).max(20_000);
    let spots = shared(drawn, |i| {
        let own = random::of_element(how.seed ^ 0x9d1e_ce55, i as u32);
        let unit = |n| random::unit(random::of_element(own, n));
        // two numbers of 24 bits, or the faces of a million pieces would not all be met
        let share = (f64::from(unit(0)) + f64::from(unit(1)) / 16_777_216.0) * sum;
        let (row, [a, b, c]) = skin[sums.partition_point(|s| *s <= share).min(skin.len() - 1)];
        let (mut u, mut v) = (unit(2), unit(3));
        if u + v > 1.0 {
            (u, v) = (1.0 - u, 1.0 - v);
        }
        let place = add(a, add(scale(sub(b, a), u), scale(sub(c, a), v)));
        let out = normalize(cross(sub(b, a), sub(c, a)));
        let above = add(place, scale(out, 0.01));
        let inside = |place: Vec3| {
            let mut here = near.of(place).iter().map(|other| *other as usize);
            here.any(|other| other != row as usize && holds(&all[other], body(other), place))
        };
        // Free is also the room beside it, or things would stick to a wall on ledges of a few millimetres.
        let beside = across(out).map(|way| scale(way, 0.5 * how.radius));
        let covered = inside(above) || beside.iter().any(|way| inside(add(above, *way)) || inside(sub(above, *way)));
        let roofed = over.as_ref().is_some_and(|over| {
            let mut above_it = over.of([place[0], place[1], 0.0]).iter();
            above_it.any(|other| *other != row && stands_over(&all[*other as usize], above))
        });
        (!covered && !roofed).then_some(Spot { place, out })
    });
    let spots: Vec<Spot> = spots.into_iter().flatten().collect();
    let area = sum * spots.len() as f64 / drawn as f64;
    let count = match how.amount {
        Amount::Count(count) => count,
        Amount::Dense(dense) => (area * f64::from(dense)).round() as usize,
    };
    finish(spots, |found| sum * found as f64 / drawn as f64, count, how)
}

/// The corners of each face in the world, counterclockwise seen from outside.
fn faces(piece: &PieceRest, body: Option<&Body>) -> Vec<Vec<Vec3>> {
    let world = |own: Vec3| add(piece.rest_place, rotate(piece.rest_turn, own));
    let around = |corners: Vec<Vec3>, out: Vec3| {
        let middle = scale(
            corners.iter().fold([0.0; 3], |sum, p| add(sum, *p)),
            1.0 / corners.len() as f32,
        );
        let [a, b] = across(out);
        let mut corners = corners;
        let turn = |p: &Vec3| dot(sub(*p, middle), b).atan2(dot(sub(*p, middle), a));
        corners.sort_by(|p, q| turn(p).total_cmp(&turn(q)));
        corners.into_iter().map(world).collect()
    };
    let half = scale(piece.full_size, 0.5);
    let Some(body) = body else {
        let mut all = Vec::with_capacity(6);
        for side in 0..6 {
            let axis = side / 2;
            let mut out = [0.0; 3];
            out[axis] = if side % 2 == 0 { -1.0 } else { 1.0 };
            let corners = (0..8)
                .map(|n| [0, 1, 2].map(|i| if n >> i & 1 == 1 { half[i] } else { -half[i] }))
                .filter(|p| p[axis] * out[axis] > 0.0);
            all.push(around(corners.collect(), out));
        }
        return all;
    };
    let (middle, stretch) = stretch(piece, body);
    let mut all = Vec::with_capacity(body.faces.len());
    let wide = length(sub(body.bounds[1], body.bounds[0]));
    for [x, y, z, d] in &body.faces {
        let out = [*x, *y, *z];
        let on = |p: &&Vec3| (dot(out, **p) - d).abs() <= 1e-5 * wide;
        let corners: Vec<Vec3> = body
            .corners
            .iter()
            .filter(on)
            .map(|p| std::array::from_fn(|i| (p[i] - middle[i]) * stretch[i]))
            .collect();
        if corners.len() >= 3 {
            let out = normalize(std::array::from_fn(|i| out[i] / stretch[i]));
            all.push(around(corners, out));
        }
    }
    all
}

/// How a body lies in the box of its piece: its middle, and what each axis is stretched by.
fn stretch(piece: &PieceRest, body: &Body) -> (Vec3, Vec3) {
    let [low, high] = body.bounds;
    (
        scale(add(low, high), 0.5),
        std::array::from_fn(|i| piece.full_size[i] / (high[i] - low[i])),
    )
}

/// Does a place lie in a piece at rest?
fn holds(piece: &PieceRest, body: Option<&Body>, place: Vec3) -> bool {
    let own = rotate_back(piece.rest_turn, sub(place, piece.rest_place));
    if (0..3).any(|i| own[i].abs() > 0.5 * piece.full_size[i]) {
        return false;
    }
    let Some(body) = body else {
        return true;
    };
    let (middle, stretch) = stretch(piece, body);
    let own: Vec3 = std::array::from_fn(|i| own[i] / stretch[i] + middle[i]);
    let mut faces = body.faces.iter();
    faces.all(|[x, y, z, d]| dot([*x, *y, *z], own) <= *d)
}

/// Does the way straight up from a place meet the box of a piece?
fn stands_over(piece: &PieceRest, place: Vec3) -> bool {
    let from = rotate_back(piece.rest_turn, sub(place, piece.rest_place));
    let way = rotate_back(piece.rest_turn, [0.0, 0.0, 1.0]);
    let (mut enter, mut leave) = (0.0_f32, f32::MAX);
    for i in 0..3 {
        let half = 0.5 * piece.full_size[i];
        if way[i].abs() < 1e-6 {
            if from[i].abs() > half {
                return false;
            }
            continue;
        }
        let ends = [-half, half].map(|side| (side - from[i]) / way[i]);
        enter = enter.max(ends[0].min(ends[1]));
        leave = leave.min(ends[0].max(ends[1]));
    }
    enter < leave
}

/// Finds the pieces near a place.
struct Near {
    cell: f32,
    cells: HashMap<u64, Vec<u32>, Quick>,
}

impl Near {
    /// `flat`: as seen from above, so that a place finds all pieces over and under it.
    fn new(pieces: &[PieceRest], flat: bool) -> Self {
        let reach = |piece: &PieceRest| 0.5 * length(piece.full_size);
        let mut sizes: Vec<f32> = pieces.iter().map(reach).collect();
        sizes.sort_by(f32::total_cmp);
        // most pieces lie in at most eight cells; a floor among pebbles lies in many
        let cell = (2.0 * sizes.get(sizes.len() * 9 / 10).copied().unwrap_or(1.0)).max(1e-3);
        let largest = sizes.last().copied().unwrap_or(1.0);
        let cell = cell.max(largest / 32.0);
        let mut cells: HashMap<u64, Vec<u32>, Quick> = HashMap::default();
        for (row, piece) in pieces.iter().enumerate() {
            let reach = reach(piece);
            let [low, high] = [-reach, reach].map(|far| {
                let [x, y, z] = piece.rest_place;
                let z = if flat { 0.0 } else { z + far };
                cell_of([x + far, y + far, z], cell)
            });
            for x in low[0]..=high[0] {
                for y in low[1]..=high[1] {
                    for z in low[2]..=high[2] {
                        cells.entry(key([x, y, z])).or_default().push(row as u32);
                    }
                }
            }
        }
        Self { cell, cells }
    }

    fn of(&self, place: Vec3) -> &[u32] {
        let found = self.cells.get(&key(cell_of(place, self.cell)));
        found.map_or(&[], Vec::as_slice)
    }
}

fn cell_of(place: Vec3, cell: f32) -> [i32; 3] {
    place.map(|x| (x / cell).floor() as i32)
}

/// 21 bits for each axis. Two cells with one key only cost a look more.
fn key(cell: [i32; 3]) -> u64 {
    cell.iter()
        .fold(0, |key, x| key << 21 | (*x as u32 & 0x1f_ffff) as u64)
}

type Quick = BuildHasherDefault<Mixer>;

/// Mixes a key of cells; always the same way, so nothing hangs on the start of the program.
#[derive(Default)]
struct Mixer(u64);

impl Hasher for Mixer {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.write_u64(u64::from(*byte));
        }
    }
    fn write_u64(&mut self, x: u64) {
        let h = (self.0 ^ x).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 = h ^ (h >> 32);
    }
}

/// Takes evenly spread ones of these spots and makes the table. `area` tells the area on which so many spots lie.
fn finish(
    mut spots: Vec<Spot>,
    area: impl Fn(usize) -> f64,
    count: usize,
    how: &Scatter,
) -> Result<Table, Error> {
    // flat to the eye: 8 degrees and less. Nothing round would have a place otherwise.
    let up = how.up.min(0.99);
    spots.retain(|spot| spot.out[2] >= up);
    let count = match how.amount {
        // fewer square metres look up, so fewer points lie there
        Amount::Dense(dense) => (area(spots.len()) * f64::from(dense)).round() as usize,
        Amount::Count(_) => count,
    };
    if spots.len() < count.max(1) {
        return Err(refused(
            "scatter.no_room",
            format!(
                "only {} places were found for {count} points",
                spots.len()
            ),
            "let \"up\" be smaller, or give a box that lies closer around the surface",
        ));
    }
    let taken = spread(&spots, area(spots.len()), count);
    let ids: Vec<u32> = (0..count as u32).collect();
    let chance = |id: u32, n: u32| random::unit(random::of_element(random::of_element(how.seed, id), n));
    let radii = ids
        .iter()
        .map(|id| how.radius * (1.0 + how.uneven * (2.0 * chance(*id, 0) - 1.0)).max(0.02));
    let turns = taken.iter().zip(&ids).map(|(spot, id)| {
        let turn = std::f32::consts::TAU * chance(*id, 1);
        upright_on(spots[*spot as usize].out, turn)
    });
    let table = Table::default()
        .with("rest_radius", Column::F32(radii.collect()))
        .with("rest_turn", Column::Turn(turns.collect()))
        .with(
            "rest_place",
            Column::Vec3(taken.iter().map(|spot| spots[*spot as usize].place).collect()),
        )
        .with(
            "seed",
            Column::U32(ids.iter().map(|id| random::of_element(how.seed, *id)).collect()),
        )
        .with("id", Column::U32(ids));
    Error::all(table.check_points()).map_or(Ok(table), Err)
}

/// The turn that brings Z to `out`, after a turn around Z.
fn upright_on(out: Vec3, turn: f32) -> Turn {
    let around = rendom_core::math::turn_around([0.0, 0.0, 1.0], turn);
    // half way between both, seen as a turn; straight down has no shortest way, so take the one around X
    let to = match out[2] > -0.9999 {
        true => {
            let q = [-out[1], out[0], 0.0, 1.0 + out[2]];
            let long = (q[0] * q[0] + q[1] * q[1] + q[3] * q[3]).sqrt();
            q.map(|x| x / long)
        }
        false => [1.0, 0.0, 0.0, 0.0],
    };
    crate::motions::turn_after(to, around)
}

/// The numbers of `count` spots that keep away from each other.
fn spread(spots: &[Spot], area: f64, count: usize) -> Vec<u32> {
    // No arrangement keeps all farther apart than this.
    let most = (2.0 / 3.0_f64.sqrt() * area / count as f64).sqrt() as f32;
    let mut away = 0.85 * most;
    let cell = away.max(1e-9);
    let mut heads: HashMap<u64, u32, Quick> = HashMap::default();
    let mut nexts: Vec<u32> = Vec::with_capacity(count);
    let mut taken: Vec<u32> = Vec::with_capacity(count);
    let mut open: Vec<u32> = (0..spots.len() as u32).collect();
    loop {
        let square = away * away;
        let mut left = Vec::with_capacity(open.len());
        for spot in &open {
            let place = spots[*spot as usize].place;
            let at = cell_of(place, cell);
            let mut free = true;
            'near: for n in 0..27 {
                let near = [at[0] + n % 3 - 1, at[1] + n / 3 % 3 - 1, at[2] + n / 9 - 1];
                let mut other = heads.get(&key(near)).copied().unwrap_or(u32::MAX);
                while other != u32::MAX {
                    let to = sub(spots[taken[other as usize] as usize].place, place);
                    if dot(to, to) < square {
                        free = false;
                        break 'near;
                    }
                    other = nexts[other as usize];
                }
            }
            if !free {
                left.push(*spot);
                continue;
            }
            let head = heads.entry(key(at)).or_insert(u32::MAX);
            nexts.push(*head);
            *head = taken.len() as u32;
            taken.push(*spot);
            if taken.len() == count {
                return taken;
            }
        }
        open = left;
        away *= 0.93;
    }
}
