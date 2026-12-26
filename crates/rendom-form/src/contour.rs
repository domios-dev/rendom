//! From a function to a closed surface with sharp edges.

use crate::{Form, Said};
use rayon::prelude::*;
use rendom_core::math::{Vec3, add, cross, dot, scale, sub};
use rendom_core::{Error, Failure};
use std::collections::{HashMap, HashSet};

/// Cells along the side of a block, and corners.
const SIDE: i32 = 8;
const CORNERS: usize = (SIDE as usize) + 1;
/// Blocks of the coarsest step have this many times the side of a block.
const COARSE: i32 = 32;
/// Blocks asked for at once.
const AT_ONCE: usize = 2048;
/// Places on the surface that a bake may hold: each takes about a thousand bytes until the triangles are saved.
const MOST: usize = 8_000_000;
/// The same in blocks: one that the surface goes through has some 80 of these places.
const MOST_BLOCKS: usize = MOST / 80;

/// Places asked of the function in one batch, so temporary buffers stay around 16 MB.
pub(crate) const ASK_CHUNK: usize = 131_072;

pub(crate) fn ask_chunked(form: &mut dyn Form, places: &[Vec3]) -> Result<Vec<Said>, Error> {
    if places.len() <= ASK_CHUNK {
        return form.ask(places);
    }
    let mut all = Vec::with_capacity(places.len());
    for part in places.chunks(ASK_CHUNK) {
        all.extend(form.ask(part)?);
    }
    Ok(all)
}

pub(crate) fn too_many(cell: f32, small: bool) -> Error {
    let (what, next) = match small {
        true => ("small cells", "take a larger --fine or a larger --cell, or bake it in parts with --box"),
        false => ("cells", "take a larger --cell, or bake it in parts with --box"),
    };
    Error::new(Failure::Refused, "form.too_fine", format!("the surface goes through too many {what} of {cell} m: this would take more than 2.4 GB"), next)
}

pub(crate) type Cell = [i32; 3];

/// Triangles without normals.
#[derive(Debug, Clone, Default)]
pub struct Surface {
    /// Places of the corners.
    pub places: Vec<Vec3>,
    /// Three corners for each triangle, against the clock seen from outside.
    pub corners: Vec<[u32; 3]>,
    /// The corner lies where the thing was cut off, by its box or by another thing that begins there.
    pub cut: Vec<bool>,
    /// Side of the cell each corner came from, in metres (empty when uniform).
    pub(crate) sizes: Vec<f32>,
    /// Places on the function's surface that were found on the way: for the measure.
    pub(crate) found: Vec<Vec3>,
    /// The middles of all blocks of 8 cells that the function calls near to a surface, whether one was found or not.
    pub(crate) near: Vec<Vec3>,
    /// The side of the smallest cells in use.
    pub(crate) fine: f32,
}

pub(crate) fn inside(said: Said) -> bool {
    said.ours && said.distance < 0.0
}

/// Which way the distance grows, not of length 1: how much of the truth the function says is its length.
pub(crate) fn slopes(form: &mut dyn Form, places: &[Vec3], step: f32) -> Result<Vec<Vec3>, Error> {
    const TO: [Vec3; 4] = [[1.0, -1.0, -1.0], [-1.0, -1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, 1.0, 1.0]];
    let step_at = |place: &Vec3| place.iter().fold(step, |most, x| most.max(3e-5 * x.abs()));
    let mut out = Vec::with_capacity(places.len());
    // process in chunks so the 4x probe buffer stays small (~16 MB)
    for chunk in places.chunks(ASK_CHUNK / 4) {
        let around: Vec<Vec3> = chunk
            .iter()
            .flat_map(|place| {
                let step = step_at(place);
                TO.map(|to| add(*place, scale(to, step)))
            })
            .collect();
        let said = form.ask(&around)?;
        for (four, place) in said.chunks(4).zip(chunk) {
            let sum = four.iter().zip(TO).fold([0.0; 3], |sum, (said, to)| add(sum, scale(to, said.distance)));
            out.push(scale(sum, 0.25 / step_at(place)));
        }
    }
    Ok(out)
}

/// The normals at places on the surface, as they are seen. `flat`: which way the triangle there looks.
///
/// - Outside an edge the function is round, and inside a groove: there it knows no side. So it is asked a little within and
///   a little without, and the answer nearer to the triangle counts.
/// - Far from the middle of the world the numbers of the function are rough, and a narrow step takes the roughness for form.
///   A wide one does not, but sees around an edge; so it counts where both agree.
pub(crate) fn normals(form: &mut dyn Form, places: &[Vec3], flat: &[Vec3], cell: f32, fine: f32) -> Result<Vec<Vec3>, Error> {
    let far = places.iter().flatten().fold(0.0f32, |most, x| most.max(x.abs()));
    let wide_step = (0.05 * cell).max(1.2e-4 * far).min(0.4 * cell);
    let mut best: Vec<Vec3> = vec![[0.0; 3]; places.len()];
    let chunk_len = ASK_CHUNK / 4;
    for side in [-0.06, 0.06] {
        for start in (0..places.len()).step_by(chunk_len) {
            let end = (start + chunk_len).min(places.len());
            let beside: Vec<Vec3> = places[start..end]
                .iter()
                .zip(&flat[start..end])
                .map(|(place, flat)| add(*place, scale(*flat, side * fine)))
                .collect();
            let narrow = slopes(form, &beside, 0.02 * fine)?;
            let wide = slopes(form, &beside, wide_step)?;
            for (((best, narrow), wide), flat) in best[start..end].iter_mut().zip(narrow).zip(wide).zip(&flat[start..end]) {
                let (narrow, wide) = (unit(narrow), unit(wide));
                // 2.5 degrees: separates far-field float noise (narrow and wide agree) from a crease or bend the wide step crosses
                let one = if dot(narrow, wide) > 0.999 { wide } else { narrow };
                if *best == [0.0; 3] || dot(one, *flat) > dot(*best, *flat) {
                    *best = one;
                }
            }
        }
    }
    Ok(best)
}

pub(crate) fn unit(v: Vec3) -> Vec3 {
    let long = dot(v, v).sqrt();
    if long > 1e-12 { scale(v, 1.0 / long) } else { [0.0; 3] }
}

struct Grid {
    low: Vec3,
    cell: f32,
    count: Cell,
}

impl Grid {
    fn place(&self, at: Cell) -> Vec3 {
        std::array::from_fn(|i| self.low[i] + at[i] as f32 * self.cell)
    }
}

/// The corners of a block that are inside.
struct Block {
    inside: Vec<bool>,
}

fn number(at: Cell) -> usize {
    (at[0] as usize) + CORNERS * ((at[1] as usize) + CORNERS * at[2] as usize)
}

/// Blocks near a surface. The function never says more than the truth, so a block whose middle is farther away than its
/// corners holds none. A function that keeps no word is mended by [`blocks`].
fn near(form: &mut dyn Form, grid: &Grid) -> Result<Vec<Cell>, Error> {
    let mut size = COARSE;
    let tops = grid.count.map(|n| (n + SIDE * size - 1) / (SIDE * size));
    let mut open: Vec<Cell> = Vec::new();
    for x in 0..tops[0] {
        for y in 0..tops[1] {
            open.extend((0..tops[2]).map(|z| [x, y, z].map(|i| i * size)));
        }
    }
    loop {
        let wide = (SIDE * size) as f32 * grid.cell;
        let middles: Vec<Vec3> = open
            .iter()
            .map(|at| add(grid.place(at.map(|i| i * SIDE)), [0.5 * wide; 3]))
            .collect();
        let reach = 0.8661 * wide;
        let said = form.ask(&middles)?;
        let left = open.iter().zip(&said).filter(|(_, said)| said.distance.abs() <= reach);
        open = left.map(|(at, _)| *at).collect();
        if size == 1 {
            break;
        }
        size /= 2;
        let limit = grid.count;
        open = open
            .iter()
            .flat_map(|at| (0..8).map(move |k| [at[0] + size * (k & 1), at[1] + size * (k >> 1 & 1), at[2] + size * (k >> 2)]))
            .filter(|at| (0..3).all(|i| at[i] * SIDE < limit[i]))
            .collect();
    }
    // A block costs 729 questions and most of these hold nothing: parts of 4 and of 2 cells tell it for a few. Bumps that
    // the function lays on its surface weigh more here, so the parts reach a third farther.
    let mut parts: Vec<(usize, Vec3)> = open.iter().enumerate().map(|(n, at)| (n, grid.place(at.map(|i| i * SIDE)))).collect();
    for cells in [4, 2] {
        let wide = cells as f32 * grid.cell;
        parts = parts
            .iter()
            .flat_map(|(n, low)| (0..8).map(move |k| (*n, std::array::from_fn(|i| low[i] + wide * (k >> i & 1) as f32))))
            .collect();
        let middles: Vec<Vec3> = parts.iter().map(|(_, low)| add(*low, [0.5 * wide; 3])).collect();
        let said = form.ask(&middles)?;
        let mut said = said.iter();
        parts.retain(|_| said.next().is_some_and(|said| said.distance.abs() <= 1.3 * 0.8661 * wide));
    }
    parts.dedup_by_key(|(n, _)| *n);
    Ok(parts.into_iter().map(|(n, _)| open[n]).collect())
}

/// Which corners of these blocks are inside. With `faint`: also the corners that are close to a surface although no corner
/// beside them is on its other side. There a sheet or a gap lies between them that this grid does not see.
fn corners_of(form: &mut dyn Form, grid: &Grid, blocks: &[Cell], mut faint: Option<&mut Vec<Cell>>) -> Result<Vec<Vec<bool>>, Error> {
    let places: Vec<Vec3> = blocks
        .par_iter()
        .flat_map_iter(|at| {
            let first = at.map(|i| i * SIDE);
            (0..CORNERS.pow(3)).map(move |n| {
                let [x, y, z] = [n % CORNERS, n / CORNERS % CORNERS, n / CORNERS / CORNERS].map(|i| i as i32);
                grid.place([first[0] + x, first[1] + y, first[2] + z])
            })
        })
        .collect();
    let said = form.ask(&places)?;
    let own: Vec<Vec<bool>> = said.chunks(CORNERS.pow(3)).map(|said| said.iter().map(|said| inside(*said)).collect()).collect();
    if let Some(faint) = &mut faint {
        for ((at, said), own) in blocks.iter().zip(said.chunks(CORNERS.pow(3))).zip(&own) {
            for n in (0..said.len()).filter(|n| said[*n].ours && said[*n].distance.abs() < 0.55 * grid.cell) {
                let local = [n % CORNERS, n / CORNERS % CORNERS, n / CORNERS / CORNERS].map(|i| i as i32);
                // on the side of a block one of them is in the next block
                if local.iter().any(|i| *i == 0 || *i == SIDE) {
                    continue;
                }
                let mut beside = (0..6).map(|k| {
                    let mut to = local;
                    to[k / 2] += 2 * (k as i32 % 2) - 1;
                    to
                });
                // a plain surface so close has one of them behind it, however it lies: 0.55 is less than 1 / sqrt(3)
                if beside.all(|to| own[number(to)] == own[n]) {
                    faint.push(std::array::from_fn(|i| at[i] * SIDE + local[i]));
                }
            }
        }
    }
    Ok(own)
}

/// `faint`: see [`corners_of`]. All blocks a surface goes through. Where it leaves a block, the next one is asked as well, so that no hole stays, however
/// the first ones were found.
fn blocks(form: &mut dyn Form, grid: &Grid, mut open: Vec<Cell>, faint: &mut Vec<Cell>) -> Result<HashMap<Cell, Block>, Error> {
    let mut asked: HashSet<Cell> = open.iter().copied().collect();
    let mut all = HashMap::new();
    while !open.is_empty() {
        let mut next = Vec::new();
        for some in open.chunks(AT_ONCE) {
            for (at, own) in some.iter().zip(corners_of(form, grid, some, Some(&mut *faint))?) {
                if own.iter().all(|x| *x == own[0]) {
                    continue;
                }
                for axis in 0..3 {
                    for side in [0, SIDE] {
                        let mut face = (0..CORNERS * CORNERS).map(|n| {
                            let mut at = [0; 3];
                            at[axis] = side;
                            at[(axis + 1) % 3] = (n % CORNERS) as i32;
                            at[(axis + 2) % 3] = (n / CORNERS) as i32;
                            own[number(at)]
                        });
                        let first = face.next();
                        if face.all(|x| Some(x) == first) {
                            continue;
                        }
                        let mut beside = *at;
                        beside[axis] += if side == 0 { -1 } else { 1 };
                        let there = (0..3).all(|i| beside[i] >= 0 && beside[i] * SIDE < grid.count[i]);
                        if there && asked.insert(beside) {
                            next.push(beside);
                        }
                    }
                }
                all.insert(*at, Block { inside: own });
            }
            if all.len() > MOST_BLOCKS {
                return Err(too_many(grid.cell, false));
            }
        }
        open = next;
    }
    Ok(all)
}

/// A place where an edge of the grid goes through the surface.
#[derive(Clone)]
pub(crate) struct Crossing {
    /// The lower end of the edge.
    pub corner: Cell,
    pub axis: usize,
    /// The lower end is inside.
    pub leaves: bool,
    pub place: Vec3,
    pub normal: Vec3,
    /// The function has no zero there: something else begins, or the box ends.
    pub cut: bool,
}

/// The edges of these blocks that go through the surface. Those of the far sides are found, too, for the next block may be
/// one of another kind.
fn crossed(blocks: &HashMap<Cell, Block>) -> Vec<Crossing> {
    let mut order: Vec<&Cell> = blocks.keys().collect();
    order.par_sort_unstable();
    let mut all: Vec<Crossing> = order
        .par_iter()
        .flat_map_iter(|at| {
            let own = &blocks[*at].inside;
            let mut found = Vec::new();
            for n in 0..CORNERS.pow(3) {
                let local = [n % CORNERS, n / CORNERS % CORNERS, n / CORNERS / CORNERS].map(|i| i as i32);
                let here = own[number(local)];
                for axis in 0..3 {
                    let mut end = local;
                    end[axis] += 1;
                    if end[axis] <= SIDE && own[number(end)] != here {
                        found.push(Crossing {
                            corner: std::array::from_fn(|i| at[i] * SIDE + local[i]),
                            axis,
                            leaves: here,
                            place: [0.0; 3],
                            normal: [0.0; 3],
                            cut: false,
                        });
                    }
                }
            }
            found
        })
        .collect();
    all.par_sort_unstable_by_key(|c| (c.corner, c.axis));
    all.dedup_by_key(|c| (c.corner, c.axis));
    all
}

/// Finds the places and normals of the crossings on the edges of this grid.
fn settle(form: &mut dyn Form, grid: &Grid, mut all: Vec<Crossing>) -> Result<Vec<Crossing>, Error> {
    // between a place inside and one outside: halve the way until it is 1/2048 of a cell
    let mut ways: Vec<[f32; 2]> = all.iter().map(|c| if c.leaves { [0.0, 1.0] } else { [1.0, 0.0] }).collect();
    let along = |c: &Crossing, t: f32| {
        let mut place = grid.place(c.corner);
        place[c.axis] += t * grid.cell;
        place
    };
    let mut last = Vec::new();
    for _ in 0..11 {
        let middles: Vec<Vec3> = all.iter().zip(&ways).map(|(c, way)| along(c, 0.5 * (way[0] + way[1]))).collect();
        last = form.ask(&middles)?;
        for (way, said) in ways.iter_mut().zip(&last) {
            way[usize::from(!inside(*said))] = 0.5 * (way[0] + way[1]);
        }
    }
    for ((c, way), said) in all.iter_mut().zip(&ways).zip(&last) {
        c.place = along(c, 0.5 * (way[0] + way[1]));
        c.cut = said.distance < -0.01 * grid.cell;
    }
    let places: Vec<Vec3> = all.iter().map(|c| c.place).collect();
    let slopes = slopes(form, &places, 0.02 * grid.cell)?;
    for (c, slope) in all.iter_mut().zip(slopes) {
        c.normal = unit(slope);
    }
    // where something is cut off, only the question "ours or not" tells which way it faces
    let cut: Vec<usize> = (0..all.len()).filter(|i| all[*i].cut || all[*i].normal == [0.0; 3]).collect();
    let around: Vec<Vec3> = (0..27)
        .map(|n| [n % 3 - 1, n / 3 % 3 - 1, n / 9 - 1].map(|i| i as f32))
        .filter(|to| *to != [0.0; 3])
        .map(unit)
        .collect();
    let places: Vec<Vec3> = cut
        .iter()
        .flat_map(|i| around.iter().map(|to| add(all[*i].place, scale(*to, 0.4 * grid.cell))))
        .collect();
    let said = form.ask(&places)?;
    for (i, said) in cut.iter().zip(said.chunks(around.len())) {
        let out = said.iter().zip(&around).filter(|(said, _)| !inside(**said));
        all[*i].normal = unit(out.fold([0.0; 3], |sum, (_, to)| add(sum, *to)));
    }
    Ok(all)
}

/// Two grids in one: cells, and in some places cells that are [`Cells::parts`] times smaller. All places are told in steps of
/// the small ones.
struct Cells {
    parts: i32,
    /// Blocks of small cells: where the form is thin.
    split: HashSet<Cell>,
}

/// The lowest corner of a cell, and its side.
type Which = (Cell, i32);

impl Cells {
    fn at(&self, place: Cell) -> Which {
        if self.split.contains(&place.map(|i| i.div_euclid(SIDE))) {
            (place, 1)
        } else {
            (place.map(|i| i.div_euclid(self.parts) * self.parts), self.parts)
        }
    }

    /// The four cells around an edge, against the clock.
    fn around(&self, corner: Cell, axis: usize) -> [Which; 4] {
        [(0, 0), (1, 0), (1, 1), (0, 1)].map(|(du, dv)| {
            let mut at = corner;
            at[(axis + 1) % 3] -= du;
            at[(axis + 2) % 3] -= dv;
            self.at(at)
        })
    }
}

/// Which crossings of a cell belong to one piece of surface; `own` are their numbers. The surface goes over each side of the
/// cell in lines from crossing to crossing. Both cells beside a side draw the same lines, also where one of them is large and
/// the other is one of many small ones, so the pieces fit and the surface stays closed.
fn pieces(cells: &Cells, (low, size): Which, own: &[u32], edges: &HashMap<(Cell, usize), u32>, crossings: &[Crossing]) -> Vec<usize> {
    let mut of: Vec<usize> = (0..own.len()).collect();
    let mut round: Vec<(u32, bool)> = Vec::new();
    for axis in 0..3 {
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        for side in [0, size] {
            let mut beyond = low;
            beyond[axis] += if side == 0 { -1 } else { size };
            let square = cells.at(beyond).1.min(size);
            let mut first = low;
            first[axis] += side;
            for n in 0..(size / square).pow(2) {
                let mut from = first;
                from[u] += n % (size / square) * square;
                from[v] += n / (size / square) * square;
                // once around the square, and what is met: a crossing, and whether one comes inside there
                round.clear();
                let mut walk = |along: usize, across: usize, off: i32, forth: bool| {
                    let mut start = from;
                    start[across] += off;
                    for k in 0..square {
                        let mut at = start;
                        at[along] += if forth { k } else { square - 1 - k };
                        if let Some(one) = edges.get(&(at, along)) {
                            round.push((*one, crossings[*one as usize].leaves != forth));
                        }
                    }
                };
                walk(u, v, 0, true);
                walk(v, u, square, true);
                walk(u, v, square, false);
                walk(v, u, 0, false);
                // from where one comes inside to where one leaves again: what is inside there is cut off by itself
                for i in 0..round.len() {
                    let next = round[(i + 1) % round.len()];
                    if round[i].1 && !next.1 {
                        let place = |one: u32| own.iter().position(|x| *x == one).expect("a crossing on a side belongs to the cell");
                        let (a, b) = (of[place(round[i].0)], of[place(next.0)]);
                        of.iter_mut().filter(|x| **x == a.max(b)).for_each(|x| *x = a.min(b));
                    }
                }
            }
        }
    }
    of
}

/// The blocks of small cells that hold this large cell and those beside it.
fn blocks_around(low: Cell, parts: i32) -> impl Iterator<Item = Cell> {
    let to = (0..27).map(|n| [n % 3 - 1, n / 3 % 3 - 1, n / 9 - 1]);
    to.map(move |to| std::array::from_fn(|i| (low[i] + to[i] * parts).div_euclid(SIDE)))
}

/// Blocks of small cells where a wall or a gap is thinner than one and a half cells: there an edge cannot be told with one
/// corner for each cell.
fn thin(form: &mut dyn Form, grid: &Grid, parts: i32, crossings: &[Crossing]) -> Result<HashSet<Cell>, Error> {
    const DEEP: [f32; 6] = [-1.5, -1.0, -0.5, 0.5, 1.0, 1.5];
    let places: Vec<Vec3> = crossings
        .iter()
        .flat_map(|c| DEEP.map(|deep| add(c.place, scale(c.normal, deep * grid.cell))))
        .collect();
    let said = form.ask(&places)?;
    let mut split = HashSet::new();
    for (c, said) in crossings.iter().zip(said.chunks(DEEP.len())) {
        if c.cut || said.iter().zip(DEEP).all(|(said, deep)| inside(*said) == (deep < 0.0)) {
            continue;
        }
        split.extend(blocks_around(c.corner.map(|i| i * parts), parts));
    }
    Ok(split)
}

/// The small cells of these blocks. Where a line goes over a side of a block that the large cell beside it could not tell,
/// the thin place goes on, and the block beside it is split as well.
fn small(form: &mut dyn Form, grid: &Grid, parts: i32, split: &mut HashSet<Cell>) -> Result<HashMap<Cell, Block>, Error> {
    let mut open: Vec<Cell> = split.iter().copied().collect();
    let mut all = HashMap::new();
    while !open.is_empty() {
        open.par_sort_unstable();
        let mut next = Vec::new();
        for some in open.chunks(AT_ONCE) {
            for (at, own) in some.iter().zip(corners_of(form, grid, some, None)?) {
                if own.iter().all(|x| *x == own[0]) {
                    continue;
                }
                for axis in 0..3 {
                    for side in [0, SIDE] {
                        let of = |u: i32, v: i32| {
                            let mut at = [0; 3];
                            (at[axis], at[(axis + 1) % 3], at[(axis + 2) % 3]) = (side, u, v);
                            own[number(at)]
                        };
                        let simple = |u: i32, v: i32| {
                            let changes = |of: &dyn Fn(i32) -> bool| (0..parts).filter(|k| of(*k) != of(k + 1)).count();
                            let sides = [
                                changes(&|k| of(u + k, v)),
                                changes(&|k| of(u + k, v + parts)),
                                changes(&|k| of(u, v + k)),
                                changes(&|k| of(u + parts, v + k)),
                            ];
                            let same = (0..=parts).all(|a| (0..=parts).all(|b| of(u + a, v + b) == of(u, v)));
                            sides.iter().all(|n| *n <= 1) && (same || sides.iter().sum::<usize>() == 2)
                        };
                        let steps = || (0..SIDE).step_by(parts as usize);
                        if steps().all(|u| steps().all(|v| simple(u, v))) {
                            continue;
                        }
                        let mut beside = *at;
                        beside[axis] += if side == 0 { -1 } else { 1 };
                        let there = (0..3).all(|i| beside[i] >= 0 && beside[i] * SIDE < grid.count[i]);
                        if there && split.insert(beside) {
                            next.push(beside);
                        }
                    }
                }
                all.insert(*at, Block { inside: own });
            }
            if all.len() > MOST_BLOCKS {
                return Err(too_many(grid.cell, true));
            }
        }
        open = next;
    }
    Ok(all)
}

/// The place where the planes meet, as near as they let it. It may lie anywhere.
fn meeting(planes: &[(Vec3, Vec3)]) -> (Vec3, Vec3) {
    let count = planes.len() as f32;
    let middle = scale(planes.iter().fold([0.0; 3], |sum, (place, _)| add(sum, *place)), 1.0 / count);
    let mut a = [[0.0f64; 3]; 3];
    let mut b = [0.0f64; 3];
    for (place, normal) in planes {
        let far = f64::from(dot(*normal, sub(*place, middle)));
        for i in 0..3 {
            b[i] += f64::from(normal[i]) * far;
            for j in 0..3 {
                a[i][j] += f64::from(normal[i]) * f64::from(normal[j]);
            }
        }
    }
    let (values, vectors) = eigen(a);
    let most = values.iter().copied().fold(0.0, f64::max);
    let mut way = [0.0f64; 3];
    for (value, vector) in values.iter().zip(vectors) {
        // directions in which the planes say nothing of weight stay in the middle
        if *value > 0.05 * most {
            let part = (0..3).map(|i| vector[i] * b[i]).sum::<f64>() / value;
            (0..3).for_each(|i| way[i] += part * vector[i]);
        }
    }
    (std::array::from_fn(|i| middle[i] + way[i] as f32), middle)
}

/// The same place, held in its cell.
pub(crate) fn meet(planes: &[(Vec3, Vec3)], low: Vec3, cell: f32) -> Vec3 {
    let (there, middle) = meeting(planes);
    let held: Vec3 = std::array::from_fn(|i| there[i].clamp(low[i], low[i] + cell));
    if held == there {
        return there;
    }
    let off = |at: Vec3| planes.iter().map(|(place, normal)| dot(*normal, sub(at, *place)).powi(2)).sum::<f32>();
    if off(held) < off(middle) { held } else { middle }
}

/// An edge or a corner of the form can lie in a cell whose edges do not tell of all its sides: a tip that comes through a
/// face of the cell, say. So each corner that is not smooth looks around itself for all planes near it, and goes to the place
/// where they meet, if the function agrees that this is on the surface. Says which have gone there.
pub(crate) fn sharpen(form: &mut dyn Form, places: &mut [Vec3], cell: f32) -> Result<Vec<bool>, Error> {
    let around: Vec<Vec3> = (0..27)
        .map(|n| [n % 3 - 1, n / 3 % 3 - 1, n / 9 - 1].map(|i| i as f32))
        .filter(|to| *to != [0.0; 3])
        .map(unit)
        .collect();
    let mut open: Vec<usize> = (0..places.len()).collect();
    let mut sharp = vec![false; places.len()];
    for reach in [0.7, 0.35] {
        let mut on: Vec<Vec3> = open
            .iter()
            .flat_map(|i| around.iter().map(|to| add(places[*i], scale(*to, reach * cell))))
            .collect();
        onto(form, &mut on, cell, cell, 4)?;
        // Outside an edge the function is round, so a place that has come from there lies on the edge and sees neither
        // side. A step inward it stands behind one of the two.
        let out = slopes(form, &on, 0.02 * cell)?;
        for (place, out) in on.iter_mut().zip(out) {
            *place = sub(*place, scale(unit(out), 0.08 * cell));
        }
        let said = ask_chunked(form, &on)?;
        let normals = slopes(form, &on, 0.02 * cell)?;
        let count = around.len();
        let asked: Vec<Option<Vec3>> = open
            .par_iter()
            .enumerate()
            .map(|(n, i)| {
                let own = n * count..(n + 1) * count;
                let near = own.filter(|k| {
                    let way = sub(on[*k], places[*i]);
                    let steep = dot(normals[*k], normals[*k]);
                    let near = said[*k].distance.abs() < 0.2 * cell && dot(way, way) < 1.2 * cell * cell;
                    said[*k].ours && near && (0.01..100.0).contains(&steep)
                });
                // the plane before which it stands
                let plane = |k: usize| {
                    let steep = dot(normals[k], normals[k]);
                    (sub(on[k], scale(normals[k], said[k].distance / steep)), unit(normals[k]))
                };
                let mut planes: Vec<(Vec3, Vec3)> = near.map(plane).collect();
                // those that fit the others least still stood between two sides
                for _ in 0..5 {
                    if planes.len() < 8 {
                        break;
                    }
                    let (there, _) = meeting(&planes);
                    let off = |plane: &(Vec3, Vec3)| dot(plane.1, sub(there, plane.0)).abs();
                    let (worst, far) = planes.iter().map(off).enumerate().fold((0, 0.0), |a, b| if b.1 > a.1 { b } else { a });
                    if far < 0.01 * cell {
                        break;
                    }
                    planes.swap_remove(worst);
                }
                if planes.len() < 4 {
                    return None;
                }
                let (there, _) = meeting(&planes);
                let way = sub(there, places[*i]);
                let off = planes.iter().map(|(place, normal)| dot(*normal, sub(there, *place)).abs()).fold(0.0, f32::max);
                (dot(way, way) < cell * cell && off < 0.05 * reach * cell).then_some(there)
            })
            .collect();
        let tried: Vec<Vec3> = open.iter().zip(&asked).map(|(i, there)| there.unwrap_or(places[*i])).collect();
        let said = ask_chunked(form, &tried)?;
        let mut left = Vec::new();
        for (((i, there), tried), said) in open.iter().zip(&asked).zip(&tried).zip(&said) {
            if there.is_some() && said.distance.abs() < 0.01 * cell {
                places[*i] = *tried;
                sharp[*i] = true;
            } else {
                left.push(*i);
            }
        }
        open = left;
    }
    Ok(sharp)
}

/// Eigenvalues and vectors of a symmetric matrix, by Jacobi's turns.
fn eigen(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0f64]];
    for _ in 0..12 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q].abs() < 1e-14 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let t = if theta == 0.0 { 1.0 } else { t };
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for row in &mut a {
                (row[p], row[q]) = (c * row[p] - s * row[q], s * row[p] + c * row[q]);
            }
            for k in 0..3 {
                (a[p][k], a[q][k]) = (c * a[p][k] - s * a[q][k], s * a[p][k] + c * a[q][k]);
            }
            for row in &mut v {
                (row[p], row[q]) = (c * row[p] - s * row[q], s * row[p] + c * row[q]);
            }
        }
    }
    ([a[0][0], a[1][1], a[2][2]], std::array::from_fn(|k| [v[0][k], v[1][k], v[2][k]]))
}

/// Moves places onto the surface, no farther than `most` in all.
pub(crate) fn onto(form: &mut dyn Form, places: &mut [Vec3], cell: f32, most: f32, rounds: u32) -> Result<(), Error> {
    let from = places.to_vec();
    let mut open: Vec<usize> = (0..places.len()).collect();
    for _ in 0..rounds {
        let there: Vec<Vec3> = open.iter().map(|i| places[*i]).collect();
        let said = ask_chunked(form, &there)?;
        // one that has arrived, or has nowhere to go, is not asked again
        let left: Vec<(usize, f32)> =
            open.iter().zip(&said).map(|(i, said)| (*i, said.distance)).filter(|(_, far)| far.abs() > 1e-3 * cell).collect();
        let there: Vec<Vec3> = left.iter().map(|(i, _)| places[*i]).collect();
        let slopes = slopes(form, &there, 0.02 * cell)?;
        open.clear();
        for ((i, far), slope) in left.into_iter().zip(slopes) {
            let steep = dot(slope, slope);
            if !(0.01..100.0).contains(&steep) {
                continue;
            }
            let next = sub(places[i], scale(slope, far / steep));
            let way = sub(next, from[i]);
            if dot(way, way) <= most * most {
                places[i] = next;
                open.push(i);
            }
        }
    }
    Ok(())
}

fn root(to: &mut [u32], mut i: u32) -> u32 {
    while to[i as usize] != i {
        to[i as usize] = to[to[i as usize] as usize];
        i = to[i as usize];
    }
    i
}

/// Joins corners that were drawn to one place, and drops the triangles between them: they have no side of their own. A
/// corner may also have gone past its neighbour; then a triangle looks back, and its shortest side is joined at the sharper
/// end. Both triangles at a side go together, so a closed surface stays closed. `ways`: where each triangle has to look;
/// `sharp`: the corner lies on an edge of the form; `sizes`: of the cells of the corners, of which `near` is a part.
pub(crate) fn weld(surface: &mut Surface, ways: &mut Vec<Vec3>, sharp: &[bool], sizes: &[f32], near: f32) {
    let long = |surface: &Surface, a: u32, b: u32| {
        let way = sub(surface.places[a as usize], surface.places[b as usize]);
        dot(way, way)
    };
    for round in 0..8 {
        let mut to: Vec<u32> = (0..surface.places.len() as u32).collect();
        let mut any = false;
        for (corners, way) in surface.corners.iter().zip(&*ways) {
            let mut pairs = Vec::new();
            if round == 0 {
                pairs.extend((0..3).map(|k| (corners[k], corners[(k + 1) % 3])).filter(|(a, b)| {
                    let near = near * sizes[*a as usize].min(sizes[*b as usize]);
                    long(surface, *a, *b) < near * near
                }));
            } else {
                let [a, b, c] = corners.map(|i| surface.places[i as usize]);
                let n = cross(sub(b, a), sub(c, a));
                if dot(n, *way) < -0.5 * dot(n, n).sqrt() {
                    let sides = (0..3).map(|k| (corners[k], corners[(k + 1) % 3]));
                    pairs.extend(sides.min_by(|x, y| long(surface, x.0, x.1).total_cmp(&long(surface, y.0, y.1))));
                }
            }
            for (a, b) in pairs {
                let (a, b) = (root(&mut to, a), root(&mut to, b));
                if a != b && surface.cut[a as usize] == surface.cut[b as usize] {
                    let (stays, goes) = if (sharp[b as usize], a) > (sharp[a as usize], b) { (b, a) } else { (a, b) };
                    to[goes as usize] = stays;
                    any = true;
                }
            }
        }
        if !any && round > 0 {
            break;
        }
        for corners in &mut surface.corners {
            *corners = corners.map(|corner| root(&mut to, corner));
        }
        let left = |[a, b, c]: &[u32; 3]| a != b && b != c && c != a;
        let stays: Vec<bool> = surface.corners.iter().map(left).collect();
        let mut one = stays.iter();
        surface.corners.retain(|_| *one.next().expect("one for each"));
        let mut one = stays.iter();
        ways.retain(|_| *one.next().expect("one for each"));
    }
}

pub(crate) fn contour(
    form: &mut dyn Form,
    space: [Vec3; 2],
    cell: f32,
    fine: f32,
    keep: f32,
    tell: &mut dyn FnMut(&str),
) -> Result<Surface, Error> {
    let refused = |code: &str, message: String, next: &str| Err(Error::new(Failure::Refused, code, message, next));
    let [low, high] = space;
    let good = (0..3).all(|i| low[i].is_finite() && high[i].is_finite() && high[i] > low[i]) && cell.is_finite() && cell > 0.0;
    if !good {
        return refused("form.space", format!("a form cannot be baked in the box {low:?} to {high:?} with cells of {cell} m"), "give a box with room and a cell above 0");
    }
    // the box begins beside the grid's planes, so that a flat side of it does not lie in one
    let grid = Grid {
        low: std::array::from_fn(|i| low[i] - 1.37 * cell),
        cell,
        count: std::array::from_fn(|i| ((high[i] - low[i]) / cell).ceil() as i32 + 3),
    };
    let cells = grid.count.map(|n| n as f32).iter().product::<f32>();
    if cells > 1e13 || grid.count.iter().any(|n| *n > 200_000) {
        return refused("form.too_fine", format!("{:?} cells of {cell} m are more than a bake can take", grid.count), "take a larger cell, or a smaller box");
    }
    let near = near(form, &grid)?;
    let half = 0.5 * SIDE as f32 * cell;
    let blocks_near: Vec<Vec3> = near.iter().map(|at| add(grid.place(at.map(|i| i * SIDE)), [half; 3])).collect();
    let mut faint = Vec::new();
    let blocks = blocks(form, &grid, near, &mut faint)?;
    let mut crossings = settle(form, &grid, crossed(&blocks))?;
    // halved some times, so that the places of the large cells are places of the small ones to the last digit
    let parts = 1 << (cell / fine.clamp(1e-9, cell)).log2().round().clamp(0.0, SIDE.ilog2() as f32) as i32;
    let little = Grid { low: grid.low, cell: cell / parts as f32, count: grid.count.map(|n| n * parts) };
    let mut split = if parts > 1 { thin(form, &grid, parts, &crossings)? } else { HashSet::new() };
    if parts > 1 && !faint.is_empty() {
        // Many functions say less than the truth, so it is looked up: is there a surface, and has the grid not met it?
        let mut there: Vec<Vec3> = faint.iter().map(|at| grid.place(*at)).collect();
        onto(form, &mut there, cell, 1.5 * cell, 4)?;
        let said = form.ask(&there)?;
        let met: HashSet<Cell> = crossings.iter().flat_map(|c| Cells { parts: 1, split: HashSet::new() }.around(c.corner, c.axis)).map(|(at, _)| at).collect();
        for (place, said) in there.iter().zip(&said) {
            let at: Cell = std::array::from_fn(|i| ((place[i] - grid.low[i]) / cell).floor() as i32);
            if said.ours && said.distance.abs() < 0.05 * cell && !met.contains(&at) {
                split.extend(blocks_around(at.map(|i| i * parts), parts));
            }
        }
    }
    crossings.iter_mut().for_each(|c| c.corner = c.corner.map(|i| i * parts));
    let grids = Grids { grid: &grid, little: &little, parts, keep };
    if parts > 1 {
        // the first time only to learn where the large cells do not tell an edge
        match joined(form, &grids, crossings.clone(), split.clone(), true, tell)? {
            Built::Blurred(more) => split.extend(more),
            Built::Done(mut surface) => {
                surface.near = blocks_near;
                return Ok(*surface);
            }
        }
    }
    match joined(form, &grids, crossings, split, false, tell)? {
        Built::Blurred(_) => unreachable!("asked only the first time"),
        Built::Done(mut surface) => {
            surface.near = blocks_near;
            Ok(*surface)
        }
    }
}

struct Grids<'a> {
    grid: &'a Grid,
    little: &'a Grid,
    /// How many small cells go along a large one.
    parts: i32,
    /// How far the surface may lie off beside an edge that is not clear before small cells are taken.
    keep: f32,
}

enum Built {
    /// Blocks of small cells that are wanted: the surface bends there within a large cell, and there is no clear edge.
    Blurred(HashSet<Cell>),
    Done(Box<Surface>),
}

/// The surface out of the crossings of the large grid, with small cells in the blocks of `split`.
fn joined(
    form: &mut dyn Form,
    Grids { grid, little, parts, keep }: &Grids,
    mut crossings: Vec<Crossing>,
    mut split: HashSet<Cell>,
    learn: bool,
    tell: &mut dyn FnMut(&str),
) -> Result<Built, Error> {
    let (parts, cell) = (*parts, grid.cell);
    let blocks_small = small(form, little, parts, &mut split)?;
    let cells = Cells { parts, split };
    let large = |c: &Crossing| cells.around(c.corner, c.axis).iter().all(|(_, size)| *size == parts);
    if parts > 1 {
        crossings.retain(large);
        crossings.extend(settle(form, little, crossed(&blocks_small))?);
    }
    if crossings.is_empty() {
        let next = "is it the right thing, moment and box? A form thinner than a cell is not seen";
        return Err(Error::new(Failure::Refused, "form.nothing", "the function has no surface in this box", next));
    }
    if !learn {
        tell(&format!("{} places on the surface, {} blocks of small cells", crossings.len(), blocks_small.len()));
    }

    // the crossings of each cell
    let edges: HashMap<(Cell, usize), u32> = crossings.iter().enumerate().map(|(i, c)| ((c.corner, c.axis), i as u32)).collect();
    let mut of_cells: Vec<(Which, u32)> =
        crossings.par_iter().enumerate().flat_map_iter(|(i, c)| cells.around(c.corner, c.axis).map(|cell| (cell, i as u32))).collect();
    of_cells.par_sort_unstable();
    of_cells.dedup();
    let of_cells: Vec<&[(Which, u32)]> = of_cells.chunk_by(|a, b| a.0 == b.0).collect();
    struct Corner {
        place: Vec3,
        cut: bool,
        smooth: bool,
        normal: Vec3,
    }
    // for each crossing of a cell the corner it belongs to, and the corners
    let made: Vec<(Vec<(u32, u32)>, Vec<Corner>)> = of_cells
        .par_iter()
        .map(|own| {
            let (low, size) = own[0].0;
            let own: Vec<u32> = own.iter().map(|(_, one)| *one).collect();
            let of = pieces(&cells, (low, size), &own, &edges, &crossings);
            let mut names = of.clone();
            names.sort_unstable();
            names.dedup();
            let corners = names.iter().map(|name| {
                let own = own.iter().zip(&of).filter(|(_, of)| *of == name);
                let own: Vec<&Crossing> = own.map(|(one, _)| &crossings[*one as usize]).collect();
                let planes: Vec<(Vec3, Vec3)> = own.iter().map(|c| (c.place, c.normal)).collect();
                let cut = own.iter().any(|c| c.cut);
                let bend = planes.iter().flat_map(|a| planes.iter().map(move |b| dot(a.1, b.1))).fold(1.0, f32::min);
                let normal = unit(planes.iter().fold([0.0; 3], |sum, (_, normal)| add(sum, *normal)));
                let place = meet(&planes, little.place(low), size as f32 * little.cell);
                Corner { place, cut, smooth: !cut && bend > 0.9, normal }
            });
            let corners: Vec<Corner> = corners.collect();
            let name = |of: &usize| names.iter().position(|name| name == of).expect("it is one of them") as u32;
            (own.iter().copied().zip(of.iter().map(name)).collect(), corners)
        })
        .collect();
    let mut first = Vec::with_capacity(made.len());
    let mut surface = Surface { fine: if blocks_small.is_empty() { cell } else { little.cell }, ..Surface::default() };
    let mut smooth = Vec::new();
    let mut normals = Vec::new();
    // the side of the cell each corner lies in
    let mut sizes = Vec::new();
    for ((_, corners), own) in made.iter().zip(&of_cells) {
        first.push(surface.places.len() as u32);
        for corner in corners {
            if corner.smooth {
                smooth.push(surface.places.len());
            }
            surface.places.push(corner.place);
            surface.cut.push(corner.cut);
            normals.push(corner.normal);
            sizes.push(own[0].0.1 as f32 * little.cell);
        }
    }
    // where nothing bends the corner goes onto the surface itself
    let kinds: &[f32] = if blocks_small.is_empty() { &[cell] } else { &[cell, little.cell] };
    for cell in kinds {
        let some: Vec<usize> = smooth.iter().copied().filter(|i| sizes[*i] == *cell).collect();
        let mut places: Vec<Vec3> = some.iter().map(|i| surface.places[*i]).collect();
        onto(form, &mut places, *cell, 0.5 * cell, 2)?;
        for (i, place) in some.iter().zip(places) {
            surface.places[*i] = place;
        }
    }

    let index: HashMap<Which, usize> = of_cells.iter().enumerate().map(|(i, own)| (own[0].0, i)).collect();
    // beside a large cell two of the four corners may be one
    let quads: Vec<[u32; 4]> = crossings
        .par_iter()
        .enumerate()
        .map(|(n, c)| {
            let corner = |cell: Which| {
                let i = index[&cell];
                let own = made[i].0.iter().find(|(one, _)| *one == n as u32);
                first[i] + own.expect("a cell around a crossing has it").1
            };
            let [upper, left, lower, right] = cells.around(c.corner, c.axis).map(corner);
            if c.leaves { [lower, right, upper, left] } else { [lower, left, upper, right] }
        })
        .collect();
    let bent: Vec<usize> = {
        // An edge can also run between corners that each see one side of it only.
        let mut bent = vec![true; surface.places.len()];
        smooth.iter().for_each(|i| bent[*i] = false);
        for q in &quads {
            let far = |a: usize, b: usize| dot(normals[q[a] as usize], normals[q[b] as usize]) < 0.9;
            if far(0, 1) || far(1, 2) || far(2, 3) || far(3, 0) || far(0, 2) || far(1, 3) {
                q.iter().for_each(|i| bent[*i as usize] = true);
            }
        }
        (0..bent.len()).filter(|i| bent[*i] && !surface.cut[*i]).collect()
    };
    let mut sharp = vec![false; surface.places.len()];
    for cell in kinds {
        let some: Vec<usize> = bent.iter().copied().filter(|i| sizes[*i] == *cell).collect();
        let mut places: Vec<Vec3> = some.iter().map(|i| surface.places[*i]).collect();
        let on_edge = sharpen(form, &mut places, *cell)?;
        some.iter().zip(on_edge).for_each(|(i, own)| sharp[*i] = own);
        for (i, place) in some.iter().zip(places) {
            surface.places[*i] = place;
        }
        if learn && *cell == grid.cell {
            let of_corner = |i: usize| of_cells[first.partition_point(|start| *start as usize <= i) - 1][0].0.0;
            let mut blurred = vec![false; surface.places.len()];
            some.iter().for_each(|i| blurred[*i] = !sharp[*i]);
            // many a rounded edge is told well enough: what counts is how far the surface lies off beside it
            let near: Vec<&[u32; 4]> = quads.iter().filter(|q| q.iter().any(|i| blurred[*i as usize])).collect();
            let middle = |q: &&[u32; 4]| scale(q.iter().fold([0.0; 3], |sum, i| add(sum, surface.places[*i as usize])), 0.25);
            let said = form.ask(&near.iter().map(middle).collect::<Vec<_>>())?;
            let off = near.iter().zip(&said).filter(|(_, said)| said.distance.abs() > *keep);
            let off = off.flat_map(|(q, _)| q.iter().map(|i| *i as usize)).filter(|i| blurred[*i]).map(of_corner);
            let more: HashSet<Cell> = off.flat_map(|low| blocks_around(low, parts)).collect();
            if !more.is_empty() {
                return Ok(Built::Blurred(more));
            }
        }
    }
    // of the two ways to fold a quad the one whose middle lies nearer to the surface
    let middle = |a: u32, b: u32| scale(add(surface.places[a as usize], surface.places[b as usize]), 0.5);
    let middles: Vec<Vec3> = quads.iter().flat_map(|q| [middle(q[0], q[2]), middle(q[1], q[3])]).collect();
    let said = form.ask(&middles)?;
    for ((q, crossing), said) in quads.iter().zip(&crossings).zip(said.chunks(2)) {
        let [one, other] = [said[0], said[1]].map(|said| said.distance.abs());
        let long = |a: u32, b: u32| {
            let way = sub(surface.places[a as usize], surface.places[b as usize]);
            dot(way, way)
        };
        let near = (one - other).abs() < 1e-3 * cell;
        let by_first = if near { long(q[0], q[2]) <= long(q[1], q[3]) } else { one < other };
        let [a, b, c, d] = *q;
        // and never one that folds back
        let faces = |a: u32, b: u32, d: u32| {
            let [a, b, d] = [a, b, d].map(|i| surface.places[i as usize]);
            let n = cross(sub(b, a), sub(d, a));
            crossing.cut || dot(n, crossing.normal) >= -0.5 * dot(n, n).sqrt()
        };
        let (first, second) = (faces(a, b, c) && faces(a, c, d), faces(a, b, d) && faces(b, c, d));
        let by_first = if first == second { by_first } else { first };
        surface.corners.extend(if by_first { [[a, b, c], [a, c, d]] } else { [[a, b, d], [b, c, d]] });
    }
    let mut ways: Vec<Vec3> = crossings.iter().flat_map(|c| [if c.cut { [0.0; 3] } else { c.normal }; 2]).collect();
    weld(&mut surface, &mut ways, &sharp, &sizes, 0.05);
    surface.found = crossings.iter().filter(|c| !c.cut).map(|c| c.place).collect();
    Ok(Built::Done(Box::new(surface)))
}
