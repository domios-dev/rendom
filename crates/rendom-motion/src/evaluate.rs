//! The plain, slow way through a graph, on the processor, and the rows that have landed.

use crate::operator::{Finished, Graph, Node, Operator};
use crate::simulate::{self, Places, Stored, not_baked};
use crate::{arrival, attract, drift, follow, motions, noise, puff, shatter, sway};
use rendom_core::attribute::{Kind, Table};
use rendom_core::math::{Turn, UPRIGHT, Vec3};
use rendom_core::{
    Error, Failure, Name, ObjectId, PieceNow, PieceRest, PointNow, PointRest, Strikes, Tick,
};
use std::collections::BTreeMap;
use std::sync::Arc;

/// The operators of the engine. A film adds its own to this list.
pub fn engine_operators() -> Vec<Operator> {
    vec![
        arrival::operator(),
        motions::slide_operator(),
        motions::hang_operator(),
        motions::strike_operator(),
        motions::stop_operator(),
        motions::fall_operator(),
        motions::swap_operator(),
        motions::grow_operator(),
        noise::operator(),
        follow::operator(),
        attract::operator(),
        shatter::operator(),
        simulate::operator(),
        drift::operator(),
        puff::operator(),
        sway::operator(),
    ]
}

/// The same list, made once in a program: whoever asks for places in each sample must not make it each time.
pub fn known_operators() -> &'static [Operator] {
    static ALL: std::sync::LazyLock<Vec<Operator>> = std::sync::LazyLock::new(engine_operators);
    &ALL
}

/// The plain version of an operator of the engine. `None`: a film's own, which only the card can
/// calculate.
fn step<'a>(node: &Node, table: &'a Table, strikes: &Strikes) -> Result<Option<Step<'a>>, Error> {
    let operator = known_operators()
        .iter()
        .find(|operator| operator.name == node.operator);
    let Some(operator) = operator else {
        return Ok(None);
    };
    let needs = Needs {
        name: node.name.clone(),
        inputs: node.inputs.len(),
        table,
        set: operator.finish(node, strikes)?,
    };
    match operator.name.as_str() {
        "arrival" => arrival::step(&needs),
        "slide" => motions::slide(&needs),
        "hang" => motions::hang(&needs),
        "strike" => motions::strike(&needs),
        "stop" => motions::stop(&needs),
        "fall" => motions::fall(&needs),
        "swap" => motions::swap(&needs),
        "grow" => motions::grow(&needs),
        "noise" => noise::step(&needs),
        "shatter" => shatter::step(&needs),
        // `None`: they ask the film's own field, which only the card knows
        "follow" => return Ok(follow::step(&needs)),
        "attract" => return attract::step(&needs),
        simulate::SIMULATE => simulate::step(&needs),
        "drift" => drift::step(&needs),
        "puff" => puff::step(&needs),
        sway::NAME => sway::step(&needs),
        other => unreachable!("{other} has no plain version"),
    }
    .map(Some)
}

/// What a node gives its operator: finished parameters and columns of the table.
pub(crate) struct Needs<'a> {
    name: Name,
    pub inputs: usize,
    pub table: &'a Table,
    set: BTreeMap<Name, Finished>,
}

macro_rules! column {
    ($name:ident, $type:ty, $kind:ident) => {
        pub fn $name(&self, name: &str) -> Result<&'a [$type], Error> {
            self.table.$name(name).ok_or_else(|| {
                let text = format!("\"{}\" needs \"{name}\" as {:?}", self.name, Kind::$kind);
                Error::new(
                    Failure::Refused,
                    "operator.missing_attribute",
                    text,
                    "add the column to the table of the object",
                )
            })
        }
    };
}

impl<'a> Needs<'a> {
    column!(vec3s, Vec3, Vec3);
    column!(i32s, i32, I32);
    column!(u32s, u32, U32);
    column!(f32s, f32, F32);
    column!(turns, Turn, Turn);

    /// The column `arrive`. Whoever counts the landed pieces relies on its order, so another one
    /// is refused.
    pub fn arrive(&self) -> Result<&'a [i32], Error> {
        let arrive = self.i32s("arrive")?;
        if arrive.is_sorted() {
            return Ok(arrive);
        }
        Err(Error::new(
            Failure::Refused,
            "attribute.order",
            format!("\"{}\": the pieces are not sorted by \"arrive\"", self.name),
            "sort the rows by arrive, then by id",
        ))
    }

    /// The attribute `reach` that every operator may read, see [`crate::operator::GIVEN`].
    pub fn reach(&self) -> impl Fn(usize, &PieceNow) -> f32 + Send + Sync + use<'a> {
        let own = self.table.f32s("reach");
        let points = self.table.is_points();
        move |row, now| match own {
            Some(own) => own[row],
            None if points => now.size[0],
            None => 0.5 * crate::field::length(now.size),
        }
    }

    fn get(&self, name: &str) -> Finished {
        self.set[&Name::new(name).expect("a valid name")]
    }
    pub fn tick(&self, name: &str) -> i32 {
        match self.get(name) {
            Finished::Tick(tick) => tick,
            other => unreachable!("{name} is {other:?}"),
        }
    }
    pub fn number(&self, name: &str) -> f32 {
        match self.get(name) {
            Finished::Number(number) => number,
            other => unreachable!("{name} is {other:?}"),
        }
    }
    pub fn vector(&self, name: &str) -> Vec3 {
        match self.get(name) {
            Finished::Vector(vector) => vector,
            other => unreachable!("{name} is {other:?}"),
        }
    }
}

type Move<'a> = dyn Fn(usize, &PieceRest, PieceNow, i32) -> PieceNow + Send + Sync + 'a;
/// The last argument gives what comes in at another tick.
type Walk<'a> =
    dyn Fn(usize, &PieceRest, PieceNow, i32, &dyn Fn(i32) -> PieceNow) -> PieceNow + Send + Sync + 'a;

enum Go<'a> {
    Move(Box<Move<'a>>),
    Walk(Box<Walk<'a>>),
}

/// One operator, ready to be asked.
pub(crate) struct Step<'a> {
    window: Window<'a>,
    go: Go<'a>,
}

impl<'a> Step<'a> {
    pub fn new(
        window: Window<'a>,
        go: impl Fn(usize, &PieceRest, PieceNow, i32) -> PieceNow + Send + Sync + 'a,
    ) -> Self {
        Self {
            window,
            go: Go::Move(Box::new(go)),
        }
    }

    /// An operator that also asks what the nodes before it gave at earlier ticks.
    pub fn walking(
        window: Window<'a>,
        go: impl Fn(usize, &PieceRest, PieceNow, i32, &dyn Fn(i32) -> PieceNow) -> PieceNow
        + Send
        + Sync
        + 'a,
    ) -> Self {
        Self {
            window,
            go: Go::Walk(Box::new(go)),
        }
    }
}

/// What a step does to a piece while a shutter is open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Does {
    /// What it gives does not depend on the time yet.
    Waits = 1,
    /// What it gives may depend on the tick and on every moment among its parameters.
    Moves = 2,
    /// What it gives does not depend on the time any more.
    Lies = 3,
}

/// When an operator does something to a piece. Without a word it always does.
pub(crate) struct Window<'a> {
    /// The first tick at which it may change what it takes.
    pub from: Ticks<'a>,
    /// From here on it changes nothing any more.
    pub until: Ticks<'a>,
    /// From here on the piece is at rest, whatever came in.
    pub rest: Ticks<'a>,
    /// Up to here, this tick included, what it gives depends neither on the tick nor on a moment among its parameters:
    /// the piece waits. It must hold on the card to the bit. Without a word there is no such time, which is always safe.
    pub waits: Ticks<'a>,
    /// Up to here, this tick included, a point is not there, whatever came in: its radius is 0. It must hold on the card
    /// to the bit. Without a word there is no such time.
    pub hidden: Ticks<'a>,
    /// The same from here on, for a piece that comes in at rest: it lies where it has fallen.
    pub done: Ticks<'a>,
    /// It asks the steps before it at other ticks than the one at hand. **Whoever does so must say it**: then all of
    /// them count for a frame as long as this one does something, also those that have come to rest by now.
    pub looks_back: bool,
}

impl Default for Window<'_> {
    fn default() -> Self {
        Self {
            from: Ticks::at(i64::MIN),
            until: Ticks::at(i64::MAX),
            rest: Ticks::at(i64::MAX),
            waits: Ticks::at(i64::MIN),
            hidden: Ticks::at(i64::MIN),
            done: Ticks::at(i64::MAX),
            looks_back: false,
        }
    }
}

/// One tick for each row.
pub(crate) enum Ticks<'a> {
    /// The same for all.
    One(i64),
    /// A column, sorted or not, and a tick added to it.
    Column(&'a [i32], i64, bool),
    /// Made for this. `i64::MAX` is never.
    Own(Vec<i64>),
}

impl<'a> Ticks<'a> {
    /// The same for all.
    pub fn at(tick: i64) -> Self {
        Self::One(tick)
    }
    /// A column and a tick added to it.
    pub fn column(column: &'a [i32], plus: i64, sorted: bool) -> Self {
        Self::Column(column, plus, sorted)
    }

    fn of(&self, row: usize) -> i64 {
        match self {
            Self::One(tick) => *tick,
            Self::Column(column, plus, _) => i64::from(column[row]) + plus,
            Self::Own(column) => column[row],
        }
    }

    /// The end of the rows from `first` on that all are good. `good` splits time in two halves.
    fn run(&self, first: usize, rows: usize, good: impl Fn(i64) -> bool) -> usize {
        let end = |bad: Option<usize>| bad.map_or(rows, |n| first + n);
        match self {
            Self::One(tick) if good(*tick) => rows,
            Self::One(_) => first,
            Self::Column(column, plus, sorted) => {
                let good = |tick: &i32| good(i64::from(*tick) + plus);
                let column = &column[first..];
                match column.first() {
                    Some(tick) if !good(tick) => first,
                    Some(_) if *sorted => first + column.partition_point(good),
                    _ => end(column.iter().position(|tick| !good(tick))),
                }
            }
            Self::Own(column) => end(column[first..].iter().position(|tick| !good(*tick))),
        }
    }
}

/// A graph with all times looked up, for one table. It holds no state: each moment is asked
/// for by itself.
pub struct Motion<'a> {
    rows: usize,
    births: Option<&'a [i32]>,
    /// From the resting piece to the result, with the name of the operator.
    steps: Vec<(Name, Option<Step<'a>>)>,
    /// The last tick before a simulation takes over.
    simulated: Option<i64>,
    stored: Option<&'a dyn Stored>,
}

impl<'a> Motion<'a> {
    /// Looks up strikes and columns. An operator of the film is taken along: it has no plain
    /// version, and a piece it moves counts as never landed.
    pub fn new(table: &'a Table, graph: &Graph, strikes: &Strikes) -> Result<Self, Error> {
        let steps = graph.chain()?.into_iter().map(|node| {
            let step = step(node, table, strikes)?;
            Ok((node.operator.clone(), step))
        });
        Ok(Self {
            rows: table.rows(),
            births: table.i32s("birth"),
            steps: steps.collect::<Result<_, Error>>()?,
            simulated: simulate::fall(graph, strikes)?.map(|fall| fall.at.0),
            stored: None,
        })
    }

    /// Hands in the stored places of a simulation.
    pub fn with_stored(mut self, stored: Option<&'a dyn Stored>) -> Self {
        self.stored = stored;
        self
    }

    /// The stored places, if the pieces are simulated at this tick.
    fn places(&self, tick: i64) -> Result<Option<Arc<Places>>, Error> {
        if self.simulated.is_none_or(|at| tick <= at) {
            return Ok(None);
        }
        let stored = self.stored.ok_or_else(|| not_baked(tick))?;
        let places = stored.places(Tick(tick))?;
        if places.place.len() != self.rows || places.turn.len() != self.rows {
            return Err(Error::new(
                Failure::Engine,
                "operator.stored_rows",
                format!("{} stored places for {} pieces", places.place.len(), self.rows),
                "rendom bake --scene scene.json",
            ));
        }
        Ok(Some(places))
    }

    /// How many rows from the top of the table are exactly at rest at every tick from `open` to
    /// `close`, both included. For a frame: first and last moment of its shutter.
    pub fn landed(&self, open: Tick, close: Tick) -> usize {
        let born = self.births.map_or(self.rows, |births| {
            Ticks::column(births, 0, false).run(0, self.rows, |birth| birth <= open.0)
        });
        self.resting_rows(&self.steps, 0, open.0, close.0).min(born)
    }

    /// What each step does to a row at every tick from `open` to `last`, both included, in the order of the steps after
    /// the last one that leaves it at rest; steps that change nothing are left out. Empty: it is exactly at rest, or not
    /// there yet. It follows from whole numbers alone, so it says the same as the card.
    pub(crate) fn doing(
        &self,
        row: usize,
        open: i64,
        last: i64,
        mut tell: impl FnMut(usize, Does),
    ) {
        if self
            .births
            .is_some_and(|births| i64::from(births[row]) > last)
        {
            return;
        }
        let ends = |(_, step): &(Name, Option<Step>)| {
            step.as_ref()
                .is_some_and(|step| step.window.rest.of(row) <= open)
        };
        let from = self.steps.iter().rposition(ends).map_or(0, |at| at + 1);
        // up to the last step that looks back and does something, nothing may be left out
        let looks = |(_, step): &(Name, Option<Step>)| {
            step.as_ref().is_some_and(|Step { window, .. }| {
                let idle = window.from.of(row) > last || window.until.of(row) <= open;
                window.looks_back && !idle
            })
        };
        let back = self.steps.iter().skip(from).rposition(looks);
        let from = back.map_or(from, |back| {
            let next = from + back + 1;
            (0..next).for_each(|at| tell(at, Does::Moves));
            next
        });
        let mut rests = back.is_none();
        for (at, (_, step)) in self.steps.iter().enumerate().skip(from) {
            let does = match step {
                None => Does::Moves,
                Some(Step { window, .. }) => {
                    if window.from.of(row) > last || window.until.of(row) <= open {
                        continue;
                    }
                    if window.waits.of(row) >= last {
                        Does::Waits
                    } else if rests && window.done.of(row) <= open {
                        Does::Lies
                    } else {
                        Does::Moves
                    }
                }
            };
            rests = false;
            tell(at, does);
        }
    }

    /// The tick up to which no point of the table is there, whatever the table holds: a step says so, and none after it
    /// writes a radius. `None`: nobody can tell.
    pub fn hidden(&self) -> Option<i64> {
        let engine = known_operators();
        let sizes = |name: &Name| {
            let own = engine.iter().find(|operator| operator.name == *name);
            own.is_none_or(|own| own.writes.iter().any(|port| port.name.as_str() == "radius"))
        };
        let last = self.steps.iter().rposition(|(name, _)| sizes(name))?;
        let step = self.steps[last].1.as_ref()?;
        let first = (0..self.rows).map(|row| step.window.hidden.of(row)).min()?;
        (first > i64::MIN).then_some(first)
    }

    /// Number of steps.
    pub(crate) fn steps(&self) -> usize {
        self.steps.len()
    }

    /// Number of rows.
    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    /// How many rows from the top of the table look the same at every tick from `open` to `close`: they have landed,
    /// and no operator writes a value of the film for them, such as a heat that goes on cooling. **Whoever keeps light
    /// or a picture because things rest asks this**; [`Motion::landed`] speaks of places alone. `film` are the
    /// operators of the film.
    pub fn still(&self, film: &[Operator], open: Tick, close: Tick) -> usize {
        let writes = |name: &Name| {
            let own = film.iter().find(|operator| operator.name == *name);
            own.is_some_and(Operator::writes_values) || name.as_str() == sway::NAME
        };
        match self.steps.iter().any(|(name, _)| writes(name)) {
            true => 0,
            false => self.landed(open, close),
        }
    }

    /// Pieces that are exactly the same at all of these ticks, or `None` when one of them is not, or when only the
    /// card could tell. `rest` holds the pieces of the table, `rows` says which are asked for. It looks at each tick
    /// that is drawn, so it is a proof and no guess. A piece that is not there has no place: all its numbers are 0.
    pub fn standing(
        &self,
        rest: &[PieceRest],
        rows: std::ops::Range<usize>,
        ticks: &[Tick],
    ) -> Option<Vec<PieceNow>> {
        if rows.is_empty() {
            return Some(Vec::new());
        }
        // what sways moves, though its place does not
        if self.steps.iter().any(|(name, step)| step.is_none() || name.as_str() == sway::NAME) {
            return None;
        }
        let ticks: Vec<(i32, Option<Arc<Places>>)> = ticks
            .iter()
            .map(|tick| Some((small(*tick).ok()?, self.places(tick.0).ok()?)))
            .collect::<Option<_>>()?;
        let at = |row: usize, (tick, places): &(i32, Option<Arc<Places>>)| {
            let now = self.piece(&rest[row], row, *tick, places.as_deref());
            match now.size.iter().all(|size| *size > 0.0) {
                true => now,
                false => bytemuck::Zeroable::zeroed(),
            }
        };
        rows.map(|row| {
            let (first, others) = ticks.split_first()?;
            let first = at(row, first);
            let same = |tick: &(i32, Option<Arc<Places>>)| {
                bytemuck::bytes_of(&at(row, tick)) == bytemuck::bytes_of(&first)
            };
            others.iter().all(same).then_some(first)
        })
        .collect()
    }

    /// All pieces at a tick, in the order of the table. `rest` holds the pieces of the table.
    pub fn pieces(&self, rest: &[PieceRest], tick: Tick) -> Result<Vec<PieceNow>, Error> {
        self.all_have_a_plain_version()?;
        let places = self.places(tick.0)?;
        let tick = small(tick)?;
        let rows = rest.iter().enumerate();
        Ok(rows
            .map(|(row, rest)| self.piece(rest, row, tick, places.as_deref()))
            .collect())
    }

    /// The end of the rows from `first` on that rest after these steps.
    fn resting_rows(
        &self,
        steps: &[(Name, Option<Step>)],
        first: usize,
        open: i64,
        close: i64,
    ) -> usize {
        let Some(((_, step), before)) = steps.split_last() else {
            return self.rows;
        };
        let Some(Step { window, .. }) = step else {
            return first;
        };
        let mut row = first;
        while row < self.rows {
            let landed = window.rest.run(row, self.rows, |rest| rest <= open);
            if landed > row {
                row = landed;
                continue;
            }
            let untouched = window
                .from
                .run(row, self.rows, |from| from > close)
                .max(window.until.run(row, self.rows, |until| until <= open));
            if untouched == row {
                return row;
            }
            let resting = self.resting_rows(before, row, open, close);
            if resting < untouched {
                return resting;
            }
            row = untouched;
        }
        row
    }

    /// One piece at a tick.
    fn piece(&self, rest: &PieceRest, row: usize, tick: i32, places: Option<&Places>) -> PieceNow {
        let still = rest.resting(row as u32);
        let mut now = through(&self.steps, row, rest, tick);
        if let Some(places) = places {
            (now.place, now.turn) = (places.place[row], places.turn[row]);
        }
        if tick < rest.birth {
            now.size = [0.0; 3];
        }
        let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
        let at_rest = same(&now.place, &still.place)
            && same(&now.turn, &still.turn)
            && same(&now.size, &still.size);
        now.at_rest = at_rest.into();
        now
    }

    fn all_have_a_plain_version(&self) -> Result<(), Error> {
        let missing = self.steps.iter().find(|(_, step)| step.is_none());
        missing.map_or(Ok(()), |(operator, _)| {
            Err(Error::new(
                Failure::Engine,
                "operator.no_cpu_version",
                format!("no processor version of the operator \"{operator}\""),
                "use operators of the engine only, or draw this object on the card",
            ))
        })
    }
}

/// What these steps, one after the other, make of a resting piece.
fn through(
    steps: &[(Name, Option<Step>)],
    row: usize,
    rest: &PieceRest,
    tick: i32,
) -> PieceNow {
    let mut now = rest.resting(row as u32);
    for (i, (_, step)) in steps.iter().enumerate() {
        now = match step.as_ref().map(|step| &step.go) {
            None => now,
            Some(Go::Move(go)) => go(row, rest, now, tick),
            Some(Go::Walk(go)) => {
                go(row, rest, now, tick, &|tick| through(&steps[..i], row, rest, tick))
            }
        };
    }
    now
}

/// All pieces of an object at a tick, in the order of the table. A pure function: no other
/// tick is needed. Pieces that are simulated at this tick are refused: [`stored_pieces_at`].
pub fn pieces_at(
    table: &Table,
    object: ObjectId,
    graph: &Graph,
    strikes: &Strikes,
    tick: Tick,
) -> Result<Vec<PieceNow>, Error> {
    stored_pieces_at(table, object, graph, strikes, tick, None)
}

/// The same with the stored places of a simulation.
pub fn stored_pieces_at(
    table: &Table,
    object: ObjectId,
    graph: &Graph,
    strikes: &Strikes,
    tick: Tick,
    stored: Option<&dyn Stored>,
) -> Result<Vec<PieceNow>, Error> {
    let rest = table.pieces(object)?;
    checked(table, graph, strikes)?
        .with_stored(stored)
        .pieces(&rest, tick)
}

/// All points of an object at a tick, the same way.
pub fn points_at(
    table: &Table,
    object: ObjectId,
    graph: &Graph,
    strikes: &Strikes,
    tick: Tick,
) -> Result<Vec<PointNow>, Error> {
    let points = table.points(object)?;
    let motion = checked(table, graph, strikes)?;
    let tick = small(tick)?;
    let rows = points.iter().enumerate();
    Ok(rows
        .map(|(row, point)| {
            let now = motion.piece(&as_piece(point), row, tick, None);
            PointNow {
                place: now.place,
                radius: now.size[0],
            }
        })
        .collect())
}

/// Operators that fit points change only the place and the radius, so a point can go the way of a piece whose
/// size is its radius.
fn as_piece(point: &PointRest) -> PieceRest {
    PieceRest {
        rest_place: point.rest_place,
        id: point.id,
        rest_turn: UPRIGHT,
        full_size: [point.radius; 3],
        object: point.object,
        anchor_place: [0.0; 3],
        seed: point.seed,
        anchor_turn: UPRIGHT,
        pattern_offset: [0.0; 3],
        group: point.group,
        colour: point.colour,
        birth: point.birth,
    }
}

fn checked<'a>(table: &'a Table, graph: &Graph, strikes: &Strikes) -> Result<Motion<'a>, Error> {
    let engine = known_operators();
    let known = |node: &Node| engine.iter().any(|operator| operator.name == node.operator);
    if graph.nodes.iter().all(known)
        && let Some(error) = Error::all(graph.check(engine, table))
    {
        return Err(error);
    }
    let motion = Motion::new(table, graph, strikes)?;
    motion.all_have_a_plain_version()?;
    Ok(motion)
}

/// How many rows from the top of the table stand still at rest from `open` on, for the whole
/// remaining film. A piece that falls later does not count; ask [`Motion::landed`] with the end
/// of the shutter to count it until then. It follows from film time alone.
pub fn landed_rows(
    table: &Table,
    graph: &Graph,
    strikes: &Strikes,
    open: Tick,
) -> Result<usize, Error> {
    small(open)?;
    Ok(Motion::new(table, graph, strikes)?.landed(open, Tick(i64::from(i32::MAX))))
}

/// Ticks on the card have 32 bits, enough for twelve hours.
pub(crate) fn small(tick: Tick) -> Result<i32, Error> {
    i32::try_from(tick.0).map_err(|_| {
        Error::new(
            Failure::Refused,
            "clock.outside",
            format!("tick {} is more than twelve hours from the start", tick.0),
            "rendom clock show",
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_step_that_looks_back_makes_all_before_it_count() {
        let step = |from: i64, rest: i64, looks_back: bool| {
            let window = Window {
                from: Ticks::at(from),
                rest: Ticks::at(rest),
                looks_back,
                ..Window::default()
            };
            let name = Name::new("any").unwrap();
            (name, Some(Step::new(window, |_, _, now, _| now)))
        };
        let doing = |looks_back: bool, open: i64| {
            // a flight that ends at 100, a sway that begins at 50 and never ends, a stop at 900
            let steps = vec![
                step(0, 100, false),
                step(50, i64::MAX, looks_back),
                step(900, 900, false),
            ];
            let motion = Motion {
                rows: 1,
                births: None,
                steps,
                simulated: None,
                stored: None,
            };
            let mut all = Vec::new();
            motion.doing(0, open, open + 10, |at, does| all.push((at, does)));
            all
        };
        let both = vec![(0, Does::Moves), (1, Does::Moves)];
        assert_eq!(doing(false, 200), [(1, Does::Moves)]);
        assert_eq!(doing(true, 200), both);
        // before it begins it asks nobody, and after the stop nobody asks it
        assert_eq!(doing(true, 10), [(0, Does::Moves)]);
        assert_eq!(doing(true, 900), []);
    }
}
