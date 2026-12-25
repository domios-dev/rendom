//! What the pieces of an object use of their motion while a shutter is open, for the identity of a frame.
//!
//! It compares no places: two different motions may round to the same place here and not on the card. It says which
//! steps do something to which rows, from whole ticks, and gives the values those steps are calculated from.

use crate::evaluate::{Does, Motion, engine_operators};
use crate::operator::{Finished, Graph, Node, Operator, ParameterKind};
use rendom_core::attribute::{
    Column, PIECE_MOVING, PIECE_STATIC, POINT_MOVING, POINT_STATIC, Table,
};
use rendom_core::{Digest, Error, Strikes, Tick};
use std::collections::BTreeSet;

/// The motion of one object, taken apart into what a frame may use of it.
pub struct Uses<'a> {
    motion: Motion<'a>,
    steps: Vec<StepUse>,
    /// An operator writes a value of its own, which no rest takes back: then nothing ever counts as standing.
    writes_values: bool,
    /// The step whose places are stored, and the tick from which they stand still.
    stored: Option<(usize, i64)>,
}

struct StepUse {
    /// The operator and its parameters without moments.
    still: Digest,
    /// Its moments as finished ticks.
    moments: Vec<u8>,
    /// For each row a digest of the columns it reads, of this row and all after it.
    rows: Vec<Digest>,
}

impl<'a> Uses<'a> {
    /// `films` are the operators of the film.
    pub fn new(
        table: &'a Table,
        graph: &Graph,
        films: &[Operator],
        strikes: &Strikes,
    ) -> Result<Self, Error> {
        let engine = engine_operators();
        let mut writes_values = false;
        let steps = graph.chain()?.into_iter().map(|node| {
            let theirs = films.iter().find(|o| o.name == node.operator);
            let operator = engine.iter().find(|o| o.name == node.operator).or(theirs);
            let Some(operator) = operator else {
                return Ok(unknown(node, table, strikes));
            };
            writes_values |= operator.writes_values();
            StepUse::new(node, operator, theirs.is_some(), table, strikes)
        });
        let steps = steps.collect::<Result<_, Error>>()?;
        Ok(Self {
            motion: Motion::new(table, graph, strikes)?,
            steps,
            writes_values,
            stored: None,
        })
    }

    /// The stored places of a simulation stand still from this tick on: then its moments do not count any more.
    pub fn stored_until(mut self, end: Option<Tick>) -> Self {
        // it is always the last step
        let last = self.steps.len().checked_sub(1);
        self.stored = last.zip(end.map(|end| end.0));
        self
    }

    /// The motion itself.
    pub fn motion(&self) -> &Motion<'a> {
        &self.motion
    }

    /// Everything that decides where the rows are at the ticks from `open` to `last`, both included. Two answers are the
    /// same only when every row stands or moves alike; rows that rest or are not there yet add nothing.
    pub fn tell(&self, open: Tick, last: Tick, into: &mut Vec<u8>) {
        let mut first = vec![None; self.steps.len()];
        let mut moves = vec![false; self.steps.len()];
        // equal rows side by side are written once, with their number
        let (mut before, mut now, mut count) = (Vec::new(), Vec::new(), 0_u32);
        let mut write = |row: &[u8], count: u32| {
            into.extend(count.to_le_bytes());
            into.extend((row.len() as u32).to_le_bytes());
            into.extend(row);
        };
        for row in 0..self.motion.rows() {
            now.clear();
            let mut tell = |at: usize, does: Does| {
                let lies = self
                    .stored
                    .is_some_and(|(step, end)| step == at && end <= open.0);
                let does = if lies { Does::Lies } else { does };
                first[at].get_or_insert(row);
                moves[at] |= does == Does::Moves;
                now.extend((at as u32).to_le_bytes());
                now.push(does as u8);
            };
            if self.writes_values {
                (0..self.motion.steps()).for_each(|at| tell(at, Does::Moves));
            } else {
                self.motion.doing(row, open.0, last.0, tell);
            }
            if now != before {
                write(&before, count);
                std::mem::swap(&mut before, &mut now);
                count = 0;
            }
            count += 1;
        }
        write(&before, count);
        for ((step, first), moves) in self.steps.iter().zip(first).zip(moves) {
            let Some(row) = first else {
                into.push(0);
                continue;
            };
            into.push(1 + u8::from(moves));
            into.extend(step.still.0);
            into.extend(step.rows[row].0);
            if moves {
                into.extend((step.moments.len() as u32).to_le_bytes());
                into.extend(&step.moments);
            }
        }
    }
}

impl StepUse {
    fn new(
        node: &Node,
        operator: &Operator,
        films: bool,
        table: &Table,
        strikes: &Strikes,
    ) -> Result<Self, Error> {
        let (mut still, mut moments) = (Vec::new(), Vec::new());
        for (name, value) in operator.finish(node, strikes)? {
            let into = match operator.parameters[&name] {
                ParameterKind::Time => &mut moments,
                _ => &mut still,
            };
            into.extend(name.as_str().as_bytes());
            into.push(b'=');
            match value {
                Finished::Number(x) => into.extend(x.to_bits().to_le_bytes()),
                Finished::Vector(v) => {
                    into.extend(v.iter().flat_map(|x| x.to_bits().to_le_bytes()))
                }
                Finished::Tick(tick) => into.extend(tick.to_le_bytes()),
            }
        }
        // that of the engine is named by the engine; what a film says about its own to people does not count
        let declared = films.then(|| Operator {
            about: String::new(),
            knobs: Vec::new(),
            ..operator.clone()
        });
        let ports = operator.reads.iter().chain(&operator.writes);
        let columns: BTreeSet<&str> = ports.map(|port| port.name.as_str()).collect();
        let columns = columns.into_iter().filter(|name| !in_record(name));
        Ok(Self {
            still: Digest::of_parts([
                ("operator", node.operator.as_str().as_bytes()),
                ("declared", format!("{declared:?}").as_bytes()),
                ("inputs", &(node.inputs.len() as u64).to_le_bytes()),
                ("set", &still),
            ]),
            moments,
            rows: rows_and_after(table, columns),
        })
    }
}

/// An operator nobody knows. The renderer refuses it; until then everything about it counts.
fn unknown(node: &Node, table: &Table, strikes: &Strikes) -> StepUse {
    let columns = table.columns.keys().map(|name| name.as_str());
    StepUse {
        still: Digest::of(format!("{node:?} {strikes:?}").as_bytes()),
        moments: Vec::new(),
        rows: rows_and_after(table, columns),
    }
}

/// Is it part of the packed records, which count for themselves?
fn in_record(name: &str) -> bool {
    let mut known = [PIECE_STATIC, PIECE_MOVING, POINT_STATIC, POINT_MOVING]
        .into_iter()
        .flatten();
    name != "arrive" && known.any(|(known, _)| *known == name)
}

fn rows_and_after<'a>(table: &Table, names: impl Iterator<Item = &'a str>) -> Vec<Digest> {
    let columns: Vec<(&str, &Column)> = names
        .filter_map(|name| Some((name, table.column(name)?)))
        .collect();
    let count = table.rows();
    let mut heads = Vec::new();
    for (name, column) in &columns {
        heads.extend(name.as_bytes());
        heads.push(b';');
        heads.extend((column.bytes().len() as u64).to_le_bytes());
    }
    let mut after = Digest::of(&heads);
    let mut all = vec![after; count];
    let mut bytes = Vec::new();
    for row in (0..count).rev() {
        bytes.clear();
        bytes.extend(after.0);
        for (_, column) in &columns {
            let one = column.bytes().len() / count;
            bytes.extend(&column.bytes()[row * one..(row + 1) * one]);
        }
        after = Digest::of(&bytes);
        all[row] = after;
    }
    all
}
