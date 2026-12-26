//! Large tables of constants leave the program and lie in a buffer.
//!
//! Slang makes a variable of a `static const` array that is read by an index, and fills it before the read. The card
//! then writes the whole table again for each number that is taken from it, for every thread: a table of 42 kB made a
//! reading over a hundred times slower than the same numbers in a buffer. Here the same bits go into a buffer that the
//! kernel brings along, and the shader reads them there. Whoever wrote the shader sees nothing of it.
use crate::{Layout, ParamKind};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Tables from this size on, in bytes. A buffer is faster from 64 bytes on, but the driver knows the numbers of a table in
/// the program and may round what is made of them another way: a film's row of 230 floats, blended with `lerp`, changed
/// the last bit of five pixels. Small ones cost little, so they keep the program they had.
const LARGE: usize = 1024;

const NAMES: std::ops::RangeInclusive<u32> = 5..=6;
const EXTENDED: u32 = 12;
const ENTRY_POINT: u32 = 15;
const TYPES: std::ops::RangeInclusive<u32> = 19..=39;
const TYPE_INT: u32 = 21;
const TYPE_FLOAT: u32 = 22;
const TYPE_VECTOR: u32 = 23;
const TYPE_ARRAY: u32 = 28;
const TYPE_STRUCT: u32 = 30;
const TYPE_POINTER: u32 = 32;
const CONSTANT: u32 = 43;
const CONSTANT_COMPOSITE: u32 = 44;
const CONSTANT_NULL: u32 = 46;
const FUNCTION: u32 = 54;
const VARIABLE: u32 = 59;
const LOAD: u32 = 61;
const STORE: u32 = 62;
const CHAINS: std::ops::RangeInclusive<u32> = 65..=66; // the second one promises to stay inside
const DECORATE: u32 = 71;
const MEMBER_DECORATE: u32 = 72;
const EXTRACT: std::ops::RangeInclusive<u32> = 81..=82;
const COPY_LOGICAL: u32 = 400;
const IN_FUNCTION: u32 = 7;
const IN_STORAGE: u32 = 12;

/// The tables of a shader, and where it reads them.
#[derive(Debug, PartialEq, Eq)]
pub struct Tables {
    pub set: u32,
    pub binding: u32,
    pub words: Vec<u32>,
}

/// The program that reads its large tables from a buffer. None if it has none, or uses them in a way that is not known
/// here: then it stays as it is.
pub(crate) fn tables_to_buffer(words: &[u32], layout: &Layout) -> Option<(Vec<u32>, Tables)> {
    let module = Module::read(words)?;
    let tables = module.tables();
    if tables.is_empty() {
        return None;
    }
    let bound = |kind| !matches!(kind, ParamKind::Push { .. });
    let used = layout.params.iter().filter(|p| p.set == 0 && bound(p.kind)).map(|p| p.binding + 1);
    let binding = used.max().unwrap_or(0);
    Some(Rewrite::new(module).run(&tables, binding))
}

struct Module<'a> {
    head: &'a [u32],
    ops: Vec<&'a [u32]>,
    /// The operation that makes an id, of types and constants only.
    made: HashMap<u32, &'a [u32]>,
}

fn kind(op: &[u32]) -> u32 {
    op[0] & 0xffff
}

impl<'a> Module<'a> {
    fn read(words: &'a [u32]) -> Option<Self> {
        let (head, mut rest) = words.split_at_checked(5)?;
        let (mut ops, mut made) = (vec![], HashMap::new());
        while let Some(first) = rest.first() {
            let (op, after) = rest.split_at_checked((first >> 16) as usize).filter(|(op, _)| !op.is_empty())?;
            rest = after;
            ops.push(op);
            match kind(op) {
                k if TYPES.contains(&k) && op.len() > 1 => _ = made.insert(op[1], op),
                CONSTANT..=CONSTANT_NULL if op.len() > 2 => _ = made.insert(op[2], op),
                _ => {}
            }
        }
        Some(Self { head, ops, made })
    }

    /// Variables that hold one large table and are only read, place by place, with the constant they hold.
    fn tables(&self) -> BTreeMap<u32, u32> {
        let body = || self.ops.iter().skip_while(|op| kind(op) != FUNCTION);
        let mut holds: BTreeMap<u32, Option<u32>> = BTreeMap::new();
        for op in body().filter(|op| kind(op) == VARIABLE && op.len() >= 4 && op[3] == IN_FUNCTION) {
            holds.insert(op[2], op.get(4).copied());
        }
        // a variable, or a place in it, and the variable
        let mut places: HashMap<u32, u32> = holds.keys().map(|v| (*v, *v)).collect();
        let mut spoilt = HashSet::new();
        for op in body() {
            let others = match kind(op) {
                VARIABLE => continue,
                STORE if holds.contains_key(&op[1]) => {
                    let held = holds.entry(op[1]).or_default();
                    if *held.get_or_insert(op[2]) != op[2] {
                        spoilt.insert(op[1]);
                    }
                    &op[2..3]
                }
                k if CHAINS.contains(&k) => {
                    if let Some(variable) = places.get(&op[3]).copied() {
                        places.insert(op[2], variable);
                    }
                    &op[4..]
                }
                // the whole table at once is not read place by place; so is a load the driver must not leave out
                LOAD if op.len() == 4 && !holds.contains_key(&op[3]) => continue,
                // numbers stand among the ids of these
                EXTENDED => &op[5..],
                k if EXTRACT.contains(&k) => &op[3..op.len().min(5)],
                // merges, branches and labels take no variable
                246..=251 => continue,
                _ => &op[1..],
            };
            spoilt.extend(others.iter().filter_map(|id| places.get(id)));
        }
        let table = |(variable, held): (u32, Option<u32>)| {
            let constant = held.filter(|_| !spoilt.contains(&variable))?;
            let mut words = vec![];
            self.values(constant, &mut words)?;
            let array = kind(self.made[&self.made.get(&constant)?[1]]) == TYPE_ARRAY;
            (array && 4 * words.len() >= LARGE).then_some((variable, constant))
        };
        holds.into_iter().filter_map(table).collect()
    }

    /// The bits of a constant one behind the other. None if there is anything but whole numbers and floats of 32 bits.
    fn values(&self, constant: u32, to: &mut Vec<u32>) -> Option<()> {
        let op = self.made.get(&constant)?;
        match kind(op) {
            CONSTANT if self.size(op[1])? == 1 => to.push(*op.get(3)?),
            CONSTANT_COMPOSITE => {
                self.size(op[1])?;
                op[3..].iter().try_for_each(|part| self.values(*part, to))?;
            }
            CONSTANT_NULL => to.resize(to.len() + self.size(op[1])?, 0),
            _ => return None,
        }
        Some(())
    }

    /// Words of a type without gaps.
    fn size(&self, ty: u32) -> Option<usize> {
        let op = self.made.get(&ty)?;
        match kind(op) {
            TYPE_INT | TYPE_FLOAT if op[2] == 32 => Some(1),
            TYPE_VECTOR => Some(self.size(op[2])? * op[3] as usize),
            TYPE_ARRAY => {
                let count = self.made.get(&op[3]).filter(|op| kind(op) == CONSTANT)?;
                self.size(op[2])?.checked_mul(count[3] as usize)
            }
            TYPE_STRUCT => op[2..].iter().map(|part| self.size(*part)).sum(),
            _ => None,
        }
    }

    /// The type of what a chain of indices leads to.
    fn inside(&self, mut ty: u32, indices: &[u32]) -> u32 {
        for index in indices {
            let op = self.made[&ty];
            ty = match kind(op) {
                TYPE_STRUCT => op[2 + self.made[index][3] as usize],
                _ => op[2],
            };
        }
        ty
    }
}

struct Rewrite<'a> {
    module: Module<'a>,
    bound: u32,
    marks: Vec<u32>,
    types: Vec<u32>,
    /// Types with places in memory, by the type of the program.
    laid: HashMap<u32, u32>,
    pointers: HashMap<u32, u32>,
}

fn push(to: &mut Vec<u32>, kind: u32, words: &[u32]) {
    to.push((words.len() as u32 + 1) << 16 | kind);
    to.extend_from_slice(words);
}

impl<'a> Rewrite<'a> {
    fn new(module: Module<'a>) -> Self {
        let bound = module.head[3];
        Self { module, bound, marks: vec![], types: vec![], laid: HashMap::new(), pointers: HashMap::new() }
    }

    fn id(&mut self) -> u32 {
        self.bound += 1;
        self.bound - 1
    }

    /// Arrays and structures in a buffer say where each part lies; numbers and vectors are the same everywhere.
    fn laid(&mut self, ty: u32) -> u32 {
        if let Some(known) = self.laid.get(&ty) {
            return *known;
        }
        let op = self.module.made[&ty];
        let new = match kind(op) {
            TYPE_ARRAY => {
                let (part, id) = (self.laid(op[2]), self.id());
                let stride = 4 * self.module.size(op[2]).unwrap_or(0) as u32;
                push(&mut self.types, TYPE_ARRAY, &[id, part, op[3]]);
                push(&mut self.marks, DECORATE, &[id, 6, stride]);
                id
            }
            TYPE_STRUCT => self.structure(&op[2..]),
            _ => ty,
        };
        self.laid.insert(ty, new);
        new
    }

    fn structure(&mut self, parts: &[u32]) -> u32 {
        let laid: Vec<u32> = parts.iter().map(|part| self.laid(*part)).collect();
        let id = self.id();
        push(&mut self.types, TYPE_STRUCT, &[&[id][..], &laid].concat());
        let mut at = 0;
        for (i, part) in parts.iter().enumerate() {
            push(&mut self.marks, MEMBER_DECORATE, &[id, i as u32, 35, at]);
            at += 4 * self.module.size(*part).unwrap_or(0) as u32;
        }
        id
    }

    /// A pointer into the buffer, to a type that is laid out.
    fn pointer(&mut self, to: u32) -> u32 {
        if let Some(known) = self.pointers.get(&to) {
            return *known;
        }
        let id = self.id();
        push(&mut self.types, TYPE_POINTER, &[id, IN_STORAGE, to]);
        self.pointers.insert(to, id);
        id
    }

    fn run(mut self, tables: &BTreeMap<u32, u32>, binding: u32) -> (Vec<u32>, Tables) {
        // several functions read the same table
        let mut constants: Vec<u32> = tables.values().copied().collect();
        constants.sort_unstable();
        constants.dedup();
        let type_of = |module: &Module, constant: u32| module.made[&constant][1];
        let parts: Vec<u32> = constants.iter().map(|c| type_of(&self.module, *c)).collect();
        let mut words = vec![];
        for constant in &constants {
            self.module.values(*constant, &mut words).expect("read before");
        }
        let block = self.structure(&parts);
        let pointer = self.pointer(block);
        let buffer = self.id();
        // two types of one kind are not allowed
        let known = self.module.ops.iter().find(|op| kind(op) == TYPE_INT && op[2..] == [32, 0]).map(|op| op[1]);
        let number = known.unwrap_or_else(|| {
            let id = self.id();
            push(&mut self.types, TYPE_INT, &[id, 32, 0]);
            id
        });
        let member: Vec<u32> = (0..constants.len() as u32)
            .map(|i| {
                let id = self.id();
                push(&mut self.types, CONSTANT, &[number, id, i]);
                id
            })
            .collect();
        push(&mut self.types, VARIABLE, &[pointer, buffer, IN_STORAGE]);
        push(&mut self.marks, DECORATE, &[block, 2]);
        push(&mut self.marks, DECORATE, &[buffer, 24]); // only read
        push(&mut self.marks, DECORATE, &[buffer, 34, 0]);
        push(&mut self.marks, DECORATE, &[buffer, 33, binding]);

        let ops = std::mem::take(&mut self.module.ops);
        let gone = self.unused(&ops, tables);
        let start = ops.iter().position(|op| kind(op) == FUNCTION).unwrap_or(ops.len());
        let first_type = ops.iter().position(|op| TYPES.contains(&kind(op))).unwrap_or(start);
        // a place in a table, and the type there as the program knows it
        let mut places: HashMap<u32, u32> = HashMap::new();
        let mut body = vec![];
        for op in &ops[start..] {
            match kind(op) {
                VARIABLE if tables.contains_key(&op[2]) => {}
                STORE if tables.contains_key(&op[1]) => {}
                k if CHAINS.contains(&k) && (tables.contains_key(&op[3]) || places.contains_key(&op[3])) => {
                    let (from, within) = match tables.get(&op[3]) {
                        Some(constant) => {
                            let i = constants.binary_search(constant).expect("all are listed");
                            (vec![buffer, member[i]], parts[i])
                        }
                        None => (vec![op[3]], places[&op[3]]),
                    };
                    let there = self.module.inside(within, &op[4..]);
                    places.insert(op[2], there);
                    let laid = self.laid(there);
                    let pointer = self.pointer(laid);
                    push(&mut body, k, &[&[pointer, op[2]][..], &from, &op[4..]].concat());
                }
                LOAD if places.contains_key(&op[3]) && self.laid(places[&op[3]]) != places[&op[3]] => {
                    let (laid, id) = (self.laid(places[&op[3]]), self.id());
                    push(&mut body, LOAD, &[laid, id, op[3]]);
                    push(&mut body, COPY_LOGICAL, &[op[1], op[2], id]);
                }
                _ => body.extend_from_slice(op),
            }
        }
        let mut out = self.module.head.to_vec();
        out[3] = self.bound;
        for (i, op) in ops[..start].iter().enumerate() {
            if i == first_type {
                out.extend_from_slice(&self.marks);
            }
            match kind(op) {
                k if (NAMES.contains(&k) || [DECORATE, MEMBER_DECORATE].contains(&k)) && gone.contains(&op[1]) => {}
                CONSTANT | CONSTANT_COMPOSITE | CONSTANT_NULL if gone.contains(&op[2]) => {}
                // since version 1.4 an entry point names all variables of the module that it uses
                ENTRY_POINT => push(&mut out, ENTRY_POINT, &[&op[1..], &[buffer]].concat()),
                _ => out.extend_from_slice(op),
            }
        }
        out.extend_from_slice(&self.types);
        out.extend_from_slice(&body);
        (out, Tables { set: 0, binding, words })
    }

    /// The variables, and the constants that nobody needs without them.
    fn unused(&self, ops: &[&[u32]], tables: &BTreeMap<u32, u32>) -> HashSet<u32> {
        let mut gone: HashSet<u32> = tables.keys().copied().collect();
        let mut used = HashSet::new();
        for op in ops.iter().rev() {
            match kind(op) {
                VARIABLE | STORE if tables.contains_key(&op[if kind(op) == STORE { 1 } else { 2 }]) => {}
                CONSTANT | CONSTANT_COMPOSITE | CONSTANT_NULL if !used.contains(&op[2]) => _ = gone.insert(op[2]),
                CONSTANT => _ = used.insert(op[1]),
                k if NAMES.contains(&k) || [DECORATE, MEMBER_DECORATE].contains(&k) => {}
                _ => used.extend(&op[1..]),
            }
        }
        gone
    }
}
