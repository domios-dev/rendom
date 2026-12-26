// HALF FINISHED, not a module yet (not named in lib.rs, so it is not compiled). It is to replace statics.rs.
// Missing: Program::types_of(id) (type a static points to; better: keep the type in Static and start places with it),
// Program::step(op, places, state, known) (one operation: LOAD reads, STORE writes, FUNCTION_CALL takes over what the
// function does, every other use of a place counts as a read), the tests, and the use in compiler.rs.
//! A `static` variable without a first value starts at 0, as HLSL promises, where it may be read before it is set.
//!
//! Slang leaves such a variable unset. It then holds what lay in the register before, which depends on what ran there: a
//! film whose code read one of them got another pixel in one of six runs, and only when a pass was cut in another way.
//!
//! The 0 is not free: the driver has to keep the variable from the start of the shader on, and with arrays that made a
//! frame a tenth slower and its first start take minutes. So every way through the program is followed, and only what
//! may be read too early gets it. An array gets none. If one is surely read too early, its author is told.
use std::collections::{HashMap, HashSet};
use std::ops::Range;

const NAME: u32 = 5;
const EXTENDED: u32 = 12;
const ENTRY_POINT: u32 = 15;
const TYPE_BOOL_TO_FLOAT: std::ops::RangeInclusive<u32> = 20..=22;
const TYPE_VECTOR: u32 = 23;
const TYPE_MATRIX: u32 = 24;
const TYPE_ARRAY: u32 = 28;
const TYPE_STRUCT: u32 = 30;
const TYPE_POINTER: u32 = 32;
const CONSTANT: u32 = 43;
const CONSTANT_NULL: u32 = 46;
const FUNCTION: u32 = 54;
const FUNCTION_END: u32 = 56;
const FUNCTION_CALL: u32 = 57;
const VARIABLE: u32 = 59;
const LOAD: u32 = 61;
const STORE: u32 = 62;
const CHAINS: std::ops::RangeInclusive<u32> = 65..=66;
/// Numbers stand among the ids of these: taking parts of vectors and structures.
const PARTS: std::ops::RangeInclusive<u32> = 79..=82;
const LABEL: u32 = 248;
const BRANCH: u32 = 249;
const BRANCH_CONDITIONAL: u32 = 250;
const SWITCH: u32 = 251;
const RETURNS: std::ops::RangeInclusive<u32> = 253..=254;
const PRIVATE: u32 = 6;

fn kind(op: &[u32]) -> u32 {
    op[0] & 0xffff
}

/// What was done about them.
#[derive(Debug, PartialEq)]
pub(crate) struct Statics {
    /// The program in which those that need it have a first value, if there are any.
    pub words: Option<Vec<u32>>,
    /// Names of arrays that are read where nothing can have been written yet.
    pub unset: Vec<String>,
}

/// None if this is no SPIR-V.
pub(crate) fn statics_from_zero(words: &[u32]) -> Option<Statics> {
    let (head, mut rest) = words.split_at_checked(5)?;
    let mut ops = vec![];
    while let Some(first) = rest.first() {
        let (op, after) = rest.split_at_checked((first >> 16) as usize).filter(|(op, _)| !op.is_empty())?;
        ops.push(op);
        rest = after;
    }
    let program = Program::read(&ops);
    let mut found = Statics { words: None, unset: vec![] };
    let (false, Some(entry)) = (program.statics.is_empty(), program.entry) else {
        return Some(found);
    };
    let open = program.follow(entry, &mut HashMap::new());
    let mut zeroed = HashSet::new();
    for (id, of) in &program.statics {
        if !of.array && open.early.any(&of.place) {
            zeroed.insert(*id);
        } else if of.array && open.surely_early.any(&of.place) {
            let name = ops.iter().find(|op| kind(op) == NAME && op[1] == *id).map(|op| text(&op[2..]));
            found.unset.extend(name);
        }
    }
    found.unset.sort_unstable();
    if zeroed.is_empty() {
        return Some(found);
    }
    let mut next = head[3];
    let mut zeros: HashMap<u32, u32> = HashMap::new();
    let mut out = head.to_vec();
    for op in ops {
        match op {
            [_, pointer, id, class @ PRIVATE] if kind(op) == VARIABLE && zeroed.contains(id) => {
                let ty = program.pointers[pointer];
                let zero = *zeros.entry(ty).or_insert_with(|| {
                    out.extend([3 << 16 | CONSTANT_NULL, ty, next]);
                    next += 1;
                    next - 1
                });
                out.extend([5 << 16 | VARIABLE, *pointer, *id, *class, zero]);
            }
            _ => out.extend_from_slice(op),
        }
    }
    out[3] = next;
    found.words = Some(out);
    Some(found)
}

fn text(words: &[u32]) -> String {
    let bytes = words.iter().flat_map(|w| w.to_le_bytes()).take_while(|b| *b != 0).collect();
    String::from_utf8(bytes).unwrap_or_default()
}

/// One bit for each word of all these variables.
#[derive(Clone, PartialEq)]
struct Bits(Vec<u64>);

impl Bits {
    fn new(words: usize) -> Self {
        Self(vec![0; words.div_ceil(64)])
    }

    fn set(&mut self, range: &Range<usize>) {
        range.clone().for_each(|i| self.0[i / 64] |= 1 << (i % 64));
    }

    fn any(&self, range: &Range<usize>) -> bool {
        range.clone().any(|i| self.0[i / 64] >> (i % 64) & 1 != 0)
    }

    fn join(&mut self, other: &Self, how: impl Fn(u64, u64) -> u64) {
        self.0.iter_mut().zip(&other.0).for_each(|(a, b)| *a = how(*a, *b));
    }
}

/// What is known at a place of the program, and what a whole function does if nothing is set before it.
#[derive(Clone, PartialEq)]
struct State {
    /// Written on every way that leads here.
    sure: Bits,
    /// Written on one of them.
    may: Bits,
    /// Read somewhere where it is not surely written.
    early: Bits,
    /// Read somewhere where no way can have written it.
    surely_early: Bits,
}

impl State {
    fn new(words: usize) -> Self {
        let bits = Bits::new(words);
        Self { sure: bits.clone(), may: bits.clone(), early: bits.clone(), surely_early: bits }
    }

    fn read(&mut self, what: &Bits, surely: &Bits) {
        let State { sure, may, early, surely_early } = self;
        for i in 0..sure.0.len() {
            early.0[i] |= what.0[i] & !sure.0[i];
            surely_early.0[i] |= surely.0[i] & !may.0[i];
        }
    }

    fn write(&mut self, sure: &Bits, may: &Bits) {
        self.sure.join(sure, |a, b| a | b);
        self.may.join(may, |a, b| a | b);
    }

    /// Two ways come together.
    fn meet(&mut self, other: &Self) {
        self.sure.join(&other.sure, |a, b| a & b);
        self.may.join(&other.may, |a, b| a | b);
        self.early.join(&other.early, |a, b| a | b);
        self.surely_early.join(&other.surely_early, |a, b| a | b);
    }
}

struct Static {
    place: Range<usize>,
    array: bool,
}

#[derive(Default)]
struct Program<'a> {
    types: HashMap<u32, &'a [u32]>,
    numbers: HashMap<u32, u32>,
    /// What a pointer to a static points to.
    pointers: HashMap<u32, u32>,
    /// Those without a first value.
    statics: HashMap<u32, Static>,
    words: usize,
    functions: HashMap<u32, Vec<&'a [u32]>>,
    entry: Option<u32>,
}

impl<'a> Program<'a> {
    fn read(ops: &[&'a [u32]]) -> Self {
        let mut new = Self::default();
        let mut now = None;
        for op in ops {
            match (kind(op), &op[1..]) {
                (ENTRY_POINT, [_, function, ..]) => new.entry = Some(*function),
                (TYPE_POINTER, [id, PRIVATE, to]) => _ = new.pointers.insert(*id, *to),
                (19..=39, [id, ..]) => _ = new.types.insert(*id, op),
                (CONSTANT, [_, id, value]) => _ = new.numbers.insert(*id, *value),
                (FUNCTION, [_, id, ..]) => now = Some(*id),
                (FUNCTION_END, _) => now = None,
                (VARIABLE, [pointer, id, PRIVATE]) if now.is_none() => {
                    let to = new.pointers.get(pointer).copied().unwrap_or_default();
                    if let Some((size, array)) = new.size(to) {
                        let place = new.words..new.words + size;
                        new.words = place.end;
                        new.statics.insert(*id, Static { place, array });
                    }
                }
                _ => {}
            }
            if let Some(now) = now {
                new.functions.entry(now).or_default().push(op);
            }
        }
        new
    }

    /// Words of a type, and whether an array is in it. None for what cannot be 0.
    fn size(&self, ty: u32) -> Option<(usize, bool)> {
        let op = self.types.get(&ty)?;
        match (kind(op), &op[2..]) {
            (k, _) if TYPE_BOOL_TO_FLOAT.contains(&k) => Some((1, false)),
            (TYPE_VECTOR | TYPE_MATRIX, [of, count, ..]) => self.size(*of).map(|(n, array)| (n * *count as usize, array)),
            (TYPE_ARRAY, [of, count]) => Some((self.size(*of)?.0.checked_mul(*self.numbers.get(count)? as usize)?, true)),
            (TYPE_STRUCT, parts) => parts.iter().try_fold((0, false), |(sum, array), part| {
                let (n, own) = self.size(*part)?;
                Some((sum + n, array || own))
            }),
            _ => None,
        }
    }

    /// The part of a place that a chain of indices leads to, and whether each index is a known number.
    fn inside(&self, mut place: Range<usize>, mut ty: u32, indices: &[u32]) -> (Range<usize>, u32, bool) {
        for index in indices {
            let Some((op, i)) = self.types.get(&ty).zip(self.numbers.get(index)) else { return (place, ty, false) };
            let i = *i as usize;
            let (before, part) = match (kind(op), &op[2..]) {
                (TYPE_STRUCT, parts) if i < parts.len() => {
                    (parts[..i].iter().filter_map(|part| self.size(*part)).map(|s| s.0).sum(), parts[i])
                }
                (_, [of, ..]) => (i * self.size(*of).map_or(0, |s| s.0), *of),
                _ => return (place, ty, false),
            };
            let from = place.start + before;
            let to = from + self.size(part).map_or(0, |s| s.0);
            if to > place.end {
                return (place, ty, false);
            }
            (place, ty) = (from..to, part);
        }
        (place, ty, true)
    }

    /// What a function does, if nothing is set when it begins.
    fn follow(&self, function: u32, known: &mut HashMap<u32, State>) -> State {
        if let Some(state) = known.get(&function) {
            return state.clone();
        }
        // a function that calls itself does not exist in a shader; one that does is taken for one that does nothing
        known.insert(function, State::new(self.words));
        let ops: &[&[u32]] = self.functions.get(&function).map_or(&[], |ops| ops);
        let blocks: Vec<&[&[u32]]> = ops.split(|op| kind(op) == LABEL).skip(1).collect();
        let labels = ops.iter().filter(|op| kind(op) == LABEL);
        let number: HashMap<u32, usize> = labels.enumerate().map(|(n, op)| (op[1], n)).collect();
        let places = self.places(ops);
        let mut at: Vec<Option<State>> = vec![None; blocks.len()];
        let mut end: Option<State> = None;
        if !blocks.is_empty() {
            at[0] = Some(State::new(self.words));
        }
        let mut open: std::collections::BTreeSet<usize> = (0..blocks.len().min(1)).collect();
        while let Some(block) = open.pop_first() {
            let Some(mut state) = at[block].clone() else { continue };
            for op in blocks[block] {
                self.step(op, &places, &mut state, known);
            }
            let Some(last) = blocks[block].last() else { continue };
            let next: &[u32] = match (kind(last), &last[1..]) {
                (BRANCH, to) => to,
                (BRANCH_CONDITIONAL, [_, to @ ..]) => &to[..2],
                // numbers stand between the labels; one that is none leads nowhere
                (SWITCH, [_, to @ ..]) => to,
                (k, _) if RETURNS.contains(&k) => {
                    match &mut end {
                        Some(end) => end.meet(&state),
                        None => end = Some(state.clone()),
                    }
                    &[]
                }
                _ => &[],
            };
            for to in next.iter().filter_map(|label| number.get(label)) {
                let old = at[*to].clone();
                match &mut at[*to] {
                    Some(there) => there.meet(&state),
                    there => *there = Some(state.clone()),
                }
                if at[*to] != old {
                    open.insert(*to);
                }
            }
        }
        let end = end.unwrap_or_else(|| State::new(self.words));
        known.insert(function, end.clone());
        end
    }

    /// Statics and parts of them by the ids that lead there: the words, the type, and whether they are known exactly.
    fn places(&self, ops: &[&[u32]]) -> HashMap<u32, (Range<usize>, u32, bool)> {
        let mut places = HashMap::new();
        let of = |id: u32, places: &HashMap<u32, (Range<usize>, u32, bool)>| {
            places.get(&id).cloned().or_else(|| Some((self.statics.get(&id)?.place.clone(), 0, true)))
        };
        for op in ops {
            if CHAINS.contains(&kind(op))
                && let Some((place, ty, exact)) = of(op[3], &places)
            {
                let ty = if self.statics.contains_key(&op[3]) { self.types_of(op[3]) } else { ty };
                let (place, ty, all) = if exact { self.inside(place, ty, &op[4..]) } else { (place, ty, false) };
                places.insert(op[2], (place, ty, all));
            }
        }
        for (id, of) in &self.statics {
            places.insert(*id, (of.place.clone(), 0, true));
        }
        places
    }
}
