//! A `static` variable without a first value starts at 0, as HLSL promises, where it may be read before it is set.
//!
//! Slang leaves such a variable unset. It then holds what lay in the register before, which depends on what ran there: a
//! film whose code read one of them got another pixel in one of six runs, and only when a pass was cut in another way.
//!
//! The 0 is not free: the driver has to keep the variable from the start of the shader on, and with arrays that made a
//! frame a tenth slower and its first start take minutes. So every way through the program is followed, and only what
//! may be read too early gets it. An array gets none. If one is surely read too early, its author is told.
use std::collections::{BTreeSet, HashMap, HashSet};
use std::ops::Range;

const NAME: u32 = 5;
const LINE: u32 = 8;
const EXTENDED: u32 = 12;
const ENTRY_POINT: u32 = 15;
const TYPE_BOOL_TO_FLOAT: std::ops::RangeInclusive<u32> = 20..=22;
const TYPE_INT: u32 = 21;
const TYPE_VECTOR: u32 = 23;
const TYPE_MATRIX: u32 = 24;
const TYPE_ARRAY: u32 = 28;
const TYPE_STRUCT: u32 = 30;
const TYPE_POINTER: u32 = 32;
const CONSTANT: u32 = 43;
const CONSTANT_NULL: u32 = 46;
const FUNCTION: u32 = 54;
const FUNCTION_PARAMETER: u32 = 55;
const FUNCTION_END: u32 = 56;
const FUNCTION_CALL: u32 = 57;
const VARIABLE: u32 = 59;
const LOAD: u32 = 61;
const STORE: u32 = 62;
const COPY_MEMORY: u32 = 63;
const CHAINS: std::ops::RangeInclusive<u32> = 65..=66;
const VECTOR_SHUFFLE: u32 = 79;
const COMPOSITE_CONSTRUCT: u32 = 80;
const COMPOSITE_EXTRACT: u32 = 81;
const COMPOSITE_INSERT: u32 = 82;
const COPY_OBJECT: u32 = 83;
const LABEL: u32 = 248;
const BRANCH: u32 = 249;
const BRANCH_CONDITIONAL: u32 = 250;
const SWITCH: u32 = 251;
const RETURNS: std::ops::RangeInclusive<u32> = 253..=254;
const BLOCK_OPS: std::ops::RangeInclusive<u32> = 246..=255;
const NO_LINE: u32 = 317;
const PRIVATE: u32 = 6;
/// Arrays larger than this in 32-bit words collapse to one tracked slot so analysis stays bounded.
const MAX_ARRAY_WORDS: usize = 1024;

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
    if program.statics.is_empty() || program.entries.is_empty() {
        return Some(found);
    }
    let mut known = HashMap::new();
    let mut early = Bits::new(program.words);
    let mut surely_early = Bits::new(program.words);
    let mut inexact_early: Vec<Range<usize>> = vec![];
    for &entry in &program.entries {
        let open = program.follow(entry, &mut known);
        early.join(&open.early, |a, b| a | b);
        surely_early.join(&open.surely_early, |a, b| a | b);
        for range in open.inexact_early {
            if !inexact_early.contains(&range) {
                inexact_early.push(range);
            }
        }
    }
    let mut zeroed = HashSet::new();
    for (id, of) in &program.statics {
        if !of.array && early.any(&of.place) {
            zeroed.insert(*id);
        } else if of.array
            && (surely_early.any(&of.place)
                || inexact_early.iter().any(|r| r.start >= of.place.start && r.end <= of.place.end))
        {
            let name = ops.iter().find(|op| kind(op) == NAME && op[1] == *id).map(|op| text(&op[2..]));
            if let Some(name) = name.filter(|name| !name.is_empty()) {
                found.unset.push(name);
            }
        }
    }
    found.unset.sort_unstable();
    found.unset.dedup();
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

/// One bit for each tracked word of all these variables.
#[derive(Clone, PartialEq)]
struct Bits(Vec<u64>);

impl Bits {
    fn new(words: usize) -> Self {
        Self(vec![0; words.div_ceil(64)])
    }

    fn get(&self, i: usize) -> bool {
        (self.0[i / 64] >> (i % 64)) & 1 != 0
    }

    fn set_bit(&mut self, i: usize) {
        self.0[i / 64] |= 1 << (i % 64);
    }

    fn set(&mut self, range: &Range<usize>) {
        range.clone().for_each(|i| self.set_bit(i));
    }

    fn any(&self, range: &Range<usize>) -> bool {
        range.clone().any(|i| self.get(i))
    }

    fn join(&mut self, other: &Self, how: impl Fn(u64, u64) -> u64) {
        self.0.iter_mut().zip(&other.0).for_each(|(a, b)| *a = how(*a, *b));
    }
}

/// What has been written up to a place of the program.
#[derive(Clone, PartialEq)]
struct Flow {
    /// Written on every way that leads here.
    sure: Bits,
    /// Written on at least one way that leads here.
    may: Bits,
}

impl Flow {
    fn new(words: usize) -> Self {
        let bits = Bits::new(words);
        Self { sure: bits.clone(), may: bits }
    }

    fn write(&mut self, sure: &Bits, may: &Bits) {
        self.sure.join(sure, |a, b| a | b);
        self.may.join(may, |a, b| a | b);
    }

    /// Two ways come together.
    fn meet(&mut self, other: &Self) {
        self.sure.join(&other.sure, |a, b| a & b);
        self.may.join(&other.may, |a, b| a | b);
    }
}

/// Summary of what a whole function does if nothing is set when it begins.
#[derive(Clone)]
struct State {
    sure: Bits,
    may: Bits,
    /// Read somewhere where it is not surely written.
    early: Bits,
    /// Definitely read somewhere where no way can have written it.
    surely_early: Bits,
    /// Indexed reads (`a[i]`) of ranges where no word in the range can have been written yet.
    inexact_early: Vec<Range<usize>>,
}

impl State {
    fn new(words: usize) -> Self {
        let bits = Bits::new(words);
        Self {
            sure: bits.clone(),
            may: bits.clone(),
            early: bits.clone(),
            surely_early: bits,
            inexact_early: vec![],
        }
    }
}

struct Static {
    place: Range<usize>,
    ty: u32,
    array: bool,
    collapsed: bool,
}

type PlaceInfo = (Range<usize>, u32, bool);

#[derive(Default)]
struct Program<'a> {
    types: HashMap<u32, &'a [u32]>,
    int64_types: HashSet<u32>,
    numbers: HashMap<u32, u32>,
    /// What a pointer to a static points to.
    pointers: HashMap<u32, u32>,
    /// Those without a first value.
    statics: HashMap<u32, Static>,
    words: usize,
    functions: HashMap<u32, Vec<&'a [u32]>>,
    entries: Vec<u32>,
}

impl<'a> Program<'a> {
    fn read(ops: &[&'a [u32]]) -> Self {
        let mut new = Self::default();
        let mut now = None;
        for op in ops {
            match (kind(op), &op[1..]) {
                (ENTRY_POINT, [_, function, ..]) => new.entries.push(*function),
                (TYPE_POINTER, [id, PRIVATE, to]) => _ = new.pointers.insert(*id, *to),
                (TYPE_INT, [id, 64, ..]) => {
                    new.types.insert(*id, op);
                    new.int64_types.insert(*id);
                }
                (19..=39, [id, ..]) => _ = new.types.insert(*id, op),
                (CONSTANT, [ty, id, value]) if new.types.get(ty).is_some_and(|op| kind(op) == TYPE_INT) => {
                    new.numbers.insert(*id, *value);
                }
                (CONSTANT_NULL, [ty, id]) if new.types.get(ty).is_some_and(|op| kind(op) == TYPE_INT) => {
                    new.numbers.insert(*id, 0);
                }
                (FUNCTION, [_, id, ..]) => now = Some(*id),
                (FUNCTION_END, _) => now = None,
                (VARIABLE, [pointer, id, PRIVATE]) if now.is_none() => {
                    let to = new.pointers.get(pointer).copied().unwrap_or_default();
                    if let Some((size, array, collapsed)) = new.size(to) {
                        let place = new.words..new.words + size;
                        new.words = place.end;
                        new.statics.insert(*id, Static { place, ty: to, array, collapsed });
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

    /// Tracked words of a type, whether an array is in it, and whether it was collapsed to 1 slot. None for what cannot be 0.
    fn size(&self, ty: u32) -> Option<(usize, bool, bool)> {
        let op = self.types.get(&ty)?;
        match (kind(op), &op[2..]) {
            (k, _) if TYPE_BOOL_TO_FLOAT.contains(&k) => Some((1, false, false)),
            (TYPE_VECTOR | TYPE_MATRIX, [of, count, ..]) => {
                let (n, array, collapsed) = self.size(*of)?;
                Some((n.checked_mul(*count as usize)?, array, collapsed))
            }
            (TYPE_ARRAY, [of, count]) => {
                let (elem, _, elem_collapsed) = self.size(*of)?;
                let count = *self.numbers.get(count)? as usize;
                let total = elem.checked_mul(count);
                match total {
                    Some(n) if !elem_collapsed && n <= MAX_ARRAY_WORDS => Some((n, true, false)),
                    _ => Some((1, true, true)),
                }
            }
            (TYPE_STRUCT, parts) => parts.iter().try_fold((0, false, false), |(sum, array, collapsed), part| {
                let (n, own_array, own_collapsed) = self.size(*part)?;
                Some((sum + n, array || own_array, collapsed || own_collapsed))
            }),
            _ => None,
        }
    }

    /// The part of a place that a chain of indices leads to, and whether each index is a known number.
    fn inside(&self, mut place: Range<usize>, mut ty: u32, indices: &[u32]) -> PlaceInfo {
        for index in indices {
            let Some((op, i)) = self.types.get(&ty).zip(self.numbers.get(index)) else {
                return (place, ty, false);
            };
            if self.size(ty).is_none_or(|(_, _, collapsed)| collapsed) {
                return (place, ty, false);
            }
            let i = *i as usize;
            let (before, part) = match (kind(op), &op[2..]) {
                (TYPE_STRUCT, parts) if i < parts.len() => {
                    (parts[..i].iter().filter_map(|part| self.size(*part)).map(|s| s.0).sum(), parts[i])
                }
                (TYPE_VECTOR | TYPE_MATRIX | TYPE_ARRAY, [of, ..]) => (i * self.size(*of).map_or(0, |s| s.0), *of),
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
        if blocks.is_empty() {
            return State::new(self.words);
        }
        let labels = ops.iter().filter(|op| kind(op) == LABEL);
        let number: HashMap<u32, usize> = labels.enumerate().map(|(n, op)| (op[1], n)).collect();
        let places = self.places(ops);
        let int64_vals: HashSet<u32> = ops
            .iter()
            .filter(|op| op.len() >= 3 && self.int64_types.contains(&op[1]))
            .map(|op| op[2])
            .collect();

        // Phase 1: fixed point of (sure, may) writes at the entry of each reachable block.
        let mut at: Vec<Option<Flow>> = vec![None; blocks.len()];
        let mut end: Option<Flow> = None;
        at[0] = Some(Flow::new(self.words));
        let mut open: BTreeSet<usize> = BTreeSet::from([0]);
        while let Some(block) = open.pop_first() {
            let Some(mut flow) = at[block].clone() else { continue };
            for op in blocks[block] {
                self.step_flow(op, &places, &mut flow, known);
            }
            let Some(last) = blocks[block].last() else { continue };
            if RETURNS.contains(&kind(last)) {
                match &mut end {
                    Some(end) => end.meet(&flow),
                    None => end = Some(flow),
                }
                continue;
            }
            for to in successors(last, &int64_vals).into_iter().filter_map(|label| number.get(&label)) {
                let old = at[*to].clone();
                match &mut at[*to] {
                    Some(there) => there.meet(&flow),
                    there => *there = Some(flow.clone()),
                }
                if at[*to] != old {
                    open.insert(*to);
                }
            }
        }

        // Phase 2: evaluate reads against the converged (sure, may) state in each reachable block.
        let mut early = Bits::new(self.words);
        let mut surely_early = Bits::new(self.words);
        let mut inexact_early: Vec<Range<usize>> = vec![];
        for (block, start) in at.into_iter().enumerate() {
            let Some(mut flow) = start else { continue };
            for op in blocks[block] {
                self.step_reads(op, &places, &mut flow, &mut early, &mut surely_early, &mut inexact_early, known);
            }
        }
        let end = end.unwrap_or_else(|| Flow::new(self.words));
        let state = State { sure: end.sure, may: end.may, early, surely_early, inexact_early };
        known.insert(function, state.clone());
        state
    }

    fn step_flow(&self, op: &[u32], places: &HashMap<u32, PlaceInfo>, flow: &mut Flow, known: &mut HashMap<u32, State>) {
        match (kind(op), &op[1..]) {
            (STORE, [ptr, ..]) | (COPY_MEMORY, [ptr, ..]) => {
                if let Some((range, _, exact)) = places.get(ptr) {
                    if *exact {
                        flow.sure.set(range);
                    }
                    flow.may.set(range);
                }
            }
            (FUNCTION_CALL, [_, _, callee, args @ ..]) => {
                for arg in args {
                    if let Some((range, _, _)) = places.get(arg) {
                        flow.may.set(range);
                    }
                }
                let sub = self.follow(*callee, known);
                flow.write(&sub.sure, &sub.may);
            }
            (LOAD | COPY_OBJECT | VARIABLE | FUNCTION | FUNCTION_PARAMETER | FUNCTION_END | LINE | NO_LINE, _) => {}
            (k, _) if CHAINS.contains(&k) || BLOCK_OPS.contains(&k) => {}
            _ => {
                for id in id_operands(op) {
                    if let Some((range, _, _)) = places.get(id) {
                        flow.may.set(range);
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_reads(
        &self,
        op: &[u32],
        places: &HashMap<u32, PlaceInfo>,
        flow: &mut Flow,
        early: &mut Bits,
        surely_early: &mut Bits,
        inexact_early: &mut Vec<Range<usize>>,
        known: &mut HashMap<u32, State>,
    ) {
        let record_read = |flow: &Flow,
                           early: &mut Bits,
                           surely_early: &mut Bits,
                           inexact_early: &mut Vec<Range<usize>>,
                           range: &Range<usize>,
                           exact: bool| {
            for i in range.clone() {
                if !flow.sure.get(i) {
                    early.set_bit(i);
                }
            }
            if exact {
                for i in range.clone() {
                    if !flow.may.get(i) {
                        surely_early.set_bit(i);
                    }
                }
            } else if !flow.may.any(range) && !inexact_early.contains(range) {
                inexact_early.push(range.clone());
            }
        };
        match (kind(op), &op[1..]) {
            (LOAD, [_, _, ptr, ..]) => {
                if let Some((range, _, exact)) = places.get(ptr) {
                    record_read(flow, early, surely_early, inexact_early, range, *exact);
                }
            }
            (STORE, [ptr, value, ..]) => {
                if let Some((range, _, exact)) = places.get(value) {
                    record_read(flow, early, surely_early, inexact_early, range, *exact);
                }
                if let Some((range, _, exact)) = places.get(ptr) {
                    if *exact {
                        flow.sure.set(range);
                    }
                    flow.may.set(range);
                }
            }
            (COPY_MEMORY, [target, source, ..]) => {
                if let Some((range, _, exact)) = places.get(source) {
                    record_read(flow, early, surely_early, inexact_early, range, *exact);
                }
                if let Some((range, _, exact)) = places.get(target) {
                    if *exact {
                        flow.sure.set(range);
                    }
                    flow.may.set(range);
                }
            }
            (FUNCTION_CALL, [_, _, callee, args @ ..]) => {
                for arg in args {
                    if let Some((range, _, _)) = places.get(arg) {
                        for i in range.clone() {
                            if !flow.sure.get(i) {
                                early.set_bit(i);
                            }
                        }
                        flow.may.set(range);
                    }
                }
                let sub = self.follow(*callee, known);
                for i in 0..early.0.len() {
                    early.0[i] |= sub.early.0[i] & !flow.sure.0[i];
                    surely_early.0[i] |= sub.surely_early.0[i] & !flow.may.0[i];
                }
                for range in &sub.inexact_early {
                    if !flow.may.any(range) && !inexact_early.contains(range) {
                        inexact_early.push(range.clone());
                    }
                }
                flow.write(&sub.sure, &sub.may);
            }
            (COPY_OBJECT | VARIABLE | FUNCTION | FUNCTION_PARAMETER | FUNCTION_END | LINE | NO_LINE, _) => {}
            (k, _) if CHAINS.contains(&k) || BLOCK_OPS.contains(&k) => {}
            _ => {
                for id in id_operands(op) {
                    if let Some((range, _, _)) = places.get(id) {
                        for i in range.clone() {
                            if !flow.sure.get(i) {
                                early.set_bit(i);
                            }
                        }
                        flow.may.set(range);
                    }
                }
            }
        }
    }

    /// Statics and parts of them by the ids that lead there: the words, the type, and whether they are known exactly.
    fn places(&self, ops: &[&[u32]]) -> HashMap<u32, PlaceInfo> {
        let mut places: HashMap<u32, PlaceInfo> = self
            .statics
            .iter()
            .map(|(id, of)| (*id, (of.place.clone(), of.ty, !of.collapsed)))
            .collect();
        let mut changed = true;
        while changed {
            changed = false;
            for op in ops {
                match kind(op) {
                    k if CHAINS.contains(&k) && op.len() >= 4 && !places.contains_key(&op[2]) => {
                        if let Some((place, ty, exact)) = places.get(&op[3]).cloned() {
                            let next = if exact {
                                self.inside(place, ty, &op[4..])
                            } else {
                                (place, ty, false)
                            };
                            places.insert(op[2], next);
                            changed = true;
                        }
                    }
                    COPY_OBJECT if op.len() >= 4 && !places.contains_key(&op[2]) => {
                        if let Some(info) = places.get(&op[3]).cloned() {
                            places.insert(op[2], info);
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        places
    }
}

/// Label ids a block's last instruction may jump to.
fn successors(last: &[u32], int64_vals: &HashSet<u32>) -> Vec<u32> {
    match (kind(last), &last[1..]) {
        (BRANCH, [to]) => vec![*to],
        (BRANCH_CONDITIONAL, [_, a, b, ..]) => vec![*a, *b],
        (SWITCH, [selector, default, cases @ ..]) => {
            let step = if int64_vals.contains(selector) { 3 } else { 2 };
            let mut out = vec![*default];
            for pair in cases.chunks_exact(step) {
                out.push(pair[step - 1]);
            }
            out
        }
        _ => vec![],
    }
}

/// Operands that are ids (not literal numbers) for instructions other than LOAD/STORE/CALL/CHAINS.
fn id_operands(op: &[u32]) -> &[u32] {
    match kind(op) {
        EXTENDED => op.get(5..).unwrap_or(&[]),
        VECTOR_SHUFFLE | COMPOSITE_INSERT => op.get(3..5.min(op.len())).unwrap_or(&[]),
        COMPOSITE_EXTRACT => op.get(3..4.min(op.len())).unwrap_or(&[]),
        COMPOSITE_CONSTRUCT => op.get(3..).unwrap_or(&[]),
        _ => op.get(1..).unwrap_or(&[]),
    }
}

/// Finds the file and 1-based line/column where `static ... <name>` is declared.
pub(crate) fn find_static(
    name: &str,
    files: &[(String, Option<String>)],
    mut read: impl FnMut(&str) -> Option<std::sync::Arc<[u8]>>,
) -> Option<crate::Place> {
    // Film files first, then engine files as fallback.
    let order = files
        .iter()
        .filter(|(_, h)| h.is_some())
        .filter(|(p, _)| !p.starts_with(crate::engine::LIBRARY))
        .chain(
            files
                .iter()
                .filter(|(_, h)| h.is_some())
                .filter(|(p, _)| p.starts_with(crate::engine::LIBRARY)),
        );
    for (path, _) in order {
        let Some(bytes) = read(path) else { continue };
        let text = String::from_utf8_lossy(&bytes);
        let mut cur_file = path.as_str();
        let mut cur_line: u32 = 1;
        for raw in text.lines() {
            let trimmed = raw.trim_start();
            if let Some(rest) = trimmed.strip_prefix("#line ") {
                let mut parts = rest.splitn(2, char::is_whitespace);
                if let Some(n) = parts.next().and_then(|s| s.parse::<u32>().ok()) {
                    cur_line = n;
                    if let Some(file) = parts
                        .next()
                        .map(str::trim)
                        .and_then(|s| s.strip_prefix('"'))
                        .and_then(|s| s.strip_suffix('"'))
                    {
                        cur_file = file;
                    }
                    continue;
                }
            }
            let code = raw.split("//").next().unwrap_or("");
            let mut offset = 0;
            for stmt in code.split(';') {
                if let Some(after_static) = find_word(stmt, "static") {
                    let tail = &stmt[after_static + "static".len()..];
                    if find_word(tail, "const").is_none()
                        && let Some(rel) = find_word(tail, name)
                    {
                        let col = (offset + after_static + "static".len() + rel + 1) as u32;
                        return Some(crate::Place {
                            file: cur_file.to_owned(),
                            line: cur_line,
                            column: col,
                        });
                    }
                }
                offset += stmt.len() + 1;
            }
            cur_line += 1;
        }
    }
    None
}

fn find_word(haystack: &str, word: &str) -> Option<usize> {
    let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let bytes = haystack.as_bytes();
    let mut from = 0;
    while let Some(rel) = haystack[from..].find(word) {
        let start = from + rel;
        let end = start + word.len();
        let left_ok = start == 0 || !is_id(bytes[start - 1]);
        let right_ok = end == bytes.len() || !is_id(bytes[end]);
        if left_ok && right_ok {
            return Some(start);
        }
        from = start + 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Compiler, Shader, ShaderSource};

    fn compile(text: &str) -> Shader {
        Compiler::new().cache_dir(None).compile(&ShaderSource::text("made.slang", text)).unwrap()
    }

    /// Variables of the module, [with first value, without first value] in the finished SPIR-V.
    fn count_privates(words: &[u32]) -> [usize; 2] {
        let mut found = [0, 0];
        let mut at = 5;
        let mut in_fn = false;
        while at < words.len() {
            let length = (words[at] >> 16) as usize;
            let op = kind(&words[at..]);
            if op == FUNCTION {
                in_fn = true;
            } else if op == FUNCTION_END {
                in_fn = false;
            } else if !in_fn && op == VARIABLE && words[at + 3] == PRIVATE {
                found[usize::from(length == 4)] += 1;
            }
            at += length;
        }
        found
    }

    fn statics(text: &str) -> ([usize; 2], Vec<String>) {
        let text = format!(
            "struct S {{ float3 a; bool b; int c[2]; }};\n{text}\nStructuredBuffer<float> from; RWStructuredBuffer<float> o;\n\
             float next(float v) {{ float last = kept.x; kept = v; return last; }}\n\
             [shader(\"compute\")] [numthreads(1,1,1)] void main(uint3 i : SV_DispatchThreadID) {{ if (from[i.x] > 2) next(from[i.x]); o[i.x] = next(1) + more(i.x); }}"
        );
        let shader = compile(&text);
        // what has gone through once has nothing left to zero
        assert_eq!(statics_from_zero(&shader.spirv).unwrap().words, None);
        let warns: Vec<String> = shader
            .warnings
            .iter()
            .filter(|w| w.code == "shader.unset_static")
            .map(|w| w.message.clone())
            .collect();
        (count_privates(&shader.spirv), warns)
    }

    #[test]
    fn only_a_static_without_a_first_value_gets_one() {
        let none = "float more(uint i) { return 0; }";
        // kept is read before write on the false branch of `if (from[i.x] > 2)` -> gets 0
        assert_eq!(statics(&format!("static float3 kept; {none}")).0, [1, 0]);
        // kept already initialized at start of main -> stays as written
        assert_eq!(statics(&format!("static float3 kept = float3(1, 2, 3); {none}")).0, [0, 1]);
        // arrays (s, list) are NOT zeroed, only warned; kept and set already have first values
        let more = "static S s[3]; static float list[4]; static uint2 set = uint2(7, 8); \
                    float more(uint i) { float v = s[i].a.y + list[i] + set.x; s[i].a = 1; list[i] = 2; set.x++; return v + s[i].c[1] + list[3 - i]; }";
        let (counts, warns) = statics(&format!("static float3 kept = 0; {more}"));
        assert_eq!(counts, [0, 4]);
        assert_eq!(warns.len(), 2, "{warns:?}");
        assert!(warns.iter().any(|w| w.contains("`s`")));
        assert!(warns.iter().any(|w| w.contains("`list`")));
    }

    #[test]
    fn written_on_every_way_gets_no_zero() {
        let shader = compile(
            "static float3 g;\nStructuredBuffer<float> from; RWStructuredBuffer<float> o;\n\
             float read_g() { return g.x + g.y + g.z; }\n\
             [shader(\"compute\")] [numthreads(1,1,1)] void main(uint3 i : SV_DispatchThreadID) {\n\
                 if (from[i.x] > 0) { g = float3(1, 2, 3); } else { g = float3(4, 5, 6); }\n\
                 o[i.x] = read_g();\n\
             }",
        );
        // Written on both branches before read_g() -> stays untouched (0 zeroed)
        assert_eq!(count_privates(&shader.spirv)[0], 0);
        assert!(shader.warnings.iter().all(|w| w.code != "shader.unset_static"));
    }

    #[test]
    fn written_on_one_way_only_gets_zero() {
        let shader = compile(
            "static float3 g;\nStructuredBuffer<float> from; RWStructuredBuffer<float> o;\n\
             float read_g() { return g.x + g.y + g.z; }\n\
             [shader(\"compute\")] [numthreads(1,1,1)] void main(uint3 i : SV_DispatchThreadID) {\n\
                 if (from[i.x] > 0) { g = float3(1, 2, 3); }\n\
                 o[i.x] = read_g();\n\
             }",
        );
        assert_eq!(count_privates(&shader.spirv), [1, 0]);
        assert!(shader.warnings.iter().all(|w| w.code != "shader.unset_static"));
    }

    #[test]
    fn written_through_call_gets_no_zero() {
        let shader = compile(
            "static float3 g;\nStructuredBuffer<float> from; RWStructuredBuffer<float> o;\n\
             void init(float v) { g = float3(v, v + 1, v + 2); }\n\
             float read_g() { return g.x + g.y + g.z; }\n\
             [shader(\"compute\")] [numthreads(1,1,1)] void main(uint3 i : SV_DispatchThreadID) {\n\
                 init(from[i.x]);\n\
                 o[i.x] = read_g();\n\
             }",
        );
        assert_eq!(count_privates(&shader.spirv)[0], 0);
    }

    #[test]
    fn array_read_before_write_warns_with_place_and_gets_no_zero() {
        let shader = compile(
            "// line 1\nstatic float3 gArr[8];\nStructuredBuffer<uint> from; RWStructuredBuffer<float> o;\n\
             float use_it(uint k) { return gArr[k].x; }\n\
             [shader(\"compute\")] [numthreads(1,1,1)] void main(uint3 i : SV_DispatchThreadID) {\n\
                 o[i.x] = use_it(from[i.x] & 7);\n\
             }",
        );
        assert_eq!(count_privates(&shader.spirv)[0], 0, "arrays never get 0");
        let w = shader.warnings.iter().find(|w| w.code == "shader.unset_static").expect("expected warning");
        assert!(w.message.contains("gArr") && w.message.contains("may be read before it is set"), "{w:?}");
        let place = w.place.as_ref().expect("expected place");
        assert_eq!((place.file.as_str(), place.line), ("made.slang", 2));
    }

    #[test]
    fn array_filled_in_loop_gives_no_warning() {
        let shader = compile(
            "static float3 gArr[8];\nStructuredBuffer<uint> from; RWStructuredBuffer<float> o;\n\
             float use_it(uint k) { return gArr[k].x; }\n\
             [shader(\"compute\")] [numthreads(1,1,1)] void main(uint3 i : SV_DispatchThreadID) {\n\
                 [loop] for (uint k = 0; k < 8; k++) { gArr[k] = float3(k, 1, 2); }\n\
                 o[i.x] = use_it(from[i.x] & 7);\n\
             }",
        );
        assert_eq!(count_privates(&shader.spirv)[0], 0);
        let warns: Vec<_> = shader.warnings.iter().filter(|w| w.code == "shader.unset_static").collect();
        assert!(warns.is_empty(), "loop-initialized array must not warn: {warns:?}");
    }

    #[test]
    fn array_partially_written_then_indexed_through_call_gives_no_false_warning() {
        let shader = compile(
            "static float gArr[4];\nStructuredBuffer<uint> from; RWStructuredBuffer<float> o;\n\
             float get(uint k) { return gArr[k]; }\n\
             [shader(\"compute\")] [numthreads(1,1,1)] void main(uint3 i : SV_DispatchThreadID) {\n\
                 gArr[0] = 1.0;\n\
                 o[i.x] = get(from[i.x] & 3);\n\
             }",
        );
        let warns: Vec<_> = shader.warnings.iter().filter(|w| w.code == "shader.unset_static").collect();
        assert!(warns.is_empty(), "dynamic index after partial write is not surely early: {warns:?}");
    }

    #[test]
    fn array_written_at_zero_but_read_at_two_warns() {
        let shader = compile(
            "static const uint N = 4; static float gArr[N];\nRWStructuredBuffer<float> o;\n\
             float get2() { return gArr[2]; }\n\
             [shader(\"compute\")] [numthreads(1,1,1)] void main(uint3 i : SV_DispatchThreadID) {\n\
                 gArr[0] = 1.0;\n\
                 o[i.x] = get2();\n\
             }",
        );
        let warns: Vec<_> = shader.warnings.iter().filter(|w| w.code == "shader.unset_static").collect();
        assert_eq!(warns.len(), 1, "{warns:?}");
        assert!(warns[0].message.contains("gArr"));
        let place = warns[0].place.as_ref().expect("place on same line as static const");
        assert_eq!((place.file.as_str(), place.line), ("made.slang", 1));
    }
}
