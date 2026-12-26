//! A `static` variable without a first value starts at 0, as HLSL promises, where it may be read before it is set.
//!
//! Slang leaves such a variable unset. It then holds what lay in the register before, which depends on what ran there: a
//! film whose code read one of them got another pixel in one of six runs, and only when a pass was cut in another way.
//!
//! The 0 is not free: the driver has to keep the variable from the start of the shader on, and with arrays that made a
//! frame a tenth slower and its first start take minutes. So every way through the program is followed, and only a
//! non-array static that may be read too early gets it. An array (or struct containing one) gets none; if it is read
//! where the entry point reaches and nothing reachable writes to it, its author is warned.
use std::collections::{BTreeSet, HashMap, HashSet};
use std::ops::{Range, RangeInclusive};

const NAME: u32 = 5;
const EXT_INST_IMPORT: u32 = 11;
const EXTENDED: u32 = 12;
const ENTRY_POINT: u32 = 15;
const TYPE_INT: u32 = 21;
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
const COPY_MEMORY: RangeInclusive<u32> = 63..=64;
const ACCESS_CHAINS: RangeInclusive<u32> = 65..=66;
const PTR_ACCESS_CHAINS: RangeInclusive<u32> = 67..=68;
const COPY_OBJECT: u32 = 83;
const SELECT: u32 = 169;
const ATOMICS: RangeInclusive<u32> = 227..=244;
const PHI: u32 = 245;
const LABEL: u32 = 248;
const BRANCH: u32 = 249;
const BRANCH_CONDITIONAL: u32 = 250;
const SWITCH: u32 = 251;
const RETURNS: RangeInclusive<u32> = 253..=254;
const PRIVATE: u32 = 6;

fn kind(op: &[u32]) -> u32 {
    op[0] & 0xffff
}

/// What was done about them.
#[derive(Debug, PartialEq)]
pub(crate) struct Statics {
    /// The program in which those that need it have a first value, if there are any.
    pub words: Option<Vec<u32>>,
    /// Names of arrays read where the entry point reaches and nothing reachable writes to them.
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
    if (program.plains.is_empty() && program.arrays.is_empty()) || program.entries.is_empty() {
        return Some(found);
    }
    let (mut known, mut early) = (HashMap::new(), Bits::new(program.words));
    let (mut arrays_read, mut arrays_written) = (HashSet::new(), HashSet::new());
    for &entry in &program.entries {
        let open = program.follow(entry, &mut known);
        early.join(&open.early, |a, b| a | b);
        arrays_read.extend(open.arrays_read);
        arrays_written.extend(open.arrays_written);
    }
    let zeroed: HashSet<u32> = program
        .plains
        .iter()
        .filter(|(_, of)| early.any(&of.place))
        .map(|(id, _)| *id)
        .collect();
    for &id in &program.arrays {
        if arrays_read.contains(&id) && !arrays_written.contains(&id) {
            let name = ops.iter().find(|op| kind(op) == NAME && op[1] == id).map(|op| text(&op[2..]));
            found.unset.extend(name.filter(|n| !n.is_empty()));
        }
    }
    found.unset.sort_unstable();
    found.unset.dedup();
    if zeroed.is_empty() {
        return Some(found);
    }
    let (mut next, mut zeros, mut out) = (head[3], HashMap::new(), head.to_vec());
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

/// One bit for each scalar word of all non-array statics.
#[derive(Clone, PartialEq)]
struct Bits(Vec<u64>);

impl Bits {
    fn new(words: usize) -> Self {
        Self(vec![0; words.div_ceil(64)])
    }
    fn get(&self, i: usize) -> bool {
        (self.0[i / 64] >> (i % 64)) & 1 != 0
    }
    fn set(&mut self, range: &Range<usize>) {
        range.clone().for_each(|i| self.0[i / 64] |= 1 << (i % 64));
    }
    fn any(&self, range: &Range<usize>) -> bool {
        range.clone().any(|i| self.get(i))
    }
    fn join(&mut self, other: &Self, how: impl Fn(u64, u64) -> u64) {
        self.0.iter_mut().zip(&other.0).for_each(|(a, b)| *a = how(*a, *b));
    }
}

#[derive(Clone)]
struct State {
    sure: Bits,
    early: Bits,
    arrays_read: HashSet<u32>,
    arrays_written: HashSet<u32>,
}

impl State {
    fn new(words: usize) -> Self {
        let bits = Bits::new(words);
        Self { sure: bits.clone(), early: bits, arrays_read: HashSet::new(), arrays_written: HashSet::new() }
    }
}

struct Plain {
    place: Range<usize>,
    ty: u32,
}

#[derive(Clone)]
enum Target {
    Plain { place: Range<usize>, ty: u32, exact: bool },
    Array(u32),
}

#[derive(Default)]
struct Program<'a> {
    types: HashMap<u32, &'a [u32]>,
    int64_types: HashSet<u32>,
    int64_vals: HashSet<u32>,
    non_semantic: HashSet<u32>,
    numbers: HashMap<u32, u32>,
    pointers: HashMap<u32, u32>,
    plains: HashMap<u32, Plain>,
    arrays: HashSet<u32>,
    words: usize,
    functions: HashMap<u32, Vec<&'a [u32]>>,
    entries: Vec<u32>,
}

impl<'a> Program<'a> {
    fn read(ops: &[&'a [u32]]) -> Self {
        let mut new = Self::default();
        let mut now = None;
        for op in ops {
            let k = kind(op);
            match (k, &op[1..]) {
                (EXT_INST_IMPORT, [id, rest @ ..]) if text(rest).starts_with("NonSemantic.") => {
                    new.non_semantic.insert(*id);
                }
                (ENTRY_POINT, [_, function, ..]) => new.entries.push(*function),
                (TYPE_POINTER, [id, PRIVATE, to]) => _ = new.pointers.insert(*id, *to),
                (TYPE_INT, [id, 64, ..]) => {
                    new.types.insert(*id, op);
                    new.int64_types.insert(*id);
                }
                (19..=39, [id, ..]) => _ = new.types.insert(*id, op),
                (CONSTANT, [ty, id, value]) if new.is_int(*ty) => _ = new.numbers.insert(*id, *value),
                (CONSTANT, [ty, id, lo, 0]) if new.is_int(*ty) => _ = new.numbers.insert(*id, *lo),
                (CONSTANT_NULL, [ty, id]) if new.is_int(*ty) => _ = new.numbers.insert(*id, 0),
                (FUNCTION, [_, id, ..]) => now = Some(*id),
                (FUNCTION_END, _) => now = None,
                (VARIABLE, [pointer, id, PRIVATE]) if now.is_none() => {
                    let to = new.pointers.get(pointer).copied().unwrap_or_default();
                    match new.size(to) {
                        Some((size, false)) => {
                            let place = new.words..new.words + size;
                            new.words = place.end;
                            new.plains.insert(*id, Plain { place, ty: to });
                        }
                        Some((_, true)) => _ = new.arrays.insert(*id),
                        None => {}
                    }
                }
                _ => {}
            }
            if op.len() >= 3
                && new.int64_types.contains(&op[1])
                && (matches!(k, 1 | CONSTANT | CONSTANT_NULL | 50 | 52)
                    || (now.is_some() && !matches!(k, STORE | 63..=64 | 246..=255)))
            {
                new.int64_vals.insert(op[2]);
            }
            if let Some(now) = now {
                new.functions.entry(now).or_default().push(op);
            }
        }
        new
    }

    fn is_int(&self, ty: u32) -> bool {
        self.types.get(&ty).is_some_and(|op| kind(op) == TYPE_INT)
    }

    /// Scalar words of a non-array type, or `(0, true)` if an array is inside it. None for what cannot be 0.
    fn size(&self, ty: u32) -> Option<(usize, bool)> {
        let op = self.types.get(&ty)?;
        match (kind(op), &op[2..]) {
            (20..=22, _) => Some((1, false)),
            (TYPE_VECTOR | TYPE_MATRIX, [of, count, ..]) => {
                let (n, array) = self.size(*of)?;
                Some((if array { 0 } else { n.checked_mul(*count as usize)? }, array))
            }
            (TYPE_ARRAY, [of, _]) => self.size(*of).map(|_| (0, true)),
            (TYPE_STRUCT, parts) => parts.iter().try_fold((0usize, false), |(sum, array), part| {
                let (n, own) = self.size(*part)?;
                let array = array || own;
                Some((if array { 0 } else { sum.checked_add(n)? }, array))
            }),
            _ => None,
        }
    }

    /// The part of a non-array static that a chain of indices leads to, and whether each index is known.
    fn inside(&self, mut place: Range<usize>, mut ty: u32, indices: &[u32]) -> (Range<usize>, u32, bool) {
        for index in indices {
            let Some((op, &i)) = self.types.get(&ty).zip(self.numbers.get(index)) else {
                return (place, ty, false);
            };
            let i = i as usize;
            let (before, part) = match (kind(op), &op[2..]) {
                (TYPE_STRUCT, parts) if i < parts.len() => {
                    (parts[..i].iter().filter_map(|p| self.size(*p)).map(|s| s.0).sum(), parts[i])
                }
                (TYPE_VECTOR | TYPE_MATRIX, [of, ..]) => (i * self.size(*of).map_or(0, |s| s.0), *of),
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
        known.insert(function, State::new(self.words));
        let ops: &[&[u32]] = self.functions.get(&function).map_or(&[], |ops| ops);
        let blocks: Vec<&[&[u32]]> = ops.split(|op| kind(op) == LABEL).skip(1).collect();
        if blocks.is_empty() {
            return State::new(self.words);
        }
        let number: HashMap<u32, usize> =
            ops.iter().filter(|op| kind(op) == LABEL).enumerate().map(|(n, op)| (op[1], n)).collect();
        let places = self.places(ops);

        // Phase 1: fixed point of surely-written non-array words at each reachable block entry.
        let mut at: Vec<Option<Bits>> = vec![None; blocks.len()];
        let mut end: Option<Bits> = None;
        at[0] = Some(Bits::new(self.words));
        let mut open = BTreeSet::from([0usize]);
        while let Some(block) = open.pop_first() {
            let Some(mut sure) = at[block].clone() else { continue };
            for op in blocks[block] {
                match (kind(op), &op[1..]) {
                    (k, [ptr, ..]) if k == STORE || COPY_MEMORY.contains(&k) => {
                        if let Some(Target::Plain { place, exact: true, .. }) = places.get(ptr) {
                            sure.set(place);
                        }
                    }
                    (FUNCTION_CALL, [_, _, callee, ..]) => sure.join(&self.follow(*callee, known).sure, |a, b| a | b),
                    _ => {}
                }
            }
            let Some(last) = blocks[block].last() else { continue };
            if RETURNS.contains(&kind(last)) {
                match &mut end {
                    Some(end) => end.join(&sure, |a, b| a & b),
                    None => end = Some(sure),
                }
                continue;
            }
            for to in successors(last, &self.int64_vals).into_iter().filter_map(|label| number.get(&label)) {
                let old = at[*to].clone();
                match &mut at[*to] {
                    Some(there) => there.join(&sure, |a, b| a & b),
                    there => *there = Some(sure.clone()),
                }
                if at[*to] != old {
                    open.insert(*to);
                }
            }
        }

        // Phase 2: evaluate reads and reachable array accesses against converged `sure`.
        let (mut early, mut arrays_read, mut arrays_written) = (Bits::new(self.words), HashSet::new(), HashSet::new());
        for (block, start) in at.into_iter().enumerate() {
            let Some(mut sure) = start else { continue };
            for op in blocks[block] {
                self.step_reads(op, &places, &mut sure, &mut early, &mut arrays_read, &mut arrays_written, known);
            }
        }
        let state = State { sure: end.unwrap_or_else(|| Bits::new(self.words)), early, arrays_read, arrays_written };
        known.insert(function, state.clone());
        state
    }

    #[allow(clippy::too_many_arguments)]
    fn step_reads(
        &self,
        op: &[u32],
        places: &HashMap<u32, Target>,
        sure: &mut Bits,
        early: &mut Bits,
        arrays_read: &mut HashSet<u32>,
        arrays_written: &mut HashSet<u32>,
        known: &mut HashMap<u32, State>,
    ) {
        let on_early = |sure: &Bits, early: &mut Bits, place: &Range<usize>| {
            place.clone().filter(|&i| !sure.get(i)).for_each(|i| early.0[i / 64] |= 1 << (i % 64));
        };
        let on_unknown = |sure: &Bits, early: &mut Bits, aw: &mut HashSet<u32>, id: u32| {
            match places.get(&id) {
                Some(Target::Plain { place, .. }) => on_early(sure, early, place),
                Some(Target::Array(aid)) => _ = aw.insert(*aid),
                None => {}
            }
        };
        match (kind(op), &op[1..]) {
            (LOAD, [_, _, ptr, ..]) => match places.get(ptr) {
                Some(Target::Plain { place, .. }) => on_early(sure, early, place),
                Some(Target::Array(id)) => _ = arrays_read.insert(*id),
                None => {}
            },
            (STORE, [ptr, value, ..]) => {
                on_unknown(sure, early, arrays_written, *value);
                match places.get(ptr) {
                    Some(Target::Plain { place, exact: true, .. }) => sure.set(place),
                    Some(Target::Array(id)) => _ = arrays_written.insert(*id),
                    _ => {}
                }
            }
            (k, [target, source, ..]) if COPY_MEMORY.contains(&k) => {
                match places.get(source) {
                    Some(Target::Plain { place, .. }) => on_early(sure, early, place),
                    Some(Target::Array(id)) => _ = arrays_read.insert(*id),
                    None => {}
                }
                match places.get(target) {
                    Some(Target::Plain { place, exact: true, .. }) => sure.set(place),
                    Some(Target::Array(id)) => _ = arrays_written.insert(*id),
                    _ => {}
                }
            }
            (FUNCTION_CALL, [_, _, callee, args @ ..]) => {
                args.iter().for_each(|&id| on_unknown(sure, early, arrays_written, id));
                let sub = self.follow(*callee, known);
                for i in 0..early.0.len() {
                    early.0[i] |= sub.early.0[i] & !sure.0[i];
                }
                sure.join(&sub.sure, |a, b| a | b);
                arrays_read.extend(&sub.arrays_read);
                arrays_written.extend(&sub.arrays_written);
            }
            _ => {
                for id in pointer_operands(op, &self.non_semantic) {
                    on_unknown(sure, early, arrays_written, id);
                }
            }
        }
    }

    /// Statics and pointer chains rooted at them.
    fn places(&self, ops: &[&[u32]]) -> HashMap<u32, Target> {
        let mut places: HashMap<u32, Target> = self
            .plains
            .iter()
            .map(|(id, of)| (*id, Target::Plain { place: of.place.clone(), ty: of.ty, exact: true }))
            .chain(self.arrays.iter().map(|id| (*id, Target::Array(*id))))
            .collect();
        let mut changed = true;
        while changed {
            changed = false;
            for op in ops {
                let k = kind(op);
                if op.len() < 4 || places.contains_key(&op[2]) {
                    continue;
                }
                let Some(base) = places.get(&op[3]).cloned() else { continue };
                let next = match (k, base) {
                    (k, Target::Plain { place, ty, exact: true }) if ACCESS_CHAINS.contains(&k) => {
                        let (place, ty, exact) = self.inside(place, ty, &op[4..]);
                        Target::Plain { place, ty, exact }
                    }
                    (k, Target::Plain { place, ty, .. }) if PTR_ACCESS_CHAINS.contains(&k) => {
                        Target::Plain { place, ty, exact: false }
                    }
                    (k, base) if ACCESS_CHAINS.contains(&k) || PTR_ACCESS_CHAINS.contains(&k) || k == COPY_OBJECT => base,
                    _ => continue,
                };
                places.insert(op[2], next);
                changed = true;
            }
        }
        places
    }
}

/// Pointer operands of instructions other than LOAD/STORE/COPY_MEMORY/CALL that can carry a Private pointer.
fn pointer_operands(op: &[u32], non_semantic: &HashSet<u32>) -> Vec<u32> {
    match (kind(op), &op[1..]) {
        (EXTENDED, [_, _, set, _, args @ ..]) if !non_semantic.contains(set) => args.to_vec(),
        (SELECT, [_, _, _, a, b]) => vec![*a, *b],
        (PHI, [_, _, pairs @ ..]) => pairs.as_chunks::<2>().0.iter().map(|p| p[0]).collect(),
        (117 | 121 | 122 | 124, [_, _, src]) => vec![*src],
        (401..=403, [_, _, a, b]) => vec![*a, *b],
        (228, [ptr, ..]) => vec![*ptr],
        (k, [_, _, ptr, ..]) if ATOMICS.contains(&k) => vec![*ptr],
        _ => vec![],
    }
}

fn successors(last: &[u32], int64_vals: &HashSet<u32>) -> Vec<u32> {
    match (kind(last), &last[1..]) {
        (BRANCH, [to]) => vec![*to],
        (BRANCH_CONDITIONAL, [_, a, b, ..]) => vec![*a, *b],
        (SWITCH, [selector, default, cases @ ..]) => {
            let step = if int64_vals.contains(selector) { 3 } else { 2 };
            std::iter::once(*default).chain(cases.chunks_exact(step).map(|p| p[step - 1])).collect()
        }
        _ => vec![],
    }
}

/// Finds the file and 1-based line/column where an uninitialized `static ... <name>` is declared.
/// Returns `None` unless the declaration is found uniquely and with certainty.
pub(crate) fn find_static(
    name: &str,
    files: &[(String, Option<String>)],
    mut read: impl FnMut(&str) -> Option<std::sync::Arc<[u8]>>,
) -> Option<crate::Place> {
    let sources: Vec<(String, String)> = files
        .iter()
        .filter(|(_, h)| h.is_some())
        .filter_map(|(p, _)| Some((p.clone(), String::from_utf8_lossy(&read(p)?).into_owned())))
        .collect();
    let unique = |target: &str| {
        let mut found = find_decl_in(&sources, target);
        (found.len() == 1).then(|| found.pop().unwrap())
    };
    if let Some(place) = unique(name) {
        return Some(place);
    }
    if !find_decl_in(&sources, name).is_empty() {
        return None;
    }
    let (base, suffix) = name.rsplit_once('_')?;
    (!base.is_empty() && !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit()))
        .then(|| unique(base))
        .flatten()
}

fn find_decl_in(sources: &[(String, String)], name: &str) -> Vec<crate::Place> {
    let mut found = vec![];
    for (path, text) in sources {
        let stripped = strip_comments(text);
        let (mut cur_file, mut cur_line, mut pos) = (path.clone(), 1u32, 0usize);
        let mut lines = vec![];
        for raw in stripped.split_inclusive('\n') {
            if let Some(rest) = raw.trim_start().strip_prefix("#line ") {
                let mut parts = rest.trim().splitn(2, char::is_whitespace);
                if let Some(n) = parts.next().and_then(|s| s.parse::<u32>().ok()) {
                    cur_line = n;
                    if let Some(f) = parts.next().map(str::trim).and_then(|s| s.strip_prefix('"')?.strip_suffix('"')) {
                        cur_file = f.to_owned();
                    }
                    lines.push((cur_file.clone(), cur_line, pos));
                    pos += raw.len();
                    continue;
                }
            }
            lines.push((cur_file.clone(), cur_line, pos));
            cur_line += 1;
            pos += raw.len();
        }
        let mut start = 0;
        for (i, b) in stripped.bytes().enumerate() {
            if matches!(b, b';' | b'{' | b'}') {
                if b == b';'
                    && let Some(rel) = match_static_decl(&stripped[start..i], name)
                {
                    let byte = start + rel;
                    let idx = lines.partition_point(|(_, _, s)| *s <= byte).saturating_sub(1);
                    let (file, line, ls) = &lines[idx];
                    found.push(crate::Place { file: file.clone(), line: *line, column: (byte - *ls + 1) as u32 });
                }
                start = i + 1;
            }
        }
    }
    found
}

/// Replaces `// ...` and `/* ... */` with spaces while preserving `\n` so line/column offsets stay exact.
fn strip_comments(text: &str) -> String {
    let b = text.as_bytes();
    let (mut out, mut i) = (Vec::with_capacity(b.len()), 0);
    while i < b.len() {
        if b.get(i..i + 2) == Some(b"//") {
            while i < b.len() && b[i] != b'\n' {
                out.push(b' ');
                i += 1;
            }
        } else if b.get(i..i + 2) == Some(b"/*") {
            out.extend_from_slice(b"  ");
            i += 2;
            while i < b.len() {
                if b.get(i..i + 2) == Some(b"*/") {
                    out.extend_from_slice(b"  ");
                    i += 2;
                    break;
                }
                out.push(if b[i] == b'\n' { b'\n' } else { b' ' });
                i += 1;
            }
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).unwrap_or_else(|_| text.to_owned())
}

/// If `stmt` (without trailing `;`) is a non-const `static` variable declaration declaring an uninitialized `name`,
/// returns the byte offset of `name` in `stmt`.
fn match_static_decl(stmt: &str, name: &str) -> Option<usize> {
    let mut base = 0;
    loop {
        base += stmt[base..].len() - stmt[base..].trim_start().len();
        if stmt[base..].starts_with('#') {
            base += stmt[base..].find('\n').map_or(stmt.len() - base, |n| n + 1);
            continue;
        }
        break;
    }
    let decl_start = base + "static".len();
    stmt[base..].strip_prefix("static")?.starts_with(char::is_whitespace).then_some(())?;
    let decl = &stmt[decl_start..];
    let (mut depth, mut seg, mut parts) = (0i32, 0usize, vec![]);
    for (i, b) in decl.bytes().enumerate() {
        match b {
            b'(' | b'[' => depth += 1,
            b')' | b']' => depth -= 1,
            b',' if depth == 0 => {
                parts.push((seg, i));
                seg = i + 1;
            }
            _ => {}
        }
    }
    parts.push((seg, decl.len()));
    let head = decl[parts[0].0..parts[0].1].split(['=', '[', '(']).next().unwrap_or("");
    if head.split(|c: char| !c.is_ascii_alphanumeric() && c != '_').any(|w| w == "const") {
        return None;
    }
    for (a, b) in parts {
        let item = &decl[a..b];
        if item.contains('=') || item.contains('(') {
            continue;
        }
        let before = item.split('[').next().unwrap_or(item);
        let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
        let end = before.bytes().rposition(is_id)? + 1;
        let start = before.as_bytes()[..end].iter().rposition(|&b| !is_id(b)).map_or(0, |i| i + 1);
        if &before[start..end] == name {
            return Some(decl_start + a + start);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Compiler, Optimize, Shader, ShaderSource, hash};

    fn compile(text: &str) -> Shader {
        Compiler::new().cache_dir(None).compile(&ShaderSource::text("made.slang", text)).unwrap()
    }

    fn count_privates(words: &[u32]) -> [usize; 2] {
        let (mut found, mut at, mut in_fn) = ([0, 0], 5, false);
        while at < words.len() {
            let length = (words[at] >> 16) as usize;
            match kind(&words[at..]) {
                FUNCTION => in_fn = true,
                FUNCTION_END => in_fn = false,
                VARIABLE if !in_fn && words[at + 3] == PRIVATE => found[usize::from(length == 4)] += 1,
                _ => {}
            }
            at += length;
        }
        found
    }

    fn unset_warnings(shader: &Shader) -> Vec<&crate::Diagnostic> {
        shader.warnings.iter().filter(|w| w.code == "shader.unset_static").collect()
    }

    fn statics(text: &str) -> ([usize; 2], Vec<String>) {
        let text = format!(
            "struct S {{ float3 a; bool b; int c[2]; }};\n{text}\nStructuredBuffer<float> from; RWStructuredBuffer<float> o;\n\
             float next(float v) {{ float last = kept.x; kept = v; return last; }}\n\
             [shader(\"compute\")] [numthreads(1,1,1)] void main(uint3 i : SV_DispatchThreadID) {{ if (from[i.x] > 2) next(from[i.x]); o[i.x] = next(1) + more(i.x); }}"
        );
        let shader = compile(&text);
        assert_eq!(statics_from_zero(&shader.spirv).unwrap().words, None);
        (count_privates(&shader.spirv), unset_warnings(&shader).into_iter().map(|w| w.message.clone()).collect())
    }

    #[test]
    fn only_a_static_without_a_first_value_gets_one() {
        let none = "float more(uint i) { return 0; }";
        assert_eq!(statics(&format!("static float3 kept; {none}")).0, [1, 0]);
        assert_eq!(statics(&format!("static float3 kept = float3(1, 2, 3); {none}")).0, [0, 1]);
        let more = "static S s[3]; static float list[4]; static uint2 set = uint2(7, 8); \
                    float more(uint i) { float v = s[i].a.y + list[i] + set.x; s[i].a = 1; list[i] = 2; set.x++; return v + s[i].c[1] + list[3 - i]; }";
        let (counts, warns) = statics(&format!("static float3 kept = 0; {more}"));
        assert_eq!(counts, [0, 4]);
        assert!(warns.is_empty(), "{warns:?}");
    }

    #[test]
    fn written_on_every_way_and_through_call_gets_no_zero() {
        let both = compile(
            "static float3 g;\nStructuredBuffer<float> from; RWStructuredBuffer<float> o;\n\
             float read_g() { return g.x + g.y + g.z; }\n\
             [shader(\"compute\")] [numthreads(1,1,1)] void main(uint3 i : SV_DispatchThreadID) {\n\
                 if (from[i.x] > 0) g = float3(1, 2, 3); else g = float3(4, 5, 6);\n\
                 o[i.x] = read_g();\n\
             }",
        );
        assert_eq!(count_privates(&both.spirv)[0], 0);
        let call = compile(
            "static float3 g;\nStructuredBuffer<float> from; RWStructuredBuffer<float> o;\n\
             void init(float v) { g = float3(v, v + 1, v + 2); }\n\
             float read_g() { return g.x + g.y + g.z; }\n\
             [shader(\"compute\")] [numthreads(1,1,1)] void main(uint3 i : SV_DispatchThreadID) {\n\
                 init(from[i.x]); o[i.x] = read_g();\n\
             }",
        );
        assert_eq!(count_privates(&call.spirv)[0], 0);
    }

    #[test]
    fn written_on_one_way_only_gets_zero_and_hashes_rewritten_words() {
        let shader = compile(
            "static float3 g;\nStructuredBuffer<float> from; RWStructuredBuffer<float> o;\n\
             float read_g() { return g.x + g.y + g.z; }\n\
             [shader(\"compute\")] [numthreads(1,1,1)] void main(uint3 i : SV_DispatchThreadID) {\n\
                 if (from[i.x] > 0) g = float3(1, 2, 3);\n\
                 o[i.x] = read_g();\n\
             }",
        );
        assert_eq!(count_privates(&shader.spirv), [1, 0]);
        let bytes: Vec<u8> = shader.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(shader.hash, hash([&bytes[..]]));
    }

    #[test]
    fn array_never_written_warns_and_written_helper_does_not() {
        let shader = compile(
            "// line 1\nstatic float3 gArr[8];\nStructuredBuffer<uint> from; RWStructuredBuffer<float> o;\n\
             float use_it(uint k) { return gArr[k].x; }\n\
             [shader(\"compute\")] [numthreads(1,1,1)] void main(uint3 i : SV_DispatchThreadID) {\n\
                 o[i.x] = use_it(from[i.x] & 7);\n\
             }",
        );
        assert_eq!(count_privates(&shader.spirv)[0], 0);
        let warns = unset_warnings(&shader);
        assert_eq!(warns.len(), 1, "{warns:?}");
        assert!(warns[0].message.contains("gArr") && warns[0].message.contains("may be read before it is set"));
        let place = warns[0].place.as_ref().expect("expected place");
        assert_eq!((place.file.as_str(), place.line), ("made.slang", 2));

        let helper = compile(
            "static float arr[4];\nRWStructuredBuffer<float> o;\n\
             void access(bool write, uint k) { if (write) arr[k] = 1.0; else o[k] = arr[k]; }\n\
             [shader(\"compute\")] [numthreads(1,1,1)] void main(uint3 i : SV_DispatchThreadID) {\n\
                 access(true, 0); access(false, 0);\n\
             }",
        );
        assert!(unset_warnings(&helper).is_empty(), "{:?}", helper.warnings);
    }

    #[test]
    fn literal_operands_and_debug_ext_inst_do_not_collide_with_statics() {
        let mut spv = vec![0x0723_0203, 0x0001_0400, 0, 30, 0];
        let mut emit = |k: u32, args: &[u32]| {
            spv.push(((args.len() as u32 + 1) << 16) | k);
            spv.extend_from_slice(args);
        };
        emit(ENTRY_POINT, &[5, 20]);
        emit(22, &[1, 32]); // %1 = float
        emit(TYPE_POINTER, &[2, PRIVATE, 1]);
        emit(VARIABLE, &[2, 10, PRIVATE]); // %10 = static float (id == 10)
        emit(CONSTANT, &[1, 3, 0x3f80_0000]);
        emit(FUNCTION, &[0, 20, 0, 0]);
        emit(LABEL, &[21]);
        emit(88, &[1, 22, 23, 24, 10, 3]); // OpImageSampleExplicitLod literal 10 before store
        emit(STORE, &[10, 3]);
        emit(LOAD, &[1, 25, 10]);
        emit(253, &[]);
        emit(FUNCTION_END, &[]);
        assert_eq!(statics_from_zero(&spv).unwrap().words, None);

        let src = ShaderSource::text(
            "dbg.slang",
            "static float3 g;\nstatic float arr[4];\nStructuredBuffer<float> from; RWStructuredBuffer<float> o;\n\
             float read_g() { return g.x + arr[0]; }\n\
             [shader(\"compute\")] [numthreads(1,1,1)] void main(uint3 i : SV_DispatchThreadID) {\n\
                 g = float3(from[i.x], 1, 2); o[i.x] = read_g();\n\
             }",
        );
        let plain = Compiler::new().cache_dir(None).compile(&src).unwrap();
        let debug = Compiler::new().cache_dir(None).compile(&src.debug(true)).unwrap();
        assert_eq!(count_privates(&plain.spirv)[0], 0);
        assert_eq!(count_privates(&debug.spirv)[0], 0);
        assert_eq!(unset_warnings(&plain).len(), 1);
        assert_eq!(unset_warnings(&debug).len(), 1);
    }

    #[test]
    fn int64_constants_work_for_indices_and_module_scope_switch() {
        let idx64 = compile(
            "static float3 g;\nRWStructuredBuffer<float> o;\n\
             float read_g() { return g.x + g.y + g.z; }\n\
             [shader(\"compute\")] [numthreads(1,1,1)] void main(uint3 i : SV_DispatchThreadID) {\n\
                 g[0LL] = 1.0; g[1LL] = 2.0; g[2LL] = 3.0; o[i.x] = read_g();\n\
             }",
        );
        assert_eq!(count_privates(&idx64.spirv)[0], 0);

        let mut spv = vec![0x0723_0203, 0x0001_0400, 0, 30, 0];
        let mut emit = |k: u32, args: &[u32]| {
            spv.push(((args.len() as u32 + 1) << 16) | k);
            spv.extend_from_slice(args);
        };
        emit(ENTRY_POINT, &[5, 20]);
        emit(TYPE_INT, &[1, 64, 0]);
        emit(CONSTANT, &[1, 2, 0, 0]); // %2 = 0ULL at module scope
        emit(22, &[3, 32]);
        emit(TYPE_POINTER, &[4, PRIVATE, 3]);
        emit(VARIABLE, &[4, 10, PRIVATE]);
        emit(CONSTANT, &[3, 5, 0x3f80_0000]);
        emit(FUNCTION, &[0, 20, 0, 0]);
        emit(LABEL, &[21]);
        emit(SWITCH, &[2, 23, 1, 0, 22]);
        emit(LABEL, &[22]);
        emit(LOAD, &[3, 25, 10]);
        emit(BRANCH, &[24]);
        emit(LABEL, &[23]);
        emit(STORE, &[10, 5]);
        emit(BRANCH, &[24]);
        emit(LABEL, &[24]);
        emit(253, &[]);
        emit(FUNCTION_END, &[]);
        assert!(statics_from_zero(&spv).unwrap().words.is_some());

        let sw = Compiler::new()
            .cache_dir(None)
            .compile(
                &ShaderSource::text(
                    "sw64.slang",
                    "static float g;\nStructuredBuffer<uint64_t> from; RWStructuredBuffer<float> o;\n\
                     float read_g() { return g; }\n\
                     [shader(\"compute\")] [numthreads(1,1,1)] void main(uint3 i : SV_DispatchThreadID) {\n\
                         switch (from[i.x]) { case 1ULL: o[i.x] = read_g(); break; default: g = 1.0; o[i.x] = read_g(); break; }\n\
                     }",
                )
                .optimize(Optimize::None),
            )
            .unwrap();
        assert_eq!(count_privates(&sw.spirv), [1, 0]);
    }

    #[test]
    fn find_static_never_points_to_wrong_line_and_unmangles_suffix() {
        let src = "/* static float gArr[8]; */\n\
                   static const uint N = 4;\n\
                   static float first = gArr[0];\n\
                   static float helper(uint gArr) { return gArr; }\n\
                   static\nfloat gArr[8];\n\
                   static float dup[2];\n\
                   static float dup[2];\n\
                   static float solo[4];\n";
        let files = vec![("a.slang".into(), Some("h".into()))];
        let read = |_: &str| Some(std::sync::Arc::<[u8]>::from(src.as_bytes()));
        let p = find_static("gArr", &files, read).expect("exact multi-line decl");
        assert_eq!((p.file.as_str(), p.line), ("a.slang", 6));
        assert_eq!(find_static("dup", &files, read), None);
        assert_eq!(find_static("dup_0", &files, read), None);
        let solo = find_static("solo_0", &files, read).expect("unique unmangled decl");
        assert_eq!((solo.file.as_str(), solo.line), ("a.slang", 9));
        assert_eq!(find_static("first", &files, read), None);
    }
}
