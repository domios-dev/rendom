//! Two additions to what Slang writes, because Slang has no words for them.

const VERSION_1_4: u32 = 0x0001_0400;
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_CAPABILITY: u32 = 17;
const OP_TYPE_FLOAT: u32 = 22;
const SIGNED_ZERO_INF_NAN_PRESERVE: (u32, u32) = (4466, 4461); // capability, execution mode

/// Tells the driver that infinities and NaN count, for every width of float in the module. Without it the driver may
/// assume that they never occur: it leaves out a write it can prove to be one, and takes `x * 0` and `x - x` for 0.
/// The pixel then looks sound and no check of the frame can find it.
///
/// None when this is not SPIR-V as Slang writes it (1.4 or later, where the mode needs no extension).
pub(crate) fn keep_infinities(words: &[u32]) -> Option<Vec<u32>> {
    if words.len() < 5 || words[0] != 0x0723_0203 || words[1] < VERSION_1_4 {
        return None;
    }
    let (capability, mode) = SIGNED_ZERO_INF_NAN_PRESERVE;
    let (mut after_capabilities, mut after_entries) = (5, None);
    let (mut entries, mut widths) = (vec![], vec![]);
    let mut at = 5;
    while at < words.len() {
        let length = (words[at] >> 16) as usize;
        let op = words.get(at..at + length).filter(|op| !op.is_empty())?;
        at += length;
        match (op[0] & 0xffff, op) {
            (OP_CAPABILITY, [_, c]) => {
                if *c == capability {
                    return Some(words.into()); // it is there already
                }
                after_capabilities = at;
            }
            (OP_ENTRY_POINT, [_, _, id, ..]) => {
                entries.push(*id);
                after_entries = Some(at);
            }
            (OP_TYPE_FLOAT, [_, _, width, ..]) => widths.push(*width),
            _ => {}
        }
    }
    let after_entries = after_entries?;
    if widths.is_empty() {
        return Some(words.into());
    }
    widths.sort_unstable();
    widths.dedup();
    let mut out = Vec::with_capacity(words.len() + 2 + 4 * entries.len() * widths.len());
    out.extend_from_slice(&words[..after_capabilities]);
    out.extend([2 << 16 | OP_CAPABILITY, capability]);
    out.extend_from_slice(&words[after_capabilities..after_entries]);
    for entry in entries {
        for width in &widths {
            out.extend([4 << 16 | OP_EXECUTION_MODE, entry, mode, *width]);
        }
    }
    out.extend_from_slice(&words[after_entries..]);
    Some(out)
}

/// A shader that answers for many rays in one thread stores 1 here at its start and 2 before each ray.
const MARK: &str = "start_of_ray";
const OP_NAME: u32 = 5;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_CONSTANT_NULL: u32 = 46;
const OP_VARIABLE: u32 = 59;
const OP_STORE: u32 = 62;
const OP_COPY_MEMORY: u32 = 63;
const PRIVATE: u32 = 6;

/// Gives every ray the `static` variables as a thread has them when it starts, those of a film's functions among them.
///
/// A function of a film may keep something in a `static` from one call to the next. With one ray for each thread that
/// memory ends with the ray. A thread that goes on with another ray must forget it, or the picture depends on which
/// ray went before. The shader cannot do that itself: it does not know the names. So where it stores 1 in
/// [`MARK`], all of them are copied, and where it stores 2 they are written back. Those without a first value get 0.
///
/// A module without the mark stays as it is. None when the words are no SPIR-V.
pub(crate) fn start_each_ray_anew(words: &[u32]) -> Option<Vec<u32>> {
    let mut ops: Vec<&[u32]> = vec![];
    let mut at = 5;
    while at < words.len() {
        let op = words.get(at..at + (words[at] >> 16) as usize).filter(|op| !op.is_empty())?;
        ops.push(op);
        at += op.len();
    }
    let kind = |op: &[u32]| op[0] & 0xffff;
    let named = |op: &[u32]| {
        let bytes: Vec<u8> = op[2..].iter().flat_map(|w| w.to_le_bytes()).take_while(|b| *b != 0).collect();
        bytes == MARK.as_bytes()
    };
    let Some(mark) = ops.iter().find(|op| kind(op) == OP_NAME && named(op)).map(|op| op[1]) else {
        return Some(words.into());
    };
    // what a pointer to a private variable points to, the types that can be 0, and the numbers 1 and 2
    let (mut targets, mut plain, mut numbers) = (vec![], vec![], vec![]);
    // the variable and the type of its pointer
    let mut statics: Vec<(u32, u32)> = vec![];
    for op in &ops {
        match (kind(op), &op[1..]) {
            // bool, int, float
            (OP_TYPE_BOOL..=OP_TYPE_FLOAT, [id, ..]) => plain.push(*id),
            // vector, matrix, array
            (23 | 24 | 28, [id, of, ..]) if plain.contains(of) => plain.push(*id),
            (OP_TYPE_STRUCT, [id, members @ ..]) if members.iter().all(|m| plain.contains(m)) => plain.push(*id),
            (OP_TYPE_POINTER, [id, PRIVATE, target]) => targets.push((*id, *target)),
            (OP_CONSTANT, [_, id, value]) if matches!(value, 1 | 2) => numbers.push((*id, *value)),
            (OP_VARIABLE, [pointer, id, PRIVATE, ..]) if *id != mark => statics.push((*id, *pointer)),
            _ => {}
        }
    }
    let target = |pointer: u32| targets.iter().find(|t: &&(u32, u32)| t.0 == pointer).map(|t| t.1);
    let mut next = words[3];
    let mut id = || {
        next += 1;
        next - 1
    };
    let copies: Vec<u32> = statics.iter().map(|_| id()).collect();
    let mut out = words[..5].to_vec();
    let mut marks = [0, 0];
    for op in ops {
        match (kind(op), &op[1..]) {
            (OP_ENTRY_POINT, rest) => {
                // it lists all variables it uses
                out.push(((op.len() + copies.len()) as u32) << 16 | OP_ENTRY_POINT);
                out.extend_from_slice(rest);
                out.extend_from_slice(&copies);
            }
            (OP_VARIABLE, [pointer, variable, PRIVATE, first @ ..]) if *variable != mark => {
                let place = statics.iter().position(|s| s.0 == *variable)?;
                let of = target(*pointer)?;
                if first.is_empty() && plain.contains(&of) {
                    let zero = id();
                    out.extend([3 << 16 | OP_CONSTANT_NULL, of, zero, 5 << 16 | OP_VARIABLE, *pointer, *variable, PRIVATE, zero]);
                } else {
                    out.extend_from_slice(op);
                }
                out.extend([4 << 16 | OP_VARIABLE, *pointer, copies[place], PRIVATE]);
            }
            (OP_STORE, [variable, value, ..]) if *variable == mark => {
                let which = numbers.iter().find(|n| n.0 == *value)?.1;
                marks[which as usize - 1] += 1;
                for (copy, (variable, ..)) in copies.iter().zip(&statics) {
                    let [to, from] = if which == 1 { [copy, variable] } else { [variable, copy] };
                    out.extend([3 << 16 | OP_COPY_MEMORY, *to, *from]);
                }
            }
            _ => out.extend_from_slice(op),
        }
    }
    out[3] = next;
    // the name alone, without both places, would be a promise not kept
    (marks[0] == 1 && marks[1] > 0).then_some(out)
}
