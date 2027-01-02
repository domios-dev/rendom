//! One addition to what Slang writes, because Slang has no option for it.

use std::collections::{HashMap, HashSet};

const VERSION_1_4: u32 = 0x0001_0400;
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_CAPABILITY: u32 = 17;
const OP_TYPE_FLOAT: u32 = 22;
const OP_DECORATE: u32 = 71;
const DECORATION_BINDING: u32 = 33;
const DECORATION_DESCRIPTOR_SET: u32 = 34;
const SIGNED_ZERO_INF_NAN_PRESERVE: (u32, u32) = (4466, 4461); // capability, execution mode

/// `(set, binding)` pairs statically referenced by an entry point in a SPIR-V 1.4+ module.
/// Returns `None` if the SPIR-V header or instruction stream cannot be read.
pub(crate) fn used_bindings(words: &[u32]) -> Option<HashSet<(u32, u32)>> {
    if words.len() < 5 || words[0] != 0x0723_0203 || words[1] < VERSION_1_4 {
        return None;
    }
    let mut interface = HashSet::new();
    let mut sets = HashMap::new();
    let mut bindings = HashMap::new();
    let mut at = 5;
    while at < words.len() {
        let length = (words[at] >> 16) as usize;
        let op = words.get(at..at + length).filter(|op| !op.is_empty())?;
        at += length;
        match op[0] & 0xffff {
            OP_ENTRY_POINT if op.len() > 3 => {
                // Skip null-terminated UTF-8 entry name words to reach the interface variable IDs.
                let mut i = 3;
                while i < op.len() {
                    let w = op[i];
                    i += 1;
                    if (w & 0xff) == 0
                        || (w & 0xff00) == 0
                        || (w & 0xff_0000) == 0
                        || (w & 0xff00_0000) == 0
                    {
                        break;
                    }
                }
                interface.extend(op[i..].iter().copied());
            }
            OP_DECORATE if op.len() >= 4 => match op[2] {
                DECORATION_BINDING => {
                    bindings.insert(op[1], op[3]);
                }
                DECORATION_DESCRIPTOR_SET => {
                    sets.insert(op[1], op[3]);
                }
                _ => {}
            },
            _ => {}
        }
    }
    let mut used = HashSet::new();
    for id in interface {
        if let (Some(&set), Some(&binding)) = (sets.get(&id), bindings.get(&id)) {
            used.insert((set, binding));
        }
    }
    Some(used)
}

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
