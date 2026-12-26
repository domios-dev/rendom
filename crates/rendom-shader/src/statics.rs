//! A `static` variable without a first value starts at 0, as HLSL promises.
//!
//! Slang leaves such a variable unset. It then holds what lay in the register before, which depends on what ran there: a
//! film whose code read one of them got another pixel in one of six runs, and only when a pass was cut in another way.
use std::collections::{HashMap, HashSet};

const ENTRY_POINT: u32 = 15;
const TYPE_BOOL_TO_FLOAT: std::ops::RangeInclusive<u32> = 20..=22;
const TYPE_VECTOR: u32 = 23;
const TYPE_MATRIX: u32 = 24;
const TYPE_ARRAY: u32 = 28;
const TYPE_STRUCT: u32 = 30;
const TYPE_POINTER: u32 = 32;
const CONSTANT_NULL: u32 = 46;
const FUNCTION: u32 = 54;
const FUNCTION_END: u32 = 56;
const FUNCTION_CALL: u32 = 57;
const VARIABLE: u32 = 59;
const STORE: u32 = 62;
/// Merges and branches: what comes behind them is not surely run.
const BLOCK_END: [u32; 9] = [246, 247, 249, 250, 251, 252, 253, 254, 255];
const PRIVATE: u32 = 6;

fn kind(op: &[u32]) -> u32 {
    op[0] & 0xffff
}

/// The program in which all of them have a first value. None if all have one already, or this is no SPIR-V: then it stays
/// as it is, word for word.
pub(crate) fn statics_from_zero(words: &[u32]) -> Option<Vec<u32>> {
    let (head, mut rest) = words.split_at_checked(5)?;
    let mut ops = vec![];
    while let Some(first) = rest.first() {
        let (op, after) = rest.split_at_checked((first >> 16) as usize).filter(|(op, _)| !op.is_empty())?;
        ops.push(op);
        rest = after;
    }
    // types that can be 0, and what a pointer to a static points to
    let (mut plain, mut target) = (HashSet::new(), HashMap::new());
    let mut unset = HashSet::new();
    let mut entries = HashSet::new();
    for op in &ops {
        match (kind(op), &op[1..]) {
            (ENTRY_POINT, [_, function, ..]) => _ = entries.insert(*function),
            (k, [id, ..]) if TYPE_BOOL_TO_FLOAT.contains(&k) => _ = plain.insert(*id),
            (TYPE_VECTOR | TYPE_MATRIX | TYPE_ARRAY, [id, of, ..]) if plain.contains(of) => _ = plain.insert(*id),
            (TYPE_STRUCT, [id, parts @ ..]) if parts.iter().all(|part| plain.contains(part)) => _ = plain.insert(*id),
            (TYPE_POINTER, [id, PRIVATE, to]) if plain.contains(to) => _ = target.insert(*id, *to),
            (VARIABLE, [pointer, id, PRIVATE]) if target.contains_key(pointer) => _ = unset.insert(*id),
            _ => {}
        }
    }
    // Slang writes the first values that the author gave at the start of the shader, some with a function of their own
    if entries.len() == 1 {
        let mut bodies: HashMap<u32, &[&[u32]]> = HashMap::new();
        for body in ops.split_inclusive(|op| kind(op) == FUNCTION_END) {
            if let Some(start) = body.iter().position(|op| kind(op) == FUNCTION) {
                bodies.insert(body[start][2], &body[start..]);
            }
        }
        // whatever was named before its first value may have been read
        let mut touched = HashSet::new();
        let mut inside = HashSet::new();
        let start = entries.iter().filter_map(|entry| bodies.get(entry)).flat_map(|body| body.iter());
        for op in start.take_while(|op| !BLOCK_END.contains(&kind(op))) {
            match (kind(op), &op[1..]) {
                (STORE, [to, value, ..]) => {
                    if !touched.contains(to) {
                        unset.remove(to);
                    }
                    touched.extend([*to, *value]);
                }
                (_, words) => touched.extend(words.iter().copied()),
            }
            let mut calls = vec![op];
            while let Some(call) = calls.pop() {
                if kind(call) == FUNCTION_CALL && inside.insert(call[3]) {
                    let body = bodies.get(&call[3]).copied().unwrap_or_default();
                    touched.extend(body.iter().flat_map(|op| op[1..].iter().copied()));
                    calls.extend(body);
                }
            }
        }
    }
    if unset.is_empty() {
        return None;
    }
    let mut next = head[3];
    let mut zeros: HashMap<u32, u32> = HashMap::new();
    let mut out = head.to_vec();
    for op in ops {
        match op {
            [_, pointer, id, class @ PRIVATE] if kind(op) == VARIABLE && unset.contains(id) => {
                let ty = target[pointer];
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
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Compiler, ShaderSource};

    /// Variables of the module, with and without a first value in the program.
    fn statics(text: &str) -> [usize; 2] {
        let text = format!(
            "struct S {{ float3 a; bool b; int c[2]; }};\n{text}\nStructuredBuffer<float> from; RWStructuredBuffer<float> o;\n\
             float next(float v) {{ float last = kept.x; kept = v; return last; }}\n\
             [shader(\"compute\")] [numthreads(1,1,1)] void main(uint3 i : SV_DispatchThreadID) {{ if (from[i.x] > 2) next(from[i.x]); o[i.x] = next(1) + more(i.x); }}"
        );
        let words = Compiler::new().cache_dir(None).compile(&ShaderSource::text("made.slang", text)).unwrap().spirv;
        // what has gone through once has nothing left to do
        assert_eq!(statics_from_zero(&words), None);
        let mut found = [0, 0];
        let mut at = 5;
        while at < words.len() {
            let length = (words[at] >> 16) as usize;
            if kind(&words[at..]) == VARIABLE && words[at + 3] == PRIVATE {
                found[usize::from(length == 4)] += 1;
            }
            at += length;
        }
        found
    }

    #[test]
    fn only_a_static_without_a_first_value_gets_one() {
        let none = "float more(uint i) { return 0; }";
        assert_eq!(statics(&format!("static float3 kept; {none}")), [1, 0]);
        assert_eq!(statics(&format!("static float3 kept = float3(1, 2, 3); {none}")), [0, 1]);
        // arrays and structures too, each by itself
        let more = "static S s[3]; static float list[4]; static uint2 set = uint2(7, 8); \
                    float more(uint i) { float v = s[i].a.y + list[i] + set.x; s[i].a = 1; list[i] = 2; set.x++; return v + s[i].c[1] + list[3 - i]; }";
        assert_eq!(statics(&format!("static float3 kept = 0; {more}")), [2, 2]);
    }
}
