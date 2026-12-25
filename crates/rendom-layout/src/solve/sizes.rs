//! Phase 1a: resolving object sizes, including cross-object references (`"lawn"`, `"lawn+0.3"`,
//! `"hall-1"`), with cycle detection and rejection of group references.

use super::unknown_name_error;
use crate::spec::{LayoutGroup, LayoutObject, SizeValue};
use rendom_core::{Error, Failure, Name};
use std::collections::{BTreeMap, BTreeSet};

type ResolvedSizes = (
    BTreeMap<Name, [f64; 3]>,
    BTreeMap<Name, Vec<(Name, String)>>,
    BTreeSet<Name>,
);

/// Parses a size reference string such as `"lawn"`, `"lawn+0.3"`, `"hall-1"`.
pub(crate) fn parse_size_ref(text: &str) -> Result<(&str, f64), String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("empty size reference".to_owned());
    }
    if let Some(pos) = trimmed.find(['+', '-']) {
        let name = trimmed[..pos].trim();
        let rest: String = trimmed[pos..]
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect();
        let offset = rest
            .parse::<f64>()
            .map_err(|_| format!("invalid offset in \"{text}\""))?;
        if !offset.is_finite() || name.is_empty() {
            return Err(format!("invalid size reference \"{text}\""));
        }
        Ok((name, offset))
    } else {
        Ok((trimmed, 0.0))
    }
}

/// Resolves sizes for all objects in deterministic name order.
pub(crate) fn resolve_all_sizes(
    obj_map: &BTreeMap<Name, &LayoutObject>,
    grp_map: &BTreeMap<Name, &LayoutGroup>,
    known_strs: &[&str],
) -> Result<ResolvedSizes, Error> {
    let mut sizes = BTreeMap::new();
    let mut causes = BTreeMap::new();
    let mut missing = BTreeSet::new();
    let mut errors = Vec::new();

    for oname in obj_map.keys() {
        if sizes.contains_key(oname) {
            continue;
        }
        let mut stack = Vec::new();
        if let Err(e) = resolve_size(
            oname,
            obj_map,
            grp_map,
            known_strs,
            &mut stack,
            &mut sizes,
            &mut causes,
            &mut missing,
        ) {
            errors.push(e);
        }
    }
    if let Some(err) = Error::all(errors) {
        return Err(err);
    }
    Ok((sizes, causes, missing))
}

#[allow(clippy::too_many_arguments)]
fn resolve_size(
    name: &Name,
    obj_map: &BTreeMap<Name, &LayoutObject>,
    grp_map: &BTreeMap<Name, &LayoutGroup>,
    known_strs: &[&str],
    stack: &mut Vec<Name>,
    resolved: &mut BTreeMap<Name, [f64; 3]>,
    causes: &mut BTreeMap<Name, Vec<(Name, String)>>,
    authored_missing_size: &mut BTreeSet<Name>,
) -> Result<[f64; 3], Error> {
    if let Some(&s) = resolved.get(name) {
        return Ok(s);
    }
    if let Some(pos) = stack.iter().position(|n| n == name) {
        let mut chain: Vec<&str> = stack[pos..].iter().map(Name::as_str).collect();
        chain.push(name.as_str());
        return Err(Error::new(
            Failure::Refused,
            "place.circle",
            format!("size circle: {}", chain.join(" -> ")),
            "give one of these objects a plain number for its size",
        ));
    }
    let o = obj_map[name];
    let Some(raw) = &o.size else {
        authored_missing_size.insert(name.clone());
        resolved.insert(name.clone(), [0.0, 0.0, 0.0]);
        return Ok([0.0, 0.0, 0.0]);
    };
    if raw.len() != 3 {
        return Err(Error::new(
            Failure::Refused,
            "size.missing",
            format!(
                "{name}: size must have 3 values [x, y, z], got {}",
                raw.len()
            ),
            format!("write \"size\": [width, depth, height] in metres for {name}"),
        ));
    }
    stack.push(name.clone());
    let mut out = [0.0_f64; 3];
    for (axis, val) in raw.iter().enumerate() {
        match val {
            SizeValue::Number(v) => {
                if !v.is_finite() {
                    stack.pop();
                    return Err(Error::new(
                        Failure::Refused,
                        "size.missing",
                        format!("{name}: size on axis {axis} is not finite"),
                        format!("give finite positive metres for {name}.size"),
                    ));
                }
                if *v <= 0.0 {
                    authored_missing_size.insert(name.clone());
                }
                out[axis] = *v;
            }
            SizeValue::Ref(text) => {
                let (ref_str, offset) = parse_size_ref(text).map_err(|msg| {
                    Error::new(
                        Failure::Refused,
                        "size.invalid_ref",
                        format!("{name}: {msg}"),
                        "write another object name, optionally with + or - metres: \"lawn+0.3\"",
                    )
                })?;
                let ref_name = Name::new(ref_str).map_err(|_| {
                    unknown_name_error("object", ref_str, known_strs.iter().copied())
                })?;
                if grp_map.contains_key(&ref_name) {
                    stack.pop();
                    return Err(Error::new(
                        Failure::Refused,
                        "size.invalid_ref",
                        format!(
                            "{name}: size \"{text}\" refers to group \"{ref_name}\"; groups are not allowed in size"
                        ),
                        "refer to an object name instead of a group",
                    ));
                }
                if !obj_map.contains_key(&ref_name) {
                    stack.pop();
                    return Err(unknown_name_error(
                        "object",
                        ref_str,
                        known_strs.iter().copied(),
                    ));
                }
                let ref_sz = resolve_size(
                    &ref_name,
                    obj_map,
                    grp_map,
                    known_strs,
                    stack,
                    resolved,
                    causes,
                    authored_missing_size,
                )?;
                out[axis] = ref_sz[axis] + offset;
                causes
                    .entry(name.clone())
                    .or_default()
                    .push((ref_name.clone(), format!("size from {ref_name}")));
            }
        }
    }
    stack.pop();
    resolved.insert(name.clone(), out);
    Ok(out)
}
