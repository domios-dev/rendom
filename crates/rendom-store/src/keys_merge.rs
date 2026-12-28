//! Key-level 3-way merge for object keyframe arrays (`<object>.keys`).
//!
//! Identity of a key is `(object, time)` where time is the key's `"at"` field (numeric seconds
//! quantized to 48 kHz ticks, or strike+offset). When one author moves a key in time and another
//! edits its pose/ease/corner, both changes merge cleanly into the moved key. When two authors
//! edit different keys on the same object, both always stay. Only conflicting edits to the exact
//! same sub-field of the same key report a [`KeyConflict`].

use serde_json::{Map, Value};
use std::collections::BTreeSet;

const TICKS_PER_SECOND: f64 = 48_000.0;

/// Canonical time identity for a keyframe's `"at"` value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeyTime {
    /// Absolute timeline position in 48 kHz ticks (matching `rendom_core::TICKS_PER_SECOND`).
    Ticks(i64),
    /// Strike-relative time (`strike` name + offset in ticks).
    Strike(String, i64),
    /// Unparsed raw form (e.g. frame syntax `"24f"`).
    Raw(String),
}

impl KeyTime {
    pub fn from_value(v: &Value) -> Self {
        match v {
            Value::Number(n) => {
                if let Some(f) = n.as_f64() {
                    Self::Ticks((f * TICKS_PER_SECOND).round() as i64)
                } else {
                    Self::Raw(n.to_string())
                }
            }
            Value::String(s) => {
                let trimmed = s.trim();
                if let Some(rest) = trimmed.strip_suffix('t')
                    && let Ok(ticks) = rest.parse::<i64>()
                {
                    return Self::Ticks(ticks);
                }
                if let Some(rest) = trimmed.strip_suffix('s')
                    && let Ok(sec) = rest.parse::<f64>()
                {
                    return Self::Ticks((sec * TICKS_PER_SECOND).round() as i64);
                }
                if let Ok(sec) = trimmed.parse::<f64>() {
                    return Self::Ticks((sec * TICKS_PER_SECOND).round() as i64);
                }
                // Strike with optional +sec / -sec offset (e.g. "tower.hit+0.2")
                if let Some(cut) = trimmed.find(['+', '-']) {
                    let (name, plus) = trimmed.split_at(cut);
                    if !name.is_empty()
                        && let Ok(sec) = plus.parse::<f64>()
                    {
                        return Self::Strike(
                            name.to_string(),
                            (sec * TICKS_PER_SECOND).round() as i64,
                        );
                    }
                }
                // Could be a frame string like "24f" or plain strike name
                if trimmed.ends_with('f') && trimmed[..trimmed.len() - 1].parse::<i64>().is_ok() {
                    return Self::Raw(trimmed.to_string());
                }
                Self::Strike(trimmed.to_string(), 0)
            }
            other => Self::Raw(other.to_string()),
        }
    }

    /// True if two key times refer to the same key (within 1 tick for numeric times, matching Play7).
    pub fn matches(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Ticks(a), Self::Ticks(b)) => (a - b).abs() <= 1,
            (Self::Strike(sa, ta), Self::Strike(sb, tb)) => sa == sb && (ta - tb).abs() <= 1,
            (Self::Raw(a), Self::Raw(b)) => a == b,
            _ => false,
        }
    }

    fn sort_key(&self) -> (u8, i64, String) {
        match self {
            Self::Ticks(t) => (0, *t, String::new()),
            Self::Strike(s, t) => (1, *t, s.clone()),
            Self::Raw(r) => (2, 0, r.clone()),
        }
    }

    /// Human/machine-readable label used in per-key field paths (e.g. `"pillar.keys@1s"`).
    pub fn label(&self) -> String {
        match self {
            Self::Ticks(t) => {
                let sec = *t as f64 / TICKS_PER_SECOND;
                let rounded = (sec * 1000.0).round() / 1000.0;
                if (rounded - rounded.round()).abs() < 1e-6 {
                    format!("{}s", rounded.round() as i64)
                } else {
                    format!("{rounded}s")
                }
            }
            Self::Strike(name, 0) => name.clone(),
            Self::Strike(name, t) => {
                let sec = *t as f64 / TICKS_PER_SECOND;
                format!("{name}{sec:+.3}s")
            }
            Self::Raw(r) => r.clone(),
        }
    }
}

/// One conflicting sub-field (or delete-vs-edit conflict) on a specific key.
#[derive(Debug, Clone, PartialEq)]
pub struct KeyConflict {
    /// Canonical key time label (e.g. `"1s"`).
    pub key_label: String,
    /// Sub-field within the key (`"pos"`, `"yaw"`, `"ease"`, `"at"`, etc.), or `None` for whole-key.
    pub sub_field: Option<String>,
    /// Value in the common base.
    pub base_value: Option<Value>,
    /// Value from the other/disk side (`theirs`).
    pub their_value: Option<Value>,
    /// Value from our side (`ours`).
    pub our_value: Option<Value>,
}

impl KeyConflict {
    /// Dotted path identifying this exact key (and sub-field) for `Superseded` / `FieldConflict`.
    pub fn field_path(&self, keys_path: &str) -> String {
        match &self.sub_field {
            Some(sub) => format!("{keys_path}@{}.{sub}", self.key_label),
            None => format!("{keys_path}@{}", self.key_label),
        }
    }
}

/// Result of a 3-way merge of two `<object>.keys` arrays against a common `base`.
#[derive(Debug, Clone, PartialEq)]
pub struct KeyMergeResult {
    pub merged: Vec<Value>,
    pub conflicts: Vec<KeyConflict>,
}

/// Returns `true` when `path` addresses an object's keyframe array (`<name>.keys`).
pub fn is_object_keys_path(path: &str) -> bool {
    path.ends_with(".keys") && path.split('.').count() == 2
}

/// Parse a per-key superseded path `"pillar.keys@1s.pos"` or `"pillar.keys@1s"` into
/// `(keys_path, key_label, sub_field)`.
pub fn parse_key_subpath(field: &str) -> Option<(&str, &str, Option<&str>)> {
    let (keys_path, rest) = field.split_once('@')?;
    if !is_object_keys_path(keys_path) {
        return None;
    }
    if let Some((label, sub)) = rest.rsplit_once('.') {
        if matches!(
            sub,
            "at" | "pos" | "yaw" | "pitch" | "roll" | "scale" | "ease" | "corner"
        ) {
            return Some((keys_path, label, Some(sub)));
        }
    }
    Some((keys_path, rest, None))
}

fn key_time_of(key: &Value) -> Option<KeyTime> {
    key.get("at").map(KeyTime::from_value)
}

/// Normalize optional default key fields (`ease: "line"`, `corner: false`) for clean comparison.
fn normalized_sub_field(obj: &Map<String, Value>, field: &str) -> Option<Value> {
    match obj.get(field) {
        Some(v) => match field {
            "ease" if v.as_str() == Some("line") => None,
            "corner" if v.as_bool() == Some(false) => None,
            _ => Some(v.clone()),
        },
        None => None,
    }
}

fn non_at_similarity(a: &Value, b: &Value) -> Option<u32> {
    let (Some(oa), Some(ob)) = (a.as_object(), b.as_object()) else {
        return None;
    };
    let mut fields: BTreeSet<&str> = BTreeSet::new();
    for k in oa.keys().chain(ob.keys()) {
        if k != "at" {
            fields.insert(k.as_str());
        }
    }
    if fields.is_empty() {
        return Some(100);
    }
    let mut matches = 0u32;
    let mut diffs = 0u32;
    for f in &fields {
        if normalized_sub_field(oa, f) == normalized_sub_field(ob, f) {
            matches += 1;
        } else {
            diffs += 1;
        }
    }
    if diffs == 0 {
        // Exact match on every non-`at` field (pure time move / stretch!)
        return Some(1000 + matches * 10);
    }
    // Require `pos` to match (or at least half the payload fields when `pos` isn't present)
    // so an unrelated delete+add is never misclassified as a time-move.
    let pos_same = oa.get("pos").is_some()
        && normalized_sub_field(oa, "pos") == normalized_sub_field(ob, "pos");
    if pos_same {
        return Some(200 + matches * 10);
    }
    if matches > 0 && matches >= diffs {
        return Some(50 + matches * 10);
    }
    None
}

/// Match each key in `base` to its corresponding index in `side` (either exact `KeyTime` match or
/// detected time-move). Returns `(base_to_side, side_matched)`.
fn match_base_to_side(base: &[Value], side: &[Value]) -> (Vec<Option<usize>>, Vec<bool>) {
    let mut base_to_side: Vec<Option<usize>> = vec![None; base.len()];
    let mut side_matched: Vec<bool> = vec![false; side.len()];

    // Pass 1: exact `KeyTime` match.
    for (bi, bval) in base.iter().enumerate() {
        let Some(bt) = key_time_of(bval) else {
            continue;
        };
        if let Some((si, _)) = side.iter().enumerate().find(|(si, sval)| {
            !side_matched[*si] && key_time_of(sval).is_some_and(|st| bt.matches(&st))
        }) {
            base_to_side[bi] = Some(si);
            side_matched[si] = true;
        }
    }

    // Pass 2: detect keys moved in time (`at` changed, non-`at` payload matches).
    let mut candidates: Vec<(u32, i64, usize, usize)> = Vec::new();
    for (bi, bval) in base.iter().enumerate() {
        if base_to_side[bi].is_some() {
            continue;
        }
        let bt = key_time_of(bval);
        for (si, sval) in side.iter().enumerate() {
            if side_matched[si] {
                continue;
            }
            if let Some(score) = non_at_similarity(bval, sval) {
                let dist = match (&bt, key_time_of(sval)) {
                    (Some(KeyTime::Ticks(a)), Some(KeyTime::Ticks(b))) => (a - b).abs(),
                    _ => i64::MAX / 2,
                };
                candidates.push((score, dist, bi, si));
            }
        }
    }
    // Highest similarity first, then closest time distance.
    candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for (_score, _dist, bi, si) in candidates {
        if base_to_side[bi].is_none() && !side_matched[si] {
            base_to_side[bi] = Some(si);
            side_matched[si] = true;
        }
    }

    (base_to_side, side_matched)
}

fn values_equal_key(a: &Value, b: &Value) -> bool {
    let (Some(oa), Some(ob)) = (a.as_object(), b.as_object()) else {
        return a == b;
    };
    let mut fields: BTreeSet<&str> = BTreeSet::new();
    for k in oa.keys().chain(ob.keys()) {
        fields.insert(k.as_str());
    }
    for f in fields {
        if f == "at" {
            let same_at = match (oa.get("at"), ob.get("at")) {
                (Some(va), Some(vb)) => KeyTime::from_value(va).matches(&KeyTime::from_value(vb)),
                (None, None) => true,
                _ => false,
            };
            if !same_at {
                return false;
            }
        } else if normalized_sub_field(oa, f) != normalized_sub_field(ob, f) {
            return false;
        }
    }
    true
}

fn merge_key_objects(
    base: &Value,
    theirs: &Value,
    ours: &Value,
    ours_wins: bool,
    key_label: &str,
    conflicts: &mut Vec<KeyConflict>,
) -> Value {
    let (Some(ob), Some(ot), Some(oo)) = (base.as_object(), theirs.as_object(), ours.as_object())
    else {
        return if ours_wins {
            ours.clone()
        } else {
            theirs.clone()
        };
    };
    let mut fields: BTreeSet<String> = BTreeSet::new();
    for k in ob.keys().chain(ot.keys()).chain(oo.keys()) {
        fields.insert(k.clone());
    }
    let mut merged = Map::new();
    for f in fields {
        let bv = if f == "at" {
            ob.get(&f).cloned()
        } else {
            normalized_sub_field(ob, &f)
        };
        let tv = if f == "at" {
            ot.get(&f).cloned()
        } else {
            normalized_sub_field(ot, &f)
        };
        let ov = if f == "at" {
            oo.get(&f).cloned()
        } else {
            normalized_sub_field(oo, &f)
        };
        let same = |a: &Option<Value>, b: &Option<Value>| -> bool {
            if f == "at" {
                match (a, b) {
                    (Some(va), Some(vb)) => {
                        KeyTime::from_value(va).matches(&KeyTime::from_value(vb))
                    }
                    (None, None) => true,
                    _ => false,
                }
            } else {
                a == b
            }
        };
        let t_changed = !same(&bv, &tv);
        let o_changed = !same(&bv, &ov);
        let chosen = match (t_changed, o_changed) {
            (false, false) => bv,
            (true, false) => tv,
            (false, true) => ov,
            (true, true) => {
                if same(&tv, &ov) {
                    ov
                } else {
                    conflicts.push(KeyConflict {
                        key_label: key_label.to_string(),
                        sub_field: Some(f.clone()),
                        base_value: bv,
                        their_value: tv.clone(),
                        our_value: ov.clone(),
                    });
                    if ours_wins { ov } else { tv }
                }
            }
        };
        if let Some(val) = chosen {
            merged.insert(f, val);
        }
    }
    Value::Object(merged)
}

/// 3-way merge of two `<object>.keys` arrays (`theirs` = current/disk, `ours` = incoming/owner)
/// against their common `base` array.
pub fn merge_key_arrays(
    base: &[Value],
    theirs: &[Value],
    ours: &[Value],
    ours_wins: bool,
) -> KeyMergeResult {
    let (base_to_theirs, theirs_matched) = match_base_to_side(base, theirs);
    let (base_to_ours, ours_matched) = match_base_to_side(base, ours);

    let mut merged: Vec<Value> = Vec::new();
    let mut conflicts: Vec<KeyConflict> = Vec::new();

    // 1. Merge every key that existed in `base`.
    for (bi, bval) in base.iter().enumerate() {
        let label = key_time_of(bval)
            .map(|t| t.label())
            .unwrap_or_else(|| bi.to_string());
        match (base_to_theirs[bi], base_to_ours[bi]) {
            (None, None) => {
                // Both deleted this key.
            }
            (Some(ti), None) => {
                // `ours` deleted this key.
                let tval = &theirs[ti];
                if !values_equal_key(bval, tval) {
                    // Delete vs edit/move: delete wins; record conflict so caller knows.
                    conflicts.push(KeyConflict {
                        key_label: label,
                        sub_field: None,
                        base_value: Some(bval.clone()),
                        their_value: Some(tval.clone()),
                        our_value: None,
                    });
                }
            }
            (None, Some(oi)) => {
                // `theirs` deleted this key.
                let oval = &ours[oi];
                if !values_equal_key(bval, oval) {
                    // Delete vs edit/move: delete wins; record conflict so caller/owner can reclaim.
                    conflicts.push(KeyConflict {
                        key_label: label,
                        sub_field: None,
                        base_value: Some(bval.clone()),
                        their_value: None,
                        our_value: Some(oval.clone()),
                    });
                }
            }
            (Some(ti), Some(oi)) => {
                let tval = &theirs[ti];
                let oval = &ours[oi];
                let t_changed = !values_equal_key(bval, tval);
                let o_changed = !values_equal_key(bval, oval);
                match (t_changed, o_changed) {
                    (false, false) => merged.push(bval.clone()),
                    (true, false) => merged.push(tval.clone()),
                    (false, true) => merged.push(oval.clone()),
                    (true, true) => {
                        let out_label = key_time_of(oval)
                            .or_else(|| key_time_of(tval))
                            .map(|t| t.label())
                            .unwrap_or(label);
                        merged.push(merge_key_objects(
                            bval,
                            tval,
                            oval,
                            ours_wins,
                            &out_label,
                            &mut conflicts,
                        ));
                    }
                }
            }
        }
    }

    // 2. Include keys newly added in `theirs` and `ours`.
    let added_theirs: Vec<&Value> = theirs
        .iter()
        .enumerate()
        .filter(|(i, _)| !theirs_matched[*i])
        .map(|(_, v)| v)
        .collect();
    let added_ours: Vec<&Value> = ours
        .iter()
        .enumerate()
        .filter(|(i, _)| !ours_matched[*i])
        .map(|(_, v)| v)
        .collect();

    let mut used_ours_add = vec![false; added_ours.len()];
    for tval in added_theirs {
        let tt = key_time_of(tval);
        if let Some((oi, oval)) = added_ours.iter().enumerate().find(|(oi, oval)| {
            !used_ours_add[*oi]
                && tt
                    .as_ref()
                    .zip(key_time_of(oval).as_ref())
                    .is_some_and(|(a, b)| a.matches(b))
        }) {
            used_ours_add[oi] = true;
            if values_equal_key(tval, oval) {
                merged.push((*oval).clone());
            } else {
                let label = tt.map(|t| t.label()).unwrap_or_default();
                merged.push(merge_key_objects(
                    &Value::Object(Map::new()),
                    tval,
                    oval,
                    ours_wins,
                    &label,
                    &mut conflicts,
                ));
            }
        } else {
            merged.push(tval.clone());
        }
    }
    for (oi, oval) in added_ours.into_iter().enumerate() {
        if !used_ours_add[oi] {
            merged.push(oval.clone());
        }
    }

    // 3. Keep keys stably sorted by canonical `KeyTime`.
    merged.sort_by(|a, b| {
        let ka = key_time_of(a)
            .map(|t| t.sort_key())
            .unwrap_or((3, 0, String::new()));
        let kb = key_time_of(b)
            .map(|t| t.sort_key())
            .unwrap_or((3, 0, String::new()));
        ka.cmp(&kb)
    });

    KeyMergeResult { merged, conflicts }
}

/// Reclaim a single superseded key (or key sub-field) on an object's `keys` array without
/// clobbering other keys edited by other authors.
pub fn apply_key_reclaim(
    keys: &[Value],
    key_label: &str,
    sub_field: Option<&str>,
    mine_value: Option<&Value>,
) -> Vec<Value> {
    let target_time = KeyTime::from_value(&Value::String(key_label.to_string()));
    let mut out = keys.to_vec();
    let found_idx = out
        .iter()
        .position(|k| key_time_of(k).is_some_and(|kt| kt.matches(&target_time) || kt.label() == key_label));

    match (sub_field, mine_value) {
        (Some(sub), Some(val)) => {
            if let Some(idx) = found_idx
                && let Some(obj) = out[idx].as_object_mut()
            {
                obj.insert(sub.to_string(), val.clone());
            }
        }
        (Some(sub), None) => {
            if let Some(idx) = found_idx
                && let Some(obj) = out[idx].as_object_mut()
            {
                obj.remove(sub);
            }
        }
        (None, Some(whole_key)) => {
            if let Some(idx) = found_idx {
                out[idx] = whole_key.clone();
            } else {
                out.push(whole_key.clone());
            }
        }
        (None, None) => {
            if let Some(idx) = found_idx {
                out.remove(idx);
            }
        }
    }

    out.sort_by(|a, b| {
        let ka = key_time_of(a)
            .map(|t| t.sort_key())
            .unwrap_or((3, 0, String::new()));
        let kb = key_time_of(b)
            .map(|t| t.sort_key())
            .unwrap_or((3, 0, String::new()));
        ka.cmp(&kb)
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn different_keys_on_same_object_both_survive() {
        let base = vec![
            json!({"at": 0.0, "pos": [0.0, 0.0, 0.0]}),
            json!({"at": 1.0, "pos": [1.0, 0.0, 0.0]}),
        ];
        let theirs = vec![
            json!({"at": 0.0, "pos": [0.0, 2.0, 0.0]}),
            json!({"at": 1.0, "pos": [1.0, 0.0, 0.0]}),
        ];
        let ours = vec![
            json!({"at": 0.0, "pos": [0.0, 0.0, 0.0]}),
            json!({"at": 1.0, "pos": [1.0, 0.0, 3.0], "ease": "smooth"}),
        ];
        let res = merge_key_arrays(&base, &theirs, &ours, true);
        assert!(res.conflicts.is_empty(), "conflicts: {:?}", res.conflicts);
        assert_eq!(res.merged.len(), 2);
        assert_eq!(res.merged[0]["pos"], json!([0.0, 2.0, 0.0]));
        assert_eq!(res.merged[1]["pos"], json!([1.0, 0.0, 3.0]));
        assert_eq!(res.merged[1]["ease"], json!("smooth"));
    }

    #[test]
    fn key_moved_in_time_by_one_and_changed_by_another_keeps_both() {
        let base = vec![
            json!({"at": 0.0, "pos": [0.0, 0.0, 0.0]}),
            json!({"at": 1.0, "pos": [1.0, 0.0, 0.0]}),
        ];
        // Alice moves the 1.0s key to 2.0s.
        let theirs = vec![
            json!({"at": 0.0, "pos": [0.0, 0.0, 0.0]}),
            json!({"at": 2.0, "pos": [1.0, 0.0, 0.0]}),
        ];
        // Bob edits the 1.0s key's position and corner flag.
        let ours = vec![
            json!({"at": 0.0, "pos": [0.0, 0.0, 0.0]}),
            json!({"at": 1.0, "pos": [4.0, 0.0, 0.0], "corner": true}),
        ];
        let res = merge_key_arrays(&base, &theirs, &ours, true);
        assert!(res.conflicts.is_empty(), "conflicts: {:?}", res.conflicts);
        assert_eq!(res.merged.len(), 2);
        assert_eq!(res.merged[1]["at"], json!(2.0));
        assert_eq!(res.merged[1]["pos"], json!([4.0, 0.0, 0.0]));
        assert_eq!(res.merged[1]["corner"], json!(true));
    }

    #[test]
    fn same_key_same_field_reports_conflict_and_respects_winner() {
        let base = vec![json!({"at": 1.0, "pos": [1.0, 0.0, 0.0]})];
        let theirs = vec![json!({"at": 1.0, "pos": [2.0, 0.0, 0.0]})];
        let ours = vec![json!({"at": 1.0, "pos": [5.0, 0.0, 0.0]})];
        let res = merge_key_arrays(&base, &theirs, &ours, false);
        assert_eq!(res.conflicts.len(), 1);
        assert_eq!(res.conflicts[0].field_path("pillar.keys"), "pillar.keys@1s.pos");
        assert_eq!(res.merged[0]["pos"], json!([2.0, 0.0, 0.0]));

        let reclaimed = apply_key_reclaim(
            &res.merged,
            "1s",
            Some("pos"),
            res.conflicts[0].our_value.as_ref(),
        );
        assert_eq!(reclaimed[0]["pos"], json!([5.0, 0.0, 0.0]));
    }
}
