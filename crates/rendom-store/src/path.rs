use crate::error::{ExitCode, StoreError};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};

/// Standard named collections inside a RENDOM scene document (`docs/AGENT_WORKFLOW.md`, section 3).
pub const COLLECTIONS: [&str; 7] = ["objects", "groups", "shots", "acts", "sounds", "buses", "rooms"];

/// One dangling or self-pointing reference found inside a scene document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DanglingReference {
    pub from: String,
    pub field: String,
    pub target: String,
}

/// Kind of change in a revision diff.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChangeOp {
    Added,
    Removed,
    Changed,
}

/// One structured field or item change between two scene revisions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldChange {
    pub op: ChangeOp,
    pub what: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub from: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub to: Option<Value>,
}

impl FieldChange {
    /// Human-readable one-line description of this change.
    pub fn in_words(&self) -> String {
        match self.op {
            ChangeOp::Added => match &self.to {
                Some(Value::Object(_)) => format!("added {}", self.what),
                Some(v) => format!("added {} = {}", self.what, compact_val(v)),
                None => format!("added {}", self.what),
            },
            ChangeOp::Removed => match &self.from {
                Some(Value::Object(_)) => format!("removed {}", self.what),
                Some(v) => format!("removed {} (was {})", self.what, compact_val(v)),
                None => format!("removed {}", self.what),
            },
            ChangeOp::Changed => format!(
                "changed {} from {} to {}",
                self.what,
                self.from
                    .as_ref()
                    .map(compact_val)
                    .unwrap_or_else(|| "none".to_string()),
                self.to
                    .as_ref()
                    .map(compact_val)
                    .unwrap_or_else(|| "none".to_string()),
            ),
        }
    }
}

fn compact_val(v: &Value) -> String {
    serde_json::to_string(v).unwrap_or_else(|_| format!("{v:?}"))
}

/// Sections of a scene that hold things by name and may be missing.
const MAPS: [&str; 5] = ["parts", "looks", "tracks", "tables", "models"];

/// Other keys at the top of a file that may be missing: of a scene, and the mix of a clock.
const MAY_BE_MISSING: [&str; 8] = ["film", "clock", "mix", "speed", "wind", "sound", "links", "scripts"];

/// Collect all known entity names across `objects`, `groups`, `shots`, plus top-level keys.
pub fn known_names(scene: &Value) -> Vec<String> {
    let mut names = BTreeSet::new();
    if let Some(root) = scene.as_object() {
        for coll in COLLECTIONS {
            if let Some(v) = root.get(coll) {
                match v {
                    Value::Array(items) => {
                        for item in items {
                            if let Some(n) = item.get("name").and_then(Value::as_str) {
                                names.insert(n.to_string());
                            }
                        }
                    }
                    Value::Object(map) => {
                        for k in map.keys() {
                            names.insert(k.clone());
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    names.into_iter().collect()
}

/// Suggest up to `limit` nearest names by normalized Levenshtein distance / prefix match.
pub fn nearest_names(query: &str, candidates: &[String], limit: usize) -> Vec<String> {
    let q = query.to_lowercase();
    let mut scored: Vec<(usize, &String)> = candidates
        .iter()
        .filter_map(|cand| {
            let c = cand.to_lowercase();
            let dist = levenshtein(&q, &c);
            let max_len = q.len().max(c.len()).max(1);
            let is_sub = c.contains(&q) || q.contains(&c);
            if is_sub || dist * 2 <= max_len + 1 {
                Some((dist, cand))
            } else {
                None
            }
        })
        .collect();
    scored.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
    scored
        .into_iter()
        .take(limit)
        .map(|(_, s)| s.clone())
        .collect()
}

fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0usize; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

pub(crate) enum TargetLocation {
    ArrayItem { coll: &'static str, index: usize },
    MapItem { coll: &'static str, key: String },
    TopLevel { key: String },
}

pub(crate) fn locate_root(scene: &Value, first_segment: &str) -> Option<TargetLocation> {
    let root = scene.as_object()?;
    for coll in COLLECTIONS {
        if let Some(v) = root.get(coll) {
            match v {
                Value::Array(items) => {
                    if let Some(idx) = items
                        .iter()
                        .position(|item| item.get("name").and_then(Value::as_str) == Some(first_segment))
                    {
                        return Some(TargetLocation::ArrayItem { coll, index: idx });
                    }
                }
                Value::Object(map)
                    if map.contains_key(first_segment) => {
                        return Some(TargetLocation::MapItem {
                            coll,
                            key: first_segment.to_string(),
                        });
                    }
                _ => {}
            }
        }
    }
    if root.contains_key(first_segment) {
        return Some(TargetLocation::TopLevel {
            key: first_segment.to_string(),
        });
    }
    None
}

/// Validate an object, group, or shot name.
///
/// Dots are refused because a dot separates `<name>.<key>` (for example `person.screen.x`).
pub fn validate_entity_name(kind: &str, name: &str) -> Result<(), StoreError> {
    if name.trim().is_empty() {
        return Err(StoreError::invalid_name(
            kind,
            name,
            "name must not be empty",
            format!("provide a non-empty {kind} name using letters, digits and '_'"),
        ));
    }
    if name.contains('.') {
        let suggested = name.replace('.', "_");
        return Err(StoreError::invalid_name(
            kind,
            name,
            "dots are not allowed because a dot separates <name>.<key>",
            format!("replace dots with underscores, for example: '{suggested}'"),
        ));
    }
    if name.contains('/') {
        let suggested = name.replace('/', "_");
        return Err(StoreError::invalid_name(
            kind,
            name,
            "slashes are reserved for part/repeat members (<name>/<member>)",
            format!("replace slashes with underscores, for example: '{suggested}'"),
        ));
    }
    if name.chars().any(char::is_whitespace) {
        let suggested: String = name
            .split_whitespace()
            .collect::<Vec<_>>()
            .join("_");
        return Err(StoreError::invalid_name(
            kind,
            name,
            "whitespace is not allowed in names",
            format!("use underscores instead of spaces, for example: '{suggested}'"),
        ));
    }
    Ok(())
}

/// Validate all object, group, and shot names present in a scene document.
pub fn validate_scene_names(scene: &Value) -> Result<(), StoreError> {
    let Some(root) = scene.as_object() else {
        return Ok(());
    };
    for (coll, kind) in [("objects", "object"), ("groups", "group"), ("shots", "shot")] {
        let Some(v) = root.get(coll) else { continue };
        match v {
            Value::Array(items) => {
                for item in items {
                    if let Some(n) = item.get("name").and_then(Value::as_str) {
                        validate_entity_name(kind, n)?;
                    }
                }
            }
            Value::Object(map) => {
                for (k, item) in map {
                    validate_entity_name(kind, k)?;
                    if let Some(n) = item.get("name").and_then(Value::as_str) {
                        validate_entity_name(kind, n)?;
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// Split a reference like `"west_tower/roof"` into `("west_tower", Some("/roof"))`,
/// or `"west_tower"` into `("west_tower", None)`.
pub(crate) fn split_member_ref(s: &str) -> (&str, Option<&str>) {
    match s.find('/') {
        Some(idx) => (&s[..idx], Some(&s[idx..])),
        None => (s, None),
    }
}

/// Parse a size expression like `"lawn"`, `"lawn+0.3"`, or `"hall-1"` into
/// `(referenced_name, rest_suffix)`. Returns `None` for `"self"` or empty/non-ref strings.
pub(crate) fn parse_size_expr(expr: &str) -> Option<(&str, &str)> {
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        return None;
    }
    let split_idx = trimmed
        .find(['+', '-'])
        .unwrap_or(trimmed.len());
    let base = trimmed[..split_idx].trim();
    if base.is_empty() || base == "self" {
        return None;
    }
    // Reject plain numeric strings like "-1.5" or "3.0".
    if base.parse::<f64>().is_ok() {
        return None;
    }
    Some((base, &trimmed[split_idx..]))
}

pub(crate) fn entity_kind_for_collection(coll: &str) -> &'static str {
    match coll {
        "objects" => "object",
        "groups" => "group",
        "shots" => "shot",
        "acts" => "act",
        "sounds" => "sound",
        "buses" => "bus",
        "rooms" => "room",
        _ => "entry",
    }
}

pub(crate) fn get_entity<'a>(scene: &'a Value, loc: &TargetLocation) -> Option<&'a Value> {
    match loc {
        TargetLocation::ArrayItem { coll, index } => scene.get(*coll)?.get(*index),
        TargetLocation::MapItem { coll, key } => scene.get(*coll)?.get(key),
        TargetLocation::TopLevel { key } => scene.get(key),
    }
}

pub(crate) fn get_entity_mut<'a>(scene: &'a mut Value, loc: &TargetLocation) -> Option<&'a mut Value> {
    match loc {
        TargetLocation::ArrayItem { coll, index } => scene.get_mut(*coll)?.get_mut(*index),
        TargetLocation::MapItem { coll, key } => scene.get_mut(*coll)?.get_mut(key),
        TargetLocation::TopLevel { key } => scene.get_mut(key),
    }
}

fn parse_path(path: &str) -> Result<Vec<&str>, StoreError> {
    let segs: Vec<&str> = path.split('.').collect();
    if segs.is_empty() || segs.iter().any(|s| s.is_empty()) {
        return Err(StoreError::new(
            "scene.unknown_key",
            format!("invalid path '{path}'"),
            "use <name>.<key> (for example: person.screen.x)",
            ExitCode::Usage,
        ));
    }
    Ok(segs)
}

/// Read the value at a dot-separated `<name>.<key>[.<subkey>...]` path.
/// Returns `Ok(None)` if the entity exists but the nested key is absent.
pub fn get_path(scene: &Value, path: &str) -> Result<Option<Value>, StoreError> {
    let segs = parse_path(path)?;
    let Some(loc) = locate_root(scene, segs[0]) else {
        let near = nearest_names(segs[0], &known_names(scene), 3);
        return Err(StoreError::unknown_name(segs[0], &near));
    };

    let mut cur: &Value = match &loc {
        TargetLocation::ArrayItem { coll, index } => &scene[coll][*index],
        TargetLocation::MapItem { coll, key } => &scene[coll][key],
        TargetLocation::TopLevel { key } => &scene[key],
    };

    for &seg in &segs[1..] {
        match cur {
            Value::Object(map) => match map.get(seg) {
                Some(next) => cur = next,
                None => return Ok(None),
            },
            Value::Array(items) => {
                let idx: usize = seg
                    .parse()
                    .map_err(|_| StoreError::unknown_key(path, &[]))?;
                match items.get(idx) {
                    Some(next) => cur = next,
                    None => return Ok(None),
                }
            }
            _ => {
                return Err(StoreError::unknown_key(path, &[]));
            }
        }
    }

    Ok(Some(cur.clone()))
}

/// Set a dot-separated `<name>.<key>[.<subkey>...]` path on `scene`.
pub fn set_path(scene: &mut Value, path: &str, value: Value) -> Result<(), StoreError> {
    let segs = parse_path(path)?;
    // A whole list brings its names with it.
    if segs.len() == 1 && COLLECTIONS.contains(&segs[0]) {
        validate_scene_names(&Value::Object(Map::from_iter([(segs[0].to_string(), value.clone())])))?;
    }
    // A scene may leave these out as long as they are empty; the first entry brings them in.
    if locate_root(scene, segs[0]).is_none()
        && let Some(root) = scene.as_object_mut()
    {
        match segs[..] {
            [section]
                if MAPS.contains(&section)
                    || COLLECTIONS.contains(&section)
                    || MAY_BE_MISSING.contains(&section) =>
            {
                root.insert(section.to_string(), value);
                return Ok(());
            }
            [section, _, ..] if MAPS.contains(&section) || section == "film" => {
                root.insert(section.to_string(), Value::Object(Map::new()));
            }
            _ => {}
        }
    }
    let Some(loc) = locate_root(scene, segs[0]) else {
        let near = nearest_names(segs[0], &known_names(scene), 3);
        return Err(StoreError::unknown_name(segs[0], &near));
    };

    if segs.len() == 1 {
        match loc {
            TargetLocation::TopLevel { key } => {
                if let Some(root) = scene.as_object_mut() {
                    root.insert(key, value);
                    return Ok(());
                }
                return Err(StoreError::unknown_key(path, &[]));
            }
            _ => {
                return Err(StoreError::unknown_key(
                    path,
                    &["specify <name>.<key> to edit a field".to_string()],
                ));
            }
        }
    }

    // Refuse renaming an entity through `set <name>.name ...` so references are never left behind.
    if segs.len() == 2
        && segs[1] == "name"
        && matches!(
            loc,
            TargetLocation::ArrayItem { .. } | TargetLocation::MapItem { .. }
        )
    {
        return Err(StoreError::use_rename(segs[0], path, value.as_str()));
    }

    let mut cur: &mut Value = match loc {
        TargetLocation::ArrayItem { coll, index } => &mut scene[coll][index],
        TargetLocation::MapItem { coll, key } => &mut scene[coll][key],
        TargetLocation::TopLevel { key } => &mut scene[key],
    };

    for &seg in &segs[1..segs.len() - 1] {
        match cur {
            Value::Object(map) => {
                cur = map
                    .entry(seg.to_string())
                    .or_insert_with(|| Value::Object(Map::new()));
            }
            Value::Array(items) => {
                let idx: usize = seg
                    .parse()
                    .map_err(|_| StoreError::unknown_key(path, &[]))?;
                cur = items
                    .get_mut(idx)
                    .ok_or_else(|| StoreError::unknown_key(path, &[]))?;
            }
            _ => {
                return Err(StoreError::unknown_key(path, &[]));
            }
        }
    }

    let last = *segs.last().unwrap();
    match cur {
        Value::Object(map) => {
            map.insert(last.to_string(), value);
            Ok(())
        }
        Value::Array(items) => {
            let idx: usize = last
                .parse()
                .map_err(|_| StoreError::unknown_key(path, &[]))?;
            let slot = items
                .get_mut(idx)
                .ok_or_else(|| StoreError::unknown_key(path, &[]))?;
            *slot = value;
            Ok(())
        }
        _ => Err(StoreError::unknown_key(path, &[])),
    }
}

/// Remove a key at a dot-separated `<name>.<key>[.<subkey>...]` path on `scene`.
/// Returns `Ok(true)` if the key existed and was removed, `Ok(false)` if it was already absent.
pub fn unset_path(scene: &mut Value, path: &str) -> Result<bool, StoreError> {
    let segs = parse_path(path)?;
    let Some(loc) = locate_root(scene, segs[0]) else {
        return Ok(false);
    };
    if segs.len() == 1 {
        return match loc {
            TargetLocation::TopLevel { key } => Ok(scene
                .as_object_mut()
                .and_then(|root| root.remove(&key))
                .is_some()),
            _ => {
                remove_item(scene, segs[0])?;
                Ok(true)
            }
        };
    }

    let mut cur: &mut Value = match loc {
        TargetLocation::ArrayItem { coll, index } => &mut scene[coll][index],
        TargetLocation::MapItem { coll, key } => &mut scene[coll][key],
        TargetLocation::TopLevel { key } => &mut scene[key],
    };

    for &seg in &segs[1..segs.len() - 1] {
        match cur {
            Value::Object(map) => match map.get_mut(seg) {
                Some(next) => cur = next,
                None => return Ok(false),
            },
            Value::Array(items) => {
                let Ok(idx) = seg.parse::<usize>() else {
                    return Ok(false);
                };
                match items.get_mut(idx) {
                    Some(next) => cur = next,
                    None => return Ok(false),
                }
            }
            _ => return Ok(false),
        }
    }

    let last = *segs.last().unwrap();
    match cur {
        Value::Object(map) => Ok(map.remove(last).is_some()),
        Value::Array(items) => {
            let index = last.parse::<usize>().ok().filter(|&i| i < items.len());
            Ok(index.map(|i| items.remove(i)).is_some())
        }
        _ => Ok(false),
    }
}

/// Return which standard collection (`"objects"`, `"groups"`, `"shots"`) holds `name` in `scene`.
pub fn infer_collection(scene: &Value, name: &str) -> Option<&'static str> {
    match locate_root(scene, name)? {
        TargetLocation::ArrayItem { coll, .. } | TargetLocation::MapItem { coll, .. } => Some(coll),
        TargetLocation::TopLevel { .. } => None,
    }
}

/// Apply one [`FieldChange`] directly onto `scene`.
///
/// Handles top-level keys, named entity additions/removals, nested leaf fields, and collection
/// `.order` changes.
pub fn apply_field_change(
    scene: &mut Value,
    change: &FieldChange,
    collection_hint: Option<&str>,
) -> Result<(), StoreError> {
    // Handle collection ordering changes (`objects.order`, `groups.order`, `shots.order`).
    if let Some(coll) = change.what.strip_suffix(".order")
        && COLLECTIONS.contains(&coll)
        && let Some(Value::Array(order)) = &change.to
    {
        if let Some(Value::Array(items)) = scene.get_mut(coll) {
            let mut by_name: BTreeMap<String, Value> = BTreeMap::new();
            let mut unnamed = Vec::new();
            for item in items.drain(..) {
                if let Some(n) = item.get("name").and_then(Value::as_str) {
                    by_name.insert(n.to_string(), item);
                } else {
                    unnamed.push(item);
                }
            }
            for wanted in order {
                if let Some(name) = wanted.as_str()
                    && let Some(item) = by_name.remove(name)
                {
                    items.push(item);
                }
            }
            // Keep any concurrently added entities not present in the old order list.
            items.extend(by_name.into_values());
            items.extend(unnamed);
        }
        return Ok(());
    }

    let is_root = !change.what.contains('.');
    match change.op {
        ChangeOp::Added => {
            let Some(val) = &change.to else {
                return Ok(());
            };
            if is_root
                && val.is_object()
                && val.get("name").and_then(Value::as_str) == Some(change.what.as_str())
                && !COLLECTIONS.contains(&change.what.as_str())
            {
                let coll = collection_hint.unwrap_or_else(|| infer_collection_from_item(val));
                if let Some(loc) = locate_root(scene, &change.what) {
                    if let Some(slot) = get_entity_mut(scene, &loc) {
                        *slot = val.clone();
                    }
                } else {
                    let _ = add_item(scene, coll, val.clone())?;
                }
                Ok(())
            } else {
                set_path(scene, &change.what, val.clone())
            }
        }
        ChangeOp::Changed => {
            let Some(val) = &change.to else {
                return Ok(());
            };
            set_path(scene, &change.what, val.clone())
        }
        ChangeOp::Removed => {
            if is_root && let Some(loc) = locate_root(scene, &change.what) {
                match loc {
                    TargetLocation::TopLevel { key } => {
                        if let Some(root) = scene.as_object_mut() {
                            root.remove(&key);
                        }
                        Ok(())
                    }
                    _ => remove_item(scene, &change.what),
                }
            } else {
                let _ = unset_path(scene, &change.what)?;
                Ok(())
            }
        }
    }
}

fn infer_collection_from_item(item: &Value) -> &'static str {
    let Some(map) = item.as_object() else {
        return "objects";
    };
    if map.contains_key("members") {
        "groups"
    } else if map.contains_key("from") || map.contains_key("camera") {
        "shots"
    } else {
        "objects"
    }
}

/// Add a named JSON object into `collection` (`"objects"`, `"groups"`, or `"shots"`).
/// Returns `Ok(true)` if added, `Ok(false)` if an identical entry already existed (idempotent noop).
pub fn add_item(scene: &mut Value, collection: &str, item: Value) -> Result<bool, StoreError> {
    if !COLLECTIONS.contains(&collection) {
        return Err(StoreError::unknown_key(
            collection,
            &COLLECTIONS.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        ));
    }
    let Some(item_obj) = item.as_object() else {
        return Err(StoreError::new(
            "scene.unknown_key",
            "added entry must be a JSON object with a 'name' field",
            "provide a JSON object such as {\"name\": \"lamp\", \"class\": \"prop\", \"size\": [0.3, 0.3, 0.5]}",
            ExitCode::Usage,
        ));
    };
    let Some(name) = item_obj.get("name").and_then(Value::as_str) else {
        return Err(StoreError::new(
            "scene.unknown_key",
            "added entry is missing a string 'name' field",
            "include \"name\": \"<unique_name>\" in the object",
            ExitCode::Usage,
        ));
    };
    let kind = entity_kind_for_collection(collection);
    validate_entity_name(kind, name)?;

    // Check across all collections for an existing entity of the same name.
    if let Some(loc) = locate_root(scene, name) {
        match loc {
            TargetLocation::ArrayItem { coll, index } if coll == collection => {
                if scene[coll][index] == item {
                    return Ok(false);
                }
                return Err(StoreError::duplicate_name(name));
            }
            TargetLocation::MapItem { coll, key } if coll == collection => {
                if scene[coll][&key] == item {
                    return Ok(false);
                }
                return Err(StoreError::duplicate_name(name));
            }
            _ => return Err(StoreError::duplicate_name(name)),
        }
    }

    let root = scene.as_object_mut().ok_or_else(|| {
        StoreError::new(
            "scene.invalid_json",
            "scene root must be a JSON object",
            "restore with: rendom scene undo",
            ExitCode::Engine,
        )
    })?;
    let entry = root
        .entry(collection.to_string())
        .or_insert_with(|| Value::Array(Vec::new()));
    match entry {
        Value::Array(items) => {
            items.push(item);
            Ok(true)
        }
        Value::Object(map) => {
            map.insert(name.to_string(), item);
            Ok(true)
        }
        _ => Err(StoreError::unknown_key(
            collection,
            &COLLECTIONS.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        )),
    }
}

/// Find every other entity in `scene` that references `name` (stands on it, aligns to it,
/// sizes from it, includes it in a group, or targets it in a camera wish).
pub fn find_dependents(scene: &Value, name: &str) -> Vec<String> {
    let mut deps = BTreeSet::new();
    let Some(root) = scene.as_object() else {
        return Vec::new();
    };

    // Scan objects
    if let Some(objs) = root.get("objects") {
        let iter_objs: Vec<(&str, &Map<String, Value>)> = match objs {
            Value::Array(arr) => arr
                .iter()
                .filter_map(|v| {
                    let obj = v.as_object()?;
                    let n = obj.get("name")?.as_str()?;
                    Some((n, obj))
                })
                .collect(),
            Value::Object(map) => map
                .iter()
                .filter_map(|(k, v)| Some((k.as_str(), v.as_object()?)))
                .collect(),
            _ => Vec::new(),
        };
        for (other, obj) in iter_objs {
            if other == name {
                continue;
            }
            for rel in ["on", "left_of", "right_of", "front_of", "behind"] {
                if let Some(target) = obj.get(rel).and_then(Value::as_str)
                    && split_member_ref(target).0 == name
                {
                    deps.insert(format!("{other} ({rel})"));
                }
            }
            if into_of(obj).any(|target| split_member_ref(target).0 == name) {
                deps.insert(format!("{other} (into)"));
            }
            if let Some(align) = obj.get("align").and_then(Value::as_object) {
                for (edge, target) in align {
                    if let Some(t) = target.as_str()
                        && split_member_ref(t).0 == name
                    {
                        deps.insert(format!("{other} (align.{edge})"));
                    }
                }
            }
            if let Some(size) = obj.get("size").and_then(Value::as_array) {
                for dim in size {
                    if let Some(expr) = dim.as_str()
                        && size_expr_refs(expr, name)
                    {
                        deps.insert(format!("{other} (size)"));
                    }
                }
            }
            if let Some(around) = obj
                .get("repeat")
                .and_then(Value::as_object)
                .and_then(|r| r.get("around"))
                .and_then(Value::as_str)
                && split_member_ref(around).0 == name
            {
                deps.insert(format!("{other} (repeat.around)"));
            }
        }
    }

    // Scan groups
    if let Some(groups) = root.get("groups") {
        let iter_groups: Vec<(&str, &Map<String, Value>)> = match groups {
            Value::Array(arr) => arr
                .iter()
                .filter_map(|v| {
                    let obj = v.as_object()?;
                    let n = obj.get("name")?.as_str()?;
                    Some((n, obj))
                })
                .collect(),
            Value::Object(map) => map
                .iter()
                .filter_map(|(k, v)| Some((k.as_str(), v.as_object()?)))
                .collect(),
            _ => Vec::new(),
        };
        for (other, grp) in iter_groups {
            if other == name {
                continue;
            }
            if let Some(members) = grp.get("members").and_then(Value::as_array)
                && members
                    .iter()
                    .any(|m| m.as_str().is_some_and(|s| split_member_ref(s).0 == name))
            {
                deps.insert(format!("{other} (members)"));
            }
            for key in ["centre_x", "centre_y"] {
                if let Some(t) = grp.get(key).and_then(Value::as_str)
                    && split_member_ref(t).0 == name
                {
                    deps.insert(format!("{other} ({key})"));
                }
            }
        }
    }

    // Scan shots
    if let Some(shots) = root.get("shots") {
        let iter_shots: Vec<(&str, &Map<String, Value>)> = match shots {
            Value::Array(arr) => arr
                .iter()
                .filter_map(|v| {
                    let obj = v.as_object()?;
                    let n = obj.get("name")?.as_str()?;
                    Some((n, obj))
                })
                .collect(),
            Value::Object(map) => map
                .iter()
                .filter_map(|(k, v)| Some((k.as_str(), v.as_object()?)))
                .collect(),
            _ => Vec::new(),
        };
        for (shot_name, shot) in iter_shots {
            if shot_name == name {
                continue;
            }
            if let Some(cam) = shot.get("camera")
                && camera_wants_name(cam, name)
            {
                deps.insert(format!("{shot_name} (camera.want)"));
            }
            if let Some(show) = shot.get("show").and_then(Value::as_object)
                && show.keys().any(|k| split_member_ref(k).0 == name)
            {
                deps.insert(format!("{shot_name} (show)"));
            }
        }
    }

    deps.extend(living_references(scene, name).into_iter().map(|(_, label, _)| label));
    deps.into_iter().collect()
}

/// Paths to living-scene references, together with the text after the name.
pub(crate) fn living_references(scene: &Value, name: &str) -> Vec<(String, String, String)> {
    let mut result = Vec::new();
    let mut add = |path: String, label: String, suffix: &str| {
        let Some(value) = scene.pointer(&path).and_then(Value::as_str) else { return };
        let Some(rest) = value.strip_prefix(name) else { return };
        if (suffix.is_empty() && rest.is_empty()) || (!suffix.is_empty() && rest.starts_with(suffix)) {
            result.push((path, label, rest.to_owned()));
        }
    };

    for (coll, fields) in [
        ("acts", &["who", "at", "face", "to", "water"][..]),
        ("sounds", &["at", "bus"][..]),
        ("buses", &["into", "under/bus"][..]),
        ("rooms", &["inside"][..]),
        ("objects", &["build/bed"][..]),
    ] {
        for (index, item) in scene[coll].as_array().into_iter().flatten().enumerate() {
            let who = item["name"].as_str().unwrap_or(coll);
            for field in fields {
                add(format!("/{coll}/{index}/{field}"), format!("{who} ({field})"), "");
            }
            if coll == "acts" {
                for (route, _) in item["by"].as_array().into_iter().flatten().enumerate() {
                    add(format!("/acts/{index}/by/{route}"), format!("{who} (by)"), "");
                }
            }
            if coll == "sounds" {
                add(format!("/sounds/{index}/on"), format!("{who} (on)"), ".");
            }
        }
    }

    // Scan typed time fields of the scene for the two strikes made by an act.
    if scene["acts"].as_array().is_some_and(|acts| acts.iter().any(|act| act["name"] == name)) {
        fn times(value: &Value, path: &str, visit: &mut impl FnMut(&str)) {
            match value {
                Value::Array(items) => {
                    for (i, item) in items.iter().enumerate() {
                        times(item, &format!("{path}/{i}"), visit);
                    }
                }
                Value::Object(fields) => {
                    for (key, value) in fields {
                        let field = format!("{path}/{}", key.replace('~', "~0").replace('/', "~1"));
                        if (matches!(key.as_str(), "at" | "from" | "to" | "release")
                            || (path.ends_with("/set") && path.contains("/operators/")))
                            && value.is_string()
                        {
                            visit(&field);
                        } else {
                            times(value, &field, visit);
                        }
                    }
                }
                _ => {}
            }
        }
        times(scene, "", &mut |path| {
            for suffix in [".starts", ".ends"] {
                if scene.pointer(path).and_then(Value::as_str).and_then(|text| text.strip_prefix(name))
                    .and_then(|rest| rest.strip_prefix(suffix))
                    .is_some_and(|tail| tail.is_empty() || tail.starts_with(['+', '-']))
                {
                    add(path.to_owned(), path.to_owned(), suffix);
                }
            }
        });
    }
    result
}

fn size_expr_refs(expr: &str, name: &str) -> bool {
    parse_size_expr(expr).is_some_and(|(base, _)| split_member_ref(base).0 == name)
}

fn camera_wants_name(cam: &Value, name: &str) -> bool {
    match cam {
        Value::Object(map) => map
            .get("want")
            .and_then(Value::as_object)
            .is_some_and(|w| w.keys().any(|k| split_member_ref(k).0 == name)),
        Value::Array(keyframes) => keyframes.iter().any(|kf| camera_wants_name(kf, name)),
        _ => false,
    }
}

/// The things that an object may cut.
fn into_of(obj: &Map<String, Value>) -> impl Iterator<Item = &str> {
    obj.get("into").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str)
}

/// Find every reference in `scene` that points to a non-existent object/group or to itself.
pub fn find_dangling_references(scene: &Value) -> Vec<DanglingReference> {
    let mut out = Vec::new();
    let Some(root) = scene.as_object() else {
        return out;
    };

    let mut obj_names = BTreeSet::new();
    let mut obj_or_group_names = BTreeSet::new();

    if let Some(objs) = root.get("objects") {
        for (name, _) in iter_named_entries(objs) {
            obj_names.insert(name.to_string());
            obj_or_group_names.insert(name.to_string());
        }
    }
    if let Some(groups) = root.get("groups") {
        for (name, _) in iter_named_entries(groups) {
            obj_or_group_names.insert(name.to_string());
        }
    }

    // Check objects
    if let Some(objs) = root.get("objects") {
        for (name, obj) in iter_named_entries(objs) {
            for rel in ["on", "left_of", "right_of", "front_of", "behind"] {
                if let Some(target) = obj.get(rel).and_then(Value::as_str) {
                    let root_ref = split_member_ref(target).0;
                    if root_ref == name || !obj_or_group_names.contains(root_ref) {
                        out.push(DanglingReference {
                            from: name.to_string(),
                            field: rel.to_string(),
                            target: target.to_string(),
                        });
                    }
                }
            }
            for target in into_of(obj) {
                let root_ref = split_member_ref(target).0;
                if root_ref == name || !obj_or_group_names.contains(root_ref) {
                    out.push(DanglingReference {
                        from: name.to_string(),
                        field: "into".to_string(),
                        target: target.to_string(),
                    });
                }
            }
            if let Some(align) = obj.get("align").and_then(Value::as_object) {
                for (edge, target_val) in align {
                    if let Some(target) = target_val.as_str() {
                        let root_ref = split_member_ref(target).0;
                        if root_ref == name || !obj_or_group_names.contains(root_ref) {
                            out.push(DanglingReference {
                                from: name.to_string(),
                                field: format!("align.{edge}"),
                                target: target.to_string(),
                            });
                        }
                    }
                }
            }
            if let Some(size) = obj.get("size").and_then(Value::as_array) {
                for (idx, dim) in size.iter().enumerate() {
                    if let Some(expr) = dim.as_str()
                        && let Some((base, _)) = parse_size_expr(expr)
                    {
                        let root_ref = split_member_ref(base).0;
                        if root_ref == name || !obj_names.contains(root_ref) {
                            out.push(DanglingReference {
                                from: name.to_string(),
                                field: format!("size[{idx}]"),
                                target: base.to_string(),
                            });
                        }
                    }
                }
            }
            if let Some(around) = obj
                .get("repeat")
                .and_then(Value::as_object)
                .and_then(|r| r.get("around"))
                .and_then(Value::as_str)
            {
                let root_ref = split_member_ref(around).0;
                if root_ref == name || !obj_or_group_names.contains(root_ref) {
                    out.push(DanglingReference {
                        from: name.to_string(),
                        field: "repeat.around".to_string(),
                        target: around.to_string(),
                    });
                }
            }
        }
    }

    // Check groups
    if let Some(groups) = root.get("groups") {
        for (name, grp) in iter_named_entries(groups) {
            if let Some(members) = grp.get("members").and_then(Value::as_array) {
                for member in members {
                    if let Some(target) = member.as_str() {
                        let root_ref = split_member_ref(target).0;
                        if root_ref == name || !obj_or_group_names.contains(root_ref) {
                            out.push(DanglingReference {
                                from: name.to_string(),
                                field: "members".to_string(),
                                target: target.to_string(),
                            });
                        }
                    }
                }
            }
            for key in ["centre_x", "centre_y"] {
                if let Some(target) = grp.get(key).and_then(Value::as_str) {
                    let root_ref = split_member_ref(target).0;
                    if root_ref == name || !obj_or_group_names.contains(root_ref) {
                        out.push(DanglingReference {
                            from: name.to_string(),
                            field: key.to_string(),
                            target: target.to_string(),
                        });
                    }
                }
            }
        }
    }

    // Check shots
    if let Some(shots) = root.get("shots") {
        for (shot_name, shot) in iter_named_entries(shots) {
            if let Some(cam) = shot.get("camera") {
                collect_camera_dangling(shot_name, cam, &obj_or_group_names, &mut out);
            }
            if let Some(show) = shot.get("show").and_then(Value::as_object) {
                for key in show.keys() {
                    let root_ref = split_member_ref(key).0;
                    if !obj_or_group_names.contains(root_ref) {
                        out.push(DanglingReference {
                            from: shot_name.to_string(),
                            field: "show".to_string(),
                            target: key.clone(),
                        });
                    }
                }
            }
        }
    }

    out
}

fn collect_camera_dangling(
    shot_name: &str,
    cam: &Value,
    valid: &BTreeSet<String>,
    out: &mut Vec<DanglingReference>,
) {
    match cam {
        Value::Object(map) => {
            if let Some(want) = map.get("want").and_then(Value::as_object) {
                for key in want.keys() {
                    if key == "horizon_y" {
                        continue;
                    }
                    let root_ref = split_member_ref(key).0;
                    if !valid.contains(root_ref) {
                        out.push(DanglingReference {
                            from: shot_name.to_string(),
                            field: "camera.want".to_string(),
                            target: key.clone(),
                        });
                    }
                }
            }
        }
        Value::Array(keyframes) => {
            for kf in keyframes {
                collect_camera_dangling(shot_name, kf, valid, out);
            }
        }
        _ => {}
    }
}

pub(crate) fn iter_named_entries(coll: &Value) -> Vec<(&str, &Map<String, Value>)> {
    match coll {
        Value::Array(arr) => arr
            .iter()
            .filter_map(|v| {
                let obj = v.as_object()?;
                let n = obj.get("name")?.as_str()?;
                Some((n, obj))
            })
            .collect(),
        Value::Object(map) => map
            .iter()
            .filter_map(|(k, v)| Some((k.as_str(), v.as_object()?)))
            .collect(),
        _ => Vec::new(),
    }
}

/// Remove a named entity from `objects`, `groups`, or `shots`.
/// Refuses with `scene.in_use` if anything still references it.
pub fn remove_item(scene: &mut Value, name: &str) -> Result<(), StoreError> {
    let Some(loc) = locate_root(scene, name) else {
        let near = nearest_names(name, &known_names(scene), 3);
        return Err(StoreError::unknown_name(name, &near));
    };

    if matches!(loc, TargetLocation::TopLevel { .. }) {
        let near = nearest_names(name, &known_names(scene), 3);
        return Err(StoreError::unknown_name(name, &near));
    }

    let dependents = find_dependents(scene, name);
    if !dependents.is_empty() {
        return Err(StoreError::in_use(name, &dependents));
    }

    match loc {
        TargetLocation::ArrayItem { coll, index } => {
            if let Some(arr) = scene[coll].as_array_mut() {
                arr.remove(index);
            }
        }
        TargetLocation::MapItem { coll, key } => {
            if let Some(map) = scene[coll].as_object_mut() {
                map.remove(&key);
            }
        }
        TargetLocation::TopLevel { .. } => unreachable!(),
    }

    Ok(())
}

/// Compute structured field- and entity-level differences between two scene JSON values.
pub fn diff_scenes(before: &Value, after: &Value) -> Vec<FieldChange> {
    let mut out = Vec::new();
    match (before, after) {
        (Value::Object(bm), Value::Object(am)) => {
            let mut keys: BTreeSet<&str> = BTreeSet::new();
            keys.extend(bm.keys().map(String::as_str));
            keys.extend(am.keys().map(String::as_str));

            for key in keys {
                let bv = bm.get(key);
                let av = am.get(key);
                if bv == av {
                    continue;
                }
                if COLLECTIONS.contains(&key) {
                    diff_collection(key, bv, av, &mut out);
                } else {
                    diff_value(key, bv, av, &mut out);
                }
            }
        }
        _ => {
            if before != after {
                out.push(FieldChange {
                    op: ChangeOp::Changed,
                    what: "scene".to_string(),
                    from: Some(before.clone()),
                    to: Some(after.clone()),
                });
            }
        }
    }
    out
}

fn named_entries(val: Option<&Value>) -> BTreeMap<String, &Value> {
    let mut map = BTreeMap::new();
    if let Some(v) = val {
        match v {
            Value::Array(arr) => {
                for item in arr {
                    if let Some(name) = item.get("name").and_then(Value::as_str) {
                        map.insert(name.to_string(), item);
                    }
                }
            }
            Value::Object(obj) => {
                for (k, item) in obj {
                    map.insert(k.clone(), item);
                }
            }
            _ => {}
        }
    }
    map
}

/// The names of a list in its order, or `None` if the names do not say everything about it:
/// it is not a list, or an entry has no name, or a name stands twice.
fn listed_names(list: Option<&Value>) -> Option<Vec<&str>> {
    let Some(list) = list else {
        return Some(Vec::new());
    };
    let names: Vec<&str> = list
        .as_array()?
        .iter()
        .map(|item| item.get("name").and_then(Value::as_str))
        .collect::<Option<_>>()?;
    let different: BTreeSet<&str> = names.iter().copied().collect();
    (different.len() == names.len()).then_some(names)
}

/// Differences by name and field. The order counts too, for objects and for shots: if it is not
/// the old one with the new entries behind it, it is reported as `shots.order`, with the names.
/// What names cannot tell is reported as a change of the whole collection.
fn diff_collection(
    collection: &str,
    before: Option<&Value>,
    after: Option<&Value>,
    out: &mut Vec<FieldChange>,
) {
    let bm = named_entries(before);
    let am = named_entries(after);
    let known: BTreeSet<&str> = bm.keys().map(String::as_str).collect();
    let listed = (listed_names(before), listed_names(after));
    let mut names: Vec<&str> = known.iter().copied().collect();
    // New entries in the order in which they stand in the list.
    match &listed.1 {
        Some(after) => names.extend(after.iter().filter(|n| !known.contains(*n))),
        None => names.extend(am.keys().map(String::as_str).filter(|n| !known.contains(n))),
    }
    let found = out.len();

    for name in names {
        match (bm.get(name), am.get(name)) {
            (None, Some(av)) => out.push(FieldChange {
                op: ChangeOp::Added,
                what: name.to_string(),
                from: None,
                to: Some((*av).clone()),
            }),
            (Some(bv), None) => out.push(FieldChange {
                op: ChangeOp::Removed,
                what: name.to_string(),
                from: Some((*bv).clone()),
                to: None,
            }),
            (Some(bv), Some(av)) if bv != av => {
                diff_value(name, Some(*bv), Some(*av), out);
            }
            _ => {}
        }
    }

    if let (Some(before), Some(after)) = &listed {
        let stay = before.iter().filter(|n| am.contains_key(**n));
        let new = after.iter().filter(|n| !known.contains(*n));
        if !stay.chain(new).eq(after) {
            out.push(FieldChange {
                op: ChangeOp::Changed,
                what: format!("{collection}.order"),
                from: Some(Value::from(before.clone())),
                to: Some(Value::from(after.clone())),
            });
        }
    }
    let both_by_name = before.is_none_or(Value::is_object) && after.is_none_or(Value::is_object);
    let explained = both_by_name || (listed.0.is_some() && listed.1.is_some());
    if out.len() == found || !explained {
        diff_value(collection, before, after, out);
    }
}

fn diff_value(prefix: &str, before: Option<&Value>, after: Option<&Value>, out: &mut Vec<FieldChange>) {
    match (before, after) {
        (None, Some(av)) => out.push(FieldChange {
            op: ChangeOp::Added,
            what: prefix.to_string(),
            from: None,
            to: Some(av.clone()),
        }),
        (Some(bv), None) => out.push(FieldChange {
            op: ChangeOp::Removed,
            what: prefix.to_string(),
            from: Some(bv.clone()),
            to: None,
        }),
        (Some(Value::Object(bm)), Some(Value::Object(am))) => {
            let mut keys: BTreeSet<&str> = BTreeSet::new();
            keys.extend(bm.keys().map(String::as_str));
            keys.extend(am.keys().map(String::as_str));
            for key in keys {
                let path = format!("{prefix}.{key}");
                let bv = bm.get(key);
                let av = am.get(key);
                if bv != av {
                    diff_value(&path, bv, av, out);
                }
            }
        }
        (Some(bv), Some(av)) if bv != av => out.push(FieldChange {
            op: ChangeOp::Changed,
            what: prefix.to_string(),
            from: Some(bv.clone()),
            to: Some(av.clone()),
        }),
        _ => {}
    }
}
