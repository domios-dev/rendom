use crate::error::StoreError;
use crate::path::{
    ChangeOp, FieldChange, TargetLocation, get_path, iter_named_entries, known_names, locate_root,
    nearest_names, split_member_ref,
};
use crate::store::MovedEntry;
use crate::writers::is_unnamed;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;

/// A lock on a scene object, group, shot, or single `<name>.<key>` path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SceneLock {
    /// Canonical lock target: `"<entity>"` or `"<entity>.<key>"`.
    pub target: String,
    /// Locked object, group, or shot name.
    pub entity: String,
    /// Optional key path within `entity` (e.g. `"size"`, `"screen.x"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    /// Human-readable reason shown in every refusal.
    pub why: String,
    /// A hold: this name may still change the target, nobody else. Without it the lock is for all.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_by: Option<String>,
}

impl SceneLock {
    /// Whether it stops this writer.
    fn stops(&self, by: &str) -> bool {
        self.held_by.as_deref() != Some(by)
    }

    fn refusal(&self, how: impl Into<String>) -> StoreError {
        match &self.held_by {
            Some(name) => StoreError::held(&self.target, name, &self.why, how),
            None => StoreError::locked(&self.target, &self.why, how),
        }
    }

    /// The things it protects: its own, and the members if that is a group.
    fn protects(&self, scene: &Value) -> BTreeSet<String> {
        let mut names = BTreeSet::from([self.entity.clone()]);
        if self.key.is_none() {
            names.extend(expand_group_members(scene, &self.entity));
        }
        names
    }

    fn meets(&self, other: &Self, scene: &Value) -> bool {
        let keys = match (&self.key, &other.key) {
            (Some(a), Some(b)) => path_overlaps(a, b),
            _ => true,
        };
        keys && !self.protects(scene).is_disjoint(&other.protects(scene))
    }
}

/// Locks `target` for all, or holds it for `by`.
pub(crate) fn put_lock(
    locks: &mut Vec<SceneLock>,
    scene: &Value,
    target: &str,
    why: &str,
    hold: bool,
    by: &str,
) -> Result<(), StoreError> {
    if why.trim().is_empty() {
        return Err(StoreError::invalid_value(
            "why",
            "lock reason must not be empty",
            "provide a reason with --why \"<reason>\"",
        ));
    }
    if hold && is_unnamed(by) {
        return Err(StoreError::invalid_value(
            "by",
            "a hold needs the name of the one it is for",
            "say who you are with --by <name>",
        ));
    }
    let (entity, key) = parse_lock_target(scene, target)?;
    let new = SceneLock {
        target: match &key {
            Some(k) => format!("{entity}.{k}"),
            None => entity.clone(),
        },
        entity,
        key,
        why: why.to_string(),
        held_by: hold.then(|| by.to_string()),
    };
    // A lock over another one's hold would shut out the one it is held for.
    if let Some(theirs) = locks
        .iter()
        .find(|l| l.held_by.is_some() && l.stops(by) && l.meets(&new, scene))
    {
        return Err(theirs.refusal(format!("cannot lock {}", new.target)));
    }
    match locks.iter_mut().find(|l| l.target == new.target) {
        Some(old) if hold && old.held_by.is_none() => {
            return Err(old.refusal("cannot hold what is locked for all"));
        }
        Some(old) => *old = new,
        None => locks.push(new),
    }
    locks.sort_by(|a, b| a.target.cmp(&b.target));
    Ok(())
}

/// Takes a lock or a hold away. A hold can only be released by the one it is for.
pub(crate) fn take_lock(
    locks: &mut Vec<SceneLock>,
    target: &str,
    by: &str,
) -> Result<(), StoreError> {
    let target = target.trim();
    if let Some(theirs) = locks
        .iter()
        .find(|l| l.target == target && l.held_by.is_some() && l.stops(by))
    {
        return Err(theirs.refusal("only the one it is held for can release it"));
    }
    locks.retain(|l| l.target != target);
    Ok(())
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct LockFile {
    #[serde(default)]
    pub locks: Vec<SceneLock>,
}

/// Parse and validate a lock target (`<entity>` or `<entity>.<key>`).
pub(crate) fn parse_lock_target(
    scene: &Value,
    target: &str,
) -> Result<(String, Option<String>), StoreError> {
    let trimmed = target.trim();
    if trimmed.is_empty() {
        return Err(StoreError::unknown_key(
            target,
            &[
                "use <name> or <name>.<key> (for example: main_tower or person.screen.x)"
                    .to_string(),
            ],
        ));
    }

    let (entity, key) = match trimmed.split_once('.') {
        Some((ent, rest)) => {
            if ent.is_empty() || rest.is_empty() || rest.split('.').any(str::is_empty) {
                return Err(StoreError::unknown_key(
                    target,
                    &["use <name> or <name>.<key> with no empty segments".to_string()],
                ));
            }
            (ent, Some(rest.to_string()))
        }
        None => (trimmed, None),
    };

    match locate_root(scene, entity) {
        Some(TargetLocation::ArrayItem { .. } | TargetLocation::MapItem { .. }) => {
            Ok((entity.to_string(), key))
        }
        _ => {
            let near = nearest_names(entity, &known_names(scene), 3);
            Err(StoreError::unknown_name(entity, &near))
        }
    }
}

/// Expand a group name recursively into all member object and subgroup names.
pub(crate) fn expand_group_members(scene: &Value, group_name: &str) -> BTreeSet<String> {
    let mut visited = BTreeSet::new();
    let mut stack = vec![group_name.to_string()];
    let Some(groups_val) = scene.get("groups") else {
        return BTreeSet::new();
    };
    let groups = iter_named_entries(groups_val);

    while let Some(cur) = stack.pop() {
        if let Some((_, grp)) = groups.iter().find(|(n, _)| *n == cur)
            && let Some(members) = grp.get("members").and_then(Value::as_array)
        {
            for m in members {
                if let Some(s) = m.as_str() {
                    let root = split_member_ref(s).0.to_string();
                    if visited.insert(root.clone()) {
                        stack.push(root);
                    }
                }
            }
        }
    }
    visited
}

/// Check every active lock against direct field changes and hook-reported downstream moves.
///
/// When `rename_pair` is `Some((old, new))`, pure reference-following rewrites on *other*
/// entities (e.g. `hall.right_of` updating from `old` to `new`) do not violate a lock on `hall`,
/// and a single-key lock `old.<key>` (other than `name`) allows the rename as long as `<key>`'s
/// value is unchanged (the lock itself is then migrated to `new.<key>`).
///
/// What is held for `by` does not stop them.
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_locks(
    locks: &[SceneLock],
    before: &Value,
    after: &Value,
    changed: &[FieldChange],
    moved: &[MovedEntry],
    rename_pair: Option<(&str, &str)>,
    is_undo: bool,
    by: &str,
) -> Result<(), StoreError> {
    if locks.is_empty() {
        return Ok(());
    }

    for lock in locks.iter().filter(|l| l.stops(by)) {
        match &lock.key {
            None => {
                // Whole object, group, or shot lock.
                let mut protected = BTreeSet::new();
                protected.insert(lock.entity.clone());
                protected.extend(expand_group_members(before, &lock.entity));
                protected.extend(expand_group_members(after, &lock.entity));

                for ch in changed {
                    let ch_entity = ch.what.split('.').next().unwrap_or(&ch.what);
                    if !protected.contains(ch_entity) {
                        continue;
                    }
                    if let Some((old, new)) = rename_pair
                        && !protected.contains(old)
                        && is_pure_rename_ref_rewrite(ch, old, new)
                    {
                        continue;
                    }
                    let how = if is_undo {
                        format!("undo would change {}", ch.what)
                    } else {
                        format!("cannot change {}", ch.what)
                    };
                    return Err(lock.refusal(how));
                }

                for mv in moved {
                    if protected.contains(&mv.name) {
                        let how = if is_undo {
                            format!("undo would move '{}' (because {})", mv.name, mv.because)
                        } else {
                            format!("would move '{}' (because {})", mv.name, mv.because)
                        };
                        return Err(lock.refusal(how));
                    }
                }
            }
            Some(key) => {
                let locked_path = format!("{}.{key}", lock.entity);

                // Special case: renaming the entity that owns a single-key lock.
                if let Some((old, new)) = rename_pair
                    && old == lock.entity
                {
                    if key == "name" {
                        return Err(lock.refusal(format!(
                            "cannot rename '{old}' while {locked_path} is locked"
                        )));
                    }
                    let before_val = get_path(before, &locked_path).ok().flatten();
                    let after_val = get_path(after, &format!("{new}.{key}")).ok().flatten();
                    if before_val != after_val {
                        return Err(lock.refusal(format!("rename would change {locked_path}")));
                    }
                    // Otherwise key value is preserved and lock migrates to `new.<key>`.
                } else {
                    for ch in changed {
                        if !path_overlaps(&ch.what, &locked_path) {
                            continue;
                        }
                        if let Some((old, new)) = rename_pair
                            && old != lock.entity
                            && is_pure_rename_ref_rewrite(ch, old, new)
                        {
                            continue;
                        }
                        let how = if is_undo {
                            format!("undo would change {}", ch.what)
                        } else {
                            format!("cannot change {}", ch.what)
                        };
                        return Err(lock.refusal(how));
                    }
                }

                for mv in moved {
                    let target_entity = match rename_pair {
                        Some((old, new)) if old == lock.entity => new,
                        _ => lock.entity.as_str(),
                    };
                    if mv.name == target_entity && key_affected_by_move(key, &mv.changes) {
                        let how = if is_undo {
                            format!("undo would move '{}' (because {})", mv.name, mv.because)
                        } else {
                            format!("would move '{}' (because {})", mv.name, mv.because)
                        };
                        return Err(lock.refusal(how));
                    }
                }
            }
        }
    }

    Ok(())
}

/// Update any lock targeting `old_name` (or `old_name.<key>`) to `new_name`.
/// Returns the list of updated lock target strings.
pub(crate) fn rename_locks(locks: &mut [SceneLock], old_name: &str, new_name: &str) -> Vec<String> {
    let mut updated = Vec::new();
    for lock in locks.iter_mut() {
        if lock.entity == old_name {
            lock.entity = new_name.to_string();
            lock.target = match &lock.key {
                Some(k) => format!("{new_name}.{k}"),
                None => new_name.to_string(),
            };
            updated.push(lock.target.clone());
        }
    }
    locks.sort_by(|a, b| a.target.cmp(&b.target));
    updated
}

pub(crate) fn path_overlaps(changed_path: &str, locked_path: &str) -> bool {
    if changed_path == locked_path {
        return true;
    }
    if changed_path.len() > locked_path.len()
        && changed_path.starts_with(locked_path)
        && changed_path.as_bytes()[locked_path.len()] == b'.'
    {
        return true;
    }
    if locked_path.len() > changed_path.len()
        && locked_path.starts_with(changed_path)
        && locked_path.as_bytes()[changed_path.len()] == b'.'
    {
        return true;
    }
    false
}

fn is_placement_key(key: &str) -> bool {
    let first = key.split('.').next().unwrap_or(key);
    matches!(
        first,
        "at" | "on"
            | "lift"
            | "left_of"
            | "right_of"
            | "front_of"
            | "behind"
            | "gap"
            | "align"
            | "inside"
            | "screen"
            | "aside"
            | "centre_x"
            | "centre_y"
    )
}

fn key_affected_by_move(key: &str, changes: &serde_json::Map<String, Value>) -> bool {
    if is_placement_key(key) {
        return true;
    }
    if changes.contains_key(key) {
        return true;
    }
    let underscored = key.replace('.', "_");
    if changes.contains_key(&underscored) {
        return true;
    }
    let first = key.split('.').next().unwrap_or(key);
    changes.contains_key(first)
}

/// Returns true if a `FieldChange` on a non-renamed entity is purely a reference update
/// replacing `old` with `new` (for example `hall.right_of: "west_tower" -> "north_tower"`
/// or `model_shot.camera.want.castle` removed & `model_shot.camera.want.fortress` added).
fn is_pure_rename_ref_rewrite(ch: &FieldChange, old: &str, new: &str) -> bool {
    // Camera want/show key rekeying shows up as Added/Removed of `<shot>.camera.want.<old|new>`.
    let segs: Vec<&str> = ch.what.split('.').collect();
    if segs.len() >= 4
        && segs[1] == "camera"
        && segs[2] == "want"
        && (split_member_ref(segs[3]).0 == old || split_member_ref(segs[3]).0 == new)
    {
        return true;
    }
    if segs.len() >= 3
        && segs[1] == "show"
        && (split_member_ref(segs[2]).0 == old || split_member_ref(segs[2]).0 == new)
    {
        return true;
    }

    if ch.op != ChangeOp::Changed {
        return false;
    }
    let (Some(from), Some(to)) = (&ch.from, &ch.to) else {
        return false;
    };
    let field = segs.get(1).copied().unwrap_or("");
    match field {
        "on" | "left_of" | "right_of" | "front_of" | "behind" | "align" | "centre_x"
        | "centre_y" | "repeat" => rewrite_ref_str_value(from, old, new) == *to,
        "size" => rewrite_size_array_value(from, old, new) == *to,
        "members" => rewrite_members_value(from, old, new) == *to,
        "camera" => true,
        _ => false,
    }
}

fn rewrite_ref_str_value(val: &Value, old: &str, new: &str) -> Value {
    match val {
        Value::String(s) => {
            let (root, suffix) = split_member_ref(s);
            if root == old {
                match suffix {
                    Some(suf) => Value::String(format!("{new}{suf}")),
                    None => Value::String(new.to_string()),
                }
            } else {
                val.clone()
            }
        }
        Value::Object(map) => {
            let mut out = serde_json::Map::new();
            for (k, v) in map {
                out.insert(k.clone(), rewrite_ref_str_value(v, old, new));
            }
            Value::Object(out)
        }
        _ => val.clone(),
    }
}

fn rewrite_size_array_value(val: &Value, old: &str, new: &str) -> Value {
    let Some(arr) = val.as_array() else {
        return val.clone();
    };
    let out = arr
        .iter()
        .map(|el| match el.as_str() {
            Some(expr) => {
                if let Some((base, rest)) = crate::path::parse_size_expr(expr) {
                    let (root, suffix) = split_member_ref(base);
                    if root == old {
                        let replaced = match suffix {
                            Some(suf) => format!("{new}{suf}{rest}"),
                            None => format!("{new}{rest}"),
                        };
                        return Value::String(replaced);
                    }
                }
                el.clone()
            }
            None => el.clone(),
        })
        .collect();
    Value::Array(out)
}

fn rewrite_members_value(val: &Value, old: &str, new: &str) -> Value {
    let Some(arr) = val.as_array() else {
        return val.clone();
    };
    let out = arr
        .iter()
        .map(|el| rewrite_ref_str_value(el, old, new))
        .collect();
    Value::Array(out)
}
