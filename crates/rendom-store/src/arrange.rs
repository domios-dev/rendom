use crate::error::{ExitCode, StoreError};
use crate::path::{
    TargetLocation, entity_kind_for_collection, find_dangling_references, get_entity,
    get_entity_mut, iter_named_entries, known_names, locate_root, nearest_names, parse_size_expr,
    split_member_ref, validate_entity_name,
};
use crate::scene_lock::expand_group_members;
use crate::store::Variant;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

/// All placement keys exchanged by `swap` and managed by `copy`/`move`.
pub(crate) const PLACE_KEYS: [&str; 12] = [
    "at", "on", "lift", "left_of", "right_of", "front_of", "behind", "gap", "align", "inside",
    "screen", "aside",
];

const SIDE_REL_KEYS: [&str; 5] = ["on", "left_of", "right_of", "front_of", "behind"];

/// One film shader file that references an object's `OBJECT_<NAME>` identifier.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShaderReference {
    /// Path relative to the scene's directory (using `/` separators).
    pub file: String,
    /// 1-based line numbers where the identifier appears.
    pub lines: Vec<usize>,
    /// The matched identifier, e.g. `"OBJECT_BALL"`.
    pub identifier: String,
}

// ---------------------------------------------------------------------------
// Deterministic object id and default element seed
// ---------------------------------------------------------------------------

/// Deterministic 32-bit object id derived from an entity name (FNV-1a, `.max(1)`).
///
/// Matches `rendom_core::Name::object_id()` so `rendom-store` can write down an
/// object's old seed on `rename` without depending on `rendom-core`.
pub fn object_id_for_name(name: &str) -> u32 {
    let hash = name.bytes().fold(0x811c_9dc5_u32, |hash, byte| {
        (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193)
    });
    hash.max(1)
}

/// Deterministic per-element default seed for a piece or point when its `seed` column is absent.
///
/// Matches `rendom_core::random::of_element(object_id, element_id)`.
///
/// The mixing step is the 32-bit finalizer of MurmurHash3, written from its formula.
/// Source: aappleby/smhasher, `src/MurmurHash3.cpp`, commit
/// `92cf3702fcfaadc84eb7bef59825a23e0cd84f56`, public domain.
pub fn default_element_seed(object_id: u32, element_id: u32) -> u32 {
    fn finish(mut h: u32) -> u32 {
        h ^= h >> 16;
        h = h.wrapping_mul(0x85eb_ca6b);
        h ^= h >> 13;
        h = h.wrapping_mul(0xc2b2_ae35);
        h ^ (h >> 16)
    }
    [object_id, element_id]
        .iter()
        .fold(0u32, |h, word| finish(h.wrapping_add(0x9e37_79b9) ^ word))
}

// ---------------------------------------------------------------------------
// Shader file scanning for `OBJECT_<UPPER_NAME>`
// ---------------------------------------------------------------------------

/// Scan the film's shader files for references to `OBJECT_<UPPER_NAME>`.
pub fn scan_shader_references(
    scene_path: &Path,
    scene: &Value,
    name: &str,
) -> Result<Vec<ShaderReference>, StoreError> {
    let identifier = format!("OBJECT_{}", name.to_ascii_uppercase());
    let base_dir = scene_path.parent().unwrap_or_else(|| Path::new("."));

    let mut files = BTreeSet::<PathBuf>::new();

    // 1. Explicitly named shader files in the scene document.
    if let Some(film) = scene.get("film").and_then(Value::as_object) {
        for key in ["distance", "light", "air", "picture"] {
            if let Some(rel) = film.get(key).and_then(Value::as_str) {
                let p = base_dir.join(rel);
                if p.is_file() {
                    files.insert(p);
                }
            }
        }
        if let Some(ops) = film.get("operators").and_then(Value::as_array) {
            for op in ops {
                for key in ["file", "shader"] {
                    if let Some(rel) = op.get(key).and_then(Value::as_str) {
                        let p = base_dir.join(rel);
                        if p.is_file() {
                            files.insert(p);
                        }
                    }
                }
            }
        }
    }
    if let Some(looks) = scene.get("looks").and_then(Value::as_object) {
        for look in looks.values() {
            if let Some(rel) = look.get("surface").and_then(Value::as_str) {
                let p = base_dir.join(rel);
                if p.is_file() {
                    files.insert(p);
                }
            }
        }
    }

    // 2. `.slang` files directly beside scene.json and recursively under `shaders/`.
    if base_dir.is_dir() {
        if let Ok(entries) = fs::read_dir(base_dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_file() && is_shader_extension(&p) {
                    files.insert(p);
                }
            }
        }
        let shaders_dir = base_dir.join("shaders");
        if shaders_dir.is_dir() {
            collect_shader_files_recursive(&shaders_dir, &mut files);
        }
    }

    let mut refs = Vec::new();
    for file_path in files {
        let content = fs::read_to_string(&file_path).map_err(|e| {
            StoreError::io(&format!("read shader file {}", file_path.display()), e)
        })?;
        let mut lines = Vec::new();
        for (idx, line) in content.lines().enumerate() {
            if contains_whole_identifier(line, &identifier) {
                lines.push(idx + 1);
            }
        }
        if !lines.is_empty() {
            let rel = file_path
                .strip_prefix(base_dir)
                .unwrap_or(&file_path)
                .to_string_lossy()
                .replace('\\', "/");
            refs.push(ShaderReference {
                file: rel,
                lines,
                identifier: identifier.clone(),
            });
        }
    }
    refs.sort_by(|a, b| a.file.cmp(&b.file));
    Ok(refs)
}

fn is_shader_extension(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|s| s.to_str()),
        Some("slang" | "hlsl" | "glsl" | "wgsl")
    )
}

fn collect_shader_files_recursive(dir: &Path, out: &mut BTreeSet<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            if let Some(name) = p.file_name().and_then(|s| s.to_str())
                && (name.starts_with('.') || name == "out")
            {
                continue;
            }
            collect_shader_files_recursive(&p, out);
        } else if p.is_file() && is_shader_extension(&p) {
            out.insert(p);
        }
    }
}

fn contains_whole_identifier(line: &str, ident: &str) -> bool {
    let bytes = line.as_bytes();
    let ident_len = ident.len();
    let mut start = 0usize;
    while let Some(pos) = line[start..].find(ident) {
        let abs = start + pos;
        let before_ok = abs == 0 || !is_ident_byte(bytes[abs - 1]);
        let after_idx = abs + ident_len;
        let after_ok = after_idx >= bytes.len() || !is_ident_byte(bytes[after_idx]);
        if before_ok && after_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

// ---------------------------------------------------------------------------
// COPY
// ---------------------------------------------------------------------------

/// Copy an object, group (with everything inside), or shot with optional placement overrides.
pub(crate) fn copy_in_scene(
    scene: &mut Value,
    source: &str,
    new_name: &str,
    overrides: &[(String, Value)],
) -> Result<(), StoreError> {
    let Some(loc) = locate_root(scene, source) else {
        let near = nearest_names(source, &known_names(scene), 3);
        return Err(StoreError::unknown_name(source, &near));
    };

    let coll = match &loc {
        TargetLocation::ArrayItem { coll, .. } | TargetLocation::MapItem { coll, .. } => *coll,
        TargetLocation::TopLevel { .. } => {
            let near = nearest_names(source, &known_names(scene), 3);
            return Err(StoreError::unknown_name(source, &near));
        }
    };

    validate_entity_name(entity_kind_for_collection(coll), new_name)?;

    // Reject trying to set `name` inside overrides.
    for (k, _) in overrides {
        if k == "name" {
            return Err(StoreError::unknown_key(
                "name",
                &["pass the new name as the second argument of copy".to_string()],
            ));
        }
    }

    match coll {
        "objects" => copy_object_in_scene(scene, source, new_name, overrides),
        "groups" => copy_group_in_scene(scene, source, new_name, overrides),
        "shots" => copy_shot_in_scene(scene, source, new_name, overrides),
        _ => unreachable!(),
    }
}

fn copy_object_in_scene(
    scene: &mut Value,
    source: &str,
    new_name: &str,
    overrides: &[(String, Value)],
) -> Result<(), StoreError> {
    let loc = locate_root(scene, source).unwrap();
    let mut cloned = get_entity(scene, &loc)
        .cloned()
        .ok_or_else(|| StoreError::unknown_name(source, &known_names(scene)))?;

    if let Some(map) = cloned.as_object_mut() {
        map.insert("name".to_string(), Value::String(new_name.to_string()));
        apply_object_overrides(map, overrides)?;
    }

    // Check existing entry for idempotency or conflict.
    if let Some(existing_loc) = locate_root(scene, new_name) {
        if let TargetLocation::ArrayItem { coll: "objects", .. }
        | TargetLocation::MapItem { coll: "objects", .. } = &existing_loc
            && get_entity(scene, &existing_loc) == Some(&cloned)
        {
            return Ok(());
        }
        return Err(StoreError::duplicate_name(new_name));
    }

    // Tentatively insert and verify no dangling references were introduced by overrides.
    let mut candidate = scene.clone();
    insert_into_collection(&mut candidate, "objects", new_name, cloned)?;
    check_no_new_dangling(scene, &candidate)?;
    *scene = candidate;
    Ok(())
}

fn copy_shot_in_scene(
    scene: &mut Value,
    source: &str,
    new_name: &str,
    overrides: &[(String, Value)],
) -> Result<(), StoreError> {
    let loc = locate_root(scene, source).unwrap();
    let mut cloned = get_entity(scene, &loc)
        .cloned()
        .ok_or_else(|| StoreError::unknown_name(source, &known_names(scene)))?;

    if let Some(map) = cloned.as_object_mut() {
        map.insert("name".to_string(), Value::String(new_name.to_string()));
        for (k, v) in overrides {
            set_nested_in_map(map, k, v.clone())?;
        }
    }

    if let Some(existing_loc) = locate_root(scene, new_name) {
        if let TargetLocation::ArrayItem { coll: "shots", .. }
        | TargetLocation::MapItem { coll: "shots", .. } = &existing_loc
            && get_entity(scene, &existing_loc) == Some(&cloned)
        {
            return Ok(());
        }
        return Err(StoreError::duplicate_name(new_name));
    }

    let mut candidate = scene.clone();
    insert_into_collection(&mut candidate, "shots", new_name, cloned)?;
    check_no_new_dangling(scene, &candidate)?;
    *scene = candidate;
    Ok(())
}

fn copy_group_in_scene(
    scene: &mut Value,
    source: &str,
    new_name: &str,
    overrides: &[(String, Value)],
) -> Result<(), StoreError> {
    // 1. Collect all transitively included member names (objects and nested subgroups).
    let member_set = expand_group_members(scene, source);

    // Build mapping old -> new for all copied entities, preserving scene order.
    let mut rename_map: BTreeMap<String, String> = BTreeMap::new();
    rename_map.insert(source.to_string(), new_name.to_string());

    let mut ordered_objects: Vec<(String, Value)> = Vec::new();
    if let Some(objs) = scene.get("objects") {
        for (name, map) in iter_named_entries(objs) {
            if member_set.contains(name) {
                let copy_name = format!("{new_name}_{name}");
                validate_entity_name("object", &copy_name)?;
                rename_map.insert(name.to_string(), copy_name.clone());
                ordered_objects.push((copy_name, Value::Object(map.clone())));
            }
        }
    }

    let mut ordered_subgroups: Vec<(String, Value)> = Vec::new();
    if let Some(groups) = scene.get("groups") {
        for (name, map) in iter_named_entries(groups) {
            if name != source && member_set.contains(name) {
                let copy_name = format!("{new_name}_{name}");
                validate_entity_name("group", &copy_name)?;
                rename_map.insert(name.to_string(), copy_name.clone());
                ordered_subgroups.push((copy_name, Value::Object(map.clone())));
            }
        }
    }

    let src_loc = locate_root(scene, source).unwrap();
    let mut new_group_val = get_entity(scene, &src_loc)
        .cloned()
        .ok_or_else(|| StoreError::unknown_name(source, &known_names(scene)))?;

    // Track which copied objects have internal relations per axis BEFORE applying overrides.
    let copied_names: BTreeSet<String> = rename_map.values().cloned().collect();

    // 2. Rewrite names and internal references in all copied objects and groups.
    for (copy_name, obj_val) in &mut ordered_objects {
        if let Some(map) = obj_val.as_object_mut() {
            map.insert("name".to_string(), Value::String(copy_name.clone()));
            rewrite_object_refs_with_map(map, &rename_map);
        }
    }
    for (copy_name, grp_val) in &mut ordered_subgroups {
        if let Some(map) = grp_val.as_object_mut() {
            map.insert("name".to_string(), Value::String(copy_name.clone()));
            rewrite_group_refs_with_map(map, &rename_map);
        }
    }
    if let Some(map) = new_group_val.as_object_mut() {
        map.insert("name".to_string(), Value::String(new_name.to_string()));
        rewrite_group_refs_with_map(map, &rename_map);
    }

    // 3. Apply placement overrides to the copied group and its anchor object(s).
    if !overrides.is_empty() {
        apply_group_copy_overrides(
            new_group_val.as_object_mut().unwrap(),
            &mut ordered_objects,
            &copied_names,
            overrides,
        )?;
    }

    // 4. Check idempotency vs duplicate name conflicts across ALL entities to be created.
    let mut all_present_and_equal = true;
    for (name, val) in &ordered_objects {
        match locate_root(scene, name) {
            Some(loc) => {
                if matches!(
                    loc,
                    TargetLocation::ArrayItem { coll: "objects", .. }
                        | TargetLocation::MapItem { coll: "objects", .. }
                ) && get_entity(scene, &loc) == Some(val)
                {
                    // Identical copy already exists.
                } else {
                    return Err(StoreError::duplicate_name(name));
                }
            }
            None => all_present_and_equal = false,
        }
    }
    for (name, val) in ordered_subgroups
        .iter()
        .chain(std::iter::once(&(new_name.to_string(), new_group_val.clone())))
    {
        match locate_root(scene, name) {
            Some(loc) => {
                if matches!(
                    loc,
                    TargetLocation::ArrayItem { coll: "groups", .. }
                        | TargetLocation::MapItem { coll: "groups", .. }
                ) && get_entity(scene, &loc) == Some(val)
                {
                    // Identical copy already exists.
                } else {
                    return Err(StoreError::duplicate_name(name));
                }
            }
            None => all_present_and_equal = false,
        }
    }

    if all_present_and_equal {
        return Ok(());
    }

    // 5. Insert everything into a candidate copy and verify zero new dangling refs.
    let mut candidate = scene.clone();
    for (name, val) in ordered_objects {
        if locate_root(&candidate, &name).is_none() {
            insert_into_collection(&mut candidate, "objects", &name, val)?;
        }
    }
    for (name, val) in ordered_subgroups {
        if locate_root(&candidate, &name).is_none() {
            insert_into_collection(&mut candidate, "groups", &name, val)?;
        }
    }
    if locate_root(&candidate, new_name).is_none() {
        insert_into_collection(&mut candidate, "groups", new_name, new_group_val)?;
    }

    check_no_new_dangling(scene, &candidate)?;
    *scene = candidate;
    Ok(())
}

fn apply_group_copy_overrides(
    group_map: &mut Map<String, Value>,
    objects: &mut [(String, Value)],
    copied_names: &BTreeSet<String>,
    overrides: &[(String, Value)],
) -> Result<(), StoreError> {
    let mut group_overrides = Vec::new();
    let mut obj_overrides = Vec::new();

    for (k, v) in overrides {
        let root_k = k.split('.').next().unwrap_or(k.as_str());
        if matches!(root_k, "centre_x" | "centre_y" | "scale") {
            group_overrides.push((k.clone(), v.clone()));
        } else {
            obj_overrides.push((k.clone(), v.clone()));
        }
    }

    for (k, v) in &group_overrides {
        if v.is_null() {
            group_map.remove(k);
        } else {
            set_nested_in_map(group_map, k, v.clone())?;
        }
    }

    if obj_overrides.is_empty() || objects.is_empty() {
        return Ok(());
    }

    let sets_x = obj_overrides
        .iter()
        .any(|(k, _)| override_touches_x(k));
    let sets_y = obj_overrides
        .iter()
        .any(|(k, _)| override_touches_y(k));
    let sets_z = obj_overrides
        .iter()
        .any(|(k, _)| override_touches_z(k));

    if sets_x && !group_overrides.iter().any(|(k, _)| k == "centre_x") {
        group_map.remove("centre_x");
    }
    if sets_y && !group_overrides.iter().any(|(k, _)| k == "centre_y") {
        group_map.remove("centre_y");
    }

    // Split overrides into:
    // - Z-only (`on`, `lift`): apply to every copied object whose `on` is NOT another copied object
    // - X/Y/other placement overrides: apply to the anchor member(s) that have no internal relation on that axis
    let z_only: Vec<(String, Value)> = obj_overrides
        .iter()
        .filter(|(k, _)| matches!(k.as_str(), "on" | "lift"))
        .cloned()
        .collect();
    let non_z: Vec<(String, Value)> = obj_overrides
        .iter()
        .filter(|(k, _)| !matches!(k.as_str(), "on" | "lift"))
        .cloned()
        .collect();

    if sets_z && !z_only.is_empty() {
        for (_, obj_val) in objects.iter_mut() {
            if let Some(map) = obj_val.as_object_mut() {
                let stands_on_internal = map
                    .get("on")
                    .and_then(Value::as_str)
                    .is_some_and(|t| copied_names.contains(split_member_ref(t).0));
                if !stands_on_internal {
                    apply_object_overrides(map, &z_only)?;
                }
            }
        }
    }

    if !non_z.is_empty() {
        // Choose anchor(s): members without an internal relation on the overridden horizontal axis.
        let mut anchor_idx: Option<usize> = None;
        for (idx, (_, obj_val)) in objects.iter().enumerate() {
            let Some(map) = obj_val.as_object() else { continue };
            let internal_x = has_internal_x_relation(map, copied_names);
            let internal_y = has_internal_y_relation(map, copied_names);
            let free = (!sets_x || !internal_x) && (!sets_y || !internal_y);
            if free {
                anchor_idx = Some(idx);
                break;
            }
        }
        let primary_idx = anchor_idx.unwrap_or(0);
        let primary_name = objects[primary_idx].0.clone();

        if let Some(map) = objects[primary_idx].1.as_object_mut() {
            apply_object_overrides(map, &non_z)?;
        }

        // If Y was overridden (e.g. `front_of=castle gap=2`) and other members had no internal Y
        // relation (e.g. all members had `inside: {back: 1}`), keep them aligned to the primary
        // anchor in Y instead of leaving them stuck at the old `inside.back`!
        if sets_y && !sets_x {
            let has_gap = non_z.iter().any(|(k, _)| k == "gap");
            for (idx, (_, obj_val)) in objects.iter_mut().enumerate() {
                if idx == primary_idx {
                    continue;
                }
                if let Some(map) = obj_val.as_object_mut()
                    && !has_internal_y_relation(map, copied_names)
                {
                    let has_x_rel = map.contains_key("left_of") || map.contains_key("right_of");
                    if has_gap && has_x_rel {
                        clear_y_placement(map);
                        let align_entry = map
                            .entry("align".to_string())
                            .or_insert_with(|| Value::Object(Map::new()));
                        if let Some(align_map) = align_entry.as_object_mut() {
                            align_map.insert("y".to_string(), Value::String(primary_name.clone()));
                        }
                    } else {
                        apply_object_overrides(map, &non_z)?;
                    }
                }
            }
        }
    }

    Ok(())
}

fn has_internal_x_relation(map: &Map<String, Value>, copied_names: &BTreeSet<String>) -> bool {
    for rel in ["left_of", "right_of"] {
        if let Some(t) = map.get(rel).and_then(Value::as_str)
            && copied_names.contains(split_member_ref(t).0)
        {
            return true;
        }
    }
    if let Some(align) = map.get("align").and_then(Value::as_object) {
        for edge in ["left", "right", "x"] {
            if let Some(t) = align.get(edge).and_then(Value::as_str)
                && copied_names.contains(split_member_ref(t).0)
            {
                return true;
            }
        }
    }
    false
}

fn has_internal_y_relation(map: &Map<String, Value>, copied_names: &BTreeSet<String>) -> bool {
    for rel in ["front_of", "behind"] {
        if let Some(t) = map.get(rel).and_then(Value::as_str)
            && copied_names.contains(split_member_ref(t).0)
        {
            return true;
        }
    }
    if let Some(align) = map.get("align").and_then(Value::as_object) {
        for edge in ["front", "back", "y"] {
            if let Some(t) = align.get(edge).and_then(Value::as_str)
                && copied_names.contains(split_member_ref(t).0)
            {
                return true;
            }
        }
    }
    false
}

fn override_touches_x(key: &str) -> bool {
    matches!(
        key,
        "at" | "left_of"
            | "right_of"
            | "screen"
            | "screen.x"
            | "align.left"
            | "align.right"
            | "align.x"
            | "inside.left"
            | "inside.right"
    )
}

fn override_touches_y(key: &str) -> bool {
    matches!(
        key,
        "at" | "front_of"
            | "behind"
            | "screen.y"
            | "align.front"
            | "align.back"
            | "align.y"
            | "inside.front"
            | "inside.back"
    )
}

fn override_touches_z(key: &str) -> bool {
    matches!(key, "on" | "lift" | "at")
}

/// Apply `--set k=v` overrides onto a copied object, clearing conflicting placement keys
/// on the same axis so the copy never ends up with `place.twice`.
fn apply_object_overrides(
    map: &mut Map<String, Value>,
    overrides: &[(String, Value)],
) -> Result<(), StoreError> {
    let has_gap_override = overrides.iter().any(|(k, _)| k == "gap");
    let has_lift_override = overrides.iter().any(|(k, _)| k == "lift");

    for (key, value) in overrides {
        if value.is_null() {
            remove_nested_in_map(map, key);
            continue;
        }
        match key.as_str() {
            "at" => {
                let len = value.as_array().map(Vec::len).unwrap_or(0);
                clear_x_placement(map);
                clear_y_placement(map);
                map.remove("gap");
                if len >= 3 {
                    map.remove("on");
                    map.remove("lift");
                }
                map.insert("at".to_string(), value.clone());
            }
            "left_of" | "right_of" => {
                clear_x_placement(map);
                if !has_gap_override && !map.contains_key("front_of") && !map.contains_key("behind")
                {
                    map.remove("gap");
                }
                map.insert(key.clone(), value.clone());
            }
            "front_of" | "behind" => {
                clear_y_placement(map);
                if !has_gap_override && !map.contains_key("left_of") && !map.contains_key("right_of")
                {
                    map.remove("gap");
                }
                map.insert(key.clone(), value.clone());
            }
            "on" => {
                if let Some(arr) = map.get_mut("at").and_then(Value::as_array_mut)
                    && arr.len() >= 3
                {
                    arr.truncate(2);
                }
                if !has_lift_override {
                    map.remove("lift");
                }
                map.insert("on".to_string(), value.clone());
            }
            "screen" => {
                if let Some(s) = value.as_object() {
                    if s.contains_key("x") {
                        clear_x_placement(map);
                    }
                    if s.contains_key("y") {
                        clear_y_placement(map);
                    }
                }
                map.insert("screen".to_string(), value.clone());
            }
            "align" => {
                if let Some(a) = value.as_object() {
                    if a.contains_key("left") || a.contains_key("right") || a.contains_key("x") {
                        clear_x_placement(map);
                    }
                    if a.contains_key("front") || a.contains_key("back") || a.contains_key("y") {
                        clear_y_placement(map);
                    }
                }
                map.insert("align".to_string(), value.clone());
            }
            "inside" => {
                if let Some(i) = value.as_object() {
                    if i.contains_key("left") || i.contains_key("right") {
                        clear_x_placement(map);
                    }
                    if i.contains_key("front") || i.contains_key("back") {
                        clear_y_placement(map);
                    }
                }
                map.insert("inside".to_string(), value.clone());
            }
            other => {
                set_nested_in_map(map, other, value.clone())?;
            }
        }
    }
    // A new place forgets the old `aside`, but not one that is given with it.
    if let Some((_, aside)) = overrides.iter().find(|(k, v)| k == "aside" && !v.is_null()) {
        map.insert("aside".to_string(), aside.clone());
    }
    Ok(())
}

/// Takes one direction out of `aside`: it was metres away from a place that is given up.
fn clear_aside(map: &mut Map<String, Value>, axis: usize) {
    if let Some(aside) = map.get_mut("aside").and_then(Value::as_array_mut) {
        if let Some(metres) = aside.get_mut(axis) {
            *metres = 0.into();
        }
        if aside.iter().all(|metres| metres.as_f64() == Some(0.0)) {
            map.remove("aside");
        }
    }
}

fn clear_x_placement(map: &mut Map<String, Value>) {
    clear_aside(map, 0);
    map.remove("left_of");
    map.remove("right_of");
    map.remove("at");
    if let Some(align) = map.get_mut("align").and_then(Value::as_object_mut) {
        align.remove("left");
        align.remove("right");
        align.remove("x");
        if align.is_empty() {
            map.remove("align");
        }
    }
    if let Some(inside) = map.get_mut("inside").and_then(Value::as_object_mut) {
        inside.remove("left");
        inside.remove("right");
        if inside.is_empty() {
            map.remove("inside");
        }
    }
    if let Some(screen) = map.get_mut("screen").and_then(Value::as_object_mut) {
        screen.remove("x");
        if !screen.contains_key("y") {
            map.remove("screen");
        }
    }
}

fn clear_y_placement(map: &mut Map<String, Value>) {
    clear_aside(map, 1);
    map.remove("front_of");
    map.remove("behind");
    map.remove("at");
    if let Some(align) = map.get_mut("align").and_then(Value::as_object_mut) {
        align.remove("front");
        align.remove("back");
        align.remove("y");
        if align.is_empty() {
            map.remove("align");
        }
    }
    if let Some(inside) = map.get_mut("inside").and_then(Value::as_object_mut) {
        inside.remove("front");
        inside.remove("back");
        if inside.is_empty() {
            map.remove("inside");
        }
    }
    if let Some(screen) = map.get_mut("screen").and_then(Value::as_object_mut) {
        screen.remove("y");
        if !screen.contains_key("x") {
            map.remove("screen");
        }
    }
}

fn set_nested_in_map(
    map: &mut Map<String, Value>,
    key_path: &str,
    value: Value,
) -> Result<(), StoreError> {
    let segs: Vec<&str> = key_path.split('.').collect();
    if segs.is_empty() || segs.iter().any(|s| s.is_empty()) {
        return Err(StoreError::unknown_key(key_path, &[]));
    }
    let mut cur = map;
    for &seg in &segs[..segs.len() - 1] {
        let entry = cur
            .entry(seg.to_string())
            .or_insert_with(|| Value::Object(Map::new()));
        let Some(next) = entry.as_object_mut() else {
            return Err(StoreError::unknown_key(key_path, &[]));
        };
        cur = next;
    }
    cur.insert((*segs.last().unwrap()).to_string(), value);
    Ok(())
}

fn remove_nested_in_map(map: &mut Map<String, Value>, key_path: &str) {
    let segs: Vec<&str> = key_path.split('.').collect();
    if segs.is_empty() || segs.iter().any(|s| s.is_empty()) {
        return;
    }
    let mut cur = map;
    for &seg in &segs[..segs.len() - 1] {
        let Some(next) = cur.get_mut(seg).and_then(Value::as_object_mut) else {
            return;
        };
        cur = next;
    }
    cur.remove(*segs.last().unwrap());
}

fn insert_into_collection(
    scene: &mut Value,
    collection: &str,
    name: &str,
    item: Value,
) -> Result<(), StoreError> {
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
        Value::Array(arr) => {
            arr.push(item);
            Ok(())
        }
        Value::Object(map) => {
            map.insert(name.to_string(), item);
            Ok(())
        }
        _ => Err(StoreError::unknown_key(collection, &[])),
    }
}

fn check_no_new_dangling(before: &Value, after: &Value) -> Result<(), StoreError> {
    let before_set: BTreeSet<(String, String, String)> = find_dangling_references(before)
        .into_iter()
        .map(|d| (d.from, d.field, d.target))
        .collect();
    for d in find_dangling_references(after) {
        if !before_set.contains(&(d.from.clone(), d.field.clone(), d.target.clone())) {
            if split_member_ref(&d.target).0 == d.from {
                return Err(StoreError::invalid_value(
                    &format!("{}.{}", d.from, d.field),
                    &format!("'{}' cannot refer to itself", d.from),
                    "point the relation to another existing object or group",
                ));
            }
            let near = nearest_names(&d.target, &known_names(after), 3);
            return Err(StoreError::unknown_name(&d.target, &near));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// MOVE
// ---------------------------------------------------------------------------

/// Move an object (or group) by `[dx, dy, dz]` metres, preserving every relation.
///
/// Space convention (`docs/ARCHITECTURE.md` section 2 & `docs/AGENT_WORKFLOW.md` section 3):
/// - `+X` = right (`right_of` increases `gap`, `left_of` decreases `gap`)
/// - `+Y` = behind / away from camera (`behind` increases `gap`, `front_of` decreases `gap`)
/// - `+Z` = up (`on` increases `lift`)
///
/// Refuses with `place.held` (naming the holding key and way out) whenever a non-zero axis
/// is held by `align`, `screen`, `inside`, `centre_x`/`centre_y`, or a neighbour's middle.
pub(crate) fn move_in_scene(
    scene: &mut Value,
    name: &str,
    by: [f64; 3],
) -> Result<(), StoreError> {
    if !by.iter().all(|v| v.is_finite()) {
        return Err(StoreError::invalid_value(
            "by",
            "move offset must contain finite numbers",
            "provide three finite metre offsets: --by <dx> <dy> <dz>",
        ));
    }

    let Some(loc) = locate_root(scene, name) else {
        let near = nearest_names(name, &known_names(scene), 3);
        return Err(StoreError::unknown_name(name, &near));
    };

    let [dx, dy, dz] = by;
    if dx == 0.0 && dy == 0.0 && dz == 0.0 {
        return Ok(());
    }

    match loc {
        TargetLocation::ArrayItem { coll: "objects", .. }
        | TargetLocation::MapItem { coll: "objects", .. } => {
            let group_hold = find_group_centre_hold(scene, name);
            let known = known_names(scene);
            let obj = get_entity_mut(scene, &loc)
                .and_then(Value::as_object_mut)
                .ok_or_else(|| StoreError::unknown_name(name, &known))?;
            move_object_map(name, obj, [dx, dy, dz], &group_hold)
        }
        TargetLocation::ArrayItem { coll: "groups", .. }
        | TargetLocation::MapItem { coll: "groups", .. } => {
            move_group_in_scene(scene, name, [dx, dy, dz])
        }
        _ => Err(StoreError::invalid_value(
            name,
            &format!("'{name}' is not an object or group and cannot be moved"),
            "specify an object or group name",
        )),
    }
}

struct GroupCentreHold {
    centre_x: Option<String>,
    centre_y: Option<String>,
}

fn find_group_centre_hold(scene: &Value, obj_name: &str) -> GroupCentreHold {
    let mut hold = GroupCentreHold {
        centre_x: None,
        centre_y: None,
    };
    let Some(groups_val) = scene.get("groups") else {
        return hold;
    };
    for (gname, grp) in iter_named_entries(groups_val) {
        let members = expand_group_members(scene, gname);
        if members.contains(obj_name) {
            if grp.get("centre_x").and_then(Value::as_str).is_some() && hold.centre_x.is_none() {
                hold.centre_x = Some(format!("{gname}.centre_x"));
            }
            if grp.get("centre_y").and_then(Value::as_str).is_some() && hold.centre_y.is_none() {
                hold.centre_y = Some(format!("{gname}.centre_y"));
            }
        }
    }
    hold
}

fn move_group_in_scene(scene: &mut Value, group_name: &str, by: [f64; 3]) -> Result<(), StoreError> {
    let [dx, dy, dz] = by;
    if let Some(loc) = locate_root(scene, group_name)
        && let Some(grp) = get_entity(scene, &loc).and_then(Value::as_object)
    {
        if dx != 0.0 && grp.get("centre_x").and_then(Value::as_str).is_some() {
            return Err(StoreError::place_held(
                group_name,
                "x",
                &format!("{group_name}.centre_x"),
                format!("remove {group_name}.centre_x or move the anchor object directly"),
            ));
        }
        if dy != 0.0 && grp.get("centre_y").and_then(Value::as_str).is_some() {
            return Err(StoreError::place_held(
                group_name,
                "y",
                &format!("{group_name}.centre_y"),
                format!("remove {group_name}.centre_y or move the anchor object directly"),
            ));
        }
    }

    let members = expand_group_members(scene, group_name);
    let mut member_objects = Vec::new();
    if let Some(objs) = scene.get("objects") {
        for (n, _) in iter_named_entries(objs) {
            if members.contains(n) {
                member_objects.push(n.to_string());
            }
        }
    }
    if member_objects.is_empty() {
        return Err(StoreError::place_held(
            group_name,
            "xyz",
            &format!("{group_name}.members"),
            "group has no object members to move",
        ));
    }

    let mut candidate = scene.clone();
    for obj_name in &member_objects {
        let loc = locate_root(&candidate, obj_name).unwrap();
        let map = get_entity(&candidate, &loc).unwrap().as_object().unwrap();
        let internal_x = has_internal_x_relation(map, &members);
        let internal_y = has_internal_y_relation(map, &members);
        let internal_z = map
            .get("on")
            .and_then(Value::as_str)
            .is_some_and(|t| members.contains(split_member_ref(t).0));

        let eff_dx = if internal_x { 0.0 } else { dx };
        let eff_dy = if internal_y { 0.0 } else { dy };
        let eff_dz = if internal_z { 0.0 } else { dz };
        if eff_dx == 0.0 && eff_dy == 0.0 && eff_dz == 0.0 {
            continue;
        }
        let hold = find_group_centre_hold(&candidate, obj_name);
        let map_mut = get_entity_mut(&mut candidate, &loc)
            .unwrap()
            .as_object_mut()
            .unwrap();
        move_object_map(obj_name, map_mut, [eff_dx, eff_dy, eff_dz], &hold)?;
    }

    *scene = candidate;
    Ok(())
}

fn move_object_map(
    name: &str,
    obj: &mut Map<String, Value>,
    by: [f64; 3],
    group_hold: &GroupCentreHold,
) -> Result<(), StoreError> {
    let [dx, dy, dz] = by;

    let at_len = obj
        .get("at")
        .and_then(Value::as_array)
        .map(Vec::len)
        .unwrap_or(0);
    let has_at_xy = at_len >= 2;
    let has_at_z = at_len >= 3;

    let has_right_of = obj.get("right_of").and_then(Value::as_str).is_some();
    let has_left_of = obj.get("left_of").and_then(Value::as_str).is_some();
    let has_behind = obj.get("behind").and_then(Value::as_str).is_some();
    let has_front_of = obj.get("front_of").and_then(Value::as_str).is_some();
    let has_on = obj.get("on").and_then(Value::as_str).is_some();

    let mut gap_delta_x: Option<f64> = None;
    let mut gap_delta_y: Option<f64> = None;
    let mut lift_delta: Option<f64> = None;
    let mut shift_at_x = false;
    let mut shift_at_y = false;
    let mut shift_at_z = false;

    // Validate X axis
    if dx != 0.0 {
        if has_at_xy {
            shift_at_x = true;
        } else if has_right_of {
            gap_delta_x = Some(dx);
        } else if has_left_of {
            gap_delta_x = Some(-dx);
        } else {
            let (key, way_out) = explain_x_hold(name, obj, group_hold);
            return Err(StoreError::place_held(name, "x", &key, way_out));
        }
    }

    // Validate Y axis
    if dy != 0.0 {
        if has_at_xy {
            shift_at_y = true;
        } else if has_behind {
            gap_delta_y = Some(dy);
        } else if has_front_of {
            gap_delta_y = Some(-dy);
        } else {
            let (key, way_out) = explain_y_hold(name, obj, group_hold);
            return Err(StoreError::place_held(name, "y", &key, way_out));
        }
    }

    // Check shared single `gap` key conflict when an object has BOTH an X and a Y side relation.
    let has_x_rel = has_right_of || has_left_of;
    let has_y_rel = has_behind || has_front_of;
    let final_gap_delta: Option<f64> = match (gap_delta_x, gap_delta_y) {
        (Some(gx), Some(gy)) => {
            if (gx - gy).abs() > 1e-9 {
                return Err(StoreError::place_held(
                    name,
                    "xy",
                    &format!("{name}.gap"),
                    format!(
                        "one gap serves both X and Y relations on '{name}'; replace one relation with align or set {name}.at"
                    ),
                ));
            }
            Some(gx)
        }
        (Some(gx), None) => {
            if has_y_rel {
                return Err(StoreError::place_held(
                    name,
                    "x",
                    &format!("{name}.gap"),
                    format!(
                        "changing {name}.gap for X would also shift the Y relation; replace one relation or set {name}.at"
                    ),
                ));
            }
            Some(gx)
        }
        (None, Some(gy)) => {
            if has_x_rel {
                return Err(StoreError::place_held(
                    name,
                    "y",
                    &format!("{name}.gap"),
                    format!(
                        "changing {name}.gap for Y would also shift the X relation; replace one relation or set {name}.at"
                    ),
                ));
            }
            Some(gy)
        }
        (None, None) => None,
    };

    // Validate Z axis
    if dz != 0.0 {
        if has_at_z {
            shift_at_z = true;
        } else if has_on {
            lift_delta = Some(dz);
        } else {
            let (key, way_out) = explain_z_hold(name, obj);
            return Err(StoreError::place_held(name, "z", &key, way_out));
        }
    }

    // All axes validated; now apply numeric updates cleanly!
    if shift_at_x || shift_at_y || shift_at_z {
        let arr = obj
            .get_mut("at")
            .and_then(Value::as_array_mut)
            .ok_or_else(|| {
                StoreError::invalid_value(
                    &format!("{name}.at"),
                    "at must be an array of numbers",
                    format!("set {name}.at [x, y, z]"),
                )
            })?;
        if shift_at_x {
            let cur = arr[0].as_f64().ok_or_else(|| {
                StoreError::invalid_value(
                    &format!("{name}.at[0]"),
                    "at[0] must be a number",
                    format!("set {name}.at [x, y, z]"),
                )
            })?;
            arr[0] = clean_number(cur + dx);
        }
        if shift_at_y {
            let cur = arr[1].as_f64().ok_or_else(|| {
                StoreError::invalid_value(
                    &format!("{name}.at[1]"),
                    "at[1] must be a number",
                    format!("set {name}.at [x, y, z]"),
                )
            })?;
            arr[1] = clean_number(cur + dy);
        }
        if shift_at_z {
            let cur = arr[2].as_f64().ok_or_else(|| {
                StoreError::invalid_value(
                    &format!("{name}.at[2]"),
                    "at[2] must be a number",
                    format!("set {name}.at [x, y, z]"),
                )
            })?;
            arr[2] = clean_number(cur + dz);
        }
    }

    if let Some(dg) = final_gap_delta {
        let old_gap = match obj.get("gap") {
            None | Some(Value::Null) => 0.0,
            Some(v) => v.as_f64().ok_or_else(|| {
                StoreError::invalid_value(
                    &format!("{name}.gap"),
                    "gap must be a number",
                    format!("set {name}.gap <metres>"),
                )
            })?,
        };
        obj.insert("gap".to_string(), clean_number(old_gap + dg));
    }

    if let Some(dl) = lift_delta {
        let old_lift = match obj.get("lift") {
            None | Some(Value::Null) => 0.0,
            Some(v) => v.as_f64().ok_or_else(|| {
                StoreError::invalid_value(
                    &format!("{name}.lift"),
                    "lift must be a number",
                    format!("set {name}.lift <metres>"),
                )
            })?,
        };
        obj.insert("lift".to_string(), clean_number(old_lift + dl));
    }

    Ok(())
}

fn explain_x_hold(
    name: &str,
    obj: &Map<String, Value>,
    group_hold: &GroupCentreHold,
) -> (String, String) {
    if let Some(screen) = obj.get("screen").and_then(Value::as_object)
        && screen.contains_key("x")
    {
        return (
            format!("{name}.screen.x"),
            format!(
                "change screen placement with: rendom scene set {name}.screen.x <percent>; or replace screen with a relation or at"
            ),
        );
    }
    if let Some(inside) = obj.get("inside").and_then(Value::as_object) {
        for edge in ["left", "right"] {
            if inside.contains_key(edge) {
                return (
                    format!("{name}.inside.{edge}"),
                    format!(
                        "change inset with: rendom scene set {name}.inside.{edge} <metres>; or replace inside with left_of/right_of or at"
                    ),
                );
            }
        }
    }
    if let Some(align) = obj.get("align").and_then(Value::as_object) {
        for edge in ["left", "right", "x"] {
            if align.contains_key(edge) {
                return (
                    format!("{name}.align.{edge}"),
                    format!(
                        "remove {name}.align.{edge} and place with left_of/right_of or at"
                    ),
                );
            }
        }
    }
    if let Some(gkey) = &group_hold.centre_x {
        return (
            gkey.clone(),
            format!(
                "remove {gkey} or give '{name}' an explicit left_of/right_of relation or at"
            ),
        );
    }
    for rel in ["front_of", "behind", "on"] {
        if let Some(target) = obj.get(rel).and_then(Value::as_str) {
            return (
                format!("{name}.{rel}"),
                format!(
                    "x is taken from the middle of '{target}' ({name}.{rel}); give '{name}' left_of/right_of or at"
                ),
            );
        }
    }
    (
        format!("{name}.at"),
        format!("give '{name}' a left_of/right_of relation or set {name}.at [x, y, z]"),
    )
}

fn explain_y_hold(
    name: &str,
    obj: &Map<String, Value>,
    group_hold: &GroupCentreHold,
) -> (String, String) {
    if let Some(screen) = obj.get("screen").and_then(Value::as_object)
        && screen.contains_key("y")
    {
        return (
            format!("{name}.screen.y"),
            format!(
                "change screen placement with: rendom scene set {name}.screen.y <percent>; or replace screen with a relation or at"
            ),
        );
    }
    if let Some(inside) = obj.get("inside").and_then(Value::as_object) {
        for edge in ["front", "back"] {
            if inside.contains_key(edge) {
                return (
                    format!("{name}.inside.{edge}"),
                    format!(
                        "change inset with: rendom scene set {name}.inside.{edge} <metres>; or replace inside with front_of/behind or at"
                    ),
                );
            }
        }
    }
    if let Some(align) = obj.get("align").and_then(Value::as_object) {
        for edge in ["front", "back", "y"] {
            if align.contains_key(edge) {
                return (
                    format!("{name}.align.{edge}"),
                    format!(
                        "remove {name}.align.{edge} and place with front_of/behind or at"
                    ),
                );
            }
        }
    }
    if let Some(gkey) = &group_hold.centre_y {
        return (
            gkey.clone(),
            format!(
                "remove {gkey} or give '{name}' an explicit front_of/behind relation or at"
            ),
        );
    }
    for rel in ["left_of", "right_of", "on"] {
        if let Some(target) = obj.get(rel).and_then(Value::as_str) {
            return (
                format!("{name}.{rel}"),
                format!(
                    "y is taken from the middle of '{target}' ({name}.{rel}); give '{name}' front_of/behind or at"
                ),
            );
        }
    }
    (
        format!("{name}.at"),
        format!("give '{name}' a front_of/behind relation or set {name}.at [x, y, z]"),
    )
}

fn explain_z_hold(name: &str, obj: &Map<String, Value>) -> (String, String) {
    if let Some(align) = obj.get("align").and_then(Value::as_object) {
        for edge in ["top", "bottom", "z"] {
            if align.contains_key(edge) {
                return (
                    format!("{name}.align.{edge}"),
                    format!("remove {name}.align.{edge} and place with on or at"),
                );
            }
        }
    }
    if obj.get("at").is_some() {
        return (
            format!("{name}.at"),
            format!("give '{name}' a 3-element at [x, y, z] or set {name}.on <support>"),
        );
    }
    (
        format!("{name}.on"),
        format!("give '{name}' an 'on' support or set {name}.at [x, y, z]"),
    )
}

fn clean_number(val: f64) -> Value {
    let v = if val.abs() < 1e-12 { 0.0 } else { val };
    let rounded = v.round();
    if (v - rounded).abs() < 1e-9
        && rounded >= (i64::MIN as f64)
        && rounded <= (i64::MAX as f64)
    {
        return Value::from(rounded as i64);
    }
    // Strip trailing IEEE-754 representation dust at 1e-9 while keeping exact decimals like 1.5.
    let snapped = (v * 1e9).round() / 1e9;
    let out = if (v - snapped).abs() < 1e-12 {
        snapped
    } else {
        v
    };
    serde_json::Number::from_f64(out)
        .map(Value::Number)
        .unwrap_or_else(|| Value::from(0))
}

// ---------------------------------------------------------------------------
// SWAP
// ---------------------------------------------------------------------------

/// Swap two objects' place keys and simultaneously exchange their names in all
/// placement relations (including between `a` and `b` themselves so no self-reference
/// can ever arise and swapping twice restores the exact original scene).
pub(crate) fn swap_in_scene(scene: &mut Value, a: &str, b: &str) -> Result<(), StoreError> {
    let loc_a = locate_root(scene, a).ok_or_else(|| {
        let near = nearest_names(a, &known_names(scene), 3);
        StoreError::unknown_name(a, &near)
    })?;
    let loc_b = locate_root(scene, b).ok_or_else(|| {
        let near = nearest_names(b, &known_names(scene), 3);
        StoreError::unknown_name(b, &near)
    })?;

    if !matches!(
        loc_a,
        TargetLocation::ArrayItem { coll: "objects", .. }
            | TargetLocation::MapItem { coll: "objects", .. }
    ) {
        return Err(StoreError::invalid_value(
            a,
            &format!("'{a}' is not an object; swap exchanges two objects"),
            "pass two object names to swap",
        ));
    }
    if !matches!(
        loc_b,
        TargetLocation::ArrayItem { coll: "objects", .. }
            | TargetLocation::MapItem { coll: "objects", .. }
    ) {
        return Err(StoreError::invalid_value(
            b,
            &format!("'{b}' is not an object; swap exchanges two objects"),
            "pass two object names to swap",
        ));
    }

    if a == b {
        return Ok(());
    }

    // 1. Extract all place keys from `a` and `b`.
    let place_a = take_place_keys(get_entity_mut(scene, &loc_a).unwrap().as_object_mut().unwrap());
    let place_b = take_place_keys(get_entity_mut(scene, &loc_b).unwrap().as_object_mut().unwrap());

    // 2. Insert `b`'s place keys into `a` and `a`'s place keys into `b`.
    put_place_keys(
        get_entity_mut(scene, &loc_a).unwrap().as_object_mut().unwrap(),
        place_b,
    );
    put_place_keys(
        get_entity_mut(scene, &loc_b).unwrap().as_object_mut().unwrap(),
        place_a,
    );

    // 3. Simultaneously swap references `a <-> b` in placement relations of ALL objects
    //    (including `a` and `b`, which handles one standing beside/on the other without
    //    self-reference and guarantees `swap(swap(S)) == S`) and groups (`centre_x`/`centre_y`).
    if let Some(objs) = scene.get_mut("objects") {
        for_each_entity_mut(objs, |map| {
            swap_object_place_refs(map, a, b);
        });
    }
    if let Some(groups) = scene.get_mut("groups") {
        for_each_entity_mut(groups, |map| {
            for key in ["centre_x", "centre_y"] {
                if let Some(Value::String(s)) = map.get_mut(key) {
                    *s = swap_ref_str(s, a, b);
                }
            }
        });
    }

    Ok(())
}

fn take_place_keys(obj: &mut Map<String, Value>) -> Vec<(String, Value)> {
    let mut taken = Vec::new();
    for key in PLACE_KEYS {
        if let Some(val) = obj.remove(key) {
            taken.push((key.to_string(), val));
        }
    }
    taken
}

fn put_place_keys(obj: &mut Map<String, Value>, keys: Vec<(String, Value)>) {
    for (k, v) in keys {
        obj.insert(k, v);
    }
}

fn swap_object_place_refs(obj: &mut Map<String, Value>, a: &str, b: &str) {
    for rel in SIDE_REL_KEYS {
        if let Some(Value::String(s)) = obj.get_mut(rel) {
            *s = swap_ref_str(s, a, b);
        }
    }
    if let Some(align) = obj.get_mut("align").and_then(Value::as_object_mut) {
        for val in align.values_mut() {
            if let Value::String(s) = val {
                *s = swap_ref_str(s, a, b);
            }
        }
    }
    if let Some(repeat) = obj.get_mut("repeat").and_then(Value::as_object_mut)
        && let Some(Value::String(s)) = repeat.get_mut("around")
    {
        *s = swap_ref_str(s, a, b);
    }
}

fn swap_ref_str(s: &str, a: &str, b: &str) -> String {
    let (root, suffix) = split_member_ref(s);
    let new_root = if root == a {
        b
    } else if root == b {
        a
    } else {
        return s.to_string();
    };
    match suffix {
        Some(suf) => format!("{new_root}{suf}"),
        None => new_root.to_string(),
    }
}

// ---------------------------------------------------------------------------
// RENAME
// ---------------------------------------------------------------------------

/// Rename an object, group, or shot and rewrite every reference to it across the scene.
///
/// The seeds that an object had by its old name are written down, so that its stones stay.
pub(crate) fn rename_in_scene(
    scene: &mut Value,
    old_name: &str,
    new_name: &str,
) -> Result<KeptSeed, StoreError> {
    let Some(loc) = locate_root(scene, old_name) else {
        let near = nearest_names(old_name, &known_names(scene), 3);
        return Err(StoreError::unknown_name(old_name, &near));
    };

    let coll = match &loc {
        TargetLocation::ArrayItem { coll, .. } | TargetLocation::MapItem { coll, .. } => *coll,
        TargetLocation::TopLevel { .. } => {
            let near = nearest_names(old_name, &known_names(scene), 3);
            return Err(StoreError::unknown_name(old_name, &near));
        }
    };

    validate_entity_name(entity_kind_for_collection(coll), new_name)?;

    if old_name == new_name {
        return Ok(KeptSeed::Nothing);
    }

    if locate_root(scene, new_name).is_some() {
        return Err(StoreError::duplicate_name(new_name));
    }

    let mut seed = KeptSeed::Nothing;

    // 1. Update the entity's own name (and write down the old seed if it's an object).
    match &loc {
        TargetLocation::ArrayItem { coll, index } => {
            let item = scene[*coll][*index].as_object_mut().unwrap();
            item.insert("name".to_string(), Value::String(new_name.to_string()));
            if *coll == "objects" {
                seed = preserve_object_seed(item, old_name);
            }
        }
        TargetLocation::MapItem { coll, key } => {
            let map = scene[*coll].as_object_mut().unwrap();
            if let Some(mut item_val) = map.remove(key) {
                if let Some(item) = item_val.as_object_mut() {
                    item.insert("name".to_string(), Value::String(new_name.to_string()));
                    if *coll == "objects" {
                        seed = preserve_object_seed(item, old_name);
                    }
                }
                map.insert(new_name.to_string(), item_val);
            }
        }
        TargetLocation::TopLevel { .. } => unreachable!(),
    }

    // 2. Rewrite every reference across objects, groups, and shots.
    let mut single_map = BTreeMap::new();
    single_map.insert(old_name.to_string(), new_name.to_string());

    if let Some(objs) = scene.get_mut("objects") {
        for_each_entity_mut(objs, |map| {
            rewrite_object_refs_with_map(map, &single_map);
        });
    }
    if let Some(groups) = scene.get_mut("groups") {
        for_each_entity_mut(groups, |map| {
            rewrite_group_refs_with_map(map, &single_map);
        });
    }
    if let Some(shots) = scene.get_mut("shots") {
        for_each_entity_mut(shots, |map| {
            rewrite_shot_refs_with_map(map, &single_map);
        });
    }

    Ok(seed)
}

/// Writes the seeds down that an object had by its old name, where the engine reads them: the
/// `seed` column of its table, for a solid of `build.extra`. Gives the number of the old name if
/// something was written, or why nothing could be although the picture may change.
fn preserve_object_seed(obj: &mut Map<String, Value>, old_name: &str) -> KeptSeed {
    let lost = |why: &str| KeptSeed::Lost(format!("the pattern of '{old_name}' may change: {why}"));
    for key in ["part", "repeat"] {
        if obj.contains_key(key) {
            return lost("its members take their seeds from its name, and there is no place to write them");
        }
    }
    let old_id = object_id_for_name(old_name);
    let kind = obj.get("build").and_then(|b| b.get("kind")).and_then(Value::as_str);
    let (table, solid) = match kind {
        None | Some("solid") => ("extra", true),
        Some("pieces" | "points") => ("table", false),
        Some(_) => return lost("a plane or a field takes its seed from its name, and there is no place to write it"),
    };
    let build = obj.entry("build").or_insert_with(|| json!({"kind": "solid"}));
    let Some(build) = build.as_object_mut() else {
        return KeptSeed::Nothing;
    };
    let columns = build.entry(table).or_insert_with(|| json!({}));
    let Some(columns) = columns.as_object_mut() else {
        return KeptSeed::Nothing;
    };
    if columns.contains_key("seed") {
        return KeptSeed::Nothing;
    }
    if columns.contains_key("file") {
        return lost("if its table file has no column \"seed\", its stones take their seeds from its name");
    }
    let ids: Vec<u32> = match columns.get("id").and_then(|c| c.get("u32")).and_then(Value::as_array) {
        // A solid is one piece with the id 1.
        _ if solid => vec![1],
        Some(ids) => ids.iter().filter_map(Value::as_u64).map(|id| id as u32).collect(),
        None => return KeptSeed::Nothing,
    };
    let seeds: Vec<u32> = ids.iter().map(|id| default_element_seed(old_id, *id)).collect();
    columns.insert("seed".into(), json!({ "u32": seeds }));
    KeptSeed::Written(old_id)
}

/// What became of the seeds of a renamed object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum KeptSeed {
    /// Nothing had to be done: it has seeds of its own, or needs none.
    Nothing,
    /// Written down; the number of the old name, from which they come.
    Written(u32),
    /// They could not be written, and why.
    Lost(String),
}

/// Rewrite every reference to `old_name` inside a stored [`Variant`] (both path keys and values).
/// Returns `true` if the variant was modified.
pub(crate) fn rename_in_variant(variant: &mut Variant, old_name: &str, new_name: &str) -> bool {
    let mut map = BTreeMap::new();
    map.insert(old_name.to_string(), new_name.to_string());
    let mut changed = false;

    for diff in &mut variant.differs {
        let new_what = rewrite_variant_path(&diff.what, old_name, new_name);
        if new_what != diff.what {
            diff.what = new_what;
            changed = true;
        }
        let new_from = rewrite_variant_field_value(&diff.what, &diff.from, &map);
        if new_from != diff.from {
            diff.from = new_from;
            changed = true;
        }
        let new_to = rewrite_variant_field_value(&diff.what, &diff.to, &map);
        if new_to != diff.to {
            diff.to = new_to;
            changed = true;
        }
    }
    changed
}

fn rewrite_variant_path(path: &str, old_name: &str, new_name: &str) -> String {
    let mut segs: Vec<String> = path.split('.').map(str::to_string).collect();
    if segs.is_empty() {
        return path.to_string();
    }
    if segs[0] == old_name {
        segs[0] = new_name.to_string();
    }
    // `<shot>.camera.want.<entity>[...]`
    if segs.len() >= 4 && segs[1] == "camera" && segs[2] == "want" {
        let (root, suffix) = split_member_ref(&segs[3]);
        if root == old_name {
            segs[3] = match suffix {
                Some(suf) => format!("{new_name}{suf}"),
                None => new_name.to_string(),
            };
        }
    }
    // `<shot>.show.<entity>[...]`
    if segs.len() >= 3 && segs[1] == "show" {
        let (root, suffix) = split_member_ref(&segs[2]);
        if root == old_name {
            segs[2] = match suffix {
                Some(suf) => format!("{new_name}{suf}"),
                None => new_name.to_string(),
            };
        }
    }
    segs.join(".")
}

fn rewrite_variant_field_value(
    what: &str,
    val: &Value,
    map: &BTreeMap<String, String>,
) -> Value {
    let segs: Vec<&str> = what.split('.').collect();
    let field = segs.get(1).copied().unwrap_or("");
    match field {
        "on" | "left_of" | "right_of" | "front_of" | "behind" | "centre_x" | "centre_y" => {
            rewrite_ref_value_with_map(val, map)
        }
        "align" => {
            if segs.len() >= 3 {
                rewrite_ref_value_with_map(val, map)
            } else if let Some(obj) = val.as_object() {
                let mut out = Map::new();
                for (k, v) in obj {
                    out.insert(k.clone(), rewrite_ref_value_with_map(v, map));
                }
                Value::Object(out)
            } else {
                val.clone()
            }
        }
        "repeat" => {
            if segs.get(2) == Some(&"around") {
                rewrite_ref_value_with_map(val, map)
            } else if let Some(obj) = val.as_object() {
                let mut out = obj.clone();
                if let Some(a) = out.get("around") {
                    let r = rewrite_ref_value_with_map(a, map);
                    out.insert("around".to_string(), r);
                }
                Value::Object(out)
            } else {
                val.clone()
            }
        }
        "size" => {
            if let Some(arr) = val.as_array() {
                let out = arr
                    .iter()
                    .map(|el| match el.as_str() {
                        Some(expr) => Value::String(rewrite_size_expr(expr, map)),
                        None => el.clone(),
                    })
                    .collect();
                Value::Array(out)
            } else {
                val.clone()
            }
        }
        "members" => {
            if let Some(arr) = val.as_array() {
                let out = arr
                    .iter()
                    .map(|el| rewrite_ref_value_with_map(el, map))
                    .collect();
                Value::Array(out)
            } else {
                val.clone()
            }
        }
        "camera" => {
            let mut cloned = val.clone();
            if segs.get(2) == Some(&"want") && segs.len() == 3 {
                if let Some(want_map) = cloned.as_object_mut() {
                    rekey_map_with_map(want_map, map);
                }
            } else {
                rewrite_camera_value(&mut cloned, map);
            }
            cloned
        }
        "show" if segs.len() == 2 => {
            let mut cloned = val.clone();
            if let Some(show_map) = cloned.as_object_mut() {
                rekey_map_with_map(show_map, map);
            }
            cloned
        }
        _ => val.clone(),
    }
}

// ---------------------------------------------------------------------------
// SCALE
// ---------------------------------------------------------------------------

/// Multiply written numeric `size` values of an object (or all member objects of a group)
/// once by `factor`. No factor stays in the scene text.
pub(crate) fn scale_in_scene(
    scene: &mut Value,
    name: &str,
    factor: f64,
) -> Result<(), StoreError> {
    if !factor.is_finite() || factor <= 0.0 {
        return Err(StoreError::invalid_value(
            "factor",
            "scale factor must be a positive finite number",
            "pass a positive factor such as: rendom scene scale castle 1.25",
        ));
    }
    let Some(loc) = locate_root(scene, name) else {
        let near = nearest_names(name, &known_names(scene), 3);
        return Err(StoreError::unknown_name(name, &near));
    };

    match loc {
        TargetLocation::ArrayItem { coll: "objects", .. }
        | TargetLocation::MapItem { coll: "objects", .. } => {
            let obj = get_entity_mut(scene, &loc)
                .and_then(Value::as_object_mut)
                .unwrap();
            scale_object_size(obj, factor);
            Ok(())
        }
        TargetLocation::ArrayItem { coll: "groups", .. }
        | TargetLocation::MapItem { coll: "groups", .. } => {
            let members = expand_group_members(scene, name);
            if let Some(objs) = scene.get_mut("objects") {
                for_each_entity_mut(objs, |map| {
                    if let Some(n) = map.get("name").and_then(Value::as_str)
                        && members.contains(n)
                    {
                        scale_object_size(map, factor);
                    }
                });
            }
            Ok(())
        }
        _ => Err(StoreError::invalid_value(
            name,
            &format!("'{name}' is not an object or group and cannot be scaled"),
            "pass an object or group name to scale",
        )),
    }
}

fn scale_object_size(obj: &mut Map<String, Value>, factor: f64) {
    if let Some(arr) = obj.get_mut("size").and_then(Value::as_array_mut) {
        for dim in arr.iter_mut() {
            if let Some(num) = dim.as_f64() {
                *dim = clean_number(num * factor);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Shared reference-rewriting helpers
// ---------------------------------------------------------------------------

fn rewrite_object_refs_with_map(obj: &mut Map<String, Value>, map: &BTreeMap<String, String>) {
    for rel in SIDE_REL_KEYS {
        if let Some(Value::String(s)) = obj.get_mut(rel) {
            *s = rewrite_ref_str(s, map);
        }
    }
    if let Some(align) = obj.get_mut("align").and_then(Value::as_object_mut) {
        for val in align.values_mut() {
            if let Value::String(s) = val {
                *s = rewrite_ref_str(s, map);
            }
        }
    }
    if let Some(size) = obj.get_mut("size").and_then(Value::as_array_mut) {
        for dim in size.iter_mut() {
            if let Value::String(expr) = dim {
                *expr = rewrite_size_expr(expr, map);
            }
        }
    }
    if let Some(repeat) = obj.get_mut("repeat").and_then(Value::as_object_mut)
        && let Some(Value::String(s)) = repeat.get_mut("around")
    {
        *s = rewrite_ref_str(s, map);
    }
}

fn rewrite_group_refs_with_map(grp: &mut Map<String, Value>, map: &BTreeMap<String, String>) {
    if let Some(members) = grp.get_mut("members").and_then(Value::as_array_mut) {
        for m in members.iter_mut() {
            if let Value::String(s) = m {
                *s = rewrite_ref_str(s, map);
            }
        }
    }
    for key in ["centre_x", "centre_y"] {
        if let Some(Value::String(s)) = grp.get_mut(key) {
            *s = rewrite_ref_str(s, map);
        }
    }
}

fn rewrite_shot_refs_with_map(shot: &mut Map<String, Value>, map: &BTreeMap<String, String>) {
    if let Some(cam) = shot.get_mut("camera") {
        rewrite_camera_value(cam, map);
    }
    if let Some(show) = shot.get_mut("show").and_then(Value::as_object_mut) {
        rekey_map_with_map(show, map);
    }
}

fn rewrite_camera_value(cam: &mut Value, map: &BTreeMap<String, String>) {
    match cam {
        Value::Object(obj) => {
            if let Some(want) = obj.get_mut("want").and_then(Value::as_object_mut) {
                rekey_map_with_map(want, map);
            }
        }
        Value::Array(keyframes) => {
            for kf in keyframes {
                rewrite_camera_value(kf, map);
            }
        }
        _ => {}
    }
}

fn rekey_map_with_map(target: &mut Map<String, Value>, map: &BTreeMap<String, String>) {
    let entries: Vec<(String, Value)> = target
        .iter()
        .map(|(k, v)| (rewrite_ref_str(k, map), v.clone()))
        .collect();
    target.clear();
    for (k, v) in entries {
        target.insert(k, v);
    }
}

fn rewrite_ref_value_with_map(val: &Value, map: &BTreeMap<String, String>) -> Value {
    match val {
        Value::String(s) => Value::String(rewrite_ref_str(s, map)),
        _ => val.clone(),
    }
}

fn rewrite_ref_str(s: &str, map: &BTreeMap<String, String>) -> String {
    let (root, suffix) = split_member_ref(s);
    if let Some(mapped) = map.get(root) {
        match suffix {
            Some(suf) => format!("{mapped}{suf}"),
            None => mapped.clone(),
        }
    } else {
        s.to_string()
    }
}

fn rewrite_size_expr(expr: &str, map: &BTreeMap<String, String>) -> String {
    if let Some((base, rest)) = parse_size_expr(expr) {
        let (root, suffix) = split_member_ref(base);
        if let Some(mapped) = map.get(root) {
            return match suffix {
                Some(suf) => format!("{mapped}{suf}{rest}"),
                None => format!("{mapped}{rest}"),
            };
        }
    }
    expr.to_string()
}

fn for_each_entity_mut(coll: &mut Value, mut f: impl FnMut(&mut Map<String, Value>)) {
    match coll {
        Value::Array(arr) => {
            for item in arr.iter_mut() {
                if let Some(map) = item.as_object_mut() {
                    f(map);
                }
            }
        }
        Value::Object(map) => {
            for item in map.values_mut() {
                if let Some(obj) = item.as_object_mut() {
                    f(obj);
                }
            }
        }
        _ => {}
    }
}
