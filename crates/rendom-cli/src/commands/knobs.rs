//! Unified knob metadata, resolution (`<thing>.<knob>`), and low/default/high value selection
//! across materials, lights, picture styles, operators, and parts.

use crate::load::unfold_presets;
use crate::table::edit_distance;
use rendom_core::{Error, Failure, Knob, Range, Setting};
use rendom_look::{KINDS as LOOK_KINDS, knobs as look_knobs_builtin, styles::STYLES};
use rendom_motion::evaluate::engine_operators;
use rendom_parts::read_parts;
use serde_json::{Map, Value, json};
use std::borrow::Cow;

/// Returns every knob of a built-in look kind (`material.*`, `light.*`, `air.*`, `picture.*`) as
/// real [`Knob`] records directly from `rendom-look`, with primary (`!fine`) knobs first.
pub fn look_knobs(kind_name: &str) -> Vec<Knob> {
    look_knobs_builtin(kind_name)
}

/// Where a resolved knob lives inside the written scene JSON.
#[derive(Debug, Clone)]
pub enum KnobTarget {
    /// `looks.<look_name>.values.<knob_name>` (unfolding preset if present).
    Look { look_name: String },
    /// `film.picture_values.<knob_name>` for a built-in `film.picture` style.
    PictureStyle,
    /// `objects[object_idx].with.<knob_name>` for an object using a part.
    PartObject { object_name: String },
    /// `parts.<part_name>.with.<knob_name>.default` (and overrides on its users).
    PartDef { part_name: String },
    /// `objects[object_idx].build.operators[node_idx].set.<knob_name>`.
    OperatorNode {
        object_name: String,
        node_name: String,
    },
}

/// A resolved knob in a scene, ready to generate low/default/high scene variants in memory.
#[derive(Debug, Clone)]
pub struct ResolvedKnob {
    /// Display target (e.g. `"slate"`, `"west_tower"`, `"flying_box.fly"`).
    pub target_label: String,
    /// CLI path for `rendom scene set` next step (e.g. `"looks.slate.values.wet"`).
    pub set_path: String,
    pub target: KnobTarget,
    pub knob: Knob,
    /// Current value in the scene if explicitly set (or from preset).
    pub current: Option<Setting>,
}

/// Resolves one or more targets from `<spec>` — supporting single targets (`slate_wall.soaked`),
/// comma-separated targets (`slate_wall,slate_roof.soaked`), wildcards (`slate_*.soaked`,
/// `looks.slate_*.values.soaked`), and group names (`tower_stones.soaked`).
pub fn resolve_knobs(scene: &Value, spec: &str) -> Result<Vec<ResolvedKnob>, Error> {
    let spec = spec.trim();
    let Some((raw_left, raw_knob)) = spec.rsplit_once('.') else {
        return Err(Error::new(
            Failure::Usage,
            "knob.unknown",
            format!("\"{spec}\" must have the form <thing>.<knob>"),
            "write e.g. `slate.soaked`, `slate_wall,slate_roof.soaked`, `slate_*.soaked`, or `west_tower.roof`",
        ));
    };
    let knob_name = raw_knob.trim();
    let mut left = raw_left.trim();
    if let Some(stripped) = left.strip_suffix(".values") {
        left = stripped;
    }

    let mut expanded = scene.clone();
    unfold_presets(&mut expanded)?;

    let explicit_look = left.strip_prefix("looks.");
    let target_expr = explicit_look.unwrap_or(left);

    // Multi-target expansion: comma list, wildcard `*`, or group name referencing member looks.
    let multi_names = expand_target_names(&expanded, target_expr, explicit_look.is_some())?;
    if let Some(names) = multi_names {
        let mut out = Vec::with_capacity(names.len());
        for name in names {
            let sub_spec = if explicit_look.is_some() {
                format!("looks.{name}.{knob_name}")
            } else {
                format!("{name}.{knob_name}")
            };
            out.push(resolve_knob(scene, &sub_spec)?);
        }
        return Ok(out);
    }

    Ok(vec![resolve_knob(scene, spec)?])
}

/// Expands comma-separated names, wildcard globs (`slate_*`), or group names (`tower_stones`)
/// into concrete target names. Returns `Ok(None)` when `expr` is a plain single target.
fn expand_target_names(
    expanded: &Value,
    expr: &str,
    looks_only: bool,
) -> Result<Option<Vec<String>>, Error> {
    let look_keys: Vec<String> = expanded
        .get("looks")
        .and_then(Value::as_object)
        .map(|m| m.keys().cloned().collect())
        .unwrap_or_default();

    let has_multi_syntax = expr.contains(',') || expr.contains('*');
    if !has_multi_syntax {
        // Check if `expr` is a group name (and not a direct look, object, or part name).
        let is_look = look_keys.iter().any(|k| k == expr);
        let is_object = find_object(expanded, expr).is_some();
        let is_part = expanded
            .get("parts")
            .and_then(Value::as_object)
            .is_some_and(|p| p.contains_key(expr));
        if !looks_only && !is_look && !is_object && !is_part {
            if let Some(looks) = group_member_looks(expanded, expr)
                && !looks.is_empty()
            {
                return Ok(Some(looks));
            }
        }
        return Ok(None);
    }

    let mut matched: Vec<String> = Vec::new();
    for raw_piece in expr.split(',') {
        let piece = raw_piece.trim();
        if piece.is_empty() {
            continue;
        }
        if piece.contains('*') {
            let mut hits: Vec<String> = look_keys
                .iter()
                .filter(|k| glob_matches(piece, k))
                .cloned()
                .collect();
            if hits.is_empty() && !looks_only {
                if let Some(objs) = expanded.get("objects").and_then(Value::as_array) {
                    for obj in objs {
                        if let Some(n) = obj.get("name").and_then(Value::as_str)
                            && glob_matches(piece, n)
                        {
                            hits.push(n.to_owned());
                        }
                    }
                }
            }
            if hits.is_empty() {
                return Err(unknown_target(expanded, expanded, piece));
            }
            for h in hits {
                if !matched.contains(&h) {
                    matched.push(h);
                }
            }
        } else if !looks_only
            && !look_keys.iter().any(|k| k == piece)
            && find_object(expanded, piece).is_none()
            && let Some(looks) = group_member_looks(expanded, piece)
            && !looks.is_empty()
        {
            for l in looks {
                if !matched.contains(&l) {
                    matched.push(l);
                }
            }
        } else if !matched.iter().any(|m| m == piece) {
            matched.push(piece.to_owned());
        }
    }
    if matched.is_empty() {
        return Err(unknown_target(expanded, expanded, expr));
    }
    Ok(Some(matched))
}

/// Returns the distinct look names used by member objects of group `group_name`.
fn group_member_looks(scene: &Value, group_name: &str) -> Option<Vec<String>> {
    let groups = scene.get("groups")?.as_array()?;
    let group = groups
        .iter()
        .find(|g| g.get("name").and_then(Value::as_str) == Some(group_name))?;
    let members = group.get("members")?.as_array()?;
    let mut looks = Vec::new();
    for m in members {
        let Some(obj_name) = m.as_str() else { continue };
        if let Some(obj) = find_object(scene, obj_name)
            && let Some(look_name) = obj.get("look").and_then(Value::as_str)
            && !looks.iter().any(|l| l == look_name)
        {
            looks.push(look_name.to_owned());
        }
    }
    Some(looks)
}

/// Simple `*` wildcard matcher (case-sensitive, matching ASCII/UTF-8 names).
fn glob_matches(pattern: &str, text: &str) -> bool {
    let parts: Vec<&str> = pattern.split('*').collect();
    if parts.len() == 1 {
        return pattern == text;
    }
    let mut rest = text;
    if !parts[0].is_empty() {
        let Some(after) = rest.strip_prefix(parts[0]) else {
            return false;
        };
        rest = after;
    }
    let last = *parts.last().unwrap();
    if !last.is_empty() {
        let Some(before) = rest.strip_suffix(last) else {
            return false;
        };
        rest = before;
    }
    for middle in &parts[1..parts.len() - 1] {
        if middle.is_empty() {
            continue;
        }
        let Some(idx) = rest.find(middle) else {
            return false;
        };
        rest = &rest[idx + middle.len()..];
    }
    true
}

/// Applies `setting` to every resolved target in one cloned in-memory scene JSON value.
pub fn apply_all_in_memory(scene: &Value, resolved: &[ResolvedKnob], setting: &Setting) -> Value {
    let mut out = scene.clone();
    for r in resolved {
        out = apply_in_memory(&out, r, setting);
    }
    out
}

/// Expands shorthand and multi-look set paths into canonical `looks.<name>.values.<knob>` paths
/// so `slate_wall.wet_from`, `slate_wall,slate_roof.soaked`, `slate_*.soaked`,
/// `looks.slate_*.values.soaked`, and `tower_stones.soaked` all work identically in `scene set`,
/// `scene apply`, and `variant new --set`. All other paths pass through unchanged.
pub fn expand_set_path(scene: &Value, raw_path: &str) -> Result<Vec<String>, Error> {
    let path = raw_path.trim();
    // 1. Canonical look paths with wildcard or comma list: `looks.<pattern>.values.<knob>` or `looks.<pattern>.<field>`
    if let Some(rest) = path.strip_prefix("looks.") {
        if let Some((look_expr, tail)) = rest.split_once('.')
            && (look_expr.contains('*') || look_expr.contains(','))
        {
            let names = expand_target_names(scene, look_expr, true)?
                .unwrap_or_else(|| vec![look_expr.to_owned()]);
            return Ok(names
                .into_iter()
                .map(|n| format!("looks.{n}.{tail}"))
                .collect());
        }
        return Ok(vec![path.to_owned()]);
    }

    // 2. Shorthand `<look_or_pattern_or_group>.<knob>` (two dot-separated segments)
    let segments: Vec<&str> = path.split('.').collect();
    if segments.len() == 2 {
        let left = segments[0];
        let key = segments[1];
        let reserved = [
            "looks", "objects", "groups", "parts", "shots", "tracks", "film", "frame", "seed",
            "speed", "name", "schema",
        ];
        if reserved.contains(&left) {
            return Ok(vec![path.to_owned()]);
        }
        let structural_look_key = matches!(key, "kind" | "preset" | "surface" | "values" | "lights" | "behind");
        let object_field = matches!(
            key,
            "name"
                | "class"
                | "size"
                | "size_reason"
                | "at"
                | "yaw"
                | "look"
                | "casts"
                | "seen"
                | "build"
                | "on"
                | "in"
                | "above"
                | "below"
                | "left_of"
                | "right_of"
                | "front_of"
                | "gap"
                | "into"
                | "hangs"
                | "screen"
                | "part"
                | "with"
                | "repeat"
        );

        // Exact look name shorthand: `slate_wall.wet_from` -> `looks.slate_wall.values.wet_from`.
        // Do not hijack object fields (e.g. `slate.casts`) when an object shares the look's name.
        if !(object_field && find_object(scene, left).is_some())
            && scene
                .get("looks")
                .and_then(Value::as_object)
                .is_some_and(|looks| looks.contains_key(left))
        {
            let full = if structural_look_key {
                format!("looks.{left}.{key}")
            } else {
                format!("looks.{left}.values.{key}")
            };
            return Ok(vec![full]);
        }

        // Wildcard or comma list of looks (e.g. `slate_*.soaked`, `slate_wall,slate_roof.soaked`)
        if left.contains('*') || left.contains(',') {
            let names = expand_target_names(scene, left, true)?
                .unwrap_or_else(|| vec![left.to_owned()]);
            return Ok(names
                .into_iter()
                .map(|n| {
                    if structural_look_key {
                        format!("looks.{n}.{key}")
                    } else {
                        format!("looks.{n}.values.{key}")
                    }
                })
                .collect());
        }

        // Group shorthand when `left` is a group and `key` is a knob of its member looks
        // (and not a group field like `members` or `scale`!).
        if !matches!(key, "members" | "scale" | "name")
            && find_object(scene, left).is_none()
            && let Some(member_looks) = group_member_looks(scene, left)
            && !member_looks.is_empty()
        {
            let mut expanded = scene.clone();
            let _ = unfold_presets(&mut expanded);
            let all_have_knob = member_looks.iter().all(|ln| {
                expanded
                    .pointer(&format!("/looks/{ln}/kind"))
                    .and_then(Value::as_str)
                    .is_some_and(|kind| look_knobs(kind).iter().any(|k| k.name == key))
            });
            if all_have_knob {
                return Ok(member_looks
                    .into_iter()
                    .map(|n| format!("looks.{n}.values.{key}"))
                    .collect());
            }
        }
    }

    Ok(vec![path.to_owned()])
}

/// Computes the effective knob values in force for `look_name`, including defaults (marked with
/// `"default": true`), preset values, and the effect of `soaked` on stone materials.
pub fn effective_look_values(scene: &Value, look_name: &str) -> Option<(String, Value)> {
    let raw_look = scene.get("looks")?.get(look_name)?;
    let preset_name = raw_look.get("preset").and_then(Value::as_str);
    let mut expanded = scene.clone();
    let _ = unfold_presets(&mut expanded);
    let exp_look = expanded.get("looks")?.get(look_name)?;
    let kind = exp_look.get("kind").and_then(Value::as_str)?.to_owned();
    let knobs = look_knobs(&kind);
    if knobs.is_empty() {
        return Some((kind, Value::Object(Map::new())));
    }

    let raw_values = raw_look.get("values").and_then(Value::as_object);
    let exp_values = exp_look.get("values").and_then(Value::as_object);

    // If `soaked` is active on material.slate or material.rock, compute the resulting Stone struct
    // so every affected fine knob reflects the exact value in force on the GPU!
    let soaked_amount = exp_values
        .and_then(|m| m.get("soaked"))
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .filter(|v| *v > 0.0);
    let soaked_stone = soaked_amount.and_then(|amt| {
        let col = match kind.as_str() {
            "material.slate" => 0,
            "material.rock" => 2,
            _ => return None,
        };
        let mut look_defaults = rendom_shading::Look::default();
        let stone = if col == 0 {
            &mut look_defaults.slate
        } else {
            &mut look_defaults.rock
        };
        rendom_shading::params::apply_soaked(stone, col, amt).ok()?;
        Some(*stone)
    });

    let mut out = Map::new();
    for knob in &knobs {
        let kname = knob.name.as_ref();
        let default_json = knob
            .default
            .as_ref()
            .map(setting_to_json)
            .unwrap_or(Value::Null);
        let written_override = raw_values
            .and_then(|m| m.get(kname))
            .or_else(|| {
                if preset_name.is_some()
                    && !matches!(kname, "preset" | "kind" | "values" | "surface" | "lights" | "behind")
                {
                    raw_look.get(kname)
                } else {
                    None
                }
            });
        let preset_override = if written_override.is_none() {
            exp_values.and_then(|m| m.get(kname))
        } else {
            None
        };

        let (val, is_default, source) = if let Some(v) = written_override {
            (v.clone(), false, "written")
        } else if let Some(v) = preset_override {
            (v.clone(), false, "preset")
        } else if let Some(stone) = &soaked_stone
            && let Some(sv) = stone_soaked_field_json(stone, kname)
            && sv != default_json
        {
            (sv, false, "soaked")
        } else {
            (default_json, true, "default")
        };

        let mut entry = Map::new();
        entry.insert("value".into(), val);
        entry.insert("default".into(), Value::Bool(is_default));
        if !is_default {
            entry.insert("from".into(), Value::String(source.into()));
        }
        out.insert(kname.to_owned(), Value::Object(entry));
    }

    Some((kind, Value::Object(out)))
}

fn stone_soaked_field_json(stone: &rendom_shading::Stone, field: &str) -> Option<Value> {
    let v = match field {
        "wet" => stone.wet,
        "wet_from" => stone.wet_from,
        "wet_to" => stone.wet_to,
        "wet_patches" => stone.wet_patches,
        "wet_size" => stone.wet_size,
        "wet_roughness" => stone.wet_roughness,
        "wet_dark" => stone.wet_dark,
        "wet_flat" => stone.wet_flat,
        "roughness" => stone.roughness,
        "chalk" => stone.chalk,
        "mirror" => stone.mirror,
        _ => return None,
    };
    Some(setting_to_json(&Setting::Number(v)))
}

/// Resolves `<thing>.<knob>` (or `looks.<thing>.<knob>`, `<object>.<node>.<knob>`,
/// `parts.<part>.<knob>`, `picture.<knob>`) against the written scene JSON.
pub fn resolve_knob(scene: &Value, spec: &str) -> Result<ResolvedKnob, Error> {
    let spec = spec.trim();
    let Some((raw_left, raw_knob)) = spec.rsplit_once('.') else {
        return Err(Error::new(
            Failure::Usage,
            "knob.unknown",
            format!("\"{spec}\" must have the form <thing>.<knob>"),
            "write e.g. `slate.wet`, `west_tower.roof`, or `flying_box.power`",
        ));
    };
    let knob_name = raw_knob.trim();
    let mut left = raw_left.trim();
    if let Some(stripped) = left.strip_suffix(".values") {
        left = stripped;
    }

    // Prepare a preset-unfolded copy so we know the kind and effective current values of looks.
    let mut expanded = scene.clone();
    unfold_presets(&mut expanded)?;

    // 1. Explicit `looks.<name>.<knob>` or direct `<look_name>.<knob>`
    let explicit_look = left.strip_prefix("looks.");
    let look_candidate = explicit_look.unwrap_or(left);
    if let Some(look_obj) = expanded
        .get("looks")
        .and_then(Value::as_object)
        .and_then(|looks| looks.get(look_candidate))
    {
        let kind = look_obj
            .get("kind")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let knobs = look_knobs(kind);
        if knobs.is_empty() {
            return Err(Error::new(
                Failure::Refused,
                "knob.unsupported",
                format!("look \"{look_candidate}\" ({kind}) has no built-in knobs"),
                "use a built-in material, light, sky, moon, fog, or finish look",
            ));
        }
        let knob = find_knob_or_nearest(&knobs, knob_name, look_candidate)?;
        let current = look_obj
            .get("values")
            .and_then(|v| v.get(knob_name))
            .and_then(|v| value_to_setting(v, &knob));
        return Ok(ResolvedKnob {
            target_label: look_candidate.to_owned(),
            set_path: format!("looks.{look_candidate}.values.{knob_name}"),
            target: KnobTarget::Look {
                look_name: look_candidate.to_owned(),
            },
            knob,
            current,
        });
    }
    if explicit_look.is_some() {
        return Err(unknown_target(scene, &expanded, look_candidate));
    }

    // 2. `picture.<knob>` for `film.picture` styles
    if left == "picture" || left == "film.picture" {
        if let Some(style_name) = scene.pointer("/film/picture").and_then(Value::as_str)
            && let Some(style) = STYLES.iter().find(|s| s.name == style_name)
        {
            let mut knobs: Vec<Knob> = style.knobs.to_vec();
            for k in &mut knobs {
                if let Some(d) = style.default_of(k) {
                    k.default = Some(d);
                }
            }
            let knob = find_knob_or_nearest(&knobs, knob_name, style_name)?;
            let current = scene
                .pointer(&format!("/film/picture_values/{knob_name}"))
                .and_then(|v| value_to_setting(v, &knob));
            return Ok(ResolvedKnob {
                target_label: format!("picture ({style_name})"),
                set_path: format!("film.picture_values.{knob_name}"),
                target: KnobTarget::PictureStyle,
                knob,
                current,
            });
        }
    }

    // 3. Explicit `parts.<part>.<knob>`
    if let Some(part_name) = left.strip_prefix("parts.") {
        let parts = read_parts(&expanded)?;
        if let Some(part) = parts.get(part_name) {
            let knob = find_knob_or_nearest(&part.knobs, knob_name, part_name)?;
            return Ok(ResolvedKnob {
                target_label: format!("parts.{part_name}"),
                set_path: format!("parts.{part_name}.with.{knob_name}.default"),
                target: KnobTarget::PartDef {
                    part_name: part_name.to_owned(),
                },
                knob,
                current: None,
            });
        }
        return Err(unknown_target(scene, &expanded, part_name));
    }

    // 4. `<object>.<node>.<knob>` (explicit operator node on an object)
    if let Some((obj_name, node_name)) = left.split_once('.')
        && let Some(obj) = find_object(scene, obj_name)
    {
        if let Some(resolved) = resolve_operator_on_object(obj, obj_name, Some(node_name), knob_name)?
        {
            return Ok(resolved);
        }
    }

    // 5. `<object>.<knob>`: check part knob -> operator knob -> object's look knob
    if let Some(obj) = find_object(scene, left) {
        // 5a. Part knob on this object (`with.<knob>`)
        if let Some(part_name) = obj.get("part").and_then(Value::as_str) {
            let parts = read_parts(&expanded)?;
            if let Some(part) = parts.get(part_name) {
                if let Some(knob) = part.knobs.iter().find(|k| k.name == knob_name).cloned() {
                    let current = obj
                        .get("with")
                        .and_then(|w| w.get(knob_name))
                        .and_then(|v| value_to_setting(v, &knob));
                    return Ok(ResolvedKnob {
                        target_label: left.to_owned(),
                        set_path: format!("{left}.with.{knob_name}"),
                        target: KnobTarget::PartObject {
                            object_name: left.to_owned(),
                        },
                        knob,
                        current,
                    });
                }
            }
        }

        // 5b. Operator knob on this object's operators
        if let Some(resolved) = resolve_operator_on_object(obj, left, None, knob_name)? {
            return Ok(resolved);
        }

        // 5c. Look knob on this object's material
        if let Some(look_name) = obj.get("look").and_then(Value::as_str)
            && let Some(look_obj) = expanded
                .get("looks")
                .and_then(Value::as_object)
                .and_then(|looks| looks.get(look_name))
        {
            let kind = look_obj
                .get("kind")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let knobs = look_knobs(kind);
            if let Some(knob) = knobs.iter().find(|k| k.name == knob_name).cloned() {
                let current = look_obj
                    .get("values")
                    .and_then(|v| v.get(knob_name))
                    .and_then(|v| value_to_setting(v, &knob));
                return Ok(ResolvedKnob {
                    target_label: look_name.to_owned(),
                    set_path: format!("looks.{look_name}.values.{knob_name}"),
                    target: KnobTarget::Look {
                        look_name: look_name.to_owned(),
                    },
                    knob,
                    current,
                });
            }
        }

        // Object exists, collect all knobs it could refer to and give nearest suggestion!
        let mut candidates = Vec::new();
        if let Some(part_name) = obj.get("part").and_then(Value::as_str)
            && let Ok(parts) = read_parts(&expanded)
            && let Some(part) = parts.get(part_name)
        {
            candidates.extend(part.knobs.iter().cloned());
        }
        candidates.extend(operator_knobs_of_object(obj));
        if let Some(look_name) = obj.get("look").and_then(Value::as_str)
            && let Some(kind) = expanded
                .pointer(&format!("/looks/{look_name}/kind"))
                .and_then(Value::as_str)
        {
            candidates.extend(look_knobs(kind));
        }
        if !candidates.is_empty() {
            return Err(find_knob_or_nearest(&candidates, knob_name, left).unwrap_err());
        }
    }

    // 6. `<part_name>.<knob>` directly matching a part definition
    let parts = read_parts(&expanded)?;
    if let Some(part) = parts.get(left) {
        let knob = find_knob_or_nearest(&part.knobs, knob_name, left)?;
        return Ok(ResolvedKnob {
            target_label: format!("parts.{left}"),
            set_path: format!("parts.{left}.with.{knob_name}.default"),
            target: KnobTarget::PartDef {
                part_name: left.to_owned(),
            },
            knob,
            current: None,
        });
    }

    // 7. Unique operator node name across the scene (`<node>.<knob>`)
    if let Some(objects) = scene.get("objects").and_then(Value::as_array) {
        for obj in objects {
            let Some(obj_name) = obj.get("name").and_then(Value::as_str) else {
                continue;
            };
            if let Some(resolved) =
                resolve_operator_on_object(obj, obj_name, Some(left), knob_name)?
            {
                return Ok(resolved);
            }
        }
    }

    Err(unknown_target(scene, &expanded, left))
}

fn find_object<'a>(scene: &'a Value, name: &str) -> Option<&'a Value> {
    scene
        .get("objects")
        .and_then(Value::as_array)?
        .iter()
        .find(|o| o.get("name").and_then(Value::as_str) == Some(name))
}

fn operator_knobs_of_object(obj: &Value) -> Vec<Knob> {
    let ops = engine_operators();
    let mut out = Vec::new();
    let Some(nodes) = obj
        .pointer("/build/operators")
        .or_else(|| obj.pointer("/motion/operators"))
        .and_then(Value::as_array)
    else {
        return out;
    };
    for node in nodes {
        let Some(op_name) = node.get("operator").and_then(Value::as_str) else {
            continue;
        };
        if let Some(op) = ops.iter().find(|o| o.name.as_str() == op_name) {
            out.extend(op.knobs.iter().cloned());
        }
    }
    out
}

fn resolve_operator_on_object(
    obj: &Value,
    obj_name: &str,
    want_node: Option<&str>,
    knob_name: &str,
) -> Result<Option<ResolvedKnob>, Error> {
    let ops = engine_operators();
    let (nodes, path_prefix) = if let Some(nodes) = obj.pointer("/build/operators").and_then(Value::as_array) {
        (nodes, "build.operators")
    } else if let Some(nodes) = obj.pointer("/motion/operators").and_then(Value::as_array) {
        (nodes, "motion.operators")
    } else {
        return Ok(None);
    };
    for node in nodes {
        let Some(node_name) = node.get("name").and_then(Value::as_str) else {
            continue;
        };
        if let Some(want) = want_node
            && want != node_name
        {
            continue;
        }
        let Some(op_name) = node.get("operator").and_then(Value::as_str) else {
            continue;
        };
        let Some(op) = ops.iter().find(|o| o.name.as_str() == op_name) else {
            continue;
        };
        if let Some(knob) = op.knobs.iter().find(|k| k.name == knob_name).cloned() {
            let current = node
                .get("set")
                .and_then(|s| s.get(knob_name))
                .and_then(|v| value_to_setting(v, &knob));
            return Ok(Some(ResolvedKnob {
                target_label: format!("{obj_name}.{node_name}"),
                set_path: format!("{obj_name}.{path_prefix}.{node_name}.set.{knob_name}"),
                target: KnobTarget::OperatorNode {
                    object_name: obj_name.to_owned(),
                    node_name: node_name.to_owned(),
                },
                knob,
                current,
            }));
        }
        if want_node.is_some() {
            return Err(find_knob_or_nearest(&op.knobs, knob_name, &format!("{obj_name}.{node_name}")).unwrap_err());
        }
    }
    Ok(None)
}

fn find_knob_or_nearest(knobs: &[Knob], asked: &str, owner: &str) -> Result<Knob, Error> {
    if let Some(knob) = knobs.iter().find(|k| k.name == asked) {
        return Ok(knob.clone());
    }
    let query = asked.to_ascii_lowercase();
    let mut ranked: Vec<(usize, &str)> = knobs
        .iter()
        .map(|k| (edit_distance(k.name.as_ref(), &query), k.name.as_ref()))
        .collect();
    ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let near: Vec<&str> = ranked.into_iter().take(4).map(|(_, n)| n).collect();
    Err(Error::new(
        Failure::NotFound,
        "knob.unknown",
        format!("\"{owner}\" has no knob \"{asked}\""),
        format!("nearest knobs: {}", near.join(", ")),
    ))
}

fn unknown_target(scene: &Value, expanded: &Value, asked: &str) -> Error {
    let mut known: Vec<String> = Vec::new();
    if let Some(looks) = expanded.get("looks").and_then(Value::as_object) {
        known.extend(looks.keys().cloned());
    }
    if let Some(parts) = scene.get("parts").and_then(Value::as_object) {
        known.extend(parts.keys().cloned());
    }
    if let Some(objects) = scene.get("objects").and_then(Value::as_array) {
        for obj in objects {
            if let Some(name) = obj.get("name").and_then(Value::as_str) {
                known.push(name.to_owned());
            }
        }
    }
    let query = asked.to_ascii_lowercase();
    let mut ranked: Vec<(usize, String)> = known
        .into_iter()
        .map(|n| (edit_distance(&n, &query), n))
        .collect();
    ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    ranked.dedup_by(|a, b| a.1 == b.1);
    let near: Vec<String> = ranked.into_iter().take(4).map(|(_, n)| n).collect();
    Error::new(
        Failure::NotFound,
        "scene.unknown_name",
        format!("no look, object, or part \"{asked}\" in the scene"),
        format!("nearest names: {}", near.join(", ")),
    )
}

/// One chosen sample for a knob sheet, with an optional short note when it stops short of the range.
#[derive(Debug, Clone)]
pub struct SampleChoice {
    pub role: String,
    pub setting: Setting,
    pub note: Option<String>,
}

/// Samples chosen for a knob sheet plus an optional overall note explaining any auto-capped bounds.
#[derive(Debug, Clone)]
pub struct ChosenSamples {
    pub samples: Vec<SampleChoice>,
    pub range_note: Option<String>,
}

/// Computes `LOW`, `DEFAULT`, `HIGH` (or word options) for a knob, noting whenever an automatic
/// bound stops short of the full allowed range and why.
pub fn choose_samples(
    resolved: &ResolvedKnob,
    low_override: Option<&str>,
    high_override: Option<&str>,
    explicit_values: Option<&str>,
) -> Result<ChosenSamples, Error> {
    let knob = &resolved.knob;
    if let Some(raw_list) = explicit_values {
        let parts: Vec<&str> = split_values(raw_list);
        if parts.len() < 2 {
            return Err(Error::new(
                Failure::Usage,
                "cli.usage",
                "--values needs at least two comma-separated values",
                "write e.g. --values 0.1,0.5,0.9",
            ));
        }
        let mut samples = Vec::with_capacity(parts.len());
        for (i, raw) in parts.iter().enumerate() {
            let setting = parse_setting_for_knob(raw, knob)?;
            let valid = knob.setting(Some(setting))?;
            let role = if parts.len() == 3 {
                ["LOW", "MID", "HIGH"][i].to_owned()
            } else {
                format!("#{}", i + 1)
            };
            samples.push(SampleChoice {
                role,
                setting: valid,
                note: None,
            });
        }
        return Ok(ChosenSamples {
            samples,
            range_note: None,
        });
    }

    match (&knob.range, &knob.default) {
        (Range::Words(words), Some(Setting::Word(def))) => {
            let mut samples = Vec::new();
            for word in words.iter() {
                let role = if word == def { "DEFAULT" } else { word.as_ref() };
                samples.push(SampleChoice {
                    role: role.to_ascii_uppercase(),
                    setting: Setting::Word(word.clone()),
                    note: None,
                });
            }
            if samples.len() < 2 {
                return Err(Error::new(
                    Failure::Refused,
                    "knob.unsupported",
                    format!("knob \"{}\" has fewer than two choices", knob.name),
                    "choose a knob with multiple values",
                ));
            }
            Ok(ChosenSamples {
                samples,
                range_note: None,
            })
        }
        (Range::Numbers([min, max]), Some(Setting::Number(def))) => {
            let bounds = smart_scalar_bounds(knob, *min, *max, *def, resolved.current.as_ref());
            let (low, low_note) = match low_override {
                Some(raw) => (
                    knob.setting(Some(parse_setting_for_knob(raw, knob)?))?,
                    None,
                ),
                None => (Setting::Number(bounds.low), bounds.low_note),
            };
            let (high, high_note) = match high_override {
                Some(raw) => (
                    knob.setting(Some(parse_setting_for_knob(raw, knob)?))?,
                    None,
                ),
                None => (Setting::Number(bounds.high), bounds.high_note),
            };
            let range_note = if low_override.is_none() || high_override.is_none() {
                if low_note.is_some() || high_note.is_some() {
                    bounds.range_note
                } else {
                    None
                }
            } else {
                None
            };
            Ok(ChosenSamples {
                samples: vec![
                    SampleChoice {
                        role: "LOW".into(),
                        setting: low,
                        note: low_note,
                    },
                    SampleChoice {
                        role: "DEFAULT".into(),
                        setting: Setting::Number(*def),
                        note: None,
                    },
                    SampleChoice {
                        role: "HIGH".into(),
                        setting: high,
                        note: high_note,
                    },
                ],
                range_note,
            })
        }
        (Range::Numbers([min, max]), Some(Setting::Three(def))) => {
            let bounds = smart_three_bounds(knob, *min, *max, *def, resolved.current.as_ref());
            let (low, low_note) = match low_override {
                Some(raw) => (
                    knob.setting(Some(parse_setting_for_knob(raw, knob)?))?,
                    None,
                ),
                None => (Setting::Three(bounds.low), bounds.low_note),
            };
            let (high, high_note) = match high_override {
                Some(raw) => (
                    knob.setting(Some(parse_setting_for_knob(raw, knob)?))?,
                    None,
                ),
                None => (Setting::Three(bounds.high), bounds.high_note),
            };
            let range_note = if low_override.is_none() || high_override.is_none() {
                if low_note.is_some() || high_note.is_some() {
                    bounds.range_note
                } else {
                    None
                }
            } else {
                None
            };
            Ok(ChosenSamples {
                samples: vec![
                    SampleChoice {
                        role: "LOW".into(),
                        setting: low,
                        note: low_note,
                    },
                    SampleChoice {
                        role: "DEFAULT".into(),
                        setting: Setting::Three(*def),
                        note: None,
                    },
                    SampleChoice {
                        role: "HIGH".into(),
                        setting: high,
                        note: high_note,
                    },
                ],
                range_note,
            })
        }
        (Range::Open, None) => Err(Error::new(
            Failure::Refused,
            "knob.moment",
            format!("\"{}\" is a moment in time, not a range knob", knob.name),
            "pass explicit moments with --values 0.5,1.0,1.5 or use `rendom sheet --at T1,T2,T3`",
        )),
        _ => Err(Error::new(
            Failure::Refused,
            "knob.unsupported",
            format!("cannot choose automatic low and high values for \"{}\"", knob.name),
            "pass explicit values with --values A,B,C",
        )),
    }
}

struct ScalarBounds {
    low: f32,
    high: f32,
    low_note: Option<String>,
    high_note: Option<String>,
    range_note: Option<String>,
}

struct ThreeBounds {
    low: [f32; 3],
    high: [f32; 3],
    low_note: Option<String>,
    high_note: Option<String>,
    range_note: Option<String>,
}

/// Picks visually meaningful, always-in-range `(low, high)` bounds for a scalar knob so that
/// low and high always show a clear, usable difference instead of clipping to pure black/white,
/// and records why a bound stopped short of the full range.
fn smart_scalar_bounds(
    knob: &Knob,
    min: f32,
    max: f32,
    def: f32,
    current: Option<&Setting>,
) -> ScalarBounds {
    let center = match current {
        Some(Setting::Number(c)) if c.is_finite() => *c,
        _ => def,
    };
    let name = knob.name.as_ref();
    let unit = knob.unit.as_ref();
    let unit_suffix = if unit.is_empty() || unit == "1" {
        String::new()
    } else {
        format!(" {unit}")
    };

    // Exposure in stops: +-2 stops around default is dramatically visible without pure black/white.
    if unit == "stops" {
        let low = (def - 2.0).clamp(min, max);
        let high = (def + 2.0).clamp(min, max);
        let low_note = (low > min + 1e-4).then(|| format!("-2 stops; min {}", format_f32(min)));
        let high_note = (high < max - 1e-4).then(|| format!("+2 stops; max {}", format_f32(max)));
        let range_note = (low_note.is_some() || high_note.is_some()).then(|| {
            format!(
                "windowed to +-2 stops around default to avoid pure black/white (full range {} to {}{unit_suffix}); pass --low/--high to try further",
                format_f32(min),
                format_f32(max),
            )
        });
        return ScalarBounds { low, high, low_note, high_note, range_note };
    }
    // World heights like `floor` with huge symmetric bounds: step +-5 m around current/default.
    if min < -100.0 && max > 100.0 {
        let low = round_clean((center - 5.0).clamp(min, max));
        let high = round_clean((center + 5.0).clamp(min, max));
        let low_note = (low > min + 1e-4).then(|| format!("-5 m; min {}", format_f32(min)));
        let high_note = (high < max - 1e-4).then(|| format!("+5 m; max {}", format_f32(max)));
        let range_note = (low_note.is_some() || high_note.is_some()).then(|| {
            format!(
                "windowed to +-5 m around current scene height (full range {} to {}{unit_suffix}); pass --low/--high to try further",
                format_f32(min),
                format_f32(max),
            )
        });
        return ScalarBounds { low, high, low_note, high_note, range_note };
    }
    // Huge positive ranges (strength, glow, flight, dense, haze, far, pool, swirl, etc.):
    if (max >= 50.0 || (def > 0.0 && max / def >= 10.0)) && unit != "kelvin" && unit != "degrees" {
        let (anchor, anchor_label) = if def > 0.0 {
            (def, "default")
        } else if center > 0.0 {
            (center, "current")
        } else {
            (1.0, "unit 1")
        };
        let low = round_clean(if min == 0.0 {
            0.0
        } else {
            (anchor * 0.25).clamp(min, max)
        });
        let mult = if matches!(name, "dense" | "haze" | "halo") {
            6.0
        } else {
            4.0
        };
        let mut high = round_clean((anchor * mult).clamp(min, max));
        if (high - low).abs() < 1e-5 {
            high = max;
        }
        let low_note = (low > min + 1e-4).then(|| format!("0.25x {anchor_label}; min {}", format_f32(min)));
        let high_note = (high < max - 1e-4).then(|| {
            format!(
                "{}x {anchor_label}; range -> {}{unit_suffix}",
                format_f32(mult),
                format_f32(max),
            )
        });
        let range_note = (low_note.is_some() || high_note.is_some()).then(|| {
            format!(
                "HIGH chosen at {}x {anchor_label} so mid-tones stay readable (range goes to {}{unit_suffix}); pass --high or --values to try further",
                format_f32(mult),
                format_f32(max),
            )
        });
        return ScalarBounds { low, high, low_note, high_note, range_note };
    }
    // Micro-relief heights/depths where max is 50x-1000x default (e.g. hew_depth, ripple_height, bevel):
    if min == 0.0 && def > 0.0 && max / def > 30.0 {
        let high = round_clean((def * 12.0).min(max));
        let high_note = (high < max - 1e-4).then(|| {
            format!("12x default; range -> {}{unit_suffix}", format_f32(max))
        });
        let range_note = high_note.as_ref().map(|_| {
            format!(
                "HIGH chosen at 12x default so fine relief does not break up (range goes to {}{unit_suffix}); pass --high or --values to try further",
                format_f32(max),
            )
        });
        return ScalarBounds {
            low: 0.0,
            high,
            low_note: None,
            high_note,
            range_note,
        };
    }
    // Standard bounded ranges (0..1, 0..2, 0.03..1, 1500..10000 K, degrees, part meters, etc.):
    ScalarBounds {
        low: min,
        high: max,
        low_note: None,
        high_note: None,
        range_note: None,
    }
}

/// Picks visually distinct, always-in-range `(low, high)` bounds for a 3-component knob
/// (linear/sRGB colour, direction vector, or spatial offset/sway).
fn smart_three_bounds(
    knob: &Knob,
    min: f32,
    max: f32,
    def: [f32; 3],
    current: Option<&Setting>,
) -> ThreeBounds {
    let base = match current {
        Some(Setting::Three(v)) => *v,
        _ => def,
    };
    let name = knob.name.as_ref();
    let unit = knob.unit.as_ref();

    // Directions (`direction`, `way`, `glow_way`): rotate +-55 degrees around Z so shadows sweep visibly
    // and never hit `[0, 0, 0]` (which `look.no_direction` refuses).
    if matches!(name, "direction" | "way" | "glow_way") {
        let rot = |v: [f32; 3], deg: f32| {
            let r = deg.to_radians();
            let (s, c) = r.sin_cos();
            [
                (v[0] * c - v[1] * s).clamp(min, max),
                (v[0] * s + v[1] * c).clamp(min, max),
                v[2].clamp(min, max),
            ]
            .map(round_clean)
        };
        return ThreeBounds {
            low: rot(base, -55.0),
            high: rot(base, 55.0),
            low_note: Some("rotated -55 deg around Z".into()),
            high_note: Some("rotated +55 deg around Z".into()),
            range_note: Some(format!(
                "direction rotated +-55 deg around Z from current (any non-zero vector in {} to {} allowed); pass --values for other directions",
                format_f32(min),
                format_f32(max),
            )),
        };
    }

    // Spatial vectors in metres (`sway`, `place`, `target`, `aim`):
    if unit == "m" {
        if name == "sway" {
            let high = base.map(|x| (x * 4.0).clamp(min, max)).map(round_clean);
            return ThreeBounds {
                low: [0.0, 0.0, 0.0],
                high,
                low_note: None,
                high_note: Some(format!("4x current; range -> {} m", format_f32(max))),
                range_note: Some(format!(
                    "HIGH chosen at 4x current sway amplitude (range goes to {} m); pass --high to try further",
                    format_f32(max),
                )),
            };
        }
        let low = [base[0] - 4.0, base[1], base[2]]
            .map(|x| x.clamp(min, max))
            .map(round_clean);
        let high = [base[0] + 4.0, base[1], base[2]]
            .map(|x| x.clamp(min, max))
            .map(round_clean);
        return ThreeBounds {
            low,
            high,
            low_note: Some("shifted -4 m in X".into()),
            high_note: Some("shifted +4 m in X".into()),
            range_note: Some(format!(
                "position shifted +-4 m in X around current (full range {} to {} m); pass --low/--high for other positions",
                format_f32(min),
                format_f32(max),
            )),
        };
    }

    // Colours (`linear` or `sRGB`): scale brightness while preserving hue; if black default, lift high!
    let peak = base.iter().copied().fold(0.0f32, f32::max);
    if peak < 1e-4 {
        let hi = (0.6f32).min(max);
        return ThreeBounds {
            low: [min.max(0.0); 3],
            high: [hi, hi, hi],
            low_note: None,
            high_note: (hi < max - 1e-4).then(|| format!("neutral 0.6; range -> {}", format_f32(max))),
            range_note: (hi < max - 1e-4).then(|| {
                format!(
                    "HIGH lifted to neutral 0.6 from black default (range goes to {}); pass --high to try brighter colours",
                    format_f32(max),
                )
            }),
        };
    }
    let low = base
        .map(|x| (x * 0.25).clamp(min, max))
        .map(round_clean);
    let scale_hi = if max <= 1.0 {
        (0.95 / peak).clamp(1.6, 3.5)
    } else {
        3.0
    };
    let high = base
        .map(|x| (x * scale_hi).clamp(min, max))
        .map(round_clean);
    let high_peak = high.iter().copied().fold(0.0f32, f32::max);
    let capped = high_peak < max - 1e-3;
    ThreeBounds {
        low,
        high,
        low_note: Some("0.25x brightness".into()),
        high_note: capped.then(|| format!("{}x brightness; range -> {}", format_f32(scale_hi), format_f32(max))),
        range_note: capped.then(|| {
            format!(
                "colour scaled 0.25x to {}x keeping hue (range goes to {}); pass --low/--high for other colours",
                format_f32(scale_hi),
                format_f32(max),
            )
        }),
    }
}

fn round_clean(x: f32) -> f32 {
    if x.abs() >= 10.0 {
        (x * 100.0).round() / 100.0
    } else if x.abs() >= 0.1 {
        (x * 1000.0).round() / 1000.0
    } else {
        (x * 100_000.0).round() / 100_000.0
    }
}

/// Applies `setting` for `resolved` to a cloned in-memory scene JSON value. Never touches disk.
pub fn apply_in_memory(scene: &Value, resolved: &ResolvedKnob, setting: &Setting) -> Value {
    let mut out = scene.clone();
    let val = setting_to_json(setting);
    match &resolved.target {
        KnobTarget::Look { look_name } => {
            // Write the swept value BEFORE unfolding presets so compound knobs like `soaked`
            // take hand-written precedence over preset fine values (e.g. `dry_slate`'s `wet: 0`).
            if let Some(look) = out
                .get_mut("looks")
                .and_then(Value::as_object_mut)
                .and_then(|looks| looks.get_mut(look_name))
                .and_then(Value::as_object_mut)
            {
                let kname = resolved.knob.name.as_ref();
                if !matches!(kname, "preset" | "kind" | "surface" | "values" | "lights" | "behind") {
                    look.remove(kname);
                }
                let values = look
                    .entry("values")
                    .or_insert_with(|| Value::Object(Map::new()));
                if let Some(map) = values.as_object_mut() {
                    map.insert(kname.to_owned(), val);
                }
            }
            let _ = unfold_presets(&mut out);
            // If a time track animates this exact `<look>.<knob>`, drop it in the in-memory copy
            // so the swept low/default/high values are actually visible on the sheet.
            let track_key = format!("{look_name}.{}", resolved.knob.name);
            if let Some(tracks) = out.get_mut("tracks").and_then(Value::as_object_mut) {
                tracks.remove(&track_key);
            }
        }
        KnobTarget::PictureStyle => {
            let film = out
                .as_object_mut()
                .expect("scene root is object")
                .entry("film")
                .or_insert_with(|| json!({}));
            if let Some(film_map) = film.as_object_mut() {
                let pv = film_map
                    .entry("picture_values")
                    .or_insert_with(|| Value::Object(Map::new()));
                if let Some(map) = pv.as_object_mut() {
                    map.insert(resolved.knob.name.to_string(), val);
                }
            }
        }
        KnobTarget::PartObject { object_name } => {
            if let Some(objects) = out.get_mut("objects").and_then(Value::as_array_mut) {
                for obj in objects {
                    if obj.get("name").and_then(Value::as_str) == Some(object_name) {
                        if let Some(map) = obj.as_object_mut() {
                            let with = map
                                .entry("with")
                                .or_insert_with(|| Value::Object(Map::new()));
                            if let Some(wmap) = with.as_object_mut() {
                                wmap.insert(resolved.knob.name.to_string(), val.clone());
                            }
                        }
                    }
                }
            }
        }
        KnobTarget::PartDef { part_name } => {
            if let Some(knob_obj) = out
                .pointer_mut(&format!("/parts/{part_name}/with/{}", resolved.knob.name))
                .and_then(Value::as_object_mut)
            {
                knob_obj.insert("default".into(), val.clone());
            }
            // Also update every object using this part so any explicit override shows the sweep.
            if let Some(objects) = out.get_mut("objects").and_then(Value::as_array_mut) {
                for obj in objects {
                    if obj.get("part").and_then(Value::as_str) == Some(part_name)
                        && let Some(map) = obj.as_object_mut()
                    {
                        let with = map
                            .entry("with")
                            .or_insert_with(|| Value::Object(Map::new()));
                        if let Some(wmap) = with.as_object_mut() {
                            wmap.insert(resolved.knob.name.to_string(), val.clone());
                        }
                    }
                }
            }
        }
        KnobTarget::OperatorNode {
            object_name,
            node_name,
        } => {
            if let Some(objects) = out.get_mut("objects").and_then(Value::as_array_mut) {
                for obj in objects {
                    if obj.get("name").and_then(Value::as_str) == Some(object_name) {
                        let ptr = if obj.pointer("/build/operators").is_some() {
                            "/build/operators"
                        } else {
                            "/motion/operators"
                        };
                        if let Some(nodes) = obj.pointer_mut(ptr).and_then(Value::as_array_mut) {
                            for node in nodes {
                                if node.get("name").and_then(Value::as_str) == Some(node_name)
                                    && let Some(nmap) = node.as_object_mut()
                                {
                                    let set = nmap
                                        .entry("set")
                                        .or_insert_with(|| Value::Object(Map::new()));
                                    if let Some(smap) = set.as_object_mut() {
                                        smap.insert(resolved.knob.name.to_string(), val.clone());
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// Formats a [`Setting`] with the knob's unit for sheet labels.
pub fn format_setting(setting: &Setting, unit: &str) -> String {
    let base = match setting {
        Setting::Number(x) => format_f32(*x),
        Setting::Three([x, y, z]) => {
            format!("[{}, {}, {}]", format_f32(*x), format_f32(*y), format_f32(*z))
        }
        Setting::Word(w) => return w.to_string(),
    };
    if unit.is_empty() || unit == "1" || unit == "linear" || unit == "sRGB" {
        base
    } else {
        format!("{base} {unit}")
    }
}

fn format_f32(x: f32) -> String {
    if (x - x.round()).abs() < 1e-4 && x.abs() < 1e7 {
        format!("{}", x.round() as i64)
    } else {
        let s = format!("{x:.4}");
        s.trim_end_matches('0').trim_end_matches('.').to_owned()
    }
}

pub fn setting_to_json(setting: &Setting) -> Value {
    let num = |v: f32| {
        v.to_string()
            .parse::<f64>()
            .map_or(Value::Null, |n| json!(n))
    };
    match setting {
        Setting::Number(x) => num(*x),
        Setting::Three([x, y, z]) => json!([num(*x), num(*y), num(*z)]),
        Setting::Word(w) => Value::String(w.to_string()),
    }
}

fn value_to_setting(val: &Value, knob: &Knob) -> Option<Setting> {
    match val {
        Value::Number(n) => Some(Setting::Number(n.as_f64()? as f32)),
        Value::Array(arr) if arr.len() == 1 => Some(Setting::Number(arr[0].as_f64()? as f32)),
        Value::Array(arr) if arr.len() == 3 => Some(Setting::Three([
            arr[0].as_f64()? as f32,
            arr[1].as_f64()? as f32,
            arr[2].as_f64()? as f32,
        ])),
        Value::String(s) => {
            if matches!(knob.range, Range::Words(_)) {
                Some(Setting::Word(Cow::Owned(s.clone())))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn parse_setting_for_knob(raw: &str, knob: &Knob) -> Result<Setting, Error> {
    let trimmed = raw.trim();
    if matches!(knob.range, Range::Words(_)) {
        return Ok(Setting::Word(Cow::Owned(trimmed.to_owned())));
    }
    if matches!(knob.default, Some(Setting::Three(_))) {
        let arr: [f32; 3] = serde_json::from_str(trimmed).map_err(|_| {
            Error::new(
                Failure::Usage,
                "cli.usage",
                format!("cannot parse \"{trimmed}\" as three numbers for \"{}\"", knob.name),
                "write three numbers like [0.2,0.3,0.4]",
            )
        })?;
        return Ok(Setting::Three(arr));
    }
    let num: f32 = trimmed.parse().map_err(|_| {
        Error::new(
            Failure::Usage,
            "cli.usage",
            format!("cannot parse \"{trimmed}\" as a number for \"{}\"", knob.name),
            format!("give \"{}\" {}", knob.name, knob.allowed()),
        )
    })?;
    Ok(Setting::Number(num))
}

/// Splits a comma-separated list while respecting `[a,b,c]` brackets.
fn split_values(raw: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, ch) in raw.char_indices() {
        match ch {
            '[' => depth += 1,
            ']' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                out.push(raw[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    if start <= raw.len() {
        let tail = raw[start..].trim();
        if !tail.is_empty() {
            out.push(tail);
        }
    }
    out
}

/// Describes a non-white per-piece `colour` column in an object's table that multiplies the
/// material's own colour/glow knobs in `surface.slang`.
#[derive(Debug, Clone)]
pub struct TableTint {
    pub object: String,
    pub look: String,
    pub kind: String,
    pub rows: usize,
    pub mean_colour: [f32; 3],
    pub clear_command: String,
}

impl TableTint {
    pub fn to_json(&self) -> Value {
        json!({
            "object": self.object,
            "look": self.look,
            "multiplies": self.kind,
            "rows": self.rows,
            "mean": [
                round_clean(self.mean_colour[0]),
                round_clean(self.mean_colour[1]),
                round_clean(self.mean_colour[2]),
            ],
            "clear": self.clear_command,
        })
    }

    pub fn summary_text(&self) -> String {
        format!(
            "{} table has per-piece colour (mean [{}, {}, {}], {} rows) multiplying {}; clear with: {}",
            self.object,
            format_f32(round_clean(self.mean_colour[0])),
            format_f32(round_clean(self.mean_colour[1])),
            format_f32(round_clean(self.mean_colour[2])),
            self.rows,
            self.kind,
            self.clear_command,
        )
    }
}

/// Returns true when `surface.slang` multiplies the material's colour or glow by the per-piece
/// `colour` column from a piece/point table.
pub fn look_kind_multiplied_by_table_colour(kind: &str) -> bool {
    matches!(
        kind,
        "material.plain"
            | "material.slate"
            | "material.honey"
            | "material.rock"
            | "material.pane"
            | "material.metal"
    )
}

/// Returns true when sweeping `knob_name` on `kind` is directly multiplied by a table `colour`
/// column (pane glow/warmth, plain/stone/metal colours).
pub fn knob_multiplied_by_table_colour(kind: &str, knob_name: &str) -> bool {
    match kind {
        "material.pane" => matches!(
            knob_name,
            "warmth" | "glow" | "warmth_fall" | "warmth_spread"
        ),
        "material.plain" => knob_name == "colour",
        "material.slate" | "material.honey" | "material.rock" => matches!(
            knob_name,
            "colour_dark" | "colour_light" | "tone_spread" | "warm_spread" | "mottle" | "speckle"
        ),
        "material.metal" => matches!(knob_name, "colour" | "scale_colour" | "tone_spread"),
        _ => false,
    }
}

/// Finds every object in `scene` (matching optional object/look filters) whose piece/point table
/// carries a non-white `colour` column that multiplies its material in `surface.slang`.
pub fn detect_table_tints(
    scene: &rendom_scene::Scene,
    scene_path: &std::path::Path,
    filter_objects: Option<&[String]>,
    filter_look: Option<&str>,
) -> Vec<TableTint> {
    let scene_arg = crate::commands::shown(scene_path);
    let mut out = Vec::new();
    for obj in &scene.objects {
        if let Some(allowed) = filter_objects
            && !allowed.iter().any(|n| n == obj.name.as_str())
        {
            continue;
        }
        if let Some(want_look) = filter_look
            && obj.look.as_str() != want_look
        {
            continue;
        }
        let Some(look) = scene.looks.get(&obj.look) else {
            continue;
        };
        let kind = look.kind.as_str();
        if !look_kind_multiplied_by_table_colour(kind) {
            continue;
        }
        let table = match &obj.build {
            rendom_scene::Build::Pieces { table, .. }
            | rendom_scene::Build::Points { table, .. } => table,
            _ => continue,
        };
        let Some((_, rendom_core::attribute::Column::Vec3(colors))) = table
            .columns
            .iter()
            .find(|(k, _)| k.as_str() == "colour")
        else {
            continue;
        };
        if colors.is_empty() {
            continue;
        }
        let mut tinted = false;
        let mut sum = [0.0f64; 3];
        for c in colors {
            if (c[0] - 1.0).abs() > 0.01 || (c[1] - 1.0).abs() > 0.01 || (c[2] - 1.0).abs() > 0.01 {
                tinted = true;
            }
            sum[0] += f64::from(c[0]);
            sum[1] += f64::from(c[1]);
            sum[2] += f64::from(c[2]);
        }
        if !tinted {
            continue;
        }
        let n = colors.len() as f64;
        let mean_colour = [
            (sum[0] / n) as f32,
            (sum[1] / n) as f32,
            (sum[2] / n) as f32,
        ];
        let clear_command = format!(
            "rendom table set --scene {} --object {} --all --set \"colour=[1,1,1]\" --by NAME --dry-run",
            scene_arg, obj.name
        );
        out.push(TableTint {
            object: obj.name.to_string(),
            look: obj.look.to_string(),
            kind: kind.to_owned(),
            rows: colors.len(),
            mean_colour,
            clear_command,
        });
    }
    out
}

/// Sanity helper used by tests: returns every built-in look kind name from `rendom_look::KINDS`.
#[allow(dead_code)]
pub fn all_look_kind_names() -> Vec<&'static str> {
    LOOK_KINDS.iter().map(|k| k.name).collect()
}
