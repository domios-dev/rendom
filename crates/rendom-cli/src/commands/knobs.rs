//! Unified knob metadata, resolution (`<thing>.<knob>`), and low/default/high value selection
//! across materials, lights, picture styles, operators, and parts.

use crate::load::unfold_presets;
use crate::table::edit_distance;
use rendom_core::{Error, Failure, Knob, Range, Setting};
use rendom_look::{KINDS as LOOK_KINDS, styles::STYLES, table as look_table};
use rendom_motion::evaluate::engine_operators;
use rendom_parts::read_parts;
use serde_json::{Map, Value, json};
use std::borrow::Cow;
use std::collections::BTreeMap;

/// Returns every knob of a built-in look kind (`material.*`, `light.*`, `air.*`, `picture.*`) as
/// real [`Knob`] records with primary (`!fine`) knobs first.
pub fn look_knobs(kind_name: &str) -> Vec<Knob> {
    all_look_knobs().remove(kind_name).unwrap_or_default()
}

/// Parses `rendom_look::table()` into real [`Knob`] structs for every built-in look kind.
pub fn all_look_knobs() -> BTreeMap<String, Vec<Knob>> {
    let raw = look_table();
    let mut map: BTreeMap<String, Vec<Knob>> = BTreeMap::new();
    let mut current: Option<String> = None;
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("## `") {
            let kind = rest.split('`').next().unwrap_or_default().to_owned();
            map.entry(kind.clone()).or_default();
            current = Some(kind);
        } else if line.starts_with("| ") && !line.starts_with("| Value |") {
            let Some(kind) = &current else { continue };
            let cols: Vec<&str> = line.trim_matches('|').split('|').map(str::trim).collect();
            if cols.len() >= 5 {
                let primary = cols[0].starts_with("**");
                let name = cols[0].trim_matches(|c| c == '*' || c == '`').to_owned();
                let unit = cols[1].to_owned();
                let range = parse_range_col(cols[2]);
                let default = parse_default_col(cols[3]);
                let see = cols[4].to_owned();
                map.entry(kind.clone()).or_default().push(Knob {
                    name: Cow::Owned(name),
                    unit: Cow::Owned(unit),
                    range,
                    default,
                    see: Cow::Owned(see),
                    fine: !primary,
                });
            }
        }
    }
    map
}

fn parse_range_col(col: &str) -> Range {
    if let Some((a, b)) = col.split_once(" to ")
        && let (Ok(lo), Ok(hi)) = (a.trim().parse::<f32>(), b.trim().parse::<f32>())
    {
        return Range::Numbers([lo, hi]);
    }
    Range::Open
}

fn parse_default_col(col: &str) -> Option<Setting> {
    let trimmed = col.trim();
    if let Ok(x) = trimmed.parse::<f32>() {
        return Some(Setting::Number(x));
    }
    if let Ok(arr) = serde_json::from_str::<[f32; 3]>(trimmed) {
        return Some(Setting::Three(arr));
    }
    None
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
    let Some(nodes) = obj.pointer("/build/operators").and_then(Value::as_array) else {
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
    let Some(nodes) = obj.pointer("/build/operators").and_then(Value::as_array) else {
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
                set_path: format!("{obj_name}.build.operators.{node_name}.set.{knob_name}"),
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

/// Computes `(role, Setting)` triples (`LOW`, `DEFAULT`, `HIGH`, or word options) for a knob.
/// Optional `low_override` / `high_override` / `explicit_values` are validated against `knob`.
pub fn choose_samples(
    resolved: &ResolvedKnob,
    low_override: Option<&str>,
    high_override: Option<&str>,
    explicit_values: Option<&str>,
) -> Result<Vec<(String, Setting)>, Error> {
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
        let mut out = Vec::with_capacity(parts.len());
        for (i, raw) in parts.iter().enumerate() {
            let setting = parse_setting_for_knob(raw, knob)?;
            let valid = knob.setting(Some(setting))?;
            let role = if parts.len() == 3 {
                ["LOW", "MID", "HIGH"][i].to_owned()
            } else {
                format!("#{}", i + 1)
            };
            out.push((role, valid));
        }
        return Ok(out);
    }

    match (&knob.range, &knob.default) {
        (Range::Words(words), Some(Setting::Word(def))) => {
            let mut out = Vec::new();
            for word in words.iter() {
                let role = if word == def { "DEFAULT" } else { word.as_ref() };
                out.push((role.to_ascii_uppercase(), Setting::Word(word.clone())));
            }
            if out.len() < 2 {
                return Err(Error::new(
                    Failure::Refused,
                    "knob.unsupported",
                    format!("knob \"{}\" has fewer than two choices", knob.name),
                    "choose a knob with multiple values",
                ));
            }
            Ok(out)
        }
        (Range::Numbers([min, max]), Some(Setting::Number(def))) => {
            let (auto_low, auto_high) = smart_scalar_bounds(knob, *min, *max, *def, resolved.current.as_ref());
            let low = match low_override {
                Some(raw) => knob.setting(Some(parse_setting_for_knob(raw, knob)?))?,
                None => Setting::Number(auto_low),
            };
            let high = match high_override {
                Some(raw) => knob.setting(Some(parse_setting_for_knob(raw, knob)?))?,
                None => Setting::Number(auto_high),
            };
            Ok(vec![
                ("LOW".into(), low),
                ("DEFAULT".into(), Setting::Number(*def)),
                ("HIGH".into(), high),
            ])
        }
        (Range::Numbers([min, max]), Some(Setting::Three(def))) => {
            let (auto_low, auto_high) = smart_three_bounds(knob, *min, *max, *def, resolved.current.as_ref());
            let low = match low_override {
                Some(raw) => knob.setting(Some(parse_setting_for_knob(raw, knob)?))?,
                None => Setting::Three(auto_low),
            };
            let high = match high_override {
                Some(raw) => knob.setting(Some(parse_setting_for_knob(raw, knob)?))?,
                None => Setting::Three(auto_high),
            };
            Ok(vec![
                ("LOW".into(), low),
                ("DEFAULT".into(), Setting::Three(*def)),
                ("HIGH".into(), high),
            ])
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

/// Picks visually meaningful, always-in-range `(low, high)` bounds for a scalar knob so that
/// low and high always show a clear, usable difference instead of clipping to pure black/white.
fn smart_scalar_bounds(
    knob: &Knob,
    min: f32,
    max: f32,
    def: f32,
    current: Option<&Setting>,
) -> (f32, f32) {
    let center = match current {
        Some(Setting::Number(c)) if c.is_finite() => *c,
        _ => def,
    };
    let span = max - min;
    let name = knob.name.as_ref();
    let unit = knob.unit.as_ref();

    // Exposure in stops: +-2 stops around default is dramatically visible without pure black/white.
    if unit == "stops" {
        return ((def - 2.0).clamp(min, max), (def + 2.0).clamp(min, max));
    }
    // World heights like `floor` with huge symmetric bounds: step +-5 m around current/default.
    if min < -100.0 && max > 100.0 {
        return ((center - 5.0).clamp(min, max), (center + 5.0).clamp(min, max));
    }
    // Huge positive ranges (strength, glow, flight, dense, haze, far, pool, swirl, etc.):
    if max >= 50.0 && unit != "kelvin" && unit != "degrees" {
        let anchor = if def > 0.0 {
            def
        } else if center > 0.0 {
            center
        } else {
            1.0
        };
        let low = if min == 0.0 {
            0.0
        } else {
            (anchor * 0.25).clamp(min, max)
        };
        let mult = if matches!(name, "dense" | "haze" | "halo") {
            6.0
        } else {
            4.0
        };
        let mut high = (anchor * mult).clamp(min, max);
        if (high - low).abs() < 1e-5 {
            high = max;
        }
        return (round_clean(low), round_clean(high));
    }
    // Micro-relief heights/depths where max is 50x-1000x default (e.g. hew_depth, ripple_height, bevel):
    if min == 0.0 && def > 0.0 && max / def > 30.0 {
        let high = (def * 12.0).min(max);
        return (0.0, round_clean(high));
    }
    // Standard bounded ranges (0..1, 0..2, 0.03..1, 1500..10000 K, degrees, part meters, etc.):
    if span > 0.0 {
        return (min, max);
    }
    (min, max)
}

/// Picks visually distinct, always-in-range `(low, high)` bounds for a 3-component knob
/// (linear/sRGB colour, direction vector, or spatial offset/sway).
fn smart_three_bounds(
    knob: &Knob,
    min: f32,
    max: f32,
    def: [f32; 3],
    current: Option<&Setting>,
) -> ([f32; 3], [f32; 3]) {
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
        return (rot(base, -55.0), rot(base, 55.0));
    }

    // Spatial vectors in metres (`sway`, `place`, `target`, `aim`):
    if unit == "m" {
        if name == "sway" {
            let high = base.map(|x| (x * 4.0).clamp(min, max)).map(round_clean);
            return ([0.0, 0.0, 0.0], high);
        }
        let low = [base[0] - 4.0, base[1], base[2]].map(|x| x.clamp(min, max)).map(round_clean);
        let high = [base[0] + 4.0, base[1], base[2]].map(|x| x.clamp(min, max)).map(round_clean);
        return (low, high);
    }

    // Colours (`linear` or `sRGB`): scale brightness while preserving hue; if black default, lift high!
    let peak = base.iter().copied().fold(0.0f32, f32::max);
    if peak < 1e-4 {
        let hi = (0.6f32).min(max);
        return ([min.max(0.0); 3], [hi, hi, hi]);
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
    (low, high)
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
            // Unfold presets first so overrides apply cleanly onto `"values"`.
            let _ = unfold_presets(&mut out);
            if let Some(look) = out
                .get_mut("looks")
                .and_then(Value::as_object_mut)
                .and_then(|looks| looks.get_mut(look_name))
                .and_then(Value::as_object_mut)
            {
                let values = look
                    .entry("values")
                    .or_insert_with(|| Value::Object(Map::new()));
                if let Some(map) = values.as_object_mut() {
                    map.insert(resolved.knob.name.to_string(), val);
                }
            }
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
                    if obj.get("name").and_then(Value::as_str) == Some(object_name)
                        && let Some(nodes) = obj
                            .pointer_mut("/build/operators")
                            .and_then(Value::as_array_mut)
                    {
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

/// Sanity helper used by tests: returns every built-in look kind name from `rendom_look::KINDS`.
#[allow(dead_code)]
pub fn all_look_kind_names() -> Vec<&'static str> {
    LOOK_KINDS.iter().map(|k| k.name).collect()
}

/// Validates every look in `scene` against built-in look kinds and their `Knob` tables:
/// unknown kind, unknown knob name (with nearest names), wrong form (1 vs 3), out-of-range value,
/// single-instance kinds (`light.key`, `air.fog`, etc.), and `material.film` surface checks.
pub fn check_looks(scene: &rendom_scene::Scene) -> Vec<Error> {
    let tables = all_look_knobs();
    let mut errors = Vec::new();
    let mut once: BTreeMap<&str, &rendom_core::Name> = BTreeMap::new();
    let single = [
        "light.key",
        "light.rim",
        "light.sky",
        "light.moon",
        "air.fog",
        "picture.finish",
    ];
    for (name, look) in &scene.looks {
        let kind = look.kind.as_str();
        if !LOOK_KINDS.iter().any(|k| k.name == kind) {
            let mut ranked: Vec<(usize, &str)> = LOOK_KINDS
                .iter()
                .map(|k| (edit_distance(k.name, kind), k.name))
                .collect();
            ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let near: Vec<&str> = ranked.into_iter().take(4).map(|(_, n)| n).collect();
            errors.push(Error::new(
                Failure::NotFound,
                "look.unknown_kind",
                format!("look \"{name}\": there is no kind \"{kind}\""),
                format!("nearest kinds: {}; run `rendom guide list materials`", near.join(", ")),
            ));
            continue;
        }
        let film = kind == "material.film";
        if film != look.surface.is_some() {
            errors.push(Error::new(
                Failure::Refused,
                "look.surface",
                if film {
                    format!("look \"{name}\" is a material.film without a shader")
                } else {
                    format!("look \"{name}\" is a {kind} and names a shader")
                },
                "a look with \"surface\": \"file.slang\" has the kind material.film, and no other",
            ));
        }
        if single.contains(&kind)
            && let Some(other) = once.insert(kind, name)
        {
            errors.push(Error::new(
                Failure::Refused,
                "look.twice",
                format!("\"{other}\" and \"{name}\" are both {kind}"),
                "keep one of them; tracks can change its values during the film",
            ));
        }
        if film {
            continue;
        }
        let Some(knobs) = tables.get(kind) else {
            continue;
        };
        for (val_name, nums) in &look.values {
            let Some(knob) = knobs.iter().find(|k| k.name == val_name.as_str()) else {
                let mut ranked: Vec<(usize, &str)> = knobs
                    .iter()
                    .map(|k| (edit_distance(k.name.as_ref(), val_name.as_str()), k.name.as_ref()))
                    .collect();
                ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                let near: Vec<&str> = ranked.into_iter().take(4).map(|(_, n)| n).collect();
                errors.push(Error::new(
                    Failure::NotFound,
                    "look.unknown_value",
                    format!("look \"{name}\" ({kind}): there is no value \"{val_name}\""),
                    format!("nearest names: {}", near.join(", ")),
                ));
                continue;
            };
            let setting = match (&knob.default, nums.as_slice()) {
                (Some(Setting::Number(_)), [x]) => Setting::Number(*x),
                (Some(Setting::Three(_)), [x, y, z]) => Setting::Three([*x, *y, *z]),
                (Some(Setting::Number(_)), _) => {
                    errors.push(Error::new(
                        Failure::Refused,
                        "look.wrong_form",
                        format!("look \"{name}\" ({kind}): \"{val_name}\" has {} numbers", nums.len()),
                        "give it 1 number",
                    ));
                    continue;
                }
                (Some(Setting::Three(_)), _) => {
                    errors.push(Error::new(
                        Failure::Refused,
                        "look.wrong_form",
                        format!("look \"{name}\" ({kind}): \"{val_name}\" has {} numbers", nums.len()),
                        "give it 3 numbers",
                    ));
                    continue;
                }
                _ => continue,
            };
            if let Err(mut err) = knob.setting(Some(setting)) {
                err.code = "look.outside_range".into();
                err.message = format!("look \"{name}\" ({kind}): {}", err.message);
                errors.push(err);
            }
        }
    }
    for obj in &scene.objects {
        if let Some(look) = scene.looks.get(&obj.look)
            && !look.kind.as_str().starts_with("material.")
        {
            errors.push(Error::new(
                Failure::Refused,
                "look.no_material",
                format!("\"{}\" is made of \"{}\", which is a {}", obj.name, obj.look, look.kind),
                "give the object a look whose kind begins with material.",
            ));
        }
    }
    errors
}
