//! `rendom scene motion add|show|set|rm`: one-command movement for boxes, groups, copies of parts,
//! repeats, and piece tables across all engine operators, with frame and screen visibility
//! reporting.

use super::change::{Made, perform, sections, value_of};
use crate::commands::bake::left_behind;
use crate::commands::moment;
use crate::commands::words::{Words, tidy};
use crate::load::Laid;
use crate::table::edit_distance;
use rendom_core::math::{Turn, turn_around};
use rendom_core::{
    Column, Error, Failure, FilmTime, FrameRate, Knob, Name, Range, Setting, Strikes,
    TICKS_PER_SECOND, Table, Tick,
};
use rendom_layout::{ScreenBox, nearest_names, project_boxes_camera};
use rendom_motion::evaluate::{engine_operators, pieces_at, points_at};
use rendom_motion::operator::{Operator, ParameterKind};
use rendom_motion::simulate;
use rendom_scene::{Object, WorldBox, state_at};
use rendom_sim::simulations;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

type Answer = Result<(Value, Vec<String>), Error>;

/// Motion-only `extra` columns that `scene motion rm` cleans up (leaving `seed` and user columns).
const MOTION_EXTRA_COLUMNS: &[&str] = &[
    "start_place",
    "spin",
    "lift",
    "arrive",
    "hang_offset",
    "fall_after",
    "fall_speed",
    "tumble",
    "swap_place",
    "swap_turn",
];

fn default_node_name(op: &str) -> &'static str {
    match op {
        "arrival" => "fly",
        "hang" => "hang",
        "strike" => "strike",
        "stop" => "stop",
        "fall" => "fall",
        "swap" => "swap",
        "grow" => "grow",
        "noise" => "noise",
        "drift" => "wind",
        // objects whose node has the same name fall together, so this one is always the same
        "simulate" => "crash",
        _ => "move",
    }
}

/// Per-element attribute knobs exposed on the command line for each built-in operator.
fn attr_knobs(op: &str) -> Vec<Knob> {
    match op {
        "arrival" => vec![
            Knob::three(
                "from",
                "m",
                [-10_000.0, 10_000.0],
                [0.0, 0.0, 12.0],
                "where it starts, in metres [right, away from the camera, up] from where it rests",
            ),
            Knob::three(
                "spin",
                "rad",
                [-100.0, 100.0],
                [0.0, 0.0, 0.0],
                "turn it loses along the flight, in radians around x, y, z",
            ),
            Knob::number(
                "lift",
                "m",
                [-1_000.0, 1_000.0],
                0.0,
                "height of the arc over the straight flight",
            ),
            Knob::number(
                "spread",
                "s",
                [0.0, 600.0],
                0.0,
                "how long before the last one the first member or piece lands",
            ),
        ],
        "hang" => vec![Knob::three(
            "offset",
            "m",
            [-10_000.0, 10_000.0],
            [0.0, 0.0, 2.0],
            "where it hangs, in metres [right, away from the camera, up] from rest",
        )],
        "fall" => vec![
            Knob::three(
                "speed",
                "m/s",
                [-1_000.0, 1_000.0],
                [0.0, 0.0, 0.0],
                "initial velocity in m/s [right, away from the camera, up]",
            ),
            Knob::three(
                "tumble",
                "rad/s",
                [-100.0, 100.0],
                [0.0, 0.0, 0.0],
                "spin speed while falling, in radians per second around x, y, z",
            ),
            Knob::number(
                "spread",
                "s",
                [0.0, 600.0],
                0.0,
                "how long after the first one the last member or piece breaks off",
            ),
        ],
        "swap" => vec![
            Knob::three(
                "to",
                "m",
                [-10_000.0, 10_000.0],
                [0.0, 0.0, 0.0],
                "where it flies to, in metres [right, away from the camera, up] from rest",
            ),
            Knob::number(
                "turn",
                "degrees",
                [-360.0, 360.0],
                0.0,
                "extra turn around Z at the destination, in degrees",
            ),
        ],
        "grow" => vec![Knob::number(
            "spread",
            "s",
            [0.0, 600.0],
            0.0,
            "how long before the last one the first member or piece finishes growing",
        )],
        _ => Vec::new(),
    }
}

/// Human-readable unit descriptions for every key of an operator, included in answers.
fn units_map(op: &Operator) -> Value {
    let mut map = Map::new();
    for knob in &op.knobs {
        let unit = if op.parameters.get(&Name::new(knob.name.as_ref()).unwrap())
            == Some(&ParameterKind::Time)
        {
            "moment (seconds, 24f, or strike)".to_owned()
        } else if knob.unit.is_empty() {
            match &knob.range {
                Range::Words(words) => words
                    .iter()
                    .map(AsRef::as_ref)
                    .collect::<Vec<_>>()
                    .join(" | "),
                _ => "1".to_owned(),
            }
        } else {
            knob.unit.to_string()
        };
        map.insert(knob.name.to_string(), Value::String(unit));
    }
    for knob in attr_knobs(op.name.as_str()) {
        let unit = match knob.name.as_ref() {
            "from" | "offset" | "to" => "m [right, away from the camera, up] from rest".to_owned(),
            "spin" => "rad [x, y, z]".to_owned(),
            "speed" => "m/s [right, away from the camera, up]".to_owned(),
            "tumble" => "rad/s [x, y, z]".to_owned(),
            _ => knob.unit.to_string(),
        };
        map.insert(knob.name.to_string(), Value::String(unit));
    }
    if op.name.as_str() == "swap" {
        map.insert(
            "pairs".into(),
            Value::String("[[id_a, id_b], ...] for pieces".into()),
        );
    }
    Value::Object(map)
}

fn find_operator(name: &str) -> Result<Operator, Error> {
    let ops = engine_operators();
    if let Some(op) = ops.iter().find(|o| o.name.as_str() == name) {
        return Ok(op.clone());
    }
    let query = name.to_ascii_lowercase();
    let mut ranked: Vec<(usize, &str)> = ops
        .iter()
        .map(|o| (edit_distance(o.name.as_str(), &query), o.name.as_str()))
        .collect();
    ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let near: Vec<&str> = ranked.into_iter().take(4).map(|(_, n)| n).collect();
    Err(Error::new(
        Failure::NotFound,
        "operator.unknown",
        format!("no built-in operator \"{name}\""),
        format!(
            "nearest operators: {}; run `rendom guide list operators` to see all",
            near.join(", ")
        ),
    ))
}

fn nearest_key_error(op: &Operator, asked: &str) -> Error {
    let attrs = attr_knobs(op.name.as_str());
    let mut keys: Vec<&str> = op.knobs.iter().map(|k| k.name.as_ref()).collect();
    keys.extend(attrs.iter().map(|k| k.name.as_ref()));
    if op.name.as_str() == "swap" {
        keys.push("pairs");
    }
    // Map legacy internal attribute names to their one clean command word.
    let alias_hint = match (op.name.as_str(), asked) {
        ("arrival", "start_place" | "start") => Some("from"),
        ("arrival" | "grow" | "fall", "over" | "arrive" | "fall_after" | "delay" | "stagger") => {
            Some("spread")
        }
        ("hang", "hang_offset") => Some("offset"),
        ("fall", "fall_speed") => Some("speed"),
        ("swap", "swap_place") => Some("to"),
        ("swap", "swap_turn") => Some("turn"),
        _ => None,
    };
    let query = alias_hint.unwrap_or(asked).to_ascii_lowercase();
    let mut ranked: Vec<(usize, &str)> = keys
        .iter()
        .map(|&k| (edit_distance(k, &query), k))
        .collect();
    ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let near: Vec<&str> = ranked.into_iter().take(4).map(|(_, n)| n).collect();
    let next = match alias_hint {
        Some(right) => format!(
            "use \"{right}\" instead of \"{asked}\"; allowed keys for {}: {}",
            op.name,
            keys.join(", ")
        ),
        None => format!("nearest keys for {}: {}", op.name, near.join(", ")),
    };
    Error::new(
        Failure::Refused,
        "knob.unknown",
        format!("operator \"{}\" has no key \"{asked}\"", op.name),
        next,
    )
}

/// Validates a time parameter (`land`, `at`) and returns its JSON representation (number for
/// seconds/frames, string for strike expressions so it moves with the strike).
fn parse_time_value(_key: &str, raw: &str, time: Option<&FilmTime>) -> Result<Value, Error> {
    let when = moment(raw, time)?;
    if let Some(film_time) = time {
        // Verify strike name exists and lies within 32-bit tick bounds.
        when.resolve(&film_time.strikes)?;
    }
    if when.strike.is_some() {
        Ok(Value::String(when.to_string()))
    } else if let Ok(sec) = raw.trim().parse::<f64>()
        && sec.is_finite()
    {
        Ok(clean_number(sec))
    } else {
        Ok(clean_number(when.plus.seconds()))
    }
}

fn clean_number(x: f64) -> Value {
    if (x - x.round()).abs() < 1e-9 && x.abs() < 1e15 {
        Value::from(x.round() as i64)
    } else {
        let rounded = (x * 1e6).round() / 1e6;
        Value::from(rounded + 0.0)
    }
}

fn parse_setting_value(key: &str, raw_json: &Value, knob: &Knob) -> Result<Setting, Error> {
    let parsed = match (&knob.range, &knob.default) {
        (Range::Words(words), _) => {
            let word = raw_json
                .as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| raw_json.to_string());
            if !words.iter().any(|w| w.as_ref() == word) {
                let query = word.to_ascii_lowercase();
                let mut ranked: Vec<(usize, &str)> = words
                    .iter()
                    .map(|w| (edit_distance(w.as_ref(), &query), w.as_ref()))
                    .collect();
                ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                let near: Vec<&str> = ranked.into_iter().take(3).map(|(_, w)| w).collect();
                return Err(Error::new(
                    Failure::Refused,
                    "knob.outside",
                    format!("\"{key}\" cannot be \"{word}\""),
                    format!("nearest choices: {}", near.join(", ")),
                ));
            }
            Setting::Word(word.into())
        }
        (Range::Numbers(_), Some(Setting::Three(_))) => {
            let Some(arr) = raw_json.as_array().filter(|a| a.len() == 3) else {
                return Err(Error::new(
                    Failure::Refused,
                    "knob.outside",
                    format!("\"{key}\" needs three numbers [x, y, z], got {raw_json}"),
                    format!("write {key}=[0,0,12] ({})", knob.allowed()),
                ));
            };
            let mut v = [0.0f32; 3];
            for (slot, item) in v.iter_mut().zip(arr) {
                let Some(n) = item.as_f64().filter(|x| x.is_finite()) else {
                    return Err(Error::new(
                        Failure::Refused,
                        "knob.outside",
                        format!("\"{key}\" must contain finite numbers, got {raw_json}"),
                        format!("write {key}=[0,0,12] ({})", knob.allowed()),
                    ));
                };
                *slot = n as f32;
            }
            Setting::Three(v)
        }
        _ => {
            let Some(n) = raw_json.as_f64().filter(|x| x.is_finite()) else {
                return Err(Error::new(
                    Failure::Refused,
                    "knob.outside",
                    format!("\"{key}\" needs a number, got {raw_json}"),
                    format!(
                        "allowed: {} (default {})",
                        knob.allowed(),
                        knob.default
                            .as_ref()
                            .map(|d| d.to_string())
                            .unwrap_or_default()
                    ),
                ));
            };
            Setting::Number(n as f32)
        }
    };
    knob.setting(Some(parsed))
}

fn setting_to_json(setting: &Setting) -> Value {
    let f = |x: f32| {
        let s = x.to_string();
        s.parse::<f64>().map_or(Value::Null, clean_number)
    };
    match setting {
        Setting::Number(x) => f(*x),
        Setting::Three([x, y, z]) => json!([f(*x), f(*y), f(*z)]),
        Setting::Word(w) => Value::String(w.to_string()),
    }
}

fn parse_pairs_value(raw: &Value) -> Result<Vec<[u32; 2]>, Error> {
    let Some(arr) = raw.as_array() else {
        return Err(Error::new(
            Failure::Refused,
            "knob.outside",
            format!("\"pairs\" must be a list of [id_a, id_b] pairs, got {raw}"),
            "write pairs=[[1,2],[3,4]]",
        ));
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(pair) = item.as_array().filter(|p| p.len() == 2) else {
            return Err(Error::new(
                Failure::Refused,
                "knob.outside",
                format!("each entry in \"pairs\" must be [id_a, id_b], got {item}"),
                "write pairs=[[1,2],[3,4]]",
            ));
        };
        let (Some(a), Some(b)) = (pair[0].as_u64(), pair[1].as_u64()) else {
            return Err(Error::new(
                Failure::Refused,
                "knob.outside",
                format!("piece ids in \"pairs\" must be whole numbers, got {item}"),
                "write pairs=[[1,2],[3,4]]",
            ));
        };
        out.push([a as u32, b as u32]);
    }
    Ok(out)
}

/// Parsed motion arguments split cleanly into operator `set` parameters and per-element attributes.
#[derive(Default, Clone)]
struct ParsedArgs {
    op_set: Map<String, Value>,
    from: Option<[f32; 3]>,
    spin: Option<[f32; 3]>,
    lift: Option<f32>,
    spread: Option<f64>,
    offset: Option<[f32; 3]>,
    speed: Option<[f32; 3]>,
    tumble: Option<[f32; 3]>,
    to: Option<[f32; 3]>,
    turn: Option<f32>,
    pairs: Option<Vec<[u32; 2]>>,
}

fn parse_one_kv(
    op: &Operator,
    key: &str,
    raw_text: &str,
    time: Option<&FilmTime>,
    out: &mut ParsedArgs,
) -> Result<(), Error> {
    let attrs = attr_knobs(op.name.as_str());
    if op.name.as_str() == "swap" && key == "pairs" {
        let val = value_of(key, raw_text)?;
        out.pairs = Some(parse_pairs_value(&val)?);
        return Ok(());
    }
    if let Some(op_knob) = op.knobs.iter().find(|k| k.name == key) {
        let param_kind = op
            .parameters
            .get(&Name::new(key).expect("valid knob name"))
            .copied();
        if param_kind == Some(ParameterKind::Time) {
            let val = parse_time_value(key, raw_text, time)?;
            out.op_set.insert(key.to_owned(), val);
            return Ok(());
        }
        let val = value_of(key, raw_text)?;
        let setting = parse_setting_value(key, &val, op_knob)?;
        out.op_set.insert(key.to_owned(), setting_to_json(&setting));
        return Ok(());
    }
    if let Some(attr_knob) = attrs.iter().find(|k| k.name == key) {
        let val = value_of(key, raw_text)?;
        let setting = parse_setting_value(key, &val, attr_knob)?;
        match (key, setting) {
            ("from", Setting::Three(v)) => out.from = Some(v),
            ("spin", Setting::Three(v)) => out.spin = Some(v),
            ("lift", Setting::Number(x)) => out.lift = Some(x),
            ("spread", Setting::Number(x)) => out.spread = Some(f64::from(x)),
            ("offset", Setting::Three(v)) => out.offset = Some(v),
            ("speed", Setting::Three(v)) => out.speed = Some(v),
            ("tumble", Setting::Three(v)) => out.tumble = Some(v),
            ("to", Setting::Three(v)) => out.to = Some(v),
            ("turn", Setting::Number(x)) => out.turn = Some(x),
            _ => unreachable!("attr_knobs shapes match"),
        }
        return Ok(());
    }
    Err(nearest_key_error(op, key))
}

#[derive(Debug, Clone)]
enum TargetKind {
    Solid(String),
    PartOrRepeat(String),
    TableObject(String),
}

impl TargetKind {
    fn name(&self) -> &str {
        match self {
            Self::Solid(n) | Self::PartOrRepeat(n) | Self::TableObject(n) => n,
        }
    }
}

struct ResolvedTarget {
    is_group: bool,
    members: Vec<TargetKind>,
}

fn find_object_index(scene: &Value, name: &str) -> Option<usize> {
    scene
        .get("objects")
        .and_then(Value::as_array)?
        .iter()
        .position(|o| o.get("name").and_then(Value::as_str) == Some(name))
}

fn classify_object(scene: &Value, name: &str) -> Result<TargetKind, Error> {
    let idx = find_object_index(scene, name).ok_or_else(|| {
        let mut known: Vec<&str> = scene["objects"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|o| o["name"].as_str())
            .collect();
        known.extend(
            scene["groups"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|g| g["name"].as_str()),
        );
        Error::new(
            Failure::NotFound,
            "scene.unknown_name",
            format!(
                "no object or group \"{name}\"; nearest: {}",
                nearest_names(name, known, 4).join(", ")
            ),
            "rendom scene show",
        )
    })?;
    let obj = &scene["objects"][idx];
    if obj.get("part").is_some() || obj.get("repeat").is_some() {
        return Ok(TargetKind::PartOrRepeat(name.to_owned()));
    }
    let kind = obj
        .pointer("/build/kind")
        .and_then(Value::as_str)
        .unwrap_or("solid");
    match kind {
        "solid" => Ok(TargetKind::Solid(name.to_owned())),
        "pieces" | "points" => Ok(TargetKind::TableObject(name.to_owned())),
        other => Err(Error::new(
            Failure::Refused,
            "scene.invalid_value",
            format!("\"{name}\" has build kind \"{other}\", which cannot carry motion operators"),
            "choose a solid box, group, part, repeat, or pieces/points object",
        )),
    }
}

fn resolve_target(scene: &Value, target: &str) -> Result<ResolvedTarget, Error> {
    if target.contains('/') {
        rendom_parts::guard(scene, target)?;
    }
    if find_object_index(scene, target).is_some() {
        return Ok(ResolvedTarget {
            is_group: false,
            members: vec![classify_object(scene, target)?],
        });
    }
    if let Some(groups) = scene.get("groups").and_then(Value::as_array)
        && groups
            .iter()
            .any(|g| g.get("name").and_then(Value::as_str) == Some(target))
    {
        let mut out = Vec::new();
        let mut visited_groups = BTreeSet::new();
        let mut seen_objects = BTreeSet::new();
        expand_group_members(
            scene,
            target,
            &mut visited_groups,
            &mut seen_objects,
            &mut out,
        )?;
        if out.is_empty() {
            return Err(Error::new(
                Failure::Refused,
                "scene.invalid_value",
                format!("group \"{target}\" has no objects to move"),
                "add objects to the group first",
            ));
        }
        return Ok(ResolvedTarget {
            is_group: true,
            members: out,
        });
    }
    // Not an object or group -> emit nearest name error.
    Err(classify_object(scene, target).unwrap_err())
}

fn expand_group_members(
    scene: &Value,
    group_name: &str,
    visited: &mut BTreeSet<String>,
    seen_objects: &mut BTreeSet<String>,
    out: &mut Vec<TargetKind>,
) -> Result<(), Error> {
    if !visited.insert(group_name.to_owned()) {
        return Ok(());
    }
    let Some(group) = scene
        .get("groups")
        .and_then(Value::as_array)
        .and_then(|gs| gs.iter().find(|g| g["name"] == group_name))
    else {
        return Ok(());
    };
    for member in group["members"].as_array().into_iter().flatten() {
        let Some(mname) = member.as_str() else {
            continue;
        };
        if find_object_index(scene, mname).is_some() {
            if seen_objects.insert(mname.to_owned()) {
                out.push(classify_object(scene, mname)?);
            }
        } else if scene["groups"]
            .as_array()
            .is_some_and(|gs| gs.iter().any(|g| g["name"] == mname))
        {
            expand_group_members(scene, mname, visited, seen_objects, out)?;
        }
    }
    Ok(())
}

fn rotate_z(v: [f32; 3], deg: f32) -> [f32; 3] {
    if deg == 0.0 {
        return v;
    }
    let rad = deg.to_radians();
    let (s, c) = rad.sin_cos();
    [v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2]]
}

fn round3(v: [f32; 3]) -> Value {
    let f = |x: f32| clean_number((f64::from(x) * 1e4).round() / 1e4);
    json!([f(v[0]), f(v[1]), f(v[2])])
}

fn round4(v: [f32; 4]) -> Value {
    let f = |x: f32| clean_number((f64::from(x) * 1e5).round() / 1e5);
    json!([f(v[0]), f(v[1]), f(v[2]), f(v[3])])
}

fn pick_node_name(
    existing_ops: &[Value],
    requested: Option<&str>,
    op_name: &str,
) -> Result<String, Error> {
    let taken = |n: &str| {
        existing_ops
            .iter()
            .any(|node| node.get("name").and_then(Value::as_str) == Some(n))
    };
    if let Some(req) = requested {
        Name::new(req)?;
        if taken(req) {
            return Err(Error::new(
                Failure::Conflict,
                "operator.node_twice",
                format!("a motion node called \"{req}\" already exists here"),
                "pick another --name, or change it with `rendom scene motion set`",
            ));
        }
        return Ok(req.to_owned());
    }
    let base = default_node_name(op_name);
    if !taken(base) {
        return Ok(base.to_owned());
    }
    for n in 2..=99 {
        let cand = format!("{base}_{n}");
        if !taken(&cand) {
            return Ok(cand);
        }
    }
    Err(Error::new(
        Failure::Refused,
        "operator.node_twice",
        "too many motion nodes with the same base name",
        "pass --name NAME",
    ))
}

/// Ensures every required operator parameter (e.g. `land` or `at`) was provided.
fn check_required_params(op: &Operator, parsed: &ParsedArgs) -> Result<(), Error> {
    for knob in &op.knobs {
        if knob.default.is_none() && !parsed.op_set.contains_key(knob.name.as_ref()) {
            return Err(Error::new(
                Failure::Refused,
                "operator.parameter",
                format!(
                    "operator \"{}\" needs \"{}\" ({})",
                    op.name, knob.name, knob.see
                ),
                format!(
                    "add {}=1.0 or {}=STRIKE (for example {}=beat)",
                    knob.name, knob.name, knob.name
                ),
            ));
        }
    }
    Ok(())
}

/// Applies one operator addition onto a solid object (`build.extra` + `build.operators`).
fn apply_add_to_solid(
    obj: &mut Value,
    op: &Operator,
    node_name: &str,
    parsed: &ParsedArgs,
    arrive_ticks: i32,
    fall_after_ticks: i32,
    group_swap: Option<([f32; 3], Turn)>,
) {
    let yaw = obj.get("yaw").and_then(Value::as_f64).unwrap_or(0.0) as f32;
    let build = obj
        .as_object_mut()
        .expect("object")
        .entry("build")
        .or_insert_with(|| json!({"kind": "solid"}));
    if !build.is_object() {
        *build = json!({"kind": "solid"});
    }
    let bmap = build.as_object_mut().expect("build object");
    bmap.entry("kind").or_insert_with(|| json!("solid"));

    let extra = bmap
        .entry("extra")
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .expect("extra object");

    match op.name.as_str() {
        "arrival" => {
            let from_world = parsed.from.unwrap_or([0.0, 0.0, 12.0]);
            let from_obj = rotate_z(from_world, -yaw);
            let spin = parsed.spin.unwrap_or([0.0, 0.0, 0.0]);
            let lift = parsed.lift.unwrap_or(0.0);
            extra.insert("start_place".into(), json!({"vec3": [round3(from_obj)]}));
            extra.insert("spin".into(), json!({"vec3": [round3(spin)]}));
            extra.insert(
                "lift".into(),
                json!({"f32": [clean_number(f64::from(lift))]}),
            );
            extra.insert("arrive".into(), json!({"i32": [arrive_ticks]}));
        }
        "hang" => {
            let offset = parsed.offset.unwrap_or([0.0, 0.0, 2.0]);
            extra.insert("hang_offset".into(), json!({"vec3": [round3(offset)]}));
        }
        "fall" => {
            let speed = parsed.speed.unwrap_or([0.0, 0.0, 0.0]);
            let tumble = parsed.tumble.unwrap_or([0.0, 0.0, 0.0]);
            extra.insert("fall_after".into(), json!({"i32": [fall_after_ticks]}));
            extra.insert("fall_speed".into(), json!({"vec3": [round3(speed)]}));
            extra.insert("tumble".into(), json!({"vec3": [round3(tumble)]}));
        }
        "swap" => {
            let (to_world, rel_turn) = if let Some((delta_world, turn_q)) = group_swap {
                (parsed.to.unwrap_or(delta_world), turn_q)
            } else {
                let to_world = parsed.to.unwrap_or([0.0, 0.0, 0.0]);
                let turn_deg = parsed.turn.unwrap_or(0.0);
                (
                    to_world,
                    turn_around([0.0, 0.0, 1.0], turn_deg.to_radians()),
                )
            };
            let to_obj = rotate_z(to_world, -yaw);
            extra.insert("swap_place".into(), json!({"vec3": [round3(to_obj)]}));
            extra.insert("swap_turn".into(), json!({"turn": [round4(rel_turn)]}));
        }
        "grow" => {
            extra.insert("arrive".into(), json!({"i32": [arrive_ticks]}));
        }
        _ => {}
    }

    if extra.is_empty() {
        bmap.remove("extra");
    }

    let ops_arr = bmap
        .entry("operators")
        .or_insert_with(|| json!([]))
        .as_array_mut()
        .expect("operators array");
    let mut node = json!({
        "name": node_name,
        "operator": op.name.as_str(),
    });
    if let Some(prev) = ops_arr
        .last()
        .and_then(|n| n.get("name"))
        .and_then(Value::as_str)
    {
        node["inputs"] = json!([prev]);
    }
    if !parsed.op_set.is_empty() {
        node["set"] = Value::Object(parsed.op_set.clone());
    }
    ops_arr.push(node);
}

/// Applies one operator addition onto a part/repeat object (`obj["motion"]`).
fn apply_add_to_part_or_repeat(
    obj: &mut Value,
    op: &Operator,
    node_name: &str,
    parsed: &ParsedArgs,
    arrive_ticks: i32,
    fall_after_ticks: i32,
    repeat_spread: Option<f64>,
) {
    let motion = obj
        .as_object_mut()
        .expect("object")
        .entry("motion")
        .or_insert_with(|| json!({}));
    if !motion.is_object() {
        *motion = json!({});
    }
    let mmap = motion.as_object_mut().expect("motion object");
    if let Some(spread) = repeat_spread.filter(|s| *s > 0.0) {
        mmap.insert("spread".into(), clean_number(spread));
    }

    let extra = mmap
        .entry("extra")
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .expect("extra object");

    match op.name.as_str() {
        "arrival" => {
            let from_world = parsed.from.unwrap_or([0.0, 0.0, 12.0]);
            let spin = parsed.spin.unwrap_or([0.0, 0.0, 0.0]);
            let lift = parsed.lift.unwrap_or(0.0);
            extra.insert("start_place".into(), json!({"vec3": [round3(from_world)]}));
            extra.insert("spin".into(), json!({"vec3": [round3(spin)]}));
            extra.insert(
                "lift".into(),
                json!({"f32": [clean_number(f64::from(lift))]}),
            );
            extra.insert("arrive".into(), json!({"i32": [arrive_ticks]}));
        }
        "hang" => {
            let offset = parsed.offset.unwrap_or([0.0, 0.0, 2.0]);
            extra.insert("hang_offset".into(), json!({"vec3": [round3(offset)]}));
        }
        "fall" => {
            let speed = parsed.speed.unwrap_or([0.0, 0.0, 0.0]);
            let tumble = parsed.tumble.unwrap_or([0.0, 0.0, 0.0]);
            extra.insert("fall_after".into(), json!({"i32": [fall_after_ticks]}));
            extra.insert("fall_speed".into(), json!({"vec3": [round3(speed)]}));
            extra.insert("tumble".into(), json!({"vec3": [round3(tumble)]}));
        }
        "swap" => {
            let to_world = parsed.to.unwrap_or([0.0, 0.0, 0.0]);
            let turn_deg = parsed.turn.unwrap_or(0.0);
            let rel_turn = turn_around([0.0, 0.0, 1.0], turn_deg.to_radians());
            extra.insert("swap_place".into(), json!({"vec3": [round3(to_world)]}));
            extra.insert("swap_turn".into(), json!({"turn": [round4(rel_turn)]}));
        }
        "grow" => {
            extra.insert("arrive".into(), json!({"i32": [arrive_ticks]}));
        }
        _ => {}
    }

    if extra.is_empty() {
        mmap.remove("extra");
    }

    let ops_arr = mmap
        .entry("operators")
        .or_insert_with(|| json!([]))
        .as_array_mut()
        .expect("operators array");
    let mut node = json!({
        "name": node_name,
        "operator": op.name.as_str(),
    });
    if let Some(prev) = ops_arr
        .last()
        .and_then(|n| n.get("name"))
        .and_then(Value::as_str)
    {
        node["inputs"] = json!([prev]);
    }
    if !parsed.op_set.is_empty() {
        node["set"] = Value::Object(parsed.op_set.clone());
    }
    ops_arr.push(node);
}

/// Applies an operator addition onto a `pieces`/`points` table object NON-DESTRUCTIVELY:
/// `build.table` (`made_by`, `file`, or inline table) is NEVER rewritten or detached. Instead,
/// operators go into `build.operators` and motion column overrides (`from`, `spin`, `lift`,
/// `spread`, `offset`, `speed`, `tumble`, `to`, `turn`, `pairs`) live alongside `build` in
/// `object.motion`, where `rendom-parts` lays them over the table in memory every time the table
/// is loaded (including `--dry-run`, scaling, and rebuilding via `table make`).
/// `size`: that of the object in metres, for the air that `drift` fills.
fn apply_add_to_table_object(
    size: Option<[f32; 3]>,
    after: &mut Value,
    obj_name: &str,
    op: &Operator,
    node_name: &str,
    parsed: &ParsedArgs,
) {
    let idx = find_object_index(after, obj_name).expect("verified object");
    update_table_motion_overlay(&mut after["objects"][idx], parsed);

    let ops_arr = after["objects"][idx]["build"]
        .as_object_mut()
        .expect("build object")
        .entry("operators")
        .or_insert_with(|| json!([]))
        .as_array_mut()
        .expect("operators array");
    let mut node = json!({
        "name": node_name,
        "operator": op.name.as_str(),
    });
    if let Some(prev) = ops_arr
        .last()
        .and_then(|n| n.get("name"))
        .and_then(Value::as_str)
    {
        node["inputs"] = json!([prev]);
    }
    let mut op_set = parsed.op_set.clone();
    if op.name.as_str() == "drift" {
        // the air is that of the object, and grains vanish in its outer twentieth
        let size = size.unwrap_or([20.0; 3]);
        let thin = size.iter().copied().fold(f32::INFINITY, f32::min);
        op_set.entry("air").or_insert_with(|| round3(size));
        op_set
            .entry("edge")
            .or_insert_with(|| clean_number(f64::from((0.05 * thin).clamp(0.001, 1000.0))));
    }
    if !op_set.is_empty() {
        node["set"] = Value::Object(op_set);
    }
    ops_arr.push(node);
}

/// Writes any user-supplied motion overlay fields (`from`, `spin`, `lift`, `spread`, `offset`,
/// `speed`, `tumble`, `to`, `turn`, `pairs`) into `obj["motion"]` without touching `build.table`.
fn update_table_motion_overlay(obj: &mut Value, parsed: &ParsedArgs) {
    let has_any = parsed.from.is_some()
        || parsed.spin.is_some()
        || parsed.lift.is_some()
        || parsed.spread.is_some()
        || parsed.offset.is_some()
        || parsed.speed.is_some()
        || parsed.tumble.is_some()
        || parsed.to.is_some()
        || parsed.turn.is_some()
        || parsed.pairs.is_some();
    if !has_any {
        return;
    }
    let motion = obj
        .as_object_mut()
        .expect("object")
        .entry("motion")
        .or_insert_with(|| json!({}));
    if !motion.is_object() {
        *motion = json!({});
    }
    let mmap = motion.as_object_mut().expect("motion object");
    if let Some(v) = parsed.from {
        mmap.insert("from".into(), round3(v));
    }
    if let Some(v) = parsed.spin {
        mmap.insert("spin".into(), round3(v));
    }
    if let Some(l) = parsed.lift {
        mmap.insert("lift".into(), clean_number(f64::from(l)));
    }
    if let Some(s) = parsed.spread {
        mmap.insert("spread".into(), clean_number(s));
    }
    if let Some(v) = parsed.offset {
        mmap.insert("offset".into(), round3(v));
    }
    if let Some(v) = parsed.speed {
        mmap.insert("speed".into(), round3(v));
    }
    if let Some(v) = parsed.tumble {
        mmap.insert("tumble".into(), round3(v));
    }
    if let Some(v) = parsed.to {
        mmap.insert("to".into(), round3(v));
    }
    if let Some(t) = parsed.turn {
        mmap.insert("turn".into(), clean_number(f64::from(t)));
    }
    if let Some(pairs) = &parsed.pairs {
        let arr: Vec<Value> = pairs.iter().map(|&[a, b]| json!([a, b])).collect();
        mmap.insert("pairs".into(), Value::Array(arr));
    }
}

/// Automatically picks an off-screen `from` offset (`[dx, dy, dz]` metres from each stone's rest
/// place) for multi-piece `arrival` objects when the caller did not specify `from` and the
/// builder's own start positions would sit inside the camera picture. Returns `Some((from, note))`
/// when an off-screen `from` was applied to `after`.
fn auto_place_offscreen_arrival(
    after: &mut Value,
    scene_path: &Path,
    strikes: &Strikes,
    time: &FilmTime,
    target_name: &str,
    op: &Operator,
    node_name: &str,
    in_memory_tables: &BTreeMap<String, Table>,
) -> Result<Option<([f32; 3], String)>, Error> {
    let Some(idx) = find_object_index(after, target_name) else {
        return Ok(None);
    };
    let kind = after["objects"][idx]
        .pointer("/build/kind")
        .and_then(Value::as_str)
        .unwrap_or("solid");
    if !matches!(kind, "pieces" | "points") {
        return Ok(None);
    }

    let laid_now = Laid::of_with_tables(after, scene_path, strikes, in_memory_tables.clone())?;
    let Some(obj) = laid_now.solved.scene.object(target_name) else {
        return Ok(None);
    };
    let row_count = obj.pieces().map(|(t, _)| t.rows()).unwrap_or(0);
    if row_count <= 1 {
        return Ok(None);
    }

    let (initial_report, _) = analyze_motion(&laid_now, time, target_name, Some(op))?;
    if initial_report["start_screen"]["in_frame"] == "no"
        && initial_report["seen_by_camera"] == true
    {
        return Ok(None);
    }

    // Estimate camera frustum size at the object's depth to propose clean, minimal off-screen
    // start offsets: prefer straight above the top edge, else right, left, or behind camera.
    let aspect = laid_now.solved.scene.frame[0] as f32 / laid_now.solved.scene.frame[1] as f32;
    let eval_tick = Tick(
        initial_report["first_moving_frame"]
            .as_u64()
            .map(|f| time.rate.frame_to_tick(f as i64).0)
            .unwrap_or(0)
            .clamp(0, time.end.0.saturating_sub(1)),
    );
    let cam = state_at(&laid_now.solved.scene, strikes, eval_tick)
        .ok()
        .or_else(|| {
            laid_now
                .solved
                .scene
                .shots
                .first()
                .and_then(|s| s.from.resolve(strikes).ok())
                .and_then(|t| state_at(&laid_now.solved.scene, strikes, t).ok())
        })
        .map(|s| s.camera);

    let (z_base, x_base) = if let Some(cam) = cam {
        let dx = obj.at[0] - cam.pos[0];
        let dy = obj.at[1] - cam.pos[1];
        let dz = obj.at[2] - cam.pos[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(2.0);
        let half_h = dist * (cam.vfov.to_radians() * 0.5).tan();
        let half_w = half_h * aspect;
        let zb = (half_h + obj.size[2] + 2.0).max(4.0);
        let xb = (half_w + obj.size[0].max(obj.size[1]) + 2.0).max(4.0);
        (zb, xb)
    } else {
        (
            (obj.size[2] * 2.0 + 4.0).max(8.0),
            (obj.size[0] * 2.0 + 4.0).max(8.0),
        )
    };

    let round_half = |v: f32| (v * 2.0).ceil() * 0.5;
    let mut candidates: Vec<([f32; 3], &'static str)> = Vec::new();
    for m in [0.7f32, 0.85, 1.0, 1.25, 1.6, 2.2, 3.0] {
        candidates.push(([0.0, 0.0, round_half(z_base * m)], "above"));
    }
    for m in [1.0f32, 1.5, 2.2, 3.0] {
        let x = round_half(x_base * m);
        let z = round_half(z_base * 0.25);
        candidates.push(([x, 0.0, z], "to the right"));
        candidates.push(([-x, 0.0, z], "to the left"));
        candidates.push(([0.0, x, z], "away from the camera"));
    }

    let prev_motion = after["objects"][idx].get("motion").cloned();
    for (cand, dir_label) in candidates {
        let m = after["objects"][idx]
            .as_object_mut()
            .expect("object")
            .entry("motion")
            .or_insert_with(|| json!({}));
        if !m.is_object() {
            *m = json!({});
        }
        m.as_object_mut()
            .expect("motion map")
            .insert("from".into(), round3(cand));

        let Ok(laid_try) =
            Laid::of_with_tables(after, scene_path, strikes, in_memory_tables.clone())
        else {
            continue;
        };
        let Ok((rep, _)) = analyze_motion(&laid_try, time, target_name, Some(op)) else {
            continue;
        };
        if rep["start_screen"]["in_frame"] == "no" && rep["seen_by_camera"] == true {
            let note = format!(
                "stones start {} ({} m from rest, from=[{},{},{}]) outside the picture; change with rendom scene motion set {}.{}.from [X,Y,Z]",
                dir_label,
                (cand[0] * cand[0] + cand[1] * cand[1] + cand[2] * cand[2])
                    .sqrt()
                    .round(),
                cand[0],
                cand[1],
                cand[2],
                target_name,
                node_name,
            );
            return Ok(Some((cand, note)));
        }
    }

    // Restore if no candidate succeeded (for example, flight entirely outside the shot).
    match prev_motion {
        Some(prev) => {
            after["objects"][idx]["motion"] = prev;
        }
        None => {
            if let Some(map) = after["objects"][idx].as_object_mut() {
                map.remove("motion");
            }
        }
    }
    Ok(None)
}

/// Shared entry point used by `rendom table make --builtin ... --land T` so `--land T` and
/// `rendom scene motion add TARGET arrival land=T` share one implementation, one motion layout,
/// automatic off-screen start placement, and in-memory dry-run validation.
pub(crate) fn apply_arrival_for_table_make(
    scene_path: &Path,
    after: &mut Value,
    target: &str,
    land_raw: &str,
    flight: f64,
    time_opt: Option<&FilmTime>,
    in_memory_tables: &BTreeMap<String, Table>,
) -> Result<(Value, Vec<Error>), Error> {
    let op = find_operator("arrival")?;
    let mut parsed = ParsedArgs::default();
    parse_one_kv(&op, "land", land_raw, time_opt, &mut parsed)?;
    parse_one_kv(&op, "flight", &flight.to_string(), time_opt, &mut parsed)?;
    check_required_params(&op, &parsed)?;

    let idx = find_object_index(after, target).expect("verified object");
    // Replace any existing `fly` arrival node when re-running `table make --builtin --land`.
    if let Some(ops) = after["objects"][idx]
        .pointer_mut("/build/operators")
        .and_then(Value::as_array_mut)
    {
        ops.retain(|n| n.get("name").and_then(Value::as_str) != Some("fly"));
    }
    apply_add_to_table_object(None, after, target, &op, "fly", &parsed);

    let strikes = time_opt.map(|t| t.strikes.clone()).unwrap_or_default();
    let laid_probe = Laid::of_with_tables(after, scene_path, &strikes, in_memory_tables.clone())?;
    let time = match time_opt {
        Some(t) => t.clone(),
        None => synthesize_time(&laid_probe)?,
    };

    // Auto-place stones outside the picture if the object has no explicit `from` already.
    let has_explicit_from = after["objects"][idx].pointer("/motion/from").is_some();
    let auto_placed = if !has_explicit_from {
        auto_place_offscreen_arrival(
            after,
            scene_path,
            &strikes,
            &time,
            target,
            &op,
            "fly",
            in_memory_tables,
        )?
    } else {
        None
    };

    let laid_after = Laid::of_with_tables(after, scene_path, &strikes, in_memory_tables.clone())?;
    let (mut report, warns) = analyze_motion(&laid_after, &time, target, Some(&op))?;
    report["node"] = json!("fly");
    if let Some((from_v, note)) = auto_placed {
        report["auto_from"] = round3(from_v);
        report["start_note"] = json!(note);
    }
    Ok((report, warns))
}

fn synthesize_time(laid: &Laid) -> Result<FilmTime, Error> {
    let strikes = Strikes::default();
    let mut end = Tick(0);
    for shot in &laid.solved.scene.shots {
        end = end.max(shot.to.resolve(&strikes)?);
    }
    if end.0 <= 0 {
        end = Tick::from_seconds(2.0);
    }
    Ok(FilmTime {
        rate: FrameRate::new(24, 1)?,
        end,
        strikes,
    })
}

/// Synthesizes a 24 fps timeline covering all shots when no clock/time file exists yet.
fn effective_time(words: &Words, laid: &Laid) -> Result<FilmTime, Error> {
    if let Some(time) = words.time()? {
        return Ok(time);
    }
    let strikes = Strikes::default();
    let mut end = Tick(0);
    for shot in &laid.solved.scene.shots {
        end = end.max(shot.to.resolve(&strikes)?);
    }
    if end.0 <= 0 {
        end = Tick::from_seconds(2.0);
    }
    Ok(FilmTime {
        rate: FrameRate::new(24, 1)?,
        end,
        strikes,
    })
}

/// Computes exact moving frame range, starting screen position, camera visibility, and warnings
/// (`motion.start_in_frame`, `motion.never_seen`) for `target_name` on the solved scene.
fn analyze_motion(
    laid: &Laid,
    time: &FilmTime,
    target_name: &str,
    primary_op: Option<&Operator>,
) -> Result<(Value, Vec<Error>), Error> {
    let scene = &laid.solved.scene;
    let total_frames = time.rate.tick_to_frame(time.end).max(1) as u32;
    let aspect = scene.frame[0] as f32 / scene.frame[1] as f32;

    // Collect every solved object belonging to `target_name` (group, part/repeat, or single object).
    let group_members = laid
        .solved
        .group_members
        .iter()
        .find(|(g, _)| g.as_str() == target_name)
        .map(|(_, ms)| ms);
    let objects: Vec<&Object> = scene
        .objects
        .iter()
        .filter(|obj| match group_members {
            Some(ms) => ms.contains(&obj.name),
            None => {
                obj.name.as_str() == target_name || laid.owner(obj.name.as_str()) == target_name
            }
        })
        .collect();

    let mut min_start_tick: Option<i64> = None;
    let mut max_end_tick: Option<i64> = None;
    let mut rest_tick_all: Option<i64> = None;
    let mut all_have_rest = true;
    let mut has_arrival_away = false;
    let mut moving_objects: Vec<(&Object, Table, &rendom_motion::Graph)> = Vec::new();

    for obj in &objects {
        let points = || obj.points().map(|(table, graph)| (thinned(&table), graph));
        let Some((table, graph)) = obj.pieces().or_else(points) else {
            continue;
        };
        if graph.nodes.is_empty() || table.rows() == 0 {
            continue;
        }
        let (win_start, win_end, win_rest, arrival_away) =
            operator_window(&table, graph, &time.strikes, time.end.0)?;
        if let Some(s) = win_start {
            min_start_tick = Some(min_start_tick.map_or(s, |cur| cur.min(s)));
        }
        if let Some(e) = win_end {
            max_end_tick = Some(max_end_tick.map_or(e, |cur| cur.max(e)));
        }
        match win_rest {
            Some(r) => rest_tick_all = Some(rest_tick_all.map_or(r, |cur| cur.max(r))),
            None => all_have_rest = false,
        }
        has_arrival_away |= arrival_away;
        moving_objects.push((obj, table, graph));
    }

    if moving_objects.is_empty() {
        return Ok((
            json!({
                "target": target_name,
                "moving_frames": 0,
                "first_moving_frame": null,
                "last_moving_frame": null,
                "at_rest_from_frame": null,
                "start_screen": null,
                "seen_by_camera": false,
                "warnings": [],
            }),
            Vec::new(),
        ));
    }

    let win_start = min_start_tick.unwrap_or(0);
    let win_end = max_end_tick.unwrap_or(time.end.0);

    // Find first and last frame within [0, total_frames) where the motion is actively moving.
    let mut first_moving: Option<u32> = None;
    let mut last_moving: Option<u32> = None;
    for f in 0..total_frames {
        let t = time.rate.frame_to_tick(i64::from(f)).0;
        let active = if win_end > win_start {
            // For arrival/grow/strike/swap: strictly inside (start, end), or at t==start if start==0 and noise.
            let is_continuous = moving_objects.iter().any(|(_, _, g)| {
                g.nodes
                    .iter()
                    .any(|n| matches!(n.operator.as_str(), "noise" | "drift"))
            });
            if is_continuous {
                t >= win_start && t < win_end
            } else {
                t > win_start && t < win_end
            }
        } else {
            false
        };
        if active {
            if first_moving.is_none() {
                first_moving = Some(f);
            }
            last_moving = Some(f);
        }
    }

    let moving_frames = match (first_moving, last_moving) {
        (Some(a), Some(b)) => b - a + 1,
        _ => 0,
    };
    let at_rest_from_frame = if all_have_rest {
        rest_tick_all.map(|t| time.rate.tick_to_frame(Tick(t)))
    } else {
        None
    };

    // Helper: sample world boxes of moving objects at a given tick (capped to <=64 pieces per object).
    let boxes_at = |tick: Tick| -> Vec<WorldBox> {
        let mut boxes = Vec::new();
        for (obj, table, graph) in &moving_objects {
            if table.is_points() {
                let nows =
                    points_at(table, obj.id(), graph, &time.strikes, tick).unwrap_or_default();
                boxes.extend(
                    nows.iter()
                        .filter(|now| now.radius > 0.0)
                        .map(|now| WorldBox {
                            middle: now.place,
                            turn: [0.0, 0.0, 0.0, 1.0],
                            size: [2.0 * now.radius; 3],
                        }),
                );
                continue;
            }
            let Ok(rests) = table.pieces(obj.id()) else {
                continue;
            };
            // where simulated pieces fall is known after the bake; until then: where they come loose
            let loose = simulate::fall(graph, &time.strikes)
                .ok()
                .flatten()
                .map(|fall| fall.at);
            let tick = loose.map_or(tick, |at| tick.min(at));
            let Ok(nows) = pieces_at(table, obj.id(), graph, &time.strikes, tick) else {
                continue;
            };
            let stride = (nows.len() / 64).max(1);
            for i in (0..nows.len()).step_by(stride) {
                let now = &nows[i];
                if now.size.iter().all(|&s| s > 1e-5) {
                    boxes.push(WorldBox {
                        middle: rests[i].middle(now),
                        turn: now.turn,
                        size: now.size,
                    });
                }
            }
        }
        boxes
    };

    // Start screen position: evaluated right at the start of the flight (or frame 0 if takeoff < 0).
    let start_eval_tick = Tick(win_start.clamp(0, time.end.0.saturating_sub(1)));
    let start_camera = state_at(scene, &time.strikes, start_eval_tick)
        .ok()
        .or_else(|| {
            scene
                .shots
                .first()
                .and_then(|s| s.from.resolve(&time.strikes).ok())
                .and_then(|t| state_at(scene, &time.strikes, t).ok())
        })
        .map(|s| s.camera);

    let start_boxes = boxes_at(start_eval_tick);
    let start_screen_box: Option<ScreenBox> = start_camera
        .as_ref()
        .and_then(|cam| project_boxes_camera(&start_boxes, cam, aspect));
    let start_in_frame = match start_screen_box {
        None => "no",
        Some(sb) => classify_screen_box(sb),
    };
    let start_screen_json = match start_screen_box {
        Some(sb) => json!({
            "x0": (sb.x0 * 10.0).round() / 10.0,
            "y0": (sb.y0 * 10.0).round() / 10.0,
            "x1": (sb.x1 * 10.0).round() / 10.0,
            "y1": (sb.y1 * 10.0).round() / 10.0,
            "in_frame": start_in_frame,
        }),
        None => json!({"in_frame": "no", "note": "behind camera"}),
    };

    // Check camera visibility across moving frames!
    let mut seen_frames = 0u32;
    let mut sampled_frames = 0u32;
    if let (Some(first), Some(last)) = (first_moving, last_moving) {
        let span = (last - first + 1) as usize;
        let step = (span / 32).max(1);
        let mut frames_to_check: Vec<u32> = (first..=last).step_by(step).collect();
        if frames_to_check.last() != Some(&last) {
            frames_to_check.push(last);
        }
        for f in frames_to_check {
            sampled_frames += 1;
            let tick = time.rate.frame_to_tick(i64::from(f));
            let Ok(state) = state_at(scene, &time.strikes, tick) else {
                continue;
            };
            let boxes = boxes_at(tick);
            if boxes.iter().any(|b| {
                project_boxes_camera(&[*b], &state.camera, aspect)
                    .is_some_and(|sb| classify_screen_box(sb) != "no")
            }) {
                seen_frames += 1;
            }
        }
    }
    let seen_by_camera = seen_frames > 0;

    let mut warnings = Vec::new();
    if has_arrival_away && start_in_frame != "no" {
        let where_text = match start_screen_box {
            Some(sb) => format!(
                "x {:.1}..{:.1}, y {:.1}..{:.1} at frame {}",
                sb.x0,
                sb.x1,
                sb.y0,
                sb.y1,
                time.rate.tick_to_frame(start_eval_tick)
            ),
            None => "inside the picture".to_owned(),
        };
        warnings.push(Error::new(
            Failure::Refused,
            "motion.start_in_frame",
            format!(
                "\"{target_name}\" starts inside the picture ({where_text}); it will pop or wait in plain sight before flying"
            ),
            format!(
                "increase `from` so it starts outside the edges (x < 0 or x > 100, or y < 0): rendom scene motion set {target_name}.fly.from [25,0,15]"
            ),
        ));
    }
    if !seen_by_camera {
        let detail = if moving_frames == 0 {
            format!(
                "\"{target_name}\" has no moving frames inside the film (0f..{}f)",
                total_frames - 1
            )
        } else {
            format!(
                "\"{target_name}\" is never seen by the camera while moving (frames {}f..={}f all lie outside the picture or outside any shot)",
                first_moving.unwrap_or(0),
                last_moving.unwrap_or(0)
            )
        };
        warnings.push(Error::new(
            Failure::Refused,
            "motion.never_seen",
            detail,
            "check `land`/`at` against the shot times, or bring `from` and the camera closer together",
        ));
    }

    let mut report = json!({
        "target": target_name,
        "first_moving_frame": first_moving,
        "last_moving_frame": last_moving,
        "at_rest_from_frame": at_rest_from_frame,
        "moving_frames": moving_frames,
        "start_screen": start_screen_json,
        "seen_by_camera": seen_by_camera,
        "seen_frames": seen_frames,
        "sampled_frames": sampled_frames,
        "warnings": warnings,
    });
    if let Some(op) = primary_op {
        report["operator"] = json!(op.name.as_str());
        report["units"] = units_map(op);
    }
    Ok((tidy(report), warnings))
}

/// A few rows out of millions of points: enough to say where they are.
fn thinned(table: &Table) -> Table {
    fn some<T: Copy>(values: &[T], step: usize) -> Vec<T> {
        values.iter().step_by(step).copied().collect()
    }
    let step = (table.rows() / 64).max(1);
    let columns = table.columns.iter().map(|(name, column)| {
        let column = match column {
            Column::U32(v) => Column::U32(some(v, step)),
            Column::I32(v) => Column::I32(some(v, step)),
            Column::F32(v) => Column::F32(some(v, step)),
            Column::Vec3(v) => Column::Vec3(some(v, step)),
            Column::Vec4(v) => Column::Vec4(some(v, step)),
            Column::Turn(v) => Column::Turn(some(v, step)),
        };
        (name.clone(), column)
    });
    Table {
        columns: columns.collect(),
    }
}

fn classify_screen_box(sb: ScreenBox) -> &'static str {
    if sb.x1 <= 0.0 || sb.x0 >= 100.0 || sb.y1 <= 0.0 || sb.y0 >= 100.0 {
        "no"
    } else if sb.x0 >= 0.0 && sb.x1 <= 100.0 && sb.y0 >= 0.0 && sb.y1 <= 100.0 {
        "yes"
    } else {
        "part"
    }
}

/// Computes `(start_tick, end_tick, rest_tick, has_arrival_away)` for one object's operator graph.
fn operator_window(
    table: &Table,
    graph: &rendom_motion::Graph,
    strikes: &Strikes,
    film_end: i64,
) -> Result<(Option<i64>, Option<i64>, Option<i64>, bool), Error> {
    let engine = engine_operators();
    let mut start: Option<i64> = None;
    let mut end: Option<i64> = None;
    let mut rest: Option<i64> = None;
    let mut arrival_away = false;

    let resolve_time = |node: &rendom_motion::Node, key: &str| -> Result<i64, Error> {
        let k = Name::new(key).expect("valid key");
        match node.set.get(&k) {
            Some(rendom_motion::operator::Value::Time(when)) => Ok(when.resolve(strikes)?.0),
            Some(rendom_motion::operator::Value::Number(sec)) => Ok(Tick::from_seconds(*sec).0),
            _ => Ok(0),
        }
    };
    let resolve_span = |node: &rendom_motion::Node, key: &str, default_s: f64| -> i64 {
        let k = Name::new(key).expect("valid key");
        let secs = match node.set.get(&k) {
            Some(rendom_motion::operator::Value::Number(sec)) => *sec,
            _ => default_s,
        };
        Tick::from_seconds(secs).0
    };

    for node in &graph.nodes {
        let op_name = node.operator.as_str();
        if !engine.iter().any(|o| o.name.as_str() == op_name) {
            start = Some(start.map_or(0, |s| s.min(0)));
            end = Some(film_end);
            rest = None;
            continue;
        }
        match op_name {
            "arrival" => {
                let land = resolve_time(node, "land")?;
                let flight = resolve_span(node, "flight", 0.62);
                let arrive = table.i32s("arrive").unwrap_or(&[]);
                let min_a = arrive.iter().copied().min().unwrap_or(0) as i64;
                let max_a = arrive.iter().copied().max().unwrap_or(0) as i64;
                let s = land + min_a - flight;
                let e = land + max_a;
                start = Some(start.map_or(s, |cur| cur.min(s)));
                end = Some(end.map_or(e, |cur| cur.max(e)));
                rest = Some(e);
                if let (Some(starts), Some(rests)) =
                    (table.vec3s("start_place"), table.vec3s("rest_place"))
                    && starts.iter().zip(rests).any(|(a, b)| {
                        (a[0] - b[0]).abs() > 1e-3
                            || (a[1] - b[1]).abs() > 1e-3
                            || (a[2] - b[2]).abs() > 1e-3
                    })
                {
                    arrival_away = true;
                }
            }
            "grow" => {
                let land = resolve_time(node, "land")?;
                let flight = resolve_span(node, "flight", 1.0);
                let arrive = table.i32s("arrive").unwrap_or(&[]);
                let min_a = arrive.iter().copied().min().unwrap_or(0) as i64;
                let max_a = arrive.iter().copied().max().unwrap_or(0) as i64;
                let s = land + min_a - flight;
                let e = land + max_a;
                start = Some(start.map_or(s, |cur| cur.min(s)));
                end = Some(end.map_or(e, |cur| cur.max(e)));
                rest = Some(e);
            }
            "strike" => {
                let land = resolve_time(node, "land")?;
                let flight = resolve_span(node, "flight", 0.4);
                let s = land - flight;
                start = Some(start.map_or(s, |cur| cur.min(s)));
                end = Some(land);
                rest = Some(land);
            }
            "swap" => {
                let land = resolve_time(node, "land")?;
                let flight = resolve_span(node, "flight", 1.0);
                let s = land - flight;
                start = Some(start.map_or(s, |cur| cur.min(s)));
                end = Some(end.map_or(land, |cur| cur.max(land)));
                rest = Some(land);
            }
            "stop" => {
                let at = resolve_time(node, "at")?;
                end = Some(end.map_or(at, |cur| cur.min(at)));
                rest = Some(at);
            }
            "hang" => {
                let at = resolve_time(node, "at")?;
                start = Some(start.map_or(at, |cur| cur.min(at)));
                end = Some(film_end);
                rest = None;
            }
            "fall" => {
                let at = resolve_time(node, "at")?;
                let after = table.i32s("fall_after").unwrap_or(&[]);
                let min_a = after.iter().copied().min().unwrap_or(0) as i64;
                let s = at + min_a;
                start = Some(start.map_or(s, |cur| cur.min(s)));
                end = Some(film_end);
                rest = None;
            }
            "simulate" => {
                let at = resolve_time(node, "at")?;
                let seconds = resolve_span(node, "seconds", 0.0);
                start = Some(start.map_or(at, |cur| cur.min(at)));
                end = Some(if seconds > 0 {
                    (at + seconds).min(film_end)
                } else {
                    film_end
                });
                rest = None;
            }
            "noise" | "drift" => {
                start = Some(start.map_or(0, |cur| cur.min(0)));
                end = Some(film_end);
                rest = None;
            }
            _ => {}
        }
    }

    Ok((start, end, rest, arrival_away))
}

fn operators_array<'a>(obj: &'a Value) -> &'a [Value] {
    obj.pointer("/build/operators")
        .or_else(|| obj.pointer("/motion/operators"))
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[])
}

/// Computes group swap pairs `(delta_world, relative_turn)` for adjacent solid members when
/// `scene motion add GROUP swap land=...` is called without `to`.
fn compute_group_swaps(laid: &Laid, members: &[TargetKind]) -> Vec<Option<([f32; 3], Turn)>> {
    let mut out = vec![None; members.len()];
    if members.len() < 2 {
        return out;
    }
    let scene = &laid.solved.scene;
    let mut i = 0;
    while i + 1 < members.len() {
        if let (Some(a), Some(b)) = (
            scene.object(members[i].name()),
            scene.object(members[i + 1].name()),
        ) {
            let da = [b.at[0] - a.at[0], b.at[1] - a.at[1], b.at[2] - a.at[2]];
            let db = [a.at[0] - b.at[0], a.at[1] - b.at[1], a.at[2] - b.at[2]];
            let qa = turn_around([0.0, 0.0, 1.0], (b.yaw - a.yaw).to_radians());
            let qb = turn_around([0.0, 0.0, 1.0], (a.yaw - b.yaw).to_radians());
            out[i] = Some((da, qa));
            out[i + 1] = Some((db, qb));
        }
        i += 2;
    }
    out
}

pub fn add(words: &Words) -> Answer {
    if words.plain.len() < 2 {
        return Err(words.wrong(
            "give TARGET OPERATOR [KEY=VALUE...], e.g. lantern arrival land=beat from=[6,-4,12]",
        ));
    }
    let target = words.plain[0].clone();
    let op_name = words.plain[1].clone();
    let kv_words = words.plain[2..].to_vec();
    let requested_node = words.get("--name").map(str::to_owned);
    let op = find_operator(&op_name)?;
    let time_opt = words.time()?;

    let mut parsed = ParsedArgs::default();
    for pair in &kv_words {
        let (k, v) = pair.split_once('=').ok_or_else(|| {
            words.wrong(format!(
                "\"{pair}\" is not KEY=VALUE (for example land=beat flight=0.8)"
            ))
        })?;
        parse_one_kv(&op, k.trim(), v.trim(), time_opt.as_ref(), &mut parsed)?;
    }
    check_required_params(&op, &parsed)?;

    let scene_path = words.scene();
    let dry_run = words.has("--dry-run");
    let motion_warnings_cell = std::cell::RefCell::new(Vec::<Error>::new());
    let motion_mid_frame_cell = std::cell::RefCell::new(None::<u32>);

    let answer = perform("motion add", words, false, |scene| {
        let resolved = resolve_target(scene, &target)?;
        let mut after = scene.clone();
        let strikes = time_opt
            .as_ref()
            .map(|t| t.strikes.clone())
            .unwrap_or_default();
        let laid_before = Laid::of(scene, &scene_path, &strikes)?;

        let member_count = resolved.members.len();
        let group_spread = if resolved.is_group {
            parsed.spread.unwrap_or(0.0)
        } else {
            0.0
        };
        let group_swaps = if resolved.is_group && op.name.as_str() == "swap" && parsed.to.is_none()
        {
            compute_group_swaps(&laid_before, &resolved.members)
        } else {
            vec![None; member_count]
        };

        // Pick one consistent node name across all members of a group.
        let first_idx = find_object_index(&after, resolved.members[0].name()).expect("exists");
        let node_name = pick_node_name(
            operators_array(&after["objects"][first_idx]),
            requested_node.as_deref(),
            op.name.as_str(),
        )?;

        let mut notes = Vec::new();
        for (i, member) in resolved.members.iter().enumerate() {
            let arrive_ticks = if resolved.is_group && member_count > 1 && group_spread > 0.0 {
                -((group_spread * TICKS_PER_SECOND as f64 * (member_count - 1 - i) as f64
                    / (member_count - 1) as f64)
                    .round() as i32)
            } else {
                0
            };
            let fall_after_ticks = if resolved.is_group && member_count > 1 && group_spread > 0.0 {
                (group_spread * TICKS_PER_SECOND as f64 * i as f64 / (member_count - 1) as f64)
                    .round() as i32
            } else {
                0
            };
            let idx = find_object_index(&after, member.name()).expect("exists");
            match member {
                TargetKind::Solid(_) => {
                    apply_add_to_solid(
                        &mut after["objects"][idx],
                        &op,
                        &node_name,
                        &parsed,
                        arrive_ticks,
                        fall_after_ticks,
                        group_swaps[i],
                    );
                }
                TargetKind::PartOrRepeat(_) => {
                    let repeat_spread = if !resolved.is_group {
                        parsed.spread
                    } else {
                        None
                    };
                    apply_add_to_part_or_repeat(
                        &mut after["objects"][idx],
                        &op,
                        &node_name,
                        &parsed,
                        arrive_ticks,
                        fall_after_ticks,
                        repeat_spread,
                    );
                }
                TargetKind::TableObject(name) => {
                    apply_add_to_table_object(
                        laid_before
                            .solved
                            .scene
                            .object(name)
                            .map(|object| object.size),
                        &mut after,
                        name,
                        &op,
                        &node_name,
                        &parsed,
                    );
                }
            }
        }

        let laid_initial = Laid::of(&after, &scene_path, &strikes)?;
        let time = effective_time(words, &laid_initial)?;
        let mut auto_from: Option<([f32; 3], String)> = None;
        if op.name.as_str() == "arrival" && parsed.from.is_none() {
            for member in &resolved.members {
                if let TargetKind::TableObject(name) = member
                    && let Some(chosen) = auto_place_offscreen_arrival(
                        &mut after,
                        &scene_path,
                        &strikes,
                        &time,
                        name,
                        &op,
                        &node_name,
                        &BTreeMap::new(),
                    )?
                {
                    notes.push(chosen.1.clone());
                    if auto_from.is_none() {
                        auto_from = Some(chosen);
                    }
                }
            }
        }

        let laid_after = Laid::of(&after, &scene_path, &strikes)?;
        let (mut report, warns) = analyze_motion(&laid_after, &time, &target, Some(&op))?;
        report["node"] = json!(node_name);
        if op.name.as_str() == simulate::SIMULATE {
            for one in simulations(&laid_after.solved.scene, &time.strikes)? {
                let behind = left_behind(&laid_after.solved.scene, &one);
                if let Some(note) = behind["note"].as_str() {
                    notes.push(note.to_owned());
                }
            }
            notes.push("nothing is drawn after this moment until it is baked: rendom bake".into());
        }
        if let Some((from_v, note)) = auto_from {
            report["auto_from"] = round3(from_v);
            report["start_note"] = json!(note);
        }
        if !notes.is_empty() {
            report["notes"] = json!(notes);
        }
        if let (Some(a), Some(b)) = (
            report["first_moving_frame"].as_u64(),
            report["last_moving_frame"].as_u64(),
        ) {
            motion_mid_frame_cell.replace(Some(((a + b) / 2) as u32));
        }
        motion_warnings_cell.replace(warns);

        let mut more = Map::new();
        more.insert("motion".into(), report);
        Ok(Made {
            ops: sections(scene, &after),
            of_present: true,
            more,
        })
    });

    finish_motion_answer(
        answer,
        &target,
        motion_warnings_cell.into_inner(),
        motion_mid_frame_cell.into_inner(),
        dry_run,
    )
}

fn finish_motion_answer(
    answer: Answer,
    target: &str,
    warnings: Vec<Error>,
    mid_frame: Option<u32>,
    dry_run: bool,
) -> Answer {
    let (mut data, mut next) = answer?;
    if !warnings.is_empty() {
        let list = data["check"]
            .as_object_mut()
            .expect("check object")
            .entry("warnings")
            .or_insert_with(|| json!([]));
        if let Some(arr) = list.as_array_mut() {
            for w in warnings {
                arr.push(json!(w));
            }
        }
    }
    if !dry_run && data["noop"] != true {
        if data["motion"]["operator"] == simulate::SIMULATE {
            next.insert(0, "rendom bake".into());
        } else if let Some(mid) = mid_frame {
            next.insert(0, format!("rendom frame --at {mid}f --out out/mid.png"));
        }
        next.push(format!("rendom scene motion show {target}"));
    }
    Ok((data, next))
}

/// Parses `TARGET.NODE.KEY` against the scene's targets and motion nodes.
fn split_motion_path(scene: &Value, path: &str) -> Result<(String, String, String), Error> {
    let parts: Vec<&str> = path.split('.').collect();
    if parts.len() < 3 {
        return Err(Error::new(
            Failure::Usage,
            "cli.usage",
            format!(
                "\"{path}\" must have the form TARGET.NODE.KEY (for example lantern.fly.flight)"
            ),
            "write TARGET.NODE.KEY VALUE, e.g. rendom scene motion set lantern.fly.flight 0.5",
        ));
    }
    let target = parts[0].to_owned();
    let key = parts.last().unwrap().to_string();
    let node = parts[1..parts.len() - 1].join(".");
    // Verify target exists so typos get nearest-name hints immediately.
    resolve_target(scene, &target)?;
    Ok((target, node, key))
}

fn find_node_operator(obj: &Value, target_label: &str, node_name: &str) -> Result<Operator, Error> {
    let nodes = operators_array(obj);
    if let Some(node) = nodes
        .iter()
        .find(|n| n.get("name").and_then(Value::as_str) == Some(node_name))
    {
        let op_name = node
            .get("operator")
            .and_then(Value::as_str)
            .unwrap_or_default();
        return find_operator(op_name);
    }
    let known: Vec<&str> = nodes
        .iter()
        .filter_map(|n| n.get("name").and_then(Value::as_str))
        .collect();
    if known.is_empty() {
        return Err(Error::new(
            Failure::NotFound,
            "scene.unknown_name",
            format!("\"{target_label}\" has no motion yet"),
            format!("add one first: rendom scene motion add {target_label} arrival land=1.0"),
        ));
    }
    let near = nearest_names(node_name, known.iter().copied(), 3);
    Err(Error::new(
        Failure::NotFound,
        "scene.unknown_name",
        format!(
            "\"{target_label}\" has no motion node \"{node_name}\"; nearest: {}",
            near.join(", ")
        ),
        format!("rendom scene motion show {target_label}"),
    ))
}

pub fn set(words: &Words) -> Answer {
    let mut pairs: Vec<(String, String)> = Vec::new();
    let mut plain = words.plain.iter();
    while let Some(path) = plain.next() {
        let (path, value) = match path.split_once('=') {
            Some((p, v)) => (p.to_owned(), v.to_owned()),
            None => {
                let value = plain
                    .next()
                    .ok_or_else(|| words.wrong(format!("{path} has no value")))?;
                (path.clone(), value.clone())
            }
        };
        pairs.push((path, value));
    }
    if pairs.is_empty() {
        return Err(words.wrong(
            "give TARGET.NODE.KEY VALUE, e.g. rendom scene motion set lantern.fly.flight 0.5",
        ));
    }

    let time_opt = words.time()?;
    let scene_path = words.scene();
    let dry_run = words.has("--dry-run");
    let first_target = pairs[0].0.split('.').next().unwrap_or_default().to_owned();
    let motion_warnings_cell = std::cell::RefCell::new(Vec::<Error>::new());
    let motion_mid_frame_cell = std::cell::RefCell::new(None::<u32>);

    let answer = perform("motion set", words, false, |scene| {
        let mut after = scene.clone();
        let strikes = time_opt
            .as_ref()
            .map(|t| t.strikes.clone())
            .unwrap_or_default();

        // Group edits by (target, node) so multiple keys on one node apply cleanly together.
        let mut grouped: Vec<(String, String, Operator, ParsedArgs)> = Vec::new();
        for (path, raw_val) in &pairs {
            let (target, node_name, key) = split_motion_path(&after, path)?;
            let resolved = resolve_target(&after, &target)?;
            let first_idx = find_object_index(&after, resolved.members[0].name()).expect("exists");
            let op = find_node_operator(&after["objects"][first_idx], &target, &node_name)?;
            if let Some(entry) = grouped
                .iter_mut()
                .find(|(t, n, _, _)| t == &target && n == &node_name)
            {
                parse_one_kv(&op, &key, raw_val, time_opt.as_ref(), &mut entry.3)?;
            } else {
                let mut parsed = ParsedArgs::default();
                parse_one_kv(&op, &key, raw_val, time_opt.as_ref(), &mut parsed)?;
                grouped.push((target, node_name, op, parsed));
            }
        }

        let mut primary_op: Option<Operator> = None;
        for (target, node_name, op, parsed) in &grouped {
            if primary_op.is_none() {
                primary_op = Some(op.clone());
            }
            let resolved = resolve_target(&after, target)?;
            let member_count = resolved.members.len();

            for (i, member) in resolved.members.iter().enumerate() {
                let idx = find_object_index(&after, member.name()).expect("exists");
                match member {
                    TargetKind::Solid(_) => {
                        let yaw = after["objects"][idx]
                            .get("yaw")
                            .and_then(Value::as_f64)
                            .unwrap_or(0.0) as f32;
                        update_node_set(
                            &mut after["objects"][idx],
                            "/build/operators",
                            node_name,
                            &parsed.op_set,
                        )?;
                        if let Some(extra) = after["objects"][idx]
                            .pointer_mut("/build/extra")
                            .and_then(Value::as_object_mut)
                        {
                            apply_extra_updates(
                                extra,
                                yaw,
                                op.name.as_str(),
                                parsed,
                                resolved.is_group,
                                i,
                                member_count,
                                true,
                            );
                        }
                    }
                    TargetKind::PartOrRepeat(_) => {
                        update_node_set(
                            &mut after["objects"][idx],
                            "/motion/operators",
                            node_name,
                            &parsed.op_set,
                        )?;
                        if let Some(spread) = parsed.spread
                            && !resolved.is_group
                            && let Some(mmap) = after["objects"][idx]
                                .get_mut("motion")
                                .and_then(Value::as_object_mut)
                        {
                            mmap.insert("spread".into(), clean_number(spread));
                        }
                        if let Some(extra) = after["objects"][idx]
                            .pointer_mut("/motion/extra")
                            .and_then(Value::as_object_mut)
                        {
                            apply_extra_updates(
                                extra,
                                0.0,
                                op.name.as_str(),
                                parsed,
                                resolved.is_group,
                                i,
                                member_count,
                                false,
                            );
                        }
                    }
                    TargetKind::TableObject(_) => {
                        update_node_set(
                            &mut after["objects"][idx],
                            "/build/operators",
                            node_name,
                            &parsed.op_set,
                        )?;
                        update_table_motion_overlay(&mut after["objects"][idx], parsed);
                    }
                }
            }
        }

        let laid_after = Laid::of(&after, &scene_path, &strikes)?;
        let time = effective_time(words, &laid_after)?;
        let (report, warns) =
            analyze_motion(&laid_after, &time, &first_target, primary_op.as_ref())?;
        if let (Some(a), Some(b)) = (
            report["first_moving_frame"].as_u64(),
            report["last_moving_frame"].as_u64(),
        ) {
            motion_mid_frame_cell.replace(Some(((a + b) / 2) as u32));
        }
        motion_warnings_cell.replace(warns);

        let mut more = Map::new();
        more.insert("motion".into(), report);
        Ok(Made {
            ops: sections(scene, &after),
            of_present: true,
            more,
        })
    });

    finish_motion_answer(
        answer,
        &first_target,
        motion_warnings_cell.into_inner(),
        motion_mid_frame_cell.into_inner(),
        dry_run,
    )
}

fn update_node_set(
    obj: &mut Value,
    ptr: &str,
    node_name: &str,
    op_set: &Map<String, Value>,
) -> Result<(), Error> {
    if op_set.is_empty() {
        return Ok(());
    }
    let Some(nodes) = obj.pointer_mut(ptr).and_then(Value::as_array_mut) else {
        return Ok(());
    };
    if let Some(node) = nodes
        .iter_mut()
        .find(|n| n.get("name").and_then(Value::as_str) == Some(node_name))
        && let Some(nmap) = node.as_object_mut()
    {
        let set = nmap
            .entry("set")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .expect("set object");
        for (k, v) in op_set {
            set.insert(k.clone(), v.clone());
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_extra_updates(
    extra: &mut Map<String, Value>,
    yaw: f32,
    op_name: &str,
    parsed: &ParsedArgs,
    is_group: bool,
    member_idx: usize,
    member_count: usize,
    rotate_places: bool,
) {
    if let Some(from) = parsed.from {
        let v = if rotate_places {
            rotate_z(from, -yaw)
        } else {
            from
        };
        extra.insert("start_place".into(), json!({"vec3": [round3(v)]}));
    }
    if let Some(spin) = parsed.spin {
        extra.insert("spin".into(), json!({"vec3": [round3(spin)]}));
    }
    if let Some(lift) = parsed.lift {
        extra.insert(
            "lift".into(),
            json!({"f32": [clean_number(f64::from(lift))]}),
        );
    }
    if let Some(offset) = parsed.offset {
        extra.insert("hang_offset".into(), json!({"vec3": [round3(offset)]}));
    }
    if let Some(speed) = parsed.speed {
        extra.insert("fall_speed".into(), json!({"vec3": [round3(speed)]}));
    }
    if let Some(tumble) = parsed.tumble {
        extra.insert("tumble".into(), json!({"vec3": [round3(tumble)]}));
    }
    if let Some(to) = parsed.to {
        let v = if rotate_places {
            rotate_z(to, -yaw)
        } else {
            to
        };
        extra.insert("swap_place".into(), json!({"vec3": [round3(v)]}));
    }
    if let Some(turn) = parsed.turn {
        let q = turn_around([0.0, 0.0, 1.0], turn.to_radians());
        extra.insert("swap_turn".into(), json!({"turn": [round4(q)]}));
    }
    if let Some(spread) = parsed.spread
        && is_group
        && member_count > 1
    {
        if matches!(op_name, "arrival" | "grow") {
            let ticks =
                -((spread * TICKS_PER_SECOND as f64 * (member_count - 1 - member_idx) as f64
                    / (member_count - 1) as f64)
                    .round() as i32);
            extra.insert("arrive".into(), json!({"i32": [ticks]}));
        } else if op_name == "fall" {
            let ticks = (spread * TICKS_PER_SECOND as f64 * member_idx as f64
                / (member_count - 1) as f64)
                .round() as i32;
            extra.insert("fall_after".into(), json!({"i32": [ticks]}));
        }
    }
}

pub fn rm(words: &Words) -> Answer {
    if words.plain.is_empty() || words.plain.len() > 2 {
        return Err(words.wrong("give TARGET [NODE], e.g. rendom scene motion rm lantern"));
    }
    let (target, node_opt) = if words.plain.len() == 2 {
        (words.plain[0].clone(), Some(words.plain[1].clone()))
    } else if let Some((t, n)) = words.plain[0].split_once('.') {
        (t.to_owned(), Some(n.to_owned()))
    } else {
        (words.plain[0].clone(), None)
    };

    perform("motion rm", words, false, |scene| {
        let resolved = resolve_target(scene, &target)?;
        let mut after = scene.clone();

        if let Some(node_name) = &node_opt {
            let first_idx = find_object_index(&after, resolved.members[0].name()).expect("exists");
            find_node_operator(&after["objects"][first_idx], &target, node_name)?;
        }

        for member in &resolved.members {
            let idx = find_object_index(&after, member.name()).expect("exists");
            match member {
                TargetKind::Solid(_) => {
                    remove_motion_from_solid(&mut after["objects"][idx], node_opt.as_deref());
                }
                TargetKind::PartOrRepeat(_) => {
                    remove_motion_from_part(&mut after["objects"][idx], node_opt.as_deref());
                }
                TargetKind::TableObject(_) => {
                    remove_motion_from_table_obj(&mut after["objects"][idx], node_opt.as_deref());
                }
            }
        }

        Ok(Made {
            ops: sections(scene, &after),
            of_present: true,
            more: Map::new(),
        })
    })
}

fn remove_node_from_list(nodes: &mut Vec<Value>, node_name: &str) {
    let Some(pos) = nodes
        .iter()
        .position(|n| n.get("name").and_then(Value::as_str) == Some(node_name))
    else {
        return;
    };
    let removed_inputs = nodes[pos].get("inputs").cloned();
    nodes.remove(pos);
    for node in nodes.iter_mut().skip(pos) {
        if let Some(inputs) = node.get_mut("inputs").and_then(Value::as_array_mut)
            && inputs.iter().any(|i| i.as_str() == Some(node_name))
        {
            match &removed_inputs {
                Some(Value::Array(prev)) if !prev.is_empty() => *inputs = prev.clone(),
                _ => inputs.retain(|i| i.as_str() != Some(node_name)),
            }
            if inputs.is_empty()
                && let Some(map) = node.as_object_mut()
            {
                map.remove("inputs");
            }
        }
    }
}

fn remove_motion_from_solid(obj: &mut Value, node_opt: Option<&str>) {
    let Some(bmap) = obj.get_mut("build").and_then(Value::as_object_mut) else {
        return;
    };
    if let Some(node_name) = node_opt {
        if let Some(ops) = bmap.get_mut("operators").and_then(Value::as_array_mut) {
            remove_node_from_list(ops, node_name);
            if ops.is_empty() {
                bmap.remove("operators");
            }
        }
    } else {
        bmap.remove("operators");
    }
    let no_ops = bmap
        .get("operators")
        .and_then(Value::as_array)
        .is_none_or(Vec::is_empty);
    if no_ops {
        if let Some(extra) = bmap.get_mut("extra").and_then(Value::as_object_mut) {
            for col in MOTION_EXTRA_COLUMNS {
                extra.remove(*col);
            }
            if extra.is_empty() {
                bmap.remove("extra");
            }
        }
        if bmap.len() <= 1
            && bmap.get("kind").and_then(Value::as_str) == Some("solid")
            && let Some(omap) = obj.as_object_mut()
        {
            omap.remove("build");
        }
    }
}

fn remove_motion_from_part(obj: &mut Value, node_opt: Option<&str>) {
    let Some(omap) = obj.as_object_mut() else {
        return;
    };
    if let Some(node_name) = node_opt {
        if let Some(mmap) = omap.get_mut("motion").and_then(Value::as_object_mut)
            && let Some(ops) = mmap.get_mut("operators").and_then(Value::as_array_mut)
        {
            remove_node_from_list(ops, node_name);
            if ops.is_empty() {
                omap.remove("motion");
            }
        }
    } else {
        omap.remove("motion");
    }
}

fn remove_motion_from_table_obj(obj: &mut Value, node_opt: Option<&str>) {
    let Some(omap) = obj.as_object_mut() else {
        return;
    };
    if let Some(bmap) = omap.get_mut("build").and_then(Value::as_object_mut) {
        if let Some(node_name) = node_opt {
            if let Some(ops) = bmap.get_mut("operators").and_then(Value::as_array_mut) {
                remove_node_from_list(ops, node_name);
                if ops.is_empty() {
                    bmap.remove("operators");
                }
            }
        } else {
            bmap.remove("operators");
        }
    }
    let no_ops = omap
        .get("build")
        .and_then(|b| b.get("operators"))
        .and_then(Value::as_array)
        .is_none_or(Vec::is_empty);
    if no_ops {
        omap.remove("motion");
    }
}

pub fn show(words: &Words) -> Answer {
    if words.plain.len() > 1 {
        return Err(words.wrong("one target name at a time, or none for every moving thing"));
    }
    let path = words.scene();
    let time_opt = words.time()?;
    let strikes = time_opt
        .as_ref()
        .map(|t| t.strikes.clone())
        .unwrap_or_default();
    let laid = Laid::read(&path, &strikes)?;
    let time = effective_time(words, &laid)?;
    let written = &laid.written;

    if let Some(target) = words.plain.first() {
        let resolved = resolve_target(written, target)?;
        let mut nodes_out = Vec::new();
        let mut primary_op: Option<Operator> = None;
        let first_idx = find_object_index(written, resolved.members[0].name()).expect("exists");
        let first_obj = &written["objects"][first_idx];
        let yaw = first_obj.get("yaw").and_then(Value::as_f64).unwrap_or(0.0) as f32;
        let extra = first_obj
            .pointer("/build/extra")
            .or_else(|| first_obj.pointer("/motion/extra"))
            .and_then(Value::as_object);

        for node in operators_array(first_obj) {
            let op_name = node
                .get("operator")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let op = find_operator(op_name).ok();
            if primary_op.is_none() {
                primary_op = op.clone();
            }
            let mut info = json!({
                "name": node["name"],
                "operator": op_name,
                "set": node.get("set").cloned().unwrap_or_else(|| json!({})),
            });
            if let Some(inputs) = node.get("inputs") {
                info["inputs"] = inputs.clone();
            }
            if let Some(op) = &op {
                info["units"] = units_map(op);
            }
            let mut attrs = extra
                .map(|e| describe_extra(e, yaw, first_obj.get("motion").is_none(), op_name))
                .unwrap_or_default();
            if let Some(mmap) = first_obj.get("motion").and_then(Value::as_object) {
                for key in [
                    "from", "spin", "lift", "spread", "offset", "speed", "tumble", "to", "turn",
                    "pairs",
                ] {
                    if let Some(v) = mmap.get(key) {
                        attrs.insert(key.into(), v.clone());
                    }
                }
            }
            if !attrs.is_empty() {
                info["attributes"] = Value::Object(attrs);
            }
            if let Some(spread) = first_obj.pointer("/motion/spread") {
                info["spread"] = spread.clone();
            }
            nodes_out.push(info);
        }

        let (motion, _) = analyze_motion(&laid, &time, target, primary_op.as_ref())?;
        let mut data = json!({
            "target": target,
            "is_group": resolved.is_group,
            "members": resolved.members.iter().map(TargetKind::name).collect::<Vec<_>>(),
            "nodes": nodes_out,
            "motion": motion,
        });
        if nodes_out.is_empty() {
            data["note"] = json!(format!("\"{target}\" has no motion operators yet"));
        }
        let next = if let Some(first_node) = nodes_out.first().and_then(|n| n["name"].as_str()) {
            vec![
                format!("rendom scene motion set {target}.{first_node}.flight 0.5 --dry-run"),
                format!("rendom scene motion rm {target} --dry-run"),
            ]
        } else {
            vec![format!(
                "rendom scene motion add {target} arrival land=1.0 from=[12,0,12] --dry-run"
            )]
        };
        return Ok((tidy(data), next));
    }

    // No target given: list every moving object in the scene.
    let mut moving = Vec::new();
    for obj in written["objects"].as_array().into_iter().flatten() {
        let ops = operators_array(obj);
        if ops.is_empty() {
            continue;
        }
        let name = obj["name"].as_str().unwrap_or_default();
        let (motion, _) = analyze_motion(&laid, &time, name, None)?;
        let node_names: Vec<String> = ops
            .iter()
            .filter_map(|n| {
                Some(format!(
                    "{} ({})",
                    n["name"].as_str()?,
                    n["operator"].as_str()?
                ))
            })
            .collect();
        moving.push(json!({
            "object": name,
            "nodes": node_names,
            "first_moving_frame": motion["first_moving_frame"],
            "last_moving_frame": motion["last_moving_frame"],
            "seen_by_camera": motion["seen_by_camera"],
            "warnings": motion["warnings"],
        }));
    }
    let next = moving
        .first()
        .and_then(|m| m["object"].as_str())
        .map(|n| format!("rendom scene motion show {n}"))
        .unwrap_or_else(|| "rendom guide list operators".to_owned());
    Ok((tidy(json!({"moving": moving})), vec![next]))
}

fn describe_extra(
    extra: &Map<String, Value>,
    yaw: f32,
    rotate_places: bool,
    op_name: &str,
) -> Map<String, Value> {
    let mut out = Map::new();
    let vec3 = |col: &str| -> Option<[f32; 3]> {
        let row = extra
            .get(col)?
            .get("vec3")?
            .as_array()?
            .first()?
            .as_array()?;
        if row.len() != 3 {
            return None;
        }
        Some([
            row[0].as_f64()? as f32,
            row[1].as_f64()? as f32,
            row[2].as_f64()? as f32,
        ])
    };
    let f32_first =
        |col: &str| -> Option<f64> { extra.get(col)?.get("f32")?.as_array()?.first()?.as_f64() };
    match op_name {
        "arrival" => {
            if let Some(v) = vec3("start_place") {
                let world = if rotate_places { rotate_z(v, yaw) } else { v };
                out.insert("from".into(), round3(world));
            }
            if let Some(v) = vec3("spin") {
                out.insert("spin".into(), round3(v));
            }
            if let Some(l) = f32_first("lift") {
                out.insert("lift".into(), clean_number(l));
            }
        }
        "hang" => {
            if let Some(v) = vec3("hang_offset") {
                out.insert("offset".into(), round3(v));
            }
        }
        "fall" => {
            if let Some(v) = vec3("fall_speed") {
                out.insert("speed".into(), round3(v));
            }
            if let Some(v) = vec3("tumble") {
                out.insert("tumble".into(), round3(v));
            }
        }
        "swap" => {
            if let Some(v) = vec3("swap_place") {
                let world = if rotate_places { rotate_z(v, yaw) } else { v };
                out.insert("to".into(), round3(world));
            }
        }
        _ => {}
    }
    out
}
