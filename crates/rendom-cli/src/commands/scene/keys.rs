//! First-class CLI for object keyframes over time (`rendom scene motion keys|list|move|stretch|copy|delete|strip`).
//!
//! Uses the same `SceneStore` revisions and authors as all other `scene` commands so a live
//! `rendom play` window picks up changes automatically, and renders `rendom sheet`-style contact
//! strips with the 3D spline path drawn in so agents can judge motion without opening a window.

use super::change::{Made, perform, sections};
use crate::commands::draw::{film_time, open_gpu, render_frames, resolve_quality};
use crate::commands::play::path::ObjectPath;
use crate::commands::words::{Words, file, tidy};
use crate::commands::moment;
use crate::load::{self, Laid};
use rendom_core::{Error, Failure, FilmTime, Strikes, TICKS_PER_SECOND, Tick, When};
use rendom_layout::nearest_names;
use rendom_scene::{Ease, Object, ObjectKey, ObjectPose, Scene, authored_key_at, state_at, turn_from_angles};
use rendom_sheet::canvas::{Canvas, image_to_srgb_rgb8_bytes};
use rendom_sheet::font::Typeface;
use rendom_sheet::{ContactFrame, ContactSheetOptions, build_contact_sheet, write_sheet_png};
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};

type Answer = Result<(Value, Vec<String>), Error>;

fn usage_err(message: impl Into<String>, next: impl Into<String>) -> Error {
    Error::new(Failure::Usage, "cli.usage", message, next)
}

fn keys_err(message: impl Into<String>, next: impl Into<String>) -> Error {
    Error::new(Failure::Refused, "keys.invalid", message, next)
}

fn round_n(v: f64, places: i32) -> f64 {
    let f = 10_f64.powi(places);
    ((v * f).round() / f) + 0.0
}

fn round3(v: [f32; 3]) -> [f64; 3] {
    [
        round_n(f64::from(v[0]), 4),
        round_n(f64::from(v[1]), 4),
        round_n(f64::from(v[2]), 4),
    ]
}

fn ease_word(ease: Ease) -> &'static str {
    match ease {
        Ease::Line => "line",
        Ease::Hold => "hold",
        Ease::Smooth => "smooth",
        Ease::In => "in",
        Ease::Out => "out",
        Ease::Spline => "spline",
    }
}

fn parse_ease(raw: &str) -> Result<Ease, Error> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "line" | "even" => Ok(Ease::Line),
        "smooth" | "ease" => Ok(Ease::Smooth),
        "in" => Ok(Ease::In),
        "out" | "stop" => Ok(Ease::Out),
        "hold" => Ok(Ease::Hold),
        "spline" => Ok(Ease::Spline),
        other => Err(usage_err(
            format!("unknown ease \"{other}\""),
            "use ease=line, smooth, in, out, hold or spline",
        )),
    }
}

fn find_object_index(scene: &Value, name: &str) -> Result<usize, Error> {
    if let Some(idx) = scene
        .get("objects")
        .and_then(Value::as_array)
        .and_then(|arr| {
            arr.iter()
                .position(|o| o.get("name").and_then(Value::as_str) == Some(name))
        })
    {
        return Ok(idx);
    }
    let known: Vec<&str> = scene["objects"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|o| o["name"].as_str())
        .collect();
    Err(Error::new(
        Failure::NotFound,
        "scene.unknown_name",
        format!(
            "no object \"{name}\"; nearest: {}",
            nearest_names(name, known, 4).join(", ")
        ),
        "rendom scene show",
    ))
}

/// Why a name leads to no single body: nothing is called so, or it stands for several.
fn no_single(scene: &Value, name: &str) -> Error {
    match find_object_index(scene, name) {
        Err(error) => error,
        Ok(_) => keys_err(
            format!("\"{name}\" is built of a part or repeated, so it is several bodies, and keys move a single one"),
            format!("rendom scene split {name} --by NAME, or see its members: rendom scene show {name}"),
        ),
    }
}

fn parse_moment_token(raw: &str, time: &FilmTime, prev_tick: Option<Tick>) -> Result<When, Error> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(usage_err(
            "empty time in key specification",
            "write a time like 0s, 1.5s, 24f, f24, or a strike name",
        ));
    }
    // Relative time from previous key: `+0.5s`, `+12f`, `-0.2s`
    if let Some(prev) = prev_tick
        && (trimmed.starts_with('+') || trimmed.starts_with('-'))
    {
        let sign = if trimmed.starts_with('-') { -1i64 } else { 1i64 };
        let body = trimmed[1..].trim();
        let delta_ticks = parse_duration_ticks(body, time)?;
        return Ok(When::tick(Tick((prev.0 + sign * delta_ticks).max(0))));
    }
    // Accept `12s`, `13.5s`, `f24`, `24f`, `1.5`, `hit`, `hit+0.2s`, `hit-2f`.
    let normalized = normalize_moment_str(trimmed);
    let when = moment(&normalized, Some(time))?;
    when.resolve(&time.strikes)?;
    Ok(when)
}

fn normalize_moment_str(raw: &str) -> String {
    let s = raw.trim();
    // `f24` -> `24f`
    if let Some(rest) = s.strip_prefix('f').or_else(|| s.strip_prefix('F'))
        && !rest.is_empty()
        && rest.chars().all(|c| c.is_ascii_digit())
    {
        return format!("{rest}f");
    }
    // `12s` or `13.5s` -> `12` / `13.5`
    if let Some(rest) = s.strip_suffix('s').or_else(|| s.strip_suffix('S'))
        && rest.parse::<f64>().is_ok()
    {
        return rest.to_owned();
    }
    // `hit+0.2s` -> `hit+0.2`
    if let Some(pos) = s.rfind(['+', '-'])
        && pos > 0
        && let Some(rest) = s[pos + 1..].strip_suffix('s')
        && rest.parse::<f64>().is_ok()
    {
        return format!("{}{}", &s[..=pos], rest);
    }
    s.to_owned()
}

fn parse_duration_ticks(raw: &str, time: &FilmTime) -> Result<i64, Error> {
    let s = raw.trim();
    if let Some(f_str) = s
        .strip_suffix('f')
        .or_else(|| s.strip_suffix('F'))
        .or_else(|| s.strip_prefix('f'))
        .or_else(|| s.strip_prefix('F'))
        && let Ok(frames) = f_str.parse::<i64>()
    {
        return Ok(time.rate.frame_to_tick(frames).0);
    }
    let sec_str = s.strip_suffix('s').or_else(|| s.strip_suffix('S')).unwrap_or(s);
    let secs: f64 = sec_str.parse().map_err(|_| {
        usage_err(
            format!("cannot parse duration \"{raw}\""),
            "write seconds (0.5s) or frames (12f)",
        )
    })?;
    if !secs.is_finite() {
        return Err(usage_err("duration must be finite", "write e.g. +0.5s or +12f"));
    }
    Ok((secs * TICKS_PER_SECOND as f64).round() as i64)
}

fn parse_vec3_spec(raw: &str, base: [f32; 3], force_relative: bool) -> Result<[f32; 3], Error> {
    let s = raw.trim();
    let (all_rel, inner) = if let Some(rest) = s.strip_prefix('+') {
        (true, rest)
    } else {
        (force_relative, s)
    };
    let clean = inner.trim_matches(|c| c == '[' || c == ']' || c == '(' || c == ')');
    let parts: Vec<&str> = clean.split(',').map(str::trim).collect();
    if parts.len() != 3 {
        return Err(usage_err(
            format!("expected three numbers x,y,z, got \"{raw}\""),
            "write at=1.3,0.5,0 or at=+0,0,1.2",
        ));
    }
    let mut out = [0.0f32; 3];
    for i in 0..3 {
        let p = parts[i];
        let (comp_rel, num_str) = if let Some(r) = p.strip_prefix('+') {
            (true, r)
        } else {
            (all_rel, p)
        };
        let v: f32 = num_str.parse().map_err(|_| {
            usage_err(
                format!("bad number \"{p}\" in \"{raw}\""),
                "write at=1.3,0.5,0 or at=+0,0,1.2",
            )
        })?;
        if !v.is_finite() {
            return Err(usage_err("coordinate must be finite", "write finite numbers"));
        }
        out[i] = if comp_rel { base[i] + v } else { v };
    }
    Ok(out)
}

fn parse_scale_spec(raw: &str, base: [f32; 3]) -> Result<[f32; 3], Error> {
    if raw.contains(',') {
        let v = parse_vec3_spec(raw, base, false)?;
        if v.iter().any(|&c| c <= 0.0) {
            return Err(keys_err("scale must be positive", "use scale values > 0"));
        }
        return Ok(v);
    }
    let (rel, num_str) = if let Some(r) = raw.trim().strip_prefix('+') {
        (true, r)
    } else {
        (false, raw.trim())
    };
    let s: f32 = num_str.parse().map_err(|_| {
        usage_err(
            format!("bad scale \"{raw}\""),
            "write scale=1.2 or scale=1,1,1.5",
        )
    })?;
    let out = if rel {
        [base[0] + s, base[1] + s, base[2] + s]
    } else {
        [s, s, s]
    };
    if out.iter().any(|&c| !c.is_finite() || c <= 0.0) {
        return Err(keys_err("scale must be positive", "use scale values > 0"));
    }
    Ok(out)
}

fn parse_angle_spec(raw: &str, base: f32) -> Result<f32, Error> {
    let s = raw.trim();
    let (rel, num_str) = if let Some(r) = s.strip_prefix("+=") {
        (true, r)
    } else if let Some(r) = s.strip_prefix("-=") {
        let v: f32 = r.parse().map_err(|_| usage_err(format!("bad angle \"{raw}\""), "write yaw=40 or yaw=+40"))?;
        return Ok(base - v);
    } else if let Some(r) = s.strip_prefix('+') {
        (true, r)
    } else {
        (false, s)
    };
    let v: f32 = num_str.parse().map_err(|_| {
        usage_err(format!("bad angle \"{raw}\""), "write yaw=40 or yaw=+40")
    })?;
    if !v.is_finite() {
        return Err(usage_err("angle must be finite", "write finite degrees"));
    }
    Ok(if rel { base + v } else { v })
}

/// Parses the compact multi-key DSL:
/// `"12s at=1.3,0.5,0 ; 13.5s at=2,0.5,0 yaw=40 ease=out ; hit at=2,0.5,0"`
pub fn parse_keys_spec(
    spec: &str,
    rest_pose: ObjectPose,
    time: &FilmTime,
) -> Result<Vec<ObjectKey>, Error> {
    let mut keys = Vec::new();
    let mut cur = rest_pose;
    let mut prev_tick: Option<Tick> = None;

    for raw_entry in spec.split(';') {
        let entry = raw_entry.trim();
        if entry.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = entry.split_whitespace().collect();
        if tokens.is_empty() {
            continue;
        }
        let mut at_when: Option<When> = None;
        let mut pos_set = false;
        let mut yaw_set = false;
        let mut pitch_set = false;
        let mut roll_set = false;
        let mut scale_set = false;
        let mut corner = false;
        let mut ease = Ease::Line;

        for (ti, tok) in tokens.iter().enumerate() {
            if let Some((k, v)) = tok.split_once('=') {
                match k.to_ascii_lowercase().as_str() {
                    "t" | "time" | "when" => {
                        let w = parse_moment_token(v, time, prev_tick)?;
                        prev_tick = Some(w.resolve(&time.strikes)?);
                        at_when = Some(w);
                    }
                    "at" | "pos" => {
                        // Disambiguate `at=1.3,0.5,0` (position) vs `at=12s` (time if first token and no comma)
                        if v.contains(',') || v.starts_with('[') || v.starts_with('(') {
                            cur.pos = parse_vec3_spec(v, cur.pos, false)?;
                            pos_set = true;
                        } else if at_when.is_none() {
                            let w = parse_moment_token(v, time, prev_tick)?;
                            prev_tick = Some(w.resolve(&time.strikes)?);
                            at_when = Some(w);
                        } else {
                            return Err(usage_err(
                                format!("bad position \"{tok}\""),
                                "write at=x,y,z or at=+dx,dy,dz",
                            ));
                        }
                    }
                    "by" | "dpos" => {
                        cur.pos = parse_vec3_spec(v, cur.pos, true)?;
                        pos_set = true;
                    }
                    "yaw" => {
                        cur.yaw = parse_angle_spec(v, cur.yaw)?;
                        yaw_set = true;
                    }
                    "pitch" => {
                        cur.pitch = parse_angle_spec(v, cur.pitch)?;
                        pitch_set = true;
                    }
                    "roll" => {
                        cur.roll = parse_angle_spec(v, cur.roll)?;
                        roll_set = true;
                    }
                    "scale" => {
                        cur.scale = parse_scale_spec(v, cur.scale)?;
                        scale_set = true;
                    }
                    "ease" => ease = parse_ease(v)?,
                    "corner" => {
                        corner = match v.to_ascii_lowercase().as_str() {
                            "true" | "on" | "1" | "yes" => true,
                            "false" | "off" | "0" | "no" => false,
                            _ => {
                                return Err(usage_err(
                                    format!("bad corner value \"{v}\""),
                                    "write corner or corner=true|false",
                                ));
                            }
                        };
                    }
                    other => {
                        return Err(usage_err(
                            format!("unknown key field \"{other}\""),
                            "allowed fields: at/pos, by, yaw, pitch, roll, scale, ease, corner",
                        ));
                    }
                }
            } else if tok.eq_ignore_ascii_case("corner") {
                corner = true;
            } else if tok.eq_ignore_ascii_case("smooth") {
                corner = false;
            } else if ti == 0 && at_when.is_none() {
                let w = parse_moment_token(tok, time, prev_tick)?;
                prev_tick = Some(w.resolve(&time.strikes)?);
                at_when = Some(w);
            } else {
                return Err(usage_err(
                    format!("unexpected token \"{tok}\" in key \"{entry}\""),
                    "example: \"0s at=0,0,0.4 ; 1.2s at=1.5,0,0.4 yaw=40 ease=out\"",
                ));
            }
        }

        let at = at_when.ok_or_else(|| {
            usage_err(
                format!("key \"{entry}\" has no time"),
                "start each key with a time like 0s, 24f, or a strike name",
            )
        })?;
        // Carry full pose forward so omitted components stay continuous along the movement.
        keys.push(ObjectKey {
            at,
            ease,
            corner,
            pos: Some(cur.pos),
            yaw: if yaw_set || cur.yaw != 0.0 || !keys.is_empty() {
                Some(cur.yaw)
            } else {
                None
            },
            pitch: if pitch_set || cur.pitch != 0.0 {
                Some(cur.pitch)
            } else {
                None
            },
            roll: if roll_set || cur.roll != 0.0 {
                Some(cur.roll)
            } else {
                None
            },
            scale: if scale_set || cur.scale != [1.0, 1.0, 1.0] {
                Some(cur.scale)
            } else {
                None
            },
        });
        let _ = pos_set;
    }

    if keys.is_empty() {
        return Err(usage_err(
            "no keys found in specification",
            "example: \"0s at=0,0,0.4 ; 1.5s at=2,0,0.4 yaw=40 ease=out\"",
        ));
    }
    Ok(keys)
}

fn load_keys_from_json_file(path: &Path, time: &FilmTime) -> Result<Vec<ObjectKey>, Error> {
    let text = std::fs::read_to_string(path).map_err(|e| {
        Error::new(
            Failure::NotFound,
            "scene.not_found",
            format!("could not read keys file {}: {e}", path.display()),
            "pass a valid JSON file path to --from",
        )
    })?;
    let val: Value = serde_json::from_str(text.trim_start_matches('\u{feff}')).map_err(|e| {
        usage_err(
            format!("invalid JSON in {}: {e}", path.display()),
            "provide a JSON array of keys or {\"keys\": [...]}",
        )
    })?;
    let arr_val = if val.is_array() {
        val
    } else if let Some(inner) = val.get("keys").filter(|v| v.is_array()) {
        inner.clone()
    } else {
        return Err(usage_err(
            "keys JSON file must be an array or an object with a \"keys\" array",
            "example: [{\"at\": 0, \"pos\": [0, 0, 0.4]}, {\"at\": 1.5, \"pos\": [2, 0, 0.4]}]",
        ));
    };
    let keys: Vec<ObjectKey> = serde_json::from_value(arr_val).map_err(|e| {
        usage_err(
            format!("invalid key entry in {}: {e}", path.display()),
            "each key needs \"at\" and optional pos, yaw, pitch, roll, scale, ease, corner",
        )
    })?;
    for k in &keys {
        k.at.resolve(&time.strikes)?;
    }
    Ok(keys)
}

fn parse_selector(raw: &str, count: usize) -> Result<Vec<usize>, Error> {
    if count == 0 {
        return Err(keys_err("object has no keys", "add keys first with `rendom scene motion keys`"));
    }
    let s = raw.trim();
    if s.eq_ignore_ascii_case("all") {
        return Ok((0..count).collect());
    }
    let mut out = Vec::new();
    for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        if let Some((a_s, b_s)) = part.split_once("..") {
            let a: usize = a_s.parse().map_err(|_| usage_err(format!("bad key index \"{a_s}\""), "use 0-based indices like 0..2"))?;
            let b: usize = b_s.parse().map_err(|_| usage_err(format!("bad key index \"{b_s}\""), "use 0-based indices like 0..2"))?;
            if a > b || b >= count {
                return Err(keys_err(
                    format!("key range {a}..{b} is outside 0..{}", count - 1),
                    format!("choose key indices in 0..{}", count - 1),
                ));
            }
            out.extend(a..=b);
        } else {
            let idx: usize = part.parse().map_err(|_| {
                usage_err(format!("bad key index \"{part}\""), "use 0-based index, A..B, or all")
            })?;
            if idx >= count {
                return Err(keys_err(
                    format!("key index {idx} is outside 0..{}", count - 1),
                    format!("choose a key index in 0..{}", count - 1),
                ));
            }
            out.push(idx);
        }
    }
    out.sort_unstable();
    out.dedup();
    if out.is_empty() {
        return Err(usage_err("empty key selector", "use e.g. 0, 1..3, or all"));
    }
    Ok(out)
}

fn sort_and_dedup_keys(
    existing: Vec<ObjectKey>,
    incoming: Vec<ObjectKey>,
    strikes: &Strikes,
    replace: bool,
) -> Result<Vec<ObjectKey>, Error> {
    let mut resolved: Vec<(i64, ObjectKey)> = if replace {
        Vec::new()
    } else {
        existing
            .into_iter()
            .map(|k| Ok((k.at.resolve(strikes)?.0, k)))
            .collect::<Result<_, Error>>()?
    };
    for k in incoming {
        let t = k.at.resolve(strikes)?.0;
        if let Some(slot) = resolved.iter_mut().find(|(et, _)| (*et - t).abs() <= 1) {
            *slot = (t, k);
        } else {
            resolved.push((t, k));
        }
    }
    resolved.sort_by_key(|(t, _)| *t);
    for w in resolved.windows(2) {
        if w[1].0 <= w[0].0 {
            return Err(keys_err(
                "two keys sit on the exact same tick",
                "give each key a distinct time",
            ));
        }
    }
    Ok(resolved.into_iter().map(|(_, k)| k).collect())
}

fn world_half_extents(size: [f32; 3], yaw: f32, pitch: f32, roll: f32) -> [f32; 3] {
    let turn = turn_from_angles(yaw, pitch, roll);
    let axes = [
        rendom_core::math::rotate(turn, [1.0, 0.0, 0.0]),
        rendom_core::math::rotate(turn, [0.0, 1.0, 0.0]),
        rendom_core::math::rotate(turn, [0.0, 0.0, 1.0]),
    ];
    let h = [size[0] * 0.5, size[1] * 0.5, size[2] * 0.5];
    std::array::from_fn(|axis| {
        axes[0][axis].abs() * h[0] + axes[1][axis].abs() * h[1] + axes[2][axis].abs() * h[2]
    })
}

/// Computes short agent-facing summary: key table, per-stretch distance & top speed, and warnings
/// for jumps, ground penetration, or collisions with other scene objects.
pub fn analyze_object_keys(scene: &Scene, time: &FilmTime, object: &Object) -> Result<Value, Error> {
    let mut key_rows = Vec::with_capacity(object.keys.len());
    let mut key_ticks = Vec::with_capacity(object.keys.len());
    for (index, k) in object.keys.iter().enumerate() {
        let tick = k.at.resolve(&time.strikes)?;
        let frame = time.rate.tick_to_frame(tick).max(0);
        let seconds = tick.0 as f64 / TICKS_PER_SECOND as f64;
        key_ticks.push(tick);
        key_rows.push(json!({
            "index": index,
            "at": k.at.to_string(),
            "frame": frame,
            "seconds": round_n(seconds, 4),
            "pos": round3(k.pos.unwrap_or(object.at)),
            "rot": [
                round_n(f64::from(k.pitch.unwrap_or(object.pitch)), 2),
                round_n(f64::from(k.roll.unwrap_or(object.roll)), 2),
                round_n(f64::from(k.yaw.unwrap_or(object.yaw)), 2),
            ],
            "scale": round3(k.scale.unwrap_or([1.0, 1.0, 1.0])),
            "corner": k.corner,
            "ease": ease_word(k.ease),
        }));
    }

    let mut stretches = Vec::new();
    let mut warnings = Vec::new();
    let mut worst_ground: Option<(f32, i64, f64)> = None;
    let mut collisions: std::collections::BTreeMap<String, (f32, i64, f64)> =
        std::collections::BTreeMap::new();

    // Find floor level (0.0 by default, or lowest stage slab top if around z=0).
    let floor_z = 0.0_f32;

    for i in 0..object.keys.len().saturating_sub(1) {
        let t0 = key_ticks[i].0;
        let t1 = key_ticks[i + 1].0;
        let dt_s = (t1 - t0) as f64 / TICKS_PER_SECOND as f64;
        let samples = 24usize;
        let mut distance = 0.0_f64;
        let mut top_speed = 0.0_f64;
        let mut prev_pos: Option<[f32; 3]> = None;
        let mut prev_t = t0;

        for s in 0..=samples {
            let tick = Tick(t0 + ((t1 - t0) * s as i64) / samples as i64);
            let Some(pose) = authored_key_at(object, &time.strikes, tick)? else {
                continue;
            };
            if let Some(p0) = prev_pos {
                let dp = [
                    f64::from(pose.pos[0] - p0[0]),
                    f64::from(pose.pos[1] - p0[1]),
                    f64::from(pose.pos[2] - p0[2]),
                ];
                let seg = (dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]).sqrt();
                distance += seg;
                let sub_dt = (tick.0 - prev_t) as f64 / TICKS_PER_SECOND as f64;
                if sub_dt > 1e-6 {
                    top_speed = top_speed.max(seg / sub_dt);
                }
            }
            prev_pos = Some(pose.pos);
            prev_t = tick.0;

            // Ground and collision check at this sample
            let scaled = [
                object.size[0] * pose.scale[0],
                object.size[1] * pose.scale[1],
                object.size[2] * pose.scale[2],
            ];
            let half = world_half_extents(scaled, pose.yaw, pose.pitch, pose.roll);
            let bottom_z = pose.pos[2] - half[2];
            if bottom_z < floor_z - 0.015 {
                let pen = floor_z - bottom_z;
                let f = time.rate.tick_to_frame(tick).max(0);
                let sec = tick.0 as f64 / TICKS_PER_SECOND as f64;
                if worst_ground.is_none_or(|(best, _, _)| pen > best) {
                    worst_ground = Some((pen, f, sec));
                }
            }
            for other in &scene.objects {
                if other.hidden || other.name.as_str() == object.name.as_str() {
                    continue;
                }
                // Skip thin ground/floor planes at z <= 0.01 (covered by through_ground)
                let ohalf = world_half_extents(other.size, other.yaw, other.pitch, other.roll);
                let otop = other.at[2] + ohalf[2];
                if otop <= floor_z + 0.01 && other.at[2] <= floor_z {
                    continue;
                }
                let ox = (half[0] + ohalf[0]) - (pose.pos[0] - other.at[0]).abs();
                let oy = (half[1] + ohalf[1]) - (pose.pos[1] - other.at[1]).abs();
                let oz = (half[2] + ohalf[2]) - (pose.pos[2] - other.at[2]).abs();
                let pen = ox.min(oy).min(oz);
                if pen > 0.02 {
                    let f = time.rate.tick_to_frame(tick).max(0);
                    let sec = tick.0 as f64 / TICKS_PER_SECOND as f64;
                    let entry = collisions
                        .entry(other.name.as_str().to_owned())
                        .or_insert((pen, f, sec));
                    if pen > entry.0 {
                        *entry = (pen, f, sec);
                    }
                }
            }
        }

        let k0_pos = object.keys[i].pos.unwrap_or(object.at);
        let k1_pos = object.keys[i + 1].pos.unwrap_or(object.at);
        let chord = ((k1_pos[0] - k0_pos[0]).hypot(k1_pos[1] - k0_pos[1]))
            .hypot(k1_pos[2] - k0_pos[2]) as f64;

        if object.keys[i].ease == Ease::Hold && chord > 0.05 {
            warnings.push(json!({
                "code": "keys.jump",
                "message": format!("stretch {i}->{} uses hold and jumps {:.2} m instantaneously", i + 1, chord),
            }));
        } else if top_speed > 25.0 || (dt_s < 1e-3 && chord > 0.05) {
            warnings.push(json!({
                "code": "keys.jump",
                "message": format!("stretch {i}->{} reaches {:.1} m/s (possible jump)", i + 1, top_speed),
            }));
        }

        stretches.push(json!({
            "from": i,
            "to": i + 1,
            "dt_s": round_n(dt_s, 4),
            "distance_m": round_n(distance, 3),
            "top_speed_m_s": round_n(top_speed, 2),
            "ease": ease_word(object.keys[i].ease),
        }));
    }

    if let Some((pen, frame, sec)) = worst_ground {
        warnings.push(json!({
            "code": "keys.through_ground",
            "message": format!(
                "{} passes {:.3} m below the ground near F {frame:05} ({sec:.2} s)",
                object.name, pen
            ),
            "frame": frame,
            "seconds": round_n(sec, 3),
            "depth_m": round_n(f64::from(pen), 3),
        }));
    }
    for (other_name, (pen, frame, sec)) in collisions {
        warnings.push(json!({
            "code": "keys.collision",
            "message": format!(
                "{} passes through \"{other_name}\" by {:.3} m near F {frame:05} ({sec:.2} s)",
                object.name, pen
            ),
            "other": other_name,
            "frame": frame,
            "seconds": round_n(sec, 3),
            "depth_m": round_n(f64::from(pen), 3),
        }));
    }

    Ok(json!({
        "target": object.name.as_str(),
        "count": object.keys.len(),
        "keys": key_rows,
        "stretches": stretches,
        "warnings": warnings,
    }))
}

fn load_scene_and_time(words: &Words) -> Result<(PathBuf, Laid, FilmTime), Error> {
    let path = words.scene();
    let explicit_time = words.get("--time").map(PathBuf::from);
    let strikes = if let Some(t) = words.time()? {
        t.strikes
    } else {
        Strikes::default()
    };
    let laid = Laid::read(&path, &strikes)?;
    let time = film_time(&path, explicit_time.as_deref(), words.usage, &laid.solved.scene)?;
    Ok((path, laid, time))
}

fn attach_summary(
    mut answer: Answer,
    words: &Words,
    target: &str,
    dry_run: bool,
    preview_after: Option<&Value>,
) -> Answer {
    let Ok((data, next)) = answer.as_mut() else {
        return answer;
    };
    let path = words.scene();
    let explicit_time = words.get("--time").map(PathBuf::from);
    let loaded = if dry_run
        && let Some(val) = preview_after
    {
        load::scene_from_value(val, &path, || Ok(words.strikes()?))
    } else {
        load::scene(&path, || Ok(words.strikes()?))
    };
    if let Ok(loaded) = loaded
        && let Ok(time) = film_time(&path, explicit_time.as_deref(), words.usage, &loaded.scene)
        && let Some(obj) = loaded
            .scene
            .objects
            .iter()
            .find(|o| o.name.as_str() == target)
        && let Ok(summary) = analyze_object_keys(&loaded.scene, &time, obj)
    {
        data["keys"] = summary;
    }
    // To do it once more is what somebody asks who gave the same command twice.
    if !dry_run && data.get("already_made_in").is_none() {
        next.insert(
            0,
            format!("rendom scene motion strip {target} --out out/{target}_strip.png"),
        );
    }
    answer
}

/// `rendom scene motion keys TARGET [SPEC] [--from FILE] [--replace] --by NAME ...`
pub fn keys(words: &Words) -> Answer {
    if words.plain.is_empty() || words.plain.len() > 2 {
        return Err(words.wrong(
            "give TARGET and a key spec (or --from FILE), e.g. rendom scene motion keys lantern \"0s at=0,0,0.4 ; 1.5s at=2,0,0.4 yaw=40 ease=out\" --by anna",
        ));
    }
    let target = words.plain[0].clone();
    let spec_arg = words.plain.get(1).cloned();
    let from_file = words.get("--from").map(PathBuf::from);
    let replace = words.has("--replace");
    let dry_run = words.has("--dry-run");
    if spec_arg.is_none() && from_file.is_none() {
        return Err(words.wrong(
            "give a key spec string or --from FILE",
        ));
    }
    let (_, laid, time) = load_scene_and_time(words)?;
    let rest_pose = laid
        .solved
        .scene
        .objects
        .iter()
        .find(|o| o.name.as_str() == target)
        .map(|o| ObjectPose {
            pos: o.at,
            yaw: o.yaw,
            pitch: o.pitch,
            roll: o.roll,
            scale: [1.0, 1.0, 1.0],
        })
        .ok_or_else(|| no_single(&laid.written, &target))?;

    let incoming = if let Some(path) = from_file {
        load_keys_from_json_file(&path, &time)?
    } else {
        let raw = spec_arg.expect("checked");
        if let Some(file_str) = raw.strip_prefix('@') {
            load_keys_from_json_file(Path::new(file_str), &time)?
        } else {
            parse_keys_spec(&raw, rest_pose, &time)?
        }
    };

    let after_cell = std::cell::RefCell::new(None);
    let answer = perform("motion keys", words, false, |scene| {
        let idx = find_object_index(scene, &target)?;
        let existing: Vec<ObjectKey> = scene["objects"][idx]
            .get("keys")
            .cloned()
            .map(serde_json::from_value)
            .transpose()
            .map_err(|e| keys_err(format!("existing keys invalid: {e}"), "check scene JSON"))?
            .unwrap_or_default();
        let merged = sort_and_dedup_keys(existing, incoming.clone(), &time.strikes, replace)?;
        let mut after = scene.clone();
        after["objects"][idx]["keys"] = serde_json::to_value(&merged).expect("serialize keys");
        *after_cell.borrow_mut() = Some(after.clone());
        Ok(Made {
            ops: sections(scene, &after),
            of_present: true,
            more: Map::new(),
        })
    });
    let after_val = after_cell.into_inner();
    attach_summary(answer, words, &target, dry_run, after_val.as_ref())
}

/// `rendom scene motion list [TARGET] [--scene FILE] [--time FILE]`
pub fn list(words: &Words) -> Answer {
    if words.plain.len() > 1 {
        return Err(words.wrong("one target name at a time, or none for every keyed object"));
    }
    let (_, laid, time) = load_scene_and_time(words)?;
    if let Some(target) = words.plain.first() {
        let obj = laid
            .solved
            .scene
            .objects
            .iter()
            .find(|o| o.name.as_str() == target)
            .ok_or_else(|| no_single(&laid.written, target))?;
        let summary = analyze_object_keys(&laid.solved.scene, &time, obj)?;
        let next = if obj.keys.is_empty() {
            vec![format!(
                "rendom scene motion keys {target} \"0s at=0,0,0.4 ; 1.5s at=2,0,0.4\" --by anna"
            )]
        } else {
            vec![format!(
                "rendom scene motion strip {target} --out out/{target}_strip.png"
            )]
        };
        return Ok((tidy(summary), next));
    }

    let mut keyed = Vec::new();
    for obj in &laid.solved.scene.objects {
        if !obj.keys.is_empty() {
            keyed.push(analyze_object_keys(&laid.solved.scene, &time, obj)?);
        }
    }
    Ok((tidy(json!({"keyed": keyed})), Vec::new()))
}

/// `rendom scene motion move TARGET SELECTOR TO_OR_DELTA --by NAME ...`
pub fn move_keys(words: &Words) -> Answer {
    if words.plain.len() != 3 {
        return Err(words.wrong(
            "give TARGET SELECTOR TO_OR_DELTA, e.g. rendom scene motion move lantern 1..2 +0.5s --by anna",
        ));
    }
    let target = words.plain[0].clone();
    let sel_raw = words.plain[1].clone();
    let dest_raw = words.plain[2].clone();
    let dry_run = words.has("--dry-run");
    let (_, _, time) = load_scene_and_time(words)?;

    let after_cell = std::cell::RefCell::new(None);
    let answer = perform("motion move", words, true, |scene| {
        let idx = find_object_index(scene, &target)?;
        let mut keys: Vec<ObjectKey> = scene["objects"][idx]
            .get("keys")
            .cloned()
            .map(serde_json::from_value)
            .transpose()
            .map_err(|e| keys_err(format!("existing keys invalid: {e}"), "check scene JSON"))?
            .unwrap_or_default();
        let indices = parse_selector(&sel_raw, keys.len())?;
        let delta_ticks = if dest_raw.starts_with('+') || dest_raw.starts_with('-') {
            let sign = if dest_raw.starts_with('-') { -1i64 } else { 1i64 };
            sign * parse_duration_ticks(&dest_raw[1..], &time)?
        } else {
            let dest = parse_moment_token(&dest_raw, &time, None)?.resolve(&time.strikes)?;
            let first_t = keys[indices[0]].at.resolve(&time.strikes)?;
            dest.0 - first_t.0
        };
        for &i in &indices {
            let t = keys[i].at.resolve(&time.strikes)?.0;
            let next_t = (t + delta_ticks).max(0);
            keys[i].at = When::tick(Tick(next_t));
        }
        let sorted = sort_and_dedup_keys(Vec::new(), keys, &time.strikes, true)?;
        let mut after = scene.clone();
        after["objects"][idx]["keys"] = serde_json::to_value(&sorted).expect("serialize keys");
        *after_cell.borrow_mut() = Some(after.clone());
        Ok(Made {
            ops: sections(scene, &after),
            of_present: true,
            more: Map::new(),
        })
    });
    let after_val = after_cell.into_inner();
    attach_summary(answer, words, &target, dry_run, after_val.as_ref())
}

/// `rendom scene motion stretch TARGET A..B [to] C..D --by NAME ...`
pub fn stretch(words: &Words) -> Answer {
    // Allow `TARGET A..B to C..D` or `TARGET A..B C..D` or `TARGET A..B FACTOR`
    let (target, src_raw, dst_raw) = match words.plain.as_slice() {
        [t, a, to_word, b] if to_word.eq_ignore_ascii_case("to") => {
            (t.clone(), a.clone(), b.clone())
        }
        [t, a, b] => (t.clone(), a.clone(), b.clone()),
        _ => {
            return Err(words.wrong(
                "give TARGET A..B to C..D (or factor), e.g. rendom scene motion stretch lantern 0..2 to 0s..3s --by anna",
            ));
        }
    };
    let dry_run = words.has("--dry-run");
    let (_, _, time) = load_scene_and_time(words)?;
    let (src_a_s, src_b_s) = src_raw
        .split_once("..")
        .ok_or_else(|| words.wrong("source span needs A..B (e.g. 0..2 or 0s..2s)"))?;

    let after_cell = std::cell::RefCell::new(None);
    let answer = perform("motion stretch", words, true, |scene| {
        let idx = find_object_index(scene, &target)?;
        let keys: Vec<ObjectKey> = scene["objects"][idx]
            .get("keys")
            .cloned()
            .map(serde_json::from_value)
            .transpose()
            .map_err(|e| keys_err(format!("existing keys invalid: {e}"), "check scene JSON"))?
            .unwrap_or_default();
        if keys.len() < 2 {
            return Err(keys_err("stretch needs at least 2 keys", "add more keys first"));
        }
        let mut resolved: Vec<(i64, ObjectKey)> = keys
            .into_iter()
            .map(|k| Ok((k.at.resolve(&time.strikes)?.0, k)))
            .collect::<Result<_, Error>>()?;

        // Determine source interval (either key indices A..B or time range Ta..Tb).
        let (a_tick, b_tick, in_span): (i64, i64, Vec<usize>) =
            if let (Ok(ia), Ok(ib)) = (src_a_s.parse::<usize>(), src_b_s.parse::<usize>())
                && ib < resolved.len()
                && ia < ib
            {
                (resolved[ia].0, resolved[ib].0, (ia..=ib).collect())
            } else {
                let ta = parse_moment_token(src_a_s, &time, None)?.resolve(&time.strikes)?.0;
                let tb = parse_moment_token(src_b_s, &time, None)?.resolve(&time.strikes)?.0;
                if tb <= ta {
                    return Err(keys_err("source time span A..B must have B > A", "check A..B"));
                }
                let matched: Vec<usize> = resolved
                    .iter()
                    .enumerate()
                    .filter_map(|(i, (t, _))| (*t >= ta && *t <= tb).then_some(i))
                    .collect();
                (ta, tb, matched)
            };
        if in_span.is_empty() || b_tick <= a_tick {
            return Err(keys_err(
                format!("no stretchable keys found in {src_raw}"),
                "use valid key indices (0..2) or a time range containing keys",
            ));
        }
        let (c_tick, d_tick) = if let Some((c_s, d_s)) = dst_raw.split_once("..") {
            let tc = parse_moment_token(c_s, &time, None)?.resolve(&time.strikes)?.0;
            let td = parse_moment_token(d_s, &time, None)?.resolve(&time.strikes)?.0;
            if td <= tc {
                return Err(keys_err("target span C..D must have D > C", "check C..D"));
            }
            (tc, td)
        } else {
            let factor: f64 = dst_raw.parse().map_err(|_| {
                words.wrong("target needs C..D (e.g. 0s..3s) or a positive factor (e.g. 1.5)")
            })?;
            if !factor.is_finite() || factor <= 0.0 {
                return Err(keys_err("stretch factor must be positive", "e.g. 1.5"));
            }
            (
                a_tick,
                a_tick + ((b_tick - a_tick) as f64 * factor).round() as i64,
            )
        };
        let old_span = (b_tick - a_tick) as f64;
        let new_span = (d_tick - c_tick) as f64;
        let tail_shift = d_tick - b_tick;
        let last_in = *in_span.last().unwrap();
        for (i, (t, k)) in resolved.iter_mut().enumerate() {
            let next_t = if in_span.contains(&i) {
                let u = (*t - a_tick) as f64 / old_span;
                (c_tick + (u * new_span).round() as i64).max(0)
            } else if i > last_in {
                (*t + tail_shift).max(0)
            } else {
                *t
            };
            *t = next_t;
            k.at = When::tick(Tick(next_t));
        }
        let sorted = sort_and_dedup_keys(
            Vec::new(),
            resolved.into_iter().map(|(_, k)| k).collect(),
            &time.strikes,
            true,
        )?;
        let mut after = scene.clone();
        after["objects"][idx]["keys"] = serde_json::to_value(&sorted).expect("serialize keys");
        *after_cell.borrow_mut() = Some(after.clone());
        Ok(Made {
            ops: sections(scene, &after),
            of_present: true,
            more: Map::new(),
        })
    });
    let after_val = after_cell.into_inner();
    attach_summary(answer, words, &target, dry_run, after_val.as_ref())
}

/// `rendom scene motion copy TARGET SELECTOR --to DEST [--at T] --by NAME ...`
pub fn copy(words: &Words) -> Answer {
    if words.plain.len() < 2 || words.plain.len() > 3 {
        return Err(words.wrong(
            "give TARGET SELECTOR --to DEST (object or time), e.g. rendom scene motion copy lantern all --to lantern_2 --by anna",
        ));
    }
    let target = words.plain[0].clone();
    let sel_raw = words.plain[1].clone();
    let to_arg = words
        .get("--to")
        .map(str::to_owned)
        .or_else(|| words.plain.get(2).cloned())
        .ok_or_else(|| words.wrong("give --to OBJECT or --to TIME"))?;
    let at_override = words.get("--at").map(str::to_owned);
    let dry_run = words.has("--dry-run");
    let (_, laid, time) = load_scene_and_time(words)?;
    let dest_is_object = laid
        .solved
        .scene
        .objects
        .iter()
        .any(|o| o.name.as_str() == to_arg);
    let summary_target = if dest_is_object {
        to_arg.clone()
    } else {
        target.clone()
    };

    let after_cell = std::cell::RefCell::new(None);
    let answer = perform("motion copy", words, false, |scene| {
        let src_idx = find_object_index(scene, &target)?;
        let src_keys: Vec<ObjectKey> = scene["objects"][src_idx]
            .get("keys")
            .cloned()
            .map(serde_json::from_value)
            .transpose()
            .map_err(|e| keys_err(format!("existing keys invalid: {e}"), "check scene JSON"))?
            .unwrap_or_default();
        let indices = parse_selector(&sel_raw, src_keys.len())?;
        let mut picked: Vec<ObjectKey> = indices.iter().map(|&i| src_keys[i].clone()).collect();
        let first_tick = picked[0].at.resolve(&time.strikes)?.0;

        let mut after = scene.clone();
        if dest_is_object {
            let dst_idx = find_object_index(scene, &to_arg)?;
            let src_at = laid
                .solved
                .scene
                .objects
                .iter()
                .find(|o| o.name.as_str() == target)
                .map_or([0.0; 3], |o| o.at);
            let dst_at = laid
                .solved
                .scene
                .objects
                .iter()
                .find(|o| o.name.as_str() == to_arg)
                .map_or([0.0; 3], |o| o.at);
            let offset = [
                dst_at[0] - src_at[0],
                dst_at[1] - src_at[1],
                dst_at[2] - src_at[2],
            ];
            let shift_ticks = if let Some(at_s) = &at_override {
                parse_moment_token(at_s, &time, None)?.resolve(&time.strikes)?.0 - first_tick
            } else {
                0
            };
            for k in &mut picked {
                let t = k.at.resolve(&time.strikes)?.0;
                k.at = When::tick(Tick((t + shift_ticks).max(0)));
                if let Some(p) = &mut k.pos {
                    p[0] += offset[0];
                    p[1] += offset[1];
                    p[2] += offset[2];
                }
            }
            let existing: Vec<ObjectKey> = scene["objects"][dst_idx]
                .get("keys")
                .cloned()
                .map(serde_json::from_value)
                .transpose()
                .map_err(|e| keys_err(format!("target keys invalid: {e}"), "check scene JSON"))?
                .unwrap_or_default();
            let merged = sort_and_dedup_keys(existing, picked, &time.strikes, false)?;
            after["objects"][dst_idx]["keys"] =
                serde_json::to_value(&merged).expect("serialize keys");
        } else {
            let dest_tick = if to_arg.starts_with('+') || to_arg.starts_with('-') {
                let sign = if to_arg.starts_with('-') { -1i64 } else { 1i64 };
                first_tick + sign * parse_duration_ticks(&to_arg[1..], &time)?
            } else {
                parse_moment_token(&to_arg, &time, None)?.resolve(&time.strikes)?.0
            };
            let shift_ticks = dest_tick - first_tick;
            for k in &mut picked {
                let t = k.at.resolve(&time.strikes)?.0;
                k.at = When::tick(Tick((t + shift_ticks).max(0)));
            }
            let merged = sort_and_dedup_keys(src_keys, picked, &time.strikes, false)?;
            after["objects"][src_idx]["keys"] =
                serde_json::to_value(&merged).expect("serialize keys");
        }
        *after_cell.borrow_mut() = Some(after.clone());
        Ok(Made {
            ops: sections(scene, &after),
            of_present: true,
            more: Map::new(),
        })
    });
    let after_val = after_cell.into_inner();
    attach_summary(answer, words, &summary_target, dry_run, after_val.as_ref())
}

/// `rendom scene motion delete TARGET SELECTOR --by NAME ...`
pub fn delete(words: &Words) -> Answer {
    if words.plain.len() != 2 {
        return Err(words.wrong(
            "give TARGET SELECTOR, e.g. rendom scene motion delete lantern 1 --by anna",
        ));
    }
    let target = words.plain[0].clone();
    let sel_raw = words.plain[1].clone();
    let dry_run = words.has("--dry-run");

    let after_cell = std::cell::RefCell::new(None);
    let answer = perform("motion delete", words, true, |scene| {
        let idx = find_object_index(scene, &target)?;
        let keys: Vec<ObjectKey> = scene["objects"][idx]
            .get("keys")
            .cloned()
            .map(serde_json::from_value)
            .transpose()
            .map_err(|e| keys_err(format!("existing keys invalid: {e}"), "check scene JSON"))?
            .unwrap_or_default();
        let indices = parse_selector(&sel_raw, keys.len())?;
        let remaining: Vec<ObjectKey> = keys
            .into_iter()
            .enumerate()
            .filter(|(i, _)| !indices.contains(i))
            .map(|(_, k)| k)
            .collect();
        let mut after = scene.clone();
        if remaining.is_empty() {
            if let Some(map) = after["objects"][idx].as_object_mut() {
                map.remove("keys");
            }
        } else {
            after["objects"][idx]["keys"] =
                serde_json::to_value(&remaining).expect("serialize keys");
        }
        *after_cell.borrow_mut() = Some(after.clone());
        Ok(Made {
            ops: sections(scene, &after),
            of_present: true,
            more: Map::new(),
        })
    });
    let after_val = after_cell.into_inner();
    attach_summary(answer, words, &target, dry_run, after_val.as_ref())
}

/// `rendom scene motion strip TARGET [--quality NAME] [--samples N] [--columns N] [--out FILE] ...`
/// Draws a contact strip of pictures at every key and halfway between them, with the 3D orange
/// spline path painted onto each tile so an agent can judge the movement in one turn.
pub fn strip(words: &Words) -> Answer {
    if words.plain.len() != 1 {
        return Err(words.wrong(
            "give TARGET, e.g. rendom scene motion strip lantern --out out/lantern_strip.png",
        ));
    }
    let target = &words.plain[0];
    let (path, laid, time) = load_scene_and_time(words)?;
    let obj = laid
        .solved
        .scene
        .objects
        .iter()
        .find(|o| o.name.as_str() == target)
        .ok_or_else(|| no_single(&laid.written, target))?;
    if obj.keys.is_empty() {
        return Err(keys_err(
            format!("\"{target}\" has no keys to draw"),
            format!("add keys first: rendom scene motion keys {target} \"0s at=0,0,0.4 ; 1.5s at=2,0,0.4\" --by anna"),
        ));
    }
    let samples: Option<u32> = words.number("--samples")?;
    let quality = resolve_quality(words.get("--quality"), samples)?.for_frame(laid.solved.scene.frame);
    let columns: u32 = words.number("--columns")?.unwrap_or(5).max(1);
    let total = crate::commands::total_frames(&time)?;

    // Build list of (frame, role, active_key_index) at every key AND midpoints between consecutive keys.
    let mut entries: Vec<(u32, String, Option<usize>)> = Vec::new();
    let mut key_frames = Vec::with_capacity(obj.keys.len());
    for (i, k) in obj.keys.iter().enumerate() {
        let tick = k.at.resolve(&time.strikes)?;
        let f = time.rate.tick_to_frame(tick).clamp(0, i64::from(total - 1)) as u32;
        key_frames.push((i, f));
    }
    for w_i in 0..key_frames.len() {
        let (ki, kf) = key_frames[w_i];
        entries.push((kf, format!("KEY {:02}", ki + 1), Some(ki)));
        if w_i + 1 < key_frames.len() {
            let (ki2, kf2) = key_frames[w_i + 1];
            if kf2 > kf + 1 {
                let mid = kf + (kf2 - kf) / 2;
                entries.push((mid, format!("MID {:02}-{:02}", ki + 1, ki2 + 1), None));
            }
        }
    }
    // Cap to 24 tiles if there are many keys so one contact sheet stays crisp and readable.
    if entries.len() > 24 {
        let step = (entries.len() + 23) / 24;
        entries = entries.into_iter().step_by(step).collect();
    }

    let frame_indices: Vec<u32> = entries.iter().map(|(f, _, _)| *f).collect();
    let folder = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let gpu = open_gpu()?;
    let rendered = render_frames(
        &gpu,
        &laid.solved.scene,
        &time,
        &path,
        folder,
        &quality,
        &frame_indices,
    )?;

    let font_bytes = std::env::var_os("WINDIR")
        .and_then(|dir| std::fs::read(Path::new(&dir).join("Fonts/segoeui.ttf")).ok())
        .unwrap_or_default();
    let typeface = Typeface::from_bytes(font_bytes);

    let mut contact_frames = Vec::with_capacity(rendered.len());
    for (frame, (fidx, role, sel_key)) in rendered.iter().zip(entries.iter()) {
        let color = frame.color().ok_or_else(|| {
            keys_err("rendered frame has no colour layer", "check render quality")
        })?;
        let img = color.image();
        let w = img.width();
        let h = img.height();
        let (_, _, rgb) = image_to_srgb_rgb8_bytes(img)?;
        let mut canvas = Canvas::new(w, h, [0, 0, 0])?;
        canvas.blit_rgb8_resized(&rgb, w, h, 0, 0, w, h);

        // Project and draw the 3D orange spline path directly onto the rendered tile.
        let tick = time.rate.frame_to_tick(i64::from(*fidx));
        if let Ok(state) = state_at(&laid.solved.scene, &time.strikes, tick) {
            let aspect = w as f32 / h.max(1) as f32;
            let scale = (w as f32 / 960.0).clamp(0.75, 2.5);
            if let Some(obj_path) = ObjectPath::project(
                obj,
                &time,
                state.camera,
                [0.0, 0.0, w as f32, h as f32],
                aspect,
                scale,
            ) {
                obj_path.paint(&mut canvas, &typeface, [0.0, 0.0], *sel_key, None);
            }
        }
        let painted = canvas.into_image()?;
        let sec = tick.0 as f64 / TICKS_PER_SECOND as f64;
        let mut cf = ContactFrame::new(painted, *fidx, sec, None);
        cf.role = Some(role.clone());
        contact_frames.push(cf);
    }

    let out_path = match words.get("--out") {
        Some(p) => PathBuf::from(p),
        None => PathBuf::from(format!("out/keys_{target}.png")),
    };
    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| {
            Error::new(
                Failure::Engine,
                "output.write",
                format!("could not create {}: {e}", parent.display()),
                "check output path permissions",
            )
        })?;
    }
    let opts = ContactSheetOptions {
        title: format!("KEYS STRIP  —  {target} ({} keys)", obj.keys.len()),
        columns: columns.min(contact_frames.len().max(1) as u32),
        max_images: 48,
        thumb_width: 320,
        padding: 12,
    };
    let built = build_contact_sheet(&contact_frames, &opts)?;
    write_sheet_png(&built.image, &out_path)?;

    let summary = analyze_object_keys(&laid.solved.scene, &time, obj)?;
    let mut data = serde_json::to_value(&built.data).unwrap_or_else(|_| json!({}));
    if let Some(m) = data.as_object_mut() {
        m.insert("file".into(), file(&out_path));
        m.insert("keys".into(), summary);
    }
    Ok((tidy(data), Vec::new()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rendom_core::{FrameRate, Name};

    fn test_time() -> FilmTime {
        let mut strikes = Strikes::default();
        strikes.0.insert(Name::new("hit").unwrap(), Tick::from_seconds(2.5));
        FilmTime {
            rate: FrameRate::new(24, 1).unwrap(),
            end: Tick::from_seconds(4.0),
            strikes,
        }
    }

    #[test]
    fn parse_one_line_keys_supports_seconds_frames_strikes_relative_and_ease() {
        let time = test_time();
        let rest = ObjectPose {
            pos: [1.0, 0.5, 0.2],
            yaw: 0.0,
            pitch: 0.0,
            roll: 0.0,
            scale: [1.0, 1.0, 1.0],
        };
        let keys = parse_keys_spec(
            "0s at=1.3,0.5,0.2 ; 24f at=+0.7,0,0.4 yaw=+40 ease=out ; hit at=2,0.5,0.2 corner",
            rest,
            &time,
        )
        .unwrap();
        assert_eq!(keys.len(), 3);
        assert_eq!(keys[0].at.resolve(&time.strikes).unwrap(), Tick(0));
        assert_eq!(keys[0].pos, Some([1.3, 0.5, 0.2]));
        assert_eq!(keys[1].at.resolve(&time.strikes).unwrap(), Tick::from_seconds(1.0));
        let p1 = keys[1].pos.unwrap();
        assert!((p1[0] - 2.0).abs() < 1e-4 && (p1[2] - 0.6).abs() < 1e-4);
        assert_eq!(keys[1].yaw, Some(40.0));
        assert_eq!(keys[1].ease, Ease::Out);
        assert_eq!(keys[2].at.resolve(&time.strikes).unwrap(), Tick::from_seconds(2.5));
        assert!(keys[2].corner);
    }

    #[test]
    fn analyze_warns_on_ground_penetration_collision_and_jump() {
        let time = test_time();
        let scene_json = json!({
            "schema": "rendom.scene/1",
            "name": "keys_warn_test",
            "frame": [16, 9],
            "seed": 1,
            "objects": [
                {"name": "floor", "class": "stage", "size": [20, 20, 0.2], "at": [0, 0, -0.1], "look": "g"},
                {"name": "wall", "class": "block", "size": [0.4, 2.0, 1.5], "at": [1.0, 0, 0.75], "look": "g"},
                {
                    "name": "lantern",
                    "class": "block",
                    "size": [0.4, 0.4, 0.4],
                    "at": [0, 0, 0.2],
                    "look": "g",
                    "keys": [
                        {"at": 0, "pos": [0.0, 0.0, 0.2]},
                        {"at": 1, "pos": [2.0, 0.0, 0.05]},
                        {"at": 1.02, "pos": [4.0, 0.0, 0.2]}
                    ]
                }
            ],
            "looks": {"g": {"kind": "material.plain", "values": {"colour": [0.4, 0.4, 0.4]}}},
            "shots": [{"name": "main", "from": 0, "to": 3, "camera": [{"at": 0, "pos": [0, -5, 1.5], "target": [1, 0, 0.5], "vfov": 40}]}]
        });
        let scene: Scene = serde_json::from_value(scene_json).unwrap();
        let lantern = scene.objects.iter().find(|o| o.name.as_str() == "lantern").unwrap();
        let report = analyze_object_keys(&scene, &time, lantern).unwrap();
        let warns = report["warnings"].as_array().unwrap();
        let codes: Vec<&str> = warns.iter().filter_map(|w| w["code"].as_str()).collect();
        assert!(codes.contains(&"keys.through_ground"), "missing through_ground: {warns:?}");
        assert!(codes.contains(&"keys.collision"), "missing collision: {warns:?}");
        assert!(codes.contains(&"keys.jump"), "missing jump: {warns:?}");
        let stretches = report["stretches"].as_array().unwrap();
        assert_eq!(stretches.len(), 2);
        assert!(stretches[0]["distance_m"].as_f64().unwrap() > 1.9);
    }
}
