//! `rendom scene hold`: bake natural arm reach, real-surface finger closing, and prop keys
//! into ordinary IK tracks, a lightweight `.glb` clip layer, and editable `object.keys`.

use super::change::{Made, perform, sections};
use super::ik::{find_object_index, load_object_mesh};
use crate::commands::moment;
use crate::commands::words::{Words, of_store};
use rendom_core::math::{Turn, Vec3, add, dot, rotate, rotate_back, scale, sub};
use rendom_core::{Error, Failure, FilmTime, FrameRate, Name, Strikes, TICKS_PER_SECOND, Tick, When};
use rendom_mesh::hold::{
    ActorSpace, Grip, HandRig, PropSurface, Side, audit_hand_contact, choose_hold_auto,
    read_clip_glb, solve_body_reach_help, solve_hand_pose, wrist_target_for_grip, write_clip_glb,
};
use rendom_mesh::{Channel, Clip, IkConstraint, Interpolation, Mesh, Skeleton, Track, world_to_mesh_point};
use rendom_scene::hold::{ClipLayer, GripKind, HandHold, HoldMode, HoldSide};
use rendom_scene::{Build, IkSpace, Object, ObjectPose, Scene, WorldBox, authored_key_at, state_at, turn_from_angles};
use rendom_store::SceneStore;
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::path::Path;

type Answer = Result<(Value, Vec<String>), Error>;

fn from_mesh_side(s: Side) -> HoldSide {
    match s {
        Side::Left => HoldSide::Left,
        Side::Right => HoldSide::Right,
    }
}

fn from_mesh_grip(g: Grip) -> GripKind {
    match g {
        Grip::Fist => GripKind::Fist,
        Grip::Pinch => GripKind::Pinch,
        Grip::Flat => GripKind::Flat,
        Grip::Pen => GripKind::Pen,
    }
}

fn to_mesh_side(s: HoldSide) -> Side {
    match s {
        HoldSide::Left => Side::Left,
        HoldSide::Right => Side::Right,
    }
}

fn to_mesh_grip(g: GripKind) -> Grip {
    match g {
        GripKind::Fist => Grip::Fist,
        GripKind::Pinch => Grip::Pinch,
        GripKind::Flat => Grip::Flat,
        GripKind::Pen => Grip::Pen,
    }
}

fn smoothstep(u: f32) -> f32 {
    let x = u.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn invert(q: Turn) -> Turn {
    [-q[0], -q[1], -q[2], q[3]]
}

fn q_mul(a: Turn, b: Turn) -> Turn {
    let q = [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ];
    let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if l > 1e-12 { q.map(|v| v / l) } else { [0.0, 0.0, 0.0, 1.0] }
}

/// Converts a unit quaternion `[x, y, z, w]` to `(yaw, pitch, roll)` degrees matching
/// `rendom_scene::turn_from_angles` (`yaw` around Z, `pitch` around X, `roll` around Y).
fn angles_from_turn(q: Turn) -> [f32; 3] {
    // Rotate canonical axes by q to recover matrix entries R = Rz(yaw) * Rx(pitch) * Ry(roll).
    let ex = rotate(q, [1.0, 0.0, 0.0]);
    let ey = rotate(q, [0.0, 1.0, 0.0]);
    let ez = rotate(q, [0.0, 0.0, 1.0]);
    // In Rz(y)*Rx(p)*Ry(r):
    // ey = [-sin(y)*cos(p), cos(y)*cos(p), sin(p)]
    // ez = [sin(y)*sin(p)*cos(r)+cos(y)*sin(r), -cos(y)*sin(p)*cos(r)+sin(y)*sin(r), cos(p)*cos(r)]
    let sin_p = ey[2].clamp(-1.0, 1.0);
    let pitch = sin_p.asin();
    let cos_p = pitch.cos();
    let (yaw, roll) = if cos_p.abs() > 1e-4 {
        let yaw = (-ey[0]).atan2(ey[1]);
        let roll = (-ex[2]).atan2(ez[2]);
        (yaw, roll)
    } else {
        let yaw = ex[1].atan2(ex[0]);
        (yaw, 0.0)
    };
    [yaw.to_degrees(), pitch.to_degrees(), roll.to_degrees()]
}

fn round4(v: f32) -> f64 {
    ((f64::from(v) * 10_000.0).round() / 10_000.0) + 0.0
}

fn parse_vec3_flag(words: &Words, flag: &str) -> Result<Option<Vec3>, Error> {
    let Some(raw) = words.get(flag) else {
        return Ok(None);
    };
    let s = raw.trim().trim_start_matches('[').trim_end_matches(']');
    let parts: Vec<f32> = s
        .split(',')
        .map(|p| p.trim().parse::<f32>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| words.wrong(format!("{flag} expects [x,y,z] numbers")))?;
    if parts.len() != 3 || parts.iter().any(|v| !v.is_finite()) {
        return Err(words.wrong(format!("{flag} expects 3 finite numbers [x,y,z]")));
    }
    Ok(Some([parts[0], parts[1], parts[2]]))
}

fn default_time() -> FilmTime {
    FilmTime {
        rate: FrameRate::new(24, 1).expect("24 fps"),
        end: Tick(TICKS_PER_SECOND * 10),
        strikes: Strikes::default(),
    }
}

fn eval_obj_pose(obj: &Object, strikes: &Strikes, tick: Tick) -> Result<ObjectPose, Error> {
    if let Some(p) = authored_key_at(obj, strikes, tick)? {
        Ok(p)
    } else {
        Ok(ObjectPose {
            pos: obj.at,
            yaw: obj.yaw,
            pitch: obj.pitch,
            roll: obj.roll,
            scale: [1.0, 1.0, 1.0],
        })
    }
}

fn resolve_when(words: &Words, raw: &str, time: &FilmTime) -> Result<(When, Tick), Error> {
    let s = raw.trim();
    let normalized = if let Some(rest) = s.strip_suffix('s').or_else(|| s.strip_suffix('S'))
        && rest.parse::<f64>().is_ok()
    {
        rest.to_owned()
    } else if let Some(rest) = s.strip_prefix('f').or_else(|| s.strip_prefix('F'))
        && !rest.is_empty()
        && rest.chars().all(|c| c.is_ascii_digit())
    {
        format!("{rest}f")
    } else {
        s.to_owned()
    };
    let when = moment(&normalized, Some(time)).map_err(|_| {
        words.wrong(format!("cannot parse time {raw:?}; use e.g. 12f, 0.5s, or a strike"))
    })?;
    let tick = when.resolve(&time.strikes)?;
    Ok((when, tick))
}

fn eval_prop_surface(
    scene: &Scene,
    strikes: &Strikes,
    scene_folder: &Path,
    prop_name: &str,
    tick: Tick,
    cached_mesh: &mut Option<Mesh>,
) -> Result<(PropSurface, Vec3, Turn, Vec3), Error> {
    let obj = scene.object(prop_name).ok_or_else(|| {
        Error::new(
            Failure::NotFound,
            "scene.unknown_name",
            format!("no object \"{prop_name}\""),
            "rendom scene show",
        )
    })?;
    let pose = eval_obj_pose(obj, strikes, tick)?;
    let middle = pose.pos;
    let turn = turn_from_angles(pose.yaw, pose.pitch, pose.roll);
    let size = [
        obj.size[0] * pose.scale[0],
        obj.size[1] * pose.scale[1],
        obj.size[2] * pose.scale[2],
    ];
    let surface = match &obj.build {
        Build::Mesh { file, .. } => {
            if cached_mesh.is_none() {
                let bytes = rendom_mesh::Bytes::read(&scene_folder.join(file))?;
                *cached_mesh = Some(Mesh::of(&bytes)?);
            }
            PropSurface::from_mesh(cached_mesh.as_ref().unwrap(), middle, turn, size)
        }
        _ => PropSurface::from_box(middle, turn, size),
    };
    Ok((surface, middle, turn, size))
}

fn actor_box_at(scene: &Scene, strikes: &Strikes, actor_name: &str, tick: Tick) -> Result<WorldBox, Error> {
    let obj = scene.object(actor_name).ok_or_else(|| {
        Error::new(
            Failure::NotFound,
            "scene.unknown_name",
            format!("no object \"{actor_name}\""),
            "rendom scene show",
        )
    })?;
    let pose = eval_obj_pose(obj, strikes, tick)?;
    let body = obj.body();
    Ok(WorldBox {
        middle: pose.pos,
        turn: turn_from_angles(pose.yaw, pose.pitch, pose.roll),
        size: [
            body[0] * pose.scale[0],
            body[1] * pose.scale[1],
            body[2] * pose.scale[2],
        ],
    })
}

fn eval_actor_clip_clock(
    actor_name: &str,
    skeleton: &Skeleton,
    state: &rendom_scene::FrameState,
    looping: bool,
) -> (Option<usize>, f32, bool) {
    let t_sec = state.tick.0 as f32 / TICKS_PER_SECOND as f32;
    let val = |suffix: &str| {
        let key = format!("{actor_name}.{suffix}");
        state.values.iter().find(|(k, _)| k.as_str() == key).map(|(_, v)| *v)
    };
    if skeleton.clips.is_empty() {
        return (None, 0.0, looping);
    }
    let clip = val("clip")
        .map_or(0, |v| v.max(0.0).round() as usize)
        .min(skeleton.clips.len() - 1);
    let dur = skeleton.clips[clip].duration;
    let anim_t = match val("time") {
        Some(explicit) => explicit,
        None => {
            let pace = val("pace").unwrap_or(1.0);
            let phase = val("phase").unwrap_or(0.0);
            t_sec * pace + phase * dur
        }
    };
    (Some(clip), anim_t, looping)
}

fn write_track(tracks: &mut Map<String, Value>, key: String, keys: Vec<(f32, f32, &'static str)>) {
    let arr: Vec<Value> = keys
        .into_iter()
        .map(|(t, v, ease)| json!({ "at": round4(t), "value": round4(v), "ease": ease }))
        .collect();
    tracks.insert(key, Value::Array(arr));
}

pub(super) fn run(words: &Words) -> Answer {
    match words.plain.as_slice() {
        [verb] if verb == "show" => show(words, None),
        [verb, actor] if verb == "show" => show(words, Some(actor.as_str())),
        [verb, actor, hold_name] if verb == "rm" => remove(words, actor, hold_name),
        [actor_side, prop] => bake_hold(words, actor_side, prop),
        _ => Err(words.wrong(
            "expected `rendom scene hold ACTOR.SIDE PROP --from WHEN --to WHEN --by NAME`, `hold show [ACTOR]`, or `hold rm ACTOR HOLD --by NAME`",
        )),
    }
}

fn show(words: &Words, filter_actor: Option<&str>) -> Answer {
    let path = words.scene();
    let (rev, scene) = SceneStore::open(path).load().map_err(of_store)?;
    let mut out = Vec::new();
    for obj in scene["objects"].as_array().into_iter().flatten() {
        let Some(name) = obj["name"].as_str() else { continue };
        if let Some(wanted) = filter_actor
            && name != wanted
        {
            continue;
        }
        let holds = obj["build"].get("holds").cloned().unwrap_or_else(|| json!([]));
        let layers = obj["build"].get("layers").cloned().unwrap_or_else(|| json!([]));
        if filter_actor.is_some()
            || !holds.as_array().is_none_or(Vec::is_empty)
            || !layers.as_array().is_none_or(Vec::is_empty)
        {
            out.push(json!({ "object": name, "holds": holds, "layers": layers }));
        }
    }
    Ok((json!({ "rev": rev, "actors": out }), Vec::new()))
}

fn remove(words: &Words, actor: &str, hold_name: &str) -> Answer {
    perform("hold", words, true, |scene| {
        let i = find_object_index(scene, actor)?;
        let mut new = scene.clone();
        let build = new["objects"][i]["build"]
            .as_object_mut()
            .ok_or_else(|| words.wrong(format!("{actor} has no mesh build")))?;
        let mut removed = false;
        for field in ["holds", "layers", "ik"] {
            if let Some(arr) = build.get_mut(field).and_then(Value::as_array_mut) {
                let before = arr.len();
                arr.retain(|e| e["name"].as_str() != Some(hold_name));
                if arr.len() < before {
                    removed = true;
                }
                if arr.is_empty() {
                    build.remove(field);
                }
            }
        }
        if !removed {
            return Err(words.wrong(format!("no hold \"{hold_name}\" on \"{actor}\"")));
        }
        if let Some(tracks) = new.get_mut("tracks").and_then(Value::as_object_mut) {
            let ik_pref = format!("{actor}.ik.{hold_name}.");
            let lay_pref = format!("{actor}.layer.{hold_name}.");
            tracks.retain(|k, _| !k.starts_with(&ik_pref) && !k.starts_with(&lay_pref));
        }
        let mut more = Map::new();
        more.insert("removed".into(), json!(hold_name));
        Ok(Made {
            ops: sections(scene, &new),
            of_present: true,
            more,
        })
    })
}

fn bake_hold(words: &Words, actor_side: &str, prop_name: &str) -> Answer {
    let (actor_name, side_override) = if let Some((a, side_str)) = actor_side.split_once('.') {
        let s = HoldSide::parse(side_str).ok_or_else(|| {
            words.wrong(format!("unknown hand side {side_str:?}; expected `left` or `right`"))
        })?;
        (a, Some(s))
    } else {
        (actor_side, None)
    };
    let grip_override = match words.get("--grip") {
        Some(g) => Some(GripKind::parse(g).ok_or_else(|| {
            words.wrong(format!("unknown grip {g:?}; expected fist, pinch, flat, or pen"))
        })?),
        None => None,
    };
    let at_override = words.get("--at").map(str::to_owned);
    let dir_override = parse_vec3_flag(words, "--dir")?;
    let to_at = parse_vec3_flag(words, "--to-at")?;
    let lead = words.number::<f32>("--lead")?.unwrap_or(0.35).clamp(0.0, 2.0);
    let release = words.number::<f32>("--release")?.unwrap_or(0.35).clamp(0.0, 2.0);
    let from_raw = words
        .get("--from")
        .ok_or_else(|| words.wrong("missing required --from WHEN (e.g. --from 12f or --from 0.5s)"))?;
    let to_raw = words
        .get("--to")
        .ok_or_else(|| words.wrong("missing required --to WHEN (e.g. --to 60f or --to 2.5s)"))?;

    let explicit_mode = if words.has("--follow") {
        Some(HoldMode::Follow)
    } else if words.has("--carry") {
        Some(HoldMode::Carry)
    } else if let Some(m) = words.get("--mode") {
        Some(HoldMode::parse(m).ok_or_else(|| {
            words.wrong(format!("unknown --mode {m:?}; expected carry or follow"))
        })?)
    } else {
        None
    };

    let path = words.scene();
    let scene_folder = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
        .to_path_buf();
    let time = words.time()?.unwrap_or_else(default_time);
    let (from_when, from_tick) = resolve_when(words, from_raw, &time)?;
    let (to_when, to_tick) = resolve_when(words, to_raw, &time)?;
    if to_tick.0 <= from_tick.0 {
        return Err(words.wrong("--to must be strictly after --from"));
    }

    let explicit_name = words.get("--name").map(str::to_owned);

    perform("hold", words, true, |scene_val| {
        let actor_idx = find_object_index(scene_val, actor_name)?;
        let prop_idx = find_object_index(scene_val, prop_name)?;
        let (_, actor_mesh) = load_object_mesh(&path, &scene_val["objects"][actor_idx], actor_name)?;
        let skeleton = actor_mesh
            .skeleton
            .as_ref()
            .ok_or_else(|| words.wrong(format!("object \"{actor_name}\" has no skeleton")))?;

        let parsed_scene = crate::load::Laid::read(&path, &time.strikes)?.solved.scene;
        let prop_obj = parsed_scene.object(prop_name).expect("prop exists");
        let looping = scene_val["objects"][actor_idx]["build"].get("hang").is_none();
        let mesh_mid = actor_mesh.middle();
        let mesh_size = actor_mesh.size();
        let mut prop_mesh_cache: Option<Mesh> = None;

        // Evaluate reference pose at `t_from` so hand, site, and grip come directly from geometry!
        let (surf_from, prop_pos_from, prop_turn_from, prop_size_from) = eval_prop_surface(
            &parsed_scene,
            &time.strikes,
            &scene_folder,
            prop_name,
            from_tick,
            &mut prop_mesh_cache,
        )?;
        let actor_box_from = actor_box_at(&parsed_scene, &time.strikes, actor_name, from_tick)?;
        let space_from = ActorSpace {
            middle: actor_box_from.middle,
            turn: actor_box_from.turn,
            size: actor_box_from.size,
            mesh_middle: mesh_mid,
            mesh_size,
        };
        let state_from = state_at(&parsed_scene, &time.strikes, from_tick)?;
        let (c0, at0, lp0) = eval_actor_clip_clock(actor_name, skeleton, &state_from, looping);
        let (_, base_worlds_from) = skeleton.eval_locals_and_worlds_with_ik(c0, at0, lp0, &[]);

        let auto = choose_hold_auto(
            skeleton,
            &surf_from,
            &space_from,
            &base_worlds_from,
            side_override.map(to_mesh_side),
            at_override.as_deref(),
            grip_override.map(to_mesh_grip),
            dir_override,
        )?;
        let side = from_mesh_side(auto.side);
        let grip = from_mesh_grip(auto.grip);
        let at_spec = auto.at_spec.clone();
        let anchor_from = auto.anchor;
        let anchor_loc_pt = auto.anchor_local_pt;
        let anchor_loc_n = auto.anchor_local_normal;
        let anchor_loc_app = auto.anchor_local_approach;
        let anchor_loc_tan = auto.anchor_local_tangent;
        let pole_loc_off = auto.pole_local_offset;
        let anchor_at_pose = |pp: Vec3, pt: Turn| -> rendom_mesh::hold::GraspAnchor {
            rendom_mesh::hold::GraspAnchor {
                point: add(pp, rotate(pt, anchor_loc_pt)),
                normal: rotate(pt, anchor_loc_n),
                approach: rotate(pt, anchor_loc_app),
                tangent: rotate(pt, anchor_loc_tan),
                thickness: anchor_from.thickness,
                span: anchor_from.span,
            }
        };
        let chosen_line = auto.reason.clone();
        let rig = HandRig::discover(skeleton, auto.side)?;

        let hold_name_raw = explicit_name.clone().unwrap_or_else(|| {
            let f_idx = ((from_tick.0 as f64 / TICKS_PER_SECOND as f64) * 24.0).round() as i64;
            format!("hold_{}_{}_{f_idx}", side.as_str(), prop_name)
        });
        let hold_name = Name::new(&hold_name_raw).map_err(|e| words.wrong(e.to_string()))?;

        // One contact rule: if the prop is already driven during (from, to) — by keys, operators,
        // or another overlapping carry hold (e.g. two hands on one object) — this hand follows it.
        let other_carries_during = parsed_scene.objects.iter().any(|o| {
            let Build::Mesh { holds, .. } = &o.build else { return false };
            holds.iter().any(|h| {
                h.prop.as_str() == prop_name
                    && h.mode == HoldMode::Carry
                    && h.name != hold_name
                    && h.from.resolve(&time.strikes).is_ok_and(|a| a.0 < to_tick.0)
                    && h.to.resolve(&time.strikes).is_ok_and(|b| b.0 > from_tick.0)
            })
        });
        let p_from_chk = eval_obj_pose(prop_obj, &time.strikes, from_tick)?;
        let mid_tick = Tick((from_tick.0 + to_tick.0) / 2);
        let p_mid_chk = eval_obj_pose(prop_obj, &time.strikes, mid_tick)?;
        let p_to_chk = eval_obj_pose(prop_obj, &time.strikes, to_tick)?;
        let moved = |a: &ObjectPose, b: &ObjectPose| -> bool {
            let d = sub(a.pos, b.pos);
            dot(d, d) > 1e-8
                || (a.yaw - b.yaw).abs() > 0.05
                || (a.pitch - b.pitch).abs() > 0.05
                || (a.roll - b.roll).abs() > 0.05
        };
        let prop_moves_during_hold = other_carries_during
            || moved(&p_from_chk, &p_mid_chk)
            || moved(&p_from_chk, &p_to_chk)
            || prop_obj.keys.iter().any(|k| {
                k.at.resolve(&time.strikes)
                    .is_ok_and(|tk| tk.0 > from_tick.0 && tk.0 < to_tick.0)
            })
            || matches!(
                &prop_obj.build,
                Build::Solid { operators, .. } | Build::Mesh { operators, .. } if !operators.nodes.is_empty()
            );
        let prop_has_on = scene_val["objects"][prop_idx]
            .get("on")
            .is_some_and(|v| !v.is_null());
        // A flat palm laid on a surface (armrest, glass pane, table) follows the surface unless
        // the user explicitly asks to carry it (--carry or --to-at).
        let prop_is_fixed = to_at.is_none()
            && (prop_moves_during_hold
                || prop_obj.class.as_str() == "stage"
                || prop_obj.class.as_str() == "furniture"
                || grip == GripKind::Flat
                || prop_has_on);
        let mode = explicit_mode.unwrap_or(if prop_is_fixed {
            HoldMode::Follow
        } else {
            HoldMode::Carry
        });

        let t_from = from_tick.0 as f32 / TICKS_PER_SECOND as f32;
        let t_to = to_tick.0 as f32 / TICKS_PER_SECOND as f32;
        let t_start = (t_from - lead).max(0.0);
        let t_end = t_to + release;
        let frame_ticks = time.rate.frame_to_tick(1).0.max(1) as f32;
        let fps = (TICKS_PER_SECOND as f32 / frame_ticks).clamp(12.0, 60.0);
        let dt = 1.0 / fps;

        // Build clean sample timestamps covering [t_start, t_end], explicitly hitting t_start, t_from, t_to, t_end.
        let mut sample_times = Vec::new();
        let mut push_t = |t: f32| {
            if sample_times.last().is_none_or(|&prev: &f32| (t - prev).abs() > 1e-4) {
                sample_times.push(t);
            }
        };
        let mut cur = t_start;
        while cur < t_end - 1e-4 {
            if cur < t_from && cur + dt > t_from + 1e-4 {
                push_t(cur);
                push_t(t_from);
            } else if cur < t_to && cur + dt > t_to + 1e-4 {
                push_t(cur);
                push_t(t_to);
            } else {
                push_t(cur);
            }
            cur += dt;
        }
        push_t(t_end);
        sample_times.sort_by(|a, b| a.total_cmp(b));
        sample_times.dedup_by(|a, b| (*a - *b).abs() <= 1e-4);

        let hand_bone_name = skeleton.nodes[rig.hand as usize].name.clone();
        let base_hand_from_w = space_from.mesh_to_world([
            base_worlds_from[rig.hand as usize][3][0] as f32,
            base_worlds_from[rig.hand as usize][3][1] as f32,
            base_worlds_from[rig.hand as usize][3][2] as f32,
        ]);
        let (wrist_from, wrist_rot_from) =
            wrist_target_for_grip(&rig, to_mesh_grip(grip), &anchor_from, space_from.uniform_scale());
        let rel_prop_pos = rotate_back(wrist_rot_from, sub(prop_pos_from, wrist_from));
        let rel_prop_turn = q_mul(invert(wrist_rot_from), prop_turn_from);

        // Compute shot tick bounds so release/lead samples near shot edges never fail with clock.outside!
        let max_shot_tick = parsed_scene
            .shots
            .iter()
            .filter_map(|s| s.to.resolve(&time.strikes).ok())
            .map(|tk| tk.0)
            .max()
            .unwrap_or(time.end.0)
            .saturating_sub(1)
            .max(0);
        let clamp_tick = |tk: Tick| Tick(tk.0.clamp(0, max_shot_tick));

        // Compute rest wrist at `t_start` and `t_end` for smooth approach and release arcs!
        let base_hand_at = |t: f32| -> Result<(Vec3, Vec3, ActorSpace, Option<usize>, f32), Error> {
            let tk = clamp_tick(Tick((f64::from(t) * TICKS_PER_SECOND as f64).round() as i64));
            let ab = actor_box_at(&parsed_scene, &time.strikes, actor_name, tk)?;
            let sp = ActorSpace {
                middle: ab.middle,
                turn: ab.turn,
                size: ab.size,
                mesh_middle: mesh_mid,
                mesh_size,
            };
            let st = state_at(&parsed_scene, &time.strikes, tk)?;
            let (ci, at, lp) = eval_actor_clip_clock(actor_name, skeleton, &st, looping);
            let (_, bw) = skeleton.eval_locals_and_worlds_with_ik(ci, at, lp, &[]);
            let hw = sp.mesh_to_world([
                bw[rig.hand as usize][3][0] as f32,
                bw[rig.hand as usize][3][1] as f32,
                bw[rig.hand as usize][3][2] as f32,
            ]);
            let sw = sp.mesh_to_world([
                bw[rig.upper_arm as usize][3][0] as f32,
                bw[rig.upper_arm as usize][3][1] as f32,
                bw[rig.upper_arm as usize][3][2] as f32,
            ]);
            Ok((hw, sw, sp, ci, at))
        };

        let mut ik_x = Vec::new();
        let mut ik_y = Vec::new();
        let mut ik_z = Vec::new();
        let mut ik_w = Vec::new();
        let mut pole_x = Vec::new();
        let mut pole_y = Vec::new();
        let mut pole_z = Vec::new();
        let mut layer_w = Vec::new();

        // Anchor weight = 0 just before t_start and just after t_end so outside the window is 100% untouched!
        if t_start > 1e-3 {
            ik_w.push((0.0, 0.0, "hold"));
            layer_w.push((0.0, 0.0, "hold"));
        }

        let mut bone_rot_tracks: BTreeMap<u32, Vec<Turn>> = BTreeMap::new();
        let mut carried_keys: Vec<(Tick, Vec3, [f32; 3], Vec3)> = Vec::new();
        let mut max_pen_mm = 0.0_f32;
        let mut max_reach_short_mm = 0.0_f32;
        let mut last_hold_wrist = wrist_from;
        let mut last_hold_prop_pos = prop_pos_from;
        let mut last_hold_prop_turn = prop_turn_from;

        for &t in &sample_times {
            let tk = Tick((f64::from(t) * TICKS_PER_SECOND as f64).round() as i64);
            let (base_hand_w, shoulder_w, space, clip_opt, anim_t) = base_hand_at(t)?;

            // Phase: lead (< t_from), active (t_from..=t_to), release (> t_to)
            let (w_ik, w_layer, open_amt, wrist_target_w, cur_surf, cur_anchor) = if t < t_from - 1e-4 {
                let u = if lead > 1e-4 { ((t - t_start) / lead).clamp(0.0, 1.0) } else { 1.0 };
                let s = smoothstep(u);
                let arc = (u * std::f32::consts::PI).sin();
                // Lift hand cleanly along normal + Z so fingers clear the prop edge while approaching!
                let lift = add(scale(anchor_from.normal, 0.035 * arc), [0.0, 0.0, 0.040 * arc]);
                let back_off = scale(anchor_from.approach, -0.045 * (1.0 - s));
                let pos = add(
                    add(scale(base_hand_w, 1.0 - s), scale(wrist_from, s)),
                    add(lift, back_off),
                );
                (s, s, 0.85 * (1.0 - s), pos, surf_from.clone(), anchor_from)
            } else if t <= t_to + 1e-4 {
                let u_hold = ((t - t_from) / (t_to - t_from).max(1e-4)).clamp(0.0, 1.0);
                match mode {
                    HoldMode::Follow => {
                        let (sf, pp, pt, _) = eval_prop_surface(
                            &parsed_scene,
                            &time.strikes,
                            &scene_folder,
                            prop_name,
                            tk,
                            &mut prop_mesh_cache,
                        )?;
                        let anc = anchor_at_pose(pp, pt);
                        let (ww, _) = wrist_target_for_grip(&rig, to_mesh_grip(grip), &anc, space.uniform_scale());
                        last_hold_wrist = ww;
                        last_hold_prop_pos = pp;
                        last_hold_prop_turn = pt;
                        (1.0, 1.0, 0.0, ww, sf, anc)
                    }
                    HoldMode::Carry => {
                        let (prop_pos_now, prop_turn_now, _wrist_now) = if let Some(dest) = to_at {
                            let s = smoothstep(u_hold);
                            let arc = (u_hold * std::f32::consts::PI).sin();
                            let pp = add(
                                add(scale(prop_pos_from, 1.0 - s), scale(dest, s)),
                                [0.0, 0.0, 0.032 * arc],
                            );
                            let ww = sub(pp, rotate(wrist_rot_from, rel_prop_pos));
                            (pp, prop_turn_from, ww)
                        } else {
                            let delta = sub(base_hand_w, base_hand_from_w);
                            let ww = add(wrist_from, delta);
                            let pp = add(ww, rotate(wrist_rot_from, rel_prop_pos));
                            let pt = q_mul(wrist_rot_from, rel_prop_turn);
                            (pp, pt, ww)
                        };
                        let sf = match &prop_mesh_cache {
                            Some(m) => PropSurface::from_mesh(m, prop_pos_now, prop_turn_now, prop_size_from),
                            None => PropSurface::from_box(prop_pos_now, prop_turn_now, prop_size_from),
                        };
                        let anc = anchor_at_pose(prop_pos_now, prop_turn_now);
                        let (ww_exact, _) = wrist_target_for_grip(&rig, to_mesh_grip(grip), &anc, space.uniform_scale());
                        last_hold_wrist = ww_exact;
                        last_hold_prop_pos = prop_pos_now;
                        last_hold_prop_turn = prop_turn_now;
                        let prop_pose_orig = eval_obj_pose(prop_obj, &time.strikes, tk)?;
                        carried_keys.push((tk, prop_pos_now, angles_from_turn(prop_turn_now), prop_pose_orig.scale));
                        (1.0, 1.0, 0.0, ww_exact, sf, anc)
                    }
                }
            } else {
                let u = if release > 1e-4 { ((t - t_to) / release).clamp(0.0, 1.0) } else { 1.0 };
                let s = 1.0 - smoothstep(u);
                let arc = (u * std::f32::consts::PI).sin();
                let lift = add(scale(anchor_from.normal, 0.035 * arc), [0.0, 0.0, 0.035 * arc]);
                let pos = add(
                    add(scale(base_hand_w, 1.0 - s), scale(last_hold_wrist, s)),
                    lift,
                );
                let sf = match &prop_mesh_cache {
                    Some(m) => PropSurface::from_mesh(m, last_hold_prop_pos, last_hold_prop_turn, prop_size_from),
                    None => PropSurface::from_box(last_hold_prop_pos, last_hold_prop_turn, prop_size_from),
                };
                let anc = anchor_at_pose(last_hold_prop_pos, last_hold_prop_turn);
                (s, s, 0.85 * (1.0 - s), pos, sf, anc)
            };

            let (base_locals, base_worlds) =
                skeleton.eval_locals_and_worlds_with_ik(clip_opt, anim_t, looping, &[]);
            // Body helps naturally (trunk lean + clavicle protraction) before the arm stretches straight!
            let body_help = solve_body_reach_help(
                skeleton,
                &rig,
                &base_locals,
                &base_worlds,
                &space,
                wrist_target_w,
                w_ik,
            );
            let pre_clip = if body_help.is_empty() {
                None
            } else {
                Some(Clip {
                    name: "body_help".into(),
                    duration: 0.0,
                    channels: body_help
                        .iter()
                        .map(|&(node, q)| Channel {
                            node,
                            interpolation: Interpolation::Linear,
                            times: vec![0.0],
                            values: Track::Rotation(vec![q]),
                        })
                        .collect(),
                })
            };
            let mid_arm = add(scale(shoulder_w, 0.5), scale(wrist_target_w, 0.5));
            let pole_w = add(mid_arm, rotate(space.turn, pole_loc_off));
            let mut ik_c = IkConstraint::two_bone(&hand_bone_name, space.world_to_mesh(wrist_target_w));
            ik_c.pole = Some(space.world_to_mesh(pole_w));
            ik_c.weight = w_ik;
            let resolved_ik = skeleton.resolve_ik(&ik_c)?;
            let pre_layers: Vec<(&Clip, f32, f32)> = pre_clip.iter().map(|c| (c, 0.0, 1.0)).collect();
            let (_, ik_worlds) = skeleton.eval_locals_and_worlds_with_ik_and_layers(
                clip_opt,
                anim_t,
                looping,
                &[resolved_ik],
                &pre_layers,
            );

            let solved = solve_hand_pose(
                skeleton,
                &rig,
                to_mesh_grip(grip),
                &cur_anchor,
                &cur_surf,
                &space,
                &ik_worlds,
                open_amt,
            );

            if t >= t_from - 1e-4 && t <= t_to + 1e-4 {
                max_pen_mm = max_pen_mm.max(solved.max_penetration_mm);
                let sh_now = space.mesh_to_world([
                    ik_worlds[rig.upper_arm as usize][3][0] as f32,
                    ik_worlds[rig.upper_arm as usize][3][1] as f32,
                    ik_worlds[rig.upper_arm as usize][3][2] as f32,
                ]);
                let reach = (rig.upper_arm_len + rig.forearm_len) * space.uniform_scale();
                let dist = dot(sub(wrist_target_w, sh_now), sub(wrist_target_w, sh_now)).sqrt();
                max_reach_short_mm = max_reach_short_mm.max((dist - reach).max(0.0) * 1000.0);
            }

            ik_x.push((t, wrist_target_w[0], "line"));
            ik_y.push((t, wrist_target_w[1], "line"));
            ik_z.push((t, wrist_target_w[2], "line"));
            ik_w.push((t, w_ik, "line"));
            pole_x.push((t, pole_w[0], "line"));
            pole_y.push((t, pole_w[1], "line"));
            pole_z.push((t, pole_w[2], "line"));
            layer_w.push((t, w_layer, "line"));

            // Keep body-help bone tracks present at every sample (falling back to base clip rot when unneeded)
            // so the layer clip has clean aligned timelines!
            for &opt_bn in &[rig.spine, rig.chest, rig.clavicle] {
                if let Some(bn) = opt_bn {
                    let q = body_help
                        .iter()
                        .find(|&&(n, _)| n == bn)
                        .map(|&(_, q)| q)
                        .unwrap_or_else(|| skeleton.nodes[bn as usize].rotation);
                    bone_rot_tracks.entry(bn).or_default().push(q);
                }
            }
            for (node_idx, q) in solved.local_rotations {
                bone_rot_tracks.entry(node_idx).or_default().push(q);
            }
        }
        // Hold weight at 0 after release so later frames stay untouched.
        ik_w.push((t_end + 1e-3, 0.0, "hold"));
        layer_w.push((t_end + 1e-3, 0.0, "hold"));

        // Drop trunk/clavicle tracks that stayed completely identical to rest (zero body help needed!)
        bone_rot_tracks.retain(|&node, rots| {
            let is_body = Some(node) == rig.spine || Some(node) == rig.chest || Some(node) == rig.clavicle;
            if !is_body {
                return true;
            }
            let r0 = skeleton.nodes[node as usize].rotation;
            rots.iter().any(|&q| {
                let d = (q[0] * r0[0] + q[1] * r0[1] + q[2] * r0[2] + q[3] * r0[3]).abs();
                d < 0.99995
            })
        });

        // Build & write the compact clip-only .glb layer!
        let channels: Vec<Channel> = bone_rot_tracks
            .into_iter()
            .map(|(node, rots)| Channel {
                node,
                interpolation: Interpolation::Linear,
                times: sample_times.clone(),
                values: Track::Rotation(rots),
            })
            .collect();
        let clip = Clip {
            name: hold_name.as_str().to_owned(),
            duration: *sample_times.last().unwrap_or(&0.0),
            channels,
        };
        let layer_rel = format!("meshes/{actor_name}.{}.glb", hold_name.as_str());
        let layer_disk = scene_folder.join(&layer_rel);
        if !words.has("--dry-run") {
            if let Some(parent) = layer_disk.parent() {
                std::fs::create_dir_all(parent).map_err(|e| {
                    Error::new(
                        Failure::Refused,
                        "hold.write_layer",
                        format!("cannot create folder for {layer_rel}: {e}"),
                        "check scene folder permissions",
                    )
                })?;
            }
            let glb_bytes = write_clip_glb(skeleton, &clip);
            std::fs::write(&layer_disk, glb_bytes).map_err(|e| {
                Error::new(
                    Failure::Refused,
                    "hold.write_layer",
                    format!("cannot write clip layer {layer_rel}: {e}"),
                    "check disk space and permissions",
                )
            })?;
        }

        // Apply scene JSON updates: actor build.{ik, layers, holds}, tracks, and (in Carry mode) prop keys!
        let mut new = scene_val.clone();
        {
            let build = new["objects"][actor_idx]["build"]
                .as_object_mut()
                .ok_or_else(|| words.wrong("actor build must be an object"))?;

            // 1) build.ik entry
            let ik_arr = build
                .entry("ik")
                .or_insert_with(|| json!([]))
                .as_array_mut()
                .ok_or_else(|| words.wrong("build.ik must be an array"))?;
            ik_arr.retain(|e| e["name"].as_str() != Some(hold_name.as_str()));
            ik_arr.push(json!({
                "name": hold_name.as_str(),
                "kind": "two_bone",
                "bone": hand_bone_name,
                "target": [round4(wrist_from[0]), round4(wrist_from[1]), round4(wrist_from[2])],
                "space": "world",
                "weight": 0.0,
            }));

            // 2) build.layers entry
            let lay_arr = build
                .entry("layers")
                .or_insert_with(|| json!([]))
                .as_array_mut()
                .ok_or_else(|| words.wrong("build.layers must be an array"))?;
            lay_arr.retain(|e| e["name"].as_str() != Some(hold_name.as_str()));
            let layer_spec = ClipLayer {
                name: hold_name.clone(),
                file: Some(layer_rel.clone()),
                clip: Some(hold_name.as_str().to_owned()),
            };
            lay_arr.push(json!(layer_spec));

            // 3) build.holds entry
            let hold_arr = build
                .entry("holds")
                .or_insert_with(|| json!([]))
                .as_array_mut()
                .ok_or_else(|| words.wrong("build.holds must be an array"))?;
            hold_arr.retain(|e| e["name"].as_str() != Some(hold_name.as_str()));
            let hold_record = HandHold {
                name: hold_name.clone(),
                side,
                prop: Name::new(prop_name).map_err(|e| words.wrong(e.to_string()))?,
                at: at_spec.clone(),
                dir: dir_override,
                grip,
                from: from_when.clone(),
                to: to_when.clone(),
                mode,
                lead,
                release,
            };
            hold_arr.push(json!(hold_record));
        }

        // 4) Spline tracks for IK and layer weight
        let tracks = new
            .as_object_mut()
            .expect("scene object")
            .entry("tracks")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .ok_or_else(|| words.wrong("tracks must be an object"))?;
        let ik_pref = format!("{actor_name}.ik.{}", hold_name.as_str());
        write_track(tracks, format!("{ik_pref}.x"), ik_x);
        write_track(tracks, format!("{ik_pref}.y"), ik_y);
        write_track(tracks, format!("{ik_pref}.z"), ik_z);
        write_track(tracks, format!("{ik_pref}.weight"), ik_w);
        write_track(tracks, format!("{ik_pref}.pole.x"), pole_x);
        write_track(tracks, format!("{ik_pref}.pole.y"), pole_y);
        write_track(tracks, format!("{ik_pref}.pole.z"), pole_z);
        write_track(
            tracks,
            format!("{actor_name}.layer.{}.weight", hold_name.as_str()),
            layer_w,
        );

        // 5) Ordinary editable `object.keys` on prop (in Carry mode)!
        let mut wrote_keys = Value::Null;
        if mode == HoldMode::Carry && !carried_keys.is_empty() {
            let prop_val = new["objects"][prop_idx]
                .as_object_mut()
                .ok_or_else(|| words.wrong("prop must be an object"))?;
            let existing: Vec<Value> = prop_val
                .get("keys")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();

            let mut merged: Vec<(i64, Value)> = Vec::new();
            let mut has_before = false;
            let mut has_after = false;
            for kv in existing {
                if let Some(when_val) = kv.get("at")
                    && let Ok(w) = serde_json::from_value::<When>(when_val.clone())
                    && let Ok(tk) = w.resolve(&time.strikes)
                {
                    if tk.0 < from_tick.0 {
                        has_before = true;
                        merged.push((tk.0, kv));
                    } else if tk.0 > to_tick.0 {
                        has_after = true;
                        merged.push((tk.0, kv));
                    }
                }
            }
            // Keep prop stationary at its starting pose before `from_tick` if no earlier keys exist!
            if !has_before && from_tick.0 > 0 {
                let p0 = eval_obj_pose(prop_obj, &time.strikes, Tick(0))?;
                merged.push((
                    0,
                    json!({
                        "at": 0,
                        "pos": [round4(p0.pos[0]), round4(p0.pos[1]), round4(p0.pos[2])],
                        "yaw": round4(p0.yaw),
                        "pitch": round4(p0.pitch),
                        "roll": round4(p0.roll),
                        "scale": [round4(p0.scale[0]), round4(p0.scale[1]), round4(p0.scale[2])],
                        "ease": "hold",
                    }),
                ));
            }
            let n_k = carried_keys.len();
            for (idx, (tk, pos, ang, sc)) in carried_keys.iter().enumerate() {
                let ease = if idx + 1 == n_k && !has_after { "hold" } else { "line" };
                let sec = tk.0 as f32 / TICKS_PER_SECOND as f32;
                merged.push((
                    tk.0,
                    json!({
                        "at": round4(sec),
                        "pos": [round4(pos[0]), round4(pos[1]), round4(pos[2])],
                        "yaw": round4(ang[0]),
                        "pitch": round4(ang[1]),
                        "roll": round4(ang[2]),
                        "scale": [round4(sc[0]), round4(sc[1]), round4(sc[2])],
                        "ease": ease,
                    }),
                ));
            }
            merged.sort_by_key(|(tk, _)| *tk);
            merged.dedup_by_key(|(tk, _)| *tk);
            let final_keys: Vec<Value> = merged.into_iter().map(|(_, v)| v).collect();
            prop_val.insert("keys".into(), Value::Array(final_keys));
            wrote_keys = json!({
                "object": prop_name,
                "count": carried_keys.len(),
                "from": round4(t_from),
                "to": round4(t_to),
                "undo": "rendom scene undo",
            });
        }

        let mut more = Map::new();
        more.insert("chosen".into(), json!(chosen_line));
        more.insert("hold".into(), json!(hold_name.as_str()));
        more.insert("actor".into(), json!(actor_name));
        more.insert("side".into(), json!(side.as_str()));
        more.insert("prop".into(), json!(prop_name));
        more.insert("grip".into(), json!(grip.as_str()));
        more.insert("mode".into(), json!(mode.as_str()));
        more.insert("layer_file".into(), json!(layer_rel));
        more.insert("max_penetration_mm".into(), json!(round4(max_pen_mm)));
        more.insert("reach_shortfall_mm".into(), json!(round4(max_reach_short_mm)));
        if !wrote_keys.is_null() {
            more.insert("wrote_keys".into(), wrote_keys);
        }
        Ok(Made {
            ops: sections(scene_val, &new),
            of_present: true,
            more,
        })
    })
}

/// Audits all declarative `build.holds` in `scene` for `rendom scene check`:
/// - finger penetrating the held prop (`hold.finger_inside`),
/// - hand out of reach (`hold.out_of_reach`),
/// - carried prop left floating held by nobody (`hold.unheld`).
pub(super) fn check_holds(
    scene: &Scene,
    strikes: &Strikes,
    scene_folder: &Path,
) -> Vec<Error> {
    let mut warnings = Vec::new();
    let mut carried_intervals: BTreeMap<String, Vec<(i64, i64)>> = BTreeMap::new();
    let mut prop_meshes: BTreeMap<String, Option<Mesh>> = BTreeMap::new();

    for obj in &scene.objects {
        let Build::Mesh { file, ik, layers, holds, hang, .. } = &obj.build else {
            continue;
        };
        if holds.is_empty() {
            continue;
        }
        let Ok(bytes) = rendom_mesh::Bytes::read(&scene_folder.join(file)) else {
            continue;
        };
        let Ok(actor_mesh) = Mesh::of(&bytes) else {
            continue;
        };
        let Some(skeleton) = actor_mesh.skeleton.as_ref() else {
            continue;
        };
        // Load actor clip layers
        let mut loaded_layers: Vec<(String, Clip)> = Vec::new();
        for spec in layers {
            let clip_wanted = spec.clip.as_deref().unwrap_or(spec.name.as_str());
            if let Some(rel) = spec.file.as_deref() {
                if let Ok(raw) = std::fs::read(scene_folder.join(rel))
                    && let Ok(clip) = read_clip_glb(&raw, skeleton, Some(clip_wanted))
                {
                    loaded_layers.push((spec.name.as_str().to_owned(), clip));
                }
            } else if let Some(ci) = skeleton.clip_index(clip_wanted) {
                loaded_layers.push((spec.name.as_str().to_owned(), skeleton.clips[ci].clone()));
            }
        }
        let mesh_mid = actor_mesh.middle();
        let mesh_size = actor_mesh.size();
        let looping = hang.is_none();

        for hold in holds {
            let Ok(from_tk) = hold.from.resolve(strikes) else { continue };
            let Ok(to_tk) = hold.to.resolve(strikes) else { continue };
            if hold.mode == HoldMode::Carry {
                carried_intervals
                    .entry(hold.prop.as_str().to_owned())
                    .or_default()
                    .push((from_tk.0, to_tk.0));
            }
            let Ok(rig) = HandRig::discover(skeleton, to_mesh_side(hold.side)) else {
                continue;
            };
            let Some(prop_obj) = scene.object(hold.prop.as_str()) else {
                warnings.push(Error::new(
                    Failure::Refused,
                    "hold.missing_prop",
                    format!("hold \"{}\" on \"{}\" references unknown prop \"{}\"", hold.name, obj.name, hold.prop),
                    "remove the stale hold or add the prop",
                ));
                continue;
            };
            let _ = prop_obj;

            // Sample up to 9 moments across [from, to]
            let steps = 8usize;
            let mut worst_pen_mm = 0.0_f32;
            let mut worst_finger = String::new();
            let mut worst_pen_t = 0.0_f32;
            let mut worst_reach_mm = 0.0_f32;
            let mut worst_reach_t = 0.0_f32;
            let mut worst_wrist_over = 0.0_f32;
            let mut worst_wrist_bend = 0.0_f32;
            let mut worst_wrist_side = 0.0_f32;
            let mut worst_wrist_t = 0.0_f32;
            let mut not_held_info: Option<(usize, f32, f32)> = None;

            for s in 0..=steps {
                let tk = Tick(
                    from_tk.0 + ((to_tk.0 - from_tk.0) as f64 * (s as f64 / steps as f64)).round() as i64,
                );
                let Ok(state) = state_at(scene, strikes, tk) else { continue };
                let Ok(abox) = actor_box_at(scene, strikes, obj.name.as_str(), tk) else { continue };
                let cached = prop_meshes.entry(hold.prop.as_str().to_owned()).or_insert(None);
                let Ok((surf, _, _, _)) = eval_prop_surface(
                    scene,
                    strikes,
                    scene_folder,
                    hold.prop.as_str(),
                    tk,
                    cached,
                ) else {
                    continue;
                };
                let t_sec = tk.0 as f32 / TICKS_PER_SECOND as f32;
                let val_key = |k: &str| state.values.iter().find(|(n, _)| n.as_str() == k).map(|(_, v)| *v);
                let mut resolved = Vec::new();
                let mut wrist_target_w = abox.middle;
                for target in ik {
                    let prefix = format!("{}.ik.{}", obj.name, target.name);
                    let mut tgt = [
                        val_key(&format!("{prefix}.x")).unwrap_or(target.target[0]),
                        val_key(&format!("{prefix}.y")).unwrap_or(target.target[1]),
                        val_key(&format!("{prefix}.z")).unwrap_or(target.target[2]),
                    ];
                    let weight = val_key(&format!("{prefix}.weight")).unwrap_or(target.weight);
                    let mut pole = target.pole;
                    if let (Some(px), Some(py), Some(pz)) = (
                        val_key(&format!("{prefix}.pole.x")),
                        val_key(&format!("{prefix}.pole.y")),
                        val_key(&format!("{prefix}.pole.z")),
                    ) {
                        pole = Some([px, py, pz]);
                    }
                    if target.name == hold.name {
                        wrist_target_w = tgt;
                    }
                    if target.space == IkSpace::World {
                        tgt = world_to_mesh_point(tgt, abox.middle, abox.turn, abox.size, mesh_mid, mesh_size);
                        pole = pole.map(|p| {
                            world_to_mesh_point(p, abox.middle, abox.turn, abox.size, mesh_mid, mesh_size)
                        });
                    }
                    let mut c = IkConstraint::two_bone(target.bone.as_str(), tgt);
                    c.pole = pole;
                    c.weight = weight;
                    if let Ok(r) = skeleton.resolve_ik(&c) {
                        resolved.push(r);
                    }
                }
                let (clip_opt, anim_t, lp) = eval_actor_clip_clock(obj.name.as_str(), skeleton, &state, looping);
                let layer_refs: Vec<(&Clip, f32, f32)> = loaded_layers
                    .iter()
                    .map(|(lname, lclip)| {
                        let w = val_key(&format!("{}.layer.{lname}.weight", obj.name)).unwrap_or(1.0);
                        (lclip, t_sec, w)
                    })
                    .collect();
                let (_, worlds) = skeleton.eval_locals_and_worlds_with_ik_and_layers(
                    clip_opt,
                    anim_t,
                    lp,
                    &resolved,
                    &layer_refs,
                );
                let space = ActorSpace {
                    middle: abox.middle,
                    turn: abox.turn,
                    size: abox.size,
                    mesh_middle: mesh_mid,
                    mesh_size,
                };
                let audit = audit_hand_contact(
                    skeleton,
                    &rig,
                    to_mesh_grip(hold.grip),
                    &worlds,
                    &space,
                    &surf,
                    wrist_target_w,
                );
                if audit.max_penetration_mm > worst_pen_mm {
                    worst_pen_mm = audit.max_penetration_mm;
                    worst_finger = audit.deepest_finger.unwrap_or_else(|| "finger".into());
                    worst_pen_t = t_sec;
                }
                if audit.reach_shortfall_mm > worst_reach_mm {
                    worst_reach_mm = audit.reach_shortfall_mm;
                    worst_reach_t = t_sec;
                }
                if audit.wrist_over_deg > worst_wrist_over {
                    worst_wrist_over = audit.wrist_over_deg;
                    worst_wrist_bend = audit.wrist_bend_deg;
                    worst_wrist_side = audit.wrist_side_deg;
                    worst_wrist_t = t_sec;
                }
                if matches!(hold.grip, GripKind::Pinch | GripKind::Fist) && !audit.opposing_contacts {
                    if not_held_info.is_none() {
                        not_held_info = Some((audit.contact_count, audit.best_opposition_dot, t_sec));
                    }
                }
            }

            if worst_pen_mm > 1.8 {
                warnings.push(Error::new(
                    Failure::Refused,
                    "hold.finger_inside",
                    format!(
                        "{}.{} ({}) {} inside \"{}\" by {:.1} mm at {:.2}s",
                        obj.name,
                        hold.side.as_str(),
                        hold.name,
                        worst_finger,
                        hold.prop,
                        worst_pen_mm,
                        worst_pen_t
                    ),
                    "re-bake with `rendom scene hold` or adjust --at / --grip",
                ));
            }
            if worst_reach_mm > 3.0 {
                warnings.push(Error::new(
                    Failure::Refused,
                    "hold.out_of_reach",
                    format!(
                        "{}.{} ({}) out of reach of \"{}\" by {:.1} mm at {:.2}s",
                        obj.name,
                        hold.side.as_str(),
                        hold.name,
                        hold.prop,
                        worst_reach_mm,
                        worst_reach_t
                    ),
                    "move the figure closer or shorten --to-at",
                ));
            }
            if worst_wrist_over > 0.5 {
                warnings.push(Error::new(
                    Failure::Refused,
                    "hold.wrist",
                    format!(
                        "{}.{} ({}) wrist over limit by {:.1} deg (bend {:.0}/60 deg, side {:.0}/25 deg) at {:.2}s",
                        obj.name,
                        hold.side.as_str(),
                        hold.name,
                        worst_wrist_over,
                        worst_wrist_bend,
                        worst_wrist_side,
                        worst_wrist_t
                    ),
                    "re-bake with `rendom scene hold` so elbow swing and forearm twist align the wrist",
                ));
            }
            if let Some((contacts, best_dot, t_bad)) = not_held_info {
                warnings.push(Error::new(
                    Failure::Refused,
                    "hold.not_held",
                    format!(
                        "{}.{} ({}) does not hold \"{}\" with two opposing contacts ({contacts} contacts, best dot {best_dot:.2}) at {t_bad:.2}s",
                        obj.name,
                        hold.side.as_str(),
                        hold.name,
                        hold.prop
                    ),
                    "re-bake with `rendom scene hold` so thumb and fingers oppose across the prop",
                ));
            }
        }
    }

    // Check carried props for gaps where the thing is floating and held by nobody!
    let is_supported = |prop_name: &str, tk: Tick| -> bool {
        let Some(pobj) = scene.object(prop_name) else { return true };
        let Ok(pose) = eval_obj_pose(pobj, strikes, tk) else {
            return true;
        };
        let p_bot = pose.pos[2] - 0.5 * pobj.size[2] * pose.scale[2];
        if p_bot <= 0.04 {
            return true;
        }
        // Check if resting on any other non-actor object's top surface
        for other in &scene.objects {
            if other.name.as_str() == prop_name {
                continue;
            }
            if matches!(&other.build, Build::Mesh { holds, .. } if !holds.is_empty()) {
                continue;
            }
            let Ok(op) = eval_obj_pose(other, strikes, tk) else { continue };
            let top = op.pos[2] + 0.5 * other.size[2] * op.scale[2];
            if (p_bot - top).abs() <= 0.045
                && (pose.pos[0] - op.pos[0]).abs() <= 0.5 * (other.size[0] * op.scale[0] + pobj.size[0] * pose.scale[0]) + 0.03
                && (pose.pos[1] - op.pos[1]).abs() <= 0.5 * (other.size[1] * op.scale[1] + pobj.size[1] * pose.scale[1]) + 0.03
            {
                return true;
            }
        }
        false
    };

    let max_shot_tick = scene
        .shots
        .iter()
        .filter_map(|s| s.to.resolve(strikes).ok())
        .map(|tk| tk.0)
        .max()
        .unwrap_or(i64::MAX);

    for (prop_name, mut spans) in carried_intervals {
        spans.sort_by_key(|&(a, _)| a);
        // Merge overlapping intervals
        let mut merged: Vec<(i64, i64)> = Vec::new();
        for (a, b) in spans {
            if let Some(last) = merged.last_mut()
                && a <= last.1 + 100
            {
                last.1 = last.1.max(b);
            } else {
                merged.push((a, b));
            }
        }
        // Check gaps between consecutive holds
        for w in merged.windows(2) {
            let mid_tk = Tick((w[0].1 + w[1].0) / 2);
            if !is_supported(&prop_name, mid_tk) {
                let t0 = w[0].1 as f32 / TICKS_PER_SECOND as f32;
                let t1 = w[1].0 as f32 / TICKS_PER_SECOND as f32;
                warnings.push(Error::new(
                    Failure::Refused,
                    "hold.unheld",
                    format!("\"{prop_name}\" is held by nobody between {t0:.2}s and {t1:.2}s"),
                    "close the handoff gap so the next hold starts when the first releases",
                ));
            }
        }
        // Check after the last hold ends (only if the shot continues past release!)
        if let Some(&(_, end_tk)) = merged.last()
            && end_tk + TICKS_PER_SECOND / 8 < max_shot_tick
        {
            let after_tk = Tick(end_tk + TICKS_PER_SECOND / 4);
            if !is_supported(&prop_name, after_tk) {
                let te = end_tk as f32 / TICKS_PER_SECOND as f32;
                warnings.push(Error::new(
                    Failure::Refused,
                    "hold.unheld",
                    format!("\"{prop_name}\" is released in mid-air and held by nobody after {te:.2}s"),
                    "set --to-at on a surface or hand off to another figure",
                ));
            }
        }
    }

    warnings
}
