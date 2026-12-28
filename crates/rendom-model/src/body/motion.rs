//! Procedural quadruped motions with analytical 2-bone leg IK and zero-slide paw planting:
//! - `sit`: folded haunches, upright chest, breathing ribs, sweeping tail-tip wave, all 4 paws planted on Z = 0
//! - `walk_in_place` & `walk_forward`: exact feline 4-beat lateral footfall order
//!   (hind left -> front left -> hind right -> front right), pinned ground contact,
//!   shoulder blade piston motion, spine wave, steady head, and counterweight tail sway.

use super::rig::{quat_axis_angle, quat_mul};
use super::spec::{MotionKind, MotionSpec, ResolvedBody};
use rendom_core::math::{Turn, Vec3, add, cross, dot, normalize, rotate, scale, sub};
use rendom_mesh::{Channel, Clip, Interpolation, Track};

const FPS: u32 = 30;

fn quat_from_to(from: Vec3, to: Vec3) -> Turn {
    let f = normalize(from);
    let t = normalize(to);
    let d = dot(f, t).clamp(-1.0, 1.0);
    if d > 0.99999 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    if d < -0.99999 {
        let orth = if f[0].abs() < 0.8 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let axis = normalize(cross(f, orth));
        return [axis[0], axis[1], axis[2], 0.0];
    }
    let axis = cross(f, t);
    let w = 1.0 + d;
    let len = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2] + w * w).sqrt();
    [axis[0] / len, axis[1] / len, axis[2] / len, w / len]
}

fn quat_conj(q: Turn) -> Turn {
    [-q[0], -q[1], -q[2], q[3]]
}

/// Solve analytical 2-bone IK in world space:
/// returns world positions `(mid_pos, end_pos)` for lengths `l1, l2` from `root_pos` to `target`,
/// bending the middle joint toward `pole_dir` (unit vector).
fn solve_two_bone_world(
    root_pos: Vec3,
    target: Vec3,
    l1: f32,
    l2: f32,
    pole_dir: Vec3,
) -> (Vec3, Vec3) {
    let to_t = sub(target, root_pos);
    let raw_dist = dot(to_t, to_t).sqrt();
    let min_d = (l1 - l2).abs() + 0.002;
    let max_d = (l1 + l2) * 0.998;
    let dist = raw_dist.clamp(min_d, max_d);
    let dir = if raw_dist > 1e-6 {
        scale(to_t, 1.0 / raw_dist)
    } else {
        [0.0, 0.0, -1.0]
    };

    // Orthogonalize pole direction perpendicular to `dir`.
    let p_proj = sub(pole_dir, scale(dir, dot(pole_dir, dir)));
    let p_len = dot(p_proj, p_proj).sqrt();
    let bend_dir = if p_len > 1e-5 {
        scale(p_proj, 1.0 / p_len)
    } else {
        [0.0, 1.0, 0.0]
    };

    let cos_a = ((l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist)).clamp(-1.0, 1.0);
    let sin_a = (1.0 - cos_a * cos_a).max(0.0).sqrt();
    let mid = add(
        root_pos,
        add(scale(dir, l1 * cos_a), scale(bend_dir, l1 * sin_a)),
    );
    let end = add(root_pos, scale(dir, dist));
    (mid, end)
}

/// Forward-kinematics state over `ResolvedBody::joints` (all rest rotations are identity!).
struct PoseState {
    local_t: Vec<Vec3>,
    local_r: Vec<Turn>,
}

impl PoseState {
    fn rest(body: &ResolvedBody) -> Self {
        let local_t = body
            .joints
            .iter()
            .map(|j| match j.parent {
                Some(p) => sub(j.at, body.joints[p].at),
                None => j.at,
            })
            .collect();
        let local_r = vec![[0.0, 0.0, 0.0, 1.0]; body.joints.len()];
        Self { local_t, local_r }
    }

    fn eval_worlds(&self, body: &ResolvedBody) -> (Vec<Vec3>, Vec<Turn>) {
        let n = body.joints.len();
        let mut pos = vec![[0.0; 3]; n];
        let mut rot = vec![[0.0, 0.0, 0.0, 1.0]; n];
        for (i, j) in body.joints.iter().enumerate() {
            if let Some(p) = j.parent {
                pos[i] = add(pos[p], rotate(rot[p], self.local_t[i]));
                rot[i] = quat_mul(rot[p], self.local_r[i]);
            } else {
                pos[i] = self.local_t[i];
                rot[i] = self.local_r[i];
            }
        }
        (pos, rot)
    }

    /// Aim bone `idx` so its child `child_idx` points along `desired_world_dir` (updating `local_r[idx]`).
    fn aim_bone(&mut self, body: &ResolvedBody, idx: usize, child_idx: usize, desired_world_dir: Vec3) {
        let (_, w_rots) = self.eval_worlds(body);
        let parent_rot = body.joints[idx]
            .parent
            .map_or([0.0, 0.0, 0.0, 1.0], |p| w_rots[p]);
        let rest_bone = sub(body.joints[child_idx].at, body.joints[idx].at);
        let desired_local = rotate(quat_conj(parent_rot), desired_world_dir);
        self.local_r[idx] = quat_from_to(rest_bone, desired_local);
    }
}

fn len3(v: Vec3) -> f32 {
    dot(v, v).sqrt()
}

/// Solve a quadruped foreleg (`shoulder -> elbow -> wrist -> paw`) to plant `paw` at `paw_target`.
fn solve_foreleg(
    pose: &mut PoseState,
    body: &ResolvedBody,
    sh: usize,
    el: usize,
    wr: usize,
    paw: usize,
    paw_target: Vec3,
    paw_pitch_rad: f32,
) {
    let l_upper = len3(sub(body.joints[el].at, body.joints[sh].at));
    let l_lower = len3(sub(body.joints[wr].at, body.joints[el].at));
    let rest_wr_to_paw = sub(body.joints[paw].at, body.joints[wr].at);

    // Wrist sits above paw target (rotated slightly during swing flexion).
    let q_paw = quat_axis_angle([1.0, 0.0, 0.0], paw_pitch_rad);
    let wr_to_paw_world = rotate(q_paw, rest_wr_to_paw);
    let wr_target = sub(paw_target, wr_to_paw_world);

    let (w_pos, _) = pose.eval_worlds(body);
    let sh_pos = w_pos[sh];
    // Feline elbow bends cleanly backward (+Y).
    let (el_pos, wr_pos) = solve_two_bone_world(sh_pos, wr_target, l_upper, l_lower, [0.0, 1.0, -0.15]);

    pose.aim_bone(body, sh, el, sub(el_pos, sh_pos));
    pose.aim_bone(body, el, wr, sub(wr_pos, el_pos));
    pose.aim_bone(body, wr, paw, wr_to_paw_world);
}

/// Sink the shoulder blade just as far as a planted paw needs: a leg that is too short for its
/// step would lift the paw off the ground instead.
fn lower_shoulder_to_reach(
    pose: &mut PoseState,
    body: &ResolvedBody,
    rig: &QuadrupedRig,
    s: usize,
    paw_target: Vec3,
) {
    let (sh, el, wr, paw) = (rig.sh[s], rig.el[s], rig.wr[s], rig.paw_f[s]);
    let reach = 0.998
        * (len3(sub(body.joints[el].at, body.joints[sh].at))
            + len3(sub(body.joints[wr].at, body.joints[el].at)));
    let wrist = sub(paw_target, sub(body.joints[paw].at, body.joints[wr].at));
    // the blade hangs on a chest that is itself a little turned, so the second pass takes the rest
    for _ in 0..2 {
        let (places, _) = pose.eval_worlds(body);
        let away = sub(places[sh], wrist);
        let flat = away[0] * away[0] + away[1] * away[1];
        let over = away[2] - (reach * reach - flat).max(0.0).sqrt();
        if over <= 0.0 {
            break;
        }
        pose.local_t[rig.scap[s]][2] -= over;
    }
}

/// Solve a quadruped hindleg (`hip -> knee -> hock -> paw`) to plant `paw` at `paw_target`.
fn solve_hindleg(
    pose: &mut PoseState,
    body: &ResolvedBody,
    hip: usize,
    knee: usize,
    hock: usize,
    paw: usize,
    paw_target: Vec3,
    hock_pitch_rad: f32,
) {
    let l_thigh = len3(sub(body.joints[knee].at, body.joints[hip].at));
    let l_gaskin = len3(sub(body.joints[hock].at, body.joints[knee].at));
    let rest_hock_to_paw = sub(body.joints[paw].at, body.joints[hock].at);

    // Place hock naturally above the planted/swung paw target.
    let q_h = quat_axis_angle([1.0, 0.0, 0.0], hock_pitch_rad);
    let hock_to_paw_world = rotate(q_h, rest_hock_to_paw);
    let hock_target = sub(paw_target, hock_to_paw_world);

    let (w_pos, _) = pose.eval_worlds(body);
    let hip_pos = w_pos[hip];
    // Feline stifle (knee) bends cleanly forward (-Y) and slightly outward.
    let side = body.joints[hip].side as f32;
    let pole = [side * 0.12, -1.0, 0.10];
    let (knee_pos, hock_pos) = solve_two_bone_world(hip_pos, hock_target, l_thigh, l_gaskin, pole);

    pose.aim_bone(body, hip, knee, sub(knee_pos, hip_pos));
    pose.aim_bone(body, knee, hock, sub(hock_pos, knee_pos));
    pose.aim_bone(body, hock, paw, hock_to_paw_world);
}

fn emit_clip(body: &ResolvedBody, name: &str, times: Vec<f32>, frames: &[PoseState]) -> Clip {
    let n_joints = body.joints.len();
    let rest = PoseState::rest(body);
    let mut channels = Vec::new();
    for ji in 0..n_joints {
        let mut t_changed = false;
        let mut r_changed = false;
        let mut ts = Vec::with_capacity(frames.len());
        let mut rs = Vec::with_capacity(frames.len());
        for f in frames {
            let t = f.local_t[ji];
            let r = f.local_r[ji];
            if len3(sub(t, rest.local_t[ji])) > 1e-5 {
                t_changed = true;
            }
            if (r[0] - rest.local_r[ji][0]).abs() > 1e-5
                || (r[1] - rest.local_r[ji][1]).abs() > 1e-5
                || (r[2] - rest.local_r[ji][2]).abs() > 1e-5
                || (r[3] - rest.local_r[ji][3]).abs() > 1e-5
            {
                r_changed = true;
            }
            ts.push(t);
            rs.push(r);
        }
        // Keep shortest-arc quaternion continuity between adjacent keyframes.
        for k in 1..rs.len() {
            let prev = rs[k - 1];
            let cur = rs[k];
            let d = prev[0] * cur[0] + prev[1] * cur[1] + prev[2] * cur[2] + prev[3] * cur[3];
            if d < 0.0 {
                rs[k] = [-cur[0], -cur[1], -cur[2], -cur[3]];
            }
        }
        if t_changed {
            channels.push(Channel {
                node: ji as u32,
                interpolation: Interpolation::Linear,
                times: times.clone(),
                values: Track::Translation(ts),
            });
        }
        if r_changed {
            channels.push(Channel {
                node: ji as u32,
                interpolation: Interpolation::Linear,
                times: times.clone(),
                values: Track::Rotation(rs),
            });
        }
    }
    let duration = times.last().copied().unwrap_or(0.0);
    Clip {
        name: name.to_owned(),
        duration,
        channels,
    }
}

struct QuadrupedRig {
    pelvis: usize,
    spine_mid: usize,
    chest: usize,
    neck_base: usize,
    neck_mid: usize,
    head: usize,
    tail: Vec<usize>,
    scap: [usize; 2],
    sh: [usize; 2],
    el: [usize; 2],
    wr: [usize; 2],
    paw_f: [usize; 2],
    hip: [usize; 2],
    knee: [usize; 2],
    hock: [usize; 2],
    paw_b: [usize; 2],
    ear_l: Option<usize>,
    ear_r: Option<usize>,
}

fn find_quadruped(body: &ResolvedBody) -> Option<QuadrupedRig> {
    let idx = |name: &str| body.joint_index.get(name).copied();
    let tail: Vec<usize> = body
        .joints
        .iter()
        .enumerate()
        .filter(|(_, j)| j.name.starts_with("tail_"))
        .map(|(i, _)| i)
        .collect();
    Some(QuadrupedRig {
        pelvis: idx("pelvis")?,
        spine_mid: idx("spine_mid")?,
        chest: idx("chest")?,
        neck_base: idx("neck_base")?,
        neck_mid: idx("neck_mid")?,
        head: idx("head")?,
        tail,
        scap: [idx("scapula_L")?, idx("scapula_R")?],
        sh: [idx("shoulder_L")?, idx("shoulder_R")?],
        el: [idx("elbow_L")?, idx("elbow_R")?],
        wr: [idx("wrist_L")?, idx("wrist_R")?],
        paw_f: [idx("paw_F_L")?, idx("paw_F_R")?],
        hip: [idx("hip_L")?, idx("hip_R")?],
        knee: [idx("knee_L")?, idx("knee_R")?],
        hock: [idx("hock_L")?, idx("hock_R")?],
        paw_b: [idx("paw_B_L")?, idx("paw_B_R")?],
        ear_l: idx("ear_base_L"),
        ear_r: idx("ear_base_R"),
    })
}

/// Generate all clips declared in `body.motions`.
pub fn build_motions(body: &ResolvedBody) -> Vec<Clip> {
    let mut clips = Vec::new();
    for spec in &body.motions {
        if let Some(clip) = build_one_motion(body, spec) {
            clips.push(clip);
        }
    }
    clips
}

fn build_one_motion(body: &ResolvedBody, spec: &MotionSpec) -> Option<Clip> {
    let rig = find_quadruped(body)?;
    match spec.kind {
        MotionKind::Sit => Some(build_sit_clip(body, &rig, spec)),
        MotionKind::WalkInPlace => Some(build_walk_clip(body, &rig, spec, false)),
        MotionKind::WalkForward => Some(build_walk_clip(body, &rig, spec, true)),
        MotionKind::IdleBreath => Some(build_idle_clip(body, &rig, spec)),
        MotionKind::BendTest => Some(build_bend_test_clip(body, &rig, spec)),
    }
}

/// Sitting cat: haunches folded cleanly on ground, spine upright ~46 deg, front paws planted
/// close together, ribcage breathing, subtle ear twitch, tail curled gracefully with waving tip.
fn build_sit_clip(body: &ResolvedBody, rig: &QuadrupedRig, spec: &MotionSpec) -> Clip {
    let duration = spec.duration_s.unwrap_or(4.0).max(0.5);
    let steps = (duration * FPS as f32).round() as usize;
    let mut times = Vec::with_capacity(steps + 1);
    let mut frames = Vec::with_capacity(steps + 1);
    let deg = f32::to_radians;

    // Rest paw contact heights (usually near 0.015 m joint height above sole Z=0).
    let rest_pf = [body.joints[rig.paw_f[0]].at, body.joints[rig.paw_f[1]].at];
    let rest_pb = [body.joints[rig.paw_b[0]].at, body.joints[rig.paw_b[1]].at];

    for k in 0..=steps {
        let t = duration * (k as f32 / steps as f32);
        let phase = 2.0 * std::f32::consts::PI * (t / duration);
        let breath = (phase * 2.0).sin(); // 2 slow breaths per 4s loop
        let tail_wave = phase.sin();
        let tail_wave2 = (phase - 0.85).sin();
        let head_look = (phase).sin();

        let mut pose = PoseState::rest(body);

        // Lower pelvis cleanly onto the ground (rump resting on floor), upright feline chest,
        // front paws strictly on Z = 0, whole hind foot (hock-to-toes) flat along the floor beside them.
        pose.local_t[rig.pelvis] = add(
            body.joints[rig.pelvis].at,
            [0.0, 0.024, -0.166 + 0.0018 * breath],
        );
        pose.local_r[rig.pelvis] = quat_axis_angle([1.0, 0.0, 0.0], deg(-30.0));
        pose.local_r[rig.spine_mid] = quat_axis_angle([1.0, 0.0, 0.0], deg(-9.0 + 1.4 * breath));
        pose.local_r[rig.chest] = quat_axis_angle([1.0, 0.0, 0.0], deg(17.0 + 1.8 * breath));

        // Counter-pitch neck & head so cat sits regal and looks level straight ahead.
        pose.local_r[rig.neck_base] = quat_axis_angle([1.0, 0.0, 0.0], deg(14.0 - 1.2 * breath));
        pose.local_r[rig.neck_mid] = quat_mul(
            quat_axis_angle([1.0, 0.0, 0.0], deg(7.0)),
            quat_axis_angle([0.0, 0.0, 1.0], deg(5.5 * head_look)),
        );
        pose.local_r[rig.head] = quat_mul(
            quat_axis_angle([1.0, 0.0, 0.0], deg(1.0)),
            quat_axis_angle([0.0, 1.0, 0.0], deg(2.8 * head_look)),
        );

        // Subtle ear alertness micro-flick around t = 1.6s.
        let ear_flick = (-(t - 1.6).powi(2) / 0.025).exp();
        if let Some(el) = rig.ear_l {
            pose.local_r[el] = quat_axis_angle([0.0, 1.0, 0.0], deg(12.0 * ear_flick));
        }
        if let Some(er) = rig.ear_r {
            pose.local_r[er] = quat_axis_angle([0.0, 1.0, 0.0], deg(-5.0 * ear_flick));
        }

        // Plant both front paws neatly together vertically beneath the sitting chest, strictly on Z = rest_pf.z.
        for s in 0..2 {
            let sign = if s == 0 { 1.0 } else { -1.0 };
            let front_target = [sign * 0.030, rest_pf[s][1] + 0.048, rest_pf[s][2]];
            solve_foreleg(
                &mut pose,
                body,
                rig.sh[s],
                rig.el[s],
                rig.wr[s],
                rig.paw_f[s],
                front_target,
                0.0,
            );
        }

        // Fold hind legs cleanly beside flanks: whole hind foot (hock to toes) rests flat along the floor (-64 deg),
        // pointing straight forward beside the front paws with toes flat on Z = 0.
        for s in 0..2 {
            let sign = if s == 0 { 1.0 } else { -1.0 };
            let hind_target = [sign * 0.056, rest_pb[s][1] - 0.092, rest_pb[s][2]];
            solve_hindleg(
                &mut pose,
                body,
                rig.hip[s],
                rig.knee[s],
                rig.hock[s],
                rig.paw_b[s],
                hind_target,
                deg(-64.0),
            );
            // Keep hind paw pad flush on Z = 0 instead of tilting toes upward.
            pose.local_r[rig.paw_b[s]] = quat_axis_angle([1.0, 0.0, 0.0], deg(48.0));
        }

        // Tail lies smoothly on the floor curving around the cat's flank, with the tip swaying gently along the floor.
        let n_tail = rig.tail.len().max(1) as f32;
        let scale_t = 5.0 / n_tail;
        for (ti, &jidx) in rig.tail.iter().enumerate() {
            let u = ti as f32 / (n_tail - 1.0).max(1.0);
            let px = if ti == 0 {
                26.0
            } else if ti == 1 {
                -6.0 * scale_t
            } else {
                (-17.0 * u + 1.5 * u * tail_wave2) * scale_t
            };
            let yz = (22.0 * (1.0 - 0.25 * u)
                + (2.5 + 16.0 * u * u) * if u < 0.45 { tail_wave } else { tail_wave2 })
                * scale_t;
            pose.local_r[jidx] = quat_mul(
                quat_axis_angle([1.0, 0.0, 0.0], deg(px)),
                quat_axis_angle([0.0, 0.0, 1.0], deg(yz)),
            );
        }

        times.push(t);
        frames.push(pose);
    }
    emit_clip(body, &spec.name, times, &frames)
}

/// Quadruped walk (`walk_in_place` or `walk_forward`), driven either by default 4-beat lateral
/// timing or by a `GaitTable` traced from a reference video ("gait from a video").
/// Planted paws are locked to exact world contact positions via analytical IK (zero ground slide).
fn build_walk_clip(
    body: &ResolvedBody,
    rig: &QuadrupedRig,
    spec: &MotionSpec,
    travel_forward: bool,
) -> Clip {
    let gait = spec.gait.as_ref();
    let cycle_s = gait
        .map(|g| g.cycle_s.max(0.25))
        .unwrap_or(1.15f32);
    let cycles = if travel_forward { 2.0f32 } else { 1.0f32 };
    let duration = spec.duration_s.unwrap_or(cycle_s * cycles).max(0.4);
    let stride = gait
        .and_then(|g| g.stride_m)
        .or(spec.stride_m)
        .unwrap_or(0.22); // full stride length per cycle (metres)
    let step_h = gait
        .and_then(|g| g.step_height_m)
        .or(spec.step_height_m)
        .unwrap_or(0.036);
    let speed = stride / cycle_s; // m/s forward (-Y)

    // Per-limb (touchdown phase [0,1), duty fraction [0.2, 0.95]) from `GaitTable` or 4-beat default.
    let mut offsets_b = [0.00f32, 0.50f32];
    let mut offsets_f = [0.25f32, 0.75f32];
    let mut duty_b = [0.68f32, 0.68f32];
    let mut duty_f = [0.68f32, 0.68f32];
    if let Some(g) = gait {
        for lg in &g.limbs {
            let td = lg.touchdown.rem_euclid(1.0);
            let du = lg.duty.clamp(0.25, 0.92);
            match lg.paw.as_str() {
                "paw_B_L" => { offsets_b[0] = td; duty_b[0] = du; }
                "paw_B_R" => { offsets_b[1] = td; duty_b[1] = du; }
                "paw_F_L" => { offsets_f[0] = td; duty_f[0] = du; }
                "paw_F_R" => { offsets_f[1] = td; duty_f[1] = du; }
                _ => {}
            }
        }
    }

    let steps = (duration * FPS as f32).round() as usize;
    let mut times = Vec::with_capacity(steps + 1);
    let mut frames = Vec::with_capacity(steps + 1);
    let deg = f32::to_radians;

    // Rest paw positions & shoulder height (used to scale subtle dynamics proportionally for cat vs hound).
    let rest_pf = [body.joints[rig.paw_f[0]].at, body.joints[rig.paw_f[1]].at];
    let rest_pb = [body.joints[rig.paw_b[0]].at, body.joints[rig.paw_b[1]].at];
    let leg_scale = (body.joints[rig.sh[0]].at[2] / 0.24).clamp(0.75, 2.2);

    // Helper: compute exact world paw target `(target_pos, is_swing, phase_u)` for a limb at time `t`.
    let eval_paw = |rest: Vec3, offset: f32, duty: f32, t: f32| -> (Vec3, f32, f32) {
        let cycle_pos = t / cycle_s - offset;
        let k_step = cycle_pos.floor();
        let u = cycle_pos - k_step; // local phase in [0, 1)
        let body_y = if travel_forward { -speed * t } else { 0.0 };

        let stance_span = stride * duty;
        if u < duty {
            // STANCE PHASE: world Y stays FIXED (0.0 mm slide!).
            let s = u / duty; // 0..1
            let y_world = if travel_forward {
                let t_mid = (k_step + offset + 0.5 * duty) * cycle_s;
                rest[1] - speed * t_mid
            } else {
                rest[1] + (s - 0.5) * stance_span
            };
            ([rest[0], y_world, rest[2]], 0.0, s)
        } else {
            // SWING PHASE: smooth lift from liftoff position to next touchdown position.
            let sw = (u - duty) / (1.0 - duty); // 0..1
            let smooth_sw = sw * sw * (3.0 - 2.0 * sw);
            let lift = (std::f32::consts::PI * sw).sin().powf(1.15) * step_h;
            let y_world = if travel_forward {
                let t_mid_prev = (k_step + offset + 0.5 * duty) * cycle_s;
                let t_mid_next = (k_step + 1.0 + offset + 0.5 * duty) * cycle_s;
                let y_start = rest[1] - speed * t_mid_prev;
                let y_end = rest[1] - speed * t_mid_next;
                y_start + (y_end - y_start) * smooth_sw
            } else {
                let y_start = rest[1] + 0.5 * stance_span;
                let y_end = rest[1] - 0.5 * stance_span;
                body_y + y_start + (y_end - y_start) * smooth_sw
            };
            ([rest[0], y_world, rest[2] + lift], 1.0, sw)
        }
    };

    // Stance-load helper: smooth bell in [0, 1] peaking at mid-stance for each limb.
    let limb_load = |offset: f32, duty: f32, t: f32| -> f32 {
        let u = (t / cycle_s - offset).rem_euclid(1.0);
        if u < duty {
            (std::f32::consts::PI * (u / duty)).sin().powi(2)
        } else {
            0.0
        }
    };

    for k in 0..=steps {
        let t = duration * (k as f32 / steps as f32);
        let omega = 2.0 * std::f32::consts::PI * (t / cycle_s);
        let body_y = if travel_forward { -speed * t } else { 0.0 };

        let load_bl = limb_load(offsets_b[0], duty_b[0], t);
        let load_br = limb_load(offsets_b[1], duty_b[1], t);
        let load_fl = limb_load(offsets_f[0], duty_f[0], t);
        let load_fr = limb_load(offsets_f[1], duty_f[1], t);

        let hind_load = (load_bl + load_br).clamp(0.0, 1.5);
        let front_load = (load_fl + load_fr).clamp(0.0, 1.5);
        let hind_diff = load_bl - load_br;   // + when left hind carries weight
        let front_diff = load_fl - load_fr;  // + when left front carries weight

        let mut pose = PoseState::rest(body);

        // Pelvis travel, natural crouch so legs reach cleanly without popping, vertical give with
        // hind loading, weight-shift sway over the supporting side, and hip roll/yaw.
        let crouch = -0.018 * leg_scale.min(1.35);
        let bob = crouch + 0.0075 * leg_scale * (hind_load - 0.65);
        let sway_x = 0.0085 * leg_scale * (0.6 * hind_diff + 0.4 * front_diff);
        let pelvis_roll = deg(4.2) * hind_diff;
        let pelvis_yaw = deg(4.8) * (0.7 * hind_diff - 0.3 * front_diff);
        let pelvis_pitch = deg(2.2) * (hind_load - front_load);

        pose.local_t[rig.pelvis] = add(body.joints[rig.pelvis].at, [sway_x, body_y, bob]);
        pose.local_r[rig.pelvis] = quat_mul(
            quat_axis_angle([0.0, 0.0, 1.0], pelvis_yaw),
            quat_mul(
                quat_axis_angle([0.0, 1.0, 0.0], pelvis_roll),
                quat_axis_angle([1.0, 0.0, 0.0], pelvis_pitch),
            ),
        );

        // Supple spine give: counter-rotating lateral S-wave + gentle vertical arch/dip.
        pose.local_r[rig.spine_mid] = quat_mul(
            quat_axis_angle([0.0, 0.0, 1.0], -1.25 * pelvis_yaw + deg(2.8) * front_diff),
            quat_axis_angle([1.0, 0.0, 0.0], deg(2.4) * (front_load - hind_load)),
        );
        pose.local_r[rig.chest] = quat_mul(
            quat_axis_angle([0.0, 0.0, 1.0], 0.55 * pelvis_yaw - deg(2.0) * front_diff),
            quat_mul(
                quat_axis_angle([0.0, 1.0, 0.0], -0.65 * pelvis_roll + deg(2.5) * front_diff),
                quat_axis_angle([1.0, 0.0, 0.0], deg(-1.8) * (front_load - 0.65)),
            ),
        );

        // Scapula (shoulder blade) rise & fall: visibly pistons upward at mid-stance as each
        // foreleg bears weight and drops forward/down during swing!
        for s in 0..2 {
            let ph = (t / cycle_s - offsets_f[s]).rem_euclid(1.0);
            let du = duty_f[s];
            let scap_lift = if ph < du {
                0.011 * leg_scale * (std::f32::consts::PI * (ph / du)).sin().powf(1.4)
            } else {
                -0.005 * leg_scale * (std::f32::consts::PI * ((ph - du) / (1.0 - du))).sin()
            };
            pose.local_t[rig.scap[s]] = add(
                sub(body.joints[rig.scap[s]].at, body.joints[rig.chest].at),
                [0.0, 0.0, scap_lift],
            );
            pose.local_r[rig.scap[s]] = quat_axis_angle(
                [1.0, 0.0, 0.0],
                deg(10.5) * (2.0 * std::f32::consts::PI * ph).cos(),
            );
        }

        // Natural head & neck nod synchronized with front footfalls (dips gently as a foreleg
        // loads weight, lifts as it swings, with relaxed forward carriage when using a gait table).
        let walk_neck_lean = if gait.is_some() { deg(-12.0) } else { 0.0 };
        let head_counter = if gait.is_some() { deg(9.0) } else { 0.0 };
        let front_nod = (front_load - 0.65).clamp(-0.7, 0.7);
        pose.local_r[rig.neck_base] = quat_mul(
            quat_axis_angle([1.0, 0.0, 0.0], walk_neck_lean - 0.6 * pelvis_pitch + deg(-4.5) * front_nod),
            quat_axis_angle([0.0, 0.0, 1.0], deg(-2.4) * front_diff),
        );
        pose.local_r[rig.neck_mid] = quat_mul(
            quat_axis_angle([1.0, 0.0, 0.0], deg(-2.5) * front_nod),
            quat_axis_angle([0.0, 0.0, 1.0], -0.35 * pelvis_yaw),
        );
        pose.local_r[rig.head] = quat_axis_angle(
            [1.0, 0.0, 0.0],
            head_counter + deg(3.8) * front_nod,
        );

        // Solve all 4 legs via analytical IK to their exact planted/swung world paw targets!
        for s in 0..2 {
            let pf_base = [rest_pf[s][0], rest_pf[s][1] - 0.018 * leg_scale.min(1.3), rest_pf[s][2]];
            let (pf, is_sw, sw) = eval_paw(pf_base, offsets_f[s], duty_f[s], t);
            // Fold the front paw crisply backward at the wrist (carpus) during lift/mid-swing,
            // then unfurl straight forward before touchdown (matching real canine gait!).
            let paw_curl = if is_sw > 0.5 {
                let fold = (std::f32::consts::PI * sw).sin().powf(0.85) * (1.0 - 0.55 * sw * sw);
                deg(52.0) * fold
            } else {
                0.0
            };
            if is_sw < 0.5 {
                lower_shoulder_to_reach(&mut pose, body, rig, s, pf);
            }
            solve_foreleg(
                &mut pose,
                body,
                rig.sh[s],
                rig.el[s],
                rig.wr[s],
                rig.paw_f[s],
                pf,
                paw_curl,
            );
        }
        for s in 0..2 {
            let (pb, is_sw, sw) = eval_paw(rest_pb[s], offsets_b[s], duty_b[s], t);
            let hock_pitch = if is_sw > 0.5 {
                deg(28.0) * (std::f32::consts::PI * sw).sin()
            } else {
                deg(-12.0) * (sw - 0.5)
            };
            solve_hindleg(
                &mut pose,
                body,
                rig.hip[s],
                rig.knee[s],
                rig.hock[s],
                rig.paw_b[s],
                pb,
                hock_pitch,
            );
        }

        // Fluid traveling wave along tail with clear inertial lag behind pelvis motion.
        let scale_t = 5.0 / rig.tail.len().max(1) as f32;
        let tail_base_drop = if gait.is_some() { deg(-18.0) } else { 0.0 };
        for (ti, &jidx) in rig.tail.iter().enumerate() {
            let lag = 0.45 + ti as f32 * 0.55;
            let amp = (6.5 + ti as f32 * 3.4) * scale_t;
            let yaw = deg(amp) * (omega - lag).sin();
            let pitch = (if ti == 0 { tail_base_drop } else { 0.0 })
                + deg((3.6 + ti as f32 * 1.4) * scale_t) * (2.0 * omega - lag).cos();
            pose.local_r[jidx] = quat_mul(
                quat_axis_angle([0.0, 0.0, 1.0], yaw),
                quat_axis_angle([1.0, 0.0, 0.0], pitch),
            );
        }

        times.push(t);
        frames.push(pose);
    }

    emit_clip(body, &spec.name, times, &frames)
}

fn build_idle_clip(body: &ResolvedBody, rig: &QuadrupedRig, spec: &MotionSpec) -> Clip {
    let duration = spec.duration_s.unwrap_or(3.0).max(0.5);
    let steps = (duration * FPS as f32).round() as usize;
    let mut times = Vec::with_capacity(steps + 1);
    let mut frames = Vec::with_capacity(steps + 1);
    let deg = f32::to_radians;

    for k in 0..=steps {
        let t = duration * (k as f32 / steps as f32);
        let p = 2.0 * std::f32::consts::PI * (t / duration);
        let mut pose = PoseState::rest(body);
        pose.local_r[rig.chest] = quat_axis_angle([1.0, 0.0, 0.0], deg(1.8 * p.sin()));
        for (ti, &jidx) in rig.tail.iter().enumerate() {
            let lag = ti as f32 * 0.5;
            pose.local_r[jidx] = quat_axis_angle([0.0, 0.0, 1.0], deg((4.0 + ti as f32 * 4.5) * (p - lag).sin()));
        }
        times.push(t);
        frames.push(pose);
    }
    emit_clip(body, &spec.name, times, &frames)
}

fn build_bend_test_clip(body: &ResolvedBody, rig: &QuadrupedRig, spec: &MotionSpec) -> Clip {
    let duration = spec.duration_s.unwrap_or(2.0).max(0.5);
    let steps = (duration * FPS as f32).round() as usize;
    let mut times = Vec::with_capacity(steps + 1);
    let mut frames = Vec::with_capacity(steps + 1);
    let deg = f32::to_radians;

    for k in 0..=steps {
        let t = duration * (k as f32 / steps as f32);
        let s = (std::f32::consts::PI * (t / duration)).sin();
        let mut pose = PoseState::rest(body);
        pose.local_r[rig.spine_mid] = quat_axis_angle([1.0, 0.0, 0.0], deg(22.0 * s));
        pose.local_r[rig.neck_base] = quat_axis_angle([0.0, 0.0, 1.0], deg(28.0 * s));
        pose.local_r[rig.head] = quat_axis_angle([0.0, 1.0, 0.0], deg(16.0 * s));
        for side in 0..2 {
            pose.local_r[rig.knee[side]] = quat_axis_angle([1.0, 0.0, 0.0], deg(-65.0 * s));
            pose.local_r[rig.el[side]] = quat_axis_angle([1.0, 0.0, 0.0], deg(55.0 * s));
        }
        for &jidx in &rig.tail {
            pose.local_r[jidx] = quat_axis_angle([1.0, 0.0, 0.0], deg(26.0 * s));
        }
        times.push(t);
        frames.push(pose);
    }
    emit_clip(body, &spec.name, times, &frames)
}
