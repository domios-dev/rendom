use super::*;
use rayon::prelude::*;

type Face = [usize; 3];

#[derive(Clone, Copy)]
struct Bounds {
    low: V3,
    high: V3,
}

impl Bounds {
    fn of(points: impl IntoIterator<Item = V3>) -> Self {
        points.into_iter().fold(
            Self {
                low: [f64::INFINITY; 3],
                high: [f64::NEG_INFINITY; 3],
            },
            |mut bounds, point| {
                for (i, p) in point.into_iter().enumerate() {
                    bounds.low[i] = bounds.low[i].min(p);
                    bounds.high[i] = bounds.high[i].max(p);
                }
                bounds
            },
        )
    }

    fn distance_squared(self, other: Self) -> f64 {
        (0..3)
            .map(|i| {
                (self.low[i] - other.high[i])
                    .max(other.low[i] - self.high[i])
                    .max(0.0)
                    .powi(2)
            })
            .sum()
    }
}

enum Branch {
    Leaf(Vec<Face>),
    Split(Box<[Branch; 2]>),
}

impl Branch {
    fn build(mut faces: Vec<Face>, places: &[Vec3]) -> Self {
        if faces.len() <= 6 {
            return Self::Leaf(faces);
        }
        let bounds = Bounds::of(faces.iter().flatten().map(|&i| places[i].map(f64::from)));
        let axis = (0..3)
            .max_by(|&a, &b| {
                (bounds.high[a] - bounds.low[a]).total_cmp(&(bounds.high[b] - bounds.low[b]))
            })
            .unwrap();
        faces.sort_unstable_by(|a, b| {
            let centre = |face: &Face| face.iter().map(|&i| places[i][axis]).sum::<f32>();
            centre(a).total_cmp(&centre(b))
        });
        let right = faces.split_off(faces.len() / 2);
        Self::Split(Box::new([
            Self::build(faces, places),
            Self::build(right, places),
        ]))
    }

    fn pose(&self, places: &[Vec3], bounds: &mut Vec<(Bounds, usize)>) -> usize {
        let index = bounds.len();
        bounds.push((
            match self {
                Self::Leaf(faces) => {
                    Bounds::of(faces.iter().flatten().map(|&i| places[i].map(f64::from)))
                }
                Self::Split(_) => Bounds::of([]),
            },
            0,
        ));
        if let Self::Split(children) = self {
            let a = children[0].pose(places, bounds);
            let b = children[1].pose(places, bounds);
            let (left, right) = (bounds[a].0, bounds[b].0);
            bounds[index] = (
                Bounds::of([left.low, left.high, right.low, right.high]),
                b - index,
            );
        }
        index
    }
}

#[derive(Clone, Copy)]
struct Posed<'a> {
    tree: &'a Branch,
    bounds: &'a [(Bounds, usize)],
}

impl Posed<'_> {
    fn children(self) -> Option<[Self; 2]> {
        let Branch::Split(children) = self.tree else {
            return None;
        };
        let (left, right) = self.bounds.split_at(self.bounds[0].1);
        Some([
            Self {
                tree: &children[0],
                bounds: &left[1..],
            },
            Self {
                tree: &children[1],
                bounds: right,
            },
        ])
    }
}

fn point_segment_squared(p: V3, a: V3, edge: V3) -> f64 {
    let delta = v_sub(p, a);
    let u = (v_dot(delta, edge) / v_dot(edge, edge).max(f64::MIN_POSITIVE)).clamp(0.0, 1.0);
    let difference = v_sub(delta, v_scale(edge, u));
    v_dot(difference, difference)
}

fn edge_pair_close(a: V3, e: V3, b: V3, f: V3, limit: f64) -> bool {
    if point_segment_squared(a, b, f)
        .min(point_segment_squared(v_add(a, e), b, f))
        .min(point_segment_squared(b, a, e))
        .min(point_segment_squared(v_add(b, f), a, e))
        < limit
    {
        return true;
    }
    let cross = v_cross(e, f);
    let squared = v_dot(cross, cross);
    if squared <= f64::MIN_POSITIVE {
        return false;
    }
    let delta = v_sub(b, a);
    let u = v_dot(v_cross(delta, f), cross) / squared;
    let v = v_dot(v_cross(delta, e), cross) / squared;
    (0.0..=1.0).contains(&u)
        && (0.0..=1.0).contains(&v)
        && v_dot(delta, cross).powi(2) < limit * squared
}

fn face_close(a: [V3; 3], b: [V3; 3], edges: [V3; 3], limit: f64) -> bool {
    let normal = v_cross(edges[0], edges[1]);
    let squared = v_dot(normal, normal);
    if squared <= f64::MIN_POSITIVE {
        return false;
    }
    // Projected points use the same half-plane tests as points on the face.
    let inside =
        |point| (0..3).all(|i| v_dot(v_cross(edges[i], v_sub(point, a[i])), normal) >= 0.0);
    let heights = b.map(|point| v_dot(v_sub(point, a[0]), normal));
    (0..3).any(|i| {
        if heights[i].powi(2) < limit * squared && inside(b[i]) {
            return true;
        }
        let j = (i + 1) % 3;
        if heights[i] * heights[j] >= 0.0 {
            return false;
        }
        let u = heights[i] / (heights[i] - heights[j]);
        inside(v_add(b[i], v_scale(v_sub(b[j], b[i]), u)))
    })
}

fn faces_close(a: [V3; 3], b: [V3; 3], limit: f64) -> bool {
    if Bounds::of(a).distance_squared(Bounds::of(b)) >= limit {
        return false;
    }
    let edges = |points: [V3; 3]| std::array::from_fn(|i| v_sub(points[(i + 1) % 3], points[i]));
    let e = edges(a);
    let f = edges(b);
    face_close(a, b, e, limit)
        || face_close(b, a, f, limit)
        || (0..3).any(|i| (0..3).any(|j| edge_pair_close(a[i], e[i], b[j], f[j], limit)))
}

fn close(a: Posed<'_>, b: Posed<'_>, places: &[Vec3], limit: f64) -> bool {
    if a.bounds[0].0.distance_squared(b.bounds[0].0) >= limit {
        return false;
    }
    if a.bounds.len() >= b.bounds.len()
        && let Some(children) = a.children()
    {
        return children
            .into_iter()
            .any(|child| close(child, b, places, limit));
    }
    if let Some(children) = b.children() {
        return children
            .into_iter()
            .any(|child| close(a, child, places, limit));
    }
    let (Branch::Leaf(a), Branch::Leaf(b)) = (a.tree, b.tree) else {
        unreachable!()
    };
    let triangle = |face: &Face| face.map(|i| places[i].map(f64::from));
    a.iter().any(|a| {
        let a = triangle(a);
        b.iter().any(|b| faces_close(a, triangle(b), limit))
    })
}

struct LowerLegs([Branch; 2]);

impl LowerLegs {
    fn new(session: &RetargetSession, triangles: &[[u32; 3]]) -> Option<Self> {
        let [left, right] = session.legs.as_slice() else {
            return None;
        };
        let skeleton = &session.target;
        let nodes = [left, right].map(|leg| [Some(leg.tgt_shin), Some(leg.tgt_foot), leg.tgt_toe]);
        let sides: Vec<_> = skeleton
            .weights
            .iter()
            .map(|weight| {
                let i = (0..4)
                    .max_by(|&a, &b| weight.weights[a].total_cmp(&weight.weights[b]))
                    .unwrap();
                let joint = skeleton.joints.get(usize::from(weight.joints[i]))?;
                (weight.weights[i] > 0.0).then_some(())?;
                nodes
                    .iter()
                    .position(|leg| leg.contains(&Some(joint.node as usize)))
            })
            .collect();
        let mut faces = [Vec::new(), Vec::new()];
        for &face in triangles {
            let face = face.map(|i| i as usize);
            if let Some(Some(side)) = sides.get(face[0])
                && face[1..]
                    .iter()
                    .all(|&i| sides.get(i) == Some(&Some(*side)))
            {
                faces[*side].push(face);
            }
        }
        if faces.iter().any(Vec::is_empty) {
            return None;
        }
        Some(Self(
            faces.map(|faces| Branch::build(faces, &skeleton.rest_places)),
        ))
    }

    fn close(&self, places: &[Vec3], gap: f64) -> bool {
        let bounds = self.0.each_ref().map(|branch| {
            let mut bounds = Vec::new();
            branch.pose(places, &mut bounds);
            bounds
        });
        close(
            Posed {
                tree: &self.0[0],
                bounds: &bounds[0],
            },
            Posed {
                tree: &self.0[1],
                bounds: &bounds[1],
            },
            places,
            gap * gap,
        )
    }
}

#[derive(Clone, Copy)]
struct Step {
    direction: V3,
    amount: f64,
}

#[derive(Clone, Copy, Default)]
struct StepSample {
    plants: [Option<(usize, f64)>; 2],
    swing: Option<(usize, f64)>,
}

struct Path {
    steps: Vec<Step>,
    samples: Vec<StepSample>,
}

impl Path {
    fn new(times: &[f32], plant: &[bool], turns: &[V3], crossing: &[bool], side: f64) -> Self {
        let mut steps = Vec::new();
        let mut samples = vec![StepSample::default(); times.len()];
        let direction = |start: usize, end: usize| {
            let reversed = crossing[start..end]
                .iter()
                .filter(|&&crossed| crossed)
                .count();
            let sign = if reversed * 4 > (end - start) * 3 {
                -side
            } else {
                side
            };
            v_scale(turns[start.midpoint(end - 1)], sign)
        };
        for (start, end) in runs(plant) {
            if plant[start] {
                let step = steps.len();
                steps.push(Step {
                    direction: direction(start, end),
                    amount: 0.0,
                });
                for sample in &mut samples[start..end] {
                    sample.plants[0] = Some((step, 1.0));
                }
            }
        }
        for (start, end) in runs(plant) {
            if plant[start] {
                continue;
            }
            let before = start.checked_sub(1).and_then(|i| samples[i].plants[0]);
            let after = samples.get(end).and_then(|sample| sample.plants[0]);
            let step = steps.len();
            steps.push(Step {
                direction: direction(start, end),
                amount: 0.0,
            });
            for i in start..end {
                let a = times[start.saturating_sub(1)];
                let b = times[end.min(times.len() - 1)];
                let u = if b > a {
                    f64::from((times[i] - a) / (b - a))
                } else {
                    0.5
                };
                let mix = smooth_unit(u);
                samples[i].plants = match (before, after) {
                    (Some((a, _)), Some((b, _))) => [Some((a, 1.0 - mix)), Some((b, mix))],
                    _ => [before.or(after), None],
                };
                let start_weight = if before.is_some() {
                    smooth_unit(u / 0.35)
                } else {
                    1.0
                };
                let end_weight = if after.is_some() {
                    smooth_unit((1.0 - u) / 0.35)
                } else {
                    1.0
                };
                samples[i].swing = Some((step, start_weight * end_weight));
            }
        }
        Self { steps, samples }
    }

    fn at(&self, frame: usize) -> V3 {
        let sample = self.samples[frame];
        sample
            .plants
            .into_iter()
            .chain([sample.swing])
            .flatten()
            .fold([0.0; 3], |sum, (i, weight)| {
                v_add(
                    sum,
                    v_scale(self.steps[i].direction, self.steps[i].amount * weight),
                )
            })
    }

    fn support(&self, frame: usize, delta: &mut [f64], amount: f64) {
        for (step, weight) in self.samples[frame].plants.into_iter().flatten() {
            delta[step] = delta[step].max(weight * amount);
        }
    }
}

fn runs<T: PartialEq>(values: &[T]) -> impl Iterator<Item = (usize, usize)> + '_ {
    let mut start = 0;
    std::iter::from_fn(move || {
        let first = values.get(start)?;
        let end = start
            + values[start..]
                .iter()
                .take_while(|value| *value == first)
                .count();
        let range = (start, end);
        start = end;
        Some(range)
    })
}

struct Crossing {
    reversed: bool,
    across: V3,
    weight: f64,
}

pub(super) fn prepare(
    session: &mut RetargetSession,
    triangles: &[[u32; 3]],
    gap: f64,
    times: &[f32],
    frames: &[Vec<ContactPose>],
) {
    let Some(lower) = LowerLegs::new(session, triangles) else {
        return;
    };
    let poses: Vec<_> = times
        .par_iter()
        .map(|&time| {
            let source = source_worlds(
                &session.source,
                session.clip_index,
                time,
                false,
                session.source_velocity,
            );
            session.copy_pose(&source)
        })
        .collect();
    let centres: Vec<_> = frames
        .iter()
        .map(|frame| v_scale(v_add(frame[0].hip, frame[1].hip), 0.5))
        .collect();
    let lateral: Vec<_> = frames
        .iter()
        .enumerate()
        .map(|(i, frame)| {
            let hips = v_sub(frame[1].hip, frame[0].hip);
            let travel = v_sub(
                centres[(i + 6).min(centres.len() - 1)],
                centres[i.saturating_sub(6)],
            );
            let across = if travel[0].hypot(travel[1]) > 0.035 {
                let normal = [travel[1], -travel[0], 0.0];
                if v_dot(normal, hips) >= 0.0 {
                    normal
                } else {
                    v_scale(normal, -1.0)
                }
            } else {
                [hips[0], hips[1], 0.0]
            };
            v_norm(across).unwrap_or([1.0, 0.0, 0.0])
        })
        .collect();
    // Once a recorded cross is clear in the fore-aft direction, release
    // the swing's lateral correction so it can finish on the recorded side.
    let mut crossing: Vec<_> = poses
        .par_iter()
        .enumerate()
        .map(|(i, (locals, worlds))| {
            let (mut locals, mut worlds) = (locals.clone(), worlds.clone());
            session.apply_foot_locks(times[i], &mut locals, &mut worlds);
            let [left, right] = &session.legs[..] else {
                unreachable!()
            };
            let axis = v_sub(
                pos_of(&worlds[right.tgt_thigh]),
                pos_of(&worlds[left.tgt_thigh]),
            );
            let across = v_norm([axis[0], axis[1], 0.0]).unwrap_or(lateral[i]);
            let along = [-across[1], across[0], 0.0];
            let difference = v_sub(
                pos_of(&worlds[right.tgt_foot]),
                pos_of(&worlds[left.tgt_foot]),
            );
            let lateral = v_dot(difference, across);
            let fore_aft = v_dot(difference, along).abs();
            let traverses =
                smooth_unit((fore_aft - 0.14) / 0.14) * smooth_unit((0.02 - lateral) / 0.04);
            Crossing {
                reversed: lateral < -0.02,
                across,
                weight: traverses,
            }
        })
        .collect();
    if crossing.iter().any(|sample| sample.reversed) {
        let baseline_conflicts: Vec<_> = poses
            .par_iter()
            .enumerate()
            .filter_map(|(i, (locals, worlds))| {
                let (mut locals, mut worlds) = (locals.clone(), worlds.clone());
                session.apply_foot_locks(times[i], &mut locals, &mut worlds);
                let shape = session.target.skin(&session.bones_from_worlds(&worlds));
                lower.close(&shape.places, gap + 0.004).then_some(i)
            })
            .collect();
        for (i, sample) in crossing.iter_mut().enumerate() {
            if sample.weight > 0.0 {
                let next = baseline_conflicts.partition_point(|&key| key < i);
                let keys = [
                    next.checked_sub(1).and_then(|j| baseline_conflicts.get(j)),
                    baseline_conflicts.get(next),
                ];
                let near = keys
                    .into_iter()
                    .flatten()
                    .map(|&key| key.abs_diff(i))
                    .min()
                    .unwrap_or(4);
                sample.weight *= smooth_unit(near as f64 / 4.0);
            }
        }
    } else {
        for sample in &mut crossing {
            sample.weight = 0.0;
        }
    }
    let reversed: Vec<_> = crossing.iter().map(|sample| sample.reversed).collect();
    let mut paths: [Path; 2] = std::array::from_fn(|side| {
        // Heel, flat and toe support move as a single patch. Adjacent
        // contacts without a swing also share a displacement.
        let contact: Vec<_> = frames
            .iter()
            .map(|frame| frame[side].contact.is_some())
            .collect();
        let sign = if side == 0 { -1.0 } else { 1.0 };
        Path::new(times, &contact, &lateral, &reversed, sign)
    });
    let base = session.contact_track.clone();
    for round in 0..32 {
        let limit = gap + if round == 0 { 0.0 } else { 0.0025 };
        let solved: Vec<_> = poses
            .par_iter()
            .enumerate()
            .map(|(i, (locals, worlds))| {
                let (mut locals, mut worlds) = (locals.clone(), worlds.clone());
                session.apply_foot_locks(times[i], &mut locals, &mut worlds);
                let shape = session.target.skin(&session.bones_from_worlds(&worlds));
                (locals, lower.close(&shape.places, limit))
            })
            .collect();
        let mut tight: Vec<_> = solved
            .iter()
            .enumerate()
            .filter_map(|(i, row)| row.1.then_some(i))
            .collect();
        if tight.is_empty() {
            // A glTF player blends the baked local joint transforms.
            // Check that interpolation too, since an otherwise clear pair
            // of keyframes can still pass too close between poses.
            tight = solved
                .par_windows(2)
                .enumerate()
                .filter_map(|(i, pair)| {
                    let locals: Vec<_> = pair[0]
                        .0
                        .iter()
                        .zip(&pair[1].0)
                        .map(|(a, b)| {
                            let (x, r, scale) = decompose_trs(a);
                            let (y, s, _) = decompose_trs(b);
                            let position = std::array::from_fn(|axis| (x[axis] + y[axis]) * 0.5);
                            let rotation = q_to_turn(q_slerp(turn_to_q(r), turn_to_q(s), 0.5));
                            trs_to_mat4d(position, rotation, scale)
                        })
                        .collect();
                    let worlds = eval_worlds_from_locals(&session.target, &locals);
                    let shape = session.target.skin(&session.bones_from_worlds(&worlds));
                    lower
                        .close(&shape.places, gap + if round == 0 { 0.0 } else { 0.001 })
                        .then_some([i, i + 1])
                })
                .flatten()
                .collect();
        }
        if tight.is_empty() || round == 31 {
            break;
        }
        let mut deltas = paths.each_ref().map(|path| vec![0.0_f64; path.steps.len()]);
        for i in tight {
            let swing = paths
                .each_ref()
                .map(|path| path.samples[i].swing.filter(|&(_, weight)| weight > 0.5));
            let amount = 0.005;
            let easy_swing = swing.iter().enumerate().find_map(|(side, step)| {
                let (index, weight) = (*step)?;
                (swing[1 - side].is_none() && paths[side].steps[index].amount < 0.045)
                    .then_some((side, index, weight))
            });
            if let Some((side, step, weight)) = easy_swing {
                deltas[side][step] = deltas[side][step].max(amount / weight);
                continue;
            }
            // Share the remaining correction across the adjacent supports
            // once a swing already has a visible arc.
            for side in 0..2 {
                let path = &paths[side];
                path.support(i, &mut deltas[side], amount / 2.0);
                if let Some((step, weight)) = swing[side]
                    && (path.steps[step].amount < 0.075
                        || path.samples[i].plants.iter().all(Option::is_none))
                {
                    deltas[side][step] = deltas[side][step].max(amount / (4.0 * weight));
                }
            }
        }
        let mut changed = false;
        for (path, increments) in paths.iter_mut().zip(deltas) {
            for (step, increment) in path.steps.iter_mut().zip(increments) {
                let amount = (step.amount + increment).min(0.12);
                changed |= amount > step.amount;
                step.amount = amount;
            }
        }
        if !changed {
            break;
        }
        session.pelvis_offsets = support_sway(times, frames, &paths, &centres, &lateral);
        for (i, (_, sample)) in session.contact_track.iter_mut().enumerate() {
            let mut shifts = paths.each_ref().map(|path| path.at(i));
            let Crossing { across, weight, .. } = crossing[i];
            let across_change = v_dot(v_sub(shifts[1], shifts[0]), across) * weight;
            match (
                frames[i][0].contact.is_some(),
                frames[i][1].contact.is_some(),
            ) {
                (true, false) => shifts[1] = v_sub(shifts[1], v_scale(across, across_change)),
                (false, true) => shifts[0] = v_add(shifts[0], v_scale(across, across_change)),
                _ => {}
            }
            for (side, shift) in shifts.into_iter().enumerate() {
                let index = 2 + side * 6;
                for axis in 0..2 {
                    sample[index + axis] = base[i].1[index + axis] + shift[axis];
                }
            }
        }
        retain_support_reach(
            &mut session.contact_track,
            &base,
            &session.pelvis_offsets,
            frames,
        );
    }
}

fn retain_support_reach(
    track: &mut [(f32, [f64; CONTACT_CHANNELS])],
    base: &[(f32, [f64; CONTACT_CHANNELS])],
    hips: &[(f32, V3)],
    frames: &[Vec<ContactPose>],
) {
    let required: Vec<_> = track
        .iter()
        .enumerate()
        .map(|(i, (_, channels))| {
            let poses = &frames[i];
            let (roll, centre) =
                pelvis_roll(poses[0].hip, poses[1].hip, channels[1] / CONTACT_ROLL_SCALE);
            let mut pelvis = hips[i].1;
            pelvis[2] = base[i].1[0];
            let excess = |hip: V3, target: V3, reach: f64| {
                let delta = v_sub(hip, target);
                (delta[2]
                    - (reach.powi(2) - delta[0].powi(2) - delta[1].powi(2))
                        .max(0.0)
                        .sqrt())
                .max(0.0)
            };
            poses
                .iter()
                .enumerate()
                .filter(|(_, pose)| pose.contact.is_some())
                .map(|(side, pose)| {
                    let start = 2 + side * 6;
                    let ankle = |record: &[f64; CONTACT_CHANNELS]| {
                        v_add(pose.ankle, std::array::from_fn(|axis| record[start + axis]))
                    };
                    let rolled = v_add(centre, q_rot(roll, v_sub(pose.hip, centre)));
                    let before = excess(
                        v_add(rolled, [0.0, 0.0, pelvis[2]]),
                        ankle(&base[i].1),
                        pose.max_reach,
                    );
                    let after = excess(v_add(rolled, pelvis), ankle(channels), pose.max_reach);
                    (after - before).clamp(0.0, 0.015)
                })
                .fold(0.0, f64::max)
        })
        .collect();
    // Ease in before a fully extended support and recover through the
    // adjacent frames. The original ankle height and boot roll stay in the goal.
    for (i, (_, channels)) in track.iter_mut().enumerate() {
        let drop = required
            .iter()
            .enumerate()
            .take((i + 9).min(required.len()))
            .skip(i.saturating_sub(8))
            .map(|(j, &drop)| drop * smooth_unit(1.0 - i.abs_diff(j) as f64 / 8.0))
            .fold(0.0, f64::max);
        channels[0] = base[i].1[0] - drop;
    }
}

fn support_sway(
    times: &[f32],
    frames: &[Vec<ContactPose>],
    paths: &[Path; 2],
    recorded: &[V3],
    lateral: &[V3],
) -> Vec<(f32, V3)> {
    let offsets: Vec<_> = frames
        .iter()
        .enumerate()
        .map(
            |(i, frame)| match (frame[0].contact.is_some(), frame[1].contact.is_some()) {
                (true, false) => paths[0].at(i),
                (false, true) => paths[1].at(i),
                (true, true) => v_scale(v_add(paths[0].at(i), paths[1].at(i)), 0.5),
                (false, false) => [0.0; 3],
            },
        )
        .collect();
    let smooth: Vec<_> = times
        .iter()
        .enumerate()
        .map(|(i, _)| {
            let mut sum = [0.0; 3];
            let mut weights = 0.0;
            for (j, &offset) in offsets
                .iter()
                .enumerate()
                .take((i + 13).min(times.len()))
                .skip(i.saturating_sub(12))
            {
                let weight = 1.0 + (std::f64::consts::PI * i.abs_diff(j) as f64 / 12.0).cos();
                sum = v_add(sum, v_scale(offset, weight));
                weights += weight;
            }
            v_scale(sum, 1.0 / weights)
        })
        .collect();
    // Bound the added lateral excursion relative to the local path chord.
    // The triangle inequality bounds the resulting sway by 120% of the source.
    let amplitude = |points: &[V3]| {
        times
            .iter()
            .enumerate()
            .map(|(i, _)| {
                let a = i.saturating_sub(24);
                let b = (i + 24).min(times.len() - 1);
                let u = (times[i] - times[a]) / (times[b] - times[a]).max(f32::EPSILON);
                let chord = v_add(
                    points[a],
                    v_scale(v_sub(points[b], points[a]), f64::from(u)),
                );
                v_dot(v_sub(points[i], chord), lateral[i]).abs()
            })
            .fold(0.0, f64::max)
    };
    let scale = (0.2 * amplitude(recorded) / amplitude(&smooth).max(1e-12)).min(0.1);
    times
        .iter()
        .zip(smooth)
        .map(|(&time, shift)| (time, v_scale(shift, scale)))
        .collect()
}
