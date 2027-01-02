use crate::order::refused;
use rendom_core::math::{Vec3, add, dot, scale, sub};
use rendom_core::{Error, Tick};
use serde::{Deserialize, Serialize};

pub(crate) const ACCEL_SECONDS: f64 = 0.35;

/// Progress through a planned path. The path is fixed before the first step; this value
/// contains all the state needed to stop, save and resume stepping through it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WalkState {
    at: Tick,
}

impl WalkState {
    /// The latest step on the film clock. The immutable path supplies its pose.
    pub fn tick(self) -> Tick {
        self.at
    }
}

#[derive(Debug, Serialize)]
pub struct Walk {
    starts: Tick,
    ends: Tick,
    path: Vec<Leg>,
    seconds: f64,
    metres: f64,
    peak: f32,
    acceleration: f64,
    final_place: Vec3,
}

#[derive(Debug, Serialize)]
struct Leg {
    from: Vec3,
    to: Vec3,
    start: f64,
    end: f64,
    entry: f64,
    exit: f64,
    ramp: f64,
    brake: f64,
    peak: f64,
    metres: f64,
    before: f64,
}

#[derive(Clone, Copy)]
pub(crate) struct Motion {
    pub place: Vec3,
    pub direction: Vec3,
    pub distance: f32,
    pub speed: f32,
    pub turning: bool,
}

pub(crate) fn rounded(points: &[Vec3], trim_limit: f32) -> Vec<(Vec3, f64)> {
    let mut route = vec![(points[0], 1.0)];
    let clean: Vec<_> = points.iter().copied().fold(Vec::new(), |mut list, point| {
        if list.last() != Some(&point) {
            list.push(point);
        }
        list
    });
    for window in clean.windows(3) {
        let [before, at, after] = [window[0], window[1], window[2]];
        let a = sub(at, before);
        let b = sub(after, at);
        let (left, right) = (length(a), length(b));
        let turn = dot(scale(a, left.recip()), scale(b, right.recip())).clamp(-1.0, 1.0);
        if turn > 0.99999 {
            continue;
        }
        if turn <= -0.99999 {
            route.push((at, 0.0));
            continue;
        }
        let speed = 0.45 + 0.55 * f64::from((turn + 1.0) * 0.5).sqrt();
        if trim_limit == 0.0 {
            route.push((at, speed));
            continue;
        }
        let trim = trim_limit.min(0.25 * left.min(right));
        let entry = add(at, scale(a, -trim / left));
        let exit = add(at, scale(b, trim / right));
        for section in 0..=8 {
            let v = section as f32 / 8.0;
            let u = 1.0 - v;
            route.push((
                add(
                    add(scale(entry, u * u), scale(at, 2.0 * u * v)),
                    scale(exit, v * v),
                ),
                speed,
            ));
        }
    }
    let final_point = *points.last().unwrap();
    if route.last().unwrap().0 != final_point {
        route.push((final_point, 1.0));
    }
    route
}

impl Walk {
    /// Builds a timed path through already-cleared waypoints.
    pub fn new(starts: Tick, points: &[Vec3], pace: f32) -> Result<Self, Error> {
        if points.is_empty() || points.iter().flatten().any(|axis| !axis.is_finite()) {
            return Err(refused(
                "act.bad_walk",
                "the path must contain finite points",
                "give finite route points",
            ));
        }
        Self::along(starts, &rounded(points, 0.18), pace)
    }

    pub(crate) fn along(starts: Tick, route: &[(Vec3, f64)], pace: f32) -> Result<Self, Error> {
        Self::along_with_entry(starts, route, pace, 0.0)
    }

    pub(crate) fn along_with_entry(
        starts: Tick,
        route: &[(Vec3, f64)],
        pace: f32,
        entry_speed: f32,
    ) -> Result<Self, Error> {
        let pace = f64::from(pace);
        let acceleration = pace / ACCEL_SECONDS;
        let mut speed: Vec<_> = route.iter().map(|(_, limit)| pace * limit).collect();
        let distances: Vec<_> = route
            .windows(2)
            .map(|p| f64::from(length(sub(p[1].0, p[0].0))))
            .collect();
        speed[0] = f64::from(entry_speed.max(0.0)).min(pace);
        for (i, &distance) in distances.iter().enumerate() {
            speed[i + 1] =
                speed[i + 1].min((speed[i].powi(2) + 2.0 * acceleration * distance).sqrt());
        }
        *speed.last_mut().unwrap() = 0.0;
        for (i, &distance) in distances.iter().enumerate().rev() {
            speed[i] = speed[i].min((speed[i + 1].powi(2) + 2.0 * acceleration * distance).sqrt());
        }

        let mut path = Vec::new();
        let mut seconds = 0.0;
        let mut total_metres = 0.0;
        for (i, metres) in distances.into_iter().enumerate() {
            if metres == 0.0 {
                continue;
            }
            let entry = speed[i];
            let exit = speed[i + 1];
            let peak =
                pace.min((acceleration * metres + (entry.powi(2) + exit.powi(2)) * 0.5).sqrt());
            let ramp = (peak - entry).max(0.0) / acceleration;
            let brake = (peak - exit).max(0.0) / acceleration;
            let cruise = (metres - (peak + entry) * ramp * 0.5 - (peak + exit) * brake * 0.5)
                .max(0.0)
                / peak;
            let end = seconds + ramp + cruise + brake;
            path.push(Leg {
                from: route[i].0,
                to: route[i + 1].0,
                start: seconds,
                end,
                entry,
                exit,
                ramp,
                brake,
                peak,
                metres,
                before: total_metres,
            });
            seconds = end;
            total_metres += metres;
        }
        let ticks = Tick::from_seconds(seconds)
            .0
            .max(i64::from(!path.is_empty()));
        let ends = starts.0.checked_add(ticks).map(Tick);
        let Some(ends) = ends.filter(|time| seconds.is_finite() && i32::try_from(time.0).is_ok())
        else {
            return Err(refused(
                "act.too_long",
                "the walk ends outside the film clock",
                "shorten the path or raise its pace",
            ));
        };
        Ok(Self {
            starts,
            ends,
            peak: path.iter().map(|leg| leg.peak as f32).fold(0.0, f32::max),
            path,
            seconds,
            metres: total_metres,
            acceleration,
            final_place: route.last().unwrap().0,
        })
    }

    pub(crate) fn ends(&self) -> Tick {
        self.ends
    }

    pub(crate) fn total_distance(&self) -> f32 {
        self.metres as f32
    }

    pub(crate) fn state(&self) -> WalkState {
        WalkState { at: self.starts }
    }

    pub(crate) fn step(&self, state: &mut WalkState, time: Tick) -> Vec3 {
        state.at = (state.at + time).min(self.ends);
        self.place(state.at)
    }

    pub(crate) fn may_meet(
        &self,
        at: Tick,
        obstacle: rendom_scene::WorldBox,
        clearance: f32,
    ) -> bool {
        let radius = length(obstacle.size) * 0.5 + clearance;
        let time =
            ((at - self.starts).0 as f64 / (self.ends - self.starts).0 as f64) * self.seconds;
        let mut from = self.place(at);
        for leg in self.path.iter().filter(|leg| leg.end >= time) {
            let direction = sub(leg.to, from);
            let toward = sub(obstacle.middle, from);
            let along = (dot(toward, direction) / dot(direction, direction).max(f32::MIN_POSITIVE))
                .clamp(0.0, 1.0);
            if length(sub(toward, scale(direction, along))) <= radius {
                return true;
            }
            from = leg.to;
        }
        false
    }

    pub(crate) fn place(&self, tick: Tick) -> Vec3 {
        self.motion(tick).place
    }

    pub(crate) fn motion(&self, tick: Tick) -> Motion {
        let finish = || Motion {
            place: self.final_place,
            direction: self.path.last().map_or([0.0; 3], |leg| {
                scale(sub(leg.to, leg.from), (1.0 / leg.metres) as f32)
            }),
            distance: self.metres as f32,
            speed: 0.0,
            turning: false,
        };
        if tick >= self.ends {
            return finish();
        }
        let time = ((tick - self.starts).0 as f64 / (self.ends - self.starts).0 as f64).max(0.0)
            * self.seconds;
        let index = self.path.partition_point(|leg| leg.end <= time);
        let Some(leg) = self.path.get(index) else {
            return finish();
        };
        let within = time - leg.start;
        let left = leg.end - time;
        let (travelled, speed) = if within < leg.ramp {
            (
                leg.entry * within + 0.5 * self.acceleration * within.powi(2),
                leg.entry + self.acceleration * within,
            )
        } else if left < leg.brake {
            (
                leg.metres - leg.exit * left - 0.5 * self.acceleration * left.powi(2),
                leg.exit + self.acceleration * left,
            )
        } else {
            (
                (leg.peak + leg.entry) * leg.ramp * 0.5 + leg.peak * (within - leg.ramp),
                leg.peak,
            )
        };
        let delta = sub(leg.to, leg.from);
        let progress = (travelled / leg.metres).clamp(0.0, 1.0) as f32;
        Motion {
            place: add(leg.from, scale(delta, progress)),
            direction: scale(delta, (1.0 / leg.metres) as f32),
            distance: (leg.before + travelled) as f32,
            speed: speed as f32,
            turning: false,
        }
    }

    /// Samples place, outgoing direction, and speed at a distance along this path.
    pub(crate) fn motion_at_distance(&self, distance: f32) -> Motion {
        let distance = f64::from(distance).clamp(0.0, self.metres);
        let index = self
            .path
            .partition_point(|leg| leg.before + leg.metres <= distance);
        let Some(leg) = self.path.get(index) else {
            return Motion {
                place: self.final_place,
                direction: self.path.last().map_or([0.0; 3], |leg| {
                    scale(sub(leg.to, leg.from), (1.0 / leg.metres) as f32)
                }),
                distance: self.metres as f32,
                speed: 0.0,
                turning: false,
            };
        };
        let travelled = (distance - leg.before).clamp(0.0, leg.metres);
        let remaining = leg.metres - travelled;
        let ramp_dist = 0.5 * (leg.peak + leg.entry) * leg.ramp;
        let brake_dist = 0.5 * (leg.peak + leg.exit) * leg.brake;
        let speed = if travelled < ramp_dist {
            (leg.entry * leg.entry + 2.0 * self.acceleration * travelled).sqrt()
        } else if remaining < brake_dist {
            (leg.exit * leg.exit + 2.0 * self.acceleration * remaining).sqrt()
        } else {
            leg.peak
        };
        let delta = sub(leg.to, leg.from);
        let progress = (travelled / leg.metres).clamp(0.0, 1.0) as f32;
        Motion {
            place: add(leg.from, scale(delta, progress)),
            direction: scale(delta, (1.0 / leg.metres) as f32),
            distance: distance as f32,
            speed: speed as f32,
            turning: false,
        }
    }

    /// Finds the distance of the next corner where the path bends by more than
    /// `max_angle` radians after `after_distance`, considering both sharp vertices
    /// and tightly rounded bends.
    pub(crate) fn next_sharp_corner(&self, after_distance: f32, max_angle: f32) -> Option<f32> {
        if self.path.len() < 2 {
            return None;
        }
        let cos_limit = max_angle.cos();
        let after = f64::from(after_distance) + 1e-4;
        let start_idx = self
            .path
            .partition_point(|leg| leg.before + leg.metres <= after);
        let leg_dir = |leg: &Leg| {
            let d = sub(leg.to, leg.from);
            let h = [d[0], d[1], 0.0];
            let l = length(h);
            if l > 1e-8 { scale(h, l.recip()) } else { [0.0; 3] }
        };
        let ref_dir = self.path.get(start_idx).map(leg_dir)?;
        if ref_dir == [0.0; 3] {
            return None;
        }
        for i in (start_idx + 1)..self.path.len() {
            let dir = leg_dir(&self.path[i]);
            if dir == [0.0; 3] {
                continue;
            }
            if dot(ref_dir, dir) < cos_limit {
                return Some(self.path[i].before as f32);
            }
        }
        None
    }

    pub(crate) fn peak_speed(&self) -> f32 {
        self.peak
    }
}

pub(crate) fn length(vector: Vec3) -> f32 {
    dot(vector, vector).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rendom_scene::ROW_STEP;

    #[test]
    fn collinear_waypoints_neither_cost_time_nor_interrupt_pace() {
        let points = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
        ];
        let direct = Walk::new(Tick(0), &[points[0], points[4]], 1.4).unwrap();
        let through = Walk::new(Tick(0), &points, 1.4).unwrap();
        assert_eq!(through.ends(), direct.ends());
        for at in (0..through.ends().0).step_by(400) {
            assert_eq!(direct.place(Tick(at)), through.place(Tick(at)));
        }
        let turn = Walk::new(
            Tick(0),
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]],
            1.4,
        )
        .unwrap();
        let mid = Tick(turn.ends().0 / 2);
        let speed = length(sub(turn.place(mid + Tick(48)), turn.place(mid - Tick(48)))) / 0.002;
        assert!(speed > 0.5 && speed < 1.3, "{speed}");
        let at = turn.place(mid);
        assert!(at[0] < 1.0 && at[1] > 0.0, "{at:?}");
    }

    #[test]
    fn saved_walk_resumes_to_the_same_rows() {
        let path = [[0.0, 0.0, 0.5], [2.2, 1.0, 0.5], [5.1, 0.0, 0.5]];
        let walk = Walk::new(Tick(0), &path, 1.4).unwrap();
        let mut first = walk.state();
        for _ in 0..120 {
            walk.step(&mut first, ROW_STEP);
        }
        let bytes = serde_json::to_vec(&first).unwrap();
        let mut restored: WalkState = serde_json::from_slice(&bytes).unwrap();
        assert_ne!(walk.place(first.at), path[2]);
        while first.at < walk.ends() {
            assert_eq!(
                walk.step(&mut first, ROW_STEP),
                walk.step(&mut restored, ROW_STEP)
            );
        }
        assert_eq!(walk.place(first.at), path[2]);
    }

    #[test]
    fn a_reversal_walks_all_the_way_and_stops_before_turning_back() {
        let points = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let route = rounded(&points, 0.18);
        assert_eq!(
            route,
            vec![(points[0], 1.0), (points[1], 0.0), (points[2], 1.0)]
        );
        let walk = Walk::along(Tick(0), &route, 1.4).unwrap();
        assert_eq!(walk.path[0].exit, 0.0);
        assert_eq!(walk.path[1].entry, 0.0);
        assert!((walk.place(Tick(walk.ends().0 / 2))[0] - 2.0).abs() < 1.0e-5);
        assert_eq!(walk.place(walk.ends()), points[2]);
    }
}
