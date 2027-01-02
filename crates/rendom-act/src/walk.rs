use crate::order::refused;
use rendom_core::math::{Vec3, add, dot, scale, sub};
use rendom_core::{Error, Tick};
use serde::{Deserialize, Serialize};

const ACCEL_SECONDS: f64 = 0.35;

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
    #[serde(skip_serializing_if = "Option::is_none")]
    turn: Option<StationTurn>,
}

#[derive(Debug, Clone, Copy, Serialize)]
struct StationTurn {
    from: Vec3,
    angle: f32,
    length: f32,
}

impl StationTurn {
    fn direction(self, progress: f32) -> Vec3 {
        let (sin, cos) = (self.angle * progress).sin_cos();
        [
            cos * self.from[0] - sin * self.from[1],
            sin * self.from[0] + cos * self.from[1],
            0.0,
        ]
    }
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
        Self::along_segments(starts, route, &[], pace)
    }

    pub(crate) fn along_turns(
        starts: Tick,
        route: &[(Vec3, f64)],
        pace: f32,
        facing: Vec3,
        stride: f32,
    ) -> Result<Self, Error> {
        let horizontal = |v: Vec3| {
            let v = [v[0], v[1], 0.0];
            scale(v, length(v).max(1e-8).recip())
        };
        let mut points = vec![route[0]];
        let mut turns = Vec::new();
        let mut previous = horizontal(facing);
        for pair in route.windows(2) {
            let direction = horizontal(sub(pair[1].0, pair[0].0));
            if direction == [0.0; 3] {
                points.push(pair[1]);
                turns.push(None);
                continue;
            }
            let cosine = dot(previous, direction);
            if cosine < 0.5 {
                let sine = previous[0] * direction[1] - previous[1] * direction[0];
                let angle = if sine.abs() < 1e-6 && cosine < 0.0 {
                    std::f32::consts::PI
                } else {
                    sine.atan2(cosine)
                };
                // A turn occupies several ordinary swing periods while its
                // ground position stays fixed. Leave room for roughly 30°
                // of heading per captured swing.
                let length = stride * (angle.abs() / std::f32::consts::FRAC_PI_6).ceil();
                points.last_mut().unwrap().1 = 0.0;
                points.push((pair[0].0, 0.0));
                turns.push(Some(StationTurn {
                    from: previous,
                    angle,
                    length,
                }));
            }
            previous = direction;
            points.push(pair[1]);
            turns.push(None);
        }
        Self::along_segments(starts, &points, &turns, pace)
    }

    fn along_segments(
        starts: Tick,
        route: &[(Vec3, f64)],
        turns: &[Option<StationTurn>],
        pace: f32,
    ) -> Result<Self, Error> {
        let pace = f64::from(pace);
        let acceleration = pace / ACCEL_SECONDS;
        let mut speed: Vec<_> = route.iter().map(|(_, limit)| pace * limit).collect();
        let distances: Vec<_> = route
            .windows(2)
            .enumerate()
            .map(|(i, p)| {
                f64::from(
                    turns
                        .get(i)
                        .and_then(|turn| *turn)
                        .map_or_else(|| length(sub(p[1].0, p[0].0)), |turn| turn.length),
                )
            })
            .collect();
        speed[0] = 0.0;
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
            let turn = turns.get(i).and_then(|turn| *turn);
            let limit = turn.map_or(pace, |turn| pace.min(1.7 * metres / f64::from(turn.angle.abs())));
            let peak =
                limit.min((acceleration * metres + (entry.powi(2) + exit.powi(2)) * 0.5).sqrt());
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
                turn,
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
                leg.turn.map_or_else(
                    || scale(sub(leg.to, leg.from), (1.0 / leg.metres) as f32),
                    |turn| turn.direction(1.0),
                )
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
            direction: leg.turn.map_or_else(
                || scale(delta, (1.0 / leg.metres) as f32),
                |turn| turn.direction(progress),
            ),
            distance: (leg.before + travelled) as f32,
            speed: speed as f32,
            turning: leg.turn.is_some(),
        }
    }

    pub(crate) fn point_at_distance(&self, distance: f32) -> Vec3 {
        let distance = f64::from(distance).max(0.0);
        let index = self
            .path
            .partition_point(|leg| leg.before + leg.metres <= distance);
        self.path.get(index).map_or(self.final_place, |leg| {
            add(
                leg.from,
                scale(
                    sub(leg.to, leg.from),
                    ((distance - leg.before) / leg.metres).clamp(0.0, 1.0) as f32,
                ),
            )
        })
    }

    pub(crate) fn peak_speed(&self) -> f32 {
        self.peak
    }

    pub(crate) fn turn_ahead(&self, distance: f32, reach: f32) -> bool {
        let distance = f64::from(distance);
        let next = self.path.partition_point(|leg| leg.before <= distance);
        self.path
            .get(next)
            .is_some_and(|leg| leg.turn.is_some() && leg.before - distance <= f64::from(reach))
    }

    pub(crate) fn near_turn(&self, distance: f32, reach: f32) -> bool {
        let distance = f64::from(distance);
        let reach = f64::from(reach);
        self.path.iter().any(|leg| {
            leg.turn.is_some()
                && distance >= leg.before - reach
                && distance <= leg.before + leg.metres + reach
        })
    }

    /// The first film tick at or beyond a distance along this path.
    pub(crate) fn at_distance(&self, distance: f32) -> Tick {
        let (mut low, mut high) = (self.starts.0, self.ends.0);
        while low < high {
            let at = low + (high - low) / 2;
            if self.motion(Tick(at)).distance < distance {
                low = at + 1;
            } else {
                high = at;
            }
        }
        Tick(low)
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
