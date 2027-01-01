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

#[derive(Debug, Serialize)]
pub(crate) struct Walk {
    starts: Tick,
    ends: Tick,
    path: Vec<Leg>,
    pace: f64,
    final_place: Vec3,
}

#[derive(Debug, Serialize)]
struct Leg {
    from: Vec3,
    to: Vec3,
    from_tick: Tick,
    to_tick: Tick,
    ramp: f64,
    cruise: f64,
    metres: f64,
}

impl Walk {
    pub(crate) fn new(starts: Tick, points: &[Vec3], pace: f32) -> Result<Self, Error> {
        let pace = f64::from(pace);
        let mut path = Vec::new();
        let mut ends = starts;
        for pair in points.windows(2) {
            let from = pair[0];
            let to = pair[1];
            let metres = f64::from(length(sub(to, from)));
            if metres == 0.0 {
                continue;
            }
            let ramp = (metres / pace).min(ACCEL_SECONDS);
            let cruise = metres / pace - ramp;
            let duration = 2.0 * ramp + cruise;
            let ticks = Tick::from_seconds(duration);
            let to_tick = ends.0.checked_add(ticks.0.max(1)).map(Tick);
            let Some(to_tick) = to_tick.filter(|time| i32::try_from(time.0).is_ok()) else {
                return Err(refused(
                    "act.too_long",
                    "the walk ends outside the film clock",
                    "shorten the path or raise its pace",
                ));
            };
            path.push(Leg {
                from,
                to,
                from_tick: ends,
                to_tick,
                ramp,
                cruise,
                metres,
            });
            ends = to_tick;
        }
        Ok(Self {
            starts,
            ends,
            path,
            pace,
            final_place: *points.last().expect("a path has a start"),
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

    pub(crate) fn place(&self, tick: Tick) -> Vec3 {
        let index = self.path.partition_point(|leg| leg.to_tick <= tick);
        let Some(leg) = self.path.get(index) else {
            return self.final_place;
        };
        let duration = 2.0 * leg.ramp + leg.cruise;
        let phase = (tick - leg.from_tick).0 as f64 / (leg.to_tick - leg.from_tick).0 as f64;
        let time = phase.clamp(0.0, 1.0) * duration;
        let travelled = if time < leg.ramp {
            self.pace * time * time / (2.0 * leg.ramp)
        } else if time <= leg.ramp + leg.cruise {
            self.pace * (time - leg.ramp / 2.0)
        } else {
            let left = duration - time;
            leg.metres - self.pace * left * left / (2.0 * leg.ramp)
        };
        add(
            leg.from,
            scale(sub(leg.to, leg.from), (travelled / leg.metres) as f32),
        )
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
}
