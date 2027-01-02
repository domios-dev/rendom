//! Swing trajectories, clearance envelopes, and stance-contact roll helpers.

use crate::feet::{FootStep, Plant};
use crate::order::refused;
use crate::shoe::{Roll, Shoe};
use crate::walk::length;
use rendom_core::math::{
    Turn, UPRIGHT, Vec3, add, dot, mix, rotate, slerp, sub, turn_after, turn_around,
};
use rendom_core::{Error, ObjectId, Tick};
use rendom_solid::{Capsule, Here};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub(crate) struct Clearance {
    pub(crate) arc: f32,
    pub(crate) edge: f32,
    pub(crate) lip: f32,
    pub(crate) soft_departure: bool,
}

impl Clearance {
    pub(crate) fn lift_phase(self, u: f32) -> f32 {
        const JOIN: f32 = 0.15;
        if self.soft_departure && u < JOIN {
            let x = u / JOIN;
            u * x * (2.0 - x)
        } else {
            u
        }
    }

    pub(crate) fn edge_shape(self, phase: f32) -> f32 {
        let u = self.lift_phase(phase);
        4.0 * u * (1.0 - u)
    }

    pub(crate) fn at(self, phase: f32) -> f32 {
        // Keep the rear of a descending shoe above the lip until it has
        // crossed. Touchdown still occurs at the chosen lower contact.
        let lip = ease((phase - 0.64) / 0.22) * ease((1.0 - phase) / 0.08);
        self.arc * lift_shape(phase) + self.edge * self.edge_shape(phase) + self.lip * lip
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) struct TurnBlend {
    from: Turn,
    to: Turn,
    sign: f32,
    angle: Option<f32>,
}

impl TurnBlend {
    pub(crate) fn new(from: Turn, to: Turn) -> Self {
        let cosine = (0..4).map(|i| from[i] * to[i]).sum::<f32>();
        let sign = if cosine < 0.0 { -1.0 } else { 1.0 };
        let angle = (cosine.abs() <= 0.9995).then(|| cosine.abs().acos());
        Self {
            from,
            to,
            sign,
            angle,
        }
    }

    pub(crate) fn at(self, u: f32) -> Turn {
        let (a, b) = self.angle.map_or((1.0 - u, u), |angle| {
            (((1.0 - u) * angle).sin(), (u * angle).sin())
        });
        let q: Turn = std::array::from_fn(|i| self.from[i] * a + self.to[i] * b * self.sign);
        let len = q.iter().map(|x| x * x).sum::<f32>().sqrt();
        q.map(|x| x / len)
    }
}

/// Phase-preserving continuation of an in-flight swing from its real ankle pose
/// at `from_tick` to a new landing at `to_tick`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) struct SwingSplice {
    pub(crate) from_tick: Tick,
    pub(crate) to_tick: Tick,
    pub(crate) prev_to_tick: Tick,
    pub(crate) from_u: f32,
    pub(crate) start_ankle: Vec3,
    pub(crate) start_turn: Turn,
    pub(crate) start_basis: Turn,
    pub(crate) end_ankle: Vec3,
    pub(crate) end_turn: Turn,
    pub(crate) end_basis: Turn,
    pub(crate) extra_clearance: Clearance,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct SwingCurve {
    from: Vec3,
    shift: Vec3,
    pub(crate) basis: Turn,
    scale: Vec3,
    capture_turn: TurnBlend,
    contact_turn: TurnBlend,
    pub(crate) direction: TurnBlend,
    forward_fit: Option<(Vec3, f32)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    splices: Vec<SwingSplice>,
}

fn conj(q: Turn) -> Turn {
    [-q[0], -q[1], -q[2], q[3]]
}

impl SwingCurve {
    pub(crate) fn new(
        shoe: &Shoe,
        from: (Vec3, Turn),
        to: (Vec3, Turn),
        direction: TurnBlend,
        scale: Vec3,
    ) -> Self {
        let basis = direction.at(0.5);
        let (first, last) = (&shoe.swing[0], shoe.swing.last().unwrap());
        let span = add(sub(last.ankle, first.ankle), shoe.swing_travel);
        let span = rotate(basis, std::array::from_fn(|i| span[i] * scale[i]));
        Self {
            from: from.0,
            shift: sub(sub(to.0, from.0), span),
            basis,
            scale,
            capture_turn: TurnBlend::new(first.turn, last.turn),
            contact_turn: TurnBlend::new(from.1, to.1),
            direction,
            forward_fit: None,
            splices: Vec::new(),
        }
    }

    pub(crate) fn fit_forward(&mut self, forward: Vec3, to: Vec3) {
        let forward = rotate(self.basis, forward);
        self.forward_fit = Some((forward, dot(sub(to, self.from), forward)));
    }

    /// Appends a phase-preserving splice starting at `splice.from_tick`, dropping
    /// any later splices beyond that tick.
    pub(crate) fn push_splice(&mut self, splice: SwingSplice) {
        self.splices.retain(|s| s.from_tick < splice.from_tick);
        self.splices.push(splice);
    }

    /// Monotonic swing phase in `[0, 1]` at `tick`, continuous across all splices
    /// even when a redirect extends or shortens touchdown.
    pub(crate) fn phase_at(&self, lift: Tick, land: Tick, tick: Tick) -> f32 {
        if tick <= lift {
            return 0.0;
        }
        if tick >= land {
            return 1.0;
        }
        if let Some(first) = self.splices.first() {
            if tick < first.from_tick {
                return ((tick - lift).0 as f32 / (first.prev_to_tick - lift).0.max(1) as f32)
                    .clamp(0.0, 1.0);
            }
            let idx = self
                .splices
                .partition_point(|s| s.from_tick <= tick)
                .saturating_sub(1);
            let s = &self.splices[idx];
            let w = ((tick - s.from_tick).0 as f32 / (s.to_tick - s.from_tick).0.max(1) as f32)
                .clamp(0.0, 1.0);
            return (s.from_u + (1.0 - s.from_u) * w).clamp(0.0, 1.0);
        }
        ((tick - lift).0 as f32 / (land - lift).0.max(1) as f32).clamp(0.0, 1.0)
    }

    pub(crate) fn at(&self, shoe: &Shoe, u: f32, clearance: Clearance) -> (Vec3, Turn) {
        let ankle = self.ankle(shoe, u, clearance);
        let (a, b, share) = Shoe::frames(&shoe.swing, u);
        let raw = slerp(a.turn, b.turn, share);
        let [x, y, z, w] = self.capture_turn.at(u);
        let roll = turn_after([-x, -y, -z, w], raw);
        (ankle, turn_after(self.contact_turn.at(u), roll))
    }

    /// Evaluates `(ankle, turn, basis)` at a film tick, honoring any in-flight splices.
    pub(crate) fn at_tick(
        &self,
        shoe: &Shoe,
        lift: Tick,
        land: Tick,
        tick: Tick,
        base_clearance: Clearance,
    ) -> (Vec3, Turn, Turn) {
        if let Some(first) = self.splices.first()
            && tick >= first.from_tick
        {
            let idx = self
                .splices
                .partition_point(|s| s.from_tick <= tick)
                .saturating_sub(1);
            let s = &self.splices[idx];
            let w = ((tick - s.from_tick).0 as f32 / (s.to_tick - s.from_tick).0.max(1) as f32)
                .clamp(0.0, 1.0);
            return self.eval_splice(shoe, s, w);
        }
        let u = self.phase_at(lift, land, tick);
        let (ankle, turn) = self.at(shoe, u, base_clearance);
        (ankle, turn, self.direction.at(u))
    }

    pub(crate) fn eval_splice(
        &self,
        shoe: &Shoe,
        s: &SwingSplice,
        w: f32,
    ) -> (Vec3, Turn, Turn) {
        let w = w.clamp(0.0, 1.0);
        let u = (s.from_u + (1.0 - s.from_u) * w).clamp(0.0, 1.0);
        let (raw_a0, raw_t0) = self.at(shoe, s.from_u, Clearance::default());
        let (raw_au, raw_tu) = self.at(shoe, u, Clearance::default());
        let (raw_a1, raw_t1) = self.at(shoe, 1.0, Clearance::default());
        let raw_delta = sub(raw_au, raw_a0);
        let raw_span = sub(raw_a1, raw_a0);
        let actual_span = sub(s.end_ankle, s.start_ankle);
        let shift = sub(actual_span, raw_span);
        let blend = ease(w);
        let mut ankle = add(add(s.start_ankle, raw_delta), shift.map(|c| c * blend));
        ankle[2] += s.extra_clearance.at(w);
        let raw_roll_u = turn_after(raw_tu, conj(raw_t0));
        let raw_roll_1 = turn_after(raw_t1, conj(raw_t0));
        let natural_end = turn_after(raw_roll_1, s.start_turn);
        let residual = turn_after(s.end_turn, conj(natural_end));
        let turn = turn_after(
            slerp(UPRIGHT, residual, blend),
            turn_after(raw_roll_u, s.start_turn),
        );
        let basis = slerp(s.start_basis, s.end_basis, blend);
        (ankle, turn, basis)
    }

    pub(crate) fn ankle(&self, shoe: &Shoe, u: f32, clearance: Clearance) -> Vec3 {
        let first = shoe.swing[0].ankle;
        let point = |phase: f32| {
            let (a, b, share) = Shoe::frames(&shoe.swing, phase);
            let source = mix(a.ankle, b.ankle, share);
            let travelled = add(sub(source, first), shoe.swing_travel.map(|x| x * phase));
            let travelled = rotate(
                self.basis,
                std::array::from_fn(|i| travelled[i] * self.scale[i]),
            );
            let shift = self.shift.map(|x| x * ease(phase));
            if let Some((forward, span)) = self.forward_fit {
                let travelled = add(travelled, shift);
                // A captured swing longer than half a cycle must be
                // shortened to leave the other foot down. Spread its forward
                // travel over the available time, easing only at the ends.
                const RAMP: f32 = 0.16;
                let progress = if phase < RAMP {
                    0.5 * phase * phase / RAMP
                } else if phase > 1.0 - RAMP {
                    1.0 - RAMP - 0.5 * (1.0 - phase).powi(2) / RAMP
                } else {
                    phase - 0.5 * RAMP
                } / (1.0 - RAMP);
                let extra = span * progress - dot(travelled, forward);
                add(self.from, add(travelled, forward.map(|axis| axis * extra)))
            } else {
                add(add(self.from, travelled), shift)
            }
        };
        let mut ankle = point(u);
        let departure = clearance.lift_phase(u);
        if departure != u {
            ankle[2] = point(departure)[2];
        }
        // Ease the vertical approach while preserving horizontal timing and pitch.
        const APPROACH: f32 = 0.22;
        if u > 1.0 - APPROACH {
            let left = (1.0 - u) / APPROACH;
            let slowed = 1.0 - APPROACH * left * (0.25 + 0.75 * left * (2.0 - left));
            ankle[2] = point(slowed)[2];
        }
        ankle[2] += clearance.at(u);
        ankle
    }
}

/// Shared support anchor and sole-intrusion check used by both film validation
/// and incremental/resumed direct stepping.
pub(crate) fn check_plant_support(
    world: &Here<'_>,
    actor: ObjectId,
    plant: &Plant,
    tick: Tick,
    label: impl Fn(ObjectId) -> String,
) -> Result<Option<Error>, Error> {
    let still_supports = world.support_space(plant.ground).is_some_and(|space| {
        let anchor = rendom_mesh::mesh_to_world_point(
            plant.anchor,
            space.middle,
            space.turn,
            space.size,
            [0.0; 3],
            [1.0; 3],
        );
        space == plant.support && length(sub(anchor, plant.sole)) <= 0.0005
    });
    if !still_supports {
        return Ok(Some(refused(
            "act.moving_support",
            format!(
                "{} moves, turns or disappears while a foot is planted",
                label(plant.ground)
            ),
            "keep that support still until lift-off, or use a different landing",
        )));
    }
    let [a, b, c, d, heel, ball, centre] = plant.footprint;
    for point in [heel, ball, centre]
        .into_iter()
        .chain(sole_samples([a, b, c, d]))
    {
        let above = world
            .ground_below(add(point, [0.0, 0.0, 0.30]), 0.31, actor)?
            .filter(|hit| hit.place[2] > point[2] + 0.008)
            .map(|hit| hit.thing);
        let intruder = if above.is_some() {
            above
        } else {
            // A taller object can enclose the start of the downward ray.
            let at = add(point, [0.0, 0.0, 0.010]);
            let probe = Capsule {
                radius: 0.001,
                height: 0.002,
            };
            world
                .sweep_ignoring(probe, at, at, actor)?
                .map(|hit| hit.touch.thing)
        };
        if let Some(id) = intruder {
            return Ok(Some(refused(
                "act.support_intrusion",
                format!(
                    "{} rises into a planted foot at {:.3} s",
                    label(id),
                    tick.seconds()
                ),
                "keep that surface below the sole until lift-off, or use a different landing",
            )));
        }
    }
    Ok(None)
}

pub(crate) fn sole_samples(quad: [Vec3; 4]) -> impl Iterator<Item = Vec3> {
    (0..5).flat_map(move |x| {
        (0..7).map(move |y| {
            let u = x as f32 / 4.0;
            let v = y as f32 / 6.0;
            mix(mix(quad[0], quad[2], u), mix(quad[1], quad[3], u), v)
        })
    })
}

pub(crate) fn shoe_contact(shoe: &Shoe, ratio: Vec3, plant: &Plant, phase: f32) -> (Vec3, Turn) {
    if let Some(override_pose) = plant.override_pose {
        return override_pose;
    }
    if phase < 0.0 || plant.level {
        return (plant.ankle, turn_after(plant.basis, shoe.idle.turn));
    }
    let (phase, ball) = if plant.descends {
        const SETTLE: f32 = 0.24;
        let phase = if phase < SETTLE {
            shoe.ball_landing + (shoe.transfer - shoe.ball_landing) * ease(phase / SETTLE)
        } else {
            shoe.transfer + (1.0 - shoe.transfer) * (phase - SETTLE) / (1.0 - SETTLE)
        };
        (phase, 1.0)
    } else {
        (phase, pivot_share(phase, shoe.transfer))
    };
    let roll = Shoe::sample(&shoe.stance, phase);
    let idle_pivot = mix(shoe.idle.heel, shoe.planted_ball, ball);
    roll_about(
        shoe,
        ratio,
        plant,
        roll,
        mix(roll.heel, roll.ball, ball),
        idle_pivot,
    )
}

pub(crate) fn stance_contact(shoe: &Shoe, ratio: Vec3, step: &FootStep, at: Tick) -> (Vec3, Turn) {
    if step.terminal && step.at.descends {
        let settle = ease((at - step.land).seconds() as f32 / 0.18);
        settling_contact(shoe, ratio, &step.at, settle)
    } else {
        let phase = if step.terminal || step.roll_until == step.land {
            -1.0
        } else {
            (at - step.land).0 as f32 / (step.roll_until - step.land).0.max(1) as f32
        };
        shoe_contact(shoe, ratio, &step.at, phase)
    }
}

fn roll_about(
    shoe: &Shoe,
    ratio: Vec3,
    plant: &Plant,
    roll: Roll,
    pivot: Vec3,
    idle_pivot: Vec3,
) -> (Vec3, Turn) {
    let mut shift = sub(sub(roll.ankle, pivot), sub(shoe.idle.ankle, idle_pivot));
    shift[2] = roll.ankle[2]
        - roll.floor[0].min(roll.floor[1])
        - (shoe.idle.ankle[2] - shoe.idle.floor[0].min(shoe.idle.floor[1]));
    let shift = std::array::from_fn(|i| shift[i] * ratio[i]);
    (
        add(plant.ankle, rotate(plant.basis, shift)),
        turn_after(plant.basis, roll.turn),
    )
}

fn settling_contact(shoe: &Shoe, ratio: Vec3, plant: &Plant, share: f32) -> (Vec3, Turn) {
    let first = Shoe::sample(&shoe.stance, shoe.ball_landing);
    let roll = Shoe::sample(&[first, shoe.idle], share);
    roll_about(shoe, ratio, plant, roll, roll.ball, shoe.idle.ball)
}

pub(crate) fn landing_contact(
    shoe: &Shoe,
    ratio: Vec3,
    plant: &Plant,
    terminal: bool,
) -> (Vec3, Turn) {
    if terminal && plant.descends {
        settling_contact(shoe, ratio, plant, 0.0)
    } else {
        shoe_contact(shoe, ratio, plant, if terminal { -1.0 } else { 0.0 })
    }
}

pub(crate) fn pivot_share(phase: f32, transfer: f32) -> f32 {
    ease((phase - transfer + 0.045) / 0.09)
}

pub(crate) fn lift_shape(u: f32) -> f32 {
    (std::f32::consts::PI * u).sin().powi(2)
}

pub(crate) fn swing(steps: &[FootStep], tick: Tick) -> (&Plant, Option<&FootStep>, f32) {
    let n = steps.partition_point(|step| step.land <= tick).max(1);
    let plant = &steps[n - 1].at;
    if let Some(next) = steps.get(n).filter(|next| tick > next.lift) {
        let share = next
            .swing
            .as_ref()
            .map_or_else(
                || (tick - next.lift).0 as f32 / (next.land - next.lift).0.max(1) as f32,
                |curve| curve.phase_at(next.lift, next.land, tick),
            );
        (plant, Some(next), share)
    } else {
        (plant, None, 0.0)
    }
}

pub(crate) fn surface(steps: &[FootStep], tick: Tick) -> f32 {
    let (a, b, u) = swing(steps, tick);
    b.map_or(a.sole[2], |b| {
        let progress = if b.at.descends { u / 0.76 } else { u };
        a.sole[2] + (b.at.sole[2] - a.sole[2]) * ease(progress)
    })
}

pub(crate) fn heading(front: Vec3, direction: Vec3, fallback: Turn) -> Turn {
    if direction[0].abs() + direction[1].abs() < 1e-5 {
        fallback
    } else {
        turn_around(
            [0.0, 0.0, 1.0],
            direction[1].atan2(direction[0]) - front[1].atan2(front[0]),
        )
    }
}

pub(crate) fn horizontal_unit(v: Vec3) -> Vec3 {
    let len = v[0].hypot(v[1]);
    if len > 1e-6 {
        [v[0] / len, v[1] / len, 0.0]
    } else {
        [0.0; 3]
    }
}

pub(crate) fn signed_yaw_delta(from: Vec3, to: Vec3) -> f32 {
    let a = horizontal_unit(from);
    let b = horizontal_unit(to);
    if a == [0.0; 3] || b == [0.0; 3] {
        return 0.0;
    }
    let cos = dot(a, b).clamp(-1.0, 1.0);
    let sin = a[0] * b[1] - a[1] * b[0];
    if sin.abs() < 1e-6 && cos < -0.9999 {
        std::f32::consts::PI
    } else {
        sin.atan2(cos)
    }
}

pub(crate) fn rotate_horizontal(dir: Vec3, angle: f32) -> Vec3 {
    let d = horizontal_unit(dir);
    let (s, c) = angle.sin_cos();
    [c * d[0] - s * d[1], s * d[0] + c * d[1], 0.0]
}

pub(crate) fn ease(value: f32) -> f32 {
    let u = value.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}
