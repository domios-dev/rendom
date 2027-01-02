//! Swing trajectories, clearance envelopes, and stance-contact roll helpers.

use crate::feet::{FootStep, Plant};
use crate::shoe::{Roll, Shoe};
use rendom_core::Tick;
use rendom_core::math::{
    Turn, UPRIGHT, Vec3, add, dot, mix, rotate, slerp, sub, turn_after, turn_around,
};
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
        let length = q.iter().map(|x| x * x).sum::<f32>().sqrt();
        q.map(|x| x / length)
    }
}

/// Smooth C1 retargeting of an in-flight swing from `from_u` (<= 0.60) to touchdown.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) struct ReaimShift {
    pub(crate) from_u: f32,
    pub(crate) ankle_delta: Vec3,
    pub(crate) turn_delta: Turn,
    pub(crate) basis_to: Turn,
}

impl ReaimShift {
    pub(crate) fn new(
        from_u: f32,
        old_to: (Vec3, Turn),
        new_to: (Vec3, Turn),
        basis_to: Turn,
    ) -> Self {
        let [x, y, z, w] = old_to.1;
        let turn_delta = turn_after(new_to.1, [-x, -y, -z, w]);
        Self {
            from_u: from_u.clamp(0.0, 0.99),
            ankle_delta: sub(new_to.0, old_to.0),
            turn_delta,
            basis_to,
        }
    }

    fn share(self, u: f32) -> f32 {
        if u <= self.from_u {
            0.0
        } else {
            ease((u - self.from_u) / (1.0 - self.from_u).max(1e-4))
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) struct SwingCurve {
    from: Vec3,
    shift: Vec3,
    pub(crate) basis: Turn,
    scale: Vec3,
    capture_turn: TurnBlend,
    contact_turn: TurnBlend,
    pub(crate) direction: TurnBlend,
    forward_fit: Option<(Vec3, f32)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reaim: Option<ReaimShift>,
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
            reaim: None,
        }
    }

    pub(crate) fn fit_forward(&mut self, forward: Vec3, to: Vec3) {
        let forward = rotate(self.basis, forward);
        self.forward_fit = Some((forward, dot(sub(to, self.from), forward)));
    }

    pub(crate) fn with_reaim(
        mut self,
        from_u: f32,
        old_to: (Vec3, Turn),
        new_to: (Vec3, Turn),
        basis_to: Turn,
    ) -> Self {
        self.reaim = Some(ReaimShift::new(from_u, old_to, new_to, basis_to));
        self
    }

    pub(crate) fn direction_at(self, u: f32) -> Turn {
        let base = self.direction.at(u);
        if let Some(reaim) = self.reaim {
            let s = reaim.share(u);
            if s > 0.0 {
                return slerp(base, reaim.basis_to, s);
            }
        }
        base
    }

    pub(crate) fn at(self, shoe: &Shoe, u: f32, clearance: Clearance) -> (Vec3, Turn) {
        let ankle = self.ankle(shoe, u, clearance);
        let (a, b, share) = Shoe::frames(&shoe.swing, u);
        let raw = slerp(a.turn, b.turn, share);
        let [x, y, z, w] = self.capture_turn.at(u);
        let roll = turn_after([-x, -y, -z, w], raw);
        let mut turn = turn_after(self.contact_turn.at(u), roll);
        if let Some(reaim) = self.reaim {
            let s = reaim.share(u);
            if s > 0.0 {
                turn = turn_after(slerp(UPRIGHT, reaim.turn_delta, s), turn);
            }
        }
        (ankle, turn)
    }

    pub(crate) fn ankle(self, shoe: &Shoe, u: f32, clearance: Clearance) -> Vec3 {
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
        if let Some(reaim) = self.reaim {
            let s = reaim.share(u);
            if s > 0.0 {
                ankle = add(ankle, reaim.ankle_delta.map(|x| x * s));
            }
        }
        ankle
    }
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
        let share = (tick - next.lift).0 as f32 / (next.land - next.lift).0.max(1) as f32;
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
