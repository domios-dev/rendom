use super::edit::Action;
use super::style::look::*;
use rendom_core::Camera;
use rendom_scene::WorldBox;
use rendom_sheet::{canvas::Canvas, font::Typeface};

type Point = [f32; 2];

#[derive(Default, Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    #[default]
    Move,
    Rotate,
    Scale,
}

impl Mode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Move => "Move",
            Self::Rotate => "Rotate",
            Self::Scale => "Scale",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Handle {
    Axis(usize),
    Ground,
}

#[derive(Clone, Copy)]
struct Arm {
    end: Point,
    unit: Point,
    px_per_metre: f32,
}

#[derive(Clone)]
pub(super) struct Gizmo {
    pub centre: Point,
    arms: [Option<Arm>; 3],
    pub mode: Mode,
    pub scale: f32,
    yaw: f32,
}

#[derive(Clone)]
pub(super) struct Drag {
    pub gizmo: Gizmo,
    pub handle: Handle,
    pub start: Point,
}

pub(super) enum Event {
    Preview(Option<Action>),
    Commit(Option<Action>),
}

fn plus(a: Point, b: Point) -> Point {
    [a[0] + b[0], a[1] + b[1]]
}

fn minus(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1]]
}

fn times(p: Point, factor: f32) -> Point {
    [p[0] * factor, p[1] * factor]
}

fn dot(a: Point, b: Point) -> f32 {
    a[0] * b[0] + a[1] * b[1]
}

fn distance(p: Point) -> f32 {
    p[0].hypot(p[1])
}

fn project_onto(point: Point, start: Point, end: Point) -> f32 {
    let span = minus(end, start);
    (dot(minus(point, start), span) / dot(span, span).max(0.001)).clamp(0.0, 1.0)
}

impl Gizmo {
    pub fn project(
        lens: Camera,
        bounds: WorldBox,
        rect: [f32; 4],
        aspect: f32,
        scale: f32,
        mode: Mode,
        yaw: f32,
    ) -> Option<Self> {
        let [x, y, w, h] = rect;
        let width = GIZMO_ARM * scale;
        let to_pixels = |[u, v]: Point| [x + u * w, y + v * h];
        let (point, depth) = lens.screen(bounds.middle, aspect)?;
        let centre = to_pixels(point);
        let sample = (depth * 0.001).max(0.00001);
        let arms = std::array::from_fn(|axis| {
            let mut end = bounds.middle;
            end[axis] += sample;
            let (point, _) = lens.screen(end, aspect)?;
            let along = minus(to_pixels(point), centre);
            let size = distance(along);
            if size < 0.02 {
                return None;
            }
            let unit = times(along, size.recip());
            Some(Arm {
                end: plus(centre, times(unit, width)),
                unit,
                px_per_metre: size / sample,
            })
        });
        (centre[0] >= x && centre[0] < x + w && centre[1] >= y && centre[1] < y + h).then_some(
            Self {
                centre,
                arms,
                mode,
                scale,
                yaw,
            },
        )
    }

    fn ground(&self) -> Option<[Point; 4]> {
        let [Some(x), Some(y), _] = self.arms else {
            return None;
        };
        let corner = |a, b| {
            plus(
                self.centre,
                times(plus(times(x.unit, a), times(y.unit, b)), self.scale),
            )
        };
        Some([
            corner(14.0, 14.0),
            corner(26.0, 14.0),
            corner(26.0, 26.0),
            corner(14.0, 26.0),
        ])
    }

    fn ring_axes(&self) -> (Point, Point) {
        let radius = self.scale * GIZMO_ARM;
        if let [Some(x), Some(y), _] = self.arms {
            let perp = [-x.unit[1], x.unit[0]];
            let cross = dot(y.unit, perp);
            let along = dot(y.unit, x.unit);
            let minor = cross.abs().max(0.35) * if cross < 0.0 { -1.0 } else { 1.0 };
            let v = plus(times(x.unit, along * 0.5), times(perp, minor));
            let v_len = distance(v).max(0.35);
            let clamped_v = if v_len > 1.0 { times(v, v_len.recip()) } else { v };
            return (times(x.unit, radius), times(clamped_v, radius));
        }
        ([radius, 0.0], [0.0, radius])
    }

    fn ring_point(&self, angle: f32) -> Point {
        let (u, v) = self.ring_axes();
        plus(self.centre, plus(times(u, angle.cos()), times(v, angle.sin())))
    }

    pub fn hit(&self, point: Point) -> Option<Handle> {
        if self.mode == Mode::Rotate {
            let catch = self.scale * GIZMO_AXIS_HIT * 0.5;
            let count = 36;
            let step = std::f32::consts::TAU / count as f32;
            let nearest = (0..count)
                .map(|index| {
                    let a = self.ring_point(index as f32 * step);
                    let b = self.ring_point((index + 1) as f32 * step);
                    let on = plus(a, times(minus(b, a), project_onto(point, a, b)));
                    distance(minus(point, on))
                })
                .fold(f32::INFINITY, f32::min);
            return (nearest <= catch).then_some(Handle::Axis(2));
        }
        let arm = self
            .arms
            .iter()
            .enumerate()
            .filter_map(|(index, arm)| {
                let arm = arm.as_ref()?;
                let endpoint = minus(point, arm.end);
                let catch = self.scale * GIZMO_ENDPOINT_HIT * 0.5;
                if endpoint.iter().all(|side| side.abs() <= catch) {
                    return Some((distance(endpoint), Handle::Axis(index)));
                }
                let nearest = plus(
                    self.centre,
                    times(
                        minus(arm.end, self.centre),
                        project_onto(point, self.centre, arm.end),
                    ),
                );
                let gap = distance(minus(point, nearest));
                (gap < self.scale * GIZMO_AXIS_HIT * 0.5)
                    .then_some((gap + catch, Handle::Axis(index)))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0));
        if self.mode == Mode::Move
            && let Some(points) = self.ground()
        {
            let offsets = std::array::from_fn::<_, 4, _>(|i| {
                let edge = minus(points[(i + 1) % 4], points[i]);
                let d = minus(point, points[i]);
                edge[0] * d[1] - edge[1] * d[0]
            });
            if offsets.iter().all(|&one| one >= 0.0) || offsets.iter().all(|&one| one <= 0.0) {
                return Some(Handle::Ground);
            }
        }
        arm.map(|(_, handle)| handle)
    }

    pub fn paint(
        &self,
        canvas: &mut Canvas,
        font: &Typeface,
        origin: Point,
        active: Option<Handle>,
    ) {
        let segment = |canvas: &mut Canvas, a, b, axis: usize, active: bool| {
            let [stroke, handle_stroke] = [GIZMO_STROKE, GIZMO_ACTIVE_STROKE];
            let colour = if active {
                ACTIVE_ORANGE
            } else {
                GIZMO_AXIS_COLOUR[axis]
            };
            let width = self.scale * if active { handle_stroke } else { stroke };
            let from = minus(a, origin);
            let to = minus(b, origin);
            line_alpha(canvas, from, to, width + self.scale * 1.5, BACKGROUND, 120);
            line_alpha(canvas, from, to, width, colour, 255);
        };
        let label = |canvas: &mut Canvas, at: Point, index: usize, active| {
            let text = ["X", "Y", "Z"][index];
            let size = HELP_LABEL * self.scale;
            let (w, h) = font.measure(text, size);
            let [x, y] = minus(at, origin);
            let px = (x - w as f32 * 0.5).round() as i32;
            let py = (y - h as f32 * 0.5).round() as i32;
            let colour = if active {
                ACTIVE_ORANGE
            } else {
                GIZMO_AXIS_COLOUR[index]
            };
            for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                font.draw(canvas, px + dx, py + dy, text, size, BACKGROUND);
            }
            font.draw(canvas, px, py, text, size, colour);
        };
        if self.mode == Mode::Rotate {
            let held = active == Some(Handle::Axis(2));
            let (dash, gap) = GIZMO_AXIS_PATTERN[2].expect("Z has dashes");
            let pitch = if held { 5.0 } else { dash + gap };
            let count = (std::f32::consts::TAU * GIZMO_ARM / pitch).ceil() as usize;
            let step = std::f32::consts::TAU / count as f32;
            for index in 0..count {
                let at = index as f32 * step;
                let end = at + if held { step } else { step * dash / pitch };
                segment(canvas, self.ring_point(at), self.ring_point(end), 2, held);
            }
            let (u, _) = self.ring_axes();
            let u_len = distance(u).max(1.0);
            let out = times(u, u_len.recip());
            label(
                canvas,
                plus(self.ring_point(0.0), times(out, self.scale * (GIZMO_END + 4.0))),
                2,
                held,
            );
            return;
        }
        for (index, arm) in self.arms.iter().enumerate() {
            let Some(arm) = arm else {
                continue;
            };
            let held = active == Some(Handle::Axis(index));
            let end_size = GIZMO_END * self.scale;
            let at = |length| plus(self.centre, times(arm.unit, length * self.scale));
            if let Some((dash, gap)) = GIZMO_AXIS_PATTERN[index].filter(|_| !held) {
                let mut from = 0.0_f32;
                while from < GIZMO_ARM {
                    segment(
                        canvas,
                        at(from),
                        at((from + dash).min(GIZMO_ARM)),
                        index,
                        false,
                    );
                    from += dash + gap;
                }
            } else {
                segment(canvas, self.centre, arm.end, index, held);
            }
            if self.mode == Mode::Move {
                let base = minus(arm.end, times(arm.unit, end_size));
                let wing = times([-arm.unit[1], arm.unit[0]], end_size * 0.5);
                segment(canvas, plus(base, wing), arm.end, index, held);
                segment(canvas, minus(base, wing), arm.end, index, held);
            } else {
                let half = end_size * 0.5;
                let at = minus(minus(arm.end, origin), [half; 2]).map(|value| value.round() as i32);
                let side = end_size.round() as i32;
                let halo = self.scale.round().max(1.0) as i32;
                canvas.fill_rect(
                    at[0] - halo,
                    at[1] - halo,
                    side + 2 * halo,
                    side + 2 * halo,
                    BACKGROUND,
                );
                canvas.fill_rect(
                    at[0],
                    at[1],
                    side,
                    side,
                    if held {
                        ACTIVE_ORANGE
                    } else {
                        GIZMO_AXIS_COLOUR[index]
                    },
                );
            }
            label(canvas, at(GIZMO_ARM + GIZMO_END + 6.0), index, held);
        }
        if self.mode == Mode::Move
            && let Some(points) = self.ground()
        {
            let held = active == Some(Handle::Ground);
            for (a, b) in points.into_iter().zip(points.into_iter().cycle().skip(1)) {
                segment(canvas, a, b, 0, held);
            }
        }
    }
}

impl Drag {
    pub fn action(&self, end: Point, fine: bool, snap: bool) -> Option<Action> {
        let delta = minus(end, self.start);
        if distance(delta) < 1.0 {
            return None;
        }
        let gain = if fine { 0.1 } else { 1.0 };
        let round = |value: f32, unit: f32| {
            f64::from(if snap {
                (value / unit).round() * unit
            } else {
                value
            })
        };
        match (self.gizmo.mode, self.handle) {
            (Mode::Move, Handle::Axis(axis)) => {
                let arm = self.gizmo.arms[axis]?;
                let mut by = [0.0; 3];
                by[axis] = round(gain * dot(delta, arm.unit) / arm.px_per_metre, 0.1);
                Some(Action::Move(by))
            }
            (Mode::Move, Handle::Ground) => {
                let [Some(x), Some(y), _] = self.gizmo.arms else {
                    return None;
                };
                let determinant = x.unit[0] * y.unit[1] - x.unit[1] * y.unit[0];
                if determinant.abs() < 0.03 {
                    return None;
                }
                let dx = (y.unit[1] * delta[0] - y.unit[0] * delta[1]) / determinant;
                let dy = (x.unit[0] * delta[1] - x.unit[1] * delta[0]) / determinant;
                Some(Action::Move([
                    round(dx * gain / x.px_per_metre, 0.1),
                    round(dy * gain / y.px_per_metre, 0.1),
                    0.0,
                ]))
            }
            (Mode::Rotate, Handle::Axis(2)) => {
                let a = minus(self.start, self.gizmo.centre);
                let b = minus(end, self.gizmo.centre);
                let angle = (b[0] * a[1] - b[1] * a[0]).atan2(dot(a, b)).to_degrees();
                Some(Action::Turn(
                    f64::from(self.gizmo.yaw) + round(gain * angle, 15.0),
                ))
            }
            (Mode::Scale, Handle::Axis(axis)) => {
                let arm = self.gizmo.arms[axis]?;
                let distance = dot(delta, arm.unit) / (GIZMO_ARM * self.gizmo.scale);
                let factor = round((gain * distance).clamp(-5.0, 5.0).exp(), 0.1).max(0.1);
                Some(Action::Size {
                    factor,
                    axis: Some(axis),
                })
            }
            _ => None,
        }
    }
}

/// Rasterize a round-ended segment with one physical pixel of edge coverage.
fn line_alpha(canvas: &mut Canvas, a: Point, b: Point, stroke: f32, colour: [u8; 3], max_alpha: u8) {
    let radius = stroke * 0.5 + 0.5;
    let low = std::array::from_fn::<_, 2, _>(|i| (a[i].min(b[i]) - radius).floor() as i32);
    let high = std::array::from_fn::<_, 2, _>(|i| (a[i].max(b[i]) + radius).ceil() as i32);
    let span = minus(b, a);
    for y in low[1]..high[1] {
        for x in low[0]..high[0] {
            let p = [x as f32 + 0.5, y as f32 + 0.5];
            let d = distance(minus(p, plus(a, times(span, project_onto(p, a, b)))));
            let coverage = ((radius - d).clamp(0.0, 1.0) * f32::from(max_alpha)).round() as u8;
            if coverage > 0 {
                canvas.blend_pixel(x, y, colour, coverage);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_gizmo(mode: Mode) -> Gizmo {
        let lens = Camera {
            pos: [-3.5, -6.5, 2.6],
            target: [0.0, 0.5, 0.8],
            vfov: 36.0,
            focus: 1.0,
            aperture: 0.0,
            shift: [0.0, 0.0],
        };
        let bounds = WorldBox {
            middle: [0.0, 0.5, 0.8],
            size: [1.2, 1.2, 1.6],
            turn: [0.0, 0.0, 0.0, 1.0],
        };
        Gizmo::project(
            lens,
            bounds,
            [0.0, 0.0, 1280.0, 664.0],
            16.0 / 9.0,
            1.0,
            mode,
            10.0,
        )
        .expect("projected gizmo")
    }

    #[test]
    fn gizmo_projects_z_up_and_hits_handles_and_drag_actions() {
        let move_gizmo = test_gizmo(Mode::Move);
        let x_arm = move_gizmo.arms[0].expect("X arm");
        let z_arm = move_gizmo.arms[2].expect("Z arm");
        assert!(x_arm.unit[0] > 0.8, "X goes right on screen");
        assert!(z_arm.unit[1] < -0.8, "Z goes up on screen");
        assert_eq!(move_gizmo.hit(x_arm.end), Some(Handle::Axis(0)));
        assert_eq!(move_gizmo.hit(z_arm.end), Some(Handle::Axis(2)));

        let drag = Drag {
            gizmo: move_gizmo.clone(),
            handle: Handle::Axis(0),
            start: x_arm.end,
        };
        let Some(Action::Move([dx, dy, dz])) =
            drag.action(plus(x_arm.end, [40.0, 0.0]), false, false)
        else {
            panic!("expected move action");
        };
        assert!(dx > 0.0 && dy == 0.0 && dz == 0.0);

        let rot = test_gizmo(Mode::Rotate);
        let ring = rot.ring_point(0.0);
        assert_eq!(rot.hit(ring), Some(Handle::Axis(2)));
        let rot_drag = Drag {
            gizmo: rot.clone(),
            handle: Handle::Axis(2),
            start: ring,
        };
        let Some(Action::Turn(snapped)) = rot_drag.action(rot.ring_point(0.45), false, true)
        else {
            panic!("expected turn action");
        };
        assert_eq!((snapped - 10.0).rem_euclid(15.0), 0.0);

        let scale = test_gizmo(Mode::Scale);
        let z_end = scale.arms[2].expect("Z arm").end;
        assert_eq!(scale.hit(z_end), Some(Handle::Axis(2)));
    }
}
