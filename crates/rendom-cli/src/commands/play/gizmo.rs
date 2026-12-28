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

const RING_STEPS: usize = 36;

#[derive(Clone)]
pub(super) struct Gizmo {
    pub centre: Point,
    arms: [Option<Arm>; 3],
    rings: [Option<[Point; RING_STEPS]>; 3],
    ring_signs: [f32; 3],
    pub mode: Mode,
    pub scale: f32,
    angles: [f32; 3],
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
    /// `angles` are `[pitch, roll, yaw]` in degrees (axes `[X, Y, Z]`).
    pub fn project(
        lens: Camera,
        bounds: WorldBox,
        rect: [f32; 4],
        aspect: f32,
        scale: f32,
        mode: Mode,
        angles: [f32; 3],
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
        let px_per_metre = {
            let mut sum = 0.0_f32;
            let mut count = 0_u32;
            for arm in arms.iter().flatten() {
                sum += arm.px_per_metre;
                count += 1;
            }
            if count > 0 {
                sum / count as f32
            } else {
                width / sample
            }
        };
        let world_r = (width / px_per_metre.max(1e-3)).max(1e-4);
        let plane_axes: [([f32; 3], [f32; 3]); 3] = [
            ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]), // X / pitch: YZ plane
            ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]), // Y / roll:  XZ plane
            ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]), // Z / yaw:   XY plane
        ];
        let rings = std::array::from_fn(|axis| {
            let (u3, v3) = plane_axes[axis];
            let mut pts = [[0.0; 2]; RING_STEPS];
            for (i, slot) in pts.iter_mut().enumerate() {
                let t = i as f32 * (std::f32::consts::TAU / RING_STEPS as f32);
                let (st, ct) = t.sin_cos();
                let world = [
                    bounds.middle[0] + world_r * (u3[0] * ct + v3[0] * st),
                    bounds.middle[1] + world_r * (u3[1] * ct + v3[1] * st),
                    bounds.middle[2] + world_r * (u3[2] * ct + v3[2] * st),
                ];
                let (screen, _) = lens.screen(world, aspect)?;
                *slot = to_pixels(screen);
            }
            Some(pts)
        });
        let to_cam = [
            lens.pos[0] - bounds.middle[0],
            lens.pos[1] - bounds.middle[1],
            lens.pos[2] - bounds.middle[2],
        ];
        let ring_signs = [0, 1, 2].map(|axis| if to_cam[axis] >= 0.0 { 1.0 } else { -1.0 });
        (centre[0] >= x && centre[0] < x + w && centre[1] >= y && centre[1] < y + h).then_some(
            Self {
                centre,
                arms,
                rings,
                ring_signs,
                mode,
                scale,
                angles,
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

    fn ring_point_on(&self, axis: usize, angle: f32) -> Point {
        if let Some(pts) = self.rings[axis] {
            let scaled = angle.rem_euclid(std::f32::consts::TAU) / std::f32::consts::TAU
                * RING_STEPS as f32;
            let i0 = (scaled.floor() as usize) % RING_STEPS;
            let i1 = (i0 + 1) % RING_STEPS;
            let f = scaled - scaled.floor();
            return plus(pts[i0], times(minus(pts[i1], pts[i0]), f));
        }
        let radius = self.scale * GIZMO_ARM;
        plus(self.centre, [radius * angle.cos(), radius * angle.sin()])
    }

    pub fn hit(&self, point: Point) -> Option<Handle> {
        if self.mode == Mode::Rotate {
            let catch = self.scale * GIZMO_AXIS_HIT * 0.5;
            let mut best: Option<(f32, usize)> = None;
            for axis in 0..3 {
                let Some(pts) = self.rings[axis] else {
                    continue;
                };
                let nearest = (0..RING_STEPS)
                    .map(|i| {
                        let a = pts[i];
                        let b = pts[(i + 1) % RING_STEPS];
                        let on = plus(a, times(minus(b, a), project_onto(point, a, b)));
                        distance(minus(point, on))
                    })
                    .fold(f32::INFINITY, f32::min);
                if nearest <= catch && best.is_none_or(|(d, _)| nearest < d) {
                    best = Some((nearest, axis));
                }
            }
            return best.map(|(_, axis)| Handle::Axis(axis));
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
        avoid: Option<[f32; 4]>,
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
        let label = |canvas: &mut Canvas, at: Point, axis_dir: Point, index: usize, active| {
            let text = ["X", "Y", "Z"][index];
            let size = HELP_LABEL * self.scale;
            let (w, h) = font.measure(text, size);
            let placed = place_label_avoiding(
                at,
                axis_dir,
                [w as f32, h as f32],
                avoid,
                4.0 * self.scale,
                self.scale,
                [
                    origin[0] + 1.0,
                    origin[1] + 1.0,
                    origin[0] + canvas.width() as f32 - 1.0,
                    origin[1] + canvas.height() as f32 - 1.0,
                ],
            );
            let [x, y] = minus(placed, origin);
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
            // Paint inactive rings first so an active 2px orange ring always reads cleanly on top.
            let mut order = [0usize, 1, 2];
            if let Some(Handle::Axis(active_axis)) = active
                && active_axis < 3
            {
                let mut rest = [0usize; 3];
                let mut k = 0;
                for axis in 0..3 {
                    if axis != active_axis {
                        rest[k] = axis;
                        k += 1;
                    }
                }
                rest[2] = active_axis;
                order = rest;
            }
            let label_angles = [
                std::f32::consts::FRAC_PI_4,
                3.0 * std::f32::consts::FRAC_PI_4,
                -std::f32::consts::FRAC_PI_4,
            ];
            for axis in order {
                if self.rings[axis].is_none() {
                    continue;
                }
                let held = active == Some(Handle::Axis(axis));
                if let Some((dash, gap)) = GIZMO_AXIS_PATTERN[axis].filter(|_| !held) {
                    let pitch = dash + gap;
                    let count = (std::f32::consts::TAU * GIZMO_ARM / pitch).ceil() as usize;
                    let step = std::f32::consts::TAU / count as f32;
                    for index in 0..count {
                        let at = index as f32 * step;
                        let end = at + step * dash / pitch;
                        segment(
                            canvas,
                            self.ring_point_on(axis, at),
                            self.ring_point_on(axis, end),
                            axis,
                            false,
                        );
                    }
                } else {
                    let count = RING_STEPS;
                    let step = std::f32::consts::TAU / count as f32;
                    for index in 0..count {
                        let at = index as f32 * step;
                        let end = (index + 1) as f32 * step;
                        segment(
                            canvas,
                            self.ring_point_on(axis, at),
                            self.ring_point_on(axis, end),
                            axis,
                            held,
                        );
                    }
                }
                let pt = self.ring_point_on(axis, label_angles[axis]);
                let dir = minus(pt, self.centre);
                let dlen = distance(dir).max(1.0);
                let out = times(dir, dlen.recip());
                label(
                    canvas,
                    plus(pt, times(out, self.scale * (GIZMO_END + 4.0))),
                    out,
                    axis,
                    held,
                );
            }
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
            label(canvas, at(GIZMO_ARM + GIZMO_END + 6.0), arm.unit, index, held);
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
            (Mode::Rotate, Handle::Axis(axis)) if axis < 3 => {
                let a = minus(self.start, self.gizmo.centre);
                let b = minus(end, self.gizmo.centre);
                let angle = (b[0] * a[1] - b[1] * a[0]).atan2(dot(a, b)).to_degrees()
                    * self.gizmo.ring_signs[axis];
                Some(Action::Turn {
                    degrees: f64::from(self.gizmo.angles[axis]) + round(gain * angle, 15.0),
                    axis,
                })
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

fn place_label_avoiding(
    anchor: Point,
    axis_dir: Point,
    glyph_size: [f32; 2],
    avoid: Option<[f32; 4]>,
    clearance: f32,
    scale: f32,
    canvas_bounds: [f32; 4],
) -> Point {
    let Some(excl) = avoid else {
        return anchor;
    };
    let hw = glyph_size[0] * 0.5 + 1.0;
    let hh = glyph_size[1] * 0.5 + 1.0;
    let overlaps = |c: Point| {
        c[0] + hw > excl[0] - clearance
            && c[0] - hw < excl[2] + clearance
            && c[1] + hh > excl[1] - clearance
            && c[1] - hh < excl[3] + clearance
    };
    if !overlaps(anchor) {
        return anchor;
    }
    let in_bounds = |c: Point| {
        c[0] - hw >= canvas_bounds[0]
            && c[0] + hw <= canvas_bounds[2]
            && c[1] - hh >= canvas_bounds[1]
            && c[1] + hh <= canvas_bounds[3]
    };
    let dir_len = distance(axis_dir).max(1e-4);
    let u = times(axis_dir, dir_len.recip());
    let perp = [-u[1], u[0]];
    // Candidate directions around the arrow tip: perpendicular flips first (cleanest visually),
    // then slightly back along the arm + perpendicular, then further out along the arm.
    let mut best: Option<(f32, Point)> = None;
    let dirs = [
        perp,
        [-perp[0], -perp[1]],
        [0.0, -1.0],
        [0.0, 1.0],
        minus(perp, times(u, 0.7)),
        minus([-perp[0], -perp[1]], times(u, 0.7)),
        plus(perp, times(u, 0.5)),
        plus([-perp[0], -perp[1]], times(u, 0.5)),
        u,
        [-u[0], -u[1]],
    ];
    for step_px in [10.0, 14.0, 18.0, 22.0, 26.0, 32.0, 38.0, 46.0] {
        let dist = step_px * scale;
        for d in dirs {
            let dl = distance(d).max(1e-4);
            let cand = plus(anchor, times(d, dist / dl));
            if !overlaps(cand) && in_bounds(cand) {
                let cost = distance(minus(cand, anchor));
                if best.is_none_or(|(bc, _)| cost < bc) {
                    best = Some((cost, cand));
                }
            }
        }
        if best.is_some() {
            break;
        }
    }
    best.map_or(anchor, |(_, pt)| pt)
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
            [5.0, -3.0, 10.0],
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
        let z_ring = rot.ring_point_on(2, -std::f32::consts::FRAC_PI_4);
        assert_eq!(rot.hit(z_ring), Some(Handle::Axis(2)));
        let rot_drag = Drag {
            gizmo: rot.clone(),
            handle: Handle::Axis(2),
            start: z_ring,
        };
        let Some(Action::Turn { degrees: snapped, axis: 2 }) =
            rot_drag.action(rot.ring_point_on(2, -std::f32::consts::FRAC_PI_4 + 0.45), false, true)
        else {
            panic!("expected Z turn action");
        };
        assert_eq!((snapped - 10.0).rem_euclid(15.0), 0.0);

        // X (pitch) and Y (roll) rings are also hittable and emit pitch/roll turn actions.
        let x_ring = rot.ring_point_on(0, std::f32::consts::FRAC_PI_4);
        assert_eq!(rot.hit(x_ring), Some(Handle::Axis(0)));
        let pitch_drag = Drag {
            gizmo: rot.clone(),
            handle: Handle::Axis(0),
            start: x_ring,
        };
        let Some(Action::Turn { degrees: pitch_deg, axis: 0 }) =
            pitch_drag.action(rot.ring_point_on(0, std::f32::consts::FRAC_PI_2), false, false)
        else {
            panic!("expected X pitch turn action");
        };
        assert!((pitch_deg - 5.0).abs() > 1.0);

        let y_ring = rot.ring_point_on(1, 3.0 * std::f32::consts::FRAC_PI_4);
        assert_eq!(rot.hit(y_ring), Some(Handle::Axis(1)));

        let scale = test_gizmo(Mode::Scale);
        let z_end = scale.arms[2].expect("Z arm").end;
        assert_eq!(scale.hit(z_end), Some(Handle::Axis(2)));
    }

    #[test]
    fn gizmo_label_avoids_selected_key_by_at_least_4_logical_px() {
        let scale = 1.5_f32;
        let anchor = [500.0, 300.0];
        let glyph = [10.0, 16.0];
        let excl = [492.0, 290.0, 520.0, 330.0];
        let clearance = 4.0 * scale;
        let placed = place_label_avoiding(
            anchor,
            [1.0, 0.0],
            glyph,
            Some(excl),
            clearance,
            scale,
            [400.0, 200.0, 600.0, 400.0],
        );
        let hw = glyph[0] * 0.5 + 1.0;
        let hh = glyph[1] * 0.5 + 1.0;
        let separated = placed[0] + hw <= excl[0] - clearance + 1e-3
            || placed[0] - hw >= excl[2] + clearance - 1e-3
            || placed[1] + hh <= excl[1] - clearance + 1e-3
            || placed[1] - hh >= excl[3] + clearance - 1e-3;
        assert!(separated, "placed={placed:?} still collided with excl={excl:?}");
    }
}
