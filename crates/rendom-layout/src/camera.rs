//! Camera by intent solver (`docs/AGENT_WORKFLOW.md`, section 5) and screen-space X placement.
//!
//! Solves distance, yaw and pitch analytically / by damped Newton-Raphson in `f64`, then verifies
//! every wish directly through [`rendom_core::Camera::screen`]. Never returns a best-effort answer
//! that misses any wish by more than [`MAX_WISH_ERROR`] (0.1 point).

use crate::spec::CameraIntent;
use rendom_core::{Camera, Error, Failure};
use rendom_scene::WorldBox;
use serde::{Deserialize, Serialize};

/// Maximum allowed deviation in screen points for any solved camera wish.
pub const MAX_WISH_ERROR: f64 = 0.1;

/// Screen-space bounding box in points (x: 0 left to 100 right, y: 0 top to 100 bottom).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScreenBox {
    /// Leftmost projected X in points.
    pub x0: f64,
    /// Topmost projected Y in points.
    pub y0: f64,
    /// Rightmost projected X in points.
    pub x1: f64,
    /// Bottommost projected Y in points.
    pub y1: f64,
}

impl ScreenBox {
    /// Width in points.
    pub fn width(self) -> f64 {
        self.x1 - self.x0
    }

    /// Height in points.
    pub fn height(self) -> f64 {
        self.y1 - self.y0
    }

    /// Horizontal midpoint in points.
    pub fn mid_x(self) -> f64 {
        0.5 * (self.x0 + self.x1)
    }

    /// Vertical midpoint in points.
    pub fn mid_y(self) -> f64 {
        0.5 * (self.y0 + self.y1)
    }

    /// `[x0, y0, x1, y1]` rounded to 1 decimal place for summaries.
    pub fn to_array(self) -> [f64; 4] {
        [self.x0, self.y0, self.x1, self.y1]
    }
}

/// Asked vs got for a single camera wish.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WishResult {
    /// Wish name, e.g. `"castle.height"`, `"castle.x"`, `"horizon_y"`.
    pub what: String,
    /// Requested value in points.
    pub asked: f64,
    /// Achieved value in points.
    pub got: f64,
    /// Signed difference `got - asked` in points.
    pub missing: f64,
}

/// Output of solving a camera (matching `rendom camera solve`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraSolveReport {
    /// Solved camera position `[x, y, z]`.
    pub pos: [f32; 3],
    /// Solved camera target `[x, y, z]`.
    pub target: [f32; 3],
    /// Vertical field of view in degrees.
    pub vfov: f32,
    /// Lens shift `[sideways, up]` in shares of the picture height.
    #[serde(default)]
    pub shift: [f32; 2],
    /// Asked and achieved value for each wish.
    pub wishes: Vec<WishResult>,
}

/// Projects a list of world boxes through a `rendom_core::Camera` (`f32`), returning screen box in
/// points (0..100). Returns `None` if any corner lies beside or behind the camera (`depth <= 0`).
pub fn project_boxes_camera(boxes: &[WorldBox], camera: &Camera, aspect: f32) -> Option<ScreenBox> {
    if boxes.is_empty() {
        return None;
    }
    let mut x0 = f64::INFINITY;
    let mut y0 = f64::INFINITY;
    let mut x1 = f64::NEG_INFINITY;
    let mut y1 = f64::NEG_INFINITY;
    for b in boxes {
        for corner in b.corners() {
            let ([sx, sy], _depth) = camera.screen(corner, aspect)?;
            let px = f64::from(sx) * 100.0;
            let py = f64::from(sy) * 100.0;
            x0 = x0.min(px);
            y0 = y0.min(py);
            x1 = x1.max(px);
            y1 = y1.max(py);
        }
    }
    Some(ScreenBox { x0, y0, x1, y1 })
}

/// Horizon Y in screen points (0 top to 100 bottom) for a `rendom_core::Camera`, including
/// vertical lens shift `camera.shift[1]`.
pub fn horizon_y_camera(camera: &Camera) -> f64 {
    let [_right, forward, up] = camera.axes();
    let fx = f64::from(forward[0]);
    let fy = f64::from(forward[1]);
    let len = fx.hypot(fy);
    if len <= 1e-12 {
        return f64::NAN;
    }
    let flat = [fx / len, fy / len, 0.0];
    let depth = flat[0] * f64::from(forward[0]) + flat[1] * f64::from(forward[1]);
    let up_dot = flat[0] * f64::from(up[0]) + flat[1] * f64::from(up[1]);
    let half = (f64::from(camera.vfov).to_radians() * 0.5).tan() * depth;
    50.0 - 50.0 * up_dot / half + 100.0 * f64::from(camera.shift[1])
}

/// Exact `f64` camera basis and projection, matching `rendom_core::Camera::screen`.
#[derive(Debug, Clone, Copy)]
struct Cam64 {
    pos: [f64; 3],
    target: [f64; 3],
    vfov: f64,
    shift: [f64; 2],
    right: [f64; 3],
    forward: [f64; 3],
    up: [f64; 3],
    half_h: f64,
}

impl Cam64 {
    #[allow(clippy::too_many_arguments)]
    fn from_params(
        mid: [f64; 3],
        eye_z: f64,
        az: f64,
        d: f64,
        yaw: f64,
        pit: f64,
        vfov: f64,
        shift: [f64; 2],
    ) -> Self {
        let pos = [mid[0] + d * az.sin(), mid[1] - d * az.cos(), eye_z];
        let h = yaw - az;
        let cp = pit.cos();
        let forward = [h.sin() * cp, h.cos() * cp, pit.sin()];
        let target = [
            pos[0] + 10.0 * forward[0],
            pos[1] + 10.0 * forward[1],
            pos[2] + 10.0 * forward[2],
        ];
        // right = normalize(cross(forward, [0, 0, 1])) = [cos(h), -sin(h), 0]
        let right = [h.cos(), -h.sin(), 0.0];
        let up = [
            right[1] * forward[2] - right[2] * forward[1],
            right[2] * forward[0] - right[0] * forward[2],
            right[0] * forward[1] - right[1] * forward[0],
        ];
        let half_h = (vfov.to_radians() * 0.5).tan();
        Self {
            pos,
            target,
            vfov,
            shift,
            right,
            forward,
            up,
            half_h,
        }
    }

    fn project_corners(&self, corners: &[[f64; 3]], aspect: f64) -> Option<ScreenBox> {
        let mut x0 = f64::INFINITY;
        let mut y0 = f64::INFINITY;
        let mut x1 = f64::NEG_INFINITY;
        let mut y1 = f64::NEG_INFINITY;
        for c in corners {
            let wx = c[0] - self.pos[0];
            let wy = c[1] - self.pos[1];
            let wz = c[2] - self.pos[2];
            let depth = wx * self.forward[0] + wy * self.forward[1] + wz * self.forward[2];
            if depth <= 1e-6 {
                return None;
            }
            let half = self.half_h * depth;
            let rx = wx * self.right[0] + wy * self.right[1] + wz * self.right[2];
            let ry = wx * self.up[0] + wy * self.up[1] + wz * self.up[2];
            let px = 50.0 + 50.0 * rx / (half * aspect) - 100.0 * self.shift[0] / aspect;
            let py = 50.0 - 50.0 * ry / half + 100.0 * self.shift[1];
            x0 = x0.min(px);
            y0 = y0.min(py);
            x1 = x1.max(px);
            y1 = y1.max(py);
        }
        Some(ScreenBox { x0, y0, x1, y1 })
    }

    fn to_camera(self, focus: Option<f32>, aperture: f32) -> Camera {
        Camera {
            pos: [self.pos[0] as f32, self.pos[1] as f32, self.pos[2] as f32],
            target: [
                self.target[0] as f32,
                self.target[1] as f32,
                self.target[2] as f32,
            ],
            vfov: self.vfov as f32,
            focus: focus.unwrap_or(1.0),
            aperture,
            shift: [self.shift[0] as f32, self.shift[1] as f32],
        }
    }
}

/// Collects all world corners in `f64` and returns `(corners, lo, hi)`.
fn corners_and_bounds(boxes: &[WorldBox]) -> (Vec<[f64; 3]>, [f64; 3], [f64; 3]) {
    let mut all = Vec::with_capacity(boxes.len() * 8);
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for b in boxes {
        for c in b.corners() {
            let p = [f64::from(c[0]), f64::from(c[1]), f64::from(c[2])];
            for i in 0..3 {
                lo[i] = lo[i].min(p[i]);
                hi[i] = hi[i].max(p[i]);
            }
            all.push(p);
        }
    }
    (all, lo, hi)
}

/// Attempts to solve `(d, yaw, pit)` for a given `vfov`.
/// Returns `Ok(Cam64)` if every wish is within `1e-5` points, or `Err(Option<Cam64>)` with the
/// closest valid camera found (for diagnostics).
fn try_solve_with_vfov(
    corners: &[[f64; 3]],
    lo: [f64; 3],
    hi: [f64; 3],
    intent: &CameraIntent,
    vfov: f64,
    aspect: f64,
) -> Result<Cam64, Option<Box<Cam64>>> {
    if intent.height <= 0.0
        || intent.height > 100.0
        || !vfov.is_finite()
        || vfov <= 0.0
        || vfov >= 180.0
        || !intent.shift.iter().all(|v| v.is_finite())
    {
        return Err(None);
    }
    let shift = [f64::from(intent.shift[0]), f64::from(intent.shift[1])];
    let mid = [
        0.5 * (lo[0] + hi[0]),
        0.5 * (lo[1] + hi[1]),
        0.5 * (lo[2] + hi[2]),
    ];
    let az = intent.round.to_radians();
    let half_h = (vfov.to_radians() * 0.5).tan();

    // Closed-form pitch from horizon_y, accounting for vertical lens shift[1]:
    // horizon_y = 50 + 50 * tan(pit) / tan(vfov/2) + 100 * shift[1]
    let tan_pit = ((intent.horizon_y - 50.0 - 100.0 * shift[1]) / 50.0) * half_h;
    let pit = tan_pit.atan();
    if pit.abs() >= std::f64::consts::FRAC_PI_2 - 1e-4 {
        return Err(None);
    }

    let subject_h = (hi[2] - lo[2]).max(1e-4);
    let subject_r = 0.5 * ((hi[0] - lo[0]).hypot(hi[1] - lo[1]));
    let d0 = (subject_h / (intent.height / 100.0) / (2.0 * half_h)).max(subject_r + 1.0);
    // Initial yaw estimate, accounting for horizontal lens shift[0]:
    let yaw0 = -(((intent.x - 50.0 + 100.0 * shift[0] / aspect) / 50.0) * half_h * aspect).atan();

    let eval_2d = |d: f64, yaw: f64| -> Option<(Cam64, [f64; 2])> {
        if d <= 1e-4 || !d.is_finite() || !yaw.is_finite() || yaw.abs() > 1.55 {
            return None;
        }
        let cam = Cam64::from_params(mid, intent.eye_z, az, d, yaw, pit, vfov, shift);
        let sb = cam.project_corners(corners, aspect)?;
        Some((cam, [sb.height() - intent.height, sb.mid_x() - intent.x]))
    };

    let mut best: Option<(f64, Cam64)> = None;
    let mut record = |cam: Cam64, e: [f64; 2]| {
        let err = e[0].abs().max(e[1].abs());
        if best.as_ref().is_none_or(|(b, _)| err < *b) {
            best = Some((err, cam));
        }
    };

    // Try primary starting point and a few safe fallback distances if the initial guess clips.
    let starts = [
        (d0, yaw0),
        (d0, 0.0),
        ((d0 * 2.0).max(subject_r * 3.0 + 5.0), yaw0),
        ((d0 * 0.5).max(subject_r + 0.5), yaw0),
    ];

    for (mut d, mut yaw) in starts {
        // Ensure starting point keeps all corners in front of the camera.
        let mut valid_start = eval_2d(d, yaw);
        if valid_start.is_none() {
            let mut try_d = d.max(subject_r + 1.0);
            for _ in 0..12 {
                if let Some(res) = eval_2d(try_d, 0.0) {
                    d = try_d;
                    yaw = 0.0;
                    valid_start = Some(res);
                    break;
                }
                try_d *= 2.0;
            }
        }
        let Some((cam0, mut e)) = valid_start else {
            continue;
        };
        record(cam0, e);

        for _ in 0..50 {
            let max_e = e[0].abs().max(e[1].abs());
            if max_e < 1e-6 {
                let cam = Cam64::from_params(mid, intent.eye_z, az, d, yaw, pit, vfov, shift);
                return Ok(cam);
            }

            let dd = (d * 1e-5).max(1e-5);
            let dy = 1e-5;
            let Some((_, ed)) = eval_2d(d + dd, yaw) else {
                break;
            };
            let Some((_, ey)) = eval_2d(d, yaw + dy) else {
                break;
            };

            let j00 = (ed[0] - e[0]) / dd;
            let j10 = (ed[1] - e[1]) / dd;
            let j01 = (ey[0] - e[0]) / dy;
            let j11 = (ey[1] - e[1]) / dy;
            let det = j00 * j11 - j01 * j10;
            if !det.is_finite() || det.abs() < 1e-14 {
                break;
            }

            let step_d = -(j11 * e[0] - j01 * e[1]) / det;
            let step_y = -(-j10 * e[0] + j00 * e[1]) / det;

            // Backtracking line search to guarantee progress and stay in front of subject.
            let norm2 = e[0] * e[0] + e[1] * e[1];
            let mut alpha = 1.0;
            let mut accepted = false;
            for _ in 0..14 {
                let nd = d + alpha * step_d;
                let ny = yaw + alpha * step_y;
                if let Some((ncam, ne)) = eval_2d(nd, ny) {
                    let nnorm2 = ne[0] * ne[0] + ne[1] * ne[1];
                    record(ncam, ne);
                    if nnorm2 < norm2 || ne[0].abs().max(ne[1].abs()) < 1e-6 {
                        d = nd;
                        yaw = ny;
                        e = ne;
                        accepted = true;
                        break;
                    }
                }
                alpha *= 0.5;
            }
            if !accepted {
                break;
            }
        }
        if e[0].abs().max(e[1].abs()) < 1e-5 {
            return Ok(Cam64::from_params(
                mid,
                intent.eye_z,
                az,
                d,
                yaw,
                pit,
                vfov,
                shift,
            ));
        }
    }

    Err(best.map(|(_, c)| Box::new(c)))
}

/// Builds the wish report evaluated against the actual `rendom_core::Camera`.
fn evaluate_wishes(
    intent: &CameraIntent,
    boxes: &[WorldBox],
    camera: &Camera,
    aspect: f32,
) -> Option<Vec<WishResult>> {
    let sb = project_boxes_camera(boxes, camera, aspect)?;
    let hz = horizon_y_camera(camera);
    let sub = intent.subject.as_str();
    let got_h = sb.height();
    let got_x = sb.mid_x();
    Some(vec![
        WishResult {
            what: format!("{sub}.height"),
            asked: intent.height,
            got: got_h,
            missing: got_h - intent.height,
        },
        WishResult {
            what: format!("{sub}.x"),
            asked: intent.x,
            got: got_x,
            missing: got_x - intent.x,
        },
        WishResult {
            what: "horizon_y".to_owned(),
            asked: intent.horizon_y,
            got: hz,
            missing: hz - intent.horizon_y,
        },
    ])
}

/// Solves a camera from [`CameraIntent`] for the subject's world boxes.
///
/// Always evaluates the resulting `rendom_core::Camera` and refuses with `camera.no_answer` if
/// any wish is missed by more than [`MAX_WISH_ERROR`] (0.1 point).
pub fn solve_camera_intent(
    intent: &CameraIntent,
    boxes: &[WorldBox],
    aspect: f64,
) -> Result<(Camera, CameraSolveReport), Error> {
    if boxes.is_empty() {
        return Err(Error::new(
            Failure::Refused,
            "camera.no_answer",
            format!("subject \"{}\" has no boxes", intent.subject),
            "name a non-empty object or group in camera.want",
        ));
    }

    let (corners, lo, hi) = corners_and_bounds(boxes);

    match try_solve_with_vfov(&corners, lo, hi, intent, intent.vfov, aspect) {
        Ok(cam64) => {
            let camera = cam64.to_camera(intent.focus, intent.aperture);
            if let Some(sb) = project_boxes_camera(boxes, &camera, aspect as f32)
                && let Some(wishes) = evaluate_wishes(intent, boxes, &camera, aspect as f32)
            {
                let in_vertical_frame = sb.y0 >= -MAX_WISH_ERROR && sb.y1 <= 100.0 + MAX_WISH_ERROR;
                let touches_horizontal = sb.x1 > 0.0 && sb.x0 < 100.0;
                let all_ok = in_vertical_frame
                    && touches_horizontal
                    && wishes.iter().all(|w| {
                        w.got.is_finite()
                            && w.missing.is_finite()
                            && w.missing.abs() <= MAX_WISH_ERROR
                    });
                if all_ok {
                    let report = CameraSolveReport {
                        pos: camera.pos,
                        target: camera.target,
                        vfov: camera.vfov,
                        shift: camera.shift,
                        wishes,
                    };
                    return Ok((camera, report));
                }
                return Err(build_no_answer_error(
                    intent,
                    &corners,
                    lo,
                    hi,
                    aspect,
                    Some(wishes),
                    Some(sb),
                ));
            }
            Err(build_no_answer_error(
                intent, &corners, lo, hi, aspect, None, None,
            ))
        }
        Err(best_cam) => {
            let mut sb_out = None;
            let wishes = best_cam.and_then(|c| {
                let cam = c.to_camera(intent.focus, intent.aperture);
                sb_out = project_boxes_camera(boxes, &cam, aspect as f32);
                evaluate_wishes(intent, boxes, &cam, aspect as f32)
            });
            Err(build_no_answer_error(
                intent, &corners, lo, hi, aspect, wishes, sb_out,
            ))
        }
    }
}

fn build_no_answer_error(
    intent: &CameraIntent,
    corners: &[[f64; 3]],
    lo: [f64; 3],
    hi: [f64; 3],
    aspect: f64,
    wishes: Option<Vec<WishResult>>,
    screen_box: Option<ScreenBox>,
) -> Error {
    let sub = intent.subject.as_str();
    let detail = if let Some(ref ws) = wishes {
        let base = ws
            .iter()
            .map(|w| {
                format!(
                    "{}: asked {:.1}, got {:.1}, missing {:+.1}",
                    w.what, w.asked, w.got, w.missing
                )
            })
            .collect::<Vec<_>>()
            .join("; ");
        if let Some(sb) = screen_box
            && (sb.y0 < -MAX_WISH_ERROR
                || sb.y1 > 100.0 + MAX_WISH_ERROR
                || sb.x1 <= 0.0
                || sb.x0 >= 100.0)
        {
            format!(
                "{base}; subject falls outside frame [{:.1}, {:.1}, {:.1}, {:.1}]",
                sb.x0, sb.y0, sb.x1, sb.y1
            )
        } else {
            base
        }
    } else {
        format!(
            "{sub}.height: asked {:.1} (unreachable), {sub}.x: asked {:.1}, horizon_y: asked {:.1}",
            intent.height, intent.x, intent.horizon_y
        )
    };

    // Determine which wish costs most.
    let hardest = if let Some(sb) = screen_box
        && (sb.y0 < -MAX_WISH_ERROR || sb.y1 > 100.0 + MAX_WISH_ERROR)
    {
        "horizon_y".to_owned()
    } else if let Some(sb) = screen_box
        && (sb.x1 <= 0.0 || sb.x0 >= 100.0)
    {
        format!("{sub}.x")
    } else if let Some(ref ws) = wishes {
        ws.iter()
            .max_by(|a, b| a.missing.abs().total_cmp(&b.missing.abs()))
            .map(|w| w.what.clone())
            .unwrap_or_else(|| format!("{sub}.height"))
    } else if intent.height <= 0.0 || intent.height >= 100.0 {
        format!("{sub}.height")
    } else if intent.horizon_y <= 0.0 || intent.horizon_y >= 100.0 {
        "horizon_y".to_owned()
    } else {
        format!("{sub}.x")
    };

    // Check if raising vfov solves the wishes cleanly inside the frame.
    let suggested_vfov = [
        intent.vfov + 8.0,
        intent.vfov + 15.0,
        intent.vfov + 30.0,
        60.0,
        90.0,
    ]
    .into_iter()
    .filter(|&v| v > intent.vfov && v < 150.0)
    .find(|&v| {
        try_solve_with_vfov(corners, lo, hi, intent, v, aspect).is_ok_and(|c| {
            c.project_corners(corners, aspect).is_some_and(|sb| {
                sb.y0 >= -MAX_WISH_ERROR
                    && sb.y1 <= 100.0 + MAX_WISH_ERROR
                    && sb.x1 > 0.0
                    && sb.x0 < 100.0
            })
        })
    });

    let next = match suggested_vfov {
        Some(v) => format!(
            "raise vfov to {:.0}, or remove the key {hardest} from want",
            v.ceil()
        ),
        None => {
            format!("lower {sub}.height, remove the key {hardest} from want, or take another eye_z")
        }
    };

    Error::new(
        Failure::Refused,
        "camera.no_answer",
        format!("camera wishes not reached ({detail}); {hardest} costs most"),
        next,
    )
}

/// Does the camera find its place, with nothing of the thing beyond any edge of the picture?
fn holds(intent: &CameraIntent, boxes: &[WorldBox], aspect: f64) -> bool {
    let Ok((camera, _)) = solve_camera_intent(intent, boxes, aspect) else {
        return false;
    };
    project_boxes_camera(boxes, &camera, aspect as f32).is_some_and(|screen| {
        [screen.x0, screen.y0, 100.0 - screen.x1, 100.0 - screen.y1]
            .iter()
            .all(|room| *room >= 0.0)
    })
}

/// The largest height in the picture, in tenths of a point, from `low` up to `high`, at which all wishes are met and
/// the whole thing is seen. Each answer was solved. `None`: not even `low` holds.
pub fn largest_height(
    intent: &CameraIntent,
    boxes: &[WorldBox],
    aspect: f64,
    low: f64,
    high: f64,
) -> Option<f64> {
    let tenths = |height: f64| (height * 10.0).round() as i64;
    let good = |tenths: i64| {
        let intent = CameraIntent {
            height: tenths as f64 / 10.0,
            ..intent.clone()
        };
        holds(&intent, boxes, aspect)
    };
    let (mut low, mut high) = (tenths(low), tenths(high.min(100.0)));
    if good(high) {
        return Some(high as f64 / 10.0);
    }
    if !good(low) {
        return None;
    }
    while high - low > 1 {
        let middle = (low + high) / 2;
        if good(middle) {
            low = middle
        } else {
            high = middle
        }
    }
    Some(low as f64 / 10.0)
}

/// Commands that make the wishes possible, best first, instead of the general advice in `error`. Each one alone was
/// solved. `path` leads to the camera: `windows.camera.0`.
pub(crate) fn with_ways_out(
    mut error: Error,
    path: &str,
    intent: &CameraIntent,
    boxes: &[WorldBox],
    aspect: f64,
) -> Error {
    if boxes.is_empty() {
        return error;
    }
    let mut ways = Vec::new();
    if let Some(height) = largest_height(intent, boxes, aspect, 1.0, intent.height) {
        ways.push(format!(
            "rendom scene set {path}.want.{}.height {height} --dry-run is the largest that holds",
            intent.subject
        ));
    }
    let free = CameraIntent {
        horizon_y: 45.0,
        ..intent.clone()
    };
    if intent.horizon_explicit && holds(&free, boxes, aspect) {
        ways.push(format!(
            "rendom scene set {path}.want.horizon_y null --dry-run removes the key horizon_y"
        ));
    }
    let wider = [8.0, 15.0, 30.0].map(|more| (intent.vfov + more).ceil());
    let wider = wider.into_iter().filter(|vfov| *vfov < 100.0);
    if let Some(vfov) = wider.into_iter().find(|vfov| {
        holds(
            &CameraIntent {
                vfov: *vfov,
                ..intent.clone()
            },
            boxes,
            aspect,
        )
    }) {
        ways.push(format!(
            "rendom scene set {path}.vfov {vfov} --dry-run sees more"
        ));
    }
    if !ways.is_empty() {
        error.next = ways.join("; or: ");
    }
    error
}

/// Solves world X for an object with known `y`, `z`, `size`, `yaw` so that its projected screen box
/// horizontal midpoint equals `target_screen_x` (in points 0..100) under `camera`.
#[allow(clippy::too_many_arguments)]
pub fn solve_screen_x(
    name: &str,
    y: f64,
    z: f64,
    size: [f64; 3],
    yaw_deg: f32,
    target_screen_x: f64,
    camera: &Camera,
    aspect: f64,
) -> Result<f64, Error> {
    if !target_screen_x.is_finite() {
        return Err(Error::new(
            Failure::Refused,
            "camera.no_answer",
            format!("{name}: screen.x is not a finite number"),
            format!("give a finite number for {name}.screen.x"),
        ));
    }

    let [r, f, _u] = camera.axes();
    let half_h = (f64::from(camera.vfov).to_radians() * 0.5).tan();
    let u = ((target_screen_x - 50.0) / 50.0) * half_h * aspect
        + 2.0 * f64::from(camera.shift[0]) * half_h;
    // Solve dot([x, y, z] - cam.pos, right - u * forward) = 0 for x.
    let n = [
        f64::from(r[0]) - u * f64::from(f[0]),
        f64::from(r[1]) - u * f64::from(f[1]),
        f64::from(r[2]) - u * f64::from(f[2]),
    ];
    if n[0].abs() < 1e-9 {
        return Err(Error::new(
            Failure::Refused,
            "camera.no_answer",
            format!("{name}: screen.x = {target_screen_x:.1} has no solution along world X"),
            format!("give {name} a plain X placement or turn the camera"),
        ));
    }
    let x_est = (f64::from(camera.pos[0]) * n[0]
        + (f64::from(camera.pos[1]) - y) * n[1]
        + (f64::from(camera.pos[2]) - z) * n[2])
        / n[0];

    let turn = rendom_core::math::turn_around([0.0, 0.0, 1.0], yaw_deg.to_radians());
    let size_f32 = [size[0] as f32, size[1] as f32, size[2] as f32];
    let aspect_f32 = aspect as f32;

    let eval = |x: f64| -> Option<f64> {
        let wb = WorldBox {
            middle: [x as f32, y as f32, z as f32],
            turn,
            size: size_f32,
        };
        project_boxes_camera(&[wb], camera, aspect_f32).map(|sb| sb.mid_x() - target_screen_x)
    };

    let Some(e0) = eval(x_est) else {
        return Err(Error::new(
            Failure::Refused,
            "camera.no_answer",
            format!("{name}: screen.x = {target_screen_x:.1} places {name} behind the camera"),
            format!("adjust {name}.screen.x or move {name} in front of the camera"),
        ));
    };

    // Secant / damped Newton refinement around the exact closed-form centre estimate.
    let mut x = x_est;
    let mut e = e0;
    let mut dx = (size[0].hypot(size[1]) * 0.25).max(1e-3);
    for _ in 0..40 {
        if e.abs() < 1e-5 {
            break;
        }
        let Some(e1) = eval(x + dx) else {
            dx *= 0.5;
            continue;
        };
        let slope = (e1 - e) / dx;
        if !slope.is_finite() || slope.abs() < 1e-12 {
            break;
        }
        let step = -e / slope;
        let mut alpha = 1.0;
        let mut moved = false;
        for _ in 0..10 {
            let nx = x + alpha * step;
            if let Some(ne) = eval(nx)
                && ne.abs() < e.abs()
            {
                x = nx;
                e = ne;
                moved = true;
                break;
            }
            alpha *= 0.5;
        }
        if !moved {
            break;
        }
        dx = (step.abs() * 0.1).clamp(1e-5, 0.1);
    }

    if e.abs() > MAX_WISH_ERROR {
        return Err(Error::new(
            Failure::Refused,
            "camera.no_answer",
            format!(
                "{name}: screen.x = {target_screen_x:.1} missed by {:+.2} points",
                e
            ),
            format!("adjust {name}.screen.x or give {name} a plain X placement"),
        ));
    }
    Ok(x)
}
