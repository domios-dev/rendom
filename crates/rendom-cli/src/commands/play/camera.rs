use rendom_core::math::{Vec3, add, dot, normalize, rotate_back, scale, sub};
use rendom_core::{Camera, Error, Failure, FilmTime, When};
use rendom_scene::{FrameState, Scene, WorldBox, camera_at, check_view_camera, state_at};
use serde_json::{Value, json};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Default)]
pub(super) struct Motion {
    pub axes: [f32; 3],
    pub look: [f32; 2],
    pub orbit: bool,
    pub boost: bool,
    pub wheel: f32,
    pub lens: f32,
}

#[derive(Clone)]
pub(super) struct FreeCamera {
    pub lens: Camera,
    velocity: Vec3,
    speed: f32,
    multiplier: f32,
    moved: Instant,
    speed_changed: Instant,
    flight: Option<Flight>,
    pivot: Option<Vec3>,
}

#[derive(Clone, Copy)]
struct Flight {
    start: Camera,
    end: Camera,
    began: Instant,
    duration: Duration,
}

pub(super) fn film_camera(scene: &Scene, time: &FilmTime, frame: u32) -> Result<Camera, Error> {
    camera_at(
        scene,
        &time.strikes,
        time.rate.frame_to_tick(i64::from(frame)),
    )
}

pub(super) fn frame_state(scene: &Scene, time: &FilmTime, frame: u32) -> Result<FrameState, Error> {
    state_at(
        scene,
        &time.strikes,
        time.rate.frame_to_tick(i64::from(frame)),
    )
}

fn length(axis: Vec3) -> f32 {
    dot(axis, axis).sqrt()
}

impl FreeCamera {
    pub fn new(lens: Camera, now: Instant) -> Self {
        Self {
            speed: (length(sub(lens.target, lens.pos)) * 0.32).clamp(0.08, 1000.0),
            lens,
            velocity: [0.0; 3],
            multiplier: 1.0,
            moved: now,
            speed_changed: now,
            flight: None,
            pivot: None,
        }
    }

    pub fn view(&self) -> Camera {
        Camera {
            aperture: 0.0,
            ..self.lens
        }
    }

    pub fn flying(&self, now: Instant) -> bool {
        self.flight.is_some() || now - self.moved < Duration::from_millis(200)
    }

    pub fn speed_feedback(&self, now: Instant) -> String {
        if self.flying(now) || now - self.speed_changed < Duration::from_millis(1500) {
            format!("{:.1}×  Wheel to change", self.multiplier)
        } else {
            format!("{:.1}×", self.multiplier)
        }
    }

    pub fn interrupt(&mut self) {
        self.flight = None;
    }

    pub fn goto(&mut self, camera: Camera, duration: Duration, now: Instant) -> Result<(), Error> {
        check_view_camera(&camera)?;
        if duration.is_zero() {
            self.lens = camera;
            self.flight = None;
        } else {
            self.flight = Some(Flight {
                start: self.lens,
                end: camera,
                began: now,
                duration,
            });
        }
        self.velocity = [0.0; 3];
        self.pivot = None;
        self.moved = now;
        Ok(())
    }

    pub fn look_at(&mut self, point: Vec3, now: Instant) -> Result<(), Error> {
        let lens = Camera {
            target: point,
            ..self.lens
        };
        check_view_camera(&lens)?;
        self.lens = lens;
        self.pivot = Some(point);
        self.moved = now;
        Ok(())
    }

    pub fn set_pivot(&mut self, point: Vec3) {
        self.pivot = Some(point);
    }

    pub fn tick(&mut self, input: Motion, elapsed: Duration, now: Instant) -> bool {
        let before = self.lens;
        if let Some(flight) = self.flight {
            let time = ((now - flight.began).as_secs_f32() / flight.duration.as_secs_f32())
                .clamp(0.0, 1.0);
            let weight = time * time * (3.0 - 2.0 * time);
            let lerp = |a: f32, b: f32| a + (b - a) * weight;
            let xyz = |a: Vec3, b: Vec3| std::array::from_fn(|i| lerp(a[i], b[i]));
            let perspective = Camera {
                pos: xyz(flight.start.pos, flight.end.pos),
                target: xyz(flight.start.target, flight.end.target),
                vfov: lerp(flight.start.vfov, flight.end.vfov),
                focus: lerp(flight.start.focus, flight.end.focus),
                aperture: lerp(flight.start.aperture, flight.end.aperture),
                shift: std::array::from_fn(|i| lerp(flight.start.shift[i], flight.end.shift[i])),
            };
            if check_view_camera(&perspective).is_ok() {
                self.lens = perspective;
            }
            if time >= 1.0 {
                self.lens = flight.end;
                self.flight = None;
            }
        }
        if input.wheel != 0.0 {
            self.multiplier = (self.multiplier * 1.2_f32.powf(input.wheel)).clamp(0.01, 100.0);
            self.speed_changed = now;
        }
        if input.lens != 0.0 {
            self.lens.vfov = (self.lens.vfov * 1.05_f32.powf(-input.lens)).clamp(5.0, 150.0);
        }
        if input.look != [0.0; 2] {
            let orbit = self.pivot.filter(|_| input.orbit);
            let aim = orbit.unwrap_or(self.lens.target);
            let way = sub(aim, self.lens.pos);
            let distance = length(way).max(0.02);
            let forward = normalize(way);
            let yaw = forward[1].atan2(forward[0]) - input.look[0] * 0.003;
            let pitch =
                (forward[2].clamp(-1.0, 1.0).asin() - input.look[1] * 0.003).clamp(-1.54, 1.54);
            let forward = [
                pitch.cos() * yaw.cos(),
                pitch.cos() * yaw.sin(),
                pitch.sin(),
            ];
            if let Some(pivot) = orbit {
                self.lens.pos = sub(pivot, scale(forward, distance));
                self.lens.target = pivot;
            } else {
                self.lens.target = add(self.lens.pos, scale(forward, distance));
            }
        }
        let [right, forward, _] = self.lens.axes();
        let [x, y, z] = input.axes;
        let mut direction = add(add(scale(right, x), scale(forward, y)), [0.0, 0.0, z]);
        if length(direction) > 1.0 {
            direction = normalize(direction);
        }
        let goal = scale(
            direction,
            self.speed * self.multiplier * if input.boost { 4.0 } else { 1.0 },
        );
        let dt = elapsed.as_secs_f32().min(0.05);
        let retain = (-dt / 0.041).exp();
        self.velocity = add(scale(self.velocity, retain), scale(goal, 1.0 - retain));
        if length(self.velocity) > self.speed * 0.002 {
            let from = scale(self.velocity, dt);
            self.lens.pos = add(self.lens.pos, from);
            self.lens.target = add(self.lens.target, from);
        } else if goal == [0.0; 3] {
            self.velocity = [0.0; 3];
        }
        if self.lens != before {
            self.moved = now;
            true
        } else {
            false
        }
    }
}

pub(super) fn named_box(state: &FrameState, name: &str) -> Result<WorldBox, Error> {
    state
        .objects
        .iter()
        .find(|object| object.name.as_str() == name)
        .ok_or_else(|| {
            Error::new(
                Failure::NotFound,
                "play.focus",
                format!("No object named {name}"),
                "use an object name from rendom scene show",
            )
        })?
        .space()
}

pub(super) fn frame_object(lens: Camera, b: WorldBox, aspect: f32) -> Camera {
    let [right, forward, up] = lens.axes();
    let mut extents = [0.0_f32; 3];
    for point in b.corners() {
        let way = sub(point, b.middle);
        for (extent, axis) in extents.iter_mut().zip([right, forward, up]) {
            *extent = extent.max(dot(way, axis).abs());
        }
    }
    let half = (lens.vfov.to_radians() * 0.5).tan();
    let distance = (extents[2].max(extents[0] / aspect) * 2.0 / half + extents[1]).max(0.1);
    Camera {
        pos: sub(b.middle, scale(forward, distance)),
        target: b.middle,
        focus: distance,
        shift: [0.0, 0.0],
        ..lens
    }
}

pub(super) fn hit(state: &FrameState, lens: Camera, direction: Vec3) -> Vec3 {
    let mut first = f32::INFINITY;
    for object in &state.objects {
        let Ok(b) = object.space() else {
            continue;
        };
        let o = rotate_back(b.turn, sub(lens.pos, b.middle));
        let d = rotate_back(b.turn, direction);
        let mut enter = 0.0_f32;
        let mut leave = first;
        for axis in 0..3 {
            let half = b.size[axis] * 0.5;
            if d[axis].abs() < 0.00001 {
                if o[axis].abs() > half {
                    leave = -1.0;
                }
                continue;
            }
            let a = (-half - o[axis]) / d[axis];
            let z = (half - o[axis]) / d[axis];
            enter = enter.max(a.min(z));
            leave = leave.min(a.max(z));
        }
        if enter > 0.04 && enter <= leave {
            first = enter;
        }
    }
    add(
        lens.pos,
        scale(direction, if first.is_finite() { first } else { 5.0 }),
    )
}

pub(super) fn image_rect(
    picture: [u32; 2],
    area: (usize, usize),
    viewport: rendom_gpu::Viewport,
) -> [f32; 4] {
    let [pw, ph] = picture.map(|v| v as f32);
    let [width, height] = [area.0 as f32, area.1 as f32];
    let (x, y, w, h) = match viewport {
        rendom_gpu::Viewport::Fit => {
            let scale = (width / pw).min(height / ph);
            let (w, h) = ((pw * scale).round(), (ph * scale).round());
            (
                ((width - w) / 2.0).floor(),
                ((height - h) / 2.0).floor(),
                w,
                h,
            )
        }
        rendom_gpu::Viewport::Pixels { pan } => {
            let offset = |available: f32, image: f32, pan: i32| {
                let spare = available - image;
                if spare < 0.0 {
                    (spare / 2.0 + pan as f32).clamp(spare, 0.0)
                } else {
                    (spare / 2.0).floor()
                }
            };
            (offset(width, pw, pan.0), offset(height, ph, pan.1), pw, ph)
        }
    };
    [x, y, w, h]
}

pub(super) fn box_on_screen(
    lens: Camera,
    bounds: WorldBox,
    picture: [u32; 2],
    area: (usize, usize),
    viewport: rendom_gpu::Viewport,
) -> Option<[i32; 4]> {
    let [x, y, w, h] = image_rect(picture, area, viewport);
    let [width, height] = [area.0 as f32, area.1 as f32];
    let mut first = [f32::INFINITY; 2];
    let mut last = [f32::NEG_INFINITY; 2];
    for point in bounds.corners() {
        let (screen, _) = lens.screen(point, picture[0] as f32 / picture[1] as f32)?;
        for axis in 0..2 {
            first[axis] = first[axis].min(screen[axis]);
            last[axis] = last[axis].max(screen[axis]);
        }
    }
    let left = (x + first[0] * w).max(0.0);
    let top = (y + first[1] * h).max(0.0);
    let right = (x + last[0] * w).min(width - 1.0);
    let bottom = (y + last[1] * h).min(height - 1.0);
    (left < right && top < bottom).then(|| [left, top, right, bottom].map(|v| v.round() as i32))
}

pub(super) fn key(lens: Camera, time: &FilmTime, frame: u32) -> Result<Value, Error> {
    let at = When::tick(time.rate.frame_to_tick(i64::from(frame)));
    serde_json::to_value(rendom_scene::CameraKey {
        at,
        ease: Default::default(),
        corner: false,
        camera: lens,
    })
    .map_err(|error| {
        Error::new(
            Failure::Engine,
            "play.camera_key",
            error.to_string(),
            "check the camera values",
        )
    })
}

pub(super) fn describe(lens: Camera, free: bool) -> Value {
    json!({ "mode": if free { "free" } else { "film" }, "pos": lens.pos,
        "target": lens.target, "vfov": lens.vfov, "focus": lens.focus,
        "shift": lens.shift, "aperture": lens.aperture })
}
