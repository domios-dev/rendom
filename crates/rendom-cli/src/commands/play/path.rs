use super::style::look::*;
use rendom_core::{Camera, FilmTime, Tick};
use rendom_scene::{Ease, Object, Scene, Shot, ShotPath, camera_at, authored_key_at};
use rendom_sheet::{canvas::Canvas, font::Typeface};

type Point = [f32; 2];

#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum KeyPart {
    #[default]
    Pos,
    Target,
}

#[derive(Clone, Debug)]
pub(super) struct PathKey {
    pub index: usize,
    pub frame: u32,
    pub pos: [f32; 3],
    pub target: [f32; 3],
    pub vfov: f32,
    pub corner: bool,
    pub ease: Ease,
    pub screen_pos: Option<Point>,
    pub screen_target: Option<Point>,
}

#[derive(Clone)]
pub(super) struct CameraPath {
    pub spline: bool,
    pub keys: Vec<PathKey>,
    /// Projected polylines of the scene-space camera trajectory (broken when a segment goes behind the viewer).
    pub segments: Vec<(Point, Point)>,
    pub bounds: Option<[i32; 4]>,
    pub scale: f32,
    pub aspect: f32,
}

/// Convert vertical FOV in degrees to 35mm full-frame focal length in millimetres.
pub(super) fn focal_mm(vfov_deg: f32, aspect: f32) -> f32 {
    let sensor_h = if aspect >= 1.0 { 24.0 } else { 36.0 };
    let half_tan = (vfov_deg.clamp(1.0, 179.0).to_radians() * 0.5).tan();
    (sensor_h * 0.5 / half_tan.max(1e-4)).clamp(4.0, 600.0)
}

/// Convert 35mm focal length in millimetres back to vertical FOV in degrees.
pub(super) fn vfov_from_mm(mm: f32, aspect: f32) -> f32 {
    let sensor_h = if aspect >= 1.0 { 24.0 } else { 36.0 };
    let half = (sensor_h * 0.5 / mm.clamp(8.0, 400.0)).atan();
    (2.0 * half.to_degrees()).clamp(5.0, 150.0)
}

fn active_shot<'a>(scene: &'a Scene, shot_name: &str) -> Option<&'a Shot> {
    scene
        .shots
        .iter()
        .find(|shot| shot.name.as_str() == shot_name)
        .or_else(|| scene.shots.first())
}

impl CameraPath {
    pub fn project(
        scene: &Scene,
        time: &FilmTime,
        shot_name: &str,
        viewer: Camera,
        rect: [f32; 4],
        aspect: f32,
        scale: f32,
    ) -> Option<Self> {
        let shot = active_shot(scene, shot_name)?;
        if shot.camera.is_empty() {
            return None;
        }
        let [rx, ry, rw, rh] = rect;
        let to_pixels = |[u, v]: Point| [rx + u * rw, ry + v * rh];
        let project_pt = |world: [f32; 3]| -> Option<Point> {
            let (uv, depth) = viewer.screen(world, aspect)?;
            if depth <= 0.05 {
                return None;
            }
            let px = to_pixels(uv);
            (px[0] >= rx - 200.0
                && px[0] <= rx + rw + 200.0
                && px[1] >= ry - 200.0
                && px[1] <= ry + rh + 200.0)
                .then_some(px)
        };

        let mut keys = Vec::with_capacity(shot.camera.len());
        let mut key_ticks = Vec::with_capacity(shot.camera.len());
        for (index, key) in shot.camera.iter().enumerate() {
            let tick = key.at.resolve(&time.strikes).unwrap_or(Tick(0));
            let frame = time.rate.tick_to_frame(tick).max(0) as u32;
            key_ticks.push(tick);
            keys.push(PathKey {
                index,
                frame,
                pos: key.camera.pos,
                target: key.camera.target,
                vfov: key.camera.vfov,
                corner: key.corner,
                ease: key.ease,
                screen_pos: project_pt(key.camera.pos),
                screen_target: project_pt(key.camera.target),
            });
        }

        let mut segments = Vec::new();
        if shot.camera.len() >= 2 {
            let t0 = shot
                .from
                .resolve(&time.strikes)
                .ok()
                .unwrap_or_else(|| *key_ticks.first().unwrap_or(&Tick(0)));
            let t1 = shot
                .to
                .resolve(&time.strikes)
                .ok()
                .unwrap_or_else(|| *key_ticks.last().unwrap_or(&t0));
            let first = t0.0.min(key_ticks.iter().map(|t| t.0).min().unwrap_or(t0.0));
            let last = t1.0.max(key_ticks.iter().map(|t| t.0).max().unwrap_or(t1.0));
            let steps = (24 * shot.camera.len().saturating_sub(1).max(1)).clamp(96, 192);
            let mut prev: Option<Point> = None;
            for step in 0..=steps {
                let tick = Tick(first + ((last - first) * step as i64) / steps as i64);
                let pt = camera_at(scene, &time.strikes, tick)
                    .ok()
                    .and_then(|cam| project_pt(cam.pos));
                if let (Some(a), Some(b)) = (prev, pt) {
                    segments.push((a, b));
                }
                prev = pt;
            }
        }

        let pad = (40.0 * scale).ceil() as i32;
        let mut lo = [i32::MAX, i32::MAX];
        let mut hi = [i32::MIN, i32::MIN];
        let mut include = |p: Point| {
            lo[0] = lo[0].min(p[0].floor() as i32);
            lo[1] = lo[1].min(p[1].floor() as i32);
            hi[0] = hi[0].max(p[0].ceil() as i32);
            hi[1] = hi[1].max(p[1].ceil() as i32);
        };
        for &(a, b) in &segments {
            include(a);
            include(b);
        }
        for key in &keys {
            if let Some(p) = key.screen_pos {
                include(p);
            }
            if let Some(t) = key.screen_target {
                include(t);
            }
        }
        let bounds = (lo[0] <= hi[0] && lo[1] <= hi[1]).then(|| {
            let x0 = (lo[0] - pad).max(rx.floor() as i32).max(0);
            let y0 = (lo[1] - pad).max(ry.floor() as i32).max(0);
            let x1 = (hi[0] + pad).min((rx + rw).ceil() as i32);
            let y1 = (hi[1] + pad).min((ry + rh).ceil() as i32);
            [x0, y0, x1, y1]
        });

        Some(Self {
            spline: shot.path == ShotPath::Spline
                || shot.camera.iter().any(|k| k.ease == Ease::Spline),
            keys,
            segments,
            bounds,
            scale,
            aspect,
        })
    }

    /// 28x28 logical px catch around each projected circular key.
    pub fn hit(&self, point: Point) -> Option<usize> {
        let half = 14.0 * self.scale;
        let mut best: Option<(f32, usize)> = None;
        for key in &self.keys {
            let Some(p) = key.screen_pos else {
                continue;
            };
            let dx = (point[0] - p[0]).abs();
            let dy = (point[1] - p[1]).abs();
            if dx <= half && dy <= half {
                let d = dx.hypot(dy);
                if best.is_none_or(|(bd, _)| d < bd) {
                    best = Some((d, key.index));
                }
            }
        }
        best.map(|(_, idx)| idx)
    }

    /// Screen-space exclusion box `[x0, y0, x1, y1]` covering the selected key's outer ring and its
    /// `Key XX` label so gizmo axis letters never collide with it.
    pub fn selected_avoid_rect(&self, selected: Option<usize>, font: &Typeface) -> Option<[f32; 4]> {
        let key = self.keys.get(selected?)?;
        let p = key.screen_pos?;
        let ring_r = 7.5 * self.scale;
        let text = format!("Key {:02}", key.index + 1);
        let size = HELP_LABEL * self.scale;
        let (tw, th) = font.measure(&text, size);
        let lx0 = p[0] - tw as f32 * 0.5 - 1.0;
        let lx1 = p[0] + tw as f32 * 0.5 + 1.0;
        let ly0 = p[1] + 10.0 * self.scale - 1.0;
        let ly1 = ly0 + th as f32 + 2.0;
        Some([
            (p[0] - ring_r).min(lx0),
            (p[1] - ring_r).min(ly0),
            (p[0] + ring_r).max(lx1),
            (p[1] + ring_r).max(ly1),
        ])
    }

    /// True if any projected curve sample or key sits within `clearance` px of `rect` `[x, y, w, h]`.
    pub fn collides(&self, [x, y, w, h]: [i32; 4], clearance: f32) -> bool {
        let x0 = x as f32 - clearance;
        let y0 = y as f32 - clearance;
        let x1 = (x + w) as f32 + clearance;
        let y1 = (y + h) as f32 + clearance;
        let inside = |p: Point| p[0] >= x0 && p[0] <= x1 && p[1] >= y0 && p[1] <= y1;
        self.keys
            .iter()
            .filter_map(|k| k.screen_pos)
            .any(inside)
            || self
                .segments
                .iter()
                .any(|&(a, b)| inside(a) || inside(b) || inside([(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5]))
    }

    pub(in crate::commands) fn paint(
        &self,
        canvas: &mut Canvas,
        font: &Typeface,
        origin: Point,
        selected: Option<usize>,
        hovered: Option<usize>,
    ) {
        let stroke = 1.5 * self.scale;
        for &(a, b) in &self.segments {
            let from = [a[0] - origin[0], a[1] - origin[1]];
            let to = [b[0] - origin[0], b[1] - origin[1]];
            line_alpha(canvas, from, to, stroke + 1.5 * self.scale, BACKGROUND, 110);
            line_alpha(canvas, from, to, stroke, ACTIVE_ORANGE, 220);
        }
        // Subtle dashed sightline from selected key toward its target if visible.
        if let Some(sel) = selected
            && let Some(key) = self.keys.get(sel)
            && let (Some(sp), Some(st)) = (key.screen_pos, key.screen_target)
        {
            let a = [sp[0] - origin[0], sp[1] - origin[1]];
            let b = [st[0] - origin[0], st[1] - origin[1]];
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            let len = dx.hypot(dy);
            if len > 8.0 * self.scale {
                let dash = 5.0 * self.scale;
                let gap = 4.0 * self.scale;
                let mut t = 8.0 * self.scale;
                while t < len {
                    let t1 = (t + dash).min(len);
                    let p0 = [a[0] + dx * (t / len), a[1] + dy * (t / len)];
                    let p1 = [a[0] + dx * (t1 / len), a[1] + dy * (t1 / len)];
                    line_alpha(canvas, p0, p1, 1.25 * self.scale, TIME_RANGE_EDGES, 180);
                    t += dash + gap;
                }
                circle_ring(
                    canvas,
                    b,
                    3.0 * self.scale,
                    1.25 * self.scale,
                    OVERLAY_PANEL,
                    TIME_RANGE_EDGES,
                );
            }
        }
        for key in &self.keys {
            let Some(p) = key.screen_pos else {
                continue;
            };
            let local = [p[0] - origin[0], p[1] - origin[1]];
            let is_sel = selected == Some(key.index);
            let is_hov = hovered == Some(key.index);
            if is_sel {
                // Design: 6 px radius, 2 px orange edge, warm fill (diamond when key is a corner).
                if key.corner {
                    diamond_ring(
                        canvas,
                        local,
                        6.5 * self.scale,
                        2.0 * self.scale,
                        ACTIVE_DARK_FILL,
                        ACTIVE_ORANGE,
                    );
                } else {
                    circle_ring(
                        canvas,
                        local,
                        6.0 * self.scale,
                        2.0 * self.scale,
                        ACTIVE_DARK_FILL,
                        ACTIVE_ORANGE,
                    );
                }
                // Quiet key label below the selected key so it stays clear of the Move gizmo above.
                let text = format!("Key {:02}", key.index + 1);
                let size = HELP_LABEL * self.scale;
                let (tw, _) = font.measure(&text, size);
                let lx = (local[0] - tw as f32 * 0.5).round() as i32;
                let ly = (local[1] + 10.0 * self.scale).round() as i32;
                for (ox, oy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                    font.draw(canvas, lx + ox, ly + oy, &text, size, BACKGROUND);
                }
                font.draw(canvas, lx, ly, &text, size, MAIN_TEXT);
            } else {
                // Design: 4 px radius circle (5 px when hovered); diamond when corner.
                let r = if is_hov { 5.0 } else { 4.0 } * self.scale;
                if key.corner {
                    diamond_ring(
                        canvas,
                        local,
                        r + 0.5 * self.scale,
                        1.5 * self.scale,
                        OVERLAY_PANEL,
                        ACTIVE_ORANGE,
                    );
                } else {
                    circle_ring(
                        canvas,
                        local,
                        r,
                        1.5 * self.scale,
                        OVERLAY_PANEL,
                        ACTIVE_ORANGE,
                    );
                }
            }
        }
    }
}

fn diamond_ring(
    canvas: &mut Canvas,
    centre: Point,
    radius: f32,
    edge: f32,
    fill: [u8; 3],
    stroke: [u8; 3],
) {
    let outer = radius + 0.75;
    let halo = outer + 1.25;
    let x0 = (centre[0] - halo).floor() as i32;
    let x1 = (centre[0] + halo).ceil() as i32;
    let y0 = (centre[1] - halo).floor() as i32;
    let y1 = (centre[1] + halo).ceil() as i32;
    let inner = (radius - edge * 1.25).max(0.0);
    for y in y0..=y1 {
        for x in x0..=x1 {
            let d = (x as f32 + 0.5 - centre[0]).abs() + (y as f32 + 0.5 - centre[1]).abs();
            if d > halo {
                continue;
            }
            if d > outer {
                let a = ((halo - d) / (halo - outer)).clamp(0.0, 1.0);
                canvas.blend_pixel(x, y, BACKGROUND, (a * 110.0).round() as u8);
            } else if d >= inner {
                let a = (outer - d).clamp(0.0, 1.0);
                canvas.blend_pixel(x, y, stroke, (a * 255.0).round() as u8);
            } else {
                canvas.blend_pixel(x, y, fill, 255);
            }
        }
    }
}

fn circle_ring(
    canvas: &mut Canvas,
    centre: Point,
    radius: f32,
    edge: f32,
    fill: [u8; 3],
    stroke: [u8; 3],
) {
    let outer = radius + 0.75;
    let halo = outer + 1.25;
    let x0 = (centre[0] - halo).floor() as i32;
    let x1 = (centre[0] + halo).ceil() as i32;
    let y0 = (centre[1] - halo).floor() as i32;
    let y1 = (centre[1] + halo).ceil() as i32;
    let inner = (radius - edge).max(0.0);
    for y in y0..=y1 {
        for x in x0..=x1 {
            let d = (x as f32 + 0.5 - centre[0]).hypot(y as f32 + 0.5 - centre[1]);
            if d > halo {
                continue;
            }
            if d > outer {
                let a = ((halo - d) / (halo - outer)).clamp(0.0, 1.0);
                canvas.blend_pixel(x, y, BACKGROUND, (a * 110.0).round() as u8);
            } else if d >= inner {
                let a = (outer - d).clamp(0.0, 1.0);
                canvas.blend_pixel(x, y, stroke, (a * 255.0).round() as u8);
            } else {
                canvas.blend_pixel(x, y, fill, 255);
            }
        }
    }
}

fn line_alpha(canvas: &mut Canvas, a: Point, b: Point, stroke: f32, colour: [u8; 3], max_alpha: u8) {
    let radius = stroke * 0.5 + 0.5;
    let low = [
        (a[0].min(b[0]) - radius).floor() as i32,
        (a[1].min(b[1]) - radius).floor() as i32,
    ];
    let high = [
        (a[0].max(b[0]) + radius).ceil() as i32,
        (a[1].max(b[1]) + radius).ceil() as i32,
    ];
    let span = [b[0] - a[0], b[1] - a[1]];
    let denom = (span[0] * span[0] + span[1] * span[1]).max(0.001);
    for y in low[1]..high[1] {
        for x in low[0]..high[0] {
            let px = x as f32 + 0.5;
            let py = y as f32 + 0.5;
            let t = (((px - a[0]) * span[0] + (py - a[1]) * span[1]) / denom).clamp(0.0, 1.0);
            let d = (px - (a[0] + span[0] * t)).hypot(py - (a[1] + span[1] * t));
            let coverage = ((radius - d).clamp(0.0, 1.0) * f32::from(max_alpha)).round() as u8;
            if coverage > 0 {
                canvas.blend_pixel(x, y, colour, coverage);
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct ObjectPathKey {
    pub index: usize,
    pub tick: Tick,
    pub frame: u32,
    pub pos: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
    pub scale: [f32; 3],
    pub corner: bool,
    pub screen_pos: Option<Point>,
}

#[derive(Clone)]
pub(in crate::commands) struct ObjectPath {
    pub(super) keys: Vec<ObjectPathKey>,
    pub(super) segments: Vec<(Point, Point)>,
    pub(super) bounds: Option<[i32; 4]>,
    pub(super) scale: f32,
}

impl ObjectPath {
    pub(in crate::commands) fn project(
        object: &Object,
        time: &FilmTime,
        viewer: Camera,
        rect: [f32; 4],
        aspect: f32,
        scale: f32,
    ) -> Option<Self> {
        if object.keys.is_empty() {
            return None;
        }
        let [rx, ry, rw, rh] = rect;
        let to_pixels = |[u, v]: Point| [rx + u * rw, ry + v * rh];
        let project_pt = |world: [f32; 3]| -> Option<Point> {
            let (uv, depth) = viewer.screen(world, aspect)?;
            if depth <= 0.05 {
                return None;
            }
            let px = to_pixels(uv);
            (px[0] >= rx - 200.0
                && px[0] <= rx + rw + 200.0
                && px[1] >= ry - 200.0
                && px[1] <= ry + rh + 200.0)
                .then_some(px)
        };

        let mut keys = Vec::with_capacity(object.keys.len());
        let mut key_ticks = Vec::with_capacity(object.keys.len());
        for (index, key) in object.keys.iter().enumerate() {
            let tick = key.at.resolve(&time.strikes).unwrap_or(Tick(0));
            let frame = time.rate.tick_to_frame(tick).max(0) as u32;
            let pos = key.pos.unwrap_or(object.at);
            key_ticks.push(tick);
            keys.push(ObjectPathKey {
                index,
                tick,
                frame,
                pos,
                yaw: key.yaw.unwrap_or(object.yaw),
                pitch: key.pitch.unwrap_or(object.pitch),
                roll: key.roll.unwrap_or(object.roll),
                scale: key.scale.unwrap_or([1.0, 1.0, 1.0]),
                corner: key.corner,
                screen_pos: project_pt(pos),
            });
        }

        let mut segments = Vec::new();
        if object.keys.len() >= 2 {
            let first = key_ticks.iter().map(|t| t.0).min().unwrap_or(0);
            let last = key_ticks.iter().map(|t| t.0).max().unwrap_or(first);
            let steps = (24 * object.keys.len().saturating_sub(1).max(1)).clamp(96, 192);
            let mut prev: Option<Point> = None;
            for step in 0..=steps {
                let tick = Tick(first + ((last - first) * step as i64) / steps as i64);
                let pt = authored_key_at(object, &time.strikes, tick)
                    .ok()
                    .flatten()
                    .and_then(|pose| project_pt(pose.pos));
                if let (Some(a), Some(b)) = (prev, pt) {
                    segments.push((a, b));
                }
                prev = pt;
            }
        }

        let pad = (40.0 * scale).ceil() as i32;
        let mut lo = [i32::MAX, i32::MAX];
        let mut hi = [i32::MIN, i32::MIN];
        let mut include = |p: Point| {
            lo[0] = lo[0].min(p[0].floor() as i32);
            lo[1] = lo[1].min(p[1].floor() as i32);
            hi[0] = hi[0].max(p[0].ceil() as i32);
            hi[1] = hi[1].max(p[1].ceil() as i32);
        };
        for &(a, b) in &segments {
            include(a);
            include(b);
        }
        for key in &keys {
            if let Some(p) = key.screen_pos {
                include(p);
            }
        }
        let bounds = (lo[0] <= hi[0] && lo[1] <= hi[1]).then(|| {
            let x0 = (lo[0] - pad).max(rx.floor() as i32).max(0);
            let y0 = (lo[1] - pad).max(ry.floor() as i32).max(0);
            let x1 = (hi[0] + pad).min((rx + rw).ceil() as i32);
            let y1 = (hi[1] + pad).min((ry + rh).ceil() as i32);
            [x0, y0, x1, y1]
        });

        Some(Self {
            keys,
            segments,
            bounds,
            scale,
        })
    }

    pub fn hit(&self, point: Point) -> Option<usize> {
        let half = 14.0 * self.scale;
        let mut best: Option<(f32, usize)> = None;
        for key in &self.keys {
            let Some(p) = key.screen_pos else {
                continue;
            };
            let dx = (point[0] - p[0]).abs();
            let dy = (point[1] - p[1]).abs();
            if dx <= half && dy <= half {
                let d = dx.hypot(dy);
                if best.is_none_or(|(bd, _)| d < bd) {
                    best = Some((d, key.index));
                }
            }
        }
        best.map(|(_, idx)| idx)
    }

    pub fn selected_avoid_rect(&self, selected: Option<usize>, font: &Typeface) -> Option<[f32; 4]> {
        let key = self.keys.get(selected?)?;
        let p = key.screen_pos?;
        let ring_r = 7.5 * self.scale;
        let text = format!("Key {:02}", key.index + 1);
        let size = HELP_LABEL * self.scale;
        let (tw, th) = font.measure(&text, size);
        let lx0 = p[0] - tw as f32 * 0.5 - 1.0;
        let lx1 = p[0] + tw as f32 * 0.5 + 1.0;
        let ly0 = p[1] + 10.0 * self.scale - 1.0;
        let ly1 = ly0 + th as f32 + 2.0;
        Some([
            (p[0] - ring_r).min(lx0),
            (p[1] - ring_r).min(ly0),
            (p[0] + ring_r).max(lx1),
            (p[1] + ring_r).max(ly1),
        ])
    }

    pub(in crate::commands) fn paint(
        &self,
        canvas: &mut Canvas,
        font: &Typeface,
        origin: Point,
        selected: Option<usize>,
        hovered: Option<usize>,
    ) {
        let stroke = 1.5 * self.scale;
        for &(a, b) in &self.segments {
            let from = [a[0] - origin[0], a[1] - origin[1]];
            let to = [b[0] - origin[0], b[1] - origin[1]];
            line_alpha(canvas, from, to, stroke + 1.5 * self.scale, BACKGROUND, 110);
            line_alpha(canvas, from, to, stroke, ACTIVE_ORANGE, 220);
        }
        for key in &self.keys {
            let Some(p) = key.screen_pos else {
                continue;
            };
            let local = [p[0] - origin[0], p[1] - origin[1]];
            let is_sel = selected == Some(key.index);
            let is_hov = hovered == Some(key.index);
            if is_sel {
                if key.corner {
                    diamond_ring(
                        canvas,
                        local,
                        6.5 * self.scale,
                        2.0 * self.scale,
                        ACTIVE_DARK_FILL,
                        ACTIVE_ORANGE,
                    );
                } else {
                    circle_ring(
                        canvas,
                        local,
                        6.0 * self.scale,
                        2.0 * self.scale,
                        ACTIVE_DARK_FILL,
                        ACTIVE_ORANGE,
                    );
                }
                let text = format!("Key {:02}", key.index + 1);
                let size = HELP_LABEL * self.scale;
                let (tw, _) = font.measure(&text, size);
                let lx = (local[0] - tw as f32 * 0.5).round() as i32;
                let ly = (local[1] + 10.0 * self.scale).round() as i32;
                for (ox, oy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                    font.draw(canvas, lx + ox, ly + oy, &text, size, BACKGROUND);
                }
                font.draw(canvas, lx, ly, &text, size, MAIN_TEXT);
            } else {
                let r = if is_hov { 5.0 } else { 4.0 } * self.scale;
                if key.corner {
                    diamond_ring(
                        canvas,
                        local,
                        r + 0.5 * self.scale,
                        1.5 * self.scale,
                        OVERLAY_PANEL,
                        ACTIVE_ORANGE,
                    );
                } else {
                    circle_ring(
                        canvas,
                        local,
                        r,
                        1.5 * self.scale,
                        OVERLAY_PANEL,
                        ACTIVE_ORANGE,
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rendom_core::{FrameRate, Strikes};

    #[test]
    fn camera_path_projects_keys_hits_within_28px_and_round_trips_focal_mm() {
        let mm = focal_mm(37.85, 16.0 / 9.0);
        assert!((mm - 35.0).abs() < 0.2, "got {mm}");
        assert!((vfov_from_mm(mm, 16.0 / 9.0) - 37.85).abs() < 0.1);

        let scene_json = r#"{
            "schema": "rendom.scene/1",
            "name": "path_test",
            "frame": [16, 9],
            "seed": 1,
            "objects": [
                {"name": "floor", "class": "stage", "size": [20, 20, 0.2], "at": [0, 0, -0.1], "look": "g"}
            ],
            "looks": {"g": {"kind": "material.plain", "values": {"colour": [0.2, 0.2, 0.2]}}},
            "shots": [{
                "name": "main",
                "from": 0,
                "to": 2,
                "camera": [
                    {"at": 0, "pos": [-2.0, -4.0, 1.5], "target": [0, 0, 1], "vfov": 38},
                    {"at": 1, "pos": [0.0, -3.5, 1.8], "target": [0, 0, 1], "vfov": 35},
                    {"at": 2, "pos": [2.0, -4.0, 1.5], "target": [0, 0, 1], "vfov": 32}
                ]
            }]
        }"#;
        let scene: Scene = serde_json::from_str(scene_json).unwrap();
        let time = FilmTime {
            rate: FrameRate::new(24, 1).unwrap(),
            end: Tick(96_000),
            strikes: Strikes::default(),
        };
        let viewer = Camera {
            pos: [0.0, -12.0, 4.0],
            target: [0.0, -3.0, 1.5],
            vfov: 40.0,
            focus: 8.0,
            aperture: 0.0,
            shift: [0.0, 0.0],
        };
        let path = CameraPath::project(
            &scene,
            &time,
            "main",
            viewer,
            [0.0, 0.0, 1280.0, 664.0],
            16.0 / 9.0,
            1.0,
        )
        .expect("camera path");
        assert_eq!(path.keys.len(), 3);
        assert!(path.segments.len() >= 50);
        let k1 = path.keys[1].screen_pos.expect("key 1 visible");
        assert_eq!(path.hit(k1), Some(1));
        assert_eq!(path.hit([k1[0] + 10.0, k1[1] - 10.0]), Some(1));
        assert!(path.collides([k1[0] as i32 - 20, k1[1] as i32 - 20, 40, 40], 12.0));
        assert!(!path.collides([0, 0, 10, 10], 12.0));
    }
}
