use super::*;
use rendom_core::Camera;

pub(super) struct Note {
    pub text: String,
    pub until: Option<Instant>,
}

pub(super) struct Reply {
    pub socket: std::net::TcpStream,
    pub epoch: Option<Instant>,
    pub frame: Option<u32>,
    pub camera: Option<Camera>,
    pub picture: Option<(PathBuf, bool)>,
    pub copy: bool,
    pub view: RenderView,
}

pub(super) struct Prepared {
    pub request: control::Request,
    pub new_clock: PlayClock,
    pub selected: Selection,
    pub camera: Option<FreeCamera>,
    pub next_mark: Option<String>,
    pub temporal: bool,
    pub settings: bool,
    pub once: Option<u32>,
    pub ruler: Option<window::RulerAction>,
    pub view_changed: bool,
}

pub(super) fn request_error(message: impl Into<String>) -> Error {
    Error::new(
        Failure::Refused,
        "play.request",
        message,
        "check the current window with rendom play state",
    )
}

pub(super) fn aspect_of([w, h]: [u32; 2]) -> f32 {
    w as f32 / h as f32
}

pub(super) fn view_enabled(view: RenderView, way: Way) -> bool {
    view == RenderView::Film || matches!(way, Way::Fast | Way::Full)
}

pub(super) fn prepare_request(
    request: control::Request,
    scene: &SceneInfo,
    displayed: &Displayed,
    clock: &PlayClock,
    selection: &Selection,
    free: Option<&FreeCamera>,
    mark: Option<&str>,
    now: Instant,
) -> Result<Prepared, Error> {
    let mut new_clock = clock.clone();
    let mut selected = selection.clone();
    let mut camera = free.cloned();
    let mut next_mark = mark.map(str::to_owned);
    let at = displayed.picture.job.frame;
    let ruler = request
        .visible
        .as_deref()
        .map(|text| {
            if text == "all" {
                return Ok(window::RulerAction::ShowAll);
            }
            let (first, last) = control::range(text, &scene.span, scene.time())?;
            Ok(window::RulerAction::Set(super::super::range::Range::new(
                f64::from(first),
                f64::from(last),
            )))
        })
        .transpose()?;
    let mut temporal = request.apply(&mut new_clock, &scene.span, scene.time(), at, now)?;
    let once = request
        .once
        .as_deref()
        .map(|text| control::range(text, &scene.span, scene.time()))
        .transpose()?;
    if let Some((first, _)) = once {
        new_clock.set_loop(None, None, now);
        new_clock.seek(first, now);
        new_clock.set_paused(false, now);
        temporal = true;
    }
    if let Some(name) = &request.quality {
        if scene.has_distance && matches!(name.as_str(), Quality::FAST | Quality::FAST_HALF) {
            return Err(request_error(FAST_NEEDS_MODELS));
        }
        selected.quality = name.clone();
    }
    if let Some(size) = request.resolution {
        if !same_shape(size, scene.quality.size) {
            return Err(request_error(
                "That resolution does not match the scene's aspect ratio",
            ));
        }
        selected.size = Some(size);
    }
    if let Some(view) = request.view {
        selected.view = view;
    }
    let settings = selected.quality != selection.quality || selected.size != selection.size;
    let way = if settings {
        super::super::resolve_quality(Some(&selected.quality), None)?.way
    } else {
        scene.quality.way
    };
    if !view_enabled(selected.view, way) {
        return Err(request_error(format!(
            "{} is unavailable at this quality",
            selected.view.name()
        )));
    }
    let frame = if temporal {
        new_clock.current_frame()
    } else {
        at
    };
    if let Some(wish) = request.camera {
        use control::CameraRequest;
        match wish {
            CameraRequest::Film => camera = None,
            CameraRequest::Free | CameraRequest::Pose(..) => {
                if camera.is_none() {
                    let lens = camera::film_camera(scene.source(), scene.time(), frame)?;
                    camera = Some(FreeCamera::new(lens, now));
                }
                if let CameraRequest::Pose(lens, duration) = wish {
                    camera
                        .as_mut()
                        .expect("free camera")
                        .goto(lens, duration, now)?;
                }
            }
        }
    }
    if let Some(name) = &request.focus {
        next_mark = name.clone();
        if let Some(name) = name {
            let state = camera::frame_state(scene.snapshot.film(), frame)?;
            let bounds = camera::named_box(&state, name)?;
            let current = camera.as_ref().map_or(state.camera, FreeCamera::view);
            let lens = camera::frame_object(current, bounds, aspect_of(scene.quality.size));
            camera
                .get_or_insert_with(|| FreeCamera::new(current, now))
                .goto(lens, Duration::ZERO, now)?;
        }
    }
    let view_changed = selected.view != selection.view;
    Ok(Prepared {
        request,
        new_clock,
        selected,
        camera,
        next_mark,
        temporal,
        settings,
        once: once.map(|(_, last)| last),
        ruler,
        view_changed,
    })
}

pub(super) fn tell_position(
    clock: &PlayClock,
    displayed: &Displayed,
    scene: &SceneInfo,
    mark: Option<&str>,
    note: Option<&Note>,
    input: &Input,
    cache: &Prefetch,
    chosen: Option<&str>,
    selected_key: Option<usize>,
    owner: &super::super::together::OwnerView,
    jobs: &super::super::jobs_feed::JobsView,
) -> Value {
    let frame = displayed.picture.job.frame;
    let lens = displayed
        .picture
        .job
        .camera
        .or_else(|| camera::film_camera(scene.source(), scene.time(), frame).ok());
    let image = displayed.picture.image.desc();
    json!({
        "scene": displayed.scene_path, "frame": frame, "requested_frame": clock.current_frame(),
        "seconds": f64::from(frame) / scene.span.fps,
        "cut": scene.span.cut_at(frame).map(|cut| cut.name.as_str()),
        "shot": scene.span.cut_at(frame).map(|cut| cut.name.as_str()),
        "paused": clock.is_paused(), "playing": !clock.is_paused(),
        "visible": input.visible_range(&scene.span).frames(),
        "cache": cache.store.state(),
        "quality": displayed.quality_name, "size": [image.width, image.height],
        "resolution": [image.width, image.height], "view": displayed.picture.job.view.name(),
        "range": clock.full_range(), "loop": clock.has_loop().then(|| clock.range()),
        "scale": if input.pixels() { "1:1" } else { "fit" }, "fullscreen": input.fullscreen(),
        "marked": mark, "note": note.map(|note| &note.text),
        "chosen": chosen, "tool": input.gizmo_mode().label().to_ascii_lowercase(),
        "record": input.auto_key(),
        "keys": chosen.and_then(|name| {
            let obj = scene.source().objects.iter().find(|o| o.name.as_str() == name)?;
            let items: Vec<Value> = obj
                .keys
                .iter()
                .enumerate()
                .map(|(index, k)| {
                    let tick = k.at.resolve(&scene.time().strikes).unwrap_or(rendom_core::Tick(0));
                    let frame = scene.time().rate.tick_to_frame(tick).max(0);
                    let seconds = tick.0 as f64 / rendom_core::TICKS_PER_SECOND as f64;
                    json!({
                        "index": index,
                        "tick": tick.0,
                        "frame": frame,
                        "seconds": (seconds * 1e6).round() / 1e6,
                        "pos": k.pos.unwrap_or(obj.at),
                        "yaw": k.yaw.unwrap_or(obj.yaw),
                        "pitch": k.pitch.unwrap_or(obj.pitch),
                        "roll": k.roll.unwrap_or(obj.roll),
                        "scale": k.scale.unwrap_or([1.0, 1.0, 1.0]),
                        "corner": k.corner,
                        "ease": super::super::edit::ease_name(k.ease),
                    })
                })
                .collect();
            Some(json!({
                "target": "object",
                "name": name,
                "selected": input.selected_track_keys(),
                "items": items,
            }))
        }),
        "path": {
            "visible": input.path_visible(),
            "curve": scene
                .source()
                .shots
                .iter()
                .find(|s| s.name.as_str() == scene.span.name.as_str())
                .map_or("line", |s| match s.path {
                    rendom_scene::ShotPath::Spline => "spline",
                    rendom_scene::ShotPath::Line => "line",
                }),
            "keys": scene.source().shots.iter().find(|s| s.name.as_str() == scene.span.name.as_str()).map_or(0, |s| s.camera.len()),
            "selected": selected_key,
            "corner": selected_key.and_then(|idx| {
                scene
                    .source()
                    .shots
                    .iter()
                    .find(|s| s.name.as_str() == scene.span.name.as_str())
                    .and_then(|s| s.camera.get(idx))
                    .map(|k| k.corner)
            }),
            "ease": selected_key.and_then(|idx| {
                scene
                    .source()
                    .shots
                    .iter()
                    .find(|s| s.name.as_str() == scene.span.name.as_str())
                    .and_then(|s| s.camera.get(idx))
                    .map(|k| super::super::edit::ease_name(k.ease))
            }),
            "part": match input.key_part() {
                super::super::path::KeyPart::Pos => "pos",
                super::super::path::KeyPart::Target => "target",
            },
        },
        "edits": {
            "dirty": owner.dirty,
            "saving": owner.saving,
            "can_undo": owner.can_undo,
            "can_redo": owner.can_redo,
            "author": owner.author,
            "base_rev": owner.base_rev,
            "rev": owner.rev,
            "steps": owner.steps_len,
            "superseded": owner.superseded,
            "kept_removed": owner.kept_removed,
            "legacy_notice": owner.legacy_notice.as_ref().map(|n| &n.message),
            "not_applied": scene.missing_edits,
            "hidden": scene
                .source()
                .objects
                .iter()
                .filter(|o| o.hidden)
                .map(|o| o.name.as_str())
                .collect::<Vec<_>>(),
        },
        "jobs": jobs.json,
        "camera": lens.map(|lens| camera::describe(lens, displayed.picture.job.camera.is_some())),
    })
}

pub(super) fn copy_camera(
    window: Option<&Window>,
    scene: &SceneInfo,
    displayed: &Displayed,
) -> Result<(PathBuf, Value), Error> {
    let frame = displayed.picture.job.frame;
    let state = camera::frame_state(scene.snapshot.film(), frame)?;
    let mut lens = displayed.picture.job.camera.unwrap_or(state.camera);
    lens.target = camera::hit(&state, lens, lens.axes()[1]);
    let key = camera::key(lens, scene.time(), frame)?;
    let text =
        serde_json::to_string_pretty(&key).map_err(|error| request_error(error.to_string()))?;
    let folder = std::env::temp_dir().join("rendom");
    std::fs::create_dir_all(&folder).map_err(|error| request_error(error.to_string()))?;
    let path = folder.join("play-camera.json");
    std::fs::write(&path, &text).map_err(|error| request_error(error.to_string()))?;
    if let Some(window) = window {
        window::clipboard(window, &text);
    }
    Ok((path, key))
}

pub(super) struct Snapshot {
    image: Image,
    size: (usize, usize),
    bottom_space: u32,
    viewport: rendom_gpu::Viewport,
    layers: Vec<Panel>,
}

impl Snapshot {
    pub fn from(display: &Displayed) -> Self {
        Self {
            image: display.picture.image.clone(),
            size: display.size,
            bottom_space: display.bottom_space,
            viewport: display.viewport,
            layers: display.layers.clone(),
        }
    }

    pub fn save(&self, gpu: &Device, path: &Path, controls: bool) -> Result<(), Error> {
        use rendom_image::{ColorSpace, Extent2D, PixelFormat};
        let desc = self.image.desc();
        let pixels = read_picture(gpu, &self.image)?;
        let image = if controls {
            let (w, h) = (self.size.0 as u32, self.size.1 as u32);
            let film_h = h.saturating_sub(self.bottom_space).max(1);
            let mut canvas =
                rendom_sheet::canvas::Canvas::new(w, h, super::super::style::look::BACKGROUND)?;
            let (x, y, sw, sh) = match self.viewport {
                rendom_gpu::Viewport::Fit => {
                    let fit =
                        (w as f32 / desc.width as f32).min(film_h as f32 / desc.height as f32);
                    let sw = (desc.width as f32 * fit).round() as u32;
                    let sh = (desc.height as f32 * fit).round() as u32;
                    (((w - sw) / 2) as i32, ((film_h - sh) / 2) as i32, sw, sh)
                }
                rendom_gpu::Viewport::Pixels { pan } => {
                    let axis = |from: u32, to: u32, delta: i32| {
                        let space = to as i32 - from as i32;
                        if space >= 0 {
                            space / 2
                        } else {
                            (space / 2 + delta).clamp(space, 0)
                        }
                    };
                    (
                        axis(desc.width, w, pan.0),
                        axis(desc.height, film_h, pan.1),
                        desc.width,
                        desc.height,
                    )
                }
            };
            canvas.blit_rgb8_resized(&pixels, desc.width, desc.height, x, y, sw, sh);
            if film_h < h {
                canvas.fill_rect(0, film_h as i32, w as i32, (h - film_h) as i32, [0; 3]);
            }
            for layer in &self.layers {
                for (i, &[b, g, r, a]) in layer.pixels.as_chunks::<4>().0.iter().enumerate() {
                    let x = (layer.at.0 + i as u32 % layer.width) as i32;
                    let y = (layer.at.1 + i as u32 / layer.width) as i32;
                    let Some(below) = canvas.get_pixel(x, y) else {
                        continue;
                    };
                    let opacity = u32::from(layer.opacity);
                    let blend = |above: u8, below: u8| {
                        let top = u32::from(above) * opacity * 255;
                        let bottom = u32::from(below) * (65025 - u32::from(a) * opacity);
                        ((top + bottom + 32512) / 65025).min(255) as u8
                    };
                    canvas.set_pixel(
                        x,
                        y,
                        [blend(r, below[0]), blend(g, below[1]), blend(b, below[2])],
                    );
                }
            }
            canvas.into_image()?
        } else {
            let extent = Extent2D::new(desc.width, desc.height)
                .map_err(|error| request_error(error.to_string()))?;
            rendom_image::Image::from_u8(extent, PixelFormat::Rgb8, ColorSpace::Srgb, pixels)
                .map_err(|error| request_error(error.to_string()))?
        };
        rendom_output::write_png(path, &image, rendom_output::PngWriteOptions::default())
            .map_err(|error| request_error(error.to_string()))
    }
}

pub(in crate::commands::play) fn read_picture(
    gpu: &Device,
    image: &Image,
) -> Result<Vec<u8>, Error> {
    let card = rendom_render::error::of_card;
    let read = gpu
        .buffer(
            "play still",
            image.desc().bytes(),
            rendom_gpu::Memory::Readback,
        )
        .map_err(card)?;
    let mut record = gpu.commands().map_err(card)?;
    record.copy_image_to_buffer(image, &read).map_err(card)?;
    let work = gpu.submit(record).map_err(card)?;
    gpu.wait(&work, "play picture").map_err(card)?;
    let bytes = read.read().map_err(card)?;
    let mut rgb = Vec::new();
    if image.desc().format == rendom_gpu::Format::Rgba16Unorm {
        for pixel in bytes.chunks_exact(8) {
            for at in [0, 2, 4] {
                let whole = u16::from_le_bytes([pixel[at], pixel[at + 1]]);
                rgb.push(((u32::from(whole) + 128) / 257) as u8);
            }
        }
    } else {
        for pixel in bytes.chunks_exact(4) {
            rgb.extend_from_slice(&pixel[..3]);
        }
    }
    Ok(rgb)
}
