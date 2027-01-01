//! The frame on the card against a plain version on the processor, on the shared fixture.

use rendom_core::math::{Vec3, add, dot, normalize, rotate_back, scale, sub};
use rendom_core::{Error, FilmTime, Hit, Name, PieceNow, PieceRest, Tick};
use rendom_gpu::{Device, DeviceOptions};
use rendom_graph::{Graph, Runner};
use rendom_motion::pieces_at;
use rendom_render::parts::{Moment, Mover, Pieces, World};
use rendom_render::shaders::Shaders;
use rendom_render::{Drawn, Film, Parts, Quality, Renderer};
use rendom_scene::{FrameState, Scene, state_at};
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex, MutexGuard};

/// One device for each process, with the validation layer: every frame proves that it is silent.
static GPU: LazyLock<Mutex<Device>> = LazyLock::new(|| {
    let options = DeviceOptions {
        validation: true,
        ..Default::default()
    };
    Mutex::new(Device::new(options).unwrap())
});

fn gpu() -> MutexGuard<'static, Device> {
    GPU.lock().unwrap_or_else(|broken| broken.into_inner())
}

const FOLDER: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/first");

fn fixture() -> (Scene, FilmTime) {
    let text = |file: &str| std::fs::read_to_string(format!("{FOLDER}/{file}")).unwrap();
    let scene = Scene::read("scene.json", &text("scene.json")).unwrap();
    (
        scene,
        FilmTime::read("time.json", &text("time.json")).unwrap(),
    )
}

fn film<'a>(scene: &'a Scene, time: &'a FilmTime) -> Film<'a> {
    Film {
        scene,
        time,
        folder: Path::new(FOLDER),
        rows: None,
    }
}

fn quality(samples: u32) -> Quality {
    Quality {
        size: [270, 480],
        samples,
        ..Quality::named("draft").unwrap()
    }
}

fn draw(film: Film, quality: &Quality, frame: u32) -> Result<Drawn, Error> {
    let mut renderer = Renderer::new(&gpu(), film, quality)?;
    let started = renderer.start(frame)?;
    renderer.finish(started)
}

fn colour(drawn: &Drawn) -> &[f32] {
    drawn
        .frame
        .color()
        .unwrap()
        .image()
        .pixels()
        .as_f32()
        .unwrap()
}

/// All pieces of the film at a tick, by the plain way, in the order of the joined buffers.
fn pieces(scene: &Scene, time: &FilmTime, tick: Tick) -> Vec<(PieceRest, PieceNow)> {
    let mut all = Vec::new();
    for object in scene.by_name() {
        let Some((table, graph)) = object.pieces() else {
            continue;
        };
        let rest = table.pieces(object.id()).unwrap();
        let now = pieces_at(&table, object.id(), graph, &time.strikes, tick).unwrap();
        for (rest, mut now) in rest.into_iter().zip(now) {
            now.row = all.len() as u32;
            all.push((rest, now));
        }
    }
    all
}

/// The nearest thing on a ray: metres, object and piece.
fn meet(
    pieces: &[(PieceRest, PieceNow)],
    ball: u32,
    floor: u32,
    from: Vec3,
    way: Vec3,
) -> Option<(f32, u32, u32)> {
    let mut found: Vec<(f32, u32, u32)> = Vec::new();
    for (rest, now) in pieces {
        let start = rotate_back(now.turn, sub(from, rest.middle(now)));
        let along = rotate_back(now.turn, way);
        let (mut near, mut far) = (f32::MIN, f32::MAX);
        for i in 0..3 {
            let sides = [-0.5, 0.5].map(|half| (half * now.size[i] - start[i]) / along[i]);
            near = near.max(sides[0].min(sides[1]));
            far = far.min(sides[0].max(sides[1]));
        }
        if near <= far && near > 0.0 {
            found.push((near, rest.object, rest.id));
        }
    }
    let t = -from[2] / way[2];
    let place = add(from, scale(way, t));
    if t > 0.0 && place[0].abs() <= 20.0 && place[1].abs() <= 20.0 {
        found.push((t, floor, Hit::NO_PIECE));
    }
    let to_ball = sub(from, [-0.9, 1.5, 1.0]);
    let (b, c) = (dot(to_ball, way), dot(to_ball, to_ball) - 1.0);
    let t = -b - (b * b - c).max(0.0).sqrt();
    if b * b >= c && t > 0.0 {
        found.push((t, ball, Hit::NO_PIECE));
    }
    found.into_iter().min_by(|a, b| a.0.total_cmp(&b.0))
}

/// The fixture with light that a plain calculation can follow: one hard light, nothing around it.
fn hard_light() -> (Scene, FilmTime) {
    let (mut scene, time) = fixture();
    let look = |kind: &str, values: serde_json::Value| {
        serde_json::from_value(serde_json::json!({"kind": kind, "values": values})).unwrap()
    };
    let name = |text: &str| Name::new(text).unwrap();
    let dark = serde_json::json!({"low": [0, 0, 0], "high": [0, 0, 0]});
    scene.looks.insert(name("night"), look("light.sky", dark));
    let plain = serde_json::json!({"bounces": 0});
    scene
        .looks
        .insert(name("plain"), look("picture.finish", plain));
    let sun = scene.looks.get_mut(&name("sun")).unwrap();
    sun.values.insert(name("size"), vec![0.05]);
    (scene, time)
}

#[test]
fn every_pixel_shows_what_lies_nearest_and_the_shadow_falls_where_it_must() {
    let (scene, time) = hard_light();
    let film = film(&scene, &time);
    let quality = quality(1);
    let [width, height] = quality.size;
    let id = |name: &str| scene.object(name).unwrap().id().0;
    let (ball, floor) = (id("ball"), id("floor"));
    let to_light = normalize([-0.5, -0.6, 0.62]);
    for frame in [0, 20, 22, 24] {
        let drawn = draw(film, &quality, frame).unwrap();
        let ids = drawn.frame.layer("ids").unwrap().image().pixels();
        let ids = ids.as_u32().unwrap();
        let depth = drawn.frame.layer("depth").unwrap().image().pixels();
        let depth = depth.as_f32().unwrap();
        let tick = time.rate.frame_to_tick(i64::from(frame));
        let state = state_at(&scene, &time.strikes, tick).unwrap();
        let pieces = pieces(&scene, &time, tick);
        let forward = state.camera.axes()[1];
        let (mut wrong, mut lit, mut dark, mut flying) = (0, 0, 0, 0);
        for i in 0..(width * height) as usize {
            let pixel = [i as u32 % width, i as u32 / width];
            // The look decides where in the pixel a sample lies. Whatever it takes, the hit is on
            // the ray through some place at most a pixel from the middle; its depth tells which
            // things may be there. So a pixel is right if one of nine places agrees.
            let mut agrees = false;
            for k in 0..9 {
                let off = [(k % 3) as f32 - 1.0, (k / 3) as f32 - 1.0];
                let screen = std::array::from_fn(|a| {
                    (pixel[a] as f32 + 0.5 + 0.5 * off[a]) / quality.size[a] as f32
                });
                let way = state.camera.direction(screen, width as f32 / height as f32);
                let hit = meet(&pieces, ball, floor, state.camera.pos, way);
                let (t, object, piece) = hit.unwrap_or((0.0, 0, 0));
                let near = t * dot(way, forward);
                // the floor runs away from the camera: half a pixel is a long way there
                let room = if object == floor { 0.05 * near } else { 0.06 };
                agrees |=
                    [object, piece] == ids[2 * i..2 * i + 2] && (depth[i] - near).abs() <= room;
            }
            flying += u32::from(ids[2 * i] == id("flying_box"));
            if !agrees {
                wrong += 1;
                continue;
            }
            if ids[2 * i] != floor {
                continue;
            }
            // The floor is lit where the way to the light is free from all places around, and black
            // where it is free from none.
            let place = |x: f32, y: f32| {
                let screen = [
                    (pixel[0] as f32 + x) / width as f32,
                    (pixel[1] as f32 + y) / height as f32,
                ];
                let way = state.camera.direction(screen, width as f32 / height as f32);
                let t = -state.camera.pos[2] / way[2];
                add(add(state.camera.pos, scale(way, t)), [0.0, 0.0, 1e-3])
            };
            let corners = [
                (-0.2, -0.2),
                (1.2, -0.2),
                (-0.2, 1.2),
                (1.2, 1.2),
                (0.5, 0.5),
            ];
            let free = corners
                .iter()
                .filter(|(x, y)| meet(&pieces, ball, floor, place(*x, *y), to_light).is_none())
                .count();
            let light = colour(&drawn)[3 * i];
            match free {
                5 => {
                    lit += 1;
                    wrong += u32::from(light < 0.02);
                }
                0 => {
                    dark += 1;
                    wrong += u32::from(light > 0.0);
                }
                _ => {}
            }
        }
        eprintln!("frame {frame}: {wrong} pixels differ, floor {lit} lit, {dark} dark");
        // Only where a ray just grazes an edge may two ways of calculating differ.
        assert!(wrong < 100, "frame {frame}: {wrong} pixels are wrong");
        assert!(lit > 10_000 && dark > 500, "frame {frame}: {lit} {dark}");
        assert_eq!(flying > 100, frame >= 20, "frame {frame}: {flying}");
    }
}

fn moment<'a>(film: Film<'a>, state: &'a FrameState) -> Moment<'a> {
    Moment {
        film,
        state,
        tick: state.tick.0 as i32,
        frame: 0,
        sample: 0,
        size: [270, 480],
    }
}

#[test]
fn the_card_moves_pieces_as_the_processor_does() {
    let (mut scene, time) = fixture();
    // One piece of the wall is born later; the still box, too.
    let text = serde_json::to_string(&scene).unwrap();
    let text = text.replacen(
        "\"arrive\":",
        "\"birth\":{\"i32\":[0,0,0,40500]},\"arrive\":",
        2,
    );
    let text = text.replacen("\"birth\":{\"i32\":[0,0,0,40500]},", "", 1);
    scene = Scene::read("scene.json", &text).unwrap();
    let film = film(&scene, &time);
    let gpu = gpu();
    let mut shaders = Shaders::new(&gpu, film.folder);
    let world = World::new(&shaders, &scene).unwrap();
    let parts = Parts::simple(&mut shaders, &world, film).unwrap();
    let mut runner = Runner::new(&gpu);
    let (mut flying, mut resting, mut unborn) = (0, 0, 0);
    for tick in [0, 18_241, 30_000, 40_000, 40_500, 47_999, 48_000, 100_000] {
        let state = state_at(&scene, &time.strikes, Tick(tick)).unwrap();
        let mut passes = Graph::new("move");
        let size = 48 * u64::from(world.rows);
        let now = passes.temp_buffer("now", size);
        passes.fill(now, 0);
        let joined = Pieces {
            rest: passes.buffer(&world.rest),
            now,
            rows: world.rows,
            values: &[],
        };
        for mover in &parts.movers {
            mover
                .record(&mut passes, joined, &moment(film, &state))
                .unwrap();
        }
        let back = passes.read_back(now);
        let card: Vec<PieceNow> = runner.run(passes).unwrap().values(back).unwrap();
        let plain = pieces(&scene, &time, Tick(tick));
        assert_eq!(card.len(), plain.len());
        for (card, (_, plain)) in card.iter().zip(&plain) {
            assert_eq!((card.row, card.size), (plain.row, plain.size));
            if plain.at_rest == 1 {
                assert_eq!(card, plain, "at rest: bit for bit");
                resting += 1;
                continue;
            }
            let off = sub(card.place, plain.place);
            assert!(dot(off, off).sqrt() < 2.5e-4, "{card:?} {plain:?}");
            let turned: f32 = (0..4).map(|i| card.turn[i] * plain.turn[i]).sum();
            assert!(turned > 1.0 - 1e-6, "{card:?} {plain:?}");
            assert_eq!(card.at_rest, 0);
            flying += 1;
            unborn += u32::from(plain.size == [0.0; 3]);
        }
    }
    assert!(flying > 10 && resting > 10 && unborn >= 3);
}

/// Moves nothing itself: it hands over what the processor has calculated.
struct FromProcessor(Vec<rendom_render::parts::Group>);

impl Mover for FromProcessor {
    fn record(&self, passes: &mut Graph, pieces: Pieces, moment: &Moment) -> Result<(), Error> {
        let mut all = Vec::new();
        for group in &self.0 {
            let strikes = &moment.film.time.strikes;
            let tick = Tick(i64::from(moment.tick));
            for mut now in pieces_at(&group.table, group.object, &group.graph, strikes, tick)? {
                now.row = all.len() as u32;
                all.push(now);
            }
        }
        passes.upload(pieces.now, &all);
        Ok(())
    }
}

#[test]
fn another_mover_is_plugged_in_without_a_change_in_the_frame() {
    let (scene, time) = fixture();
    let film = film(&scene, &time);
    let quality = quality(4);
    let own = draw(film, &quality, 22).unwrap();
    let mut renderer = Renderer::with(&gpu(), film, &quality, |shaders, world, film| {
        let mut parts = Parts::simple(shaders, world, film)?;
        parts.movers = vec![Box::new(FromProcessor(world.groups.clone()))];
        Ok(parts)
    })
    .unwrap();
    let started = renderer.start(22).unwrap();
    let other = renderer.finish(started).unwrap();
    let pairs = colour(&own).iter().zip(colour(&other));
    let differ = pairs.filter(|(a, b)| (*a - *b).abs() > 0.01).count();
    assert!(differ < 300, "{differ} numbers differ");
}

#[test]
fn a_cut_closes_the_shutter() {
    let (mut scene, time) = fixture();
    // The cut lies at 150,500, inside the open shutter of frame 75: 150,000 to 151,000.
    let before = draw(film(&scene, &time), &quality(8), 75).unwrap();
    scene.shots[1].camera[0].camera.pos = [30.0, 30.0, 30.0];
    let after = draw(film(&scene, &time), &quality(8), 75).unwrap();
    assert!(
        colour(&before) == colour(&after),
        "the next shot shines through"
    );
    // The later camera does count in its own shot.
    let shot = draw(film(&scene, &time), &quality(1), 76).unwrap();
    assert_eq!(shot.frame.metadata().shot.as_deref(), Some("far"));
    assert!(colour(&shot) != colour(&draw(film(&fixture().0, &time), &quality(1), 76).unwrap()));
}

/// A copy of the fixture that may be changed.
struct Copy(tempfile::TempDir);

impl Copy {
    fn new() -> Self {
        let folder = tempfile::tempdir().unwrap();
        for file in std::fs::read_dir(FOLDER).unwrap() {
            let file = file.unwrap();
            std::fs::copy(file.path(), folder.path().join(file.file_name())).unwrap();
        }
        Self(folder)
    }

    fn path(&self, file: &str) -> PathBuf {
        self.0.path().join(file)
    }

    fn write(&self, file: &str, text: &str) {
        std::fs::write(self.path(file), text).unwrap();
    }

    fn change(&self, file: &str, from: &str, to: &str) {
        let text = std::fs::read_to_string(self.path(file)).unwrap();
        assert!(text.contains(from), "{from}");
        self.write(file, &text.replacen(from, to, 1));
    }

    fn draw(&self, frame: u32) -> Result<Drawn, Error> {
        let text = std::fs::read_to_string(self.path("scene.json")).unwrap();
        let scene = Scene::read("scene.json", &text)?;
        let film = Film {
            scene: &scene,
            time: &fixture().1,
            folder: self.0.path(),
            rows: None,
        };
        draw(film, &quality(1), frame)
    }
}

#[test]
fn film_functions_know_names_tracks_and_values() {
    let film = Copy::new();
    // The field names its ball instead of writing the number.
    film.change("field.slang", "import film;", "import film;\nimport names;");
    film.change("field.slang", "static const uint BALL = 0x348f1364u;", "");
    film.change("field.slang", "BALL, own", "OBJECT_BALL, own");
    film.write(
        "grey_stone.slang",
        "import film; import hit; import names;\nSurface film_surface(Hit hit, float pixel, FilmMoment moment)\n{\n\
         float3 c = filmValue3(LOOK_COLOUR) + filmValue(VALUE_WINDOW_LIGHT);\nreturn { c, filmValue(LOOK_ROUGHNESS), hit.normal, 0.0, float3(0.0) };\n}\n",
    );
    film.write(
        "light.slang",
        "import film; import hit;\nfloat3 film_light(Hit hit, Surface surface, float3 view, float lit, Light light, FilmMoment moment)\n{\n    return surface.colour;\n}\n",
    );
    film.change(
        "scene.json",
        "\"field.slang\"}",
        "\"field.slang\", \"light\": \"light.slang\"}",
    );
    // no light from the sky and from other things, so that the colour is the film's alone
    film.change(
        "scene.json",
        "\"looks\": {",
        "\"looks\": {\"plain\": {\"kind\": \"picture.finish\", \"values\": {\"bounces\": 0}},",
    );
    // window_light is 0 before the strike at frame 24 and 1 from there on.
    for (frame, track) in [(23, 0.0), (24, 1.0)] {
        let drawn = film.draw(frame).unwrap();
        let ids = drawn.frame.layer("ids").unwrap().image().pixels();
        let ball = Name::new("ball").unwrap().object_id().0;
        let on_ball = ids.as_u32().unwrap().chunks(2).position(|id| id[0] == ball);
        let at = 3 * on_ball.expect("the ball is there");
        let expected = [0.3 + track, 0.32 + track, 0.35 + track];
        let seen = &colour(&drawn)[at..at + 3];
        let same = seen.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-5);
        assert!(same, "frame {frame}: {seen:?} instead of {expected:?}");
    }
}

#[test]
fn an_operator_of_the_film_moves_a_box() {
    let film = Copy::new();
    film.write(
        "sink.slang",
        "SinkOut sink(SinkIn my)\n{\n    return { my.place - float3(0, 0, my.depth) };\n}\n",
    );
    film.change(
        "scene.json",
        "\"field.slang\"}",
        "\"field.slang\", \"operators\": [{\"name\": \"sink\", \"about\": \"down by depth metres\", \"file\": \"sink.slang\", \
          \"reads\": [{\"name\": \"place\", \"kind\": \"vec3\"}], \"writes\": [{\"name\": \"place\", \"kind\": \"vec3\"}], \
          \"parameters\": {\"depth\": \"number\"}}]}",
    );
    // The wall of many pieces, and the solid box, whose place `state_at` cannot know.
    for object in ["wall", "flying_box"] {
        let text = std::fs::read_to_string(film.path("scene.json")).unwrap();
        let name = text.find(&format!("\"name\": \"{object}\"")).unwrap();
        let start = name + text[name..].find("\"operators\": [").unwrap();
        let end = start + text[start..].find("}}]").unwrap() + 3;
        let sink = r#""operators": [{"name": "down", "operator": "sink", "set": {"depth": 0.0}}]"#;
        film.write("scene.json", &[&text[..start], sink, &text[end..]].concat());
        let top = |drawn: &Drawn| {
            let ids = drawn.frame.layer("ids").unwrap().image().pixels();
            let own = Name::new(object).unwrap().object_id().0;
            let first = ids.as_u32().unwrap().chunks(2).position(|id| id[0] == own);
            first.unwrap() / 270
        };
        let before = top(&film.draw(20).unwrap());
        film.change("scene.json", "\"depth\": 0.0", "\"depth\": 0.4");
        let after = top(&film.draw(20).unwrap());
        // 0.4 m under 34 degrees are 39 of 480 pixels at 8 m (wall), 32 at 9.9 m (back of the box).
        let moved = after - before;
        assert!((30..43).contains(&moved), "{object}: {before} {after}");
    }
}

#[test]
fn what_cannot_be_drawn_is_refused_and_not_left_out() {
    let refused = |from: &str, to: &str| {
        let film = Copy::new();
        film.change("scene.json", from, to);
        film.draw(24).err().unwrap_or_else(|| panic!("{to}"))
    };
    let field = "{\"distance\": \"field.slang\"";
    for (from, to, code) in [
        (field, "{\"distance\": \"gone.slang\"", "render.no_shader"),
        (
            field,
            "{\"air\": \"a.slang\", \"distance\": \"field.slang\"",
            "look.no_shader",
        ),
        ("light.key", "light.window", "look.unknown_kind"),
        (
            "\"roughness\": [0.4]",
            "\"rough\": [0.4]",
            "look.unknown_value",
        ),
        ("-0.5, -0.6, 0.62", "0, 0, 0", "look.no_direction"),
    ] {
        let error = refused(from, to);
        assert_eq!(error.code, code, "{error}");
        assert!(!error.next.is_empty());
    }
    let (scene, time) = fixture();
    let film = film(&scene, &time);
    let after = draw(film, &quality(1), 120).err().unwrap();
    assert_eq!(after.code, "clock.outside");
    let noisy = Quality {
        denoise: true,
        ..quality(1)
    };
    assert_eq!(
        draw(film, &noisy, 0).err().unwrap().code,
        "render.not_there_yet"
    );
    let unknown_half = Quality {
        half_size: std::collections::BTreeSet::from([Name::new("other").unwrap()]),
        ..quality(1)
    };
    assert_eq!(
        draw(film, &unknown_half, 0).err().unwrap().code,
        "render.not_there_yet"
    );
    let half_air = Quality {
        half_size: std::collections::BTreeSet::from([Name::new("air").unwrap()]),
        ..quality(1)
    };
    assert!(draw(film, &half_air, 0).is_ok());
}

#[test]
fn a_scene_without_pieces_field_and_plane_is_still_a_picture() {
    let film = Copy::new();
    let text = std::fs::read_to_string(film.path("scene.json")).unwrap();
    let mut scene: serde_json::Value = serde_json::from_str(&text).unwrap();
    let objects = scene["objects"].as_array().unwrap().clone();
    scene["groups"] = serde_json::json!([]);
    for (names, there) in [(&["floor"][..], true), (&["still_box"], true), (&[], false)] {
        let keep = |object: &&serde_json::Value| names.contains(&object["name"].as_str().unwrap());
        scene["objects"] = objects.iter().filter(keep).cloned().collect();
        scene["film"] = serde_json::json!({});
        film.write("scene.json", &scene.to_string());
        let drawn = film.draw(24).unwrap();
        let ids = drawn.frame.layer("ids").unwrap().image().pixels();
        assert_eq!(
            ids.as_u32().unwrap().iter().any(|id| *id != 0),
            there,
            "{names:?}"
        );
    }
}

#[test]
fn the_list_of_shaders_does_not_depend_on_the_folder() {
    let film = Copy::new();
    let (scene, time) = fixture();
    let list = |folder: &Path| {
        let film = Film {
            scene: &scene,
            time: &time,
            folder,
            rows: None,
        };
        let quality = quality(1);
        let renderer = Renderer::new(&gpu(), film, &quality).unwrap();
        renderer.shaders().to_vec()
    };
    let here = list(Path::new(FOLDER));
    assert_eq!(here, list(film.0.path()));
    let has = |path: &str| here.iter().any(|(other, _)| other == path);
    for path in [
        "film/field.slang",
        "film/grey_stone.slang",
        "geometry/trace.slang",
        "look/light.slang",
        "core/hit.slang",
        "motion/arrival.slang",
    ] {
        assert!(has(path), "{path} is missing in {here:?}");
    }
    film.change("field.slang", "- 1.0,", "- 0.9,");
    assert_ne!(here, list(film.0.path()));
}

#[test]
fn a_reflection_may_show_what_the_camera_does_not_see() {
    let film = Copy::new();
    film.change(
        "scene.json",
        "\"material.plain\", \"values\": {\"colour\": [0.05, 0.05, 0.06], \"roughness\": [0.4]}",
        "\"material.water\"",
    );
    let text = std::fs::read_to_string(film.path("scene.json")).unwrap();
    let id = Name::new("still_box").unwrap().object_id().0;
    // the picture, and the pixels in which the camera sees the box itself
    let seen = |word: &str| {
        let changed = text.replacen(
            "\"name\": \"still_box\"",
            &format!("\"name\": \"still_box\", \"seen\": \"{word}\""),
            1,
        );
        film.write("scene.json", &changed);
        let drawn = film.draw(24).unwrap();
        let ids = drawn.frame.layer("ids").unwrap().image().pixels();
        let own = ids
            .as_u32()
            .unwrap()
            .chunks(2)
            .map(|i| i[0] == id)
            .collect::<Vec<_>>();
        (colour(&drawn).to_vec(), own)
    };
    let (both, direct, mirror) = (seen("both"), seen("direct"), seen("mirror"));
    let count = |own: &[bool]| own.iter().filter(|own| **own).count();
    assert!(count(&both.1) > 1000 && both.1 == direct.1);
    assert_eq!(count(&mirror.1), 0);
    // Below the box the water shows it with "both" and "mirror", and not with "direct".
    let (width, foot) = (270, both.1.iter().rposition(|own| *own).unwrap());
    let differ = |a: &[f32], b: &[f32]| {
        let below = 3 * (foot / width + 2) * width;
        let pairs = a[below..].iter().zip(&b[below..]);
        pairs.filter(|(a, b)| (*a - *b).abs() > 0.02).count()
    };
    println!(
        "water: direct {} mirror {}",
        differ(&both.0, &direct.0),
        differ(&both.0, &mirror.0)
    );
    assert!(differ(&both.0, &direct.0) > 300);
    assert!(differ(&both.0, &mirror.0) < differ(&both.0, &direct.0) / 4);
}

#[test]
fn a_film_draws_its_own_last_pass_and_changes_nothing_below_it() {
    let film = Copy::new();
    let plain = film.draw(24).unwrap();
    let use_it = |values: &str| {
        let own = format!("\"film\": {{\"picture\": \"own.slang\", {values}");
        film.change("scene.json", "\"film\": {", &own);
    };
    use_it("\"picture_values\": {\"dim\": 0.5}, ");
    let shader = |body: &str| {
        let text = format!(
            "import film;\nimport hit;\nimport finished;\nimport names;\n\
             float3 film_picture(uint2 pixel, FilmMoment moment)\n{{\n    {body}\n}}\n"
        );
        film.write("own.slang", &text);
    };
    let picture = |drawn: &Drawn| drawn.picture.pixels().as_f32().unwrap().to_vec();

    // handed through: bit for bit the picture of a film without a last pass
    shader("return pictureColour(int2(pixel));");
    let same = film.draw(24).unwrap();
    assert_eq!(picture(&same), picture(&plain));

    shader("return pictureColour(int2(pixel)) * filmValue(LOOK_DIM);");
    let dim = film.draw(24).unwrap();
    let pairs = picture(&dim).into_iter().zip(picture(&plain));
    assert!(pairs.into_iter().all(|(a, b)| (a - 0.5 * b).abs() < 1e-6));

    // the things and edges it reads: the still box is there, and has an outline
    shader(
        "float box = 0.0; for (uint i = 0; i < PICTURE_PARTS; i++) { Part p = picturePart(int2(pixel), i); \
         if (p.object == OBJECT_STILL_BOX) box += p.cover; } \
         return float3(box, pictureEdges(int2(pixel)).outline < 1.0 ? 1.0 : 0.0, 0.0);",
    );
    let read = picture(&film.draw(24).unwrap());
    let count = |channel: usize| read.chunks(3).filter(|c| c[channel] > 0.99).count();
    assert!(count(0) > 1000, "{}", count(0));
    assert!((200..20_000).contains(&count(1)), "{}", count(1));

    // a mistake names the film's file and its line
    shader("return no_such_thing;");
    let error = film.draw(24).err().unwrap();
    let place = error.place.expect("a place");
    assert!(place.file.ends_with("own.slang"), "{}", place.file);
    assert_eq!(place.line, 7);
}

#[test]
fn every_style_of_the_engine_draws() {
    let film = Copy::new();
    let text = std::fs::read_to_string(film.path("scene.json")).unwrap();
    let plain = film.draw(24).unwrap();
    for style in &rendom_look::styles::STYLES {
        let own = format!("\"film\": {{\"picture\": \"{}\", ", style.name);
        film.write("scene.json", &text.replacen("\"film\": {", &own, 1));
        let drawn = film.draw(24).unwrap();
        let all = drawn.picture.pixels().as_f32().unwrap();
        assert!(
            all.iter().all(|v| (0.0..=1.0).contains(v)),
            "{}",
            style.name
        );
        assert_ne!(
            all,
            plain.picture.pixels().as_f32().unwrap(),
            "{}",
            style.name
        );
    }
}

/// Two objects that copy one model, and many copies: the bodies lie on the card once.
#[test]
fn a_model_is_stored_once_for_all_who_copy_it() {
    let blades = serde_json::json!({"id": {"u32": [1, 2, 3]}, "rest_place": {"vec3": [[0, 0, 0.3], [0.1, 0, 0.2], [0, 0.1, 0.2]]},
        "full_size": {"vec3": [[0.1, 0.1, 0.6], [0.1, 0.1, 0.4], [0.1, 0.1, 0.4]]}});
    let gpu = gpu();
    let rows = |copies: u32, objects: usize| {
        let place: Vec<_> = (0..copies).map(|n| [n, 0, 0]).collect();
        let table = serde_json::json!({"id": {"u32": (1..=copies).collect::<Vec<_>>()}, "rest_place": {"vec3": place}});
        let field = |n: usize| {
            serde_json::json!({"name": format!("field_{n}"), "class": "wall", "size": [9, 9, 1], "at": [0, 9 * n, 0], "look": "green",
                "build": {"kind": "copies", "of": ["tuft"], "table": table}})
        };
        let scene = serde_json::json!({"schema": "rendom.scene/1", "name": "t", "frame": [9, 16], "seed": 3,
            "models": {"tuft": [{"name": "blades", "class": "wall", "size": [1, 1, 1], "at": [0, 0, 0], "look": "green",
                "build": {"kind": "pieces", "table": blades}}]},
            "objects": (0..objects).map(field).collect::<Vec<_>>(),
            "looks": {"green": {"kind": "material.plain"}},
            "shots": [{"name": "s", "from": 0, "to": 1, "camera": [{"at": 0, "pos": [0, -9, 1], "target": [0, 0, 1], "vfov": 38}]}]});
        let scene = Scene::read("scene.json", &scene.to_string()).unwrap();
        let shaders = Shaders::new(&gpu, std::path::Path::new("."));
        let world = World::new(&shaders, &scene).unwrap();
        world.rest.size() / size_of::<rendom_core::PieceRest>() as u64
    };
    assert_eq!(rows(1, 1), 1 + 3);
    assert_eq!(rows(1, 2), 2 + 3);
    assert_eq!(rows(500, 2), 1000 + 3);
}
