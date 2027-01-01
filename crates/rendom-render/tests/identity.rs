//! The identity of a frame: never wrongly current, and no more frames outdated than have to be.

mod common {
    pub mod film;
}

use common::film::{Film, film, with_screen, with_shaders};
use rendom_core::random;
use rendom_core::{Column, Digest, FilmTime, Table, Tick, time::sample_tick};
use rendom_gpu::{Device, DeviceOptions};
use rendom_render::{ENGINE, FrameInputs, Quality, Renderer};
use rendom_scene::{Build, Scene, state_at};
use rendom_sim::Bake;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{LazyLock, Mutex, MutexGuard};

/// A process has one device.
static GPU: LazyLock<Mutex<Device>> =
    LazyLock::new(|| Mutex::new(Device::new(DeviceOptions::default()).unwrap()));

/// A stored simulation that has begun before the film.
fn bake(text: &[u8]) -> Bake {
    Bake {
        digest: Digest::of(text),
        at: Tick(-1),
        end: Tick(9),
        objects: Vec::new(),
    }
}

fn gpu() -> MutexGuard<'static, Device> {
    GPU.lock().unwrap_or_else(|broken| broken.into_inner())
}

const TRACING: &str = "instances, rebuild, query";

fn quality(samples: u32) -> Quality {
    Quality {
        size: [36, 64],
        samples,
        ..Quality::named("draft").unwrap()
    }
}

fn inputs<'a>(
    scene: &'a Scene,
    time: &'a FilmTime,
    shaders: &'a [(String, Digest)],
    quality: &'a Quality,
) -> FrameInputs<'a> {
    FrameInputs {
        frame: 0,
        scene,
        time,
        shaders,
        quality,
        caches: &[],
        pictures: rendom_render::Pictures::none(),
        engine: ENGINE,
        tracing: TRACING,
    }
}

/// Identities without the card, as `--dry-run` calculates them.
fn plain(scene: &Value, time: &Value) -> Vec<Digest> {
    let scene = Scene::read("scene.json", &scene.to_string()).unwrap();
    let time = FilmTime::read("time.json", &time.to_string()).unwrap();
    let frames = time.rate.tick_to_frame(time.end) as u32;
    let quality = quality(4);
    inputs(&scene, &time, &[], &quality)
        .identities(0..frames)
        .unwrap()
}

fn outdated(before: &[Digest], after: &[Digest]) -> Vec<u32> {
    assert_eq!(before.len(), after.len());
    let pairs = before.iter().zip(after).enumerate();
    pairs
        .filter(|(_, (a, b))| a != b)
        .map(|(i, _)| i as u32)
        .collect()
}

mod identity {
    use super::*;

    struct Dice(u32);

    impl Dice {
        fn next(&mut self) -> u32 {
            self.0 += 1;
            random::of_element(0x1eab, self.0)
        }
        fn below(&mut self, count: usize) -> usize {
            self.next() as usize % count.max(1)
        }
        fn unit(&mut self) -> f64 {
            f64::from(random::unit(self.next()))
        }
        fn of<'a, T>(&mut self, list: &'a [T]) -> &'a T {
            &list[self.below(list.len())]
        }
    }

    /// Places of all numbers, words and switches below a value.
    fn leaves(value: &Value, path: &str, into: &mut Vec<String>) {
        match value {
            Value::Object(map) => {
                for (key, value) in map {
                    leaves(value, &format!("{path}/{key}"), into);
                }
            }
            Value::Array(list) => {
                for (i, value) in list.iter().enumerate() {
                    leaves(value, &format!("{path}/{i}"), into);
                }
            }
            Value::Null => {}
            _ => into.push(path.to_owned()),
        }
    }

    fn turn_number(dice: &mut Dice, value: &mut Value) {
        if let Some(whole) = value.as_i64() {
            let step = *dice.of(&[1, 1, 7, 400, 8_000]);
            let sign = if dice.below(2) == 0 { 1 } else { -1 };
            *value = json!(whole + sign * step);
            // where only 0 to 1 or a small number is allowed
            if whole.abs() <= 10 && dice.below(2) == 0 {
                *value = json!(whole as f64 + (dice.unit() - 0.5));
            }
        } else if let Some(x) = value.as_f64() {
            let by = *dice.of(&[1e-6, 1e-3, 0.05, 0.6]);
            *value = json!(x + (dice.unit() - 0.5) * by * x.abs().max(0.1));
        }
    }

    /// Changes something; says what. It may be nothing a film allows: then the film refuses it.
    fn change(dice: &mut Dice, film: &mut Film) -> String {
        let which = dice.below(17);
        let scene = &mut film.scene;
        let any = |dice: &mut Dice, scene: &mut Value, wanted: &dyn Fn(&str) -> bool| {
            let mut all = Vec::new();
            leaves(scene, "", &mut all);
            all.retain(|path| wanted(path) && scene.pointer(path).is_some_and(Value::is_number));
            if all.is_empty() {
                return "nothing".to_owned();
            }
            let path = dice.of(&all).clone();
            let value = scene.pointer_mut(&path).unwrap();
            let before = value.clone();
            turn_number(dice, value);
            format!("{path}: {before} to {value}")
        };
        match which {
            // a cell of a table; a column first, so that long ones are not asked more often
            0..=2 => {
                let mut columns = Vec::new();
                let objects = scene["objects"].as_array().unwrap().iter().enumerate();
                let objects = objects.map(|(o, object)| (format!("/objects/{o}"), object));
                let models = scene["models"].as_object().into_iter().flatten();
                let models = models.map(|(name, list)| (format!("/models/{name}/0"), &list[0]));
                for (place, object) in objects.chain(models) {
                    for part in ["table", "extra"] {
                        let Some(table) = object["build"][part].as_object() else {
                            continue;
                        };
                        columns.extend(table.keys().map(|c| format!("{place}/build/{part}/{c}/")));
                    }
                }
                let column = dice.of(&columns).clone();
                any(dice, scene, &|path| path.starts_with(&column))
            }
            3 => any(dice, scene, &|p| {
                (p.starts_with("/objects") || p.starts_with("/models")) && !p.contains("/build")
            }),
            4 => any(dice, scene, &|p| p.contains("/operators")),
            5 => any(dice, scene, &|p| p.starts_with("/looks")),
            // a value of a look that was not written before
            6 | 7 => {
                let names: Vec<String> = scene["looks"]
                    .as_object()
                    .unwrap()
                    .keys()
                    .cloned()
                    .collect();
                let name = dice.of(&names).clone();
                let look = &mut scene["looks"][&name];
                let knobs = rendom_look::knobs(look["kind"].as_str().unwrap());
                if knobs.is_empty() {
                    return "nothing".into();
                }
                let knob = dice.of(&knobs);
                let mut value = serde_json::to_value(&knob.default).unwrap();
                match value.as_array_mut() {
                    Some(three) => turn_number(dice, &mut three[0]),
                    None => turn_number(dice, &mut value),
                }
                if knob.unit == "0 or 1" {
                    value = json!(dice.below(2));
                }
                look["values"][knob.name.as_ref()] = value.clone();
                format!("{name}.{} = {value}", knob.name)
            }
            8 => any(dice, scene, &|p| p.starts_with("/tracks")),
            9 | 10 => any(dice, scene, &|p| p.starts_with("/shots")),
            11 | 12 => {
                let mut all = Vec::new();
                leaves(&film.time["strikes"], "/strikes", &mut all);
                let path = dice.of(&all).clone();
                let by = *dice.of(&[-24_000, -1_000, -40, -1, 1, 40, 1_000, 24_000]);
                let value = film.time.pointer_mut(&path).unwrap();
                *value = json!(value.as_i64().unwrap() + by);
                format!("{path} by {by}")
            }
            15 => match dice.below(4) {
                0 => {
                    let names: Vec<String> = film.pictures.keys().cloned().collect();
                    let name = dice.of(&names).clone();
                    film.pictures.insert(name.clone(), dice.next());
                    format!("picture {name}")
                }
                1 => {
                    let speed = json!(*dice.of(&[0.0, 0.4, 0.5, 1.0, 2.0]));
                    scene["looks"]["show"]["picture"][1]["speed"] = speed.clone();
                    format!("speed of the video {speed}")
                }
                2 => {
                    let start = json!(*dice.of(&["wall.hit", "wall.hit+0.2", "tower.up", "crash-0.1"]));
                    scene["looks"]["show"]["picture"][1]["start"] = start.clone();
                    format!("start of the video {start}")
                }
                _ => {
                    let (key, words) = *dice.of(&[("end", ["hold", "loop", "black"]), ("fit", ["fill", "whole", "fill"])]);
                    let word = json!(*dice.of(&words));
                    scene["looks"]["show"]["picture"][1][key] = word.clone();
                    format!("{key} of the video {word}")
                }
            },
            13 if film.files.len() > 1 => {
                let names = film.files.keys().filter(|name| name.ends_with(".slang"));
                let names: Vec<String> = names.cloned().collect();
                let name = dice.of(&names).clone();
                let text = film.files.get_mut(&name).unwrap();
                let (a, b) = text.split_once("0.").unwrap();
                *text = format!(
                    "{a}0.{}{}",
                    1 + dice.below(8),
                    b.trim_start_matches(|c: char| c.is_ascii_digit())
                );
                format!("shader {name}")
            }
            13 => {
                scene["seed"] = json!(dice.next());
                "seed".into()
            }
            14 => {
                let objects = scene["objects"].as_array_mut().unwrap();
                let (a, b) = (dice.below(objects.len()), dice.below(objects.len()));
                match dice.below(5) {
                    0 => {
                        objects.swap(a, b);
                        format!("objects {a} and {b} in another order")
                    }
                    1 => {
                        let casts = objects[a]["casts"].as_bool().unwrap_or(true);
                        objects[a]["casts"] = json!(!casts);
                        format!("casts of {}", objects[a]["name"])
                    }
                    2 => {
                        objects[a]["seen"] = json!(*dice.of(&["both", "direct", "mirror"]));
                        format!("seen of {}", objects[a]["name"])
                    }
                    3 => {
                        objects[a]["look"] = objects[b]["look"].clone();
                        format!("look of {}", objects[a]["name"])
                    }
                    _ => {
                        let gone = objects.remove(a);
                        format!("without {}", gone["name"])
                    }
                }
            }
            _ => match dice.below(5) {
                4 => {
                    let objects = scene["objects"].as_array_mut().unwrap();
                    let weeds = objects.iter_mut().find(|object| object["name"] == "weeds");
                    let Some(weeds) = weeds else { return "nothing".into() };
                    let operators = weeds["build"]["operators"].as_array_mut().unwrap();
                    match operators.len() {
                        1 => operators.push(json!({"name": "wind", "operator": "sway", "inputs": ["open"], "set": {"strength": 0.3}})),
                        _ => operators.truncate(1),
                    }
                    "wind in the weeds".into()
                }
                0 => {
                    let there = scene["film"]["picture"].is_string();
                    scene["film"]["picture"] = if there { Value::Null } else { json!("plates") };
                    format!("last pass {}", !there)
                }
                1 => {
                    let ease = json!(*dice.of(&["line", "hold", "smooth", "in", "out", "spline"]));
                    scene["shots"][0]["camera"][0]["ease"] = ease.clone();
                    format!("way of the camera {ease}")
                }
                2 => {
                    let ease = json!(*dice.of(&["line", "hold", "smooth"]));
                    scene["tracks"]["pane.glow"][1]["ease"] = ease.clone();
                    format!("way of a track {ease}")
                }
                _ => {
                    film.time["end"] = json!(144_000 + 8_000 * dice.below(2));
                    "end of the film".into()
                }
            },
        }
    }

    type Frames = Vec<(Vec<u8>, Digest)>;

    /// With `SAY=1` the test says why a film is refused.
    fn told<E: std::fmt::Debug>(error: E) {
        if std::env::var_os("SAY").is_some() {
            println!("{error:?}");
        }
    }

    /// Draws all frames. `None`: the film is refused.
    fn draw(gpu: &Device, film: &Film, folder: &Path, quality: &Quality) -> Option<Frames> {
        film.write(folder);
        let scene = Scene::read("scene.json", &film.scene.to_string()).ok()?;
        let time = FilmTime::read("time.json", &film.time.to_string()).ok()?;
        if !scene.check_time(&time).is_empty() {
            return None;
        }
        let show = rendom_render::Film {
            scene: &scene,
            time: &time,
            folder,
            rows: None,
        };
        let mut renderer = Renderer::new(gpu, show, quality).map_err(told).ok()?;
        let shaders = renderer.shaders().to_vec();
        let pictures = renderer.pictures();
        let identities = FrameInputs { pictures: &pictures, ..inputs(&scene, &time, &shaders, quality) }
            .identities(0..FRAMES)
            .ok()?;
        let mut all = Vec::new();
        // two frames under way at once, as in a film
        let mut before = None;
        for frame in 0..=FRAMES {
            let next = match frame < FRAMES {
                true => Some(renderer.start(frame).map_err(told).ok()?),
                false => None,
            };
            let Some(started) = std::mem::replace(&mut before, next) else {
                continue;
            };
            let drawn = renderer.finish(started).map_err(told).ok()?;
            let mut bytes = Vec::new();
            for name in ["color", "ids", "depth"] {
                bytes.extend(
                    drawn
                        .frame
                        .layer(name)
                        .unwrap()
                        .image()
                        .pixels()
                        .to_le_bytes(),
                );
            }
            bytes.extend(drawn.picture.pixels().to_le_bytes());
            all.push((bytes, identities[frame as usize - 1]));
        }
        Some(all)
    }

    const FRAMES: u32 = 18;

    #[test]
    fn a_film_with_shaders_of_its_own_and_copies_is_drawn() {
        let film = with_shaders();
        assert!(draw(&gpu(), &film, film.folder().path(), &quality(3)).is_some());
    }

    /// Each change goes on from the one before it, so that all kinds of films come up. 200 of them take about a minute.
    /// `CHANGES` asks for another number, `SEED` for others.
    #[test]
    fn no_frame_whose_pixels_change_keeps_its_identity() {
        let number =
            |name: &str, or: u32| std::env::var(name).map_or(or, |text| text.parse().unwrap());
        let (wanted, seed) = (number("CHANGES", 200), number("SEED", 0));
        let gpu = gpu();
        // one folder for all: a film that changes stays where it is, and its shaders are found compiled
        let folder = tempfile::tempdir().unwrap();
        let mut dice = Dice(seed.wrapping_mul(1_000_003));
        let (mut wrong, mut kinds) = (Vec::new(), BTreeMap::<&str, [usize; 3]>::new());
        let (mut done, mut refused) = (0, 0);
        // from the beginning again now and then, or the film wears out
        while done < wanted {
            let shaders = done / 20 % 3 == 2;
            let mut film = with_screen(if shaders { with_shaders() } else { film() });
            if done / 20 % 3 == 1 {
                film.scene["looks"]["finish"]["values"] = json!({"still": 1, "bake": 1});
                // a light that names a group, and turns
                film.scene["groups"] = json!([{"name": "pair", "members": ["tower", "box"]}]);
                film.scene["looks"]["lamp"] = json!({"kind": "light.spot", "lights": "pair", "values": {"strength": 2, "beam": 1}});
                film.scene["tracks"]["lamp.aside"] =
                    json!([{"at": 0.2, "value": -20}, {"at": 2.8, "value": 40}]);
            }
            let quality = quality(3);
            let mut before =
                draw(&gpu, &film, folder.path(), &quality).expect("the film as it is written");
            for _ in 0..20 {
                let (what, next, after) = loop {
                    let mut next = film.clone();
                    let what = change(&mut dice, &mut next);
                    if next == film {
                        continue;
                    }
                    match draw(&gpu, &next, folder.path(), &quality) {
                        Some(after) => break (what, next, after),
                        None => refused += 1,
                    }
                };
                let pairs = || before.iter().zip(&after);
                let needless = pairs().filter(|(a, b)| a.0 == b.0 && a.1 != b.1).count();
                if needless > 0 {
                    println!("{needless} frames without need: {what}");
                }
                let kind = if shaders { "with shaders" } else { "without" };
                let kind = kinds.entry(kind).or_default();
                for (frame, (a, b)) in pairs().enumerate() {
                    match (a.0 == b.0, a.1 == b.1) {
                        (false, true) => {
                            wrong.push(format!("change {done}, frame {frame}: {what}"))
                        }
                        (false, false) => kind[0] += 1,
                        (true, true) => kind[1] += 1,
                        (true, false) => kind[2] += 1,
                    }
                }
                (film, before) = (next, after);
                done += 1;
            }
        }
        println!("{done} changes, {refused} more were refused");
        for (kind, [new, kept, needless]) in kinds {
            println!(
                "{kind}: {new} frames changed, {kept} kept, {needless} outdated with the same pixels"
            );
        }
        assert!(
            wrong.is_empty(),
            "{} wrongly current:\n{}",
            wrong.len(),
            wrong.join("\n")
        );
    }

    /// Everything a frame shows, by the plain way: camera, tracks, and each piece that is there.
    fn shows(film: &Film, frame: u32) -> String {
        let scene = Scene::read("scene.json", &film.scene.to_string()).unwrap();
        let time = FilmTime::read("time.json", &film.time.to_string()).unwrap();
        let open = time.rate.frame_to_tick(frame.into());
        let first = state_at(&scene, &time.strikes, open).unwrap();
        let length = time.rate.shutter(frame.into(), first.shutter);
        let mut all = String::new();
        for sample in 0..4 {
            let tick = sample_tick(open, length.min(first.shot_end - open), sample);
            let state = state_at(&scene, &time.strikes, tick).unwrap();
            all += &format!("{:?} {:?}", state.camera, state.values);
            for object in &scene.objects {
                let now = object.pieces_at(&time.strikes, tick).unwrap();
                let there = now.iter().flatten().filter(|now| !now.size.contains(&0.0));
                there.for_each(|now| {
                    all += &format!("{:?} {:?} {:?}", now.place, now.turn, now.size)
                });
            }
        }
        all
    }

    /// The film has 6 frames a second; frame n is open from n / 6 s for a twelfth of a second. Three frames are half a
    /// second.
    #[test]
    fn a_moved_strike_outdates_exactly_the_frames_in_which_something_stands_elsewhere() {
        const THREE: i64 = 24_000;
        for (strike, by, named) in [
            // the first stone of the wall leaves at 0.45 s, the last lands at 0.75 s; now 0.95 and 1.25 s. Between
            // them it lay and waits now
            ("wall.hit", THREE, vec![3, 4, 5, 6, 7]),
            // the tower of the second shot grows from 1.2 to 1.5 s, now from 1.7 to 2.0 s
            ("tower.up", THREE, vec![7, 8, 9, 10, 11]),
            // stones break off at 2.0 s, now at 2.5 s, and fall until the end
            ("crash", THREE, vec![12, 13, 14, 15, 16, 17]),
            // by one frame only: the third, thrown up with 0.5 m/s from 1.1 m over its floor, falls for 0.53 s and lies
            // still at 2.54 s, now at 2.70 s; frame 17 opens at 2.83 s and shows the same in both films
            ("crash", 8_000, vec![12, 13, 14, 15, 16]),
            // the window flares from 1.2 to 1.4 s, now from 1.7 to 1.9 s; frame 9 is open from 1.5 to 1.58 s
            ("flare", THREE, vec![7, 8, 10, 11]),
            // the camera of the last shot goes from 2.1 to 2.3 s, now from 2.6 to 2.8 s; frame 17 opens at 2.83 s
            ("go", THREE, vec![13, 14, 15, 16]),
        ] {
            let before = film();
            let mut after = before.clone();
            let tick = after.time["strikes"][strike].as_i64().unwrap();
            after.time["strikes"][strike] = json!(tick + by);
            let elsewhere = |frame: &u32| shows(&before, *frame) != shows(&after, *frame);
            let elsewhere: Vec<u32> = (0..FRAMES).filter(elsewhere).collect();
            let found = outdated(
                &plain(&before.scene, &before.time),
                &plain(&after.scene, &after.time),
            );
            println!("{strike} by {by}: {found:?}");
            assert_eq!(elsewhere, named, "{strike}: what stands elsewhere");
            assert_eq!(found, named, "{strike}: what is outdated");
        }
    }

    #[test]
    fn a_look_of_one_shot_leaves_the_others_current() {
        let Film { scene, time, .. } = film();
        let first = plain(&scene, &time);
        let with = |change: &dyn Fn(&mut Value)| {
            let mut scene = scene.clone();
            change(&mut scene);
            outdated(&first, &plain(&scene, &time))
        };
        // the tower is born with the second shot, at frame 6
        let late: Vec<u32> = (6..FRAMES).collect();
        let look = with(&|s| s["looks"]["tower_stone"]["values"]["hew_depth"] = json!(0.01));
        assert_eq!(look, late);
        let place = with(&|s| s["objects"][3]["at"][0] = json!(1.31));
        assert_eq!(place, late);
        // where a piece comes from is of no use once it lies
        let start =
            with(&|s| s["objects"][1]["build"]["table"]["start_place"]["vec3"][0][0] = json!(-4.0));
        assert_eq!(start, (0..5).collect::<Vec<_>>());
        // a look that nothing is made of
        assert!(
            with(&|s| s["looks"]["nobody"] =
                json!({"kind": "material.slate", "values": {"snow": 0.2}}))
            .is_empty()
        );
        // what everything stands in the light of
        let lamp = with(&|s| s["looks"]["key"]["values"]["strength"] = json!(1.01));
        assert_eq!(lamp.len(), FRAMES as usize);
    }

    /// Dust that a strike raises is not there before it: another table, with other grains and more of them, leaves the
    /// frames before it as they are, on the card to the bit.
    #[test]
    fn dust_leaves_the_frames_before_its_first_strike_current() {
        let with = |grains: usize, throw: f32| {
            let mut film = film();
            let born: Vec<i32> = (0..grains).map(|n| 2_000 + 50 * n as i32).collect();
            let table = json!({
                "id": {"u32": (1..=grains).collect::<Vec<_>>()},
                "rest_place": {"vec3": (0..grains).map(|n| [0.02 * n as f32, 0.0, 0.5]).collect::<Vec<_>>()},
                "rest_radius": {"f32": vec![0.05; grains]},
                "born": {"i32": born},
                "throw": {"vec3": vec![[throw, -0.5, 1.0]; grains]},
                "lasts": {"f32": vec![1.0; grains]},
            });
            let objects = film.scene["objects"].as_array_mut().unwrap();
            objects.push(json!({"name": "smoke", "class": "free", "size": [9, 9, 9], "at": [0, 0, 1], "look": "smoke", "casts": false,
                "build": {"kind": "points", "table": table, "operators": [{"name": "puff", "operator": "puff", "set": {"at": 1.25}}]}}));
            film.scene["looks"]["smoke"] = json!({"kind": "material.dust", "values": {"glow": 2}});
            let folder = film.folder();
            draw(&gpu(), &film, folder.path(), &quality(4)).unwrap()
        };
        let (first, other) = (with(40, 1.0), with(70, -2.0));
        let rate = FilmTime::read("time.json", &film().time.to_string()).unwrap().rate;
        let strike = rate.tick_to_frame(Tick(62_000)) as usize;
        assert!(strike > 2 && strike + 2 < FRAMES as usize);
        for (frame, (a, b)) in first.iter().zip(&other).enumerate() {
            if frame < strike {
                assert!(a.1 == b.1, "frame {frame} is before the strike and stays current");
                assert!(a.0 == b.0, "frame {frame} shows it before its time");
            } else if frame > strike + 1 {
                assert!(a.1 != b.1 && a.0 != b.0, "frame {frame} shows the dust");
            }
        }
    }

    /// At the very tick at which a camera sets off it stands where it stood, and only the noise tells that it goes. With a
    /// closed shutter no other sample shows the way.
    #[test]
    fn a_camera_that_sets_off_is_another_frame() {
        let mut film = film();
        film.scene["looks"]["finish"]["values"] = json!({"still": 1});
        film.scene["shots"][1]["shutter"] = json!(0);
        let mut key = film.scene["shots"][1]["camera"][0].clone();
        key["at"] = json!(1.9);
        let keys = film.scene["shots"][1]["camera"].as_array_mut().unwrap();
        keys.push(key);
        let mut goes = film.clone();
        goes.scene["shots"][1]["camera"][1]["pos"][0] = json!(2.5);
        let found = outdated(
            &plain(&film.scene, &film.time),
            &plain(&goes.scene, &goes.time),
        );
        assert_eq!(found, [6, 7, 8, 9, 10, 11]);
        let gpu = gpu();
        let [rests, goes] =
            [film, goes].map(|film| draw(&gpu, &film, film.folder().path(), &quality(3)).unwrap());
        assert!(rests[6].0 != goes[6].0, "the noise is another one");
        assert!((0..6).chain(12..18).all(|i| rests[i].0 == goes[i].0));
    }

    #[test]
    fn words_and_order_change_nothing_and_the_way_of_calculating_everything() {
        let Film { scene, time, .. } = film();
        let first = plain(&scene, &time);
        let mut other = scene.clone();
        other["name"] = json!("another");
        other["groups"] = json!([{"name": "all", "members": ["wall", "tower"], "scale": 0.5}]);
        for object in other["objects"].as_array_mut().unwrap() {
            object["class"] = json!("free");
            object["size_reason"] = json!("a word about it");
        }
        other["objects"].as_array_mut().unwrap().reverse();
        let mut longer = time.clone();
        longer["strikes"]["nobody.asks"] = json!(5);
        // written with other spaces and the keys in another order
        let text = serde_json::to_string_pretty(&other).unwrap();
        let other: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(plain(&other, &longer), first);

        let read = Scene::read("scene.json", &scene.to_string()).unwrap();
        let time = FilmTime::read("time.json", &time.to_string()).unwrap();
        let quality = quality(4);
        let first = inputs(&read, &time, &[], &quality);
        let all = first.identities(0..FRAMES).unwrap();
        let finer = Quality {
            samples: 5,
            ..quality.clone()
        };
        let shaders = [("film/a.slang".to_owned(), Digest::of(b"a"))];
        let caches = [bake(b"a bake")];
        for other in [
            FrameInputs {
                engine: "0.1.0 another",
                ..first
            },
            FrameInputs {
                tracing: "instances, refit, query",
                ..first
            },
            FrameInputs {
                quality: &finer,
                ..first
            },
            FrameInputs {
                shaders: &shaders,
                ..first
            },
            FrameInputs {
                caches: &caches,
                ..first
            },
        ] {
            let other = other.identities(0..FRAMES).unwrap();
            assert_eq!(outdated(&all, &other).len(), FRAMES as usize);
        }
        // a frame asked for alone has the same, and no two are the same
        assert_eq!(first.identities(7..8).unwrap(), all[7..8]);
        assert_eq!(
            all.iter().collect::<std::collections::BTreeSet<_>>().len(),
            all.len()
        );
    }

    /// A stone that slides goes the way of its flight once more from the moment it met the ball. So a landing that is long
    /// over still says where it is, as long as it slides.
    #[test]
    fn who_walks_back_through_a_flight_hangs_on_it_also_after_the_landing() {
        let film = |way: &str| {
            json!({"schema": "rendom.scene/1", "name": "t", "frame": [9, 16], "seed": 3,
                "objects": [{"name": "stones", "class": "free", "size": [9, 9, 9], "at": [0, 0, 0], "look": "grey", "build": {"kind": "pieces",
                    "table": {"id": {"u32": [1, 2]}, "rest_place": {"vec3": [[0, 0, 1], [3, 0, 0]]}, "full_size": {"vec3": [[0.3, 0.3, 0.3], [0.2, 0.3, 0.3]]},
                              "fall_speed": {"vec3": [[-6, 0.2, 0], [-7, 0, 0.3]]}, "fall_after": {"i32": [0, 0]}, "tumble": {"vec3": [[0, 0, 0], [0, 1, 0]]}},
                    "operators": [
                        {"name": "fall", "operator": "fall", "set": {"at": 0, "floor": -9}},
                        {"name": "land", "operator": "strike", "inputs": ["fall"], "set": {"land": "hit", "flight": 0.2}},
                        {"name": "lead", "operator": "follow", "inputs": ["land"], "set": {"at": 0.25, "way": way, "size": [2, 2, 2], "lasts": 3}}]}}],
                "looks": {"grey": {"kind": "material.plain"}},
                "shots": [{"name": "s", "from": 0, "to": 2, "camera": [{"at": 0, "pos": [0, -20, 0], "target": [0, 0, 0], "vfov": 30}]}]})
        };
        let time = |hit: i64| json!({"rate": [24, 1], "end": 96_000, "strikes": {"hit": hit}});
        let changed = |way: &str| {
            let [before, after] = [24_000, 28_800].map(|hit| plain(&film(way), &time(hit)));
            outdated(&before, &after)
        };
        // frame 15 begins at tick 30,000: in both films the stones have landed
        assert_eq!(changed("slide").iter().filter(|frame| **frame >= 15).count(), 33);
        assert_eq!(changed("stop").iter().filter(|frame| **frame >= 15).count(), 33);
        // who only looks at the place of this moment does not care how it was reached
        assert_eq!(changed("clear").iter().filter(|frame| **frame >= 15).count(), 0);
        // and nobody cares before the flight begins, at 0.3 s and 0.4 s
        assert!(changed("clear").iter().all(|frame| *frame >= 7));
    }

    /// 1,500 frames, half of them with stones in the air, as many samples as a final.
    #[test]
    fn a_long_film_is_asked_in_seconds() {
        for (pieces, most) in [(3_000, 10.0), (100_000, 60.0)] {
            let Film {
                scene, mut time, ..
            } = film();
            let mut scene = Scene::read("scene.json", &scene.to_string()).unwrap();
            let some =
                |seed: usize| move |i: usize| ((i * 7919 + seed) % 100_003) as f32 * 0.00137 + 0.01;
            let vec3 = |seed: usize| {
                let row = |i| [some(seed)(i), some(seed + 1)(i), some(seed + 2)(i)];
                Column::Vec3((0..pieces).map(row).collect())
            };
            let table = Table::default()
                .with("id", Column::U32((0..pieces as u32).collect()))
                .with("rest_place", vec3(1))
                .with("full_size", vec3(4))
                .with("start_place", vec3(7))
                .with("spin", vec3(10))
                .with("lift", Column::F32((0..pieces).map(some(13)).collect()))
                .with(
                    "arrive",
                    Column::I32(
                        (0..pieces)
                            .map(|i| ((i as f32 / pieces as f32 - 1.0) * 1_440_000.0) as i32)
                            .collect(),
                    ),
                );
            let wall = scene
                .objects
                .iter_mut()
                .find(|o| o.name.as_str() == "wall")
                .unwrap();
            let Build::Pieces { table: old, .. } = &mut wall.build else {
                unreachable!()
            };
            *old = table;
            time["rate"] = json!([24, 1]);
            time["end"] = json!(3_000_000);
            time["strikes"]["wall.hit"] = json!(2_400_000);
            let shot = scene.shots.last_mut().unwrap();
            shot.to = rendom_core::When::tick(Tick(3_000_000));
            let time = FilmTime::read("time.json", &time.to_string()).unwrap();
            let quality = Quality::named("final").unwrap();
            let start = std::time::Instant::now();
            let all = inputs(&scene, &time, &[], &quality)
                .identities(0..1_500)
                .unwrap();
            let took = start.elapsed().as_secs_f64();
            println!("{pieces} pieces, {} frames: {took:.2} s", all.len());
            // Without optimisation the same takes many times longer and says nothing.
            assert!(cfg!(debug_assertions) || took < most, "{pieces}: {took} s");
        }
    }
}

/// Words count by what the file of their layer holds, by their edges and their depth, and not by the name of the file.
#[test]
fn words_count_by_what_their_layer_holds() {
    let mut own = film();
    let with = with_shaders();
    let objects = with.scene["objects"].as_array().unwrap();
    let title = objects.iter().find(|o| o["name"] == "title").unwrap();
    own.scene["objects"].as_array_mut().unwrap().push(title.clone());
    let at = own.scene["objects"].as_array().unwrap().len() - 1;
    let before = plain(&own.scene, &own.time);
    let after = |path: &str, value: Value| {
        let mut scene = own.scene.clone();
        *scene["objects"][at].pointer_mut(path).unwrap() = value;
        outdated(&before, &plain(&scene, &own.time)).len()
    };
    assert_eq!(after("/build/layer/file", json!("words/other.rdl")), 0);
    let all = before.len();
    let other = json!(Digest::of(b"other words"));
    assert_eq!(after("/build/layer/digest", other), all);
    assert_eq!(after("/build/bevel", json!(0.011)), all);
    assert_eq!(after("/size/1", json!(0.0)), all);
}

/// A named shape counts by its name, its seed and the values it has in the end; the same value said twice changes nothing.
#[test]
fn a_named_shape_counts_by_its_values() {
    let mut own = film();
    let rock = json!({"name": "crag", "class": "free", "size": [1, 1, 2], "at": [2, 1, 1], "look": "paint",
        "build": {"kind": "field", "shape": "rock", "set": {"sharp": 0.8}, "seed": 3}});
    own.scene["objects"].as_array_mut().unwrap().push(rock);
    let at = own.scene["objects"].as_array().unwrap().len() - 1;
    let before = plain(&own.scene, &own.time);
    let after = |path: &str, value: Value| {
        let mut scene = own.scene.clone();
        *scene["objects"][at].pointer_mut(path).unwrap() = value;
        outdated(&before, &plain(&scene, &own.time)).len()
    };
    // 11 faces is the default
    assert_eq!(after("/build/set", json!({"sharp": 0.8, "faces": 11})), 0);
    let all = before.len();
    assert_eq!(after("/build/set", json!({"sharp": 0.7})), all);
    assert_eq!(after("/build/seed", json!(4)), all);
    let mut dome = own.scene.clone();
    dome["objects"][at]["build"] = json!({"kind": "field", "shape": "dome", "seed": 3});
    assert_eq!(outdated(&before, &plain(&dome, &own.time)).len(), all);

    // What a layer holds counts, the name of its file does not.
    let layered = |file: &str, holds: &[u8]| {
        let mut scene = own.scene.clone();
        let values = json!([{"name": "deep", "range": [0, 1], "default": 0.1, "see": "how deep it is cut"}]);
        scene["film"]["shapes"] = json!([{"name": "relief", "about": "a cut sheet", "file": "relief.slang", "values": values, "layers": ["sheet"]}]);
        let sheet = json!({"file": file, "digest": Digest::of(holds)});
        scene["objects"][at]["build"] = json!({"kind": "field", "shape": "relief", "layers": {"sheet": sheet}});
        plain(&scene, &own.time)
    };
    let sheet = layered("a.exr", b"one");
    assert_eq!(outdated(&sheet, &layered("b.exr", b"one")).len(), 0);
    assert_eq!(outdated(&sheet, &layered("a.exr", b"two")).len(), all);

    // A track moves a value in the second of the three shots, and only there.
    let mut moved = own.scene.clone();
    let keys = json!([{"at": 0, "value": 0.8, "ease": "hold"}, {"at": 1.0, "value": 0.5, "ease": "hold"}, {"at": 2.0, "value": 0.8}]);
    moved["tracks"]["crag.sharp"] = keys.clone();
    let mut still = own.scene.clone();
    still["tracks"]["crag.sharp"] = json!([{"at": 0, "value": 0.8}]);
    let (still, moved) = (plain(&still, &own.time), plain(&moved, &own.time));
    let frames = outdated(&still, &moved);
    assert!(frames.iter().all(|frame| (5..=12).contains(frame)), "{frames:?}");
    assert!((6..12).all(|frame| frames.contains(&frame)), "{frames:?}");
}

/// A mesh counts by what its file holds, alone and in a model, and not by the name of the file.
#[test]
fn a_mesh_counts_by_what_its_file_holds() {
    let mut own = film();
    let mesh = json!({"kind": "mesh", "file": "stone.glb", "digest": Digest::of(b"stone")});
    let thing = |name: &str| json!({"name": name, "class": "free", "size": [1, 1, 2], "at": [0, 0, 1], "look": "paint", "build": mesh});
    let copies = json!({"kind": "copies", "of": ["lump"], "table": {"id": {"u32": [1]}, "rest_place": {"vec3": [[0, 0, 0]]}}});
    let mut set = thing("lumps");
    set["build"] = copies;
    own.scene["models"]["lump"] = json!([thing("lump_body")]);
    own.scene["objects"].as_array_mut().unwrap().extend([thing("pebble"), set]);
    let at = own.scene["objects"].as_array().unwrap().len() - 2;
    let before = plain(&own.scene, &own.time);
    for place in [format!("/objects/{at}/build"), "/models/lump/0/build".to_owned()] {
        let after = |key: &str, value: Value| {
            let mut scene = own.scene.clone();
            scene.pointer_mut(&place).unwrap()[key] = value;
            outdated(&before, &plain(&scene, &own.time)).len()
        };
        assert_eq!(after("file", json!("meshes/other.glb")), 0, "{place}");
        assert_eq!(after("digest", json!(Digest::of(b"other"))), before.len(), "{place}");
        // 6 frames a second, so one lasts 8,000 ticks: another moment changes the frames in which it begins, or in
        // which another form stands there
        let film = |ticks: Value| {
            let mut scene = own.scene.clone();
            scene.pointer_mut(&place).unwrap()["ticks"] = ticks;
            plain(&scene, &own.time)
        };
        let old = film(json!([0, 40_000, 80_000]));
        let other = outdated(&old, &film(json!([0, 56_000, 80_000])));
        assert!((5..7).all(|frame| other.contains(&frame)), "{place}: {other:?}");
        assert!(other.iter().all(|frame| (4..=7).contains(frame)), "{place}: {other:?}");
    }
}

/// Changing a skinned actor's pace or phase track only outdates frames where those tracks differ.
#[test]
fn a_skinned_mesh_outdates_only_frames_where_its_motion_changes() {
    let mut own = film();
    let mesh = json!({"kind": "mesh", "file": "walker.glb", "digest": Digest::of(b"walker")});
    let actor = json!({
        "name": "walker", "class": "free", "size": [1, 1, 2], "at": [0, 0, 1],
        "look": "paint", "build": mesh
    });
    own.scene["objects"].as_array_mut().unwrap().push(actor);

    let mut base = own.scene.clone();
    base["tracks"]["walker.pace"] = json!([{"at": 0, "value": 1.0}]);
    base["tracks"]["walker.phase"] = json!([{"at": 0, "value": 0.0}]);

    let mut shifted = base.clone();
    shifted["tracks"]["walker.phase"] = json!([
        {"at": 0, "value": 0.0, "ease": "hold"},
        {"at": 1.0, "value": 0.25, "ease": "hold"},
        {"at": 2.0, "value": 0.0}
    ]);
    let (before, after) = (plain(&base, &own.time), plain(&shifted, &own.time));
    let frames = outdated(&before, &after);
    assert!(frames.iter().all(|f| (5..=12).contains(f)), "{frames:?}");
    assert!((6..12).all(|f| frames.contains(&f)), "{frames:?}");
}
