//! Pictures out of files on a screen: the right one at each frame, upright, in its own colours, and in the identity of
//! exactly the frames that show it. All pictures are made here; each frame carries its number in black and white fields.

use rendom_core::{Digest, FilmTime, Tick};
use rendom_gpu::{Device, DeviceOptions};
use rendom_image::{ColorSpace, Extent2D, Image, PixelFormat};
use rendom_render::pictures::{LIST, LIST_SCHEMA, List};
use rendom_render::{Drawn, ENGINE, Film, FrameInputs, Pictures, Quality, Renderer};
use rendom_scene::Scene;
use serde_json::{Value, json};
use std::path::Path;
use std::sync::{LazyLock, Mutex, MutexGuard};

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

const WIDE: u32 = 90;
const HIGH: u32 = 160;
/// Colours of the lower half of each frame, four in a row.
const COLOURS: [[u8; 3]; 8] = [
    [200, 40, 30],
    [30, 160, 60],
    [40, 60, 190],
    [215, 215, 0],
    [30, 30, 30],
    [120, 120, 120],
    [215, 215, 215],
    [255, 255, 255],
];

/// In the upper half six fields, the bits of the number, the highest one on the left; the lower half holds the colours.
fn dot(number: u32, x: u32, y: u32) -> [u8; 3] {
    if y < HIGH / 2 {
        let bit = number >> (5 - x * 6 / WIDE) & 1;
        return [[20; 3], [220; 3]][bit as usize];
    }
    let row = (y - HIGH / 2) * 2 / (HIGH / 2);
    COLOURS[(row * 4 + x * 4 / WIDE) as usize]
}

fn write(path: &Path, number: u32) {
    let dots = (0..HIGH).flat_map(|y| (0..WIDE).flat_map(move |x| dot(number, x, y)));
    let size = Extent2D::new(WIDE, HIGH).unwrap();
    let image = Image::from_u8(size, PixelFormat::Rgb8, ColorSpace::Srgb, dots.collect()).unwrap();
    rendom_output::write_png(path, &image, Default::default()).unwrap();
}

/// A folder of frames with these numbers.
fn frames(folder: &Path, numbers: std::ops::Range<u32>, rate: [u32; 2]) {
    std::fs::create_dir_all(folder).unwrap();
    for (n, number) in numbers.clone().enumerate() {
        write(&folder.join(List::file(n as u32)), number);
    }
    let list = List {
        schema: LIST_SCHEMA.into(),
        rate,
        size: [WIDE, HIGH],
        count: numbers.len() as u32,
    };
    std::fs::write(folder.join(LIST), serde_json::to_string(&list).unwrap()).unwrap();
}

/// A dark hall with a wet floor and a screen that fills most of the picture, seen straight. Two seconds.
fn hall(picture: Value) -> Value {
    json!({"schema": "rendom.scene/1", "name": "t", "frame": [9, 16], "seed": 3,
        "objects": [
            {"name": "floor", "class": "lake", "size": [60, 60, 0.2], "at": [0, 0, -0.1], "look": "floor", "build": {"kind": "plane"}},
            {"name": "stone", "class": "wall", "size": [0.6, 0.6, 0.6], "at": [-1.2, -1.5, 0.3], "look": "stone"},
            {"name": "screen", "class": "free", "size": [4.5, 0.2, 8], "at": [0, 0, 4.5], "look": "film"}],
        "looks": {
            "floor": {"kind": "material.water", "values": {"ripple_height": 0, "roughness": 0.05}},
            "stone": {"kind": "material.slate"},
            "film": {"kind": "material.screen", "picture": picture},
            "finish": {"kind": "picture.finish", "values": {"grain": 0, "bloom": 0}}},
        "shots": [{"name": "s", "from": 0, "to": 4, "shutter": 0.5,
            "camera": [{"at": 0, "pos": [0, -12, 4.2], "target": [0, 0, 4.2], "vfov": 45, "focus": 12}]}]})
}

fn time(rate: u32) -> FilmTime {
    let time = json!({"rate": [rate, 1], "end": 96000, "strikes": {"hit": 24000}});
    FilmTime::read("time.json", &time.to_string()).unwrap()
}

fn quality(samples: u32) -> Quality {
    Quality {
        size: [180, 320],
        samples,
        ..Quality::named("draft").unwrap()
    }
}

fn read(scene: &Value) -> Scene {
    Scene::read("scene.json", &scene.to_string()).unwrap()
}

fn draw(scene: &Value, time: &FilmTime, folder: &Path, samples: u32, numbers: &[u32]) -> Vec<Drawn> {
    let scene = read(scene);
    let film = Film {
        scene: &scene,
        time,
        folder,
        rows: None,
    };
    let quality = quality(samples);
    let gpu = gpu();
    let mut renderer = Renderer::new(&gpu, film, &quality).unwrap();
    let draw = numbers.iter().map(|frame| {
        let started = renderer.start(*frame).unwrap();
        renderer.finish(started).unwrap()
    });
    draw.collect()
}

/// The mean of 5 x 5 dots of the finished picture around a point of the screen, 0 to 1 from its top left, in bytes.
fn seen(drawn: &Drawn, u: f32, v: f32) -> [f32; 3] {
    let all = drawn.picture.pixels().as_f32().unwrap();
    let each = all.len() / (180 * 320);
    // the front of the screen lies 11.9 m away, and 45 degrees are the height of the picture
    let metre = 320.0 / (2.0 * 11.9 * 22.5f32.to_radians().tan());
    let (x, z) = ((u - 0.5) * 4.5, 8.5 - v * 8.0 - 4.2);
    let (x, y) = ((90.0 + x * metre) as usize, (160.0 - z * metre) as usize);
    let mut sum = [0.0; 3];
    for (dx, dy) in (0..5).flat_map(|dx| (0..5).map(move |dy| (dx, dy))) {
        let at = ((y + dy - 2) * 180 + x + dx - 2) * each;
        (0..3).for_each(|i| sum[i] += all[at + i] * 255.0 / 25.0);
    }
    sum
}

/// The number of the frame that is seen.
fn number(drawn: &Drawn) -> u32 {
    (0..6).fold(0, |sum, bit| {
        let light = seen(drawn, (bit as f32 + 0.5) / 6.0, 0.25)[1];
        assert!(!(60.0..180.0).contains(&light), "neither black nor white: {light}");
        sum * 2 + u32::from(light > 120.0)
    })
}

fn bits(drawn: &Drawn) -> Vec<u32> {
    let linear = drawn.frame.color().unwrap().image().pixels();
    let all = linear.as_f32().unwrap().iter();
    all.chain(drawn.picture.pixels().as_f32().unwrap()).map(|x| x.to_bits()).collect()
}

/// Which frame of the source is chosen, without a card: the same rate, a slower film, a later start, all ends.
#[test]
fn each_moment_has_its_frame() {
    let folder = tempfile::tempdir().unwrap();
    frames(&folder.path().join("a"), 0..12, [24, 1]);
    frames(&folder.path().join("b"), 12..24, [12, 1]);
    write(&folder.path().join("still.png"), 1);
    let ask = |picture: Value, rate: u32| -> Vec<Option<(String, u32)>> {
        let scene = read(&hall(picture));
        let time = time(rate);
        let pictures = Pictures::open(&scene, folder.path()).unwrap();
        let look = &scene.looks.values().find(|l| !l.picture.is_empty()).unwrap().picture;
        let of = |frame: i64| pictures.shown(look, &time.strikes, time.rate.frame_to_tick(frame)).unwrap().frame;
        (0..i64::from(rate)).map(|frame| of(frame).map(|(p, n)| (p.source.clone(), n))).collect()
    };
    let plain = |all: Vec<Option<(String, u32)>>| -> Vec<i32> {
        all.into_iter().map(|one| one.map_or(-1, |one| one.1 as i32)).collect()
    };
    // each once, then the last one stays
    let all = plain(ask(json!({"source": "a"}), 24));
    assert_eq!(all, (0..24).map(|n: i32| n.min(11)).collect::<Vec<_>>());
    let all = plain(ask(json!({"source": "a", "end": "loop"}), 24));
    assert_eq!(all, (0..24).map(|n| n % 12).collect::<Vec<_>>());
    let all = plain(ask(json!({"source": "a", "end": "black", "start": 0.125}), 24));
    assert_eq!(all, (0..24).map(|n| if (3..15).contains(&n) { n - 3 } else { -1 }).collect::<Vec<_>>());
    let all = plain(ask(json!({"source": "a", "speed": 0.5}), 24));
    assert_eq!(all, (0..24).map(|n| n / 2).collect::<Vec<_>>());
    // 30 frames of film for 24 of the source: every fourth one is seen twice
    let all = plain(ask(json!({"source": "a"}), 30));
    assert_eq!(all, (0..30).map(|n: i32| (n * 24 / 30).min(11)).collect::<Vec<_>>());
    // a hard cut at the strike, which is frame 12
    let all = ask(json!([{"source": "a"}, {"source": "b", "start": "hit"}]), 24);
    let wanted = |n: u32| Some(if n < 12 { ("a".to_owned(), n) } else { ("b".to_owned(), (n - 12) / 2) });
    assert_eq!(all, (0..24).map(wanted).collect::<Vec<_>>());
    assert!(ask(json!({"source": "still.png"}), 24).iter().all(|one| one == &Some(("still.png".to_owned(), 0))));
}

/// A changed picture outdates the frames that show it and no other; how it was chosen does not count, nor its path.
#[test]
fn a_frame_counts_the_picture_it_shows() {
    let folder = tempfile::tempdir().unwrap();
    frames(&folder.path().join("a"), 0..24, [24, 1]);
    let time = time(24);
    let of = |picture: Value| -> Vec<Digest> {
        let scene = read(&hall(picture));
        let pictures = Pictures::open(&scene, folder.path()).unwrap();
        let quality = quality(4);
        let inputs = FrameInputs {
            frame: 0,
            scene: &scene,
            time: &time,
            shaders: &[],
            quality: &quality,
            caches: &[],
            pictures: &pictures,
            engine: ENGINE,
            tracing: "",
        };
        inputs.identities(0..48).unwrap()
    };
    let differ = |a: &[Digest], b: &[Digest]| -> Vec<usize> { (0..48).filter(|i| a[*i] != b[*i]).collect() };
    let first = of(json!({"source": "a"}));
    write(&folder.path().join("a").join(List::file(7)), 63);
    let changed = of(json!({"source": "a"}));
    assert_eq!(differ(&first, &changed), [7]);
    // the same content under another name and with a start is the same picture
    frames(&folder.path().join("b"), 1..24, [24, 1]);
    write(&folder.path().join("b").join(List::file(6)), 63);
    let moved = of(json!([{"source": "a", "speed": 0}, {"source": "b", "start": 1.0 / 24.0}]));
    assert_eq!(differ(&changed, &moved), Vec::<usize>::new());
    // the last frame stays, so changing it outdates all that follow
    write(&folder.path().join("a").join(List::file(23)), 62);
    assert_eq!(differ(&changed, &of(json!({"source": "a"}))), (23..48).collect::<Vec<_>>());
    assert_eq!(differ(&changed, &of(json!({"source": "a", "fit": "whole"}))).len(), 48);
}

#[test]
fn what_is_missing_is_named() {
    let folder = tempfile::tempdir().unwrap();
    let scene = read(&hall(json!({"source": "a"})));
    let open = || Pictures::open(&scene, folder.path()).err().map(|e| (e.code, e.message, e.next));
    let (code, message, next) = open().unwrap();
    assert_eq!(code, "picture.missing");
    assert!(message.contains("\"film\"") && message.contains("\"a\""), "{message}");
    assert!(next.starts_with("rendom screen "), "{next}");
    frames(&folder.path().join("a"), 0..5, [24, 1]);
    assert!(open().is_none());
    std::fs::remove_file(folder.path().join("a").join(List::file(3))).unwrap();
    let (code, message, _) = open().unwrap();
    assert_eq!(code, "picture.missing");
    assert!(message.contains("a/000004.png"), "{message}");
    let two = json!([{"source": "a"}, {"source": "a", "start": "nowhere"}]);
    assert!(read(&hall(two)).check_time(&time(24)).iter().any(|e| e.message.contains("nowhere")));
}

/// Frame n of the film shows frame n of the source, upright; drawn alone or in a row, with the memory of light and the
/// bake turned on, it is the same to the bit.
#[test]
fn frame_n_shows_frame_n_and_remembers_no_other() {
    let folder = tempfile::tempdir().unwrap();
    frames(&folder.path().join("a"), 0..24, [24, 1]);
    let mut scene = hall(json!({"source": "a"}));
    scene["looks"]["finish"]["values"] = json!({"grain": 0, "bloom": 0, "still": 1, "bake": 1});
    let time = time(24);
    let all: Vec<u32> = (0..26).collect();
    let row = draw(&scene, &time, folder.path(), 3, &all);
    for (n, drawn) in row.iter().enumerate() {
        assert_eq!(number(drawn), (n as u32).min(23));
    }
    // a frame after one that shows the same may read what that one has kept
    for one in [0, 9, 23, 25] {
        let alone = draw(&scene, &time, folder.path(), 3, &[one]);
        assert!(bits(&alone[0]) == bits(&row[one as usize]), "frame {one} drawn alone is another one");
    }
    let back = draw(&scene, &time, folder.path(), 3, &[12, 5]);
    assert!(bits(&back[1]) == bits(&row[5]), "frame 5 after frame 12 is another one");
}

/// The colours of the source come out of the finish as they went in, up to bytes of about 215; white stays a little
/// below white.
#[test]
fn colours_come_out_as_they_are() {
    let folder = tempfile::tempdir().unwrap();
    write(&folder.path().join("still.png"), 0b101010);
    for contrast in [1.22, 1.6] {
        let mut scene = hall(json!({"source": "still.png"}));
        scene["looks"]["finish"]["values"]["contrast"] = json!(contrast);
        let drawn = &draw(&scene, &time(24), folder.path(), 16, &[0])[0];
        assert_eq!(number(drawn), 0b101010);
        for (i, wanted) in COLOURS.iter().enumerate() {
            let (u, v) = ((i % 4) as f32 / 4.0 + 0.125, 0.5 + (i / 4) as f32 / 4.0 + 0.125);
            let got = seen(drawn, u, v);
            println!("{wanted:?} comes out as {got:.1?}");
            if i < 7 {
                assert!((0..3).all(|c| (got[c] - f32::from(wanted[c])).abs() < 1.0), "{wanted:?}: {got:?}");
            } else {
                assert!(got.iter().all(|c| (225.0..245.0).contains(c)), "{got:?}");
            }
        }
    }
}

/// Seen from the side and from far away the picture is there, its middle as bright as near by, and it does not flicker
/// while the camera goes slowly.
#[test]
fn far_and_from_the_side_it_stands_still() {
    let folder = tempfile::tempdir().unwrap();
    // fine stripes, the worst that can happen to a small picture
    let dots = (0..512u32).flat_map(|y| (0..512u32).flat_map(move |x| [if (x + y) % 2 == 0 { 210u8 } else { 10 }; 3]));
    let size = Extent2D::new(512, 512).unwrap();
    let image = Image::from_u8(size, PixelFormat::Rgb8, ColorSpace::Srgb, dots.collect()).unwrap();
    rendom_output::write_png(&folder.path().join("fine.png"), &image, Default::default()).unwrap();
    // half the light of 210 and 10
    let light = |x: f32| rendom_image::srgb_to_linear(x / 255.0);
    let mean = rendom_image::linear_to_srgb((light(210.0) + light(10.0)) / 2.0) * 255.0;
    let mut scene = hall(json!({"source": "fine.png"}));
    scene["shots"][0]["camera"] = json!([
        {"at": 0, "pos": [30, -9, 4.2], "target": [0, 0, 4.2], "vfov": 12, "focus": 30},
        {"at": 2, "pos": [30.5, -8, 4.2], "target": [0, 0, 4.2], "vfov": 12, "focus": 30}]);
    let all = draw(&scene, &time(24), folder.path(), 16, &(0..24).collect::<Vec<_>>());
    let middle = |drawn: &Drawn| {
        let dots = drawn.picture.pixels().as_f32().unwrap();
        let each = dots.len() / (180 * 320);
        let around = (150..170).flat_map(|y| (85..95).map(move |x| (y * 180 + x) * each + 1));
        let values: Vec<f32> = around.map(|at| dots[at] * 255.0).collect();
        let mean = values.iter().sum::<f32>() / values.len() as f32;
        let off = values.iter().map(|v| (v - mean).abs()).fold(0.0, f32::max);
        (mean, off)
    };
    for (n, drawn) in all.iter().enumerate() {
        let (got, off) = middle(drawn);
        assert!((got - mean).abs() < 5.0 && off < 6.0, "frame {n}: {got} is not {mean}, or uneven by {off}");
    }
}

/// The two halves of a screen carry the picture on, also when one of them has moved away.
#[test]
fn parts_take_their_piece_of_the_picture_along() {
    let folder = tempfile::tempdir().unwrap();
    write(&folder.path().join("still.png"), 0b110010);
    let whole = hall(json!({"source": "still.png"}));
    let mut parts = whole.clone();
    parts["objects"][2]["build"] = json!({"kind": "pieces", "table": {"id": {"u32": [1, 2]},
        "rest_place": {"vec3": [[-1, 0, 0], [1.25, 0, 0]]}, "full_size": {"vec3": [[2.5, 0.2, 8], [2, 0.2, 8]]},
        "anchor_place": {"vec3": [[1, 0, -4], [-1.25, 0, -4]]}}});
    let one = &draw(&whole, &time(24), folder.path(), 8, &[0])[0];
    let two = &draw(&parts, &time(24), folder.path(), 8, &[0])[0];
    for (u, v) in [(0.08, 0.2), (0.3, 0.2), (0.7, 0.2), (0.92, 0.2), (0.12, 0.62), (0.4, 0.62), (0.62, 0.9), (0.88, 0.62)] {
        let (a, b) = (seen(one, u, v), seen(two, u, v));
        assert!((0..3).all(|c| (a[c] - b[c]).abs() < 1.5), "at {u}, {v}: {a:?} and {b:?}");
    }
    assert_eq!(number(two), 0b110010);
}

/// A screen in a model shows its picture in every copy, whatever the copy's size and place.
#[test]
fn a_copy_of_a_model_shows_the_picture_too() {
    let folder = tempfile::tempdir().unwrap();
    write(&folder.path().join("still.png"), 0b101100);
    let whole = hall(json!({"source": "still.png"}));
    let mut copies = whole.clone();
    copies["models"] = json!({"set": [{"name": "glass", "class": "free", "size": [2.25, 0.1, 4], "at": [0, 0, 2], "look": "film"}]});
    copies["objects"][2]["look"] = json!("stone");
    copies["objects"][2]["build"] = json!({"kind": "copies", "of": ["set"], "table": {"id": {"u32": [1, 2]},
        "rest_place": {"vec3": [[0, 0, -4], [9, 3, -4]]}, "scale": {"f32": [2, 0.7]}}});
    let one = &draw(&whole, &time(24), folder.path(), 8, &[0])[0];
    let two = &draw(&copies, &time(24), folder.path(), 8, &[0])[0];
    for (u, v) in [(0.08, 0.2), (0.4, 0.2), (0.92, 0.2), (0.12, 0.62), (0.62, 0.9), (0.88, 0.62)] {
        let (a, b) = (seen(one, u, v), seen(two, u, v));
        assert!((0..3).all(|c| (a[c] - b[c]).abs() < 1.5), "at {u}, {v}: {a:?} and {b:?}");
    }
    assert_eq!(number(two), 0b101100);
}

/// The mean of the linear light in a part of the picture, given in shares of its width and height.
fn light(drawn: &Drawn, x: [f32; 2], y: [f32; 2]) -> [f32; 3] {
    let all = drawn.frame.color().unwrap().image().pixels().as_f32().unwrap();
    let each = all.len() / (180 * 320);
    let dots = |part: [f32; 2], of: f32| (part[0] * of) as usize..(part[1] * of) as usize;
    let (mut sum, mut count) = ([0.0; 3], 0.0);
    for (x, y) in dots(y, 320.0).flat_map(|y| dots(x, 180.0).map(move |x| (x, y))) {
        (0..3).for_each(|i| sum[i] += all[(y * 180 + x) * each + i]);
        count += 1.0;
    }
    sum.map(|sum| sum / count)
}

/// The light of the screen comes from its picture: red falls on the side where the picture is red, it goes when the
/// picture goes, and it is as strong as that of the shining face itself, followed by chance without any lamp.
#[test]
fn its_light_is_that_of_the_picture() {
    let folder = tempfile::tempdir().unwrap();
    let paint = |name: &str, left: [u8; 3], right: [u8; 3]| {
        let dots = (0..64 * 64).flat_map(|i| if i % 64 < 32 { left } else { right });
        let size = Extent2D::new(64, 64).unwrap();
        let image = Image::from_u8(size, PixelFormat::Rgb8, ColorSpace::Srgb, dots.collect()).unwrap();
        rendom_output::write_png(&folder.path().join(name), &image, Default::default()).unwrap();
    };
    paint("a.png", [200, 20, 20], [20, 20, 200]);
    paint("b.png", [20, 20, 200], [200, 20, 20]);
    // a screen seen from behind its edge would light nothing there; the camera looks at a pale wall opposite of it
    let scene = |picture: &str, cast: f32| {
        json!({"schema": "rendom.scene/1", "name": "t", "frame": [9, 16], "seed": 3,
            "objects": [
                {"name": "wall", "class": "free", "size": [8, 0.2, 12], "at": [0, -4, 6], "look": "pale"},
                {"name": "screen", "class": "free", "size": [4, 0.2, 4], "at": [0, 0, 6], "look": "film"}],
            "looks": {
                "pale": {"kind": "material.plain", "values": {"colour": [0.6, 0.6, 0.6], "roughness": 1, "chalk": 0, "mirror": 0}},
                "film": {"kind": "material.screen", "picture": {"source": picture}, "values": {"cast": cast, "gloss": 0}},
                "finish": {"kind": "picture.finish", "values": {"dots": 1000, "bounces": 1}},
                "sky": {"kind": "light.sky", "values": {"low": [0, 0, 0], "high": [0, 0, 0]}}},
            "shots": [{"name": "s", "from": 0, "to": 2, "shutter": 0,
                "camera": [{"at": 0, "pos": [0, -0.3, 6], "target": [0, -4, 6], "vfov": 80, "focus": 4}]}]})
    };
    let of = |picture: &str, cast: f32, samples: u32| draw(&scene(picture, cast), &time(24), folder.path(), samples, &[0]).remove(0);
    // the camera looks back, so the left of the screen is on its right
    let [left, right] = [[0.05, 0.45], [0.55, 0.95]];
    let lamps = of("a.png", 1.0, 32);
    let (blue, red) = (light(&lamps, left, [0.3, 0.7]), light(&lamps, right, [0.3, 0.7]));
    assert!(red[0] > 1.1 * blue[0] && blue[2] > 1.1 * red[2], "{red:?} {blue:?}");
    let chance = of("a.png", 0.0, 256);
    for (x, y) in [(left, [0.3, 0.7]), (right, [0.3, 0.7]), (left, [0.0, 0.2]), (right, [0.8, 1.0])] {
        let (a, b) = (light(&lamps, x, y), light(&chance, x, y));
        println!("lamps {a:?}, chance {b:?}");
        assert!([0, 2].iter().all(|i| (a[*i] / b[*i] - 1.0).abs() < 0.03), "{a:?} is not {b:?}");
    }
    // the picture changes, and the light with it
    let other = of("b.png", 1.0, 32);
    let (a, b) = (light(&other, left, [0.3, 0.7]), light(&other, right, [0.3, 0.7]));
    assert!((a[0] / red[0] - 1.0).abs() < 0.03 && (b[2] / blue[2] - 1.0).abs() < 0.03);
    let twice = light(&of("a.png", 2.0, 32), left, [0.3, 0.7]);
    assert!((twice[2] / blue[2] - 2.0).abs() < 0.05, "{twice:?} is not twice {blue:?}");
}

/// A file that changes between the identity of a frame and the drawing of it is refused.
#[test]
fn a_picture_that_changes_meanwhile_is_refused() {
    let folder = tempfile::tempdir().unwrap();
    frames(&folder.path().join("a"), 0..3, [24, 1]);
    let (scene, time, quality) = (read(&hall(json!({"source": "a"}))), time(24), quality(1));
    let film = Film {
        scene: &scene,
        time: &time,
        folder: folder.path(),
        rows: None,
    };
    let gpu = gpu();
    let mut renderer = Renderer::new(&gpu, film, &quality).unwrap();
    let look = scene.looks.values().find(|l| !l.picture.is_empty()).unwrap();
    let second = time.rate.frame_to_tick(1);
    renderer.pictures().digest(&look.picture, &time.strikes, second).unwrap();
    write(&folder.path().join("a").join(List::file(1)), 40);
    let started = renderer.start(0).unwrap();
    renderer.finish(started).unwrap();
    assert_eq!(renderer.start(1).err().unwrap().code, "picture.changed");
    assert!(second > Tick(0));
}
