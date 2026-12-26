//! The colours of a file of triangles in a whole frame: materials, pictures, parts with other looks, corners.

use rendom_core::{Digest, Error, FilmTime};
use rendom_gpu::{Device, DeviceOptions};
use rendom_render::{Drawn, Film, Quality, Renderer};
use rendom_scene::Scene;
use serde_json::{Value, json};
use std::path::Path;
use std::sync::LazyLock;

static GPU: LazyLock<Device> =
    LazyLock::new(|| Device::new(DeviceOptions { validation: true, ..Default::default() }).unwrap());

/// A board that stands: on its left half a picture of 2 x 2 dots, four times each way, on its right half green paint and,
/// if `corners` is there, colours at its corners. Two metres wide, one high.
fn board(corners: Option<[f32; 3]>) -> Vec<u8> {
    let (mut data, mut views, mut accessors) = (Vec::<u8>::new(), Vec::new(), Vec::new());
    let mut add = |values: Vec<u8>, count: usize, kind: &str, number: u32| {
        views.push(json!({"buffer": 0, "byteOffset": data.len(), "byteLength": values.len()}));
        data.extend(values);
        data.resize(data.len().next_multiple_of(4), 0);
        accessors.push(json!({"bufferView": views.len() - 1, "componentType": number, "count": count, "type": kind,
            "min": [-9, -9, -9], "max": [9, 9, 9]}));
        accessors.len() - 1
    };
    let floats = |all: &[f32]| all.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let list = add([0u16, 1, 2, 0, 2, 3].iter().flat_map(|n| n.to_le_bytes()).collect(), 6, "SCALAR", 5123);
    let mut half = |left: f32| {
        // Y is up in a file, and its front looks to +Z
        let places = add(floats(&[left, 0.0, 0.0, left + 1.0, 0.0, 0.0, left + 1.0, 1.0, 0.0, left, 1.0, 0.0]), 4, "VEC3", 5126);
        let normals = add(floats(&[0.0, 0.0, 1.0].repeat(4)), 4, "VEC3", 5126);
        let uv = add(floats(&[0.0, 4.0, 4.0, 4.0, 4.0, 0.0, 0.0, 0.0]), 4, "VEC2", 5126);
        json!({"attributes": {"POSITION": places, "NORMAL": normals, "TEXCOORD_0": uv}, "indices": list})
    };
    let (mut left, mut right) = (half(-1.0), half(0.0));
    if let Some(corner) = corners {
        right["attributes"]["COLOR_0"] = json!(add(floats(&corner.repeat(4)), 4, "VEC3", 5126));
    }
    left["material"] = json!(0);
    right["material"] = json!(1);
    let dots = [[255u8, 0, 0], [0, 0, 255], [0, 0, 255], [255, 0, 0]].concat();
    let size = rendom_image::Extent2D::new(2, 2).unwrap();
    let (format, space) = (rendom_image::PixelFormat::Rgb8, rendom_image::ColorSpace::Srgb);
    let image = rendom_image::Image::from_u8(size, format, space, dots).unwrap();
    let folder = tempfile::tempdir().unwrap();
    rendom_output::write_png(&folder.path().join("dots.png"), &image, Default::default()).unwrap();
    let png = std::fs::read(folder.path().join("dots.png")).unwrap();
    add(png, 1, "SCALAR", 5121);
    accessors.pop();
    let text = json!({"asset": {"version": "2.0"}, "nodes": [{"name": "Left", "mesh": 0}, {"name": "Right", "mesh": 1}],
        "meshes": [{"primitives": [left]}, {"primitives": [right]}],
        "materials": [
            {"name": "Checks", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0}},
            {"name": "Paint", "pbrMetallicRoughness": {"baseColorFactor": [0.1, 0.4, 0.1, 1], "metallicFactor": 0}}],
        "textures": [{"source": 0}], "images": [{"bufferView": views.len() - 1, "mimeType": "image/png"}],
        "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": data.len()}]});
    let mut text = serde_json::to_vec(&text).unwrap();
    text.resize(text.len().next_multiple_of(4), b' ');
    let mut file = b"glTF".to_vec();
    for n in [2, (28 + text.len() + data.len()) as u32, text.len() as u32] {
        file.extend(n.to_le_bytes());
    }
    file.extend(b"JSON");
    file.extend(text);
    file.extend((data.len() as u32).to_le_bytes());
    file.extend(b"BIN\0");
    file.extend(data);
    file
}

/// The board in even light from everywhere, seen straight from the front out of this distance.
fn draw(file: &[u8], far: f32, change: impl Fn(&mut Value)) -> Result<Drawn, Error> {
    draw_with(file, far, &[], change)
}

/// The same with more files in the folder of the film.
fn draw_with(file: &[u8], far: f32, more: &[(&str, &str)], change: impl Fn(&mut Value)) -> Result<Drawn, Error> {
    let folder = tempfile::tempdir().unwrap();
    for (name, text) in more {
        std::fs::write(folder.path().join(name), text).unwrap();
    }
    std::fs::write(folder.path().join("board.glb"), file).unwrap();
    let mut scene = json!({"schema": "rendom.scene/1", "name": "board", "frame": [2, 1], "seed": 1,
        "objects": [{"name": "board", "class": "free", "size": [2, 0.01, 1], "at": [0, 0, 0.5],
            "build": {"kind": "mesh", "file": "board.glb", "digest": Digest::of(file)}}],
        "looks": {
            "sky": {"kind": "light.sky", "values": {"low": [1, 1, 1], "high": [1, 1, 1], "fill": [0, 0, 0]}},
            "white": {"kind": "material.plain", "values": {"colour": [0.8, 0.8, 0.8], "roughness": 1, "chalk": 0}},
            "plain": {"kind": "picture.finish", "values": {"bounces": 1}}},
        "shots": [{"name": "s", "from": 0, "to": 1, "camera": [{"at": 0, "pos": [0, -far, 0.5], "target": [0, 0, 0.5], "vfov": 20, "focus": far}]}]});
    change(&mut scene);
    let scene = Scene::read("scene.json", &scene.to_string())?;
    let time = json!({"rate": [24, 1], "end": 144000, "strikes": {}}).to_string();
    let time = FilmTime::read("time.json", &time).unwrap();
    let film = Film { scene: &scene, time: &time, folder: Path::new(folder.path()) };
    let quality = Quality { size: [256, 128], samples: 64, ..Quality::named("draft").unwrap() };
    let mut renderer = Renderer::new(&GPU, film, &quality)?;
    let started = renderer.start(0)?;
    renderer.finish(started)
}

/// The mean light of a part of the picture: shares of its width and height.
fn mean(drawn: &Drawn, [left, top, right, foot]: [f32; 4]) -> [f32; 3] {
    let image = drawn.frame.color().unwrap().image();
    let (all, sort) = (image.pixels().as_f32().unwrap(), image.descriptor());
    let (channels, wide, high) = (sort.format.channels(), sort.size.width as usize, sort.size.height as usize);
    let part = |share: f32, of: usize| (share * of as f32) as usize;
    let mut sum = [0.0; 4];
    for y in part(top, high)..part(foot, high) {
        for x in part(left, wide)..part(right, wide) {
            let at = (y * wide + x) * channels;
            (0..3).for_each(|i| sum[i] += all[at + i]);
            sum[3] += 1.0;
        }
    }
    [0, 1, 2].map(|i| sum[i] / sum[3])
}

// 2.84 m away a picture with a vertical angle of 20 degrees is one metre high and two wide: the board fills it
const NEAR: f32 = 2.8356;

#[test]
fn a_mesh_shows_the_colours_and_pictures_of_its_file() {
    let file = board(None);
    let own = draw(&file, NEAR, |_| {}).unwrap();
    // each dot is an eighth of a metre, 16 pixels; between their middles they flow into each other
    let dot = |x: f32, y: f32| mean(&own, [x + 0.0273, y + 0.055, x + 0.0352, y + 0.071]);
    let (red, blue) = (dot(0.0, 0.0), dot(0.0625, 0.0));
    assert!(red[0] > 0.5 && red[0] > 6.0 * red[2], "{red:?}");
    assert!(blue[2] > 0.5 && blue[2] > 6.0 * blue[0], "{blue:?}");
    let below = dot(0.0, 0.125);
    assert!(below[2] > 6.0 * below[0], "{below:?}");
    // the paint: 0.1, 0.4, 0.1 in light of 1, and a little of it mirrored
    let paint = mean(&own, [0.6, 0.2, 0.9, 0.8]);
    assert!((paint[1] - 0.42).abs() < 0.03 && (paint[0] - 0.12).abs() < 0.03, "{paint:?} beside {red:?}");

    // from far away the picture is the even mean of its light, not a pattern that swims
    let far = draw(&file, 14.0 * NEAR, |_| {}).unwrap();
    let there = |x: f32| mean(&far, [x, 0.48, x + 0.004, 0.52]);
    let (a, b) = (there(0.476), there(0.484));
    assert!((a[0] - a[2]).abs() < 0.12 * a[0] && (0..3).all(|i| (a[i] - b[i]).abs() < 0.12 * a[0]), "{a:?} {b:?}");

    // the scene has another look for one part, and the look of the whole changes only the rest
    let other = draw(&file, NEAR, |scene| {
        scene["objects"][0]["build"]["parts"] = json!({"right": "white"});
        scene["looks"]["mesh_colours"] = json!({"kind": "material.mesh", "values": {"tint": [0.5, 1, 1]}});
    });
    let other = other.unwrap();
    let white = mean(&other, [0.6, 0.2, 0.9, 0.8]);
    assert!(white.iter().all(|x| *x > 0.65), "{white:?}");
    let half = mean(&other, [0.0273, 0.055, 0.0352, 0.071]);
    assert!((half[0] / red[0] - 0.5).abs() < 0.05, "{half:?} beside {red:?}");
    // a mesh with one look for all of it shows nothing of the file
    let plain = draw(&file, NEAR, |scene| scene["objects"][0]["look"] = json!("white")).unwrap();
    let all = mean(&plain, [0.01, 0.02, 0.99, 0.98]);
    assert!(all.iter().all(|x| (x - white[0]).abs() < 0.03), "{all:?} {white:?}");
}

#[test]
fn a_function_of_the_film_asks_what_the_file_says() {
    let file = board(Some([1.0, 0.25, 0.5]));
    let with = |body: &str| {
        let text = format!("import film; import hit;\nSurface film_surface(Hit hit, float pixel, FilmMoment moment)\n{{ {body} }}\n");
        draw_with(&file, NEAR, &[("own.slang", &text)], |scene| {
            scene["looks"]["own"] = json!({"kind": "material.film", "surface": "own.slang"});
            scene["objects"][0]["look"] = json!("own");
        })
        .unwrap()
    };
    let (own, asked) = (draw(&file, NEAR, |_| {}).unwrap(), with("return meshSurface(hit);"));
    for part in [[0.0273, 0.055, 0.0352, 0.071], [0.0898, 0.055, 0.0977, 0.071], [0.6, 0.2, 0.9, 0.8]] {
        let (a, b) = (mean(&own, part), mean(&asked, part));
        assert!((0..3).all(|i| (a[i] - b[i]).abs() < 0.03), "{a:?} {b:?}");
    }
    // the right half has no picture, but its places in one: 0 to 4 from the upper left corner
    let light = "Surface s = plainSurface(float3(0.0), 1.0, hit.normal); s.mirror = 0.0; s.glow = float3(meshUv(hit).at / 4.0, 0.0); return s;";
    let place = mean(&with(light), [0.74, 0.24, 0.76, 0.26]);
    assert!((place[0] - 0.5).abs() < 0.02 && (place[1] - 0.25).abs() < 0.02 && place[2] < 0.02, "{place:?}");
}

#[test]
fn colours_of_corners_multiply_whatever_look_a_mesh_has() {
    let file = board(Some([1.0, 0.25, 0.5]));
    let right = [0.6, 0.2, 0.9, 0.8];
    let own = mean(&draw(&file, NEAR, |_| {}).unwrap(), right);
    let bare = mean(&draw(&board(None), NEAR, |_| {}).unwrap(), right);
    // what is mirrored has no colour, so take it away: the paint is as red as blue without corners
    let mirrored = bare[0] - (bare[1] - bare[0]) / 3.0;
    let share = |i: usize| (own[i] - mirrored) / (bare[i] - mirrored);
    assert!((share(0) - 1.0).abs() < 0.1 && (share(1) - 0.25).abs() < 0.06 && (share(2) - 0.5).abs() < 0.1, "{own:?} {bare:?}");
    let white = mean(&draw(&file, NEAR, |scene| scene["objects"][0]["look"] = json!("white")).unwrap(), right);
    assert!((white[1] / white[0] - 0.25).abs() < 0.06 && (white[2] / white[0] - 0.5).abs() < 0.06, "{white:?}");
}

#[test]
fn a_mesh_that_is_not_what_the_scene_says_is_refused() {
    let file = board(None);
    let code = |change: &dyn Fn(&mut Value)| {
        let error = draw(&file, NEAR, change).err().expect("it must be refused");
        assert!(!error.next.is_empty(), "{error:?}");
        error.code.to_string()
    };
    let build = |key: &'static str, value: Value| move |scene: &mut Value| scene["objects"][0]["build"][key] = value.clone();
    assert_eq!(code(&build("digest", json!(Digest::of(b"another")))), "mesh.digest");
    assert_eq!(code(&build("file", json!("none.glb"))), "mesh.file");
    assert_eq!(code(&build("ticks", json!([0, 2000]))), "mesh.ticks");
    assert_eq!(code(&build("parts", json!({"lift": "white"}))), "mesh.part");
}
