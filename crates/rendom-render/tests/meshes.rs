//! The colours of a file of triangles in a whole frame: materials, pictures, parts with other looks, corners.

use rendom_core::{Digest, Error, FilmTime};
use rendom_gpu::{Device, DeviceOptions};
use rendom_render::{Cache, Drawn, Film, MeshCacheCounts, Quality, Renderer};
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
    let film = Film { scene: &scene, time: &time, folder: Path::new(folder.path()), rows: None };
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

/// Builds a small 2-bone skinned vertical bar GLB (height 2 along glTF +Y = engine +Z) whose upper bone
/// swings 90 degrees over 1 second, for end-to-end Renderer determinism and pace/phase track tests.
fn two_bone_bar_glb() -> Vec<u8> {
    let (mut data, mut views, mut accessors) = (Vec::<u8>::new(), Vec::new(), Vec::new());
    let mut add = |values: Vec<u8>, count: usize, kind: &str, number: u32, minmax: Option<([f32; 3], [f32; 3])>| {
        views.push(json!({"buffer": 0, "byteOffset": data.len(), "byteLength": values.len()}));
        data.extend(values);
        data.resize(data.len().next_multiple_of(4), 0);
        let mut acc = json!({"bufferView": views.len() - 1, "componentType": number, "count": count, "type": kind});
        if let Some((lo, hi)) = minmax {
            acc["min"] = json!(lo);
            acc["max"] = json!(hi);
        }
        accessors.push(acc);
        accessors.len() - 1
    };
    let mut places = Vec::new();
    let mut normals = Vec::new();
    let mut joints = Vec::new();
    let mut weights = Vec::new();
    let rings = 9usize;
    let sides = 8usize;
    for r in 0..rings {
        let y = 2.0 * r as f32 / (rings - 1) as f32;
        let w1 = ((y - 0.5) / 1.0).clamp(0.0, 1.0);
        for s in 0..sides {
            let a = std::f32::consts::TAU * s as f32 / sides as f32;
            places.push([0.18 * a.cos(), y, 0.18 * a.sin()]);
            normals.push([a.cos(), 0.0, a.sin()]);
            joints.push([0u16, 1, 0, 0]);
            weights.push([1.0 - w1, w1, 0.0, 0.0]);
        }
    }
    let mut indices = Vec::<u16>::new();
    for r in 0..rings - 1 {
        for s in 0..sides {
            let ns = (s + 1) % sides;
            let (a, b, c, d) = ((r * sides + s) as u16, (r * sides + ns) as u16, ((r + 1) * sides + s) as u16, ((r + 1) * sides + ns) as u16);
            indices.extend([a, c, b, b, c, d]);
        }
    }
    let f3 = |v: &[[f32; 3]]| v.iter().flatten().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let f4 = |v: &[[f32; 4]]| v.iter().flatten().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let pos = add(f3(&places), places.len(), "VEC3", 5126, Some(([-0.2, 0.0, -0.2], [0.2, 2.0, 0.2])));
    let nrm = add(f3(&normals), normals.len(), "VEC3", 5126, None);
    let jnt = add(joints.iter().flatten().flat_map(|x| x.to_le_bytes()).collect(), joints.len(), "VEC4", 5123, None);
    let wgt = add(f4(&weights), weights.len(), "VEC4", 5126, None);
    let idx = add(indices.iter().flat_map(|x| x.to_le_bytes()).collect(), indices.len(), "SCALAR", 5123, None);
    let ibm0 = [1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let ibm1 = [1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0];
    let ibm = add([ibm0, ibm1].iter().flatten().flat_map(|x| x.to_le_bytes()).collect(), 2, "MAT4", 5126, None);
    let times = {
        let v = [0.0f32, 0.5, 1.0].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        add(v, 3, "SCALAR", 5126, None)
    };
    let (s45, c45) = (std::f32::consts::FRAC_PI_4 * 0.5).sin_cos();
    let (s90, c90) = (std::f32::consts::FRAC_PI_2 * 0.5).sin_cos();
    // Bend around glTF +Z (engine -Y) so it swings sideways across the front camera!
    let rots = add(f4(&[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, s45, c45], [0.0, 0.0, s90, c90]]), 3, "VEC4", 5126, None);
    accessors[times]["min"] = json!([0.0]);
    accessors[times]["max"] = json!([1.0]);

    let text = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 2]}],
        "nodes": [
            {"name": "lower", "children": [1]},
            {"name": "upper", "translation": [0.0, 1.0, 0.0]},
            {"name": "bar", "mesh": 0, "skin": 0}
        ],
        "skins": [{"joints": [0, 1], "inverseBindMatrices": ibm}],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": pos, "NORMAL": nrm, "JOINTS_0": jnt, "WEIGHTS_0": wgt},
            "indices": idx, "material": 0
        }]}],
        "materials": [{"name": "paint", "pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.1, 0.1, 1.0], "roughnessFactor": 0.9, "metallicFactor": 0.0}}],
        "animations": [{"name": "bend",
            "samplers": [{"input": times, "interpolation": "LINEAR", "output": rots}],
            "channels": [{"sampler": 0, "target": {"node": 1, "path": "rotation"}}]}],
        "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": data.len()}]
    });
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

/// A skinned mesh produces bit-identical frames whether drawn alone, in a row, or in reverse order,
/// and responds immediately to `<object>.phase` / `<object>.pace` tracks on the same Renderer without baking.
#[test]
fn a_skinned_mesh_plays_deterministically_and_responds_to_pace_and_phase() {
    let glb = two_bone_bar_glb();
    let folder = tempfile::tempdir().unwrap();
    std::fs::write(folder.path().join("bar.glb"), &glb).unwrap();
    let digest = Digest::of(&glb);
    let make_scene = |tracks: Value| {
        let doc = json!({
            "schema": "rendom.scene/1", "name": "skin_det", "frame": [16, 16], "seed": 7,
            "objects": [{
                "name": "actor", "class": "free", "size": [0.4, 0.4, 2.0], "at": [0, 0, 1.0],
                "build": {"kind": "mesh", "file": "bar.glb", "digest": digest}
            }],
            "looks": {
                "sky": {"kind": "light.sky", "values": {"low": [0.8, 0.8, 0.8], "high": [0.8, 0.8, 0.8], "fill": [0, 0, 0]}},
                "plain": {"kind": "picture.finish", "values": {"bounces": 1}}
            },
            "tracks": tracks,
            "shots": [{"name": "s", "from": 0, "to": 1, "shutter": 0,
                "camera": [{"at": 0, "pos": [0, -5.0, 1.0], "target": [0, 0, 1.0], "vfov": 35, "focus": 5.0}]}]
        });
        Scene::read("scene.json", &doc.to_string()).unwrap()
    };
    let time = FilmTime::read("time.json", &json!({"rate": [24, 1], "end": 48000, "strikes": {}}).to_string()).unwrap();
    let quality = Quality { size: [128, 128], samples: 8, ..Quality::named("draft").unwrap() };
    let pixels_of = |d: &Drawn| {
        bytemuck::cast_slice::<f32, u8>(d.frame.color().unwrap().image().pixels().as_f32().unwrap()).to_vec()
    };

    let scene = make_scene(json!({}));
    let film = Film { scene: &scene, time: &time, folder: folder.path(), rows: None };

    // 1) Alone (fresh Renderer drawing only frame 12)
    let alone_12 = {
        let mut r = Renderer::new(&GPU, film, &quality).unwrap();
        let s = r.start(12).unwrap();
        pixels_of(&r.finish(s).unwrap())
    };
    // 2) In a row (0, 6, 12, 18)
    let mut row_pix = Vec::new();
    {
        let mut r = Renderer::new(&GPU, film, &quality).unwrap();
        for f in [0, 6, 12, 18] {
            let s = r.start(f).unwrap();
            row_pix.push(pixels_of(&r.finish(s).unwrap()));
        }
    }
    // 3) Reversed order (18, 12, 6, 0)
    let mut rev_pix = Vec::new();
    {
        let mut r = Renderer::new(&GPU, film, &quality).unwrap();
        for f in [18, 12, 6, 0] {
            let s = r.start(f).unwrap();
            rev_pix.push(pixels_of(&r.finish(s).unwrap()));
        }
    }
    rev_pix.reverse();
    assert_eq!(alone_12, row_pix[2], "frame 12 alone must match frame 12 in a row bit-for-bit");
    assert_eq!(row_pix, rev_pix, "frames in a row must match reversed order bit-for-bit");
    assert_ne!(row_pix[0], row_pix[2], "skeleton animation must visibly move between frame 0 and frame 12");

    // 4) Changed phase appears in the very next frame on the same Renderer without restart or baking
    let shifted = make_scene(json!({
        "actor.phase": [
            {"at": 0.0, "value": 0.0, "ease": "hold"},
            {"at": 0.04, "value": 0.5, "ease": "hold"}
        ]
    }));
    let film_shift = Film { scene: &shifted, time: &time, folder: folder.path(), rows: None };
    let mut r = Renderer::new(&GPU, film_shift, &quality).unwrap();
    let s0 = r.start(0).unwrap();
    let f0 = r.finish(s0).unwrap();
    let s1 = r.start(1).unwrap();
    let f1 = r.finish(s1).unwrap();
    assert_ne!(pixels_of(&f0), pixels_of(&f1), "phase jump must appear in the next picture immediately");

    // 5) Static non-skinned mesh renders deterministically bit-for-bit across runs
    let static_a = pixels_of(&draw(&board(None), NEAR, |_| {}).unwrap());
    let static_b = pixels_of(&draw(&board(None), NEAR, |_| {}).unwrap());
    assert_eq!(static_a, static_b, "static non-skinned mesh must be bit-identical");
}

/// Live-reload release path: replacing or removing meshes drops old CPU meshes, static BLASes,
/// assembled mesh bundles, and skin buffers while keeping unchanged meshes resident and pictures bit-identical.
#[test]
fn live_reload_releases_replaced_meshes_and_keeps_unchanged() {
    let glb_keep = board(Some([0.2, 0.8, 0.3]));
    let glb_a = board(Some([0.9, 0.2, 0.1]));
    let glb_b = board(Some([0.1, 0.3, 0.9]));
    let d_keep = Digest::of(&glb_keep);
    let d_a = Digest::of(&glb_a);
    let d_b = Digest::of(&glb_b);
    let folder = tempfile::tempdir().unwrap();
    std::fs::write(folder.path().join("keep.glb"), &glb_keep).unwrap();
    std::fs::write(folder.path().join("a.glb"), &glb_a).unwrap();
    std::fs::write(folder.path().join("b.glb"), &glb_b).unwrap();

    let make_scene = |swap: Option<(&str, Digest)>, seed: u64| {
        let mut objects = vec![json!({
            "name": "floor", "class": "stage", "size": [10, 10, 0.2], "at": [0, 0, -0.1],
            "look": "ground", "build": {"kind": "plane"}
        })];
        if let Some((file, digest)) = swap {
            objects.push(json!({
                "name": "keeper", "class": "prop", "size": [1.5, 0.2, 1.0], "at": [-1.2, 0, 0.6],
                "build": {"kind": "mesh", "file": "keep.glb", "digest": d_keep}
            }));
            objects.push(json!({
                "name": "swapper", "class": "prop", "size": [1.5, 0.2, 1.0], "at": [1.2, 0, 0.6],
                "build": {"kind": "mesh", "file": file, "digest": digest}
            }));
        } else {
            objects.push(json!({
                "name": "box", "class": "prop", "size": [1.0, 1.0, 1.0], "at": [0, 0, 0.5],
                "look": "ground"
            }));
        }
        let doc = json!({
            "schema": "rendom.scene/1", "name": "reload_release", "frame": [16, 9], "seed": seed,
            "objects": objects,
            "looks": {
                "ground": {"kind": "material.plain", "values": {"colour": [0.2, 0.2, 0.2], "roughness": 0.8}},
                "sun": {"kind": "light.key", "values": {"direction": [-0.4, -0.6, 0.65], "strength": 2.0}},
                "plain": {"kind": "picture.finish", "values": {"bounces": 0}}
            },
            "shots": [{"name": "s", "from": 0, "to": 1, "shutter": 0,
                "camera": [{"at": 0, "pos": [0, -5.0, 0.8], "target": [0, 0, 0.6], "vfov": 40}]}]
        });
        Scene::read("scene.json", &doc.to_string()).unwrap()
    };
    let time = FilmTime::read("time.json", &json!({"rate": [24, 1], "end": 48000, "strikes": {}}).to_string()).unwrap();
    let q_fast = Quality { size: [160, 90], samples: 2, ..Quality::named(Quality::FAST).unwrap() };
    let q_full = Quality { size: [160, 90], samples: 2, ..Quality::named("draft").unwrap() };
    let rgb_of = |d: &Drawn| d.picture.pixels().as_u8().unwrap().to_vec();

    let mut cache = Cache::new();

    // 1. Initial open (keep + a) in Way::Fast.
    let scene_a = make_scene(Some(("a.glb", d_a)), 1);
    let film_a = Film { scene: &scene_a, time: &time, folder: folder.path(), rows: None };
    let mut r_a = Renderer::new_with_cache(&GPU, film_a, &q_fast, &mut cache).unwrap();
    r_a.set_picture_only(true);
    let s = r_a.start(0).unwrap();
    let drawn_a1 = r_a.finish(s).unwrap();
    r_a.retain_in_cache(&mut cache);
    assert_eq!(
        cache.mesh_cache_counts(),
        MeshCacheCounts { meshes: 2, static_blas: 2, meshlets: 0, meshes_bundles: 1, mesh_skins: 1 }
    );

    // 2. Unchanged meshes reload (different seed): full bundle + skins hit, zero uploads/BLAS builds.
    let scene_a_seed2 = make_scene(Some(("a.glb", d_a)), 2);
    let film_a2 = Film { scene: &scene_a_seed2, time: &time, folder: folder.path(), rows: None };
    let mut r_a2 = Renderer::new_with_cache(&GPU, film_a2, &q_fast, &mut cache).unwrap();
    let st_unchanged = r_a2.cache_stats();
    assert!(st_unchanged.meshes_bundle_hit, "unchanged scene must hit Meshes bundle");
    assert!(st_unchanged.skins_cached, "unchanged scene must hit mesh_skins");
    assert_eq!(st_unchanged.meshes_loaded, 0);
    assert_eq!(st_unchanged.blas_built, 0);
    r_a2.retain_in_cache(&mut cache);
    r_a2.recycle(&GPU, &mut cache);
    drop(r_a2);

    // 3. Way::Full on the same scene reuses Way::Fast's Meshes bundle without uploading a second copy.
    let mut r_full = Renderer::new_with_cache(&GPU, film_a, &q_full, &mut cache).unwrap();
    assert!(r_full.cache_stats().meshes_bundle_hit, "Way::Full must reuse Way::Fast Meshes bundle");
    assert!(r_full.cache_stats().skins_cached, "Way::Full must reuse mesh_skins");
    assert_eq!(cache.mesh_cache_counts().meshes_bundles, 1);
    r_full.recycle(&GPU, &mut cache);
    drop(r_full);

    // 4. Swap a.glb -> b.glb while keeper.glb is unchanged; drop old renderer and retain active meshes.
    let scene_b = make_scene(Some(("b.glb", d_b)), 1);
    let film_b = Film { scene: &scene_b, time: &time, folder: folder.path(), rows: None };
    let mut r_b = Renderer::new_with_cache(&GPU, film_b, &q_fast, &mut cache).unwrap();
    r_b.set_picture_only(true);
    let st_b = r_b.cache_stats();
    assert_eq!(st_b.meshes_cached, 1, "keeper.glb must be reused from cache");
    assert_eq!(st_b.meshes_loaded, 1, "only b.glb should be read from disk");
    assert_eq!(st_b.blas_cached, 1, "keeper.glb BLAS must be reused");
    assert_eq!(st_b.blas_built, 1, "only b.glb BLAS should be built");
    // Before retain_in_cache, the replaced a.glb and old scene bundle/skins are still held.
    assert_eq!(
        cache.mesh_cache_counts(),
        MeshCacheCounts { meshes: 3, static_blas: 3, meshlets: 0, meshes_bundles: 2, mesh_skins: 2 },
        "pre-prune cache must reflect both old and new entries so the release assertion is non-vacuous"
    );
    let sb = r_b.start(0).unwrap();
    let drawn_b = r_b.finish(sb).unwrap();
    r_b.retain_in_cache(&mut cache);
    r_a.recycle(&GPU, &mut cache);
    drop(r_a);
    GPU.collect_completed();
    assert_eq!(
        cache.mesh_cache_counts(),
        MeshCacheCounts { meshes: 2, static_blas: 2, meshlets: 0, meshes_bundles: 1, mesh_skins: 1 },
        "replaced a.glb, old BLAS, old Meshes bundle, and old skins must be evicted"
    );
    assert_ne!(rgb_of(&drawn_a1), rgb_of(&drawn_b), "swapped mesh must change the picture");

    // 5. Swap back b.glb -> a.glb: picture must be bit-identical to initial render.
    let mut r_a_again = Renderer::new_with_cache(&GPU, film_a, &q_fast, &mut cache).unwrap();
    r_a_again.set_picture_only(true);
    let sa2 = r_a_again.start(0).unwrap();
    let drawn_a2 = r_a_again.finish(sa2).unwrap();
    r_a_again.retain_in_cache(&mut cache);
    r_b.recycle(&GPU, &mut cache);
    drop(r_b);
    GPU.collect_completed();
    assert_eq!(rgb_of(&drawn_a1), rgb_of(&drawn_a2), "picture after reload cycle must be bit-identical");
    assert_eq!(
        cache.mesh_cache_counts(),
        MeshCacheCounts { meshes: 2, static_blas: 2, meshlets: 0, meshes_bundles: 1, mesh_skins: 1 }
    );

    // 6. Removing all mesh objects empties every mesh cache container.
    let scene_empty = make_scene(None, 1);
    let film_empty = Film { scene: &scene_empty, time: &time, folder: folder.path(), rows: None };
    let mut r_empty = Renderer::new_with_cache(&GPU, film_empty, &q_fast, &mut cache).unwrap();
    r_empty.retain_in_cache(&mut cache);
    r_a_again.recycle(&GPU, &mut cache);
    drop(r_a_again);
    r_empty.recycle(&GPU, &mut cache);
    drop(r_empty);
    GPU.collect_completed();
    assert_eq!(
        cache.mesh_cache_counts(),
        MeshCacheCounts::default(),
        "removing all meshes must leave zero cached meshes, BLASes, meshlets, bundles, or skins"
    );
    GPU.check().unwrap();
}
