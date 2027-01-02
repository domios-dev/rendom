use rendom_core::{Digest, FilmTime};
use rendom_gpu::{Device, DeviceOptions};
use rendom_graph::{Graph, Runner};
use rendom_render::{Film, PictureOut, Quality, Renderer};
use rendom_scene::Scene;
use rendom_shader::{Compiler, ShaderSource};
use serde_json::{Value, json};
use std::path::Path;

struct Rng(u64);

impl Rng {
    fn between(&mut self, lo: f64, hi: f64) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        lo + (hi - lo) * ((self.0 >> 11) as f64 / (1u64 << 53) as f64)
    }
}

// Two resolutions of the same closed cube. The fine one is large enough to have its own mesh test.
fn cube(folder: &Path, name: &str, divisions: u32, foliage: bool) -> Value {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut indices = Vec::new();
    let (x, y, z) = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
    let neg = |v: [f32; 3]| v.map(|c| -c);
    for (normal, u, v) in [
        (neg(y), x, z),
        (y, neg(x), z),
        (x, y, z),
        (neg(x), neg(y), z),
        (z, x, y),
        (neg(z), neg(x), y),
    ] {
        let first = positions.len() as u32;
        let stride = divisions + 1;
        for j in 0..stride {
            for i in 0..stride {
                let a = (2.0 * i as f64 / divisions as f64 - 1.0) as f32;
                let b = (2.0 * j as f64 / divisions as f64 - 1.0) as f32;
                let [px, py, pz] = std::array::from_fn(|k| normal[k] + u[k] * a + v[k] * b);
                positions.push([px, pz, -py]); // glTF is Y-up
                normals.push([normal[0], normal[2], -normal[1]]);
                if i < divisions && j < divisions {
                    let q = first + j * stride + i;
                    indices.extend([q, q + 1, q + stride + 1, q, q + stride + 1, q + stride]);
                }
            }
        }
    }
    let mut bin: Vec<u8> = positions
        .iter()
        .chain(&normals)
        .flatten()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    bin.extend(indices.iter().flat_map(|x| x.to_le_bytes()));
    let position_bytes = positions.len() * 12;
    let mut gltf = json!({
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes":[0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes":{"POSITION":0,"NORMAL":1}, "indices":2}]}],
        "buffers": [{"byteLength":bin.len()}],
        "bufferViews": [
            {"buffer":0, "byteOffset":0, "byteLength":position_bytes},
            {"buffer":0, "byteOffset":position_bytes, "byteLength":position_bytes},
            {"buffer":0, "byteOffset":2 * position_bytes, "byteLength":indices.len() * 4}
        ],
        "accessors": [
            {"bufferView":0,"componentType":5126,"count":positions.len(),"type":"VEC3","min":[-1,-1,-1],"max":[1,1,1]},
            {"bufferView":1,"componentType":5126,"count":normals.len(),"type":"VEC3"},
            {"bufferView":2,"componentType":5125,"count":indices.len(),"type":"SCALAR"}
        ],
    });
    if foliage {
        gltf["asset"]["extras"]["rendom"]["foliage"] = json!({
            "schema": "rendom.foliage/1", "kind": "tree", "seed": 1,
            "stiffness": 1.0, "damping": 0.4, "flutter_hz": 3.0, "pale_underside": 0.1,
            "foliage_materials": [0], "wood_materials": [], "branches": [],
        });
        gltf["materials"] = json!([{"name":"canopy","pbrMetallicRoughness":{
            "baseColorFactor":[0.10,0.55,0.14,1.0], "metallicFactor":0.0, "roughnessFactor":0.85,
        }}]);
        gltf["meshes"][0]["primitives"][0]["material"] = json!(0);
    }
    let mut text = gltf.to_string().into_bytes();
    text.resize(text.len().next_multiple_of(4), b' ');
    let mut bytes = b"glTF".to_vec();
    for word in [2, (28 + text.len() + bin.len()) as u32, text.len() as u32] {
        bytes.extend(word.to_le_bytes());
    }
    bytes.extend(b"JSON");
    bytes.extend(text);
    bytes.extend((bin.len() as u32).to_le_bytes());
    bytes.extend(b"BIN\0");
    bytes.extend(bin);
    std::fs::write(folder.join(name), &bytes).unwrap();
    json!({"kind":"mesh", "file":name, "digest":Digest::of(&bytes).to_string()})
}

fn object(name: &str, at: [f64; 3], size: [f64; 3], look: &str, build: &Value) -> Value {
    json!({"name":name, "class":"free", "at":at, "size":size, "look":look, "build":build})
}

fn crowd(rng: &mut Rng, at: [f64; 3], spread: [f64; 3], n: usize) -> Value {
    let positions: Vec<_> = (0..n).map(|_| spread.map(|d| rng.between(-d, d))).collect();
    json!({
        "name":"crowd", "class":"free", "at":at, "size":spread.map(|d| 2.0 * d), "look":"blue",
        "build":{"kind":"copies", "of":["bit"], "table":{
            "id":{"u32":(1..=n).collect::<Vec<_>>()}, "rest_place":{"vec3":positions},
            "scale":{"f32":(0..n).map(|_| rng.between(0.4, 2.0)).collect::<Vec<_>>()},
            "lean":{"vec3":(0..n).map(|_| [rng.between(-0.5, 0.5), rng.between(-0.5, 0.5), 0.0]).collect::<Vec<_>>()},
        }},
    })
}

fn scene(objects: Vec<Value>, model: &Value, camera: Value) -> Value {
    let bit = object("bit_body", [0.0, 0.0, 0.2], [0.3, 0.2, 0.5], "blue", model);
    json!({
        "schema":"rendom.scene/1", "name":"hidden", "frame":[16,9], "seed":7,
        "models":{"bit":[bit]}, "objects":objects,
        "looks":{
            "red":{"kind":"material.plain","values":{"colour":[0.7,0.1,0.05]}},
            "blue":{"kind":"material.plain","values":{"colour":[0.05,0.1,0.7]}},
            "grey":{"kind":"material.plain","values":{"colour":[0.4,0.4,0.4]}},
            "key":{"kind":"light.key","values":{"direction":[-0.3,-0.8,0.5],"strength":1}},
            "finish":{"kind":"picture.finish","values":{"grain":0.0,"bloom":0}},
        },
        "shots":[{"name":"a","from":0,"to":1,"shutter":0,"camera":[camera]}],
    })
}

struct Shot {
    pixels: Vec<u8>,
    rejected: [u32; 4],
}

// Run both modes in child processes. Each sees a stable environment during GPU initialization.
fn render(folder: &Path, scene: &Value, size: [u32; 2], on: bool) -> Shot {
    let mut scene = scene.clone();
    scene["frame"] = json!(size);
    std::fs::write(folder.join("scene.json"), scene.to_string()).unwrap();
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "render_child", "--ignored"])
        .env("RENDOM_TEST_SCENE", folder)
        .env("RENDOM_TEST_SIZE", format!("{}x{}", size[0], size[1]))
        .env("RENDOM_HIDDEN", if on { "on" } else { "off" })
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
    let pixels = std::fs::read(folder.join("pixels.rgba")).unwrap();
    let rejected =
        serde_json::from_slice(&std::fs::read(folder.join("counts.json")).unwrap()).unwrap();
    Shot { pixels, rejected }
}

#[test]
#[ignore = "spawned by the on/off comparisons"]
fn render_child() {
    let Some(folder) = std::env::var_os("RENDOM_TEST_SCENE").map(std::path::PathBuf::from) else {
        return;
    };
    let size = std::env::var("RENDOM_TEST_SIZE").unwrap();
    let (w, h) = size.split_once('x').unwrap();
    let text = std::fs::read_to_string(folder.join("scene.json")).unwrap();
    let scene = Scene::read("scene.json", &text).unwrap();
    let time = FilmTime::read("time.json", r#"{"rate":[24,1],"end":48000,"strikes":{}}"#).unwrap();
    let film = Film {
        scene: &scene,
        time: &time,
        folder: &folder,
        rows: None,
    };
    let quality = Quality {
        size: [w.parse().unwrap(), h.parse().unwrap()],
        ..Quality::named(Quality::FAST).unwrap()
    };
    let gpu = Device::new(DeviceOptions::default()).unwrap();
    let mut renderer = Renderer::new(&gpu, film, &quality).unwrap();
    renderer.set_picture_out(PictureOut::Rgba8).unwrap();
    renderer.set_hidden_counts(true);
    let start = renderer.start(0).unwrap();
    let mut pixels = Vec::new();
    renderer.finish_rgba8(start, &mut pixels).unwrap();
    let counts = renderer.fast_hidden_counts().unwrap_or_default();
    let counts = [
        counts.mesh_draws,
        counts.copy_cells,
        counts.copies,
        counts.foliage,
    ];
    std::fs::write(folder.join("pixels.rgba"), pixels).unwrap();
    std::fs::write(
        folder.join("counts.json"),
        serde_json::to_vec(&counts).unwrap(),
    )
    .unwrap();
}

fn parity(folder: &Path, scene: &Value, size: [u32; 2]) -> Shot {
    let on = render(folder, scene, size, true);
    let off = render(folder, scene, size, false);
    assert_eq!(off.rejected, [0; 4]);
    let different = on
        .pixels
        .chunks_exact(4)
        .zip(off.pixels.chunks_exact(4))
        .filter(|(on, off)| on != off)
        .count();
    assert_eq!(different, 0, "cull counts {:?}", on.rejected);
    on
}

#[test]
fn a_crowded_then_occluded_fast_frame_replays_on_one_queue() {
    let dir = tempfile::tempdir().unwrap();
    let wall = cube(dir.path(), "grid.glb", 24, false);
    let bit = cube(dir.path(), "small.glb", 2, false);
    let camera = json!({"at":0, "pos":[0,0,1.5], "target":[0,18,1.5], "vfov":50});
    // Keep every copy inside the same 48 m culling cell so one cell rejection
    // proves that the next indirect draws have no visible copies.
    let mut population = crowd(&mut Rng(991), [1.0, 18.0, 1.5], [0.3, 1.0, 0.4], 1500);
    population["casts"] = json!(false);
    let wall = object("wall", [0.0, 5.0, 1.5], [6.0, 0.2, 4.0], "red", &wall);
    let occupied = scene(vec![wall.clone(), population], &bit, camera.clone());
    let empty = scene(vec![wall], &bit, camera);
    let occupied = Scene::read("scene.json", &occupied.to_string()).unwrap();
    let empty = Scene::read("scene.json", &empty.to_string()).unwrap();
    let time = FilmTime::read("time.json", r#"{"rate":[24,1],"end":48000,"strikes":{}}"#).unwrap();
    let quality = Quality { size: [320, 180], ..Quality::named(Quality::FAST).unwrap() };
    let gpu = rendom_render::open_device(DeviceOptions::default()).unwrap();
    let film = |scene| Film { scene, time: &time, folder: dir.path(), rows: None };
    let mut renderer = Renderer::new(&gpu, film(&occupied), &quality).unwrap();
    renderer.set_picture_out(PictureOut::Rgba8).unwrap();
    renderer.set_hidden_counts(true);
    let centered = occupied.shots[0].camera[0].camera;
    let mut side = centered;
    side.pos[0] = 12.0;
    let mut crowded = Vec::new();
    let mut occluded = Vec::new();
    let reports = rendom_graph::proof::fast_sequence(&[0, 1], || {
        rendom_scene::with_view_camera(side, || {
            let frame = renderer.start(0).unwrap();
            renderer.finish_rgba8(frame, &mut crowded).unwrap();
        });
        rendom_scene::with_view_camera(centered, || {
            let frame = renderer.start(1).unwrap();
            renderer.finish_rgba8(frame, &mut occluded).unwrap();
        });
    }).unwrap();
    let counts = renderer.fast_hidden_counts().unwrap();
    assert_eq!((counts.copy_cells, counts.copies), (1, 0), "the only cell should be rejected before compaction");
    let mut reference = Renderer::new(&gpu, film(&empty), &quality).unwrap();
    reference.set_picture_out(PictureOut::Rgba8).unwrap();
    let mut empty_pixels = Vec::new();
    rendom_scene::with_view_camera(centered, || {
        let frame = reference.start(1).unwrap();
        reference.finish_rgba8(frame, &mut empty_pixels).unwrap();
    });
    assert!(occluded == empty_pixels, "covered copies changed the next frame");
    rendom_scene::with_view_camera(side, || {
        let frame = reference.start(0).unwrap();
        reference.finish_rgba8(frame, &mut empty_pixels).unwrap();
    });
    assert!(crowded != empty_pixels, "the first frame did not show the crowd");
    for pass in [
        "raster vis",
        "fast bounce trace",
        "occlusion pyramid base",
        "occlusion pyramid levels",
        "cull copies instances",
        "compact visible copies",
        "fast indirect",
        "read back",
    ] {
        assert!(reports[1].passes.iter().any(|entry| entry.name == pass), "missing {pass}");
    }
}

#[test]
fn close_wall_far_from_the_origin_keeps_its_own_draw() {
    let dir = tempfile::tempdir().unwrap();
    let wall = cube(dir.path(), "grid.glb", 24, false);
    let bit = cube(dir.path(), "small.glb", 2, false);
    for (world, gap, thick, seed) in [
        (30.44188063240877, 0.06, 0.47, 8580272565445770616),
        (302.9908843207853, 0.1, 0.57, 7165204885661948050),
        (306.9743186520108, 0.3, 0.77, 16708243021057485271),
        (3067.5842154112293, 1.0, 0.47, 16578573472252678077),
    ] {
        let mut wall = object("wall", [world, world, 1.5], [8.0, thick, 8.0], "red", &wall);
        wall["class"] = json!("wall");
        let objects = vec![
            wall,
            crowd(
                &mut Rng(seed),
                [world, world + 30.0, 1.5],
                [6.0, 6.0, 3.0],
                1500,
            ),
        ];
        let eye = world - thick / 2.0 - gap;
        let camera =
            json!({"at":0, "pos":[world,eye,1.5], "target":[world,eye + 5.0,1.5],"vfov":40});
        let shot = parity(dir.path(), &scene(objects, &bit, camera), [320, 180]);
        assert_eq!(shot.rejected[0], 0);
        assert!(
            shot.rejected[1] + shot.rejected[2] > 0,
            "the wall should hide copies"
        );
    }
}

#[test]
fn rounding_at_a_distant_origin_keeps_the_edge_of_a_doorway_open() {
    let dir = tempfile::tempdir().unwrap();
    let grid = cube(dir.path(), "grid.glb", 24, false);
    let bit = cube(dir.path(), "small.glb", 2, false);
    let x = 3000.0;
    let focal_px = 1080.0 / 20.0_f64.to_radians().tan();
    // The unrounded query ends in the tile before x = 2104. The world-space
    // vertex addition rounds outwards, across that tile boundary and into the opening.
    let wall_edge = 1920.0 + 184.5;
    let query_edge = 1920.0 + 182.0;
    let lens_shift = (0.0048828125 + 0.00013) / 0.08 - (query_edge - 1920.0) / focal_px;
    let front = 0.00146484375 / (lens_shift + (wall_edge - 1920.0) / focal_px);
    let objects = vec![
        object(
            "left",
            [x - 0.25, front + 0.0005, 1.5],
            [0.5029296875, 0.001, 0.4],
            "red",
            &grid,
        ),
        object(
            "right",
            [x + 0.251953125, front + 0.0005, 1.5],
            [0.5, 0.001, 0.4],
            "red",
            &grid,
        ),
        crowd(&mut Rng(44), [x - 7.0, 29.0, 1.5], [2.0, 2.0, 1.0], 1500),
        object(
            "witness",
            [x + 0.0048828125, 0.0802, 1.5],
            [0.00026, 0.0004, 0.0001],
            "blue",
            &grid,
        ),
    ];
    let camera = json!({"at":0, "pos":[x,0,1.5], "target":[x,5,1.5], "vfov":40,
        "shift":[lens_shift / (2.0 * 20.0_f64.to_radians().tan()), 0]});
    let mut scene = scene(objects, &bit, camera);
    let size = [3840, 2160];
    let shot = parity(dir.path(), &scene, size);
    assert!(
        shot.rejected[1] + shot.rejected[2] > 0,
        "the wall should hide copies"
    );
    scene["objects"].as_array_mut().unwrap().pop();
    let without_witness = render(dir.path(), &scene, size, false);
    assert!(
        shot.pixels != without_witness.pixels,
        "the witness should show through the opening"
    );
}

#[test]
fn random_walls_reject_work_without_changing_pixels() {
    let dir = tempfile::tempdir().unwrap();
    let grid = cube(dir.path(), "grid.glb", 24, false);
    let bit = cube(dir.path(), "small.glb", 2, false);
    let mut total = 0;
    for (seed, size) in [
        (1u64, [271, 483]),
        (3, [641, 359]),
        (7, [320, 180]),
        (12, [1023, 577]),
    ] {
        let mut rng = Rng(seed.wrapping_mul(0x9e3779b97f4a7c15));
        let mut objects = Vec::new();
        for i in 0..40 {
            let (y, size) = if i < 6 {
                (
                    rng.between(3.0, 12.0),
                    [
                        rng.between(2.0, 9.0),
                        rng.between(0.005, 0.6),
                        rng.between(2.0, 7.0),
                    ],
                )
            } else {
                (
                    rng.between(2.0, 40.0),
                    std::array::from_fn(|_| rng.between(0.05, 3.0)),
                )
            };
            let yaw = if rng.between(0.0, 1.0) < 0.4 {
                0.0
            } else {
                rng.between(-80.0, 80.0)
            };
            let at = [rng.between(-7.0, 7.0), y, rng.between(-1.0, 4.0)];
            let mut wall = object(&format!("wall_{i}"), at, size, "red", &grid);
            wall["yaw"] = json!(yaw);
            objects.push(wall);
        }
        objects.push(crowd(&mut rng, [0.0, 25.0, 1.0], [14.0, 14.0, 3.0], 2500));
        let camera = json!({
            "at":0, "pos":[rng.between(-2.0,2.0), rng.between(-3.0,3.0), rng.between(0.5,3.0)],
            "target":[rng.between(-4.0,4.0),15,rng.between(-1.0,3.0)],
            "vfov":rng.between(15.0,95.0),
            "shift":if seed % 3 == 0 {std::array::from_fn(|_| rng.between(-0.4,0.4))} else {[0.0; 2]},
        });
        let shot = parity(dir.path(), &scene(objects, &bit, camera), size);
        total += shot.rejected.iter().sum::<u32>();
    }
    assert!(total > 0, "the random scenes never exercised occlusion");
}

#[test]
fn rectangle_reaches_one_pixel_into_each_neighbouring_tile() {
    let gpu = Device::new(DeviceOptions::default()).unwrap();
    let text = r#"
        #include "<rendom>/render/fast/hidden.slang"
        RWStructuredBuffer<float4> bounds;
        [shader("compute")] [numthreads(1,1,1)] void main() {
            bounds[0] = hiddenPixelBounds(float2(-0.5, 0.0625), float2(-0.0625, 0.5), uint2(32));
        }"#;
    let source = ShaderSource::text("bounds.slang", text);
    let kernel = gpu
        .kernel(&Compiler::new().compile(&source).unwrap())
        .unwrap();
    let mut graph = Graph::new("hidden rectangle");
    let bounds = graph.temp_buffer("bounds", 16);
    graph
        .pass("hidden rectangle", &kernel)
        .write("bounds", bounds)
        .threads([1, 1, 1]);
    let ticket = graph.read_back(bounds);
    let done = Runner::new(&gpu).run(graph).unwrap();
    // The projected pixels [8,15] only touch tile 1. The guard reaches tiles 0 and 2.
    assert_eq!(done.values::<f32>(ticket).unwrap(), &[7.0, 7.0, 16.0, 16.0]);
}

#[test]
fn foliage_caps_keep_the_earliest_accepted_rows_in_camera_and_shadow_buckets() {
    let gpu = Device::new(DeviceOptions::default()).unwrap();
    let compiler = Compiler::new().include_dir(rendom_core::SLANG_FOLDER);
    let indirect = gpu
        .kernel(
            &compiler
                .compile(&ShaderSource::file(
                    "<rendom>/render/fast/foliage_indirect.slang",
                ))
                .unwrap(),
        )
        .unwrap();
    let compact = gpu
        .kernel(
            &compiler
                .compile(
                    &ShaderSource::file("<rendom>/render/fast/foliage_cull.slang")
                        .define("FOLIAGE_COMPACT", 1)
                        .entry("compact"),
                )
                .unwrap(),
        )
        .unwrap();

    let mut graph = Graph::new("stable foliage capacity");
    let chunks = graph.temp_buffer("source chunks", 24);
    graph.upload(chunks, &[[0u32, 3, 0], [3, 3, 0]]);
    let counts = graph.temp_buffer("chunk counts", 40);
    graph.upload(counts, &[[1u32, 0, 0, 0, 2], [2, 1, 0, 0, 2]]);
    let masks = graph.temp_buffer("chunk masks", 320);
    let mut words = [0u32; 80];
    words[0] = 0b001;
    words[32] = 0b101;
    words[40] = 0b011;
    words[48] = 0b100;
    words[72] = 0b110;
    graph.upload(masks, &words);
    let picks = graph.temp_buffer("picks", 96);
    graph.upload(
        picks,
        &[17u32, 0, 16, 1, 17, 18].map(|mask| [mask, 1.0f32.to_bits(), 1.0f32.to_bits(), 0]),
    );

    let ranges = graph.temp_buffer("bucket ranges", 80);
    graph.upload(
        ranges,
        &[
            [0u32, 2, 0, 1],
            [0, 2, 1, 2],
            [0, 2, 2, 2],
            [0, 2, 2, 2],
            [0, 2, 2, 3],
        ],
    );
    let entries = graph.temp_buffer("entries", 48);
    graph.upload(entries, &[[0u32, 3, 0, 0], [1, 3, 0, 0], [4, 3, 0, 0]]);
    let order = graph.temp_buffer("entry order", 12);
    graph.upload(order, &[0u32, 1, 2]);
    let offsets = graph.temp_buffer("chunk offsets", 40);
    let commands = graph.temp_buffer("indexed commands", 60);
    let direct = graph.temp_buffer("direct commands", 48);
    graph
        .pass("foliage indirect", &indirect)
        .constants("iparams", &[1u32, 2, 0, 0])
        .read("bucket_ranges", ranges)
        .read("chunk_counts", counts)
        .read("entry_order", order)
        .read("entries", entries)
        .write("chunk_offsets", offsets)
        .write("indexed_cmds", commands)
        .write("direct_cmds", direct)
        .threads([5, 1, 1]);
    let visible = graph.temp_buffer("visible lists", 160);
    graph
        .pass("foliage compact", &compact)
        .constants("cparams", &[2u32, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        .read("chunks", chunks)
        .read("picks", picks)
        .read("chunk_masks", masks)
        .read("chunk_offsets", offsets)
        .write("visible_lists", visible)
        .threads([512, 1, 1]);
    let (a, b) = (graph.read_back(commands), graph.read_back(visible));
    let done = Runner::new(&gpu).run(graph).unwrap();
    let commands = done.values::<u32>(a).unwrap();
    assert_eq!([commands[1], commands[6], commands[11]], [2, 1, 2]);
    let rows = done.values::<u32>(b).unwrap();
    assert_eq!(
        [rows[0], rows[4], rows[8], rows[32], rows[36]],
        [0, 3, 5, 0, 2]
    );
}

#[test]
fn foliage_behind_a_wall_keeps_the_picture_through_a_clear_screen() {
    let dir = tempfile::tempdir().unwrap();
    let wall = cube(dir.path(), "grid.glb", 24, false);
    let trees = cube(dir.path(), "tree.glb", 2, true);
    let screen = rendom_image::Image::from_u8(
        rendom_image::Extent2D::new(2, 2).unwrap(),
        rendom_image::PixelFormat::Rgba8,
        rendom_image::ColorSpace::Srgb,
        [15, 75, 120, 255].repeat(4),
    )
    .unwrap();
    rendom_output::write_png(&dir.path().join("screen.png"), &screen, Default::default()).unwrap();
    let objects = vec![
        object("wall", [0.0, 5.0, 1.5], [6.0, 0.2, 4.0], "red", &wall),
        crowd(&mut Rng(991), [0.0, 18.0, 1.5], [2.0, 2.0, 1.0], 1500),
        object("pane", [0.0, 2.0, 1.5], [3.0, 0.06, 3.0], "glass", &wall),
    ];
    let camera = json!({"at":0, "pos":[0,0,1.5], "target":[0,8,1.5], "vfov":50});
    let mut scene = scene(objects, &trees, camera);
    scene["looks"]["glass"] = json!({"kind":"material.screen","picture":{"source":"screen.png"},
        "values":{"clear":0.95,"gloss":0.2}});
    let shot = parity(dir.path(), &scene, [320, 180]);
    assert!(
        shot.rejected[3] > 0,
        "the covered foliage never reached its occlusion test"
    );
    let mut unoccluded = scene.clone();
    unoccluded["objects"].as_array_mut().unwrap().remove(0);
    assert_eq!(
        parity(dir.path(), &unoccluded, [320, 180]).rejected,
        [0; 4],
        "a clear screen cannot serve as an occluder"
    );
    scene["objects"].as_array_mut().unwrap().pop();
    let without_screen = render(dir.path(), &scene, [320, 180], false);
    assert!(
        shot.pixels != without_screen.pixels,
        "the clear screen did not affect the picture"
    );
}

#[test]
fn a_sharp_mirror_reflects_a_mesh_rejected_from_the_camera() {
    let dir = tempfile::tempdir().unwrap();
    let grid = cube(dir.path(), "grid.glb", 24, false);
    let bit = cube(dir.path(), "small.glb", 2, false);
    let mut mirror = object("mirror", [4.0, 8.0, 1.5], [2.0, 0.06, 1.8], "mirror", &bit);
    mirror["yaw"] = json!(-71.565);
    let objects = vec![
        object("wall", [0.0, 5.0, 1.5], [3.0, 0.2, 3.0], "red", &grid),
        crowd(&mut Rng(991), [0.0, 25.0, 1.5], [1.0, 2.0, 1.0], 1500),
        mirror,
        object("witness", [0.0, 10.0, 1.5], [1.3, 0.8, 1.5], "glow", &grid),
    ];
    let camera = json!({"at":0, "pos":[0,0,1.5], "target":[0,8,1.5], "vfov":50});
    let mut scene = scene(objects, &bit, camera);
    scene["film"] = json!({"rules":2});
    scene["looks"]["mirror"] = json!({"kind":"material.metal","values":{
        "colour":[0.9,0.9,0.9], "roughness":0.03, "roughness_spread":0, "hammer_depth":0,
    }});
    scene["looks"]["glow"] = json!({"kind":"material.plain","values":{"glow":[10,0.02,0.02]}});
    let shot = parity(dir.path(), &scene, [320, 180]);
    assert_eq!(
        shot.rejected[0], 1,
        "the camera must reject the witness mesh"
    );
    // Crop to the mirror, which stands on the right, clear of the wall and the witness.
    scene["objects"].as_array_mut().unwrap().pop();
    let without_witness = render(dir.path(), &scene, [320, 180], true);
    assert_eq!(without_witness.rejected[0], 0);
    let mirror_changed = (60..120).any(|y| {
        let start = (y * 320 + 235) * 4;
        shot.pixels[start..start + 60 * 4] != without_witness.pixels[start..start + 60 * 4]
    });
    assert!(
        mirror_changed,
        "removing the witness did not change its reflection"
    );
}
