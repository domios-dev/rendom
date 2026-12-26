//! Files made here, so that each number in them is known.

use rendom_core::math::{Vec3, cross, dot, sub};
use rendom_mesh::{Beyond, Bytes, Mesh, digest, in_scene, neighbours};
use serde_json::{Value, json};

/// A .glb from a text and its data.
fn glb(mut text: Value, mut data: Vec<u8>) -> Bytes {
    data.resize(data.len().next_multiple_of(4), 0);
    if !data.is_empty() && text.get("buffers").is_none() {
        text["buffers"] = json!([{ "byteLength": data.len() }]);
    }
    let mut text = serde_json::to_vec(&text).unwrap();
    text.resize(text.len().next_multiple_of(4), b' ');
    let mut out = b"glTF".to_vec();
    let chunk = if data.is_empty() { 0 } else { 8 + data.len() };
    for n in [2, (12 + 8 + text.len() + chunk) as u32, text.len() as u32] {
        out.extend(n.to_le_bytes());
    }
    out.extend(b"JSON");
    out.extend(text);
    if !data.is_empty() {
        out.extend((data.len() as u32).to_le_bytes());
        out.extend(b"BIN\0");
        out.extend(data);
    }
    Bytes { name: "test.glb".into(), file: out, ..Bytes::default() }
}

/// Lists of numbers, one after the other, with the views and accessors that name them.
#[derive(Default)]
struct Data {
    bytes: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
}

impl Data {
    fn add(&mut self, bytes: Vec<u8>) -> usize {
        self.views.push(json!({ "buffer": 0, "byteOffset": self.bytes.len(), "byteLength": bytes.len() }));
        self.bytes.extend(bytes);
        self.bytes.resize(self.bytes.len().next_multiple_of(4), 0);
        self.views.len() - 1
    }

    fn floats<const N: usize>(&mut self, all: &[[f32; N]]) -> usize {
        let view = self.add(all.iter().flatten().flat_map(|x| x.to_le_bytes()).collect());
        let kind = ["SCALAR", "VEC2", "VEC3", "VEC4"][N - 1];
        let edge = |pick: fn(f32, f32) -> f32| -> Vec<f32> {
            (0..N).map(|i| all.iter().map(|v| v[i]).reduce(pick).unwrap()).collect()
        };
        self.accessors.push(json!({
            "bufferView": view, "componentType": 5126, "count": all.len(), "type": kind,
            "min": edge(f32::min), "max": edge(f32::max),
        }));
        self.accessors.len() - 1
    }

    fn list(&mut self, all: &[u16]) -> usize {
        let view = self.add(all.iter().flat_map(|x| x.to_le_bytes()).collect());
        self.accessors.push(json!({ "bufferView": view, "componentType": 5123, "count": all.len(), "type": "SCALAR" }));
        self.accessors.len() - 1
    }

    /// The text around these lists.
    fn text(&self, more: Value) -> Value {
        let mut text = json!({ "asset": { "version": "2.0" }, "accessors": self.accessors, "bufferViews": self.views });
        text.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        text
    }

    fn glb(self, more: Value) -> Bytes {
        glb(self.text(more), self.bytes)
    }
}

/// A body with four corners whose faces look out, and the normal of each face at its corners.
fn body(data: &mut Data) -> Value {
    let corners: [Vec3; 4] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]];
    let faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
    let (mut places, mut normals) = (Vec::new(), Vec::new());
    for face in faces {
        let own = face.map(|n: usize| corners[n]);
        let normal = cross(sub(own[1], own[0]), sub(own[2], own[0]));
        let long = dot(normal, normal).sqrt();
        places.extend(own);
        normals.extend([normal.map(|x| x / long); 3]);
    }
    let (place, normal) = (data.floats(&places), data.floats(&normals));
    json!({ "attributes": { "POSITION": place, "NORMAL": normal } })
}

fn near(a: Vec3, b: Vec3) -> bool {
    (0..3).all(|i| (a[i] - b[i]).abs() < 1e-5)
}

fn code(bytes: &Bytes) -> String {
    let error = Mesh::of(bytes).expect_err("it must be refused");
    assert!(!error.next.is_empty(), "{error:?}");
    error.code.to_string()
}

/// Each normal must stand on its triangle and look away from the middle, however the node is turned, stretched, mirrored.
fn looks_out(mesh: &Mesh) {
    let mut middle = [0.0; 3];
    for corner in &mesh.corners {
        middle = std::array::from_fn(|i| middle[i] + corner.place[i] / mesh.corners.len() as f32);
    }
    for triangle in &mesh.triangles {
        let own = triangle.map(|n| mesh.corners[n as usize]);
        let side = [sub(own[1].place, own[0].place), sub(own[2].place, own[0].place)];
        for corner in own {
            assert!((dot(corner.normal, corner.normal) - 1.0).abs() < 1e-5);
            for side in side {
                assert!(dot(corner.normal, side).abs() < 1e-5 * dot(side, side).sqrt(), "{corner:?} leans on {side:?}");
            }
            assert!(dot(corner.normal, sub(corner.place, middle)) > 0.0, "{corner:?} looks in");
        }
    }
}

fn one_body(node: Value) -> Mesh {
    let mut data = Data::default();
    let primitive = body(&mut data);
    let bytes = data.glb(json!({ "nodes": [node], "meshes": [{ "name": "Stone", "primitives": [primitive] }] }));
    Mesh::of(&bytes).unwrap()
}

#[test]
fn up_is_up_and_the_front_looks_to_the_viewer() {
    let mesh = one_body(json!({ "mesh": 0 }));
    // the file: x 0..1, y (up) 0..2, z (front) 0..3
    assert_eq!(mesh.bounds, [[0.0, -3.0, 0.0], [1.0, 0.0, 2.0]]);
    assert_eq!(mesh.size(), [1.0, 3.0, 2.0]);
    assert_eq!(mesh.triangles.len(), 4);
    assert_eq!(mesh.parts[0].node, "Stone");
    assert_eq!(mesh.ignored, Vec::<String>::new());
    looks_out(&mesh);
    // turning around must not turn a triangle inside out
    for t in &mesh.triangles {
        let own = t.map(|n| mesh.corners[n as usize]);
        assert!(dot(cross(sub(own[1].place, own[0].place), sub(own[2].place, own[0].place)), own[0].normal) > 0.0);
    }
}

#[test]
fn normals_stay_right_when_a_node_is_stretched_turned_or_mirrored() {
    let turn = [0.18257419, 0.36514837, 0.54772256, 0.73029674];
    for scale in [[4.0, 0.5, 1.0], [-1.0, 1.0, 1.0], [-3.0, 0.2, 1.5], [-1.0, -2.0, -0.3], [1e-4, 1e-4, 1e-4]] {
        // far away a float cannot tell the corners of a tiny body apart
        let far = if scale[0] < 1e-3 && scale[0] > 0.0 { 0.0 } else { 1.0 };
        looks_out(&one_body(json!({ "mesh": 0, "scale": scale, "rotation": turn, "translation": [far, -far, 2.0 * far] })));
    }
}

#[test]
fn nodes_are_unfolded_in_their_order() {
    let mut data = Data::default();
    let primitive = body(&mut data);
    let bytes = data.glb(json!({
        "scene": 0, "scenes": [{ "nodes": [0] }],
        "nodes": [
            { "name": "all", "translation": [10, 0, 0], "scale": [2, 2, 2], "children": [2, 1] },
            { "name": "second", "mesh": 0, "translation": [0, 1, 0] },
            { "name": "first", "mesh": 0 },
            { "name": "in no scene", "mesh": 0 },
        ],
        "meshes": [{ "primitives": [primitive] }],
    }));
    let mesh = Mesh::of(&bytes).unwrap();
    let names: Vec<&str> = mesh.parts.iter().map(|part| part.node.as_str()).collect();
    assert_eq!(names, ["first", "second"]);
    assert_eq!(mesh.bounds, [[10.0, -6.0, 0.0], [12.0, 0.0, 6.0]]);
    assert_eq!((mesh.parts[1].first, mesh.parts[1].count), (4, 4));
    let lowest = mesh.triangles[4..].iter().flatten().map(|n| mesh.corners[*n as usize].place[2]).fold(9.0, f32::min);
    assert_eq!(lowest, 2.0, "moved by the parent's size");
}

#[test]
fn without_normals_it_is_faceted_and_flat_triangles_go() {
    let mut data = Data::default();
    let place = data.floats(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    let list = data.list(&[0, 2, 1, 0, 1, 3, 0, 1, 1]);
    let bytes = data.glb(json!({
        "nodes": [{ "mesh": 0 }],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": place }, "indices": list }] }],
    }));
    let mesh = Mesh::of(&bytes).unwrap();
    assert_eq!(mesh.triangles.len(), 2);
    assert_eq!(mesh.ignored, ["1 triangles without area"]);
    looks_out_of_its_faces(&mesh);
}

fn looks_out_of_its_faces(mesh: &Mesh) {
    for t in &mesh.triangles {
        let own = t.map(|n| mesh.corners[n as usize]);
        let normal = cross(sub(own[1].place, own[0].place), sub(own[2].place, own[0].place));
        let long = dot(normal, normal).sqrt();
        assert!(own.iter().all(|corner| near(corner.normal, normal.map(|x| x / long))));
    }
}

#[test]
fn strips_and_fans_become_triangles_that_look_one_way() {
    for (mode, places) in [
        (5, [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]),
        (6, [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]),
    ] {
        let mut data = Data::default();
        let place = data.floats(&places);
        let bytes = data.glb(json!({
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": place }, "mode": mode }] }],
        }));
        let mesh = Mesh::of(&bytes).unwrap();
        assert_eq!(mesh.triangles.len(), 2, "mode {mode}");
        assert!(mesh.corners.iter().all(|corner| near(corner.normal, [0.0, -1.0, 0.0])), "mode {mode}");
    }
}

/// Two by one: red, then half clear blue.
fn small_png() -> Vec<u8> {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, 2, 1);
    encoder.set_color(png::ColorType::Rgba);
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(&[255, 0, 0, 255, 0, 0, 255, 128]).unwrap();
    writer.finish().unwrap();
    out
}

fn painted(data: &mut Data) -> Value {
    let place = data.floats(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    let uv = data.floats(&[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]);
    json!({
        "nodes": [{ "name": "Old Oak.001", "mesh": 0 }],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": place, "TEXCOORD_0": uv }, "material": 0 }] }],
        "materials": [{
            "name": "Leaves (summer)", "alphaMode": "MASK", "alphaCutoff": 0.25,
            "emissiveFactor": [0, 0.5, 1], "extensions": { "KHR_materials_emissive_strength": { "emissiveStrength": 4 } },
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.5, 0.25, 1, 1], "roughnessFactor": 0.75, "metallicFactor": 0.125,
                "baseColorTexture": { "index": 0, "extensions": { "KHR_texture_transform": { "scale": [2, 3], "offset": [0.5, 0] } } },
            },
        }],
        "textures": [{ "source": 0, "sampler": 0 }],
        "samplers": [{ "wrapS": 33071, "wrapT": 33648 }],
    })
}

#[test]
fn colours_and_pictures_arrive() {
    let mut data = Data::default();
    let mut text = painted(&mut data);
    let view = data.add(small_png());
    text["images"] = json!([{ "bufferView": view, "mimeType": "image/png", "name": "leaf" }]);
    let mesh = Mesh::of(&data.glb(text)).unwrap();
    let own = &mesh.materials[0];
    assert_eq!((own.colour, own.rough, own.metal), ([0.5, 0.25, 1.0, 1.0], 0.75, 0.125));
    assert_eq!((own.glow, own.cut), ([0.0, 2.0, 4.0], Some(0.25)));
    let paint = own.colour_picture.unwrap();
    assert_eq!((paint.picture, paint.beyond), (0, [Beyond::Hold, Beyond::Mirror]));
    assert_eq!((mesh.pictures[0].size, mesh.pictures[0].name.as_str()), ([2, 1], "leaf"));
    assert_eq!(mesh.pictures[0].pixels, [255, 0, 0, 255, 0, 0, 255, 128]);
    let uv: Vec<[f32; 2]> = mesh.corners.iter().map(|corner| corner.uv).collect();
    assert_eq!(uv, [[0.5, 0.0], [2.5, 0.0], [0.5, 3.0]]);
    assert_eq!(mesh.names(&mesh.parts[0]), ["old_oak_001/leaves_summer", "old_oak_001", "leaves_summer"]);
}

#[test]
fn a_gltf_takes_what_lies_beside_it() {
    let dir = tempfile::tempdir().unwrap();
    let mut data = Data::default();
    let mut more = painted(&mut data);
    more["images"] = json!([{ "uri": "a%20leaf.png" }]);
    more["buffers"] = json!([{ "uri": "oak.bin", "byteLength": data.bytes.len() }]);
    let file = dir.path().join("oak.gltf");
    std::fs::write(&file, serde_json::to_vec(&data.text(more)).unwrap()).unwrap();
    std::fs::write(dir.path().join("oak.bin"), &data.bytes).unwrap();

    let missing = Bytes::read(&file).unwrap_err();
    assert_eq!(missing.code.to_string(), "mesh.picture");
    assert!(missing.message.contains("a leaf.png"), "{}", missing.message);

    std::fs::write(dir.path().join("a leaf.png"), small_png()).unwrap();
    let bytes = Bytes::read(&file).unwrap();
    assert_eq!(neighbours(&bytes).unwrap().len(), 2);
    assert_eq!(Mesh::of(&bytes).unwrap().pictures[0].size, [2, 1]);
    // a neighbour that changes makes another mesh of it
    let mut other = bytes.clone();
    other.beside.get_mut("a%20leaf.png").unwrap()[0] ^= 1;
    assert_ne!(digest(&bytes), digest(&other));
    assert_eq!(code(&other), "mesh.picture");

    std::fs::remove_file(dir.path().join("oak.bin")).unwrap();
    assert_eq!(Bytes::read(&file).unwrap_err().code.to_string(), "mesh.file");
    assert_eq!(Bytes::read(&dir.path().join("none.glb")).unwrap_err().code.to_string(), "mesh.file");
}

#[test]
fn data_may_stand_in_the_text() {
    // three places, 36 bytes: (0,0,0) (1,0,0) (0,1,0)
    let uri = "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA";
    let text = |uri: &str| {
        let text = json!({
            "asset": { "version": "2.0" }, "buffers": [{ "uri": uri, "byteLength": 36 }],
            "bufferViews": [{ "buffer": 0, "byteLength": 36 }],
            "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0] }],
            "nodes": [{ "mesh": 0 }], "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
        });
        Bytes { name: "a.gltf".into(), file: serde_json::to_vec(&text).unwrap(), ..Bytes::default() }
    };
    assert_eq!(Mesh::of(&text(uri)).unwrap().bounds, [[0.0; 3], [1.0, 0.0, 1.0]]);
    assert_eq!(code(&text(&uri[..60])), "mesh.file");
    assert_eq!(code(&text(&uri.replace("AAAA", "A?AA"))), "mesh.file");
    for outside in ["../oak.bin", "C:/oak.bin", "/oak.bin", "https://example.org/oak.bin"] {
        assert_eq!(neighbours(&text(outside)).unwrap_err().code.to_string(), "mesh.file", "{outside}");
    }
}

#[test]
fn what_would_leave_a_hole_is_refused_with_a_next_step() {
    let plain = |change: &dyn Fn(&mut Value)| {
        let mut data = Data::default();
        let place = data.floats(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let list = data.list(&[0, 1, 2]);
        let mut text = data.text(json!({
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": place }, "indices": list }] }],
        }));
        change(&mut text);
        glb(text, data.bytes)
    };
    assert!(Mesh::of(&plain(&|_| {})).is_ok());
    let need = |what: &'static str| move |text: &mut Value| {
        text["extensionsUsed"] = json!([what]);
        text["extensionsRequired"] = json!([what]);
    };
    assert_eq!(code(&plain(&need("KHR_draco_mesh_compression"))), "mesh.packed");
    assert_eq!(code(&plain(&need("EXT_meshopt_compression"))), "mesh.packed");
    assert_eq!(code(&plain(&need("ACME_other"))), "mesh.file");
    assert!(Mesh::of(&plain(&need("KHR_materials_unlit"))).is_ok());
    // more numbers than there are bytes
    assert_eq!(code(&plain(&|text| text["accessors"][0]["count"] = json!(4000))), "mesh.file");
    assert_eq!(code(&plain(&|text| text["bufferViews"][0]["byteLength"] = json!(9000))), "mesh.file");
    // a corner that is not there: two places, indices 0 1 2
    assert_eq!(code(&plain(&|text| text["accessors"][0]["count"] = json!(2))), "mesh.numbers");
    assert_eq!(code(&plain(&|text| text["nodes"][0]["translation"] = json!([1e39, 0, 0]))), "mesh.numbers");
    assert_eq!(code(&plain(&|text| text["meshes"][0]["primitives"][0]["mode"] = json!(1))), "mesh.file");
    assert_eq!(code(&plain(&|text| text["nodes"] = json!([{ "scale": [0, 0, 0], "mesh": 0 }]))), "mesh.file");

    let whole = plain(&|_| {});
    for end in [0, 3, 11, 40, whole.file.len() - 8] {
        assert_eq!(code(&Bytes { file: whole.file[..end].to_vec(), ..whole.clone() }), "mesh.file", "cut at {end}");
    }
    assert_eq!(code(&Bytes { file: b"solid cube".to_vec(), ..whole }), "mesh.file");
}

#[test]
fn no_damaged_byte_makes_it_fall_over() {
    let mut data = Data::default();
    let mut text = painted(&mut data);
    let view = data.add(small_png());
    text["images"] = json!([{ "bufferView": view, "mimeType": "image/png" }]);
    let whole = data.glb(text);
    // each byte once, read or refused: a panic would fail the test
    for at in 0..whole.file.len() {
        for change in [0x01, 0x80, 0xff] {
            let mut own = whole.clone();
            own.file[at] ^= change;
            let _ = Mesh::of(&own);
        }
    }
}

#[test]
fn what_is_not_drawn_is_named() {
    let mut data = Data::default();
    let primitive = body(&mut data);
    let place = data.floats(&[[0.0; 3], [1.0; 3]]);
    let bytes = data.glb(json!({
        "nodes": [{ "mesh": 0 }, { "camera": 0 }],
        "cameras": [{ "type": "perspective", "perspective": { "yfov": 1, "znear": 1 } }],
        "meshes": [{ "primitives": [primitive, { "attributes": { "POSITION": place }, "mode": 1 }] }],
    }));
    assert_eq!(Mesh::of(&bytes).unwrap().ignored, ["1 cameras", "1 parts of points or lines"]);
}

#[test]
fn names_fit_into_a_scene() {
    for (file, scene) in [("Tree.001", "tree_001"), ("  Äste  (alt) ", "ste_alt"), ("3 legs", "n3_legs"), ("木", "unnamed"), ("a__b", "a_b")] {
        assert_eq!(in_scene(file), scene);
    }
}

/// One mesh for each moment, never joined, also when they have one name; the box is that of all of them.
#[test]
fn a_form_that_changes_has_a_mesh_for_each_moment() {
    let film = |ticks: Value, count: usize| {
        let mut data = Data::default();
        let primitive = body(&mut data);
        let nodes: Vec<Value> = (0..count).map(|n| json!({ "name": "man", "mesh": 0, "translation": [n, 0, 0] })).collect();
        let mut text = data.text(json!({ "nodes": nodes, "meshes": [{ "primitives": [primitive, primitive] }] }));
        text["asset"]["extras"] = json!({ "rendom": { "ticks": ticks, "box": [[-1, -3, 0], [2, 1, 2]], "error": 0.1 } });
        glb(text, data.bytes)
    };
    let mesh = Mesh::of(&film(json!([0, 2000, 4000]), 3)).unwrap();
    let moments: Vec<_> = mesh.moments.iter().map(|m| (m.tick.0, m.first, m.count)).collect();
    assert_eq!(moments, [(0, 0, 8), (2000, 8, 8), (4000, 16, 8)]);
    assert_eq!(mesh.bounds, [[-1.0, -3.0, 0.0], [3.0, 1.0, 2.0]], "never smaller than what is there");
    for (ticks, count) in [(json!([0, 2000]), 3), (json!([0, 0, 1]), 3), (json!("soon"), 1)] {
        assert_eq!(code(&film(ticks, count)), "mesh.file");
    }
}

/// Of a row of cards only those with an edge of the picture in them are asked for; empty ones are gone.
#[test]
fn only_triangles_with_an_edge_stay_cut_out() {
    // eight dots across, the left half of them there
    let mut png = Vec::new();
    let mut encoder = png::Encoder::new(&mut png, 8, 1);
    encoder.set_color(png::ColorType::Rgba);
    let dots: Vec<u8> = (0..8).flat_map(|x| [90, 90, 90, if x < 4 { 255 } else { 0 }]).collect();
    encoder.write_header().unwrap().write_image_data(&dots).unwrap();
    let file = |spans: &[[f32; 2]], extra: Value| {
        let mut data = Data::default();
        let row = |n: usize| [[n as f32, 0.0, 0.0], [n as f32 + 0.9, 0.0, 0.0], [n as f32, 1.0, 0.0]];
        let places: Vec<[f32; 3]> = (0..spans.len()).flat_map(row).collect();
        let uv: Vec<[f32; 2]> = spans.iter().flat_map(|[a, b]| [[*a, 0.5], [*b, 0.5], [*a, 0.5]]).collect();
        let (place, uv) = (data.floats(&places), data.floats(&uv));
        let view = data.add(png.clone());
        let mut text = data.text(json!({
            "nodes": [{ "name": "solid", "mesh": 1 }, { "name": "tree", "mesh": 0 }, { "name": "solid_too", "mesh": 1 }],
            "meshes": [
                { "primitives": [{ "attributes": { "POSITION": place, "TEXCOORD_0": uv }, "material": 0 }] },
                { "primitives": [{ "attributes": { "POSITION": place } }] },
            ],
            "materials": [{ "name": "leaf", "alphaMode": "MASK", "pbrMetallicRoughness": { "baseColorTexture": { "index": 0 } } }],
            "textures": [{ "source": 0 }], "images": [{ "bufferView": view, "mimeType": "image/png" }],
        }));
        text.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        Mesh::of(&glb(text, data.bytes))
    };
    // wholly there, with the edge in it, wholly empty, and there again one picture farther
    let spans = [[0.1, 0.3], [0.3, 0.7], [0.7, 0.9], [1.1, 1.3]];
    let mesh = file(&spans, json!({})).unwrap();
    let parts: Vec<_> = mesh.parts.iter().map(|p| (p.node.as_str(), p.first, p.count, p.cut)).collect();
    assert_eq!(parts, [("solid", 0, 4, false), ("tree", 4, 2, false), ("solid_too", 6, 4, false), ("tree", 10, 1, true)]);
    assert_eq!(mesh.forms(), [[0, 11, 10]]);
    let place = |n: usize| mesh.corners[mesh.triangles[n][0] as usize].place[0];
    assert_eq!([place(4), place(5), place(10)], [0.0, 3.0, 1.0]);
    // half clear counts as clear or not, as a whole
    for (alpha, left) in [(0.4, 8), (0.6, 12)] {
        let clear = json!({ "materials": [{ "alphaMode": "BLEND", "pbrMetallicRoughness": { "baseColorFactor": [1, 1, 1, alpha] } }] });
        assert_eq!(file(&spans, clear).unwrap().triangles.len(), left);
    }
}

/// `_RENDOM_PATTERN` round-trips verbatim (no glTF Y-up rotation), and meshes without it carry empty `patterns`.
#[test]
fn pattern_attribute_round_trips_verbatim_and_is_empty_when_absent() {
    let mut plain_data = Data::default();
    let p_plain = body(&mut plain_data);
    let plain_bytes = plain_data.glb(json!({ "nodes": [{ "mesh": 0 }], "meshes": [{ "primitives": [p_plain] }] }));
    let plain = Mesh::of(&plain_bytes).unwrap();
    assert!(plain.patterns.is_empty(), "absent _RENDOM_PATTERN must leave patterns empty");

    let mut data = Data::default();
    let places = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let normals = [[0.0, 0.0, 1.0]; 3];
    let want_pat = [[10.5, -2.25, 3.0], [20.5, 4.75, 1.0], [0.125, 99.0, 2.0]];
    let (pos, nrm, pat, idx) = (data.floats(&places), data.floats(&normals), data.floats(&want_pat), data.list(&[0, 1, 2]));
    let bytes = data.glb(json!({
        "nodes": [{ "mesh": 0 }],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": pos, "NORMAL": nrm, "_RENDOM_PATTERN": pat }, "indices": idx }] }],
    }));
    let mesh = Mesh::of(&bytes).unwrap();
    assert_eq!(mesh.patterns.len(), mesh.corners.len());
    assert_eq!(mesh.patterns, want_pat, "_RENDOM_PATTERN must not be rotated or altered");
    assert!(mesh.skeleton.is_none(), "unskinned mesh must carry no skeleton");
}

impl Data {
    fn u16x4(&mut self, all: &[[u16; 4]]) -> usize {
        let view = self.add(all.iter().flatten().flat_map(|x| x.to_le_bytes()).collect());
        self.accessors.push(json!({ "bufferView": view, "componentType": 5123, "count": all.len(), "type": "VEC4" }));
        self.accessors.len() - 1
    }

    fn mat4(&mut self, all: &[[[f32; 4]; 4]]) -> usize {
        let view = self.add(all.iter().flatten().flatten().flat_map(|x| x.to_le_bytes()).collect());
        self.accessors.push(json!({ "bufferView": view, "componentType": 5126, "count": all.len(), "type": "MAT4" }));
        self.accessors.len() - 1
    }

    fn scalars(&mut self, all: &[f32]) -> usize {
        let view = self.add(all.iter().flat_map(|x| x.to_le_bytes()).collect());
        let lo = all.iter().copied().reduce(f32::min).unwrap();
        let hi = all.iter().copied().reduce(f32::max).unwrap();
        self.accessors.push(json!({
            "bufferView": view, "componentType": 5126, "count": all.len(), "type": "SCALAR",
            "min": [lo], "max": [hi],
        }));
        self.accessors.len() - 1
    }
}

/// Builds a small 2-bone skinned tube (height 2 along glTF +Y = engine +Z) with a non-joint root
/// and an animation clip bending the upper bone by 90 degrees and translating the root.
fn two_bone_arm_glb() -> Bytes {
    let mut data = Data::default();
    let mut places: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut joints: Vec<[u16; 4]> = Vec::new();
    let mut weights: Vec<[f32; 4]> = Vec::new();
    let rings = 9usize;
    let sides = 8usize;
    for r in 0..rings {
        let y = 2.0 * r as f32 / (rings - 1) as f32;
        let w1 = ((y - 0.5) / 1.0).clamp(0.0, 1.0);
        let w0 = 1.0 - w1;
        for s in 0..sides {
            let a = std::f32::consts::TAU * s as f32 / sides as f32;
            let (ca, sa) = (a.cos(), a.sin());
            places.push([0.2 * ca, y, 0.2 * sa]);
            normals.push([ca, 0.0, sa]);
            joints.push([0, 1, 0, 0]);
            weights.push([w0, w1, 0.0, 0.0]);
        }
    }
    let mut indices: Vec<u16> = Vec::new();
    for r in 0..rings - 1 {
        for s in 0..sides {
            let ns = (s + 1) % sides;
            let a = (r * sides + s) as u16;
            let b = (r * sides + ns) as u16;
            let c = ((r + 1) * sides + s) as u16;
            let d = ((r + 1) * sides + ns) as u16;
            indices.extend([a, c, b, b, c, d]);
        }
    }
    let pos_acc = data.floats(&places);
    let nrm_acc = data.floats(&normals);
    let jnt_acc = data.u16x4(&joints);
    let wgt_acc = data.floats(&weights);
    let idx_acc = data.list(&indices);
    // Inverse bind matrices (column-major): bone 0 at (0,0,0), bone 1 at (0,1,0) in glTF Y-up
    let ibm0 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
    let ibm1 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 1.0]];
    let ibm_acc = data.mat4(&[ibm0, ibm1]);

    // Animation: 0 -> 1 s. Bone 1 bends +90 deg around glTF +X (engine +X: tilts +Z toward -Y),
    // and root node (node 0, non-joint parent!) translates along glTF +Z (engine -Y) by 0.5 m.
    let times = data.scalars(&[0.0, 0.5, 1.0]);
    let s45 = (std::f32::consts::FRAC_PI_4 * 0.5).sin();
    let c45 = (std::f32::consts::FRAC_PI_4 * 0.5).cos();
    let s90 = (std::f32::consts::FRAC_PI_2 * 0.5).sin();
    let c90 = (std::f32::consts::FRAC_PI_2 * 0.5).cos();
    let rots = data.floats(&[[0.0, 0.0, 0.0, 1.0], [s45, 0.0, 0.0, c45], [s90, 0.0, 0.0, c90]]);
    let root_tr = data.floats(&[[0.0, 0.0, 0.0], [0.0, 0.0, 0.25], [0.0, 0.0, 0.5]]);
    let scales = data.floats(&[[1.0, 1.0, 1.0], [1.2, 1.0, 0.8], [1.0, 1.0, 1.0]]);

    data.glb(json!({
        "scene": 0,
        "scenes": [{ "nodes": [0, 3] }],
        "nodes": [
            { "name": "rig_root", "children": [1] },
            { "name": "lower", "children": [2] },
            { "name": "upper", "translation": [0.0, 1.0, 0.0] },
            { "name": "arm_mesh", "mesh": 0, "skin": 0 }
        ],
        "skins": [{ "joints": [1, 2], "inverseBindMatrices": ibm_acc }],
        "meshes": [{
            "name": "arm",
            "primitives": [{
                "attributes": { "POSITION": pos_acc, "NORMAL": nrm_acc, "JOINTS_0": jnt_acc, "WEIGHTS_0": wgt_acc },
                "indices": idx_acc
            }]
        }],
        "animations": [{
            "name": "bend",
            "channels": [
                { "sampler": 0, "target": { "node": 2, "path": "rotation" } },
                { "sampler": 1, "target": { "node": 0, "path": "translation" } },
                { "sampler": 2, "target": { "node": 1, "path": "scale" } }
            ],
            "samplers": [
                { "input": times, "interpolation": "LINEAR", "output": rots },
                { "input": times, "interpolation": "LINEAR", "output": root_tr },
                { "input": times, "interpolation": "LINEAR", "output": scales }
            ]
        }]
    }))
}

#[test]
fn skeleton_weights_and_animation_clips_are_kept_and_skinned_on_cpu() {
    let bytes = two_bone_arm_glb();
    let mesh = Mesh::of(&bytes).unwrap();
    assert!(mesh.ignored.is_empty(), "skeleton and its clip must not be ignored: {:?}", mesh.ignored);
    let skel = mesh.skeleton.as_ref().expect("skeleton kept");
    assert_eq!(skel.joints.len(), 2);
    assert_eq!(skel.nodes.len(), 3, "non-joint parent rig_root + 2 joints");
    assert_eq!(skel.weights.len(), mesh.corners.len());
    assert_eq!(skel.rest_places.len(), mesh.corners.len());
    assert_eq!(skel.rest_normals.len(), mesh.corners.len());
    assert_eq!(skel.clips.len(), 1);
    assert_eq!(skel.clips[0].name, "bend");
    assert!((skel.clips[0].duration - 1.0).abs() < 1e-6);

    // Rest pose matches default mesh corners bit-closely.
    let rest = skel.skin(&skel.rest_bones());
    for (i, c) in mesh.corners.iter().enumerate() {
        assert!(near(rest.places[i], c.place), "rest place {i}: {:?} vs {:?}", rest.places[i], c.place);
        assert!(near(rest.normals[i], c.normal), "rest normal {i}: {:?} vs {:?}", rest.normals[i], c.normal);
    }

    // At t = 1.0: root moved to engine (0, -0.5, 0); bone 1 rotated +90 deg around +X at z=1.
    // A tip corner originally at glTF (0.2, 2.0, 0) = engine (0.2, 0, 2.0):
    // local offset from joint 1 (0, 0, 1) is (0.2, 0, 1.0).
    // +90 deg around +X maps (0, 0, 1) -> (0, -1, 0), so relative to root it is (0.2, -1.0, 1.0),
    // plus root translation (0, -0.5, 0) -> (0.2, -1.5, 1.0)!
    let posed = skel.skin(&skel.bones_at(0, 1.0, false));
    let tip_idx = skel
        .rest_places
        .iter()
        .position(|p| (p[0] - 0.2).abs() < 1e-4 && p[1].abs() < 1e-4 && (p[2] - 2.0).abs() < 1e-4)
        .expect("tip corner");
    assert!(near(posed.places[tip_idx], [0.2, -1.5, 1.0]), "got {:?}", posed.places[tip_idx]);
    assert!(near(posed.normals[tip_idx], [1.0, 0.0, 0.0]), "got {:?}", posed.normals[tip_idx]);

    // At t = 0.5 (non-uniform scale [1.2, 0.8, 1.0] in engine axes on bone 0): normals stay unit length and finite.
    let mid = skel.skin(&skel.bones_at(0, 0.5, false));
    for (p, n) in mid.places.iter().zip(&mid.normals) {
        assert!(p.iter().all(|v| v.is_finite()));
        assert!((dot(*n, *n) - 1.0).abs() < 1e-4, "normal not unit: {n:?}");
    }
    // Looping wraps cleanly: t = 1.5 matches t = 0.5.
    let wrapped = skel.skin(&skel.bones_at(0, 1.5, true));
    for (a, b) in mid.places.iter().zip(&wrapped.places) {
        assert!(near(*a, *b));
    }
}

#[test]
fn frame_from_axes_and_bones_from_world_compose_rigidly() {
    use rendom_mesh::{bone_rotation, frame_from_axes, invert_rigid, mul_bone};
    let rest_frame = frame_from_axes([0.1, -0.2, 0.9], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
    let inv = invert_rigid(&rest_frame);
    let id = mul_bone(&rest_frame, &inv);
    for r in 0..3 {
        for c in 0..4 {
            let want = if r == c { 1.0 } else { 0.0 };
            assert!((id[r][c] - want).abs() < 1e-5, "id[{r}][{c}] = {}", id[r][c]);
        }
    }
    let tilted = frame_from_axes([0.5, 0.3, 1.1], [0.2, 0.6, 0.8], [0.9, -0.1, 0.2]);
    let q = bone_rotation(&tilted);
    let qlen: f32 = q.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((qlen - 1.0).abs() < 1e-5, "quaternion length {qlen}");
    // Verify rotated local Z axis equals normalized primary direction.
    let rz = rendom_core::math::rotate(q, [0.0, 0.0, 1.0]);
    let want_z = rendom_core::math::normalize([0.2, 0.6, 0.8]);
    assert!(near(rz, want_z), "rotated Z {rz:?} vs {want_z:?}");
}

#[test]
fn damaged_bytes_in_skinned_glb_never_panic() {
    let whole = two_bone_arm_glb();
    for at in 0..whole.file.len() {
        for change in [0x01, 0x80, 0xff] {
            let mut own = whole.clone();
            own.file[at] ^= change;
            let _ = Mesh::of(&own);
        }
    }
}

/// Zero-weight vertices stay rigidly with the object; negative/NaN/subnormal weights never produce Inf/NaN.
#[test]
fn zero_weight_vertex_stays_with_object_and_bad_weights_never_nan() {
    let make = |w0: [f32; 4]| {
        let mut data = Data::default();
        let places = [[0.25, 0.5, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let normals = [[0.0, 0.0, 1.0]; 3];
        let joints = [[0u16, 0, 0, 0]; 3];
        let weights = [w0, [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]];
        let (pos, nrm, jnt, wgt, idx) = (
            data.floats(&places),
            data.floats(&normals),
            data.u16x4(&joints),
            data.floats(&weights),
            data.list(&[0, 1, 2]),
        );
        let ibm = data.mat4(&[[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]]);
        data.glb(json!({
            "nodes": [
                { "name": "root", "translation": [0.0, 0.0, 0.0] },
                { "name": "mesh", "mesh": 0, "skin": 0, "translation": [2.0, 0.0, 0.0] },
            ],
            "skins": [{ "joints": [0], "inverseBindMatrices": ibm }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": pos, "NORMAL": nrm, "JOINTS_0": jnt, "WEIGHTS_0": wgt }, "indices": idx }] }],
        }))
    };

    // 1) Zero-weight vertex stays rigidly with its mesh node (translation [2, 0, 0]) even when joint moves.
    let zero = Mesh::of(&make([0.0, 0.0, 0.0, 0.0])).expect("zero-weight vertex should load");
    let skel = zero.skeleton.as_ref().unwrap();
    let moved_bone = [[1.0, 0.0, 0.0, 5.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
    let out = skel.skin(&[moved_bone]);
    // Vertex 0 (zero weight) stays at its bind place [0.25, 0, 0.5]; vertex 1 (weight 1) moves by +5 along X to [6, 0, 0].
    assert!(near(out.places[0], [0.25, 0.0, 0.5]), "zero-weight corner moved: {:?}", out.places[0]);
    assert!(near(out.places[1], [6.0, 0.0, 0.0]), "weighted corner did not move: {:?}", out.places[1]);

    // 2) Negative cancelling weights must be refused (never produce Inf/NaN).
    assert!(Mesh::of(&make([0.5, -0.5, 1e-8, 0.0])).is_err(), "negative weights must be refused");

    // 3) Subnormal positive weight must never produce Inf/NaN.
    let sub = Mesh::of(&make([1e-40, 0.0, 0.0, 0.0])).expect("subnormal positive weight should not fail with NaN");
    let sw = &sub.skeleton.as_ref().unwrap().weights[0].weights;
    assert!(sw.iter().all(|x| x.is_finite()), "non-finite weights: {sw:?}");
}

/// More than 4 weights (`JOINTS_1`/`WEIGHTS_1`) keeps the 4 largest normalized to 1 and records one line in `ignored`.
#[test]
fn more_than_four_weights_keeps_top_four_and_notes_ignored() {
    let mut data = Data::default();
    let places = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let normals = [[0.0, 0.0, 1.0]; 3];
    let j0 = [[0u16, 1, 2, 3]; 3];
    let w0 = [[0.1f32, 0.1, 0.1, 0.1]; 3];
    let j1 = [[4u16, 0, 0, 0]; 3];
    let w1 = [[0.6f32, 0.0, 0.0, 0.0]; 3];
    let (pos, nrm, j0a, w0a, j1a, w1a, idx) = (
        data.floats(&places),
        data.floats(&normals),
        data.u16x4(&j0),
        data.floats(&w0),
        data.u16x4(&j1),
        data.floats(&w1),
        data.list(&[0, 1, 2]),
    );
    let id = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
    let ibm = data.mat4(&[id; 5]);
    let bytes = data.glb(json!({
        "nodes": [
            { "name": "b0" }, { "name": "b1" }, { "name": "b2" }, { "name": "b3" }, { "name": "b4" },
            { "name": "m", "mesh": 0, "skin": 0 }
        ],
        "skins": [{ "joints": [0, 1, 2, 3, 4], "inverseBindMatrices": ibm }],
        "meshes": [{ "primitives": [{
            "attributes": {
                "POSITION": pos, "NORMAL": nrm,
                "JOINTS_0": j0a, "WEIGHTS_0": w0a,
                "JOINTS_1": j1a, "WEIGHTS_1": w1a
            },
            "indices": idx
        }] }],
    }));
    let mesh = Mesh::of(&bytes).unwrap();
    let skel = mesh.skeleton.as_ref().unwrap();
    let sw = skel.weights[0];
    let sum: f32 = sw.weights.iter().sum();
    assert!((sum - 1.0).abs() < 1e-5, "weights sum = {sum}");
    let pos4 = sw.joints.iter().position(|&j| j == 4).expect("dominant joint 4 from WEIGHTS_1 must be kept");
    assert!((sw.weights[pos4] - (0.6 / 0.9)).abs() < 1e-4, "joint 4 weight = {}", sw.weights[pos4]);
    assert!(mesh.ignored.iter().any(|s| s.contains("4")), "expected ignored note for >4 weights: {:?}", mesh.ignored);
}

/// A mesh carrying both a skeleton and multiple `--frames` moments is refused cleanly.
#[test]
fn skeleton_with_multiple_moments_is_refused() {
    let mut data = Data::default();
    let places = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let joints = [[0u16, 0, 0, 0]; 3];
    let weights = [[1.0f32, 0.0, 0.0, 0.0]; 3];
    let (pos, jnt, wgt, idx) = (data.floats(&places), data.u16x4(&joints), data.floats(&weights), data.list(&[0, 1, 2]));
    let id = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
    let ibm = data.mat4(&[id]);
    let mut text = data.text(json!({
        "nodes": [
            { "name": "b0" },
            { "name": "f0", "mesh": 0, "skin": 0 },
            { "name": "f1", "mesh": 0, "skin": 0 }
        ],
        "skins": [{ "joints": [0], "inverseBindMatrices": ibm }],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": pos, "JOINTS_0": jnt, "WEIGHTS_0": wgt }, "indices": idx }] }],
    }));
    text["asset"]["extras"] = json!({ "rendom": { "ticks": [0, 2000], "box": [[-1, -1, -1], [2, 2, 2]], "error": 0.1 } });
    let bytes = glb(text, data.bytes);
    assert_eq!(code(&bytes), "mesh.file");
}

/// Valid glTF 2.0 channels without `target.node` or with `KHR_animation_pointer` do not break static or skinned files.
#[test]
fn animations_without_node_or_with_pointer_are_skipped_cleanly() {
    // 1) Non-skinned file with KHR_animation_pointer channel (no target.node, path="pointer")
    let mut data = Data::default();
    let prim = body(&mut data);
    let times = data.scalars(&[0.0, 1.0]);
    let vals = data.scalars(&[0.0, 1.0]);
    let bytes = data.glb(json!({
        "nodes": [{ "name": "rock", "mesh": 0 }],
        "meshes": [{ "primitives": [prim] }],
        "animations": [{
            "name": "fade",
            "samplers": [{ "input": times, "output": vals }],
            "channels": [{ "sampler": 0, "target": { "path": "pointer" } }]
        }],
    }));
    let mesh = Mesh::of(&bytes).expect("static glTF with KHR_animation_pointer must load as before");
    assert!(mesh.skeleton.is_none());
    assert!(mesh.ignored.iter().any(|s| s.contains("animations")));

    // 2) Skinned file with one valid bone channel + one node-less pointer channel
    let mut data = Data::default();
    let places = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let joints = [[0u16, 0, 0, 0]; 3];
    let weights = [[1.0f32, 0.0, 0.0, 0.0]; 3];
    let (pos, jnt, wgt, idx) = (data.floats(&places), data.u16x4(&joints), data.floats(&weights), data.list(&[0, 1, 2]));
    let id = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
    let ibm = data.mat4(&[id]);
    let times = data.scalars(&[0.0, 1.0]);
    let trs = data.floats(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]);
    let ptr_v = data.scalars(&[0.0, 1.0]);
    let bytes = data.glb(json!({
        "nodes": [{ "name": "b0" }, { "name": "m", "mesh": 0, "skin": 0 }],
        "skins": [{ "joints": [0], "inverseBindMatrices": ibm }],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": pos, "JOINTS_0": jnt, "WEIGHTS_0": wgt }, "indices": idx }] }],
        "animations": [{
            "name": "mixed",
            "samplers": [
                { "input": times, "output": trs },
                { "input": times, "output": ptr_v }
            ],
            "channels": [
                { "sampler": 0, "target": { "node": 0, "path": "translation" } },
                { "sampler": 1, "target": { "path": "pointer" } }
            ]
        }],
    }));
    let mesh = Mesh::of(&bytes).expect("skinned glTF with extra node-less channel must skip it cleanly");
    let skel = mesh.skeleton.as_ref().unwrap();
    assert_eq!(skel.clips.len(), 1);
    assert_eq!(skel.clips[0].channels.len(), 1);
}

/// Selective moment loading decodes only the moments needed for requested ticks, follows exact hold
/// semantics across all boundary cases, preserves full-sequence `bounds`, and matches the corresponding
/// slice of `Mesh::of` corner-for-corner, triangle-for-triangle, and pattern-for-pattern.
#[test]
fn read_moments_loads_only_requested_moments_preserving_bounds_and_geometry() {
    use rendom_core::Tick;

    // Build a 4-moment GLB with distinct triangle counts, positions, and _RENDOM_PATTERN per moment.
    let mut data = Data::default();
    let mut meshes_json = Vec::new();
    let mut nodes_json = Vec::new();
    let ticks = [1000i64, 3000, 5000, 7000];
    for (m, &tick) in ticks.iter().enumerate() {
        let base_x = m as f32 * 5.0;
        // Moment m has (m + 1) distinct triangles so triangle/corner counts differ across moments.
        let mut places: Vec<[f32; 3]> = Vec::new();
        let mut normals: Vec<[f32; 3]> = Vec::new();
        let mut patterns: Vec<[f32; 3]> = Vec::new();
        let mut indices: Vec<u16> = Vec::new();
        for t in 0..=(m as u32) {
            let y0 = t as f32 * 2.0;
            let base = places.len() as u16;
            places.push([base_x, y0, 0.0]);
            places.push([base_x + 1.0, y0, 0.0]);
            places.push([base_x, y0 + 1.0, 0.5 + m as f32]);
            normals.extend([[0.0, 0.0, 1.0]; 3]);
            let p_tag = tick as f32 * 0.001;
            patterns.push([p_tag, y0, 1.0]);
            patterns.push([p_tag, y0, 2.0]);
            patterns.push([p_tag, y0, 3.0]);
            indices.extend([base, base + 1, base + 2]);
        }
        let pos = data.floats(&places);
        let nrm = data.floats(&normals);
        let pat = data.floats(&patterns);
        let idx = data.list(&indices);
        let label = format!("fig.{m:04}");
        meshes_json.push(json!({
            "name": label,
            "primitives": [{
                "attributes": { "POSITION": pos, "NORMAL": nrm, "_RENDOM_PATTERN": pat },
                "indices": idx,
            }]
        }));
        nodes_json.push(json!({ "name": label, "mesh": m }));
    }
    // Engine axes: glTF (x, y, z) -> engine (x, -z, y).
    // Full sequence spans x in [0, 16], y in [-3.5, 0], z in [0, 7].
    let full_box = [[0.0, -3.5, 0.0], [16.0, 0.0, 7.0]];
    let mut text = data.text(json!({ "nodes": nodes_json, "meshes": meshes_json }));
    text["asset"]["extras"] = json!({ "rendom": { "ticks": ticks, "box": full_box } });
    let bytes = glb(text, data.bytes);

    let full = Mesh::of(&bytes).unwrap();
    assert_eq!(full.moments.len(), 4);
    assert_eq!(full.bounds, [[0.0, -3.5, 0.0], [16.0, 0.0, 7.0]]);
    assert_eq!(Mesh::file_ticks(&bytes).unwrap(), ticks.map(Tick));

    // Helper: extracts corners, triangles, and patterns for a single moment index from a Mesh.
    let moment_slice = |mesh: &Mesh, moment_idx: usize| {
        let m = mesh.moments[moment_idx];
        let tris = &mesh.triangles[m.first as usize..(m.first + m.count) as usize];
        let mut out_tris = Vec::with_capacity(tris.len());
        let mut out_corners = Vec::new();
        let mut out_patterns = Vec::new();
        let mut remap = std::collections::BTreeMap::new();
        for &tri in tris {
            let remapped = tri.map(|c| {
                *remap.entry(c).or_insert_with(|| {
                    let next = out_corners.len() as u32;
                    out_corners.push(mesh.corners[c as usize]);
                    out_patterns.push(mesh.patterns[c as usize]);
                    next
                })
            });
            out_tris.push(remapped);
        }
        (m.tick, out_corners, out_tris, out_patterns)
    };

    // Boundary cases: before first tick, exact tick, between ticks, after last tick, empty slice.
    let single_cases: &[(&str, &[Tick], usize)] = &[
        ("before_first", &[Tick(-500)], 0),
        ("exact_first", &[Tick(1000)], 0),
        ("between_0_and_1", &[Tick(2999)], 0),
        ("exact_second", &[Tick(3000)], 1),
        ("between_1_and_2", &[Tick(4500)], 1),
        ("exact_third", &[Tick(5000)], 2),
        ("exact_last", &[Tick(7000)], 3),
        ("after_last", &[Tick(99999)], 3),
        ("duplicates_same_moment", &[Tick(3000), Tick(3500), Tick(4999)], 1),
        ("empty_slice_defaults_to_first", &[], 0),
    ];
    for &(label, asked, expected_idx) in single_cases {
        let lazy = Mesh::read_moments(&bytes, Some(asked)).unwrap();
        assert_eq!(lazy.moments.len(), 1, "{label}: must load exactly 1 moment");
        assert_eq!(lazy.bounds, full.bounds, "{label}: must preserve exact full-sequence bounds");
        assert_eq!(lazy.triangles.len(), full.moments[expected_idx].count as usize, "{label}: exact triangle count");
        assert_eq!(
            moment_slice(&lazy, 0),
            moment_slice(&full, expected_idx),
            "{label}: decoded moment must match Mesh::of slice corner-for-corner and triangle-for-triangle"
        );
    }

    // Shutter spanning two moments (unsorted input ticks must still produce sorted moments).
    let span = Mesh::read_moments(&bytes, Some(&[Tick(5500), Tick(2500)])).unwrap();
    assert_eq!(span.ticks(), vec![Tick(1000), Tick(5000)]);
    assert_eq!(span.bounds, full.bounds);
    assert_eq!(span.triangles.len(), (full.moments[0].count + full.moments[2].count) as usize);
    assert_eq!(moment_slice(&span, 0), moment_slice(&full, 0));
    assert_eq!(moment_slice(&span, 1), moment_slice(&full, 2));

    // Static and skeletal meshes ignore requested ticks and behave identically to Mesh::of.
    let arm = two_bone_arm_glb();
    let arm_full = Mesh::of(&arm).unwrap();
    let arm_lazy = Mesh::read_moments(&arm, Some(&[Tick(12345)])).unwrap();
    assert_eq!(arm_lazy, arm_full);

    // Multi-frame GLB with translated nodes exceeding extras.rendom.box preserves exact full bounds.
    let mut tdata = Data::default();
    let prim = body(&mut tdata);
    let tnodes: Vec<Value> = (0..3).map(|n| json!({ "name": "man", "mesh": 0, "translation": [n, 0, 0] })).collect();
    let mut ttext = tdata.text(json!({ "nodes": tnodes, "meshes": [{ "primitives": [prim] }] }));
    ttext["asset"]["extras"] = json!({ "rendom": { "ticks": [0, 2000, 4000], "box": [[-1, -3, 0], [2, 1, 2]] } });
    let tbytes = glb(ttext, tdata.bytes);
    let tfull = Mesh::of(&tbytes).unwrap();
    let tlazy = Mesh::read_moments(&tbytes, Some(&[Tick(0)])).unwrap();
    assert_eq!(tlazy.moments.len(), 1);
    assert_eq!(tlazy.bounds, tfull.bounds);
}
