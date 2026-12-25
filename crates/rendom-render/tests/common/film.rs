//! A small film with everything in it that a frame can use. Three shots of a second, six frames each.

use rendom_letters::{BuiltinFont, LetteringSettings, LoadedFont, TextSpec, build_distance_layer, set_text};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::LazyLock;

/// A small layer of words, and the box of their ink.
pub static WORDS: LazyLock<(Vec<u8>, [f32; 2])> = LazyLock::new(|| {
    let mut settings = LetteringSettings::default();
    settings.fine.resolution = 80.0;
    let spec = TextSpec::new("Oak", 0.3).with_settings(settings);
    let laid = set_text(&LoadedFont::builtin(BuiltinFont::Plain), &spec).unwrap();
    let layer = build_distance_layer(&laid).unwrap();
    let [left, low, right, top] = layer.ink_bounds;
    (layer.to_bytes(), [right - left, top - low])
});

/// A broken stone of 64 triangles.
pub const STONE: &[u8] = include_bytes!("../../../../tests/fixtures/mesh/stone.glb");

#[derive(Clone, PartialEq)]
pub struct Film {
    pub scene: Value,
    pub time: Value,
    /// Its own shaders by name.
    pub files: BTreeMap<String, String>,
    /// Pictures by name; the number says what is on them.
    pub pictures: BTreeMap<String, u32>,
}

impl Film {
    /// Writes its shaders into a new folder. The path plays no part in an identity.
    #[allow(dead_code)] // who changes a film keeps its folder
    pub fn folder(&self) -> tempfile::TempDir {
        let folder = tempfile::tempdir().unwrap();
        self.write(folder.path());
        folder
    }

    /// Writes its shaders over those of a film before it.
    pub fn write(&self, folder: &std::path::Path) {
        for (name, text) in &self.files {
            let path = folder.join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }
        for (name, number) in &self.pictures {
            let path = folder.join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            let dots = (0..24).map(|i| (number.wrapping_mul(2_654_435_761) >> (i % 24)) as u8);
            let size = rendom_image::Extent2D::new(2, 4).unwrap();
            let (format, colours) = (rendom_image::PixelFormat::Rgb8, rendom_image::ColorSpace::Srgb);
            let image = rendom_image::Image::from_u8(size, format, colours, dots.collect()).unwrap();
            rendom_output::write_png(&path, &image, Default::default()).unwrap();
        }
        std::fs::write(folder.join("words.rdl"), &WORDS.0).unwrap();
        std::fs::write(folder.join("stone.glb"), STONE).unwrap();
    }
}

pub fn film() -> Film {
    let size = json!([
        [0.9, 0.6, 0.45],
        [0.9, 0.6, 0.45],
        [0.9, 0.6, 0.45],
        [0.9, 0.6, 0.45]
    ]);
    let wall = json!({"id": {"u32": [1, 2, 3, 4]}, "seed": {"u32": [5, 6, 7, 8]},
        "rest_place": {"vec3": [[-0.45, 0, -0.225], [0.45, 0, -0.225], [-0.45, 0, 0.225], [0.45, 0, 0.225]]}, "full_size": {"vec3": size},
        "colour": {"vec3": [[1, 1, 1], [0.8, 0.9, 1], [1, 0.9, 0.7], [1, 1, 1]]},
        "start_place": {"vec3": [[-2, 0, 2], [2, 0, 2], [-1, -1, 2.5], [1, 1, 2.5]]}, "spin": {"vec3": [[0, 0, 1], [0, 1, 0], [1, 0, 0], [0, 2, 0]]},
        "lift": {"f32": [0.2, 0.2, 0.4, 0]}, "arrive": {"i32": [-2400, -1600, -800, 0]}});
    let tower = json!({"id": {"u32": [1, 2]}, "birth": {"i32": [48000, 48000]},
        "rest_place": {"vec3": [[0, 0, -0.5], [0, 0, 0.5]]}, "full_size": {"vec3": [[0.7, 0.7, 1], [0.6, 0.6, 1]]},
        "arrive": {"i32": [0, 0]}});
    let heap = json!({"id": {"u32": [1, 2, 3]}, "rest_place": {"vec3": [[0, 0, 0], [0, 0.4, 0.1], [0.2, 0.2, 0.3]]},
        "full_size": {"vec3": [[0.3, 0.3, 0.2], [0.2, 0.3, 0.3], [0.3, 0.2, 0.3]]}, "fall_after": {"i32": [0, 900, 400]},
        "fall_speed": {"vec3": [[-0.6, -0.5, 0.3], [0.5, -0.6, 0], [0, -0.9, 0.5]]}, "tumble": {"vec3": [[1, 2, 0], [0, 3, 1], [2, 0, 2]]}});
    // one copy stands from the beginning, one comes with the second shot and one with the last
    let weeds = json!({"id": {"u32": [1, 2, 3]}, "variant": {"u32": [0, 1, 0]}, "birth": {"i32": [0, 48000, 96000]},
        "rest_place": {"vec3": [[-0.7, -0.4, -0.2], [0.1, 0.2, -0.2], [0.6, -0.2, -0.2]]}, "scale": {"f32": [1, 1.3, 0.8]},
        "lean": {"vec3": [[0.2, 0, 0], [0, 0.1, 0], [-0.3, 0.1, 0]]}, "colour": {"vec3": [[1, 1, 1], [0.7, 1, 0.6], [1, 0.8, 0.8]]},
        "arrive": {"i32": [0, 0, 0]}});
    let blades = json!({"id": {"u32": [1, 2]}, "rest_place": {"vec3": [[0, 0, 0.2], [0.1, 0.05, 0.12]]},
        "full_size": {"vec3": [[0.08, 0.05, 0.4], [0.1, 0.06, 0.24]]}, "colour": {"vec3": [[1, 1, 1], [0.6, 0.9, 0.5]]}});
    let model = |name: &str, look: &str, build: Value| json!([{"name": name, "class": "wall", "size": [0.3, 0.2, 0.4], "at": [0, 0, 0], "look": look, "build": build}]);
    let motes = json!({"id": {"u32": [1, 2, 3, 4, 5]}, "rest_radius": {"f32": [0.05, 0.04, 0.06, 0.03, 0.05]},
        "rest_place": {"vec3": [[-0.6, 0, 0.3], [0.3, 0.2, -0.2], [0, -0.4, 0], [0.7, 0.1, 0.4], [-0.2, 0.5, -0.4]]}});
    let scene = json!({"schema": "rendom.scene/1", "name": "small", "frame": [9, 16], "seed": 3, "film": {},
        "models": {"tuft": model("blades", "paint", json!({"kind": "pieces", "table": blades})), "pebble": model("pebble_stone", "stone", json!({"kind": "solid"}))},
        "objects": [
            {"name": "lake", "class": "lake", "size": [60, 60, 0.2], "at": [0, 0, -0.1], "look": "lake", "build": {"kind": "plane"}},
            {"name": "wall", "class": "wall", "size": [1.8, 0.6, 0.9], "at": [-0.6, 0.3, 0.45], "look": "stone", "build": {"kind": "pieces", "table": wall,
                "operators": [{"name": "fly", "operator": "arrival", "set": {"land": "wall.hit", "flight": 0.25, "power": 2}}]}},
            {"name": "window", "class": "window", "size": [0.4, 0.05, 0.5], "at": [-0.7, -0.05, 0.5], "look": "pane"},
            {"name": "tower", "class": "tower", "size": [0.7, 0.7, 2], "at": [1.3, 0.6, 1.0], "yaw": 20, "look": "tower_stone", "build": {"kind": "pieces", "table": tower,
                "operators": [{"name": "open", "operator": "grow", "set": {"land": "tower.up", "flight": 0.3}}]}},
            {"name": "heap", "class": "wall", "size": [0.6, 0.8, 0.8], "at": [0.6, -0.9, 0.9], "look": "stone", "build": {"kind": "pieces", "table": heap,
                "operators": [{"name": "drop", "operator": "fall", "set": {"at": "crash", "floor": 0}}]}},
            {"name": "box", "class": "wall", "size": [0.4, 0.4, 0.4], "at": [0.2, -1.4, 0.2], "yaw": 30, "look": "paint"},
            {"name": "weeds", "class": "wall", "size": [1.6, 1, 0.4], "at": [-0.2, -1.6, 0.2], "look": "paint", "build": {"kind": "copies", "of": ["tuft", "pebble"], "table": weeds,
                "operators": [{"name": "open", "operator": "grow", "set": {"land": "tower.up", "flight": 0.3}}]}},
            {"name": "motes", "class": "free", "size": [2, 2, 1], "at": [0, -2, 1], "look": "motes", "build": {"kind": "points", "table": motes,
                "operators": [{"name": "air", "operator": "noise", "set": {"amount": 0.3}}]}}],
        "looks": {
            "lake": {"kind": "material.water", "values": {"ripple_height": 0.002, "roughness": 0.05}},
            "stone": {"kind": "material.slate", "values": {"snow": 0.1}},
            "tower_stone": {"kind": "material.honey", "values": {"mottle": 0.4}},
            "paint": {"kind": "material.plain", "values": {"colour": [0.5, 0.2, 0.1]}},
            "pane": {"kind": "material.pane", "values": {}},
            "motes": {"kind": "material.dust", "values": {"bright": 2}},
            "key": {"kind": "light.key", "values": {"direction": [-0.6, -0.8, 0.7], "strength": 1}},
            "lamp": {"kind": "light.spot", "values": {"place": [-3, -2, 5], "target": [0, 0, 1], "strength": 2, "angle": 40, "size": 0.05, "beam": 1}},
            "spark": {"kind": "light.small", "values": {"place": [0.8, -1, 1.2], "strength": 0.4}},
            "edge": {"kind": "light.rim", "behind": "heap", "values": {"strength": 0.5, "above": 30}},
            "night": {"kind": "light.sky", "values": {"fill": [0.02, 0.03, 0.05]}},
            "fog": {"kind": "air.fog", "values": {"dense": 0.05, "height": 1, "haze": 0.002}},
            "finish": {"kind": "picture.finish", "values": {"grain": 0.0}}},
        "tracks": {"pane.glow": [{"at": 0, "value": 1}, {"at": "flare", "value": 1}, {"at": "flare+0.1", "value": 5}, {"at": "flare+0.2", "value": 1}]},
        "shots": [
            {"name": "a", "from": 0, "to": 1, "shutter": 0.5, "camera": [
                {"at": 0, "pos": [0, -7, 1.6], "target": [0, 0, 0.9], "vfov": 38, "focus": 7, "aperture": 0.02},
                {"at": 1, "pos": [0, -7, 1.6], "target": [0, 0, 0.9], "vfov": 38, "focus": 7, "aperture": 0.02}]},
            {"name": "b", "from": 1, "to": 2, "shutter": 0.5, "camera": [{"at": 1, "pos": [2, -6, 1.2], "target": [0.3, 0, 1], "vfov": 38, "focus": 6}]},
            {"name": "c", "from": 2, "to": 4, "shutter": 0.5, "camera": [
                {"at": "go", "pos": [-1, -6, 2], "target": [0, 0, 0.8], "vfov": 40, "focus": 6},
                {"at": "go+0.2", "pos": [0, -6, 2], "target": [0, 0, 0.8], "vfov": 40, "focus": 6}]}]});
    let time = json!({"rate": [6, 1], "end": 144000,
        "strikes": {"wall.hit": 36000, "tower.up": 72000, "crash": 96000, "flare": 57600, "go": 100800}});
    Film {
        scene,
        time,
        files: BTreeMap::new(),
        pictures: BTreeMap::new(),
    }
}

/// Adds a screen with a video of seven frames that begins at a strike, and before it a picture that stands still.
#[allow(dead_code)] // not every test shows one
pub fn with_screen(mut film: Film) -> Film {
    let scene = &mut film.scene;
    let screen = json!({"name": "wide", "class": "free", "size": [1.6, 0.1, 1.2], "at": [0.2, 1.6, 1.4], "yaw": 10, "look": "show"});
    scene["objects"].as_array_mut().unwrap().push(screen);
    scene["looks"]["show"] = json!({"kind": "material.screen", "values": {"gloss": 0.5},
        "picture": [{"source": "still.png", "speed": 1.0}, {"source": "run", "start": "wall.hit", "speed": 1.0, "end": "hold"}]});
    film.files.insert(
        "run/pictures.json".into(),
        json!({"schema": "rendom.pictures/1", "rate": [6, 1], "size": [2, 4], "count": 7}).to_string(),
    );
    film.pictures = (1..8).map(|n| (format!("run/{n:06}.png"), n)).collect();
    film.pictures.insert("still.png".into(), 99);
    film
}

/// The same with a field, a surface and an operator of its own.
pub fn with_shaders() -> Film {
    let mut film = film();
    let scene = &mut film.scene;
    scene["film"] = json!({"distance": "field.slang", "operators": [{"name": "lean", "about": "leans aside", "file": "lean.slang",
        "reads": [{"name": "place", "kind": "vec3"}], "writes": [{"name": "place", "kind": "vec3"}, {"name": "heat", "kind": "f32"}], "parameters": {"at": "time", "far": "number"}}],
        "shapes": [{"name": "bell", "about": "a bell", "file": "bell.slang", "values": [{"name": "lip", "range": [0, 1], "default": 0.3, "see": "how far its rim stands out"}]}]});
    scene["tracks"]["crag.sharp"] = json!([{"at": 0, "value": 0.7}, {"at": "flare", "value": 0.7}, {"at": "flare+0.2", "value": 0.2}]);
    let objects = scene["objects"].as_array_mut().unwrap();
    objects.push(json!({"name": "ball", "class": "free", "size": [0.8, 0.8, 0.8], "at": [-1.4, -0.8, 0.4], "look": "paint", "build": {"kind": "field"}}));
    let (layer, [width, height]) = &*WORDS;
    let layer = json!({"file": "words.rdl", "digest": rendom_core::Digest::of(layer)});
    objects.push(json!({"name": "title", "class": "free", "size": [width, 0.08, height], "at": [-0.4, -2.0, 0.5], "yaw": -15, "look": "tower_stone",
        "build": {"kind": "letters", "layer": layer, "bevel": 0.01, "extra": {"arrive": {"i32": [0]}}, "operators": [{"name": "open", "operator": "grow", "set": {"land": "tower.up", "flight": 0.3}}]}}));
    // two named shapes, one of the engine, whose value a track moves, and one of the film
    objects.push(json!({"name": "crag", "class": "free", "size": [0.7, 0.6, 1.4], "at": [1.7, -1.2, 0.7], "yaw": 40, "look": "tower_stone",
        "build": {"kind": "field", "shape": "rock", "set": {"sharp": 0.7, "ledges": 0.4}, "seed": 5}}));
    objects.push(json!({"name": "bump", "class": "free", "size": [0.5, 0.5, 0.4], "at": [-1.2, -1.9, 0.2], "look": "paint",
        "build": {"kind": "field", "shape": "bell", "extra": {"arrive": {"i32": [0]}}, "operators": [{"name": "open", "operator": "grow", "set": {"land": "tower.up", "flight": 0.3}}]}}));
    // a mesh that grows, and the same file as copies that fly
    let mesh = json!({"kind": "mesh", "file": "stone.glb", "digest": rendom_core::Digest::of(STONE)});
    let mut pebble = json!({"name": "pebble", "class": "free", "size": [0.5, 0.4, 0.4], "at": [1.0, -1.9, 0.2], "yaw": 25, "look": "tower_stone", "build": mesh});
    pebble["build"]["extra"] = json!({"arrive": {"i32": [0]}});
    pebble["build"]["operators"] = json!([{"name": "open", "operator": "grow", "set": {"land": "tower.up", "flight": 0.3}}]);
    objects.push(pebble);
    let table = json!({"id": {"u32": [1, 2]}, "rest_place": {"vec3": [[-0.4, 0, 0], [0.4, 0.1, 0.1]]}, "scale": {"f32": [1, 0.7]}, "seed": {"u32": [5, 6]},
        "start_place": {"vec3": [[0, 0, 2], [0, 0, 2]]}, "arrive": {"i32": [0, 4000]}, "spin": {"vec3": [[0, 0, 0], [0, 2, 0]]}, "lift": {"f32": [0, 0]}});
    objects.push(json!({"name": "lumps", "class": "free", "size": [1.4, 0.6, 0.6], "at": [0.4, -2.4, 0.3], "look": "paint",
        "build": {"kind": "copies", "of": ["lump"], "table": table, "operators": [{"name": "fly", "operator": "arrival", "set": {"land": "tower.up", "flight": 0.3}}]}}));
    objects[3]["look"] = json!("checks");
    // a value of its own that no motion reads, and one that is written in each sample
    objects[3]["build"]["table"]["soot"] = json!({"f32": [0.2, 0.7]});
    objects[5]["look"] = json!("checks");
    objects[5]["build"] = json!({"kind": "solid", "operators": [{"name": "lean", "operator": "lean", "set": {"at": "flare", "far": 0.2}}]});
    scene["models"]["tuft"][0]["look"] = json!("checks");
    scene["models"]["lump"] = json!([{"name": "lump_body", "class": "free", "size": [0.4, 0.3, 0.3], "at": [0, 0, 0.1], "look": "tower_stone", "build": mesh}]);
    scene["looks"]["checks"] =
        json!({"kind": "material.film", "surface": "checks.slang", "values": {"dark": 0.5}});
    let files = [
        (
            "field.slang",
            "import film;\nimport names;\nFieldPoint film_distance(float3 place, FilmMoment moment)\n{\n    float3 own = place - float3(-1.4, -0.8, 0.4);\n    return { length(own) - 0.3 * (1.0 + 0.1 * filmValue(VALUE_PANE_GLOW) / 5.0), OBJECT_BALL, own };\n}\n",
        ),
        (
            "bell.slang",
            "float bell(float3 place, BellIn my)\n{\n    float half_height = 0.5 * my.size.z, r = length(place.xy);\n    float skirt = 0.5 * my.size.x * (1.0 - 0.5 * my.lip);\n    return max(length(float3(place.xy, max(place.z, 0.0))) - skirt, abs(place.z) - half_height);\n}\n",
        ),
        (
            "checks.slang",
            "import film;\nimport hit;\nimport names;\nSurface film_surface(Hit hit, float pixel, FilmMoment moment)\n{\n    float3 p = floor(hit.pattern_point * 4.0);\n    float dark = fmod(abs(p.x + p.y + p.z), 2.0) < 1.0 ? 1.0 : filmValue(LOOK_DARK);\n    dark *= 1.0 - 0.8 * piece_soot(hit) + piece_heat(hit);\n    return plainSurface(float3(0.4) * dark, 0.8, hit.normal);\n}\n",
        ),
        (
            "lean.slang",
            "LeanOut lean(LeanIn my)\n{\n    float since = max(float(my.tick - my.at) / 48000.0, 0.0);\n    return { my.place + float3(my.far * min(since * 4.0, 1.0), 0.0, 0.0), exp(-since) * min(since * 9.0, 1.0) };\n}\n",
        ),
    ];
    film.files = files
        .map(|(name, text)| (name.to_owned(), text.to_owned()))
        .into();
    film
}
