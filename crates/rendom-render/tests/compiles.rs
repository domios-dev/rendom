//! Changing a film compiles nothing, except somebody writes a shader.

mod common {
    pub mod film;
}

use common::film::{self, Film as Small};
use rendom_core::FilmTime;
use rendom_gpu::{Device, DeviceOptions};
use rendom_render::{Film, Quality, Renderer};
use rendom_scene::Scene;
use serde_json::{Value, json};
use std::path::Path;
use std::sync::OnceLock;

fn shared_gpu() -> Device {
    static GPU: OnceLock<Device> = OnceLock::new();
    GPU.get_or_init(|| Device::new(DeviceOptions::default()).unwrap())
        .clone()
}

/// The shaders that a start had to compile, in clay and with looks and light.
fn compiled(gpu: &Device, film: &Small, folder: &Path) -> Vec<String> {
    film.write(folder);
    let scene = Scene::read("scene.json", &film.scene.to_string()).unwrap();
    let time = FilmTime::read("time.json", &film.time.to_string()).unwrap();
    let show = Film {
        scene: &scene,
        time: &time,
        folder,
        rows: None,
    };
    let mut all = Vec::new();
    for name in [Quality::CLAY, Quality::DEFAULT] {
        let quality = Quality::named(name).unwrap();
        let renderer = Renderer::new(gpu, show, &quality).unwrap();
        let anew = renderer.costs().0.iter().filter(|cost| !cost.compiled);
        all.extend(anew.map(|cost| format!("{name} {}", cost.name)));
    }
    all
}

#[test]
fn a_changed_film_compiles_nothing_except_its_own_shaders() {
    let gpu = shared_gpu();
    let folder = tempfile::tempdir().unwrap();
    let mut film = film::with_shaders();
    // The cache on this machine knows the film from the last run. A remark makes its files new ones, so what a change
    // below would compile cannot be there already.
    let run = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
    for (name, text) in &mut film.files {
        if name.ends_with(".slang") {
            *text += &format!("// {run}\n");
        }
    }
    let first = compiled(&gpu, &film, folder.path());
    assert!(!first.is_empty(), "the remark has not reached the shaders");
    assert_eq!(compiled(&gpu, &film, folder.path()), [""; 0], "the same film again");

    let new = |name: &str, build: Value| {
        json!({"name": name, "class": "free", "size": [0.3, 0.3, 0.3], "size_reason": "t", "at": [2, 1, 1], "look": "checks", "build": build})
    };
    let row = json!({"id": {"u32": [1]}, "rest_place": {"vec3": [[0, 0, 0]]}, "full_size": {"vec3": [[0.3, 0.3, 0.3]]}, "ash": {"f32": [1]}});
    type Change<'a> = (&'a str, &'a dyn Fn(&mut Value));
    let changes: [Change; 12] = [
        ("value", &|scene| scene["looks"]["checks"]["values"]["dark"] = json!(0.9)),
        ("a value more", &|scene| scene["looks"]["checks"]["values"]["amount"] = json!([1, 2, 3])),
        ("colour", &|scene| scene["looks"]["paint"]["values"]["colour"] = json!([0.1, 0.8, 0.1])),
        ("place", &|scene| scene["objects"][5]["at"] = json!([0.9, -1.2, 0.3])),
        ("light", &|scene| {
            scene["looks"]["lamp"]["values"]["strength"] = json!(9);
            scene["looks"]["torch"] = json!({"kind": "light.small", "values": {"place": [1, -1, 1], "strength": 1}});
        }),
        ("camera", &|scene| scene["shots"][1]["camera"][0]["pos"] = json!([1, -5, 2])),
        ("table", &|scene| {
            let table = &mut scene["objects"][3]["build"]["table"];
            table["full_size"]["vec3"][0] = json!([0.5, 0.4, 0.9]);
            table["ash"] = json!({"f32": [0.1, 0.2]});
        }),
        ("look", &|scene| scene["looks"]["second"] = json!({"kind": "material.slate", "values": {"snow": 0.5}})),
        ("new object", &|scene| scene["objects"].as_array_mut().unwrap().insert(0, new("aaa", json!({"kind": "solid"})))),
        ("new pieces", &|scene| {
            let own = new("bbb", json!({"kind": "pieces", "table": row}));
            scene["objects"].as_array_mut().unwrap().push(own);
        }),
        ("new shape", &|scene| {
            let own = json!({"kind": "field", "shape": "rock", "set": {"sharp": 0.3}, "seed": 9});
            scene["objects"].as_array_mut().unwrap().push(new("ccc", own));
        }),
        ("new track", &|scene| scene["tracks"]["aaa.first"] = json!([{"at": 0, "value": 3}])),
    ];
    let mut wrong = Vec::new();
    for (what, change) in changes {
        let mut other = film.clone();
        change(&mut other.scene);
        assert!(other != film, "{what} changes nothing");
        let anew = compiled(&gpu, &other, folder.path());
        if !anew.is_empty() {
            wrong.push(format!("{what}: {}", anew.join(", ")));
        }
    }
    assert!(wrong.is_empty(), "these compiled:\n{}", wrong.join("\n"));

    // the count sees a compile when there is one
    *film.files.get_mut("checks.slang").unwrap() += "// another\n";
    let own = compiled(&gpu, &film, folder.path());
    assert!(!own.is_empty() && own.len() < first.len(), "{own:?}");
}

#[test]
fn fast_skips_full_shaders_and_runtime_switches_keep_shade() {
    let gpu = shared_gpu();
    let folder = tempfile::tempdir().unwrap();
    let fast = Quality::named(Quality::FAST).unwrap();

    let open = |scene_val: &Value, files: &Small| -> (Vec<String>, Vec<String>) {
        let mut copy = files.clone();
        copy.scene = scene_val.clone();
        copy.write(folder.path());
        let scene = Scene::read("scene.json", &copy.scene.to_string()).unwrap();
        let time = FilmTime::read("time.json", &copy.time.to_string()).unwrap();
        let show = Film {
            scene: &scene,
            time: &time,
            folder: folder.path(),
            rows: None,
        };
        let renderer = Renderer::new(&gpu, show, &fast).unwrap();
        let all: Vec<String> = renderer.costs().0.iter().map(|c| c.name.clone()).collect();
        let anew: Vec<String> = renderer
            .costs()
            .0
            .iter()
            .filter(|c| !c.compiled)
            .map(|c| c.name.clone())
            .collect();
        (all, anew)
    };

    let base_film = film::with_shaders();
    let mut gouache_scene = base_film.scene.clone();
    gouache_scene["film"]["picture"] = json!("gouache");
    gouache_scene["looks"]["fog"] = json!({
        "kind": "air.fog",
        "values": { "dense": 0.01, "froxel": 0 }
    });

    let (all_names, _) = open(&gouache_scene, &base_film);
    // Fast mode must never compile ray-traced Way::Full geometry/look shaders.
    for forbidden in ["trace.slang", "layers.slang", "mask.slang", "light.slang", "shadows.slang"] {
        assert!(
            !all_names.iter().any(|n| n.contains(forbidden)),
            "fast mode compiled Way::Full shader {forbidden}: {all_names:?}"
        );
    }

    // Switching film.picture off, toggling film.forest exact/light, or toggling fog.froxel
    // must never recompile shade.slang.
    let switches: [(&str, Box<dyn Fn(&mut Value)>); 3] = [
        (
            "clear film.picture",
            Box::new(|s| {
                s["film"].as_object_mut().unwrap().remove("picture");
            }),
        ),
        (
            "film.forest = light",
            Box::new(|s| {
                s["film"]["forest"] = json!("light");
            }),
        ),
        (
            "fog.froxel = 1",
            Box::new(|s| {
                s["looks"]["fog"]["values"]["froxel"] = json!(1);
            }),
        ),
    ];

    for (label, mutate) in switches {
        let mut next = gouache_scene.clone();
        mutate(&mut next);
        let (_, anew) = open(&next, &base_film);
        let shade_anew: Vec<&String> = anew.iter().filter(|n| n.contains("shade.slang")).collect();
        assert!(
            shade_anew.is_empty(),
            "{label} unexpectedly recompiled shade.slang: {shade_anew:?}"
        );
    }
}
