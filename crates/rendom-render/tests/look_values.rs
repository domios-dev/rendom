//! Multiple `material.film` looks sharing one `.slang` shader render their own `looks.<name>.values`
//! colours and compile zero shaders when any colour value is edited or another look is added.

use rendom_core::{FilmTime, Name};
use rendom_gpu::{Device, DeviceOptions};
use rendom_render::{Drawn, Film, Quality, Renderer};
use rendom_scene::Scene;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{LazyLock, Mutex};

static GPU: LazyLock<Mutex<Device>> = LazyLock::new(|| {
    let options = DeviceOptions {
        validation: true,
        ..Default::default()
    };
    Mutex::new(Device::new(options).unwrap())
});

/// One shared flat-painted surface shader read by multiple `material.film` looks (`coat`, `scarf_a`,
/// `scarf_b`, `dress`). Uses `filmValue3(LOOK_*)`, `filmValue(LOOK_*)`, and `filmBand(...)` while
/// allowing individual looks to omit optional keys like `rim`, `rim_width`, or `bands`.
const SHARED_FLAT: &str = "\
import film;
import hit;
import names;

Surface film_surface(Hit hit, float pixel, FilmMoment moment)
{
    Surface s = plainSurface(float3(0.0), 1.0, hit.normal);
    s.mirror = 0.0;
    s.chalk = 0.0;
    float3 base = filmValue3(LOOK_COLOUR);
    float rw = filmValue(LOOK_RIM_WIDTH);
    float3 rim = filmValue3(LOOK_RIM);
    float3 band = filmBand(0.75);
    // Use `rim` on the right half of a block when `rim_width > 0`, and blend in `band` when present.
    float3 col = (rw > 0.0 && hit.pattern_point.x > 0.5 - rw) ? rim : base;
    if (dot(band, float3(1.0)) > 0.0)
    {
        col = (hit.place.z > 0.0) ? band : col;
    }
    s.glow = col;
    return s;
}
";

fn scene_json() -> Value {
    json!({
        "schema": "rendom.scene/1",
        "name": "look_values",
        "frame": [1, 1],
        "seed": 7,
        "objects": [
            {"name": "coat_box", "class": "wall", "size": [1.0, 0.5, 1.0], "at": [-1.8, 0.0, 0.0], "look": "coat"},
            {"name": "scarf_a_box", "class": "wall", "size": [1.0, 0.5, 1.0], "at": [-0.6, 0.0, 0.0], "look": "scarf_a"},
            {"name": "scarf_b_box", "class": "wall", "size": [1.0, 0.5, 1.0], "at": [0.6, 0.0, 0.0], "look": "scarf_b"},
            {"name": "dress_box", "class": "wall", "size": [1.0, 0.5, 1.0], "at": [1.8, 0.0, 0.0], "look": "dress"}
        ],
        "looks": {
            "coat": {
                "kind": "material.film",
                "surface": "flat.slang",
                "values": {
                    "colour": [0.10, 0.20, 0.40],
                    "rim": [0.95, 0.45, 0.08],
                    "rim_width": 0.40
                }
            },
            "scarf_a": {
                "kind": "material.film",
                "surface": "flat.slang",
                "values": {
                    "colour": [0.90, 0.05, 0.02]
                }
            },
            "scarf_b": {
                "kind": "material.film",
                "surface": "flat.slang",
                "values": {
                    "colour": [0.22, 0.01, 0.02]
                }
            },
            "dress": {
                "kind": "material.film",
                "surface": "flat.slang",
                "values": {
                    "colour": [0.05, 0.02, 0.12],
                    "rim": [0.80, 0.30, 0.05],
                    "rim_width": 0.20,
                    "bands": [[0.02, 0.01, 0.04], [0.12, 0.55, 0.35, 0.5]]
                }
            },
            "night": {"kind": "light.sky", "values": {"low": [0, 0, 0], "high": [0, 0, 0]}},
            "end": {"kind": "picture.finish", "values": {"bounces": 0, "grain": 0.0, "bloom": 0.0}}
        },
        "shots": [{
            "name": "s",
            "from": 0,
            "to": 1,
            "camera": [{"at": 0, "pos": [0.0, -7.0, 0.0], "target": [0.0, 0.0, 0.0], "vfov": 35}]
        }]
    })
}

fn time_json() -> FilmTime {
    let text = json!({"rate": [24, 1], "end": 48000, "strikes": {}}).to_string();
    FilmTime::read("time.json", &text).unwrap()
}

fn quality() -> Quality {
    Quality {
        size: [256, 256],
        samples: 2,
        ..Quality::named("draft").unwrap()
    }
}

struct RenderResult {
    drawn: Drawn,
    anew: Vec<String>,
    hashes: BTreeMap<String, String>,
    film_pass_count: usize,
}

fn render(scene_val: &Value, folder: &Path) -> RenderResult {
    let scene = Scene::read("scene.json", &scene_val.to_string()).unwrap();
    let time = time_json();
    let quality = quality();
    let film = Film {
        scene: &scene,
        time: &time,
        folder,
        rows: None,
    };
    let gpu = GPU.lock().unwrap_or_else(|broken| broken.into_inner());
    let mut renderer = Renderer::new(&gpu, film, &quality).unwrap();
    let (costs, _) = renderer.costs();
    let anew: Vec<String> = costs
        .iter()
        .filter(|cost| !cost.compiled || !cost.kept)
        .map(|cost| format!("{} (compiled={}, kept={})", cost.name, cost.compiled, cost.kept))
        .collect();
    let film_pass_count = costs
        .iter()
        .filter(|cost| cost.name.contains("flat.slang"))
        .count();
    let hashes: BTreeMap<String, String> = costs
        .iter()
        .map(|cost| (cost.name.clone(), cost.hash.clone()))
        .collect();
    let started = renderer.start(0).unwrap();
    let drawn = renderer.finish(started).unwrap();
    RenderResult {
        drawn,
        anew,
        hashes,
        film_pass_count,
    }
}

/// Mean linear RGB of all pixels belonging to `object` (optionally filtered by pixel `(x, y)`).
fn mean_rgb(drawn: &Drawn, object: &str, filter: impl Fn(usize, usize, usize, usize, usize, usize) -> bool) -> [f32; 3] {
    let id = Name::new(object).unwrap().object_id().0;
    let size = drawn.frame.size();
    let (w, h) = (size.width as usize, size.height as usize);
    let ids = drawn.frame.layer("ids").unwrap().image().pixels().as_u32().unwrap();
    let rgb = drawn.frame.color().unwrap().image().pixels().as_f32().unwrap();
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for y in 0..h {
        for x in 0..w {
            if ids[2 * (y * w + x)] == id {
                xs.push(x);
                ys.push(y);
            }
        }
    }
    assert!(!xs.is_empty(), "{object} is not visible in the frame");
    let (&min_x, &max_x) = (xs.iter().min().unwrap(), xs.iter().max().unwrap());
    let (&min_y, &max_y) = (ys.iter().min().unwrap(), ys.iter().max().unwrap());
    let mut sum = [0.0_f64; 3];
    let mut count = 0usize;
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let idx = y * w + x;
            if ids[2 * idx] == id && filter(x, y, min_x, max_x, min_y, max_y) {
                for c in 0..3 {
                    sum[c] += f64::from(rgb[3 * idx + c]);
                }
                count += 1;
            }
        }
    }
    assert!(count > 0, "no interior pixels matched for {object}");
    sum.map(|s| (s / count as f64) as f32)
}

fn assert_rgb_near(actual: [f32; 3], expected: [f32; 3], label: &str) {
    for c in 0..3 {
        assert!(
            (actual[c] - expected[c]).abs() < 1e-3,
            "{label} channel {c}: got {actual:?}, expected {expected:?}"
        );
    }
}

#[test]
fn shared_film_shader_renders_each_look_values_and_edits_compile_zero_shaders() {
    let folder = tempfile::tempdir().unwrap();
    // Unique timestamp comment forces a fresh cold compile so the disk cache cannot hide compiles.
    let stamp = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
    let shader = format!("{SHARED_FLAT}// run {stamp}\n");
    std::fs::write(folder.path().join("flat.slang"), &shader).unwrap();

    let scene = scene_json();
    let first = render(&scene, folder.path());

    // 1. All 4 looks share ONE compiled pipeline (only 1 `flat.slang` entry compiled on cold start).
    assert_eq!(
        first.film_pass_count, 1,
        "4 looks sharing flat.slang should compile only 1 shader pipeline, got {}",
        first.film_pass_count
    );
    assert!(
        first.anew.iter().any(|s| s.contains("flat.slang")),
        "cold run must observe flat.slang compiling: {:?}",
        first.anew
    );
    let base_hash = first
        .hashes
        .iter()
        .find(|(k, _)| k.contains("flat.slang"))
        .map(|(_, h)| h.clone())
        .expect("flat.slang pipeline hash");

    // 2. Verify each object renders its own `looks.<name>.values` colours!
    let left_half = |x, _y, min_x, max_x, _min_y, _max_y| x > min_x + 2 && x < min_x + (max_x - min_x) / 3;
    let right_half = |x, _y, min_x, max_x, _min_y, _max_y| x > min_x + 2 * (max_x - min_x) / 3 && x < max_x - 2;
    let upper_half = |x, y, min_x, max_x, min_y, max_y| {
        x > min_x + 2 && x < max_x - 2 && y > min_y + 2 && y < min_y + (max_y - min_y) / 3
    };
    let lower_left = |x, y, min_x, max_x, min_y, max_y| {
        x > min_x + 2 && x < min_x + (max_x - min_x) / 3 && y > min_y + 2 * (max_y - min_y) / 3 && y < max_y - 2
    };
    let interior = |x, y, min_x, max_x, min_y, max_y| {
        x > min_x + 3 && x < max_x - 3 && y > min_y + 3 && y < max_y - 3
    };

    assert_rgb_near(mean_rgb(&first.drawn, "coat_box", left_half), [0.10, 0.20, 0.40], "coat base");
    assert_rgb_near(mean_rgb(&first.drawn, "coat_box", right_half), [0.95, 0.45, 0.08], "coat rim");
    assert_rgb_near(mean_rgb(&first.drawn, "scarf_a_box", interior), [0.90, 0.05, 0.02], "scarf_a");
    assert_rgb_near(mean_rgb(&first.drawn, "scarf_b_box", interior), [0.22, 0.01, 0.02], "scarf_b");
    assert_rgb_near(mean_rgb(&first.drawn, "dress_box", upper_half), [0.12, 0.55, 0.35], "dress band");
    assert_rgb_near(mean_rgb(&first.drawn, "dress_box", lower_left), [0.05, 0.02, 0.12], "dress base");

    // 3. Re-rendering unchanged scene compiles 0 shaders.
    let repeat = render(&scene, folder.path());
    assert!(repeat.anew.is_empty(), "unchanged scene recompiled: {:?}", repeat.anew);
    assert_eq!(repeat.hashes, first.hashes);

    // 4. Editing scarf_a colour compiles 0 shaders, keeps exact pipeline hash, and updates ONLY scarf_a pixels.
    let mut edited_scarf = scene.clone();
    edited_scarf["looks"]["scarf_a"]["values"]["colour"] = json!([0.05, 0.85, 0.25]);
    let after_scarf = render(&edited_scarf, folder.path());
    assert!(
        after_scarf.anew.is_empty(),
        "editing looks.scarf_a.values.colour recompiled: {:?}",
        after_scarf.anew
    );
    assert_eq!(
        after_scarf.hashes, first.hashes,
        "pipeline hashes must stay identical after colour edit"
    );
    assert_rgb_near(mean_rgb(&after_scarf.drawn, "scarf_a_box", interior), [0.05, 0.85, 0.25], "edited scarf_a");
    assert_rgb_near(mean_rgb(&after_scarf.drawn, "coat_box", left_half), [0.10, 0.20, 0.40], "untouched coat");
    assert_rgb_near(mean_rgb(&after_scarf.drawn, "scarf_b_box", interior), [0.22, 0.01, 0.02], "untouched scarf_b");

    // 5. Editing coat rim, rim_width, and dress bands compiles 0 shaders and updates their pixels.
    let mut edited_rim = edited_scarf.clone();
    edited_rim["looks"]["coat"]["values"]["rim"] = json!([0.15, 0.65, 0.98]);
    edited_rim["looks"]["coat"]["values"]["rim_width"] = json!(0.45);
    edited_rim["looks"]["dress"]["values"]["bands"] = json!([[0.02, 0.01, 0.04], [0.85, 0.20, 0.70, 0.5]]);
    let after_rim = render(&edited_rim, folder.path());
    assert!(
        after_rim.anew.is_empty(),
        "editing rim/rim_width/bands recompiled: {:?}",
        after_rim.anew
    );
    assert_eq!(after_rim.hashes, first.hashes);
    assert_rgb_near(mean_rgb(&after_rim.drawn, "coat_box", right_half), [0.15, 0.65, 0.98], "edited coat rim");
    assert_rgb_near(mean_rgb(&after_rim.drawn, "dress_box", upper_half), [0.85, 0.20, 0.70], "edited dress band");

    // 6. Adding a 5th look alphabetically BEFORE all existing looks (`aaa_boots`) sharing flat.slang compiles 0 shaders!
    let mut with_boots = edited_rim.clone();
    with_boots["looks"]["aaa_boots"] = json!({
        "kind": "material.film",
        "surface": "flat.slang",
        "values": {"colour": [0.75, 0.70, 0.15]}
    });
    with_boots["objects"].as_array_mut().unwrap().push(json!({
        "name": "boots_box",
        "class": "wall",
        "size": [1.0, 0.5, 1.0],
        "at": [0.0, 0.0, -1.4],
        "look": "aaa_boots"
    }));
    let after_boots = render(&with_boots, folder.path());
    assert!(
        after_boots.anew.is_empty(),
        "adding a new look sharing flat.slang recompiled: {:?}",
        after_boots.anew
    );
    assert_eq!(after_boots.film_pass_count, 1);
    assert_eq!(
        after_boots.hashes.iter().find(|(k, _)| k.contains("flat.slang")).unwrap().1,
        &base_hash
    );
    assert_rgb_near(mean_rgb(&after_boots.drawn, "boots_box", interior), [0.75, 0.70, 0.15], "new boots look");

    // 7. Negative control: editing the `.slang` file itself MUST register a recompile and change the hash.
    let modified = shader.replace("s.glow = col;", "s.glow = col * 0.5;");
    std::fs::write(folder.path().join("flat.slang"), modified).unwrap();
    let after_shader_edit = render(&with_boots, folder.path());
    assert!(
        after_shader_edit.anew.iter().any(|s| s.contains("flat.slang")),
        "editing flat.slang must trigger a compile: {:?}",
        after_shader_edit.anew
    );
    let new_hash = after_shader_edit
        .hashes
        .iter()
        .find(|(k, _)| k.contains("flat.slang"))
        .unwrap()
        .1
        .clone();
    assert_ne!(new_hash, base_hash, "modified shader must produce a new pipeline hash");
}
