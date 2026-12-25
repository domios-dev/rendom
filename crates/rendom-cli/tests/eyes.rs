//! Integration tests for "Choosing with the eyes": knobs, presets, knob sheets, scale sheets,
//! contact/strike sheets, comparisons, variants, and batch dry-run sheets.

use rendom_core::{Range, Setting};
use rendom_look::KINDS as LOOK_KINDS;
use rendom_look::styles::STYLES;
use rendom_motion::evaluate::engine_operators;
use rendom_motion::operator::{Graph, Node, Value as OpValue};
use rendom_output::read_png;
use rendom_parts::read_parts;
use rendom_shading::presets::PRESETS;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

struct RunOut {
    code: i32,
    stdout: String,
    stderr: String,
}

fn run_rendom(args: &[&str], cwd: Option<&Path>) -> RunOut {
    let program = env!("CARGO_BIN_EXE_rendom");
    let mut cmd = Command::new(program);
    cmd.args(args).stdin(Stdio::null());
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    let out = cmd.output().expect("failed to execute rendom binary");
    RunOut {
        code: out.status.code().expect("process terminated by signal"),
        stdout: String::from_utf8(out.stdout).expect("stdout must be UTF-8"),
        stderr: String::from_utf8(out.stderr).expect("stderr must be UTF-8"),
    }
}

fn env_json(out: &RunOut) -> Value {
    serde_json::from_str(out.stdout.trim()).unwrap_or_else(|e| {
        panic!(
            "invalid JSON: {e}\nstdout: {}\nstderr: {}",
            out.stdout, out.stderr
        )
    })
}

fn seed_fixture(dir: &Path) {
    let fixture = repo_root().join("tests/fixtures/first");
    for entry in std::fs::read_dir(&fixture).unwrap() {
        let p = entry.unwrap().path();
        if p.is_file() {
            std::fs::copy(&p, dir.join(p.file_name().unwrap())).unwrap();
        }
    }
}

// =========================================================================
// AC 1: Every material, light, operator and part knob has unit, range,
// default and one sentence, at most seven are marked first, and a wrong
// name or value gets the nearest right one.
// =========================================================================
#[test]
fn every_material_light_operator_and_part_knob_is_sound_and_refuses_wrong_with_nearest() {
    // 1. Every built-in material, light, sky, moon, fog, and finish via both `rendom_look::knobs`
    //    directly from Rust code and `guide list materials`
    for k in &LOOK_KINDS {
        assert!(
            k.first.len() <= 7,
            "look kind {} has {} first knobs (limit 7)",
            k.name,
            k.first.len()
        );
        let direct_knobs = rendom_look::knobs(k.name);
        if k.name != "material.film" {
            assert!(
                !direct_knobs.is_empty(),
                "rendom_look::knobs({}) is empty",
                k.name
            );
            let direct_first = direct_knobs.iter().filter(|kn| !kn.fine).count();
            assert_eq!(
                direct_first,
                k.first.len(),
                "rendom_look::knobs({}) primary count must match LookKind::first",
                k.name
            );
            for kn in &direct_knobs {
                assert!(!kn.unit.is_empty(), "{}.{} missing unit", k.name, kn.name);
                assert!(
                    kn.default.is_some(),
                    "{}.{} missing default",
                    k.name,
                    kn.name
                );
                assert!(
                    kn.see.split_whitespace().count() >= 2,
                    "{}.{} `see` must be a full visual sentence, got {:?}",
                    k.name,
                    kn.name,
                    kn.see
                );
            }
        }
        let out = run_rendom(&["guide", "list", "materials", k.name, "--json"], None);
        assert_eq!(out.code, 0, "failed for {}: {}", k.name, out.stdout);
        let env = env_json(&out);
        let params = env["data"]["item"]["parameters"].as_array().unwrap();
        if k.name == "material.film" {
            continue;
        }
        assert!(!params.is_empty(), "{} has no knobs", k.name);
        let primary_count = params
            .iter()
            .filter(|p| p["primary"].as_bool() == Some(true))
            .count();
        assert!(
            primary_count <= 7,
            "{} has {primary_count} primary knobs (limit 7)",
            k.name
        );
        for p in params {
            let name = p["name"].as_str().unwrap();
            assert!(
                !p["unit"].as_str().unwrap().trim().is_empty(),
                "{}.{name} empty unit",
                k.name
            );
            assert!(
                !p["range"].as_str().unwrap().trim().is_empty(),
                "{}.{name} empty range",
                k.name
            );
            assert!(
                !p["default"].as_str().unwrap().trim().is_empty(),
                "{}.{name} empty default",
                k.name
            );
            let meaning = p["meaning"].as_str().unwrap().trim();
            assert!(!meaning.is_empty(), "{}.{name} empty sentence", k.name);
        }
    }

    // 2. Every built-in picture style
    for style in &STYLES {
        let primary = style.knobs.iter().filter(|k| !k.fine).count();
        assert!(
            primary <= 7,
            "style {} has {primary} primary knobs",
            style.name
        );
        for knob in style.knobs {
            assert_eq!(knob.check(), vec![], "{}.{}", style.name, knob.name);
            assert!(
                !knob.unit.is_empty(),
                "{}.{} empty unit",
                style.name,
                knob.name
            );
            assert!(
                style.default_of(knob).is_some(),
                "{}.{} missing default",
                style.name,
                knob.name
            );
            assert!(
                !knob.see.trim().is_empty(),
                "{}.{} empty see",
                style.name,
                knob.name
            );
        }
    }

    // 3. Every built-in motion operator
    let ops = engine_operators();
    assert!(!ops.is_empty());
    for op in &ops {
        let primary = op.knobs.iter().filter(|k| !k.fine).count();
        assert!(
            primary <= 7,
            "operator {} has {primary} primary knobs",
            op.name
        );
        assert_eq!(
            op.knobs.len(),
            op.parameters.len(),
            "operator {} knob count",
            op.name
        );
        for knob in &op.knobs {
            assert_eq!(knob.check(), vec![], "operator {}.{}", op.name, knob.name);
            assert!(
                !knob.see.trim().is_empty(),
                "operator {}.{} empty see",
                op.name,
                knob.name
            );
            // Moment knobs have Range::Open & default None; all others have range and default.
            if knob.range != Range::Open {
                assert!(
                    knob.default.is_some(),
                    "operator {}.{} missing default",
                    op.name,
                    knob.name
                );
            }
        }
        // Wrong operator parameter name gets nearest right parameter
        let table = rendom_core::Table::default()
            .with("id", rendom_core::Column::U32(vec![1]))
            .with("rest_place", rendom_core::Column::Vec3(vec![[0.0; 3]]))
            .with("full_size", rendom_core::Column::Vec3(vec![[1.0; 3]]));
        if let Some(first_knob) = op.knobs.first() {
            let typo = format!("{}x", first_knob.name);
            let node = Node {
                name: rendom_core::Name::new("n1").unwrap(),
                operator: op.name.clone(),
                inputs: vec![],
                set: BTreeMap::from([(
                    rendom_core::Name::new(&typo).unwrap(),
                    OpValue::Number(1.0),
                )]),
            };
            let graph = Graph { nodes: vec![node] };
            let errs = graph.check(&ops, &table);
            let unk = errs
                .iter()
                .find(|e| e.code == "operator.unknown_parameter")
                .unwrap_or_else(|| panic!("expected unknown_parameter for {}.{}", op.name, typo));
            assert!(
                unk.next.contains(first_knob.name.as_ref())
                    || unk.message.contains(first_knob.name.as_ref()),
                "operator {} typo '{typo}' should suggest '{}': {} | {}",
                op.name,
                first_knob.name,
                unk.message,
                unk.next
            );
        }
        // Out-of-range numeric knob gets allowed range and default
        if let Some(num_knob) = op
            .knobs
            .iter()
            .find(|k| matches!(k.range, Range::Numbers(_)))
        {
            let Range::Numbers([_, hi]) = num_knob.range else {
                unreachable!()
            };
            let err = num_knob
                .setting(Some(Setting::Number(hi + 100.0)))
                .unwrap_err();
            assert_eq!(err.code, "knob.outside");
            assert!(err.next.contains(&num_knob.allowed()));
        }
    }

    // 4. Parts: read_parts validates unit, range, default, see, and wrong knob name/value gets nearest/range
    let part_scene = json!({
        "parts": {
            "tower": {
                "with": {
                    "roof": {"unit": "m", "range": [3, 12], "default": 7, "see": "how tall the pointed roof is"}
                },
                "objects": [
                    {"name": "wall", "class": "tower", "size": ["self", "self", "self-$roof"], "look": "slate"},
                    {"name": "roof", "class": "wall", "size": ["self", "self", "$roof"], "on": "wall", "look": "slate"}
                ]
            }
        }
    });
    let parts = read_parts(&part_scene).expect("part reads cleanly");
    for part in parts.values() {
        assert!(part.knobs.iter().filter(|k| !k.fine).count() <= 7);
        for knob in &part.knobs {
            assert_eq!(knob.check(), vec![]);
            assert!(!knob.unit.is_empty());
            assert!(knob.default.is_some());
            assert!(!knob.see.trim().is_empty());
        }
    }

    // Wrong look knob name and wrong look knob value via CLI
    let tmp = tempfile::tempdir().unwrap();
    seed_fixture(tmp.path());
    let bad_name = run_rendom(
        &[
            "scene",
            "set",
            "looks.stone",
            r#"{"kind":"material.slate","values":{"wett":0.5}}"#,
            "--by",
            "anna",
            "--dry-run",
        ],
        Some(tmp.path()),
    );
    assert_ne!(bad_name.code, 0);
    let env = env_json(&bad_name);
    assert_eq!(env["error"]["code"], "look.unknown_value");
    assert!(env["error"]["next"].as_str().unwrap().contains("wet"));

    let bad_val = run_rendom(
        &[
            "scene",
            "set",
            "looks.stone",
            r#"{"kind":"material.slate","values":{"wet":9.0}}"#,
            "--by",
            "anna",
            "--dry-run",
        ],
        Some(tmp.path()),
    );
    assert_ne!(bad_val.code, 0);
    let env = env_json(&bad_val);
    assert_eq!(env["error"]["code"], "look.outside_range");
    assert!(env["error"]["message"].as_str().unwrap().contains("0 to 1"));

    // Wrong knob name on `rendom sheet --knob` gets nearest knob name
    let bad_knob = run_rendom(
        &["sheet", "--knob", "dark_floor.roughnes", "--at", "0f"],
        Some(tmp.path()),
    );
    assert_eq!(bad_knob.code, 3);
    let env = env_json(&bad_knob);
    assert_eq!(env["error"]["code"], "knob.unknown");
    assert!(env["error"]["next"].as_str().unwrap().contains("roughness"));
}

// =========================================================================
// AC 2: Knob sheet shows low, default, and high side by side for a look,
// an operator, and a part, without changing the scene.
// =========================================================================
#[test]
fn knob_sheet_works_for_look_operator_and_part_without_changing_scene() {
    let dir = tempfile::tempdir().unwrap();
    let scene_json = json!({
        "schema": "rendom.scene/1",
        "name": "knob_test",
        "frame": [540, 960],
        "seed": 7,
        "parts": {
            "tower_part": {
                "with": {
                    "roof": {"unit": "m", "range": [1.0, 6.0], "default": 3.0, "see": "how tall the lighter cap sits on the tower"}
                },
                "objects": [
                    {"name": "wall", "class": "wall", "size": ["self", "self", "self-$roof"], "look": "slate"},
                    {"name": "cap", "class": "wall", "size": ["self", "self", "$roof"], "on": "wall", "look": "sandstone"}
                ]
            }
        },
        "objects": [
            {"name": "ground", "class": "stage", "size": [80, 80, 0.2], "at": [0, 0, -0.1], "look": "floor", "build": {"kind": "plane"}},
            {"name": "keep", "class": "tower", "size": [4, 4, 10], "at": [-2.5, 0, 5], "part": "tower_part", "with": {"roof": 3.0}},
            {
                "name": "flyer",
                "class": "block",
                "size": [1.2, 1.2, 1.2],
                "at": [2.5, 0, 0.6],
                "look": "sandstone",
                "build": {
                    "kind": "solid",
                    "extra": {
                        "start_place": {"vec3": [[2.5, 0.0, 9.0]]},
                        "spin": {"vec3": [[0.0, 0.0, 0.0]]},
                        "lift": {"f32": [0.0]},
                        "arrive": {"i32": [0]}
                    },
                    "operators": [
                        {"name": "fly", "operator": "arrival", "set": {"land": "hit", "flight": 1.0, "power": 2.2}}
                    ]
                }
            }
        ],
        "looks": {
            "floor": {"preset": "charcoal"},
            "slate": {"preset": "wet_slate"},
            "sandstone": {"preset": "warm_sandstone"},
            "sun": {"preset": "warm_sun"}
        },
        "tracks": {
            "sun.strength": [{"at": 0, "value": 2.5, "ease": "hold"}]
        },
        "shots": [
            {
                "name": "main",
                "from": 0,
                "to": 2,
                "shutter": 0,
                "camera": [{"at": 0, "pos": [0, -24, 9], "target": [0, 0, 4.5], "vfov": 35}]
            }
        ]
    });
    let time_json = json!({
        "rate": [24, 1],
        "end": 96000,
        "strikes": {"hit": 48000}
    });
    let scene_path = dir.path().join("scene.json");
    let before_bytes = serde_json::to_string_pretty(&scene_json).unwrap();
    std::fs::write(&scene_path, &before_bytes).unwrap();
    std::fs::write(
        dir.path().join("time.json"),
        serde_json::to_string_pretty(&time_json).unwrap(),
    )
    .unwrap();

    // 1. Look knob (`sun.strength` and `slate.wet`), 2. Part knob (`keep.roof`), 3. Operator knob (`flyer.power`)
    for (spec, out_name, at) in [
        ("slate.wet", "out/knob_look_wet.png", "24f"),
        ("sun.strength", "out/knob_light_strength.png", "24f"),
        ("keep.roof", "out/knob_part_roof.png", "24f"),
        ("flyer.power", "out/knob_op_power.png", "12f"),
    ] {
        let out = run_rendom(
            &[
                "sheet",
                "--knob",
                spec,
                "--at",
                at,
                "--samples",
                "4",
                "--out",
                out_name,
            ],
            Some(dir.path()),
        );
        assert_eq!(
            out.code, 0,
            "knob sheet {spec} failed:\nstdout: {}\nstderr: {}",
            out.stdout, out.stderr
        );
        let env = env_json(&out);
        assert_eq!(env["ok"], true, "{spec}: {env}");
        assert_eq!(env["data"]["mode"], "knob");
        assert_eq!(env["data"]["scene_unchanged"], true);
        let tiles = env["data"]["tiles"].as_array().unwrap();
        assert_eq!(
            tiles.len(),
            3,
            "{spec} must draw 3 tiles (low, default, high)"
        );
        assert_eq!(tiles[0]["role"], "LOW");
        assert_eq!(tiles[1]["role"], "DEFAULT");
        assert_eq!(tiles[2]["role"], "HIGH");
        let max_diff = env["data"]["max_low_high_diff"].as_f64().unwrap();
        assert!(
            max_diff > 0.02,
            "RED LINE: knob {spec} low and high look the same (max_diff={max_diff})"
        );
        if spec == "sun.strength" {
            // Range goes to 30 while HIGH is capped at 4x default: sheet must explain why!
            let note = env["data"]["range_note"]
                .as_str()
                .expect("capped knob sheet must explain range_note");
            assert!(
                note.contains("30"),
                "range_note must mention full range: {note}"
            );
            let hi_note = env["data"]["values"][2]["note"]
                .as_str()
                .expect("HIGH tile must carry note when capped");
            assert!(
                hi_note.contains("30"),
                "HIGH tile note must mention full range: {hi_note}"
            );
        }
        let img = read_png(&dir.path().join(out_name)).expect("sheet PNG readable");
        assert!(img.width() > 400 && img.height() > 200);
    }

    // Sweeping `flyer.power` AFTER it has already landed (frame 40 > hit@24) triggers barely_visible
    // and names a better mid-flight time in `better_view` and `next`!
    let landed = run_rendom(
        &[
            "sheet",
            "--knob",
            "flyer.power",
            "--at",
            "40f",
            "--samples",
            "4",
            "--out",
            "out/knob_op_landed.png",
        ],
        Some(dir.path()),
    );
    assert_eq!(landed.code, 0, "landed sheet failed: {}", landed.stdout);
    let landed_env = env_json(&landed);
    assert_eq!(landed_env["data"]["barely_visible"], true);
    let better = landed_env["data"]["better_view"]
        .as_str()
        .expect("barely_visible sheet must suggest a better view");
    assert!(
        better.contains("--at"),
        "better_view should suggest a mid-flight --at time, got: {better}"
    );
    assert!(
        landed_env["next"][0]
            .as_str()
            .unwrap()
            .contains("rendom sheet --knob flyer.power --at"),
        "next should propose retrying at the better time: {}",
        landed_env["next"]
    );

    // Scene file is bit-for-bit untouched and no history directory was created!
    let after_bytes = std::fs::read_to_string(&scene_path).unwrap();
    assert_eq!(
        before_bytes, after_bytes,
        "sheet --knob must not change scene.json"
    );
    assert!(
        !dir.path().join(".scene.history").exists(),
        "sheet --knob must not create .scene.history"
    );
}

// =========================================================================
// AC 3: Presets with overrides stay intact when the preset is listed again,
// and the guide lists presets and first knobs directly from code.
// =========================================================================
#[test]
fn presets_unfold_with_overrides_stay_right_and_guide_lists_them_from_code() {
    // Guide lists every preset from rendom_shading::presets::PRESETS
    let list_out = run_rendom(&["guide", "list", "presets", "--json"], None);
    assert_eq!(list_out.code, 0);
    let list_env = env_json(&list_out);
    let listed: Vec<&str> = list_env["data"]["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["name"].as_str().unwrap())
        .collect();
    let code_presets: Vec<&str> = PRESETS.iter().map(|p| p.name).collect();
    assert_eq!(listed, code_presets);

    // Unknown preset gives nearest names
    let bad_p = run_rendom(&["guide", "list", "presets", "wet_slat", "--json"], None);
    assert_eq!(bad_p.code, 3);
    let bad_env = env_json(&bad_p);
    assert!(
        bad_env["error"]["next"]
            .as_str()
            .unwrap()
            .contains("wet_slate")
    );

    // Every single built-in preset passes `scene check` cleanly!
    let dir = tempfile::tempdir().unwrap();
    for preset in PRESETS {
        let mut looks = json!({
            "ground_mat": {"kind": "material.plain", "values": {"colour": [0.1, 0.1, 0.1]}}
        });
        let obj_look = if preset.kind.starts_with("material.") {
            looks["chosen"] = json!({"preset": preset.name});
            "chosen"
        } else {
            looks["chosen"] = json!({"preset": preset.name});
            "ground_mat"
        };
        let scene = json!({
            "schema": "rendom.scene/1",
            "name": "preset_check",
            "frame": [540, 960],
            "seed": 1,
            "objects": [
                {"name": "ground", "class": "stage", "size": [40, 40, 0.2], "at": [0, 0, -0.1], "look": obj_look, "build": {"kind": "plane"}}
            ],
            "looks": looks,
            "shots": [{"name": "s1", "from": 0, "to": 1, "camera": [{"at": 0, "pos": [0, -8, 2], "target": [0, 0, 0], "vfov": 34}]}]
        });
        let p = dir.path().join("check.json");
        std::fs::write(&p, serde_json::to_string(&scene).unwrap()).unwrap();
        let chk = run_rendom(
            &["scene", "check", "--scene", "check.json"],
            Some(dir.path()),
        );
        assert_eq!(
            chk.code, 0,
            "preset '{}' ({}) failed scene check:\n{}",
            preset.name, preset.kind, chk.stdout
        );
    }

    // Look taken from preset and changed in two values stays right when preset is listed again!
    let film = tempfile::tempdir().unwrap();
    let base = json!({
        "schema": "rendom.scene/1",
        "name": "preset_film",
        "frame": [540, 960],
        "seed": 1,
        "objects": [
            {"name": "ground", "class": "stage", "size": [40, 40, 0.2], "at": [0, 0, -0.1], "look": "wall", "build": {"kind": "plane"}}
        ],
        "looks": {
            "wall": {"preset": "wet_slate", "values": {"soaked": 0.42, "tone_spread": 0.15}},
            "sun": {"preset": "moonlight", "strength": 2.4}
        },
        "shots": [{"name": "s1", "from": 0, "to": 1, "camera": [{"at": 0, "pos": [0, -8, 2], "target": [0, 0, 0], "vfov": 34}]}]
    });
    std::fs::write(
        film.path().join("scene.json"),
        serde_json::to_string_pretty(&base).unwrap(),
    )
    .unwrap();
    std::fs::write(
        film.path().join("time.json"),
        r#"{"rate":[24,1],"end":48000,"strikes":{}}"#,
    )
    .unwrap();

    // Re-set the preset key on wall: the two overridden values MUST remain 0.42 and 0.15!
    let reset = run_rendom(
        &[
            "scene",
            "set",
            "looks.wall.preset",
            "wet_slate",
            "--by",
            "anna",
        ],
        Some(film.path()),
    );
    assert_eq!(reset.code, 0, "{}", reset.stdout);

    let show = run_rendom(&["scene", "show", "wall"], Some(film.path()));
    assert_eq!(show.code, 0, "{}", show.stdout);
    let show_env = env_json(&show);
    let written = &show_env["data"]["written"];
    assert_eq!(written["preset"], "wet_slate");
    assert_eq!(written["values"]["soaked"], 0.42);
    assert_eq!(written["values"]["tone_spread"], 0.15);

    // Listing presets again still returns the original unmodified preset defaults (soaked: 0.6)
    let p_again = run_rendom(&["guide", "list", "presets", "wet_slate", "--json"], None);
    let p_env = env_json(&p_again);
    assert_eq!(p_env["data"]["item"]["values"]["soaked"], 0.6);
}

// =========================================================================
// AC 4: A file of ten changes is tried with --dry-run --sheet, shown as one
// before and after sheet, and then holds as one revision with one undo.
// =========================================================================
#[test]
fn batch_of_ten_changes_dry_run_sheet_then_one_revision_and_one_undo() {
    let dir = tempfile::tempdir().unwrap();
    let new_out = run_rendom(
        &["scene", "new", "--name", "batch_film", "--by", "anna"],
        Some(dir.path()),
    );
    assert_eq!(new_out.code, 0, "{}", new_out.stdout);
    std::fs::write(
        dir.path().join("time.json"),
        r#"{"rate":[24,1],"end":96000,"strikes":{}}"#,
    )
    .unwrap();

    // Add an initial pillar so we can edit 10 fields cleanly in one batch file.
    let add_out = run_rendom(
        &[
            "scene",
            "add",
            "pillar",
            "class=tower",
            "size=[6,6,20]",
            "on=ground",
            "look=earth",
            "--by",
            "anna",
        ],
        Some(dir.path()),
    );
    assert_eq!(add_out.code, 0, "{}", add_out.stdout);
    let before_scene = std::fs::read_to_string(dir.path().join("scene.json")).unwrap();

    // Write a batch file of 10 changes
    let batch = "\
set looks.stone {\"preset\": \"wet_slate\"}
set looks.warm {\"preset\": \"warm_sandstone\"}
set pillar.look warm
set pillar.size.x 8
set pillar.size.y 8
set pillar.size.z 24
set pillar.yaw 25
set looks.sun.values.strength 4.5
set looks.sun.values.colour [1.0, 0.78, 0.50]
add wing class=hall size=[12,8,10] on=ground right_of=pillar gap=2 look=stone
";
    assert_eq!(batch.lines().count(), 10);
    std::fs::write(dir.path().join("ten.txt"), batch).unwrap();

    // 1. Dry-run with --sheet: draws before & after in one picture, writes NO revision!
    let dry = run_rendom(
        &[
            "scene",
            "apply",
            "ten.txt",
            "--dry-run",
            "--sheet",
            "--at",
            "0f",
            "--samples",
            "4",
            "--out",
            "out/ten_preview.png",
            "--by",
            "anna",
        ],
        Some(dir.path()),
    );
    assert_eq!(
        dry.code, 0,
        "dry-run sheet failed:\n{}\n{}",
        dry.stdout, dry.stderr
    );
    let dry_env = env_json(&dry);
    assert_eq!(dry_env["data"]["dry_run"], true);
    assert_eq!(dry_env["data"]["rev"], 2);
    assert_eq!(dry_env["data"]["file"], "out/ten_preview.png");
    assert!(
        dry_env["data"]["sheet"]["mean_difference"]
            .as_f64()
            .unwrap()
            > 0.001,
        "before and after sheet must show a visible difference"
    );
    assert!(dir.path().join("out/ten_preview.png").is_file());
    assert_eq!(
        std::fs::read_to_string(dir.path().join("scene.json")).unwrap(),
        before_scene,
        "dry-run --sheet must not modify scene.json"
    );

    // 2. Commit all 10 changes as ONE revision (rev 3)
    let commit = run_rendom(
        &["scene", "apply", "ten.txt", "--by", "anna"],
        Some(dir.path()),
    );
    assert_eq!(commit.code, 0, "{}", commit.stdout);
    let commit_env = env_json(&commit);
    assert_eq!(commit_env["data"]["rev"], 3);
    assert_eq!(commit_env["data"]["previous_rev"], 2);

    // 3. One undo reverts all 10 changes cleanly (rev 4 matches rev 2!)
    let undo = run_rendom(&["scene", "undo", "--by", "anna"], Some(dir.path()));
    assert_eq!(undo.code, 0, "{}", undo.stdout);
    let undo_env = env_json(&undo);
    assert_eq!(undo_env["data"]["rev"], 4);

    let diff = run_rendom(&["scene", "diff", "2", "4"], Some(dir.path()));
    assert_eq!(diff.code, 0);
    let diff_env = env_json(&diff);
    assert!(
        diff_env["data"]["changed"].as_array().unwrap().is_empty(),
        "rev 4 after one undo must match rev 2: {diff_env}"
    );
}

// =========================================================================
// AC 5 & AC 6: size sheet, sheet in its 4 forms, compare, variant commands
// match docs/AGENT_WORKFLOW.md; conflicting variant refused with both values;
// kept variant is one revision with a name.
// =========================================================================
#[test]
fn size_sheet_four_sheet_forms_compare_and_variants_match_agent_workflow_and_conflict_rules() {
    let dir = tempfile::tempdir().unwrap();
    // Opening shot example from docs/AGENT_WORKFLOW.md section 3 (castle model 1:24 + person)
    let castle_scene = json!({
        "schema": "rendom.scene/1",
        "name": "castle",
        "frame": [540, 960],
        "seed": 11,
        "objects": [
            {"name": "table", "class": "stage", "size": [60, 60, 0.2], "at": [0, 0, -0.1], "look": "charcoal"},
            {"name": "base", "class": "rock", "size": [15, 10, 2], "on": "table", "look": "wet_rock"},
            {"name": "west_tower", "class": "fantasy_tower", "size": [1.2, 1.2, 7], "on": "base", "inside": {"back": 1}, "look": "slate"},
            {"name": "hall", "class": "hall", "size": [5, 2, 2.2], "on": "base", "right_of": "west_tower", "inside": {"back": 1}, "look": "slate"},
            {"name": "main_tower", "class": "fantasy_tower", "size": [1.6, 1.6, 10], "on": "base", "right_of": "hall", "inside": {"back": 1}, "look": "slate"},
            {"name": "gate", "class": "gatehouse", "size": [2.2, 1.5, 1.8], "on": "base", "right_of": "main_tower", "inside": {"back": 1}, "look": "slate"},
            {"name": "lawn", "class": "lawn", "size": [4, 3, 0.05], "on": "base", "front_of": "hall", "gap": 1, "look": "turf"},
            {"name": "person", "class": "person", "size": [0.5, 0.35, 1.75], "on": "table", "front_of": "base", "gap": 1.5, "screen": {"x": 82, "at": "light.on"}, "look": "dark_coat"}
        ],
        "groups": [
            {"name": "castle", "members": ["west_tower", "hall", "main_tower", "gate"], "centre_x": "base"},
            {"name": "model", "members": ["base", "castle", "lawn"], "scale": 24}
        ],
        "looks": {
            "charcoal": {"preset": "charcoal"},
            "wet_rock": {"preset": "wet_rock"},
            "slate": {"preset": "wet_slate"},
            "turf": {"preset": "turf"},
            "dark_coat": {"kind": "material.plain", "values": {"colour": [0.06, 0.06, 0.08], "roughness": 0.7}},
            "sun": {"preset": "warm_sun"}
        },
        "shots": [
            {
                "name": "model_shot",
                "from": "light.on",
                "to": "light.off",
                "camera": {"eye_z": 7, "vfov": 30, "want": {"castle": {"height": 32, "x": 40}, "horizon_y": 45}}
            }
        ]
    });
    let time_json = json!({
        "rate": [24, 1],
        "end": 120000,
        "strikes": {
            "light.on": 24000,
            "light.off": 96000
        }
    });
    std::fs::write(
        dir.path().join("scene.json"),
        serde_json::to_string_pretty(&castle_scene).unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("time.json"),
        serde_json::to_string_pretty(&time_json).unwrap(),
    )
    .unwrap();

    // 1. `rendom size sheet castle` (group inside 1:24 model -> two reference persons!)
    let ss = run_rendom(
        &["size", "sheet", "castle", "--out", "out/size_castle.png"],
        Some(dir.path()),
    );
    assert_eq!(ss.code, 0, "{}", ss.stdout);
    let ss_env = env_json(&ss);
    assert_eq!(ss_env["command"], "size sheet");
    assert_eq!(ss_env["data"]["name"], "castle");
    assert_eq!(ss_env["data"]["scale"], 24.0);
    assert_eq!(ss_env["data"]["is_model"], true);
    assert_eq!(ss_env["data"]["persons"].as_array().unwrap().len(), 2);
    assert!(dir.path().join("out/size_castle.png").is_file());

    // 2. `rendom sheet` in its 4 forms: --every, --strikes, --shot, --at
    // 2a. --every (and verify sheet.too_many names a step that fits)
    let too_many = run_rendom(&["sheet", "--every", "1f", "--max", "4"], Some(dir.path()));
    assert_eq!(too_many.code, 6);
    let tm_env = env_json(&too_many);
    assert_eq!(tm_env["error"]["code"], "sheet.too_many");
    assert!(
        tm_env["error"]["next"]
            .as_str()
            .unwrap()
            .contains("--every")
    );

    let every = run_rendom(
        &[
            "sheet",
            "--every",
            "1.0",
            "--samples",
            "2",
            "--out",
            "out/s_every.png",
        ],
        Some(dir.path()),
    );
    assert_eq!(every.code, 0, "{}\n{}", every.stdout, every.stderr);
    assert_eq!(env_json(&every)["data"]["mode"], "every");
    assert!(dir.path().join("out/s_every.png").is_file());

    // 2b. --strikes (before / at / after)
    let strikes = run_rendom(
        &[
            "sheet",
            "--strikes",
            "--samples",
            "2",
            "--out",
            "out/s_strikes.png",
        ],
        Some(dir.path()),
    );
    assert_eq!(strikes.code, 0, "{}\n{}", strikes.stdout, strikes.stderr);
    let st_env = env_json(&strikes);
    assert_eq!(st_env["data"]["mode"], "strikes");
    assert_eq!(st_env["data"]["tile_count"], 6); // 2 strikes * 3 tiles
    assert!(dir.path().join("out/s_strikes.png").is_file());

    // 2c. --shot
    let shot = run_rendom(
        &[
            "sheet",
            "--shot",
            "model_shot",
            "--max",
            "4",
            "--samples",
            "2",
            "--out",
            "out/s_shot.png",
        ],
        Some(dir.path()),
    );
    assert_eq!(shot.code, 0, "{}\n{}", shot.stdout, shot.stderr);
    assert_eq!(env_json(&shot)["data"]["mode"], "shot");
    assert!(dir.path().join("out/s_shot.png").is_file());

    // 2d. --at T1,T2
    let at = run_rendom(
        &[
            "sheet",
            "--at",
            "light.on,light.off-0.1",
            "--samples",
            "2",
            "--out",
            "out/s_at.png",
        ],
        Some(dir.path()),
    );
    assert_eq!(at.code, 0, "{}\n{}", at.stdout, at.stderr);
    assert_eq!(env_json(&at)["data"]["tile_count"], 2);
    assert!(dir.path().join("out/s_at.png").is_file());

    // 3. Variants: new, sheet, compare, conflict, keep, rm
    let vnew = run_rendom(
        &[
            "variant",
            "new",
            "person_left",
            "--set",
            "person.screen.x",
            "72",
        ],
        Some(dir.path()),
    );
    assert_eq!(vnew.code, 0, "{}", vnew.stdout);
    let vnew_env = env_json(&vnew);
    assert_eq!(vnew_env["command"], "variant new");
    assert_eq!(vnew_env["data"]["name"], "person_left");
    assert_eq!(vnew_env["data"]["differs"][0]["what"], "person.screen.x");
    assert_eq!(vnew_env["data"]["differs"][0]["from"], 82);
    assert_eq!(vnew_env["data"]["differs"][0]["to"], 72);

    let vsheet = run_rendom(
        &[
            "variant",
            "sheet",
            "scene",
            "person_left",
            "--at",
            "light.on",
            "--samples",
            "2",
            "--out",
            "out/vsheet.png",
        ],
        Some(dir.path()),
    );
    assert_eq!(vsheet.code, 0, "{}\n{}", vsheet.stdout, vsheet.stderr);
    assert_eq!(
        env_json(&vsheet)["data"]["variants"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert!(dir.path().join("out/vsheet.png").is_file());

    // Compare scene vs variant
    let cmp_var = run_rendom(
        &[
            "compare",
            "scene",
            "person_left",
            "--at",
            "light.on",
            "--samples",
            "2",
            "--out",
            "out/cmp_var.png",
        ],
        Some(dir.path()),
    );
    assert_eq!(cmp_var.code, 0, "{}\n{}", cmp_var.stdout, cmp_var.stderr);
    let cv_env = env_json(&cmp_var);
    assert_eq!(cv_env["command"], "compare");
    assert!(
        cv_env["data"]["largest_difference"]["value"]
            .as_f64()
            .unwrap()
            > 0.05
    );
    assert!(cv_env["data"]["largest_difference"]["screen"].is_array());
    assert!(dir.path().join("out/cmp_var.png").is_file());

    // Compare draft vs final: refused without --fit (`compare.size`), works with --fit!
    let cmp_size = run_rendom(
        &["compare", "draft", "final", "--at", "light.on"],
        Some(dir.path()),
    );
    assert_eq!(cmp_size.code, 6, "{}", cmp_size.stdout);
    assert_eq!(env_json(&cmp_size)["error"]["code"], "compare.size");
    assert!(
        env_json(&cmp_size)["error"]["next"]
            .as_str()
            .unwrap()
            .contains("--fit")
    );

    let cmp_fit = run_rendom(
        &[
            "compare",
            "draft",
            "final",
            "--at",
            "light.on",
            "--fit",
            "--samples",
            "2",
            "--out",
            "out/cmp_fit.png",
        ],
        Some(dir.path()),
    );
    assert_eq!(cmp_fit.code, 0, "{}\n{}", cmp_fit.stdout, cmp_fit.stderr);
    assert_eq!(env_json(&cmp_fit)["data"]["resized_to_smaller"], true);

    // AC 6: A later revision changes the same field -> variant refused with BOTH values!
    let conflict_edit = run_rendom(
        &["scene", "set", "person.screen.x", "68", "--by", "ben"],
        Some(dir.path()),
    );
    assert_eq!(conflict_edit.code, 0, "{}", conflict_edit.stdout);

    let keep_conflict = run_rendom(
        &["variant", "keep", "person_left", "--by", "anna"],
        Some(dir.path()),
    );
    assert_eq!(keep_conflict.code, 4, "{}", keep_conflict.stdout);
    let kc_env = env_json(&keep_conflict);
    assert_eq!(kc_env["error"]["code"], "variant.conflict");
    let msg = kc_env["error"]["message"].as_str().unwrap();
    assert!(
        msg.contains("68") && msg.contains("72"),
        "variant.conflict must show both values (68 and 72), got: {msg}"
    );

    // Drop the conflicted variant with `variant rm`
    let vrm = run_rendom(&["variant", "rm", "person_left"], Some(dir.path()));
    assert_eq!(vrm.code, 0, "{}", vrm.stdout);
    assert_eq!(env_json(&vrm)["data"]["removed"], "person_left");

    // Non-conflicting variant kept -> ONE revision with a name!
    let v2 = run_rendom(
        &[
            "variant",
            "new",
            "bright_sun",
            "--set",
            "looks.sun.strength",
            "3.8",
        ],
        Some(dir.path()),
    );
    assert_eq!(v2.code, 0, "{}", v2.stdout);

    let keep_ok = run_rendom(
        &["variant", "keep", "bright_sun", "--by", "anna"],
        Some(dir.path()),
    );
    assert_eq!(keep_ok.code, 0, "{}", keep_ok.stdout);
    let ko_env = env_json(&keep_ok);
    let kept_rev = ko_env["data"]["rev"].as_u64().unwrap();
    assert_eq!(ko_env["data"]["kept"], "bright_sun");

    let log_out = run_rendom(&["scene", "log", "--since", "0"], Some(dir.path()));
    let log_env = env_json(&log_out);
    let last_rev = log_env["data"]["revisions"]
        .as_array()
        .unwrap()
        .last()
        .unwrap();
    assert_eq!(last_rev["rev"], kept_rev);
    assert_eq!(last_rev["by"], "anna");
    assert_eq!(last_rev["command"], "variant keep bright_sun");

    // Compare revisions (rev 1 vs rev 2 where person moved)
    let cmp_revs = run_rendom(
        &[
            "compare",
            "1",
            "2",
            "--at",
            "light.on",
            "--samples",
            "2",
            "--out",
            "out/cmp_revs.png",
        ],
        Some(dir.path()),
    );
    assert_eq!(cmp_revs.code, 0, "{}\n{}", cmp_revs.stdout, cmp_revs.stderr);
    let cr_env = env_json(&cmp_revs);
    assert_eq!(cr_env["data"]["a"], "rev 1");
    assert_eq!(cr_env["data"]["b"], "rev 2");
    assert!(
        cr_env["data"]["largest_difference"]["value"]
            .as_f64()
            .unwrap()
            > 0.05
    );
}

// =========================================================================
// AC 8: The tower scene still gives identical frames.
// =========================================================================
#[test]
fn tower_scene_still_gives_identical_frames() {
    let dir = tempfile::tempdir().unwrap();
    let tower_scene = repo_root().join("tests/fixtures/tower/tower.scene.json");
    let out1 = dir.path().join("tower_a.png");
    let out2 = dir.path().join("tower_b.png");
    let scene_str = tower_scene.to_string_lossy().to_string();
    let o1 = out1.to_string_lossy().to_string();
    let o2 = out2.to_string_lossy().to_string();

    let r1 = run_rendom(
        &[
            "frame",
            "--scene",
            &scene_str,
            "--at",
            "96f",
            "--samples",
            "4",
            "--out",
            &o1,
        ],
        None,
    );
    assert_eq!(
        r1.code, 0,
        "tower frame 1 failed:\n{}\n{}",
        r1.stdout, r1.stderr
    );
    let r2 = run_rendom(
        &[
            "frame",
            "--scene",
            &scene_str,
            "--at",
            "96f",
            "--samples",
            "4",
            "--out",
            &o2,
        ],
        None,
    );
    assert_eq!(
        r2.code, 0,
        "tower frame 2 failed:\n{}\n{}",
        r2.stdout, r2.stderr
    );

    let img1 = read_png(&out1).unwrap();
    let img2 = read_png(&out2).unwrap();
    assert_eq!(
        img1.pixels(),
        img2.pixels(),
        "tower scene frames must have identical decoded pixels"
    );
}

// =========================================================================
// Review round: `soaked` FIRST knob (0 = identical bytes), calibrated window
// presets + warmth sentence, multi-look sheets/variants, shorthand paths,
// and `scene show <look>` effective values with defaults marked.
// =========================================================================
#[test]
fn soaked_knob_window_presets_multi_look_shorthand_and_scene_show_defaults() {
    // 1. `soaked` is a FIRST knob on material.slate and material.rock, and 0 leaves Stone bytes untouched
    for kind in ["material.slate", "material.rock"] {
        let knobs = rendom_look::knobs(kind);
        let sk = knobs
            .iter()
            .find(|k| k.name == "soaked")
            .unwrap_or_else(|| panic!("{kind} must expose `soaked`"));
        assert!(!sk.fine, "`soaked` must be a FIRST knob on {kind}");
    }
    let orig = rendom_shading::Look::default();
    let mut zero_slate = orig.slate;
    rendom_shading::params::apply_soaked(&mut zero_slate, 0, 0.0).unwrap();
    assert_eq!(
        rendom_shading::params::__bytemuck::bytes_of(&orig.slate),
        rendom_shading::params::__bytemuck::bytes_of(&zero_slate),
        "soaked=0 must produce exact identical bytes"
    );
    let mut wet_slate = orig.slate;
    rendom_shading::params::apply_soaked(&mut wet_slate, 0, 0.6).unwrap();
    assert!(
        wet_slate.wet_from < 0.0,
        "soaked=0.6 must wet vertical walls too"
    );
    assert!(
        wet_slate.wet_flat > orig.slate.wet_flat,
        "soaked=0.6 must raise wet_flat to prevent sparkle"
    );

    // 2. `wet_slate` and `wet_rock` presets use `soaked`; window presets are calibrated non-red
    for name in ["wet_slate", "wet_rock"] {
        let p = rendom_shading::presets::find(name).unwrap();
        assert!(
            p.values.iter().any(|(k, _)| *k == "soaked"),
            "preset {name} must use `soaked`"
        );
    }
    let pane_knobs = rendom_look::knobs("material.pane");
    let warmth_see = &pane_knobs.iter().find(|k| k.name == "warmth").unwrap().see;
    assert!(
        warmth_see.contains("1900")
            && warmth_see.contains("2500")
            && warmth_see.contains("5200")
            && warmth_see.contains("8500"),
        "pane warmth see must describe untinted Kelvin scale: {warmth_see}"
    );
    for (name, min_k, max_k) in [
        ("candle_window", 2350.0, 2700.0),
        ("amber_window", 1950.0, 2200.0),
        ("cool_window", 7500.0, 9500.0),
    ] {
        let p = rendom_shading::presets::find(name).unwrap();
        let w = p
            .values
            .iter()
            .find_map(|(k, v)| match (*k, v) {
                ("warmth", rendom_shading::PresetValue::Number(x)) => Some(*x),
                _ => None,
            })
            .unwrap();
        assert!(
            (min_k..=max_k).contains(&w),
            "preset {name} warmth {w} should sit in untinted band {min_k}..{max_k}"
        );
    }

    // 2b. Table per-piece colour tint is surfaced on both `scene show <thing or look>` and `sheet --knob`!
    let tower_scene = repo_root().join("tests/fixtures/tower/tower.scene.json");
    let tower_str = tower_scene.to_string_lossy().to_string();
    let show_obj = run_rendom(
        &["scene", "show", "--scene", &tower_str, "tower_windows_lit"],
        None,
    );
    assert_eq!(show_obj.code, 0, "{}", show_obj.stdout);
    let show_obj_env = env_json(&show_obj);
    let obj_tint = &show_obj_env["data"]["table_colour_tint"];
    assert_eq!(obj_tint["object"], "tower_windows_lit");
    assert_eq!(obj_tint["rows"], 27);
    assert!(
        obj_tint["mean"][2].as_f64().unwrap() < 0.1,
        "expected orange mean tint: {obj_tint}"
    );
    assert!(
        obj_tint["clear"]
            .as_str()
            .unwrap()
            .contains("rendom table set")
    );

    let show_look = run_rendom(
        &["scene", "show", "--scene", &tower_str, "tower_pane"],
        None,
    );
    assert_eq!(show_look.code, 0, "{}", show_look.stdout);
    let show_look_env = env_json(&show_look);
    let look_tints = show_look_env["data"]["table_colour_tints"]
        .as_array()
        .unwrap();
    assert_eq!(look_tints.len(), 1);
    assert_eq!(look_tints[0]["object"], "tower_windows_lit");
    assert!(
        look_tints[0]["clear"]
            .as_str()
            .unwrap()
            .contains("rendom table set")
    );

    // 3. Multi-look knob sheet, wildcard & shorthand paths in `scene set` and `variant new`,
    //    and `scene show <look>` with defaults included and marked
    let dir = tempfile::tempdir().unwrap();
    let scene_json = json!({
        "schema": "rendom.scene/1",
        "name": "multi_test",
        "frame": [540, 960],
        "seed": 3,
        "objects": [
            {"name": "ground", "class": "stage", "size": [60, 60, 0.2], "at": [0, 0, -0.1], "look": "earth", "build": {"kind": "plane"}},
            {"name": "wall_a", "class": "wall", "size": [3, 3, 6], "at": [-2.2, 0, 3], "look": "slate_a", "build": {"kind": "solid"}},
            {"name": "wall_b", "class": "wall", "size": [3, 3, 6], "at": [2.2, 0, 3], "look": "slate_b", "build": {"kind": "solid"}}
        ],
        "groups": [
            {"name": "all_slate", "members": ["wall_a", "wall_b"]}
        ],
        "looks": {
            "earth": {"preset": "charcoal"},
            "slate_a": {"kind": "material.slate"},
            "slate_b": {"kind": "material.slate"},
            "sun": {"preset": "moonlight"}
        },
        "shots": [
            {"name": "s1", "from": 0, "to": 1, "camera": [{"at": 0, "pos": [0, -18, 5], "target": [0, 0, 3], "vfov": 35}]}
        ]
    });
    std::fs::write(
        dir.path().join("scene.json"),
        serde_json::to_string_pretty(&scene_json).unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("time.json"),
        r#"{"rate":[24,1],"end":48000,"strikes":{}}"#,
    )
    .unwrap();

    // `scene show slate_a` includes values in force with defaults marked
    let show = run_rendom(&["scene", "show", "slate_a"], Some(dir.path()));
    assert_eq!(show.code, 0, "{}", show.stdout);
    let show_env = env_json(&show);
    assert_eq!(show_env["data"]["kind"], "material.slate");
    assert_eq!(show_env["data"]["values"]["soaked"]["value"], 0.0);
    assert_eq!(show_env["data"]["values"]["soaked"]["default"], true);
    assert_eq!(show_env["data"]["values"]["wet"]["value"], 0.9);
    assert_eq!(show_env["data"]["values"]["wet"]["default"], true);

    // Multi-look knob sheet (`slate_a,slate_b.soaked`) works without changing scene
    let ks = run_rendom(
        &[
            "sheet",
            "--knob",
            "slate_a,slate_b.soaked",
            "--values",
            "0,0.5,1",
            "--at",
            "0f",
            "--samples",
            "2",
            "--out",
            "out/multi_soaked.png",
        ],
        Some(dir.path()),
    );
    assert_eq!(ks.code, 0, "{}\n{}", ks.stdout, ks.stderr);
    let ks_env = env_json(&ks);
    assert_eq!(
        ks_env["data"]["knob"]["set_paths"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert!(ks_env["data"]["max_low_high_diff"].as_f64().unwrap() > 0.05);

    // Wildcard `--set looks.slate_*.values.soaked 0.6` and shorthand `slate_a.wet_from -0.2` in `variant new`
    let vnew = run_rendom(
        &[
            "variant",
            "new",
            "rain",
            "--set",
            "looks.slate_*.values.soaked",
            "0.6",
            "--set",
            "slate_a.wet_from",
            "-0.2",
        ],
        Some(dir.path()),
    );
    assert_eq!(vnew.code, 0, "{}", vnew.stdout);
    let vnew_env = env_json(&vnew);
    let differs = vnew_env["data"]["differs"].as_array().unwrap();
    assert!(
        differs
            .iter()
            .any(|d| d["what"] == "looks.slate_a.values.soaked" && d["to"] == 0.6)
    );
    assert!(
        differs
            .iter()
            .any(|d| d["what"] == "looks.slate_b.values.soaked" && d["to"] == 0.6)
    );
    assert!(
        differs
            .iter()
            .any(|d| d["what"] == "looks.slate_a.values.wet_from" && d["to"] == -0.2)
    );

    // Shorthand `slate_a.wet_from -0.3` and wildcard `looks.slate_*.values.soaked 0.6` in `scene set`
    let sset = run_rendom(
        &[
            "scene",
            "set",
            "looks.slate_*.values.soaked",
            "0.6",
            "slate_a.wet_from",
            "-0.3",
            "--by",
            "goethe",
        ],
        Some(dir.path()),
    );
    assert_eq!(sset.code, 0, "{}", sset.stdout);

    // Now `scene show slate_a` marks soaked & wet_from as non-default ("written") and derived fields ("soaked")
    let show2 = run_rendom(&["scene", "show", "slate_a"], Some(dir.path()));
    assert_eq!(show2.code, 0, "{}", show2.stdout);
    let show2_env = env_json(&show2);
    assert_eq!(show2_env["data"]["values"]["soaked"]["value"], 0.6);
    assert_eq!(show2_env["data"]["values"]["soaked"]["default"], false);
    assert_eq!(show2_env["data"]["values"]["soaked"]["from"], "written");
    assert_eq!(show2_env["data"]["values"]["wet_from"]["value"], -0.3);
    assert_eq!(show2_env["data"]["values"]["wet_from"]["from"], "written");
    assert_eq!(show2_env["data"]["values"]["chalk"]["default"], false);
    assert_eq!(show2_env["data"]["values"]["chalk"]["from"], "soaked");
}

#[test]
fn motion_command_soaked_presets_and_scene_new_draw_at_once() {
    // 1. `scene new` followed immediately by `frame` (even without `--scene`) draws without another command.
    let new_dir = tempfile::tempdir().unwrap();
    let created = run_rendom(
        &["scene", "new", "--name", "at_once", "--by", "laban"],
        Some(new_dir.path()),
    );
    assert_eq!(created.code, 0, "{}", created.stdout);
    let drawn = run_rendom(
        &[
            "frame",
            "--at",
            "0f",
            "--samples",
            "4",
            "--out",
            "out/f0.png",
        ],
        Some(new_dir.path()),
    );
    assert_eq!(drawn.code, 0, "{}\n{}", drawn.stdout, drawn.stderr);
    assert!(new_dir.path().join("out/f0.png").exists());

    // 2. `soaked` at 0, 0.5, 1 gives clearly different pictures on `dry_slate`, `wet_slate`, and
    //    plain `material.slate`, while preset-alone scenes keep identical bytes.
    for (label, look_json) in [
        ("dry_slate", json!({"preset": "dry_slate"})),
        ("wet_slate", json!({"preset": "wet_slate"})),
        ("plain_slate", json!({"kind": "material.slate"})),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let scene_json = json!({
            "schema": "rendom.scene/1",
            "name": format!("soaked_{label}"),
            "frame": [540, 960],
            "seed": 7,
            "objects": [
                {"name": "ground", "class": "stage", "size": [40, 40, 0.2], "at": [0, 0, -0.1], "look": "earth", "build": {"kind": "plane"}},
                {"name": "block", "class": "wall", "size": [4, 2, 5], "at": [0, 0, 2.5], "look": "stone", "build": {"kind": "solid"}}
            ],
            "looks": {
                "earth": {"preset": "charcoal"},
                "stone": look_json,
                "sun": {"kind": "light.key", "values": {"direction": [-0.45, -0.65, 0.60], "colour": [1.0, 0.94, 0.86], "strength": 2.6}}
            },
            "shots": [
                {"name": "s1", "from": 0, "to": 1, "camera": [{"at": 0, "pos": [0, -11, 3.2], "target": [0, 0, 2.5], "vfov": 35}]}
            ]
        });
        std::fs::write(
            dir.path().join("scene.json"),
            serde_json::to_string_pretty(&scene_json).unwrap(),
        )
        .unwrap();
        std::fs::write(
            dir.path().join("time.json"),
            r#"{"rate":[24,1],"end":48000,"strikes":{}}"#,
        )
        .unwrap();

        // Preset-only byte invariance: rendering `preset: dry_slate/wet_slate` matches the
        // explicit preset values byte-for-byte.
        if label != "plain_slate" {
            let p_a = dir.path().join("out/preset_only.png");
            let r_a = run_rendom(
                &[
                    "frame",
                    "--scene",
                    "scene.json",
                    "--at",
                    "0f",
                    "--samples",
                    "4",
                    "--out",
                    p_a.to_str().unwrap(),
                ],
                Some(dir.path()),
            );
            assert_eq!(r_a.code, 0, "{label}: {}\n{}", r_a.stdout, r_a.stderr);

            let preset = rendom_shading::presets::find(label).unwrap();
            let mut explicit = scene_json.clone();
            explicit["looks"]["stone"] = json!({
                "kind": preset.kind,
                "values": preset.values_json(),
            });
            std::fs::write(
                dir.path().join("explicit.json"),
                serde_json::to_string_pretty(&explicit).unwrap(),
            )
            .unwrap();
            let p_b = dir.path().join("out/explicit.png");
            let r_b = run_rendom(
                &[
                    "frame",
                    "--scene",
                    "explicit.json",
                    "--at",
                    "0f",
                    "--samples",
                    "4",
                    "--out",
                    p_b.to_str().unwrap(),
                ],
                Some(dir.path()),
            );
            assert_eq!(
                r_b.code, 0,
                "{label} explicit: {}\n{}",
                r_b.stdout, r_b.stderr
            );
            assert_eq!(
                std::fs::read(&p_a).unwrap(),
                std::fs::read(&p_b).unwrap(),
                "{label}: preset alone must keep exact PNG bytes"
            );
        }

        // Sweep soaked 0, 0.5, 1: all three must be clearly different (`barely_visible == false`)
        // and each pair (0 vs 0.5, 0.5 vs 1) must differ on the stone block itself.
        let ks = run_rendom(
            &[
                "sheet",
                "--knob",
                "stone.soaked",
                "--values",
                "0,0.5,1",
                "--at",
                "0f",
                "--samples",
                "4",
                "--out",
                "out/soaked.png",
            ],
            Some(dir.path()),
        );
        assert_eq!(ks.code, 0, "{label} sheet: {}\n{}", ks.stdout, ks.stderr);
        let ks_env = env_json(&ks);
        assert_eq!(
            ks_env["data"]["barely_visible"], false,
            "{label}: soaked 0,0.5,1 must be clearly visible: {ks_env}"
        );
        assert!(
            ks_env["data"]["thing_p95_diff"].as_f64().unwrap() > 0.045,
            "{label}: thing_p95_diff too small: {ks_env}"
        );

        let mut frames = Vec::new();
        for (i, val) in ["0", "0.5", "1"].iter().enumerate() {
            let set = run_rendom(
                &[
                    "scene",
                    "set",
                    "looks.stone.values.soaked",
                    val,
                    "--by",
                    "laban",
                ],
                Some(dir.path()),
            );
            assert_eq!(set.code, 0, "{label} set {val}: {}", set.stdout);
            let out = dir.path().join(format!("out/s_{i}.png"));
            let fr = run_rendom(
                &[
                    "frame",
                    "--scene",
                    "scene.json",
                    "--at",
                    "0f",
                    "--samples",
                    "4",
                    "--out",
                    out.to_str().unwrap(),
                ],
                Some(dir.path()),
            );
            assert_eq!(
                fr.code, 0,
                "{label} frame {val}: {}\n{}",
                fr.stdout, fr.stderr
            );
            frames.push(std::fs::read(&out).unwrap());
        }
        assert_ne!(
            frames[0], frames[1],
            "{label}: soaked 0 and 0.5 must produce different frames"
        );
        assert_ne!(
            frames[1], frames[2],
            "{label}: soaked 0.5 and 1 must produce different frames"
        );
    }

    // 3. Four motion cases (box, group, copy of a part, wall of pieces): one command makes each
    //    fly in and stand still on `beat`; the drawn frame at `beat` equals the scene without movement!
    let dir = tempfile::tempdir().unwrap();
    let scene_json = json!({
        "schema": "rendom.scene/1",
        "name": "motion_four",
        "frame": [540, 960],
        "seed": 11,
        "parts": {
            "pillar_part": {
                "objects": [
                    {"name": "base", "class": "block", "size": ["self-0.2", "self-0.2", "self-0.5"], "on": "self", "look": "stone"},
                    {"name": "cap", "class": "block", "size": ["self", "self", 0.5], "on": "base", "look": "warm"}
                ]
            }
        },
        "objects": [
            {"name": "ground", "class": "stage", "size": [60, 60, 0.2], "at": [0, 0, -0.1], "look": "earth", "build": {"kind": "plane"}},
            {"name": "lantern", "class": "block", "size": [0.8, 0.8, 0.8], "at": [-2.2, 0, 0.4], "look": "warm"},
            {"name": "g1", "class": "block", "size": [0.7, 0.7, 0.7], "at": [-0.8, 0.5, 0.35], "look": "stone"},
            {"name": "g2", "class": "block", "size": [0.7, 0.7, 0.7], "at": [0.2, 0.5, 0.35], "look": "stone"},
            {"name": "post", "class": "block", "part": "pillar_part", "size": [1.0, 1.0, 1.4], "on": "ground", "right_of": "g2", "gap": 1.0}
        ],
        "groups": [
            {"name": "stones", "members": ["g1", "g2"]}
        ],
        "looks": {
            "earth": {"preset": "charcoal"},
            "stone": {"preset": "dry_slate"},
            "warm": {"kind": "material.plain", "values": {"colour": [0.7, 0.45, 0.2], "roughness": 0.6}},
            "sun": {"kind": "light.key", "values": {"direction": [-0.5, -0.6, 0.62], "colour": [1.0, 0.92, 0.82], "strength": 2.4}}
        },
        "shots": [
            {"name": "main", "from": 0, "to": 2, "camera": [{"at": 0, "pos": [0, -14, 3.5], "target": [0, 0, 1.5], "vfov": 35}]}
        ]
    });
    std::fs::write(
        dir.path().join("scene.json"),
        serde_json::to_string_pretty(&scene_json).unwrap(),
    )
    .unwrap();
    let take_over = run_rendom(
        &["scene", "new", "scene.json", "--by", "laban"],
        Some(dir.path()),
    );
    assert_eq!(take_over.code, 0, "{}", take_over.stdout);
    assert_eq!(
        run_rendom(
            &["clock", "set", "end", "2", "--by", "laban"],
            Some(dir.path())
        )
        .code,
        0
    );
    assert_eq!(
        run_rendom(
            &["clock", "set", "beat", "--at", "1.0", "--by", "laban"],
            Some(dir.path())
        )
        .code,
        0
    );
    let wall_r = run_rendom(
        &[
            "table",
            "make",
            "brickwall",
            "--builtin",
            "wall",
            "class=wall",
            "size=[3.6,0.5,1.8]",
            "at=[0,3,0.9]",
            "look=stone",
            "--scene",
            "scene.json",
            "--by",
            "laban",
        ],
        Some(dir.path()),
    );
    assert_eq!(wall_r.code, 0, "{}\n{}", wall_r.stdout, wall_r.stderr);

    // Baseline frame at `beat` WITHOUT any movement.
    let base_out = dir.path().join("out/base_beat.png");
    let base_r = run_rendom(
        &[
            "frame",
            "--scene",
            "scene.json",
            "--at",
            "beat",
            "--samples",
            "4",
            "--out",
            base_out.to_str().unwrap(),
        ],
        Some(dir.path()),
    );
    assert_eq!(base_r.code, 0, "{}\n{}", base_r.stdout, base_r.stderr);
    let base_bytes = std::fs::read(&base_out).unwrap();

    // Add movement to all four targets with one command each!
    for cmd in [
        vec![
            "scene",
            "motion",
            "add",
            "lantern",
            "arrival",
            "land=beat",
            "flight=0.6",
            "from=[8,0,6]",
            "spin=[1,0.5,-1]",
            "--by",
            "laban",
        ],
        vec![
            "scene",
            "motion",
            "add",
            "stones",
            "arrival",
            "land=beat",
            "flight=0.5",
            "from=[-8,0,6]",
            "spread=0.4",
            "--by",
            "laban",
        ],
        vec![
            "scene",
            "motion",
            "add",
            "post",
            "arrival",
            "land=beat",
            "flight=0.6",
            "from=[0,0,8]",
            "--by",
            "laban",
        ],
        vec![
            "scene",
            "motion",
            "add",
            "brickwall",
            "arrival",
            "land=beat",
            "flight=0.5",
            "spread=0.4",
            "--by",
            "laban",
        ],
    ] {
        let r = run_rendom(&cmd, Some(dir.path()));
        assert_eq!(r.code, 0, "{cmd:?}: {}\n{}", r.stdout, r.stderr);
    }

    // Mid-flight frame differs from rest; strike frame at `beat` is BYTE-IDENTICAL to baseline!
    let mid_out = dir.path().join("out/mid.png");
    let mid_r = run_rendom(
        &[
            "frame",
            "--scene",
            "scene.json",
            "--at",
            "16f",
            "--samples",
            "4",
            "--out",
            mid_out.to_str().unwrap(),
        ],
        Some(dir.path()),
    );
    assert_eq!(mid_r.code, 0, "{}\n{}", mid_r.stdout, mid_r.stderr);
    assert_ne!(
        std::fs::read(&mid_out).unwrap(),
        base_bytes,
        "mid-flight frame must show motion"
    );

    let beat_out = dir.path().join("out/moving_beat.png");
    let beat_r = run_rendom(
        &[
            "frame",
            "--scene",
            "scene.json",
            "--at",
            "beat",
            "--samples",
            "4",
            "--out",
            beat_out.to_str().unwrap(),
        ],
        Some(dir.path()),
    );
    assert_eq!(beat_r.code, 0, "{}\n{}", beat_r.stdout, beat_r.stderr);
    assert_eq!(
        std::fs::read(&beat_out).unwrap(),
        base_bytes,
        "drawn frame at the strike must equal the scene without movement byte-for-byte"
    );
}
