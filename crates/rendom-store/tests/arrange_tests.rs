use rendom_store::{
    CheckSummary, ExitCode, FnHook, HookOutcome, MovedEntry, MutateOptions, NoopHook,
    RenameOptions, SceneStore, default_element_seed, find_dangling_references,
    object_id_for_name,
};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use tempfile::TempDir;

/// Full castle opening shot from `docs/AGENT_WORKFLOW.md`, section 3.
fn castle_scene() -> Value {
    json!({
        "schema": "rendom.scene/1",
        "name": "castle",
        "clock": "clock.json",
        "frame": [1080, 1920],
        "seed": 11,
        "objects": [
            {"name": "table", "class": "stage", "size": [60, 60, 0.2], "at": [0, 0, -0.1], "look": "charcoal"},
            {"name": "base", "class": "rock", "size": [15, 10, 2], "on": "table", "look": "wet_rock"},
            {"name": "west_tower", "class": "fantasy_tower", "size": [1.2, 1.2, 7], "on": "base", "inside": {"back": 1}, "look": "slate"},
            {"name": "hall", "class": "hall", "size": [5, 2, 2.2], "on": "base", "right_of": "west_tower", "inside": {"back": 1}, "look": "slate"},
            {"name": "main_tower", "class": "fantasy_tower", "size": [1.6, 1.6, 10], "on": "base", "right_of": "hall", "inside": {"back": 1}, "look": "slate"},
            {"name": "gate", "class": "gatehouse", "size": [2.2, 1.5, 1.8], "on": "base", "right_of": "main_tower", "inside": {"back": 1}, "look": "slate"},
            {"name": "lawn", "class": "lawn", "size": [4, 3, 0.05], "on": "base", "front_of": "hall", "gap": 1, "look": "turf"},
            {"name": "wall_front", "class": "wall", "size": ["lawn+0.3", 0.15, 0.3], "on": "base", "front_of": "lawn", "look": "honey"},
            {"name": "wall_back", "class": "wall", "size": ["lawn+0.3", 0.15, 0.3], "on": "base", "behind": "lawn", "look": "honey"},
            {"name": "wall_left", "class": "wall", "size": [0.15, "lawn", 0.3], "on": "base", "left_of": "lawn", "look": "honey"},
            {"name": "wall_right", "class": "wall", "size": [0.15, "lawn", 0.3], "on": "base", "right_of": "lawn", "look": "honey"},
            {"name": "person", "class": "person", "size": [0.5, 0.35, 1.75], "on": "table", "front_of": "base", "gap": 1.5, "screen": {"x": 82, "at": "light.on"}, "look": "dark_coat"}
        ],
        "groups": [
            {"name": "castle", "members": ["west_tower", "hall", "main_tower", "gate"], "centre_x": "base"},
            {"name": "model", "members": ["base", "castle", "lawn", "wall_front", "wall_back", "wall_left", "wall_right"], "scale": 24}
        ],
        "shots": [
            {"name": "model_shot", "from": "light.on", "to": "light.off",
             "camera": {"eye_z": 7, "vfov": 30, "want": {"castle": {"height": 32, "x": 40}, "horizon_y": 45}}}
        ]
    })
}

fn find_obj<'a>(scene: &'a Value, name: &str) -> &'a Map<String, Value> {
    scene["objects"]
        .as_array()
        .unwrap()
        .iter()
        .find(|o| o["name"].as_str() == Some(name))
        .unwrap_or_else(|| panic!("object '{name}' not found"))
        .as_object()
        .unwrap()
}

fn find_group<'a>(scene: &'a Value, name: &str) -> &'a Map<String, Value> {
    scene["groups"]
        .as_array()
        .unwrap()
        .iter()
        .find(|g| g["name"].as_str() == Some(name))
        .unwrap_or_else(|| panic!("group '{name}' not found"))
        .as_object()
        .unwrap()
}

fn snapshot_tree(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut map = BTreeMap::new();
    fn walk(base: &Path, dir: &Path, out: &mut BTreeMap<PathBuf, Vec<u8>>) {
        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    walk(base, &p, out);
                } else if p.is_file() {
                    let rel = p.strip_prefix(base).unwrap().to_path_buf();
                    out.insert(rel, fs::read(&p).unwrap());
                }
            }
        }
    }
    walk(root, root, &mut map);
    map
}

fn dependency_hook() -> FnHook<impl Fn(&Value, &Value, &[rendom_store::FieldChange]) -> HookOutcome>
{
    FnHook::new(|_before: &Value, after: &Value, changed: &[rendom_store::FieldChange]| {
        let mut dependents: BTreeMap<String, Vec<String>> = BTreeMap::new();
        if let Some(objs) = after.get("objects").and_then(Value::as_array) {
            for obj in objs {
                let Some(name) = obj.get("name").and_then(Value::as_str) else {
                    continue;
                };
                for rel in ["on", "left_of", "right_of", "front_of", "behind"] {
                    if let Some(target) = obj.get(rel).and_then(Value::as_str) {
                        dependents
                            .entry(target.to_string())
                            .or_default()
                            .push(name.to_string());
                    }
                }
                if let Some(align) = obj.get("align").and_then(Value::as_object) {
                    for target in align.values().filter_map(Value::as_str) {
                        dependents
                            .entry(target.to_string())
                            .or_default()
                            .push(name.to_string());
                    }
                }
            }
        }

        let mut seeds = BTreeSet::new();
        for ch in changed {
            let mut segs = ch.what.split('.');
            let Some(entity) = segs.next() else { continue };
            let field = segs.next().unwrap_or("");
            if matches!(
                field,
                "at" | "on" | "lift" | "left_of" | "right_of" | "front_of" | "behind" | "gap"
                    | "align" | "inside" | "screen" | "size"
            ) {
                seeds.insert(entity.to_string());
            }
        }

        let mut moved = Vec::new();
        let mut visited = BTreeSet::new();
        let mut queue: VecDeque<(String, String)> = VecDeque::new();
        for s in &seeds {
            visited.insert(s.clone());
            if let Some(children) = dependents.get(s) {
                for child in children {
                    if visited.insert(child.clone()) {
                        queue.push_back((child.clone(), s.clone()));
                    }
                }
            }
        }
        while let Some((node, cause)) = queue.pop_front() {
            let mut changes = Map::new();
            changes.insert("moved_with".to_string(), json!(cause));
            moved.push(MovedEntry {
                name: node.clone(),
                changes,
                because: format!("{cause} moved"),
            });
            if let Some(children) = dependents.get(&node) {
                for child in children {
                    if visited.insert(child.clone()) {
                        queue.push_back((child.clone(), cause.clone()));
                    }
                }
            }
        }

        HookOutcome {
            check: CheckSummary::ok(),
            moved,
        }
    })
}

// ---------------------------------------------------------------------------
// 1. COPY: group of four things with relations among them + single object copy
// ---------------------------------------------------------------------------

#[test]
fn copy_group_of_four_rewires_internal_relations_and_keeps_external() {
    let dir = TempDir::new().unwrap();
    let store = SceneStore::create(dir.path().join("castle.json"), castle_scene(), &NoopHook).unwrap();

    // Dry run writes nothing.
    let before_tree = snapshot_tree(dir.path());
    let dry = store
        .copy(
            "castle",
            "castle2",
            &[("right_of", json!("castle")), ("gap", json!(3))],
            &MutateOptions {
                dry_run: true,
                expect_rev: Some(1),
            },
            &NoopHook,
        )
        .unwrap();
    assert!(dry.dry_run);
    assert!(!dry.noop);
    assert_eq!(dry.rev, 1);
    assert_eq!(snapshot_tree(dir.path()), before_tree);

    // Wrong expect_rev refused.
    let err = store
        .copy(
            "castle",
            "castle2",
            &[("right_of", json!("castle")), ("gap", json!(3))],
            &MutateOptions {
                dry_run: false,
                expect_rev: Some(99),
            },
            &NoopHook,
        )
        .unwrap_err();
    assert_eq!(err.code, "scene.rev_conflict");

    // Actual copy is one revision.
    let res = store
        .copy(
            "castle",
            "castle2",
            &[("right_of", json!("castle")), ("gap", json!(3))],
            &MutateOptions {
                dry_run: false,
                expect_rev: Some(1),
            },
            &NoopHook,
        )
        .unwrap();
    assert_eq!(res.rev, 2);
    assert!(!res.noop);

    // Repeating the exact same copy is idempotent (noop, no new revision).
    let dup = store
        .copy(
            "castle",
            "castle2",
            &[("right_of", json!("castle")), ("gap", json!(3))],
            &MutateOptions::default(),
            &NoopHook,
        )
        .unwrap();
    assert!(dup.noop);
    assert_eq!(dup.rev, 2);

    let (_, scene) = store.load().unwrap();
    assert!(find_dangling_references(&scene).is_empty());

    // Compare original group `castle` and copied group `castle2`, name by name!
    let orig_group = find_group(&scene, "castle");
    let copy_group = find_group(&scene, "castle2");
    assert_eq!(
        orig_group["members"],
        json!(["west_tower", "hall", "main_tower", "gate"])
    );
    assert_eq!(
        copy_group["members"],
        json!(["castle2_west_tower", "castle2_hall", "castle2_main_tower", "castle2_gate"])
    );
    assert!(
        copy_group.get("centre_x").is_none(),
        "centre_x must be cleared when X is placed by right_of"
    );

    // Member 1: west_tower vs castle2_west_tower
    let orig_wt = find_obj(&scene, "west_tower");
    let copy_wt = find_obj(&scene, "castle2_west_tower");
    assert_eq!(copy_wt["class"], orig_wt["class"]);
    assert_eq!(copy_wt["size"], orig_wt["size"]);
    assert_eq!(copy_wt["look"], orig_wt["look"]);
    assert_eq!(copy_wt["on"], json!("base")); // external kept
    assert_eq!(copy_wt["right_of"], json!("castle")); // override applied
    assert_eq!(copy_wt["gap"], json!(3)); // override applied
    assert_eq!(copy_wt["inside"], json!({"back": 1}));

    // Member 2: hall vs castle2_hall
    let orig_hall = find_obj(&scene, "hall");
    let copy_hall = find_obj(&scene, "castle2_hall");
    assert_eq!(copy_hall["size"], orig_hall["size"]);
    assert_eq!(copy_hall["on"], json!("base")); // external kept
    assert_eq!(copy_hall["right_of"], json!("castle2_west_tower")); // internal -> copy!
    assert_eq!(copy_hall["inside"], json!({"back": 1}));

    // Member 3: main_tower vs castle2_main_tower
    let orig_mt = find_obj(&scene, "main_tower");
    let copy_mt = find_obj(&scene, "castle2_main_tower");
    assert_eq!(copy_mt["size"], orig_mt["size"]);
    assert_eq!(copy_mt["on"], json!("base")); // external kept
    assert_eq!(copy_mt["right_of"], json!("castle2_hall")); // internal -> copy!

    // Member 4: gate vs castle2_gate
    let orig_gate = find_obj(&scene, "gate");
    let copy_gate = find_obj(&scene, "castle2_gate");
    assert_eq!(copy_gate["size"], orig_gate["size"]);
    assert_eq!(copy_gate["on"], json!("base")); // external kept
    assert_eq!(copy_gate["right_of"], json!("castle2_main_tower")); // internal -> copy!

    // Also test copying a nested group (`model` contains `base`, `castle`, `lawn`, `wall_*`)
    // where `wall_front` has size expression `["lawn+0.3", 0.15, 0.3]`.
    let res3 = store
        .copy("model", "model2", &[], &MutateOptions::default(), &NoopHook)
        .unwrap();
    assert_eq!(res3.rev, 3);
    let (_, scene3) = store.load().unwrap();
    assert!(find_dangling_references(&scene3).is_empty());
    let m2_base = find_obj(&scene3, "model2_base");
    assert_eq!(m2_base["on"], json!("table")); // external to model -> kept!
    let m2_wf = find_obj(&scene3, "model2_wall_front");
    assert_eq!(m2_wf["on"], json!("model2_base")); // internal -> copy!
    assert_eq!(m2_wf["front_of"], json!("model2_lawn")); // internal -> copy!
    assert_eq!(m2_wf["size"], json!(["model2_lawn+0.3", 0.15, 0.3])); // size expr -> copy!
    let m2_castle = find_group(&scene3, "model2_castle");
    assert_eq!(m2_castle["centre_x"], json!("model2_base")); // internal -> copy!

    // Single object copy with dangling target in override is refused!
    let err_dangling = store
        .copy(
            "west_tower",
            "ghost_tower",
            &[("right_of", json!("does_not_exist")), ("gap", json!(1))],
            &MutateOptions::default(),
            &NoopHook,
        )
        .unwrap_err();
    assert_eq!(err_dangling.code, "scene.unknown_name");
}

// ---------------------------------------------------------------------------
// 2. MOVE: all four sides + Z + `at` + `place.held`
// ---------------------------------------------------------------------------

#[test]
fn move_preserves_relations_with_exact_signs_for_all_four_sides_and_refuses_held() {
    let dir = TempDir::new().unwrap();
    let store = SceneStore::create(dir.path().join("castle.json"), castle_scene(), &NoopHook).unwrap();
    let opts = MutateOptions::default();

    // 1. `right_of`: +1.5 m along +X -> gap changes by +1.5 (0 -> 1.5), relation stays.
    store.move_by("wall_right", [1.5, 0.0, 0.0], &opts, &NoopHook).unwrap();
    let (_, s) = store.load().unwrap();
    assert_eq!(find_obj(&s, "wall_right")["right_of"], json!("lawn"));
    assert_eq!(find_obj(&s, "wall_right")["gap"].as_f64().unwrap(), 1.5);

    // 2. `left_of`: +1.5 m along +X (towards lawn) -> gap changes by -1.5 (0 -> -1.5);
    //    then -1.5 m along -X (away from lawn) -> gap returns to 0, another -1.5 -> +1.5!
    store.move_by("wall_left", [1.5, 0.0, 0.0], &opts, &NoopHook).unwrap();
    let (_, s) = store.load().unwrap();
    assert_eq!(find_obj(&s, "wall_left")["left_of"], json!("lawn"));
    assert_eq!(find_obj(&s, "wall_left")["gap"].as_f64().unwrap(), -1.5);
    store.move_by("wall_left", [-3.0, 0.0, 0.0], &opts, &NoopHook).unwrap();
    let (_, s) = store.load().unwrap();
    assert_eq!(find_obj(&s, "wall_left")["gap"].as_f64().unwrap(), 1.5);

    // 3. `behind` (+Y side): +1.5 m along +Y -> gap changes by +1.5 (0 -> 1.5).
    store.move_by("wall_back", [0.0, 1.5, 0.0], &opts, &NoopHook).unwrap();
    let (_, s) = store.load().unwrap();
    assert_eq!(find_obj(&s, "wall_back")["behind"], json!("lawn"));
    assert_eq!(find_obj(&s, "wall_back")["gap"].as_f64().unwrap(), 1.5);

    // 4. `front_of` (-Y side): +1.5 m along +Y (towards hall) -> gap decreases by 1.5 (1 -> -0.5);
    //    moving -1.5 m along -Y (further in front) -> gap increases by +1.5 (-0.5 -> 1.0 -> 2.5)!
    store.move_by("lawn", [0.0, 1.5, 0.0], &opts, &NoopHook).unwrap();
    let (_, s) = store.load().unwrap();
    assert_eq!(find_obj(&s, "lawn")["front_of"], json!("hall"));
    assert_eq!(find_obj(&s, "lawn")["gap"].as_f64().unwrap(), -0.5);
    store.move_by("lawn", [0.0, -3.0, 0.0], &opts, &NoopHook).unwrap();
    let (_, s) = store.load().unwrap();
    assert_eq!(find_obj(&s, "lawn")["gap"].as_f64().unwrap(), 2.5);

    // 5. `on` (+Z): +1.5 m along +Z -> lift becomes 1.5, `on` stays!
    store.move_by("base", [0.0, 0.0, 1.5], &opts, &NoopHook).unwrap();
    let (_, s) = store.load().unwrap();
    assert_eq!(find_obj(&s, "base")["on"], json!("table"));
    assert_eq!(find_obj(&s, "base")["lift"].as_f64().unwrap(), 1.5);

    // 6. `at`: shifts all three coordinates directly.
    store.move_by("table", [1.5, -2.0, 0.5], &opts, &NoopHook).unwrap();
    let (_, s) = store.load().unwrap();
    let at = find_obj(&s, "table")["at"].as_array().unwrap();
    assert_eq!(at[0].as_f64().unwrap(), 1.5);
    assert_eq!(at[1].as_f64().unwrap(), -2.0);
    assert!((at[2].as_f64().unwrap() - 0.4).abs() < 1e-9);

    // 7. Zero delta is a noop.
    let noop = store.move_by("person", [0.0, 0.0, 0.0], &opts, &NoopHook).unwrap();
    assert!(noop.noop);

    // 8. Held by `screen.x`: moving person along X -> place.held naming person.screen.x!
    let err_screen = store
        .move_by("person", [1.5, 0.0, 0.0], &opts, &NoopHook)
        .unwrap_err();
    assert_eq!(err_screen.code, "place.held");
    assert_eq!(err_screen.exit_code, ExitCode::RefusedByCheck);
    assert!(err_screen.message.contains("person.screen.x"), "got: {}", err_screen.message);
    assert!(!err_screen.next.is_empty());

    // 9. Held by `inside.back`: moving hall along Y -> place.held naming hall.inside.back!
    let err_inside = store
        .move_by("hall", [0.0, 1.5, 0.0], &opts, &NoopHook)
        .unwrap_err();
    assert_eq!(err_inside.code, "place.held");
    assert!(err_inside.message.contains("hall.inside.back"), "got: {}", err_inside.message);

    // 10. Held by neighbour's middle: lawn has `front_of: hall`, no X key -> moving lawn along X
    //     refuses with `place.held` naming `lawn.front_of`!
    let err_mid = store
        .move_by("lawn", [1.5, 0.0, 0.0], &opts, &NoopHook)
        .unwrap_err();
    assert_eq!(err_mid.code, "place.held");
    assert!(err_mid.message.contains("lawn.front_of"), "got: {}", err_mid.message);

    // 11. Held by `align`: add an object aligned to hall and try moving along its aligned axis.
    store
        .add(
            json!({"name": "banner", "class": "prop", "size": [1, 0.2, 2], "on": "base", "align": {"left": "hall"}, "front_of": "hall"}),
            &opts,
            &NoopHook,
        )
        .unwrap();
    let err_align = store
        .move_by("banner", [1.5, 0.0, 0.0], &opts, &NoopHook)
        .unwrap_err();
    assert_eq!(err_align.code, "place.held");
    assert!(err_align.message.contains("banner.align.left"), "got: {}", err_align.message);

    // 12. Held by group `centre_x`: west_tower has no X relation and sits in `castle` (centre_x: base).
    let err_centre = store
        .move_by("west_tower", [1.5, 0.0, 0.0], &opts, &NoopHook)
        .unwrap_err();
    assert_eq!(err_centre.code, "place.held");
    assert!(err_centre.message.contains("castle.centre_x"), "got: {}", err_centre.message);
}

// ---------------------------------------------------------------------------
// 3. SWAP: apart, adjacent (one beside the other), neighbour referring to both, involution
// ---------------------------------------------------------------------------

#[test]
fn swap_apart_adjacent_and_shared_neighbours_is_involution_with_no_self_refs() {
    let dir = TempDir::new().unwrap();
    let scene_path = dir.path().join("castle.json");
    let mut initial = castle_scene();
    // Add a neighbour `bridge` that refers to BOTH `west_tower` AND `main_tower`!
    initial["objects"].as_array_mut().unwrap().push(json!({
        "name": "bridge",
        "class": "prop",
        "size": [1, 1, 1],
        "on": "base",
        "front_of": "west_tower",
        "align": {"x": "main_tower"},
        "look": "slate"
    }));

    let store = SceneStore::create(&scene_path, initial, &NoopHook).unwrap();
    let opts = MutateOptions::default();

    // Case A: Two things apart (`west_tower` and `main_tower`), with `bridge` referring to both.
    let bytes_before_a = fs::read(&scene_path).unwrap();
    store.swap("west_tower", "main_tower", &opts, &NoopHook).unwrap();
    let (_, after_a) = store.load().unwrap();
    assert!(find_dangling_references(&after_a).is_empty());
    assert_eq!(find_obj(&after_a, "west_tower")["right_of"], json!("hall"));
    assert!(find_obj(&after_a, "main_tower").get("right_of").is_none());
    assert_eq!(find_obj(&after_a, "hall")["right_of"], json!("main_tower"));
    assert_eq!(find_obj(&after_a, "gate")["right_of"], json!("west_tower"));
    assert_eq!(find_obj(&after_a, "bridge")["front_of"], json!("main_tower"));
    assert_eq!(find_obj(&after_a, "bridge")["align"]["x"], json!("west_tower"));

    // Doing swap a second time gives the EXACT text of the beginning!
    store.swap("west_tower", "main_tower", &opts, &NoopHook).unwrap();
    assert_eq!(fs::read(&scene_path).unwrap(), bytes_before_a);

    // Case B: One standing directly BESIDE the other (`west_tower` and `hall`, where `hall.right_of = west_tower`)!
    let bytes_before_b = fs::read(&scene_path).unwrap();
    store.swap("west_tower", "hall", &opts, &NoopHook).unwrap();
    let (_, after_b) = store.load().unwrap();
    assert!(
        find_dangling_references(&after_b).is_empty(),
        "no self-reference or dangling reference allowed after adjacent swap"
    );
    // `hall` takes west_tower's spot (no right_of), `west_tower` now stands right_of `hall`,
    // `main_tower` now stands right_of `west_tower`, `lawn` (was front_of hall) now front_of `west_tower`!
    assert!(find_obj(&after_b, "hall").get("right_of").is_none());
    assert_eq!(find_obj(&after_b, "west_tower")["right_of"], json!("hall"));
    assert_eq!(find_obj(&after_b, "main_tower")["right_of"], json!("west_tower"));
    assert_eq!(find_obj(&after_b, "lawn")["front_of"], json!("west_tower"));
    assert_eq!(find_obj(&after_b, "bridge")["front_of"], json!("hall"));

    // Doing adjacent swap a second time gives the EXACT text of the beginning!
    store.swap("west_tower", "hall", &opts, &NoopHook).unwrap();
    assert_eq!(fs::read(&scene_path).unwrap(), bytes_before_b);

    // Case C: One standing ON the other (`table` and `base`, where `base.on = table`)!
    let bytes_before_c = fs::read(&scene_path).unwrap();
    store.swap("table", "base", &opts, &NoopHook).unwrap();
    let (_, after_c) = store.load().unwrap();
    assert!(find_dangling_references(&after_c).is_empty());
    assert_eq!(find_obj(&after_c, "table")["on"], json!("base"));
    assert_eq!(find_obj(&after_c, "base")["at"], json!([0, 0, -0.1]));
    assert_eq!(find_obj(&after_c, "west_tower")["on"], json!("table"));
    store.swap("table", "base", &opts, &NoopHook).unwrap();
    assert_eq!(fs::read(&scene_path).unwrap(), bytes_before_c);

    // Swapping an object with itself is a noop.
    let noop = store.swap("hall", "hall", &opts, &NoopHook).unwrap();
    assert!(noop.noop);
}

// ---------------------------------------------------------------------------
// 4. RENAME: scene, variants, locks, seed preservation, shader listing & confirmation
// ---------------------------------------------------------------------------

#[test]
fn rename_updates_scene_variants_locks_writes_seed_and_guards_shaders() {
    let dir = TempDir::new().unwrap();
    let scene_path = dir.path().join("scene.json");
    let shaders_dir = dir.path().join("shaders");
    fs::create_dir_all(&shaders_dir).unwrap();

    // Write a shader file referencing OBJECT_LAWN (and a lookalike OBJECT_LAWN_TRIM that must NOT match).
    let shader_path = shaders_dir.join("turf.slang");
    fs::write(
        &shader_path,
        "// turf shader\nimport names;\nstatic const uint ID = OBJECT_LAWN;\nstatic const uint OTHER = OBJECT_LAWN_TRIM;\n",
    )
    .unwrap();

    // Add inline pieces table without a `seed` column on `lawn` to test table seed materialization too.
    let mut initial = castle_scene();
    initial["objects"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|o| o["name"] == "lawn")
        .unwrap()
        .as_object_mut()
        .unwrap()
        .insert(
            "build".to_string(),
            json!({
                "kind": "pieces",
                "table": {
                    "id": {"u32": [10, 20]},
                    "rest_place": {"vec3": [[0, 0, 0], [1, 0, 0]]},
                    "full_size": {"vec3": [[0.5, 0.5, 0.05], [0.5, 0.5, 0.05]]}
                }
            }),
        );
    // Also add `lawn` to a shot camera wish.
    initial["shots"][0]["camera"]["want"]["lawn"] = json!({"height": 10});

    let store = SceneStore::create(&scene_path, initial, &NoopHook).unwrap();
    let opts = MutateOptions::default();

    // Create a variant referencing `lawn` both as path root and as a reference value.
    store
        .variant_new(
            "green_lawn",
            &[
                ("lawn.look", json!("emerald_turf")),
                ("wall_front.size", json!(["lawn+0.6", 0.15, 0.3])),
                ("model_shot.camera.want.lawn.height", json!(14)),
            ],
        )
        .unwrap();

    // Create a single-key lock on `lawn.size` (allowed during rename, must migrate to `meadow.size`).
    store
        .lock("lawn.size", "keep lawn dimensions", &opts)
        .unwrap();

    // 1. Without confirmation, rename refuses with `scene.shader_uses_name` and lists `shaders/turf.slang`!
    let tree_before = snapshot_tree(dir.path());
    let err = store
        .rename("lawn", "meadow", &RenameOptions::default(), &NoopHook)
        .unwrap_err();
    assert_eq!(err.code, "scene.shader_uses_name");
    assert_eq!(err.exit_code, ExitCode::RefusedByCheck);
    assert!(
        err.message.contains("shaders/turf.slang") && err.message.contains("OBJECT_LAWN"),
        "error must list shader file and identifier: {}",
        err.message
    );
    assert_eq!(snapshot_tree(dir.path()), tree_before);

    // 2. Dry run WITH confirmation succeeds without touching disk and reports shader/variant/lock updates.
    let dry = store
        .rename(
            "lawn",
            "meadow",
            &RenameOptions {
                mutate: MutateOptions {
                    dry_run: true,
                    expect_rev: Some(1),
                },
                confirm_shaders: true,
            },
            &NoopHook,
        )
        .unwrap();
    assert!(dry.mutation.dry_run);
    assert_eq!(dry.shader_files.len(), 1);
    assert_eq!(dry.shader_files[0].file, "shaders/turf.slang");
    assert_eq!(dry.shader_files[0].lines, vec![3]);
    assert_eq!(dry.updated_variants, vec!["green_lawn"]);
    assert_eq!(dry.updated_locks, vec!["meadow.size"]);
    assert_eq!(dry.written_seed, Some(object_id_for_name("lawn")));
    assert_eq!(snapshot_tree(dir.path()), tree_before);

    // 3. Real rename WITH confirmation updates scene, variants, locks, and writes down the old seed!
    let res = store
        .rename(
            "lawn",
            "meadow",
            &RenameOptions {
                mutate: MutateOptions::default(),
                confirm_shaders: true,
            },
            &NoopHook,
        )
        .unwrap();
    assert_eq!(res.mutation.rev, 2);
    let expected_old_id = object_id_for_name("lawn");
    assert_eq!(res.written_seed, Some(expected_old_id));

    let (_, scene) = store.load().unwrap();
    assert!(find_dangling_references(&scene).is_empty());

    // Verify ZERO references to `"lawn"` remain anywhere in the scene (ignoring its `"class":"lawn"` size class).
    assert!(rendom_store::find_dependents(&scene, "lawn").is_empty());
    assert!(!rendom_store::known_names(&scene).contains(&"lawn".to_string()));
    let scene_text = serde_json::to_string(&scene).unwrap();
    let without_class = scene_text.replace("\"class\":\"lawn\"", "");
    assert!(
        !without_class.contains("\"lawn\"") && !without_class.contains("lawn+"),
        "old name 'lawn' still left in scene: {scene_text}"
    );

    // The seeds stand in the table, and nowhere else: a scene reader knows no "seed" at an object.
    let meadow = find_obj(&scene, "meadow");
    assert_eq!(meadow.get("seed"), None);
    let table = meadow["build"]["table"].clone();
    assert_eq!(
        meadow["build"]["table"]["seed"]["u32"],
        json!([
            default_element_seed(expected_old_id, 10),
            default_element_seed(expected_old_id, 20),
        ])
    );

    // Verify all references updated: wall_front/back/left/right, group `model`, shot `model_shot`.
    assert_eq!(find_obj(&scene, "wall_front")["front_of"], json!("meadow"));
    assert_eq!(find_obj(&scene, "wall_front")["size"], json!(["meadow+0.3", 0.15, 0.3]));
    assert_eq!(find_obj(&scene, "wall_back")["behind"], json!("meadow"));
    assert_eq!(find_obj(&scene, "wall_left")["left_of"], json!("meadow"));
    assert_eq!(find_obj(&scene, "wall_left")["size"], json!([0.15, "meadow", 0.3]));
    assert_eq!(find_obj(&scene, "wall_right")["right_of"], json!("meadow"));
    assert!(
        find_group(&scene, "model")["members"]
            .as_array()
            .unwrap()
            .contains(&json!("meadow"))
    );
    assert!(scene["shots"][0]["camera"]["want"].get("meadow").is_some());
    assert!(scene["shots"][0]["camera"]["want"].get("lawn").is_none());

    // Verify variant differs updated with zero references to `lawn` left!
    let variant = store.variant_get("green_lawn").unwrap();
    let differs_text = serde_json::to_string(&variant.differs).unwrap();
    assert!(
        !differs_text.contains("lawn"),
        "old name 'lawn' left in variant differs: {differs_text}"
    );
    assert_eq!(variant.differs[0].what, "meadow.look");
    assert_eq!(variant.differs[1].to, json!(["meadow+0.6", 0.15, 0.3]));
    assert_eq!(variant.differs[2].what, "model_shot.camera.want.meadow.height");

    // Verify locks updated with zero references to `lawn` left!
    let locks = store.locks().unwrap();
    assert_eq!(locks.len(), 1);
    assert_eq!(locks[0].target, "meadow.size");
    assert_eq!(locks[0].entity, "meadow");
    assert_eq!(locks[0].why, "keep lawn dimensions");

    // Renaming `meadow` a second time preserves the ORIGINAL `lawn` seed!
    let res2 = store
        .rename("meadow", "garden", &RenameOptions::default(), &NoopHook)
        .unwrap();
    assert_eq!(res2.written_seed, None); // already had seed
    let (_, scene2) = store.load().unwrap();
    assert_eq!(find_obj(&scene2, "garden")["build"]["table"], table);
}

// ---------------------------------------------------------------------------
// 5. LOCK & UNLOCK: direct change, downstream move from hook, undo, dry run
// ---------------------------------------------------------------------------

#[test]
fn lock_refuses_direct_downstream_move_and_undo_in_both_real_and_dry_run() {
    let dir = TempDir::new().unwrap();
    let store = SceneStore::create(dir.path().join("castle.json"), castle_scene(), &NoopHook).unwrap();
    let hook = dependency_hook();
    let opts = MutateOptions::default();
    let dry = MutateOptions {
        dry_run: true,
        expect_rev: None,
    };

    // Make one edit to `main_tower` first (rev 2) so undo to rev 1 would change `main_tower`.
    store
        .set(&[("main_tower.look", json!("basalt"))], &opts, &hook)
        .unwrap();
    assert_eq!(store.rev().unwrap(), 2);

    // Lock `main_tower` with a reason (idempotent the second time).
    let reason = "owner approved the main tower";
    let l1 = store.lock("main_tower", reason, &opts).unwrap();
    assert!(!l1.noop);
    let l2 = store.lock("main_tower", reason, &opts).unwrap();
    assert!(l2.noop);

    // A. Direct change refused (both real and dry run), carrying the reason.
    for opt in [&opts, &dry] {
        let err = store
            .set(&[("main_tower.look", json!("marble"))], opt, &hook)
            .unwrap_err();
        assert_eq!(err.code, "scene.locked");
        assert!(err.message.contains(reason), "missing reason: {}", err.message);

        let err_ren = store
            .rename(
                "main_tower",
                "big_tower",
                &RenameOptions {
                    mutate: opt.clone(),
                    confirm_shaders: false,
                },
                &hook,
            )
            .unwrap_err();
        assert_eq!(err_ren.code, "scene.locked");
        assert!(err_ren.message.contains(reason));
    }

    // B. Change below it (`base` moves up) that causes hook to move `main_tower` -> refused!
    for opt in [&opts, &dry] {
        let err = store
            .move_by("base", [0.0, 0.0, 1.0], opt, &hook)
            .unwrap_err();
        assert_eq!(err.code, "scene.locked");
        assert!(err.message.contains(reason), "missing reason: {}", err.message);
        assert!(err.message.contains("main_tower"));
    }

    // C. Undo to rev 1 (which would revert `main_tower.look` from basalt to slate) -> refused!
    for opt in [&opts, &dry] {
        let err = store.undo(Some(1), opt, &hook).unwrap_err();
        assert_eq!(err.code, "scene.locked");
        assert!(err.message.contains(reason), "missing reason: {}", err.message);
    }

    // D. Unrelated change (`person.look`) succeeds while `main_tower` is locked,
    //    and undoing THAT unrelated change (back to rev 2) ALSO succeeds!
    store
        .set(&[("person.look", json!("wool_coat"))], &opts, &hook)
        .unwrap();
    assert_eq!(store.rev().unwrap(), 3);
    let undo_ok = store.undo(Some(2), &opts, &hook).unwrap();
    assert_eq!(undo_ok.rev, 4);

    // E. Lock a single key (`person.screen.x`) and a shot (`model_shot`).
    store.lock("person.screen.x", "framing locked", &opts).unwrap();
    store.lock("model_shot", "shot approved", &opts).unwrap();

    // Changing person.screen.x refused, but changing person.look succeeds!
    let err_key = store
        .set(&[("person.screen.x", json!(60))], &opts, &hook)
        .unwrap_err();
    assert_eq!(err_key.code, "scene.locked");
    assert!(err_key.message.contains("framing locked"));
    store.set(&[("person.look", json!("linen"))], &opts, &hook).unwrap();

    // Changing shot refused!
    let err_shot = store
        .set(&[("model_shot.camera.vfov", json!(45))], &opts, &hook)
        .unwrap_err();
    assert_eq!(err_shot.code, "scene.locked");
    assert!(err_shot.message.contains("shot approved"));

    // Unlocking `main_tower` still refuses moving `base` because `person` (`front_of: base`) has
    // `person.screen.x` locked!
    let u1 = store.unlock("main_tower", &opts).unwrap();
    assert!(!u1.noop);
    let u2 = store.unlock("main_tower", &opts).unwrap();
    assert!(u2.noop);
    let err_person_lock = store
        .move_by("base", [0.0, 0.0, 1.0], &opts, &hook)
        .unwrap_err();
    assert_eq!(err_person_lock.code, "scene.locked");
    assert!(err_person_lock.message.contains("framing locked"));

    // Once `person.screen.x` is unlocked too, moving `base` succeeds!
    store.unlock("person.screen.x", &opts).unwrap();
    store.move_by("base", [0.0, 0.0, 1.0], &opts, &hook).unwrap();
}

// ---------------------------------------------------------------------------
// 6. APPLY: 50 changes in one revision; mistake on line 37 writes nothing & names line 37;
//    hook runs ONCE at the end
// ---------------------------------------------------------------------------

#[test]
fn apply_50_changes_is_one_revision_and_mistake_at_line_37_writes_nothing() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let dir = TempDir::new().unwrap();
    let store = SceneStore::create(dir.path().join("castle.json"), castle_scene(), &NoopHook).unwrap();

    // Build a 50-line batch file (all valid): adds 20 props, sets 20 looks, moves 10 of them.
    let mut lines = Vec::new();
    for i in 1..=20 {
        lines.push(format!(
            "add {{\"name\": \"prop_{i}\", \"class\": \"prop\", \"size\": [0.5, 0.5, 0.5], \"on\": \"table\", \"at\": [{i}, 0]}}"
        ));
    }
    for i in 1..=20 {
        lines.push(format!("set prop_{i}.look granite"));
    }
    for i in 1..=10 {
        lines.push(format!("move prop_{i} --by 0.5 0 0.25"));
    }
    assert_eq!(lines.len(), 50);

    // Count how many times the pre-write check hook is invoked!
    let hook_calls = AtomicUsize::new(0);
    let counting_hook = FnHook::new(|_b, _a, _c| {
        hook_calls.fetch_add(1, Ordering::SeqCst);
        HookOutcome::default()
    });

    let batch_file = dir.path().join("good_50.txt");
    fs::write(&batch_file, lines.join("\n")).unwrap();
    let res = store
        .apply_file(&batch_file, &MutateOptions::default(), &counting_hook)
        .unwrap();
    assert_eq!(res.rev, 2, "50 changes must commit as exactly ONE revision");
    assert_eq!(res.previous_rev, 1);
    assert_eq!(
        hook_calls.load(Ordering::SeqCst),
        1,
        "pre-write check hook must run exactly ONCE at the end"
    );

    let (_, scene) = store.load().unwrap();
    assert!(find_dangling_references(&scene).is_empty());
    assert_eq!(find_obj(&scene, "prop_10")["look"], json!("granite"));
    assert_eq!(find_obj(&scene, "prop_10")["at"][0].as_f64().unwrap(), 10.5);
    assert_eq!(find_obj(&scene, "prop_10")["lift"].as_f64().unwrap(), 0.25);

    // Now write a 50-line file with a mistake specifically on line 37!
    let mut bad_lines = Vec::new();
    for i in 1..=50 {
        if i == 37 {
            bad_lines.push("move nonexistent_thing --by 1 0 0".to_string());
        } else {
            bad_lines.push(format!("set prop_1.step {i}"));
        }
    }
    let bad_file = dir.path().join("bad_line_37.txt");
    fs::write(&bad_file, bad_lines.join("\n")).unwrap();

    let tree_before = snapshot_tree(dir.path());
    hook_calls.store(0, Ordering::SeqCst);
    let err = store
        .apply_file(&bad_file, &MutateOptions::default(), &counting_hook)
        .unwrap_err();
    assert!(
        err.message.contains("line 37"),
        "error must name line 37: {}",
        err.message
    );
    assert_eq!(err.details.as_ref().unwrap()["line"], json!(37));
    assert_eq!(
        hook_calls.load(Ordering::SeqCst),
        0,
        "hook must not run when line 37 fails"
    );
    assert_eq!(
        snapshot_tree(dir.path()),
        tree_before,
        "nothing may be written when line 37 fails"
    );
    assert_eq!(store.rev().unwrap(), 2);
}

// ---------------------------------------------------------------------------
// 7. DOTS IN NAMES & `set <name>.name`
// ---------------------------------------------------------------------------

#[test]
fn dots_in_names_refused_and_set_name_points_to_rename() {
    let dir = TempDir::new().unwrap();
    let opts = MutateOptions::default();

    // Create with dotted object name refused.
    let mut bad_obj_scene = castle_scene();
    bad_obj_scene["objects"]
        .as_array_mut()
        .unwrap()
        .push(json!({"name": "tower.wall", "class": "wall", "size": [1, 1, 1], "on": "base"}));
    let err = SceneStore::create(dir.path().join("bad1.json"), bad_obj_scene, &NoopHook).unwrap_err();
    assert_eq!(err.code, "scene.invalid_name");
    assert!(err.next.contains("tower_wall"), "next should suggest underscore: {}", err.next);

    // Create with dotted group name refused.
    let mut bad_grp_scene = castle_scene();
    bad_grp_scene["groups"]
        .as_array_mut()
        .unwrap()
        .push(json!({"name": "castle.east", "members": ["hall"]}));
    let err = SceneStore::create(dir.path().join("bad2.json"), bad_grp_scene, &NoopHook).unwrap_err();
    assert_eq!(err.code, "scene.invalid_name");
    assert!(err.next.contains("castle_east"));

    let store = SceneStore::create(dir.path().join("castle.json"), castle_scene(), &NoopHook).unwrap();

    // Adding an object or group with a dot is refused.
    let err_add_obj = store
        .add(
            json!({"name": "tower.wall", "class": "wall", "size": [1, 1, 1], "on": "base"}),
            &opts,
            &NoopHook,
        )
        .unwrap_err();
    assert_eq!(err_add_obj.code, "scene.invalid_name");

    let err_add_grp = store
        .add_to(
            "groups",
            json!({"name": "wing.north", "members": ["hall"]}),
            &opts,
            &NoopHook,
        )
        .unwrap_err();
    assert_eq!(err_add_grp.code, "scene.invalid_name");

    // Copy and rename with dots are refused.
    let err_copy = store
        .copy("west_tower", "tower.two", &[], &opts, &NoopHook)
        .unwrap_err();
    assert_eq!(err_copy.code, "scene.invalid_name");

    let err_rename = store
        .rename("west_tower", "tower.west", &RenameOptions::default(), &NoopHook)
        .unwrap_err();
    assert_eq!(err_rename.code, "scene.invalid_name");

    // `set <name>.name` refuses with `scene.use_rename` pointing to `rename`!
    let err_set_name = store
        .set(&[("west_tower.name", json!("north_tower"))], &opts, &NoopHook)
        .unwrap_err();
    assert_eq!(err_set_name.code, "scene.use_rename");
    assert!(
        err_set_name.next.contains("rename west_tower north_tower"),
        "next must point to rename: {}",
        err_set_name.next
    );

    // Top-level film `name` (not an entity `<name>.name`) can still be set normally.
    store
        .set(&[("name", json!("castle_v2"))], &opts, &NoopHook)
        .unwrap();
    assert_eq!(store.load().unwrap().1["name"], json!("castle_v2"));
}

// ---------------------------------------------------------------------------
// 8. 200 RANDOM CHAINS: readable, zero dangling references, exact step-by-step undo
// ---------------------------------------------------------------------------

struct Rng64(u64);

impl Rng64 {
    fn next_u64(&mut self) -> u64 {
        // SplitMix64 (Steele et al. 2014, public domain) for deterministic test sequences.
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn range(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
}

#[test]
fn two_hundred_random_chains_stay_valid_with_no_dangling_refs_and_exact_undo() {
    let mut rng = Rng64(0x5EED_CAFE_2026_1224);
    let hook = dependency_hook();
    let opts = MutateOptions::default();

    let mut total_committed_ops = 0usize;

    for chain_idx in 0..200usize {
        let dir = TempDir::new().unwrap();
        let scene_path = dir.path().join("castle.json");
        let store = SceneStore::create(&scene_path, castle_scene(), &NoopHook).unwrap();

        let mut snapshots: Vec<(u64, Vec<u8>)> = vec![(1, fs::read(&scene_path).unwrap())];
        let mut counter = 0usize;
        let steps = 4 + rng.range(3); // 4..=6 commands per chain across 200 chains

        for _ in 0..steps {
            counter += 1;
            let (_, cur) = store.load().unwrap();
            let obj_names: Vec<String> = cur["objects"]
                .as_array()
                .unwrap()
                .iter()
                .map(|o| o["name"].as_str().unwrap().to_string())
                .collect();
            let grp_names: Vec<String> = cur["groups"]
                .as_array()
                .unwrap()
                .iter()
                .map(|g| g["name"].as_str().unwrap().to_string())
                .collect();

            let prev_rev = store.rev().unwrap();
            let action = rng.range(8);
            match action {
                0 => {
                    // copy single object
                    let src = &obj_names[rng.range(obj_names.len())];
                    let target = &obj_names[rng.range(obj_names.len())];
                    let new_name = format!("cp_{chain_idx}_{counter}");
                    let _ = store.copy(
                        src,
                        &new_name,
                        &[("right_of", json!(target)), ("gap", json!(1.5))],
                        &opts,
                        &hook,
                    );
                }
                1 => {
                    // copy group (only small groups to keep chain fast)
                    let small_grps: Vec<&String> = grp_names
                        .iter()
                        .filter(|g| {
                            find_group(&cur, g)["members"].as_array().map(Vec::len).unwrap_or(99) <= 5
                        })
                        .collect();
                    if !small_grps.is_empty() {
                        let src = small_grps[rng.range(small_grps.len())];
                        let new_name = format!("g_{counter}");
                        let _ = store.copy(
                            src,
                            &new_name,
                            &[("right_of", json!(src)), ("gap", json!(2))],
                            &opts,
                            &hook,
                        );
                    }
                }
                2 => {
                    // move object along one axis
                    let name = &obj_names[rng.range(obj_names.len())];
                    let delta = match rng.range(4) {
                        0 => [1.5, 0.0, 0.0],
                        1 => [-0.5, 0.0, 0.0],
                        2 => [0.0, 1.5, 0.0],
                        _ => [0.0, 0.0, 0.5],
                    };
                    let _ = store.move_by(name, delta, &opts, &hook);
                }
                3 => {
                    // swap two distinct objects
                    let a = &obj_names[rng.range(obj_names.len())];
                    let b = &obj_names[rng.range(obj_names.len())];
                    let _ = store.swap(a, b, &opts, &hook);
                }
                4 => {
                    // rename object or group
                    let pick_group = !grp_names.is_empty() && rng.range(4) == 0;
                    let old = if pick_group {
                        &grp_names[rng.range(grp_names.len())]
                    } else {
                        &obj_names[rng.range(obj_names.len())]
                    };
                    let new_name = format!("rn_{chain_idx}_{counter}");
                    let _ = store.rename(old, &new_name, &RenameOptions::default(), &hook);
                }
                5 => {
                    // lock or unlock an object
                    let name = &obj_names[rng.range(obj_names.len())];
                    if rng.range(2) == 0 {
                        let _ = store.lock(name, "chain lock", &opts);
                    } else {
                        let _ = store.unlock(name, &opts);
                    }
                }
                6 => {
                    // apply a small 3-line batch
                    let a = &obj_names[rng.range(obj_names.len())];
                    let b = &obj_names[rng.range(obj_names.len())];
                    let new_name = format!("ap_{chain_idx}_{counter}");
                    let batch = format!(
                        "set {a}.look sandstone\ncopy {b} {new_name} --set on=table at=[2, 2]\nmove {new_name} --by 0.5 0 0.5\n"
                    );
                    let _ = store.apply_text(&batch, &opts, &hook);
                }
                _ => {
                    // set look or rm an unreferenced object
                    let name = &obj_names[rng.range(obj_names.len())];
                    if rng.range(2) == 0 {
                        let _ = store.set(&[(&format!("{name}.look"), json!("limestone"))], &opts, &hook);
                    } else {
                        let _ = store.rm(name, &opts, &hook);
                    }
                }
            }

            // Invariant 1 & 2 after EVERY step: readable JSON and ZERO dangling references!
            let (new_rev, after) = store.load().unwrap();
            let dangling = find_dangling_references(&after);
            assert!(
                dangling.is_empty(),
                "chain {chain_idx} step {counter} produced dangling refs: {dangling:?}"
            );
            if new_rev > prev_rev {
                total_committed_ops += 1;
                snapshots.push((new_rev, fs::read(&scene_path).unwrap()));
            }
        }

        // Clear any locks set during the chain so we can verify exact step-by-step undo.
        for lock in store.locks().unwrap() {
            store.unlock(&lock.target, &opts).unwrap();
        }

        // Invariant 3: undo restores EVERY committed step byte-for-byte back to rev 1!
        for (target_rev, expected_bytes) in snapshots.iter().rev().skip(1) {
            let undo_res = store.undo(Some(*target_rev), &opts, &NoopHook).unwrap();
            assert!(!undo_res.noop);
            let actual_bytes = fs::read(&scene_path).unwrap();
            assert_eq!(
                &actual_bytes, expected_bytes,
                "chain {chain_idx}: undo to rev {target_rev} did not restore exact bytes"
            );
            let (_, restored) = store.load().unwrap();
            assert!(find_dangling_references(&restored).is_empty());
        }
    }

    assert!(
        total_committed_ops >= 400,
        "expected substantial mutations across 200 chains, got {total_committed_ops}"
    );
}

// ---------------------------------------------------------------------------
// 9. CARELESS USER / EDGE-CASE BREAKING TESTS
// ---------------------------------------------------------------------------

#[test]
fn careless_user_edge_cases_and_lock_bypasses_are_blocked() {
    let dir = TempDir::new().unwrap();
    let store = SceneStore::create(dir.path().join("castle.json"), castle_scene(), &NoopHook).unwrap();
    let hook = dependency_hook();
    let opts = MutateOptions::default();

    // 1. Group lock protects members too: locking `castle` blocks editing `hall` directly
    //    AND blocks moving `base` under `castle`!
    store.lock("castle", "whole castle frozen", &opts).unwrap();
    let e_member = store
        .set(&[("hall.look", json!("gold"))], &opts, &hook)
        .unwrap_err();
    assert_eq!(e_member.code, "scene.locked");
    assert!(e_member.message.contains("whole castle frozen"));

    let e_base = store
        .move_by("base", [0.0, 0.0, 0.5], &opts, &hook)
        .unwrap_err();
    assert_eq!(e_base.code, "scene.locked");
    assert!(e_base.message.contains("whole castle frozen"));

    // 2. Trying to bypass lock via `variant_keep` -> refused with lock reason, variant stays!
    store
        .variant_new("sneaky", &[("hall.look", json!("gold"))])
        .unwrap();
    let e_var = store.variant_keep("sneaky", &opts, &hook).unwrap_err();
    assert_eq!(e_var.code, "scene.locked");
    assert!(e_var.message.contains("whole castle frozen"));
    assert!(store.variant_get("sneaky").is_ok());

    // 3. Trying to bypass lock via `apply_text` -> refused with line number AND lock reason!
    let e_apply = store
        .apply_text("set person.look velvet\nset hall.look gold\n", &opts, &hook)
        .unwrap_err();
    assert_eq!(e_apply.code, "scene.locked");
    assert!(e_apply.message.contains("line 2"));
    assert!(e_apply.message.contains("whole castle frozen"));
    // Line 1 was NOT committed!
    assert_eq!(find_obj(&store.load().unwrap().1, "person")["look"], json!("dark_coat"));

    // 4. Empty lock reason refused.
    let e_why = store.lock("person", "   ", &opts).unwrap_err();
    assert_eq!(e_why.code, "scene.invalid_value");

    // 5. Move with NaN or Inf refused.
    let e_nan = store.move_by("table", [f64::NAN, 0.0, 0.0], &opts, &hook).unwrap_err();
    assert_eq!(e_nan.code, "scene.invalid_value");
    let e_inf = store.move_by("table", [0.0, f64::INFINITY, 0.0], &opts, &hook).unwrap_err();
    assert_eq!(e_inf.code, "scene.invalid_value");

    // 6. Object with BOTH X and Y side relations sharing one `gap`: moving only X refuses `place.held`
    //    so Y gap is never silently corrupted!
    store
        .add(
            json!({"name": "corner_post", "class": "prop", "size": [0.3, 0.3, 1.0], "on": "base", "right_of": "lawn", "front_of": "hall", "gap": 1}),
            &opts,
            &NoopHook,
        )
        .unwrap();
    let e_shared_gap = store
        .move_by("corner_post", [1.0, 0.0, 0.0], &opts, &NoopHook)
        .unwrap_err();
    assert_eq!(e_shared_gap.code, "place.held");
    assert!(e_shared_gap.message.contains("corner_post.gap"));

    // 7. Apply file with unterminated quote or unknown command reports exact line number.
    let e_quote = store
        .apply_text("# comment\n\nlock person --why \"unterminated\n", &opts, &NoopHook)
        .unwrap_err();
    assert_eq!(e_quote.code, "scene.apply_syntax");
    assert!(e_quote.message.contains("line 3"));

    // 8. `apply_text` trying `set hall.name foo` fails with `scene.use_rename` and line number.
    store.unlock("castle", &opts).unwrap();
    let e_apply_name = store
        .apply_text("set person.look linen\nset hall.name big_hall\n", &opts, &NoopHook)
        .unwrap_err();
    assert_eq!(e_apply_name.code, "scene.use_rename");
    assert!(e_apply_name.message.contains("line 2"));
    assert!(e_apply_name.next.contains("rename hall big_hall"));

    // 9. Removing an entity that has a single-key lock is refused by the lock!
    store
        .add(
            json!({"name": "statue", "class": "prop", "size": [0.5, 0.5, 1.5], "on": "table"}),
            &opts,
            &NoopHook,
        )
        .unwrap();
    store.lock("statue.size", "keep statue height", &opts).unwrap();
    let e_rm = store.rm("statue", &opts, &NoopHook).unwrap_err();
    assert_eq!(e_rm.code, "scene.locked");
    assert!(e_rm.message.contains("keep statue height"));

    // 10. Copy override attempting a self-reference is refused cleanly.
    let e_self = store
        .copy(
            "statue",
            "statue2",
            &[("right_of", json!("statue2"))],
            &opts,
            &NoopHook,
        )
        .unwrap_err();
    assert_eq!(e_self.code, "scene.invalid_value");
    assert!(e_self.message.contains("itself"));

    // 11. `variant_new` trying `set <name>.name` is also refused with `scene.use_rename`.
    let e_var_name = store
        .variant_new("bad_rename", &[("statue.name", json!("bust"))])
        .unwrap_err();
    assert_eq!(e_var_name.code, "scene.use_rename");

    // 12. Failed `apply_text` after `unlock` + `rename` leaves scene, locks, and variants untouched!
    store
        .variant_new("statue_look", &[("statue.look", json!("bronze"))])
        .unwrap();
    let tree_before_fail = snapshot_tree(dir.path());
    let e_rollback = store
        .apply_text(
            "unlock statue.size\nrename statue bust\nmove nonexistent --by 1 0 0\n",
            &opts,
            &NoopHook,
        )
        .unwrap_err();
    assert!(e_rollback.message.contains("line 3"));
    assert_eq!(
        snapshot_tree(dir.path()),
        tree_before_fail,
        "failed apply after unlock+rename must leave scene, locks, and variants untouched"
    );
    assert_eq!(store.locks().unwrap().len(), 1);
    assert_eq!(store.locks().unwrap()[0].target, "statue.size");
    assert_eq!(store.variant_get("statue_look").unwrap().differs[0].what, "statue.look");
}

/// `aside` is metres away from a place. It goes along when places are exchanged, and it is
/// forgotten in a direction that gets a new place.
#[test]
fn aside_belongs_to_the_place() {
    let dir = TempDir::new().unwrap();
    let mut scene = castle_scene();
    let objects = scene["objects"].as_array_mut().unwrap();
    let hall = objects.iter_mut().find(|o| o["name"] == "hall").unwrap();
    hall["aside"] = json!([2, 3]);
    let store = SceneStore::create(dir.path().join("scene.json"), scene, &NoopHook).unwrap();
    let opts = MutateOptions::default();

    let copy = |name: &str, more: &[(&str, serde_json::Value)]| {
        store.copy("hall", name, more, &opts, &NoopHook).unwrap();
        find_obj(&store.load().unwrap().1, name).get("aside").cloned()
    };
    assert_eq!(copy("one", &[("right_of", json!("gate"))]), Some(json!([0, 3])));
    assert_eq!(copy("two", &[("at", json!([1, 2]))]), None);
    let both = [("aside", json!([5, 0])), ("right_of", json!("gate"))];
    assert_eq!(copy("three", &both), Some(json!([5, 0])));

    store.swap("hall", "gate", &opts, &NoopHook).unwrap();
    let scene = store.load().unwrap().1;
    assert_eq!(find_obj(&scene, "gate")["aside"], json!([2, 3]));
    assert_eq!(find_obj(&scene, "hall").get("aside"), None);
}

#[test]
fn living_names_share_the_namespace_and_rename_only_changes_references() {
    let dir = TempDir::new().unwrap();
    let mut scene = castle_scene();
    scene["acts"] = json!([{"name":"stop","who":"person","do":"stand","at":"hall","from":0}]);
    scene["sounds"] = json!([{"name":"hum","files":["hall.wav"],"bus":"world","at":"hall","on":"hall.step"}]);
    scene["objects"][0]["build"] = json!({
        "kind":"solid","operators":[{"name":"fly","operator":"arrival",
        "set":{"land":"stop.ends+1s","literal":"stop","other":"stopped.ends"}}]
    });
    let store = SceneStore::create(dir.path().join("scene.json"), scene, &NoopHook).unwrap();
    let opts = MutateOptions::default();
    let (_, initial) = store.load().unwrap();
    let duplicate = rendom_store::SceneOp::Add {
        collection: "acts".into(),
        item: json!({"name":"hall","who":"person","from":0,"do":"stand"}),
    };
    let error = store.apply(&[duplicate], &opts, &NoopHook).unwrap_err();
    assert_eq!(error.code, "scene.duplicate_name");
    assert_eq!(store.load().unwrap().1, initial);
    store.rename("hall", "gallery", &RenameOptions::default(), &NoopHook).unwrap();
    let (_, renamed) = store.load().unwrap();
    assert_eq!(renamed["acts"], json!([{"name":"stop","who":"person","do":"stand","at":"gallery","from":0}]));
    assert_eq!(renamed["sounds"], json!([{"name":"hum","files":["hall.wav"],"bus":"world","at":"gallery","on":"gallery.step"}]));
    store.undo(Some(1), &opts, &NoopHook).unwrap();
    assert_eq!(store.load().unwrap().1, initial);

    let deps = rendom_store::find_dependents(&initial, "stop");
    assert!(deps.iter().any(|label| label.ends_with("/operators/0/set/land")), "{deps:?}");
    store.rename("stop", "wait", &RenameOptions::default(), &NoopHook).unwrap();
    let renamed = store.load().unwrap().1;
    assert_eq!(renamed["objects"][0]["build"]["operators"][0]["set"],
        json!({"land":"wait.ends+1s","literal":"stop","other":"stopped.ends"}));
    assert_eq!(renamed["sounds"], initial["sounds"]);
}
