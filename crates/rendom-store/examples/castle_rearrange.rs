//! Example from the task test plan:
//! Takes the castle scene of `docs/AGENT_WORKFLOW.md`, section 3,
//! copies the group `castle`, swaps the two towers, renames one,
//! locks it, and tries to move what it stands on (`base`).

use rendom_store::{
    CheckSummary, FnHook, HookOutcome, MovedEntry, MutateOptions, NoopHook, RenameOptions,
    SceneStore, find_dangling_references,
};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// The exact castle opening shot from `docs/AGENT_WORKFLOW.md`, section 3.
fn workflow_section_3_castle() -> Value {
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

/// Lightweight dependency-tracking `SceneHook` (no solver crate needed):
/// whenever an object's placement or size changes, propagates downstream moves
/// across `on`, `left_of`, `right_of`, `front_of`, `behind`, and `align`.
fn dependency_move_hook()
-> FnHook<impl Fn(&Value, &Value, &[rendom_store::FieldChange]) -> HookOutcome> {
    FnHook::new(
        |_before: &Value, after: &Value, changed: &[rendom_store::FieldChange]| {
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
                    "at" | "on"
                        | "lift"
                        | "left_of"
                        | "right_of"
                        | "front_of"
                        | "behind"
                        | "gap"
                        | "align"
                        | "inside"
                        | "screen"
                        | "size"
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
        },
    )
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let scene_path = dir.path().join("castle.json");
    let store = SceneStore::create(&scene_path, workflow_section_3_castle(), &NoopHook)?;
    let hook = dependency_move_hook();
    let opts = MutateOptions::default();

    // 1. Copy group `castle` -> `castle2` placed 3 m right of `castle`.
    let copy_res = store.copy(
        "castle",
        "castle2",
        &[("right_of", json!("castle")), ("gap", json!(3))],
        &opts,
        &hook,
    )?;
    println!(
        "1. copy castle -> castle2: rev {}, {} changes",
        copy_res.rev,
        copy_res.changed.len()
    );

    // 2. Swap the two towers (`west_tower` and `main_tower`).
    let swap_res = store.swap("west_tower", "main_tower", &opts, &hook)?;
    println!(
        "2. swap west_tower <-> main_tower: rev {}, {} changes",
        swap_res.rev,
        swap_res.changed.len()
    );

    // 3. Rename `main_tower` -> `keep_tower`.
    let rename_res = store.rename("main_tower", "keep_tower", &RenameOptions::default(), &hook)?;
    println!(
        "3. rename main_tower -> keep_tower: rev {}, written_seed={:?}",
        rename_res.mutation.rev, rename_res.written_seed
    );

    // 4. Lock `keep_tower` with an approval reason.
    let lock_reason = "owner approved the keep tower placement";
    let lock_res = store.lock("keep_tower", lock_reason, &opts)?;
    println!(
        "4. lock keep_tower: noop={}, reason=\"{lock_reason}\"",
        lock_res.noop
    );

    // 5. Try to move what `keep_tower` stands on (`base`) up by 0.5 m -> MUST be refused!
    match store.move_by("base", [0.0, 0.0, 0.5], &opts, &hook) {
        Ok(res) => {
            eprintln!("UNEXPECTED SUCCESS moving base: rev {}", res.rev);
            std::process::exit(1);
        }
        Err(err) => {
            println!("5. move base refused as expected:");
            println!("   code:    {}", err.code);
            println!("   message: {}", err.message);
            println!("   next:    {}", err.next);
            assert_eq!(err.code, "scene.locked");
            assert!(
                err.message.contains(lock_reason),
                "refusal must carry the lock reason"
            );
        }
    }

    let (rev, final_scene) = store.load()?;
    let dangling = find_dangling_references(&final_scene);
    assert!(dangling.is_empty(), "dangling references: {dangling:?}");

    println!("\n--- Final scene text (rev {rev}) ---");
    println!("{}", serde_json::to_string_pretty(&final_scene)?);
    Ok(())
}
