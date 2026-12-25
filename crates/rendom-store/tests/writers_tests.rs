//! Several writers in one scene.

use rendom_store::{
    ChangeOp, CheckFailure, CheckSummary, FieldChange, FnHook, HookOutcome, MovedEntry,
    MutateOptions, NoopHook, OUTSIDE, SceneOp, SceneStore, StoreError, UNNAMED,
    find_dangling_references,
};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use tempfile::TempDir;

const OPTS: MutateOptions = MutateOptions {
    dry_run: false,
    expect_rev: None,
};
const DRY: MutateOptions = MutateOptions {
    dry_run: true,
    expect_rev: None,
};

fn scene() -> Value {
    json!({
        "seed": 1,
        "objects": [
            {"name": "base", "size": [15, 10, 2], "at": [0, 0, 0]},
            {"name": "hall", "size": [5, 2, 2], "on": "base", "look": "slate", "screen": {"x": 40}},
            {"name": "gate", "size": [2, 1, 2], "on": "base", "right_of": "hall", "gap": 1},
            {"name": "lamp", "size": [1, 1, 1], "at": [3, 3, 0], "look": "brass"}
        ],
        "groups": [{"name": "castle", "members": ["hall", "gate"]}],
        "shots": [{"name": "one", "from": 0}, {"name": "two", "from": 1}]
    })
}

fn film() -> (TempDir, SceneStore) {
    let dir = TempDir::new().unwrap();
    let store = SceneStore::create(dir.path().join("scene.json"), scene(), &NoopHook).unwrap();
    (dir, store)
}

fn set(store: &SceneStore, path: &str, value: Value) -> Result<u64, StoreError> {
    store.set(&[(path, value)], &OPTS, &NoopHook).map(|r| r.rev)
}

fn value(store: &SceneStore, name: &str, key: &str) -> Value {
    let scene = store.load().unwrap().1;
    let objects = scene["objects"].as_array().unwrap();
    objects.iter().find(|o| o["name"] == name).unwrap()[key].clone()
}

fn files(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut out = BTreeMap::new();
    for entry in fs::read_dir(dir).unwrap().flatten() {
        if entry.path().is_dir() {
            out.extend(files(&entry.path()));
        } else {
            out.insert(entry.path(), fs::read(entry.path()).unwrap());
        }
    }
    out
}

/// Refuses relations that lead nowhere, and says that everything on a moved thing moves.
fn layout() -> FnHook<impl Fn(&Value, &Value, &[FieldChange]) -> HookOutcome> {
    FnHook::new(|_: &Value, after: &Value, changed: &[FieldChange]| {
        let failures = find_dangling_references(after)
            .into_iter()
            .map(|d| CheckFailure {
                code: "scene.unknown_name".into(),
                message: format!("{}.{} points to {}", d.from, d.field, d.target),
                next: "choose another".into(),
            })
            .collect();
        let mut moved = Vec::new();
        for object in after["objects"].as_array().unwrap() {
            let on = object["on"].as_str().unwrap_or("-");
            if changed.iter().any(|c| c.what == format!("{on}.at")) {
                moved.push(MovedEntry {
                    name: object["name"].as_str().unwrap().into(),
                    changes: Map::new(),
                    because: format!("{on} moved"),
                });
            }
        }
        HookOutcome {
            check: CheckSummary::from_failures(failures),
            moved,
        }
    })
}

/// Starts this test program again as a writer. It goes on when the file `go` appears.
fn start(store: &SceneStore, name: &str, job: &str, base: u64) -> Child {
    Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "worker", "--nocapture"])
        .env("RENDOM_WRITER", name)
        .env("RENDOM_JOB", job)
        .env("RENDOM_BASE", base.to_string())
        .env("RENDOM_SCENE", store.path())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap()
}

fn go(store: &SceneStore) {
    fs::write(store.path().with_file_name("go"), "").unwrap();
}

fn answer(child: Child) -> String {
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    let line = text.lines().find_map(|l| l.split_once("ANSWER "));
    line.map(|(_, a)| a.to_string()).unwrap_or_default()
}

/// The other process; does nothing in a normal run.
#[test]
fn worker() {
    let Ok(name) = std::env::var("RENDOM_WRITER") else {
        return;
    };
    let path = PathBuf::from(std::env::var("RENDOM_SCENE").unwrap());
    let base = std::env::var("RENDOM_BASE").unwrap().parse().unwrap();
    let store = SceneStore::open(&path).by(&name).based_on(base);
    while !path.with_file_name("go").exists() {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    if std::env::var("RENDOM_JOB").unwrap() == "same" {
        match set(&store, "hall.look", json!(name)) {
            Ok(rev) => println!("ANSWER ok {rev}"),
            Err(e) => println!("ANSWER {}", serde_json::to_string(&e).unwrap()),
        }
        return;
    }
    for i in 0..50 {
        set(&store, &format!("hall.{name}_{i}"), json!(i)).unwrap();
    }
}

#[test]
fn eight_processes_with_fifty_changes_each_and_a_reader_that_follows() {
    let (_dir, store) = film();
    let base = set(&store, "seed", json!(2)).unwrap();
    let names: Vec<String> = (0..8).map(|i| format!("agent_{i}")).collect();
    let children: Vec<Child> = names
        .iter()
        .map(|n| start(&store, n, "many", base))
        .collect();
    go(&store);

    // A window follows while they write.
    let mut seen = Vec::new();
    let mut rev = base;
    let mut answers = 0;
    let start = std::time::Instant::now();
    while rev < base + 400 {
        assert!(
            start.elapsed().as_secs() < 60,
            "a writer has given up at revision {rev}"
        );
        let news = store.changes_since(rev).unwrap();
        assert_eq!(news.since, rev);
        rev = news.rev;
        answers += usize::from(!news.revisions.is_empty());
        seen.extend(news.revisions);
        std::thread::sleep(std::time::Duration::from_millis(3));
        assert!(store.load().unwrap().0 >= rev);
    }
    for child in children {
        assert!(child.wait_with_output().unwrap().status.success());
    }
    println!("the reader got the 400 revisions in {answers} answers");
    assert!(answers >= 3, "not while they were writing");

    // Complete, in order, and the same as when asked at once.
    assert!(seen.iter().map(|e| e.rev).eq(base + 1..=base + 400));
    assert_eq!(seen, store.changes_since(base).unwrap().revisions);

    // Each change has its own revision and its name, and all of them hold.
    let log = store.log().unwrap();
    assert_eq!(log.len() as u64, base + 400);
    let (rev, scene) = store.load().unwrap();
    assert_eq!(rev, base + 400);
    for name in &names {
        let theirs: Vec<_> = log.iter().filter(|e| e.by == *name).collect();
        assert_eq!(theirs.len(), 50);
        for (i, entry) in theirs.iter().enumerate() {
            assert_eq!(entry.base_rev, Some(base));
            assert_eq!(entry.changed.len(), 1);
            assert_eq!(entry.changed[0].what, format!("hall.{name}_{i}"));
            assert_eq!(entry.changed[0].to, Some(json!(i)));
            assert_eq!(scene["objects"][1][format!("{name}_{i}")], json!(i));
        }
    }
}

#[test]
fn the_same_field_from_the_same_base_in_two_processes() {
    for _ in 0..5 {
        let (_dir, store) = film();
        let a = start(&store, "anna", "same", 1);
        let b = start(&store, "bert", "same", 1);
        go(&store);
        let (a, b) = (answer(a), answer(b));
        let (first, second, refusal) = if a == "ok 2" {
            ("anna", "bert", b)
        } else {
            assert_eq!(b, "ok 2");
            ("bert", "anna", a)
        };
        let error: Value = serde_json::from_str(&refusal).unwrap();
        assert_eq!(error["code"], "scene.conflict");
        assert_eq!(
            error["details"]["conflicts"],
            json!([{
                "field": "hall.look", "base_value": "slate",
                "their_value": first, "their_name": first, "their_rev": 2, "your_value": second
            }])
        );
        assert_eq!(store.rev().unwrap(), 2);
        assert_eq!(value(&store, "hall", "look"), json!(first));
    }
}

#[test]
fn what_meets_and_what_does_not() {
    let (_dir, store) = film();
    let anna = store.by("anna").based_on(1);
    let bert = store.by("bert").based_on(1);
    set(&anna, "hall.screen.x", json!(50)).unwrap();

    // The neighbour field, and the same value again, hold.
    set(&bert, "hall.screen.y", json!(7)).unwrap();
    assert!(
        bert.set(&[("hall.screen.x", json!(50))], &OPTS, &NoopHook)
            .unwrap()
            .noop
    );

    // The thing around a changed field, and the thing itself.
    let error = set(&bert, "hall.screen", json!({"x": 41, "y": 7})).unwrap_err();
    assert_eq!(error.code, "scene.conflict");
    assert_eq!(
        error.details.unwrap()["conflicts"][0]["field"],
        "hall.screen.x"
    );
    let error = store.by("carl").based_on(1).rm("gate", &OPTS, &NoopHook);
    assert_eq!(error.unwrap_err().code, "scene.in_use");
    set(&anna, "lamp.look", json!("gold")).unwrap();
    let error = bert.rm("lamp", &OPTS, &NoopHook).unwrap_err();
    assert_eq!(error.code, "scene.conflict");
    assert!(
        error.message.contains("anna") && error.message.contains("gold"),
        "{error}"
    );
    // Moving starts from the present place, so a moved thing is a changed field too.
    anna.move_by("lamp", [1.0, 0.0, 0.0], &OPTS, &NoopHook)
        .unwrap();
    let error = bert
        .move_by("lamp", [1.0, 0.0, 0.0], &OPTS, &NoopHook)
        .unwrap_err();
    assert_eq!(error.code, "scene.conflict");

    // All conflicts of a batch at once, with the line of the first; nothing is written.
    let rev = store.rev().unwrap();
    let error = bert
        .apply_text(
            "set seed 9\nset lamp.look tin\nset hall.screen.x 3\n",
            &OPTS,
            &NoopHook,
        )
        .unwrap_err();
    let details = error.details.unwrap();
    assert_eq!(details["line"], 2);
    assert_eq!(details["conflicts"].as_array().unwrap().len(), 2);
    assert_eq!(store.rev().unwrap(), rev);

    // Two new things of one name, and two new orders.
    let tin = json!({"name": "vase", "look": "tin"});
    let clay = json!({"name": "vase", "look": "clay"});
    anna.add(tin, &OPTS, &NoopHook).unwrap();
    let error = bert.add(clay, &OPTS, &NoopHook).unwrap_err();
    assert_eq!(error.code, "scene.conflict");
    let details = error.details.unwrap();
    assert_eq!(details["conflicts"][0]["their_name"], "anna");
    assert_eq!(details["conflicts"][0]["your_value"]["look"], "clay");
    let shots = scene()["shots"].clone();
    let turned = json!([shots[1], shots[0]]);
    set(&anna, "shots", turned).unwrap();
    let three = json!([{"name": "zero", "from": 0}, shots[0], shots[1]]);
    let error = set(&bert, "shots", three).unwrap_err();
    assert_eq!(
        error.details.unwrap()["conflicts"][0]["field"],
        "shots.order"
    );

    // Without a base the last one wins, as before; the strict form refuses any change.
    set(&store.by("bert"), "lamp.look", json!("tin")).unwrap();
    let strict = MutateOptions {
        expect_rev: Some(1),
        ..OPTS
    };
    let error = store
        .set(&[("seed", json!(3))], &strict, &NoopHook)
        .unwrap_err();
    assert_eq!(error.code, "scene.rev_conflict");
    // A base that does not exist yet, and names that are none.
    assert_eq!(
        set(&store.based_on(99), "seed", json!(3)).unwrap_err().code,
        "scene.no_revision"
    );
    for name in ["", " ", OUTSIDE, "a\nb"] {
        assert_eq!(
            set(&store.by(name), "seed", json!(3)).unwrap_err().code,
            "scene.invalid_value"
        );
    }
}

#[test]
fn a_thing_removed_or_renamed_since_the_base() {
    let (dir, store) = film();
    let anna = store.by("anna");
    let bert = store.by("bert").based_on(1);
    anna.rename("hall", "great_hall", &Default::default(), &NoopHook)
        .unwrap();
    anna.apply_text("rename great_hall long_hall\n", &OPTS, &NoopHook)
        .unwrap();
    anna.rm("lamp", &OPTS, &NoopHook).unwrap();
    // Another thing under the old name is still another thing.
    anna.add(json!({"name": "lamp", "look": "brass"}), &OPTS, &NoopHook)
        .unwrap();

    let before = files(dir.path());
    let refused: Vec<StoreError> = vec![
        set(&bert, "hall.look", json!("gold")).unwrap_err(),
        bert.move_by("hall", [1.0, 0.0, 0.0], &OPTS, &NoopHook)
            .unwrap_err(),
        bert.scale("hall", 2.0, &OPTS, &NoopHook).unwrap_err(),
        bert.copy("hall", "hall_2", &[], &OPTS, &NoopHook)
            .unwrap_err(),
        bert.swap("gate", "hall", &OPTS, &NoopHook).unwrap_err(),
        bert.rename("hall", "keep", &Default::default(), &NoopHook)
            .unwrap_err(),
        bert.apply_text("rename hall keep\n", &OPTS, &NoopHook)
            .unwrap_err(),
        bert.hold("hall.look", "mine", &OPTS).unwrap_err(),
        bert.set(&[("hall.look", json!(1))], &DRY, &NoopHook)
            .unwrap_err(),
    ];
    for error in refused {
        assert_eq!(error.code, "scene.conflict", "{error}");
        let details = error.details.unwrap();
        assert_eq!(details["renamed_to"], "long_hall");
        assert_eq!(details["their_name"], "anna");
        assert!(error.message.contains("long_hall") && error.message.contains("anna"));
    }
    let error = set(&bert, "lamp.look", json!("tin")).unwrap_err();
    assert_eq!(error.code, "scene.conflict");
    assert!(
        error.message.contains("removed by anna in revision 4"),
        "{error}"
    );
    assert_eq!(files(dir.path()), before);

    // A thing that is back by undo is the same thing.
    let rev = store.rev().unwrap();
    anna.undo(Some(1), &OPTS, &NoopHook).unwrap();
    set(&bert, "hall.look", json!("gold")).unwrap();
    set(&bert, "lamp.look", json!("tin")).unwrap();
    // And who has thought on the long hall learns that it is called hall again.
    let error = set(&bert.based_on(rev), "long_hall.look", json!("tin")).unwrap_err();
    assert!(error.message.contains("'hall'"), "{error}");
}

#[test]
fn a_rename_and_a_change_of_a_field_both_hold() {
    let (_dir, store) = film();
    set(&store.by("anna"), "hall.look", json!("gold")).unwrap();
    let bert = store.by("bert").based_on(1);
    // In one batch: under its new name the thing still is the one anna has changed.
    let error = bert
        .apply_text("rename hall keep\nset keep.look tin\n", &OPTS, &NoopHook)
        .unwrap_err();
    assert_eq!(error.details.unwrap()["conflicts"][0]["field"], "hall.look");
    bert.rename("hall", "keep", &Default::default(), &NoopHook)
        .unwrap();
    assert_eq!(value(&store, "keep", "look"), json!("gold"));
    assert_eq!(value(&store, "gate", "right_of"), json!("keep"));
}

#[test]
fn right_alone_and_wrong_together() {
    let (dir, store) = film();
    let hook = layout();
    let bench = json!({"name": "bench", "on": "lamp"});
    let anna = store.by("anna").based_on(1);
    let bert = store.by("bert").based_on(1);
    // Alone each of them passes.
    assert!(anna.set(&[("gate.on", json!("lamp"))], &DRY, &hook).is_ok());
    assert!(
        bert.rename("lamp", "torch", &Default::default(), &hook)
            .is_ok()
    );

    let before = files(dir.path());
    let error = anna
        .set(&[("gate.on", json!("lamp"))], &OPTS, &hook)
        .unwrap_err();
    assert_eq!(error.code, "scene.unknown_name");
    let error = anna.add(bench, &OPTS, &hook).unwrap_err();
    assert!(error.message.contains("bench.on points to lamp"), "{error}");
    assert_eq!(files(dir.path()), before);
}

#[test]
fn what_is_held_cannot_be_changed_by_another_name() {
    let (dir, store) = film();
    let hook = layout();
    let anna = store.by("anna");
    let bert = store.by("bert");
    set(&bert, "hall.look", json!("gold")).unwrap();
    bert.variant_new("tin", &[("hall.look", json!("tin"))])
        .unwrap();
    // Set by hand and held in one step.
    anna.apply(
        &[
            SceneOp::Set {
                path: "hall.screen.x".into(),
                value: json!(55),
            },
            SceneOp::Hold {
                target: "hall".into(),
                why: "set by hand".into(),
            },
        ],
        &OPTS,
        &NoopHook,
    )
    .unwrap();
    assert_eq!(store.locks().unwrap()[0].held_by.as_deref(), Some("anna"));

    let before = files(dir.path());
    let undo = bert.undo_including(Some(1), &["anna"], &OPTS, &hook);
    let refused: Vec<(&str, StoreError)> = vec![
        ("set", set(&bert, "hall.look", json!("tin")).unwrap_err()),
        (
            "unnamed",
            set(&store, "hall.look", json!("tin")).unwrap_err(),
        ),
        (
            "base",
            set(&bert.based_on(1), "hall.new", json!("tin")).unwrap_err(),
        ),
        (
            "dry run",
            bert.set(&[("hall.look", json!(1))], &DRY, &hook)
                .unwrap_err(),
        ),
        ("undo", undo.unwrap_err()),
        (
            "variant",
            bert.variant_keep("tin", &OPTS, &hook).unwrap_err(),
        ),
        (
            "apply",
            bert.apply_text("set seed 3\nset hall.look tin", &OPTS, &hook)
                .unwrap_err(),
        ),
        ("release", bert.release("hall", &OPTS).unwrap_err()),
        (
            "unlock",
            bert.apply_text("unlock hall\nset hall.look tin", &OPTS, &hook)
                .unwrap_err(),
        ),
        ("lock over it", bert.lock("hall", "no", &OPTS).unwrap_err()),
        (
            "lock in it",
            bert.lock("hall.look", "no", &OPTS).unwrap_err(),
        ),
        (
            "lock around it",
            bert.lock("castle", "no", &OPTS).unwrap_err(),
        ),
        ("hold", bert.hold("hall.size", "me", &OPTS).unwrap_err()),
        (
            "rename",
            bert.rename("hall", "keep", &Default::default(), &hook)
                .unwrap_err(),
        ),
        ("swap", bert.swap("hall", "gate", &OPTS, &hook).unwrap_err()),
        (
            "group",
            bert.scale("castle", 2.0, &OPTS, &hook).unwrap_err(),
        ),
        (
            "relation",
            bert.move_by("base", [0.0, 0.0, 1.0], &OPTS, &hook)
                .unwrap_err(),
        ),
    ];
    for (way, error) in refused {
        assert_eq!(error.code, "scene.held", "{way}: {error}");
        assert_eq!(error.details.unwrap()["held_by"], "anna", "{way}");
        assert!(error.message.contains("anna"), "{way}");
    }
    assert_eq!(files(dir.path()), before);

    // The one it is held for goes on, and the rest of the scene is free.
    anna.set(&[("hall.look", json!("oak"))], &OPTS, &hook)
        .unwrap();
    anna.move_by("base", [0.0, 0.0, 1.0], &OPTS, &hook).unwrap();
    set(&bert, "gate.look", json!("oak")).unwrap();

    anna.release("hall", &OPTS).unwrap();
    assert!(store.locks().unwrap().is_empty());
    set(&bert, "hall.look", json!("tin")).unwrap();
}

#[test]
fn a_hold_on_one_field_follows_a_rename_and_its_undo() {
    let (_dir, store) = film();
    let anna = store.by("anna");
    let bert = store.by("bert");
    anna.apply_text("hold hall.look", &OPTS, &NoopHook).unwrap();
    bert.variant_new("tall", &[("hall.size", json!([5, 2, 9]))])
        .unwrap();
    bert.rename("hall", "keep", &Default::default(), &NoopHook)
        .unwrap();
    assert_eq!(
        set(&bert, "keep.look", json!("tin")).unwrap_err().code,
        "scene.held"
    );
    set(&bert, "keep.lift", json!(1)).unwrap();

    anna.undo_including(Some(1), &["bert"], &OPTS, &NoopHook)
        .unwrap();
    assert_eq!(store.locks().unwrap()[0].target, "hall.look");
    assert_eq!(
        store.variant_get("tall").unwrap().differs[0].what,
        "hall.size"
    );
    assert_eq!(
        set(&bert, "hall.look", json!("tin")).unwrap_err().code,
        "scene.held"
    );
    set(&bert, "hall.lift", json!(1)).unwrap();

    // A hold needs a name, and what is locked for all is not for one.
    let error = store.hold("gate", "me", &OPTS).unwrap_err();
    assert_eq!(
        (store.log().unwrap()[0].by.as_str(), error.code.as_str()),
        (UNNAMED, "scene.invalid_value")
    );
    bert.lock("gate", "approved", &OPTS).unwrap();
    assert_eq!(
        anna.hold("gate", "me", &OPTS).unwrap_err().code,
        "scene.locked"
    );
    assert_eq!(
        set(&bert, "gate.gap", json!(2)).unwrap_err().code,
        "scene.locked"
    );
}

#[test]
fn undo_does_not_take_back_the_work_of_others_silently() {
    let (_dir, store) = film();
    let anna = store.by("anna");
    let bert = store.by("bert");
    set(&anna, "hall.look", json!("gold")).unwrap();
    set(&bert, "lamp.look", json!("tin")).unwrap();

    for target in [None, Some(1)] {
        let error = anna.undo(target, &OPTS, &NoopHook).unwrap_err();
        assert_eq!(error.code, "scene.undo_others");
        assert_eq!(
            error.details.unwrap()["changes"],
            json!([{"field": "lamp.look", "by": "bert", "rev": 3}])
        );
    }
    assert_eq!(store.rev().unwrap(), 3);

    // His own he may; then hers is hers alone again, though his revisions lie in between.
    bert.undo(None, &OPTS, &NoopHook).unwrap();
    anna.undo(Some(1), &OPTS, &NoopHook).unwrap();
    assert_eq!(store.load().unwrap().1, scene());

    // On purpose, by name; a third one is still protected.
    set(&bert, "lamp.look", json!("tin")).unwrap();
    set(&store.by("carl"), "gate.gap", json!(4)).unwrap();
    let error = anna
        .undo_including(Some(1), &["bert"], &OPTS, &NoopHook)
        .unwrap_err();
    assert_eq!(error.details.unwrap()["names"], json!(["carl"]));
    anna.undo_including(Some(1), &["bert", "carl"], &OPTS, &NoopHook)
        .unwrap();
    assert_eq!(store.load().unwrap().1, scene());

    // Under a new name too: anna made the thing and renamed it, bert painted it.
    anna.add(json!({"name": "vase"}), &OPTS, &NoopHook).unwrap();
    let before = store.rev().unwrap() - 1;
    set(&bert, "vase.look", json!("blue")).unwrap();
    anna.rename("vase", "jug", &Default::default(), &NoopHook)
        .unwrap();
    let error = anna.undo(Some(before), &OPTS, &NoopHook).unwrap_err();
    assert_eq!(error.details.unwrap()["names"], json!(["bert"]));
}

#[test]
fn an_edit_by_hand_counts_as_a_writer() {
    let (dir, store) = film();
    let mut edited = scene();
    edited["objects"][1]["look"] = json!("moss");
    fs::write(store.path(), edited.to_string()).unwrap();

    // A dry run counts it and writes nothing.
    let anna = store.by("anna").based_on(1);
    let before = files(dir.path());
    let error = anna
        .set(&[("hall.look", json!("tin"))], &DRY, &NoopHook)
        .unwrap_err();
    assert_eq!(
        error.details.unwrap()["conflicts"][0]["their_name"],
        OUTSIDE
    );
    let dry = anna
        .set(&[("lamp.look", json!("tin"))], &DRY, &NoopHook)
        .unwrap();
    assert_eq!(dry.previous_rev, 2);
    assert_eq!(files(dir.path()), before);

    // A reader that follows gets it as a revision.
    let news = store.changes_since(1).unwrap();
    assert_eq!((news.rev, news.revisions.len()), (2, 1));
    assert_eq!(news.revisions[0].by, OUTSIDE);
    assert_eq!(news.revisions[0].changed[0].what, "hall.look");
    assert_eq!(store.load().unwrap(), (2, edited.clone()));
    let error = anna.undo(Some(1), &OPTS, &NoopHook).unwrap_err();
    assert_eq!(error.code, "scene.undo_others");
    assert_eq!(set(&anna, "lamp.look", json!("tin")).unwrap(), 3);

    // Only other spaces: no revision. No JSON: nothing is recorded and nothing overwritten.
    let same = serde_json::to_string(&store.load().unwrap().1).unwrap();
    fs::write(store.path(), &same).unwrap();
    assert_eq!(store.rev().unwrap(), 3);
    fs::write(store.path(), &same[..50]).unwrap();
    assert_eq!(store.rev().unwrap(), 3);
    assert_eq!(
        set(&anna, "seed", json!(5)).unwrap_err().code,
        "scene.invalid_json"
    );
    assert_eq!(fs::read_to_string(store.path()).unwrap(), same[..50]);
}

#[test]
fn a_scene_without_history_is_read_without_leaving_anything() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("scene.json");
    fs::write(&path, scene().to_string()).unwrap();
    let store = SceneStore::open(&path).by("anna");
    assert_eq!(store.load().unwrap(), (0, scene()));
    assert_eq!(store.rev().unwrap(), 0);
    store.set(&[("seed", json!(4))], &DRY, &NoopHook).unwrap();
    assert_eq!(files(dir.path()).len(), 1);

    // Revision 0 that was read is revision 1 of the history.
    let strict = MutateOptions {
        expect_rev: Some(0),
        ..OPTS
    };
    assert_eq!(
        store
            .set(&[("seed", json!(4))], &strict, &NoopHook)
            .unwrap()
            .rev,
        2
    );
    assert_eq!(
        set(&store.based_on(0), "hall.look", json!("tin")).unwrap(),
        3
    );
    assert_eq!(
        set(&store.based_on(0), "seed", json!(5)).unwrap_err().code,
        "scene.conflict"
    );
    assert_eq!(
        store
            .set(&[("seed", json!(6))], &strict, &NoopHook)
            .unwrap_err()
            .code,
        "scene.rev_conflict"
    );
}

#[test]
fn changes_since_gives_long_changes_from_the_snapshots() {
    let (_dir, store) = film();
    let long = json!(vec![1; 50_000]);
    set(&store.by("anna"), "hall.table", long.clone()).unwrap();
    store
        .by("bert")
        .rename("lamp", "torch", &Default::default(), &NoopHook)
        .unwrap();
    assert!(store.log().unwrap()[1].changed_in_snapshots);

    let all = store.changes_since(0).unwrap();
    let names: BTreeSet<&str> = all.revisions[0]
        .changed
        .iter()
        .map(|c| c.what.as_str())
        .collect();
    assert!(names.is_superset(&BTreeSet::from(["seed", "hall", "castle", "one"])));
    let table = &all.revisions[1].changed[0];
    assert_eq!(
        (table.op, table.what.as_str()),
        (ChangeOp::Added, "hall.table")
    );
    assert_eq!(table.to, Some(long));
    assert_eq!(all.revisions[2].by, "bert");
    assert_eq!(
        (
            &*all.revisions[2].renamed[0].from,
            &*all.revisions[2].renamed[0].to
        ),
        ("lamp", "torch")
    );

    assert!(store.changes_since(3).unwrap().revisions.is_empty());
    assert_eq!(
        store.changes_since(4).unwrap_err().code,
        "scene.no_revision"
    );

    // A line that cannot be read any more is said, not left out.
    let log = store.history_dir().join("log.jsonl");
    let text = fs::read_to_string(&log)
        .unwrap()
        .replacen("\"rev\":2", "\"rev\":", 1);
    fs::write(&log, text).unwrap();
    assert_eq!(store.changes_since(1).unwrap_err().code, "store.log_gap");
}

/// A process that dies after the scene has its new content and before the locks followed.
#[test]
fn a_hold_survives_a_crash_in_a_rename() {
    let (_dir, store) = film();
    let locks = store.history_dir().join("locks.json");
    store
        .by("anna")
        .hold("hall.look", "by hand", &OPTS)
        .unwrap();
    let old_locks = fs::read(&locks).unwrap();
    let old_log = fs::read(store.history_dir().join("log.jsonl")).unwrap();
    store
        .by("bert")
        .rename("hall", "keep", &Default::default(), &NoopHook)
        .unwrap();
    let mut pending = serde_json::to_value(&store.log().unwrap()[1]).unwrap();
    pending["locks"] = serde_json::to_value(store.locks().unwrap()).unwrap();

    fs::write(&locks, old_locks).unwrap();
    fs::write(store.history_dir().join("log.jsonl"), old_log).unwrap();
    fs::write(
        store.history_dir().join("pending.json"),
        pending.to_string(),
    )
    .unwrap();
    assert_eq!(store.rev().unwrap(), 2);
    let error = set(&store.by("bert"), "keep.look", json!("tin")).unwrap_err();
    assert_eq!(error.code, "scene.held");
}
