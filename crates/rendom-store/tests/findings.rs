//! The four findings of the review about the store, 2, 3, 4 and 15. Only calls that the store
//! had at the time of the review are used, so this file also runs on the old code and fails there.

use rendom_store::{ExitCode, MutateOptions, NoopHook, SceneStore};
use serde_json::{Value, json};
use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};
use tempfile::TempDir;

fn small() -> Value {
    json!({"objects": [{"name": "a", "x": 1}], "shots": [{"name": "one"}, {"name": "two"}]})
}

fn set(store: &SceneStore, path: &str, value: Value) -> u64 {
    store
        .set(&[(path, value)], &MutateOptions::default(), &NoopHook)
        .unwrap()
        .rev
}

fn log_bytes(store: &SceneStore) -> Vec<u8> {
    fs::read(store.history_dir().join("log.jsonl")).unwrap()
}

/// Whether any revision of the store holds an object of this name.
fn some_revision_holds(store: &SceneStore, name: &str) -> bool {
    (1..=store.rev().unwrap()).any(|rev| store.at(rev).unwrap().to_string().contains(name))
}

#[test]
fn a_whole_list_brings_no_name_with_a_dot() {
    let dir = TempDir::new().unwrap();
    let store = SceneStore::create(dir.path().join("scene.json"), small(), &NoopHook).unwrap();
    for (list, name) in [
        ("objects", "a.b"),
        ("groups", "tower.wall"),
        ("shots", "one.two"),
    ] {
        let set = store.set(
            &[(list, json!([{"name": name}]))],
            &MutateOptions::default(),
            &NoopHook,
        );
        assert!(set.is_err(), "{name} was taken");
    }
    assert_eq!(store.rev().unwrap(), 1);
}

#[test]
fn finding_2_create_refuses_a_film_that_exists() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("scene.json");
    let store = SceneStore::create(&path, small(), &NoopHook).unwrap();
    for x in 2..=5 {
        set(&store, "a.x", json!(x));
    }
    let error = SceneStore::create(&path, json!({"objects": []}), &NoopHook).unwrap_err();
    assert_eq!(error.code, "scene.exists");
    assert_eq!(error.exit_code, ExitCode::Conflict);
    assert_eq!(store.rev().unwrap(), 5);
    assert_eq!(store.at(5).unwrap()["objects"][0]["x"], json!(5));

    // The history alone is a film too: the scene file may have been moved away for a moment.
    fs::remove_file(&path).unwrap();
    let error = SceneStore::create(&path, small(), &NoopHook).unwrap_err();
    assert_eq!(error.code, "scene.exists");

    // So is a scene that never met the store, and nothing is put beside it.
    let bare = dir.path().join("bare.json");
    fs::write(&bare, small().to_string()).unwrap();
    let error = SceneStore::create(&bare, json!({"objects": []}), &NoopHook).unwrap_err();
    assert_eq!(error.code, "scene.exists");
    assert_eq!(fs::read_to_string(&bare).unwrap(), small().to_string());
    assert!(!SceneStore::open(&bare).history_dir().exists());
}

#[test]
fn finding_3_an_edit_by_hand_becomes_a_revision_before_anything_else() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("scene.json");
    let store = SceneStore::create(&path, small(), &NoopHook).unwrap();
    set(&store, "a.x", json!(2));

    let by_hand = r#"{"objects":[{"name":"a","x":2},{"name":"handmade","x":9}]}"#;
    fs::write(&path, by_hand).unwrap();

    // The strict form notices it.
    let strict = MutateOptions {
        expect_rev: Some(2),
        ..Default::default()
    };
    let error = store
        .set(&[("a.x", json!(3))], &strict, &NoopHook)
        .unwrap_err();
    assert_eq!(error.code, "scene.rev_conflict");

    // Whatever undo answers, the edit stays in a revision, byte for byte.
    let _ = store.undo(None, &MutateOptions::default(), &NoopHook);
    assert!(some_revision_holds(&store, "handmade"));
    let kept = fs::read_dir(store.history_dir())
        .unwrap()
        .any(|f| fs::read(f.unwrap().path()).is_ok_and(|bytes| bytes == by_hand.as_bytes()));
    assert!(kept);
}

#[test]
fn finding_3_a_scene_without_history_keeps_its_original() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("scene.json");
    fs::write(&path, small().to_string()).unwrap();
    let store = SceneStore::open(&path);
    assert_eq!(set(&store, "a.x", json!(7)), 2);
    assert_eq!(store.at(1).unwrap(), small());
    let undone = store
        .undo(None, &MutateOptions::default(), &NoopHook)
        .unwrap();
    assert_eq!(undone.rev, 3);
    assert_eq!(store.load().unwrap().1, small());
}

#[test]
fn finding_4_order_is_a_change() {
    let dir = TempDir::new().unwrap();
    let store = SceneStore::create(dir.path().join("scene.json"), small(), &NoopHook).unwrap();
    let turned = json!([{"name": "two"}, {"name": "one"}]);
    let done = store
        .set(
            &[("shots", turned.clone())],
            &MutateOptions::default(),
            &NoopHook,
        )
        .unwrap();
    assert!(!done.noop);
    assert_eq!(done.rev, 2);
    assert_eq!(done.changed.len(), 1);
    assert_eq!(store.load().unwrap().1["shots"], turned);

    // Order and a field at once: both are reported.
    let both = json!([{"name": "one", "to": 3}, {"name": "two"}]);
    let done = store
        .set(
            &[("shots", both.clone())],
            &MutateOptions::default(),
            &NoopHook,
        )
        .unwrap();
    assert_eq!(done.changed.len(), 2, "{:?}", done.changed);
    assert_eq!(store.load().unwrap().1["shots"], both);
}

#[test]
fn finding_15_the_log_grows_by_the_change_and_holds_no_scene() {
    let dir = TempDir::new().unwrap();
    let ids: Vec<u32> = (0..20_000).collect();
    let mut scene = small();
    scene["objects"][0]["table"] = json!({"id": {"u32": ids}});
    let store = SceneStore::create(dir.path().join("scene.json"), scene, &NoopHook).unwrap();
    let first = log_bytes(&store);
    assert!(
        first.len() < 1_000,
        "the first line has {} bytes",
        first.len()
    );

    set(&store, "a.x", json!(2));
    let second = log_bytes(&store);
    assert!(second.starts_with(&first), "the log was rewritten");
    assert!(second.len() - first.len() < 500);

    // Replacing the whole table does not put it into the log either.
    set(&store, "a.table", json!({"id": {"u32": vec![1; 40_000]}}));
    let third = log_bytes(&store);
    assert!(third.starts_with(&second));
    assert!(third.len() - second.len() < 500);
}

#[test]
fn finding_15_a_line_cut_off_by_a_crash_does_not_spoil_the_log() {
    let dir = TempDir::new().unwrap();
    let store = SceneStore::create(dir.path().join("scene.json"), small(), &NoopHook).unwrap();
    for x in 2..=4 {
        set(&store, "a.x", json!(x));
    }
    // The process died while it appended line 4: the scene is new, pending.json still there.
    let entry = store.log().unwrap().pop().unwrap();
    let whole = log_bytes(&store);
    let log = store.history_dir().join("log.jsonl");
    let start = whole[..whole.len() - 1]
        .iter()
        .rposition(|b| *b == b'\n')
        .unwrap()
        + 1;
    for cut in [start + 1, start + 40, whole.len() - 1] {
        fs::write(&log, &whole[..cut]).unwrap();
        fs::write(
            store.history_dir().join("pending.json"),
            serde_json::to_vec(&entry).unwrap(),
        )
        .unwrap();
        assert_eq!(store.rev().unwrap(), 4, "cut at {cut}");
        let revs: Vec<u64> = store.log().unwrap().iter().map(|e| e.rev).collect();
        assert_eq!(revs, [1, 2, 3, 4], "cut at {cut}");
        assert_eq!(store.at(4).unwrap()["objects"][0]["x"], json!(4));
        assert!(
            log_bytes(&store).starts_with(&whole[..cut]),
            "appended, not rewritten"
        );
    }
    assert_eq!(set(&store, "a.x", json!(5)), 5);
    assert_eq!(store.log().unwrap().len(), 5);
}

/// A film with 100,000 pieces in ten table files, as `docs/AGENT_WORKFLOW.md` wants it.
fn film_with_tables(folder: &Path) -> SceneStore {
    fs::create_dir_all(folder.join("tables")).unwrap();
    let mut objects = Vec::new();
    for part in 0..10_u32 {
        let ids: Vec<u32> = (part * 10_000..(part + 1) * 10_000).collect();
        let places: Vec<[f64; 3]> = ids
            .iter()
            .map(|i| [f64::from(*i) * 0.013, 0.1, 0.2])
            .collect();
        let file = format!("tables/wall_{part}.json");
        let table = json!({"columns": {"id": {"u32": ids}, "rest_place": {"vec3": places}}});
        fs::write(folder.join(&file), table.to_string()).unwrap();
        objects.push(json!({
            "name": format!("wall_{part}"), "class": "wall", "size": [4, 1, 3], "at": [0, 0, 0],
            "build": {"kind": "pieces", "table": {"file": file}}
        }));
    }
    let scene = json!({"seed": 1, "objects": objects, "shots": [{"name": "one", "shutter": 0.5}]});
    SceneStore::create(folder.join("scene.json"), scene, &NoopHook).unwrap()
}

fn median(mut times: Vec<Duration>) -> Duration {
    times.sort();
    times[times.len() / 2]
}

fn time(f: impl Fn(usize)) -> Duration {
    median(
        (0..31)
            .map(|i| {
                let start = Instant::now();
                f(i);
                start.elapsed()
            })
            .collect(),
    )
}

#[test]
fn finding_15_one_number_among_100_000_pieces_and_a_long_history() {
    let dir = TempDir::new().unwrap();
    let store = film_with_tables(dir.path());
    let one = time(|i| {
        set(&store, "one.shutter", json!(i as f64 + 0.25));
    });
    println!("change one number: {one:?}");
    assert!(one < Duration::from_millis(50), "{one:?}");

    let young = time(|_| {
        store.rev().unwrap();
    });
    // The same line again and again, up to revision 1,000.
    let mut entry = store.log().unwrap().pop().unwrap();
    let mut log = log_bytes(&store);
    for rev in entry.rev + 1..=1_000 {
        entry.rev = rev;
        log.extend(serde_json::to_vec(&entry).unwrap());
        log.push(b'\n');
    }
    fs::write(store.history_dir().join("log.jsonl"), &log).unwrap();
    let old = time(|_| {
        assert_eq!(store.rev().unwrap(), 1_000);
    });
    let change = time(|i| {
        set(&store, "one.shutter", json!(i as f64 + 0.75));
    });
    println!("rev(): {young:?} at revision 32, {old:?} at 1,000; change at 1,000: {change:?}");
    assert!(
        old < young * 2 + Duration::from_millis(1),
        "{young:?} -> {old:?}"
    );
    assert!(change < Duration::from_millis(50), "{change:?}");
}

/// The error for a broken scene file names undo, so undo has to work on it.
#[test]
fn undo_brings_back_the_last_good_revision_of_a_broken_file_and_keeps_its_text() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("scene.json");
    let scene = json!({"objects": [{"name": "a", "size": [1, 1, 1]}]});
    let options = MutateOptions::default();
    let store = SceneStore::create(&path, scene, &NoopHook)
        .unwrap()
        .by("anna");
    store
        .set(&[("a.size", json!([2, 2, 2]))], &options, &NoopHook)
        .unwrap();
    let good = std::fs::read(&path).unwrap();

    let broken = "{\"objects\": [{\"name\": \"a\", ";
    std::fs::write(&path, broken).unwrap();
    for error in [
        store.load().unwrap_err(),
        store.rm("a", &options, &NoopHook).unwrap_err(),
    ] {
        assert_eq!(error.code, "scene.invalid_json");
        assert!(error.next.contains("rendom scene undo"), "{error}");
    }

    // A dry run names the file and writes nothing.
    let dry = MutateOptions {
        dry_run: true,
        ..options.clone()
    };
    let planned = store.undo(None, &dry, &NoopHook).unwrap();
    let kept = planned.broken_kept.unwrap();
    assert!(!kept.exists() && std::fs::read_to_string(&path).unwrap() == broken);
    let wrong = MutateOptions {
        expect_rev: Some(1),
        ..options.clone()
    };
    assert_eq!(
        store.undo(None, &wrong, &NoopHook).unwrap_err().code,
        "scene.rev_conflict"
    );
    assert_eq!(
        store.undo(Some(9), &options, &NoopHook).unwrap_err().code,
        "scene.no_revision"
    );
    assert!(!kept.exists());

    let done = store.undo(None, &options, &NoopHook).unwrap();
    assert_eq!(
        (done.rev, done.noop, done.broken_kept.as_ref()),
        (2, false, Some(&kept))
    );
    assert_eq!(std::fs::read_to_string(&kept).unwrap(), broken);
    assert_eq!(std::fs::read(&path).unwrap(), good);
    // The next bare undo is an ordinary one again.
    assert_eq!(store.undo(None, &options, &NoopHook).unwrap().rev, 3);
    assert_eq!(
        store.load().unwrap().1["objects"][0]["size"],
        json!([1, 1, 1])
    );

    // To an earlier revision in one go.
    std::fs::write(&path, broken).unwrap();
    let back = store.undo(Some(2), &options, &NoopHook).unwrap();
    assert_eq!((back.rev, back.broken_kept.as_ref()), (4, Some(&kept)));
    assert_eq!(std::fs::read(&path).unwrap(), good);
}

#[test]
fn a_broken_file_without_history_is_not_sent_to_undo() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("scene.json");
    std::fs::write(&path, "{").unwrap();
    let store = SceneStore::open(&path);
    let error = store
        .undo(None, &MutateOptions::default(), &NoopHook)
        .unwrap_err();
    assert_eq!(error.code, "scene.invalid_json");
    assert!(!error.next.contains("undo"), "{error}");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "{");
}

#[test]
fn the_first_revision_carries_the_name_of_its_writer() {
    let folder = tempfile::tempdir().unwrap();
    let store = SceneStore::open(folder.path().join("scene.json")).by("anna");
    let rev = store
        .create_here(small(), &Default::default(), &NoopHook)
        .unwrap();
    assert_eq!((rev, store.log().unwrap()[0].by.as_str()), (1, "anna"));
    let again = store
        .create_here(small(), &Default::default(), &NoopHook)
        .unwrap_err();
    assert_eq!(again.code, "scene.exists");
}

#[test]
fn set_brings_in_a_key_that_a_scene_may_leave_out() {
    let folder = tempfile::tempdir().unwrap();
    let store = SceneStore::create(folder.path().join("scene.json"), small(), &NoopHook).unwrap();
    set(&store, "film.picture", json!("wash"));
    set(&store, "clock", json!("clock.json"));
    set(&store, "mix", json!({"file": "mix.wav"}));
    let scene = store.load().unwrap().1;
    assert_eq!(
        (
            &scene["film"]["picture"],
            &scene["clock"],
            &scene["mix"]["file"]
        ),
        (&json!("wash"), &json!("clock.json"), &json!("mix.wav"))
    );
    let error = store.set(
        &[("flim.picture", json!("wash"))],
        &MutateOptions::default(),
        &NoopHook,
    );
    assert_eq!(error.unwrap_err().code, "scene.unknown_name");
}

/// PowerShell 5 and Notepad write a byte order mark; the change of a person must not be lost.
#[test]
fn a_byte_order_mark_is_no_broken_json() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("scene.json");
    let store = SceneStore::create(&path, small(), &NoopHook)
        .unwrap()
        .by("anna");
    let by_hand = small().to_string().replace("\"x\":1", "\"x\":7");
    fs::write(&path, format!("\u{feff}{by_hand}")).unwrap();
    let (rev, scene) = store.load().unwrap();
    assert_eq!((rev, &scene["objects"][0]["x"]), (2, &json!(7)));
    assert_eq!(set(&store, "shots", json!([{"name": "one"}])), 3);
    assert_eq!(store.at(2).unwrap(), scene);
}
