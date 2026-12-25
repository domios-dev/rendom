//! Tables that scripts make: old ones speak up, undo finds them, and the clean-up spares all that
//! anything still speaks of. Runs Python, no card.

use rendom_core::{Column, Name, Strikes, Table};
use rendom_parts::{clean, plan, split, split_in, unfold_value};
use rendom_scene::{Scene, TableFile};
use rendom_store::{MutateOptions, NoopHook, SceneStore};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

/// Rows of stones as wide as the object, shuffled by the seed; each flies in from the side.
const SCRIPT: &str = r#"
import random
def table(size, seed=0, courses=2):
    print("people may read this")
    dice = random.Random(seed)
    w, d, h = size
    ids, rest, full, start, spin, lift, arrive = [], [], [], [], [], [], []
    for i in range(courses):
        cut = dice.uniform(0.3, 0.7) * w
        for x0, x1 in ((0, cut), (cut, w)):
            z = (i + 0.5) * h / courses - h / 2
            ids.append(len(ids) + 1)
            rest.append(((x0 + x1 - w) / 2, 0, z))
            full.append((x1 - x0, d, h / courses))
            start.append((rest[-1][0] - 20, 5, z + dice.random()))
            spin.append((1, 0, 0)); lift.append(1); arrive.append(-1000 + len(ids))
    return {"id": ("u32", ids), "rest_place": ("vec3", rest), "full_size": ("vec3", full),
            "start_place": ("vec3", start), "spin": ("vec3", spin), "lift": ("f32", lift), "arrive": ("i32", arrive)}
"#;

fn python() -> String {
    std::env::var("RENDOM_PYTHON").unwrap_or_else(|_| "python".into())
}

fn stones(with: Value) -> Value {
    json!({"kind": "pieces", "table": {"made_by": {"script": "stones.py", "with": with}},
           "operators": [{"name": "fly", "operator": "arrival", "set": {"land": 1, "flight": 0.5, "power": 2}}]})
}

fn scene(objects: Value) -> Value {
    let mut all = vec![
        json!({"name": "ground", "class": "stage", "size": [300, 300, 1], "at": [0, 0, -0.5]}),
    ];
    all.extend(objects.as_array().unwrap().iter().cloned());
    json!({
        "schema": "rendom.scene/1", "name": "walls", "frame": [1920, 1080], "seed": 3,
        "parts": {"wall": {
            "with": {"seed": {"range": [0, 1000000], "default": 0, "see": "other stones"},
                     "courses": {"range": [1, 9], "default": 2, "see": "how many rows of stones"}},
            "objects": [{"name": "body", "class": "wall", "size": ["self", "self", "self"], "build": stones(json!({"seed": "$seed", "courses": "$courses"}))}]}},
        "objects": all,
        "shots": [{"name": "wide", "from": 0, "to": 4, "camera": {"pos": [0, -60, 20], "target": [0, 0, 2], "vfov": 40}}]
    })
}

fn wall(name: &str, x: f64) -> Value {
    json!({"name": name, "class": "wall", "size": [4, 1, 2], "on": "ground", "aside": [x, 0], "build": stones(json!({"seed": 7}))})
}

/// A folder of a film with the script and a store.
struct Film {
    folder: tempfile::TempDir,
    store: SceneStore,
}

impl Film {
    fn new(scene: Value) -> Self {
        let folder = tempfile::tempdir().unwrap();
        std::fs::write(folder.path().join("stones.py"), SCRIPT).unwrap();
        let store = SceneStore::create(folder.path().join("scene.json"), scene, &NoopHook).unwrap();
        Self { folder, store }
    }

    fn path(&self) -> &Path {
        self.folder.path()
    }

    fn text(&self) -> Value {
        self.store.load().unwrap().1
    }

    fn set(&self, path: &str, value: Value) {
        self.store
            .set(&[(path, value)], &MutateOptions::default(), &NoopHook)
            .unwrap();
    }

    /// `rendom table make`: one revision, or none if all tables are right.
    fn make(&self, names: &[&str]) -> usize {
        let plan = plan("scene.json", &self.text(), self.path(), names).unwrap();
        if plan.jobs.is_empty() {
            return 0;
        }
        let made = plan
            .run(&python())
            .unwrap_or_else(|error| panic!("{error:#?}"));
        self.set("tables", made.scene["tables"].clone());
        made.files.len()
    }

    fn solve(&self) -> Result<Scene, rendom_core::Error> {
        Ok(unfold_value(&self.text())?
            .in_folder(self.path())
            .solve(&Strikes::default())?
            .scene)
    }

    fn code(&self) -> String {
        self.solve()
            .map_or_else(|error| error.code, |_| "good".into())
    }

    fn files(&self) -> Vec<PathBuf> {
        let list = std::fs::read_dir(self.path().join("tables"));
        let mut files: Vec<_> = list
            .into_iter()
            .flatten()
            .map(|entry| entry.unwrap().path())
            .collect();
        files.sort();
        files
    }

    /// Every table is an hour old.
    fn age(&self) {
        for file in self.files() {
            let file = std::fs::File::options().write(true).open(file).unwrap();
            file.set_modified(SystemTime::now() - Duration::from_secs(3600))
                .unwrap();
        }
    }
}

fn table(scene: &Scene, object: &str) -> Table {
    scene.object(object).unwrap().pieces().unwrap().0
}

#[test]
fn an_old_table_speaks_up_until_it_is_made_anew() {
    let film = Film::new(scene(json!([wall("wall", 0.0)])));
    let stale = |says: &str| {
        let error = film.solve().unwrap_err();
        assert_eq!(error.code, "table.stale", "{error}");
        assert!(error.message.contains(says), "{says:?} is not in: {error}");
        assert_eq!(error.next, "rendom table make wall --scene scene.json");
        assert_eq!(film.make(&["wall"]), 1);
        assert_eq!(film.code(), "good");
        assert_eq!(
            film.make(&["wall"]),
            0,
            "the same command twice changes nothing"
        );
    };
    stale("has not been made yet");
    film.set("wall.build", stones(json!({"seed": 8})));
    stale("seed was 7 and is 8");
    film.set("wall.size", json!([5, 1, 2]));
    stale("size was [4,1,2] and is [5,1,2]");
    std::fs::write(
        film.path().join("stones.py"),
        SCRIPT.replace("0.3, 0.7", "0.4, 0.6"),
    )
    .unwrap();
    stale("the script \"stones.py\" has changed");
    // What does not make the stones does not make them old: place, other line ends, 8 or 8.0.
    film.set("wall.aside", json!([3, 4]));
    film.set("wall.build", stones(json!({"seed": 8.0})));
    std::fs::write(
        film.path().join("stones.py"),
        SCRIPT.replace("0.3, 0.7", "0.4, 0.6").replace('\n', "\r\n"),
    )
    .unwrap();
    assert_eq!(film.code(), "good");

    // One number in the file.
    let [.., file] = &film.files()[..] else {
        panic!("no file")
    };
    let used = film.text()["tables"]
        .as_object()
        .unwrap()
        .values()
        .next()
        .unwrap()["file"]
        .clone();
    let file = file.with_file_name(used.as_str().unwrap().trim_start_matches("tables/"));
    let good = std::fs::read(&file).unwrap();
    let mut changed = TableFile::read_file(&file).unwrap();
    let mut lift = changed.columns.f32s("lift").unwrap().to_vec();
    lift[1] += 0.5;
    changed.columns = changed.columns.with("lift", Column::F32(lift));
    changed.write_rtab(&file).unwrap();
    let error = film.solve().unwrap_err();
    assert_eq!(
        (&*error.code, &*error.next),
        (
            "table.digest_mismatch",
            "rendom table make wall --scene scene.json"
        )
    );
    let plan = plan("scene.json", &film.text(), film.path(), &[]).unwrap();
    assert_eq!(plan.jobs[0].why.code, "table.digest_mismatch");
    plan.run(&python()).unwrap();
    assert_eq!(film.code(), "good");
    assert_eq!(std::fs::read(&file).unwrap(), good);
    std::fs::remove_file(&file).unwrap();
    assert_eq!(film.code(), "table.missing");
}

#[test]
fn undo_brings_the_old_stones_back() {
    let film = Film::new(scene(json!([wall("wall", 0.0)])));
    film.make(&[]);
    let rev = film.store.rev().unwrap();
    let before = film.solve().unwrap();
    film.set("wall.build", stones(json!({"seed": 99, "courses": 3})));
    film.make(&[]);
    assert_ne!(film.solve().unwrap(), before);
    film.store
        .undo(Some(rev), &MutateOptions::default(), &NoopHook)
        .unwrap();
    assert_eq!(
        film.solve().unwrap(),
        before,
        "not one stone is different, and nothing was made"
    );
}

#[test]
fn the_stones_go_where_the_object_goes() {
    let mut turned = wall("turned", 20.0);
    turned["yaw"] = json!(30);
    let mut row = wall("row", -20.0);
    row["yaw"] = json!(90);
    row["repeat"] = json!({"count": 3, "along": "x", "gap": 2});
    let film = Film::new(scene(json!([
        wall("wall", 0.0),
        wall("moved", 10.0),
        turned,
        row
    ])));
    assert_eq!(
        film.make(&[]),
        1,
        "all are made from the same, so they share one file"
    );
    let scene = film.solve().unwrap();
    let (home, first) = (scene.object("wall").unwrap().at, table(&scene, "wall"));
    for name in ["moved", "turned", "row/1", "row/2", "row/3"] {
        let (object, own) = (scene.object(name).unwrap(), table(&scene, name));
        let (sin, cos) = f64::from(object.yaw).to_radians().sin_cos();
        for column in ["rest_place", "start_place"] {
            let (first, own) = (first.vec3s(column).unwrap(), own.vec3s(column).unwrap());
            assert_eq!(own.len(), 4);
            for (first, own) in first.iter().zip(own) {
                let [x, y, z] = [0, 1, 2].map(|i| f64::from(first[i] - home[i]));
                let there = [cos * x - sin * y, sin * x + cos * y, z];
                for i in 0..3 {
                    let wanted = f64::from(object.at[i]) + there[i];
                    assert!(
                        (f64::from(own[i]) - wanted).abs() < 1e-5,
                        "{name} {column} {own:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn copies_have_their_own_stones_unless_they_share_a_seed() {
    let row = |with: Value| {
        json!({"name": "row", "class": "wall", "size": [4, 1, 2], "on": "ground", "part": "wall", "with": with,
               "repeat": {"count": 3, "along": "x", "gap": 1}})
    };
    let film = Film::new(scene(json!([row(json!({}))])));
    assert_eq!(film.make(&["row/2"]), 1);
    assert_eq!(film.code(), "table.stale");
    assert_eq!(film.make(&["row"]), 2, "the second is there already");
    let cut = |scene: &Scene, i: usize| {
        table(scene, &format!("row/{i}_body"))
            .vec3s("full_size")
            .unwrap()[0]
    };
    let own = film.solve().unwrap();
    assert_ne!(cut(&own, 1), cut(&own, 2));
    // One line for each table.
    let text = std::fs::read_to_string(film.path().join("scene.json")).unwrap();
    assert_eq!(
        text.lines().filter(|line| line.contains(".rtab")).count(),
        3
    );

    film.set("row.with", json!({"seed": 5}));
    assert_eq!(film.make(&[]), 1);
    let same = film.solve().unwrap();
    assert_eq!(cut(&same, 1), cut(&same, 2));
    assert_eq!(
        table(&same, "row/1_body").u32s("seed"),
        table(&same, "row/3_body").u32s("seed")
    );

    // A repeat without a part gets a seed for each copy as well.
    let mut plain = wall("plain", 0.0);
    plain["build"] = stones(json!({}));
    plain["repeat"] = json!({"count": 2, "along": "x", "gap": 1});
    let film = Film::new(scene(json!([plain])));
    assert_eq!(film.make(&[]), 2);
}

#[test]
fn split_keeps_the_made_stones() {
    let row = json!({"name": "row", "class": "wall", "size": [4, 1, 2], "on": "ground", "part": "wall",
                     "repeat": {"count": 2, "along": "x", "gap": 1}});
    let film = Film::new(scene(json!([row])));
    film.make(&[]);
    let before = film.solve().unwrap();
    let after = split(&film.text(), "row").unwrap().scene;
    let after = unfold_value(&after)
        .unwrap()
        .in_folder(film.path())
        .solve(&Strikes::default())
        .unwrap()
        .scene;
    let pieces = |scene: &Scene| -> Vec<_> {
        let objects = scene.objects.iter().filter(|o| o.name.as_str() != "ground");
        objects.map(|o| (o.at, o.pieces().unwrap().0)).collect()
    };
    assert_eq!(pieces(&before), pieces(&after));

    // A table file of another maker keeps the picture only if it has seeds.
    let line = film.text()["tables"]
        .as_object()
        .unwrap()
        .values()
        .next()
        .unwrap()
        .clone();
    let mut old = wall("old", 0.0);
    old["build"]["table"] = line.clone();
    old["repeat"] = json!({"count": 2, "along": "x", "gap": 1});
    let old = scene(json!([old]));
    assert!(split_in(film.path(), &old, "old").is_ok());
    assert_eq!(split(&old, "old").unwrap_err().code, "split.no_seed");
}

#[test]
fn a_script_that_fails_changes_nothing() {
    let film = Film::new(scene(json!([wall("wall", 0.0)])));
    let refused = |script: &str, code: &str, says: &str| {
        std::fs::write(film.path().join("stones.py"), script).unwrap();
        let error = plan("scene.json", &film.text(), film.path(), &[])
            .and_then(|plan| plan.run(&python()))
            .unwrap_err();
        assert_eq!(error.code, code, "{error}");
        assert!(
            error.to_string().contains(says),
            "{says:?} is not in: {error}"
        );
        assert_eq!(film.files(), Vec::<PathBuf>::new());
        assert_eq!(film.store.rev().unwrap(), 1);
    };
    refused(
        "def table(size, seed):\n    raise ValueError('no stones today')",
        "table.maker_failed",
        "ValueError: no stones today",
    );
    refused(
        "def tabel(size): pass",
        "table.maker_failed",
        "no function table",
    );
    refused(
        "def table(size): return {}",
        "table.maker_failed",
        "unexpected keyword argument 'seed'",
    );
    refused(
        &SCRIPT.replace("\"lift\": (\"f32\", lift), ", ""),
        "operator.missing_attribute",
        "lift",
    );
    refused(
        &SCRIPT.replace("full.append((x1 - x0,", "full.append((0,"),
        "attribute.no_size",
        "",
    );
    refused(
        &SCRIPT.replace("range(courses)", "range(0)"),
        "table.empty",
        "wall",
    );
    refused(
        &SCRIPT.replace(
            "import random\n",
            "import random\nopen(__file__, 'a').write('# more')\n",
        ),
        "table.stale",
        "changed while it ran",
    );
    std::fs::write(film.path().join("stones.py"), SCRIPT).unwrap();
    let error = plan("scene.json", &film.text(), film.path(), &[])
        .unwrap()
        .run("no_such_python")
        .unwrap_err();
    assert_eq!(error.code, "table.no_python");

    // Only a script of the film, and the size in one place.
    std::fs::write(film.path().parent().unwrap().join("outside.py"), SCRIPT).unwrap();
    for (key, value, code) in [
        ("script", json!("../outside.py"), "table.script"),
        ("script", json!("C:/outside.py"), "table.script"),
        ("script", json!("other.py"), "table.script"),
        ("with", json!({"size": [1, 2, 3]}), "size.twice"),
    ] {
        let mut wall = wall("wall", 0.0);
        wall["build"]["table"]["made_by"][key] = value;
        let error = plan("scene.json", &scene(json!([wall])), film.path(), &[]).unwrap_err();
        assert_eq!(error.code, code, "{error}");
    }
    std::fs::remove_file(film.path().parent().unwrap().join("outside.py")).unwrap();
    assert_eq!(
        plan("scene.json", &film.text(), film.path(), &["wal"])
            .unwrap_err()
            .code,
        "scene.unknown_name"
    );
}

#[test]
fn the_clean_up_spares_all_that_anything_speaks_of() {
    let film = Film::new(scene(json!([wall("wall", 0.0)])));
    let file = |scene: &Value| {
        let line = scene["tables"]
            .as_object()
            .unwrap()
            .values()
            .next()
            .unwrap();
        line["file"].as_str().unwrap().to_owned()
    };
    // One that only an old revision has.
    film.make(&[]);
    let old = file(&film.text());
    film.set("wall.build", stones(json!({"seed": 2})));
    film.make(&[]);
    let present = file(&film.text());
    // One that only a variant has.
    let mut other = film.text();
    other["objects"][1]["build"] = stones(json!({"seed": 3}));
    let made = plan("scene.json", &other, film.path(), &[])
        .unwrap()
        .run(&python())
        .unwrap();
    let variant = made.files[0].0.clone();
    let differs = [
        ("wall.build", other["objects"][1]["build"].clone()),
        ("tables", made.scene["tables"].clone()),
    ];
    film.store.variant_new("third", &differs).unwrap();
    // One that nothing has, and files that are none of ours.
    other["objects"][1]["build"] = stones(json!({"seed": 4}));
    let made = plan("scene.json", &other, film.path(), &[])
        .unwrap()
        .run(&python())
        .unwrap();
    let alone = made.files[0].0.clone();
    std::fs::write(film.path().join("tables/notes.txt"), "mine").unwrap();

    let names = |tables: &[rendom_parts::OldTable]| {
        tables.iter().map(|t| t.file.clone()).collect::<Vec<_>>()
    };
    assert!(
        clean(film.path(), true).unwrap().old.is_empty(),
        "too young to go"
    );
    film.age();
    let count = film.files().len();
    let dry = clean(film.path(), false).unwrap();
    assert_eq!(
        (names(&dry.old), dry.removed, film.files().len()),
        (vec![alone.clone()], false, count)
    );
    assert_eq!(
        dry.old_bytes(),
        std::fs::metadata(film.path().join(&alone)).unwrap().len()
    );
    let done = clean(film.path(), true).unwrap();
    assert_eq!(
        (names(&done.old), done.removed),
        (vec![alone.clone()], true)
    );
    assert!(!film.path().join(&alone).exists());
    for kept in [&old, &present, &variant] {
        assert!(film.path().join(kept).exists(), "{kept}");
        assert!(names(&done.kept).contains(kept));
    }
    assert!(film.path().join("tables/notes.txt").exists());

    // And both can still be drawn.
    let preview = film.store.variant_preview("third").unwrap();
    unfold_value(&preview)
        .unwrap()
        .in_folder(film.path())
        .solve(&Strikes::default())
        .unwrap();
    film.store
        .undo(Some(2), &MutateOptions::default(), &NoopHook)
        .unwrap();
    assert_eq!((film.code(), file(&film.text())), ("good".into(), old));
    assert!(
        film.solve()
            .unwrap()
            .objects
            .iter()
            .any(|o| o.name == Name::new("wall").unwrap())
    );
}
